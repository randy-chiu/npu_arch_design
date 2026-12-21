/* Pure C++ Verilator L2/L3 Binary Job Runner (links npu_sim_bridge.cpp + Vnpu_top).
 * Design-Doc: verif/docs/4.1_hw_dv_lld.md
 * Sections: §1.1, §3.3, §4.3, §5.1
 * Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, sw/runtime/hal/npu_sim_bridge.h
 *
 * Usage:
 *   l2_runner <job_in.bin> <job_out.bin> [cfg_str] [--recovery <rec_in.bin> <rec_out.bin>]
 *
 * Binary Input Protocol:
 *   <Q I I 8Q I I>  cmd_paddr(u64), cmd_len(u32), max_cycles(u32), ext_base[8](8*u64),
 *                   num_init_segs(u32), num_out_regs(u32)
 *   init_segs[num_init_segs]: <Q I> paddr48, len + raw bytes[len]
 *   out_regs[num_out_regs]:   <Q I> paddr48, len
 *
 * Binary Output Protocol:
 *   <i Q 5I I I I I I>  rc(i32), total_cycles(u64), pipe_busy[5](5*u32),
 *                       comp_code(u32), irq_status(u32), fault_pc(u32),
 *                       axi_violations(u32), num_bresp_events(u32)
 *   bresp_events: <Q I> paddr48, len + raw bytes[len]
 *   out_regs_data: raw bytes[out_regs[i].len] concatenated in order
 */
#include "npu_sim_bridge.h"
#include "npu_isa_v1.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

struct SparseDdr {
    std::map<uint64_t, std::vector<uint8_t>> pages;
    int read(uint64_t paddr, uint8_t *dst, size_t len) {
        size_t pos = 0;
        while (pos < len) {
            uint64_t pg = (paddr + pos) >> 12;
            size_t off = static_cast<size_t>((paddr + pos) & 0xFFFu);
            size_t chunk = (4096u - off < len - pos) ? (4096u - off) : (len - pos);
            auto it = pages.find(pg);
            if (it == pages.end()) std::memset(dst + pos, 0, chunk);
            else std::memcpy(dst + pos, it->second.data() + off, chunk);
            pos += chunk;
        }
        return NPU_SIM_AXI_OKAY;
    }
    int write(uint64_t paddr, const uint8_t *src, size_t len) {
        size_t pos = 0;
        while (pos < len) {
            uint64_t pg = (paddr + pos) >> 12;
            size_t off = static_cast<size_t>((paddr + pos) & 0xFFFu);
            size_t chunk = (4096u - off < len - pos) ? (4096u - off) : (len - pos);
            auto &buf = pages[pg];
            if (buf.empty()) buf.assign(4096u, 0);
            std::memcpy(buf.data() + off, src + pos, chunk);
            pos += chunk;
        }
        return NPU_SIM_AXI_OKAY;
    }
};

struct BrespEvent {
    uint64_t paddr48;
    std::vector<uint8_t> data;
};

struct JobDesc {
    uint64_t cmd_paddr = 0;
    uint32_t cmd_len = 0;
    uint32_t max_cycles = 0;
    uint64_t ext_base[8] = {};
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> init_segs;
    std::vector<std::pair<uint64_t, uint32_t>> out_regs;
};

int rd_cb(void *ctx, uint64_t p, uint8_t *d, size_t l) { return static_cast<SparseDdr *>(ctx)->read(p, d, l); }
int wr_cb(void *ctx, uint64_t p, const uint8_t *s, size_t l) { return static_cast<SparseDdr *>(ctx)->write(p, s, l); }
void bresp_cb(void *ctx, uint64_t p, const uint8_t *d, size_t l) {
    auto *vec = static_cast<std::vector<BrespEvent> *>(ctx);
    BrespEvent ev{};
    ev.paddr48 = p;
    ev.data.assign(d, d + l);
    vec->push_back(std::move(ev));
}

template <typename T>
bool read_val(FILE *f, T &v) { return std::fread(&v, sizeof(T), 1, f) == 1; }
template <typename T>
void write_val(FILE *f, const T &v) { std::fwrite(&v, sizeof(T), 1, f); }

bool load_job(const char *path, JobDesc &job) {
    FILE *fin = std::fopen(path, "rb");
    if (!fin) { std::perror("fopen in"); return false; }
    uint32_t num_init = 0, num_out = 0;
    bool ok = read_val(fin, job.cmd_paddr) && read_val(fin, job.cmd_len) && read_val(fin, job.max_cycles);
    for (int i = 0; i < 8; ++i) ok = ok && read_val(fin, job.ext_base[i]);
    ok = ok && read_val(fin, num_init) && read_val(fin, num_out);
    if (!ok) { std::fclose(fin); return false; }

    job.init_segs.resize(num_init);
    for (uint32_t i = 0; i < num_init; ++i) {
        uint64_t p = 0; uint32_t l = 0;
        if (!read_val(fin, p) || !read_val(fin, l)) { std::fclose(fin); return false; }
        std::vector<uint8_t> buf(l);
        if (l > 0 && std::fread(buf.data(), 1, l, fin) != l) { std::fclose(fin); return false; }
        job.init_segs[i] = {p, std::move(buf)};
    }
    job.out_regs.resize(num_out);
    for (uint32_t i = 0; i < num_out; ++i) {
        if (!read_val(fin, job.out_regs[i].first) || !read_val(fin, job.out_regs[i].second)) {
            std::fclose(fin); return false;
        }
    }
    std::fclose(fin);
    return true;
}

int execute_and_write_job(void *sim, SparseDdr &ddr, std::vector<BrespEvent> &bresp_log,
                          const JobDesc &job, const char *out_path) {
    bresp_log.clear();
    for (const auto &seg : job.init_segs) {
        ddr.write(seg.first, seg.second.data(), seg.second.size());
    }

    uint32_t stale = 0;
    npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &stale);
    if (stale) npu_sim_mmio_write32(sim, CSU_IRQ_STATUS, stale);
    npu_sim_mmio_write32(sim, CSU_IRQ_ENABLE, 0x7Fu);

    for (uint32_t k = 0; k < 8; ++k) {
        npu_sim_mmio_write32(sim, CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE,
                             static_cast<uint32_t>(job.ext_base[k] & 0xFFFFFFFFULL));
        npu_sim_mmio_write32(sim, CSU_EXT_BASE0_HI + k * CSU_EXT_BASE_STRIDE,
                             static_cast<uint32_t>((job.ext_base[k] >> 32) & 0xFFFFULL));
    }
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF,
                         static_cast<uint32_t>(job.cmd_paddr & 0xFFFFFFFFULL));
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF,
                         static_cast<uint32_t>((job.cmd_paddr >> 32) & 0xFFFFULL));
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF, job.cmd_len);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF, 1u);

    int irq = 0;
    uint64_t wait_cyc = 0;
    int rc = npu_sim_step_until_irq(sim, job.max_cycles, &irq, &wait_cyc);

    uint32_t irq_st = 0, comp = 0, core_st = 0, cyc_lo = 0, cyc_hi = 0, pb[5] = {};
    npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &irq_st);
    npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_COMP_CODE_OFF, &comp);
    npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_STATUS_OFF, &core_st);
    npu_sim_mmio_read32(sim, CSU_PERF_CYCLE_LO, &cyc_lo);
    npu_sim_mmio_read32(sim, CSU_PERF_CYCLE_HI, &cyc_hi);
    for (uint32_t p = 0; p < 5; ++p) {
        npu_sim_mmio_read32(sim, CSU_PERF_PIPE_BUSY0 + p * CSU_PERF_PIPE_BUSY_STRIDE, &pb[p]);
    }
    uint64_t total_cycles = (static_cast<uint64_t>(cyc_hi) << 32) | cyc_lo;
    uint32_t fault_pc = core_st & 0x3FFFFFFFu;
    uint32_t axi_viol = npu_sim_get_axi_violations(sim);

    FILE *fout = std::fopen(out_path, "wb");
    if (!fout) { std::perror("fopen out"); return 5; }
    int32_t rc32 = static_cast<int32_t>(rc);
    write_val(fout, rc32);
    write_val(fout, total_cycles);
    for (int p = 0; p < 5; ++p) write_val(fout, pb[p]);
    write_val(fout, comp);
    write_val(fout, irq_st);
    write_val(fout, fault_pc);
    write_val(fout, axi_viol);
    uint32_t n_bresp = static_cast<uint32_t>(bresp_log.size());
    write_val(fout, n_bresp);
    for (const auto &ev : bresp_log) {
        write_val(fout, ev.paddr48);
        uint32_t l = static_cast<uint32_t>(ev.data.size());
        write_val(fout, l);
        if (l > 0) std::fwrite(ev.data.data(), 1, l, fout);
    }
    for (const auto &reg : job.out_regs) {
        std::vector<uint8_t> buf(reg.second);
        ddr.read(reg.first, buf.data(), reg.second);
        if (reg.second > 0) std::fwrite(buf.data(), 1, reg.second, fout);
    }
    std::fclose(fout);
    return 0;
}

bool soft_reset_global(void *sim) {
    npu_sim_mmio_write32(sim, CSU_SOFT_RESET, 0x80000000u);
    for (int i = 0; i < 4000; ++i) {
        uint32_t st = 0;
        npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_STATUS_OFF, &st);
        if (((st >> 30) & 3u) == 0u) return true;
        npu_sim_step_cycles(sim, 4);
    }
    return false;
}

uint32_t parse_u32_cfg(const char *cfg, const char *key, uint32_t def) {
    if (!cfg) return def;
    std::string s(cfg);
    std::string pat = std::string(key) + "=";
    size_t p = s.find(pat);
    if (p == std::string::npos) return def;
    return static_cast<uint32_t>(std::strtoul(s.c_str() + p + pat.size(), nullptr, 0));
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <job_in.bin> <job_out.bin> [cfg_str] [--recovery <rec_in.bin> <rec_out.bin>]\n", argv[0]);
        return 2;
    }
    const char *in_path  = argv[1];
    const char *out_path = argv[2];
    const char *cfg      = (argc > 3 && argv[3][0] != '-') ? argv[3] : "seed=42,max_stall=4,axi_check=1";
    const char *rec_in   = nullptr;
    const char *rec_out  = nullptr;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--recovery") == 0 && i + 2 < argc) {
            rec_in = argv[i + 1];
            rec_out = argv[i + 2];
            break;
        }
    }

    JobDesc job1;
    if (!load_job(in_path, job1)) return 3;
    JobDesc job2;
    if (rec_in && !load_job(rec_in, job2)) return 3;

    void *sim = nullptr;
    if (npu_sim_create(cfg, &sim) != 0) return 4;
    SparseDdr ddr;
    std::vector<BrespEvent> bresp_log;
    npu_sim_register_mem_cbs(sim, &ddr, rd_cb, wr_cb);
    npu_sim_register_bresp_hook(sim, &bresp_log, bresp_cb);

    int rc = execute_and_write_job(sim, ddr, bresp_log, job1, out_path);
    if (rc == 0 && rec_in && rec_out) {
        // Clear any injected SLVERR fault_addr, perform global Soft-Reset, and immediately run recovery job
        uint32_t seed = parse_u32_cfg(cfg, "seed", 42);
        uint32_t max_stall = parse_u32_cfg(cfg, "max_stall", 4);
        npu_sim_set_axi_profile(sim, seed, max_stall, 0);
        if (!soft_reset_global(sim)) {
            npu_sim_destroy(sim);
            std::fprintf(stderr, "FAIL: soft_reset_global did not return to IDLE before recovery\n");
            return 6;
        }
        rc = execute_and_write_job(sim, ddr, bresp_log, job2, rec_out);
    }

    npu_sim_destroy(sim);
    return rc;
}
