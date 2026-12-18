/* Pure C++ Verilator L2/L3 Binary Job Runner (links npu_sim_bridge.cpp + Vnpu_top).
 *
 * Binary Input Protocol (file passed via argv[1]):
 *   <Q I I 8Q I I>  cmd_paddr(u64), cmd_len(u32), max_cycles(u32), ext_base[8](8*u64),
 *                   num_init_segs(u32), num_out_regs(u32)
 *   init_segs[num_init_segs]: <Q I> paddr48, len + raw bytes[len]
 *   out_regs[num_out_regs]:   <Q I> paddr48, len
 *
 * Binary Output File (argv[2]):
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

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <job_in.bin> <job_out.bin> [cfg_str]\n", argv[0]);
        return 2;
    }
    const char *in_path  = argv[1];
    const char *out_path = argv[2];
    const char *cfg      = (argc > 3) ? argv[3] : "seed=42,max_stall=4,axi_check=1";

    FILE *fin = std::fopen(in_path, "rb");
    if (!fin) { std::perror("fopen in"); return 2; }

    uint64_t cmd_paddr = 0, ext_base[8] = {};
    uint32_t cmd_len = 0, max_cycles = 0, num_init = 0, num_out = 0;
    bool ok = read_val(fin, cmd_paddr) && read_val(fin, cmd_len) && read_val(fin, max_cycles);
    for (int i = 0; i < 8; ++i) ok = ok && read_val(fin, ext_base[i]);
    ok = ok && read_val(fin, num_init) && read_val(fin, num_out);
    if (!ok) { std::fclose(fin); return 3; }

    SparseDdr ddr;
    for (uint32_t i = 0; i < num_init; ++i) {
        uint64_t p = 0; uint32_t l = 0;
        if (!read_val(fin, p) || !read_val(fin, l)) { std::fclose(fin); return 3; }
        std::vector<uint8_t> buf(l);
        if (l > 0 && std::fread(buf.data(), 1, l, fin) != l) { std::fclose(fin); return 3; }
        ddr.write(p, buf.data(), l);
    }
    std::vector<std::pair<uint64_t, uint32_t>> out_regs(num_out);
    for (uint32_t i = 0; i < num_out; ++i) {
        if (!read_val(fin, out_regs[i].first) || !read_val(fin, out_regs[i].second)) {
            std::fclose(fin); return 3;
        }
    }
    std::fclose(fin);

    void *sim = nullptr;
    if (npu_sim_create(cfg, &sim) != 0) return 4;
    std::vector<BrespEvent> bresp_log;
    npu_sim_register_mem_cbs(sim, &ddr, rd_cb, wr_cb);
    npu_sim_register_bresp_hook(sim, &bresp_log, bresp_cb);

    npu_sim_mmio_write32(sim, CSU_IRQ_ENABLE, 0x7Fu);
    for (uint32_t k = 0; k < 8; ++k) {
        npu_sim_mmio_write32(sim, CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE,
                             static_cast<uint32_t>(ext_base[k] & 0xFFFFFFFFULL));
        npu_sim_mmio_write32(sim, CSU_EXT_BASE0_HI + k * CSU_EXT_BASE_STRIDE,
                             static_cast<uint32_t>((ext_base[k] >> 32) & 0xFFFFULL));
    }
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF,
                         static_cast<uint32_t>(cmd_paddr & 0xFFFFFFFFULL));
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF,
                         static_cast<uint32_t>((cmd_paddr >> 32) & 0xFFFFULL));
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF, cmd_len);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF, 1u);

    int irq = 0;
    uint64_t wait_cyc = 0;
    int rc = npu_sim_step_until_irq(sim, max_cycles, &irq, &wait_cyc);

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
    npu_sim_destroy(sim);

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
    for (const auto &reg : out_regs) {
        std::vector<uint8_t> buf(reg.second);
        ddr.read(reg.first, buf.data(), reg.second);
        if (reg.second > 0) std::fwrite(buf.data(), 1, reg.second, fout);
    }
    std::fclose(fout);
    return 0;
}
