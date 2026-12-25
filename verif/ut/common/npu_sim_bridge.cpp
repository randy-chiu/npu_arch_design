/* Verilator C++ Bridge implementing canonical sw/runtime/hal/npu_sim_bridge.h (#23 P0-2).
 * Design-Doc: verif/docs/4.1_hw_dv_lld.md
 * Sections: §1.1, §1.2, §1.3, §2.1, §2.2, §2.4
 * Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, sw/runtime/hal/npu_sim_bridge.h
 *
 * Compile with:
 *   -Isw/runtime/hal -Iverif/ut/common -DNPU_AXI_DATA_W=256 (or 128 for PHYS_K0=2)
 * Links against Verilator-generated Vnpu_top (100% pure synthesizable SV, zero DPI-C in RTL).
 */
#include "npu_sim_bridge.h"
#include "axi4_protocol_checker.hpp"
#include "Vnpu_top.h"
#include "verilated.h"
#if VM_COVERAGE
#include "verilated_cov.h"
#endif
#if VM_TRACE_FST
#include "verilated_fst_c.h"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#ifndef NPU_AXI_DATA_W
#define NPU_AXI_DATA_W 256
#endif

namespace {

constexpr uint32_t kAxiBeatBytes = NPU_AXI_DATA_W / 8;

struct RdTxn {
    uint8_t  id;
    uint64_t addr;
    uint8_t  len;
    uint8_t  size;
    uint32_t beat_idx;
    uint32_t delay_rem;
};

struct WrSpan {
    uint64_t paddr48;
    std::vector<uint8_t> data;
};

struct WrTxn {
    uint8_t  id;
    uint64_t addr;
    uint8_t  len;
    uint8_t  size;
    uint32_t beat_idx;
    bool     w_done;
    uint32_t b_delay_rem;
    int      resp;
    std::vector<WrSpan> spans;
};

struct SimHandle {
    VerilatedContext *vctx = nullptr;
    Vnpu_top *dut = nullptr;
#if VM_TRACE_FST
    VerilatedFstC *tfp = nullptr;
#endif
    uint64_t cycle = 0;
    uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
    uint32_t max_stall_cyc = 0;
    uint64_t fault_addr = 0;
    int      rand_reset = -1;
    uint32_t rand_seed = 0;
    uint32_t core_freq = 0;
    uint32_t axi_freq  = 0;
    bool     dual_clk  = false;
    uint64_t half_core = 1;
    uint64_t half_axi  = 1;
    uint64_t sim_time  = 0;
    uint64_t next_core_edge = 1;
    uint64_t next_axi_edge  = 1;
    bool     axi_driven     = false;
    std::string cov_path;
    npu_verif::Axi4ProtocolChecker checker{kAxiBeatBytes, true};

    void *mem_user_ctx = nullptr;
    npu_sim_ddr_read_fn rd_cb = nullptr;
    npu_sim_ddr_write_fn wr_cb = nullptr;

    void *bresp_user_ctx = nullptr;
    npu_sim_bresp_hook_fn bresp_hook = nullptr;

    std::deque<RdTxn> rd_q;
    std::deque<WrTxn> wr_q;

    uint32_t next_rand() {
        uint64_t x = rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rng_state = x ? x : 0xA5A5A5A5ULL;
        return static_cast<uint32_t>(rng_state & 0xFFFFu);
    }

    uint32_t rand_delay() {
        if (max_stall_cyc == 0) return 0;
        return next_rand() % (max_stall_cyc + 1u);
    }

    bool should_stall() {
        if (max_stall_cyc == 0) return false;
        return (next_rand() % 4u) == 0u;
    }

    void read_wdata_bytes(uint8_t *dst) const {
        std::memcpy(dst, dut->m_axi_wdata.data(), kAxiBeatBytes);
    }

    void write_rdata_bytes(const uint8_t *src) {
        std::memcpy(dut->m_axi_rdata.data(), src, kAxiBeatBytes);
    }

    void sample_checker() {
        npu_verif::Axi4Snapshot snap{};
        snap.arvalid = dut->m_axi_arvalid;
        snap.arready = dut->m_axi_arready;
        snap.arid    = dut->m_axi_arid;
        snap.araddr  = dut->m_axi_araddr;
        snap.arlen   = dut->m_axi_arlen;
        snap.arsize  = dut->m_axi_arsize;
        snap.arburst = dut->m_axi_arburst;
        snap.rvalid  = dut->m_axi_rvalid;
        snap.rready  = dut->m_axi_rready;
        snap.rlast   = dut->m_axi_rlast;
        snap.rid     = dut->m_axi_rid;
        snap.awvalid = dut->m_axi_awvalid;
        snap.awready = dut->m_axi_awready;
        snap.awid    = dut->m_axi_awid;
        snap.awaddr  = dut->m_axi_awaddr;
        snap.awlen   = dut->m_axi_awlen;
        snap.awsize  = dut->m_axi_awsize;
        snap.awburst = dut->m_axi_awburst;
        snap.wvalid  = dut->m_axi_wvalid;
        snap.wready  = dut->m_axi_wready;
        snap.wlast   = dut->m_axi_wlast;
        snap.wstrb   = static_cast<uint32_t>(dut->m_axi_wstrb);
        read_wdata_bytes(snap.wdata);
        snap.bvalid  = dut->m_axi_bvalid;
        snap.bready  = dut->m_axi_bready;
        snap.bid     = dut->m_axi_bid;
        checker.check_cycle(cycle, snap);
    }

    void tick_axi_slave_before_posedge() {
        if (!dut->rst_n) {
            dut->m_axi_arready = 0;
            dut->m_axi_awready = 0;
            dut->m_axi_wready  = 0;
            dut->m_axi_rvalid  = 0;
            dut->m_axi_rlast   = 0;
            dut->m_axi_rresp   = 0;
            dut->m_axi_bvalid  = 0;
            dut->m_axi_bresp   = 0;
            rd_q.clear();
            wr_q.clear();
            return;
        }
        // Drive ready signals for upcoming posedge
        dut->m_axi_arready = (rd_q.size() < 16 && !should_stall()) ? 1 : 0;
        dut->m_axi_awready = (wr_q.size() < 16 && !should_stall()) ? 1 : 0;
        bool has_active_w = !wr_q.empty() && !wr_q.front().w_done;
        dut->m_axi_wready = (has_active_w && !should_stall()) ? 1 : 0;

        // Drive R channel
        if (!rd_q.empty() && rd_q.front().delay_rem == 0) {
            RdTxn &rt = rd_q.front();
            const uint32_t beat_sz = 1u << rt.size;
            const uint64_t beat_base = (rt.addr & ~(static_cast<uint64_t>(beat_sz) - 1u)) +
                                       static_cast<uint64_t>(rt.beat_idx) * beat_sz;
            uint8_t buf[32] = {};
            int resp = NPU_SIM_AXI_OKAY;
            if (fault_addr != 0 && beat_base <= fault_addr && fault_addr < beat_base + beat_sz) {
                resp = NPU_SIM_AXI_SLVERR;
            } else if (rd_cb != nullptr) {
                resp = rd_cb(mem_user_ctx, beat_base, buf, beat_sz);
            }
            // Place beat bytes into aligned lane offset within bus beat
            uint8_t bus_buf[32] = {};
            const uint32_t lane_off = static_cast<uint32_t>(beat_base % kAxiBeatBytes);
            std::memcpy(bus_buf + lane_off, buf, std::min<uint32_t>(beat_sz, kAxiBeatBytes - lane_off));
            write_rdata_bytes(bus_buf);
            dut->m_axi_rid    = rt.id;
            dut->m_axi_rresp  = static_cast<uint8_t>(resp & 0x3);
            dut->m_axi_rlast  = (rt.beat_idx == rt.len) ? 1 : 0;
            dut->m_axi_rvalid = 1;
        } else {
            dut->m_axi_rvalid = 0;
            dut->m_axi_rlast  = 0;
            dut->m_axi_rresp  = 0;
        }

        // Drive B channel
        if (!wr_q.empty() && wr_q.front().w_done && wr_q.front().b_delay_rem == 0) {
            dut->m_axi_bid    = wr_q.front().id;
            dut->m_axi_bresp  = static_cast<uint8_t>(wr_q.front().resp & 0x3);
            dut->m_axi_bvalid = 1;
        } else {
            dut->m_axi_bvalid = 0;
            dut->m_axi_bresp  = 0;
        }
    }

    void tick_axi_slave_on_posedge() {
        if (!dut->rst_n) return;
        sample_checker();

        // Capture AR handshake
        if (dut->m_axi_arvalid && dut->m_axi_arready) {
            RdTxn rt{};
            rt.id        = dut->m_axi_arid;
            rt.addr      = dut->m_axi_araddr;
            rt.len       = dut->m_axi_arlen;
            rt.size      = dut->m_axi_arsize;
            rt.beat_idx  = 0;
            rt.delay_rem = rand_delay();
            rd_q.push_back(rt);
        }
        // Advance R handshake
        if (dut->m_axi_rvalid && dut->m_axi_rready && !rd_q.empty()) {
            RdTxn &rt = rd_q.front();
            if (rt.beat_idx >= rt.len) {
                rd_q.pop_front();
            } else {
                rt.beat_idx++;
            }
        } else if (!rd_q.empty() && rd_q.front().delay_rem > 0) {
            rd_q.front().delay_rem--;
        }

        // Capture AW handshake
        if (dut->m_axi_awvalid && dut->m_axi_awready) {
            WrTxn wt{};
            wt.id          = dut->m_axi_awid;
            wt.addr        = dut->m_axi_awaddr;
            wt.len         = dut->m_axi_awlen;
            wt.size        = dut->m_axi_awsize;
            wt.beat_idx    = 0;
            wt.w_done      = false;
            wt.b_delay_rem = rand_delay();
            wt.resp        = NPU_SIM_AXI_OKAY;
            wr_q.push_back(std::move(wt));
        }
        // Capture W handshake & decompose WSTRB into contiguous byte spans
        if (dut->m_axi_wvalid && dut->m_axi_wready && !wr_q.empty() && !wr_q.front().w_done) {
            WrTxn &wt = wr_q.front();
            const uint32_t beat_sz = 1u << wt.size;
            const uint64_t bus_aligned =
                ((wt.addr & ~(static_cast<uint64_t>(beat_sz) - 1u)) +
                 static_cast<uint64_t>(wt.beat_idx) * beat_sz) &
                ~(static_cast<uint64_t>(kAxiBeatBytes) - 1u);
            uint8_t wbytes[32] = {};
            read_wdata_bytes(wbytes);
            const uint32_t strb = static_cast<uint32_t>(dut->m_axi_wstrb);

            uint32_t i = 0;
            while (i < kAxiBeatBytes) {
                if (((strb >> i) & 1u) == 0u) {
                    i++;
                    continue;
                }
                uint32_t start = i;
                while (i < kAxiBeatBytes && ((strb >> i) & 1u) != 0u) {
                    i++;
                }
                WrSpan sp{};
                sp.paddr48 = bus_aligned + start;
                sp.data.assign(wbytes + start, wbytes + i);
                wt.spans.push_back(std::move(sp));
            }

            wt.beat_idx++;
            if (dut->m_axi_wlast) {
                wt.w_done = true;
                // Check fault address or invoke write callback
                for (const WrSpan &sp : wt.spans) {
                    if (fault_addr != 0 && sp.paddr48 <= fault_addr &&
                        fault_addr < sp.paddr48 + sp.data.size()) {
                        wt.resp = NPU_SIM_AXI_SLVERR;
                    } else if (wr_cb != nullptr && wt.resp == NPU_SIM_AXI_OKAY) {
                        int r = wr_cb(mem_user_ctx, sp.paddr48, sp.data.data(), sp.data.size());
                        if (r != NPU_SIM_AXI_OKAY) wt.resp = r;
                    }
                }
            }
        }
        // Advance B handshake & fire Epoch Scoreboard hook
        if (dut->m_axi_bvalid && dut->m_axi_bready && !wr_q.empty()) {
            const WrTxn &wt = wr_q.front();
            if (bresp_hook != nullptr && wt.resp == NPU_SIM_AXI_OKAY) {
                for (const WrSpan &sp : wt.spans) {
                    bresp_hook(bresp_user_ctx, sp.paddr48, sp.data.data(), sp.data.size());
                }
            }
            wr_q.pop_front();
        } else if (!wr_q.empty() && wr_q.front().w_done && wr_q.front().b_delay_rem > 0) {
            wr_q.front().b_delay_rem--;
        }
    }

    void step_one_cycle() {
        if (!dual_clk) {
            tick_axi_slave_before_posedge();
            dut->clk_core = 0;
            dut->clk_axi  = 0;
            dut->eval();
#if VM_TRACE_FST
            if (tfp) tfp->dump(cycle * 2);
#endif
            tick_axi_slave_on_posedge();
            dut->clk_core = 1;
            dut->clk_axi  = 1;
            dut->eval();
#if VM_TRACE_FST
            if (tfp) tfp->dump(cycle * 2 + 1);
#endif
            cycle++;
            return;
        }

        // True asynchronous dual-clock discrete-event stepping (coprime clk_core : clk_axi)
        while (true) {
            uint64_t t = std::min(next_core_edge, next_axi_edge);
            sim_time = t;
            bool do_core = (next_core_edge == t);
            bool do_axi  = (next_axi_edge  == t);
            bool axi_rising  = do_axi && (dut->clk_axi == 0);
            bool axi_falling = do_axi && (dut->clk_axi == 1);

            if (axi_rising) {
                if (!axi_driven) {
                    tick_axi_slave_before_posedge();
                    dut->eval();
                    axi_driven = true;
                }
                tick_axi_slave_on_posedge();
                dut->clk_axi = 1;
                if (do_core) dut->clk_core = dut->clk_core ? 0 : 1;
                dut->eval();
#if VM_TRACE_FST
                if (tfp) tfp->dump(sim_time);
#endif
                if (do_core) next_core_edge += half_core;
                next_axi_edge += half_axi;
                axi_driven = false;
                cycle++;
                return;
            }

            if (axi_falling) {
                dut->clk_axi = 0;
                if (do_core) dut->clk_core = dut->clk_core ? 0 : 1;
                tick_axi_slave_before_posedge();
                dut->eval();
#if VM_TRACE_FST
                if (tfp) tfp->dump(sim_time);
#endif
                if (do_core) next_core_edge += half_core;
                next_axi_edge += half_axi;
                axi_driven = true;
            } else if (do_core) {
                dut->clk_core = dut->clk_core ? 0 : 1;
                dut->eval();
#if VM_TRACE_FST
                if (tfp) tfp->dump(sim_time);
#endif
                next_core_edge += half_core;
            }
        }
    }
};

void parse_cfg(const char *cfg, SimHandle *h, std::string &fst_path) {
    if (!cfg || !*cfg) return;
    std::string s(cfg);
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        if (comma == std::string::npos) comma = s.size();
        std::string kv = s.substr(pos, comma - pos);
        size_t eq = kv.find('=');
        if (eq != std::string::npos) {
            std::string k = kv.substr(0, eq);
            std::string v = kv.substr(eq + 1);
            if (k == "fst") {
                fst_path = v;
            } else if (k == "cov") {
                h->cov_path = v;
            } else if (k == "inject_slverr_addr" || k == "fault_addr") {
                h->fault_addr = std::strtoull(v.c_str(), nullptr, 0);
            } else if (k == "rand_reset") {
                h->rand_reset = static_cast<int>(std::strtol(v.c_str(), nullptr, 0));
            } else if (k == "rand_seed") {
                h->rand_seed = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 0));
            } else if (k == "seed") {
                h->rng_state = std::strtoull(v.c_str(), nullptr, 0);
                if (h->rng_state == 0) h->rng_state = 1;
            } else if (k == "max_stall") {
                h->max_stall_cyc = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 0));
            } else if (k == "axi_check") {
                h->checker.set_enabled(std::strtol(v.c_str(), nullptr, 0) != 0);
            } else if (k == "core_freq") {
                h->core_freq = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 0));
            } else if (k == "axi_freq") {
                h->axi_freq = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 0));
            }
        }
        pos = comma + 1;
    }
}

}  // namespace

extern "C" {

int npu_sim_create(const char *cfg, void **out_h) {
    if (!out_h) return -1;
    auto *h = new SimHandle();
    std::string fst_path;
    parse_cfg(cfg, h, fst_path);

    h->vctx = new VerilatedContext();
    if (h->rand_reset >= 0) {
        h->vctx->randReset(h->rand_reset);
    }
    if (h->rand_seed != 0) {
        h->vctx->randSeed(h->rand_seed);
    }
    h->dut = new Vnpu_top(h->vctx);
#if VM_TRACE_FST
    if (!fst_path.empty()) {
        h->vctx->traceEverOn(true);
        h->tfp = new VerilatedFstC();
        h->dut->trace(h->tfp, 99);
        h->tfp->open(fst_path.c_str());
    }
#endif

    // Initialize AXI4-Lite slave inputs and drive explicit 1->0 negedge rst_n
    h->dut->clk_core       = 0;
    h->dut->clk_axi        = 0;
    h->dut->rst_n          = 1;
    h->dut->s_axil_awaddr  = 0;
    h->dut->s_axil_awprot  = 0;
    h->dut->s_axil_awvalid = 0;
    h->dut->s_axil_wdata   = 0;
    h->dut->s_axil_wstrb   = 0xF;
    h->dut->s_axil_wvalid  = 0;
    h->dut->s_axil_bready  = 1;
    h->dut->s_axil_araddr  = 0;
    h->dut->s_axil_arprot  = 0;
    h->dut->s_axil_arvalid = 0;
    h->dut->s_axil_rready  = 1;
    h->dut->eval();
    h->dut->rst_n          = 0;
    h->dut->eval();

    if (h->core_freq > 0 && h->axi_freq > 0 && h->core_freq != h->axi_freq) {
        h->dual_clk       = true;
        h->half_core      = h->axi_freq;
        h->half_axi       = h->core_freq;
        h->sim_time       = 0;
        h->next_core_edge = h->half_core;
        h->next_axi_edge  = h->half_axi;
        h->axi_driven     = false;
    }

    // 4-cycle active-low rst_n reset sequence (#23 P0-2); extended for dual-clock synchronizers
    int rst_cycs = 4;
    if (h->dual_clk) {
        uint32_t ratio_ceil = (h->axi_freq + h->core_freq - 1u) / h->core_freq;
        rst_cycs = static_cast<int>(std::max<uint32_t>(8u, 6u * ratio_ceil));
    }
    for (int i = 0; i < rst_cycs; ++i) h->step_one_cycle();
    h->dut->rst_n = 1;
    for (int i = 0; i < rst_cycs; ++i) h->step_one_cycle();
    h->rd_q.clear();
    h->wr_q.clear();
    h->checker.reset();

    *out_h = static_cast<void *>(h);
    return 0;
}

void npu_sim_destroy(void *handle) {
    if (!handle) return;
    auto *h = static_cast<SimHandle *>(handle);
#if VM_COVERAGE
    if (!h->cov_path.empty() && h->vctx != nullptr) {
        h->vctx->coveragep()->write(h->cov_path.c_str());
    }
#endif
#if VM_TRACE_FST
    if (h->tfp) {
        h->tfp->close();
        delete h->tfp;
    }
#endif
    delete h->dut;
    delete h->vctx;
    delete h;
}

int npu_sim_register_mem_cbs(void *handle, void *user_ctx,
                             npu_sim_ddr_read_fn rd, npu_sim_ddr_write_fn wr) {
    if (!handle || !rd || !wr) return -1;
    auto *h = static_cast<SimHandle *>(handle);
    h->mem_user_ctx = user_ctx;
    h->rd_cb = rd;
    h->wr_cb = wr;
    return 0;
}

int npu_sim_register_bresp_hook(void *handle, void *user_ctx, npu_sim_bresp_hook_fn hook) {
    if (!handle) return -1;
    auto *h = static_cast<SimHandle *>(handle);
    h->bresp_user_ctx = user_ctx;
    h->bresp_hook = hook;
    return 0;
}

int npu_sim_mmio_write32(void *handle, uint32_t offset, uint32_t val) {
    if (!handle) return -1;
    auto *h = static_cast<SimHandle *>(handle);
    h->dut->s_axil_awaddr  = static_cast<uint16_t>(offset & 0xFFFFu);
    h->dut->s_axil_awvalid = 1;
    h->dut->s_axil_wdata   = val;
    h->dut->s_axil_wstrb   = 0xF;
    h->dut->s_axil_wvalid  = 1;
    h->dut->s_axil_bready  = 1;
    h->dut->eval();

    bool aw_done = false, w_done = false;
    for (int cyc = 0; cyc < 512; ++cyc) {
        bool aw_hs = (!aw_done && h->dut->s_axil_awvalid && h->dut->s_axil_awready);
        bool w_hs  = (!w_done  && h->dut->s_axil_wvalid  && h->dut->s_axil_wready);
        bool b_hs  = (h->dut->s_axil_bvalid && h->dut->s_axil_bready);
        int  b_resp = h->dut->s_axil_bresp;
        h->step_one_cycle();
        if (aw_hs) {
            aw_done = true;
            h->dut->s_axil_awvalid = 0;
        }
        if (w_hs) {
            w_done = true;
            h->dut->s_axil_wvalid = 0;
        }
        if (b_hs) {
            h->dut->eval();
            return (b_resp == 0) ? 0 : -6;
        }
        h->dut->eval();
    }
    h->dut->s_axil_awvalid = 0;
    h->dut->s_axil_wvalid  = 0;
    return -5;
}

int npu_sim_mmio_read32(void *handle, uint32_t offset, uint32_t *out_val) {
    if (!handle || !out_val) return -1;
    auto *h = static_cast<SimHandle *>(handle);
    h->dut->s_axil_araddr  = static_cast<uint16_t>(offset & 0xFFFFu);
    h->dut->s_axil_arvalid = 1;
    h->dut->s_axil_rready  = 1;
    h->dut->eval();

    bool ar_done = false;
    for (int cyc = 0; cyc < 512; ++cyc) {
        bool ar_hs = (!ar_done && h->dut->s_axil_arvalid && h->dut->s_axil_arready);
        bool r_hs  = (h->dut->s_axil_rvalid && h->dut->s_axil_rready);
        uint32_t r_data = h->dut->s_axil_rdata;
        int      r_resp = h->dut->s_axil_rresp;
        h->step_one_cycle();
        if (ar_hs) {
            ar_done = true;
            h->dut->s_axil_arvalid = 0;
        }
        if (r_hs) {
            *out_val = r_data;
            h->dut->eval();
            return (r_resp == 0) ? 0 : -6;
        }
        h->dut->eval();
    }
    h->dut->s_axil_arvalid = 0;
    return -5;
}

int npu_sim_step_cycles(void *handle, uint64_t n_cycles) {
    if (!handle) return -1;
    auto *h = static_cast<SimHandle *>(handle);
    for (uint64_t i = 0; i < n_cycles; ++i) h->step_one_cycle();
    return 0;
}

int npu_sim_step_until_irq(void *handle, uint64_t max_cycles, int *out_irq, uint64_t *out_cycles) {
    if (!handle) return -1;
    auto *h = static_cast<SimHandle *>(handle);
    uint64_t start = h->cycle;
    for (uint64_t i = 0; i < max_cycles; ++i) {
        if (h->dut->irq_out) {
            h->checker.check_drained(h->cycle, "IRQ");
            if (out_irq) *out_irq = 1;
            if (out_cycles) *out_cycles = h->cycle - start;
            return 0;
        }
        h->step_one_cycle();
    }
    if (out_irq) *out_irq = 0;
    if (out_cycles) *out_cycles = h->cycle - start;
    return -5;  // NPU_ERR_TIMEOUT
}

void npu_sim_set_axi_profile(void *handle, uint32_t seed, uint32_t max_stall_cyc, uint64_t fault_addr_or_0) {
    if (!handle) return;
    auto *h = static_cast<SimHandle *>(handle);
    h->rng_state = seed ? seed : 1u;
    h->max_stall_cyc = max_stall_cyc;
    h->fault_addr = fault_addr_or_0;
}

uint32_t npu_sim_get_axi_violations(void *handle) {
    if (!handle) return 0xFFFFFFFFu;
    return static_cast<SimHandle *>(handle)->checker.violations();
}

}  // extern "C"
