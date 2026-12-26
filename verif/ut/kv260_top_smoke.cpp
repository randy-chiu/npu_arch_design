/* Pure C++ Verilator Top-Level Wrapper Smoke Test for rtl/soc_top/npu_kv260_top.sv.
 * Design-Doc: verif/docs/4.1_hw_dv_lld.md
 * Sections: §1.0, §3.1, §3.2, §3.3, §6.3
 * Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
 *
 * Verifies KV260_ITER1_K2 wrapper (PHYS_K0=2, L1=256KB, AXI4=128-bit, 48-bit addr):
 *   1. ap_clk / ap_rst_n active-low reset polarity (outputs idle & irq_out==0 during reset).
 *   2. 32-bit s_axil_* MMIO: CSU_ISA_VER, CSU_CAP_MASK_LO/HI, CSU_SKU_GEOM,
 *      all 8 x 48-bit EXT_BASE[0..7] roundtrip (>4GB), CMD_BASE/CMD_LEN/IRQ_ENABLE/DOORBELL.
 *   3. 128-bit m_axi_* Master with Axi4ProtocolChecker (16B beat, 0 protocol violations,
 *      48-bit upper address bits intact on AR & AW, randomized backpressure).
 *   4. Full end-to-end GEMM (16x24 * 24x16 INT8) + PPU (scale/shift/zp/ReLU) + TMA_ST
 *      bit-exact 0-ULP output check, irq_out assertion, and RW1C IRQ clear dropping irq_out.
 *   5. Mid-run ap_rst_n active-low reset polarity & post-reset clean execution recovery.
 */
#include "Vnpu_kv260_top.h"
#include "axi4_protocol_checker.hpp"
#include "npu_isa_v1.h"
#include "verilated.h"
#if VM_COVERAGE
#include "verilated_cov.h"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kAxiBeatBytes = 16u;  // 128-bit m_axi_* on KV260 HP0

struct SparseDdr {
    std::map<uint64_t, std::vector<uint8_t>> pages;

    void read(uint64_t paddr, uint8_t *dst, size_t len) const {
        size_t pos = 0;
        while (pos < len) {
            uint64_t pg = (paddr + pos) >> 12;
            size_t off = static_cast<size_t>((paddr + pos) & 0xFFFu);
            size_t chunk = std::min<size_t>(4096u - off, len - pos);
            auto it = pages.find(pg);
            if (it == pages.end()) {
                std::memset(dst + pos, 0, chunk);
            } else {
                std::memcpy(dst + pos, it->second.data() + off, chunk);
            }
            pos += chunk;
        }
    }

    void write(uint64_t paddr, const uint8_t *src, size_t len) {
        size_t pos = 0;
        while (pos < len) {
            uint64_t pg = (paddr + pos) >> 12;
            size_t off = static_cast<size_t>((paddr + pos) & 0xFFFu);
            size_t chunk = std::min<size_t>(4096u - off, len - pos);
            auto &buf = pages[pg];
            if (buf.empty()) buf.assign(4096u, 0);
            std::memcpy(buf.data() + off, src + pos, chunk);
            pos += chunk;
        }
    }
};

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
    std::vector<WrSpan> spans;
};

struct Kv260Sim {
    VerilatedContext *vctx = nullptr;
    Vnpu_kv260_top   *dut  = nullptr;
    SparseDdr        *ddr  = nullptr;
    npu_verif::Axi4ProtocolChecker checker{kAxiBeatBytes, true};

    uint64_t cycle = 0;
    uint64_t rng_state = 0x51A7BEEFCAFE1234ULL;
    uint32_t max_stall = 3;

    // Telemetry proving 128-bit beat and 48-bit addressing through npu_kv260_top wrapper
    uint64_t ar_hs_count = 0;
    uint64_t aw_hs_count = 0;
    uint64_t ar_16b_count = 0;
    uint64_t aw_16b_count = 0;
    uint64_t ar_high48_count = 0;
    uint64_t aw_high48_count = 0;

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
        return max_stall ? (next_rand() % (max_stall + 1u)) : 0u;
    }

    bool should_stall() {
        return max_stall && ((next_rand() % 4u) == 0u);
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
        std::memcpy(snap.wdata, dut->m_axi_wdata.data(), kAxiBeatBytes);
        snap.bvalid  = dut->m_axi_bvalid;
        snap.bready  = dut->m_axi_bready;
        snap.bid     = dut->m_axi_bid;
        checker.check_cycle(cycle, snap);
    }

    void axi_before_posedge() {
        if (!dut->ap_rst_n) {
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
        dut->m_axi_arready = (rd_q.size() < 16 && !should_stall()) ? 1 : 0;
        dut->m_axi_awready = (wr_q.size() < 16 && !should_stall()) ? 1 : 0;
        bool has_active_w = !wr_q.empty() && !wr_q.front().w_done;
        dut->m_axi_wready = (has_active_w && !should_stall()) ? 1 : 0;

        if (!rd_q.empty() && rd_q.front().delay_rem == 0) {
            RdTxn &rt = rd_q.front();
            const uint32_t beat_sz = 1u << rt.size;
            const uint64_t beat_base = (rt.addr & ~(static_cast<uint64_t>(beat_sz) - 1u)) +
                                       static_cast<uint64_t>(rt.beat_idx) * beat_sz;
            uint8_t buf[16] = {};
            ddr->read(beat_base, buf, beat_sz);
            uint8_t bus_buf[16] = {};
            const uint32_t lane_off = static_cast<uint32_t>(beat_base % kAxiBeatBytes);
            std::memcpy(bus_buf + lane_off, buf, std::min<uint32_t>(beat_sz, kAxiBeatBytes - lane_off));
            std::memcpy(dut->m_axi_rdata.data(), bus_buf, kAxiBeatBytes);
            dut->m_axi_rid    = rt.id;
            dut->m_axi_rresp  = 0;
            dut->m_axi_rlast  = (rt.beat_idx == rt.len) ? 1 : 0;
            dut->m_axi_rvalid = 1;
        } else {
            dut->m_axi_rvalid = 0;
            dut->m_axi_rlast  = 0;
            dut->m_axi_rresp  = 0;
        }

        if (!wr_q.empty() && wr_q.front().w_done && wr_q.front().b_delay_rem == 0) {
            dut->m_axi_bid    = wr_q.front().id;
            dut->m_axi_bresp  = 0;
            dut->m_axi_bvalid = 1;
        } else {
            dut->m_axi_bvalid = 0;
            dut->m_axi_bresp  = 0;
        }
    }

    void axi_on_posedge() {
        if (!dut->ap_rst_n) return;
        sample_checker();

        if (dut->m_axi_arvalid && dut->m_axi_arready) {
            RdTxn rt{};
            rt.id        = dut->m_axi_arid;
            rt.addr      = dut->m_axi_araddr;
            rt.len       = dut->m_axi_arlen;
            rt.size      = dut->m_axi_arsize;
            rt.beat_idx  = 0;
            rt.delay_rem = rand_delay();
            rd_q.push_back(rt);
            ar_hs_count++;
            if (rt.size == 4u) ar_16b_count++;
            if ((rt.addr >> 32) != 0ULL) ar_high48_count++;
        }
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

        if (dut->m_axi_awvalid && dut->m_axi_awready) {
            WrTxn wt{};
            wt.id          = dut->m_axi_awid;
            wt.addr        = dut->m_axi_awaddr;
            wt.len         = dut->m_axi_awlen;
            wt.size        = dut->m_axi_awsize;
            wt.beat_idx    = 0;
            wt.w_done      = false;
            wt.b_delay_rem = rand_delay();
            wr_q.push_back(std::move(wt));
            aw_hs_count++;
            if (dut->m_axi_awsize == 4u) aw_16b_count++;
            if ((dut->m_axi_awaddr >> 32) != 0ULL) aw_high48_count++;
        }
        if (dut->m_axi_wvalid && dut->m_axi_wready && !wr_q.empty() && !wr_q.front().w_done) {
            WrTxn &wt = wr_q.front();
            const uint32_t beat_sz = 1u << wt.size;
            const uint64_t bus_aligned =
                ((wt.addr & ~(static_cast<uint64_t>(beat_sz) - 1u)) +
                 static_cast<uint64_t>(wt.beat_idx) * beat_sz) &
                ~(static_cast<uint64_t>(kAxiBeatBytes) - 1u);
            uint8_t wbytes[16] = {};
            std::memcpy(wbytes, dut->m_axi_wdata.data(), kAxiBeatBytes);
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
                for (const WrSpan &sp : wt.spans) {
                    ddr->write(sp.paddr48, sp.data.data(), sp.data.size());
                }
            }
        }
        if (dut->m_axi_bvalid && dut->m_axi_bready && !wr_q.empty()) {
            wr_q.pop_front();
        } else if (!wr_q.empty() && wr_q.front().w_done && wr_q.front().b_delay_rem > 0) {
            wr_q.front().b_delay_rem--;
        }
    }

    void step() {
        axi_before_posedge();
        dut->ap_clk = 0;
        dut->eval();
        axi_on_posedge();
        dut->ap_clk = 1;
        dut->eval();
        cycle++;
    }

    bool mmio_write32(uint32_t offset, uint32_t val) {
        dut->s_axil_awaddr  = static_cast<uint16_t>(offset & 0xFFFFu);
        dut->s_axil_awprot  = 0;
        dut->s_axil_awvalid = 1;
        dut->s_axil_wdata   = val;
        dut->s_axil_wstrb   = 0xF;
        dut->s_axil_wvalid  = 1;
        dut->s_axil_bready  = 1;
        dut->eval();

        bool aw_done = false, w_done = false;
        for (int cyc = 0; cyc < 512; ++cyc) {
            bool aw_hs = (!aw_done && dut->s_axil_awvalid && dut->s_axil_awready);
            bool w_hs  = (!w_done && dut->s_axil_wvalid && dut->s_axil_wready);
            bool b_hs  = (dut->s_axil_bvalid && dut->s_axil_bready);
            int b_resp = dut->s_axil_bresp;
            step();
            if (aw_hs) {
                aw_done = true;
                dut->s_axil_awvalid = 0;
            }
            if (w_hs) {
                w_done = true;
                dut->s_axil_wvalid = 0;
            }
            if (b_hs) {
                dut->eval();
                return b_resp == 0;
            }
            dut->eval();
        }
        dut->s_axil_awvalid = 0;
        dut->s_axil_wvalid  = 0;
        return false;
    }

    bool mmio_read32(uint32_t offset, uint32_t *out_val) {
        dut->s_axil_araddr  = static_cast<uint16_t>(offset & 0xFFFFu);
        dut->s_axil_arprot  = 0;
        dut->s_axil_arvalid = 1;
        dut->s_axil_rready  = 1;
        dut->eval();

        bool ar_done = false;
        for (int cyc = 0; cyc < 512; ++cyc) {
            bool ar_hs = (!ar_done && dut->s_axil_arvalid && dut->s_axil_arready);
            bool r_hs  = (dut->s_axil_rvalid && dut->s_axil_rready);
            uint32_t r_data = dut->s_axil_rdata;
            int r_resp = dut->s_axil_rresp;
            step();
            if (ar_hs) {
                ar_done = true;
                dut->s_axil_arvalid = 0;
            }
            if (r_hs) {
                *out_val = r_data;
                dut->eval();
                return r_resp == 0;
            }
            dut->eval();
        }
        dut->s_axil_arvalid = 0;
        return false;
    }

    bool wait_irq(uint64_t max_cycles) {
        for (uint64_t i = 0; i < max_cycles; ++i) {
            if (dut->irq_out) {
                checker.check_drained(cycle, "KV260_IRQ");
                return true;
            }
            step();
        }
        return false;
    }
};

uint64_t enc(uint8_t cls, uint8_t op, uint8_t flags, uint16_t dst, uint16_t src0, uint16_t src1) {
    return (static_cast<uint64_t>(cls & 0xFu) << 60) |
           (static_cast<uint64_t>(op & 0x3Fu) << 54) |
           (static_cast<uint64_t>(flags & 0x3Fu) << 48) |
           (static_cast<uint64_t>(dst) << 32) |
           (static_cast<uint64_t>(src0) << 16) |
           static_cast<uint64_t>(src1);
}

uint64_t enc_cfg(uint8_t csr_id, uint64_t imm48) {
    return (static_cast<uint64_t>(NPU_CLASS_CFG) << 60) |
           (static_cast<uint64_t>(NPU_OP_CFG_SETI) << 54) |
           (static_cast<uint64_t>(csr_id & 0x3Fu) << 48) |
           (imm48 & 0xFFFFFFFFFFFFULL);
}

std::vector<uint8_t> pack_fractal_b(const std::vector<int8_t> &b_mat, int k_tiles, int n_tiles) {
    int n_pad = n_tiles * 16;
    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(k_tiles) * n_tiles * 128);
    for (int kt = 0; kt < k_tiles; ++kt) {
        for (int nt = 0; nt < n_tiles; ++nt) {
            for (int k0 = 0; k0 < 8; ++k0) {
                for (int n0 = 0; n0 < 16; ++n0) {
                    out.push_back(static_cast<uint8_t>(b_mat[(kt * 8 + k0) * n_pad + (nt * 16 + n0)]));
                }
            }
        }
    }
    return out;
}

int64_t shift_round_rne(int64_t val, uint8_t shift) {
    if (shift == 0) return val;
    bool neg = val < 0;
    uint64_t mag = neg ? static_cast<uint64_t>(-val) : static_cast<uint64_t>(val);
    uint64_t quot = mag >> shift;
    uint64_t rem = mag & ((1ULL << shift) - 1ULL);
    uint64_t half = 1ULL << (shift - 1);
    bool inc = (rem > half) || ((rem == half) && ((quot & 1ULL) != 0ULL));
    uint64_t rmag = quot + (inc ? 1ULL : 0ULL);
    return neg ? -static_cast<int64_t>(rmag) : static_cast<int64_t>(rmag);
}

int8_t ppu_relu_ref(int32_t acc, int32_t bias, uint16_t scale, uint8_t shift, int16_t zp) {
    int64_t v0 = static_cast<int64_t>(acc) + static_cast<int64_t>(bias);
    int64_t prod = v0 * static_cast<int64_t>(scale);
    int64_t q = shift_round_rne(prod, shift) + static_cast<int64_t>(zp);
    int64_t a = (q > static_cast<int64_t>(zp)) ? q : static_cast<int64_t>(zp);  // ReLU wrt zp
    a = std::max<int64_t>(-128, std::min<int64_t>(127, a));
    return static_cast<int8_t>(a);
}

#define CHECK_EQ(a, b, msg)                                                                  \
    do {                                                                                     \
        if ((a) != (b)) {                                                                    \
            std::fprintf(stderr, "FAIL [KV260 %s]: got 0x%llx expected 0x%llx\n", (msg),     \
                         (unsigned long long)(a), (unsigned long long)(b));                  \
            return 1;                                                                        \
        }                                                                                    \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [KV260 %s]\n", (msg));                                \
            return 1;                                                                        \
        }                                                                                    \
    } while (0)

}  // namespace

int main(int argc, char **argv) {
    std::string cov_path;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a.rfind("cov=", 0) == 0) {
            cov_path = a.substr(4);
        }
    }

    SparseDdr ddr;
    Kv260Sim sim;
    sim.ddr = &ddr;
    sim.vctx = new VerilatedContext();
    sim.dut = new Vnpu_kv260_top(sim.vctx);

    // -------------------------------------------------------------------------
    // 1. Active-low ap_rst_n polarity check (assert 0 -> outputs idle & irq_out==0)
    // -------------------------------------------------------------------------
    sim.dut->ap_clk         = 0;
    sim.dut->ap_rst_n       = 1;
    sim.dut->s_axil_awaddr  = 0;
    sim.dut->s_axil_awprot  = 0;
    sim.dut->s_axil_awvalid = 0;
    sim.dut->s_axil_wdata   = 0;
    sim.dut->s_axil_wstrb   = 0xF;
    sim.dut->s_axil_wvalid  = 0;
    sim.dut->s_axil_bready  = 1;
    sim.dut->s_axil_araddr  = 0;
    sim.dut->s_axil_arprot  = 0;
    sim.dut->s_axil_arvalid = 0;
    sim.dut->s_axil_rready  = 1;
    sim.dut->eval();

    sim.dut->ap_rst_n = 0;
    sim.dut->eval();
    for (int i = 0; i < 6; ++i) {
        sim.step();
        CHECK_EQ(sim.dut->irq_out, 0u, "ap_rst_n=0 irq_out must be 0");
        CHECK_EQ(sim.dut->m_axi_arvalid, 0u, "ap_rst_n=0 m_axi_arvalid must be 0");
        CHECK_EQ(sim.dut->m_axi_awvalid, 0u, "ap_rst_n=0 m_axi_awvalid must be 0");
        CHECK_EQ(sim.dut->m_axi_wvalid, 0u, "ap_rst_n=0 m_axi_wvalid must be 0");
        CHECK_EQ(sim.dut->s_axil_bvalid, 0u, "ap_rst_n=0 s_axil_bvalid must be 0");
        CHECK_EQ(sim.dut->s_axil_rvalid, 0u, "ap_rst_n=0 s_axil_rvalid must be 0");
    }
    sim.dut->ap_rst_n = 1;
    for (int i = 0; i < 4; ++i) sim.step();
    sim.checker.reset();

    // -------------------------------------------------------------------------
    // 2. 32-bit s_axil_* CSU identity & 48-bit EXT_BASE[0..7] roundtrip
    // -------------------------------------------------------------------------
    uint32_t v = 0;
    CHECK_TRUE(sim.mmio_read32(CSU_ISA_VER, &v), "read CSU_ISA_VER");
    CHECK_EQ(v, 0x01010000u, "CSU_ISA_VER");
    CHECK_TRUE(sim.mmio_read32(CSU_CAP_MASK_LO, &v), "read CSU_CAP_MASK_LO");
    CHECK_EQ(v, 0x00000021u, "CSU_CAP_MASK_LO (CAP_INT8 | CAP_IM2COL)");
    CHECK_TRUE(sim.mmio_read32(CSU_CAP_MASK_HI, &v), "read CSU_CAP_MASK_HI");
    CHECK_EQ(v, 0x00000000u, "CSU_CAP_MASK_HI");
    CHECK_TRUE(sim.mmio_read32(CSU_SKU_GEOM, &v), "read CSU_SKU_GEOM");
    CHECK_EQ(v, 0x10400448u, "CSU_SKU_GEOM");

    // 48-bit addresses covering bits [47:32] (verifying no 32-bit truncation / bit-swap)
    const uint64_t ext_bases[8] = {
        0x00A110000000ULL,  // B0: fractal weights (>4GB, high bits 0x00A1)
        0x00B220000000ULL,  // B1: bias table
        0x00C330000000ULL,  // B2: spare
        0x00D440000000ULL,  // B3: spare
        0x00E550000000ULL,  // B4: activations
        0x00F660000000ULL,  // B5: outputs
        0x007770000000ULL,  // B6: spare
        0xABCD80000000ULL,  // B7: top bit 47 set!
    };
    for (uint32_t k = 0; k < 8; ++k) {
        CHECK_TRUE(sim.mmio_write32(CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE,
                                    static_cast<uint32_t>(ext_bases[k] & 0xFFFFFFFFULL)),
                   "write EXT_BASE_LO");
        CHECK_TRUE(sim.mmio_write32(CSU_EXT_BASE0_HI + k * CSU_EXT_BASE_STRIDE,
                                    static_cast<uint32_t>((ext_bases[k] >> 32) & 0xFFFFULL)),
                   "write EXT_BASE_HI");
        uint32_t lo = 0, hi = 0;
        CHECK_TRUE(sim.mmio_read32(CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE, &lo), "read EXT_BASE_LO");
        CHECK_TRUE(sim.mmio_read32(CSU_EXT_BASE0_HI + k * CSU_EXT_BASE_STRIDE, &hi), "read EXT_BASE_HI");
        CHECK_EQ(((static_cast<uint64_t>(hi) << 32) | lo), ext_bases[k], "EXT_BASE 48-bit roundtrip");
    }

    // -------------------------------------------------------------------------
    // 3. Full GEMM (16x24 * 24x16 INT8, PHYS_K0=2 folded) + PPU (Bias+Quant+ReLU)
    //    + TMA_ST to 48-bit address crossing 4KB boundary on 128-bit m_axi_*
    // -------------------------------------------------------------------------
    constexpr int M = 16, N = 16, K = 24, Kt = 3;
    std::vector<int8_t> A(M * K), B(K * N);
    std::vector<int32_t> bias(N);
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            A[m * K + k] = static_cast<int8_t>(((m * 7 - k * 5 + 3) % 21) - 10);
    for (int k = 0; k < K; ++k)
        for (int n = 0; n < N; ++n)
            B[k * N + n] = static_cast<int8_t>(((k * 3 + n * 11 - 7) % 19) - 9);
    for (int n = 0; n < N; ++n)
        bias[n] = (n - 7) * 40;

    auto B_frac = pack_fractal_b(B, Kt, 1);
    ddr.write(ext_bases[4] + 0x0FF0ULL, reinterpret_cast<const uint8_t *>(A.data()), A.size());  // crosses 4KB!
    ddr.write(ext_bases[0] + 0x0100ULL, B_frac.data(), B_frac.size());
    ddr.write(ext_bases[1] + 0x0200ULL, reinterpret_cast<const uint8_t *>(bias.data()), bias.size() * 4);

    // Output buffer crosses 4KB boundary at +0x0FA0 with leading/trailing 0xA5 sentinels
    const uint64_t out_off = 0x0FA0ULL;
    std::vector<uint8_t> sentinel(M * N + 64, 0xA5);
    ddr.write(ext_bases[5] + out_off - 32, sentinel.data(), sentinel.size());

    const uint16_t ppu_scale = 3;
    const uint8_t  ppu_shift = 4;
    const int16_t  ppu_zp = -5;

    std::vector<uint64_t> prog = {
        // Load A (16 rows x 24B, l1_stride=1) -> L1 0x0000
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (24ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (24ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, (1u << 5) | 4, 0x0000, 0, 0x0FF0),
        // Load B_frac (3 rows x 128B, l1_stride=4) -> L1 0x0800
        enc_cfg(CSR_TMA_LD_SHAPE, (3ULL << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0x0100),
        // Load 16 x INT32 bias (64B = 2 lines) -> L1 0x0900
        enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 1, 0x0900, 0, 0x0200),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),

        // MXU GEMM: M_t=1, N_t=1, K_t=3 -> ACC Bank 0
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | static_cast<uint64_t>(Kt)),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1u << 0, 0, 0),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 1u << 1, 0, 0),

        // PPU_STORE: Bias @ 0x0900 + per-tensor scale=3, shift=4, zp=-5, RNE + ReLU -> L1 0x1000
        enc_cfg(CSR_QUANT_0,
                (static_cast<uint64_t>(ppu_shift) << 32) |
                    (static_cast<uint64_t>(ppu_scale) << 16) |
                    static_cast<uint64_t>(static_cast<uint16_t>(ppu_zp))),
        enc_cfg(CSR_POSTOP_0, (1ULL << 32) | (127ULL << 16) | 0xFF80ULL),  // act_type=1 (ReLU)
        enc_cfg(CSR_PPU_ATTR, (1ULL << 16) | 0ULL),                        // l1_stride=1, quant_slot=0, postop_slot=0
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 1u << 1, 0, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0x0900),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 1u << 2, 0, 0),

        // TMA_STORE_2D -> ext_bases[5] + 0x0FA0 (crosses 4KB on 128-bit m_axi_*)
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 2, 0, 0),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, static_cast<uint16_t>(out_off), 0x1000),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x2601, 0, 0),
    };

    const uint64_t cmd_addr = ext_bases[7] + 0x0040ULL;  // 0xABCD_8000_0040 (bit 47 set!)
    std::vector<uint8_t> prog_bytes(prog.size() * 8);
    for (size_t i = 0; i < prog.size(); ++i) {
        std::memcpy(prog_bytes.data() + i * 8, &prog[i], 8);
    }
    ddr.write(cmd_addr, prog_bytes.data(), prog_bytes.size());

    CHECK_TRUE(sim.mmio_write32(CSU_IRQ_ENABLE, 0x7Fu), "write IRQ_ENABLE");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF,
                                static_cast<uint32_t>(cmd_addr & 0xFFFFFFFFULL)),
               "write CMD_BASE_LO");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF,
                                static_cast<uint32_t>((cmd_addr >> 32) & 0xFFFFULL)),
               "write CMD_BASE_HI");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF,
                                static_cast<uint32_t>(prog_bytes.size())),
               "write CMD_LEN");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF, 1u), "ring DOORBELL");

    CHECK_TRUE(sim.wait_irq(200000), "GEMM+PPU+TMA_ST irq_out asserted");
    CHECK_EQ(sim.dut->irq_out, 1u, "irq_out high before RW1C");

    uint32_t irq_st = 0, comp = 0;
    CHECK_TRUE(sim.mmio_read32(CSU_IRQ_STATUS, &irq_st), "read IRQ_STATUS");
    CHECK_TRUE(sim.mmio_read32(CSU_CORE0_BASE + CSU_CORE_COMP_CODE_OFF, &comp), "read COMP_CODE");
    CHECK_EQ(irq_st, NPU_IRQ_BIT_ALL_DONE, "IRQ_STATUS == ALL_DONE");
    CHECK_EQ(comp, 0x2601u, "COMP_CODE == 0x2601");

    // RW1C clear must drop IRQ_STATUS and irq_out to 0
    CHECK_TRUE(sim.mmio_write32(CSU_IRQ_STATUS, NPU_IRQ_BIT_ALL_DONE), "RW1C clear IRQ_STATUS");
    CHECK_TRUE(sim.mmio_read32(CSU_IRQ_STATUS, &irq_st), "read IRQ_STATUS after RW1C");
    CHECK_EQ(irq_st, 0u, "IRQ_STATUS cleared to 0");
    for (int i = 0; i < 4; ++i) sim.step();
    CHECK_EQ(sim.dut->irq_out, 0u, "irq_out dropped to 0 after RW1C");

    // Verify bit-exact 0-ULP GEMM+PPU+TMA_ST output & sentinels
    std::vector<uint8_t> got_all(M * N + 64, 0);
    ddr.read(ext_bases[5] + out_off - 32, got_all.data(), got_all.size());
    for (int i = 0; i < 32; ++i) {
        CHECK_EQ(got_all[i], 0xA5u, "leading sentinel intact");
        CHECK_EQ(got_all[32 + M * N + i], 0xA5u, "trailing sentinel intact");
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) acc += static_cast<int32_t>(A[m * K + k]) * static_cast<int32_t>(B[k * N + n]);
            int8_t exp = ppu_relu_ref(acc, bias[n], ppu_scale, ppu_shift, ppu_zp);
            int8_t act = static_cast<int8_t>(got_all[32 + m * N + n]);
            CHECK_EQ(act, exp, "GEMM+PPU+TMA_ST bit-exact");
        }
    }

    // Verify 128-bit beat & 48-bit addressing telemetry and 0 AXI4 violations
    CHECK_EQ(sim.checker.violations(), 0u, "AXI4 0 protocol violations");
    CHECK_TRUE(sim.ar_16b_count > 0 && sim.aw_16b_count > 0, "16B (128-bit) beats observed on AR & AW");
    CHECK_TRUE(sim.ar_high48_count == sim.ar_hs_count && sim.ar_high48_count > 0,
               "48-bit upper address bits intact on all AR bursts");
    CHECK_TRUE(sim.aw_high48_count == sim.aw_hs_count && sim.aw_high48_count > 0,
               "48-bit upper address bits intact on all AW bursts");

    // -------------------------------------------------------------------------
    // 4. Mid-run ap_rst_n active-low reset check: leave IRQ high, pulse ap_rst_n=0,
    //    verify IRQ clears & fresh NOP+HALT completes cleanly.
    // -------------------------------------------------------------------------
    std::vector<uint64_t> nop_prog = {
        enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x2602, 0, 0),
    };
    const uint64_t nop_addr = ext_bases[7] + 0x1000ULL;
    std::vector<uint8_t> nop_bytes(nop_prog.size() * 8);
    for (size_t i = 0; i < nop_prog.size(); ++i) std::memcpy(nop_bytes.data() + i * 8, &nop_prog[i], 8);
    ddr.write(nop_addr, nop_bytes.data(), nop_bytes.size());

    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF,
                                static_cast<uint32_t>(nop_addr & 0xFFFFFFFFULL)),
               "write NOP CMD_BASE_LO");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF,
                                static_cast<uint32_t>((nop_addr >> 32) & 0xFFFFULL)),
               "write NOP CMD_BASE_HI");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF,
                                static_cast<uint32_t>(nop_bytes.size())),
               "write NOP CMD_LEN");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF, 1u), "ring NOP DOORBELL");
    CHECK_TRUE(sim.wait_irq(50000), "NOP irq_out asserted");
    CHECK_EQ(sim.dut->irq_out, 1u, "irq_out high before ap_rst_n pulse");

    // Assert active-low ap_rst_n=0 while irq_out==1
    sim.dut->ap_rst_n = 0;
    for (int i = 0; i < 6; ++i) {
        sim.step();
        CHECK_EQ(sim.dut->irq_out, 0u, "ap_rst_n=0 clears irq_out");
    }
    sim.dut->ap_rst_n = 1;
    for (int i = 0; i < 4; ++i) sim.step();
    sim.checker.reset();

    CHECK_TRUE(sim.mmio_read32(CSU_IRQ_STATUS, &irq_st), "read IRQ_STATUS post ap_rst_n");
    CHECK_EQ(irq_st, 0u, "IRQ_STATUS cleared by ap_rst_n");

    // Re-run NOP+HALT after hardware reset to prove full recovery
    CHECK_TRUE(sim.mmio_write32(CSU_IRQ_ENABLE, 0x7Fu), "post-rst IRQ_ENABLE");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF,
                                static_cast<uint32_t>(nop_addr & 0xFFFFFFFFULL)),
               "post-rst CMD_BASE_LO");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF,
                                static_cast<uint32_t>((nop_addr >> 32) & 0xFFFFULL)),
               "post-rst CMD_BASE_HI");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF,
                                static_cast<uint32_t>(nop_bytes.size())),
               "post-rst CMD_LEN");
    CHECK_TRUE(sim.mmio_write32(CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF, 1u), "post-rst DOORBELL");
    CHECK_TRUE(sim.wait_irq(50000), "post-rst irq_out asserted");
    CHECK_TRUE(sim.mmio_read32(CSU_CORE0_BASE + CSU_CORE_COMP_CODE_OFF, &comp), "post-rst COMP_CODE");
    CHECK_EQ(comp, 0x2602u, "post-rst COMP_CODE == 0x2602");
    CHECK_EQ(sim.checker.violations(), 0u, "post-rst AXI4 0 violations");

#if VM_COVERAGE
    if (!cov_path.empty()) {
        sim.vctx->coveragep()->write(cov_path.c_str());
    }
#endif

    std::printf(
        "[PASS] npu_kv260_top Wrapper Smoke (KV260_ITER1_K2): ap_rst_n polarity OK, "
        "s_axil CSU/48b EXT_BASE[0..7] OK, m_axi 128b (AR=%llu/16B=%llu AW=%llu/16B=%llu, 48b=100%%, 0 AXI viol), "
        "GEMM+PPU+TMA_ST 0-ULP bit-exact & irq_out RW1C OK.\n",
        static_cast<unsigned long long>(sim.ar_hs_count),
        static_cast<unsigned long long>(sim.ar_16b_count),
        static_cast<unsigned long long>(sim.aw_hs_count),
        static_cast<unsigned long long>(sim.aw_16b_count));

    delete sim.dut;
    delete sim.vctx;
    return 0;
}
