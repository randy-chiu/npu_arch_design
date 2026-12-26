/* Pure C++ Verilator L1 Unit Test Suite — Independent Boundary Suite for All 7 RTL Modules + Phase 2A-2 Vision.
 * Design-Doc: verif/docs/4.1_hw_dv_lld.md
 * Sections: §3.1, §3.2, §3.3, §3.4, §3.5, §5.4, §6.2, §7.2, §7.3, §7.4
 * Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, sw/runtime/hal/npu_sim_bridge.h
 *
 * Covers:
 *   1. Global CSU    (TC-HW-CSU): ID/RO protect, IRQ mask/latch/RW1C, doorbell checks,
 *                                 WDT timeout (wdt_mode=1), mid-flight Soft-Reset drain & recovery.
 *   2. Core Frontend (TC-HW-FE):  2-4 level nested LOOP_BEGIN/END, reset_on_exit=1, cnt==0 skip,
 *                                 dynamic sreg loop, AGU_INIT/STEP + pp_xor + negative step,
 *                                 Shadow CSR write-after-issue snapshot isolation, MOVI/S0..S3.
 *   3. L1 Crossbar   (TC-HW-L1):  4-master (TMA_LD/TMA_ST/MXU/VEC) same-BG concurrent RR contention
 *                                 without starvation/corruption, 0x1FFF legal vs 0x2000 OOB.
 *   4. TMA_LD/TMA_ST (TC-HW-TMA): 4KB boundary crossing split (unaligned & >4KB), zero_pad_en=0/1,
 *                                 TMA_COPY_L1 1D & 2D non-aligned tail clipping, mid-burst AXI_SLVERR
 *                                 on read & write -> AXI_BUS_ERR + safe drain + recovery.
 *   5. MXU & ACC     (TC-HW-MXU): PHYS_K0=8 & PHYS_K0=2 folded parity, Dual-Bank ACC0/ACC1
 *                                 independent accumulation without crosstalk, multi-tile tails,
 *                                 extreme INT8, ACC OOB trap.
 *   6. PPU           (TC-HW-PPU): INT32->INT8 saturation (-128/+127) + 64b Bias, exact RNE tie-to-even
 *                                 & RTZ rounding, shift=0/1/3, Bias+PerCh(zp@0x0000)+Act(NONE/RELU/
 *                                 CLAMP/RELU6)+Residual(Option A: Act before ResAdd)+multi-slot CSR.
 *   7. Vector ALU    (TC-HW-VEC): VEC_ADD/SUB/MUL/MAX, INT8 & INT32, sat_en=0/1 on extreme values,
 *                                 row_bcast_en=1 packed 1D broadcast, tail wstrb preservation,
 *                                 src1_scalar, S0=ZERO fill/negate, 1-lane scalar -> Sreg + PIPE_ISSUE.
 *
 * Compile with -Isw/runtime/hal -Isw/runtime/include -Iverif/ut/common + Verilator Vnpu_top.
 */
#include "npu_sim_bridge.h"
#include "npu_isa_v1.h"

#include <algorithm>
#include <climits>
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
    uint64_t slverr_range_lo = 0;
    uint64_t slverr_range_hi = 0;
    uint64_t slverr_range2_lo = 0;
    uint64_t slverr_range2_hi = 0;

    int read(uint64_t paddr, uint8_t *dst, size_t len) {
        if (slverr_range_lo != slverr_range_hi &&
            paddr < slverr_range_hi && (paddr + len) > slverr_range_lo) {
            return NPU_SIM_AXI_SLVERR;
        }
        if (slverr_range2_lo != slverr_range2_hi &&
            paddr < slverr_range2_hi && (paddr + len) > slverr_range2_lo) {
            return NPU_SIM_AXI_SLVERR;
        }
        size_t pos = 0;
        while (pos < len) {
            uint64_t pg = (paddr + pos) >> 12;
            size_t off = static_cast<size_t>((paddr + pos) & 0xFFFu);
            size_t chunk = (4096u - off < len - pos) ? (4096u - off) : (len - pos);
            auto it = pages.find(pg);
            if (it == pages.end()) {
                std::memset(dst + pos, 0, chunk);
            } else {
                std::memcpy(dst + pos, it->second.data() + off, chunk);
            }
            pos += chunk;
        }
        return NPU_SIM_AXI_OKAY;
    }

    int write(uint64_t paddr, const uint8_t *src, size_t len) {
        if (slverr_range_lo != slverr_range_hi &&
            paddr < slverr_range_hi && (paddr + len) > slverr_range_lo) {
            return NPU_SIM_AXI_SLVERR;
        }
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

int ddr_rd_cb(void *ctx, uint64_t paddr, uint8_t *dst, size_t len) {
    return static_cast<SparseDdr *>(ctx)->read(paddr, dst, len);
}

int ddr_wr_cb(void *ctx, uint64_t paddr, const uint8_t *src, size_t len) {
    return static_cast<SparseDdr *>(ctx)->write(paddr, src, len);
}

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

void write_prog_and_ring(void *sim, SparseDdr &ddr, uint64_t cmd_addr,
                         const std::vector<uint64_t> &prog, const uint64_t ext_bases[8],
                         uint32_t irq_en_mask = 0x7Fu) {
    std::vector<uint8_t> bytes(prog.size() * 8);
    for (size_t i = 0; i < prog.size(); ++i) {
        std::memcpy(bytes.data() + i * 8, &prog[i], 8);
    }
    ddr.write(cmd_addr, bytes.data(), bytes.size());

    uint32_t stale = 0;
    npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &stale);
    if (stale) npu_sim_mmio_write32(sim, CSU_IRQ_STATUS, stale);
    npu_sim_mmio_write32(sim, CSU_IRQ_ENABLE, irq_en_mask);

    for (uint32_t k = 0; k < 8; ++k) {
        npu_sim_mmio_write32(sim, CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE,
                             static_cast<uint32_t>(ext_bases[k] & 0xFFFFFFFFULL));
        npu_sim_mmio_write32(sim, CSU_EXT_BASE0_HI + k * CSU_EXT_BASE_STRIDE,
                             static_cast<uint32_t>((ext_bases[k] >> 32) & 0xFFFFULL));
    }
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF,
                         static_cast<uint32_t>(cmd_addr & 0xFFFFFFFFULL));
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF,
                         static_cast<uint32_t>((cmd_addr >> 32) & 0xFFFFULL));
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF,
                         static_cast<uint32_t>(bytes.size()));
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF, 1u);
}

bool run_prog(void *sim, SparseDdr &ddr, uint64_t cmd_addr, const std::vector<uint64_t> &prog,
              const uint64_t ext_bases[8], uint32_t *out_irq, uint32_t *out_comp,
              uint64_t *out_cycles, uint64_t max_cyc = 300000) {
    write_prog_and_ring(sim, ddr, cmd_addr, prog, ext_bases, 0x7Fu);

    int irq = 0;
    uint64_t cyc = 0;
    int rc = npu_sim_step_until_irq(sim, max_cyc, &irq, &cyc);
    uint32_t irq_st = 0, comp = 0;
    npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &irq_st);
    npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_COMP_CODE_OFF, &comp);
    if (irq_st) npu_sim_mmio_write32(sim, CSU_IRQ_STATUS, irq_st);
    if (out_irq) *out_irq = irq_st;
    if (out_comp) *out_comp = comp;
    if (out_cycles) *out_cycles = cyc;
    return (rc == 0 && irq == 1);
}

bool soft_reset(void *sim, uint32_t mask) {
    npu_sim_mmio_write32(sim, CSU_SOFT_RESET, mask);
    for (int i = 0; i < 4000; ++i) {
        uint32_t st = 0;
        npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_STATUS_OFF, &st);
        if (((st >> 30) & 3u) == 0u) return true;
        npu_sim_step_cycles(sim, 4);
    }
    return false;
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

int64_t shift_round_ref(int64_t val, uint8_t shift, uint8_t round_mode) {
    if (shift == 0) return val;
    bool neg = val < 0;
    uint64_t mag = neg ? static_cast<uint64_t>(-val) : static_cast<uint64_t>(val);
    uint64_t quot = mag >> shift;
    uint64_t rem = mag & ((1ULL << shift) - 1ULL);
    uint64_t half = 1ULL << (shift - 1);
    bool inc = (round_mode == 0) && ((rem > half) || ((rem == half) && ((quot & 1ULL) != 0ULL)));
    uint64_t rmag = quot + (inc ? 1ULL : 0ULL);
    return neg ? -static_cast<int64_t>(rmag) : static_cast<int64_t>(rmag);
}

int8_t ppu_elem_ref(int32_t acc, int32_t bias, uint16_t scale, uint8_t shift, int16_t zp,
                    uint8_t round_mode, uint8_t act_type, int16_t cmin, int16_t cmax,
                    bool res_en, int8_t res_v) {
    int64_t v0 = static_cast<int64_t>(acc) + static_cast<int64_t>(bias);
    int64_t prod = v0 * static_cast<int64_t>(scale);
    int64_t v1 = shift_round_ref(prod, shift, round_mode);
    int64_t q = v1 + static_cast<int64_t>(zp);
    int64_t a = q;
    if (act_type == 1) {
        a = (q > static_cast<int64_t>(zp)) ? q : static_cast<int64_t>(zp);
    } else if (act_type == 2 || act_type == 3) {
        a = std::max<int64_t>(cmin, std::min<int64_t>(cmax, q));
    }
    int64_t v_out = a + (res_en ? static_cast<int64_t>(res_v) : 0LL);
    v_out = std::max<int64_t>(-128, std::min<int64_t>(127, v_out));
    return static_cast<int8_t>(v_out);
}

#define CHECK_EQ(a, b, msg)                                                                  \
    do {                                                                                     \
        if ((a) != (b)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s]: got 0x%llx expected 0x%llx\n", (msg),           \
                         (unsigned long long)(a), (unsigned long long)(b));                  \
            return 1;                                                                        \
        }                                                                                    \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL [%s]\n", (msg));                                      \
            return 1;                                                                        \
        }                                                                                    \
    } while (0)

// ============================================================================
// Module 1: Global CSU
// ============================================================================
int test_mod1_global_csu(void *sim, SparseDdr &ddr, bool wdt_mode) {
    uint32_t v = 0;
    // 1.1 Identity & RO write protection
    npu_sim_mmio_read32(sim, CSU_ISA_VER, &v);
    CHECK_EQ(v, 0x01010000u, "CSU-01 ISA_VER");
    npu_sim_mmio_read32(sim, CSU_CAP_MASK_LO, &v);
    CHECK_EQ(v, 0x00000021u, "CSU-01 CAP_MASK_LO (CAP_INT8 | CAP_IM2COL)");
    npu_sim_mmio_read32(sim, CSU_CAP_MASK_HI, &v);
    CHECK_EQ(v, 0x00000000u, "CSU-01 CAP_MASK_HI");
    npu_sim_mmio_read32(sim, CSU_SKU_GEOM, &v);
    CHECK_EQ(v, 0x10400448u, "CSU-01 SKU_GEOM");

    const uint32_t ro_regs[] = {CSU_ISA_VER, CSU_CAP_MASK_LO, CSU_CAP_MASK_HI, CSU_SKU_GEOM,
                                CSU_CORE_HALT_MASK, CSU_PERF_CYCLE_LO, CSU_PERF_CYCLE_HI};
    for (uint32_t reg : ro_regs) {
        uint32_t before = 0, after = 0;
        npu_sim_mmio_read32(sim, reg, &before);
        npu_sim_mmio_write32(sim, reg, 0xDEADBEEFu);
        npu_sim_mmio_read32(sim, reg, &after);
        CHECK_EQ(after, before, "CSU-01 RO write ignored");
    }
    // Undefined MMIO reads return 0
    npu_sim_mmio_read32(sim, 0x00FCu, &v);
    CHECK_EQ(v, 0u, "CSU-01 undef MMIO read 0");

    // 1.2 All 8 x 48-bit EXT_BASE R/W roundtrip (>4GB)
    uint64_t bases[8] = {
        0x000100000000ULL, 0x000212340000ULL, 0x0003ABCD0000ULL, 0x000456780000ULL,
        0x000500000000ULL, 0x000600000000ULL, 0x0007FEDC0000ULL, 0x000F11220000ULL,
    };
    for (uint32_t k = 0; k < 8; ++k) {
        npu_sim_mmio_write32(sim, CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE,
                             static_cast<uint32_t>(bases[k] & 0xFFFFFFFFULL));
        npu_sim_mmio_write32(sim, CSU_EXT_BASE0_HI + k * CSU_EXT_BASE_STRIDE,
                             static_cast<uint32_t>((bases[k] >> 32) & 0xFFFFULL));
        uint32_t lo = 0, hi = 0;
        npu_sim_mmio_read32(sim, CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE, &lo);
        npu_sim_mmio_read32(sim, CSU_EXT_BASE0_HI + k * CSU_EXT_BASE_STRIDE, &hi);
        CHECK_EQ(((static_cast<uint64_t>(hi) << 32) | lo), bases[k], "CSU-02 EXT_BASE 48b roundtrip");
    }

    // 1.3 IRQ mask / status latch even when masked / enable raises irq_out / RW1C clears
    write_prog_and_ring(sim, ddr, 0x000180000000ULL,
                        {enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0),
                         enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x0042, 0, 0)},
                        bases, /*irq_en_mask=*/0x00u);
    int irq = 0;
    uint64_t cyc = 0;
    int rc = npu_sim_step_until_irq(sim, 600, &irq, &cyc);
    CHECK_EQ(rc, -5, "CSU-03 masked irq_out stays 0");
    CHECK_EQ(irq, 0, "CSU-03 masked irq flag 0");

    uint32_t irq_st = 0, halt_mask = 0, comp = 0;
    npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &irq_st);
    npu_sim_mmio_read32(sim, CSU_CORE_HALT_MASK, &halt_mask);
    npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_COMP_CODE_OFF, &comp);
    CHECK_EQ(irq_st, NPU_IRQ_BIT_ALL_DONE, "CSU-03 status latched when masked");
    CHECK_EQ(halt_mask & 1u, 1u, "CSU-03 halt_mask bit0");
    CHECK_EQ(comp, 0x0042u, "CSU-03 comp_code");

    // Unmasking raises irq_out immediately
    npu_sim_mmio_write32(sim, CSU_IRQ_ENABLE, NPU_IRQ_BIT_ALL_DONE);
    rc = npu_sim_step_until_irq(sim, 16, &irq, &cyc);
    CHECK_EQ(rc, 0, "CSU-03 unmask raises irq_out");
    CHECK_EQ(irq, 1, "CSU-03 irq==1");

    // RW1C clear drops status & irq_out
    npu_sim_mmio_write32(sim, CSU_IRQ_STATUS, NPU_IRQ_BIT_ALL_DONE);
    npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &irq_st);
    CHECK_EQ(irq_st, 0u, "CSU-03 RW1C cleared");
    rc = npu_sim_step_until_irq(sim, 16, &irq, &cyc);
    CHECK_EQ(irq, 0, "CSU-03 irq_out dropped after RW1C");

    // 1.4 Doorbell validation errors (unaligned CMD_BASE & CMD_LEN==0)
    npu_sim_mmio_write32(sim, CSU_IRQ_ENABLE, 0x7Fu);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF, 0x00000008u);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF, 0x0001u);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF, 16u);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF, 1u);
    rc = npu_sim_step_until_irq(sim, 64, &irq, &cyc);
    CHECK_EQ(rc, 0, "CSU-04 unaligned CMD_BASE irq");
    npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &irq_st);
    CHECK_EQ(irq_st, NPU_IRQ_BIT_ILLEGAL_INSN, "CSU-04 unaligned CMD_BASE ILLEGAL_INSN");
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "CSU-04 soft_reset after unaligned CMD_BASE");

    npu_sim_mmio_write32(sim, CSU_IRQ_ENABLE, 0x7Fu);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF, 0x00000000u);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF, 0x0001u);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF, 0u);
    npu_sim_mmio_write32(sim, CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF, 1u);
    rc = npu_sim_step_until_irq(sim, 64, &irq, &cyc);
    CHECK_EQ(rc, 0, "CSU-04 zero CMD_LEN irq");
    npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &irq_st);
    CHECK_EQ(irq_st, NPU_IRQ_BIT_ILLEGAL_INSN, "CSU-04 zero CMD_LEN ILLEGAL_INSN");
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "CSU-04 soft_reset after zero CMD_LEN");

    // 1.5 Mid-flight Soft-Reset drain (both CORE_RST_MASK[0] and GLOBAL_RST) + immediate new job
    //     Run on an isolated SimHandle so a bus deadlock (BUG-RTL-01) does not wedge Modules 2..7.
    int csu05_fail = 0;
    {
        std::vector<uint8_t> big_src(4096);
        for (size_t i = 0; i < big_src.size(); ++i) big_src[i] = static_cast<uint8_t>((i * 13 + 5) & 0xFF);
        ddr.write(bases[4] + 0x1000, big_src.data(), big_src.size());

        std::vector<uint64_t> long_prog = {
            enc_cfg(CSR_TMA_LD_SHAPE, (64ULL << 32) | (64ULL << 16)),
            enc_cfg(CSR_TMA_LD_STRIDE, (64ULL << 16) | 2ULL),
            enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x1000),
            enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
            enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1, 0, 0),
            enc_cfg(CSR_TMA_ST_SHAPE, (64ULL << 32) | (64ULL << 16)),
            enc_cfg(CSR_TMA_ST_STRIDE, (64ULL << 16) | 2ULL),
            enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1000, 0x0000),
            enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0xBEEF, 0, 0),
        };
        for (uint32_t rst_mask : {0x00000001u, 0x80000000u}) {
            write_prog_and_ring(sim, ddr, 0x000180000400ULL, long_prog, bases, 0x7Fu);
            npu_sim_step_cycles(sim, 20);  // mid-flight while AXI traffic is active!
            uint32_t st_mid = 0;
            npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_STATUS_OFF, &st_mid);
            if (((st_mid >> 30) & 3u) != 1u) {
                std::fprintf(stderr, "FAIL [CSU-05]: expected RUN(1) mid-flight, got %u\n", (st_mid >> 30) & 3u);
                csu05_fail = 1;
                break;
            }
            if (!soft_reset(sim, rst_mask)) {
                std::fprintf(stderr, "FAIL [CSU-05]: mid-flight soft_reset(0x%08x) did not drain to IDLE\n", rst_mask);
                csu05_fail = 1;
                break;
            }
            if (npu_sim_get_axi_violations(sim) != 0u) {
                std::fprintf(stderr, "FAIL [CSU-05]: AXI4 violation during mid-flight soft_reset(0x%08x)\n", rst_mask);
                csu05_fail = 1;
                break;
            }
            // Immediately run a real copy job and verify bit-exact result!
            std::vector<uint8_t> rec_pat(64);
            for (int i = 0; i < 64; ++i) rec_pat[i] = static_cast<uint8_t>(0xA0 + i);
            ddr.write(bases[4] + 0x5000, rec_pat.data(), 64);
            bool ok = run_prog(sim, ddr, 0x000180000800ULL,
                               {
                                   enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (32ULL << 16)),
                                   enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
                                   enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x5000),
                                   enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
                                   enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1, 0, 0),
                                   enc_cfg(CSR_TMA_ST_SHAPE, (2ULL << 32) | (32ULL << 16)),
                                   enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
                                   enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x5000, 0x0000),
                                   enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x5A5A, 0, 0),
                               },
                               bases, &irq_st, &comp, &cyc, /*max_cyc=*/20000);
            if (!ok || irq_st != NPU_IRQ_BIT_ALL_DONE || comp != 0x5A5Au) {
                uint32_t st_after = 0;
                npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_STATUS_OFF, &st_after);
                std::fprintf(stderr,
                             "FAIL [BUG-RTL-01 / CSU-05]: post mid-flight soft_reset(0x%08x) recovery job hung/failed "
                             "(ok=%d irq=0x%x comp=0x%x core_st=0x%08x axi_viol=%u)\n",
                             rst_mask, ok ? 1 : 0, irq_st, comp, st_after, npu_sim_get_axi_violations(sim));
                csu05_fail = 1;
                break;
            }
            std::vector<uint8_t> rec_got(64, 0);
            ddr.read(bases[5] + 0x5000, rec_got.data(), 64);
            if (rec_got != rec_pat) {
                std::fprintf(stderr, "FAIL [CSU-05]: recovery data mismatch\n");
                csu05_fail = 1;
                break;
            }
        }
    }

    // 1.6 WDT timeout trigger & recovery (when compiled with small WDT_TIMEOUT_CYC)
    if (wdt_mode && csu05_fail == 0) {
        bool ok = run_prog(sim, ddr, 0x000180000C00ULL,
                           {
                               enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_ISSUE, 1, 0, 0),
                               enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x1111, 0, 0),
                           },
                           bases, &irq_st, &comp, &cyc, 10000);
        CHECK_TRUE(ok, "CSU-06 WDT irq fired");
        CHECK_EQ(irq_st, NPU_IRQ_BIT_WDT_TIMEOUT, "CSU-06 WDT_TIMEOUT bit6");
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "CSU-06 soft_reset after WDT");

        ok = run_prog(sim, ddr, 0x000180000D00ULL,
                      {enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0),
                       enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x7777, 0, 0)},
                      bases, &irq_st, &comp, &cyc);
        CHECK_TRUE(ok, "CSU-06 post-WDT recovery");
        CHECK_EQ(irq_st, NPU_IRQ_BIT_ALL_DONE, "CSU-06 post-WDT ALL_DONE");
        CHECK_EQ(comp, 0x7777u, "CSU-06 post-WDT comp_code");
    }

    if (csu05_fail != 0) {
        std::printf("  [FAIL] Module 1 (Global CSU): CSU-05 mid-flight Soft-Reset exposed BUG-RTL-01\n");
        return 1;
    }
    std::printf("  [PASS] Module 1 (Global CSU): ID/RO, 48b EXT_BASE, IRQ mask/RW1C, doorbell, mid-flight Soft-Reset%s\n",
                wdt_mode ? ", WDT timeout+recovery" : "");
    return 0;
}

// ============================================================================
// Module 2: Core Frontend (4-lvl loops, reset_on_exit, cnt==0, AGU pp_xor, Shadow CSR)
// ============================================================================
int test_mod2_core_frontend(void *sim, SparseDdr &ddr) {
    uint64_t bases[8] = {0x000100000000ULL, 0, 0, 0, 0x000200000000ULL, 0x000300000000ULL, 0, 0};
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // 2.1 4-level nested LOOP_BEGIN/END (2 x 2 x 2 x 3 = 24 iterations)
    //     + AGU pp_xor ping-pong + reset_on_exit=1 on lvl=2 + cnt==0 static & dynamic skip
    std::vector<uint8_t> ping_line(32, 0x11), pong_line(32, 0x22), step_line(32, 0x33);
    ddr.write(bases[4] + 0x0000, ping_line.data(), 32);
    ddr.write(bases[4] + 0x0020, pong_line.data(), 32);
    ddr.write(bases[4] + 0x0040, step_line.data(), 32);

    // L1 layout:
    //   0x0010 = ping (0x11), 0x0210 = pong (0x22) -> AGU2: init=0x0010, pp_xor=0x0200,
    //   pp_lvl_mask=0b1000 (toggles on lvl=3), reset_on_exit=1, reset_lvl=2 (resets pp_phase=0 on lvl=2 exit!)
    //   AGU0: EXT output offset starting at 0x0000, step=+32 on lvl=3
    //   S4 = iteration counter (starts at 0), S5 = 1, S6 = 0 (for dynamic cnt==0 skip), S7 = 3 (dynamic loop)
    std::vector<uint64_t> prog;
    // Load ping_line -> L1 0x0010, pong_line -> L1 0x0210
    prog.push_back(enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)));
    prog.push_back(enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL));
    prog.push_back(enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0010, 0, 0x0000));
    prog.push_back(enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0210, 0, 0x0020));
    prog.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0));
    prog.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1, 0, 0));

    // MOVI S4=0, S5=1, S6=0, S7=3, S8=0x1234 (fp16_low=1)
    prog.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, 0, 0));
    prog.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF005, 0, 1));
    prog.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF006, 0, 0));
    prog.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF007, 0, 3));
    prog.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 1, 0xF008, 0, 0x1234));

    // Static cnt==0 loop skip: body has an ILLEGAL CFG_SETI G0 that MUST be skipped!
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 0, 0, 2, 0));  // end_pc_off=2 (1 body + LOOP_END)
    prog.push_back(enc_cfg(CSR_EXT_BASE_0, 0xDEAD));                     // skipped!
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 0, 0, 0, 0));

    // Dynamic cnt==0 loop skip (S6 == 0): body also has ILLEGAL CFG_SETI G0 that MUST be skipped!
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, (1u << 2) | 0, 0xF006, 2, 0));
    prog.push_back(enc_cfg(CSR_EXT_BASE_0, 0xBEEF));                     // skipped!
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 0, 0, 0, 0));

    // Setup AGUs for 4-level loop
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_AGU_INIT, (0u << 3) | 0, 0, 0, 0));           // AGU0 EXT=0
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_AGU_STEP, (3u << 3) | 0, 0, 32, 0));          // lvl3 step=+32
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_AGU_STEP, (2u << 3) | 0, 0, 32, 0));          // lvl2 step=+32 (on lvl2 exit? No, lvl2 back-edge!)
    // Wait: let's step AGU0 ONLY on lvl 3 (Wait: on last iter of lvl3, LOOP_END does not step AGU0 unless outer loop steps it!)
    // Let's keep it crystal clear: step AGU0 by +32 on lvl3, +32 on lvl2, +32 on lvl1, +32 on lvl0!
    // Every iteration executes the body once; whichever LOOP_END takes the back-edge advances AGU0 by +32!
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_AGU_STEP, (1u << 3) | 0, 0, 32, 0));
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_AGU_STEP, (0u << 3) | 0, 0, 32, 0));

    // AGU2: L1 mode=1, reset_on_exit=1, pp_xor=0x0200, init_l1=0x0010, reset_lvl=2, pp_lvl_mask=0b1000 (lvl3)
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_AGU_INIT, (1u << 4) | (1u << 3) | 2, 0x0200, 0x0010, (2u << 4) | 0x8u));
    // Note: AGU2 step=0 on all levels, only pp_xor toggles on lvl3 back-edge, and resets pp_phase=0 on lvl2 exit!

    prog.push_back(enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)));
    prog.push_back(enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL));

    // 4-level loop: lvl0=2, lvl1=2, lvl2=2, lvl3=S7(3) -> 2*2*2*3 = 24 iterations
    // Compute exact end_pc_off for each level (not taken since cnt>0, but valid)
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 0, 2, 9, 0));                  // lvl 0: cnt=2
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 1, 2, 7, 0));                  // lvl 1: cnt=2
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 2, 2, 5, 0));                  // lvl 2: cnt=2
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, (1u << 2) | 3, 0xF007, 3, 0)); // lvl 3: dyn cnt=S7=3
    prog.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, (1u << 3) | 5, 0xEF00, 0, 0xEF02));
    prog.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, NPU_DTYPE_INT32, 0xF004, 0xF004, 0xF005));
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 3, 0b00000101, 0, 0));           // upd AGU0 + AGU2
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 2, 0b00000001, 0, 0));           // upd AGU0 (+ resets AGU2 on lvl2 exit)
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 1, 0b00000001, 0, 0));           // upd AGU0
    prog.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 0, 0b00000001, 0, 0));           // upd AGU0

    // Write S4 (iteration count) & S8 (MOVI fp16_low) to L1 0x0050/0x0051 then DDR bases[5]+0x1000
    prog.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1 << 2, 0, 0));
    prog.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_ISSUE, 1 << 2, 0, 0));
    prog.push_back(enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (1ULL << 16) | 1ULL));
    prog.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 4) | NPU_DTYPE_INT32, 0x0050, 0xF004, 0xF000));
    prog.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 4) | NPU_DTYPE_INT32, 0x0051, 0xF008, 0xF002));  // S8 + S2(NUM_CORES=1)
    prog.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1 << 3, 0, 0));
    prog.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1 << 3, 0, 0));
    prog.push_back(enc_cfg(CSR_TMA_ST_SHAPE, (2ULL << 32) | (4ULL << 16)));
    prog.push_back(enc_cfg(CSR_TMA_ST_STRIDE, (4ULL << 16) | 1ULL));
    prog.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1000, 0x0050));
    prog.push_back(enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x2001, 0, 0));

    bool ok = run_prog(sim, ddr, 0x000180010000ULL, prog, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "FE-01 4-lvl nested loop completed");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "FE-01 ALL_DONE");
    CHECK_EQ(comp, 0x2001u, "FE-01 COMP_CODE");

    // Verify all 24 slots:
    //   Within each lvl2 (2 x 3 = 6 iterations):
    //   iter 0 (l2=0, l3=0): pp=0 -> 0x11; l3 back-edge flips pp=1
    //   iter 1 (l2=0, l3=1): pp=1 -> 0x22; l3 back-edge flips pp=0
    //   iter 2 (l2=0, l3=2): pp=0 -> 0x11; l3 exits (no flip), l2 back-edge (AGU2 not in l2 mask, pp stays 0)
    //   iter 3 (l2=1, l3=0): pp=0 -> 0x11; l3 back-edge flips pp=1
    //   iter 4 (l2=1, l3=1): pp=1 -> 0x22; l3 back-edge flips pp=0
    //   iter 5 (l2=1, l3=2): pp=0 -> 0x11; l3 exits, l2 exits -> reset_on_exit resets pp=0!
    for (int it = 0; it < 24; ++it) {
        std::vector<uint8_t> got(32, 0);
        ddr.read(bases[5] + static_cast<uint64_t>(it) * 32ULL, got.data(), 32);
        uint8_t exp_b = ((it % 3) == 1) ? 0x22 : 0x11;
        for (int b = 0; b < 32; ++b) {
            CHECK_EQ(got[b], exp_b, "FE-01 4-lvl pp_xor pattern");
        }
    }
    uint32_t s_out[2] = {};
    ddr.read(bases[5] + 0x1000, reinterpret_cast<uint8_t *>(s_out), 8);
    CHECK_EQ(s_out[0], 24u, "FE-01 4-lvl total iteration count == 24");
    CHECK_EQ(s_out[1], 0x1235u, "FE-01 MOVI fp16_low + S2(NUM_CORES=1)");

    // 2.2 Explicit reset_on_exit=1 on base_acc + negative signed AGU_STEP
    //     4 lines in L1 (0x0100..0x0103) holding 0xA0, 0xA1, 0xA2, 0xA3.
    //     Outer loop lvl0=2, inner loop lvl1=4 walking BACKWARDS (step=-1) from 0x0103 -> 0x0100,
    //     with AGU1 reset_on_exit=1, reset_lvl=1 -> MUST reset base_acc back to 0x0103 for 2nd outer iter!
    for (int i = 0; i < 4; ++i) {
        std::vector<uint8_t> ln(32, static_cast<uint8_t>(0xA0 + i));
        ddr.write(bases[4] + 0x2000 + i * 32, ln.data(), 32);
    }
    std::vector<uint64_t> prog_neg = {
        enc_cfg(CSR_TMA_LD_SHAPE, (4ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0100, 0, 0x2000),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1, 0, 0),
        // AGU0: EXT out starting at 0x2000, step +32 on lvl1 & lvl0
        enc(NPU_CLASS_LOOP, NPU_OP_AGU_INIT, 0, 0, 0x2000, 0),
        enc(NPU_CLASS_LOOP, NPU_OP_AGU_STEP, (1u << 3) | 0, 0, 32, 0),
        enc(NPU_CLASS_LOOP, NPU_OP_AGU_STEP, (0u << 3) | 0, 0, 32, 0),
        // AGU1: L1 init=0x0103, reset_on_exit=1, reset_lvl=1, step=-1 (0xFFFFFFFF) on lvl1
        enc(NPU_CLASS_LOOP, NPU_OP_AGU_INIT, (1u << 4) | (1u << 3) | 1, 0x0000, 0x0103, (1u << 4)),
        enc(NPU_CLASS_LOOP, NPU_OP_AGU_STEP, (1u << 3) | 1, 0xFFFF, 0xFFFF, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 0, 2, 5, 0),
        enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 1, 4, 2, 0),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, (1u << 3) | 5, 0xEF00, 0, 0xEF01),
        enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 1, 0b00000011, 0, 0),
        enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 0, 0b00000001, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x2002, 0, 0),
    };
    ok = run_prog(sim, ddr, 0x000180011000ULL, prog_neg, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "FE-02 negative step + reset_on_exit completed");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "FE-02 ALL_DONE");
    for (int outer = 0; outer < 2; ++outer) {
        for (int inner = 0; inner < 4; ++inner) {
            std::vector<uint8_t> got(32, 0);
            ddr.read(bases[5] + 0x2000 + (outer * 4 + inner) * 32, got.data(), 32);
            uint8_t exp_b = static_cast<uint8_t>(0xA3 - inner);
            CHECK_EQ(got[0], exp_b, "FE-02 reverse + reset_on_exit byte0");
            CHECK_EQ(got[31], exp_b, "FE-02 reverse + reset_on_exit byte31");
        }
    }

    // 2.3 Shadow CSR write-after-issue snapshot isolation (back-to-back TMA_LOAD with immediate CSR overwrite)
    std::vector<uint8_t> ten_a(8 * 32), ten_b(2 * 16);
    for (size_t i = 0; i < ten_a.size(); ++i) ten_a[i] = static_cast<uint8_t>(0x10 + (i & 0x3F));
    for (size_t i = 0; i < ten_b.size(); ++i) ten_b[i] = static_cast<uint8_t>(0x80 + i);
    ddr.write(bases[4] + 0x3000, ten_a.data(), ten_a.size());
    ddr.write(bases[4] + 0x3800, ten_b.data(), ten_b.size());

    std::vector<uint64_t> prog_csr = {
        // Issue Load A (8 rows x 32B, l1_stride=1) -> L1 0x0000
        enc_cfg(CSR_TMA_LD_SHAPE, (8ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x3000),
        // Immediately overwrite Shadow CSRs BEFORE Load A completes! Issue Load B (2 rows x 16B, l1_stride=2) -> L1 0x0020
        enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (16ULL << 16) | 2ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0020, 0, 0x3800),
        // Immediately overwrite again with garbage (0 rows) before either finishes
        enc_cfg(CSR_TMA_LD_SHAPE, 0ULL),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1, 0, 0),
        // Back-to-back TMA_STORE_2D with immediate CSR overwrite
        enc_cfg(CSR_TMA_ST_SHAPE, (8ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x3000, 0x0000),
        enc_cfg(CSR_TMA_ST_SHAPE, (2ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 2ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x3800, 0x0020),
        enc_cfg(CSR_TMA_ST_SHAPE, 0ULL),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x2003, 0, 0),
    };
    ok = run_prog(sim, ddr, 0x000180012000ULL, prog_csr, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "FE-03 Shadow CSR snapshot isolation");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "FE-03 ALL_DONE");
    std::vector<uint8_t> got_a(ten_a.size(), 0), got_b(ten_b.size(), 0);
    ddr.read(bases[5] + 0x3000, got_a.data(), got_a.size());
    ddr.read(bases[5] + 0x3800, got_b.data(), got_b.size());
    CHECK_TRUE(got_a == ten_a, "FE-03 Load/Store A snapshot intact");
    CHECK_TRUE(got_b == ten_b, "FE-03 Load/Store B snapshot intact");

    // 2.4 Frontend negative traps: full ISA v1.0 illegal decode matrix, PC OOB, LOOP_STACK_ERR, EVENT_OVF
    struct TrapCase {
        const char *name;
        std::vector<uint64_t> prog;
        uint32_t exp_irq;
    };
    std::vector<TrapCase> traps = {
        {"FE-04 G0 CSR write", {enc_cfg(CSR_EXT_BASE_0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 shift>47", {enc_cfg(CSR_QUANT_0, 48ULL << 32), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 POSTOP act>=4", {enc_cfg(CSR_POSTOP_0, 4ULL << 32), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 EXT_AXI_ATTR rsvd", {enc_cfg(CSR_EXT_AXI_ATTR, 1ULL << 24), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 WGT_DEQUANT rsvd", {enc_cfg(CSR_WGT_DEQUANT, 1ULL << 41), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 TMA_LD_ATTR rsvd", {enc_cfg(CSR_TMA_LD_ATTR, 1ULL << 4), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 TMA_ST_ATTR rsvd", {enc_cfg(CSR_TMA_ST_ATTR, 1ULL << 4), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 MXU_SHAPE rsvd", {enc_cfg(CSR_MXU_SHAPE, 1ULL << 47), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 PPU_ATTR rsvd", {enc_cfg(CSR_PPU_ATTR, 1ULL << 4), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 MOVI RO S0", {enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF000, 0, 1), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 CFG bad op", {enc(NPU_CLASS_CFG, NPU_OP_CFG_SET, 0, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 NOP non-zero", {enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 1, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 SET_EVENT bad pipe", {enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, 5, 1, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 WAIT_EVENT bad pipe", {enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, 5, 1, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 HALT rsvd flags", {enc(NPU_CLASS_SYS, NPU_OP_HALT, 2, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 SYS bad op", {enc(NPU_CLASS_SYS, 0x10, 0, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 LOOP_BEGIN src1!=0", {enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 0, 2, 1, 1), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 LOOP_BEGIN dyn non-scalar", {enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, (1u << 2), 0x0100, 1, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 LOOP_END src0!=0", {enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 0, 0, 1, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 AGU_INIT rsvd", {enc(NPU_CLASS_LOOP, NPU_OP_AGU_INIT, (1u << 5), 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 AGU_STEP src1!=0", {enc(NPU_CLASS_LOOP, NPU_OP_AGU_STEP, 0, 0, 0, 1), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 LOOP bad op", {enc(NPU_CLASS_LOOP, 0x10, 0, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 TMA_LD bad op", {enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_GATHER, 0, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 TMA_LD bcast=1", {enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, (1u << 4) | 4, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 TMA_ST rsvd flags", {enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, (1u << 5) | 5, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 COPY_L1 rsvd flags", {enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, (1u << 1), 0, 0, 1), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 TMA_ST bad op", {enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_KV_APPEND, 0, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 MXU FP16 trap", {enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_FP16, NPU_ADDR_ACC_BANK0_BASE, 0, 0x0800), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 PPU Q15 trap", {enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_Q15, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 VEC bad op", {enc(NPU_CLASS_VEC, NPU_OP_VEC_MIN, NPU_DTYPE_INT8, 0x0100, 0x0000, 0x0010), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 invalid class 0xF", {enc(0xF, 0, 0, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 PC OOB (no HALT)", {enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"FE-04 LOOP_END underflow", {enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 0, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_LOOP_STACK_ERR},
        {"FE-04 LOOP_BEGIN dup lvl",
         {enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 0, 2, 3, 0),
          enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 0, 2, 1, 0),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)},
         NPU_IRQ_BIT_LOOP_STACK_ERR},
    };
    std::vector<uint64_t> ovf_prog(16, enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0));
    ovf_prog.push_back(enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0));
    traps.push_back({"FE-04 EVENT_OVF", ovf_prog, NPU_IRQ_BIT_EVENT_OVF});

    uint64_t taddr = 0x000180013000ULL;
    for (const auto &tc : traps) {
        ok = run_prog(sim, ddr, taddr, tc.prog, bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok, tc.name);
        CHECK_EQ(irq, tc.exp_irq, tc.name);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "FE-04 soft_reset recovery");
        taddr += 0x100ULL;
    }

    // 2.5 FE-05: >512-insn cross-window InstBuf refill (forward + backward loop refill),
    //     all 8 EXT_BASE_0..7 switching, CSR_EXT_AXI_ATTR / CSR_WGT_DEQUANT / CSR_TMA_LD_ATTR /
    //     CSR_TMA_ST_ATTR toggling, all 8 L1 AGU slots (0xEF00..0xEF07), WAIT_EVENT(consume=0),
    //     and FIFO-full backpressure stalls on TMA_COPY_L1 & PPU_STORE.
    uint64_t bases_all[8] = {
        0x001100000000ULL, 0x002210000000ULL, 0x003320000000ULL, 0x004430000000ULL,
        0x005540000000ULL, 0x006650000000ULL, 0x007760000000ULL, 0x008870000000ULL,
    };
    std::vector<uint8_t> base_pats[8];
    for (int k = 0; k < 8; ++k) {
        base_pats[k].resize(32);
        for (int b = 0; b < 32; ++b) base_pats[k][b] = static_cast<uint8_t>(((k + 1) * 29 + b * 3) & 0xFF);
        ddr.write(bases_all[k] + 0x4000ULL, base_pats[k].data(), 32);
    }
    // 1x1x1 MXU A & B inputs in bases_all[1] + 0x5000 / bases_all[2] + 0x5000 for PPU FIFO-full burst
    std::vector<int8_t> fe_a(16 * 8, 1), fe_b(8 * 16, 2);
    auto fe_bf = pack_fractal_b(fe_b, 1, 1);
    ddr.write(bases_all[1] + 0x5000ULL, reinterpret_cast<const uint8_t *>(fe_a.data()), fe_a.size());
    ddr.write(bases_all[2] + 0x5000ULL, fe_bf.data(), fe_bf.size());

    std::vector<uint64_t> prog_win;
    // Toggle CSR_EXT_AXI_ATTR, CSR_WGT_DEQUANT, CSR_TMA_LD_ATTR, CSR_TMA_ST_ATTR across valid bit ranges
    prog_win.push_back(enc_cfg(CSR_EXT_AXI_ATTR, 0x00AA55AAULL));
    prog_win.push_back(enc_cfg(CSR_EXT_AXI_ATTR, 0x0055AA55ULL));
    prog_win.push_back(enc_cfg(CSR_EXT_AXI_ATTR, 0x00000000ULL));
    prog_win.push_back(enc_cfg(CSR_WGT_DEQUANT, 0x0155AA55AA55ULL));
    prog_win.push_back(enc_cfg(CSR_WGT_DEQUANT, 0x00AA55AA55AAULL));
    prog_win.push_back(enc_cfg(CSR_WGT_DEQUANT, 0x000000000000ULL));
    prog_win.push_back(enc_cfg(CSR_TMA_LD_ATTR, 0x0000000FULL));
    prog_win.push_back(enc_cfg(CSR_TMA_LD_ATTR, 0x00000000ULL));
    prog_win.push_back(enc_cfg(CSR_TMA_ST_ATTR, 0x0000000FULL));
    prog_win.push_back(enc_cfg(CSR_TMA_ST_ATTR, 0x00000000ULL));

    // Init all 8 AGU slots (0..7) in L1 mode to L1 lines 0x0100..0x0107 and load via EXT_BASE_0..7
    prog_win.push_back(enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)));
    prog_win.push_back(enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL));
    for (uint8_t s = 0; s < 8; ++s) {
        prog_win.push_back(enc(NPU_CLASS_LOOP, NPU_OP_AGU_INIT, (1u << 3) | s, 0, static_cast<uint16_t>(0x0100 + s), 0));
        prog_win.push_back(enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, s, static_cast<uint16_t>(0xEF00 + s), 0, 0x4000));
    }
    // Load MXU A (bases_all[1]) & B (bases_all[2]) into L1 0x0200 / 0x0800
    prog_win.push_back(enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (8ULL << 16)));
    prog_win.push_back(enc_cfg(CSR_TMA_LD_STRIDE, (8ULL << 16) | 1ULL));
    prog_win.push_back(enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 1, 0x0200, 0, 0x5000));
    prog_win.push_back(enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (128ULL << 16)));
    prog_win.push_back(enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL));
    prog_win.push_back(enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 2, 0x0800, 0, 0x5000));
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, (1u << 0) | (1u << 1), 0, 0));

    // Non-consuming WAIT_EVENT (consume=0) followed by consuming WAIT_EVENT (consume=1) on TMA_ST
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, NPU_PIPE_TMA_ST, 1u << 0, 0, 0));
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 0, 0, 0));

    // Queue 10 back-to-back TMA_COPY_L1 (depth-8 FIFO -> triggers fifo_full[TMA_ST] stall on COPY_L1!)
    for (uint16_t c = 0; c < 10; ++c) {
        prog_win.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 0, static_cast<uint16_t>(0x0120 + c), 0x0100, 1));
    }

    // Run 1x1x1 MXU GEMM -> queue 10 back-to-back PPU_STORE (depth-8 FIFO -> triggers fifo_full[PPU] stall!)
    prog_win.push_back(enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL));
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1u << 1, 0, 0));
    prog_win.push_back(enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0200, 0x0800));
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 1u << 2, 0, 0));
    prog_win.push_back(enc_cfg(CSR_QUANT_0, (1ULL << 16)));
    prog_win.push_back(enc_cfg(CSR_POSTOP_0, (127ULL << 16) | 0xFF80ULL));
    prog_win.push_back(enc_cfg(CSR_PPU_ATTR, (1ULL << 16)));
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 1u << 2, 0, 0));
    for (uint16_t p = 0; p < 10; ++p) {
        prog_win.push_back(enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0));
    }
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 1u << 3, 0, 0));

    // Loop spanning PC < 512 across the 512-instruction 4KB InstBuf window boundary to PC > 550!
    // Iter 1: forward refill at PC=512; LOOP_END at PC>550 -> backward refill to loop_start_pc (<512);
    // Iter 2: forward refill again -> exits loop past PC>550!
    prog_win.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF00A, 0, 0));  // S10 = 0
    prog_win.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF00B, 0, 1));  // S11 = 1
    prog_win.push_back(enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (1ULL << 16) | 1ULL));
    const size_t loop_begin_idx = prog_win.size();
    prog_win.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 0, 2, 0, 0));
    // Increment S10 in first window (PC < 512)
    prog_win.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, NPU_DTYPE_INT32, 0xF00A, 0xF00A, 0xF00B));
    // Real MOVI scalar toggles spanning past PC=512 (total ~560 insns > 512!)
    for (int i = 0; i < 480; ++i) {
        uint16_t sreg = static_cast<uint16_t>(0xF010 + (i & 0xF));
        uint16_t hi16 = static_cast<uint16_t>((i & 1) ? 0xA5A5u : 0x5A5Au);
        uint16_t lo16 = static_cast<uint16_t>(i * 17 + 3);
        prog_win.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, sreg, hi16, lo16));
    }
    // Increment S10 again in SECOND window (PC > 512) -> proves both windows executed on every iter!
    prog_win.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, NPU_DTYPE_INT32, 0xF00A, 0xF00A, 0xF00B));
    prog_win.push_back(enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 0, 0, 0, 0));
    // Patch end_pc_off cleanly (non-zero cnt, valid metadata)
    const uint16_t span_off = static_cast<uint16_t>(prog_win.size() - 1 - loop_begin_idx);
    prog_win[loop_begin_idx] = enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 0, 2, span_off, 0);

    // Store all 8 AGU-loaded lines back via EXT_BASE_0..7 at +0x4200, plus S10 and PPU output
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 4, 0, 0));
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_ISSUE, 1u << 4, 0, 0));
    prog_win.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 4) | NPU_DTYPE_INT32, 0x0140, 0xF00A, 0xF000));
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 5, 0, 0));
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, (1u << 3) | (1u << 5), 0, 0));
    prog_win.push_back(enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)));
    prog_win.push_back(enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL));
    for (uint8_t s = 0; s < 8; ++s) {
        prog_win.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, s, 0, 0x4200, static_cast<uint16_t>(0xEF00 + s)));
    }
    prog_win.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 7, 0, 0x4300, 0x0140));  // S10 -> bases_all[7]+0x4300
    prog_win.push_back(enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (16ULL << 16)));
    prog_win.push_back(enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL));
    prog_win.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 6, 0, 0x4400, 0x1000));  // PPU -> bases_all[6]+0x4400
    prog_win.push_back(enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x2005, 0, 0));

    CHECK_TRUE(prog_win.size() > 540u, "FE-05 program exceeds 512-insn 4KB InstBuf window");
    ok = run_prog(sim, ddr, 0x000180016000ULL, prog_win, bases_all, &irq, &comp, &cyc, 600000);
    CHECK_TRUE(ok, "FE-05 >512-insn cross-window refill completed");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "FE-05 ALL_DONE");
    CHECK_EQ(comp, 0x2005u, "FE-05 COMP_CODE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "FE-05 0 AXI viol");

    for (int k = 0; k < 8; ++k) {
        std::vector<uint8_t> got_k(32, 0);
        ddr.read(bases_all[k] + 0x4200ULL, got_k.data(), 32);
        CHECK_TRUE(got_k == base_pats[k], "FE-05 EXT_BASE[0..7] + AGU[0..7] roundtrip exact");
    }
    uint32_t s10_got = 0;
    ddr.read(bases_all[7] + 0x4300ULL, reinterpret_cast<uint8_t *>(&s10_got), 4);
    CHECK_EQ(s10_got, 4u, "FE-05 cross-window loop executed 2 iters x 2 VEC_ADD == 4");
    std::vector<uint8_t> ppu_got(256, 0);
    ddr.read(bases_all[6] + 0x4400ULL, ppu_got.data(), 256);
    for (int i = 0; i < 256; ++i) CHECK_EQ(static_cast<int8_t>(ppu_got[i]), static_cast<int8_t>(16), "FE-05 PPU FIFO-full exact");

    std::printf("  [PASS] Module 2 (Core Frontend): 4-lvl loops, >512-insn InstBuf refill, 8x EXT_BASE/AGU, all CSRs, full trap matrix\n");
    return 0;
}

// ============================================================================
// Module 3: L1 Crossbar & SRAM (Multi-master same-BG RR contention + boundary)
// ============================================================================
int test_mod3_l1_xbar(void *sim, SparseDdr &ddr) {
    uint64_t bases[8] = {0x000100000000ULL, 0, 0, 0, 0x000200000000ULL, 0x000300000000ULL, 0, 0};
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // Prepare 4 independent workloads ALL mapped into Bank Group 0 (0x0000..0x07FF, Banks 0..3):
    //   1. MXU A @ 0x0000 (16 rows x 64B = 32 lines), B @ 0x0040 (8*1*4 = 32 lines) -> ACC0
    //   2. TMA_ST reading 32 lines @ 0x0080 -> DDR bases[5]+0x0000
    //   3. VEC_ADD reading 32 lines @ 0x0100 + 32 lines @ 0x0140 -> writing 32 lines @ 0x0180
    //   4. TMA_LD writing 32 lines from DDR bases[4]+0x4000 -> L1 0x0200
    std::vector<int8_t> a_mat(16 * 64), b_mat(64 * 16);
    for (int i = 0; i < 16 * 64; ++i) a_mat[i] = static_cast<int8_t>((i % 7) - 3);
    for (int i = 0; i < 64 * 16; ++i) b_mat[i] = static_cast<int8_t>(((i * 3) % 5) - 2);
    auto b_frac = pack_fractal_b(b_mat, 8, 1);

    std::vector<uint8_t> st_src(32 * 32), v0_src(32 * 32), v1_src(32 * 32), ld_src(32 * 32);
    for (size_t i = 0; i < 32 * 32; ++i) {
        st_src[i] = static_cast<uint8_t>((i * 5 + 1) & 0xFF);
        v0_src[i] = static_cast<uint8_t>(static_cast<int8_t>((i % 40) - 20));
        v1_src[i] = static_cast<uint8_t>(static_cast<int8_t>(((i * 3) % 40) - 20));
        ld_src[i] = static_cast<uint8_t>((i * 7 + 9) & 0xFF);
    }
    ddr.write(bases[4] + 0x0000, reinterpret_cast<const uint8_t *>(a_mat.data()), a_mat.size());
    ddr.write(bases[0] + 0x0000, b_frac.data(), b_frac.size());
    ddr.write(bases[4] + 0x1000, st_src.data(), st_src.size());
    ddr.write(bases[4] + 0x2000, v0_src.data(), v0_src.size());
    ddr.write(bases[4] + 0x3000, v1_src.data(), v1_src.size());
    ddr.write(bases[4] + 0x4000, ld_src.data(), ld_src.size());

    std::vector<uint64_t> prog = {
        // Preload A, B, st_src, v0, v1 into BG0
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (64ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (64ULL << 16) | 2ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),
        enc_cfg(CSR_TMA_LD_SHAPE, (8ULL << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0040, 0, 0x0000),
        enc_cfg(CSR_TMA_LD_SHAPE, (32ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0080, 0, 0x1000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0100, 0, 0x2000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0140, 0, 0x3000),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, (1u << 0) | (1u << 1) | (1u << 2), 0, 0),

        // Launch ALL 4 masters concurrently hammering BG0 (Banks 0..3)!
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 8ULL),
        enc_cfg(CSR_TMA_ST_SHAPE, (32ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc_cfg(CSR_VEC_SHAPE, (32ULL << 32) | (32ULL << 16) | 1ULL),
        // 1) TMA_LD writes BG0 0x0200 (immediately after preload in TMA_LD FIFO)
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0200, 0, 0x4000),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 3, 0, 0),
        // 2) TMA_ST reads BG0 0x0080 -> DDR
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 0, 0, 0),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x0080),
        // 3) MXU reads BG0 A(0x0000) & BG0 B(0x0040) -> ACC0
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1u << 1, 0, 0),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0040),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 1u << 4, 0, 0),
        // 4) VEC reads BG0 0x0100 + 0x0140 -> writes BG0 0x0180
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1u << 2, 0, 0),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 5) | NPU_DTYPE_INT8, 0x0180, 0x0100, 0x0140),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 5, 0, 0),

        // PPU drains ACC0 -> BG0 0x0300
        enc_cfg(CSR_QUANT_0, (1ULL << 16)),
        enc_cfg(CSR_POSTOP_0, (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, 0ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 1u << 4, 0, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x0300, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 1u << 6, 0, 0),

        // Store remaining results (VEC @ 0x0180, TMA_LD @ 0x0200, PPU @ 0x0300) to DDR
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, (1u << 3) | (1u << 5) | (1u << 6), 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (32ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1000, 0x0180),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x2000, 0x0200),
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x3000, 0x0300),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x3001, 0, 0),
    };
    bool ok = run_prog(sim, ddr, 0x000180020000ULL, prog, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "L1-01 4-master same-BG contention completed");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "L1-01 ALL_DONE");

    std::vector<uint8_t> got_st(32 * 32), got_vec(32 * 32), got_ld(32 * 32), got_gemm(16 * 16);
    ddr.read(bases[5] + 0x0000, got_st.data(), got_st.size());
    ddr.read(bases[5] + 0x1000, got_vec.data(), got_vec.size());
    ddr.read(bases[5] + 0x2000, got_ld.data(), got_ld.size());
    ddr.read(bases[5] + 0x3000, got_gemm.data(), got_gemm.size());
    CHECK_TRUE(got_st == st_src, "L1-01 TMA_ST data intact under BG0 contention");
    CHECK_TRUE(got_ld == ld_src, "L1-01 TMA_LD data intact under BG0 contention");
    for (size_t i = 0; i < 32 * 32; ++i) {
        int s = static_cast<int8_t>(v0_src[i]) + static_cast<int8_t>(v1_src[i]);
        s = std::max(-128, std::min(127, s));
        CHECK_EQ(static_cast<int8_t>(got_vec[i]), static_cast<int8_t>(s), "L1-01 VEC data intact");
    }
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int acc = 0;
            for (int k = 0; k < 64; ++k) acc += a_mat[m * 64 + k] * b_mat[k * 16 + n];
            int exp = std::max(-128, std::min(127, acc));
            CHECK_EQ(static_cast<int8_t>(got_gemm[m * 16 + n]), static_cast<int8_t>(exp), "L1-01 MXU data intact");
        }
    }

    // 3.2 Boundary line 0x1FFF legal vs 0x2000 L1_OOB
    std::vector<uint8_t> edge_pat(32);
    for (int i = 0; i < 32; ++i) edge_pat[i] = static_cast<uint8_t>(0xE0 + i);
    ddr.write(bases[4] + 0x6000, edge_pat.data(), 32);
    ok = run_prog(sim, ddr, 0x000180021000ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x1FFF, 0, 0x6000),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1, 0, 0),
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x6000, 0x1FFF),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x3002, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "L1-02 max legal line 0x1FFF");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "L1-02 0x1FFF ALL_DONE");
    std::vector<uint8_t> edge_got(32, 0);
    ddr.read(bases[5] + 0x6000, edge_got.data(), 32);
    CHECK_TRUE(edge_got == edge_pat, "L1-02 0x1FFF data bit-exact");

    ok = run_prog(sim, ddr, 0x000180021100ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x2000, 0, 0),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "L1-02 0x2000 OOB");
    CHECK_EQ(irq, NPU_IRQ_BIT_L1_OOB, "L1-02 0x2000 L1_OOB");
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "L1-02 soft_reset after OOB");

    std::printf("  [PASS] Module 3 (L1 Crossbar & SRAM): 4-master BG0 RR contention, 0x1FFF/0x2000 boundary\n");
    return 0;
}

// ============================================================================
// Module 4: TMA_LD / TMA_ST (4KB split, zero_pad, TMA_COPY_L1 2D tail, AXI_SLVERR)
// ============================================================================
int test_mod4_tma(void *sim, SparseDdr &ddr, uint32_t seed, uint32_t max_stall) {
    uint64_t bases[8] = {0x000100000000ULL, 0, 0, 0, 0x000200000000ULL, 0x000300000000ULL, 0, 0};
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // 4.1 4KB boundary crossing split: unaligned start 0x0FD5, 4 rows x 137B, stride=141B + >4KB single row (4200B @ 0x0FF0)
    const uint32_t rows_4k = 4, rb_4k = 137, stride_4k = 141;
    const uint32_t off_unalign = 0x0FD5u;
    std::vector<uint8_t> src_2d(rows_4k * stride_4k, 0xAA);
    for (uint32_t r = 0; r < rows_4k; ++r) {
        for (uint32_t c = 0; c < rb_4k; ++c) {
            src_2d[r * stride_4k + c] = static_cast<uint8_t>((r * 37 + c * 3 + 11) & 0xFF);
        }
    }
    ddr.write(bases[4] + off_unalign, src_2d.data(), src_2d.size());
    std::vector<uint8_t> sentinel_2d(rows_4k * stride_4k + 64, 0xA5);
    ddr.write(bases[5] + off_unalign - 16, sentinel_2d.data(), sentinel_2d.size());

    const uint32_t big_rb = 4200, off_big = 0x2FF0u;  // crosses 0x3000 AND 0x4000!
    std::vector<uint8_t> src_big(big_rb);
    for (uint32_t i = 0; i < big_rb; ++i) src_big[i] = static_cast<uint8_t>((i * 17 + 3) & 0xFF);
    ddr.write(bases[4] + off_big, src_big.data(), src_big.size());

    bool ok = run_prog(sim, ddr, 0x000180030000ULL,
                       {
                           // Unaligned 2D crossing 4KB
                           enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(rows_4k) << 32) | (static_cast<uint64_t>(rb_4k) << 16)),
                           enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(stride_4k) << 16) | 5ULL),
                           enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, off_unalign),
                           // >4KB single row crossing two 4KB boundaries
                           enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (static_cast<uint64_t>(big_rb) << 16)),
                           enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(big_rb) << 16) | 132ULL),
                           enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0100, 0, off_big),
                           enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
                           enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1, 0, 0),
                           // Store back both
                           enc_cfg(CSR_TMA_ST_SHAPE, (static_cast<uint64_t>(rows_4k) << 32) | (static_cast<uint64_t>(rb_4k) << 16)),
                           enc_cfg(CSR_TMA_ST_STRIDE, (static_cast<uint64_t>(stride_4k) << 16) | 5ULL),
                           enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, off_unalign, 0x0000),
                           enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (static_cast<uint64_t>(big_rb) << 16)),
                           enc_cfg(CSR_TMA_ST_STRIDE, (static_cast<uint64_t>(big_rb) << 16) | 132ULL),
                           enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, off_big, 0x0100),
                           enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x4001, 0, 0),
                       },
                       bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-01 4KB split completed");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TMA-01 ALL_DONE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-01 0 AXI4 violations");

    std::vector<uint8_t> got_2d(rows_4k * stride_4k + 64, 0);
    ddr.read(bases[5] + off_unalign - 16, got_2d.data(), got_2d.size());
    for (int i = 0; i < 16; ++i) CHECK_EQ(got_2d[i], 0xA5u, "TMA-01 leading sentinel intact");
    for (uint32_t r = 0; r < rows_4k; ++r) {
        for (uint32_t c = 0; c < stride_4k; ++c) {
            uint8_t exp = (c < rb_4k) ? src_2d[r * stride_4k + c] : 0xA5u;
            CHECK_EQ(got_2d[16 + r * stride_4k + c], exp, "TMA-01 unaligned 2D + WSTRB");
        }
    }
    std::vector<uint8_t> got_big(big_rb, 0);
    ddr.read(bases[5] + off_big, got_big.data(), big_rb);
    CHECK_TRUE(got_big == src_big, "TMA-01 >4KB double-boundary split bit-exact");

    // 4.2 TMA_LOAD_2D zero_pad_en=0 vs 1 + TMA_COPY_L1 1D & 2D non-aligned tail clipping + 0-len no-op
    std::vector<uint8_t> fill_cc(64, 0xCC), fill_ee(10 * 32, 0xEE), load17(17);
    for (int i = 0; i < 17; ++i) load17[i] = static_cast<uint8_t>(0x30 + i);
    std::vector<uint8_t> copy_src_2d(5 * 3 * 32, 0x77);
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 32; ++c) copy_src_2d[r * 3 * 32 + c] = static_cast<uint8_t>(0x40 + r * 20 + c);

    ddr.write(bases[4] + 0x5000, fill_cc.data(), fill_cc.size());
    ddr.write(bases[4] + 0x5100, load17.data(), load17.size());
    ddr.write(bases[4] + 0x5200, fill_ee.data(), fill_ee.size());
    ddr.write(bases[4] + 0x5400, copy_src_2d.data(), copy_src_2d.size());

    ok = run_prog(sim, ddr, 0x000180031000ULL,
                  {
                      // Pre-fill L1 0x0000..0x0001 with 0xCC
                      enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x5000),
                      // Load 17B to 0x0000 with zero_pad_en=0 (tail [17..31] stays 0xCC)
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (17ULL << 16) | 0x5AULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x5100),
                      // Load 17B to 0x0001 with zero_pad_en=1 (tail [17..31] becomes 0x5A)
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, (1u << 5) | 4, 0x0001, 0, 0x5100),
                      // Pre-fill dst L1 0x0800..0x0809 with 0xEE, src L1 0x0020..0x002E with copy_src_2d
                      enc_cfg(CSR_TMA_LD_SHAPE, (10ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0800, 0, 0x5200),
                      enc_cfg(CSR_TMA_LD_SHAPE, (15ULL << 32) | (32ULL << 16)),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0020, 0, 0x5400),
                      // 0-row no-op load
                      enc_cfg(CSR_TMA_LD_SHAPE, 0ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x5000),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1, 0, 0),
                      // TMA_COPY_L1 1D: copy 2 lines 0x0000..0x0001 -> 0x1000..0x1001
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 0, 0x1000, 0x0000, 2),
                      // TMA_COPY_L1 1D 0-line no-op
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 0, 0x1000, 0x0000, 0),
                      // TMA_COPY_L1 2D: 5 rows x 19B, dst_stride=2, src_stride=3 (0x0020 -> 0x0800)
                      enc_cfg(CSR_TMA_ST_SHAPE, (5ULL << 32) | (19ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 2ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 1, 0x0800, 0x0020, 3),
                      // Store out 0x1000 (2 lines) & 0x0800 (10 lines)
                      enc_cfg(CSR_TMA_ST_SHAPE, (2ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x5000, 0x1000),
                      enc_cfg(CSR_TMA_ST_SHAPE, (10ULL << 32) | (32ULL << 16)),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x5200, 0x0800),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x4002, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-02/03 zero_pad + COPY_L1 1D/2D");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TMA-02/03 ALL_DONE");

    std::vector<uint8_t> got_pad(64, 0), got_cp2d(10 * 32, 0);
    ddr.read(bases[5] + 0x5000, got_pad.data(), 64);
    ddr.read(bases[5] + 0x5200, got_cp2d.data(), 10 * 32);
    for (int i = 0; i < 32; ++i) {
        CHECK_EQ(got_pad[i], (i < 17) ? load17[i] : 0xCCu, "TMA-02 zero_pad_en=0 tail preserved");
        CHECK_EQ(got_pad[32 + i], (i < 17) ? load17[i] : 0x5Au, "TMA-02 zero_pad_en=1 tail padded");
    }
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 32; ++c) {
            uint8_t exp = (c < 19) ? copy_src_2d[r * 3 * 32 + c] : 0xEEu;
            CHECK_EQ(got_cp2d[(r * 2) * 32 + c], exp, "TMA-03 COPY_L1 2D tail clip");
            CHECK_EQ(got_cp2d[(r * 2 + 1) * 32 + c], 0xEEu, "TMA-03 COPY_L1 2D gap line untouched");
        }
    }

    // 4.3 Mid-burst AXI_SLVERR on READ (TMA_LOAD_2D) -> AXI_BUS_ERR + safe drain + recovery
    const uint64_t rd_err_addr = bases[4] + 0x7060ULL;  // beat +96B inside 256B burst!
    npu_sim_set_axi_profile(sim, seed, max_stall, rd_err_addr);
    ok = run_prog(sim, ddr, 0x000180032000ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (256ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (256ULL << 16) | 8ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x7000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-04 Read mid-burst SLVERR irq");
    CHECK_EQ(irq, NPU_IRQ_BIT_AXI_BUS_ERR, "TMA-04 Read AXI_BUS_ERR");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-04 Read SLVERR clean drain 0 AXI viol");
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-04 soft_reset after Read SLVERR");

    // 4.4 Mid-burst AXI_SLVERR on WRITE (TMA_STORE_2D) -> AXI_BUS_ERR + safe drain + recovery
    const uint64_t wr_err_addr = bases[5] + 0x7040ULL;  // beat +64B inside 256B burst!
    npu_sim_set_axi_profile(sim, seed, max_stall, wr_err_addr);
    ok = run_prog(sim, ddr, 0x000180032200ULL,
                  {
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (256ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (256ULL << 16) | 8ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x7000, 0x0000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-04 Write SLVERR irq");
    CHECK_EQ(irq, NPU_IRQ_BIT_AXI_BUS_ERR, "TMA-04 Write AXI_BUS_ERR");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-04 Write SLVERR clean drain 0 AXI viol");
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-04 soft_reset after Write SLVERR");

    // Immediate clean job after SLVERR recovery
    ok = run_prog(sim, ddr, 0x000180032400ULL,
                  {enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0),
                   enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x4004, 0, 0)},
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-04 post-SLVERR recovery job");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TMA-04 post-SLVERR ALL_DONE");

    // 4.5 Multi-beat full-page AXI_SLVERR on READ (all beats of a 256B burst return SLVERR)
    ddr.slverr_range_lo = bases[4] + 0x8000ULL;
    ddr.slverr_range_hi = bases[4] + 0x9000ULL;
    ok = run_prog(sim, ddr, 0x000180032600ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (256ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (256ULL << 16) | 8ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x8000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                  },
                  bases, &irq, &comp, &cyc, /*max_cyc=*/10000);
    ddr.slverr_range_lo = 0;
    ddr.slverr_range_hi = 0;
    if (!ok || irq != NPU_IRQ_BIT_AXI_BUS_ERR) {
        uint32_t st_after = 0;
        npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_STATUS_OFF, &st_after);
        std::fprintf(stderr,
                     "FAIL [BUG-RTL-02 / TMA-04b]: multi-beat page AXI_SLVERR hung in ST_FAULT_DRAIN "
                     "(ok=%d irq=0x%x core_st=0x%08x axi_viol=%u)\n",
                     ok ? 1 : 0, irq, st_after, npu_sim_get_axi_violations(sim));
        std::printf("  [FAIL] Module 4 (TMA_LD/TMA_ST): multi-beat page SLVERR exposed BUG-RTL-02\n");
        return 1;
    }
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-04b soft_reset after page SLVERR");

    // 4.6 TMA-05: Exact 32B-aligned 4KB-split Load (ld_stage_cnt==32 && ld_burst_rem==0 -> LD_AR),
    //     0-row TMA_STORE_2D & 0-row 2D TMA_COPY_L1 no-ops, plus same-BG0 contention on TMA_COPY_L1.
    std::vector<uint8_t> aligned_4k(128), bg0_cp_src(16 * 32), bg0_ld_src(16 * 32);
    for (size_t i = 0; i < aligned_4k.size(); ++i) aligned_4k[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
    for (size_t i = 0; i < bg0_cp_src.size(); ++i) bg0_cp_src[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    for (size_t i = 0; i < bg0_ld_src.size(); ++i) bg0_ld_src[i] = static_cast<uint8_t>((i * 11 + 5) & 0xFF);
    ddr.write(bases[4] + 0x9FE0ULL, aligned_4k.data(), aligned_4k.size());  // exact 32B before 0xA000!
    ddr.write(bases[4] + 0xA400ULL, bg0_cp_src.data(), bg0_cp_src.size());
    ddr.write(bases[4] + 0xA800ULL, bg0_ld_src.data(), bg0_ld_src.size());

    ok = run_prog(sim, ddr, 0x000180032800ULL,
                  {
                      // Exact 32B-aligned 128B load crossing 4KB at 0xA000 (burst0=32B -> ld_stage_cnt=32, burst_rem=0 -> LD_AR)
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (128ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x9FE0),
                      // Preload BG0 0x0040 (16 lines) for COPY_L1
                      enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0040, 0, 0xA400),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
                      // Concurrent TMA_LD + VEC_ADD + TMA_COPY_L1 contending on BG0
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0080, 0, 0xA800),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 1, 0, 0),
                      enc_cfg(CSR_VEC_SHAPE, (16ULL << 32) | (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1u << 0, 0, 0),
                      enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 5) | NPU_DTYPE_INT8, 0x0100, 0x0040, 0x0040),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, NPU_PIPE_TMA_ST, 1u << 0, 0, 0),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 0, 0x00C0, 0x0040, 16),
                      // 0-row TMA_STORE_2D & 0-row 2D TMA_COPY_L1 no-ops
                      enc_cfg(CSR_TMA_ST_SHAPE, 0ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x9FE0, 0x0000),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 1, 0x00C0, 0x0040, 1),
                      // Store aligned_4k & copied BG0 lines out for verification
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 1, 0, 0),
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (128ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (128ULL << 16) | 4ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x9FE0, 0x0000),
                      enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0xA400, 0x00C0),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x4005, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-05 aligned 4KB-split + 0-row ST/COPY_L1 + BG0 contention");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TMA-05 ALL_DONE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-05 0 AXI viol");
    std::vector<uint8_t> got_a4k(128, 0), got_bg0_cp(16 * 32, 0);
    ddr.read(bases[5] + 0x9FE0ULL, got_a4k.data(), 128);
    ddr.read(bases[5] + 0xA400ULL, got_bg0_cp.data(), 16 * 32);
    CHECK_TRUE(got_a4k == aligned_4k, "TMA-05 exact 32B-aligned 4KB split bit-exact");
    CHECK_TRUE(got_bg0_cp == bg0_cp_src, "TMA-05 BG0 contention COPY_L1 bit-exact");

    // 4.7 TMA-06: TMA_STORE_2D L1_OOB & TMA_COPY_L1 L1_OOB + Soft-Reset recovery
    ok = run_prog(sim, ddr, 0x000180032A00ULL,
                  {
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x2000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-06 TMA_STORE_2D L1_OOB irq");
    CHECK_EQ(irq, NPU_IRQ_BIT_L1_OOB, "TMA-06 TMA_STORE_2D L1_OOB");
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-06 soft_reset after ST OOB");

    ok = run_prog(sim, ddr, 0x000180032B00ULL,
                  {
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 0, 0x2000, 0x0000, 1),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-06 TMA_COPY_L1 L1_OOB irq");
    CHECK_EQ(irq, NPU_IRQ_BIT_L1_OOB, "TMA-06 TMA_COPY_L1 L1_OOB");
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-06 soft_reset after COPY_L1 OOB");

    // 4.8 TMA-07: IFETCH Single-Beat & Multi-Beat AXI_SLVERR + Multi-Burst Write SLVERR
    //     + Mid-Flight CSU_SOFT_RESET Drain on IFETCH / TMA_LOAD_2D / TMA_STORE_2D / TMA_COPY_L1
    // (a) Single-beat IFETCH SLVERR (16B program, rlast==1 on beat 0)
    const uint64_t if_err_1b = 0x000180033000ULL;
    npu_sim_set_axi_profile(sim, seed, max_stall, if_err_1b);
    ok = run_prog(sim, ddr, if_err_1b,
                  {enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)},
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-07a single-beat IFETCH SLVERR");
    CHECK_EQ(irq, NPU_IRQ_BIT_AXI_BUS_ERR, "TMA-07a IFETCH AXI_BUS_ERR");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-07a 0 AXI viol");
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-07a soft_reset");

    // (b) Multi-beat IFETCH SLVERR (128B = 16 insns, SLVERR on beat 0 while rlast==0 -> drains beats 1..N in IF_R!)
    const uint64_t if_err_mb = 0x000180033200ULL;
    std::vector<uint64_t> prog_16(15, enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0));
    prog_16.push_back(enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0));
    npu_sim_set_axi_profile(sim, seed, max_stall, if_err_mb);
    ok = run_prog(sim, ddr, if_err_mb, prog_16, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-07b multi-beat IFETCH SLVERR");
    CHECK_EQ(irq, NPU_IRQ_BIT_AXI_BUS_ERR, "TMA-07b IFETCH AXI_BUS_ERR");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-07b 0 AXI viol");
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-07b soft_reset");

    // (c) Multi-row / Multi-burst Write SLVERR (4 rows x 1024B, SLVERR on burst 0 while later bursts are in ST_W_BEAT/ST_AW_ISSUE/ST_ROW_CHK!)
    npu_sim_set_axi_profile(sim, seed, /*max_stall=*/1, bases[5] + 0xB040ULL);
    ok = run_prog(sim, ddr, 0x000180033400ULL,
                  {
                      enc_cfg(CSR_TMA_ST_SHAPE, (4ULL << 32) | (1024ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (1024ULL << 16) | 32ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0xB000, 0x0000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-07c multi-burst Write SLVERR");
    CHECK_EQ(irq, NPU_IRQ_BIT_AXI_BUS_ERR, "TMA-07c Write AXI_BUS_ERR");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-07c 0 AXI viol");
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-07c soft_reset");

    // (d) Mid-flight CSU_SOFT_RESET drain across IFETCH, TMA_LOAD_2D, TMA_STORE_2D, and TMA_COPY_L1
    std::vector<uint64_t> prog_big_if(256, enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0));
    prog_big_if.push_back(enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0));
    for (int d : {2, 6, 14, 24}) {
        write_prog_and_ring(sim, ddr, 0x000180034000ULL, prog_big_if, bases, 0x7Fu);
        npu_sim_step_cycles(sim, static_cast<uint64_t>(d));
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-07d mid-IFETCH soft_reset drain");
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-07d mid-IFETCH 0 AXI viol");
    }

    std::vector<uint64_t> prog_drain_ld = {
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (512ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (512ULL << 16) | 16ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
    };
    for (int d : {12, 22, 35, 50}) {
        write_prog_and_ring(sim, ddr, 0x000180034800ULL, prog_drain_ld, bases, 0x7Fu);
        npu_sim_step_cycles(sim, static_cast<uint64_t>(d));
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-07d mid-TMA_LD soft_reset drain");
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-07d mid-TMA_LD 0 AXI viol");
    }

    std::vector<uint64_t> prog_drain_st = {
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (512ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (512ULL << 16) | 16ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0xC000, 0x0000),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
    };
    for (int d : {12, 24, 42, 65}) {
        write_prog_and_ring(sim, ddr, 0x000180034A00ULL, prog_drain_st, bases, 0x7Fu);
        npu_sim_step_cycles(sim, static_cast<uint64_t>(d));
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-07d mid-TMA_ST soft_reset drain");
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-07d mid-TMA_ST 0 AXI viol");
    }

    std::vector<uint64_t> prog_drain_cp = {
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 0, 0x0800, 0x0000, 256),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
    };
    for (int d : {10, 20, 36}) {
        write_prog_and_ring(sim, ddr, 0x000180034C00ULL, prog_drain_cp, bases, 0x7Fu);
        npu_sim_step_cycles(sim, static_cast<uint64_t>(d));
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "TMA-07d mid-COPY_L1 soft_reset drain");
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-07d mid-COPY_L1 0 AXI viol");
    }

    // Final clean post-drain recovery check
    ok = run_prog(sim, ddr, 0x000180034E00ULL,
                  {enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0),
                   enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x4007, 0, 0)},
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-07 post-drain recovery job");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TMA-07 recovery ALL_DONE");
    CHECK_EQ(comp, 0x4007u, "TMA-07 recovery COMP_CODE");

    // 4.9 TMA-08: 17-bit Non-Wraparound Boundary Checks (row_bytes = 0xFFE1 / 0xFFFF & dst/src = 0xFFFF)
    //     Proves (17'(row_bytes) + 31) >> 5 == 2048 lines (no silent 16-bit 0-line wrap) and zero dirty writes on OOB.
    std::vector<uint8_t> sent_ee_1l(32, 0xEEu);
    ddr.write(bases[4] + 0x1F000ULL, sent_ee_1l.data(), 32);
    ok = run_prog(sim, ddr, 0x000180035000ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x1900, 0x0001, 0xF000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x4008, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-08 pre-fill 0x1900 sentinel");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TMA-08 sentinel ALL_DONE");

    // (a) TMA_LOAD_2D row_bytes=0xFFE1 & 0xFFFF @ dst=0x1900 (0x1900+2048=0x2100 > 0x2000) and dst=0xFFFF, row_bytes=64
    struct TmaOobCase {
        const char *tag;
        std::vector<uint64_t> prog;
    };
    const std::vector<TmaOobCase> tma_oob_cases = {
        {"TMA-08a LD row_bytes=0xFFE1 @ 0x1900",
         {enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (0xFFE1ULL << 16)),
          enc_cfg(CSR_TMA_LD_STRIDE, (0xFFE1ULL << 16) | 2048ULL),
          enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x1900, 0, 0),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}},
        {"TMA-08b LD row_bytes=0xFFFF @ 0x1900",
         {enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (0xFFFFULL << 16)),
          enc_cfg(CSR_TMA_LD_STRIDE, (0xFFFFULL << 16) | 2048ULL),
          enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x1900, 0, 0),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}},
        {"TMA-08c LD dst=0xFFFF row_bytes=64",
         {enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (64ULL << 16)),
          enc_cfg(CSR_TMA_LD_STRIDE, (64ULL << 16) | 2ULL),
          enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0xFFFF, 0, 0),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}},
        {"TMA-08d ST row_bytes=0xFFFF @ 0x1900",
         {enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (0xFFFFULL << 16)),
          enc_cfg(CSR_TMA_ST_STRIDE, (0xFFFFULL << 16) | 2048ULL),
          enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0, 0x1900),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}},
        {"TMA-08e ST src1=0xFFFF row_bytes=64",
         {enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (64ULL << 16)),
          enc_cfg(CSR_TMA_ST_STRIDE, (64ULL << 16) | 2ULL),
          enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0, 0xFFFF),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}},
    };
    for (size_t idx = 0; idx < tma_oob_cases.size(); ++idx) {
        ok = run_prog(sim, ddr, 0x000180035200ULL + idx * 0x100ULL,
                      tma_oob_cases[idx].prog, bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok, tma_oob_cases[idx].tag);
        CHECK_EQ(irq, NPU_IRQ_BIT_L1_OOB, tma_oob_cases[idx].tag);
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, tma_oob_cases[idx].tag);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), tma_oob_cases[idx].tag);
    }

    // Confirm TMA_LOAD_2D/TMA_STORE_2D row pre-check left 0x1900 sentinel 0xEE 100% untouched (zero dirty write)
    ok = run_prog(sim, ddr, 0x000180035800ULL,
                  {
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0x0001, 0xF000, 0x1900),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x400A, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "TMA-08 sentinel readback");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TMA-08 sentinel readback ALL_DONE");
    std::vector<uint8_t> got_ee_1l(32, 0);
    ddr.read(bases[5] + 0x1F000ULL, got_ee_1l.data(), 32);
    for (int i = 0; i < 32; ++i) CHECK_EQ(got_ee_1l[i], 0xEEu, "TMA-08 0x1900 sentinel zero dirty write");

    // (b) TMA_COPY_L1 2D row_bytes=0xFFFF @ dst=0x1900 (proves 17b ceil=2048 lines, no 0-line silent wrap)
    //     & TMA_COPY_L1 1D dst=0xFFFF line_cnt=2
    const std::vector<TmaOobCase> cp_oob_cases = {
        {"TMA-08f COPY_L1 2D row_bytes=0xFFFF @ dst=0x1900",
         {enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (0xFFFFULL << 16)),
          enc_cfg(CSR_TMA_ST_STRIDE, 2048ULL),
          enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 1, 0x1900, 0x0000, 2048),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}},
        {"TMA-08g COPY_L1 1D dst=0xFFFF line_cnt=2",
         {enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 0, 0xFFFF, 0x0000, 2),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}},
    };
    for (size_t idx = 0; idx < cp_oob_cases.size(); ++idx) {
        ok = run_prog(sim, ddr, 0x000180035A00ULL + idx * 0x100ULL,
                      cp_oob_cases[idx].prog, bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok, cp_oob_cases[idx].tag);
        CHECK_EQ(irq, NPU_IRQ_BIT_L1_OOB, cp_oob_cases[idx].tag);
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, cp_oob_cases[idx].tag);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), cp_oob_cases[idx].tag);
    }

    // (c) Valid row_bytes=0xFFFF (65535B = 2048 lines) roundtrip with zero_pad_en=1, pad_val=0x5A
    //     proves no silent 0-line wraparound and exact 65535B transfer + tail byte pad.
    const uint32_t rb_ffff = 0xFFFFu;
    std::vector<uint8_t> src_ffff(rb_ffff);
    for (uint32_t i = 0; i < rb_ffff; ++i) src_ffff[i] = static_cast<uint8_t>(((i * 29u) ^ (i >> 8) ^ 0x5Du) & 0xFFu);
    ddr.write(bases[4] + 0x20000ULL, src_ffff.data(), rb_ffff);
    std::vector<uint8_t> ffff_guard(64, 0xA5u);
    ddr.write(bases[5] + 0x20000ULL + rb_ffff, ffff_guard.data(), ffff_guard.size());

    ok = run_prog(sim, ddr, 0x000180036000ULL,
                  {
                      // Valid row_bytes=0xFFFF load into L1 0x0000..0x07FF with zpad=1, pad_val=0x5A
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (0xFFFFULL << 16) | 0x5AULL),
                      enc_cfg(CSR_TMA_LD_STRIDE, (0xFFFFULL << 16) | 2048ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, (1u << 5) | 4, 0x0000, 0x0002, 0x0000),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 0, 0, 0),
                      // Store all 65535B back to bases[5]+0x20000 and store last line 0x07FF (32B) to bases[5]+0x1F100
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (0xFFFFULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (0xFFFFULL << 16) | 2048ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0x0002, 0x0000, 0x0000),
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0x0001, 0xF100, 0x07FF),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x4009, 0, 0),
                  },
                  bases, &irq, &comp, &cyc, /*max_cyc=*/500000);
    CHECK_TRUE(ok, "TMA-08 valid row_bytes=0xFFFF roundtrip");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TMA-08 valid 0xFFFF ALL_DONE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TMA-08 valid 0xFFFF 0 AXI viol");
    std::vector<uint8_t> got_ffff(rb_ffff + 64, 0), got_last_ln(32, 0);
    ddr.read(bases[5] + 0x20000ULL, got_ffff.data(), rb_ffff + 64);
    ddr.read(bases[5] + 0x1F100ULL, got_last_ln.data(), 32);
    for (uint32_t i = 0; i < rb_ffff; ++i) CHECK_EQ(got_ffff[i], src_ffff[i], "TMA-08 row_bytes=0xFFFF byte exact");
    for (int i = 0; i < 64; ++i) CHECK_EQ(got_ffff[rb_ffff + i], 0xA5u, "TMA-08 trailing 64B guard intact");
    CHECK_EQ(got_last_ln[31], 0x5Au, "TMA-08 row_bytes=0xFFFF byte[65535] zpad=0x5A");

    std::printf("  [PASS] Module 4 (TMA_LD/TMA_ST): 4KB split, zero_pad, COPY_L1 1D/2D/OOB, IFETCH+RD/WR/Page SLVERR, 0xFFFF 17b wrap & drains\n");
    return 0;
}

// ============================================================================
// Module 5: MXU & Dual-Bank ACC (ACC0/ACC1 isolation, multi-tile tail, extreme INT8, OOB)
// ============================================================================
int test_mod5_mxu_acc(void *sim, SparseDdr &ddr) {
    uint64_t bases[8] = {0x000100000000ULL, 0, 0, 0, 0x000200000000ULL, 0x000300000000ULL, 0, 0};
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // 5.1 Dual-Bank ACC0/ACC1 interleaved accumulation without crosstalk
    //     ACC0 = A1*B1 + A3*B3; ACC1 = A2*B2 + A4*B4 (each 16x8 * 8x16)
    std::vector<int8_t> A[4], B[4];
    for (int t = 0; t < 4; ++t) {
        A[t].resize(16 * 8);
        B[t].resize(8 * 16);
        for (int m = 0; m < 16; ++m)
            for (int k = 0; k < 8; ++k)
                A[t][m * 8 + k] = static_cast<int8_t>(((m * (t + 2) + k * 3 + t * 5) % 9) - 4);
        for (int k = 0; k < 8; ++k)
            for (int n = 0; n < 16; ++n)
                B[t][k * 16 + n] = static_cast<int8_t>(((k * (t + 1) - n * 2 + t * 7) % 7) - 3);
        ddr.write(bases[4] + t * 0x100ULL, reinterpret_cast<const uint8_t *>(A[t].data()), 128);
        auto bf = pack_fractal_b(B[t], 1, 1);
        ddr.write(bases[0] + t * 0x100ULL, bf.data(), 128);
    }

    std::vector<uint64_t> prog_dual = {
        // Load A0..A3 to BG0 (0x0000, 0x0010, 0x0020, 0x0030)
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (8ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (8ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0010, 0, 0x0100),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0020, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0030, 0, 0x0300),
        // Load B0..B3 to BG1 (0x0800, 0x0804, 0x0808, 0x080C)
        enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0x0000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0804, 0, 0x0100),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0808, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x080C, 0, 0x0300),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
        // Interleaved ACC0 / ACC1
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1, 0, 0),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK1_BASE, 0x0010, 0x0804),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (1u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0020, 0x0808),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (1u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK1_BASE, 0x0030, 0x080C),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 2, 0, 0),
        // PPU_STORE both ACC0 -> 0x1000 and ACC1 -> 0x1020 (scale=1, shift=1, RNE, NONE)
        enc_cfg(CSR_QUANT_0, (1ULL << 32) | (1ULL << 16)),
        enc_cfg(CSR_POSTOP_0, (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, 0ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 2, 0, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1020, NPU_ADDR_ACC_BANK1_BASE, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 4, 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 4, 0, 0),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x1000),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0200, 0x1020),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x5001, 0, 0),
    };
    bool ok = run_prog(sim, ddr, 0x000180040000ULL, prog_dual, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "MXU-01 Dual-Bank ACC0/ACC1");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "MXU-01 ALL_DONE");
    std::vector<uint8_t> out0(256), out1(256);
    ddr.read(bases[5] + 0x0000, out0.data(), 256);
    ddr.read(bases[5] + 0x0200, out1.data(), 256);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int acc0 = 0, acc1 = 0;
            for (int k = 0; k < 8; ++k) {
                acc0 += A[0][m * 8 + k] * B[0][k * 16 + n] + A[2][m * 8 + k] * B[2][k * 16 + n];
                acc1 += A[1][m * 8 + k] * B[1][k * 16 + n] + A[3][m * 8 + k] * B[3][k * 16 + n];
            }
            int8_t e0 = ppu_elem_ref(acc0, 0, 1, 1, 0, 0, 0, -128, 127, false, 0);
            int8_t e1 = ppu_elem_ref(acc1, 0, 1, 1, 0, 0, 0, -128, 127, false, 0);
            CHECK_EQ(static_cast<int8_t>(out0[m * 16 + n]), e0, "MXU-01 ACC0 exact");
            CHECK_EQ(static_cast<int8_t>(out1[m * 16 + n]), e1, "MXU-01 ACC1 exact");
        }
    }

    // 5.2 Multi-tile non-aligned tail (M=21, N=25, K=24 -> 2x2x3 tiles) + extreme INT8 (-128, +127)
    const int mt = 2, nt = 2, kt = 3, m_val = 21, n_val = 25;
    std::vector<int8_t> am(32 * 24, 0), bm(24 * 32, 0);
    for (int m = 0; m < 32; ++m)
        for (int k = 0; k < 24; ++k)
            am[m * 24 + k] = (m == 0) ? -128 : ((m == 1) ? 127 : static_cast<int8_t>(((m * 5 - k * 3) % 19) - 9));
    for (int k = 0; k < 24; ++k)
        for (int n = 0; n < 32; ++n)
            bm[k * 32 + n] = (n == 0) ? -128 : ((n == 1) ? 127 : static_cast<int8_t>(((k * 7 + n * 2) % 17) - 8));
    auto bmf = pack_fractal_b(bm, kt, nt);
    ddr.write(bases[4] + 0x1000, reinterpret_cast<const uint8_t *>(am.data()), am.size());
    ddr.write(bases[0] + 0x1000, bmf.data(), bmf.size());
    std::vector<uint8_t> sent(m_val * n_val + 64, 0xA5);
    ddr.write(bases[5] + 0x1000, sent.data(), sent.size());

    ok = run_prog(sim, ddr, 0x000180041000ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (32ULL << 32) | (24ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (24ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, (1u << 5) | 4, 0x0000, 0, 0x1000),
                      enc_cfg(CSR_TMA_LD_SHAPE, (6ULL << 32) | (128ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0x1000),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
                      enc_cfg(CSR_MXU_SHAPE, (static_cast<uint64_t>(mt) << 28) | (static_cast<uint64_t>(nt) << 14) | kt),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1, 0, 0),
                      enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 2, 0, 0),
                      enc_cfg(CSR_QUANT_0, (10ULL << 32) | (1ULL << 16)),  // shift=10 so -128*-128*24=393216 >> 10 = 384 -> sat 127
                      enc_cfg(CSR_POSTOP_0, (127ULL << 16) | 0xFF80ULL),
                      enc_cfg(CSR_PPU_ATTR, (1ULL << 16)),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 2, 0, 0),
                      enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 4, 0, 0),
                      enc_cfg(CSR_TMA_ST_SHAPE, (static_cast<uint64_t>(m_val) << 32) | (static_cast<uint64_t>(n_val) << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (static_cast<uint64_t>(n_val) << 16) | 1ULL),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 4, 0, 0),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1000, 0x1000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x5002, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "MXU-02 multi-tile tail + extreme INT8");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "MXU-02 ALL_DONE");
    std::vector<uint8_t> got_mt(m_val * n_val + 64, 0);
    ddr.read(bases[5] + 0x1000, got_mt.data(), got_mt.size());
    for (int m = 0; m < m_val; ++m) {
        for (int n = 0; n < n_val; ++n) {
            int acc = 0;
            for (int k = 0; k < 24; ++k) acc += am[m * 24 + k] * bm[k * 32 + n];
            int8_t exp = ppu_elem_ref(acc, 0, 1, 10, 0, 0, 0, -128, 127, false, 0);
            CHECK_EQ(static_cast<int8_t>(got_mt[m * n_val + n]), exp, "MXU-02 multi-tile exact");
        }
    }
    for (int i = 0; i < 64; ++i) CHECK_EQ(got_mt[m_val * n_val + i], 0xA5u, "MXU-02 trailing sentinel");

    // 5.3 ACC OOB trap (0xC200 >= 0xC200) + 17-bit L1_A/L1_B 0xFFFF wraparound OOB traps
    ok = run_prog(sim, ddr, 0x000180042000ULL,
                  {
                      enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL),
                      enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8, 0xC200, 0x0000, 0x0800),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "MXU-03 ACC OOB trap");
    CHECK_EQ(irq, NPU_IRQ_BIT_L1_OOB, "MXU-03 L1_OOB");
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "MXU-03 soft_reset");

    for (int wrap_sel = 0; wrap_sel < 2; ++wrap_sel) {
        uint16_t a_addr = (wrap_sel == 0) ? 0xFFFFu : 0x0000u;
        uint16_t b_addr = (wrap_sel == 1) ? 0xFFFFu : 0x0800u;
        ok = run_prog(sim, ddr, 0x000180042200ULL + static_cast<uint64_t>(wrap_sel) * 0x100ULL,
                      {
                          enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL),
                          enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8,
                              NPU_ADDR_ACC_BANK0_BASE, a_addr, b_addr),
                          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                      },
                      bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok, "MXU-03b 0xFFFF L1_A/L1_B wrap OOB trap");
        CHECK_EQ(irq, NPU_IRQ_BIT_L1_OOB, "MXU-03b L1_OOB");
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "MXU-03b 0 AXI viol");
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "MXU-03b soft_reset");
    }

    // 5.4 3-Stage mac_pe Back-to-Back Pipeline Hazards:
    //     (a) Same-bank ACC0 k_tiles=1 chain: acc_en=0 -> acc_en=1 -> acc_en=1 -> read -> acc_en=0 overwrite
    //     (b) Multi-tile 2x2 k_tiles=1 on ACC1: acc_en=0 immediately followed by acc_en=1
    std::vector<int8_t> Am_mt0(32 * 8), Bm_mt0(8 * 32), Am_mt1(32 * 8), Bm_mt1(8 * 32);
    for (int m = 0; m < 32; ++m) {
        for (int k = 0; k < 8; ++k) {
            Am_mt0[m * 8 + k] = (m == 0 && k == 0) ? -128 : static_cast<int8_t>(((m * 5 + k * 7) % 15) - 7);
            Am_mt1[m * 8 + k] = (m == 1 && k == 3) ? 127 : static_cast<int8_t>(((m * 3 - k * 5 + 9) % 13) - 6);
        }
    }
    for (int k = 0; k < 8; ++k) {
        for (int n = 0; n < 32; ++n) {
            Bm_mt0[k * 32 + n] = (k == 0 && n == 0) ? -128 : static_cast<int8_t>(((k * 11 - n * 3 + 4) % 11) - 5);
            Bm_mt1[k * 32 + n] = (k == 3 && n == 1) ? -127 : static_cast<int8_t>(((k * 7 + n * 5 - 2) % 13) - 6);
        }
    }
    auto Bm_mt0_f = pack_fractal_b(Bm_mt0, 1, 2);
    auto Bm_mt1_f = pack_fractal_b(Bm_mt1, 1, 2);
    ddr.write(bases[4] + 0x2000ULL, reinterpret_cast<const uint8_t *>(Am_mt0.data()), Am_mt0.size());
    ddr.write(bases[4] + 0x2200ULL, reinterpret_cast<const uint8_t *>(Am_mt1.data()), Am_mt1.size());
    ddr.write(bases[0] + 0x2000ULL, Bm_mt0_f.data(), Bm_mt0_f.size());
    ddr.write(bases[0] + 0x2200ULL, Bm_mt1_f.data(), Bm_mt1_f.size());

    std::vector<uint64_t> prog_b2b = {
        // Load A0..A3 (16x8 each) to BG0 0x0000..0x003F & B0..B3 (8x16 fractal) to BG1 0x0800..0x080F
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (8ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (8ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0010, 0, 0x0100),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0020, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0030, 0, 0x0300),
        enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0x0000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0804, 0, 0x0100),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0808, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x080C, 0, 0x0300),
        // Load 2x2 k_tiles=1 tiles: Am_mt0->0x0040, Am_mt1->0x0060, Bm_mt0->0x0820, Bm_mt1->0x0830
        enc_cfg(CSR_TMA_LD_SHAPE, (32ULL << 32) | (8ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (8ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0040, 0, 0x2000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0060, 0, 0x2200),
        enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0820, 0, 0x2000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0830, 0, 0x2200),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),

        // (a) Same-bank ACC0 back-to-back k_tiles=1: acc_en=0 -> acc_en=1 -> acc_en=1
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1, 0, 0),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (1u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0010, 0x0804),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (1u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0020, 0x0808),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 2, 0, 0),
        // Read out ACC0 (A0*B0 + A1*B1 + A2*B2) to 0x1000
        enc_cfg(CSR_QUANT_0, (2ULL << 32) | (1ULL << 16)),  // shift=2, scale=1
        enc_cfg(CSR_POSTOP_0, (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, 0ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 2, 0, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 3, 0, 0),
        // Immediately overwrite ACC0 with acc_en=0, k_tiles=1 (A3*B3) — must clear mac_pe PREG cleanly!
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 3, 0, 0),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0030, 0x080C),
        // (b) Immediately switch shape to 2x2 k_tiles=1 back-to-back acc_en=0 -> acc_en=1 on ACC1
        enc_cfg(CSR_MXU_SHAPE, (2ULL << 28) | (2ULL << 14) | 1ULL),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK1_BASE, 0x0040, 0x0820),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (1u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK1_BASE, 0x0060, 0x0830),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 4, 0, 0),

        // PPU_STORE ACC0 (1x1) -> 0x1010 and ACC1 (2x2) -> 0x1040
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 4, 0, 0),
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1010, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc_cfg(CSR_MXU_SHAPE, (2ULL << 28) | (2ULL << 14) | 1ULL),
        enc_cfg(CSR_QUANT_0, (6ULL << 32) | (1ULL << 16)),  // shift=6 for -128*-128=16384 >> 6 = 256 -> sat 127
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1040, NPU_ADDR_ACC_BANK1_BASE, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 5, 0, 0),

        // Store all 3 outputs to DDR
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 5, 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x2000, 0x1000),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x2100, 0x1010),
        enc_cfg(CSR_TMA_ST_SHAPE, (32ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x2200, 0x1040),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x5004, 0, 0),
    };
    ok = run_prog(sim, ddr, 0x000180043000ULL, prog_b2b, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "MXU-04 3-stage mac_pe b2b k_tiles=1");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "MXU-04 ALL_DONE");
    std::vector<uint8_t> b2b_o0(256), b2b_o1(256), b2b_mt(1024);
    ddr.read(bases[5] + 0x2000ULL, b2b_o0.data(), 256);
    ddr.read(bases[5] + 0x2100ULL, b2b_o1.data(), 256);
    ddr.read(bases[5] + 0x2200ULL, b2b_mt.data(), 1024);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int acc_sum = 0, acc_ovw = 0;
            for (int k = 0; k < 8; ++k) {
                acc_sum += A[0][m * 8 + k] * B[0][k * 16 + n]
                         + A[1][m * 8 + k] * B[1][k * 16 + n]
                         + A[2][m * 8 + k] * B[2][k * 16 + n];
                acc_ovw += A[3][m * 8 + k] * B[3][k * 16 + n];
            }
            CHECK_EQ(static_cast<int8_t>(b2b_o0[m * 16 + n]),
                     ppu_elem_ref(acc_sum, 0, 1, 2, 0, 0, 0, -128, 127, false, 0),
                     "MXU-04 b2b k_tiles=1 acc_en=0->1->1");
            CHECK_EQ(static_cast<int8_t>(b2b_o1[m * 16 + n]),
                     ppu_elem_ref(acc_ovw, 0, 1, 2, 0, 0, 0, -128, 127, false, 0),
                     "MXU-04 b2b k_tiles=1 acc_en=0 clear");
        }
    }
    for (int m = 0; m < 32; ++m) {
        for (int n = 0; n < 32; ++n) {
            int acc_mt = 0;
            for (int k = 0; k < 8; ++k) {
                acc_mt += Am_mt0[m * 8 + k] * Bm_mt0[k * 32 + n]
                        + Am_mt1[m * 8 + k] * Bm_mt1[k * 32 + n];
            }
            CHECK_EQ(static_cast<int8_t>(b2b_mt[m * 32 + n]),
                     ppu_elem_ref(acc_mt, 0, 1, 6, 0, 0, 0, -128, 127, false, 0),
                     "MXU-04 b2b 2x2 k_tiles=1 acc_en=0->1");
        }
    }

    // 5.5 K_t > 128 Slow-Mode IBUF_A Refill + Back-to-Back acc_en=0/1
    //     k_tiles=17 (K=136, 5 lines/row > 4, trailing partial 1-kt block) followed by
    //     k_tiles=20 (K=160, 5 lines/row > 4, 5 full 4-kt refill blocks) with acc_en=1
    const int kt_s0 = 17, K_s0 = kt_s0 * 8;  // 136 (> 128)
    const int kt_s1 = 20, K_s1 = kt_s1 * 8;  // 160 (> 128)
    std::vector<int8_t> A_s0(16 * K_s0), B_s0(K_s0 * 32);
    std::vector<int8_t> A_s1(16 * K_s1), B_s1(K_s1 * 32);
    for (int m = 0; m < 16; ++m) {
        for (int k = 0; k < K_s0; ++k)
            A_s0[m * K_s0 + k] = static_cast<int8_t>(((m * 7 + k * 5 - 11) % 19) - 9);
        for (int k = 0; k < K_s1; ++k)
            A_s1[m * K_s1 + k] = static_cast<int8_t>(((m * 11 - k * 3 + 7) % 17) - 8);
    }
    for (int k = 0; k < K_s0; ++k)
        for (int n = 0; n < 32; ++n)
            B_s0[k * 32 + n] = static_cast<int8_t>(((k * 3 + n * 7 - 5) % 15) - 7);
    for (int k = 0; k < K_s1; ++k)
        for (int n = 0; n < 32; ++n)
            B_s1[k * 32 + n] = static_cast<int8_t>(((k * 5 - n * 9 + 3) % 13) - 6);
    auto B_s0_f = pack_fractal_b(B_s0, kt_s0, 2);
    auto B_s1_f = pack_fractal_b(B_s1, kt_s1, 2);
    ddr.write(bases[4] + 0x4000ULL, reinterpret_cast<const uint8_t *>(A_s0.data()), A_s0.size());
    ddr.write(bases[4] + 0x5000ULL, reinterpret_cast<const uint8_t *>(A_s1.data()), A_s1.size());
    ddr.write(bases[0] + 0x4000ULL, B_s0_f.data(), B_s0_f.size());
    ddr.write(bases[0] + 0x6000ULL, B_s1_f.data(), B_s1_f.size());

    std::vector<uint64_t> prog_slow = {
        // Load A_s0 (16x136, stride=5 lines, zero_pad_en=1) -> 0x0000
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (static_cast<uint64_t>(K_s0) << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(K_s0) << 16) | 5ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, (1u << 5) | 4, 0x0000, 0, 0x4000),
        // Load A_s1 (16x160, stride=5 lines) -> 0x0080
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (static_cast<uint64_t>(K_s1) << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(K_s1) << 16) | 5ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0080, 0, 0x5000),
        // Load B_s0 (34 micro-tiles x 128B) -> 0x0800; B_s1 (40 micro-tiles x 128B) -> 0x0900
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(kt_s0 * 2) << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0x4000),
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(kt_s1 * 2) << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0900, 0, 0x6000),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),

        // Slow-mode MXU_GEMM #1 (K_t=136, acc_en=0) -> back-to-back #2 (K_t=160, acc_en=1)
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1, 0, 0),
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (2ULL << 14) | static_cast<uint64_t>(kt_s0)),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (2ULL << 14) | static_cast<uint64_t>(kt_s1)),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (1u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0080, 0x0900),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 2, 0, 0),

        // PPU_STORE & TMA_STORE_2D
        enc_cfg(CSR_QUANT_0, (6ULL << 32) | (1ULL << 16)),
        enc_cfg(CSR_POSTOP_0, (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, 0ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 2, 0, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 3, 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 3, 0, 0),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x4000, 0x1000),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x5005, 0, 0),
    };
    ok = run_prog(sim, ddr, 0x000180044000ULL, prog_slow, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "MXU-05 K_t>128 slow-mode b2b");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "MXU-05 ALL_DONE");
    std::vector<uint8_t> slow_out(512);
    ddr.read(bases[5] + 0x4000ULL, slow_out.data(), 512);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 32; ++n) {
            int acc = 0;
            for (int k = 0; k < K_s0; ++k) acc += A_s0[m * K_s0 + k] * B_s0[k * 32 + n];
            for (int k = 0; k < K_s1; ++k) acc += A_s1[m * K_s1 + k] * B_s1[k * 32 + n];
            CHECK_EQ(static_cast<int8_t>(slow_out[m * 32 + n]),
                     ppu_elem_ref(acc, 0, 1, 6, 0, 0, 0, -128, 127, false, 0),
                     "MXU-05 slow-mode K_t=136+160 exact");
        }
    }

    // 5.6 Mid-Flight soft_rst_i Drain During Active 3-Stage mac_pe Compute + Immediate 0-ULP Recovery
    std::vector<uint64_t> prog_midrst = {
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (static_cast<uint64_t>(K_s1) << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(K_s1) << 16) | 5ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0080, 0, 0x5000),
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(kt_s1 * 2) << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0900, 0, 0x6000),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1, 0, 0),
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (2ULL << 14) | static_cast<uint64_t>(kt_s1)),
        // Loop 16 times so MXU mac_pe 3-stage pipeline stays actively saturated for >2,500 cycles
        enc(NPU_CLASS_LOOP, NPU_OP_LOOP_BEGIN, 0, 16, 0, 0),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0080, 0x0900),
        enc(NPU_CLASS_LOOP, NPU_OP_LOOP_END, 0, 0, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x5006, 0, 0),
    };
    write_prog_and_ring(sim, ddr, 0x000180045000ULL, prog_midrst, bases, 0x7Fu);
    uint32_t mxu_busy_before = 0, mxu_busy_now = 0, irq_mid = 0;
    npu_sim_mmio_read32(sim, CSU_PERF_PIPE_BUSY0 + 2u * CSU_PERF_PIPE_BUSY_STRIDE, &mxu_busy_before);
    bool mxu_active_caught = false;
    for (int p = 0; p < 500; ++p) {
        npu_sim_step_cycles(sim, 16);
        npu_sim_mmio_read32(sim, CSU_PERF_PIPE_BUSY0 + 2u * CSU_PERF_PIPE_BUSY_STRIDE, &mxu_busy_now);
        npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &irq_mid);
        if (irq_mid != 0) break;
        if ((mxu_busy_now - mxu_busy_before) >= 40u) {
            mxu_active_caught = true;
            break;
        }
    }
    CHECK_TRUE(mxu_active_caught, "MXU-06 caught active 3-stage mac_pe mid-flight");
    CHECK_EQ(irq_mid, 0u, "MXU-06 still running when asserting soft_rst_i");
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "MXU-06 mid-flight soft_rst_i clean drain to IDLE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "MXU-06 mid-flight soft_rst_i 0 AXI viol");

    // Immediately run a clean k_tiles=1 b2b acc_en=0 -> acc_en=1 recovery job after mid-flight MXU reset!
    ok = run_prog(sim, ddr, 0x000180043000ULL, prog_b2b, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "MXU-06 post-soft-reset immediate recovery job");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "MXU-06 recovery ALL_DONE");
    std::vector<uint8_t> rec_o0(256), rec_o1(256);
    ddr.read(bases[5] + 0x2000ULL, rec_o0.data(), 256);
    ddr.read(bases[5] + 0x2100ULL, rec_o1.data(), 256);
    for (int i = 0; i < 256; ++i) {
        CHECK_EQ(rec_o0[i], b2b_o0[i], "MXU-06 post-reset recovery o0 0-ULP exact");
        CHECK_EQ(rec_o1[i], b2b_o1[i], "MXU-06 post-reset recovery o1 0-ULP exact");
    }

    // 5.7 4 KB IBUF_A (8x32x128b, SLICE_SLOTS=4) Regime A (K_t=192, 256: 3..4 slots resident across n_idx=0..2)
    //     & Regime B (K_t=320: 5 slices cyclic refill across n_idx=0..2, both acc_en=0 and acc_en=1),
    //     verified 0-ULP across all folded netlists PHYS_K0 = 8 / 4 / 2.
    const int mt_ib = 2, nt_ib = 3, M_ib = mt_ib * 16, N_ib = nt_ib * 16;  // 32 x 48
    const int kt_192 = 24, K_192 = 192;  // 3 slices (Regime A)
    const int kt_256 = 32, K_256 = 256;  // 4 slices (Regime A exact 4-slot residency boundary)
    const int kt_320 = 40, K_320 = 320;  // 5 slices (Regime B cyclic refill across SLICE_SLOTS=4)

    auto gen_A = [&](int K, int salt) {
        std::vector<int8_t> a(static_cast<size_t>(M_ib) * K);
        for (int m = 0; m < M_ib; ++m) {
            for (int k = 0; k < K; ++k) {
                if (m == 0 && (k == 0 || k == 63 || k == 128 || k == 191 || k == K - 1)) {
                    a[m * K + k] = (k & 1) ? 127 : -128;
                } else {
                    a[m * K + k] = static_cast<int8_t>(((m * 7 + k * 5 + salt * 13) % 15) - 7);
                }
            }
        }
        return a;
    };
    auto gen_B = [&](int K, int salt) {
        std::vector<int8_t> b(static_cast<size_t>(K) * N_ib);
        for (int k = 0; k < K; ++k) {
            for (int n = 0; n < N_ib; ++n) {
                if (n == 0 && (k == 0 || k == 63 || k == 128 || k == 191 || k == K - 1)) {
                    b[k * N_ib + n] = (k & 1) ? -127 : -128;
                } else {
                    b[k * N_ib + n] = static_cast<int8_t>(((k * 3 - n * 5 + salt * 11) % 13) - 6);
                }
            }
        }
        return b;
    };

    auto A192 = gen_A(K_192, 1), B192 = gen_B(K_192, 1);
    auto A256 = gen_A(K_256, 2), B256 = gen_B(K_256, 2);
    auto A320 = gen_A(K_320, 3), B320 = gen_B(K_320, 3);
    auto B192f = pack_fractal_b(B192, kt_192, nt_ib);
    auto B256f = pack_fractal_b(B256, kt_256, nt_ib);
    auto B320f = pack_fractal_b(B320, kt_320, nt_ib);

    ddr.write(bases[4] + 0x10000ULL, reinterpret_cast<const uint8_t *>(A192.data()), A192.size());
    ddr.write(bases[4] + 0x20000ULL, reinterpret_cast<const uint8_t *>(A256.data()), A256.size());
    ddr.write(bases[4] + 0x30000ULL, reinterpret_cast<const uint8_t *>(A320.data()), A320.size());
    ddr.write(bases[0] + 0x10000ULL, B192f.data(), B192f.size());
    ddr.write(bases[0] + 0x20000ULL, B256f.data(), B256f.size());
    ddr.write(bases[0] + 0x30000ULL, B320f.data(), B320f.size());

    // Pass 1: K_t=192 (Regime A, 3 slices) -> ACC0 -> Out @ bases[5]+0x10000
    std::vector<uint64_t> prog_k192 = {
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(M_ib) << 32) | (static_cast<uint64_t>(K_192) << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(K_192) << 16) | 6ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0x0001, 0x0000),
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(kt_192 * nt_ib) << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0x0001, 0x0000),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1u << 0, 0, 0),
        enc_cfg(CSR_MXU_SHAPE, (static_cast<uint64_t>(mt_ib) << 28) | (static_cast<uint64_t>(nt_ib) << 14) | kt_192),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 1u << 1, 0, 0),
        enc_cfg(CSR_QUANT_0, (6ULL << 32) | (1ULL << 16)),
        enc_cfg(CSR_POSTOP_0, (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, 0ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 1u << 1, 0, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 1u << 2, 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (static_cast<uint64_t>(M_ib) << 32) | (static_cast<uint64_t>(N_ib) << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (static_cast<uint64_t>(N_ib) << 16) | 2ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 2, 0, 0),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0x0001, 0x0000, 0x1000),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x5007, 0, 0),
    };
    ok = run_prog(sim, ddr, 0x000180046000ULL, prog_k192, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "MXU-07a 4KB IBUF_A Regime A K_t=192");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "MXU-07a ALL_DONE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "MXU-07a 0 AXI viol");

    // Pass 2: K_t=256 (Regime A exact 4-slot boundary, acc_en=0) + K_t=320 (Regime B 5-slice cyclic refill, acc_en=1)
    //         on ACC0, plus standalone K_t=320 (acc_en=0) on ACC1 -> Out @ bases[5]+0x20000 & +0x30000
    std::vector<uint64_t> prog_k256_320 = {
        // Load A256 -> 0x0000 (32*8=256 lines), A320 -> 0x0200 (32*10=320 lines)
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(M_ib) << 32) | (static_cast<uint64_t>(K_256) << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(K_256) << 16) | 8ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0x0002, 0x0000),
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(M_ib) << 32) | (static_cast<uint64_t>(K_320) << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(K_320) << 16) | 10ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0200, 0x0003, 0x0000),
        // Load B256 -> 0x0800 (96*4=384 lines), B320 -> 0x0A00 (120*4=480 lines)
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(kt_256 * nt_ib) << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0x0002, 0x0000),
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(kt_320 * nt_ib) << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0A00, 0x0003, 0x0000),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),

        // MXU: ACC0 = A256*B256 (Regime A, acc_en=0) + A320*B320 (Regime B, acc_en=1); ACC1 = A320*B320 (Regime B, acc_en=0)
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1u << 0, 0, 0),
        enc_cfg(CSR_MXU_SHAPE, (static_cast<uint64_t>(mt_ib) << 28) | (static_cast<uint64_t>(nt_ib) << 14) | kt_256),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
        enc_cfg(CSR_MXU_SHAPE, (static_cast<uint64_t>(mt_ib) << 28) | (static_cast<uint64_t>(nt_ib) << 14) | kt_320),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (1u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0200, 0x0A00),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK1_BASE, 0x0200, 0x0A00),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 1u << 1, 0, 0),

        // PPU_STORE ACC0 -> 0x1000 & ACC1 -> 0x1080
        enc_cfg(CSR_QUANT_0, (6ULL << 32) | (1ULL << 16)),
        enc_cfg(CSR_POSTOP_0, (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, 0ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 1u << 1, 0, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1080, NPU_ADDR_ACC_BANK1_BASE, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 1u << 2, 0, 0),

        enc_cfg(CSR_TMA_ST_SHAPE, (static_cast<uint64_t>(M_ib) << 32) | (static_cast<uint64_t>(N_ib) << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (static_cast<uint64_t>(N_ib) << 16) | 2ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 2, 0, 0),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0x0002, 0x0000, 0x1000),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0x0003, 0x0000, 0x1080),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x5008, 0, 0),
    };
    ok = run_prog(sim, ddr, 0x000180046800ULL, prog_k256_320, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "MXU-07b 4KB IBUF_A Regime A(K_t=256) + Regime B(K_t=320)");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "MXU-07b ALL_DONE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "MXU-07b 0 AXI viol");

    std::vector<uint8_t> out_k192(M_ib * N_ib), out_k256_320(M_ib * N_ib), out_k320(M_ib * N_ib);
    ddr.read(bases[5] + 0x10000ULL, out_k192.data(), out_k192.size());
    ddr.read(bases[5] + 0x20000ULL, out_k256_320.data(), out_k256_320.size());
    ddr.read(bases[5] + 0x30000ULL, out_k320.data(), out_k320.size());
    for (int m = 0; m < M_ib; ++m) {
        for (int n = 0; n < N_ib; ++n) {
            int acc192 = 0, acc256 = 0, acc320 = 0;
            for (int k = 0; k < K_192; ++k) acc192 += A192[m * K_192 + k] * B192[k * N_ib + n];
            for (int k = 0; k < K_256; ++k) acc256 += A256[m * K_256 + k] * B256[k * N_ib + n];
            for (int k = 0; k < K_320; ++k) acc320 += A320[m * K_320 + k] * B320[k * N_ib + n];
            CHECK_EQ(static_cast<int8_t>(out_k192[m * N_ib + n]),
                     ppu_elem_ref(acc192, 0, 1, 6, 0, 0, 0, -128, 127, false, 0),
                     "MXU-07 K_t=192 Regime A 0-ULP");
            CHECK_EQ(static_cast<int8_t>(out_k256_320[m * N_ib + n]),
                     ppu_elem_ref(acc256 + acc320, 0, 1, 6, 0, 0, 0, -128, 127, false, 0),
                     "MXU-07 K_t=256+320 Regime A+B acc 0-ULP");
            CHECK_EQ(static_cast<int8_t>(out_k320[m * N_ib + n]),
                     ppu_elem_ref(acc320, 0, 1, 6, 0, 0, 0, -128, 127, false, 0),
                     "MXU-07 K_t=320 Regime B cyclic refill 0-ULP");
        }
    }

    std::printf("  [PASS] Module 5 (MXU & Dual-Bank ACC): ACC0/ACC1 isolation, multi-tile tail, b2b k_tiles=1, K_t=192/256/320 4KB IBUF_A & mid-flight soft_rst_i\n");
    return 0;
}

// ============================================================================
// Module 6: PPU (INT32->INT8 sat, exact RNE & RTZ ties, Bias+ReLU/CLAMP/RELU6+Res+PerCh@0x0000)
// ============================================================================
int test_mod6_ppu(void *sim, SparseDdr &ddr) {
    uint64_t bases[8] = {0x000100000000ULL, 0, 0, 0, 0x000200000000ULL, 0x000300000000ULL, 0, 0};
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // Construct controlled ACC0 (16x16): A[m,0]=1 (all rows), B[0,n]=1 -> ACC[m,n]=1, or A=0 -> ACC=0
    // Better: A[m,k] = 0 so ACC = 0, then Bias[0..15] directly injects any exact 32-bit signed test values!
    // And for 64-bit Bias+ACC overflow test, also test A[m,k]=127, B[k,n]=127 -> ACC=129032 + INT32_MAX bias!
    std::vector<int8_t> a_zero(16 * 8, 0), b_zero(8 * 16, 0);
    ddr.write(bases[4] + 0x0000, reinterpret_cast<const uint8_t *>(a_zero.data()), 128);
    ddr.write(bases[0] + 0x0000, reinterpret_cast<const uint8_t *>(b_zero.data()), 128);

    // 16 exact tie values for shift=1 (half=1) & shift=3 (half=4):
    //   lanes 0..7:  -7, -5, -3, -1, +1, +3, +5, +7 (all 8 RNE halfway ties for shift=1!)
    //   lanes 8..15: -12, -11, -4, +4, +12, +13, +2000000000, -2000000000 (shift=3 ties + saturation!)
    const int32_t bias_vals[16] = {
        -7, -5, -3, -1, +1, +3, +5, +7,
        -12, -11, -4, +4, +12, +13, 2000000000, -2000000000
    };
    const uint16_t pc_scales[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const int16_t  pc_zps[16]    = {0, -2, +3, -1, +2, 0, -4, +5, 0, 1, -1, 2, -2, 3, 0, 0};
    int8_t res_tile[16 * 16];
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 16; ++n)
            res_tile[m * 16 + n] = static_cast<int8_t>(((m + n) % 15) - 7);
    // Row 0 lane 0 specifically tests Option A (Act before ResAdd): negative q -> RELU -> 0 + res(-5) = -5!
    res_tile[0] = -5;
    res_tile[14] = 50;   // +127 + 50 -> sat +127
    res_tile[15] = -50;  // -128 - 50 -> sat -128

    ddr.write(bases[0] + 0x0100, reinterpret_cast<const uint8_t *>(bias_vals), 64);
    ddr.write(bases[0] + 0x0200, reinterpret_cast<const uint8_t *>(pc_scales), 32);
    ddr.write(bases[0] + 0x0220, reinterpret_cast<const uint8_t *>(pc_zps), 32);
    ddr.write(bases[4] + 0x0200, reinterpret_cast<const uint8_t *>(res_tile), 256);

    // Place pc_zps at L1 0x0000 to verify l1_zp_addr==0x0000 is NEVER skipped!
    // L1 layout: zp=0x0000, a=0x0010, b=0x0800, bias=0x1800, scale=0x1810, res=0x1820
    // Outputs: 0x1000 (RNE shift=1), 0x1010 (RTZ shift=1), 0x1020 (RNE shift=3),
    //          0x1030 (PerCh zp@0x0000 + RELU + ResAdd Option A via slot 2/3),
    //          0x1040 (CLAMP [-5, +5] + shift=0 passthrough)
    std::vector<uint64_t> prog = {
        // Load zp@0x0000, scale@0x1810, bias@0x1800, a@0x0010, b@0x0800, res@0x1820
        enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0000, 0, 0x0220),  // zp -> 0x0000!
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x1810, 0, 0x0200),  // scale
        enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (64ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (64ULL << 16) | 2ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x1800, 0, 0x0100),  // bias
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (8ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (8ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0010, 0, 0x0000),  // a=0
        enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0x0000),  // b=0
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x1820, 0, 0x0200),  // res
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),

        // Zero ACC0
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1, 0, 0),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0010, 0x0800),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 2, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 2, 0, 0),

        // Pass 1: RNE, shift=1, scale=1, zp=0, act=NONE -> L1 0x1000
        enc_cfg(CSR_QUANT_0, (1ULL << 32) | (1ULL << 16)),
        enc_cfg(CSR_POSTOP_0, (0ULL << 35) | (0ULL << 32) | (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, (1ULL << 16) | 0ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0x1800),

        // Pass 2: RTZ, shift=1, scale=1, zp=0, act=NONE -> L1 0x1010 (uses slot 1!)
        enc_cfg(CSR_QUANT_1, (1ULL << 32) | (1ULL << 16)),
        enc_cfg(CSR_POSTOP_1, (1ULL << 35) | (0ULL << 32) | (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, (1ULL << 16) | (1ULL << 2) | 1ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_INT8, 0x1010, NPU_ADDR_ACC_BANK0_BASE, 0x1800),

        // Pass 3: RNE, shift=3, scale=1, zp=0, act=NONE -> L1 0x1020
        enc_cfg(CSR_QUANT_0, (3ULL << 32) | (1ULL << 16)),
        enc_cfg(CSR_POSTOP_0, (0ULL << 35) | (0ULL << 32) | (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, (1ULL << 16) | 0ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_INT8, 0x1020, NPU_ADDR_ACC_BANK0_BASE, 0x1800),

        // Pass 4: Per-Channel (gran=1, scale@0x1810, zp@0x0000!) + RELU + ResAdd(Option A) via slot 2/3 -> L1 0x1030
        enc_cfg(CSR_QUANT_2, (1ULL << 40) | (1ULL << 32) | (0x1810ULL << 16) | 0x0000ULL),
        enc_cfg(CSR_POSTOP_3, (1ULL << 37) | (0ULL << 35) | (1ULL << 32) | (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, (0x1820ULL << 32) | (1ULL << 16) | (3ULL << 2) | 2ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_INT8, 0x1030, NPU_ADDR_ACC_BANK0_BASE, 0x1800),

        // Pass 5: CLAMP [-5, +5] + shift=0 passthrough -> L1 0x1040
        enc_cfg(CSR_QUANT_3, (0ULL << 32) | (1ULL << 16)),
        enc_cfg(CSR_POSTOP_2, (0ULL << 35) | (2ULL << 32) | (5ULL << 16) | 0xFFFBULL),
        enc_cfg(CSR_PPU_ATTR, (1ULL << 16) | (2ULL << 2) | 3ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_INT8, 0x1040, NPU_ADDR_ACC_BANK0_BASE, 0x1800),

        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 4, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 4, 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x1000),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0100, 0x1010),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0200, 0x1020),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0300, 0x1030),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0400, 0x1040),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x6001, 0, 0),
    };
    bool ok = run_prog(sim, ddr, 0x000180050000ULL, prog, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "PPU-01..03 full suite completed");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "PPU ALL_DONE");

    std::vector<uint8_t> p_out[5];
    for (int k = 0; k < 5; ++k) {
        p_out[k].resize(256);
        ddr.read(bases[5] + static_cast<uint64_t>(k) * 0x100ULL, p_out[k].data(), 256);
    }
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int8_t e_rne1 = ppu_elem_ref(0, bias_vals[n], 1, 1, 0, 0, 0, -128, 127, false, 0);
            int8_t e_rtz1 = ppu_elem_ref(0, bias_vals[n], 1, 1, 0, 1, 0, -128, 127, false, 0);
            int8_t e_rne3 = ppu_elem_ref(0, bias_vals[n], 1, 3, 0, 0, 0, -128, 127, false, 0);
            int8_t e_pc   = ppu_elem_ref(0, bias_vals[n], pc_scales[n], 1, pc_zps[n], 0, 1, -128, 127, true, res_tile[m * 16 + n]);
            int8_t e_clmp = ppu_elem_ref(0, bias_vals[n], 1, 0, 0, 0, 2, -5, 5, false, 0);
            CHECK_EQ(static_cast<int8_t>(p_out[0][m * 16 + n]), e_rne1, "PPU RNE shift=1 + sat");
            CHECK_EQ(static_cast<int8_t>(p_out[1][m * 16 + n]), e_rtz1, "PPU RTZ shift=1");
            CHECK_EQ(static_cast<int8_t>(p_out[2][m * 16 + n]), e_rne3, "PPU RNE shift=3");
            CHECK_EQ(static_cast<int8_t>(p_out[3][m * 16 + n]), e_pc,   "PPU PerCh(zp@0)+RELU+ResAdd Option A");
            CHECK_EQ(static_cast<int8_t>(p_out[4][m * 16 + n]), e_clmp, "PPU CLAMP[-5,5]+shift=0");
        }
    }
    // Spot-check Option A specifically: lane 0 row 0 -> bias=-7, shift=1 RNE -> -4, RELU(zp=0) -> 0, + res(-5) = -5
    CHECK_EQ(static_cast<int8_t>(p_out[3][0]), static_cast<int8_t>(-5), "PPU Option A act-before-resadd spot check");

    std::printf("  [PASS] Module 6 (PPU): INT8 sat, RNE/RTZ ties, shift=0/1/3, PerCh(zp@0)+RELU+CLAMP+ResAdd(Option A)+multi-slot\n");
    return 0;
}

// ============================================================================
// Module 7: Vector ALU (ADD/SUB/MUL/MAX, INT8/INT32, sat/wrap, row_bcast, scalar)
// ============================================================================
int test_mod7_vector_alu(void *sim, SparseDdr &ddr) {
    uint64_t bases[8] = {0x000100000000ULL, 0, 0, 0, 0x000200000000ULL, 0x000300000000ULL, 0, 0};
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // 7.1 INT8 ADD/SUB/MUL/MAX (sat=1 & sat=0) + extreme values + non-aligned tail (rows=3, vec_len=21)
    const int r8 = 3, len8 = 21;
    std::vector<uint8_t> a8(r8 * 32, 0xDD), b8(r8 * 32, 0xDD), sent8(r8 * 32, 0xEE);
    const int8_t ext8[] = {-128, -127, -64, -1, 0, 1, 64, 127, -128, 127, -100, 100, -16, 16, -2, 2, -128, 127, -1, 1, 0};
    const int8_t ext8b[] = {-1, 1, -65, -128, 127, 127, 65, 1, -128, 127, -50, 50, 16, -16, 127, -128, 127, -128, -128, 127, -128};
    for (int r = 0; r < r8; ++r) {
        for (int c = 0; c < len8; ++c) {
            a8[r * 32 + c] = static_cast<uint8_t>(ext8[(c + r * 3) % len8]);
            b8[r * 32 + c] = static_cast<uint8_t>(ext8b[(c + r * 5) % len8]);
        }
    }
    const int8_t bcast8[3] = {-128, 127, -15};
    std::vector<uint8_t> bcast8_ln(32, 0);
    for (int r = 0; r < 3; ++r) bcast8_ln[r] = static_cast<uint8_t>(bcast8[r]);

    ddr.write(bases[4] + 0x0000, a8.data(), a8.size());
    ddr.write(bases[4] + 0x0100, b8.data(), b8.size());
    ddr.write(bases[4] + 0x0200, sent8.data(), sent8.size());
    ddr.write(bases[4] + 0x0300, bcast8_ln.data(), 32);

    // 7.2 INT32 ADD/SUB/MUL/MAX (sat=1 & sat=0) + extreme INT32 + row_bcast (rows=2, vec_len=5 -> 20B/row)
    const int r32 = 2, len32 = 5;
    std::vector<int32_t> a32(r32 * 8, 0), b32(r32 * 8, 0);
    const int32_t ext32a[5] = {INT32_MIN, INT32_MAX, -1, 50000, -50000};
    const int32_t ext32b[5] = {-1, 1, INT32_MIN, 50000, 50000};
    for (int r = 0; r < r32; ++r)
        for (int c = 0; c < len32; ++c) {
            a32[r * 8 + c] = ext32a[(c + r) % len32];
            b32[r * 8 + c] = ext32b[(c + r * 2) % len32];
        }
    const int32_t bcast32[8] = {1000, -2000, 0, 0, 0, 0, 0, 0};
    ddr.write(bases[4] + 0x0400, reinterpret_cast<const uint8_t *>(a32.data()), r32 * 32);
    ddr.write(bases[4] + 0x0500, reinterpret_cast<const uint8_t *>(b32.data()), r32 * 32);
    ddr.write(bases[4] + 0x0600, reinterpret_cast<const uint8_t *>(bcast32), 32);

    // L1 destinations (pre-filled with 0xEE for tail check):
    //   0x0100: ADD_SAT8, 0x0110: ADD_WRAP8, 0x0120: SUB_SAT8, 0x0130: SUB_WRAP8,
    //   0x0140: MUL_SAT8, 0x0150: MUL_WRAP8, 0x0160: MAX8, 0x0170: ROW_BCAST ADD_SAT8,
    //   0x0180: S0-a8 (negate), 0x0200: ADD_SAT32, 0x0210: MUL_SAT32, 0x0220: MAX32, 0x0230: ROW_BCAST SUB_SAT32
    std::vector<uint64_t> prog = {
        enc_cfg(CSR_TMA_LD_SHAPE, (3ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),  // a8
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0010, 0, 0x0100),  // b8
        // Pre-fill dst slots 0x0100..0x0180 with sentinel 0xEE
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0100, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0110, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0120, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0130, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0140, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0150, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0160, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0170, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0180, 0, 0x0200),
        enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0020, 0, 0x0300),  // bcast8
        enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0040, 0, 0x0400),  // a32
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0050, 0, 0x0500),  // b32
        enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0060, 0, 0x0600),  // bcast32
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),

        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1, 0, 0),
        // INT8 vector ops (rows=3, vec_len=21, row_stride=0 -> auto=1)
        enc_cfg(CSR_VEC_SHAPE, (static_cast<uint64_t>(r8) << 32) | (static_cast<uint64_t>(len8) << 16) | 0ULL),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 5) | NPU_DTYPE_INT8, 0x0100, 0x0000, 0x0010),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (0u << 5) | NPU_DTYPE_INT8, 0x0110, 0x0000, 0x0010),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_SUB, (1u << 5) | NPU_DTYPE_INT8, 0x0120, 0x0000, 0x0010),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_SUB, (0u << 5) | NPU_DTYPE_INT8, 0x0130, 0x0000, 0x0010),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_MUL, (1u << 5) | NPU_DTYPE_INT8, 0x0140, 0x0000, 0x0010),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_MUL, (0u << 5) | NPU_DTYPE_INT8, 0x0150, 0x0000, 0x0010),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_MAX, NPU_DTYPE_INT8,             0x0160, 0x0000, 0x0010),
        // S0(ZERO) - a8 with sat_en=1 (negates -128 -> +127!)
        enc(NPU_CLASS_VEC, NPU_OP_VEC_SUB, (1u << 5) | NPU_DTYPE_INT8, 0x0180, 0xF000, 0x0000),
        // INT8 row_bcast_en=1
        enc_cfg(CSR_VEC_SHAPE, (1ULL << 47) | (static_cast<uint64_t>(r8) << 32) | (static_cast<uint64_t>(len8) << 16) | 1ULL),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 5) | NPU_DTYPE_INT8, 0x0170, 0x0000, 0x0020),

        // INT32 vector ops (rows=2, vec_len=5, row_stride=1)
        enc_cfg(CSR_VEC_SHAPE, (static_cast<uint64_t>(r32) << 32) | (static_cast<uint64_t>(len32) << 16) | 1ULL),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 5) | NPU_DTYPE_INT32, 0x0200, 0x0040, 0x0050),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_MUL, (1u << 5) | NPU_DTYPE_INT32, 0x0210, 0x0040, 0x0050),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_MAX, NPU_DTYPE_INT32,             0x0220, 0x0040, 0x0050),
        enc_cfg(CSR_VEC_SHAPE, (1ULL << 47) | (static_cast<uint64_t>(r32) << 32) | (static_cast<uint64_t>(len32) << 16) | 1ULL),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_SUB, (1u << 5) | NPU_DTYPE_INT32, 0x0230, 0x0040, 0x0060),

        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 2, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 2, 0, 0),

        // Store all 9 INT8 outputs (3 lines each) & 4 INT32 outputs (2 lines each)
        enc_cfg(CSR_TMA_ST_SHAPE, (3ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x0100),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0100, 0x0110),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0200, 0x0120),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0300, 0x0130),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0400, 0x0140),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0500, 0x0150),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0600, 0x0160),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0700, 0x0170),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0800, 0x0180),
        enc_cfg(CSR_TMA_ST_SHAPE, (2ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1000, 0x0200),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1100, 0x0210),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1200, 0x0220),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1300, 0x0230),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x7001, 0, 0),
    };
    bool ok = run_prog(sim, ddr, 0x000180060000ULL, prog, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "VEC-01..04 full ALU suite");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "VEC ALL_DONE");

    auto sat8 = [](int v) -> int8_t { return static_cast<int8_t>(std::max(-128, std::min(127, v))); };
    auto sat32 = [](int64_t v) -> int32_t {
        if (v > INT32_MAX) return INT32_MAX;
        if (v < INT32_MIN) return INT32_MIN;
        return static_cast<int32_t>(v);
    };

    std::vector<uint8_t> v8[9];
    for (int k = 0; k < 9; ++k) {
        v8[k].resize(r8 * 32);
        ddr.read(bases[5] + static_cast<uint64_t>(k) * 0x100ULL, v8[k].data(), r8 * 32);
    }
    for (int r = 0; r < r8; ++r) {
        for (int c = 0; c < 32; ++c) {
            int idx = r * 32 + c;
            if (c >= len8) {
                for (int k = 0; k < 9; ++k) CHECK_EQ(v8[k][idx], 0xEEu, "VEC INT8 tail wstrb preserved");
                continue;
            }
            int a = static_cast<int8_t>(a8[idx]);
            int b = static_cast<int8_t>(b8[idx]);
            CHECK_EQ(static_cast<int8_t>(v8[0][idx]), sat8(a + b), "VEC_ADD sat8");
            CHECK_EQ(static_cast<int8_t>(v8[1][idx]), static_cast<int8_t>((a + b) & 0xFF), "VEC_ADD wrap8");
            CHECK_EQ(static_cast<int8_t>(v8[2][idx]), sat8(a - b), "VEC_SUB sat8");
            CHECK_EQ(static_cast<int8_t>(v8[3][idx]), static_cast<int8_t>((a - b) & 0xFF), "VEC_SUB wrap8");
            CHECK_EQ(static_cast<int8_t>(v8[4][idx]), sat8(a * b), "VEC_MUL sat8");
            CHECK_EQ(static_cast<int8_t>(v8[5][idx]), static_cast<int8_t>((a * b) & 0xFF), "VEC_MUL wrap8");
            CHECK_EQ(static_cast<int8_t>(v8[6][idx]), static_cast<int8_t>(std::max(a, b)), "VEC_MAX8");
            CHECK_EQ(static_cast<int8_t>(v8[7][idx]), sat8(a + bcast8[r]), "VEC row_bcast8");
            CHECK_EQ(static_cast<int8_t>(v8[8][idx]), sat8(0 - a), "VEC S0-a negate sat8");
        }
    }

    int32_t v32[4][16];
    for (int k = 0; k < 4; ++k) {
        ddr.read(bases[5] + 0x1000 + static_cast<uint64_t>(k) * 0x100ULL,
                 reinterpret_cast<uint8_t *>(v32[k]), r32 * 32);
    }
    for (int r = 0; r < r32; ++r) {
        for (int c = 0; c < len32; ++c) {
            int idx = r * 8 + c;
            int64_t a = a32[idx], b = b32[idx];
            CHECK_EQ(v32[0][idx], sat32(a + b), "VEC_ADD sat32");
            CHECK_EQ(v32[1][idx], sat32(a * b), "VEC_MUL sat32");
            CHECK_EQ(v32[2][idx], static_cast<int32_t>(std::max(a, b)), "VEC_MAX32");
            CHECK_EQ(v32[3][idx], sat32(a - static_cast<int64_t>(bcast32[r])), "VEC row_bcast32");
        }
    }

    // 7.3 Vector 17-bit Non-Wraparound OOB Pre-Check (large vlen: INT8>=65505, INT32>=16384; dst/src stride wrap)
    //     + Zero Partial Dirty Write Verification
    std::vector<uint8_t> vec_sent(64, 0xEEu);
    ddr.write(bases[4] + 0x2000ULL, vec_sent.data(), 64);
    ok = run_prog(sim, ddr, 0x000180062000ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x1900, 0, 0x2000),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x1000, 0, 0x2000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x7002, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "VEC-05 pre-fill OOB sentinel lines");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "VEC-05 sentinel ALL_DONE");

    struct VecOobCase {
        const char *tag;
        uint64_t shape;
        uint8_t flags;
        uint16_t dst, src0, src1;
    };
    const std::vector<VecOobCase> vec_oob_cases = {
        {"VEC-05a INT8 vlen=65505(0xFFE1) @ dst=0x1900",
         (1ULL << 32) | (0xFFE1ULL << 16) | 0ULL, (1u << 5) | NPU_DTYPE_INT8, 0x1900, 0x0000, 0x0000},
        {"VEC-05b INT8 vlen=65535(0xFFFF) @ dst=0x1900",
         (1ULL << 32) | (0xFFFFULL << 16) | 0ULL, (1u << 5) | NPU_DTYPE_INT8, 0x1900, 0x0000, 0x0000},
        {"VEC-05c INT32 vlen=16384(0x4000) @ dst=0x1900",
         (1ULL << 32) | (16384ULL << 16) | 0ULL, (1u << 5) | NPU_DTYPE_INT32, 0x1900, 0x0000, 0x0000},
        {"VEC-05d INT32 vlen=16385(0x4001) @ dst=0x1900",
         (1ULL << 32) | (16385ULL << 16) | 0ULL, (1u << 5) | NPU_DTYPE_INT32, 0x1900, 0x0000, 0x0000},
        {"VEC-05e INT32 vlen=32768(0x8000) @ dst=0x1001",
         (1ULL << 32) | (32768ULL << 16) | 0ULL, (1u << 5) | NPU_DTYPE_INT32, 0x1001, 0x0000, 0x0000},
        {"VEC-05f dst 17b wrap (0x1000 + 0xF000 = 0x10000)",
         (2ULL << 32) | (32ULL << 16) | 0xF000ULL, (1u << 5) | NPU_DTYPE_INT8, 0x1000, 0x0000, 0x0000},
        {"VEC-05g src0 17b wrap (0x1000 + 0xF000 = 0x10000)",
         (2ULL << 32) | (32ULL << 16) | 0xF000ULL, (1u << 5) | NPU_DTYPE_INT8, 0x1000, 0x1000, 0x0000},
        {"VEC-05h src1 17b wrap (0x1000 + 0xF000 = 0x10000)",
         (2ULL << 32) | (32ULL << 16) | 0xF000ULL, (1u << 5) | NPU_DTYPE_INT8, 0x1000, 0x0000, 0x1000},
        {"VEC-05i dst=0xEFFF non-scalar OOB",
         (1ULL << 32) | (32ULL << 16) | 1ULL, (1u << 5) | NPU_DTYPE_INT8, 0xEFFF, 0x0000, 0x0000},
        {"VEC-05j row_bcast src1=0x1FFF rows=64 OOB",
         (1ULL << 47) | (64ULL << 32) | (32ULL << 16) | 1ULL, (1u << 5) | NPU_DTYPE_INT8, 0x1000, 0x0000, 0x1FFF},
    };
    for (size_t idx = 0; idx < vec_oob_cases.size(); ++idx) {
        const auto &c = vec_oob_cases[idx];
        ok = run_prog(sim, ddr, 0x000180062200ULL + idx * 0x100ULL,
                      {
                          enc_cfg(CSR_VEC_SHAPE, c.shape),
                          enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, c.flags, c.dst, c.src0, c.src1),
                          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                      },
                      bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok, c.tag);
        CHECK_EQ(irq, NPU_IRQ_BIT_L1_OOB, c.tag);
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, c.tag);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), c.tag);
    }

    // Read back 0x1900 & 0x1000 after all 10 Vector OOB traps -> verify 0xEE sentinel 100% intact (zero partial dirty write)
    ok = run_prog(sim, ddr, 0x000180063000ULL,
                  {
                      enc_cfg(CSR_TMA_ST_SHAPE, (2ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x2000, 0x1900),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x2100, 0x1000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x7003, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok, "VEC-05 zero partial dirty write readback");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "VEC-05 readback ALL_DONE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "VEC-05 readback 0 AXI viol");
    std::vector<uint8_t> got_vs0(64, 0), got_vs1(64, 0);
    ddr.read(bases[5] + 0x2000ULL, got_vs0.data(), 64);
    ddr.read(bases[5] + 0x2100ULL, got_vs1.data(), 64);
    for (int i = 0; i < 64; ++i) {
        CHECK_EQ(got_vs0[i], 0xEEu, "VEC-05 0x1900 zero partial dirty write");
        CHECK_EQ(got_vs1[i], 0xEEu, "VEC-05 0x1000 zero partial dirty write");
    }

    std::printf("  [PASS] Module 7 (Vector ALU): ADD/SUB/MUL/MAX INT8+INT32 sat/wrap, row_bcast, S0 negate, tail wstrb & 17b OOB zero dirty write\n");
    return 0;
}

// ============================================================================
// Module 8: True Asynchronous Dual-Clock CDC Stress (ASYNC_AXI_CDC=1, Coprime Ratios)
//   Verifies u_cdc_axil_* (5-ch MMIO), u_cdc_axi_* (5-ch DMA), and irq_sync_q
//   under coprime clk_core : clk_axi frequency ratios (e.g. 100:173 and 173:100).
// ============================================================================
int test_cdc_async_stress(void *sim, SparseDdr &ddr, uint32_t seed, uint32_t max_stall) {
    // CDC-01: High-frequency AXI4-Lite MMIO burst sweep across u_cdc_axil_aw/w/b/ar/r
    uint32_t isa_ver = 0, cap_lo = 0, sku_geom = 0;
    CHECK_EQ(npu_sim_mmio_read32(sim, CSU_ISA_VER, &isa_ver), 0, "CDC-01 read ISA_VER");
    CHECK_EQ(npu_sim_mmio_read32(sim, CSU_CAP_MASK_LO, &cap_lo), 0, "CDC-01 read CAP_LO");
    CHECK_EQ(npu_sim_mmio_read32(sim, CSU_SKU_GEOM, &sku_geom), 0, "CDC-01 read SKU_GEOM");
    CHECK_EQ(isa_ver, 0x01010000u, "CDC-01 ISA_VER exact");
    CHECK_EQ(cap_lo, 0x21u, "CDC-01 CAP_LO exact (CAP_INT8 | CAP_IM2COL)");
    CHECK_EQ(sku_geom, 0x10400448u, "CDC-01 SKU_GEOM exact");

    for (uint32_t round = 0; round < 32; ++round) {
        for (uint32_t k = 0; k < 8; ++k) {
            uint32_t lo = ((round * 0x13579BDFu) ^ (k * 0x2468ACE1u) ^ (1u << (round % 32))) & 0xFFFFFFFFu;
            uint32_t hi = ((round * 0x1234u + k * 0x567u) ^ 0xA55Au) & 0xFFFFu;
            CHECK_EQ(npu_sim_mmio_write32(sim, CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE, lo), 0, "CDC-01 wr LO");
            CHECK_EQ(npu_sim_mmio_write32(sim, CSU_EXT_BASE0_HI + k * CSU_EXT_BASE_STRIDE, hi), 0, "CDC-01 wr HI");
        }
        for (uint32_t k = 0; k < 8; ++k) {
            uint32_t exp_lo = ((round * 0x13579BDFu) ^ (k * 0x2468ACE1u) ^ (1u << (round % 32))) & 0xFFFFFFFFu;
            uint32_t exp_hi = ((round * 0x1234u + k * 0x567u) ^ 0xA55Au) & 0xFFFFu;
            uint32_t got_lo = 0, got_hi = 0;
            CHECK_EQ(npu_sim_mmio_read32(sim, CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE, &got_lo), 0, "CDC-01 rd LO");
            CHECK_EQ(npu_sim_mmio_read32(sim, CSU_EXT_BASE0_HI + k * CSU_EXT_BASE_STRIDE, &got_hi), 0, "CDC-01 rd HI");
            CHECK_EQ(got_lo, exp_lo, "CDC-01 EXT_BASE_LO bit-exact across CDC");
            CHECK_EQ(got_hi, exp_hi, "CDC-01 EXT_BASE_HI bit-exact across CDC");
        }
    }

    // CDC-02: Rapid-fire back-to-back DMA (4KB-crossing) + Slow-Mode MXU + PPU + VEC + IRQ sync stress
    uint64_t bases[8] = {
        0x000200000000ULL, 0, 0, 0,
        0x000300000FC0ULL,  // Deliberately starts 64B before 4KB boundary to stress 4KB split across CDC!
        0x000400000FE0ULL,  // Deliberately crosses 4KB boundary on TMA_STORE_2D write bursts!
        0, 0
    };
    const int kt_cdc = 18;  // K=144 (> 128 slow-mode!)
    const int K_cdc = kt_cdc * 8;
    std::vector<int8_t> A_cdc(16 * K_cdc), B_cdc(K_cdc * 32);
    for (int m = 0; m < 16; ++m)
        for (int k = 0; k < K_cdc; ++k)
            A_cdc[m * K_cdc + k] = static_cast<int8_t>(((m * 9 - k * 5 + 3) % 19) - 9);
    for (int k = 0; k < K_cdc; ++k)
        for (int n = 0; n < 32; ++n)
            B_cdc[k * 32 + n] = static_cast<int8_t>(((k * 7 + n * 3 - 6) % 17) - 8);
    auto B_cdc_f = pack_fractal_b(B_cdc, kt_cdc, 2);
    ddr.write(bases[4] + 0x0000ULL, reinterpret_cast<const uint8_t *>(A_cdc.data()), A_cdc.size());
    ddr.write(bases[0] + 0x0000ULL, B_cdc_f.data(), B_cdc_f.size());

    std::vector<uint64_t> prog_cdc = {
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (static_cast<uint64_t>(K_cdc) << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(K_cdc) << 16) | 5ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, (1u << 5) | 4, 0x0000, 0, 0x0000),
        enc_cfg(CSR_TMA_LD_SHAPE, (static_cast<uint64_t>(kt_cdc * 2) << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0x0000),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),

        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1, 0, 0),
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (2ULL << 14) | static_cast<uint64_t>(kt_cdc)),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | (0u << 4) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 2, 0, 0),

        enc_cfg(CSR_QUANT_0, (5ULL << 32) | (1ULL << 16)),
        enc_cfg(CSR_POSTOP_0, (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, 0ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 2, 0, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 3, 0, 0),

        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 3, 0, 0),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x1000),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0xC0DC, 0, 0),
    };

    // Run 4 rapid-fire consecutive jobs across CDC with varying AXI backpressure to hammer Gray FIFO FULL/EMPTY & irq_sync_q
    for (uint32_t iter = 0; iter < 4; ++iter) {
        std::vector<uint8_t> sent(512 + 64, 0xA5);
        ddr.write(bases[5] + 0x0000ULL, sent.data(), sent.size());
        npu_sim_set_axi_profile(sim, seed + iter * 17u, (iter % 2 == 0) ? max_stall : (max_stall + 4u), 0);
        uint32_t irq = 0, comp = 0;
        uint64_t cyc = 0;
        bool ok = run_prog(sim, ddr, 0x000180080000ULL + iter * 0x200ULL, prog_cdc, bases, &irq, &comp, &cyc, 600000);
        CHECK_TRUE(ok, "CDC-02 rapid-fire job completed across async CDC");
        CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "CDC-02 IRQ ALL_DONE across irq_sync_q");
        CHECK_EQ(comp, 0xC0DCu, "CDC-02 comp_code exact across CDC");
        // Verify IRQ cleared cleanly across irq_sync_q
        uint32_t post_irq = 0xFFu;
        npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &post_irq);
        CHECK_EQ(post_irq, 0u, "CDC-02 IRQ_STATUS cleared cleanly");

        std::vector<uint8_t> got(512 + 64, 0);
        ddr.read(bases[5] + 0x0000ULL, got.data(), got.size());
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 32; ++n) {
                int acc = 0;
                for (int k = 0; k < K_cdc; ++k) acc += A_cdc[m * K_cdc + k] * B_cdc[k * 32 + n];
                CHECK_EQ(static_cast<int8_t>(got[m * 32 + n]),
                         ppu_elem_ref(acc, 0, 1, 5, 0, 0, 0, -128, 127, false, 0),
                         "CDC-02 DMA+MXU+PPU 0-ULP bit-exact across CDC");
            }
        }
        for (int i = 0; i < 64; ++i) CHECK_EQ(got[512 + i], 0xA5u, "CDC-02 trailing sentinel intact");
    }

    // CDC-03: Mid-burst AXI_SLVERR + Soft-Reset across Async CDC + Immediate 0-ULP Recovery
    npu_sim_set_axi_profile(sim, seed + 99u, max_stall, bases[4] + 0x0060ULL);
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;
    bool ok = run_prog(sim, ddr, 0x000180081000ULL,
                       {
                           enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (256ULL << 16)),
                           enc_cfg(CSR_TMA_LD_STRIDE, (256ULL << 16) | 8ULL),
                           enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),
                           enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                       },
                       bases, &irq, &comp, &cyc, 300000);
    CHECK_TRUE(ok, "CDC-03 Read SLVERR IRQ across async CDC");
    CHECK_EQ(irq, NPU_IRQ_BIT_AXI_BUS_ERR, "CDC-03 AXI_BUS_ERR bit3 across irq_sync_q");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "CDC-03 Read SLVERR 0 AXI viol");
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "CDC-03 soft_reset across CDC");

    // Immediate clean recovery job after CDC fault + soft-reset
    ok = run_prog(sim, ddr, 0x000180080000ULL, prog_cdc, bases, &irq, &comp, &cyc, 600000);
    CHECK_TRUE(ok, "CDC-03 post-reset recovery across async CDC");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "CDC-03 recovery ALL_DONE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "CDC-03 0 AXI viol");

    std::printf("  [PASS] Module 8 (Async CDC Stress): 32x16 MMIO sweep, 4x 4KB-split DMA+MXU+IRQ, SLVERR+SoftRst recovery (0 AXI viol)\n");
    return 0;
}

// ============================================================================
// Pure-Integer Reference Math Helpers for Phase 2A-2 Vision DV (TC-DV-V01..V09)
// ============================================================================
bool fp16_scale_to_step_q16_ref(uint16_t scale_u16, uint32_t *out_step) {
    uint32_t s = (scale_u16 >> 15) & 1u;
    uint32_t e = (scale_u16 >> 10) & 0x1Fu;
    uint32_t m = scale_u16 & 0x3FFu;
    if (s == 1u || e == 31u) return false;
    if (e == 0u) {
        if (m <= 256u) return false;
        uint64_t num = 1ULL << 40;
        *out_step = static_cast<uint32_t>((num + m - 1ULL) / m);
        return true;
    }
    uint64_t num = 1ULL << (41u - e);
    uint64_t den = 1024ULL + m;
    *out_step = static_cast<uint32_t>((num + den - 1ULL) / den);
    return true;
}

std::vector<uint8_t> im2col_ref(const std::vector<uint8_t> &fmap,
                                int in_h, int in_w, int in_c,
                                int kh, int kw, int sh, int sw, int dil_h, int dil_w,
                                int pad_top, int pad_left,
                                int out_w, int oh_start, int ow_start, int oh_off,
                                int out_pix_cnt, int ic_tile_off, int ic_tile_bytes,
                                int out_layout, bool pad_en, uint8_t pad_val,
                                int l1_stride_lines) {
    const uint8_t pad_b = pad_en ? pad_val : 0x00u;
    const int num_taps = kh * kw;
    int s_min = 0, s_line = 0, s_tap = 0, l_tot = 0;
    if (out_layout == 0) {
        s_min = (num_taps * ic_tile_bytes + 31) / 32;
        s_line = (l1_stride_lines != 0) ? l1_stride_lines : s_min;
        l_tot = (out_pix_cnt - 1) * s_line + s_min;
    } else {
        s_min = (ic_tile_bytes + 31) / 32;
        s_line = (l1_stride_lines != 0) ? l1_stride_lines : s_min;
        s_tap = out_pix_cnt * s_line;
        l_tot = (num_taps * out_pix_cnt - 1) * s_line + s_min;
    }
    std::vector<uint8_t> out(static_cast<size_t>(l_tot) * 32u, pad_b);
    int oh = oh_start + oh_off;
    int ow = ow_start;
    for (int p = 0; p < out_pix_cnt; ++p) {
        for (int r = 0; r < kh; ++r) {
            int ih = oh * sh - pad_top + r * dil_h;
            for (int s = 0; s < kw; ++s) {
                int iw = ow * sw - pad_left + s * dil_w;
                if (ih < 0 || ih >= in_h || iw < 0 || iw >= in_w) continue;
                int t = r * kw + s;
                size_t src_off = static_cast<size_t>((ih * in_w + iw) * in_c + ic_tile_off);
                size_t dst_off = (out_layout == 0)
                                     ? (static_cast<size_t>(p * s_line) * 32u + static_cast<size_t>(t * ic_tile_bytes))
                                     : (static_cast<size_t>(t * s_tap + p * s_line) * 32u);
                std::memcpy(out.data() + dst_off, fmap.data() + src_off, static_cast<size_t>(ic_tile_bytes));
            }
        }
        if (ow + 1 == out_w) {
            ow = 0;
            oh += 1;
        } else {
            ow += 1;
        }
    }
    return out;
}

std::vector<uint8_t> resize_ref(const std::vector<uint8_t> &src,
                                int in_h, int in_w, int out_h, int out_w,
                                int y_off, int x_off, int c_lines,
                                uint16_t scale_h_fp16, uint16_t scale_w_fp16,
                                int mode, int coord_mode, int align_corners, int dtype) {
    uint32_t step_y = 0, step_x = 0;
    fp16_scale_to_step_q16_ref(scale_h_fp16, &step_y);
    fp16_scale_to_step_q16_ref(scale_w_fp16, &step_x);
    const size_t c_bytes = static_cast<size_t>(c_lines) * 32u;
    std::vector<uint8_t> dst(static_cast<size_t>(out_h * out_w) * c_bytes, 0);
    const int64_t max_uy = static_cast<int64_t>(in_h - 1) << 16;
    const int64_t max_ux = static_cast<int64_t>(in_w - 1) << 16;

    for (int yl = 0; yl < out_h; ++yl) {
        int64_t yg = y_off + yl;
        int64_t uy = 0;
        if (align_corners) uy = (in_h == 1) ? 0 : (yg * static_cast<int64_t>(step_y));
        else if (coord_mode == 1) uy = yg * static_cast<int64_t>(step_y) + static_cast<int64_t>(step_y >> 1) - 32768LL;
        else uy = yg * static_cast<int64_t>(step_y);

        for (int xl = 0; xl < out_w; ++xl) {
            int64_t xg = x_off + xl;
            int64_t ux = 0;
            if (align_corners) ux = (in_w == 1) ? 0 : (xg * static_cast<int64_t>(step_x));
            else if (coord_mode == 1) ux = xg * static_cast<int64_t>(step_x) + static_cast<int64_t>(step_x >> 1) - 32768LL;
            else ux = xg * static_cast<int64_t>(step_x);

            size_t d_base = static_cast<size_t>(yl * out_w + xl) * c_bytes;
            if (mode == 0) {
                int64_t iy = std::max<int64_t>(0, std::min<int64_t>(in_h - 1, uy >> 16));
                int64_t ix = std::max<int64_t>(0, std::min<int64_t>(in_w - 1, ux >> 16));
                size_t s_base = static_cast<size_t>(iy * in_w + ix) * c_bytes;
                std::memcpy(dst.data() + d_base, src.data() + s_base, c_bytes);
            } else {
                int64_t uyc = std::max<int64_t>(0, std::min<int64_t>(max_uy, uy));
                int64_t uxc = std::max<int64_t>(0, std::min<int64_t>(max_ux, ux));
                int y0 = static_cast<int>(uyc >> 16);
                int y1 = (y0 + 1 < in_h) ? (y0 + 1) : (in_h - 1);
                int x0 = static_cast<int>(uxc >> 16);
                int x1 = (x0 + 1 < in_w) ? (x0 + 1) : (in_w - 1);
                int64_t wy = shift_round_ref(static_cast<int64_t>(uyc & 0xFFFFLL), 8, 0);
                int64_t wx = shift_round_ref(static_cast<int64_t>(uxc & 0xFFFFLL), 8, 0);
                int64_t w00 = (256 - wy) * (256 - wx);
                int64_t w01 = (256 - wy) * wx;
                int64_t w10 = wy * (256 - wx);
                int64_t w11 = wy * wx;
                size_t b00 = static_cast<size_t>(y0 * in_w + x0) * c_bytes;
                size_t b01 = static_cast<size_t>(y0 * in_w + x1) * c_bytes;
                size_t b10 = static_cast<size_t>(y1 * in_w + x0) * c_bytes;
                size_t b11 = static_cast<size_t>(y1 * in_w + x1) * c_bytes;
                for (size_t k = 0; k < c_bytes; ++k) {
                    if (dtype == NPU_DTYPE_INT8) {
                        int64_t acc = w00 * static_cast<int8_t>(src[b00 + k]) +
                                      w01 * static_cast<int8_t>(src[b01 + k]) +
                                      w10 * static_cast<int8_t>(src[b10 + k]) +
                                      w11 * static_cast<int8_t>(src[b11 + k]);
                        int64_t v = std::max<int64_t>(-128, std::min<int64_t>(127, shift_round_ref(acc, 16, 0)));
                        dst[d_base + k] = static_cast<uint8_t>(static_cast<int8_t>(v));
                    } else {
                        int64_t acc = w00 * static_cast<int64_t>(src[b00 + k]) +
                                      w01 * static_cast<int64_t>(src[b01 + k]) +
                                      w10 * static_cast<int64_t>(src[b10 + k]) +
                                      w11 * static_cast<int64_t>(src[b11 + k]);
                        int64_t v = std::max<int64_t>(0, std::min<int64_t>(255, shift_round_ref(acc, 16, 0)));
                        dst[d_base + k] = static_cast<uint8_t>(v);
                    }
                }
            }
        }
    }
    return dst;
}

uint16_t int_to_fp16_ref(int64_t v, uint8_t round_mode, bool sat_en) {
    if (v == 0) return 0x0000u;
    uint16_t s = (v < 0) ? 1u : 0u;
    uint64_t mag = (v < 0) ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
    int k = 63;
    while (k > 0 && ((mag >> k) & 1ULL) == 0ULL) --k;
    if (k <= 10) {
        uint64_t q = mag << (10 - k);
        return static_cast<uint16_t>((s << 15) | ((k + 15) << 10) | (q & 0x3FFu));
    }
    int sh = k - 10;
    uint64_t q = mag >> sh;
    uint64_t rem = mag & ((1ULL << sh) - 1ULL);
    uint64_t half = 1ULL << (sh - 1);
    if (round_mode == 0 && (rem > half || (rem == half && (q & 1ULL)))) q += 1ULL;
    if (q == 0x800ULL) {
        q = 0x400ULL;
        k += 1;
    }
    if (k > 15) {
        if (round_mode == 1) return static_cast<uint16_t>((s << 15) | 0x7BFFu);
        return static_cast<uint16_t>((s << 15) | (sat_en ? 0x7BFFu : 0x7C00u));
    }
    return static_cast<uint16_t>((s << 15) | ((k + 15) << 10) | (q & 0x3FFu));
}

int64_t fp16_to_int_ref(uint16_t h, uint8_t dst_dtype, uint8_t round_mode, bool sat_en) {
    int64_t dmin = -128, dmax = 127;
    if (dst_dtype == NPU_DTYPE_UINT8) { dmin = 0; dmax = 255; }
    else if (dst_dtype == NPU_DTYPE_INT16) { dmin = -32768; dmax = 32767; }
    else if (dst_dtype == NPU_DTYPE_INT32) { dmin = INT32_MIN; dmax = INT32_MAX; }

    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 31u) {
        if (m != 0u) return 0;
        return s ? dmin : dmax;
    }
    if (e == 0u) return 0;
    int e_unb = static_cast<int>(e) - 15;
    uint64_t sig = (1ULL << 10) | m;
    int sh = 10 - e_unb;
    uint64_t mag = 0;
    if (sh <= 0) {
        mag = sig << (-sh);
    } else if (sh <= 12) {
        mag = sig >> sh;
        uint64_t rem = sig & ((1ULL << sh) - 1ULL);
        uint64_t half = 1ULL << (sh - 1);
        if (round_mode == 0 && (rem > half || (rem == half && (mag & 1ULL)))) mag += 1ULL;
    }
    int64_t n = s ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
    if (sat_en) return std::max(dmin, std::min(dmax, n));
    if (dst_dtype == NPU_DTYPE_INT8) return static_cast<int8_t>(n & 0xFF);
    if (dst_dtype == NPU_DTYPE_UINT8) return static_cast<uint8_t>(n & 0xFF);
    if (dst_dtype == NPU_DTYPE_INT16) return static_cast<int16_t>(n & 0xFFFF);
    return static_cast<int32_t>(n & 0xFFFFFFFFLL);
}

// ============================================================================
// Module 9: Phase 2A-2 Vision CNN Microarchitecture Blind DV (TC-DV-V01..V09)
// ============================================================================
int test_dv_v01_v02_tma_im2col(void *sim, SparseDdr &ddr, uint32_t seed, uint32_t max_stall) {
    uint64_t bases[8] = {
        0x000100000000ULL, 0x000200000000ULL, 0, 0,
        0x000300000000ULL, 0x000400000000ULL, 0, 0
    };
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // -------------------------------------------------------------------------
    // TC-DV-V01a: Exact 3x3x4 worked example + SLVERR traps before & after fmap
    //   proving OOB taps emit ZERO external AXI AR bursts!
    //   Covers out_layout=0/1, ow_start=out_w-1 roll, pad_val=0x8B / 0x80 / 0x00 & pad_en=0.
    // -------------------------------------------------------------------------
    const uint32_t fmap_off_a = 0x2000u;
    std::vector<uint8_t> fmap_a(3 * 3 * 4);
    for (size_t i = 0; i < fmap_a.size(); ++i) fmap_a[i] = static_cast<uint8_t>(0x10u + i);
    ddr.write(bases[1] + fmap_off_a, fmap_a.data(), fmap_a.size());
    // Poison BOTH before and after fmap_a with SLVERR!
    ddr.slverr_range_lo  = bases[1];
    ddr.slverr_range_hi  = bases[1] + fmap_off_a;
    ddr.slverr_range2_lo = bases[1] + fmap_off_a + fmap_a.size();
    ddr.slverr_range2_hi = bases[1] + fmap_off_a + fmap_a.size() + 4096u;

    const uint64_t csr_fmap_a = (0ULL << 46) | (static_cast<uint64_t>(NPU_DTYPE_INT8) << 42) |
                                (3ULL << 28) | (3ULL << 14) | 4ULL;
    const uint64_t csr_kern_a = (1ULL << 28) | (1ULL << 24) | (1ULL << 12) | (1ULL << 4);  // 2x2 s=1 d=1 pT=1 pL=1
    const uint64_t csr_tile_a = (3ULL << 37) | (0ULL << 26) | (2ULL << 15) | (1ULL << 8) | 3ULL;  // out_w=3 ow=2 pix=2 ic=4

    std::vector<uint8_t> sent_a(20 * 32 + 64, 0xA5u);
    ddr.write(bases[5] + 0x0000ULL, sent_a.data(), sent_a.size());

    std::vector<uint64_t> prog_v01a = {
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(fmap_off_a) << 16) | 0ULL),
        enc_cfg(CSR_TMA_LD_SHAPE, 0x8BULL),  // pad_val = act_zp = -117 (0x8B)
        enc_cfg(CSR_IM2COL_FMAP, csr_fmap_a),
        enc_cfg(CSR_IM2COL_KERNEL, csr_kern_a),
        enc_cfg(CSR_IM2COL_TILE, csr_tile_a),
        // 1) out_layout=0, pad_en=1, pad_val=0x8B -> L1 0x0100 (2 lines)
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, (0u << 4) | (1u << 3) | 1u, 0x0100, 0, 0),
        // 2) out_layout=1, pad_en=1, pad_val=0x8B -> L1 0x0110 (8 lines)
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, (1u << 4) | (1u << 3) | 1u, 0x0110, 0, 0),
        // 3) MaxPool2d pad_val = q_min = 0x80 (-128), out_layout=1 -> L1 0x0120 (8 lines)
        enc_cfg(CSR_TMA_LD_SHAPE, 0x80ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, (1u << 4) | (1u << 3) | 1u, 0x0120, 0, 0),
        // 4) pad_en=0 (must fill 0x00 even with pad_val=0x80) -> L1 0x0130 (2 lines)
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, (0u << 4) | (0u << 3) | 1u, 0x0130, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 0, 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (2ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x0100),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0040, 0x0130),
        enc_cfg(CSR_TMA_ST_SHAPE, (8ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0080, 0x0110),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0180, 0x0120),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9001, 0, 0),
    };
    npu_sim_set_axi_profile(sim, seed + 101u, std::max<uint32_t>(max_stall, 6u), 0);
    bool ok = run_prog(sim, ddr, 0x000180090000ULL, prog_v01a, bases, &irq, &comp, &cyc);
    ddr.slverr_range_lo = ddr.slverr_range_hi = 0;
    ddr.slverr_range2_lo = ddr.slverr_range2_hi = 0;
    CHECK_TRUE(ok, "TC-DV-V01a Im2Col OOB SLVERR trap completed");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TC-DV-V01a ALL_DONE (zero OOB AXI reads)");
    CHECK_EQ(comp, 0x9001u, "TC-DV-V01a COMP_CODE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V01a 0 AXI viol");

    auto exp_l0 = im2col_ref(fmap_a, 3, 3, 4, 2, 2, 1, 1, 1, 1, 1, 1, 3, 0, 2, 0, 2, 0, 4, 0, true, 0x8Bu, 0);
    auto exp_l0z = im2col_ref(fmap_a, 3, 3, 4, 2, 2, 1, 1, 1, 1, 1, 1, 3, 0, 2, 0, 2, 0, 4, 0, false, 0x80u, 0);
    auto exp_l1 = im2col_ref(fmap_a, 3, 3, 4, 2, 2, 1, 1, 1, 1, 1, 1, 3, 0, 2, 0, 2, 0, 4, 1, true, 0x8Bu, 0);
    auto exp_l1q = im2col_ref(fmap_a, 3, 3, 4, 2, 2, 1, 1, 1, 1, 1, 1, 3, 0, 2, 0, 2, 0, 4, 1, true, 0x80u, 0);
    std::vector<uint8_t> got_v01a(0x280 + 64, 0);
    ddr.read(bases[5] + 0x0000ULL, got_v01a.data(), got_v01a.size());
    CHECK_TRUE(std::memcmp(got_v01a.data() + 0x000, exp_l0.data(), exp_l0.size()) == 0, "TC-DV-V01a layout=0 pad=0x8B");
    CHECK_TRUE(std::memcmp(got_v01a.data() + 0x040, exp_l0z.data(), exp_l0z.size()) == 0, "TC-DV-V01a layout=0 pad_en=0");
    CHECK_TRUE(std::memcmp(got_v01a.data() + 0x080, exp_l1.data(), exp_l1.size()) == 0, "TC-DV-V01a layout=1 pad=0x8B");
    CHECK_TRUE(std::memcmp(got_v01a.data() + 0x180, exp_l1q.data(), exp_l1q.size()) == 0, "TC-DV-V01a layout=1 pad=0x80");
    for (int i = 0; i < 64; ++i) CHECK_EQ(got_v01a[0x280 + i], 0xA5u, "TC-DV-V01a 64B sentinel intact");

    // -------------------------------------------------------------------------
    // TC-DV-V01b: Single & Double 4KB boundary crossing + 16-Outstanding saturation
    //   1) 0x0FD5 crossing single 4KB page, ic_tile_bytes=13 (non-aligned!), ow_start=5 rolling 5 rows
    //   2) 0x2FF0 crossing double 4KB page (0x3000 & 0x4000), 64 pixels x 3x3 x 48B (16-Outst!)
    // -------------------------------------------------------------------------
    const uint32_t off_4k1 = 0x0FD5u;
    std::vector<uint8_t> fmap_b1(6 * 6 * 16);
    for (size_t i = 0; i < fmap_b1.size(); ++i) fmap_b1[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFF);
    ddr.write(bases[4] + off_4k1, fmap_b1.data(), fmap_b1.size());

    const uint32_t off_4k2 = 0x2FF0u;
    std::vector<uint8_t> fmap_b2(10 * 10 * 48);
    for (size_t i = 0; i < fmap_b2.size(); ++i) fmap_b2[i] = static_cast<uint8_t>((i * 17 + 13) & 0xFF);
    ddr.write(bases[1] + off_4k2, fmap_b2.data(), fmap_b2.size());

    // Protect OOB around fmap_b1 (bases[4]) and fmap_b2 (bases[1]) on separate ranges
    // Note: keep cmd_addr on bases[0] so SLVERR ranges on bases[4]/bases[1] only guard fmap!
    // Guard regions strictly outside the 32B-aligned AXI beat envelope of valid fmap bytes!
    ddr.slverr_range_lo  = bases[4];
    ddr.slverr_range_hi  = (bases[4] + off_4k1) & ~0x1FULL;
    ddr.slverr_range2_lo = (bases[1] + off_4k2 + fmap_b2.size() + 31ULL) & ~0x1FULL;
    ddr.slverr_range2_hi = ddr.slverr_range2_lo + 4096u;

    const uint64_t f_b1 = (static_cast<uint64_t>(NPU_DTYPE_UINT8) << 42) | (6ULL << 28) | (6ULL << 14) | 16ULL;
    const uint64_t k_3x3 = (2ULL << 28) | (2ULL << 24) | (1ULL << 12) | (1ULL << 4);  // 3x3 s=1 d=1 pT=1 pL=1
    const uint64_t t_b1 = (6ULL << 37) | (0ULL << 26) | (5ULL << 15) | (23ULL << 8) | 12ULL;  // out_w=6 ow=5 pix=24 ic=13

    const uint64_t f_b2 = (static_cast<uint64_t>(NPU_DTYPE_INT8) << 42) | (10ULL << 28) | (10ULL << 14) | 48ULL;
    const uint64_t t_b2 = (10ULL << 37) | (0ULL << 26) | (0ULL << 15) | (63ULL << 8) | 47ULL;  // pix=64 ic=48 (s_min=14 lines/row -> 896 lines)

    auto exp_b1_l0 = im2col_ref(fmap_b1, 6, 6, 16, 3, 3, 1, 1, 1, 1, 1, 1, 6, 0, 5, 0, 24, 2, 13, 0, true, 0x00u, 0);
    auto exp_b1_l1 = im2col_ref(fmap_b1, 6, 6, 16, 3, 3, 1, 1, 1, 1, 1, 1, 6, 0, 5, 0, 24, 2, 13, 1, true, 0x8Bu, 0);
    auto exp_b2_l0 = im2col_ref(fmap_b2, 10, 10, 48, 3, 3, 1, 1, 1, 1, 1, 1, 10, 0, 0, 1, 64, 0, 48, 0, true, 0x8Bu, 0);

    std::vector<uint8_t> sent_b1(exp_b1_l0.size() + 64, 0xA5u);
    std::vector<uint8_t> sent_b1f(exp_b1_l1.size() + 64, 0xA5u);
    std::vector<uint8_t> sent_b2(exp_b2_l0.size() + 64, 0xA5u);
    ddr.write(bases[5] + 0x1000ULL, sent_b1.data(), sent_b1.size());
    ddr.write(bases[5] + 0x4000ULL, sent_b1f.data(), sent_b1f.size());
    ddr.write(bases[5] + 0x8000ULL, sent_b2.data(), sent_b2.size());

    std::vector<uint64_t> prog_v01b = {
        // 1) Single 4KB @ 0x0FD5, non-aligned ic=13 (ic_off=2), out_layout=0 & 1
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(off_4k1) << 16) | 0ULL),
        enc_cfg(CSR_TMA_LD_SHAPE, 0x00ULL),
        enc_cfg(CSR_IM2COL_FMAP, f_b1),
        enc_cfg(CSR_IM2COL_KERNEL, k_3x3),
        enc_cfg(CSR_IM2COL_TILE, t_b1),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, (0u << 4) | (1u << 3) | 4u, 0x0000, 0, 2),
        enc_cfg(CSR_TMA_LD_SHAPE, 0x8BULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, (1u << 4) | (1u << 3) | 4u, 0x0200, 0, 2),
        // 2) Double 4KB @ 0x2FF0, 64 pixels x 3x3 x 48B (oh_off=1, 16-Outst!)
        enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(off_4k2) << 16) | 0ULL),
        enc_cfg(CSR_TMA_LD_SHAPE, 0x8BULL),
        enc_cfg(CSR_IM2COL_FMAP, f_b2),
        enc_cfg(CSR_IM2COL_KERNEL, k_3x3),
        enc_cfg(CSR_IM2COL_TILE, t_b2),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, (0u << 4) | (1u << 3) | 1u, 0x0800, 1, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 0, 0, 0),
        // Store all 3 buffers back to DDR
        enc_cfg(CSR_TMA_ST_SHAPE, (static_cast<uint64_t>(exp_b1_l0.size() / 32) << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1000, 0x0000),
        enc_cfg(CSR_TMA_ST_SHAPE, (static_cast<uint64_t>(exp_b1_l1.size() / 32) << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x4000, 0x0200),
        enc_cfg(CSR_TMA_ST_SHAPE, (static_cast<uint64_t>(exp_b2_l0.size() / 32) << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x8000, 0x0800),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9002, 0, 0),
    };
    ok = run_prog(sim, ddr, 0x000180090200ULL, prog_v01b, bases, &irq, &comp, &cyc, 500000);
    ddr.slverr_range_lo = ddr.slverr_range_hi = 0;
    ddr.slverr_range2_lo = ddr.slverr_range2_hi = 0;
    CHECK_TRUE(ok, "TC-DV-V01b 4KB-split 16-Outst Im2Col completed");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TC-DV-V01b ALL_DONE");
    CHECK_EQ(comp, 0x9002u, "TC-DV-V01b COMP_CODE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V01b 0 AXI viol");

    std::vector<uint8_t> got_b1(sent_b1.size(), 0), got_b1f(sent_b1f.size(), 0), got_b2(sent_b2.size(), 0);
    ddr.read(bases[5] + 0x1000ULL, got_b1.data(), got_b1.size());
    ddr.read(bases[5] + 0x4000ULL, got_b1f.data(), got_b1f.size());
    ddr.read(bases[5] + 0x8000ULL, got_b2.data(), got_b2.size());
    CHECK_TRUE(std::memcmp(got_b1.data(), exp_b1_l0.data(), exp_b1_l0.size()) == 0, "TC-DV-V01b 0x0FD5 ic=13 l0");
    CHECK_TRUE(std::memcmp(got_b1f.data(), exp_b1_l1.data(), exp_b1_l1.size()) == 0, "TC-DV-V01b 0x0FD5 ic=13 l1");
    CHECK_TRUE(std::memcmp(got_b2.data(), exp_b2_l0.data(), exp_b2_l0.size()) == 0, "TC-DV-V01b 0x2FF0 64px 16-Outst");
    for (int i = 0; i < 64; ++i) {
        CHECK_EQ(got_b1[exp_b1_l0.size() + i], 0xA5u, "TC-DV-V01b b1 sentinel");
        CHECK_EQ(got_b1f[exp_b1_l1.size() + i], 0xA5u, "TC-DV-V01b b1f sentinel");
        CHECK_EQ(got_b2[exp_b2_l0.size() + i], 0xA5u, "TC-DV-V01b b2 sentinel");
    }

    // -------------------------------------------------------------------------
    // TC-DV-V02: TMA_LOAD_IM2COL entry illegal params & 17-bit OOB zero-dirty-write traps
    // -------------------------------------------------------------------------
    std::vector<uint8_t> cc_sent(32, 0xCCu);
    ddr.write(bases[4] + 0x7000ULL, cc_sent.data(), 32);
    ok = run_prog(sim, ddr, 0x000180090400ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0500, 0, 0x7000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9003, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V02 prefill 0x0500=0xCC");

    struct Im2ColNeg {
        const char *tag;
        uint8_t flags;
        uint64_t cf, ck, ct;
        uint16_t stride_l, dst_l, ic_off;
        uint32_t exp_irq;
    };
    const uint64_t f_stride_test = (static_cast<uint64_t>(NPU_DTYPE_INT8) << 42) | (4ULL << 28) | (4ULL << 14) | 32ULL;
    const uint64_t t_stride_test = (4ULL << 37) | (0ULL << 26) | (0ULL << 15) | (1ULL << 8) | 31ULL;  // 2x2*32=128B -> S_min=4
    const std::vector<Im2ColNeg> v02_cases = {
        {"V02a FLAGS[5]!=0", (1u << 5) | (1u << 3) | 1u, csr_fmap_a, csr_kern_a, csr_tile_a, 0, 0x0500, 0, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V02b FMAP rsvd[47]=1", (1u << 3) | 1u, csr_fmap_a | (1ULL << 47), csr_kern_a, csr_tile_a, 0, 0x0500, 0, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V02c FMAP layout=1", (1u << 3) | 1u, csr_fmap_a | (1ULL << 46), csr_kern_a, csr_tile_a, 0, 0x0500, 0, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V02d deconv_zero_ins=1", (1u << 3) | 1u, csr_fmap_a, csr_kern_a | (1ULL << 40), csr_tile_a, 0, 0x0500, 0, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V02e in_h==0", (1u << 3) | 1u, (3ULL << 14) | 4ULL, csr_kern_a, csr_tile_a, 0, 0x0500, 0, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V02f out_w==0", (1u << 3) | 1u, csr_fmap_a, csr_kern_a, (1ULL << 8) | 3ULL, 0, 0x0500, 0, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V02g ow_start>=out_w", (1u << 3) | 1u, csr_fmap_a, csr_kern_a, (3ULL << 37) | (3ULL << 15) | 3ULL, 0, 0x0500, 0, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V02h ic_off+ic_bytes>in_c", (1u << 3) | 1u, csr_fmap_a, csr_kern_a, csr_tile_a, 0, 0x0500, 1, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V02i l1_stride<S_min", (1u << 3) | 1u, f_stride_test, csr_kern_a, t_stride_test, 3, 0x0500, 0, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V02j 17b OOB 0x1FFF", (1u << 3) | 1u, csr_fmap_a, csr_kern_a, csr_tile_a, 0, 0x1FFF, 0, NPU_IRQ_BIT_L1_OOB},
        {"V02k 17b OOB 0xFFFF", (1u << 3) | 1u, csr_fmap_a, csr_kern_a, csr_tile_a, 0, 0xFFFF, 0, NPU_IRQ_BIT_L1_OOB},
    };
    for (size_t i = 0; i < v02_cases.size(); ++i) {
        const auto &c = v02_cases[i];
        ok = run_prog(sim, ddr, 0x000180091000ULL + i * 0x100ULL,
                      {
                          enc_cfg(CSR_TMA_LD_STRIDE, (static_cast<uint64_t>(fmap_off_a) << 16) | c.stride_l),
                          enc_cfg(CSR_IM2COL_FMAP, c.cf),
                          enc_cfg(CSR_IM2COL_KERNEL, c.ck),
                          enc_cfg(CSR_IM2COL_TILE, c.ct),
                          enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, c.flags, c.dst_l, 0, c.ic_off),
                          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                      },
                      bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok, c.tag);
        CHECK_EQ(irq, c.exp_irq, c.tag);
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, c.tag);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), c.tag);
    }
    // Verify 0x0500 sentinel untouched (zero dirty write) + clean recovery
    ok = run_prog(sim, ddr, 0x000180092000ULL,
                  {
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x7000, 0x0500),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9004, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V02 sentinel readback");
    std::vector<uint8_t> got_cc(32, 0);
    ddr.read(bases[5] + 0x7000ULL, got_cc.data(), 32);
    for (int i = 0; i < 32; ++i) CHECK_EQ(got_cc[i], 0xCCu, "TC-DV-V02 zero dirty write");
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    std::printf("  [PASS] TC-DV-V01/V02 (TMA_LOAD_IM2COL): 4KB single/double split, 16-Outst, layout=0/1, OOB zero-AXI SLVERR trap & 11 neg traps\n");
    return 0;
}

int test_dv_v03_v04_tma_resize_m1_rr(void *sim, SparseDdr &ddr, uint32_t seed, uint32_t max_stall) {
    uint64_t bases[8] = {
        0x000100000000ULL, 0x000200000000ULL, 0, 0,
        0x000300000000ULL, 0x000400000000ULL, 0, 0
    };
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // -------------------------------------------------------------------------
    // TC-DV-V03: Restoring divider (fast m==0 vs slow 16-32 cyc m!=0, e=0 m=257, aniso)
    //            + Nearest & Bilinear (INT8/UINT8, asymmetric / half_pixel / align_corners)
    // -------------------------------------------------------------------------
    std::vector<uint8_t> r_src(4 * 4 * 32);
    for (size_t i = 0; i < r_src.size(); ++i) r_src[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    // Match exact LLD §4.3.2 2x2 values in first 4 lines at 0x0000..0x0003
    std::vector<uint8_t> r_src2x2(4 * 32, 0);
    const int8_t i8_4[4] = {-10, 2, 6, 14};
    const uint8_t u8_4[4] = {10, 200, 50, 250};
    for (int p = 0; p < 4; ++p) {
        r_src2x2[p * 32 + 0] = static_cast<uint8_t>(i8_4[p]);
        r_src2x2[p * 32 + 1] = u8_4[p];
        for (int c = 2; c < 32; ++c) r_src2x2[p * 32 + c] = static_cast<uint8_t>((p * 53 + c * 7) & 0xFF);
    }
    ddr.write(bases[4] + 0x0000ULL, r_src2x2.data(), r_src2x2.size());
    ddr.write(bases[4] + 0x1000ULL, r_src.data(), r_src.size());

    struct ResizeCase {
        const char *tag;
        int in_h, in_w, out_h, out_w, y_off, x_off, c_lines;
        uint16_t scale_h, scale_w;
        int mode, coord_mode, align_corners, dtype;
        uint16_t src_l1;
    };
    const std::vector<ResizeCase> r_cases = {
        {"V03_near_2x_asym", 2, 2, 4, 4, 0, 0, 1, 0x4000, 0x4000, 0, 0, 0, NPU_DTYPE_INT8, 0x0000},
        {"V03_bilin_2x_half_i8", 2, 2, 4, 4, 0, 0, 1, 0x4000, 0x4000, 1, 1, 0, NPU_DTYPE_INT8, 0x0000},
        {"V03_bilin_2x_half_u8", 2, 2, 4, 4, 0, 0, 1, 0x4000, 0x4000, 1, 1, 0, NPU_DTYPE_UINT8, 0x0000},
        {"V03_bilin_align_2to3", 2, 2, 3, 3, 0, 0, 1, 0x4000, 0x4000, 1, 0, 1, NPU_DTYPE_INT8, 0x0000},
        {"V03_fast_4x_05x", 4, 4, 4, 2, 1, 0, 1, 0x4400, 0x3800, 1, 0, 0, NPU_DTYPE_UINT8, 0x0040},
        {"V03_slow_3x_15x_aniso", 4, 4, 5, 5, 1, 1, 1, 0x4200, 0x3E00, 1, 1, 0, NPU_DTYPE_INT8, 0x0040},
        {"V03_slow_subnorm_m257", 4, 4, 2, 2, 0, 0, 1, 0x0101, 0x4200, 0, 0, 0, NPU_DTYPE_UINT8, 0x0040},
    };

    // Load both source tensors into L1 0x0000 & 0x0040 and verify every ResizeCase 0-ULP
    for (size_t idx = 0; idx < r_cases.size(); ++idx) {
        const auto &c = r_cases[idx];
        uint64_t sh = (static_cast<uint64_t>(c.in_h) << 36) | (static_cast<uint64_t>(c.in_w) << 24) |
                      (static_cast<uint64_t>(c.out_h) << 12) | static_cast<uint64_t>(c.out_w);
        uint64_t ct = (static_cast<uint64_t>(c.y_off) << 36) | (static_cast<uint64_t>(c.x_off) << 24) |
                      (static_cast<uint64_t>(c.c_lines) << 12) | (static_cast<uint64_t>(c.coord_mode) << 1);
        uint8_t flg = static_cast<uint8_t>((c.align_corners << 5) | (c.mode << 4) | c.dtype);
        uint32_t out_lines = static_cast<uint32_t>(c.out_h * c.out_w * c.c_lines);

        std::vector<uint64_t> prog_r = {
            enc_cfg(CSR_TMA_LD_SHAPE, (4ULL << 32) | (32ULL << 16)),
            enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
            enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),
            enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (32ULL << 16)),
            enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0040, 0, 0x1000),
            enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, c.scale_h, c.scale_w),
            enc_cfg(CSR_RESIZE_SHAPE, sh),
            enc_cfg(CSR_RESIZE_CTRL, ct),
            enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_RESIZE, flg, 0x0200, c.src_l1, 0xF004),
            enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
            enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 0, 0, 0),
            enc_cfg(CSR_TMA_ST_SHAPE, (static_cast<uint64_t>(out_lines) << 32) | (32ULL << 16)),
            enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
            enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x0200),
            enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, static_cast<uint16_t>(0x9100 + idx), 0, 0),
        };
        bool ok = run_prog(sim, ddr, 0x000180093000ULL + idx * 0x100ULL, prog_r, bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, c.tag);
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, c.tag);
        const auto &src_ref_v = (c.src_l1 == 0x0000) ? r_src2x2 : r_src;
        auto exp_r = resize_ref(src_ref_v, c.in_h, c.in_w, c.out_h, c.out_w,
                                c.y_off, c.x_off, c.c_lines, c.scale_h, c.scale_w,
                                c.mode, c.coord_mode, c.align_corners, c.dtype);
        std::vector<uint8_t> got_r(exp_r.size(), 0);
        ddr.read(bases[5] + 0x0000ULL, got_r.data(), got_r.size());
        CHECK_TRUE(got_r == exp_r, c.tag);
    }

    // Verify fast-path (m==0) vs slow-path (e=0, m=257) PIPE_BUSY_LD latency bifurcation
    // (Note: CSU_PERF_PIPE_BUSY* resets to 0 on each doorbell!)
    npu_sim_set_axi_profile(sim, seed, 0, 0);
    auto measure_resize_ld_busy = [&](uint16_t sc_h, uint16_t sc_w) -> uint32_t {
        uint32_t pb1 = 0;
        std::vector<uint64_t> p = {
            enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, sc_h, sc_w),
            enc_cfg(CSR_RESIZE_SHAPE, (1ULL << 36) | (1ULL << 24) | (1ULL << 12) | 1ULL),
            enc_cfg(CSR_RESIZE_CTRL, (1ULL << 12)),
            enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_RESIZE, NPU_DTYPE_INT8, 0x0200, 0x0000, 0xF004),
            enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9110, 0, 0),
        };
        run_prog(sim, ddr, 0x000180093800ULL, p, bases, &irq, &comp, &cyc);
        npu_sim_mmio_read32(sim, CSU_PERF_PIPE_BUSY0, &pb1);
        return pb1;
    };
    uint32_t pb_fast = measure_resize_ld_busy(0x4000u, 0x4000u);  // m==0 -> 1 cyc fast path
    uint32_t pb_slow = measure_resize_ld_busy(0x0101u, 0x4200u);  // e=0, m=257 + 3.0 -> slow restoring divider!
    CHECK_TRUE(pb_slow >= pb_fast + 20u, "TC-DV-V03 slow restoring divider >= fast + 20 cyc");

    // -------------------------------------------------------------------------
    // TC-DV-V04a: Port M1 2:1 RR concurrent contention (TMA_RESIZE Bilinear || TMA_ST + COPY_L1)
    //             + BG0 VEC contention creating real l1_xbar backpressure!
    // -------------------------------------------------------------------------
    npu_sim_set_axi_profile(sim, seed + 202u, std::max<uint32_t>(max_stall, 6u), 0);
    std::vector<uint8_t> m1_rsz_src(4 * 4 * 2 * 32);  // 4x4, c_lines=2 (32 lines in BG0 @ 0x0000)
    std::vector<uint8_t> m1_st_src(64 * 32);          // 64 lines in BG0 @ 0x0080
    std::vector<uint8_t> m1_cp_src(64 * 32);          // 64 lines in BG0 @ 0x0100
    std::vector<uint8_t> m1_v0(32 * 32), m1_v1(32 * 32);
    for (size_t i = 0; i < m1_rsz_src.size(); ++i) m1_rsz_src[i] = static_cast<uint8_t>((i * 19 + 5) & 0xFF);
    for (size_t i = 0; i < m1_st_src.size(); ++i) m1_st_src[i] = static_cast<uint8_t>((i * 23 + 9) & 0xFF);
    for (size_t i = 0; i < m1_cp_src.size(); ++i) m1_cp_src[i] = static_cast<uint8_t>((i * 31 + 3) & 0xFF);
    for (size_t i = 0; i < m1_v0.size(); ++i) {
        m1_v0[i] = static_cast<uint8_t>(static_cast<int8_t>((i % 41) - 20));
        m1_v1[i] = static_cast<uint8_t>(static_cast<int8_t>(((i * 3) % 41) - 20));
    }
    ddr.write(bases[4] + 0x2000ULL, m1_rsz_src.data(), m1_rsz_src.size());
    ddr.write(bases[4] + 0x3000ULL, m1_st_src.data(), m1_st_src.size());
    ddr.write(bases[4] + 0x4000ULL, m1_cp_src.data(), m1_cp_src.size());
    ddr.write(bases[4] + 0x5000ULL, m1_v0.data(), m1_v0.size());
    ddr.write(bases[4] + 0x5800ULL, m1_v1.data(), m1_v1.size());

    std::vector<uint64_t> prog_m1 = {
        enc_cfg(CSR_TMA_LD_SHAPE, (32ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x2000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0180, 0, 0x5000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x01C0, 0, 0x5800),
        enc_cfg(CSR_TMA_LD_SHAPE, (64ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0080, 0, 0x3000),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0100, 0, 0x4000),
        // Same-event release to Pipe 0 (TMA_RESIZE), Pipe 1 (TMA_ST + COPY_L1), Pipe 4 (VEC on BG0)!
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, (1u << 0) | (1u << 1) | (1u << 2), 0, 0),
        enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, 0x4000, 0x4000),
        enc_cfg(CSR_RESIZE_SHAPE, (4ULL << 36) | (4ULL << 24) | (8ULL << 12) | 8ULL),
        enc_cfg(CSR_RESIZE_CTRL, (2ULL << 12) | (1ULL << 1)),  // c_lines=2, half_pixel
        enc_cfg(CSR_TMA_ST_SHAPE, (64ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc_cfg(CSR_VEC_SHAPE, (32ULL << 32) | (32ULL << 16) | 1ULL),
        // 1) Pipe 0: TMA_RESIZE Bilinear (64 pixels * 2 c_lines = 128 lines, 4 neighbors/pixel -> heavy Port M1!)
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_RESIZE, (1u << 4) | NPU_DTYPE_INT8, 0x1000, 0x0000, 0xF004),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 3, 0, 0),
        // 2) Pipe 1: TMA_STORE_2D + TMA_COPY_L1 concurrently competing for Port M1!
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 1, 0, 0),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x2000, 0x0080),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_COPY_L1, 0, 0x1200, 0x0100, 64),
        // 3) Pipe 4: VEC_ADD hammering BG0 to inject l1_xbar ready=0 backpressure on Port M1!
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1u << 2, 0, 0),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 5) | NPU_DTYPE_INT8, 0x0200, 0x0180, 0x01C0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 4, 0, 0),
        // Drain all outputs to DDR
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, (1u << 3) | (1u << 4), 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (128ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x3000, 0x1000),
        enc_cfg(CSR_TMA_ST_SHAPE, (64ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x5000, 0x1200),
        enc_cfg(CSR_TMA_ST_SHAPE, (32ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x6000, 0x0200),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9120, 0, 0),
    };
    bool ok = run_prog(sim, ddr, 0x000180094000ULL, prog_m1, bases, &irq, &comp, &cyc, 500000);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V04a Port M1 RR contention completed");
    CHECK_EQ(comp, 0x9120u, "TC-DV-V04a COMP_CODE");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V04a 0 AXI viol");

    auto exp_m1_rsz = resize_ref(m1_rsz_src, 4, 4, 8, 8, 0, 0, 2, 0x4000, 0x4000, 1, 1, 0, NPU_DTYPE_INT8);
    std::vector<uint8_t> got_st(m1_st_src.size(), 0), got_rsz(exp_m1_rsz.size(), 0),
                         got_cp(m1_cp_src.size(), 0), got_vec(m1_v0.size(), 0);
    ddr.read(bases[5] + 0x2000ULL, got_st.data(), got_st.size());
    ddr.read(bases[5] + 0x3000ULL, got_rsz.data(), got_rsz.size());
    ddr.read(bases[5] + 0x5000ULL, got_cp.data(), got_cp.size());
    ddr.read(bases[5] + 0x6000ULL, got_vec.data(), got_vec.size());
    CHECK_TRUE(got_st == m1_st_src, "TC-DV-V04a TMA_ST 0-ULP (no Port M1 crosstalk)");
    CHECK_TRUE(got_rsz == exp_m1_rsz, "TC-DV-V04a TMA_RESIZE 0-ULP (no Port M1 crosstalk)");
    CHECK_TRUE(got_cp == m1_cp_src, "TC-DV-V04a COPY_L1 0-ULP (no Port M1 crosstalk)");
    for (size_t i = 0; i < m1_v0.size(); ++i) {
        int s = static_cast<int8_t>(m1_v0[i]) + static_cast<int8_t>(m1_v1[i]);
        CHECK_EQ(static_cast<int8_t>(got_vec[i]), static_cast<int8_t>(std::max(-128, std::min(127, s))),
                 "TC-DV-V04a BG0 VEC 0-ULP");
    }

    // -------------------------------------------------------------------------
    // TC-DV-V04b: TMA_RESIZE L1 src/dst overlap (IRQ_ILLEGAL_INSN) + illegal scales + 17b OOB
    // -------------------------------------------------------------------------
    std::vector<uint8_t> bb_sent(32, 0xBBu);
    ddr.write(bases[4] + 0x7200ULL, bb_sent.data(), 32);
    ok = run_prog(sim, ddr, 0x000180094800ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0002, 0, 0x7200),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9121, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V04b prefill 0x0002=0xBB");

    struct ResizeNeg {
        const char *tag;
        uint16_t dst, src0, src1_sreg;
        uint16_t sc_h, sc_w;
        uint64_t ctrl;
        uint8_t flg;
        uint32_t exp_irq;
    };
    const uint64_t sh_2to4 = (2ULL << 36) | (2ULL << 24) | (4ULL << 12) | 4ULL;
    const uint64_t ct_asym = (1ULL << 12);
    const uint64_t ct_half = (1ULL << 12) | (1ULL << 1);
    const std::vector<ResizeNeg> r_negs = {
        {"V04_overlap_partial", 0x0002, 0x0000, 0xF004, 0x4000, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_overlap_exact", 0x0000, 0x0000, 0xF004, 0x4000, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_scale_zero", 0x0500, 0x0000, 0xF004, 0x0000, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_scale_neg", 0x0500, 0x0000, 0xF004, 0xC000, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_scale_inf", 0x0500, 0x0000, 0xF004, 0x7C00, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_scale_nan", 0x0500, 0x0000, 0xF004, 0x7E01, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_scale_ovf_m256", 0x0500, 0x0000, 0xF004, 0x0100, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_align_and_half", 0x0500, 0x0000, 0xF004, 0x4000, 0x4000, ct_half, (1u << 5) | NPU_DTYPE_INT8, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_bilin_fp16", 0x0500, 0x0000, 0xF004, 0x4000, 0x4000, ct_asym, (1u << 4) | NPU_DTYPE_FP16, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_src1_non_sreg", 0x0500, 0x0000, 0x0010, 0x4000, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V04_dst_oob_1FF8", 0x1FF8, 0x0000, 0xF004, 0x4000, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_L1_OOB},
        {"V04_dst_oob_FFFF", 0xFFFF, 0x0000, 0xF004, 0x4000, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_L1_OOB},
        {"V04_src_oob_1FFD", 0x0500, 0x1FFD, 0xF004, 0x4000, 0x4000, ct_asym, NPU_DTYPE_INT8, NPU_IRQ_BIT_L1_OOB},
    };
    for (size_t i = 0; i < r_negs.size(); ++i) {
        const auto &c = r_negs[i];
        ok = run_prog(sim, ddr, 0x000180095000ULL + i * 0x100ULL,
                      {
                          enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, c.sc_h, c.sc_w),
                          enc_cfg(CSR_RESIZE_SHAPE, sh_2to4),
                          enc_cfg(CSR_RESIZE_CTRL, c.ctrl),
                          enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_RESIZE, c.flg, c.dst, c.src0, c.src1_sreg),
                          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                      },
                      bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok, c.tag);
        CHECK_EQ(irq, c.exp_irq, c.tag);
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, c.tag);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), c.tag);
    }
    // Verify 0x0002 sentinel 0xBB 100% intact (zero dirty write on overlap/OOB)
    ok = run_prog(sim, ddr, 0x000180096000ULL,
                  {
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x7200, 0x0002),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9122, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V04b sentinel readback");
    std::vector<uint8_t> got_bb(32, 0);
    ddr.read(bases[5] + 0x7200ULL, got_bb.data(), 32);
    for (int i = 0; i < 32; ++i) CHECK_EQ(got_bb[i], 0xBBu, "TC-DV-V04b zero dirty write");
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    std::printf("  [PASS] TC-DV-V03/V04 (TMA_RESIZE & Port M1 RR): fast/slow divider (%u vs %u cyc), Nearest/Bilinear, M1 RR contention & 13 neg traps\n",
                pb_fast, pb_slow);
    return 0;
}

int test_dv_v05_lut_sram_snoop_sfu(void *sim, SparseDdr &ddr, uint32_t seed, uint32_t max_stall) {
    uint64_t bases[8] = {
        0x000100000000ULL, 0, 0, 0,
        0x000300000000ULL, 0x000400000000ULL, 0x000500000000ULL, 0
    };
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // Prepare 8 distinct 256B tables (Banks 0..7) + Table A' (Bank 0 reload) + all 256 byte values 0x00..0xFF
    std::vector<uint8_t> luts[8];
    for (int b = 0; b < 8; ++b) {
        luts[b].resize(256);
        for (int i = 0; i < 256; ++i) {
            luts[b][i] = static_cast<uint8_t>((i * (2 * b + 1) + 0x13u * (b + 1)) ^ (0x5Au + b));
        }
        if (b == 0) luts[0][0xE6] = 0x80u;  // exact LLD §4.3.2 scalar sign/zero-ext anchor
        ddr.write(bases[6] + static_cast<uint64_t>(b) * 256ULL, luts[b].data(), 256);
    }
    std::vector<uint8_t> lut_a_new(256);
    for (int i = 0; i < 256; ++i) lut_a_new[i] = static_cast<uint8_t>((i * 5 + 0x77u) & 0xFF);
    ddr.write(bases[6] + 0x1000ULL, lut_a_new.data(), 256);

    std::vector<uint8_t> all256(256);
    for (int i = 0; i < 256; ++i) all256[i] = static_cast<uint8_t>(i);
    ddr.write(bases[4] + 0x0000ULL, all256.data(), 256);

    // -------------------------------------------------------------------------
    // 1) Write-snoop bifurcation with max_stall=0 for exact cycle measurement:
    //    Compare identical programs differing ONLY in 2nd TMA_LOAD_2D target bank:
    //      - xbank: loads Bank 1 (0xE010) -> must NOT invalidate active Bank 0 (0-cyc hit, outputs Table A)
    //      - sbank: overwrites Bank 0 (0xE000) -> MUST clear active_lut_valid_q (+8 cyc cold load, outputs Table A')
    // -------------------------------------------------------------------------
    npu_sim_set_axi_profile(sim, seed, 0, 0);
    auto run_snoop_prog = [&](uint16_t second_lut_dst, uint16_t ext_off2, uint64_t cmd_a,
                              std::vector<uint8_t> &out256, uint32_t &pb_vec_delta) -> bool {
        // Ensure cold start by soft-resetting before each measurement
        if (!soft_reset(sim, 0x80000000u)) return false;
        uint32_t pb_after = 0;
        std::vector<uint64_t> p = {
            enc_cfg(CSR_TMA_LD_SHAPE, (8ULL << 32) | (32ULL << 16)),
            enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
            enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),  // input 0..255 -> L1 0x0000..0x0007
            enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 6, 0xE000, 0, 0x0000),  // Table A -> Bank 0
            enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
            enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1u << 0, 0, 0),
            enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (256ULL << 16) | 0ULL),
            enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, NPU_DTYPE_INT8, 0x0100, 0x0000, 8),  // Cold-load Bank 0
            enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 1, 0, 0),
            enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_LD, 1u << 1, 0, 0),
            enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 6, second_lut_dst, 0, ext_off2),
            enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 2, 0, 0),
            enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1u << 2, 0, 0),
            enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, NPU_DTYPE_INT8, 0x0110, 0x0000, 8),  // Warm (xbank) vs Cold (sbank)!
            enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 3, 0, 0),
            enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 3, 0, 0),
            enc_cfg(CSR_TMA_ST_SHAPE, (8ULL << 32) | (32ULL << 16)),
            enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
            enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x0110),
            enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9201, 0, 0),
        };
        bool ok = run_prog(sim, ddr, cmd_a, p, bases, &irq, &comp, &cyc);
        npu_sim_mmio_read32(sim, CSU_PERF_PIPE_BUSY0 + 4u * CSU_PERF_PIPE_BUSY_STRIDE, &pb_after);
        pb_vec_delta = pb_after;
        out256.assign(256, 0);
        ddr.read(bases[5] + 0x0000ULL, out256.data(), 256);
        return ok && irq == NPU_IRQ_BIT_ALL_DONE;
    };

    std::vector<uint8_t> out_xbank, out_sbank;
    uint32_t pb_xbank = 0, pb_sbank = 0;
    CHECK_TRUE(run_snoop_prog(0xE010u, 0x0100u, 0x000180097000ULL, out_xbank, pb_xbank), "TC-DV-V05 xbank snoop run");
    CHECK_TRUE(run_snoop_prog(0xE000u, 0x1000u, 0x000180097200ULL, out_sbank, pb_sbank), "TC-DV-V05 sbank snoop run");
    CHECK_TRUE(out_xbank == luts[0], "TC-DV-V05 xbank write kept Bank 0 Table A (0-ULP)");
    CHECK_TRUE(out_sbank == lut_a_new, "TC-DV-V05 sbank write switched Bank 0 to Table A' (0-ULP)");
    CHECK_TRUE(pb_sbank >= pb_xbank + 8u, "TC-DV-V05 sbank incurred >=8-cycle cold reload vs xbank 0-cycle hit");

    // -------------------------------------------------------------------------
    // 2) All 8 banks (id=8..15) rotation, back-to-back VEC_SFU, INT8/UINT8 256 codes & 1-lane scalar
    // -------------------------------------------------------------------------
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    std::vector<uint64_t> prog_all8 = {
        enc_cfg(CSR_TMA_LD_SHAPE, (8ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),
    };
    for (uint16_t b = 0; b < 8; ++b) {
        prog_all8.push_back(enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 6,
                                static_cast<uint16_t>(0xE000 + b * 0x10), 0, static_cast<uint16_t>(b * 256)));
    }
    prog_all8.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0));
    prog_all8.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1u << 0, 0, 0));
    prog_all8.push_back(enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (256ULL << 16) | 0ULL));
    for (uint16_t b = 0; b < 8; ++b) {
        uint8_t dt = (b % 2 == 0) ? NPU_DTYPE_INT8 : NPU_DTYPE_UINT8;
        // Back-to-back same bank hit on bank 0!
        if (b == 0) {
            prog_all8.push_back(enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, dt, 0x0080, 0x0000, 8));
        }
        prog_all8.push_back(enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, dt,
                                static_cast<uint16_t>(0x0100 + b * 0x10), 0x0000, static_cast<uint16_t>(8 + b)));
    }
    // 1-lane scalar VEC_SFU on 0xE6 -> LUT[0][0xE6] = 0x80: INT8 -> 0xFFFFFF80, UINT8 -> 0x00000080
    prog_all8.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, 0x0000, 0x00E6));
    prog_all8.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF005, 0xDEAD, 0xBEEF));
    prog_all8.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF006, 0xDEAD, 0xBEEF));
    prog_all8.push_back(enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, NPU_DTYPE_INT8, 0xF005, 0xF004, 8));
    prog_all8.push_back(enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, NPU_DTYPE_UINT8, 0xF006, 0xF004, 8));
    prog_all8.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 1, 0, 0));
    prog_all8.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_ISSUE, 1u << 1, 0, 0));
    prog_all8.push_back(enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (1ULL << 16) | 1ULL));
    prog_all8.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 4) | NPU_DTYPE_INT32, 0x0200, 0xF005, 0xF000));
    prog_all8.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 4) | NPU_DTYPE_INT32, 0x0201, 0xF006, 0xF000));
    prog_all8.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 2, 0, 0));
    prog_all8.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 2, 0, 0));
    prog_all8.push_back(enc_cfg(CSR_TMA_ST_SHAPE, (8ULL << 32) | (32ULL << 16)));
    prog_all8.push_back(enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL));
    for (uint16_t b = 0; b < 8; ++b) {
        prog_all8.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0,
                                static_cast<uint16_t>(0x1000 + b * 256), static_cast<uint16_t>(0x0100 + b * 0x10)));
    }
    prog_all8.push_back(enc_cfg(CSR_TMA_ST_SHAPE, (2ULL << 32) | (4ULL << 16)));
    prog_all8.push_back(enc_cfg(CSR_TMA_ST_STRIDE, (4ULL << 16) | 1ULL));
    prog_all8.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x2000, 0x0200));
    prog_all8.push_back(enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9202, 0, 0));

    bool ok = run_prog(sim, ddr, 0x000180097400ULL, prog_all8, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V05 8-bank rotation + scalar completed");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V05 0 AXI viol");
    for (int b = 0; b < 8; ++b) {
        std::vector<uint8_t> got_b(256, 0);
        ddr.read(bases[5] + 0x1000ULL + static_cast<uint64_t>(b) * 256ULL, got_b.data(), 256);
        CHECK_TRUE(got_b == luts[b], "TC-DV-V05 bank all-256 raw lookup 0-ULP");
    }
    uint32_t sfu_sc[2] = {};
    ddr.read(bases[5] + 0x2000ULL, reinterpret_cast<uint8_t *>(sfu_sc), 8);
    CHECK_EQ(sfu_sc[0], 0xFFFFFF80u, "TC-DV-V05 scalar INT8 sign-extended");
    CHECK_EQ(sfu_sc[1], 0x00000080u, "TC-DV-V05 scalar UINT8 zero-extended");

    // 3) Negative traps: LUT_SRAM OOB (0xE080, 0xE07F+2) & VEC_SFU illegal (id<8, FP16, row_bcast=1)
    struct SfuNeg { const char *tag; std::vector<uint64_t> prog; uint32_t exp_irq; };
    const std::vector<SfuNeg> sfu_negs = {
        {"V05_lut_oob_E080",
         {enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
          enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
          enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 6, 0xE080, 0, 0),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_L1_OOB},
        {"V05_lut_oob_E07F_2rows",
         {enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (32ULL << 16)),
          enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
          enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 6, 0xE07F, 0, 0),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_L1_OOB},
        {"V05_sfu_id_lt8",
         {enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (32ULL << 16)),
          enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, NPU_DTYPE_INT8, 0x0100, 0x0000, 4),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V05_sfu_fp16",
         {enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (32ULL << 16)),
          enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, NPU_DTYPE_FP16, 0x0100, 0x0000, 8),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
        {"V05_sfu_row_bcast",
         {enc_cfg(CSR_VEC_SHAPE, (1ULL << 47) | (1ULL << 32) | (32ULL << 16)),
          enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, NPU_DTYPE_INT8, 0x0100, 0x0000, 8),
          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)}, NPU_IRQ_BIT_ILLEGAL_INSN},
    };
    for (size_t i = 0; i < sfu_negs.size(); ++i) {
        ok = run_prog(sim, ddr, 0x000180098000ULL + i * 0x100ULL, sfu_negs[i].prog, bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok, sfu_negs[i].tag);
        CHECK_EQ(irq, sfu_negs[i].exp_irq, sfu_negs[i].tag);
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, sfu_negs[i].tag);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), sfu_negs[i].tag);
    }
    std::printf("  [PASS] TC-DV-V05 (LUT_SRAM Snoop & VEC_SFU): xbank=%u vs sbank=%u cyc (+%u cold reload), 8x256 raw LUT, scalar & 5 neg traps\n",
                pb_xbank, pb_sbank, pb_sbank - pb_xbank);
    return 0;
}

int test_dv_v06_vec_uint8_fma_cast(void *sim, SparseDdr &ddr) {
    uint64_t bases[8] = {
        0x000100000000ULL, 0, 0, 0,
        0x000300000000ULL, 0x000400000000ULL, 0, 0
    };
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // -------------------------------------------------------------------------
    // 1) VEC_ADD/SUB/MUL/MAX (UINT8) vector (rows=2, vec_len=21, 0xEE tail) + scalar zero-ext
    // -------------------------------------------------------------------------
    std::vector<uint8_t> u8_a(2 * 32, 0), u8_b(2 * 32, 0), sent_ee(2 * 32, 0xEEu);
    const uint8_t pat_a[8] = {200, 10, 20, 0xFF, 0x01, 0x00, 0x80, 0x7F};
    const uint8_t pat_b[8] = {100, 25, 20, 0x01, 0xFF, 0xFF, 0x80, 0x02};
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 21; ++c) {
            u8_a[r * 32 + c] = (c < 8) ? pat_a[c] : static_cast<uint8_t>((r * 73 + c * 19) & 0xFF);
            u8_b[r * 32 + c] = (c < 8) ? pat_b[c] : static_cast<uint8_t>((r * 41 + c * 29 + 5) & 0xFF);
        }
    }
    ddr.write(bases[4] + 0x0000ULL, u8_a.data(), u8_a.size());
    ddr.write(bases[4] + 0x0100ULL, u8_b.data(), u8_b.size());
    ddr.write(bases[4] + 0x0200ULL, sent_ee.data(), sent_ee.size());

    // 2) VEC_FMA INT32 -> INT64 fusion + INT8 / UINT8 / INT16 extreme vectors + 25-tap DWConv
    const int32_t fma32_a[8] = {50000, -50000, 100000, INT32_MIN, INT32_MAX, 7, -12345, 0};
    const int32_t fma32_b[8] = {50000, 50000, 100000, INT32_MIN, INT32_MAX, -8, 6789, 123};
    const int32_t fma32_c[8] = {-2000000000, 2000000000, 10, INT32_MIN, -INT32_MAX, 100, -50, 999};
    ddr.write(bases[4] + 0x0300ULL, reinterpret_cast<const uint8_t *>(fma32_a), 32);
    ddr.write(bases[4] + 0x0320ULL, reinterpret_cast<const uint8_t *>(fma32_b), 32);
    ddr.write(bases[4] + 0x0340ULL, reinterpret_cast<const uint8_t *>(fma32_c), 32);

    const int16_t fma16_a[16] = {200, -200, 32767, -32768, 10, 0, -1, 100, 5, -5, 300, -300, 1, -1, 50, -50};
    const int16_t fma16_b[16] = {200, 200, 2, -2, -5, 10, -1, -100, 7, 7, 100, 100, 32767, 32767, 700, 700};
    const int16_t fma16_c[16] = {-10000, 10000, -5000, 0, 100, -32768, 32767, 0, 1, 2, 0, 0, 1, -1, 0, 0};
    ddr.write(bases[4] + 0x0400ULL, reinterpret_cast<const uint8_t *>(fma16_a), 32);
    ddr.write(bases[4] + 0x0420ULL, reinterpret_cast<const uint8_t *>(fma16_b), 32);
    ddr.write(bases[4] + 0x0440ULL, reinterpret_cast<const uint8_t *>(fma16_c), 32);

    // 25-tap 5x5 DWConv: 25 INT8 rows x 8 channels -> VEC_CAST INT8->INT32 + 25x VEC_FMA(INT32)
    std::vector<int8_t> dw_in(25 * 32, 0);
    int32_t dw_w[25];
    for (int t = 0; t < 25; ++t) {
        dw_w[t] = (t % 7) - 3;
        for (int c = 0; c < 8; ++c) dw_in[t * 32 + c] = static_cast<int8_t>(((t * 11 + c * 17) % 120) - 60);
    }
    ddr.write(bases[4] + 0x0800ULL, reinterpret_cast<const uint8_t *>(dw_in.data()), dw_in.size());

    std::vector<uint64_t> prog_u8fma = {
        enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0000),  // u8_a
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0002, 0, 0x0100),  // u8_b
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0010, 0, 0x0200),  // sentinels
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0012, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0014, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0016, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0018, 0, 0x0200),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x001A, 0, 0x0200),
        enc_cfg(CSR_TMA_LD_SHAPE, (3ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0020, 0, 0x0300),  // fma32 a/b/c (0x20,0x21,0x22)
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0024, 0, 0x0300),  // copy for sat=0 (0x24,0x25,0x26)
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0030, 0, 0x0400),  // fma16 a/b/c (0x30,0x31,0x32)
        enc_cfg(CSR_TMA_LD_SHAPE, (25ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0080, 0, 0x0800),  // 25 taps DWConv
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1u << 0, 0, 0),
        // UINT8 4 ops (sat=1 & sat=0) with vec_len=21 preserving tail 0xEE
        enc_cfg(CSR_VEC_SHAPE, (2ULL << 32) | (21ULL << 16) | 1ULL),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 5) | NPU_DTYPE_UINT8, 0x0010, 0x0000, 0x0002),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_SUB, (1u << 5) | NPU_DTYPE_UINT8, 0x0012, 0x0000, 0x0002),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_MUL, (1u << 5) | NPU_DTYPE_UINT8, 0x0014, 0x0000, 0x0002),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_MAX, NPU_DTYPE_UINT8, 0x0016, 0x0000, 0x0002),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_SUB, (0u << 5) | NPU_DTYPE_UINT8, 0x0018, 0x0000, 0x0002),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_FMA, (1u << 5) | NPU_DTYPE_UINT8, 0x001A, 0x0000, 0x0002),
        // Scalar UINT8 high-24 zeroing: S6 prefilled 0xDEADBEEF -> VEC_MAX(UINT8) -> 0x000000FF
        enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, 0xFFFF, 0x00FF),
        enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF005, 0xFFFF, 0x0001),
        enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF006, 0xDEAD, 0xBEEF),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_MAX, NPU_DTYPE_UINT8, 0xF006, 0xF004, 0xF005),
        // VEC_FMA INT32 (sat=1 & sat=0) & INT16 (sat=1)
        enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (8ULL << 16) | 0ULL),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_FMA, (1u << 5) | NPU_DTYPE_INT32, 0x0022, 0x0020, 0x0021),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_FMA, (0u << 5) | NPU_DTYPE_INT32, 0x0026, 0x0024, 0x0025),
        enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (16ULL << 16) | 0ULL),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_FMA, (1u << 5) | NPU_DTYPE_INT16, 0x0032, 0x0030, 0x0031),
        // 25-tap 5x5 DWConv: zero acc @ 0x0050, then 25x (CAST INT8->INT32 @ 0x0052 + FMA INT32)
        enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (8ULL << 16) | 0ULL),
        enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 4) | NPU_DTYPE_INT32, 0x0050, 0xF000, 0xF000),
    };
    for (int t = 0; t < 25; ++t) {
        uint32_t wu = static_cast<uint32_t>(dw_w[t]);
        uint16_t s_wt = static_cast<uint16_t>(0xF010 + t);
        prog_u8fma.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, s_wt,
                                 static_cast<uint16_t>((wu >> 16) & 0xFFFFu),
                                 static_cast<uint16_t>(wu & 0xFFFFu)));
        prog_u8fma.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_CAST, (0u << 4) | NPU_DTYPE_INT32,
                                 0x0052, static_cast<uint16_t>(0x0080 + t), (1u << 4) | NPU_DTYPE_INT8));
        prog_u8fma.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_FMA, (1u << 5) | (1u << 4) | NPU_DTYPE_INT32,
                                 0x0050, 0x0052, s_wt));
    }
    // Export S6 to L1 0x0060
    prog_u8fma.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 1, 0, 0));
    prog_u8fma.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_ISSUE, 1u << 1, 0, 0));
    prog_u8fma.push_back(enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (1ULL << 16) | 1ULL));
    prog_u8fma.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 4) | NPU_DTYPE_INT32, 0x0060, 0xF006, 0xF000));
    prog_u8fma.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 2, 0, 0));
    prog_u8fma.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 2, 0, 0));
    prog_u8fma.push_back(enc_cfg(CSR_TMA_ST_SHAPE, (2ULL << 32) | (32ULL << 16)));
    prog_u8fma.push_back(enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL));
    for (int k = 0; k < 6; ++k) {
        prog_u8fma.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0,
                                 static_cast<uint16_t>(k * 64), static_cast<uint16_t>(0x0010 + k * 2)));
    }
    prog_u8fma.push_back(enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (32ULL << 16)));
    prog_u8fma.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0200, 0x0022));
    prog_u8fma.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0220, 0x0026));
    prog_u8fma.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0240, 0x0032));
    prog_u8fma.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0260, 0x0050));
    prog_u8fma.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0280, 0x0060));
    prog_u8fma.push_back(enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9301, 0, 0));

    bool ok = run_prog(sim, ddr, 0x000180099000ULL, prog_u8fma, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V06 UINT8+FMA+DWConv completed");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V06 0 AXI viol");

    auto sat_u8_fn = [](int64_t x) -> uint8_t { return static_cast<uint8_t>(std::max<int64_t>(0, std::min<int64_t>(255, x))); };
    auto sat_i32_fn = [](int64_t x) -> int32_t { return static_cast<int32_t>(std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, x))); };
    uint8_t got_u8[6][64];
    for (int k = 0; k < 6; ++k) ddr.read(bases[5] + static_cast<uint64_t>(k) * 64ULL, got_u8[k], 64);
    for (int r = 0; r < 2; ++r) {
        for (int c = 21; c < 32; ++c) {
            for (int k = 0; k < 6; ++k) CHECK_EQ(got_u8[k][r * 32 + c], 0xEEu, "TC-DV-V06 UINT8 tail 0xEE");
        }
        for (int c = 0; c < 21; ++c) {
            int64_t a = u8_a[r * 32 + c], b = u8_b[r * 32 + c];
            CHECK_EQ(got_u8[0][r * 32 + c], sat_u8_fn(a + b), "TC-DV-V06 VEC_ADD UINT8 sat");
            CHECK_EQ(got_u8[1][r * 32 + c], sat_u8_fn(a - b), "TC-DV-V06 VEC_SUB UINT8 sat");
            CHECK_EQ(got_u8[2][r * 32 + c], sat_u8_fn(a * b), "TC-DV-V06 VEC_MUL UINT8 sat");
            CHECK_EQ(got_u8[3][r * 32 + c], static_cast<uint8_t>(std::max(a, b)), "TC-DV-V06 VEC_MAX UINT8");
            CHECK_EQ(got_u8[4][r * 32 + c], static_cast<uint8_t>((a - b) & 0xFF), "TC-DV-V06 VEC_SUB UINT8 wrap");
            CHECK_EQ(got_u8[5][r * 32 + c], sat_u8_fn(a * b + 0xEELL), "TC-DV-V06 VEC_FMA UINT8 sat");
        }
    }
    int32_t got_f32_s[8], got_f32_w[8], got_dw[8];
    int16_t got_f16[16];
    uint32_t got_s6 = 0;
    ddr.read(bases[5] + 0x0200ULL, reinterpret_cast<uint8_t *>(got_f32_s), 32);
    ddr.read(bases[5] + 0x0220ULL, reinterpret_cast<uint8_t *>(got_f32_w), 32);
    ddr.read(bases[5] + 0x0240ULL, reinterpret_cast<uint8_t *>(got_f16), 32);
    ddr.read(bases[5] + 0x0260ULL, reinterpret_cast<uint8_t *>(got_dw), 32);
    ddr.read(bases[5] + 0x0280ULL, reinterpret_cast<uint8_t *>(&got_s6), 4);
    CHECK_EQ(got_s6, 0x000000FFu, "TC-DV-V06 scalar UINT8 high 24b zeroed");
    for (int i = 0; i < 8; ++i) {
        int64_t exact = static_cast<int64_t>(fma32_a[i]) * static_cast<int64_t>(fma32_b[i]) + static_cast<int64_t>(fma32_c[i]);
        CHECK_EQ(got_f32_s[i], sat_i32_fn(exact), "TC-DV-V06 VEC_FMA INT32->INT64 sat");
        CHECK_EQ(got_f32_w[i], static_cast<int32_t>(exact & 0xFFFFFFFFLL), "TC-DV-V06 VEC_FMA INT32 wrap");
    }
    for (int i = 0; i < 16; ++i) {
        int64_t exact = static_cast<int64_t>(fma16_a[i]) * static_cast<int64_t>(fma16_b[i]) + static_cast<int64_t>(fma16_c[i]);
        int16_t exp16 = static_cast<int16_t>(std::max<int64_t>(-32768, std::min<int64_t>(32767, exact)));
        CHECK_EQ(got_f16[i], exp16, "TC-DV-V06 VEC_FMA INT16 sat");
    }
    for (int c = 0; c < 8; ++c) {
        int64_t acc = 0;
        for (int t = 0; t < 25; ++t) acc += static_cast<int64_t>(dw_in[t * 32 + c]) * static_cast<int64_t>(dw_w[t]);
        CHECK_EQ(got_dw[c], sat_i32_fn(acc), "TC-DV-V06 25-tap DWConv 0-ULP");
    }

    // -------------------------------------------------------------------------
    // 3) VEC_CAST full 5x5 (25 dtype pairs) + IEEE-754 boundaries + scalar FP16 high-16 zeroing
    // -------------------------------------------------------------------------
    const uint8_t cast_dts[5] = {NPU_DTYPE_INT8, NPU_DTYPE_UINT8, NPU_DTYPE_INT16, NPU_DTYPE_INT32, NPU_DTYPE_FP16};
    // Prepare 8-element test vectors for each of the 5 source dtypes
    const int8_t   src_i8[8]  = {-128, -2, -1, 0, 1, 2, 127, 64};
    const uint8_t  src_u8[8]  = {0, 1, 2, 127, 128, 200, 254, 255};
    const int16_t  src_i16[8] = {-32768, -200, -2, 0, 1, 200, 2049, 32767};
    const int32_t  src_i32[8] = {-65520, -65504, -100000, 0, 1, 65504, 65520, 100000};
    const uint16_t src_fp16[8] = {
        0x7E01u,  // NaN -> 0
        0x7C00u,  // +Inf -> dst_max
        0xFC00u,  // -Inf -> dst_min
        0x03FFu,  // Subnormal -> 0
        0x3E00u,  // +1.5 (RNE->2, RTZ->1)
        0xBE00u,  // -1.5 (RNE->-2, RTZ->-1)
        0x8000u,  // -0.0 -> 0
        0x7BFFu,  // +65504.0
    };
    std::vector<uint8_t> cast_src_buf(5 * 32, 0);
    std::memcpy(cast_src_buf.data() + 0 * 32, src_i8, 8);
    std::memcpy(cast_src_buf.data() + 1 * 32, src_u8, 8);
    std::memcpy(cast_src_buf.data() + 2 * 32, src_i16, 16);
    std::memcpy(cast_src_buf.data() + 3 * 32, src_i32, 32);
    std::memcpy(cast_src_buf.data() + 4 * 32, src_fp16, 16);
    ddr.write(bases[4] + 0x1000ULL, cast_src_buf.data(), cast_src_buf.size());

    std::vector<uint64_t> prog_cast = {
        enc_cfg(CSR_TMA_LD_SHAPE, (5ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x1000),  // 0..4 = i8,u8,i16,i32,fp16
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1u << 0, 0, 0),
        enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (8ULL << 16) | 0ULL),
    };
    // Emit all 25 (src_dt, dst_dt) under RNE sat=1 -> L1 0x0100 + idx
    // Plus extra INT32->FP16 under RNE sat=0 (0x0120) & RTZ sat=0 (0x0121),
    // and FP16->INT8 under RTZ sat=1 (0x0122) & FP16->INT32 RNE sat=1 (0x0123)
    for (int si = 0; si < 5; ++si) {
        for (int di = 0; di < 5; ++di) {
            uint16_t dst_l = static_cast<uint16_t>(0x0100 + si * 5 + di);
            prog_cast.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_CAST,
                                    (0u << 4) | cast_dts[di], dst_l, static_cast<uint16_t>(si),
                                    static_cast<uint16_t>((1u << 4) | cast_dts[si])));
        }
    }
    prog_cast.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_CAST, (0u << 4) | NPU_DTYPE_FP16, 0x0120, 3, (0u << 4) | NPU_DTYPE_INT32));
    prog_cast.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_CAST, (1u << 4) | NPU_DTYPE_FP16, 0x0121, 3, (0u << 4) | NPU_DTYPE_INT32));
    prog_cast.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_CAST, (1u << 4) | NPU_DTYPE_INT8, 0x0122, 4, (1u << 4) | NPU_DTYPE_FP16));
    // 1-lane scalar FP16 high-16 zeroing: S12 = 0xDEADBEEF, S13 = -2 (0xFFFFFFFE), VEC_CAST INT16->FP16 -> S12 == 0x0000C000
    prog_cast.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF00C, 0xDEAD, 0xBEEF));
    prog_cast.push_back(enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF00D, 0xFFFF, 0xFFFE));
    prog_cast.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_CAST, (0u << 4) | NPU_DTYPE_FP16, 0xF00C, 0xF00D, (1u << 4) | NPU_DTYPE_INT16));
    prog_cast.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 1, 0, 0));
    prog_cast.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_ISSUE, 1u << 1, 0, 0));
    prog_cast.push_back(enc_cfg(CSR_VEC_SHAPE, (1ULL << 32) | (1ULL << 16) | 1ULL));
    prog_cast.push_back(enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 4) | NPU_DTYPE_INT32, 0x0124, 0xF00C, 0xF000));
    prog_cast.push_back(enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 2, 0, 0));
    prog_cast.push_back(enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 2, 0, 0));
    prog_cast.push_back(enc_cfg(CSR_TMA_ST_SHAPE, (37ULL << 32) | (32ULL << 16)));
    prog_cast.push_back(enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL));
    prog_cast.push_back(enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x1000, 0x0100));
    prog_cast.push_back(enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9302, 0, 0));

    ok = run_prog(sim, ddr, 0x000180099400ULL, prog_cast, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V06 VEC_CAST 5x5 completed");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V06 VEC_CAST 0 AXI viol");

    std::vector<uint8_t> got_cast(37 * 32, 0);
    ddr.read(bases[5] + 0x1000ULL, got_cast.data(), got_cast.size());
    auto get_src_val = [&](int si, int e) -> int64_t {
        if (si == 0) return src_i8[e];
        if (si == 1) return src_u8[e];
        if (si == 2) return src_i16[e];
        if (si == 3) return src_i32[e];
        return src_fp16[e];
    };
    auto check_cast_line = [&](size_t line_idx, int si, int di, uint8_t rm, bool sat) -> int {
        uint8_t sdt = cast_dts[si], ddt = cast_dts[di];
        const uint8_t *p = got_cast.data() + line_idx * 32u;
        for (int e = 0; e < 8; ++e) {
            int64_t sv = get_src_val(si, e);
            int64_t ev = 0;
            if (sdt == NPU_DTYPE_FP16 && ddt == NPU_DTYPE_FP16) ev = sv & 0xFFFF;
            else if (sdt == NPU_DTYPE_FP16) ev = fp16_to_int_ref(static_cast<uint16_t>(sv), ddt, rm, sat);
            else if (ddt == NPU_DTYPE_FP16) ev = int_to_fp16_ref(sv, rm, sat);
            else {
                if (ddt == NPU_DTYPE_INT8) ev = sat ? std::max<int64_t>(-128, std::min<int64_t>(127, sv)) : static_cast<int8_t>(sv & 0xFF);
                else if (ddt == NPU_DTYPE_UINT8) ev = sat ? std::max<int64_t>(0, std::min<int64_t>(255, sv)) : static_cast<uint8_t>(sv & 0xFF);
                else if (ddt == NPU_DTYPE_INT16) ev = sat ? std::max<int64_t>(-32768, std::min<int64_t>(32767, sv)) : static_cast<int16_t>(sv & 0xFFFF);
                else ev = sat ? sat_i32_fn(sv) : static_cast<int32_t>(sv & 0xFFFFFFFFLL);
            }
            if (ddt == NPU_DTYPE_INT8) CHECK_EQ(static_cast<int8_t>(p[e]), static_cast<int8_t>(ev), "TC-DV-V06 VEC_CAST ->INT8");
            else if (ddt == NPU_DTYPE_UINT8) CHECK_EQ(p[e], static_cast<uint8_t>(ev), "TC-DV-V06 VEC_CAST ->UINT8");
            else if (ddt == NPU_DTYPE_INT16) {
                int16_t act16 = 0; std::memcpy(&act16, p + e * 2, 2);
                CHECK_EQ(act16, static_cast<int16_t>(ev), "TC-DV-V06 VEC_CAST ->INT16");
            } else if (ddt == NPU_DTYPE_FP16) {
                uint16_t act16 = 0; std::memcpy(&act16, p + e * 2, 2);
                CHECK_EQ(act16, static_cast<uint16_t>(ev), "TC-DV-V06 VEC_CAST ->FP16");
            } else {
                int32_t act32 = 0; std::memcpy(&act32, p + e * 4, 4);
                CHECK_EQ(act32, static_cast<int32_t>(ev), "TC-DV-V06 VEC_CAST ->INT32");
            }
        }
        return 0;
    };
    for (int si = 0; si < 5; ++si)
        for (int di = 0; di < 5; ++di)
            if (check_cast_line(static_cast<size_t>(si * 5 + di), si, di, 0, true) != 0) return 1;
    if (check_cast_line(0x20, 3, 4, 0, false) != 0) return 1;  // INT32->FP16 RNE sat=0 (±65520 -> ±Inf)
    if (check_cast_line(0x21, 3, 4, 1, false) != 0) return 1;  // INT32->FP16 RTZ sat=0 (±65520 -> ±65504)
    if (check_cast_line(0x22, 4, 0, 1, true) != 0) return 1;   // FP16->INT8 RTZ (+1.5->1, -1.5->-1)
    uint32_t got_s12 = 0;
    std::memcpy(&got_s12, got_cast.data() + 0x24 * 32u, 4);
    CHECK_EQ(got_s12, 0x0000C000u, "TC-DV-V06 scalar FP16 S12[31:16]==0x0000");

    // VEC_CAST negative traps: row_bcast=1, row_stride < max(S_src, S_dst), round_mode=2, SRC1[15:5]!=0
    struct CastNeg { const char *tag; uint64_t shape; uint8_t flags; uint16_t dst, src0, src1; };
    const std::vector<CastNeg> cast_negs = {
        {"V06_cast_bcast", (1ULL << 47) | (1ULL << 32) | (8ULL << 16) | 0ULL, NPU_DTYPE_INT32, 0x0100, 0x0000, (1u << 4) | NPU_DTYPE_INT8},
        {"V06_cast_bad_stride", (1ULL << 32) | (16ULL << 16) | 1ULL, NPU_DTYPE_INT32, 0x0100, 0x0000, (1u << 4) | NPU_DTYPE_INT8},
        {"V06_cast_bad_rm", (1ULL << 32) | (8ULL << 16) | 0ULL, (2u << 4) | NPU_DTYPE_INT32, 0x0100, 0x0000, (1u << 4) | NPU_DTYPE_INT8},
        {"V06_cast_src1_rsvd", (1ULL << 32) | (8ULL << 16) | 0ULL, NPU_DTYPE_INT32, 0x0100, 0x0000, (1u << 5) | NPU_DTYPE_INT8},
    };
    for (size_t i = 0; i < cast_negs.size(); ++i) {
        ok = run_prog(sim, ddr, 0x000180099800ULL + i * 0x100ULL,
                      {
                          enc_cfg(CSR_VEC_SHAPE, cast_negs[i].shape),
                          enc(NPU_CLASS_VEC, NPU_OP_VEC_CAST, cast_negs[i].flags,
                              cast_negs[i].dst, cast_negs[i].src0, cast_negs[i].src1),
                          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                      },
                      bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ILLEGAL_INSN, cast_negs[i].tag);
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, cast_negs[i].tag);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), cast_negs[i].tag);
    }
    std::printf("  [PASS] TC-DV-V06 (VEC UINT8/FMA/CAST): UINT8 4-op+tail, FMA INT64+25-tap DWConv, CAST 5x5+scalar FP16 zero-ext & 4 neg traps\n");
    return 0;
}

int test_dv_v07_ppu_uint8_fp16(void *sim, SparseDdr &ddr) {
    uint64_t bases[8] = {
        0x000100000000ULL, 0x000200000000ULL, 0, 0,
        0x000300000000ULL, 0x000400000000ULL, 0, 0
    };
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;

    // -------------------------------------------------------------------------
    // 1) Fixed-point PPU_STORE 2x2 (out_dtype in {INT8, UINT8} x res_dtype in {INT8, UINT8})
    //    Use zero A/B -> ACC0 == 0, inject exact INT32 bias = {-100, -20, ...}
    // -------------------------------------------------------------------------
    std::vector<int8_t> z_a(16 * 8, 0), z_b(8 * 16, 0);
    auto z_bf = pack_fractal_b(z_b, 1, 1);
    std::vector<int32_t> bias_fix(16, 0);
    bias_fix[0] = -100;
    bias_fix[1] = -20;
    std::vector<uint8_t> res_fix(16 * 32, 0);
    for (int m = 0; m < 16; ++m) {
        res_fix[m * 32 + 0] = 0xC8u;  // UINT8: +200, INT8: -56
        res_fix[m * 32 + 1] = 0xFBu;  // UINT8: +251, INT8: -5
    }
    ddr.write(bases[4] + 0x0000ULL, reinterpret_cast<const uint8_t *>(z_a.data()), z_a.size());
    ddr.write(bases[0] + 0x0000ULL, z_bf.data(), z_bf.size());
    ddr.write(bases[1] + 0x0000ULL, reinterpret_cast<const uint8_t *>(bias_fix.data()), 64);
    ddr.write(bases[4] + 0x0200ULL, res_fix.data(), res_fix.size());

    // 2) FP16 (0x8) full 16-lane boundary (full 32B Port M6 writeback + l1_zp=0x0000 + Option A + RNE/RTZ):
    //    Also prepare non-zero ACC1 (all lanes = +100000 via A=+125, B=+100, K=8 -> 125*100*8 = +100000!)
    //    so lane 14 (bias = INT32_MAX -> 33-bit sum > +2^31) and lane 15 (A=-125 -> acc=-100000, bias=INT32_MIN) test int33_to_fp32_rne!
    std::vector<int8_t> fp_a(16 * 8, 0), fp_b(8 * 16, 0);
    for (int k = 0; k < 8; ++k) {
        fp_a[0 * 8 + k] = 125;   // row 0: +100000 on col 14, -100000 on col 15
        fp_b[k * 16 + 14] = 100;
        fp_b[k * 16 + 15] = -100;
    }
    auto fp_bf = pack_fractal_b(fp_b, 1, 1);
    int32_t bias_fp[16] = {
        65520,        // lane 0: +65520 * 1.0 -> RNE +Inf (0x7C00), RTZ +65504 (0x7BFF)
        -65520,       // lane 1: -65520 * 1.0 -> RNE -Inf (0xFC00), RTZ -65504 (0xFBFF)
        -10,          // lane 2: RELU(-10)=0.0, + res(-2.5=0xC100) -> -2.5 (0xC100) (Option A!)
        1,            // lane 3: 1 * 2^-15 (0x0200) -> 0x0200 subnormal
        1023,         // lane 4: 1023 * 2^-24 (0x0001) -> 0x03FF max subnormal
        1024,         // lane 5: 1024 * 2^-24 (0x0001) -> 0x0400 min normal
        -1024,        // lane 6: -1024 * 2^-24 (0x0001) -> 0x8400 (with act=NONE)
        1,            // lane 7: 1 * NaN (0x7E01) -> 0x7E00 canonical qNaN
        0,            // lane 8: 0 * +Inf (0x7C00) -> 0x7E00 (high half of 32B line!)
        1,            // lane 9: 1 * +Inf (0x7C00) -> 0x7C00
        1,            // lane 10: 1 * 0x0001 -> 0x0001 min positive subnormal
        3,            // lane 11: 3 * 0.5 (0x3800) + zp=0.25 (0x3400) = 1.75 (0x3F00)
        2049,         // lane 12: 2049 * 1.0 -> RNE 2048 (0x6800) vs RTZ 2048 (0x6800)
        2051,         // lane 13: 2051 * 1.0 -> RNE 2052 (0x6802) vs RTZ 2050 (0x6801)
        INT32_MAX,    // lane 14: (+100000 + 2147483647) 33-bit pos * 2^-24 (0x0001) -> ~128.00596 -> 0x5800
        INT32_MIN,    // lane 15: (-100000 - 2147483648) 33-bit neg * 2^-24 (0x0001) -> ~-128.00596 -> 0xD800
    };
    uint16_t scales_fp16[16] = {
        0x3C00, 0x3C00, 0x3C00, 0x0200,
        0x0001, 0x0001, 0x0001, 0x7E01,
        0x7C00, 0x7C00, 0x0001, 0x3800,
        0x3C00, 0x3C00, 0x0001, 0x0001,
    };
    uint16_t zps_fp16[16] = {
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0x3400, 0, 0, 0, 0,
    };
    uint16_t res_fp16[16] = {
        0, 0, 0xC100, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
    };
    std::vector<uint8_t> res_fp16_full(16 * 32, 0);
    std::memcpy(res_fp16_full.data(), res_fp16, 32);

    ddr.write(bases[4] + 0x1000ULL, reinterpret_cast<const uint8_t *>(fp_a.data()), fp_a.size());
    ddr.write(bases[0] + 0x1000ULL, fp_bf.data(), fp_bf.size());
    ddr.write(bases[1] + 0x1000ULL, reinterpret_cast<const uint8_t *>(bias_fp), 64);
    ddr.write(bases[1] + 0x1100ULL, reinterpret_cast<const uint8_t *>(scales_fp16), 32);
    ddr.write(bases[1] + 0x1120ULL, reinterpret_cast<const uint8_t *>(zps_fp16), 32);
    ddr.write(bases[4] + 0x1200ULL, res_fp16_full.data(), res_fp16_full.size());

    std::vector<uint8_t> out_sent(4 * 256 + 3 * 512 + 64, 0xA5u);
    ddr.write(bases[5] + 0x0000ULL, out_sent.data(), out_sent.size());

    std::vector<uint64_t> prog_v07 = {
        // Load fixed-point inputs & FP16 inputs (l1_zp deliberately at 0x0000!)
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (8ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (8ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0010, 0, 0x0000),  // z_a
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0030, 0, 0x1000),  // fp_a
        enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0x0000),  // z_bf
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0810, 0, 0x1000),  // fp_bf
        enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 1, 0x0900, 0, 0x0000),  // bias_fix
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 1, 0x0910, 0, 0x1000),  // bias_fp
        enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 1, 0x0000, 0, 0x1120),  // zps_fp16 -> L1 0x0000!
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 1, 0x0920, 0, 0x1100),  // scales_fp16
        enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (32ULL << 16)),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0A00, 0, 0x0200),  // res_fix
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0A20, 0, 0x1200),  // res_fp16
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),

        // MXU -> ACC0 (zero) & ACC1 (fp_a*fp_b)
        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1u << 0, 0, 0),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0010, 0x0800),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK1_BASE, 0x0030, 0x0810),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 1u << 1, 0, 0),

        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 1u << 1, 0, 0),
        // Combo 0: out=INT8, res=UINT8 (zp=0, act=NONE) -> 0x1000
        enc_cfg(CSR_QUANT_0, (1ULL << 16) | 0ULL),
        enc_cfg(CSR_POSTOP_0, (1ULL << 37) | (127ULL << 16) | 0xFF80ULL),
        enc_cfg(CSR_PPU_ATTR, (0x0A00ULL << 32) | (1ULL << 16) | (static_cast<uint64_t>(NPU_DTYPE_UINT8) << 12)),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_INT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0x0900),
        // Combo 1: out=INT8, res=INT8 (zp=0, act=NONE) -> 0x1020
        enc_cfg(CSR_PPU_ATTR, (0x0A00ULL << 32) | (1ULL << 16) | (static_cast<uint64_t>(NPU_DTYPE_INT8) << 12)),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_INT8, 0x1020, NPU_ADDR_ACC_BANK0_BASE, 0x0900),
        // Combo 2: out=UINT8, res=UINT8 (zp=100, act=RELU) -> 0x1040
        enc_cfg(CSR_QUANT_1, (1ULL << 16) | 100ULL),
        enc_cfg(CSR_POSTOP_1, (1ULL << 37) | (1ULL << 32) | (255ULL << 16) | 0ULL),
        enc_cfg(CSR_PPU_ATTR, (0x0A00ULL << 32) | (1ULL << 16) | (static_cast<uint64_t>(NPU_DTYPE_UINT8) << 12) | (1ULL << 2) | 1ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_UINT8, 0x1040, NPU_ADDR_ACC_BANK0_BASE, 0x0900),
        // Combo 3: out=UINT8, res=INT8 (zp=100, act=RELU) -> 0x1060
        enc_cfg(CSR_PPU_ATTR, (0x0A00ULL << 32) | (1ULL << 16) | (static_cast<uint64_t>(NPU_DTYPE_INT8) << 12) | (1ULL << 2) | 1ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_UINT8, 0x1060, NPU_ADDR_ACC_BANK0_BASE, 0x0900),

        // FP16 Pass A: RNE + act=NONE + ResAdd -> 0x1100 (checks negative lanes 1, 6, 15 & full 16 lanes!)
        enc_cfg(CSR_QUANT_2, (1ULL << 42) | (1ULL << 40) | (0x0920ULL << 16) | 0x0000ULL),
        enc_cfg(CSR_POSTOP_2, (1ULL << 37) | (0ULL << 35) | (0ULL << 32) | (0x7BFFULL << 16) | 0xFBFFULL),
        enc_cfg(CSR_PPU_ATTR, (0x0A20ULL << 32) | (0ULL << 16) | (static_cast<uint64_t>(NPU_DTYPE_FP16) << 12) | (2ULL << 2) | 2ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_FP16, 0x1100, NPU_ADDR_ACC_BANK1_BASE, 0x0910),
        // FP16 Pass B: RTZ + act=NONE + ResAdd -> 0x1120 (checks ±65520 -> ±65504 & 2051 -> 0x6801!)
        enc_cfg(CSR_POSTOP_3, (1ULL << 37) | (1ULL << 35) | (0ULL << 32) | (0x7BFFULL << 16) | 0xFBFFULL),
        enc_cfg(CSR_PPU_ATTR, (0x0A20ULL << 32) | (0ULL << 16) | (static_cast<uint64_t>(NPU_DTYPE_FP16) << 12) | (3ULL << 2) | 2ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_FP16, 0x1120, NPU_ADDR_ACC_BANK1_BASE, 0x0910),
        // FP16 Pass C: RNE + act=RELU + ResAdd -> 0x1140 (checks Option A: RELU(-10)+(-2.5) == -2.5 = 0xC100!)
        enc_cfg(CSR_POSTOP_2, (1ULL << 37) | (0ULL << 35) | (1ULL << 32) | (0x7BFFULL << 16) | 0xFBFFULL),
        enc_cfg(CSR_PPU_ATTR, (0x0A20ULL << 32) | (0ULL << 16) | (static_cast<uint64_t>(NPU_DTYPE_FP16) << 12) | (2ULL << 2) | 2ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, (1u << 4) | NPU_DTYPE_FP16, 0x1140, NPU_ADDR_ACC_BANK1_BASE, 0x0910),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 1u << 2, 0, 0),

        // Store all 7 outputs to DDR
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 2, 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x1000),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0100, 0x1020),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0200, 0x1040),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0300, 0x1060),
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0400, 0x1100),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0600, 0x1120),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0800, 0x1140),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9401, 0, 0),
    };
    bool ok = run_prog(sim, ddr, 0x00018009A000ULL, prog_v07, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V07 PPU UINT8/FP16 completed");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V07 0 AXI viol");

    std::vector<uint8_t> got_p7(out_sent.size(), 0);
    ddr.read(bases[5] + 0x0000ULL, got_p7.data(), got_p7.size());
    // Verify 2x2 fixed-point combos on row 0 col 0 & col 1
    CHECK_EQ(got_p7[0x000 + 0], 100u, "V07 out=INT8 res=UINT8 col0 (+100, no 256-ULP bug)");
    CHECK_EQ(got_p7[0x000 + 1], 127u, "V07 out=INT8 res=UINT8 col1 (sat +127)");
    CHECK_EQ(got_p7[0x100 + 0], static_cast<uint8_t>(-128), "V07 out=INT8 res=INT8 col0 (-128)");
    CHECK_EQ(got_p7[0x100 + 1], static_cast<uint8_t>(-25), "V07 out=INT8 res=INT8 col1 (-25)");
    CHECK_EQ(got_p7[0x200 + 0], 255u, "V07 out=UINT8 res=UINT8 col0 (255)");
    CHECK_EQ(got_p7[0x200 + 1], 255u, "V07 out=UINT8 res=UINT8 col1 (255)");
    CHECK_EQ(got_p7[0x300 + 0], 44u, "V07 out=UINT8 res=INT8 col0 (44)");
    CHECK_EQ(got_p7[0x300 + 1], 95u, "V07 out=UINT8 res=INT8 col1 (95)");

    // Verify all 16 lanes of FP16 Pass A (RNE, act=NONE), Pass B (RTZ, act=NONE), Pass C (RNE, Option A RELU)
    uint16_t fp_a_got[16], fp_b_got[16], fp_c_got[16];
    std::memcpy(fp_a_got, got_p7.data() + 0x400, 32);
    std::memcpy(fp_b_got, got_p7.data() + 0x600, 32);
    std::memcpy(fp_c_got, got_p7.data() + 0x800, 32);
    const uint16_t exp_fp_rne[16] = {
        0x7C00, 0xFC00, 0xCA40, 0x0200,  // lane 2 (act=NONE): -10 + (-2.5) = -12.5 = 0xCA40
        0x03FF, 0x0400, 0x8400, 0x7E00,
        0x7E00, 0x7C00, 0x0001, 0x3F00,
        0x6800, 0x6802, 0x5800, 0xD800,
    };
    const uint16_t exp_fp_rtz[16] = {
        0x7BFF, 0xFBFF, 0xCA40, 0x0200,
        0x03FF, 0x0400, 0x8400, 0x7E00,
        0x7E00, 0x7C00, 0x0001, 0x3F00,
        0x6800, 0x6801, 0x5800, 0xD800,
    };
    for (int l = 0; l < 16; ++l) {
        CHECK_EQ(fp_a_got[l], exp_fp_rne[l], "TC-DV-V07 FP16 Pass A (RNE, full 32B 16-lane)");
        CHECK_EQ(fp_b_got[l], exp_fp_rtz[l], "TC-DV-V07 FP16 Pass B (RTZ, full 32B 16-lane)");
    }
    CHECK_EQ(fp_c_got[2], 0xC100u, "TC-DV-V07 FP16 Pass C Option A RELU(-10)+(-2.5)==-2.5");
    CHECK_EQ(fp_c_got[0], 0x7C00u, "TC-DV-V07 FP16 Pass C +65520 RNE +Inf");
    CHECK_EQ(fp_c_got[1], 0x0000u, "TC-DV-V07 FP16 Pass C RELU(-65520)==+0.0");
    for (int i = 0; i < 64; ++i) CHECK_EQ(got_p7[out_sent.size() - 64 + i], 0xA5u, "TC-DV-V07 64B sentinel intact");

    // 3) Negative traps: Q15 (0x4) & all 4 FP16 binding violations -> IRQ_ILLEGAL_INSN
    struct PpuNeg { const char *tag; uint64_t q, p, attr; uint8_t out_dt; };
    const std::vector<PpuNeg> ppu_negs = {
        {"V07_q15_reject", 0ULL, 0ULL, 0ULL, NPU_DTYPE_Q15},
        {"V07_fp16_shift_nz", (1ULL << 42) | (1ULL << 32), 0ULL, 0ULL, NPU_DTYPE_FP16},
        {"V07_scale_fp16_out_i8", (1ULL << 42), 0ULL, 0ULL, NPU_DTYPE_INT8},
        {"V07_scale_fix_out_fp16", 0ULL, 0ULL, 0ULL, NPU_DTYPE_FP16},
        {"V07_fp16_res_i8", (1ULL << 42), (1ULL << 37), (static_cast<uint64_t>(NPU_DTYPE_INT8) << 12), NPU_DTYPE_FP16},
    };
    for (size_t i = 0; i < ppu_negs.size(); ++i) {
        const auto &c = ppu_negs[i];
        ok = run_prog(sim, ddr, 0x00018009A800ULL + i * 0x100ULL,
                      {
                          enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL),
                          enc_cfg(CSR_QUANT_0, c.q),
                          enc_cfg(CSR_POSTOP_0, c.p),
                          enc_cfg(CSR_PPU_ATTR, c.attr),
                          enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, c.out_dt, 0x1200, NPU_ADDR_ACC_BANK0_BASE, 0),
                          enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                      },
                      bases, &irq, &comp, &cyc);
        CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ILLEGAL_INSN, c.tag);
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, c.tag);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), c.tag);
    }
    std::printf("  [PASS] TC-DV-V07 (PPU UINT8 & FP16=0x8): 2x2 res_dtype, 16-lane FP16 RNE/RTZ/Subnorm/0x0400/±65520/NaN/33b, Option A & 5 neg traps\n");
    return 0;
}

int test_dv_v08_drain_im2col_resize_lut(void *sim, SparseDdr &ddr, uint32_t seed, uint32_t max_stall) {
    uint64_t bases[8] = {
        0x000100000000ULL, 0x000200000000ULL, 0, 0,
        0x000300000000ULL, 0x000400000000ULL, 0x000500000000ULL, 0
    };
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;
    npu_sim_set_axi_profile(sim, seed + 303u, std::max<uint32_t>(max_stall, 6u), 0);

    std::vector<uint8_t> big_fmap(10 * 10 * 48);
    for (size_t i = 0; i < big_fmap.size(); ++i) big_fmap[i] = static_cast<uint8_t>((i * 13 + 7) & 0xFF);
    ddr.write(bases[1] + 0x2FF0ULL, big_fmap.data(), big_fmap.size());
    std::vector<uint8_t> lut_all(128 * 32);
    for (size_t i = 0; i < lut_all.size(); ++i) lut_all[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
    ddr.write(bases[6] + 0x0000ULL, lut_all.data(), lut_all.size());

    const uint64_t delays[4] = {4, 12, 24, 40};

    // Window A: TMA_LOAD_IM2COL (16-Outst + OOB is_pad_chunk) mid-flight drain_req
    std::vector<uint64_t> prog_im2col_drain = {
        enc_cfg(CSR_TMA_LD_STRIDE, (0x2FF0ULL << 16) | 0ULL),
        enc_cfg(CSR_TMA_LD_SHAPE, 0x8BULL),
        enc_cfg(CSR_IM2COL_FMAP, (static_cast<uint64_t>(NPU_DTYPE_INT8) << 42) | (10ULL << 28) | (10ULL << 14) | 48ULL),
        enc_cfg(CSR_IM2COL_KERNEL, (2ULL << 28) | (2ULL << 24) | (1ULL << 12) | (1ULL << 4)),
        enc_cfg(CSR_IM2COL_TILE, (10ULL << 37) | (63ULL << 8) | 47ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, (1u << 3) | 1u, 0x0000, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9501, 0, 0),
    };
    for (int i = 0; i < 4; ++i) {
        write_prog_and_ring(sim, ddr, 0x00018009B000ULL, prog_im2col_drain, bases, 0x7Fu);
        npu_sim_step_cycles(sim, delays[i]);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "TC-DV-V08 WinA IM2COL mid-flight drain");
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V08 WinA 0 AXI viol");
    }
    // Window A-SLVERR: TMA_LOAD_IM2COL mid-burst SLVERR -> AXI_BUS_ERR -> clean drain & reset
    npu_sim_set_axi_profile(sim, seed + 304u, std::max<uint32_t>(max_stall, 6u), bases[1] + 0x3080ULL);
    bool ok = run_prog(sim, ddr, 0x00018009B000ULL, prog_im2col_drain, bases, &irq, &comp, &cyc);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_AXI_BUS_ERR, "TC-DV-V08 WinA IM2COL mid-burst SLVERR");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V08 WinA SLVERR 0 AXI viol");
    npu_sim_set_axi_profile(sim, seed + 305u, std::max<uint32_t>(max_stall, 6u), 0);
    CHECK_TRUE(soft_reset(sim, 0x80000000u), "TC-DV-V08 WinA SLVERR soft_reset");

    // Window B: TMA_RESIZE (Bilinear) || TMA_ST concurrent Port M1 contention mid-flight drain_req
    std::vector<uint64_t> prog_rsz_drain = {
        enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, 0x4000, 0x4000),
        enc_cfg(CSR_RESIZE_SHAPE, (4ULL << 36) | (4ULL << 24) | (8ULL << 12) | 8ULL),
        enc_cfg(CSR_RESIZE_CTRL, (2ULL << 12) | (1ULL << 1)),
        enc_cfg(CSR_TMA_ST_SHAPE, (64ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_RESIZE, (1u << 4) | NPU_DTYPE_INT8, 0x1000, 0x0000, 0xF004),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x0080),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9502, 0, 0),
    };
    for (int i = 0; i < 4; ++i) {
        write_prog_and_ring(sim, ddr, 0x00018009B200ULL, prog_rsz_drain, bases, 0x7Fu);
        npu_sim_step_cycles(sim, delays[i]);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "TC-DV-V08 WinB RESIZE||TMA_ST M1 drain");
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V08 WinB 0 AXI viol");
    }

    // Window C: TMA_LOAD_2D -> LUT_SRAM (all 128 lines) mid-flight drain_req (lut_wr_valid gated by !drain_req)
    std::vector<uint64_t> prog_lut_drain = {
        enc_cfg(CSR_TMA_LD_SHAPE, (128ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 6, 0xE000, 0, 0x0000),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9503, 0, 0),
    };
    for (int i = 0; i < 4; ++i) {
        write_prog_and_ring(sim, ddr, 0x00018009B400ULL, prog_lut_drain, bases, 0x7Fu);
        npu_sim_step_cycles(sim, delays[i]);
        CHECK_TRUE(soft_reset(sim, 0x80000000u), "TC-DV-V08 WinC LUT_SRAM write drain");
        CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V08 WinC 0 AXI viol");
    }

    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    std::printf("  [PASS] TC-DV-V08 (Phase 2A-2 drain_req): 12 multi-delay slices (IM2COL/RESIZE||ST/LUT_SRAM) + IM2COL SLVERR (0 AXI viol)\n");
    return 0;
}

int test_dv_v09_cap_and_vision_chain(void *sim, SparseDdr &ddr, uint32_t seed, uint32_t max_stall) {
    uint32_t cap_lo = 0;
    CHECK_EQ(npu_sim_mmio_read32(sim, CSU_CAP_MASK_LO, &cap_lo), 0, "TC-DV-V09 read CAP_MASK_LO");
    CHECK_EQ(cap_lo, 0x00000021u, "TC-DV-V09 CSU_CAP_MASK_LO == 0x21");
    npu_sim_mmio_write32(sim, CSU_CAP_MASK_LO, 0xFFFFFFFFu);
    CHECK_EQ(npu_sim_mmio_read32(sim, CSU_CAP_MASK_LO, &cap_lo), 0, "TC-DV-V09 reread CAP_MASK_LO");
    CHECK_EQ(cap_lo, 0x00000021u, "TC-DV-V09 CAP_MASK_LO RO protected");

    // Full chained Vision CNN pipeline for CDC & 8-seed X-Prop:
    //   IM2COL (4x4x4, 2x2 s=1 -> 16x16 A) -> MXU_GEMM (1x1x2) -> PPU_STORE (UINT8 & FP16)
    //   -> LUT_SRAM + VEC_SFU -> TMA_RESIZE (Bilinear 2x2->4x4) -> VEC_CAST + VEC_FMA -> TMA_ST
    uint64_t bases[8] = {
        0x000100000000ULL, 0x000200000000ULL, 0, 0,
        0x000300000000ULL, 0x000400000000ULL, 0x000500000000ULL, 0
    };
    std::vector<uint8_t> fmap(4 * 4 * 4);
    for (size_t i = 0; i < fmap.size(); ++i) fmap[i] = static_cast<uint8_t>(static_cast<int8_t>(((i * 7 + 3) % 15) - 7));
    std::vector<int8_t> w_mat(16 * 16);
    for (size_t i = 0; i < w_mat.size(); ++i) w_mat[i] = static_cast<int8_t>(((i * 5 - 3) % 11) - 5);
    auto w_frac = pack_fractal_b(w_mat, 2, 1);
    std::vector<uint8_t> lut_silu(256);
    for (int i = 0; i < 256; ++i) lut_silu[i] = static_cast<uint8_t>((i * 3 + 19) ^ 0xA5u);

    ddr.write(bases[1] + 0x0100ULL, fmap.data(), fmap.size());
    ddr.write(bases[0] + 0x0000ULL, w_frac.data(), w_frac.size());
    ddr.write(bases[6] + 0x0000ULL, lut_silu.data(), 256);

    // Reference computation
    auto a_im2 = im2col_ref(fmap, 4, 4, 4, 2, 2, 1, 1, 1, 1, 0, 0, 4, 0, 0, 0, 16, 0, 4, 0, true, 0x00u, 0);
    std::vector<uint8_t> exp_u8(16 * 16, 0);
    std::vector<uint16_t> exp_fp16(16 * 16, 0);
    std::vector<uint8_t> exp_sfu(16 * 32, 0);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < 16; ++k) {
                acc += static_cast<int8_t>(a_im2[m * 32 + k]) * static_cast<int32_t>(w_mat[k * 16 + n]);
            }
            int64_t q = shift_round_ref(static_cast<int64_t>(acc) * 1LL, 2, 0) + 128LL;
            uint8_t u8v = static_cast<uint8_t>(std::max<int64_t>(0, std::min<int64_t>(255, q)));
            exp_u8[m * 16 + n] = u8v;
            exp_sfu[m * 32 + n] = lut_silu[u8v];
            exp_fp16[m * 16 + n] = int_to_fp16_ref(acc, 0, false);  // scale=1.0, zp=0, act=NONE
        }
    }
    // Bilinear 4x4 -> 2x2 (scale=0.5 = 0x3800) on exp_sfu (c_lines=1, 16 lines)
    auto exp_rsz = resize_ref(exp_sfu, 4, 4, 2, 2, 0, 0, 1, 0x3800, 0x3800, 1, 0, 0, NPU_DTYPE_UINT8);

    std::vector<uint64_t> prog_v09 = {
        enc_cfg(CSR_TMA_LD_STRIDE, (0x0100ULL << 16) | 0ULL),
        enc_cfg(CSR_TMA_LD_SHAPE, 0x00ULL),
        enc_cfg(CSR_IM2COL_FMAP, (static_cast<uint64_t>(NPU_DTYPE_INT8) << 42) | (4ULL << 28) | (4ULL << 14) | 4ULL),
        enc_cfg(CSR_IM2COL_KERNEL, (1ULL << 28) | (1ULL << 24)),
        enc_cfg(CSR_IM2COL_TILE, (4ULL << 37) | (15ULL << 8) | 3ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_IM2COL, (1u << 3) | 1u, 0x0000, 0, 0),
        enc_cfg(CSR_TMA_LD_SHAPE, (2ULL << 32) | (128ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0),
        enc_cfg(CSR_TMA_LD_SHAPE, (8ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_LD_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 6, 0xE000, 0, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 0, 0, 0),

        enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 2ULL),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1u << 0, 0, 0),
        enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8, NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 1u << 1, 0, 0),

        enc_cfg(CSR_QUANT_0, (2ULL << 32) | (1ULL << 16) | 128ULL),
        enc_cfg(CSR_POSTOP_0, (255ULL << 16) | 0ULL),
        enc_cfg(CSR_PPU_ATTR, (1ULL << 16)),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 1u << 1, 0, 0),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_UINT8, 0x1000, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc_cfg(CSR_QUANT_1, (1ULL << 42) | (0x3C00ULL << 16) | 0x0000ULL),
        enc_cfg(CSR_PPU_ATTR, (0ULL << 16) | 1ULL),
        enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_FP16, 0x1040, NPU_ADDR_ACC_BANK0_BASE, 0),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 1u << 2, 0, 0),

        // VEC_SFU on UINT8 PPU output (16 rows x 16 elems, stride=1) -> L1 0x1080
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 1u << 2, 0, 0),
        enc_cfg(CSR_VEC_SHAPE, (16ULL << 32) | (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_VEC_EXT, NPU_OP_VEC_SFU, NPU_DTYPE_UINT8, 0x1080, 0x1000, 8),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 1u << 3, 0, 0),

        // TMA_RESIZE Bilinear 4x4 -> 2x2 (scale=0.5) on 0x1080 -> 0x1100
        enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, 0x3800, 0x3800),
        enc_cfg(CSR_RESIZE_SHAPE, (4ULL << 36) | (4ULL << 24) | (2ULL << 12) | 2ULL),
        enc_cfg(CSR_RESIZE_CTRL, (1ULL << 12)),
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_LD, 1u << 3, 0, 0),
        enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_RESIZE, (1u << 4) | NPU_DTYPE_UINT8, 0x1100, 0x1080, 0xF004),
        enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1u << 4, 0, 0),

        // Store UINT8 PPU, FP16 PPU, and RESIZE outputs to DDR
        enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1u << 4, 0, 0),
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0000, 0x1000),
        enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (32ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (32ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0200, 0x1040),
        enc_cfg(CSR_TMA_ST_SHAPE, (4ULL << 32) | (16ULL << 16)),
        enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL),
        enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0500, 0x1100),
        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x9601, 0, 0),
    };
    npu_sim_set_axi_profile(sim, seed, max_stall, 0);
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;
    bool ok = run_prog(sim, ddr, 0x00018009C000ULL, prog_v09, bases, &irq, &comp, &cyc, 500000);
    CHECK_TRUE(ok && irq == NPU_IRQ_BIT_ALL_DONE, "TC-DV-V09 chained vision pipeline completed");
    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "TC-DV-V09 0 AXI viol");

    std::vector<uint8_t> got_u8(256, 0), got_rsz(4 * 16, 0);
    std::vector<uint16_t> got_fp(256, 0);
    ddr.read(bases[5] + 0x0000ULL, got_u8.data(), 256);
    ddr.read(bases[5] + 0x0200ULL, reinterpret_cast<uint8_t *>(got_fp.data()), 512);
    ddr.read(bases[5] + 0x0500ULL, got_rsz.data(), 64);
    CHECK_TRUE(got_u8 == exp_u8, "TC-DV-V09 PPU UINT8 0-ULP");
    CHECK_TRUE(got_fp == exp_fp16, "TC-DV-V09 PPU FP16 0-ULP");
    for (int p = 0; p < 4; ++p) {
        CHECK_TRUE(std::memcmp(got_rsz.data() + p * 16, exp_rsz.data() + p * 32, 16) == 0,
                   "TC-DV-V09 SFU->RESIZE 0-ULP");
    }
    std::printf("  [PASS] TC-DV-V09 (CAP_MASK=0x21 & Vision Chain): IM2COL->MXU->PPU(U8/FP16)->LUT+SFU->RESIZE 0-ULP\n");
    return 0;
}

int test_mod9_phase2a2_vision(void *sim, SparseDdr &ddr, uint32_t seed, uint32_t max_stall) {
    if (test_dv_v01_v02_tma_im2col(sim, ddr, seed, max_stall) != 0) return 1;
    if (test_dv_v03_v04_tma_resize_m1_rr(sim, ddr, seed, max_stall) != 0) return 1;
    if (test_dv_v05_lut_sram_snoop_sfu(sim, ddr, seed, max_stall) != 0) return 1;
    if (test_dv_v06_vec_uint8_fma_cast(sim, ddr) != 0) return 1;
    if (test_dv_v07_ppu_uint8_fp16(sim, ddr) != 0) return 1;
    if (test_dv_v08_drain_im2col_resize_lut(sim, ddr, seed, max_stall) != 0) return 1;
    if (test_dv_v09_cap_and_vision_chain(sim, ddr, seed, max_stall) != 0) return 1;
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    const char *cfg = (argc > 1) ? argv[1] : "seed=42,max_stall=4,axi_check=1";
    std::string cfg_s(cfg);
    bool wdt_mode = (cfg_s.find("wdt_mode=1") != std::string::npos);
    bool cdc_stress = (cfg_s.find("cdc_stress=1") != std::string::npos);
    bool mxu_only = (cfg_s.find("mxu_only=1") != std::string::npos);
    bool vision_only = (cfg_s.find("vision_only=1") != std::string::npos);
    uint32_t seed = 42, max_stall = 4;
    auto parse_u32 = [&](const char *key, uint32_t def) -> uint32_t {
        std::string pat = std::string(key) + "=";
        size_t p = cfg_s.find(pat);
        if (p == std::string::npos) return def;
        return static_cast<uint32_t>(std::strtoul(cfg_s.c_str() + p + pat.size(), nullptr, 0));
    };
    seed = parse_u32("seed", 42);
    max_stall = parse_u32("max_stall", 4);

    auto make_fresh_sim = [&](const char *sim_cfg, SparseDdr &d) -> void * {
        void *s = nullptr;
        if (npu_sim_create(sim_cfg, &s) != 0) return nullptr;
        if (npu_sim_register_mem_cbs(s, &d, ddr_rd_cb, ddr_wr_cb) != 0) {
            npu_sim_destroy(s);
            return nullptr;
        }
        return s;
    };

    SparseDdr ddr;
    void *sim = make_fresh_sim(cfg, ddr);
    if (!sim) {
        std::fprintf(stderr, "FAIL: npu_sim_create\n");
        return 1;
    }

    int fail_cnt = 0;
    uint32_t total_axi_viol = 0;
    if (wdt_mode) {
        if (test_mod1_global_csu(sim, ddr, /*wdt_mode=*/true) != 0) fail_cnt++;
    } else if (mxu_only) {
        if (test_mod5_mxu_acc(sim, ddr) != 0) fail_cnt++;
    } else if (vision_only) {
        if (test_dv_v09_cap_and_vision_chain(sim, ddr, seed, max_stall) != 0) fail_cnt++;
    } else {
        if (cdc_stress) {
            if (test_cdc_async_stress(sim, ddr, seed, max_stall) != 0) fail_cnt++;
        }
        // Run Modules 2, 3, 5, 6, 7, 9 first on primary handle (collects full coverage cleanly),
        // then Module 4 and Module 1 (recreating handle if a bus-deadlock RTL bug triggers).
        if (test_mod2_core_frontend(sim, ddr) != 0) fail_cnt++;
        if (test_mod3_l1_xbar(sim, ddr) != 0) fail_cnt++;
        if (test_mod5_mxu_acc(sim, ddr) != 0) fail_cnt++;
        if (test_mod6_ppu(sim, ddr) != 0) fail_cnt++;
        if (test_mod7_vector_alu(sim, ddr) != 0) fail_cnt++;
        if (test_mod9_phase2a2_vision(sim, ddr, seed, max_stall) != 0) fail_cnt++;

        // Module 4 (TMA): if TMA-04b hits BUG-RTL-02, handle's AXI bus is wedged;
        // destroy primary handle (flushing coverage!) and create a fresh one for Module 1.
        int m4_rc = test_mod4_tma(sim, ddr, seed, max_stall);
        total_axi_viol += npu_sim_get_axi_violations(sim);
        if (m4_rc != 0) {
            fail_cnt++;
            npu_sim_destroy(sim);
            // Strip cov= on fallback handle so we don't overwrite primary coverage .dat
            std::string cfg_nocov;
            size_t pos = 0;
            while (pos < cfg_s.size()) {
                size_t comma = cfg_s.find(',', pos);
                if (comma == std::string::npos) comma = cfg_s.size();
                std::string kv = cfg_s.substr(pos, comma - pos);
                if (kv.rfind("cov=", 0) != 0) {
                    if (!cfg_nocov.empty()) cfg_nocov += ",";
                    cfg_nocov += kv;
                }
                pos = comma + 1;
            }
            sim = make_fresh_sim(cfg_nocov.c_str(), ddr);
            if (!sim) return 1;
        }

        if (test_mod1_global_csu(sim, ddr, /*wdt_mode=*/false) != 0) fail_cnt++;
    }

    total_axi_viol += npu_sim_get_axi_violations(sim);
    if (total_axi_viol != 0) {
        std::fprintf(stderr, "FAIL: AXI4 Protocol Checker reported %u violations\n", total_axi_viol);
        fail_cnt++;
    }
    npu_sim_destroy(sim);
    if (fail_cnt == 0) {
        std::printf("[PASS] L1 7-Module Boundary UT Suite (%s): 0 AXI violations.\n", cfg);
        return 0;
    }
    std::fprintf(stderr, "[SUMMARY] L1 7-Module UT Suite (%s): %d module(s) failed (see RTL bug diagnostics above).\n",
                 cfg, fail_cnt);
    return 1;
}
