/* Pure C++ Verilator L1 Unit Test Suite for all 7 NPU modules via npu_top (#23 P0-2).
 * Covers TC-HW-CSU, TC-HW-FE, TC-HW-TMA, TC-HW-MXU, TC-HW-PPU, TC-HW-VEC, TC-HW-L1.
 * Compile with -Isw/runtime/hal -Isw/runtime/include -Iverif/ut/common + Verilator Vnpu_top.
 */
#include "npu_sim_bridge.h"
#include "npu_isa_v1.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

namespace {

struct SparseDdr {
    std::map<uint64_t, std::vector<uint8_t>> pages;
    uint64_t slverr_addr = 0;

    int read(uint64_t paddr, uint8_t *dst, size_t len) {
        if (slverr_addr != 0 && paddr <= slverr_addr && slverr_addr < paddr + len) {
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
        if (slverr_addr != 0 && paddr <= slverr_addr && slverr_addr < paddr + len) {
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

bool run_prog(void *sim, SparseDdr &ddr, uint64_t cmd_addr, const std::vector<uint64_t> &prog,
              const uint64_t ext_bases[8], uint32_t *out_irq, uint32_t *out_comp,
              uint64_t *out_cycles, uint64_t max_cyc = 200000) {
    std::vector<uint8_t> bytes(prog.size() * 8);
    for (size_t i = 0; i < prog.size(); ++i) {
        std::memcpy(bytes.data() + i * 8, &prog[i], 8);
    }
    ddr.write(cmd_addr, bytes.data(), bytes.size());

    // Clear stale IRQ & enable all 7 IRQ bits
    uint32_t stale = 0;
    npu_sim_mmio_read32(sim, CSU_IRQ_STATUS, &stale);
    if (stale) npu_sim_mmio_write32(sim, CSU_IRQ_STATUS, stale);
    npu_sim_mmio_write32(sim, CSU_IRQ_ENABLE, 0x7Fu);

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

void soft_reset_global(void *sim) {
    npu_sim_mmio_write32(sim, CSU_SOFT_RESET, 0x80000000u);
    for (int i = 0; i < 200; ++i) {
        uint32_t st = 0;
        npu_sim_mmio_read32(sim, CSU_CORE0_BASE + CSU_CORE_STATUS_OFF, &st);
        if (((st >> 30) & 3u) == 0u) return;
        npu_sim_step_cycles(sim, 4);
    }
    std::fprintf(stderr, "FAIL: CSU_SOFT_RESET did not return to IDLE\n");
    std::exit(1);
}

#define CHECK_EQ(a, b, msg)                                                                  \
    do {                                                                                     \
        if ((a) != (b)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s]: got 0x%llx expected 0x%llx\n", (msg),           \
                         (unsigned long long)(a), (unsigned long long)(b));                  \
            return 1;                                                                        \
        }                                                                                    \
    } while (0)

}  // namespace

int main(int argc, char **argv) {
    const char *cfg = (argc > 1) ? argv[1] : "seed=42,max_stall=4,axi_check=1";
    void *sim = nullptr;
    if (npu_sim_create(cfg, &sim) != 0) {
        std::fprintf(stderr, "FAIL: npu_sim_create\n");
        return 1;
    }
    SparseDdr ddr;
    if (npu_sim_register_mem_cbs(sim, &ddr, ddr_rd_cb, ddr_wr_cb) != 0) {
        std::fprintf(stderr, "FAIL: npu_sim_register_mem_cbs\n");
        return 1;
    }

    // 1. TC-HW-CSU-01..02: Identity RO regs & 48-bit EXT_BASE >4GB
    uint32_t v = 0;
    npu_sim_mmio_read32(sim, CSU_ISA_VER, &v);
    CHECK_EQ(v, 0x01010000u, "TC-HW-CSU-01 ISA_VER");
    npu_sim_mmio_read32(sim, CSU_CAP_MASK_LO, &v);
    CHECK_EQ(v, 0x00000001u, "TC-HW-CSU-01 CAP_MASK_LO");
    npu_sim_mmio_read32(sim, CSU_SKU_GEOM, &v);
    CHECK_EQ(v, 0x10400448u, "TC-HW-CSU-01 SKU_GEOM");
    npu_sim_mmio_write32(sim, CSU_ISA_VER, 0xDEADBEEFu);
    npu_sim_mmio_read32(sim, CSU_ISA_VER, &v);
    CHECK_EQ(v, 0x01010000u, "TC-HW-CSU-01 RO protect");

    // 2. TC-HW-CSU-04 / TC-HW-FE-01: NOP + HALT @ >4GB cmd_addr
    uint64_t bases[8] = {0x000100000000ULL, 0, 0, 0, 0x000200000000ULL, 0x000300000000ULL, 0, 0};
    uint32_t irq = 0, comp = 0;
    uint64_t cyc = 0;
    bool ok = run_prog(sim, ddr, 0x000180000000ULL,
                       {enc(NPU_CLASS_SYS, NPU_OP_NOP, 0, 0, 0, 0),
                        enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x1234, 0, 0)},
                       bases, &irq, &comp, &cyc);
    CHECK_EQ(ok, true, "TC-HW-CSU-04 HALT irq");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TC-HW-CSU-04 ALL_DONE");
    CHECK_EQ(comp, 0x1234u, "TC-HW-CSU-04 COMP_CODE");

    // 3. TC-HW-FE-01/02: Illegal CFG_SETI G0 & shift_amt>47 -> ILLEGAL_INSN + soft reset
    ok = run_prog(sim, ddr, 0x000180001000ULL,
                  {enc_cfg(CSR_EXT_BASE_0, 0), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)},
                  bases, &irq, &comp, &cyc);
    CHECK_EQ(ok, true, "TC-HW-FE-02 G0 trap");
    CHECK_EQ(irq, NPU_IRQ_BIT_ILLEGAL_INSN, "TC-HW-FE-02 ILLEGAL_INSN");
    soft_reset_global(sim);

    ok = run_prog(sim, ddr, 0x000180001100ULL,
                  {enc_cfg(CSR_QUANT_0, 48ULL << 32), enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0)},
                  bases, &irq, &comp, &cyc);
    CHECK_EQ(ok, true, "TC-HW-FE-02 shift>47 trap");
    CHECK_EQ(irq, NPU_IRQ_BIT_ILLEGAL_INSN, "TC-HW-FE-02 shift>47 ILLEGAL_INSN");
    soft_reset_global(sim);

    // 4. TC-HW-TMA-01/02/04 + TC-HW-L1-03: 4KB boundary crossing + L1 OOB
    const uint64_t unaligned_4k = 0x000200000FE0ULL; // crosses 4KB boundary (0x1000) with 64B!
    std::vector<uint8_t> pat(64);
    for (int i = 0; i < 64; ++i) pat[i] = static_cast<uint8_t>(i * 3 + 7);
    ddr.write(unaligned_4k, pat.data(), 64);

    ok = run_prog(sim, ddr, 0x000180002000ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (64ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (64ULL << 16) | 2ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x0FE0),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 1, 0, 0),
                      enc_cfg(CSR_TMA_ST_SHAPE, (1ULL << 32) | (64ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (64ULL << 16) | 2ULL),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x0FE0, 0x0000),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x55, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_EQ(ok, true, "TC-HW-TMA-02 4KB split");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TC-HW-TMA-02 ALL_DONE");
    std::vector<uint8_t> got(64, 0);
    ddr.read(0x000300000FE0ULL, got.data(), 64);
    if (got != pat) {
        std::fprintf(stderr, "FAIL [TC-HW-TMA-02]: 4KB split data mismatch\n");
        return 1;
    }

    // L1 OOB trap (line 0x2000 >= 8192)
    ok = run_prog(sim, ddr, 0x000180002100ULL,
                  {
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (32ULL << 16)),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x2000, 0, 0),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_EQ(ok, true, "TC-HW-TMA-04 L1_OOB");
    CHECK_EQ(irq, NPU_IRQ_BIT_L1_OOB, "TC-HW-TMA-04 IRQ_L1_OOB");
    soft_reset_global(sim);

    // 5. TC-HW-MXU-01 + TC-HW-PPU-01/02 + TC-HW-VEC-01: 16x8 x 8x16 GEMM + PPU + VEC_ADD
    std::vector<uint8_t> a_in(16 * 8), b_frac(8 * 16);
    for (int m = 0; m < 16; ++m)
        for (int k = 0; k < 8; ++k) a_in[m * 8 + k] = static_cast<uint8_t>((m + k) % 7 - 3);
    for (int k = 0; k < 8; ++k)
        for (int n = 0; n < 16; ++n) b_frac[k * 16 + n] = static_cast<uint8_t>((k * 2 - n) % 5 + 1);
    ddr.write(bases[4] + 0x2000, a_in.data(), a_in.size());
    ddr.write(bases[0] + 0x2000, b_frac.data(), b_frac.size());

    ok = run_prog(sim, ddr, 0x000180003000ULL,
                  {
                      // Load A (16 rows x 8B, stride 1 line) -> BG0 0x0000
                      enc_cfg(CSR_TMA_LD_SHAPE, (16ULL << 32) | (8ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (8ULL << 16) | 1ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 4, 0x0000, 0, 0x2000),
                      // Load B (1 block x 128B, stride 4 lines) -> BG1 0x0800
                      enc_cfg(CSR_TMA_LD_SHAPE, (1ULL << 32) | (128ULL << 16)),
                      enc_cfg(CSR_TMA_LD_STRIDE, (128ULL << 16) | 4ULL),
                      enc(NPU_CLASS_TMA_LD, NPU_OP_TMA_LOAD_2D, 0, 0x0800, 0, 0x2000),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_TMA_LD, 1, 0, 0),
                      // MXU_GEMM 1x1x1 -> ACC0
                      enc_cfg(CSR_MXU_SHAPE, (1ULL << 28) | (1ULL << 14) | 1ULL),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_MXU, 1, 0, 0),
                      enc(NPU_CLASS_MXU, NPU_OP_MXU_GEMM, (1u << 5) | NPU_DTYPE_INT8,
                          NPU_ADDR_ACC_BANK0_BASE, 0x0000, 0x0800),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_MXU, 2, 0, 0),
                      // PPU_STORE: scale=1, shift=0, zp=0, act=RELU -> BG2 0x1000
                      enc_cfg(CSR_QUANT_0, (1ULL << 16)),
                      enc_cfg(CSR_POSTOP_0, (1ULL << 32) | (127ULL << 16) | 0xFF80ULL),
                      enc_cfg(CSR_PPU_ATTR, 0),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_PPU, 2, 0, 0),
                      enc(NPU_CLASS_PPU, NPU_OP_PPU_STORE, NPU_DTYPE_INT8, 0x1000,
                          NPU_ADDR_ACC_BANK0_BASE, 0),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_PPU, 4, 0, 0),
                      // VEC_ADD(BG2 0x1000 + S4(3) -> BG2 0x1020), sat_en=1, row_stride_lines=0
                      enc(NPU_CLASS_CFG, NPU_OP_MOVI, 0, 0xF004, 0, 3),
                      enc_cfg(CSR_VEC_SHAPE, (16ULL << 32) | (16ULL << 16) | 0ULL),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_VEC, 4, 0, 0),
                      enc(NPU_CLASS_VEC, NPU_OP_VEC_ADD, (1u << 5) | (1u << 4) | NPU_DTYPE_INT8,
                          0x1020, 0x1000, 0xF004),
                      enc(NPU_CLASS_SYS, NPU_OP_SET_EVENT, NPU_PIPE_VEC, 8, 0, 0),
                      // TMA_STORE_2D -> bases[5] + 0x2000
                      enc_cfg(CSR_TMA_ST_SHAPE, (16ULL << 32) | (16ULL << 16)),
                      enc_cfg(CSR_TMA_ST_STRIDE, (16ULL << 16) | 1ULL),
                      enc(NPU_CLASS_SYS, NPU_OP_WAIT_EVENT, (1u << 3) | NPU_PIPE_TMA_ST, 8, 0, 0),
                      enc(NPU_CLASS_TMA_ST, NPU_OP_TMA_STORE_2D, 5, 0, 0x2000, 0x1020),
                      enc(NPU_CLASS_SYS, NPU_OP_HALT, 1, 0x99, 0, 0),
                  },
                  bases, &irq, &comp, &cyc);
    CHECK_EQ(ok, true, "TC-HW-MXU/PPU/VEC smoke");
    CHECK_EQ(irq, NPU_IRQ_BIT_ALL_DONE, "TC-HW-MXU/PPU/VEC ALL_DONE");
    std::vector<uint8_t> out_y(256, 0);
    ddr.read(bases[5] + 0x2000, out_y.data(), 256);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int acc = 0;
            for (int k = 0; k < 8; ++k) {
                acc += static_cast<int8_t>(a_in[m * 8 + k]) *
                       static_cast<int8_t>(b_frac[k * 16 + n]);
            }
            if (acc < 0) acc = 0;
            if (acc > 127) acc = 127;
            int exp = acc + 3;
            if (exp > 127) exp = 127;
            int got_v = static_cast<int8_t>(out_y[m * 16 + n]);
            if (got_v != exp) {
                std::fprintf(stderr, "FAIL [TC-HW-MXU/PPU/VEC] (%d,%d): got=%d exp=%d\n",
                             m, n, got_v, exp);
                return 1;
            }
        }
    }

    CHECK_EQ(npu_sim_get_axi_violations(sim), 0u, "AXI4 Protocol Checker 0 violations");
    npu_sim_destroy(sim);
    std::printf("[PASS] L1 Verilator UT suite (%s): 0 AXI violations, all 7 modules verified.\n", cfg);
    return 0;
}
