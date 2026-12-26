/* sw/runtime/tests/mock_sim_bridge.cpp — Behavioral Mock of npu_sim_bridge.h for Wave 2A/4 Self-Tests
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §2.3, §4.2, §5.2, §5.3, §8.1
 * Contracts: sw/runtime/hal/npu_sim_bridge.h, sw/runtime/include/npu_isa_v1.h
 * Simulates Global CSU MMIO registers, 48-bit DMA callbacks, RESET_DRAIN -> RUN -> IDLE FSM,
 * PMU counters, fault injection, and timeout behavior.
 */
#include "npu_sim_bridge.h"
#include "npu_hal.h"
#include "npu_isa_v1.h"

#include <cstdlib>
#include <cstring>
#include <string>

namespace {

static constexpr uint64_t MOCK_CMD_RUN_MAGIC           = 0xDEADBEEF00000001ULL;
static constexpr uint64_t MOCK_CMD_LUT_MULTI_OUT_MAGIC = 0xDEADBEEF00000021ULL;
static constexpr uint64_t MOCK_CMD_FAULT_BASE          = 0xFA00000000000000ULL;
static constexpr uint64_t MOCK_CMD_HANG_MAGIC          = 0xFA000000000000FFULL;
static constexpr uint64_t MOCK_CMD_OOB_DMA_MAGIC       = 0xFA000000000000EEULL;

struct mock_sim_t {
    uint32_t              phys_k0;
    uint32_t              cap_mask_lo;
    uint32_t              axi_violations;
    uint32_t              seed;
    uint32_t              max_stall;
    uint64_t              fault_addr;

    void                 *mem_ctx;
    npu_sim_ddr_read_fn   rd_fn;
    npu_sim_ddr_write_fn  wr_fn;
    void                 *bresp_ctx;
    npu_sim_bresp_hook_fn bresp_fn;

    /* Global CSU register file */
    uint32_t              irq_status;
    uint32_t              irq_enable;
    uint32_t              core_status;
    uint32_t              comp_code;
    uint32_t              cmd_base_lo;
    uint32_t              cmd_base_hi;
    uint32_t              cmd_len;
    uint32_t              ext_base_lo[8];
    uint32_t              ext_base_hi[8];
    uint64_t              perf_cycle;
    uint32_t              perf_pipe_busy[5];

    /* FSM bookkeeping */
    uint32_t              reset_drain_cycles;
    bool                  job_pending;
    bool                  job_hang;
};

static uint64_t join48(uint32_t lo, uint32_t hi) {
    return (static_cast<uint64_t>(hi & 0xFFFFu) << 32u) | static_cast<uint64_t>(lo);
}

static uint64_t read_le64_buf(const uint8_t *p) {
    uint64_t v = 0ULL;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

static void mock_execute_pending_job(mock_sim_t *s) {
    s->job_pending = false;
    s->job_hang    = false;

    uint64_t cmd_paddr = join48(s->cmd_base_lo, s->cmd_base_hi);
    uint8_t cmd_buf[16];
    std::memset(cmd_buf, 0, sizeof(cmd_buf));
    if (s->rd_fn == nullptr || s->wr_fn == nullptr) {
        s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
        s->core_status = (3u << 30u) | 0u;
        return;
    }

    int rrc = s->rd_fn(s->mem_ctx, cmd_paddr, cmd_buf, (s->cmd_len >= 16u) ? 16u : 8u);
    if (rrc != NPU_SIM_AXI_OKAY) {
        s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
        s->core_status = (3u << 30u) | 0u;
        return;
    }

    uint64_t op = read_le64_buf(cmd_buf);
    if (op == MOCK_CMD_HANG_MAGIC) {
        s->job_hang = true;
        s->core_status = (1u << 30u) | 0x42u;
        return;
    }

    if (op == MOCK_CMD_OOB_DMA_MAGIC) {
        /* Intentionally touch an unmapped 48-bit address (guard gap) to trigger AXI DECERR */
        uint8_t dummy[8];
        int oob_rc = s->rd_fn(s->mem_ctx, cmd_paddr + 0x200ULL, dummy, sizeof(dummy));
        if (oob_rc != NPU_SIM_AXI_OKAY) {
            s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
            s->core_status = (3u << 30u) | 0x07u;
            return;
        }
    }

    if ((op & 0xFFFFFFFFFFFFFF00ULL) == MOCK_CMD_FAULT_BASE) {
        uint32_t bit = static_cast<uint32_t>(op & 0xFFu);
        if (bit >= 1u && bit <= 6u) {
            s->irq_status |= (1u << bit);
            s->core_status = (3u << 30u) | (0x100u + bit);
            s->perf_cycle  = 17ULL;
            return;
        }
    }

    if (op == MOCK_CMD_RUN_MAGIC) {
        uint64_t wgt_paddr  = join48(s->ext_base_lo[0], s->ext_base_hi[0]);
        uint64_t ctrl_paddr = join48(s->ext_base_lo[3], s->ext_base_hi[3]);
        uint64_t in_paddr   = join48(s->ext_base_lo[4], s->ext_base_hi[4]);
        uint64_t out_paddr  = join48(s->ext_base_lo[5], s->ext_base_hi[5]);

        if (s->fault_addr != 0ULL && (in_paddr == s->fault_addr || out_paddr == s->fault_addr)) {
            s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
            s->core_status = (3u << 30u) | 0x19u;
            return;
        }

        uint8_t wgt_byte = 0u;
        if (wgt_paddr != 0ULL) {
            if (s->rd_fn(s->mem_ctx, wgt_paddr, &wgt_byte, 1u) != NPU_SIM_AXI_OKAY) {
                s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
                s->core_status = (3u << 30u) | 0x01u;
                return;
            }
        }

        npu_ctrl_slot_t slot;
        std::memset(&slot, 0, sizeof(slot));
        if (ctrl_paddr != 0ULL) {
            if (s->rd_fn(s->mem_ctx, ctrl_paddr, reinterpret_cast<uint8_t *>(&slot), sizeof(slot)) != NPU_SIM_AXI_OKAY) {
                s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
                s->core_status = (3u << 30u) | 0x02u;
                return;
            }
        }

        uint8_t in_data[64];
        uint8_t out_data[64];
        if (s->rd_fn(s->mem_ctx, in_paddr, in_data, sizeof(in_data)) != NPU_SIM_AXI_OKAY) {
            s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
            s->core_status = (3u << 30u) | 0x03u;
            return;
        }

        for (size_t i = 0u; i < sizeof(out_data); ++i) {
            out_data[i] = static_cast<uint8_t>((in_data[i] + wgt_byte + (slot.seq_pos & 0xFFu)) & 0xFFu);
        }

        if (s->wr_fn(s->mem_ctx, out_paddr, out_data, sizeof(out_data)) != NPU_SIM_AXI_OKAY) {
            s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
            s->core_status = (3u << 30u) | 0x04u;
            return;
        }
        if (s->bresp_fn != nullptr) {
            s->bresp_fn(s->bresp_ctx, out_paddr, out_data, sizeof(out_data));
        }

        s->comp_code         = 0x1234u;
        s->perf_cycle        = (s->phys_k0 == 2u) ? 200ULL : 100ULL;
        s->perf_pipe_busy[0] = 10u;
        s->perf_pipe_busy[1] = 12u;
        s->perf_pipe_busy[2] = (s->phys_k0 == 2u) ? 160u : 40u;
        s->perf_pipe_busy[3] = 16u;
        s->perf_pipe_busy[4] = 4u;
        s->core_status       = (2u << 30u) | 2u; /* HALT */
        s->irq_status       |= NPU_IRQ_BIT_ALL_DONE;
        return;
    }

    if (op == MOCK_CMD_LUT_MULTI_OUT_MAGIC) {
        /* Phase 2A-2 Vision mock: reads 256B LUT from EXT_BASE[6] and 64B input from EXT_BASE[4],
         * writes 192B contiguous 64B-aligned multi-output to EXT_BASE[5]:
         *   [0..127]   64 x uint16_t FP16 (0x8) branch: 0x3C00 | lut[in[i]]
         *   [128..191] 64 x uint8_t  INT8 (0x0) branch: lut[in[i]] */
        if ((s->cap_mask_lo & CAP_IM2COL) == 0u) {
            s->irq_status |= NPU_IRQ_BIT_ILLEGAL_INSN;
            s->core_status = (3u << 30u) | 0x20u;
            return;
        }
        uint64_t in_paddr    = join48(s->ext_base_lo[4], s->ext_base_hi[4]);
        uint64_t out_paddr   = join48(s->ext_base_lo[5], s->ext_base_hi[5]);
        uint64_t const_paddr = join48(s->ext_base_lo[6], s->ext_base_hi[6]);
        if (const_paddr == 0ULL) {
            s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
            s->core_status = (3u << 30u) | 0x06u;
            return;
        }

        uint8_t lut[256];
        uint8_t in_data[64];
        uint8_t out_data[192];
        if (s->rd_fn(s->mem_ctx, const_paddr, lut, sizeof(lut)) != NPU_SIM_AXI_OKAY ||
            s->rd_fn(s->mem_ctx, in_paddr, in_data, sizeof(in_data)) != NPU_SIM_AXI_OKAY) {
            s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
            s->core_status = (3u << 30u) | 0x06u;
            return;
        }
        for (size_t i = 0u; i < 64u; ++i) {
            uint8_t v = lut[in_data[i]];
            uint16_t fp16_bits = static_cast<uint16_t>(0x3C00u | static_cast<uint16_t>(v));
            out_data[i * 2u]      = static_cast<uint8_t>(fp16_bits & 0xFFu);
            out_data[i * 2u + 1u] = static_cast<uint8_t>((fp16_bits >> 8u) & 0xFFu);
            out_data[128u + i]    = v;
        }
        if (s->wr_fn(s->mem_ctx, out_paddr, out_data, sizeof(out_data)) != NPU_SIM_AXI_OKAY) {
            s->irq_status |= NPU_IRQ_BIT_AXI_BUS_ERR;
            s->core_status = (3u << 30u) | 0x05u;
            return;
        }
        if (s->bresp_fn != nullptr) {
            s->bresp_fn(s->bresp_ctx, out_paddr, out_data, sizeof(out_data));
        }

        s->comp_code         = 0x2A02u;
        s->perf_cycle        = (s->phys_k0 == 2u) ? 240ULL : 120ULL;
        s->perf_pipe_busy[0] = 16u;
        s->perf_pipe_busy[1] = 18u;
        s->perf_pipe_busy[2] = (s->phys_k0 == 2u) ? 160u : 40u;
        s->perf_pipe_busy[3] = 24u;
        s->perf_pipe_busy[4] = 32u;
        s->core_status       = (2u << 30u) | 4u; /* HALT */
        s->irq_status       |= NPU_IRQ_BIT_ALL_DONE;
        return;
    }

    s->irq_status |= NPU_IRQ_BIT_ILLEGAL_INSN;
    s->core_status = (3u << 30u) | 0u;
}

} /* anonymous namespace */

extern "C" {

int npu_sim_create(const char *cfg, void **out_h) {
    if (out_h == nullptr) {
        return static_cast<int>(NPU_ERR_INVALID_ARG);
    }
    auto *s = static_cast<mock_sim_t *>(std::calloc(1u, sizeof(mock_sim_t)));
    if (s == nullptr) {
        return static_cast<int>(NPU_ERR_NO_MEM);
    }
    s->phys_k0 = 8u;
    s->cap_mask_lo = 0x00000001u;
    if (cfg != nullptr) {
        if (std::strstr(cfg, "phys_k0=2") != nullptr) {
            s->phys_k0 = 2u;
        }
        const char *cap_tok = std::strstr(cfg, "cap_mask=");
        if (cap_tok != nullptr) {
            s->cap_mask_lo = static_cast<uint32_t>(std::strtoul(cap_tok + 9, nullptr, 0));
        }
    }
    *out_h = s;
    return 0;
}

void npu_sim_destroy(void *h) {
    std::free(h);
}

int npu_sim_register_mem_cbs(void *h, void *user_ctx,
                             npu_sim_ddr_read_fn rd, npu_sim_ddr_write_fn wr) {
    if (h == nullptr || rd == nullptr || wr == nullptr) {
        return static_cast<int>(NPU_ERR_INVALID_ARG);
    }
    auto *s = static_cast<mock_sim_t *>(h);
    s->mem_ctx = user_ctx;
    s->rd_fn   = rd;
    s->wr_fn   = wr;
    return 0;
}

int npu_sim_register_bresp_hook(void *h, void *user_ctx, npu_sim_bresp_hook_fn hook) {
    if (h == nullptr) {
        return static_cast<int>(NPU_ERR_INVALID_ARG);
    }
    auto *s = static_cast<mock_sim_t *>(h);
    s->bresp_ctx = user_ctx;
    s->bresp_fn  = hook;
    return 0;
}

int npu_sim_mmio_write32(void *h, uint32_t offset, uint32_t val) {
    if (h == nullptr || (offset & 3u) != 0u) {
        return static_cast<int>(NPU_ERR_INVALID_ARG);
    }
    auto *s = static_cast<mock_sim_t *>(h);
    if (offset == CSU_IRQ_STATUS) {
        s->irq_status &= ~val; /* RW1C */
        return 0;
    }
    if (offset == CSU_IRQ_ENABLE) {
        s->irq_enable = val;
        return 0;
    }
    if (offset == CSU_SOFT_RESET) {
        /* Model P0-5 RESET_DRAIN -> RUN(1) for 30 cycles before IDLE(0) */
        s->reset_drain_cycles = 30u;
        s->core_status        = (1u << 30u); /* RUN while draining */
        s->job_pending        = false;
        s->job_hang           = false;
        if ((val & (1u << 31u)) != 0u) {
            s->irq_status = 0u;
            s->irq_enable = 0u; /* GLOBAL_RST clears IRQ_ENABLE; driver must re-arm! */
            std::memset(s->ext_base_lo, 0, sizeof(s->ext_base_lo));
            std::memset(s->ext_base_hi, 0, sizeof(s->ext_base_hi));
            s->perf_cycle = 0ULL;
            std::memset(s->perf_pipe_busy, 0, sizeof(s->perf_pipe_busy));
        }
        return 0;
    }
    if (offset == CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF) { s->cmd_base_lo = val; return 0; }
    if (offset == CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF) { s->cmd_base_hi = val & 0xFFFFu; return 0; }
    if (offset == CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF)     { s->cmd_len = val; return 0; }
    if (offset == CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF) {
        if ((val & 1u) != 0u) {
            s->perf_cycle = 0ULL;
            std::memset(s->perf_pipe_busy, 0, sizeof(s->perf_pipe_busy));
            s->core_status = (1u << 30u);
            s->job_pending = true;
        }
        return 0;
    }
    if (offset >= CSU_EXT_BASE0_LO && offset < CSU_EXT_BASE0_LO + 8u * CSU_EXT_BASE_STRIDE) {
        uint32_t rel  = offset - CSU_EXT_BASE0_LO;
        uint32_t slot = rel / CSU_EXT_BASE_STRIDE;
        if ((rel % CSU_EXT_BASE_STRIDE) == 0u) {
            s->ext_base_lo[slot] = val;
        } else {
            s->ext_base_hi[slot] = val & 0xFFFFu;
        }
        return 0;
    }
    return 0;
}

int npu_sim_mmio_read32(void *h, uint32_t offset, uint32_t *out_val) {
    if (h == nullptr || out_val == nullptr || (offset & 3u) != 0u) {
        return static_cast<int>(NPU_ERR_INVALID_ARG);
    }
    auto *s = static_cast<mock_sim_t *>(h);
    if (offset == CSU_ISA_VER)        { *out_val = 0x01010000u; return 0; }
    if (offset == CSU_CAP_MASK_LO)    { *out_val = s->cap_mask_lo; return 0; }
    if (offset == CSU_CAP_MASK_HI)    { *out_val = 0x00000000u; return 0; }
    if (offset == CSU_SKU_GEOM)       { *out_val = 0x10400448u; return 0; }
    if (offset == CSU_IRQ_STATUS)     { *out_val = s->irq_status; return 0; }
    if (offset == CSU_IRQ_ENABLE)     { *out_val = s->irq_enable; return 0; }
    if (offset == CSU_CORE_HALT_MASK) { *out_val = ((s->core_status >> 30u) == 2u) ? 1u : 0u; return 0; }
    if (offset == CSU_CORE0_BASE + CSU_CORE_STATUS_OFF)    { *out_val = s->core_status; return 0; }
    if (offset == CSU_CORE0_BASE + CSU_CORE_COMP_CODE_OFF) { *out_val = s->comp_code; return 0; }
    if (offset == CSU_PERF_CYCLE_LO)  { *out_val = static_cast<uint32_t>(s->perf_cycle & 0xFFFFFFFFULL); return 0; }
    if (offset == CSU_PERF_CYCLE_HI)  { *out_val = static_cast<uint32_t>(s->perf_cycle >> 32u); return 0; }
    if (offset >= CSU_PERF_PIPE_BUSY0 && offset < CSU_PERF_PIPE_BUSY0 + 5u * CSU_PERF_PIPE_BUSY_STRIDE) {
        uint32_t idx = (offset - CSU_PERF_PIPE_BUSY0) / CSU_PERF_PIPE_BUSY_STRIDE;
        *out_val = s->perf_pipe_busy[idx];
        return 0;
    }
    *out_val = 0u;
    return 0;
}

int npu_sim_step_cycles(void *h, uint64_t n_cycles) {
    if (h == nullptr) {
        return static_cast<int>(NPU_ERR_INVALID_ARG);
    }
    auto *s = static_cast<mock_sim_t *>(h);
    if (s->reset_drain_cycles > 0u) {
        if (n_cycles >= s->reset_drain_cycles) {
            s->reset_drain_cycles = 0u;
            s->core_status = 0u; /* IDLE after drain */
        } else {
            s->reset_drain_cycles -= static_cast<uint32_t>(n_cycles);
        }
    }
    return 0;
}

int npu_sim_step_until_irq(void *h, uint64_t max_cycles, int *out_irq, uint64_t *out_cycles) {
    if (h == nullptr || out_irq == nullptr) {
        return static_cast<int>(NPU_ERR_INVALID_ARG);
    }
    auto *s = static_cast<mock_sim_t *>(h);
    if (s->job_pending) {
        mock_execute_pending_job(s);
    }
    if (s->job_hang || (s->irq_status & s->irq_enable) == 0u) {
        *out_irq = 0;
        if (out_cycles != nullptr) { *out_cycles = max_cycles; }
        return static_cast<int>(NPU_ERR_TIMEOUT);
    }
    *out_irq = 1;
    if (out_cycles != nullptr) { *out_cycles = s->perf_cycle; }
    return 0;
}

void npu_sim_set_axi_profile(void *h, uint32_t seed, uint32_t max_stall_cyc, uint64_t fault_addr_or_0) {
    if (h == nullptr) {
        return;
    }
    auto *s = static_cast<mock_sim_t *>(h);
    s->seed       = seed;
    s->max_stall  = max_stall_cyc;
    s->fault_addr = fault_addr_or_0;
}

uint32_t npu_sim_get_axi_violations(void *h) {
    if (h == nullptr) {
        return 0u;
    }
    return static_cast<mock_sim_t *>(h)->axi_violations;
}

} /* extern "C" */
