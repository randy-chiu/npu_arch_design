/* sw/runtime/hal/csu_mmio_helper.c — Shared Global CSU MMIO, IRQ RW1C & Soft-Reset Engine
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md, arch/specs/npu_isa_v1.md
 * Sections: §2.3, §4.1, §5, §5.1, §5.2
 * Contracts: sw/runtime/include/npu_hal.h, sw/runtime/include/npu_isa_v1.h
 * Shared by SimBackend (Mac Verilator) and LinuxUioBackend (KV260 ARM64).
 */
#include "npu_hal_internal.h"

#include <string.h>

static bool mmio_ops_valid(const csu_mmio_ops_t *ops) {
    return ops != NULL &&
           ops->mmio_read32 != NULL &&
           ops->mmio_write32 != NULL &&
           ops->wait_irq != NULL &&
           ops->poll_delay != NULL &&
           ops->write_barrier != NULL;
}

npu_status_t csu_helper_query_caps(const csu_mmio_ops_t *ops, void *priv, npu_hw_caps_t *out_caps) {
    if (!mmio_ops_valid(ops) || out_caps == NULL) {
        return NPU_ERR_INVALID_ARG;
    }

    uint32_t isa_ver = 0u;
    uint32_t cap_lo  = 0u;
    uint32_t cap_hi  = 0u;
    uint32_t geom    = 0u;

    npu_status_t rc;
    if ((rc = ops->mmio_read32(priv, CSU_ISA_VER,     &isa_ver)) != NPU_OK) { return rc; }
    if ((rc = ops->mmio_read32(priv, CSU_CAP_MASK_LO, &cap_lo))  != NPU_OK) { return rc; }
    if ((rc = ops->mmio_read32(priv, CSU_CAP_MASK_HI, &cap_hi))  != NPU_OK) { return rc; }
    if ((rc = ops->mmio_read32(priv, CSU_SKU_GEOM,    &geom))    != NPU_OK) { return rc; }

    memset(out_caps, 0, sizeof(*out_caps));
    out_caps->isa_ver   = isa_ver;
    out_caps->cap_mask  = ((uint64_t)cap_hi << 32u) | (uint64_t)cap_lo;
    out_caps->sku_geom  = geom;
    out_caps->num_cores = CSU_GEOM_NUM_CORES(geom);
    out_caps->l1_kb     = CSU_GEOM_L1_KB(geom);
    out_caps->l2_kb     = CSU_GEOM_L2_KB(geom);
    return NPU_OK;
}

npu_status_t csu_helper_init_device(const csu_mmio_ops_t *ops, void *priv, npu_hw_caps_t *out_caps) {
    npu_status_t rc = csu_helper_query_caps(ops, priv, out_caps);
    if (rc != NPU_OK) {
        return rc;
    }
    /* Clear any latched stale IRQ and enable all standard interrupts */
    uint32_t stale = 0u;
    if ((rc = ops->mmio_read32(priv, CSU_IRQ_STATUS, &stale)) != NPU_OK) {
        return rc;
    }
    if (stale != 0u) {
        if ((rc = ops->mmio_write32(priv, CSU_IRQ_STATUS, stale)) != NPU_OK) {
            return rc;
        }
    }
    return ops->mmio_write32(priv, CSU_IRQ_ENABLE, NPU_IRQ_ALL_EN_MASK);
}

npu_status_t csu_helper_soft_reset(const csu_mmio_ops_t *ops, void *priv, uint32_t core_mask) {
    if (!mmio_ops_valid(ops)) {
        return NPU_ERR_INVALID_ARG;
    }

    uint32_t rst_word = 0u;
    if (core_mask == 0u || core_mask == 0xFFFFFFFFu || (core_mask & CSU_SOFT_RESET_GLOBAL) != 0u) {
        rst_word = CSU_SOFT_RESET_GLOBAL;
    } else {
        if ((core_mask & ~CSU_SOFT_RESET_CORE_MASK) != 0u) {
            return NPU_ERR_INVALID_ARG;
        }
        rst_word = core_mask & CSU_SOFT_RESET_CORE_MASK;
    }

    npu_status_t rc = ops->mmio_write32(priv, CSU_SOFT_RESET, rst_word);
    if (rc != NPU_OK) {
        return rc;
    }
    ops->write_barrier(priv);

    /* Poll CSU_CORE_STATUS[0] until AXI drain completes and STATE == IDLE (0).
     * Per Red-Team P0-5, RESET_DRAIN reports non-IDLE (2'b01) until !axi_inflight_any. */
    bool is_idle = false;
    for (uint32_t attempt = 0u; attempt < NPU_RESET_POLL_MAX_ITERS; ++attempt) {
        (void)ops->poll_delay(priv);
        uint32_t st = 0u;
        rc = ops->mmio_read32(priv, CSU_CORE0_BASE + CSU_CORE_STATUS_OFF, &st);
        if (rc != NPU_OK) {
            return rc;
        }
        uint32_t state = (st & CSU_CORE_STATE_MASK) >> CSU_CORE_STATE_SHIFT;
        if (state == CSU_CORE_STATE_IDLE) {
            is_idle = true;
            break;
        }
    }
    if (!is_idle) {
        return NPU_ERR_TIMEOUT;
    }

    /* Clear any residual latched IRQ and always re-arm CSU_IRQ_ENABLE (GLOBAL_RST zeroes it) */
    uint32_t rem_irq = 0u;
    if ((rc = ops->mmio_read32(priv, CSU_IRQ_STATUS, &rem_irq)) != NPU_OK) {
        return rc;
    }
    if (rem_irq != 0u) {
        if ((rc = ops->mmio_write32(priv, CSU_IRQ_STATUS, rem_irq)) != NPU_OK) {
            return rc;
        }
    }
    return ops->mmio_write32(priv, CSU_IRQ_ENABLE, NPU_IRQ_ALL_EN_MASK);
}

npu_status_t csu_helper_submit_and_wait(const csu_mmio_ops_t *ops, void *priv,
                                        const npu_hw_caps_t *caps,
                                        const npu_job_desc_t *job,
                                        npu_job_result_t *out_res) {
    if (!mmio_ops_valid(ops) || caps == NULL || job == NULL || out_res == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));

    /* 0. Defense-in-depth baseline capability assertion before any MMIO / Doorbell write (§2.3) */
    if ((caps->cap_mask & NPU_CAP_BIT_INT8) == 0ULL) {
        return NPU_ERR_CAP_MISMATCH;
    }

    /* 1. Strict argument, 48-bit address, 64B alignment & 8B instruction length checks */
    uint32_t valid_core_mask = (caps->num_cores >= 32u) ? 0xFFFFFFFFu : ((1u << caps->num_cores) - 1u);
    if (job->core_mask == 0u || (job->core_mask & ~valid_core_mask) != 0u) {
        return NPU_ERR_INVALID_ARG;
    }
    if (job->cmd_len_bytes == 0u || (job->cmd_len_bytes & 7u) != 0u) {
        return NPU_ERR_INVALID_ARG;
    }
    if ((job->cmd_paddr & (NPU_DMA_MIN_ALIGN - 1u)) != 0ULL ||
        !npu_paddr_range_valid(job->cmd_paddr, (uint64_t)job->cmd_len_bytes)) {
        return NPU_ERR_INVALID_ARG;
    }
    for (uint32_t k = 0u; k < NPU_EXT_BASE_SLOTS; ++k) {
        uint64_t b = job->ext_base[k];
        if (b != 0ULL) {
            if ((b & (NPU_DMA_MIN_ALIGN - 1u)) != 0ULL || b >= NPU_DMA_ADDR_LIMIT) {
                return NPU_ERR_INVALID_ARG;
            }
        }
    }

    npu_status_t rc;

    /* 2. Program 8x 48-bit external base registers (CSU_EXT_BASE0_LO..HI + 8*k) */
    for (uint32_t k = 0u; k < NPU_EXT_BASE_SLOTS; ++k) {
        uint32_t off = CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE;
        uint32_t lo  = (uint32_t)(job->ext_base[k] & 0xFFFFFFFFULL);
        uint32_t hi  = (uint32_t)((job->ext_base[k] >> 32u) & 0xFFFFULL);
        if ((rc = ops->mmio_write32(priv, off,      lo)) != NPU_OK) { return rc; }
        if ((rc = ops->mmio_write32(priv, off + 4u, hi)) != NPU_OK) { return rc; }
    }

    /* 3. Program Core 0 command stream base & byte length */
    const uint32_t c0 = CSU_CORE0_BASE;
    if ((rc = ops->mmio_write32(priv, c0 + CSU_CORE_CMD_BASE_LO_OFF,
                                (uint32_t)(job->cmd_paddr & 0xFFFFFFFFULL))) != NPU_OK) { return rc; }
    if ((rc = ops->mmio_write32(priv, c0 + CSU_CORE_CMD_BASE_HI_OFF,
                                (uint32_t)((job->cmd_paddr >> 32u) & 0xFFFFULL))) != NPU_OK) { return rc; }
    if ((rc = ops->mmio_write32(priv, c0 + CSU_CORE_CMD_LEN_OFF, job->cmd_len_bytes)) != NPU_OK) {
        return rc;
    }

    /* 4. Defensive stale IRQ clear, enable interrupts, and arm host UIO IRQ BEFORE doorbell */
    uint32_t stale_irq = 0u;
    if ((rc = ops->mmio_read32(priv, CSU_IRQ_STATUS, &stale_irq)) != NPU_OK) { return rc; }
    if (stale_irq != 0u) {
        if ((rc = ops->mmio_write32(priv, CSU_IRQ_STATUS, stale_irq)) != NPU_OK) { return rc; }
    }
    if ((rc = ops->mmio_write32(priv, CSU_IRQ_ENABLE, NPU_IRQ_ALL_EN_MASK)) != NPU_OK) { return rc; }
    if (ops->arm_irq != NULL) {
        if ((rc = ops->arm_irq(priv)) != NPU_OK) { return rc; }
    }

    /* 5. Memory write barrier (ARM64 dsb sy / seq_cst) + ring Doorbell */
    ops->write_barrier(priv);
    if ((rc = ops->mmio_write32(priv, c0 + CSU_CORE_DOORBELL_OFF, 1u)) != NPU_OK) {
        return rc;
    }

    /* 6. Wait for IRQ or timeout */
    uint32_t eff_timeout = (job->timeout_ms > 0u) ? job->timeout_ms : NPU_DEFAULT_TIMEOUT_MS;
    npu_status_t wait_rc = ops->wait_irq(priv, eff_timeout);

    /* 7. Snapshot full CSU status, fault_pc, completion code & PMU counters BEFORE RW1C / reset */
    uint32_t irq_st  = 0u;
    uint32_t core_st = 0u;
    uint32_t comp    = 0u;
    uint32_t cyc_lo  = 0u;
    uint32_t cyc_hi  = 0u;

    (void)ops->mmio_read32(priv, CSU_IRQ_STATUS, &irq_st);
    (void)ops->mmio_read32(priv, c0 + CSU_CORE_STATUS_OFF, &core_st);
    (void)ops->mmio_read32(priv, c0 + CSU_CORE_COMP_CODE_OFF, &comp);
    (void)ops->mmio_read32(priv, CSU_PERF_CYCLE_LO, &cyc_lo);
    (void)ops->mmio_read32(priv, CSU_PERF_CYCLE_HI, &cyc_hi);

    out_res->total_cycles = ((uint64_t)cyc_hi << 32u) | (uint64_t)cyc_lo;
    for (uint32_t p = 0u; p < 5u; ++p) {
        uint32_t busy = 0u;
        (void)ops->mmio_read32(priv, CSU_PERF_PIPE_BUSY0 + p * CSU_PERF_PIPE_BUSY_STRIDE, &busy);
        out_res->pipe_busy[p] = busy;
    }
    out_res->irq_status = irq_st;
    out_res->comp_code  = comp & 0xFFFFu;
    out_res->fault_pc   = core_st & CSU_CORE_CUR_PC_MASK;

    /* 8. Single-owner RW1C clear (write back ONLY the exact latched bits read above) + barrier */
    if (irq_st != 0u) {
        (void)ops->mmio_write32(priv, CSU_IRQ_STATUS, irq_st);
        ops->write_barrier(priv);
    }

    /* 9. Status classification & automatic recovery on timeout or hardware fault */
    if (wait_rc == NPU_ERR_TIMEOUT) {
        (void)csu_helper_soft_reset(ops, priv, job->core_mask);
        return NPU_ERR_TIMEOUT;
    }
    if (wait_rc != NPU_OK) {
        return wait_rc;
    }
    if ((irq_st & NPU_IRQ_FAULT_MASK) != 0u) {
        (void)csu_helper_soft_reset(ops, priv, job->core_mask);
        if ((irq_st & NPU_IRQ_FAULT_MASK) == NPU_IRQ_BIT_WDT_TIMEOUT) {
            return NPU_ERR_TIMEOUT;
        }
        return NPU_ERR_HW_FAULT;
    }
    if ((irq_st & NPU_IRQ_BIT_ALL_DONE) == 0u) {
        return NPU_ERR_IO; /* Spurious interrupt */
    }
    return NPU_OK;
}
