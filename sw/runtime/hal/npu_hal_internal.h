/* sw/runtime/hal/npu_hal_internal.h — Shared Internal HAL Definitions & Global CSU Helper API
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md, arch/specs/npu_isa_v1.md
 * Sections: §1.2, §2.2, §3.2, §4.1, §5, §5.3
 * Contracts: sw/runtime/include/npu_hal.h, sw/runtime/include/npu_isa_v1.h, sw/runtime/include/npu_sku_params.h
 */
#ifndef NPU_HAL_INTERNAL_H
#define NPU_HAL_INTERNAL_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "npu_hal.h"
#include "npu_sku_params.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NPU_DMA_MIN_ALIGN        64u
#define NPU_DMA_ADDR_LIMIT       (1ULL << NPU_EXT_ADDR_BITS) /* 0x0001_0000_0000_0000ULL */
#define NPU_SIM_DEFAULT_BASE     0x000100000000ULL           /* 4 GiB: exercises >32-bit 48b DMA */
#define NPU_DMA_GUARD_BYTES      4096u
#define NPU_DEFAULT_TIMEOUT_MS   5000u
#define NPU_RESET_POLL_MAX_ITERS 10000u
#define NPU_MAX_DMA_REGIONS      256u

/* Global CSU IRQ composite masks derived strictly from frozen npu_isa_v1.h */
#define NPU_IRQ_FAULT_MASK ( \
    NPU_IRQ_BIT_ILLEGAL_INSN   | \
    NPU_IRQ_BIT_L1_OOB         | \
    NPU_IRQ_BIT_AXI_BUS_ERR    | \
    NPU_IRQ_BIT_EVENT_OVF      | \
    NPU_IRQ_BIT_LOOP_STACK_ERR | \
    NPU_IRQ_BIT_WDT_TIMEOUT )

#define NPU_IRQ_ALL_EN_MASK      (NPU_IRQ_BIT_ALL_DONE | NPU_IRQ_FAULT_MASK) /* 0x7Fu */

/* CSU_CORE_STATUS[i] bitfields (arch/specs/npu_isa_v1.md §2.3 & P0-5) */
#define CSU_CORE_STATE_SHIFT     30u
#define CSU_CORE_STATE_MASK      (0x3u << CSU_CORE_STATE_SHIFT)
#define CSU_CORE_STATE_IDLE      0u
#define CSU_CORE_STATE_RUN       1u
#define CSU_CORE_STATE_HALT      2u
#define CSU_CORE_STATE_FAULT     3u
#define CSU_CORE_CUR_PC_MASK     0x3FFFFFFFu

/* CSU_SOFT_RESET bitfields (chip-rtl #14 & P0-1) */
#define CSU_SOFT_RESET_GLOBAL    (1u << 31u)
#define CSU_SOFT_RESET_CORE_MASK 0x0000000Fu

/* CSU_SKU_GEOM decoders (0x1040_0448 for GEN1_4T / KV260_ITER1_K2) */
#define CSU_GEOM_NUM_CORES(g)    (((g) >> 28u) & 0xFu)
#define CSU_GEOM_L1_KB(g)        ((((g) >> 20u) & 0xFFu) * 64u)
#define CSU_GEOM_L2_KB(g)        ((((g) >> 12u) & 0xFFu) * 256u)
#define CSU_GEOM_MXU_CODE(g)     ((g) & 0xFFFu)

typedef enum {
    NPU_BACKEND_PV  = 1,
    NPU_BACKEND_SIM = 2,
    NPU_BACKEND_UIO = 3
} npu_backend_kind_t;

/* Low-level MMIO & wait callbacks consumed by csu_mmio_helper.c */
typedef struct {
    npu_status_t (*mmio_read32)(void *priv, uint32_t offset, uint32_t *out_val);
    npu_status_t (*mmio_write32)(void *priv, uint32_t offset, uint32_t val);
    npu_status_t (*arm_irq)(void *priv);                    /* Optional: UIO interrupt unmask */
    npu_status_t (*wait_irq)(void *priv, uint32_t timeout_ms);
    npu_status_t (*poll_delay)(void *priv);                 /* Step cycles / usleep during drain */
    void         (*write_barrier)(void *priv);              /* ARM64 dsb sy / seq_cst */
} csu_mmio_ops_t;

/* Common header for all opaque npu_hal_ctx implementations.
 * Strict acyclic lock hierarchy:
 *   npu_runtime_ctx.submit_lock -> npu_hal_ctx.hw_lock -> npu_hal_ctx.dma_lock
 * SimBackend DDR callbacks fired during npu_sim_step_until_irq() acquire ONLY dma_lock.
 */
struct npu_hal_ctx {
    npu_backend_kind_t kind;
    pthread_mutex_t    hw_lock;
    pthread_mutex_t    dma_lock;
    npu_hw_caps_t      cached_caps;
    bool               caps_valid;
};

/* Shared 48-bit DMA region metadata (PVBackend & SimBackend) */
typedef struct {
    bool     in_use;
    bool     dev_written;  /* SimBackend strict_cache=1: device wrote DDR since last sync */
    uint64_t handle;
    uint64_t dma_paddr;
    size_t   size_bytes;
    void    *cpu_vaddr;
    void    *dev_shadow;   /* SimBackend strict_cache=1 poisoned shadow */
    uint64_t shm_offset;   /* PVBackend POSIX mmap file offset */
} npu_dma_region_t;

/* Common DMA size/align validator: enforces >=64B power-of-2 align and 64B-rounded size */
static inline npu_status_t npu_dma_validate_alloc(size_t size_bytes, size_t align,
                                                  size_t *out_eff_align, size_t *out_alloc_size) {
    size_t eff_align;
    size_t alloc_size;
    if (size_bytes == 0u || out_eff_align == NULL || out_alloc_size == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    if (align == 0u) {
        eff_align = NPU_DMA_MIN_ALIGN;
    } else {
        if ((align & (align - 1u)) != 0u) {
            return NPU_ERR_INVALID_ARG;
        }
        eff_align = (align < NPU_DMA_MIN_ALIGN) ? NPU_DMA_MIN_ALIGN : align;
    }
    if (size_bytes > (SIZE_MAX - (NPU_DMA_MIN_ALIGN - 1u))) {
        return NPU_ERR_INVALID_ARG;
    }
    alloc_size = (size_bytes + (NPU_DMA_MIN_ALIGN - 1u)) & ~(size_t)(NPU_DMA_MIN_ALIGN - 1u);
    *out_eff_align = eff_align;
    *out_alloc_size = alloc_size;
    return NPU_OK;
}

static inline uint64_t npu_align_up_u64(uint64_t val, uint64_t align) {
    return (val + (align - 1ULL)) & ~(align - 1ULL);
}

static inline bool npu_paddr_range_valid(uint64_t paddr, uint64_t size) {
    if (paddr >= NPU_DMA_ADDR_LIMIT) {
        return false;
    }
    if (paddr > (UINT64_MAX - size)) {
        return false;
    }
    if (size > (NPU_DMA_ADDR_LIMIT - paddr)) {
        return false;
    }
    return true;
}

/* Shared Global CSU helper functions (hal/csu_mmio_helper.c) */
npu_status_t csu_helper_init_device(const csu_mmio_ops_t *ops, void *priv, npu_hw_caps_t *out_caps);
npu_status_t csu_helper_query_caps(const csu_mmio_ops_t *ops, void *priv, npu_hw_caps_t *out_caps);
npu_status_t csu_helper_submit_and_wait(const csu_mmio_ops_t *ops, void *priv,
                                        const npu_hw_caps_t *caps,
                                        const npu_job_desc_t *job,
                                        npu_job_result_t *out_res);
npu_status_t csu_helper_soft_reset(const csu_mmio_ops_t *ops, void *priv, uint32_t core_mask);

/* Portable CMA pool sub-allocator (compiled on all hosts so LinuxUioBackend logic is UT-covered on Mac) */
#define NPU_UIO_MAX_ALLOCS 128u

typedef struct {
    bool     in_use;
    uint64_t handle;
    size_t   offset;
    size_t   size_bytes;
} npu_cma_block_t;

typedef struct {
    uint64_t        pool_paddr;
    size_t          pool_size;
    uint64_t        next_handle;
    npu_cma_block_t blocks[NPU_UIO_MAX_ALLOCS];
} npu_cma_pool_t;

void         npu_cma_pool_init(npu_cma_pool_t *pool, uint64_t pool_paddr, size_t pool_size);
npu_status_t npu_cma_pool_alloc(npu_cma_pool_t *pool, size_t size_bytes, size_t align,
                                size_t *out_offset, size_t *out_alloc_size, uint64_t *out_handle);
bool         npu_cma_pool_free(npu_cma_pool_t *pool, uint64_t handle);

/* Polymorphic HAL vtable singletons */
extern const npu_hal_ops_t npu_hal_pv_ops;
extern const npu_hal_ops_t npu_hal_sim_ops;
extern const npu_hal_ops_t npu_hal_uio_ops;

/* SimBackend optional DV diagnostic helpers (no-op / 0 if ctx is not SimBackend) */
void     npu_sim_backend_set_axi_profile(npu_hal_ctx_t *ctx, uint32_t seed,
                                         uint32_t max_stall_cyc, uint64_t fault_addr_or_0);
uint32_t npu_sim_backend_get_axi_violations(npu_hal_ctx_t *ctx);

/* Helper allowing E2E harnesses to allocate I/O DMA buffers on a runtime context's HAL instance */
npu_hal_ctx_t *npu_runtime_get_hal_ctx(npu_runtime_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* NPU_HAL_INTERNAL_H */
