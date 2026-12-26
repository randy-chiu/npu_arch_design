/* Edge-AI NPU Job-Level HAL & Host Runtime C ABI Contract (Frozen G1/SW-ECO-03/Phase 2A-2 SSOT)
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md, docs/software_design_master.md, arch/specs/npu_isa_v1.md
 * Sections: §1.2, §2.2, §2.3, §3.1, §4.1, §5.1, §5.3, §7.1, §7.3
 * Contracts: sw/runtime/include/npu_isa_v1.h, sw/runtime/include/npu_sku_params.h
 * Authority: docs/software_design_master.md (Ch. 3) & docs/architecture_rationale_4t_20t.md (Ch. 3)
 * Polymorphic Backends: PVBackend (Mac/KV260) | SimBackend (Mac Verilator) | LinuxUioBackend (KV260) | Future DRM
 */
#ifndef NPU_HAL_H
#define NPU_HAL_H

#include <stddef.h>
#include <stdint.h>
#include "npu_isa_v1.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Phase 2A-2 capability mask constants (aligned with 3.3 §2.3 & CSU_CAP_MASK_LO) */
#ifndef CAP_INT8
#define CAP_INT8                (1u << 0u)   /* 0x01u: Baseline INT8 */
#endif
#ifndef CAP_FP16
#define CAP_FP16                (1u << 1u)   /* 0x02u: Full FP16 pipeline (Iter-2B) */
#endif
#ifndef CAP_IM2COL
#define CAP_IM2COL              (1u << 5u)   /* 0x20u: Phase 2A-2 Vision CNN / 256-entry LUT */
#endif
#define NPU_CAP_PHASE2A2_MASK   (NPU_CAP_BIT_INT8 | NPU_CAP_BIT_IM2COL) /* 0x21ULL */

typedef enum {
    NPU_OK                  =  0,
    NPU_ERR_INVALID_ARG     = -1,
    NPU_ERR_NO_MEM          = -2,
    NPU_ERR_CAP_MISMATCH    = -3,
    NPU_ERR_HW_FAULT        = -4,
    NPU_ERR_TIMEOUT         = -5,
    NPU_ERR_IO              = -6
} npu_status_t;

typedef enum {
    NPU_CACHE_CLEAN         = 0,  /* Host CPU -> NPU DMA */
    NPU_CACHE_INVALIDATE    = 1,  /* NPU DMA -> Host CPU */
    NPU_CACHE_CLEAN_INVAL   = 2
} npu_cache_dir_t;

typedef struct {
    void     *cpu_vaddr;
    uint64_t  dma_paddr;   /* 48-bit physical/IOVA address */
    size_t    size_bytes;
    int       dmabuf_fd;   /* >= 0 if imported via zero-copy DMA-BUF, else -1 */
    uint64_t  handle;
} npu_dma_buf_t;

typedef struct {
    uint32_t  isa_ver;
    uint64_t  cap_mask;
    uint32_t  sku_geom;
    uint32_t  num_cores;
    uint32_t  l1_kb;
    uint32_t  l2_kb;
} npu_hw_caps_t;

typedef struct {
    uint64_t  total_cycles;
    uint32_t  pipe_busy[5]; /* TMA_LD, TMA_ST, MXU, PPU, VEC */
    uint32_t  comp_code;
    uint32_t  irq_status;
    uint32_t  fault_pc;
} npu_job_result_t;

/* 64B-aligned Runtime Control Slot (bound to EXT_BASE_3) */
typedef struct {
    uint32_t  seq_pos;
    uint32_t  max_seq_len;
    uint64_t  kv_page_tbl_paddr; /* Gen-2 Paged KV extension */
    uint32_t  reserved[12];
} npu_ctrl_slot_t;

typedef struct {
    uint32_t  core_mask;         /* Gen-1: 0x1; Gen-2: up to 0xF */
    uint64_t  cmd_paddr;         /* 64B-aligned .npub command buffer */
    uint32_t  cmd_len_bytes;     /* multiple of 8 bytes */
    /* CSU_EXT_BASE_0..7 (48-bit addresses; SW-ECO-03 O(1) DMA fence enforced pre-doorbell:
     * 64B-aligned, 48b non-wrapping, size >= min_bytes[slot] from .npub ext_io_min_bytes[3]
     * for Slot 4/5/7, unused slots zeroed) */
    uint64_t  ext_base[8];
    uint32_t  timeout_ms;
} npu_job_desc_t;

typedef struct npu_hal_ctx npu_hal_ctx_t;

/* Job-Level HAL vtable: zero-rewrite migration from UIO -> Linux drivers/accel/ DRM */
typedef struct {
    npu_status_t (*open)(const char *dev_path, npu_hal_ctx_t **out_ctx);
    void         (*close)(npu_hal_ctx_t *ctx);
    npu_status_t (*query_caps)(npu_hal_ctx_t *ctx, npu_hw_caps_t *out_caps);
    npu_status_t (*alloc_dma)(npu_hal_ctx_t *ctx, size_t size_bytes, size_t align, npu_dma_buf_t *out_buf);
    void         (*free_dma)(npu_hal_ctx_t *ctx, npu_dma_buf_t *buf);
    npu_status_t (*sync_cache)(npu_hal_ctx_t *ctx, const npu_dma_buf_t *buf, npu_cache_dir_t dir);
    /* Single-owner submission: HAL writes CSU_EXT_BASE/CMD/DOORBELL, waits IRQ, clears RW1C */
    npu_status_t (*submit_and_wait)(npu_hal_ctx_t *ctx, const npu_job_desc_t *job, npu_job_result_t *out_res);
    npu_status_t (*soft_reset)(npu_hal_ctx_t *ctx, uint32_t core_mask);
} npu_hal_ops_t;

/* Host Runtime C API (consumed by C++ apps, llama.cpp GGML backend, ONNX Runtime EP)
 * SW-ECO-03: npu_model_load verifies 128B .npub dual CRC32 & ext_io_min_bytes[3] (0x58-0x6F,
 * with legacy 0-value fallback scan); npu_session_run enforces full 8-slot O(1) DMA fence. */
typedef struct npu_runtime_ctx npu_runtime_ctx_t;
typedef struct npu_model       npu_model_t;

npu_status_t npu_ctx_create(const npu_hal_ops_t *hal_ops, const char *dev_path, npu_runtime_ctx_t **out_ctx);
void         npu_ctx_destroy(npu_runtime_ctx_t *ctx);
npu_status_t npu_model_load(npu_runtime_ctx_t *ctx, const void *npub_data, size_t npub_size, npu_model_t **out_model);
void         npu_model_unload(npu_model_t *model);
npu_status_t npu_kv_bind_table(npu_model_t *model, const npu_dma_buf_t *kv_pool, uint32_t max_seq_len);
npu_status_t npu_session_run(npu_model_t *model, const npu_dma_buf_t *input_buf, npu_dma_buf_t *output_buf,
                             uint32_t seq_pos, npu_job_result_t *out_res);

#ifdef __cplusplus
}
#endif

#endif /* NPU_HAL_H */
