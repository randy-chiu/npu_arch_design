/* sw/runtime/core/npu_runtime.c — Host Runtime C API (Frozen sw/runtime/include/npu_hal.h)
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §1.2, §2.2, §2.3, §3.1, §3.2, §5.3, §7.1, §7.3
 * Contracts: sw/runtime/include/npu_hal.h, sw/runtime/include/npu_isa_v1.h
 */
#include "npu_hal.h"
#include "npub_loader.h"
#include "../hal/npu_hal_internal.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(npu_ctrl_slot_t) == 64u, "npu_ctrl_slot_t must be 64 bytes");

struct npu_runtime_ctx {
    const npu_hal_ops_t *hal_ops;
    npu_hal_ctx_t       *hal_ctx;
    npu_hw_caps_t        hw_caps;
    pthread_mutex_t      submit_lock;
    uint32_t             active_models;
    uint32_t             default_timeout_ms;
};

struct npu_model {
    npu_runtime_ctx_t *ctx;
    npub_header_t      hdr;
    uint64_t           eff_ext_io_min_bytes[3]; /* Effective Slot 4/5/7 min bytes (header or legacy scan) */
    npu_dma_buf_t      cmd_buf;
    npu_dma_buf_t      wgt_buf;       /* EXT_BASE_0 */
    npu_dma_buf_t      arena_buf;     /* EXT_BASE_1 */
    npu_dma_buf_t      kv_buf;        /* EXT_BASE_2 */
    bool               kv_is_external;
    uint32_t           kv_max_seq_len;
    npu_dma_buf_t      ctrl_slot_buf; /* EXT_BASE_3 (64B npu_ctrl_slot_t) */
    npu_dma_buf_t      const_buf;     /* EXT_BASE_6 */
    bool               has_cmd;
    bool               has_wgt;
    bool               has_arena;
    bool               has_kv;
    bool               has_ctrl_slot;
    bool               has_const;
};

static uint64_t read_insn_le64(const uint8_t *p) {
    uint64_t lo = ((uint64_t)p[0]) |
                  ((uint64_t)p[1] << 8u) |
                  ((uint64_t)p[2] << 16u) |
                  ((uint64_t)p[3] << 24u);
    uint64_t hi = ((uint64_t)p[4]) |
                  ((uint64_t)p[5] << 8u) |
                  ((uint64_t)p[6] << 16u) |
                  ((uint64_t)p[7] << 24u);
    return lo | (hi << 32u);
}

static int ext_io_slot_to_idx(uint32_t base_id) {
    if (base_id == 4u) { return 0; } /* Slot 4: Input 0 */
    if (base_id == 5u) { return 1; } /* Slot 5: Output */
    if (base_id == 7u) { return 2; } /* Slot 7: Ext / L2 */
    return -1;
}

/* Load-time static fallback scan for legacy Iter-1 .npub binaries whose 0x58-0x6F
 * ext_io_min_bytes[3] are all 0 (p1_runtime_hal_lld.md §2.1, 3.2c Table 6-1).
 * Synthetic/mock command words without TMA_LOAD_2D/TMA_STORE_2D yield (0, 0, 0). */
static void scan_legacy_ext_io_bounds(const uint8_t *cmd_bytes, uint64_t cmd_size,
                                      uint64_t out_min[3]) {
    uint64_t ld_stride = 0ULL;
    uint64_t ld_shape  = 0ULL;
    uint64_t st_stride = 0ULL;
    uint64_t st_shape  = 0ULL;

    out_min[0] = 0ULL;
    out_min[1] = 0ULL;
    out_min[2] = 0ULL;

    if (cmd_bytes == NULL || cmd_size < 8ULL) {
        return;
    }

    for (uint64_t off = 0ULL; off + 8ULL <= cmd_size; off += 8ULL) {
        uint64_t insn  = read_insn_le64(cmd_bytes + off);
        uint32_t cls   = (uint32_t)((insn >> 60u) & 0xFu);
        uint32_t op    = (uint32_t)((insn >> 54u) & 0x3Fu);
        uint32_t flags = (uint32_t)((insn >> 48u) & 0x3Fu);

        if (cls == NPU_CLASS_CFG && op == NPU_OP_CFG_SETI) {
            uint64_t imm48 = insn & 0x0000FFFFFFFFFFFFULL;
            if (flags == CSR_TMA_LD_STRIDE) {
                ld_stride = imm48;
            } else if (flags == CSR_TMA_LD_SHAPE) {
                ld_shape = imm48;
            } else if (flags == CSR_TMA_ST_STRIDE) {
                st_stride = imm48;
            } else if (flags == CSR_TMA_ST_SHAPE) {
                st_shape = imm48;
            }
            continue;
        }

        if (cls == NPU_CLASS_TMA_LD && op == NPU_OP_TMA_LOAD_2D) {
            uint32_t base_id = flags & 0x7u;
            uint32_t use_agu = (flags >> 3u) & 0x1u;
            int idx = ext_io_slot_to_idx(base_id);
            if (idx >= 0 && use_agu == 0u) {
                uint64_t ext_off    = insn & 0xFFFFFFFFULL; /* {SRC0[31:16], SRC1[15:0]} */
                uint64_t rows       = (ld_shape >> 32u) & 0xFFFFULL;
                uint64_t row_bytes  = (ld_shape >> 16u) & 0xFFFFULL;
                uint64_t ext_stride = (ld_stride >> 16u) & 0xFFFFFFFFULL;
                if (rows > 0ULL && row_bytes > 0ULL) {
                    uint64_t span = ext_off + (rows - 1ULL) * ext_stride + row_bytes;
                    if (span > out_min[idx]) {
                        out_min[idx] = span;
                    }
                }
            }
            continue;
        }

        if (cls == NPU_CLASS_TMA_ST && op == NPU_OP_TMA_STORE_2D) {
            uint32_t base_id = flags & 0x7u;
            uint32_t use_agu = (flags >> 3u) & 0x1u;
            int idx = ext_io_slot_to_idx(base_id);
            if (idx >= 0 && use_agu == 0u) {
                uint64_t ext_off    = (insn >> 16u) & 0xFFFFFFFFULL; /* {DST[47:32], SRC0[31:16]} */
                uint64_t rows       = (st_shape >> 32u) & 0xFFFFULL;
                uint64_t row_bytes  = (st_shape >> 16u) & 0xFFFFULL;
                uint64_t ext_stride = (st_stride >> 16u) & 0xFFFFFFFFULL;
                if (rows > 0ULL && row_bytes > 0ULL) {
                    uint64_t span = ext_off + (rows - 1ULL) * ext_stride + row_bytes;
                    if (span > out_min[idx]) {
                        out_min[idx] = span;
                    }
                }
            }
        }
    }
}

/* O(1) per-slot physical DMA fence check (SW-ECO-03, p1_runtime_hal_lld.md §2.2):
 * 64B alignment + unsigned 64-bit wraparound guard + 48-bit physical ceiling + min_bytes check. */
static bool fence_validate_slot(const npu_dma_buf_t *buf, bool present, uint64_t min_bytes,
                                uint64_t *out_ext_base) {
    if (out_ext_base == NULL) {
        return false;
    }
    if (!present) {
        if (min_bytes > 0ULL) {
            return false;
        }
        *out_ext_base = 0ULL;
        return true;
    }
    if (buf == NULL || buf->dma_paddr == 0ULL || buf->size_bytes == 0u) {
        return false;
    }
    uint64_t paddr = buf->dma_paddr;
    uint64_t size  = (uint64_t)buf->size_bytes;
    if ((paddr & (NPU_DMA_MIN_ALIGN - 1u)) != 0ULL) {
        return false;
    }
    if (paddr > (UINT64_MAX - size)) {
        return false;
    }
    if (!npu_paddr_range_valid(paddr, size)) {
        return false;
    }
    if (min_bytes > 0ULL && size < min_bytes) {
        return false;
    }
    *out_ext_base = paddr;
    return true;
}

static bool hal_ops_valid(const npu_hal_ops_t *ops) {
    return ops != NULL &&
           ops->open != NULL &&
           ops->close != NULL &&
           ops->query_caps != NULL &&
           ops->alloc_dma != NULL &&
           ops->free_dma != NULL &&
           ops->sync_cache != NULL &&
           ops->submit_and_wait != NULL &&
           ops->soft_reset != NULL;
}

static bool dma_buf_valid_io(const npu_dma_buf_t *buf) {
    if (buf == NULL || buf->dma_paddr == 0ULL || buf->size_bytes == 0u) {
        return false;
    }
    if ((buf->dma_paddr & (NPU_DMA_MIN_ALIGN - 1u)) != 0ULL) {
        return false;
    }
    if (!npu_paddr_range_valid(buf->dma_paddr, (uint64_t)buf->size_bytes)) {
        return false;
    }
    return true;
}

npu_status_t npu_ctx_create(const npu_hal_ops_t *hal_ops, const char *dev_path,
                            npu_runtime_ctx_t **out_ctx) {
    if (!hal_ops_valid(hal_ops) || out_ctx == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    *out_ctx = NULL;

    npu_runtime_ctx_t *ctx = (npu_runtime_ctx_t *)calloc(1u, sizeof(npu_runtime_ctx_t));
    if (ctx == NULL) {
        return NPU_ERR_NO_MEM;
    }
    ctx->hal_ops = hal_ops;
    ctx->default_timeout_ms = NPU_DEFAULT_TIMEOUT_MS;

    if (pthread_mutex_init(&ctx->submit_lock, NULL) != 0) {
        free(ctx);
        return NPU_ERR_IO;
    }

    npu_status_t rc = hal_ops->open(dev_path, &ctx->hal_ctx);
    if (rc != NPU_OK) {
        pthread_mutex_destroy(&ctx->submit_lock);
        free(ctx);
        return rc;
    }

    rc = hal_ops->query_caps(ctx->hal_ctx, &ctx->hw_caps);
    if (rc != NPU_OK) {
        hal_ops->close(ctx->hal_ctx);
        pthread_mutex_destroy(&ctx->submit_lock);
        free(ctx);
        return rc;
    }

    *out_ctx = ctx;
    return NPU_OK;
}

void npu_ctx_destroy(npu_runtime_ctx_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    if (ctx->hal_ops != NULL && ctx->hal_ctx != NULL) {
        ctx->hal_ops->close(ctx->hal_ctx);
        ctx->hal_ctx = NULL;
    }
    pthread_mutex_destroy(&ctx->submit_lock);
    free(ctx);
}

npu_hal_ctx_t *npu_runtime_get_hal_ctx(npu_runtime_ctx_t *ctx) {
    return (ctx != NULL) ? ctx->hal_ctx : NULL;
}

static void free_model_buffers(npu_model_t *model) {
    if (model == NULL || model->ctx == NULL || model->ctx->hal_ops == NULL) {
        return;
    }
    const npu_hal_ops_t *ops = model->ctx->hal_ops;
    npu_hal_ctx_t *hctx = model->ctx->hal_ctx;

    if (model->has_const) {
        ops->free_dma(hctx, &model->const_buf);
        model->has_const = false;
    }
    if (model->has_ctrl_slot) {
        ops->free_dma(hctx, &model->ctrl_slot_buf);
        model->has_ctrl_slot = false;
    }
    if (model->has_kv && !model->kv_is_external) {
        ops->free_dma(hctx, &model->kv_buf);
    }
    model->has_kv = false;
    model->kv_is_external = false;

    if (model->has_arena) {
        ops->free_dma(hctx, &model->arena_buf);
        model->has_arena = false;
    }
    if (model->has_wgt) {
        ops->free_dma(hctx, &model->wgt_buf);
        model->has_wgt = false;
    }
    if (model->has_cmd) {
        ops->free_dma(hctx, &model->cmd_buf);
        model->has_cmd = false;
    }
}

npu_status_t npu_model_load(npu_runtime_ctx_t *ctx, const void *npub_data, size_t npub_size,
                            npu_model_t **out_model) {
    if (ctx == NULL || npub_data == NULL || out_model == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    *out_model = NULL;

    npub_header_t hdr;
    npu_status_t rc = npub_parse_and_validate(npub_data, npub_size, &ctx->hw_caps, &hdr);
    if (rc != NPU_OK) {
        return rc;
    }
    /* Explicit Step 2 capability gate (p1_runtime_hal_lld.md §2.3):
     * reject missing CAP_IM2COL (0x20) / CAP_FP16 (0x02) with zero alloc_dma, zero MMIO,
     * zero Doorbell/Ring writes, and clean READY context preserved. */
    if ((hdr.req_cap_mask & ~ctx->hw_caps.cap_mask) != 0ULL) {
        return NPU_ERR_CAP_MISMATCH;
    }

    npu_model_t *model = (npu_model_t *)calloc(1u, sizeof(npu_model_t));
    if (model == NULL) {
        return NPU_ERR_NO_MEM;
    }
    model->ctx = ctx;
    model->hdr = hdr;

    const npu_hal_ops_t *ops = ctx->hal_ops;
    npu_hal_ctx_t *hctx = ctx->hal_ctx;
    const uint8_t *blob = (const uint8_t *)npub_data;

    if (hdr.ext_io_min_bytes[0] == 0ULL &&
        hdr.ext_io_min_bytes[1] == 0ULL &&
        hdr.ext_io_min_bytes[2] == 0ULL) {
        scan_legacy_ext_io_bounds(blob + hdr.cmd_offset, hdr.cmd_size, model->eff_ext_io_min_bytes);
    } else {
        model->eff_ext_io_min_bytes[0] = hdr.ext_io_min_bytes[0];
        model->eff_ext_io_min_bytes[1] = hdr.ext_io_min_bytes[1];
        model->eff_ext_io_min_bytes[2] = hdr.ext_io_min_bytes[2];
    }

    /* (a) Command stream buffer (mandatory) */
    rc = ops->alloc_dma(hctx, (size_t)hdr.cmd_size, NPU_DMA_MIN_ALIGN, &model->cmd_buf);
    if (rc != NPU_OK) {
        goto fail;
    }
    model->has_cmd = true;
    memcpy(model->cmd_buf.cpu_vaddr, blob + hdr.cmd_offset, (size_t)hdr.cmd_size);
    rc = ops->sync_cache(hctx, &model->cmd_buf, NPU_CACHE_CLEAN);
    if (rc != NPU_OK) {
        goto fail;
    }

    /* (b) EXT_BASE_0: Static Weights + Bias + Scale/ZP */
    if (hdr.wgt_size > 0ULL) {
        rc = ops->alloc_dma(hctx, (size_t)hdr.wgt_size, NPU_DMA_MIN_ALIGN, &model->wgt_buf);
        if (rc != NPU_OK) {
            goto fail;
        }
        model->has_wgt = true;
        memcpy(model->wgt_buf.cpu_vaddr, blob + hdr.wgt_offset, (size_t)hdr.wgt_size);
        rc = ops->sync_cache(hctx, &model->wgt_buf, NPU_CACHE_CLEAN);
        if (rc != NPU_OK) {
            goto fail;
        }
    }

    /* (c) EXT_BASE_1: Activation Arena */
    if (hdr.arena_size > 0ULL) {
        rc = ops->alloc_dma(hctx, (size_t)hdr.arena_size, NPU_DMA_MIN_ALIGN, &model->arena_buf);
        if (rc != NPU_OK) {
            goto fail;
        }
        model->has_arena = true;
        memset(model->arena_buf.cpu_vaddr, 0, model->arena_buf.size_bytes);
        rc = ops->sync_cache(hctx, &model->arena_buf, NPU_CACHE_CLEAN);
        if (rc != NPU_OK) {
            goto fail;
        }
    }

    /* (d) EXT_BASE_2: KV-Cache Pool (pre-allocated if kv_size > 0; overridable by npu_kv_bind_table) */
    if (hdr.kv_size > 0ULL) {
        rc = ops->alloc_dma(hctx, (size_t)hdr.kv_size, NPU_DMA_MIN_ALIGN, &model->kv_buf);
        if (rc != NPU_OK) {
            goto fail;
        }
        model->has_kv = true;
        model->kv_is_external = false;
        memset(model->kv_buf.cpu_vaddr, 0, model->kv_buf.size_bytes);
        rc = ops->sync_cache(hctx, &model->kv_buf, NPU_CACHE_CLEAN);
        if (rc != NPU_OK) {
            goto fail;
        }
    }

    /* (e) EXT_BASE_3: 64B-aligned Runtime Control Slot (npu_ctrl_slot_t) */
    rc = ops->alloc_dma(hctx, sizeof(npu_ctrl_slot_t), NPU_DMA_MIN_ALIGN, &model->ctrl_slot_buf);
    if (rc != NPU_OK) {
        goto fail;
    }
    model->has_ctrl_slot = true;
    memset(model->ctrl_slot_buf.cpu_vaddr, 0, model->ctrl_slot_buf.size_bytes);
    rc = ops->sync_cache(hctx, &model->ctrl_slot_buf, NPU_CACHE_CLEAN);
    if (rc != NPU_OK) {
        goto fail;
    }

    /* (f) EXT_BASE_6: Static ConstBlob (incl. Phase 2A-2 deduplicated 256B LUT tables, §5.3) */
    if (hdr.const_size > 0ULL) {
        rc = ops->alloc_dma(hctx, (size_t)hdr.const_size, NPU_DMA_MIN_ALIGN, &model->const_buf);
        if (rc != NPU_OK) {
            goto fail;
        }
        model->has_const = true;
        memcpy(model->const_buf.cpu_vaddr, blob + hdr.const_offset, (size_t)hdr.const_size);
        rc = ops->sync_cache(hctx, &model->const_buf, NPU_CACHE_CLEAN);
        if (rc != NPU_OK) {
            goto fail;
        }
    }

    pthread_mutex_lock(&ctx->submit_lock);
    ctx->active_models += 1u;
    pthread_mutex_unlock(&ctx->submit_lock);

    *out_model = model;
    return NPU_OK;

fail:
    free_model_buffers(model);
    free(model);
    return rc;
}

void npu_model_unload(npu_model_t *model) {
    if (model == NULL) {
        return;
    }
    npu_runtime_ctx_t *ctx = model->ctx;
    free_model_buffers(model);
    if (ctx != NULL) {
        pthread_mutex_lock(&ctx->submit_lock);
        if (ctx->active_models > 0u) {
            ctx->active_models -= 1u;
        }
        pthread_mutex_unlock(&ctx->submit_lock);
    }
    free(model);
}

npu_status_t npu_kv_bind_table(npu_model_t *model, const npu_dma_buf_t *kv_pool,
                               uint32_t max_seq_len) {
    if (model == NULL || model->ctx == NULL || !dma_buf_valid_io(kv_pool) || max_seq_len == 0u) {
        return NPU_ERR_INVALID_ARG;
    }
    if (model->hdr.kv_size > 0ULL && (uint64_t)kv_pool->size_bytes < model->hdr.kv_size) {
        return NPU_ERR_INVALID_ARG;
    }

    npu_runtime_ctx_t *ctx = model->ctx;
    pthread_mutex_lock(&ctx->submit_lock);

    if (model->has_kv && !model->kv_is_external) {
        ctx->hal_ops->free_dma(ctx->hal_ctx, &model->kv_buf);
    }
    model->kv_buf = *kv_pool;
    model->has_kv = true;
    model->kv_is_external = true;
    model->kv_max_seq_len = max_seq_len;

    pthread_mutex_unlock(&ctx->submit_lock);
    return NPU_OK;
}

npu_status_t npu_session_run(npu_model_t *model, const npu_dma_buf_t *input_buf,
                             npu_dma_buf_t *output_buf, uint32_t seq_pos,
                             npu_job_result_t *out_res) {
    if (model == NULL || model->ctx == NULL || out_res == NULL ||
        input_buf == NULL || output_buf == NULL) {
        return NPU_ERR_INVALID_ARG;
    }

    npu_runtime_ctx_t *ctx = model->ctx;
    const npu_hal_ops_t *ops = ctx->hal_ops;
    npu_hal_ctx_t *hctx = ctx->hal_ctx;

    pthread_mutex_lock(&ctx->submit_lock);

    npu_status_t rc = NPU_OK;

    /* Defense-in-depth pre-submit capability assertion (p1_runtime_hal_lld.md §2.3 Plan C):
     * abort with zero ctrl_slot / cache / MMIO / Doorbell writes on capability mismatch. */
    if ((model->hdr.req_cap_mask & ~ctx->hw_caps.cap_mask) != 0ULL) {
        rc = NPU_ERR_CAP_MISMATCH;
        goto unlock;
    }

    /* Guard bound KV-Cache seq_pos against max_seq_len (p1_runtime_hal_lld.md §3.1 / §7.1) */
    if (model->kv_max_seq_len > 0u && seq_pos >= model->kv_max_seq_len) {
        rc = NPU_ERR_INVALID_ARG;
        goto unlock;
    }

    /* 1. Pre-doorbell O(1) full 8-slot + CmdStream physical DMA fence (SW-ECO-03 §2.2).
     *    Any violation aborts immediately with zero hardware MMIO / cache / ctrl_slot writes. */
    npu_job_desc_t job;
    memset(&job, 0, sizeof(job));
    job.core_mask     = 0x1u;
    job.cmd_len_bytes = (uint32_t)model->hdr.cmd_size;
    job.timeout_ms    = ctx->default_timeout_ms;

    if (!fence_validate_slot(&model->cmd_buf, model->has_cmd, model->hdr.cmd_size, &job.cmd_paddr) ||
        !fence_validate_slot(&model->wgt_buf, model->has_wgt, model->hdr.wgt_size, &job.ext_base[0]) ||
        !fence_validate_slot(&model->arena_buf, model->has_arena, model->hdr.arena_size, &job.ext_base[1]) ||
        !fence_validate_slot(&model->kv_buf, model->has_kv, model->hdr.kv_size, &job.ext_base[2]) ||
        !fence_validate_slot(&model->ctrl_slot_buf, model->has_ctrl_slot,
                             (uint64_t)sizeof(npu_ctrl_slot_t), &job.ext_base[3]) ||
        !fence_validate_slot(input_buf, true, model->eff_ext_io_min_bytes[0], &job.ext_base[4]) ||
        !fence_validate_slot(output_buf, true, model->eff_ext_io_min_bytes[1], &job.ext_base[5]) ||
        !fence_validate_slot(&model->const_buf, model->has_const, model->hdr.const_size, &job.ext_base[6]) ||
        !fence_validate_slot(NULL, false, model->eff_ext_io_min_bytes[2], &job.ext_base[7])) {
        rc = NPU_ERR_INVALID_ARG;
        goto unlock;
    }

    /* 2. Update 64B-aligned EXT_BASE_3 Runtime Control Slot (<5 us fast path) */
    npu_ctrl_slot_t *slot = (npu_ctrl_slot_t *)model->ctrl_slot_buf.cpu_vaddr;
    slot->seq_pos = seq_pos;
    slot->max_seq_len = model->kv_max_seq_len;
    slot->kv_page_tbl_paddr = 0ULL;

    rc = ops->sync_cache(hctx, &model->ctrl_slot_buf, NPU_CACHE_CLEAN);
    if (rc != NPU_OK) {
        goto unlock;
    }

    /* 3. Clean user input tensor cache (CPU -> NPU DMA) and flush any dirty host lines
     *    in output_buf before ringing Doorbell so non-coherent eviction/CIVAC cannot clobber DDR. */
    rc = ops->sync_cache(hctx, input_buf, NPU_CACHE_CLEAN);
    if (rc != NPU_OK) {
        goto unlock;
    }
    rc = ops->sync_cache(hctx, output_buf, NPU_CACHE_CLEAN);
    if (rc != NPU_OK) {
        goto unlock;
    }

    /* 4. Submit and wait (ALL_DONE IRQ + RW1C clear completes inside HAL before return) */
    rc = ops->submit_and_wait(hctx, &job, out_res);
    if (rc != NPU_OK) {
        goto unlock;
    }

    /* 5. Post-IRQ dma_sync_for_cpu on EXT_BASE[5] output buffer (p1_runtime_hal_lld.md §5.1 / §5.3):
     *    ARM64 EL0 executes DC CIVAC + dsb sy before exposing 64B-aligned FP16 (0x8) / INT8
     *    multi-output tensors to Host DFL/NMS. */
    rc = ops->sync_cache(hctx, output_buf, NPU_CACHE_CLEAN_INVAL);

unlock:
    pthread_mutex_unlock(&ctx->submit_lock);
    return rc;
}
