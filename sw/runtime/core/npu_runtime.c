/* sw/runtime/core/npu_runtime.c — Host Runtime C API (Frozen sw/runtime/include/npu_hal.h)
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §1.1, §1.3, §1.5, §2.4, §3.4, §4.3, §5.3, §5.5
 * Contracts: sw/runtime/include/npu_hal.h, sw/runtime/include/npu_isa_v1.h
 */
#include "npu_hal.h"
#include "npub_loader.h"
#include "../hal/npu_hal_internal.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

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

    npu_model_t *model = (npu_model_t *)calloc(1u, sizeof(npu_model_t));
    if (model == NULL) {
        return NPU_ERR_NO_MEM;
    }
    model->ctx = ctx;
    model->hdr = hdr;

    const npu_hal_ops_t *ops = ctx->hal_ops;
    npu_hal_ctx_t *hctx = ctx->hal_ctx;
    const uint8_t *blob = (const uint8_t *)npub_data;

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

    /* (f) EXT_BASE_6: Static Const / LUT */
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
        !dma_buf_valid_io(input_buf) || !dma_buf_valid_io(output_buf)) {
        return NPU_ERR_INVALID_ARG;
    }

    npu_runtime_ctx_t *ctx = model->ctx;
    const npu_hal_ops_t *ops = ctx->hal_ops;
    npu_hal_ctx_t *hctx = ctx->hal_ctx;

    pthread_mutex_lock(&ctx->submit_lock);

    npu_status_t rc = NPU_OK;

    /* Guard bound KV-Cache seq_pos against max_seq_len (p1_runtime_hal_lld.md §5.3) */
    if (model->kv_max_seq_len > 0u && seq_pos >= model->kv_max_seq_len) {
        rc = NPU_ERR_INVALID_ARG;
        goto unlock;
    }

    /* 1. Update 64B-aligned EXT_BASE_3 Runtime Control Slot (<5 us fast path) */
    npu_ctrl_slot_t *slot = (npu_ctrl_slot_t *)model->ctrl_slot_buf.cpu_vaddr;
    slot->seq_pos = seq_pos;
    slot->max_seq_len = model->kv_max_seq_len;
    slot->kv_page_tbl_paddr = 0ULL;

    rc = ops->sync_cache(hctx, &model->ctrl_slot_buf, NPU_CACHE_CLEAN);
    if (rc != NPU_OK) {
        goto unlock;
    }

    /* 2. Clean user input tensor cache (CPU -> NPU DMA) */
    rc = ops->sync_cache(hctx, input_buf, NPU_CACHE_CLEAN);
    if (rc != NPU_OK) {
        goto unlock;
    }

    /* 3. Assemble job descriptor with canonical EXT_BASE_0..7 binding (ISA v1.0 Table 2-3) */
    npu_job_desc_t job;
    memset(&job, 0, sizeof(job));
    job.core_mask     = 0x1u;
    job.cmd_paddr     = model->cmd_buf.dma_paddr;
    job.cmd_len_bytes = (uint32_t)model->hdr.cmd_size;
    job.ext_base[0]   = model->has_wgt   ? model->wgt_buf.dma_paddr   : 0ULL;
    job.ext_base[1]   = model->has_arena ? model->arena_buf.dma_paddr : 0ULL;
    job.ext_base[2]   = model->has_kv    ? model->kv_buf.dma_paddr    : 0ULL;
    job.ext_base[3]   = model->ctrl_slot_buf.dma_paddr;
    job.ext_base[4]   = input_buf->dma_paddr;
    job.ext_base[5]   = output_buf->dma_paddr;
    job.ext_base[6]   = model->has_const ? model->const_buf.dma_paddr : 0ULL;
    job.ext_base[7]   = 0ULL;
    job.timeout_ms    = ctx->default_timeout_ms;

    /* 4. Submit and wait */
    rc = ops->submit_and_wait(hctx, &job, out_res);
    if (rc != NPU_OK) {
        goto unlock;
    }

    /* 5. Invalidate user output tensor cache (NPU DMA -> CPU) */
    rc = ops->sync_cache(hctx, output_buf, NPU_CACHE_INVALIDATE);

unlock:
    pthread_mutex_unlock(&ctx->submit_lock);
    return rc;
}
