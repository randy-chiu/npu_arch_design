/* sw/runtime/hal/sim_backend.cpp — Polymorphic SimBackend (Verilator C ABI Bridge + 48b DDR)
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §4.1, §4.2, §5.3
 * Contracts: sw/runtime/include/npu_hal.h, sw/runtime/hal/npu_sim_bridge.h
 * Implements frozen npu_hal_ops_t (sw/runtime/include/npu_hal.h) over canonical npu_sim_bridge.h.
 */
#include "npu_hal_internal.h"
#include "npu_sim_bridge.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

struct sim_hal_ctx_t {
    struct npu_hal_ctx base;
    void              *sim_handle;
    uint32_t           phys_k0;
    uint32_t           freq_mhz;
    bool               strict_cache;
    uint64_t           next_paddr;
    uint64_t           next_handle;
    npu_dma_region_t   regions[NPU_MAX_DMA_REGIONS];
};

static npu_dma_region_t *find_region_covering_locked(sim_hal_ctx_t *ctx,
                                                     uint64_t paddr48, size_t len) {
    if (len == 0u || !npu_paddr_range_valid(paddr48, (uint64_t)len)) {
        return nullptr;
    }
    for (size_t i = 0u; i < NPU_MAX_DMA_REGIONS; ++i) {
        npu_dma_region_t *r = &ctx->regions[i];
        if (!r->in_use) {
            continue;
        }
        if (paddr48 >= r->dma_paddr) {
            uint64_t rel = paddr48 - r->dma_paddr;
            if (rel <= (uint64_t)r->size_bytes && (uint64_t)len <= ((uint64_t)r->size_bytes - rel)) {
                return r;
            }
        }
    }
    return nullptr;
}

/* Callback fired synchronously by Verilator AXI slave during npu_sim_step_until_irq().
 * Acquires ONLY dma_lock (never hw_lock) to honor acyclic lock hierarchy. */
extern "C" int sim_ddr_read_cb(void *user_ctx, uint64_t paddr48, uint8_t *dst, size_t len) {
    if (user_ctx == nullptr || (len > 0u && dst == nullptr)) {
        return NPU_SIM_AXI_SLVERR;
    }
    auto *ctx = static_cast<sim_hal_ctx_t *>(user_ctx);
    pthread_mutex_lock(&ctx->base.dma_lock);
    npu_dma_region_t *r = find_region_covering_locked(ctx, paddr48, len);
    if (r == nullptr) {
        pthread_mutex_unlock(&ctx->base.dma_lock);
        return NPU_SIM_AXI_DECERR;
    }
    const uint8_t *base = static_cast<const uint8_t *>(
        ctx->strict_cache ? r->dev_shadow : r->cpu_vaddr);
    std::memcpy(dst, base + (paddr48 - r->dma_paddr), len);
    pthread_mutex_unlock(&ctx->base.dma_lock);
    return NPU_SIM_AXI_OKAY;
}

extern "C" int sim_ddr_write_cb(void *user_ctx, uint64_t paddr48, const uint8_t *src, size_t len) {
    if (user_ctx == nullptr || (len > 0u && src == nullptr)) {
        return NPU_SIM_AXI_SLVERR;
    }
    auto *ctx = static_cast<sim_hal_ctx_t *>(user_ctx);
    pthread_mutex_lock(&ctx->base.dma_lock);
    npu_dma_region_t *r = find_region_covering_locked(ctx, paddr48, len);
    if (r == nullptr) {
        pthread_mutex_unlock(&ctx->base.dma_lock);
        return NPU_SIM_AXI_DECERR;
    }
    uint8_t *base = static_cast<uint8_t *>(
        ctx->strict_cache ? r->dev_shadow : r->cpu_vaddr);
    std::memcpy(base + (paddr48 - r->dma_paddr), src, len);
    if (ctx->strict_cache) {
        r->dev_written = true;
    }
    pthread_mutex_unlock(&ctx->base.dma_lock);
    return NPU_SIM_AXI_OKAY;
}

/* csu_mmio_ops_t adapters bridging csu_mmio_helper.c -> npu_sim_bridge.h */
static npu_status_t sim_mmio_read32(void *priv, uint32_t offset, uint32_t *out_val) {
    auto *ctx = static_cast<sim_hal_ctx_t *>(priv);
    int rc = npu_sim_mmio_read32(ctx->sim_handle, offset, out_val);
    return (rc == 0) ? NPU_OK : static_cast<npu_status_t>(rc);
}

static npu_status_t sim_mmio_write32(void *priv, uint32_t offset, uint32_t val) {
    auto *ctx = static_cast<sim_hal_ctx_t *>(priv);
    int rc = npu_sim_mmio_write32(ctx->sim_handle, offset, val);
    return (rc == 0) ? NPU_OK : static_cast<npu_status_t>(rc);
}

static npu_status_t sim_wait_irq(void *priv, uint32_t timeout_ms) {
    auto *ctx = static_cast<sim_hal_ctx_t *>(priv);
    uint64_t max_cycles = static_cast<uint64_t>(timeout_ms) * static_cast<uint64_t>(ctx->freq_mhz) * 1000ULL;
    if (max_cycles < 100000ULL) {
        max_cycles = 100000ULL;
    }
    int irq_asserted = 0;
    uint64_t cycles_run = 0ULL;
    int rc = npu_sim_step_until_irq(ctx->sim_handle, max_cycles, &irq_asserted, &cycles_run);
    if (rc == 0 && irq_asserted != 0) {
        return NPU_OK;
    }
    if (rc == static_cast<int>(NPU_ERR_TIMEOUT) || irq_asserted == 0) {
        return NPU_ERR_TIMEOUT;
    }
    return static_cast<npu_status_t>(rc);
}

static npu_status_t sim_poll_delay(void *priv) {
    auto *ctx = static_cast<sim_hal_ctx_t *>(priv);
    int rc = npu_sim_step_cycles(ctx->sim_handle, 10ULL);
    return (rc == 0) ? NPU_OK : static_cast<npu_status_t>(rc);
}

static void sim_write_barrier(void *priv) {
    (void)priv;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

static const csu_mmio_ops_t g_sim_mmio_ops = {
    sim_mmio_read32,
    sim_mmio_write32,
    nullptr,
    sim_wait_irq,
    sim_poll_delay,
    sim_write_barrier
};

static std::string parse_sim_cfg(const char *dev_path, uint32_t *out_phys_k0,
                                 bool *out_strict_cache) {
    *out_phys_k0 = NPU_GEN1_PHYS_K0;
    *out_strict_cache = false;
    if (dev_path == nullptr || dev_path[0] == '\0') {
        return "phys_k0=8";
    }

    std::string bridge_cfg;
    const char *p = dev_path;
    while (*p != '\0') {
        const char *comma = std::strchr(p, ',');
        size_t len = (comma != nullptr) ? static_cast<size_t>(comma - p) : std::strlen(p);
        if (len > 0u) {
            std::string tok(p, len);
            if (tok.rfind("strict_cache=", 0) == 0) {
                *out_strict_cache = (std::strtoul(tok.c_str() + 13, nullptr, 10) != 0ul);
            } else {
                if (tok.rfind("phys_k0=", 0) == 0) {
                    unsigned long k0 = std::strtoul(tok.c_str() + 8, nullptr, 10);
                    if (k0 == 2ul || k0 == 4ul || k0 == 8ul) {
                        *out_phys_k0 = static_cast<uint32_t>(k0);
                    }
                }
                if (!bridge_cfg.empty()) {
                    bridge_cfg.push_back(',');
                }
                bridge_cfg.append(tok);
            }
        }
        if (comma == nullptr) {
            break;
        }
        p = comma + 1;
    }
    return bridge_cfg;
}

static void sim_cleanup_ctx(sim_hal_ctx_t *ctx) {
    if (ctx == nullptr) {
        return;
    }
    if (ctx->sim_handle != nullptr) {
        npu_sim_destroy(ctx->sim_handle);
        ctx->sim_handle = nullptr;
    }
    for (size_t i = 0u; i < NPU_MAX_DMA_REGIONS; ++i) {
        if (ctx->regions[i].in_use) {
            std::free(ctx->regions[i].cpu_vaddr);
            std::free(ctx->regions[i].dev_shadow);
            ctx->regions[i].in_use = false;
        }
    }
    pthread_mutex_destroy(&ctx->base.dma_lock);
    pthread_mutex_destroy(&ctx->base.hw_lock);
    std::free(ctx);
}

static npu_status_t sim_open(const char *dev_path, npu_hal_ctx_t **out_ctx) {
    if (out_ctx == nullptr) {
        return NPU_ERR_INVALID_ARG;
    }
    *out_ctx = nullptr;

    auto *ctx = static_cast<sim_hal_ctx_t *>(std::calloc(1u, sizeof(sim_hal_ctx_t)));
    if (ctx == nullptr) {
        return NPU_ERR_NO_MEM;
    }
    ctx->base.kind  = NPU_BACKEND_SIM;
    ctx->next_paddr = NPU_SIM_DEFAULT_BASE;

    if (pthread_mutex_init(&ctx->base.hw_lock, nullptr) != 0) {
        std::free(ctx);
        return NPU_ERR_IO;
    }
    if (pthread_mutex_init(&ctx->base.dma_lock, nullptr) != 0) {
        pthread_mutex_destroy(&ctx->base.hw_lock);
        std::free(ctx);
        return NPU_ERR_IO;
    }

    std::string bridge_cfg = parse_sim_cfg(dev_path, &ctx->phys_k0, &ctx->strict_cache);
    ctx->freq_mhz = (ctx->phys_k0 == 2u) ? 100u : NPU_GEN1_FREQ_MHZ;

    int rc = npu_sim_create(bridge_cfg.c_str(), &ctx->sim_handle);
    if (rc != 0 || ctx->sim_handle == nullptr) {
        sim_cleanup_ctx(ctx);
        return (rc < 0) ? static_cast<npu_status_t>(rc) : NPU_ERR_IO;
    }

    rc = npu_sim_register_mem_cbs(ctx->sim_handle, ctx, sim_ddr_read_cb, sim_ddr_write_cb);
    if (rc != 0) {
        sim_cleanup_ctx(ctx);
        return static_cast<npu_status_t>(rc);
    }

    npu_status_t st = csu_helper_init_device(&g_sim_mmio_ops, ctx, &ctx->base.cached_caps);
    if (st != NPU_OK) {
        sim_cleanup_ctx(ctx);
        return st;
    }
    ctx->base.caps_valid = true;

    *out_ctx = &ctx->base;
    return NPU_OK;
}

static void sim_close(npu_hal_ctx_t *hctx) {
    if (hctx == nullptr) {
        return;
    }
    sim_cleanup_ctx(reinterpret_cast<sim_hal_ctx_t *>(hctx));
}

static npu_status_t sim_query_caps(npu_hal_ctx_t *hctx, npu_hw_caps_t *out_caps) {
    if (hctx == nullptr || out_caps == nullptr) {
        return NPU_ERR_INVALID_ARG;
    }
    auto *ctx = reinterpret_cast<sim_hal_ctx_t *>(hctx);
    pthread_mutex_lock(&ctx->base.hw_lock);
    npu_status_t rc = NPU_OK;
    if (!ctx->base.caps_valid) {
        rc = csu_helper_query_caps(&g_sim_mmio_ops, ctx, &ctx->base.cached_caps);
        if (rc == NPU_OK) {
            ctx->base.caps_valid = true;
        }
    }
    if (rc == NPU_OK) {
        *out_caps = ctx->base.cached_caps;
    }
    pthread_mutex_unlock(&ctx->base.hw_lock);
    return rc;
}

static npu_status_t sim_alloc_dma(npu_hal_ctx_t *hctx, size_t size_bytes, size_t align,
                                  npu_dma_buf_t *out_buf) {
    if (hctx == nullptr || out_buf == nullptr) {
        return NPU_ERR_INVALID_ARG;
    }
    size_t eff_align = 0u;
    size_t alloc_size = 0u;
    npu_status_t rc = npu_dma_validate_alloc(size_bytes, align, &eff_align, &alloc_size);
    if (rc != NPU_OK) {
        return rc;
    }

    auto *ctx = reinterpret_cast<sim_hal_ctx_t *>(hctx);
    pthread_mutex_lock(&ctx->base.dma_lock);

    size_t slot = NPU_MAX_DMA_REGIONS;
    for (size_t i = 0u; i < NPU_MAX_DMA_REGIONS; ++i) {
        if (!ctx->regions[i].in_use) {
            slot = i;
            break;
        }
    }
    if (slot == NPU_MAX_DMA_REGIONS) {
        pthread_mutex_unlock(&ctx->base.dma_lock);
        return NPU_ERR_NO_MEM;
    }

    uint64_t paddr = npu_align_up_u64(ctx->next_paddr, static_cast<uint64_t>(eff_align));
    if (!npu_paddr_range_valid(paddr, static_cast<uint64_t>(alloc_size))) {
        pthread_mutex_unlock(&ctx->base.dma_lock);
        return NPU_ERR_NO_MEM;
    }

    void *cpu_va = nullptr;
    if (posix_memalign(&cpu_va, eff_align, alloc_size) != 0 || cpu_va == nullptr) {
        pthread_mutex_unlock(&ctx->base.dma_lock);
        return NPU_ERR_NO_MEM;
    }
    std::memset(cpu_va, 0, alloc_size);

    void *shadow = nullptr;
    if (ctx->strict_cache) {
        if (posix_memalign(&shadow, eff_align, alloc_size) != 0 || shadow == nullptr) {
            std::free(cpu_va);
            pthread_mutex_unlock(&ctx->base.dma_lock);
            return NPU_ERR_NO_MEM;
        }
        /* Poison device-visible shadow so omitted sync_cache(CLEAN) is caught immediately */
        std::memset(shadow, 0xA5, alloc_size);
    }

    uint64_t handle = ++ctx->next_handle;
    npu_dma_region_t *r = &ctx->regions[slot];
    r->in_use      = true;
    r->dev_written = false;
    r->handle      = handle;
    r->dma_paddr  = paddr;
    r->size_bytes = alloc_size;
    r->cpu_vaddr  = cpu_va;
    r->dev_shadow = shadow;
    r->shm_offset = 0ULL;

    /* Leave 4KB guard gap between regions so out-of-bounds DMA triggers AXI DECERR */
    uint64_t end_paddr = paddr + static_cast<uint64_t>(alloc_size);
    if (end_paddr <= (NPU_DMA_ADDR_LIMIT - NPU_DMA_GUARD_BYTES)) {
        ctx->next_paddr = end_paddr + NPU_DMA_GUARD_BYTES;
    } else {
        ctx->next_paddr = NPU_DMA_ADDR_LIMIT;
    }

    out_buf->cpu_vaddr  = cpu_va;
    out_buf->dma_paddr  = paddr;
    out_buf->size_bytes = alloc_size;
    out_buf->dmabuf_fd  = -1;
    out_buf->handle     = handle;

    pthread_mutex_unlock(&ctx->base.dma_lock);
    return NPU_OK;
}

static void sim_free_dma(npu_hal_ctx_t *hctx, npu_dma_buf_t *buf) {
    if (hctx == nullptr || buf == nullptr || buf->handle == 0ULL) {
        return;
    }
    auto *ctx = reinterpret_cast<sim_hal_ctx_t *>(hctx);
    pthread_mutex_lock(&ctx->base.dma_lock);
    for (size_t i = 0u; i < NPU_MAX_DMA_REGIONS; ++i) {
        if (ctx->regions[i].in_use && ctx->regions[i].handle == buf->handle) {
            std::free(ctx->regions[i].cpu_vaddr);
            std::free(ctx->regions[i].dev_shadow);
            std::memset(&ctx->regions[i], 0, sizeof(ctx->regions[i]));
            break;
        }
    }
    std::memset(buf, 0, sizeof(*buf));
    buf->dmabuf_fd = -1;
    pthread_mutex_unlock(&ctx->base.dma_lock);
}

static npu_status_t sim_sync_cache(npu_hal_ctx_t *hctx, const npu_dma_buf_t *buf,
                                   npu_cache_dir_t dir) {
    if (hctx == nullptr || buf == nullptr || buf->cpu_vaddr == nullptr || buf->size_bytes == 0u) {
        return NPU_ERR_INVALID_ARG;
    }
    if (dir != NPU_CACHE_CLEAN && dir != NPU_CACHE_INVALIDATE && dir != NPU_CACHE_CLEAN_INVAL) {
        return NPU_ERR_INVALID_ARG;
    }
    auto *ctx = reinterpret_cast<sim_hal_ctx_t *>(hctx);
    if (!ctx->strict_cache) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return NPU_OK;
    }

    pthread_mutex_lock(&ctx->base.dma_lock);
    npu_dma_region_t *r = nullptr;
    for (size_t i = 0u; i < NPU_MAX_DMA_REGIONS; ++i) {
        if (ctx->regions[i].in_use && ctx->regions[i].handle == buf->handle) {
            r = &ctx->regions[i];
            break;
        }
    }
    if (r == nullptr || r->dev_shadow == nullptr) {
        pthread_mutex_unlock(&ctx->base.dma_lock);
        return NPU_ERR_INVALID_ARG;
    }
    if (dir == NPU_CACHE_CLEAN) {
        std::memcpy(r->dev_shadow, r->cpu_vaddr, r->size_bytes);
        r->dev_written = false;
    } else if (dir == NPU_CACHE_INVALIDATE) {
        std::memcpy(r->cpu_vaddr, r->dev_shadow, r->size_bytes);
        r->dev_written = false;
    } else { /* NPU_CACHE_CLEAN_INVAL (ARM64 EL0 DC CIVAC + dsb sy) */
        if (r->dev_written) {
            /* Post-IRQ dma_sync_for_cpu: clean CPU lines invalidated to observe fresh NPU DDR write */
            std::memcpy(r->cpu_vaddr, r->dev_shadow, r->size_bytes);
            r->dev_written = false;
        } else {
            /* Pre-DMA clean+inval: flush host-written buffer to device-visible DDR shadow */
            std::memcpy(r->dev_shadow, r->cpu_vaddr, r->size_bytes);
        }
    }
    pthread_mutex_unlock(&ctx->base.dma_lock);
    return NPU_OK;
}

static npu_status_t sim_submit_and_wait(npu_hal_ctx_t *hctx, const npu_job_desc_t *job,
                                        npu_job_result_t *out_res) {
    if (hctx == nullptr || job == nullptr || out_res == nullptr) {
        return NPU_ERR_INVALID_ARG;
    }
    auto *ctx = reinterpret_cast<sim_hal_ctx_t *>(hctx);
    pthread_mutex_lock(&ctx->base.hw_lock);
    npu_status_t rc = csu_helper_submit_and_wait(&g_sim_mmio_ops, ctx,
                                                 &ctx->base.cached_caps, job, out_res);
    pthread_mutex_unlock(&ctx->base.hw_lock);
    return rc;
}

static npu_status_t sim_soft_reset(npu_hal_ctx_t *hctx, uint32_t core_mask) {
    if (hctx == nullptr) {
        return NPU_ERR_INVALID_ARG;
    }
    auto *ctx = reinterpret_cast<sim_hal_ctx_t *>(hctx);
    pthread_mutex_lock(&ctx->base.hw_lock);
    npu_status_t rc = csu_helper_soft_reset(&g_sim_mmio_ops, ctx, core_mask);
    pthread_mutex_unlock(&ctx->base.hw_lock);
    return rc;
}

} /* anonymous namespace */

extern "C" {

void npu_sim_backend_set_axi_profile(npu_hal_ctx_t *ctx, uint32_t seed,
                                     uint32_t max_stall_cyc, uint64_t fault_addr_or_0) {
    if (ctx == nullptr || ctx->kind != NPU_BACKEND_SIM) {
        return;
    }
    auto *sim = reinterpret_cast<sim_hal_ctx_t *>(ctx);
    pthread_mutex_lock(&sim->base.hw_lock);
    npu_sim_set_axi_profile(sim->sim_handle, seed, max_stall_cyc, fault_addr_or_0);
    pthread_mutex_unlock(&sim->base.hw_lock);
}

uint32_t npu_sim_backend_get_axi_violations(npu_hal_ctx_t *ctx) {
    if (ctx == nullptr || ctx->kind != NPU_BACKEND_SIM) {
        return 0u;
    }
    auto *sim = reinterpret_cast<sim_hal_ctx_t *>(ctx);
    pthread_mutex_lock(&sim->base.hw_lock);
    uint32_t v = npu_sim_get_axi_violations(sim->sim_handle);
    pthread_mutex_unlock(&sim->base.hw_lock);
    return v;
}

const npu_hal_ops_t npu_hal_sim_ops = {
    sim_open,
    sim_close,
    sim_query_caps,
    sim_alloc_dma,
    sim_free_dma,
    sim_sync_cache,
    sim_submit_and_wait,
    sim_soft_reset
};

} /* extern "C" */
