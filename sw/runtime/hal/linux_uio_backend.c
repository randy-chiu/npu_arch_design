/* sw/runtime/hal/linux_uio_backend.c — KV260 ARM64 UIO + CMA/udmabuf + Cache Maintenance Backend
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §2.3, §2.4, §2.5, §4.3, §4.4, §5.3
 * Contracts: sw/runtime/include/npu_hal.h, fpga/kv260/dts/npu_kv260.dtsi
 * Canonical DTS reference: fpga/kv260/dts/npu_kv260.dtsi (edge-npu@a0000000 64KB, SPI 89, udmabuf0).
 * Portable CMA pool sub-allocator is compiled on all hosts for unit testing on macOS.
 */
#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "npu_hal_internal.h"

#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Portable Contiguous Pool First-Fit Sub-Allocator (used by UIO CMA & PV SHM)
 * ============================================================================ */

void npu_cma_pool_init(npu_cma_pool_t *pool, uint64_t pool_paddr, size_t pool_size) {
    if (pool == NULL) {
        return;
    }
    memset(pool, 0, sizeof(*pool));
    pool->pool_paddr  = pool_paddr;
    pool->pool_size   = pool_size;
    pool->next_handle = 0ULL;
}

static bool interval_overlaps_any(const npu_cma_pool_t *pool, size_t start, size_t end,
                                  size_t *out_next_end) {
    for (size_t i = 0u; i < NPU_UIO_MAX_ALLOCS; ++i) {
        if (!pool->blocks[i].in_use) {
            continue;
        }
        size_t b_start = pool->blocks[i].offset;
        size_t b_end   = b_start + pool->blocks[i].size_bytes;
        if (start < b_end && b_start < end) {
            if (out_next_end != NULL) {
                *out_next_end = b_end;
            }
            return true;
        }
    }
    return false;
}

npu_status_t npu_cma_pool_alloc(npu_cma_pool_t *pool, size_t size_bytes, size_t align,
                                size_t *out_offset, size_t *out_alloc_size, uint64_t *out_handle) {
    if (pool == NULL || out_offset == NULL || out_alloc_size == NULL || out_handle == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    size_t eff_align = 0u;
    size_t alloc_size = 0u;
    npu_status_t rc = npu_dma_validate_alloc(size_bytes, align, &eff_align, &alloc_size);
    if (rc != NPU_OK) {
        return rc;
    }
    if (alloc_size > pool->pool_size) {
        return NPU_ERR_NO_MEM;
    }

    size_t free_slot = NPU_UIO_MAX_ALLOCS;
    for (size_t i = 0u; i < NPU_UIO_MAX_ALLOCS; ++i) {
        if (!pool->blocks[i].in_use) {
            free_slot = i;
            break;
        }
    }
    if (free_slot == NPU_UIO_MAX_ALLOCS) {
        return NPU_ERR_NO_MEM;
    }

    size_t cursor = 0u;
    while (cursor <= pool->pool_size - alloc_size) {
        uint64_t cand_paddr = npu_align_up_u64(pool->pool_paddr + (uint64_t)cursor,
                                               (uint64_t)eff_align);
        if (!npu_paddr_range_valid(cand_paddr, (uint64_t)alloc_size)) {
            return NPU_ERR_NO_MEM;
        }
        size_t cand_off = (size_t)(cand_paddr - pool->pool_paddr);
        if (cand_off > pool->pool_size || alloc_size > (pool->pool_size - cand_off)) {
            return NPU_ERR_NO_MEM;
        }
        size_t jump_end = 0u;
        if (!interval_overlaps_any(pool, cand_off, cand_off + alloc_size, &jump_end)) {
            uint64_t h = ++pool->next_handle;
            pool->blocks[free_slot].in_use     = true;
            pool->blocks[free_slot].handle     = h;
            pool->blocks[free_slot].offset     = cand_off;
            pool->blocks[free_slot].size_bytes = alloc_size;
            *out_offset     = cand_off;
            *out_alloc_size = alloc_size;
            *out_handle     = h;
            return NPU_OK;
        }
        if (jump_end <= cursor) {
            return NPU_ERR_NO_MEM;
        }
        cursor = jump_end;
    }
    return NPU_ERR_NO_MEM;
}

bool npu_cma_pool_free(npu_cma_pool_t *pool, uint64_t handle) {
    if (pool == NULL || handle == 0ULL) {
        return false;
    }
    for (size_t i = 0u; i < NPU_UIO_MAX_ALLOCS; ++i) {
        if (pool->blocks[i].in_use && pool->blocks[i].handle == handle) {
            memset(&pool->blocks[i], 0, sizeof(pool->blocks[i]));
            return true;
        }
    }
    return false;
}

/* ============================================================================
 * Linux KV260 UIO + udmabuf + ARM64 Cache Backend Implementation
 * ============================================================================ */

#ifdef __linux__

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define UIO_DEFAULT_DEV       "/dev/uio0"
#define UIO_DEFAULT_MMIO_SIZE 0x10000u
#define UDMABUF_DEFAULT_DEV   "/dev/udmabuf0"
#define UDMABUF_SYSFS_DIR     "/sys/class/u-dma-buf/udmabuf0"

typedef struct {
    struct npu_hal_ctx base;
    int                uio_fd;
    volatile uint32_t *mmio_base;
    size_t             mmio_size;
    int                cma_fd;
    void              *cma_vaddr;
    uint64_t           cma_paddr;
    size_t             cma_total_bytes;
    int                sync_offset_fd;
    int                sync_size_fd;
    int                sync_dir_fd;
    int                sync_for_dev_fd;
    int                sync_for_cpu_fd;
    uint32_t           dcache_line_bytes;
    bool               use_el0_dc_fastpath;
    npu_cma_pool_t     cma_pool;
} uio_hal_ctx_t;

static uint32_t arm64_query_dcache_line_bytes(void) {
#if defined(__aarch64__)
    uint64_t ctr_el0 = 0ULL;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr_el0));
    uint32_t dminline = (uint32_t)((ctr_el0 >> 16u) & 0xFu);
    return 4u << dminline; /* Cortex-A53 (KV260): 64 bytes */
#else
    return 64u;
#endif
}

static bool read_sysfs_u64(const char *path, uint64_t *out_val) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return false;
    }
    char buf[64];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) {
        return false;
    }
    buf[n] = '\0';
    char *end = NULL;
    unsigned long long v = strtoull(buf, &end, 0);
    if (end == buf) {
        return false;
    }
    *out_val = (uint64_t)v;
    return true;
}

static bool write_sysfs_str(int fd, const char *s) {
    if (fd < 0) {
        return false;
    }
    size_t len = strlen(s);
    ssize_t n = pwrite(fd, s, len, 0);
    return (n == (ssize_t)len);
}

static uint64_t monotonic_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static npu_status_t uio_mmio_read32(void *priv, uint32_t offset, uint32_t *out_val) {
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)priv;
    if (offset >= ctx->mmio_size || (offset & 3u) != 0u) {
        return NPU_ERR_INVALID_ARG;
    }
    *out_val = ctx->mmio_base[offset >> 2u];
    return NPU_OK;
}

static npu_status_t uio_mmio_write32(void *priv, uint32_t offset, uint32_t val) {
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)priv;
    if (offset >= ctx->mmio_size || (offset & 3u) != 0u) {
        return NPU_ERR_INVALID_ARG;
    }
    ctx->mmio_base[offset >> 2u] = val;
    return NPU_OK;
}

static npu_status_t uio_arm_irq(void *priv) {
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)priv;
    uint32_t enable_val = 1u;
    ssize_t n = write(ctx->uio_fd, &enable_val, sizeof(enable_val));
    return (n == (ssize_t)sizeof(enable_val)) ? NPU_OK : NPU_ERR_IO;
}

static npu_status_t uio_wait_irq(void *priv, uint32_t timeout_ms) {
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)priv;
    uint64_t deadline = monotonic_now_ns() + (uint64_t)timeout_ms * 1000000ULL;

    for (;;) {
        uint64_t now = monotonic_now_ns();
        if (now >= deadline) {
            return NPU_ERR_TIMEOUT;
        }
        uint64_t rem_ns = deadline - now;
        int rem_ms = (int)((rem_ns + 999999ULL) / 1000000ULL);
        if (rem_ms <= 0) {
            rem_ms = 1;
        }
        struct pollfd pfd;
        pfd.fd      = ctx->uio_fd;
        pfd.events  = POLLIN;
        pfd.revents = 0;

        int rc = poll(&pfd, 1, rem_ms);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return NPU_ERR_IO;
        }
        if (rc == 0) {
            return NPU_ERR_TIMEOUT;
        }
        if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            return NPU_ERR_IO;
        }
        uint32_t irq_cnt = 0u;
        ssize_t n = read(ctx->uio_fd, &irq_cnt, sizeof(irq_cnt));
        return (n == (ssize_t)sizeof(irq_cnt)) ? NPU_OK : NPU_ERR_IO;
    }
}

static npu_status_t uio_poll_delay(void *priv) {
    (void)priv;
    struct timespec ts = { 0, 10000L }; /* 10 us */
    (void)nanosleep(&ts, NULL);
    return NPU_OK;
}

static void uio_write_barrier(void *priv) {
    (void)priv;
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

static const csu_mmio_ops_t g_uio_mmio_ops = {
    .mmio_read32   = uio_mmio_read32,
    .mmio_write32  = uio_mmio_write32,
    .arm_irq       = uio_arm_irq,
    .wait_irq      = uio_wait_irq,
    .poll_delay    = uio_poll_delay,
    .write_barrier = uio_write_barrier
};

static void uio_cleanup_ctx(uio_hal_ctx_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    if (ctx->sync_for_cpu_fd >= 0) { close(ctx->sync_for_cpu_fd); }
    if (ctx->sync_for_dev_fd >= 0) { close(ctx->sync_for_dev_fd); }
    if (ctx->sync_dir_fd     >= 0) { close(ctx->sync_dir_fd); }
    if (ctx->sync_size_fd    >= 0) { close(ctx->sync_size_fd); }
    if (ctx->sync_offset_fd  >= 0) { close(ctx->sync_offset_fd); }
    if (ctx->cma_vaddr != NULL && ctx->cma_vaddr != MAP_FAILED) {
        munmap(ctx->cma_vaddr, ctx->cma_total_bytes);
    }
    if (ctx->cma_fd >= 0) { close(ctx->cma_fd); }
    if (ctx->mmio_base != NULL && ctx->mmio_base != MAP_FAILED) {
        munmap((void *)ctx->mmio_base, ctx->mmio_size);
    }
    if (ctx->uio_fd >= 0) { close(ctx->uio_fd); }
    pthread_mutex_destroy(&ctx->base.dma_lock);
    pthread_mutex_destroy(&ctx->base.hw_lock);
    free(ctx);
}

static npu_status_t uio_open(const char *dev_path, npu_hal_ctx_t **out_ctx) {
    if (out_ctx == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    *out_ctx = NULL;

    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)calloc(1u, sizeof(uio_hal_ctx_t));
    if (ctx == NULL) {
        return NPU_ERR_NO_MEM;
    }
    ctx->base.kind       = NPU_BACKEND_UIO;
    ctx->uio_fd          = -1;
    ctx->cma_fd          = -1;
    ctx->sync_offset_fd  = -1;
    ctx->sync_size_fd    = -1;
    ctx->sync_dir_fd     = -1;
    ctx->sync_for_dev_fd = -1;
    ctx->sync_for_cpu_fd = -1;
    ctx->mmio_size       = UIO_DEFAULT_MMIO_SIZE;
    ctx->dcache_line_bytes = arm64_query_dcache_line_bytes();

    if (pthread_mutex_init(&ctx->base.hw_lock, NULL) != 0) {
        free(ctx);
        return NPU_ERR_IO;
    }
    if (pthread_mutex_init(&ctx->base.dma_lock, NULL) != 0) {
        pthread_mutex_destroy(&ctx->base.hw_lock);
        free(ctx);
        return NPU_ERR_IO;
    }

    const char *uio_dev = (dev_path != NULL && dev_path[0] != '\0') ? dev_path : UIO_DEFAULT_DEV;
    ctx->uio_fd = open(uio_dev, O_RDWR);
    if (ctx->uio_fd < 0) {
        uio_cleanup_ctx(ctx);
        return NPU_ERR_IO;
    }

    void *regs = mmap(NULL, ctx->mmio_size, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->uio_fd, 0);
    if (regs == MAP_FAILED) {
        uio_cleanup_ctx(ctx);
        return NPU_ERR_IO;
    }
    ctx->mmio_base = (volatile uint32_t *)regs;

    /* Open udmabuf0 contiguous CMA pool (canonical fpga/kv260/dts/npu_kv260.dtsi) */
    uint64_t phys_addr = 0ULL;
    uint64_t cma_size  = 0ULL;
    if (!read_sysfs_u64(UDMABUF_SYSFS_DIR "/phys_addr", &phys_addr) ||
        !read_sysfs_u64(UDMABUF_SYSFS_DIR "/size", &cma_size) ||
        cma_size == 0ULL || !npu_paddr_range_valid(phys_addr, cma_size)) {
        uio_cleanup_ctx(ctx);
        return NPU_ERR_IO;
    }

    ctx->cma_fd = open(UDMABUF_DEFAULT_DEV, O_RDWR);
    if (ctx->cma_fd < 0) {
        uio_cleanup_ctx(ctx);
        return NPU_ERR_IO;
    }
    ctx->cma_paddr       = phys_addr;
    ctx->cma_total_bytes = (size_t)cma_size;
    ctx->cma_vaddr       = mmap(NULL, ctx->cma_total_bytes, PROT_READ | PROT_WRITE,
                                MAP_SHARED, ctx->cma_fd, 0);
    if (ctx->cma_vaddr == MAP_FAILED) {
        ctx->cma_vaddr = NULL;
        uio_cleanup_ctx(ctx);
        return NPU_ERR_NO_MEM;
    }

    ctx->sync_offset_fd  = open(UDMABUF_SYSFS_DIR "/sync_offset",     O_WRONLY);
    ctx->sync_size_fd    = open(UDMABUF_SYSFS_DIR "/sync_size",       O_WRONLY);
    ctx->sync_dir_fd     = open(UDMABUF_SYSFS_DIR "/sync_direction",  O_WRONLY);
    ctx->sync_for_dev_fd = open(UDMABUF_SYSFS_DIR "/sync_for_device", O_WRONLY);
    ctx->sync_for_cpu_fd = open(UDMABUF_SYSFS_DIR "/sync_for_cpu",    O_WRONLY);
    ctx->use_el0_dc_fastpath = (ctx->sync_offset_fd < 0 || ctx->sync_size_fd < 0 ||
                                ctx->sync_for_dev_fd < 0 || ctx->sync_for_cpu_fd < 0);

    npu_cma_pool_init(&ctx->cma_pool, ctx->cma_paddr, ctx->cma_total_bytes);

    npu_status_t rc = csu_helper_init_device(&g_uio_mmio_ops, ctx, &ctx->base.cached_caps);
    if (rc != NPU_OK) {
        uio_cleanup_ctx(ctx);
        return rc;
    }
    ctx->base.caps_valid = true;

    *out_ctx = &ctx->base;
    return NPU_OK;
}

static void uio_close(npu_hal_ctx_t *hctx) {
    uio_cleanup_ctx((uio_hal_ctx_t *)hctx);
}

static npu_status_t uio_query_caps(npu_hal_ctx_t *hctx, npu_hw_caps_t *out_caps) {
    if (hctx == NULL || out_caps == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)hctx;
    pthread_mutex_lock(&ctx->base.hw_lock);
    npu_status_t rc = csu_helper_query_caps(&g_uio_mmio_ops, ctx, out_caps);
    if (rc == NPU_OK) {
        ctx->base.cached_caps = *out_caps;
        ctx->base.caps_valid  = true;
    }
    pthread_mutex_unlock(&ctx->base.hw_lock);
    return rc;
}

static npu_status_t uio_alloc_dma(npu_hal_ctx_t *hctx, size_t size_bytes, size_t align,
                                  npu_dma_buf_t *out_buf) {
    if (hctx == NULL || out_buf == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)hctx;
    pthread_mutex_lock(&ctx->base.dma_lock);
    size_t offset = 0u;
    size_t alloc_size = 0u;
    uint64_t handle = 0ULL;
    npu_status_t rc = npu_cma_pool_alloc(&ctx->cma_pool, size_bytes, align,
                                         &offset, &alloc_size, &handle);
    if (rc == NPU_OK) {
        out_buf->cpu_vaddr  = (uint8_t *)ctx->cma_vaddr + offset;
        out_buf->dma_paddr  = ctx->cma_paddr + (uint64_t)offset;
        out_buf->size_bytes = alloc_size;
        out_buf->dmabuf_fd  = -1;
        out_buf->handle     = handle;
    }
    pthread_mutex_unlock(&ctx->base.dma_lock);
    return rc;
}

static void uio_free_dma(npu_hal_ctx_t *hctx, npu_dma_buf_t *buf) {
    if (hctx == NULL || buf == NULL || buf->handle == 0ULL) {
        return;
    }
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)hctx;
    pthread_mutex_lock(&ctx->base.dma_lock);
    (void)npu_cma_pool_free(&ctx->cma_pool, buf->handle);
    memset(buf, 0, sizeof(*buf));
    buf->dmabuf_fd = -1;
    pthread_mutex_unlock(&ctx->base.dma_lock);
}

static npu_status_t uio_trigger_udmabuf_sync(uio_hal_ctx_t *ctx, size_t rel_off, size_t len,
                                             npu_cache_dir_t dir) {
    char off_str[32];
    char sz_str[32];
    snprintf(off_str, sizeof(off_str), "%zu", rel_off);
    snprintf(sz_str, sizeof(sz_str), "%zu", len);

    if (!write_sysfs_str(ctx->sync_offset_fd, off_str) ||
        !write_sysfs_str(ctx->sync_size_fd, sz_str)) {
        return NPU_ERR_IO;
    }
    if (dir == NPU_CACHE_CLEAN || dir == NPU_CACHE_CLEAN_INVAL) {
        if (ctx->sync_dir_fd >= 0) { (void)write_sysfs_str(ctx->sync_dir_fd, "1"); }
        if (!write_sysfs_str(ctx->sync_for_dev_fd, "1")) { return NPU_ERR_IO; }
    }
    if (dir == NPU_CACHE_INVALIDATE || dir == NPU_CACHE_CLEAN_INVAL) {
        if (ctx->sync_dir_fd >= 0) { (void)write_sysfs_str(ctx->sync_dir_fd, "2"); }
        if (!write_sysfs_str(ctx->sync_for_cpu_fd, "1")) { return NPU_ERR_IO; }
    }
    return NPU_OK;
}

static npu_status_t uio_sync_cache(npu_hal_ctx_t *hctx, const npu_dma_buf_t *buf,
                                   npu_cache_dir_t dir) {
    if (hctx == NULL || buf == NULL || buf->cpu_vaddr == NULL || buf->size_bytes == 0u) {
        return NPU_ERR_INVALID_ARG;
    }
    if (dir != NPU_CACHE_CLEAN && dir != NPU_CACHE_INVALIDATE && dir != NPU_CACHE_CLEAN_INVAL) {
        return NPU_ERR_INVALID_ARG;
    }
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)hctx;
    if (buf->dma_paddr < ctx->cma_paddr ||
        (buf->dma_paddr - ctx->cma_paddr) > (uint64_t)ctx->cma_total_bytes ||
        buf->size_bytes > (ctx->cma_total_bytes - (size_t)(buf->dma_paddr - ctx->cma_paddr))) {
        return NPU_ERR_INVALID_ARG;
    }
    size_t rel_off = (size_t)(buf->dma_paddr - ctx->cma_paddr);

    if (!ctx->use_el0_dc_fastpath &&
        ctx->sync_offset_fd >= 0 && ctx->sync_size_fd >= 0 &&
        ctx->sync_for_dev_fd >= 0 && ctx->sync_for_cpu_fd >= 0) {
        /* Hold dma_lock across the stateful udmabuf0 sysfs write sequence
         * (sync_offset -> sync_size -> sync_direction -> sync_for_device/cpu)
         * to prevent concurrent thread races while preserving acyclic lock order. */
        pthread_mutex_lock(&ctx->base.dma_lock);
        npu_status_t rc = uio_trigger_udmabuf_sync(ctx, rel_off, buf->size_bytes, dir);
        pthread_mutex_unlock(&ctx->base.dma_lock);
        return rc;
    }

#if defined(__aarch64__)
    /* EL0 ARM64 cache maintenance: DC CVAC (clean) / DC CIVAC (clean+invalidate) + DSB SY.
     * NEVER use DC IVAC in EL0 userspace — ARMv8-A traps DC IVAC to EL1 with SIGILL! */
    uintptr_t line  = (uintptr_t)ctx->dcache_line_bytes;
    uintptr_t start = (uintptr_t)buf->cpu_vaddr & ~(line - 1u);
    uintptr_t end   = (uintptr_t)buf->cpu_vaddr + buf->size_bytes;
    if (dir == NPU_CACHE_CLEAN) {
        for (uintptr_t addr = start; addr < end; addr += line) {
            __asm__ volatile("dc cvac, %0" :: "r"(addr) : "memory");
        }
    } else {
        for (uintptr_t addr = start; addr < end; addr += line) {
            __asm__ volatile("dc civac, %0" :: "r"(addr) : "memory");
        }
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)rel_off;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
    return NPU_OK;
}

static npu_status_t uio_submit_and_wait(npu_hal_ctx_t *hctx, const npu_job_desc_t *job,
                                        npu_job_result_t *out_res) {
    if (hctx == NULL || job == NULL || out_res == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)hctx;
    pthread_mutex_lock(&ctx->base.hw_lock);
    npu_status_t rc = csu_helper_submit_and_wait(&g_uio_mmio_ops, ctx,
                                                 &ctx->base.cached_caps, job, out_res);
    pthread_mutex_unlock(&ctx->base.hw_lock);
    return rc;
}

static npu_status_t uio_soft_reset(npu_hal_ctx_t *hctx, uint32_t core_mask) {
    if (hctx == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    uio_hal_ctx_t *ctx = (uio_hal_ctx_t *)hctx;
    pthread_mutex_lock(&ctx->base.hw_lock);
    npu_status_t rc = csu_helper_soft_reset(&g_uio_mmio_ops, ctx, core_mask);
    pthread_mutex_unlock(&ctx->base.hw_lock);
    return rc;
}

#else /* Non-Linux host stub (e.g., macOS simulation build) */

static npu_status_t uio_open(const char *dev_path, npu_hal_ctx_t **out_ctx) {
    (void)dev_path;
    if (out_ctx != NULL) { *out_ctx = NULL; }
    return NPU_ERR_IO;
}
static void uio_close(npu_hal_ctx_t *ctx) { (void)ctx; }
static npu_status_t uio_query_caps(npu_hal_ctx_t *ctx, npu_hw_caps_t *out) {
    (void)ctx; (void)out; return NPU_ERR_IO;
}
static npu_status_t uio_alloc_dma(npu_hal_ctx_t *ctx, size_t sz, size_t al, npu_dma_buf_t *b) {
    (void)ctx; (void)sz; (void)al; (void)b; return NPU_ERR_IO;
}
static void uio_free_dma(npu_hal_ctx_t *ctx, npu_dma_buf_t *b) { (void)ctx; (void)b; }
static npu_status_t uio_sync_cache(npu_hal_ctx_t *ctx, const npu_dma_buf_t *b, npu_cache_dir_t d) {
    (void)ctx; (void)b; (void)d; return NPU_ERR_IO;
}
static npu_status_t uio_submit_and_wait(npu_hal_ctx_t *ctx, const npu_job_desc_t *j,
                                        npu_job_result_t *r) {
    (void)ctx; (void)j; (void)r; return NPU_ERR_IO;
}
static npu_status_t uio_soft_reset(npu_hal_ctx_t *ctx, uint32_t m) {
    (void)ctx; (void)m; return NPU_ERR_IO;
}

#endif /* __linux__ */

const npu_hal_ops_t npu_hal_uio_ops = {
    .open            = uio_open,
    .close           = uio_close,
    .query_caps      = uio_query_caps,
    .alloc_dma       = uio_alloc_dma,
    .free_dma        = uio_free_dma,
    .sync_cache      = uio_sync_cache,
    .submit_and_wait = uio_submit_and_wait,
    .soft_reset      = uio_soft_reset
};
