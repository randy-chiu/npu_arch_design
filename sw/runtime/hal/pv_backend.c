/* sw/runtime/hal/pv_backend.c — Polymorphic PVBackend (Persistent Python Worker + POSIX mmap)
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §2.3, §4.1, §4.2
 * Contracts: sw/runtime/include/npu_hal.h, sw/runtime/hal/npu_pv_ipc.h
 * Implements frozen npu_hal_ops_t (sw/runtime/include/npu_hal.h) and Red-Team P0-1 IPC spec.
 * Compiles and runs natively on both macOS (AppleClang) and KV260 ARM64 Linux (gcc/clang).
 */
#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "npu_hal_internal.h"
#include "npu_pv_ipc.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#define PV_DEFAULT_SHM_BYTES (64u * 1024u * 1024u)

typedef struct {
    struct npu_hal_ctx    base;
    pid_t                 worker_pid;
    int                   to_worker_fd;
    int                   from_worker_fd;
    int                   shm_fd;
    char                  shm_path[128];
    void                 *shm_base;
    size_t                shm_capacity;
    npu_cma_pool_t        shm_pool;
    npu_dma_region_t      regions[NPU_MAX_DMA_REGIONS];
    bool                  inproc_mode;
    void                 *inproc_user_ctx;
    npu_pv_inproc_exec_fn inproc_exec_fn;
} pv_hal_ctx_t;

/* Little-Endian serialization helpers (zero unaligned UB) */
static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static void put_le64(uint8_t *p, uint64_t v) {
    put_le32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    put_le32(p + 4u, (uint32_t)(v >> 32u));
}

static uint32_t get_le32(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static int32_t get_le_i32(const uint8_t *p) {
    uint32_t u = get_le32(p);
    int32_t s = 0;
    memcpy(&s, &u, sizeof(s));
    return s;
}

static uint64_t get_le64(const uint8_t *p) {
    return ((uint64_t)get_le32(p)) | ((uint64_t)get_le32(p + 4u) << 32u);
}

static int write_full(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = write(fd, p + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

static int read_full(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t recvd = 0u;
    while (recvd < len) {
        ssize_t n = read(fd, p + recvd, len - recvd);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (n == 0) {
            return -1; /* EOF: worker exited unexpectedly */
        }
        recvd += (size_t)n;
    }
    return 0;
}

static npu_status_t pv_send_frame(pv_hal_ctx_t *ctx, uint32_t msg_type,
                                  const void *payload, uint32_t payload_len) {
    uint8_t hdr[NPU_PV_HDR_BYTES];
    put_le32(hdr, msg_type);
    put_le32(hdr + 4u, payload_len);
    if (write_full(ctx->to_worker_fd, hdr, sizeof(hdr)) != 0) {
        return NPU_ERR_IO;
    }
    if (payload_len > 0u && payload != NULL) {
        if (write_full(ctx->to_worker_fd, payload, payload_len) != 0) {
            return NPU_ERR_IO;
        }
    }
    return NPU_OK;
}

static npu_status_t pv_recv_frame(pv_hal_ctx_t *ctx, uint32_t expected_rsp,
                                  void *out_payload, uint32_t expected_len) {
    uint8_t hdr[NPU_PV_HDR_BYTES];
    if (read_full(ctx->from_worker_fd, hdr, sizeof(hdr)) != 0) {
        return NPU_ERR_IO;
    }
    uint32_t msg_type = get_le32(hdr);
    uint32_t pay_len  = get_le32(hdr + 4u);
    if (msg_type != expected_rsp || pay_len != expected_len) {
        return NPU_ERR_IO;
    }
    if (pay_len > 0u && out_payload != NULL) {
        if (read_full(ctx->from_worker_fd, out_payload, pay_len) != 0) {
            return NPU_ERR_IO;
        }
    }
    return NPU_OK;
}

static void pv_parse_cfg(const char *dev_path, char *python_bin, size_t py_sz,
                         char *worker_script, size_t ws_sz,
                         size_t *out_shm_bytes, bool *out_inproc) {
    const char *env_py = getenv("NPU_PV_PYTHON");
    const char *env_ws = getenv("NPU_PV_WORKER_SCRIPT");
    snprintf(python_bin, py_sz, "%s", (env_py != NULL && env_py[0] != '\0') ? env_py : "python3");
    snprintf(worker_script, ws_sz, "%s",
             (env_ws != NULL && env_ws[0] != '\0') ? env_ws : "verif/pv_model/pv_worker.py");
    *out_shm_bytes = PV_DEFAULT_SHM_BYTES;
    *out_inproc = false;

    if (dev_path == NULL || dev_path[0] == '\0') {
        return;
    }
    const char *p = dev_path;
    while (*p != '\0') {
        const char *comma = strchr(p, ',');
        size_t tok_len = (comma != NULL) ? (size_t)(comma - p) : strlen(p);
        if (tok_len > 0u) {
            if (tok_len > 7u && strncmp(p, "worker=", 7u) == 0) {
                size_t vlen = tok_len - 7u;
                if (vlen >= ws_sz) { vlen = ws_sz - 1u; }
                memcpy(worker_script, p + 7u, vlen);
                worker_script[vlen] = '\0';
            } else if (tok_len > 7u && strncmp(p, "python=", 7u) == 0) {
                size_t vlen = tok_len - 7u;
                if (vlen >= py_sz) { vlen = py_sz - 1u; }
                memcpy(python_bin, p + 7u, vlen);
                python_bin[vlen] = '\0';
            } else if (tok_len > 7u && strncmp(p, "shm_mb=", 7u) == 0) {
                unsigned long mb = strtoul(p + 7u, NULL, 10);
                if (mb >= 1ul && mb <= 1024ul) {
                    *out_shm_bytes = (size_t)mb * 1024u * 1024u;
                }
            } else if (tok_len == 8u && strncmp(p, "inproc=1", 8u) == 0) {
                *out_inproc = true;
            }
        }
        if (comma == NULL) {
            break;
        }
        p = comma + 1;
    }
}

static npu_status_t pv_spawn_worker(pv_hal_ctx_t *ctx, const char *python_bin,
                                    const char *worker_script) {
    int to_child[2]   = { -1, -1 };
    int from_child[2] = { -1, -1 };
    if (pipe(to_child) != 0) {
        return NPU_ERR_IO;
    }
    if (pipe(from_child) != 0) {
        close(to_child[0]);
        close(to_child[1]);
        return NPU_ERR_IO;
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(to_child[0]); close(to_child[1]);
        close(from_child[0]); close(from_child[1]);
        return NPU_ERR_IO;
    }

    if (pid == 0) {
        /* Child process: wire stdin/stdout pipes and exec pv_worker.py */
        (void)dup2(to_child[0], STDIN_FILENO);
        (void)dup2(from_child[1], STDOUT_FILENO);
        close(to_child[0]); close(to_child[1]);
        close(from_child[0]); close(from_child[1]);

        char shm_size_str[32];
        snprintf(shm_size_str, sizeof(shm_size_str), "%zu", ctx->shm_capacity);

        execlp(python_bin, python_bin,
               worker_script,
               "--shm", ctx->shm_path,
               "--shm-size", shm_size_str,
               "--iter1-p1",
               (char *)NULL);
        _exit(127);
    }

    close(to_child[0]);
    close(from_child[1]);

#if defined(__APPLE__) && defined(F_SETNOSIGPIPE)
    (void)fcntl(to_child[1], F_SETNOSIGPIPE, 1);
#endif

    ctx->worker_pid     = pid;
    ctx->to_worker_fd   = to_child[1];
    ctx->from_worker_fd = from_child[0];
    return NPU_OK;
}

static npu_status_t pv_query_caps_locked(pv_hal_ctx_t *ctx, npu_hw_caps_t *out_caps) {
    if (ctx->inproc_mode) {
        memset(out_caps, 0, sizeof(*out_caps));
        out_caps->isa_ver   = 0x01010000u;
        out_caps->cap_mask  = NPU_CAP_PHASE2A2_MASK;
        out_caps->sku_geom  = 0x10400448u;
        out_caps->num_cores = NPU_GEN1_NUM_CORES;
        out_caps->l1_kb     = NPU_GEN1_L1_KB;
        out_caps->l2_kb     = NPU_GEN1_SHARED_L2_KB;
        return NPU_OK;
    }

    npu_status_t rc = pv_send_frame(ctx, NPU_PV_MSG_QUERY_CAPS, NULL, 0u);
    if (rc != NPU_OK) {
        return rc;
    }
    uint8_t rsp[NPU_PV_RSP_CAPS_BYTES];
    rc = pv_recv_frame(ctx, NPU_PV_RSP_QUERY_CAPS, rsp, sizeof(rsp));
    if (rc != NPU_OK) {
        return rc;
    }
    int32_t st = get_le_i32(rsp);
    if (st != 0) {
        return (npu_status_t)st;
    }
    out_caps->isa_ver   = get_le32(rsp + 4u);
    out_caps->cap_mask  = get_le64(rsp + 8u);
    out_caps->sku_geom  = get_le32(rsp + 16u);
    out_caps->num_cores = get_le32(rsp + 20u);
    out_caps->l1_kb     = get_le32(rsp + 24u);
    out_caps->l2_kb     = get_le32(rsp + 28u);
    return NPU_OK;
}

static void pv_cleanup_ctx(pv_hal_ctx_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    if (!ctx->inproc_mode && ctx->worker_pid > 0) {
        if (ctx->to_worker_fd >= 0) {
            (void)pv_send_frame(ctx, NPU_PV_MSG_SHUTDOWN, NULL, 0u);
            close(ctx->to_worker_fd);
            ctx->to_worker_fd = -1;
        }
        if (ctx->from_worker_fd >= 0) {
            /* Drain optional SHUTDOWN ack until worker closes stdout (avoids worker BrokenPipeError) */
            uint8_t drain[64];
            ssize_t n;
            do {
                n = read(ctx->from_worker_fd, drain, sizeof(drain));
            } while (n > 0 || (n < 0 && errno == EINTR));
            close(ctx->from_worker_fd);
            ctx->from_worker_fd = -1;
        }
        int status = 0;
        while (waitpid(ctx->worker_pid, &status, 0) < 0 && errno == EINTR) {
            /* retry */
        }
        ctx->worker_pid = -1;
    }
    if (ctx->shm_base != NULL && ctx->shm_base != MAP_FAILED) {
        munmap(ctx->shm_base, ctx->shm_capacity);
        ctx->shm_base = NULL;
    }
    if (ctx->shm_fd >= 0) {
        close(ctx->shm_fd);
        ctx->shm_fd = -1;
    }
    if (ctx->shm_path[0] != '\0') {
        unlink(ctx->shm_path);
        ctx->shm_path[0] = '\0';
    }
    pthread_mutex_destroy(&ctx->base.dma_lock);
    pthread_mutex_destroy(&ctx->base.hw_lock);
    free(ctx);
}

static npu_status_t pv_open(const char *dev_path, npu_hal_ctx_t **out_ctx) {
    if (out_ctx == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    *out_ctx = NULL;

    pv_hal_ctx_t *ctx = (pv_hal_ctx_t *)calloc(1u, sizeof(pv_hal_ctx_t));
    if (ctx == NULL) {
        return NPU_ERR_NO_MEM;
    }
    ctx->base.kind      = NPU_BACKEND_PV;
    ctx->worker_pid     = -1;
    ctx->to_worker_fd   = -1;
    ctx->from_worker_fd = -1;
    ctx->shm_fd         = -1;

    if (pthread_mutex_init(&ctx->base.hw_lock, NULL) != 0) {
        free(ctx);
        return NPU_ERR_IO;
    }
    if (pthread_mutex_init(&ctx->base.dma_lock, NULL) != 0) {
        pthread_mutex_destroy(&ctx->base.hw_lock);
        free(ctx);
        return NPU_ERR_IO;
    }

    char python_bin[256];
    char worker_script[512];
    pv_parse_cfg(dev_path, python_bin, sizeof(python_bin),
                 worker_script, sizeof(worker_script),
                 &ctx->shm_capacity, &ctx->inproc_mode);

    /* Create POSIX shared mmap backing file (cross-platform macOS & Linux ARM64) */
    snprintf(ctx->shm_path, sizeof(ctx->shm_path), "/tmp/npu_pv_shm_XXXXXX");
    ctx->shm_fd = mkstemp(ctx->shm_path);
    if (ctx->shm_fd < 0) {
        ctx->shm_path[0] = '\0';
        pv_cleanup_ctx(ctx);
        return NPU_ERR_IO;
    }
    if (ftruncate(ctx->shm_fd, (off_t)ctx->shm_capacity) != 0) {
        pv_cleanup_ctx(ctx);
        return NPU_ERR_NO_MEM;
    }
    ctx->shm_base = mmap(NULL, ctx->shm_capacity, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->shm_fd, 0);
    if (ctx->shm_base == MAP_FAILED) {
        ctx->shm_base = NULL;
        pv_cleanup_ctx(ctx);
        return NPU_ERR_NO_MEM;
    }

    npu_cma_pool_init(&ctx->shm_pool, NPU_SIM_DEFAULT_BASE, ctx->shm_capacity);

    if (!ctx->inproc_mode) {
        npu_status_t rc = pv_spawn_worker(ctx, python_bin, worker_script);
        if (rc != NPU_OK) {
            pv_cleanup_ctx(ctx);
            return rc;
        }
    }

    npu_status_t rc = pv_query_caps_locked(ctx, &ctx->base.cached_caps);
    if (rc != NPU_OK) {
        pv_cleanup_ctx(ctx);
        return rc;
    }
    ctx->base.caps_valid = true;

    *out_ctx = &ctx->base;
    return NPU_OK;
}

static void pv_close(npu_hal_ctx_t *hctx) {
    if (hctx == NULL) {
        return;
    }
    pv_cleanup_ctx((pv_hal_ctx_t *)hctx);
}

static npu_status_t pv_query_caps(npu_hal_ctx_t *hctx, npu_hw_caps_t *out_caps) {
    if (hctx == NULL || out_caps == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    pv_hal_ctx_t *ctx = (pv_hal_ctx_t *)hctx;
    pthread_mutex_lock(&ctx->base.hw_lock);
    npu_status_t rc = NPU_OK;
    if (!ctx->base.caps_valid) {
        rc = pv_query_caps_locked(ctx, &ctx->base.cached_caps);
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

static npu_status_t pv_alloc_dma(npu_hal_ctx_t *hctx, size_t size_bytes, size_t align,
                                 npu_dma_buf_t *out_buf) {
    if (hctx == NULL || out_buf == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    pv_hal_ctx_t *ctx = (pv_hal_ctx_t *)hctx;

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

    size_t offset = 0u;
    size_t alloc_size = 0u;
    uint64_t handle = 0ULL;
    npu_status_t rc = npu_cma_pool_alloc(&ctx->shm_pool, size_bytes, align,
                                         &offset, &alloc_size, &handle);
    if (rc != NPU_OK) {
        pthread_mutex_unlock(&ctx->base.dma_lock);
        return rc;
    }

    void *va = (uint8_t *)ctx->shm_base + offset;
    memset(va, 0, alloc_size);

    npu_dma_region_t *r = &ctx->regions[slot];
    r->in_use     = true;
    r->handle     = handle;
    r->dma_paddr  = NPU_SIM_DEFAULT_BASE + (uint64_t)offset;
    r->size_bytes = alloc_size;
    r->cpu_vaddr  = va;
    r->dev_shadow = NULL;
    r->shm_offset = (uint64_t)offset;

    out_buf->cpu_vaddr  = va;
    out_buf->dma_paddr  = r->dma_paddr;
    out_buf->size_bytes = alloc_size;
    out_buf->dmabuf_fd  = -1;
    out_buf->handle     = handle;

    pthread_mutex_unlock(&ctx->base.dma_lock);
    return NPU_OK;
}

static void pv_free_dma(npu_hal_ctx_t *hctx, npu_dma_buf_t *buf) {
    if (hctx == NULL || buf == NULL || buf->handle == 0ULL) {
        return;
    }
    pv_hal_ctx_t *ctx = (pv_hal_ctx_t *)hctx;
    pthread_mutex_lock(&ctx->base.dma_lock);
    for (size_t i = 0u; i < NPU_MAX_DMA_REGIONS; ++i) {
        if (ctx->regions[i].in_use && ctx->regions[i].handle == buf->handle) {
            (void)npu_cma_pool_free(&ctx->shm_pool, buf->handle);
            memset(&ctx->regions[i], 0, sizeof(ctx->regions[i]));
            break;
        }
    }
    memset(buf, 0, sizeof(*buf));
    buf->dmabuf_fd = -1;
    pthread_mutex_unlock(&ctx->base.dma_lock);
}

static npu_status_t pv_sync_cache(npu_hal_ctx_t *hctx, const npu_dma_buf_t *buf,
                                  npu_cache_dir_t dir) {
    if (hctx == NULL || buf == NULL || buf->cpu_vaddr == NULL || buf->size_bytes == 0u) {
        return NPU_ERR_INVALID_ARG;
    }
    if (dir != NPU_CACHE_CLEAN && dir != NPU_CACHE_INVALIDATE && dir != NPU_CACHE_CLEAN_INVAL) {
        return NPU_ERR_INVALID_ARG;
    }
    /* POSIX MAP_SHARED file mapping is coherent across Host & pv_worker.py on same OS */
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return NPU_OK;
}

static npu_status_t pv_validate_job(const npu_hw_caps_t *caps, const npu_job_desc_t *job) {
    if ((caps->cap_mask & NPU_CAP_BIT_INT8) == 0ULL) {
        return NPU_ERR_CAP_MISMATCH;
    }
    uint32_t valid_cores = (caps->num_cores >= 32u) ? 0xFFFFFFFFu : ((1u << caps->num_cores) - 1u);
    if (job->core_mask == 0u || (job->core_mask & ~valid_cores) != 0u) {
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
        if (job->ext_base[k] != 0ULL) {
            if ((job->ext_base[k] & (NPU_DMA_MIN_ALIGN - 1u)) != 0ULL ||
                job->ext_base[k] >= NPU_DMA_ADDR_LIMIT) {
                return NPU_ERR_INVALID_ARG;
            }
        }
    }
    return NPU_OK;
}

static npu_status_t pv_submit_and_wait(npu_hal_ctx_t *hctx, const npu_job_desc_t *job,
                                       npu_job_result_t *out_res) {
    if (hctx == NULL || job == NULL || out_res == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));
    pv_hal_ctx_t *ctx = (pv_hal_ctx_t *)hctx;

    pthread_mutex_lock(&ctx->base.hw_lock);
    npu_status_t rc = pv_validate_job(&ctx->base.cached_caps, job);
    if (rc != NPU_OK) {
        pthread_mutex_unlock(&ctx->base.hw_lock);
        return rc;
    }

    /* Snapshot active DMA regions under dma_lock (strict hierarchy: hw_lock -> dma_lock) */
    npu_dma_region_t snap[NPU_MAX_DMA_REGIONS];
    uint32_t num_regions = 0u;
    pthread_mutex_lock(&ctx->base.dma_lock);
    for (size_t i = 0u; i < NPU_MAX_DMA_REGIONS; ++i) {
        if (ctx->regions[i].in_use) {
            snap[num_regions++] = ctx->regions[i];
        }
    }
    pthread_mutex_unlock(&ctx->base.dma_lock);

    if (ctx->inproc_mode) {
        if (ctx->inproc_exec_fn == NULL) {
            pthread_mutex_unlock(&ctx->base.hw_lock);
            return NPU_ERR_IO;
        }
        npu_pv_mem_view_t views[NPU_MAX_DMA_REGIONS];
        for (uint32_t i = 0u; i < num_regions; ++i) {
            views[i].dma_paddr  = snap[i].dma_paddr;
            views[i].size_bytes = snap[i].size_bytes;
            views[i].cpu_vaddr  = snap[i].cpu_vaddr;
        }
        rc = ctx->inproc_exec_fn(ctx->inproc_user_ctx, job, views, num_regions, out_res);
        pthread_mutex_unlock(&ctx->base.hw_lock);
        return rc;
    }

    /* Pack P0-1 SUBMIT_JOB frame: 88B fixed + 24B * num_regions */
    uint32_t pay_len = NPU_PV_REQ_SUBMIT_FIXED + num_regions * NPU_PV_REGION_DESC_BYTES;
    uint8_t *payload = (uint8_t *)malloc(pay_len);
    if (payload == NULL) {
        pthread_mutex_unlock(&ctx->base.hw_lock);
        return NPU_ERR_NO_MEM;
    }

    uint32_t eff_timeout = (job->timeout_ms > 0u) ? job->timeout_ms : NPU_DEFAULT_TIMEOUT_MS;
    put_le32(payload + 0u,  job->core_mask);
    put_le64(payload + 4u,  job->cmd_paddr);
    put_le32(payload + 12u, job->cmd_len_bytes);
    put_le32(payload + 16u, eff_timeout);
    for (uint32_t k = 0u; k < NPU_EXT_BASE_SLOTS; ++k) {
        put_le64(payload + 20u + k * 8u, job->ext_base[k]);
    }
    put_le32(payload + 84u, num_regions);
    for (uint32_t i = 0u; i < num_regions; ++i) {
        uint8_t *rp = payload + NPU_PV_REQ_SUBMIT_FIXED + i * NPU_PV_REGION_DESC_BYTES;
        put_le64(rp + 0u,  snap[i].dma_paddr);
        put_le64(rp + 8u,  (uint64_t)snap[i].size_bytes);
        put_le64(rp + 16u, snap[i].shm_offset);
    }

    rc = pv_send_frame(ctx, NPU_PV_MSG_SUBMIT_JOB, payload, pay_len);
    free(payload);
    if (rc != NPU_OK) {
        pthread_mutex_unlock(&ctx->base.hw_lock);
        return rc;
    }

    uint8_t rsp[NPU_PV_RSP_SUBMIT_BYTES];
    rc = pv_recv_frame(ctx, NPU_PV_RSP_SUBMIT_JOB, rsp, sizeof(rsp));
    if (rc != NPU_OK) {
        pthread_mutex_unlock(&ctx->base.hw_lock);
        return rc;
    }

    int32_t status = get_le_i32(rsp + 0u);
    out_res->total_cycles = get_le64(rsp + 4u);
    for (uint32_t p = 0u; p < 5u; ++p) {
        out_res->pipe_busy[p] = get_le32(rsp + 12u + p * 4u);
    }
    out_res->comp_code  = get_le32(rsp + 32u);
    out_res->irq_status = get_le32(rsp + 36u);
    out_res->fault_pc   = get_le32(rsp + 40u);

    pthread_mutex_unlock(&ctx->base.hw_lock);
    return (npu_status_t)status;
}

static npu_status_t pv_soft_reset(npu_hal_ctx_t *hctx, uint32_t core_mask) {
    if (hctx == NULL) {
        return NPU_ERR_INVALID_ARG;
    }
    uint32_t rst_word = 0u;
    if (core_mask == 0u || core_mask == 0xFFFFFFFFu || (core_mask & CSU_SOFT_RESET_GLOBAL) != 0u) {
        rst_word = CSU_SOFT_RESET_GLOBAL;
    } else if ((core_mask & ~CSU_SOFT_RESET_CORE_MASK) != 0u) {
        return NPU_ERR_INVALID_ARG;
    } else {
        rst_word = core_mask & CSU_SOFT_RESET_CORE_MASK;
    }

    pv_hal_ctx_t *ctx = (pv_hal_ctx_t *)hctx;
    pthread_mutex_lock(&ctx->base.hw_lock);
    if (ctx->inproc_mode) {
        pthread_mutex_unlock(&ctx->base.hw_lock);
        return NPU_OK;
    }

    uint8_t req[NPU_PV_REQ_RESET_BYTES];
    put_le32(req, rst_word);
    npu_status_t rc = pv_send_frame(ctx, NPU_PV_MSG_SOFT_RESET, req, sizeof(req));
    if (rc == NPU_OK) {
        uint8_t rsp[NPU_PV_RSP_RESET_BYTES];
        rc = pv_recv_frame(ctx, NPU_PV_RSP_SOFT_RESET, rsp, sizeof(rsp));
        if (rc == NPU_OK) {
            rc = (npu_status_t)get_le_i32(rsp);
        }
    }
    pthread_mutex_unlock(&ctx->base.hw_lock);
    return rc;
}

npu_status_t npu_pv_set_inproc_callback(npu_hal_ctx_t *ctx, void *user_ctx,
                                        npu_pv_inproc_exec_fn fn) {
    if (ctx == NULL || ctx->kind != NPU_BACKEND_PV) {
        return NPU_ERR_INVALID_ARG;
    }
    pv_hal_ctx_t *pv = (pv_hal_ctx_t *)ctx;
    pthread_mutex_lock(&pv->base.hw_lock);
    pv->inproc_user_ctx = user_ctx;
    pv->inproc_exec_fn  = fn;
    pthread_mutex_unlock(&pv->base.hw_lock);
    return NPU_OK;
}

const npu_hal_ops_t npu_hal_pv_ops = {
    .open            = pv_open,
    .close           = pv_close,
    .query_caps      = pv_query_caps,
    .alloc_dma       = pv_alloc_dma,
    .free_dma        = pv_free_dma,
    .sync_cache      = pv_sync_cache,
    .submit_and_wait = pv_submit_and_wait,
    .soft_reset      = pv_soft_reset
};
