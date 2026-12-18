/* sw/runtime/tests/test_runtime_unit.cpp — Comprehensive Wave 2A Unit & Parity Self-Tests
 * Covers UT-RT-01 through UT-RT-09 from sw/runtime/docs/p1_runtime_hal_lld.md §6.
 */
#include "npu_hal.h"
#include "npu_crc32.h"
#include "npub_loader.h"
#include "npu_hal_internal.h"
#include "npu_pv_ipc.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fail; \
        return; \
    } \
} while (0)

#define EXPECT_EQ(a, b) do { \
    auto _a = (a); auto _b = (b); \
    if (_a != _b) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s (%lld) != %s (%lld)\n", \
                     __FILE__, __LINE__, #a, (long long)_a, #b, (long long)_b); \
        ++g_fail; \
        return; \
    } \
} while (0)

static void put_le16(uint8_t *p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}
static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}
static void put_le64(uint8_t *p, uint64_t v) {
    put_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    put_le32(p + 4, static_cast<uint32_t>(v >> 32u));
}

/* Helper to construct a valid 128B-header .npub blob matching sw/compiler/ir/npub_format.py */
static std::vector<uint8_t> build_npub(uint64_t cmd_word0,
                                       const std::vector<uint8_t> &wgt,
                                       const std::vector<uint8_t> &cnst,
                                       uint64_t req_cap = NPU_CAP_BIT_INT8,
                                       uint64_t arena_size = 0ULL,
                                       uint64_t kv_size = 0ULL,
                                       uint16_t isa_major = 1u) {
    std::vector<uint8_t> cmd(16u, 0u);
    put_le64(cmd.data(), cmd_word0);
    auto align64 = [](size_t n) { return (n + 63u) & ~static_cast<size_t>(63u); };

    uint64_t cmd_off = 128ULL;
    size_t cmd_pad = align64(cmd.size()) - cmd.size();
    uint64_t wgt_off = cmd_off + cmd.size() + cmd_pad;
    size_t wgt_pad = align64(wgt.size()) - wgt.size();
    uint64_t const_off = wgt_off + wgt.size() + wgt_pad;

    std::vector<uint8_t> payload;
    payload.insert(payload.end(), cmd.begin(), cmd.end());
    payload.insert(payload.end(), cmd_pad, 0u);
    payload.insert(payload.end(), wgt.begin(), wgt.end());
    payload.insert(payload.end(), wgt_pad, 0u);
    payload.insert(payload.end(), cnst.begin(), cnst.end());

    uint32_t payload_crc = npu_crc32_ieee(payload.data(), payload.size());

    std::vector<uint8_t> blob(128u, 0u);
    std::memcpy(blob.data(), "NPUB", 4u);
    put_le16(blob.data() + 4, isa_major);
    put_le16(blob.data() + 6, 0u);
    put_le64(blob.data() + 8, req_cap);
    put_le64(blob.data() + 16, cmd_off);
    put_le64(blob.data() + 24, cmd.size());
    put_le64(blob.data() + 32, wgt_off);
    put_le64(blob.data() + 40, wgt.size());
    put_le64(blob.data() + 48, const_off);
    put_le64(blob.data() + 56, cnst.size());
    put_le64(blob.data() + 64, arena_size);
    put_le64(blob.data() + 72, kv_size);
    put_le32(blob.data() + 80, 0u);
    put_le32(blob.data() + 84, payload_crc);

    uint32_t hdr_crc = npu_crc32_ieee(blob.data(), 128u);
    put_le32(blob.data() + 80, hdr_crc);

    blob.insert(blob.end(), payload.begin(), payload.end());
    return blob;
}

static void ut_rt_01_crc32_and_python_fixture(const char *fixture_path) {
    EXPECT_EQ(npu_crc32_ieee("", 0u), 0u);
    EXPECT_EQ(npu_crc32_ieee("123456789", 9u), 0xCBF43926u);

    /* Cross-check real .npub packed by sw/compiler/ir/npub_format.py (zlib.crc32) */
    std::ifstream ifs(fixture_path, std::ios::binary);
    EXPECT_TRUE(ifs.good());
    std::vector<uint8_t> py_blob((std::istreambuf_iterator<char>(ifs)),
                                 std::istreambuf_iterator<char>());
    EXPECT_TRUE(py_blob.size() >= 128u);

    npu_hw_caps_t caps = { 0x01010000u, NPU_CAP_BIT_INT8, 0x10400448u, 1u, 256u, 0u };
    npub_header_t hdr;
    EXPECT_EQ(npub_parse_and_validate(py_blob.data(), py_blob.size(), &caps, &hdr), NPU_OK);
    EXPECT_EQ(hdr.isa_major, 1u);
    EXPECT_EQ(hdr.cmd_size, 16ULL);
    EXPECT_EQ(hdr.wgt_size, 64ULL);
    EXPECT_EQ(hdr.const_size, 64ULL);
    EXPECT_EQ(hdr.arena_size, 256ULL);
    EXPECT_EQ(hdr.kv_size, 128ULL);
    ++g_pass;
}

static void ut_rt_02_and_03_npub_loader_positive_and_negative() {
    npu_hw_caps_t caps = { 0x01010000u, NPU_CAP_BIT_INT8, 0x10400448u, 1u, 256u, 0u };
    npub_header_t hdr;

    /* Empty wgt/const/arena/kv must succeed */
    auto min_blob = build_npub(0xDEADBEEF00000001ULL, {}, {});
    EXPECT_EQ(npub_parse_and_validate(min_blob.data(), min_blob.size(), &caps, &hdr), NPU_OK);
    EXPECT_EQ(hdr.wgt_size, 0ULL);

    /* 1. Truncated < 128B */
    EXPECT_EQ(npub_parse_and_validate(min_blob.data(), 64u, &caps, &hdr), NPU_ERR_INVALID_ARG);

    /* 2. Bad magic */
    auto bad_magic = min_blob;
    bad_magic[0] = 'X';
    EXPECT_EQ(npub_parse_and_validate(bad_magic.data(), bad_magic.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

    /* 3. Flipped header bit (CRC32 mismatch) */
    auto bad_hcrc = min_blob;
    bad_hcrc[127] ^= 0x01u;
    EXPECT_EQ(npub_parse_and_validate(bad_hcrc.data(), bad_hcrc.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

    /* 4. Flipped payload bit (CRC32 mismatch) */
    auto bad_pcrc = min_blob;
    bad_pcrc.back() ^= 0x80u;
    EXPECT_EQ(npub_parse_and_validate(bad_pcrc.data(), bad_pcrc.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

    /* 5. Unaligned section offset (with recomputed valid CRCs) */
    auto unaligned = min_blob;
    put_le64(unaligned.data() + 16, 132ULL); /* not 64B aligned */
    put_le32(unaligned.data() + 80, 0u);
    put_le32(unaligned.data() + 80, npu_crc32_ieee(unaligned.data(), 128u));
    EXPECT_EQ(npub_parse_and_validate(unaligned.data(), unaligned.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

    /* 6. Integer overflow in offset + size */
    auto overflow = min_blob;
    put_le64(overflow.data() + 40, 0xFFFFFFFFFFFFFFF0ULL);
    put_le32(overflow.data() + 80, 0u);
    put_le32(overflow.data() + 80, npu_crc32_ieee(overflow.data(), 128u));
    EXPECT_EQ(npub_parse_and_validate(overflow.data(), overflow.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

    /* 7. cmd_size not a multiple of 8 bytes */
    auto bad_cmd_sz = min_blob;
    put_le64(bad_cmd_sz.data() + 24, 12ULL);
    put_le32(bad_cmd_sz.data() + 80, 0u);
    put_le32(bad_cmd_sz.data() + 80, npu_crc32_ieee(bad_cmd_sz.data(), 128u));
    EXPECT_EQ(npub_parse_and_validate(bad_cmd_sz.data(), bad_cmd_sz.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

    /* 8. Capability mismatch (requests W4A8 on INT8-only hardware) */
    auto cap_miss = build_npub(0xDEADBEEF00000001ULL, {}, {}, NPU_CAP_BIT_INT8 | NPU_CAP_BIT_W4A8);
    EXPECT_EQ(npub_parse_and_validate(cap_miss.data(), cap_miss.size(), &caps, &hdr), NPU_ERR_CAP_MISMATCH);

    /* 9. ISA major mismatch */
    auto isa_miss = build_npub(0xDEADBEEF00000001ULL, {}, {}, NPU_CAP_BIT_INT8, 0ULL, 0ULL, 2u);
    EXPECT_EQ(npub_parse_and_validate(isa_miss.data(), isa_miss.size(), &caps, &hdr), NPU_ERR_CAP_MISMATCH);

    ++g_pass;
}

static void ut_rt_04_and_05_sim_backend_mmio_faults_and_reset() {
    npu_runtime_ctx_t *ctx = nullptr;
    EXPECT_EQ(npu_ctx_create(&npu_hal_sim_ops, "phys_k0=8,axi_check=1", &ctx), NPU_OK);

    /* Load valid model with weights + arena + const */
    std::vector<uint8_t> wgt(64u, 7u);
    std::vector<uint8_t> cnst(64u, 3u);
    auto good_blob = build_npub(0xDEADBEEF00000001ULL, wgt, cnst, NPU_CAP_BIT_INT8, 256ULL, 0ULL);

    npu_model_t *model = nullptr;
    EXPECT_EQ(npu_model_load(ctx, good_blob.data(), good_blob.size(), &model), NPU_OK);

    /* Allocate I/O buffers via SimBackend (>4GB 48-bit physical addresses!) */
    npu_hal_ctx_t *hctx = nullptr;
    EXPECT_EQ(npu_hal_sim_ops.open("phys_k0=8", &hctx), NPU_OK);
    npu_hal_sim_ops.close(hctx);

    /* Use runtime's own HAL context via a dedicated SimBackend test for all 6 faults + timeout */
    EXPECT_EQ(npu_hal_sim_ops.open("phys_k0=8", &hctx), NPU_OK);
    npu_hw_caps_t caps;
    EXPECT_EQ(npu_hal_sim_ops.query_caps(hctx, &caps), NPU_OK);
    EXPECT_EQ(caps.isa_ver, 0x01010000u);
    EXPECT_EQ(caps.cap_mask, NPU_CAP_BIT_INT8);
    EXPECT_EQ(caps.sku_geom, 0x10400448u);
    EXPECT_EQ(caps.num_cores, 1u);
    EXPECT_EQ(caps.l1_kb, 256u);
    EXPECT_EQ(caps.l2_kb, 0u);

    npu_dma_buf_t cmd_buf, in_buf, out_buf;
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &cmd_buf), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &in_buf), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &out_buf), NPU_OK);

    /* Verify >4GB 48-bit physical addresses & 64B alignment */
    EXPECT_TRUE(cmd_buf.dma_paddr >= 0x000100000000ULL);
    EXPECT_EQ(cmd_buf.dma_paddr & 63ULL, 0ULL);
    EXPECT_TRUE(in_buf.dma_paddr >= 0x000100000000ULL);
    EXPECT_TRUE(out_buf.dma_paddr >= 0x000100000000ULL);

    /* Test all 6 hardware fault bits (b1..b5 -> HW_FAULT, b6 WDT -> TIMEOUT) + host timeout */
    for (uint32_t bit = 1u; bit <= 6u; ++bit) {
        put_le64(static_cast<uint8_t *>(cmd_buf.cpu_vaddr), 0xFA00000000000000ULL | bit);
        npu_job_desc_t job;
        std::memset(&job, 0, sizeof(job));
        job.core_mask     = 0x1u;
        job.cmd_paddr     = cmd_buf.dma_paddr;
        job.cmd_len_bytes = 16u;
        job.ext_base[4]   = in_buf.dma_paddr;
        job.ext_base[5]   = out_buf.dma_paddr;
        job.timeout_ms    = 100u;

        npu_job_result_t res;
        npu_status_t st = npu_hal_sim_ops.submit_and_wait(hctx, &job, &res);
        EXPECT_EQ(st, (bit == 6u) ? NPU_ERR_TIMEOUT : NPU_ERR_HW_FAULT);
        EXPECT_EQ(res.irq_status, (1u << bit));
        EXPECT_EQ(res.fault_pc, 0x100u + bit);
    }

    /* Host timeout test -> must auto soft_reset and recover cleanly */
    put_le64(static_cast<uint8_t *>(cmd_buf.cpu_vaddr), 0xFA000000000000FFULL);
    npu_job_desc_t hang_job;
    std::memset(&hang_job, 0, sizeof(hang_job));
    hang_job.core_mask     = 0x1u;
    hang_job.cmd_paddr     = cmd_buf.dma_paddr;
    hang_job.cmd_len_bytes = 16u;
    hang_job.timeout_ms    = 10u;
    npu_job_result_t hang_res;
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &hang_job, &hang_res), NPU_ERR_TIMEOUT);
    EXPECT_EQ(hang_res.fault_pc, 0x42u);

    /* Explicit global soft_reset (0x8000_0000) clears IRQ_ENABLE in HW; driver must re-arm it! */
    EXPECT_EQ(npu_hal_sim_ops.soft_reset(hctx, CSU_SOFT_RESET_GLOBAL), NPU_OK);

    /* Immediately submit a healthy job after faults + global reset -> must succeed! */
    put_le64(static_cast<uint8_t *>(cmd_buf.cpu_vaddr), 0xDEADBEEF00000001ULL);
    for (size_t i = 0u; i < 64u; ++i) {
        static_cast<uint8_t *>(in_buf.cpu_vaddr)[i] = static_cast<uint8_t>(i);
    }
    npu_job_desc_t ok_job;
    std::memset(&ok_job, 0, sizeof(ok_job));
    ok_job.core_mask     = 0x1u;
    ok_job.cmd_paddr     = cmd_buf.dma_paddr;
    ok_job.cmd_len_bytes = 16u;
    ok_job.ext_base[4]   = in_buf.dma_paddr;
    ok_job.ext_base[5]   = out_buf.dma_paddr;
    ok_job.timeout_ms    = 100u;

    npu_job_result_t ok_res;
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &ok_job, &ok_res), NPU_OK);
    EXPECT_EQ(ok_res.comp_code, 0x1234u);
    EXPECT_EQ(ok_res.total_cycles, 100ULL);
    EXPECT_EQ(ok_res.pipe_busy[2], 40u);
    EXPECT_EQ(static_cast<uint8_t *>(out_buf.cpu_vaddr)[5], 5u);

    /* Out-of-bounds guard-gap DMA -> AXI DECERR -> AXI_BUS_ERR fault */
    put_le64(static_cast<uint8_t *>(cmd_buf.cpu_vaddr), 0xFA000000000000EEULL);
    npu_job_result_t oob_res;
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &ok_job, &oob_res), NPU_ERR_HW_FAULT);
    EXPECT_EQ(oob_res.irq_status, NPU_IRQ_BIT_AXI_BUS_ERR);

    npu_hal_sim_ops.free_dma(hctx, &out_buf);
    npu_hal_sim_ops.free_dma(hctx, &in_buf);
    npu_hal_sim_ops.free_dma(hctx, &cmd_buf);
    npu_hal_sim_ops.close(hctx);

    npu_model_unload(model);
    npu_ctx_destroy(ctx);
    ++g_pass;
}

static void ut_rt_06_session_run_kv_bind_and_seq_pos_latency() {
    /* Use PV inproc mode with a lightweight mock callback to verify < 5 us seq_pos host path
     * and full npu_ctx / npu_model / npu_kv_bind_table / npu_session_run lifecycle. */
    struct InprocState {
        uint32_t last_seq_pos = 0u;
        uint32_t last_max_seq = 0u;
        uint64_t last_kv_paddr = 0ULL;
        uint32_t calls = 0u;
    } st;

    auto exec_cb = [](void *uctx, const npu_job_desc_t *job,
                      const npu_pv_mem_view_t *regions, size_t nreg,
                      npu_job_result_t *res) -> npu_status_t {
        auto *s = static_cast<InprocState *>(uctx);
        s->calls++;
        s->last_kv_paddr = job->ext_base[2];
        for (size_t i = 0u; i < nreg; ++i) {
            if (regions[i].dma_paddr == job->ext_base[3]) {
                const auto *slot = static_cast<const npu_ctrl_slot_t *>(regions[i].cpu_vaddr);
                s->last_seq_pos = slot->seq_pos;
                s->last_max_seq = slot->max_seq_len;
            }
        }
        res->total_cycles = 42ULL;
        res->comp_code = 0x0000u;
        res->irq_status = NPU_IRQ_BIT_ALL_DONE;
        return NPU_OK;
    };

    npu_hal_ctx_t *pv_hctx = nullptr;
    EXPECT_EQ(npu_hal_pv_ops.open("inproc=1,shm_mb=2", &pv_hctx), NPU_OK);
    EXPECT_EQ(npu_pv_set_inproc_callback(pv_hctx, &st, exec_cb), NPU_OK);

    /* Wrap through full Runtime API via custom thin ops forwarding to pv_hctx */
    static npu_hal_ctx_t *g_shared_hctx = nullptr;
    g_shared_hctx = pv_hctx;
    npu_hal_ops_t wrap_ops = npu_hal_pv_ops;
    wrap_ops.open  = [](const char *, npu_hal_ctx_t **out) -> npu_status_t { *out = g_shared_hctx; return NPU_OK; };
    wrap_ops.close = [](npu_hal_ctx_t *) {};

    npu_runtime_ctx_t *rctx = nullptr;
    EXPECT_EQ(npu_ctx_create(&wrap_ops, "inproc=1", &rctx), NPU_OK);

    auto blob = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 2u), {},
                           NPU_CAP_BIT_INT8, 128ULL, 256ULL);
    npu_model_t *model = nullptr;
    EXPECT_EQ(npu_model_load(rctx, blob.data(), blob.size(), &model), NPU_OK);

    npu_dma_buf_t kv_ext, in_buf, out_buf;
    EXPECT_EQ(npu_hal_pv_ops.alloc_dma(pv_hctx, 512u, 64u, &kv_ext), NPU_OK);
    EXPECT_EQ(npu_hal_pv_ops.alloc_dma(pv_hctx, 64u, 64u, &in_buf), NPU_OK);
    EXPECT_EQ(npu_hal_pv_ops.alloc_dma(pv_hctx, 64u, 64u, &out_buf), NPU_OK);

    /* Bind external KV table (must replace & free internal pre-allocated KV) */
    EXPECT_EQ(npu_kv_bind_table(model, &kv_ext, 2048u), NPU_OK);

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t pos = 0u; pos < 100u; ++pos) {
        npu_job_result_t res;
        EXPECT_EQ(npu_session_run(model, &in_buf, &out_buf, pos, &res), NPU_OK);
        EXPECT_EQ(st.last_seq_pos, pos);
        EXPECT_EQ(st.last_max_seq, 2048u);
        EXPECT_EQ(st.last_kv_paddr, kv_ext.dma_paddr);
    }
    auto t1 = std::chrono::steady_clock::now();
    double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 100.0;
    std::printf("  [perf] npu_session_run avg host seq_pos path = %.2f us (< 5.00 us gate)\n", avg_us);
    EXPECT_TRUE(avg_us < 5.0);
    EXPECT_EQ(st.calls, 100u);

    npu_model_unload(model);
    npu_ctx_destroy(rctx);
    npu_hal_pv_ops.free_dma(pv_hctx, &out_buf);
    npu_hal_pv_ops.free_dma(pv_hctx, &in_buf);
    npu_hal_pv_ops.free_dma(pv_hctx, &kv_ext);
    npu_hal_pv_ops.close(pv_hctx);
    ++g_pass;
}

static void ut_rt_07_strict_cache_and_48b_allocator_edges() {
    npu_hal_ctx_t *hctx = nullptr;
    EXPECT_EQ(npu_hal_sim_ops.open("phys_k0=2,strict_cache=1", &hctx), NPU_OK);

    /* Edge validation: 0 size and non-pow2 align must fail; size=13 rounds up to 64B */
    npu_dma_buf_t bad_buf, small_buf, cmd_buf, in_buf, out_buf;
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 0u, 64u, &bad_buf), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 48u, &bad_buf), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 13u, 16u, &small_buf), NPU_OK);
    EXPECT_EQ(small_buf.size_bytes, 64u);
    EXPECT_EQ(small_buf.dma_paddr & 63ULL, 0ULL);

    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &cmd_buf), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &in_buf), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &out_buf), NPU_OK);

    put_le64(static_cast<uint8_t *>(cmd_buf.cpu_vaddr), 0xDEADBEEF00000001ULL);
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &cmd_buf, NPU_CACHE_CLEAN), NPU_OK);

    /* Write input to CPU vaddr WITHOUT calling sync_cache(CLEAN):
     * strict_cache=1 dev_shadow holds poison 0xA5, so output must see 0xA5 instead of 0x11! */
    std::memset(in_buf.cpu_vaddr, 0x11, 64u);
    npu_job_desc_t job;
    std::memset(&job, 0, sizeof(job));
    job.core_mask     = 0x1u;
    job.cmd_paddr     = cmd_buf.dma_paddr;
    job.cmd_len_bytes = 16u;
    job.ext_base[4]   = in_buf.dma_paddr;
    job.ext_base[5]   = out_buf.dma_paddr;
    job.timeout_ms    = 100u;

    npu_job_result_t res;
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &job, &res), NPU_OK);
    EXPECT_EQ(res.total_cycles, 200ULL); /* phys_k0=2 folding reflected in cycle count */
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &out_buf, NPU_CACHE_INVALIDATE), NPU_OK);
    EXPECT_EQ(static_cast<uint8_t *>(out_buf.cpu_vaddr)[0], 0xA5u); /* Caught missing CLEAN! */

    /* Now properly CLEAN input -> output sees exact 0x11! */
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &in_buf, NPU_CACHE_CLEAN), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &job, &res), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &out_buf, NPU_CACHE_INVALIDATE), NPU_OK);
    EXPECT_EQ(static_cast<uint8_t *>(out_buf.cpu_vaddr)[0], 0x11u);

    npu_hal_sim_ops.free_dma(hctx, &out_buf);
    npu_hal_sim_ops.free_dma(hctx, &in_buf);
    npu_hal_sim_ops.free_dma(hctx, &cmd_buf);
    npu_hal_sim_ops.free_dma(hctx, &small_buf);
    npu_hal_sim_ops.close(hctx);
    ++g_pass;
}

static void ut_rt_08_pv_worker_ipc_and_cross_backend_parity(const char *fixture_path,
                                                            const char *worker_path) {
    /* Load real Python-packed .npub fixture into BOTH PVBackend (real Python subprocess + mmap)
     * and SimBackend (K0=8 & K0=2) in the SAME PROCESS and assert bit-exact output parity! */
    std::ifstream ifs(fixture_path, std::ios::binary);
    EXPECT_TRUE(ifs.good());
    std::vector<uint8_t> npub((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());

    std::string pv_cfg = std::string("worker=") + worker_path + ",shm_mb=4";
    npu_runtime_ctx_t *pv_ctx = nullptr;
    npu_runtime_ctx_t *sim8_ctx = nullptr;
    npu_runtime_ctx_t *sim2_ctx = nullptr;

    EXPECT_EQ(npu_ctx_create(&npu_hal_pv_ops, pv_cfg.c_str(), &pv_ctx), NPU_OK);
    EXPECT_EQ(npu_ctx_create(&npu_hal_sim_ops, "phys_k0=8,strict_cache=1", &sim8_ctx), NPU_OK);
    EXPECT_EQ(npu_ctx_create(&npu_hal_sim_ops, "phys_k0=2,strict_cache=1", &sim2_ctx), NPU_OK);

    npu_model_t *pv_m = nullptr, *s8_m = nullptr, *s2_m = nullptr;
    EXPECT_EQ(npu_model_load(pv_ctx, npub.data(), npub.size(), &pv_m), NPU_OK);
    EXPECT_EQ(npu_model_load(sim8_ctx, npub.data(), npub.size(), &s8_m), NPU_OK);
    EXPECT_EQ(npu_model_load(sim2_ctx, npub.data(), npub.size(), &s2_m), NPU_OK);

    /* Full Runtime C API end-to-end parity: PVBackend == SimBackend(K0=8) == SimBackend(K0=2) */
    auto run_runtime_e2e = [&](const npu_hal_ops_t *ops, npu_runtime_ctx_t *rctx,
                               npu_model_t *m, std::vector<uint8_t> &out_vec,
                               npu_job_result_t &res) {
        npu_hal_ctx_t *h = npu_runtime_get_hal_ctx(rctx);
        EXPECT_TRUE(h != nullptr);
        npu_dma_buf_t inb, outb;
        EXPECT_EQ(ops->alloc_dma(h, 64u, 64u, &inb), NPU_OK);
        EXPECT_EQ(ops->alloc_dma(h, 64u, 64u, &outb), NPU_OK);
        for (size_t i = 0u; i < 64u; ++i) {
            static_cast<uint8_t *>(inb.cpu_vaddr)[i] = static_cast<uint8_t>((i * 3u + 1u) & 0xFFu);
        }
        EXPECT_EQ(npu_session_run(m, &inb, &outb, 13u, &res), NPU_OK);
        out_vec.assign(static_cast<uint8_t *>(outb.cpu_vaddr),
                       static_cast<uint8_t *>(outb.cpu_vaddr) + 64u);
        ops->free_dma(h, &outb);
        ops->free_dma(h, &inb);
    };

    std::vector<uint8_t> out_pv, out_s8, out_s2;
    npu_job_result_t r_pv, r_s8, r_s2;
    run_runtime_e2e(&npu_hal_pv_ops, pv_ctx, pv_m, out_pv, r_pv);
    run_runtime_e2e(&npu_hal_sim_ops, sim8_ctx, s8_m, out_s8, r_s8);
    run_runtime_e2e(&npu_hal_sim_ops, sim2_ctx, s2_m, out_s2, r_s2);

    EXPECT_TRUE(out_pv == out_s8);
    EXPECT_TRUE(out_s8 == out_s2);
    EXPECT_EQ(out_pv[0], static_cast<uint8_t>(1u + 7u + 13u));
    EXPECT_EQ(r_pv.comp_code, r_s8.comp_code);
    EXPECT_EQ(r_s8.total_cycles, 100ULL);
    EXPECT_EQ(r_s2.total_cycles, 200ULL);

    /* Test PVBackend SOFT_RESET P0-1 global mask 0x8000_0000 */
    npu_hal_ctx_t *h_pv = npu_runtime_get_hal_ctx(pv_ctx);
    EXPECT_EQ(npu_hal_pv_ops.soft_reset(h_pv, 0u), NPU_OK);
    EXPECT_EQ(npu_hal_pv_ops.soft_reset(h_pv, 0x1u), NPU_OK);
    EXPECT_EQ(npu_hal_pv_ops.soft_reset(h_pv, CSU_SOFT_RESET_GLOBAL), NPU_OK);

    npu_model_unload(s2_m);
    npu_model_unload(s8_m);
    npu_model_unload(pv_m);
    npu_ctx_destroy(sim2_ctx);
    npu_ctx_destroy(sim8_ctx);
    npu_ctx_destroy(pv_ctx);
    ++g_pass;
}

static void ut_rt_09_cma_pool_suballocator() {
    npu_cma_pool_t pool;
    npu_cma_pool_init(&pool, 0x0000000800000000ULL, 1024u);

    size_t off1 = 0u, sz1 = 0u, off2 = 0u, sz2 = 0u, off3 = 0u, sz3 = 0u;
    uint64_t h1 = 0ULL, h2 = 0ULL, h3 = 0ULL;

    EXPECT_EQ(npu_cma_pool_alloc(&pool, 100u, 64u, &off1, &sz1, &h1), NPU_OK);
    EXPECT_EQ(off1, 0u);
    EXPECT_EQ(sz1, 128u);

    EXPECT_EQ(npu_cma_pool_alloc(&pool, 256u, 256u, &off2, &sz2, &h2), NPU_OK);
    EXPECT_EQ(off2, 256u);
    EXPECT_EQ(sz2, 256u);

    /* Free first block and verify reuse in hole [0, 256) */
    EXPECT_TRUE(npu_cma_pool_free(&pool, h1));
    EXPECT_EQ(npu_cma_pool_alloc(&pool, 192u, 64u, &off3, &sz3, &h3), NPU_OK);
    EXPECT_EQ(off3, 0u);
    EXPECT_EQ(sz3, 192u);

    /* Exceeding pool size returns NO_MEM */
    size_t dummy_off = 0u, dummy_sz = 0u;
    uint64_t dummy_h = 0ULL;
    EXPECT_EQ(npu_cma_pool_alloc(&pool, 2048u, 64u, &dummy_off, &dummy_sz, &dummy_h), NPU_ERR_NO_MEM);

    /* Non-Linux UIO open cleanly returns NPU_ERR_IO on macOS */
#ifndef __linux__
    npu_hal_ctx_t *u = nullptr;
    EXPECT_EQ(npu_hal_uio_ops.open("/dev/uio0", &u), NPU_ERR_IO);
#endif
    ++g_pass;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <fixture_valid.npub> <mock_pv_worker.py>\n", argv[0]);
        return 2;
    }
    const char *fixture_path = argv[1];
    const char *worker_path  = argv[2];

    std::printf("Running Edge-AI NPU Host Runtime & NpuHal Unit Tests...\n");
    ut_rt_01_crc32_and_python_fixture(fixture_path);
    ut_rt_02_and_03_npub_loader_positive_and_negative();
    ut_rt_04_and_05_sim_backend_mmio_faults_and_reset();
    ut_rt_06_session_run_kv_bind_and_seq_pos_latency();
    ut_rt_07_strict_cache_and_48b_allocator_edges();
    ut_rt_08_pv_worker_ipc_and_cross_backend_parity(fixture_path, worker_path);
    ut_rt_09_cma_pool_suballocator();

    std::printf("SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
