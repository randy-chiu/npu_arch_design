/* sw/runtime/tests/test_runtime_unit.cpp — Comprehensive 3.3 White-Box Unit & Parity Self-Tests
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §2.1, §2.2, §2.3, §3.2, §4.2, §5.1, §5.2, §5.3, §8.1, §8.2
 * Contracts: sw/runtime/include/npu_hal.h, sw/runtime/hal/npu_sim_bridge.h, sw/runtime/hal/npu_pv_ipc.h
 *
 * Covers:
 *   UT-RT-01: IEEE CRC-32 & Python-packed .npub fixture cross-check (incl. SW-ECO-03 ext_io_min_bytes)
 *   UT-RT-02: .npub parser full robustness boundaries (bad magic, unsupported major/minor/caps,
 *             truncated header/payload, tampered header/payload CRC32, non-zero reserved[0..15],
 *             OOB/unaligned/overflow segment offset/size, non-padded ConstBlob tail, empty cmd_size)
 *   UT-RT-03: 48-bit (>4GB) high physical address split into EXT_BASE_LO/HI & CMD_BASE_LO/HI,
 *             MMIO write barrier & RW1C invariants, and 48-bit overflow/alignment rejection
 *   UT-RT-04: All 6 hardware faults, host timeout, OOB AXI DECERR, post-fault soft_reset state
 *             clearing (RESET_DRAIN -> IDLE, IRQ_ENABLE re-arm) & clean recovery rerun
 *   UT-RT-05: NpuHal strict_cache=1 contract (missing cache_clean on input/cmd detected,
 *             missing cache_invalidate on output detected, valid CLEAN/INVALIDATE/CLEAN_INVAL
 *             passes, npu_session_run auto-sync passes, invalid sync_cache args rejected)
 *   UT-RT-06: Runtime session lifecycle, external KV binding & < 5 us seq_pos host fast-path
 *   UT-RT-07: Polymorphic NpuHal vtables, PVBackend subprocess IPC, SimBackend K0=8/K0=2 parity
 *             and PVBackend fault -> soft_reset -> recovery rerun
 *   UT-RT-08: Portable CMA pool sub-allocator (48-bit base, hole reuse, OOM, double-free) & UIO stub
 *   UT-RT-09: Multi-context / multi-session lifecycle zero-leak proof (with mid-load alloc/sync
 *             fault injection) & full NULL-pointer / invalid-argument crash defense
 *   UT-RT-10: SW-ECO-03 0x58-0x6F full 8-slot O(1) physical DMA fence (pass, undersized reject with
 *             zero HW writeback, 48-bit/u64-wrap/align reject, Slot 7 reject, legacy (0,0,0) compat)
 *   UT-RT-11: Phase 2A-2 CAP_IM2COL (0x20) zero-dirty-write capability gate (hw_cap=0x21 pass,
 *             hw_cap=0x01/0x00 reject with 0 alloc_dma / 0 submit / clean READY rerun, CAP_FP16 reject,
 *             and submit_and_wait() defense-in-depth assertion)
 *   UT-RT-12: Phase 2A-2 EXT_BASE[6] 256B LUT ConstBlob fence & EXT_BASE[5] contiguous 64B-aligned
 *             multi-output (FP16 0x8 + INT8 0x0) post-IRQ dma_sync_for_cpu (NPU_CACHE_CLEAN_INVAL)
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

static void recompute_npub_crcs(std::vector<uint8_t> &blob) {
    if (blob.size() < NPUB_HEADER_SIZE) {
        return;
    }
    uint32_t pcrc = npu_crc32_ieee(blob.data() + NPUB_HEADER_SIZE, blob.size() - NPUB_HEADER_SIZE);
    put_le32(blob.data() + 84u, pcrc);
    put_le32(blob.data() + 80u, 0u);
    uint32_t hcrc = npu_crc32_ieee(blob.data(), NPUB_HEADER_SIZE);
    put_le32(blob.data() + 80u, hcrc);
}

/* Helper to construct a valid 128B-header .npub blob matching sw/compiler/ir/npub_format.py (<4sHHQQQQQQQQQII3Q16s) */
static std::vector<uint8_t> build_npub_raw_cmd(const std::vector<uint8_t> &cmd,
                                               const std::vector<uint8_t> &wgt,
                                               const std::vector<uint8_t> &cnst,
                                               uint64_t req_cap = NPU_CAP_BIT_INT8,
                                               uint64_t arena_size = 0ULL,
                                               uint64_t kv_size = 0ULL,
                                               uint16_t isa_major = 1u,
                                               uint16_t isa_minor = 0u,
                                               uint64_t ext_in0 = 0ULL,
                                               uint64_t ext_out = 0ULL,
                                               uint64_t ext_slot7 = 0ULL) {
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

    std::vector<uint8_t> blob(128u, 0u);
    std::memcpy(blob.data(), "NPUB", 4u);
    put_le16(blob.data() + 4u, isa_major);
    put_le16(blob.data() + 6u, isa_minor);
    put_le64(blob.data() + 8u, req_cap);
    put_le64(blob.data() + 16u, cmd_off);
    put_le64(blob.data() + 24u, cmd.size());
    put_le64(blob.data() + 32u, wgt_off);
    put_le64(blob.data() + 40u, wgt.size());
    put_le64(blob.data() + 48u, const_off);
    put_le64(blob.data() + 56u, cnst.size());
    put_le64(blob.data() + 64u, arena_size);
    put_le64(blob.data() + 72u, kv_size);
    put_le64(blob.data() + 88u, ext_in0);
    put_le64(blob.data() + 96u, ext_out);
    put_le64(blob.data() + 104u, ext_slot7);
    blob.insert(blob.end(), payload.begin(), payload.end());
    recompute_npub_crcs(blob);
    return blob;
}

static std::vector<uint8_t> build_npub(uint64_t cmd_word0,
                                       const std::vector<uint8_t> &wgt,
                                       const std::vector<uint8_t> &cnst,
                                       uint64_t req_cap = NPU_CAP_BIT_INT8,
                                       uint64_t arena_size = 0ULL,
                                       uint64_t kv_size = 0ULL,
                                       uint16_t isa_major = 1u,
                                       uint16_t isa_minor = 0u,
                                       uint64_t ext_in0 = 0ULL,
                                       uint64_t ext_out = 0ULL,
                                       uint64_t ext_slot7 = 0ULL) {
    std::vector<uint8_t> cmd(16u, 0u);
    put_le64(cmd.data(), cmd_word0);
    return build_npub_raw_cmd(cmd, wgt, cnst, req_cap, arena_size, kv_size,
                              isa_major, isa_minor, ext_in0, ext_out, ext_slot7);
}

/* ============================================================================
 * UT-RT-01: IEEE CRC-32 & Python-packed .npub fixture cross-check
 * ============================================================================ */
static void ut_rt_01_crc32_and_python_fixture(const char *fixture_path) {
    EXPECT_EQ(npu_crc32_ieee(nullptr, 0u), 0u);
    EXPECT_EQ(npu_crc32_ieee("", 0u), 0u);
    EXPECT_EQ(npu_crc32_ieee("123456789", 9u), 0xCBF43926u);

    /* Cross-check real .npub packed by sw/compiler/ir/npub_format.py (zlib.crc32) */
    std::ifstream ifs(fixture_path, std::ios::binary);
    EXPECT_TRUE(ifs.good());
    std::vector<uint8_t> py_blob((std::istreambuf_iterator<char>(ifs)),
                                 std::istreambuf_iterator<char>());
    EXPECT_TRUE(py_blob.size() >= NPUB_HEADER_SIZE);

    npu_hw_caps_t caps = { 0x01010000u, NPU_CAP_BIT_INT8, 0x10400448u, 1u, 256u, 0u };
    npub_header_t hdr;
    EXPECT_EQ(npub_parse_and_validate(py_blob.data(), py_blob.size(), &caps, &hdr), NPU_OK);
    EXPECT_EQ(hdr.isa_major, 1u);
    EXPECT_EQ(hdr.cmd_size, 16ULL);
    EXPECT_EQ(hdr.wgt_size, 64ULL);
    EXPECT_EQ(hdr.const_size, 64ULL);
    EXPECT_EQ(hdr.arena_size, 256ULL);
    EXPECT_EQ(hdr.kv_size, 128ULL);
    EXPECT_EQ(hdr.ext_io_min_bytes[0], 64ULL);
    EXPECT_EQ(hdr.ext_io_min_bytes[1], 64ULL);
    EXPECT_EQ(hdr.ext_io_min_bytes[2], 0ULL);
    for (size_t i = 0u; i < sizeof(hdr.reserved); ++i) {
        EXPECT_EQ(hdr.reserved[i], 0u);
    }
    ++g_pass;
}

/* ============================================================================
 * UT-RT-02: .npub Parser Full Robustness Boundaries
 * ============================================================================ */
static void ut_rt_02_npub_loader_full_robustness() {
    npu_hw_caps_t caps = { 0x01010000u, NPU_CAP_BIT_INT8, 0x10400448u, 1u, 256u, 0u };
    npub_header_t hdr;

    /* Positive: minimal blob (empty wgt/const/arena/kv), full blob, and non-64B-padded ConstBlob tail */
    auto min_blob = build_npub(0xDEADBEEF00000001ULL, {}, {});
    EXPECT_EQ(npub_parse_and_validate(min_blob.data(), min_blob.size(), &caps, &hdr), NPU_OK);
    EXPECT_EQ(hdr.wgt_size, 0ULL);
    EXPECT_EQ(hdr.const_size, 0ULL);

    auto full_blob = build_npub(0xDEADBEEF00000001ULL,
                                std::vector<uint8_t>(64u, 0x5Au),
                                std::vector<uint8_t>(64u, 0x33u),
                                NPU_CAP_BIT_INT8, 512ULL, 256ULL, 1u, 0u,
                                1024ULL, 512ULL, 0ULL);
    EXPECT_EQ(npub_parse_and_validate(full_blob.data(), full_blob.size(), &caps, &hdr), NPU_OK);
    EXPECT_EQ(hdr.isa_minor, 0u);
    EXPECT_EQ(hdr.ext_io_min_bytes[0], 1024ULL);
    EXPECT_EQ(hdr.ext_io_min_bytes[1], 512ULL);
    EXPECT_EQ(hdr.ext_io_min_bytes[2], 0ULL);

    /* Non-64B-padded ConstBlob tail (cmd=8B, wgt=13B, const=5B -> total=261B, matches 3.2c TC-32C-NPUB-01) */
    {
        std::vector<uint8_t> cmd8(8u, 0u);
        put_le64(cmd8.data(), 0x0FC1000000000000ULL);
        auto unpadded_const = build_npub_raw_cmd(cmd8, std::vector<uint8_t>(13u, 0x11u),
                                                 std::vector<uint8_t>(5u, 0x22u));
        EXPECT_EQ(unpadded_const.size(), 261u);
        EXPECT_EQ(npub_parse_and_validate(unpadded_const.data(), unpadded_const.size(), &caps, &hdr), NPU_OK);
        EXPECT_EQ(hdr.cmd_offset, 128ULL);
        EXPECT_EQ(hdr.wgt_offset, 192ULL);
        EXPECT_EQ(hdr.const_offset, 256ULL);
        EXPECT_EQ(hdr.const_size, 5ULL);
    }

    /* Non-zero reserved[0..15] (0x70-0x7F) rejected even with valid recomputed CRCs */
    {
        auto bad_rsvd = full_blob;
        bad_rsvd[112u] = 0x01u; /* offset 0x70 */
        recompute_npub_crcs(bad_rsvd);
        EXPECT_EQ(npub_parse_and_validate(bad_rsvd.data(), bad_rsvd.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        auto bad_rsvd_end = full_blob;
        bad_rsvd_end[127u] = 0xFFu; /* offset 0x7F */
        recompute_npub_crcs(bad_rsvd_end);
        EXPECT_EQ(npub_parse_and_validate(bad_rsvd_end.data(), bad_rsvd_end.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
    }

    /* ext_io_min_bytes exceeding 48-bit physical ceiling rejected at parse time */
    {
        auto bad_fence = build_npub(0xDEADBEEF00000001ULL, {}, {}, NPU_CAP_BIT_INT8,
                                    0ULL, 0ULL, 1u, 0u, 0xFFFFFFFFFFFFFFF0ULL, 0ULL, 0ULL);
        EXPECT_EQ(npub_parse_and_validate(bad_fence.data(), bad_fence.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
    }

    /* 1. NULL pointers & zero size */
    EXPECT_EQ(npub_parse_and_validate(nullptr, full_blob.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npub_parse_and_validate(full_blob.data(), full_blob.size(), nullptr, &hdr), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npub_parse_and_validate(full_blob.data(), full_blob.size(), &caps, nullptr), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npub_parse_and_validate(full_blob.data(), 0u, &caps, &hdr), NPU_ERR_INVALID_ARG);

    /* 2. Invalid Magic variants (single-byte flip, zeroed, reversed "BUPN") */
    {
        auto b = full_blob;
        b[0] = 'X';
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
        std::memset(b.data(), 0, 4u);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
        std::memcpy(b.data(), "BUPN", 4u);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
    }

    /* 3. Unsupported Version & Hardware Capability Mismatches */
    {
        auto v0 = build_npub(0xDEADBEEF00000001ULL, {}, {}, NPU_CAP_BIT_INT8, 0ULL, 0ULL, 0u, 0u);
        EXPECT_EQ(npub_parse_and_validate(v0.data(), v0.size(), &caps, &hdr), NPU_ERR_CAP_MISMATCH);

        auto v2 = build_npub(0xDEADBEEF00000001ULL, {}, {}, NPU_CAP_BIT_INT8, 0ULL, 0ULL, 2u, 0u);
        EXPECT_EQ(npub_parse_and_validate(v2.data(), v2.size(), &caps, &hdr), NPU_ERR_CAP_MISMATCH);

        auto v_max = build_npub(0xDEADBEEF00000001ULL, {}, {}, NPU_CAP_BIT_INT8, 0ULL, 0ULL, 0xFFFFu, 0u);
        EXPECT_EQ(npub_parse_and_validate(v_max.data(), v_max.size(), &caps, &hdr), NPU_ERR_CAP_MISMATCH);

        /* ISA minor negotiation: hdr.isa_minor <= hw_minor */
        auto minor3 = build_npub(0xDEADBEEF00000001ULL, {}, {}, NPU_CAP_BIT_INT8, 0ULL, 0ULL, 1u, 3u);
        EXPECT_EQ(npub_parse_and_validate(minor3.data(), minor3.size(), &caps, &hdr), NPU_ERR_CAP_MISMATCH);
        npu_hw_caps_t caps_v1_3 = caps;
        caps_v1_3.isa_ver = 0x01010300u; /* FAMILY=1, MAJOR=1, MINOR=3, REV=0 */
        EXPECT_EQ(npub_parse_and_validate(minor3.data(), minor3.size(), &caps_v1_3, &hdr), NPU_OK);
        EXPECT_EQ(hdr.isa_minor, 3u);
        auto minor4 = build_npub(0xDEADBEEF00000001ULL, {}, {}, NPU_CAP_BIT_INT8, 0ULL, 0ULL, 1u, 4u);
        EXPECT_EQ(npub_parse_and_validate(minor4.data(), minor4.size(), &caps_v1_3, &hdr), NPU_ERR_CAP_MISMATCH);

        auto cap_miss = build_npub(0xDEADBEEF00000001ULL, {}, {}, NPU_CAP_BIT_INT8 | NPU_CAP_BIT_W4A8);
        EXPECT_EQ(npub_parse_and_validate(cap_miss.data(), cap_miss.size(), &caps, &hdr), NPU_ERR_CAP_MISMATCH);

        npu_hw_caps_t zero_cores = caps;
        zero_cores.num_cores = 0u;
        EXPECT_EQ(npub_parse_and_validate(full_blob.data(), full_blob.size(), &zero_cores, &hdr), NPU_ERR_CAP_MISMATCH);

        npu_hw_caps_t zero_l1 = caps;
        zero_l1.l1_kb = 0u;
        EXPECT_EQ(npub_parse_and_validate(full_blob.data(), full_blob.size(), &zero_l1, &hdr), NPU_ERR_CAP_MISMATCH);
    }

    /* 4. Truncated Header (< 128B) & Truncated Payload */
    {
        const size_t trunc_hdr_lens[] = { 1u, 4u, 64u, 127u };
        for (size_t len : trunc_hdr_lens) {
            EXPECT_EQ(npub_parse_and_validate(full_blob.data(), len, &caps, &hdr), NPU_ERR_INVALID_ARG);
        }
        /* Header only (128B), missing payload */
        EXPECT_EQ(npub_parse_and_validate(full_blob.data(), NPUB_HEADER_SIZE, &caps, &hdr), NPU_ERR_INVALID_ARG);
        /* Payload chopped by 1B and by 64B */
        EXPECT_EQ(npub_parse_and_validate(full_blob.data(), full_blob.size() - 1u, &caps, &hdr), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npub_parse_and_validate(full_blob.data(), full_blob.size() - 64u, &caps, &hdr), NPU_ERR_INVALID_ARG);
        /* Payload truncated WITH recomputed valid CRCs so bounds check catches it */
        auto trunc_re_crc = full_blob;
        trunc_re_crc.resize(full_blob.size() - 1u);
        recompute_npub_crcs(trunc_re_crc);
        EXPECT_EQ(npub_parse_and_validate(trunc_re_crc.data(), trunc_re_crc.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
    }

    /* 5. Tampered Header CRC32 & Tampered Payload CRC32 */
    {
        /* Direct flip in header_crc32 field */
        auto b1 = full_blob;
        b1[80] ^= 0x01u;
        EXPECT_EQ(npub_parse_and_validate(b1.data(), b1.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        /* Flip in header reserved byte without updating header_crc32 */
        auto b2 = full_blob;
        b2[127] ^= 0x80u;
        EXPECT_EQ(npub_parse_and_validate(b2.data(), b2.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        /* Direct flip in payload_crc32 field with VALID header_crc32 (isolates payload CRC check) */
        auto b3 = full_blob;
        b3[84] ^= 0xFFu;
        put_le32(b3.data() + 80u, 0u);
        put_le32(b3.data() + 80u, npu_crc32_ieee(b3.data(), NPUB_HEADER_SIZE));
        EXPECT_EQ(npub_parse_and_validate(b3.data(), b3.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        /* Bit flips in cmd, wgt, and const payload regions */
        auto b4 = full_blob;
        b4[NPUB_HEADER_SIZE] ^= 0x01u; /* cmd byte */
        EXPECT_EQ(npub_parse_and_validate(b4.data(), b4.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        auto b5 = full_blob;
        b5[NPUB_HEADER_SIZE + 64u] ^= 0x04u; /* wgt byte */
        EXPECT_EQ(npub_parse_and_validate(b5.data(), b5.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        auto b6 = full_blob;
        b6.back() ^= 0x80u; /* const last byte */
        EXPECT_EQ(npub_parse_and_validate(b6.data(), b6.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
    }

    /* 6. Out-of-bounds, unaligned & integer-overflow Segment Offset / Size (with valid CRCs) */
    {
        /* cmd_offset inside header (< 128) */
        auto b = full_blob;
        put_le64(b.data() + 16u, 64ULL);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        /* cmd_offset unaligned (not multiple of 64B) */
        b = full_blob;
        put_le64(b.data() + 16u, 132ULL);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        /* cmd_offset + cmd_size exceeds file size */
        b = full_blob;
        put_le64(b.data() + 24u, full_blob.size());
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        /* cmd_size not multiple of 8 bytes */
        const uint64_t bad_cmd_sizes[] = { 1ULL, 7ULL, 12ULL };
        for (uint64_t sz : bad_cmd_sizes) {
            b = full_blob;
            put_le64(b.data() + 24u, sz);
            recompute_npub_crcs(b);
            EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
        }

        /* cmd_size > UINT32_MAX */
        b = full_blob;
        put_le64(b.data() + 24u, 0x0000000100000008ULL);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        /* wgt_offset unaligned / OOB / uint64 overflow in wgt_size */
        b = full_blob;
        put_le64(b.data() + 32u, 196ULL);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        b = full_blob;
        put_le64(b.data() + 32u, 4096ULL);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        b = full_blob;
        put_le64(b.data() + 40u, 0xFFFFFFFFFFFFFFF0ULL);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        /* const_offset inside header / unaligned / OOB / uint64 overflow in const_size */
        b = full_blob;
        put_le64(b.data() + 48u, 64ULL);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        b = full_blob;
        put_le64(b.data() + 48u, 260ULL);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        b = full_blob;
        put_le64(b.data() + 56u, 0xFFFFFFFFFFFFFFF0ULL);
        recompute_npub_crcs(b);
        EXPECT_EQ(npub_parse_and_validate(b.data(), b.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
    }

    /* 7. Empty Entry Table / Empty Command Stream (cmd_size == 0) */
    {
        /* Header-only 128B with cmd_size=0, valid CRCs */
        std::vector<uint8_t> empty_entry(NPUB_HEADER_SIZE, 0u);
        std::memcpy(empty_entry.data(), "NPUB", 4u);
        put_le16(empty_entry.data() + 4u, 1u);
        put_le64(empty_entry.data() + 8u, NPU_CAP_BIT_INT8);
        put_le64(empty_entry.data() + 16u, NPUB_HEADER_SIZE); /* cmd_offset = 128 */
        put_le64(empty_entry.data() + 24u, 0ULL);             /* cmd_size = 0 (empty entry) */
        put_le64(empty_entry.data() + 32u, NPUB_HEADER_SIZE);
        put_le64(empty_entry.data() + 40u, 0ULL);
        put_le64(empty_entry.data() + 48u, NPUB_HEADER_SIZE);
        put_le64(empty_entry.data() + 56u, 0ULL);
        recompute_npub_crcs(empty_entry);
        EXPECT_EQ(npub_parse_and_validate(empty_entry.data(), empty_entry.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);

        /* Non-empty payload with cmd_size == 0 and valid CRCs */
        auto zero_cmd = full_blob;
        put_le64(zero_cmd.data() + 24u, 0ULL);
        recompute_npub_crcs(zero_cmd);
        EXPECT_EQ(npub_parse_and_validate(zero_cmd.data(), zero_cmd.size(), &caps, &hdr), NPU_ERR_INVALID_ARG);
    }

    ++g_pass;
}

/* ============================================================================
 * White-box MMIO Spy for csu_mmio_helper.c (48-bit LO/HI split & soft_reset)
 * ============================================================================ */
struct MmioSpy {
    uint32_t ext_lo[8]        = {};
    uint32_t ext_hi[8]        = {};
    uint32_t cmd_lo           = 0u;
    uint32_t cmd_hi           = 0u;
    uint32_t cmd_len          = 0u;
    uint32_t irq_status       = 0u;
    uint32_t irq_enable       = 0u;
    uint32_t core_status      = 0u;
    uint32_t comp_code        = 0x00A5u;
    uint64_t perf_cycle       = 0ULL;
    uint32_t pipe_busy[5]     = { 1u, 2u, 3u, 4u, 5u };
    uint32_t last_soft_reset  = 0u;
    uint32_t drain_polls_left = 0u;
    uint32_t drain_init_polls = 3u;
    uint32_t next_irq_bits    = NPU_IRQ_BIT_ALL_DONE;
    bool     stuck_in_reset   = false;
    bool     simulate_timeout = false;
    bool     arm_before_db    = false;
    bool     barrier_before_db = false;
    uint32_t armed_cnt        = 0u;
    uint32_t barrier_cnt      = 0u;
    uint32_t doorbell_cnt     = 0u;
    uint32_t rw1c_last_val    = 0u;
    uint32_t soft_reset_cnt   = 0u;
};

static npu_status_t spy_read32(void *priv, uint32_t off, uint32_t *out) {
    auto *s = static_cast<MmioSpy *>(priv);
    if (off == CSU_ISA_VER)        { *out = 0x01010000u; return NPU_OK; }
    if (off == CSU_CAP_MASK_LO)    { *out = 0x00000001u; return NPU_OK; }
    if (off == CSU_CAP_MASK_HI)    { *out = 0x00000000u; return NPU_OK; }
    if (off == CSU_SKU_GEOM)       { *out = 0x10400448u; return NPU_OK; }
    if (off == CSU_IRQ_STATUS)     { *out = s->irq_status; return NPU_OK; }
    if (off == CSU_IRQ_ENABLE)     { *out = s->irq_enable; return NPU_OK; }
    if (off == CSU_CORE0_BASE + CSU_CORE_STATUS_OFF)    { *out = s->core_status; return NPU_OK; }
    if (off == CSU_CORE0_BASE + CSU_CORE_COMP_CODE_OFF) { *out = s->comp_code; return NPU_OK; }
    if (off == CSU_PERF_CYCLE_LO)  { *out = static_cast<uint32_t>(s->perf_cycle & 0xFFFFFFFFULL); return NPU_OK; }
    if (off == CSU_PERF_CYCLE_HI)  { *out = static_cast<uint32_t>(s->perf_cycle >> 32u); return NPU_OK; }
    if (off >= CSU_PERF_PIPE_BUSY0 && off < CSU_PERF_PIPE_BUSY0 + 5u * CSU_PERF_PIPE_BUSY_STRIDE) {
        *out = s->pipe_busy[(off - CSU_PERF_PIPE_BUSY0) / CSU_PERF_PIPE_BUSY_STRIDE];
        return NPU_OK;
    }
    *out = 0u;
    return NPU_OK;
}

static npu_status_t spy_write32(void *priv, uint32_t off, uint32_t val) {
    auto *s = static_cast<MmioSpy *>(priv);
    if (off >= CSU_EXT_BASE0_LO && off < CSU_EXT_BASE0_LO + 8u * CSU_EXT_BASE_STRIDE) {
        uint32_t rel = off - CSU_EXT_BASE0_LO;
        uint32_t slot = rel / CSU_EXT_BASE_STRIDE;
        if ((rel % CSU_EXT_BASE_STRIDE) == 0u) {
            s->ext_lo[slot] = val;
        } else {
            s->ext_hi[slot] = val;
        }
        return NPU_OK;
    }
    if (off == CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF) { s->cmd_lo = val; return NPU_OK; }
    if (off == CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF) { s->cmd_hi = val; return NPU_OK; }
    if (off == CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF)     { s->cmd_len = val; return NPU_OK; }
    if (off == CSU_IRQ_STATUS) {
        s->rw1c_last_val = val;
        s->irq_status &= ~val;
        return NPU_OK;
    }
    if (off == CSU_IRQ_ENABLE) {
        s->irq_enable = val;
        return NPU_OK;
    }
    if (off == CSU_SOFT_RESET) {
        s->soft_reset_cnt++;
        s->last_soft_reset = val;
        s->core_status = (CSU_CORE_STATE_RUN << CSU_CORE_STATE_SHIFT) | 0x55u;
        s->drain_polls_left = s->drain_init_polls;
        if ((val & CSU_SOFT_RESET_GLOBAL) != 0u) {
            s->irq_status = 0u;
            s->irq_enable = 0u; /* HW clears IRQ_ENABLE on global reset */
            std::memset(s->ext_lo, 0, sizeof(s->ext_lo));
            std::memset(s->ext_hi, 0, sizeof(s->ext_hi));
            s->perf_cycle = 0ULL;
        }
        return NPU_OK;
    }
    if (off == CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF) {
        s->doorbell_cnt++;
        s->arm_before_db = (s->armed_cnt >= s->doorbell_cnt);
        s->barrier_before_db = (s->barrier_cnt >= s->doorbell_cnt);
        if (!s->simulate_timeout) {
            s->irq_status = s->next_irq_bits;
            s->perf_cycle = 0x0000000200000033ULL; /* exercises 64-bit cycle counter */
            s->core_status = ((s->next_irq_bits & NPU_IRQ_FAULT_MASK) ? (CSU_CORE_STATE_FAULT << 30u) : (CSU_CORE_STATE_HALT << 30u)) | 0x123u;
        } else {
            s->irq_status = 0u;
            s->core_status = (CSU_CORE_STATE_RUN << 30u) | 0x77u;
        }
        return NPU_OK;
    }
    return NPU_OK;
}

static npu_status_t spy_arm_irq(void *priv) {
    static_cast<MmioSpy *>(priv)->armed_cnt++;
    return NPU_OK;
}
static npu_status_t spy_wait_irq(void *priv, uint32_t) {
    auto *s = static_cast<MmioSpy *>(priv);
    return s->simulate_timeout ? NPU_ERR_TIMEOUT : NPU_OK;
}
static npu_status_t spy_poll_delay(void *priv) {
    auto *s = static_cast<MmioSpy *>(priv);
    if (!s->stuck_in_reset && s->drain_polls_left > 0u) {
        s->drain_polls_left--;
        if (s->drain_polls_left == 0u) {
            s->core_status = (CSU_CORE_STATE_IDLE << CSU_CORE_STATE_SHIFT);
        }
    }
    return NPU_OK;
}
static void spy_write_barrier(void *priv) {
    static_cast<MmioSpy *>(priv)->barrier_cnt++;
}

static const csu_mmio_ops_t g_spy_ops = {
    spy_read32, spy_write32, spy_arm_irq, spy_wait_irq, spy_poll_delay, spy_write_barrier
};

/* ============================================================================
 * UT-RT-03: 48-bit (>4GB) High Physical Address Split & CSU MMIO Bounds
 * ============================================================================ */
static void ut_rt_03_48bit_ext_base_split_and_mmio_bounds() {
    MmioSpy spy;
    spy.irq_status = NPU_IRQ_BIT_L1_OOB; /* stale IRQ before init */

    npu_hw_caps_t caps;
    EXPECT_EQ(csu_helper_init_device(&g_spy_ops, &spy, &caps), NPU_OK);
    EXPECT_EQ(spy.irq_status, 0u);
    EXPECT_EQ(spy.irq_enable, NPU_IRQ_ALL_EN_MASK);

    /* Distinct >4GB 48-bit physical addresses across cmd_paddr and all 8 EXT_BASE slots */
    npu_job_desc_t job;
    std::memset(&job, 0, sizeof(job));
    job.core_mask     = 0x1u;
    job.cmd_paddr     = 0x0000A5B6C7D8E040ULL;
    job.cmd_len_bytes = 64u;
    job.ext_base[0]   = 0x0000123456789000ULL;
    job.ext_base[1]   = 0x0000ABCDEF012340ULL;
    job.ext_base[2]   = 0x0000000100000040ULL; /* just above 4 GiB boundary */
    job.ext_base[3]   = 0x0000FFFFFFFFFC00ULL; /* near 256 TiB 48-bit ceiling */
    job.ext_base[4]   = 0x0000000800000000ULL; /* KV260 HP0 DDR_HIGH (32 GiB) */
    job.ext_base[5]   = 0x00007F0080000080ULL;
    job.ext_base[6]   = 0x0000000000000000ULL; /* unused zero slot */
    job.ext_base[7]   = 0x0000DEADBEEF00C0ULL;
    job.timeout_ms    = 200u;

    npu_job_result_t res;
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &job, &res), NPU_OK);

    /* Verify exact 32b LO / 16b HI register splitting for every single EXT_BASE slot */
    for (uint32_t k = 0u; k < NPU_EXT_BASE_SLOTS; ++k) {
        uint32_t exp_lo = static_cast<uint32_t>(job.ext_base[k] & 0xFFFFFFFFULL);
        uint32_t exp_hi = static_cast<uint32_t>((job.ext_base[k] >> 32u) & 0xFFFFULL);
        EXPECT_EQ(spy.ext_lo[k], exp_lo);
        EXPECT_EQ(spy.ext_hi[k], exp_hi);
    }
    EXPECT_EQ(spy.cmd_lo, 0xC7D8E040u);
    EXPECT_EQ(spy.cmd_hi, 0x0000A5B6u);
    EXPECT_EQ(spy.cmd_len, 64u);
    EXPECT_TRUE(spy.arm_before_db);
    EXPECT_TRUE(spy.barrier_before_db);
    EXPECT_TRUE(spy.barrier_cnt >= 2u); /* pre-doorbell barrier + post-RW1C barrier (KV260 #2) */
    EXPECT_EQ(spy.rw1c_last_val, NPU_IRQ_BIT_ALL_DONE);
    EXPECT_EQ(spy.irq_status, 0u);
    EXPECT_EQ(res.total_cycles, 0x0000000200000033ULL);
    EXPECT_EQ(res.comp_code, 0x00A5u);
    EXPECT_EQ(res.fault_pc, 0x123u);

    /* Negative 48-bit & alignment & argument boundaries */
    npu_job_desc_t bad = job;
    bad.cmd_paddr = (1ULL << 48u); /* 49-bit address */
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &bad, &res), NPU_ERR_INVALID_ARG);

    bad = job;
    bad.cmd_paddr = (1ULL << 48u) - 64ULL;
    bad.cmd_len_bytes = 128u; /* crosses 48-bit ceiling */
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &bad, &res), NPU_ERR_INVALID_ARG);

    bad = job;
    bad.cmd_paddr = 0x0000000100000020ULL; /* not 64B aligned */
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &bad, &res), NPU_ERR_INVALID_ARG);

    bad = job;
    bad.ext_base[5] = (1ULL << 48u) | 0x40ULL; /* 49-bit EXT_BASE */
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &bad, &res), NPU_ERR_INVALID_ARG);

    bad = job;
    bad.ext_base[4] = 0x0000000100000008ULL; /* not 64B aligned */
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &bad, &res), NPU_ERR_INVALID_ARG);

    bad = job;
    bad.core_mask = 0u;
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &bad, &res), NPU_ERR_INVALID_ARG);

    bad = job;
    bad.core_mask = 0x2u; /* core 1 does not exist on 1-core Gen-1 */
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &bad, &res), NPU_ERR_INVALID_ARG);

    bad = job;
    bad.cmd_len_bytes = 0u;
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &bad, &res), NPU_ERR_INVALID_ARG);

    bad = job;
    bad.cmd_len_bytes = 12u; /* not 8B multiple */
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &bad, &res), NPU_ERR_INVALID_ARG);

    /* Spurious IRQ (wait returns OK but irq_status == 0) -> NPU_ERR_IO */
    spy.next_irq_bits = 0u;
    EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &caps, &job, &res), NPU_ERR_IO);

    /* Global soft_reset clears EXT_BASE_LO/HI, drains to IDLE, and re-arms IRQ_ENABLE */
    spy.irq_status = NPU_IRQ_BIT_AXI_BUS_ERR;
    EXPECT_EQ(csu_helper_soft_reset(&g_spy_ops, &spy, CSU_SOFT_RESET_GLOBAL), NPU_OK);
    EXPECT_EQ(spy.last_soft_reset, CSU_SOFT_RESET_GLOBAL);
    EXPECT_EQ(spy.core_status, 0u);
    EXPECT_EQ(spy.irq_status, 0u);
    EXPECT_EQ(spy.irq_enable, NPU_IRQ_ALL_EN_MASK);
    EXPECT_EQ(spy.ext_lo[0], 0u);
    EXPECT_EQ(spy.ext_hi[0], 0u);

    /* Invalid core_mask & stuck RESET_DRAIN timeout */
    EXPECT_EQ(csu_helper_soft_reset(&g_spy_ops, &spy, 0x10u), NPU_ERR_INVALID_ARG);
    spy.stuck_in_reset = true;
    EXPECT_EQ(csu_helper_soft_reset(&g_spy_ops, &spy, 0x1u), NPU_ERR_TIMEOUT);
    spy.stuck_in_reset = false;

    ++g_pass;
}

/* ============================================================================
 * UT-RT-04: All 6 Faults, Host Timeout, OOB AXI DECERR & Soft-Reset Recovery
 * ============================================================================ */
static void ut_rt_04_faults_soft_reset_state_clear_and_recovery() {
    npu_hal_ctx_t *hctx = nullptr;
    EXPECT_EQ(npu_hal_sim_ops.open("phys_k0=8,axi_check=1", &hctx), NPU_OK);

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

    /* All 6 hardware fault bits (b1..b5 -> HW_FAULT, b6 WDT -> TIMEOUT), each auto-recovers */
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

    /* Explicit global soft_reset (0x8000_0000) zeroes IRQ_ENABLE in HW; driver must re-arm it */
    EXPECT_EQ(npu_hal_sim_ops.soft_reset(hctx, CSU_SOFT_RESET_GLOBAL), NPU_OK);

    /* Recovery rerun: healthy job right after faults + global reset -> must succeed with clean IRQ */
    put_le64(static_cast<uint8_t *>(cmd_buf.cpu_vaddr), 0xDEADBEEF00000001ULL);
    for (size_t i = 0u; i < 64u; ++i) {
        static_cast<uint8_t *>(in_buf.cpu_vaddr)[i] = static_cast<uint8_t>(i + 10u);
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
    EXPECT_EQ(ok_res.irq_status, NPU_IRQ_BIT_ALL_DONE);
    EXPECT_EQ(ok_res.comp_code, 0x1234u);
    EXPECT_EQ(ok_res.total_cycles, 100ULL);
    EXPECT_EQ(ok_res.pipe_busy[2], 40u);
    EXPECT_EQ(static_cast<uint8_t *>(out_buf.cpu_vaddr)[5], 15u);

    /* Out-of-bounds guard-gap DMA -> AXI DECERR -> AXI_BUS_ERR, followed by clean recovery rerun */
    put_le64(static_cast<uint8_t *>(cmd_buf.cpu_vaddr), 0xFA000000000000EEULL);
    npu_job_result_t oob_res;
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &ok_job, &oob_res), NPU_ERR_HW_FAULT);
    EXPECT_EQ(oob_res.irq_status, NPU_IRQ_BIT_AXI_BUS_ERR);

    put_le64(static_cast<uint8_t *>(cmd_buf.cpu_vaddr), 0xDEADBEEF00000001ULL);
    std::memset(out_buf.cpu_vaddr, 0, 64u);
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &ok_job, &ok_res), NPU_OK);
    EXPECT_EQ(ok_res.irq_status, NPU_IRQ_BIT_ALL_DONE);
    EXPECT_EQ(static_cast<uint8_t *>(out_buf.cpu_vaddr)[5], 15u);

    /* AXI fault address injection via diagnostic helper + recovery after clearing fault_addr */
    npu_sim_backend_set_axi_profile(hctx, 42u, 4u, in_buf.dma_paddr);
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &ok_job, &oob_res), NPU_ERR_HW_FAULT);
    EXPECT_EQ(oob_res.irq_status, NPU_IRQ_BIT_AXI_BUS_ERR);
    npu_sim_backend_set_axi_profile(hctx, 42u, 0u, 0ULL);
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &ok_job, &ok_res), NPU_OK);
    EXPECT_EQ(npu_sim_backend_get_axi_violations(hctx), 0u);

    npu_hal_sim_ops.free_dma(hctx, &out_buf);
    npu_hal_sim_ops.free_dma(hctx, &in_buf);
    npu_hal_sim_ops.free_dma(hctx, &cmd_buf);
    npu_hal_sim_ops.close(hctx);
    ++g_pass;
}

/* ============================================================================
 * UT-RT-05: strict_cache=1 Contract (Missing CLEAN, Missing INVALIDATE, Valid)
 * ============================================================================ */
static void ut_rt_05_strict_cache_contract_all_paths() {
    npu_hal_ctx_t *hctx = nullptr;
    EXPECT_EQ(npu_hal_sim_ops.open("phys_k0=2,strict_cache=1", &hctx), NPU_OK);

    /* Allocator edge validation: 0 size & non-pow2 align fail; size=13 rounds up to 64B */
    npu_dma_buf_t bad_buf, small_buf, cmd_buf, in_buf, out_buf;
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 0u, 64u, &bad_buf), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 48u, &bad_buf), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 13u, 16u, &small_buf), NPU_OK);
    EXPECT_EQ(small_buf.size_bytes, 64u);
    EXPECT_EQ(small_buf.dma_paddr & 63ULL, 0ULL);
    EXPECT_TRUE(small_buf.dma_paddr >= 0x000100000000ULL);

    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &cmd_buf), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &in_buf), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &out_buf), NPU_OK);

    npu_job_desc_t job;
    std::memset(&job, 0, sizeof(job));
    job.core_mask     = 0x1u;
    job.cmd_paddr     = cmd_buf.dma_paddr;
    job.cmd_len_bytes = 16u;
    job.ext_base[4]   = in_buf.dma_paddr;
    job.ext_base[5]   = out_buf.dma_paddr;
    job.timeout_ms    = 100u;

    /* Path A: Missing cache_clean on command buffer -> device reads 0xA5 poison -> ILLEGAL_INSN */
    put_le64(static_cast<uint8_t *>(cmd_buf.cpu_vaddr), 0xDEADBEEF00000001ULL);
    npu_job_result_t res;
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &job, &res), NPU_ERR_HW_FAULT);
    EXPECT_EQ(res.irq_status, NPU_IRQ_BIT_ILLEGAL_INSN);

    /* Now CLEAN cmd_buf so command fetch succeeds */
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &cmd_buf, NPU_CACHE_CLEAN), NPU_OK);

    /* Path B: Missing cache_clean on input buffer -> device reads poisoned 0xA5 shadow */
    std::memset(in_buf.cpu_vaddr, 0x11, 64u);
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &job, &res), NPU_OK);
    EXPECT_EQ(res.total_cycles, 200ULL); /* phys_k0=2 folding reflected */
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &out_buf, NPU_CACHE_INVALIDATE), NPU_OK);
    EXPECT_EQ(static_cast<uint8_t *>(out_buf.cpu_vaddr)[0], 0xA5u); /* Caught missing CLEAN! */

    /* Path C: Missing cache_invalidate on output buffer -> CPU reads stale sentinel 0xCD! */
    std::memset(in_buf.cpu_vaddr, 0x3C, 64u);
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &in_buf, NPU_CACHE_CLEAN), NPU_OK);
    std::memset(out_buf.cpu_vaddr, 0xCD, 64u); /* Stale host cache line */
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &job, &res), NPU_OK);
    /* Read BEFORE sync_cache(INVALIDATE): host MUST still see stale 0xCD, proving detection! */
    for (size_t i = 0u; i < 64u; ++i) {
        EXPECT_EQ(static_cast<uint8_t *>(out_buf.cpu_vaddr)[i], 0xCDu);
    }

    /* Path D: Proper sync_cache(INVALIDATE) refreshes host buffer to exact device output 0x3C */
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &out_buf, NPU_CACHE_INVALIDATE), NPU_OK);
    for (size_t i = 0u; i < 64u; ++i) {
        EXPECT_EQ(static_cast<uint8_t *>(out_buf.cpu_vaddr)[i], 0x3Cu);
    }

    /* Path E: NPU_CACHE_CLEAN_INVAL pushes new input to device shadow cleanly */
    std::memset(in_buf.cpu_vaddr, 0x55, 64u);
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &in_buf, NPU_CACHE_CLEAN_INVAL), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.submit_and_wait(hctx, &job, &res), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &out_buf, NPU_CACHE_INVALIDATE), NPU_OK);
    EXPECT_EQ(static_cast<uint8_t *>(out_buf.cpu_vaddr)[0], 0x55u);

    /* Path F: Invalid sync_cache arguments (invalid dir, unknown handle, NULL) */
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &in_buf, static_cast<npu_cache_dir_t>(3)), NPU_ERR_INVALID_ARG);
    npu_dma_buf_t bogus = in_buf;
    bogus.handle = 0xDEADu;
    EXPECT_EQ(npu_hal_sim_ops.sync_cache(hctx, &bogus, NPU_CACHE_CLEAN), NPU_ERR_INVALID_ARG);

    npu_hal_sim_ops.free_dma(hctx, &out_buf);
    npu_hal_sim_ops.free_dma(hctx, &in_buf);
    npu_hal_sim_ops.free_dma(hctx, &cmd_buf);
    npu_hal_sim_ops.free_dma(hctx, &small_buf);
    npu_hal_sim_ops.close(hctx);

    /* Path G: Full npu_session_run under strict_cache=1 auto-performs CLEAN & INVALIDATE */
    npu_runtime_ctx_t *rctx = nullptr;
    EXPECT_EQ(npu_ctx_create(&npu_hal_sim_ops, "phys_k0=8,strict_cache=1", &rctx), NPU_OK);
    auto blob = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 4u), {});
    npu_model_t *m = nullptr;
    EXPECT_EQ(npu_model_load(rctx, blob.data(), blob.size(), &m), NPU_OK);

    npu_hal_ctx_t *rh = npu_runtime_get_hal_ctx(rctx);
    npu_dma_buf_t r_in, r_out;
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(rh, 64u, 64u, &r_in), NPU_OK);
    EXPECT_EQ(npu_hal_sim_ops.alloc_dma(rh, 64u, 64u, &r_out), NPU_OK);
    std::memset(r_in.cpu_vaddr, 0x20, 64u);
    std::memset(r_out.cpu_vaddr, 0xEE, 64u); /* uncleaned input & stale output */
    EXPECT_EQ(npu_session_run(m, &r_in, &r_out, 5u, &res), NPU_OK);
    EXPECT_EQ(static_cast<uint8_t *>(r_out.cpu_vaddr)[0], static_cast<uint8_t>(0x20u + 4u + 5u));

    npu_hal_sim_ops.free_dma(rh, &r_out);
    npu_hal_sim_ops.free_dma(rh, &r_in);
    npu_model_unload(m);
    npu_ctx_destroy(rctx);
    ++g_pass;
}

/* ============================================================================
 * UT-RT-06: Runtime Session Lifecycle, KV Bind & < 5 us seq_pos Latency
 * ============================================================================ */
static void ut_rt_06_session_run_kv_bind_and_seq_pos_latency() {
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

    /* Guard bound KV-Cache seq_pos >= max_seq_len (p1_runtime_hal_lld.md §5.3) */
    npu_job_result_t oob_seq_res;
    EXPECT_EQ(npu_session_run(model, &in_buf, &out_buf, 2048u, &oob_seq_res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(st.calls, 100u);

    npu_model_unload(model);
    npu_ctx_destroy(rctx);
    npu_hal_pv_ops.free_dma(pv_hctx, &out_buf);
    npu_hal_pv_ops.free_dma(pv_hctx, &in_buf);
    npu_hal_pv_ops.free_dma(pv_hctx, &kv_ext);
    npu_hal_pv_ops.close(pv_hctx);
    ++g_pass;
}

/* ============================================================================
 * UT-RT-07: Polymorphic Backends, PV Subprocess IPC Parity & PV Recovery Rerun
 * ============================================================================ */
static void ut_rt_07_polymorphic_backends_and_cross_parity(const char *fixture_path,
                                                           const char *worker_path) {
    /* Verify all 3 polymorphic HAL vtables expose complete 8-slot ops */
    const npu_hal_ops_t *all_ops[3] = { &npu_hal_pv_ops, &npu_hal_sim_ops, &npu_hal_uio_ops };
    for (const npu_hal_ops_t *ops : all_ops) {
        EXPECT_TRUE(ops->open != nullptr);
        EXPECT_TRUE(ops->close != nullptr);
        EXPECT_TRUE(ops->query_caps != nullptr);
        EXPECT_TRUE(ops->alloc_dma != nullptr);
        EXPECT_TRUE(ops->free_dma != nullptr);
        EXPECT_TRUE(ops->sync_cache != nullptr);
        EXPECT_TRUE(ops->submit_and_wait != nullptr);
        EXPECT_TRUE(ops->soft_reset != nullptr);
    }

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

    auto run_runtime_e2e = [&](const npu_hal_ops_t *ops, npu_runtime_ctx_t *rctx,
                               npu_model_t *m, std::vector<uint8_t> &out_vec,
                               npu_job_result_t &res) {
        npu_hal_ctx_t *h = npu_runtime_get_hal_ctx(rctx);
        EXPECT_TRUE(h != nullptr);
        npu_dma_buf_t inb, outb;
        EXPECT_EQ(ops->alloc_dma(h, 64u, 64u, &inb), NPU_OK);
        EXPECT_EQ(ops->alloc_dma(h, 64u, 64u, &outb), NPU_OK);
        EXPECT_TRUE(inb.dma_paddr >= 0x000100000000ULL);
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

    /* PVBackend fault injection -> soft_reset -> healthy recovery rerun */
    auto fault_blob = build_npub(0xFA00000000000002ULL, {}, {}); /* L1_OOB fault */
    npu_model_t *pv_fault_m = nullptr;
    EXPECT_EQ(npu_model_load(pv_ctx, fault_blob.data(), fault_blob.size(), &pv_fault_m), NPU_OK);

    npu_hal_ctx_t *h_pv = npu_runtime_get_hal_ctx(pv_ctx);
    npu_dma_buf_t pin, pout;
    EXPECT_EQ(npu_hal_pv_ops.alloc_dma(h_pv, 64u, 64u, &pin), NPU_OK);
    EXPECT_EQ(npu_hal_pv_ops.alloc_dma(h_pv, 64u, 64u, &pout), NPU_OK);
    npu_job_result_t fres;
    EXPECT_EQ(npu_session_run(pv_fault_m, &pin, &pout, 0u, &fres), NPU_ERR_HW_FAULT);
    EXPECT_EQ(fres.irq_status, NPU_IRQ_BIT_L1_OOB);

    EXPECT_EQ(npu_hal_pv_ops.soft_reset(h_pv, 0u), NPU_OK);
    EXPECT_EQ(npu_hal_pv_ops.soft_reset(h_pv, 0x1u), NPU_OK);
    EXPECT_EQ(npu_hal_pv_ops.soft_reset(h_pv, CSU_SOFT_RESET_GLOBAL), NPU_OK);
    EXPECT_EQ(npu_hal_pv_ops.soft_reset(h_pv, 0x10u), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npu_hal_pv_ops.sync_cache(h_pv, &pin, static_cast<npu_cache_dir_t>(3)), NPU_ERR_INVALID_ARG);

    /* Rerun healthy model on PVBackend after fault + reset */
    std::memset(pin.cpu_vaddr, 0x10, 64u);
    EXPECT_EQ(npu_session_run(pv_m, &pin, &pout, 2u, &r_pv), NPU_OK);
    EXPECT_EQ(static_cast<uint8_t *>(pout.cpu_vaddr)[0], static_cast<uint8_t>(0x10u + 7u + 2u));

    npu_hal_pv_ops.free_dma(h_pv, &pout);
    npu_hal_pv_ops.free_dma(h_pv, &pin);
    npu_model_unload(pv_fault_m);

    npu_model_unload(s2_m);
    npu_model_unload(s8_m);
    npu_model_unload(pv_m);
    npu_ctx_destroy(sim2_ctx);
    npu_ctx_destroy(sim8_ctx);
    npu_ctx_destroy(pv_ctx);
    ++g_pass;
}

/* ============================================================================
 * UT-RT-08: Portable CMA Pool Sub-Allocator & UIO Non-Linux Stub
 * ============================================================================ */
static void ut_rt_08_cma_pool_and_uio_edges() {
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

    /* Free first block and verify hole reuse in [0, 256) */
    EXPECT_TRUE(npu_cma_pool_free(&pool, h1));
    EXPECT_TRUE(!npu_cma_pool_free(&pool, h1)); /* double free returns false */
    EXPECT_TRUE(!npu_cma_pool_free(&pool, 0ULL));
    EXPECT_EQ(npu_cma_pool_alloc(&pool, 192u, 64u, &off3, &sz3, &h3), NPU_OK);
    EXPECT_EQ(off3, 0u);
    EXPECT_EQ(sz3, 192u);

    /* Exceeding pool size returns NO_MEM; invalid align/size returns INVALID_ARG */
    size_t dummy_off = 0u, dummy_sz = 0u;
    uint64_t dummy_h = 0ULL;
    EXPECT_EQ(npu_cma_pool_alloc(&pool, 2048u, 64u, &dummy_off, &dummy_sz, &dummy_h), NPU_ERR_NO_MEM);
    EXPECT_EQ(npu_cma_pool_alloc(&pool, 0u, 64u, &dummy_off, &dummy_sz, &dummy_h), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npu_cma_pool_alloc(&pool, 64u, 30u, &dummy_off, &dummy_sz, &dummy_h), NPU_ERR_INVALID_ARG);

    /* Pool near 48-bit ceiling cannot wrap past 2^48 */
    npu_cma_pool_t hi_pool;
    npu_cma_pool_init(&hi_pool, (1ULL << 48u) - 128ULL, 256u);
    EXPECT_EQ(npu_cma_pool_alloc(&hi_pool, 256u, 64u, &dummy_off, &dummy_sz, &dummy_h), NPU_ERR_NO_MEM);
    EXPECT_EQ(npu_cma_pool_alloc(&hi_pool, 64u, 64u, &dummy_off, &dummy_sz, &dummy_h), NPU_OK);

#ifndef __linux__
    npu_hal_ctx_t *u = nullptr;
    EXPECT_EQ(npu_hal_uio_ops.open("/dev/uio0", &u), NPU_ERR_IO);
    EXPECT_EQ(u, nullptr);
    npu_hw_caps_t uc;
    npu_dma_buf_t ub;
    npu_job_desc_t uj;
    npu_job_result_t ur;
    EXPECT_EQ(npu_hal_uio_ops.query_caps(nullptr, &uc), NPU_ERR_IO);
    EXPECT_EQ(npu_hal_uio_ops.alloc_dma(nullptr, 64u, 64u, &ub), NPU_ERR_IO);
    EXPECT_EQ(npu_hal_uio_ops.sync_cache(nullptr, &ub, NPU_CACHE_CLEAN), NPU_ERR_IO);
    EXPECT_EQ(npu_hal_uio_ops.submit_and_wait(nullptr, &uj, &ur), NPU_ERR_IO);
    EXPECT_EQ(npu_hal_uio_ops.soft_reset(nullptr, 1u), NPU_ERR_IO);
    npu_hal_uio_ops.free_dma(nullptr, nullptr);
    npu_hal_uio_ops.close(nullptr);
#endif
    ++g_pass;
}

/* ============================================================================
 * UT-RT-09: Multi-Context / Multi-Session Zero-Leak & NULL-Pointer Defense
 * ============================================================================ */
struct LeakTracker {
    int    open_cnt         = 0;
    int    close_cnt        = 0;
    int    alloc_cnt        = 0;
    int    free_cnt         = 0;
    size_t live_bytes       = 0u;
    int    fail_alloc_at    = 0; /* 1-based; 0 = disabled */
    int    fail_sync_at     = 0; /* 1-based; 0 = disabled */
    int    alloc_call_seq   = 0;
    int    sync_call_seq    = 0;
};

static LeakTracker g_trk;

static npu_status_t trk_open(const char *dev, npu_hal_ctx_t **out) {
    npu_status_t rc = npu_hal_sim_ops.open(dev, out);
    if (rc == NPU_OK) { g_trk.open_cnt++; }
    return rc;
}
static void trk_close(npu_hal_ctx_t *ctx) {
    if (ctx != nullptr) { g_trk.close_cnt++; }
    npu_hal_sim_ops.close(ctx);
}
static npu_status_t trk_query_caps(npu_hal_ctx_t *ctx, npu_hw_caps_t *caps) {
    return npu_hal_sim_ops.query_caps(ctx, caps);
}
static npu_status_t trk_alloc_dma(npu_hal_ctx_t *ctx, size_t sz, size_t align, npu_dma_buf_t *buf) {
    g_trk.alloc_call_seq++;
    if (g_trk.fail_alloc_at > 0 && g_trk.alloc_call_seq == g_trk.fail_alloc_at) {
        return NPU_ERR_NO_MEM;
    }
    npu_status_t rc = npu_hal_sim_ops.alloc_dma(ctx, sz, align, buf);
    if (rc == NPU_OK) {
        g_trk.alloc_cnt++;
        g_trk.live_bytes += buf->size_bytes;
    }
    return rc;
}
static void trk_free_dma(npu_hal_ctx_t *ctx, npu_dma_buf_t *buf) {
    if (ctx != nullptr && buf != nullptr && buf->handle != 0ULL) {
        g_trk.free_cnt++;
        g_trk.live_bytes -= buf->size_bytes;
    }
    npu_hal_sim_ops.free_dma(ctx, buf);
}
static npu_status_t trk_sync_cache(npu_hal_ctx_t *ctx, const npu_dma_buf_t *buf, npu_cache_dir_t dir) {
    g_trk.sync_call_seq++;
    if (g_trk.fail_sync_at > 0 && g_trk.sync_call_seq == g_trk.fail_sync_at) {
        return NPU_ERR_IO;
    }
    return npu_hal_sim_ops.sync_cache(ctx, buf, dir);
}
static npu_status_t trk_submit_and_wait(npu_hal_ctx_t *ctx, const npu_job_desc_t *job, npu_job_result_t *res) {
    return npu_hal_sim_ops.submit_and_wait(ctx, job, res);
}
static npu_status_t trk_soft_reset(npu_hal_ctx_t *ctx, uint32_t mask) {
    return npu_hal_sim_ops.soft_reset(ctx, mask);
}

static const npu_hal_ops_t g_trk_ops = {
    trk_open, trk_close, trk_query_caps, trk_alloc_dma,
    trk_free_dma, trk_sync_cache, trk_submit_and_wait, trk_soft_reset
};

static void ut_rt_09_multi_ctx_session_zero_leak_and_null_defense() {
    /* 1. Comprehensive NULL-pointer & invalid-arg crash defense */
    {
        npu_runtime_ctx_t *ctx = nullptr;
        npu_model_t *model = nullptr;
        npu_dma_buf_t buf;
        std::memset(&buf, 0, sizeof(buf));
        npu_job_result_t res;

        npu_hal_ops_t partial_ops = npu_hal_sim_ops;
        partial_ops.soft_reset = nullptr;

        EXPECT_EQ(npu_ctx_create(nullptr, "", &ctx), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_ctx_create(&partial_ops, "", &ctx), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_ctx_create(&npu_hal_sim_ops, "", nullptr), NPU_ERR_INVALID_ARG);
        npu_ctx_destroy(nullptr);
        EXPECT_EQ(npu_runtime_get_hal_ctx(nullptr), nullptr);

        EXPECT_EQ(npu_model_load(nullptr, &buf, 128u, &model), NPU_ERR_INVALID_ARG);
        npu_model_unload(nullptr);
        EXPECT_EQ(npu_kv_bind_table(nullptr, &buf, 128u), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_session_run(nullptr, &buf, &buf, 0u, &res), NPU_ERR_INVALID_ARG);

        /* HAL NULL guards */
        npu_hw_caps_t caps;
        npu_job_desc_t job;
        std::memset(&job, 0, sizeof(job));
        const npu_hal_ops_t *hal_list[2] = { &npu_hal_sim_ops, &npu_hal_pv_ops };
        for (const npu_hal_ops_t *ops : hal_list) {
            EXPECT_EQ(ops->open("", nullptr), NPU_ERR_INVALID_ARG);
            ops->close(nullptr);
            EXPECT_EQ(ops->query_caps(nullptr, &caps), NPU_ERR_INVALID_ARG);
            EXPECT_EQ(ops->alloc_dma(nullptr, 64u, 64u, &buf), NPU_ERR_INVALID_ARG);
            ops->free_dma(nullptr, &buf);
            ops->free_dma(nullptr, nullptr);
            EXPECT_EQ(ops->sync_cache(nullptr, &buf, NPU_CACHE_CLEAN), NPU_ERR_INVALID_ARG);
            EXPECT_EQ(ops->submit_and_wait(nullptr, &job, &res), NPU_ERR_INVALID_ARG);
            EXPECT_EQ(ops->soft_reset(nullptr, 1u), NPU_ERR_INVALID_ARG);
        }

        /* Helper NULL guards */
        npu_sim_backend_set_axi_profile(nullptr, 0u, 0u, 0ULL);
        EXPECT_EQ(npu_sim_backend_get_axi_violations(nullptr), 0u);
        EXPECT_EQ(npu_pv_set_inproc_callback(nullptr, nullptr, nullptr), NPU_ERR_INVALID_ARG);
        npu_cma_pool_init(nullptr, 0ULL, 0u);
        size_t o = 0u, s = 0u;
        uint64_t h = 0ULL;
        EXPECT_EQ(npu_cma_pool_alloc(nullptr, 64u, 64u, &o, &s, &h), NPU_ERR_INVALID_ARG);
        EXPECT_TRUE(!npu_cma_pool_free(nullptr, 1ULL));

        /* Valid context/model with NULL/bad sub-arguments */
        EXPECT_EQ(npu_ctx_create(&npu_hal_sim_ops, "phys_k0=8", &ctx), NPU_OK);
        auto blob = build_npub(0xDEADBEEF00000001ULL, {}, {});
        EXPECT_EQ(npu_model_load(ctx, nullptr, blob.size(), &model), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_model_load(ctx, blob.data(), blob.size(), nullptr), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_model_load(ctx, blob.data(), blob.size(), &model), NPU_OK);

        npu_hal_ctx_t *hctx = npu_runtime_get_hal_ctx(ctx);
        npu_dma_buf_t valid_io;
        EXPECT_EQ(npu_hal_sim_ops.alloc_dma(hctx, 64u, 64u, &valid_io), NPU_OK);

        npu_dma_buf_t bad_align = valid_io;
        bad_align.dma_paddr += 8ULL;
        npu_dma_buf_t bad_49b = valid_io;
        bad_49b.dma_paddr = (1ULL << 48u);
        npu_dma_buf_t bad_zero = valid_io;
        bad_zero.size_bytes = 0u;

        EXPECT_EQ(npu_kv_bind_table(model, nullptr, 128u), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_kv_bind_table(model, &valid_io, 0u), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_kv_bind_table(model, &bad_align, 128u), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_kv_bind_table(model, &bad_49b, 128u), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_kv_bind_table(model, &bad_zero, 128u), NPU_ERR_INVALID_ARG);

        EXPECT_EQ(npu_session_run(model, nullptr, &valid_io, 0u, &res), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_session_run(model, &valid_io, nullptr, 0u, &res), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_session_run(model, &valid_io, &valid_io, 0u, nullptr), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_session_run(model, &bad_align, &valid_io, 0u, &res), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_session_run(model, &valid_io, &bad_49b, 0u, &res), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(npu_session_run(model, &bad_zero, &valid_io, 0u, &res), NPU_ERR_INVALID_ARG);

        npu_hal_sim_ops.free_dma(hctx, &valid_io);
        npu_model_unload(model);
        npu_ctx_destroy(ctx);
    }

    /* 2. Mid-load alloc_dma & sync_cache failure injection -> 0 leaked DMA buffers! */
    {
        g_trk = LeakTracker{};
        npu_runtime_ctx_t *ctx = nullptr;
        EXPECT_EQ(npu_ctx_create(&g_trk_ops, "phys_k0=8,strict_cache=1", &ctx), NPU_OK);

        /* Full model exercises all 6 DMA allocations: cmd, wgt, arena, kv, ctrl_slot, const */
        auto full_blob = build_npub(0xDEADBEEF00000001ULL,
                                    std::vector<uint8_t>(64u, 3u),
                                    std::vector<uint8_t>(64u, 5u),
                                    NPU_CAP_BIT_INT8, 256ULL, 128ULL);

        for (int fail_idx = 1; fail_idx <= 6; ++fail_idx) {
            g_trk.alloc_call_seq = 0;
            g_trk.fail_alloc_at = fail_idx;
            g_trk.fail_sync_at = 0;
            npu_model_t *m = nullptr;
            EXPECT_EQ(npu_model_load(ctx, full_blob.data(), full_blob.size(), &m), NPU_ERR_NO_MEM);
            EXPECT_EQ(m, nullptr);
            EXPECT_EQ(g_trk.alloc_cnt, g_trk.free_cnt);
            EXPECT_EQ(g_trk.live_bytes, 0u);
        }

        for (int fail_idx = 1; fail_idx <= 6; ++fail_idx) {
            g_trk.sync_call_seq = 0;
            g_trk.fail_alloc_at = 0;
            g_trk.fail_sync_at = fail_idx;
            npu_model_t *m = nullptr;
            EXPECT_EQ(npu_model_load(ctx, full_blob.data(), full_blob.size(), &m), NPU_ERR_IO);
            EXPECT_EQ(m, nullptr);
            EXPECT_EQ(g_trk.alloc_cnt, g_trk.free_cnt);
            EXPECT_EQ(g_trk.live_bytes, 0u);
        }

        g_trk.fail_alloc_at = 0;
        g_trk.fail_sync_at = 0;
        npu_ctx_destroy(ctx);
        EXPECT_EQ(g_trk.open_cnt, g_trk.close_cnt);
        EXPECT_EQ(g_trk.alloc_cnt, g_trk.free_cnt);
        EXPECT_EQ(g_trk.live_bytes, 0u);
    }

    /* 3. Multi-context (4 simultaneous) & multi-model interleaved sessions -> exact zero leak */
    {
        g_trk = LeakTracker{};
        constexpr size_t kNumCtx = 4u;
        npu_runtime_ctx_t *ctxs[kNumCtx] = {};
        npu_model_t *m_a[kNumCtx] = {};
        npu_model_t *m_b[kNumCtx] = {};
        npu_dma_buf_t in_b[kNumCtx] = {};
        npu_dma_buf_t out_b[kNumCtx] = {};
        npu_dma_buf_t ext_kv[kNumCtx] = {};

        auto blob_a = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 2u), {},
                                 NPU_CAP_BIT_INT8, 128ULL, 128ULL);
        auto blob_b = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 9u),
                                 std::vector<uint8_t>(64u, 1u),
                                 NPU_CAP_BIT_INT8, 64ULL, 0ULL);

        for (size_t c = 0u; c < kNumCtx; ++c) {
            const char *cfg = (c % 2u == 0u) ? "phys_k0=8,strict_cache=1" : "phys_k0=2,strict_cache=1";
            EXPECT_EQ(npu_ctx_create(&g_trk_ops, cfg, &ctxs[c]), NPU_OK);
            EXPECT_EQ(npu_model_load(ctxs[c], blob_a.data(), blob_a.size(), &m_a[c]), NPU_OK);
            EXPECT_EQ(npu_model_load(ctxs[c], blob_b.data(), blob_b.size(), &m_b[c]), NPU_OK);

            npu_hal_ctx_t *h = npu_runtime_get_hal_ctx(ctxs[c]);
            EXPECT_EQ(g_trk_ops.alloc_dma(h, 64u, 64u, &in_b[c]), NPU_OK);
            EXPECT_EQ(g_trk_ops.alloc_dma(h, 64u, 64u, &out_b[c]), NPU_OK);
            EXPECT_EQ(g_trk_ops.alloc_dma(h, 256u, 64u, &ext_kv[c]), NPU_OK);

            /* Bind external KV twice (first replaces internal KV, second replaces external KV) */
            EXPECT_EQ(npu_kv_bind_table(m_a[c], &ext_kv[c], 512u), NPU_OK);
            EXPECT_EQ(npu_kv_bind_table(m_a[c], &ext_kv[c], 1024u), NPU_OK);
        }

        /* Interleaved execution across all 4 contexts and 8 loaded models */
        for (size_t c = 0u; c < kNumCtx; ++c) {
            npu_job_result_t r1, r2;
            std::memset(in_b[c].cpu_vaddr, static_cast<int>(10u + c), 64u);
            EXPECT_EQ(npu_session_run(m_a[c], &in_b[c], &out_b[c], static_cast<uint32_t>(c), &r1), NPU_OK);
            EXPECT_EQ(static_cast<uint8_t *>(out_b[c].cpu_vaddr)[0],
                      static_cast<uint8_t>((10u + c) + 2u + c));

            EXPECT_EQ(npu_session_run(m_b[c], &in_b[c], &out_b[c], static_cast<uint32_t>(c + 1u), &r2), NPU_OK);
            EXPECT_EQ(static_cast<uint8_t *>(out_b[c].cpu_vaddr)[0],
                      static_cast<uint8_t>((10u + c) + 9u + (c + 1u)));
        }

        /* Reverse/mixed order teardown */
        for (size_t i = 0u; i < kNumCtx; ++i) {
            size_t c = kNumCtx - 1u - i;
            npu_hal_ctx_t *h = npu_runtime_get_hal_ctx(ctxs[c]);
            npu_model_unload(m_b[c]);
            npu_model_unload(m_a[c]);
            g_trk_ops.free_dma(h, &ext_kv[c]);
            g_trk_ops.free_dma(h, &out_b[c]);
            g_trk_ops.free_dma(h, &in_b[c]);
            npu_ctx_destroy(ctxs[c]);
        }

        EXPECT_EQ(g_trk.open_cnt, static_cast<int>(kNumCtx));
        EXPECT_EQ(g_trk.close_cnt, static_cast<int>(kNumCtx));
        EXPECT_EQ(g_trk.alloc_cnt, g_trk.free_cnt);
        EXPECT_EQ(g_trk.live_bytes, 0u);
    }

    /* 4. Repeated 20-cycle create/load/run/unload/destroy stress loop */
    {
        g_trk = LeakTracker{};
        auto blob = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 1u), {});
        for (int iter = 0; iter < 20; ++iter) {
            npu_runtime_ctx_t *ctx = nullptr;
            npu_model_t *m = nullptr;
            EXPECT_EQ(npu_ctx_create(&g_trk_ops, "phys_k0=8,strict_cache=1", &ctx), NPU_OK);
            EXPECT_EQ(npu_model_load(ctx, blob.data(), blob.size(), &m), NPU_OK);
            npu_hal_ctx_t *h = npu_runtime_get_hal_ctx(ctx);
            npu_dma_buf_t ib, ob;
            EXPECT_EQ(g_trk_ops.alloc_dma(h, 64u, 64u, &ib), NPU_OK);
            EXPECT_EQ(g_trk_ops.alloc_dma(h, 64u, 64u, &ob), NPU_OK);
            std::memset(ib.cpu_vaddr, iter & 0x7F, 64u);
            npu_job_result_t r;
            EXPECT_EQ(npu_session_run(m, &ib, &ob, static_cast<uint32_t>(iter), &r), NPU_OK);
            EXPECT_EQ(static_cast<uint8_t *>(ob.cpu_vaddr)[0],
                      static_cast<uint8_t>(((iter & 0x7F) + 1 + iter) & 0xFF));
            g_trk_ops.free_dma(h, &ob);
            g_trk_ops.free_dma(h, &ib);
            npu_model_unload(m);
            npu_ctx_destroy(ctx);
        }
        EXPECT_EQ(g_trk.open_cnt, 20);
        EXPECT_EQ(g_trk.close_cnt, 20);
        EXPECT_EQ(g_trk.alloc_cnt, g_trk.free_cnt);
        EXPECT_EQ(g_trk.live_bytes, 0u);
    }

    ++g_pass;
}

/* ============================================================================
 * UT-RT-10: SW-ECO-03 0x58-0x6F Full 8-Slot O(1) DMA Fence & Legacy (0,0,0) Compat
 * ============================================================================ */
struct FenceSpy {
    int            sync_cnt   = 0;
    int            submit_cnt = 0;
    npu_job_desc_t last_job   = {};
};

static FenceSpy g_fspy;

static npu_status_t fspy_sync_cache(npu_hal_ctx_t *ctx, const npu_dma_buf_t *buf, npu_cache_dir_t dir) {
    g_fspy.sync_cnt++;
    return npu_hal_sim_ops.sync_cache(ctx, buf, dir);
}
static npu_status_t fspy_submit_and_wait(npu_hal_ctx_t *ctx, const npu_job_desc_t *job, npu_job_result_t *res) {
    g_fspy.submit_cnt++;
    g_fspy.last_job = *job;
    return npu_hal_sim_ops.submit_and_wait(ctx, job, res);
}

static uint64_t encode_cfg_seti(uint32_t csr_id, uint64_t imm48) {
    return ((uint64_t)NPU_CLASS_CFG << 60u) |
           ((uint64_t)NPU_OP_CFG_SETI << 54u) |
           ((uint64_t)(csr_id & 0x3Fu) << 48u) |
           (imm48 & 0x0000FFFFFFFFFFFFULL);
}
static uint64_t encode_tma_load_2d(uint32_t base_id, uint16_t l1_dst, uint32_t ext_off) {
    return ((uint64_t)NPU_CLASS_TMA_LD << 60u) |
           ((uint64_t)NPU_OP_TMA_LOAD_2D << 54u) |
           ((uint64_t)(base_id & 0x7u) << 48u) |
           ((uint64_t)l1_dst << 32u) |
           (uint64_t)ext_off;
}
static uint64_t encode_tma_store_2d(uint32_t base_id, uint32_t ext_off, uint16_t l1_src) {
    return ((uint64_t)NPU_CLASS_TMA_ST << 60u) |
           ((uint64_t)NPU_OP_TMA_STORE_2D << 54u) |
           ((uint64_t)(base_id & 0x7u) << 48u) |
           ((uint64_t)ext_off << 16u) |
           (uint64_t)l1_src;
}

static void ut_rt_10_sw_eco_03_8slot_fence_and_legacy_compat() {
    /* 1. Verify exact 128B struct size and SW-ECO-03 field offsets */
    EXPECT_EQ(sizeof(npub_header_t), 128u);
    EXPECT_EQ(offsetof(npub_header_t, ext_io_min_bytes), 0x58u);
    EXPECT_EQ(offsetof(npub_header_t, reserved), 0x70u);

    g_fspy = FenceSpy{};
    npu_hal_ops_t fspy_ops = npu_hal_sim_ops;
    fspy_ops.sync_cache      = fspy_sync_cache;
    fspy_ops.submit_and_wait = fspy_submit_and_wait;

    npu_runtime_ctx_t *rctx = nullptr;
    EXPECT_EQ(npu_ctx_create(&fspy_ops, "phys_k0=8,strict_cache=1", &rctx), NPU_OK);
    npu_hal_ctx_t *hctx = npu_runtime_get_hal_ctx(rctx);

    npu_dma_buf_t in_1024, out_1024, buf_512, buf_64;
    EXPECT_EQ(fspy_ops.alloc_dma(hctx, 1024u, 64u, &in_1024), NPU_OK);
    EXPECT_EQ(fspy_ops.alloc_dma(hctx, 1024u, 64u, &out_1024), NPU_OK);
    EXPECT_EQ(fspy_ops.alloc_dma(hctx, 512u, 64u, &buf_512), NPU_OK);
    EXPECT_EQ(fspy_ops.alloc_dma(hctx, 64u, 64u, &buf_64), NPU_OK);
    std::memset(in_1024.cpu_vaddr, 0x12, 1024u);
    std::memset(out_1024.cpu_vaddr, 0x00, 1024u);

    /* 2. SW-ECO-03 model with ext_io_min_bytes = {1024, 1024, 0}: PASS when >= 1024B */
    auto fenced_blob = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 3u), {},
                                  NPU_CAP_BIT_INT8, 0ULL, 0ULL, 1u, 0u,
                                  1024ULL, 1024ULL, 0ULL);
    npu_model_t *m_fenced = nullptr;
    EXPECT_EQ(npu_model_load(rctx, fenced_blob.data(), fenced_blob.size(), &m_fenced), NPU_OK);

    int sync_before = g_fspy.sync_cnt;
    int sub_before  = g_fspy.submit_cnt;
    npu_job_result_t res;
    EXPECT_EQ(npu_session_run(m_fenced, &in_1024, &out_1024, 0u, &res), NPU_OK);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before + 1);
    EXPECT_EQ(g_fspy.last_job.ext_base[1], 0ULL); /* unused Arena zeroed */
    EXPECT_EQ(g_fspy.last_job.ext_base[2], 0ULL); /* unused KV zeroed */
    EXPECT_EQ(g_fspy.last_job.ext_base[4], in_1024.dma_paddr);
    EXPECT_EQ(g_fspy.last_job.ext_base[5], out_1024.dma_paddr);
    EXPECT_EQ(g_fspy.last_job.ext_base[6], 0ULL); /* unused Const zeroed */
    EXPECT_EQ(g_fspy.last_job.ext_base[7], 0ULL); /* unused Slot 7 zeroed */

    /* 3. Undersized Input0 (512 < 1024) & Output (512 < 1024) -> NPU_ERR_INVALID_ARG + ZERO HW writes */
    sync_before = g_fspy.sync_cnt;
    sub_before  = g_fspy.submit_cnt;
    EXPECT_EQ(npu_session_run(m_fenced, &buf_512, &out_1024, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(g_fspy.sync_cnt, sync_before);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before);

    EXPECT_EQ(npu_session_run(m_fenced, &in_1024, &buf_512, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(g_fspy.sync_cnt, sync_before);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before);

    /* 4. 48-bit ceiling overflow, uint64_t wraparound, and 64B misalignment -> zero HW writes */
    npu_dma_buf_t bad_48b_wrap = out_1024;
    bad_48b_wrap.dma_paddr  = (1ULL << 48u) - 512ULL; /* paddr + 1024 > 2^48 */
    bad_48b_wrap.size_bytes = 1024u;
    EXPECT_EQ(npu_session_run(m_fenced, &in_1024, &bad_48b_wrap, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(g_fspy.sync_cnt, sync_before);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before);

    npu_dma_buf_t bad_49b = in_1024;
    bad_49b.dma_paddr = (1ULL << 48u);
    EXPECT_EQ(npu_session_run(m_fenced, &bad_49b, &out_1024, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(g_fspy.sync_cnt, sync_before);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before);

    npu_dma_buf_t bad_u64_wrap = out_1024;
    bad_u64_wrap.dma_paddr  = 0x0000000800000000ULL;
    bad_u64_wrap.size_bytes = static_cast<size_t>(0xFFFFFFFFFFFFFFF0ULL);
    EXPECT_EQ(npu_session_run(m_fenced, &in_1024, &bad_u64_wrap, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(g_fspy.sync_cnt, sync_before);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before);

    npu_dma_buf_t bad_unaligned = in_1024;
    bad_unaligned.dma_paddr = 0x0000000800001020ULL; /* low 6 bits != 0 */
    EXPECT_EQ(npu_session_run(m_fenced, &bad_unaligned, &out_1024, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(g_fspy.sync_cnt, sync_before);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before);

    /* 5. Slot 7 required (ext_io_min_bytes[2] > 0) rejected with zero HW writes */
    auto slot7_blob = build_npub(0xDEADBEEF00000001ULL, {}, {},
                                 NPU_CAP_BIT_INT8, 0ULL, 0ULL, 1u, 0u,
                                 1024ULL, 1024ULL, 256ULL);
    npu_model_t *m_slot7 = nullptr;
    EXPECT_EQ(npu_model_load(rctx, slot7_blob.data(), slot7_blob.size(), &m_slot7), NPU_OK);
    sync_before = g_fspy.sync_cnt;
    sub_before  = g_fspy.submit_cnt;
    EXPECT_EQ(npu_session_run(m_slot7, &in_1024, &out_1024, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(g_fspy.sync_cnt, sync_before);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before);

    /* 6. Undersized external KV pool rejected by npu_kv_bind_table (Slot 2 min = hdr.kv_size) */
    auto kv_blob = build_npub(0xDEADBEEF00000001ULL, {}, {},
                              NPU_CAP_BIT_INT8, 0ULL, 256ULL, 1u, 0u, 64ULL, 64ULL, 0ULL);
    npu_model_t *m_kv = nullptr;
    EXPECT_EQ(npu_model_load(rctx, kv_blob.data(), kv_blob.size(), &m_kv), NPU_OK);
    EXPECT_EQ(npu_kv_bind_table(m_kv, &buf_64, 128u), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npu_kv_bind_table(m_kv, &buf_512, 128u), NPU_OK);

    /* 7. Legacy (0, 0, 0) compatibility regression: mock cmd passes with 64B I/O buffers */
    auto legacy_mock = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 1u), {},
                                  NPU_CAP_BIT_INT8, 0ULL, 0ULL, 1u, 0u, 0ULL, 0ULL, 0ULL);
    npu_model_t *m_legacy_mock = nullptr;
    EXPECT_EQ(npu_model_load(rctx, legacy_mock.data(), legacy_mock.size(), &m_legacy_mock), NPU_OK);
    sub_before = g_fspy.submit_cnt;
    EXPECT_EQ(npu_session_run(m_legacy_mock, &buf_64, &buf_64, 0u, &res), NPU_OK);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before + 1);
    EXPECT_EQ(g_fspy.last_job.ext_base[7], 0ULL);

    /* 8. Legacy (0, 0, 0) real ISA TMA scan fallback: deduces 1024B for Slot 4 & Slot 5 */
    std::vector<uint8_t> legacy_isa_cmd(6u * 8u, 0u);
    /* CSR_TMA_LD_STRIDE: ext_stride=64B (bits [47:16]), l1_stride=2 lines */
    put_le64(legacy_isa_cmd.data() + 0u,  encode_cfg_seti(CSR_TMA_LD_STRIDE, (64ULL << 16u) | 2ULL));
    /* CSR_TMA_LD_SHAPE: rows=16 (bits [47:32]), row_bytes=64 (bits [31:16]) -> span = 16*64 = 1024B */
    put_le64(legacy_isa_cmd.data() + 8u,  encode_cfg_seti(CSR_TMA_LD_SHAPE,  (16ULL << 32u) | (64ULL << 16u)));
    put_le64(legacy_isa_cmd.data() + 16u, encode_tma_load_2d(4u, 0x0000u, 0u));
    /* CSR_TMA_ST_STRIDE / SHAPE -> Slot 5 span = 16*64 = 1024B */
    put_le64(legacy_isa_cmd.data() + 24u, encode_cfg_seti(CSR_TMA_ST_STRIDE, (64ULL << 16u) | 2ULL));
    put_le64(legacy_isa_cmd.data() + 32u, encode_cfg_seti(CSR_TMA_ST_SHAPE,  (16ULL << 32u) | (64ULL << 16u)));
    put_le64(legacy_isa_cmd.data() + 40u, encode_tma_store_2d(5u, 0u, 0x1000u));

    auto legacy_isa_blob = build_npub_raw_cmd(legacy_isa_cmd, {}, {},
                                              NPU_CAP_BIT_INT8, 0ULL, 0ULL, 1u, 0u, 0ULL, 0ULL, 0ULL);
    npu_model_t *m_legacy_isa = nullptr;
    EXPECT_EQ(npu_model_load(rctx, legacy_isa_blob.data(), legacy_isa_blob.size(), &m_legacy_isa), NPU_OK);

    sync_before = g_fspy.sync_cnt;
    sub_before  = g_fspy.submit_cnt;
    /* 512B input or output rejected by deduced 1024B fence with ZERO HW writes */
    EXPECT_EQ(npu_session_run(m_legacy_isa, &buf_512, &out_1024, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(npu_session_run(m_legacy_isa, &in_1024, &buf_512, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(g_fspy.sync_cnt, sync_before);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before);

    /* 1024B input + 1024B output passes fence (mock sim bridge rejects unknown cmd word, proving it reached HW) */
    (void)npu_session_run(m_legacy_isa, &in_1024, &out_1024, 0u, &res);
    EXPECT_EQ(g_fspy.submit_cnt, sub_before + 1);

    npu_model_unload(m_legacy_isa);
    npu_model_unload(m_legacy_mock);
    npu_model_unload(m_kv);
    npu_model_unload(m_slot7);
    npu_model_unload(m_fenced);
    fspy_ops.free_dma(hctx, &buf_64);
    fspy_ops.free_dma(hctx, &buf_512);
    fspy_ops.free_dma(hctx, &out_1024);
    fspy_ops.free_dma(hctx, &in_1024);
    npu_ctx_destroy(rctx);
    ++g_pass;
}

/* ============================================================================
 * UT-RT-11: Phase 2A-2 CAP_IM2COL (0x20) Zero-Dirty-Write Capability Gate (INV-6)
 * ============================================================================ */
struct CapGateSpy {
    int            alloc_cnt      = 0;
    int            free_cnt       = 0;
    int            sync_cnt       = 0;
    int            submit_cnt     = 0;
    int            soft_reset_cnt = 0;
    npu_job_desc_t last_job       = {};
};

static CapGateSpy g_cspy;

static npu_status_t cspy_alloc_dma(npu_hal_ctx_t *ctx, size_t sz, size_t align, npu_dma_buf_t *buf) {
    g_cspy.alloc_cnt++;
    return npu_hal_sim_ops.alloc_dma(ctx, sz, align, buf);
}
static void cspy_free_dma(npu_hal_ctx_t *ctx, npu_dma_buf_t *buf) {
    if (ctx != nullptr && buf != nullptr && buf->handle != 0ULL) {
        g_cspy.free_cnt++;
    }
    npu_hal_sim_ops.free_dma(ctx, buf);
}
static npu_status_t cspy_sync_cache(npu_hal_ctx_t *ctx, const npu_dma_buf_t *buf, npu_cache_dir_t dir) {
    g_cspy.sync_cnt++;
    return npu_hal_sim_ops.sync_cache(ctx, buf, dir);
}
static npu_status_t cspy_submit_and_wait(npu_hal_ctx_t *ctx, const npu_job_desc_t *job, npu_job_result_t *res) {
    g_cspy.submit_cnt++;
    g_cspy.last_job = *job;
    return npu_hal_sim_ops.submit_and_wait(ctx, job, res);
}
static npu_status_t cspy_soft_reset(npu_hal_ctx_t *ctx, uint32_t mask) {
    g_cspy.soft_reset_cnt++;
    return npu_hal_sim_ops.soft_reset(ctx, mask);
}

static void ut_rt_11_cap_im2col_zero_dirty_write_gate() {
    EXPECT_EQ(CAP_INT8, 0x01u);
    EXPECT_EQ(CAP_FP16, 0x02u);
    EXPECT_EQ(CAP_IM2COL, 0x20u);
    EXPECT_EQ(NPU_CAP_PHASE2A2_MASK, 0x21ULL);

    npu_hal_ops_t cspy_ops = npu_hal_sim_ops;
    cspy_ops.alloc_dma       = cspy_alloc_dma;
    cspy_ops.free_dma        = cspy_free_dma;
    cspy_ops.sync_cache      = cspy_sync_cache;
    cspy_ops.submit_and_wait = cspy_submit_and_wait;
    cspy_ops.soft_reset      = cspy_soft_reset;

    auto vision_blob = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 5u),
                                  std::vector<uint8_t>(256u, 0x11u),
                                  NPU_CAP_PHASE2A2_MASK, 0ULL, 0ULL, 1u, 0u, 64ULL, 64ULL, 0ULL);
    auto mlp_blob    = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 3u), {},
                                  NPU_CAP_BIT_INT8, 0ULL, 0ULL, 1u, 0u, 64ULL, 64ULL, 0ULL);
    auto fp16_blob   = build_npub(0xDEADBEEF00000001ULL, {}, {},
                                  NPU_CAP_BIT_INT8 | NPU_CAP_BIT_FP16, 0ULL, 0ULL, 1u, 0u, 64ULL, 64ULL, 0ULL);

    /* 1. Positive: Phase 2A-2 HW (hw_cap=0x21) admits req_cap_mask=0x21 vision package and executes cleanly */
    {
        g_cspy = CapGateSpy{};
        npu_runtime_ctx_t *ctx = nullptr;
        EXPECT_EQ(npu_ctx_create(&cspy_ops, "phys_k0=8,strict_cache=1,cap_mask=0x21", &ctx), NPU_OK);

        npu_model_t *m_vis = nullptr;
        EXPECT_EQ(npu_model_load(ctx, vision_blob.data(), vision_blob.size(), &m_vis), NPU_OK);
        EXPECT_TRUE(m_vis != nullptr);

        npu_hal_ctx_t *h = npu_runtime_get_hal_ctx(ctx);
        npu_dma_buf_t inb, outb;
        EXPECT_EQ(cspy_ops.alloc_dma(h, 64u, 64u, &inb), NPU_OK);
        EXPECT_EQ(cspy_ops.alloc_dma(h, 64u, 64u, &outb), NPU_OK);
        std::memset(inb.cpu_vaddr, 0x10, 64u);
        std::memset(outb.cpu_vaddr, 0xEE, 64u);

        npu_job_result_t res;
        EXPECT_EQ(npu_session_run(m_vis, &inb, &outb, 1u, &res), NPU_OK);
        EXPECT_EQ(static_cast<uint8_t *>(outb.cpu_vaddr)[0], static_cast<uint8_t>(0x10u + 5u + 1u));
        EXPECT_EQ(npu_sim_backend_get_axi_violations(h), 0u);

        /* Table 2-4 row 4: Iter-2B FP16 model (0x03) rejected on 0x21 HW with zero alloc/submit */
        int alloc_before = g_cspy.alloc_cnt;
        int sync_before  = g_cspy.sync_cnt;
        int sub_before   = g_cspy.submit_cnt;
        int rst_before   = g_cspy.soft_reset_cnt;
        npu_model_t *m_fp16 = nullptr;
        EXPECT_EQ(npu_model_load(ctx, fp16_blob.data(), fp16_blob.size(), &m_fp16), NPU_ERR_CAP_MISMATCH);
        EXPECT_EQ(m_fp16, nullptr);
        EXPECT_EQ(g_cspy.alloc_cnt, alloc_before);
        EXPECT_EQ(g_cspy.sync_cnt, sync_before);
        EXPECT_EQ(g_cspy.submit_cnt, sub_before);
        EXPECT_EQ(g_cspy.soft_reset_cnt, rst_before);

        cspy_ops.free_dma(h, &outb);
        cspy_ops.free_dma(h, &inb);
        npu_model_unload(m_vis);
        npu_ctx_destroy(ctx);
        EXPECT_EQ(g_cspy.alloc_cnt, g_cspy.free_cnt);
    }

    /* 2. Negative: Legacy Iter-1 HW (hw_cap=0x01) rejects req_cap_mask=0x21 with ZERO alloc/MMIO/submit,
     *    and SAME context remains clean READY to load & run a 0x01 MLP package */
    {
        g_cspy = CapGateSpy{};
        npu_runtime_ctx_t *ctx = nullptr;
        EXPECT_EQ(npu_ctx_create(&cspy_ops, "phys_k0=8,strict_cache=1,cap_mask=0x01", &ctx), NPU_OK);

        npu_model_t *m_vis = reinterpret_cast<npu_model_t *>(0x1);
        EXPECT_EQ(npu_model_load(ctx, vision_blob.data(), vision_blob.size(), &m_vis), NPU_ERR_CAP_MISMATCH);
        EXPECT_EQ(m_vis, nullptr);
        EXPECT_EQ(g_cspy.alloc_cnt, 0);
        EXPECT_EQ(g_cspy.sync_cnt, 0);
        EXPECT_EQ(g_cspy.submit_cnt, 0);
        EXPECT_EQ(g_cspy.soft_reset_cnt, 0);
        EXPECT_EQ(npu_sim_backend_get_axi_violations(npu_runtime_get_hal_ctx(ctx)), 0u);

        /* Same context immediately loads & executes 0x01 MLP cleanly */
        npu_model_t *m_mlp = nullptr;
        EXPECT_EQ(npu_model_load(ctx, mlp_blob.data(), mlp_blob.size(), &m_mlp), NPU_OK);
        EXPECT_TRUE(m_mlp != nullptr);

        npu_hal_ctx_t *h = npu_runtime_get_hal_ctx(ctx);
        npu_dma_buf_t inb, outb;
        EXPECT_EQ(cspy_ops.alloc_dma(h, 64u, 64u, &inb), NPU_OK);
        EXPECT_EQ(cspy_ops.alloc_dma(h, 64u, 64u, &outb), NPU_OK);
        std::memset(inb.cpu_vaddr, 0x22, 64u);
        std::memset(outb.cpu_vaddr, 0xEE, 64u);

        npu_job_result_t res;
        EXPECT_EQ(npu_session_run(m_mlp, &inb, &outb, 4u, &res), NPU_OK);
        EXPECT_EQ(res.irq_status, NPU_IRQ_BIT_ALL_DONE);
        EXPECT_EQ(static_cast<uint8_t *>(outb.cpu_vaddr)[0], static_cast<uint8_t>(0x22u + 3u + 4u));
        EXPECT_EQ(g_cspy.submit_cnt, 1);

        cspy_ops.free_dma(h, &outb);
        cspy_ops.free_dma(h, &inb);
        npu_model_unload(m_mlp);
        npu_ctx_destroy(ctx);
        EXPECT_EQ(g_cspy.alloc_cnt, g_cspy.free_cnt);
    }

    /* 3. Negative: Zero-cap stub (hw_cap=0x00) rejects both 0x21 and 0x01 with ZERO alloc/submit */
    {
        g_cspy = CapGateSpy{};
        npu_runtime_ctx_t *ctx = nullptr;
        EXPECT_EQ(npu_ctx_create(&cspy_ops, "phys_k0=8,strict_cache=1,cap_mask=0x00", &ctx), NPU_OK);

        npu_model_t *m_bad = nullptr;
        EXPECT_EQ(npu_model_load(ctx, vision_blob.data(), vision_blob.size(), &m_bad), NPU_ERR_CAP_MISMATCH);
        EXPECT_EQ(m_bad, nullptr);
        EXPECT_EQ(npu_model_load(ctx, mlp_blob.data(), mlp_blob.size(), &m_bad), NPU_ERR_CAP_MISMATCH);
        EXPECT_EQ(m_bad, nullptr);
        EXPECT_EQ(g_cspy.alloc_cnt, 0);
        EXPECT_EQ(g_cspy.sync_cnt, 0);
        EXPECT_EQ(g_cspy.submit_cnt, 0);
        EXPECT_EQ(g_cspy.soft_reset_cnt, 0);

        npu_ctx_destroy(ctx);
    }

    /* 4. Defense-in-depth: direct HAL submit_and_wait() assertion on cap_mask=0x00 performs ZERO MMIO writes */
    {
        MmioSpy spy;
        npu_hw_caps_t zero_caps = { 0x01010000u, 0x0ULL, 0x10400448u, 1u, 256u, 0u };
        npu_job_desc_t job;
        std::memset(&job, 0, sizeof(job));
        job.core_mask     = 0x1u;
        job.cmd_paddr     = 0x0000000100000000ULL;
        job.cmd_len_bytes = 64u;
        job.ext_base[4]   = 0x0000000100001000ULL;
        job.ext_base[5]   = 0x0000000100002000ULL;

        npu_job_result_t res;
        EXPECT_EQ(csu_helper_submit_and_wait(&g_spy_ops, &spy, &zero_caps, &job, &res), NPU_ERR_CAP_MISMATCH);
        EXPECT_EQ(spy.doorbell_cnt, 0u);
        EXPECT_EQ(spy.armed_cnt, 0u);
        EXPECT_EQ(spy.barrier_cnt, 0u);
        EXPECT_EQ(spy.cmd_lo, 0u);
        EXPECT_EQ(spy.cmd_hi, 0u);
        EXPECT_EQ(spy.ext_lo[4], 0u);
        EXPECT_EQ(spy.ext_lo[5], 0u);
    }

    ++g_pass;
}

/* ============================================================================
 * UT-RT-12: EXT_BASE[6] 256B LUT ConstBlob Fence & EXT_BASE[5] Multi-Output Handoff (INV-7)
 * ============================================================================ */
struct LutSyncSpy {
    int             alloc_cnt          = 0;
    int             free_cnt           = 0;
    int             submit_cnt         = 0;
    int             post_out_clean_inv = 0;
    bool            submitted_seen     = false;
    uint64_t        tracked_out_paddr  = 0ULL;
    npu_job_desc_t  last_job           = {};
};

static LutSyncSpy g_lspy;

static npu_status_t lspy_alloc_dma(npu_hal_ctx_t *ctx, size_t sz, size_t align, npu_dma_buf_t *buf) {
    g_lspy.alloc_cnt++;
    return npu_hal_sim_ops.alloc_dma(ctx, sz, align, buf);
}
static void lspy_free_dma(npu_hal_ctx_t *ctx, npu_dma_buf_t *buf) {
    if (ctx != nullptr && buf != nullptr && buf->handle != 0ULL) {
        g_lspy.free_cnt++;
    }
    npu_hal_sim_ops.free_dma(ctx, buf);
}
static npu_status_t lspy_sync_cache(npu_hal_ctx_t *ctx, const npu_dma_buf_t *buf, npu_cache_dir_t dir) {
    if (g_lspy.submitted_seen && buf != nullptr &&
        buf->dma_paddr == g_lspy.tracked_out_paddr &&
        dir == NPU_CACHE_CLEAN_INVAL) {
        g_lspy.post_out_clean_inv++;
    }
    return npu_hal_sim_ops.sync_cache(ctx, buf, dir);
}
static npu_status_t lspy_submit_and_wait(npu_hal_ctx_t *ctx, const npu_job_desc_t *job, npu_job_result_t *res) {
    g_lspy.submit_cnt++;
    g_lspy.submitted_seen = true;
    g_lspy.last_job = *job;
    return npu_hal_sim_ops.submit_and_wait(ctx, job, res);
}

static void ut_rt_12_ext6_lut_const_fence_and_ext5_multi_output_sync() {
    g_lspy = LutSyncSpy{};
    npu_hal_ops_t lspy_ops = npu_hal_sim_ops;
    lspy_ops.alloc_dma       = lspy_alloc_dma;
    lspy_ops.free_dma        = lspy_free_dma;
    lspy_ops.sync_cache      = lspy_sync_cache;
    lspy_ops.submit_and_wait = lspy_submit_and_wait;

    npu_runtime_ctx_t *ctx = nullptr;
    EXPECT_EQ(npu_ctx_create(&lspy_ops, "phys_k0=8,strict_cache=1,cap_mask=0x21", &ctx), NPU_OK);
    npu_hal_ctx_t *h = npu_runtime_get_hal_ctx(ctx);

    /* 1. Build 256B deduplicated SiLU-like LUT for EXT_BASE[6] and 192B multi-output EXT_BASE[5]
     *    (128B FP16 0x8 branch @ +0, 64B INT8 0x0 branch @ +128, both 64B aligned) */
    std::vector<uint8_t> lut256(256u, 0u);
    for (size_t i = 0u; i < 256u; ++i) {
        lut256[i] = static_cast<uint8_t>((i * 5u + 17u) & 0xFFu);
    }
    auto vis_lut_blob = build_npub(0xDEADBEEF00000021ULL, std::vector<uint8_t>(64u, 1u), lut256,
                                   NPU_CAP_PHASE2A2_MASK, 0ULL, 0ULL, 1u, 0u,
                                   64ULL, 192ULL, 0ULL);

    npu_model_t *m_lut = nullptr;
    EXPECT_EQ(npu_model_load(ctx, vis_lut_blob.data(), vis_lut_blob.size(), &m_lut), NPU_OK);
    EXPECT_TRUE(m_lut != nullptr);

    npu_dma_buf_t in_64, out_192, out_small_128;
    EXPECT_EQ(lspy_ops.alloc_dma(h, 64u, 64u, &in_64), NPU_OK);
    EXPECT_EQ(lspy_ops.alloc_dma(h, 192u, 64u, &out_192), NPU_OK);
    EXPECT_EQ(lspy_ops.alloc_dma(h, 128u, 64u, &out_small_128), NPU_OK);

    for (size_t i = 0u; i < 64u; ++i) {
        static_cast<uint8_t *>(in_64.cpu_vaddr)[i] = static_cast<uint8_t>((i * 3u + 7u) & 0xFFu);
    }
    /* Dirty output buffer before run to verify pre-doorbell CLEAN + post-IRQ CLEAN_INVAL (dma_sync_for_cpu) */
    std::memset(out_192.cpu_vaddr, 0xEE, 192u);
    g_lspy.tracked_out_paddr = out_192.dma_paddr;
    g_lspy.submitted_seen = false;
    g_lspy.post_out_clean_inv = 0;

    npu_job_result_t res;
    EXPECT_EQ(npu_session_run(m_lut, &in_64, &out_192, 0u, &res), NPU_OK);
    EXPECT_EQ(res.irq_status, NPU_IRQ_BIT_ALL_DONE);
    EXPECT_EQ(res.comp_code, 0x2A02u);

    /* Verify EXT_BASE[6] (256B LUT ConstBlob) and EXT_BASE[5] (192B multi-output) 64B alignment */
    EXPECT_TRUE(g_lspy.last_job.ext_base[6] != 0ULL);
    EXPECT_EQ(g_lspy.last_job.ext_base[6] & 63ULL, 0ULL);
    EXPECT_EQ(g_lspy.last_job.ext_base[5], out_192.dma_paddr);
    EXPECT_EQ(g_lspy.last_job.ext_base[5] & 63ULL, 0ULL);
    EXPECT_EQ(g_lspy.post_out_clean_inv, 1);

    /* Verify 0-ULP bit-exact delivery of BOTH 64B-aligned output branches for Host DFL/NMS */
    const auto *out_bytes = static_cast<const uint8_t *>(out_192.cpu_vaddr);
    for (size_t i = 0u; i < 64u; ++i) {
        uint8_t idx = static_cast<uint8_t>((i * 3u + 7u) & 0xFFu);
        uint8_t exp_u8 = lut256[idx];
        uint16_t exp_fp16 = static_cast<uint16_t>(0x3C00u | static_cast<uint16_t>(exp_u8));
        uint16_t got_fp16 = static_cast<uint16_t>(out_bytes[i * 2u]) |
                            static_cast<uint16_t>(static_cast<uint16_t>(out_bytes[i * 2u + 1u]) << 8u);
        EXPECT_EQ(got_fp16, exp_fp16);
        EXPECT_EQ(out_bytes[128u + i], exp_u8);
    }

    /* 2. Negative EXT_BASE[5] fence: undersized 128B buffer (< 192B multi-output min) rejected with 0 submit */
    int sub_before = g_lspy.submit_cnt;
    EXPECT_EQ(npu_session_run(m_lut, &in_64, &out_small_128, 0u, &res), NPU_ERR_INVALID_ARG);
    EXPECT_EQ(g_lspy.submit_cnt, sub_before);

    /* 3. Negative EXT_BASE[6] ConstBlob fence: unaligned const_offset & OOB const_size rejected with 0 alloc_dma */
    {
        int alloc_before = g_lspy.alloc_cnt;
        auto bad_const_align = vis_lut_blob;
        put_le64(bad_const_align.data() + 48u, 256ULL + 32ULL); /* not 64B aligned */
        recompute_npub_crcs(bad_const_align);
        npu_model_t *m_bad = nullptr;
        EXPECT_EQ(npu_model_load(ctx, bad_const_align.data(), bad_const_align.size(), &m_bad), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(m_bad, nullptr);

        auto bad_const_oob = vis_lut_blob;
        put_le64(bad_const_oob.data() + 56u, 512ULL); /* exceeds file payload */
        recompute_npub_crcs(bad_const_oob);
        EXPECT_EQ(npu_model_load(ctx, bad_const_oob.data(), bad_const_oob.size(), &m_bad), NPU_ERR_INVALID_ARG);
        EXPECT_EQ(m_bad, nullptr);
        EXPECT_EQ(g_lspy.alloc_cnt, alloc_before);
    }

    /* 4. Unused ConstBlob (const_size == 0) forces EXT_BASE[6] == 0 */
    {
        auto no_const_blob = build_npub(0xDEADBEEF00000001ULL, std::vector<uint8_t>(64u, 2u), {},
                                        NPU_CAP_PHASE2A2_MASK, 0ULL, 0ULL, 1u, 0u, 64ULL, 64ULL, 0ULL);
        npu_model_t *m_nc = nullptr;
        EXPECT_EQ(npu_model_load(ctx, no_const_blob.data(), no_const_blob.size(), &m_nc), NPU_OK);
        EXPECT_EQ(npu_session_run(m_nc, &in_64, &out_192, 0u, &res), NPU_OK);
        EXPECT_EQ(g_lspy.last_job.ext_base[6], 0ULL);
        npu_model_unload(m_nc);
    }

    lspy_ops.free_dma(h, &out_small_128);
    lspy_ops.free_dma(h, &out_192);
    lspy_ops.free_dma(h, &in_64);
    npu_model_unload(m_lut);
    npu_ctx_destroy(ctx);
    EXPECT_EQ(g_lspy.alloc_cnt, g_lspy.free_cnt);
    ++g_pass;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <fixture_valid.npub> <mock_pv_worker.py>\n", argv[0]);
        return 2;
    }
    const char *fixture_path = argv[1];
    const char *worker_path  = argv[2];

    std::printf("Running Edge-AI NPU Host Runtime & NpuHal White-Box Unit Tests...\n");
    ut_rt_01_crc32_and_python_fixture(fixture_path);
    ut_rt_02_npub_loader_full_robustness();
    ut_rt_03_48bit_ext_base_split_and_mmio_bounds();
    ut_rt_04_faults_soft_reset_state_clear_and_recovery();
    ut_rt_05_strict_cache_contract_all_paths();
    ut_rt_06_session_run_kv_bind_and_seq_pos_latency();
    ut_rt_07_polymorphic_backends_and_cross_parity(fixture_path, worker_path);
    ut_rt_08_cma_pool_and_uio_edges();
    ut_rt_09_multi_ctx_session_zero_leak_and_null_defense();
    ut_rt_10_sw_eco_03_8slot_fence_and_legacy_compat();
    ut_rt_11_cap_im2col_zero_dirty_write_gate();
    ut_rt_12_ext6_lut_const_fence_and_ext5_multi_output_sync();

    std::printf("SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
