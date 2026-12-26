/* sw/runtime/core/npub_loader.c — Frozen 128B .npub Parser & Integrity Validator
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §2.1, §2.2, §2.3
 * Contracts: sw/compiler/ir/npub_format.py, sw/runtime/include/npu_hal.h
 */
#include "npub_loader.h"
#include "npu_crc32.h"
#include "npu_sku_params.h"

#include <limits.h>
#include <string.h>

#define NPUB_DMA_ADDR_LIMIT (1ULL << NPU_EXT_ADDR_BITS)

static uint16_t read_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static uint32_t read_le32(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static uint64_t read_le64(const uint8_t *p) {
    return ((uint64_t)read_le32(p)) | ((uint64_t)read_le32(p + 4u) << 32u);
}

static npu_status_t validate_section_bounds(uint64_t offset, uint64_t size, size_t npub_size) {
    if ((offset & 63ULL) != 0ULL) {
        return NPU_ERR_INVALID_ARG;
    }
    if (offset < (uint64_t)NPUB_HEADER_SIZE || offset > (uint64_t)npub_size) {
        return NPU_ERR_INVALID_ARG;
    }
    if (size > ((uint64_t)npub_size - offset)) {
        return NPU_ERR_INVALID_ARG;
    }
    return NPU_OK;
}

npu_status_t npub_parse_and_validate(const void *npub_data, size_t npub_size,
                                     const npu_hw_caps_t *hw_caps,
                                     npub_header_t *out_hdr) {
    if (npub_data == NULL || hw_caps == NULL || out_hdr == NULL ||
        npub_size < NPUB_HEADER_SIZE) {
        return NPU_ERR_INVALID_ARG;
    }

    const uint8_t *blob = (const uint8_t *)npub_data;
    npub_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));

    memcpy(hdr.magic, blob, 4u);
    hdr.isa_major     = read_le16(blob + 4u);
    hdr.isa_minor     = read_le16(blob + 6u);
    hdr.req_cap_mask  = read_le64(blob + 8u);
    hdr.cmd_offset    = read_le64(blob + 16u);
    hdr.cmd_size      = read_le64(blob + 24u);
    hdr.wgt_offset    = read_le64(blob + 32u);
    hdr.wgt_size      = read_le64(blob + 40u);
    hdr.const_offset  = read_le64(blob + 48u);
    hdr.const_size    = read_le64(blob + 56u);
    hdr.arena_size    = read_le64(blob + 64u);
    hdr.kv_size       = read_le64(blob + 72u);
    hdr.header_crc32        = read_le32(blob + 80u);
    hdr.payload_crc32       = read_le32(blob + 84u);
    hdr.ext_io_min_bytes[0] = read_le64(blob + 88u);  /* 0x58: Slot 4 Input0 */
    hdr.ext_io_min_bytes[1] = read_le64(blob + 96u);  /* 0x60: Slot 5 Output */
    hdr.ext_io_min_bytes[2] = read_le64(blob + 104u); /* 0x68: Slot 7 Ext/L2 */
    memcpy(hdr.reserved, blob + 112u, 16u);           /* 0x70-0x7F: reserved */

    /* 1. Magic, Dual IEEE CRC-32 (header first, then payload), and reserved[0..15] == 0 */
    if (memcmp(hdr.magic, "NPUB", 4u) != 0) {
        return NPU_ERR_INVALID_ARG;
    }

    uint8_t hdr_zero_crc[NPUB_HEADER_SIZE];
    memcpy(hdr_zero_crc, blob, NPUB_HEADER_SIZE);
    memset(hdr_zero_crc + 80u, 0, 4u);
    if (npu_crc32_ieee(hdr_zero_crc, NPUB_HEADER_SIZE) != hdr.header_crc32) {
        return NPU_ERR_INVALID_ARG;
    }
    if (npu_crc32_ieee(blob + NPUB_HEADER_SIZE, npub_size - NPUB_HEADER_SIZE) != hdr.payload_crc32) {
        return NPU_ERR_INVALID_ARG;
    }
    for (size_t i = 0u; i < sizeof(hdr.reserved); ++i) {
        if (hdr.reserved[i] != 0u) {
            return NPU_ERR_INVALID_ARG;
        }
    }

    /* 2. Three-axis negotiation: ISA major/minor, capability mask (incl. CAP_IM2COL 0x20 / CAP_FP16 0x02),
     *    and geometry (p1_runtime_hal_lld.md §2.1 & §2.3: zero-dirty-write gate before any DMA/MMIO). */
    uint32_t hw_major = (hw_caps->isa_ver >> 16u) & 0xFFu;
    uint32_t hw_minor = (hw_caps->isa_ver >> 8u) & 0xFFu;
    if ((uint32_t)hdr.isa_major != hw_major || (uint32_t)hdr.isa_minor > hw_minor) {
        return NPU_ERR_CAP_MISMATCH;
    }
    if ((hdr.req_cap_mask & ~hw_caps->cap_mask) != 0ULL) {
        return NPU_ERR_CAP_MISMATCH;
    }
    if (hw_caps->num_cores == 0u || hw_caps->l1_kb == 0u) {
        return NPU_ERR_CAP_MISMATCH;
    }

    /* 3. Section alignment, cmd 8B granularity, overflow-safe bounds (ConstBlob needs no 64B tail pad),
     *    and SW-ECO-03 ext_io_min_bytes 48-bit physical ceiling check */
    if (hdr.cmd_size == 0ULL || (hdr.cmd_size & 7ULL) != 0ULL || hdr.cmd_size > (uint64_t)UINT32_MAX) {
        return NPU_ERR_INVALID_ARG;
    }
    if (validate_section_bounds(hdr.cmd_offset, hdr.cmd_size, npub_size) != NPU_OK) {
        return NPU_ERR_INVALID_ARG;
    }
    if (validate_section_bounds(hdr.wgt_offset, hdr.wgt_size, npub_size) != NPU_OK) {
        return NPU_ERR_INVALID_ARG;
    }
    if (validate_section_bounds(hdr.const_offset, hdr.const_size, npub_size) != NPU_OK) {
        return NPU_ERR_INVALID_ARG;
    }
    for (size_t i = 0u; i < 3u; ++i) {
        if (hdr.ext_io_min_bytes[i] > NPUB_DMA_ADDR_LIMIT) {
            return NPU_ERR_INVALID_ARG;
        }
    }

    *out_hdr = hdr;
    return NPU_OK;
}
