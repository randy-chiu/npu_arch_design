/* sw/runtime/core/npub_loader.h — Frozen 128B .npub Container Parser & Verifier
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §2.1, §2.2
 * Contracts: sw/compiler/ir/npub_format.py, sw/runtime/include/npu_hal.h
 */
#ifndef NPUB_LOADER_H
#define NPUB_LOADER_H

#include <stddef.h>
#include <stdint.h>
#include "npu_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NPUB_HEADER_SIZE 128u

/* Parsed 128-Byte .npub Header matching sw/compiler/ir/npub_format.py (<4sHHQQQQQQQQQII3Q16s) */
typedef struct {
    uint8_t  magic[4];
    uint16_t isa_major;
    uint16_t isa_minor;
    uint64_t req_cap_mask;
    uint64_t cmd_offset;
    uint64_t cmd_size;
    uint64_t wgt_offset;
    uint64_t wgt_size;
    uint64_t const_offset;
    uint64_t const_size;
    uint64_t arena_size;
    uint64_t kv_size;
    uint32_t header_crc32;
    uint32_t payload_crc32;
    uint64_t ext_io_min_bytes[3]; /* 0x58-0x6F: Slot 4 Input0, Slot 5 Output, Slot 7 Ext/L2 */
    uint8_t  reserved[16];        /* 0x70-0x7F: reserved, must be all 0x00 */
} npub_header_t;

#ifdef __cplusplus
static_assert(sizeof(npub_header_t) == NPUB_HEADER_SIZE, "npub_header_t must be 128 bytes");
static_assert(offsetof(npub_header_t, ext_io_min_bytes) == 0x58u, "ext_io_min_bytes must be at 0x58");
static_assert(offsetof(npub_header_t, reserved) == 0x70u, "reserved must be at 0x70");
#else
_Static_assert(sizeof(npub_header_t) == NPUB_HEADER_SIZE, "npub_header_t must be 128 bytes");
_Static_assert(offsetof(npub_header_t, ext_io_min_bytes) == 0x58u, "ext_io_min_bytes must be at 0x58");
_Static_assert(offsetof(npub_header_t, reserved) == 0x70u, "reserved must be at 0x70");
#endif

/* Parses and validates magic, IEEE CRC32 (header then payload), reserved[0..15] == 0,
 * ISA major/minor, req_cap_mask, 64B section alignment, 8B cmd alignment, overflow-safe
 * section bounds (no trailing 64B pad required on ConstBlob), and SW-ECO-03 fence metadata. */
npu_status_t npub_parse_and_validate(const void *npub_data, size_t npub_size,
                                     const npu_hw_caps_t *hw_caps,
                                     npub_header_t *out_hdr);

#ifdef __cplusplus
}
#endif

#endif /* NPUB_LOADER_H */
