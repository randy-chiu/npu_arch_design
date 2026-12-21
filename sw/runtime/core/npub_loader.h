/* sw/runtime/core/npub_loader.h — Frozen 128B .npub Container Parser & Verifier
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §3.1, §3.3, §3.4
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

/* Parsed 128-Byte .npub Header matching sw/compiler/ir/npub_format.py (<4sHHQQQQQQQQQII40s) */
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
    uint8_t  reserved[40];
} npub_header_t;

/* Parses and validates magic, ISA major, IEEE CRC32 (header & payload), req_cap_mask,
 * 64B section alignment, 8B cmd alignment, and overflow-safe bounds against hw_caps. */
npu_status_t npub_parse_and_validate(const void *npub_data, size_t npub_size,
                                     const npu_hw_caps_t *hw_caps,
                                     npub_header_t *out_hdr);

#ifdef __cplusplus
}
#endif

#endif /* NPUB_LOADER_H */
