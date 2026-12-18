/* sw/runtime/core/npu_crc32.h — IEEE 802.3 CRC-32 (0xEDB88320, bit-exact with Python zlib.crc32) */
#ifndef NPU_CRC32_H
#define NPU_CRC32_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

uint32_t npu_crc32_ieee(const void *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* NPU_CRC32_H */
