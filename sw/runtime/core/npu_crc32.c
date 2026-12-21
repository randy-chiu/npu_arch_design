/* sw/runtime/core/npu_crc32.c — IEEE 802.3 CRC-32 (0xEDB88320, matches Python zlib.crc32)
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §1.1, §3.4, §6.3
 * Contracts: sw/compiler/ir/npub_format.py
 */
#include "npu_crc32.h"

#include <pthread.h>

static uint32_t       g_crc32_table[256];
static pthread_once_t g_crc32_once = PTHREAD_ONCE_INIT;

static void npu_crc32_init_table(void) {
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c = i;
        for (uint32_t bit = 0u; bit < 8u; ++bit) {
            if ((c & 1u) != 0u) {
                c = (c >> 1u) ^ 0xEDB88320u;
            } else {
                c >>= 1u;
            }
        }
        g_crc32_table[i] = c;
    }
}

uint32_t npu_crc32_ieee(const void *data, size_t len) {
    (void)pthread_once(&g_crc32_once, npu_crc32_init_table);
    uint32_t crc = 0xFFFFFFFFu;
    if (data == NULL || len == 0u) {
        return 0u;
    }
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < len; ++i) {
        crc = (crc >> 8u) ^ g_crc32_table[(crc ^ p[i]) & 0xFFu];
    }
    return crc ^ 0xFFFFFFFFu;
}
