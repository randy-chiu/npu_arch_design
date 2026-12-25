/* sw/runtime/hal/npu_sim_bridge.h — Single Canonical C ABI (3.3 sw-runtime & 4.1 verif-qa)
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §4.1, §4.2
 * Contracts: sw/runtime/include/npu_hal.h
 * Locked by Iter-1 Stage 1 Red-Team P0-2 (#23 / #26). Included by verif/ via -Isw/runtime/hal.
 */
#ifndef NPU_SIM_BRIDGE_H
#define NPU_SIM_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* AXI4 response codes (matching AMBA AXI4 RRESP / BRESP) */
#define NPU_SIM_AXI_OKAY    0
#define NPU_SIM_AXI_SLVERR  2
#define NPU_SIM_AXI_DECERR  3

/* Contiguous byte-span callbacks: Verilator AXI slave decomposes WSTRB before calling wr. */
typedef int  (*npu_sim_ddr_read_fn)(void *user_ctx, uint64_t paddr48, uint8_t *dst, size_t len);
typedef int  (*npu_sim_ddr_write_fn)(void *user_ctx, uint64_t paddr48, const uint8_t *src, size_t len);
/* Optional write-completion hook for L2 Epoch Scoreboard (fired on AXI B-channel handshake). */
typedef void (*npu_sim_bresp_hook_fn)(void *user_ctx, uint64_t paddr48, const uint8_t *data, size_t len);

/* Unified cfg keys: phys_k0=<8|2>,fst=<path>,seed=<u32>,max_stall=<u32>,axi_check=<0|1>
 * Runs initial 4-cycle active-low rst_n=0 reset sequence before returning. */
int      npu_sim_create(const char *cfg, void **out_h);
void     npu_sim_destroy(void *h);

/* Returns 0 on success, -1 (NPU_ERR_INVALID_ARG) on NULL handle/callback. */
int      npu_sim_register_mem_cbs(void *h, void *user_ctx,
                                  npu_sim_ddr_read_fn rd, npu_sim_ddr_write_fn wr);
int      npu_sim_register_bresp_hook(void *h, void *user_ctx, npu_sim_bresp_hook_fn hook);

/* AXI4-Lite Master helpers driving Global CSU MMIO (0=OK, -1=invalid arg, -6=AXI err) */
int      npu_sim_mmio_write32(void *h, uint32_t offset, uint32_t val);
int      npu_sim_mmio_read32(void *h, uint32_t offset, uint32_t *out_val);

/* Clock stepping & IRQ wait:
 * step_until_irq returns 0 with *out_irq=1 when irq_out==1,
 * or -5 (NPU_ERR_TIMEOUT) with *out_irq=0 when max_cycles expires. */
int      npu_sim_step_cycles(void *h, uint64_t n_cycles);
int      npu_sim_step_until_irq(void *h, uint64_t max_cycles, int *out_irq, uint64_t *out_cycles);

/* DV backpressure / fault injection & AXI4 protocol checker counter */
void     npu_sim_set_axi_profile(void *h, uint32_t seed, uint32_t max_stall_cyc, uint64_t fault_addr_or_0);
uint32_t npu_sim_get_axi_violations(void *h);

#ifdef __cplusplus
}
#endif
#endif /* NPU_SIM_BRIDGE_H */
