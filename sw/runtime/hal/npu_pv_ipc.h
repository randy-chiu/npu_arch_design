/* sw/runtime/hal/npu_pv_ipc.h — Canonical PVBackend <-> pv_worker.py IPC Contract (P0-1 Locked)
 * Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
 * Sections: §3.1, §3.2
 * Contracts: sw/runtime/include/npu_hal.h
 * Wire framing: Little-Endian <II [msg_type, payload_len]; responses set (msg_type | 0x80000000u).
 */
#ifndef NPU_PV_IPC_H
#define NPU_PV_IPC_H

#include <stddef.h>
#include <stdint.h>
#include "npu_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NPU_PV_RSP_FLAG           0x80000000u

#define NPU_PV_MSG_QUERY_CAPS     0x00000001u
#define NPU_PV_MSG_SUBMIT_JOB     0x00000002u
#define NPU_PV_MSG_SOFT_RESET     0x00000003u
#define NPU_PV_MSG_SHUTDOWN       0x00000004u

#define NPU_PV_RSP_QUERY_CAPS     (NPU_PV_MSG_QUERY_CAPS | NPU_PV_RSP_FLAG)
#define NPU_PV_RSP_SUBMIT_JOB     (NPU_PV_MSG_SUBMIT_JOB | NPU_PV_RSP_FLAG)
#define NPU_PV_RSP_SOFT_RESET     (NPU_PV_MSG_SOFT_RESET | NPU_PV_RSP_FLAG)
#define NPU_PV_RSP_SHUTDOWN       (NPU_PV_MSG_SHUTDOWN   | NPU_PV_RSP_FLAG)

#define NPU_PV_HDR_BYTES          8u   /* <II */
#define NPU_PV_RSP_CAPS_BYTES     32u  /* <iIQIIII */
#define NPU_PV_REQ_SUBMIT_FIXED   88u  /* <IQII8QI */
#define NPU_PV_REGION_DESC_BYTES  24u  /* <QQQ */
#define NPU_PV_RSP_SUBMIT_BYTES   44u  /* <iQ5IIII */
#define NPU_PV_REQ_RESET_BYTES    4u   /* <I */
#define NPU_PV_RSP_RESET_BYTES    4u   /* <i */

/* Descriptor passed to optional in-process callback (Python ctypes / unit tests) */
typedef struct {
    uint64_t dma_paddr;
    size_t   size_bytes;
    void    *cpu_vaddr;
} npu_pv_mem_view_t;

typedef npu_status_t (*npu_pv_inproc_exec_fn)(
    void *user_ctx,
    const npu_job_desc_t *job,
    const npu_pv_mem_view_t *regions,
    size_t region_cnt,
    npu_job_result_t *out_res);

/* Optional in-process hook for Python ctypes harnesses (avoids spawning a second Python process).
 * Must be called on a PVBackend npu_hal_ctx_t opened with dev_path containing "inproc=1". */
npu_status_t npu_pv_set_inproc_callback(npu_hal_ctx_t *ctx, void *user_ctx,
                                        npu_pv_inproc_exec_fn fn);

#ifdef __cplusplus
}
#endif

#endif /* NPU_PV_IPC_H */
