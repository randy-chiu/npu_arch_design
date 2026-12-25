/* WP-15b Live Cross-Stack C/C++ Runtime Integration Harness
 *
 * Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
 * Sections: §1.4, §2.1, §3.2, §3.4, §6.2, §6.3, §6.4
 * Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py
 *
 * Links REAL sw/runtime (npu_runtime.c + csu_mmio_helper.c + pv_backend.c + sim_backend.cpp)
 * against:
 *   1) REAL verif/pv_model/pv_worker.py (live subprocess + POSIX mmap IPC)
 *   2) REAL Verilator Vnpu_top via verif/ut/common/npu_sim_bridge.cpp (PHYS_K0=8 or PHYS_K0=2)
 *
 * Usage:
 *   test_runtime_hal_e2e <model.npub> <input.bin> <expected_out.bin> <pv_worker.py> <phys_k0> [dump_sim_out.bin] [dump_pv_out.bin]
 */
#include "npu_hal.h"
#include "npu_hal_internal.h"
#include "npu_sim_bridge.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<uint8_t> read_file_bytes(const char *path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.good()) {
        std::fprintf(stderr, "ERROR: cannot open file: %s\n", path);
        std::exit(2);
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(ifs)),
                                std::istreambuf_iterator<char>());
}

static bool write_file_bytes(const char *path, const std::vector<uint8_t> &bytes) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.good()) {
        std::fprintf(stderr, "ERROR: cannot write file: %s\n", path);
        return false;
    }
    if (!bytes.empty()) {
        ofs.write(reinterpret_cast<const char *>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    return ofs.good();
}

static bool run_once(const char *tag,
                     const npu_hal_ops_t *ops,
                     npu_runtime_ctx_t *rctx,
                     npu_model_t *model,
                     const std::vector<uint8_t> &in_bytes,
                     size_t out_len,
                     std::vector<uint8_t> &out_vec,
                     npu_job_result_t &res) {
    npu_hal_ctx_t *hctx = npu_runtime_get_hal_ctx(rctx);
    if (!hctx) {
        std::fprintf(stderr, "FAIL [%s]: null hal ctx\n", tag);
        return false;
    }

    const size_t in_alloc = in_bytes.empty() ? 64u : in_bytes.size();
    const size_t out_alloc = out_len + 64u;
    npu_dma_buf_t in_buf{}, out_buf{};

    if (ops->alloc_dma(hctx, in_alloc, 64u, &in_buf) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s]: alloc_dma(in) failed\n", tag);
        return false;
    }
    if (ops->alloc_dma(hctx, out_alloc, 64u, &out_buf) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s]: alloc_dma(out) failed\n", tag);
        ops->free_dma(hctx, &in_buf);
        return false;
    }

    if (!in_bytes.empty()) {
        std::memcpy(in_buf.cpu_vaddr, in_bytes.data(), in_bytes.size());
    }
    std::memset(out_buf.cpu_vaddr, 0xDE, out_alloc);
    /* Push our 0xDE guard pattern to device-visible memory (leaving in_buf uncleaned so
     * strict_cache=1 verifies npu_session_run performs H2D CLEAN on in_buf itself!). */
    if (ops->sync_cache(hctx, &out_buf, NPU_CACHE_CLEAN) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s]: sync_cache(CLEAN) on out_buf guard failed\n", tag);
        ops->free_dma(hctx, &out_buf);
        ops->free_dma(hctx, &in_buf);
        return false;
    }

    /* Poisoned strict_cache=1 test: npu_session_run MUST perform H2D/D2H sync_cache! */
    npu_status_t st = npu_session_run(model, &in_buf, &out_buf, 0u, &res);
    if (st != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s]: npu_session_run returned %d (irq=0x%x comp=0x%x pc=0x%x)\n",
                     tag, static_cast<int>(st), res.irq_status, res.comp_code, res.fault_pc);
        ops->free_dma(hctx, &out_buf);
        ops->free_dma(hctx, &in_buf);
        return false;
    }

    const auto *out_ptr = static_cast<const uint8_t *>(out_buf.cpu_vaddr);
    out_vec.assign(out_ptr, out_ptr + out_len);

    bool guard_ok = true;
    for (size_t i = 0; i < 64u; ++i) {
        if (out_ptr[out_len + i] != 0xDEu) {
            std::fprintf(stderr, "FAIL [%s]: output guard tail overwritten at +%zu (got 0x%02x)\n",
                         tag, i, out_ptr[out_len + i]);
            guard_ok = false;
            break;
        }
    }

    ops->free_dma(hctx, &out_buf);
    ops->free_dma(hctx, &in_buf);
    return guard_ok;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        std::fprintf(stderr,
                     "Usage: %s <model.npub> <input.bin> <expected_out.bin> <pv_worker.py> <phys_k0>\n",
                     argv[0]);
        return 2;
    }
    const std::vector<uint8_t> npub = read_file_bytes(argv[1]);
    const std::vector<uint8_t> in_bytes = read_file_bytes(argv[2]);
    const std::vector<uint8_t> exp_out = read_file_bytes(argv[3]);
    const std::string worker_path(argv[4]);
    const int phys_k0 = std::atoi(argv[5]);

    const char *stall_env = std::getenv("NPU_E2E_MAX_STALL");
    const unsigned max_stall = stall_env ? static_cast<unsigned>(std::strtoul(stall_env, nullptr, 10)) : 4u;
    const std::string pv_cfg = "worker=" + worker_path + ",shm_mb=16";
    const std::string sim_cfg =
        "phys_k0=" + std::to_string(phys_k0) + ",strict_cache=1,seed=17,max_stall=" +
        std::to_string(max_stall) + ",axi_check=1";

    npu_runtime_ctx_t *pv_ctx = nullptr;
    npu_runtime_ctx_t *sim_ctx = nullptr;
    if (npu_ctx_create(&npu_hal_pv_ops, pv_cfg.c_str(), &pv_ctx) != NPU_OK) {
        std::fprintf(stderr, "FAIL: npu_ctx_create(PVBackend) failed\n");
        return 1;
    }
    if (npu_ctx_create(&npu_hal_sim_ops, sim_cfg.c_str(), &sim_ctx) != NPU_OK) {
        std::fprintf(stderr, "FAIL: npu_ctx_create(SimBackend K0=%d) failed\n", phys_k0);
        npu_ctx_destroy(pv_ctx);
        return 1;
    }

    /* 1. Verify Hardware Capability Parity (PVBackend == SimBackend) */
    npu_hw_caps_t pv_caps{}, sim_caps{};
    if (npu_hal_pv_ops.query_caps(npu_runtime_get_hal_ctx(pv_ctx), &pv_caps) != NPU_OK ||
        npu_hal_sim_ops.query_caps(npu_runtime_get_hal_ctx(sim_ctx), &sim_caps) != NPU_OK) {
        std::fprintf(stderr, "FAIL: query_caps failed\n");
        return 1;
    }
    if (pv_caps.isa_ver != sim_caps.isa_ver ||
        pv_caps.cap_mask != sim_caps.cap_mask ||
        pv_caps.sku_geom != sim_caps.sku_geom) {
        std::fprintf(stderr, "FAIL: caps mismatch PV(0x%x,0x%llx,0x%x) vs Sim(0x%x,0x%llx,0x%x)\n",
                     pv_caps.isa_ver, (unsigned long long)pv_caps.cap_mask, pv_caps.sku_geom,
                     sim_caps.isa_ver, (unsigned long long)sim_caps.cap_mask, sim_caps.sku_geom);
        return 1;
    }

    /* 2. Load REAL compiled .npub via frozen Runtime Loader */
    npu_model_t *pv_m = nullptr;
    npu_model_t *sim_m = nullptr;
    if (npu_model_load(pv_ctx, npub.data(), npub.size(), &pv_m) != NPU_OK ||
        npu_model_load(sim_ctx, npub.data(), npub.size(), &sim_m) != NPU_OK) {
        std::fprintf(stderr, "FAIL: npu_model_load failed\n");
        return 1;
    }

    /* 3. Execute Run #1: PVBackend (live pv_worker.py) == SimBackend (live Verilator RTL) == Golden */
    std::vector<uint8_t> out_pv, out_sim;
    npu_job_result_t r_pv{}, r_sim{};
    if (!run_once("PVBackend#1", &npu_hal_pv_ops, pv_ctx, pv_m, in_bytes, exp_out.size(), out_pv, r_pv) ||
        !run_once("SimBackend#1", &npu_hal_sim_ops, sim_ctx, sim_m, in_bytes, exp_out.size(), out_sim, r_sim)) {
        return 1;
    }
    if (out_pv != exp_out) {
        std::fprintf(stderr, "FAIL: PVBackend#1 != expected_out\n");
        return 1;
    }
    if (out_sim != out_pv) {
        std::fprintf(stderr, "FAIL: SimBackend(K0=%d)#1 != PVBackend#1\n", phys_k0);
        return 1;
    }

    /* 4. Global Soft Reset + Back-to-Back Run #2 Recovery Parity */
    if (npu_hal_pv_ops.soft_reset(npu_runtime_get_hal_ctx(pv_ctx), CSU_SOFT_RESET_GLOBAL) != NPU_OK ||
        npu_hal_sim_ops.soft_reset(npu_runtime_get_hal_ctx(sim_ctx), CSU_SOFT_RESET_GLOBAL) != NPU_OK) {
        std::fprintf(stderr, "FAIL: soft_reset(GLOBAL) failed\n");
        return 1;
    }

    std::vector<uint8_t> out_pv2, out_sim2;
    npu_job_result_t r_pv2{}, r_sim2{};
    if (!run_once("PVBackend#2", &npu_hal_pv_ops, pv_ctx, pv_m, in_bytes, exp_out.size(), out_pv2, r_pv2) ||
        !run_once("SimBackend#2", &npu_hal_sim_ops, sim_ctx, sim_m, in_bytes, exp_out.size(), out_sim2, r_sim2)) {
        return 1;
    }
    if (out_pv2 != exp_out || out_sim2 != out_pv2) {
        std::fprintf(stderr, "FAIL: post-reset Run #2 mismatch\n");
        return 1;
    }

    uint32_t axi_viol = npu_sim_backend_get_axi_violations(npu_runtime_get_hal_ctx(sim_ctx));
    if (axi_viol != 0u) {
        std::fprintf(stderr, "FAIL: SimBackend(K0=%d) axi_violations=%u\n", phys_k0, axi_viol);
        return 1;
    }

    if (argc >= 7 && argv[6][0] != '\0') {
        if (!write_file_bytes(argv[6], out_sim)) {
            return 1;
        }
    }
    if (argc >= 8 && argv[7][0] != '\0') {
        if (!write_file_bytes(argv[7], out_pv)) {
            return 1;
        }
    }

    npu_model_unload(sim_m);
    npu_model_unload(pv_m);
    npu_ctx_destroy(sim_ctx);
    npu_ctx_destroy(pv_ctx);

    std::printf("[PASS] WP-15b Live C/C++ Runtime Integration (K0=%d, strict_cache=1, max_stall=%u): "
                "PVBackend == SimBackend == Golden (%zu bytes, 2 runs + soft_reset, sim_cycles=%llu, axi_violations=%u)\n",
                phys_k0, max_stall, exp_out.size(), (unsigned long long)r_sim.total_cycles, axi_viol);
    return 0;
}
