/* 4.4 Sys & E2E QA: Live C/C++ Runtime & SimBackend Robustness Harness
 *
 * Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
 * Sections: §2.1, §5.3, §5.4, §6.3
 * Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py
 *
 * Links REAL sw/runtime (libnpu_runtime_mac.a: npu_runtime.c + csu_mmio_helper.c + pv_backend.c + sim_backend.cpp)
 * against REAL verif/pv_model/pv_worker.py and REAL Verilator Vnpu_top (PHYS_K0=8 or PHYS_K0=2).
 *
 * Subcommands:
 *   1) fault-recover <model.npub> <in.bin> <exp.bin> <fault_cmd.bin> <expected_irq_bit> <pv_worker.py> <phys_k0> <fault_name>
 *   2) axi-fault-recover <model.npub> <in.bin> <exp.bin> <phys_k0>
 *   3) multi-model <pv_worker.py> <phys_k0> <m0.npub> <in0.bin> <exp0.bin> <m1.npub> <in1.bin> <exp1.bin> <m2.npub> <in2.bin> <exp2.bin>
 *   4) strict-cache-neg <model.npub> <in.bin> <exp.bin> <cmd.bin> <wgt.bin> <arena_size> <const.bin_or_dash> <phys_k0>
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

static bool run_model_once(const char *tag,
                           const npu_hal_ops_t *ops,
                           npu_runtime_ctx_t *rctx,
                           npu_model_t *model,
                           const std::vector<uint8_t> &in_bytes,
                           const std::vector<uint8_t> &exp_out,
                           npu_job_result_t &res) {
    npu_hal_ctx_t *hctx = npu_runtime_get_hal_ctx(rctx);
    if (!hctx) {
        std::fprintf(stderr, "FAIL [%s]: null hal ctx\n", tag);
        return false;
    }
    const size_t in_alloc = in_bytes.empty() ? 64u : in_bytes.size();
    const size_t out_alloc = exp_out.size() + 64u;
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
    if (ops->sync_cache(hctx, &out_buf, NPU_CACHE_CLEAN) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s]: sync_cache(out CLEAN) failed\n", tag);
        ops->free_dma(hctx, &out_buf);
        ops->free_dma(hctx, &in_buf);
        return false;
    }

    npu_status_t st = npu_session_run(model, &in_buf, &out_buf, 0u, &res);
    if (st != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s]: npu_session_run returned %d (irq=0x%x comp=0x%x pc=0x%x)\n",
                     tag, static_cast<int>(st), res.irq_status, res.comp_code, res.fault_pc);
        ops->free_dma(hctx, &out_buf);
        ops->free_dma(hctx, &in_buf);
        return false;
    }

    const auto *out_ptr = static_cast<const uint8_t *>(out_buf.cpu_vaddr);
    bool ok = true;
    if (std::memcmp(out_ptr, exp_out.data(), exp_out.size()) != 0) {
        std::fprintf(stderr, "FAIL [%s]: output mismatch vs golden (%zu bytes)\n", tag, exp_out.size());
        ok = false;
    }
    for (size_t i = 0; i < 64u && ok; ++i) {
        if (out_ptr[exp_out.size() + i] != 0xDEu) {
            std::fprintf(stderr, "FAIL [%s]: guard tail overwritten at +%zu (0x%02x)\n",
                         tag, i, out_ptr[exp_out.size() + i]);
            ok = false;
        }
    }
    ops->free_dma(hctx, &out_buf);
    ops->free_dma(hctx, &in_buf);
    return ok;
}

static bool test_fault_and_recover_backend(const char *backend_name,
                                           const npu_hal_ops_t *ops,
                                           npu_runtime_ctx_t *rctx,
                                           npu_model_t *model,
                                           const std::vector<uint8_t> &in_bytes,
                                           const std::vector<uint8_t> &exp_out,
                                           const std::vector<uint8_t> &fault_cmd,
                                           uint32_t expected_irq_bit,
                                           const char *fault_name) {
    npu_hal_ctx_t *hctx = npu_runtime_get_hal_ctx(rctx);
    npu_dma_buf_t cmd_buf{};
    if (ops->alloc_dma(hctx, fault_cmd.size(), 64u, &cmd_buf) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s/%s]: alloc_dma(fault_cmd) failed\n", backend_name, fault_name);
        return false;
    }
    std::memcpy(cmd_buf.cpu_vaddr, fault_cmd.data(), fault_cmd.size());
    if (ops->sync_cache(hctx, &cmd_buf, NPU_CACHE_CLEAN) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s/%s]: sync_cache(fault_cmd) failed\n", backend_name, fault_name);
        ops->free_dma(hctx, &cmd_buf);
        return false;
    }

    npu_job_desc_t fjob{};
    fjob.core_mask = 0x1u;
    fjob.cmd_paddr = cmd_buf.dma_paddr;
    fjob.cmd_len_bytes = static_cast<uint32_t>(fault_cmd.size());
    fjob.timeout_ms = 200u;

    npu_job_result_t fres{};
    npu_status_t fst = ops->submit_and_wait(hctx, &fjob, &fres);
    ops->free_dma(hctx, &cmd_buf);

    const uint32_t exp_mask = 1u << expected_irq_bit;
    if (fst != NPU_ERR_HW_FAULT || (fres.irq_status & exp_mask) == 0u) {
        std::fprintf(stderr,
                     "FAIL [%s/%s]: expected HW_FAULT(-4) + irq_bit=%u(mask=0x%x), got rc=%d irq=0x%x comp=0x%x pc=0x%x\n",
                     backend_name, fault_name, expected_irq_bit, exp_mask,
                     static_cast<int>(fst), fres.irq_status, fres.comp_code, fres.fault_pc);
        return false;
    }

    /* Immediately perform Global Soft-Reset and verify recovery with a valid compiled .npub */
    npu_status_t rst = ops->soft_reset(hctx, CSU_SOFT_RESET_GLOBAL);
    if (rst != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s/%s]: soft_reset(GLOBAL) returned %d\n",
                     backend_name, fault_name, static_cast<int>(rst));
        return false;
    }

    npu_job_result_t rec_res{};
    std::string tag = std::string(backend_name) + "/recover_after_" + fault_name;
    if (!run_model_once(tag.c_str(), ops, rctx, model, in_bytes, exp_out, rec_res)) {
        return false;
    }
    if (rec_res.irq_status != NPU_IRQ_BIT_ALL_DONE) {
        std::fprintf(stderr, "FAIL [%s]: recovery irq=0x%x != ALL_DONE(0x1)\n",
                     tag.c_str(), rec_res.irq_status);
        return false;
    }
    return true;
}

static int cmd_fault_recover(int argc, char **argv) {
    if (argc < 10) {
        std::fprintf(stderr,
                     "Usage: %s fault-recover <model.npub> <in.bin> <exp.bin> <fault_cmd.bin> <irq_bit> <pv_worker.py> <phys_k0> <fault_name>\n",
                     argv[0]);
        return 2;
    }
    const auto npub = read_file_bytes(argv[2]);
    const auto in_b = read_file_bytes(argv[3]);
    const auto exp_b = read_file_bytes(argv[4]);
    const auto fcmd = read_file_bytes(argv[5]);
    const uint32_t exp_irq_bit = static_cast<uint32_t>(std::strtoul(argv[6], nullptr, 10));
    const std::string worker_path(argv[7]);
    const int phys_k0 = std::atoi(argv[8]);
    const char *fault_name = argv[9];

    const std::string pv_cfg = "worker=" + worker_path + ",shm_mb=16";
    const std::string sim_cfg =
        "phys_k0=" + std::to_string(phys_k0) + ",strict_cache=1,seed=17,max_stall=4,axi_check=1";

    npu_runtime_ctx_t *pv_ctx = nullptr;
    npu_runtime_ctx_t *sim_ctx = nullptr;
    if (npu_ctx_create(&npu_hal_pv_ops, pv_cfg.c_str(), &pv_ctx) != NPU_OK ||
        npu_ctx_create(&npu_hal_sim_ops, sim_cfg.c_str(), &sim_ctx) != NPU_OK) {
        std::fprintf(stderr, "FAIL: npu_ctx_create failed\n");
        return 1;
    }

    npu_model_t *pv_m = nullptr;
    npu_model_t *sim_m = nullptr;
    if (npu_model_load(pv_ctx, npub.data(), npub.size(), &pv_m) != NPU_OK ||
        npu_model_load(sim_ctx, npub.data(), npub.size(), &sim_m) != NPU_OK) {
        std::fprintf(stderr, "FAIL: npu_model_load failed\n");
        return 1;
    }

    bool ok_pv = test_fault_and_recover_backend(
        "PVBackend", &npu_hal_pv_ops, pv_ctx, pv_m, in_b, exp_b, fcmd, exp_irq_bit, fault_name);
    bool ok_sim = test_fault_and_recover_backend(
        "SimBackend", &npu_hal_sim_ops, sim_ctx, sim_m, in_b, exp_b, fcmd, exp_irq_bit, fault_name);

    uint32_t axi_viol = npu_sim_backend_get_axi_violations(npu_runtime_get_hal_ctx(sim_ctx));
    if (axi_viol != 0u) {
        std::fprintf(stderr, "FAIL [SimBackend/%s]: axi_violations=%u\n", fault_name, axi_viol);
        ok_sim = false;
    }

    npu_model_unload(sim_m);
    npu_model_unload(pv_m);
    npu_ctx_destroy(sim_ctx);
    npu_ctx_destroy(pv_ctx);

    if (!ok_pv || !ok_sim) {
        return 1;
    }
    std::printf("[PASS] fault-recover (%s, K0=%d): PVBackend & SimBackend trapped irq_bit=%u -> soft_reset -> 0-ULP .npub recovery\n",
                fault_name, phys_k0, exp_irq_bit);
    return 0;
}

static int cmd_multi_model(int argc, char **argv) {
    if (argc < 13) {
        std::fprintf(stderr,
                     "Usage: %s multi-model <pv_worker.py> <phys_k0> <m0.npub> <in0> <exp0> <m1.npub> <in1> <exp1> <m2.npub> <in2> <exp2>\n",
                     argv[0]);
        return 2;
    }
    const std::string worker_path(argv[2]);
    const int phys_k0 = std::atoi(argv[3]);

    struct ModelSpec {
        std::vector<uint8_t> npub;
        std::vector<uint8_t> inp;
        std::vector<uint8_t> exp;
    };
    ModelSpec specs[3];
    for (int i = 0; i < 3; ++i) {
        specs[i].npub = read_file_bytes(argv[4 + i * 3 + 0]);
        specs[i].inp = read_file_bytes(argv[4 + i * 3 + 1]);
        specs[i].exp = read_file_bytes(argv[4 + i * 3 + 2]);
    }

    const std::string pv_cfg = "worker=" + worker_path + ",shm_mb=16";
    const std::string sim_cfg =
        "phys_k0=" + std::to_string(phys_k0) + ",strict_cache=1,seed=19,max_stall=4,axi_check=1";

    npu_runtime_ctx_t *pv_ctx = nullptr;
    npu_runtime_ctx_t *sim_ctx = nullptr;
    if (npu_ctx_create(&npu_hal_pv_ops, pv_cfg.c_str(), &pv_ctx) != NPU_OK ||
        npu_ctx_create(&npu_hal_sim_ops, sim_cfg.c_str(), &sim_ctx) != NPU_OK) {
        std::fprintf(stderr, "FAIL: npu_ctx_create failed\n");
        return 1;
    }

    npu_model_t *pv_m[3] = {};
    npu_model_t *sim_m[3] = {};
    for (int i = 0; i < 3; ++i) {
        if (npu_model_load(pv_ctx, specs[i].npub.data(), specs[i].npub.size(), &pv_m[i]) != NPU_OK ||
            npu_model_load(sim_ctx, specs[i].npub.data(), specs[i].npub.size(), &sim_m[i]) != NPU_OK) {
            std::fprintf(stderr, "FAIL: npu_model_load[%d] failed\n", i);
            return 1;
        }
    }

    /* Alternating large / tiny-tail / multi-tile-arena sequence with ZERO soft_reset between runs */
    const int seq[] = {0, 1, 2, 1, 0, 2};
    bool ok = true;
    for (size_t step = 0; step < sizeof(seq) / sizeof(seq[0]); ++step) {
        int id = seq[step];
        npu_job_result_t r_pv{}, r_sim{};
        std::string t_pv = "PV_step" + std::to_string(step) + "_M" + std::to_string(id);
        std::string t_sim = "Sim_step" + std::to_string(step) + "_M" + std::to_string(id);
        if (!run_model_once(t_pv.c_str(), &npu_hal_pv_ops, pv_ctx, pv_m[id], specs[id].inp, specs[id].exp, r_pv) ||
            !run_model_once(t_sim.c_str(), &npu_hal_sim_ops, sim_ctx, sim_m[id], specs[id].inp, specs[id].exp, r_sim)) {
            ok = false;
            break;
        }
    }

    uint32_t axi_viol = npu_sim_backend_get_axi_violations(npu_runtime_get_hal_ctx(sim_ctx));
    if (axi_viol != 0u) {
        std::fprintf(stderr, "FAIL [multi-model]: axi_violations=%u\n", axi_viol);
        ok = false;
    }

    for (int i = 0; i < 3; ++i) {
        npu_model_unload(sim_m[i]);
        npu_model_unload(pv_m[i]);
    }
    npu_ctx_destroy(sim_ctx);
    npu_ctx_destroy(pv_ctx);

    if (!ok) {
        return 1;
    }
    std::printf("[PASS] multi-model alternating (K0=%d): 6 runs (M0->M1->M2->M1->M0->M2) zero L1/ACC/CSR crosstalk on PV & SimBackend\n",
                phys_k0);
    return 0;
}

static int cmd_strict_cache_neg(int argc, char **argv) {
    if (argc < 10) {
        std::fprintf(stderr,
                     "Usage: %s strict-cache-neg <model.npub> <in.bin> <exp.bin> <cmd.bin> <wgt.bin> <arena_size> <const_or_dash> <phys_k0>\n",
                     argv[0]);
        return 2;
    }
    const auto npub = read_file_bytes(argv[2]);
    const auto in_b = read_file_bytes(argv[3]);
    const auto exp_b = read_file_bytes(argv[4]);
    const auto cmd_b = read_file_bytes(argv[5]);
    const auto wgt_b = read_file_bytes(argv[6]);
    const size_t arena_sz = static_cast<size_t>(std::strtoull(argv[7], nullptr, 10));
    const std::string const_arg(argv[8]);
    const std::vector<uint8_t> const_b = (const_arg == "-") ? std::vector<uint8_t>{} : read_file_bytes(const_arg.c_str());
    const int phys_k0 = std::atoi(argv[9]);

    const std::string sim_cfg =
        "phys_k0=" + std::to_string(phys_k0) + ",strict_cache=1,seed=23,max_stall=4,axi_check=1";

    npu_runtime_ctx_t *sim_ctx = nullptr;
    if (npu_ctx_create(&npu_hal_sim_ops, sim_cfg.c_str(), &sim_ctx) != NPU_OK) {
        std::fprintf(stderr, "FAIL: npu_ctx_create(SimBackend strict_cache=1) failed\n");
        return 1;
    }
    const npu_hal_ops_t *ops = &npu_hal_sim_ops;
    npu_hal_ctx_t *hctx = npu_runtime_get_hal_ctx(sim_ctx);

    npu_dma_buf_t b_cmd{}, b_wgt{}, b_arena{}, b_const{}, b_in{}, b_out{};
    if (ops->alloc_dma(hctx, cmd_b.size(), 64u, &b_cmd) != NPU_OK ||
        ops->alloc_dma(hctx, wgt_b.size(), 64u, &b_wgt) != NPU_OK ||
        ops->alloc_dma(hctx, arena_sz > 0u ? arena_sz : 64u, 64u, &b_arena) != NPU_OK ||
        ops->alloc_dma(hctx, in_b.size(), 64u, &b_in) != NPU_OK ||
        ops->alloc_dma(hctx, exp_b.size() + 64u, 64u, &b_out) != NPU_OK) {
        std::fprintf(stderr, "FAIL [strict-cache-neg]: alloc_dma failed\n");
        return 1;
    }
    /* Verify SimBackend allocates above 4 GiB (48-bit addressing active) */
    if (b_cmd.dma_paddr < 0x000100000000ULL || b_in.dma_paddr < 0x000100000000ULL ||
        b_out.dma_paddr < 0x000100000000ULL) {
        std::fprintf(stderr, "FAIL [strict-cache-neg]: expected >4GB 48-bit DMA paddr\n");
        return 1;
    }
    std::memcpy(b_cmd.cpu_vaddr, cmd_b.data(), cmd_b.size());
    std::memcpy(b_wgt.cpu_vaddr, wgt_b.data(), wgt_b.size());
    ops->sync_cache(hctx, &b_cmd, NPU_CACHE_CLEAN);
    ops->sync_cache(hctx, &b_wgt, NPU_CACHE_CLEAN);
    ops->sync_cache(hctx, &b_arena, NPU_CACHE_CLEAN);

    if (!const_b.empty()) {
        if (ops->alloc_dma(hctx, const_b.size(), 64u, &b_const) != NPU_OK) {
            return 1;
        }
        std::memcpy(b_const.cpu_vaddr, const_b.data(), const_b.size());
        ops->sync_cache(hctx, &b_const, NPU_CACHE_CLEAN);
    }

    npu_job_desc_t job{};
    job.core_mask = 0x1u;
    job.cmd_paddr = b_cmd.dma_paddr;
    job.cmd_len_bytes = static_cast<uint32_t>(cmd_b.size());
    job.ext_base[0] = b_wgt.dma_paddr;
    job.ext_base[1] = b_arena.dma_paddr;
    job.ext_base[4] = b_in.dma_paddr;
    job.ext_base[5] = b_out.dma_paddr;
    job.ext_base[6] = const_b.empty() ? 0ULL : b_const.dma_paddr;
    job.timeout_ms = 2000u;

    /* 1) NEGATIVE CHECK A: Deliberately omit H2D NPU_CACHE_CLEAN on b_in!
     *    Device reads 0xA5-poisoned dev_shadow instead of cpu_vaddr -> MUST mismatch golden! */
    std::memcpy(b_in.cpu_vaddr, in_b.data(), in_b.size());
    std::memset(b_out.cpu_vaddr, 0xDE, exp_b.size() + 64u);
    ops->sync_cache(hctx, &b_out, NPU_CACHE_CLEAN);

    npu_job_result_t r1{};
    if (ops->submit_and_wait(hctx, &job, &r1) != NPU_OK) {
        std::fprintf(stderr, "FAIL [strict-cache-neg/A]: submit_and_wait failed\n");
        return 1;
    }
    ops->sync_cache(hctx, &b_out, NPU_CACHE_INVALIDATE);
    if (std::memcmp(b_out.cpu_vaddr, exp_b.data(), exp_b.size()) == 0) {
        std::fprintf(stderr, "FAIL [strict-cache-neg/A]: omitted H2D CLEAN unexpectedly matched golden!\n");
        return 1;
    }

    /* Now properly CLEAN b_in -> MUST produce 0-ULP Bit-Exact golden */
    ops->sync_cache(hctx, &b_in, NPU_CACHE_CLEAN);
    std::memset(b_out.cpu_vaddr, 0xCE, exp_b.size() + 64u);
    ops->sync_cache(hctx, &b_out, NPU_CACHE_CLEAN);

    npu_job_result_t r2{};
    if (ops->submit_and_wait(hctx, &job, &r2) != NPU_OK) {
        std::fprintf(stderr, "FAIL [strict-cache-neg/B]: submit_and_wait failed\n");
        return 1;
    }

    /* 2) NEGATIVE CHECK B: Deliberately omit D2H NPU_CACHE_INVALIDATE on b_out!
     *    CPU view MUST still hold stale 0xCE sentinel (mismatching golden)! */
    const auto *out_p = static_cast<const uint8_t *>(b_out.cpu_vaddr);
    bool all_stale_ce = true;
    for (size_t i = 0; i < exp_b.size(); ++i) {
        if (out_p[i] != 0xCEu) {
            all_stale_ce = false;
            break;
        }
    }
    if (!all_stale_ce || std::memcmp(out_p, exp_b.data(), exp_b.size()) == 0) {
        std::fprintf(stderr, "FAIL [strict-cache-neg/B]: omitted D2H INVALIDATE did not retain stale CPU cache!\n");
        return 1;
    }

    /* Now properly INVALIDATE b_out -> CPU immediately observes 0-ULP Bit-Exact golden! */
    ops->sync_cache(hctx, &b_out, NPU_CACHE_INVALIDATE);
    if (std::memcmp(b_out.cpu_vaddr, exp_b.data(), exp_b.size()) != 0) {
        std::fprintf(stderr, "FAIL [strict-cache-neg/B]: post-INVALIDATE output != golden!\n");
        return 1;
    }

    /* 3) POSITIVE PROOF C: npu_session_run automatically performs both H2D CLEAN and D2H INVALIDATE */
    npu_model_t *m = nullptr;
    if (npu_model_load(sim_ctx, npub.data(), npub.size(), &m) != NPU_OK) {
        std::fprintf(stderr, "FAIL [strict-cache-neg/C]: npu_model_load failed\n");
        return 1;
    }
    npu_job_result_t r3{};
    if (!run_model_once("strict_cache_autosync", ops, sim_ctx, m, in_b, exp_b, r3)) {
        return 1;
    }
    npu_model_unload(m);

    uint32_t axi_viol = npu_sim_backend_get_axi_violations(hctx);
    if (!const_b.empty()) ops->free_dma(hctx, &b_const);
    ops->free_dma(hctx, &b_out);
    ops->free_dma(hctx, &b_in);
    ops->free_dma(hctx, &b_arena);
    ops->free_dma(hctx, &b_wgt);
    ops->free_dma(hctx, &b_cmd);
    npu_ctx_destroy(sim_ctx);

    if (axi_viol != 0u) {
        std::fprintf(stderr, "FAIL [strict-cache-neg]: axi_violations=%u\n", axi_viol);
        return 1;
    }
    std::printf("[PASS] strict-cache-neg (K0=%d, strict_cache=1): omitted H2D CLEAN caught, omitted D2H INVAL caught, proper sync & npu_session_run 0-ULP PASS\n",
                phys_k0);
    return 0;
}

static int cmd_axi_fault_recover(int argc, char **argv) {
    if (argc < 6) {
        std::fprintf(stderr,
                     "Usage: %s axi-fault-recover <model.npub> <in.bin> <exp.bin> <phys_k0>\n",
                     argv[0]);
        return 2;
    }
    const auto npub = read_file_bytes(argv[2]);
    const auto in_b = read_file_bytes(argv[3]);
    const auto exp_b = read_file_bytes(argv[4]);
    const int phys_k0 = std::atoi(argv[5]);

    const std::string sim_cfg =
        "phys_k0=" + std::to_string(phys_k0) + ",strict_cache=1,seed=29,max_stall=4,axi_check=1";

    npu_runtime_ctx_t *sim_ctx = nullptr;
    if (npu_ctx_create(&npu_hal_sim_ops, sim_cfg.c_str(), &sim_ctx) != NPU_OK) {
        std::fprintf(stderr, "FAIL: npu_ctx_create failed\n");
        return 1;
    }
    const npu_hal_ops_t *ops = &npu_hal_sim_ops;
    npu_hal_ctx_t *hctx = npu_runtime_get_hal_ctx(sim_ctx);

    npu_model_t *m = nullptr;
    if (npu_model_load(sim_ctx, npub.data(), npub.size(), &m) != NPU_OK) {
        std::fprintf(stderr, "FAIL: npu_model_load failed\n");
        return 1;
    }

    npu_dma_buf_t in_buf{}, out_buf{};
    if (ops->alloc_dma(hctx, in_b.size(), 64u, &in_buf) != NPU_OK ||
        ops->alloc_dma(hctx, exp_b.size() + 64u, 64u, &out_buf) != NPU_OK) {
        return 1;
    }
    std::memcpy(in_buf.cpu_vaddr, in_b.data(), in_b.size());
    std::memset(out_buf.cpu_vaddr, 0xDE, exp_b.size() + 64u);
    ops->sync_cache(hctx, &out_buf, NPU_CACHE_CLEAN);

    /* Inject AXI_SLVERR on input tensor DMA read address */
    npu_sim_backend_set_axi_profile(hctx, 29u, 4u, in_buf.dma_paddr);
    npu_job_result_t fres{};
    npu_status_t fst = npu_session_run(m, &in_buf, &out_buf, 0u, &fres);
    npu_sim_backend_set_axi_profile(hctx, 29u, 4u, 0ULL);

    if (fst != NPU_ERR_HW_FAULT || (fres.irq_status & NPU_IRQ_BIT_AXI_BUS_ERR) == 0u) {
        std::fprintf(stderr,
                     "FAIL [SimBackend/AXI_BUS_ERR K0=%d]: expected HW_FAULT(-4) + AXI_BUS_ERR(0x%x), got rc=%d irq=0x%x\n",
                     phys_k0, NPU_IRQ_BIT_AXI_BUS_ERR, static_cast<int>(fst), fres.irq_status);
        ops->free_dma(hctx, &out_buf);
        ops->free_dma(hctx, &in_buf);
        npu_model_unload(m);
        npu_ctx_destroy(sim_ctx);
        return 1;
    }

    /* Soft-Reset and immediately recover with the SAME model & clean DMA */
    if (ops->soft_reset(hctx, CSU_SOFT_RESET_GLOBAL) != NPU_OK) {
        std::fprintf(stderr, "FAIL [SimBackend/AXI_BUS_ERR K0=%d]: soft_reset failed\n", phys_k0);
        return 1;
    }
    npu_job_result_t rec{};
    bool ok = run_model_once("SimBackend/recover_after_AXI_BUS_ERR", ops, sim_ctx, m, in_b, exp_b, rec);
    uint32_t axi_viol = npu_sim_backend_get_axi_violations(hctx);

    ops->free_dma(hctx, &out_buf);
    ops->free_dma(hctx, &in_buf);
    npu_model_unload(m);
    npu_ctx_destroy(sim_ctx);

    if (!ok || axi_viol != 0u) {
        std::fprintf(stderr, "FAIL [SimBackend/AXI_BUS_ERR K0=%d]: ok=%d axi_viol=%u\n", phys_k0, ok ? 1 : 0, axi_viol);
        return 1;
    }
    std::printf("[PASS] axi-fault-recover (K0=%d): AXI_BUS_ERR trapped -> soft_reset -> 0-ULP .npub recovery\n", phys_k0);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <fault-recover|axi-fault-recover|multi-model|strict-cache-neg> ...\n", argv[0]);
        return 2;
    }
    const std::string mode(argv[1]);
    if (mode == "fault-recover") return cmd_fault_recover(argc, argv);
    if (mode == "axi-fault-recover") return cmd_axi_fault_recover(argc, argv);
    if (mode == "multi-model") return cmd_multi_model(argc, argv);
    if (mode == "strict-cache-neg") return cmd_strict_cache_neg(argc, argv);
    std::fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    return 2;
}
