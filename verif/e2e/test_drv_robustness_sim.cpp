/* 4.4 Sys & E2E QA: Live C/C++ Runtime & SimBackend Robustness Harness
 *
 * Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
 * Sections: §2.1, §4.2, §4.4, §5.2, §5.3, §5.4, §6.2, §6.4, §8.4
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
 *   5) eco03-fence <valid.npub> <in.bin> <exp.bin> <legacy_zero.npub> <ext7_nonzero.npub> <kv4096.npub> <bad_rsvd_valid_crc.npub> <bad_rsvd_raw.npub> <pv_worker.py> <phys_k0>
 *   6) cap-im2col-gate <vision_0x21.npub> <vis_in.bin> <vis_exp.bin> <mlp_0x01.npub> <mlp_in.bin> <mlp_exp.bin> <pv_worker.py> <phys_k0>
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
    const npu_status_t exp_rc = (expected_irq_bit == 6u) ? NPU_ERR_TIMEOUT : NPU_ERR_HW_FAULT;
    if (fst != exp_rc || (fres.irq_status & exp_mask) == 0u) {
        std::fprintf(stderr,
                     "FAIL [%s/%s]: expected rc=%d + irq_bit=%u(mask=0x%x), got rc=%d irq=0x%x comp=0x%x pc=0x%x\n",
                     backend_name, fault_name, static_cast<int>(exp_rc), expected_irq_bit, exp_mask,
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

static const npu_hal_ops_t *g_spy_real_ops = nullptr;
static uint32_t g_spy_submits = 0u;

static npu_status_t spy_submit_and_wait(npu_hal_ctx_t *ctx,
                                        const npu_job_desc_t *job,
                                        npu_job_result_t *out_res) {
    ++g_spy_submits;
    return g_spy_real_ops->submit_and_wait(ctx, job, out_res);
}

static bool run_eco03_fence_suite_on_backend(const char *backend_name,
                                             const npu_hal_ops_t *real_ops,
                                             const std::string &cfg,
                                             const std::vector<uint8_t> &valid_npub,
                                             const std::vector<uint8_t> &in_b,
                                             const std::vector<uint8_t> &exp_b,
                                             const std::vector<uint8_t> &legacy_npub,
                                             const std::vector<uint8_t> &ext7_npub,
                                             const std::vector<uint8_t> &kv_npub,
                                             const std::vector<uint8_t> &bad_rsvd_valid_crc,
                                             const std::vector<uint8_t> &bad_rsvd_raw,
                                             bool check_axi_zero) {
    g_spy_real_ops = real_ops;
    npu_hal_ops_t spy_ops = *real_ops;
    spy_ops.submit_and_wait = spy_submit_and_wait;

    npu_runtime_ctx_t *rctx = nullptr;
    if (npu_ctx_create(&spy_ops, cfg.c_str(), &rctx) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s/eco03]: npu_ctx_create failed\n", backend_name);
        return false;
    }
    npu_hal_ctx_t *hctx = npu_runtime_get_hal_ctx(rctx);

    /* (A) Corrupted 0x70-0x7F reserved[16] & CRC32 single-bit flips MUST be rejected at npu_model_load */
    {
        npu_model_t *bad_m = nullptr;
        if (npu_model_load(rctx, bad_rsvd_valid_crc.data(), bad_rsvd_valid_crc.size(), &bad_m) != NPU_ERR_INVALID_ARG) {
            std::fprintf(stderr, "FAIL [%s/eco03]: non-zero 0x70-0x7F reserved (with recomputed CRC) was NOT rejected!\n",
                         backend_name);
            if (bad_m) npu_model_unload(bad_m);
            npu_ctx_destroy(rctx);
            return false;
        }
        if (npu_model_load(rctx, bad_rsvd_raw.data(), bad_rsvd_raw.size(), &bad_m) != NPU_ERR_INVALID_ARG) {
            std::fprintf(stderr, "FAIL [%s/eco03]: non-zero 0x70-0x7F reserved (raw corrupt) was NOT rejected!\n",
                         backend_name);
            if (bad_m) npu_model_unload(bad_m);
            npu_ctx_destroy(rctx);
            return false;
        }
        std::vector<uint8_t> bad_hcrc = valid_npub;
        bad_hcrc[0x50] ^= 0x01u;
        if (npu_model_load(rctx, bad_hcrc.data(), bad_hcrc.size(), &bad_m) != NPU_ERR_INVALID_ARG) {
            std::fprintf(stderr, "FAIL [%s/eco03]: flipped header_crc32 was NOT rejected!\n", backend_name);
            if (bad_m) npu_model_unload(bad_m);
            npu_ctx_destroy(rctx);
            return false;
        }
        std::vector<uint8_t> bad_pcrc = valid_npub;
        bad_pcrc[0x54] ^= 0x01u;
        if (npu_model_load(rctx, bad_pcrc.data(), bad_pcrc.size(), &bad_m) != NPU_ERR_INVALID_ARG) {
            std::fprintf(stderr, "FAIL [%s/eco03]: flipped payload_crc32 was NOT rejected!\n", backend_name);
            if (bad_m) npu_model_unload(bad_m);
            npu_ctx_destroy(rctx);
            return false;
        }
    }

    /* Allocate valid & undersized DMA buffers */
    npu_dma_buf_t in_buf{}, out_buf{}, small_in{}, small_out{}, small_kv{}, valid_kv{};
    const size_t small_in_sz = (in_b.size() > 64u) ? 64u : 0u;
    const size_t small_out_sz = (exp_b.size() > 64u) ? 64u : 0u;
    if (small_in_sz == 0u || small_out_sz == 0u ||
        real_ops->alloc_dma(hctx, in_b.size(), 64u, &in_buf) != NPU_OK ||
        real_ops->alloc_dma(hctx, exp_b.size() + 64u, 64u, &out_buf) != NPU_OK ||
        real_ops->alloc_dma(hctx, small_in_sz, 64u, &small_in) != NPU_OK ||
        real_ops->alloc_dma(hctx, small_out_sz, 64u, &small_out) != NPU_OK ||
        real_ops->alloc_dma(hctx, 2048u, 64u, &small_kv) != NPU_OK ||
        real_ops->alloc_dma(hctx, 4096u, 64u, &valid_kv) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s/eco03]: alloc_dma failed\n", backend_name);
        npu_ctx_destroy(rctx);
        return false;
    }
    std::memcpy(in_buf.cpu_vaddr, in_b.data(), in_b.size());
    std::memset(out_buf.cpu_vaddr, 0xDE, exp_b.size() + 64u);
    real_ops->sync_cache(hctx, &out_buf, NPU_CACHE_CLEAN);

    bool ok = true;
    npu_job_result_t res{};

    /* (B) SW-ECO-03 O(1) 8-slot fence negative cases (pre-doorbell interception: g_spy_submits == 0) */
    npu_model_t *m_valid = nullptr;
    if (npu_model_load(rctx, valid_npub.data(), valid_npub.size(), &m_valid) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s/eco03]: npu_model_load(valid) failed\n", backend_name);
        ok = false;
    }
    if (ok) {
        g_spy_submits = 0u;
        if (npu_session_run(m_valid, &small_in, &out_buf, 0u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u) {
            std::fprintf(stderr, "FAIL [%s/eco03/B1]: undersized Slot 4 input not blocked pre-doorbell (submits=%u)\n",
                         backend_name, g_spy_submits);
            ok = false;
        }
        if (ok && (npu_session_run(m_valid, &in_buf, &small_out, 0u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u)) {
            std::fprintf(stderr, "FAIL [%s/eco03/B2]: undersized Slot 5 output not blocked pre-doorbell (submits=%u)\n",
                         backend_name, g_spy_submits);
            ok = false;
        }
        npu_dma_buf_t unaligned_in = in_buf;
        unaligned_in.dma_paddr |= 0x20ULL;
        if (ok && (npu_session_run(m_valid, &unaligned_in, &out_buf, 0u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u)) {
            std::fprintf(stderr, "FAIL [%s/eco03/B3a]: unaligned Slot 4 input not blocked pre-doorbell\n", backend_name);
            ok = false;
        }
        npu_dma_buf_t unaligned_out = out_buf;
        unaligned_out.dma_paddr |= 0x20ULL;
        if (ok && (npu_session_run(m_valid, &in_buf, &unaligned_out, 0u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u)) {
            std::fprintf(stderr, "FAIL [%s/eco03/B3b]: unaligned Slot 5 output not blocked pre-doorbell\n", backend_name);
            ok = false;
        }
        npu_dma_buf_t wrap_out = out_buf;
        wrap_out.dma_paddr = 0x0000FFFFFFFFFC00ULL;
        wrap_out.size_bytes = 2048u;
        if (ok && (npu_session_run(m_valid, &in_buf, &wrap_out, 0u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u)) {
            std::fprintf(stderr, "FAIL [%s/eco03/B4]: 48-bit wrapping Slot 5 output not blocked pre-doorbell\n", backend_name);
            ok = false;
        }
        /* Positive execution on valid SW-ECO-03 model */
        if (ok) {
            std::memset(out_buf.cpu_vaddr, 0xDE, exp_b.size() + 64u);
            real_ops->sync_cache(hctx, &out_buf, NPU_CACHE_CLEAN);
            npu_status_t st = npu_session_run(m_valid, &in_buf, &out_buf, 0u, &res);
            if (st != NPU_OK || g_spy_submits != 1u ||
                std::memcmp(out_buf.cpu_vaddr, exp_b.data(), exp_b.size()) != 0) {
                std::fprintf(stderr, "FAIL [%s/eco03/B5]: valid SW-ECO-03 run failed (st=%d submits=%u)\n",
                             backend_name, static_cast<int>(st), g_spy_submits);
                ok = false;
            }
        }
        npu_model_unload(m_valid);
    }

    /* (C) Slot 7 (ext_io_min_bytes[2] > 0) without binding MUST be rejected pre-doorbell */
    if (ok) {
        npu_model_t *m_ext7 = nullptr;
        if (npu_model_load(rctx, ext7_npub.data(), ext7_npub.size(), &m_ext7) != NPU_OK) {
            std::fprintf(stderr, "FAIL [%s/eco03/C]: npu_model_load(ext7) failed\n", backend_name);
            ok = false;
        } else {
            g_spy_submits = 0u;
            if (npu_session_run(m_ext7, &in_buf, &out_buf, 0u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u) {
                std::fprintf(stderr, "FAIL [%s/eco03/C]: unbound Slot 7 (ext_io_min_bytes[2]>0) not blocked pre-doorbell\n",
                             backend_name);
                ok = false;
            }
            npu_model_unload(m_ext7);
        }
    }

    /* (D) Slot 2 KV DMA buffer fence (kv_size=4096): undersized, unaligned, 48b-wrap, seq_pos OOB blocked pre-doorbell; valid passes */
    if (ok) {
        npu_model_t *m_kv = nullptr;
        if (npu_model_load(rctx, kv_npub.data(), kv_npub.size(), &m_kv) != NPU_OK) {
            std::fprintf(stderr, "FAIL [%s/eco03/D]: npu_model_load(kv4096) failed\n", backend_name);
            ok = false;
        } else {
            g_spy_submits = 0u;
            /* D1: undersized KV pool (< 4096) MUST be rejected pre-doorbell */
            {
                npu_status_t bst = npu_kv_bind_table(m_kv, &small_kv, 16u);
                if (bst == NPU_OK) {
                    if (npu_session_run(m_kv, &in_buf, &out_buf, 0u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u) {
                        std::fprintf(stderr, "FAIL [%s/eco03/D1]: undersized KV pool not blocked pre-doorbell\n", backend_name);
                        ok = false;
                    }
                } else if (bst != NPU_ERR_INVALID_ARG) {
                    std::fprintf(stderr, "FAIL [%s/eco03/D1]: undersized KV bind returned unexpected %d\n",
                                 backend_name, static_cast<int>(bst));
                    ok = false;
                }
            }
            /* D2: unaligned 64B KV pool MUST be rejected */
            if (ok) {
                npu_dma_buf_t unaligned_kv = valid_kv;
                unaligned_kv.dma_paddr |= 0x20ULL;
                if (npu_kv_bind_table(m_kv, &unaligned_kv, 16u) != NPU_ERR_INVALID_ARG) {
                    std::fprintf(stderr, "FAIL [%s/eco03/D2]: unaligned KV pool not rejected\n", backend_name);
                    ok = false;
                }
            }
            /* D3: 48-bit wrapping KV pool MUST be rejected */
            if (ok) {
                npu_dma_buf_t wrap_kv = valid_kv;
                wrap_kv.dma_paddr = 0x0000FFFFFFFFFC00ULL;
                wrap_kv.size_bytes = 4096u;
                if (npu_kv_bind_table(m_kv, &wrap_kv, 16u) != NPU_ERR_INVALID_ARG) {
                    std::fprintf(stderr, "FAIL [%s/eco03/D3]: 48-bit wrapping KV pool not rejected\n", backend_name);
                    ok = false;
                }
            }
            if (ok && npu_kv_bind_table(m_kv, &valid_kv, 16u) != NPU_OK) {
                std::fprintf(stderr, "FAIL [%s/eco03/D4]: valid KV pool bind failed\n", backend_name);
                ok = false;
            }
            if (ok && (npu_session_run(m_kv, &in_buf, &out_buf, 16u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u)) {
                std::fprintf(stderr, "FAIL [%s/eco03/D4]: seq_pos >= max_seq_len not blocked pre-doorbell\n", backend_name);
                ok = false;
            }
            if (ok) {
                std::memset(out_buf.cpu_vaddr, 0xDE, exp_b.size() + 64u);
                real_ops->sync_cache(hctx, &out_buf, NPU_CACHE_CLEAN);
                npu_status_t st = npu_session_run(m_kv, &in_buf, &out_buf, 0u, &res);
                if (st != NPU_OK || g_spy_submits != 1u ||
                    std::memcmp(out_buf.cpu_vaddr, exp_b.data(), exp_b.size()) != 0) {
                    std::fprintf(stderr, "FAIL [%s/eco03/D5]: valid KV pool run failed (st=%d submits=%u)\n",
                                 backend_name, static_cast<int>(st), g_spy_submits);
                    ok = false;
                }
            }
            npu_model_unload(m_kv);
        }
    }

    /* (E) Legacy (0,0,0) ext_io_min_bytes backward compatibility + fallback instruction scan fence */
    if (ok) {
        npu_model_t *m_leg = nullptr;
        if (npu_model_load(rctx, legacy_npub.data(), legacy_npub.size(), &m_leg) != NPU_OK) {
            std::fprintf(stderr, "FAIL [%s/eco03/E]: npu_model_load(legacy_zero) failed\n", backend_name);
            ok = false;
        } else {
            g_spy_submits = 0u;
            if (npu_session_run(m_leg, &small_in, &out_buf, 0u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u) {
                std::fprintf(stderr, "FAIL [%s/eco03/E1]: legacy fallback scan did not block undersized input pre-doorbell\n",
                             backend_name);
                ok = false;
            }
            if (ok && (npu_session_run(m_leg, &in_buf, &small_out, 0u, &res) != NPU_ERR_INVALID_ARG || g_spy_submits != 0u)) {
                std::fprintf(stderr, "FAIL [%s/eco03/E2]: legacy fallback scan did not block undersized output pre-doorbell\n",
                             backend_name);
                ok = false;
            }
            if (ok) {
                std::memset(out_buf.cpu_vaddr, 0xDE, exp_b.size() + 64u);
                real_ops->sync_cache(hctx, &out_buf, NPU_CACHE_CLEAN);
                npu_status_t st = npu_session_run(m_leg, &in_buf, &out_buf, 0u, &res);
                const auto *out_ptr = static_cast<const uint8_t *>(out_buf.cpu_vaddr);
                if (st != NPU_OK || g_spy_submits != 1u ||
                    std::memcmp(out_ptr, exp_b.data(), exp_b.size()) != 0) {
                    std::fprintf(stderr, "FAIL [%s/eco03/E3]: legacy (0,0,0) run failed (st=%d submits=%u)\n",
                                 backend_name, static_cast<int>(st), g_spy_submits);
                    ok = false;
                }
                for (size_t i = 0; i < 64u && ok; ++i) {
                    if (out_ptr[exp_b.size() + i] != 0xDEu) {
                        std::fprintf(stderr, "FAIL [%s/eco03/E3]: guard tail overwritten at +%zu\n", backend_name, i);
                        ok = false;
                    }
                }
            }
            npu_model_unload(m_leg);
        }
    }

    if (check_axi_zero) {
        uint32_t axi_viol = npu_sim_backend_get_axi_violations(hctx);
        if (axi_viol != 0u) {
            std::fprintf(stderr, "FAIL [%s/eco03]: axi_violations=%u\n", backend_name, axi_viol);
            ok = false;
        }
    }

    real_ops->free_dma(hctx, &valid_kv);
    real_ops->free_dma(hctx, &small_kv);
    real_ops->free_dma(hctx, &small_out);
    real_ops->free_dma(hctx, &small_in);
    real_ops->free_dma(hctx, &out_buf);
    real_ops->free_dma(hctx, &in_buf);
    npu_ctx_destroy(rctx);
    return ok;
}

static int cmd_eco03_fence(int argc, char **argv) {
    if (argc < 12) {
        std::fprintf(stderr,
                     "Usage: %s eco03-fence <valid.npub> <in.bin> <exp.bin> <legacy_zero.npub> <ext7_nonzero.npub> "
                     "<kv4096.npub> <bad_rsvd_valid_crc.npub> <bad_rsvd_raw.npub> <pv_worker.py> <phys_k0>\n",
                     argv[0]);
        return 2;
    }
    const auto valid_npub = read_file_bytes(argv[2]);
    const auto in_b = read_file_bytes(argv[3]);
    const auto exp_b = read_file_bytes(argv[4]);
    const auto legacy_npub = read_file_bytes(argv[5]);
    const auto ext7_npub = read_file_bytes(argv[6]);
    const auto kv_npub = read_file_bytes(argv[7]);
    const auto bad_rsvd_valid_crc = read_file_bytes(argv[8]);
    const auto bad_rsvd_raw = read_file_bytes(argv[9]);
    const std::string worker_path(argv[10]);
    const int phys_k0 = std::atoi(argv[11]);

    const std::string pv_cfg = "worker=" + worker_path + ",shm_mb=16";
    const std::string sim_cfg =
        "phys_k0=" + std::to_string(phys_k0) + ",strict_cache=1,seed=31,max_stall=4,axi_check=1";

    bool ok_pv = run_eco03_fence_suite_on_backend(
        "PVBackend", &npu_hal_pv_ops, pv_cfg,
        valid_npub, in_b, exp_b, legacy_npub, ext7_npub, kv_npub,
        bad_rsvd_valid_crc, bad_rsvd_raw, false);
    bool ok_sim = run_eco03_fence_suite_on_backend(
        "SimBackend", &npu_hal_sim_ops, sim_cfg,
        valid_npub, in_b, exp_b, legacy_npub, ext7_npub, kv_npub,
        bad_rsvd_valid_crc, bad_rsvd_raw, true);

    if (!ok_pv || !ok_sim) {
        return 1;
    }
    std::printf("[PASS] eco03-fence (K0=%d): SW-ECO-03 8-slot fence + 0x70-0x7F reserved + KV + Slot7 + legacy (0,0,0) fallback PASS on PV & SimBackend\n",
                phys_k0);
    return 0;
}

static const npu_hal_ops_t *g_cap_real_ops = nullptr;
static uint64_t g_cap_override_mask = 0ULL;
static bool g_cap_override_en = false;
static uint32_t g_cap_allocs = 0u;
static uint32_t g_cap_submits = 0u;

static npu_status_t cap_spy_query_caps(npu_hal_ctx_t *ctx, npu_hw_caps_t *out_caps) {
    npu_status_t st = g_cap_real_ops->query_caps(ctx, out_caps);
    if (st == NPU_OK && g_cap_override_en && out_caps != nullptr) {
        out_caps->cap_mask = g_cap_override_mask;
    }
    return st;
}

static npu_status_t cap_spy_alloc_dma(npu_hal_ctx_t *ctx, size_t size_bytes, size_t align, npu_dma_buf_t *out_buf) {
    ++g_cap_allocs;
    return g_cap_real_ops->alloc_dma(ctx, size_bytes, align, out_buf);
}

static npu_status_t cap_spy_submit_and_wait(npu_hal_ctx_t *ctx, const npu_job_desc_t *job, npu_job_result_t *out_res) {
    ++g_cap_submits;
    return g_cap_real_ops->submit_and_wait(ctx, job, out_res);
}

static bool run_cap_im2col_gate_on_backend(const char *backend_name,
                                           const npu_hal_ops_t *real_ops,
                                           const std::string &cfg,
                                           const std::vector<uint8_t> &vis_npub,
                                           const std::vector<uint8_t> &vis_in,
                                           const std::vector<uint8_t> &vis_exp,
                                           const std::vector<uint8_t> &mlp_npub,
                                           const std::vector<uint8_t> &mlp_in,
                                           const std::vector<uint8_t> &mlp_exp,
                                           bool check_axi_zero) {
    g_cap_real_ops = real_ops;
    npu_hal_ops_t spy_ops = *real_ops;
    spy_ops.query_caps = cap_spy_query_caps;
    spy_ops.alloc_dma = cap_spy_alloc_dma;
    spy_ops.submit_and_wait = cap_spy_submit_and_wait;

    /* 1) Negative stub: hw_cap_mask = 0x01 (legacy INT8 only, missing CAP_IM2COL 0x20) */
    g_cap_override_en = true;
    g_cap_override_mask = 0x01ULL;
    npu_runtime_ctx_t *ctx_01 = nullptr;
    if (npu_ctx_create(&spy_ops, cfg.c_str(), &ctx_01) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s/cap01]: npu_ctx_create failed\n", backend_name);
        return false;
    }
    g_cap_allocs = 0u;
    g_cap_submits = 0u;
    npu_model_t *m_vis = reinterpret_cast<npu_model_t *>(0x1); /* sentinel to verify NULL on error */
    npu_status_t st = npu_model_load(ctx_01, vis_npub.data(), vis_npub.size(), &m_vis);
    if (st != NPU_ERR_CAP_MISMATCH || m_vis != nullptr || g_cap_allocs != 0u || g_cap_submits != 0u) {
        std::fprintf(stderr,
                     "FAIL [%s/cap01]: expected NPU_ERR_CAP_MISMATCH(-3) with 0 alloc/submit & NULL model, "
                     "got st=%d model=%p allocs=%u submits=%u\n",
                     backend_name, static_cast<int>(st), static_cast<void *>(m_vis), g_cap_allocs, g_cap_submits);
        if (m_vis && m_vis != reinterpret_cast<npu_model_t *>(0x1)) npu_model_unload(m_vis);
        npu_ctx_destroy(ctx_01);
        return false;
    }

    /* 2) Same 0x01 context MUST remain unpolluted and run a 0x01 MLP .npub 0-ULP! */
    npu_model_t *m_mlp = nullptr;
    if (npu_model_load(ctx_01, mlp_npub.data(), mlp_npub.size(), &m_mlp) != NPU_OK || m_mlp == nullptr) {
        std::fprintf(stderr, "FAIL [%s/cap01_mlp]: npu_model_load(0x01 MLP) failed on same ctx\n", backend_name);
        npu_ctx_destroy(ctx_01);
        return false;
    }
    npu_job_result_t mlp_res{};
    bool ok = run_model_once(backend_name, &spy_ops, ctx_01, m_mlp, mlp_in, mlp_exp, mlp_res);
    if (ok && check_axi_zero) {
        uint32_t v = npu_sim_backend_get_axi_violations(npu_runtime_get_hal_ctx(ctx_01));
        if (v != 0u) {
            std::fprintf(stderr, "FAIL [%s/cap01_mlp]: axi_violations=%u\n", backend_name, v);
            ok = false;
        }
    }
    npu_model_unload(m_mlp);
    npu_ctx_destroy(ctx_01);
    if (!ok) return false;

    /* 3) Extreme negative stub: hw_cap_mask = 0x00 (rejects both 0x21 vision & 0x01 MLP with 0 alloc/submit) */
    g_cap_override_en = true;
    g_cap_override_mask = 0x00ULL;
    npu_runtime_ctx_t *ctx_00 = nullptr;
    if (npu_ctx_create(&spy_ops, cfg.c_str(), &ctx_00) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s/cap00]: npu_ctx_create failed\n", backend_name);
        return false;
    }
    g_cap_allocs = 0u;
    g_cap_submits = 0u;
    m_vis = nullptr;
    st = npu_model_load(ctx_00, vis_npub.data(), vis_npub.size(), &m_vis);
    if (st != NPU_ERR_CAP_MISMATCH || m_vis != nullptr || g_cap_allocs != 0u || g_cap_submits != 0u) {
        std::fprintf(stderr,
                     "FAIL [%s/cap00]: expected NPU_ERR_CAP_MISMATCH(-3) & 0 alloc/submit, got st=%d allocs=%u submits=%u\n",
                     backend_name, static_cast<int>(st), g_cap_allocs, g_cap_submits);
        npu_ctx_destroy(ctx_00);
        return false;
    }
    npu_ctx_destroy(ctx_00);

    /* 4) Positive native hardware (real 0x21 CAP_INT8 | CAP_IM2COL): vision .npub runs 0-ULP */
    g_cap_override_en = false;
    npu_runtime_ctx_t *ctx_pos = nullptr;
    if (npu_ctx_create(&spy_ops, cfg.c_str(), &ctx_pos) != NPU_OK) {
        std::fprintf(stderr, "FAIL [%s/cap21_pos]: npu_ctx_create failed\n", backend_name);
        return false;
    }
    npu_model_t *m_vis_pos = nullptr;
    if (npu_model_load(ctx_pos, vis_npub.data(), vis_npub.size(), &m_vis_pos) != NPU_OK || m_vis_pos == nullptr) {
        std::fprintf(stderr, "FAIL [%s/cap21_pos]: npu_model_load(vision 0x21) failed on native HW\n", backend_name);
        npu_ctx_destroy(ctx_pos);
        return false;
    }
    npu_job_result_t vis_res{};
    ok = run_model_once(backend_name, &spy_ops, ctx_pos, m_vis_pos, vis_in, vis_exp, vis_res);
    if (ok && check_axi_zero) {
        uint32_t v = npu_sim_backend_get_axi_violations(npu_runtime_get_hal_ctx(ctx_pos));
        if (v != 0u) {
            std::fprintf(stderr, "FAIL [%s/cap21_pos]: axi_violations=%u\n", backend_name, v);
            ok = false;
        }
    }
    npu_model_unload(m_vis_pos);
    npu_ctx_destroy(ctx_pos);
    return ok;
}

static int cmd_cap_im2col_gate(int argc, char **argv) {
    if (argc < 10) {
        std::fprintf(stderr,
                     "Usage: %s cap-im2col-gate <vision_0x21.npub> <vis_in.bin> <vis_exp.bin> "
                     "<mlp_0x01.npub> <mlp_in.bin> <mlp_exp.bin> <pv_worker.py> <phys_k0>\n",
                     argv[0]);
        return 2;
    }
    const auto vis_npub = read_file_bytes(argv[2]);
    const auto vis_in = read_file_bytes(argv[3]);
    const auto vis_exp = read_file_bytes(argv[4]);
    const auto mlp_npub = read_file_bytes(argv[5]);
    const auto mlp_in = read_file_bytes(argv[6]);
    const auto mlp_exp = read_file_bytes(argv[7]);
    const std::string worker_path(argv[8]);
    const int phys_k0 = std::atoi(argv[9]);

    const std::string pv_cfg = "worker=" + worker_path + ",shm_mb=16";
    const std::string sim_cfg =
        "phys_k0=" + std::to_string(phys_k0) + ",strict_cache=1,seed=41,max_stall=4,axi_check=1";

    bool ok_pv = run_cap_im2col_gate_on_backend(
        "PVBackend", &npu_hal_pv_ops, pv_cfg, vis_npub, vis_in, vis_exp, mlp_npub, mlp_in, mlp_exp, false);
    bool ok_sim = run_cap_im2col_gate_on_backend(
        "SimBackend", &npu_hal_sim_ops, sim_cfg, vis_npub, vis_in, vis_exp, mlp_npub, mlp_in, mlp_exp, true);
    if (!ok_pv || !ok_sim) {
        return 1;
    }
    std::printf("[PASS] cap-im2col-gate (K0=%d): hw_cap=0x01 & 0x00 rejected 0x21 vision .npub with "
                "NPU_ERR_CAP_MISMATCH(-3) (0 alloc/submit), same 0x01 ctx ran MLP 0-ULP, native 0x21 ran vision 0-ULP\n",
                phys_k0);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage: %s <fault-recover|axi-fault-recover|multi-model|strict-cache-neg|eco03-fence|cap-im2col-gate> ...\n",
                     argv[0]);
        return 2;
    }
    const std::string mode(argv[1]);
    if (mode == "fault-recover") return cmd_fault_recover(argc, argv);
    if (mode == "axi-fault-recover") return cmd_axi_fault_recover(argc, argv);
    if (mode == "multi-model") return cmd_multi_model(argc, argv);
    if (mode == "strict-cache-neg") return cmd_strict_cache_neg(argc, argv);
    if (mode == "eco03-fence") return cmd_eco03_fence(argc, argv);
    if (mode == "cap-im2col-gate") return cmd_cap_im2col_gate(argc, argv);
    std::fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    return 2;
}
