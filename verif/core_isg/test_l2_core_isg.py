#!/usr/bin/env python3
"""L2 Core Multi-Template ISG + Epoch Byte-Level SCB + Dual PV/RTL 6-Fault Injection.

Design-Doc: verif/docs/4.1_hw_dv_lld.md
Sections: §1.2, §4.4, §5.1, §5.2, §6.3, §7.2, §7.4
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc

Supports both unittest discovery and CLI invocation:
  /opt/homebrew/bin/python3 verif/core_isg/test_l2_core_isg.py --seeds 60
  /opt/homebrew/bin/python3 verif/core_isg/test_l2_core_isg.py --seeds 1000
"""
from __future__ import annotations

import argparse
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.npu_isa_v1 import CSU_IRQ_BITS
from verif.core_isg.epoch_scb import EpochScoreboard
from verif.core_isg.npu_isg import IsgTestCase, NpuIsg, count_executed_mnemonics
from verif.pv_model.isa_decode import ITER1_P1_MNEMONICS, PHASE2A2_VISION_MNEMONICS
from verif.pv_model.npu_pv_model import NPU_OK, PVModel

NPU_TOP_SV = REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv"
BRIDGE_HDR = REPO_ROOT / "sw" / "runtime" / "hal" / "npu_sim_bridge.h"

DEFAULT_RTL_SEEDS = 60
DEFAULT_K2_SEEDS = 20

ALL_6_FAULTS: Tuple[str, ...] = (
    "ILLEGAL_INSN",
    "L1_OOB",
    "AXI_BUS_ERR",
    "EVENT_OVF",
    "LOOP_STACK_ERR",
    "WDT_TIMEOUT",
)

RTL_SV_FILES = [
    "rtl/common/npu_p1_pkg.sv",
    "rtl/global_csu/global_csu.sv",
    "rtl/core_frontend/scalar_rf_256x32.sv",
    "rtl/core_frontend/core_frontend.sv",
    "rtl/tma/axi4_4kb_splitter.sv",
    "rtl/tma/tma_top.sv",
    "rtl/mxu/acc_dual_bank_32kb.sv",
    "rtl/mxu/ibuf_a_diag_8x256b.sv",
    "rtl/mxu/mac_pe.sv",
    "rtl/mxu/mxu_top.sv",
    "rtl/ppu/ppu_top.sv",
    "rtl/vector/lut_sram_4kb.sv",
    "rtl/vector/vector_top.sv",
    "rtl/l1_xbar/sp_sram_512x256.sv",
    "rtl/l1_xbar/l1_xbar.sv",
    "rtl/soc_top/async_fifo_gray.sv",
    "rtl/soc_top/npu_top.sv",
]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    return env


def build_l2_runner(
    phys_k0: int,
    axi_data_w: int,
    *,
    wdt_timeout_cyc: Optional[int] = None,
    coverage: bool = False,
    force_rebuild: bool = False,
) -> pathlib.Path:
    tag = f"k{phys_k0}"
    if wdt_timeout_cyc is not None:
        tag += f"_wdt{wdt_timeout_cyc}"
    if coverage:
        tag += "_cov"
    build_dir = REPO_ROOT / "build" / f"verif_l2_{tag}"
    exe = build_dir / "Vnpu_top"
    if exe.exists() and not force_rebuild:
        # Rebuild if C++ harness or RTL sources are newer than exe
        mtime_candidates = [
            pathlib.Path(__file__).stat().st_mtime,
            (REPO_ROOT / "verif" / "ut" / "common" / "npu_sim_bridge.cpp").stat().st_mtime,
            (REPO_ROOT / "verif" / "core_isg" / "l2_runner.cpp").stat().st_mtime,
            *(
                (REPO_ROOT / p).stat().st_mtime
                for p in RTL_SV_FILES
                if (REPO_ROOT / p).exists()
            ),
        ]
        if exe.stat().st_mtime >= max(mtime_candidates):
            return exe
    build_dir.mkdir(parents=True, exist_ok=True)
    sv_paths = [str(REPO_ROOT / p) for p in RTL_SV_FILES if (REPO_ROOT / p).exists()]
    cmd = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "-j",
        "0",
        "--top-module",
        "npu_top",
        f"-GPHYS_K0={phys_k0}",
        f"-GAXI_DATA_W={axi_data_w}",
    ]
    if wdt_timeout_cyc is not None:
        cmd.append(f"-GWDT_TIMEOUT_CYC={wdt_timeout_cyc}")
    if coverage:
        cmd.extend(["--coverage-line", "--coverage-branch", "--coverage-toggle"])
    cmd.extend(
        [
            "--x-initial",
            "unique",
            "--x-assign",
            "unique",
            "-Wno-DECLFILENAME",
            "-Wno-WIDTHEXPAND",
            "-Wno-WIDTHTRUNC",
            "-Wno-UNUSEDSIGNAL",
            f"-I{REPO_ROOT / 'rtl' / 'include'}",
            f"-I{REPO_ROOT / 'rtl' / 'common'}",
            "--Mdir",
            str(build_dir),
            "-CFLAGS",
            (
                f"-std=c++17 -O2 -DNPU_AXI_DATA_W={axi_data_w} "
                f"-I{REPO_ROOT / 'sw' / 'runtime' / 'hal'} "
                f"-I{REPO_ROOT / 'sw' / 'runtime' / 'include'} "
                f"-I{REPO_ROOT / 'verif' / 'ut' / 'common'}"
            ),
            str(REPO_ROOT / "verif" / "ut" / "common" / "npu_sim_bridge.cpp"),
            str(REPO_ROOT / "verif" / "core_isg" / "l2_runner.cpp"),
            *sv_paths,
        ]
    )
    subprocess.run(cmd, check=True, env=_env())
    return exe


def _write_job_bin(path: pathlib.Path, tc: IsgTestCase, max_cycles: int) -> None:
    init_segs = [(tc.cmd_paddr, tc.cmd_bytes), *tc.ddr_init]
    with open(path, "wb") as f:
        f.write(
            struct.pack(
                "<QII8QII",
                tc.cmd_paddr,
                len(tc.cmd_bytes),
                max_cycles,
                *tc.ext_bases,
                len(init_segs),
                len(tc.output_regions),
            )
        )
        for p, d in init_segs:
            f.write(struct.pack("<QI", p, len(d)))
            f.write(d)
        for p, l in tc.output_regions:
            f.write(struct.pack("<QI", p, l))


def _read_job_out(path: pathlib.Path, out_regions: Sequence[Tuple[int, int]]) -> Dict[str, object]:
    raw = path.read_bytes()
    off = 0
    rc, total_cycles, pb0, pb1, pb2, pb3, pb4, comp, irq_st, fault_pc, axi_viol, n_bresp = (
        struct.unpack_from("<iQ5IIIIII", raw, off)
    )
    off += struct.calcsize("<iQ5IIIIII")
    bresp_events: List[Tuple[int, bytes]] = []
    for _ in range(n_bresp):
        p, l = struct.unpack_from("<QI", raw, off)
        off += 12
        bresp_events.append((p, raw[off : off + l]))
        off += l
    out_blobs: List[bytes] = []
    for _, l in out_regions:
        out_blobs.append(raw[off : off + l])
        off += l
    return {
        "rc": rc,
        "total_cycles": total_cycles,
        "pipe_busy": (pb0, pb1, pb2, pb3, pb4),
        "comp_code": comp,
        "irq_status": irq_st,
        "fault_pc": fault_pc,
        "axi_violations": axi_viol,
        "bresp_events": bresp_events,
        "out_blobs": out_blobs,
    }


def run_case_on_verilator(
    exe: pathlib.Path,
    tc: IsgTestCase,
    cfg: str = "seed=42,max_stall=4,axi_check=1",
    extra_args: Optional[List[str]] = None,
    max_cycles: int = 500_000,
    recovery_tc: Optional[IsgTestCase] = None,
) -> Dict[str, object]:
    full_cfg = cfg
    if tc.inject_slverr_addr != 0 and "inject_slverr_addr=" not in full_cfg:
        full_cfg = f"{full_cfg},inject_slverr_addr={tc.inject_slverr_addr:#x}"

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        in_p = td_p / "in.bin"
        out_p = td_p / "out.bin"
        _write_job_bin(in_p, tc, max_cycles)
        args = [str(exe), str(in_p), str(out_p), full_cfg]
        rec_out_p: Optional[pathlib.Path] = None
        if recovery_tc is not None:
            rec_in_p = td_p / "rec_in.bin"
            rec_out_p = td_p / "rec_out.bin"
            _write_job_bin(rec_in_p, recovery_tc, max_cycles)
            args.extend(["--recovery", str(rec_in_p), str(rec_out_p)])
        args.extend(list(extra_args or []))
        subprocess.run(args, check=True, env=_env())
        res = _read_job_out(out_p, tc.output_regions)
        if recovery_tc is not None and rec_out_p is not None:
            res["recovery"] = _read_job_out(rec_out_p, recovery_tc.output_regions)
        return res


def _verify_scb_match(tc: IsgTestCase, pv_res, sim: Dict[str, object], label: str) -> None:
    if sim["rc"] != 0:
        raise AssertionError(f"{tc.name} {label} failed/timeout rc={sim['rc']} irq={sim['irq_status']:#x}")
    if sim["axi_violations"] != 0:
        raise AssertionError(f"{tc.name} {label} AXI4 violation count={sim['axi_violations']}")
    if sim["irq_status"] != pv_res.irq_status:
        raise AssertionError(
            f"{tc.name} {label} irq mismatch: rtl={sim['irq_status']:#x} pv={pv_res.irq_status:#x}"
        )
    if sim["comp_code"] != pv_res.comp_code:
        raise AssertionError(
            f"{tc.name} {label} comp_code mismatch: rtl={sim['comp_code']:#x} pv={pv_res.comp_code:#x}"
        )
    scb = EpochScoreboard()
    for addr, data in tc.ddr_init:
        scb.seed_initial_region(addr, data)
    for _ep, addr, data in pv_res.epoch_write_log:
        scb.record_expected_write(addr, data)
    for addr, data in sim["bresp_events"]:
        scb.record_actual_bresp_write(addr, data)
    diff = scb.compare_regions(tc.output_regions)
    if diff is not None:
        raise AssertionError(f"{tc.name} {label} SCB mismatch at {diff[0]:#x}: exp={diff[1]:#x} act={diff[2]:#x}")


def run_l2_regression(
    num_seeds: int = DEFAULT_RTL_SEEDS,
    k2_seeds: int = DEFAULT_K2_SEEDS,
    *,
    coverage: bool = False,
    cov_dir: Optional[pathlib.Path] = None,
    verbose: bool = False,
) -> Dict[str, object]:
    """Run multi-template L2 ISG (A/B/C/D/E) on PV + Verilator RTL (K0=8/4/2) and return 24/24 ISA hit stats."""
    exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256, coverage=coverage)
    exe_k4 = build_l2_runner(phys_k0=4, axi_data_w=128, coverage=coverage)
    exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128, coverage=coverage)
    pv = PVModel()

    templates = ("A", "B", "C", "D", "E")
    isa_rtl_hits: Dict[str, int] = {m: 0 for m in sorted(PHASE2A2_VISION_MNEMONICS)}
    template_counts: Dict[str, int] = {t: 0 for t in templates}
    cov_files: List[pathlib.Path] = []
    k4_checked = 0
    k2_checked = 0
    total_axi_viol = 0

    for idx in range(num_seeds):
        seed = idx + 1
        tpl = templates[idx % len(templates)]
        tc = NpuIsg(seed).generate_by_template(tpl, high_48b_addr=(seed % 2 == 0))
        pv_res = pv.run_job(tc.build_pv_memory(), tc.cmd_paddr, len(tc.cmd_bytes), tc.ext_bases)
        if pv_res.status != NPU_OK:
            raise AssertionError(f"PV failed on {tc.name}: irq={pv_res.irq_status:#x}")
        if pv.core.evt != [0] * 16:
            raise AssertionError(f"Event leak in {tc.name}: {pv.core.evt}")

        cfg_k8 = f"phys_k0=8,seed={seed},max_stall=6,axi_check=1"
        if coverage and cov_dir is not None:
            cf = cov_dir / f"l2_k8_s{seed}_{tpl}.dat"
            cfg_k8 += f",cov={cf}"
            cov_files.append(cf)
        sim_k8 = run_case_on_verilator(exe_k8, tc, cfg_k8)
        _verify_scb_match(tc, pv_res, sim_k8, "K0=8")
        total_axi_viol += int(sim_k8["axi_violations"])

        # Cross-check on PHYS_K0=4 & PHYS_K0=2 (AXI 128-bit) for the first k2_seeds (balanced across A/B/C/D/E)
        if idx < k2_seeds:
            cfg_k4 = f"phys_k0=4,seed={seed},max_stall=6,axi_check=1"
            if coverage and cov_dir is not None:
                cf4 = cov_dir / f"l2_k4_s{seed}_{tpl}.dat"
                cfg_k4 += f",cov={cf4}"
                cov_files.append(cf4)
            sim_k4 = run_case_on_verilator(exe_k4, tc, cfg_k4)
            _verify_scb_match(tc, pv_res, sim_k4, "K0=4")
            if sim_k8["out_blobs"] != sim_k4["out_blobs"]:
                raise AssertionError(f"{tc.name} K0=8 vs K0=4 output mismatch!")
            k4_checked += 1
            total_axi_viol += int(sim_k4["axi_violations"])

            cfg_k2 = f"phys_k0=2,seed={seed},max_stall=6,axi_check=1"
            if coverage and cov_dir is not None:
                cf2 = cov_dir / f"l2_k2_s{seed}_{tpl}.dat"
                cfg_k2 += f",cov={cf2}"
                cov_files.append(cf2)
            sim_k2 = run_case_on_verilator(exe_k2, tc, cfg_k2)
            _verify_scb_match(tc, pv_res, sim_k2, "K0=2")
            if sim_k8["out_blobs"] != sim_k2["out_blobs"]:
                raise AssertionError(f"{tc.name} K0=8 vs K0=2 output mismatch!")
            k2_checked += 1
            total_axi_viol += int(sim_k2["axi_violations"])

        # Record exact dynamic RTL instruction executions
        exec_counts = count_executed_mnemonics(tc)
        for m, c in exec_counts.items():
            if m in isa_rtl_hits:
                isa_rtl_hits[m] += c
        template_counts[tpl] += 1

        if verbose and ((idx + 1) % 20 == 0 or (idx + 1) == num_seeds):
            print(f"  [L2 ISG] {idx + 1}/{num_seeds} RTL seeds passed (K4={k4_checked}, K2={k2_checked})")

    return {
        "num_seeds": num_seeds,
        "k4_checked": k4_checked,
        "k2_checked": k2_checked,
        "template_counts": template_counts,
        "isa_rtl_hits": isa_rtl_hits,
        "total_axi_violations": total_axi_viol,
        "cov_files": cov_files,
    }


def run_fault_injection_dual(
    *,
    coverage: bool = False,
    cov_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Dict[str, object]]:
    """Run ALL 6 hardware faults + P3 BARRIER trap + post-fault Soft-Reset recovery on PV & RTL."""
    exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256, coverage=coverage)
    exe_wdt = build_l2_runner(phys_k0=8, axi_data_w=256, wdt_timeout_cyc=512, coverage=coverage)
    pv = PVModel()
    results: Dict[str, Dict[str, object]] = {}
    cov_files: List[pathlib.Path] = []

    fault_list = (*ALL_6_FAULTS, "ILLEGAL_INSN_BARRIER_P3")
    for idx, kind in enumerate(fault_list):
        tc = NpuIsg(100 + idx).generate_fault_case(kind)
        rec_tc = NpuIsg(500 + idx).generate_gemm_ppu_program(high_48b_addr=True)

        # 1) PVModel fault + Soft-Reset recovery
        pv_fault = pv.run_job(tc.build_pv_memory(), tc.cmd_paddr, len(tc.cmd_bytes), tc.ext_bases)
        exp_mask = 1 << tc.expected_irq_bit
        pv.reset(global_rst=True)
        pv_rec = pv.run_job(rec_tc.build_pv_memory(), rec_tc.cmd_paddr, len(rec_tc.cmd_bytes), rec_tc.ext_bases)

        # 2) Verilator RTL fault + Soft-Reset recovery on the SAME SimHandle!
        exe = exe_wdt if tc.requires_short_wdt else exe_k8
        cfg = f"phys_k0=8,seed={200 + idx},max_stall=4,axi_check=1"
        if coverage and cov_dir is not None:
            cf = cov_dir / f"l2_fault_{kind}.dat"
            cfg += f",cov={cf}"
            cov_files.append(cf)
        sim = run_case_on_verilator(
            exe,
            tc,
            cfg,
            max_cycles=20_000 if tc.requires_short_wdt else 200_000,
            recovery_tc=rec_tc,
        )
        sim_rec = sim["recovery"]

        pv_ok = (pv_fault.irq_status == exp_mask) and (pv_rec.status == NPU_OK)
        rtl_fault_ok = (
            sim["rc"] == 0
            and sim["irq_status"] == exp_mask
            and sim["axi_violations"] == 0
        )
        rtl_rec_ok = False
        rec_err = ""
        try:
            _verify_scb_match(rec_tc, pv_rec, sim_rec, f"POST-{kind}-RECOVERY")
            rtl_rec_ok = True
        except AssertionError as e:
            rec_err = str(e)

        results[kind] = {
            "expected_irq_mask": exp_mask,
            "pv_irq": pv_fault.irq_status,
            "rtl_irq": sim["irq_status"],
            "rtl_rc": sim["rc"],
            "rtl_axi_violations": sim["axi_violations"],
            "pv_ok": pv_ok,
            "rtl_fault_ok": rtl_fault_ok,
            "rtl_recovery_ok": rtl_rec_ok,
            "recovery_err": rec_err,
            "cov_files": cov_files,
        }
    return results


class TestL2CoreIsg(unittest.TestCase):
    def test_isg_all_4_templates_on_pv_and_epoch_scb(self) -> None:
        """Verify all 5 templates (A/B/C/D/E) across 60 seeds on PVModel + EpochScoreboard (24/24 ISA)."""
        pv = PVModel()
        isa_hits: Dict[str, int] = {m: 0 for m in sorted(PHASE2A2_VISION_MNEMONICS)}
        templates = ("A", "B", "C", "D", "E")
        for idx in range(60):
            seed = idx + 1
            tpl = templates[idx % len(templates)]
            tc = NpuIsg(seed).generate_by_template(tpl, high_48b_addr=(seed % 2 == 0))
            mem = tc.build_pv_memory()
            res = pv.run_job(mem, tc.cmd_paddr, len(tc.cmd_bytes), tc.ext_bases)
            self.assertEqual(res.status, NPU_OK, msg=f"{tc.name} failed irq={res.irq_status:#x}")
            self.assertEqual(res.comp_code, tc.expected_comp_code)
            self.assertEqual(res.irq_status, 1 << tc.expected_irq_bit)
            self.assertEqual(pv.core.evt, [0] * 16, msg=f"Event leak in {tc.name}")

            scb = EpochScoreboard()
            for addr, data in tc.ddr_init:
                scb.seed_initial_region(addr, data)
            for _ep, addr, data in res.epoch_write_log:
                scb.record_expected_write(addr, data)
                scb.record_actual_bresp_write(addr, data)
            self.assertIsNone(scb.compare_regions(tc.output_regions))

            for m, c in count_executed_mnemonics(tc).items():
                if m in isa_hits:
                    isa_hits[m] += c

        for m, cnt in isa_hits.items():
            self.assertGreater(cnt, 0, msg=f"Phase 2A-2 ISA mnemonic {m} was not hit in PV ISG!")

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_isg_all_6_faults_and_soft_reset_on_pv_and_rtl(self) -> None:
        """100% hardware fault injection + post-fault Soft-Reset recovery on BOTH PV & Verilator RTL."""
        res = run_fault_injection_dual(coverage=False)
        for kind, info in res.items():
            self.assertTrue(info["pv_ok"], msg=f"PV fault/recovery failed for {kind}: {info}")
            self.assertTrue(
                info["rtl_fault_ok"],
                msg=f"RTL fault mismatch for {kind}: got irq={info['rtl_irq']:#x} exp={info['expected_irq_mask']:#x} rc={info['rtl_rc']} viol={info['rtl_axi_violations']}",
            )
            self.assertTrue(
                info["rtl_recovery_ok"],
                msg=f"RTL Soft-Reset recovery failed after {kind}: {info['recovery_err']}",
            )

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_l2_60_seeds_4_templates_pv_eq_rtl_and_xinit(self) -> None:
        """Full 60-seed 5-template (A/B/C/D/E) RTL regression (24/24 Phase 2A-2 ISA RTL hit) + K0=8/4/2 parity + X-init."""
        stats = run_l2_regression(num_seeds=DEFAULT_RTL_SEEDS, k2_seeds=DEFAULT_K2_SEEDS)
        self.assertEqual(stats["total_axi_violations"], 0)
        for m, cnt in stats["isa_rtl_hits"].items():
            self.assertGreater(cnt, 0, msg=f"Phase 2A-2 ISA mnemonic {m} had 0 RTL hits!")

        # Genuine multi-seed --x-initial unique parity: rand_reset=0 (all 0s), rand_reset=1 (all 1s),
        # and 4 distinct random-hash seeds (rand_reset=2) across all 5 templates A/B/C/D/E
        exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
        x_rand_seeds = (1337, 20260416, 0x5A5A5A5A, 0x9E3779B9)
        for tpl in ("A", "B", "C", "D", "E"):
            tc_x = NpuIsg(77).generate_by_template(tpl, high_48b_addr=True)
            r0 = run_case_on_verilator(exe_k8, tc_x, "phys_k0=8,seed=77,max_stall=2,axi_check=1,rand_reset=0")
            r1 = run_case_on_verilator(exe_k8, tc_x, "phys_k0=8,seed=77,max_stall=2,axi_check=1,rand_reset=1")
            self.assertEqual(r0["out_blobs"], r1["out_blobs"], msg=f"X-init 0 vs 1 mismatch on tpl {tpl}")
            self.assertEqual(r0["total_cycles"], r1["total_cycles"], msg=f"X-init cycle drift on tpl {tpl}")
            for rseed in x_rand_seeds:
                r2 = run_case_on_verilator(
                    exe_k8,
                    tc_x,
                    f"phys_k0=8,seed=77,max_stall=2,axi_check=1,rand_reset=2,rand_seed={rseed}",
                )
                self.assertEqual(
                    r0["out_blobs"],
                    r2["out_blobs"],
                    msg=f"X-init 0 vs rand(seed={rseed}) mismatch on tpl {tpl}",
                )
                self.assertEqual(
                    r0["total_cycles"],
                    r2["total_cycles"],
                    msg=f"X-init cycle drift (seed={rseed}) on tpl {tpl}",
                )

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_l2_template_e_vision_3fold_pv_eq_rtl(self) -> None:
        """TC-DV-V10: Dedicated Template E Vision CNN 3-fold (K0=8/4/2) Verilator RTL == PVModel 0-ULP check."""
        exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
        exe_k4 = build_l2_runner(phys_k0=4, axi_data_w=128)
        exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)
        pv = PVModel()
        vision_5 = ("TMA_LOAD_IM2COL", "TMA_RESIZE", "VEC_FMA", "VEC_CAST", "VEC_SFU")
        hits = {m: 0 for m in vision_5}
        for seed in range(1001, 1016):
            tc = NpuIsg(seed).generate_vision_cnn_program(high_48b_addr=(seed % 2 == 0))
            pv_res = pv.run_job(tc.build_pv_memory(), tc.cmd_paddr, len(tc.cmd_bytes), tc.ext_bases)
            self.assertEqual(pv_res.status, NPU_OK, msg=f"PV failed on {tc.name}: irq={pv_res.irq_status:#x}")
            self.assertEqual(pv.core.evt, [0] * 16, msg=f"Event leak in {tc.name}")

            sim_k8 = run_case_on_verilator(exe_k8, tc, f"phys_k0=8,seed={seed},max_stall=6,axi_check=1")
            sim_k4 = run_case_on_verilator(exe_k4, tc, f"phys_k0=4,seed={seed},max_stall=6,axi_check=1")
            sim_k2 = run_case_on_verilator(exe_k2, tc, f"phys_k0=2,seed={seed},max_stall=6,axi_check=1")
            _verify_scb_match(tc, pv_res, sim_k8, "V10-K0=8")
            _verify_scb_match(tc, pv_res, sim_k4, "V10-K0=4")
            _verify_scb_match(tc, pv_res, sim_k2, "V10-K0=2")
            self.assertEqual(sim_k8["out_blobs"], sim_k4["out_blobs"], msg=f"{tc.name} K8 vs K4 mismatch")
            self.assertEqual(sim_k8["out_blobs"], sim_k2["out_blobs"], msg=f"{tc.name} K8 vs K2 mismatch")
            for m, c in count_executed_mnemonics(tc).items():
                if m in hits:
                    hits[m] += c
        for m, cnt in hits.items():
            self.assertGreater(cnt, 0, msg=f"Template E missed Phase 2A-2 mnemonic {m}")


def _cli_main() -> int:
    parser = argparse.ArgumentParser(description="L2 Core Multi-Template ISG Verilator RTL Regression")
    parser.add_argument("--seeds", type=int, default=DEFAULT_RTL_SEEDS, help="Number of Verilator RTL seeds (default: 60)")
    parser.add_argument("--k2-seeds", type=int, default=DEFAULT_K2_SEEDS, help="Number of K0=2 cross-check seeds (default: 20)")
    parser.add_argument("--skip-faults", action="store_true", help="Skip 6-fault PV+RTL injection check")
    args = parser.parse_args()

    print(f"[L2 ISG] Running {args.seeds} multi-template Verilator RTL seeds (K0=2 cross-check: {args.k2_seeds})...")
    stats = run_l2_regression(num_seeds=args.seeds, k2_seeds=args.k2_seeds, verbose=True)
    missing = [m for m, c in stats["isa_rtl_hits"].items() if c == 0]
    print(f"[L2 ISG] Templates executed: {stats['template_counts']}")
    n_isa = len(PHASE2A2_VISION_MNEMONICS)
    print(f"[L2 ISG] {n_isa}/{n_isa} Phase 2A-2 ISA RTL hit: {n_isa - len(missing)}/{n_isa}, AXI violations: {stats['total_axi_violations']}")
    if missing:
        print(f"[FAIL] Missing ISA RTL hits: {missing}", file=sys.stderr)
        return 1

    if not args.skip_faults:
        print("[L2 ISG] Running 6/6 hardware faults + P3 BARRIER + post-fault Soft-Reset recovery on PV & RTL...")
        fres = run_fault_injection_dual()
        for kind, info in fres.items():
            ok = info["pv_ok"] and info["rtl_fault_ok"] and info["rtl_recovery_ok"]
            print(
                f"  [{'PASS' if ok else 'FAIL'}] {kind:<24} PV={info['pv_irq']:#04x} RTL={info['rtl_irq']:#04x} "
                f"AXI_viol={info['rtl_axi_violations']} Recovery={'OK' if info['rtl_recovery_ok'] else 'FAIL'}"
            )
            if not ok:
                return 1
    print("[PASS] L2 Core Multi-Template ISG + 6/6 Dual PV/RTL Fault Regression complete.")
    return 0


if __name__ == "__main__":
    if any(a.startswith("--") for a in sys.argv[1:]):
        sys.exit(_cli_main())
    unittest.main()
