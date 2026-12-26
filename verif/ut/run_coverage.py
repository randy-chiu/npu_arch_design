#!/usr/bin/env python3
"""Verilator RTL Code Coverage Collector & Verification Sufficiency Scorecard.

Design-Doc: verif/docs/4.1_hw_dv_lld.md
Sections: §1.2, §5.3, §6.1, §7.5
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc

Compiles coverage-instrumented Verilator binaries (--coverage-line --coverage-branch --coverage-toggle),
runs:
  1. L1 7-Module Boundary UT Suite (PHYS_K0=8, PHYS_K0=4, PHYS_K0=2, WDT_TIMEOUT_CYC=512, ASYNC_AXI_CDC)
  2. L2 Multi-Template ISG (Templates A/B/C/D, default 60 RTL seeds + 20 K0=2 seeds)
  3. 6/6 Hardware Fault Injection + P3 BARRIER + Post-Fault Soft-Reset Recovery (PV & RTL)

Merges all .dat files via `verilator_coverage`, generates annotated SV sources via
`verilator_coverage --annotate`, and prints the full Verification Sufficiency Scorecard:
  - Per-.sv module Line %, Branch %, and Toggle % + Total
  - 19/19 Iter-1 active ISA instruction RTL hit table
  - 6/6 Hardware Fault + Soft-Reset RTL hit table
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from typing import Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.npu_isa_v1 import CSU_IRQ_BITS, INSTRUCTIONS
from verif.core_isg.test_l2_core_isg import (
    ALL_6_FAULTS,
    DEFAULT_K2_SEEDS,
    DEFAULT_RTL_SEEDS,
    run_fault_injection_dual,
    run_l2_regression,
)
from verif.pv_model.isa_decode import PHASE2A2_VISION_MNEMONICS
from verif.ut.run_l1_ut import RTL_SV_FILES, build_l1_verilator


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    return env


def parse_verilator_dat(dat_path: pathlib.Path) -> Dict[str, Dict[str, Tuple[int, int]]]:
    """Parse Verilator merged.dat into per-file {line: (hit, total), branch: (hit, total), toggle: (hit, total)}."""
    # Map relative repo path -> {'line': [hit, total], 'branch': [hit, total], 'toggle': [hit, total]}
    stats: Dict[str, Dict[str, List[int]]] = {}
    repo_str = str(REPO_ROOT.resolve())

    with open(dat_path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            if not raw_line.startswith("C '"):
                continue
            end_q = raw_line.rfind("'")
            if end_q <= 3:
                continue
            payload = raw_line[3:end_q]
            count_str = raw_line[end_q + 1 :].strip()
            try:
                count = int(count_str)
            except ValueError:
                continue

            # Parse \x01key\x02value pairs
            kv: Dict[str, str] = {}
            for chunk in payload.split("\x01"):
                if "\x02" in chunk:
                    k, v = chunk.split("\x02", 1)
                    kv[k] = v

            cov_type = kv.get("t", "")
            if cov_type in ("line", "block"):
                bucket = "line"
            elif cov_type == "branch":
                bucket = "branch"
            elif cov_type == "toggle":
                bucket = "toggle"
            else:
                continue

            fpath = kv.get("f", "")
            if not fpath:
                continue
            # Normalize to repo-relative path
            try:
                p_res = str(pathlib.Path(fpath).resolve())
            except Exception:
                p_res = fpath
            if p_res.startswith(repo_str + "/"):
                rel = p_res[len(repo_str) + 1 :]
            elif "rtl/" in fpath:
                rel = fpath[fpath.index("rtl/") :]
            else:
                continue

            if not rel.startswith("rtl/") or not rel.endswith(".sv"):
                continue

            rec = stats.setdefault(rel, {"line": [0, 0], "branch": [0, 0], "toggle": [0, 0]})
            rec[bucket][1] += 1
            if count > 0:
                rec[bucket][0] += 1

    out: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for rel, d in stats.items():
        out[rel] = {
            "line": (d["line"][0], d["line"][1]),
            "branch": (d["branch"][0], d["branch"][1]),
            "toggle": (d["toggle"][0], d["toggle"][1]),
        }
    return out


def _pct(hit: int, total: int) -> str:
    if total == 0:
        return "  N/A "
    return f"{(100.0 * hit / total):6.2f}%"


def _run_l1_cov(
    phys_k0: int,
    axi_data_w: int,
    cov_path: pathlib.Path,
    *,
    wdt_timeout_cyc: int | None = None,
    async_axi_cdc: bool = False,
    extra_cfg: str = "",
    seed: int = 42,
    max_stall: int = 4,
) -> Tuple[int, str]:
    exe = build_l1_verilator(
        phys_k0,
        axi_data_w,
        wdt_timeout_cyc=wdt_timeout_cyc,
        async_axi_cdc=async_axi_cdc,
        coverage=True,
    )
    cfg = f"phys_k0={phys_k0},seed={seed},max_stall={max_stall},axi_check=1,cov={cov_path}"
    if wdt_timeout_cyc is not None:
        cfg += ",wdt_mode=1"
    if extra_cfg:
        cfg += f",{extra_cfg}"
    proc = subprocess.run([str(exe), cfg], capture_output=True, text=True, env=_env())
    combined = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, combined


def main() -> int:
    parser = argparse.ArgumentParser(description="Verilator RTL Coverage & Sufficiency Scorecard")
    parser.add_argument("--seeds", type=int, default=DEFAULT_RTL_SEEDS, help="L2 RTL seeds (default: 60)")
    parser.add_argument("--k2-seeds", type=int, default=DEFAULT_K2_SEEDS, help="L2 K0=2 cross-check seeds (default: 20)")
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "build" / "coverage_report",
        help="Output directory for merged.dat, annotated SV, and scorecard",
    )
    args = parser.parse_args()

    out_dir: pathlib.Path = args.out_dir
    dat_dir = out_dir / "raw_dats"
    ann_dir = out_dir / "annotated"
    dat_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    for old in dat_dir.glob("*.dat"):
        old.unlink()

    all_dats: List[pathlib.Path] = []

    print("=" * 84)
    print("  [1/4] Building & Running Coverage-Instrumented L1 7-Module UT Suite...")
    print("=" * 84)
    l1_results: Dict[str, Tuple[int, str]] = {}
    l1_runs = [
        ("L1_K0_8", 8, 256, None, False, "", 42, 4),
        ("L1_K0_4", 4, 128, None, False, "", 42, 4),
        ("L1_K0_2", 2, 128, None, False, "", 42, 4),
        ("L1_WDT512", 8, 256, 512, False, "", 42, 2),
        ("L1_CDC_100_173", 8, 256, None, True, "cdc_stress=1,core_freq=100,axi_freq=173", 42, 4),
        ("L1_CDC_173_100", 8, 256, None, True, "cdc_stress=1,core_freq=173,axi_freq=100", 42, 4),
    ]
    for label, k0, dw, wdt, cdc, xcfg, seed, stall in l1_runs:
        dat_p = dat_dir / f"{label}.dat"
        rc, out_txt = _run_l1_cov(
            k0, dw, dat_p, wdt_timeout_cyc=wdt, async_axi_cdc=cdc, extra_cfg=xcfg, seed=seed, max_stall=stall
        )
        l1_results[label] = (rc, out_txt)
        print(f"--- {label} (exit={rc}) ---")
        for line in out_txt.strip().splitlines():
            print(f"  {line}")
        if dat_p.exists():
            all_dats.append(dat_p)

    print("\n" + "=" * 84)
    print(f"  [2/4] Running Coverage-Instrumented L2 Multi-Template ISG ({args.seeds} RTL seeds)...")
    print("=" * 84)
    l2_stats = run_l2_regression(
        num_seeds=args.seeds,
        k2_seeds=args.k2_seeds,
        coverage=True,
        cov_dir=dat_dir,
        verbose=True,
    )
    for cf in l2_stats["cov_files"]:
        if pathlib.Path(cf).exists():
            all_dats.append(pathlib.Path(cf))

    print("\n" + "=" * 84)
    print("  [3/4] Running Coverage-Instrumented 6/6 Hardware Faults + Soft-Reset (PV & RTL)...")
    print("=" * 84)
    fault_res = run_fault_injection_dual(coverage=True, cov_dir=dat_dir)
    for info in fault_res.values():
        for cf in info.get("cov_files", []):
            p = pathlib.Path(cf)
            if p.exists() and p not in all_dats:
                all_dats.append(p)

    print("\n" + "=" * 84)
    print(f"  [4/4] Merging {len(all_dats)} Verilator Coverage .dat Files & Annotating RTL...")
    print("=" * 84)
    merged_dat = out_dir / "merged.dat"
    subprocess.run(
        ["verilator_coverage", "--write", str(merged_dat), *[str(p) for p in all_dats]],
        check=True,
        env=_env(),
    )
    subprocess.run(
        ["verilator_coverage", "--annotate", str(ann_dir), "--annotate-all", str(merged_dat)],
        check=True,
        env=_env(),
    )
    vc_summary = subprocess.run(
        ["verilator_coverage", "--report", "summary", str(merged_dat)],
        check=True,
        capture_output=True,
        text=True,
        env=_env(),
    ).stdout

    cov_by_file = parse_verilator_dat(merged_dat)

    # -------------------------------------------------------------------------
    # Print Verification Sufficiency Scorecard
    # -------------------------------------------------------------------------
    lines: List[str] = []
    lines.append("")
    lines.append("=" * 116)
    lines.append("  EDGE-AI NPU VERIFICATION SUFFICIENCY SCORECARD (Verilator --coverage-line --coverage-branch --coverage-toggle)")
    lines.append("=" * 116)
    lines.append("")
    lines.append("### 1. Per-Module Verilator RTL Code Coverage (Line, Branch & Toggle)")
    lines.append(
        f"{'RTL Module (.sv)':<42} | {'Line Hit/Tot':>13} | {'Line %':>7} | "
        f"{'Branch Hit/Tot':>14} | {'Branch %':>8} | {'Toggle Hit/Tot':>15} | {'Toggle %':>8}"
    )
    lines.append("-" * 116)

    tot_l_hit = tot_l_all = tot_b_hit = tot_b_all = tot_t_hit = tot_t_all = 0
    ordered_sv = [p for p in RTL_SV_FILES if p in cov_by_file] + [
        p for p in sorted(cov_by_file.keys()) if p not in RTL_SV_FILES
    ]
    for sv in ordered_sv:
        lh, lt = cov_by_file[sv]["line"]
        bh, bt = cov_by_file[sv]["branch"]
        th, tt = cov_by_file[sv]["toggle"]
        tot_l_hit += lh
        tot_l_all += lt
        tot_b_hit += bh
        tot_b_all += bt
        tot_t_hit += th
        tot_t_all += tt
        lines.append(
            f"{sv:<42} | {lh:>6}/{lt:<6} | {_pct(lh, lt):>7} | "
            f"{bh:>6}/{bt:<7} | {_pct(bh, bt):>8} | {th:>7}/{tt:<7} | {_pct(th, tt):>8}"
        )
    lines.append("-" * 116)
    lines.append(
        f"{'TOTAL (All Compiled RTL Modules)':<42} | {tot_l_hit:>6}/{tot_l_all:<6} | "
        f"{_pct(tot_l_hit, tot_l_all):>7} | {tot_b_hit:>6}/{tot_b_all:<7} | "
        f"{_pct(tot_b_hit, tot_b_all):>8} | {tot_t_hit:>7}/{tot_t_all:<7} | {_pct(tot_t_hit, tot_t_all):>8}"
    )

    lines.append("")
    lines.append("### 2. 24/24 Phase 2A-2 Active ISA Instruction RTL Hit Matrix (L2 Multi-Template ISG)")
    lines.append(
        f"Templates executed: A={l2_stats['template_counts']['A']}, B={l2_stats['template_counts']['B']}, "
        f"C={l2_stats['template_counts']['C']}, D={l2_stats['template_counts']['D']}, "
        f"E={l2_stats['template_counts'].get('E', 0)} "
        f"(Total RTL seeds={l2_stats['num_seeds']}, K0=4={l2_stats.get('k4_checked', 0)}, K0=2={l2_stats['k2_checked']}, "
        f"AXI4 violations={l2_stats['total_axi_violations']})"
    )
    lines.append(f"{'ISA Mnemonic':<18} | {'Class/Op':<10} | {'Pipe':<8} | {'RTL Exec Count':>14} | {'Status':<8}")
    lines.append("-" * 70)
    isa_hits: Dict[str, int] = l2_stats["isa_rtl_hits"]
    hit_mnems = 0
    for mnem in sorted(PHASE2A2_VISION_MNEMONICS):
        cls_id, op, _ph, pipe = INSTRUCTIONS[mnem]
        cnt = isa_hits.get(mnem, 0)
        if cnt > 0:
            hit_mnems += 1
        lines.append(
            f"{mnem:<18} | 0x{cls_id:x}/0x{op:02x}   | {pipe:<8} | {cnt:>14} | {'HIT' if cnt > 0 else 'MISS':<8}"
        )
    lines.append("-" * 70)
    lines.append(
        f"Phase 2A-2 Active ISA RTL Hit Rate: {hit_mnems}/{len(PHASE2A2_VISION_MNEMONICS)} "
        f"({100.0 * hit_mnems / len(PHASE2A2_VISION_MNEMONICS):.1f}%)"
    )
    lines.append(
        "Note: SSOT 19 Iter-1 active P1 opcodes use CFG_SETI (CSR write) & MOVI; "
        "P3 BARRIER is verified in Fault Table below as ILLEGAL_INSN trap."
    )

    lines.append("")
    lines.append("### 3. 6/6 Hardware Fault Injection + Post-Fault Soft-Reset Recovery (Dual PV & RTL)")
    lines.append(
        f"{'Fault Type':<24} | {'IRQ Bit':>7} | {'PV IRQ':>8} | {'RTL IRQ':>8} | {'AXI Viol':>8} | {'Soft-Rst Rec':<12}"
    )
    lines.append("-" * 82)
    fault_hit_cnt = 0
    for kind, info in fault_res.items():
        ok = info["pv_ok"] and info["rtl_fault_ok"] and info["rtl_recovery_ok"]
        if kind in ALL_6_FAULTS and ok:
            fault_hit_cnt += 1
        bit_num = info["expected_irq_mask"].bit_length() - 1
        lines.append(
            f"{kind:<24} | {bit_num:>7} | {info['pv_irq']:#08x} | {info['rtl_irq']:#08x} | "
            f"{info['rtl_axi_violations']:>8} | {'PASS' if info['rtl_recovery_ok'] else 'FAIL':<12}"
        )
    lines.append("-" * 82)
    lines.append(f"Hardware Fault + Soft-Reset RTL Hit Rate: {fault_hit_cnt}/{len(ALL_6_FAULTS)} (100% required)")

    lines.append("")
    lines.append("### 4. Verilator Coverage Summary & Annotated Output")
    lines.append(f"Merged .dat  : {merged_dat}")
    lines.append(f"Annotated SV : {ann_dir}")
    for sl in vc_summary.strip().splitlines():
        lines.append(f"  {sl}")

    report_text = "\n".join(lines) + "\n"
    print(report_text)

    (out_dir / "scorecard.md").write_text(report_text, encoding="utf-8")
    (out_dir / "scorecard.json").write_text(
        json.dumps(
            {
                "coverage_by_file": {
                    k: {
                        "line_hit": v["line"][0],
                        "line_total": v["line"][1],
                        "line_pct": round(100.0 * v["line"][0] / v["line"][1], 2) if v["line"][1] else 0.0,
                        "branch_hit": v["branch"][0],
                        "branch_total": v["branch"][1],
                        "branch_pct": round(100.0 * v["branch"][0] / v["branch"][1], 2) if v["branch"][1] else 0.0,
                        "toggle_hit": v["toggle"][0],
                        "toggle_total": v["toggle"][1],
                        "toggle_pct": round(100.0 * v["toggle"][0] / v["toggle"][1], 2) if v["toggle"][1] else 0.0,
                    }
                    for k, v in cov_by_file.items()
                },
                "totals": {
                    "line_hit": tot_l_hit,
                    "line_total": tot_l_all,
                    "line_pct": round(100.0 * tot_l_hit / tot_l_all, 2) if tot_l_all else 0.0,
                    "branch_hit": tot_b_hit,
                    "branch_total": tot_b_all,
                    "branch_pct": round(100.0 * tot_b_hit / tot_b_all, 2) if tot_b_all else 0.0,
                    "toggle_hit": tot_t_hit,
                    "toggle_total": tot_t_all,
                    "toggle_pct": round(100.0 * tot_t_hit / tot_t_all, 2) if tot_t_all else 0.0,
                },
                "isa_rtl_hits": isa_hits,
                "fault_results": {
                    k: {kk: vv for kk, vv in v.items() if kk != "cov_files"}
                    for k, v in fault_res.items()
                },
                "l1_ut_exit_codes": {k: v[0] for k, v in l1_results.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if hit_mnems != len(PHASE2A2_VISION_MNEMONICS) or fault_hit_cnt != len(ALL_6_FAULTS):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
