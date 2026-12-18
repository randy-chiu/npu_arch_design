#!/usr/bin/env python3
"""Unified one-command regression runner for Edge-AI NPU repository.

Modes:
  --fast : Fast host-side regression (~10s): workflow gates + compiler + kernels + runtime C++ UT + PV + CA + compiler QA
  --full : Complete full-stack regression (default): --fast + Verilator RTL L1 7-module UT + L2 4-template ISG + Kernel RTL QA + E2E
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time
from typing import List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = "/opt/homebrew/bin/python3" if pathlib.Path("/opt/homebrew/bin/python3").exists() else sys.executable


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description="Edge-AI NPU unified full-stack test & gate runner")
    ap.add_argument("--fast", action="store_true", help="Run fast host-only gates & unit/QA suites (~10s)")
    args = ap.parse_args()

    suites: List[Tuple[str, List[str]]] = [
        ("Gate 1/3: SVG Layout Audit", [PY, "scripts/audit_svgs.py"]),
        ("Gate 2/3: Offline HTML Docs Render", [PY, "scripts/render_docs_html.py"]),
        ("Gate 3/3: Workflow & HTML Integrity Gate", [PY, "scripts/check_workflow.py"]),
        ("SW 3.1: NPU Micro-Kernels UT", [PY, "-m", "unittest", "discover", "-s", "sw/kernels"]),
        ("SW 3.2: Compiler Whitebox UT", [PY, "-m", "unittest", "discover", "-s", "sw/compiler"]),
        ("SW 3.3: Host Runtime C/C++ UT (ASan/UBSan)", ["make", "-C", "sw/runtime", "test"]),
        ("Verif 4.1a: Bit-Exact PV Model UT", [PY, "-m", "unittest", "discover", "-s", "verif/pv_model"]),
        ("Arch 1.4: Cycle-Accurate CA Model UT", [PY, "-m", "unittest", "discover", "-s", "verif/ca_model"]),
        ("QA 4.3: Compiler QA & 23/23 Negative Gates", [PY, "-m", "unittest", "discover", "-s", "verif/compiler_qa"]),
    ]

    if not args.fast:
        suites.extend(
            [
                ("DV 4.1b: Verilator RTL L1 7-Module UT", [PY, "-m", "unittest", "verif/ut/run_l1_ut.py"]),
                ("DV 4.1c: Verilator RTL L2 4-Template ISG & Faults", [PY, "-m", "unittest", "verif/core_isg/test_l2_core_isg.py"]),
                ("QA 4.2: Independent FP64 & Dual-Folding RTL Kernel QA", [PY, "-m", "unittest", "discover", "-s", "verif/kernel_qa"]),
                ("QA 4.4: Sys & E2E Full-Stack QA", [PY, "-m", "unittest", "discover", "-s", "verif/e2e"]),
            ]
        )

    t0 = time.monotonic()
    results: List[Tuple[str, bool, float]] = []
    for label, cmd in suites:
        s0 = time.monotonic()
        print(f"\n=== [RUN] {label}: {' '.join(cmd)} ===", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), env=_env())
        dt = time.monotonic() - s0
        ok = proc.returncode == 0
        results.append((label, ok, dt))
        if not ok:
            print(f"=== [FAIL] {label} ({dt:.2f}s) ===", flush=True)
            break

    total_dt = time.monotonic() - t0
    print("\n" + "=" * 72)
    print(f"Edge-AI NPU Unified Regression Summary ({'FAST' if args.fast else 'FULL'} · {total_dt:.2f}s)")
    print("=" * 72)
    for label, ok, dt in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<54s} ({dt:6.2f}s)")
    all_ok = len(results) == len(suites) and all(ok for _, ok, _ in results)
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
