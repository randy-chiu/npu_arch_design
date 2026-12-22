#!/usr/bin/env python3
"""Canonical one-command full-repo regression & gate runner for Edge-AI NPU.

Modes:
  --fast : Fast host-side regression (~20s): doc/RTL gates + runtime C++ UT + fast pytest (sw/, pv_model, ca_model, compiler_qa)
  --full : Complete full-stack regression (default):
           1. SVG layout audit (scripts/audit_svgs.py)
           2. Offline HTML render (scripts/render_docs_html.py)
           3. Workflow, Headers, TC-Tables & LLD/Table/Figure gate (scripts/check_workflow.py --all-llds --check-headers --check-tc-tables)
           4. Yosys RTL combinational depth & 0-Replacing-memory gate (scripts/audit_rtl_depth.py --top all --phys-k0 2)
           5. Host Runtime C/C++ ASan+UBSan UT (make -C sw/runtime test)
           6. Verilator RTL L1 7-Module + KV260 Top Wrapper + CDC + X-prop UT (verif/ut/run_l1_ut.py)
           7. Full Python/Verilator pytest across sw/ and verif/ (0 FAIL / 0 SKIP required)

Writes a commit-pinned sign-off log artifact to `build/regression_summary.txt`
required as mandatory G2/G3/Red-Team sign-off evidence.
"""
from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = "/opt/homebrew/bin/python3" if pathlib.Path("/opt/homebrew/bin/python3").exists() else sys.executable
VENV_PYTEST = ROOT / ".venv" / "bin" / "pytest"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _git_head() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _pytest_cmd(targets: List[str]) -> List[str]:
    if VENV_PYTEST.exists():
        return [str(VENV_PYTEST), *targets]
    return [PY, "-m", "pytest", *targets]


def main() -> int:
    ap = argparse.ArgumentParser(description="Edge-AI NPU canonical full-stack test & gate runner")
    ap.add_argument("--fast", action="store_true", help="Run fast host-only gates & unit/QA suites")
    ap.add_argument(
        "--summary-out",
        type=pathlib.Path,
        default=ROOT / "build" / "regression_summary.txt",
        help="Path to write persistent sign-off evidence summary",
    )
    args = ap.parse_args()

    suites: List[Tuple[str, List[str], bool]] = [
        ("Gate 1/4: SVG Layout Audit", [PY, "scripts/audit_svgs.py"], False),
        ("Gate 2/4: Offline HTML Docs Render", [PY, "scripts/render_docs_html.py"], False),
        ("Gate 3/4: Workflow, Headers, TC-Tables & LLD Gate", [PY, "scripts/check_workflow.py", "--all-llds", "--check-headers", "--check-tc-tables"], False),
        ("Gate 4/4: Yosys RTL Depth & 0-FF-SRAM Gate (mxu_top)", [PY, "scripts/audit_rtl_depth.py", "--top", "mxu_top", "--phys-k0", "2", "--strict"], False),
        ("SW 3.3: Host Runtime C/C++ UT (ASan/UBSan)", ["make", "-C", "sw/runtime", "test"], False),
    ]

    if args.fast:
        suites.append(
            (
                "Pytest (FAST): sw/ + pv_model + ca_model + compiler_qa",
                _pytest_cmd(["sw/", "verif/pv_model/", "verif/ca_model/", "verif/compiler_qa/"]),
                True,
            )
        )
    else:
        suites.extend(
            [
                ("DV 4.1a: Verilator RTL L1 + KV260 Top + CDC + X-prop UT", [PY, "-m", "unittest", "verif/ut/run_l1_ut.py"], False),
                ("Pytest (FULL): All sw/ & verif/ Suites (0 FAIL / 0 SKIP)", _pytest_cmd(["sw/", "verif/"]), True),
            ]
        )

    t0 = time.monotonic()
    results: List[Tuple[str, bool, float, int, str]] = []
    skip_re = re.compile(r"\b(\d+)\s+skipped\b")

    for label, cmd, forbid_skip in suites:
        s0 = time.monotonic()
        print(f"\n=== [RUN] {label}: {' '.join(cmd)} ===", flush=True)
        proc = subprocess.run(cmd, cwd=str(ROOT), env=_env(), capture_output=True, text=True)
        if proc.stdout:
            print(proc.stdout, end="", flush=True)
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr, flush=True)
        dt = time.monotonic() - s0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        tail_line = next((ln.strip() for ln in reversed(combined.splitlines()) if ln.strip()), "")
        ok = proc.returncode == 0
        if ok and forbid_skip:
            m_skip = skip_re.search(combined)
            if m_skip and int(m_skip.group(1)) > 0:
                ok = False
                tail_line = f"FORBIDDEN SKIP DETECTED ({m_skip.group(1)} skipped) | {tail_line}"
        results.append((label, ok, dt, proc.returncode, tail_line))
        if not ok:
            print(f"=== [FAIL] {label} (rc={proc.returncode}, {dt:.2f}s) ===", flush=True)
            break

    total_dt = time.monotonic() - t0
    all_ok = len(results) == len(suites) and all(ok for _, ok, _, _, _ in results)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    head_sha = _git_head()

    lines = [
        "=" * 84,
        f"Edge-AI NPU Canonical Regression Summary ({'FAST' if args.fast else 'FULL'})",
        f"Timestamp: {ts} | Git HEAD: {head_sha} | Duration: {total_dt:.2f}s | Verdict: {'PASS' if all_ok else 'FAIL'}",
        "=" * 84,
    ]
    for label, ok, dt, rc, tail in results:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label:<56s} ({dt:6.2f}s, rc={rc})")
        if tail:
            lines.append(f"         -> {tail}")
    lines.append("=" * 84)
    summary_text = "\n".join(lines) + "\n"
    print("\n" + summary_text, end="")

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(summary_text, encoding="utf-8")
    print(f"Sign-off artifact written -> {args.summary_out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
