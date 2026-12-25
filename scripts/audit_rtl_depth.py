#!/usr/bin/env python3
"""Offline RTL Physical Implementability Gate via Yosys (ltp depth, 0 Latch, 0 Replacing memory).

Catches single-cycle combinational multiplier-reduction trees and accidental FF-array explosions
locally on Mac/CI before Vivado/DC runs.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RTL_SOURCES = [
    "rtl/common/npu_p1_pkg.sv",
    "rtl/global_csu/global_csu.sv",
    "rtl/core_frontend/scalar_rf_256x32.sv",
    "rtl/core_frontend/core_frontend.sv",
    "rtl/l1_xbar/sp_sram_512x256.sv",
    "rtl/l1_xbar/l1_xbar.sv",
    "rtl/tma/axi4_4kb_splitter.sv",
    "rtl/tma/tma_top.sv",
    "rtl/mxu/acc_dual_bank_32kb.sv",
    "rtl/mxu/ibuf_a_diag_8x256b.sv",
    "rtl/mxu/mxu_top.sv",
    "rtl/ppu/ppu_top.sv",
    "rtl/vector/vector_top.sv",
    "rtl/soc_top/async_fifo_gray.sv",
    "rtl/soc_top/npu_top.sv",
]

# Default Yosys pre-ABC gate-level longest topological path (ltp) ceilings.
# Note: Yosys techmap expands multi-bit adders/muxes into ripple-carry 1-bit gates, so
# a clean pipelined 32-bit adder/mux stage measures ~40-90 Yosys techmap levels, whereas
# an unpipelined 8x8 mult + reduction tree + 32-bit acc exceeds 160+ levels.
DEFAULT_LTP_LIMITS: dict[str, int] = {
    "mac_pe": 75,       # 3-stage DSP/ASIC MAC leaf (K0=2: 37, K0=8: 62)
    "mxu_top": 90,      # Pipelined MXU top (pre-refactor unpipelined was 119 -> blocked!)
    "ppu_top": 180,     # Iter-2A OPT-I2-02 will tighten to <= 90
    "vector_top": 180,  # Iter-2A OPT-I2-05 will tighten to <= 90
    "core_frontend": 120,
    "tma_top": 120,
    "l1_xbar": 100,
    "global_csu": 90,
    "npu_top": 180,
}

# Strictly allowlisted small register-array basenames intentionally implemented as FFs/LUTRAM
# (explicitly budgeted in LLD). ANY Replacing memory outside this allowlist — including
# bank_mem (256 KB L1), inst_mem (4 KB), acc_mem (32 KB), rf_mem (1 KB), lut_mem (4 KB) —
# immediately FAILS the gate.
ALLOWED_SMALL_REG_ARRAYS: frozenset[str] = frozenset({
    "ibuf_b_buf",
    "ibuf_b_vld",
    "aux_reg",
    "ibuf_a_lines",
    "bias_buf",
    "scale_buf",
    "zp_buf",
    "fifo_mem",
    "mem",
})


def discover_sources() -> list[str]:
    srcs: list[str] = []
    for rel in RTL_SOURCES:
        if (ROOT / rel).exists():
            srcs.append(rel)
    for extra in sorted((ROOT / "rtl").rglob("*.sv")):
        rel = extra.relative_to(ROOT).as_posix()
        if rel.startswith(("rtl/include/", "rtl/docs/")) or rel in srcs:
            continue
        if rel.endswith(("_tb.sv", "_sim.sv")):
            continue
        if rel.startswith("rtl/mxu/") and "rtl/mxu/mxu_top.sv" in srcs:
            srcs.insert(srcs.index("rtl/mxu/mxu_top.sv"), rel)
        elif rel.startswith("rtl/common/") and "rtl/common/npu_p1_pkg.sv" in srcs:
            srcs.insert(srcs.index("rtl/common/npu_p1_pkg.sv") + 1, rel)
        else:
            srcs.append(rel)
    return srcs


def run_module_audit(
    yosys_bin: str,
    top: str,
    sources: list[str],
    phys_k0: int,
    max_ltp: int | None,
    report_only: bool,
) -> tuple[bool, str]:
    read_cmds = " ".join(f"read_verilog -sv -Irtl/include -Irtl/common {s};" for s in sources)
    param_cmd = f"chparam -set PHYS_K0 {phys_k0} {top};" if top in ("mxu_top", "npu_top", "mac_pe") else ""
    script = (
        f"{read_cmds} "
        f"{param_cmd} "
        f"hierarchy -check -top {top}; "
        "flatten; proc; opt_expr; opt_clean; memory -nomap; opt; "
        "techmap; opt_clean; "
        "ltp -noff; stat"
    )
    proc = subprocess.run(
        [yosys_bin, "-p", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        return False, f"FAIL {top:16s} Yosys error:\n{combined[-1200:]}"

    replacing_all = re.findall(r"Replacing memory (\\?\S+) in module .* with list of registers", combined)
    sram_macros_exploded: list[str] = []
    for raw_name in replacing_all:
        basename = raw_name.lstrip("\\").split(".")[-1]
        if basename not in ALLOWED_SMALL_REG_ARRAYS:
            sram_macros_exploded.append(raw_name)
    # Check final post-opt stat section for real latch cells ($dlatch / $_DLATCH_*),
    # avoiding false positives from pre-opt proc_dff logs that opt_clean folds away.
    stat_idx = combined.rfind("Printing statistics.")
    stat_section = combined[stat_idx:] if stat_idx >= 0 else combined
    latches = re.findall(r"(?:\$_DLATCH_[A-Z0-9_]*|\$dlatch\b)", stat_section)
    ltp_match = re.search(rf"Longest topological path in {re.escape(top)}\s+\(length=(\d+)\):", combined)
    if not ltp_match:
        ltp_match = re.search(r"Longest topological path in .*?\(length=(\d+)\):", combined)
    ltp_len = int(ltp_match.group(1)) if ltp_match else -1

    limit = max_ltp if max_ltp is not None else DEFAULT_LTP_LIMITS.get(top)
    ok = True
    notes: list[str] = [f"ltp={ltp_len}" + (f"/{limit}" if limit else "")]
    if replacing_all:
        notes.append(f"reg_arrays={len(replacing_all)}")
    if sram_macros_exploded:
        ok = False
        notes.append(f"SRAM_EXPLODED={sram_macros_exploded}")
    if latches:
        ok = False
        notes.append(f"Latches={len(latches)}")
    if ltp_len < 0:
        ok = False
        notes.append("LTP_PARSE_FAILED")
    elif limit is not None and ltp_len > limit:
        ok = False
        notes.append(f"EXCEEDS_MAX_LTP({limit})")

    if report_only:
        status = "INFO" if ok else "WARN"
        return True, f"{status:4s} {top:16s} (PHYS_K0={phys_k0}): " + ", ".join(notes)
    status = "PASS" if ok else "FAIL"
    return ok, f"{status:4s} {top:16s} (PHYS_K0={phys_k0}): " + ", ".join(notes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Yosys RTL physical depth & synthesis sanity gate.")
    parser.add_argument("--top", type=str, default="mxu_top", help="Top module to audit (default: mxu_top; or 'all').")
    parser.add_argument("--phys-k0", type=int, default=2, help="PHYS_K0 parameter (default: 2 for fast local CI).")
    parser.add_argument("--max-ltp", type=int, default=None, help="Override max ltp depth limit.")
    parser.add_argument("--report-only", action="store_true", help="Report ltp without failing exit code.")
    parser.add_argument("--strict", action="store_true", help="Fail if yosys binary is missing.")
    args = parser.parse_args()

    yosys_bin = shutil.which("yosys") or ("/opt/homebrew/bin/yosys" if Path("/opt/homebrew/bin/yosys").exists() else None)
    if not yosys_bin:
        print("FAIL audit_rtl_depth: yosys not found on PATH." if args.strict else "SKIP audit_rtl_depth: yosys not found on PATH.")
        return 1 if args.strict else 0

    sources = discover_sources()
    if args.top == "all":
        candidates = [
            "mac_pe",
            "mxu_top",
            "ppu_top",
            "vector_top",
            "core_frontend",
            "tma_top",
            "l1_xbar",
            "global_csu",
            "npu_top",
        ]
        targets = [t for t in candidates if any(f"/{t}.sv" in s for s in sources)]
    else:
        targets = [args.top]

    all_ok = True
    for top in targets:
        ok, msg = run_module_audit(yosys_bin, top, sources, args.phys_k0, args.max_ltp, args.report_only)
        print(msg)
        all_ok = all_ok and ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
