#!/usr/bin/env python3
"""Gen-1 4T (PHYS_K0=8) & 2-lane (PHYS_K0=2) Yosys ASIC PPA Synthesis & Audit Script.

Maintainer: 2.2 SoC Integration & ASIC PPA Engineer
Design-Doc: rtl/docs/2.2_soc_integration_ppa_lld.md (§4.3, §4.4)

Runs hierarchical Yosys synthesis (`proc; opt; memory -nomap; opt; techmap; opt; check; stat`)
and same-basis (`memory_map mxu_top` to expand only async multi-port read arrays inside mxu_top
while preserving all true synchronous $mem_v2 macros including ibuf_a_diag_8x256b) for both
ASYNC_AXI_CDC=0 and ASYNC_AXI_CDC=1.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Explicit ordered RTL synthesis filelist:
# ibuf_a_diag_8x256b.sv is explicitly placed immediately after acc_dual_bank_32kb.sv and before mxu_top.sv.
RTL_SOURCES: list[str] = [
    "rtl/common/npu_p1_pkg.sv",
    "rtl/global_csu/global_csu.sv",
    "rtl/core_frontend/scalar_rf_256x32.sv",
    "rtl/core_frontend/core_frontend.sv",
    "rtl/l1_xbar/sp_sram_512x256.sv",
    "rtl/l1_xbar/l1_xbar.sv",
    "rtl/tma/axi4_4kb_splitter.sv",
    "rtl/tma/tma_top.sv",
    "rtl/mxu/mac_pe.sv",
    "rtl/mxu/acc_dual_bank_32kb.sv",
    "rtl/mxu/ibuf_a_diag_8x256b.sv",
    "rtl/mxu/mxu_top.sv",
    "rtl/ppu/ppu_top.sv",
    "rtl/vector/lut_sram_4kb.sv",
    "rtl/vector/vector_top.sv",
    "rtl/soc_top/async_fifo_gray.sv",
    "rtl/soc_top/npu_top.sv",
]

# Same-basis NAND2 kGE estimation model (12nm/28nm CMOS, excluding Foundry SRAM macros / CTS / routing):
# 1 DFF ~= 5.5 GE; combinational generic techmap cells compressed by ~0.45x (0.40x-0.50x) via FA1D/AOI/OAI.
DFF_GE = 5.5
COMB_TECHMAP_GE = 0.45


def parse_yosys_stats(output: str) -> dict:
    """Parse hierarchical Yosys `stat` output, `check` results, latches, and memory replacements."""
    stat_idx = output.rfind("Printing statistics.")
    stat_text = output[stat_idx:] if stat_idx >= 0 else output

    replacing = re.findall(
        r"Replacing memory (\\?\S+) in module (\S+) with list of registers",
        output,
    )
    check_match = re.search(r"Found and reported (\d+) problems\.", output)
    check_problems = int(check_match.group(1)) if check_match else -1

    # Split stat_text into per-module blocks and final hierarchy summary
    modules: dict[str, dict] = {}
    current_mod: str | None = None
    in_final_design = False

    for line in stat_text.splitlines():
        m_mod = re.match(r"^=== (?:design hierarchy|(\\?\S+)) ===$", line.strip())
        if m_mod:
            if line.strip() == "=== design hierarchy ===":
                current_mod = "__DESIGN__"
                in_final_design = True
            else:
                current_mod = m_mod.group(1).lstrip("\\")
                in_final_design = False
            modules.setdefault(
                current_mod,
                {
                    "cells": 0,
                    "dff_rst": 0,
                    "dff_norst": 0,
                    "dff_total": 0,
                    "mem_v2": 0,
                    "latches": 0,
                    "comb_cells": 0,
                    "cell_breakdown": {},
                },
            )
            continue

        if current_mod is None:
            continue

        s = line.strip()
        m_num = re.match(r"^(\d+)\s+cells$", s)
        if m_num and not in_final_design:
            modules[current_mod]["cells"] = int(m_num.group(1))
            continue

        # In design hierarchy block, Yosys prints `Number of cells:` or `<N> cells`
        m_num_alt = re.match(r"^Number of cells:\s+(\d+)$", s)
        if m_num_alt:
            modules[current_mod]["cells"] = int(m_num_alt.group(1))
            continue

        m_cell = re.match(r"^(\d+)\s+(\S+)$", s)
        if m_cell:
            cnt = int(m_cell.group(1))
            ctype = m_cell.group(2)
            # Filter out non-cell summary lines (wires, wire bits, ports, memories, etc.)
            if ctype in ("wires", "ports", "memories", "processes", "cells"):
                continue
            modules[current_mod]["cell_breakdown"][ctype] = cnt
            if ctype == "$mem_v2":
                modules[current_mod]["mem_v2"] += cnt
            elif ctype.startswith("$_DLATCH_") or ctype == "$dlatch":
                modules[current_mod]["latches"] += cnt
            elif ctype.startswith("$_DFF") or ctype.startswith("$_SDFF") or ctype.startswith("$dff"):
                modules[current_mod]["dff_total"] += cnt
                if "PN" in ctype or "PP0" in ctype or "PP1" in ctype or "SDFF" in ctype:
                    # Distinguish reset vs non-reset DFFs:
                    # $_DFFE_PP_, $_DFF_P_ have no reset; $_DFF_PN0_, $_DFFE_PN0P_, $_SDFF_* have reset.
                    if ctype in ("$_DFFE_PP_", "$_DFF_P_", "$_DFFE_PN_", "$_DFF_N_"):
                        modules[current_mod]["dff_norst"] += cnt
                    else:
                        modules[current_mod]["dff_rst"] += cnt
                else:
                    modules[current_mod]["dff_norst"] += cnt

    # Compute combinational cells & kGE estimate per module
    for mod_name, info in modules.items():
        # Only primitive cells (starting with $ or $_, excluding $paramod submodule summaries)
        prim_total = sum(
            cnt
            for ctype, cnt in info["cell_breakdown"].items()
            if ctype.startswith("$") and not ctype.startswith("$paramod")
        )
        if mod_name == "__DESIGN__":
            info["cells"] = prim_total
        elif info["cells"] == 0:
            info["cells"] = prim_total
        comb = max(0, prim_total - info["dff_total"] - info["mem_v2"] - info["latches"])
        info["comb_cells"] = comb
        info["est_kge"] = round((info["dff_total"] * DFF_GE + comb * COMB_TECHMAP_GE) / 1000.0, 2)

    design = modules.get("__DESIGN__", {})
    return {
        "check_problems": check_problems,
        "replacing_memory": [{"mem": m, "module": mod} for m, mod in replacing],
        "design": design,
        "modules": {k: v for k, v in modules.items() if k != "__DESIGN__"},
    }


def run_yosys_case(
    yosys_bin: str,
    phys_k0: int,
    async_cdc: int,
    same_basis_map_mxu: bool,
) -> dict:
    for rel in RTL_SOURCES:
        if not (ROOT / rel).exists():
            raise FileNotFoundError(f"Missing RTL source: {rel}")

    read_cmds = " ".join(f"read_verilog -sv -Irtl/include -Irtl/common {s};" for s in RTL_SOURCES)
    # Same-basis mapping: expand async-read / small queue arrays in parameterized mxu_top,
    # tma_top, and ppu_top into FFs/MUXes while strictly preserving the 36 true synchronous
    # SRAM macros (16x L1 256KB + 2x ACC 32KB + 1x InstBuf 4KB + 1x ScalarRF 1KB
    # + 8x ibuf_a_diag_8x256b 32x128b 4KB + 8x lut_sram_4kb 16x256b 4KB => 301 KB total).
    map_cmd = "memory_map *mxu_top* *tma_top* *ppu_top*;" if same_basis_map_mxu else ""
    script = (
        f"{read_cmds} "
        f"chparam -set PHYS_K0 {phys_k0} -set ASYNC_AXI_CDC {async_cdc} npu_top; "
        "hierarchy -check -top npu_top; "
        "proc; opt; "
        "memory -nomap; "
        f"{map_cmd} "
        "opt; techmap; opt; "
        "check -assert; "
        "stat -top npu_top"
    )
    proc = subprocess.run(
        [yosys_bin, "-p", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(
            f"Yosys failed (K0={phys_k0}, CDC={async_cdc}, map_mxu={same_basis_map_mxu}):\n"
            f"{combined[-2000:]}"
        )

    parsed = parse_yosys_stats(combined)
    parsed["phys_k0"] = phys_k0
    parsed["async_cdc"] = async_cdc
    parsed["same_basis_map_mxu"] = same_basis_map_mxu
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Yosys ASIC PPA synthesis for Gen-1 NPU.")
    parser.add_argument("--phys-k0", type=int, default=8, help="PHYS_K0 parameter (default: 8).")
    parser.add_argument(
        "--cdc",
        type=str,
        default="0,1",
        help="Comma-separated ASYNC_AXI_CDC values to run (default: 0,1).",
    )
    parser.add_argument(
        "--mode",
        choices=("raw", "same-basis", "both"),
        default="both",
        help="Synthesis accounting mode (default: both).",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to dump full JSON results.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail with non-zero exit code if latches > 0, replacing_memory > 0, or check_problems != 0.",
    )
    args = parser.parse_args()

    yosys_bin = shutil.which("yosys") or (
        "/opt/homebrew/bin/yosys" if Path("/opt/homebrew/bin/yosys").exists() else None
    )
    if not yosys_bin:
        print("ERROR: yosys binary not found on PATH.", file=sys.stderr)
        return 1

    cdc_list = [int(x.strip()) for x in args.cdc.split(",") if x.strip()]
    modes = (False,) if args.mode == "raw" else ((True,) if args.mode == "same-basis" else (False, True))
    results: list[dict] = []
    strict_failed = False

    for cdc in cdc_list:
        for map_mxu in modes:
            label = "same-basis(36x$mem_v2, 301KB)" if map_mxu else "raw(memory -nomap)"
            print(f"Running Yosys PPA: PHYS_K0={args.phys_k0}, ASYNC_AXI_CDC={cdc}, {label} ...", flush=True)
            res = run_yosys_case(yosys_bin, args.phys_k0, cdc, map_mxu)
            d = res["design"]
            latches = d.get("latches", 0)
            replacing_cnt = len(res["replacing_memory"])
            check_probs = res["check_problems"]
            print(
                f"  -> cells={d.get('cells', 0):,}, "
                f"dff={d.get('dff_total', 0):,} (rst={d.get('dff_rst', 0):,}, norst={d.get('dff_norst', 0):,}), "
                f"comb={d.get('comb_cells', 0):,}, "
                f"$mem_v2={d.get('mem_v2', 0)}, "
                f"latches={latches}, "
                f"check_problems={check_probs}, "
                f"replacing={replacing_cnt}, "
                f"est_kGE~={d.get('est_kge', 0):.1f}",
                flush=True,
            )
            if args.strict and (latches > 0 or replacing_cnt > 0 or check_probs != 0):
                print(
                    f"  FAIL (--strict): latches={latches}, replacing={replacing_cnt}, check_problems={check_probs}",
                    file=sys.stderr,
                    flush=True,
                )
                strict_failed = True
            results.append(res)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote JSON summary to {out_path}")

    return 1 if strict_failed else 0


if __name__ == "__main__":
    sys.exit(main())
