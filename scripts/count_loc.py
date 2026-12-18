#!/usr/bin/env python3
"""Count effective Lines of Code (LOC) and Design Doc lines per NPU project module."""
from __future__ import annotations

import pathlib
from collections import defaultdict
from typing import Dict, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]

CODE_EXTS = {".py", ".sv", ".svh", ".v", ".c", ".cc", ".cpp", ".h", ".hpp", ".xdc", ".dts", ".tcl", ".jsonc"}
DOC_EXTS = {".md"}

MODULE_RULES = [
    ("1. Arch & SSOT (arch/)", ("arch/",)),
    ("2. Chip RTL (rtl/)", ("rtl/",)),
    ("3. FPGA Bring-up (fpga/)", ("fpga/",)),
    ("4. NPU Kernels (sw/kernels/)", ("sw/kernels/",)),
    ("5. Compiler IR (sw/compiler/ir/)", ("sw/compiler/ir/",)),
    ("6. Compiler Frontend/Midend", ("sw/compiler/frontend/", "sw/compiler/midend/")),
    ("7. Compiler Backend, CLI & LLD", ("sw/compiler/backend/", "sw/compiler/cli.py", "sw/compiler/isa_spec.py", "sw/compiler/docs/")),
    ("8. Host Runtime & HAL (sw/runtime/)", ("sw/runtime/",)),
    ("9. PV Model (verif/pv_model/)", ("verif/pv_model/",)),
    ("10. CA Model (verif/ca_model/)", ("verif/ca_model/",)),
    ("11. HW DV & Verilator SimBackend", ("verif/ut/", "verif/core_isg/", "verif/sim_backend/")),
    ("12. Kernel/Compiler/E2E QA & Verif LLD", ("verif/kernel_qa/", "verif/compiler_qa/", "verif/e2e/", "verif/docs/")),
    ("13. Tooling & CI (scripts/)", ("scripts/",)),
    ("14. Master Docs & Playbooks (docs/, agents/)", ("docs/", "agents/")),
]


def _classify(rel: str) -> str:
    for label, prefixes in MODULE_RULES:
        if any(rel == p or rel.startswith(p) for p in prefixes):
            return label
    return "Other"


def _effective_lines(path: pathlib.Path) -> int:
    count = 0
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            continue
        if path.suffix in {".py", ".tcl", ".xdc"} and s.startswith("#"):
            continue
        if path.suffix in {".sv", ".svh", ".v", ".c", ".cc", ".cpp", ".h", ".hpp", ".dts", ".jsonc"} and s.startswith("//"):
            continue
        count += 1
    return count


def collect_stats() -> Dict[str, Tuple[int, int, int, int]]:
    """Return {module: (code_files, code_loc, doc_files, doc_lines)}."""
    stats: Dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if (
            rel.startswith(("archive/", "build/", ".git/", ".venv/", "venv/", "node_modules/", "__pycache__/"))
            or "/__pycache__/" in rel
            or "/.venv/" in rel
        ):
            continue
        if p.suffix in CODE_EXTS:
            mod = _classify(rel)
            stats[mod][0] += 1
            stats[mod][1] += _effective_lines(p)
        elif p.suffix in DOC_EXTS:
            mod = _classify(rel)
            stats[mod][2] += 1
            stats[mod][3] += _effective_lines(p)
    return {k: (v[0], v[1], v[2], v[3]) for k, v in stats.items()}


def main() -> int:
    stats = collect_stats()
    print("| 模块 | 代码文件数 | 有效代码行 (LOC) | 文档文件数 | 有效文档行 |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    tot_cf = tot_cl = tot_df = tot_dl = 0
    for label, _ in MODULE_RULES:
        cf, cl, df, dl = stats.get(label, (0, 0, 0, 0))
        if cf == 0 and df == 0:
            continue
        tot_cf += cf
        tot_cl += cl
        tot_df += df
        tot_dl += dl
        print(f"| {label} | {cf} | {cl} | {df} | {dl} |")
    if "Other" in stats:
        cf, cl, df, dl = stats["Other"]
        tot_cf += cf
        tot_cl += cl
        tot_df += df
        tot_dl += dl
        print(f"| Other | {cf} | {cl} | {df} | {dl} |")
    print(f"| **合计** | **{tot_cf}** | **{tot_cl}** | **{tot_df}** | **{tot_dl}** |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
