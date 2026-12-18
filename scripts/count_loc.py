#!/usr/bin/env python3
"""Count effective Lines of Code (LOC) and Design Doc lines at two abstraction levels:
  1) Directory-level breakdown (per repo directory)
  2) Logical HW / SW / Verification architecture module breakdown + SVG chart export.
"""
from __future__ import annotations

import argparse
import html
import pathlib
from collections import defaultdict
from typing import Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]

CODE_EXTS = {
    ".py", ".sv", ".svh", ".v", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".xdc", ".dts", ".dtsi", ".tcl", ".jsonc", ".sh",
}
DOC_EXTS = {".md"}

# Layer 1: Directory-level rules
DIR_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("1. Arch & SSOT (arch/)", ("arch/",)),
    ("2. Chip RTL (rtl/)", ("rtl/",)),
    ("3. FPGA Bring-up (fpga/)", ("fpga/",)),
    ("4. NPU Kernels (sw/kernels/)", ("sw/kernels/",)),
    ("5. Compiler IR (sw/compiler/ir/)", ("sw/compiler/ir/",)),
    ("6. Compiler Frontend/Midend (sw/compiler/frontend,midend/)", ("sw/compiler/frontend/", "sw/compiler/midend/")),
    ("7. Compiler Backend, CLI, Tests & Docs (sw/compiler/backend,...)", ("sw/compiler/backend/", "sw/compiler/cli.py", "sw/compiler/isa_spec.py", "sw/compiler/test_p1_compiler.py", "sw/compiler/__init__.py", "sw/compiler/tests/", "sw/compiler/docs/")),
    ("8. Host Runtime & HAL (sw/runtime/)", ("sw/runtime/",)),
    ("9. PV Model (verif/pv_model/)", ("verif/pv_model/",)),
    ("10. CA Model (verif/ca_model/)", ("verif/ca_model/",)),
    ("11. HW DV & Verilator SimBackend (verif/ut,core_isg/)", ("verif/ut/", "verif/core_isg/", "verif/sim_backend/")),
    ("12. Kernel/Compiler/E2E QA & Docs (verif/kernel,compiler,e2e,docs/)", ("verif/kernel_qa/", "verif/compiler_qa/", "verif/e2e/", "verif/docs/")),
    ("13. Tooling & CI (scripts/)", ("scripts/",)),
    ("14. Master Docs & Playbooks (docs/, agents/)", ("docs/", "agents/", ".agents/")),
]

# Layer 2: Abstracted logical HW / SW / Verification module rules
# (domain_key, module_label, path_prefixes_or_exact)
ARCH_MODULE_RULES: List[Tuple[str, str, Tuple[str, ...]]] = [
    # --- Hardware Domain ---
    ("HW", "2.1a Core Frontend (译码/循环/AGU/CSR/Event)", ("rtl/core_frontend/", "rtl/docs/2.1a_frontend_csu_lld.md")),
    ("HW", "2.1b TMA_LD/ST (2D DMA/4KB拆包/L1拷贝)", ("rtl/tma/", "rtl/docs/2.1b_tma_l1xbar_lld.md")),
    ("HW", "2.2 SoC Top & KV260 Wrapper (集成/CDC/PPA)", ("rtl/soc_top/", "rtl/docs/2.2_soc_integration_ppa_lld.md")),
    ("HW", "2.1c MXU & Dual-Bank ACC (PHYS_K0折叠阵列)", ("rtl/mxu/", "rtl/docs/2.1c_mxu_ppu_vec_lld.md")),
    ("HW", "2.1c PPU (融合Bias/Requant/Act/Res)", ("rtl/ppu/",)),
    ("HW", "2.1a Global CSU (MMIO/IRQ/PMU/软复位)", ("rtl/global_csu/",)),
    ("HW", "2.1b L1 Crossbar & 16-Bank SRAM", ("rtl/l1_xbar/",)),
    ("HW", "2.1c Vector ALU (16-lane SIMD/标量)", ("rtl/vector/",)),
    ("HW", "2.3 FPGA KV260 (Tcl/XDC/DTS/上板脚本)", ("fpga/",)),
    ("HW", "2.1 RTL SSOT Headers & Pinlist 总览", ("rtl/include/", "rtl/common/", "rtl/docs/p1_mas_pinlist.md", "rtl/docs/")),

    # --- Software Domain ---
    ("SW", "3.1 NPU 算子微内核模板库 (sw/kernels)", ("sw/kernels/",)),
    ("SW", "3.2a 编译器·前端与量化 (ONNX/融合/量化)", (
        "sw/compiler/frontend/",
        "sw/compiler/midend/",
        "sw/compiler/tests/test_32a_frontend_quant_whitebox.py",
        "sw/compiler/docs/3.2a_frontend_quant_lld.md",
    )),
    ("SW", "3.2b 编译器·调度与L1规划 (Tiler/分形/Arena)", (
        "sw/compiler/backend/cost_model.py",
        "sw/compiler/backend/tiler.py",
        "sw/compiler/backend/weight_packer.py",
        "sw/compiler/backend/l1_allocator.py",
        "sw/compiler/backend/loop_agu_lower.py",
        "sw/compiler/tests/test_32b_scheduler_l1_whitebox.py",
        "sw/compiler/docs/3.2b_scheduler_l1_lld.md",
    )),
    ("SW", "3.2c 编译器·代码生成与静态门禁 (.npub/CLI)", (
        "sw/compiler/backend/csr_optimizer.py",
        "sw/compiler/backend/pipe_scheduler.py",
        "sw/compiler/backend/codegen.py",
        "sw/compiler/backend/__init__.py",
        "sw/compiler/isa_spec.py",
        "sw/compiler/cli.py",
        "sw/compiler/__init__.py",
        "sw/compiler/test_p1_compiler.py",
        "sw/compiler/tests/__init__.py",
        "sw/compiler/tests/test_32c_codegen_gates_whitebox.py",
        "sw/compiler/docs/3.2c_codegen_npub_lld.md",
        "sw/compiler/docs/3.2_compiler_overview_lld.md",
    )),
    ("SW", "3.2 编译器冻结 IR 契约 (sw/compiler/ir)", ("sw/compiler/ir/",)),
    ("SW", "3.3 Host HAL 三后端 (PV/Sim/UIO/CSU Helper)", ("sw/runtime/hal/", "sw/runtime/include/")),
    ("SW", "3.3 Host Runtime 核心与板端 CLI (.npub/CRC/Smoke)", ("sw/runtime/core/", "sw/runtime/tools/", "sw/runtime/docs/")),
    ("SW", "3.3 Host Runtime 单测与 Mock", ("sw/runtime/tests/",)),

    # --- Verification & PPA Modeling Domain ---
    ("VERIF", "1.4 周期精确 CA Model (PPA 守护者)", ("verif/ca_model/",)),
    ("VERIF", "4.1 Bit-Exact PV Model & IPC Worker", ("verif/pv_model/",)),
    ("VERIF", "4.1 L1 UT / SimBackend 桥接 / AXI4检查器", ("verif/ut/",)),
    ("VERIF", "4.1 L2 Core ISG & Epoch 字节级 SCB", ("verif/core_isg/", "verif/docs/4.1_hw_dv_lld.md")),
    ("VERIF", "4.2 独立 FP64 Kernel QA", ("verif/kernel_qa/", "verif/docs/4.2_kernel_qa_lld.md")),
    ("VERIF", "4.3 编译器 QA (融合/量化/23类负面注入)", ("verif/compiler_qa/", "verif/docs/4.3_compiler_qa_lld.md")),
    ("VERIF", "4.4 Sys & E2E QA (磁盘ONNX->C Runtime/Bundle)", ("verif/e2e/", "verif/docs/4.4_sys_e2e_qa_lld.md", "verif/docs/")),

    # --- Arch SSOT & Engineering Governance ---
    ("INFRA", "1.x 硬件 SSOT 配置与 ISA 规范 (arch/)", ("arch/",)),
    ("INFRA", "0.x 工程自动化与门禁脚本 (scripts/)", ("scripts/",)),
    ("INFRA", "0.x 顶层主干设计文档与角色手册 (docs/, agents/)", ("docs/", "agents/", ".agents/")),
]

DOMAIN_NAMES = {
    "HW": ("硬件芯片与 FPGA（RTL + Bring-up）", "#1d4ed8"),
    "SW": ("软件全栈（算子 + 编译器 + Runtime/HAL）", "#0f766e"),
    "VERIF": ("独立验证与周期建模（PV + CA + L1/L2/L3 QA）", "#7c3aed"),
    "INFRA": ("架构 SSOT 与工程门禁脚手架（arch + scripts）", "#b45309"),
}


def _classify(rel: str, rules: List[Tuple[str, Tuple[str, ...]]]) -> str:
    for label, prefixes in rules:
        if any(rel == p or rel.startswith(p) for p in prefixes):
            return label
    return "Other"


def _classify_arch(rel: str) -> Tuple[str, str]:
    for dom, label, prefixes in ARCH_MODULE_RULES:
        if any(rel == p or rel.startswith(p) for p in prefixes):
            return dom, label
    return "INFRA", "Other (根目录脚本/配置)"


def _effective_lines(path: pathlib.Path) -> int:
    count = 0
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            continue
        if path.suffix in {".py", ".tcl", ".xdc", ".sh"} and s.startswith("#"):
            continue
        if path.suffix in {".sv", ".svh", ".v", ".c", ".cc", ".cpp", ".h", ".hpp", ".dts", ".dtsi", ".jsonc"} and s.startswith("//"):
            continue
        count += 1
    return count


def _iter_repo_files():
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
        yield p, rel


def collect_stats() -> Dict[str, Tuple[int, int, int, int]]:
    stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for p, rel in _iter_repo_files():
        if p.suffix in CODE_EXTS:
            mod = _classify(rel, DIR_RULES)
            stats[mod][0] += 1
            stats[mod][1] += _effective_lines(p)
        elif p.suffix in DOC_EXTS:
            mod = _classify(rel, DIR_RULES)
            stats[mod][2] += 1
            stats[mod][3] += _effective_lines(p)
    return {k: (v[0], v[1], v[2], v[3]) for k, v in stats.items()}


def collect_arch_stats() -> Tuple[Dict[str, Tuple[int, int, int, int]], Dict[str, Tuple[int, int, int, int]]]:
    """Return (by_domain, by_module) where values are (code_files, code_loc, doc_files, doc_lines)."""
    by_dom: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0])
    by_mod: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for p, rel in _iter_repo_files():
        dom, mod = _classify_arch(rel)
        if p.suffix in CODE_EXTS:
            n = _effective_lines(p)
            by_dom[dom][0] += 1
            by_dom[dom][1] += n
            by_mod[mod][0] += 1
            by_mod[mod][1] += n
        elif p.suffix in DOC_EXTS:
            n = _effective_lines(p)
            by_dom[dom][2] += 1
            by_dom[dom][3] += n
            by_mod[mod][2] += 1
            by_mod[mod][3] += n
    return (
        {k: (v[0], v[1], v[2], v[3]) for k, v in by_dom.items()},
        {k: (v[0], v[1], v[2], v[3]) for k, v in by_mod.items()},
    )


def render_arch_svg(
    out_path: pathlib.Path,
    by_dom: Dict[str, Tuple[int, int, int, int]],
    by_mod: Dict[str, Tuple[int, int, int, int]],
) -> None:
    """Render a clean, audit_svgs.py-compliant SVG chart of HW/SW/Verif module LOC."""
    W = 1240
    # Gather module rows per domain (code_loc > 0)
    dom_order = ["HW", "SW", "VERIF"]
    groups: List[Tuple[str, str, str, List[Tuple[str, int, int]]]] = []
    for dk in dom_order:
        dtitle, dcolor = DOMAIN_NAMES[dk]
        rows: List[Tuple[str, int, int]] = []
        for rule_dom, mlabel, _ in ARCH_MODULE_RULES:
            if rule_dom != dk:
                continue
            cf, cl, _df, _dl = by_mod.get(mlabel, (0, 0, 0, 0))
            if cl > 0:
                rows.append((mlabel, cf, cl))
        rows.sort(key=lambda r: r[2], reverse=True)
        groups.append((dk, dtitle, dcolor, rows))

    total_loc = sum(v[1] for v in by_dom.values())
    max_mod_loc = max((cl for _, _, _, rows in groups for _, _, cl in rows), default=1)

    # Compute exact SVG height cleanly
    y_cursor = 188  # starts right after top stacked domain bar card
    group_heights = []
    for _, _, _, rows in groups:
        gh = 44 + len(rows) * 32 + 16
        group_heights.append(gh)
        y_cursor += gh + 18
    H = y_cursor + 24

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '  <defs>',
        '    <style>',
        '      .bg { fill: #f8fafc; }',
        '      .card { fill: #ffffff; stroke: #cbd5e1; stroke-width: 1.2; }',
        '      .title { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", sans-serif; font-size: 20px; font-weight: 700; fill: #0f172a; }',
        '      .subtitle { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", sans-serif; font-size: 13px; fill: #475569; }',
        '      .sec-title { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", sans-serif; font-size: 14px; font-weight: 700; fill: #0f172a; }',
        '      .lbl { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Helvetica Neue", sans-serif; font-size: 12.5px; fill: #1e293b; }',
        '      .val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; font-weight: 600; fill: #0f172a; }',
        '      .bar-bg { fill: #f1f5f9; }',
        '      .seg-lbl { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; font-size: 12px; font-weight: 700; fill: #ffffff; }',
        '      .legend { font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; font-size: 12px; fill: #334155; }',
        '    </style>',
        '  </defs>',
        f'  <rect class="bg" x="0" y="0" width="{W}" height="{H}" rx="12"/>',
        f'  <text class="title" x="32" y="38">Edge-AI NPU Iter-1 软硬件逻辑模块有效代码量（LOC）架构分布总览</text>',
        f'  <text class="subtitle" x="32" y="60">由 scripts/count_loc.py 实测自动生成 · 全仓有效代码合计 {total_loc:,} LOC（不含空行与单行注释，含硬件 RTL/FPGA、软件全栈、独立验证/CA 与 SSOT/工具链）</text>',
    ]

    # Top Macro Domain Card (4-Domain Stacked Bar)
    parts.append(f'  <rect class="card" x="28" y="76" width="{W - 56}" height="96" rx="10"/>')
    parts.append('  <text class="sec-title" x="46" y="100">顶层四大架构域代码占比（硬件 vs 软件 vs 验证与建模 vs 架构/工程脚手架）</text>')
    bar_x = 46
    bar_y = 112
    bar_w = W - 92
    bar_h = 26
    cur_x = float(bar_x)
    legend_x = 46
    for dk in ["HW", "SW", "VERIF", "INFRA"]:
        dtitle, dcolor = DOMAIN_NAMES[dk]
        cf, cl, _df, _dl = by_dom.get(dk, (0, 0, 0, 0))
        pct = (100.0 * cl / total_loc) if total_loc else 0.0
        seg_w = bar_w * (cl / total_loc) if total_loc else 0.0
        parts.append(f'  <rect x="{cur_x:.1f}" y="{bar_y}" width="{seg_w:.1f}" height="{bar_h}" fill="{dcolor}"/>')
        if seg_w >= 88:
            parts.append(f'  <text class="seg-lbl" x="{cur_x + seg_w / 2:.1f}" y="{bar_y + 17}" text-anchor="middle">{pct:.1f}%</text>')
        cur_x += seg_w
        parts.append(f'  <rect x="{legend_x}" y="149" width="12" height="12" rx="3" fill="{dcolor}"/>')
        short_d = {"HW": "硬件RTL+FPGA", "SW": "软件全栈", "VERIF": "独立验证+CA", "INFRA": "SSOT+脚本"}[dk]
        parts.append(f'  <text class="legend" x="{legend_x + 18}" y="159">{short_d}: {cl:,} LOC ({pct:.1f}%, {cf}文件)</text>')
        legend_x += 288

    # Per-Domain Detailed Module Breakdown Cards
    y = 188
    label_x = 46
    bar_start_x = 448
    bar_max_w = 576
    val_x = bar_start_x + bar_max_w + 14

    for (dk, dtitle, dcolor, rows), gh in zip(groups, group_heights):
        _, dom_loc, _, _ = by_dom.get(dk, (0, 0, 0, 0))
        dom_pct = (100.0 * dom_loc / total_loc) if total_loc else 0.0
        parts.append(f'  <rect class="card" x="28" y="{y}" width="{W - 56}" height="{gh}" rx="10"/>')
        parts.append(f'  <rect x="28" y="{y}" width="6" height="{gh}" rx="3" fill="{dcolor}"/>')
        parts.append(f'  <text class="sec-title" x="46" y="{y + 26}">{html.escape(dtitle)} — 小计 {dom_loc:,} LOC（占全仓 {dom_pct:.1f}%）</text>')

        ry = y + 46
        for mlabel, cf, cl in rows:
            bw = max(6.0, bar_max_w * (cl / max_mod_loc))
            mpct = (100.0 * cl / dom_loc) if dom_loc else 0.0
            parts.append(f'  <text class="lbl" x="{label_x}" y="{ry + 15}">{html.escape(mlabel)}</text>')
            parts.append(f'  <rect class="bar-bg" x="{bar_start_x}" y="{ry}" width="{bar_max_w}" height="20" rx="4"/>')
            parts.append(f'  <rect x="{bar_start_x}" y="{ry}" width="{bw:.1f}" height="20" rx="4" fill="{dcolor}" fill-opacity="0.88"/>')
            parts.append(f'  <text class="val" x="{val_x}" y="{ry + 15}">{cl:,} LOC ({mpct:.1f}%, {cf}f)</text>')
            ry += 32

        y += gh + 18

    parts.append('</svg>')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Count LOC by directory and logical HW/SW/Verif module.")
    parser.add_argument("--arch", action="store_true", help="Also print logical HW/SW/Verif module tables.")
    parser.add_argument("--svg", type=str, default="", help="Optional path to write SVG architecture LOC chart.")
    args = parser.parse_args()

    stats = collect_stats()
    print("### 层 1：按仓库目录统计（Directory-Level Breakdown）")
    print("| 目录模块 | 代码文件数 | 有效代码行 (LOC) | 文档文件数 | 有效文档行 |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    tot_cf = tot_cl = tot_df = tot_dl = 0
    for label, _ in DIR_RULES:
        cf, cl, df, dl = stats.get(label, (0, 0, 0, 0))
        if cf == 0 and df == 0:
            continue
        tot_cf += cf
        tot_cl += cl
        tot_df += df
        tot_dl += dl
        print(f"| {label} | {cf} | {cl:,} | {df} | {dl:,} |")
    if "Other" in stats:
        cf, cl, df, dl = stats["Other"]
        tot_cf += cf
        tot_cl += cl
        tot_df += df
        tot_dl += dl
        print(f"| Other | {cf} | {cl:,} | {df} | {dl:,} |")
    print(f"| **合计** | **{tot_cf}** | **{tot_cl:,}** | **{tot_df}** | **{tot_dl:,}** |")

    by_dom, by_mod = collect_arch_stats()
    if args.arch or args.svg:
        print("\n### 层 2：按软硬件逻辑架构域汇总（Abstracted 4-Domain Summary）")
        print("| 架构域 | 代码文件数 | 有效代码行 (LOC) | 代码占比 | 文档文件数 | 有效文档行 |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        dom_total_loc = sum(v[1] for v in by_dom.values())
        for dk in ["HW", "SW", "VERIF", "INFRA"]:
            dname, _ = DOMAIN_NAMES[dk]
            cf, cl, df, dl = by_dom.get(dk, (0, 0, 0, 0))
            pct = (100.0 * cl / dom_total_loc) if dom_total_loc else 0.0
            print(f"| **{dname}** | {cf} | {cl:,} | **{pct:.1f}%** | {df} | {dl:,} |")
        print(f"| **总计** | **{tot_cf}** | **{dom_total_loc:,}** | **100.0%** | **{tot_df}** | **{tot_dl:,}** |")

        print("\n### 层 3：按软硬件子模块抽象明细（Logical Sub-Module Breakdown）")
        print("| 归属域 | 逻辑子模块 | 代码文件数 | 有效代码行 (LOC) | 域内占比 | 文档行数 |")
        print("| :---: | :--- | :---: | :---: | :---: | :---: |")
        for dk in ["HW", "SW", "VERIF", "INFRA"]:
            dom_loc = by_dom.get(dk, (0, 0, 0, 0))[1]
            for rule_dom, mlabel, _ in ARCH_MODULE_RULES:
                if rule_dom != dk:
                    continue
                cf, cl, df, dl = by_mod.get(mlabel, (0, 0, 0, 0))
                if cf == 0 and df == 0:
                    continue
                mpct = (100.0 * cl / dom_loc) if dom_loc else 0.0
                print(f"| `{dk}` | {mlabel} | {cf} | {cl:,} | {mpct:.1f}% | {dl:,} |")

    if args.svg:
        out_svg = pathlib.Path(args.svg)
        if not out_svg.is_absolute():
            out_svg = ROOT / out_svg
        render_arch_svg(out_svg, by_dom, by_mod)
        print(f"\nGenerated SVG chart -> {out_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
