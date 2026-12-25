#!/usr/bin/env python3
"""Generate geometrically audited high-resolution SVGs for NPU Compiler & Kernel docs.

Outputs:
  - docs/assets/compiler_gemm_pipeline_slicing.svg (Single MXU_GEMM Pipeline & Asymmetric A/B 2D Matrix Slicing)
  - docs/assets/compiler_l1_bank_interleaving.svg  (4-BG x 4 Sub-Bank Interleaving & 8x16 4-Line Conflict-Free Read)
  - docs/assets/compiler_tiling_geometry.svg       (2D/3D Tensor Tiling + 4-Level Memory Hierarchy)
  - docs/assets/compiler_kernel_arch_link.svg      (GCC/ld <-> libc Compiler & Two-Tier Op Tactic Pool)
  - docs/assets/compiler_e2e_mlp_walkthrough.svg   (End-to-End 4-Stage Walkthrough: Fusion, 6D Fractal Slicing, 4-BG/ACC Residency & 5-Pipe Event Timeline)
  - docs/assets/compiler_l1_spill_pingpong.svg     (Beyond-256KB L1 Multi-Tile pp_xor Ping-Pong & DDR Arena Lifetime Coloring)
  - docs/assets/compiler_test_dimensions.svg       (6 Architectural Compiler Verification Dimensions & Dual-Layer QA Defense)
"""

from __future__ import annotations

from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"


def txt(x: float, y: float, s: str, size: int = 13, fill: str = "#1E293B",
        weight: str = "normal", anchor: str = "middle") -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="PingFang SC, Helvetica Neue, Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
        f'{escape(s)}</text>'
    )


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str,
         rx: int = 8, sw: float = 1.6, dash: str = "") -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def line(x1: float, y1: float, x2: float, y2: float, stroke: str = "#475569",
         sw: float = 1.8, marker: str = "url(#arr)", dash: str = "") -> str:
    m = f' marker-end="{marker}"' if marker else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{m}{d}/>'


def _svg_header(w: int, h: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '<defs>',
        '  <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#334155"/>',
        '  </marker>',
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#2563EB"/>',
        '  </marker>',
        '  <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#DC2626"/>',
        '  </marker>',
        '  <marker id="arr-green" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#16A34A"/>',
        '  </marker>',
        '  <marker id="arr-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#7C3AED"/>',
        '  </marker>',
        '</defs>',
        rect(0, 0, w, h, "#FFFFFF", "#E2E8F0", rx=12, sw=1.5),
    ]


def build_tiling_geometry_svg() -> str:
    w, h = 1240, 680
    p = _svg_header(w, h)
    p.append(rect(20, 16, 1200, 56, "#0F172A", "#0F172A", rx=10))
    p.append(txt(620, 42, "矩阵乘张量切分几何（切 M / N / K 物理代价对比）与四级片上存储搬运阶梯", 18, "#FFFFFF", "bold"))
    p.append(txt(620, 62, "A[M, K] × B[K, N] = C[M, N]  ·  物理第一性原理：片上 L1 (512 B/cyc, ~1 pJ/B) vs 片外 DDR (32 B/cyc, ~20 pJ/B)", 12, "#CBD5E1"))

    # Card 1: Split N (A-Stationary)
    p.append(rect(24, 88, 384, 286, "#F8FAFC", "#CBD5E1", rx=10))
    p.append(rect(24, 88, 384, 34, "#DBEAFE", "#93C5FD", rx=10))
    p.append(txt(216, 110, "① 沿 N 维切列（A-Stationary · 左矩阵常驻）", 14, "#1E40AF", "bold"))
    p.append(rect(46, 152, 84, 56, "#BFDBFE", "#2563EB", rx=4, sw=2.0))
    p.append(txt(88, 178, "A [Mt, K]", 12, "#1E3A8A", "bold"))
    p.append(txt(88, 196, "常驻 BG0!", 11, "#1D4ED8", "bold"))
    p.append(txt(144, 184, "×", 16, "#334155", "bold"))
    for i in range(4):
        bx = 160 + i * 28
        fill = "#FDE68A" if i == 0 else "#FEF3C7"
        stk = "#D97706" if i == 0 else "#F59E0B"
        p.append(rect(bx, 138, 25, 84, fill, stk, rx=3, sw=1.4))
        p.append(txt(bx + 12.5, 184, f"B{i}", 11, "#92400E", "bold" if i == 0 else "normal"))
    p.append(txt(216, 238, "B [K, Nt] 依次换入 BG1", 11, "#92400E"))
    p.append(txt(285, 184, "=", 16, "#334155", "bold"))
    for i in range(4):
        cx = 300 + i * 23
        fill = "#BBF7D0" if i == 0 else "#DCFCE7"
        p.append(rect(cx, 152, 20, 56, fill, "#16A34A", rx=3, sw=1.3))
        p.append(txt(cx + 10, 184, f"C{i}", 10, "#166534"))
    p.append(txt(346, 224, "C 独立直写 ACC", 11, "#166534"))
    p.append(rect(40, 260, 352, 98, "#EFF6FF", "#93C5FD", rx=8, sw=1.2))
    p.append(txt(54, 282, "• 适用场景：激活小、权重宽（M 小 N 大）", 12, "#1E3A8A", "bold", "start"))
    p.append(txt(54, 304, "• 核心红利：A 搬 1 次常驻 L1，后续 n_idx 免重搬", 12, "#1E293B", "normal", "start"))
    p.append(txt(54, 326, "• 硬件代价：无 ACC 读改写（acc_en = 0 直写）", 12, "#15803D", "bold", "start"))
    p.append(txt(54, 346, "• 切太细风险：每块多交 16 拍 AXI 突发起步费", 11, "#64748B", "normal", "start"))

    # Card 2: Split M (B-Stationary)
    p.append(rect(428, 88, 384, 286, "#F8FAFC", "#CBD5E1", rx=10))
    p.append(rect(428, 88, 384, 34, "#FEF3C7", "#FCD34D", rx=10))
    p.append(txt(620, 110, "② 沿 M 维切行（B-Stationary · 权重常驻）", 14, "#92400E", "bold"))
    for i in range(4):
        ay = 136 + i * 22
        fill = "#BFDBFE" if i == 0 else "#DBEAFE"
        p.append(rect(448, ay, 82, 19, fill, "#2563EB", rx=3, sw=1.3))
        p.append(txt(489, ay + 13, f"A{i} [Mt, K]", 10, "#1E3A8A", "bold" if i == 0 else "normal"))
    p.append(txt(489, 240, "A 依次换入 BG0", 11, "#1D4ED8"))
    p.append(txt(544, 182, "×", 16, "#334155", "bold"))
    p.append(rect(560, 140, 86, 82, "#FDE68A", "#D97706", rx=4, sw=2.0))
    p.append(txt(603, 174, "B [K, Nt]", 12, "#92400E", "bold"))
    p.append(txt(603, 194, "常驻 BG1!", 11, "#B45309", "bold"))
    p.append(txt(603, 212, "+Bias/Scale常驻", 10, "#92400E"))
    p.append(txt(662, 182, "=", 16, "#334155", "bold"))
    for i in range(4):
        cy = 136 + i * 22
        fill = "#BBF7D0" if i == 0 else "#DCFCE7"
        p.append(rect(680, cy, 86, 19, fill, "#16A34A", rx=3, sw=1.3))
        p.append(txt(723, cy + 13, f"C{i} [Mt, Nt]", 10, "#166534"))
    p.append(txt(723, 240, "C 独立直写 ACC", 11, "#166534"))
    p.append(rect(444, 260, 352, 98, "#FFFBEB", "#FCD34D", rx=8, sw=1.2))
    p.append(txt(458, 282, "• 适用场景：大 Batch / 高分辨率特征（M 大 N 小）", 12, "#92400E", "bold", "start"))
    p.append(txt(458, 304, "• 核心红利：大权重 B 与 Bias/Scale 搬 1 次常驻 L1", 12, "#1E293B", "normal", "start"))
    p.append(txt(458, 326, "• 实测收益：256×512×256 DDR 读流量直降 -62.4%", 12, "#B45309", "bold", "start"))
    p.append(txt(458, 346, "• 硬件代价：同样无 ACC 读改写（acc_en = 0 直写）", 11, "#15803D", "normal", "start"))

    # Card 3: Split K (Partial Sum Reduction)
    p.append(rect(832, 88, 384, 286, "#F8FAFC", "#CBD5E1", rx=10))
    p.append(rect(832, 88, 384, 34, "#FEE2E2", "#FCA5A5", rx=10))
    p.append(txt(1024, 110, "③ 沿 K 维切内积（半成品累加 · 需双缓冲）", 14, "#991B1B", "bold"))
    for i in range(2):
        ax = 852 + i * 44
        fill = "#FCA5A5" if i == 0 else "#FECACA"
        p.append(rect(ax, 152, 40, 56, fill, "#DC2626", rx=3, sw=1.4))
        p.append(txt(ax + 20, 184, f"Ak{i}", 11, "#7F1D1D", "bold"))
    p.append(txt(894, 224, "A 按 K 切 Ping/Pong", 11, "#991B1B"))
    p.append(txt(952, 184, "×", 16, "#334155", "bold"))
    for i in range(2):
        by = 140 + i * 42
        fill = "#FCA5A5" if i == 0 else "#FECACA"
        p.append(rect(968, by, 76, 38, fill, "#DC2626", rx=3, sw=1.4))
        p.append(txt(1006, by + 23, f"Bk{i}", 11, "#7F1D1D", "bold"))
    p.append(txt(1006, 238, "B 按 K 切 Ping/Pong", 11, "#991B1B"))
    p.append(txt(1062, 184, "=", 16, "#334155", "bold"))
    p.append(rect(1080, 152, 112, 56, "#FEF2F2", "#DC2626", rx=4, sw=2.0))
    p.append(txt(1136, 175, "C += Ak1 × Bk1", 12, "#991B1B", "bold"))
    p.append(txt(1136, 195, "ACC 读旧+累加+写回", 11, "#DC2626"))
    p.append(rect(848, 260, 352, 98, "#FEF2F2", "#FCA5A5", rx=8, sw=1.2))
    p.append(txt(862, 282, "• 适用场景：整条 K 维装不下 L1（大 K 矩阵）", 12, "#991B1B", "bold", "start"))
    p.append(txt(862, 304, "• 双缓冲掩盖：算 Ak0×Bk0 时 TMA 后台预搬 Ak1/Bk1", 12, "#1E293B", "normal", "start"))
    p.append(txt(862, 326, "• 硬件惩罚：次块 acc_en=1 触发 35 拍单口 ACC 读改写", 12, "#DC2626", "bold", "start"))
    p.append(txt(862, 346, "• 结论：能不切 K 就不切 K；必须切 K 时尽量放大 Kt", 11, "#64748B", "normal", "start"))

    # Bottom half: 4-Level Memory Hierarchy
    p.append(rect(24, 392, 1192, 268, "#F8FAFC", "#94A3B8", rx=10))
    p.append(rect(24, 392, 1192, 34, "#E2E8F0", "#94A3B8", rx=10))
    p.append(txt(620, 414, "四级存储搬运阶梯与“两级分块”咬合关系（软件管 L1 宏块 → 硬件 FSM 管 16×8×16 原子微块）", 14, "#0F172A", "bold"))

    p.append(rect(44, 446, 220, 194, "#F1F5F9", "#64748B", rx=8, sw=1.8))
    p.append(rect(44, 446, 220, 30, "#64748B", "#64748B", rx=8))
    p.append(txt(154, 466, "Level 1 · 片外 LPDDR5", 13, "#FFFFFF", "bold"))
    p.append(txt(154, 498, "容量：GB 级（存放整网）", 12, "#1E293B"))
    p.append(txt(154, 522, "带宽：32 B/cyc (32 GB/s)", 12, "#DC2626", "bold"))
    p.append(txt(154, 546, "能耗：~20 pJ/Byte（最贵）", 12, "#DC2626"))
    p.append(rect(58, 566, 192, 60, "#FFFFFF", "#94A3B8", rx=6, sw=1.2))
    p.append(txt(154, 588, "整层张量 X / W(6D分形) / Y", 11, "#334155", "bold"))
    p.append(txt(154, 610, "编译器目标：尽量少进出此处", 11, "#475569"))

    p.append(line(264, 542, 336, 542, "#2563EB", 2.4, "url(#arr-blue)"))
    p.append(txt(300, 526, "TMA_LD", 11, "#1D4ED8", "bold"))
    p.append(txt(300, 562, "+16拍起步", 10, "#475569"))

    p.append(rect(338, 446, 310, 194, "#EFF6FF", "#2563EB", rx=8, sw=1.8))
    p.append(rect(338, 446, 310, 30, "#2563EB", "#2563EB", rx=8))
    p.append(txt(493, 466, "Level 2 · 片上 L1 (256 KB · 4×64 KB)", 13, "#FFFFFF", "bold"))
    p.append(txt(493, 494, "软件第 1 级分块：宏块 (Mt, Kt, Nt) 驻留区 · 512 B/cyc", 11, "#1E3A8A", "bold"))
    bgs = [
        ("BG0 · 64KB", "左矩阵 A", "#DBEAFE", "#2563EB"),
        ("BG1 · 64KB", "分形权重 B", "#FEF3C7", "#D97706"),
        ("BG2 · 64KB", "输出/级联", "#DCFCE7", "#16A34A"),
        ("BG3 · 64KB", "Bias/Res", "#F3E8FF", "#9333EA"),
    ]
    for idx, (t1, t2, bf, bs) in enumerate(bgs):
        bx = 352 + idx * 72
        p.append(rect(bx, 508, 66, 66, bf, bs, rx=5, sw=1.3))
        p.append(txt(bx + 33, 532, t1.split(" ")[0], 12, "#0F172A", "bold"))
        p.append(txt(bx + 33, 550, "64 KB", 10, "#475569"))
        p.append(txt(bx + 33, 566, t2, 10, "#1E293B"))
    p.append(rect(352, 584, 282, 44, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
    p.append(txt(493, 603, "跨层 L1 级联：BG2 输出原地变下层输入（0 DDR）", 11, "#15803D", "bold"))
    p.append(txt(493, 621, "双缓冲 pp_xor：按 BG 隔离实现 0% 读/写 Bank 冲突", 11, "#475569"))

    p.append(line(648, 542, 718, 542, "#2563EB", 2.4, "url(#arr-blue)"))
    p.append(txt(683, 526, "硬件自动", 11, "#1D4ED8", "bold"))
    p.append(txt(683, 562, "256 B/cyc", 10, "#475569"))

    p.append(rect(720, 446, 236, 194, "#FEF3C7", "#D97706", rx=8, sw=1.8))
    p.append(rect(720, 446, 236, 30, "#D97706", "#D97706", rx=8))
    p.append(txt(838, 466, "Level 3 · MXU 原子阵列", 13, "#FFFFFF", "bold"))
    p.append(txt(838, 494, "硬件第 2 级分块：16×8×16 微块", 11, "#92400E", "bold"))
    p.append(rect(734, 506, 208, 42, "#FFFFFF", "#F59E0B", rx=5, sw=1.2))
    p.append(txt(838, 524, "L0 IBUF_A (2KB) + IBUF_B (2×128B)", 11, "#78350F", "bold"))
    p.append(txt(838, 540, "1 条 MXU_GEMM 自动循环全宏块", 10, "#475569"))
    p.append(rect(734, 558, 208, 68, "#FFFBEB", "#B45309", rx=5, sw=1.4))
    p.append(txt(838, 578, "256 × mac_pe (3 级 DSP/ASIC 流水)", 11, "#92400E", "bold"))
    p.append(txt(838, 597, "AREG/BREG → MREG → 归约+PREG", 11, "#1E293B"))
    p.append(txt(838, 616, "PHYS_K0=8/4/2 时分折叠 .npub 通用", 10, "#475569"))

    p.append(line(956, 542, 1004, 542, "#16A34A", 2.4, "url(#arr)"))
    p.append(txt(980, 526, "512b", 11, "#15803D", "bold"))
    p.append(txt(980, 562, "16拍刷", 10, "#475569"))

    p.append(rect(1006, 446, 192, 194, "#DCFCE7", "#16A34A", rx=8, sw=1.8))
    p.append(rect(1006, 446, 192, 30, "#16A34A", "#16A34A", rx=8))
    p.append(txt(1102, 466, "Level 4 · 双 Bank ACC", 13, "#FFFFFF", "bold"))
    p.append(rect(1020, 490, 164, 48, "#FFFFFF", "#4ADE80", rx=5, sw=1.2))
    p.append(txt(1102, 511, "ACC_BANK0 (16 KB)", 11, "#166534", "bold"))
    p.append(txt(1102, 529, "上限 mt×nt ≤ 16 微块", 10, "#475569"))
    p.append(rect(1020, 546, 164, 42, "#FFFFFF", "#4ADE80", rx=5, sw=1.2))
    p.append(txt(1102, 565, "ACC_BANK1 (16 KB)", 11, "#166534", "bold"))
    p.append(txt(1102, 581, "与 Bank0 乒乓并发 PPU", 10, "#475569"))
    p.append(txt(1102, 612, "PPU_STORE 融合量化/Act", 11, "#15803D", "bold"))
    p.append(txt(1102, 629, "回写 L1 BG2 或 DDR", 10, "#475569"))

    p.append('</svg>')
    return "\n".join(p)


def build_compiler_kernel_arch_svg() -> str:
    w, h = 1240, 640
    p = _svg_header(w, h)
    p.append(rect(20, 16, 1200, 56, "#0F172A", "#0F172A", rx=10))
    p.append(txt(620, 42, "Edge-AI NPU 编译器（3.2）与两档算子策略库（3.1）解耦终局架构（类比 GCC/ld ↔ libc）", 18, "#FFFFFF", "bold"))
    p.append(txt(620, 62, "70% 固定通用全局编译器（6 维全局优化 + 静态链接） + 30% 前端 Macro-Pattern 插件  ◀══ 5 项白盒契约 API ══▶  两档自包含算子策略池", 12, "#CBD5E1"))

    # Stage 3.2a
    p.append(rect(28, 92, 650, 134, "#EFF6FF", "#2563EB", rx=10, sw=1.8))
    p.append(rect(28, 92, 650, 32, "#2563EB", "#2563EB", rx=10))
    p.append(txt(353, 113, "3.2a 前端与图优化（通用规范化/量化 + 30% 与时俱进 Macro-Pattern 插件）", 14, "#FFFFFF", "bold"))
    p.append(rect(44, 136, 188, 76, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
    p.append(txt(138, 158, "① 通用导入与无环切分", 12, "#1E40AF", "bold"))
    p.append(txt(138, 178, ".onnx → 静态形状与规范化", 11, "#334155"))
    p.append(txt(138, 196, "Union-Find 无环子图聚合", 11, "#475569"))

    p.append(rect(246, 136, 212, 76, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
    p.append(txt(352, 158, "② 两类融合分家", 12, "#1E40AF", "bold"))
    p.append(txt(352, 178, "通用：硬件 PPU 尾融合", 11, "#15803D", "bold"))
    p.append(txt(352, 196, "插件(30%)：FlashAttn/RMSNorm", 11, "#B45309", "bold"))

    p.append(rect(472, 136, 192, 76, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
    p.append(txt(568, 158, "③ 可配置混合精度量化", 12, "#1E40AF", "bold"))
    p.append(txt(568, 178, "per_channel / per_tensor", 11, "#334155"))
    p.append(txt(568, 196, "act_zp 尾块填充分离 relu_zp", 10.5, "#475569"))

    p.append(line(353, 226, 353, 260, "#2563EB", 2.4))
    p.append(txt(438, 248, "规范化混合精度 GraphIR", 12, "#1D4ED8", "bold"))

    # Stage 3.2b
    p.append(rect(28, 262, 650, 176, "#F0FDF4", "#16A34A", rx=10, sw=1.8))
    p.append(rect(28, 262, 650, 32, "#16A34A", "#16A34A", rx=10))
    p.append(txt(353, 283, "3.2b 整图全局规划器与策略选择器（70% 固定通用算法底座 · 6 维全局优化）", 14, "#FFFFFF", "bold"))

    opt_boxes = [
        ("① L1/L2 跨层级联", "条带接力 0 落 DDR"),
        ("② Layout 消转置", "协商上下游张量排布"),
        ("③ 跨算子/4核并行", "双ACC重叠 + TP4/DP4"),
        ("④ 稀缺资源统筹", "LUT_SRAM / 4-BG 仲裁"),
        ("⑤ DDR Arena 复用", "生命周期着色省内存"),
        ("⑥ 全局策略择优", "DP 选最快 Tactic / 保底"),
    ]
    for i, (t1, t2) in enumerate(opt_boxes):
        col = i % 3
        row = i // 3
        bx = 44 + col * 210
        by = 308 + row * 60
        p.append(rect(bx, by, 198, 50, "#FFFFFF", "#86EFAC", rx=6, sw=1.2))
        p.append(txt(bx + 99, by + 21, t1, 12, "#166534", "bold"))
        p.append(txt(bx + 99, by + 40, t2, 11, "#334155"))

    p.append(line(353, 438, 353, 472, "#16A34A", 2.4))
    p.append(txt(472, 460, "ScheduleIR + 各算子独立 KernelSegment (类比 .o)", 12, "#15803D", "bold"))

    # Stage 3.2c
    p.append(rect(28, 474, 650, 144, "#FFF7ED", "#EA580C", rx=10, sw=1.8))
    p.append(rect(28, 474, 650, 32, "#EA580C", "#EA580C", rx=10))
    p.append(txt(353, 495, "3.2c 后端静态链接器与零死锁检查器（100% 固定通用底座 · 类比 ld 链接器）", 14, "#FFFFFF", "bold"))

    link_steps = [
        ("1. 地址重定位", "绑定 L1/ACC/DDR"),
        ("2. 干涉图事件着色", "EVT[0..15] 全16槽池"),
        ("3. 链接时优化", "跨层 Shadow CSR"),
        ("4. 静态同步检查", "0死锁/0串扰/0越界"),
        ("5. .npub 封装", "8槽围栏 + 双CRC32"),
    ]
    for i, (t1, t2) in enumerate(link_steps):
        bx = 42 + i * 126
        p.append(rect(bx, 520, 118, 82, "#FFFFFF", "#FDBA74", rx=6, sw=1.2))
        p.append(txt(bx + 59, 548, t1, 11, "#9A3412", "bold"))
        p.append(txt(bx + 59, 572, t2, 10, "#334155"))
        if i < 4:
            p.append(line(bx + 118, 561, bx + 126, 561, "#EA580C", 1.6, "url(#arr)"))

    # Center bridge
    p.append(rect(706, 144, 178, 366, "#F5F3FF", "#7C3AED", rx=10, sw=2.0, dash="5,3"))
    p.append(rect(706, 144, 178, 34, "#7C3AED", "#7C3AED", rx=10))
    p.append(txt(795, 166, "5 项白盒契约 + 发射", 13, "#FFFFFF", "bold"))

    apis = [
        ("① get_trait()", "角色/依赖 + Online归约"),
        ("② layout_dtype()", "排布/精度 + pack_weights"),
        ("③ resources()", "6维预算 + pong_bg分摊"),
        ("④ query_tactics()", "两级代价 + 候选Tactic"),
        ("⑤ fusion_sharding()", "PPU尾融合 + 多核切分"),
    ]
    for i, (a1, a2) in enumerate(apis):
        ay = 190 + i * 50
        p.append(rect(718, ay, 154, 42, "#FFFFFF", "#C4B5FD", rx=6, sw=1.2))
        p.append(txt(795, ay + 18, a1, 11, "#5B21B6", "bold"))
        p.append(txt(795, ay + 34, a2, 10, "#475569"))

    p.append(rect(718, 448, 154, 46, "#ECFDF5", "#10B981", rx=6, sw=1.4))
    p.append(txt(795, 467, "emit_segment(spec)", 11, "#065F46", "bold"))
    p.append(txt(795, 484, "虚拟local_evt+Anchor", 9.5, "#047857"))

    p.append(line(678, 326, 706, 326, "#7C3AED", 2.2, "url(#arr-purple)"))
    p.append(line(706, 366, 678, 366, "#7C3AED", 2.2, "url(#arr-purple)"))
    p.append(line(884, 326, 912, 326, "#7C3AED", 2.2, "url(#arr-purple)"))
    p.append(line(912, 366, 884, 366, "#7C3AED", 2.2, "url(#arr-purple)"))

    # Right column: 3.1
    p.append(rect(912, 92, 304, 526, "#FAF5FF", "#9333EA", rx=10, sw=1.8))
    p.append(rect(912, 92, 304, 32, "#9333EA", "#9333EA", rx=10))
    p.append(txt(1064, 113, "3.1 两档算子策略库（类比 libc / cuBLASLt）", 13, "#FFFFFF", "bold"))

    p.append(rect(928, 138, 272, 128, "#FFFFFF", "#10B981", rx=8, sw=1.8))
    p.append(rect(928, 138, 272, 28, "#D1FAE5", "#10B981", rx=8))
    p.append(txt(1064, 157, "Tier 1 · 通用任意 Shape 保底策略", 12, "#065F46", "bold"))
    p.append(txt(940, 186, "• 100% 算对任意合法/非对齐/超大 Shape", 11, "#1E293B", "normal", "start"))
    p.append(txt(940, 206, "• 归约算子内置 2-Pass Online 永不 OOM", 11, "#1E293B", "normal", "start"))
    p.append(txt(940, 226, "• 代码极简，为未来动态 Shape 天然兜底", 11, "#047857", "bold", "start"))
    p.append(txt(940, 246, "• 无特化策略命中时由 3.2b 自动降级选用", 11, "#475569", "normal", "start"))

    p.append(rect(928, 282, 272, 232, "#FFFFFF", "#F59E0B", rx=8, sw=1.8))
    p.append(rect(928, 282, 272, 28, "#FEF3C7", "#F59E0B", rx=8))
    p.append(txt(1064, 301, "Tier 2 · 热点 Shape 极致特化策略池", 12, "#92400E", "bold"))
    tactics = [
        ("GEMM 策略池", "SingleMacro / A-Stat / B-Stat / Decode"),
        ("Conv / DWConv 池", "Im2Col 3×3 / 1×1 GEMM / Depthwise"),
        ("Norm / Softmax 池", "1-Pass 整行驻留 vs 2-Pass 切 N"),
        ("专家超级核 (30%)", "FlashAttention-2 (ACC_RESCALE 1-Pass)"),
    ]
    for i, (k1, k2) in enumerate(tactics):
        ty = 322 + i * 46
        p.append(rect(940, ty, 248, 38, "#FFFBEB", "#FCD34D", rx=5, sw=1.1))
        p.append(txt(1064, ty + 15, k1, 11, "#92400E", "bold"))
        p.append(txt(1064, ty + 31, k2, 10, "#475569"))

    p.append(rect(928, 528, 272, 74, "#F3E8FF", "#C084FC", rx=8, sw=1.2))
    p.append(txt(1064, 549, "架构解耦红利（0 跨团队拉扯）", 12, "#6B21A8", "bold"))
    p.append(txt(1064, 569, "新增特化策略无需改 3.2b 一行代码", 11, "#1E293B"))
    p.append(txt(1064, 589, "每策略自配几何图 + 独立 0-ULP 盲测", 11, "#475569"))

    p.append('</svg>')
    return "\n".join(p)


def build_e2e_mlp_walkthrough_svg() -> str:
    """4-Quadrant End-to-End Walkthrough SVG for mlp_16x64x64_res."""
    w, h = 1240, 750
    p = _svg_header(w, h)
    # Banner
    p.append(rect(20, 14, 1200, 54, "#0F172A", "#0F172A", rx=10))
    p.append(txt(620, 39, "mlp_16x64x64_res 端到端四阶编译全景：图融合 → 6D 分形切块 → 片上 4-BG 驻留 → 5 管道事件缝合", 17, "#FFFFFF", "bold"))
    p.append(txt(620, 58, "输入形状 X[16, 64] · 两层权重 W1/W2[64, 64] · 默认 per_channel 量化 · 零 DDR 中间落盘 (arena_size = 0 B) · 9,920 B .npub", 11, "#CBD5E1"))

    # === QUADRANT 1 (Top-Left): 3.2a Graph Fusion & PTQ ===
    p.append(rect(20, 82, 588, 286, "#EFF6FF", "#2563EB", rx=10, sw=1.6))
    p.append(rect(20, 82, 588, 30, "#2563EB", "#2563EB", rx=10))
    p.append(txt(314, 102, "Step 1 (3.2a) · 4 节点 ONNX 折叠为 2 个融合 OpNode + 定点量化标注", 13, "#FFFFFF", "bold"))

    # Raw ONNX row
    p.append(rect(36, 124, 556, 78, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
    p.append(txt(48, 143, "原始 ONNX (4 节点，未融合时需 3 次片上/片外中间读写)：", 11, "#1E40AF", "bold", "start"))
    raw_nodes = [
        (48, "X [16,64]", "#F1F5F9", "#64748B"),
        (146, "fc1 Linear", "#DBEAFE", "#2563EB"),
        (250, "relu1 Relu", "#FEF3C7", "#D97706"),
        (354, "fc2 Linear", "#DBEAFE", "#2563EB"),
        (462, "res_add (+X)", "#DCFCE7", "#16A34A"),
    ]
    for idx, (nx, label, bf, bs) in enumerate(raw_nodes):
        p.append(rect(nx, 154, 84 if idx == 0 else 92, 34, bf, bs, rx=5, sw=1.2))
        p.append(txt(nx + (42 if idx == 0 else 46), 175, label, 10, "#0F172A", "bold"))
        if idx < 4:
            x_end = nx + (84 if idx == 0 else 92)
            p.append(line(x_end + 1, 171, raw_nodes[idx + 1][0] - 2, 171, "#475569", 1.5))

    # Downward fusion arrow
    p.append(line(314, 204, 314, 224, "#2563EB", 2.2, "url(#arr-blue)"))

    # Fused GraphIR row
    p.append(rect(36, 226, 556, 128, "#FFFFFF", "#2563EB", rx=6, sw=1.5))
    p.append(txt(48, 246, "3.2a 输出 GraphIR (Layer A PPU 尾融合后仅剩 2 个 OpNode)：", 11, "#15803D", "bold", "start"))
    p.append(rect(48, 258, 246, 56, "#ECFDF5", "#16A34A", rx=6, sw=1.5))
    p.append(txt(171, 278, "Node 0: fc1+relu1 (Linear)", 12, "#065F46", "bold"))
    p.append(txt(171, 298, "bias_en=1 · act=RELU · shift_u8=26", 10, "#1E293B"))

    p.append(line(294, 286, 330, 286, "#16A34A", 2.0, "url(#arr-green)"))

    p.append(rect(332, 258, 246, 56, "#ECFDF5", "#16A34A", rx=6, sw=1.5))
    p.append(txt(455, 278, "Node 1: fc2+res_add (Linear)", 12, "#065F46", "bold"))
    p.append(txt(455, 298, "bias_en=1 · res_add=1(+X) · shift=26", 10, "#1E293B"))

    p.append(txt(314, 338, "per_channel: 每层 64 通道独立 scale_u16[64] (如层0: 54292..58567) + zp_i16[64]=0", 11, "#334155"))

    # === QUADRANT 2 (Top-Right): Asymmetric A/W Slicing, L1 BG Isolation vs Offline WeightBlob (1.3 Spec) ===
    p.append(rect(628, 82, 592, 286, "#FFFBEB", "#D97706", rx=10, sw=1.6))
    p.append(rect(628, 82, 592, 30, "#D97706", "#D97706", rx=10))
    p.append(txt(924, 102, "Step 2 (3.1) · A/W 不对称切分、L1 分区独立装载与离线 WeightBlob 边界", 12, "#FFFFFF", "bold"))

    # Left sub-panel: A[16,64] Row-Major vs W[64,64] 8x4 Fractal Grid (Horizontal Pack vs Vertical Fetch)
    p.append(rect(638, 120, 274, 240, "#FFFFFF", "#F59E0B", rx=6, sw=1.3))
    p.append(txt(775, 135, "A/W 排布对照（详拆见图 3-2）", 10, "#92400E", "bold"))
    p.append(rect(646, 142, 258, 20, "#EFF6FF", "#2563EB", rx=3, sw=1.1))
    p.append(txt(775, 156, "X/A[16,64] : 2D Row-Major (1,024B = 32L → BG0)", 8.5, "#1E3A8A", "bold"))
    p.append(txt(775, 176, "W[64,64] 8×4 分形微块 (虚线横向落盘 / 红框纵向取数)", 8.5, "#92400E", "bold"))
    col_hdrs = ["n0", "n1", "n2", "n3"]
    for ci, ch in enumerate(col_hdrs):
        p.append(txt(708 + ci * 52, 190, ch, 8.5, "#92400E", "bold"))
    p.append(line(652, 198, 652, 318, "#DC2626", 1.6, "url(#arr-red)"))
    for ri in range(8):
        ry = 194 + ri * 16
        p.append(txt(670, ry + 10, f"k{ri}", 8, "#92400E", "bold"))
        for ci in range(4):
            cx = 684 + ci * 52
            c_fill = "#FDE68A" if ri == 0 else ("#FEF3C7" if ri == 1 else "#FFF7ED")
            c_stk = "#D97706" if ri == 0 else "#F59E0B"
            p.append(rect(cx, ry, 48, 13.5, c_fill, c_stk, rx=2, sw=1.0 if ri == 0 else 0.8))
            p.append(txt(cx + 24, ry + 10, f"(k{ri},n{ci})", 7.5, "#78350F", "bold" if ri == 0 else "normal"))
    p.append(rect(682, 192, 52, 131, "none", "#DC2626", rx=3, sw=1.8, dash="3,2"))
    p.append(txt(775, 336, "离线横向：外k_sub→内n_sub | 运行纵向：定n0跨+16L", 8, "#B45309", "bold"))
    p.append(txt(775, 351, "单微块 K0×N0 = 8×16 = 128 B (4 Lines)", 8.5, "#475569"))

    # Transition arrow
    p.append(line(913, 238, 936, 238, "#D97706", 1.8, "url(#arr)"))
    p.append(txt(924.5, 226, "装载", 8.5, "#92400E", "bold"))

    # Right sub-panel: 3 Physically Separated Zones (BG1 W1 vs BG3 Aux1 vs Offline WeightBlob)
    p.append(rect(938, 120, 272, 240, "#FFFFFF", "#D97706", rx=6, sw=1.4))
    p.append(txt(1074, 135, "单层 L1 分区装载（严禁混装）vs 离线拼接", 9.5, "#92400E", "bold"))

    # Zone 1: W1 -> BG1
    p.append(rect(946, 141, 256, 130, "#FFFBEB", "#D97706", rx=4, sw=1.2))
    w1_rows = [
        (145, 14, "L0..3   : (k0,n0) · 128 B", "#FDE68A", True),
        (161, 14, "L4..7   : (k0,n1) · 128 B", "#FDE68A", False),
        (177, 14, "L8..11  : (k0,n2) · 128 B", "#FDE68A", False),
        (193, 14, "L12..15 : (k0,n3) · 128 B", "#FDE68A", False),
        (210, 21, "L16..31 : (k1,n0..n3) · 512 B (4×128B)", "#FEF3C7", False),
        (234, 18, "… L112..127: (k7,n0..n3) · 512 B", "#FFF7ED", False),
    ]
    for wy, wh, wlbl, wfill, wbold in w1_rows:
        p.append(rect(953, wy, 242, wh, wfill, "#D97706", rx=2, sw=0.9))
        p.append(txt(1074, wy + wh * 0.72, wlbl, 8, "#0F172A", "bold" if wbold else "normal"))
    p.append(txt(1074, 265, "单层分形 W1 = 4,096 B (128L) → 突发写 BG1", 8.5, "#92400E", "bold"))

    # Zone 2: Aux1 -> BG3
    p.append(rect(946, 275, 256, 39, "#F0FDFA", "#0D9488", rx=4, sw=1.2))
    p.append(txt(1074, 290, "Aux1: bias 256B + scale 128B + zp 128B = 512 B (16L)", 8, "#065F46", "bold"))
    p.append(txt(1074, 305, "→ 独立写 BG3[6144..6160)，绝不进 BG1 (per_tensor: 256B/8L)", 7.8, "#0F766E", "bold"))

    # Zone 3: Offline .npub WeightBlob concatenation
    p.append(rect(946, 318, 256, 37, "#F1F5F9", "#64748B", rx=4, sw=1.1, dash="4,3"))
    p.append(txt(1074, 332, "离线 .npub WeightBlob 镜像拼接（非单次 L1 装载）：", 8, "#334155", "bold"))
    p.append(txt(1074, 347, "[W1 4096B|Aux1 512B] + [W2|Aux2] = 9,216 B (per_tensor: 8,704B)", 7.8, "#475569"))

    # === QUADRANT 3 (Bottom-Left): 3.2b On-Chip 4-BG L1 & Dual-Bank ACC Residency ===
    p.append(rect(20, 384, 588, 350, "#F0FDF4", "#16A34A", rx=10, sw=1.6))
    p.append(rect(20, 384, 588, 30, "#16A34A", "#16A34A", rx=10))
    p.append(txt(314, 404, "Step 3 (3.2b) · 片上 4-Bank-Group L1 (32B/Line) 与双 ACC 零落盘排布", 13, "#FFFFFF", "bold"))

    bg_rows = [
        ("BG0 (Line 0..2047)", "[0..32) 1KB: Tile 0 读输入 X  ──(跨层事件偏序隔离后复用)──▶  Tile 1 写输出 Y", "#DBEAFE", "#2563EB"),
        ("BG1 (Line 2048..4095)", "[2048..2176) 4KB: Tile 0 载入分形 W1 ──(EVT 7 WAR 隔离)──▶ Tile 1 覆写 W2", "#FEF3C7", "#D97706"),
        ("BG2 (Line 4096..6143)", "[4096..4128) 1KB: relu1_out 原地驻留 (keep_in_l1=True, 0 DDR 往返!)", "#BBF7D0", "#16A34A"),
        ("BG3 (Line 6144..8191)", "[6144..6160) Bias/Scale/ZP (EVT 8 复用)  |  [6160..6192) Tile 1 残差输入 X", "#F3E8FF", "#9333EA"),
    ]
    for b_i, (btitle, bdesc, bfill, bstk) in enumerate(bg_rows):
        by = 426 + b_i * 54
        p.append(rect(36, by, 556, 46, bfill, bstk, rx=6, sw=1.3))
        p.append(txt(48, by + 18, btitle, 11, "#0F172A", "bold", "start"))
        p.append(txt(48, by + 36, bdesc, 10, "#1E293B", "normal", "start"))

    # Dual ACC Bank bar at bottom of Q3
    p.append(rect(36, 646, 270, 74, "#FFFFFF", "#16A34A", rx=6, sw=1.4))
    p.append(txt(171, 668, "ACC_BANK0 (16 KB · acc_bank_id=0)", 11, "#166534", "bold"))
    p.append(txt(171, 688, "承载 Tile 0 (fc1) INT32 乘加", 10, "#334155"))
    p.append(txt(171, 706, "PPU 排空至 BG2[4096..4128)", 10, "#15803D", "bold"))

    p.append(rect(322, 646, 270, 74, "#FFFFFF", "#2563EB", rx=6, sw=1.4))
    p.append(txt(457, 668, "ACC_BANK1 (16 KB · acc_bank_id=1)", 11, "#1E40AF", "bold"))
    p.append(txt(457, 688, "承载 Tile 1 (fc2) INT32 乘加", 10, "#334155"))
    p.append(txt(457, 706, "与 Bank0 物理隔离，免排空清零等待", 10, "#1D4ED8", "bold"))

    # === QUADRANT 4 (Bottom-Right): 3.2c 5-Pipe Async Event Stitching Timeline ===
    p.append(rect(628, 384, 592, 350, "#FFF7ED", "#EA580C", rx=10, sw=1.6))
    p.append(rect(628, 384, 592, 30, "#EA580C", "#EA580C", rx=10))
    p.append(txt(924, 404, "Step 4 (3.2c) · 五管道并发时间轴与 EVT[0..15] 统一干涉图着色 (SW-ECO-01)", 12.5, "#FFFFFF", "bold"))

    # Pipe lanes
    lanes = [
        ("TMA_LD", 436),
        ("MXU", 494),
        ("PPU", 552),
        ("TMA_ST", 610),
    ]
    for lname, ly in lanes:
        p.append(rect(642, ly, 68, 42, "#FFEDD5", "#FB923C", rx=5, sw=1.2))
        p.append(txt(676, ly + 25, lname, 11, "#9A3412", "bold"))
        p.append(line(712, ly + 21, 1202, ly + 21, "#CBD5E1", 1.1, "", "4,3"))

    # Tile 0 ops
    p.append(rect(720, 438, 118, 38, "#DBEAFE", "#2563EB", rx=5, sw=1.3))
    p.append(txt(779, 455, "LD X, W1, Aux1", 10, "#1E3A8A", "bold"))
    p.append(txt(779, 470, "SET EVT 0, 4", 9, "#1D4ED8"))

    p.append(rect(816, 496, 108, 38, "#FEF3C7", "#D97706", rx=5, sw=1.3))
    p.append(txt(870, 513, "Tile0 MXU(ACC0)", 10, "#92400E", "bold"))
    p.append(txt(870, 528, "SET EVT 2, 7", 9, "#B45309"))

    p.append(rect(896, 554, 114, 38, "#DCFCE7", "#16A34A", rx=5, sw=1.3))
    p.append(txt(953, 571, "Tile0 PPU→BG2", 10, "#166534", "bold"))
    p.append(txt(953, 586, "SET EVT 12, 8", 9, "#DC2626", "bold"))

    # Tile 1 ops
    p.append(rect(938, 438, 120, 38, "#DBEAFE", "#2563EB", rx=5, sw=1.3))
    p.append(txt(998, 455, "WAIT 7,8 · LD W2,X", 10, "#1E3A8A", "bold"))
    p.append(txt(998, 470, "SET EVT 0, 4", 9, "#1D4ED8"))

    p.append(rect(1024, 496, 110, 38, "#FEF3C7", "#D97706", rx=5, sw=1.3))
    p.append(txt(1079, 513, "WAIT 0,12 · MXU1", 10, "#92400E", "bold"))
    p.append(txt(1079, 528, "读 BG2 写 ACC1", 9, "#B45309"))

    p.append(rect(1082, 554, 96, 38, "#DCFCE7", "#16A34A", rx=5, sw=1.3))
    p.append(txt(1130, 571, "Tile1 PPU→BG0", 10, "#166534", "bold"))
    p.append(txt(1130, 586, "SET EVT 3", 9, "#15803D"))

    p.append(rect(1118, 612, 84, 38, "#F3E8FF", "#9333EA", rx=5, sw=1.3))
    p.append(txt(1160, 629, "WAIT 3 · ST Y", 10, "#581C87", "bold"))
    p.append(txt(1160, 644, "→ HALT", 9, "#7E22CE", "bold"))

    # Cross-tile red arrows
    p.append(line(924, 508, 938, 464, "#DC2626", 1.8, "url(#arr-red)"))
    p.append(line(1010, 566, 1024, 522, "#DC2626", 2.0, "url(#arr-red)"))

    # Legend / GateReport summary box at bottom of Q4
    p.append(rect(642, 662, 564, 58, "#FFFFFF", "#EA580C", rx=6, sw=1.3))
    p.append(txt(654, 682, "• EVT[0..15] 统一干涉图着色：本例同构 GEMM 链复用 → EVT[0,2,3,4] (异构并发重叠严禁复用)", 9.8, "#334155", "normal", "start"))
    p.append(txt(654, 700, "• 跨 Tile RAW/WAR → EVT 12/7/8 | max_line_end: 6,192/6,184L | HALT 前全归零 (9,920 B)", 9.8, "#9A3412", "bold", "start"))

    p.append('</svg>')
    return "\n".join(p)


def build_l1_spill_pingpong_svg() -> str:
    """Beyond-256KB L1 Multi-Tile pp_xor Ping-Pong & DDR Arena Lifetime Coloring SVG."""
    w, h = 1240, 440
    p = _svg_header(w, h)
    p.append(rect(20, 14, 1200, 52, "#0F172A", "#0F172A", rx=10))
    p.append(txt(620, 38, "超 256 KB L1 边界场景机制：pp_xor 位异或双缓冲流水重叠 + 片外 DDR Arena 生命周期着色复用", 17, "#FFFFFF", "bold"))
    p.append(txt(620, 56, "单层放不下时靠 pp_xor 掩盖块间 DMA 搬运；层间放不下时靠 EXT_BASE[1] 区间着色压缩峰值 arena_size", 11, "#CBD5E1"))

    # Left Panel: pp_xor Ping-Pong
    p.append(rect(20, 80, 590, 342, "#EFF6FF", "#2563EB", rx=10, sw=1.6))
    p.append(rect(20, 80, 590, 30, "#2563EB", "#2563EB", rx=10))
    p.append(txt(315, 100, "① 块内双缓冲：L1Slice(base_line=0x0000, pp_xor=0x0400) 零重叠乒乓", 13, "#FFFFFF", "bold"))

    # Address partition box
    p.append(rect(36, 122, 558, 78, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
    p.append(txt(48, 142, "SW-ECO-02 充要式: (a ^ b) < (pp_xor & -pp_xor)  [a=base, b=base+count-1]", 9.5, "#1E40AF", "bold", "start"))
    p.append(rect(48, 152, 260, 36, "#DBEAFE", "#2563EB", rx=5, sw=1.4))
    p.append(txt(178, 174, "Ping 槽: 0x0000..0x01FF (bit10 = 0)", 11, "#1E3A8A", "bold"))
    p.append(rect(322, 152, 260, 36, "#FEF3C7", "#D97706", rx=5, sw=1.4))
    p.append(txt(452, 174, "Pong 槽: 0x0400..0x05FF (bit10 = 1)", 11, "#92400E", "bold"))

    # 3-step pipeline overlap
    p.append(rect(36, 212, 558, 194, "#FFFFFF", "#2563EB", rx=6, sw=1.3))
    p.append(txt(48, 232, "TMA_LD 后台预取与 MXU 前台乘加重叠时间轴（@AGU 每轮自动异或切换）：", 11, "#0F172A", "bold", "start"))

    p.append(rect(48, 250, 74, 42, "#EFF6FF", "#60A5FA", rx=4))
    p.append(txt(85, 275, "TMA_LD", 11, "#1D4ED8", "bold"))
    p.append(rect(48, 306, 74, 42, "#FFFBEB", "#FBBF24", rx=4))
    p.append(txt(85, 331, "MXU", 11, "#B45309", "bold"))

    # Step boxes
    p.append(rect(134, 250, 134, 42, "#DBEAFE", "#2563EB", rx=5, sw=1.3))
    p.append(txt(201, 269, "预取 Tile 0 → Ping", 10, "#1E3A8A", "bold"))
    p.append(txt(201, 284, "SET EVT 0", 9, "#2563EB"))

    p.append(rect(280, 250, 140, 42, "#FEF3C7", "#D97706", rx=5, sw=1.3))
    p.append(txt(350, 269, "预取 Tile 1 → Pong", 10, "#92400E", "bold"))
    p.append(txt(350, 284, "与算 Tile 0 并行!", 9, "#B45309", "bold"))

    p.append(rect(280, 306, 140, 42, "#DBEAFE", "#2563EB", rx=5, sw=1.3))
    p.append(txt(350, 325, "MXU 算 Tile 0 (读 Ping)", 10, "#1E3A8A", "bold"))
    p.append(txt(350, 340, "算毕 SET EVT 1 放行重用", 9, "#15803D"))

    p.append(rect(432, 250, 148, 42, "#DBEAFE", "#2563EB", rx=5, sw=1.3))
    p.append(txt(506, 269, "WAIT 1 · 载 Tile 2→Ping", 10, "#1E3A8A", "bold"))
    p.append(txt(506, 284, "零踩踏复用 Ping 槽", 9, "#2563EB"))

    p.append(rect(432, 306, 148, 42, "#FEF3C7", "#D97706", rx=5, sw=1.3))
    p.append(txt(506, 325, "MXU 算 Tile 1 (读 Pong)", 10, "#92400E", "bold"))
    p.append(txt(506, 340, "DMA 耗时被计算掩盖", 9, "#B45309", "bold"))

    p.append(txt(315, 374, "L1Slice: base < (base^pp_xor) | AGU_INIT 异相消费者允许 init_l1 = base^pp_xor", 9.0, "#1E40AF", "bold"))
    p.append(txt(315, 392, "跨BG示例: 256KB BG1(0x0800)↔BG2(0x1000) pp_xor=0x1800 | 512KB 0x1000↔0x2000 pp_xor=0x3000", 8.8, "#475569"))

    # Right Panel: DDR Arena Lifetime Coloring
    p.append(rect(630, 80, 590, 342, "#FAF5FF", "#9333EA", rx=10, sw=1.6))
    p.append(rect(630, 80, 590, 30, "#9333EA", "#9333EA", rx=10))
    p.append(txt(925, 100, "② 层间大张量溢出：EXT_BASE[1] 片外 DDR Arena 生命周期着色复用", 13, "#FFFFFF", "bold"))

    p.append(rect(646, 122, 558, 284, "#FFFFFF", "#C084FC", rx=6, sw=1.3))
    p.append(txt(658, 144, "示例：3 个 128 KB 层间特征图 (T1, T2, T3 > 256 KB L1)，按活跃区间 [birth, death] 着色：", 10, "#581C87", "bold", "start"))

    # Y-axis DDR offset blocks
    p.append(rect(658, 166, 112, 76, "#DCFCE7", "#16A34A", rx=5, sw=1.3))
    p.append(txt(714, 198, "偏移 0..128 KB", 11, "#166534", "bold"))
    p.append(txt(714, 218, "(Color Slot A)", 10, "#15803D"))

    p.append(rect(658, 254, 112, 76, "#FFE4E6", "#E11D48", rx=5, sw=1.3))
    p.append(txt(714, 286, "偏移 128..256 KB", 11, "#9F1239", "bold"))
    p.append(txt(714, 306, "(Color Slot B)", 10, "#BE123C"))

    # Lifetimes across Op1 -> Op2 -> Op3 -> Op4
    p.append(rect(786, 166, 190, 76, "#BBF7D0", "#16A34A", rx=6, sw=1.5))
    p.append(txt(881, 198, "张量 T1 (128 KB)", 12, "#065F46", "bold"))
    p.append(txt(881, 218, "活跃期：Op1 写 → Op2 读毕死亡", 10, "#1E293B"))

    p.append(rect(890, 254, 196, 76, "#FECDD3", "#E11D48", rx=6, sw=1.5))
    p.append(txt(988, 286, "张量 T2 (128 KB)", 12, "#881337", "bold"))
    p.append(txt(988, 306, "活跃期：Op2 写 → Op3 读 (与T1/T3重叠)", 10, "#1E293B"))

    p.append(rect(996, 166, 192, 76, "#86EFAC", "#15803D", rx=6, sw=1.6))
    p.append(txt(1092, 198, "张量 T3 (128 KB · 复用!)", 12, "#064E3B", "bold"))
    p.append(txt(1092, 218, "活跃期：Op3 写 → Op4 读 (复用 Slot A)", 10, "#1E293B"))

    p.append(rect(658, 346, 530, 46, "#F3E8FF", "#A855F7", rx=6, sw=1.2))
    p.append(txt(923, 366, "着色收益：未复用需 128 × 3 = 384 KB；T3 原地复用已释放的 T1 区间后", 11, "#581C87", "bold"))
    p.append(txt(923, 384, "峰值 NpubHeader.arena_size = 256 KB（节省 33.3% 片外运行时内存，且零生命周期踩踏）", 10, "#334155"))

    p.append('</svg>')
    return "\n".join(p)


def build_compiler_test_dimensions_svg() -> str:
    """6 Architectural Compiler Testing Dimensions & Dual-Layer Verification Defense SVG."""
    w, h = 1240, 490
    p = _svg_header(w, h)
    p.append(rect(20, 14, 1200, 52, "#0F172A", "#0F172A", rx=10))
    p.append(txt(620, 38, "离线编译器（3.2）六大总体架构测试维度与“研发白盒 ↔ 4.3/4.4 独立盲测”双层防线全景", 17, "#FFFFFF", "bold"))
    p.append(txt(620, 56, "从编译器总体架构风险出发划定 6 个必测维度，杜绝仅测局部冒烟或脱离硬件并发语义的空心验证", 11, "#CBD5E1"))

    # Top pipeline spine
    stages = [
        (24, 212, "上游 ONNX + 校准集", "#F1F5F9", "#64748B"),
        (264, 212, "3.2a 图融合/切分/PTQ", "#DBEAFE", "#2563EB"),
        (504, 212, "3.2b+3.1 全局调度/分块", "#DCFCE7", "#16A34A"),
        (744, 212, "3.2c 缝合/静态零死锁", "#FFEDD5", "#EA580C"),
        (984, 232, ".npub → 3.3 Runtime/RTL", "#F3E8FF", "#9333EA"),
    ]
    for idx, (sx, sw_box, slbl, sfill, sstk) in enumerate(stages):
        p.append(rect(sx, 80, sw_box, 36, sfill, sstk, rx=6, sw=1.5))
        p.append(txt(sx + sw_box / 2, 103, slbl, 12, "#0F172A", "bold"))
        if idx < 4:
            p.append(line(sx + sw_box + 2, 98, stages[idx + 1][0] - 2, 98, "#334155", 1.8))

    # 6 Dimension cards (2 rows x 3 cols)
    dims = [
        (
            "维度 1 · 图变换与量化数值等价性",
            "#EFF6FF", "#2563EB", "#1E40AF",
            "• Layer A/B 融合前后算术位精确/余弦>0.9999",
            "• Union-Find 无环切分 & NPU↔CPU Row-Major",
            "• PTQ per_channel/per_tensor 掉点受控 (<1%)",
        ),
        (
            "维度 2 · 全局调度、分块几何与资源边界",
            "#F0FDF4", "#16A34A", "#166534",
            "• 6D 分形打包位序 & pp_xor 乒乓零进位混叠",
            "• 6 维 TacticBudget 裁剪 & pinned_roles 不漏不重",
            "• Joint DP 驻留择优 & DDR Arena 着色零踩踏",
        ),
        (
            "维度 3 · 5 管道异步并发与 16 槽事件安全",
            "#FFF7ED", "#EA580C", "#9A3412",
            "• 同区 L1 跨管道 RAW/WAR/WAW 必有事件偏序",
            "• 4-bit 计数器全程 <=15 防回绕，HALT 前全归零",
            "• 两遍 Shadow CSR LICM 消冗余且不越同步屏障",
        ),
        (
            "维度 4 · ISA 单源编码与跨 SKU 零重编确定性",
            "#FAF5FF", "#9333EA", "#6B21A8",
            "• 39 条指令编解码往返一致、rsvd==0、禁写只读 G0",
            "• 同输入编译 .npub 主载荷 SHA-256 100% 确定性",
            "• 同一 .npub 跨 PHYS_K0=8/4/2 硬件折叠 0-ULP",
        ),
        (
            "维度 5 · 全异常面负面故障注入与防御拦截",
            "#FEF2F2", "#DC2626", "#991B1B",
            "• 覆盖损坏模型/动态维/成环图/OOM/死锁/越界",
            "• 23/23 CompilerError 稳定错误码 100% 精准触发",
            "• 严禁对非法输入静默放行或产出带病 .npub",
        ),
        (
            "维度 6 · 真磁盘 CLI → C Runtime → RTL 闭环",
            "#ECFEFF", "#0891B2", "#155E75",
            "• 真文件 .onnx → npuc → .npub → C 加载器验双 CRC",
            "• 禁止仅在 Python 内存拆包绕过 npub_loader.h",
            "• PV == Verilator RTL (及 KV260 实板) 端到端闭环",
        ),
    ]
    for i, (dtitle, dfill, dstk, dhdr, b1, b2, b3) in enumerate(dims):
        col = i % 3
        row = i // 3
        dx = 24 + col * 402
        dy = 132 + row * 124
        p.append(rect(dx, dy, 388, 110, dfill, dstk, rx=8, sw=1.5))
        p.append(txt(dx + 14, dy + 23, dtitle, 12, dhdr, "bold", "start"))
        p.append(txt(dx + 14, dy + 48, b1, 10, "#1E293B", "normal", "start"))
        p.append(txt(dx + 14, dy + 70, b2, 10, "#1E293B", "normal", "start"))
        p.append(txt(dx + 14, dy + 92, b3, 10, "#1E293B", "normal", "start"))

    # Bottom dual-layer verification bar
    p.append(rect(24, 388, 584, 84, "#F8FAFC", "#2563EB", rx=8, sw=1.6))
    p.append(txt(40, 412, "第一层防线 · 编译器团队契约与白盒自测（快速守住接口不变量）", 12, "#1E40AF", "bold", "start"))
    p.append(txt(40, 434, "• sw/compiler/ir/test_ir_contracts.py (TC-IR-01..10 跨阶段冻结契约自测)", 10, "#334155", "normal", "start"))
    p.append(txt(40, 454, "• sw/compiler/test_p1_compiler.py & tests/test_32{a,b,c}_*.py (Pass 白盒回归)", 10, "#334155", "normal", "start"))

    p.append(rect(632, 388, 584, 84, "#FFF7ED", "#EA580C", rx=8, sw=1.6))
    p.append(txt(648, 412, "第二层防线 · 测试组零同源独立盲测（物理隔离，防同源共错）", 12, "#9A3412", "bold", "start"))
    p.append(txt(648, 434, "• 4.3 编译器 QA (verif/docs/4.3_compiler_qa_lld.md)：23/23 负面轰炸 + 调度最优性 + Fuzz", 10, "#334155", "normal", "start"))
    p.append(txt(648, 454, "• 4.4 系统 E2E QA (verif/docs/4.4_sys_e2e_qa_lld.md)：真磁盘 CLI → C Runtime → RTL 0-ULP", 10, "#334155", "normal", "start"))

    p.append('</svg>')
    return "\n".join(p)


def build_l1_bank_interleaving_svg() -> str:
    p = _svg_header(1240, 680)
    a, R, T, L = p.append, rect, txt, line
    a(T(620, 26, "L1 物理 Sub-Bank 交织机理：原始 Row-Major 物理错位 vs 两级译码 vs 6D 分形 1 拍并读", 15, "#0F172A", "bold"))
    a(T(620, 46, "BG1 (64KB = 2,048 Lines) = 4 × 单口 6T SRAM 子体 (SB0..SB3，每条宽 32B [2×16B] × 512 行 = 16KB)；R0..R7 指微块 k0 内 8 个单行", 10.5, "#475569"))

    # === Column 1: Raw Physical Problem (Row-Major vs Vertical 8x16B Read) ===
    a(R(20, 60, 420, 602, "#FEF2F2", "#FCA5A5", 10, 1.5))
    a(T(230, 81, "1. 最原始矛盾：Row-Major 按行横铺 vs MXU 按列竖取", 11.8, "#991B1B", "bold"))

    a(R(32, 92, 396, 66, "#FFFFFF", "#FCA5A5", 6, 1.1))
    a(T(42, 110, "• MXU 算 c_0 首拍需：同列块 n0 的 8 个单行 R0n0..R7n0 (8×16B=128B)", 8.9, "#991B1B", "bold", "start"))
    a(T(42, 128, "• 单口 SB0..3 硬约束：每条每拍限读 1 行(32B)，须 4 条同拍并读才达 128B", 8.7, "#334155", "normal", "start"))
    a(T(42, 146, "• Row-Major 真实物理排布（以 N=128 即每行 n0..n7 共 128B 为例）：", 8.8, "#B91C1C", "bold", "start"))

    sx, sy, rh, hw = 58, 188, 32, 43
    for i in range(4):
        cx = sx + i * 94
        a(R(cx, 166, 86, 20, "#FEE2E2", "#DC2626", 3, 1.0))
        a(T(cx + hw, 180, f"SB{i} (L%4={i})", 8.8, "#991B1B", "bold"))
        a(R(cx, sy, 86, 160, "#FFFFFF", "#FCA5A5", 3, 1.2))

    raw_rows = [
        ("r0", "R0", False),
        ("r1", "R1", False),
        ("r2", "R2", False),
        ("r3..6", "R3..6", True),
        ("r7", "R7", False),
    ]
    for idx, (rlbl, rtag, is_dots) in enumerate(raw_rows):
        ry = sy + idx * rh
        a(T(35, ry + 20, rlbl, 7.8 if is_dots else 8.8, "#7F1D1D", "bold"))
        for c in range(4):
            cx = sx + c * 94
            is_sb0 = c == 0
            a(R(cx + 1, ry + 1, 41.5, 30, "#FECACA" if is_sb0 else "#F1F5F9", "#CBD5E1", 2, 0.8))
            a(R(cx + 43.5, ry + 1, 41.5, 30, "#FEF3C7" if is_sb0 else "#F8FAFC", "#CBD5E1", 2, 0.8))
            if is_dots:
                lt = "R3..6n0" if is_sb0 else f"n{c*2}闲"
                rt = "n1(弃)" if is_sb0 else f"n{c*2+1}闲"
            else:
                lt = f"{rtag}n0" if is_sb0 else f"{rtag}n{c*2}"
                rt = f"{rtag}n1(弃)" if is_sb0 else f"{rtag}n{c*2+1}"
            a(T(cx + 21.5, ry + 20, lt, 7.6 if is_dots else 8.4, "#991B1B" if is_sb0 else "#94A3B8", "bold" if is_sb0 else "normal"))
            a(T(cx + 64.5, ry + 20, rt, 7.4 if is_dots else 7.6, "#92400E" if is_sb0 else "#94A3B8"))

    a(R(sx, sy - 1, 43.5, 162, "none", "#DC2626", 3, 2.0, "4,2"))
    a(L(52, sy + 4, 52, sy + 154, "#DC2626", 1.6, "url(#arr-red)", "3,2"))
    a(T(230, 365, "↑ 红框 R0n0..R7n0 全叠在单条 SB0 (r0..r7)，SB1..3 闲置 → 串行 8 拍 (12.5%)!", 8.6, "#B91C1C", "bold"))

    a(R(32, 376, 396, 44, "#FFFBEB", "#F59E0B", 6, 1.1))
    a(T(42, 393, "前例 B[64,64] (N=64，仅 n0..n3 共 64B/行)：R0 占 SB0..1，R1 折入 r0 的 SB2..3", 8.4, "#92400E", "bold", "start"))
    a(T(42, 410, "→ 8 个 n0 分叠在 SB0(偶行) 与 SB2(奇行) 各 4 层，SB1/3 仍闲，串行 4 拍 (25%)", 8.4, "#78350F", "normal", "start"))

    a(R(32, 430, 396, 220, "#FFFFFF", "#FCA5A5", 8, 1.2))
    for y, s, h, col in [
        (450, "三重底层物理死结：", 1, "#991B1B"),
        (472, "① 半行粒度浪费（50% 捎带丢弃）：", 1, "#991B1B"),
        (490, "单次最小读 1 Line=32B，取左半 16B R_in0 时右半 16B R_in1 被迫丢弃", 0, "#334155"),
        (514, "② 单口子体竖向撞车（有效带宽跌至 12.5% ~ 25%）：", 1, "#991B1B"),
        (532, "N=128 时 8 行全叠 SB0 串行 8 拍(16B/c)；N=64 叠 4 行串行 4 拍(32B/c)", 0, "#334155"),
        (556, "③ 靠堆硬件改 SRAM 结构行不通：", 1, "#991B1B"),
        (574, "• 换真双口/多口 8T/10T SRAM → 存储面积直接膨胀 1.9× ~ 2.2×", 0, "#334155"),
        (592, "• 改纯低 4 位 line_addr[3:0] 全交织 → M3/M4 锁步争抢，吞吐腰斩 50%", 0, "#334155"),
        (618, "破局唯一解：硬件维持单口 6T，离线把 R0..R7 的 n0 横铺进同一排 r0!", 1, "#15803D"),
    ]:
        a(T(42, y, s, 9.5 if y == 450 else (9.1 if h else 8.8), col, "bold" if h else "normal", "start"))

    # === Column 2: Two-Level Address Decoding (BG Isolation x SB Interleaving) ===
    a(R(462, 60, 316, 602, "#EFF6FF", "#93C5FD", 10, 1.5))
    a(T(620, 81, "2. 两级地址译码：BG 隔离 × SB 交织", 12, "#1E40AF", "bold"))
    a(T(620, 101, "line_addr[12:0] 切分（256KB = 8,192 Lines）", 9.5, "#1E3A8A"))
    for bx, bw, f, st, t1, t2, tc in [
        (480, 76, "#DBEAFE", "#2563EB", "[12:11]", "BG0..3", "#1E40AF"),
        (560, 124, "#F1F5F9", "#475569", "[10:2]", "row 0..511", "#0F172A"),
        (688, 72, "#DCFCE7", "#16A34A", "[1:0]", "SB0..3", "#166534"),
    ]:
        a(R(bx, 120, bw, 52, f, st, 4, 1.4))
        a(T(bx + bw / 2, 141, t1, 10, tc, "bold"))
        a(T(bx + bw / 2, 161, t2, 9.5, tc))

    a(R(480, 190, 280, 82, "#FFFFFF", "#93C5FD", 6, 1.1))
    a(T(492, 212, "高 2 位 [12:11]：4-BG 物理通道隔离", 9.5, "#1E40AF", "bold", "start"))
    a(T(492, 234, "M3(A) / M4(B) / M5·6(PPU) / M0·1(TMA)", 9.0, "#334155", "normal", "start"))
    a(T(492, 254, "分驻不同 BG，多端口同拍零争抢并发", 9.0, "#334155", "normal", "start"))

    for i, (t1, t2, f, st) in enumerate([
        ("BG0 (64KB)", "Port M3 · A", "#DBEAFE", "#2563EB"),
        ("BG1 (64KB)", "Port M4 · B", "#DCFCE7", "#16A34A"),
        ("BG2 (64KB)", "M5/M6 · PPU", "#F3E8FF", "#7C3AED"),
        ("BG3 (64KB)", "M0/M1 · TMA", "#FEF3C7", "#D97706"),
    ]):
        by = 290 + i * 50
        a(R(484, by, 272, 40, f, st, 5, 1.2))
        a(T(538, by + 25, t1, 9.5, "#0F172A", "bold"))
        a(T(692, by + 25, t2, 9.5, "#334155"))

    a(R(480, 504, 280, 72, "#F8FAFC", "#475569", 6, 1.4))
    a(T(620, 530, "9 × 16 Crossbar 全互联仲裁", 10.5, "#0F172A", "bold"))
    a(T(620, 554, "低 2 位 [1:0] 组内交织 → 4 条 SB 同拍并读", 9.3, "#15803D", "bold"))

    a(R(480, 592, 280, 56, "#ECFDF5", "#86EFAC", 6, 1.2))
    a(T(620, 614, "硬件组读条件：首址 line_addr[1:0] == 2'b00", 9.2, "#166534", "bold"))
    a(T(620, 634, "连续 4 条 Line 必一对一落入 SB0, SB1, SB2, SB3", 8.8, "#15803D"))

    a(L(440, 340, 462, 340, "#2563EB", 2.0, "url(#arr-blue)"))
    a(L(778, 340, 800, 340, "#16A34A", 2.0, "url(#arr-green)"))

    # === Column 3: 6D Fractal Packing Closed-Loop ===
    a(R(800, 60, 420, 602, "#F0FDF4", "#86EFAC", 10, 1.5))
    a(T(1010, 81, "3. 闭环：6D 分形将 R0..R7 的 n0 横铺进同一排 r0", 11.8, "#166534", "bold"))

    a(R(812, 92, 396, 52, "#FFFFFF", "#86EFAC", 6, 1.1))
    a(T(822, 111, "• 离线打包规则：将同列块 n0 相邻两单行 (2×16B) 拼满 1 条 32B Line", 8.9, "#166534", "bold", "start"))
    a(T(822, 130, "• 1 个 8×16 微块 (R0..R7 × n0 = 128B) 化成连续 L0..L3 横铺 SB0..SB3", 8.8, "#334155", "normal", "start"))

    rsx, rsy = 838, 180
    for i in range(4):
        cx = rsx + i * 94
        a(R(cx, 158, 86, 20, "#DCFCE7", "#16A34A", 3, 1.0))
        a(T(cx + hw, 172, f"SB{i} (L%4={i})", 8.8, "#166534", "bold"))
        a(R(cx, rsy, 86, 180, "#FFFFFF", "#86EFAC", 3, 1.2))

    a(T(819, rsy + 22, "r0", 9.5, "#166534", "bold"))
    for c in range(4):
        cx = rsx + c * 94
        a(R(cx + 1, rsy + 1, 41.5, 34, "#BBF7D0", "#16A34A", 2, 1.0))
        a(R(cx + 43.5, rsy + 1, 41.5, 34, "#BBF7D0", "#16A34A", 2, 1.0))
        a(T(cx + 21.5, rsy + 22, f"R{c*2}n0", 8.5, "#14532D", "bold"))
        a(T(cx + 64.5, rsy + 22, f"R{c*2+1}n0", 8.5, "#14532D", "bold"))
    a(R(rsx - 3, rsy - 2, 374, 40, "none", "#15803D", 5, 2.4))

    for r in (1, 2, 3):
        ry = rsy + r * 36
        a(T(819, ry + 22, f"r{r}", 9.0, "#94A3B8"))
        for c in range(4):
            cx = rsx + c * 94
            a(R(cx + 1, ry + 1, 84, 34, "#F1F5F9", "#CBD5E1", 2, 0.8))
            a(T(cx + hw, ry + 22, f"R{c*2}..{c*2+1}n{r}", 8.2, "#64748B"))

    r4y = rsy + 144
    a(T(819, r4y + 22, "r4", 9.2, "#B45309", "bold"))
    for c in range(4):
        cx = rsx + c * 94
        a(R(cx + 1, r4y + 1, 41.5, 34, "#FEF3C7", "#D97706", 2, 0.9))
        a(R(cx + 43.5, r4y + 1, 41.5, 34, "#FEF3C7", "#D97706", 2, 0.9))
        a(T(cx + 21.5, r4y + 22, f"R{8+c*2}n0", 8.0, "#92400E", "bold"))
        a(T(cx + 64.5, r4y + 22, f"R{9+c*2}n0", 8.0, "#92400E", "bold"))

    a(T(1010, 380, "↑ r0 (L0..3)：Port M4 单拍横向并读 4 条 SB = 128 B/cyc (100% 有效!)", 9.0, "#15803D", "bold"))
    a(T(1010, 400, "↑ r4 (N=64 跨+16L；N=128 则落 r8 跨+32L)：微块 k1 (R8..15)，[1:0]=2'b00", 8.6, "#B45309", "bold"))

    a(R(812, 430, 396, 220, "#FFFFFF", "#86EFAC", 8, 1.2))
    for y, s, col, wt in [
        (452, "闭环收益（0% 冲突 · 0 废字节 · 0 转置开销）：", "#166534", "bold"),
        (478, "• 消除半行浪费：每条 32B Line 左右两半全属 n0，有效字节 100%", "#334155", "normal"),
        (502, "• 消除竖向撞车：R0..R7 横铺 SB0..SB3 同一行 r0，单拍并读 128B", "#334155", "normal"),
        (526, "• 任意 N 跨步对齐：内层 k+1 跨 4×Nt Lines，首址 [1:0] 恒为 2'b00", "#334155", "normal"),
        (550, "• 外层换列对齐：换列 n+1 首址 +4 Lines (落 r1)，同样 2'b00 零冲突", "#334155", "normal"),
        (574, "• 零片上转置阵列：IBUF_B 固定线序直喂 256×mac_pe，面积零膨胀", "#334155", "normal"),
        (606, "实测有效读带宽：16~32 B/c (12.5%~25%) ──▶ 128 B/c (100% 满载)", "#15803D", "bold"),
    ]:
        a(T(822, y, s, 9.5 if y == 452 else 8.9, col, wt, "start"))

    a("</svg>")
    return "\n".join(p)


def build_gemm_pipeline_slicing_svg() -> str:
    p = _svg_header(1240, 1032)
    a, R, T, L = p.append, rect, txt, line

    # Top Title Banner
    a(R(20, 14, 1200, 54, "#0F172A", "#0F172A", 10))
    a(T(620, 38, "单条 MXU_GEMM 进核执行全景：A/B 不对称二维切分与 L1→L0→MXU→ACC→PPU 流水", 17, "#FFFFFF", "bold"))
    a(T(620, 58, "示例：C[16, 64] = A[16, 64] × B[64, 64]（INT8 输入 / INT32 累加，m_tiles=1, k_tiles=8, n_tiles=4，单指令硬件全自动微块展开）", 11, "#CBD5E1"))

    # === BAND 1: 2D Matrix Shapes & Slicing Geometry (A x B = C) ===
    a(R(20, 80, 1200, 372, "#F8FAFC", "#CBD5E1", 10, 1.5))
    a(R(20, 80, 1200, 30, "#E2E8F0", "#CBD5E1", 10, 1.2))
    a(T(620, 100, "① 二维矩阵几何切分与 L1 存储排布：为何 A 保持 Row-Major 而 B 必须 6D 分形？", 13, "#0F172A", "bold"))

    # Left Card: Matrix A[16, 64] (1x8 horizontal matrix shape)
    a(R(32, 120, 324, 320, "#EFF6FF", "#93C5FD", 8, 1.5))
    a(T(194, 142, "A[16, 64] · 1,024 B = 32 Lines（BG0）", 11.5, "#1E40AF", "bold"))
    a(T(194, 161, "逻辑切分：1×8 个 16×8 微块（a_0..a_7，各 128 B）", 9.2, "#1E3A8A"))
    a(T(206, 184, "K = 64 (8 × 8)", 9.5, "#1D4ED8", "bold"))
    a(T(53, 224, "M=16", 8.8, "#1E40AF", "bold"))
    for i in range(8):
        ax = 74 + i * 33
        a(R(ax, 194, 31, 54, "#BFDBFE" if i == 0 else "#DBEAFE", "#2563EB", 3, 1.5 if i == 0 else 1.1))
        a(T(ax + 15.5, 216, f"a_{i}", 9.0, "#1E3A8A", "bold"))
        a(T(ax + 15.5, 236, "16×8", 7.5, "#334155"))
    a(R(44, 262, 300, 166, "#FFFFFF", "#93C5FD", 6, 1.1))
    for y, s, sz, col, wt in [
        (284, "存储格式：标准 2D Row-Major (64B=2L/行)", 9.5, "#1E40AF", "bold"),
        (308, "• 无需离线重排：总重 1 KB < IBUF_A (2 KB)", 9.2, "#334155", "normal"),
        (332, "• Port M3 连续 8 拍 × 128 B/c 一次性装入", 9.2, "#334155", "normal"),
        (356, "• IBUF_A 片上 Corner-Turning 切片供数", 9.2, "#1D4ED8", "bold"),
        (380, "• 算 c_0..c_3 期间片内复用 4 次", 9.2, "#334155", "normal"),
        (404, "• C12 后 Port M3 = 0 次再读 L1", 9.2, "#15803D", "bold"),
    ]:
        a(T(54, y, s, sz, col, wt, "start"))

    a(T(370, 272, "×", 18, "#334155", "bold"))

    # Center Card: Matrix B[64, 64] (8x4 2D matrix slicing grid + Outer N / Inner K description)
    a(R(384, 120, 492, 320, "#FFFBEB", "#F59E0B", 8, 1.6))
    a(T(630, 142, "B[64, 64] · 4,096 B = 128 Lines（BG1，6D 分形）", 11.5, "#92400E", "bold"))
    a(T(630, 161, "逻辑切分：8×4 = 32 个 8×16 微块 b_{k,n}（各 128 B = 4 Lines）", 9.2, "#78350F"))
    a(T(522, 180, "外部循环 N : n0 → n1 → n2 → n3", 8.8, "#DC2626", "bold"))
    for ci in range(4):
        cx = 434 + ci * 45
        a(T(cx + 20.5, 196, f"n{ci}", 8.8, "#991B1B" if ci == 0 else "#92400E", "bold"))
    a(L(396, 208, 396, 372, "#DC2626", 1.6, "url(#arr-red)"))
    for ri in range(8):
        ry = 204 + ri * 22
        a(T(414, ry + 13, f"k{ri}", 8.2, "#991B1B" if ri == 0 else "#78350F", "bold"))
        for ci in range(4):
            cx = 434 + ci * 45
            c_fill = "#FEE2E2" if ci == 0 else ("#FDE68A" if ri == 0 else "#FEF3C7")
            c_stk = "#DC2626" if ci == 0 else "#D97706"
            a(R(cx, ry, 41, 18, c_fill, c_stk, 2, 1.1 if ci == 0 else 0.85))
            a(T(cx + 20.5, ry + 13, f"({ri},{ci})", 7.8, "#991B1B" if ci == 0 else "#78350F", "bold" if ci == 0 else "normal"))
    a(R(431, 201, 47, 178, "none", "#DC2626", 4, 1.8, "4,2"))

    a(R(620, 174, 244, 210, "#FFFFFF", "#F59E0B", 6, 1.2))
    for y, s, sz, col, wt in [
        (194, "微块遍历序（外部 N → 内部 K）：", 9.3, "#991B1B", "bold"),
        (215, "• 外部循环是 N：n0 → n1 → n2 → n3", 8.8, "#1E293B", "bold"),
        (236, "• 内部循环是 K：k0 → k7 (红框纵向)", 8.8, "#DC2626", "bold"),
        (257, "• 先归约完 n0 整列得 c_0，再换列 n1", 8.6, "#334155", "normal"),
        (282, "L1 6D 分形排布与零冲突跨步：", 9.3, "#92400E", "bold"),
        (303, "• 单块 2×16B K 子行拼满 32B Line", 8.6, "#334155", "normal"),
        (324, "• 内层 k+1 纵向跨步 +16L (4×Nt)", 8.6, "#334155", "normal"),
        (345, "• 外层换列 n+1 首址偏移 +4 Lines", 8.6, "#334155", "normal"),
        (366, "• 首址低 2 位恒 2'b00 · M4 128B/c", 8.6, "#15803D", "bold"),
    ]:
        a(T(630, y, s, sz, col, wt, "start"))

    a(R(396, 394, 468, 34, "#FEF3C7", "#F59E0B", 5, 1.0))
    a(T(630, 415, "注：Gen-1 IBUF_B 2×1KB / Iter-1 2×128B 均需 Port M4 单拍 4-Line 乒乓预取", 8.8, "#78350F", "bold"))

    a(T(890, 272, "=", 18, "#334155", "bold"))

    # Right Card: Matrix C[16, 64] (1x4 output column blocks)
    a(R(904, 120, 304, 320, "#F0FDF4", "#86EFAC", 8, 1.5))
    a(T(1056, 142, "C[16, 64] · 4 个输出列块", 11.5, "#166534", "bold"))
    a(T(1056, 161, "INT32 单块 1 KB (共 4 KB) → PPU 后 INT8 1 KB", 8.8, "#15803D"))
    a(T(1070, 184, "N = 64 (4 × 16)", 9.5, "#15803D", "bold"))
    a(T(925, 224, "M=16", 8.8, "#166534", "bold"))
    for ci in range(4):
        cx = 948 + ci * 61
        a(R(cx, 194, 57, 54, "#BBF7D0" if ci == 0 else "#DCFCE7", "#16A34A", 4, 1.5 if ci == 0 else 1.1))
        a(T(cx + 28.5, 215, f"c_{ci}", 10.0, "#14532D", "bold"))
        a(T(cx + 28.5, 236, "16×16", 8.2, "#166534"))
    a(R(916, 262, 280, 166, "#FFFFFF", "#86EFAC", 6, 1.1))
    for y, s, sz, col, wt in [
        (284, "外层循环 N：n_sub = 0 → 1 → 2 → 3", 9.3, "#166534", "bold"),
        (308, "• 内层循环 K：k_sub=0..7 累加至 PREG", 9.0, "#334155", "normal"),
        (332, "• k=7 完单拍快照至唯一 aux_reg (1KB)", 8.9, "#5B21B6", "bold"),
        (356, "• PREG 同沿清零即刻开算下一列 c_{n+1}", 8.9, "#334155", "normal"),
        (380, "• aux_reg 按 64B/c × 16 拍写单口 ACC", 8.9, "#B45309", "bold"),
        (404, "• PPU_STORE 融合量化回写 L1 BG2", 9.0, "#15803D", "bold"),
    ]:
        a(T(926, y, s, sz, col, wt, "start"))

    # === BAND 2: Explicit/Implicit Instruction Boundary & In-Core Hardware Pipeline ===
    a(R(20, 466, 1200, 174, "#F8FAFC", "#CBD5E1", 10, 1.5))
    a(R(20, 466, 1200, 28, "#E2E8F0", "#CBD5E1", 10, 1.2))
    a(T(620, 485, "② 三级存储显式 / 隐式指令边界与核内全自动流水（不暴露 L0 / PHYS_K0 进 ISA，同一 .npub 跨 SKU 通用）", 12.2, "#0F172A", "bold"))

    a(R(32, 502, 206, 126, "#EFF6FF", "#60A5FA", 7, 1.3, "4,2"))
    a(T(135, 520, "显式 TMA_LOAD_2D", 9.8, "#1E40AF", "bold"))
    a(R(44, 530, 182, 40, "#FFFFFF", "#94A3B8", 5, 1.1))
    a(T(135, 547, "DDR/L2 → Port M0 (32B/c)", 8.8, "#0F172A", "bold"))
    a(T(135, 563, "A 入 BG0 (32L) · B 入 BG1 (128L)", 8.2, "#475569"))
    a(R(44, 578, 182, 40, "#DBEAFE", "#2563EB", 5, 1.2))
    a(T(135, 595, "BG0 ‖ BG1 独立通道", 8.8, "#1E3A8A", "bold"))
    a(T(135, 611, "M3 / M4 各 128 B/cyc 组读", 8.2, "#1D4ED8"))

    a(L(238, 565, 258, 565, "#2563EB", 1.8, "url(#arr-blue)"))

    a(R(260, 502, 716, 126, "#FFF7ED", "#EA580C", 7, 1.5))
    a(T(618, 520, "单条 MXU_GEMM 硬件状态机全自动微块流水（M3 ‖ M4 同拍预取 → 3 级 mac_pe → 单拍快照后台排水）", 9.6, "#9A3412", "bold"))
    a(R(272, 530, 164, 88, "#FFFFFF", "#F59E0B", 5, 1.2))
    a(T(354, 549, "IBUF_A (2 KB)", 9.2, "#1E40AF", "bold"))
    a(T(354, 566, "装 1KB 常驻复用 4 遍", 8.3, "#334155"))
    a(T(354, 586, "IBUF_B 2×128B", 9.2, "#991B1B", "bold"))
    a(T(354, 603, "(G1:2×1KB) 乒乓预取", 8.2, "#475569"))

    a(L(436, 574, 452, 574, "#D97706", 1.6, "url(#arr)"))

    a(R(454, 530, 170, 88, "#FFFFFF", "#EA580C", 5, 1.2))
    a(T(539, 549, "MXU 16×8×16", 9.2, "#9A3412", "bold"))
    a(T(539, 567, "256 × mac_pe (D=3)", 8.5, "#334155"))
    a(T(539, 585, "S1 A/B → S2 乘 → S3 树", 8.3, "#475569"))
    a(T(539, 603, "PHYS_K0=8/4/2 折叠", 8.3, "#B45309", "bold"))

    a(L(624, 574, 640, 574, "#7C3AED", 1.6, "url(#arr-purple)"))

    a(R(642, 530, 162, 88, "#F5F3FF", "#7C3AED", 5, 1.2))
    a(T(723, 549, "PREG (1 KB, 1KB/c)", 9.0, "#5B21B6", "bold"))
    a(T(723, 567, "k=0..7 原地宽口累加", 8.3, "#334155"))
    a(T(723, 585, "↓ 1 拍快照 + 清零", 8.3, "#6D28D9", "bold"))
    a(T(723, 603, "唯一 aux_reg (1 KB)", 8.8, "#5B21B6", "bold"))

    a(L(804, 574, 820, 574, "#16A34A", 1.6, "url(#arr-green)"))

    a(R(822, 530, 142, 88, "#ECFDF5", "#16A34A", 5, 1.2))
    a(T(893, 549, "ACC_BANK0", 9.2, "#166534", "bold"))
    a(T(893, 567, "16 KB (256×512b)", 8.3, "#334155"))
    a(T(893, 585, "单口 512b 写口", 8.3, "#B45309", "bold"))
    a(T(893, 603, "1KB÷64B/c = 16拍!", 8.3, "#15803D", "bold"))

    a(L(976, 565, 996, 565, "#16A34A", 1.8, "url(#arr-green)"))

    a(R(998, 502, 210, 126, "#F0FDF4", "#16A34A", 7, 1.3, "4,2"))
    a(T(1103, 520, "显式 PPU_STORE", 9.8, "#166534", "bold"))
    a(R(1010, 530, 186, 40, "#FFFFFF", "#4ADE80", 5, 1.1))
    a(T(1103, 547, "单遍 64-bit 融合后处理", 8.8, "#166534", "bold"))
    a(T(1103, 563, "Bias → INT64乘移 → Act → Res", 8.0, "#334155"))
    a(R(1010, 578, 186, 40, "#DCFCE7", "#16A34A", 5, 1.2))
    a(T(1103, 595, "Port M6: 16B 半行+WSTRB", 8.6, "#14532D", "bold"))
    a(T(1103, 611, "写回 L1 BG2 (1,024 B INT8)", 8.2, "#15803D"))

    # === BAND 3: True Concurrent Port & Pipeline Overlap Timeline (Split 8-cyc Active + 8-cyc ACC Drain Wait) ===
    dy = 256
    a(R(20, 398 + dy, 1200, 364, "#F8FAFC", "#CBD5E1", 10, 1.5))
    a(T(620, 422 + dy, "③ 核内端口真并发与流水时间轴：8 拍取数/计算 vs 单口 ACC 16 拍写回限速 (mxu_top.sv)", 12.2, "#0F172A", "bold"))
    xs = [226, 290, 352, 476, 526, 650, 734, 818, 902, 986, 1110, 1206]
    c0, c2, c4, c10, c12, n0, c28, n1, c44, n2, n3, pe = xs
    for tx, tl in zip(xs, ("C0", "C2", "C4", "C10", "C12", "C20", "C28", "C36", "C44", "C52", "C60", "C89")):
        a(L(tx, 452 + dy, tx, 712 + dy, "#CBD5E1", 1.0, "", "3,3"))
        a(T(tx, 446 + dy, tl, 8.8, "#475569", "bold"))
    rys = [466 + dy, 518 + dy, 574 + dy, 626 + dy, 678 + dy]
    for ry, (rl, rc) in zip(rys, [
        ("FSM 主控", "#0F172A"),
        ("Port M3 (BG0→IBUF_A)", "#1E40AF"),
        ("Port M4 (BG1→IBUF_B)", "#991B1B"),
        ("MXU + PREG (16×8×16)", "#5B21B6"),
        ("aux_reg → ACC / PPU", "#166534"),
    ]):
        a(T(36, ry + 23, rl, 10, rc, "bold", "start"))

    def bar(y, x1, x2, f, st, s, tc, sz=8.8, dash="", sw=1.1):
        a(R(x1, y, x2 - x1 - (2 if x2 < pe else 0), 38, f, st, 4, sw, dash))
        a(T((x1 + x2) / 2, y + 23, s, sz, tc, "bold"))

    bar(rys[0], c0, c2, "#E2E8F0", "#64748B", "CHK", "#1E293B", 8.5)
    bar(rys[0], c2, c12, "#DBEAFE", "#2563EB", "MXU_FILL_A (C2..C11)", "#1E40AF", 9.5, "", 1.2)
    bar(rys[0], c12, n3, "#EDE9FE", "#7C3AED", "MXU_RUN (外层 N: n0 → n1 → n2 → n3，步进 II = max(T_comp=8, T_acc=16) = 16 拍)", "#5B21B6", 9.2, "", 1.2)
    bar(rys[0], n3, pe, "#DCFCE7", "#16A34A", "尾排(29拍)", "#166534", 8.2)

    bar(rys[1], c2, c10, "#93C5FD", "#1D4ED8", "8×4L 读发起 (装载 1KB)", "#0F172A", 9.0, "", 1.4)
    bar(rys[1], c10, c12, "#BFDBFE", "#2563EB", "锁存", "#1E3A8A", 8.5, "", 1.1)
    bar(rys[1], c12, n3, "#F0FDF4", "#86EFAC", "0 次 L1 读取（IBUF_A 2KB 容量内常驻 1KB 复用 4 遍）", "#15803D", 9.5, "4,3")

    a(R(c2 + 8, 558 + dy, 128, 15, "#FEF08A", "#CA8A04", 3, 1.0))
    a(T(c2 + 72, 569 + dy, "BG0 ‖ BG1 同拍并行!", 8.5, "#854D0E", "bold"))
    a(R(c2, rys[2], c4 - c2 - 2, 38, "#FCA5A5", "#DC2626", 4, 1.4))
    a(T((c2 + c4) / 2, rys[2] + 16, "预取", 8, "#7F1D1D", "bold"))
    a(T((c2 + c4) / 2, rys[2] + 30, "b0,b1", 7.5, "#7F1D1D"))
    bar(rys[2], c4, c12, "#FEE2E2", "#F87171", "Ping/Pong 就绪", "#991B1B", 8.5, "3,2", 1.0)
    bar(rys[2], c12, n0, "#FECACA", "#DC2626", "流取 8拍(128B/c)", "#7F1D1D", 8.4)
    bar(rys[2], n0, c28, "#FECACA", "#DC2626", "取 n1 (8拍)", "#7F1D1D", 8.3)
    bar(rys[2], c28, n1, "#FFF1F2", "#F87171", "等排空(8拍)", "#991B1B", 8.0, "3,2", 1.0)
    bar(rys[2], n1, c44, "#FECACA", "#DC2626", "取 n2 (8拍)", "#7F1D1D", 8.3)
    bar(rys[2], c44, n2, "#FFF1F2", "#F87171", "等排空(8拍)", "#991B1B", 8.0, "3,2", 1.0)
    bar(rys[2], n2, n3, "#FECACA", "#DC2626", "流取 n3 尾块", "#7F1D1D", 8.4)

    bar(rys[3], c12, n0, "#DDD6FE", "#7C3AED", "算 c_0 (8拍)", "#4C1D95", 8.8, "", 1.2)
    bar(rys[3], n0, c28, "#DDD6FE", "#7C3AED", "算 c_1 (8拍)", "#4C1D95", 8.4, "", 1.2)
    bar(rys[3], c28, n1, "#F5F3FF", "#A78BFA", "等aux空(8拍)", "#6D28D9", 7.9, "3,2", 1.0)
    bar(rys[3], n1, c44, "#DDD6FE", "#7C3AED", "算 c_2 (8拍)", "#4C1D95", 8.4, "", 1.2)
    bar(rys[3], c44, n2, "#F5F3FF", "#A78BFA", "等aux空(8拍)", "#6D28D9", 7.9, "3,2", 1.0)
    bar(rys[3], n2, n3, "#DDD6FE", "#7C3AED", "算 c_3 (8拍)", "#4C1D95", 8.8, "", 1.2)

    bar(rys[4], n0, n1, "#BBF7D0", "#16A34A", "c_0 写ACC (1KB÷64B=16拍瓶颈)", "#14532D", 8.1)
    bar(rys[4], n1, n2, "#BBF7D0", "#16A34A", "c_1 写ACC (1KB÷64B=16拍瓶颈)", "#14532D", 8.1)
    bar(rys[4], n2, n3, "#BBF7D0", "#16A34A", "c_2 写ACC(前8拍)", "#14532D", 8.3)
    bar(rys[4], n3, pe, "#86EFAC", "#15803D", "c_2尾8+c_3排21", "#14532D", 7.8)
    a(T(620, 742 + dy, "注：c_i 膨胀为 16×16×INT32=1KB，单口 ACC 写口仅 512b(64B/c) 需 16 拍排空唯一 aux_reg，故 T_comp=8 拍后停等 8 拍；K_t≥128 (T_comp≥16) 时 0 等待满载。", 8.6, "#475569"))
    a("</svg>")
    return "\n".join(p)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    outputs = [
        ("compiler_gemm_pipeline_slicing.svg", build_gemm_pipeline_slicing_svg()),
        ("compiler_l1_bank_interleaving.svg", build_l1_bank_interleaving_svg()),
        ("compiler_tiling_geometry.svg", build_tiling_geometry_svg()),
        ("compiler_kernel_arch_link.svg", build_compiler_kernel_arch_svg()),
        ("compiler_e2e_mlp_walkthrough.svg", build_e2e_mlp_walkthrough_svg()),
        ("compiler_l1_spill_pingpong.svg", build_l1_spill_pingpong_svg()),
        ("compiler_test_dimensions.svg", build_compiler_test_dimensions_svg()),
    ]
    for fname, content in outputs:
        out_p = ASSETS / fname
        out_p.write_text(content, encoding="utf-8")
        print(f"Generated {out_p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
