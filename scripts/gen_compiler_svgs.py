#!/usr/bin/env python3
"""Generate geometrically audited high-resolution SVGs for NPU Compiler & Kernel docs (Rule 16).

Outputs:
  - docs/assets/compiler_tiling_geometry.svg   (2D/3D Tensor Tiling + 4-Level Memory Hierarchy)
  - docs/assets/compiler_kernel_arch_link.svg  (GCC/ld <-> libc Compiler & Two-Tier Op Tactic Pool)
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


def build_tiling_geometry_svg() -> str:
    w, h = 1240, 680
    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '<defs>',
        '  <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#475569"/>',
        '  </marker>',
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#2563EB"/>',
        '  </marker>',
        '  <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#DC2626"/>',
        '  </marker>',
        '</defs>',
        rect(0, 0, w, h, "#FFFFFF", "#E2E8F0", rx=12, sw=1.5),
        # Title banner
        rect(20, 16, 1200, 56, "#0F172A", "#0F172A", rx=10),
        txt(620, 42, "矩阵乘张量切分几何（切 M / N / K 物理代价对比）与四级片上存储搬运阶梯", 18, "#FFFFFF", "bold"),
        txt(620, 62, "A[M, K] × B[K, N] = C[M, N]  ·  物理第一性原理：片上 L1 (512 B/cyc, ~1 pJ/B) vs 片外 DDR (32 B/cyc, ~20 pJ/B)", 12, "#CBD5E1"),
    ]

    # === TOP HALF: Three Tiling Strategies side by side ===
    # Card 1: Split N (A-Stationary)
    p.append(rect(24, 88, 384, 286, "#F8FAFC", "#CBD5E1", rx=10))
    p.append(rect(24, 88, 384, 34, "#DBEAFE", "#93C5FD", rx=10))
    p.append(txt(216, 110, "① 沿 N 维切列（A-Stationary · 左矩阵常驻）", 14, "#1E40AF", "bold"))
    # Matrix A (whole highlighted, stationary)
    p.append(rect(46, 152, 84, 56, "#BFDBFE", "#2563EB", rx=4, sw=2.0))
    p.append(txt(88, 178, "A [Mt, K]", 12, "#1E3A8A", "bold"))
    p.append(txt(88, 196, "常驻 BG0!", 11, "#1D4ED8", "bold"))
    p.append(txt(144, 184, "×", 16, "#334155", "bold"))
    # Matrix B (4 vertical column slices)
    for i in range(4):
        bx = 160 + i * 28
        fill = "#FDE68A" if i == 0 else "#FEF3C7"
        stk = "#D97706" if i == 0 else "#F59E0B"
        p.append(rect(bx, 138, 25, 84, fill, stk, rx=3, sw=1.4))
        p.append(txt(bx + 12.5, 184, f"B{i}", 11, "#92400E", "bold" if i == 0 else "normal"))
    p.append(txt(216, 238, "B [K, Nt] 依次换入 BG1", 11, "#92400E"))
    p.append(txt(285, 184, "=", 16, "#334155", "bold"))
    # Matrix C (4 vertical slices)
    for i in range(4):
        cx = 300 + i * 23
        fill = "#BBF7D0" if i == 0 else "#DCFCE7"
        p.append(rect(cx, 152, 20, 56, fill, "#16A34A", rx=3, sw=1.3))
        p.append(txt(cx + 10, 184, f"C{i}", 10, "#166534"))
    p.append(txt(346, 224, "C 独立直写 ACC", 11, "#166534"))
    # Summary box
    p.append(rect(40, 260, 352, 98, "#EFF6FF", "#93C5FD", rx=8, sw=1.2))
    p.append(txt(54, 282, "• 适用场景：激活小、权重宽（M 小 N 大）", 12, "#1E3A8A", "bold", "start"))
    p.append(txt(54, 304, "• 核心红利：A 搬 1 次常驻 L1，后续 n_idx 免重搬", 12, "#1E293B", "normal", "start"))
    p.append(txt(54, 326, "• 硬件代价：无 ACC 读改写（acc_en = 0 直写）", 12, "#15803D", "bold", "start"))
    p.append(txt(54, 346, "• 切太细风险：每块多交 16 拍 AXI 突发起步费", 11, "#64748B", "normal", "start"))

    # Card 2: Split M (B-Stationary)
    p.append(rect(428, 88, 384, 286, "#F8FAFC", "#CBD5E1", rx=10))
    p.append(rect(428, 88, 384, 34, "#FEF3C7", "#FCD34D", rx=10))
    p.append(txt(620, 110, "② 沿 M 维切行（B-Stationary · 权重常驻）", 14, "#92400E", "bold"))
    # Matrix A (4 horizontal row slices)
    for i in range(4):
        ay = 136 + i * 22
        fill = "#BFDBFE" if i == 0 else "#DBEAFE"
        p.append(rect(448, ay, 82, 19, fill, "#2563EB", rx=3, sw=1.3))
        p.append(txt(489, ay + 13, f"A{i} [Mt, K]", 10, "#1E3A8A", "bold" if i == 0 else "normal"))
    p.append(txt(489, 240, "A 依次换入 BG0", 11, "#1D4ED8"))
    p.append(txt(544, 182, "×", 16, "#334155", "bold"))
    # Matrix B (whole stationary!)
    p.append(rect(560, 140, 86, 82, "#FDE68A", "#D97706", rx=4, sw=2.0))
    p.append(txt(603, 174, "B [K, Nt]", 12, "#92400E", "bold"))
    p.append(txt(603, 194, "常驻 BG1!", 11, "#B45309", "bold"))
    p.append(txt(603, 212, "+Bias/Scale常驻", 10, "#92400E"))
    p.append(txt(662, 182, "=", 16, "#334155", "bold"))
    # Matrix C (4 horizontal slices)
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
    # Matrix A split vertically along K
    for i in range(2):
        ax = 852 + i * 44
        fill = "#FCA5A5" if i == 0 else "#FECACA"
        p.append(rect(ax, 152, 40, 56, fill, "#DC2626", rx=3, sw=1.4))
        p.append(txt(ax + 20, 184, f"Ak{i}", 11, "#7F1D1D", "bold"))
    p.append(txt(894, 224, "A 按 K 切 Ping/Pong", 11, "#991B1B"))
    p.append(txt(952, 184, "×", 16, "#334155", "bold"))
    # Matrix B split horizontally along K
    for i in range(2):
        by = 140 + i * 42
        fill = "#FCA5A5" if i == 0 else "#FECACA"
        p.append(rect(968, by, 76, 38, fill, "#DC2626", rx=3, sw=1.4))
        p.append(txt(1006, by + 23, f"Bk{i}", 11, "#7F1D1D", "bold"))
    p.append(txt(1006, 238, "B 按 K 切 Ping/Pong", 11, "#991B1B"))
    p.append(txt(1062, 184, "=", 16, "#334155", "bold"))
    # Matrix C with accumulate loop arrow
    p.append(rect(1080, 152, 112, 56, "#FEF2F2", "#DC2626", rx=4, sw=2.0))
    p.append(txt(1136, 175, "C += Ak1 × Bk1", 12, "#991B1B", "bold"))
    p.append(txt(1136, 195, "ACC 读旧+累加+写回", 11, "#DC2626"))
    p.append(rect(848, 260, 352, 98, "#FEF2F2", "#FCA5A5", rx=8, sw=1.2))
    p.append(txt(862, 282, "• 适用场景：整条 K 维装不下 L1（大 K 矩阵）", 12, "#991B1B", "bold", "start"))
    p.append(txt(862, 304, "• 双缓冲掩盖：算 Ak0×Bk0 时 TMA 后台预搬 Ak1/Bk1", 12, "#1E293B", "normal", "start"))
    p.append(txt(862, 326, "• 硬件惩罚：次块 acc_en=1 触发 35 拍单口 ACC 读改写", 12, "#DC2626", "bold", "start"))
    p.append(txt(862, 346, "• 结论：能不切 K 就不切 K；必须切 K 时尽量放大 Kt", 11, "#64748B", "normal", "start"))

    # === BOTTOM HALF: 4-Level Memory Hierarchy & Two-Level Tiling (Software Macro -> Hardware Atom) ===
    p.append(rect(24, 392, 1192, 268, "#F8FAFC", "#94A3B8", rx=10))
    p.append(rect(24, 392, 1192, 34, "#E2E8F0", "#94A3B8", rx=10))
    p.append(txt(620, 414, "四级存储搬运阶梯与“两级分块”咬合关系（软件管 L1 宏块 → 硬件 FSM 管 16×8×16 原子微块）", 14, "#0F172A", "bold"))

    # Level 1: Off-chip DDR
    p.append(rect(44, 446, 220, 194, "#F1F5F9", "#64748B", rx=8, sw=1.8))
    p.append(rect(44, 446, 220, 30, "#64748B", "#64748B", rx=8))
    p.append(txt(154, 466, "Level 1 · 片外 LPDDR5", 13, "#FFFFFF", "bold"))
    p.append(txt(154, 498, "容量：GB 级（存放整网）", 12, "#1E293B"))
    p.append(txt(154, 522, "带宽：32 B/cyc (32 GB/s)", 12, "#DC2626", "bold"))
    p.append(txt(154, 546, "能耗：~20 pJ/Byte（最贵）", 12, "#DC2626"))
    p.append(rect(58, 566, 192, 60, "#FFFFFF", "#94A3B8", rx=6, sw=1.2))
    p.append(txt(154, 588, "整层张量 X / W(6D分形) / Y", 11, "#334155", "bold"))
    p.append(txt(154, 610, "编译器目标：尽量少进出此处", 11, "#475569"))

    # Arrow L1 -> L2
    p.append(line(264, 542, 336, 542, "#2563EB", 2.4, "url(#arr-blue)"))
    p.append(txt(300, 526, "TMA_LD", 11, "#1D4ED8", "bold"))
    p.append(txt(300, 562, "+16拍起步", 10, "#475569"))

    # Level 2: On-chip L1 (4 Bank Groups)
    p.append(rect(338, 446, 310, 194, "#EFF6FF", "#2563EB", rx=8, sw=1.8))
    p.append(rect(338, 446, 310, 30, "#2563EB", "#2563EB", rx=8))
    p.append(txt(493, 466, "Level 2 · 片上 L1 (256 KB · 4×64 KB)", 13, "#FFFFFF", "bold"))
    p.append(txt(493, 494, "软件第 1 级分块：宏块 (Mt, Kt, Nt) 驻留区 · 512 B/cyc", 11, "#1E3A8A", "bold"))
    # 4 BGs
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

    # Arrow L2 -> L3
    p.append(line(648, 542, 718, 542, "#2563EB", 2.4, "url(#arr-blue)"))
    p.append(txt(683, 526, "硬件自动", 11, "#1D4ED8", "bold"))
    p.append(txt(683, 562, "256 B/cyc", 10, "#475569"))

    # Level 3: L0 IBUF + 3-stage mac_pe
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

    # Arrow L3 -> L4
    p.append(line(956, 542, 1004, 542, "#16A34A", 2.4, "url(#arr)"))
    p.append(txt(980, 526, "512b", 11, "#15803D", "bold"))
    p.append(txt(980, 562, "16拍刷", 10, "#475569"))

    # Level 4: Dual-Bank ACC + PPU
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
    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '<defs>',
        '  <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#334155"/>',
        '  </marker>',
        '  <marker id="arr-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#7C3AED"/>',
        '  </marker>',
        '</defs>',
        rect(0, 0, w, h, "#FFFFFF", "#E2E8F0", rx=12, sw=1.5),
        # Banner
        rect(20, 16, 1200, 56, "#0F172A", "#0F172A", rx=10),
        txt(620, 42, "Edge-AI NPU 编译器（3.2）与两档算子策略库（3.1）解耦终局架构（类比 GCC/ld ↔ libc）", 18, "#FFFFFF", "bold"),
        txt(620, 62, "70% 固定通用全局编译器（6 维全局优化 + 静态链接） + 30% 前端 Macro-Pattern 插件  ◀══ 5 项白盒契约 API ══▶  两档自包含算子策略池", 12, "#CBD5E1"),
    ]

    # === LEFT COLUMN: 3.2 Compiler Pipeline (3 Stages) ===
    # Stage 3.2a
    p.append(rect(28, 92, 650, 134, "#EFF6FF", "#2563EB", rx=10, sw=1.8))
    p.append(rect(28, 92, 650, 32, "#2563EB", "#2563EB", rx=10))
    p.append(txt(353, 113, "3.2a 前端与图优化（通用规范化/量化 + 30% 与时俱进 Macro-Pattern 插件）", 14, "#FFFFFF", "bold"))
    p.append(rect(44, 136, 188, 76, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
    p.append(txt(138, 158, "① 通用导入与无环切分", 12, "#1E40AF", "bold"))
    p.append(txt(138, 178, ".onnx / .gguf → 原语规范化", 11, "#334155"))
    p.append(txt(138, 196, "Union-Find CPU Fallback", 11, "#475569"))

    p.append(rect(246, 136, 212, 76, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
    p.append(txt(352, 158, "② 两类融合分家", 12, "#1E40AF", "bold"))
    p.append(txt(352, 178, "通用：硬件 PPU 尾融合", 11, "#15803D", "bold"))
    p.append(txt(352, 196, "插件(30%)：FlashAttn/RMSNorm", 11, "#B45309", "bold"))

    p.append(rect(472, 136, 192, 76, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
    p.append(txt(568, 158, "③ 可配置混合精度量化", 12, "#1E40AF", "bold"))
    p.append(txt(568, 178, "--wgt-quant / 校准 / QAT", 11, "#334155"))
    p.append(txt(568, 196, "SmoothQuant + FP16 回退", 11, "#475569"))

    # Arrow 3.2a -> 3.2b
    p.append(line(353, 226, 353, 260, "#2563EB", 2.4))
    p.append(txt(438, 248, "规范化混合精度 GraphIR", 12, "#1D4ED8", "bold"))

    # Stage 3.2b (70% Fixed Generic Global Planner)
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

    # Arrow 3.2b -> 3.2c
    p.append(line(353, 438, 353, 472, "#16A34A", 2.4))
    p.append(txt(472, 460, "ScheduleIR + 各算子独立 KernelSegment (类比 .o)", 12, "#15803D", "bold"))

    # Stage 3.2c (Static Linker)
    p.append(rect(28, 474, 650, 144, "#FFF7ED", "#EA580C", rx=10, sw=1.8))
    p.append(rect(28, 474, 650, 32, "#EA580C", "#EA580C", rx=10))
    p.append(txt(353, 495, "3.2c 后端静态链接器与形式化验证器（100% 固定通用底座 · 类比 ld 链接器）", 14, "#FFFFFF", "bold"))

    link_steps = [
        ("1. 地址重定位", "绑定 L1/ACC/DDR"),
        ("2. 跨段事件缝合", "EVT[6..14] RAW/WAR"),
        ("3. 链接时优化", "跨层 Shadow CSR"),
        ("4. 形式化证明", "0死锁 / 0溢出 / 0越界"),
        ("5. .npub 封装", "SSOT 64b + 双CRC32"),
    ]
    for i, (t1, t2) in enumerate(link_steps):
        bx = 42 + i * 126
        p.append(rect(bx, 520, 118, 82, "#FFFFFF", "#FDBA74", rx=6, sw=1.2))
        p.append(txt(bx + 59, 548, t1, 11, "#9A3412", "bold"))
        p.append(txt(bx + 59, 572, t2, 10, "#334155"))
        if i < 4:
            p.append(line(bx + 118, 561, bx + 126, 561, "#EA580C", 1.6, "url(#arr)"))

    # === CENTER BRIDGE: 5-Item White-Box OpContract API ===
    p.append(rect(706, 174, 178, 306, "#F5F3FF", "#7C3AED", rx=10, sw=2.0, dash="5,3"))
    p.append(rect(706, 174, 178, 34, "#7C3AED", "#7C3AED", rx=10))
    p.append(txt(795, 196, "5 项白盒契约 API", 13, "#FFFFFF", "bold"))

    apis = [
        ("① get_trait()", "依赖 + Online归约"),
        ("② layout_dtype()", "排布/精度/打包回调"),
        ("③ resources()", "ACC/LUT/AGU/SRF"),
        ("④ query_tactics()", "L1/DDR/5管道耗时"),
        ("⑤ emit_ops()", "吐出 KernelSegment"),
    ]
    for i, (a1, a2) in enumerate(apis):
        ay = 220 + i * 50
        p.append(rect(718, ay, 154, 42, "#FFFFFF", "#C4B5FD", rx=6, sw=1.2))
        p.append(txt(795, ay + 18, a1, 11, "#5B21B6", "bold"))
        p.append(txt(795, ay + 34, a2, 10, "#475569"))

    # Bidirectional arrows across bridge
    p.append(line(678, 326, 706, 326, "#7C3AED", 2.2, "url(#arr-purple)"))
    p.append(line(706, 366, 678, 366, "#7C3AED", 2.2, "url(#arr-purple)"))
    p.append(line(884, 326, 912, 326, "#7C3AED", 2.2, "url(#arr-purple)"))
    p.append(line(912, 366, 884, 366, "#7C3AED", 2.2, "url(#arr-purple)"))

    # === RIGHT COLUMN: 3.1 Two-Tier Operator Strategy Library ===
    p.append(rect(912, 92, 304, 526, "#FAF5FF", "#9333EA", rx=10, sw=1.8))
    p.append(rect(912, 92, 304, 32, "#9333EA", "#9333EA", rx=10))
    p.append(txt(1064, 113, "3.1 两档算子策略库（类比 libc / cuBLASLt）", 13, "#FFFFFF", "bold"))

    # Tier 1: Generic Fallback
    p.append(rect(928, 138, 272, 128, "#FFFFFF", "#10B981", rx=8, sw=1.8))
    p.append(rect(928, 138, 272, 28, "#D1FAE5", "#10B981", rx=8))
    p.append(txt(1064, 157, "Tier 1 · 通用任意 Shape 保底策略", 12, "#065F46", "bold"))
    p.append(txt(940, 186, "• 100% 算对任意合法/非对齐/超大 Shape", 11, "#1E293B", "normal", "start"))
    p.append(txt(940, 206, "• 归约算子内置 2-Pass Online 永不 OOM", 11, "#1E293B", "normal", "start"))
    p.append(txt(940, 226, "• 代码极简，为未来动态 Shape 天然兜底", 11, "#047857", "bold", "start"))
    p.append(txt(940, 246, "• 无特化策略命中时由 3.2b 自动降级选用", 11, "#475569", "normal", "start"))

    # Tier 2: Specialized Tactic Pool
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

    # Bottom note in 3.1
    p.append(rect(928, 528, 272, 74, "#F3E8FF", "#C084FC", rx=8, sw=1.2))
    p.append(txt(1064, 549, "架构解耦红利（0 跨团队拉扯）", 12, "#6B21A8", "bold"))
    p.append(txt(1064, 569, "新增特化策略无需改 3.2b 一行代码", 11, "#1E293B"))
    p.append(txt(1064, 589, "每策略自配几何图 + 独立 0-ULP 盲测", 11, "#475569"))

    p.append('</svg>')
    return "\n".join(p)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    f1 = ASSETS / "compiler_tiling_geometry.svg"
    f2 = ASSETS / "compiler_kernel_arch_link.svg"
    f1.write_text(build_tiling_geometry_svg(), encoding="utf-8")
    f2.write_text(build_compiler_kernel_arch_svg(), encoding="utf-8")
    print(f"Generated {f1.relative_to(ROOT)} and {f2.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
