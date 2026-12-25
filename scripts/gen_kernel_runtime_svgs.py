#!/usr/bin/env python3
"""Generate geometrically audited Wave 3 SVGs for 3.1 (p1_kernels_lld.md) and 3.3 (p1_runtime_hal_lld.md).

Outputs:
  - docs/assets/kernel_contract_v2_decoupling.svg  (3.1 Fig 1-1)
  - docs/assets/kernel_gemm_pingpong_timeline.svg  (3.1 Fig 4-1)
  - docs/assets/runtime_hal_polymorphic_arch.svg   (3.3 Fig 1-1)
  - docs/assets/runtime_dma_fence_reset_drain.svg  (3.3 Fig 5-1)
"""

from __future__ import annotations

from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"


def txt(
    x: float,
    y: float,
    s: str,
    size: float = 11,
    fill: str = "#1E293B",
    weight: str = "normal",
    anchor: str = "middle",
) -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="PingFang SC, Helvetica Neue, Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
        f"{escape(s)}</text>"
    )


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str,
    rx: int = 8,
    sw: float = 1.5,
    dash: str = "",
) -> str:
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
    )


def line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = "#334155",
    sw: float = 1.7,
    marker: str = "url(#arr)",
    dash: str = "",
) -> str:
    m = f' marker-end="{marker}"' if marker else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{m}{d}/>'


def polyline(
    pts: list[tuple[float, float]],
    stroke: str = "#334155",
    sw: float = 1.7,
    marker: str = "url(#arr)",
    dash: str = "",
) -> str:
    p_str = " ".join(f"{x},{y}" for x, y in pts)
    m = f' marker-end="{marker}"' if marker else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{p_str}" fill="none" stroke="{stroke}" stroke-width="{sw}"{m}{d}/>'


def _svg_header(w: int, h: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        "<defs>",
        '  <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#334155"/>',
        "  </marker>",
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#2563EB"/>',
        "  </marker>",
        '  <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#0D9488"/>',
        "  </marker>",
        '  <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#D97706"/>',
        "  </marker>",
        '  <marker id="arr-green" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#059669"/>',
        "  </marker>",
        '  <marker id="arr-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#7C3AED"/>',
        "  </marker>",
        '  <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#DC2626"/>',
        "  </marker>",
        "</defs>",
        rect(0, 0, w, h, "#F8FAFC", "#CBD5E1", rx=12, sw=1.5),
    ]


def build_kernel_contract_v2_decoupling_svg() -> str:
    """3.1 Blueprint 1: Contract v2 Whitebox Decoupling & Two-Level Cost Architecture."""
    w, h = 1240, 540
    p = _svg_header(w, h)

    # Top Title Banner
    p.append(rect(24, 14, 1192, 50, "#0F172A", "#0F172A", rx=10))
    p.append(txt(620, 35, "Contract v2 白盒解耦与策略寻优架构（3.2b ↔ 3.1 ↔ 3.2c 正交三层）", 16, "#FFFFFF", "bold"))
    p.append(txt(620, 54, "SW-ECO-01 局部虚拟事件 local_evt · SW-ECO-02 跨 BG 双槽拆分 · SW-ECO-03 act_zp/relu_zp 零点分离", 10.5, "#CBD5E1"))

    # Left: 3.2b Global Scheduler
    p.append(rect(24, 78, 236, 364, "#EFF6FF", "#2563EB", rx=10, sw=1.6))
    p.append(rect(24, 78, 236, 28, "#2563EB", "#2563EB", rx=8))
    p.append(txt(142, 97, "3.2b 全局调度器", 12, "#FFFFFF", "bold"))

    b32_cards = [
        (116, 68, "TacticEnv 构建", "• act_zp · relu_zp 显式分离", "• TacticBudget (4×BG, <=16 EVT)"),
        (194, 68, "跨算子级联决策", "• pinned_roles · L1 原地驻留", "• fits_budget() 跨 BG 分摊"),
        (272, 68, "策略选型与绑定", "• 最小周期 / DDR 带宽择优", "• 绑定 L1Slice (规范序)"),
        (350, 78, "构造 TileSpec", "• 携带 tensor_bindings", "• emit_kernel_segment(spec)"),
    ]
    for cy, ch, ct, l1, l2 in b32_cards:
        p.append(rect(36, cy, 212, ch, "#FFFFFF", "#93C5FD", rx=6, sw=1.2))
        p.append(txt(142, cy + 19, ct, 10.8, "#1E40AF", "bold"))
        p.append(txt(46, cy + 39, l1, 9.5, "#1E293B", "normal", "start"))
        p.append(txt(46, cy + 56, l2, 9.3, "#334155", "normal", "start"))

    # Arrows 3.2b <-> 3.1
    p.append(line(260, 152, 318, 152, "#2563EB", 1.8, "url(#arr-blue)"))
    p.append(txt(289, 143, "5项查询", 9, "#1E40AF", "bold"))
    p.append(line(260, 256, 318, 256, "#059669", 1.8, "url(#arr-green)"))
    p.append(txt(289, 247, "TileSpec", 9, "#065F46", "bold"))

    # Center-Top: 3.1 OpFamily
    p.append(rect(320, 78, 336, 206, "#ECFDF5", "#059669", rx=10, sw=1.6))
    p.append(rect(320, 78, 336, 28, "#059669", "#059669", rx=8))
    p.append(txt(488, 97, "3.1 OpFamily (op_contract.py / registry.py)", 11.5, "#FFFFFF", "bold"))

    p.append(rect(332, 114, 312, 118, "#FFFFFF", "#6EE7B7", rx=6, sw=1.2))
    p.append(txt(488, 131, "5 项白盒查询契约", 10.5, "#065F46", "bold"))
    p.append(txt(344, 149, "1. get_trait(op_attrs) -> OpTrait", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(344, 166, "2. layout_dtype() + pack_weights(...)", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(344, 183, "3. resources(...) / resources_for_axes(...)", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(344, 200, "4. query_tactics(env, cost_cache, ...)", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(344, 217, "5. fusion_sharding() -> FusionShardingSpec", 9.3, "#1E293B", "normal", "start"))

    p.append(rect(332, 240, 312, 34, "#FFFFFF", "#059669", rx=6, sw=1.3))
    p.append(txt(488, 261, "bind_roles / emit_ops / emit_segment(spec)", 9.8, "#065F46", "bold"))

    # Center-Bottom-Left: TACTIC_POOL
    p.append(rect(320, 308, 162, 134, "#FFFBEB", "#D97706", rx=8, sw=1.5))
    p.append(rect(320, 308, 162, 26, "#D97706", "#D97706", rx=6))
    p.append(txt(401, 325, "TACTIC_POOL", 10.8, "#FFFFFF", "bold"))
    p.append(rect(330, 342, 142, 38, "#FFFFFF", "#FCD34D", rx=5, sw=1.1))
    p.append(txt(401, 365, "Tier-1 通用保底策略", 9.5, "#92400E", "bold"))
    p.append(rect(330, 388, 142, 44, "#FFFFFF", "#F59E0B", rx=5, sw=1.2))
    p.append(txt(401, 406, "Tier-2 热点策略", 9.5, "#92400E", "bold"))
    p.append(txt(401, 422, "@register_tactic(tier=2)", 8.5, "#475569"))

    p.append(line(401, 308, 401, 286, "#D97706", 1.6, "url(#arr-amber)"))

    # Center-Bottom-Right: Two-Level Cost System
    p.append(rect(494, 308, 162, 134, "#F5F3FF", "#7C3AED", rx=8, sw=1.5))
    p.append(rect(494, 308, 162, 26, "#7C3AED", "#7C3AED", rx=6))
    p.append(txt(575, 325, "两级代价体系", 10.8, "#FFFFFF", "bold"))
    p.append(rect(504, 342, 142, 38, "#FFFFFF", "#C4B5FD", rx=5, sw=1.1))
    p.append(txt(575, 358, "Level-1 解析原语", 9.3, "#5B21B6", "bold"))
    p.append(txt(575, 372, "hw_cost_primitives.py", 8.3, "#475569"))
    p.append(rect(504, 388, 142, 44, "#FFFFFF", "#8B5CF6", rx=5, sw=1.2))
    p.append(txt(575, 405, "Level-2 CA 实测缓存", 9.3, "#5B21B6", "bold"))
    p.append(txt(575, 421, "TacticCostCache (3.08%)", 8.3, "#475569"))

    p.append(line(575, 308, 575, 286, "#7C3AED", 1.6, "url(#arr-purple)"))

    # Dashed feedback ca_cache -> 3.2b
    p.append(polyline([(575, 442), (575, 456), (142, 456), (142, 444)], "#7C3AED", 1.5, "url(#arr-purple)", "5,3"))
    p.append(txt(735, 456, "ca_cache 命中强制覆盖 analytical", 9, "#5B21B6", "bold"))

    # Center-Right: KernelSegment Intermediate Contract
    p.append(line(656, 256, 708, 256, "#DC2626", 1.8, "url(#arr-red)"))
    p.append(txt(682, 247, "emit", 9, "#991B1B", "bold"))

    p.append(rect(710, 128, 194, 236, "#FEF2F2", "#DC2626", rx=10, sw=1.6, dash="6,3"))
    p.append(rect(710, 128, 194, 26, "#DC2626", "#DC2626", rx=6))
    p.append(txt(807, 145, "KernelSegment 契约", 11, "#FFFFFF", "bold"))

    p.append(rect(722, 166, 170, 52, "#FFFFFF", "#FCA5A5", rx=6, sw=1.1))
    p.append(txt(807, 186, "ops: 指令微核序列", 9.8, "#991B1B", "bold"))
    p.append(txt(807, 204, "禁硬编码物理 EVT[0..5]", 8.8, "#334155"))

    p.append(rect(722, 228, 170, 60, "#FFFFFF", "#FCA5A5", rx=6, sw=1.1))
    p.append(txt(807, 247, "local_evt(0..k-1)", 9.8, "#991B1B", "bold"))
    p.append(txt(807, 264, "intra_event_count <= 16", 8.8, "#334155"))
    p.append(txt(807, 279, "严格配平 #SET == #WAIT", 8.8, "#065F46", "bold"))

    p.append(rect(722, 298, 170, 52, "#FFFFFF", "#FCA5A5", rx=6, sw=1.1))
    p.append(txt(807, 318, "4 类 SyncAnchor", 9.8, "#991B1B", "bold"))
    p.append(txt(807, 336, "read/write × start/end", 8.8, "#334155"))

    # Right: 3.2c Interference-Graph Event Colorer
    p.append(line(904, 256, 958, 256, "#0D9488", 1.8, "url(#arr-teal)"))
    p.append(txt(931, 247, "虚拟锚点", 8.8, "#0F766E", "bold"))

    p.append(rect(960, 78, 256, 364, "#F0FDFA", "#0D9488", rx=10, sw=1.6))
    p.append(rect(960, 78, 256, 28, "#0D9488", "#0D9488", rx=8))
    p.append(txt(1088, 97, "3.2c 干涉图事件着色器", 12, "#FFFFFF", "bold"))

    b32c_cards = [
        (116, 68, "5 管道偏序干涉图", "• TMA_LD · TMA_ST · MXU", "• PPU · VEC · CTRL 生命周期"),
        (194, 68, "全 16 槽统一着色", "• EVT[0..15] 对称无标签 4-bit", "• 单槽峰值 <= 15 (MAX=15)"),
        (272, 68, "跨段同队列复用前提", "• 核内无分支跳过 WAIT_EVENT", "• 命令 FIFO 队头退休序发 SET"),
        (350, 78, "输出 .npub 指令流", "• 含 CSR_TMA_LD_SHAPE.pad_val", "• 向量时钟静态证明 0 死锁"),
    ]
    for cy, ch, ct, l1, l2 in b32c_cards:
        p.append(rect(972, cy, 232, ch, "#FFFFFF", "#5EEAD4", rx=6, sw=1.2))
        p.append(txt(1088, cy + 19, ct, 10.6, "#0F766E", "bold"))
        p.append(txt(984, cy + 39, l1, 9.3, "#1E293B", "normal", "start"))
        p.append(txt(984, cy + 56, l2, 9.3, "#334155", "normal", "start"))

    # Bottom Evolution Banner
    p.append(rect(24, 474, 1192, 50, "#F1F5F9", "#94A3B8", rx=8, sw=1.2))
    p.append(
        txt(
            620,
            496,
            "Iter-1 → Wave 4 单向同步注记：存量 used_events ⊆ EVT[0..5] 与 avail_event_slots=(0..5,13) 将在 Wave 4 单向升级为 local_evt(0..k-1) 与全 16 槽干涉图着色。",
            10,
            "#334155",
            "bold",
        )
    )
    p.append(
        txt(
            620,
            514,
            "新增 Tier-2 策略仅需在算子侧挂载 @register_tactic(op_kind, tactic_id, tier=2)，对 3.2b 调度主干与 3.2c 着色器源码零侵入。",
            9.5,
            "#475569",
        )
    )

    p.append("</svg>")
    return "\n".join(p)


def build_kernel_gemm_pingpong_timeline_svg() -> str:
    """3.1 Blueprint 2: GEMM 6D Fractal Tiling, Cross-BG 180-deg Ping-Pong & Virtual Event Timeline."""
    w, h = 1240, 680
    p = _svg_header(w, h)

    # Title Banner
    p.append(rect(24, 14, 1192, 48, "#0F172A", "#0F172A", rx=10))
    p.append(
        txt(
            620,
            34,
            "GEMM 分形切块、跨 BG 180° 异相乒乓与虚拟事件时间轴（M=13, K=192, N=25, k_chunks=3）",
            15.5,
            "#FFFFFF",
            "bold",
        )
    )
    p.append(txt(620, 52, "① 三大底层痛点 → ② 第一性原理破局机制 → ③ 五管道并发时间轴与 local_evt 严格守恒", 10.5, "#CBD5E1"))

    # Band 1: Pain Points
    p.append(rect(24, 74, 1192, 108, "#FEF2F2", "#DC2626", rx=10, sw=1.5))
    p.append(rect(24, 74, 1192, 26, "#DC2626", "#DC2626", rx=8))
    p.append(txt(620, 91, "① 原始瓶颈与硅片级隐患（为何传统单 BG 双缓冲、硬编码补 0 与固定物理 EVT 会失效）", 11.5, "#FFFFFF", "bold"))

    pains = [
        (38, "痛点 1：单 BG 双缓冲 2× 容量误杀大宏块", "32~48 KB 块翻倍触发 > 64 KB (2048 L) 被误判淘汰"),
        (432, "痛点 2：非整除尾块硬编码补 0 引入系统偏置", "act_zp != 0 时额外累加 -act_zp × sum(W_tail)"),
        (826, "痛点 3：硬编码物理 EVT[0..5] 异构并发串扰", "无标签计数信号量在快慢段交叠时发生跨管道误唤醒"),
    ]
    for px, pt, pd in pains:
        p.append(rect(px, 110, 376, 62, "#FFFFFF", "#FCA5A5", rx=6, sw=1.2))
        p.append(txt(px + 188, 132, pt, 10.4, "#991B1B", "bold"))
        p.append(txt(px + 188, 154, pd, 9.4, "#334155"))

    # Band 2: First-Principles Mechanisms
    p.append(rect(24, 196, 1192, 154, "#ECFDF5", "#059669", rx=10, sw=1.5))
    p.append(rect(24, 196, 1192, 26, "#059669", "#059669", rx=8))
    p.append(txt(620, 213, "② 第一性原理破局机制（6D 分形零冲突 + SW-ECO-01..03 软硬件咬合）", 11.5, "#FFFFFF", "bold"))

    mechs = [
        (
            38,
            278,
            "6D 分形 2×16B 拼行 (0% Bank 冲突)",
            "• 微块 8×16 = 128B = 4 Lines",
            "• 相邻两 K 子行拼满 32B Line",
            "• 纵向跨步 +4·N_t 低 2 位恒 2'b00",
        ),
        (
            328,
            288,
            "跨 BG 双槽拆分 (SW-ECO-02)",
            "• A: BG0 0x0000 ↔ BG2 0x1000 (32L)",
            "• B: BG1 0x0800 ↔ BG3 0x1800 (64L)",
            "• (a^b)=63 < (0x1000 & -0x1000)=4096",
        ),
        (
            628,
            278,
            "尾块 pad_val = act_zp (SW-ECO-03)",
            "• act_zp = -12 → (-12 & 0xFF) = 0xF4",
            "• 装入 CSR_TMA_LD_SHAPE[15:0]",
            "• relu_zp 独立送入 PPU 后处理 CSR",
        ),
        (
            918,
            284,
            "异相 @AGU + 虚拟事件 (SW-ECO-01)",
            "• L1Slice 规范序 PING=0x0800",
            "• Peel 后 prod=PING, cons=PONG",
            "• 发射 local_evt(0..3) + SyncAnchor",
        ),
    ]
    for mx, mw, mt, ml1, ml2, ml3 in mechs:
        p.append(rect(mx, 232, mw, 106, "#FFFFFF", "#6EE7B7", rx=6, sw=1.2))
        p.append(txt(mx + mw / 2, 252, mt, 10.2, "#065F46", "bold"))
        p.append(txt(mx + 12, 274, ml1, 9.2, "#1E293B", "normal", "start"))
        p.append(txt(mx + 12, 294, ml2, 9.2, "#1E293B", "normal", "start"))
        p.append(txt(mx + 12, 314, ml3, 9.2, "#0F766E", "bold", "start"))

    # Band 3: 5-Pipe Concurrent Timeline
    p.append(rect(24, 364, 1192, 300, "#FFFFFF", "#334155", rx=10, sw=1.6))
    p.append(rect(24, 364, 1192, 26, "#334155", "#334155", rx=8))
    p.append(txt(620, 381, "③ k_chunks=3 五管道并发时间轴与局部虚拟事件守恒推演", 11.5, "#FFFFFF", "bold"))

    # Phase headers
    phases = [
        (156, 224, "Prologue (预取块 0)", "#EFF6FF", "#93C5FD"),
        (388, 224, "Peel Iter 0 (acc_en=0)", "#F0FDF4", "#86EFAC"),
        (620, 274, "Steady Loop (cnt=1, acc_en=1)", "#FFFBEB", "#FCD34D"),
        (902, 300, "Epilogue & WAR Drain", "#F5F3FF", "#C4B5FD"),
    ]
    for fx, fw, ft, ffill, fstk in phases:
        p.append(rect(fx, 398, fw, 224, ffill, fstk, rx=6, sw=1.1))
        p.append(txt(fx + fw / 2, 415, ft, 10, "#0F172A", "bold"))

    # Swimlane labels on left
    lanes = [
        (430, "Pipe 0 TMA_LD", "#1E40AF"),
        (472, "Pipe 2 MXU", "#065F46"),
        (514, "Pipe 3 PPU", "#92400E"),
        (556, "Pipe 4 VEC/CTRL", "#5B21B6"),
        (590, "Pipe 1 TMA_ST", "#334155"),
    ]
    for ly, lt, lcol in lanes:
        p.append(rect(34, ly, 114, 28, "#F8FAFC", "#CBD5E1", rx=5, sw=1.1))
        p.append(txt(91, ly + 18, lt, 9.4, lcol, "bold"))

    # Timeline blocks
    # CTRL: pad_val in Prologue + AGU_INIT after Peel before Steady Loop
    p.append(rect(166, 556, 204, 28, "#FFFFFF", "#7C3AED", rx=5, sw=1.3))
    p.append(txt(268, 574, "CSR pad_val = 0xF4 (act_zp)", 8.9, "#5B21B6", "bold"))
    p.append(rect(398, 556, 204, 28, "#FFFFFF", "#7C3AED", rx=5, sw=1.3))
    p.append(txt(500, 574, "AGU_INIT(prod=PING,cons=PONG)", 8.6, "#5B21B6", "bold"))

    # TMA_LD blocks
    p.append(rect(166, 430, 204, 28, "#DBEAFE", "#2563EB", rx=5, sw=1.3))
    p.append(txt(268, 448, "LD chunk0 → PING | SET raw#1", 8.9, "#1E3A8A", "bold"))

    p.append(rect(398, 430, 204, 28, "#DBEAFE", "#2563EB", rx=5, sw=1.3))
    p.append(txt(500, 448, "LD chunk1 → PONG | SET raw#2", 8.9, "#1E3A8A", "bold"))

    p.append(rect(630, 430, 254, 28, "#DBEAFE", "#2563EB", rx=5, sw=1.3))
    p.append(txt(757, 448, "WAIT war#1 · LD c2→PING · SET raw#3", 8.8, "#1E3A8A", "bold"))

    # MXU blocks
    p.append(rect(398, 472, 204, 28, "#D1FAE5", "#059669", rx=5, sw=1.3))
    p.append(txt(500, 490, "WAIT raw#1 · MAC c0(PING) · SET war#1", 8.6, "#065F46", "bold"))

    p.append(rect(630, 472, 254, 28, "#D1FAE5", "#059669", rx=5, sw=1.3))
    p.append(txt(757, 490, "WAIT raw#2 · MAC c1(PONG) · SET war#2", 8.6, "#065F46", "bold"))

    p.append(rect(912, 472, 170, 28, "#D1FAE5", "#059669", rx=5, sw=1.3))
    p.append(txt(997, 490, "WAIT raw#3 · MAC c2(PING)", 8.6, "#065F46", "bold"))

    # WAR Drain on CTRL/TMA_LD
    p.append(rect(1090, 430, 104, 28, "#FEF2F2", "#DC2626", rx=5, sw=1.3))
    p.append(txt(1142, 448, "WAIT war#2", 8.9, "#991B1B", "bold"))

    # PPU & TMA_ST
    p.append(rect(956, 514, 152, 28, "#FEF3C7", "#D97706", rx=5, sw=1.3))
    p.append(txt(1032, 532, "WAIT mxu · PPU 融合写回", 8.8, "#92400E", "bold"))

    p.append(rect(1062, 590, 132, 28, "#F1F5F9", "#334155", rx=5, sw=1.3))
    p.append(txt(1128, 608, "WAIT ppu · TMA_ST", 8.8, "#0F172A", "bold"))

    # Sync arrows between swimlanes (routed strictly in inter-lane gaps)
    p.append(line(362, 458, 406, 472, "#2563EB", 1.5, "url(#arr-blue)"))
    p.append(line(594, 458, 638, 472, "#2563EB", 1.5, "url(#arr-blue)"))
    p.append(line(876, 458, 920, 472, "#2563EB", 1.5, "url(#arr-blue)"))
    p.append(line(594, 472, 638, 458, "#DC2626", 1.4, "url(#arr-red)", "4,2"))
    p.append(line(876, 472, 1090, 450, "#DC2626", 1.4, "url(#arr-red)", "4,2"))
    p.append(line(1032, 500, 1032, 514, "#D97706", 1.5, "url(#arr-amber)"))
    p.append(line(1096, 542, 1116, 590, "#334155", 1.5, "url(#arr)"))

    # Bottom Conservation Bar
    p.append(rect(34, 630, 1168, 24, "#F1F5F9", "#64748B", rx=5, sw=1.1))
    p.append(
        txt(
            618,
            646,
            "虚拟事件严格守恒：#SET(local_evt_raw)=3 == #WAIT(local_evt_raw)=3 · #SET(local_evt_war)=2 == #WAIT(local_evt_war)=2 · 3.2c 全 16 槽 EVT[0..15] 着色",
            9.6,
            "#0F172A",
            "bold",
        )
    )

    p.append("</svg>")
    return "\n".join(p)


def build_runtime_hal_polymorphic_arch_svg() -> str:
    """3.3 Blueprint 1: Host C Runtime & 8-Primitive HAL 3-Backend Polymorphic Architecture."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 620" width="1240" height="620" font-family="PingFang SC, Helvetica Neue, Arial, sans-serif">
  <defs>
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>
    </marker>
    <marker id="arrow-emerald" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#047857"/>
    </marker>
    <marker id="arrow-amber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#b45309"/>
    </marker>
  </defs>

  <rect width="1240" height="620" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>

  <text x="620" y="32" text-anchor="middle" font-size="17.5" font-weight="700" fill="#0f172a">Host C Runtime 与 8 原语 HAL 三后端多态架构（无 QEMU 双产物构建）</text>
  <text x="620" y="52" text-anchor="middle" font-size="11.5" fill="#475569">控制面：Global CSU MMIO (0xA000_0000) + IRQ · 数据面：48-bit DMA 8 槽物理围栏 (EXT_BASE[0..7]) · ABI 冻结：npu_hal.h / npub_loader.h</text>

  <!-- Layer 1: Public C API -->
  <rect x="40" y="70" width="1160" height="86" rx="10" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5"/>
  <rect x="40" y="70" width="148" height="24" rx="6" fill="#1d4ed8"/>
  <text x="114" y="86" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">L1 公开契约层</text>
  <text x="204" y="87" font-size="11.5" font-weight="600" fill="#1e3a8a">6 个公开 C API（sw/runtime/include/npu_hal.h）— 面向应用与 CLI（npu_mlp_smoke）零后端感知</text>

  <g font-size="11" font-weight="600" fill="#1e293b">
    <rect x="64" y="104" width="170" height="38" rx="6" fill="#ffffff" stroke="#60a5fa" stroke-width="1.2"/>
    <text x="149" y="127" text-anchor="middle">npu_ctx_create()</text>

    <rect x="252" y="104" width="170" height="38" rx="6" fill="#ffffff" stroke="#60a5fa" stroke-width="1.2"/>
    <text x="337" y="127" text-anchor="middle">npu_ctx_destroy()</text>

    <rect x="440" y="104" width="170" height="38" rx="6" fill="#ffffff" stroke="#60a5fa" stroke-width="1.2"/>
    <text x="525" y="127" text-anchor="middle">npu_model_load()</text>

    <rect x="628" y="104" width="170" height="38" rx="6" fill="#ffffff" stroke="#60a5fa" stroke-width="1.2"/>
    <text x="713" y="127" text-anchor="middle">npu_model_unload()</text>

    <rect x="816" y="104" width="176" height="38" rx="6" fill="#ffffff" stroke="#60a5fa" stroke-width="1.2"/>
    <text x="904" y="127" text-anchor="middle">npu_kv_bind_table()</text>

    <rect x="1010" y="104" width="166" height="38" rx="6" fill="#ffffff" stroke="#2563eb" stroke-width="1.8"/>
    <text x="1093" y="127" text-anchor="middle" fill="#1d4ed8">npu_session_run()</text>
  </g>

  <line x1="330" y1="156" x2="330" y2="178" stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#arrow-blue)"/>
  <line x1="910" y1="156" x2="910" y2="178" stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#arrow-blue)"/>

  <!-- Layer 2: Core Runtime -->
  <rect x="40" y="180" width="1160" height="122" rx="10" fill="#f0fdf4" stroke="#86efac" stroke-width="1.5"/>
  <rect x="40" y="180" width="148" height="24" rx="6" fill="#047857"/>
  <text x="114" y="196" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">L2 运行时核心层</text>
  <text x="204" y="197" font-size="11.5" font-weight="600" fill="#064e3b">sw/runtime/core/ — 与硬件后端完全解耦的状态机、双锁秩序与零信任镜像装载器</text>

  <rect x="64" y="214" width="540" height="74" rx="8" fill="#ffffff" stroke="#34d399" stroke-width="1.3"/>
  <text x="80" y="234" font-size="12" font-weight="700" fill="#065f46">npu_runtime.c（会话状态机 + 无环双锁 + 控制槽）</text>
  <text x="80" y="254" font-size="10.5" fill="#334155">• 状态机：UNINIT → READY → RUNNING → FAULT → POISONED（排空超时永久隔离）</text>
  <text x="80" y="272" font-size="10.5" fill="#334155">• 严格锁序：hw_lock → dma_lock（禁逆序/回调持锁） · 64B npu_ctrl_slot_t (EXT_BASE_3)</text>

  <rect x="626" y="214" width="550" height="74" rx="8" fill="#ffffff" stroke="#34d399" stroke-width="1.3"/>
  <text x="642" y="234" font-size="12" font-weight="700" fill="#065f46">npub_loader.h（零信任解析 + 三轴协商 + 8 槽围栏）</text>
  <text x="642" y="254" font-size="10.5" fill="#334155">• 128B 双 CRC32（先验 header_crc32 &lt;1μs → 再验 payload_crc32）+ uint64 防回绕</text>
  <text x="642" y="272" font-size="10.5" fill="#334155">• 三轴协商（ISA_VER / CAP_MASK / SKU_GEOM）· SW-ECO-03 全 8 槽 O(1) DMA 围栏</text>

  <line x1="620" y1="302" x2="620" y2="324" stroke="#047857" stroke-width="1.8" marker-end="url(#arrow-emerald)"/>

  <!-- Layer 3: HAL Abstract Interface -->
  <rect x="40" y="326" width="1160" height="90" rx="10" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.5"/>
  <rect x="40" y="326" width="148" height="24" rx="6" fill="#b45309"/>
  <text x="114" y="342" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">L3 抽象硬件层</text>
  <text x="204" y="343" font-size="11.5" font-weight="600" fill="#78350f">npu_hal_ops_t（8 个最小正交原语）+ csu_mmio_helper.c（共用寄存器编程与两阶段排空）</text>

  <g font-size="10.5" font-weight="600" fill="#78350f">
    <rect x="64" y="360" width="102" height="32" rx="16" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.1"/>
    <text x="115" y="380" text-anchor="middle">open()</text>

    <rect x="174" y="360" width="102" height="32" rx="16" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.1"/>
    <text x="225" y="380" text-anchor="middle">close()</text>

    <rect x="284" y="360" width="120" height="32" rx="16" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.1"/>
    <text x="344" y="380" text-anchor="middle">query_caps()</text>

    <rect x="412" y="360" width="116" height="32" rx="16" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.1"/>
    <text x="470" y="380" text-anchor="middle">alloc_dma()</text>

    <rect x="536" y="360" width="112" height="32" rx="16" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.1"/>
    <text x="592" y="380" text-anchor="middle">free_dma()</text>

    <rect x="656" y="360" width="118" height="32" rx="16" fill="#fef3c7" stroke="#f59e0b" stroke-width="1.1"/>
    <text x="715" y="380" text-anchor="middle">sync_cache()</text>

    <rect x="782" y="360" width="144" height="32" rx="16" fill="#fef3c7" stroke="#d97706" stroke-width="1.4"/>
    <text x="854" y="380" text-anchor="middle">submit_and_wait()</text>

    <rect x="934" y="360" width="118" height="32" rx="16" fill="#fef3c7" stroke="#d97706" stroke-width="1.4"/>
    <text x="993" y="380" text-anchor="middle">soft_reset()</text>
  </g>
  <rect x="1064" y="355" width="112" height="44" rx="6" fill="#ffffff" stroke="#d97706" stroke-width="1.2" stroke-dasharray="4 2"/>
  <text x="1120" y="374" text-anchor="middle" font-size="10" font-weight="700" fill="#92400e">csu_mmio_</text>
  <text x="1120" y="389" text-anchor="middle" font-size="10" font-weight="700" fill="#92400e">helper.c</text>

  <line x1="270" y1="416" x2="270" y2="436" stroke="#b45309" stroke-width="1.6" marker-end="url(#arrow-amber)"/>
  <line x1="620" y1="416" x2="620" y2="436" stroke="#b45309" stroke-width="1.6" marker-end="url(#arrow-amber)"/>
  <line x1="970" y1="416" x2="970" y2="436" stroke="#b45309" stroke-width="1.6" marker-end="url(#arrow-amber)"/>

  <!-- Layer 4: Makefile Dual Build Artifacts & 3 Backends -->
  <rect x="40" y="444" width="690" height="148" rx="10" fill="#f1f5f9" stroke="#64748b" stroke-width="1.5" stroke-dasharray="6 3"/>
  <rect x="52" y="438" width="256" height="20" rx="4" fill="#334155"/>
  <text x="180" y="452" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">Makefile 产物 1：lib_mac（macOS 主机研发）</text>

  <rect x="58" y="468" width="320" height="110" rx="8" fill="#ffffff" stroke="#475569" stroke-width="1.4"/>
  <rect x="58" y="468" width="320" height="26" rx="8" fill="#475569"/>
  <text x="218" y="485" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">PVBackend（黄金功能模型）</text>
  <text x="72" y="512" font-size="10.2" fill="#1e293b">• 子进程管道：npu_pv_ipc.h &lt;II&gt; 8B 帧头</text>
  <text x="72" y="530" font-size="10.2" fill="#334155">  QUERY_CAPS(0x1) / SUBMIT(0x2) / RST(0x3)</text>
  <text x="72" y="548" font-size="10.2" fill="#1e293b">• 零拷贝快轨：inproc=1 回调 + mem_view_t</text>
  <text x="72" y="566" font-size="9.8" fill="#64748b">• 适用：秒级 L0 冒烟与 CI 回归</text>

  <rect x="394" y="468" width="320" height="110" rx="8" fill="#ffffff" stroke="#0f766e" stroke-width="1.4"/>
  <rect x="394" y="468" width="320" height="26" rx="8" fill="#0f766e"/>
  <text x="554" y="485" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">SimBackend（Verilator RTL 周期仿真）</text>
  <text x="408" y="512" font-size="10.2" fill="#1e293b">• 10 函数 C ABI：npu_sim_bridge.h (void *h)</text>
  <text x="408" y="530" font-size="10.2" fill="#334155">  mmio_w/r32 · step_until_irq · set_axi_profile</text>
  <text x="408" y="548" font-size="10.2" fill="#1e293b">• 配置：phys_k0=&lt;8|2&gt;, fst, axi_check=1</text>
  <text x="408" y="566" font-size="9.8" fill="#64748b">• 适用：逐拍 RTL、SLVERR/DECERR 故障注入</text>

  <rect x="750" y="444" width="450" height="148" rx="10" fill="#eef2ff" stroke="#4f46e5" stroke-width="1.5" stroke-dasharray="6 3"/>
  <rect x="762" y="438" width="298" height="20" rx="4" fill="#4338ca"/>
  <text x="911" y="452" text-anchor="middle" font-size="10" font-weight="700" fill="#ffffff">Makefile 产物 2：lib_kv260 / .so（aarch64 板级 · 无 QEMU）</text>

  <rect x="768" y="468" width="290" height="110" rx="8" fill="#ffffff" stroke="#4338ca" stroke-width="1.5"/>
  <rect x="768" y="468" width="290" height="26" rx="8" fill="#4338ca"/>
  <text x="913" y="485" text-anchor="middle" font-size="11.5" font-weight="700" fill="#ffffff">LinuxUioBackend（KV260 实板）</text>
  <text x="782" y="512" font-size="10.2" fill="#1e293b">• /dev/uio0 MMIO (0xA000_0000, 64KB)</text>
  <text x="782" y="530" font-size="10.2" fill="#1e293b">• CMA / udmabuf0（48b 物理连续页）</text>
  <text x="782" y="548" font-size="10.2" fill="#1e293b">• EL0 DC CVAC/CIVAC + dsb sy 屏障</text>
  <text x="782" y="566" font-size="9.8" fill="#4338ca">• 远期零重写切换 drivers/accel/ DRM</text>

  <rect x="1070" y="468" width="114" height="110" rx="8" fill="#f8fafc" stroke="#64748b" stroke-width="1.2"/>
  <text x="1127" y="498" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">调试</text>
  <text x="1127" y="516" text-anchor="middle" font-size="11" font-weight="700" fill="#334155">PVBackend</text>
  <line x1="1086" y1="528" x2="1168" y2="528" stroke="#cbd5e1" stroke-width="1"/>
  <text x="1127" y="546" text-anchor="middle" font-size="9.8" fill="#475569">板端同机</text>
  <text x="1127" y="561" text-anchor="middle" font-size="9.8" fill="#475569">基准比对</text>

  <text x="620" y="608" text-anchor="middle" font-size="10" fill="#64748b">注：PVBackend 仅经 npu_pv_ipc.h、SimBackend 仅经 npu_sim_bridge.h 与 Runtime 通信；核心层禁止后端条件编译渗透。</text>
</svg>"""


def build_runtime_dma_fence_reset_drain_svg() -> str:
    """3.3 Blueprint 2: Zero-Trust 8-Slot DMA Physical Fence & Two-Stage AXI Soft-Reset Drain."""
    w, h = 1240, 680
    p = _svg_header(w, h)

    # Top Title Banner
    p.append(rect(24, 14, 1192, 48, "#0F172A", "#0F172A", rx=10))
    p.append(txt(620, 34, "无 SMMU / 非一致性异构 SoC 底层安全双闭环", 16.5, "#FFFFFF", "bold"))
    p.append(
        txt(
            620,
            52,
            "左栏：零信任 .npub 加载与全 8 槽 EXT_BASE[0..7] O(1) 物理围栏 · 右栏：ARM64 EL0 Cache 屏障与两阶段 AXI 排空防 CMA UAF",
            10.5,
            "#CBD5E1",
        )
    )

    # Left Column: Zero-Trust Load & 8-Slot DMA Fence
    p.append(rect(28, 74, 576, 574, "#F8FAFC", "#1E3A8A", rx=10, sw=1.6))
    p.append(rect(28, 74, 576, 28, "#1E3A8A", "#1E3A8A", rx=8))
    p.append(txt(316, 93, "左栏：零信任加载与全 8 槽 EXT_BASE[0..7] O(1) DMA 物理围栏", 11.5, "#FFFFFF", "bold"))

    # L1 Pain
    p.append(rect(46, 114, 540, 66, "#FEF2F2", "#DC2626", rx=6, sw=1.3))
    p.append(txt(316, 134, "硬件边界痛点（无片上 SMMU / 无长度寄存器）", 10.6, "#991B1B", "bold"))
    p.append(txt(58, 153, "• TMA 按 EXT_BASE[id] + ext_off32 直发 48b AXI 物理地址，无越界拦截", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(58, 170, "• 篡改 .npub 或过小 IO 缓冲将直接踩踏宿主机邻接物理内存", 9.3, "#991B1B", "bold", "start"))

    p.append(line(316, 180, 316, 200, "#2563EB", 1.7, "url(#arr-blue)"))

    # L2 Step 1 CRC
    p.append(rect(46, 202, 540, 68, "#EFF6FF", "#2563EB", rx=6, sw=1.3))
    p.append(txt(316, 222, "① 先验 Header CRC32 (<1 μs) → 再验 Payload CRC32", 10.6, "#1E40AF", "bold"))
    p.append(txt(58, 241, "• 校验 npub_size >= 128B 与 magic=='NPUB' 后立即验 header_crc32", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(58, 258, "• 验头 CRC 前禁读 offset/size，阻断脏偏移寻址", 9.3, "#1E40AF", "bold", "start"))

    p.append(line(316, 270, 316, 290, "#2563EB", 1.7, "url(#arr-blue)"))

    # L3 Step 2/3 Overflow & 3-Axis
    p.append(rect(46, 292, 540, 72, "#EFF6FF", "#2563EB", rx=6, sw=1.3))
    p.append(txt(316, 312, "② 防 uint64_t 整数回绕段检查 + 三轴硬件协商", 10.6, "#1E40AF", "bold"))
    p.append(txt(58, 331, "• offset <= npub_size && size <= npub_size - offset；段 64B、cmd 8B 对齐", 9.2, "#1E293B", "normal", "start"))
    p.append(txt(58, 349, "• ISA_VER(0x0000: 0x0101_0000 major=1,minor=0) / CAP_MASK / SKU_GEOM", 9.2, "#334155", "normal", "start"))

    p.append(line(316, 364, 316, 384, "#059669", 1.7, "url(#arr-green)"))

    # L4 Step 4 8-Slot Fence
    p.append(rect(46, 386, 540, 186, "#F0FDF4", "#059669", rx=6, sw=1.4))
    p.append(txt(316, 406, "③ SW-ECO-03：0x58–0x6F ext_io_min_bytes[3] + 全 8 槽 O(1) 围栏", 10.6, "#065F46", "bold"))

    slots = [
        (58, 418, "[0] Weights >= wgt_size"),
        (322, 418, "[4] Input0 >= ext_io_min[0]"),
        (58, 448, "[1] Arena >= arena_size"),
        (322, 448, "[5] Output >= ext_io_min[1]"),
        (58, 478, "[2] KV >= kv_size"),
        (322, 478, "[6] Const >= const_size"),
        (58, 508, "[3] CtrlSlot >= 64B"),
        (322, 508, "[7] Ext/L2 >= ext_io_min[2]"),
    ]
    for sx, sy, st in slots:
        p.append(rect(sx, sy, 252, 24, "#FFFFFF", "#6EE7B7", rx=4, sw=1.1))
        p.append(txt(sx + 126, sy + 16, st, 9, "#0F172A", "bold"))

    p.append(
        txt(
            316,
            555,
            "启用槽必验：64B 对齐 & paddr < 2^48 & paddr <= 2^48 - size_bytes · 未用槽强制清 0",
            9.2,
            "#065F46",
            "bold",
        )
    )

    # L5 Legacy Fallback
    p.append(rect(46, 584, 540, 50, "#FFFBEB", "#D97706", rx=6, sw=1.2))
    p.append(txt(316, 603, "旧包兼容回退（Iter-1 .npub，ext_io_min_bytes[] == 0）", 10, "#92400E", "bold"))
    p.append(txt(316, 622, "保留 0x948a92c0 Header CRC 兼容，自动回退加载期静态指令扫描推导跨度", 9.1, "#475569"))

    # Right Column: ARM64 EL0 Cache Barriers & Two-Stage Soft-Reset Drain
    p.append(rect(636, 74, 576, 574, "#F8FAFC", "#4338CA", rx=10, sw=1.6))
    p.append(rect(636, 74, 576, 28, "#4338CA", "#4338CA", rx=8))
    p.append(txt(924, 93, "右栏：ARM64 EL0 Cache 屏障与两阶段软复位排空防 UAF", 11.5, "#FFFFFF", "bold"))

    # R1 Pain
    p.append(rect(654, 114, 540, 66, "#FEF2F2", "#DC2626", rx=6, sw=1.3))
    p.append(txt(924, 134, "非一致性异构 SoC 痛点（PS Cache ↔ PL HP0 DDR）", 10.6, "#991B1B", "bold"))
    p.append(txt(666, 153, "• EL0 调 DC IVAC 触发 SIGILL；缺 dsb sy 使门铃早于脏行落 DDR", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(666, 170, "• 单拍硬复位挂死 AXI，提前 free_dma 释放 CMA 页触发宿主机内核 UAF", 9.3, "#991B1B", "bold", "start"))

    # R2 Normal Path Cache Coherency
    p.append(rect(654, 194, 540, 102, "#F0FDF4", "#059669", rx=6, sw=1.3))
    p.append(txt(924, 214, "正常态数据一致性闭环（DMA 首尾严格 64B Cache Line 隔离）", 10.5, "#065F46", "bold"))

    pills = [
        (666, 116, "DC CVAC", "+ dsb sy"),
        (798, 118, "DOORBELL", "0x004C = 1"),
        (932, 118, "IRQ RW1C", "0x0010 = 1"),
        (1066, 116, "DC CIVAC", "+ dsb sy"),
    ]
    for idx, (px, pw, pt1, pt2) in enumerate(pills):
        p.append(rect(px, 228, pw, 54, "#FFFFFF", "#059669", rx=6, sw=1.2))
        p.append(txt(px + pw / 2, 249, pt1, 9.6, "#065F46", "bold"))
        p.append(txt(px + pw / 2, 268, pt2, 9.2, "#334155"))
        if idx < 3:
            p.append(line(px + pw, 255, pills[idx + 1][0], 255, "#059669", 1.5, "url(#arr-green)"))

    # R3 Fault Drain State Machine
    p.append(rect(654, 310, 540, 324, "#EEF2FF", "#4338CA", rx=6, sw=1.4))
    p.append(txt(924, 330, "故障态两阶段软复位排空（ST_FAULT_DRAIN / ST_RESET_DRAIN）", 10.6, "#312E81", "bold"))

    # R3a Crash Dump
    p.append(rect(672, 344, 504, 56, "#FFFFFF", "#6366F1", rx=6, sw=1.2))
    p.append(txt(924, 363, "① 只读快照 Crash Dump（复位前采集，严禁先写复位抹掉现场）", 9.8, "#312E81", "bold"))
    p.append(txt(924, 384, "STATUS[29:0](fault_pc) · IRQ_STATUS(0x0010) · COMP_CODE(0x0054) · PIPE_BUSY[0..4]", 8.9, "#334155"))

    p.append(line(924, 400, 924, 418, "#334155", 1.6, "url(#arr)"))

    # R3b Soft Reset Drain
    p.append(rect(672, 420, 504, 68, "#FFFFFF", "#4338CA", rx=6, sw=1.4))
    p.append(txt(924, 440, "② 写 CSU_SOFT_RESET(0x0018)：bit[0] 核复位(保 EXT_BASE) / bit[31] 全局复位", 9.6, "#312E81", "bold"))
    p.append(txt(924, 459, "故障 ST_FAULT_DRAIN→FAULT(2'b11) · 写 0x0018 入 ST_RESET_DRAIN 抽干 AXI", 8.9, "#1E293B"))
    p.append(txt(924, 477, "安全不变式：!axi_inflight_any 达成前 STATUS[31:30] 恒报 RUN(2'b01)", 9.2, "#DC2626", "bold"))

    # Two branches
    p.append(line(796, 488, 796, 514, "#059669", 1.6, "url(#arr-green)"))
    p.append(line(1052, 488, 1052, 514, "#DC2626", 1.6, "url(#arr-red)"))

    # R3c Normal Recovery
    p.append(rect(672, 516, 244, 104, "#F0FDF4", "#059669", rx=6, sw=1.4))
    p.append(txt(794, 536, "③ 归 IDLE(2'b00) 正常恢复", 10, "#065F46", "bold"))
    p.append(txt(684, 557, "• !axi_inflight_any 排空完成", 9, "#1E293B", "normal", "start"))
    p.append(txt(684, 576, "• 写 1 清 IRQ_STATUS (RW1C)", 9, "#1E293B", "normal", "start"))
    p.append(txt(684, 595, "• 安全复跑或调 free_dma()", 9, "#065F46", "bold", "start"))

    # R3d Poisoned Isolation
    p.append(rect(932, 516, 244, 104, "#FEF2F2", "#DC2626", rx=6, sw=1.6))
    p.append(txt(1054, 536, "排空超时 → POISONED 永久隔离", 10, "#991B1B", "bold"))
    p.append(txt(944, 557, "• STATUS 仍卡 RUN(2'b01)", 9, "#1E293B", "normal", "start"))
    p.append(txt(944, 576, "• 总线存在孤儿在途 DMA", 9, "#991B1B", "bold", "start"))
    p.append(txt(944, 595, "• 严禁调 free_dma() 防 UAF!", 9, "#DC2626", "bold", "start"))

    # Footer Note
    p.append(
        txt(
            620,
            666,
            "注：SimBackend 通过 npu_sim_set_axi_profile(fault_addr_or_0) 或 ddr_read_fn/ddr_write_fn 返回 SLVERR(2)/DECERR(3) 注入故障；bresp_hook 仅作写完成观测。",
            9.5,
            "#475569",
        )
    )

    p.append("</svg>")
    return "\n".join(p)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    outputs = [
        ("kernel_contract_v2_decoupling.svg", build_kernel_contract_v2_decoupling_svg()),
        ("kernel_gemm_pingpong_timeline.svg", build_kernel_gemm_pingpong_timeline_svg()),
        ("runtime_hal_polymorphic_arch.svg", build_runtime_hal_polymorphic_arch_svg()),
        ("runtime_dma_fence_reset_drain.svg", build_runtime_dma_fence_reset_drain_svg()),
    ]
    for fname, content in outputs:
        out_p = ASSETS / fname
        out_p.write_text(content, encoding="utf-8")
        print(f"Generated {out_p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
