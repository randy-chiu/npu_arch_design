#!/usr/bin/env python3
"""Generate geometrically audited SVGs for L1 docs/software_design_master.md (1.3 Blueprints A & B).

Outputs:
  - docs/assets/npu_software_stack_arch.svg     (Fig 2-1: 4-Zone Software Stack & Isolated Dual-Layer Verification)
  - docs/assets/npu_fullstack_job_lifecycle.svg (Fig 3-1: End-to-End Job Lifecycle, 8-Slot DMA Fence & 2-Stage Reset Drain)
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
    size: float = 12,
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
    sw: float = 1.8,
    marker: str = "url(#arr)",
    dash: str = "",
) -> str:
    m = f' marker-end="{marker}"' if marker else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{m}{d}/>'


def polyline(
    pts: list[tuple[float, float]],
    stroke: str = "#334155",
    sw: float = 1.8,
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
        '    <path d="M0,1 L9,5 L0,9 z" fill="#16A34A"/>',
        "  </marker>",
        '  <marker id="arr-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#7C3AED"/>',
        "  </marker>",
        '  <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '    <path d="M0,1 L9,5 L0,9 z" fill="#B91C1C"/>',
        "  </marker>",
        "</defs>",
        rect(0, 0, w, h, "#F8FAFC", "#CBD5E1", rx=12, sw=1.5),
    ]


def build_npu_software_stack_arch_svg() -> str:
    """Blueprint A: L1 Fig 2-1 Software Stack & Dual-Layer Isolated Verification."""
    w, h = 1240, 848
    p = _svg_header(w, h)

    # Top Title Banner
    p.append(rect(20, 14, 1200, 52, "#0F172A", "#0F172A", rx=10))
    p.append(
        txt(
            620,
            37,
            "NPU 软件全栈总体架构图（No-SU · 重离线静态编译证明 · 零固件 8 原语 HAL）",
            17,
            "#FFFFFF",
            "bold",
        )
    )
    p.append(
        txt(
            620,
            56,
            "docs/software_design_master.md · 图 2-1 · 对齐 ISA v1.0 / P1 MAS 端口契约 / SW-ECO-01..03 冻结基线",
            11,
            "#CBD5E1",
        )
    )

    # === ZONE 1: Offline Static Compilation & Whitebox Kernel Layer ===
    p.append(rect(20, 78, 1180, 276, "#EFF6FF", "#2563EB", rx=10, sw=1.6))
    p.append(rect(20, 78, 1180, 28, "#2563EB", "#2563EB", rx=10))
    p.append(
        txt(
            610,
            97,
            "① Zone 1 · 离线静态编译与白盒算子层（Host 开发机 · Python 确定性构建 · 零板端动态调度）",
            13,
            "#FFFFFF",
            "bold",
        )
    )

    # Z1_IN
    p.append(rect(34, 118, 138, 120, "#FFFFFF", "#93C5FD", rx=6, sw=1.3))
    p.append(txt(103, 137, "外部输入", 11.5, "#1E40AF", "bold"))
    p.append(txt(44, 157, "• ONNX 静态图", 10, "#1E293B", "normal", "start"))
    p.append(txt(44, 176, "• 量化校准集", 10, "#1E293B", "normal", "start"))
    p.append(txt(44, 195, "• SKU Profile", 10, "#1E293B", "normal", "start"))
    p.append(txt(44, 213, "  (PHYS_K0/L1/", 9.2, "#475569", "normal", "start"))
    p.append(txt(44, 228, "   Cap Mask)", 9.2, "#475569", "normal", "start"))

    p.append(line(172, 178, 198, 178, "#2563EB", 1.8, "url(#arr-blue)"))

    # Z1_32A
    p.append(rect(200, 118, 198, 120, "#FFFFFF", "#2563EB", rx=6, sw=1.4))
    p.append(txt(299, 137, "3.2a Frontend & Quant", 11.5, "#1E40AF", "bold"))
    p.append(txt(210, 157, "• GraphIR 构建与静态形状校验", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(210, 175, "• Union-Find 最大无环子图聚合", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(210, 193, "• Layer A/B 融合 (PPU/Macro)", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(210, 211, "• per_channel / per_tensor PTQ", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(210, 229, "• act_zp 尾块填充 vs relu_zp", 9.6, "#0F766E", "bold", "start"))

    p.append(line(398, 178, 424, 178, "#2563EB", 1.8, "url(#arr-blue)"))

    # Z1_32B
    p.append(rect(426, 118, 214, 120, "#FFFFFF", "#2563EB", rx=6, sw=1.4))
    p.append(txt(533, 137, "3.2b Scheduler & L1 Alloc", 11.5, "#1E40AF", "bold"))
    p.append(txt(436, 157, "• ScheduleIR / TileSpec 全局寻优", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(436, 175, "• 4-BG 时空拼箱 & 全6对跨BG乒乓", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(436, 193, "• @AGU pp_xor 无混叠充要校验", 9.6, "#0F766E", "bold", "start"))
    p.append(txt(436, 211, "• 2×16KB 双 ACC 乒乓 + Arena 着色", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(436, 229, "• 4-Level Loop + 8-Slot AGU", 9.6, "#1E293B", "normal", "start"))

    p.append(line(640, 178, 666, 178, "#2563EB", 1.8, "url(#arr-blue)"))

    # Z1_32C
    p.append(rect(668, 118, 224, 120, "#FFFFFF", "#2563EB", rx=6, sw=1.4))
    p.append(txt(780, 137, "3.2c Codegen & StaticGate", 11.5, "#1E40AF", "bold"))
    p.append(txt(678, 157, "• MachineIR 重定位 + CSR LICM", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(678, 175, "• 全16槽 EVT[0..15] 干涉图统一着色", 9.6, "#0F766E", "bold", "start"))
    p.append(txt(678, 193, "• 向量时钟证明: 0死锁/0串扰/#SET==#WAIT", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(678, 211, "• L1/ACC 越界拦截 + SSOT 64b 编码", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(678, 229, "• EXT_BASE[0..7] 跨度静态推导", 9.6, "#B45309", "bold", "start"))

    p.append(line(892, 178, 918, 178, "#D97706", 2.0, "url(#arr-amber)"))

    # Z1_NPUB
    p.append(rect(920, 118, 266, 120, "#FEF3C7", "#D97706", rx=6, sw=1.8))
    p.append(txt(1053, 137, ".npub 静态可执行镜像", 11.5, "#92400E", "bold"))
    p.append(txt(930, 156, "• 128B NpubHeader (0x58: ext_io_min[3])", 9.2, "#78350F", "bold", "start"))
    p.append(txt(930, 174, "• CmdStream（64B 对齐，8B/条）", 9.5, "#1E293B", "normal", "start"))
    p.append(txt(930, 192, "• WeightBlob（6D 分形预重排，RO）", 9.5, "#1E293B", "normal", "start"))
    p.append(txt(930, 210, "• ConstBlob + 双 IEEE CRC32", 9.5, "#1E293B", "normal", "start"))
    p.append(txt(1053, 229, "唯一离线→板端冻结二进制契约", 9.4, "#B45309", "bold"))

    # Bidirectional vertical links inside Zone 1
    p.append(line(490, 238, 490, 258, "#0D9488", 1.8, "url(#arr-teal)"))
    p.append(line(510, 258, 510, 238, "#0D9488", 1.8, "url(#arr-teal)"))
    p.append(line(690, 258, 690, 238, "#0D9488", 1.8, "url(#arr-teal)"))
    p.append(line(750, 258, 610, 238, "#7C3AED", 1.6, "url(#arr-purple)", "4,2"))

    # Z1_31 Whitebox Contract bar
    p.append(rect(200, 260, 512, 82, "#F0FDFA", "#0D9488", rx=6, sw=1.5))
    p.append(txt(456, 279, "3.1 OpKernel & Whitebox Contract（sw/compiler/ir/op_contract.py）", 11, "#0F766E", "bold"))
    p.append(txt(212, 299, "• 5 项白盒契约：ShapeSpec / LayoutDtype / OpTrait / BufferDemand(pong_bg) / ResourceDemand", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(212, 317, "• Tier-1 保底 + Tier-2 TacticPool (@register_tactic 零侵入注册)", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(212, 334, "• KernelSegment 发射：局部虚拟事件 local_evt(0..k-1) + SyncAnchor（禁硬编码物理 EVT）", 9.3, "#065F46", "bold", "start"))

    # Z1_COST Two-level Cost Model bar
    p.append(rect(728, 260, 458, 82, "#F5F3FF", "#7C3AED", rx=6, sw=1.5))
    p.append(txt(957, 279, "两级代价评估体系（1.4 PPA 守护标定 · WP-18）", 11, "#5B21B6", "bold"))
    p.append(txt(740, 299, "• Level-1: hw_cost_primitives.py 解析周期原语（冷启动/快速剪枝）", 9.5, "#1E293B", "normal", "start"))
    p.append(txt(740, 317, "• Level-2: CA TacticCostCache 实测周期缓存（命中时强制优先覆盖 Level-1）", 9.5, "#1E293B", "normal", "start"))
    p.append(txt(740, 334, "• 24 点实测校准基线：MAE 3.08% · Max 9.08%", 9.5, "#5B21B6", "bold", "start"))

    # Transition label between Zone 1 and Zone 2
    p.append(polyline([(1053, 238), (1053, 366), (452, 366), (452, 412)], "#D97706", 2.2, "url(#arr-amber)"))
    p.append(rect(590, 356, 304, 20, "#FEF3C7", "#D97706", rx=4, sw=1.1))
    p.append(txt(742, 370, ".npub 静态镜像传输（唯一跨栈离线→板端边界）", 9.8, "#92400E", "bold"))

    # === ZONE 2: Host Zero-Firmware Runtime & 8-Primitive NpuHal ===
    p.append(rect(20, 382, 1180, 152, "#F0FDF4", "#16A34A", rx=10, sw=1.6))
    p.append(rect(20, 382, 1180, 28, "#16A34A", "#16A34A", rx=10))
    p.append(
        txt(
            610,
            401,
            "② Zone 2 · 3.3 Host C Runtime 与 8 原语 NpuHal（零板载固件 · 零信任加载 · 全 8 槽 O(1) DMA 围栏）",
            13,
            "#FFFFFF",
            "bold",
        )
    )

    # Z2_API
    p.append(rect(34, 418, 228, 104, "#FFFFFF", "#16A34A", rx=6, sw=1.3))
    p.append(txt(148, 437, "6 个公开 C API (npu_hal.h)", 11, "#166534", "bold"))
    p.append(txt(46, 458, "• npu_ctx_create / destroy", 9.8, "#1E293B", "normal", "start"))
    p.append(txt(46, 476, "• npu_model_load / unload", 9.8, "#1E293B", "normal", "start"))
    p.append(txt(46, 494, "• npu_kv_bind_table", 9.8, "#1E293B", "normal", "start"))
    p.append(txt(46, 512, "• npu_session_run", 9.8, "#1E293B", "normal", "start"))

    p.append(line(262, 470, 286, 470, "#16A34A", 1.8, "url(#arr-green)"))

    # Z2_LOAD
    p.append(rect(288, 418, 328, 104, "#FFFFFF", "#16A34A", rx=6, sw=1.4))
    p.append(txt(452, 437, "npub_loader.h · 零信任校验与 8 槽围栏", 11, "#166534", "bold"))
    p.append(txt(300, 457, "• 双 IEEE CRC32 + 64B 对齐防整数溢出回绕", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(300, 475, "• 三轴协商：isa_ver / cap_mask / sku_geom", 9.6, "#1E293B", "normal", "start"))
    p.append(txt(300, 493, "• 全 8 槽 EXT_BASE[0..7] O(1) 物理容量围栏", 9.6, "#065F46", "bold", "start"))
    p.append(txt(300, 511, "• 64B npu_ctrl_slot_t (seq_pos / kv_page_tbl)", 9.6, "#1E293B", "normal", "start"))

    p.append(line(616, 470, 640, 470, "#16A34A", 1.8, "url(#arr-green)"))

    # Z2_HAL
    p.append(rect(642, 418, 260, 104, "#FFFFFF", "#16A34A", rx=6, sw=1.4))
    p.append(txt(772, 437, "npu_hal_ops_t（8 原语契约）", 11, "#166534", "bold"))
    p.append(txt(654, 457, "• open / close / query_caps", 9.8, "#1E293B", "normal", "start"))
    p.append(txt(654, 475, "• alloc_dma / free_dma / sync_cache", 9.8, "#1E293B", "normal", "start"))
    p.append(txt(654, 493, "• submit_and_wait / soft_reset", 9.8, "#1E293B", "normal", "start"))
    p.append(txt(654, 511, "• EL0 DC CVAC / CIVAC + dsb sy", 9.6, "#0F766E", "bold", "start"))

    p.append(line(902, 470, 926, 470, "#16A34A", 1.8, "url(#arr-green)"))

    # Z2_BE
    p.append(rect(928, 418, 258, 104, "#FFFFFF", "#16A34A", rx=6, sw=1.4))
    p.append(txt(1057, 436, "三端多态后端（无 QEMU）", 11, "#166534", "bold"))
    p.append(rect(938, 444, 238, 22, "#F0FDF4", "#86EFAC", rx=4, sw=1.1))
    p.append(txt(1057, 459, "PVBackend（IPC / inproc 功能参考）", 9.5, "#14532D", "bold"))
    p.append(rect(938, 470, 238, 22, "#F0FDF4", "#86EFAC", rx=4, sw=1.1))
    p.append(txt(1057, 485, "SimBackend（npu_sim_bridge RTL）", 9.5, "#14532D", "bold"))
    p.append(rect(938, 496, 238, 22, "#F0FDF4", "#86EFAC", rx=4, sw=1.1))
    p.append(txt(1057, 511, "LinuxUioBackend（KV260 UIO+CMA）", 9.5, "#14532D", "bold"))

    # Zone 2 -> Zone 3 MMIO & Cache arrows
    p.append(polyline([(772, 522), (772, 546), (224, 546), (224, 590)], "#334155", 1.9, "url(#arr)"))
    p.append(rect(340, 536, 326, 19, "#F1F5F9", "#64748B", rx=4, sw=1.0))
    p.append(txt(503, 549, "MMIO: EXT_BASE[0..7] / Doorbell / SoftReset / RW1C", 9.3, "#0F172A", "bold"))
    p.append(line(1057, 522, 1057, 590, "#0D9488", 1.9, "url(#arr-teal)", "4,3"))
    p.append(rect(958, 536, 198, 19, "#F0FDFA", "#0D9488", rx=4, sw=1.0))
    p.append(txt(1057, 549, "DC CVAC / CIVAC + dsb sy", 9.3, "#0F766E", "bold"))

    # === ZONE 3: No-SU Hardware Execution Platform ===
    p.append(rect(20, 558, 1180, 144, "#F1F5F9", "#334155", rx=10, sw=1.6))
    p.append(rect(20, 558, 1180, 28, "#334155", "#334155", rx=10))
    p.append(
        txt(
            610,
            577,
            "③ Zone 3 · 硬件执行平台（No-SU 架构 · 唯一 Global CSU · 5 异步管道 · 48-bit EXT_BASE 寻址）",
            13,
            "#FFFFFF",
            "bold",
        )
    )

    # Z3_CSU
    p.append(rect(34, 594, 380, 96, "#FFFFFF", "#0F172A", rx=6, sw=1.7))
    p.append(txt(224, 613, "1× Global CSU（0x0000–0x0198 MMIO）", 11, "#0F172A", "bold"))
    p.append(txt(46, 633, "• EXT_BASE[0..7] 48-bit + Doorbell（恢复 G1..G6 CSR）", 9.5, "#1E293B", "normal", "start"))
    p.append(txt(46, 652, "• 两阶段排空 CSU_SOFT_RESET（!axi_inflight_any 前恒报 RUN）", 9.3, "#B91C1C", "bold", "start"))
    p.append(txt(46, 671, "• IRQ_STATUS (RW1C) + WDT_TIMEOUT + PERF_CYCLE/PIPE_BUSY", 9.3, "#1E293B", "normal", "start"))

    p.append(line(414, 642, 440, 642, "#334155", 1.8, "url(#arr)"))

    # Z3_CORE
    p.append(rect(442, 594, 448, 96, "#FFFFFF", "#334155", rx=6, sw=1.5))
    p.append(txt(666, 613, "1~4× NPU Core（GEN1_4T / KV260_K2/K4 / GEN2_20T）", 11, "#0F172A", "bold"))
    p.append(txt(454, 633, "• 5 异步管道：P0 TMA_LD(pad_val) | P1 TMA_ST | P2 MXU | P3 PPU | P4 VEC", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(454, 652, "• 9×16 Crossbar + 4-BG 16-Bank L1 (256/512KB) + 双 ACC (2×16KB)", 9.4, "#1E293B", "normal", "start"))
    p.append(txt(454, 671, "• 16×4b 对称 Event (EVT[0..15]) + 4-Level Loop + 8-Slot AGU + 4KB LUT", 9.3, "#1E40AF", "bold", "start"))

    p.append(line(890, 642, 916, 642, "#334155", 1.8, "url(#arr)"))

    # Z3_DDR
    p.append(rect(918, 594, 268, 96, "#FFFFFF", "#334155", rx=6, sw=1.5))
    p.append(txt(1052, 613, "共享 DDR / CMA 物理内存池", 11, "#0F172A", "bold"))
    p.append(txt(930, 634, "• [0] Weights(RO)  [1] Arena(RW)", 9.5, "#1E293B", "normal", "start"))
    p.append(txt(930, 653, "• [2] KV-Cache(RW) [3] CtrlSlot(64B)", 9.5, "#1E293B", "normal", "start"))
    p.append(txt(930, 672, "• [4] In0 [5] Out [6] Const [7] Ext/L2", 9.5, "#1E293B", "normal", "start"))

    # === ZONE 4: Physically Isolated Blind QA & PPA Calibration Platform (20-Seat Roster) ===
    p.append(rect(20, 718, 1180, 114, "#FEF2F2", "#B91C1C", rx=10, sw=1.8, dash="6,4"))
    p.append(rect(20, 718, 1180, 28, "#B91C1C", "#B91C1C", rx=10))
    p.append(
        txt(
            610,
            737,
            "④ Zone 4 · 物理隔离的周期标定（1.4）与零同源独立盲测防线（4.1–4.4 · 仅经 .npub / Golden / MMIO 耦合）",
            12.5,
            "#FFFFFF",
            "bold",
        )
    )

    z4_cards = [
        ("1.4 PPA 守护 · CA Model", "周期真源反哺 TacticCostCache", "#F5F3FF", "#7C3AED"),
        ("4.1 HW DV · PV & RTL", "独立功能黄金模型与排空仿真", "#FFFFFF", "#B91C1C"),
        ("4.2 Kernel QA · eval_kernel", "FP64/Fraction 尾块与分形盲测", "#FFFFFF", "#B91C1C"),
        ("4.3 Compiler QA · 负面/最优", "23/23 异常注入 + ECO 扩展盲测", "#FFFFFF", "#B91C1C"),
        ("4.4 Sys/E2E QA · 全栈终验", "8 槽围栏/脏 Cache/跨 SKU 0-ULP", "#FFFFFF", "#B91C1C"),
    ]
    for idx, (zt1, zt2, zfill, zstk) in enumerate(z4_cards):
        zx = 34 + idx * 232
        p.append(rect(zx, 756, 220, 62, zfill, zstk, rx=6, sw=1.4))
        p.append(txt(zx + 110, 779, zt1, 10.2, "#0F172A", "bold"))
        p.append(txt(zx + 110, 801, zt2, 9.2, "#334155"))

    # Feedback line from 1.4 CA Model (Zone 4) & .npub observation along outer right margin x=1214
    p.append(polyline([(1200, 178), (1216, 178), (1216, 787), (1182, 787)], "#B91C1C", 1.6, "url(#arr-red)", "5,3"))
    p.append(line(666, 690, 666, 718, "#B91C1C", 1.6, "url(#arr-red)", "4,3"))

    p.append("</svg>")
    return "\n".join(p)


def build_npu_fullstack_job_lifecycle_svg() -> str:
    """Blueprint B: L1 Fig 3-1 Cross-Stack Job Lifecycle, 8-Slot Fence & 2-Stage Soft-Reset Drain."""
    w, h = 1240, 724
    p = _svg_header(w, h)

    # Top Title Banner
    p.append(rect(20, 14, 1200, 52, "#0F172A", "#0F172A", rx=10))
    p.append(
        txt(
            620,
            37,
            "跨栈推理作业全生命周期闭环与两阶段软复位排空机理图（步骤 1–8 正常路径 + E1–E4 异常排空）",
            16.5,
            "#FFFFFF",
            "bold",
        )
    )
    p.append(
        txt(
            620,
            56,
            "docs/software_design_master.md · 图 3-1 · 零信任加载 → 全 8 槽 O(1) DMA 物理围栏 → EL0 Cache 屏障 → 两阶段 AXI 排空防 UAF",
            11,
            "#CBD5E1",
        )
    )

    # 4 Vertical Swimlanes (y=78..528)
    lanes = [
        (20, 236, "1. 离线产物 / 共享 DDR (CMA)", "#FFFBEB", "#D97706"),
        (272, 326, "2. Host C Runtime (EL0 / 8原语 HAL)", "#F0FDF4", "#16A34A"),
        (614, 282, "3. Global CSU (MMIO 控制面)", "#F1F5F9", "#334155"),
        (912, 308, "4. NPU Core (5 管道 / L1 / 双 ACC)", "#EFF6FF", "#2563EB"),
    ]
    for lx, lw, ltitle, lfill, lstk in lanes:
        p.append(rect(lx, 78, lw, 452, lfill, lstk, rx=8, sw=1.5))
        p.append(rect(lx, 78, lw, 28, lstk, lstk, rx=8))
        p.append(txt(lx + lw / 2, 97, ltitle, 11.5, "#FFFFFF", "bold"))

    # Step 1 (Lane 1)
    p.append(rect(32, 118, 212, 82, "#FFFFFF", "#D97706", rx=6, sw=1.4))
    p.append(txt(138, 136, "1. 离线 .npub 落盘", 11, "#92400E", "bold"))
    p.append(txt(42, 154, "• 128B NpubHeader (+ext_io_min)", 9.2, "#1E293B", "normal", "start"))
    p.append(txt(42, 171, "• 64B对齐 Cmd / Weight / Const", 9.2, "#1E293B", "normal", "start"))
    p.append(txt(42, 188, "• Header + Payload 双 IEEE CRC32", 9.2, "#B45309", "bold", "start"))

    p.append(line(244, 158, 282, 158, "#16A34A", 1.8, "url(#arr-green)"))

    # Step 2 (Lane 2)
    p.append(rect(284, 118, 302, 82, "#FFFFFF", "#16A34A", rx=6, sw=1.4))
    p.append(txt(435, 136, "2. npu_model_load 零信任校验", 11, "#166534", "bold"))
    p.append(txt(296, 154, "• 先验双 CRC32 防篡改截断，防 uint64 回绕", 9.4, "#1E293B", "normal", "start"))
    p.append(txt(296, 171, "• 三轴协商：isa_ver / cap_mask / sku_geom", 9.4, "#1E293B", "normal", "start"))
    p.append(txt(296, 188, "• 段偏移 64B 对齐 (CmdStream 8B 对齐)", 9.4, "#1E293B", "normal", "start"))

    # Step 3 (Lane 2 -> Lane 3)
    p.append(rect(284, 212, 302, 102, "#FFFFFF", "#0D9488", rx=6, sw=1.5))
    p.append(txt(435, 230, "3. 全 8 槽 EXT_BASE[0..7] O(1) 围栏与重定位", 10.6, "#0F766E", "bold"))
    p.append(txt(296, 248, "• [0]Wgt(RO)  [1]Arena(RW) [2]KV(RW) [3]Ctrl(64B)", 9.1, "#1E293B", "normal", "start"))
    p.append(txt(296, 265, "• [4]In0(RO)  [5]Out(WO)   [6]Const  [7]Ext/L2", 9.1, "#1E293B", "normal", "start"))
    p.append(txt(296, 283, "• 硬校验: 48-bit 范围、64B 对齐、size>=min_bytes", 9.1, "#065F46", "bold", "start"))
    p.append(txt(296, 300, "• 未用槽位强制写 0（阻断无 SMMU 越界 DMA）", 9.1, "#B91C1C", "bold", "start"))

    p.append(line(586, 262, 624, 262, "#334155", 1.8, "url(#arr)"))
    p.append(rect(626, 232, 258, 60, "#FFFFFF", "#334155", rx=6, sw=1.3))
    p.append(txt(755, 254, "锁存 CSU_EXT_BASE_LO/HI[0..7]", 10.5, "#0F172A", "bold"))
    p.append(txt(755, 274, "MMIO 0x0100 + 8*k (48-bit 物理基址)", 9.5, "#475569"))

    # Step 4 (Lane 2 -> Lane 1)
    p.append(rect(284, 326, 302, 54, "#F0FDFA", "#0D9488", rx=6, sw=1.4))
    p.append(txt(435, 346, "4. EL0 非一致性缓存清洗 + 全系统屏障", 10.6, "#0F766E", "bold"))
    p.append(txt(435, 366, "DC CVAC (Cmd / In / CtrlSlot) + dsb sy", 9.6, "#065F46", "bold"))

    p.append(line(284, 353, 244, 353, "#0D9488", 1.8, "url(#arr-teal)"))
    p.append(rect(32, 326, 210, 54, "#FFFFFF", "#0D9488", rx=6, sw=1.3))
    p.append(txt(137, 348, "脏 Cache 行刷入物理 DDR", 10.2, "#0F766E", "bold"))
    p.append(txt(137, 366, "确保 PL AXI Master 读到新值", 9.2, "#475569"))

    # Step 5 (Lane 2 -> Lane 3 -> Lane 4)
    p.append(rect(284, 392, 302, 46, "#FFFFFF", "#16A34A", rx=6, sw=1.3))
    p.append(txt(435, 412, "5. volatile 写 CSU_DOORBELL", 10.6, "#166534", "bold"))
    p.append(txt(435, 428, "核窗口 0x0040 + 0x20*i 单拥有者提交", 9.2, "#475569"))

    p.append(line(586, 415, 624, 415, "#334155", 1.8, "url(#arr)"))
    p.append(rect(626, 384, 258, 62, "#FFFFFF", "#0F172A", rx=6, sw=1.5))
    p.append(txt(755, 404, "硬件自动恢复 G1..G6 Shadow CSR", 10, "#0F172A", "bold"))
    p.append(txt(755, 421, "清零 EVT[0..15] / Loop / AGU", 9.4, "#334155"))
    p.append(txt(755, 437, "STATUS.STATE ← RUN (2'b01)", 9.4, "#1E40AF", "bold"))

    p.append(line(884, 415, 922, 415, "#2563EB", 1.8, "url(#arr-blue)"))

    # Step 6 (Lane 4 -> DDR)
    p.append(rect(924, 326, 284, 120, "#FFFFFF", "#2563EB", rx=6, sw=1.5))
    p.append(txt(1066, 346, "6. 5 管道异步并发执行 (No-SU)", 11, "#1E40AF", "bold"))
    p.append(txt(936, 366, "• TMA_LD (pad_val=act_zp) / TMA_ST", 9.4, "#1E293B", "normal", "start"))
    p.append(txt(936, 384, "• MXU (PHYS_K0 透明折叠) + 双 ACC", 9.4, "#1E293B", "normal", "start"))
    p.append(txt(936, 402, "• PPU 单遍融合写回 + VEC/SFU", 9.4, "#1E293B", "normal", "start"))
    p.append(txt(936, 420, "• EVT[0..15] 干涉图着色同步零串扰", 9.4, "#065F46", "bold", "start"))
    p.append(txt(936, 436, "• AXI DMA 写回 DDR Out[5] / KV[2]", 9.4, "#1E40AF", "bold", "start"))

    # Step 7 (Lane 4 -> Lane 3 -> Lane 2)
    p.append(line(1066, 446, 1066, 486, "#2563EB", 1.6))
    p.append(line(1066, 486, 886, 486, "#334155", 1.8, "url(#arr)"))
    p.append(rect(626, 460, 258, 54, "#FFFFFF", "#334155", rx=6, sw=1.4))
    p.append(txt(755, 481, "7. IRQ ALL_DONE + RW1C 清中断", 10.4, "#0F172A", "bold"))
    p.append(txt(755, 500, "读 PERF_CYCLE / PIPE_BUSY / COMP_CODE", 9.1, "#475569"))

    p.append(line(626, 486, 588, 486, "#16A34A", 1.8, "url(#arr-green)"))

    # Step 8 (Lane 2 -> Lane 1)
    p.append(rect(284, 460, 302, 54, "#F0FDFA", "#0D9488", rx=6, sw=1.4))
    p.append(txt(435, 481, "8. EL0 DC CIVAC + dsb sy 回读 Output", 10.5, "#0F766E", "bold"))
    p.append(txt(435, 500, "废止旧缓存行并完成屏障后回读（禁 EL0 DC IVAC）", 9.1, "#334155"))

    p.append(line(284, 486, 244, 486, "#0D9488", 1.8, "url(#arr-teal)"))
    p.append(rect(32, 460, 210, 54, "#FFFFFF", "#D97706", rx=6, sw=1.3))
    p.append(txt(137, 482, "读取 DDR Out[5] 最新结果", 10.2, "#92400E", "bold"))
    p.append(txt(137, 500, "Row-Major 逐比特 0-ULP 交付", 9.2, "#475569"))

    # === EXCEPTION & 2-STAGE DRAIN BRANCH (E1..E4) ===
    p.append(rect(20, 546, 1200, 162, "#FEF2F2", "#B91C1C", rx=10, sw=1.8, dash="6,4"))
    p.append(rect(20, 546, 1200, 28, "#B91C1C", "#B91C1C", rx=10))
    p.append(
        txt(
            620,
            565,
            "异常分支与两阶段在途 AXI 排空闭环（E1–E4 · 任一 Fault/超时触发 · 严禁未排空提前释放 CMA 物理页）",
            12.5,
            "#FFFFFF",
            "bold",
        )
    )

    # E1
    p.append(rect(34, 586, 268, 108, "#FFFFFF", "#B91C1C", rx=6, sw=1.4))
    p.append(txt(168, 606, "E1 · 硬件故障或看门狗触发", 11, "#991B1B", "bold"))
    p.append(txt(46, 626, "• CSU_IRQ_STATUS 异常位置位：", 9.4, "#1E293B", "normal", "start"))
    p.append(txt(46, 644, "  ILLEGAL_INSN | L1_OOB | AXI_ERR", 9.2, "#991B1B", "bold", "start"))
    p.append(txt(46, 662, "  EVENT_OVF | LOOP_ERR | WDT", 9.2, "#991B1B", "bold", "start"))
    p.append(txt(46, 680, "• 或 Host 等待超出 timeout_ms", 9.2, "#475569", "normal", "start"))

    p.append(line(302, 640, 328, 640, "#B91C1C", 1.9, "url(#arr-red)"))

    # E2
    p.append(rect(330, 586, 268, 108, "#FFFFFF", "#B91C1C", rx=6, sw=1.4))
    p.append(txt(464, 606, "E2 · 复位前先采 Crash Dump", 11, "#991B1B", "bold"))
    p.append(txt(342, 626, "• 严禁直接写复位抹掉故障现场!", 9.4, "#B91C1C", "bold", "start"))
    p.append(txt(342, 645, "• 只读快照 STATUS.CUR_PC (fault_pc)", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(342, 663, "• 快照 CSU_IRQ_STATUS / COMP_CODE", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(342, 681, "• 快照 PIPE_BUSY[0..4] 锁定挂死管道", 9.3, "#1E293B", "normal", "start"))

    p.append(line(598, 640, 624, 640, "#B91C1C", 1.9, "url(#arr-red)"))

    # E3
    p.append(rect(626, 586, 286, 108, "#FFF1F2", "#B91C1C", rx=6, sw=2.0))
    p.append(txt(769, 606, "E3 · CSU_SOFT_RESET 两阶段排空", 11, "#991B1B", "bold"))
    p.append(txt(638, 625, "• core_stop_fetch=1 封锁新 AR / AW", 9.3, "#1E293B", "normal", "start"))
    p.append(txt(638, 643, "• 在途读丢弃至 RLAST；已发 AW 补齐 WLAST", 9.1, "#1E293B", "normal", "start"))
    p.append(txt(638, 662, "★ !axi_inflight_any 前 STATE 恒报 RUN", 9.4, "#B91C1C", "bold", "start"))
    p.append(txt(638, 680, "• 排空超时严禁 free_dma 释放 CMA 页!", 9.3, "#991B1B", "bold", "start"))

    p.append(line(912, 640, 938, 640, "#B91C1C", 1.9, "url(#arr-red)"))

    # E4
    p.append(rect(940, 586, 266, 108, "#FFFFFF", "#16A34A", rx=6, sw=1.5))
    p.append(txt(1073, 606, "E4 · 归 IDLE/FAULT 安全复跑", 11, "#166534", "bold"))
    p.append(txt(952, 626, "• 在途清零后发 core_soft_rst_req", 9.4, "#1E293B", "normal", "start"))
    p.append(txt(952, 645, "• STATUS.STATE 脱离 RUN 归 IDLE", 9.4, "#166534", "bold", "start"))
    p.append(txt(952, 663, "• Host RW1C 清 CSU_IRQ_STATUS", 9.4, "#1E293B", "normal", "start"))
    p.append(txt(952, 681, "• 安全回收 CMA 或重发下一正常 Job", 9.4, "#1E293B", "normal", "start"))

    p.append("</svg>")
    return "\n".join(p)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    outputs = [
        ("npu_software_stack_arch.svg", build_npu_software_stack_arch_svg()),
        ("npu_fullstack_job_lifecycle.svg", build_npu_fullstack_job_lifecycle_svg()),
    ]
    for fname, content in outputs:
        out_p = ASSETS / fname
        out_p.write_text(content, encoding="utf-8")
        print(f"Generated {out_p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
