#!/usr/bin/env python3
"""Generate publication-grade hardware microarchitecture & pipeline SVG schematics.

Outputs into docs/assets/:
  1. uarch_frontend_csu.svg  (Global CSU & Core Frontend internal microarchitecture)
  2. uarch_tma_l1xbar.svg    (TMA_LD/ST & 16-Bank L1 Crossbar internal microarchitecture)
  3. uarch_mxu_datapath.svg  (MXU & Dual-Bank ACC internal microarchitecture)
  4. uarch_mxu_pipeline.svg  (L1 -> IBUF_A/B -> MAC -> acc_reg -> ACC cycle Gantt)
  5. uarch_ppu_vec.svg       (PPU 3-stage pipeline & Vector ALU/SFU internal microarchitecture)

Visual Contract:
  - Buffer boxes display crisp Buffer Name + exact Capacity Size (Byte-first).
  - Data-transfer arrows carry explicit bit-width / Line count / bandwidth labels.
  - Every generated SVG passes scripts/audit_svgs.py with 0 occlusions,
    0 text overlaps, and 0 viewBox overflows.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "docs" / "assets"

SVG_HEADER = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif">
  <defs>
    <marker id="arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1D4ED8"/>
    </marker>
    <marker id="arr-t" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0F766E"/>
    </marker>
    <marker id="arr-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#6D28D9"/>
    </marker>
    <marker id="arr-o" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#C2410C"/>
    </marker>
    <marker id="arr-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#B91C1C"/>
    </marker>
    <marker id="arr-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <filter id="sh" x="-2%" y="-2%" width="104%" height="106%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2" flood-color="#0F172A" flood-opacity="0.08"/>
    </filter>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="#F8FAFC"/>
"""


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str,
         rx: float = 7, sw: float = 1.4, dash: str = "", filt: str = "") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    extra += f' filter="url(#{filt})"' if filt else ""
    return f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>'


def text(x: float, y: float, s: str, size: float = 11, fill: str = "#0F172A",
         weight: str = "400", anchor: str = "middle") -> str:
    return (f'  <text x="{x}" y="{y}" fill="{fill}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')


def line(x1: float, y1: float, x2: float, y2: float, stroke: str = "#1D4ED8",
         sw: float = 1.8, marker: str = "arr-b", dash: str = "", mstart: str = "") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    extra += f' marker-end="url(#{marker})"' if marker else ""
    extra += f' marker-start="url(#{mstart})"' if mstart else ""
    return f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"{extra}/>'


def path(d: str, stroke: str = "#1D4ED8", sw: float = 1.8, marker: str = "arr-b",
         dash: str = "") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    extra += f' marker-end="url(#{marker})"' if marker else ""
    return f'  <path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}"{extra}/>'


def panel(x: float, y: float, w: float, h: float, title: str, hdr_fill: str,
          body_fill: str, stroke: str, hdr_h: float = 28) -> list[str]:
    return [
        rect(x, y, w, h, body_fill, stroke, rx=9, sw=1.8, filt="sh"),
        rect(x, y, w, hdr_h, hdr_fill, stroke, rx=9, sw=1.4),
        rect(x + 1, y + hdr_h - 8, w - 2, 8, hdr_fill, "none", rx=0, sw=0),
        text(x + 14, y + hdr_h - 9, title, size=12, fill="#FFFFFF", weight="700", anchor="start"),
    ]


def box(x: float, y: float, w: float, h: float, lines_spec: list[tuple[str, float, str, str]],
        fill: str = "#FFFFFF", stroke: str = "#94A3B8", rx: float = 6, sw: float = 1.3) -> list[str]:
    out = [rect(x, y, w, h, fill, stroke, rx=rx, sw=sw)]
    n = len(lines_spec)
    cx = x + w / 2.0
    if n == 1:
        s, fs, col, wt = lines_spec[0]
        out.append(text(cx, y + h / 2.0 + fs * 0.35, s, size=fs, fill=col, weight=wt))
    else:
        step = (h - 10) / n
        for idx, (s, fs, col, wt) in enumerate(lines_spec):
            cy = y + 6 + step * (idx + 0.5) + fs * 0.32
            out.append(text(cx, cy, s, size=fs, fill=col, weight=wt))
    return out


# ============================================================================
# 1. uarch_frontend_csu.svg (Global CSU & Core Frontend)
# ============================================================================
def build_frontend_csu() -> str:
    W, H = 1440, 740
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "Global CSU 与 Core Frontend 内部微架构图（无核内标量 CPU · 5 管道非阻塞快照发射）", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "片上控制存储：InstBuf 4 KB · Scalar RF 1 KB · 5×8 快照命令 FIFO (875 B) · 16×4b 事件计分板（箭头标注数据/控制位宽，框内标注容量）", size=10.5, fill="#475569"))

    # --- Top Panel: Global CSU ---
    el += panel(24, 60, 1392, 136, "Global CSU（全片唯一控制面 · 32b AXI4-Lite 从口 + 6 态排空软复位 + 48b 基址表 + PMU）", "#4338CA", "#EEF2FF", "#4F46E5")
    el += box(42, 100, 174, 80, [
        ("AXI4-Lite 从口", 11, "#312E81", "700"),
        ("64 KB MMIO 窗口", 9.5, "#4338CA", "600"),
        ("未映射区恒回 OKAY", 8.8, "#64748B", "400"),
    ], fill="#FFFFFF", stroke="#818CF8")
    el += box(282, 100, 232, 80, [
        ("控制与基址寄存器组", 11, "#312E81", "700"),
        ("EXT_BASE[0..7]: 8×48b (48 B)", 9.5, "#1E293B", "600"),
        ("CMD_BASE / LEN / DOORBELL", 9.0, "#475569", "400"),
    ], fill="#FFFFFF", stroke="#818CF8")
    el += box(580, 100, 240, 80, [
        ("6 态主控与两阶段排空 FSM", 11, "#9A3412", "700"),
        ("IDLE / RUN / HALT / FAULT", 9.2, "#C2410C", "600"),
        ("FAULT_DRAIN / RESET_DRAIN", 9.2, "#B91C1C", "600"),
    ], fill="#FFF7ED", stroke="#EA580C")
    el += box(882, 100, 224, 80, [
        ("7 源 RW1C 中断 & 看门狗", 11, "#991B1B", "700"),
        ("IRQ_STATUS / ENABLE[6:0]", 9.2, "#1E293B", "400"),
        ("WDT_CNT 全核停滞超时保护", 9.0, "#B91C1C", "600"),
    ], fill="#FEF2F2", stroke="#DC2626")
    el += box(1164, 100, 234, 80, [
        ("硬件 PMU 计数器组", 11, "#0F766E", "700"),
        ("PERF_CYCLE (64b) + 5×32b BUSY", 9.2, "#1E293B", "600"),
        ("S3 只读周期镜像 → Scalar RF", 9.0, "#0F766E", "400"),
    ], fill="#F0FDFA", stroke="#0D9488")

    # CSU internal arrows with widths
    el.append(line(216, 140, 280, 140, "#4338CA", 1.8, "arr-p"))
    el.append(text(248, 132, "32b", 9.2, "#4338CA", "700"))
    el.append(line(514, 140, 578, 140, "#4338CA", 1.8, "arr-p"))
    el.append(text(546, 132, "ctrl", 9.0, "#4338CA", "600"))
    el.append(line(820, 140, 880, 140, "#B91C1C", 1.8, "arr-r"))
    el.append(text(850, 132, "7b IRQ", 8.8, "#B91C1C", "600"))
    el.append(line(1106, 140, 1162, 140, "#0F766E", 1.6, "arr-t", dash="4,3"))

    # Inter-panel control/data signals
    el.append(line(398, 196, 398, 240, "#4338CA", 1.8, "arr-p"))
    el.append(text(408, 222, "EXT_BASE[0..7]: 384b (8×48b)", 9.2, "#4338CA", "700", "start"))
    el.append(line(700, 196, 700, 240, "#B91C1C", 1.8, "arr-r"))
    el.append(text(710, 222, "start / drain_req / soft_rst", 9.2, "#B91C1C", "700", "start"))
    el.append(line(1280, 240, 1280, 196, "#0F766E", 1.8, "arr-t"))
    el.append(text(1270, 222, "pipe_busy[4:0] / fault / halt", 9.2, "#0F766E", "700", "end"))

    # --- Main Panel: Core Frontend ---
    el += panel(24, 242, 1392, 476, "Core Frontend（单发射 1.0 IPC 前端 · 64b 译码 + 4 级硬件循环 + @AGU + 5 管道按值快照）", "#1D4ED8", "#FFFFFF", "#2563EB")

    # Stage 1: InstBuf + PC Prefetch + IFETCH
    el += box(42, 290, 200, 108, [
        ("InstBuf (inst_mem)", 11.5, "#1E3A8A", "700"),
        ("Size: 4 KB (512×64b)", 10.5, "#1D4ED8", "700"),
        ("1RW 同步 BRAM · 跨窗自动重填", 9.0, "#475569", "400"),
    ], fill="#EFF6FF", stroke="#2563EB")
    el += box(42, 434, 200, 74, [
        ("pc_next 组合前瞻预取", 10.5, "#1E3A8A", "700"),
        ("LOOP_END 0 气泡回跳", 9.2, "#0F766E", "600"),
        ("反压 stall 冻结 rdata_q", 8.8, "#64748B", "400"),
    ], fill="#F8FAFC", stroke="#64748B")
    el.append(line(142, 434, 142, 400, "#1D4ED8", 1.7, "arr-b"))
    el.append(text(152, 421, "9b PC", 9.0, "#1D4ED8", "700", "start"))

    el += box(42, 548, 200, 62, [
        ("TMA IFETCH 入口", 10.2, "#0F766E", "700"),
        ("ARID=0 高优突发取指", 9.0, "#475569", "400"),
    ], fill="#F0FDFA", stroke="#0D9488")
    el.append(line(142, 548, 142, 510, "#0F766E", 1.7, "arr-t", dash="4,3"))
    el.append(text(152, 533, "64b/cyc (1 Inst)", 9.0, "#0F766E", "700", "start"))

    # Stage 2: 64-bit Single-Cycle Decoder & Issue
    el += box(316, 290, 214, 108, [
        ("64-bit 单拍译码与派单", 11, "#1E3A8A", "700"),
        ("合法性校验 + @AGU 单拍解引用", 9.2, "#0F766E", "600"),
        ("Shadow CSR 按值快照打包", 9.2, "#1D4ED8", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")
    el.append(line(242, 344, 314, 344, "#1D4ED8", 2.0, "arr-b"))
    el.append(text(278, 334, "64b/cyc", 9.5, "#1D4ED8", "700"))
    el.append(text(278, 358, "1 Inst", 8.8, "#475569", "600"))

    # State Registers under Decoder (clean Buffer boxes with Size)
    el += box(316, 434, 214, 74, [
        ("4 级硬件循环栈", 10.5, "#6D28D9", "700"),
        ("Size: 4 × 63b (32 B)", 9.5, "#6D28D9", "700"),
        ("start_pc + loop_cnt (支持动态 S)", 8.8, "#475569", "400"),
    ], fill="#F5F3FF", stroke="#7C3AED")
    el += box(316, 528, 214, 82, [
        ("8 槽地址生成器 @AGU0..7", 10.2, "#0F766E", "700"),
        ("Size: 8 × 217b (217 B)", 9.5, "#0F766E", "700"),
        ("base + 4×step + pp_xor 乒乓", 8.8, "#475569", "400"),
    ], fill="#F0FDFA", stroke="#0D9488")
    el += box(558, 434, 214, 74, [
        ("Scalar RF (S0..S255)", 10.5, "#1E3A8A", "700"),
        ("Size: 1 KB (256×32b)", 9.8, "#1D4ED8", "700"),
        ("2W + 3R 组合读 · S0..S3 只读", 8.8, "#475569", "400"),
    ], fill="#EFF6FF", stroke="#3B82F6")
    el += box(558, 528, 214, 82, [
        ("6-bit 分组 Shadow CSR", 10.5, "#9A3412", "700"),
        ("Size: 17 × 48b (102 B)", 9.5, "#C2410C", "700"),
        ("G1/G3/G4/G5/G6 发射拍快照", 8.8, "#475569", "400"),
    ], fill="#FFF7ED", stroke="#EA580C")

    el.append(line(423, 398, 423, 432, "#6D28D9", 1.6, "arr-p", mstart="arr-p"))
    el.append(path("M 530 374 L 665 374 L 665 432", "#EA580C", 1.6, "arr-o"))
    el.append(text(665, 366, "32b / 48b 读写", 8.8, "#C2410C", "600"))

    # Stage 3: 5x8 Snapshot Command FIFOs
    el += panel(820, 286, 250, 332, "5×8 按值快照 FIFO (共 875 B)", "#0F766E", "#F0FDFA", "#0D9488", hdr_h=26)
    fifos = [
        ("Pipe 0: TMA_LD FIFO", "Size: 8 × 184b (184 B)", "#0F766E"),
        ("Pipe 1: TMA_ST FIFO", "Size: 8 × 202b (202 B)", "#0F766E"),
        ("Pipe 2: MXU FIFO", "Size: 8 × 118b (118 B)", "#1D4ED8"),
        ("Pipe 3: PPU FIFO", "Size: 8 × 244b (244 B)", "#6D28D9"),
        ("Pipe 4: VEC FIFO", "Size: 8 × 127b (127 B)", "#C2410C"),
    ]
    fy = 320
    for title_f, spec_f, col_f in fifos:
        el += box(834, fy, 222, 48, [
            (title_f, 10.0, col_f, "700"),
            (spec_f, 9.2, "#1E293B", "600"),
        ], fill="#FFFFFF", stroke=col_f, sw=1.2)
        fy += 58

    el.append(line(530, 332, 818, 332, "#1D4ED8", 2.0, "arr-b"))
    el.append(text(674, 322, "118b–244b 按值快照 (含 19b 事件头)", 9.2, "#1D4ED8", "700"))

    # Stage 4: Event Scoreboard + 5 Backend Pipes
    el += box(1176, 286, 220, 146, [
        ("事件计分板 (Scoreboard)", 11, "#991B1B", "700"),
        ("Size: 16 × 4b (8 B)", 10.0, "#B91C1C", "700"),
        ("同拍 5 管原子 +add / -sub", 9.0, "#475569", "400"),
        ("满 15 报 IRQ_EVENT_OVF", 9.0, "#B91C1C", "600"),
    ], fill="#FEF2F2", stroke="#DC2626")

    el += box(1176, 466, 220, 152, [
        ("后端 5 大异步执行引擎", 11, "#0F766E", "700"),
        ("Pipe 0/1: TMA_LD / TMA_ST", 9.2, "#1E293B", "400"),
        ("Pipe 2: MXU (矩阵引擎)", 9.2, "#1E293B", "400"),
        ("Pipe 3: PPU (融合后处理)", 9.2, "#1E293B", "400"),
        ("Pipe 4: VEC (向量 / SFU)", 9.2, "#1E293B", "400"),
    ], fill="#F0FDFA", stroke="#0D9488")

    # Arrows with width labels between Stage 3 and Stage 4
    el.append(line(1070, 360, 1174, 360, "#B91C1C", 1.8, "arr-r", mstart="arr-r"))
    el.append(text(1122, 350, "WAIT / SET", 9.0, "#B91C1C", "700"))
    el.append(text(1122, 374, "16×4b 令牌", 8.8, "#475569", "600"))

    el.append(line(1070, 542, 1174, 542, "#0F766E", 2.0, "arr-t"))
    el.append(text(1122, 532, "5× cmd_valid", 9.0, "#0F766E", "700"))
    el.append(text(1122, 556, "118b–244b", 8.8, "#475569", "600"))

    el.append(line(1286, 466, 1286, 434, "#0F766E", 1.7, "arr-t", dash="4,3"))
    el.append(text(1296, 454, "pipe_idle[4:0]", 8.8, "#0F766E", "600", "start"))

    # Bottom ISA summary bar
    el += box(42, 636, 1354, 64, [
        ("承接 ISA：LOOP_BEGIN/END (4 级循环) · AGU_INIT/STEP (@AGU0..7) · CFG_SETI (48b CSR) · MOVI (S4..S255) · SET/WAIT_EVENT · HALT", 10, "#1E3A8A", "700"),
        ("解耦机制：PIPE_ISSUE(7) 的 WAIT_EVENT 阻塞译码；Pipe 0..4 的 WAIT/SET 下沉至各自 8 深 FIFO 队头本地闭环，前端 0 停顿超前发射", 9.2, "#475569", "400"),
    ], fill="#F1F5F9", stroke="#CBD5E1")

    el.append("</svg>")
    return "\n".join(el)


# ============================================================================
# 2. uarch_tma_l1xbar.svg (TMA_LD/ST & 16-Bank L1 Crossbar)
# ============================================================================
def build_tma_l1xbar() -> str:
    W, H = 1480, 740
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "TMA_LD/ST 全双工访存引擎与 16-Bank L1 Crossbar 内部微架构图", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "片外 48b AXI4 (256b 4T / 128b KV260) ↔ TMA 双 64 B 移位缓冲 ↔ 9 主端口 × 16-Bank L1 (256 KB, 峰值 512 B/cyc)", size=10.5, fill="#475569"))

    # Left: External AXI4 Bus
    el += panel(24, 66, 164, 650, "片外 48b AXI4", "#334155", "#F1F5F9", "#475569")
    el += box(38, 120, 136, 128, [
        ("AXI4 读通道", 11, "#1E3A8A", "700"),
        ("AR (48b Addr)", 9.2, "#475569", "400"),
        ("RRESP / RLAST", 9.0, "#475569", "400"),
        ("Target: Outst=16", 9.0, "#0F766E", "600"),
    ], fill="#FFFFFF", stroke="#64748B")
    el += box(38, 396, 136, 134, [
        ("AXI4 写通道", 11, "#9A3412", "700"),
        ("AW (48b Addr)", 9.2, "#475569", "400"),
        ("B (BRESP 屏障)", 9.0, "#B91C1C", "600"),
        ("严守不跨 4KB 页", 9.0, "#0F766E", "600"),
    ], fill="#FFFFFF", stroke="#64748B")
    el += box(38, 566, 136, 128, [
        ("排空安全门控", 10.5, "#991B1B", "700"),
        ("drain_req = 1", 9.5, "#B91C1C", "700"),
        ("封锁新 AR/AW", 9.0, "#475569", "400"),
        ("补齐 WLAST/抽干", 9.0, "#475569", "400"),
    ], fill="#FEF2F2", stroke="#DC2626")

    # Middle: TMA_TOP
    el += panel(294, 66, 466, 650, "tma_top（全双工 2D DMA + IFETCH + 片上 TMA_COPY_L1）", "#0F766E", "#FFFFFF", "#0D9488")

    # AR Arbiter
    el += box(310, 114, 146, 146, [
        ("AR 保持仲裁器", 10.5, "#1E3A8A", "700"),
        ("IFETCH(ID=0)优先", 9.0, "#1D4ED8", "600"),
        ("TMA_LD(ID=8)次之", 9.0, "#0F766E", "600"),
        ("按 RID[3] 分流", 9.0, "#6D28D9", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")

    # IFETCH Engine
    el += box(518, 108, 226, 76, [
        ("子引擎 1: IFETCH 取指", 10.5, "#1E3A8A", "700"),
        ("4KB 拆包 + 64b/cyc 切片输出", 9.0, "#475569", "400"),
    ], fill="#EEF2FF", stroke="#4F46E5")

    # TMA_LD Engine + Buffer
    el += box(518, 200, 226, 152, [
        ("子引擎 2: TMA_LOAD_2D", 10.5, "#0F766E", "700"),
        ("Buffer: ld_stage_q = 64 B", 10.0, "#0F766E", "700"),
        ("(512-bit = 2×32B Line)", 9.0, "#1E293B", "600"),
        ("1B 非对齐移位 + 行尾 zpad", 8.8, "#475569", "400"),
        ("Iter-2A 增 Im2Col / Outst=16", 8.8, "#C2410C", "600"),
    ], fill="#F0FDFA", stroke="#0D9488")

    # TMA_ST Engine + Buffer
    el += box(310, 386, 434, 152, [
        ("子引擎 3: TMA_STORE_2D（AXI4 写通道）", 10.5, "#9A3412", "700"),
        ("Buffer: st_stage_q = 64 B (512-bit = 2×32B Line)", 10.0, "#C2410C", "700"),
        ("4KB 拆包器 + 首末拍逐字节 WSTRB 裁边 + BRESP 落盘屏障", 9.0, "#475569", "400"),
        ("Iter-2A 增 KV_APPEND / 长突发全流水 (OPT-I2-03)", 8.8, "#9A3412", "600"),
    ], fill="#FFF7ED", stroke="#EA580C")

    # TMA_COPY_L1 Engine
    el += box(310, 566, 434, 128, [
        ("子引擎 4: TMA_COPY_L1（片上 1D/2D 搬运，零 AXI）", 10.5, "#6D28D9", "700"),
        ("复用 M1 (读) + M2 (写 + 逐字节 WSTRB)", 9.2, "#1E293B", "600"),
        ("1D 整行 32 B/cyc 直通 · 2D 非对齐移位裁切 · 前置 L1_OOB", 9.0, "#475569", "400"),
    ], fill="#F5F3FF", stroke="#7C3AED")

    # Arrows AXI <-> TMA (generous 106px gap from x=174 to x=310)
    el.append(line(174, 184, 308, 184, "#1D4ED8", 2.0, "arr-b", mstart="arr-b"))
    el.append(text(241, 173, "256b (32 B/cyc)", 9.2, "#1D4ED8", "700"))
    el.append(text(241, 198, "K2: 128b (16 B/c)", 8.6, "#475569", "600"))

    el.append(line(308, 462, 176, 462, "#C2410C", 2.0, "arr-o", mstart="arr-o"))
    el.append(text(241, 451, "256b + 32b WSTRB", 9.0, "#C2410C", "700"))
    el.append(text(241, 476, "32 B/cyc (K2: 16 B)", 8.6, "#475569", "600"))

    # AR Arbiter -> IFETCH / TMA_LD
    el.append(line(456, 146, 516, 146, "#4338CA", 1.7, "arr-p", mstart="arr-p"))
    el.append(text(486, 137, "256b", 8.8, "#4338CA", "700"))
    el.append(line(456, 232, 516, 232, "#0F766E", 1.7, "arr-t", mstart="arr-t"))
    el.append(text(486, 223, "256b", 8.8, "#0F766E", "700"))

    # Right: L1 Crossbar & 16-Bank SRAM (gap x=744..882 = 138px for M0/M1/M2 labels)
    el += panel(882, 66, 574, 650, "l1_xbar & 16-Bank L1 SRAM（总容量 256 KB · 聚合峰值 512 B/cyc）", "#1D4ED8", "#FFFFFF", "#2563EB")

    # 9 Masters column
    el += box(898, 110, 154, 224, [
        ("9 并发主端口", 10.5, "#1E3A8A", "700"),
        ("M0: TMA_LD 写 1 Line", 8.8, "#0F766E", "600"),
        ("M1: TMA_ST 读 1 Line", 8.8, "#C2410C", "600"),
        ("M2: COPY_L1 写 1 Line", 8.8, "#6D28D9", "600"),
        ("M3: MXU A 组读 4 Lines", 8.8, "#1D4ED8", "700"),
        ("M4: MXU B 组读 4 Lines", 8.8, "#1D4ED8", "700"),
        ("M5/M6: PPU 读/写 1 Line", 8.8, "#475569", "400"),
        ("M7/M8: VEC 读/写 1 Line", 8.8, "#475569", "400"),
    ], fill="#EFF6FF", stroke="#3B82F6")

    # Pre-OOB + Arbiter
    el += box(898, 356, 154, 166, [
        ("安全与 16 路仲裁", 10.2, "#991B1B", "700"),
        ("addr >= 0x2000 禁写", 9.0, "#B91C1C", "700"),
        ("16-Bank Per-Bank RR", 9.0, "#1E3A8A", "600"),
        ("M3/M4 4-Line 组读:", 9.0, "#1D4ED8", "600"),
        ("4 Bank 全赢原子授权", 8.8, "#0F766E", "600"),
    ], fill="#FEF2F2", stroke="#DC2626")

    # Address Mapping
    el += box(898, 544, 154, 150, [
        ("物理地址映射", 10.2, "#0F766E", "700"),
        ("line[12:11] → BG0..3", 9.0, "#0F766E", "700"),
        ("line[1:0]  → Bank0..3", 9.0, "#1D4ED8", "700"),
        ("line[10:2] → 9b Row", 8.8, "#475569", "400"),
        ("跨张量 0.00% 冲突", 9.0, "#0F766E", "700"),
    ], fill="#F0FDFA", stroke="#0D9488")

    # 4 Bank Groups (clean buffer boxes with prominent Size, 128px gap x=1052..1180 for arrow labels)
    bgs = [
        ("BG0: Bank 0..3（激活 A）", "Size: 64 KB (4 × 16 KB)", "0x0000–0x07FF · 4×(512×256b 1RW)", "#EFF6FF", "#2563EB", "#1E3A8A"),
        ("BG1: Bank 4..7（权重 B）", "Size: 64 KB (4 × 16 KB)", "0x0800–0x0FFF · 4×(512×256b 1RW)", "#F0FDFA", "#0D9488", "#0F766E"),
        ("BG2: Bank 8..11（输出/级联）", "Size: 64 KB (4 × 16 KB)", "0x1000–0x17FF · 4×(512×256b 1RW)", "#F5F3FF", "#7C3AED", "#6D28D9"),
        ("BG3: Bank 12..15（Aux/残差）", "Size: 64 KB (4 × 16 KB)", "0x1800–0x1FFF · 4×(512×256b 1RW)", "#FFF7ED", "#EA580C", "#9A3412"),
    ]
    by = 112
    for t1, t2, t3, bf, bs, tc in bgs:
        el += box(1180, by, 260, 122, [
            (t1, 10.5, tc, "700"),
            (t2, 10.2, tc, "700"),
            (t3, 8.8, "#475569", "400"),
        ], fill=bf, stroke=bs, sw=1.5)
        ym = by + 61
        el.append(line(1052, ym, 1178, ym, bs, 1.9, "arr-b", mstart="arr-b"))
        el.append(text(1115, ym - 10, "1024b (4×32B)", 8.8, tc, "700"))
        el.append(text(1115, ym + 14, "128 B/cyc", 8.6, "#475569", "600"))
        by += 148

    # TMA <-> XBAR connections (orthogonal clean paths in the 138px gap x=744..882)
    el.append(path("M 744 276 L 820 276 L 820 156 L 896 156", "#0F766E", 1.9, "arr-t"))
    el.append(text(814, 145, "M0: 256b (1 Line)", 8.8, "#0F766E", "700"))

    el.append(path("M 898 186 L 838 186 L 838 456 L 746 456", "#C2410C", 1.9, "arr-o"))
    el.append(text(814, 444, "M1: 256b (1 Line)", 8.8, "#C2410C", "700"))

    el.append(path("M 744 628 L 856 628 L 856 218 L 896 218", "#6D28D9", 1.6, "arr-p", dash="4,3"))
    el.append(text(814, 616, "M2: 256b + 32b WSTRB", 8.6, "#6D28D9", "700"))

    el.append("</svg>")
    return "\n".join(el)


# ============================================================================
# 3. uarch_mxu_datapath.svg (MXU & Dual-Bank ACC Internal Microarchitecture)
# ============================================================================
def build_mxu_datapath() -> str:
    W, H = 1520, 700
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "MXU 3D 分形矩阵引擎与双体 32 KB ACC 内部微架构图（INT8: 16×8×16 · FP16/BF16: 16×4×16）", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "箭头标注数据搬运位宽 / Line 数 / 每拍带宽；缓冲框内仅标注名称与容量（L1 → L0 硬件透明预取，ACC 双体乒乓直连 PPU）", size=10.5, fill="#475569"))

    # Stage 1: L1 Group Read Ports (x=24..190)
    el += panel(24, 68, 166, 514, "L1 组读入口", "#0F766E", "#F0FDFA", "#0D9488")
    el += box(38, 134, 138, 132, [
        ("Port M3", 11, "#1E3A8A", "700"),
        ("BG0 激活 A 读口", 9.5, "#1D4ED8", "600"),
        ("单拍原子 4-Line 组读", 8.8, "#475569", "400"),
    ], fill="#FFFFFF", stroke="#2563EB")
    el += box(38, 354, 138, 132, [
        ("Port M4", 11, "#0F766E", "700"),
        ("BG1 权重 B 读口", 9.5, "#0F766E", "600"),
        ("单拍原子 4-Line 组读", 8.8, "#475569", "400"),
    ], fill="#FFFFFF", stroke="#0D9488")

    # Stage 2: Hardware-Transparent L0 Buffers (x=304..528; gap=114px for arrows)
    el += panel(304, 68, 224, 514, "硬件私有 L0 缓冲 (非 ISA 可见)", "#1D4ED8", "#FFFFFF", "#2563EB")
    el += box(320, 120, 192, 160, [
        ("IBUF_A（左矩阵 A）", 11, "#1E3A8A", "700"),
        ("Size: 2 KB", 12, "#1D4ED8", "700"),
        ("Target: 2×1 KB 乒乓 SRAM", 9.0, "#0F766E", "600"),
        ("(单半区 8 拍 = 1 KB)", 8.8, "#475569", "400"),
        ("Iter-1: 64×256b FF 条带", 8.6, "#C2410C", "600"),
    ], fill="#EFF6FF", stroke="#2563EB", sw=1.6)
    el += box(320, 336, 192, 168, [
        ("IBUF_B（右矩阵 B）", 11, "#0F766E", "700"),
        ("Target Size: 2 KB", 11.5, "#0F766E", "700"),
        ("2×1 KB 乒乓 + W4A8 解包", 9.0, "#6D28D9", "600"),
        ("Iter-1 裁剪: 2×128 B (256 B)", 8.8, "#C2410C", "600"),
        ("算 Slot[s] ‖ 预取 Slot[~s]", 8.8, "#475569", "400"),
    ], fill="#F0FDFA", stroke="#0D9488", sw=1.6)
    el += box(320, 520, 192, 46, [
        ("PHYS_K0 折叠: 8(1拍) / 4(2拍) / 2(4拍)", 8.8, "#6D28D9", "700"),
    ], fill="#F5F3FF", stroke="#7C3AED")

    # Arrows: L1 Ports -> L0 IBUF (x=176..318, center=247)
    el.append(line(176, 200, 318, 200, "#1D4ED8", 2.2, "arr-b"))
    el.append(text(247, 188, "1024b (4×32B Line)", 9.2, "#1D4ED8", "700"))
    el.append(text(247, 216, "128 B/cyc", 9.0, "#475569", "600"))

    el.append(line(176, 420, 318, 420, "#0F766E", 2.2, "arr-t"))
    el.append(text(247, 408, "1024b (4×32B Line)", 9.2, "#0F766E", "700"))
    el.append(text(247, 436, "128 B/cyc", 9.0, "#475569", "600"))

    # Stage 3: 3D Dot-Product Reduction Tree (x=642..866; gap=114px for arrows)
    el += panel(642, 68, 224, 514, "3D 分形点积归约树", "#6D28D9", "#F5F3FF", "#7C3AED")
    el += box(658, 124, 192, 168, [
        ("16 × PHYS_K0 × 16 阵列", 10.8, "#4C1D95", "700"),
        ("INT8: 16×8×16 (2,048 MAC)", 9.2, "#6D28D9", "700"),
        ("FP16/BF16: 16×4×16 (1,024)", 9.2, "#6D28D9", "700"),
        ("256 棵 3 级流水 CSA 树", 9.0, "#1E293B", "600"),
        ("0 脉动填充 / 排空气泡", 8.8, "#0F766E", "600"),
    ], fill="#FFFFFF", stroke="#7C3AED", sw=1.5)
    el += box(658, 326, 192, 108, [
        ("首拍零开销清零 Mux", 10.2, "#9A3412", "700"),
        ("first=1 → 0 + mac_psum", 9.0, "#C2410C", "600"),
        ("first=0 → acc_reg + psum", 9.0, "#1D4ED8", "600"),
    ], fill="#FFF7ED", stroke="#EA580C")
    el += box(658, 456, 192, 108, [
        ("6 态主控 FSM", 10.2, "#1E3A8A", "700"),
        ("CHK → FILL_A → PRELOAD", 8.8, "#475569", "400"),
        ("→ COMPUTE → DRAIN_WAIT", 8.8, "#475569", "400"),
        ("循环序: m → n → k → sub_k", 8.8, "#0F766E", "600"),
    ], fill="#EFF6FF", stroke="#3B82F6")

    # Arrows: L0 IBUF -> MAC Tree (x=512..656, center=584)
    el.append(line(512, 184, 656, 184, "#1D4ED8", 2.2, "arr-b"))
    el.append(text(584, 172, "1024b (128 B/cyc)", 9.2, "#1D4ED8", "700"))
    el.append(text(584, 198, "A: 16×8 INT8 / 16×4 FP16", 8.2, "#475569", "600"))

    el.append(path("M 512 412 L 584 412 L 584 246 L 656 246", "#0F766E", 2.2, "arr-t"))
    el.append(text(584, 428, "1024b (128 B/cyc)", 9.2, "#0F766E", "700"))
    el.append(text(584, 444, "B: 8×16 INT8 / 4×16 FP16", 8.2, "#475569", "600"))

    el.append(line(754, 292, 754, 324, "#6D28D9", 2.0, "arr-p"))
    el.append(text(764, 312, "8,192b", 8.8, "#6D28D9", "700", "start"))

    # Stage 4: Hot Accumulator Regs (x=966..1156; gap=100px for 8192b arrow)
    el += panel(966, 68, 190, 514, "前台双热累加寄存器", "#C2410C", "#FFF7ED", "#EA580C")
    el += box(980, 128, 162, 148, [
        ("acc_reg0", 11.5, "#9A3412", "700"),
        ("Size: 1 KB (FF)", 11, "#C2410C", "700"),
        ("16×16×INT32 (8,192b)", 8.8, "#1E293B", "600"),
        ("前台累加 / 后台刷回", 8.8, "#0F766E", "400"),
    ], fill="#FFFFFF", stroke="#EA580C", sw=1.5)
    el += box(980, 316, 162, 148, [
        ("acc_reg1", 11.5, "#9A3412", "700"),
        ("Size: 1 KB (FF)", 11, "#C2410C", "700"),
        ("16×16×INT32 (8,192b)", 8.8, "#1E293B", "600"),
        ("微块级单拍乒乓翻转", 8.8, "#0F766E", "400"),
    ], fill="#FFFFFF", stroke="#EA580C", sw=1.5)
    el += box(980, 488, 162, 76, [
        ("后台刷写 / 预载机", 10, "#9A3412", "700"),
        ("16 拍写回 ACC SRAM", 8.8, "#475569", "400"),
        ("acc_en=1: +16 拍预载", 8.8, "#B91C1C", "600"),
    ], fill="#FEF2F2", stroke="#DC2626")

    # Arrows: Clear Mux -> acc_reg0 / acc_reg1 (gap x=850..978, center=914)
    el.append(path("M 850 374 L 914 374 L 914 202 L 978 202", "#C2410C", 2.0, "arr-o"))
    el.append(line(914, 374, 978, 390, "#C2410C", 2.0, "arr-o"))
    el.append(text(914, 286, "8,192b/cyc", 9.2, "#C2410C", "700"))
    el.append(text(914, 302, "(1 KB/cyc)", 8.8, "#475569", "600"))

    # Stage 5: Dual-Bank ACC SRAM (x=1254..1496; gap=98px for 512b arrows)
    el += panel(1254, 68, 242, 514, "后台双体 ACC SRAM (32 KB)", "#1E3A8A", "#EFF6FF", "#2563EB")
    el += box(1270, 128, 210, 148, [
        ("ACC_BANK0", 11.5, "#1E3A8A", "700"),
        ("Size: 16 KB (256×512b)", 10.5, "#1D4ED8", "700"),
        ("0xC000–0xC1FF · 1RW SRAM", 8.8, "#475569", "400"),
        ("装 16 块 16×16 微块", 8.8, "#0F766E", "600"),
    ], fill="#FFFFFF", stroke="#2563EB", sw=1.5)
    el += box(1270, 304, 210, 148, [
        ("ACC_BANK1", 11.5, "#1E3A8A", "700"),
        ("Size: 16 KB (256×512b)", 10.5, "#1D4ED8", "700"),
        ("0xC800–0xC9FF · 1RW SRAM", 8.8, "#475569", "400"),
        ("异或 0x0800 宏块级乒乓", 8.8, "#0F766E", "600"),
    ], fill="#FFFFFF", stroke="#2563EB", sw=1.5)
    el += box(1270, 476, 210, 88, [
        ("PPU 异 Bank 出站口", 10.2, "#6D28D9", "700"),
        ("512b/cyc (64 B/cyc) → PPU", 9.2, "#6D28D9", "700"),
        ("异 Bank 并发 0 拍停顿", 8.8, "#0F766E", "600"),
    ], fill="#F5F3FF", stroke="#7C3AED")

    # Arrows: acc_reg <-> ACC SRAM (gap x=1142..1268, center=1205)
    el.append(line(1142, 202, 1268, 202, "#1D4ED8", 2.2, "arr-b", mstart="arr-b"))
    el.append(text(1205, 190, "512b (16×INT32)", 9.0, "#1D4ED8", "700"))
    el.append(text(1205, 216, "64 B/cyc", 8.8, "#475569", "600"))

    el.append(line(1142, 378, 1268, 378, "#1D4ED8", 2.2, "arr-b", mstart="arr-b"))
    el.append(text(1205, 366, "512b (16×INT32)", 9.0, "#1D4ED8", "700"))
    el.append(text(1205, 392, "64 B/cyc", 8.8, "#475569", "600"))

    # Bottom ISA execution flow summary
    el += box(24, 602, 1472, 76, [
        ("MXU_GEMM 全自动数据流：L1 BG0/BG1 (各 1024b/cyc = 4×32B Line) → 硬件透明 L0 (IBUF_A/B 架构目标各 2 KB) → 3D 归约树 → 双热寄存器 (8,192b/cyc) → 双体 32 KB ACC (512b/cyc)", 10, "#1E3A8A", "700"),
        ("Iter-1 实现偏差说明：Iter-1 仅实现 INT8，IBUF_A 暂为 2 KB FF 条带、IBUF_B 暂裁剪为 2×128 B 乒乓；Iter-2A (OPT-I2-04) 与 Iter-2B (W4A8) 补齐至架构锁定双 2 KB SRAM 宏", 9.3, "#9A3412", "600"),
    ], fill="#F1F5F9", stroke="#CBD5E1")

    el.append("</svg>")
    return "\n".join(el)


# ============================================================================
# 4. uarch_mxu_pipeline.svg (Cycle-Accurate Pipeline Gantt — unchanged)
# ============================================================================
def build_mxu_pipeline() -> str:
    W, H = 1360, 680
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "MXU L1 → L0 (IBUF_A/B) → MAC (sub_k) → acc_reg0/1 → ACC SRAM 逐拍流水线时序图", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "实测场景：16×64×32 (M_t=1, K_t=8, N_t=2, acc_en=0, PHYS_K0=8) 全 54 拍白盒轨迹 · 下半区对比 Iter-1 慢模式 vs Iter-2A OPT-I2-04", size=10.5, fill="#475569"))

    x0 = 216.0
    dx = 20.5

    def cx(c: float) -> float:
        return x0 + c * dx

    el += panel(24, 62, 1312, 376, "场景 A：Iter-1 快模式 (K_t <= 128, PHYS_K0=8) 逐拍流水排程（实测 16×64×16 = 36 拍，16×64×32 = 54 拍）", "#1D4ED8", "#FFFFFF", "#2563EB")

    ticks = [0, 2, 10, 12, 19, 20, 28, 36, 53]
    for tc in ticks:
        tx = cx(tc)
        el.append(line(tx, 102, tx, 424, "#CBD5E1", 1.0, marker="", dash="3,3"))
        el.append(text(tx, 114, f"C{tc}", 9.2, "#475569", "700"))

    lanes = [
        ("主控 FSM 状态", 124),
        ("Port M3 (IBUF_A)", 174),
        ("Port M4 (IBUF_B)", 224),
        ("MAC 归约树", 274),
        ("acc_reg0 / 1", 324),
        ("ACC SRAM 512b", 374),
    ]
    for lname, ly in lanes:
        el.append(rect(36, ly, 168, 38, "#F1F5F9", "#CBD5E1", rx=5, sw=1.0))
        el.append(text(120, ly + 23, lname, 10, "#1E293B", "700"))

    def bar(c_start: float, c_end: float, ly: float, label: str, fill: str, stroke: str, tc: str = "#FFFFFF", fs: float = 9.0) -> None:
        bx = cx(c_start)
        bw = max(12.0, (c_end - c_start) * dx - 2.0)
        el.append(rect(bx, ly + 2, bw, 34, fill, stroke, rx=5, sw=1.2))
        el.append(text(bx + bw / 2.0, ly + 23, label, size=fs, fill=tc, weight="700"))

    bar(0, 2, 124, "CHK", "#64748B", "#475569", fs=8.5)
    bar(2, 12, 124, "MXU_FILL_A (10 拍)", "#2563EB", "#1D4ED8")
    bar(12, 37, 124, "MXU_COMPUTE (Tile 0 + Tile 1 含等 Flush)", "#0D9488", "#0F766E")
    bar(37, 54, 124, "MXU_DRAIN_WAIT (17 拍)", "#6D28D9", "#5B21B6")

    bar(2, 10, 174, "8×4-Line 组读 (32行)", "#3B82F6", "#1D4ED8")
    bar(10, 12, 174, "满", "#93C5FD", "#2563EB", tc="#1E3A8A", fs=8.5)
    bar(12, 37, 174, "IBUF_A 常驻复用 (0 次 L1 Port M3 读取)", "#DCFCE7", "#16A34A", tc="#166534")

    bar(2, 4.5, 224, "B0/1", "#0D9488", "#0F766E", fs=8.2)
    bar(12, 18.5, 224, "预取 B(2..7,0)", "#14B8A6", "#0F766E", fs=8.8)
    bar(20, 21.5, 224, "冷", "#F59E0B", "#B45309", tc="#FFFFFF", fs=8.2)
    bar(22, 28.5, 224, "预取 B(2..7,1)", "#14B8A6", "#0F766E", fs=8.8)

    bar(12, 20, 274, "Tile(0,0) k=0..7 (8拍)", "#7C3AED", "#5B21B6", fs=8.8)
    bar(21, 28.5, 274, "Tile(0,1) k=0..6", "#7C3AED", "#5B21B6", fs=8.8)
    bar(28.5, 35.8, 274, "等 flush_busy (7拍)", "#FEE2E2", "#DC2626", tc="#991B1B", fs=8.5)
    bar(35.8, 37.2, 274, "k7", "#7C3AED", "#5B21B6", fs=8.2)

    bar(12, 20, 324, "acc_reg0 累加", "#EA580C", "#C2410C")
    bar(20, 37, 324, "翻转 act_buf=1 → acc_reg1 累加 (Tile 1)", "#F97316", "#C2410C")

    bar(20, 36, 374, "后台 16 拍刷回 Tile(0,0) [512b/拍]", "#1D4ED8", "#1E3A8A")
    bar(37, 53, 374, "后台 16 拍刷回 Tile(0,1) [512b/拍]", "#1D4ED8", "#1E3A8A")

    el += panel(24, 456, 1312, 204, "硬件瓶颈白盒对比：PHYS_K0 折叠 · acc_en=1 32 拍下限 · Iter-1 慢模式 (K_t>128) vs Iter-2A 全流水目标 (OPT-I2-04)", "#334155", "#FFFFFF", "#475569")

    el += box(42, 498, 408, 144, [
        ("1. KV260 折叠 (K0=2) 与 acc_en=1 机制", 10.5, "#1E3A8A", "700"),
        ("• PHYS_K0=2: 每 k_tile 展为 4 拍 sub_k → T_comp=32 拍", 9.2, "#334155", "400"),
        ("  32 拍计算完全掩盖 16 拍 ACC 刷回 (0 拍 flush 等待!)", 9.2, "#0F766E", "600"),
        ("• acc_en=1 (多 K-Chunk 原地累加): 单口 ACC 必须顺序执行", 9.2, "#334155", "400"),
        ("  16 拍写旧块 + 16 拍预读新块 = 32 拍后台下限", 9.2, "#B91C1C", "600"),
    ], fill="#EFF6FF", stroke="#3B82F6")

    el += box(476, 498, 412, 144, [
        ("2. Iter-1 已知短板：K_t>128 慢模式 (OPT-I2-04)", 10.5, "#991B1B", "700"),
        ("• 当 K_tiles>16 时整条 A 超过 2 KB，退化 1 Line/cyc 逐行读", 9.2, "#334155", "400"),
        ("• 每算 4 个 k_tile 被迫停机 18 拍重载 16 行 A", 9.2, "#B91C1C", "600"),
        ("• 切换 n_idx 清空 a_loaded 导致整条 A 反复重载", 9.2, "#B91C1C", "600"),
        ("• 实测 64×256×64 达 2,946 拍 (较快模式暴慢 5.5×!)", 9.2, "#991B1B", "700"),
    ], fill="#FEF2F2", stroke="#DC2626")

    el += box(914, 498, 404, 144, [
        ("3. Iter-2A Phase 2A-1 目标 (OPT-I2-04 + 跨管协同)", 10.5, "#0F766E", "700"),
        ("• IBUF_A 改造为 2×1 KB 双缓冲同步 SRAM 宏", 9.2, "#0F766E", "700"),
        ("• 后台 8 拍 4-Line 组读完全隐藏 K_t>128 重填气泡", 9.2, "#334155", "400"),
        ("• 同步消减 16,384 颗 FF (释放 ~90 kGE 逻辑预算)", 9.2, "#0F766E", "600"),
        ("• 联同 OPT-I2-01/02/03 将 mlp_64x192x192 压至 <6,500 拍", 9.2, "#1D4ED8", "600"),
    ], fill="#F0FDFA", stroke="#0D9488")

    el.append("</svg>")
    return "\n".join(el)


# ============================================================================
# 5. uarch_ppu_vec.svg (PPU 3-Stage Pipeline & Vector ALU/SFU Datapath)
# ============================================================================
def build_ppu_vec() -> str:
    W, H = 1480, 720
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "PPU 64-bit 融合后处理流水线与 Vector ALU / SFU 内部微架构图", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "箭头标注数据搬运位宽 / 每拍带宽；缓冲框内标注名称与容量（上半区 PPU 融合出站 · 下半区 Vector SIMD 与标量复用）", size=10.5, fill="#475569"))

    # --- Top Panel: PPU ---
    el += panel(24, 66, 1432, 314, "PPU (ppu_top · Pipe 3)：单遍 64-bit 融合出站（Target: 3 级真流水 1 拍/半行 · Iter-1: 4/6 拍串行）", "#6D28D9", "#FFFFFF", "#7C3AED")

    # PPU inputs (x=42..216)
    el += box(42, 114, 174, 90, [
        ("双体 ACC 异 Bank 读口", 10.2, "#1E3A8A", "700"),
        ("每行 16 列一次性送出", 9.0, "#475569", "400"),
        ("异 Bank 并发 0 停顿", 9.0, "#0F766E", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")
    el += box(42, 224, 174, 134, [
        ("256-Ch 参数缓冲", 10.5, "#9A3412", "700"),
        ("Total Size: 2 KB", 10.5, "#C2410C", "700"),
        ("Bias 1 KB · Scale 512 B", 8.8, "#334155", "600"),
        ("ZP 512 B · Res 16 B", 8.8, "#334155", "600"),
    ], fill="#FFF7ED", stroke="#EA580C", sw=1.5)

    # Stage S1 (x=330..536; gap=114px for arrows)
    el += box(330, 120, 206, 160, [
        ("Stage 1: 偏置 + 乘缩", 10.8, "#4C1D95", "700"),
        ("16 路 INT64 扩展防回绕", 9.2, "#1E293B", "600"),
        ("v0 = ACC + Bias[c]", 9.2, "#6D28D9", "600"),
        ("prod = v0 × scale[c]", 9.2, "#6D28D9", "600"),
    ], fill="#F5F3FF", stroke="#7C3AED")

    # Stage S2 (x=634..840; gap=98px)
    el += box(634, 120, 206, 160, [
        ("Stage 2: 舍入 + ZP + 激活", 10.8, "#1E3A8A", "700"),
        ("右移 [0..47] + RNE / RTZ", 9.2, "#1D4ED8", "600"),
        ("q = round(prod >> s) + zp", 9.0, "#1E293B", "600"),
        ("Act: NONE / RELU / RELU6", 8.8, "#475569", "400"),
    ], fill="#EFF6FF", stroke="#2563EB")

    # Stage S3 (x=938..1134; gap=98px)
    el += box(938, 120, 196, 160, [
        ("Stage 3: 残差直加 + 饱和", 10.8, "#9A3412", "700"),
        ("y = act_q + Res[m, n]", 9.2, "#C2410C", "600"),
        ("饱和钳位至 [-128, +127]", 9.2, "#B91C1C", "700"),
        ("Iter-2A/2B 增 FP16/BF16", 8.8, "#6D28D9", "400"),
    ], fill="#FFF7ED", stroke="#EA580C")

    # Output M6 (x=1254..1436; gap=120px)
    el += box(1254, 120, 182, 160, [
        ("L1 Port M6 (BG2 写口)", 10.5, "#0F766E", "700"),
        ("半行精确 WSTRB 写回", 9.2, "#1E293B", "600"),
        ("偶 n: 0x0000_FFFF", 9.0, "#0F766E", "700"),
        ("奇 n: 0xFFFF_0000", 9.0, "#0F766E", "700"),
    ], fill="#F0FDFA", stroke="#0D9488")

    # PPU Arrows with explicit widths
    el.append(line(216, 158, 328, 158, "#1D4ED8", 2.0, "arr-b"))
    el.append(text(272, 146, "512b (16×INT32)", 9.0, "#1D4ED8", "700"))
    el.append(text(272, 172, "64 B/cyc", 8.8, "#475569", "600"))

    el.append(line(216, 254, 328, 254, "#C2410C", 1.8, "arr-o"))
    el.append(text(272, 243, "Bias/Scale/ZP", 8.8, "#C2410C", "700"))
    el.append(text(272, 268, "+ 128b Res", 8.6, "#475569", "600"))

    el.append(line(536, 200, 632, 200, "#6D28D9", 2.0, "arr-p"))
    el.append(text(584, 188, "16×64b", 9.0, "#6D28D9", "700"))
    el.append(text(584, 214, "(1024b)", 8.6, "#475569", "600"))

    el.append(line(840, 200, 936, 200, "#1D4ED8", 2.0, "arr-b"))
    el.append(text(888, 188, "16×32b", 9.0, "#1D4ED8", "700"))
    el.append(text(888, 214, "(512b)", 8.6, "#475569", "600"))

    el.append(line(1134, 200, 1252, 200, "#0F766E", 2.0, "arr-t"))
    el.append(text(1193, 188, "128b 半行 (16 B/c)", 8.8, "#0F766E", "700"))
    el.append(text(1193, 214, "+ 32b WSTRB", 8.6, "#475569", "600"))

    # PPU status bar
    el += box(330, 304, 1106, 54, [
        ("PPU_STORE 执行流：BG3 M5 预载参数 (256b = 1 Line/cyc) → ACC 512b 读出 → S1 → S2 → S3 → BG2 M6 半行 WSTRB 落盘", 9.6, "#4C1D95", "700"),
        ("Iter-1 串行 FSM 耗时 4/6 拍/半行；Iter-2A (OPT-I2-02) 升级 3 级真流水达 1 拍/半行 (16 B/cyc 稳态出站)", 9.0, "#475569", "400"),
    ], fill="#F8FAFC", stroke="#CBD5E1")

    # --- Bottom Panel: Vector ALU & SFU ---
    el += panel(24, 404, 1432, 294, "Vector ALU & Reduce/SFU (vector_top · Pipe 4)：16-Lane SIMD、超越函数与 1-Lane 标量复用", "#0F766E", "#FFFFFF", "#0D9488")

    # Stage 1: Unified Source Routing (x=42..246)
    el += box(42, 452, 204, 152, [
        ("双源片上地址路由", 10.5, "#1E3A8A", "700"),
        ("L1 Port M7 (< 0xC000)", 9.2, "#0F766E", "600"),
        ("Scalar RF (0xF000..FF)", 9.2, "#1D4ED8", "600"),
        ("S0=0 硬连线 · 跳过 RD1", 8.8, "#6D28D9", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")

    # Stage 2: Addressing Mode Mux (x=366..570; gap=120px)
    el += box(366, 452, 204, 152, [
        ("4 模式操作数路由 Mux", 10.5, "#0F766E", "700"),
        ("1. 2D 逐元素 (L1 ⊕ L1)", 9.0, "#334155", "400"),
        ("2. 张量 × 标量广播", 9.0, "#0F766E", "600"),
        ("3. 逐行 1D 广播", 9.0, "#1D4ED8", "600"),
        ("4. 1-Lane 标量 (dst∈S)", 9.0, "#C2410C", "600"),
    ], fill="#F0FDFA", stroke="#0D9488")

    # Stage 3: ALU + Reduce/SFU + LUT_SRAM (x=686..1030; gap=116px)
    el += box(686, 452, 204, 152, [
        ("Vector ALU (CLASS 0x8)", 10.5, "#9A3412", "700"),
        ("16-Lane INT8/FP16", 9.5, "#C2410C", "700"),
        ("8-Lane INT32/FP32", 9.2, "#1E293B", "600"),
        ("ADD / SUB / MUL / MAX / FMA", 8.8, "#475569", "400"),
    ], fill="#FFF7ED", stroke="#EA580C")

    el += box(906, 452, 166, 152, [
        ("Reduce/SFU (0x9)", 10.2, "#6D28D9", "700"),
        ("LUT_SRAM: 4 KB", 10.2, "#6D28D9", "700"),
        ("8×512 B (Iter-2B)", 8.8, "#475569", "400"),
        ("FP32 归约树 + PWL", 8.8, "#1E293B", "600"),
    ], fill="#F5F3FF", stroke="#7C3AED", sw=1.5)

    # Stage 4: Writeback (x=1200..1436; gap=128px)
    el += box(1200, 452, 236, 152, [
        ("双路写回与尾块保护", 10.5, "#1E3A8A", "700"),
        ("L1 Port M8: 逐字节 WSTRB", 9.2, "#0F766E", "700"),
        ("尾块外掩码严置 0 (0 踩脏)", 8.8, "#475569", "400"),
        ("Scalar RF: 1 拍回写 S4..255", 9.2, "#1D4ED8", "700"),
    ], fill="#EFF6FF", stroke="#2563EB")

    # Vector Arrows with explicit widths
    el.append(line(246, 528, 364, 528, "#1D4ED8", 2.0, "arr-b"))
    el.append(text(305, 516, "256b (1×32B Line)", 8.8, "#1D4ED8", "700"))
    el.append(text(305, 542, "或 2×32b Scalar", 8.6, "#475569", "600"))

    el.append(line(570, 528, 684, 528, "#0F766E", 2.0, "arr-t"))
    el.append(text(627, 516, "16×8b / 16×16b", 8.8, "#0F766E", "700"))
    el.append(text(627, 542, "或 8×32b (32 B/c)", 8.6, "#475569", "600"))

    el.append(line(1072, 528, 1198, 528, "#C2410C", 2.0, "arr-o"))
    el.append(text(1135, 516, "256b + 32b WSTRB", 8.8, "#C2410C", "700"))
    el.append(text(1135, 542, "或 32b → Scalar RF", 8.6, "#475569", "600"))

    # Bottom Vector status bar
    el += box(42, 622, 1394, 56, [
        ("VEC_* 执行流：cmd_vec(127b) → M7 (256b/cyc) 或 Scalar RF (32b) → 16-Lane ALU / Reduce+SFU (LUT_SRAM 4 KB) → M8 (256b+WSTRB) 或 S4..S255", 9.6, "#0F766E", "700"),
        ("Iter-1 串行 4/6 拍完成 16 元素；Iter-2A (OPT-I2-05) 升级 2 级全流水达 16 elems/cyc (32 B/cyc)，Iter-2B 补齐 FP16/BF16/FP32 与 4 KB LUT_SRAM", 9.0, "#475569", "400"),
    ], fill="#F8FAFC", stroke="#CBD5E1")

    el.append("</svg>")
    return "\n".join(el)


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    outputs = {
        "uarch_frontend_csu.svg": build_frontend_csu(),
        "uarch_tma_l1xbar.svg": build_tma_l1xbar(),
        "uarch_mxu_datapath.svg": build_mxu_datapath(),
        "uarch_mxu_pipeline.svg": build_mxu_pipeline(),
        "uarch_ppu_vec.svg": build_ppu_vec(),
    }
    for name, content in outputs.items():
        out = ASSETS / name
        out.write_text(content + "\n", encoding="utf-8")
        print(f"Generated {out.relative_to(ASSETS.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
