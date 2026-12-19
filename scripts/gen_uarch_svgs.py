#!/usr/bin/env python3
"""Generate publication-grade hardware microarchitecture & pipeline SVG schematics.

Outputs into docs/assets/:
  1. uarch_frontend_csu.svg  (2.1a Global CSU & Core Frontend white-box schematic)
  2. uarch_tma_l1xbar.svg    (2.1b TMA_LD/ST & 16-Bank L1 Crossbar white-box schematic)
  3. uarch_mxu_datapath.svg  (2.1c MXU & Dual-Bank ACC internal datapath schematic)
  4. uarch_mxu_pipeline.svg  (2.1c L1 -> IBUF_A/B -> MAC -> acc_reg -> ACC cycle Gantt)
  5. uarch_ppu_vec.svg       (2.1c PPU 3-stage pipeline & Vector ALU datapath schematic)

Every generated SVG is designed to pass scripts/audit_svgs.py with 0 occlusions,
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
# 1. uarch_frontend_csu.svg (2.1a Global CSU & Core Frontend)
# ============================================================================
def build_frontend_csu() -> str:
    W, H = 1360, 740
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "2.1a Global CSU & Core Frontend 内部微架构白盒详图（Iter-1 冻结实测位宽与深度）", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "实测存储：InstBuf 512×64b (4KB 1RW BRAM) · Scalar RF 256×32b (1KB) · 5×8 快照 FIFO (总 7,000 b) · 16×4b 事件计分板", size=10.5, fill="#475569"))

    # --- Top Panel: Global CSU ---
    el += panel(24, 60, 1312, 146, "Global CSU（全片唯一控制面 · AXI4-Lite 32b 从口 + 6 态排空软复位 + 48b 基址表 + PMU）", "#4338CA", "#EEF2FF", "#4F46E5")
    el += box(42, 102, 168, 86, [
        ("AXI4-Lite 32b Slave", 11, "#312E81", "700"),
        ("64KB MMIO 窗口", 9.5, "#4338CA", "400"),
        ("未映射区恒回 OKAY", 9, "#64748B", "400"),
    ], fill="#FFFFFF", stroke="#818CF8")
    el += box(240, 102, 236, 86, [
        ("控制与地址寄存器组", 11, "#312E81", "700"),
        ("EXT_BASE[0..7]: 8×48b (384b)", 9.5, "#1E293B", "600"),
        ("CMD_BASE(48b) / CMD_LEN(32b)", 9.2, "#475569", "400"),
        ("DOORBELL / COMP_CODE(16b)", 9.2, "#475569", "400"),
    ], fill="#FFFFFF", stroke="#818CF8")
    el += box(506, 102, 252, 86, [
        ("6 态控制与两阶段排空 FSM", 11, "#9A3412", "700"),
        ("IDLE/RUN/HALT/FAULT", 9.5, "#C2410C", "600"),
        ("FAULT_DRAIN / RESET_DRAIN", 9.5, "#B91C1C", "600"),
        ("排空期对外 STATE 伪装 2'b01(RUN)", 9, "#64748B", "400"),
    ], fill="#FFF7ED", stroke="#EA580C")
    el += box(788, 102, 240, 86, [
        ("7 源 RW1C 中断 & 看门狗", 11, "#991B1B", "700"),
        ("IRQ_STATUS[6:0] & ENABLE[6:0]", 9.2, "#1E293B", "400"),
        ("硬件置位优先于软件 W1C", 9, "#475569", "400"),
        ("WDT_CNT: 全核无进展报 TIMEOUT", 9, "#B91C1C", "600"),
    ], fill="#FEF2F2", stroke="#DC2626")
    el += box(1058, 102, 258, 86, [
        ("硬件 PMU 性能计数器组", 11, "#0F766E", "700"),
        ("PERF_CYCLE: 64-bit 总拍数", 9.5, "#1E293B", "600"),
        ("PIPE_BUSY[0..4]: 5×32b 饱和计数", 9.2, "#475569", "400"),
        ("S3 只读周期镜像 -> Scalar RF", 9, "#0F766E", "400"),
    ], fill="#F0FDFA", stroke="#0D9488")
    el.append(line(210, 145, 238, 145, "#4338CA", 1.7, "arr-p"))
    el.append(line(476, 145, 504, 145, "#4338CA", 1.7, "arr-p"))
    el.append(line(758, 145, 786, 145, "#B91C1C", 1.7, "arr-r"))
    el.append(line(1028, 145, 1056, 145, "#0F766E", 1.5, "arr-t", dash="4,3"))

    # Inter-panel control signals
    el.append(line(358, 206, 358, 242, "#4338CA", 1.7, "arr-p"))
    el.append(text(366, 228, "ext_base_flat (384b RO G0)", 9.2, "#4338CA", "600", "start"))
    el.append(line(632, 206, 632, 242, "#B91C1C", 1.7, "arr-r"))
    el.append(text(640, 228, "start / drain_req / soft_rst", 9.2, "#B91C1C", "600", "start"))
    el.append(line(1180, 242, 1180, 206, "#0F766E", 1.7, "arr-t"))
    el.append(text(1172, 228, "pipe_busy[4:0] / fault / halt", 9.2, "#0F766E", "600", "end"))

    # --- Main Panel: Core Frontend ---
    el += panel(24, 244, 1312, 476, "Core Frontend（核内单发射 1.0 IPC 前端 · 无核内标量 CPU No-SU · 5 管道非阻塞快照派单）", "#1D4ED8", "#FFFFFF", "#2563EB")

    # Stage 1: IFETCH + InstBuf
    el += box(42, 290, 212, 124, [
        ("InstBuf (inst_mem)", 11.5, "#1E3A8A", "700"),
        ("512 × 64-bit = 4 KB", 10.5, "#1D4ED8", "700"),
        ("无复位 1RW 同步 BRAM ($mem_v2)", 9.2, "#1E293B", "600"),
        ("读写相位互斥 (FETCH vs RUN)", 9, "#475569", "400"),
        ("跨 512 窗自动重填 (win_base/cnt)", 9, "#0F766E", "400"),
    ], fill="#EFF6FF", stroke="#2563EB")
    el += box(42, 434, 212, 80, [
        ("pc_next 组合前瞻预取", 10.5, "#1E3A8A", "700"),
        ("顺序 PC+1 / cnt==0 前跳", 9.2, "#475569", "400"),
        ("LOOP_END 0 气泡回跳", 9.2, "#0F766E", "600"),
        ("反压 stall 时冻结 rdata_q", 9, "#64748B", "400"),
    ], fill="#F8FAFC", stroke="#64748B")
    el.append(line(148, 434, 148, 416, "#1D4ED8", 1.6, "arr-b"))

    # External IFETCH link box
    el += box(42, 540, 212, 64, [
        ("来自 TMA IFETCH (64b 流)", 10, "#0F766E", "700"),
        ("ARID=0 高优突发取指", 9.2, "#475569", "400"),
        ("收满 target 条切 FE_RUN", 9, "#64748B", "400"),
    ], fill="#F0FDFA", stroke="#0D9488")
    el.append(line(148, 540, 148, 516, "#0F766E", 1.6, "arr-t", dash="4,3"))
    el.append(text(154, 531, "ifetch_rsp 64b", 8.8, "#0F766E", "600", "start"))

    # Stage 2: 64-bit Single-Cycle Decoder & Issue
    el += box(292, 290, 216, 124, [
        ("64-bit 单拍全字段译码与派单", 11, "#1E3A8A", "700"),
        ("CLASS[63:60] / OP[59:54] / FLAGS", 9, "#475569", "400"),
        ("rsvd(0) / G0 只读 / S0..3 保护", 9.2, "#B91C1C", "600"),
        ("@AGU(0xEF00..07) 单拍解引用", 9.2, "#0F766E", "600"),
        ("Shadow CSR 按值打包快照", 9.2, "#1D4ED8", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")
    el.append(line(254, 352, 290, 352, "#1D4ED8", 2.0, "arr-b"))
    el.append(text(272, 344, "64b", 9.5, "#1D4ED8", "700"))

    # State Registers under Decoder (4 blocks in 2x2)
    el += box(292, 434, 216, 80, [
        ("4 级硬件循环栈 (Loop Stack)", 10.2, "#6D28D9", "700"),
        ("active[4×1b] / start_pc[4×30b]", 9, "#475569", "400"),
        ("loop_cnt[4×32b] (含动态 S 槽)", 9, "#475569", "400"),
        ("cnt==0 跳过 · 嵌套异常硬拦截", 9, "#6D28D9", "600"),
    ], fill="#F5F3FF", stroke="#7C3AED")
    el += box(292, 530, 216, 86, [
        ("8 槽 @AGU0..7 (8×217b = 1,736b)", 10, "#0F766E", "700"),
        ("base_acc(32b) + saved(32b)", 9, "#475569", "400"),
        ("step[0..3](4×32b) + pp_xor(16b)", 9, "#475569", "400"),
        ("eff = base_acc ^ (phase ? xor : 0)", 9, "#0F766E", "600"),
    ], fill="#F0FDFA", stroke="#0D9488")
    el += box(536, 434, 224, 80, [
        ("Scalar RF (S0..S255 · 1 KB)", 10.2, "#1E3A8A", "700"),
        ("256×32b 无复位 RAM ($mem_v2)", 9, "#475569", "400"),
        ("2W(MOVI/VEC) + 3R 组合读口", 9, "#475569", "400"),
        ("S0=0 / S1=ID / S2=N / S3=CYC", 9, "#1D4ED8", "600"),
    ], fill="#EFF6FF", stroke="#3B82F6")
    el += box(536, 530, 224, 86, [
        ("6-bit 分组 48b Shadow CSR", 10.2, "#9A3412", "700"),
        ("G1 量化/后处理 (8×48b)", 9, "#475569", "400"),
        ("G3/G4 TMA LD/ST (6×48b)", 9, "#475569", "400"),
        ("G5 MXU/PPU + G6 VEC (3×48b)", 9, "#475569", "400"),
    ], fill="#FFF7ED", stroke="#EA580C")
    el.append(line(400, 414, 400, 432, "#6D28D9", 1.5, "arr-p", mstart="arr-p"))
    el.append(path("M 508 386 L 648 386 L 648 432", "#EA580C", 1.5, "arr-o"))

    # Stage 3: 5x8 Snapshot Command FIFOs
    el += panel(790, 286, 266, 336, "5×8 按值快照命令 FIFO (总 7,000 b)", "#0F766E", "#F0FDFA", "#0D9488", hdr_h=26)
    fifos = [
        ("Pipe 0: TMA_LD FIFO", "Depth = 8 × 184 bit (1,472 b)", "#0F766E"),
        ("Pipe 1: TMA_ST FIFO", "Depth = 8 × 202 bit (1,616 b)", "#0F766E"),
        ("Pipe 2: MXU FIFO", "Depth = 8 × 118 bit (944 b)", "#1D4ED8"),
        ("Pipe 3: PPU FIFO", "Depth = 8 × 244 bit (1,952 b)", "#6D28D9"),
        ("Pipe 4: VEC FIFO", "Depth = 8 × 127 bit (1,016 b)", "#C2410C"),
    ]
    fy = 322
    for title_f, spec_f, col_f in fifos:
        el += box(804, fy, 238, 50, [
            (title_f, 10.2, col_f, "700"),
            (spec_f + " · 含 19b 事件头", 8.8, "#334155", "400"),
        ], fill="#FFFFFF", stroke=col_f, sw=1.2)
        fy += 58
    el.append(line(508, 342, 788, 342, "#1D4ED8", 2.0, "arr-b"))
    el.append(text(648, 334, "按值快照 (含解引用地址 + CSR + 19b evt_hdr)", 9.2, "#1D4ED8", "700"))

    # Stage 4: Event Scoreboard + 5 Backend Pipes
    el += box(1092, 286, 224, 152, [
        ("16×4b 事件计分板", 11, "#991B1B", "700"),
        ("evt_cnt_q[0..15] (0..15)", 9.5, "#1E293B", "600"),
        ("同拍 5 管原子 +add/-sub 仲裁", 9, "#475569", "400"),
        ("满 15 溢出报 IRQ_EVENT_OVF", 9, "#B91C1C", "600"),
        ("pipe_just_launched_q[4:0]", 9, "#6D28D9", "600"),
        ("(发射首拍防 SET 误退休护锁)", 8.8, "#64748B", "400"),
    ], fill="#FEF2F2", stroke="#DC2626")

    el += box(1092, 464, 224, 158, [
        ("后端 5 大异步执行引擎", 11, "#0F766E", "700"),
        ("Pipe 0: TMA_LD  (cmd_ld_valid)", 9.2, "#1E293B", "400"),
        ("Pipe 1: TMA_ST  (cmd_st_valid)", 9.2, "#1E293B", "400"),
        ("Pipe 2: MXU     (cmd_mxu_valid)", 9.2, "#1E293B", "400"),
        ("Pipe 3: PPU     (cmd_ppu_valid)", 9.2, "#1E293B", "400"),
        ("Pipe 4: VEC     (cmd_vec_valid)", 9.2, "#1E293B", "400"),
        ("回传 pipe_idle_i[4:0] 触发 SET", 9, "#0F766E", "600"),
    ], fill="#F0FDFA", stroke="#0D9488")

    el.append(line(1056, 362, 1090, 362, "#B91C1C", 1.7, "arr-r", mstart="arr-r"))
    el.append(line(1056, 540, 1090, 540, "#0F766E", 1.9, "arr-t"))
    el.append(line(1204, 464, 1204, 440, "#0F766E", 1.6, "arr-t", dash="4,3"))

    # Bottom ISA execution legend bar
    el += box(42, 638, 1274, 66, [
        ("本模块承接 ISA 执行流：LOOP_BEGIN/END (4 级循环) · AGU_INIT/STEP (@AGU0..7) · CFG_SETI (48b CSR) · MOVI (S4..S255) · SET/WAIT_EVENT (队头/ISSUE) · HALT (全核排空)", 10, "#1E3A8A", "700"),
        ("关键门控：PIPE_ISSUE(7) 的 WAIT_EVENT 阻塞译码级；其余 Pipe 0..4 的 WAIT/SET 下沉至各自 8 深 FIFO 队头本地闭环，前端 0 停顿超前发射下一轮循环", 9.4, "#475569", "400"),
    ], fill="#F1F5F9", stroke="#CBD5E1")

    el.append("</svg>")
    return "\n".join(el)


# ============================================================================
# 2. uarch_tma_l1xbar.svg (2.1b TMA_LD/ST & 16-Bank L1 Crossbar)
# ============================================================================
def build_tma_l1xbar() -> str:
    W, H = 1360, 740
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "2.1b TMA_LD/ST 全双工访存引擎与 16-Bank L1 Crossbar 内部微架构白盒详图", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "AXI4 256b (4T) / 128b (KV260) · 3× 纯组合 4KB 拆包器 · 双 512b (64B) 移位缓冲 · 9 主端口 × 4-BG×4-Bank (256 KB) 无冲突互连", size=10.5, fill="#475569"))

    # Left: External AXI4 Bus
    el += panel(24, 66, 176, 650, "片外 48b AXI4", "#334155", "#F1F5F9", "#475569")
    el += box(38, 114, 148, 134, [
        ("AXI4 读通道", 11, "#1E3A8A", "700"),
        ("AR (48b Addr, ID4)", 9.2, "#475569", "400"),
        ("R (256b / 128b)", 9.2, "#1D4ED8", "600"),
        ("RRESP / RLAST", 9, "#475569", "400"),
        ("4T: 32 B/cyc", 9.2, "#0F766E", "600"),
        ("K2: 16 B/cyc", 9.2, "#0F766E", "600"),
    ], fill="#FFFFFF", stroke="#64748B")
    el += box(38, 396, 148, 140, [
        ("AXI4 写通道", 11, "#9A3412", "700"),
        ("AW (48b Addr, ID=0)", 9.2, "#475569", "400"),
        ("W (256b/128b+WSTRB)", 9.2, "#C2410C", "600"),
        ("B (BRESP 落盘确认)", 9.2, "#B91C1C", "600"),
        ("AxLEN<=15 (<=16拍)", 9, "#475569", "400"),
        ("严守不跨 4KB 页界", 9, "#0F766E", "600"),
    ], fill="#FFFFFF", stroke="#64748B")
    el += box(38, 566, 148, 130, [
        ("排空安全门控", 10.5, "#991B1B", "700"),
        ("drain_req_i = 1", 9.5, "#B91C1C", "700"),
        ("同拍封锁新 AR/AW", 9, "#475569", "400"),
        ("读拍线速丢弃", 9, "#475569", "400"),
        ("写拍补齐 WLAST", 9, "#475569", "400"),
        ("回传 axi_inflight", 9, "#991B1B", "600"),
    ], fill="#FEF2F2", stroke="#DC2626")

    # Middle: TMA_TOP
    el += panel(230, 66, 514, 650, "tma_top（全双工 2D DMA + IFETCH + 片上 TMA_COPY_L1）", "#0F766E", "#FFFFFF", "#0D9488")

    # AR Arbiter + RID[3]
    el += box(248, 110, 174, 152, [
        ("AR 保持仲裁器", 10.5, "#1E3A8A", "700"),
        ("IFETCH (ARID=0) 优先", 9.2, "#1D4ED8", "600"),
        ("TMA_LD (ARID=8) 次之", 9.2, "#0F766E", "600"),
        ("ar_hold_q 防撤销", 9, "#475569", "400"),
        ("R 通道按 RID[3] 分流", 9.2, "#6D28D9", "600"),
        ("rd_outst_q 在途追踪", 9, "#475569", "400"),
    ], fill="#EFF6FF", stroke="#2563EB")

    # IFETCH Engine
    el += box(448, 108, 278, 84, [
        ("子引擎 1: IFETCH 取指引擎", 10.5, "#1E3A8A", "700"),
        ("axi4_4kb_splitter #0 + 64b 切片输出", 9.2, "#475569", "400"),
        ("drain 时 IF_EMIT 立即退 IF_R 抽干 RLAST", 9, "#B91C1C", "600"),
    ], fill="#EEF2FF", stroke="#4F46E5")

    # TMA_LD Engine
    el += box(448, 206, 278, 156, [
        ("子引擎 2: TMA_LOAD_2D (Pipe 0)", 10.5, "#0F766E", "700"),
        ("axi4_4kb_splitter #1 (0 拍纯组合拆包)", 9.2, "#1E293B", "600"),
        ("ld_stage_q: 512-bit (64 B = 2 Lines)", 9.5, "#0F766E", "700"),
        ("任意 1B 起址剥离前导 + 行尾 zpad 补 act_zp", 9, "#475569", "400"),
        ("ld_discard_mode: 多拍 SLVERR 恒拉 rready=1", 9, "#B91C1C", "600"),
        ("Iter-1: 2 cyc/32B · Iter-2A OPT-I2-01 流水", 8.8, "#C2410C", "600"),
    ], fill="#F0FDFA", stroke="#0D9488")

    # TMA_ST Engine
    el += box(248, 386, 478, 160, [
        ("子引擎 3: TMA_STORE_2D (Pipe 1 · AXI4 写通道)", 10.5, "#9A3412", "700"),
        ("axi4_4kb_splitter #2 (不跨 4KB 页界 · 扣除 f_off 防第 17 拍)", 9.2, "#1E293B", "600"),
        ("st_stage_q: 512-bit (64 B) 移位缓冲 + 首末拍逐字节 WSTRB 裁边", 9.5, "#C2410C", "700"),
        ("wr_outst_q BRESP 屏障：收齐全部 BVALID 才拉高 pipe_idle_o[1]", 9.2, "#B91C1C", "600"),
        ("Iter-1: 5 cyc/32B (16KB=2,564拍) · Iter-2A OPT-I2-03 长突发流水", 9, "#9A3412", "600"),
    ], fill="#FFF7ED", stroke="#EA580C")

    # TMA_COPY_L1 Engine
    el += box(248, 566, 478, 130, [
        ("子引擎 4: TMA_COPY_L1 (Pipe 1 复用 · 1D 整行 / 2D 字节移位)", 10.5, "#6D28D9", "700"),
        ("复用 Port M1 (读 L1 32B) + Port M2 (写 L1 32B + 逐字节 WSTRB)", 9.2, "#1E293B", "600"),
        ("1D 整行复制: 32B/拍直通 · 2D 裁切复制: 支持非对齐行距与尾字节保护", 9.2, "#475569", "400"),
        ("前置双端 L1_OOB 越界校验 (src/dst >= 0x2000 立即禁写报中断)", 9, "#B91C1C", "600"),
    ], fill="#F5F3FF", stroke="#7C3AED")

    # Arrows AXI <-> TMA
    el.append(line(186, 176, 246, 176, "#1D4ED8", 1.9, "arr-b", mstart="arr-b"))
    el.append(line(422, 150, 446, 150, "#4338CA", 1.6, "arr-p", mstart="arr-p"))
    el.append(line(422, 232, 446, 232, "#0F766E", 1.6, "arr-t", mstart="arr-t"))
    el.append(line(248, 466, 188, 466, "#C2410C", 1.9, "arr-o", mstart="arr-o"))

    # Right: L1 Crossbar & 16-Bank SRAM
    el += panel(784, 66, 552, 650, "l1_xbar & 16× sp_sram_512x256（256 KB 统一暂存器 · 聚合 512 B/cyc）", "#1D4ED8", "#FFFFFF", "#2563EB")

    # 9 Masters column
    el += box(802, 110, 148, 224, [
        ("9 并发主端口", 10.5, "#1E3A8A", "700"),
        ("M0: TMA_LD 写 32B", 8.8, "#0F766E", "600"),
        ("M1: TMA_ST 读 32B", 8.8, "#C2410C", "600"),
        ("M2: COPY_L1 写 32B", 8.8, "#6D28D9", "600"),
        ("M3: MXU A 组读 128B", 8.8, "#1D4ED8", "700"),
        ("M4: MXU B 组读 128B", 8.8, "#1D4ED8", "700"),
        ("M5/M6: PPU 读/写 32B", 8.8, "#475569", "400"),
        ("M7/M8: VEC 读/写 32B", 8.8, "#475569", "400"),
    ], fill="#EFF6FF", stroke="#3B82F6")

    # Pre-OOB + 16-Way RR Arbiter
    el += box(802, 356, 148, 174, [
        ("前置安全与仲裁", 10.2, "#991B1B", "700"),
        ("addr >= 0x2000 禁写", 9, "#B91C1C", "700"),
        ("立即报 IRQ_L1_OOB", 9, "#B91C1C", "400"),
        ("16 路 Per-Bank RR", 9.2, "#1E3A8A", "700"),
        ("M3/M4 4-Line 组读:", 9, "#1D4ED8", "600"),
        ("4 Bank 全赢原子授权", 8.8, "#0F766E", "600"),
    ], fill="#FEF2F2", stroke="#DC2626")

    el += box(802, 550, 148, 146, [
        ("物理地址映射", 10.2, "#0F766E", "700"),
        ("line[12:11] -> BG0..3", 9.2, "#0F766E", "700"),
        ("line[1:0]  -> Bank0..3", 9.2, "#1D4ED8", "700"),
        ("line[10:2] -> 9b Row", 9, "#475569", "400"),
        ("连续 4 行天然落 4 体", 8.8, "#1E293B", "600"),
        ("跨张量 0.00% 冲突", 9, "#0F766E", "700"),
    ], fill="#F0FDFA", stroke="#0D9488")

    # 4 Bank Groups (16 Banks total)
    bgs = [
        ("BG0: Bank 0..3 (64 KB · 激活 A)", "0x0000..0x07FF · 4 × (512×256b 1RW)", "M3 组读 128B/cyc + M0 写", "#EFF6FF", "#2563EB", "#1E3A8A"),
        ("BG1: Bank 4..7 (64 KB · 分形权重 B)", "0x0800..0x0FFF · 4 × (512×256b 1RW)", "M4 组读 128B/cyc + M0 写", "#F0FDFA", "#0D9488", "#0F766E"),
        ("BG2: Bank 8..11 (64 KB · 输出/级联)", "0x1000..0x17FF · 4 × (512×256b 1RW)", "M6 PPU 写 + M1 ST / M7 VEC 读", "#F5F3FF", "#7C3AED", "#6D28D9"),
        ("BG3: Bank 12..15 (64 KB · Aux/Res)", "0x1800..0x1FFF · 4 × (512×256b 1RW)", "Bias/Scale/ZP/Res (M5/M0 并发)", "#FFF7ED", "#EA580C", "#9A3412"),
    ]
    by = 110
    for t1, t2, t3, bf, bs, tc in bgs:
        el += box(988, by, 328, 126, [
            (t1, 10.5, tc, "700"),
            (t2, 9.2, "#334155", "600"),
            (t3, 9.2, "#475569", "400"),
            ("32-bit 逐字节 WSTRB · 1 拍同步读", 8.8, "#64748B", "400"),
        ], fill=bf, stroke=bs, sw=1.4)
        el.append(line(950, by + 63, 986, by + 63, bs, 1.7, "arr-b", mstart="arr-b"))
        by += 148

    # TMA <-> XBAR connections
    el.append(line(726, 260, 800, 152, "#0F766E", 1.8, "arr-t"))
    el.append(text(764, 194, "M0", 9, "#0F766E", "700"))
    el.append(line(800, 180, 726, 444, "#C2410C", 1.8, "arr-o"))
    el.append(text(764, 336, "M1", 9, "#C2410C", "700"))
    el.append(line(726, 610, 800, 210, "#6D28D9", 1.5, "arr-p", dash="4,3"))
    el.append(text(766, 446, "M2", 9, "#6D28D9", "700"))

    el.append("</svg>")
    return "\n".join(el)


# ============================================================================
# 3. uarch_mxu_datapath.svg (2.1c MXU & Dual-Bank ACC Internal White-Box)
# ============================================================================
def build_mxu_datapath() -> str:
    W, H = 1360, 700
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "2.1c MXU 与双体 32 KB ACC 内部微架构白盒详图（M0×K0×N0 = 16×8×16 · PHYS_K0 ∈ {8, 4, 2}）", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "硬件透明 L0 预取缓冲 (IBUF_A 2KB + IBUF_B 2×128B 乒乓) → 3D 归约树 → 双热寄存器 acc_reg0/1 (8,192 b/cyc) → 单口 512b ACC SRAM", size=10.5, fill="#475569"))

    # Left: L1 Group Read Ports
    el += panel(24, 68, 188, 520, "L1 4-Line 组读入口", "#0F766E", "#F0FDFA", "#0D9488")
    el += box(38, 126, 160, 152, [
        ("Port M3 (BG0 激活 A)", 10.5, "#1E3A8A", "700"),
        ("1,024-bit = 4×32B", 10, "#1D4ED8", "700"),
        ("单拍原子 4-Line 组读", 9.2, "#475569", "400"),
        ("快模式 stride<=4:", 9, "#0F766E", "600"),
        ("整条 m_idx 一次载满", 9, "#475569", "400"),
    ], fill="#FFFFFF", stroke="#2563EB")
    el += box(38, 344, 160, 152, [
        ("Port M4 (BG1 权重 B)", 10.5, "#0F766E", "700"),
        ("1,024-bit = 4×32B", 10, "#0F766E", "700"),
        ("6D 分形 8×16 砖 = 128B", 9.2, "#475569", "400"),
        ("每拍整砖原子返回", 9, "#0F766E", "600"),
        ("与 BG0 物理 0 冲突", 9, "#1E293B", "600"),
    ], fill="#FFFFFF", stroke="#0D9488")

    # Stage 2: L0 IBUF_A & IBUF_B
    el += panel(242, 68, 250, 520, "硬件私有 L0 预取缓冲 (非 ISA 可见)", "#1D4ED8", "#FFFFFF", "#2563EB")
    el += box(258, 114, 218, 180, [
        ("IBUF_A (ibuf_a_lines)", 11, "#1E3A8A", "700"),
        ("64 × 256-bit = 2 KB", 10.5, "#1D4ED8", "700"),
        ("快模式 (K_t <= 128):", 9.2, "#0F766E", "600"),
        ("跨 N_tiles 0 重载复用", 9, "#475569", "400"),
        ("慢模式 (K_t > 128):", 9.2, "#B91C1C", "600"),
        ("按 4 k_tile 逐行读 (18拍/块)", 8.8, "#B91C1C", "400"),
        ("Iter-2A OPT-I2-04 转 2×1KB 宏", 8.8, "#C2410C", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")
    el += box(258, 326, 218, 186, [
        ("IBUF_B 双槽乒乓缓冲", 11, "#0F766E", "700"),
        ("Slot 0: 1,024-bit (128 B)", 9.8, "#0F766E", "700"),
        ("Slot 1: 1,024-bit (128 B)", 9.8, "#0F766E", "700"),
        ("独立后台预取 FSM:", 9.2, "#1E293B", "600"),
        ("算 Slot[s] ‖ 预取 Slot[~s]", 9.2, "#0F766E", "600"),
        ("末 sub_k 释放当拍旁路预取", 9, "#475569", "400"),
        ("Iter-2B 增 W4A8 随路解包", 8.8, "#6D28D9", "600"),
    ], fill="#F0FDFA", stroke="#0D9488")
    el += box(258, 526, 218, 48, [
        ("k_sub_base = sub_k * PHYS_K0", 9.5, "#6D28D9", "700"),
        ("K0=8: 1拍 · K0=4: 2拍 · K0=2: 4拍", 9, "#475569", "400"),
    ], fill="#F5F3FF", stroke="#7C3AED")

    el.append(line(198, 202, 256, 202, "#1D4ED8", 2.0, "arr-b"))
    el.append(line(198, 420, 256, 420, "#0F766E", 2.0, "arr-t"))

    # Stage 3: 3D Dot-Product Reduction Tree
    el += panel(522, 68, 244, 520, "3D 分形点积归约树", "#6D28D9", "#F5F3FF", "#7C3AED")
    el += box(538, 126, 212, 168, [
        ("16 × PHYS_K0 × 16 MAC 阵列", 10.8, "#4C1D95", "700"),
        ("GEN1_4T (K0=8): 2,048 MAC", 9.5, "#6D28D9", "700"),
        ("KV260 (K0=4/2): 1,024 / 512", 9.2, "#475569", "600"),
        ("256 棵 PHYS_K0 级 CSA 树", 9.2, "#1E293B", "400"),
        ("INT8×INT8 → 32-bit 精确补码", 9.2, "#0F766E", "600"),
        ("0 脉动波阵填充/排空气泡", 9, "#0F766E", "600"),
    ], fill="#FFFFFF", stroke="#7C3AED")
    el += box(538, 326, 212, 114, [
        ("首拍零开销清零 Mux", 10.5, "#9A3412", "700"),
        ("first = (k==0 & sub==0 & !acc_en)", 8.8, "#475569", "400"),
        ("first=1 -> 0 + mac_psum", 9.2, "#C2410C", "600"),
        ("first=0 -> acc_reg + mac_psum", 9.2, "#1D4ED8", "600"),
    ], fill="#FFF7ED", stroke="#EA580C")
    el += box(538, 464, 212, 108, [
        ("6 态主控 & 前置越界保护", 10.2, "#1E3A8A", "700"),
        ("IDLE → CHK_BOUNDS → FILL_A", 8.8, "#475569", "400"),
        ("→ PRELOAD_ACC → COMPUTE", 8.8, "#475569", "400"),
        ("→ DRAIN_WAIT (等刷回+预取)", 8.8, "#475569", "400"),
        ("外层 m → 中层 n → 内层 k → sub_k", 8.8, "#0F766E", "600"),
    ], fill="#EFF6FF", stroke="#3B82F6")

    el.append(line(476, 202, 536, 202, "#1D4ED8", 2.0, "arr-b"))
    el.append(line(476, 410, 536, 232, "#0F766E", 2.0, "arr-t"))
    el.append(line(644, 294, 644, 324, "#6D28D9", 2.0, "arr-p"))

    # Stage 4: Hot Accumulator Regs (Ping-Pong)
    el += panel(796, 68, 224, 520, "前台双热累加寄存器", "#C2410C", "#FFF7ED", "#EA580C")
    el += box(812, 126, 192, 152, [
        ("acc_reg0 (1 KB FF)", 11, "#9A3412", "700"),
        ("16 × 16 × INT32 = 8,192 b", 9.5, "#C2410C", "700"),
        ("带宽: 8,192 b/cyc 原地累加", 9, "#1E293B", "600"),
        ("act_buf_q == 0 前台累加", 9, "#475569", "400"),
        ("act_buf_q == 1 后台刷回", 9, "#0F766E", "400"),
    ], fill="#FFFFFF", stroke="#EA580C")
    el += box(812, 316, 192, 152, [
        ("acc_reg1 (1 KB FF)", 11, "#9A3412", "700"),
        ("16 × 16 × INT32 = 8,192 b", 9.5, "#C2410C", "700"),
        ("与 acc_reg0 微块级乒乓", 9, "#1E293B", "600"),
        ("末 k 拍单拍翻转 act_buf_q", 9, "#0F766E", "600"),
        ("16 拍后台写 512b/cyc 隐藏", 9, "#475569", "400"),
    ], fill="#FFFFFF", stroke="#EA580C")
    el += box(812, 492, 192, 80, [
        ("后台刷写/预载控制器", 10, "#9A3412", "700"),
        ("flush_row 0..15 (16 拍写)", 9, "#475569", "400"),
        ("acc_en=1: +16 拍预载 = 32拍", 9, "#B91C1C", "600"),
    ], fill="#FEF2F2", stroke="#DC2626")

    el.append(line(750, 370, 810, 206, "#C2410C", 1.9, "arr-o"))
    el.append(line(750, 392, 810, 392, "#C2410C", 1.9, "arr-o"))
    el.append(text(780, 310, "8192b", 9, "#C2410C", "700"))

    # Stage 5: Dual-Bank ACC SRAM (32 KB) + PPU Port
    el += panel(1050, 68, 286, 520, "后台双体 ACC SRAM (32 KB)", "#1E3A8A", "#EFF6FF", "#2563EB")
    el += box(1068, 126, 250, 146, [
        ("ACC_BANK0 (0xC000..0xC1FF)", 10.5, "#1E3A8A", "700"),
        ("256 × 512-bit = 16 KB (1RW)", 9.8, "#1D4ED8", "700"),
        ("Yosys 1 块 $mem_v2 / 8×BRAM36", 9, "#475569", "400"),
        ("每 16×16 微块占连续 16 行", 9, "#475569", "400"),
        ("容量硬顶: M_t×N_t <= 16 微块", 9, "#B91C1C", "600"),
    ], fill="#FFFFFF", stroke="#2563EB")
    el += box(1068, 298, 250, 146, [
        ("ACC_BANK1 (0xC800..0xC9FF)", 10.5, "#1E3A8A", "700"),
        ("256 × 512-bit = 16 KB (1RW)", 9.8, "#1D4ED8", "700"),
        ("异或掩码 0x0800 宏块级乒乓", 9.2, "#0F766E", "600"),
        ("MXU 算 Bank0 ‖ PPU 读 Bank1", 9.2, "#0F766E", "600"),
        ("异 Bank 并发 0 拍仲裁停顿", 9, "#1E293B", "600"),
    ], fill="#FFFFFF", stroke="#2563EB")
    el += box(1068, 470, 250, 102, [
        ("MXU 优先仲裁 & PPU 512b 出站", 10.2, "#6D28D9", "700"),
        ("异 Bank: ppu_rd_ready 恒为 1", 9, "#0F766E", "600"),
        ("同 Bank: MXU 优先，PPU 安全等 1 拍", 9, "#475569", "400"),
        ("→ 直连 ppu_top (512-bit/cyc)", 9.2, "#6D28D9", "700"),
    ], fill="#F5F3FF", stroke="#7C3AED")

    el.append(line(1004, 202, 1066, 202, "#1D4ED8", 2.0, "arr-b", mstart="arr-b"))
    el.append(line(1004, 372, 1066, 372, "#1D4ED8", 2.0, "arr-b", mstart="arr-b"))
    el.append(text(1035, 192, "512b", 9, "#1D4ED8", "700"))
    el.append(text(1035, 362, "512b", 9, "#1D4ED8", "700"))

    # Bottom ISA execution flow summary
    el += box(24, 608, 1312, 74, [
        ("MXU_GEMM 单指令内部全自动执行流：cmd_mxu(118b) 锁存 → MXU_CHK_BOUNDS (4项越界校验) → MXU_FILL_A (BG0 M3 组读 ‖ BG1 M4 预取 B0/B1)", 10, "#1E3A8A", "700"),
        ("→ 可选 MXU_PRELOAD_ACC (acc_en=1 预载16行) → MXU_COMPUTE (m→n→k→sub_k 流式累加 + 后台16拍刷回 ACC_BANK) → MXU_DRAIN_WAIT 排空拉高 pipe_idle[2]", 9.6, "#334155", "400"),
    ], fill="#F1F5F9", stroke="#CBD5E1")

    el.append("</svg>")
    return "\n".join(el)


# ============================================================================
# 4. uarch_mxu_pipeline.svg (2.1c Cycle-Accurate Pipeline Gantt — replaces broken Mermaid Fig 3-1)
# ============================================================================
def build_mxu_pipeline() -> str:
    W, H = 1360, 680
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "MXU L1 → L0 (IBUF_A/B) → MAC (sub_k) → acc_reg0/1 → ACC SRAM 逐拍流水线时序图", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "实测场景：16×64×32 (M_t=1, K_t=8, N_t=2, acc_en=0, PHYS_K0=8) 全 54 拍白盒轨迹 · 下半区对比 Iter-1 慢模式 vs Iter-2A OPT-I2-04", size=10.5, fill="#475569"))

    # Gantt coordinate helper: cycles 0..54 mapped to x in [215, 1325] -> 20.5 px/cyc
    x0 = 216.0
    dx = 20.5

    def cx(c: float) -> float:
        return x0 + c * dx

    # Top Gantt Box
    el += panel(24, 62, 1312, 376, "场景 A：Iter-1 快模式 (K_t <= 128, PHYS_K0=8) 逐拍流水排程（实测 16×64×16 = 36 拍，16×64×32 = 54 拍）", "#1D4ED8", "#FFFFFF", "#2563EB")

    # Cycle grid ticks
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

    # Lane 0: FSM State (y=124)
    bar(0, 2, 124, "CHK", "#64748B", "#475569", fs=8.5)
    bar(2, 12, 124, "MXU_FILL_A (10 拍)", "#2563EB", "#1D4ED8")
    bar(12, 37, 124, "MXU_COMPUTE (Tile 0 + Tile 1 含等 Flush)", "#0D9488", "#0F766E")
    bar(37, 54, 124, "MXU_DRAIN_WAIT (17 拍)", "#6D28D9", "#5B21B6")

    # Lane 1: Port M3 IBUF_A (y=174)
    bar(2, 10, 174, "8×4-Line 组读 (32行)", "#3B82F6", "#1D4ED8")
    bar(10, 12, 174, "满", "#93C5FD", "#2563EB", tc="#1E3A8A", fs=8.5)
    bar(12, 37, 174, "IBUF_A 常驻复用 (0 次 L1 Port M3 读取)", "#DCFCE7", "#16A34A", tc="#166534")

    # Lane 2: Port M4 IBUF_B (y=224)
    bar(2, 4.5, 224, "B0/1", "#0D9488", "#0F766E", fs=8.2)
    bar(12, 18.5, 224, "预取 B(2..7,0)", "#14B8A6", "#0F766E", fs=8.8)
    bar(20, 21.5, 224, "冷", "#F59E0B", "#B45309", tc="#FFFFFF", fs=8.2)
    bar(22, 28.5, 224, "预取 B(2..7,1)", "#14B8A6", "#0F766E", fs=8.8)

    # Lane 3: MAC Tree (y=274)
    bar(12, 20, 274, "Tile(0,0) k=0..7 (8拍)", "#7C3AED", "#5B21B6", fs=8.8)
    bar(21, 28.5, 274, "Tile(0,1) k=0..6", "#7C3AED", "#5B21B6", fs=8.8)
    bar(28.5, 35.8, 274, "等 flush_busy (7拍)", "#FEE2E2", "#DC2626", tc="#991B1B", fs=8.5)
    bar(35.8, 37.2, 274, "k7", "#7C3AED", "#5B21B6", fs=8.2)

    # Lane 4: acc_reg0 / acc_reg1 (y=324)
    bar(12, 20, 324, "acc_reg0 累加", "#EA580C", "#C2410C")
    bar(20, 37, 324, "翻转 act_buf=1 → acc_reg1 累加 (Tile 1)", "#F97316", "#C2410C")

    # Lane 5: ACC SRAM 512b (y=374)
    bar(20, 36, 374, "后台 16 拍刷回 Tile(0,0) [512b/拍]", "#1D4ED8", "#1E3A8A")
    bar(37, 53, 374, "后台 16 拍刷回 Tile(0,1) [512b/拍]", "#1D4ED8", "#1E3A8A")

    # Bottom Panel: Contrast Cards (K0=2 Folding, acc_en=1 32-cyc, Iter-1 Slow Mode vs Iter-2A OPT-I2-04)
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
# 5. uarch_ppu_vec.svg (2.1c PPU 3-Stage Pipeline & Vector ALU Datapath)
# ============================================================================
def build_ppu_vec() -> str:
    W, H = 1360, 720
    el = [SVG_HEADER.format(w=W, h=H)]
    el.append(text(W / 2, 28, "2.1c PPU 64-bit 融合后处理流水线与 Vector ALU / 标量统一数据通路白盒详图", size=15.5, fill="#0F172A", weight="700"))
    el.append(text(W / 2, 46, "上半区：PPU_STORE 256-Ch 参数缓冲 + 64b 五级算术融合 (16B 半行 WSTRB) · 下半区：Vector 16-Lane INT8 / 8-Lane INT32 / 1-Lane 标量复用", size=10.5, fill="#475569"))

    # --- Top Panel: PPU ---
    el += panel(24, 66, 1312, 314, "席位 5 · PPU (ppu_top · Pipe 3)：单遍 64-bit 融合出站（Iter-1 串行 4/6 拍/半行 → Iter-2A OPT-I2-02 3 级真流水 1 拍/半行）", "#6D28D9", "#FFFFFF", "#7C3AED")

    # PPU inputs
    el += box(42, 112, 186, 100, [
        ("双体 ACC 异 Bank 读口", 10.2, "#1E3A8A", "700"),
        ("512-bit = 16 × INT32", 9.8, "#1D4ED8", "700"),
        ("每行 16 列一次性送出", 9, "#475569", "400"),
        ("异 Bank 并发 0 停顿", 9, "#0F766E", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")
    el += box(42, 228, 186, 132, [
        ("256-Ch 参数缓冲 (BG3 M5)", 10.2, "#9A3412", "700"),
        ("bias_buf:  256×32b (1 KB)", 9, "#334155", "600"),
        ("scale_buf: 256×16b (512B)", 9, "#334155", "600"),
        ("zp_buf:    256×16b (512B)", 9, "#334155", "600"),
        ("res_row_q: 128b 残差行", 9, "#C2410C", "600"),
        ("总 16,384 FF (256 通道)", 8.8, "#64748B", "400"),
    ], fill="#FFF7ED", stroke="#EA580C")

    # Stage S1
    el += box(268, 118, 250, 170, [
        ("Stage 1: 64-bit 偏置 + 乘缩", 10.8, "#4C1D95", "700"),
        ("16 路并行 INT64 扩展防回绕", 9.2, "#1E293B", "600"),
        ("v0 = int64(ACC) + int64(Bias[c])", 9.2, "#6D28D9", "600"),
        ("prod = v0 × uint64(scale_u16[c])", 9.2, "#6D28D9", "600"),
        ("支持 Per-Tensor(0) / Per-Ch(1)", 9, "#475569", "400"),
        ("锁存 s1_prod_q[0..15] (64b)", 9, "#0F766E", "600"),
    ], fill="#F5F3FF", stroke="#7C3AED")

    # Stage S2
    el += box(558, 118, 254, 170, [
        ("Stage 2: 精确舍入 + ZP + 激活", 10.8, "#1E3A8A", "700"),
        ("shift_amt ∈ [0..47] 幅值右移", 9.2, "#1E293B", "600"),
        ("RNE (向偶舍入) / RTZ (向零截断)", 9.2, "#1D4ED8", "600"),
        ("q = ±round(|prod| >> s) + zp[c]", 9.2, "#1D4ED8", "600"),
        ("Act: NONE / RELU(zp) / CLAMP / RELU6", 9, "#475569", "400"),
        ("严格对齐 Option-A 级序 (Act→Res)", 9, "#0F766E", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")

    # Stage S3
    el += box(852, 118, 232, 170, [
        ("Stage 3: 残差直加 + 饱和", 10.8, "#9A3412", "700"),
        ("res_add_en=1 (CSR_POSTOP[37]):", 9, "#475569", "400"),
        ("y = act_q + int64(Res[m, n])", 9.2, "#C2410C", "600"),
        ("饱和钳位至 [-128, +127]", 9.2, "#B91C1C", "700"),
        ("打包 16×INT8 = 128-bit", 9.2, "#1E293B", "600"),
        ("Iter-2A/2B 增出 FP16/BF16", 8.8, "#6D28D9", "400"),
    ], fill="#FFF7ED", stroke="#EA580C")

    # Output M6
    el += box(1124, 118, 194, 170, [
        ("L1 Port M6 (BG2 写口)", 10.5, "#0F766E", "700"),
        ("256-bit 写数据 + 32b WSTRB", 9.2, "#1E293B", "600"),
        ("偶 n_idx: 0x0000_FFFF", 9.2, "#0F766E", "700"),
        ("奇 n_idx: 0xFFFF_0000", 9.2, "#0F766E", "700"),
        ("精确半行落盘，0 踩脏", 9, "#475569", "400"),
        ("前置 L1_OOB 越界拦截", 9, "#B91C1C", "600"),
    ], fill="#F0FDFA", stroke="#0D9488")

    el.append(line(228, 162, 266, 162, "#1D4ED8", 1.9, "arr-b"))
    el.append(line(228, 258, 266, 258, "#C2410C", 1.7, "arr-o"))
    el.append(line(518, 203, 556, 203, "#6D28D9", 1.9, "arr-p"))
    el.append(line(812, 203, 850, 203, "#1D4ED8", 1.9, "arr-b"))
    el.append(line(1084, 203, 1122, 203, "#0F766E", 1.9, "arr-t"))

    # PPU pipeline status bar
    el += box(268, 306, 1050, 56, [
        ("PPU_STORE 指令执行流：预载 Bias/Scale/ZP (2 cyc/Line) → 逐行读 ACC (512b) [+ 可选读 Res (BG3)] → S1 → S2 → S3 → M6 半行 WSTRB 写回 BG2", 9.6, "#4C1D95", "700"),
        ("Iter-1 串行 FSM 耗时：无残差 4 cyc/半行、含残差 6 cyc/半行；Iter-2A Phase 2A-1 (OPT-I2-02) 打通真 3 级流水后达 1 cyc/半行 (提速 4×–6×)", 9.2, "#475569", "400"),
    ], fill="#F8FAFC", stroke="#CBD5E1")

    # --- Bottom Panel: Vector ALU ---
    el += panel(24, 404, 1312, 294, "席位 6 · Vector ALU (vector_top · Pipe 4)：多精度 SIMD 与无 SU 1-Lane 标量复用数据通路", "#0F766E", "#FFFFFF", "#0D9488")

    el += box(42, 452, 224, 152, [
        ("双源统一片上地址路由", 10.5, "#1E3A8A", "700"),
        ("Port M7 (L1 256b 分时读)", 9.2, "#0F766E", "600"),
        ("SRC0 / SRC1 < 0xC000 → L1", 9, "#475569", "400"),
        ("Scalar RF 2R 组合口 (0 拍)", 9.2, "#1D4ED8", "600"),
        ("0xF000..0xF0FF → S0..S255", 9, "#475569", "400"),
        ("S0=0 硬连线 · 跳过 RD1 加速", 9, "#6D28D9", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")

    el += box(308, 452, 250, 152, [
        ("4 种操作数寻址模式 Mux", 10.5, "#0F766E", "700"),
        ("1. 2D 同形逐元素 (L1 ⊕ L1, 6拍)", 9, "#334155", "400"),
        ("2. 张量 × 标量广播 (L1 ⊕ S, 4拍)", 9, "#0F766E", "600"),
        ("3. row_bcast_en=1 逐行 1D 广播", 9, "#1D4ED8", "600"),
        ("   (每行 1 元素广播至整行 N 列)", 8.8, "#64748B", "400"),
        ("4. dst∈S4..255 1-Lane 标量 (2拍)", 9, "#C2410C", "600"),
    ], fill="#F0FDFA", stroke="#0D9488")

    el += box(600, 452, 290, 152, [
        ("16-Lane INT8 / 8-Lane INT32 ALU", 10.8, "#9A3412", "700"),
        ("Iter-1: VEC_ADD / SUB / MUL / MAX", 9.5, "#C2410C", "700"),
        ("INT8 升位 INT16 运算防中间溢出", 9.2, "#1E293B", "600"),
        ("INT32 升位 INT64 运算 + sat_en 钳位", 9.2, "#1E293B", "600"),
        ("Iter-2A/2B 同框架扩 FP16/BF16/FP32", 9, "#6D28D9", "600"),
        ("VEC_FMA / CAST / QUANT / REDUCE / SFU", 8.8, "#6D28D9", "400"),
    ], fill="#FFF7ED", stroke="#EA580C")

    el += box(932, 452, 386, 152, [
        ("双路精确写回与尾块 WSTRB 保护", 10.5, "#1E3A8A", "700"),
        ("• L1 模式 (Port M8, 256b + 32b exec_strb_c):", 9.2, "#0F766E", "700"),
        ("  按 valid_lanes = min(16/8, vec_len - elem_q) 生成掩码", 9, "#475569", "400"),
        ("  非对齐尾块外字节 WSTRB 严格为 0，零踩脏相邻数据", 9, "#0F766E", "600"),
        ("• 标量模式 (sreg_wr_en → S4..S255): 1 拍回写 32b", 9.2, "#1D4ED8", "700"),
        ("  (S0..S3 只读保护在前端译码拍拦截，绝不误写)", 8.8, "#B91C1C", "600"),
    ], fill="#EFF6FF", stroke="#2563EB")

    el.append(line(266, 528, 306, 528, "#1D4ED8", 1.9, "arr-b"))
    el.append(line(558, 528, 598, 528, "#0F766E", 1.9, "arr-t"))
    el.append(line(890, 528, 930, 528, "#C2410C", 1.9, "arr-o"))

    el += box(42, 622, 1276, 58, [
        ("VEC_* 指令执行流：IDLE 锁存 cmd_vec(127b) → 按源地址路由跳过或执行 RD0/RD1 → VEC_EXEC (16-Lane INT8 / 8-Lane INT32 / 1-Lane 标量)", 9.6, "#0F766E", "700"),
        ("→ 标量直写 S4..S255 退 IDLE，L1 经 VEC_WR_L1 带精确 WSTRB 落盘并步进 elem_q/row_q（Iter-2A OPT-I2-05 升级 2 级全流水达 16 elems/cyc）", 9.2, "#475569", "400"),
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
