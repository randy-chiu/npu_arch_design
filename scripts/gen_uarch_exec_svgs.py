#!/usr/bin/env python3
"""Generate 4 ISA instruction hardware-execution SVGs for docs/microarchitecture_core_detail.md."""
from __future__ import annotations
import argparse
from pathlib import Path
from xml.sax.saxutils import escape

PALETTE = {
    "bg": "#F8FAFC", "panel": "#FFFFFF", "border": "#CBD5E1",
    "text": "#0F172A", "muted": "#475569", "header": "#0F172A",
    "blue": ("#DBEAFE", "#2563EB", "#1E3A8A"),
    "green": ("#DCFCE7", "#16A34A", "#14532D"),
    "amber": ("#FEF3C7", "#D97706", "#78350F"),
    "purple": ("#EDE9FE", "#7C3AED", "#4C1D95"),
    "rose": ("#FFE4E6", "#E11D48", "#881337"),
    "slate": ("#E2E8F0", "#64748B", "#1E293B"),
    "teal": ("#CCFBF1", "#0D9488", "#134E4A"),
}
CANVAS_W, CANVAS_H = 1120, 656


def _t(x, y, text, size=10, fill="#0F172A", weight="normal", anchor="start"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="PingFang SC, Microsoft YaHei, '
        f'Noto Sans CJK SC, Arial, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
        f"{escape(text)}</text>"
    )


def _rect(x, y, w, h, fill, stroke="#CBD5E1", rx=6, sw=1.2, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
    )


def _arrow(x1, y1, x2, y2, color="#475569", sw=1.5):
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{sw}" marker-end="url(#arr)"/>'
    )


def render_module_exec_svg(spec: dict) -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {CANVAS_W} {CANVAS_H}" '
        f'width="{CANVAS_W}" height="{CANVAS_H}">',
        '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" '
        'markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker></defs>',
        _rect(0, 0, CANVAS_W, CANVAS_H, PALETTE["bg"], "none", rx=0, sw=0),
        _rect(16, 12, CANVAS_W - 32, 46, PALETTE["header"], PALETTE["header"], rx=8, sw=0),
        _t(32, 33, spec["title"], size=13.5, fill="#FFFFFF", weight="bold"),
        _t(32, 50, spec["subtitle"], size=9.8, fill="#CBD5E1"),
        _rect(16, 68, CANVAS_W - 32, 224, PALETTE["panel"], PALETTE["border"], rx=8, sw=1.1),
        _t(30, 88, spec["upper_label"], size=11, fill="#1E293B", weight="bold"),
    ]
    stages = spec["stages"]
    n = len(stages)
    card_x0, gap = 30, 34
    card_w = (CANVAS_W - 60 - gap * (n - 1)) / n
    card_y, card_h = 100, 174
    for i, st in enumerate(stages):
        cx = card_x0 + i * (card_w + gap)
        fill, stroke, title_col = PALETTE[st["color"]]
        parts.append(_rect(cx, card_y, card_w, card_h, fill, stroke, rx=7, sw=1.4))
        parts.append(_rect(cx, card_y, card_w, 28, stroke, stroke, rx=6, sw=0))
        parts.append(_t(cx + 10, card_y + 18, st["title"], size=10.2, fill="#FFFFFF", weight="bold"))
        for li, line in enumerate(st["lines"]):
            parts.append(_t(cx + 10, card_y + 50 + li * 19, line, size=9.5, fill=title_col))
        if i < n - 1:
            ax1, ax2 = cx + card_w + 2, cx + card_w + gap - 2
            parts.append(_arrow(ax1, card_y + card_h / 2, ax2, card_y + card_h / 2, "#475569", 1.8))
            if st.get("arrow_label"):
                parts.append(_t((ax1 + ax2) / 2, card_y + card_h / 2 - 10,
                                st["arrow_label"], size=8.6, fill="#334155", anchor="middle"))

    low_y, low_h = 304, 308
    parts.append(_rect(16, low_y, CANVAS_W - 32, low_h, PALETTE["panel"], PALETTE["border"], rx=8, sw=1.1))
    parts.append(_t(30, low_y + 22, spec["lower_label"], size=11, fill="#1E293B", weight="bold"))
    label_x, grid_x, grid_w = 30, 250, 822
    total_cycles, axis_y = spec["total_cycles"], low_y + 42
    for tk in spec["ticks"]:
        tx = grid_x + (tk / total_cycles) * grid_w
        parts.append(f'<line x1="{tx:.1f}" y1="{axis_y:.1f}" x2="{tx:.1f}" y2="{low_y + 236:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        parts.append(_t(tx, axis_y - 5, f"C{tk}", size=9.2, fill="#475569", anchor="middle"))

    row_y0, row_pitch, bar_h = axis_y + 10, 31, 22
    for ri, lane in enumerate(spec["lanes"]):
        ry = row_y0 + ri * row_pitch
        parts.append(_t(label_x, ry + 15, lane["name"], size=9.6, fill="#1E293B", weight="bold"))
        for s_c, e_c, lbl, col_key in lane["segs"]:
            sx = grid_x + (s_c / total_cycles) * grid_w
            sw = max(((e_c - s_c) / total_cycles) * grid_w, 6.0)
            bfill, bstroke, btxt = PALETTE[col_key]
            parts.append(_rect(sx, ry, sw, bar_h, bfill, bstroke, rx=4, sw=1.1))
            est_w = sum(10.0 if ord(ch) > 127 else 5.5 for ch in lbl)
            if sw >= est_w + 10:
                parts.append(_t(sx + sw / 2, ry + 15, lbl, size=9.0, fill=btxt, anchor="middle"))
            elif lbl:
                parts.append(_t(sx + sw + 5, ry + 15, lbl, size=8.6, fill=btxt, anchor="start"))

    box_y, box_h, half_w = low_y + 244, 52, (CANVAS_W - 60 - 20) / 2
    parts.append(_rect(30, box_y, half_w, box_h, "#FEF2F2", "#DC2626", rx=6, sw=1.1))
    parts.append(_t(42, box_y + 18, "Iter-1 MVP 基线", size=9.8, fill="#991B1B", weight="bold"))
    parts.append(_t(42, box_y + 37, spec["iter1_note"], size=9.2, fill="#7F1D1D"))
    rx2 = 30 + half_w + 20
    parts.append(_rect(rx2, box_y, half_w, box_h, "#F0FDF4", "#16A34A", rx=6, sw=1.1))
    parts.append(_t(rx2 + 12, box_y + 18, "Phase 2A-1 OPT 目标", size=9.8, fill="#166534", weight="bold"))
    parts.append(_t(rx2 + 12, box_y + 37, spec["iter2_note"], size=9.2, fill="#14532D"))
    parts.append(_t(30, CANVAS_H - 18, spec["footer"], size=8.8, fill="#64748B"))
    parts.append("</svg>\n")
    return "\n".join(parts)


SPECS = [
    {
        "filename": "uarch_exec_frontend_loop_sync.svg",
        "title": "Global CSU 与 Core Frontend 执行走查：LOOP_BEGIN + @AGU 乒乓步进 + 5 管道非阻塞派单",
        "subtitle": "典型序列：CFG_SETI → AGU_INIT(@AGU0/1, pp_xor=0x0400) → LOOP_BEGIN(K-2) → WAIT/TMA/SET/MXU/LOOP_END",
        "upper_label": "上：空间描述符与快照打包流（1.0 IPC 非阻塞派发，仅 PIPE_ISSUE=7 反馈阻塞前端）",
        "stages": [
            {"color": "blue", "title": "InstBuf + Lookahead", "arrow_label": "64b", "lines": [
                "4 KB = 512×64b BRAM", "ARID=0 预取，pc_next", "组合逻辑前瞻零气泡", "LOOP_END 0 气泡回跳", "cnt=K-2 硬件计数递减"]},
            {"color": "purple", "title": "1-cyc Decode + @AGU", "arrow_label": "快照", "lines": [
                "CFG_SETI 1 拍写 G1..G6", "48b Shadow CSR 快照", "eff=base^(pp?pp_xor:0)", "LOOP_END 更新 step", "并翻转 pp_phase"]},
            {"color": "amber", "title": "5×8 Pipe Cmd FIFOs", "arrow_label": "下沉", "lines": [
                "总容 875 B 不可变包", "118b–244b/条 值快照", "TMA_LD / TMA_ST / MXU", "PPU / VEC 独立出队", "非阻塞 1.0 IPC 压入"]},
            {"color": "green", "title": "16×4b Scoreboard", "lines": [
                "每事件 max=15 原子", "+add / -sub 防竞态", "WAIT(pipe=0..4) 下沉", "到目标 FIFO 队头判断", "不阻塞其他管道派单"]},
        ],
        "lower_label": "下：典型循环 C0..C11 逐拍流水（Frontend 连续派发，Scoreboard 在各 Pipe 队头独立门控）",
        "total_cycles": 12, "ticks": [0, 2, 4, 6, 8, 10, 12],
        "lanes": [
            {"name": "Frontend Decode/Issue", "segs": [
                (0, 1, "CFG", "blue"), (1, 2, "AGU", "blue"), (2, 3, "LB", "purple"), (3, 4, "WT", "green"),
                (4, 5, "TMA", "amber"), (5, 6, "SET", "green"), (6, 7, "MXU", "rose"), (7, 8, "LE", "purple"),
                (8, 9, "WT'", "green"), (9, 10, "TMA'", "amber"), (10, 11, "MXU'", "rose"), (11, 12, "LE'", "purple")]},
            {"name": "Pipe0 TMA_LD FIFO", "segs": [(4, 5, "入队", "amber"), (5, 10, "执行 Load(@AGU0^pp)", "teal"), (10, 12, "Load' 执行", "teal")]},
            {"name": "Pipe2 MXU FIFO", "segs": [(6, 7, "入队", "rose"), (7, 11, "GEMM(@AGU1)", "rose"), (11, 12, "等", "slate")]},
            {"name": "Scoreboard (16×4b)", "segs": [(3, 4, "chk", "green"), (5, 6, "SET+", "green"), (8, 10, "WT' 下沉队头不堵前级", "green")]},
            {"name": "PIPE_ISSUE=7 反馈", "segs": [(0, 12, "仅 VEC_REDUCE→S4..S255 写回时阻塞 Decode", "slate")]},
        ],
        "iter1_note": "单条事件校验与基础 5 管道 FIFO 派单打通，依赖 CSU 串行兜底。",
        "iter2_note": "1.0 IPC 全非阻塞派发 + 0 气泡 LOOP_END + 48b Shadow 快照保序。",
        "footer": "注：Global CSU 负责跨核/Host 启动与异常汇总；Core Frontend 负责核内零气泡循环与 @AGU 乒乓地址解引用。",
    },
    {
        "filename": "uarch_exec_tma_l1xbar.svg",
        "title": "TMA 与 16-Bank L1 Crossbar 执行走查：TMA_LOAD_2D ‖ TMA_STORE_2D 全双工拆包与 4-BG 仲裁",
        "subtitle": "256b AXI4 (KV260: 128b) + 4KB 边界拆分 + 64B 对齐移位 + BRESP 排水栅栏 ‖ MXU 4-Line 原子组读",
        "upper_label": "上：全双工空间数据通路（Port M0 写 BG0/1 ‖ Port M1 读 BG2 ‖ Port M3/M4 4-Line 组读）",
        "stages": [
            {"color": "blue", "title": "4KB 拆分 & AXI4 AR/R", "arrow_label": "R-data", "lines": [
                "非对齐 2D DDR 张量", "自动拆 4KB 页边界", "256b 读 (KV260 128b)", "16-Outstd 并发发出", "ltp ≤ 120 流控防溢"]},
            {"color": "teal", "title": "ld_stage_q & Pad", "arrow_label": "M0", "lines": [
                "64 B 字节移位桶", "处理任意列偏移对齐", "行尾填充 pad_val=act_zp", "经 Port M0 256b/cyc", "写入 L1 BG0 / BG1"]},
            {"color": "purple", "title": "16-Bank L1 Crossbar", "arrow_label": "M1", "lines": [
                "4 BG × 4 Sub-Bank", "32 B × 512 行竖切", "M3/M4: 4-Line=1024b", "128 B/cyc 原子组读", "零 Bank 冲突并行仲裁"]},
            {"color": "amber", "title": "st_stage_q & BRESP", "lines": [
                "Port M1 读 L1 BG2", "64 B 出站对齐桶", "首/尾拍 WSTRB 掩码", "AXI4 AW/W 写出 DDR", "BRESP 排空才 SET_EVENT"]},
        ],
        "lower_label": "下：全双工并发与 Drain 语义时间轴（TMA Load/Store 与 MXU M3/M4 组读同拍推进）",
        "total_cycles": 20, "ticks": [0, 4, 8, 12, 16, 20],
        "lanes": [
            {"name": "AXI4 AR/R (TMA_LD)", "segs": [(0, 2, "4KB拆", "blue"), (2, 14, "AR 16-Outstd + R 连续回包", "blue")]},
            {"name": "Port M0 → BG0/BG1", "segs": [(4, 16, "64B 移位 + 行尾 pad_val 写入", "teal")]},
            {"name": "Port M3/M4 → MXU", "segs": [(2, 12, "4-Line=1024b 原子组读 (BG0/1)", "rose")]},
            {"name": "Port M1 ← BG2", "segs": [(1, 13, "64B st_stage_q 读出", "purple")]},
            {"name": "AXI4 AW/W/BRESP", "segs": [(3, 15, "AW/W + 首尾 WSTRB 掩码", "amber"), (15, 19, "BRESP 排空", "rose"), (19, 20, "SE", "green")]},
        ],
        "iter1_note": "单 Burst FSM 串行等待，实测吞吐约 2.13 cyc/beat，未开并发。",
        "iter2_note": "OPT-I2-01/03：16-Outstd 流水达 1.05 cyc/beat，ltp ≤ 120 稳定满载。",
        "footer": "注：TMA_STORE_2D 严格以 BRESP 返回并排空全部在途写事务为退休前提，防止后序主机或核间读到陈旧数据。",
    },
    {
        "filename": "uarch_exec_ppu_store.svg",
        "title": "PPU 融合后处理执行走查：PPU_STORE 参数预载、64-bit 三级融合与半行 WSTRB 写回",
        "subtitle": "ACC_BANK0 (512b) + BG3 (Param/Residual) → S1 Bias+Mul → S2 Shift/RNE/Act → S3 ResAdd/Sat → Port M6 半行写",
        "upper_label": "上：256-Ch 参数预载与 64-bit 三级定点融合数据通路（含 FlashAttention-2 ACC→ACC 原地缩放）",
        "stages": [
            {"color": "blue", "title": "Port M5 参数预载", "arrow_label": "参数", "lines": [
                "256b/cyc 自 BG3 预载", "2 KB 256-Ch 参数缓冲", "Bias: 1 KB INT32", "Scale: 512 B UINT16", "ZP: 512 B INT16"]},
            {"color": "purple", "title": "S1: 16×INT64", "arrow_label": "INT64", "lines": [
                "读 ACC_BANK0 512b", "(16×INT32 累加结果)", "叠加 INT32 Bias", "× UINT16 Scale", "保持 INT64 全精度"]},
            {"color": "teal", "title": "S2: 舍入与激活", "arrow_label": "INT16", "lines": [
                "右移 Shift[0..47]", "RNE / RTZ 精确舍入", "加 ZP 与 Act/Clamp", "支持 ReLU / ReLU6 / Clamp", "可选原地 ACC_RESCALE"]},
            {"color": "amber", "title": "S3 + Port M6 半行写", "lines": [
                "叠加 BG3 128b 残差", "饱和裁剪 [-128,+127]", "128b(16B) + 32b WSTRB", "偶拍 0x0000_FFFF", "奇拍 0xFFFF_0000 →BG2"]},
        ],
        "lower_label": "下：16×64 Tile 流水排布（Step 1 参数预载，Step 2 三级流水连续吐出半行 128b 写回）",
        "total_cycles": 16, "ticks": [0, 4, 8, 12, 16],
        "lanes": [
            {"name": "Port M5 Param Load", "segs": [(0, 4, "16L 预载 (BG3)", "blue")]},
            {"name": "ACC_BANK0 512b Read", "segs": [(4, 12, "逐拍读 16×INT32", "purple")]},
            {"name": "S1: 16×INT64 Mul", "segs": [(5, 13, "Bias + Mul 流水", "purple")]},
            {"name": "S2: Shift/RNE/Act", "segs": [(6, 14, "Shift[0..47]+ZP+Act", "teal")]},
            {"name": "S3 + M6 (128b+WSTRB)", "segs": [(7, 15, "ResAdd+Sat 偶/奇半行", "amber")]},
            {"name": "ACC_RESCALE (旁路)", "segs": [(4, 14, "FlashAttn-2: 原地 ACC 读改写 (2c/行)", "slate")]},
        ],
        "iter1_note": "串行 FSM 执行，每半行需 4~6 拍，吞吐受限且写回间隔大。",
        "iter2_note": "OPT-I2-02：真三级流水达 1 cyc/half-line 满吞吐，支持原地 RESCALE。",
        "footer": "注：半行写回通过 32b WSTRB 奇偶字节使能避免读-改-写，保证与邻近通道并发写入的字节级原子性。",
    },
    {
        "filename": "uarch_exec_vec_sfu.svg",
        "title": "Vector ALU 与 SFU 执行走查：VEC_REDUCE + VEC_SFU 跨子单元协同与标量广播闭环",
        "subtitle": "1×64 行向量：VEC_REDUCE(MAX) → VEC_SUB(scalar=S4) → VEC_SFU(EXP) → VEC_REDUCE(SUM)",
        "upper_label": "上：CLASS 0x8 向量 ALU 与 CLASS 0x9 归约/SFU 经 L1 暂存行与 Scalar RF 接力闭环",
        "stages": [
            {"color": "blue", "title": "Port M7 L1 读取", "arrow_label": "256b", "lines": [
                "256b = 1 Line/cyc", "16×FP16 或 32×INT8", "按 16-Lane 展开供给", "读出 1×64 整行向量", "零 Bank 冲突流水"]},
            {"color": "rose", "title": "CLASS 0x9 归约树", "arrow_label": "S4", "lines": [
                "FP32 归约树求 MAX", "写标量寄存器 S4(FP32)", "地址 0xF004 (Scalar RF)", "末步亦承接 SUM 归约", "跨管道读需 PIPE_ISSUE=7"]},
            {"color": "purple", "title": "CLASS 0x8 Vec ALU", "arrow_label": "写L1", "lines": [
                "16-Lane 并行算术阵列", "广播 S4(RNE→FP16)", "执行 VEC_SUB(x - max)", "支持 INT8/INT32/FP16", "写回 L1 供下条 SFU 读"]},
            {"color": "teal", "title": "SFU LUT + Port M8", "lines": [
                "4 KB LUT_SRAM (8×512B)", "64 段 PWL 分段线性", "流式算 EXP(x-max)", "M8: 256b + 32b strb", "exec_strb_c 尾掩码写回"]},
        ],
        "lower_label": "下：Softmax 子核时间轴（Pipe 4 同管道顺序接力，经 L1 暂存行传递中间向量无需 PIPE_ISSUE 停顿）",
        "total_cycles": 24, "ticks": [0, 4, 8, 12, 16, 20, 24],
        "lanes": [
            {"name": "Port M7 (1 Line/cyc)", "segs": [
                (0, 4, "读 x", "blue"), (7, 11, "读 x", "blue"),
                (13, 17, "读 x-S4", "blue"), (19, 23, "读 exp", "blue")]},
            {"name": "CLASS 0x9 Reduce", "segs": [(1, 5, "MAX 树", "rose"), (20, 24, "SUM 树", "rose")]},
            {"name": "Scalar RF S4 (0xF004)", "segs": [(5, 7, "写S4", "amber"), (7, 12, "广播 S4 至 16-Lane", "amber")]},
            {"name": "CLASS 0x8 Vec ALU", "segs": [(8, 12, "VEC_SUB", "purple")]},
            {"name": "SFU LUT_SRAM (EXP)", "segs": [(14, 18, "64-seg PWL", "teal")]},
            {"name": "Port M8 (exec_strb_c)", "segs": [(9, 13, "写 x-S4", "green"), (15, 19, "写 exp (+尾掩码)", "green")]},
        ],
        "iter1_note": "4/6 拍串行处理 INT8/INT32，暂不含 FP16 与独立 SFU LUT 流水。",
        "iter2_note": "OPT-I2-05：2 级流水达 16 elems/cyc，Iter-2B 启用 FP16 与 4KB PWL SFU。",
        "footer": "注：exec_strb_c 32b 写掩码对非对齐尾部元素清零屏蔽，防止越界污染 L1 相邻张量行。",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_out = Path(__file__).resolve().parent.parent / "docs" / "assets"
    parser.add_argument("--out-dir", type=Path, default=default_out)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        out_path = args.out_dir / spec["filename"]
        out_path.write_text(render_module_exec_svg(spec), encoding="utf-8")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
