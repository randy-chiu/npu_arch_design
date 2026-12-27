#!/usr/bin/env python3
"""Render repository Markdown design docs into a browsable HTML site.

Zero external Python dependencies (uses Python stdlib only).
Renders all Markdown files under `docs/`, `arch/specs/`, and root `README.md`
into `build/docs_html/` with:
- Automatic `.md` -> `.html` relative link rewriting
- Embedded SVG / image figure rendering + static `docs/assets/` mirroring
- Native Mermaid diagram rendering in browser (via Mermaid CDN with clean fallback)
- Persistent left-hand sticky chapter/subsection TOC sidebar on every page
- Causality-ordered top master navigation bar (Architecture -> Chip -> Software -> Test -> FPGA -> Glossary)
- Automatic glossary term linking with hover tooltips across all pages

Usage:
    python3 scripts/render_docs_html.py
    python3 scripts/render_docs_html.py --open   # Also open master doc in browser
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "build" / "docs_html"
GLOSSARY_MD = REPO_ROOT / "docs" / "glossary.md"

SCAN_DIRS = [
    REPO_ROOT / "docs",
    REPO_ROOT / "arch" / "specs",
    REPO_ROOT / "arch" / "configs",
    REPO_ROOT / "agents",
    REPO_ROOT / ".agents",
    REPO_ROOT / "rtl" / "docs",
    REPO_ROOT / "fpga",
    REPO_ROOT / "sw" / "kernels" / "docs",
    REPO_ROOT / "sw" / "compiler" / "docs",
    REPO_ROOT / "sw" / "runtime" / "docs",
    REPO_ROOT / "verif" / "docs",
    REPO_ROOT / "verif" / "pv_model",
    REPO_ROOT / "verif" / "ca_model",
]
EXTRA_FILES = [
    REPO_ROOT / "README.md",
    REPO_ROOT / "README_EN.md",
    REPO_ROOT / "AGENTS.md",
]

# Ordered longest-first at runtime. Maps surface token -> (anchor_id, short_tooltip)
GLOSSARY_TERM_ALIASES: list[tuple[str, str, str]] = [
    ("DEC-I2-KRN-SCHED-BOUNDARY", "term-dec-krn-sched", "算子库与编译器职责边界架构决议（类比 GCC/ld ↔ libc，详见项目管理 Open Backlog）"),
    ("FP64 / Fraction", "term-fp64-fraction", "不经 ISA 的纯 Python 双精度浮点与精确分数独立数学真值引擎，防 PV/RTL 同源共错"),
    ("KernelSegment", "term-sync-anchor", "3.1 向 3.2c 交付的微核代码段（含符号指令流、已占事件槽与显式 SyncAnchor）"),
    ("TensorBinding", "term-tensor-binding", "声明式张量驻留绑定（loc/already_loaded/keep_in_l1），驱动片上级联与共享 L1"),
    ("Contract v2", "term-op-family", "冻结于 sw/compiler/ir/op_contract.py 的五项白盒算子契约 v2（支持 N-D/Halo/6 维预算）"),
    ("SyncAnchor", "term-sync-anchor", "3.1 显式标注的 L1 读写起止与循环深度锚点，供 3.2c 在循环外安全缝合事件"),
    ("TacticPool", "term-tactic-pool", "Tier-1 任意 Shape 保底 + Tier-2 热点特化两档可插拔算子策略池"),
    ("Broadcast NoC", "term-noc", "广播片上网络：支持将同一份激活数据一次广播给 4 个 NPU Core"),
    ("OpFamily", "term-op-family", "3.1 算子库对外暴露的 5 项白盒契约基类（属性/布局打包/资源/策略/融合切分）"),
    ("Roofline", "term-roofline", "屋顶性能上限模型：取峰值算力与有效带宽下界 T_roofline=max(T_comp,T_mem)"),
    ("CA Model", "term-ca-model", "1.4 独立维护的周期精确性能模型（仿真 5 管道/L1/AXI 拍数并与 Verilator PMU 校准）"),
    ("G2-Board", "term-g2-dual-gate", "Kria KV260 实体开发板上机核销门禁（UIO 硬中断/CMA/ARM D-Cache）"),
    ("G2-Sim", "term-g2-dual-gate", "本地 Verilator RTL + C Runtime + 全仓覆盖率仿真闭环门禁"),
    ("0-ULP", "term-0-ulp", "零最低有效位误差（定点 INT8/INT32 下等价于逐比特完全一致）"),
    ("FP64", "term-fp64-fraction", "IEEE-754 64-bit 双精度浮点（53-bit 精确尾数，用作独立数学黄金真值）"),
    ("PTQ", "term-ptq-qat-qdq", "Post-Training Quantization，训练后离线校准量化"),
    ("QAT", "term-ptq-qat-qdq", "Quantization-Aware Training，训练期插入伪量化节点的量化感知训练"),
    ("QDQ", "term-ptq-qat-qdq", "QuantizeLinear→DequantizeLinear 伪量化节点对，编译器可直通保留其锁定刻度"),
    ("Event Scoreboard", "term-event-scoreboard", "核内 16 槽 × 4-bit 硬件事件同步记分牌（SET_EVENT/WAIT_EVENT）"),
    ("Online Softmax", "term-flashattention", "FlashAttention 分块在线 Softmax，避免 O(S²) 注意力矩阵回写 DDR"),
    ("FlashAttention", "term-flashattention", "分块驻留片上 SRAM + Online Softmax 的融合注意力机制"),
    ("Loop Peeling", "term-loop-peeling", "循环剥离：将首尾迭代剥离以消除循环体内分支判断"),
    ("Global CSU", "term-global-csu", "全芯片唯一（1×）全局命令流控制单元，Host CPU 与 NPU Core 的唯一桥梁"),
    ("NPU Core", "term-npu-core", "可整体复制的独立 NPU 计算核积木（4T=1核，20T=4核）"),
    ("KV-Cache", "term-kv-cache", "LLM Decode 阶段缓存历史 Token 的 Key/Value 张量"),
    ("Bit-Exact", "term-bit-exact", "软件黄金模型、ISS、CA、RTL 与 FPGA 逐比特完全一致验证"),
    ("AXI-Lite", "term-axi", "ARM AMBA 轻量级控制面总线，用于 Host CPU 访问 Global CSU MMIO"),
    ("Scratchpad", "term-l1", "软件显式管理的片上高速 SRAM（无硬件 Cache Tag）"),
    ("RMSNorm", "term-rmsnorm", "现代 LLM 均方根归一化算子（省去均值中心化，依赖 SFU rsqrt）"),
    ("IBUF_A", "term-ibuf", "MXU 入口轻量级输入错拍/解包 FIFO（2–4 KB）"),
    ("IBUF_B", "term-ibuf", "MXU 入口轻量级权重错拍/W4A8 解包 FIFO（2–4 KB）"),
    ("SwiGLU", "term-swiglu", "现代 LLM 门控激活前馈结构：SiLU(xW_gate) ⊙ (xW_up)"),
    ("Im2Col", "term-im2col", "在线卷积展开：TMA_LD 侧滑窗重排 + 自动补零，使 Conv2D 复用 MXU"),
    ("LeonNN", "term-leonnn", "Intel NPU4 位于 NCE Tile 外部的固件控制微控制器"),
    ("SHAVE", "term-shave", "Intel NPU 每 Tile 内嵌的可编程 VLIW 向量 DSP 核"),
    ("Tiling", "term-tiling", "将大张量切分为适配片上 L1 SRAM 容量的小块（Tile）分批计算"),
    ("BRESP", "term-bresp", "AXI4 写事务落盘响应信号，BARRIER 需收齐 BRESP 才放行"),
    ("BARRIER", "term-barrier", "多核硬件屏障同步原语（4T 单核下退化为本地内存栅栏）"),
    ("V_MASK", "term-v-mask", "向量谓词掩码寄存器，实现无分支条件执行（VEC_CMP/VEC_SEL）"),
    ("W4A8", "term-w4a8", "4-bit 分组权重 + 8-bit 激活混合精度量化，令 LLM Decode 权重带宽翻倍"),
    ("GEMM", "term-gemm-gemv", "通用矩阵-矩阵乘（主导 CNN 与 LLM Prefill，计算密集）"),
    ("GEMV", "term-gemm-gemv", "矩阵-向量乘（M=1，主导 LLM Decode，访存密集）"),
    ("TTFT", "term-ttft", "Time To First Token，首字延迟（由 Prefill 有效算力决定）"),
    ("RoPE", "term-rope", "Rotary Position Embedding，旋转位置编码"),
    ("TOPS", "term-tops", "万亿次运算/秒，NPU 峰值算力单位（1 MAC = 2 Ops/cycle）"),
    ("LICM", "term-licm", "Loop-Invariant Code Motion，循环不变量外提编译优化"),
    ("VTCM", "term-vtcm", "高通 Hexagon HTP 统一多 Bank 片上 Scratchpad（4–8 MB）"),
    ("VLIW", "term-vliw", "超长指令字处理器架构（多操作静态打包发射，编译器复杂度高）"),
    ("RoCC", "term-rocc", "RISC-V Rocket 紧耦合协处理器接口（Gemmini 采用）"),
    ("MMIO", "term-mmio", "内存映射寄存器接口，Host CPU 经此向 Global CSU 下发任务"),
    ("AXI4", "term-axi", "ARM AMBA 高带宽突发数据面总线（TMA 与 DDR/L2 互联）"),
    ("MXU", "term-mxu", "Matrix Execution Unit，矩阵执行单元（单核 2,048 INT8 MAC，支持 W4A8 与 GEMV 折叠）"),
    ("PPU", "term-ppu", "Post-Processing Unit，紧接 ACC 的硬件流式融合后处理写回单元"),
    ("TMA", "term-tma", "Tensor Memory Access，异步片内外张量搬运引擎（TMA_LD/TMA_ST）"),
    ("ACC", "term-acc", "紧贴 MXU 的双 Bank 高精度（INT32/FP32）矩阵累加器 SRAM（32 KB）"),
    ("MFU", "term-mfu", "Model FLOPs/Ops Utilization，模型实际有效算力利用率"),
    ("PPA", "term-ppa", "Power, Performance, Area（功耗、性能、面积铁三角约束）"),
    ("kGE", "term-kge-mge", "千门等效面积（1 GE ≈ 1 个标准 NAND2 门面积）"),
    ("MGE", "term-kge-mge", "百万门等效面积（1 MGE = 1,000 kGE）"),
    ("AGU", "term-agu", "Address Generation Unit，硬件地址自动步进与乒乓翻转单元"),
    ("CSR", "term-csr", "Control and Status Register，6-bit 分组 48-bit Shadow 控制状态寄存器"),
    ("SFU", "term-sfu", "Special Function Unit，硬件超越函数单元（exp/rsqrt/silu）"),
    ("VPU", "term-vpu", "向量计算单元（Vector Pipeline），负责 Norm/Softmax/RoPE/SwiGLU"),
    ("GQA", "term-gqa", "Grouped-Query Attention，多 Query Head 共享 KV Head 降低访存"),
    ("MoE", "term-moe", "Mixture of Experts，混合专家稀疏大模型架构"),
    ("NoC", "term-noc", "Network-on-Chip，片上互联网络"),
    ("AXI", "term-axi", "ARM AMBA 高级可扩展片上总线协议"),
    ("ISA", "term-isa", "Instruction Set Architecture，64-bit 正交原语指令集架构"),
    ("RAW", "term-raw-war-waw", "Read-After-Write，先写后读真数据依赖"),
    ("WAR", "term-raw-war-waw", "Write-After-Read，先读后写反依赖（双缓冲覆盖前须等待）"),
    ("WAW", "term-raw-war-waw", "Write-After-Write，先写后写输出依赖"),
    ("IMT", "term-imt", "Interleaved Multi-Threading，高通 Hexagon 交错多线程技术"),
    ("CMX", "term-cmx", "Intel NPU4 每个 NCE Tile 内的 1–2 MB 本地高速 SRAM"),
    ("DPU", "term-dpu", "Intel NPU4 每个 Tile 内的固定功能矩阵计算引擎"),
    ("CSB", "term-csb", "NVDLA 的配置空间总线，Host 经此写 Ping-Pong 寄存器组"),
    ("MAS", "term-mas", "Micro-Architecture Specification，硬件微架构详细设计规范"),
    ("RTL", "term-rtl", "Register-Transfer Level，Verilog/SystemVerilog 可综合硬件代码"),
    ("TP4", "term-tp-dp", "4 路张量并行（4 核各读 1/4 权重 + 广播激活 + BARRIER 汇总）"),
    ("DP4", "term-tp-dp", "4 路数据并行（4 核各独立处理 1 路视觉视频流）"),
    ("SU", "term-su", "Scalar Unit，核内通用标量微核（本芯片主动舍弃以省面积与验证税）"),
    ("L1", "term-l1", "核内统一多 Bank 片上高速暂存器（256–512 KB，32B/Line）"),
    (".npub", "term-npub", "128B Header + 64B 对齐 CmdStream/WeightBlob/ConstBlob 双 CRC32 模型包格式"),
    ("Verilator", "term-verilator", "开源高速 Verilog→C++ 静态编译型 RTL 仿真器"),
    ("PV Model", "term-pv-model", "纯 Python 编写的 Bit-Exact 行为级黄金参考模型"),
    ("cocotb", "term-cocotb", "行业对比参考术语（本仓采用纯 C++17 Verilator Harness + Python unittest）"),
    ("PyVSC", "term-pyvsc", "行业对比参考术语（本仓采用纯 Python 状态账本 npu_isg + verilator_coverage）"),
    ("ISG", "term-isg", "Instruction Stream Generator，带虚拟账本约束的统一随机指令与激励生成器"),
    ("SCB", "term-scb", "Scoreboard，芯片验证自动裁判与乱序销账比对器"),
    ("UVM", "term-uvm", "行业对比参考术语（本仓采用纯 C++17 Verilator Harness + Python unittest）"),
    ("VPI", "term-vpi", "Verilog Procedural Interface，仿真器与外部语言间的标准 C 信号交互接口"),
    ("DUT", "term-dut", "Device Under Test，被测硬件 RTL 电路设计"),
]

# Build compiled regex matching glossary terms on clean ASCII boundaries (works cleanly next to Chinese chars too!)
_SORTED_TERMS = sorted(GLOSSARY_TERM_ALIASES, key=lambda x: len(x[0]), reverse=True)
_TERM_MAP = {term: (anchor, tip) for term, anchor, tip in _SORTED_TERMS}
_TERM_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(t) for t, _, _ in _SORTED_TERMS) + r")(?![A-Za-z0-9_])"
)
_SKIP_TAGS = {"a", "code", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "script", "style", "figcaption", "var"}
_VOID_TAGS = {"br", "hr", "img", "meta", "link", "input"}
_HTML_TOKEN_RE = re.compile(r"(<[^>]+>)")


def autolink_glossary_terms(body_html: str, glossary_href: str) -> str:
    """Wrap glossary terms in plain HTML text nodes with clickable glossary anchor links + tooltips."""
    tokens = _HTML_TOKEN_RE.split(body_html)
    skip_depth = 0
    tag_stack: list[tuple[str, bool]] = []
    out: list[str] = []

    def _repl_term(m: re.Match[str]) -> str:
        tok = m.group(1)
        anchor, tip = _TERM_MAP[tok]
        tip_esc = html.escape(f"{tok}：{tip}（点击跳转附录术语表）", quote=True)
        return f'<a class="gloss-term" href="{glossary_href}#{anchor}" title="{tip_esc}">{tok}</a>'

    # Also auto-link exact single-term inline <code>TERM</code> spans when outside <a>/<pre>/headings
    i = 0
    n_toks = len(tokens)
    while i < n_toks:
        tok = tokens[i]
        if not tok:
            i += 1
            continue
        if (
            skip_depth == 0
            and tok == "<code>"
            and i + 2 < n_toks
            and tokens[i + 2] == "</code>"
        ):
            inner_raw = html.unescape(tokens[i + 1])
            if inner_raw in _TERM_MAP:
                anchor, tip = _TERM_MAP[inner_raw]
                tip_esc = html.escape(f"{inner_raw}：{tip}（点击跳转附录术语表）", quote=True)
                out.append(
                    f'<a class="gloss-term" href="{glossary_href}#{anchor}" title="{tip_esc}">'
                    f"<code>{tokens[i + 1]}</code></a>"
                )
                i += 3
                continue
        if tok.startswith("<"):
            out.append(tok)
            m_open = re.match(r"^<\s*([a-zA-Z0-9]+)(?:\s[^>]*)?(?<!/)>$", tok)
            m_close = re.match(r"^<\s*/\s*([a-zA-Z0-9]+)\s*>$", tok)
            if m_open:
                tname = m_open.group(1).lower()
                if tname not in _VOID_TAGS:
                    is_skip = (tname in _SKIP_TAGS) or ('class="mermaid' in tok)
                    tag_stack.append((tname, is_skip))
                    if is_skip:
                        skip_depth += 1
            elif m_close:
                tname = m_close.group(1).lower()
                while tag_stack:
                    top_tag, top_skip = tag_stack.pop()
                    if top_skip:
                        skip_depth = max(skip_depth - 1, 0)
                    if top_tag == tname:
                        break
        else:
            if skip_depth == 0:
                out.append(_TERM_PATTERN.sub(_repl_term, tok))
            else:
                out.append(tok)
        i += 1
    return "".join(out)


def slugify(text: str) -> str:
    clean = re.sub(r"<[^>]+>", "", text)
    clean = re.sub(r"[^\w\u4e00-\u9fff\- ]+", "", clean).strip().lower()
    return re.sub(r"\s+", "-", clean) or "section"


def rewrite_href(href: str, src_rel: Path) -> str:
    if href.startswith(("http://", "https://", "mailto:", "file://", "#")):
        return href
    anchor = ""
    path_part = href
    if "#" in href:
        path_part, anchor = href.split("#", 1)
        anchor = "#" + anchor
    if not path_part:
        return anchor
    if path_part.endswith(".md"):
        return path_part[:-3] + ".html" + anchor
    target = (REPO_ROOT / src_rel.parent / path_part).resolve()
    if target.is_dir() and (target / "README.md").exists():
        trimmed = path_part.rstrip("/")
        return f"{trimmed}/README.html{anchor}"
    return href


def render_inline(text: str, src_rel: Path) -> str:
    # Preserve explicit raw <a id="..."></a> anchors (used in glossary.md)
    raw_anchors: list[str] = []

    def _save_anchor(match: re.Match[str]) -> str:
        raw_anchors.append(match.group(0))
        return f"\x00ANCH{len(raw_anchors) - 1}\x00"

    text = re.sub(r'<a\s+id="[A-Za-z0-9_\-]+"></a>', _save_anchor, text)

    # Protect inline code spans first
    code_spans: list[str] = []

    def _save_code(match: re.Match[str]) -> str:
        code_spans.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00CODE{len(code_spans) - 1}\x00"

    text = re.sub(r"`([^`]+)`", _save_code, text)

    # Protect LaTeX display ($$...$$) and inline ($...$) math spans before markdown/glossary transforms
    math_spans: list[str] = []

    def _save_block_math(match: re.Match[str]) -> str:
        expr = html.escape(match.group(1).strip())
        math_spans.append(f'<var class="math-block">$${expr}$$</var>')
        return f"\x00MATH{len(math_spans) - 1}\x00"

    def _save_inline_math(match: re.Match[str]) -> str:
        expr = html.escape(match.group(1))
        math_spans.append(f'<var class="math-inline">${expr}$</var>')
        return f"\x00MATH{len(math_spans) - 1}\x00"

    text = re.sub(r"\$\$(.+?)\$\$", _save_block_math, text)
    text = re.sub(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$", _save_inline_math, text)
    text = html.escape(text)

    # Inline images: ![alt](src)
    def _replace_img(match: re.Match[str]) -> str:
        alt = match.group(1)
        src = html.unescape(match.group(2))
        return f'<img src="{html.escape(src, quote=True)}" alt="{alt}" class="inline-img"/>'

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _replace_img, text)

    # Links: [label](href)
    def _replace_link(match: re.Match[str]) -> str:
        label = match.group(1)
        href = html.unescape(match.group(2))
        rewritten = rewrite_href(href, src_rel)
        target_attr = ' target="_blank" rel="noopener"' if rewritten.startswith(("http://", "https://")) else ""
        return f'<a href="{html.escape(rewritten, quote=True)}"{target_attr}>{label}</a>'

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _replace_link, text)

    # Bold & italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    text = text.replace("&lt;br/&gt;", "<br/>").replace("&lt;br&gt;", "<br/>")

    # Restore math spans, inline code, and explicit anchors
    for idx, snippet in enumerate(math_spans):
        text = text.replace(f"\x00MATH{idx}\x00", snippet)
    for idx, snippet in enumerate(code_spans):
        text = text.replace(f"\x00CODE{idx}\x00", snippet)
    for idx, anch in enumerate(raw_anchors):
        text = text.replace(f"\x00ANCH{idx}\x00", anch)
    return text


def split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = split_table_row(stripped)
    return bool(cells) and all(re.fullmatch(r":?-{1,}:?", c) for c in cells)


def parse_alignments(sep_line: str) -> list[str]:
    aligns: list[str] = []
    for cell in split_table_row(sep_line):
        if cell.startswith(":") and cell.endswith(":"):
            aligns.append("center")
        elif cell.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


_FIG_CAPTION_RE = re.compile(
    r"^(?:<p[^>]*>\s*)?(?:<strong>|\*\*|\*)?(图\s*[0-9A-Za-z]+[-–—.][0-9A-Za-z]+\s*[：:.\s].*?)(?:</strong>|\*\*|\*)?(?:\s*</p>)?$"
)
_TBL_CAPTION_RE = re.compile(
    r"^(?:\*\*|####\s+)(表\s*[0-9A-Za-z]+[-–—.][0-9A-Za-z]+\s*[：:.\s].*?)(?:\*\*)?$"
)


def _extract_fig_caption(line_s: str) -> str | None:
    m = _FIG_CAPTION_RE.match(line_s.strip())
    return m.group(1).strip() if m else None


def markdown_to_html(md_text: str, src_rel: Path) -> tuple[str, str, list[tuple[int, str, str]]]:
    lines = md_text.splitlines()
    out: list[str] = []
    headings: list[tuple[int, str, str]] = []
    seen_ids: dict[str, int] = {}
    title = src_rel.stem

    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "[TOC]":
            out.append("<!--TOC_PLACEHOLDER-->")
            i += 1
            continue

        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            out.append("<hr/>")
            i += 1
            continue

        fence_match = re.match(r"^```(\w*)\s*$", stripped)
        if fence_match:
            lang = fence_match.group(1).lower()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            code_body = "\n".join(code_lines)
            if lang == "mermaid":
                j = i
                while j < n and not lines[j].strip():
                    j += 1
                cap_raw = _extract_fig_caption(lines[j]) if j < n else None
                if cap_raw:
                    i = j + 1
                    cap_html = render_inline(cap_raw, src_rel)
                    out.append(
                        f'<figure class="mermaid-fig">'
                        f'<div class="mermaid-wrap"><div class="mermaid">\n{html.escape(code_body)}\n</div></div>'
                        f'<figcaption class="fig-caption">{cap_html}</figcaption>'
                        f'</figure>'
                    )
                else:
                    out.append(f'<div class="mermaid-wrap"><div class="mermaid">\n{html.escape(code_body)}\n</div></div>')
            else:
                cls = f' class="language-{html.escape(lang)}"' if lang else ""
                out.append(f"<pre><code{cls}>{html.escape(code_body)}</code></pre>")
            continue

        img_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if img_match:
            alt_raw = img_match.group(1).strip()
            src_raw = img_match.group(2).strip()
            # Consume an immediately following **图 X-Y：...** caption paragraph so HTML never renders duplicate captions
            next_i = i + 1
            k = next_i
            while k < n and not lines[k].strip():
                k += 1
            cap_text = alt_raw
            if k < n:
                fig_cap_m = _FIG_CAPTION_RE.match(lines[k].strip())
                if fig_cap_m:
                    cap_text = fig_cap_m.group(1).strip()
                    next_i = k + 1
            alt_esc = html.escape(alt_raw or cap_text, quote=True)
            src_esc = html.escape(src_raw, quote=True)
            cap_html = (
                f'<figcaption class="fig-caption">{render_inline(cap_text, src_rel)} · '
                f'<a href="{src_esc}" target="_blank">在新标签页查看高清原图 ↗</a></figcaption>'
                if cap_text
                else ""
            )
            out.append(
                f'<figure class="arch-fig">'
                f'<a href="{src_esc}" target="_blank"><img src="{src_esc}" alt="{alt_esc}"/></a>'
                f"{cap_html}</figure>"
            )
            i = next_i
            continue

        tbl_cap_m = _TBL_CAPTION_RE.match(stripped)
        if tbl_cap_m:
            k = i + 1
            while k < n and not lines[k].strip():
                k += 1
            if k + 1 < n and "|" in lines[k] and is_table_separator(lines[k + 1]):
                out.append(f'<div class="tbl-caption">{render_inline(tbl_cap_m.group(1).strip(), src_rel)}</div>')
                i += 1
                continue

        h_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if h_match:
            level = len(h_match.group(1))
            raw_text = h_match.group(2).strip()
            # If heading starts with <a id="term-..."></a>, use that exact id on the heading too
            explicit_id_m = re.match(r'^<a\s+id="([A-Za-z0-9_\-]+)"></a>\s*(.*)$', raw_text)
            if explicit_id_m:
                hid = explicit_id_m.group(1)
                rendered = render_inline(explicit_id_m.group(2).strip(), src_rel)
            else:
                rendered = render_inline(raw_text, src_rel)
                base_hid = slugify(raw_text)
                if base_hid in seen_ids:
                    seen_ids[base_hid] += 1
                    hid = f"{base_hid}-{seen_ids[base_hid]}"
                else:
                    seen_ids[base_hid] = 0
                    hid = base_hid
            if level == 1 and title == src_rel.stem:
                title = html.unescape(re.sub(r"<[^>]+>", "", rendered))
            if level in (2, 3, 4):
                plain_label = html.unescape(re.sub(r"<[^>]+>", "", rendered))
                headings.append((level, hid, plain_label))
            out.append(f'<h{level} id="{hid}">{rendered}</h{level}>')
            i += 1
            continue

        if "|" in stripped and i + 1 < n and is_table_separator(lines[i + 1]):
            headers = split_table_row(lines[i])
            aligns = parse_alignments(lines[i + 1])
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                rows.append(split_table_row(lines[i]))
                i += 1
            t_html = ['<div class="table-wrap"><table><thead><tr>']
            for idx, hcell in enumerate(headers):
                al = aligns[idx] if idx < len(aligns) else "left"
                t_html.append(f'<th style="text-align:{al}">{render_inline(hcell, src_rel)}</th>')
            t_html.append("</tr></thead><tbody>")
            for row in rows:
                t_html.append("<tr>")
                for idx, cell in enumerate(row):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    t_html.append(f'<td style="text-align:{al}">{render_inline(cell, src_rel)}</td>')
                t_html.append("</tr>")
            t_html.append("</tbody></table></div>")
            out.append("".join(t_html))
            continue

        if stripped.startswith(">"):
            bq_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            bq_content = "<br/>".join(render_inline(l, src_rel) for l in bq_lines)
            out.append(f"<blockquote>{bq_content}</blockquote>")
            continue

        ul_match = re.match(r"^(\s*)[-*+]\s+(.*)$", line)
        ol_match = re.match(r"^(\s*)\d+\.\s+(.*)$", line)
        if ul_match or ol_match:
            list_tag = "ul" if ul_match else "ol"
            base_indent = len((ul_match or ol_match).group(1))
            items: list[str] = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    i += 1
                    break
                m_u = re.match(r"^(\s*)[-*+]\s+(.*)$", cur)
                m_o = re.match(r"^(\s*)\d+\.\s+(.*)$", cur)
                m = m_u or m_o
                if not m:
                    cur_strip = cur.strip()
                    fence_m = re.match(r"^```(\w*)\s*$", cur_strip)
                    if fence_m and items:
                        lang = fence_m.group(1).lower()
                        fence_indent = len(cur) - len(cur.lstrip(" "))
                        code_lines: list[str] = []
                        i += 1
                        while i < n and not lines[i].strip().startswith("```"):
                            raw_cl = lines[i]
                            if raw_cl.startswith(" " * fence_indent):
                                raw_cl = raw_cl[fence_indent:]
                            code_lines.append(raw_cl)
                            i += 1
                        if i < n:
                            i += 1
                        code_body = "\n".join(code_lines)
                        if lang == "mermaid":
                            items[-1] += f'<div class="mermaid-wrap"><div class="mermaid">\n{html.escape(code_body)}\n</div></div>'
                        else:
                            cls = f' class="language-{html.escape(lang)}"' if lang else ""
                            items[-1] += f"<pre><code{cls}>{html.escape(code_body)}</code></pre>"
                        continue
                    if items:
                        items[-1] += " " + render_inline(cur_strip, src_rel)
                        i += 1
                        continue
                    break
                indent = len(m.group(1))
                item_text = render_inline(m.group(2).strip(), src_rel)
                if indent > base_indent and items:
                    items[-1] += f'<div class="sub-item">• {item_text}</div>'
                else:
                    items.append(item_text)
                i += 1
            li_html = "".join(f"<li>{it}</li>" for it in items)
            out.append(f"<{list_tag}>{li_html}</{list_tag}>")
            continue

        para_lines: list[str] = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "[TOC]"
                or nxt.startswith(("#", "```", ">", "!["))
                or re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", nxt)
                or re.match(r"^[-*+]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or ("|" in nxt and i + 1 < n and is_table_separator(lines[i + 1]))
            ):
                break
            para_lines.append(nxt)
            i += 1
        out.append(f"<p>{render_inline(' '.join(para_lines), src_rel)}</p>")

    body = "\n".join(out)
    if "<!--TOC_PLACEHOLDER-->" in body:
        toc_entries = [(lvl, hid, lbl) for lvl, hid, lbl in headings if lvl in (2, 3)]
        if toc_entries:
            toc_items = [
                f'<li class="toc-l{lvl}"><a href="#{hid}">{html.escape(lbl)}</a></li>'
                for lvl, hid, lbl in toc_entries
            ]
            toc_html = '<nav class="toc toc-mobile-only"><div class="toc-title">本页目录 / Contents</div><ul>' + "".join(toc_items) + "</ul></nav>"
        else:
            toc_html = ""
        body = body.replace("<!--TOC_PLACEHOLDER-->", toc_html)
    return title, body, headings


CSS = """
:root {
  --bg: #ffffff;
  --surface: #f8fafc;
  --surface-alt: #f1f5f9;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --text: #1e293b;
  --heading: #0f172a;
  --muted: #64748b;
  --accent: #2563eb;
  --accent-soft: #eff6ff;
  --code-bg: #f8fafc;
  --topbar-h: 54px;
  --sidebar-w: 272px;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  color: var(--text);
  background: var(--bg);
  line-height: 1.72;
  font-size: 15px;
  -webkit-font-smoothing: antialiased;
}
.topbar {
  position: sticky;
  top: 0;
  z-index: 200;
  min-height: var(--topbar-h);
  background: rgba(255, 255, 255, 0.94);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  color: var(--text);
  padding: 8px 24px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  font-size: 13.5px;
  border-bottom: 1px solid var(--border);
}
.topbar .brand {
  font-weight: 700;
  font-size: 14.5px;
  color: var(--heading);
  letter-spacing: -0.01em;
  margin-right: 12px;
  padding-right: 14px;
  border-right: 1px solid var(--border);
  display: inline-flex;
  align-items: center;
  gap: 8px;
}
.topbar .brand::before {
  content: "";
  width: 8px;
  height: 8px;
  border-radius: 2px;
  background: var(--accent);
  display: inline-block;
}
.topbar a {
  color: #475569;
  text-decoration: none;
  font-weight: 500;
  padding: 5px 10px;
  border-radius: 6px;
  transition: background 0.15s ease, color 0.15s ease;
}
.topbar a:hover {
  background: var(--surface-alt);
  color: var(--heading);
  text-decoration: none;
}
.topbar a.nav-active {
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
}
.topbar a.sub-link {
  color: var(--muted);
  font-size: 12px;
  font-weight: 400;
  padding: 4px 6px;
  margin-left: -4px;
}
.topbar a.sub-link:hover { color: var(--accent); background: var(--accent-soft); }
.topbar a.gloss-nav {
  color: #0f766e;
  font-weight: 600;
}
.topbar a.gloss-nav:hover {
  background: #f0fdfa;
  color: #0f766e;
}
.topbar a.gloss-nav.nav-active {
  background: #ccfbf1;
  color: #115e59;
}
.topbar .sep { color: var(--border-strong); user-select: none; font-size: 12px; }
.topbar .meta {
  margin-left: auto;
  color: #94a3b8;
  font-size: 11.5px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}

.page-layout {
  display: flex;
  align-items: flex-start;
  width: 100%;
  max-width: 1680px;
  margin: 0 auto;
}
.sidebar {
  position: sticky;
  top: var(--topbar-h);
  width: var(--sidebar-w);
  flex: 0 0 var(--sidebar-w);
  height: calc(100vh - var(--topbar-h));
  overflow-y: auto;
  padding: 22px 14px 36px 18px;
  border-right: 1px solid var(--border);
  background: #fafbfc;
  font-size: 13px;
}
.sidebar-title {
  font-weight: 700;
  font-size: 11px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
  margin: 0 0 10px 8px;
}
.sidebar ul { list-style: none; padding: 0; margin: 0; }
.sidebar li { margin: 2px 0; }
.sidebar a {
  display: block;
  padding: 4px 9px;
  border-radius: 6px;
  color: #475569;
  text-decoration: none;
  line-height: 1.42;
  border-left: 2px solid transparent;
  overflow-wrap: break-word;
  transition: background 0.12s ease, color 0.12s ease;
}
.sidebar a:hover { background: var(--surface-alt); color: var(--accent); text-decoration: none; }
.sidebar a.active {
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
  border-left-color: var(--accent);
}
.sidebar li.nav-l2 > a { font-weight: 600; margin-top: 7px; color: var(--heading); }
.sidebar li.nav-l3 > a { padding-left: 18px; font-size: 12.5px; color: #475569; }
.sidebar li.nav-l4 > a { padding-left: 30px; font-size: 12px; color: var(--muted); }
.sidebar-empty { color: var(--muted); font-size: 12px; padding-left: 8px; }

.container {
  flex: 1 1 auto;
  min-width: 0;
  max-width: 1180px;
  margin: 28px auto 72px;
  padding: 0 40px;
}
h1, h2, h3, h4 {
  color: #0d1117;
  margin-top: 1.6em;
  margin-bottom: 0.6em;
  line-height: 1.3;
  scroll-margin-top: calc(var(--topbar-h) + 16px);
}
h1 { font-size: 2rem; border-bottom: 2px solid var(--border); padding-bottom: 0.35em; margin-top: 0.2em; }
h2 { font-size: 1.45rem; border-bottom: 1px solid var(--border); padding-bottom: 0.25em; }
h3 { font-size: 1.18rem; }
h3:target {
  background: #fff8c5;
  padding: 4px 8px;
  border-radius: 6px;
  border-left: 4px solid #d29922;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
a.gloss-term {
  color: inherit;
  border-bottom: 1.5px dotted #0969da;
  text-decoration: none;
  cursor: help;
  padding-bottom: 1px;
}
a.gloss-term:hover {
  color: #0969da;
  background: #ddf4ff;
  border-bottom-style: solid;
  border-radius: 3px;
  text-decoration: none;
}
hr { border: 0; border-top: 1px solid var(--border); margin: 24px 0; }
p { margin: 0.7em 0; }
ul, ol { padding-left: 1.6em; margin: 0.6em 0; }
li { margin: 0.3em 0; }
.sub-item { margin-left: 1.2em; margin-top: 0.25em; color: #32383f; }
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.88em;
  background: var(--code-bg);
  padding: 0.15em 0.4em;
  border-radius: 5px;
  border: 1px solid #e6ebf1;
}
pre {
  background: #f6f8fa;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
  overflow-x: auto;
}
pre code { background: none; border: none; padding: 0; font-size: 0.86em; }
blockquote {
  margin: 1em 0;
  padding: 10px 16px;
  border-left: 4px solid var(--accent);
  background: var(--surface);
  color: #32383f;
  border-radius: 0 6px 6px 0;
}
.table-wrap { overflow-x: auto; margin: 16px 0; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88em;
  line-height: 1.5;
}
th, td {
  border: 1px solid var(--border);
  padding: 7px 10px;
  vertical-align: top;
  overflow-wrap: break-word;
}
td code, th code {
  font-size: 0.86em;
  padding: 0.1em 0.32em;
  word-break: break-word;
}
th {
  background: var(--surface);
  font-weight: 600;
  white-space: nowrap;
}
tr:nth-child(even) td { background: #fbfcfd; }
.toc {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px 18px;
  margin: 16px 0 24px;
}
.toc-mobile-only { display: none; }
.toc-title { font-weight: 700; font-size: 0.95em; margin-bottom: 6px; }
.toc ul { list-style: none; padding-left: 0; margin: 0; }
.toc li { margin: 4px 0; font-size: 0.92em; }
.toc li.toc-l3 { padding-left: 18px; }
.mermaid-wrap {
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 16px;
  margin: 18px 0;
  overflow-x: auto;
  text-align: center;
}
.mermaid-fig {
  margin: 20px 0 24px;
  text-align: center;
}
.mermaid-fig .mermaid-wrap {
  margin: 0;
  border-radius: 8px 8px 0 0;
}
.fig-caption {
  margin: 0;
  padding: 8px 14px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: none;
  border-radius: 0 0 8px 8px;
  font-size: 0.88em;
  font-weight: 600;
  color: var(--heading);
  text-align: center;
}
.tbl-caption {
  margin: 20px 0 6px;
  font-size: 0.92em;
  font-weight: 700;
  color: var(--heading);
  text-align: center;
}
.tbl-caption + .table-wrap {
  margin-top: 6px;
}
var.math-inline {
  font-style: normal;
  font-family: inherit;
}
var.math-block {
  display: block;
  font-style: normal;
  text-align: center;
  margin: 14px 0;
  padding: 10px 14px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow-x: auto;
}
.arch-fig {
  margin: 20px 0;
  padding: 14px;
  background: #ffffff;
  border: 1px solid var(--border);
  border-radius: 10px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
  text-align: center;
}
.arch-fig img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
.arch-fig figcaption { margin-top: 10px; font-size: 0.88em; color: var(--muted); }
.inline-img { max-width: 100%; height: auto; }
.domain-subnav {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 12px 16px;
  margin: 0 0 22px;
  background: linear-gradient(135deg, #f0f6ff 0%, #f6f8fa 100%);
  border: 1px solid #c8ddf6;
  border-radius: 10px;
}
.domain-subnav-title {
  font-size: 12px;
  font-weight: 700;
  color: var(--accent);
  margin-right: 4px;
  white-space: nowrap;
}
.domain-pill {
  display: inline-flex;
  align-items: center;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 500;
  color: var(--text);
  background: #ffffff;
  border: 1px solid var(--border);
  text-decoration: none;
  transition: all 0.12s ease;
}
.domain-pill:hover {
  border-color: var(--accent);
  color: var(--accent);
  text-decoration: none;
  background: #eef5ff;
}
.domain-pill.pill-active {
  background: var(--accent);
  color: #ffffff;
  border-color: var(--accent);
  font-weight: 600;
}
.sidebar-domain {
  margin-bottom: 16px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--border);
}
.sidebar-domain ul { list-style: none; padding-left: 0; margin: 0; }
.sidebar-domain li { margin: 3px 0; }
.sidebar-domain li.dom-group {
  font-size: 11px;
  font-weight: 700;
  color: var(--muted);
  letter-spacing: 0.03em;
  margin: 10px 0 4px 2px;
  padding: 6px 6px 2px;
  border-top: 1px dashed var(--border);
}
.sidebar-domain li.dom-group:first-child {
  margin-top: 2px;
  padding-top: 2px;
  border-top: none;
}
.sidebar-domain li.dom-root > a {
  font-weight: 700;
  color: var(--text);
}
.sidebar-domain li.dom-child {
  margin-left: 12px;
  padding-left: 8px;
  border-left: 1.5px solid #d0d7de;
}
.sidebar-domain li.dom-subchild {
  margin-left: 26px;
  padding-left: 8px;
  border-left: 1.5px dashed #d0d7de;
}
.sidebar-domain li.dom-subchild > a {
  font-size: 12px;
  color: var(--muted);
}
.sidebar-domain a {
  display: block;
  padding: 4px 8px;
  border-radius: 6px;
  font-size: 12.5px;
  color: var(--text);
  text-decoration: none;
  line-height: 1.4;
}
.sidebar-domain a:hover { background: #eaeef2; text-decoration: none; }
.sidebar-domain a.dom-active {
  background: #ddf4ff;
  color: var(--accent);
  font-weight: 700;
  border-left: 3px solid var(--accent);
  padding-left: 6px;
}
.footer {
  margin-top: 48px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
  font-size: 12px;
  color: var(--muted);
}
@media (max-width: 1024px) {
  .sidebar { display: none; }
  .toc-mobile-only { display: block; }
  .container { padding: 0 18px; }
}
"""


DOC_FRIENDLY_LABELS: dict[str, str] = {
    # 0. 项目管理（活看板 + 工程历史台账）
    "docs/project_plan.md": "总览 · 0. 项目管理活看板",
    "docs/engineering_ledger.md": "0.1 工程历史台账（战报/LOC/覆盖率/复盘）",
    # 1. 架构设计（双维度分组：系统与微架构设计 / 专项规范与性能建模）
    "docs/architecture_rationale_4t_20t.md": "架构总览：4T→20T 顶层设计",
    "docs/microarchitecture_core_detail.md": "微架构详设：控制、存储与计算引擎",
    "docs/algo_to_arch_optimization.md": "1.1 算法负载与架构优化 (OPT)",
    "docs/chip_parameterized_spec.md": "1.2 芯片参数化规格与队列推导",
    "arch/specs/npu_isa_v1.md": "1.3 64-bit ISA v1.0 完整规范",
    "verif/ca_model/p1_ca_model_lld.md": "1.4 周期精确性能模型 (CA Model)",
    "verif/ca_model/iter1_ca_calibration_report.md": "└ Iter-1 RTL 校准实测报告",
    "docs/arch_evolution/README.md": "1.5 架构前瞻寻优与演进档案 (Track B)",
    # 2. 芯片设计（父总览 → 核内接口 → 3 组核内 RTL → SoC/PPA）
    "docs/chip_design_master.md": "总览 · 2. 芯片与硬件总设计",
    "rtl/docs/p1_mas_pinlist.md": "2.1 核内全局 Pinlist 与跨模块接口",
    "rtl/docs/2.1a_frontend_csu_lld.md": "2.2 控制与前端详设 (CSU/FE)",
    "rtl/docs/2.1b_tma_l1xbar_lld.md": "2.3 访存与片上互联详设 (TMA/Xbar)",
    "rtl/docs/2.1c_mxu_ppu_vec_lld.md": "2.4 张量与向量详设 (MXU/PPU/Vec)",
    "rtl/docs/2.2_soc_integration_ppa_lld.md": "2.5 SoC 集成、IP 客户指南与 PPA",
    # 3. 软件设计（父总览 → 算子 → 编译器总览与三段 Pass → 板端 Runtime）
    "docs/software_design_master.md": "总览 · 3. 软件与编译器总设计",
    "sw/kernels/docs/p1_kernels_lld.md": "3.1 NPU 算子库与自定义算子指南",
    "sw/compiler/docs/3.2_compiler_overview_lld.md": "3.2 编译器总览与 CLI 用户手册",
    "sw/compiler/docs/3.2a_frontend_quant_lld.md": "└ 3.2a 前端与量化详设",
    "sw/compiler/docs/3.2b_scheduler_l1_lld.md": "└ 3.2b 调度与 L1 规划详设",
    "sw/compiler/docs/3.2c_codegen_npub_lld.md": "└ 3.2c 代码生成与打包详设",
    "sw/runtime/docs/p1_runtime_hal_lld.md": "3.3 板端 C Runtime SDK 与 HAL 详设",
    # 4. 测试设计（双分组：核心参考模型 PV/CA + 分层独立盲测 4.1~4.4）
    "docs/test_design_master.md": "总览 · 4. 全栈测试与验证总设计",
    "verif/pv_model/p1_pv_model_lld.md": "4.0a 功能黄金模型详设 (PV Model)",
    "verif/docs/4.1_hw_dv_lld.md": "4.1 芯片硬件验证详设 (HW DV)",
    "verif/docs/4.2_kernel_qa_lld.md": "4.2 算子独立测试详设 (Kernel QA)",
    "verif/docs/4.3_compiler_qa_lld.md": "4.3 编译器独立测试详设 (Compiler QA)",
    "verif/docs/4.4_sys_e2e_qa_lld.md": "4.4 驱动与全栈 E2E 详设 (Sys/E2E)",
    # 5. FPGA 上板（父总览 → KV260 详设，单归属零跳栏）
    "docs/fpga_bringup.md": "总览 · 5. FPGA 仿真与上板指南",
    "fpga/kv260/kv260_bringup_lld.md": "5.1 KV260 上板详设与客户/FAE 手册",
}

# Optional dimension/section group headers rendered inside the left sidebar domain tree
DOC_GROUP_HEADERS: dict[str, str] = {
    "docs/architecture_rationale_4t_20t.md": "维度一 · 系统与微架构设计",
    "docs/algo_to_arch_optimization.md": "维度二 · 专项规范与性能建模",
    "docs/arch_evolution/README.md": "维度三 · 前瞻 PPA 寻优与代际因果 (Track B)",
    "verif/pv_model/p1_pv_model_lld.md": "核心参考模型与验证底座 (PV / CA)",
    "verif/docs/4.1_hw_dv_lld.md": "分层独立盲测详设 (4.1 ~ 4.4)",
}

# Domain-specific label overrides for cross-domain sidebar shortcut entries
DOMAIN_LABEL_OVERRIDES: dict[tuple[str, str], str] = {
    ("docs/test_design_master.md", "verif/ca_model/p1_ca_model_lld.md"): "4.0b 周期性能模型详设 (CA Model) ↗",
    ("docs/test_design_master.md", "verif/ca_model/iter1_ca_calibration_report.md"): "└ Iter-1 RTL 校准实测报告 ↗",
}

# Sub-child documents rendered with level-3 tree indentation beneath their parent child doc
DOC_SUBCHILD_PATHS: set[str] = {
    "verif/ca_model/iter1_ca_calibration_report.md",
    "sw/compiler/docs/3.2a_frontend_quant_lld.md",
    "sw/compiler/docs/3.2b_scheduler_l1_lld.md",
    "sw/compiler/docs/3.2c_codegen_npub_lld.md",
}


def _friendly_label(rel_posix: str) -> str:
    if rel_posix in DOC_FRIENDLY_LABELS:
        return DOC_FRIENDLY_LABELS[rel_posix]
    return Path(rel_posix).stem.replace("_", " ")


def build_domain_nav(src_posix: str, prefix: str, all_rel_posix: list[str]) -> tuple[str, str, str]:
    """Return (active_topbar_master, sidebar_domain_html, main_pillbar_html) for src_posix."""
    all_set = set(all_rel_posix)

    def _collect(explicit: list[str], prefixes: tuple[str, ...]) -> list[str]:
        out: list[str] = []
        for p in explicit:
            if p in all_set and p not in out:
                out.append(p)
        for p in sorted(all_rel_posix):
            if p.startswith(prefixes) and p not in out:
                out.append(p)
        return out

    domains: list[tuple[str, str, list[str]]] = [
        (
            "docs/project_plan.md",
            "0. 项目管理 · 文档树",
            _collect(
                [
                    "docs/project_plan.md",
                    "docs/engineering_ledger.md",
                ],
                (),
            ),
        ),
        (
            "docs/architecture_rationale_4t_20t.md",
            "1. 架构设计 · 文档树",
            _collect(
                [
                    "docs/architecture_rationale_4t_20t.md",
                    "docs/microarchitecture_core_detail.md",
                    "docs/algo_to_arch_optimization.md",
                    "docs/chip_parameterized_spec.md",
                    "arch/specs/npu_isa_v1.md",
                    "verif/ca_model/p1_ca_model_lld.md",
                    "verif/ca_model/iter1_ca_calibration_report.md",
                    "docs/arch_evolution/README.md",
                ],
                ("verif/ca_model/", "docs/arch_evolution/"),
            ),
        ),
        (
            "docs/chip_design_master.md",
            "2. 芯片设计 · 文档树",
            _collect(
                [
                    "docs/chip_design_master.md",
                    "rtl/docs/p1_mas_pinlist.md",
                    "rtl/docs/2.1a_frontend_csu_lld.md",
                    "rtl/docs/2.1b_tma_l1xbar_lld.md",
                    "rtl/docs/2.1c_mxu_ppu_vec_lld.md",
                    "rtl/docs/2.2_soc_integration_ppa_lld.md",
                ],
                ("rtl/",),
            ),
        ),
        (
            "docs/software_design_master.md",
            "3. 软件设计 · 文档树",
            _collect(
                [
                    "docs/software_design_master.md",
                    "sw/kernels/docs/p1_kernels_lld.md",
                    "sw/compiler/docs/3.2_compiler_overview_lld.md",
                    "sw/compiler/docs/3.2a_frontend_quant_lld.md",
                    "sw/compiler/docs/3.2b_scheduler_l1_lld.md",
                    "sw/compiler/docs/3.2c_codegen_npub_lld.md",
                    "sw/runtime/docs/p1_runtime_hal_lld.md",
                ],
                ("sw/",),
            ),
        ),
        (
            "docs/test_design_master.md",
            "4. 测试设计 · 文档树",
            _collect(
                [
                    "docs/test_design_master.md",
                    "verif/pv_model/p1_pv_model_lld.md",
                    "verif/ca_model/p1_ca_model_lld.md",
                    "verif/ca_model/iter1_ca_calibration_report.md",
                    "verif/docs/4.1_hw_dv_lld.md",
                    "verif/docs/4.2_kernel_qa_lld.md",
                    "verif/docs/4.3_compiler_qa_lld.md",
                    "verif/docs/4.4_sys_e2e_qa_lld.md",
                ],
                ("verif/docs/", "verif/pv_model/"),
            ),
        ),
        (
            "docs/fpga_bringup.md",
            "5. FPGA 上板 · 文档树",
            _collect(["docs/fpga_bringup.md", "fpga/kv260/kv260_bringup_lld.md"], ("fpga/",)),
        ),
    ]

    matched: tuple[str, str, list[str]] | None = None
    for dom in domains:
        if src_posix in dom[2]:
            matched = dom
            break

    if not matched or len(matched[2]) <= 1:
        return src_posix, "", ""

    master_posix, dom_title, docs_list = matched
    has_groups = any(p in DOC_GROUP_HEADERS for p in docs_list) or (
        master_posix == "docs/test_design_master.md" and "verif/ca_model/p1_ca_model_lld.md" in docs_list
    )
    side_lis = []
    pills = []
    emitted_ref_group = False
    for p in docs_list:
        if p in DOC_GROUP_HEADERS:
            side_lis.append(f'<li class="dom-group">{html.escape(DOC_GROUP_HEADERS[p])}</li>')
            if p == "verif/pv_model/p1_pv_model_lld.md":
                emitted_ref_group = True
        elif (
            master_posix == "docs/test_design_master.md"
            and p == "verif/ca_model/p1_ca_model_lld.md"
            and not emitted_ref_group
        ):
            side_lis.append(f'<li class="dom-group">{html.escape("核心参考模型与验证底座 (PV / CA)")}</li>')
            emitted_ref_group = True
        href = prefix + p[:-3] + ".html"
        label = html.escape(DOMAIN_LABEL_OVERRIDES.get((master_posix, p), _friendly_label(p)))
        is_cur = p == src_posix
        if p in DOC_SUBCHILD_PATHS:
            li_cls = ' class="dom-subchild"'
        elif p == master_posix:
            li_cls = ' class="dom-root"' if (not has_groups or p not in DOC_GROUP_HEADERS) else ' class="dom-child"'
        else:
            li_cls = ' class="dom-child"'
        side_cls = ' class="dom-active"' if is_cur else ""
        pill_cls = "domain-pill pill-active" if is_cur else "domain-pill"
        side_lis.append(f'<li{li_cls}><a{side_cls} href="{href}">{label}</a></li>')
        pills.append(f'<a class="{pill_cls}" href="{href}">{label}</a>')

    sidebar_dom = (
        '<div class="sidebar-domain">'
        f'<div class="sidebar-title">{html.escape(dom_title)}</div>'
        '<ul>' + "".join(side_lis) + '</ul>'
        '</div>'
    )
    pillbar = (
        '<nav class="domain-subnav" aria-label="本模块详细设计文档">'
        f'<span class="domain-subnav-title">{html.escape(dom_title)}：</span>'
        + "".join(pills)
        + '</nav>'
    )
    active_top = src_posix if src_posix == "arch/specs/npu_isa_v1.md" else master_posix
    return active_top, sidebar_dom, pillbar


def build_sidebar_html(headings: list[tuple[int, str, str]], domain_sidebar_html: str = "") -> str:
    h23 = [h for h in headings if h[0] in (2, 3)]
    nav_items = h23 if h23 else headings
    if not nav_items:
        toc_part = '<div class="sidebar-title">本页目录</div><div class="sidebar-empty">无子章节</div>'
    else:
        lis = [
            f'<li class="nav-l{lvl}"><a href="#{hid}" data-target="{hid}">{html.escape(lbl)}</a></li>'
            for lvl, hid, lbl in nav_items
        ]
        toc_part = '<div class="sidebar-title">本页目录 / On This Page</div><ul>' + "".join(lis) + '</ul>'
    return (
        '<aside class="sidebar" aria-label="本页目录">'
        + domain_sidebar_html
        + toc_part
        + '</aside>'
    )


def build_page(
    title: str,
    body_html: str,
    headings: list[tuple[int, str, str]],
    src_rel: Path,
    rendered_at: str,
    all_rel_posix: list[str],
) -> str:
    rel_to_root = os.path.relpath(OUT_ROOT, (OUT_ROOT / src_rel).parent)
    prefix = "" if rel_to_root == "." else rel_to_root.replace("\\", "/") + "/"
    glossary_href = f"{prefix}docs/glossary.html"

    # Auto-link glossary terms on every page EXCEPT glossary.md itself
    if src_rel.as_posix() != "docs/glossary.md":
        body_html = autolink_glossary_terms(body_html, glossary_href)

    src_posix = src_rel.as_posix()
    active_top, domain_sidebar_html, domain_pillbar_html = build_domain_nav(src_posix, prefix, all_rel_posix)

    def _cls(target_posix: str, extra: str = "") -> str:
        active = "nav-active" if active_top == target_posix else ""
        joined = " ".join(c for c in (extra, active) if c)
        return f' class="{joined}"' if joined else ""

    nav = f"""
    <header class="topbar">
      <span class="brand">Edge-AI NPU Docs</span>
      <a{_cls("docs/project_plan.md")} href="{prefix}docs/project_plan.html">0. 项目管理</a>
      <a{_cls("docs/architecture_rationale_4t_20t.md")} href="{prefix}docs/architecture_rationale_4t_20t.html">1. 架构设计</a>
      <a{_cls("arch/specs/npu_isa_v1.md", "sub-link")} href="{prefix}arch/specs/npu_isa_v1.html">ISA v1.0</a>
      <a{_cls("docs/chip_design_master.md")} href="{prefix}docs/chip_design_master.html">2. 芯片设计</a>
      <a{_cls("docs/software_design_master.md")} href="{prefix}docs/software_design_master.html">3. 软件设计</a>
      <a{_cls("docs/test_design_master.md")} href="{prefix}docs/test_design_master.html">4. 测试设计</a>
      <a{_cls("docs/fpga_bringup.md")} href="{prefix}docs/fpga_bringup.html">5. FPGA 上板</a>
      <span class="sep">|</span>
      <a{_cls("agents/README.md")} href="{prefix}agents/README.html">角色手册</a>
      <a{_cls("docs/glossary.md", "gloss-nav")} href="{glossary_href}">术语表</a>
      <span class="meta">{html.escape(src_posix)}</span>
    </header>
    """
    sidebar = build_sidebar_html(headings, domain_sidebar_html)
    scrollspy_js = """
  <script>
    (function() {
      const links = Array.from(document.querySelectorAll('.sidebar a[data-target]'));
      if (!links.length) return;
      const targets = links
        .map(a => ({ a, el: document.getElementById(a.dataset.target) }))
        .filter(item => item.el);
      const setActive = (id) => {
        links.forEach(a => a.classList.toggle('active', a.dataset.target === id));
      };
      const io = new IntersectionObserver((entries) => {
        const visible = entries.filter(e => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length) setActive(visible[0].target.id);
      }, { rootMargin: '-60px 0px -70% 0px', threshold: 0 });
      targets.forEach(t => io.observe(t.el));
      if (targets.length) setActive(targets[0].el.id);
    })();
  </script>
    """
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>{html.escape(title)} — Edge-AI NPU Docs</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"/>
  <style>{CSS}</style>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" onload="renderMathInElement(document.body, {{delimiters: [{{left: '$$', right: '$$', display: true}}, {{left: '$', right: '$', display: false}}], ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'], throwOnError: false}});"></script>
  <script type="module">
    import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
    mermaid.initialize({{ startOnLoad: true, theme: 'default', securityLevel: 'loose' }});
  </script>
</head>
<body>
  {nav}
  <div class="page-layout">
    {sidebar}
    <main class="container">
      {domain_pillbar_html}
      {body_html}
      <footer class="footer">
        由 <code>scripts/render_docs_html.py</code> 自动生成 · 源文件：<code>{html.escape(src_rel.as_posix())}</code> · 更新时间：{rendered_at} · <a href="{glossary_href}">查阅附录术语表</a>
      </footer>
    </main>
  </div>
  {scrollspy_js}
</body>
</html>
"""


def collect_markdown_files() -> list[Path]:
    files: list[Path] = []
    for extra in EXTRA_FILES:
        if extra.exists():
            files.append(extra)
    for d in SCAN_DIRS:
        if d.exists():
            files.extend(sorted(d.rglob("*.md")))
    return files


def render_all() -> tuple[int, Path]:
    rendered_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    md_files = collect_markdown_files()
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    assets_src = REPO_ROOT / "docs" / "assets"
    if assets_src.exists():
        shutil.copytree(assets_src, OUT_ROOT / "docs" / "assets", dirs_exist_ok=True)

    all_rel_posix = [p.relative_to(REPO_ROOT).as_posix() for p in md_files]
    for md_path in md_files:
        src_rel = md_path.relative_to(REPO_ROOT)
        out_path = OUT_ROOT / src_rel.with_suffix(".html")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        md_text = md_path.read_text(encoding="utf-8")
        title, body_html, headings = markdown_to_html(md_text, src_rel)
        page_html = build_page(title, body_html, headings, src_rel, rendered_at, all_rel_posix)
        out_path.write_text(page_html, encoding="utf-8")

    index_path = OUT_ROOT / "index.html"
    index_path.write_text(
        """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta http-equiv="refresh" content="0; url=docs/architecture_rationale_4t_20t.html"/>
  <title>Edge-AI NPU 设计文档站</title>
</head>
<body>
  <p>正在跳转到 <a href="docs/architecture_rationale_4t_20t.html">1. 顶层架构设计（4T/20T 与竞品对标）</a>...</p>
</body>
</html>
""",
        encoding="utf-8",
    )
    return len(md_files), OUT_ROOT / "docs" / "architecture_rationale_4t_20t.html"


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Markdown design docs to HTML.")
    parser.add_argument("--open", action="store_true", help="Open master doc in default browser.")
    args = parser.parse_args()

    count, master_html = render_all()
    print(f"Rendered {count} Markdown docs -> {OUT_ROOT}")
    print(f"Master Entry: {master_html}")

    if args.open and sys.platform == "darwin":
        subprocess.run(["open", str(master_html)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
