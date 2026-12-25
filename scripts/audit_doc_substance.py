#!/usr/bin/env python3
"""Deterministic substance & anti-skeleton checker for NPU L1/L2/L3 design documents.

Catches shallow 'skeleton/summary' drafts before human review by reporting LLM-actionable
structural diagnostics:
1. H2/H3 leaf sections that contain < 2 substantive prose sentences alongside a table,
   or < 2 prose sentences total (one-liner + table/link dumps).
2. Unexplained internal developer slang anywhere in user-facing CLI/SDK sections or code comments
   (e.g. '极简对拍', '对拍编译').
3. Missing '--help' discovery example in docs with dedicated CLI/SDK usage sections.
4. Vague data-guessing phrases ('未单独采样', '可能来自', '大概是').
5. (opt-in `--readability`, npu-design-doc v3.8 §二.7) over-dense prose: over-long paragraphs,
   identifier-saturated paragraphs, >=3 inline formulas per paragraph, hype wording, and a contract
   card placed before the first chapter. Reported as [READ] notes; blocking only with `--strict-readability`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+)$")
_TABLE_CAPTION_RE = re.compile(r"^\*\*表\s+[0-9A-Za-z]+[-–—.][0-9A-Za-z]+")
_FIG_CAPTION_RE = re.compile(r"^\*\*图\s+[0-9A-Za-z]+[-–—.][0-9A-Za-z]+")
_VAGUE_GUESS_RE = re.compile(r"未单独采样|可能来自|大概是")
_INTERNAL_SLANG_IN_CLI_RE = re.compile(r"极简对拍|对拍编译|内部对拍")


def _count_prose_sentences(lines: list[str]) -> int:
    """Count substantive prose sentences/bullets (excluding headings, table rows, captions, and code fences)."""
    in_code = False
    prose_chunks: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s:
            continue
        if s.startswith(("|", "![", "---", "<a ")):
            continue
        if _TABLE_CAPTION_RE.match(s) or _FIG_CAPTION_RE.match(s):
            continue
        prose_chunks.append(s)
    joined = "\n".join(prose_chunks)
    if not joined:
        return 0
    parts = [p.strip() for p in re.split(r"[。！？；.!?;]+|\n+[-*0-9.]+\s+", joined) if len(p.strip()) >= 12]
    return max(len(parts), 1 if len(joined) >= 45 else 0)


_HYPE_RE = re.compile(r"惨遭|致命|暴跌|暴涨|飙至|平白|100% 永不|永不 OOM|！|台账|对拍")
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$([^$\n]+)\$(?!\$)")
_MATH_OP_RE = re.compile(
    r"[=<>+\-*/]|\\(?:cdot|times|lceil|lfloor|oplus|ge|le|ne|ll|gg|mid|cap|in|frac)\b"
)
_BACKTICK_RE = re.compile(r"`[^`\n]+`")
_CH1_H2_RE = re.compile(r"^##\s+1\b")
READ_MAX_PARA_CHARS = 600
READ_MAX_TICKS_PER_100 = 6.0
READ_MAX_INLINE_MATH = 3


def audit_readability(path: Path) -> list[str]:
    """Return readability notes (v3.8 §二.7): density, inline-formula stacking, hype, card placement."""
    rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    notes: list[str] = []
    in_code = False
    para: list[tuple[int, str]] = []
    first_h2 = None

    def flush() -> None:
        if not para:
            return
        start = para[0][0]
        text = " ".join(s for _, s in para)
        n = len(text)
        if n > READ_MAX_PARA_CHARS:
            notes.append(f"{rel}:{start}: paragraph/list item is {n} chars (> {READ_MAX_PARA_CHARS}); split to one idea per paragraph.")
        ticks = len(_BACKTICK_RE.findall(text))
        if n >= 200 and ticks * 100.0 / n > READ_MAX_TICKS_PER_100:
            notes.append(f"{rel}:{start}: {ticks} code identifiers in {n} chars; use plain-language names, keep only public contract names.")
        maths = sum(1 for m in _INLINE_MATH_RE.finditer(text) if _MATH_OP_RE.search(m.group(1)))
        if maths >= READ_MAX_INLINE_MATH:
            notes.append(f"{rel}:{start}: {maths} inline formulas in one paragraph; move to display blocks and explain symbols.")
        para.clear()

    for idx, ln in enumerate(lines, start=1):
        s = ln.strip()
        if s.startswith("```"):
            flush()
            in_code = not in_code
            continue
        if in_code:
            continue
        if first_h2 is None and _CH1_H2_RE.match(s):
            first_h2 = idx
        if not s or s.startswith(("#", "|", "![", "---", "$$")) or _TABLE_CAPTION_RE.match(s) or _FIG_CAPTION_RE.match(s):
            flush()
            continue
        if re.match(r"^([-*]|\d+\.)\s+", s):
            flush()
        para.append((idx, s))
        hype_target = _BACKTICK_RE.sub("", s)
        m = _HYPE_RE.search(hype_target)
        if m:
            notes.append(f"{rel}:{idx}: emotive/hype wording '{m.group(0)}'; state the quantified result instead.")
    flush()

    for idx, ln in enumerate(lines, start=1):
        if "模块契约速查卡" in ln and first_h2 is not None and idx < first_h2:
            notes.append(f"{rel}:{idx}: contract card precedes chapter 1; move it to Appendix A (v3.8 表 1-1).")
            break
    return notes


def audit_doc(path: Path) -> tuple[list[str], list[str]]:
    """Return (hard_failures, warnings) for a single Markdown design document."""
    failures: list[str] = []
    warnings: list[str] = []
    rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    # 1. Vague guessing / unsampled placeholders (outside code fences)
    in_code = False
    for idx, ln in enumerate(lines, start=1):
        if ln.strip().startswith("```"):
            in_code = not in_code
            continue
        if not in_code:
            m = _VAGUE_GUESS_RE.search(ln)
            if m:
                failures.append(
                    f"{rel}:{idx}: vague/unsampled data phrase '{m.group(0)}' detected. "
                    "Measure the exact artifact or state '公开资料未披露' / '待 G2-Board 实板采样'."
                )
        # Check internal slang even inside bash comments!
        m_slang = _INTERNAL_SLANG_IN_CLI_RE.search(ln)
        if m_slang:
            failures.append(
                f"{rel}:{idx}: internal developer slang '{m_slang.group(0)}' leaked into prose/comments. "
                "Rewrite from a zero-background external user perspective."
            )

    # 2. Parse H2/H3 sections for leaf prose substance & CLI hygiene
    headings: list[tuple[int, int, str]] = []
    in_code = False
    for idx, ln in enumerate(lines):
        if ln.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = _HEADING_RE.match(ln.strip())
        if m:
            headings.append((idx, len(m.group(1)), m.group(2).strip()))

    has_cli_guide_heading = False
    for h_i, (start_idx, level, title) in enumerate(headings):
        end_idx = headings[h_i + 1][0] if (h_i + 1) < len(headings) else len(lines)
        if any(k in title.upper() for k in ("CLI", "命令行", "使用参考", "使用指南", "上板手册")):
            has_cli_guide_heading = True
        # Skip parent H2 that immediately delegates to H3 subsections
        if level == 2 and (h_i + 1) < len(headings) and headings[h_i + 1][1] == 3:
            if (headings[h_i + 1][0] - start_idx) <= 8:
                continue
        if "模块契约速查卡" in title or "导航" in title:
            continue
        body = lines[start_idx + 1 : end_idx]
        sent_cnt = _count_prose_sentences(body)
        has_table = any(ln.strip().startswith("|") for ln in body)
        if has_table and sent_cnt < 2:
            failures.append(
                f"{rel}:{start_idx + 1}: section '{title}' is a table-only skeleton ({sent_cnt} prose sentence). "
                "Add >=2 substantive prose sentences explaining what each entity/column represents, why this boundary exists, and a concrete example."
            )
        elif sent_cnt < 2:
            warnings.append(
                f"{rel}:{start_idx + 1}: section '{title}' is very thin ({sent_cnt} prose sentence). "
                "Expand mechanism, trade-off, or concrete example."
            )

    if has_cli_guide_heading and "--help" not in text:
        failures.append(
            f"{rel}: contains a dedicated CLI/user guide section but omits '--help' discovery example for first-time external users."
        )

    # 3. End-to-end walkthrough sections must pair prose with at least one visual diagram (SVG/image or Mermaid)
    for h_i, (start_idx, level, title) in enumerate(headings):
        if "端到端" in title and any(k in title for k in ("走查", "示例", "实例")):
            # Collect lines up to the next heading of <= level (so H4 sub-steps inside H3 are included)
            end_idx = len(lines)
            for nxt_start, nxt_lvl, _ in headings[h_i + 1 :]:
                if nxt_lvl <= level:
                    end_idx = nxt_start
                    break
            sec_text = "\n".join(lines[start_idx + 1 : end_idx])
            if "![" not in sec_text and "```mermaid" not in sec_text:
                failures.append(
                    f"{rel}:{start_idx + 1}: end-to-end walkthrough section '{title}' is text-only. "
                    "Include at least one visual diagram (SVG figure or Mermaid) illustrating tiling/residency/timeline transformations."
                )

    # 4. L1/L2 overall architecture/subsystem docs must articulate overall testing dimensions before any TC-* unit table
    is_l1_l2 = (
        rel.startswith("docs/")
        and rel not in {"docs/project_plan.md", "docs/engineering_ledger.md", "docs/glossary.md", "docs/README.md"}
    ) or rel in {
        "arch/specs/npu_isa_v1.md",
        "rtl/docs/p1_mas_pinlist.md",
        "sw/compiler/docs/3.2_compiler_overview_lld.md",
    }
    if is_l1_l2:
        for h_i, (start_idx, level, title) in enumerate(headings):
            if level == 2 and any(k in title for k in ("验证", "测试")):
                end_idx = len(lines)
                for nxt_start, nxt_lvl, _ in headings[h_i + 1 :]:
                    if nxt_lvl <= 2:
                        end_idx = nxt_start
                        break
                verif_text = "\n".join(lines[start_idx : end_idx])
                if "`TC-" in verif_text and not any(k in verif_text for k in ("测试维度", "验证维度", "测试版图")):
                    failures.append(
                        f"{rel}:{start_idx + 1}: L1/L2 overall verification section '{title}' lists unit-level TC-* rows "
                        "without articulating overall architectural testing dimensions ('测试维度' / '验证维度')."
                    )

    return failures, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit NPU design docs for anti-skeleton substance.")
    parser.add_argument("paths", nargs="+", help="Markdown design document path(s) to audit.")
    parser.add_argument("--strict-warnings", action="store_true", help="Treat thin-section warnings as failures.")
    parser.add_argument("--readability", action="store_true", help="Also report v3.8 readability notes (non-blocking).")
    parser.add_argument("--strict-readability", action="store_true", help="Treat readability notes as failures.")
    args = parser.parse_args()

    all_failures: list[str] = []
    all_warnings: list[str] = []
    all_read: list[str] = []
    for raw in args.paths:
        p = (ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
        if not p.is_file():
            all_failures.append(f"Missing target file: {raw}")
            continue
        f, w = audit_doc(p)
        all_failures.extend(f)
        all_warnings.extend(w)
        if args.readability or args.strict_readability:
            all_read.extend(audit_readability(p))

    for r in all_read:
        print(f"[READ] {r}")
    if args.strict_readability and all_read:
        all_failures.append(f"{len(all_read)} readability note(s) under --strict-readability.")
    for w in all_warnings:
        print(f"[WARN] {w}")
    for f in all_failures:
        print(f"[FAIL] {f}")

    if all_failures or (args.strict_warnings and all_warnings):
        print(
            f"FAIL doc substance audit: {len(all_failures)} failure(s), {len(all_warnings)} warning(s)."
        )
        return 1
    print(f"PASS doc substance audit ({len(args.paths)} file(s), {len(all_warnings)} warning(s), {len(all_read)} readability note(s)).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
