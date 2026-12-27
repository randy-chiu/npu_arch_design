#!/usr/bin/env python3
"""Check that architecture/RTL/compiler/PPA edits carry owning design, LLD, and verification updates."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

# Single Source of Truth (SSOT) for L1/L2 Master & Subsystem Design Ownership:
# ALL L1 domain masters and L2 subsystem overviews/cross-module interfaces belong exclusively to domain architects/leads.
L1_L2_ARCHITECT_OWNERS: dict[str, tuple[str, ...]] = {
    "docs/architecture_rationale_4t_20t.md": ("1.2",),
    "docs/microarchitecture_core_detail.md": ("1.2",),
    "docs/chip_parameterized_spec.md": ("1.2",),
    "arch/specs/npu_isa_v1.md": ("1.2",),
    "docs/algo_to_arch_optimization.md": ("1.1",),
    "docs/chip_design_master.md": ("2.2",),
    "rtl/docs/p1_mas_pinlist.md": ("2.2",),
    "docs/fpga_bringup.md": ("2.3",),
    "docs/software_design_master.md": ("1.3",),
    "sw/compiler/docs/3.2_compiler_overview_lld.md": ("1.3",),
    "docs/test_design_master.md": ("4.1",),
}

# Seat-level directory allowlists for automated Worktree boundary enforcement (G1)
# 0.1 PM is strictly restricted to governance, planning, ledger, index, glossary, shared top-level SVG assets, and scripts.
SEAT_ALLOWLISTS: dict[str, tuple[str, ...]] = {
    "0.1": ("AGENTS.md", "README.md", "README_EN.md", "LICENSE", ".github/", "agents/", ".agents/",
            "docs/project_plan.md", "docs/engineering_ledger.md", "docs/README.md", "docs/glossary.md",
            "docs/arch_evolution/README.md", "docs/assets/", "scripts/"),
    "1.1": ("docs/algo_to_arch_optimization.md", "docs/arch_evolution/", "docs/assets/"),
    "1.2": ("arch/", "docs/architecture_rationale_4t_20t.md", "docs/microarchitecture_core_detail.md",
            "docs/chip_parameterized_spec.md", "docs/arch_evolution/", "rtl/include/", "docs/assets/"),
    "1.3": ("sw/compiler/ir/", "sw/common/", "sw/runtime/include/",
            "docs/software_design_master.md", "sw/compiler/docs/3.2_compiler_overview_lld.md", "docs/arch_evolution/", "docs/assets/"),
    "1.4": ("verif/ca_model/", "sw/common/", "ppa/", "docs/arch_evolution/", "docs/assets/"),
    "2.1": ("rtl/global_csu/", "rtl/core_frontend/", "rtl/tma/", "rtl/l1_xbar/", "rtl/mxu/", "rtl/ppu/",
            "rtl/vector/", "rtl/common/", "rtl/docs/2.1a_", "rtl/docs/2.1b_", "rtl/docs/2.1c_", "docs/assets/uarch_"),
    "2.1a": ("rtl/global_csu/", "rtl/core_frontend/", "rtl/common/", "rtl/docs/2.1a_", "docs/assets/uarch_"),
    "2.1b": ("rtl/tma/", "rtl/l1_xbar/", "rtl/common/", "rtl/docs/2.1b_", "docs/assets/uarch_"),
    "2.1c": ("rtl/mxu/", "rtl/ppu/", "rtl/vector/", "rtl/common/", "rtl/docs/2.1c_", "docs/assets/uarch_"),
    "2.2": ("rtl/soc_top/", "rtl/common/", "rtl/docs/2.2_", "rtl/docs/p1_mas_pinlist.md", "docs/chip_design_master.md", "ppa/", "docs/assets/"),
    "2.3": ("fpga/", "docs/fpga_bringup.md", "docs/assets/"),
    "3.1": ("sw/kernels/", "docs/assets/"),
    "3.2": ("sw/compiler/frontend/", "sw/compiler/midend/", "sw/compiler/backend/", "sw/compiler/isa_spec.py",
            "sw/compiler/cli.py", "sw/compiler/docs/3.2a_", "sw/compiler/docs/3.2b_", "sw/compiler/docs/3.2c_",
            "sw/compiler/test_", "sw/compiler/tests/", "docs/assets/"),
    "3.2a": ("sw/compiler/frontend/", "sw/compiler/midend/", "sw/compiler/docs/3.2a_",
             "sw/compiler/test_", "sw/compiler/tests/", "docs/assets/"),
    "3.2b": ("sw/compiler/backend/", "sw/compiler/docs/3.2b_",
             "sw/compiler/test_", "sw/compiler/tests/", "docs/assets/"),
    "3.2c": ("sw/compiler/backend/", "sw/compiler/isa_spec.py", "sw/compiler/cli.py",
             "sw/compiler/docs/3.2c_", "sw/compiler/test_", "sw/compiler/tests/", "docs/assets/"),
    "3.3": ("sw/runtime/core/", "sw/runtime/hal/", "sw/runtime/tools/", "sw/runtime/tests/",
            "sw/runtime/docs/", "sw/runtime/Makefile", "docs/assets/"),
    "4.1": ("verif/pv_model/", "verif/ut/", "verif/core_isg/", "verif/docs/4.1_",
            "docs/test_design_master.md", "sw/runtime/hal/npu_sim_bridge", "docs/assets/"),
    "4.2": ("verif/kernel_qa/", "verif/docs/4.2_", "scripts/eval_kernel.py", "docs/assets/"),
    "4.3": ("verif/compiler_qa/", "verif/docs/4.3_", "docs/assets/"),
    "4.4": ("verif/e2e/", "verif/docs/4.4_", "docs/assets/"),
    "5.1": (),  # Strictly read-only
}

# Cross-team frozen contract files that trigger Table 2-1 sync warning (G2)
FROZEN_CONTRACT_FILES: tuple[str, ...] = (
    "arch/configs/npu_isa_v1.jsonc",
    "arch/configs/npu_sku_params.jsonc",
    "rtl/common/npu_p1_pkg.sv",
    "rtl/docs/p1_mas_pinlist.md",
    "sw/compiler/ir/graph_ir.py",
    "sw/compiler/ir/schedule_ir.py",
    "sw/compiler/ir/op_contract.py",
    "sw/compiler/ir/npub_format.py",
    "sw/runtime/include/npu_hal.h",
    "sw/runtime/core/npub_loader.h",
    "sw/runtime/hal/npu_sim_bridge.h",
)


def diff_files_against(base_ref: str | None) -> set[str]:
    outputs: list[str] = []
    if base_ref:
        committed = subprocess.run(
            ["git", "diff", "--name-only", f"{base_ref}...HEAD", "--"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        outputs.append(committed.stdout)
    working = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    outputs.append(working.stdout)
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    outputs.append(untracked.stdout)
    raw = {
        line.strip()
        for chunk in outputs
        for line in chunk.splitlines()
        if line.strip()
    }
    return {
        p for p in raw
        if not p.startswith("archive/") and not p.endswith(".gitkeep")
    }


def check_seat_boundary_and_contracts(
    seat: str | None,
    base_ref: str | None,
    allow_contract: bool,
    reviewer_readonly: bool,
    errors: list[str],
) -> None:
    if reviewer_readonly:
        touched = diff_files_against(base_ref)
        for path in sorted(touched):
            errors.append(
                f"Reviewer Read-Only Gate (--reviewer): peer/red-team reviewer session must NOT modify '{path}'. "
                "Return defect list to the owning seat for rework."
            )
        return
    if not seat:
        return
    if seat not in SEAT_ALLOWLISTS:
        errors.append(f"Seat Boundary Gate: unknown seat '{seat}'. Valid seats: {', '.join(sorted(SEAT_ALLOWLISTS))}")
        return
    touched = diff_files_against(base_ref)
    allow = SEAT_ALLOWLISTS[seat]
    for path in sorted(touched):
        if path.startswith("archive/v0_legacy/"):
            errors.append(f"Seat Boundary Gate ({seat}): forbidden edit to '{path}'.")
            continue
        if not allow:
            errors.append(f"Seat Boundary Gate ({seat} read-only): must NOT modify '{path}'.")
            continue
        if path in L1_L2_ARCHITECT_OWNERS and seat not in L1_L2_ARCHITECT_OWNERS[path]:
            owners = ", ".join(L1_L2_ARCHITECT_OWNERS[path])
            errors.append(
                f"L1/L2 Architect Ownership Gate ({seat}): overall design doc '{path}' is exclusively owned by architect seat(s) [{owners}]."
            )
            continue
        if (path.startswith("sw/compiler/ir/") or path.startswith("sw/runtime/include/")) and seat != "1.3":
            errors.append(
                f"Frozen Schema Ownership Gate ({seat}): '{path}' is exclusively owned by software architect seat '1.3'."
            )
            continue
        if not any(path == a or path.startswith(a) for a in allow):
            errors.append(
                f"Seat Boundary Gate ({seat}): out-of-scope modification '{path}' (allowed prefixes: {', '.join(allow)})."
            )
    contract_hits = [
        p for p in sorted(touched)
        if p in FROZEN_CONTRACT_FILES and not _is_header_comment_only_diff(p, base_ref)
    ]
    if contract_hits:
        msg = (
            f"CONTRACT_TOUCHED ({seat}): modified frozen cross-team contract(s): {', '.join(contract_hits)}. "
            "Verify docs/project_plan.md Table 2-1 downstream sync before merging."
        )
        if allow_contract:
            print(f"WARN {msg}")
        else:
            errors.append(msg + " Pass --allow-contract-sync after PM confirms Table 2-1 sync.")


def changed_files() -> set[str]:
    tracked = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    raw = {
        line.strip()
        for line in (tracked.stdout + untracked.stdout).splitlines()
        if line.strip()
    }
    return {
        p for p in raw
        if not p.startswith("archive/") and not p.endswith(".gitkeep")
    }


def has_prefix(files: set[str], prefixes: tuple[str, ...]) -> bool:
    return any(path.startswith(prefixes) for path in files)


def is_lld_doc_name(name: str) -> bool:
    low = name.lower()
    if low.endswith("_lld.md"):
        return True
    stem = low[:-3] if low.endswith(".md") else low
    return bool(re.search(r"(^|_)mas($|_)", stem))


def has_lld_doc(dir_path: Path) -> bool:
    if not dir_path.exists():
        return False
    return any(p.is_file() and is_lld_doc_name(p.name) for p in dir_path.rglob("*.md"))


def all_active_lld_docs() -> list[str]:
    docs: list[str] = []
    for p in sorted(ROOT.rglob("*.md")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(("archive/", "build/", ".git/")):
            continue
        if is_lld_doc_name(p.name):
            docs.append(rel)
    return docs


def owning_master_doc_for_lld(rel: str) -> str:
    if rel.startswith("rtl/"):
        return "docs/chip_design_master.md"
    if rel.startswith("fpga/"):
        return "docs/fpga_bringup.md"
    if rel.startswith("sw/"):
        return "docs/software_design_master.md"
    if rel.startswith("verif/ca_model/"):
        return "docs/architecture_rationale_4t_20t.md"
    if rel.startswith("verif/"):
        return "docs/test_design_master.md"
    return "docs/README.md"


def check_master_index_coverage(errors: list[str]) -> None:
    cache: dict[str, str] = {}
    readme_path = ROOT / "docs" / "README.md"
    readme_text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    for rel in all_active_lld_docs():
        master_rel = owning_master_doc_for_lld(rel)
        if master_rel not in cache:
            mp = ROOT / master_rel
            if not mp.exists():
                errors.append(f"Owning master doc '{master_rel}' is missing.")
                cache[master_rel] = ""
            else:
                cache[master_rel] = mp.read_text(encoding="utf-8")
        master_text = cache[master_rel]
        short_rel = rel[len("docs/"):] if rel.startswith("docs/") else rel
        if rel not in master_text and short_rel not in master_text:
            errors.append(
                f"Master Index Gate (AGENTS.md Rule 6): LLD/MAS doc '{rel}' is NOT linked in its owning master doc '{master_rel}'."
            )
        if readme_text and rel not in readme_text and short_rel not in readme_text:
            errors.append(
                f"Master Index Gate (AGENTS.md Rule 6): LLD/MAS doc '{rel}' is NOT registered in 'docs/README.md'."
            )


def _is_frozen_schema_block(code_lines: list[str]) -> bool:
    """Return True if a code fence is a compact frozen interface/schema declaration (exempt under npu-design-doc v3.0)."""
    non_empty = [ln.strip() for ln in code_lines if ln.strip() and not ln.strip().startswith(("#", "//", "/*", "*"))]
    if not non_empty:
        return True
    schema_markers = ("@dataclass", "Protocol", "typedef struct", "struct ", "enum ", "class ", "def ")
    has_schema_hdr = any(any(m in ln for m in schema_markers) for ln in non_empty[:5])
    impl_markers = ("for ", "while ", "if ", "elif ", "else:", "return ", "raise ", "always_ff", "always_comb")
    has_impl_body = any(ln.startswith(impl_markers) for ln in non_empty)
    return has_schema_hdr and not has_impl_body


def check_human_first_lld_quality(targets: set[str], errors: list[str]) -> None:
    """Enforce npu-design-doc v3.0 Anti-Implementation-Dump (exempting frozen Schema blocks), tone, and strict (M, K, N) notation."""
    code_fence_langs = {"python", "py", "c", "cpp", "c++", "sv", "systemverilog", "verilog"}
    forbidden_words = ("初学者", "零基础", "小白", "必背")
    bad_mnk_re = re.compile(r"\(\s*M\s*,\s*N\s*,\s*K\s*\)|M\s*[×x]\s*N\s*[×x]\s*K")
    for rel in sorted(targets):
        p = ROOT / rel
        if not p.is_file() or not is_lld_doc_name(p.name):
            continue
        full_text = p.read_text(encoding="utf-8")
        lines = full_text.splitlines()
        in_code = False
        cur_lang = ""
        cur_block: list[str] = []
        total_impl_code_lines = 0
        max_impl_block_lines = 0
        boilerplate_hits: list[str] = []
        non_empty_lines = sum(1 for ln in lines if ln.strip())

        for bw in forbidden_words:
            if bw in full_text:
                errors.append(
                    f"Tone Gate (AGENTS.md Rule 2): '{rel}' contains forbidden condescending term {bw!r}."
                )
        if "Core-Local Issue" in full_text or "Core Local Issue" in full_text:
            errors.append(
                f"Naming Gate (npu-design-doc v3.0): '{rel}' uses verbose 'Core-Local Issue'; unify to concise 'Core Frontend'."
            )
        m_mnk = bad_mnk_re.search(full_text)
        if m_mnk:
            errors.append(
                f"Dimension Order Gate (AGENTS.md Rule 2): '{rel}' mixes forbidden '{m_mnk.group(0)}' ordering (must use (M, K, N))."
            )

        for ln in lines:
            stripped = ln.strip()
            if stripped.startswith("```"):
                if not in_code:
                    cur_lang = stripped[3:].strip().lower()
                    in_code = True
                    cur_block = []
                else:
                    if cur_lang in code_fence_langs:
                        if not _is_frozen_schema_block(cur_block):
                            max_impl_block_lines = max(max_impl_block_lines, len(cur_block))
                            total_impl_code_lines += len(cur_block)
                    in_code = False
                    cur_lang = ""
                    cur_block = []
                continue
            if in_code and cur_lang in code_fence_langs:
                cur_block.append(ln)
                if stripped.startswith(("#ifndef ", "#include <", "from __future__ import")):
                    boilerplate_hits.append(stripped)

        if max_impl_block_lines > 30:
            errors.append(
                f"Anti-Implementation-Dump Gate (npu-design-doc v3.0): '{rel}' has a {max_impl_block_lines}-line non-schema implementation code block (>30 lines). "
                "Keep compact frozen interface schemas only; replace implementation bodies with formulas, FSMs, or concise pseudocode."
            )
        if non_empty_lines > 0 and (total_impl_code_lines / non_empty_lines) > 0.15:
            pct = 100.0 * total_impl_code_lines / non_empty_lines
            errors.append(
                f"Anti-Implementation-Dump Gate (npu-design-doc v3.0): '{rel}' non-schema code ratio is {pct:.1f}% (>15% max)."
            )
        if boilerplate_hits:
            errors.append(
                f"Anti-Implementation-Dump Gate (npu-design-doc v3.0): '{rel}' embeds raw source boilerplate ({boilerplate_hits[0]!r})."
            )


_MERMAID_CAPTION_RE = re.compile(
    r"^(?:<p[^>]*>\s*)?(?:<strong>|\*\*|\*)?图\s*[0-9A-Za-z]+[-–—.][0-9A-Za-z]+\s*[：:.\s]"
)


_SVG_IMG_RE = re.compile(r"^!\[([^\]]*)\]\([^)]+\.svg\)\s*$")
_TABLE_CAPTION_RE = re.compile(
    r"^(?:<p[^>]*>\s*)?(?:<strong>|\*\*|\*)?表\s*[0-9A-Za-z]+[-–—.][0-9A-Za-z]+(?:\s*[（(][^）)]+[）)])?\s*[：:.\s]"
)
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*\|")


def is_master_doc_path(rel: str) -> bool:
    """Return True for top-level design docs under docs/*.md (excluding pure index/glossary files)."""
    p = Path(rel)
    return (
        len(p.parts) == 2
        and p.parts[0] == "docs"
        and p.suffix == ".md"
        and p.name not in {"README.md", "glossary.md"}
    )


def check_table_caption_gate(modified_files: set[str], errors: list[str]) -> None:
    """Enforce npu-design-doc v2.1: every Markdown pipe table in changed LLD & docs/*.md files must have a '**表 X-Y：...**' caption directly above."""
    for rel in sorted(modified_files):
        p = ROOT / rel
        if not p.is_file():
            continue
        if not (is_lld_doc_name(p.name) or is_master_doc_path(rel)):
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        in_code = False
        for i, ln in enumerate(lines):
            if ln.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            if _TABLE_SEP_RE.match(ln) and i > 0 and "|" in lines[i - 1]:
                # Avoid false match on horizontal rules or non-table lines
                header_ln = lines[i - 1].strip()
                if not header_ln or header_ln.startswith(">"):
                    continue
                j = i - 2
                while j >= 0 and not lines[j].strip():
                    j -= 1
                prev = lines[j].strip() if j >= 0 else ""
                if not _TABLE_CAPTION_RE.match(prev):
                    errors.append(
                        f"Table Caption Gate (npu-design-doc v2.1): '{rel}:{i}' Markdown table is missing "
                        "a '**表 X-Y：...**' caption immediately above it."
                    )


def check_mermaid_visual_gates(targets: set[str], errors: list[str]) -> None:
    """Enforce npu-design-doc v2.1: centered '图 X-Y：...' captions on Mermaid & SVG figures, Mermaid 11 syntax, & crisp <=2-line/<=48-char flowchart boxes."""
    for rel in sorted(targets):
        p = ROOT / rel
        if not p.is_file() or not (is_lld_doc_name(p.name) or is_master_doc_path(rel)):
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        n = len(lines)
        i = 0
        while i < n:
            s = lines[i].strip()
            m_svg = _SVG_IMG_RE.match(s)
            if m_svg:
                svg_ln = i + 1
                alt_txt = m_svg.group(1).strip()
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                nxt = lines[j].strip() if j < n else ""
                if not (_MERMAID_CAPTION_RE.match(alt_txt) or _MERMAID_CAPTION_RE.match(nxt)):
                    errors.append(
                        f"SVG Caption Gate (npu-design-doc v2.1): '{rel}:{svg_ln}' SVG figure is missing "
                        "a '图 X-Y：...' caption (either in alt text or '**图 X-Y：...**' immediately below)."
                    )
                i += 1
                continue
            if s == "```mermaid":
                start_ln = i + 1
                m_lines: list[str] = []
                i += 1
                while i < n and not lines[i].strip().startswith("```"):
                    m_lines.append(lines[i])
                    i += 1
                end_ln = i + 1
                if i < n:
                    i += 1
                # Centered figure caption immediately below closing fence
                j = i
                while j < n and not lines[j].strip():
                    j += 1
                nxt = lines[j].strip() if j < n else ""
                if not _MERMAID_CAPTION_RE.match(nxt):
                    errors.append(
                        f"Figure Caption Gate (npu-design-doc v2.0): '{rel}:{end_ln}' Mermaid diagram is missing "
                        "a '**图 X-Y：...**' caption immediately below it."
                    )
                first_stmt = next((ml.strip() for ml in m_lines if ml.strip() and not ml.strip().startswith("%%")), "")
                # Mermaid 11 syntax guard (bare ';' in sequence/state diagrams & quoted par/and/loop/alt/else)
                if first_stmt.startswith(("sequenceDiagram", "stateDiagram")):
                    for off, ml in enumerate(m_lines, start=1):
                        ms = ml.strip()
                        if not ms or ms.startswith("%%"):
                            continue
                        if ";" in ms:
                            errors.append(
                                f"Mermaid 11 Syntax Gate (npu-design-doc v2.0): '{rel}:{start_ln + off}' contains bare ';' "
                                f"inside {first_stmt.split()[0]} ({ms!r}), which triggers Mermaid 11 parse error; replace ';' with ',' or '·'."
                            )
                        if first_stmt.startswith("sequenceDiagram") and re.match(
                            r'^(par|and|loop|alt|else|opt)\s+"', ms
                        ):
                            errors.append(
                                f"Mermaid 11 Syntax Gate (npu-design-doc v2.0): '{rel}:{start_ln + off}' quotes block header "
                                f"({ms!r}); omit quotes around par/and/loop/alt/else/opt titles in Mermaid 11."
                            )
                # Crisp flowchart box limits (<= 2 lines, <= 48 chars)
                if first_stmt.startswith(("flowchart", "graph")):
                    for off, ml in enumerate(m_lines, start=1):
                        ms = ml.strip()
                        if not ms or ms.startswith(("%%", "style ", "classDef ", "class ", "linkStyle ", "direction ")):
                            continue
                        if ms.startswith("subgraph "):
                            sg_m = re.search(r'\["([^"]+)"\]', ms)
                            if sg_m:
                                sg_lbl = sg_m.group(1)
                                if "\\n" in sg_lbl or "<br" in sg_lbl.lower() or len(sg_lbl) > 48:
                                    errors.append(
                                        f"Crisp Flowchart Gate (npu-design-doc v2.0): '{rel}:{start_ln + off}' "
                                        f"subgraph title {sg_lbl!r} is multi-line or >48 chars; keep subgraph titles 1 concise line."
                                    )
                            continue
                        # Strip edge labels |...| before matching node labels
                        no_edge = re.sub(r'\|"[^"]*"\|', "", ms)
                        no_edge = re.sub(r"\|[^|]*\|", "", no_edge)
                        labels = [m.group(1) for m in re.finditer(r'[\[\(\{]"([^"]+)"[\]\)\}]', no_edge)]
                        if not labels:
                            labels = [m.group(1) for m in re.finditer(r"\b[A-Za-z0-9_]+\[([^\"\]\[]+)\]", no_edge)]
                        for lbl in labels:
                            parts = [pt.strip() for pt in re.split(r"\\n|<br\s*/?>", lbl, flags=re.I) if pt.strip()]
                            char_len = sum(len(pt) for pt in parts)
                            if len(parts) > 2 or char_len > 48:
                                errors.append(
                                    f"Crisp Flowchart Gate (npu-design-doc v2.0): '{rel}:{start_ln + off}' "
                                    f"flowchart box {lbl!r} has {len(parts)} lines / {char_len} chars (max 2 lines & <=48 chars). "
                                    "Keep only core step/artifact inside boxes and move explanations below the caption."
                                )
                continue
            i += 1


def check_rendered_html_integrity(errors: list[str]) -> None:
    """Ensure rendered HTML pages do not contain unparsed Markdown tables or HTML tag pollution inside Mermaid blocks."""
    html_root = ROOT / "build" / "docs_html"
    if not html_root.exists():
        return
    unparsed_table_re = re.compile(r"<p>\s*\|[^\n<]*\|\s*:?-+")
    mermaid_block_re = re.compile(r'<div class="mermaid">(.*?)</div>', re.S)
    for hp in sorted(html_root.rglob("*.html")):
        txt = hp.read_text(encoding="utf-8", errors="ignore")
        rel = hp.relative_to(ROOT).as_posix()
        if unparsed_table_re.search(txt):
            errors.append(
                f"HTML Render Gate: '{rel}' contains an unparsed Markdown pipe table (<p>| ... | :-...). Re-run scripts/render_docs_html.py and check table syntax."
            )
        for m in mermaid_block_re.finditer(txt):
            mbody = m.group(1)
            if "<a " in mbody or "</a>" in mbody or "<span" in mbody:
                errors.append(
                    f"HTML Mermaid Gate: '{rel}' has injected HTML tags inside <div class=\"mermaid\"> (breaks Mermaid parser)."
                )
                break


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def check_anti_patching_gate(modified_files: set[str], errors: list[str]) -> None:
    """Enforce npu-design-doc v2.0: ban bolted-on '物理直觉导读 / 大白话定位' patch callouts in rewritten LLDs."""
    banned_patch_re = re.compile(r"(?:^>\s*(?:\*\*)?(?:大白话)?物理直觉导读|^(?:\*\*)?大白话定位)", re.M)
    for rel in sorted(modified_files):
        p = ROOT / rel
        if not p.is_file() or not is_lld_doc_name(p.name):
            continue
        txt = p.read_text(encoding="utf-8")
        m = banned_patch_re.search(txt)
        if m:
            errors.append(
                f"Anti-Patching Gate (npu-design-doc v2.0): '{rel}' contains bolted-on patch header {m.group(0)!r}. "
                "Rewrite the chapter structure top-down from first principles instead of pasting a callout box on top of old prose."
            )


BANNED_ENGINEERING_TERMS: tuple[str, ...] = (
    "硬顶", "核爆级", "硬账", "硬算账", "硬门禁", "硬防呆",
    "碾压", "白嫖", "榨干", "砸晕", "打爆", "死墙",
    "暴慢", "大白话", "满血", "踩爆", "一脚油门",
    "全局公理", "全局数值公理", "数值公理", "双轨周期口径", "双轨口径",
    "权威子文档路由", "权威路由", "契约测试路由", "法律接口字典",
    "冻结 Schema 字典", "Schema 字典", "算例总账", "唯一合法范式",
)
_BANNED_TERMS_RE = re.compile("|".join(re.escape(w) for w in BANNED_ENGINEERING_TERMS))


def check_terminology_gate(targets: set[str], errors: list[str]) -> None:
    """Enforce npu-design-doc v3.2: ban non-standard AI-coined, pompous governance, or exaggerated terms in docs, playbooks, and SVGs."""
    exempt_rule_defs = {
        ".agents/skills/npu-design-doc/SKILL.md",
        ".agents/skills/npu-verif-redteam-qa/SKILL.md",
    }
    for rel in sorted(targets):
        if rel in exempt_rule_defs:
            continue
        p = ROOT / rel
        if not p.is_file() or p.suffix not in {".md", ".svg"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        hits = sorted(set(_BANNED_TERMS_RE.findall(txt)))
        if hits:
            errors.append(
                f"Terminology Gate (npu-design-doc v3.2): '{rel}' contains non-standard/pompous term(s) {hits}. "
                "Replace with plain, standard chip/software engineering terminology."
            )


_META_LEAKAGE_RE = re.compile(
    r"先图后文|Rule\s*\d+|四步法|递归拆解|递归展开|物理直觉导读|核心机制导读|Human-First"
    r"|npu-design-doc|npu-sw-stack|npu-hw-rtl-physical|npu-arch-ppa-model|npu-verif-redteam-qa"
)


def check_meta_leakage_gate(targets: set[str], errors: list[str]) -> None:
    """Enforce npu-design-doc v2.2: ban leaking authoring rules, Rule numbers, or Skill names into technical design docs."""
    for rel in sorted(targets):
        p = ROOT / rel
        if not p.is_file() or p.suffix != ".md":
            continue
        if rel in {"AGENTS.md", "README.md", "docs/README.md", "docs/project_plan.md", "docs/engineering_ledger.md"}:
            continue
        if rel.startswith(("agents/", ".agents/")):
            continue
        if not (is_lld_doc_name(p.name) or is_master_doc_path(rel)):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        hits = sorted(set(_META_LEAKAGE_RE.findall(txt)))
        if hits:
            errors.append(
                f"Zero Meta-Rule Leakage Gate (npu-design-doc v2.2): '{rel}' leaks internal authoring/Skill meta-terms {hits}. "
                "Use pure engineering semantics in headings and prose."
            )


_SOURCE_TRACE_EXTS = {".sv", ".v", ".py", ".c", ".h", ".cc", ".cpp", ".hpp"}
_SOURCE_TRACE_ROOTS = ("rtl/", "sw/", "verif/", "fpga/")
_HEADER_DESIGN_DOC_RE = re.compile(r"Design-Doc\s*:\s*(.+)", re.IGNORECASE)
_HEADER_SECTIONS_RE = re.compile(r"Sections\s*:\s*(.+)", re.IGNORECASE)
_HEADER_CONTRACTS_RE = re.compile(r"Contracts\s*:\s*(.+)", re.IGNORECASE)
_SECTION_NUM_RE = re.compile(r"(?:§\s*)?(\d+(?:\.\d+)*)")


def is_governed_source_file(rel: str) -> bool:
    if not rel.startswith(_SOURCE_TRACE_ROOTS):
        return False
    if any(seg in rel for seg in ("/build/", "/obj_dir/", "/__pycache__/", "archive/")):
        return False
    p = ROOT / rel
    if not p.is_file() or p.suffix not in _SOURCE_TRACE_EXTS:
        return False
    if p.name == "__init__.py":
        lines = [
            ln.strip()
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if len(lines) <= 5:
            return False
    return True


_TRACE_COMMENT_LINE_RE = re.compile(
    r"^\s*(?:(?:#|//|\*|/\*+)\s*)?(?:Design-Doc|Sections|Contracts)\s*:",
    re.IGNORECASE,
)


def _strip_trace_header_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    for idx, ln in enumerate(lines):
        if idx < 35 and _TRACE_COMMENT_LINE_RE.match(ln):
            out.append("__TRACE_HEADER__")
        else:
            out.append(ln)
    return out


def _is_header_comment_only_diff(rel: str, base_ref: str | None = None) -> bool:
    """Return True if a governed source file differs from base_ref/HEAD strictly in top-35-line traceability comments."""
    if not is_governed_source_file(rel):
        return False
    p = ROOT / rel
    if not p.is_file():
        return False
    ref = base_ref or "HEAD"
    res = subprocess.run(
        ["git", "show", f"{ref}:{rel}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return False
    old_lines = res.stdout.splitlines()
    new_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(old_lines) != len(new_lines):
        return False
    return _strip_trace_header_lines(old_lines) == _strip_trace_header_lines(new_lines)


def all_active_source_files() -> set[str]:
    found: set[str] = set()
    for root_dir in _SOURCE_TRACE_ROOTS:
        base = ROOT / root_dir
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if is_governed_source_file(rel):
                found.add(rel)
    return found


def _doc_has_section(doc_text: str, sec_num: str) -> bool:
    pat = re.compile(
        rf"^#{{1,4}}\s+(?:§\s*)?{re.escape(sec_num)}(?:\.|\s|$|：|:|·|、|\)|）|-|–|—)",
        re.M,
    )
    return bool(pat.search(doc_text))


def check_source_header_traceability(targets: set[str], errors: list[str]) -> None:
    """Enforce AGENTS.md Rule 2: every governed source/test file must declare Design-Doc & Sections in top 35 lines."""
    doc_cache: dict[str, str] = {}
    for rel in sorted(targets):
        if not is_governed_source_file(rel):
            continue
        p = ROOT / rel
        head_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()[:35]
        head_text = "\n".join(head_lines)

        m_doc = _HEADER_DESIGN_DOC_RE.search(head_text)
        m_sec = _HEADER_SECTIONS_RE.search(head_text)
        m_con = _HEADER_CONTRACTS_RE.search(head_text)

        if not m_doc:
            errors.append(
                f"Source-Header Gate (AGENTS.md Rule 2): '{rel}' is missing 'Design-Doc: <doc_path>' in its top 35 lines."
            )
            continue
        if not m_sec:
            errors.append(
                f"Source-Header Gate (AGENTS.md Rule 2): '{rel}' is missing 'Sections: §<sec>' in its top 35 lines."
            )
            continue

        raw_docs = [t.strip().strip("`") for t in re.split(r"[,;]", m_doc.group(1)) if t.strip()]
        valid_docs: list[str] = []
        for d in raw_docs:
            d_clean = d.split()[0].strip("`").rstrip(".,;")
            dp = ROOT / d_clean
            if not d_clean.endswith(".md") or not dp.is_file():
                errors.append(
                    f"Source-Header Gate (AGENTS.md Rule 2): '{rel}' cites non-existent Design-Doc '{d_clean}'."
                )
            else:
                valid_docs.append(d_clean)
                if d_clean not in doc_cache:
                    doc_cache[d_clean] = dp.read_text(encoding="utf-8", errors="ignore")

        sec_nums = _SECTION_NUM_RE.findall(m_sec.group(1))
        if not sec_nums:
            errors.append(
                f"Source-Header Gate (AGENTS.md Rule 2): '{rel}' 'Sections:' header has no valid section numbers ({m_sec.group(1).strip()!r})."
            )
        elif valid_docs:
            for sn in sec_nums:
                if not any(_doc_has_section(doc_cache[d], sn) for d in valid_docs):
                    errors.append(
                        f"Source-Header Gate (AGENTS.md Rule 2): '{rel}' cites section '§{sn}' not found in {valid_docs}."
                    )

        if m_con:
            raw_cons = [t.strip().strip("`") for t in re.split(r"[,;]", m_con.group(1)) if t.strip()]
            for c in raw_cons:
                c_clean = c.split()[0].strip("`").rstrip(".,;")
                if c_clean.lower() in {"none", "n/a", "无"}:
                    continue
                if not (ROOT / c_clean).is_file():
                    errors.append(
                        f"Source-Header Gate (AGENTS.md Rule 2): '{rel}' cites non-existent Contract '{c_clean}'."
                    )


def find_sources_citing_docs(doc_paths: set[str]) -> dict[str, list[tuple[str, str]]]:
    """Return {doc_rel: [(source_rel, sections_str), ...]} for all active governed source files citing doc_paths."""
    if not doc_paths:
        return {}
    impact: dict[str, list[tuple[str, str]]] = {d: [] for d in sorted(doc_paths)}
    for rel in sorted(all_active_source_files()):
        head_text = "\n".join(
            (ROOT / rel).read_text(encoding="utf-8", errors="ignore").splitlines()[:35]
        )
        m_doc = _HEADER_DESIGN_DOC_RE.search(head_text)
        if not m_doc:
            continue
        m_sec = _HEADER_SECTIONS_RE.search(head_text)
        sec_str = m_sec.group(1).strip() if m_sec else "(missing Sections)"
        for raw in re.split(r"[,;]", m_doc.group(1)):
            d_clean = raw.strip().split()[0].strip("`").rstrip(".,;") if raw.strip() else ""
            if d_clean in impact:
                impact[d_clean].append((rel, sec_str))
    return {d: hits for d, hits in impact.items() if hits}


_TC_TABLE_DOCS: dict[str, tuple[str, ...]] = {
    "sw/compiler/docs/3.2_compiler_overview_lld.md": ("sw/compiler/ir/test_ir_contracts.py",),
    "verif/pv_model/p1_pv_model_lld.md": ("verif/pv_model/test_pv_model.py",),
    "verif/docs/4.1_hw_dv_lld.md": ("verif/core_isg/test_l2_core_isg.py", "verif/ut"),
    "verif/docs/4.2_kernel_qa_lld.md": ("verif/kernel_qa/test_kernel_qa.py",),
    "verif/docs/4.3_compiler_qa_lld.md": ("verif/compiler_qa",),
    "verif/docs/4.4_sys_e2e_qa_lld.md": ("verif/e2e",),
    "verif/ca_model/p1_ca_model_lld.md": ("verif/ca_model/test_ca_model.py",),
    "sw/kernels/docs/p1_kernels_lld.md": ("sw/kernels/test_p1_kernels.py",),
    "sw/compiler/docs/3.2a_frontend_quant_lld.md": ("sw/compiler/tests/test_32a_frontend_quant_whitebox.py",),
    "sw/compiler/docs/3.2b_scheduler_l1_lld.md": ("sw/compiler/tests/test_32b_scheduler_l1_whitebox.py",),
    "sw/compiler/docs/3.2c_codegen_npub_lld.md": ("sw/compiler/tests/test_32c_codegen_gates_whitebox.py", "sw/compiler/test_p1_compiler.py"),
    "sw/runtime/docs/p1_runtime_hal_lld.md": ("sw/runtime/tests",),
}


_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)")
_SKILL_VER_HDR_RE = re.compile(r"^#\s+.*?[（(](v\d+\.\d+)[）)]", re.M)
_EXPLICIT_ANCHOR_ID_RE = re.compile(r'<a\s+id="([A-Za-z0-9_\-]+)"\s*>\s*</a>')


def _slugify_heading(text: str) -> str:
    """Match scripts/render_docs_html.py heading slugification 1:1."""
    clean = re.sub(r"<[^>]+>", "", text)
    clean = re.sub(r"[^\w\u4e00-\u9fff\- ]+", "", clean).strip().lower()
    return re.sub(r"\s+", "-", clean) or "section"


def _collect_markdown_anchors(md_path: Path, cache: dict[Path, set[str]]) -> set[str]:
    """Return all valid HTML anchor IDs generated by scripts/render_docs_html.py for md_path."""
    if md_path in cache:
        return cache[md_path]
    anchors: set[str] = set()
    seen_ids: dict[str, int] = {}
    in_code = False
    for ln in md_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        for m_id in _EXPLICIT_ANCHOR_ID_RE.finditer(s):
            anchors.add(m_id.group(1))
        h_m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if h_m:
            raw_text = h_m.group(2).strip()
            exp_m = re.match(r'^<a\s+id="([A-Za-z0-9_\-]+)"></a>\s*(.*)$', raw_text)
            if exp_m:
                anchors.add(exp_m.group(1))
            else:
                base_hid = _slugify_heading(raw_text)
                if base_hid in seen_ids:
                    seen_ids[base_hid] += 1
                    hid = f"{base_hid}-{seen_ids[base_hid]}"
                else:
                    seen_ids[base_hid] = 0
                    hid = base_hid
                anchors.add(hid)
    cache[md_path] = anchors
    return anchors


def _all_active_doc_markdown_paths() -> set[str]:
    """Collect active governance, architecture, playbook, skill, and L1/L2/L3 Markdown files."""
    out = {"README.md", "README_EN.md", "AGENTS.md"}
    scan_dirs = (
        "docs",
        "arch/specs",
        "agents",
        ".agents",
        "rtl/docs",
        "fpga",
        "sw/kernels/docs",
        "sw/compiler/docs",
        "sw/runtime/docs",
        "verif/docs",
        "verif/pv_model",
        "verif/ca_model",
        "ppa",
    )
    for d in scan_dirs:
        dp = ROOT / d
        if dp.exists():
            for p in dp.rglob("*.md"):
                out.add(p.relative_to(ROOT).as_posix())
    return out


def check_local_markdown_links(targets: set[str], errors: list[str], check_all_docs: bool = False) -> None:
    """Enforce npu-design-doc v3.1: local relative Markdown links AND #anchor fragments must resolve."""
    from urllib.parse import unquote

    base_gov = {
        "README.md", "AGENTS.md", "docs/README.md", "agents/README.md",
        "docs/project_plan.md", "docs/engineering_ledger.md", "docs/glossary.md",
        "docs/fpga_bringup.md", "docs/architecture_rationale_4t_20t.md",
        "docs/microarchitecture_core_detail.md", "docs/algo_to_arch_optimization.md",
        "docs/chip_parameterized_spec.md", "docs/chip_design_master.md",
        "docs/software_design_master.md", "docs/test_design_master.md",
    }
    scan_set = (_all_active_doc_markdown_paths() | targets) if check_all_docs else (targets | base_gov)
    anchor_cache: dict[Path, set[str]] = {}
    for rel in sorted(scan_set):
        p = ROOT / rel
        if not p.is_file() or p.suffix != ".md":
            continue
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        in_code = False
        for lineno, ln in enumerate(lines, start=1):
            if ln.strip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            # Strip inline code spans so example markdown syntax in backticks is ignored
            clean = re.sub(r"`[^`]+`", "", ln)
            for m in _MD_LINK_RE.finditer(clean):
                href = m.group(1).strip()
                if href.startswith(("http://", "https://", "mailto:", "file://")):
                    continue
                if "#" in href:
                    path_part, frag_raw = href.split("#", 1)
                    frag = unquote(frag_raw).strip()
                else:
                    path_part, frag = href, ""
                if "<" in path_part or "*" in path_part or "<" in frag:
                    continue
                if not path_part:
                    target = p.resolve()
                else:
                    target = (p.parent / path_part).resolve()
                    if not target.exists():
                        errors.append(
                            f"Relative Link Gate (npu-design-doc v3.1): '{rel}:{lineno}' broken local link '{href}' -> '{path_part}'."
                        )
                        continue
                if frag and target.is_file() and target.suffix == ".md":
                    valid_anchors = _collect_markdown_anchors(target, anchor_cache)
                    if frag not in valid_anchors:
                        target_rel = target.relative_to(ROOT).as_posix()
                        errors.append(
                            f"Anchor Link Gate (npu-design-doc v3.1): '{rel}:{lineno}' broken '#anchor' in '{href}' "
                            f"(anchor '#{frag}' not found in '{target_rel}')."
                        )


def check_skill_version_consistency(errors: list[str]) -> None:
    """Enforce npu-pm-governance v1.3: Skill versions cited across governance docs, all playbooks, and skills must match .agents/skills/*/SKILL.md."""
    skill_vers: dict[str, str] = {}
    skills_dir = ROOT / ".agents" / "skills"
    if not skills_dir.exists():
        return
    skill_files = sorted(skills_dir.glob("*/SKILL.md"))
    for sk in skill_files:
        name = sk.parent.name
        m = _SKILL_VER_HDR_RE.search(sk.read_text(encoding="utf-8", errors="ignore"))
        if m:
            skill_vers[name] = m.group(1)
    gov_targets: list[str] = ["AGENTS.md", "README.md", "agents/README.md", "docs/README.md", "docs/project_plan.md"]
    agents_dir = ROOT / "agents"
    if agents_dir.exists():
        for ap in sorted(agents_dir.rglob("*.md")):
            rel = ap.relative_to(ROOT).as_posix()
            if rel not in gov_targets:
                gov_targets.append(rel)
    for sk in skill_files:
        gov_targets.append(sk.relative_to(ROOT).as_posix())

    for gov_rel in gov_targets:
        gp = ROOT / gov_rel
        if not gp.is_file():
            continue
        txt = gp.read_text(encoding="utf-8", errors="ignore")
        for sname, expected_ver in skill_vers.items():
            # Match either `[Label vX.Y](.../{sname}/SKILL.md)` or `` `sname` (vX.Y) `` / `sname vX.Y` without crossing link delimiters
            pats = (
                rf"\[[^\]\n]*?\b(v\d+\.\d+)\b[^\]\n]*?\]\([^)\n]*?{re.escape(sname)}/SKILL\.md\)",
                rf"`?{re.escape(sname)}`?\s*[（(]?\s*\b(v\d+\.\d+)\b",
            )
            for pat in pats:
                for m in re.finditer(pat, txt):
                    cited = m.group(1)
                    if cited != expected_ver:
                        errors.append(
                            f"Skill Version Gate (npu-pm-governance v1.3): '{gov_rel}' cites '{sname} {cited}', "
                            f"but '.agents/skills/{sname}/SKILL.md' is '{expected_ver}'."
                        )


def check_fpga_static_gate(errors: list[str]) -> None:
    """Static syntax & anti-quiet check for fpga/kv260/ scripts and XDC constraints."""
    fpga_dir = ROOT / "fpga" / "kv260"
    if not fpga_dir.exists():
        return
    for sh in sorted(fpga_dir.rglob("*.sh")):
        res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        if res.returncode != 0:
            errors.append(f"FPGA Static Gate: bash -n failed on '{sh.relative_to(ROOT)}': {res.stderr.strip()}")
    for xdc in sorted(fpga_dir.rglob("*.xdc")):
        for lineno, ln in enumerate(xdc.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            code = ln.split("#", 1)[0]
            if "-quiet" in code:
                errors.append(
                    f"FPGA Static Gate (npu-hw-rtl-physical): '{xdc.relative_to(ROOT)}:{lineno}' forbids '-quiet' in XDC constraints."
                )


def _collect_repo_test_functions_and_stems() -> tuple[set[str], set[str]]:
    """Collect all defined test_* function names and test_*.py/cpp file stems across sw/ and verif/."""
    fns: set[str] = set()
    stems: set[str] = set()
    for root_name in ("sw", "verif"):
        base = ROOT / root_name
        if not base.exists():
            continue
        for sf in sorted(base.rglob("*")):
            if not sf.is_file() or sf.suffix not in {".py", ".cpp", ".c", ".cc"}:
                continue
            if sf.stem.startswith("test_"):
                stems.add(sf.stem)
            txt = sf.read_text(encoding="utf-8", errors="ignore")
            if sf.suffix == ".py":
                fns.update(re.findall(r"^\s*def\s+(test_[a-zA-Z0-9_]+)\s*\(", txt, re.M))
            else:
                fns.update(re.findall(r"\b(test_[a-zA-Z0-9_]+)\s*\(", txt))
    return fns, stems


def check_tc_tables_gate(errors: list[str], modified_files: set[str] | None = None) -> None:
    """Enforce bidirectional TC-table parity for verif/ QA LLDs, and Doc->Code anti-rot for sw/ design LLDs."""
    mod_set = modified_files or set()
    test_caption_re = re.compile(r"^\*\*表\s+\d+-\d+[a-z]?[：:].*(测试|用例|单测|矩阵|QA|UT|盲测|验签|负例|契约)")
    func_ref_re = re.compile(r"`(test_[a-zA-Z0-9_]+)`")
    repo_test_fns, repo_test_stems = _collect_repo_test_functions_and_stems()
    known_stems = repo_test_stems | {
        "test_runtime_unit", "test_p1_compiler", "test_p1_kernels", "test_kernel_qa",
        "test_ca_model", "test_pv_model", "test_l2_core_isg", "test_e2e_wp17a",
        "test_drv_robustness", "test_wp15b_runtime_integration", "test_arch_rectifications",
        "test_asm_roundtrip", "test_fusion_and_quant", "test_negative_gates",
        "test_schedule_optimality", "test_ir_contracts", "test_32a_frontend_quant_whitebox",
        "test_32b_scheduler_l1_whitebox", "test_32c_codegen_gates_whitebox",
    }
    for doc_rel, code_targets in _TC_TABLE_DOCS.items():
        dp = ROOT / doc_rel
        if not dp.is_file():
            errors.append(
                f"TC-Table Gate (Fail-Closed): registered LLD '{doc_rel}' in _TC_TABLE_DOCS does not exist on disk."
            )
            continue
        is_verif_qa_doc = doc_rel.startswith("verif/")
        check_prose_refs = (not is_verif_qa_doc) and (doc_rel in mod_set)
        doc_text = dp.read_text(encoding="utf-8", errors="ignore")
        lines = doc_text.splitlines()
        has_test_table = any(test_caption_re.match(ln.strip()) for ln in lines)
        if is_verif_qa_doc and not has_test_table:
            errors.append(
                f"TC-Table Gate (npu-verif-redteam-qa v3.6): QA LLD '{doc_rel}' is missing a Markdown test-case table (**表 X-Y：...测试/用例/单测...**)."
            )
            continue
        # Collect all defined test_* function names in code_targets
        defined_py: set[str] = set()
        defined_all: set[str] = set()
        for ct in code_targets:
            cp = ROOT / ct
            if not cp.exists():
                continue
            files_to_scan = [cp] if cp.is_file() else sorted(cp.rglob("*"))
            for sf in files_to_scan:
                if sf.is_file() and sf.suffix in {".py", ".cpp", ".c", ".cc"}:
                    txt = sf.read_text(encoding="utf-8", errors="ignore")
                    if sf.suffix == ".py" and sf.name.startswith("test_"):
                        py_fns = re.findall(r"^\s*def\s+(test_[a-zA-Z0-9_]+)\s*\(", txt, re.M)
                        defined_py.update(py_fns)
                        defined_all.update(py_fns)
                    else:
                        defined_all.update(re.findall(r"\b(test_[a-zA-Z0-9_]+)\s*\(", txt))
        # Direction 1 (Doc -> Code anti-rot): every cited `test_*` must exist in code
        in_code_fence = False
        for ln in lines:
            if ln.strip().startswith("```"):
                in_code_fence = not in_code_fence
                continue
            if in_code_fence:
                continue
            if not check_prose_refs and not ln.lstrip().startswith("|"):
                continue
            for m in func_ref_re.finditer(ln):
                fn = m.group(1)
                if fn.endswith("_") or fn in known_stems:
                    continue
                valid_pool = defined_all if is_verif_qa_doc else (defined_all | repo_test_fns)
                if fn not in valid_pool:
                    errors.append(
                        f"TC-Table Gate (Doc->Code): '{doc_rel}' cites non-existent '`{fn}`' (not found in {code_targets})."
                    )
        # Direction 2 (Code -> Doc completeness): enforced strictly on verif/ QA & reference-model LLDs
        if is_verif_qa_doc:
            missing_in_doc = sorted(fn for fn in defined_py if fn not in doc_text)
            if missing_in_doc:
                sample = ", ".join(missing_in_doc[:5])
                suffix = f" (+{len(missing_in_doc) - 5} more)" if len(missing_in_doc) > 5 else ""
                errors.append(
                    f"TC-Table Gate (Code->Doc): '{doc_rel}' is missing {len(missing_in_doc)} test function(s) from {code_targets}: {sample}{suffix}."
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Edge-AI NPU workflow, LLD & Worktree boundary gate.")
    parser.add_argument("--all-llds", action="store_true", help="Run Mermaid, SVG & LLD checks across all active LLDs.")
    parser.add_argument("--check-headers", action="store_true", help="Enforce Design-Doc/Sections header traceability on ALL active source/test files.")
    parser.add_argument("--check-tc-tables", action="store_true", help="Enforce TC-ID test-case tables (QA LLDs) & cited test_* existence (all SW/QA LLDs).")
    parser.add_argument("--doc-impact", nargs="*", default=None, help="List all governed source/test files citing given Design-Doc(s) (or changed design docs) and verify header Sections parity.")
    parser.add_argument("--seat", type=str, default=None, help="Enforce seat directory allowlist (e.g. 2.1a, 3.2b, 4.1, 5.1).")
    parser.add_argument("--reviewer", action="store_true", help="Enforce strict 0-modification read-only mode for Line-1 Team Peer Review or Line-3 5.1 Red-Team sessions.")
    parser.add_argument("--base", type=str, default=None, help="Git base ref for --seat/--reviewer diff (e.g. main or pre-review commit).")
    parser.add_argument("--allow-contract-sync", action="store_true", help="Downgrade CONTRACT_TOUCHED to warning after PM sync approval.")
    args = parser.parse_args()

    errors: list[str] = []
    check_master_index_coverage(errors)
    check_rendered_html_integrity(errors)
    check_seat_boundary_and_contracts(args.seat, args.base, args.allow_contract_sync, args.reviewer, errors)
    files = diff_files_against(args.base) if args.base else changed_files()
    changed_design_docs = {
        p for p in files
        if p.endswith(".md") and (is_lld_doc_name(Path(p).name) or is_master_doc_path(p) or p.startswith("arch/specs/"))
    }
    impact_query_docs = set(args.doc_impact) if args.doc_impact else changed_design_docs
    doc_impacts = find_sources_citing_docs(impact_query_docs)
    if args.doc_impact is not None:
        for d_rel, hits in sorted(doc_impacts.items()):
            print(f"[DOC-IMPACT] {d_rel} -> {len(hits)} governed source file(s):")
            for src_rel, sec_s in hits:
                print(f"  - {src_rel} (Sections: {sec_s})")

    all_llds = set(all_active_lld_docs())
    check_human_first_lld_quality(all_llds | files, errors)
    check_anti_patching_gate(files, errors)
    check_table_caption_gate(files, errors)
    # Check Mermaid, SVG, terminology & meta-leakage gates on modified files, and across ALL LLDs when clean or --all-llds
    visual_targets = (all_llds | files) if (not files or args.all_llds) else files
    check_mermaid_visual_gates(visual_targets, errors)
    check_terminology_gate(all_llds | files, errors)
    check_meta_leakage_gate(all_llds | files, errors)
    check_local_markdown_links(visual_targets, errors, check_all_docs=(not files or args.all_llds))
    check_skill_version_consistency(errors)
    impacted_sources = {src_rel for hits in doc_impacts.values() for src_rel, _ in hits}
    if args.check_headers:
        check_source_header_traceability(all_active_source_files(), errors)
    else:
        # Always validate headers on modified source files AND any source files citing modified design docs!
        check_source_header_traceability(files | impacted_sources, errors)
    if args.check_tc_tables:
        check_tc_tables_gate(errors, modified_files=files)
    check_fpga_static_gate(errors)

    if not files:
        if errors:
            print("FAIL workflow check:")
            for error in errors:
                print(f"- {error}")
            print("See AGENTS.md and agents/README.md.")
            return 1
        print("PASS workflow check: clean worktree (Master Index & v3.2 LLD Gates 100% covered)")
        return 0

    functional_files = {p for p in files if not _is_header_comment_only_diff(p, args.base)}

    arch_doc_changed = has_prefix(
        files,
        (
            "docs/architecture_rationale_4t_20t.md",
            "docs/microarchitecture_core_detail.md",
            "docs/chip_parameterized_spec.md",
            "docs/algo_to_arch_optimization.md",
            "docs/project_plan.md",
        ),
    )
    chip_doc_changed = has_prefix(
        files,
        ("docs/chip_design_master.md", "docs/fpga_bringup.md"),
    ) or any(p.startswith("rtl/") and p.endswith(".md") for p in files)
    sw_doc_changed = has_prefix(files, ("docs/software_design_master.md",)) or any(
        p.startswith("sw/") and p.endswith(".md") for p in files
    )
    verif_changed = has_prefix(files, ("verif/", "docs/test_design_master.md"))

    rtl_code_changed = any(
        p.startswith("rtl/") and not p.startswith("rtl/include/") and p.endswith((".sv", ".v"))
        for p in functional_files
    )
    arch_config_changed = any(
        p.startswith("arch/configs/") and p.endswith((".json", ".jsonc"))
        for p in functional_files
    )
    arch_spec_changed = has_prefix(functional_files, ("arch/specs/",))
    kernel_code_changed = any(
        p.startswith("sw/kernels/") and p.endswith(".py") for p in functional_files
    )
    compiler_code_changed = any(
        p.startswith("sw/compiler/") and not p.startswith("sw/compiler/ir/") and p.endswith(".py")
        for p in functional_files
    )
    runtime_code_changed = any(
        p.startswith("sw/runtime/") and not p.startswith("sw/runtime/include/")
        and p.endswith((".py", ".c", ".cc", ".cpp"))
        for p in functional_files
    )
    sw_code_changed = kernel_code_changed or compiler_code_changed or runtime_code_changed or any(
        p.startswith(("sw/compiler/ir/", "sw/runtime/include/"))
        and p.endswith((".py", ".h", ".hpp"))
        for p in functional_files
    )
    verif_code_changed = any(
        p.startswith("verif/") and p.endswith((".py", ".c", ".cc", ".cpp", ".sv"))
        for p in functional_files
    )
    ppa_code_changed = any(
        p.startswith("ppa/") and not p.endswith(".md")
        for p in functional_files
    )

    # Coding-Before-LLD hard gates (in isolated single-seat Worktree mode, exempt cross-seat verif/ update)
    isolated_dev_seat = bool(args.seat and not args.seat.startswith(("0.", "4.")))
    if rtl_code_changed:
        require(
            has_lld_doc(ROOT / "rtl" / "docs"),
            "Coding-Before-LLD: RTL code requires a frozen MAS/LLD doc under rtl/docs/.",
            errors,
        )
        require(
            chip_doc_changed,
            "RTL changed without an owning chip design / MAS doc update.",
            errors,
        )
        if not isolated_dev_seat:
            require(
                verif_changed,
                "RTL changed without a verif/ or test_design_master.md update.",
                errors,
            )

    if kernel_code_changed:
        require(
            has_lld_doc(ROOT / "sw" / "kernels" / "docs"),
            "Coding-Before-LLD: sw/kernels/ code requires a module LLD doc (*_lld.md) under sw/kernels/docs/.",
            errors,
        )

    if compiler_code_changed:
        require(
            has_lld_doc(ROOT / "sw" / "compiler" / "docs"),
            "Coding-Before-LLD: sw/compiler/ code requires a module LLD doc (*_lld.md) under sw/compiler/docs/.",
            errors,
        )

    if runtime_code_changed:
        require(
            has_lld_doc(ROOT / "sw" / "runtime" / "docs"),
            "Coding-Before-LLD: sw/runtime/ code requires a module LLD doc (*_lld.md) under sw/runtime/docs/.",
            errors,
        )

    if verif_code_changed:
        require(
            has_lld_doc(ROOT / "verif" / "docs"),
            "Coding-Before-LLD: verif/ code requires a module LLD doc (*_lld.md) under verif/docs/.",
            errors,
        )

    if arch_spec_changed:
        require(
            arch_doc_changed or chip_doc_changed,
            "Architecture spec changed without an owning architecture/chip design update.",
            errors,
        )

    if arch_config_changed:
        require(
            arch_doc_changed or chip_doc_changed,
            "Hardware SSOT config changed without an owning architecture/chip design update.",
            errors,
        )
        require(
            verif_changed,
            "Hardware SSOT config changed without a verification update.",
            errors,
        )

    if sw_code_changed:
        require(
            sw_doc_changed,
            "Software/compiler/runtime code changed without an owning LLD or software_design_master.md update.",
            errors,
        )
        if not isolated_dev_seat:
            require(
                verif_changed,
                "Software/compiler/runtime code changed without a verification update.",
                errors,
            )

    if ppa_code_changed:
        require(
            arch_doc_changed or chip_doc_changed,
            "PPA script/data changed without an architecture/chip PPA doc update.",
            errors,
        )

    if errors:
        print("FAIL workflow check:")
        for error in errors:
            print(f"- {error}")
        print("See AGENTS.md and agents/README.md.")
        return 1

    print(f"PASS workflow check: reviewed {len(files)} active changed files (incl. Coding-Before-LLD gates)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
