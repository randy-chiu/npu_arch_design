#!/usr/bin/env python3
"""Check that architecture/RTL/compiler/PPA edits carry owning design, LLD, and verification updates."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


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


def check_human_first_lld_quality(targets: set[str], errors: list[str]) -> None:
    """Enforce v1.3 Anti-Code-Dump, zero condescending wording, and strict (M, K, N) notation on all LLD/MAS docs."""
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
        cur_len = 0
        total_code_lines = 0
        max_block_lines = 0
        boilerplate_hits: list[str] = []
        non_empty_lines = sum(1 for ln in lines if ln.strip())

        for bw in forbidden_words:
            if bw in full_text:
                errors.append(
                    f"Tone Gate (AGENTS.md Rule 2): '{rel}' contains forbidden condescending term {bw!r}."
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
                    cur_len = 0
                else:
                    if cur_lang in code_fence_langs:
                        max_block_lines = max(max_block_lines, cur_len)
                    in_code = False
                    cur_lang = ""
                    cur_len = 0
                continue
            if in_code and cur_lang in code_fence_langs:
                cur_len += 1
                total_code_lines += 1
                if stripped.startswith(("#ifndef ", "#include <", "from __future__ import")):
                    boilerplate_hits.append(stripped)

        if max_block_lines > 25:
            errors.append(
                f"Anti-Code-Dump Gate (AGENTS.md Rule 2): '{rel}' has a {max_block_lines}-line source code block (>25 lines). "
                "Replace raw implementation code with flowcharts, semantic tables, and concise <=20-line pseudocode."
            )
        if non_empty_lines > 0 and (total_code_lines / non_empty_lines) > 0.15:
            pct = 100.0 * total_code_lines / non_empty_lines
            errors.append(
                f"Anti-Code-Dump Gate (AGENTS.md Rule 2): '{rel}' code-block ratio is {pct:.1f}% (>15% max). "
                "Design docs must target human engineers, not dump source files."
            )
        if boilerplate_hits:
            errors.append(
                f"Anti-Code-Dump Gate (AGENTS.md Rule 2): '{rel}' embeds raw source boilerplate ({boilerplate_hits[0]!r})."
            )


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


def main() -> int:
    errors: list[str] = []
    check_master_index_coverage(errors)
    check_rendered_html_integrity(errors)
    files = changed_files()
    check_human_first_lld_quality(set(all_active_lld_docs()) | files, errors)

    if not files:
        if errors:
            print("FAIL workflow check:")
            for error in errors:
                print(f"- {error}")
            print("See AGENTS.md and agents/README.md.")
            return 1
        print("PASS workflow check: clean worktree (Master Index & v1.3 LLD Gates 100% covered)")
        return 0

    arch_doc_changed = has_prefix(
        files,
        (
            "docs/architecture_rationale_4t_20t.md",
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
        for p in files
    )
    arch_config_changed = any(
        p.startswith("arch/configs/") and p.endswith((".json", ".jsonc"))
        for p in files
    )
    arch_spec_changed = has_prefix(files, ("arch/specs/",))
    kernel_code_changed = any(
        p.startswith("sw/kernels/") and p.endswith(".py") for p in files
    )
    compiler_code_changed = any(
        p.startswith("sw/compiler/") and not p.startswith("sw/compiler/ir/") and p.endswith(".py")
        for p in files
    )
    runtime_code_changed = any(
        p.startswith("sw/runtime/") and not p.startswith("sw/runtime/include/")
        and p.endswith((".py", ".c", ".cc", ".cpp"))
        for p in files
    )
    sw_code_changed = kernel_code_changed or compiler_code_changed or runtime_code_changed or any(
        p.startswith(("sw/compiler/ir/", "sw/runtime/include/"))
        and p.endswith((".py", ".h", ".hpp"))
        for p in files
    )
    verif_code_changed = any(
        p.startswith("verif/") and p.endswith((".py", ".c", ".cc", ".cpp", ".sv"))
        for p in files
    )
    ppa_code_changed = any(
        p.startswith("ppa/") and not p.endswith(".md")
        for p in files
    )

    # Coding-Before-LLD hard gates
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
            "Software/compiler/runtime code changed without a software_design_master.md update.",
            errors,
        )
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
