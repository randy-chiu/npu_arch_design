#!/usr/bin/env python3
"""Check that architecture/RTL/compiler/PPA edits carry owning design, LLD, and verification updates."""

from __future__ import annotations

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


def has_lld_doc(dir_path: Path) -> bool:
    if not dir_path.exists():
        return False
    return any(
        p.is_file() and (p.name.endswith("_lld.md") or "mas" in p.name.lower())
        for p in dir_path.rglob("*.md")
    )


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def main() -> int:
    files = changed_files()
    if not files:
        print("PASS workflow check: clean worktree")
        return 0

    errors: list[str] = []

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
