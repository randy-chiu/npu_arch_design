#!/usr/bin/env python3
"""Collect real-time module LOC + programming language census and SW code coverage (Python + C/C++).

Zero external dependencies:
  - Python line coverage via stdlib `trace` + AST executable statement lines across sw/{common,kernels,compiler}.
  - C/C++ line coverage via `cc --coverage` + `xcrun llvm-cov gcov` across sw/runtime/{core,hal}.
  - Writes JSON + Markdown report under build/coverage_report/sw_coverage.json.
"""
from __future__ import annotations

import ast
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import trace
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]

LANG_BY_SUFFIX: Dict[str, str] = {
    ".sv": "SystemVerilog",
    ".svh": "SystemVerilog",
    ".v": "Verilog",
    ".py": "Python",
    ".c": "C11",
    ".h": "C/C++ Header",
    ".cpp": "C++17",
    ".hpp": "C++17 Header",
    ".tcl": "Tcl",
    ".xdc": "XDC",
    ".dtsi": "DeviceTree",
    ".sh": "Shell",
    ".jsonc": "JSONC",
}

EXCLUDE_DIRS = {".git", ".venv", "build", "archive", "__pycache__", ".pytest_cache"}


def _count_loc(path: pathlib.Path) -> int:
    cnt = 0
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(("#", "//", "--")):
            continue
        cnt += 1
    return cnt


def _executable_lines_py(path: pathlib.Path) -> Set[int]:
    """Return executable statement line numbers in a Python source file (excluding docstrings)."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    exec_lines: Set[int] = set()
    doc_nodes: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                doc_nodes.add(id(node.body[0]))
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and id(node) not in doc_nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.If, ast.For, ast.While, ast.With, ast.Try, ast.Return, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.Raise, ast.Assert, ast.Delete, ast.Pass, ast.Break, ast.Continue, ast.Global, ast.Nonlocal)):
                if hasattr(node, "lineno"):
                    exec_lines.add(int(node.lineno))
    return exec_lines


def collect_loc_and_languages() -> Dict[str, dict]:
    buckets = [
        ("1. Arch & SSOT (`arch/`)", ("arch/",)),
        ("2. Chip RTL (`rtl/`)", ("rtl/",)),
        ("3. FPGA Bring-up (`fpga/`)", ("fpga/",)),
        ("4. Shared Primitives & Kernels (`sw/common/`, `sw/kernels/`)", ("sw/common/", "sw/kernels/")),
        ("5. Compiler IR (`sw/compiler/ir/`)", ("sw/compiler/ir/",)),
        ("6. Compiler Frontend/Midend (`sw/compiler/frontend,midend/`)", ("sw/compiler/frontend/", "sw/compiler/midend/")),
        ("7. Compiler Backend, CLI, Tests & Docs (`sw/compiler/`)", ("sw/compiler/",)),
        ("8. Host Runtime & HAL (`sw/runtime/`)", ("sw/runtime/",)),
        ("9. PV Model (`verif/pv_model/`)", ("verif/pv_model/",)),
        ("10. CA Model (`verif/ca_model/`)", ("verif/ca_model/",)),
        ("11. HW DV & Verilator SimBackend (`verif/ut,core_isg/`)", ("verif/ut/", "verif/core_isg/")),
        ("12. Kernel/Compiler/E2E QA & Docs (`verif/kernel,compiler,e2e,docs/`)", ("verif/kernel_qa/", "verif/compiler_qa/", "verif/e2e/", "verif/docs/")),
        ("13. Tooling & CI (`scripts/`)", ("scripts/",)),
        ("14. Master Docs & Playbooks (`docs/`, `agents/`, `.agents/`)", ("docs/", "agents/", ".agents/")),
    ]

    stats: Dict[str, dict] = {
        name: {"code_files": 0, "loc": 0, "doc_files": 0, "doc_lines": 0, "langs": Counter()}
        for name, _ in buckets
    }
    stats["Other（根目录 `AGENTS.md` / `README.md`）"] = {"code_files": 0, "loc": 0, "doc_files": 0, "doc_lines": 0, "langs": Counter()}

    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        if any(part in EXCLUDE_DIRS for part in p.parts):
            continue
        rel = p.relative_to(ROOT).as_posix()
        target = "Other（根目录 `AGENTS.md` / `README.md`）"
        for name, prefixes in buckets:
            if any(rel.startswith(pref) for pref in prefixes):
                target = name
                break
        if p.suffix == ".md":
            stats[target]["doc_files"] += 1
            stats[target]["doc_lines"] += _count_loc(p)
        elif p.suffix in LANG_BY_SUFFIX or p.name == "Makefile":
            lang = "Makefile" if p.name == "Makefile" else LANG_BY_SUFFIX[p.suffix]
            stats[target]["code_files"] += 1
            stats[target]["loc"] += _count_loc(p)
            stats[target]["langs"][lang] += 1

    return stats


def collect_python_coverage() -> Dict[str, dict]:
    """Run fast host Python unit & QA suites under PEP 669 sys.monitoring (C-speed line coverage)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import unittest

    root_prefix = str(ROOT.resolve()) + os.sep
    hit_by_file: Dict[str, Set[int]] = defaultdict(set)

    tool_id = sys.monitoring.COVERAGE_ID
    sys.monitoring.use_tool_id(tool_id, "npu_sw_cov")

    def _on_line(code, line_number):
        fn = code.co_filename
        if fn.startswith(root_prefix):
            hit_by_file[fn].add(line_number)
            return sys.monitoring.DISABLE  # fire at most once per (code, line) -> near-0 overhead!
        return sys.monitoring.DISABLE

    sys.monitoring.register_callback(tool_id, sys.monitoring.events.LINE, _on_line)
    sys.monitoring.set_events(tool_id, sys.monitoring.events.LINE)

    try:
        suite = unittest.TestSuite()
        loader = unittest.TestLoader()
        test_targets = [
            ("sw/kernels", "test_*.py"),
            ("sw/compiler", "test_*.py"),
            ("verif/compiler_qa", "test_arch_rectifications.py"),
            ("verif/compiler_qa", "test_asm_roundtrip.py"),
            ("verif/compiler_qa", "test_fusion_and_quant.py"),
            ("verif/compiler_qa", "test_negative_gates.py"),
            ("verif/ca_model", "test_ca_model.py"),
            ("verif/pv_model", "test_pv_model.py"),
        ]
        for folder, pat in test_targets:
            suite.addTests(loader.discover(str(ROOT / folder), pattern=pat, top_level_dir=str(ROOT)))

        runner = unittest.TextTestRunner(stream=open(os.devnull, "w"), verbosity=0)
        res = runner.run(suite)
        if not res.wasSuccessful():
            raise RuntimeError(f"Python coverage run failed: failures={len(res.failures)}, errors={len(res.errors)}")
    finally:
        sys.monitoring.set_events(tool_id, 0)
        sys.monitoring.free_tool_id(tool_id)

    resolved_hits: Dict[pathlib.Path, Set[int]] = {
        pathlib.Path(k).resolve(): v for k, v in hit_by_file.items()
    }
    hit_by_file = resolved_hits  # type: ignore[assignment]

    modules = {
        "3.1 Kernels & Common (`sw/common,kernels/`)": ["sw/common", "sw/kernels"],
        "3.2 IR (`sw/compiler/ir/`)": ["sw/compiler/ir"],
        "3.2a Frontend & Quant (`sw/compiler/frontend,midend/`)": ["sw/compiler/frontend", "sw/compiler/midend"],
        "3.2b Scheduler & L1 (`sw/compiler/backend/{cost_model,tiler,weight_packer,l1_allocator,loop_agu_lower}.py`)": [
            "sw/compiler/backend/cost_model.py",
            "sw/compiler/backend/tiler.py",
            "sw/compiler/backend/weight_packer.py",
            "sw/compiler/backend/l1_allocator.py",
            "sw/compiler/backend/loop_agu_lower.py",
        ],
        "3.2c Codegen, Gates & CLI (`sw/compiler/backend/{pipe_scheduler,csr_optimizer,static_gates,codegen}.py, isa_spec.py, cli.py`)": [
            "sw/compiler/backend/pipe_scheduler.py",
            "sw/compiler/backend/csr_optimizer.py",
            "sw/compiler/backend/static_gates.py",
            "sw/compiler/backend/codegen.py",
            "sw/compiler/isa_spec.py",
            "sw/compiler/cli.py",
        ],
        "1.4 CA Model (`verif/ca_model/`)": ["verif/ca_model"],
        "4.1 PV Model (`verif/pv_model/`)": ["verif/pv_model"],
    }

    report: Dict[str, dict] = {}
    for label, paths in modules.items():
        py_files: List[pathlib.Path] = []
        for rel in paths:
            p = ROOT / rel
            if p.is_file():
                py_files.append(p.resolve())
            elif p.is_dir():
                for f in sorted(p.glob("*.py")):
                    if f.name.startswith("test_") or f.name == "__init__.py":
                        continue
                    py_files.append(f.resolve())
        total_exec = 0
        total_hit = 0
        for f in py_files:
            ex = _executable_lines_py(f)
            hits = ex & hit_by_file.get(f, set())
            total_exec += len(ex)
            total_hit += len(hits)
        pct = (100.0 * total_hit / total_exec) if total_exec else 0.0
        report[label] = {
            "files": len(py_files),
            "hit_lines": total_hit,
            "total_lines": total_exec,
            "line_pct": round(pct, 2),
        }
    return report


def collect_runtime_c_coverage() -> Dict[str, dict]:
    """Compile and run sw/runtime C/C++ UT with --coverage into a temp build dir and parse gcov."""
    cov_dir = ROOT / "build" / "sw_runtime_cov"
    if cov_dir.exists():
        shutil.rmtree(cov_dir)
    cov_dir.mkdir(parents=True, exist_ok=True)

    c_srcs = [
        "core/npu_crc32.c",
        "core/npub_loader.c",
        "core/npu_runtime.c",
        "hal/csu_mmio_helper.c",
        "hal/pv_backend.c",
        "hal/linux_uio_backend.c",
    ]
    cpp_srcs = [
        "hal/sim_backend.cpp",
        "tests/mock_sim_bridge.cpp",
        "tests/test_runtime_unit.cpp",
    ]
    rt = ROOT / "sw" / "runtime"
    objs: List[str] = []
    for src in c_srcs:
        obj = cov_dir / (pathlib.Path(src).stem + ".o")
        subprocess.run(
            ["cc", "-std=c11", "-O0", "--coverage", "-Wall", "-Wextra", f"-I{rt/'include'}", f"-I{rt/'hal'}", f"-I{rt/'core'}", "-c", str(rt / src), "-o", str(obj)],
            check=True,
            cwd=str(cov_dir),
            capture_output=True,
        )
        objs.append(str(obj))
    for src in cpp_srcs:
        obj = cov_dir / (pathlib.Path(src).stem + ".o")
        subprocess.run(
            ["c++", "-std=c++17", "-O0", "--coverage", "-Wall", "-Wextra", f"-I{rt/'include'}", f"-I{rt/'hal'}", f"-I{rt/'core'}", "-c", str(rt / src), "-o", str(obj)],
            check=True,
            cwd=str(cov_dir),
            capture_output=True,
        )
        objs.append(str(obj))

    exe = cov_dir / "test_runtime_unit_cov"
    subprocess.run(["c++", "--coverage", *objs, "-pthread", "-o", str(exe)], check=True, cwd=str(cov_dir), capture_output=True)

    # Generate fixture matching Makefile
    fix_npub = cov_dir / "fixture_valid.npub"
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, struct; sys.path.insert(0, '.'); "
                "from sw.compiler.ir.npub_format import pack_npub; "
                "cmd = struct.pack('<QQ', 0xDEADBEEF00000001, 0); "
                "wgt = bytes([7]*64); const = bytes([3]*64); "
                f"open({str(fix_npub)!r}, 'wb').write(pack_npub(cmd, wgt, const, arena_size=256, kv_size=128))"
            ),
        ],
        check=True,
        cwd=str(ROOT),
    )
    subprocess.run([str(exe), str(fix_npub), str(rt / "tests" / "mock_pv_worker.py")], check=True, cwd=str(rt), capture_output=True)

    gcov_cmd = ["xcrun", "llvm-cov", "gcov"] if shutil.which("xcrun") else ["gcov"]
    total_hit = 0
    total_exec = 0
    per_file: Dict[str, dict] = {}
    for src in c_srcs + ["hal/sim_backend.cpp"]:
        stem = pathlib.Path(src).stem
        gcda = cov_dir / f"{stem}.gcda"
        if not gcda.exists():
            continue
        subprocess.run([*gcov_cmd, "-n", str(gcda)], cwd=str(cov_dir), capture_output=True, text=True)
        # Re-run to emit .gcov file and parse accurately
        subprocess.run([*gcov_cmd, str(gcda)], cwd=str(cov_dir), capture_output=True, text=True)
        gcov_file = cov_dir / f"{pathlib.Path(src).name}.gcov"
        if not gcov_file.exists():
            continue
        hit = 0
        exe_cnt = 0
        for ln in gcov_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split(":", 2)
            if len(parts) < 2:
                continue
            tag = parts[0].strip()
            if tag == "-":
                continue
            if tag.startswith("#####") or tag == "0":
                exe_cnt += 1
            elif tag.rstrip("*").isdigit():
                exe_cnt += 1
                hit += 1
        per_file[src] = {"hit": hit, "total": exe_cnt, "pct": round(100.0 * hit / exe_cnt, 2) if exe_cnt else 0.0}
        # Exclude linux_uio_backend.c from host Mac coverage denominator? No — report both total and Mac-host active!
        total_hit += hit
        total_exec += exe_cnt

    active_hit = sum(v["hit"] for k, v in per_file.items() if k != "hal/linux_uio_backend.c")
    active_tot = sum(v["total"] for k, v in per_file.items() if k != "hal/linux_uio_backend.c")
    return {
        "3.3 Runtime & HAL (Mac-Host Active C/C++, excl. Linux UIO)": {
            "files": len(per_file) - (1 if "hal/linux_uio_backend.c" in per_file else 0),
            "hit_lines": active_hit,
            "total_lines": active_tot,
            "line_pct": round(100.0 * active_hit / active_tot, 2) if active_tot else 0.0,
        },
        "3.3 Runtime & HAL (All C/C++, incl. KV260 Linux UIO)": {
            "files": len(per_file),
            "hit_lines": total_hit,
            "total_lines": total_exec,
            "line_pct": round(100.0 * total_hit / total_exec, 2) if total_exec else 0.0,
        },
        "per_file": per_file,
    }


def main() -> int:
    loc = collect_loc_and_languages()
    py_cov = collect_python_coverage()
    c_cov = collect_runtime_c_coverage()

    out_dir = ROOT / "build" / "coverage_report"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "loc": {k: {**v, "langs": dict(v["langs"])} for k, v in loc.items()},
        "python_coverage": py_cov,
        "runtime_c_coverage": c_cov,
    }
    (out_dir / "sw_coverage.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== LOC & Languages ===")
    tot_f = tot_loc = tot_df = tot_dl = 0
    for k, v in loc.items():
        langs = ", ".join(f"{lg}({n})" for lg, n in v["langs"].most_common()) or "Markdown"
        print(f"  {k}: files={v['code_files']}, loc={v['loc']}, docs={v['doc_files']}/{v['doc_lines']} | {langs}")
        tot_f += v["code_files"]
        tot_loc += v["loc"]
        tot_df += v["doc_files"]
        tot_dl += v["doc_lines"]
    print(f"  TOTAL: files={tot_f}, loc={tot_loc}, docs={tot_df}/{tot_dl}")

    print("\n=== Python SW Coverage ===")
    for k, v in py_cov.items():
        print(f"  {k}: {v['hit_lines']}/{v['total_lines']} ({v['line_pct']}%) [{v['files']} files]")

    print("\n=== C/C++ Runtime Coverage ===")
    for k, v in c_cov.items():
        if k == "per_file":
            continue
        print(f"  {k}: {v['hit_lines']}/{v['total_lines']} ({v['line_pct']}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
