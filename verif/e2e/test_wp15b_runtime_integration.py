#!/usr/bin/env python3
"""WP-15b Live Cross-Stack Runtime Integration Test:
Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
Sections: §1.2, §2.1, §3.2, §3.3, §3.4, §6.2
Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py

Compiles & links REAL sw/runtime (npu_runtime.c + pv_backend.c + sim_backend.cpp + csu_mmio_helper.c)
against REAL verif/pv_model/pv_worker.py and REAL Verilator Vnpu_top (PHYS_K0=8 & PHYS_K0=2),
executing real sw/compiler-compiled 2-Layer INT8 MLP `.npub` binaries end-to-end!
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verif.core_isg.test_l2_core_isg import RTL_SV_FILES

NPU_TOP_SV = REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv"
RUNTIME_C = REPO_ROOT / "sw" / "runtime" / "core" / "npu_runtime.c"
COMPILER_CODEGEN = REPO_ROOT / "sw" / "compiler" / "backend" / "codegen.py"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _det_w(n: int, seed: int, scale: float = 0.08) -> List[float]:
    out: List[float] = []
    x = seed
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFF_FFFF
        out.append((((x % 2001) - 1000) / 1000.0) * scale)
    return out


def runtime_sources_max_mtime() -> float:
    """Latest mtime across all sw/runtime C/C++/header/Makefile sources."""
    rt_dir = REPO_ROOT / "sw" / "runtime"
    mtimes: List[float] = []
    mk = rt_dir / "Makefile"
    if mk.is_file():
        mtimes.append(mk.stat().st_mtime)
    for sub in ("core", "hal", "include", "tools"):
        sd = rt_dir / sub
        if sd.is_dir():
            for p in sd.iterdir():
                if p.is_file() and p.suffix in {".c", ".cpp", ".h", ".hpp"}:
                    mtimes.append(p.stat().st_mtime)
    return max(mtimes, default=0.0)


def rtl_and_bridge_max_mtime() -> float:
    """Latest mtime across RTL SV sources and Verilator C++ bridge."""
    mtimes: List[float] = []
    bridge_cpp = REPO_ROOT / "verif" / "ut" / "common" / "npu_sim_bridge.cpp"
    if bridge_cpp.is_file():
        mtimes.append(bridge_cpp.stat().st_mtime)
    for rel in RTL_SV_FILES:
        p = REPO_ROOT / rel
        if p.is_file():
            mtimes.append(p.stat().st_mtime)
    return max(mtimes, default=0.0)


def build_npu_runtime_mac_lib() -> pathlib.Path:
    """Build or incrementally refresh `libnpu_runtime_mac.a` whenever sw/runtime sources change."""
    rt_build = REPO_ROOT / "build" / "verif_sw_runtime_lib"
    lib_mac = rt_build / "libnpu_runtime_mac.a"
    if not lib_mac.exists() or lib_mac.stat().st_mtime < runtime_sources_max_mtime():
        subprocess.run(
            ["make", "-C", str(REPO_ROOT / "sw" / "runtime"), f"BUILD_DIR={rt_build}", "lib_mac"],
            check=True,
            env=_env(),
        )
    return lib_mac


def build_npu_mlp_smoke_binary() -> pathlib.Path:
    """Build standalone Host C/C++ Runtime CLI `npu_mlp_smoke` (links libnpu_runtime_kv260.a)."""
    rt_build = REPO_ROOT / "build" / "verif_sw_runtime_lib"
    smoke_bin = rt_build / "npu_mlp_smoke"
    if not smoke_bin.exists() or smoke_bin.stat().st_mtime < runtime_sources_max_mtime():
        subprocess.run(
            ["make", "-C", str(REPO_ROOT / "sw" / "runtime"), f"BUILD_DIR={rt_build}", "npu_mlp_smoke"],
            check=True,
            env=_env(),
        )
    return smoke_bin


def build_runtime_e2e_binary(phys_k0: int, axi_data_w: int) -> pathlib.Path:
    """Build real libnpu_runtime_mac.a + Verilator Vnpu_top + test_runtime_hal_e2e."""
    lib_mac = build_npu_runtime_mac_lib()

    sim_build = REPO_ROOT / "build" / f"verif_wp15b_rt_k{phys_k0}"
    exe = sim_build / "Vnpu_top"
    src_cpp = REPO_ROOT / "verif" / "e2e" / "test_runtime_hal_e2e.cpp"
    newest_dep = max(
        src_cpp.stat().st_mtime,
        lib_mac.stat().st_mtime,
        runtime_sources_max_mtime(),
        rtl_and_bridge_max_mtime(),
    )
    if exe.exists() and exe.stat().st_mtime >= newest_dep:
        return exe
    sim_build.mkdir(parents=True, exist_ok=True)
    sv_paths = [str(REPO_ROOT / p) for p in RTL_SV_FILES if (REPO_ROOT / p).exists()]
    cmd = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "-j",
        "0",
        "--top-module",
        "npu_top",
        f"-GPHYS_K0={phys_k0}",
        f"-GAXI_DATA_W={axi_data_w}",
        "--x-initial",
        "unique",
        "--x-assign",
        "unique",
        "-Wno-DECLFILENAME",
        "-Wno-WIDTHEXPAND",
        "-Wno-WIDTHTRUNC",
        "-Wno-UNUSEDSIGNAL",
        f"-I{REPO_ROOT / 'rtl' / 'include'}",
        f"-I{REPO_ROOT / 'rtl' / 'common'}",
        "--Mdir",
        str(sim_build),
        "-CFLAGS",
        (
            f"-std=c++17 -O2 -DNPU_AXI_DATA_W={axi_data_w} "
            f"-I{REPO_ROOT / 'sw' / 'runtime' / 'include'} "
            f"-I{REPO_ROOT / 'sw' / 'runtime' / 'hal'} "
            f"-I{REPO_ROOT / 'sw' / 'runtime' / 'core'} "
            f"-I{REPO_ROOT / 'verif' / 'ut' / 'common'}"
        ),
        "-LDFLAGS",
        f"{lib_mac} -pthread",
        str(REPO_ROOT / "verif" / "ut" / "common" / "npu_sim_bridge.cpp"),
        str(REPO_ROOT / "verif" / "e2e" / "test_runtime_hal_e2e.cpp"),
        *sv_paths,
    ]
    subprocess.run(cmd, check=True, env=_env())
    return exe


class TestWp15bRuntimeIntegration(unittest.TestCase):
    @unittest.skipUnless(
        NPU_TOP_SV.exists() and RUNTIME_C.exists() and COMPILER_CODEGEN.exists(),
        "Wave 2B full-stack gate requires merged rtl/, sw/runtime/, and sw/compiler/",
    )
    def test_wp15b_real_runtime_pv_worker_and_verilator_k8_k2(self) -> None:
        """Full C/C++ Runtime API: real .onnx -> .npub -> PVBackend(pv_worker.py) == SimBackend(K0=8 & K0=2)."""
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx
        from sw.compiler.midend.graph_interpreter import eval_graph_int8

        exe_k8 = build_runtime_e2e_binary(phys_k0=8, axi_data_w=256)
        exe_k2 = build_runtime_e2e_binary(phys_k0=2, axi_data_w=128)
        worker_py = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"

        workloads = [
            ("mlp_16x64x64_res", 16, 64, 64, 64, True, False),
            ("mlp_13x48x48_tail", 13, 48, 32, 48, True, False),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            for name, m, di, dh, do, res, post_relu in workloads:
                with self.subTest(workload=name):
                    w1, b1 = _det_w(di * dh, 11), _det_w(dh, 12)
                    w2, b2 = _det_w(dh * do, 13), _det_w(do, 14)
                    x_f = _det_w(m * di, 15, scale=1.0)
                    onnx_blob = build_mlp_2layer_onnx(
                        m, di, dh, do, w1, b1, w2, b2, residual=res, post_res_relu=post_relu
                    )
                    npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

                    sx = art.graph_ir.tensors["X"].quant.scale[0]
                    zx = art.graph_ir.tensors["X"].quant.zero_point[0]
                    x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
                    y_ref = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]

                    npub_p = td_p / f"{name}.npub"
                    in_p = td_p / f"{name}_in.bin"
                    exp_p = td_p / f"{name}_exp.bin"
                    npub_p.write_bytes(npub_blob)
                    in_p.write_bytes(bytes(v & 0xFF for v in x_q))
                    exp_p.write_bytes(bytes(v & 0xFF for v in y_ref))

                    for k0, exe in ((8, exe_k8), (2, exe_k2)):
                        subprocess.run(
                            [str(exe), str(npub_p), str(in_p), str(exp_p), str(worker_py), str(k0)],
                            check=True,
                            env=_env(),
                        )


if __name__ == "__main__":
    unittest.main()
