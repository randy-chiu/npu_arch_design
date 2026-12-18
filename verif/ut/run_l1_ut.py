#!/usr/bin/env python3
"""Python unittest orchestrator for L1 C++ Verilator UT suite (PHYS_K0=8 & PHYS_K0=2)."""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NPU_TOP_SV = REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv"
BRIDGE_HDR = REPO_ROOT / "sw" / "runtime" / "hal" / "npu_sim_bridge.h"

RTL_SV_FILES = [
    "rtl/common/npu_p1_pkg.sv",
    "rtl/global_csu/global_csu.sv",
    "rtl/core_frontend/scalar_rf_256x32.sv",
    "rtl/core_frontend/core_frontend.sv",
    "rtl/tma/axi4_4kb_splitter.sv",
    "rtl/tma/tma_top.sv",
    "rtl/mxu/acc_dual_bank_32kb.sv",
    "rtl/mxu/mxu_top.sv",
    "rtl/ppu/ppu_top.sv",
    "rtl/vector/vector_top.sv",
    "rtl/l1_xbar/sp_sram_512x256.sv",
    "rtl/l1_xbar/l1_xbar.sv",
    "rtl/soc_top/async_fifo_gray.sv",
    "rtl/soc_top/npu_top.sv",
]


def _env_with_homebrew() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    return env


def build_and_run_l1_verilator(phys_k0: int, axi_data_w: int, extra_cfg: str = "seed=42,max_stall=4,axi_check=1") -> None:
    build_dir = REPO_ROOT / "build" / f"verif_ut_l1_k{phys_k0}"
    build_dir.mkdir(parents=True, exist_ok=True)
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
        str(build_dir),
        "-CFLAGS",
        f"-std=c++17 -O2 -DNPU_AXI_DATA_W={axi_data_w} -I{REPO_ROOT / 'sw' / 'runtime' / 'hal'} -I{REPO_ROOT / 'sw' / 'runtime' / 'include'} -I{REPO_ROOT / 'verif' / 'ut' / 'common'}",
        str(REPO_ROOT / "verif" / "ut" / "common" / "npu_sim_bridge.cpp"),
        str(REPO_ROOT / "verif" / "ut" / "ut_l1_suite.cpp"),
        *sv_paths,
    ]
    env = _env_with_homebrew()
    subprocess.run(cmd, check=True, env=env)
    exe = build_dir / "Vnpu_top"
    subprocess.run([str(exe), f"phys_k0={phys_k0},{extra_cfg}"], check=True, env=env)


class TestL1VerilatorUT(unittest.TestCase):
    def test_axi4_protocol_checker_cpp_syntax(self) -> None:
        """Always verify axi4_protocol_checker.hpp compiles cleanly with clang++ -Werror."""
        env = _env_with_homebrew()
        res = subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-x",
                "c++-header",
                "-fsyntax-only",
                str(REPO_ROOT / "verif" / "ut" / "common" / "axi4_protocol_checker.hpp"),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_l1_suite_phys_k0_8(self) -> None:
        build_and_run_l1_verilator(phys_k0=8, axi_data_w=256)

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_l1_suite_phys_k0_2(self) -> None:
        build_and_run_l1_verilator(phys_k0=2, axi_data_w=128)


if __name__ == "__main__":
    unittest.main()
