#!/usr/bin/env python3
"""Python unittest orchestrator for L1 C++ Verilator 7-Module Boundary UT Suite.

Design-Doc: verif/docs/4.1_hw_dv_lld.md
Sections: §1.2, §3.1, §3.3, §3.4, §3.5, §6.3, §7.4
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, sw/runtime/hal/npu_sim_bridge.h
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import unittest
from typing import Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NPU_TOP_SV = REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv"
NPU_KV260_TOP_SV = REPO_ROOT / "rtl" / "soc_top" / "npu_kv260_top.sv"
BRIDGE_HDR = REPO_ROOT / "sw" / "runtime" / "hal" / "npu_sim_bridge.h"

RTL_SV_FILES = [
    "rtl/common/npu_p1_pkg.sv",
    "rtl/global_csu/global_csu.sv",
    "rtl/core_frontend/scalar_rf_256x32.sv",
    "rtl/core_frontend/core_frontend.sv",
    "rtl/tma/axi4_4kb_splitter.sv",
    "rtl/tma/tma_top.sv",
    "rtl/mxu/acc_dual_bank_32kb.sv",
    "rtl/mxu/ibuf_a_diag_8x256b.sv",
    "rtl/mxu/mac_pe.sv",
    "rtl/mxu/mxu_top.sv",
    "rtl/ppu/ppu_top.sv",
    "rtl/vector/lut_sram_4kb.sv",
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


def build_l1_verilator(
    phys_k0: int,
    axi_data_w: int,
    *,
    wdt_timeout_cyc: Optional[int] = None,
    async_axi_cdc: bool = False,
    coverage: bool = False,
) -> pathlib.Path:
    tag = f"k{phys_k0}"
    if wdt_timeout_cyc is not None:
        tag += f"_wdt{wdt_timeout_cyc}"
    if async_axi_cdc:
        tag += "_cdc"
    if coverage:
        tag += "_cov"
    build_dir = REPO_ROOT / "build" / f"verif_ut_l1_{tag}"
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
    ]
    if wdt_timeout_cyc is not None:
        cmd.append(f"-GWDT_TIMEOUT_CYC={wdt_timeout_cyc}")
    if async_axi_cdc:
        cmd.append("-GASYNC_AXI_CDC=1")
    if coverage:
        cmd.extend(["--coverage-line", "--coverage-branch", "--coverage-toggle"])
    cmd.extend(
        [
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
            (
                f"-std=c++17 -O2 -DNPU_AXI_DATA_W={axi_data_w} "
                f"-I{REPO_ROOT / 'sw' / 'runtime' / 'hal'} "
                f"-I{REPO_ROOT / 'sw' / 'runtime' / 'include'} "
                f"-I{REPO_ROOT / 'verif' / 'ut' / 'common'}"
            ),
            str(REPO_ROOT / "verif" / "ut" / "common" / "npu_sim_bridge.cpp"),
            str(REPO_ROOT / "verif" / "ut" / "ut_l1_suite.cpp"),
            *sv_paths,
        ]
    )
    subprocess.run(cmd, check=True, env=_env_with_homebrew())
    return build_dir / "Vnpu_top"


def build_and_run_l1_verilator(
    phys_k0: int,
    axi_data_w: int,
    extra_cfg: str = "seed=42,max_stall=4,axi_check=1",
    *,
    wdt_timeout_cyc: Optional[int] = None,
    async_axi_cdc: bool = False,
    coverage: bool = False,
    cov_out_path: Optional[pathlib.Path] = None,
) -> None:
    exe = build_l1_verilator(
        phys_k0,
        axi_data_w,
        wdt_timeout_cyc=wdt_timeout_cyc,
        async_axi_cdc=async_axi_cdc,
        coverage=coverage,
    )
    cfg = f"phys_k0={phys_k0},{extra_cfg}"
    if wdt_timeout_cyc is not None:
        cfg += ",wdt_mode=1"
    if cov_out_path is not None:
        cov_out_path.parent.mkdir(parents=True, exist_ok=True)
        cfg += f",cov={cov_out_path}"
    subprocess.run([str(exe), cfg], check=True, env=_env_with_homebrew())


def build_kv260_top_smoke(*, coverage: bool = False) -> pathlib.Path:
    tag = "kv260_top_cov" if coverage else "kv260_top"
    build_dir = REPO_ROOT / "build" / f"verif_ut_{tag}"
    build_dir.mkdir(parents=True, exist_ok=True)
    sv_list = [*RTL_SV_FILES, "rtl/soc_top/npu_kv260_top.sv"]
    sv_paths = [str(REPO_ROOT / p) for p in sv_list if (REPO_ROOT / p).exists()]
    cmd = [
        "verilator",
        "--cc",
        "--exe",
        "--build",
        "-j",
        "0",
        "--top-module",
        "npu_kv260_top",
    ]
    if coverage:
        cmd.extend(["--coverage-line", "--coverage-branch", "--coverage-toggle"])
    cmd.extend(
        [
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
            (
                f"-std=c++17 -O2 "
                f"-I{REPO_ROOT / 'sw' / 'runtime' / 'include'} "
                f"-I{REPO_ROOT / 'verif' / 'ut' / 'common'}"
            ),
            str(REPO_ROOT / "verif" / "ut" / "kv260_top_smoke.cpp"),
            *sv_paths,
        ]
    )
    subprocess.run(cmd, check=True, env=_env_with_homebrew())
    return build_dir / "Vnpu_kv260_top"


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
    def test_l1_suite_phys_k0_4(self) -> None:
        build_and_run_l1_verilator(phys_k0=4, axi_data_w=128)

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_l1_suite_phys_k0_2(self) -> None:
        build_and_run_l1_verilator(phys_k0=2, axi_data_w=128)

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_l1_csu_wdt_timeout_and_recovery(self) -> None:
        build_and_run_l1_verilator(
            phys_k0=8,
            axi_data_w=256,
            extra_cfg="seed=42,max_stall=2,axi_check=1",
            wdt_timeout_cyc=512,
        )

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_l1_xprop_unreset_datapath_multi_seed(self) -> None:
        """Verify unreset datapath (mac_pe / aux_reg / ibuf_a / ibuf_b) has 0 X-propagation across multi-seed --x-initial unique."""
        x_profiles = [
            "rand_reset=0",
            "rand_reset=1",
            "rand_reset=2,rand_seed=1337",
            "rand_reset=2,rand_seed=20260416",
            "rand_reset=2,rand_seed=3405691582",
            "rand_reset=2,rand_seed=324508639",
            "rand_reset=2,rand_seed=3735928559",
            "rand_reset=2,rand_seed=99991",
        ]
        # Full 7-module L1 suite under all-0, all-1, and random initial state on K0=8
        for xp in x_profiles[:3]:
            build_and_run_l1_verilator(
                phys_k0=8,
                axi_data_w=256,
                extra_cfg=f"seed=42,max_stall=4,axi_check=1,{xp}",
            )
        # All 8 X-init profiles hammered on 3-stage mac_pe hazard suite & Phase 2A-2 vision chain across PHYS_K0 in {8, 4, 2}
        for k0, dw in ((8, 256), (4, 128), (2, 128)):
            exe = build_l1_verilator(phys_k0=k0, axi_data_w=dw)
            for xp in x_profiles:
                cfg = f"phys_k0={k0},seed=42,max_stall=4,axi_check=1,mxu_only=1,{xp}"
                subprocess.run([str(exe), cfg], check=True, env=_env_with_homebrew())
                cfg_v = f"phys_k0={k0},seed=42,max_stall=4,axi_check=1,vision_only=1,{xp}"
                subprocess.run([str(exe), cfg_v], check=True, env=_env_with_homebrew())

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_l1_async_axi_cdc_coprime_clocks(self) -> None:
        """True asynchronous dual-clock CDC stress (ASYNC_AXI_CDC=1) at coprime clk_core:clk_axi ratios 100:173 and 173:100."""
        exe = build_l1_verilator(phys_k0=8, axi_data_w=256, async_axi_cdc=True)
        for core_f, axi_f in ((100, 173), (173, 100)):
            cfg = (
                f"phys_k0=8,seed=42,max_stall=4,axi_check=1,"
                f"cdc_stress=1,core_freq={core_f},axi_freq={axi_f},rand_reset=2,rand_seed={core_f * 997 + axi_f}"
            )
            subprocess.run([str(exe), cfg], check=True, env=_env_with_homebrew())

    @unittest.skipUnless(
        NPU_KV260_TOP_SV.exists() and NPU_TOP_SV.exists(),
        "Requires rtl/soc_top/npu_kv260_top.sv and npu_top.sv",
    )
    def test_kv260_top_wrapper_smoke(self) -> None:
        """End-to-end Verilator smoke on rtl/soc_top/npu_kv260_top.sv (ap_rst_n, 32b s_axil, 128b m_axi 48b addr, GEMM+PPU+TMA_ST, irq_out)."""
        exe = build_kv260_top_smoke(coverage=False)
        subprocess.run([str(exe)], check=True, env=_env_with_homebrew())


if __name__ == "__main__":
    unittest.main()
