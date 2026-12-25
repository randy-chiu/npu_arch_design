#!/usr/bin/env python3
"""4.4 Sys & E2E QA: Driver & Runtime Robustness (TC-CPUSW-DRV-* & TC-CPUSW-RT-*) on PV & SimBackend.

Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
Sections: §2.1, §4.2, §4.4, §5.1, §5.2, §5.3, §5.4, §6.2, §6.4
Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py
"""
from __future__ import annotations

import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from typing import Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.npu_isa_v1 import CsuMmio
from sw.compiler.ir.npub_format import pack_npub, unpack_npub
from verif.core_isg.npu_isg import IsgTestCase, NpuIsg
from verif.core_isg.test_l2_core_isg import RTL_SV_FILES, build_l2_runner, run_case_on_verilator
from verif.e2e.bundle_schema import build_mlp2_golden_bundle, run_bundle_on_pv
from verif.e2e.fixtures.gen_e2e_fixtures import FIXTURES_DIR, det_floats
from verif.e2e.test_wp15b_runtime_integration import (
    build_npu_mlp_smoke_binary,
    build_npu_runtime_mac_lib,
    rtl_and_bridge_max_mtime,
    runtime_sources_max_mtime,
)
from verif.pv_model.npu_pv_model import (
    NPU_ERR_HW_FAULT,
    NPU_OK,
    PVModel,
    PvMemoryModel,
)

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


def _compile_mlp_to_files(
    td: pathlib.Path,
    name: str,
    m: int,
    di: int,
    dh: int,
    do: int,
    res: bool,
    post_relu: bool,
    seed: int,
) -> Dict[str, pathlib.Path | int]:
    from sw.compiler.backend.codegen import compile_onnx_to_npub
    from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx
    from sw.compiler.midend.graph_interpreter import eval_graph_int8

    w1, b1 = _det_w(di * dh, seed + 1), _det_w(dh, seed + 2)
    w2, b2 = _det_w(dh * do, seed + 3), _det_w(do, seed + 4)
    x_f = _det_w(m * di, seed + 5, scale=1.0)
    onnx_b = build_mlp_2layer_onnx(
        m, di, dh, do, w1, b1, w2, b2, residual=res, post_res_relu=post_relu
    )
    npub, art = compile_onnx_to_npub(onnx_b, [{"X": x_f}])
    _, cmd, wgt, const = unpack_npub(npub)

    sx = art.graph_ir.tensors["X"].quant.scale[0]
    zx = art.graph_ir.tensors["X"].quant.zero_point[0]
    x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
    y_ref = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]

    npub_p = td / f"{name}.npub"
    in_p = td / f"{name}_in.bin"
    exp_p = td / f"{name}_exp.bin"
    cmd_p = td / f"{name}_cmd.bin"
    wgt_p = td / f"{name}_wgt.bin"
    const_p = td / f"{name}_const.bin"
    npub_p.write_bytes(npub)
    in_p.write_bytes(bytes(v & 0xFF for v in x_q))
    exp_p.write_bytes(bytes(v & 0xFF for v in y_ref))
    cmd_p.write_bytes(cmd)
    wgt_p.write_bytes(wgt)
    if const:
        const_p.write_bytes(const)
    return {
        "npub": npub_p,
        "inp": in_p,
        "exp": exp_p,
        "cmd": cmd_p,
        "wgt": wgt_p,
        "const": const_p if const else pathlib.Path("-"),
        "arena_size": art.arena_size,
    }


def build_robustness_sim_binary(
    phys_k0: int,
    axi_data_w: int,
    *,
    wdt_timeout_cyc: Optional[int] = None,
) -> pathlib.Path:
    """Build real libnpu_runtime_mac.a + Verilator Vnpu_top + test_drv_robustness_sim."""
    lib_mac = build_npu_runtime_mac_lib()

    tag = f"k{phys_k0}" if wdt_timeout_cyc is None else f"k{phys_k0}_wdt{wdt_timeout_cyc}"
    sim_build = REPO_ROOT / "build" / f"verif_drv_robust_{tag}"
    exe = sim_build / "Vnpu_top"
    src_cpp = REPO_ROOT / "verif" / "e2e" / "test_drv_robustness_sim.cpp"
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
    ]
    if wdt_timeout_cyc is not None:
        cmd.append(f"-GWDT_TIMEOUT_CYC={wdt_timeout_cyc}")
    cmd.extend([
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
        str(src_cpp),
        *sv_paths,
    ])
    subprocess.run(cmd, check=True, env=_env())
    return exe


class TestDriverAndRuntimeRobustness(unittest.TestCase):
    def test_tc_cpusw_drv_02_gt4gb_48bit_dma(self) -> None:
        """TC-CPUSW-DRV-02: Identical 2-Layer MLP bit-exact at low (<4GB) vs high (>4GB, 0x000F_1234_0000) on PV."""
        with tempfile.TemporaryDirectory() as td:
            bundle = build_mlp2_golden_bundle(
                pathlib.Path(td) / "b_48b",
                bundle_id="mlp2_48b",
                m=16, d_in=64, d_hid=64, d_out=64, seed=11,
            )
            r_lo, y_lo = run_bundle_on_pv(bundle, high_48b_base=0x0000_1000_0000)
            r_hi, y_hi = run_bundle_on_pv(bundle, high_48b_base=0x000F_1234_0000)
            self.assertEqual(r_lo.status, NPU_OK)
            self.assertEqual(r_hi.status, NPU_OK)
            self.assertEqual(y_lo, bundle.expected_output_bytes)
            self.assertEqual(y_hi, bundle.expected_output_bytes)

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and COMPILER_CODEGEN.exists(),
        "Requires merged rtl/ and sw/compiler/",
    )
    def test_tc_cpusw_drv_02b_gt4gb_48bit_dma_pv_and_sim_k8_k2(self) -> None:
        """4.4 High 48-bit (>4GB) Physical Addressing: PV == Sim(K0=8) == Sim(K0=2) across 4 bases up to 0x00AB_CD00_0000."""
        exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
        exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)
        pv = PVModel()

        with tempfile.TemporaryDirectory() as td:
            f = _compile_mlp_to_files(pathlib.Path(td), "mlp_48b", 13, 48, 32, 48, True, False, seed=31)
            cmd = pathlib.Path(f["cmd"]).read_bytes()
            wgt = pathlib.Path(f["wgt"]).read_bytes()
            inp = pathlib.Path(f["inp"]).read_bytes()
            exp = pathlib.Path(f["exp"]).read_bytes()
            arena_sz = int(f["arena_size"])
            const_p = pathlib.Path(f["const"])
            const = b"" if str(const_p) == "-" else const_p.read_bytes()
            out_len = len(exp)

            bases_to_test: List[Tuple[str, int]] = [
                ("low_lt4gb", 0x0000_1000_0000),
                ("boundary_4gb", 0x0001_0000_0000),
                ("high_48b_0x000F", 0x000F_1234_0000),
                ("high_48b_0x00AB", 0x00AB_CD00_0000),
            ]
            for tag, base in bases_to_test:
                with self.subTest(addr_region=tag, base=hex(base)):
                    cmd_p = base
                    bw = base + 0x10_0000
                    ba = base + 0x20_0000
                    binp = base + 0x30_0000
                    bout = base + 0x40_0000
                    bconst = base + 0x50_0000
                    ext_bases = [bw, ba, 0, 0, binp, bout, bconst, 0]

                    # 1. PVModel at this 48-bit physical base
                    mem = PvMemoryModel()
                    mem.write_bytes(cmd_p, cmd)
                    mem.write_bytes(bw, wgt)
                    mem.write_bytes(ba, bytes(max(64, arena_sz)))
                    mem.write_bytes(binp, inp)
                    mem.write_bytes(bout, bytes([0xDE] * (out_len + 64)))
                    if const:
                        mem.write_bytes(bconst, const)
                    pv_res = pv.run_job(mem, cmd_p, len(cmd), ext_bases)
                    self.assertEqual(pv_res.status, NPU_OK)
                    self.assertEqual(mem.read_bytes(bout, out_len), exp)
                    self.assertEqual(mem.read_bytes(bout + out_len, 64), bytes([0xDE] * 64))

                    # 2. Verilator SimBackend (K0=8 & K0=2) at the exact same 48-bit physical base
                    ddr_init = [
                        (bw, wgt),
                        (ba, bytes(max(64, arena_sz))),
                        (binp, inp),
                        (bout, bytes([0xDE] * (out_len + 64))),
                    ]
                    if const:
                        ddr_init.append((bconst, const))
                    tc = IsgTestCase(0, f"addr48_{tag}", cmd_p, cmd, ext_bases, ddr_init, [(bout, out_len + 64)])
                    for lbl, exe, cfg in (
                        ("K0=8", exe_k8, "phys_k0=8,seed=17,max_stall=4,axi_check=1"),
                        ("K0=2", exe_k2, "phys_k0=2,seed=17,max_stall=4,axi_check=1"),
                    ):
                        sim = run_case_on_verilator(exe, tc, cfg)
                        self.assertEqual(sim["rc"], 0, msg=f"{tag} {lbl} timeout")
                        self.assertEqual(sim["axi_violations"], 0, msg=f"{tag} {lbl} AXI violation")
                        self.assertEqual(sim["irq_status"], 1)
                        self.assertEqual(sim["out_blobs"][0][:out_len], exp, msg=f"{tag} {lbl} != golden")
                        self.assertEqual(sim["out_blobs"][0][out_len:], bytes([0xDE] * 64))

    def test_tc_cpusw_drv_03_all_faults_and_soft_reset_recovery(self) -> None:
        """TC-CPUSW-DRV-03: Fault injection -> soft_reset -> immediate clean MLP recovery on PV."""
        with tempfile.TemporaryDirectory() as td:
            bundle = build_mlp2_golden_bundle(
                pathlib.Path(td) / "b_rec",
                bundle_id="mlp2_rec",
                m=16, d_in=32, d_hid=32, d_out=32, seed=22,
            )
            _, cmd, wgt, _ = unpack_npub(bundle.npub_bytes)
            pv = PVModel()

            for kind in ("ILLEGAL_INSN", "L1_OOB", "EVENT_OVF", "LOOP_STACK_ERR"):
                ftc = NpuIsg(7).generate_fault_case(kind)
                fres = pv.run_job(ftc.build_pv_memory(), ftc.cmd_paddr, len(ftc.cmd_bytes), ftc.ext_bases)
                self.assertEqual(fres.status, NPU_ERR_HW_FAULT)
                self.assertEqual(fres.irq_status, 1 << ftc.expected_irq_bit)

                pv.mmio_write32(int(CsuMmio.CSU_SOFT_RESET), 0x8000_0000)
                self.assertEqual(pv.mmio_read32(int(CsuMmio.CSU_IRQ_STATUS)), 0)
                self.assertEqual((pv.mmio_read32(int(CsuMmio.CSU_CORE0_BASE) + int(CsuMmio.CSU_CORE_STATUS_OFF)) >> 30) & 3, 0)

                ddr = PvMemoryModel()
                ddr.write_bytes(0x10000, cmd)
                ddr.write_bytes(0x20000, wgt)
                ddr.write_bytes(0x30000, bundle.input_bytes)
                res = pv.run_job(ddr, 0x10000, len(cmd), [0x20000, 0x40000, 0, 0, 0x30000, 0x50000, 0, 0])
                self.assertEqual(res.status, NPU_OK, msg=f"Recovery failed after {kind}")
                self.assertEqual(ddr.read_bytes(0x50000, len(bundle.expected_output_bytes)), bundle.expected_output_bytes)

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and RUNTIME_C.exists() and COMPILER_CODEGEN.exists(),
        "Requires merged rtl/, sw/runtime/, and sw/compiler/",
    )
    def test_tc_cpusw_drv_03b_fault_soft_reset_recovery_dual_pv_and_sim_k8_k2(self) -> None:
        """4.4 Dual-Backend Fault->Soft-Reset->Valid .npub Recovery on PVBackend & SimBackend (K0=8 & K0=2)."""
        exe_k8 = build_robustness_sim_binary(phys_k0=8, axi_data_w=256)
        exe_k2 = build_robustness_sim_binary(phys_k0=2, axi_data_w=128)
        worker_py = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            mf = _compile_mlp_to_files(td_p, "valid_rec", 16, 64, 64, 64, True, False, seed=41)
            for kind in ("ILLEGAL_INSN", "L1_OOB", "EVENT_OVF", "LOOP_STACK_ERR"):
                ftc = NpuIsg(7).generate_fault_case(kind)
                fcmd_p = td_p / f"fault_{kind}.bin"
                fcmd_p.write_bytes(ftc.cmd_bytes)
                for k0, exe in ((8, exe_k8), (2, exe_k2)):
                    with self.subTest(fault=kind, phys_k0=k0):
                        proc = subprocess.run(
                            [
                                str(exe),
                                "fault-recover",
                                str(mf["npub"]),
                                str(mf["inp"]),
                                str(mf["exp"]),
                                str(fcmd_p),
                                str(ftc.expected_irq_bit),
                                str(worker_py),
                                str(k0),
                                kind,
                            ],
                            capture_output=True,
                            text=True,
                            env=_env(),
                        )
                        self.assertEqual(
                            proc.returncode,
                            0,
                            msg=f"fault-recover({kind}, K0={k0}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                        )

            # Also verify AXI_BUS_ERR (SLVERR injected on DMA read) -> Soft-Reset -> clean .npub recovery
            for k0, exe in ((8, exe_k8), (2, exe_k2)):
                with self.subTest(fault="AXI_BUS_ERR", phys_k0=k0):
                    proc = subprocess.run(
                        [
                            str(exe),
                            "axi-fault-recover",
                            str(mf["npub"]),
                            str(mf["inp"]),
                            str(mf["exp"]),
                            str(k0),
                        ],
                        capture_output=True,
                        text=True,
                        env=_env(),
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        msg=f"axi-fault-recover(K0={k0}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                    )

    def test_tc_cpusw_rt_01_back_to_back_context_isolation(self) -> None:
        """TC-CPUSW-RT-01: Run Bundle A -> Bundle B (tail) -> Bundle A on same PVModel, zero crosstalk."""
        with tempfile.TemporaryDirectory() as td:
            b_a = build_mlp2_golden_bundle(pathlib.Path(td) / "a", bundle_id="a", m=16, d_in=64, d_hid=64, d_out=64, seed=1)
            b_b = build_mlp2_golden_bundle(pathlib.Path(td) / "b", bundle_id="b", m=13, d_in=48, d_hid=32, d_out=48, seed=2)
            pv = PVModel()

            def exec_on_same_pv(b):
                _, cmd, wgt, _ = unpack_npub(b.npub_bytes)
                ddr = PvMemoryModel()
                ddr.write_bytes(0x10000, cmd)
                ddr.write_bytes(0x20000, wgt)
                ddr.write_bytes(0x30000, b.input_bytes)
                res = pv.run_job(ddr, 0x10000, len(cmd), [0x20000, 0x40000, 0, 0, 0x30000, 0x50000, 0, 0])
                self.assertEqual(res.status, NPU_OK)
                return ddr.read_bytes(0x50000, len(b.expected_output_bytes))

            y_a1 = exec_on_same_pv(b_a)
            y_b = exec_on_same_pv(b_b)
            y_a2 = exec_on_same_pv(b_a)
            self.assertEqual(y_a1, b_a.expected_output_bytes)
            self.assertEqual(y_b, b_b.expected_output_bytes)
            self.assertEqual(y_a2, y_a1)

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and RUNTIME_C.exists() and COMPILER_CODEGEN.exists(),
        "Requires merged rtl/, sw/runtime/, and sw/compiler/",
    )
    def test_tc_cpusw_rt_01b_multimodel_alternating_zero_crosstalk_pv_and_sim_k8_k2(self) -> None:
        """4.4 Multi-Model Alternating Inference (Large 32x128 / Small Tail 13x37 / Multi-Tile Arena>0 48x128)
        back-to-back without soft_reset on PVBackend & SimBackend (K0=8 & K0=2)."""
        exe_k8 = build_robustness_sim_binary(phys_k0=8, axi_data_w=256)
        exe_k2 = build_robustness_sim_binary(phys_k0=2, axi_data_w=128)
        worker_py = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            m0 = _compile_mlp_to_files(td_p, "m0_large_32x128", 32, 128, 128, 128, True, False, seed=101)
            m1 = _compile_mlp_to_files(td_p, "m1_small_tail_13x37", 13, 37, 45, 37, True, True, seed=202)
            m2 = _compile_mlp_to_files(td_p, "m2_arena_48x64x128", 48, 64, 128, 64, False, False, seed=303)
            self.assertEqual(m0["arena_size"], 0)
            self.assertGreater(int(m2["arena_size"]), 0)

            for k0, exe in ((8, exe_k8), (2, exe_k2)):
                with self.subTest(phys_k0=k0):
                    proc = subprocess.run(
                        [
                            str(exe),
                            "multi-model",
                            str(worker_py),
                            str(k0),
                            str(m0["npub"]), str(m0["inp"]), str(m0["exp"]),
                            str(m1["npub"]), str(m1["inp"]), str(m1["exp"]),
                            str(m2["npub"]), str(m2["inp"]), str(m2["exp"]),
                        ],
                        capture_output=True,
                        text=True,
                        env=_env(),
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        msg=f"multi-model (K0={k0}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                    )

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and RUNTIME_C.exists() and COMPILER_CODEGEN.exists(),
        "Requires merged rtl/, sw/runtime/, and sw/compiler/",
    )
    def test_tc_cpusw_drv_04_strict_cache_dirty_failure_negative_self_check(self) -> None:
        """4.4 strict_cache=1 Negative Self-Check: deliberately omitting H2D CLEAN or D2H INVALIDATE
        MUST fail golden match, and restoring sync_cache or using npu_session_run MUST pass 0-ULP (K0=8 & K0=2)."""
        exe_k8 = build_robustness_sim_binary(phys_k0=8, axi_data_w=256)
        exe_k2 = build_robustness_sim_binary(phys_k0=2, axi_data_w=128)

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            mf = _compile_mlp_to_files(td_p, "cache_neg", 16, 64, 64, 64, True, False, seed=77)
            for k0, exe in ((8, exe_k8), (2, exe_k2)):
                with self.subTest(phys_k0=k0):
                    proc = subprocess.run(
                        [
                            str(exe),
                            "strict-cache-neg",
                            str(mf["npub"]),
                            str(mf["inp"]),
                            str(mf["exp"]),
                            str(mf["cmd"]),
                            str(mf["wgt"]),
                            str(mf["arena_size"]),
                            str(mf["const"]),
                            str(k0),
                        ],
                        capture_output=True,
                        text=True,
                        env=_env(),
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        msg=f"strict-cache-neg (K0={k0}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                    )

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and RUNTIME_C.exists() and COMPILER_CODEGEN.exists(),
        "Requires merged rtl/, sw/runtime/, and sw/compiler/",
    )
    def test_w4_e2e_eco03_zero_trust_fence_and_legacy_fallback(self) -> None:
        """W4-E2E-ECO03: SW-ECO-03 zero-trust O(1) 8-slot physical fence negative cases (undersized Slot 4/5/2,
        unbound Slot 7, 64B unaligned, 48b wrap, corrupted 0x70-0x7F reserved with/without recomputed CRC)
        intercepted pre-doorbell (`submit_count == 0`, `NPU_ERR_INVALID_ARG`), PLUS legacy `(0,0,0)`
        `ext_io_min_bytes` backward-compatibility fallback scan E2E execution on PV & Sim(K0=8/2) + `npu_mlp_smoke`.
        """
        exe_k8 = build_robustness_sim_binary(phys_k0=8, axi_data_w=256)
        exe_k2 = build_robustness_sim_binary(phys_k0=2, axi_data_w=128)
        smoke_bin = build_npu_mlp_smoke_binary()
        worker_py = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"
        python_bin = "/opt/homebrew/bin/python3" if pathlib.Path("/opt/homebrew/bin/python3").is_file() else sys.executable

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            mf = _compile_mlp_to_files(td_p, "eco03_base", 13, 48, 32, 48, True, False, seed=61)
            valid_npub = pathlib.Path(mf["npub"]).read_bytes()
            hdr, cmd, wgt, const = unpack_npub(valid_npub)
            self.assertEqual(hdr.ext_io_min_bytes, (624, 624, 0))
            self.assertEqual(valid_npub[0x70:0x80], b"\x00" * 16)

            # 1) Legacy (0,0,0) ext_io_min_bytes container (40 zero bytes at 0x58-0x7F)
            legacy_npub = pack_npub(
                cmd,
                wgt_bytes=wgt,
                const_bytes=const,
                req_cap_mask=hdr.req_cap_mask,
                arena_size=hdr.arena_size,
                kv_size=hdr.kv_size,
                ext_io_min_bytes=(0, 0, 0),
            )
            self.assertEqual(legacy_npub[0x58:0x80], b"\x00" * 40)

            # 2) Non-zero Slot 7 ext_io_min_bytes[2] = 64
            ext7_npub = pack_npub(
                cmd,
                wgt_bytes=wgt,
                const_bytes=const,
                req_cap_mask=hdr.req_cap_mask,
                arena_size=hdr.arena_size,
                kv_size=hdr.kv_size,
                ext_io_min_bytes=(hdr.ext_io_min_bytes[0], hdr.ext_io_min_bytes[1], 64),
            )

            # 3) Non-zero KV pool requirement (kv_size = 4096)
            kv_npub = pack_npub(
                cmd,
                wgt_bytes=wgt,
                const_bytes=const,
                req_cap_mask=hdr.req_cap_mask,
                arena_size=hdr.arena_size,
                kv_size=4096,
                ext_io_min_bytes=hdr.ext_io_min_bytes,
            )

            # 4) Corrupted 0x70-0x7F reserved[16] WITH recomputed valid header_crc32
            bad_rsvd_valid_crc = bytearray(valid_npub)
            bad_rsvd_valid_crc[0x70] = 0x01
            struct.pack_into("<I", bad_rsvd_valid_crc, 0x50, 0)
            re_hcrc = zlib.crc32(bytes(bad_rsvd_valid_crc[:128])) & 0xFFFF_FFFF
            struct.pack_into("<I", bad_rsvd_valid_crc, 0x50, re_hcrc)

            # 5) Corrupted 0x70-0x7F reserved[16] WITHOUT recomputing CRC
            bad_rsvd_raw = bytearray(valid_npub)
            bad_rsvd_raw[0x7F] = 0xFF

            legacy_p = td_p / "legacy_zero.npub"
            ext7_p = td_p / "ext7_nonzero.npub"
            kv_p = td_p / "kv4096.npub"
            bad_rsvd_vc_p = td_p / "bad_rsvd_valid_crc.npub"
            bad_rsvd_raw_p = td_p / "bad_rsvd_raw.npub"
            legacy_p.write_bytes(legacy_npub)
            ext7_p.write_bytes(ext7_npub)
            kv_p.write_bytes(kv_npub)
            bad_rsvd_vc_p.write_bytes(bytes(bad_rsvd_valid_crc))
            bad_rsvd_raw_p.write_bytes(bytes(bad_rsvd_raw))

            # Verify legacy (0,0,0) .npub executes 0-ULP through standalone production CLI `npu_mlp_smoke`
            legacy_smoke_out = td_p / "legacy_smoke_out.bin"
            sproc = subprocess.run(
                [
                    str(smoke_bin),
                    "--backend",
                    "pv",
                    "--worker",
                    str(worker_py),
                    "--python",
                    python_bin,
                    "--npub",
                    str(legacy_p),
                    "--input",
                    str(mf["inp"]),
                    "--output",
                    str(legacy_smoke_out),
                    "--expected",
                    str(mf["exp"]),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                env=_env(),
            )
            self.assertEqual(
                sproc.returncode,
                0,
                msg=f"npu_mlp_smoke failed on legacy (0,0,0) .npub:\n{sproc.stdout}\n{sproc.stderr}",
            )
            self.assertEqual(legacy_smoke_out.read_bytes(), pathlib.Path(mf["exp"]).read_bytes())

            # Verify full SW-ECO-03 negative fence + legacy fallback scan on PV & SimBackend (K0=8 & K0=2)
            for k0, exe in ((8, exe_k8), (2, exe_k2)):
                with self.subTest(phys_k0=k0):
                    proc = subprocess.run(
                        [
                            str(exe),
                            "eco03-fence",
                            str(mf["npub"]),
                            str(mf["inp"]),
                            str(mf["exp"]),
                            str(legacy_p),
                            str(ext7_p),
                            str(kv_p),
                            str(bad_rsvd_vc_p),
                            str(bad_rsvd_raw_p),
                            str(worker_py),
                            str(k0),
                        ],
                        capture_output=True,
                        text=True,
                        env=_env(),
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        msg=f"eco03-fence (K0={k0}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                    )

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and RUNTIME_C.exists() and COMPILER_CODEGEN.exists(),
        "Requires merged rtl/, sw/runtime/, and sw/compiler/",
    )
    def test_w4_e2e_wdt6_fault_soft_reset_recovery(self) -> None:
        """W4-E2E-WDT6: 6th hardware fault source `WDT_TIMEOUT` (IRQ Bit 6, 0x40) on PVBackend &
        SimBackend (K0=8, WDT_TIMEOUT_CYC=512) -> CSU_SOFT_RESET -> immediate clean .npub 0-ULP recovery.
        """
        exe_wdt = build_robustness_sim_binary(phys_k0=8, axi_data_w=256, wdt_timeout_cyc=512)
        worker_py = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            mf = _compile_mlp_to_files(td_p, "wdt_rec", 16, 64, 64, 64, True, False, seed=81)
            ftc = NpuIsg(7).generate_fault_case("WDT_TIMEOUT")
            fcmd_p = td_p / "fault_WDT_TIMEOUT.bin"
            fcmd_p.write_bytes(ftc.cmd_bytes)
            proc = subprocess.run(
                [
                    str(exe_wdt),
                    "fault-recover",
                    str(mf["npub"]),
                    str(mf["inp"]),
                    str(mf["exp"]),
                    str(fcmd_p),
                    str(ftc.expected_irq_bit),
                    str(worker_py),
                    "8",
                    "WDT_TIMEOUT",
                ],
                capture_output=True,
                text=True,
                env=_env(),
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"WDT_TIMEOUT fault-recover failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

    def test_44_sys_e2e_sufficiency_scorecard(self) -> None:
        """4.4 Sufficiency Scorecard: verify all mandatory system-robustness & Wave 4 pillars exist in this suite."""
        required_methods = {
            "test_tc_cpusw_drv_02b_gt4gb_48bit_dma_pv_and_sim_k8_k2",
            "test_tc_cpusw_drv_03b_fault_soft_reset_recovery_dual_pv_and_sim_k8_k2",
            "test_tc_cpusw_rt_01b_multimodel_alternating_zero_crosstalk_pv_and_sim_k8_k2",
            "test_tc_cpusw_drv_04_strict_cache_dirty_failure_negative_self_check",
            "test_w4_e2e_eco03_zero_trust_fence_and_legacy_fallback",
            "test_w4_e2e_wdt6_fault_soft_reset_recovery",
        }
        present = {m for m in dir(self) if m.startswith("test_")}
        self.assertTrue(required_methods.issubset(present), msg=f"Missing 4.4 pillars: {required_methods - present}")
        self.assertTrue((REPO_ROOT / "verif" / "e2e" / "test_drv_robustness_sim.cpp").exists())


if __name__ == "__main__":
    unittest.main()
