#!/usr/bin/env python3
"""L2 Core ISG + Epoch Byte-Level SCB + Dual PHYS_K0 + Dual X-Init Regression."""
from __future__ import annotations

import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.npu_isa_v1 import CSU_IRQ_BITS
from verif.core_isg.epoch_scb import EpochScoreboard
from verif.core_isg.npu_isg import IsgTestCase, NpuIsg
from verif.pv_model.npu_pv_model import NPU_OK, PVModel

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


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    return env


def build_l2_runner(phys_k0: int, axi_data_w: int) -> pathlib.Path:
    build_dir = REPO_ROOT / "build" / f"verif_l2_k{phys_k0}"
    exe = build_dir / "Vnpu_top"
    if exe.exists():
        return exe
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
        str(REPO_ROOT / "verif" / "core_isg" / "l2_runner.cpp"),
        *sv_paths,
    ]
    subprocess.run(cmd, check=True, env=_env())
    return exe


def run_case_on_verilator(
    exe: pathlib.Path,
    tc: IsgTestCase,
    cfg: str = "seed=42,max_stall=4,axi_check=1",
    extra_args: List[str] | None = None,
    max_cycles: int = 500_000,
) -> Dict[str, object]:
    with tempfile.TemporaryDirectory() as td:
        in_p = pathlib.Path(td) / "in.bin"
        out_p = pathlib.Path(td) / "out.bin"
        init_segs = [(tc.cmd_paddr, tc.cmd_bytes), *tc.ddr_init]
        with open(in_p, "wb") as f:
            f.write(
                struct.pack(
                    "<QII8QII",
                    tc.cmd_paddr,
                    len(tc.cmd_bytes),
                    max_cycles,
                    *tc.ext_bases,
                    len(init_segs),
                    len(tc.output_regions),
                )
            )
            for p, d in init_segs:
                f.write(struct.pack("<QI", p, len(d)))
                f.write(d)
            for p, l in tc.output_regions:
                f.write(struct.pack("<QI", p, l))

        args = [str(exe), str(in_p), str(out_p), cfg] + list(extra_args or [])
        subprocess.run(args, check=True, env=_env())

        raw = out_p.read_bytes()
        off = 0
        rc, total_cycles, pb0, pb1, pb2, pb3, pb4, comp, irq_st, fault_pc, axi_viol, n_bresp = (
            struct.unpack_from("<iQ5IIIIII", raw, off)
        )
        off += struct.calcsize("<iQ5IIIIII")
        bresp_events: List[Tuple[int, bytes]] = []
        for _ in range(n_bresp):
            p, l = struct.unpack_from("<QI", raw, off)
            off += 12
            bresp_events.append((p, raw[off : off + l]))
            off += l
        out_blobs: List[bytes] = []
        for _, l in tc.output_regions:
            out_blobs.append(raw[off : off + l])
            off += l
        return {
            "rc": rc,
            "total_cycles": total_cycles,
            "pipe_busy": (pb0, pb1, pb2, pb3, pb4),
            "comp_code": comp,
            "irq_status": irq_st,
            "fault_pc": fault_pc,
            "axi_violations": axi_viol,
            "bresp_events": bresp_events,
            "out_blobs": out_blobs,
        }


class TestL2CoreIsg(unittest.TestCase):
    def test_isg_50_seeds_on_pv_and_epoch_scb(self) -> None:
        """Wave 2A runnable self-check: 50 randomized ISG seeds on PVModel + EpochScoreboard."""
        pv = PVModel()
        for seed in range(1, 51):
            tc = NpuIsg(seed).generate_gemm_ppu_program(high_48b_addr=(seed % 2 == 0))
            mem = tc.build_pv_memory()
            res = pv.run_job(mem, tc.cmd_paddr, len(tc.cmd_bytes), tc.ext_bases)
            self.assertEqual(res.status, NPU_OK, msg=f"{tc.name} failed irq={res.irq_status:#x}")
            self.assertEqual(res.comp_code, tc.expected_comp_code)
            self.assertEqual(res.irq_status, 1 << tc.expected_irq_bit)
            self.assertEqual(pv.core.evt, [0] * 16, msg=f"Event leak in {tc.name}")

            # Verify EpochScoreboard self-consistency against PV write log
            scb = EpochScoreboard()
            for addr, data in tc.ddr_init:
                scb.seed_initial_region(addr, data)
            for _ep, addr, data in res.epoch_write_log:
                scb.record_expected_write(addr, data)
                scb.record_actual_bresp_write(addr, data)
            self.assertIsNone(scb.compare_regions(tc.output_regions))

    def test_isg_fault_injection_on_pv(self) -> None:
        pv = PVModel()
        for kind in ("ILLEGAL_INSN", "L1_OOB", "EVENT_OVF", "LOOP_STACK_ERR"):
            tc = NpuIsg(100).generate_fault_case(kind)
            res = pv.run_job(tc.build_pv_memory(), tc.cmd_paddr, len(tc.cmd_bytes), tc.ext_bases)
            self.assertEqual(res.irq_status, 1 << tc.expected_irq_bit, msg=f"Fault {kind} mismatch")

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: RTL npu_top.sv & sw/runtime/hal/npu_sim_bridge.h merge in Wave 2B",
    )
    def test_l2_pv_eq_sim_k8_eq_sim_k2_and_xinit(self) -> None:
        """Wave 2B full L2 regression: PV == Sim(K0=8) == Sim(K0=2), 0 AXI viol, dual X-init."""
        exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
        exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)
        pv = PVModel()

        for seed in range(1, 21):
            tc = NpuIsg(seed).generate_gemm_ppu_program(high_48b_addr=(seed % 2 == 0))
            pv_res = pv.run_job(tc.build_pv_memory(), tc.cmd_paddr, len(tc.cmd_bytes), tc.ext_bases)
            self.assertEqual(pv_res.status, NPU_OK)

            sim_k8 = run_case_on_verilator(exe_k8, tc, f"phys_k0=8,seed={seed},max_stall=6,axi_check=1")
            sim_k2 = run_case_on_verilator(exe_k2, tc, f"phys_k0=2,seed={seed},max_stall=6,axi_check=1")

            for label, sim in (("K0=8", sim_k8), ("K0=2", sim_k2)):
                self.assertEqual(sim["rc"], 0, msg=f"{tc.name} {label} timeout")
                self.assertEqual(sim["axi_violations"], 0, msg=f"{tc.name} {label} AXI violation")
                self.assertEqual(sim["irq_status"], pv_res.irq_status)
                self.assertEqual(sim["comp_code"], pv_res.comp_code)

                scb = EpochScoreboard()
                for addr, data in tc.ddr_init:
                    scb.seed_initial_region(addr, data)
                for _ep, addr, data in pv_res.epoch_write_log:
                    scb.record_expected_write(addr, data)
                for addr, data in sim["bresp_events"]:
                    scb.record_actual_bresp_write(addr, data)
                diff = scb.compare_regions(tc.output_regions)
                self.assertIsNone(diff, msg=f"{tc.name} {label} SCB mismatch: {diff}")

            self.assertEqual(sim_k8["out_blobs"], sim_k2["out_blobs"])

        # Dual --x-initial unique random reset seed parity (TC-CORE-ISG-XINIT)
        tc_x = NpuIsg(77).generate_gemm_ppu_program(high_48b_addr=True)
        r1 = run_case_on_verilator(exe_k8, tc_x, "phys_k0=8,seed=77,max_stall=2,axi_check=1", ["+verilator+rand+reset+1"])
        r2 = run_case_on_verilator(exe_k8, tc_x, "phys_k0=8,seed=77,max_stall=2,axi_check=1", ["+verilator+rand+reset+2"])
        self.assertEqual(r1["out_blobs"], r2["out_blobs"])
        self.assertEqual(r1["total_cycles"], r2["total_cycles"])


if __name__ == "__main__":
    unittest.main()
