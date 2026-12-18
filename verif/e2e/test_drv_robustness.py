#!/usr/bin/env python3
"""4.4 Sys & E2E QA: Driver & Runtime Robustness (TC-CPUSW-DRV-* & TC-CPUSW-RT-*)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.npu_isa_v1 import CSU_IRQ_BITS, CsuMmio
from sw.compiler.ir.npub_format import unpack_npub
from verif.core_isg.npu_isg import NpuIsg
from verif.e2e.bundle_schema import build_mlp2_golden_bundle, run_bundle_on_pv
from verif.pv_model.npu_pv_model import (
    AXI_RESP_SLVERR,
    NPU_ERR_HW_FAULT,
    NPU_ERR_TIMEOUT,
    NPU_OK,
    PVModel,
    PvMemoryModel,
)


class TestDriverAndRuntimeRobustness(unittest.TestCase):
    def test_tc_cpusw_drv_02_gt4gb_48bit_dma(self) -> None:
        """TC-CPUSW-DRV-02: Identical 2-Layer MLP bit-exact at low (<4GB) vs high (>4GB, 0x000F_0000_0000)."""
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

    def test_tc_cpusw_drv_03_all_faults_and_soft_reset_recovery(self) -> None:
        """TC-CPUSW-DRV-03: Fault injection -> soft_reset -> immediate clean MLP recovery."""
        with tempfile.TemporaryDirectory() as td:
            bundle = build_mlp2_golden_bundle(
                pathlib.Path(td) / "b_rec",
                bundle_id="mlp2_rec",
                m=16, d_in=32, d_hid=32, d_out=32, seed=22,
            )
            hdr, cmd, wgt, _ = unpack_npub(bundle.npub_bytes)
            pv = PVModel()

            for kind in ("ILLEGAL_INSN", "L1_OOB", "EVENT_OVF", "LOOP_STACK_ERR"):
                ftc = NpuIsg(7).generate_fault_case(kind)
                fres = pv.run_job(ftc.build_pv_memory(), ftc.cmd_paddr, len(ftc.cmd_bytes), ftc.ext_bases)
                self.assertEqual(fres.status, NPU_ERR_HW_FAULT)
                self.assertEqual(fres.irq_status, 1 << ftc.expected_irq_bit)

                # Soft reset via MMIO GLOBAL_RST
                pv.mmio_write32(int(CsuMmio.CSU_SOFT_RESET), 0x8000_0000)
                self.assertEqual(pv.mmio_read32(int(CsuMmio.CSU_IRQ_STATUS)), 0)
                self.assertEqual((pv.mmio_read32(int(CsuMmio.CSU_CORE0_BASE) + int(CsuMmio.CSU_CORE_STATUS_OFF)) >> 30) & 3, 0)

                # Immediately run clean MLP on the SAME PVModel instance
                ddr = PvMemoryModel()
                ddr.write_bytes(0x10000, cmd)
                ddr.write_bytes(0x20000, wgt)
                ddr.write_bytes(0x30000, bundle.input_bytes)
                res = pv.run_job(ddr, 0x10000, len(cmd), [0x20000, 0x40000, 0, 0, 0x30000, 0x50000, 0, 0])
                self.assertEqual(res.status, NPU_OK, msg=f"Recovery failed after {kind}")
                self.assertEqual(ddr.read_bytes(0x50000, len(bundle.expected_output_bytes)), bundle.expected_output_bytes)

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


if __name__ == "__main__":
    unittest.main()
