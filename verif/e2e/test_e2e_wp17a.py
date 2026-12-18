#!/usr/bin/env python3
"""WP-17a E2E Gate: 2-Layer INT8 MLP + Bias + ReLU + Residual (PV == Sim K0=8 == Sim K0=2 == FP64)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.npub_format import unpack_npub
from verif.core_isg.npu_isg import IsgTestCase
from verif.core_isg.test_l2_core_isg import build_l2_runner, run_case_on_verilator
from verif.e2e.bundle_schema import BundleManifest, build_mlp2_golden_bundle, run_bundle_on_pv
from verif.kernel_qa.fp64_golden import cosine_similarity_fp64
from verif.pv_model.npu_pv_model import NPU_OK

NPU_TOP_SV = REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv"
BRIDGE_HDR = REPO_ROOT / "sw" / "runtime" / "hal" / "npu_sim_bridge.h"


def _bundle_to_isg_case(bundle: BundleManifest, high_base: int = 0x0001_0000_0000) -> IsgTestCase:
    _, cmd, wgt, const = unpack_npub(bundle.npub_bytes)
    cmd_paddr = high_base
    base_w = high_base + 0x0010_0000
    base_arena = high_base + 0x0020_0000
    base_in = high_base + 0x0030_0000
    base_out = high_base + 0x0040_0000
    base_const = high_base + 0x0050_0000
    out_len = len(bundle.expected_output_bytes)
    ddr_init = [
        (base_w, wgt),
        (base_in, bundle.input_bytes),
        (base_out, bytes([0xDE] * (out_len + 64))),
    ]
    if const:
        ddr_init.append((base_const, const))
    return IsgTestCase(
        seed=0,
        name=bundle.manifest["bundle_id"],
        cmd_paddr=cmd_paddr,
        cmd_bytes=cmd,
        ext_bases=[base_w, base_arena, 0, 0, base_in, base_out, base_const, 0],
        ddr_init=ddr_init,
        output_regions=[(base_out, out_len + 64)],
    )


class TestE2EWp17a(unittest.TestCase):
    def test_wp17a_bundles_pv_vs_independent_fp64(self) -> None:
        """Wave 2A runnable E2E check: Both official 2-Layer MLP bundles PV == FP64/Fraction 0 ULP."""
        with tempfile.TemporaryDirectory() as td:
            specs = [
                ("mlp2_int8_16x64x64_res", 16, 64, 64, 64, 2026),
                ("mlp2_int8_13x48x48_tail", 13, 48, 32, 48, 2027),
            ]
            for bid, m, di, dh, do, seed in specs:
                with self.subTest(bundle=bid):
                    b = build_mlp2_golden_bundle(
                        pathlib.Path(td) / bid, bundle_id=bid, m=m, d_in=di, d_hid=dh, d_out=do, seed=seed
                    )
                    res, got = run_bundle_on_pv(b)
                    self.assertEqual(res.status, NPU_OK)
                    self.assertEqual(got, b.expected_output_bytes)
                    scale = float(b.manifest["outputs"][0]["scale"])
                    deq = [float(x - 256 if x >= 128 else x) * scale for x in got]
                    cos = cosine_similarity_fp64(b.fp64_ref_values, deq)
                    self.assertGreaterEqual(cos, b.manifest["acceptance"]["fp64_min_cosine"])

    @unittest.skipUnless(
        NPU_TOP_SV.exists() and BRIDGE_HDR.exists(),
        "Wave 2A blind-test isolation: Verilator SimBackend runs in Wave 2B after RTL+Runtime merge",
    )
    def test_wp17a_pv_eq_sim_k8_eq_sim_k2(self) -> None:
        """WP-17a Hard Gate: PV == Sim(PHYS_K0=8) == Sim(PHYS_K0=2) 0-ULP on both 2-Layer MLP bundles."""
        exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
        exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)
        with tempfile.TemporaryDirectory() as td:
            specs = [
                ("mlp2_int8_16x64x64_res", 16, 64, 64, 64, 2026),
                ("mlp2_int8_13x48x48_tail", 13, 48, 32, 48, 2027),
            ]
            for bid, m, di, dh, do, seed in specs:
                b = build_mlp2_golden_bundle(
                    pathlib.Path(td) / bid, bundle_id=bid, m=m, d_in=di, d_hid=dh, d_out=do, seed=seed
                )
                pv_res, pv_out = run_bundle_on_pv(b)
                self.assertEqual(pv_res.status, NPU_OK)
                self.assertEqual(pv_out, b.expected_output_bytes)

                tc = _bundle_to_isg_case(b)
                out_len = len(b.expected_output_bytes)
                s8 = run_case_on_verilator(exe_k8, tc, "phys_k0=8,seed=17,max_stall=4,axi_check=1")
                s2 = run_case_on_verilator(exe_k2, tc, "phys_k0=2,seed=17,max_stall=4,axi_check=1")
                for lbl, sim in (("K0=8", s8), ("K0=2", s2)):
                    self.assertEqual(sim["rc"], 0, msg=f"{bid} {lbl} timeout")
                    self.assertEqual(sim["axi_violations"], 0, msg=f"{bid} {lbl} AXI violation")
                    self.assertEqual(sim["irq_status"], 1)
                    raw_out = sim["out_blobs"][0]
                    self.assertEqual(raw_out[:out_len], pv_out, msg=f"{bid} {lbl} != PV")
                    self.assertEqual(raw_out[out_len:], bytes([0xDE] * 64), msg=f"{bid} {lbl} tail overwrite")
                self.assertGreater(s2["total_cycles"], s8["total_cycles"])


if __name__ == "__main__":
    unittest.main()
