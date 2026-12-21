"""Cross-module boundary counterexample & architecture rectification QA suite (Seat 4.3).

Verifies:
  1. TileSpec.validate() scopes 16 KB ACC check to ACC-consuming ops only (non-ACC VEC ops pass with n_t > 256)
  2. _choose_vec_tile() lifts artificial n_t <= 256 cap for large-dim VEC ops (RMSNorm/Softmax/Relu)
  3. TensorBinding unified single-tile residency abstraction validation
  4. Shared sw/common/hw_cost_primitives.py & sw/kernels/tactic_cost_cache.py (CA cache > analytical)
  5. 3.2a graph_fusion.py Layer A capability table (Conv2D/MatMul/Linear) + Layer B plugin registry
  6. verif/ca_model/roofline.py theoretical ceiling & % of Roofline
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sw.common.hw_cost_primitives import estimate_t_mxu, estimate_t_ppu, estimate_t_tma_ld, estimate_t_vec
from sw.compiler.backend.cost_model import estimate_gemm_tile_cost
from sw.compiler.backend.tiler import _choose_vec_tile
from sw.compiler.ir.graph_ir import OpNode, Subgraph
from sw.compiler.ir.npu_sku_params import SKUS
from sw.compiler.ir.schedule_ir import L1Slice, TensorBinding, TileSpec
from sw.compiler.midend.graph_fusion import (
    MACRO_PATTERN_REGISTRY,
    PPU_FUSABLE_PRODUCERS,
    _fuse_subgraph,
    register_macro_pattern,
)
from sw.kernels.tactic_cost_cache import CalibratedTacticCost, TacticCostCache
from verif.ca_model.roofline import compute_roofline


class TestArchitectureRectifications(unittest.TestCase):
    def test_vec_tile_not_blocked_by_acc_limit(self) -> None:
        """Boundary counterexample: non-ACC VEC op with n_t=512 (>256) must pass TileSpec.validate()."""
        spec = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=512,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0, 256, 0, 0), "out": L1Slice(256, 256, 0, 1)},
            acc_bank_id=0,
            ext_base_ids={"in": 4, "out": 5},
        )
        self.assertFalse(spec.uses_acc())
        spec.validate()  # Must not raise ACC overflow

    def test_gemm_tile_still_enforces_16kb_acc_limit(self) -> None:
        """GEMM op exceeding 16 KB ACC (e.g. 64x128 -> 32 KB) must still be rejected."""
        spec = TileSpec(
            op_kind="gemm_int8",
            m_tile=64,
            n_tile=128,
            k_tile=64,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0, 128, 0, 0), "out": L1Slice(256, 256, 0, 1)},
            acc_bank_id=0,
            ext_base_ids={"in": 4, "out": 5},
        )
        self.assertTrue(spec.uses_acc())
        with self.assertRaises(ValueError):
            spec.validate()

    def test_choose_vec_tile_lifts_256_cap(self) -> None:
        """_choose_vec_tile() on large-dim VEC op (16x1024) must select n_t > 256 (1024 fits in 64 KB BG)."""
        node = OpNode(name="rmsnorm_0", op_type="Relu", inputs=("x",), outputs=("y",), attrs={}, target="NPU")
        plan = _choose_vec_tile(node, "relu_int8", m=16, n=1024, sku=SKUS["GEN1_4T"])
        self.assertEqual(plan.n_tile, 1024)
        self.assertEqual(plan.n_chunks, 1)

    def test_tensor_binding_validation(self) -> None:
        tb_ok = TensorBinding(name="a", loc="L1", addr=0, already_loaded=True, keep_in_l1=True, bank_group=0)
        tb_ok.validate()
        tb_bad = TensorBinding(name="a", loc="HBM")
        with self.assertRaises(ValueError):
            tb_bad.validate()

    def test_shared_cost_primitives_and_tactic_cache_priority(self) -> None:
        t_mxu = estimate_t_mxu(4, 3, 24, phys_k0=8, acc_en=0)
        self.assertEqual(t_mxu, 313)
        self.assertGreater(estimate_t_tma_ld(9216, 32), 0)
        self.assertGreater(estimate_t_ppu(4, 3, bias_en=True), 0)
        self.assertGreater(estimate_t_vec(1024, passes=2), 0)

        cost = estimate_gemm_tile_cost(64, 192, 192, 64, 48, 192, SKUS["GEN1_4T"], inter_tile_pp=True)
        self.assertGreater(cost.total_cycles, 0)

        cache = TacticCostCache()
        cyc_est, src_est = cache.resolve_cycles("GEN1_4T", "gemm_int8", "tier2_a_stat", "64x192x192", 2534)
        self.assertEqual((cyc_est, src_est), (2534, "analytical"))

        cache.put(CalibratedTacticCost("GEN1_4T", "gemm_int8", "tier2_a_stat", "64x192x192", ca_cycles=2410, est_mfu=0.48))
        cyc_ca, src_ca = cache.resolve_cycles("GEN1_4T", "gemm_int8", "tier2_a_stat", "64x192x192", 2534)
        self.assertEqual((cyc_ca, src_ca), (2410, "ca_cache"))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cache.json"
            cache.save(p)
            loaded = TacticCostCache.load(p)
            self.assertEqual(loaded.resolve_cycles("GEN1_4T", "gemm_int8", "tier2_a_stat", "64x192x192", 2534), (2410, "ca_cache"))

    def test_graph_fusion_layer_a_capability_and_layer_b_plugin(self) -> None:
        self.assertIn("Conv2D", PPU_FUSABLE_PRODUCERS)
        # Layer A: Conv2D + Relu fuses via capability table without hardcoding Linear
        sg = Subgraph(
            subgraph_id=0,
            target="NPU",
            inputs=["x"],
            outputs=["y"],
            nodes=[
                OpNode("conv0", "Conv2D", ("x", "w"), ("t0",), {"act_type": "NONE"}, "NPU"),
                OpNode("relu0", "Relu", ("t0",), ("y",), {}, "NPU"),
            ],
        )
        fused_sg = _fuse_subgraph(sg, {"y"})
        self.assertEqual(len(fused_sg.nodes), 1)
        self.assertEqual(fused_sg.nodes[0].op_type, "Conv2D")
        self.assertEqual(fused_sg.nodes[0].attrs["act_type"], "RELU")

        # Layer B: custom plugin registration
        def _dummy_macro(nodes, tensors_out):
            return nodes, False

        register_macro_pattern("test_dummy_macro", _dummy_macro)
        try:
            self.assertIn("test_dummy_macro", MACRO_PATTERN_REGISTRY)
            _fuse_subgraph(sg, {"y"})
        finally:
            MACRO_PATTERN_REGISTRY.pop("test_dummy_macro", None)

    def test_roofline_calculator(self) -> None:
        # (64, 192, 192) AI = 76.8 Ops/B < 128 Ops/B peak ridge -> MEMORY_BOUND
        rf_mem = compute_roofline("GEN1_4T", "gemm_int8", (64, 192, 192), dtype="INT8")
        self.assertEqual(rf_mem.bound_type, "MEMORY_BOUND")
        self.assertGreater(rf_mem.pct_of_roofline(2534), 40.0)
        # (256, 512, 256) AI = 204.8 Ops/B > 128 Ops/B peak ridge -> COMPUTE_BOUND
        rf_comp = compute_roofline("GEN1_4T", "gemm_int8", (256, 512, 256), dtype="INT8")
        self.assertEqual(rf_comp.bound_type, "COMPUTE_BOUND")
        rf_vec = compute_roofline("GEN1_4T", "relu_int8", (16, 1024), dtype="INT8")
        self.assertGreater(rf_vec.roofline_cycles, 0.0)


if __name__ == "__main__":
    unittest.main()
