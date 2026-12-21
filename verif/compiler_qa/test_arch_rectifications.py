#!/usr/bin/env python3
# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §1.1, §1.3, §6.5, §7
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/npub_format.py
"""Cross-module boundary counterexample, complex-topology & architecture rectification QA suite (Seat 4.3).

Verifies:
  1. TileSpec.validate() scopes 16 KB ACC check to ACC-consuming ops only (non-ACC VEC ops pass with n_t > 256)
  2. _choose_vec_tile() lifts artificial n_t <= 256 cap for large-dim VEC ops (RMSNorm/Softmax/Relu)
  3. TensorBinding unified single-tile residency abstraction validation
  4. Shared sw/common/hw_cost_primitives.py & sw/kernels/tactic_cost_cache.py (CA cache > analytical)
  5. 3.2a graph_fusion.py Layer A capability table (Conv2D/MatMul/Linear) + Layer B plugin registry
  6. verif/ca_model/roofline.py theoretical ceiling & % of Roofline
  7. Multi-branch Diamond / Skip-Connection DAG L1 peak contention, DDR Arena coloring & PVModel 0-ULP
  8. Cross-layer L1 cascading & intra-layer stationary TensorBinding end-to-end verification (arena==0, 0-ULP)
  9. Large-dim pure VEC subgraph (BiasAdd / Relu / ResidualAdd, >16 KB ACC) end-to-end compilation & PVModel 0-ULP
 10. Triple pure VEC L1 cascade (BiasAdd -> Relu -> ResidualAdd, 16x64 & 16x512) loop-exterior sync events & PVModel 0-ULP
 11. Illegal shape / L1 OOM / 2-pipe & 3-pipe deadlock boundary counterexamples -> deterministic CompilerError
 12. Real TacticCostCache injection steering 3.2b plan_tiling / lower_to_schedule_ir selection + PVModel 0-ULP
"""
from __future__ import annotations

import pathlib
import random
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.common.hw_cost_primitives import estimate_t_mxu, estimate_t_ppu, estimate_t_tma_ld, estimate_t_vec
from sw.compiler.backend.codegen import assemble_ops, compile_onnx_to_npub
from sw.compiler.backend.cost_model import estimate_gemm_tile_cost, evaluate_op_tactics
from sw.compiler.backend.csr_optimizer import optimize_csrs
from sw.compiler.backend.loop_agu_lower import lower_to_schedule_ir
from sw.compiler.backend.pipe_scheduler import schedule_tiles, verify_static_gates
from sw.compiler.backend.tiler import _build_tactic_env, _choose_vec_tile, plan_tiling
from sw.compiler.frontend.onnx_importer import import_onnx
from sw.compiler.frontend.onnx_proto import (
    ATTR_FLOAT,
    ATTR_INT,
    ONNX_DTYPE_FLOAT,
    OnnxAttribute,
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    build_mlp_2layer_onnx,
    encode_onnx_model,
)
from sw.compiler.frontend.partitioner import CapabilityTable, partition_graph_acyclic
from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS
from sw.compiler.ir.npu_sku_params import SKUS
from sw.compiler.ir.npub_format import pack_npub, unpack_npub
from sw.compiler.ir.schedule_ir import ACC_BANK_BYTES, L1_GEN1_MAX_LINES, L1Slice, TensorBinding, TileSpec
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.compiler.midend.graph_fusion import (
    MACRO_PATTERN_REGISTRY,
    PPU_FUSABLE_PRODUCERS,
    _fuse_subgraph,
    fuse_graph,
    register_macro_pattern,
)
from sw.compiler.midend.graph_interpreter import eval_graph_int8
from sw.compiler.midend.quantizer import quantize_graph
from sw.kernels.base import KernelOp
from sw.kernels.registry import emit_kernel
from sw.kernels.tactic_cost_cache import CalibratedTacticCost, TacticCostCache
from verif.ca_model.roofline import compute_roofline
from verif.kernel_qa.fp64_golden import cosine_similarity_fp64
from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel


def _run_npub_on_pv_gt4gb(
    npub_blob: bytes,
    x_q: List[int],
    out_bytes: int,
) -> Tuple[List[int], bytes]:
    """Execute `.npub` on PVModel at >4GB physical base with 64B `0xDE` sentinel tail."""
    hdr, cmd, wgt, const = unpack_npub(npub_blob)
    base = 0x0001_0000_0000
    cmd_p = base
    bw = base + 0x10_0000
    ba = base + 0x40_0000
    binp = base + 0x80_0000
    bout = base + 0xA0_0000
    bconst = base + 0xC0_0000

    mem = PvMemoryModel()
    mem.write_bytes(cmd_p, cmd)
    if wgt:
        mem.write_bytes(bw, wgt)
    if const:
        mem.write_bytes(bconst, const)
    if hdr.arena_size > 0:
        mem.write_bytes(ba, b"\x00" * hdr.arena_size)
    mem.write_bytes(binp, bytes(v & 0xFF for v in x_q))
    mem.write_bytes(bout, b"\x00" * out_bytes + b"\xDE" * 64)

    res = PVModel().run_job(mem, cmd_p, len(cmd), [bw, ba, 0, bconst, binp, bout, 0, 0])
    if res.status != NPU_OK:
        raise AssertionError(f"PVModel failed: status={res.status}, irq={res.irq_status:#x}, msg={res.fault_msg}")
    got_raw = mem.read_bytes(bout, out_bytes)
    got_i8 = [b - 256 if b >= 128 else b for b in got_raw]
    guard = mem.read_bytes(bout + out_bytes, 64)
    return got_i8, guard


def _gemm_attrs() -> Dict[str, OnnxAttribute]:
    return {
        "alpha": OnnxAttribute("alpha", ATTR_FLOAT, f=1.0),
        "beta": OnnxAttribute("beta", ATTR_FLOAT, f=1.0),
        "transA": OnnxAttribute("transA", ATTR_INT, i=0),
        "transB": OnnxAttribute("transB", ATTR_INT, i=1),
    }


def _build_diamond_skip_dag_onnx(m: int, d: int, seed: int) -> Tuple[bytes, List[float]]:
    """Build multi-branch Diamond + Skip-Connection + multi-layer Linear+ReLU+ResidualAdd ONNX:
      Branch L: X -> fc_l1(Gemm+Bias) -> Relu -> fc_l2(Gemm+Bias) -> Relu -> br_l
      Branch R: X -> fc_r1(Gemm+Bias) -> Relu -> br_r
      Join:     merge = Add(br_l, br_r)
      Tail:     merge -> fc_out(Gemm+Bias) -> Relu -> Add(..., X) -> Y
    """
    rng = random.Random(seed)
    inits: List[OnnxTensor] = []
    for name in ("Wl1", "Wl2", "Wr1", "Wout"):
        inits.append(OnnxTensor(name, [d, d], ONNX_DTYPE_FLOAT, [rng.uniform(-0.12, 0.12) for _ in range(d * d)]))
    for name in ("Bl1", "Bl2", "Br1", "Bout"):
        inits.append(OnnxTensor(name, [d], ONNX_DTYPE_FLOAT, [rng.uniform(-0.04, 0.04) for _ in range(d)]))

    nodes = [
        OnnxNode("Gemm", ["X", "Wl1", "Bl1"], ["l1_g"], name="fc_l1", attributes=_gemm_attrs()),
        OnnxNode("Relu", ["l1_g"], ["l1_r"], name="relu_l1"),
        OnnxNode("Gemm", ["l1_r", "Wl2", "Bl2"], ["l2_g"], name="fc_l2", attributes=_gemm_attrs()),
        OnnxNode("Relu", ["l2_g"], ["br_l"], name="relu_l2"),
        OnnxNode("Gemm", ["X", "Wr1", "Br1"], ["r1_g"], name="fc_r1", attributes=_gemm_attrs()),
        OnnxNode("Relu", ["r1_g"], ["br_r"], name="relu_r1"),
        OnnxNode("Add", ["br_l", "br_r"], ["merge"], name="diamond_join"),
        OnnxNode("Gemm", ["merge", "Wout", "Bout"], ["out_g"], name="fc_out", attributes=_gemm_attrs()),
        OnnxNode("Relu", ["out_g"], ["out_r"], name="relu_out"),
        OnnxNode("Add", ["out_r", "X"], ["Y"], name="skip_res_add"),
    ]
    g = OnnxGraph(
        name=f"diamond_skip_dag_{m}x{d}",
        nodes=nodes,
        initializers=inits,
        inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d])],
        outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d])],
    )
    x_f = [rng.uniform(-1.0, 1.0) for _ in range(m * d)]
    return encode_onnx_model(OnnxModel(graph=g)), x_f


def _build_pure_vec_bias_onnx(m: int, n: int, seed: int) -> Tuple[bytes, List[float]]:
    """Build a pure non-ACC VEC ONNX subgraph: BiasAdd (16x512 -> >16 KB if ACC)."""
    rng = random.Random(seed)
    bias = [rng.uniform(-0.2, 0.2) for _ in range(n)]
    g = OnnxGraph(
        name=f"pure_vec_bias_{m}x{n}",
        nodes=[OnnxNode("Add", ["X", "B"], ["Y"], name="vec_bias_add")],
        initializers=[OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, bias)],
        inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, n])],
        outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
    )
    x_f = [rng.uniform(-1.0, 1.0) for _ in range(m * n)]
    return encode_onnx_model(OnnxModel(graph=g)), x_f


def _build_pure_vec_relu_res_onnx(m: int, n: int, seed: int) -> Tuple[bytes, List[float]]:
    """Build a pure non-ACC VEC ONNX subgraph: Relu -> ResidualAdd(with X) (16x512 -> >16 KB if ACC)."""
    rng = random.Random(seed)
    g = OnnxGraph(
        name=f"pure_vec_relu_res_{m}x{n}",
        nodes=[
            OnnxNode("Relu", ["X"], ["t_relu"], name="vec_relu"),
            OnnxNode("Add", ["t_relu", "X"], ["Y"], name="vec_res_add"),
        ],
        initializers=[],
        inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, n])],
        outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
    )
    x_f = [rng.uniform(-1.0, 1.0) for _ in range(m * n)]
    return encode_onnx_model(OnnxModel(graph=g)), x_f


def _build_triple_pure_vec_cascade_onnx(m: int, n: int, seed: int) -> Tuple[bytes, List[float]]:
    """Build a 3-op pure non-ACC VEC L1 cascade ONNX subgraph: BiasAdd -> Relu -> ResidualAdd(with X)."""
    rng = random.Random(seed)
    bias = [rng.uniform(-0.2, 0.2) for _ in range(n)]
    g = OnnxGraph(
        name=f"triple_pure_vec_cascade_{m}x{n}",
        nodes=[
            OnnxNode("Add", ["X", "B"], ["t_bias"], name="vec_bias_add"),
            OnnxNode("Relu", ["t_bias"], ["t_relu"], name="vec_relu"),
            OnnxNode("Add", ["t_relu", "X"], ["Y"], name="vec_res_add"),
        ],
        initializers=[OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, bias)],
        inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, n])],
        outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
    )
    x_f = [rng.uniform(-1.0, 1.0) for _ in range(m * n)]
    return encode_onnx_model(OnnxModel(graph=g)), x_f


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
            self.assertEqual(
                loaded.resolve_cycles("GEN1_4T", "gemm_int8", "tier2_a_stat", "64x192x192", 2534),
                (2410, "ca_cache"),
            )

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

    def test_diamond_skip_dag_l1_peak_arena_coloring_and_pv_0ulp(self) -> None:
        """Complex Diamond + Skip-Connection + multi-layer Linear+ReLU+ResidualAdd DAG:
        verifies 0 L1 OOB/overlap, valid DDR Arena lifetime coloring, 0 deadlock & PVModel 0-ULP."""
        for m, d, seed in ((32, 64, 4301), (48, 128, 4302)):
            with self.subTest(m=m, d=d):
                onnx_blob, x_f = _build_diamond_skip_dag_onnx(m, d, seed=seed)
                npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

                # 1) Every tile satisfies 0 L1 OOB / 0 overlap within 256 KB L1
                self.assertGreaterEqual(len(art.schedule_ir.tiles), 4)
                for spec in art.schedule_ir.tiles:
                    spec.validate(l1_max_lines=L1_GEN1_MAX_LINES)
                    peak = sum(hi - lo for sl in spec.l1_bufs.values() for lo, hi in sl.ranges())
                    self.assertLessEqual(peak, L1_GEN1_MAX_LINES)

                # 2) DDR Arena (EXT_BASE_1) lifetime coloring: 64B-aligned & non-overlapping for live-overlapping tensors
                arena_allocs = [ba for ba in art.schedule_ir.ddr_allocs if ba.ext_base_id == 1]
                self.assertGreater(art.arena_size, 0)
                self.assertGreaterEqual(len(arena_allocs), 2)
                sg = art.graph_ir.subgraphs[0]
                birth: Dict[str, int] = {}
                last_use: Dict[str, int] = {}
                for idx, nd in enumerate(sg.nodes):
                    for o in nd.outputs:
                        birth[o] = idx
                        last_use[o] = idx
                    for inp in nd.inputs:
                        if inp in birth:
                            last_use[inp] = idx
                for ba in arena_allocs:
                    self.assertEqual(ba.ext_offset_bytes % 64, 0)
                    self.assertLessEqual(ba.ext_offset_bytes + ba.size_bytes, art.arena_size)
                for i in range(len(arena_allocs)):
                    for j in range(i + 1, len(arena_allocs)):
                        a, b = arena_allocs[i], arena_allocs[j]
                        if a.tensor_name in birth and b.tensor_name in birth:
                            live_overlap = not (
                                last_use[a.tensor_name] < birth[b.tensor_name]
                                or last_use[b.tensor_name] < birth[a.tensor_name]
                            )
                            if live_overlap:
                                mem_disjoint = (
                                    a.ext_offset_bytes + a.size_bytes <= b.ext_offset_bytes
                                    or b.ext_offset_bytes + b.size_bytes <= a.ext_offset_bytes
                                )
                                self.assertTrue(
                                    mem_disjoint,
                                    f"Live-overlapping DDR Arena tensors collide: {a} vs {b}",
                                )

                # 3) PVModel 0-ULP vs bit-exact INT8 reference + 64B 0xDE guard tail
                sx = art.graph_ir.tensors["X"].quant.scale[0]
                zx = art.graph_ir.tensors["X"].quant.zero_point[0]
                x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
                y_ref_i8 = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
                got_i8, guard = _run_npub_on_pv_gt4gb(npub_blob, x_q, m * d)
                self.assertEqual(got_i8, y_ref_i8)
                self.assertEqual(guard, b"\xDE" * 64)

    def test_cross_layer_cascading_tensor_binding_end_to_end(self) -> None:
        """End-to-end TensorBinding residency check: upstream keep_in_l1=True -> downstream already_loaded=True,
        arena_size==0, PVModel 0-ULP; plus multi-tile intra-layer stationary TensorBinding reuse."""
        rng = random.Random(4310)
        m, di, dh, do = 16, 64, 64, 64
        w1 = [rng.uniform(-0.15, 0.15) for _ in range(di * dh)]
        b1 = [rng.uniform(-0.05, 0.05) for _ in range(dh)]
        w2 = [rng.uniform(-0.15, 0.15) for _ in range(dh * do)]
        b2 = [rng.uniform(-0.05, 0.05) for _ in range(do)]
        x_f = [rng.uniform(-1.0, 1.0) for _ in range(m * di)]

        onnx_blob = build_mlp_2layer_onnx(m, di, dh, do, w1, b1, w2, b2, residual=True, post_res_relu=True)
        npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

        self.assertEqual(art.arena_size, 0)
        self.assertEqual(art.npub_header.arena_size, 0)
        self.assertEqual(len(art.schedule_ir.tiles), 3)

        t0, t1, t2 = art.schedule_ir.tiles
        b0 = {tb.name: tb for tb in t0.tensor_bindings}
        b1_map = {tb.name: tb for tb in t1.tensor_bindings}
        b2_map = {tb.name: tb for tb in t2.tensor_bindings}

        # Tile 0 -> Tile 1 L1 cascade handoff
        self.assertTrue(b0["out"].keep_in_l1)
        self.assertEqual(b0["out"].loc, "L1")
        self.assertTrue(b1_map["a"].already_loaded)
        self.assertEqual(b1_map["a"].loc, "L1")
        self.assertEqual((b1_map["a"].addr, b1_map["a"].bank_group), (b0["out"].addr, b0["out"].bank_group))

        # Tile 1 -> Tile 2 (post-res ReLU) L1 cascade handoff
        self.assertTrue(b1_map["out"].keep_in_l1)
        self.assertEqual(b1_map["out"].loc, "L1")
        self.assertTrue(b2_map["a"].already_loaded)
        self.assertEqual(b2_map["a"].loc, "L1")
        self.assertEqual((b2_map["a"].addr, b2_map["a"].bank_group), (b1_map["out"].addr, b1_map["out"].bank_group))
        self.assertFalse(b2_map["out"].keep_in_l1)
        self.assertEqual(b2_map["out"].loc, "DDR")

        # Execute on PVModel (>4GB) -> 0-ULP
        sx = art.graph_ir.tensors["X"].quant.scale[0]
        zx = art.graph_ir.tensors["X"].quant.zero_point[0]
        x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
        y_ref_i8 = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
        got_i8, guard = _run_npub_on_pv_gt4gb(npub_blob, x_q, m * do)
        self.assertEqual(got_i8, y_ref_i8)
        self.assertEqual(guard, b"\xDE" * 64)

        # Also verify intra-layer stationary TensorBinding reuse on multi-tile MN (64x64x256)
        w_wide = [rng.uniform(-0.15, 0.15) for _ in range(64 * 256)]
        b_wide = [rng.uniform(-0.05, 0.05) for _ in range(256)]
        x_wide = [rng.uniform(-1.0, 1.0) for _ in range(64 * 64)]
        g_wide = OnnxGraph(
            name="wide_mn_binding",
            nodes=[OnnxNode("Gemm", ["X", "W", "B"], ["Y"], name="fc0", attributes=_gemm_attrs())],
            initializers=[
                OnnxTensor("W", [256, 64], ONNX_DTYPE_FLOAT, w_wide),
                OnnxTensor("B", [256], ONNX_DTYPE_FLOAT, b_wide),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [64, 64])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [64, 256])],
        )
        _, art_wide = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g_wide)), [{"X": x_wide}])
        self.assertGreater(len(art_wide.schedule_ir.tiles), 1)
        a_bindings = [{tb.name: tb for tb in ts.tensor_bindings}["a"] for ts in art_wide.schedule_ir.tiles]
        self.assertTrue(a_bindings[0].keep_in_l1)
        self.assertTrue(any(ab.already_loaded and ab.loc == "L1" for ab in a_bindings[1:]))

    def test_large_dim_pure_vec_subgraph_bypasses_acc_limit_end_to_end(self) -> None:
        """Pure VEC subgraphs (BiasAdd and Relu -> ResidualAdd) with output > 16 KB ACC (16x512 -> 32 KB if ACC):
        must compile & run end-to-end via OpTrait.uses_acc==False with PVModel 0-ULP."""
        m, n = 16, 512  # 16*512*4 = 32,768 B > 16,384 B ACC_BANK_BYTES
        cases = [
            ("bias_add_16x512", _build_pure_vec_bias_onnx(m, n, seed=4320), ["BiasAdd"]),
            ("relu_res_16x512", _build_pure_vec_relu_res_onnx(m, n, seed=4321), ["Relu", "ResidualAdd"]),
        ]
        for label, (onnx_blob, x_f), expected_ops in cases:
            with self.subTest(case=label):
                npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

                op_types = [nd.op_type for nd in art.graph_ir.subgraphs[0].nodes]
                self.assertEqual(op_types, expected_ops)

                for spec in art.schedule_ir.tiles:
                    self.assertFalse(spec.uses_acc())
                    self.assertIs(spec.extra["uses_acc"], False)
                    self.assertGreater(spec.n_tile, 256)
                    self.assertGreater(spec.m_tile * spec.n_tile * 4, ACC_BANK_BYTES)
                    spec.validate(l1_max_lines=L1_GEN1_MAX_LINES)

                sx = art.graph_ir.tensors["X"].quant.scale[0]
                zx = art.graph_ir.tensors["X"].quant.zero_point[0]
                x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
                y_ref_i8 = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
                got_i8, guard = _run_npub_on_pv_gt4gb(npub_blob, x_q, m * n)
                self.assertEqual(got_i8, y_ref_i8)
                self.assertEqual(guard, b"\xDE" * 64)

                # Independent FP64 cosine sanity check
                sy = art.graph_ir.tensors["Y"].quant.scale[0]
                zy = art.graph_ir.tensors["Y"].quant.zero_point[0]
                got_f = [(v - zy) * sy for v in got_i8]
                ref_f = [(v - zy) * sy for v in y_ref_i8]
                self.assertGreaterEqual(cosine_similarity_fp64(got_f, ref_f), 0.9999)

    def test_triple_pure_vec_l1_cascade_loop_exterior_events_end_to_end(self) -> None:
        """RT-P0-01 regression: 3-op pure VEC L1 cascade BiasAdd -> Relu -> ResidualAdd at (16, 64) and
        large-dim (16, 512) (>16 KB ACC). Verifies compile_onnx_to_npub and direct schedule_tiles +
        verify_static_gates pass with 0 errors, all SET_EVENT/WAIT_EVENT are outside LOOP_BEGIN..LOOP_END,
        and PVModel (>4GB) achieves 0-ULP with intact 64B 0xDE guard tail."""
        isa = IsaSpec.load_default()
        cases = [
            ("triple_vec_16x64", 16, 64, 4322, False),
            ("triple_vec_16x512", 16, 512, 4323, True),
        ]
        for label, m, n, seed, expect_gt_acc in cases:
            with self.subTest(case=label):
                onnx_blob, x_f = _build_triple_pure_vec_cascade_onnx(m, n, seed=seed)
                npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

                op_types = [nd.op_type for nd in art.graph_ir.subgraphs[0].nodes]
                self.assertEqual(op_types, ["BiasAdd", "Relu", "ResidualAdd"])
                self.assertEqual(art.arena_size, 0)
                self.assertEqual(art.npub_header.arena_size, 0)
                self.assertEqual(len(art.schedule_ir.tiles), 3)

                for spec in art.schedule_ir.tiles:
                    self.assertFalse(spec.uses_acc())
                    self.assertIs(spec.extra["uses_acc"], False)
                    spec.validate(l1_max_lines=L1_GEN1_MAX_LINES)
                    if expect_gt_acc:
                        self.assertGreater(spec.n_tile, 256)
                        self.assertGreater(spec.m_tile * spec.n_tile * 4, ACC_BANK_BYTES)

                # Direct schedule_tiles + verify_static_gates check (0 errors)
                tile_ops = [emit_kernel(tile) for tile in art.schedule_ir.tiles]
                sched_ops = schedule_tiles(tile_ops, art.schedule_ir.tiles, append_halt=True)
                verify_static_gates(sched_ops, isa, sku_name="GEN1_4T", iter1_p1_only=True)
                opt_ops = optimize_csrs(sched_ops, isa)
                verify_static_gates(opt_ops, isa, sku_name="GEN1_4T", iter1_p1_only=True)

                # Every SET_EVENT / WAIT_EVENT must be placed strictly outside LOOP_BEGIN..LOOP_END
                for stage_name, ops_seq in (("schedule_tiles", sched_ops), ("optimize_csrs", opt_ops)):
                    loop_depth = 0
                    seen_loop = False
                    seen_event = False
                    for op in ops_seq:
                        if op.mnemonic == "LOOP_BEGIN":
                            loop_depth += 1
                            seen_loop = True
                        elif op.mnemonic == "LOOP_END":
                            self.assertGreater(loop_depth, 0, f"Unmatched LOOP_END in {stage_name}")
                            loop_depth -= 1
                        elif op.mnemonic in ("SET_EVENT", "WAIT_EVENT"):
                            seen_event = True
                            self.assertEqual(
                                loop_depth,
                                0,
                                f"{stage_name}: {op.mnemonic} must be outside LOOP_BEGIN..LOOP_END "
                                f"(loop_depth={loop_depth})",
                            )
                    self.assertEqual(loop_depth, 0, f"Unclosed HW loop in {stage_name}")
                    self.assertTrue(seen_loop, f"Expected BiasAdd HW loop in {stage_name}")
                    self.assertTrue(seen_event, f"Expected cross-tile sync events in {stage_name}")

                # PVModel (>4GB) 0-ULP + 64B 0xDE guard tail + FP64 cosine
                sx = art.graph_ir.tensors["X"].quant.scale[0]
                zx = art.graph_ir.tensors["X"].quant.zero_point[0]
                x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
                y_ref_i8 = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
                got_i8, guard = _run_npub_on_pv_gt4gb(npub_blob, x_q, m * n)
                self.assertEqual(got_i8, y_ref_i8)
                self.assertEqual(guard, b"\xDE" * 64)

                sy = art.graph_ir.tensors["Y"].quant.scale[0]
                zy = art.graph_ir.tensors["Y"].quant.zero_point[0]
                got_f = [(v - zy) * sy for v in got_i8]
                ref_f = [(v - zy) * sy for v in y_ref_i8]
                self.assertGreaterEqual(cosine_similarity_fp64(got_f, ref_f), 0.9999)

    def test_boundary_counterexamples_deterministic_compiler_errors(self) -> None:
        """Illegal shapes, L1 OOM & 2-pipe/3-pipe deadlock counterexamples must raise deterministic CompilerError."""
        isa = IsaSpec.load_default()

        # 1) Illegal shapes (zero dim, negative dim, negative initializer dim) -> E_FE_DYNAMIC_SHAPE
        for bad_dims, bad_init_dims in (([0, 32], None), ([-1, 32], None), ([16, 32], [32, -4])):
            inits = [OnnxTensor("B", bad_init_dims, ONNX_DTYPE_FLOAT, [0.0])] if bad_init_dims else []
            g_bad = OnnxGraph(
                name="bad_shape",
                nodes=[OnnxNode("Relu", ["X"], ["Y"], name="r0")],
                initializers=inits,
                inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, bad_dims)],
                outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [16, 32])],
            )
            with self.assertRaises(CompilerError) as cm:
                import_onnx(encode_onnx_model(OnnxModel(graph=g_bad)))
            self.assertEqual(cm.exception.code, "E_FE_DYNAMIC_SHAPE")

        # 2) L1 capacity overflow on undersized SKU (1 KB L1 = 32 lines = 8 lines/BG) -> E_SCH_L1_OOM
        tiny_sku = dict(SKUS["GEN1_4T"])
        tiny_sku["l1_kb"] = 1
        sg_oom = Subgraph(
            subgraph_id="sg0",
            target="NPU",
            inputs=["X", "W"],
            outputs=["Y"],
            nodes=[OpNode("fc0", "Linear", ("X", "W"), ("Y",), {"act_type": "NONE"}, "NPU")],
        )
        tensors_oom = {
            "X": TensorDesc("X", (64, 64), "INT8"),
            "W": TensorDesc("W", (64, 64), "INT8", is_const=True),
            "Y": TensorDesc("Y", (64, 64), "INT8"),
        }
        with self.assertRaises(CompilerError) as cm_oom:
            plan_tiling(sg_oom, tensors_oom, tiny_sku, sku_name="TINY_4KB")
        self.assertEqual(cm_oom.exception.code, "E_SCH_L1_OOM")

        # 3) Graph-level cycle deadlock -> E_FE_CYCLE_GRAPH
        g_cyc = GraphIR(
            model_name="cyc_dag",
            tensors={
                "X": TensorDesc("X", (16, 16), "FP32"),
                "a": TensorDesc("a", (16, 16), "FP32"),
                "b": TensorDesc("b", (16, 16), "FP32"),
            },
            subgraphs=[
                Subgraph(
                    subgraph_id="sg0",
                    target="NPU",
                    inputs=["X"],
                    outputs=["a"],
                    nodes=[
                        OpNode("r1", "Relu", ("b",), ("a",), {}, "NPU"),
                        OpNode("r2", "Relu", ("a",), ("b",), {}, "NPU"),
                    ],
                )
            ],
        )
        with self.assertRaises(CompilerError) as cm_cyc:
            partition_graph_acyclic(g_cyc, CapabilityTable(isa))
        self.assertEqual(cm_cyc.exception.code, "E_FE_CYCLE_GRAPH")

        # 4) 2-pipe & 3-pipe circular event deadlocks -> E_CG_EVT_DEADLOCK
        deadlock_2pipe = [
            KernelOp("WAIT_EVENT", flags={"dst_pipe_id": 0, "consume_en": 1}, dst=1 << 1),
            KernelOp("SET_EVENT", flags={"src_pipe_id": 0}, dst=1 << 0),
            KernelOp("WAIT_EVENT", flags={"dst_pipe_id": 2, "consume_en": 1}, dst=1 << 0),
            KernelOp("SET_EVENT", flags={"src_pipe_id": 2}, dst=1 << 1),
            KernelOp("HALT"),
        ]
        with self.assertRaises(CompilerError) as cm_dl2:
            verify_static_gates(deadlock_2pipe, isa)
        self.assertEqual(cm_dl2.exception.code, "E_CG_EVT_DEADLOCK")

        deadlock_3pipe = [
            KernelOp("WAIT_EVENT", flags={"dst_pipe_id": 0, "consume_en": 1}, dst=1 << 2),
            KernelOp("SET_EVENT", flags={"src_pipe_id": 0}, dst=1 << 0),
            KernelOp("WAIT_EVENT", flags={"dst_pipe_id": 2, "consume_en": 1}, dst=1 << 0),
            KernelOp("SET_EVENT", flags={"src_pipe_id": 2}, dst=1 << 1),
            KernelOp("WAIT_EVENT", flags={"dst_pipe_id": 3, "consume_en": 1}, dst=1 << 1),
            KernelOp("SET_EVENT", flags={"src_pipe_id": 3}, dst=1 << 2),
            KernelOp("HALT"),
        ]
        with self.assertRaises(CompilerError) as cm_dl3:
            verify_static_gates(deadlock_3pipe, isa)
        self.assertEqual(cm_dl3.exception.code, "E_CG_EVT_DEADLOCK")

    def test_tactic_cost_cache_injection_steers_32b_tiler_and_pv_0ulp(self) -> None:
        """Real TacticCostCache injection must override analytical formula in 3.2b plan_tiling/lower_to_schedule_ir
        and still produce a statically verified, PVModel 0-ULP .npub."""
        rng = random.Random(4330)
        m, k, n = 64, 192, 192
        w = [rng.uniform(-0.12, 0.12) for _ in range(n * k)]
        b = [rng.uniform(-0.04, 0.04) for _ in range(n)]
        x_f = [rng.uniform(-1.0, 1.0) for _ in range(m * k)]

        g_onnx = OnnxGraph(
            name="cache_steer_64x192x192",
            nodes=[OnnxNode("Gemm", ["X", "W", "B"], ["Y"], name="fc0", attributes=_gemm_attrs())],
            initializers=[
                OnnxTensor("W", [n, k], ONNX_DTYPE_FLOAT, w),
                OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, b),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        isa = IsaSpec.load_default()
        raw_g, raw_d = import_onnx(encode_onnx_model(OnnxModel(graph=g_onnx)))
        part_g = partition_graph_acyclic(raw_g, CapabilityTable(isa))
        fused_g, fused_d = fuse_graph(part_g, raw_d)
        quant_g, quant_d = quantize_graph(fused_g, fused_d, [{"X": x_f}])

        sg = quant_g.subgraphs[0]
        sku = isa.get_sku("GEN1_4T")
        default_plan = plan_tiling(sg, quant_g.tensors, sku, sku_name="GEN1_4T", cost_cache=None)[0]
        self.assertEqual(default_plan.cost_source, "analytical")

        env = _build_tactic_env(sg.nodes[0], "gemm_int8", quant_g.tensors, sku, "GEN1_4T")
        proposals = evaluate_op_tactics("gemm_int8", env, cost_cache=None)
        alt_candidates = [p for p in proposals if p.tactic_id != default_plan.tactic_id]
        self.assertGreater(len(alt_candidates), 0, "Expected competing tactics in TacticPool")
        chosen_alt = alt_candidates[-1]  # Pick a non-default competing tactic

        # Persist & reload TacticCostCache with CA-measured cycle count strictly lower than analytical winner
        cache = TacticCostCache()
        cache.put(
            CalibratedTacticCost(
                "GEN1_4T",
                "gemm_int8",
                chosen_alt.tactic_id,
                env.shape_key,
                ca_cycles=100,
                est_mfu=0.95,
            )
        )
        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "tactic_cost_cache.json"
            cache.save(cache_path)
            loaded_cache = TacticCostCache.load(cache_path)

        steered_plan = plan_tiling(sg, quant_g.tensors, sku, sku_name="GEN1_4T", cost_cache=loaded_cache)[0]
        self.assertEqual(steered_plan.tactic_id, chosen_alt.tactic_id)
        self.assertNotEqual(steered_plan.tactic_id, default_plan.tactic_id)
        self.assertEqual(steered_plan.cost_source, "ca_cache")

        # Lower with injected cache -> emit -> static gates -> pack .npub -> PVModel 0-ULP
        sched_ir, wgt_layout, arena_size = lower_to_schedule_ir(
            sg, quant_g.tensors, quant_d, sku_name="GEN1_4T", isa=isa, cost_cache=loaded_cache
        )
        for spec in sched_ir.tiles:
            self.assertEqual(spec.extra["tactic_id"], chosen_alt.tactic_id)
            self.assertEqual(spec.extra["cost_source"], "ca_cache")

        tile_ops = [emit_kernel(tile) for tile in sched_ir.tiles]
        opt_ops = optimize_csrs(schedule_tiles(tile_ops, sched_ir.tiles, append_halt=True), isa)
        verify_static_gates(opt_ops, isa, sku_name="GEN1_4T", iter1_p1_only=True)
        prog = assemble_ops(opt_ops, isa, subgraph_id=sg.subgraph_id, iter1_p1_only=True)
        npub_blob = pack_npub(
            prog.to_bytes(),
            wgt_bytes=wgt_layout.wgt_bytes,
            const_bytes=wgt_layout.const_bytes,
            isa_major=isa.isa_version["major"],
            isa_minor=isa.isa_version["minor"],
            req_cap_mask=1 << CSU_CAP_BITS["INT8"],
            arena_size=arena_size,
            kv_size=0,
        )

        sx = quant_g.tensors["X"].quant.scale[0]
        zx = quant_g.tensors["X"].quant.zero_point[0]
        x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
        y_ref_i8 = eval_graph_int8(quant_g, quant_d, {"X": x_q})["Y"]
        got_i8, guard = _run_npub_on_pv_gt4gb(npub_blob, x_q, m * n)
        self.assertEqual(got_i8, y_ref_i8)
        self.assertEqual(guard, b"\xDE" * 64)


if __name__ == "__main__":
    unittest.main()
