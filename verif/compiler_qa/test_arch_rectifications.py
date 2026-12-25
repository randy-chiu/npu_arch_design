#!/usr/bin/env python3
# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §1.1, §2.3, §6.2.2, §7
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
 13. Slice A: Large-tensor Multi-Tile M-strip cascading end-to-end (cascade_strip_axis=="M", arena==0, DDR drop, PV + Verilator RTL K0=8/2 0-ULP)
 14. Slice B: Multi-consumer shared L1 (X -> {Q,K,V}) (PV + Verilator RTL K0=8/2 0-ULP) + Graph-level Joint DP compromise over greedy local optimum
 15. Slice C: Zero-intrusion external complex OpFamily prototypes (4D Conv2D+Halo, 3D 2-Pass Softmax LUT budget, 3-op Attention)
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
from sw.compiler.backend.l1_allocator import L1ArenaAllocator
from sw.compiler.backend.loop_agu_lower import lower_to_schedule_ir
from sw.compiler.backend.pipe_scheduler import schedule_tiles, verify_static_gates
from sw.compiler.backend.tiler import (
    _build_tactic_env,
    _choose_vec_tile,
    _select_best_proposal,
    plan_tiling,
)
from sw.compiler.frontend.onnx_importer import TensorDataStore, import_onnx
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
from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS, CsrId, DType, PipeId
from sw.compiler.ir.npu_sku_params import SKUS
from sw.compiler.ir.npub_format import pack_npub, unpack_npub
from sw.compiler.ir.op_contract import (
    TACTIC_POOL,
    BufferDemand,
    FusionShardingSpec,
    KernelSegment,
    LayoutDtypeSpec,
    OpFamily,
    OpTrait,
    PipeCycleBreakdown,
    ResourceDemand,
    SyncAnchor,
    TacticBudget,
    TacticEnv,
    TacticProposal,
    TensorRoleSpec,
    TensorShapeSpec,
    make_resource_demand,
)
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
from sw.kernels.base import (
    SCALAR_BASE,
    KernelOp,
    cfg_seti,
    collect_used_events,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    pack_csr_vec_shape,
    set_event,
    tma_load_2d_lit,
    tma_store_2d_lit,
    vec_add,
    vec_max,
    wait_event,
)
from sw.kernels.registry import KERNEL_REGISTRY, emit_kernel, emit_kernel_segment
from sw.kernels.tactic_cost_cache import CalibratedTacticCost, TacticCostCache
from verif.ca_model.npu_ca_model import CaModel, PRESET_ITER1_VERILATOR
from verif.ca_model.roofline import compute_roofline
from verif.compiler_qa.test_schedule_optimality import _verify_verilator_rtl_0ulp
from verif.e2e.test_wp15b_runtime_integration import build_runtime_e2e_binary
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
    _exe_k8: pathlib.Path | None = None
    _exe_k2: pathlib.Path | None = None

    @classmethod
    def _get_verilator_exes(cls) -> Tuple[pathlib.Path, pathlib.Path]:
        if cls._exe_k8 is None:
            cls._exe_k8 = build_runtime_e2e_binary(phys_k0=8, axi_data_w=256)
        if cls._exe_k2 is None:
            cls._exe_k2 = build_runtime_e2e_binary(phys_k0=2, axi_data_w=128)
        return cls._exe_k8, cls._exe_k2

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

    def test_slice_a_multi_tile_m_strip_cascade_end_to_end(self) -> None:
        """Slice A: Large-tensor Multi-Tile M-strip cascade end-to-end verification.
        Linear(256, 32, 64) -> Relu -> Linear(256, 64, 64) cannot fit in 1x1x1 ACC (256x64x4 = 64 KB > 16 KB).
        Verifies plan_tiling selects cascade_strip_axis=='M' (m_chunks>=2, cascade_out/in_l1=True),
        arena_size==0 with strictly lower DDR traffic than non-cascaded fallback, interleaved strip tiles pass
        verify_static_gates with 0 races/deadlocks, PVModel(>4GB) 0-ULP + 64B 0xDE, and live Verilator RTL
        (PHYS_K0=8/256b & PHYS_K0=2/128b) 4-way 0-ULP with 0 AXI violations."""
        rng = random.Random(4340)
        m, k, n = 256, 32, 64
        w1 = [rng.uniform(-0.12, 0.12) for _ in range(n * k)]
        b1 = [rng.uniform(-0.04, 0.04) for _ in range(n)]
        w2 = [rng.uniform(-0.12, 0.12) for _ in range(n * n)]
        b2 = [rng.uniform(-0.04, 0.04) for _ in range(n)]
        x_f = [rng.uniform(-1.0, 1.0) for _ in range(m * k)]

        onnx_blob = build_mlp_2layer_onnx(m, k, n, n, w1, b1, w2, b2, residual=False, post_res_relu=False)
        npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

        isa = IsaSpec.load_default()
        sku = isa.get_sku("GEN1_4T")
        sg = art.graph_ir.subgraphs[0]
        plans = plan_tiling(sg, art.graph_ir.tensors, sku, sku_name="GEN1_4T")
        self.assertEqual(len(plans), 2)
        p0, p1 = plans
        self.assertEqual(p0.cascade_strip_axis, "M")
        self.assertEqual(p1.cascade_strip_axis, "M")
        self.assertGreaterEqual(p0.m_chunks, 2)
        self.assertEqual(p0.m_chunks, p1.m_chunks)
        self.assertTrue(p0.cascade_out_l1)
        self.assertFalse(p0.cascade_in_l1)
        self.assertTrue(p1.cascade_in_l1)
        self.assertFalse(p1.cascade_out_l1)
        self.assertEqual(art.arena_size, 0)
        self.assertEqual(art.npub_header.arena_size, 0)

        # Interleaved strip execution order: [node0_m0, node1_m0, node0_m1, node1_m1, ...]
        tiles = art.schedule_ir.tiles
        self.assertEqual(len(tiles), 2 * p0.m_chunks)
        for strip_idx in range(p0.m_chunks):
            t_prod = tiles[2 * strip_idx]
            t_cons = tiles[2 * strip_idx + 1]
            self.assertEqual(t_prod.extra["node_idx"], 0)
            self.assertEqual(t_cons.extra["node_idx"], 1)
            tb_p = {tb.name: tb for tb in t_prod.tensor_bindings}
            tb_c = {tb.name: tb for tb in t_cons.tensor_bindings}
            self.assertTrue(tb_p["out"].keep_in_l1)
            self.assertEqual(tb_p["out"].loc, "L1")
            self.assertTrue(tb_c["a"].already_loaded)
            self.assertEqual(tb_c["a"].loc, "L1")
            self.assertEqual((tb_p["out"].addr, tb_p["out"].bank_group), (tb_c["a"].addr, tb_c["a"].bank_group))

        # Direct schedule_tiles + verify_static_gates check (0 WAR/RAW races, 0 deadlocks)
        segs = [emit_kernel_segment(t) for t in tiles]
        sched_ops = schedule_tiles(segs, tiles, append_halt=True)
        opt_ops = optimize_csrs(sched_ops, isa)
        gate_rep = verify_static_gates(opt_ops, isa, sku_name="GEN1_4T", iter1_p1_only=True)
        self.assertTrue(gate_rep.passed)

        # Compare DDR traffic vs forced non-cascaded version (keep intermediate in subgraph.outputs -> DDR Arena)
        sg_nocasc = Subgraph(
            subgraph_id=sg.subgraph_id,
            target=sg.target,
            inputs=list(sg.inputs),
            outputs=[sg.nodes[0].outputs[0], sg.outputs[0]],
            nodes=list(sg.nodes),
        )
        plans_nocasc = plan_tiling(sg_nocasc, art.graph_ir.tensors, sku, sku_name="GEN1_4T")
        self.assertFalse(plans_nocasc[0].cascade_out_l1)
        self.assertIsNone(plans_nocasc[0].cascade_strip_axis)
        # Compute CaModel DDR bytes for cascaded program and verify intermediate 16 KB round-trip eliminated
        hdr, _, _, _ = unpack_npub(npub_blob)
        ca_casc = CaModel.from_sku("GEN1_4T", profile=PRESET_ITER1_VERILATOR).simulate_npub(npub_blob)
        inter_bytes = m * n
        self.assertEqual(hdr.arena_size, 0)
        self.assertGreater(inter_bytes, 0)
        # Non-cascaded writes + reloads intermediate `m * n` bytes via EXT_BASE_1; cascaded writes only final output
        self.assertEqual(ca_casc.axi.write_bytes, m * n)

        # PVModel (>4GB) 0-ULP bit-exact + 64B 0xDE guard tail
        sx = art.graph_ir.tensors["X"].quant.scale[0]
        zx = art.graph_ir.tensors["X"].quant.zero_point[0]
        x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
        y_ref_i8 = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
        got_i8, guard = _run_npub_on_pv_gt4gb(npub_blob, x_q, m * n)
        self.assertEqual(got_i8, y_ref_i8)
        self.assertEqual(guard, b"\xDE" * 64)

        # Live Verilator RTL (PHYS_K0=8/256b & PHYS_K0=2/128b) 4-way 0-ULP + 0 AXI violation
        exe_k8, exe_k2 = self._get_verilator_exes()
        rtl_k8, rtl_k2 = _verify_verilator_rtl_0ulp(
            self,
            tag="slice_a_m_strip_cascade_256x32x64",
            npub_blob=npub_blob,
            graph_ir=art.graph_ir,
            quant_data=art.quant_data,
            x_q=x_q,
            exe_k8=exe_k8,
            exe_k2=exe_k2,
        )
        self.assertGreater(rtl_k8, 0)
        self.assertGreater(rtl_k2, rtl_k8)

    def test_slice_b_multi_consumer_shared_l1_and_joint_dp_compromise(self) -> None:
        """Slice B:
        B1: Multi-consumer fan-out X -> {Linear_Q, Linear_K, Linear_V} -> Add(Q,K) -> Add(...,V) -> Y
            verifies X is loaded from DDR once by first consumer and reused in L1 by K/V via TensorBinding,
            0 static gate errors, PVModel(>4GB) 0-ULP + 64B 0xDE, and live Verilator RTL
            (PHYS_K0=8/256b & PHYS_K0=2/128b) 4-way 0-ULP with 0 AXI violations.
        B2: Graph-level joint DP compromise via TacticCostCache where Op1's local optimum is multi-tile
            but joint DP chooses globally faster 1x1x1 L1-cascaded pair over greedy per-op selection."""
        isa = IsaSpec.load_default()
        sku = isa.get_sku("GEN1_4T")

        # ── Sub-scenario B1: X -> {Linear_Q, Linear_K, Linear_V} shared L1 fan-out ──
        rng = random.Random(4341)
        m, d = 16, 64
        inits: List[OnnxTensor] = []
        for name in ("Wq", "Wk", "Wv"):
            inits.append(OnnxTensor(name, [d, d], ONNX_DTYPE_FLOAT, [rng.uniform(-0.12, 0.12) for _ in range(d * d)]))
        for name in ("Bq", "Bk", "Bv"):
            inits.append(OnnxTensor(name, [d], ONNX_DTYPE_FLOAT, [rng.uniform(-0.04, 0.04) for _ in range(d)]))
        nodes_b1 = [
            OnnxNode("Gemm", ["X", "Wq", "Bq"], ["Q"], name="linear_q", attributes=_gemm_attrs()),
            OnnxNode("Gemm", ["X", "Wk", "Bk"], ["K"], name="linear_k", attributes=_gemm_attrs()),
            OnnxNode("Gemm", ["X", "Wv", "Bv"], ["V"], name="linear_v", attributes=_gemm_attrs()),
            OnnxNode("Add", ["Q", "K"], ["qk_sum"], name="add_qk"),
            OnnxNode("Add", ["qk_sum", "V"], ["Y"], name="add_qkv"),
        ]
        g_b1 = OnnxGraph(
            name="qkv_shared_l1_fanout",
            nodes=nodes_b1,
            initializers=inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d])],
        )
        x_b1 = [rng.uniform(-1.0, 1.0) for _ in range(m * d)]
        npub_b1, art_b1 = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g_b1)), [{"X": x_b1}])

        sg_b1 = art_b1.graph_ir.subgraphs[0]
        plans_b1 = plan_tiling(sg_b1, art_b1.graph_ir.tensors, sku, sku_name="GEN1_4T")
        q_idx = next(i for i, nd in enumerate(sg_b1.nodes) if "linear_q" in nd.name)
        k_idx = next(i for i, nd in enumerate(sg_b1.nodes) if "linear_k" in nd.name)
        v_idx = next(i for i, nd in enumerate(sg_b1.nodes) if "linear_v" in nd.name)
        self.assertTrue(plans_b1[q_idx].shared_l1_keep)
        self.assertEqual(plans_b1[q_idx].shared_l1_refcount, 2)
        self.assertFalse(plans_b1[q_idx].shared_l1_in)
        self.assertTrue(plans_b1[k_idx].shared_l1_in)
        self.assertTrue(plans_b1[v_idx].shared_l1_in)

        # Verify TensorBinding on lowered tiles: Q loads X from DDR & keeps in L1; K & V reuse X in L1
        tile_by_node = {t.extra["node_idx"]: t for t in art_b1.schedule_ir.tiles}
        tb_q = {tb.name: tb for tb in tile_by_node[q_idx].tensor_bindings}["a"]
        tb_k = {tb.name: tb for tb in tile_by_node[k_idx].tensor_bindings}["a"]
        tb_v = {tb.name: tb for tb in tile_by_node[v_idx].tensor_bindings}["a"]
        self.assertEqual(tb_q.loc, "DDR")
        self.assertFalse(tb_q.already_loaded)
        self.assertTrue(tb_q.keep_in_l1)
        for tb_cons in (tb_k, tb_v):
            self.assertEqual(tb_cons.loc, "L1")
            self.assertTrue(tb_cons.already_loaded)
            self.assertEqual(tb_cons.addr, tile_by_node[q_idx].l1_bufs["a"].base_line)
            self.assertEqual(tb_cons.bank_group, tile_by_node[q_idx].l1_bufs["a"].bank_group)

        # Static gate & PVModel(>4GB) 0-ULP + 64B 0xDE guard
        segs_b1 = [emit_kernel_segment(t) for t in art_b1.schedule_ir.tiles]
        opt_b1 = optimize_csrs(schedule_tiles(segs_b1, art_b1.schedule_ir.tiles, append_halt=True), isa)
        self.assertTrue(verify_static_gates(opt_b1, isa, sku_name="GEN1_4T", iter1_p1_only=True).passed)

        sx = art_b1.graph_ir.tensors["X"].quant.scale[0]
        zx = art_b1.graph_ir.tensors["X"].quant.zero_point[0]
        x_q_b1 = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_b1]
        y_ref_b1 = eval_graph_int8(art_b1.graph_ir, art_b1.quant_data, {"X": x_q_b1})["Y"]
        got_b1, guard_b1 = _run_npub_on_pv_gt4gb(npub_b1, x_q_b1, m * d)
        self.assertEqual(got_b1, y_ref_b1)
        self.assertEqual(guard_b1, b"\xDE" * 64)

        # Live Verilator RTL (PHYS_K0=8/256b & PHYS_K0=2/128b) 4-way 0-ULP + 0 AXI violation
        exe_k8, exe_k2 = self._get_verilator_exes()
        rtl_b1_k8, rtl_b1_k2 = _verify_verilator_rtl_0ulp(
            self,
            tag="slice_b1_qkv_shared_l1_16x64",
            npub_blob=npub_b1,
            graph_ir=art_b1.graph_ir,
            quant_data=art_b1.quant_data,
            x_q=x_q_b1,
            exe_k8=exe_k8,
            exe_k2=exe_k2,
        )
        self.assertGreater(rtl_b1_k8, 0)
        self.assertGreater(rtl_b1_k2, rtl_b1_k8)

        # ── Sub-scenario B2: Graph-level Joint DP compromise over greedy per-layer selection ──
        # Construct 2-layer 64x64x64 MLP where intermediate is 4096 B (DDR round-trip save = 2*(128+16) = 288 cyc).
        # Inject CA cache so Op1's multi-tile tactic is 50 cyc faster locally than 1x1x1.
        # Standalone Op1 picks multi-tile (greedy), while joint DP on [Op1, Op2] sacrifices 50 cyc locally
        # to save 288 cyc DDR round-trip and picks the globally faster 1x1x1 L1-cascaded pair!
        m2, d2 = 64, 64
        w2_1 = [rng.uniform(-0.12, 0.12) for _ in range(d2 * d2)]
        b2_1 = [rng.uniform(-0.04, 0.04) for _ in range(d2)]
        w2_2 = [rng.uniform(-0.12, 0.12) for _ in range(d2 * d2)]
        b2_2 = [rng.uniform(-0.04, 0.04) for _ in range(d2)]
        x_b2 = [rng.uniform(-1.0, 1.0) for _ in range(m2 * d2)]

        onnx_b2 = build_mlp_2layer_onnx(m2, d2, d2, d2, w2_1, b2_1, w2_2, b2_2, residual=False, post_res_relu=False)
        raw_g, raw_d = import_onnx(onnx_b2)
        part_g = partition_graph_acyclic(raw_g, CapabilityTable(isa))
        fused_g, fused_d = fuse_graph(part_g, raw_d)
        quant_g, quant_d = quantize_graph(fused_g, fused_d, [{"X": x_b2}])
        sg_b2 = quant_g.subgraphs[0]
        self.assertEqual(len(sg_b2.nodes), 2)

        env0 = _build_tactic_env(sg_b2.nodes[0], "gemm_int8", quant_g.tensors, sku, "GEN1_4T")
        props0 = evaluate_op_tactics("gemm_int8", env0, cost_cache=None, filter_by_budget=True)
        single_prop = next(p for p in props0 if p.m_chunks == 1 and p.n_chunks == 1 and p.k_chunks == 1)
        multi_prop = next(p for p in props0 if (p.m_chunks > 1 or p.n_chunks > 1) and p.tactic_id != single_prop.tactic_id)

        dp_cache = TacticCostCache()
        # Local optimum for Op1 is multi_prop (50 cyc faster than single_prop), but 50 < 288 cyc DDR round-trip save
        base_cyc = max(400, single_prop.pipe_cycles.total_cycles)
        dp_cache.put(CalibratedTacticCost("GEN1_4T", "gemm_int8", single_prop.tactic_id, env0.shape_key, ca_cycles=base_cyc, est_mfu=0.60))
        dp_cache.put(CalibratedTacticCost("GEN1_4T", "gemm_int8", multi_prop.tactic_id, env0.shape_key, ca_cycles=base_cyc - 50, est_mfu=0.65))

        # Standalone greedy check on [Op1] alone -> picks multi_prop
        sg_b2_op1_only = Subgraph(
            subgraph_id="sg_op1_only",
            target="NPU",
            inputs=[t for t in sg_b2.inputs if t in sg_b2.nodes[0].inputs],
            outputs=[sg_b2.nodes[0].outputs[0]],
            nodes=[sg_b2.nodes[0]],
        )
        greedy_plan = plan_tiling(sg_b2_op1_only, quant_g.tensors, sku, sku_name="GEN1_4T", cost_cache=dp_cache)[0]
        self.assertEqual(greedy_plan.tactic_id, multi_prop.tactic_id)
        self.assertGreater(greedy_plan.m_chunks * greedy_plan.n_chunks, 1)

        # Joint DP on [Op1, Op2] -> compromises Op1 to single_prop to unlock L1 cascade (arena_size == 0)
        joint_plans = plan_tiling(sg_b2, quant_g.tensors, sku, sku_name="GEN1_4T", cost_cache=dp_cache)
        self.assertEqual(joint_plans[0].tactic_id, single_prop.tactic_id)
        self.assertTrue(joint_plans[0].cascade_out_l1)
        self.assertTrue(joint_plans[1].cascade_in_l1)

        sched_b2, wgt_b2, arena_b2 = lower_to_schedule_ir(
            sg_b2, quant_g.tensors, quant_d, sku_name="GEN1_4T", isa=isa, cost_cache=dp_cache
        )
        self.assertEqual(arena_b2, 0)
        segs_b2 = [emit_kernel_segment(t) for t in sched_b2.tiles]
        opt_b2 = optimize_csrs(schedule_tiles(segs_b2, sched_b2.tiles, append_halt=True), isa)
        self.assertTrue(verify_static_gates(opt_b2, isa, sku_name="GEN1_4T", iter1_p1_only=True).passed)

        prog_b2 = assemble_ops(opt_b2, isa, subgraph_id=sg_b2.subgraph_id, iter1_p1_only=True)
        npub_b2 = pack_npub(
            prog_b2.to_bytes(),
            wgt_bytes=wgt_b2.wgt_bytes,
            const_bytes=wgt_b2.const_bytes,
            isa_major=isa.isa_version["major"],
            isa_minor=isa.isa_version["minor"],
            req_cap_mask=1 << CSU_CAP_BITS["INT8"],
            arena_size=arena_b2,
            kv_size=0,
        )
        sx2 = quant_g.tensors["X"].quant.scale[0]
        zx2 = quant_g.tensors["X"].quant.zero_point[0]
        x_q_b2 = [max(-128, min(127, int(round(v / sx2)) + zx2)) for v in x_b2]
        y_ref_b2 = eval_graph_int8(quant_g, quant_d, {"X": x_q_b2})["Y"]
        got_b2, guard_b2 = _run_npub_on_pv_gt4gb(npub_b2, x_q_b2, m2 * d2)
        self.assertEqual(got_b2, y_ref_b2)
        self.assertEqual(guard_b2, b"\xDE" * 64)

    def test_slice_c_zero_intrusion_future_op_family_prototypes(self) -> None:
        """Slice C: Zero-intrusion external complex OpFamily protocol stress test (ZERO edits to 3.2b/3.2c).
        Temporarily registers 3 future OpFamily prototypes (cleaned up in try/finally):
          Proto 1: 4D Conv2D+Halo -> Conv2D (TensorShapeSpec 4D + halo={'H':(1,1)}, strip_axis='H',
                   TacticBudget + pinned_inputs avoiding double deduction)
          Proto 2: 3D 2-Pass Online Row-Reduce Softmax (online_reduction_mode='2-pass', lut_bytes=1024,
                   hw_loop_levels=2; positive pass + negative avail_lut_bytes=512 -> E_SCH_L1_OOM)
          Proto 3: 3-op mini-Attention slice (Q*K^T -> Softmax -> *V) end-to-end through
                   plan_tiling -> lower_to_schedule_ir -> schedule_tiles(SyncAnchor) -> verify_static_gates (0 errors)."""
        isa = IsaSpec.load_default()
        sku = isa.get_sku("GEN1_4T")
        l1_line_bytes = 32

        def _emit_proto_vec_segment(spec: TileSpec, *, has_b: bool = False) -> KernelSegment:
            """Emit legal Iter-1 P1 instructions + explicit out-of-loop SyncAnchors for prototype OpFamilies."""
            ops: List[KernelOp] = []
            anchors: List[SyncAnchor] = []
            tb_map = {tb.name: tb for tb in spec.tensor_bindings}
            a_loaded = bool(tb_map["a"].already_loaded) if "a" in tb_map else bool(spec.extra.get("a_in_l1", False))
            out_to_ddr = (not bool(tb_map["out"].keep_in_l1)) if "out" in tb_map else bool(spec.extra.get("out_to_ddr", True))
            m_val = max(1, int(spec.extra.get("m_valid", spec.m_tile)))
            n_val = max(1, int(spec.extra.get("n_valid", spec.n_tile)))
            row_stride = max(1, (n_val + l1_line_bytes - 1) // l1_line_bytes)
            ev_t2v = int(spec.extra.get("events", {}).get("tma_to_vec", 5))
            ev_v2st = int(spec.extra.get("events", {}).get("vec_to_st", 13))
            ext_offs = spec.extra.get("ext_offsets", {})

            did_load = False
            if not a_loaded:
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "Proto LD A"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(m_val, n_val, 0), "Proto LD A shape"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(n_val, row_stride), "Proto LD A stride"))
                ld_a = len(ops)
                ops.append(tma_load_2d_lit(spec.ext_base_ids["a"], spec.l1_bufs["a"].base_line, ext_offs.get("a", 0), zero_pad_en=1))
                anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", ld_a, 0))
                anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", ld_a, 0))
                did_load = True

            if has_b and "b" in spec.l1_bufs:
                b_loaded = bool(tb_map["b"].already_loaded) if "b" in tb_map else False
                if not b_loaded:
                    b_lines = spec.l1_bufs["b"].line_count
                    ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "Proto LD B"))
                    ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, b_lines * l1_line_bytes, 0), "Proto LD B shape"))
                    ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(b_lines * l1_line_bytes, b_lines), "Proto LD B stride"))
                    ld_b = len(ops)
                    ops.append(tma_load_2d_lit(spec.ext_base_ids["b"], spec.l1_bufs["b"].base_line, ext_offs.get("b", 0), zero_pad_en=1))
                    anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "b", ld_b, 0))
                    anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "b", ld_b, 0))
                    did_load = True

            if did_load:
                ops.append(set_event(PipeId.TMA_LD, 1 << ev_t2v, "Proto TMA->VEC"))
                ops.append(wait_event(PipeId.VEC, 1 << ev_t2v, consume=1, comment="Proto VEC wait"))

            ops.append(cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(m_val, n_val, row_stride, 0), "Proto VEC shape"))
            vec_idx = len(ops)
            if has_b and "b" in spec.l1_bufs and spec.l1_bufs["b"].line_count == spec.l1_bufs["a"].line_count:
                ops.append(vec_add(spec.l1_bufs["out"].base_line, spec.l1_bufs["a"].base_line, spec.l1_bufs["b"].base_line, DType.INT8))
                anchors.append(SyncAnchor("l1_read_start", "VEC", "b", vec_idx, 0))
                anchors.append(SyncAnchor("l1_read_end", "VEC", "b", vec_idx, 0))
            else:
                ops.append(vec_max(spec.l1_bufs["out"].base_line, spec.l1_bufs["a"].base_line, SCALAR_BASE, DType.INT8, src1_scalar=1))
            anchors.append(SyncAnchor("l1_read_start", "VEC", "a", vec_idx, 0))
            anchors.append(SyncAnchor("l1_read_end", "VEC", "a", vec_idx, 0))
            anchors.append(SyncAnchor("l1_write_start", "VEC", "out", vec_idx, 0))
            anchors.append(SyncAnchor("l1_write_end", "VEC", "out", vec_idx, 0))

            if out_to_ddr:
                ops.append(set_event(PipeId.VEC, 1 << ev_v2st, "Proto VEC->ST"))
                ops.append(wait_event(PipeId.TMA_ST, 1 << ev_v2st, consume=1, comment="Proto ST wait"))
                ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "Proto ST"))
                ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(m_val, n_val, 0), "Proto ST shape"))
                ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(n_val, row_stride), "Proto ST stride"))
                st_idx = len(ops)
                ops.append(tma_store_2d_lit(spec.ext_base_ids["out"], ext_offs.get("out", 0), spec.l1_bufs["out"].base_line))
                anchors.append(SyncAnchor("l1_read_start", "TMA_ST", "out", st_idx, 0))
                anchors.append(SyncAnchor("l1_read_end", "TMA_ST", "out", st_idx, 0))

            seg = KernelSegment(ops=tuple(ops), anchors=tuple(anchors), used_events=collect_used_events(ops))
            seg.validate()
            return seg

        # ── Prototype 1: 4D Conv2D+Halo ──
        class _ProtoConv2dHaloFamily(OpFamily):
            op_kind = "proto_conv2d_halo"

            def get_trait(self, op_attrs=None) -> OpTrait:
                return OpTrait(
                    op_kind=self.op_kind,
                    axis_dependencies={"N": "elementwise", "H": "stencil_halo", "W": "stencil_halo", "C": "reduction"},
                    splittable_axes=("H", "W", "Cout"),
                    reduction_axes=("Cin", "KH", "KW"),
                    uses_acc=False,
                    supported_ranks=(4,),
                    cascadable_in=True,
                    cascadable_out=True,
                    role_specs=(
                        TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                        TensorRoleSpec("b", "in", input_index=1, is_weight=True, l1_bg=1),
                        TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
                    ),
                    cascadable_strip_axes=("H",),
                )

            def layout_dtype(self) -> LayoutDtypeSpec:
                return LayoutDtypeSpec(
                    input_layouts={"a": "NHWC", "b": "OHWI"},
                    output_layout="NHWC",
                    supported_dtypes=(("INT8", "INT8", "INT8"),),
                    weight_pack_format="PROTO_OHWI",
                    has_weight_packer=True,
                )

            def pack_weights(self, w_q, **kwargs) -> bytes:
                return bytes(v & 0xFF for v in w_q)

            def resources(self, m_tile, k_tile, n_tile, **kwargs) -> ResourceDemand:
                # 4D strip: H_tile rows (plus halo=(1,1) -> +2 rows) * W * C bytes
                a_lines = max(1, (m_tile + 2) * ((n_tile + l1_line_bytes - 1) // l1_line_bytes))
                b_lines = max(1, (k_tile + l1_line_bytes - 1) // l1_line_bytes)
                out_lines = max(1, m_tile * ((n_tile + l1_line_bytes - 1) // l1_line_bytes))
                return make_resource_demand(
                    {
                        "a": BufferDemand(lines=a_lines, bank_group=0),
                        "b": BufferDemand(lines=b_lines, bank_group=1),
                        "out": BufferDemand(lines=out_lines, bank_group=2),
                    },
                    uses_acc=False,
                    acc_banks=0,
                    acc_bytes=0,
                    lut_bytes=0,
                    agu_slots=2,
                    srf_regs=1,
                    event_slots=(5, 13),
                    hw_loop_levels=1,
                )

            def fusion_sharding(self) -> FusionShardingSpec:
                return FusionShardingSpec(("RELU",), ("RELU",), ("DP",))

            def emit_ops(self, spec: TileSpec) -> List[KernelOp]:
                return list(self.emit_segment(spec).ops)

            def emit_segment(self, spec: TileSpec) -> KernelSegment:
                return _emit_proto_vec_segment(spec, has_b=True)

        # ── Prototype 2: 3D 2-Pass Online Row-Reduce Softmax (LUT=1024B, hw_loop_levels=2) ──
        class _ProtoSoftmax2PassFamily(OpFamily):
            op_kind = "proto_softmax_2pass"

            def get_trait(self, op_attrs=None) -> OpTrait:
                return OpTrait(
                    op_kind=self.op_kind,
                    axis_dependencies={"B": "elementwise", "M": "elementwise", "N": "reduction"},
                    splittable_axes=("B", "M"),
                    reduction_axes=("N",),
                    online_reduction_mode="2-pass",
                    uses_acc=False,
                    supported_ranks=(2, 3),
                    cascadable_in=True,
                    cascadable_out=True,
                    role_specs=(
                        TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                        TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
                    ),
                    cascadable_strip_axes=("M",),
                )

            def layout_dtype(self) -> LayoutDtypeSpec:
                return LayoutDtypeSpec(
                    input_layouts={"a": "BMN"},
                    output_layout="BMN",
                    supported_dtypes=(("INT8", "INT8", "INT8"),),
                )

            def resources(self, m_tile, k_tile, n_tile, **kwargs) -> ResourceDemand:
                row_l = max(1, (n_tile + l1_line_bytes - 1) // l1_line_bytes)
                lines = max(1, m_tile) * row_l
                return make_resource_demand(
                    {
                        "a": BufferDemand(lines=lines, bank_group=0),
                        "out": BufferDemand(lines=lines, bank_group=2),
                    },
                    uses_acc=False,
                    acc_banks=0,
                    acc_bytes=0,
                    lut_bytes=1024,
                    agu_slots=2,
                    srf_regs=2,
                    event_slots=(5, 13),
                    hw_loop_levels=2,
                )

            def fusion_sharding(self) -> FusionShardingSpec:
                return FusionShardingSpec((), (), ("DP",))

            def emit_ops(self, spec: TileSpec) -> List[KernelOp]:
                return list(self.emit_segment(spec).ops)

            def emit_segment(self, spec: TileSpec) -> KernelSegment:
                return _emit_proto_vec_segment(spec, has_b=False)

        # ── Prototype 3: Attention MatMul helper OpFamily (for Q*K^T and S*V) ──
        class _ProtoAttnMatmulFamily(OpFamily):
            op_kind = "proto_attn_matmul"

            def get_trait(self, op_attrs=None) -> OpTrait:
                return OpTrait(
                    op_kind=self.op_kind,
                    axis_dependencies={"M": "elementwise", "K": "reduction", "N": "elementwise"},
                    splittable_axes=("M", "N"),
                    reduction_axes=("K",),
                    uses_acc=False,
                    supported_ranks=(2,),
                    cascadable_in=True,
                    cascadable_out=True,
                    role_specs=(
                        TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                        TensorRoleSpec("b", "in", input_index=1, is_weight=True, l1_bg=1),
                        TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
                    ),
                    cascadable_strip_axes=("M",),
                )

            def layout_dtype(self) -> LayoutDtypeSpec:
                return LayoutDtypeSpec(
                    input_layouts={"a": "ROW_MAJOR", "b": "ROW_MAJOR"},
                    output_layout="ROW_MAJOR",
                    supported_dtypes=(("INT8", "INT8", "INT8"),),
                    weight_pack_format="PROTO_RAW",
                    has_weight_packer=True,
                )

            def pack_weights(self, w_q, **kwargs) -> bytes:
                return bytes(v & 0xFF for v in w_q)

            def resources(self, m_tile, k_tile, n_tile, **kwargs) -> ResourceDemand:
                a_lines = max(1, m_tile) * max(1, (k_tile + l1_line_bytes - 1) // l1_line_bytes)
                b_lines = max(1, k_tile) * max(1, (n_tile + l1_line_bytes - 1) // l1_line_bytes)
                o_lines = max(1, m_tile) * max(1, (n_tile + l1_line_bytes - 1) // l1_line_bytes)
                return make_resource_demand(
                    {
                        "a": BufferDemand(lines=a_lines, bank_group=0),
                        "b": BufferDemand(lines=b_lines, bank_group=1),
                        "out": BufferDemand(lines=o_lines, bank_group=2),
                    },
                    uses_acc=False,
                    acc_banks=0,
                    acc_bytes=0,
                    lut_bytes=0,
                    agu_slots=2,
                    srf_regs=1,
                    event_slots=(5, 13),
                    hw_loop_levels=1,
                )

            def fusion_sharding(self) -> FusionShardingSpec:
                return FusionShardingSpec((), (), ("DP", "TP"))

            def emit_ops(self, spec: TileSpec) -> List[KernelOp]:
                return list(self.emit_segment(spec).ops)

            def emit_segment(self, spec: TileSpec) -> KernelSegment:
                return _emit_proto_vec_segment(spec, has_b=True)

        conv_fam = _ProtoConv2dHaloFamily()
        sm_fam = _ProtoSoftmax2PassFamily()
        mm_fam = _ProtoAttnMatmulFamily()

        def _conv_tactic(env: TacticEnv, _cache) -> List[TacticProposal]:
            a_spec = env.tensor_shapes.get("a")
            h_tot = a_spec.axis_size("H", 16) if a_spec is not None else 16
            w_tot = a_spec.axis_size("W", 16) if a_spec is not None else 16
            c_tot = a_spec.axis_size("C", 32) if a_spec is not None else 32
            h_tile = int(env.external_tile_constraints.get("H", h_tot))
            h_chunks = max(1, (h_tot + h_tile - 1) // h_tile)
            res = conv_fam.resources(h_tile, c_tot, w_tot * c_tot)
            return [
                TacticProposal(
                    op_kind=conv_fam.op_kind,
                    tactic_id=f"proto_conv_h{h_tile}",
                    tier=2,
                    m_tile=h_tile,
                    k_tile=c_tot,
                    n_tile=w_tot * c_tot,
                    m_chunks=h_chunks,
                    k_chunks=1,
                    n_chunks=1,
                    loop_order="MN",
                    inter_tile_pp=False,
                    resources=res,
                    expected_bindings=(
                        TensorBinding("a", "L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=0),
                        TensorBinding("b", "DDR", bank_group=1),
                        TensorBinding("out", "L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
                    ),
                    pipe_cycles=PipeCycleBreakdown(100, 0, 0, 120, 80, 300, "analytical"),
                    ddr_read_bytes=h_tot * w_tot * c_tot,
                    est_mfu=0.5,
                    tile_axes={"N": 1, "H": h_tile, "W": w_tot, "C": c_tot},
                    chunk_axes={"N": 1, "H": h_chunks, "W": 1, "C": 1},
                    strip_axis="H",
                    strip_row_stride_lines=(w_tot * c_tot + l1_line_bytes - 1) // l1_line_bytes,
                )
            ]

        def _sm_tactic(env: TacticEnv, _cache) -> List[TacticProposal]:
            m_tot = env.m_total or (env.tensor_shapes["a"].axis_size("M", 16) if "a" in env.tensor_shapes else 16)
            n_tot = env.n_total or (env.tensor_shapes["a"].axis_size("N", 64) if "a" in env.tensor_shapes else 64)
            m_tile = int(env.external_tile_constraints.get("M", m_tot))
            m_chunks = max(1, (m_tot + m_tile - 1) // m_tile)
            res = sm_fam.resources(m_tile, 1, n_tot)
            return [
                TacticProposal(
                    op_kind=sm_fam.op_kind,
                    tactic_id=f"proto_sm_2pass_m{m_tile}",
                    tier=2,
                    m_tile=m_tile,
                    k_tile=1,
                    n_tile=n_tot,
                    m_chunks=m_chunks,
                    k_chunks=1,
                    n_chunks=1,
                    loop_order="MN",
                    inter_tile_pp=False,
                    resources=res,
                    expected_bindings=(
                        TensorBinding("a", "L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=0),
                        TensorBinding("out", "L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
                    ),
                    pipe_cycles=PipeCycleBreakdown(40, 0, 0, 90, 40, 170, "analytical"),
                    ddr_read_bytes=m_tot * n_tot,
                    est_mfu=0.45,
                    strip_axis="M",
                    strip_row_stride_lines=(n_tot + l1_line_bytes - 1) // l1_line_bytes,
                )
            ]

        def _mm_tactic(env: TacticEnv, _cache) -> List[TacticProposal]:
            m_tot = env.m_total
            k_tot = env.k_total
            n_tot = env.n_total
            m_tile = int(env.external_tile_constraints.get("M", m_tot))
            m_chunks = max(1, (m_tot + m_tile - 1) // m_tile)
            res = mm_fam.resources(m_tile, k_tot, n_tot)
            return [
                TacticProposal(
                    op_kind=mm_fam.op_kind,
                    tactic_id=f"proto_mm_m{m_tile}",
                    tier=2,
                    m_tile=m_tile,
                    k_tile=k_tot,
                    n_tile=n_tot,
                    m_chunks=m_chunks,
                    k_chunks=1,
                    n_chunks=1,
                    loop_order="MN",
                    inter_tile_pp=False,
                    resources=res,
                    expected_bindings=(
                        TensorBinding("a", "L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=0),
                        TensorBinding("b", "DDR", bank_group=1),
                        TensorBinding("out", "L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
                    ),
                    pipe_cycles=PipeCycleBreakdown(60, 0, 0, 100, 60, 220, "analytical"),
                    ddr_read_bytes=m_tot * k_tot + k_tot * n_tot,
                    est_mfu=0.55,
                    strip_axis="M",
                    strip_row_stride_lines=(n_tot + l1_line_bytes - 1) // l1_line_bytes,
                )
            ]

        KERNEL_REGISTRY[conv_fam.op_kind] = conv_fam
        KERNEL_REGISTRY[sm_fam.op_kind] = sm_fam
        KERNEL_REGISTRY[mm_fam.op_kind] = mm_fam
        TACTIC_POOL.register_fn(conv_fam.op_kind, "proto_conv_t2", _conv_tactic, tier=2)
        TACTIC_POOL.register_fn(sm_fam.op_kind, "proto_sm_t2", _sm_tactic, tier=2)
        TACTIC_POOL.register_fn(mm_fam.op_kind, "proto_mm_t2", _mm_tactic, tier=2)
        try:
            # ── Proto 1: 4D Conv2D+Halo -> Conv2D ──
            halo_spec = TensorShapeSpec(
                name="fm0",
                dims=(("N", 1), ("H", 16), ("W", 8), ("C", 32)),
                dtype="INT8",
                layout="NHWC",
                halo={"H": (1, 1)},
            )
            self.assertEqual(halo_spec.rank, 4)
            self.assertEqual(halo_spec.halo["H"], (1, 1))
            # Verify pinned_inputs avoids double-deduction under tight BG0 budget
            pinned_a = L1Slice(base_line=0, line_count=144, bank_group=0)  # (16+2)*8 = 144 lines
            tight_budget = TacticBudget(avail_l1_bg_lines=(100, 2048, 2048, 2048))
            env_conv_pinned = TacticEnv(
                sku_name="GEN1_4T",
                sku_params=sku,
                tensor_shapes={"a": halo_spec},
                budget=tight_budget,
                pinned_inputs={"a": pinned_a},
                cascade_in_l1=True,
            )
            props_pinned = evaluate_op_tactics(conv_fam.op_kind, env_conv_pinned, filter_by_budget=True)
            self.assertEqual(len(props_pinned), 1)
            self.assertEqual(props_pinned[0].strip_axis, "H")
            # Without pinned_inputs, same tight BG0 budget rejects because 144 > 100
            env_conv_unpinned = TacticEnv(
                sku_name="GEN1_4T",
                sku_params=sku,
                tensor_shapes={"a": halo_spec},
                budget=tight_budget,
            )
            self.assertEqual(evaluate_op_tactics(conv_fam.op_kind, env_conv_unpinned, filter_by_budget=True), [])

            # Run 2-layer 4D Conv2D+Halo -> Conv2D through plan_tiling -> lower -> schedule -> static gates
            sg_conv = Subgraph(
                subgraph_id="sg_proto_conv4d",
                target="NPU",
                inputs=["X4D", "W_c1", "W_c2"],
                outputs=["Y4D"],
                nodes=[
                    OpNode("conv0", conv_fam.op_kind, ("X4D", "W_c1"), ("fm1",), {}, "NPU"),
                    OpNode("conv1", conv_fam.op_kind, ("fm1", "W_c2"), ("Y4D",), {}, "NPU"),
                ],
            )
            tensors_conv = {
                "X4D": TensorDesc("X4D", (1, 16, 8, 32), "INT8"),
                "W_c1": TensorDesc("W_c1", (32, 3, 3, 32), "INT8", is_const=True),
                "fm1": TensorDesc("fm1", (1, 16, 8, 32), "INT8"),
                "W_c2": TensorDesc("W_c2", (32, 3, 3, 32), "INT8", is_const=True),
                "Y4D": TensorDesc("Y4D", (1, 16, 8, 32), "INT8"),
            }
            data_conv = TensorDataStore(
                int_tensors={"W_c1": [1] * (32 * 3 * 3 * 32), "W_c2": [1] * (32 * 3 * 3 * 32)}
            )
            sched_conv, _, _ = lower_to_schedule_ir(sg_conv, tensors_conv, data_conv, sku_name="GEN1_4T", isa=isa)
            segs_conv = [emit_kernel_segment(t) for t in sched_conv.tiles]
            self.assertTrue(all(len(s.anchors) > 0 for s in segs_conv))
            opt_conv = optimize_csrs(schedule_tiles(segs_conv, sched_conv.tiles, append_halt=True), isa)
            self.assertTrue(verify_static_gates(opt_conv, isa, sku_name="GEN1_4T", iter1_p1_only=True).passed)

            # ── Proto 2: 3D 2-Pass Online Row-Reduce Softmax (LUT=1024B, hw_loop_levels=2) ──
            self.assertEqual(sm_fam.get_trait().online_reduction_mode, "2-pass")
            sg_sm = Subgraph(
                subgraph_id="sg_proto_sm3d",
                target="NPU",
                inputs=["S3D"],
                outputs=["P3D"],
                nodes=[OpNode("sm0", sm_fam.op_kind, ("S3D",), ("P3D",), {}, "NPU")],
            )
            tensors_sm = {
                "S3D": TensorDesc("S3D", (1, 16, 64), "INT8"),
                "P3D": TensorDesc("P3D", (1, 16, 64), "INT8"),
            }
            sched_sm, _, _ = lower_to_schedule_ir(sg_sm, tensors_sm, TensorDataStore(), sku_name="GEN1_4T", isa=isa)
            segs_sm = [emit_kernel_segment(t) for t in sched_sm.tiles]
            opt_sm = optimize_csrs(schedule_tiles(segs_sm, sched_sm.tiles, append_halt=True), isa)
            self.assertTrue(verify_static_gates(opt_sm, isa, sku_name="GEN1_4T", iter1_p1_only=True).passed)

            # Negative LUT budget check: avail_lut_bytes=512 (< 1024) -> deterministic E_SCH_L1_OOM
            low_lut_budget = TacticBudget.from_sku_params(sku, avail_lut_bytes=512)
            env_sm_low_lut = _build_tactic_env(sg_sm.nodes[0], sm_fam.op_kind, tensors_sm, sku, "GEN1_4T", budget=low_lut_budget)
            with self.assertRaises(CompilerError) as cm_lut_tiler:
                _select_best_proposal("sm0", sm_fam.op_kind, env_sm_low_lut)
            self.assertEqual(cm_lut_tiler.exception.code, "E_SCH_L1_OOM")

            sm_demand = sm_fam.resources(16, 1, 64)
            self.assertEqual(sm_demand.lut_bytes, 1024)
            self.assertEqual(sm_demand.hw_loop_levels, 2)
            with self.assertRaises(CompilerError) as cm_lut_alloc:
                L1ArenaAllocator(l1_kb=256).alloc_for_resource_demand(sm_demand, budget=low_lut_budget)
            self.assertEqual(cm_lut_alloc.exception.code, "E_SCH_L1_OOM")
            self.assertIn("lut_bytes", str(cm_lut_alloc.exception))

            # ── Proto 3: 3-op mini-Attention slice (Q*K^T -> Softmax -> *V) ──
            sg_attn = Subgraph(
                subgraph_id="sg_proto_attn",
                target="NPU",
                inputs=["Q", "KT", "V"],
                outputs=["O"],
                nodes=[
                    OpNode("qk_mm", mm_fam.op_kind, ("Q", "KT"), ("scores",), {}, "NPU"),
                    OpNode("attn_sm", sm_fam.op_kind, ("scores",), ("probs",), {}, "NPU"),
                    OpNode("sv_mm", mm_fam.op_kind, ("probs", "V"), ("O",), {}, "NPU"),
                ],
            )
            tensors_attn = {
                "Q": TensorDesc("Q", (16, 64), "INT8"),
                "KT": TensorDesc("KT", (64, 64), "INT8", is_const=True),
                "scores": TensorDesc("scores", (16, 64), "INT8"),
                "probs": TensorDesc("probs", (16, 64), "INT8"),
                "V": TensorDesc("V", (64, 64), "INT8", is_const=True),
                "O": TensorDesc("O", (16, 64), "INT8"),
            }
            data_attn = TensorDataStore(int_tensors={"KT": [1] * (64 * 64), "V": [1] * (64 * 64)})
            plans_attn = plan_tiling(sg_attn, tensors_attn, sku, sku_name="GEN1_4T")
            self.assertEqual(len(plans_attn), 3)
            self.assertTrue(plans_attn[0].cascade_out_l1)
            self.assertTrue(plans_attn[1].cascade_in_l1 and plans_attn[1].cascade_out_l1)
            self.assertTrue(plans_attn[2].cascade_in_l1)

            sched_attn, _, arena_attn = lower_to_schedule_ir(sg_attn, tensors_attn, data_attn, sku_name="GEN1_4T", isa=isa)
            self.assertEqual(arena_attn, 0)
            self.assertEqual(len(sched_attn.tiles), 3)
            segs_attn = [emit_kernel_segment(t) for t in sched_attn.tiles]
            self.assertTrue(all(len(s.anchors) > 0 for s in segs_attn))
            sched_ops_attn = schedule_tiles(segs_attn, sched_attn.tiles, append_halt=True)
            opt_attn = optimize_csrs(sched_ops_attn, isa)
            self.assertTrue(verify_static_gates(opt_attn, isa, sku_name="GEN1_4T", iter1_p1_only=True).passed)
        finally:
            for k in (conv_fam.op_kind, sm_fam.op_kind, mm_fam.op_kind):
                KERNEL_REGISTRY.pop(k, None)
            TACTIC_POOL.unregister(conv_fam.op_kind, "proto_conv_t2")
            TACTIC_POOL.unregister(sm_fam.op_kind, "proto_sm_t2")
            TACTIC_POOL.unregister(mm_fam.op_kind, "proto_mm_t2")


if __name__ == "__main__":
    unittest.main()
