#!/usr/bin/env python3
# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §2.3, §3.1, §3.2.2, §3.2.3, §3.3, §6.2.1, §6.3
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/npub_format.py
"""4.3 Compiler QA: Graph Fusion, INT8 Quant, Non-Aligned Tail, Multi-Tile Arena & Partitioner Anti-Cycle."""
from __future__ import annotations

import pathlib
import random
import sys
import unittest
from typing import Any, Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph, TensorDesc
from verif.compiler_qa.graph_interpreter import eval_graph_ir_fp64
from verif.kernel_qa.fp64_golden import cosine_similarity_fp64, ref_gemm_int8_fp64, ref_gemm_real_fp64


def _compile_and_verify_mlp_on_pv(
    m: int,
    di: int,
    dh: int,
    do: int,
    res_en: bool,
    post_relu: bool,
    seed: int,
) -> Dict[str, Any]:
    """Compile real .onnx -> .npub and verify PVModel == eval_graph_int8 == independent FP64."""
    from sw.compiler.backend.codegen import compile_onnx_to_npub
    from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx
    from sw.compiler.ir.npub_format import unpack_npub
    from sw.compiler.midend.graph_interpreter import eval_graph_int8
    from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

    rng = random.Random(seed)
    w1 = [rng.uniform(-0.15, 0.15) for _ in range(di * dh)]
    b1 = [rng.uniform(-0.05, 0.05) for _ in range(dh)]
    w2 = [rng.uniform(-0.15, 0.15) for _ in range(dh * do)]
    b2 = [rng.uniform(-0.05, 0.05) for _ in range(do)]
    x_f = [rng.uniform(-1.0, 1.0) for _ in range(m * di)]

    onnx_blob = build_mlp_2layer_onnx(
        m, di, dh, do, w1, b1, w2, b2, residual=res_en, post_res_relu=post_relu
    )
    npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])
    hdr, cmd, wgt, const = unpack_npub(npub_blob)
    assert hdr.isa_major == 1 and len(cmd) > 0 and len(wgt) > 0

    sx = art.graph_ir.tensors["X"].quant.scale[0]
    zx = art.graph_ir.tensors["X"].quant.zero_point[0]
    sy = art.graph_ir.tensors["Y"].quant.scale[0]
    zy = art.graph_ir.tensors["Y"].quant.zero_point[0]
    x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
    y_ref_i8 = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]

    base = 0x0001_0000_0000
    cmd_p, bw, ba, binp, bout, bconst = (
        base,
        base + 0x10_0000,
        base + 0x20_0000,
        base + 0x40_0000,
        base + 0x50_0000,
        base + 0x60_0000,
    )
    mem = PvMemoryModel()
    mem.write_bytes(cmd_p, cmd)
    mem.write_bytes(bw, wgt)
    mem.write_bytes(ba, bytes(max(64, art.arena_size)))
    mem.write_bytes(binp, bytes(v & 0xFF for v in x_q))
    mem.write_bytes(bout, bytes([0xDE] * (m * do + 64)))
    if const:
        mem.write_bytes(bconst, const)
    pv = PVModel()
    r = pv.run_job(mem, cmd_p, len(cmd), [bw, ba, 0, 0, binp, bout, bconst, 0])
    assert r.status == NPU_OK, f"PV failed status={r.status} irq={r.irq_status:#x}"
    got_bytes = mem.read_bytes(bout, m * do)
    assert got_bytes == bytes(v & 0xFF for v in y_ref_i8), "PV != eval_graph_int8"
    assert mem.read_bytes(bout + m * do, 64) == bytes([0xDE] * 64), "Output guard tail overwritten"

    x_mat = [x_f[i * di : (i + 1) * di] for i in range(m)]
    w1_mat = [w1[k * dh : (k + 1) * dh] for k in range(di)]
    w2_mat = [w2[k * do : (k + 1) * do] for k in range(dh)]
    h_fp64 = ref_gemm_real_fp64(x_mat, w1_mat, b1, act_type="RELU")
    y_fp64_mat = ref_gemm_real_fp64(h_fp64, w2_mat, b2, act_type="NONE")
    if res_en:
        y_fp64_mat = [[y_fp64_mat[i][j] + x_mat[i][j] for j in range(do)] for i in range(m)]
    if post_relu:
        y_fp64_mat = [[max(0.0, v) for v in row] for row in y_fp64_mat]
    y_fp64 = [v for row in y_fp64_mat for v in row]
    y_deq = [((b - 256 if b >= 128 else b) - zy) * sy for b in got_bytes]
    cos = cosine_similarity_fp64(y_fp64, y_deq)

    return {
        "arena_size": art.arena_size,
        "num_tiles": len(art.schedule_ir.tiles),
        "a_in_l1": [bool(t.extra.get("a_in_l1", False)) for t in art.schedule_ir.tiles],
        "k_chunks": [t.k_chunks for t in art.schedule_ir.tiles],
        "fp64_cosine": cos,
        "npub_bytes": npub_blob,
    }


def _assert_subgraph_dag_acyclic_and_topo(part_graph: GraphIR) -> None:
    """Independently verify that partitioned subgraphs form a strict topological DAG with 0 cycles."""
    sg_prod: Dict[str, int] = {}
    for idx, sg in enumerate(part_graph.subgraphs):
        for node in sg.nodes:
            for out in node.outputs:
                sg_prod[out] = idx
    for idx, sg in enumerate(part_graph.subgraphs):
        for inp in sg.inputs:
            if inp in sg_prod:
                prod_idx = sg_prod[inp]
                if prod_idx >= idx:
                    raise AssertionError(
                        f"Topological/cycle violation: subgraph {idx} ({sg.subgraph_id}) consumes "
                        f"{inp!r} from subgraph {prod_idx} ({part_graph.subgraphs[prod_idx].subgraph_id})"
                    )


class TestFusionAndQuantGates(unittest.TestCase):
    def test_tc_npusw_ir_02_fusion_equivalence_fp64(self) -> None:
        """TC-NPUSW-IR-02: Unfused Linear->Add(Bias)->Relu->Linear->Add(Bias)->Add(Res) == Fused."""
        rng = random.Random(2026)
        m, d = 16, 32
        w1 = [rng.uniform(-0.3, 0.3) for _ in range(d * d)]
        b1 = [rng.uniform(-0.1, 0.1) for _ in range(d)]
        w2 = [rng.uniform(-0.3, 0.3) for _ in range(d * d)]
        b2 = [rng.uniform(-0.1, 0.1) for _ in range(d)]
        consts = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}

        tensors = {
            "x": TensorDesc("x", (m, d), "FP32"),
            "w1": TensorDesc("w1", (d, d), "FP32", is_const=True),
            "b1": TensorDesc("b1", (d,), "FP32", is_const=True),
            "mm1": TensorDesc("mm1", (m, d), "FP32"),
            "bi1": TensorDesc("bi1", (m, d), "FP32"),
            "h": TensorDesc("h", (m, d), "FP32"),
            "w2": TensorDesc("w2", (d, d), "FP32", is_const=True),
            "b2": TensorDesc("b2", (d,), "FP32", is_const=True),
            "mm2": TensorDesc("mm2", (m, d), "FP32"),
            "bi2": TensorDesc("bi2", (m, d), "FP32"),
            "y": TensorDesc("y", (m, d), "FP32"),
        }
        unfused = GraphIR(
            "mlp_unfused",
            tensors,
            [
                Subgraph(
                    "sg0",
                    "NPU",
                    ["x"],
                    ["y"],
                    [
                        OpNode("mm1", "MatMul", ("x", "w1"), ("mm1",)),
                        OpNode("add_b1", "Add", ("mm1", "b1"), ("bi1",)),
                        OpNode("relu1", "Relu", ("bi1",), ("h",)),
                        OpNode("mm2", "MatMul", ("h", "w2"), ("mm2",)),
                        OpNode("add_b2", "Add", ("mm2", "b2"), ("bi2",)),
                        OpNode("add_res", "Add", ("bi2", "x"), ("y",)),
                    ],
                )
            ],
        )
        fused = GraphIR(
            "mlp_fused",
            tensors,
            [
                Subgraph(
                    "sg0",
                    "NPU",
                    ["x"],
                    ["y"],
                    [
                        OpNode("fc1", "FusedLinear", ("x", "w1", "b1"), ("h",), {"act_type": "RELU"}),
                        OpNode("fc2", "FusedLinear", ("h", "w2", "b2", "x"), ("y",), {"act_type": "NONE"}),
                    ],
                )
            ],
        )
        unfused.validate()
        fused.validate()

        for _ in range(16):
            x = [rng.uniform(-1.0, 1.0) for _ in range(m * d)]
            y_unfused = eval_graph_ir_fp64(unfused, {"x": x}, consts)["y"]
            y_fused = eval_graph_ir_fp64(fused, {"x": x}, consts)["y"]
            cos = cosine_similarity_fp64(y_unfused, y_fused)
            max_err = max(abs(a - b) for a, b in zip(y_unfused, y_fused))
            self.assertGreater(cos, 0.99999)
            self.assertLess(max_err, 1e-12)

    def test_tc_npusw_q_01_int8_mlp_top1_drop_under_1pct(self) -> None:
        """TC-NPUSW-Q-01: 2-Layer INT8 MLP linearly separable 16-class Top-1 drop < 1.0% vs FP64."""
        rng = random.Random(12345)
        d_in, d_hid, d_out = 32, 32, 16
        w1 = [
            [0.6 if (j == i) else rng.gauss(0.0, 0.08) for j in range(d_hid)]
            for i in range(d_in)
        ]
        b1 = [0.05 for _ in range(d_hid)]
        w2 = [
            [0.7 if (i % d_out == j) else rng.gauss(0.0, 0.06) for j in range(d_out)]
            for i in range(d_hid)
        ]
        b2 = [rng.uniform(-0.02, 0.02) for _ in range(d_out)]

        n_samples = 256
        xs = []
        for idx in range(n_samples):
            cls = idx % d_out
            vec = [rng.uniform(-0.25, 0.25) for _ in range(d_in)]
            vec[cls] += 0.75
            vec[cls + d_out] += 0.75
            xs.append(vec)
        h_f = ref_gemm_real_fp64(xs, w1, b1, act_type="RELU")
        y_f = ref_gemm_real_fp64(h_f, w2, b2, act_type="NONE")
        labels = [max(range(d_out), key=lambda j: row[j]) for row in y_f]

        sx = 1.0 / 127.0
        sw1 = max(abs(v) for row in w1 for v in row) / 127.0
        sh = max(abs(v) for row in h_f for v in row) / 127.0
        sw2 = max(abs(v) for row in w2 for v in row) / 127.0
        sy = max(abs(v) for row in y_f for v in row) / 127.0

        x_q = [[max(-127, min(127, round(v / sx))) for v in row] for row in xs]
        w1_q = [[max(-127, min(127, round(v / sw1))) for v in row] for row in w1]
        b1_q = [round(v / (sx * sw1)) for v in b1]
        w2_q = [[max(-127, min(127, round(v / sw2))) for v in row] for row in w2]
        b2_q = [round(v / (sh * sw2)) for v in b2]

        s1_u16 = max(1, min(65535, round(((sx * sw1) / sh) * (1 << 16))))
        s2_u16 = max(1, min(65535, round(((sh * sw2) / sy) * (1 << 16))))

        h_q = ref_gemm_int8_fp64(x_q, w1_q, b1_q, [s1_u16], 16, [0], "RNE", "RELU")
        y_q = ref_gemm_int8_fp64(h_q, w2_q, b2_q, [s2_u16], 16, [0], "RNE", "NONE")

        correct = sum(
            1 for i in range(n_samples) if max(range(d_out), key=lambda j: y_q[i][j]) == labels[i]
        )
        acc_drop_pct = (1.0 - correct / n_samples) * 100.0
        cos = cosine_similarity_fp64(
            [v for row in y_f for v in row],
            [float(v) * sy for row in y_q for v in row],
        )
        self.assertLess(acc_drop_pct, 1.0, msg=f"Top-1 drop {acc_drop_pct:.2f}% >= 1.0%")
        self.assertGreaterEqual(cos, 0.99, msg=f"Quantized MLP cosine {cos:.5f} < 0.99")

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "codegen.py").exists(),
        "Wave 2A blind-test isolation: full sw/compiler/ pipeline merges in Wave 2B",
    )
    def test_tc_npusw_full_compiler_onnx_to_npub_gate(self) -> None:
        """Wave 2B full compiler gate: real .onnx -> .npub -> PVModel == eval_graph_int8 & FP64 cosine >= 0.99."""
        shapes = [
            ("aligned_16x64x64_res", 16, 64, 64, 64, True, False),
            ("tail_13x48x48_res", 13, 48, 32, 48, True, False),
            ("unaligned_13x37x37_post_res_relu", 13, 37, 45, 37, True, True),
            ("unaligned_13x37x53_no_res", 13, 37, 45, 53, False, False),
        ]
        for label, m, di, dh, do, res_en, post_relu in shapes:
            with self.subTest(shape=label):
                info = _compile_and_verify_mlp_on_pv(m, di, dh, do, res_en, post_relu, seed=42 + m + di)
                self.assertGreaterEqual(info["fp64_cosine"], 0.99, msg=f"{label}: cosine {info['fp64_cosine']:.5f}")

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "codegen.py").exists(),
        "Requires full sw/compiler/ pipeline",
    )
    def test_unaligned_tail_mlp_shapes_end_to_end(self) -> None:
        """4.3 Non-16-aligned tail MLP suite (M=1/7/13, odd hidden/output dims) -> PV == INT8 ref == FP64."""
        tail_shapes = [
            ("tiny_tail_1x13x11x5", 1, 13, 11, 5, False, False),
            ("odd_tail_7x19x23x17", 7, 19, 23, 17, False, False),
            ("odd_tail_7x19x23x19_res", 7, 19, 23, 19, True, False),
            ("odd_tail_13x29x35x29_res_relu", 13, 29, 35, 29, True, True),
        ]
        for label, m, di, dh, do, res_en, post_relu in tail_shapes:
            with self.subTest(shape=label):
                info = _compile_and_verify_mlp_on_pv(m, di, dh, do, res_en, post_relu, seed=100 + m * 7 + dh)
                self.assertGreaterEqual(info["fp64_cosine"], 0.985, msg=f"{label}: cosine {info['fp64_cosine']:.5f}")

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "codegen.py").exists(),
        "Requires full sw/compiler/ pipeline",
    )
    def test_multitile_cascading_arena_zero_and_arena_nonzero_paths(self) -> None:
        """4.3 Multi-Tile Cascading: explicitly verify BOTH arena_size==0 (L1 cascade) AND arena_size>0 (DDR spill)."""
        # Path A: arena_size == 0 (Layer 1 -> Layer 2 stays pinned in L1, a_in_l1=True)
        for label, m, di, dh, do, res_en in [
            ("l1_cascade_16x64x64x64_res", 16, 64, 64, 64, True),
            ("l1_cascade_32x128x128x128_res", 32, 128, 128, 128, True),
        ]:
            with self.subTest(path="arena_zero", shape=label):
                info = _compile_and_verify_mlp_on_pv(m, di, dh, do, res_en, False, seed=301 + m)
                self.assertEqual(info["arena_size"], 0, msg=f"{label}: expected L1 cascade arena_size==0")
                self.assertTrue(any(info["a_in_l1"]), msg=f"{label}: expected a_in_l1=True on cascaded consumer")
                self.assertGreaterEqual(info["fp64_cosine"], 0.99)

        # Path B: arena_size > 0 (Multi-Tile spill to EXT_BASE_1 DDR Activation Arena, incl. k_chunks>1 & tail)
        for label, m, di, dh, do, res_en in [
            ("ddr_arena_48x64x128x64_nores", 48, 64, 128, 64, False),
            ("ddr_arena_32x64x320x64_kc3", 32, 64, 320, 64, False),
            ("ddr_arena_64x128x256x128_res", 64, 128, 256, 128, True),
            ("ddr_arena_tail_49x37x135x53", 49, 37, 135, 53, False),
        ]:
            with self.subTest(path="arena_nonzero", shape=label):
                info = _compile_and_verify_mlp_on_pv(m, di, dh, do, res_en, False, seed=501 + m + dh)
                self.assertGreater(info["arena_size"], 0, msg=f"{label}: expected DDR spill arena_size > 0")
                self.assertGreater(info["num_tiles"], 2, msg=f"{label}: expected multi-tile schedule")
                self.assertGreaterEqual(info["fp64_cosine"], 0.99)

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "frontend" / "partitioner.py").exists(),
        "Requires sw/compiler/frontend/partitioner.py",
    )
    def test_partitioner_cross_cpu_split_anti_cycle_topologies(self) -> None:
        """4.3 Partitioner Anti-Cycle: verify CPU sandwich, CPU-bridge diamond, pure-NPU fork-join, & double sandwich."""
        from sw.compiler.frontend.partitioner import CapabilityTable, partition_graph_acyclic
        from sw.compiler.isa_spec import IsaSpec

        cap = CapabilityTable(IsaSpec.load_default())

        # Topology 1: Linear CPU sandwich (NPU -> CPU Softmax -> NPU) must NOT merge NPU nodes into cycle
        t1 = {
            "x": TensorDesc("x", (16, 16), "FP32"),
            "w1": TensorDesc("w1", (16, 16), "FP32", is_const=True),
            "w2": TensorDesc("w2", (16, 16), "FP32", is_const=True),
            "h1": TensorDesc("h1", (16, 16), "FP32"),
            "h2": TensorDesc("h2", (16, 16), "FP32"),
            "y": TensorDesc("y", (16, 16), "FP32"),
        }
        g1 = GraphIR(
            "cpu_sandwich",
            t1,
            [
                Subgraph(
                    "all", "NPU", ["x"], ["y"],
                    [
                        OpNode("lin1", "Linear", ("x", "w1"), ("h1",)),
                        OpNode("sm", "Softmax", ("h1",), ("h2",)),
                        OpNode("lin2", "Linear", ("h2", "w2"), ("y",)),
                    ],
                )
            ],
        )
        p1 = partition_graph_acyclic(g1, cap)
        _assert_subgraph_dag_acyclic_and_topo(p1)
        self.assertEqual([sg.target for sg in p1.subgraphs], ["NPU", "CPU", "NPU"])

        # Topology 2: Diamond with CPU branch + NPU bypass (NPU_src -> [CPU_mid -> NPU_join, NPU_bypass -> NPU_join])
        t2 = {
            k: TensorDesc(k, (16, 16), "FP32", is_const=(k.startswith("w")))
            for k in ("x", "w1", "w2", "s0", "c_mid", "b_npu", "y")
        }
        g2 = GraphIR(
            "cpu_diamond_bridge",
            t2,
            [
                Subgraph(
                    "all", "NPU", ["x"], ["y"],
                    [
                        OpNode("src", "Linear", ("x", "w1"), ("s0",)),
                        OpNode("cpu_mid", "Softmax", ("s0",), ("c_mid",)),
                        OpNode("npu_byp", "Relu", ("s0",), ("b_npu",)),
                        OpNode("join", "ResidualAdd", ("c_mid", "b_npu"), ("y",)),
                    ],
                )
            ],
        )
        p2 = partition_graph_acyclic(g2, cap)
        _assert_subgraph_dag_acyclic_and_topo(p2)
        self.assertIn("CPU", [sg.target for sg in p2.subgraphs])
        # src and join CANNOT be in the same subgraph because src -> cpu_mid -> join!
        node_to_sg = {n.name: sg.subgraph_id for sg in p2.subgraphs for n in sg.nodes}
        self.assertNotEqual(node_to_sg["src"], node_to_sg["join"])

        # Topology 3: Pure-NPU Fork-Join diamond must coalesce into 1 single NPU subgraph
        t3 = {k: TensorDesc(k, (16, 16), "FP32") for k in ("x", "s0", "b1", "b2", "y")}
        g3 = GraphIR(
            "npu_fork_join",
            t3,
            [
                Subgraph(
                    "all", "NPU", ["x"], ["y"],
                    [
                        OpNode("src", "Relu", ("x",), ("s0",)),
                        OpNode("br1", "Relu", ("s0",), ("b1",)),
                        OpNode("br2", "Relu", ("s0",), ("b2",)),
                        OpNode("join", "ResidualAdd", ("b1", "b2"), ("y",)),
                    ],
                )
            ],
        )
        p3 = partition_graph_acyclic(g3, cap)
        _assert_subgraph_dag_acyclic_and_topo(p3)
        self.assertEqual([sg.target for sg in p3.subgraphs], ["NPU"])
        self.assertEqual(len(p3.subgraphs[0].nodes), 4)

        # Topology 4: Double CPU sandwich (NPU -> CPU -> NPU -> CPU -> NPU) -> 5 acyclic subgraphs
        t4 = {k: TensorDesc(k, (16, 16), "FP32") for k in ("x", "t1", "t2", "t3", "t4", "y")}
        g4 = GraphIR(
            "double_cpu_sandwich",
            t4,
            [
                Subgraph(
                    "all", "NPU", ["x"], ["y"],
                    [
                        OpNode("n1", "Relu", ("x",), ("t1",)),
                        OpNode("c1", "LayerNorm", ("t1",), ("t2",)),
                        OpNode("n2", "Relu", ("t2",), ("t3",)),
                        OpNode("c2", "Softmax", ("t3",), ("t4",)),
                        OpNode("n3", "Relu", ("t4",), ("y",)),
                    ],
                )
            ],
        )
        p4 = partition_graph_acyclic(g4, cap)
        _assert_subgraph_dag_acyclic_and_topo(p4)
        self.assertEqual([sg.target for sg in p4.subgraphs], ["NPU", "CPU", "NPU", "CPU", "NPU"])

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "codegen.py").exists(),
        "Requires full sw/compiler/ pipeline",
    )
    def test_tc_cmp_eco_05_asymmetric_act_zp_vs_relu_zp_tail_pad_and_nonzero_tail_weight(self) -> None:
        """TC-CMP-ECO-05: SW-ECO-03 asymmetric act_zp != relu_zp 3-layer penetration (OpNode/TileSpec/pad_val/L1 bytes)
        and non-zero tail-weight masking break (K=10->16, act_zp=-20 (0xEC), sum(W_tail)=+18, +360 bias exposure)."""
        from fractions import Fraction
        import struct
        from sw.compiler.backend.codegen import assemble_ops, compile_onnx_to_npub, disassemble_u64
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
        from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
        from sw.compiler.ir.npub_format import unpack_npub
        from sw.compiler.isa_spec import IsaSpec
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from sw.compiler.midend.quantizer import QuantConfig
        from sw.kernels.base import (
            cfg_seti,
            halt_op,
            mxu_gemm,
            pack_csr_mxu_shape,
            pack_csr_tma_shape,
            pack_csr_tma_stride,
            set_event,
            tma_load_2d_lit,
            wait_event,
        )
        from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

        isa = IsaSpec.load_default()
        qcfg = QuantConfig(act_symmetric=False)

        # Part 1A: Single-layer asymmetric non-aligned tail 13x45x37 (K=45 -> K_pad=48, DDR load a_in_l1=False)
        # Positive input X in [0.0, 2.0] forces act_zp = -128 (0x80) while output Y has a distinct zp != -128.
        rng = random.Random(55)
        m, k, n = 13, 45, 37
        w_kn = [rng.uniform(-0.15, 0.15) for _ in range(k * n)]
        b_n = [rng.uniform(-0.05, 0.05) for _ in range(n)]
        w_nk = [w_kn[ki * n + ni] for ni in range(n) for ki in range(k)]
        gemm_attrs = {
            "alpha": OnnxAttribute("alpha", ATTR_FLOAT, f=1.0),
            "beta": OnnxAttribute("beta", ATTR_FLOAT, f=1.0),
            "transA": OnnxAttribute("transA", ATTR_INT, i=0),
            "transB": OnnxAttribute("transB", ATTR_INT, i=1),
        }
        onnx_1l = encode_onnx_model(
            OnnxModel(
                graph=OnnxGraph(
                    name="asym_tail_13x45x37",
                    nodes=[OnnxNode("Gemm", ["X", "W", "B"], ["Y"], name="fc", attributes=gemm_attrs)],
                    initializers=[
                        OnnxTensor("W", [n, k], ONNX_DTYPE_FLOAT, w_nk),
                        OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, b_n),
                    ],
                    inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
                    outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
                )
            )
        )
        x_f = [rng.uniform(0.0, 2.0) for _ in range(m * k)]
        npub_1l, art_1l = compile_onnx_to_npub(onnx_1l, [{"X": x_f}], quant_cfg=qcfg)

        x_zp = art_1l.graph_ir.tensors["X"].quant.zero_point[0]
        y_zp = art_1l.graph_ir.tensors["Y"].quant.zero_point[0]
        self.assertEqual(x_zp, -128)
        self.assertNotEqual(x_zp, y_zp, msg="Expected distinct act_zp vs output/relu zp")

        # Layer-1 check: OpNode.attrs["act_zp"] and TileSpec.act_zp both equal -128
        n0 = art_1l.graph_ir.subgraphs[0].nodes[0]
        t0 = art_1l.schedule_ir.tiles[0]
        self.assertEqual(n0.attrs.get("act_zp"), -128)
        self.assertEqual(t0.act_zp, -128)
        self.assertFalse(bool(t0.extra.get("a_in_l1", False)))

        # Layer-2 check: Disassembled CSR_TMA_LD_SHAPE for activation A carries pad_val == 0x80
        hdr, cmd, wgt, const = unpack_npub(npub_1l)
        a_shape_pad_vals = []
        for off in range(0, len(cmd), 8):
            w = int.from_bytes(cmd[off : off + 8], "little")
            kop = disassemble_u64(w, isa)
            if kop.mnemonic == "CFG_SETI" and kop.flags.get("csr_id") == int(CsrId.CSR_TMA_LD_SHAPE):
                rows = (kop.imm48 >> 32) & 0xFFFF
                rbytes = (kop.imm48 >> 16) & 0xFFFF
                pad_v = kop.imm48 & 0xFF
                if rows == m and rbytes == k:
                    a_shape_pad_vals.append(pad_v)
        self.assertEqual(a_shape_pad_vals, [0x80], msg="CSR_TMA_LD_SHAPE.pad_val must equal act_zp & 0xFF (0x80)")

        # Layer-3 check: Run on PVModel(>4GB), verify 0-ULP + 0xDE guard + L1 tail bytes [45..48) == 0x80
        sx = art_1l.graph_ir.tensors["X"].quant.scale[0]
        sy = art_1l.graph_ir.tensors["Y"].quant.scale[0]
        x_q = [max(-128, min(127, int(round(v / sx)) + x_zp)) for v in x_f]
        y_ref_i8 = eval_graph_int8(art_1l.graph_ir, art_1l.quant_data, {"X": x_q})["Y"]

        base = 0x0001_0000_0000
        cmd_p, bw, ba, binp, bout, bconst = (
            base,
            base + 0x10_0000,
            base + 0x20_0000,
            base + 0x40_0000,
            base + 0x50_0000,
            base + 0x60_0000,
        )
        mem = PvMemoryModel()
        mem.write_bytes(cmd_p, cmd)
        mem.write_bytes(bw, wgt)
        mem.write_bytes(ba, bytes(max(64, art_1l.arena_size)))
        mem.write_bytes(binp, bytes(v & 0xFF for v in x_q))
        mem.write_bytes(bout, bytes([0xDE] * (m * n + 64)))
        if const:
            mem.write_bytes(bconst, const)
        pv = PVModel()
        res = pv.run_job(mem, cmd_p, len(cmd), [bw, ba, 0, 0, binp, bout, bconst, 0])
        self.assertEqual(res.status, NPU_OK)
        got = mem.read_bytes(bout, m * n)
        self.assertEqual(got, bytes(v & 0xFF for v in y_ref_i8))
        self.assertEqual(mem.read_bytes(bout + m * n, 64), bytes([0xDE] * 64))

        # Inspect L1 SRAM tail bytes [45..48) directly for all 13 rows
        a_base_line = t0.l1_bufs["a"].base_line
        l1_row_stride_bytes = ((k + 31) // 32) * 32  # 64 B (2 lines) per row
        for r in range(m):
            row_start = a_base_line * 32 + r * l1_row_stride_bytes
            tail_bytes = bytes(pv.core.l1[row_start + k : row_start + 48])
            self.assertEqual(tail_bytes, bytes([0x80] * (48 - k)), msg=f"Row {r} L1 tail pad != 0x80")

        # Part 1B: 2-layer residual + Post-Res ReLU asymmetric 13x37x45x37 (Layer 2 act_zp=-128 vs residual zp=0)
        rng2 = random.Random(77)
        w1 = [rng2.uniform(-0.15, 0.15) for _ in range(37 * 45)]
        b1 = [rng2.uniform(-0.05, 0.05) for _ in range(45)]
        w2 = [rng2.uniform(-0.15, 0.15) for _ in range(45 * 37)]
        b2 = [rng2.uniform(-0.05, 0.05) for _ in range(37)]
        x2_f = [rng2.uniform(-1.0, 1.0) for _ in range(13 * 37)]
        onnx_2l = build_mlp_2layer_onnx(13, 37, 45, 37, w1, b1, w2, b2, residual=True, post_res_relu=True)
        _npub2, art2 = compile_onnx_to_npub(onnx_2l, [{"X": x2_f}], quant_cfg=qcfg)
        self.assertEqual(art2.graph_ir.tensors["X"].quant.zero_point[0], 0)
        self.assertEqual(art2.graph_ir.tensors["Y"].quant.zero_point[0], 0)
        self.assertEqual(art2.schedule_ir.tiles[1].act_zp, -128)

        # Part 2: Break Linear tail-column zero-weight masking (4.3 LLD §3.3 exact arithmetic case):
        # K=10 padded 6 cols to K_pad=16, act_zp=-20 (0xEC), sum(W_tail)=+18 (+3 on each of cols 10..15).
        # Verify pad_val=0xEC gives 0-ULP vs exact Fraction truth, whereas wrong pad_val=0 exposes +360 bias!
        k_valid, k_pad = 10, 16
        act_zp = -20
        pad_ok = act_zp & 0xFF  # 0xEC
        x_row_i8 = [act_zp + (i - 4) for i in range(k_valid)]  # [-24, -23, ..., -15]
        w_col0_i8 = [((i % 5) - 2) for i in range(k_valid)] + [3] * (k_pad - k_valid)  # sum(W_tail) == +18
        self.assertEqual(sum(w_col0_i8[k_valid:]), 18)

        # Exact Fraction reference for (X - act_zp) . W over valid K=10
        exact_dot_frac = sum(Fraction(x_row_i8[ki] - act_zp) * Fraction(w_col0_i8[ki]) for ki in range(k_valid))
        self.assertEqual(exact_dot_frac.denominator, 1)
        # Raw hardware accumulator with ideal tail padding equals sum(X_pad * W); subtracting act_zp * sum(W_all)
        # must recover exact_dot_frac with 0 bias!
        zp_comp = act_zp * sum(w_col0_i8)

        # Pack 16x16 weight tile into hardware fractal layout [kt=2, nt=1, 8, 16] (only col 0 populated)
        w_fractal = bytearray(2 * 1 * 8 * 16)
        for ki in range(k_pad):
            kt = ki // 8
            kl = ki % 8
            w_fractal[kt * 128 + kl * 16 + 0] = w_col0_i8[ki] & 0xFF

        def _run_nonzero_tail_wgt_on_pv(pad_val_byte: int) -> Tuple[int, bytes]:
            ops = [
                # Load A: 1 row x 10 bytes with pad_val_byte into L1[0x0000] (zero_pad_en=1 activates pad_val!)
                cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, k_valid, pad_val_byte)),
                cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(k_valid, 1)),
                tma_load_2d_lit(4, 0x0000, 0, zero_pad_en=1),
                # Load W: 2 rows x 128 bytes (2 k_tiles) into L1[0x0800]
                cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(2, 128, 0)),
                cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4)),
                tma_load_2d_lit(0, 0x0800, 0),
                set_event(PipeId.TMA_LD, 1 << 0),
                wait_event(PipeId.MXU, 1 << 0, consume=1),
                cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 2, DType.INT8)),
                mxu_gemm(0xC000, 0x0000, 0x0800),
                halt_op(),
            ]
            prog = assemble_ops(ops, isa, iter1_p1_only=True)
            cmd_b = prog.to_bytes()
            m_pv = PvMemoryModel()
            m_pv.write_bytes(0x1000, cmd_b)
            m_pv.write_bytes(0x2000, bytes(w_fractal))
            m_pv.write_bytes(0x4000, bytes(v & 0xFF for v in x_row_i8))
            pvm = PVModel()
            rr = pvm.run_job(m_pv, 0x1000, len(cmd_b), [0x2000, 0, 0, 0, 0x4000, 0, 0, 0])
            self.assertEqual(rr.status, NPU_OK)
            acc00 = struct.unpack_from("<i", pvm.core.acc[0], 0)[0]
            tail_l1 = bytes(pvm.core.l1[k_valid:k_pad])
            return acc00, tail_l1

        acc_ok, tail_ok = _run_nonzero_tail_wgt_on_pv(pad_ok)
        self.assertEqual(tail_ok, bytes([0xEC] * (k_pad - k_valid)))
        self.assertEqual(acc_ok - zp_comp, int(exact_dot_frac), msg="Correct pad_val=0xEC must give 0-ULP vs Fraction")

        acc_bad, tail_bad = _run_nonzero_tail_wgt_on_pv(0x00)
        self.assertEqual(tail_bad, bytes([0x00] * (k_pad - k_valid)))
        self.assertEqual(
            (acc_bad - zp_comp) - int(exact_dot_frac),
            +360,
            msg="Wrong pad_val=0x00 must expose exact +360 = (0 - (-20)) * (+18) bias",
        )


if __name__ == "__main__":
    unittest.main()
