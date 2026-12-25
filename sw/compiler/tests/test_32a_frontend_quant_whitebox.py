# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §3.3, §4.3, §5.4, §6.2.2, §6.2.5, §6.3, §8.3, §8.4, 附录 B
# Contracts: sw/compiler/ir/graph_ir.py
"""White-box unit tests for 3.2a Frontend & Quantization (onnx_proto, onnx_importer, partitioner, graph_fusion, quantizer)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import pathlib
import struct
import tempfile
import unittest
from typing import Dict, List, Tuple

from sw.compiler.backend.codegen import compile_onnx_to_npub
from sw.compiler.backend.tiler import plan_tiling
from sw.compiler.cli import main as cli_main
from sw.compiler.frontend import (
    CapabilityTable,
    OnnxAttribute,
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    TensorDataStore,
    build_mlp_2layer_onnx,
    decode_onnx_bytes,
    encode_onnx_model,
    import_onnx,
    partition_graph_acyclic,
)
from sw.compiler.frontend.onnx_proto import (
    ATTR_FLOAT,
    ATTR_FLOATS,
    ATTR_INT,
    ATTR_INTS,
    ATTR_STRING,
    ATTR_TENSOR,
    ONNX_DTYPE_FLOAT,
    ONNX_DTYPE_INT8,
    ONNX_DTYPE_INT32,
    ONNX_DTYPE_INT64,
    _encode_len_delim,
    _encode_tag,
    _encode_varint,
)
from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import ENUMS
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.compiler.midend import (
    PPU_EPILOGUE_CAPABILITIES,
    MacroFusionRegistry,
    PpuEpilogueCapability,
    QuantConfig,
    derive_fixed_point_scale,
    eval_graph_fp64,
    eval_graph_int8,
    fuse_graph,
    quantize_graph,
)
from sw.compiler.midend.graph_fusion import _fuse_subgraph
from sw.compiler.midend.graph_interpreter import shift_round_signed


def _det_vals(n: int, seed: int = 13, scale: float = 0.25) -> List[float]:
    out: List[float] = []
    x = seed
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFF_FFFF
        out.append((((x % 2001) - 1000) / 1000.0) * scale)
    return out


class Test32aOnnxProtoAndImporter(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()

    def test_onnx_proto_corrupt_wire_formats(self) -> None:
        # Empty payload
        with self.assertRaises(CompilerError) as c0:
            decode_onnx_bytes(b"")
        self.assertEqual(c0.exception.code, "E_FE_PROTO_CORRUPT")

        # Truncated varint (MSB set with no following byte)
        with self.assertRaises(CompilerError) as c1:
            decode_onnx_bytes(b"\x08\x80")
        self.assertEqual(c1.exception.code, "E_FE_PROTO_CORRUPT")

        # Varint exceeding 10 bytes
        with self.assertRaises(CompilerError) as c2:
            decode_onnx_bytes(b"\x08" + b"\x81" * 10 + b"\x01")
        self.assertEqual(c2.exception.code, "E_FE_PROTO_CORRUPT")

        # Invalid field_no == 0 (tag = 0x00)
        with self.assertRaises(CompilerError) as c3:
            decode_onnx_bytes(b"\x00\x01")
        self.assertEqual(c3.exception.code, "E_FE_PROTO_CORRUPT")

        # Unsupported wire type 3 (start group)
        with self.assertRaises(CompilerError) as c4:
            decode_onnx_bytes(_encode_tag(1, 3))
        self.assertEqual(c4.exception.code, "E_FE_PROTO_CORRUPT")

        # Truncated fixed64 / fixed32 / length-delimited
        for bad_blob in (
            _encode_tag(1, 1) + b"\x00\x01\x02",
            _encode_tag(1, 5) + b"\x00\x01",
            _encode_tag(2, 2) + _encode_varint(10) + b"abc",
        ):
            with self.assertRaises(CompilerError) as cx:
                decode_onnx_bytes(bad_blob)
            self.assertEqual(cx.exception.code, "E_FE_PROTO_CORRUPT")

        # Missing GraphProto (only ir_version field)
        with self.assertRaises(CompilerError) as c5:
            decode_onnx_bytes(_encode_tag(1, 0) + _encode_varint(8))
        self.assertEqual(c5.exception.code, "E_FE_PROTO_CORRUPT")

        # Empty GraphProto (0 nodes)
        empty_g = OnnxModel(graph=OnnxGraph(name="empty", nodes=[]))
        with self.assertRaises(CompilerError) as c6:
            decode_onnx_bytes(encode_onnx_model(empty_g))
        self.assertEqual(c6.exception.code, "E_FE_PROTO_CORRUPT")

    def test_onnx_proto_all_attribute_types_and_typed_tensors(self) -> None:
        nested_t = OnnxTensor("sub_t", [2], ONNX_DTYPE_INT32, [-7, 42])
        node = OnnxNode(
            op_type="CustomAttrOp",
            inputs=["X"],
            outputs=["Y"],
            name="attr_node",
            attributes={
                "af": OnnxAttribute("af", ATTR_FLOAT, f=1.25),
                "ai": OnnxAttribute("ai", ATTR_INT, i=-99),
                "as": OnnxAttribute("as", ATTR_STRING, s=b"hello"),
                "at": OnnxAttribute("at", ATTR_TENSOR, t=nested_t),
                "afs": OnnxAttribute("afs", ATTR_FLOATS, floats=[0.5, -2.5]),
                "ais": OnnxAttribute("ais", ATTR_INTS, ints=[-1, 0, 1024]),
            },
        )
        g = OnnxGraph(
            name="attr_g",
            nodes=[node],
            initializers=[
                OnnxTensor("ti8", [3], ONNX_DTYPE_INT8, [-128, 0, 127]),
                OnnxTensor("ti64", [2], ONNX_DTYPE_INT64, [-123456789012, 987654321098]),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [4, 8])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [4, 8])],
        )
        decoded = decode_onnx_bytes(encode_onnx_model(OnnxModel(graph=g)))
        attrs = decoded.graph.nodes[0].attributes
        self.assertAlmostEqual(attrs["af"].f, 1.25, places=6)
        self.assertEqual(attrs["ai"].i, -99)
        self.assertEqual(attrs["as"].s, b"hello")
        self.assertIsNotNone(attrs["at"].t)
        self.assertEqual(attrs["at"].t.values, [-7, 42])
        self.assertEqual(attrs["afs"].floats, [0.5, -2.5])
        self.assertEqual(attrs["ais"].ints, [-1, 0, 1024])
        self.assertEqual(decoded.graph.initializers[0].values, [-128, 0, 127])
        self.assertEqual(decoded.graph.initializers[1].values, [-123456789012, 987654321098])

    def test_onnx_proto_unaligned_raw_data_and_packed_float_data(self) -> None:
        # Build a TensorProto with packed float_data (field 4, wire_type 2) and packed dims (field 1, wt 2)
        packed_dims = _encode_varint(2) + _encode_varint(2)
        packed_floats = struct.pack("<4f", 1.0, -2.0, 3.5, 4.25)
        t_proto = (
            _encode_len_delim(1, packed_dims)
            + _encode_tag(2, 0) + _encode_varint(ONNX_DTYPE_FLOAT)
            + _encode_len_delim(4, packed_floats)
            + _encode_len_delim(8, b"W_packed")
        )
        node_proto = (
            _encode_len_delim(1, b"X")
            + _encode_len_delim(1, b"W_packed")
            + _encode_len_delim(2, b"Y")
            + _encode_len_delim(4, b"MatMul")
        )
        g_proto = _encode_len_delim(1, node_proto) + _encode_len_delim(5, t_proto)
        m_proto = _encode_tag(1, 0) + _encode_varint(8) + _encode_len_delim(7, g_proto)
        m = decode_onnx_bytes(m_proto)
        self.assertEqual(m.graph.initializers[0].dims, [2, 2])
        self.assertEqual(m.graph.initializers[0].values, [1.0, -2.0, 3.5, 4.25])

        # Unaligned raw_data for FP32 (3 bytes != multiple of 4)
        bad_t = (
            _encode_tag(1, 0) + _encode_varint(1)
            + _encode_tag(2, 0) + _encode_varint(ONNX_DTYPE_FLOAT)
            + _encode_len_delim(8, b"bad_raw")
            + _encode_len_delim(9, b"\x00\x01\x02")
        )
        bad_g = _encode_len_delim(1, node_proto) + _encode_len_delim(5, bad_t)
        bad_m = _encode_tag(1, 0) + _encode_varint(8) + _encode_len_delim(7, bad_g)
        with self.assertRaises(CompilerError) as ctx:
            decode_onnx_bytes(bad_m)
        self.assertEqual(ctx.exception.code, "E_FE_PROTO_CORRUPT")

    def test_importer_gemm_transb_0_vs_1_missing_bias_and_asymmetric_shape(self) -> None:
        # Asymmetric, unaligned shape: M=7, K=13, N=29, no Bias
        m, k, n = 7, 13, 29
        w_kn = _det_vals(k * n, seed=31)
        w_nk = [w_kn[ki * n + ni] for ni in range(n) for ki in range(k)]
        x_in = _det_vals(m * k, seed=32, scale=1.0)

        # Case A: Gemm(transB=0) with 2 inputs (missing Bias)
        g0 = OnnxGraph(
            name="gemm_tb0_nobias",
            nodes=[
                OnnxNode(
                    "Gemm",
                    ["X", "W"],
                    ["Y"],
                    name="fc",
                    attributes={"transB": OnnxAttribute("transB", ATTR_INT, i=0)},
                )
            ],
            initializers=[OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, w_kn)],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        # Case B: Gemm(transB=1) with empty string 3rd input "" (missing Bias)
        g1 = OnnxGraph(
            name="gemm_tb1_emptybias",
            nodes=[
                OnnxNode(
                    "Gemm",
                    ["X", "W_nk", ""],
                    ["Y"],
                    name="fc",
                    attributes={"transB": OnnxAttribute("transB", ATTR_INT, i=1)},
                )
            ],
            initializers=[OnnxTensor("W_nk", [n, k], ONNX_DTYPE_FLOAT, w_nk)],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )

        gir0, ds0 = import_onnx(encode_onnx_model(OnnxModel(graph=g0)))
        gir1, ds1 = import_onnx(encode_onnx_model(OnnxModel(graph=g1)))

        n0 = gir0.subgraphs[0].nodes[0]
        n1 = gir1.subgraphs[0].nodes[0]
        self.assertEqual(n0.op_type, "Linear")
        self.assertFalse(n0.attrs["bias_en"])
        self.assertEqual(len(n0.inputs), 2)
        self.assertFalse(n1.attrs["bias_en"])
        self.assertEqual(n1.inputs[1], "W_nk__kn")
        self.assertEqual(gir1.tensors["W_nk__kn"].shape, (k, n))
        # Original W_nk untouched in TensorDataStore
        self.assertEqual(gir1.tensors["W_nk"].shape, (n, k))
        self.assertEqual(gir0.tensors["Y"].shape, (m, n))
        self.assertEqual(gir1.tensors["Y"].shape, (m, n))

        # Numerical exact equivalence between transB=0 and transB=1
        y0 = eval_graph_fp64(gir0, ds0, {"X": x_in})["Y"]
        y1 = eval_graph_fp64(gir1, ds1, {"X": x_in})["Y"]
        self.assertLess(max(abs(a - b) for a, b in zip(y0, y1)), 1e-12)

    def test_importer_gemm_errors_and_unsupported_fallback(self) -> None:
        # transB=1 with non-const B -> E_FE_UNSUPPORTED_OP
        g_nonconst = OnnxGraph(
            name="gemm_dyn_b",
            nodes=[
                OnnxNode(
                    "Gemm",
                    ["X", "B_dyn"],
                    ["Y"],
                    attributes={"transB": OnnxAttribute("transB", ATTR_INT, i=1)},
                )
            ],
            inputs=[
                OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [4, 8]),
                OnnxValueInfo("B_dyn", ONNX_DTYPE_FLOAT, [16, 8]),
            ],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [4, 16])],
        )
        with self.assertRaises(CompilerError) as c1:
            import_onnx(encode_onnx_model(OnnxModel(graph=g_nonconst)))
        self.assertEqual(c1.exception.code, "E_FE_UNSUPPORTED_OP")

        # K mismatch -> E_FE_DYNAMIC_SHAPE
        g_k_bad = OnnxGraph(
            name="gemm_k_bad",
            nodes=[OnnxNode("Gemm", ["X", "W"], ["Y"])],
            initializers=[OnnxTensor("W", [12, 16], ONNX_DTYPE_FLOAT, [0.0] * (12 * 16))],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [4, 8])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [4, 16])],
        )
        with self.assertRaises(CompilerError) as c2:
            import_onnx(encode_onnx_model(OnnxModel(graph=g_k_bad)))
        self.assertEqual(c2.exception.code, "E_FE_DYNAMIC_SHAPE")

        # Non-unit alpha=2.0 -> CPU fallback GemmUnsupported WITH valid output TensorDesc & downstream Relu
        g_alpha = OnnxGraph(
            name="gemm_alpha2",
            nodes=[
                OnnxNode(
                    "Gemm",
                    ["X", "W"],
                    ["h"],
                    name="g_a2",
                    attributes={"alpha": OnnxAttribute("alpha", ATTR_FLOAT, f=2.0), "transB": OnnxAttribute("transB", ATTR_INT, i=1)},
                ),
                OnnxNode("Relu", ["h"], ["Y"], name="r_after"),
            ],
            initializers=[OnnxTensor("W", [12, 8], ONNX_DTYPE_FLOAT, [0.1] * (12 * 8))],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [5, 8])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [5, 12])],
        )
        gir_a, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g_alpha)))
        self.assertIn("h", gir_a.tensors)
        self.assertEqual(gir_a.tensors["h"].shape, (5, 12))
        self.assertEqual(gir_a.tensors["Y"].shape, (5, 12))
        part_a = partition_graph_acyclic(gir_a, CapabilityTable(self.isa))
        self.assertEqual([sg.target for sg in part_a.subgraphs], ["CPU", "NPU"])
        self.assertEqual(part_a.subgraphs[0].nodes[0].op_type, "GemmUnsupported")

    def test_importer_add_disambiguation_and_lhs_bias_mismatch(self) -> None:
        # LHS 1D const bias with valid N -> normalized to BiasAdd(data, bias)
        g_ok = OnnxGraph(
            name="lhs_bias_ok",
            nodes=[OnnxNode("Add", ["B", "X"], ["Y"], name="add_lhs")],
            initializers=[OnnxTensor("B", [1, 16], ONNX_DTYPE_FLOAT, [0.5] * 16)],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [8, 16])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [8, 16])],
        )
        gir, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g_ok)))
        node = gir.subgraphs[0].nodes[0]
        self.assertEqual(node.op_type, "BiasAdd")
        self.assertEqual(node.inputs, ("X", "B"))

        # LHS 1D const bias with mismatched N (12 != 16) -> E_FE_DYNAMIC_SHAPE
        g_bad = OnnxGraph(
            name="lhs_bias_bad",
            nodes=[OnnxNode("Add", ["B", "X"], ["Y"], name="add_lhs_bad")],
            initializers=[OnnxTensor("B", [12], ONNX_DTYPE_FLOAT, [0.5] * 12)],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [8, 16])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [8, 16])],
        )
        with self.assertRaises(CompilerError) as ctx:
            import_onnx(encode_onnx_model(OnnxModel(graph=g_bad)))
        self.assertEqual(ctx.exception.code, "E_FE_DYNAMIC_SHAPE")

    def test_importer_clip_opset6_opset11_default_dynamic_fallback_and_unfused_reject(self) -> None:
        # 1) Opset-6 Clip attributes + Linear -> fuses to Linear(act_type="CLAMP") and compiles cleanly!
        m, k, n = 16, 32, 32
        w = _det_vals(k * n, seed=41)
        g_attr_clip = OnnxGraph(
            name="lin_clip_opset6",
            nodes=[
                OnnxNode("MatMul", ["X", "W"], ["h"], name="mm"),
                OnnxNode(
                    "Clip",
                    ["h"],
                    ["Y"],
                    name="clip6",
                    attributes={
                        "min": OnnxAttribute("min", ATTR_FLOAT, f=0.0),
                        "max": OnnxAttribute("max", ATTR_FLOAT, f=6.0),
                    },
                ),
            ],
            initializers=[OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, w)],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        blob6 = encode_onnx_model(OnnxModel(graph=g_attr_clip))
        gir6, ds6 = import_onnx(blob6)
        clip_n = gir6.subgraphs[0].nodes[1]
        self.assertEqual(clip_n.attrs["clamp_min"], 0.0)
        self.assertEqual(clip_n.attrs["clamp_max"], 6.0)
        fg6, _ = fuse_graph(gir6, ds6)
        self.assertEqual(len(fg6.subgraphs[0].nodes), 1)
        self.assertEqual(fg6.subgraphs[0].nodes[0].attrs["act_type"], "CLAMP")
        _, art6 = compile_onnx_to_npub(blob6, [{"X": _det_vals(m * k, seed=42, scale=2.0)}])
        self.assertTrue(art6.gate_report.passed)

        # 2) Opset-11 Clip with const tensor inputs and omitted max ("") -> defaults max to 127.0
        g_op11 = OnnxGraph(
            name="clip_opset11",
            nodes=[OnnxNode("Clip", ["X", "cmin", ""], ["Y"], name="clip11")],
            initializers=[OnnxTensor("cmin", [1], ONNX_DTYPE_FLOAT, [-3.5])],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [16, 16])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [16, 16])],
        )
        gir11, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g_op11)))
        self.assertAlmostEqual(gir11.subgraphs[0].nodes[0].attrs["clamp_min"], -3.5)
        self.assertAlmostEqual(gir11.subgraphs[0].nodes[0].attrs["clamp_max"], 127.0)
        # Standalone unfused Clip cannot run in Iter-1 P1 (no VEC_MIN) -> tiler rejects with E_FE_UNSUPPORTED_OP
        with self.assertRaises(CompilerError) as c_unfused:
            plan_tiling(gir11.subgraphs[0], gir11.tensors, self.isa.get_sku("GEN1_4T"))
        self.assertEqual(c_unfused.exception.code, "E_FE_UNSUPPORTED_OP")

        # 3) Opset-11 Clip with runtime (non-const) min tensor -> falls back to CPU ClipDynamic
        g_dyn_clip = OnnxGraph(
            name="clip_dynamic",
            nodes=[
                OnnxNode("Relu", ["X"], ["h1"], name="r1"),
                OnnxNode("Clip", ["h1", "dyn_min"], ["Y"], name="clip_dyn"),
            ],
            inputs=[
                OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [16, 16]),
                OnnxValueInfo("dyn_min", ONNX_DTYPE_FLOAT, [1]),
            ],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [16, 16])],
        )
        gir_dyn, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g_dyn_clip)))
        part_dyn = partition_graph_acyclic(gir_dyn, CapabilityTable(self.isa))
        self.assertEqual([sg.target for sg in part_dyn.subgraphs], ["NPU", "CPU"])
        self.assertEqual(part_dyn.subgraphs[1].nodes[0].op_type, "ClipDynamic")

    def test_importer_cyclic_graph_and_duplicate_input_initializer(self) -> None:
        # Cycle: A -> B -> A
        g_cyc = OnnxGraph(
            name="cycle",
            nodes=[
                OnnxNode("Relu", ["t2"], ["t1"], name="r1"),
                OnnxNode("Relu", ["t1"], ["t2"], name="r2"),
            ],
            inputs=[OnnxValueInfo("t2", ONNX_DTYPE_FLOAT, [4, 4])],
            outputs=[OnnxValueInfo("t1", ONNX_DTYPE_FLOAT, [4, 4])],
        )
        with self.assertRaises(CompilerError) as c_cyc:
            import_onnx(encode_onnx_model(OnnxModel(graph=g_cyc)))
        self.assertEqual(c_cyc.exception.code, "E_FE_CYCLE_GRAPH")

        # Legacy ONNX: initializer W also listed in graph.inputs -> skipped without error
        g_dup = OnnxGraph(
            name="legacy_dup_init",
            nodes=[OnnxNode("MatMul", ["X", "W"], ["Y"], name="mm")],
            initializers=[OnnxTensor("W", [8, 8], ONNX_DTYPE_FLOAT, [0.1] * 64)],
            inputs=[
                OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [4, 8]),
                OnnxValueInfo("W", ONNX_DTYPE_FLOAT, [8, 8]),
            ],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [4, 8])],
        )
        gir_dup, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g_dup)))
        self.assertTrue(gir_dup.tensors["W"].is_const)
        self.assertFalse(gir_dup.tensors["X"].is_const)


class Test32aPartitionerWhitebox(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()
        self.cap = CapabilityTable(self.isa, sku_name="GEN1_4T")

    def _assert_quotient_topo_order(self, part: GraphIR) -> None:
        """Verify every cross-subgraph tensor flows strictly forward (producer_sg < consumer_sg)."""
        prod_sg: Dict[str, int] = {}
        for sg_idx, sg in enumerate(part.subgraphs):
            for node in sg.nodes:
                for inp in node.inputs:
                    if inp in prod_sg:
                        self.assertLessEqual(
                            prod_sg[inp],
                            sg_idx,
                            f"Topological violation: tensor {inp!r} produced in sg{prod_sg[inp]} consumed in sg{sg_idx}",
                        )
                for out in node.outputs:
                    prod_sg[out] = sg_idx

    def test_multi_cpu_sandwich_with_bypass_edges_prevents_cycle(self) -> None:
        # Graph:
        # X -> r1(NPU) -> cpu1(CPU) -> r2(NPU) -> cpu2(CPU) -> r3(NPU)
        # PLUS bypasses: r1 -> add1(NPU) with r2, and r1 -> add2(NPU) with r3!
        # Without quotient-cycle guard, merging r1 with add1 or add2 would cycle through cpu1/cpu2.
        g = OnnxGraph(
            name="multi_cpu_sandwich",
            nodes=[
                OnnxNode("Relu", ["X"], ["a1"], name="r1"),
                OnnxNode("CustomNorm", ["a1"], ["c1"], name="cpu1"),
                OnnxNode("Relu", ["c1"], ["a2"], name="r2"),
                OnnxNode("Add", ["a2", "a1"], ["a2_res"], name="add1"),
                OnnxNode("CustomTopP", ["a2_res"], ["c2"], name="cpu2"),
                OnnxNode("Relu", ["c2"], ["a3"], name="r3"),
                OnnxNode("Add", ["a3", "a1"], ["Y"], name="add2"),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [16, 32])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [16, 32])],
        )
        gir, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g)))
        part = partition_graph_acyclic(gir, self.cap)

        self._assert_quotient_topo_order(part)
        self.assertEqual([sg.target for sg in part.subgraphs], ["NPU", "CPU", "NPU", "CPU", "NPU"])
        self.assertEqual([n.name for n in part.subgraphs[0].nodes], ["r1"])
        self.assertEqual([n.name for n in part.subgraphs[1].nodes], ["cpu1"])
        self.assertEqual([n.name for n in part.subgraphs[2].nodes], ["r2", "add1"])
        self.assertEqual([n.name for n in part.subgraphs[3].nodes], ["cpu2"])
        self.assertEqual([n.name for n in part.subgraphs[4].nodes], ["r3", "add2"])
        # Boundary outputs: a1 must be exported by sg0 because cpu1, sg2, and sg4 consume it
        self.assertIn("a1", part.subgraphs[0].outputs)
        self.assertIn("a1", part.subgraphs[2].inputs)
        self.assertIn("a1", part.subgraphs[4].inputs)

    def test_parallel_cpu_and_npu_diamond_remains_acyclic(self) -> None:
        # X -> r0(NPU) -> {cpu_branch(CPU), npu_branch(NPU)} -> join_add(NPU) -> Y
        g = OnnxGraph(
            name="parallel_diamond",
            nodes=[
                OnnxNode("Relu", ["X"], ["h0"], name="r0"),
                OnnxNode("CustomCpu", ["h0"], ["hc"], name="cpu_br"),
                OnnxNode("Relu", ["h0"], ["hn"], name="npu_br"),
                OnnxNode("Add", ["hc", "hn"], ["Y"], name="join_add"),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [16, 16])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [16, 16])],
        )
        gir, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g)))
        part = partition_graph_acyclic(gir, self.cap)
        self._assert_quotient_topo_order(part)
        # r0 and join_add MUST be in different NPU subgraphs separated by cpu_br
        sg_of = {n.name: idx for idx, sg in enumerate(part.subgraphs) for n in sg.nodes}
        self.assertLess(sg_of["r0"], sg_of["cpu_br"])
        self.assertLess(sg_of["cpu_br"], sg_of["join_add"])

    def test_pure_npu_fork_join_merges_into_single_subgraph_and_nonconst_weight_falls_back(self) -> None:
        # Two independent NPU branches from X merged via Add -> single NPU subgraph
        g = OnnxGraph(
            name="fork_join_npu",
            nodes=[
                OnnxNode("MatMul", ["X", "W1"], ["b1"], name="mm1"),
                OnnxNode("MatMul", ["X", "W2"], ["b2"], name="mm2"),
                OnnxNode("Add", ["b1", "b2"], ["Y"], name="join"),
            ],
            initializers=[
                OnnxTensor("W1", [16, 16], ONNX_DTYPE_FLOAT, _det_vals(256, 1)),
                OnnxTensor("W2", [16, 16], ONNX_DTYPE_FLOAT, _det_vals(256, 2)),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [16, 16])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [16, 16])],
        )
        gir, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g)))
        part = partition_graph_acyclic(gir, self.cap)
        self.assertEqual(len(part.subgraphs), 1)
        self.assertEqual(part.subgraphs[0].target, "NPU")
        self.assertEqual(len(part.subgraphs[0].nodes), 3)

        # Dynamic MatMul (non-const B) -> classified as CPU by CapabilityTable
        g_dyn_mm = OnnxGraph(
            name="dyn_mm",
            nodes=[OnnxNode("MatMul", ["X", "W_dyn"], ["Y"], name="dyn_mm")],
            inputs=[
                OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [16, 16]),
                OnnxValueInfo("W_dyn", ONNX_DTYPE_FLOAT, [16, 16]),
            ],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [16, 16])],
        )
        gir_dyn, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g_dyn_mm)))
        part_dyn = partition_graph_acyclic(gir_dyn, self.cap)
        self.assertEqual([sg.target for sg in part_dyn.subgraphs], ["CPU"])


class Test32aGraphFusionWhitebox(unittest.TestCase):
    def test_refuses_multi_fanout_and_subgraph_output_fusion(self) -> None:
        # Linear output h1 has fanout=2 (consumed by Relu AND by ResidualAdd) -> MUST NOT fuse!
        m, d = 16, 16
        w = _det_vals(d * d, seed=51)
        x_in = _det_vals(m * d, seed=52, scale=1.0)
        g = OnnxGraph(
            name="multi_fanout",
            nodes=[
                OnnxNode("MatMul", ["X", "W"], ["h1"], name="mm1"),
                OnnxNode("Relu", ["h1"], ["r1"], name="relu1"),
                OnnxNode("Add", ["r1", "h1"], ["Y"], name="add1"),
            ],
            initializers=[OnnxTensor("W", [d, d], ONNX_DTYPE_FLOAT, w)],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d])],
        )
        gir, ds = import_onnx(encode_onnx_model(OnnxModel(graph=g)))
        fg, fds = fuse_graph(gir, ds)
        self.assertEqual([n.op_type for n in fg.subgraphs[0].nodes], ["Linear", "Relu", "ResidualAdd"])
        self.assertEqual(fg.subgraphs[0].nodes[0].attrs["act_type"], "NONE")
        y_raw = eval_graph_fp64(gir, ds, {"X": x_in})["Y"]
        y_fus = eval_graph_fp64(fg, fds, {"X": x_in})["Y"]
        self.assertLess(max(abs(a - b) for a, b in zip(y_raw, y_fus)), 1e-12)

        # Self-add ResidualAdd(h1, h1) -> consumer_cnt[h1] == 2 -> MUST NOT fuse!
        g_self = OnnxGraph(
            name="self_add",
            nodes=[
                OnnxNode("MatMul", ["X", "W"], ["h1"], name="mm1"),
                OnnxNode("Add", ["h1", "h1"], ["Y"], name="self_add"),
            ],
            initializers=[OnnxTensor("W", [d, d], ONNX_DTYPE_FLOAT, w)],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d])],
        )
        gir_s, ds_s = import_onnx(encode_onnx_model(OnnxModel(graph=g_self)))
        fg_s, _ = fuse_graph(gir_s, ds_s)
        self.assertEqual([n.op_type for n in fg_s.subgraphs[0].nodes], ["Linear", "ResidualAdd"])

        # Subgraph output h1 also fed to Relu -> MUST NOT fuse h1 away!
        g_sgout = GraphIR(
            model_name="sg_out_guard",
            tensors={
                "X": TensorDesc("X", (m, d), "FP32"),
                "W": TensorDesc("W", (d, d), "FP32", is_const=True),
                "h1": TensorDesc("h1", (m, d), "FP32"),
                "Y": TensorDesc("Y", (m, d), "FP32"),
            },
            subgraphs=[
                Subgraph(
                    "sg0",
                    "NPU",
                    ["X", "W"],
                    ["h1", "Y"],
                    [
                        OpNode("mm1", "Linear", ("X", "W"), ("h1",), {"bias_en": False, "act_type": "NONE", "res_add_en": False}),
                        OpNode("relu1", "Relu", ("h1",), ("Y",)),
                    ],
                )
            ],
        )
        fg_o, _ = fuse_graph(g_sgout, TensorDataStore(float_tensors={"W": w}))
        self.assertEqual(len(fg_o.subgraphs[0].nodes), 2)

    def test_refuses_illegal_order_fusions_and_guards_parallel_branch_residual_cycle(self) -> None:
        m, d = 16, 16
        w1, w2 = _det_vals(d * d, 61), _det_vals(d * d, 62)
        b = _det_vals(d, 63)
        x_in = _det_vals(m * d, 64, scale=1.0)

        # 1) Linear -> Relu -> BiasAdd: BiasAdd MUST NOT fuse after Relu!
        g_rb = OnnxGraph(
            name="relu_then_bias",
            nodes=[
                OnnxNode("MatMul", ["X", "W1"], ["h1"], name="mm1"),
                OnnxNode("Relu", ["h1"], ["r1"], name="relu1"),
                OnnxNode("Add", ["r1", "B"], ["Y"], name="bias_after_relu"),
            ],
            initializers=[
                OnnxTensor("W1", [d, d], ONNX_DTYPE_FLOAT, w1),
                OnnxTensor("B", [d], ONNX_DTYPE_FLOAT, b),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d])],
        )
        gir_rb, ds_rb = import_onnx(encode_onnx_model(OnnxModel(graph=g_rb)))
        fg_rb, fds_rb = fuse_graph(gir_rb, ds_rb)
        self.assertEqual([n.op_type for n in fg_rb.subgraphs[0].nodes], ["Linear", "BiasAdd"])
        self.assertEqual(fg_rb.subgraphs[0].nodes[0].attrs["act_type"], "RELU")
        self.assertFalse(fg_rb.subgraphs[0].nodes[0].attrs["bias_en"])
        self.assertLess(
            max(abs(a - b_) for a, b_ in zip(eval_graph_fp64(gir_rb, ds_rb, {"X": x_in})["Y"], eval_graph_fp64(fg_rb, fds_rb, {"X": x_in})["Y"])),
            1e-12,
        )

        # 2) Double BiasAdd & Double Relu/Clip -> second one MUST stay unfused!
        g_dbl = OnnxGraph(
            name="double_bias_act",
            nodes=[
                OnnxNode("MatMul", ["X", "W1"], ["h0"], name="mm"),
                OnnxNode("Add", ["h0", "B1"], ["h1"], name="b1"),
                OnnxNode("Add", ["h1", "B2"], ["h2"], name="b2"),
                OnnxNode("Relu", ["h2"], ["h3"], name="r1"),
                OnnxNode("Clip", ["h3"], ["Y"], name="c1", attributes={"min": OnnxAttribute("min", ATTR_FLOAT, f=-1.0), "max": OnnxAttribute("max", ATTR_FLOAT, f=1.0)}),
            ],
            initializers=[
                OnnxTensor("W1", [d, d], ONNX_DTYPE_FLOAT, w1),
                OnnxTensor("B1", [d], ONNX_DTYPE_FLOAT, b),
                OnnxTensor("B2", [d], ONNX_DTYPE_FLOAT, b),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d])],
        )
        gir_d, ds_d = import_onnx(encode_onnx_model(OnnxModel(graph=g_dbl)))
        fg_d, _ = fuse_graph(gir_d, ds_d)
        self.assertEqual([n.op_type for n in fg_d.subgraphs[0].nodes], ["Linear", "BiasAdd", "Relu", "Clip"])

        # 3) Parallel branches: Linear1(idx=0)->h1, Linear2(idx=1)->h2, ResidualAdd(h1, h2)
        #    Linear1 MUST NOT absorb ResidualAdd (other_prod=1 > idx=0); Linear2 absorbs it safely!
        g_par = OnnxGraph(
            name="parallel_res",
            nodes=[
                OnnxNode("MatMul", ["X", "W1"], ["h1"], name="mm1"),
                OnnxNode("MatMul", ["X", "W2"], ["h2"], name="mm2"),
                OnnxNode("Add", ["h1", "h2"], ["Y"], name="res_join"),
            ],
            initializers=[
                OnnxTensor("W1", [d, d], ONNX_DTYPE_FLOAT, w1),
                OnnxTensor("W2", [d, d], ONNX_DTYPE_FLOAT, w2),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d])],
        )
        gir_p, ds_p = import_onnx(encode_onnx_model(OnnxModel(graph=g_par)))
        fg_p, fds_p = fuse_graph(gir_p, ds_p)
        self.assertEqual([n.op_type for n in fg_p.subgraphs[0].nodes], ["Linear", "Linear"])
        self.assertFalse(fg_p.subgraphs[0].nodes[0].attrs["res_add_en"])
        self.assertTrue(fg_p.subgraphs[0].nodes[1].attrs["res_add_en"])
        self.assertEqual(fg_p.subgraphs[0].nodes[1].inputs, ("X", "W2", "h1"))
        self.assertLess(
            max(abs(a - b_) for a, b_ in zip(eval_graph_fp64(gir_p, ds_p, {"X": x_in})["Y"], eval_graph_fp64(fg_p, fds_p, {"X": x_in})["Y"])),
            1e-12,
        )

        # 4) Full legal chain: MatMul + BiasAdd + Clip + ResidualAdd -> single fused Linear
        g_full = OnnxGraph(
            name="full_f1_f2_f3",
            nodes=[
                OnnxNode("MatMul", ["X", "W1"], ["h0"], name="mm"),
                OnnxNode("Add", ["h0", "B"], ["h1"], name="bias"),
                OnnxNode("Clip", ["h1"], ["h2"], name="clip", attributes={"min": OnnxAttribute("min", ATTR_FLOAT, f=-2.0), "max": OnnxAttribute("max", ATTR_FLOAT, f=2.0)}),
                OnnxNode("Add", ["h2", "X"], ["Y"], name="res"),
            ],
            initializers=[
                OnnxTensor("W1", [d, d], ONNX_DTYPE_FLOAT, w1),
                OnnxTensor("B", [d], ONNX_DTYPE_FLOAT, b),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d])],
        )
        gir_f, ds_f = import_onnx(encode_onnx_model(OnnxModel(graph=g_full)))
        fg_f, fds_f = fuse_graph(gir_f, ds_f)
        self.assertEqual(len(fg_f.subgraphs[0].nodes), 1)
        fn = fg_f.subgraphs[0].nodes[0]
        self.assertTrue(fn.attrs["bias_en"])
        self.assertEqual(fn.attrs["act_type"], "CLAMP")
        self.assertTrue(fn.attrs["res_add_en"])
        self.assertLess(
            max(abs(a - b_) for a, b_ in zip(eval_graph_fp64(gir_f, ds_f, {"X": x_in})["Y"], eval_graph_fp64(fg_f, fds_f, {"X": x_in})["Y"])),
            1e-12,
        )

    def test_layer_a_epilogue_capability_and_layer_b_macro_registry_priority(self) -> None:
        # Layer A: declarative PpuEpilogueCapability table
        for op in ("Linear", "Conv2D", "MatMul"):
            cap = PPU_EPILOGUE_CAPABILITIES[op]
            self.assertIsInstance(cap, PpuEpilogueCapability)
            self.assertEqual(cap.stage_order, ("BiasAdd", "Requant", "Act", "ResidualAdd"))
            self.assertFalse(cap.allow_post_res_act)

        # Layer B: MacroFusionRegistry runs plugins in deterministic (priority, name) order
        reg = MacroFusionRegistry()
        order: List[str] = []

        def _p_late(nodes: List[OpNode], _outs: set[str]):
            order.append("late")
            return nodes, False

        def _p_early(nodes: List[OpNode], _outs: set[str]):
            order.append("early")
            return nodes, False

        def _p_tie_b(nodes: List[OpNode], _outs: set[str]):
            order.append("tie_b")
            return nodes, False

        def _p_tie_a(nodes: List[OpNode], _outs: set[str]):
            order.append("tie_a")
            return nodes, False

        reg.register("late", _p_late, priority=200)
        reg.register("tie_b", _p_tie_b, priority=50)
        reg.register("tie_a", _p_tie_a, priority=50)
        reg.register("early", _p_early, priority=10)
        self.assertEqual(reg.list_plugins(), [(10, "early"), (50, "tie_a"), (50, "tie_b"), (200, "late")])

        sg = Subgraph(
            "sg0_npu",
            "NPU",
            ["X", "W"],
            ["Y"],
            [OpNode("conv0", "Conv2D", ("X", "W"), ("Y",), {"act_type": "NONE"}, "NPU")],
        )
        _fuse_subgraph(sg, {"Y"}, macro_registry=reg)
        self.assertEqual(order, ["early", "tie_a", "tie_b", "late"])
        reg.unregister("early")
        self.assertEqual([n for _, n in reg.list_plugins()], ["tie_a", "tie_b", "late"])


class Test32aQuantizerWhitebox(unittest.TestCase):
    def _single_linear_graph(self, m: int, k: int, n: int, w: List[float], b: List[float] | None = None):
        nodes = [OnnxNode("MatMul", ["X", "W"], ["Y" if b is None else "h"], name="fc")]
        inits = [OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, w)]
        if b is not None:
            nodes.append(OnnxNode("Add", ["h", "B"], ["Y"], name="bias"))
            inits.append(OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, b))
        g = OnnxGraph(
            name="q_test",
            nodes=nodes,
            initializers=inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        gir, ds = import_onnx(encode_onnx_model(OnnxModel(graph=g)))
        return fuse_graph(gir, ds)

    def test_derive_fixed_point_scale_exact_boundaries_and_precision_sweep(self) -> None:
        # Exact zero
        self.assertEqual(derive_fixed_point_scale(0.0), (0, 0))
        # Exact uint16 max
        self.assertEqual(derive_fixed_point_scale(65535.0), (65535, 0))
        # Exact smallest representable unit at shift=47: 2^-47
        self.assertEqual(derive_fixed_point_scale(2.0 ** -47), (1, 47))
        # Sub-ULP underflow at shift=47 -> (0, 47) without crash
        self.assertEqual(derive_fixed_point_scale(1e-18), (0, 47))

        # Invalid inputs -> E_MID_QUANT_OVERFLOW
        for bad in (-1e-6, -1.0, 65535.001, 1e9, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(CompilerError) as ctx:
                derive_fixed_point_scale(bad)
            self.assertEqual(ctx.exception.code, "E_MID_QUANT_OVERFLOW")

        # Precision sweep across 14 orders of magnitude [1e-10 .. 60000]
        for exp in range(-10, 5):
            for mant in (1.0, 1.37, 3.14159, 6.28318):
                mult = mant * (10.0 ** exp)
                sc, sh = derive_fixed_point_scale(mult)
                self.assertTrue(0 <= sc <= 65535)
                self.assertTrue(0 <= sh <= 47)
                approx = sc / (1 << sh)
                if sh < 47:
                    # Mantissa sits in [32768, 65535] -> relative error <= 0.5 / 32768 < 1.6e-5
                    self.assertGreaterEqual(sc, 32768)
                    self.assertLessEqual(abs(approx - mult) / mult, 1.6e-5)
                else:
                    self.assertLessEqual(abs(approx - mult), 0.5 / (1 << 47) + 1e-20)

    def test_quantizer_all_zero_tiny_and_huge_dynamic_ranges(self) -> None:
        m, k, n = 16, 16, 16
        # 1) All-zero weights & all-zero inputs -> finite scales, zero INT8 output, no ZeroDivisionError
        fg0, ds0 = self._single_linear_graph(m, k, n, [0.0] * (k * n), [0.0] * n)
        for gran in ("per_tensor", "per_channel"):
            qg0, qd0 = quantize_graph(fg0, ds0, [{"X": [0.0] * (m * k)}], QuantConfig(weight_granularity=gran))
            self.assertGreater(qg0.tensors["X"].quant.scale[0], 0.0)
            self.assertTrue(all(v == 0 for v in qd0.int_tensors["W"]))
            y_i8 = eval_graph_int8(qg0, qd0, {"X": [0] * (m * k)})["Y"]
            self.assertEqual(y_i8, [0] * (m * n))

        # 2) Ultra-tiny dynamic range (1e-12) -> stabilized by 1e-8 floor without NaN/Inf
        fg_tiny, ds_tiny = self._single_linear_graph(m, k, n, [1e-12 * ((i % 5) - 2) for i in range(k * n)])
        qg_t, _ = quantize_graph(fg_tiny, ds_tiny, [{"X": [1e-12] * (m * k)}])
        self.assertTrue(math.isfinite(qg_t.tensors["X"].quant.scale[0]))
        self.assertTrue(math.isfinite(qg_t.tensors["Y"].quant.scale[0]))
        self.assertLessEqual(qg_t.subgraphs[0].nodes[0].attrs["quant_shift"], 47)

        # 3) Huge dynamic range (1e4 inputs, 1e4 weights -> ~1e9 outputs) -> stable scales & valid fixed-point
        w_big = [v * 1e4 for v in _det_vals(k * n, seed=71, scale=1.0)]
        x_big = [v * 1e4 for v in _det_vals(m * k, seed=72, scale=1.0)]
        fg_big, ds_big = self._single_linear_graph(m, k, n, w_big)
        qg_b, qd_b = quantize_graph(fg_big, ds_big, [{"X": x_big}], QuantConfig(weight_granularity="per_channel"))
        ln = qg_b.subgraphs[0].nodes[0]
        self.assertTrue(0 <= ln.attrs["quant_shift"] <= 47)
        scales = qd_b.int_tensors[ln.attrs["quant_scale_tensor"]]
        self.assertTrue(all(0 <= s <= 65535 for s in scales))

        # 4) Extreme dead-ReLU output (all 0) with huge inputs/weights -> triggers E_MID_QUANT_OVERFLOW guard
        g_dead = OnnxGraph(
            name="dead_relu_ovf",
            nodes=[
                OnnxNode("MatMul", ["X", "W"], ["h"], name="mm"),
                OnnxNode("Relu", ["h"], ["Y"], name="relu"),
            ],
            initializers=[OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, [-1e4] * (k * n))],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        gir_d, ds_d = fuse_graph(*import_onnx(encode_onnx_model(OnnxModel(graph=g_dead))))
        with self.assertRaises(CompilerError) as c_ovf:
            quantize_graph(gir_d, ds_d, [{"X": [1e4] * (m * k)}], QuantConfig(weight_granularity="per_tensor"))
        self.assertEqual(c_ovf.exception.code, "E_MID_QUANT_OVERFLOW")

    def test_quantizer_asymmetric_zp_bias_folding_and_rounding_modes(self) -> None:
        # Skewed strictly positive input [1.0..5.0] with act_symmetric=False and NO original bias
        # -> z_x != 0 MUST synthesize <node>__zp_fold_bias = -z_x * sum_k(w_q[k, n])!
        m, k, n = 16, 16, 16
        w = _det_vals(k * n, seed=81, scale=0.5)
        x_pos = [1.0 + (i % 40) * 0.1 for i in range(m * k)]
        fg, ds = self._single_linear_graph(m, k, n, w, b=None)

        qg, qd = quantize_graph(fg, ds, [{"X": x_pos}], QuantConfig(weight_granularity="per_tensor", act_symmetric=False))
        z_x = qg.tensors["X"].quant.zero_point[0]
        s_x = qg.tensors["X"].quant.scale[0]
        s_y = qg.tensors["Y"].quant.scale[0]
        z_y = qg.tensors["Y"].quant.zero_point[0]
        self.assertNotEqual(z_x, 0)

        ln = qg.subgraphs[0].nodes[0]
        self.assertTrue(ln.attrs["bias_en"])
        self.assertEqual(ln.attrs["act_zp"], z_x)
        self.assertEqual(ln.attrs["relu_zp"], z_y)
        self.assertNotEqual(ln.attrs["act_zp"], ln.attrs["relu_zp"])
        self.assertEqual(len(ln.inputs), 3)
        fold_b_name = ln.inputs[2]
        self.assertTrue(fold_b_name.endswith("__zp_fold_bias"))
        w_q = qd.int_tensors["W"]
        b_eff = qd.int_tensors[fold_b_name]
        for ni in range(n):
            col_sum = sum(w_q[ki * n + ni] for ki in range(k))
            self.assertEqual(b_eff[ni], -z_x * col_sum)

        # Verify INT8 execution closely matches FP64 reference AND zero-clipping on strictly positive range [1.0..4.9]
        # (Affine INT8 includes 0.0 in [lo_q, hi_q], so max value 4.9 maps cleanly to <= 127 without tail clipping!)
        self.assertGreaterEqual(s_x, max(x_pos) / 255.0 - 1e-12)
        self.assertEqual(z_x, -128)
        x_q = [max(-128, min(127, int(round(v / s_x)) + z_x)) for v in x_pos]
        self.assertEqual(max(x_q), 127)
        y_fp64 = eval_graph_fp64(fg, ds, {"X": x_pos})["Y"]
        y_i8 = eval_graph_int8(qg, qd, {"X": x_q})["Y"]
        y_deq = [(v - z_y) * s_y for v in y_i8]
        dot = sum(a * b for a, b in zip(y_fp64, y_deq))
        cos = dot / (math.sqrt(sum(a * a for a in y_fp64)) * math.sqrt(sum(b * b for b in y_deq)))
        self.assertGreater(cos, 0.998)

        # Strictly negative range [-5.0..-1.0] must also include 0.0 (z_x == 127, no lower-tail clipping)
        x_neg = [-1.0 - (i % 40) * 0.1 for i in range(m * k)]
        qg_neg, _ = quantize_graph(fg, ds, [{"X": x_neg}], QuantConfig(weight_granularity="per_tensor", act_symmetric=False))
        self.assertEqual(qg_neg.tensors["X"].quant.zero_point[0], 127)
        self.assertEqual(qg_neg.subgraphs[0].nodes[0].attrs["act_zp"], 127)
        self.assertGreaterEqual(qg_neg.tensors["X"].quant.scale[0], abs(min(x_neg)) / 255.0 - 1e-12)

        # Symmetric mode MUST set act_zp == 0 and relu_zp == 0 across Linear and standalone ops
        qg_sym, _ = quantize_graph(fg, ds, [{"X": x_pos}], QuantConfig(weight_granularity="per_tensor", act_symmetric=True))
        self.assertEqual(qg_sym.subgraphs[0].nodes[0].attrs["act_zp"], 0)
        self.assertEqual(qg_sym.subgraphs[0].nodes[0].attrs["relu_zp"], 0)

        # SW-ECO-03: 2-layer asymmetric residual MLP (fc1+relu1 -> fc2+res_add) strictly separates act_zp vs relu_zp
        mlp_res = build_mlp_2layer_onnx(
            m, k, n, k,
            _det_vals(k * n, seed=82, scale=0.4),
            _det_vals(n, seed=83, scale=0.1),
            _det_vals(n * k, seed=84, scale=0.4),
            _det_vals(k, seed=85, scale=0.1),
            residual=True,
        )
        fg_r, ds_r = fuse_graph(*import_onnx(mlp_res))
        qg_r, _ = quantize_graph(
            fg_r, ds_r, [{"X": _det_vals(m * k, seed=86, scale=1.0)}], QuantConfig(act_symmetric=False)
        )
        n0, n1 = qg_r.subgraphs[0].nodes[0], qg_r.subgraphs[0].nodes[1]
        self.assertEqual(n0.attrs["act_zp"], 0)
        self.assertEqual(n0.attrs["relu_zp"], -128)
        self.assertNotEqual(n0.attrs["act_zp"], n0.attrs["relu_zp"])
        self.assertEqual(n1.attrs["act_zp"], -128)
        self.assertEqual(n1.attrs["relu_zp"], 0)
        self.assertNotEqual(n1.attrs["act_zp"], n1.attrs["relu_zp"])

        # Verify exact RNE vs RTZ tie-breaking in shift_round_signed
        rne = ENUMS["round_mode"]["RNE"]
        rtz = ENUMS["round_mode"]["RTZ"]
        self.assertEqual(shift_round_signed(2, 2, rne), 0)   # +0.5 -> even 0
        self.assertEqual(shift_round_signed(6, 2, rne), 2)   # +1.5 -> even 2
        self.assertEqual(shift_round_signed(-2, 2, rne), 0)  # -0.5 -> even 0
        self.assertEqual(shift_round_signed(-6, 2, rne), -2) # -1.5 -> even -2
        self.assertEqual(shift_round_signed(7, 2, rtz), 1)   # +1.75 -> trunc 1
        self.assertEqual(shift_round_signed(-7, 2, rtz), -1) # -1.75 -> trunc -1

    def test_quantizer_invalid_configs_and_calibration_errors(self) -> None:
        fg, ds = self._single_linear_graph(4, 4, 4, [0.1] * 16)
        with self.assertRaises(CompilerError) as c1:
            quantize_graph(fg, ds, [])
        self.assertEqual(c1.exception.code, "E_MID_CALIB_EMPTY")

        with self.assertRaises(CompilerError) as c2:
            quantize_graph(fg, ds, [{"X": [0.1] * 10}])  # wrong length (10 != 16)
        self.assertEqual(c2.exception.code, "E_MID_CALIB_EMPTY")

        with self.assertRaises(CompilerError) as c3:
            quantize_graph(fg, ds, [{"X": [float("nan")] * 16}])
        self.assertEqual(c3.exception.code, "E_MID_QUANT_OVERFLOW")

        with self.assertRaises(CompilerError) as c4:
            quantize_graph(fg, ds, [{"X": [0.1] * 16}], QuantConfig(weight_granularity="per_group"))
        self.assertEqual(c4.exception.code, "E_MID_QUANT_OVERFLOW")

        with self.assertRaises(CompilerError) as c5:
            quantize_graph(fg, ds, [{"X": [0.1] * 16}], QuantConfig(round_mode="STOCH"))
        self.assertEqual(c5.exception.code, "E_MID_QUANT_OVERFLOW")

        with self.assertRaises(CompilerError) as c6:
            quantize_graph(fg, ds, [{"X": [0.1] * 16}], QuantConfig(calib_method="kl_entropy"))
        self.assertEqual(c6.exception.code, "E_MID_QUANT_OVERFLOW")

        for bad_pct in (0.5, 0.0, -0.25, 1.0001, float("nan"), float("inf")):
            with self.assertRaises(CompilerError) as c_pct:
                quantize_graph(fg, ds, [{"X": [0.1] * 16}], QuantConfig(calib_method="percentile", calib_percentile=bad_pct))
            self.assertEqual(c_pct.exception.code, "E_MID_QUANT_OVERFLOW")

    def test_calib_methods_minmax_vs_percentile_vs_mse_with_extreme_outlier(self) -> None:
        """Compare minmax, percentile, and mse on [-1, 1] body + single extreme outlier 100.0."""
        m, k, n = 16, 16, 16
        total_elems = m * k  # 256 elements per batch
        body = [((i % 201) - 100) / 100.0 for i in range(total_elems - 1)]
        calib_with_spike = body + [100.0]
        # 8 calibration batches (128 rows total): 7 clean [-1, 1] batches + 1 batch with single 100.0 spike
        calib_batches = [{"X": _det_vals(total_elems, seed=200 + bi, scale=1.0)} for bi in range(7)] + [
            {"X": calib_with_spike}
        ]
        all_body_x = [v for batch in calib_batches[:-1] for v in batch["X"]] + body

        w = _det_vals(k * n, seed=91, scale=0.4)
        b = _det_vals(n, seed=92, scale=0.05)
        fg, ds = self._single_linear_graph(m, k, n, w, b)

        def _snr_and_cos(ref: List[float], est: List[float]) -> Tuple[float, float]:
            sig = sum(x * x for x in ref)
            noise = sum((x - y) * (x - y) for x, y in zip(ref, est))
            snr_db = 10.0 * math.log10(sig / max(noise, 1e-30))
            dot = sum(x * y for x, y in zip(ref, est))
            cos = dot / max(math.sqrt(sig * sum(y * y for y in est)), 1e-30)
            return snr_db, cos

        cfgs = {
            "minmax": QuantConfig(calib_method="minmax"),
            "percentile": QuantConfig(calib_method="percentile", calib_percentile=0.99),
            "mse": QuantConfig(calib_method="mse"),
        }
        body_snr: Dict[str, float] = {}
        body_cos: Dict[str, float] = {}
        out_snr: Dict[str, float] = {}
        out_cos: Dict[str, float] = {}

        # Clean body-range test input in [-1.0, 1.0] for end-to-end Linear accuracy check
        x_eval = _det_vals(total_elems, seed=93, scale=1.0)
        y_fp64 = eval_graph_fp64(fg, ds, {"X": x_eval})["Y"]

        for method, qcfg in cfgs.items():
            qg, qd = quantize_graph(fg, ds, calib_batches, qcfg)
            sx = qg.tensors["X"].quant.scale[0]
            zx = qg.tensors["X"].quant.zero_point[0]
            sy = qg.tensors["Y"].quant.scale[0]
            zy = qg.tensors["Y"].quant.zero_point[0]

            # 1) Activation body reconstruction fidelity (excluding the single 100.0 spike)
            body_deq = [(max(-128, min(127, int(round(v / sx)) + zx)) - zx) * sx for v in all_body_x]
            body_snr[method], body_cos[method] = _snr_and_cos(all_body_x, body_deq)

            # 2) End-to-end quantized Linear layer output fidelity on clean [-1, 1] activation
            x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_eval]
            y_i8 = eval_graph_int8(qg, qd, {"X": x_q})["Y"]
            y_deq = [(v - zy) * sy for v in y_i8]
            out_snr[method], out_cos[method] = _snr_and_cos(y_fp64, y_deq)

        # minmax scale is blown up by 100.0 -> poor body SNR (< 15 dB); mse & percentile preserve body (> 40 dB)
        self.assertLess(body_snr["minmax"], 15.0)
        self.assertGreater(body_snr["percentile"], body_snr["minmax"] + 25.0)
        self.assertGreater(body_snr["mse"], body_snr["minmax"] + 25.0)
        self.assertGreater(body_cos["percentile"], 0.9999)
        self.assertGreater(body_cos["mse"], 0.9999)
        self.assertGreater(body_cos["percentile"], body_cos["minmax"] + 0.03)
        self.assertGreater(body_cos["mse"], body_cos["minmax"] + 0.03)

        # End-to-end Linear output cosine & SNR also significantly better for mse and percentile vs minmax
        self.assertGreater(out_snr["percentile"], out_snr["minmax"] + 20.0)
        self.assertGreater(out_snr["mse"], out_snr["minmax"] + 20.0)
        self.assertGreater(out_cos["percentile"], 0.998)
        self.assertGreater(out_cos["mse"], 0.998)
        self.assertGreater(out_cos["mse"], out_cos["minmax"] + 0.02)

        # Asymmetric mode + single extreme spike: ensure 0.0 included in interval (no zero-point drift) & deterministic
        pos_body = [0.1 + 0.9 * (i / (total_elems - 2)) for i in range(total_elems - 1)]
        pos_spike = pos_body + [100.0]
        qg_asym_pct, _ = quantize_graph(
            fg, ds, [{"X": pos_spike}], QuantConfig(act_symmetric=False, calib_method="percentile", calib_percentile=0.99)
        )
        qg_asym_mse, _ = quantize_graph(
            fg, ds, [{"X": pos_spike}], QuantConfig(act_symmetric=False, calib_method="mse")
        )
        qg_asym_mse2, _ = quantize_graph(
            fg, ds, [{"X": pos_spike}], QuantConfig(act_symmetric=False, calib_method="mse")
        )
        self.assertEqual(qg_asym_mse.tensors["X"].quant, qg_asym_mse2.tensors["X"].quant)
        for qg_a in (qg_asym_pct, qg_asym_mse):
            s_a = qg_a.tensors["X"].quant.scale[0]
            z_a = qg_a.tensors["X"].quant.zero_point[0]
            # 0.0 must quantize to z_a so dequant(quant(0.0)) == 0.0 exact (zero drift!)
            q_zero = max(-128, min(127, int(round(0.0 / s_a)) + z_a))
            self.assertEqual((q_zero - z_a) * s_a, 0.0)
            self.assertLess(s_a, 0.02)

        # Small sample degradation check (1x1 tensor -> percentile smoothly degrades without error)
        fg_1, ds_1 = self._single_linear_graph(1, 1, 1, [0.5])
        qg_1, _ = quantize_graph(
            fg_1, ds_1, [{"X": [2.0]}], QuantConfig(calib_method="percentile", calib_percentile=0.99)
        )
        self.assertAlmostEqual(qg_1.tensors["X"].quant.scale[0], 2.0 / 127.0, places=9)


class Test32aQdqAndCliWhitebox(unittest.TestCase):
    def _build_qat_qdq_mlp_onnx(self, residual: bool = False) -> bytes:
        """Build a genuine QAT 2-layer ONNX model with QuantizeLinear / DequantizeLinear on activations, weights & bias."""
        m, d_in, d_hid, d_out = 16, 16, 32, 16
        sx, zx = (0.02, 0) if residual else (0.02, -12)
        sh, zh = 0.015, -128
        sy, zy = (0.02, 0) if residual else (0.04, 6)

        # Layer 1: pre-quantized INT8 weights [N=32, K=16] + per-channel 1D DequantizeLinear(axis=0) + INT32 bias DQ
        sw1 = [0.004 + 0.0002 * (i % 8) for i in range(d_hid)]
        zw1 = [0] * d_hid
        w1_i8 = [((i * 19 + 7) % 121) - 60 for i in range(d_hid * d_in)]
        sb1 = [sx * s for s in sw1]
        b1_i32 = [(i % 9) - 4 for i in range(d_hid)]

        # Layer 2: FP32 weights [N=16, K=32] -> QuantizeLinear(axis=0) -> DequantizeLinear(axis=0)
        sw2 = [0.005 + 0.0003 * (i % 5) for i in range(d_out)]
        zw2 = [0] * d_out
        w2_fp = [(((i * 13 + 3) % 81) - 40) * sw2[i // d_hid] for i in range(d_out * d_hid)]
        b2_fp = [0.01 * ((i % 5) - 2) for i in range(d_out)]

        gemm_tb1 = {"transB": OnnxAttribute("transB", ATTR_INT, i=1)}
        ax0 = {"axis": OnnxAttribute("axis", ATTR_INT, i=0)}

        nodes = [
            OnnxNode("QuantizeLinear", ["X", "sx", "zx"], ["X_q"], name="q_x"),
            OnnxNode("DequantizeLinear", ["X_q", "sx", "zx"], ["X_dq"], name="dq_x"),
            OnnxNode("DequantizeLinear", ["W1_i8", "sw1", "zw1"], ["W1_dq"], name="dq_w1", attributes=dict(ax0)),
            OnnxNode("DequantizeLinear", ["B1_i32", "sb1"], ["B1_dq"], name="dq_b1", attributes=dict(ax0)),
            OnnxNode("Gemm", ["X_dq", "W1_dq", "B1_dq"], ["fc1_out"], name="fc1", attributes=dict(gemm_tb1)),
            OnnxNode("Relu", ["fc1_out"], ["relu1_out"], name="relu1"),
            OnnxNode("QuantizeLinear", ["relu1_out", "sh", "zh"], ["h_q"], name="q_h"),
            OnnxNode("DequantizeLinear", ["h_q", "sh", "zh"], ["h_dq"], name="dq_h"),
            OnnxNode("QuantizeLinear", ["W2_fp", "sw2", "zw2"], ["W2_q"], name="q_w2", attributes=dict(ax0)),
            OnnxNode("DequantizeLinear", ["W2_q", "sw2", "zw2"], ["W2_dq"], name="dq_w2", attributes=dict(ax0)),
            OnnxNode("Gemm", ["h_dq", "W2_dq", "B2_fp"], ["fc2_out"], name="fc2", attributes=dict(gemm_tb1)),
        ]
        if residual:
            nodes.append(OnnxNode("Add", ["fc2_out", "X_dq"], ["res_out"], name="res_add"))
            pre_y = "res_out"
        else:
            pre_y = "fc2_out"
        nodes.extend(
            [
                OnnxNode("QuantizeLinear", [pre_y, "sy", "zy"], ["y_q"], name="q_y"),
                OnnxNode("DequantizeLinear", ["y_q", "sy", "zy"], ["Y"], name="dq_y"),
            ]
        )

        inits = [
            OnnxTensor("sx", [], ONNX_DTYPE_FLOAT, [sx]),
            OnnxTensor("zx", [], ONNX_DTYPE_INT8, [zx]),
            OnnxTensor("sh", [1], ONNX_DTYPE_FLOAT, [sh]),
            OnnxTensor("zh", [1], ONNX_DTYPE_INT8, [zh]),
            OnnxTensor("sy", [], ONNX_DTYPE_FLOAT, [sy]),
            OnnxTensor("zy", [], ONNX_DTYPE_INT8, [zy]),
            OnnxTensor("W1_i8", [d_hid, d_in], ONNX_DTYPE_INT8, w1_i8),
            OnnxTensor("sw1", [d_hid], ONNX_DTYPE_FLOAT, sw1),
            OnnxTensor("zw1", [d_hid], ONNX_DTYPE_INT8, zw1),
            OnnxTensor("B1_i32", [d_hid], ONNX_DTYPE_INT32, b1_i32),
            OnnxTensor("sb1", [d_hid], ONNX_DTYPE_FLOAT, sb1),
            OnnxTensor("W2_fp", [d_out, d_hid], ONNX_DTYPE_FLOAT, w2_fp),
            OnnxTensor("sw2", [d_out], ONNX_DTYPE_FLOAT, sw2),
            OnnxTensor("zw2", [d_out], ONNX_DTYPE_INT8, zw2),
            OnnxTensor("B2_fp", [d_out], ONNX_DTYPE_FLOAT, b2_fp),
        ]
        g = OnnxGraph(
            name="qat_qdq_mlp",
            nodes=nodes,
            initializers=inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d_in])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d_out])],
        )
        return encode_onnx_model(OnnxModel(graph=g))

    def test_qat_qdq_import_fold_preserve_scales_and_compile(self) -> None:
        # 1) Non-residual asymmetric activation + per-channel weight QAT QDQ
        qdq_blob = self._build_qat_qdq_mlp_onnx(residual=False)
        gir, ds = import_onnx(qdq_blob)
        self.assertEqual([n.op_type for n in gir.subgraphs[0].nodes], ["Linear", "Relu", "Linear"])
        self.assertAlmostEqual(gir.tensors["X"].quant.scale[0], 0.02, places=6)
        self.assertEqual(gir.tensors["X"].quant.zero_point[0], -12)
        self.assertAlmostEqual(gir.tensors["relu1_out"].quant.scale[0], 0.015, places=6)
        self.assertEqual(gir.tensors["relu1_out"].quant.zero_point[0], -128)
        self.assertAlmostEqual(gir.tensors["Y"].quant.scale[0], 0.04, places=6)
        self.assertEqual(gir.tensors["Y"].quant.zero_point[0], 6)

        fg, fds = fuse_graph(gir, ds)
        self.assertEqual(len(fg.subgraphs[0].nodes), 2)

        # Pure QAT graph can quantize even with calib_inputs=[], AND keeps QDQ scales untouched when calib is given
        qg_empty, _ = quantize_graph(fg, fds, [])
        qg_cal, _ = quantize_graph(fg, fds, [{"X": [0.001] * 256}], QuantConfig(act_symmetric=True, calib_method="minmax"))
        for qg in (qg_empty, qg_cal):
            self.assertAlmostEqual(qg.tensors["X"].quant.scale[0], 0.02, places=6)
            self.assertEqual(qg.tensors["X"].quant.zero_point[0], -12)
            self.assertAlmostEqual(qg.tensors["relu1_out"].quant.scale[0], 0.015, places=6)
            self.assertEqual(qg.tensors["relu1_out"].quant.zero_point[0], -128)
            self.assertAlmostEqual(qg.tensors["Y"].quant.scale[0], 0.04, places=6)
            self.assertEqual(qg.tensors["Y"].quant.zero_point[0], 6)
            self.assertEqual(qg.subgraphs[0].nodes[0].attrs["act_zp"], -12)
            self.assertEqual(qg.subgraphs[0].nodes[0].attrs["relu_zp"], -128)
            self.assertEqual(qg.subgraphs[0].nodes[1].attrs["act_zp"], -128)
            self.assertEqual(qg.subgraphs[0].nodes[1].attrs["relu_zp"], 6)

        npub_blob, art = compile_onnx_to_npub(qdq_blob, [{"X": _det_vals(256, seed=11, scale=0.5)}])
        self.assertTrue(art.gate_report.passed)
        self.assertGreater(len(npub_blob), 128)

        # 2) Residual QAT QDQ -> compiles cleanly with res_add_en=True and z_C == 0
        qdq_res_blob = self._build_qat_qdq_mlp_onnx(residual=True)
        _, art_res = compile_onnx_to_npub(qdq_res_blob, [])
        self.assertTrue(art_res.gate_report.passed)
        self.assertEqual(art_res.graph_ir.tensors["X"].quant.zero_point, (0,))
        self.assertEqual(art_res.graph_ir.tensors["Y"].quant.zero_point, (0,))
        self.assertTrue(art_res.graph_ir.subgraphs[0].nodes[1].attrs["res_add_en"])

        # 3) Dynamic scale QuantizeLinear falls back to CPU; non-positive QDQ scale raises E_MID_QUANT_OVERFLOW
        g_dyn_q = OnnxGraph(
            name="dyn_q",
            nodes=[OnnxNode("QuantizeLinear", ["X", "dyn_s"], ["Y"], name="q_dyn")],
            inputs=[
                OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [4, 8]),
                OnnxValueInfo("dyn_s", ONNX_DTYPE_FLOAT, [1]),
            ],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_INT8, [4, 8])],
        )
        gir_dq, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g_dyn_q)))
        self.assertEqual(gir_dq.subgraphs[0].target, "CPU")

        g_bad_q = OnnxGraph(
            name="bad_q_scale",
            nodes=[OnnxNode("QuantizeLinear", ["X", "bad_s"], ["Y"], name="q_bad")],
            initializers=[OnnxTensor("bad_s", [], ONNX_DTYPE_FLOAT, [-0.5])],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [4, 8])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_INT8, [4, 8])],
        )
        with self.assertRaises(CompilerError) as c_bad:
            import_onnx(encode_onnx_model(OnnxModel(graph=g_bad_q)))
        self.assertEqual(c_bad.exception.code, "E_MID_QUANT_OVERFLOW")

    def test_cli_compile_all_quant_options_report_json_inspect_disasm_and_qdq(self) -> None:
        m, d = 16, 32
        mlp_blob = build_mlp_2layer_onnx(
            m,
            d,
            d,
            d,
            _det_vals(d * d, 101, 0.15),
            _det_vals(d, 102, 0.03),
            _det_vals(d * d, 103, 0.15),
            _det_vals(d, 104, 0.03),
            residual=False,
        )
        qdq_blob = self._build_qat_qdq_mlp_onnx(residual=True)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            onnx_p = root / "mlp.onnx"
            qdq_p = root / "qat_mlp.onnx"
            onnx_p.write_bytes(mlp_blob)
            qdq_p.write_bytes(qdq_blob)

            # Write calibration JSON with nested 2D rows to verify flexible customer calib.json parsing
            x_sample = [0.2 + abs(v) for v in _det_vals(m * d, 105, 1.0)]
            x_2d = [x_sample[r * d : (r + 1) * d] for r in range(m)]
            calib_p = root / "calib.json"
            calib_p.write_text(json.dumps([{"X": x_2d}]), encoding="utf-8")

            # 1) Compile with per_channel + asymmetric + percentile + RTZ + --report-json
            npub_pc = root / "out" / "mlp_pc.npub"
            rep_pc_p = root / "out" / "report_pc.json"
            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                rc = cli_main(
                    [
                        "compile",
                        str(onnx_p),
                        "-o",
                        str(npub_pc),
                        "--sku",
                        "GEN1_4T",
                        "--wgt-quant",
                        "per_channel",
                        "--act-quant",
                        "asymmetric",
                        "--calib-method",
                        "percentile",
                        "--percentile",
                        "0.995",
                        "--round-mode",
                        "RTZ",
                        "--calib-json",
                        str(calib_p),
                        "--report-json",
                        str(rep_pc_p),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(npub_pc.exists())
            self.assertTrue(rep_pc_p.exists())
            rep_pc = json.loads(rep_pc_p.read_text(encoding="utf-8"))
            self.assertEqual(rep_pc["fused_node_count"], 2)
            self.assertEqual(rep_pc["quant_config"]["weight_granularity"], "per_channel")
            self.assertEqual(rep_pc["quant_config"]["act_quant"], "asymmetric")
            self.assertFalse(rep_pc["quant_config"]["act_symmetric"])
            self.assertEqual(rep_pc["quant_config"]["calib_method"], "percentile")
            self.assertAlmostEqual(rep_pc["quant_config"]["calib_percentile"], 0.995)
            self.assertEqual(rep_pc["quant_config"]["round_mode"], "RTZ")
            self.assertEqual(len(rep_pc["layers"]), 2)
            self.assertEqual(rep_pc["layers"][0]["quant_granularity"], "per_channel")
            self.assertEqual(rep_pc["layers"][0]["num_channels"], d)
            self.assertIn("shift_u8", rep_pc["layers"][0])
            self.assertGreater(rep_pc["layers"][0]["scale_u16_max"], 0)
            self.assertGreater(len(rep_pc["tiling"]), 0)
            self.assertGreater(rep_pc["max_l1_lines"], 0)
            self.assertGreater(rep_pc["total_insns"], 0)
            self.assertEqual(rep_pc["crc32"]["status"], "VALID")

            # 2) Compile with legacy --gran per_tensor + default mse + --sku KV260_ITER1_K2 + --report-json
            npub_pt = root / "mlp_pt.npub"
            rep_pt_p = root / "report_pt.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_pt = cli_main(
                    [
                        "compile",
                        str(onnx_p),
                        "-o",
                        str(npub_pt),
                        "--sku",
                        "KV260_ITER1_K2",
                        "--gran",
                        "per_tensor",
                        "--report-json",
                        str(rep_pt_p),
                    ]
                )
            self.assertEqual(rc_pt, 0)
            rep_pt = json.loads(rep_pt_p.read_text(encoding="utf-8"))
            self.assertEqual(rep_pt["sku"], "KV260_ITER1_K2")
            self.assertEqual(rep_pt["quant_config"]["calib_method"], "mse")
            self.assertEqual(rep_pt["layers"][0]["quant_granularity"], "per_tensor")
            self.assertIn("scale_u16", rep_pt["layers"][0])
            self.assertIn("shift_u8", rep_pt["layers"][0])

            # 3) Inspect human-readable & --json, plus corrupted CRC32 negative check
            ins_txt = io.StringIO()
            with contextlib.redirect_stdout(ins_txt):
                rc_ins1 = cli_main(["inspect", str(npub_pc)])
            self.assertEqual(rc_ins1, 0)
            txt_out = ins_txt.getvalue()
            for token in ("VALID", "v1.0", "req_cap_mask", "CmdStream", "WeightBlob", "ConstBlob", "Total Insns"):
                self.assertIn(token, txt_out)

            ins_js = io.StringIO()
            with contextlib.redirect_stdout(ins_js):
                rc_ins2 = cli_main(["inspect", str(npub_pc), "--json"])
            self.assertEqual(rc_ins2, 0)
            ins_data = json.loads(ins_js.getvalue())
            self.assertEqual(ins_data["crc_status"], "VALID")
            self.assertEqual(ins_data["isa_version"], "1.0")
            self.assertEqual(ins_data["req_cap_mask"], "0x1")
            self.assertIn("INT8", ins_data["req_cap_names"])
            self.assertEqual(ins_data["total_bytes"], len(npub_pc.read_bytes()))
            self.assertEqual(ins_data["total_insns"], rep_pc["total_insns"])
            self.assertEqual(ins_data["arena_size"], rep_pc["arena_size"])
            self.assertEqual(ins_data["sections"]["CmdStream"]["offset"], 128)
            self.assertEqual(ins_data["sections"]["CmdStream"]["size"], rep_pc["total_insns"] * 8)

            # Corrupt payload byte -> inspect must detect CRC32 failure and return exit code 1
            corrupt_p = root / "corrupt.npub"
            bad_bytes = bytearray(npub_pc.read_bytes())
            bad_bytes[-1] ^= 0xFF
            corrupt_p.write_bytes(bytes(bad_bytes))
            bad_js = io.StringIO()
            with contextlib.redirect_stdout(bad_js):
                rc_bad = cli_main(["inspect", str(corrupt_p), "--json"])
            self.assertEqual(rc_bad, 1)
            self.assertEqual(json.loads(bad_js.getvalue())["crc_status"], "INVALID")

            # 4) Disasm verification
            dis_buf = io.StringIO()
            with contextlib.redirect_stdout(dis_buf):
                rc_dis = cli_main(["disasm", str(npub_pc)])
            self.assertEqual(rc_dis, 0)
            dis_lines = [ln for ln in dis_buf.getvalue().strip().splitlines() if ln]
            self.assertEqual(len(dis_lines), 1 + rep_pc["total_insns"])
            self.assertIn("HALT", dis_lines[-1])

            # 5) End-to-end CLI compile + inspect on QAT QDQ ONNX model
            qdq_npub = root / "qat_mlp.npub"
            qdq_rep = root / "qat_report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_qdq = cli_main(["compile", str(qdq_p), "-o", str(qdq_npub), "--report-json", str(qdq_rep)])
            self.assertEqual(rc_qdq, 0)
            qdq_ins = io.StringIO()
            with contextlib.redirect_stdout(qdq_ins):
                self.assertEqual(cli_main(["inspect", str(qdq_npub), "--json"]), 0)
            self.assertEqual(json.loads(qdq_ins.getvalue())["crc_status"], "VALID")


if __name__ == "__main__":
    unittest.main()
