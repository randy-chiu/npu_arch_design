# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §3.2.4, §3.3, §4.2.4, §4.3, §5.3.1, §5.4, §6.2.2, §6.2.3, §6.2.5, §6.2.6, §6.3, §8.3, §8.4, 附录 B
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
    ONNX_DTYPE_UINT8,
    _encode_len_delim,
    _encode_tag,
    _encode_varint,
)
from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS, ENUMS, DType
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.compiler.midend import (
    PPU_EPILOGUE_CAPABILITIES,
    LutDedupPool,
    MacroFusionRegistry,
    PpuEpilogueCapability,
    QuantConfig,
    derive_fixed_point_scale,
    eval_graph_fp64,
    eval_graph_int8,
    eval_unary_lut_fp64,
    fuse_graph,
    generate_lut_256,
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


class Test32aVisionFrontendAndQuantWhitebox(unittest.TestCase):
    """Phase 2A-2 W4-2B Vision CNN frontend import, Conv+BN FP64 folding, Option A split, YOLOv8s partition, & 256-LUT."""

    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()
        self.cap_vision = CapabilityTable(self.isa, sku_name="GEN1_4T")
        self.cap_int8_only = CapabilityTable(
            self.isa, sku_name="GEN1_4T", cap_mask=(1 << CSU_CAP_BITS["INT8"])
        )

    @staticmethod
    def _conv_attrs(
        kh: int, kw: int, sh: int = 1, sw: int = 1, pads_onnx: Tuple[int, int, int, int] = (0, 0, 0, 0), group: int = 1
    ) -> Dict[str, OnnxAttribute]:
        return {
            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[kh, kw]),
            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[sh, sw]),
            "pads": OnnxAttribute("pads", ATTR_INTS, ints=list(pads_onnx)),
            "group": OnnxAttribute("group", ATTR_INT, i=group),
        }

    def test_vision_onnx_import_nhwc_pads_reorder_dwconv_and_conv_bn_fp64_folding(self) -> None:
        # 1) Exact §3.3 Step 4 numerical check: Conv2D + BN FP64 fold with asymmetric ONNX pads [1,2,0,3] & dead channel var=0, eps=0
        w_oihw = [0.25, 0.10]  # (C_out=2, C_in=1, K_h=1, K_w=1)
        g_bn = OnnxGraph(
            name="conv_bn_exact",
            nodes=[
                OnnxNode(
                    "Conv",
                    ["X", "W"],
                    ["c_out"],
                    name="conv0",
                    attributes=self._conv_attrs(1, 1, pads_onnx=(1, 2, 0, 3)),
                ),
                OnnxNode(
                    "BatchNormalization",
                    ["c_out", "gamma", "beta", "mean", "var"],
                    ["Y"],
                    name="bn0",
                    attributes={"epsilon": OnnxAttribute("epsilon", ATTR_FLOAT, f=0.0)},
                ),
            ],
            initializers=[
                OnnxTensor("W", [2, 1, 1, 1], ONNX_DTYPE_FLOAT, w_oihw),
                OnnxTensor("gamma", [2], ONNX_DTYPE_FLOAT, [1.2, 0.0]),
                OnnxTensor("beta", [2], ONNX_DTYPE_FLOAT, [-0.1, 0.3]),
                OnnxTensor("mean", [2], ONNX_DTYPE_FLOAT, [0.5, 0.2]),
                OnnxTensor("var", [2], ONNX_DTYPE_FLOAT, [0.09, 0.0]),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 1, 4, 4])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 2, 5, 9])],
        )
        gir, ds = import_onnx(encode_onnx_model(OnnxModel(graph=g_bn)))
        self.assertEqual(gir.tensors["X"].shape, (1, 4, 4, 1))
        self.assertEqual(gir.tensors["X"].layout, "NHWC")
        self.assertEqual(len(gir.subgraphs[0].nodes), 1)
        cn = gir.subgraphs[0].nodes[0]
        self.assertEqual(cn.op_type, "Conv2D")
        # ONNX [pt=1, pl=2, pb=0, pr=3] -> GraphIR (pt=1, pb=0, pl=2, pr=3)
        self.assertEqual(cn.attrs["pads"], (1, 0, 2, 3))
        self.assertEqual(gir.tensors["Y"].shape, (1, 5, 9, 2))
        self.assertTrue(cn.attrs["bias_en"])
        w_folded = ds.float_tensors[cn.inputs[1]]
        b_folded = ds.float_tensors[cn.inputs[2]]
        # Channel 0: alpha=1.2/0.3=4.0, w'=1.0, b'=-2.10; Channel 1: dead var=0 protected by 1e-12 -> w'=0.0, b'=0.3
        self.assertAlmostEqual(w_folded[0], 1.0, places=6)
        self.assertAlmostEqual(b_folded[0], -2.1, places=6)
        self.assertAlmostEqual(w_folded[1], 0.0, places=6)
        self.assertAlmostEqual(b_folded[1], 0.3, places=6)

        # 2) DWConv + BN folding + FP64 exact equivalence vs unfolded Conv + BN
        c_ch = 4
        w_dw = _det_vals(c_ch * 1 * 3 * 3, seed=301, scale=0.4)
        gamma = [0.8, 1.1, 0.9, 1.3]
        beta = [0.1, -0.2, 0.05, 0.3]
        mean = [0.2, -0.1, 0.0, 0.4]
        var = [0.25, 0.49, 0.16, 0.64]
        g_dw = OnnxGraph(
            name="dwconv_bn",
            nodes=[
                OnnxNode(
                    "Conv",
                    ["X", "W_dw"],
                    ["dw_out"],
                    name="dw0",
                    attributes=self._conv_attrs(3, 3, pads_onnx=(1, 1, 1, 1), group=c_ch),
                ),
                OnnxNode(
                    "BatchNormalization",
                    ["dw_out", "g", "b", "m", "v"],
                    ["Y"],
                    name="bn_dw",
                    attributes={"epsilon": OnnxAttribute("epsilon", ATTR_FLOAT, f=1e-5)},
                ),
            ],
            initializers=[
                OnnxTensor("W_dw", [c_ch, 1, 3, 3], ONNX_DTYPE_FLOAT, w_dw),
                OnnxTensor("g", [c_ch], ONNX_DTYPE_FLOAT, gamma),
                OnnxTensor("b", [c_ch], ONNX_DTYPE_FLOAT, beta),
                OnnxTensor("m", [c_ch], ONNX_DTYPE_FLOAT, mean),
                OnnxTensor("v", [c_ch], ONNX_DTYPE_FLOAT, var),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, c_ch, 6, 6])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, c_ch, 6, 6])],
        )
        gir_dw, ds_dw = import_onnx(encode_onnx_model(OnnxModel(graph=g_dw)))
        self.assertEqual(len(gir_dw.subgraphs[0].nodes), 1)
        dwn = gir_dw.subgraphs[0].nodes[0]
        self.assertEqual(dwn.op_type, "DWConv")
        self.assertEqual(dwn.attrs["groups"], c_ch)
        self.assertEqual(dwn.attrs["acc_dtype"], "INT32")
        self.assertEqual(gir_dw.tensors[dwn.inputs[1]].shape, (3, 3, c_ch))
        # Compare FP64 folded output against manual unfolded DWConv + BN
        x_nhwc = _det_vals(1 * 6 * 6 * c_ch, seed=302, scale=1.0)
        y_folded = eval_graph_fp64(gir_dw, ds_dw, {"X": x_nhwc})["Y"]
        g_dw_unfolded = OnnxGraph(
            name="dw_only",
            nodes=[
                OnnxNode(
                    "Conv",
                    ["X", "W_dw"],
                    ["Y"],
                    name="dw0",
                    attributes=self._conv_attrs(3, 3, pads_onnx=(1, 1, 1, 1), group=c_ch),
                )
            ],
            initializers=[OnnxTensor("W_dw", [c_ch, 1, 3, 3], ONNX_DTYPE_FLOAT, w_dw)],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, c_ch, 6, 6])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, c_ch, 6, 6])],
        )
        gir_u, ds_u = import_onnx(encode_onnx_model(OnnxModel(graph=g_dw_unfolded)))
        y_raw_dw = eval_graph_fp64(gir_u, ds_u, {"X": x_nhwc})["Y"]
        y_ref = [
            gamma[i % c_ch] * (v - mean[i % c_ch]) / math.sqrt(var[i % c_ch] + 1e-5) + beta[i % c_ch]
            for i, v in enumerate(y_raw_dw)
        ]
        self.assertLess(max(abs(a - b) for a, b in zip(y_folded, y_ref)), 1e-6)

        # 3) Negative variance and NaN in BN MUST raise E_MID_QUANT_OVERFLOW
        for bad_var in ([-0.01, 0.1], [float("nan"), 0.1]):
            g_bad_bn = OnnxGraph(
                name="bad_bn",
                nodes=[
                    OnnxNode("Conv", ["X", "W"], ["c"], name="c0", attributes=self._conv_attrs(1, 1)),
                    OnnxNode("BatchNormalization", ["c", "g", "b", "m", "v"], ["Y"], name="bn_bad"),
                ],
                initializers=[
                    OnnxTensor("W", [2, 1, 1, 1], ONNX_DTYPE_FLOAT, [0.5, 0.5]),
                    OnnxTensor("g", [2], ONNX_DTYPE_FLOAT, [1.0, 1.0]),
                    OnnxTensor("b", [2], ONNX_DTYPE_FLOAT, [0.0, 0.0]),
                    OnnxTensor("m", [2], ONNX_DTYPE_FLOAT, [0.0, 0.0]),
                    OnnxTensor("v", [2], ONNX_DTYPE_FLOAT, bad_var),
                ],
                inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 1, 2, 2])],
                outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 2, 2, 2])],
            )
            with self.assertRaises(CompilerError) as ctx:
                import_onnx(encode_onnx_model(OnnxModel(graph=g_bad_bn)))
            self.assertEqual(ctx.exception.code, "E_MID_QUANT_OVERFLOW")

        # 4) Concat/Split axis=1 and axis=-3 map to NHWC axis=3
        g_cs = OnnxGraph(
            name="split_concat_ax",
            nodes=[
                OnnxNode("Split", ["X"], ["s0", "s1"], name="sp", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=-3)}),
                OnnxNode("Concat", ["s0", "s1"], ["Y"], name="cat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 8, 4, 4])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 8, 4, 4])],
        )
        gir_cs, ds_cs = import_onnx(encode_onnx_model(OnnxModel(graph=g_cs)))
        self.assertEqual(gir_cs.subgraphs[0].nodes[0].attrs["axis"], 3)
        self.assertEqual(gir_cs.subgraphs[0].nodes[1].attrs["axis"], 3)
        self.assertEqual(gir_cs.tensors["s0"].shape, (1, 4, 4, 4))
        x_cs = _det_vals(1 * 4 * 4 * 8, seed=303)
        y_cs = eval_graph_fp64(gir_cs, ds_cs, {"X": x_cs})["Y"]
        self.assertEqual(y_cs, x_cs)

    def test_resnet18_option_a_split_guard_and_counterexample_q_neg10_x_pos3(self) -> None:
        # 1) Mini ResNet-18: Stem Conv+BN+ReLU -> MaxPool -> BasicBlock(Conv1+BN+ReLU -> Conv2+BN -> Add(skip) -> ReLU) -> GAP -> Flatten -> FC
        c = 4
        w_stem = _det_vals(c * 3 * 3 * 3, seed=401, scale=0.3)
        w1 = _det_vals(c * c * 3 * 3, seed=402, scale=0.25)
        w2 = _det_vals(c * c * 3 * 3, seed=403, scale=0.25)
        w_fc = _det_vals(6 * c, seed=404, scale=0.3)
        g_res = OnnxGraph(
            name="mini_resnet18",
            nodes=[
                OnnxNode("Conv", ["X", "W_s"], ["s_c"], name="stem_conv", attributes=self._conv_attrs(3, 3, 2, 2, (1, 1, 1, 1))),
                OnnxNode("BatchNormalization", ["s_c", "g_s", "b_s", "m_s", "v_s"], ["s_bn"], name="stem_bn"),
                OnnxNode("Relu", ["s_bn"], ["s_r"], name="stem_relu"),
                OnnxNode(
                    "MaxPool",
                    ["s_r"],
                    ["mp_out"],
                    name="stem_mp",
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[2, 2]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                    },
                ),
                OnnxNode("Conv", ["mp_out", "W1"], ["b1_c1"], name="bb_conv1", attributes=self._conv_attrs(3, 3, 1, 1, (1, 1, 1, 1))),
                OnnxNode("BatchNormalization", ["b1_c1", "g1", "b1", "m1", "v1"], ["b1_bn1"], name="bb_bn1"),
                OnnxNode("Relu", ["b1_bn1"], ["b1_r1"], name="bb_relu1"),
                OnnxNode("Conv", ["b1_r1", "W2"], ["b1_c2"], name="bb_conv2", attributes=self._conv_attrs(3, 3, 1, 1, (1, 1, 1, 1))),
                OnnxNode("BatchNormalization", ["b1_c2", "g2", "b2", "m2", "v2"], ["b1_bn2"], name="bb_bn2"),
                OnnxNode("Add", ["b1_bn2", "mp_out"], ["b1_add"], name="bb_add"),
                OnnxNode("Relu", ["b1_add"], ["b1_out"], name="bb_post_relu"),
                OnnxNode("GlobalAveragePool", ["b1_out"], ["gap_out"], name="gap"),
                OnnxNode("Flatten", ["gap_out"], ["flat_out"], name="flat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}),
                OnnxNode("Gemm", ["flat_out", "W_fc", "B_fc"], ["Y"], name="fc", attributes={"transB": OnnxAttribute("transB", ATTR_INT, i=1)}),
            ],
            initializers=[
                OnnxTensor("W_s", [c, 3, 3, 3], ONNX_DTYPE_FLOAT, w_stem),
                OnnxTensor("g_s", [c], ONNX_DTYPE_FLOAT, [1.0] * c),
                OnnxTensor("b_s", [c], ONNX_DTYPE_FLOAT, [0.0] * c),
                OnnxTensor("m_s", [c], ONNX_DTYPE_FLOAT, [0.0] * c),
                OnnxTensor("v_s", [c], ONNX_DTYPE_FLOAT, [1.0] * c),
                OnnxTensor("W1", [c, c, 3, 3], ONNX_DTYPE_FLOAT, w1),
                OnnxTensor("g1", [c], ONNX_DTYPE_FLOAT, [1.0] * c),
                OnnxTensor("b1", [c], ONNX_DTYPE_FLOAT, [0.0] * c),
                OnnxTensor("m1", [c], ONNX_DTYPE_FLOAT, [0.0] * c),
                OnnxTensor("v1", [c], ONNX_DTYPE_FLOAT, [1.0] * c),
                OnnxTensor("W2", [c, c, 3, 3], ONNX_DTYPE_FLOAT, w2),
                OnnxTensor("g2", [c], ONNX_DTYPE_FLOAT, [1.0] * c),
                OnnxTensor("b2", [c], ONNX_DTYPE_FLOAT, [0.0] * c),
                OnnxTensor("m2", [c], ONNX_DTYPE_FLOAT, [0.0] * c),
                OnnxTensor("v2", [c], ONNX_DTYPE_FLOAT, [1.0] * c),
                OnnxTensor("W_fc", [6, c], ONNX_DTYPE_FLOAT, w_fc),
                OnnxTensor("B_fc", [6], ONNX_DTYPE_FLOAT, [0.05] * 6),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 3, 8, 8])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 6])],
        )
        gir, ds = import_onnx(encode_onnx_model(OnnxModel(graph=g_res)))
        part = partition_graph_acyclic(gir, self.cap_vision)
        # 100% single NPU subgraph (0 CPU fallback)
        self.assertEqual([sg.target for sg in part.subgraphs], ["NPU"])
        self.assertEqual(part.subgraphs[0].subgraph_id, "sg0_npu")

        fg, fds = fuse_graph(part, ds)
        nodes_by_out = {n.outputs[0]: n for n in fg.subgraphs[0].nodes}
        # bb_conv2 + bb_add fused with act_type="NONE" and res_add_en=True; bb_post_relu MUST stay separate!
        conv2_fused = nodes_by_out["b1_add"]
        post_relu = nodes_by_out["b1_out"]
        self.assertEqual(conv2_fused.op_type, "Conv2D")
        self.assertTrue(conv2_fused.attrs["res_add_en"])
        self.assertEqual(conv2_fused.attrs["act_type"], "NONE")
        self.assertEqual(post_relu.op_type, "Relu")
        self.assertEqual(post_relu.inputs, ("b1_add",))
        # FP64 equivalence before vs after fusion
        x_in = _det_vals(1 * 8 * 8 * 3, seed=405, scale=1.0)
        y_pre = eval_graph_fp64(part, ds, {"X": x_in})["Y"]
        y_post = eval_graph_fp64(fg, fds, {"X": x_in})["Y"]
        self.assertLess(max(abs(a - b) for a, b in zip(y_pre, y_post)), 1e-12)

        # 2) Exact Option A counterexample (q = -10, x = +3, zp = 0):
        #    True ReLU(-10 + 3) = 0; illegal Option A PPU(res=1, act=RELU) would compute ReLU(-10) + 3 = +3!
        g_ce = OnnxGraph(
            name="resnet_option_a_counterexample",
            nodes=[
                OnnxNode("Conv", ["X", "W", "B"], ["conv_out"], name="conv2", attributes=self._conv_attrs(1, 1)),
                OnnxNode("Add", ["conv_out", "X"], ["add_out"], name="res_add"),
                OnnxNode("Relu", ["add_out"], ["Y"], name="post_relu"),
            ],
            initializers=[
                OnnxTensor("W", [1, 1, 1, 1], ONNX_DTYPE_FLOAT, [-2.0]),
                OnnxTensor("B", [1], ONNX_DTYPE_FLOAT, [-4.0]),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 1, 1, 1])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 1, 1, 1])],
        )
        gir_ce, ds_ce = import_onnx(encode_onnx_model(OnnxModel(graph=g_ce)))
        fg_ce, fds_ce = fuse_graph(partition_graph_acyclic(gir_ce, self.cap_vision), ds_ce)
        self.assertEqual([n.op_type for n in fg_ce.subgraphs[0].nodes], ["Conv2D", "Relu"])
        self.assertEqual(fg_ce.subgraphs[0].nodes[0].attrs["act_type"], "NONE")
        self.assertTrue(fg_ce.subgraphs[0].nodes[0].attrs["res_add_en"])
        # Calibrate with [-127, +127] so s_X = s_Y = 1.0, z_C = 0 -> x=+3 gives q_conv = -2*3 - 4 = -10!
        qg_ce, qd_ce = quantize_graph(
            fg_ce,
            fds_ce,
            [{"X": [127.0]}, {"X": [-127.0]}, {"X": [3.0]}],
            QuantConfig(weight_granularity="per_tensor", act_symmetric=True, calib_method="minmax"),
        )
        res_ce = eval_graph_int8(qg_ce, qd_ce, {"X": [3]})
        self.assertEqual(res_ce["add_out"], [-7])  # q=-10 + x=+3 = -7 in L1
        self.assertEqual(res_ce["Y"], [0])         # VEC_MAX(-7, 0) = 0 (NOT +3!)

        # 3) Contrast: pre-residual ReLU(Conv(x)) + x legally fuses into single Conv2D(act=RELU, res=True)
        g_pre = OnnxGraph(
            name="pre_res_relu",
            nodes=[
                OnnxNode("Conv", ["X", "W", "B"], ["conv_out"], name="conv2", attributes=self._conv_attrs(1, 1)),
                OnnxNode("Relu", ["conv_out"], ["relu_out"], name="pre_relu"),
                OnnxNode("Add", ["relu_out", "X"], ["Y"], name="res_add"),
            ],
            initializers=[
                OnnxTensor("W", [1, 1, 1, 1], ONNX_DTYPE_FLOAT, [-2.0]),
                OnnxTensor("B", [1], ONNX_DTYPE_FLOAT, [-4.0]),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 1, 1, 1])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 1, 1, 1])],
        )
        fg_pre, fds_pre = fuse_graph(*import_onnx(encode_onnx_model(OnnxModel(graph=g_pre))))
        self.assertEqual(len(fg_pre.subgraphs[0].nodes), 1)
        self.assertEqual(fg_pre.subgraphs[0].nodes[0].attrs["act_type"], "RELU")
        self.assertTrue(fg_pre.subgraphs[0].nodes[0].attrs["res_add_en"])
        qg_pre, qd_pre = quantize_graph(
            fg_pre,
            fds_pre,
            [{"X": [127.0]}, {"X": [-127.0]}, {"X": [3.0]}],
            QuantConfig(weight_granularity="per_tensor", act_symmetric=True, calib_method="minmax"),
        )
        self.assertEqual(eval_graph_int8(qg_pre, qd_pre, {"X": [3]})["Y"], [3])  # ReLU(-10) + 3 = +3

    def test_yolov8s_backbone_sppf_panfpn_detect_head_partition_and_silu_residual(self) -> None:
        # Mini YOLOv8s: Stem -> C2f(Split + Bottleneck(Conv+BN+SiLU -> Conv+BN+SiLU -> Add) + Concat) ->
        #               SPPF(3x MaxPool5x5 + 4-way Concat) -> PAN-FPN(Resize 2x + Concat) ->
        #               Detect Head Conv1x1(bbox & cls) -> CPU Tail(Reshape -> Softmax -> Decode -> Sigmoid(3D) -> NMS)
        nodes: List[OnnxNode] = []
        inits: List[OnnxTensor] = []

        def _add_cbs(prefix: str, x: str, c_in: int, c_out: int, k: int, s: int, p: int, seed: int) -> str:
            w_name = f"{prefix}_w"
            inits.extend(
                [
                    OnnxTensor(w_name, [c_out, c_in, k, k], ONNX_DTYPE_FLOAT, _det_vals(c_out * c_in * k * k, seed, 0.25)),
                    OnnxTensor(f"{prefix}_g", [c_out], ONNX_DTYPE_FLOAT, [1.0] * c_out),
                    OnnxTensor(f"{prefix}_b", [c_out], ONNX_DTYPE_FLOAT, [0.02] * c_out),
                    OnnxTensor(f"{prefix}_m", [c_out], ONNX_DTYPE_FLOAT, [0.0] * c_out),
                    OnnxTensor(f"{prefix}_v", [c_out], ONNX_DTYPE_FLOAT, [1.0] * c_out),
                ]
            )
            nodes.extend(
                [
                    OnnxNode("Conv", [x, w_name], [f"{prefix}_c"], name=f"{prefix}_conv", attributes=self._conv_attrs(k, k, s, s, (p, p, p, p))),
                    OnnxNode("BatchNormalization", [f"{prefix}_c", f"{prefix}_g", f"{prefix}_b", f"{prefix}_m", f"{prefix}_v"], [f"{prefix}_bn"], name=f"{prefix}_bn"),
                    OnnxNode("Sigmoid", [f"{prefix}_bn"], [f"{prefix}_sig"], name=f"{prefix}_sig"),
                    OnnxNode("Mul", [f"{prefix}_bn", f"{prefix}_sig"], [f"{prefix}_out"], name=f"{prefix}_mul"),
                ]
            )
            return f"{prefix}_out"

        # Stem: (1, 3, 8, 8) -> (1, 8, 4, 4)
        p3_feat = _add_cbs("stem", "X", 3, 8, 3, 2, 1, 501)
        # C2f: Split(8->4+4) -> Bottleneck(Conv3x3+SiLU -> Conv3x3+SiLU -> Add) -> Concat(4+4+4=12) -> Conv1x1(12->8)
        nodes.append(OnnxNode("Split", [p3_feat], ["c2f_s0", "c2f_s1"], name="c2f_split", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
        bn1 = _add_cbs("bn_cv1", "c2f_s1", 4, 4, 3, 1, 1, 502)
        bn2 = _add_cbs("bn_cv2", bn1, 4, 4, 3, 1, 1, 503)
        nodes.append(OnnxNode("Add", [bn2, "c2f_s1"], ["bn_add"], name="bn_shortcut"))
        nodes.append(OnnxNode("Concat", ["c2f_s0", "c2f_s1", "bn_add"], ["c2f_cat"], name="c2f_concat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
        c2f_out = _add_cbs("c2f_cv2", "c2f_cat", 12, 8, 1, 1, 0, 504)
        # Downsample to P5 (1, 8, 2, 2) + SPPF (3x MaxPool5x5 s=1 p=2 + 4-way Concat)
        p5_in = _add_cbs("down", c2f_out, 8, 4, 3, 2, 1, 505)
        mp_attrs = {
            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[5, 5]),
            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[2, 2, 2, 2]),
        }
        nodes.extend(
            [
                OnnxNode("MaxPool", [p5_in], ["sppf_m1"], name="sppf_mp1", attributes=dict(mp_attrs)),
                OnnxNode("MaxPool", ["sppf_m1"], ["sppf_m2"], name="sppf_mp2", attributes=dict(mp_attrs)),
                OnnxNode("MaxPool", ["sppf_m2"], ["sppf_m3"], name="sppf_mp3", attributes=dict(mp_attrs)),
                OnnxNode("Concat", [p5_in, "sppf_m1", "sppf_m2", "sppf_m3"], ["sppf_cat"], name="sppf_concat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}),
            ]
        )
        sppf_out = _add_cbs("sppf_cv2", "sppf_cat", 16, 8, 1, 1, 0, 506)
        # PAN-FPN: Resize Nearest 2x (2x2 -> 4x4) + Concat with c2f_out (8+8=16)
        inits.append(OnnxTensor("up_scales", [4], ONNX_DTYPE_FLOAT, [1.0, 1.0, 2.0, 2.0]))
        nodes.extend(
            [
                OnnxNode(
                    "Resize",
                    [sppf_out, "", "up_scales"],
                    ["pan_up"],
                    name="pan_resize",
                    attributes={
                        "mode": OnnxAttribute("mode", ATTR_STRING, s=b"nearest"),
                        "coordinate_transformation_mode": OnnxAttribute("coordinate_transformation_mode", ATTR_STRING, s=b"asymmetric"),
                    },
                ),
                OnnxNode("Concat", ["pan_up", c2f_out], ["pan_cat"], name="pan_concat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}),
            ]
        )
        head_feat = _add_cbs("head_cv", "pan_cat", 16, 8, 3, 1, 1, 507)
        # Detect Head final Conv1x1 (bbox=16ch, cls=4ch, NO SiLU)
        inits.extend(
            [
                OnnxTensor("head_box_w", [16, 8, 1, 1], ONNX_DTYPE_FLOAT, _det_vals(16 * 8, 508, 0.2)),
                OnnxTensor("head_box_b", [16], ONNX_DTYPE_FLOAT, [0.01] * 16),
                OnnxTensor("head_cls_w", [4, 8, 1, 1], ONNX_DTYPE_FLOAT, _det_vals(4 * 8, 509, 0.2)),
                OnnxTensor("head_cls_b", [4], ONNX_DTYPE_FLOAT, [-0.05] * 4),
                OnnxTensor("box_shape", [3], ONNX_DTYPE_INT64, [1, 16, 16]),
                OnnxTensor("cls_shape", [3], ONNX_DTYPE_INT64, [1, 4, 16]),
            ]
        )
        nodes.extend(
            [
                OnnxNode("Conv", [head_feat, "head_box_w", "head_box_b"], ["p3_bbox"], name="detect_bbox", attributes=self._conv_attrs(1, 1)),
                OnnxNode("Conv", [head_feat, "head_cls_w", "head_cls_b"], ["p3_cls"], name="detect_cls", attributes=self._conv_attrs(1, 1)),
                # Tail CPU post-processing: DFL Reshape + Softmax + Decode + 3D Sigmoid(cls) + NMS
                OnnxNode("Reshape", ["p3_bbox", "box_shape"], ["box_3d"], name="dfl_reshape"),
                OnnxNode("Softmax", ["box_3d"], ["box_dfl"], name="dfl_softmax"),
                OnnxNode("Decode", ["box_dfl"], ["boxes"], name="dfl_decode"),
                OnnxNode("Reshape", ["p3_cls", "cls_shape"], ["cls_3d"], name="cls_reshape"),
                OnnxNode("Sigmoid", ["cls_3d"], ["cls_prob"], name="cls_sigmoid"),
                OnnxNode("NonMaxSuppression", ["boxes", "cls_prob"], ["dets"], name="nms"),
            ]
        )

        g_yolo = OnnxGraph(
            name="mini_yolov8s",
            nodes=nodes,
            initializers=inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 3, 8, 8])],
            outputs=[OnnxValueInfo("dets", ONNX_DTYPE_FLOAT, [1, 4, 16])],
        )
        gir, ds = import_onnx(encode_onnx_model(OnnxModel(graph=g_yolo)))
        part = partition_graph_acyclic(gir, self.cap_vision)
        # Strictly 2 acyclic subgraphs: sg0_npu (100% Backbone+SPPF+PAN-FPN+Detect Conv) -> sg1_cpu (DFL+Decode+NMS)
        self.assertEqual([sg.target for sg in part.subgraphs], ["NPU", "CPU"])
        self.assertEqual(part.subgraphs[0].subgraph_id, "sg0_npu")
        self.assertEqual(part.subgraphs[1].subgraph_id, "sg1_cpu")
        self.assertEqual(set(part.subgraphs[0].outputs), {"p3_bbox", "p3_cls"})
        self.assertEqual(
            {n.op_type for n in part.subgraphs[1].nodes},
            {"Reshape", "Softmax", "Decode", "Sigmoid", "NonMaxSuppression"},
        )

        # Without CAP_IM2COL (bit 5), vision ops MUST NOT enter NPU
        part_no_im2col = partition_graph_acyclic(gir, self.cap_int8_only)
        self.assertTrue(all(n.op_type != "Conv2D" for sg in part_no_im2col.subgraphs if sg.target == "NPU" for n in sg.nodes))

        # Fuse Layer B SiLU & verify YOLOv8s Bottleneck safe 3-stage mapping: Conv2(act=NONE,res=False) -> VecSfuLut(silu) -> ResidualAdd
        fg, fds = fuse_graph(part, ds)
        npu_nodes = fg.subgraphs[0].nodes
        self.assertFalse(any(n.op_type == "Sigmoid" for n in npu_nodes))
        self.assertFalse(any(n.op_type == "Mul" for n in npu_nodes))
        by_out = {n.outputs[0]: n for n in npu_nodes}
        bn_cv2_node = by_out["bn_cv2_bn"]
        bn_silu_node = by_out["bn_cv2_out"]
        bn_add_node = by_out["bn_add"]
        self.assertEqual(bn_cv2_node.op_type, "Conv2D")
        self.assertEqual(bn_cv2_node.attrs["act_type"], "NONE")
        self.assertFalse(bn_cv2_node.attrs["res_add_en"])
        self.assertEqual(bn_silu_node.op_type, "VecSfuLut")
        self.assertEqual(bn_silu_node.attrs["func_id"], "silu")
        self.assertEqual(bn_add_node.op_type, "ResidualAdd")

        # FP64 equivalence on NPU subgraph before vs after SiLU fusion
        x_in = _det_vals(1 * 8 * 8 * 3, seed=510, scale=1.0)
        pre_env = eval_graph_fp64(part, ds, {"X": x_in}, skip_cpu_subgraphs=True)
        post_env = eval_graph_fp64(fg, fds, {"X": x_in}, skip_cpu_subgraphs=True)
        for out_k in ("p3_bbox", "p3_cls"):
            self.assertLess(max(abs(a - b) for a, b in zip(pre_env[out_k], post_env[out_k])), 1e-12)

        # Quantize YOLOv8s with optional FP16 (0x8) Detect Head export & verify SPPF 0-requant Concat vs PAN-FPN requant Concat
        qg, qd = quantize_graph(
            fg,
            fds,
            [{"X": x_in}],
            QuantConfig(
                weight_granularity="per_channel",
                act_symmetric=False,
                calib_method="mse",
                fp16_output_nodes=("detect_bbox", "detect_cls"),
            ),
        )
        q_by_out = {n.outputs[0]: n for n in qg.subgraphs[0].nodes}
        # SPPF 4-way Concat shares exact (scale, zp) -> ZERO VecSfuLut(affine_requant) inserted & no requant_lut_ids!
        sppf_cat_node = q_by_out["sppf_cat"]
        self.assertNotIn("requant_lut_ids", sppf_cat_node.attrs)
        self.assertEqual(sppf_cat_node.inputs, ("down_out", "sppf_m1", "sppf_m2", "sppf_m3"))

        # Bug #6 regression: PAN-FPN cross-scale Concat([pan_up, c2f_out]) MUST materialize explicit VecSfuLut(affine_requant)
        # nodes before zero-compute Concat so every Concat input shares exact (dtype, scale, zp) with pan_cat!
        pan_cat_node = q_by_out["pan_concat" if "pan_concat" in q_by_out else "pan_cat"]
        self.assertNotIn("requant_lut_ids", pan_cat_node.attrs)
        pan_out_td = qg.tensors["pan_cat"]
        req_nodes_pan = [
            n for n in qg.subgraphs[0].nodes
            if n.op_type == "VecSfuLut" and n.attrs.get("func_id") == "affine_requant" and n.outputs[0] in pan_cat_node.inputs
        ]
        self.assertGreaterEqual(len(req_nodes_pan), 1)
        for rn in req_nodes_pan:
            self.assertEqual(rn.attrs["lut_table_bytes"], 256)
            self.assertIn(rn.attrs["lut_const_id"], qd.raw_bytes)
            self.assertEqual(len(qd.raw_bytes[rn.attrs["lut_const_id"]]), 256)
        for inp_t in pan_cat_node.inputs:
            self.assertEqual(qg.tensors[inp_t].dtype, pan_out_td.dtype)
            self.assertEqual(qg.tensors[inp_t].quant, pan_out_td.quant)
        # Verify eval_graph_int8 runs cleanly through materialized VecSfuLut(affine_requant) -> Concat & matches FP64
        sx_y = qg.tensors["X"].quant.scale[0]
        zx_y = qg.tensors["X"].quant.zero_point[0]
        x_q_y = [max(-128, min(127, int(round(v / sx_y)) + zx_y)) for v in x_in]
        q_env_y = eval_graph_int8(qg, qd, {"X": x_q_y}, skip_cpu_subgraphs=True)
        pan_deq = [(v - pan_out_td.quant.zero_point[0]) * pan_out_td.quant.scale[0] for v in q_env_y["pan_cat"]]
        pan_ref = post_env["pan_cat"]
        pan_cos = sum(a * b for a, b in zip(pan_ref, pan_deq)) / math.sqrt(
            sum(a * a for a in pan_ref) * sum(b * b for b in pan_deq)
        )
        self.assertGreater(pan_cos, 0.995)

        # Detect Head Conv1x1 exports FP16 (0x8), scale_is_fp16=True, quant_shift=0, quant=None
        for head_out in ("p3_bbox", "p3_cls"):
            hn = q_by_out[head_out]
            self.assertEqual(hn.attrs["out_dtype"], "FP16")
            self.assertEqual(hn.attrs["out_dtype_code"], int(DType.FP16))
            self.assertEqual(hn.attrs["out_dtype_code"], 0x8)
            self.assertNotEqual(hn.attrs["out_dtype_code"], int(DType.Q15))
            self.assertTrue(hn.attrs["scale_is_fp16"])
            self.assertEqual(hn.attrs["quant_shift"], 0)
            self.assertEqual(qg.tensors[head_out].dtype, "FP16")
            self.assertIsNone(qg.tensors[head_out].quant)
        # Verify multi-fanout Sigmoid stays VecSfuLut(sigmoid) + Mul (Guard G1)
        g_mf_sig = OnnxGraph(
            name="multi_fanout_sigmoid",
            nodes=[
                OnnxNode("Sigmoid", ["X"], ["s"], name="sig0"),
                OnnxNode("Mul", ["X", "s"], ["m"], name="mul0"),
                OnnxNode("Add", ["m", "s"], ["Y"], name="add0"),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 4, 2, 2])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 4, 2, 2])],
        )
        fg_mf, _ = fuse_graph(partition_graph_acyclic(*import_onnx(encode_onnx_model(OnnxModel(graph=g_mf_sig)))[:1], self.cap_vision), TensorDataStore())
        self.assertEqual([n.op_type for n in fg_mf.subgraphs[0].nodes], ["VecSfuLut", "Mul", "ResidualAdd"])
        self.assertEqual(fg_mf.subgraphs[0].nodes[0].attrs["func_id"], "sigmoid")

    def test_vision_quant_pad_val_isolation_dwconv_int32_uint8_and_fp16_tail(self) -> None:
        # Verify Conv2D/DWConv pad_val == act_zp & 0xFF vs MaxPool2d pad_val == q_min (INT8: 0x80 / UINT8: 0x00)
        c = 4
        w_conv = _det_vals(c * c * 3 * 3, seed=601, scale=0.25)
        w_dw = _det_vals(c * 1 * 3 * 3, seed=602, scale=0.25)
        g_iso = OnnxGraph(
            name="pad_isolation",
            nodes=[
                OnnxNode("Conv", ["X", "Wc"], ["c_out"], name="conv0", attributes=self._conv_attrs(3, 3, 1, 1, (1, 1, 1, 1))),
                OnnxNode("Conv", ["c_out", "Wdw"], ["dw_out"], name="dw0", attributes=self._conv_attrs(3, 3, 1, 1, (1, 1, 1, 1), group=c)),
                OnnxNode(
                    "MaxPool",
                    ["dw_out"],
                    ["Y"],
                    name="mp0",
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                    },
                ),
            ],
            initializers=[
                OnnxTensor("Wc", [c, c, 3, 3], ONNX_DTYPE_FLOAT, w_conv),
                OnnxTensor("Wdw", [c, 1, 3, 3], ONNX_DTYPE_FLOAT, w_dw),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, c, 4, 4])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, c, 4, 4])],
        )
        gir, ds = import_onnx(encode_onnx_model(OnnxModel(graph=g_iso)))
        fg, fds = fuse_graph(partition_graph_acyclic(gir, self.cap_vision), ds)
        # Strictly positive input -> asymmetric INT8 z_x == -128 (0x80), UINT8 z_x == 0
        x_pos = [0.5 + (i % 16) * 0.1 for i in range(1 * 4 * 4 * c)]
        # Also test strictly negative input so MaxPool2d boundary padding MUST NOT inject 0 or act_zp (+127)!
        x_neg = [-2.0 - (i % 10) * 0.2 for i in range(1 * 4 * 4 * c)]

        for act_dt, exp_mp_pad in (("INT8", 0x80), ("UINT8", 0x00)):
            qg, qd = quantize_graph(
                fg,
                fds,
                [{"X": x_pos}, {"X": x_neg}],
                QuantConfig(act_symmetric=False, act_dtype=act_dt, calib_method="minmax"),
            )
            conv_n, dw_n, mp_n = qg.subgraphs[0].nodes
            self.assertEqual(conv_n.attrs["pad_val"], conv_n.attrs["act_zp"] & 0xFF)
            self.assertEqual(dw_n.attrs["pad_val"], dw_n.attrs["act_zp"] & 0xFF)
            self.assertEqual(dw_n.attrs["acc_dtype"], "INT32")
            self.assertEqual(mp_n.attrs["pad_val_policy"], "q_min")
            self.assertEqual(mp_n.attrs["pad_val"], exp_mp_pad)
            self.assertEqual(mp_n.attrs["pad_val_override"], exp_mp_pad)

        # Standalone MaxPool2d on strictly negative tensor: act_zp = +127 (0x7F) for INT8, yet pad_val MUST be 0x80!
        g_mp_neg = OnnxGraph(
            name="mp_all_neg",
            nodes=[
                OnnxNode(
                    "MaxPool",
                    ["X"],
                    ["Y"],
                    name="mp_neg",
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                    },
                )
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 1, 3, 3])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 1, 3, 3])],
        )
        gir_mp, ds_mp = import_onnx(encode_onnx_model(OnnxModel(graph=g_mp_neg)))
        qg_mp, qd_mp = quantize_graph(
            gir_mp,
            ds_mp,
            [{"X": [-3.0, -2.5, -2.0, -4.0, -3.5, -1.5, -5.0, -4.5, -1.0]}],
            QuantConfig(act_symmetric=False, act_dtype="INT8", calib_method="minmax"),
        )
        mp_node = qg_mp.subgraphs[0].nodes[0]
        self.assertEqual(mp_node.attrs["act_zp"], 127)
        self.assertEqual(mp_node.attrs["pad_val"], 0x80)  # Strictly q_min, NOT 0x7F!
        sx = qg_mp.tensors["X"].quant.scale[0]
        zx = qg_mp.tensors["X"].quant.zero_point[0]
        x_vals = [-3.0, -2.5, -2.0, -4.0, -3.5, -1.5, -5.0, -4.5, -1.0]
        x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_vals]
        y_q = eval_graph_int8(qg_mp, qd_mp, {"X": x_q})["Y"]
        # Top-left corner window has {-3.0, -2.5, -4.0, -3.5}; max must be -2.5 (< 0), NOT 0.0 (q=127)!
        self.assertLess((y_q[0] - zx) * sx, -2.4)

        # FP16 (0x8) tail numerical fidelity check vs FP64 reference
        g_fp16 = OnnxGraph(
            name="conv_fp16_tail",
            nodes=[OnnxNode("Conv", ["X", "W", "B"], ["Y"], name="head_conv", attributes=self._conv_attrs(1, 1))],
            initializers=[
                OnnxTensor("W", [4, 4, 1, 1], ONNX_DTYPE_FLOAT, _det_vals(16, 603, 0.5)),
                OnnxTensor("B", [4], ONNX_DTYPE_FLOAT, [0.2, -0.3, 0.5, -0.1]),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 4, 2, 2])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 4, 2, 2])],
        )
        gir_f16, ds_f16 = import_onnx(encode_onnx_model(OnnxModel(graph=g_fp16)))
        x_f16 = _det_vals(16, 604, 1.5)
        qg_f16, qd_f16 = quantize_graph(
            gir_f16,
            ds_f16,
            [{"X": x_f16}],
            QuantConfig(act_symmetric=False, calib_method="minmax", fp16_output_nodes=("head_conv",)),
        )
        sx16 = qg_f16.tensors["X"].quant.scale[0]
        zx16 = qg_f16.tensors["X"].quant.zero_point[0]
        x_q16 = [max(-128, min(127, int(round(v / sx16)) + zx16)) for v in x_f16]
        y_ref_f64 = eval_graph_fp64(gir_f16, ds_f16, {"X": x_f16})["Y"]
        y_out_f16 = eval_graph_int8(qg_f16, qd_f16, {"X": x_q16})["Y"]
        dot = sum(a * b for a, b in zip(y_ref_f64, y_out_f16))
        cos = dot / math.sqrt(sum(a * a for a in y_ref_f64) * sum(b * b for b in y_out_f16))
        self.assertGreater(cos, 0.999)

    def test_lut_256_entry_zero_ulp_table_6_5_and_two_level_constblob_dedup(self) -> None:
        # 1) Exact LLD Table 6-5 byte-for-byte check: SiLU INT8->INT8 (s_in=0.05, z_in=0 -> s_out=0.026, z_out=-117)
        lut_silu = generate_lut_256("silu", "INT8", 0.05, 0, 0.026, -117)
        self.assertEqual(len(lut_silu), 256)
        self.assertEqual(lut_silu[0x80], 0x8B)  # q_in=-128 -> -117
        self.assertEqual(lut_silu[0xE6], 0x80)  # q_in=-26  -> -128 (SiLU valley)
        self.assertEqual(lut_silu[0x00], 0x8B)  # q_in=0    -> -117
        self.assertEqual(lut_silu[0x28], 0xCF)  # q_in=+40  -> -49
        self.assertEqual(lut_silu[0x7F], 0x7F)  # q_in=+127 -> +127

        # 2) Exhaustive 256-codeword 0-ULP verification for INT8 and UINT8 across unary functions
        for dt, q_lo, q_hi, z_in, z_out in (("INT8", -128, 127, -15, -117), ("UINT8", 0, 255, 42, 12)):
            for fid in ("silu", "sigmoid", "relu", "hardswish", "gelu", "mish", "affine_requant"):
                lut = generate_lut_256(fid, dt, 0.04, z_in, 0.03, z_out)
                self.assertEqual(len(lut), 256)
                for q_in in range(q_lo, q_hi + 1):
                    idx = q_in & 0xFF
                    raw_out = lut[idx]
                    q_hw = raw_out if dt == "UINT8" else (raw_out - 256 if raw_out >= 128 else raw_out)
                    x_real = 0.04 * (q_in - z_in)
                    y_real = eval_unary_lut_fp64(fid, x_real)
                    q_ref = max(q_lo, min(q_hi, int(round(y_real / 0.03 + z_out))))
                    self.assertEqual(q_hw, q_ref, f"ULP mismatch on {fid}/{dt} q_in={q_in}")

        # 3) Two-level ConstBlob dedup: Level-1 param key (-0.0 == +0.0) & Level-2 SHA-256 content-hash merge
        pool = LutDedupPool()
        id1, b1 = pool.get_or_create("silu", "INT8", 0.05, 0, 0.026, -117)
        id2, b2 = pool.get_or_create("silu", "INT8", 0.05, 0, 0.026, -117)
        # Perturb s_out by 1e-13 -> distinct f64_bits (misses Level-1) but identical 256 B -> merges at Level-2 SHA-256!
        id3, b3 = pool.get_or_create("silu", "INT8", 0.05, 0, 0.026 + 1e-13, -117)
        self.assertEqual(id1, id2)
        self.assertEqual(id1, id3)
        self.assertEqual(b1, b2)
        self.assertEqual(b1, b3)
        self.assertTrue(id1.startswith("lut_"))
        self.assertEqual(pool.unique_count, 1)
        self.assertEqual(pool.total_requests, 3)

        # 4) End-to-end graph dedup: two identical QAT SiLU branches share 1 single 256 B ConstBlob entry & 0-ULP eval
        g_dup_silu = OnnxGraph(
            name="dup_silu_graph",
            nodes=[
                OnnxNode("QuantizeLinear", ["X", "s_in", "z_in"], ["xq"], name="q_x"),
                OnnxNode("DequantizeLinear", ["xq", "s_in", "z_in"], ["xdq"], name="dq_x"),
                OnnxNode("Sigmoid", ["xdq"], ["s1"], name="sig1"),
                OnnxNode("Mul", ["xdq", "s1"], ["y1_raw"], name="mul1"),
                OnnxNode("QuantizeLinear", ["y1_raw", "s_out", "z_out"], ["y1q"], name="q_y1"),
                OnnxNode("DequantizeLinear", ["y1q", "s_out", "z_out"], ["Y1"], name="dq_y1"),
                OnnxNode("Sigmoid", ["xdq"], ["s2"], name="sig2"),
                OnnxNode("Mul", ["s2", "xdq"], ["y2_raw"], name="mul2"),
                OnnxNode("QuantizeLinear", ["y2_raw", "s_out", "z_out"], ["y2q"], name="q_y2"),
                OnnxNode("DequantizeLinear", ["y2q", "s_out", "z_out"], ["Y2"], name="dq_y2"),
            ],
            initializers=[
                OnnxTensor("s_in", [], ONNX_DTYPE_FLOAT, [0.05]),
                OnnxTensor("z_in", [], ONNX_DTYPE_INT8, [0]),
                OnnxTensor("s_out", [], ONNX_DTYPE_FLOAT, [0.026]),
                OnnxTensor("z_out", [], ONNX_DTYPE_INT8, [-117]),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 4, 2, 2])],
            outputs=[
                OnnxValueInfo("Y1", ONNX_DTYPE_FLOAT, [1, 4, 2, 2]),
                OnnxValueInfo("Y2", ONNX_DTYPE_FLOAT, [1, 4, 2, 2]),
            ],
        )
        gir_ds, ds_ds = import_onnx(encode_onnx_model(OnnxModel(graph=g_dup_silu)))
        fg_ds, fds_ds = fuse_graph(partition_graph_acyclic(gir_ds, self.cap_vision), ds_ds)
        self.assertEqual([n.op_type for n in fg_ds.subgraphs[0].nodes], ["VecSfuLut", "VecSfuLut"])
        qg_ds, qd_ds = quantize_graph(fg_ds, fds_ds, [])
        n_a, n_b = qg_ds.subgraphs[0].nodes
        self.assertEqual(n_a.attrs["lut_const_id"], n_b.attrs["lut_const_id"])
        lut_keys = [k for k in qd_ds.raw_bytes if k.startswith("lut_")]
        self.assertEqual(len(lut_keys), 1)
        self.assertEqual(len(qd_ds.raw_bytes[lut_keys[0]]), 256)
        # Verify 0-ULP execution via eval_graph_int8
        q_in_vec = [-128, -26, 0, 40, 127] + [0] * 11
        out_env = eval_graph_int8(qg_ds, qd_ds, {"X": q_in_vec})
        self.assertEqual(out_env["Y1"][:5], [-117, -128, -117, -49, 127])
        self.assertEqual(out_env["Y1"], out_env["Y2"])

    def test_numpy_fast_path_parity_with_pure_python_fallback(self) -> None:
        """Verify optional NumPy FP64 fast path matches pure-Python fallback to < 1e-12 across vision ops & quantizer."""
        import sw.compiler.frontend.onnx_importer as oi
        import sw.compiler.midend.graph_interpreter as gi
        import sw.compiler.midend.quantizer as qm

        if gi._np is None:
            self.skipTest("NumPy not installed in this Python environment")

        # Multi-op vision graph: Conv2D -> DWConv -> MaxPool2d -> Resize(linear) -> Sigmoid+Mul(SiLU) -> GAP -> Flatten -> Linear
        c = 4
        g_ops = OnnxGraph(
            name="np_parity_vision",
            nodes=[
                OnnxNode("Conv", ["X", "Wc", "Bc"], ["c_out"], name="c0", attributes=self._conv_attrs(3, 3, 1, 1, (1, 1, 1, 1))),
                OnnxNode("Conv", ["c_out", "Wdw", "Bdw"], ["dw_out"], name="dw0", attributes=self._conv_attrs(3, 3, 1, 1, (1, 1, 1, 1), group=c)),
                OnnxNode(
                    "MaxPool",
                    ["dw_out"],
                    ["mp_out"],
                    name="mp0",
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[2, 2]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[2, 2]),
                    },
                ),
                OnnxNode(
                    "Resize",
                    ["mp_out", "", "up_sc"],
                    ["rs_out"],
                    name="rs0",
                    attributes={
                        "mode": OnnxAttribute("mode", ATTR_STRING, s=b"linear"),
                        "coordinate_transformation_mode": OnnxAttribute("coordinate_transformation_mode", ATTR_STRING, s=b"half_pixel"),
                    },
                ),
                OnnxNode("Sigmoid", ["rs_out"], ["sig_out"], name="sig0"),
                OnnxNode("Mul", ["rs_out", "sig_out"], ["silu_out"], name="mul0"),
                OnnxNode("GlobalAveragePool", ["silu_out"], ["gap_out"], name="gap0"),
                OnnxNode("Flatten", ["gap_out"], ["fl_out"], name="fl0", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}),
                OnnxNode("Gemm", ["fl_out", "Wfc", "Bfc"], ["Y"], name="fc0", attributes={"transB": OnnxAttribute("transB", ATTR_INT, i=1)}),
            ],
            initializers=[
                OnnxTensor("Wc", [c, 3, 3, 3], ONNX_DTYPE_FLOAT, _det_vals(c * 3 * 9, 701, 0.3)),
                OnnxTensor("Bc", [c], ONNX_DTYPE_FLOAT, [0.1, -0.2, 0.05, 0.15]),
                OnnxTensor("Wdw", [c, 1, 3, 3], ONNX_DTYPE_FLOAT, _det_vals(c * 9, 702, 0.3)),
                OnnxTensor("Bdw", [c], ONNX_DTYPE_FLOAT, [-0.05, 0.1, -0.1, 0.02]),
                OnnxTensor("up_sc", [4], ONNX_DTYPE_FLOAT, [1.0, 1.0, 2.0, 2.0]),
                OnnxTensor("Wfc", [5, c], ONNX_DTYPE_FLOAT, _det_vals(5 * c, 703, 0.4)),
                OnnxTensor("Bfc", [5], ONNX_DTYPE_FLOAT, [0.02] * 5),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 3, 4, 4])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 5])],
        )
        blob = encode_onnx_model(OnnxModel(graph=g_ops))
        x_in = _det_vals(1 * 4 * 4 * 3, 704, 1.2)

        gir_np, ds_np = import_onnx(blob)
        fg_np, fds_np = fuse_graph(partition_graph_acyclic(gir_np, self.cap_vision), ds_np)
        env_np = eval_graph_fp64(fg_np, fds_np, {"X": x_in})
        qg_np, qd_np = quantize_graph(fg_np, fds_np, [{"X": x_in}], QuantConfig(calib_method="mse", act_symmetric=False))

        orig_gi, orig_qm, orig_oi = gi._np, qm._np, oi._np
        try:
            gi._np = qm._np = oi._np = None
            gir_py, ds_py = import_onnx(blob)
            fg_py, fds_py = fuse_graph(partition_graph_acyclic(gir_py, self.cap_vision), ds_py)
            env_py = eval_graph_fp64(fg_py, fds_py, {"X": x_in})
            qg_py, qd_py = quantize_graph(fg_py, fds_py, [{"X": x_in}], QuantConfig(calib_method="mse", act_symmetric=False))
        finally:
            gi._np, qm._np, oi._np = orig_gi, orig_qm, orig_oi

        for tname in ("c_out", "dw_out", "mp_out", "rs_out", "silu_out", "gap_out", "Y"):
            self.assertIsInstance(env_np[tname], list)
            max_err = max(abs(a - b) for a, b in zip(env_np[tname], env_py[tname]))
            self.assertLess(max_err, 1e-12, f"NumPy vs PurePy mismatch on {tname}: {max_err}")
        for tname, td in qg_np.tensors.items():
            if td.quant is not None:
                self.assertEqual(td.quant.zero_point, qg_py.tensors[tname].quant.zero_point)
                for s_a, s_b in zip(td.quant.scale, qg_py.tensors[tname].quant.scale):
                    self.assertAlmostEqual(s_a, s_b, places=12)
        for k, vals in qd_np.int_tensors.items():
            self.assertEqual(vals, qd_py.int_tensors[k])


if __name__ == "__main__":
    unittest.main()
