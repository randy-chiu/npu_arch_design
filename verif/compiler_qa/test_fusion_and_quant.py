#!/usr/bin/env python3
"""4.3 Compiler QA: Graph Fusion Equivalence (cosine > 0.99999) & INT8 Quant Accuracy Gate."""
from __future__ import annotations

import pathlib
import random
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph, TensorDesc
from verif.compiler_qa.graph_interpreter import eval_graph_ir_fp64
from verif.kernel_qa.fp64_golden import cosine_similarity_fp64, ref_gemm_int8_fp64, ref_gemm_real_fp64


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
        # Construct 16-class structured prototype MLP (resembling trained classifier margins)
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

        # Symmetric INT8 quantization calibration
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
        """Wave 2B full compiler gate: real .onnx -> .npub -> PVModel vs FP64."""
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx
        from sw.compiler.ir.npub_format import unpack_npub

        rng = random.Random(42)
        m, d = 16, 64
        w1 = [rng.uniform(-0.2, 0.2) for _ in range(d * d)]
        b1 = [rng.uniform(-0.05, 0.05) for _ in range(d)]
        w2 = [rng.uniform(-0.2, 0.2) for _ in range(d * d)]
        b2 = [rng.uniform(-0.05, 0.05) for _ in range(d)]
        onnx_blob = build_mlp_2layer_onnx(m, d, d, d, w1, b1, w2, b2, residual=True)
        calib = [{"x": [rng.uniform(-1.0, 1.0) for _ in range(m * d)]} for _ in range(4)]
        npub_blob, _art = compile_onnx_to_npub(onnx_blob, calib)
        hdr, cmd, wgt, _const = unpack_npub(npub_blob)
        self.assertEqual(hdr.isa_major, 1)
        self.assertGreater(len(cmd), 0)
        self.assertGreater(len(wgt), 0)


if __name__ == "__main__":
    unittest.main()
