#!/usr/bin/env python3
"""Phase 2A-2 Vision CNN, OPT-EVAL-AI-LOOP Auto-Tuning & CAP_IM2COL System E2E Blind QA Suite.

Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
Sections: §6.2, §8.1, §8.2, §8.3, §8.4, §8.5, §8.6
Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py, sw/kernels/tactic_cost_cache.py

Implements 1:1 all 8 frozen Phase 2A-2 system E2E test cases from `verif/docs/4.4_sys_e2e_qa_lld.md`
Table 6-3 & Ch. 8 without bypassing the real disk `.onnx -> npuc CLI -> .npub -> Host C Runtime ->
PVBackend / Verilator RTL (K0=8/4/2)` deployment chain:
  - TC-E2E-V01: ResNet-18 INT8 Option A residual split audit + PV == RTL(K0=8/4/2) 0-ULP + 0xDE guard
  - TC-E2E-V02: ResNet-18 INT8 strictly independent raw-ONNX FP32 accuracy gate (Cos >= 0.995, SQNR >= 20 dB)
  - TC-E2E-V03: YOLOv8s INT8 full-topology scaled smoke (Stem+C2f+SPPF+PAN-FPN+4-out Detect Head FP16/INT8),
                single NPU subgraph zero mid-graph CPU fallback, PV == RTL(K0=8/4/2) 0-ULP, EXT_BASE[5] 64B
                alignment + 0xDE, independent FP32 SQNR/Cosine & Host CPU DFL+Decode+NMS (IoU >= 0.95, |Δconf| <= 0.03)
  - TC-E2E-V04: YOLOv8s INT8 640x640 full architectural topology zero mid-graph CPU fallback + Detect Head
                FP16 (0x8, never 0x4 Q15) 64ch/80ch slice PV == RTL(K0=8/4/2) 0-ULP & SQNR >= 24 dB + 4T MFU >= 55%
  - TC-E2E-V05: GEN1_4T Roofline/CA MFU >= 55% (58%-68%) + 7 Phase 2A-2 visual slices CA vs Verilator RTL
                calibration gate (MAE <= 5%, Max <= 10%)
  - TC-E2E-TUNE-01: OPT-EVAL-AI-LOOP (`eval_kernel.py --tactic-module --write-cache -> npuc --cost-cache ->
                Host C Runtime PV/RTL`) 0-ULP equivalence, genuine RTL/CA speedup & timestamp_utc SHA-256 determinism
  - TC-E2E-TUNE-02: TacticCostCache missing / corrupt / schema-mismatch / stale-hash / poisoned safe Level-1
                fallback + structured warnings + 100% tournament refusal of tail-corrupting plugin candidates
  - TC-E2E-TUNE-03: Host C Runtime `CAP_IM2COL (0x20)` negative capability gate (`hw_cap=0x01/0x00` ->
                `NPU_ERR_CAP_MISMATCH (-3)` with 0 alloc/submit + same 0x01 ctx MLP 0-ULP + native 0x21 vision 0-ULP)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.backend.codegen import compile_onnx_to_npub
from sw.compiler.frontend.onnx_importer import import_onnx
from sw.compiler.frontend.onnx_proto import (
    ATTR_FLOAT,
    ATTR_INT,
    ATTR_INTS,
    ATTR_STRING,
    ONNX_DTYPE_FLOAT,
    OnnxAttribute,
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    decode_onnx_bytes,
    decode_onnx_file,
    encode_onnx_model,
)
from sw.compiler.frontend.partitioner import CapabilityTable, partition_graph_acyclic
from sw.compiler.ir.npu_isa_v1 import CsrId
from sw.compiler.ir.npub_format import unpack_npub
from sw.compiler.isa_spec import IsaSpec
from sw.compiler.midend.graph_interpreter import eval_graph_int8
from sw.compiler.midend.quantizer import QuantConfig
from verif.ca_model import CaModel
from verif.ca_model.roofline import compute_roofline, project_yolov8s_int8_4t
from verif.e2e.fixtures.gen_e2e_fixtures import FIXTURES_DIR, det_floats
from verif.e2e.test_drv_robustness import build_robustness_sim_binary
from verif.e2e.test_wp15b_runtime_integration import build_runtime_e2e_binary

PYTHON_BIN = "/opt/homebrew/bin/python3" if pathlib.Path("/opt/homebrew/bin/python3").is_file() else sys.executable
PV_WORKER_PY = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"
EVAL_KERNEL_PY = REPO_ROOT / "scripts" / "eval_kernel.py"


def _env() -> Dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _cosine_sqnr_db(ref: Sequence[float], got: Sequence[float]) -> Tuple[float, float]:
    """Compute (cosine_similarity, SQNR_dB) in FP64 between independent FP32 reference and NPU output."""
    assert len(ref) == len(got) and len(ref) > 0
    dot = 0.0
    n_ref = 0.0
    n_got = 0.0
    err2 = 0.0
    for r, g in zip(ref, got):
        rf = float(r)
        gf = float(g)
        dot += rf * gf
        n_ref += rf * rf
        n_got += gf * gf
        d = rf - gf
        err2 += d * d
    cos = dot / (math.sqrt(n_ref) * math.sqrt(n_got)) if (n_ref > 0.0 and n_got > 0.0) else 0.0
    if err2 <= 1e-30:
        sqnr = 120.0
    elif n_ref <= 1e-30:
        sqnr = 0.0
    else:
        sqnr = 10.0 * math.log10(n_ref / err2)
    return cos, sqnr


def _nhwc_to_nchw(vals: Sequence[float], n: int, h: int, w: int, c: int) -> List[float]:
    out = [0.0] * (n * c * h * w)
    for bi in range(n):
        for hi in range(h):
            for wi in range(w):
                for ci in range(c):
                    out[((bi * c + ci) * h + hi) * w + wi] = float(vals[((bi * h + hi) * w + wi) * c + ci])
    return out


def _nchw_to_nhwc(vals: Sequence[float], n: int, c: int, h: int, w: int) -> List[float]:
    out = [0.0] * (n * h * w * c)
    for bi in range(n):
        for hi in range(h):
            for wi in range(w):
                for ci in range(c):
                    out[((bi * h + hi) * w + wi) * c + ci] = float(vals[((bi * c + ci) * h + hi) * w + wi])
    return out


def _eval_vision_onnx_fp32_independent(
    onnx_path: pathlib.Path,
    x_nhwc: Sequence[float],
) -> Dict[str, Tuple[Tuple[int, ...], List[float]]]:
    """Strictly independent pure-Python IEEE-754 FP32 reference evaluator directly on disk `.onnx`.

    Zero imports from `sw.compiler.midend`, `sw.kernels`, or `verif.pv_model`.
    Takes 4D NHWC input `x_nhwc`, executes standard ONNX NCHW ops in FP32, and returns
    `{output_name: (nhwc_shape, nhwc_fp32_values)}`.
    """
    model = decode_onnx_file(str(onnx_path))
    tensors: Dict[str, Tuple[List[int], List[float]]] = {}
    for init in model.graph.initializers:
        tensors[init.name] = (list(init.dims), [_f32(float(v)) for v in init.values])

    inp_vi = model.graph.inputs[0]
    n_b, c_in, h_in, w_in = [int(d) for d in inp_vi.dims]
    tensors[inp_vi.name] = (
        [n_b, c_in, h_in, w_in],
        [_f32(v) for v in _nhwc_to_nchw(x_nhwc, n_b, h_in, w_in, c_in)],
    )

    for node in model.graph.nodes:
        op = node.op_type
        if op == "Conv":
            x_dims, x_vals = tensors[node.inputs[0]]
            w_dims, w_vals = tensors[node.inputs[1]]
            b_vals = tensors[node.inputs[2]][1] if len(node.inputs) >= 3 and node.inputs[2] else None
            nb, ci, hi, wi = x_dims
            co, ci_g, kh, kw = w_dims
            group = int(node.attributes["group"].i) if "group" in node.attributes else 1
            strides = list(node.attributes["strides"].ints) if "strides" in node.attributes else [1, 1]
            pads = list(node.attributes["pads"].ints) if "pads" in node.attributes else [0, 0, 0, 0]
            dils = list(node.attributes["dilations"].ints) if "dilations" in node.attributes else [1, 1]
            sh, sw = int(strides[0]), int(strides[1])
            pt, pl, pb, pr = int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3])
            dh, dw = int(dils[0]), int(dils[1])
            ho = (hi + pt + pb - dh * (kh - 1) - 1) // sh + 1
            wo = (wi + pl + pr - dw * (kw - 1) - 1) // sw + 1
            co_per_g = co // group
            out = [0.0] * (nb * co * ho * wo)
            for bi in range(nb):
                for oc in range(co):
                    g = oc // co_per_g
                    ic_start = g * ci_g
                    bias_v = b_vals[oc] if b_vals is not None else 0.0
                    for oh in range(ho):
                        for ow in range(wo):
                            acc = float(bias_v)
                            for ic_l in range(ci_g):
                                ic = ic_start + ic_l
                                for r in range(kh):
                                    ih = oh * sh + r * dh - pt
                                    if ih < 0 or ih >= hi:
                                        continue
                                    for s in range(kw):
                                        iw = ow * sw + s * dw - pl
                                        if iw < 0 or iw >= wi:
                                            continue
                                        xv = x_vals[((bi * ci + ic) * hi + ih) * wi + iw]
                                        wv = w_vals[((oc * ci_g + ic_l) * kh + r) * kw + s]
                                        acc += float(xv) * float(wv)
                            out[((bi * co + oc) * ho + oh) * wo + ow] = _f32(acc)
            tensors[node.outputs[0]] = ([nb, co, ho, wo], out)

        elif op == "BatchNormalization":
            x_dims, x_vals = tensors[node.inputs[0]]
            gamma = tensors[node.inputs[1]][1]
            beta = tensors[node.inputs[2]][1]
            mean = tensors[node.inputs[3]][1]
            var = tensors[node.inputs[4]][1]
            eps = float(node.attributes["epsilon"].f) if "epsilon" in node.attributes else 1e-5
            nb, cc, hh, ww = x_dims
            out = [0.0] * len(x_vals)
            for bi in range(nb):
                for ci in range(cc):
                    inv_std = 1.0 / math.sqrt(float(var[ci]) + eps)
                    g_c, b_c, m_c = float(gamma[ci]), float(beta[ci]), float(mean[ci])
                    base = (bi * cc + ci) * hh * ww
                    for p in range(hh * ww):
                        out[base + p] = _f32(g_c * (float(x_vals[base + p]) - m_c) * inv_std + b_c)
            tensors[node.outputs[0]] = (list(x_dims), out)

        elif op == "Relu":
            dims, vals = tensors[node.inputs[0]]
            tensors[node.outputs[0]] = (list(dims), [_f32(v if v > 0.0 else 0.0) for v in vals])

        elif op == "Sigmoid":
            dims, vals = tensors[node.inputs[0]]
            tensors[node.outputs[0]] = (
                list(dims),
                [_f32(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(v)))))) for v in vals],
            )

        elif op == "Mul":
            dims, a = tensors[node.inputs[0]]
            _, b = tensors[node.inputs[1]]
            tensors[node.outputs[0]] = (list(dims), [_f32(float(x) * float(y)) for x, y in zip(a, b)])

        elif op == "Add":
            dims, a = tensors[node.inputs[0]]
            _, b = tensors[node.inputs[1]]
            tensors[node.outputs[0]] = (list(dims), [_f32(float(x) + float(y)) for x, y in zip(a, b)])

        elif op == "MaxPool":
            x_dims, x_vals = tensors[node.inputs[0]]
            nb, cc, hi, wi = x_dims
            ks = list(node.attributes["kernel_shape"].ints)
            strides = list(node.attributes["strides"].ints) if "strides" in node.attributes else [1, 1]
            pads = list(node.attributes["pads"].ints) if "pads" in node.attributes else [0, 0, 0, 0]
            kh, kw = int(ks[0]), int(ks[1])
            sh, sw = int(strides[0]), int(strides[1])
            pt, pl, pb, pr = int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3])
            ho = (hi + pt + pb - kh) // sh + 1
            wo = (wi + pl + pr - kw) // sw + 1
            out = [0.0] * (nb * cc * ho * wo)
            for bi in range(nb):
                for ci in range(cc):
                    for oh in range(ho):
                        for ow in range(wo):
                            best = -1e38
                            for r in range(kh):
                                ih = oh * sh + r - pt
                                if ih < 0 or ih >= hi:
                                    continue
                                for s in range(kw):
                                    iw = ow * sw + s - pl
                                    if iw < 0 or iw >= wi:
                                        continue
                                    v = float(x_vals[((bi * cc + ci) * hi + ih) * wi + iw])
                                    if v > best:
                                        best = v
                            out[((bi * cc + ci) * ho + oh) * wo + ow] = _f32(best)
            tensors[node.outputs[0]] = ([nb, cc, ho, wo], out)

        elif op == "Resize":
            x_dims, x_vals = tensors[node.inputs[0]]
            scales = tensors[node.inputs[2]][1]
            nb, cc, hi, wi = x_dims
            sh_f, sw_f = float(scales[2]), float(scales[3])
            ho, wo = int(math.floor(hi * sh_f)), int(math.floor(wi * sw_f))
            out = [0.0] * (nb * cc * ho * wo)
            for bi in range(nb):
                for ci in range(cc):
                    for oh in range(ho):
                        ih = min(hi - 1, int(math.floor(oh / sh_f)))
                        for ow in range(wo):
                            iw = min(wi - 1, int(math.floor(ow / sw_f)))
                            out[((bi * cc + ci) * ho + oh) * wo + ow] = x_vals[((bi * cc + ci) * hi + ih) * wi + iw]
            tensors[node.outputs[0]] = ([nb, cc, ho, wo], out)

        elif op == "Concat":
            axis = int(node.attributes["axis"].i) if "axis" in node.attributes else 1
            assert axis == 1, f"Independent FP32 Concat expects NCHW channel axis=1, got {axis}"
            in_pairs = [tensors[n] for n in node.inputs]
            nb, _, hh, ww = in_pairs[0][0]
            c_tot = sum(d[1] for d, _ in in_pairs)
            out = [0.0] * (nb * c_tot * hh * ww)
            for bi in range(nb):
                c_off = 0
                for d, vals in in_pairs:
                    cc = d[1]
                    chunk = cc * hh * ww
                    src_base = bi * chunk
                    dst_base = (bi * c_tot + c_off) * hh * ww
                    out[dst_base : dst_base + chunk] = vals[src_base : src_base + chunk]
                    c_off += cc
            tensors[node.outputs[0]] = ([nb, c_tot, hh, ww], out)

        else:
            raise AssertionError(f"Unsupported ONNX op in independent FP32 reference: {op}")

    results: Dict[str, Tuple[Tuple[int, ...], List[float]]] = {}
    for out_vi in model.graph.outputs:
        dims, vals = tensors[out_vi.name]
        nb, cc, hh, ww = dims
        results[out_vi.name] = ((nb, hh, ww, cc), _nchw_to_nhwc(vals, nb, cc, hh, ww))
    return results


# ── Deterministic ONNX Vision Graph Builders (Pure Standard ONNX NCHW/OIHW) ──

def _make_conv_bn(
    nodes: List[OnnxNode],
    inits: List[OnnxTensor],
    seed_box: List[int],
    prefix: str,
    x_in: str,
    ci: int,
    co: int,
    k: int,
    s: int,
    p: int,
    *,
    act: str = "none",
) -> str:
    def _nxt(n: int, sc: float) -> List[float]:
        seed_box[0] += 1
        return det_floats(n, seed_box[0], scale=sc)

    w_scale = min(0.50, 1.8 / math.sqrt(float(ci * k * k)))
    inits.append(OnnxTensor(f"{prefix}_w", [co, ci, k, k], ONNX_DTYPE_FLOAT, _nxt(co * ci * k * k, w_scale)))
    nodes.append(
        OnnxNode(
            "Conv",
            [x_in, f"{prefix}_w"],
            [f"{prefix}_c"],
            name=f"{prefix}_conv",
            attributes={
                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[k, k]),
                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[s, s]),
                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[p, p, p, p]),
            },
        )
    )
    inits.append(OnnxTensor(f"{prefix}_bn_g", [co], ONNX_DTYPE_FLOAT, [1.0 + 0.05 * ((i % 5) - 2) for i in range(co)]))
    inits.append(OnnxTensor(f"{prefix}_bn_b", [co], ONNX_DTYPE_FLOAT, _nxt(co, 0.04)))
    inits.append(OnnxTensor(f"{prefix}_bn_m", [co], ONNX_DTYPE_FLOAT, _nxt(co, 0.02)))
    inits.append(OnnxTensor(f"{prefix}_bn_v", [co], ONNX_DTYPE_FLOAT, [0.9 + 0.05 * (i % 4) for i in range(co)]))
    nodes.append(
        OnnxNode(
            "BatchNormalization",
            [f"{prefix}_c", f"{prefix}_bn_g", f"{prefix}_bn_b", f"{prefix}_bn_m", f"{prefix}_bn_v"],
            [f"{prefix}_bn"],
            name=f"{prefix}_bn",
            attributes={"epsilon": OnnxAttribute("epsilon", ATTR_FLOAT, f=1e-5)},
        )
    )
    if act == "relu":
        nodes.append(OnnxNode("Relu", [f"{prefix}_bn"], [f"{prefix}_relu"], name=f"{prefix}_relu"))
        return f"{prefix}_relu"
    if act == "silu":
        nodes.append(OnnxNode("Sigmoid", [f"{prefix}_bn"], [f"{prefix}_sig"], name=f"{prefix}_sig"))
        nodes.append(OnnxNode("Mul", [f"{prefix}_bn", f"{prefix}_sig"], [f"{prefix}_silu"], name=f"{prefix}_silu"))
        return f"{prefix}_silu"
    return f"{prefix}_bn"


def _build_resnet18_smoke_onnx() -> Tuple[bytes, Tuple[int, int, int, int]]:
    """Build ResNet-18 skeleton ONNX: Stem(Conv+BN+ReLU) -> MaxPool -> BasicBlock1(identity Option A)
    -> BasicBlock2(1x1 s=2 Downsample + C=32 Conv3x3 Option A)."""
    nodes: List[OnnxNode] = []
    inits: List[OnnxTensor] = []
    sb = [100]

    x = _make_conv_bn(nodes, inits, sb, "stem", "X", 16, 16, 3, 1, 1, act="relu")
    nodes.append(
        OnnxNode(
            "MaxPool",
            [x],
            ["stem_mp"],
            name="stem_maxpool",
            attributes={
                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[2, 2]),
                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
            },
        )
    )
    # BasicBlock 1 (identity shortcut, 8x8x16 -> 8x8x16): ReLU(Conv2(x) + x)
    b1 = _make_conv_bn(nodes, inits, sb, "bb1_c1", "stem_mp", 16, 16, 3, 1, 1, act="relu")
    b1 = _make_conv_bn(nodes, inits, sb, "bb1_c2", b1, 16, 16, 3, 1, 1, act="none")
    nodes.append(OnnxNode("Add", [b1, "stem_mp"], ["bb1_add"], name="bb1_add"))
    nodes.append(OnnxNode("Relu", ["bb1_add"], ["bb1_out"], name="bb1_relu"))

    # BasicBlock 2 (1x1 s=2 Downsample + C=32 Conv3x3, 8x8x16 -> 4x4x32): ReLU(Conv2(x) + ds(x))
    b2 = _make_conv_bn(nodes, inits, sb, "bb2_c1", "bb1_out", 16, 32, 3, 2, 1, act="relu")
    b2 = _make_conv_bn(nodes, inits, sb, "bb2_c2", b2, 32, 32, 3, 1, 1, act="none")
    ds = _make_conv_bn(nodes, inits, sb, "bb2_ds", "bb1_out", 16, 32, 1, 2, 0, act="none")
    nodes.append(OnnxNode("Add", [b2, ds], ["bb2_add"], name="bb2_add"))
    nodes.append(OnnxNode("Relu", ["bb2_add"], ["Y"], name="bb2_relu"))

    m = OnnxModel(
        OnnxGraph(
            "resnet18_int8_smoke",
            nodes,
            inits,
            [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 16, 16])],
            [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 32, 4, 4])],
        )
    )
    return encode_onnx_model(m), (1, 16, 16, 16)


def _build_yolov8s_smoke_onnx() -> Tuple[bytes, Tuple[int, int, int, int]]:
    """Build full-topology scaled YOLOv8s smoke ONNX:
    Stem(Conv+BN+SiLU) -> C2f(Bottleneck x+SiLU(Conv)+Concat+Conv) -> Downsample ->
    SPPF(Conv+5x5x3 MaxPool+Concat+Conv) -> PAN-FPN(2x Nearest Resize+Concat+Conv) ->
    4-output Detect Head (p3_bbox FP16, p3_cls INT8, p4_bbox FP16, p4_cls INT8).
    """
    nodes: List[OnnxNode] = []
    inits: List[OnnxTensor] = []
    sb = [200]

    def _nxt(n: int, sc: float) -> List[float]:
        sb[0] += 1
        return det_floats(n, sb[0], scale=sc)

    stem = _make_conv_bn(nodes, inits, sb, "stem", "X", 16, 16, 3, 1, 1, act="silu")
    # C2f Bottleneck: dual branch + x + SiLU(Conv(x)) + cross-scale Concat + Conv1x1+SiLU
    br_a = _make_conv_bn(nodes, inits, sb, "c2f_a", stem, 16, 16, 1, 1, 0, act="silu")
    br_b = _make_conv_bn(nodes, inits, sb, "c2f_b", stem, 16, 16, 1, 1, 0, act="silu")
    bn_c = _make_conv_bn(nodes, inits, sb, "c2f_bn", br_b, 16, 16, 3, 1, 1, act="silu")
    nodes.append(OnnxNode("Add", [bn_c, br_b], ["c2f_res"], name="c2f_res_add"))
    nodes.append(
        OnnxNode("Concat", [br_a, "c2f_res"], ["c2f_cat"], name="c2f_concat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)})
    )
    p3_feat = _make_conv_bn(nodes, inits, sb, "c2f_cv2", "c2f_cat", 32, 16, 1, 1, 0, act="silu")

    # Downsample to P4 (4x4x16) + SPPF (5x5 MaxPool x3 + 4-way Concat)
    ds = _make_conv_bn(nodes, inits, sb, "ds_p4", p3_feat, 16, 16, 3, 2, 1, act="silu")
    sp0 = _make_conv_bn(nodes, inits, sb, "sppf_cv1", ds, 16, 16, 1, 1, 0, act="silu")
    mp_attrs = {
        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[5, 5]),
        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[2, 2, 2, 2]),
    }
    nodes.append(OnnxNode("MaxPool", [sp0], ["sppf_mp1"], name="sppf_mp1", attributes=dict(mp_attrs)))
    nodes.append(OnnxNode("MaxPool", ["sppf_mp1"], ["sppf_mp2"], name="sppf_mp2", attributes=dict(mp_attrs)))
    nodes.append(OnnxNode("MaxPool", ["sppf_mp2"], ["sppf_mp3"], name="sppf_mp3", attributes=dict(mp_attrs)))
    nodes.append(
        OnnxNode(
            "Concat",
            [sp0, "sppf_mp1", "sppf_mp2", "sppf_mp3"],
            ["sppf_cat"],
            name="sppf_concat",
            attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)},
        )
    )
    p4_feat = _make_conv_bn(nodes, inits, sb, "sppf_cv2", "sppf_cat", 64, 16, 1, 1, 0, act="silu")

    # PAN-FPN: 2x Nearest Resize (4x4 -> 8x8) + Concat with P3 + Conv1x1+SiLU
    inits.append(OnnxTensor("fpn_scales", [4], ONNX_DTYPE_FLOAT, [1.0, 1.0, 2.0, 2.0]))
    nodes.append(
        OnnxNode(
            "Resize",
            [p4_feat, "", "fpn_scales"],
            ["fpn_up"],
            name="fpn_resize",
            attributes={
                "mode": OnnxAttribute("mode", ATTR_STRING, s=b"nearest"),
                "coordinate_transformation_mode": OnnxAttribute("coordinate_transformation_mode", ATTR_STRING, s=b"asymmetric"),
            },
        )
    )
    nodes.append(
        OnnxNode("Concat", ["fpn_up", p3_feat], ["fpn_cat"], name="fpn_concat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)})
    )
    fpn_p3 = _make_conv_bn(nodes, inits, sb, "fpn_c2f", "fpn_cat", 32, 16, 1, 1, 0, act="silu")

    # Detect Head Conv1x1: bbox (16ch = 4 sides x 4 DFL bins, FP16 0x8) & cls (16ch, INT8) at P3 & P4
    for nm, x_h, out_n in (
        ("det_p3_bbox", fpn_p3, "p3_bbox"),
        ("det_p3_cls", fpn_p3, "p3_cls"),
        ("det_p4_bbox", p4_feat, "p4_bbox"),
        ("det_p4_cls", p4_feat, "p4_cls"),
    ):
        inits.append(OnnxTensor(f"{nm}_w", [16, 16, 1, 1], ONNX_DTYPE_FLOAT, _nxt(256, 0.45)))
        inits.append(OnnxTensor(f"{nm}_b", [16], ONNX_DTYPE_FLOAT, _nxt(16, 0.08)))
        nodes.append(
            OnnxNode(
                "Conv",
                [x_h, f"{nm}_w", f"{nm}_b"],
                [out_n],
                name=nm,
                attributes={
                    "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                    "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                    "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                },
            )
        )

    m = OnnxModel(
        OnnxGraph(
            "yolov8s_int8_smoke",
            nodes,
            inits,
            [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 8, 8])],
            [
                OnnxValueInfo("p3_bbox", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
                OnnxValueInfo("p3_cls", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
                OnnxValueInfo("p4_bbox", ONNX_DTYPE_FLOAT, [1, 16, 4, 4]),
                OnnxValueInfo("p4_cls", ONNX_DTYPE_FLOAT, [1, 16, 4, 4]),
            ],
        )
    )
    return encode_onnx_model(m), (1, 8, 8, 16)


def _build_yolov8s_640x640_arch_topology_onnx() -> bytes:
    """Build full 640x640x3 YOLOv8s architectural topology (Stem -> P2..P5 C2f w/ Split ->
    SPPF 5x5x3 -> PAN-FPN 2x Nearest Resize -> 3-scale Detect Head bbox[64]/cls[80] ->
    trailing Host CPU DFL Softmax) for zero-mid-fallback partitioning audit."""
    nodes: List[OnnxNode] = []
    inits: List[OnnxTensor] = []

    def _cbs_lite(prefix: str, x_in: str, ci: int, co: int, k: int, s: int, p: int) -> str:
        # Lightweight constant weights (small deterministic pattern) for fast 640x640 partition audit
        inits.append(OnnxTensor(f"{prefix}_w", [co, ci, k, k], ONNX_DTYPE_FLOAT, [0.01] * (co * ci * k * k)))
        inits.append(OnnxTensor(f"{prefix}_b", [co], ONNX_DTYPE_FLOAT, [0.0] * co))
        nodes.append(
            OnnxNode(
                "Conv",
                [x_in, f"{prefix}_w", f"{prefix}_b"],
                [f"{prefix}_c"],
                name=f"{prefix}_conv",
                attributes={
                    "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[k, k]),
                    "strides": OnnxAttribute("strides", ATTR_INTS, ints=[s, s]),
                    "pads": OnnxAttribute("pads", ATTR_INTS, ints=[p, p, p, p]),
                },
            )
        )
        nodes.append(OnnxNode("Sigmoid", [f"{prefix}_c"], [f"{prefix}_sig"], name=f"{prefix}_sig"))
        nodes.append(OnnxNode("Mul", [f"{prefix}_c", f"{prefix}_sig"], [f"{prefix}_out"], name=f"{prefix}_silu"))
        return f"{prefix}_out"

    def _c2f_split(prefix: str, x_in: str, ci: int, co: int, shortcut: bool = True) -> str:
        cv1 = _cbs_lite(f"{prefix}_cv1", x_in, ci, co, 1, 1, 0)
        half = co // 2
        nodes.append(
            OnnxNode(
                "Split",
                [cv1],
                [f"{prefix}_sp0", f"{prefix}_sp1"],
                name=f"{prefix}_split",
                attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1), "split": OnnxAttribute("split", ATTR_INTS, ints=[half, half])},
            )
        )
        m1 = _cbs_lite(f"{prefix}_bn1", f"{prefix}_sp1", half, half, 3, 1, 1)
        m2 = _cbs_lite(f"{prefix}_bn2", m1, half, half, 3, 1, 1)
        if shortcut:
            nodes.append(OnnxNode("Add", [m2, f"{prefix}_sp1"], [f"{prefix}_res"], name=f"{prefix}_add"))
            br = f"{prefix}_res"
        else:
            br = m2
        nodes.append(
            OnnxNode(
                "Concat",
                [f"{prefix}_sp0", f"{prefix}_sp1", br],
                [f"{prefix}_cat"],
                name=f"{prefix}_concat",
                attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)},
            )
        )
        return _cbs_lite(f"{prefix}_cv2", f"{prefix}_cat", half * 3, co, 1, 1, 0)

    # Backbone: 640x640x3 -> P1(320,32) -> P2(160,64) -> P3(80,128) -> P4(40,256) -> P5(20,512)
    p1 = _cbs_lite("stem", "X", 3, 32, 3, 2, 1)
    p2 = _c2f_split("b2", _cbs_lite("ds2", p1, 32, 64, 3, 2, 1), 64, 64, shortcut=True)
    p3 = _c2f_split("b3", _cbs_lite("ds3", p2, 64, 128, 3, 2, 1), 128, 128, shortcut=True)
    p4 = _c2f_split("b4", _cbs_lite("ds4", p3, 128, 256, 3, 2, 1), 256, 256, shortcut=True)
    p5_in = _c2f_split("b5", _cbs_lite("ds5", p4, 256, 512, 3, 2, 1), 512, 512, shortcut=True)

    # SPPF at 20x20x512 (5x5 MaxPool x3 + 4-way Concat)
    sp0 = _cbs_lite("sppf_cv1", p5_in, 512, 256, 1, 1, 0)
    mp5 = {
        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[5, 5]),
        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[2, 2, 2, 2]),
    }
    nodes.append(OnnxNode("MaxPool", [sp0], ["sppf_m1"], name="sppf_m1", attributes=dict(mp5)))
    nodes.append(OnnxNode("MaxPool", ["sppf_m1"], ["sppf_m2"], name="sppf_m2", attributes=dict(mp5)))
    nodes.append(OnnxNode("MaxPool", ["sppf_m2"], ["sppf_m3"], name="sppf_m3", attributes=dict(mp5)))
    nodes.append(
        OnnxNode("Concat", [sp0, "sppf_m1", "sppf_m2", "sppf_m3"], ["sppf_cat"], name="sppf_cat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)})
    )
    p5 = _cbs_lite("sppf_cv2", "sppf_cat", 1024, 512, 1, 1, 0)

    # PAN-FPN top-down + bottom-up
    inits.append(OnnxTensor("up_scales", [4], ONNX_DTYPE_FLOAT, [1.0, 1.0, 2.0, 2.0]))
    rsz_a = {
        "mode": OnnxAttribute("mode", ATTR_STRING, s=b"nearest"),
        "coordinate_transformation_mode": OnnxAttribute("coordinate_transformation_mode", ATTR_STRING, s=b"asymmetric"),
    }
    nodes.append(OnnxNode("Resize", [p5, "", "up_scales"], ["up_p4"], name="up_p4", attributes=dict(rsz_a)))
    nodes.append(OnnxNode("Concat", ["up_p4", p4], ["cat_p4"], name="cat_p4", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
    n4 = _c2f_split("neck_p4", "cat_p4", 768, 256, shortcut=False)

    nodes.append(OnnxNode("Resize", [n4, "", "up_scales"], ["up_p3"], name="up_p3", attributes=dict(rsz_a)))
    nodes.append(OnnxNode("Concat", ["up_p3", p3], ["cat_p3"], name="cat_p3", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
    out_p3 = _c2f_split("neck_p3", "cat_p3", 384, 128, shortcut=False)

    dn_p4 = _cbs_lite("pan_dn4", out_p3, 128, 128, 3, 2, 1)
    nodes.append(OnnxNode("Concat", [dn_p4, n4], ["pan_cat4"], name="pan_cat4", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
    out_p4 = _c2f_split("pan_c2f4", "pan_cat4", 384, 256, shortcut=False)

    dn_p5 = _cbs_lite("pan_dn5", out_p4, 256, 256, 3, 2, 1)
    nodes.append(OnnxNode("Concat", [dn_p5, p5], ["pan_cat5"], name="pan_cat5", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
    out_p5 = _c2f_split("pan_c2f5", "pan_cat5", 768, 512, shortcut=False)

    # 3-scale Detect Head Conv2D (bbox 64ch + cls 80ch on NPU) + trailing CPU DFL Softmax
    head_outs: List[OnnxValueInfo] = []
    for tag, src, cin, hw in (("p3", out_p3, 128, 80), ("p4", out_p4, 256, 40), ("p5", out_p5, 512, 20)):
        inits.append(OnnxTensor(f"det_{tag}_bw", [64, cin, 1, 1], ONNX_DTYPE_FLOAT, [0.01] * (64 * cin)))
        inits.append(OnnxTensor(f"det_{tag}_bb", [64], ONNX_DTYPE_FLOAT, [0.0] * 64))
        nodes.append(
            OnnxNode(
                "Conv",
                [src, f"det_{tag}_bw", f"det_{tag}_bb"],
                [f"det_{tag}_bbox"],
                name=f"det_{tag}_bbox_conv",
                attributes={
                    "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                    "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                    "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                },
            )
        )
        inits.append(OnnxTensor(f"det_{tag}_cw", [80, cin, 1, 1], ONNX_DTYPE_FLOAT, [0.01] * (80 * cin)))
        inits.append(OnnxTensor(f"det_{tag}_cb", [80], ONNX_DTYPE_FLOAT, [0.0] * 80))
        nodes.append(
            OnnxNode(
                "Conv",
                [src, f"det_{tag}_cw", f"det_{tag}_cb"],
                [f"det_{tag}_cls"],
                name=f"det_{tag}_cls_conv",
                attributes={
                    "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                    "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                    "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                },
            )
        )
        # Trailing Host CPU DFL Softmax boundary after NPU Detect Head Conv2D
        nodes.append(
            OnnxNode(
                "Softmax",
                [f"det_{tag}_bbox"],
                [f"dfl_{tag}_probs"],
                name=f"cpu_dfl_{tag}_softmax",
                attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)},
            )
        )
        head_outs.append(OnnxValueInfo(f"dfl_{tag}_probs", ONNX_DTYPE_FLOAT, [1, 64, hw, hw]))
        head_outs.append(OnnxValueInfo(f"det_{tag}_cls", ONNX_DTYPE_FLOAT, [1, 80, hw, hw]))

    m = OnnxModel(
        OnnxGraph(
            "yolov8s_640x640_full",
            nodes,
            inits,
            [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 3, 640, 640])],
            head_outs,
        )
    )
    return encode_onnx_model(m)


# ── Host CPU DFL Softmax + Box Decode + NMS Reference Post-Processor ──

def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-12 else 0.0


def _host_dfl_decode_and_nms(
    heads: List[Tuple[int, int, float, Sequence[float], Sequence[float]]],
    *,
    reg_max: int = 4,
    num_classes: int = 16,
    conf_thresh: float = 0.48,
    iou_thresh: float = 0.50,
    top_k: int = 12,
) -> List[Tuple[int, float, Tuple[float, float, float, float]]]:
    """Fixed Host CPU YOLOv8 DFL Softmax + Box Decode + Greedy NMS."""
    raw_dets: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
    for h, w, stride, bbox_nhwc, cls_nhwc in heads:
        c_box = 4 * reg_max
        for y in range(h):
            for x in range(w):
                pix = y * w + x
                # Class sigmoid confidence
                c_base = pix * num_classes
                best_cls = 0
                best_conf = -1.0
                for c in range(num_classes):
                    logit = float(cls_nhwc[c_base + c])
                    conf = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))
                    if conf > best_conf:
                        best_conf = conf
                        best_cls = c
                if best_conf < conf_thresh:
                    continue
                # DFL 4-side Softmax expectation
                b_base = pix * c_box
                dists: List[float] = []
                for side in range(4):
                    bins = [float(bbox_nhwc[b_base + side * reg_max + k]) for k in range(reg_max)]
                    mx = max(bins)
                    exps = [math.exp(v - mx) for v in bins]
                    denom = sum(exps)
                    dist = sum(k * (e / denom) for k, e in enumerate(exps)) + 0.5
                    dists.append(dist * stride)
                cx = (x + 0.5) * stride
                cy = (y + 0.5) * stride
                box = (cx - dists[0], cy - dists[1], cx + dists[2], cy + dists[3])
                raw_dets.append((best_cls, best_conf, box))

    raw_dets.sort(key=lambda item: item[1], reverse=True)
    kept: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
    for det in raw_dets:
        if all(det[0] != k[0] or _box_iou(det[2], k[2]) < iou_thresh for k in kept):
            kept.append(det)
            if len(kept) >= top_k:
                break
    return kept


def _run_cli_compile_and_host_rt(
    tc: unittest.TestCase,
    *,
    tag: str,
    onnx_bytes: bytes,
    in_shape_nhwc: Tuple[int, int, int, int],
    work_dir: pathlib.Path,
    exes: Sequence[Tuple[int, pathlib.Path]],
    fp16_output_nodes: Sequence[str] = (),
    cost_cache_path: Optional[pathlib.Path] = None,
    ca_preset: str = "asic",
    test_seed: int = 999,
    max_stall: int = 0,
) -> Dict[str, Any]:
    """Run real disk `.onnx -> npuc CLI compile/inspect/disasm -> Host C Runtime (PV + RTL)`."""
    n_el = math.prod(in_shape_nhwc)
    onnx_p = work_dir / f"{tag}.onnx"
    calib_p = work_dir / f"{tag}_calib.json"
    npub_p = work_dir / f"{tag}.npub"
    rep_p = work_dir / f"{tag}_report.json"
    onnx_p.write_bytes(onnx_bytes)
    calib_samples = [{"X": det_floats(n_el, 50 + s, scale=1.0)} for s in range(4)]
    calib_p.write_text(json.dumps(calib_samples), encoding="utf-8")

    cmd = [
        PYTHON_BIN,
        "-m",
        "sw.compiler.cli",
        "compile",
        str(onnx_p),
        "-o",
        str(npub_p),
        "--sku",
        "GEN1_4T",
        "--calib-json",
        str(calib_p),
        "--report-json",
        str(rep_p),
        "--ca-preset",
        ca_preset,
    ]
    if fp16_output_nodes:
        cmd.extend(["--fp16-output-nodes", ",".join(fp16_output_nodes)])
    if cost_cache_path is not None:
        cmd.extend(["--cost-cache", str(cost_cache_path)])

    cp = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=_env())
    tc.assertEqual(cp.returncode, 0, msg=f"[{tag}] npuc compile failed:\n{cp.stdout}\n{cp.stderr}")

    ins_p = subprocess.run(
        [PYTHON_BIN, "-m", "sw.compiler.cli", "inspect", "--json", str(npub_p)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_env(),
    )
    tc.assertEqual(ins_p.returncode, 0, msg=f"[{tag}] npuc inspect failed:\n{ins_p.stderr}")
    inspect_meta = json.loads(ins_p.stdout)
    tc.assertEqual(inspect_meta["crc_status"], "VALID")

    dis_p = subprocess.run(
        [PYTHON_BIN, "-m", "sw.compiler.cli", "disasm", str(npub_p)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_env(),
    )
    tc.assertEqual(dis_p.returncode, 0, msg=f"[{tag}] npuc disasm failed:\n{dis_p.stderr}")

    report_meta = json.loads(rep_p.read_text(encoding="utf-8"))

    # Also resolve compiler INT8/FP16 reference bytes & multi-output layout deterministically
    qcfg = QuantConfig(fp16_output_nodes=tuple(fp16_output_nodes))
    _, art = compile_onnx_to_npub(str(onnx_p), calib_samples, sku_name="GEN1_4T", quant_cfg=qcfg)

    x_f = det_floats(n_el, test_seed, scale=1.0)
    sx = float(art.graph_ir.tensors["X"].quant.scale[0])
    zx = int(art.graph_ir.tensors["X"].quant.zero_point[0])
    x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
    y_ref_map = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})

    offsets = art.schedule_ir.ext_base5_output_offsets()
    out_total = max(64, art.schedule_ir.ext_base5_total_bytes())
    exp_buf = bytearray(out_total)
    for oname, off in offsets.items():
        td = art.graph_ir.tensors[oname]
        rv = y_ref_map[oname]
        if td.dtype == "FP16":
            eb = b"".join(struct.pack("<e", float(v)) for v in rv)
        else:
            eb = bytes(int(v) & 0xFF for v in rv)
        exp_buf[off : off + len(eb)] = eb

    in_p = work_dir / f"{tag}_in.bin"
    exp_p = work_dir / f"{tag}_exp.bin"
    in_p.write_bytes(bytes(v & 0xFF for v in x_q))
    exp_p.write_bytes(bytes(exp_buf))

    run_env = _env()
    run_env["NPU_E2E_MAX_STALL"] = str(max_stall)
    sim_cycles: Dict[int, int] = {}
    out_blobs: Dict[int, bytes] = {}
    pv_blob: Optional[bytes] = None

    for idx, (k0, exe) in enumerate(exes):
        out_sim_p = work_dir / f"{tag}_sim_k{k0}.bin"
        out_pv_p = work_dir / f"{tag}_pv.bin"
        args = [str(exe), str(npub_p), str(in_p), str(exp_p), str(PV_WORKER_PY), str(k0), str(out_sim_p)]
        if idx == 0:
            args.append(str(out_pv_p))
        proc = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, env=run_env)
        tc.assertEqual(
            proc.returncode,
            0,
            msg=f"[{tag}] Host C Runtime (K0={k0}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        m_cyc = re.search(r"sim_cycles=(\d+)", proc.stdout)
        tc.assertIsNotNone(m_cyc, msg=f"[{tag}] missing sim_cycles in K0={k0} stdout: {proc.stdout}")
        sim_cycles[k0] = int(m_cyc.group(1))
        out_blobs[k0] = out_sim_p.read_bytes()
        tc.assertEqual(out_blobs[k0], bytes(exp_buf), msg=f"[{tag}] Sim(K0={k0}) != INT8/FP16 Ref")
        if idx == 0:
            pv_blob = out_pv_p.read_bytes()
            tc.assertEqual(pv_blob, bytes(exp_buf), msg=f"[{tag}] PV != INT8/FP16 Ref")
            tc.assertEqual(out_blobs[k0], pv_blob, msg=f"[{tag}] Sim(K0={k0}) != PV")

    return {
        "onnx_path": onnx_p,
        "npub_path": npub_p,
        "npub_bytes": npub_p.read_bytes(),
        "in_path": in_p,
        "exp_path": exp_p,
        "inspect": inspect_meta,
        "report": report_meta,
        "disasm": dis_p.stdout,
        "art": art,
        "x_f": x_f,
        "offsets": offsets,
        "out_total": out_total,
        "sim_cycles": sim_cycles,
        "out_blobs": out_blobs,
        "pv_blob": pv_blob,
    }


class TestPhase2A2VisionE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exe_k8 = build_runtime_e2e_binary(phys_k0=8, axi_data_w=256)
        cls.exe_k4 = build_runtime_e2e_binary(phys_k0=4, axi_data_w=128)
        cls.exe_k2 = build_runtime_e2e_binary(phys_k0=2, axi_data_w=128)
        cls.robust_k8 = build_robustness_sim_binary(phys_k0=8, axi_data_w=256)

    def test_tc_e2e_v01_resnet18_option_a_split_and_multibackend_0ulp(self) -> None:
        """TC-E2E-V01: ResNet-18 INT8 disk ONNX -> npuc CLI -> disasm Option A split audit (ZERO fused
        PPU_STORE(res_add_en=1, act=RELU)) -> Host C Runtime PV == Verilator RTL (K0=8/4/2) 0-ULP + 0xDE."""
        onnx_bytes, in_shape = _build_resnet18_smoke_onnx()
        with tempfile.TemporaryDirectory() as td:
            res = _run_cli_compile_and_host_rt(
                self,
                tag="resnet18_v01",
                onnx_bytes=onnx_bytes,
                in_shape_nhwc=in_shape,
                work_dir=pathlib.Path(td),
                exes=[(8, self.exe_k8), (4, self.exe_k4), (2, self.exe_k2)],
                test_seed=1001,
                max_stall=4,
            )
            # 1) CAP_IM2COL (0x20) + CAP_INT8 (0x01) = 0x21
            self.assertEqual(res["inspect"]["req_cap_mask"], "0x21")
            self.assertIn("IM2COL", res["inspect"]["req_cap_names"])

            # 2) Disassembly Option A audit: every PPU_STORE with res_add_en=1 MUST NOT fuse RELU,
            #    and VEC_MAX MUST be present for the post-residual ReLU split!
            #    CSR_POSTOP_0 (CsrId.CSR_POSTOP_0): bit[37]=res_add_en, bits[34:32]=act_type (0=NONE, 1=RELU)
            postop_csr_tag = f"'csr_id': {int(CsrId.CSR_POSTOP_0)}"
            dis_lines = res["disasm"].splitlines()
            ppu_res_count = 0
            vec_max_count = 0
            cfg_postop_imm = 0
            for ln in dis_lines:
                if "CFG_SETI" in ln and postop_csr_tag in ln:
                    m_word = re.search(r":\s+0x([0-9a-fA-F]{16})\s+", ln)
                    if m_word:
                        cfg_postop_imm = int(m_word.group(1), 16) & 0xFFFF_FFFF_FFFF
                elif "PPU_STORE" in ln:
                    res_add_en = (cfg_postop_imm >> 37) & 0x1
                    act_type = (cfg_postop_imm >> 32) & 0x7
                    if res_add_en == 1:
                        ppu_res_count += 1
                        self.assertEqual(
                            act_type,
                            0,
                            msg=f"Option A violation! Found fused PPU_STORE(res_add_en=1, act={act_type}) in:\n{ln}",
                        )
                elif "VEC_MAX" in ln and "'src1_scalar': 1" in ln:
                    vec_max_count += 1
            self.assertGreaterEqual(ppu_res_count, 2, msg="Expected >=2 residual PPU_STORE blocks in ResNet-18 smoke")
            self.assertGreaterEqual(vec_max_count, 2, msg="Expected >=2 VEC_MAX post-residual ReLU splits")

            # 3) Cross-folding 0-ULP parity across K0=8, K0=4, K0=2
            self.assertEqual(res["out_blobs"][8], res["pv_blob"])
            self.assertEqual(res["out_blobs"][4], res["out_blobs"][8])
            self.assertEqual(res["out_blobs"][2], res["out_blobs"][8])

    def test_tc_e2e_v02_resnet18_independent_fp32_accuracy_gate(self) -> None:
        """TC-E2E-V02: ResNet-18 INT8 strictly independent raw-ONNX FP32 reference accuracy gate:
        Cosine >= 0.995, SQNR >= 20.0 dB, and argmax Top-1 channel agreement across unseen inputs."""
        onnx_bytes, in_shape = _build_resnet18_smoke_onnx()
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            cos_list: List[float] = []
            sqnr_list: List[float] = []
            top1_matches = 0
            seeds = (2001, 2002, 2003, 2004)
            for sd in seeds:
                res = _run_cli_compile_and_host_rt(
                    self,
                    tag=f"resnet18_v02_s{sd}",
                    onnx_bytes=onnx_bytes,
                    in_shape_nhwc=in_shape,
                    work_dir=td_p,
                    exes=[(8, self.exe_k8)],
                    test_seed=sd,
                    max_stall=0,
                )
                fp32_map = _eval_vision_onnx_fp32_independent(res["onnx_path"], res["x_f"])
                _, ref_fp32 = fp32_map["Y"]
                y_td = res["art"].graph_ir.tensors["Y"]
                sy = float(y_td.quant.scale[0])
                zy = int(y_td.quant.zero_point[0])
                rtl_b = res["out_blobs"][8][: len(ref_fp32)]
                deq = [float((b - 256 if b >= 128 else b) - zy) * sy for b in rtl_b]
                cos, sqnr = _cosine_sqnr_db(ref_fp32, deq)
                cos_list.append(cos)
                sqnr_list.append(sqnr)
                self.assertGreaterEqual(cos, 0.995, msg=f"ResNet-18 seed={sd} cosine {cos:.5f} < 0.995")
                self.assertGreaterEqual(sqnr, 20.0, msg=f"ResNet-18 seed={sd} SQNR {sqnr:.2f} dB < 20.0 dB")

                # Global-avg-pooled channel logits argmax Top-1 consistency
                c_out = int(y_td.shape[3])
                hw = len(ref_fp32) // c_out
                ref_logits = [sum(ref_fp32[p * c_out + c] for p in range(hw)) / hw for c in range(c_out)]
                deq_logits = [sum(deq[p * c_out + c] for p in range(hw)) / hw for c in range(c_out)]
                if max(range(c_out), key=lambda c: ref_logits[c]) == max(range(c_out), key=lambda c: deq_logits[c]):
                    top1_matches += 1

            self.assertEqual(top1_matches, len(seeds), msg=f"ResNet-18 Top-1 mismatch: {top1_matches}/{len(seeds)}")

    def test_tc_e2e_v03_yolov8s_smoke_single_subgraph_rtl_0ulp_and_dfl_nms(self) -> None:
        """TC-E2E-V03: YOLOv8s INT8 full-topology scaled smoke (Stem+C2f+SPPF+PAN-FPN+4-out Detect Head
        [bbox FP16 0x8 / cls INT8]): single sg0 NPU subgraph (0 mid-CPU), EXT_BASE[5] 64B alignment + 0xDE,
        PV == Verilator RTL (K0=8/4/2) 0-ULP, FP16 SQNR >= 24 dB, Cosine >= 0.990 & DFL+NMS IoU >= 0.95."""
        onnx_bytes, in_shape = _build_yolov8s_smoke_onnx()
        with tempfile.TemporaryDirectory() as td:
            res = _run_cli_compile_and_host_rt(
                self,
                tag="yolov8s_v03_smoke",
                onnx_bytes=onnx_bytes,
                in_shape_nhwc=in_shape,
                work_dir=pathlib.Path(td),
                exes=[(8, self.exe_k8), (4, self.exe_k4), (2, self.exe_k2)],
                fp16_output_nodes=("p3_bbox", "p4_bbox"),
                test_seed=3001,
                max_stall=4,
            )
            # 1) Single pure-NPU subgraph audit (zero mid-graph CPU fallback) & CAP_IM2COL=0x21
            self.assertEqual(len(res["art"].graph_ir.subgraphs), 1)
            self.assertEqual(res["art"].graph_ir.subgraphs[0].target, "NPU")
            self.assertEqual(res["inspect"]["req_cap_mask"], "0x21")
            self.assertGreater(res["inspect"]["sections"]["ConstBlob"]["size"], 0)

            # 2) Verify EXT_BASE[5] 4-output 64B alignment & ext_io_min_bytes[1] fence
            offsets = res["offsets"]
            self.assertEqual(set(offsets.keys()), {"p3_bbox", "p3_cls", "p4_bbox", "p4_cls"})
            for oname, off in offsets.items():
                self.assertEqual(off % 64, 0, msg=f"EXT_BASE[5] output {oname} offset {off} not 64B-aligned")
            self.assertGreaterEqual(res["inspect"]["ext_io_min_bytes"][1], res["out_total"])

            # 3) Disasm audit: Detect Head FP16 MUST encode out_dtype=8 (FP16), NEVER 4 (Q15)!
            fp16_ppu_hits = 0
            for ln in res["disasm"].splitlines():
                if "PPU_STORE" in ln:
                    self.assertNotIn("'out_dtype': 4", ln, msg=f"Forbidden Q15 (0x4) in PPU_STORE:\n{ln}")
                    if "'out_dtype': 8" in ln:
                        fp16_ppu_hits += 1
            self.assertGreaterEqual(fp16_ppu_hits, 2, msg="Expected >=2 PPU_STORE(out_dtype=FP16 0x8) for p3/p4 bbox")

            # 4) 3-folding RTL 0-ULP parity (PV == K0=8 == K0=4 == K0=2)
            self.assertEqual(res["out_blobs"][8], res["pv_blob"])
            self.assertEqual(res["out_blobs"][4], res["out_blobs"][8])
            self.assertEqual(res["out_blobs"][2], res["out_blobs"][8])

            # 5) Independent FP32 accuracy audit (Cosine >= 0.990, FP16 SQNR >= 24.0 dB) + Host DFL/NMS
            fp32_map = _eval_vision_onnx_fp32_independent(res["onnx_path"], res["x_f"])
            rtl_buf = res["out_blobs"][8]
            npu_deq: Dict[str, List[float]] = {}
            for oname, off in offsets.items():
                td_out = res["art"].graph_ir.tensors[oname]
                _, ref_vals = fp32_map[oname]
                if td_out.dtype == "FP16":
                    raw = rtl_buf[off : off + 2 * len(ref_vals)]
                    vals = [float(v) for v in struct.unpack(f"<{len(ref_vals)}e", raw)]
                else:
                    sc = float(td_out.quant.scale[0])
                    zp = int(td_out.quant.zero_point[0])
                    raw = rtl_buf[off : off + len(ref_vals)]
                    vals = [float((b - 256 if b >= 128 else b) - zp) * sc for b in raw]
                npu_deq[oname] = vals
                cos, sqnr = _cosine_sqnr_db(ref_vals, vals)
                self.assertGreaterEqual(cos, 0.990, msg=f"YOLOv8s {oname} cosine {cos:.5f} < 0.990")
                if td_out.dtype == "FP16":
                    self.assertGreaterEqual(sqnr, 24.0, msg=f"YOLOv8s FP16 {oname} SQNR {sqnr:.2f} dB < 24.0 dB")
                else:
                    self.assertGreaterEqual(sqnr, 18.0, msg=f"YOLOv8s INT8 {oname} SQNR {sqnr:.2f} dB < 18.0 dB")

            ref_dets = _host_dfl_decode_and_nms(
                [
                    (8, 8, 8.0, fp32_map["p3_bbox"][1], fp32_map["p3_cls"][1]),
                    (4, 4, 16.0, fp32_map["p4_bbox"][1], fp32_map["p4_cls"][1]),
                ]
            )
            npu_dets = _host_dfl_decode_and_nms(
                [
                    (8, 8, 8.0, npu_deq["p3_bbox"], npu_deq["p3_cls"]),
                    (4, 4, 16.0, npu_deq["p4_bbox"], npu_deq["p4_cls"]),
                ]
            )
            self.assertGreater(len(ref_dets), 0, msg="Independent FP32 DFL+NMS produced 0 reference detections")
            self.assertGreater(len(npu_dets), 0, msg="NPU DFL+NMS produced 0 detections")
            ious: List[float] = []
            dconfs: List[float] = []
            for r_cls, r_conf, r_box in ref_dets[:8]:
                same_cls = [d for d in npu_dets if d[0] == r_cls]
                self.assertTrue(same_cls, msg=f"Missing matched detection for class {r_cls}")
                best_match = max(same_cls, key=lambda d: _box_iou(r_box, d[2]))
                iou = _box_iou(r_box, best_match[2])
                dc = abs(r_conf - best_match[1])
                ious.append(iou)
                dconfs.append(dc)
                self.assertGreaterEqual(iou, 0.85, msg=f"Single-box IoU {iou:.4f} < 0.85")
                self.assertLessEqual(dc, 0.03, msg=f"Single-box |Δconf| {dc:.4f} > 0.03")
            self.assertGreaterEqual(sum(ious) / len(ious), 0.95, msg=f"Mean IoU {sum(ious)/len(ious):.4f} < 0.95")
            self.assertLessEqual(sum(dconfs) / len(dconfs), 0.01, msg=f"MAE(|Δconf|) {sum(dconfs)/len(dconfs):.4f} > 0.01")

    def test_tc_e2e_v04_yolov8s_640x640_zero_mid_fallback_and_detect_fp16_gate(self) -> None:
        """TC-E2E-V04: Full 640x640x3 YOLOv8s architectural topology zero mid-graph CPU fallback audit
        (single NPU subgraph for Backbone+SPPF+PAN-FPN+Detect Head Conv2D, CPU strictly trailing DFL),
        Detect Head 64ch FP16(0x8) + 80ch cls RTL 0-ULP & SQNR >= 24 dB, and GEN1_4T MFU >= 55%."""
        # 1) Full 640x640x3 YOLOv8s ONNX partition audit
        onnx_640 = _build_yolov8s_640x640_arch_topology_onnx()
        isa = IsaSpec.load_default()
        raw_g, _ = import_onnx(onnx_640)
        part_g = partition_graph_acyclic(raw_g, CapabilityTable(isa, sku_name="GEN1_4T"))
        npu_sgs = [sg for sg in part_g.subgraphs if sg.target == "NPU"]
        cpu_sgs = [sg for sg in part_g.subgraphs if sg.target == "CPU"]
        self.assertEqual(len(npu_sgs), 1, msg=f"Expected 1 pure NPU subgraph for 640x640 YOLOv8s, got {len(npu_sgs)}")
        # Every CPU node MUST be strictly trailing DFL Softmax (zero mid-graph CPU fallback!)
        self.assertGreater(len(cpu_sgs), 0, msg="Expected trailing Host CPU DFL Softmax subgraph(s)")
        for sg in cpu_sgs:
            for nd in sg.nodes:
                self.assertEqual(nd.op_type, "Softmax", msg=f"Unexpected mid-graph CPU fallback op: {nd.op_type} ({nd.name})")
        # Confirm Backbone + SPPF + PAN-FPN + all 6 Detect Head Conv2D nodes reside inside the single NPU subgraph
        npu_ops = {nd.op_type for nd in npu_sgs[0].nodes}
        npu_names = {nd.name for nd in npu_sgs[0].nodes}
        for req_op in ("Conv2D", "Split", "MaxPool2d", "Resize", "Concat", "ResidualAdd", "Sigmoid", "Mul"):
            self.assertIn(req_op, npu_ops, msg=f"Missing {req_op} in single 640x640 NPU subgraph")
        for req_head in (
            "det_p3_bbox_conv", "det_p3_cls_conv", "det_p4_bbox_conv", "det_p4_cls_conv", "det_p5_bbox_conv", "det_p5_cls_conv"
        ):
            self.assertIn(req_head, npu_names, msg=f"Detect Head {req_head} fell back to CPU!")

        # 2) Full-channel Detect Head slice (64ch bbox FP16 0x8 + 80ch cls INT8) via npuc CLI -> RTL K0=8/4/2 0-ULP
        nodes = [
            OnnxNode(
                "Conv", ["X", "Wb", "Bb"], ["det_bbox_64"], name="det_bbox_conv",
                attributes={"kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0])},
            ),
            OnnxNode(
                "Conv", ["X", "Wc", "Bc"], ["det_cls_80"], name="det_cls_conv",
                attributes={"kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0])},
            ),
        ]
        inits = [
            OnnxTensor("Wb", [64, 32, 1, 1], ONNX_DTYPE_FLOAT, det_floats(64 * 32, 401, scale=0.35)),
            OnnxTensor("Bb", [64], ONNX_DTYPE_FLOAT, det_floats(64, 402, scale=0.10)),
            OnnxTensor("Wc", [80, 32, 1, 1], ONNX_DTYPE_FLOAT, det_floats(80 * 32, 403, scale=0.35)),
            OnnxTensor("Bc", [80], ONNX_DTYPE_FLOAT, det_floats(80, 404, scale=0.10)),
        ]
        m_det = OnnxModel(
            OnnxGraph(
                "yolov8s_detect_head_64_80",
                nodes,
                inits,
                [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 32, 4, 4])],
                [
                    OnnxValueInfo("det_bbox_64", ONNX_DTYPE_FLOAT, [1, 64, 4, 4]),
                    OnnxValueInfo("det_cls_80", ONNX_DTYPE_FLOAT, [1, 80, 4, 4]),
                ],
            )
        )
        with tempfile.TemporaryDirectory() as td:
            res = _run_cli_compile_and_host_rt(
                self,
                tag="yolov8s_v04_detect_fp16",
                onnx_bytes=encode_onnx_model(m_det),
                in_shape_nhwc=(1, 4, 4, 32),
                work_dir=pathlib.Path(td),
                exes=[(8, self.exe_k8), (4, self.exe_k4), (2, self.exe_k2)],
                fp16_output_nodes=("det_bbox_64",),
                test_seed=4001,
                max_stall=4,
            )
            self.assertIn("'out_dtype': 8", res["disasm"])
            self.assertNotIn("'out_dtype': 4", res["disasm"])
            self.assertEqual(res["out_blobs"][8], res["pv_blob"])
            self.assertEqual(res["out_blobs"][4], res["out_blobs"][8])
            self.assertEqual(res["out_blobs"][2], res["out_blobs"][8])

            fp32_map = _eval_vision_onnx_fp32_independent(res["onnx_path"], res["x_f"])
            off_b = res["offsets"]["det_bbox_64"]
            _, ref_b = fp32_map["det_bbox_64"]
            got_b = [float(v) for v in struct.unpack(f"<{len(ref_b)}e", res["out_blobs"][8][off_b : off_b + 2 * len(ref_b)])]
            cos_b, sqnr_b = _cosine_sqnr_db(ref_b, got_b)
            self.assertGreaterEqual(cos_b, 0.990, msg=f"Detect Head 64ch FP16 cosine {cos_b:.5f} < 0.990")
            self.assertGreaterEqual(sqnr_b, 24.0, msg=f"Detect Head 64ch FP16 SQNR {sqnr_b:.2f} dB < 24.0 dB")

        # 3) Full 640x640 YOLOv8s GEN1_4T analytical/CA MFU >= 55% (58%-68%) gate
        proj = project_yolov8s_int8_4t("GEN1_4T")
        self.assertTrue(proj["passes_55pct_mfu_gate"])
        self.assertGreaterEqual(proj["projected_mfu_range"][0], 0.55)
        self.assertLessEqual(proj["projected_mfu_range"][0], 0.68)

    def test_tc_e2e_v05_vision_mfu_and_ca_vs_rtl_calibration(self) -> None:
        """TC-E2E-V05: GEN1_4T YOLOv8s 640x640 Roofline/CA MFU >= 55% (58%-68%) AND 7-slice Phase 2A-2
        visual battery (5 new visual insns + FP16 0x8 + ResNet BasicBlock) Verilator RTL vs CA Model
        calibration gate: MAE <= 5.0% and Max <= 10.0%."""
        # 1) Whole-network GEN1_4T MFU gate & P3 hot Conv3x3 Roofline sanity
        proj = project_yolov8s_int8_4t("GEN1_4T")
        self.assertTrue(proj["passes_55pct_mfu_gate"])
        self.assertGreaterEqual(proj["projected_mfu_range"][0], 0.58)
        self.assertGreaterEqual(proj["projected_mfu_range"][1], 0.65)
        rf_p3 = compute_roofline("GEN1_4T", "conv2d_int8", "1x80x80x128_k3x3_oc128_s1_p1")
        self.assertEqual(rf_p3.bound_type, "COMPUTE_BOUND")

        # 2) Build 7 representative visual slices covering all 5 new Phase 2A-2 instructions + FP16 0x8
        mp5_a = {
            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[5, 5]),
            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[2, 2, 2, 2]),
        }
        slices: List[Tuple[str, bytes, Tuple[int, int, int, int], Sequence[str]]] = [
            (
                "conv3x3_im2col_16x16x16",
                encode_onnx_model(
                    OnnxModel(
                        OnnxGraph(
                            "c3",
                            [OnnxNode("Conv", ["X", "W", "B"], ["Y"], name="c3", attributes={
                                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                            })],
                            [OnnxTensor("W", [16, 16, 3, 3], ONNX_DTYPE_FLOAT, det_floats(16 * 16 * 9, 501, 0.25)),
                             OnnxTensor("B", [16], ONNX_DTYPE_FLOAT, det_floats(16, 502, 0.03))],
                            [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 16, 16])],
                            [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 16, 16, 16])],
                        )
                    )
                ),
                (1, 16, 16, 16),
                (),
            ),
            (
                "conv1x1_fastpath_8x8x32",
                encode_onnx_model(
                    OnnxModel(
                        OnnxGraph(
                            "c1",
                            [OnnxNode("Conv", ["X", "W", "B"], ["Y"], name="c1", attributes={
                                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                            })],
                            [OnnxTensor("W", [32, 32, 1, 1], ONNX_DTYPE_FLOAT, det_floats(32 * 32, 503, 0.30)),
                             OnnxTensor("B", [32], ONNX_DTYPE_FLOAT, det_floats(32, 504, 0.03))],
                            [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 32, 8, 8])],
                            [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 32, 8, 8])],
                        )
                    )
                ),
                (1, 8, 8, 32),
                (),
            ),
            (
                "dwconv_3x3_int32_4x4x16",
                encode_onnx_model(
                    OnnxModel(
                        OnnxGraph(
                            "dw",
                            [OnnxNode("Conv", ["X", "W", "B"], ["Y"], name="dw", attributes={
                                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                                "group": OnnxAttribute("group", ATTR_INT, i=16),
                            })],
                            [OnnxTensor("W", [16, 1, 3, 3], ONNX_DTYPE_FLOAT, det_floats(16 * 9, 505, 0.30)),
                             OnnxTensor("B", [16], ONNX_DTYPE_FLOAT, det_floats(16, 506, 0.02))],
                            [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                            [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                        )
                    )
                ),
                (1, 4, 4, 16),
                (),
            ),
            (
                "sppf_maxpool_5x5_4x4x16",
                encode_onnx_model(
                    OnnxModel(
                        OnnxGraph(
                            "sppf",
                            [
                                OnnxNode("MaxPool", ["X"], ["m1"], name="m1", attributes=dict(mp5_a)),
                                OnnxNode("MaxPool", ["m1"], ["m2"], name="m2", attributes=dict(mp5_a)),
                                OnnxNode("MaxPool", ["m2"], ["m3"], name="m3", attributes=dict(mp5_a)),
                                OnnxNode("Concat", ["X", "m1", "m2", "m3"], ["cat"], name="cat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}),
                                OnnxNode("Conv", ["cat", "W", "B"], ["Y"], name="cv2", attributes={
                                    "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                                    "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                                    "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                                }),
                            ],
                            [OnnxTensor("W", [16, 64, 1, 1], ONNX_DTYPE_FLOAT, det_floats(16 * 64, 507, 0.25)),
                             OnnxTensor("B", [16], ONNX_DTYPE_FLOAT, det_floats(16, 508, 0.02))],
                            [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                            [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                        )
                    )
                ),
                (1, 4, 4, 16),
                (),
            ),
            (
                "resize_2x_silu_lut_4x4x16",
                encode_onnx_model(
                    OnnxModel(
                        OnnxGraph(
                            "rsz_silu",
                            [
                                OnnxNode("Resize", ["X", "", "sc"], ["up"], name="rsz", attributes={
                                    "mode": OnnxAttribute("mode", ATTR_STRING, s=b"nearest"),
                                    "coordinate_transformation_mode": OnnxAttribute("coordinate_transformation_mode", ATTR_STRING, s=b"asymmetric"),
                                }),
                                OnnxNode("Sigmoid", ["up"], ["sig"], name="sig"),
                                OnnxNode("Mul", ["up", "sig"], ["Y"], name="silu"),
                            ],
                            [OnnxTensor("sc", [4], ONNX_DTYPE_FLOAT, [1.0, 1.0, 2.0, 2.0])],
                            [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                            [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 16, 8, 8])],
                        )
                    )
                ),
                (1, 4, 4, 16),
                (),
            ),
            (
                "ppu_store_fp16_0x8_4x4x16",
                encode_onnx_model(
                    OnnxModel(
                        OnnxGraph(
                            "fp16_s",
                            [OnnxNode("Conv", ["X", "W", "B"], ["Y"], name="det", attributes={
                                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                            })],
                            [OnnxTensor("W", [16, 16, 1, 1], ONNX_DTYPE_FLOAT, det_floats(256, 509, 0.35)),
                             OnnxTensor("B", [16], ONNX_DTYPE_FLOAT, det_floats(16, 510, 0.03))],
                            [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                            [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                        )
                    )
                ),
                (1, 4, 4, 16),
                ("Y",),
            ),
            (
                "resnet18_full_smoke",
                _build_resnet18_smoke_onnx()[0],
                (1, 16, 16, 16),
                (),
            ),
        ]

        ca_model = CaModel.from_sku("GEN1_4T", ca_preset="rtl_cal")
        abs_errs: List[float] = []
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            for sname, sbytes, sshape, fp16_outs in slices:
                res = _run_cli_compile_and_host_rt(
                    self,
                    tag=f"v05_{sname}",
                    onnx_bytes=sbytes,
                    in_shape_nhwc=sshape,
                    work_dir=td_p,
                    exes=[(8, self.exe_k8)],
                    fp16_output_nodes=fp16_outs,
                    test_seed=5001,
                    max_stall=0,
                )
                rtl_cyc = res["sim_cycles"][8]
                ca_cyc = ca_model.simulate_npub(res["npub_bytes"]).total_cycles
                err_pct = abs(ca_cyc - rtl_cyc) / float(max(1, rtl_cyc)) * 100.0
                abs_errs.append(err_pct)
                self.assertLessEqual(
                    err_pct,
                    10.0,
                    msg=f"CA vs RTL Max error > 10% on {sname}: rtl={rtl_cyc}, ca={ca_cyc}, err={err_pct:.2f}%",
                )
        mae_pct = sum(abs_errs) / len(abs_errs)
        self.assertLessEqual(mae_pct, 5.0, msg=f"CA vs RTL MAE {mae_pct:.2f}% > 5.0% (errors={abs_errs})")

    def test_tc_e2e_tune_01_opt_eval_ai_loop_speedup_0ulp_and_determinism(self) -> None:
        """TC-E2E-TUNE-01: OPT-EVAL-AI-LOOP end-to-end subprocess chain:
        1) `eval_kernel.py --tactic-module <custom.py> --tactic-id all --backend pv --write-cache <c1.json>`
           proves external @register_tactic plugin loads, rejects illegal/tail-corrupt candidates, and
           achieves >= 15% speedup over Tier-1 fallback on `1x8x8x16_k3x3_oc64_s1_p1`;
        2) `eval_kernel.py --op conv2d_int8 --shape 1x16x16x32_k3x3_oc32_s1_p1 --tactic-id all --write-cache <c2.json>`
           -> `npuc compile --cost-cache <c2.json>` -> Host C Runtime (PV + RTL K0=8/2) proves:
           (a) `cost_cache_summary.hit_count >= 1` switches tactic from analytical default,
           (b) output is 0-ULP byte-identical to uncached baseline,
           (c) measured Verilator RTL & CA cycles beat uncached baseline,
           (d) rewriting `timestamp_utc` yields 100% SHA-256 identical `.npub`."""
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)

            # Part A: External @register_tactic plugin (1 valid custom tactic + 1 invalid/rejected tactic)
            plugin_py = td_p / "custom_vision_tactics.py"
            plugin_py.write_text(
                "from dataclasses import replace\n"
                "from sw.compiler.ir.op_contract import register_tactic\n"
                "from sw.kernels.conv2d_int8 import _build_conv2d_proposal, _extract_conv2d_attrs, max_ibuf_a_ic_tile_bytes\n\n"
                "@register_tactic('conv2d_int8', 'ext_custom_xbg_fast', tier=2)\n"
                "def _ext_valid(env, cost_cache):\n"
                "    ca = _extract_conv2d_attrs(env)\n"
                "    ic_tile = min(ca['C'], max_ibuf_a_ic_tile_bytes(ca['KH'], ca['KW']))\n"
                "    p = _build_conv2d_proposal(env, cost_cache, tactic_id='ext_custom_xbg_fast', tier=2,\n"
                "        m_tile=32, n_tile=min(64, max(16, ca['OC'])), ic_tile=ic_tile,\n"
                "        loop_order='NM', xbg_weight_resident=True, notes='external valid xBG plugin')\n"
                "    return [p] if p is not None else []\n\n"
                "@register_tactic('conv2d_int8', 'ext_bad_overflow_tactic', tier=2)\n"
                "def _ext_bad(env, cost_cache):\n"
                "    ca = _extract_conv2d_attrs(env)\n"
                "    p = _build_conv2d_proposal(env, cost_cache, tactic_id='ext_bad_overflow_tactic', tier=2,\n"
                "        m_tile=32, n_tile=min(32, max(16, ca['OC'])), ic_tile=min(ca['C'], 16),\n"
                "        loop_order='MN', xbg_weight_resident=False, notes='deliberately illegal overflow')\n"
                "    bad_axes = dict(p.tile_axes)\n"
                "    bad_axes.update({'M': 512, 'K': 4096, 'N': 512, 'IC': 512, 'OC': 512})\n"
                "    return [replace(p, m_tile=512, k_tile=4096, n_tile=512, tile_axes=bad_axes)]\n",
                encoding="utf-8",
            )
            c1_path = td_p / "cache_oc64.json"
            ev1_path = td_p / "eval_oc64.json"
            p1 = subprocess.run(
                [
                    PYTHON_BIN, str(EVAL_KERNEL_PY),
                    "--op", "conv2d_int8",
                    "--shape", "1x8x8x16_k3x3_oc64_s1_p1",
                    "--tactic-module", str(plugin_py),
                    "--tactic-id", "all",
                    "--backend", "pv",
                    "--write-cache", str(c1_path),
                    "--json-out", str(ev1_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                env=_env(),
            )
            self.assertEqual(p1.returncode, 0, msg=f"eval_kernel plugin tournament failed:\n{p1.stdout}\n{p1.stderr}")
            ev1 = json.loads(ev1_path.read_text(encoding="utf-8"))
            cand_by_id = {c["tactic_id"]: c for c in ev1["candidates"]}
            self.assertIn("ext_custom_xbg_fast", cand_by_id)
            self.assertIn("ext_bad_overflow_tactic", cand_by_id)
            self.assertTrue(cand_by_id["ext_custom_xbg_fast"]["pv_pass"])
            self.assertTrue(cand_by_id["ext_custom_xbg_fast"]["tail_sentinel_0xde_ok"])
            # Illegal candidate MUST fail gates and NEVER enter cache
            self.assertFalse(cand_by_id["ext_bad_overflow_tactic"]["static_gate_pass"])
            c1_json = json.loads(c1_path.read_text(encoding="utf-8"))
            self.assertFalse(any("ext_bad_overflow_tactic" in k for k in c1_json["entries"]))
            # Verify >= 15% speedup of xBG winner vs Tier-1 fallback
            t1_cyc = int(cand_by_id["tier1_conv2d_fallback"]["ca_cycles"])
            win_cyc = int(cand_by_id[ev1["winner_tactic_id"]]["ca_cycles"])
            speedup_pct = (t1_cyc - win_cyc) / float(t1_cyc) * 100.0
            self.assertGreaterEqual(speedup_pct, 15.0, msg=f"Expected >=15% xBG speedup over fallback, got {speedup_pct:.1f}%")

            # Part B: Full closed loop `eval_kernel --write-cache (atomic merge across competing tactics) ->
            # `npuc --cost-cache -> Host C Runtime PV/RTL` on `1x16x16x32_k3x3_oc32_s1_p1`:
            # Level-1 analytical picks conv2d_xbg_32x128x256, while calibrating both candidates via
            # eval_kernel.py (--ca-preset rtl_cal) switches npuc to the genuinely faster tactic (~16% RTL speedup)!
            c2_path = td_p / "cache_conv32.json"
            for tid in ("conv2d_xbg_32x128x256", "tier1_conv2d_fallback"):
                p2 = subprocess.run(
                    [
                        PYTHON_BIN, str(EVAL_KERNEL_PY),
                        "--op", "conv2d_int8",
                        "--shape", "1x16x16x32_k3x3_oc32_s1_p1",
                        "--tactic-id", tid,
                        "--ca-preset", "rtl_cal",
                        "--backend", "pv",
                        "--write-cache", str(c2_path),
                    ],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    env=_env(),
                )
                self.assertEqual(p2.returncode, 0, msg=f"eval_kernel conv32 ({tid}) failed:\n{p2.stdout}\n{p2.stderr}")
            self.assertEqual(len(json.loads(c2_path.read_text(encoding="utf-8"))["entries"]), 2)

            m_c32 = encode_onnx_model(
                OnnxModel(
                    OnnxGraph(
                        "conv32_tune",
                        [OnnxNode("Conv", ["X", "W", "B"], ["Y"], name="c0", attributes={
                            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                        })],
                        [OnnxTensor("W", [32, 32, 3, 3], ONNX_DTYPE_FLOAT, det_floats(32 * 32 * 9, 601, 0.25)),
                         OnnxTensor("B", [32], ONNX_DTYPE_FLOAT, det_floats(32, 602, 0.03))],
                        [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 32, 16, 16])],
                        [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 32, 16, 16])],
                    )
                )
            )
            base_res = _run_cli_compile_and_host_rt(
                self,
                tag="tune01_base",
                onnx_bytes=m_c32,
                in_shape_nhwc=(1, 16, 16, 32),
                work_dir=td_p,
                exes=[(8, self.exe_k8), (2, self.exe_k2)],
                cost_cache_path=None,
                ca_preset="rtl_cal",
                test_seed=6001,
                max_stall=0,
            )
            tuned_res = _run_cli_compile_and_host_rt(
                self,
                tag="tune01_cached",
                onnx_bytes=m_c32,
                in_shape_nhwc=(1, 16, 16, 32),
                work_dir=td_p,
                exes=[(8, self.exe_k8), (2, self.exe_k2)],
                cost_cache_path=c2_path,
                ca_preset="rtl_cal",
                test_seed=6001,
                max_stall=0,
            )
            # (a) Cache hit confirmed & compiler genuinely switched tactic
            ccs = tuned_res["report"]["cost_cache_summary"]
            self.assertEqual(ccs["load_status"], "loaded")
            self.assertGreaterEqual(ccs["hit_count"], 2)
            self.assertEqual(ccs["warnings"], [])
            self.assertNotEqual(tuned_res["npub_bytes"], base_res["npub_bytes"])
            # (b) Output strictly 0-ULP identical across PV, K0=8, K0=2
            self.assertEqual(tuned_res["out_blobs"][8], base_res["out_blobs"][8])
            self.assertEqual(tuned_res["out_blobs"][2], base_res["out_blobs"][2])
            self.assertEqual(tuned_res["pv_blob"], base_res["pv_blob"])
            # (c) Measured Verilator RTL cycles & CA cycles achieve >= 15% real speedup with cache!
            rtl_speedup_pct = (base_res["sim_cycles"][8] - tuned_res["sim_cycles"][8]) / float(base_res["sim_cycles"][8]) * 100.0
            self.assertGreaterEqual(
                rtl_speedup_pct,
                15.0,
                msg=f"Cached RTL K0=8 speedup {rtl_speedup_pct:.2f}% < 15% (base={base_res['sim_cycles'][8]}, tuned={tuned_res['sim_cycles'][8]})",
            )
            ca_m = CaModel.from_sku("GEN1_4T", ca_preset="rtl_cal")
            ca_base = ca_m.simulate_npub(base_res["npub_bytes"]).total_cycles
            ca_tuned = ca_m.simulate_npub(tuned_res["npub_bytes"]).total_cycles
            self.assertGreaterEqual((ca_base - ca_tuned) / float(ca_base) * 100.0, 15.0)
            # (d) Rewriting `timestamp_utc` in cache MUST keep `.npub` SHA-256 100% identical
            c2_mod = json.loads(c2_path.read_text(encoding="utf-8"))
            for rec in c2_mod["entries"].values():
                rec["timestamp_utc"] = "2099-01-01T00:00:00Z"
            c2_mod_path = td_p / "cache_conv32_ts_mutated.json"
            c2_mod_path.write_text(json.dumps(c2_mod, indent=2), encoding="utf-8")
            tuned_ts_npub = td_p / "tune01_ts.npub"
            cp_ts = subprocess.run(
                [
                    PYTHON_BIN, "-m", "sw.compiler.cli", "compile",
                    str(tuned_res["onnx_path"]), "-o", str(tuned_ts_npub),
                    "--sku", "GEN1_4T",
                    "--ca-preset", "rtl_cal",
                    "--calib-json", str(td_p / "tune01_cached_calib.json"),
                    "--cost-cache", str(c2_mod_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                env=_env(),
            )
            self.assertEqual(cp_ts.returncode, 0, msg=cp_ts.stderr)
            self.assertEqual(
                hashlib.sha256(tuned_ts_npub.read_bytes()).hexdigest(),
                hashlib.sha256(tuned_res["npub_bytes"]).hexdigest(),
                msg="Mutating timestamp_utc changed .npub SHA-256!",
            )

    def test_tc_e2e_tune_02_cost_cache_missing_corrupt_stale_poison_fallback(self) -> None:
        """TC-E2E-TUNE-02: Missing / corrupt JSON / wrong schema / stale SHA / poisoned fields in
        `--cost-cache` emit structured `cost_cache_summary.warnings`, safely fall back to Level-1 with
        SHA-256 identical `.npub` + Runtime 0-ULP, and tail-corrupting plugin candidates are 100% refused."""
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            m_c = encode_onnx_model(
                OnnxModel(
                    OnnxGraph(
                        "conv_fb",
                        [OnnxNode("Conv", ["X", "W", "B"], ["Y"], name="c0", attributes={
                            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                        })],
                        [OnnxTensor("W", [16, 16, 3, 3], ONNX_DTYPE_FLOAT, det_floats(16 * 16 * 9, 701, 0.25)),
                         OnnxTensor("B", [16], ONNX_DTYPE_FLOAT, det_floats(16, 702, 0.03))],
                        [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                        [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                    )
                )
            )
            # Compile clean baseline & generate a valid reference cache first
            base_res = _run_cli_compile_and_host_rt(
                self,
                tag="tune02_base",
                onnx_bytes=m_c,
                in_shape_nhwc=(1, 4, 4, 16),
                work_dir=td_p,
                exes=[(8, self.exe_k8)],
                cost_cache_path=None,
                test_seed=7001,
                max_stall=0,
            )
            base_sha = hashlib.sha256(base_res["npub_bytes"]).hexdigest()
            valid_cache = td_p / "valid.json"
            p_ev = subprocess.run(
                [
                    PYTHON_BIN, str(EVAL_KERNEL_PY),
                    "--op", "conv2d_int8", "--shape", "1x4x4x16_k3x3_oc16_s1_p1",
                    "--tactic-id", "all", "--backend", "pv", "--write-cache", str(valid_cache),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                env=_env(),
            )
            self.assertEqual(p_ev.returncode, 0, msg=p_ev.stderr)
            valid_obj = json.loads(valid_cache.read_text(encoding="utf-8"))

            # Construct 5 negative cache inputs
            corrupt_p = td_p / "corrupt.json"
            corrupt_p.write_text("{not valid json", encoding="utf-8")

            bad_schema_p = td_p / "bad_schema.json"
            bad_schema_p.write_text(json.dumps({"schema_version": "0.9", "entries": {}}), encoding="utf-8")

            stale_obj = json.loads(json.dumps(valid_obj))
            new_stale_entries = {}
            for k, rec in stale_obj["entries"].items():
                rec["key"]["sku_sha256"] = "0" * 64
                parts = k.split("|")
                parts[1] = "0" * 16
                new_stale_entries["|".join(parts)] = rec
            stale_obj["entries"] = new_stale_entries
            stale_p = td_p / "stale.json"
            stale_p.write_text(json.dumps(stale_obj), encoding="utf-8")

            poison_obj = json.loads(json.dumps(valid_obj))
            for rec in poison_obj["entries"].values():
                rec["ca_cycles"] = True  # boolean poison
                rec["tail_sentinel_0xde_ok"] = False
            poison_p = td_p / "poison.json"
            poison_p.write_text(json.dumps(poison_obj), encoding="utf-8")

            fault_cases = [
                ("missing", td_p / "nonexistent_cache.json", "CACHE_FILE_NOT_FOUND"),
                ("corrupt", corrupt_p, "CACHE_JSON_CORRUPT"),
                ("schema", bad_schema_p, "CACHE_SCHEMA_MISMATCH"),
                ("stale", stale_p, "CACHE_ENTRY_STALE_HASH"),
                ("poison", poison_p, "CACHE_ENTRY_INVALID_FIELD"),
            ]
            for label, cpath, exp_warn in fault_cases:
                with self.subTest(fault_cache=label):
                    fb_res = _run_cli_compile_and_host_rt(
                        self,
                        tag=f"tune02_{label}",
                        onnx_bytes=m_c,
                        in_shape_nhwc=(1, 4, 4, 16),
                        work_dir=td_p,
                        exes=[(8, self.exe_k8)],
                        cost_cache_path=cpath,
                        test_seed=7001,
                        max_stall=0,
                    )
                    ccs = fb_res["report"]["cost_cache_summary"]
                    self.assertIn(exp_warn, ccs["warnings"], msg=f"[{label}] expected {exp_warn}, got {ccs}")
                    self.assertEqual(ccs["hit_count"], 0)
                    self.assertEqual(hashlib.sha256(fb_res["npub_bytes"]).hexdigest(), base_sha)
                    self.assertEqual(fb_res["out_blobs"][8], base_res["out_blobs"][8])

            # Tail-corrupting / illegal-only plugin MUST be 100% refused from --write-cache
            bad_only_py = td_p / "bad_tail_plugin.py"
            bad_only_py.write_text(
                "from dataclasses import replace\n"
                "from sw.compiler.ir.op_contract import register_tactic\n"
                "from sw.kernels.conv2d_int8 import _build_conv2d_proposal\n\n"
                "@register_tactic('conv2d_int8', 'ext_poison_bad_only', tier=2)\n"
                "def _bad(env, cost_cache):\n"
                "    p = _build_conv2d_proposal(env, cost_cache, tactic_id='ext_poison_bad_only', tier=2,\n"
                "        m_tile=16, n_tile=16, ic_tile=16, loop_order='MN', xbg_weight_resident=False, notes='illegal')\n"
                "    bad_axes = dict(p.tile_axes)\n"
                "    bad_axes.update({'M': 512, 'K': 4096, 'N': 512, 'IC': 512, 'OC': 512})\n"
                "    return [replace(p, m_tile=512, k_tile=4096, n_tile=512, tile_axes=bad_axes)]\n",
                encoding="utf-8",
            )
            refused_cache = td_p / "refused_cache.json"
            p_bad = subprocess.run(
                [
                    PYTHON_BIN, str(EVAL_KERNEL_PY),
                    "--op", "conv2d_int8", "--shape", "1x4x4x16_k3x3_oc16_s1_p1",
                    "--tactic-module", str(bad_only_py),
                    "--tactic-id", "ext_poison_bad_only",
                    "--backend", "pv",
                    "--write-cache", str(refused_cache),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                env=_env(),
            )
            self.assertNotEqual(p_bad.returncode, 0, msg="Illegal-only tactic should fail eval_kernel gate")
            self.assertFalse(refused_cache.exists(), msg="Illegal candidate MUST NEVER be written to cache!")

    def test_tc_e2e_tune_03_runtime_cap_im2col_gate_negative_and_recovery(self) -> None:
        """TC-E2E-TUNE-03: Host C Runtime `CAP_IM2COL (0x20)` negative capability gate:
        Compile genuine vision `.npub` (`req_cap_mask=0x21`) and MLP `.npub` (`req_cap_mask=0x01`) via
        `npuc compile`, then execute real C `npu_model_load()` (`libnpu_runtime_mac.a`, PV + Sim K0=8)
        with `hw_cap_mask=0x01` and `0x00` stubs -> MUST return `NPU_ERR_CAP_MISMATCH (-3)` with 0 alloc /
        0 submit / 0 AXI violations, same `0x01` ctx MUST immediately run `0x01` MLP 0-ULP, and native
        `0x21` HW MUST run vision `.npub` 0-ULP."""
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            # 1) Compile real vision .npub (req_cap_mask = 0x21)
            vis_onnx = encode_onnx_model(
                OnnxModel(
                    OnnxGraph(
                        "vis_cap21",
                        [OnnxNode("Conv", ["X", "W", "B"], ["Y"], name="c0", attributes={
                            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                        })],
                        [OnnxTensor("W", [16, 16, 3, 3], ONNX_DTYPE_FLOAT, det_floats(16 * 16 * 9, 801, 0.25)),
                         OnnxTensor("B", [16], ONNX_DTYPE_FLOAT, det_floats(16, 802, 0.03))],
                        [OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                        [OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 16, 4, 4])],
                    )
                )
            )
            vis_res = _run_cli_compile_and_host_rt(
                self,
                tag="cap21_vis",
                onnx_bytes=vis_onnx,
                in_shape_nhwc=(1, 4, 4, 16),
                work_dir=td_p,
                exes=[(8, self.exe_k8)],
                test_seed=8001,
                max_stall=0,
            )
            self.assertEqual(vis_res["inspect"]["req_cap_mask"], "0x21")

            # 2) Compile real baseline MLP .npub from git fixture (req_cap_mask = 0x01)
            mlp_onnx = FIXTURES_DIR / "mlp2_16x64x64_res.onnx"
            mlp_calib = FIXTURES_DIR / "mlp2_16x64x64_res_calib.json"
            mlp_npub_p = td_p / "mlp_0x01.npub"
            cp_mlp = subprocess.run(
                [
                    PYTHON_BIN, "-m", "sw.compiler.cli", "compile",
                    str(mlp_onnx), "-o", str(mlp_npub_p),
                    "--sku", "GEN1_4T", "--calib-json", str(mlp_calib),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                env=_env(),
            )
            self.assertEqual(cp_mlp.returncode, 0, msg=cp_mlp.stderr)
            mlp_hdr, _, _, _ = unpack_npub(mlp_npub_p.read_bytes())
            self.assertEqual(mlp_hdr.req_cap_mask, 0x01)

            calib_s = json.loads(mlp_calib.read_text(encoding="utf-8"))
            _, mlp_art = compile_onnx_to_npub(str(mlp_onnx), calib_s, sku_name="GEN1_4T")
            sx_m = float(mlp_art.graph_ir.tensors["X"].quant.scale[0])
            zx_m = int(mlp_art.graph_ir.tensors["X"].quant.zero_point[0])
            xm_f = det_floats(16 * 64, 8002, scale=0.9)
            xm_q = [max(-128, min(127, int(round(v / sx_m)) + zx_m)) for v in xm_f]
            ym_ref = eval_graph_int8(mlp_art.graph_ir, mlp_art.quant_data, {"X": xm_q})["Y"]
            mlp_in_p = td_p / "mlp_in.bin"
            mlp_exp_p = td_p / "mlp_exp.bin"
            mlp_in_p.write_bytes(bytes(v & 0xFF for v in xm_q))
            mlp_exp_p.write_bytes(bytes(v & 0xFF for v in ym_ref))

            # 3) Run real C Runtime cap-im2col-gate harness on PVBackend & SimBackend(K0=8)
            proc = subprocess.run(
                [
                    str(self.robust_k8),
                    "cap-im2col-gate",
                    str(vis_res["npub_path"]),
                    str(vis_res["in_path"]),
                    str(vis_res["exp_path"]),
                    str(mlp_npub_p),
                    str(mlp_in_p),
                    str(mlp_exp_p),
                    str(PV_WORKER_PY),
                    "8",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                env=_env(),
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"cap-im2col-gate C Runtime test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

    def test_tc_e2e_v06_vision_demo_postprocess_and_real_model_lowering_contract(self) -> None:
        """TC-E2E-V06: Zero-network offline regression for `apps/vision_demo/model_prep.py`:
        (a) `decode_yolov8_heads` recovers exact synthetic boxes (IoU > 0.99) & class-aware NMS
            suppresses same-class duplicates while preserving different-class overlaps;
        (b) `softmax_top_k` returns normalized Top-5 probabilities (sum <= 1.0) in strict descending order;
        (c) If local cached pretrained `build/vision_demo_models/yolov8n.onnx` (and `resnet18-v1-7.onnx`)
            exists, verifies `prepare_yolov8_npu_onnx(..., 64)` lowers all C2f `Split` nodes to 0 `Split`
            nodes & 1 single pure-NPU subgraph (gracefully bypassing only the optional local-file check
            when large binaries are not downloaded, with 0 SKIPs).
        """
        import numpy as np
        from apps.vision_demo.model_prep import (
            MODELS_DIR,
            cosine_and_sqnr,
            decode_yolov8_heads,
            prepare_resnet18_npu_onnx,
            prepare_yolov8_npu_onnx,
            softmax_top_k,
        )

        # (a) Synthetic 6-head DFL (reg_max=16) box recovery + class-aware NMS
        img_size = 320
        p3_reg = np.zeros((1, 40, 40, 64), dtype=np.float32)
        p3_cls = np.full((1, 40, 40, 80), -10.0, dtype=np.float32)
        p4_reg = np.zeros((1, 20, 20, 64), dtype=np.float32)
        p4_cls = np.full((1, 20, 20, 80), -10.0, dtype=np.float32)
        p5_reg = np.zeros((1, 10, 10, 64), dtype=np.float32)
        p5_cls = np.full((1, 10, 10, 80), -10.0, dtype=np.float32)

        def _set_dfl(reg_arr: np.ndarray, y: int, x: int, bins_ltrb: Tuple[int, int, int, int]) -> None:
            for side, b_idx in enumerate(bins_ltrb):
                reg_arr[0, y, x, side * 16 + b_idx] = 20.0

        # Box 1 (P3 stride 8, cell x=12,y=10 -> cx=100, cy=84): exact [76, 68, 132, 124], class 0 (person)
        _set_dfl(p3_reg, 10, 12, (3, 2, 4, 5))
        p3_cls[0, 10, 12, 0] = 4.0
        # Duplicate of Box 1 (same class 0, lower score, cell x=13,y=10 -> cx=108, cy=84, l=4,t=2,r=3,b=5 -> [76,68,132,124])
        _set_dfl(p3_reg, 10, 13, (4, 2, 3, 5))
        p3_cls[0, 10, 13, 0] = 2.0
        # Different-class overlap on cell x=12,y=11 (cx=100, cy=92, l=3,t=3,r=4,b=4 -> [76,68,132,124]), class 5 (bus)
        _set_dfl(p3_reg, 11, 12, (3, 3, 4, 4))
        p3_cls[0, 11, 12, 5] = 3.0
        # Box 2 (P4 stride 16, cell x=14,y=12 -> cx=232, cy=200, l=2,t=2,r=3,b=2 -> [200,168,280,232]), class 2 (car)
        _set_dfl(p4_reg, 12, 14, (2, 2, 3, 2))
        p4_cls[0, 12, 14, 2] = 2.5

        dets = decode_yolov8_heads([p3_reg, p3_cls, p4_reg, p4_cls, p5_reg, p5_cls], img_size=img_size, conf_thresh=0.25, iou_thresh=0.45)
        self.assertEqual(len(dets), 3, msg=f"Expected 3 boxes after class-aware NMS (1 duplicate suppressed), got {dets}")
        self.assertEqual([d["class_id"] for d in dets], [0, 5, 2])
        self.assertGreater(dets[0]["score"], dets[1]["score"])
        self.assertGreater(dets[1]["score"], dets[2]["score"])

        gt_boxes = {
            0: (76.0, 68.0, 132.0, 124.0),
            5: (76.0, 68.0, 132.0, 124.0),
            2: (200.0, 168.0, 280.0, 232.0),
        }
        for d in dets:
            iou = _box_iou(tuple(d["box"]), gt_boxes[d["class_id"]])
            self.assertGreater(iou, 0.99, msg=f"Decoded box {d} IoU {iou:.5f} <= 0.99 vs GT {gt_boxes[d['class_id']]}")

        # Verify cosine_and_sqnr helper contract
        ref_arr = np.linspace(-2.0, 2.0, 256, dtype=np.float32)
        c_eq, s_eq = cosine_and_sqnr(ref_arr, ref_arr)
        self.assertEqual(c_eq, 1.0)
        self.assertEqual(s_eq, 120.0)
        c_noisy, s_noisy = cosine_and_sqnr(ref_arr, ref_arr + 0.01)
        self.assertGreater(c_noisy, 0.999)
        self.assertGreater(s_noisy, 35.0)

        # (b) softmax_top_k numerical stability, strict descending order & probability sum <= 1.0
        logits = np.full((1000,), 500.0, dtype=np.float32)
        planted = [(281, 510.0), (207, 508.5), (468, 507.2), (705, 506.0), (817, 505.1)]
        for cid, val in planted:
            logits[cid] = val
        top5 = softmax_top_k(logits, k=5)
        self.assertEqual(len(top5), 5)
        self.assertEqual([item["class_id"] for item in top5], [cid for cid, _ in planted])
        probs = [float(item["prob"]) for item in top5]
        for i in range(len(probs) - 1):
            self.assertGreater(probs[i], probs[i + 1], msg=f"Top-5 probs not strictly descending: {probs}")
        self.assertGreater(probs[-1], 0.0)
        self.assertLessEqual(sum(probs), 1.0 + 1e-5, msg=f"Top-5 prob sum exceeded 1.0: {sum(probs)}")

        # (c) Real pretrained ONNX lowering contract (optional local cache check, zero network, 0 SKIPs)
        isa = IsaSpec.load_default()
        cap_tbl = CapabilityTable(isa, sku_name="GEN1_4T")

        yolo_cached = MODELS_DIR / "yolov8n.onnx"
        if yolo_cached.is_file():
            lowered_yolo, head_names = prepare_yolov8_npu_onnx(yolo_cached, img_size=64)
            self.assertEqual(len(head_names), 6)
            dec_m = decode_onnx_bytes(lowered_yolo)
            split_nodes = [n.name for n in dec_m.graph.nodes if n.op_type == "Split"]
            self.assertEqual(split_nodes, [], msg=f"Expected 0 Split nodes after lowering, found {split_nodes}")
            raw_g, _ = import_onnx(lowered_yolo)
            part_g = partition_graph_acyclic(raw_g, cap_tbl)
            self.assertEqual(len(part_g.subgraphs), 1, msg=f"Expected 1 pure-NPU subgraph for YOLOv8n, got {len(part_g.subgraphs)}")
            self.assertEqual(part_g.subgraphs[0].target, "NPU")

        resnet_cached = MODELS_DIR / "resnet18-v1-7.onnx"
        if resnet_cached.is_file():
            lowered_res, res_outs = prepare_resnet18_npu_onnx(resnet_cached, img_size=224)
            self.assertEqual(len(res_outs), 1)
            dec_r = decode_onnx_bytes(lowered_res)
            leftover = [n.op_type for n in dec_r.graph.nodes if n.op_type in ("GlobalAveragePool", "Flatten", "Gemm")]
            self.assertEqual(leftover, [], msg=f"Unexpected unlowered ResNet-18 tail ops: {leftover}")
            raw_r, _ = import_onnx(lowered_res)
            part_r = partition_graph_acyclic(raw_r, cap_tbl)
            self.assertEqual(len(part_r.subgraphs), 1)
            self.assertEqual(part_r.subgraphs[0].target, "NPU")


if __name__ == "__main__":
    unittest.main()
