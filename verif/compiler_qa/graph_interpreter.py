# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §1.2, §2.2, §2.3, §3.2.2, §7.2.2, §7.2.4
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/npub_format.py
"""Independent pure-Python FP64 GraphIR interpreter & 256-entry LUT reference for 4.3 Compiler QA.

Strictly zero-shared with `sw/compiler/` internals: implements 2D MLP and 4D NHWC Vision CNN
operators (`Conv2D`, `DWConv`, `BatchNorm`, `MaxPool2d`, `Resize`, `Concat`, `VecSfuLut`,
`Relu`, `Add`) and offline `Conv+BN` FP64 folding + `256-entry LUT` IEEE-754 RNE generation
directly from the frozen architecture & algorithm specifications.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from sw.compiler.ir.graph_ir import GraphIR


def _matmul_2d(a: List[float], m: int, k: int, b: List[float], n: int, trans_b: bool = False) -> List[float]:
    out = [0.0] * (m * n)
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for t in range(k):
                av = a[i * k + t]
                bv = b[j * k + t] if trans_b else b[t * n + j]
                acc += av * bv
            out[i * n + j] = acc
    return out


def _apply_option_a_act_fp64(vals: List[float], act: str) -> List[float]:
    act_u = act.upper()
    if act_u == "RELU":
        return [v if v > 0.0 else 0.0 for v in vals]
    if act_u == "RELU6":
        return [min(max(v, 0.0), 6.0) for v in vals]
    return vals


def fold_conv_bn_fp64(
    weights: Sequence[float],
    bias: Optional[Sequence[float]],
    gamma: Sequence[float],
    beta: Sequence[float],
    mean: Sequence[float],
    var: Sequence[float],
    eps: float,
    c_out: int,
) -> Tuple[List[float], List[float]]:
    """Independent IEEE-754 FP64 Conv2D/DWConv + BatchNorm algebraic fold (HWIO / tap-major C_out-last)."""
    alphas = [float(gamma[c]) / math.sqrt(float(var[c]) + float(eps)) for c in range(c_out)]
    k_eff = len(weights) // c_out
    w_folded = [0.0] * len(weights)
    for k in range(k_eff):
        base = k * c_out
        for c in range(c_out):
            w_folded[base + c] = alphas[c] * float(weights[base + c])
    b_folded = [
        alphas[c] * ((float(bias[c]) if bias is not None else 0.0) - float(mean[c])) + float(beta[c])
        for c in range(c_out)
    ]
    return w_folded, b_folded


def _eval_scalar_nonlinear_fp64(func_id: str, x: float) -> float:
    fid = func_id.strip().lower()
    if fid == "silu":
        if x >= 0.0:
            sig = 1.0 / (1.0 + math.exp(-x))
        else:
            ex = math.exp(x)
            sig = ex / (1.0 + ex)
        return x * sig
    if fid == "sigmoid":
        if x >= 0.0:
            return 1.0 / (1.0 + math.exp(-x))
        ex = math.exp(x)
        return ex / (1.0 + ex)
    if fid == "relu":
        return x if x > 0.0 else 0.0
    if fid == "relu6":
        return min(max(x, 0.0), 6.0)
    if fid in ("affine", "affine_requant", "identity", "rescale"):
        return x
    if fid == "gelu":
        return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
    if fid == "tanh":
        return math.tanh(x)
    raise ValueError(f"Unsupported independent LUT func_id: {func_id!r}")


def _rne_fp64_to_int(u: float) -> int:
    """IEEE-754 Round-to-Nearest-Even (RNE) from FP64 to Python int."""
    # Python 3 `round()` implements exact IEEE-754 ties-to-even on finite floats.
    return int(round(float(u)))


def generate_lut_256_fp64_rne(
    func_id: str,
    dtype: str,
    s_in: float,
    z_in: int,
    s_out: float,
    z_out: int,
) -> bytes:
    """Independent 256-entry LUT table generator in FP64 + IEEE-754 RNE (Algo §4.3.1)."""
    dt = dtype.strip().upper()
    if dt == "INT8":
        q_min, q_max = -128, 127
    elif dt == "UINT8":
        q_min, q_max = 0, 255
    else:
        raise ValueError(f"Unsupported LUT dtype: {dtype!r}")

    out = bytearray(256)
    s_in_f = float(s_in)
    s_out_f = float(s_out)
    for idx in range(256):
        q_in = (idx - 256) if (dt == "INT8" and idx >= 128) else idx
        r_in = s_in_f * float(q_in - int(z_in))
        r_out = _eval_scalar_nonlinear_fp64(func_id, r_in)
        u = r_out / s_out_f + float(int(z_out))
        q_out = max(q_min, min(q_max, _rne_fp64_to_int(u)))
        out[idx] = q_out & 0xFF
    return bytes(out)


def conv2d_nhwc_fp64(
    x: Sequence[float],
    in_shape: Tuple[int, int, int, int],
    w_hwio: Sequence[float],
    kh: int,
    kw: int,
    c_out: int,
    *,
    bias: Optional[Sequence[float]] = None,
    strides: Tuple[int, int] = (1, 1),
    pads: Tuple[int, int, int, int] = (0, 0, 0, 0),
    dilations: Tuple[int, int] = (1, 1),
) -> Tuple[List[float], Tuple[int, int, int, int]]:
    """Independent IEEE-754 FP64 4D NHWC Conv2D reference (weights in HWIO layout)."""
    n, ih, iw, ic = in_shape
    sh, sw = strides
    pt, pb, pl, pr = pads
    dh, dw = dilations
    oh = (ih + pt + pb - dh * (kh - 1) - 1) // sh + 1
    ow = (iw + pl + pr - dw * (kw - 1) - 1) // sw + 1
    out = [0.0] * (n * oh * ow * c_out)
    for bi in range(n):
        for oy in range(oh):
            for ox in range(ow):
                out_base = ((bi * oh + oy) * ow + ox) * c_out
                for oc in range(c_out):
                    acc = float(bias[oc]) if bias is not None else 0.0
                    for r in range(kh):
                        iy = oy * sh - pt + r * dh
                        if iy < 0 or iy >= ih:
                            continue
                        for s in range(kw):
                            ix = ox * sw - pl + s * dw
                            if ix < 0 or ix >= iw:
                                continue
                            x_base = ((bi * ih + iy) * iw + ix) * ic
                            w_base = (r * kw + s) * ic * c_out
                            for ci in range(ic):
                                acc += float(x[x_base + ci]) * float(w_hwio[w_base + ci * c_out + oc])
                    out[out_base + oc] = acc
    return out, (n, oh, ow, c_out)


def dwconv_nhwc_fp64(
    x: Sequence[float],
    in_shape: Tuple[int, int, int, int],
    w_hwc: Sequence[float],
    kh: int,
    kw: int,
    *,
    bias: Optional[Sequence[float]] = None,
    strides: Tuple[int, int] = (1, 1),
    pads: Tuple[int, int, int, int] = (0, 0, 0, 0),
    dilations: Tuple[int, int] = (1, 1),
) -> Tuple[List[float], Tuple[int, int, int, int]]:
    """Independent IEEE-754 FP64 4D NHWC Depthwise Conv2D reference (weights in HWC tap-major)."""
    n, ih, iw, c = in_shape
    sh, sw = strides
    pt, pb, pl, pr = pads
    dh, dw = dilations
    oh = (ih + pt + pb - dh * (kh - 1) - 1) // sh + 1
    ow = (iw + pl + pr - dw * (kw - 1) - 1) // sw + 1
    out = [0.0] * (n * oh * ow * c)
    for bi in range(n):
        for oy in range(oh):
            for ox in range(ow):
                out_base = ((bi * oh + oy) * ow + ox) * c
                for ch in range(c):
                    acc = float(bias[ch]) if bias is not None else 0.0
                    for r in range(kh):
                        iy = oy * sh - pt + r * dh
                        if iy < 0 or iy >= ih:
                            continue
                        for s in range(kw):
                            ix = ox * sw - pl + s * dw
                            if ix < 0 or ix >= iw:
                                continue
                            x_idx = ((bi * ih + iy) * iw + ix) * c + ch
                            w_idx = (r * kw + s) * c + ch
                            acc += float(x[x_idx]) * float(w_hwc[w_idx])
                    out[out_base + ch] = acc
    return out, (n, oh, ow, c)


def maxpool2d_nhwc_fp64(
    x: Sequence[float],
    in_shape: Tuple[int, int, int, int],
    kh: int,
    kw: int,
    *,
    strides: Tuple[int, int] = (1, 1),
    pads: Tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Tuple[List[float], Tuple[int, int, int, int]]:
    """Independent IEEE-754 FP64 4D NHWC MaxPool2d reference (-inf outside valid spatial bounds)."""
    n, ih, iw, c = in_shape
    sh, sw = strides
    pt, pb, pl, pr = pads
    oh = (ih + pt + pb - kh) // sh + 1
    ow = (iw + pl + pr - kw) // sw + 1
    out = [0.0] * (n * oh * ow * c)
    for bi in range(n):
        for oy in range(oh):
            for ox in range(ow):
                out_base = ((bi * oh + oy) * ow + ox) * c
                for ch in range(c):
                    best = -math.inf
                    for r in range(kh):
                        iy = oy * sh - pt + r
                        if iy < 0 or iy >= ih:
                            continue
                        for s in range(kw):
                            ix = ox * sw - pl + s
                            if ix < 0 or ix >= iw:
                                continue
                            val = float(x[((bi * ih + iy) * iw + ix) * c + ch])
                            if val > best:
                                best = val
                    out[out_base + ch] = best
    return out, (n, oh, ow, c)


def eval_graph_ir_fp64(
    graph: GraphIR,
    inputs: Dict[str, Sequence[float]],
    const_data: Dict[str, Sequence[float]],
) -> Dict[str, List[float]]:
    """Evaluate a GraphIR subgraph sequence purely in IEEE-754 FP64 (independent of compiler)."""
    env: Dict[str, List[float]] = {}
    for k, v in const_data.items():
        env[k] = [float(x) for x in v]
    for k, v in inputs.items():
        env[k] = [float(x) for x in v]

    for sg in graph.subgraphs:
        for node in sg.nodes:
            op = node.op_type
            attrs = node.attrs
            if op in ("MatMul", "Gemm", "Linear", "FusedLinear"):
                x_name, w_name = node.inputs[0], node.inputs[1]
                x_shape = graph.tensors[x_name].shape
                w_shape = graph.tensors[w_name].shape
                trans_b = bool(attrs.get("trans_b", attrs.get("transB", False)))
                m, k = int(x_shape[0]), int(x_shape[1])
                n = int(w_shape[0]) if trans_b else int(w_shape[1])
                y = _matmul_2d(env[x_name], m, k, env[w_name], n, trans_b=trans_b)
                bias_name = node.inputs[2] if len(node.inputs) >= 3 and node.inputs[2] else attrs.get("bias")
                if bias_name and bias_name in env:
                    bvec = env[bias_name]
                    for i in range(m):
                        for j in range(n):
                            y[i * n + j] += bvec[j]
                act = str(attrs.get("act_type", attrs.get("activation", "NONE"))).upper()
                y = _apply_option_a_act_fp64(y, act)
                res_name = node.inputs[3] if len(node.inputs) >= 4 and node.inputs[3] else attrs.get("residual")
                if res_name and res_name in env:
                    rvec = env[res_name]
                    y = [a + b for a, b in zip(y, rvec)]
                env[node.outputs[0]] = y
            elif op == "Conv2D":
                x_name, w_name = node.inputs[0], node.inputs[1]
                x_shape = tuple(int(d) for d in graph.tensors[x_name].shape)
                out_shape = tuple(int(d) for d in graph.tensors[node.outputs[0]].shape)
                kh, kw = tuple(int(v) for v in attrs.get("kernel_hw", (1, 1)))
                strides = tuple(int(v) for v in attrs.get("strides", (1, 1)))
                pads = tuple(int(v) for v in attrs.get("pads", (0, 0, 0, 0)))
                dils = tuple(int(v) for v in attrs.get("dilations", (1, 1)))
                bias_name = node.inputs[2] if len(node.inputs) >= 3 and node.inputs[2] else None
                bvec = env[bias_name] if (bias_name and bias_name in env) else None
                y, _ = conv2d_nhwc_fp64(
                    env[x_name], x_shape, env[w_name], kh, kw, out_shape[3],  # type: ignore[arg-type]
                    bias=bvec, strides=strides, pads=pads, dilations=dils,  # type: ignore[arg-type]
                )
                act = str(attrs.get("act_type", "NONE")).upper()
                y = _apply_option_a_act_fp64(y, act)
                res_name = node.inputs[3] if len(node.inputs) >= 4 and node.inputs[3] else None
                if res_name and res_name in env:
                    y = [a + b for a, b in zip(y, env[res_name])]
                env[node.outputs[0]] = y
            elif op == "DWConv":
                x_name, w_name = node.inputs[0], node.inputs[1]
                x_shape = tuple(int(d) for d in graph.tensors[x_name].shape)
                kh, kw = tuple(int(v) for v in attrs.get("kernel_hw", (3, 3)))
                strides = tuple(int(v) for v in attrs.get("strides", (1, 1)))
                pads = tuple(int(v) for v in attrs.get("pads", (0, 0, 0, 0)))
                dils = tuple(int(v) for v in attrs.get("dilations", (1, 1)))
                bias_name = node.inputs[2] if len(node.inputs) >= 3 and node.inputs[2] else None
                bvec = env[bias_name] if (bias_name and bias_name in env) else None
                y, _ = dwconv_nhwc_fp64(
                    env[x_name], x_shape, env[w_name], kh, kw,  # type: ignore[arg-type]
                    bias=bvec, strides=strides, pads=pads, dilations=dils,  # type: ignore[arg-type]
                )
                act = str(attrs.get("act_type", "NONE")).upper()
                y = _apply_option_a_act_fp64(y, act)
                env[node.outputs[0]] = y
            elif op == "MaxPool2d":
                x_name = node.inputs[0]
                x_shape = tuple(int(d) for d in graph.tensors[x_name].shape)
                kh, kw = tuple(int(v) for v in attrs.get("kernel_hw", (2, 2)))
                strides = tuple(int(v) for v in attrs.get("strides", (1, 1)))
                pads = tuple(int(v) for v in attrs.get("pads", (0, 0, 0, 0)))
                y, _ = maxpool2d_nhwc_fp64(
                    env[x_name], x_shape, kh, kw, strides=strides, pads=pads  # type: ignore[arg-type]
                )
                env[node.outputs[0]] = y
            elif op == "VecSfuLut":
                func_id = str(attrs.get("func_id", "silu"))
                env[node.outputs[0]] = [_eval_scalar_nonlinear_fp64(func_id, v) for v in env[node.inputs[0]]]
            elif op == "Concat":
                axis = int(attrs.get("axis", 3))
                if axis != 3:
                    raise ValueError(f"Independent FP64 Concat only supports NHWC axis=3, got {axis}")
                in_shapes = [tuple(int(d) for d in graph.tensors[t].shape) for t in node.inputs]
                n, h, w, _ = in_shapes[0]
                out_vals: List[float] = []
                for idx_hw in range(n * h * w):
                    for tname, shp in zip(node.inputs, in_shapes):
                        ci = shp[3]
                        base_i = idx_hw * ci
                        out_vals.extend(env[tname][base_i : base_i + ci])
                env[node.outputs[0]] = out_vals
            elif op == "Resize":
                x_name = node.inputs[0]
                n, ih, iw, c = tuple(int(d) for d in graph.tensors[x_name].shape)
                _, oh, ow, _ = tuple(int(d) for d in graph.tensors[node.outputs[0]].shape)
                sh_scale = float(ih) / float(oh)
                sw_scale = float(iw) / float(ow)
                src = env[x_name]
                out_vals = [0.0] * (n * oh * ow * c)
                for bi in range(n):
                    for oy in range(oh):
                        iy = min(ih - 1, int(math.floor(oy * sh_scale)))
                        for ox in range(ow):
                            ix = min(iw - 1, int(math.floor(ox * sw_scale)))
                            s_base = ((bi * ih + iy) * iw + ix) * c
                            d_base = ((bi * oh + oy) * ow + ox) * c
                            out_vals[d_base : d_base + c] = src[s_base : s_base + c]
                env[node.outputs[0]] = out_vals
            elif op == "Add":
                a = env[node.inputs[0]]
                b = env[node.inputs[1]]
                if len(a) == len(b):
                    env[node.outputs[0]] = [x + y for x, y in zip(a, b)]
                elif len(a) % len(b) == 0:
                    n = len(b)
                    env[node.outputs[0]] = [a[i] + b[i % n] for i in range(len(a))]
                else:
                    raise ValueError(f"Unsupported Add broadcast: {len(a)} vs {len(b)}")
            elif op in ("Relu", "ReLU"):
                env[node.outputs[0]] = [v if v > 0.0 else 0.0 for v in env[node.inputs[0]]]
            else:
                raise ValueError(f"Unsupported op_type in independent FP64 GraphIR interpreter: {op}")

    return env
