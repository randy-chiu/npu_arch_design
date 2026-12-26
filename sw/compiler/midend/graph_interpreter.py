# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §2.3, §6.1, §6.2.3, §6.2.5, §6.2.6, §7.3, §8.3
# Contracts: sw/compiler/ir/graph_ir.py, arch/configs/npu_isa_v1.jsonc
"""Pure-Python FP64 & Bit-Exact INT8/UINT8/FP16 GraphIR Reference Interpreter (aligned with Option A & Vision CNN)."""
from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as _np
except ImportError:  # pragma: no cover - pure-Python fallback
    _np = None

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import GraphIR
from sw.compiler.ir.npu_isa_v1 import ENUMS
from sw.compiler.isa_spec import CompilerError


def shift_round_signed(prod: int, shift_u8: int, round_mode: int = 0) -> int:
    """Bit-exact signed right-shift with RNE(0) or RTZ(1), matching #15 PPU_STORE ruling."""
    if not (0 <= shift_u8 <= 47):
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"shift_amt={shift_u8} out of 0..47")
    if shift_u8 == 0:
        return prod
    neg = prod < 0
    mag = -prod if neg else prod
    quot = mag >> shift_u8
    rem = mag & ((1 << shift_u8) - 1)
    half = 1 << (shift_u8 - 1)
    if round_mode == ENUMS["round_mode"]["RNE"]:
        if rem > half or (rem == half and (quot & 1) == 1):
            quot += 1
    elif round_mode == ENUMS["round_mode"]["RTZ"]:
        pass
    else:
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"Unsupported round_mode={round_mode}")
    return -quot if neg else quot


def eval_unary_lut_fp64(func_id: str, x: float) -> float:
    """Exact IEEE-754 FP64 unary activation / requantization function for 256-entry LUT & reference."""
    fid = func_id.lower()
    if fid == "silu":
        if x < -700.0:
            return 0.0
        if x > 700.0:
            return float(x)
        return float(x) / (1.0 + math.exp(-x))
    if fid == "sigmoid":
        if x < -700.0:
            return 0.0
        if x > 700.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if fid == "relu":
        return float(x) if x > 0.0 else 0.0
    if fid == "hardswish":
        return float(x) * min(max(float(x) + 3.0, 0.0), 6.0) / 6.0
    if fid == "gelu":
        return 0.5 * float(x) * (1.0 + math.erf(float(x) / math.sqrt(2.0)))
    if fid == "mish":
        if x < -700.0:
            return 0.0
        if x > 40.0:
            return float(x)
        return float(x) * math.tanh(math.log1p(math.exp(x)))
    if fid == "tanh":
        return math.tanh(float(x))
    if fid == "affine_requant":
        return float(x)
    raise CompilerError("E_FE_UNSUPPORTED_OP", "midend", f"Unsupported LUT func_id={func_id!r}")


def _clamp_i8(v: int) -> int:
    return -128 if v < -128 else (127 if v > 127 else v)


def _clamp_u8(v: int) -> int:
    return 0 if v < 0 else (255 if v > 255 else v)


def _clamp_dtype(v: int, dtype: str) -> int:
    return _clamp_u8(v) if dtype == "UINT8" else _clamp_i8(v)


def _raw_byte_to_q(raw: int, dtype: str) -> int:
    b = raw & 0xFF
    if dtype == "UINT8":
        return b
    return b - 256 if b >= 128 else b


def _to_fp32(val: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _fp16_u16_to_float(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", int(bits) & 0xFFFF))[0])


def _to_fp16_float(val: float) -> float:
    v = float(val)
    if v > 65504.0:
        v = 65504.0
    elif v < -65504.0:
        v = -65504.0
    return float(struct.unpack("<e", struct.pack("<e", v))[0])


def _resize_coord(o_idx: int, in_len: int, out_len: int, scale: float, coord_mode: str, align_corners: int) -> float:
    if align_corners == 1:
        if out_len <= 1:
            return 0.0
        return float(o_idx) * float(in_len - 1) / float(out_len - 1)
    if coord_mode == "half_pixel":
        return (float(o_idx) + 0.5) / scale - 0.5
    return float(o_idx) / scale


def _concat_along_axis(
    inputs_vals: Sequence[Sequence[Union[float, int]]],
    inputs_shapes: Sequence[Tuple[int, ...]],
    axis: int,
) -> List[Union[float, int]]:
    rank = len(inputs_shapes[0])
    outer = math.prod(inputs_shapes[0][:axis]) if axis > 0 else 1
    inner = math.prod(inputs_shapes[0][axis + 1 :]) if axis + 1 < rank else 1
    out: List[Union[float, int]] = []
    for o_i in range(outer):
        for vals, shp in zip(inputs_vals, inputs_shapes):
            chunk = shp[axis] * inner
            base = o_i * chunk
            out.extend(vals[base : base + chunk])
    return out


def _split_along_axis(
    vals: Sequence[Union[float, int]],
    shape: Tuple[int, ...],
    axis: int,
    splits: Sequence[int],
) -> List[List[Union[float, int]]]:
    rank = len(shape)
    outer = math.prod(shape[:axis]) if axis > 0 else 1
    inner = math.prod(shape[axis + 1 :]) if axis + 1 < rank else 1
    total_chunk = shape[axis] * inner
    outs: List[List[Union[float, int]]] = [[] for _ in splits]
    for o_i in range(outer):
        cursor = o_i * total_chunk
        for s_idx, sp in enumerate(splits):
            sz = sp * inner
            outs[s_idx].extend(vals[cursor : cursor + sz])
            cursor += sz
    return outs


def eval_unary_lut_fp64_np(func_id: str, x: Any) -> Any:
    """Vectorized NumPy IEEE-754 FP64 unary activation matching eval_unary_lut_fp64."""
    fid = func_id.lower()
    if fid == "silu":
        xc = _np.clip(x, -700.0, 700.0)
        return _np.where(x < -700.0, 0.0, _np.where(x > 700.0, x, x / (1.0 + _np.exp(-xc))))
    if fid == "sigmoid":
        xc = _np.clip(x, -700.0, 700.0)
        return _np.where(x < -700.0, 0.0, _np.where(x > 700.0, 1.0, 1.0 / (1.0 + _np.exp(-xc))))
    if fid == "relu":
        return _np.maximum(x, 0.0)
    if fid == "hardswish":
        return x * _np.clip(x + 3.0, 0.0, 6.0) / 6.0
    if fid == "gelu":
        inv_s2 = 1.0 / math.sqrt(2.0)
        flat = x.ravel()
        out = _np.fromiter((0.5 * v * (1.0 + math.erf(v * inv_s2)) for v in flat), dtype=_np.float64, count=flat.size)
        return out.reshape(x.shape)
    if fid == "mish":
        xc = _np.clip(x, -700.0, 40.0)
        return _np.where(x < -700.0, 0.0, _np.where(x > 40.0, x, x * _np.tanh(_np.log1p(_np.exp(xc)))))
    if fid == "tanh":
        return _np.tanh(x)
    if fid == "affine_requant":
        return x.copy()
    raise CompilerError("E_FE_UNSUPPORTED_OP", "midend", f"Unsupported LUT func_id={func_id!r}")


def _eval_graph_fp64_np(
    graph: GraphIR,
    data: TensorDataStore,
    inputs: Dict[str, Any],
    *,
    skip_cpu_subgraphs: bool = False,
) -> Dict[str, Any]:
    """Vectorized NumPy IEEE-754 FP64 GraphIR evaluator (lazy weight conversion, chunked Im2Col)."""
    arr_env: Dict[str, Any] = {}
    for k, vals in inputs.items():
        arr_env[k] = _np.asarray(vals, dtype=_np.float64).ravel()

    def _get(name: str) -> Any:
        arr = arr_env.get(name)
        if arr is not None:
            return arr
        raw = data.float_tensors[name]
        arr = _np.asarray(raw, dtype=_np.float64).ravel()
        arr_env[name] = arr
        return arr

    # Strip-chunking limit (~64 MB peak col buffer for huge 640x640 Conv2D)
    max_col_elems = 8 * 1024 * 1024

    for sg in graph.subgraphs:
        if skip_cpu_subgraphs and sg.target == "CPU":
            continue
        for node in sg.nodes:
            op = node.op_type
            if op == "Linear":
                m, k_dim = graph.tensors[node.inputs[0]].shape
                _, n_dim = graph.tensors[node.inputs[1]].shape
                x = _get(node.inputs[0]).reshape(m, k_dim)
                w = _get(node.inputs[1]).reshape(k_dim, n_dim)
                bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                act_type = str(node.attrs.get("act_type", "NONE"))
                idx_next = 2
                b = _get(node.inputs[idx_next]) if bias_en else None
                if bias_en:
                    idx_next += 1
                res = _get(node.inputs[idx_next]) if res_en else None

                out = x @ w
                if b is not None:
                    out = out + b.reshape(1, n_dim)
                if act_type == "RELU":
                    _np.maximum(out, 0.0, out=out)
                elif act_type in ("CLAMP", "RELU6"):
                    cmin = float(node.attrs.get("clamp_min", -1e30))
                    cmax = float(node.attrs.get("clamp_max", 1e30))
                    _np.clip(out, cmin, cmax, out=out)
                if res is not None:
                    out = out + res.reshape(m, n_dim)
                arr_env[node.outputs[0]] = out.ravel()

            elif op == "Conv2D":
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                kh, kw, _, c_out = graph.tensors[node.inputs[1]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                sh, sw = (int(node.attrs["strides"][0]), int(node.attrs["strides"][1]))
                pt, pb, pl, pr = (int(p) for p in node.attrs["pads"])
                dh, dw = (int(d) for d in node.attrs.get("dilations", (1, 1)))
                bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                act_type = str(node.attrs.get("act_type", "NONE"))
                idx_next = 2
                b = _get(node.inputs[idx_next]) if bias_en else None
                if bias_en:
                    idx_next += 1
                res = _get(node.inputs[idx_next]) if res_en else None

                x_4d = _get(node.inputs[0]).reshape(n_b, h_in, w_in, c_in)
                k_eff = kh * kw * c_in
                w_2d = _get(node.inputs[1]).reshape(k_eff, c_out)

                if kh == 1 and kw == 1 and sh == 1 and sw == 1 and pt == 0 and pb == 0 and pl == 0 and pr == 0:
                    out = (x_4d.reshape(n_b * h_out * w_out, c_in) @ w_2d).reshape(n_b, h_out, w_out, c_out)
                else:
                    if pt or pb or pl or pr:
                        x_pad = _np.pad(x_4d, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant", constant_values=0.0)
                    else:
                        x_pad = x_4d
                    row_elems = max(1, n_b * w_out * k_eff)
                    strip_h = max(1, min(h_out, max_col_elems // row_elems))
                    out = _np.empty((n_b, h_out, w_out, c_out), dtype=_np.float64)
                    for oh0 in range(0, h_out, strip_h):
                        oh1 = min(h_out, oh0 + strip_h)
                        cur_h = oh1 - oh0
                        col = _np.empty((n_b, cur_h, w_out, kh, kw, c_in), dtype=_np.float64)
                        for r in range(kh):
                            ih_start = oh0 * sh + r * dh
                            ih_stop = (oh1 - 1) * sh + r * dh + 1
                            for s in range(kw):
                                iw_start = s * dw
                                iw_stop = (w_out - 1) * sw + s * dw + 1
                                col[:, :, :, r, s, :] = x_pad[:, ih_start:ih_stop:sh, iw_start:iw_stop:sw, :]
                        out[:, oh0:oh1, :, :] = (col.reshape(n_b * cur_h * w_out, k_eff) @ w_2d).reshape(
                            n_b, cur_h, w_out, c_out
                        )

                if b is not None:
                    out += b.reshape(1, 1, 1, c_out)
                if act_type == "RELU":
                    _np.maximum(out, 0.0, out=out)
                elif act_type in ("CLAMP", "RELU6"):
                    cmin = float(node.attrs.get("clamp_min", -1e30))
                    cmax = float(node.attrs.get("clamp_max", 1e30))
                    _np.clip(out, cmin, cmax, out=out)
                if res is not None:
                    out += res.reshape(n_b, h_out, w_out, c_out)
                arr_env[node.outputs[0]] = out.ravel()

            elif op == "DWConv":
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                kh, kw, _ = graph.tensors[node.inputs[1]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                sh, sw = (int(node.attrs["strides"][0]), int(node.attrs["strides"][1]))
                pt, pb, pl, pr = (int(p) for p in node.attrs["pads"])
                dh, dw = (int(d) for d in node.attrs.get("dilations", (1, 1)))
                bias_en = bool(node.attrs.get("bias_en", False))
                b = _get(node.inputs[2]) if bias_en else None

                x_4d = _get(node.inputs[0]).reshape(n_b, h_in, w_in, c_in)
                w_3d = _get(node.inputs[1]).reshape(kh, kw, c_in)
                if pt or pb or pl or pr:
                    x_pad = _np.pad(x_4d, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant", constant_values=0.0)
                else:
                    x_pad = x_4d
                out = _np.zeros((n_b, h_out, w_out, c_in), dtype=_np.float64)
                for r in range(kh):
                    ih_start = r * dh
                    ih_stop = (h_out - 1) * sh + r * dh + 1
                    for s in range(kw):
                        iw_start = s * dw
                        iw_stop = (w_out - 1) * sw + s * dw + 1
                        out += x_pad[:, ih_start:ih_stop:sh, iw_start:iw_stop:sw, :] * w_3d[r, s, :]
                if b is not None:
                    out += b.reshape(1, 1, 1, c_in)
                arr_env[node.outputs[0]] = out.ravel()

            elif op == "MaxPool2d":
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                kh, kw = (int(node.attrs["kernel_hw"][0]), int(node.attrs["kernel_hw"][1]))
                sh, sw = (int(node.attrs["strides"][0]), int(node.attrs["strides"][1]))
                pt, pb, pl, pr = (int(p) for p in node.attrs["pads"])
                x_4d = _get(node.inputs[0]).reshape(n_b, h_in, w_in, c_in)
                if pt or pb or pl or pr:
                    x_pad = _np.pad(x_4d, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant", constant_values=-_np.inf)
                else:
                    x_pad = x_4d
                out = _np.full((n_b, h_out, w_out, c_in), -_np.inf, dtype=_np.float64)
                for r in range(kh):
                    ih_stop = (h_out - 1) * sh + r + 1
                    for s in range(kw):
                        iw_stop = (w_out - 1) * sw + s + 1
                        _np.maximum(out, x_pad[:, r:ih_stop:sh, s:iw_stop:sw, :], out=out)
                if _np.any(_np.isneginf(out)):
                    out = _np.where(_np.isneginf(out), 0.0, out)
                arr_env[node.outputs[0]] = out.ravel()

            elif op == "Resize":
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                mode = str(node.attrs.get("mode", "nearest")).lower()
                coord_mode = str(node.attrs.get("coord_mode", "asymmetric")).lower()
                align_corners = int(node.attrs.get("align_corners", 0))
                scale_h, scale_w = (float(node.attrs["scales"][0]), float(node.attrs["scales"][1]))
                x_4d = _get(node.inputs[0]).reshape(n_b, h_in, w_in, c_in)

                oh_v = _np.arange(h_out, dtype=_np.float64)
                ow_v = _np.arange(w_out, dtype=_np.float64)
                if align_corners == 1:
                    fy = _np.zeros_like(oh_v) if h_out <= 1 else oh_v * float(h_in - 1) / float(h_out - 1)
                    fx = _np.zeros_like(ow_v) if w_out <= 1 else ow_v * float(w_in - 1) / float(w_out - 1)
                elif coord_mode == "half_pixel":
                    fy = (oh_v + 0.5) / scale_h - 0.5
                    fx = (ow_v + 0.5) / scale_w - 0.5
                else:
                    fy = oh_v / scale_h
                    fx = ow_v / scale_w

                if mode == "nearest":
                    off = 0.5 if coord_mode == "half_pixel" else 0.0
                    iy = _np.clip(_np.floor(fy + off).astype(_np.int64), 0, h_in - 1)
                    ix = _np.clip(_np.floor(fx + off).astype(_np.int64), 0, w_in - 1)
                    out = x_4d[:, iy[:, None], ix[None, :], :]
                else:
                    fy_c = _np.clip(fy, 0.0, float(h_in - 1))
                    fx_c = _np.clip(fx, 0.0, float(w_in - 1))
                    y0 = _np.floor(fy_c).astype(_np.int64)
                    x0 = _np.floor(fx_c).astype(_np.int64)
                    y1 = _np.minimum(h_in - 1, y0 + 1)
                    x1 = _np.minimum(w_in - 1, x0 + 1)
                    wy = (fy_c - y0).reshape(1, h_out, 1, 1)
                    wx = (fx_c - x0).reshape(1, 1, w_out, 1)
                    v00 = x_4d[:, y0[:, None], x0[None, :], :]
                    v01 = x_4d[:, y0[:, None], x1[None, :], :]
                    v10 = x_4d[:, y1[:, None], x0[None, :], :]
                    v11 = x_4d[:, y1[:, None], x1[None, :], :]
                    out = (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy
                arr_env[node.outputs[0]] = out.ravel()

            elif op == "Concat":
                axis = int(node.attrs.get("axis", 3))
                parts = [_get(t).reshape(graph.tensors[t].shape) for t in node.inputs]
                arr_env[node.outputs[0]] = _np.concatenate(parts, axis=axis).ravel()

            elif op == "Split":
                axis = int(node.attrs.get("axis", 3))
                splits = [int(s) for s in node.attrs["split"]]
                src = _get(node.inputs[0]).reshape(graph.tensors[node.inputs[0]].shape)
                indices = _np.cumsum(splits)[:-1]
                for o_name, chunk in zip(node.outputs, _np.split(src, indices, axis=axis)):
                    arr_env[o_name] = _np.ascontiguousarray(chunk).ravel()

            elif op == "GlobalAveragePool":
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                x_4d = _get(node.inputs[0]).reshape(n_b, h_in, w_in, c_in)
                arr_env[node.outputs[0]] = x_4d.mean(axis=(1, 2), dtype=_np.float64).ravel()

            elif op == "Flatten":
                arr_env[node.outputs[0]] = _get(node.inputs[0]).copy()

            elif op == "Sigmoid":
                arr_env[node.outputs[0]] = eval_unary_lut_fp64_np("sigmoid", _get(node.inputs[0]))

            elif op == "Mul":
                arr_env[node.outputs[0]] = _get(node.inputs[0]) * _get(node.inputs[1])

            elif op == "VecSfuLut":
                fid = str(node.attrs.get("func_id", "silu"))
                arr_env[node.outputs[0]] = eval_unary_lut_fp64_np(fid, _get(node.inputs[0]))

            elif op == "BatchNormalization":
                x = _get(node.inputs[0])
                c_dim = graph.tensors[node.inputs[0]].shape[-1]
                gamma = _get(node.inputs[1]).reshape(1, c_dim)
                beta = _get(node.inputs[2]).reshape(1, c_dim)
                mean = _get(node.inputs[3]).reshape(1, c_dim)
                var = _get(node.inputs[4]).reshape(1, c_dim)
                eps = float(node.attrs.get("epsilon", 1e-5))
                inv_std = 1.0 / _np.sqrt(_np.maximum(var + eps, 1e-12))
                arr_env[node.outputs[0]] = ((x.reshape(-1, c_dim) - mean) * inv_std * gamma + beta).ravel()

            elif op == "BiasAdd":
                x = _get(node.inputs[0])
                b = _get(node.inputs[1])
                c_dim = graph.tensors[node.inputs[0]].shape[-1]
                arr_env[node.outputs[0]] = (x.reshape(-1, c_dim) + b.reshape(1, c_dim)).ravel()

            elif op == "Relu":
                arr_env[node.outputs[0]] = _np.maximum(_get(node.inputs[0]), 0.0)

            elif op == "Clip":
                cmin = float(node.attrs.get("clamp_min", -128.0))
                cmax = float(node.attrs.get("clamp_max", 127.0))
                arr_env[node.outputs[0]] = _np.clip(_get(node.inputs[0]), cmin, cmax)

            elif op == "ResidualAdd":
                arr_env[node.outputs[0]] = _get(node.inputs[0]) + _get(node.inputs[1])

            else:
                raise CompilerError("E_FE_UNSUPPORTED_OP", "midend", f"FP64 interpreter unsupported op {op!r}")

    return arr_env


def eval_graph_fp64(
    graph: GraphIR,
    data: TensorDataStore,
    inputs: Dict[str, List[float]],
    *,
    skip_cpu_subgraphs: bool = False,
) -> Dict[str, List[float]]:
    """Execute GraphIR in IEEE-754 FP64; returns dict of all tensor values for calibration/QA.

    Uses optional NumPy vectorized float64 fast path when available, falling back to pure Python.
    """
    if _np is not None:
        arr_env = _eval_graph_fp64_np(graph, data, inputs, skip_cpu_subgraphs=skip_cpu_subgraphs)
        env: Dict[str, List[float]] = {k: list(vals) for k, vals in data.float_tensors.items()}
        for k, arr in arr_env.items():
            if k not in data.float_tensors:
                env[k] = arr.tolist()
        return env

    env = {}
    for k, vals in data.float_tensors.items():
        env[k] = [float(v) for v in vals]
    for k, vals in inputs.items():
        env[k] = [float(v) for v in vals]

    for sg in graph.subgraphs:
        if skip_cpu_subgraphs and sg.target == "CPU":
            continue
        for node in sg.nodes:
            op = node.op_type
            if op == "Linear":
                x = env[node.inputs[0]]
                w = env[node.inputs[1]]
                m, k_dim = graph.tensors[node.inputs[0]].shape
                _, n_dim = graph.tensors[node.inputs[1]].shape
                bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                act_type = str(node.attrs.get("act_type", "NONE"))
                idx_next = 2
                b = env[node.inputs[idx_next]] if bias_en else None
                if bias_en:
                    idx_next += 1
                res = env[node.inputs[idx_next]] if res_en else None

                out = [0.0] * (m * n_dim)
                cmin = float(node.attrs.get("clamp_min", -1e30))
                cmax = float(node.attrs.get("clamp_max", 1e30))
                for mi in range(m):
                    x_row = mi * k_dim
                    o_row = mi * n_dim
                    for ni in range(n_dim):
                        acc = 0.0
                        for ki in range(k_dim):
                            acc += x[x_row + ki] * w[ki * n_dim + ni]
                        if b is not None:
                            acc += b[ni]
                        if act_type == "RELU":
                            acc = acc if acc > 0.0 else 0.0
                        elif act_type in ("CLAMP", "RELU6"):
                            acc = min(max(acc, cmin), cmax)
                        if res is not None:
                            acc += res[o_row + ni]
                        out[o_row + ni] = acc
                env[node.outputs[0]] = out

            elif op == "Conv2D":
                x = env[node.inputs[0]]
                w = env[node.inputs[1]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                kh, kw, _, c_out = graph.tensors[node.inputs[1]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                sh, sw = (int(node.attrs["strides"][0]), int(node.attrs["strides"][1]))
                pt, pb, pl, pr = (int(p) for p in node.attrs["pads"])
                dh, dw = (int(d) for d in node.attrs.get("dilations", (1, 1)))
                bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                act_type = str(node.attrs.get("act_type", "NONE"))
                idx_next = 2
                b = env[node.inputs[idx_next]] if bias_en else None
                if bias_en:
                    idx_next += 1
                res = env[node.inputs[idx_next]] if res_en else None
                cmin = float(node.attrs.get("clamp_min", -1e30))
                cmax = float(node.attrs.get("clamp_max", 1e30))

                out = [0.0] * (n_b * h_out * w_out * c_out)
                for ni in range(n_b):
                    for oh in range(h_out):
                        for ow in range(w_out):
                            o_base = ((ni * h_out + oh) * w_out + ow) * c_out
                            for oc in range(c_out):
                                acc = 0.0
                                for r in range(kh):
                                    ih = oh * sh - pt + r * dh
                                    if ih < 0 or ih >= h_in:
                                        continue
                                    for s in range(kw):
                                        iw = ow * sw - pl + s * dw
                                        if iw < 0 or iw >= w_in:
                                            continue
                                        x_base = ((ni * h_in + ih) * w_in + iw) * c_in
                                        w_tap = (r * kw + s) * c_in
                                        for ic in range(c_in):
                                            acc += x[x_base + ic] * w[(w_tap + ic) * c_out + oc]
                                if b is not None:
                                    acc += b[oc]
                                if act_type == "RELU":
                                    acc = acc if acc > 0.0 else 0.0
                                elif act_type in ("CLAMP", "RELU6"):
                                    acc = min(max(acc, cmin), cmax)
                                if res is not None:
                                    acc += res[o_base + oc]
                                out[o_base + oc] = acc
                env[node.outputs[0]] = out

            elif op == "DWConv":
                x = env[node.inputs[0]]
                w = env[node.inputs[1]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                kh, kw, _ = graph.tensors[node.inputs[1]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                sh, sw = (int(node.attrs["strides"][0]), int(node.attrs["strides"][1]))
                pt, pb, pl, pr = (int(p) for p in node.attrs["pads"])
                dh, dw = (int(d) for d in node.attrs.get("dilations", (1, 1)))
                bias_en = bool(node.attrs.get("bias_en", False))
                b = env[node.inputs[2]] if bias_en else None
                out = [0.0] * (n_b * h_out * w_out * c_in)
                for ni in range(n_b):
                    for oh in range(h_out):
                        for ow in range(w_out):
                            o_base = ((ni * h_out + oh) * w_out + ow) * c_in
                            for c in range(c_in):
                                acc = 0.0
                                for r in range(kh):
                                    ih = oh * sh - pt + r * dh
                                    if ih < 0 or ih >= h_in:
                                        continue
                                    for s in range(kw):
                                        iw = ow * sw - pl + s * dw
                                        if iw < 0 or iw >= w_in:
                                            continue
                                        x_idx = ((ni * h_in + ih) * w_in + iw) * c_in + c
                                        acc += x[x_idx] * w[(r * kw + s) * c_in + c]
                                if b is not None:
                                    acc += b[c]
                                out[o_base + c] = acc
                env[node.outputs[0]] = out

            elif op == "MaxPool2d":
                x = env[node.inputs[0]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                kh, kw = (int(node.attrs["kernel_hw"][0]), int(node.attrs["kernel_hw"][1]))
                sh, sw = (int(node.attrs["strides"][0]), int(node.attrs["strides"][1]))
                pt, pb, pl, pr = (int(p) for p in node.attrs["pads"])
                out = [0.0] * (n_b * h_out * w_out * c_in)
                for ni in range(n_b):
                    for oh in range(h_out):
                        for ow in range(w_out):
                            o_base = ((ni * h_out + oh) * w_out + ow) * c_in
                            for c in range(c_in):
                                best = -float("inf")
                                for r in range(kh):
                                    ih = oh * sh - pt + r
                                    if ih < 0 or ih >= h_in:
                                        continue
                                    for s in range(kw):
                                        iw = ow * sw - pl + s
                                        if iw < 0 or iw >= w_in:
                                            continue
                                        v = x[((ni * h_in + ih) * w_in + iw) * c_in + c]
                                        if v > best:
                                            best = v
                                out[o_base + c] = 0.0 if best == -float("inf") else best
                env[node.outputs[0]] = out

            elif op == "Resize":
                x = env[node.inputs[0]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                mode = str(node.attrs.get("mode", "nearest")).lower()
                coord_mode = str(node.attrs.get("coord_mode", "asymmetric")).lower()
                align_corners = int(node.attrs.get("align_corners", 0))
                scale_h, scale_w = (float(node.attrs["scales"][0]), float(node.attrs["scales"][1]))
                out = [0.0] * (n_b * h_out * w_out * c_in)
                for ni in range(n_b):
                    for oh in range(h_out):
                        fy = _resize_coord(oh, h_in, h_out, scale_h, coord_mode, align_corners)
                        for ow in range(w_out):
                            fx = _resize_coord(ow, w_in, w_out, scale_w, coord_mode, align_corners)
                            o_base = ((ni * h_out + oh) * w_out + ow) * c_in
                            if mode == "nearest":
                                iy = min(h_in - 1, max(0, int(math.floor(fy + (0.5 if coord_mode == "half_pixel" else 0.0)))))
                                ix = min(w_in - 1, max(0, int(math.floor(fx + (0.5 if coord_mode == "half_pixel" else 0.0)))))
                                x_base = ((ni * h_in + iy) * w_in + ix) * c_in
                                out[o_base : o_base + c_in] = x[x_base : x_base + c_in]
                            else:
                                fy_c = min(float(h_in - 1), max(0.0, fy))
                                fx_c = min(float(w_in - 1), max(0.0, fx))
                                y0 = int(math.floor(fy_c))
                                x0 = int(math.floor(fx_c))
                                y1 = min(h_in - 1, y0 + 1)
                                x1 = min(w_in - 1, x0 + 1)
                                wy = fy_c - y0
                                wx = fx_c - x0
                                b00 = ((ni * h_in + y0) * w_in + x0) * c_in
                                b01 = ((ni * h_in + y0) * w_in + x1) * c_in
                                b10 = ((ni * h_in + y1) * w_in + x0) * c_in
                                b11 = ((ni * h_in + y1) * w_in + x1) * c_in
                                for c in range(c_in):
                                    v0 = x[b00 + c] * (1.0 - wx) + x[b01 + c] * wx
                                    v1 = x[b10 + c] * (1.0 - wx) + x[b11 + c] * wx
                                    out[o_base + c] = v0 * (1.0 - wy) + v1 * wy
                env[node.outputs[0]] = out

            elif op == "Concat":
                axis = int(node.attrs.get("axis", 3))
                in_vals = [env[t] for t in node.inputs]
                in_shps = [graph.tensors[t].shape for t in node.inputs]
                env[node.outputs[0]] = [float(v) for v in _concat_along_axis(in_vals, in_shps, axis)]

            elif op == "Split":
                axis = int(node.attrs.get("axis", 3))
                splits = [int(s) for s in node.attrs["split"]]
                chunks = _split_along_axis(env[node.inputs[0]], graph.tensors[node.inputs[0]].shape, axis, splits)
                for o_name, ch in zip(node.outputs, chunks):
                    env[o_name] = [float(v) for v in ch]

            elif op == "GlobalAveragePool":
                x = env[node.inputs[0]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                area = float(h_in * w_in)
                out = [0.0] * (n_b * c_in)
                for ni in range(n_b):
                    for c in range(c_in):
                        acc = 0.0
                        for ih in range(h_in):
                            for iw in range(w_in):
                                acc += x[((ni * h_in + ih) * w_in + iw) * c_in + c]
                        out[ni * c_in + c] = acc / area
                env[node.outputs[0]] = out

            elif op == "Flatten":
                env[node.outputs[0]] = list(env[node.inputs[0]])

            elif op == "Sigmoid":
                env[node.outputs[0]] = [eval_unary_lut_fp64("sigmoid", v) for v in env[node.inputs[0]]]

            elif op == "Mul":
                a = env[node.inputs[0]]
                b = env[node.inputs[1]]
                env[node.outputs[0]] = [av * bv for av, bv in zip(a, b)]

            elif op == "VecSfuLut":
                fid = str(node.attrs.get("func_id", "silu"))
                env[node.outputs[0]] = [eval_unary_lut_fp64(fid, v) for v in env[node.inputs[0]]]

            elif op == "BatchNormalization":
                x = env[node.inputs[0]]
                gamma = env[node.inputs[1]]
                beta = env[node.inputs[2]]
                mean = env[node.inputs[3]]
                var = env[node.inputs[4]]
                eps = float(node.attrs.get("epsilon", 1e-5))
                c_dim = graph.tensors[node.inputs[0]].shape[-1]
                env[node.outputs[0]] = [
                    gamma[i % c_dim] * (v - mean[i % c_dim]) / math.sqrt(max(var[i % c_dim] + eps, 1e-12)) + beta[i % c_dim]
                    for i, v in enumerate(x)
                ]

            elif op == "BiasAdd":
                x = env[node.inputs[0]]
                b = env[node.inputs[1]]
                c_dim = graph.tensors[node.inputs[0]].shape[-1]
                env[node.outputs[0]] = [v + b[i % c_dim] for i, v in enumerate(x)]

            elif op == "Relu":
                x = env[node.inputs[0]]
                env[node.outputs[0]] = [v if v > 0.0 else 0.0 for v in x]

            elif op == "Clip":
                x = env[node.inputs[0]]
                cmin = float(node.attrs.get("clamp_min", -128.0))
                cmax = float(node.attrs.get("clamp_max", 127.0))
                env[node.outputs[0]] = [min(max(v, cmin), cmax) for v in x]

            elif op == "ResidualAdd":
                a = env[node.inputs[0]]
                r = env[node.inputs[1]]
                env[node.outputs[0]] = [av + rv for av, rv in zip(a, r)]

            else:
                raise CompilerError("E_FE_UNSUPPORTED_OP", "midend", f"FP64 interpreter unsupported op {op!r}")
    return env


def eval_graph_int8(
    graph: GraphIR,
    data: TensorDataStore,
    inputs_i8: Dict[str, List[int]],
    *,
    skip_cpu_subgraphs: bool = False,
) -> Dict[str, List[Union[int, float]]]:
    """Bit-exact INT8/UINT8/FP16 GraphIR reference matching Option A PPU_STORE, VEC & 256-entry LUT arithmetic."""
    env: Dict[str, List[Union[int, float]]] = {}
    for k, vals in data.int_tensors.items():
        env[k] = [int(v) for v in vals]
    for k, vals in inputs_i8.items():
        env[k] = [int(v) for v in vals]

    def _ppu_post_step(
        acc: int,
        b_val: int,
        scale_u16: int,
        zp_i16: int,
        shift_amt: int,
        round_mode: int,
        act_type: str,
        cmin: int,
        cmax: int,
        cmin_f: float,
        cmax_f: float,
        res_val: Optional[Union[int, float]],
        out_dtype: str,
        scale_is_fp16: bool,
    ) -> Union[int, float]:
        # Wrap to signed 32-bit like ACC SRAM, then widen to int64 for Bias
        acc32 = ((acc + (1 << 31)) & 0xFFFF_FFFF) - (1 << 31)
        v = acc32 + b_val
        if scale_is_fp16 or out_dtype == "FP16":
            f0 = _to_fp32(float(v))
            s16 = _fp16_u16_to_float(scale_u16)
            z16 = _fp16_u16_to_float(zp_i16 & 0xFFFF)
            f1 = _to_fp32(_to_fp32(f0 * s16) + z16)
            if act_type == "RELU":
                f1 = f1 if f1 > 0.0 else 0.0
            elif act_type in ("CLAMP", "RELU6"):
                f1 = min(max(f1, cmin_f), cmax_f)
            if res_val is not None:
                f1 = _to_fp32(f1 + float(res_val))
            return _to_fp16_float(f1)
        prod = v * scale_u16
        q = shift_round_signed(prod, shift_amt, round_mode) + zp_i16
        if act_type == "RELU":
            a = q if q > zp_i16 else zp_i16
        elif act_type in ("CLAMP", "RELU6"):
            a = min(max(q, cmin), cmax)
        else:
            a = q
        r = (a + int(res_val)) if res_val is not None else a
        return _clamp_dtype(r, out_dtype)

    for sg in graph.subgraphs:
        if skip_cpu_subgraphs and sg.target == "CPU":
            continue
        for node in sg.nodes:
            op = node.op_type
            if op == "Linear":
                x = env[node.inputs[0]]
                w = env[node.inputs[1]]
                m, k_dim = graph.tensors[node.inputs[0]].shape
                _, n_dim = graph.tensors[node.inputs[1]].shape
                bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                act_type = str(node.attrs.get("act_type", "NONE"))
                idx_next = 2
                b = env[node.inputs[idx_next]] if bias_en else None
                if bias_en:
                    idx_next += 1
                res = env[node.inputs[idx_next]] if res_en else None

                gran = int(node.attrs.get("quant_gran", 0))
                shift_amt = int(node.attrs.get("quant_shift", 0))
                round_mode = int(node.attrs.get("round_mode", ENUMS["round_mode"]["RNE"]))
                scale_is_fp16 = bool(node.attrs.get("scale_is_fp16", False))
                out_dtype = str(node.attrs.get("out_dtype", graph.tensors[node.outputs[0]].dtype))
                cmin = int(node.attrs.get("clamp_min_i16", -128))
                cmax = int(node.attrs.get("clamp_max_i16", 127))
                cmin_f = float(node.attrs.get("clamp_min", -1e30))
                cmax_f = float(node.attrs.get("clamp_max", 1e30))
                if gran == 0:
                    scales = [int(node.attrs["quant_scale_u16"])] * n_dim
                    zps = [int(node.attrs["quant_zp_i16"])] * n_dim
                else:
                    scales = [int(v) for v in env[node.attrs["quant_scale_tensor"]]]
                    zps = [int(v) for v in env[node.attrs["quant_zp_tensor"]]]

                out: List[Union[int, float]] = [0] * (m * n_dim)
                for mi in range(m):
                    x_row = mi * k_dim
                    o_row = mi * n_dim
                    for ni in range(n_dim):
                        acc = 0
                        for ki in range(k_dim):
                            acc += int(x[x_row + ki]) * int(w[ki * n_dim + ni])
                        out[o_row + ni] = _ppu_post_step(
                            acc,
                            int(b[ni]) if b is not None else 0,
                            scales[ni],
                            zps[ni],
                            shift_amt,
                            round_mode,
                            act_type,
                            cmin,
                            cmax,
                            cmin_f,
                            cmax_f,
                            res[o_row + ni] if res is not None else None,
                            out_dtype,
                            scale_is_fp16,
                        )
                env[node.outputs[0]] = out

            elif op == "Conv2D":
                x = env[node.inputs[0]]
                w = env[node.inputs[1]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                kh, kw, _, c_out = graph.tensors[node.inputs[1]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                sh, sw = (int(node.attrs["strides"][0]), int(node.attrs["strides"][1]))
                pt, pb, pl, pr = (int(p) for p in node.attrs["pads"])
                dh, dw = (int(d) for d in node.attrs.get("dilations", (1, 1)))
                bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                act_type = str(node.attrs.get("act_type", "NONE"))
                idx_next = 2
                b = env[node.inputs[idx_next]] if bias_en else None
                if bias_en:
                    idx_next += 1
                res = env[node.inputs[idx_next]] if res_en else None

                in_dtype = graph.tensors[node.inputs[0]].dtype
                pad_q = _raw_byte_to_q(int(node.attrs.get("pad_val", int(node.attrs.get("act_zp", 0)) & 0xFF)), in_dtype)
                gran = int(node.attrs.get("quant_gran", 0))
                shift_amt = int(node.attrs.get("quant_shift", 0))
                round_mode = int(node.attrs.get("round_mode", ENUMS["round_mode"]["RNE"]))
                scale_is_fp16 = bool(node.attrs.get("scale_is_fp16", False))
                out_dtype = str(node.attrs.get("out_dtype", graph.tensors[node.outputs[0]].dtype))
                cmin = int(node.attrs.get("clamp_min_i16", -128))
                cmax = int(node.attrs.get("clamp_max_i16", 127))
                cmin_f = float(node.attrs.get("clamp_min", -1e30))
                cmax_f = float(node.attrs.get("clamp_max", 1e30))
                if gran == 0:
                    scales = [int(node.attrs["quant_scale_u16"])] * c_out
                    zps = [int(node.attrs["quant_zp_i16"])] * c_out
                else:
                    scales = [int(v) for v in env[node.attrs["quant_scale_tensor"]]]
                    zps = [int(v) for v in env[node.attrs["quant_zp_tensor"]]]

                out = [0] * (n_b * h_out * w_out * c_out)
                for ni in range(n_b):
                    for oh in range(h_out):
                        for ow in range(w_out):
                            o_base = ((ni * h_out + oh) * w_out + ow) * c_out
                            for oc in range(c_out):
                                acc = 0
                                for r in range(kh):
                                    ih = oh * sh - pt + r * dh
                                    for s in range(kw):
                                        iw = ow * sw - pl + s * dw
                                        w_tap = (r * kw + s) * c_in
                                        if 0 <= ih < h_in and 0 <= iw < w_in:
                                            x_base = ((ni * h_in + ih) * w_in + iw) * c_in
                                            for ic in range(c_in):
                                                acc += int(x[x_base + ic]) * int(w[(w_tap + ic) * c_out + oc])
                                        else:
                                            for ic in range(c_in):
                                                acc += pad_q * int(w[(w_tap + ic) * c_out + oc])
                                out[o_base + oc] = _ppu_post_step(
                                    acc,
                                    int(b[oc]) if b is not None else 0,
                                    scales[oc],
                                    zps[oc],
                                    shift_amt,
                                    round_mode,
                                    act_type,
                                    cmin,
                                    cmax,
                                    cmin_f,
                                    cmax_f,
                                    res[o_base + oc] if res is not None else None,
                                    out_dtype,
                                    scale_is_fp16,
                                )
                env[node.outputs[0]] = out

            elif op == "DWConv":
                x = env[node.inputs[0]]
                w = env[node.inputs[1]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                kh, kw, _ = graph.tensors[node.inputs[1]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                sh, sw = (int(node.attrs["strides"][0]), int(node.attrs["strides"][1]))
                pt, pb, pl, pr = (int(p) for p in node.attrs["pads"])
                dh, dw = (int(d) for d in node.attrs.get("dilations", (1, 1)))
                bias_en = bool(node.attrs.get("bias_en", False))
                b = env[node.inputs[2]] if bias_en else None
                in_dtype = graph.tensors[node.inputs[0]].dtype
                out_dtype = graph.tensors[node.outputs[0]].dtype
                pad_q = _raw_byte_to_q(int(node.attrs.get("pad_val", int(node.attrs.get("act_zp", 0)) & 0xFF)), in_dtype)
                gran = int(node.attrs.get("quant_gran", 0))
                shift_amt = int(node.attrs.get("quant_shift", 0))
                round_mode = int(node.attrs.get("round_mode", ENUMS["round_mode"]["RNE"]))
                if gran == 0:
                    scales = [int(node.attrs["quant_scale_u16"])] * c_in
                    zps = [int(node.attrs["quant_zp_i16"])] * c_in
                else:
                    scales = [int(v) for v in env[node.attrs["quant_scale_tensor"]]]
                    zps = [int(v) for v in env[node.attrs["quant_zp_tensor"]]]

                out = [0] * (n_b * h_out * w_out * c_in)
                for ni in range(n_b):
                    for oh in range(h_out):
                        for ow in range(w_out):
                            o_base = ((ni * h_out + oh) * w_out + ow) * c_in
                            for c in range(c_in):
                                acc = 0
                                for r in range(kh):
                                    ih = oh * sh - pt + r * dh
                                    for s in range(kw):
                                        iw = ow * sw - pl + s * dw
                                        xv = int(x[((ni * h_in + ih) * w_in + iw) * c_in + c]) if (0 <= ih < h_in and 0 <= iw < w_in) else pad_q
                                        acc += xv * int(w[(r * kw + s) * c_in + c])
                                acc32 = ((acc + (1 << 31)) & 0xFFFF_FFFF) - (1 << 31)
                                v = acc32 + (int(b[c]) if b is not None else 0)
                                q = shift_round_signed(v * scales[c], shift_amt, round_mode) + zps[c]
                                out[o_base + c] = _clamp_dtype(q, out_dtype)
                env[node.outputs[0]] = out

            elif op == "MaxPool2d":
                x = env[node.inputs[0]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                kh, kw = (int(node.attrs["kernel_hw"][0]), int(node.attrs["kernel_hw"][1]))
                sh, sw = (int(node.attrs["strides"][0]), int(node.attrs["strides"][1]))
                pt, pb, pl, pr = (int(p) for p in node.attrs["pads"])
                dt = graph.tensors[node.inputs[0]].dtype
                pad_q = _raw_byte_to_q(int(node.attrs.get("pad_val", 0x00 if dt == "UINT8" else 0x80)), dt)
                out = [0] * (n_b * h_out * w_out * c_in)
                for ni in range(n_b):
                    for oh in range(h_out):
                        for ow in range(w_out):
                            o_base = ((ni * h_out + oh) * w_out + ow) * c_in
                            for c in range(c_in):
                                best = pad_q
                                for r in range(kh):
                                    ih = oh * sh - pt + r
                                    for s in range(kw):
                                        iw = ow * sw - pl + s
                                        v = int(x[((ni * h_in + ih) * w_in + iw) * c_in + c]) if (0 <= ih < h_in and 0 <= iw < w_in) else pad_q
                                        if v > best:
                                            best = v
                                out[o_base + c] = best
                env[node.outputs[0]] = out

            elif op == "Resize":
                x = env[node.inputs[0]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                _, h_out, w_out, _ = graph.tensors[node.outputs[0]].shape
                mode = str(node.attrs.get("mode", "nearest")).lower()
                coord_mode = str(node.attrs.get("coord_mode", "asymmetric")).lower()
                align_corners = int(node.attrs.get("align_corners", 0))
                scale_h, scale_w = (float(node.attrs["scales"][0]), float(node.attrs["scales"][1]))
                out_dt = graph.tensors[node.outputs[0]].dtype
                out = [0] * (n_b * h_out * w_out * c_in)
                for ni in range(n_b):
                    for oh in range(h_out):
                        fy = _resize_coord(oh, h_in, h_out, scale_h, coord_mode, align_corners)
                        for ow in range(w_out):
                            fx = _resize_coord(ow, w_in, w_out, scale_w, coord_mode, align_corners)
                            o_base = ((ni * h_out + oh) * w_out + ow) * c_in
                            if mode == "nearest":
                                iy = min(h_in - 1, max(0, int(math.floor(fy + (0.5 if coord_mode == "half_pixel" else 0.0)))))
                                ix = min(w_in - 1, max(0, int(math.floor(fx + (0.5 if coord_mode == "half_pixel" else 0.0)))))
                                x_base = ((ni * h_in + iy) * w_in + ix) * c_in
                                out[o_base : o_base + c_in] = [int(v) for v in x[x_base : x_base + c_in]]
                            else:
                                fy_c = min(float(h_in - 1), max(0.0, fy))
                                fx_c = min(float(w_in - 1), max(0.0, fx))
                                y0 = int(math.floor(fy_c))
                                x0 = int(math.floor(fx_c))
                                y1 = min(h_in - 1, y0 + 1)
                                x1 = min(w_in - 1, x0 + 1)
                                wy = fy_c - y0
                                wx = fx_c - x0
                                b00 = ((ni * h_in + y0) * w_in + x0) * c_in
                                b01 = ((ni * h_in + y0) * w_in + x1) * c_in
                                b10 = ((ni * h_in + y1) * w_in + x0) * c_in
                                b11 = ((ni * h_in + y1) * w_in + x1) * c_in
                                for c in range(c_in):
                                    v0 = int(x[b00 + c]) * (1.0 - wx) + int(x[b01 + c]) * wx
                                    v1 = int(x[b10 + c]) * (1.0 - wx) + int(x[b11 + c]) * wx
                                    out[o_base + c] = _clamp_dtype(int(round(v0 * (1.0 - wy) + v1 * wy)), out_dt)
                env[node.outputs[0]] = out

            elif op == "VecSfuLut":
                x = env[node.inputs[0]]
                lut_id = str(node.attrs["lut_const_id"])
                lut_bytes = data.raw_bytes[lut_id]
                dt = str(node.attrs.get("dtype", graph.tensors[node.outputs[0]].dtype))
                # Zero-adder hardware direct lookup: idx = uint8(q_in & 0xFF)
                env[node.outputs[0]] = [_raw_byte_to_q(lut_bytes[int(q) & 0xFF], dt) for q in x]

            elif op == "Concat":
                axis = int(node.attrs.get("axis", 3))
                out_dt = graph.tensors[node.outputs[0]].dtype
                req_luts = node.attrs.get("requant_lut_ids", ())
                in_vals: List[List[Union[int, float]]] = []
                for idx_i, t in enumerate(node.inputs):
                    vals = [int(v) for v in env[t]]
                    lut_id = req_luts[idx_i] if idx_i < len(req_luts) else None
                    if lut_id:
                        lut_bytes = data.raw_bytes[lut_id]
                        vals = [_raw_byte_to_q(lut_bytes[v & 0xFF], out_dt) for v in vals]
                    in_vals.append(vals)
                in_shps = [graph.tensors[t].shape for t in node.inputs]
                env[node.outputs[0]] = _concat_along_axis(in_vals, in_shps, axis)

            elif op == "Split":
                axis = int(node.attrs.get("axis", 3))
                splits = [int(s) for s in node.attrs["split"]]
                chunks = _split_along_axis(env[node.inputs[0]], graph.tensors[node.inputs[0]].shape, axis, splits)
                for o_name, ch in zip(node.outputs, chunks):
                    env[o_name] = [int(v) for v in ch]

            elif op == "GlobalAveragePool":
                x = env[node.inputs[0]]
                n_b, h_in, w_in, c_in = graph.tensors[node.inputs[0]].shape
                area = h_in * w_in
                z_x = int(node.attrs.get("act_zp", 0))
                scale_u16 = int(node.attrs["quant_scale_u16"])
                shift_amt = int(node.attrs["quant_shift"])
                z_y = int(node.attrs.get("quant_zp_i16", 0))
                round_mode = int(node.attrs.get("round_mode", ENUMS["round_mode"]["RNE"]))
                out_dt = graph.tensors[node.outputs[0]].dtype
                out = [0] * (n_b * c_in)
                for ni in range(n_b):
                    for c in range(c_in):
                        acc = 0
                        for ih in range(h_in):
                            for iw in range(w_in):
                                acc += int(x[((ni * h_in + ih) * w_in + iw) * c_in + c])
                        v = acc - z_x * area
                        q = shift_round_signed(v * scale_u16, shift_amt, round_mode) + z_y
                        out[ni * c_in + c] = _clamp_dtype(q, out_dt)
                env[node.outputs[0]] = out

            elif op == "Flatten":
                env[node.outputs[0]] = list(env[node.inputs[0]])

            elif op == "BiasAdd":
                x = env[node.inputs[0]]
                b = env[node.inputs[1]]
                c_dim = graph.tensors[node.inputs[0]].shape[-1]
                out_dt = graph.tensors[node.outputs[0]].dtype
                env[node.outputs[0]] = [_clamp_dtype(int(v) + int(b[i % c_dim]), out_dt) for i, v in enumerate(x)]

            elif op == "Relu":
                x = env[node.inputs[0]]
                out_td = graph.tensors[node.outputs[0]]
                zp = out_td.quant.zero_point[0] if out_td.quant is not None else 0
                env[node.outputs[0]] = [int(v) if int(v) > zp else zp for v in x]

            elif op == "ResidualAdd":
                a = env[node.inputs[0]]
                r = env[node.inputs[1]]
                out_dt = graph.tensors[node.outputs[0]].dtype
                env[node.outputs[0]] = [_clamp_dtype(int(av) + int(rv), out_dt) for av, rv in zip(a, r)]

            else:
                raise CompilerError("E_FE_UNSUPPORTED_OP", "midend", f"INT8 interpreter unsupported op {op!r}")
    return env
