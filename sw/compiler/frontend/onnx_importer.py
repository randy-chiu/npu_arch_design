# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §1.1, §3.1, §3.2.3, §3.2.4, §3.3, §3.4, §8.3, 附录 A.3
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/isa_spec.py
"""3.2a ONNX Importer: real .onnx (FP32, 4D NHWC Vision & QAT QDQ) -> normalized static GraphIR + TensorDataStore."""
from __future__ import annotations

import math
import struct
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple, TypeVar, Union

try:
    import numpy as _np
except ImportError:  # pragma: no cover - pure-Python fallback
    _np = None

from sw.compiler.ir.graph_ir import GraphIR, OpNode, QuantParam, Subgraph, TensorDesc
from sw.compiler.isa_spec import CompilerError

from .onnx_proto import ONNX_DTYPE_TO_STR, OnnxModel, OnnxNode, decode_onnx_bytes, decode_onnx_file

_T = TypeVar("_T", int, float)
_BN_VAR_FLOOR = 1e-12


@dataclass
class TensorDataStore:
    """In-memory numeric store for constant tensors (keeps frozen GraphIR schema unmodified)."""

    float_tensors: Dict[str, List[float]] = field(default_factory=dict)
    int_tensors: Dict[str, List[int]] = field(default_factory=dict)
    raw_bytes: Dict[str, bytes] = field(default_factory=dict)


def _transpose_2d(vals: List[_T], rows: int, cols: int) -> List[_T]:
    if not vals:
        return []
    if _np is not None:
        return _np.asarray(vals).reshape(rows, cols).T.ravel().tolist()
    out = [vals[0]] * (rows * cols)
    for r in range(rows):
        for c in range(cols):
            out[c * rows + r] = vals[r * cols + c]
    return out


def _reorder_oihw_to_hwio(vals: Sequence[_T], oc: int, ic: int, kh: int, kw: int) -> List[_T]:
    """Reorder ONNX Conv2D weight OIHW (C_out, C_in, K_h, K_w) -> HWIO (K_h, K_w, C_in, C_out)."""
    if not vals:
        return []
    if _np is not None:
        return _np.asarray(vals).reshape(oc, ic, kh, kw).transpose(2, 3, 1, 0).ravel().tolist()
    total = oc * ic * kh * kw
    out: List[_T] = [vals[0]] * total
    for o in range(oc):
        for c in range(ic):
            for r in range(kh):
                for s in range(kw):
                    src_idx = ((o * ic + c) * kh + r) * kw + s
                    k_idx = (r * kw + s) * ic + c
                    out[k_idx * oc + o] = vals[src_idx]
    return out


def _reorder_dw_oihw_to_hwc(vals: Sequence[_T], channels: int, kh: int, kw: int) -> List[_T]:
    """Reorder ONNX DWConv weight (C, 1, K_h, K_w) -> tap-major (K_h, K_w, C)."""
    if not vals:
        return []
    if _np is not None:
        return _np.asarray(vals).reshape(channels, kh, kw).transpose(1, 2, 0).ravel().tolist()
    total = channels * kh * kw
    out: List[_T] = [vals[0]] * total
    for c in range(channels):
        for r in range(kh):
            for s in range(kw):
                src_idx = (c * kh + r) * kw + s
                out[(r * kw + s) * channels + c] = vals[src_idx]
    return out


def _reorder_onnx_pads(raw_pads: Sequence[int], nname: str) -> Tuple[int, int, int, int]:
    """Convert ONNX pads [pad_top, pad_left, pad_bottom, pad_right] -> GraphIR (pt, pb, pl, pr)."""
    if not raw_pads:
        return (0, 0, 0, 0)
    if len(raw_pads) != 4:
        raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Node {nname!r} expected 4 spatial pads, got {list(raw_pads)}")
    pt, pl, pb, pr = (int(raw_pads[0]), int(raw_pads[1]), int(raw_pads[2]), int(raw_pads[3]))
    if min(pt, pb, pl, pr) < 0:
        raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Node {nname!r} has negative pads {list(raw_pads)}")
    return (pt, pb, pl, pr)


def _map_nchw_axis_to_nhwc(axis: int) -> int:
    """Map ONNX 4D NCHW axis (0=N, 1=C, 2=H, 3=W) to internal 4D NHWC axis (0=N, 1=H, 2=W, 3=C)."""
    norm = axis % 4
    return {0: 0, 1: 3, 2: 1, 3: 2}[norm]


def _round_fp16(val: float) -> float:
    return float(struct.unpack("<e", struct.pack("<e", float(val)))[0])


def _fold_conv_bn_fp64(
    w_vals: Sequence[float],
    b_vals: Optional[Sequence[float]],
    gamma: Sequence[float],
    beta: Sequence[float],
    mean: Sequence[float],
    var: Sequence[float],
    eps: float,
    c_out: int,
    nname: str,
) -> Tuple[List[float], List[float]]:
    """Exact IEEE-754 FP64 offline Conv2D/DWConv + BatchNormalization folding with zero-variance guard."""
    if not math.isfinite(eps) or eps < 0.0:
        raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"BN {nname!r} has invalid epsilon={eps}")
    if len(gamma) != c_out or len(beta) != c_out or len(mean) != c_out or len(var) != c_out:
        raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"BN {nname!r} parameter length != C_out={c_out}")
    alphas: List[float] = []
    for c in range(c_out):
        g_c, bt_c, m_c, v_c = float(gamma[c]), float(beta[c]), float(mean[c]), float(var[c])
        if not (math.isfinite(g_c) and math.isfinite(bt_c) and math.isfinite(m_c) and math.isfinite(v_c)):
            raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"BN {nname!r} ch {c} has non-finite parameter")
        if v_c < 0.0:
            raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"BN {nname!r} ch {c} has negative variance={v_c}")
        v_safe = max(v_c + float(eps), _BN_VAR_FLOOR)
        alpha_c = g_c / math.sqrt(v_safe)
        if not math.isfinite(alpha_c):
            raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"BN {nname!r} ch {c} alpha overflow")
        alphas.append(alpha_c)

    if len(w_vals) % c_out != 0:
        raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Conv+BN {nname!r} weight length not divisible by C_out={c_out}")
    k_eff = len(w_vals) // c_out
    if _np is not None:
        w_arr = _np.asarray(w_vals, dtype=_np.float64).reshape(k_eff, c_out)
        a_arr = _np.asarray(alphas, dtype=_np.float64).reshape(1, c_out)
        w_fold = w_arr * a_arr
        if not bool(_np.all(_np.isfinite(w_fold))):
            raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"Conv+BN {nname!r} folded weight non-finite")
        w_new = w_fold.ravel().tolist()
    else:
        w_new = [0.0] * len(w_vals)
        for k in range(k_eff):
            base = k * c_out
            for c in range(c_out):
                wv = alphas[c] * float(w_vals[base + c])
                if not math.isfinite(wv):
                    raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"Conv+BN {nname!r} folded weight non-finite")
                w_new[base + c] = wv

    b_new = [0.0] * c_out
    for c in range(c_out):
        b_old = float(b_vals[c]) if b_vals is not None else 0.0
        bv = alphas[c] * (b_old - float(mean[c])) + float(beta[c])
        if not math.isfinite(bv):
            raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"Conv+BN {nname!r} folded bias non-finite")
        b_new[c] = bv
    return w_new, b_new


def _channel_index(flat_idx: int, shape: Tuple[int, ...], axis: int) -> int:
    inner = math.prod(shape[axis + 1 :])
    return (flat_idx // inner) % shape[axis]


def _check_acyclic(nodes: List[OpNode]) -> List[OpNode]:
    prod: Dict[str, int] = {}
    for idx, n in enumerate(nodes):
        for o in n.outputs:
            prod[o] = idx
    adj: List[List[int]] = [[] for _ in nodes]
    indeg = [0] * len(nodes)
    for idx, n in enumerate(nodes):
        for inp in n.inputs:
            if inp in prod:
                u = prod[inp]
                adj[u].append(idx)
                indeg[idx] += 1
    q = deque(i for i, d in enumerate(indeg) if d == 0)
    order: List[OpNode] = []
    while q:
        u = q.popleft()
        order.append(nodes[u])
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(nodes):
        raise CompilerError("E_FE_CYCLE_GRAPH", "frontend", "Imported ONNX graph contains a cycle")
    return order


def import_onnx(
    onnx_bytes_or_path: Union[bytes, str],
    model_name: Optional[str] = None,
) -> Tuple[GraphIR, TensorDataStore]:
    """Decode real `.onnx` binary and lower to normalized static `GraphIR` + `TensorDataStore`."""
    model: OnnxModel = (
        decode_onnx_bytes(onnx_bytes_or_path)
        if isinstance(onnx_bytes_or_path, (bytes, bytearray))
        else decode_onnx_file(onnx_bytes_or_path)
    )
    g = model.graph
    data = TensorDataStore()
    tensors: Dict[str, TensorDesc] = {}

    # 1. Load initializers (constants)
    init_names = set()
    for init in g.initializers:
        if any(d <= 0 for d in init.dims):
            raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Initializer {init.name!r} has non-positive dim {init.dims}")
        dtype_str = ONNX_DTYPE_TO_STR.get(init.data_type, "FP32")
        tensors[init.name] = TensorDesc(
            name=init.name,
            shape=tuple(init.dims),
            dtype=dtype_str,
            layout="ND",
            is_const=True,
        )
        init_names.add(init.name)
        if dtype_str in ("FP32", "FP64", "FP16"):
            data.float_tensors[init.name] = [float(v) for v in init.values]
        else:
            data.int_tensors[init.name] = [int(v) for v in init.values]

    # 2. Load graph inputs (skip initializers that also appear in graph.input)
    # 4D ONNX NCHW feature maps are normalized to internal 4D NHWC (§3.2.4)
    graph_inputs: List[str] = []
    for vi in g.inputs:
        if vi.name in init_names:
            continue
        if not vi.dims or any(d <= 0 for d in vi.dims):
            raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Input {vi.name!r} has dynamic/invalid dims {vi.dims}")
        dtype_str = ONNX_DTYPE_TO_STR.get(vi.elem_type, "FP32")
        if len(vi.dims) == 4:
            in_shape: Tuple[int, ...] = (vi.dims[0], vi.dims[2], vi.dims[3], vi.dims[1])
            in_layout = "NHWC"
        else:
            in_shape = tuple(vi.dims)
            in_layout = "ND"
        tensors[vi.name] = TensorDesc(
            name=vi.name,
            shape=in_shape,
            dtype=dtype_str,
            layout=in_layout,
            is_const=False,
        )
        graph_inputs.append(vi.name)

    graph_outputs: List[str] = [vi.name for vi in g.outputs]
    input_set: Set[str] = set(graph_inputs)
    output_set: Set[str] = set(graph_outputs)

    consumers_of: Dict[str, List[OnnxNode]] = {}
    for nd in g.nodes:
        for raw_in in nd.inputs:
            if raw_in:
                consumers_of.setdefault(raw_in, []).append(nd)

    alias: Dict[str, str] = {}
    pending_act_q: Dict[str, Tuple[str, QuantParam, str]] = {}
    const_quant_axis: Dict[str, int] = {}

    def _resolve(name: str) -> str:
        while name in alias:
            name = alias[name]
        return name

    def _extract_qdq_param(
        node: OnnxNode,
        inps: List[str],
        nname: str,
    ) -> Optional[Tuple[QuantParam, Optional[int], str]]:
        if len(inps) < 2 or not inps[1]:
            return None
        sc_name = inps[1]
        if sc_name not in tensors or not tensors[sc_name].is_const:
            return None
        sc_vals = (
            list(data.float_tensors[sc_name])
            if sc_name in data.float_tensors
            else [float(v) for v in data.int_tensors.get(sc_name, [])]
        )
        if not sc_vals:
            raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", f"QDQ {nname!r} has empty scale tensor")
        for s in sc_vals:
            if not math.isfinite(s) or s <= 0.0:
                raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"QDQ {nname!r} has invalid scale={s}")

        q_dtype = "INT8"
        if len(inps) >= 3 and inps[2]:
            zp_name = inps[2]
            if zp_name not in tensors or not tensors[zp_name].is_const:
                return None
            if tensors[zp_name].dtype == "UINT8":
                q_dtype = "UINT8"
            zp_raw = (
                list(data.int_tensors[zp_name])
                if zp_name in data.int_tensors
                else [int(round(v)) for v in data.float_tensors.get(zp_name, [])]
            )
            if len(zp_raw) != len(sc_vals):
                raise CompilerError(
                    "E_FE_DYNAMIC_SHAPE",
                    "frontend",
                    f"QDQ {nname!r} scale len {len(sc_vals)} != zero_point len {len(zp_raw)}",
                )
            lo_z, hi_z = (0, 255) if q_dtype == "UINT8" else (-128, 127)
            for zv in zp_raw:
                if int(zv) < lo_z or int(zv) > hi_z:
                    raise CompilerError(
                        "E_MID_QUANT_OVERFLOW",
                        "frontend",
                        f"QDQ {nname!r} zero_point={zv} out of {q_dtype} [{lo_z}, {hi_z}]",
                    )
            zp_vals = [int(z) for z in zp_raw]
        else:
            zp_vals = [0] * len(sc_vals)

        axis_attr = int(node.attributes["axis"].i) if "axis" in node.attributes else None
        if len(sc_vals) == 1:
            qp = QuantParam("per_tensor", (float(sc_vals[0]),), (int(zp_vals[0]),))
        else:
            if len(tensors[sc_name].shape) != 1:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"QDQ {nname!r} scale must be scalar or 1D")
            qp = QuantParam(
                "per_channel",
                tuple(float(s) for s in sc_vals),
                tuple(int(z) for z in zp_vals),
            )
        return qp, axis_attr, q_dtype

    def _infer_qdq_axis(shape: Tuple[int, ...], num_ch: int, axis_attr: Optional[int], fallback_name: str, nname: str) -> int:
        rank = len(shape)
        if rank == 0:
            raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"QDQ {nname!r} per-channel on 0D scalar")
        if axis_attr is not None:
            ax = axis_attr % rank
        elif fallback_name in const_quant_axis:
            ax = const_quant_axis[fallback_name]
        elif shape[0] == num_ch and (rank == 1 or shape[-1] != num_ch):
            ax = 0
        else:
            ax = 1 % rank
        if shape[ax] != num_ch:
            raise CompilerError(
                "E_FE_DYNAMIC_SHAPE",
                "frontend",
                f"QDQ {nname!r} axis {ax} dim {shape[ax]} != scale len {num_ch}",
            )
        return ax

    def _ensure_out_channel_quant(w_name: str) -> str:
        w_td = tensors[w_name]
        if w_td.is_const and w_td.quant is not None and w_td.quant.granularity == "per_channel":
            if const_quant_axis.get(w_name, 1) != 1:
                clean_name = f"{w_name}__fp_recal"
                if clean_name not in tensors:
                    tensors[clean_name] = TensorDesc(
                        name=clean_name,
                        shape=w_td.shape,
                        dtype=w_td.dtype,
                        layout=w_td.layout,
                        is_const=True,
                        quant=None,
                    )
                    if w_name in data.float_tensors:
                        data.float_tensors[clean_name] = list(data.float_tensors[w_name])
                return clean_name
        return w_name

    # 3. Normalize ONNX nodes & run static shape inference (+ QAT QDQ & Conv+BN FP64 folding)
    op_nodes: List[OpNode] = []
    op_producer_idx: Dict[str, int] = {}

    def _append_op(op_node: OpNode) -> int:
        oi = len(op_nodes)
        op_nodes.append(op_node)
        for o in op_node.outputs:
            op_producer_idx[o] = oi
        return oi

    def _const_floats(t_name: str) -> List[float]:
        if t_name in data.float_tensors:
            return list(data.float_tensors[t_name])
        return [float(v) for v in data.int_tensors.get(t_name, [])]

    def _const_ints(t_name: str) -> List[int]:
        if t_name in data.int_tensors:
            return [int(v) for v in data.int_tensors[t_name]]
        return [int(round(v)) for v in data.float_tensors.get(t_name, [])]

    for idx, node in enumerate(g.nodes):
        nname = node.name or f"{node.op_type}_{idx}"
        op_type = node.op_type
        inps = [_resolve(inp) if inp else "" for inp in node.inputs]

        if op_type == "QuantizeLinear":
            x_name = inps[0]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            qdq_res = _extract_qdq_param(node, inps, nname)
            if qdq_res is None:
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype="INT8", layout=x_td.layout)
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="QuantizeLinear",
                        inputs=tuple(i for i in inps if i),
                        outputs=(out_name,),
                        attrs={},
                        target="CPU",
                    )
                )
                continue

            qp, axis_attr, q_dtype = qdq_res
            q_lo, q_hi = (0, 255) if q_dtype == "UINT8" else (-128, 127)
            if x_td.is_const:
                x_f = _const_floats(x_name)
                if qp.granularity == "per_tensor":
                    s0, z0 = qp.scale[0], qp.zero_point[0]
                    q_vals = [max(q_lo, min(q_hi, int(round(v / s0)) + z0)) for v in x_f]
                else:
                    ax = _infer_qdq_axis(x_td.shape, len(qp.scale), axis_attr, x_name, nname)
                    const_quant_axis[out_name] = ax
                    q_vals = []
                    for fi, v in enumerate(x_f):
                        ci = _channel_index(fi, x_td.shape, ax)
                        q_vals.append(max(q_lo, min(q_hi, int(round(v / qp.scale[ci])) + qp.zero_point[ci])))
                data.int_tensors[out_name] = q_vals
                tensors[out_name] = TensorDesc(
                    name=out_name, shape=x_td.shape, dtype=q_dtype, layout=x_td.layout, is_const=True, quant=qp
                )
            else:
                q_consumers = consumers_of.get(out_name, [])
                if (
                    qp.granularity == "per_tensor"
                    and out_name not in output_set
                    and q_consumers
                    and all(c.op_type == "DequantizeLinear" for c in q_consumers)
                ):
                    pending_act_q[out_name] = (x_name, qp, q_dtype)
                    tensors[out_name] = TensorDesc(
                        name=out_name, shape=x_td.shape, dtype=q_dtype, layout=x_td.layout, is_const=False, quant=qp
                    )
                else:
                    tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=q_dtype, layout=x_td.layout)
                    _append_op(
                        OpNode(
                            name=nname,
                            op_type="QuantizeLinear",
                            inputs=tuple(i for i in inps if i),
                            outputs=(out_name,),
                            attrs={},
                            target="CPU",
                        )
                    )

        elif op_type == "DequantizeLinear":
            raw_x = node.inputs[0]
            x_name = inps[0]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            qdq_res = _extract_qdq_param(node, inps, nname)
            if qdq_res is None:
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype="FP32", layout=x_td.layout)
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="DequantizeLinear",
                        inputs=tuple(i for i in inps if i),
                        outputs=(out_name,),
                        attrs={},
                        target="CPU",
                    )
                )
                continue

            qp, axis_attr, q_dtype = qdq_res
            if x_td.is_const:
                q_vals = _const_ints(x_name)
                if qp.granularity == "per_tensor":
                    s0, z0 = qp.scale[0], qp.zero_point[0]
                    f_vals = [(float(q) - z0) * s0 for q in q_vals]
                    ax = -1
                else:
                    ax = _infer_qdq_axis(x_td.shape, len(qp.scale), axis_attr, x_name, nname)
                    f_vals = []
                    for fi, q in enumerate(q_vals):
                        ci = _channel_index(fi, x_td.shape, ax)
                        f_vals.append((float(q) - qp.zero_point[ci]) * qp.scale[ci])
                data.float_tensors[out_name] = f_vals
                w_qp: Optional[QuantParam] = None
                if x_td.dtype == "INT8":
                    data.int_tensors[out_name] = [int(q) for q in q_vals]
                    if qp.granularity == "per_tensor":
                        w_qp = qp
                    elif len(x_td.shape) in (2, 4):
                        w_qp = qp
                        const_quant_axis[out_name] = ax
                tensors[out_name] = TensorDesc(
                    name=out_name, shape=x_td.shape, dtype="FP32", layout=x_td.layout, is_const=True, quant=w_qp
                )
            elif raw_x in pending_act_q and qp.granularity == "per_tensor":
                src_raw, _, src_q_dtype = pending_act_q[raw_x]
                eff_dt = "UINT8" if (q_dtype == "UINT8" or src_q_dtype == "UINT8") else "FP32"
                src_act = _resolve(src_raw)
                src_td = tensors[src_act]
                if out_name in output_set and src_act not in input_set and src_act not in output_set:
                    # Redirect upstream producer output directly to graph output name `out_name`
                    for oi, prev in enumerate(op_nodes):
                        new_in = tuple(out_name if t == src_act else t for t in prev.inputs)
                        new_out = tuple(out_name if t == src_act else t for t in prev.outputs)
                        if new_in != prev.inputs or new_out != prev.outputs:
                            op_nodes[oi] = OpNode(
                                name=prev.name,
                                op_type=prev.op_type,
                                inputs=new_in,
                                outputs=new_out,
                                attrs=dict(prev.attrs),
                                target=prev.target,
                            )
                            for o in new_out:
                                op_producer_idx[o] = oi
                    tensors[out_name] = TensorDesc(
                        name=out_name,
                        shape=src_td.shape,
                        dtype=eff_dt,
                        layout=src_td.layout,
                        is_const=False,
                        quant=qp,
                    )
                    alias[src_act] = out_name
                elif out_name not in output_set:
                    updated_td = TensorDesc(
                        name=src_act,
                        shape=src_td.shape,
                        dtype="UINT8" if eff_dt == "UINT8" else src_td.dtype,
                        layout=src_td.layout,
                        is_const=src_td.is_const,
                        quant=qp,
                    )
                    tensors[src_act] = updated_td
                    tensors[out_name] = updated_td
                    alias[out_name] = src_act
                else:
                    tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype="FP32", layout=x_td.layout)
                    _append_op(
                        OpNode(
                            name=nname,
                            op_type="DequantizeLinear",
                            inputs=tuple(i for i in inps if i),
                            outputs=(out_name,),
                            attrs={},
                            target="CPU",
                        )
                    )
            else:
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype="FP32", layout=x_td.layout)
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="DequantizeLinear",
                        inputs=tuple(i for i in inps if i),
                        outputs=(out_name,),
                        attrs={},
                        target="CPU",
                    )
                )

        elif op_type == "Conv":
            x_name, w_name = inps[0], inps[1]
            x_td, w_td = tensors[x_name], tensors[w_name]
            if len(x_td.shape) != 4 or len(w_td.shape) != 4:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Conv {nname!r} expects 4D input & weight")
            n_b, h_in, w_in, c_in = x_td.shape
            c_out, c_w_in, kh, kw = w_td.shape
            group = int(node.attributes["group"].i) if "group" in node.attributes else 1
            if group <= 0 or c_in != c_w_in * group or c_out % group != 0:
                raise CompilerError(
                    "E_FE_DYNAMIC_SHAPE",
                    "frontend",
                    f"Conv {nname!r} channel/group mismatch: C_in={c_in}, W={w_td.shape}, group={group}",
                )
            if "kernel_shape" in node.attributes:
                k_attr = list(node.attributes["kernel_shape"].ints)
                if len(k_attr) != 2 or int(k_attr[0]) != kh or int(k_attr[1]) != kw:
                    raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Conv {nname!r} kernel_shape mismatch")
            strides_raw = list(node.attributes["strides"].ints) if "strides" in node.attributes else [1, 1]
            dil_raw = list(node.attributes["dilations"].ints) if "dilations" in node.attributes else [1, 1]
            if len(strides_raw) != 2 or len(dil_raw) != 2 or min(strides_raw) <= 0 or min(dil_raw) <= 0:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Conv {nname!r} invalid strides/dilations")
            sh, sw = int(strides_raw[0]), int(strides_raw[1])
            dh, dw = int(dil_raw[0]), int(dil_raw[1])
            auto_pad = (
                node.attributes["auto_pad"].s.decode("utf-8")
                if "auto_pad" in node.attributes
                else "NOTSET"
            )
            pads_raw = list(node.attributes["pads"].ints) if "pads" in node.attributes else []
            pt, pb, pl, pr = _reorder_onnx_pads(pads_raw, nname)
            h_out = (h_in + pt + pb - dh * (kh - 1) - 1) // sh + 1
            w_out = (w_in + pl + pr - dw * (kw - 1) - 1) // sw + 1
            if h_out <= 0 or w_out <= 0:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Conv {nname!r} non-positive output ({h_out},{w_out})")

            has_bias = len(inps) >= 3 and bool(inps[2])
            if has_bias:
                b_td = tensors[inps[2]]
                if b_td.shape != (c_out,):
                    raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Conv {nname!r} bias shape {b_td.shape} != ({c_out},)")

            hw_ok = (
                n_b == 1
                and w_td.is_const
                and auto_pad in ("", "NOTSET")
                and 1 <= kh <= 16
                and 1 <= kw <= 16
                and 1 <= sh <= 16
                and 1 <= sw <= 16
                and 1 <= dh <= 16
                and 1 <= dw <= 16
                and all(0 <= p <= 15 for p in (pt, pb, pl, pr))
            )
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(
                name=out_name, shape=(n_b, h_out, w_out, c_out), dtype=x_td.dtype, layout="NHWC", is_const=False
            )

            if group == 1:
                w_use = w_name
                if w_td.is_const:
                    w_hwio_name = f"{w_name}__hwio"
                    if w_hwio_name not in tensors:
                        w_q_out: Optional[QuantParam] = None
                        if w_td.quant is not None:
                            if w_td.quant.granularity == "per_tensor" or const_quant_axis.get(w_name, 0) == 0:
                                w_q_out = w_td.quant
                                const_quant_axis[w_hwio_name] = 3
                        tensors[w_hwio_name] = TensorDesc(
                            name=w_hwio_name,
                            shape=(kh, kw, c_in, c_out),
                            dtype=w_td.dtype,
                            layout="HWIO",
                            is_const=True,
                            quant=w_q_out,
                        )
                        if w_name in data.float_tensors:
                            data.float_tensors[w_hwio_name] = _reorder_oihw_to_hwio(
                                data.float_tensors[w_name], c_out, c_in, kh, kw
                            )
                        if w_name in data.int_tensors:
                            data.int_tensors[w_hwio_name] = _reorder_oihw_to_hwio(
                                data.int_tensors[w_name], c_out, c_in, kh, kw
                            )
                    w_use = w_hwio_name
                conv_in = (x_name, w_use, inps[2]) if has_bias else (x_name, w_use)
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="Conv2D",
                        inputs=conv_in,
                        outputs=(out_name,),
                        attrs={
                            "kernel_hw": (kh, kw),
                            "strides": (sh, sw),
                            "pads": (pt, pb, pl, pr),
                            "dilations": (dh, dw),
                            "groups": 1,
                            "auto_pad": auto_pad,
                            "bias_en": has_bias,
                            "act_type": "NONE",
                            "res_add_en": False,
                            "out_dtype": "INT8",
                        },
                        target="NPU" if hw_ok else "CPU",
                    )
                )
            elif group == c_in and c_out == c_in and c_w_in == 1:
                w_use = w_name
                if w_td.is_const:
                    w_dw_name = f"{w_name}__dw_hwc"
                    if w_dw_name not in tensors:
                        w_q_out = None
                        if w_td.quant is not None:
                            if w_td.quant.granularity == "per_tensor" or const_quant_axis.get(w_name, 0) == 0:
                                w_q_out = w_td.quant
                                const_quant_axis[w_dw_name] = 2
                        tensors[w_dw_name] = TensorDesc(
                            name=w_dw_name,
                            shape=(kh, kw, c_in),
                            dtype=w_td.dtype,
                            layout="HWC",
                            is_const=True,
                            quant=w_q_out,
                        )
                        if w_name in data.float_tensors:
                            data.float_tensors[w_dw_name] = _reorder_dw_oihw_to_hwc(
                                data.float_tensors[w_name], c_in, kh, kw
                            )
                        if w_name in data.int_tensors:
                            data.int_tensors[w_dw_name] = _reorder_dw_oihw_to_hwc(
                                data.int_tensors[w_name], c_in, kh, kw
                            )
                    w_use = w_dw_name
                dw_in = (x_name, w_use, inps[2]) if has_bias else (x_name, w_use)
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="DWConv",
                        inputs=dw_in,
                        outputs=(out_name,),
                        attrs={
                            "kernel_hw": (kh, kw),
                            "strides": (sh, sw),
                            "pads": (pt, pb, pl, pr),
                            "dilations": (dh, dw),
                            "groups": c_in,
                            "auto_pad": auto_pad,
                            "bias_en": has_bias,
                            "act_type": "NONE",
                            "res_add_en": False,
                            "acc_dtype": "INT32",
                            "out_dtype": "INT8",
                        },
                        target="NPU" if hw_ok else "CPU",
                    )
                )
            else:
                grp_in = (x_name, w_name, inps[2]) if has_bias else (x_name, w_name)
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="ConvGrouped",
                        inputs=grp_in,
                        outputs=(out_name,),
                        attrs={
                            "kernel_hw": (kh, kw),
                            "strides": (sh, sw),
                            "pads": (pt, pb, pl, pr),
                            "dilations": (dh, dw),
                            "groups": group,
                        },
                        target="CPU",
                    )
                )

        elif op_type == "BatchNormalization":
            if len(inps) < 5:
                raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", f"BatchNormalization {nname!r} expects 5 inputs")
            raw_x = node.inputs[0]
            x_name, sc_name, bt_name, mn_name, vr_name = inps[0], inps[1], inps[2], inps[3], inps[4]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            eps = float(node.attributes["epsilon"].f) if "epsilon" in node.attributes else 1e-5
            c_dim = x_td.shape[-1] if x_td.layout == "NHWC" else (x_td.shape[1] if len(x_td.shape) >= 2 else x_td.shape[0])

            params_const = all(tensors[p].is_const for p in (sc_name, bt_name, mn_name, vr_name))
            if params_const:
                gamma_v = _const_floats(sc_name)
                beta_v = _const_floats(bt_name)
                mean_v = _const_floats(mn_name)
                var_v = _const_floats(vr_name)
                # Always enforce strict finite & non-negative variance/epsilon checks (§3.2.4)
                if not math.isfinite(eps) or eps < 0.0:
                    raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"BN {nname!r} invalid epsilon={eps}")
                if len(gamma_v) != c_dim or len(beta_v) != c_dim or len(mean_v) != c_dim or len(var_v) != c_dim:
                    raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"BN {nname!r} param len mismatch C={c_dim}")
                for c in range(c_dim):
                    if not (
                        math.isfinite(gamma_v[c])
                        and math.isfinite(beta_v[c])
                        and math.isfinite(mean_v[c])
                        and math.isfinite(var_v[c])
                    ):
                        raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"BN {nname!r} non-finite param at ch {c}")
                    if var_v[c] < 0.0:
                        raise CompilerError("E_MID_QUANT_OVERFLOW", "frontend", f"BN {nname!r} negative var at ch {c}")

            # Attempt exact FP64 offline folding into immediate single-fanout Conv2D / DWConv
            folded = False
            if (
                params_const
                and x_name in op_producer_idx
                and x_name not in output_set
                and len(consumers_of.get(raw_x, [])) == 1
            ):
                prev_idx = op_producer_idx[x_name]
                prev = op_nodes[prev_idx]
                if (
                    prev.op_type in ("Conv2D", "DWConv")
                    and prev.target == "NPU"
                    and prev.outputs == (x_name,)
                    and prev.inputs[1] in data.float_tensors
                    and tensors[prev.inputs[1]].quant is None
                ):
                    w_old_name = prev.inputs[1]
                    b_old_vals = (
                        _const_floats(prev.inputs[2])
                        if prev.attrs.get("bias_en", False) and len(prev.inputs) >= 3
                        else None
                    )
                    w_new, b_new = _fold_conv_bn_fp64(
                        data.float_tensors[w_old_name],
                        b_old_vals,
                        gamma_v,
                        beta_v,
                        mean_v,
                        var_v,
                        eps,
                        c_dim,
                        nname,
                    )
                    w_fold_name = f"{prev.name}__bn_fold_w"
                    data.float_tensors[w_fold_name] = w_new
                    w_old_td = tensors[w_old_name]
                    tensors[w_fold_name] = TensorDesc(
                        name=w_fold_name,
                        shape=w_old_td.shape,
                        dtype=w_old_td.dtype,
                        layout=w_old_td.layout,
                        is_const=True,
                    )
                    need_bias = prev.attrs.get("bias_en", False) or any(v != 0.0 for v in b_new)
                    new_attrs = dict(prev.attrs)
                    if need_bias:
                        b_fold_name = f"{prev.name}__bn_fold_bias"
                        data.float_tensors[b_fold_name] = b_new
                        tensors[b_fold_name] = TensorDesc(
                            name=b_fold_name, shape=(c_dim,), dtype="FP32", layout="1D", is_const=True
                        )
                        new_attrs["bias_en"] = True
                        new_inputs = (prev.inputs[0], w_fold_name, b_fold_name)
                    else:
                        new_inputs = (prev.inputs[0], w_fold_name)
                    tensors[out_name] = TensorDesc(
                        name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout=x_td.layout, is_const=False
                    )
                    op_nodes[prev_idx] = OpNode(
                        name=prev.name,
                        op_type=prev.op_type,
                        inputs=new_inputs,
                        outputs=(out_name,),
                        attrs=new_attrs,
                        target=prev.target,
                    )
                    op_producer_idx.pop(x_name, None)
                    op_producer_idx[out_name] = prev_idx
                    folded = True

            if not folded:
                tensors[out_name] = TensorDesc(
                    name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout=x_td.layout, is_const=False
                )
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="BatchNormalization",
                        inputs=tuple(inps[:5]),
                        outputs=(out_name,),
                        attrs={"epsilon": eps},
                        target="CPU",
                    )
                )

        elif op_type == "MaxPool":
            x_name = inps[0]
            x_td = tensors[x_name]
            if len(x_td.shape) != 4:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"MaxPool {nname!r} expects 4D input")
            n_b, h_in, w_in, c_in = x_td.shape
            if "kernel_shape" not in node.attributes or len(node.attributes["kernel_shape"].ints) != 2:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"MaxPool {nname!r} requires 2D kernel_shape")
            kh, kw = int(node.attributes["kernel_shape"].ints[0]), int(node.attributes["kernel_shape"].ints[1])
            strides_raw = list(node.attributes["strides"].ints) if "strides" in node.attributes else [1, 1]
            dil_raw = list(node.attributes["dilations"].ints) if "dilations" in node.attributes else [1, 1]
            sh, sw = int(strides_raw[0]), int(strides_raw[1])
            dh, dw = int(dil_raw[0]), int(dil_raw[1])
            ceil_mode = int(node.attributes["ceil_mode"].i) if "ceil_mode" in node.attributes else 0
            pads_raw = list(node.attributes["pads"].ints) if "pads" in node.attributes else []
            pt, pb, pl, pr = _reorder_onnx_pads(pads_raw, nname)
            if ceil_mode != 0:
                h_out = math.ceil((h_in + pt + pb - dh * (kh - 1) - 1) / sh) + 1
                w_out = math.ceil((w_in + pl + pr - dw * (kw - 1) - 1) / sw) + 1
            else:
                h_out = (h_in + pt + pb - dh * (kh - 1) - 1) // sh + 1
                w_out = (w_in + pl + pr - dw * (kw - 1) - 1) // sw + 1
            if h_out <= 0 or w_out <= 0:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"MaxPool {nname!r} non-positive output")

            hw_ok = (
                n_b == 1
                and ceil_mode == 0
                and dh == 1
                and dw == 1
                and len(node.outputs) == 1
                and 1 <= kh <= 16
                and 1 <= kw <= 16
                and 1 <= sh <= 16
                and 1 <= sw <= 16
                and all(0 <= p <= 15 for p in (pt, pb, pl, pr))
            )
            for oi_out, o in enumerate(node.outputs):
                tensors[o] = TensorDesc(
                    name=o,
                    shape=(n_b, h_out, w_out, c_in),
                    dtype=x_td.dtype if oi_out == 0 else "INT64",
                    layout="NHWC",
                    is_const=False,
                )
            _append_op(
                OpNode(
                    name=nname,
                    op_type="MaxPool2d",
                    inputs=(x_name,),
                    outputs=tuple(node.outputs),
                    attrs={
                        "kernel_hw": (kh, kw),
                        "strides": (sh, sw),
                        "pads": (pt, pb, pl, pr),
                        "dilations": (dh, dw),
                        "ceil_mode": ceil_mode,
                        "pad_val_policy": "q_min",
                        "dtype": "INT8",
                    },
                    target="NPU" if hw_ok else "CPU",
                )
            )

        elif op_type == "Resize":
            x_name = inps[0]
            x_td = tensors[x_name]
            if len(x_td.shape) != 4:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Resize {nname!r} expects 4D input")
            n_b, h_in, w_in, c_in = x_td.shape
            mode = (
                node.attributes["mode"].s.decode("utf-8").lower()
                if "mode" in node.attributes
                else "nearest"
            )
            ctm = (
                node.attributes["coordinate_transformation_mode"].s.decode("utf-8").lower()
                if "coordinate_transformation_mode" in node.attributes
                else "half_pixel"
            )
            if ctm == "align_corners":
                coord_mode = "asymmetric"
                align_corners = 1
                ctm_ok = True
            elif ctm in ("asymmetric", "half_pixel"):
                coord_mode = ctm
                align_corners = 0
                ctm_ok = True
            else:
                coord_mode = ctm
                align_corners = 0
                ctm_ok = False

            roi_name = inps[1] if len(inps) >= 3 else ""
            scales_name = inps[2] if len(inps) >= 3 else (inps[1] if len(inps) == 2 else "")
            sizes_name = inps[3] if len(inps) >= 4 else ""
            has_roi = bool(
                roi_name
                and roi_name in tensors
                and (not tensors[roi_name].is_const or len(_const_floats(roi_name)) > 0)
            )

            static_ok = False
            scale_h = 1.0
            scale_w = 1.0
            h_out, w_out = h_in, w_in
            if sizes_name and sizes_name in tensors and tensors[sizes_name].is_const:
                sz = _const_ints(sizes_name)
                if len(sz) == 4 and sz[0] == n_b and sz[1] == c_in and sz[2] > 0 and sz[3] > 0:
                    h_out, w_out = sz[2], sz[3]
                    scale_h = h_out / float(h_in)
                    scale_w = w_out / float(w_in)
                    static_ok = True
            elif scales_name and scales_name in tensors and tensors[scales_name].is_const:
                sc = _const_floats(scales_name)
                if len(sc) == 4 and abs(sc[0] - 1.0) < 1e-6 and abs(sc[1] - 1.0) < 1e-6 and sc[2] > 0.0 and sc[3] > 0.0:
                    scale_h, scale_w = float(sc[2]), float(sc[3])
                    h_out = int(math.floor(h_in * scale_h))
                    w_out = int(math.floor(w_in * scale_w))
                    static_ok = h_out > 0 and w_out > 0

            hw_ok = (
                n_b == 1
                and static_ok
                and ctm_ok
                and not has_roi
                and mode in ("nearest", "linear")
                and not (align_corners == 1 and coord_mode == "half_pixel")
                and scale_h > (2.0 ** -16)
                and scale_w > (2.0 ** -16)
            )
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(
                name=out_name, shape=(n_b, h_out, w_out, c_in), dtype=x_td.dtype, layout="NHWC", is_const=False
            )
            resize_attrs: Dict[str, object] = {
                "mode": mode,
                "coord_mode": coord_mode,
                "align_corners": align_corners,
                "has_roi": has_roi,
            }
            if static_ok:
                resize_attrs["scales"] = (_round_fp16(scale_h), _round_fp16(scale_w))
            _append_op(
                OpNode(
                    name=nname,
                    op_type="Resize",
                    inputs=(x_name,),
                    outputs=(out_name,),
                    attrs=resize_attrs,
                    target="NPU" if hw_ok else "CPU",
                )
            )

        elif op_type == "Concat":
            valid_inps = [i for i in inps if i]
            if not valid_inps:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Concat {nname!r} has 0 inputs")
            first_td = tensors[valid_inps[0]]
            rank = len(first_td.shape)
            raw_axis = int(node.attributes["axis"].i) if "axis" in node.attributes else 1
            if rank == 4 and first_td.layout == "NHWC":
                nhwc_axis = _map_nchw_axis_to_nhwc(raw_axis)
                out_dims = list(first_td.shape)
                out_dims[nhwc_axis] = 0
                for inp_name in valid_inps:
                    itd = tensors[inp_name]
                    if len(itd.shape) != 4:
                        raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Concat {nname!r} rank mismatch")
                    for d_i in range(4):
                        if d_i != nhwc_axis and itd.shape[d_i] != first_td.shape[d_i]:
                            raise CompilerError(
                                "E_FE_DYNAMIC_SHAPE",
                                "frontend",
                                f"Concat {nname!r} dim {d_i} mismatch: {itd.shape} vs {first_td.shape}",
                            )
                    out_dims[nhwc_axis] += itd.shape[nhwc_axis]
                out_name = node.outputs[0]
                tensors[out_name] = TensorDesc(
                    name=out_name, shape=tuple(out_dims), dtype=first_td.dtype, layout="NHWC", is_const=False
                )
                hw_ok = nhwc_axis == 3 and out_dims[0] == 1
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="Concat",
                        inputs=tuple(valid_inps),
                        outputs=(out_name,),
                        attrs={"axis": nhwc_axis},
                        target="NPU" if hw_ok else "CPU",
                    )
                )
            else:
                ax = raw_axis % rank
                out_dims = list(first_td.shape)
                out_dims[ax] = 0
                for inp_name in valid_inps:
                    itd = tensors[inp_name]
                    if len(itd.shape) != rank:
                        raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Concat {nname!r} rank mismatch")
                    for d_i in range(rank):
                        if d_i != ax and itd.shape[d_i] != first_td.shape[d_i]:
                            raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Concat {nname!r} dim mismatch")
                    out_dims[ax] += itd.shape[ax]
                out_name = node.outputs[0]
                tensors[out_name] = TensorDesc(
                    name=out_name, shape=tuple(out_dims), dtype=first_td.dtype, layout=first_td.layout, is_const=False
                )
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="Concat",
                        inputs=tuple(valid_inps),
                        outputs=(out_name,),
                        attrs={"axis": ax},
                        target="CPU",
                    )
                )

        elif op_type == "Split":
            x_name = inps[0]
            x_td = tensors[x_name]
            rank = len(x_td.shape)
            raw_axis = int(node.attributes["axis"].i) if "axis" in node.attributes else 0
            eff_axis = _map_nchw_axis_to_nhwc(raw_axis) if (rank == 4 and x_td.layout == "NHWC") else (raw_axis % rank)
            dim_size = x_td.shape[eff_axis]
            num_out = len(node.outputs)
            if num_out == 0:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Split {nname!r} has 0 outputs")
            if len(inps) >= 2 and inps[1] and inps[1] in tensors and tensors[inps[1]].is_const:
                splits = _const_ints(inps[1])
            elif "split" in node.attributes:
                splits = [int(v) for v in node.attributes["split"].ints]
            else:
                if dim_size % num_out != 0:
                    raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Split {nname!r} dim {dim_size} not divisible by {num_out}")
                splits = [dim_size // num_out] * num_out
            if len(splits) != num_out or any(s <= 0 for s in splits) or sum(splits) != dim_size:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Split {nname!r} invalid split sizes {splits} for dim {dim_size}")
            for o_name, sp_sz in zip(node.outputs, splits):
                o_dims = list(x_td.shape)
                o_dims[eff_axis] = sp_sz
                tensors[o_name] = TensorDesc(
                    name=o_name, shape=tuple(o_dims), dtype=x_td.dtype, layout=x_td.layout, is_const=False
                )
            hw_ok = rank == 4 and x_td.layout == "NHWC" and x_td.shape[0] == 1 and eff_axis == 3
            _append_op(
                OpNode(
                    name=nname,
                    op_type="Split",
                    inputs=(x_name,),
                    outputs=tuple(node.outputs),
                    attrs={"axis": eff_axis, "split": tuple(splits)},
                    target="NPU" if hw_ok else "CPU",
                )
            )

        elif op_type == "GlobalAveragePool":
            x_name = inps[0]
            x_td = tensors[x_name]
            if len(x_td.shape) != 4:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"GlobalAveragePool {nname!r} expects 4D input")
            n_b, h_in, w_in, c_in = x_td.shape
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(
                name=out_name, shape=(n_b, 1, 1, c_in), dtype=x_td.dtype, layout="NHWC", is_const=False
            )
            _append_op(
                OpNode(
                    name=nname,
                    op_type="GlobalAveragePool",
                    inputs=(x_name,),
                    outputs=(out_name,),
                    attrs={"kernel_hw": (h_in, w_in), "strides": (1, 1), "pads": (0, 0, 0, 0)},
                    target="NPU" if n_b == 1 else "CPU",
                )
            )

        elif op_type == "Flatten":
            x_name = inps[0]
            x_td = tensors[x_name]
            axis = int(node.attributes["axis"].i) if "axis" in node.attributes else 1
            rank = len(x_td.shape)
            norm_ax = axis % (rank + 1) if axis < 0 else axis
            d0 = math.prod(x_td.shape[:norm_ax]) if norm_ax > 0 else 1
            d1 = math.prod(x_td.shape[norm_ax:]) if norm_ax < rank else 1
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(name=out_name, shape=(d0, d1), dtype=x_td.dtype, layout="ND", is_const=False)
            zero_copy_gap = (
                rank == 4 and x_td.layout == "NHWC" and x_td.shape[0] == 1 and x_td.shape[1] == 1 and x_td.shape[2] == 1 and norm_ax == 1
            )
            _append_op(
                OpNode(
                    name=nname,
                    op_type="Flatten",
                    inputs=(x_name,),
                    outputs=(out_name,),
                    attrs={"axis": norm_ax},
                    target="NPU" if zero_copy_gap else "CPU",
                )
            )

        elif op_type == "Sigmoid":
            x_name = inps[0]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(
                name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout=x_td.layout, is_const=False
            )
            hw_ok = len(x_td.shape) == 4 and x_td.layout == "NHWC" and x_td.shape[0] == 1
            _append_op(
                OpNode(
                    name=nname,
                    op_type="Sigmoid",
                    inputs=(x_name,),
                    outputs=(out_name,),
                    attrs={},
                    target="NPU" if hw_ok else "CPU",
                )
            )

        elif op_type == "Mul":
            a_name, b_name = inps[0], inps[1]
            a_td, b_td = tensors[a_name], tensors[b_name]
            out_name = node.outputs[0]
            if a_td.shape == b_td.shape:
                tensors[out_name] = TensorDesc(
                    name=out_name, shape=a_td.shape, dtype=a_td.dtype, layout=a_td.layout, is_const=False
                )
                hw_ok = len(a_td.shape) == 4 and a_td.layout == "NHWC" and a_td.shape[0] == 1
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="Mul",
                        inputs=(a_name, b_name),
                        outputs=(out_name,),
                        attrs={},
                        target="NPU" if hw_ok else "CPU",
                    )
                )
            else:
                out_shape = a_td.shape if math.prod(a_td.shape) >= math.prod(b_td.shape) else b_td.shape
                tensors[out_name] = TensorDesc(
                    name=out_name, shape=out_shape, dtype=a_td.dtype, layout=a_td.layout, is_const=False
                )
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="Mul",
                        inputs=(a_name, b_name),
                        outputs=(out_name,),
                        attrs={},
                        target="CPU",
                    )
                )

        elif op_type == "Reshape":
            x_name = inps[0]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            out_shape = x_td.shape
            if len(inps) >= 2 and inps[1] and inps[1] in tensors and tensors[inps[1]].is_const:
                req = _const_ints(inps[1])
                total = math.prod(x_td.shape)
                resolved_dims: List[int] = []
                neg_idx = -1
                known_prod = 1
                for di, rv in enumerate(req):
                    if rv == 0 and di < len(x_td.shape):
                        rv = x_td.shape[di]
                    if rv == -1:
                        neg_idx = di
                        resolved_dims.append(-1)
                    else:
                        resolved_dims.append(rv)
                        known_prod *= rv
                if neg_idx >= 0 and known_prod > 0 and total % known_prod == 0:
                    resolved_dims[neg_idx] = total // known_prod
                if all(d > 0 for d in resolved_dims):
                    out_shape = tuple(resolved_dims)
            tensors[out_name] = TensorDesc(name=out_name, shape=out_shape, dtype=x_td.dtype, layout="ND", is_const=False)
            _append_op(
                OpNode(
                    name=nname,
                    op_type="Reshape",
                    inputs=tuple(i for i in inps if i),
                    outputs=(out_name,),
                    attrs={},
                    target="CPU",
                )
            )

        elif op_type == "Gemm":
            alpha = node.attributes["alpha"].f if "alpha" in node.attributes else 1.0
            beta = node.attributes["beta"].f if "beta" in node.attributes else 1.0
            trans_a = node.attributes["transA"].i if "transA" in node.attributes else 0
            trans_b = node.attributes["transB"].i if "transB" in node.attributes else 0
            a_name, b_name = inps[0], inps[1]
            a_td = tensors[a_name]
            b_td = tensors[b_name]
            if abs(alpha - 1.0) > 1e-6 or abs(beta - 1.0) > 1e-6 or trans_a != 0:
                if len(a_td.shape) == 2 and len(b_td.shape) == 2:
                    m_out = a_td.shape[1] if trans_a else a_td.shape[0]
                    n_out = b_td.shape[0] if trans_b else b_td.shape[1]
                    out_shape: Tuple[int, ...] = (m_out, n_out)
                else:
                    out_shape = a_td.shape
                for o in node.outputs:
                    tensors[o] = TensorDesc(name=o, shape=out_shape, dtype=a_td.dtype, layout="ND", is_const=False)
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="GemmUnsupported",
                        inputs=tuple(i for i in inps if i),
                        outputs=tuple(node.outputs),
                        attrs={"alpha": alpha, "beta": beta, "transA": trans_a, "transB": trans_b},
                        target="CPU",
                    )
                )
                continue

            if len(a_td.shape) != 2 or len(b_td.shape) != 2:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Gemm {nname!r} expects 2D inputs")
            if trans_b == 1:
                if not b_td.is_const:
                    raise CompilerError("E_FE_UNSUPPORTED_OP", "frontend", f"Gemm {nname!r} transB=1 requires const B")
                n_dim, k_dim = b_td.shape
                b_kn_name = f"{b_name}__kn"
                if b_kn_name not in tensors:
                    b_kn_quant: Optional[QuantParam] = None
                    if b_td.quant is not None:
                        if b_td.quant.granularity == "per_tensor":
                            b_kn_quant = b_td.quant
                        elif const_quant_axis.get(b_name, 0) == 0:
                            b_kn_quant = b_td.quant
                            const_quant_axis[b_kn_name] = 1
                    tensors[b_kn_name] = TensorDesc(
                        name=b_kn_name,
                        shape=(k_dim, n_dim),
                        dtype=b_td.dtype,
                        layout="ND",
                        is_const=True,
                        quant=b_kn_quant,
                    )
                    if b_name in data.float_tensors:
                        data.float_tensors[b_kn_name] = _transpose_2d(data.float_tensors[b_name], n_dim, k_dim)
                    if b_name in data.int_tensors:
                        data.int_tensors[b_kn_name] = _transpose_2d(data.int_tensors[b_name], n_dim, k_dim)
                b_use = b_kn_name
                k_b, n_b = k_dim, n_dim
            else:
                b_use = _ensure_out_channel_quant(b_name)
                k_b, n_b = b_td.shape

            m_a, k_a = a_td.shape
            if k_a != k_b:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Gemm {nname!r} K mismatch: {k_a} vs {k_b}")

            has_bias = len(inps) >= 3 and bool(inps[2])
            lin_inputs = (a_name, b_use, inps[2]) if has_bias else (a_name, b_use)
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(name=out_name, shape=(m_a, n_b), dtype=a_td.dtype, layout="ND", is_const=False)
            _append_op(
                OpNode(
                    name=nname,
                    op_type="Linear",
                    inputs=lin_inputs,
                    outputs=(out_name,),
                    attrs={"bias_en": has_bias, "act_type": "NONE", "res_add_en": False},
                    target="NPU",
                )
            )

        elif op_type == "MatMul":
            a_name, b_name = inps[0], _ensure_out_channel_quant(inps[1])
            a_td, b_td = tensors[a_name], tensors[b_name]
            if len(a_td.shape) != 2 or len(b_td.shape) != 2 or a_td.shape[1] != b_td.shape[0]:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"MatMul {nname!r} shape mismatch: {a_td.shape} x {b_td.shape}")
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(
                name=out_name, shape=(a_td.shape[0], b_td.shape[1]), dtype=a_td.dtype, layout="ND", is_const=False
            )
            _append_op(
                OpNode(
                    name=nname,
                    op_type="Linear",
                    inputs=(a_name, b_name),
                    outputs=(out_name,),
                    attrs={"bias_en": False, "act_type": "NONE", "res_add_en": False},
                    target="NPU",
                )
            )

        elif op_type == "Add":
            x_name, y_name = inps[0], inps[1]
            x_td, y_td = tensors[x_name], tensors[y_name]
            out_name = node.outputs[0]

            def _is_channel_bias_const(td: TensorDesc) -> Tuple[bool, int]:
                if not td.is_const:
                    return False, 0
                sh = td.shape
                if len(sh) == 1:
                    return True, sh[0]
                if len(sh) == 2 and sh[0] == 1:
                    return True, sh[1]
                if len(sh) == 4 and sh[0] == 1 and sh[2] == 1 and sh[3] == 1:
                    return True, sh[1]
                if len(sh) == 4 and sh[0] == 1 and sh[1] == 1 and sh[2] == 1:
                    return True, sh[3]
                return False, 0

            def _ensure_1d_bias(b_name: str, ch: int) -> str:
                b_td = tensors[b_name]
                if len(b_td.shape) == 1 or len(b_td.shape) == 2:
                    return b_name
                b1d = f"{b_name}__b1d"
                if b1d not in tensors:
                    tensors[b1d] = TensorDesc(name=b1d, shape=(ch,), dtype=b_td.dtype, layout="1D", is_const=True)
                    if b_name in data.float_tensors:
                        data.float_tensors[b1d] = list(data.float_tensors[b_name])
                    if b_name in data.int_tensors:
                        data.int_tensors[b1d] = list(data.int_tensors[b_name])
                return b1d

            y_is_b, y_ch = _is_channel_bias_const(y_td)
            x_is_b, x_ch = _is_channel_bias_const(x_td)
            if y_is_b and not x_td.is_const:
                if x_td.shape[-1] != y_ch:
                    raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"BiasAdd {nname!r} N mismatch")
                b_use = _ensure_1d_bias(y_name, y_ch)
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout=x_td.layout)
                _append_op(OpNode(name=nname, op_type="BiasAdd", inputs=(x_name, b_use), outputs=(out_name,), target="NPU"))
            elif x_is_b and not y_td.is_const:
                if y_td.shape[-1] != x_ch:
                    raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"BiasAdd {nname!r} N mismatch")
                b_use = _ensure_1d_bias(x_name, x_ch)
                tensors[out_name] = TensorDesc(name=out_name, shape=y_td.shape, dtype=y_td.dtype, layout=y_td.layout)
                _append_op(OpNode(name=nname, op_type="BiasAdd", inputs=(y_name, b_use), outputs=(out_name,), target="NPU"))
            elif x_td.shape == y_td.shape:
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout=x_td.layout)
                _append_op(OpNode(name=nname, op_type="ResidualAdd", inputs=(x_name, y_name), outputs=(out_name,), target="NPU"))
            else:
                raise CompilerError(
                    "E_FE_DYNAMIC_SHAPE", "frontend", f"ResidualAdd {nname!r} shape mismatch: {x_td.shape} vs {y_td.shape}"
                )

        elif op_type == "Relu":
            x_name = inps[0]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout=x_td.layout)
            _append_op(OpNode(name=nname, op_type="Relu", inputs=(x_name,), outputs=(out_name,), target="NPU"))

        elif op_type == "Clip":
            x_name = inps[0]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            cmin = -128.0
            cmax = 127.0
            dynamic_bounds = False
            if "min" in node.attributes:
                cmin = float(node.attributes["min"].f)
            elif len(inps) >= 2 and inps[1]:
                min_name = inps[1]
                if min_name in data.float_tensors and data.float_tensors[min_name]:
                    cmin = float(data.float_tensors[min_name][0])
                elif min_name in data.int_tensors and data.int_tensors[min_name]:
                    cmin = float(data.int_tensors[min_name][0])
                else:
                    dynamic_bounds = True
            if "max" in node.attributes:
                cmax = float(node.attributes["max"].f)
            elif len(inps) >= 3 and inps[2]:
                max_name = inps[2]
                if max_name in data.float_tensors and data.float_tensors[max_name]:
                    cmax = float(data.float_tensors[max_name][0])
                elif max_name in data.int_tensors and data.int_tensors[max_name]:
                    cmax = float(data.int_tensors[max_name][0])
                else:
                    dynamic_bounds = True
            tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout=x_td.layout)
            if dynamic_bounds:
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="ClipDynamic",
                        inputs=tuple(inp for inp in inps if inp),
                        outputs=(out_name,),
                        attrs={},
                        target="CPU",
                    )
                )
            else:
                _append_op(
                    OpNode(
                        name=nname,
                        op_type="Clip",
                        inputs=(x_name,),
                        outputs=(out_name,),
                        attrs={"clamp_min": cmin, "clamp_max": cmax},
                        target="NPU",
                    )
                )

        else:
            # Preserve unsupported op explicitly as CPU node (for partitioner)
            first_td = tensors[inps[0]]
            for o in node.outputs:
                tensors[o] = TensorDesc(name=o, shape=first_td.shape, dtype=first_td.dtype, layout=first_td.layout)
            _append_op(
                OpNode(
                    name=nname,
                    op_type=op_type,
                    inputs=tuple(inp for inp in inps if inp),
                    outputs=tuple(node.outputs),
                    attrs={},
                    target="CPU",
                )
            )

    ordered = _check_acyclic(op_nodes)
    # Prune folded QDQ temporary activation tensors that are neither initializers, graph I/O, nor referenced by nodes
    keep_tensors: Set[str] = set(init_names) | input_set | output_set
    for n in ordered:
        keep_tensors.update(n.inputs)
        keep_tensors.update(n.outputs)
    tensors = {k: td for k, td in tensors.items() if k in keep_tensors or td.is_const}

    # Single initial subgraph (partitioner splits NPU/CPU cleanly)
    init_target = "NPU" if all(n.target == "NPU" for n in ordered) else "CPU"
    # Group cleanly by target if mixed
    if init_target == "NPU":
        sg_in = list(dict.fromkeys(graph_inputs + [t for t in tensors if tensors[t].is_const and any(t in n.inputs for n in ordered)]))
        subgraphs = [Subgraph("sg0", "NPU", sg_in, list(graph_outputs), ordered)]
    else:
        subgraphs = []
        for i, n in enumerate(ordered):
            raw_outs = [o for o in n.outputs if o in output_set]
            subgraphs.append(Subgraph(f"raw_{i}", n.target, list(n.inputs), raw_outs, [n]))

    graph_ir = GraphIR(
        model_name=model_name or g.name or "onnx_model",
        tensors=tensors,
        subgraphs=subgraphs,
    )
    graph_ir.validate()
    return graph_ir, data
