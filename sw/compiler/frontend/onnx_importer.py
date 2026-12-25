# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §1.1, §3.1, §3.2.3, §3.3, §3.4, §8.3, 附录 A.3
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/isa_spec.py
"""3.2a ONNX Importer: real .onnx (FP32 & QAT QDQ) -> normalized static GraphIR + TensorDataStore."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, TypeVar, Union

from sw.compiler.ir.graph_ir import GraphIR, OpNode, QuantParam, Subgraph, TensorDesc
from sw.compiler.isa_spec import CompilerError

from .onnx_proto import ONNX_DTYPE_TO_STR, OnnxModel, OnnxNode, decode_onnx_bytes, decode_onnx_file

_T = TypeVar("_T", int, float)


@dataclass
class TensorDataStore:
    """In-memory numeric store for constant tensors (keeps frozen GraphIR schema unmodified)."""

    float_tensors: Dict[str, List[float]] = field(default_factory=dict)
    int_tensors: Dict[str, List[int]] = field(default_factory=dict)
    raw_bytes: Dict[str, bytes] = field(default_factory=dict)


def _transpose_2d(vals: List[_T], rows: int, cols: int) -> List[_T]:
    out = [vals[0]] * (rows * cols) if vals else []
    for r in range(rows):
        for c in range(cols):
            out[c * rows + r] = vals[r * cols + c]
    return out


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
    graph_inputs: List[str] = []
    for vi in g.inputs:
        if vi.name in init_names:
            continue
        if not vi.dims or any(d <= 0 for d in vi.dims):
            raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Input {vi.name!r} has dynamic/invalid dims {vi.dims}")
        dtype_str = ONNX_DTYPE_TO_STR.get(vi.elem_type, "FP32")
        tensors[vi.name] = TensorDesc(
            name=vi.name,
            shape=tuple(vi.dims),
            dtype=dtype_str,
            layout="ND",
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
    pending_act_q: Dict[str, Tuple[str, QuantParam]] = {}
    const_quant_axis: Dict[str, int] = {}

    def _resolve(name: str) -> str:
        while name in alias:
            name = alias[name]
        return name

    def _extract_qdq_param(
        node: OnnxNode,
        inps: List[str],
        nname: str,
    ) -> Optional[Tuple[QuantParam, Optional[int]]]:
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

        if len(inps) >= 3 and inps[2]:
            zp_name = inps[2]
            if zp_name not in tensors or not tensors[zp_name].is_const:
                return None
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
            for zv in zp_raw:
                if int(zv) < -128 or int(zv) > 127:
                    raise CompilerError(
                        "E_MID_QUANT_OVERFLOW",
                        "frontend",
                        f"QDQ {nname!r} zero_point={zv} out of signed INT8 [-128, 127]",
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
        return qp, axis_attr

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

    # 3. Normalize ONNX nodes & run static shape inference (+ QAT QDQ folding)
    op_nodes: List[OpNode] = []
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
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype="INT8", layout="ND")
                op_nodes.append(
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

            qp, axis_attr = qdq_res
            if x_td.is_const:
                x_f = (
                    data.float_tensors[x_name]
                    if x_name in data.float_tensors
                    else [float(v) for v in data.int_tensors[x_name]]
                )
                if qp.granularity == "per_tensor":
                    s0, z0 = qp.scale[0], qp.zero_point[0]
                    q_vals = [max(-128, min(127, int(round(v / s0)) + z0)) for v in x_f]
                else:
                    ax = _infer_qdq_axis(x_td.shape, len(qp.scale), axis_attr, x_name, nname)
                    const_quant_axis[out_name] = ax
                    q_vals = []
                    for fi, v in enumerate(x_f):
                        ci = _channel_index(fi, x_td.shape, ax)
                        q_vals.append(max(-128, min(127, int(round(v / qp.scale[ci])) + qp.zero_point[ci])))
                data.int_tensors[out_name] = q_vals
                tensors[out_name] = TensorDesc(
                    name=out_name, shape=x_td.shape, dtype="INT8", layout="ND", is_const=True, quant=qp
                )
            else:
                q_consumers = consumers_of.get(out_name, [])
                if (
                    qp.granularity == "per_tensor"
                    and out_name not in output_set
                    and q_consumers
                    and all(c.op_type == "DequantizeLinear" for c in q_consumers)
                ):
                    pending_act_q[out_name] = (x_name, qp)
                    tensors[out_name] = TensorDesc(
                        name=out_name, shape=x_td.shape, dtype="INT8", layout="ND", is_const=False, quant=qp
                    )
                else:
                    tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype="INT8", layout="ND")
                    op_nodes.append(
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
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype="FP32", layout="ND")
                op_nodes.append(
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

            qp, axis_attr = qdq_res
            if x_td.is_const:
                q_vals = (
                    data.int_tensors[x_name]
                    if x_name in data.int_tensors
                    else [int(round(v)) for v in data.float_tensors[x_name]]
                )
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
                    elif len(x_td.shape) == 2:
                        w_qp = qp
                        const_quant_axis[out_name] = ax
                tensors[out_name] = TensorDesc(
                    name=out_name, shape=x_td.shape, dtype="FP32", layout="ND", is_const=True, quant=w_qp
                )
            elif raw_x in pending_act_q and qp.granularity == "per_tensor":
                src_act = _resolve(pending_act_q[raw_x][0])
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
                    tensors[out_name] = TensorDesc(
                        name=out_name,
                        shape=src_td.shape,
                        dtype="FP32",
                        layout=src_td.layout,
                        is_const=False,
                        quant=qp,
                    )
                    alias[src_act] = out_name
                elif out_name not in output_set:
                    updated_td = TensorDesc(
                        name=src_act,
                        shape=src_td.shape,
                        dtype=src_td.dtype,
                        layout=src_td.layout,
                        is_const=src_td.is_const,
                        quant=qp,
                    )
                    tensors[src_act] = updated_td
                    tensors[out_name] = updated_td
                    alias[out_name] = src_act
                else:
                    tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype="FP32", layout="ND")
                    op_nodes.append(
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
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype="FP32", layout="ND")
                op_nodes.append(
                    OpNode(
                        name=nname,
                        op_type="DequantizeLinear",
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
                op_nodes.append(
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
            op_nodes.append(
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
            op_nodes.append(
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
            # Detect 1D / (1, N) constant BiasAdd vs 2D ResidualAdd
            if y_td.is_const and (len(y_td.shape) == 1 or (len(y_td.shape) == 2 and y_td.shape[0] == 1)):
                n_b = y_td.shape[-1]
                if x_td.shape[-1] != n_b:
                    raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"BiasAdd {nname!r} N mismatch")
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout="ND")
                op_nodes.append(OpNode(name=nname, op_type="BiasAdd", inputs=(x_name, y_name), outputs=(out_name,), target="NPU"))
            elif x_td.is_const and (len(x_td.shape) == 1 or (len(x_td.shape) == 2 and x_td.shape[0] == 1)):
                n_b = x_td.shape[-1]
                if y_td.shape[-1] != n_b:
                    raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"BiasAdd {nname!r} N mismatch")
                tensors[out_name] = TensorDesc(name=out_name, shape=y_td.shape, dtype=y_td.dtype, layout="ND")
                op_nodes.append(OpNode(name=nname, op_type="BiasAdd", inputs=(y_name, x_name), outputs=(out_name,), target="NPU"))
            else:
                if x_td.shape != y_td.shape:
                    raise CompilerError(
                        "E_FE_DYNAMIC_SHAPE", "frontend", f"ResidualAdd {nname!r} shape mismatch: {x_td.shape} vs {y_td.shape}"
                    )
                tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout="ND")
                op_nodes.append(OpNode(name=nname, op_type="ResidualAdd", inputs=(x_name, y_name), outputs=(out_name,), target="NPU"))

        elif op_type == "Relu":
            x_name = inps[0]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout="ND")
            op_nodes.append(OpNode(name=nname, op_type="Relu", inputs=(x_name,), outputs=(out_name,), target="NPU"))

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
            tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout="ND")
            if dynamic_bounds:
                op_nodes.append(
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
                op_nodes.append(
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
                tensors[o] = TensorDesc(name=o, shape=first_td.shape, dtype=first_td.dtype, layout="ND")
            op_nodes.append(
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
            subgraphs.append(Subgraph(f"raw_{i}", n.target, list(n.inputs), list(n.outputs), [n]))

    graph_ir = GraphIR(
        model_name=model_name or g.name or "onnx_model",
        tensors=tensors,
        subgraphs=subgraphs,
    )
    graph_ir.validate()
    return graph_ir, data
