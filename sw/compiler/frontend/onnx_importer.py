"""3.2a ONNX Importer: real .onnx -> normalized static GraphIR + TensorDataStore."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph, TensorDesc
from sw.compiler.isa_spec import CompilerError

from .onnx_proto import ONNX_DTYPE_TO_STR, OnnxModel, OnnxNode, decode_onnx_bytes, decode_onnx_file


@dataclass
class TensorDataStore:
    """In-memory numeric store for constant tensors (keeps frozen GraphIR schema unmodified)."""

    float_tensors: Dict[str, List[float]] = field(default_factory=dict)
    int_tensors: Dict[str, List[int]] = field(default_factory=dict)
    raw_bytes: Dict[str, bytes] = field(default_factory=dict)


def _transpose_2d(vals: List[float], rows: int, cols: int) -> List[float]:
    out = [0.0] * (rows * cols)
    for r in range(rows):
        for c in range(cols):
            out[c * rows + r] = vals[r * cols + c]
    return out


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

    # 3. Normalize ONNX nodes & run static shape inference
    op_nodes: List[OpNode] = []
    for idx, node in enumerate(g.nodes):
        nname = node.name or f"{node.op_type}_{idx}"
        op_type = node.op_type

        if op_type == "Gemm":
            alpha = node.attributes["alpha"].f if "alpha" in node.attributes else 1.0
            beta = node.attributes["beta"].f if "beta" in node.attributes else 1.0
            trans_a = node.attributes["transA"].i if "transA" in node.attributes else 0
            trans_b = node.attributes["transB"].i if "transB" in node.attributes else 0
            a_name, b_name = node.inputs[0], node.inputs[1]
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
                        inputs=tuple(node.inputs),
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
                    tensors[b_kn_name] = TensorDesc(
                        name=b_kn_name, shape=(k_dim, n_dim), dtype=b_td.dtype, layout="ND", is_const=True
                    )
                    if b_name in data.float_tensors:
                        data.float_tensors[b_kn_name] = _transpose_2d(data.float_tensors[b_name], n_dim, k_dim)
                    elif b_name in data.int_tensors:
                        data.int_tensors[b_kn_name] = [
                            int(x) for x in _transpose_2d([float(v) for v in data.int_tensors[b_name]], n_dim, k_dim)
                        ]
                b_use = b_kn_name
                k_b, n_b = k_dim, n_dim
            else:
                b_use = b_name
                k_b, n_b = b_td.shape

            m_a, k_a = a_td.shape
            if k_a != k_b:
                raise CompilerError("E_FE_DYNAMIC_SHAPE", "frontend", f"Gemm {nname!r} K mismatch: {k_a} vs {k_b}")

            has_bias = len(node.inputs) >= 3 and bool(node.inputs[2])
            lin_inputs = (a_name, b_use, node.inputs[2]) if has_bias else (a_name, b_use)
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
            a_name, b_name = node.inputs[0], node.inputs[1]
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
            x_name, y_name = node.inputs[0], node.inputs[1]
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
            x_name = node.inputs[0]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            tensors[out_name] = TensorDesc(name=out_name, shape=x_td.shape, dtype=x_td.dtype, layout="ND")
            op_nodes.append(OpNode(name=nname, op_type="Relu", inputs=(x_name,), outputs=(out_name,), target="NPU"))

        elif op_type == "Clip":
            x_name = node.inputs[0]
            x_td = tensors[x_name]
            out_name = node.outputs[0]
            cmin = -128.0
            cmax = 127.0
            dynamic_bounds = False
            if "min" in node.attributes:
                cmin = float(node.attributes["min"].f)
            elif len(node.inputs) >= 2 and node.inputs[1]:
                min_name = node.inputs[1]
                if min_name in data.float_tensors and data.float_tensors[min_name]:
                    cmin = float(data.float_tensors[min_name][0])
                elif min_name in data.int_tensors and data.int_tensors[min_name]:
                    cmin = float(data.int_tensors[min_name][0])
                else:
                    dynamic_bounds = True
            if "max" in node.attributes:
                cmax = float(node.attributes["max"].f)
            elif len(node.inputs) >= 3 and node.inputs[2]:
                max_name = node.inputs[2]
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
                        inputs=tuple(inp for inp in node.inputs if inp),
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
            first_td = tensors[node.inputs[0]]
            for o in node.outputs:
                tensors[o] = TensorDesc(name=o, shape=first_td.shape, dtype=first_td.dtype, layout="ND")
            op_nodes.append(
                OpNode(
                    name=nname,
                    op_type=op_type,
                    inputs=tuple(node.inputs),
                    outputs=tuple(node.outputs),
                    attrs={},
                    target="CPU",
                )
            )

    ordered = _check_acyclic(op_nodes)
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
