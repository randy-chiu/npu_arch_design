# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §1.2, §2.2, §2.3, §3.2.2
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/npub_format.py
"""Independent pure-Python FP64 GraphIR interpreter for 4.3 Compiler QA fusion equivalence checks."""
from __future__ import annotations

from typing import Dict, List, Sequence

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
                # Optional Bias
                bias_name = node.inputs[2] if len(node.inputs) >= 3 and node.inputs[2] else attrs.get("bias")
                if bias_name and bias_name in env:
                    bvec = env[bias_name]
                    for i in range(m):
                        for j in range(n):
                            y[i * n + j] += bvec[j]
                # Optional Act (Option A order: Act BEFORE ResidualAdd)
                act = str(attrs.get("act_type", attrs.get("activation", "NONE"))).upper()
                if act == "RELU":
                    y = [v if v > 0.0 else 0.0 for v in y]
                elif act == "RELU6":
                    y = [min(max(v, 0.0), 6.0) for v in y]
                # Optional ResidualAdd
                res_name = node.inputs[3] if len(node.inputs) >= 4 and node.inputs[3] else attrs.get("residual")
                if res_name and res_name in env:
                    rvec = env[res_name]
                    y = [a + b for a, b in zip(y, rvec)]
                env[node.outputs[0]] = y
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
