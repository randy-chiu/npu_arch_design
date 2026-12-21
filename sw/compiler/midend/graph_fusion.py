"""3.2a Operator Fusion Pass (strictly aligned with #15 Option A PPU order: Bias -> Requant -> Act -> ResAdd)."""
from __future__ import annotations

from typing import Callable, Dict, List, Set, Tuple

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph

# Layer A: Capability-table-driven PPU tail fusion (Option A order: Bias -> Requant -> Act -> ResAdd)
PPU_FUSABLE_PRODUCERS: Dict[str, Set[str]] = {
    "Linear": {"BiasAdd", "Relu", "Clip", "ResidualAdd"},
    "Conv2D": {"BiasAdd", "Relu", "Clip", "ResidualAdd"},
    "MatMul": {"BiasAdd", "Relu", "Clip", "ResidualAdd"},
}

# Layer B: Pluggable Macro-Pattern Fusion Registry (e.g. Conv+BN, FlashAttn, RMSNorm, SwiGLU)
MacroPatternFn = Callable[[List[OpNode], Set[str]], Tuple[List[OpNode], bool]]
MACRO_PATTERN_REGISTRY: Dict[str, MacroPatternFn] = {}


def register_macro_pattern(name: str, fn: MacroPatternFn) -> None:
    """Register a Layer-B macro-pattern fusion plugin without modifying core Layer-A logic."""
    MACRO_PATTERN_REGISTRY[name] = fn


def _run_layer_b_macros(nodes: List[OpNode], tensors_out: Set[str]) -> Tuple[List[OpNode], bool]:
    any_changed = False
    for name in sorted(MACRO_PATTERN_REGISTRY.keys()):
        nodes, changed = MACRO_PATTERN_REGISTRY[name](nodes, tensors_out)
        if changed:
            any_changed = True
    return nodes, any_changed


def _fuse_subgraph(sg: Subgraph, tensors_out: Set[str]) -> Subgraph:
    if sg.target != "NPU":
        return sg

    nodes = list(sg.nodes)
    changed = True
    while changed:
        changed = False
        nodes, macro_changed = _run_layer_b_macros(nodes, tensors_out)
        if macro_changed:
            changed = True
            continue

        # Count consumers of each tensor within subgraph
        consumer_cnt: Dict[str, int] = {}
        prod_idx: Dict[str, int] = {}
        for idx, n in enumerate(nodes):
            for o in n.outputs:
                prod_idx[o] = idx
            for inp in n.inputs:
                consumer_cnt[inp] = consumer_cnt.get(inp, 0) + 1

        for idx, n in enumerate(nodes):
            allowed_tails = PPU_FUSABLE_PRODUCERS.get(n.op_type)
            if not allowed_tails:
                continue
            out_t = n.outputs[0]
            if out_t in tensors_out or consumer_cnt.get(out_t, 0) != 1:
                continue
            # Find the unique consumer
            c_idx = -1
            for j in range(idx + 1, len(nodes)):
                if out_t in nodes[j].inputs:
                    c_idx = j
                    break
            if c_idx < 0:
                continue
            c = nodes[c_idx]
            if c.op_type not in allowed_tails:
                continue
            attrs = dict(n.attrs)

            # Pattern F1: Producer(no bias, no act, no res) + BiasAdd -> Producer(bias_en=True)
            if (
                c.op_type == "BiasAdd"
                and not attrs.get("bias_en", False)
                and attrs.get("act_type", "NONE") == "NONE"
                and not attrs.get("res_add_en", False)
                and c.inputs[0] == out_t
            ):
                attrs["bias_en"] = True
                fused = OpNode(
                    name=f"{n.name}+{c.name}",
                    op_type=n.op_type,
                    inputs=(n.inputs[0], n.inputs[1], c.inputs[1]),
                    outputs=c.outputs,
                    attrs=attrs,
                    target="NPU",
                )
                nodes[idx] = fused
                nodes.pop(c_idx)
                changed = True
                break

            # Pattern F2: Producer(no res_add, no act yet) + Relu/Clip -> Producer(act_type=...)
            # CRITICAL (#15 Option A): NEVER fuse Relu/Clip AFTER res_add_en=True!
            if (
                c.op_type in ("Relu", "Clip")
                and not attrs.get("res_add_en", False)
                and attrs.get("act_type", "NONE") == "NONE"
            ):
                if c.op_type == "Relu":
                    attrs["act_type"] = "RELU"
                else:
                    attrs["act_type"] = "CLAMP"
                    attrs["clamp_min"] = c.attrs.get("clamp_min", -128.0)
                    attrs["clamp_max"] = c.attrs.get("clamp_max", 127.0)
                fused = OpNode(
                    name=f"{n.name}+{c.name}",
                    op_type=n.op_type,
                    inputs=n.inputs,
                    outputs=c.outputs,
                    attrs=attrs,
                    target="NPU",
                )
                nodes[idx] = fused
                nodes.pop(c_idx)
                changed = True
                break

            # Pattern F3: Producer(no res_add yet) + ResidualAdd(out_t, res_t) -> Producer(res_add_en=True)
            if c.op_type == "ResidualAdd" and not attrs.get("res_add_en", False):
                other = c.inputs[1] if c.inputs[0] == out_t else c.inputs[0]
                # Ensure `other` is available BEFORE `n` (no cycle introduced!)
                other_prod = prod_idx.get(other, -1)
                if other_prod < idx:
                    attrs["res_add_en"] = True
                    fused = OpNode(
                        name=f"{n.name}+{c.name}",
                        op_type=n.op_type,
                        inputs=n.inputs + (other,),
                        outputs=c.outputs,
                        attrs=attrs,
                        target="NPU",
                    )
                    nodes[idx] = fused
                    nodes.pop(c_idx)
                    changed = True
                    break

    return Subgraph(
        subgraph_id=sg.subgraph_id,
        target=sg.target,
        inputs=list(sg.inputs),
        outputs=list(sg.outputs),
        nodes=nodes,
    )


def fuse_graph(graph: GraphIR, data: TensorDataStore) -> Tuple[GraphIR, TensorDataStore]:
    """Fuse Linear + Bias + Act(pre-res) + Residual patterns on NPU subgraphs."""
    fused_sgs = [_fuse_subgraph(sg, set(sg.outputs)) for sg in graph.subgraphs]
    out_graph = GraphIR(
        model_name=graph.model_name,
        tensors=dict(graph.tensors),
        subgraphs=fused_sgs,
        schema_version=graph.schema_version,
    )
    out_graph.validate()
    return out_graph, data
