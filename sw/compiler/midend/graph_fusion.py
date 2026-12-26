# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §5.1, §5.2, §5.3, §5.3.1, §5.4, §5.5, §8.4, 附录 A.2
# Contracts: sw/compiler/ir/graph_ir.py
"""3.2a Operator Fusion Pass (Layer-A PpuEpilogueCapability + Layer-B MacroFusionRegistry)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, Optional, Set, Tuple

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph


@dataclass(frozen=True)
class PpuEpilogueCapability:
    """Declarative hardware PPU_STORE tail-fusion capability for a producer op."""

    op_type: str
    allowed_tails: FrozenSet[str]
    stage_order: Tuple[str, ...] = ("BiasAdd", "Requant", "Act", "ResidualAdd")
    allow_post_res_act: bool = False


_STANDARD_PPU_TAILS: FrozenSet[str] = frozenset({"BiasAdd", "Relu", "Clip", "ResidualAdd"})

# Layer A: Declarative capability-table-driven PPU tail fusion (Bias -> Requant -> Act -> ResAdd)
PPU_EPILOGUE_CAPABILITIES: Dict[str, PpuEpilogueCapability] = {
    "Linear": PpuEpilogueCapability("Linear", _STANDARD_PPU_TAILS),
    "Conv2D": PpuEpilogueCapability("Conv2D", _STANDARD_PPU_TAILS),
    "MatMul": PpuEpilogueCapability("MatMul", _STANDARD_PPU_TAILS),
}

# Backward-compatible view mapping producer op_type -> allowed tail op_types
PPU_FUSABLE_PRODUCERS: Dict[str, Set[str]] = {
    op: set(cap.allowed_tails) for op, cap in PPU_EPILOGUE_CAPABILITIES.items()
}

# Layer B: Pluggable Macro-Pattern Fusion Registry (e.g. Conv+BN, FlashAttn, RMSNorm, RoPE, SwiGLU)
MacroPatternFn = Callable[[List[OpNode], Set[str]], Tuple[List[OpNode], bool]]


class MacroFusionRegistry:
    """Priority-ordered registry for Layer-B mathematical macro-pattern fusion plugins."""

    def __init__(self) -> None:
        self._plugins: Dict[str, MacroPatternFn] = {}
        self._priorities: Dict[str, int] = {}

    def register(self, name: str, fn: MacroPatternFn, *, priority: int = 100) -> None:
        """Register a macro-pattern plugin; lower priority value executes earlier."""
        self._plugins[name] = fn
        self._priorities[name] = int(priority)

    def unregister(self, name: str) -> None:
        self._plugins.pop(name, None)
        self._priorities.pop(name, None)

    def list_plugins(self) -> List[Tuple[int, str]]:
        return sorted((self._priorities.get(k, 100), k) for k in self._plugins)

    def run(self, nodes: List[OpNode], tensors_out: Set[str]) -> Tuple[List[OpNode], bool]:
        any_changed = False
        for _, name in self.list_plugins():
            fn = self._plugins.get(name)
            if fn is None:
                continue
            while True:
                nodes, changed = fn(nodes, tensors_out)
                if changed:
                    any_changed = True
                else:
                    break
        return nodes, any_changed


def _macro_fuse_silu(nodes: List[OpNode], tensors_out: Set[str]) -> Tuple[List[OpNode], bool]:
    """Layer-B plugin: fold single-fanout Sigmoid(x) * x -> VecSfuLut(func_id='silu') (§5.3.1)."""
    consumer_cnt: Dict[str, int] = {}
    for n in nodes:
        for inp in n.inputs:
            consumer_cnt[inp] = consumer_cnt.get(inp, 0) + 1

    for i, sig in enumerate(nodes):
        if sig.op_type != "Sigmoid" or sig.target != "NPU" or not sig.inputs or not sig.outputs:
            continue
        x = sig.inputs[0]
        s = sig.outputs[0]
        # Guard G1: s must not be a subgraph boundary output and must have single consumer
        if s in tensors_out or consumer_cnt.get(s, 0) != 1:
            continue
        for j in range(i + 1, len(nodes)):
            mul = nodes[j]
            if s not in mul.inputs:
                continue
            if mul.op_type == "Mul" and mul.target == "NPU" and (mul.inputs == (x, s) or mul.inputs == (s, x)):
                out_nodes = list(nodes)
                out_nodes[j] = OpNode(
                    name=f"{sig.name}+{mul.name}",
                    op_type="VecSfuLut",
                    inputs=(x,),
                    outputs=mul.outputs,
                    attrs={"func_id": "silu", "dtype": "INT8"},
                    target="NPU",
                )
                out_nodes.pop(i)
                return out_nodes, True
            break
    return nodes, False


def _macro_lower_standalone_sigmoid(nodes: List[OpNode], _tensors_out: Set[str]) -> Tuple[List[OpNode], bool]:
    """Layer-B plugin: lower remaining standalone/multi-fanout NPU Sigmoid -> VecSfuLut(func_id='sigmoid')."""
    for i, n in enumerate(nodes):
        if n.op_type == "Sigmoid" and n.target == "NPU":
            out_nodes = list(nodes)
            out_nodes[i] = OpNode(
                name=n.name,
                op_type="VecSfuLut",
                inputs=n.inputs,
                outputs=n.outputs,
                attrs={"func_id": "sigmoid", "dtype": "INT8"},
                target="NPU",
            )
            return out_nodes, True
    return nodes, False


DEFAULT_MACRO_REGISTRY = MacroFusionRegistry()
DEFAULT_MACRO_REGISTRY.register("silu_from_sigmoid_mul", _macro_fuse_silu, priority=10)
DEFAULT_MACRO_REGISTRY.register("sigmoid_to_lut", _macro_lower_standalone_sigmoid, priority=20)
MACRO_PATTERN_REGISTRY: Dict[str, MacroPatternFn] = DEFAULT_MACRO_REGISTRY._plugins


def register_macro_pattern(name: str, fn: MacroPatternFn, *, priority: int = 100) -> None:
    """Register a Layer-B macro-pattern fusion plugin without modifying core Layer-A logic."""
    DEFAULT_MACRO_REGISTRY.register(name, fn, priority=priority)


def _run_layer_b_macros(
    nodes: List[OpNode],
    tensors_out: Set[str],
    registry: MacroFusionRegistry = DEFAULT_MACRO_REGISTRY,
) -> Tuple[List[OpNode], bool]:
    return registry.run(nodes, tensors_out)


def _lookup_epilogue_cap(op_type: str) -> Optional[PpuEpilogueCapability]:
    cap = PPU_EPILOGUE_CAPABILITIES.get(op_type)
    if cap is not None:
        return cap
    tails = PPU_FUSABLE_PRODUCERS.get(op_type)
    if tails:
        return PpuEpilogueCapability(op_type, frozenset(tails))
    return None


def _fuse_subgraph(
    sg: Subgraph,
    tensors_out: Set[str],
    macro_registry: MacroFusionRegistry = DEFAULT_MACRO_REGISTRY,
) -> Subgraph:
    if sg.target != "NPU":
        return sg

    nodes = list(sg.nodes)
    changed = True
    while changed:
        changed = False
        nodes, macro_changed = _run_layer_b_macros(nodes, tensors_out, macro_registry)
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
            cap = _lookup_epilogue_cap(n.op_type)
            if cap is None:
                continue
            allowed_tails = cap.allowed_tails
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
            # CRITICAL (#15 Option A): NEVER fuse Relu/Clip AFTER res_add_en=True unless capability permits!
            if (
                c.op_type in ("Relu", "Clip")
                and (cap.allow_post_res_act or not attrs.get("res_add_en", False))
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
