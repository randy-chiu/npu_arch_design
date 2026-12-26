# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §1.1, §4.1, §4.2.2, §4.2.3, §4.2.4, §4.3, §4.4, §8.3
# Contracts: sw/compiler/ir/graph_ir.py, arch/configs/npu_sku_params.jsonc
"""3.2a Acyclic Heterogeneous Partitioner (CAP_MASK CapabilityTable + Quotient-DAG Union-Find)."""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Set

from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph, TensorDesc
from sw.compiler.isa_spec import CompilerError, IsaSpec

ITER1_SUPPORTED_OPS = frozenset({"Linear", "BiasAdd", "Relu", "Clip", "ResidualAdd"})
VISION_CAP_IM2COL_OPS = frozenset(
    {
        "Conv2D",
        "DWConv",
        "MaxPool2d",
        "Resize",
        "Concat",
        "Split",
        "VecSfuLut",
        "Sigmoid",
        "Mul",
        "GlobalAveragePool",
        "Flatten",
    }
)
SUPPORTED_LUT_FUNCS = frozenset(
    {"silu", "sigmoid", "relu", "hardswish", "gelu", "mish", "tanh", "affine_requant"}
)


class CapabilityTable:
    """Queries whether an OpNode is supported by the target SKU and CAP_MASK."""

    def __init__(
        self,
        isa_spec: IsaSpec,
        sku_name: str = "GEN1_4T",
        cap_mask: Optional[int] = None,
    ) -> None:
        self.isa_spec = isa_spec
        self.sku = isa_spec.get_sku(sku_name)
        cap_int8 = 1 << isa_spec.csu_cap_bits["INT8"]
        cap_im2col = 1 << isa_spec.csu_cap_bits["IM2COL"]
        self.cap_mask = (cap_int8 | cap_im2col) if cap_mask is None else int(cap_mask)

    def has_cap(self, cap_name: str) -> bool:
        bit = self.isa_spec.csu_cap_bits.get(cap_name)
        if bit is None:
            return False
        return bool((self.cap_mask >> bit) & 1)

    def is_supported(self, node: OpNode, tensors: Dict[str, TensorDesc]) -> bool:
        if node.op_type in ITER1_SUPPORTED_OPS:
            if not self.has_cap("INT8"):
                return False
            if node.op_type == "Linear":
                if len(node.inputs) < 2 or not tensors[node.inputs[1]].is_const:
                    return False
            return True

        if node.op_type not in VISION_CAP_IM2COL_OPS:
            return False
        if not (self.has_cap("INT8") and self.has_cap("IM2COL")):
            return False
        if not node.inputs or node.inputs[0] not in tensors:
            return False
        x_td = tensors[node.inputs[0]]

        if node.op_type == "Conv2D":
            if len(node.inputs) < 2 or not tensors[node.inputs[1]].is_const:
                return False
            if len(x_td.shape) != 4 or x_td.shape[0] != 1:
                return False
            if str(node.attrs.get("auto_pad", "NOTSET")) not in ("", "NOTSET"):
                return False
            if int(node.attrs.get("groups", 1)) != 1:
                return False
            kh, kw = node.attrs.get("kernel_hw", (1, 1))
            sh, sw = node.attrs.get("strides", (1, 1))
            dh, dw = node.attrs.get("dilations", (1, 1))
            pads = node.attrs.get("pads", (0, 0, 0, 0))
            return (
                1 <= int(kh) <= 16
                and 1 <= int(kw) <= 16
                and 1 <= int(sh) <= 16
                and 1 <= int(sw) <= 16
                and 1 <= int(dh) <= 16
                and 1 <= int(dw) <= 16
                and len(pads) == 4
                and all(0 <= int(p) <= 15 for p in pads)
            )

        if node.op_type == "DWConv":
            if len(node.inputs) < 2 or not tensors[node.inputs[1]].is_const:
                return False
            if len(x_td.shape) != 4 or x_td.shape[0] != 1:
                return False
            if str(node.attrs.get("auto_pad", "NOTSET")) not in ("", "NOTSET"):
                return False
            if int(node.attrs.get("groups", 0)) != x_td.shape[3]:
                return False
            kh, kw = node.attrs.get("kernel_hw", (1, 1))
            sh, sw = node.attrs.get("strides", (1, 1))
            dh, dw = node.attrs.get("dilations", (1, 1))
            pads = node.attrs.get("pads", (0, 0, 0, 0))
            return (
                1 <= int(kh) <= 16
                and 1 <= int(kw) <= 16
                and 1 <= int(sh) <= 16
                and 1 <= int(sw) <= 16
                and 1 <= int(dh) <= 16
                and 1 <= int(dw) <= 16
                and len(pads) == 4
                and all(0 <= int(p) <= 15 for p in pads)
            )

        if node.op_type == "MaxPool2d":
            if len(x_td.shape) != 4 or x_td.shape[0] != 1 or len(node.outputs) != 1:
                return False
            if int(node.attrs.get("ceil_mode", 0)) != 0:
                return False
            dh, dw = node.attrs.get("dilations", (1, 1))
            kh, kw = node.attrs.get("kernel_hw", (1, 1))
            sh, sw = node.attrs.get("strides", (1, 1))
            pads = node.attrs.get("pads", (0, 0, 0, 0))
            return (
                int(dh) == 1
                and int(dw) == 1
                and 1 <= int(kh) <= 16
                and 1 <= int(kw) <= 16
                and 1 <= int(sh) <= 16
                and 1 <= int(sw) <= 16
                and len(pads) == 4
                and all(0 <= int(p) <= 15 for p in pads)
            )

        if node.op_type == "Resize":
            if len(x_td.shape) != 4 or x_td.shape[0] != 1:
                return False
            mode = str(node.attrs.get("mode", "nearest")).lower()
            coord_mode = str(node.attrs.get("coord_mode", "asymmetric")).lower()
            align_corners = int(node.attrs.get("align_corners", 0))
            if node.attrs.get("has_roi", False):
                return False
            if mode not in ("nearest", "linear") or coord_mode not in ("asymmetric", "half_pixel"):
                return False
            if align_corners not in (0, 1) or (align_corners == 1 and coord_mode == "half_pixel"):
                return False
            scales = node.attrs.get("scales")
            if not scales or len(scales) != 2:
                return False
            return float(scales[0]) > (2.0 ** -16) and float(scales[1]) > (2.0 ** -16)

        if node.op_type == "Concat":
            if int(node.attrs.get("axis", -1)) != 3:
                return False
            return all(
                inp in tensors and len(tensors[inp].shape) == 4 and tensors[inp].shape[0] == 1
                for inp in node.inputs
            )

        if node.op_type == "Split":
            return len(x_td.shape) == 4 and x_td.shape[0] == 1 and int(node.attrs.get("axis", -1)) == 3

        if node.op_type == "GlobalAveragePool":
            return len(x_td.shape) == 4 and x_td.shape[0] == 1

        if node.op_type == "Flatten":
            return (
                len(x_td.shape) == 4
                and x_td.shape[0] == 1
                and x_td.shape[1] == 1
                and x_td.shape[2] == 1
                and int(node.attrs.get("axis", 1)) == 1
            )

        if node.op_type == "VecSfuLut":
            func_id = str(node.attrs.get("func_id", "")).lower()
            if func_id not in SUPPORTED_LUT_FUNCS:
                return False
            return (len(x_td.shape) == 4 and x_td.shape[0] == 1) or len(x_td.shape) == 2

        if node.op_type == "Sigmoid":
            return len(x_td.shape) == 4 and x_td.layout == "NHWC" and x_td.shape[0] == 1

        if node.op_type == "Mul":
            if len(node.inputs) < 2 or node.inputs[1] not in tensors:
                return False
            y_td = tensors[node.inputs[1]]
            return (
                len(x_td.shape) == 4
                and x_td.layout == "NHWC"
                and x_td.shape[0] == 1
                and x_td.shape == y_td.shape
            )

        return False


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
                return ra
            self.parent[ra] = rb
            return rb
        return ra


def partition_graph_acyclic(graph: GraphIR, cap_table: CapabilityTable) -> GraphIR:
    """Partition GraphIR into maximal acyclic NPU & CPU subgraphs using Union-Find."""
    all_nodes: List[OpNode] = []
    for sg in graph.subgraphs:
        all_nodes.extend(sg.nodes)

    n = len(all_nodes)
    if n == 0:
        raise CompilerError("E_FE_PROTO_CORRUPT", "frontend", "Graph has 0 nodes")

    # Build producer map and DAG adjacency
    prod: Dict[str, int] = {}
    for idx, node in enumerate(all_nodes):
        for o in node.outputs:
            prod[o] = idx

    succ: List[Set[int]] = [set() for _ in range(n)]
    indeg = [0] * n
    for idx, node in enumerate(all_nodes):
        for inp in node.inputs:
            if inp in prod:
                u = prod[inp]
                if idx not in succ[u]:
                    succ[u].add(idx)
                    indeg[idx] += 1

    # Topological sort
    q = deque(i for i in range(n) if indeg[i] == 0)
    topo_idx: List[int] = []
    while q:
        u = q.popleft()
        topo_idx.append(u)
        for v in sorted(succ[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo_idx) != n:
        raise CompilerError("E_FE_CYCLE_GRAPH", "frontend", "Cycle detected during partitioning")

    # Classify each node NPU vs CPU
    targets: List[str] = [
        "NPU" if cap_table.is_supported(all_nodes[i], graph.tensors) else "CPU"
        for i in range(n)
    ]

    uf = _UnionFind(n)

    def _creates_cycle(comp_a: int, comp_b: int) -> bool:
        # Check if contracting comp_a and comp_b introduces a cycle in the quotient graph
        comp_nodes: Dict[int, List[int]] = {}
        for i in range(n):
            c = uf.find(i)
            if c == comp_b:
                c = comp_a
            comp_nodes.setdefault(c, []).append(i)
        c_succ: Dict[int, Set[int]] = {c: set() for c in comp_nodes}
        c_indeg: Dict[int, int] = {c: 0 for c in comp_nodes}
        for u in range(n):
            cu = uf.find(u)
            if cu == comp_b:
                cu = comp_a
            for v in succ[u]:
                cv = uf.find(v)
                if cv == comp_b:
                    cv = comp_a
                if cu != cv and cv not in c_succ[cu]:
                    c_succ[cu].add(cv)
                    c_indeg[cv] += 1
        cq = deque(c for c, d in c_indeg.items() if d == 0)
        visited = 0
        while cq:
            cu = cq.popleft()
            visited += 1
            for cv in c_succ[cu]:
                c_indeg[cv] -= 1
                if c_indeg[cv] == 0:
                    cq.append(cv)
        return visited != len(comp_nodes)

    # Greedily merge connected same-target components (NPU first, then CPU tail/blocks) whenever acyclic
    for target_kind in ("NPU", "CPU"):
        for u in topo_idx:
            if targets[u] != target_kind:
                continue
            for v in sorted(succ[u]):
                if targets[v] != target_kind:
                    continue
                cu, cv = uf.find(u), uf.find(v)
                if cu != cv and not _creates_cycle(cu, cv):
                    uf.union(cu, cv)

        # Also merge independent same-target sibling branches (Fork-Join / multi-scale head postproc)
        roots = sorted({uf.find(i) for i in topo_idx if targets[i] == target_kind})
        for i in range(len(roots)):
            for j in range(i + 1, len(roots)):
                ra, rb = uf.find(roots[i]), uf.find(roots[j])
                if ra != rb and not _creates_cycle(ra, rb):
                    uf.union(ra, rb)

    # Build topologically ordered Subgraphs
    comp_members: Dict[int, List[int]] = {}
    for i in topo_idx:
        comp_members.setdefault(uf.find(i), []).append(i)

    c_succ: Dict[int, Set[int]] = {c: set() for c in comp_members}
    c_indeg: Dict[int, int] = {c: 0 for c in comp_members}
    for u in range(n):
        cu = uf.find(u)
        for v in succ[u]:
            cv = uf.find(v)
            if cu != cv and cv not in c_succ[cu]:
                c_succ[cu].add(cv)
                c_indeg[cv] += 1

    cq = deque(sorted(c for c, d in c_indeg.items() if d == 0))
    ordered_comps: List[int] = []
    while cq:
        cu = cq.popleft()
        ordered_comps.append(cu)
        for cv in sorted(c_succ[cu]):
            c_indeg[cv] -= 1
            if c_indeg[cv] == 0:
                cq.append(cv)
    if len(ordered_comps) != len(comp_members):
        raise CompilerError("E_FE_CYCLE_GRAPH", "frontend", "Quotient subgraph DAG has a cycle")

    # External outputs of the whole model
    model_outputs: Set[str] = set()
    for sg in graph.subgraphs:
        model_outputs.update(sg.outputs)

    subgraphs: List[Subgraph] = []
    for sg_idx, comp in enumerate(ordered_comps):
        members = comp_members[comp]
        member_set = set(members)
        sg_target = targets[members[0]]
        sg_nodes = [
            OpNode(
                name=all_nodes[m].name,
                op_type=all_nodes[m].op_type,
                inputs=all_nodes[m].inputs,
                outputs=all_nodes[m].outputs,
                attrs=dict(all_nodes[m].attrs),
                target=sg_target,
            )
            for m in members
        ]
        produced_inside = {o for node in sg_nodes for o in node.outputs}
        sg_inputs: List[str] = []
        for node in sg_nodes:
            for inp in node.inputs:
                if inp not in produced_inside and inp not in sg_inputs:
                    sg_inputs.append(inp)
        sg_outputs: List[str] = []
        for node in sg_nodes:
            for o in node.outputs:
                consumed_outside = any(
                    o in all_nodes[other].inputs
                    for other in range(n)
                    if other not in member_set
                )
                if (consumed_outside or o in model_outputs) and o not in sg_outputs:
                    sg_outputs.append(o)
        subgraphs.append(
            Subgraph(
                subgraph_id=f"sg{sg_idx}_{sg_target.lower()}",
                target=sg_target,
                inputs=sg_inputs,
                outputs=sg_outputs,
                nodes=sg_nodes,
            )
        )

    out_graph = GraphIR(model_name=graph.model_name, tensors=dict(graph.tensors), subgraphs=subgraphs)
    out_graph.validate()
    return out_graph
