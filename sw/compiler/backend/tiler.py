"""3.2b Contract-Driven Deterministic Tiler & L1 Cascading Planner (3.1 OpFamily + TacticPool + TacticCostCache).

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §3.3, §3.4, §4.3, §4.4
Contracts: sw/kernels/registry.py, sw/kernels/base.py, sw/kernels/tactic_cost_cache.py, sw/compiler/ir/graph_ir.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sw.compiler.ir.graph_ir import OpNode, Subgraph, TensorDesc
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS, SKUS
from sw.compiler.ir.schedule_ir import ACC_BANK_BYTES
from sw.compiler.isa_spec import CompilerError
from sw.kernels.base import TacticEnv, TacticProposal
from sw.kernels.registry import get_op_family
from sw.kernels.tactic_cost_cache import TacticCostCache

from .cost_model import K0, L1_LINE_BYTES, M0, N0, ceil_div, evaluate_op_tactics

# GraphIR op_type -> 3.1 OpFamily op_kind mapping (zero per-op hardcoded scheduling branches)
OP_TYPE_TO_KIND: Dict[str, str] = {
    "Linear": "gemm_int8",
    "BiasAdd": "bias_add_int8",
    "Relu": "relu_int8",
    "ResidualAdd": "residual_add_int8",
}


def align_up(a: int, m: int) -> int:
    return ((a + m - 1) // m) * m


def resolve_op_kind(op_type: str) -> str:
    """Resolve GraphIR OpNode.op_type to its registered 3.1 OpFamily op_kind."""
    op_kind = OP_TYPE_TO_KIND.get(op_type)
    if op_kind is None:
        raise CompilerError("E_FE_UNSUPPORTED_OP", "scheduler", f"Unsupported op_type={op_type!r}")
    return op_kind


def _infer_sku_name(sku: Dict[str, Any], sku_name: Optional[str] = None) -> str:
    if sku_name:
        return sku_name
    for name, params in SKUS.items():
        if params == sku:
            return name
    return str(sku.get("name", "CUSTOM"))


@dataclass(frozen=True)
class TilePlan:
    node_name: str
    op_kind: str
    m_total: int
    n_total: int
    k_total: int
    m_tile: int
    n_tile: int
    k_tile: int
    m_chunks: int
    n_chunks: int
    k_chunks: int
    cascade_in_l1: bool = False
    cascade_out_l1: bool = False
    loop_order: str = "MN"
    tactic_id: str = ""
    cost_source: str = "analytical"


def _can_fit_single_gemm_tile(
    m_cap: int,
    n_cap: int,
    k_cap: int,
    bg_lines: int,
    l1_max_lines: int,
    bias_en: bool,
    res_en: bool,
    per_ch: bool,
) -> bool:
    """Query 3.1 OpFamily.resources() to check if a single 1x1x1 macro-tile fits in ACC & 4-BG L1."""
    demand = get_op_family("gemm_int8").resources(
        m_cap,
        k_cap,
        n_cap,
        k_chunks=1,
        bias_en=bias_en,
        res_add_en=res_en,
        per_channel=per_ch,
        double_buf=False,
    )
    if demand.acc_bytes > ACC_BANK_BYTES:
        return False
    if any(bg > bg_lines for bg in demand.l1_bg_lines):
        return False
    return demand.l1_total_lines <= l1_max_lines


def _build_tactic_env(
    node: OpNode,
    op_kind: str,
    tensors: Dict[str, TensorDesc],
    sku: Dict[str, Any],
    sku_name: str,
) -> TacticEnv:
    family = get_op_family(op_kind)
    trait = family.get_trait(node.attrs)
    if "K" in trait.reduction_axes:
        m_total, k_total = tensors[node.inputs[0]].shape
        _, n_total = tensors[node.inputs[1]].shape
    else:
        m_total, n_total = tensors[node.inputs[0]].shape
        k_total = 1

    out_td = tensors[node.outputs[0]]
    relu_zp = out_td.quant.zero_point[0] if out_td.quant is not None else 0
    return TacticEnv(
        sku_name=sku_name,
        sku_params=sku,
        m_total=m_total,
        k_total=k_total,
        n_total=n_total,
        act_dtype=tensors[node.inputs[0]].dtype,
        wgt_dtype=tensors[node.inputs[1]].dtype if len(node.inputs) > 1 and "K" in trait.reduction_axes else "INT8",
        out_dtype=out_td.dtype,
        bias_en=bool(node.attrs.get("bias_en", False)),
        res_add_en=bool(node.attrs.get("res_add_en", False)),
        per_channel=int(node.attrs.get("quant_gran", 0)) == 1,
        relu_zp=relu_zp,
    )


def _select_best_proposal(
    node_name: str,
    op_kind: str,
    env: TacticEnv,
    cost_cache: Optional[TacticCostCache] = None,
) -> TacticProposal:
    proposals = evaluate_op_tactics(op_kind, env, cost_cache=cost_cache)
    if not proposals:
        l1_kb = int(env.sku_params.get("l1_kb", 0))
        raise CompilerError(
            "E_SCH_L1_OOM",
            "scheduler",
            f"No feasible tactic for {node_name!r} ({op_kind}, {env.shape_key}) within L1={l1_kb}KB",
        )

    # 3.2b graph-level small-layer anti-fragmentation guard: if a 1x1x1 single-macro proposal exists,
    # avoid fragmenting it via analytical inter-tile PP so cross-layer L1 Cascading stays eligible
    # (unless an explicit CA-measured cache entry overrides analytical cost).
    has_single_macro = any(
        p.m_chunks == 1 and p.n_chunks == 1 and p.k_chunks == 1 for p in proposals
    )
    if has_single_macro:
        eligible = [
            p
            for p in proposals
            if not (p.inter_tile_pp and p.pipe_cycles.cost_source != "ca_cache")
        ]
        if eligible:
            return eligible[0]
    return proposals[0]


def _choose_op_tile(
    node: OpNode,
    op_kind: str,
    env: TacticEnv,
    *,
    cost_cache: Optional[TacticCostCache] = None,
) -> TilePlan:
    best = _select_best_proposal(node.name, op_kind, env, cost_cache=cost_cache)
    return TilePlan(
        node_name=node.name,
        op_kind=op_kind,
        m_total=env.m_total,
        n_total=env.n_total,
        k_total=env.k_total,
        m_tile=best.m_tile,
        n_tile=best.n_tile,
        k_tile=best.k_tile,
        m_chunks=best.m_chunks,
        n_chunks=best.n_chunks,
        k_chunks=best.k_chunks,
        loop_order=best.loop_order,
        tactic_id=best.tactic_id,
        cost_source=best.pipe_cycles.cost_source,
    )


def _choose_vec_tile(
    node: OpNode,
    op_kind: str,
    m: int,
    n: int,
    sku: Dict[str, Any],
    *,
    sku_name: Optional[str] = None,
    cost_cache: Optional[TacticCostCache] = None,
) -> TilePlan:
    """Contract-driven entry point for non-ACC VEC ops (delegates to 3.1 OpFamily.query_tactics)."""
    resolved_sku = _infer_sku_name(sku, sku_name)
    env = TacticEnv(sku_name=resolved_sku, sku_params=sku, m_total=m, k_total=1, n_total=n)
    return _choose_op_tile(node, op_kind, env, cost_cache=cost_cache)


def _l1_row_stride_lines(plan: TilePlan, node: OpNode, role: str) -> int:
    """Query 3.1 OpFamily.resources() to obtain the exact L1 row stride (lines/row) for `role`."""
    family = get_op_family(plan.op_kind)
    trait = family.get_trait(node.attrs)
    demand = family.resources(
        plan.m_tile,
        plan.k_tile,
        plan.n_tile,
        k_chunks=plan.k_chunks,
        bias_en=bool(node.attrs.get("bias_en", False)),
        res_add_en=bool(node.attrs.get("res_add_en", False)),
        per_channel=int(node.attrs.get("quant_gran", 0)) == 1,
        double_buf=(plan.k_chunks >= 2),
        m_valid=plan.m_total,
        n_valid=plan.n_total,
    )
    rows = align_up(plan.m_tile, M0) if trait.uses_acc else plan.m_total
    return demand.l1_buffers[role].lines // max(1, rows)


def plan_tiling(
    subgraph: Subgraph,
    tensors: Dict[str, TensorDesc],
    sku: Dict[str, Any],
    *,
    sku_name: Optional[str] = None,
    cost_cache: Optional[TacticCostCache] = None,
) -> List[TilePlan]:
    """Solve deterministic TilePlan per node via 3.1 OpFamily contracts and mark L1-cascaded pairs."""
    resolved_sku = _infer_sku_name(sku, sku_name)
    plans: List[TilePlan] = []
    for node in subgraph.nodes:
        op_kind = resolve_op_kind(node.op_type)
        env = _build_tactic_env(node, op_kind, tensors, sku, resolved_sku)
        plans.append(_choose_op_tile(node, op_kind, env, cost_cache=cost_cache))

    # Determine L1 cascading opportunities using OpFamily.get_trait() + resources() row-stride match
    consumer_cnt: Dict[str, int] = {}
    for node in subgraph.nodes:
        for inp in node.inputs:
            consumer_cnt[inp] = consumer_cnt.get(inp, 0) + 1
    sg_outs = set(subgraph.outputs)

    mutable = list(plans)
    for i in range(len(subgraph.nodes) - 1):
        n_cur = subgraph.nodes[i]
        n_nxt = subgraph.nodes[i + 1]
        p_cur = mutable[i]
        p_nxt = mutable[i + 1]
        out_t = n_cur.outputs[0]

        cur_trait = get_op_family(p_cur.op_kind).get_trait(n_cur.attrs)
        nxt_trait = get_op_family(p_nxt.op_kind).get_trait(n_nxt.attrs)
        if (
            cur_trait.cascadable_out
            and nxt_trait.cascadable_in
            and out_t not in sg_outs
            and consumer_cnt.get(out_t, 0) == 1
            and n_nxt.inputs[0] == out_t
            and p_cur.m_chunks == 1
            and p_cur.n_chunks == 1
            and p_nxt.m_chunks == 1
            and p_nxt.n_chunks == 1
            and p_nxt.k_chunks == 1
        ):
            cur_stride = _l1_row_stride_lines(p_cur, n_cur, "out")
            nxt_stride = _l1_row_stride_lines(p_nxt, n_nxt, "a")
            if cur_stride == nxt_stride:
                mutable[i] = TilePlan(**{**p_cur.__dict__, "cascade_out_l1": True})
                mutable[i + 1] = TilePlan(**{**p_nxt.__dict__, "cascade_in_l1": True})

    return mutable
