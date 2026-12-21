"""3.2b Deterministic Tiler & L1 Cascading Planner (with P1-6b 3-axis clamping, MN/NM & Inter-Tile PP)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from sw.compiler.ir.graph_ir import OpNode, Subgraph, TensorDesc
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.isa_spec import CompilerError

from .cost_model import K0, L1_LINE_BYTES, M0, N0, ceil_div, estimate_gemm_tile_cost, pp_span


def align_up(a: int, m: int) -> int:
    return ((a + m - 1) // m) * m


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
    """Return True if the entire padded GEMM fits in one 16KB ACC bank and 4-BG L1 without splitting."""
    mt = m_cap // M0
    nt = n_cap // N0
    kt = k_cap // K0
    if mt * nt > 16:
        return False
    a_lines = m_cap * ceil_div(k_cap, L1_LINE_BYTES)
    b_lines = kt * nt * 4
    out_lines = m_cap * ceil_div(n_cap, L1_LINE_BYTES)
    aux_lines = (2 * nt if bias_en else 0) + (2 * nt if per_ch else 0) + (out_lines if res_en else 0)
    if a_lines > bg_lines or b_lines > bg_lines or out_lines > bg_lines or aux_lines > bg_lines:
        return False
    return (a_lines + b_lines + out_lines + aux_lines) <= l1_max_lines


def _choose_gemm_tile(node: OpNode, m: int, n: int, k: int, sku: Dict[str, Any]) -> TilePlan:
    l1_kb = int(sku["l1_kb"])
    l1_max_lines = (l1_kb * 1024) // L1_LINE_BYTES
    bg_lines = l1_max_lines // COMMON_PARAMS["L1_BANK_GROUPS"]
    bias_en = bool(node.attrs.get("bias_en", False))
    res_en = bool(node.attrs.get("res_add_en", False))
    per_ch = int(node.attrs.get("quant_gran", 0)) == 1

    m_cap = align_up(m, M0)
    n_cap = align_up(n, N0)
    k_cap = align_up(k, K0)

    # Candidate multiples of M0/N0/K0, clamped to padded tensor dimensions (P1-6b + uncapped physical K_t)
    m_cands = sorted({min(c, m_cap) for c in (16, 32, 48, 64, 96, 128, 192, 256) if min(c, m_cap) >= M0})
    n_cands = sorted({min(c, n_cap) for c in (16, 32, 48, 64, 96, 128, 192, 256) if min(c, n_cap) >= N0})
    k_cands = sorted(
        {min(c, k_cap) for c in (8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 2048) if min(c, k_cap) >= K0}
    )

    # Small-layer anti-fragmentation: if the full op fits in 1 macro-tile, preserve 1x1x1 for L1 Cascading
    fits_single = _can_fit_single_gemm_tile(m_cap, n_cap, k_cap, bg_lines, l1_max_lines, bias_en, res_en, per_ch)

    best_key = None
    best_tuple = None

    for m_t in m_cands:
        mt = m_t // M0
        m_chunks = ceil_div(m, m_t)
        for n_t in n_cands:
            nt = n_t // N0
            if mt * nt > 16:  # ACC single-bank 16 KB hard limit
                continue
            n_chunks = ceil_div(n, n_t)
            out_lines = m_t * ceil_div(n_t, L1_LINE_BYTES)
            aux_lines = (2 * nt if bias_en else 0) + (2 * nt if per_ch else 0) + (out_lines if res_en else 0)
            if out_lines > bg_lines or aux_lines > bg_lines:
                continue
            for k_t in k_cands:
                kt = k_t // K0
                k_chunks = ceil_div(k, k_t)
                a_lines = m_t * ceil_div(k_t, L1_LINE_BYTES)
                b_lines = kt * nt * 4
                need_a = pp_span(a_lines) if k_chunks >= 2 else a_lines
                need_b = pp_span(b_lines) if k_chunks >= 2 else b_lines
                if need_a > bg_lines or need_b > bg_lines:
                    continue
                if need_a + need_b + out_lines + aux_lines > l1_max_lines:
                    continue

                use_pp = (not fits_single) and (m_chunks * n_chunks >= 2)
                orders = ("MN", "NM") if (k_chunks == 1 and m_chunks > 1) else ("MN",)
                for order in orders:
                    cost = estimate_gemm_tile_cost(
                        m,
                        n,
                        k,
                        m_t,
                        n_t,
                        k_t,
                        sku,
                        bias_en=bias_en,
                        res_add_en=res_en,
                        per_channel=per_ch,
                        loop_order=order,
                        inter_tile_pp=use_pp,
                    )
                    # Deterministic tie-breaking: min total_cycles, min ddr_read_bytes, max m_t*n_t, max k_t, MN before NM
                    key = (
                        cost.total_cycles,
                        cost.ddr_read_bytes,
                        -(m_t * n_t),
                        -k_t,
                        0 if order == "MN" else 1,
                        m_t,
                        n_t,
                    )
                    if best_key is None or key < best_key:
                        best_key = key
                        best_tuple = (m_t, n_t, k_t, order)

    if best_tuple is None:
        raise CompilerError(
            "E_SCH_L1_OOM",
            "scheduler",
            f"No feasible tile for {node.name!r} ({m}x{k}x{n}) within L1={l1_kb}KB & ACC=16KB",
        )

    m_t, n_t, k_t, order = best_tuple
    return TilePlan(
        node_name=node.name,
        op_kind="gemm_int8",
        m_total=m,
        n_total=n,
        k_total=k,
        m_tile=m_t,
        n_tile=n_t,
        k_tile=k_t,
        m_chunks=ceil_div(m, m_t),
        n_chunks=ceil_div(n, n_t),
        k_chunks=ceil_div(k, k_t),
        loop_order=order,
    )


def _choose_vec_tile(node: OpNode, op_kind: str, m: int, n: int, sku: Dict[str, Any]) -> TilePlan:
    l1_kb = int(sku["l1_kb"])
    l1_max_lines = (l1_kb * 1024) // L1_LINE_BYTES
    bg_lines = l1_max_lines // COMMON_PARAMS["L1_BANK_GROUPS"]
    # ACC 16 KB check is scoped to ACC-consuming ops in TileSpec.validate(), so non-ACC VEC ops
    # (e.g. RMSNorm/Softmax/Relu/BiasAdd) tile directly up to single-Bank-Group L1 capacity.
    n_aligned = align_up(n, N0)
    max_n_by_bg = (bg_lines // M0) * L1_LINE_BYTES
    n_t = min(n_aligned, max(N0, (max_n_by_bg // N0) * N0))
    lines_per_row = ceil_div(n_t, L1_LINE_BYTES)
    max_m_by_bg = (bg_lines // max(1, lines_per_row) // M0) * M0
    m_t = min(align_up(m, M0), max(M0, max_m_by_bg))
    if m_t * lines_per_row > bg_lines:
        raise CompilerError("E_SCH_L1_OOM", "scheduler", f"VEC op {node.name!r} tile {m_t}x{n_t} exceeds one Bank Group")
    return TilePlan(
        node_name=node.name,
        op_kind=op_kind,
        m_total=m,
        n_total=n,
        k_total=1,
        m_tile=m_t,
        n_tile=n_t,
        k_tile=1,
        m_chunks=ceil_div(m, m_t),
        n_chunks=ceil_div(n, n_t),
        k_chunks=1,
    )


def plan_tiling(subgraph: Subgraph, tensors: Dict[str, TensorDesc], sku: Dict[str, Any]) -> List[TilePlan]:
    """Solve deterministic TilePlan per node and mark eligible L1-cascaded producer->consumer pairs."""
    plans: List[TilePlan] = []
    for node in subgraph.nodes:
        if node.op_type == "Linear":
            m, k = tensors[node.inputs[0]].shape
            _, n = tensors[node.inputs[1]].shape
            plans.append(_choose_gemm_tile(node, m, n, k, sku))
        elif node.op_type == "BiasAdd":
            m, n = tensors[node.inputs[0]].shape
            plans.append(_choose_vec_tile(node, "bias_add_int8", m, n, sku))
        elif node.op_type == "Relu":
            m, n = tensors[node.inputs[0]].shape
            plans.append(_choose_vec_tile(node, "relu_int8", m, n, sku))
        elif node.op_type == "ResidualAdd":
            m, n = tensors[node.inputs[0]].shape
            plans.append(_choose_vec_tile(node, "residual_add_int8", m, n, sku))
        else:
            raise CompilerError("E_FE_UNSUPPORTED_OP", "scheduler", f"Unsupported op_type={node.op_type!r}")

    # Determine L1 cascading opportunities (single-tile producer -> single-tile consumer, matching line stride)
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
        if (
            out_t not in sg_outs
            and consumer_cnt.get(out_t, 0) == 1
            and n_nxt.inputs[0] == out_t
            and p_cur.m_chunks == 1
            and p_cur.n_chunks == 1
            and p_nxt.m_chunks == 1
            and p_nxt.n_chunks == 1
            and p_nxt.k_chunks == 1
        ):
            # Check exact L1 row-stride compatibility
            cur_stride = (
                ceil_div(align_up(p_cur.n_tile, N0), L1_LINE_BYTES)
                if p_cur.op_kind == "gemm_int8"
                else ceil_div(p_cur.n_total, L1_LINE_BYTES)
            )
            nxt_stride = (
                ceil_div(align_up(p_nxt.k_tile, K0), L1_LINE_BYTES)
                if p_nxt.op_kind == "gemm_int8"
                else ceil_div(p_nxt.n_total, L1_LINE_BYTES)
            )
            if cur_stride == nxt_stride:
                mutable[i] = TilePlan(**{**p_cur.__dict__, "cascade_out_l1": True})
                mutable[i + 1] = TilePlan(**{**p_nxt.__dict__, "cascade_in_l1": True})

    return mutable
