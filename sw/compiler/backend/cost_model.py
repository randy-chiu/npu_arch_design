"""3.2b Contract-Driven 5-Pipe Cost Model (delegates to hw_cost_primitives, 3.1 OpFamily & TacticCostCache).

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §3.2, §3.3
Contracts: sw/common/hw_cost_primitives.py, sw/kernels/base.py, sw/kernels/tactic_cost_cache.py, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sw.common.hw_cost_primitives import (
    AXI_STARTUP_CYC,
    K0,
    L1_LINE_BYTES,
    M0,
    MXU_PIPE_DRAIN_CYC,
    N0,
    TILE_CTRL_OVERHEAD_CYC,
    ceil_div,
    estimate_t_mxu,
    estimate_t_ppu,
    estimate_t_tma_ld,
    estimate_t_tma_st,
    estimate_t_vec,
    next_pow2,
    pp_span,
)
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.kernels.base import TacticEnv, TacticProposal
from sw.kernels.registry import KERNEL_REGISTRY, get_op_family, query_op_tactics
from sw.kernels.tactic_cost_cache import TacticCostCache


def _default_acc_op_kind() -> str:
    """Resolve the default ACC-consuming OpFamily op_kind from KERNEL_REGISTRY (zero hardcoded op literal)."""
    for kind, fam in KERNEL_REGISTRY.items():
        if fam.get_trait().uses_acc:
            return kind
    raise KeyError("No ACC-consuming OpFamily registered in KERNEL_REGISTRY")


@dataclass(frozen=True)
class TileCost:
    t_tma_ld: int
    t_mxu_first: int
    t_mxu_acc: int
    t_ppu: int
    t_tma_st: int
    total_cycles: int
    l1_peak_lines: int
    est_mfu: float
    t_tma_ld_b_only: int = 0
    t_tma_ld_a_only: int = 0
    loop_order: str = "MN"
    inter_tile_pp: bool = False
    ddr_read_bytes: int = 0
    l1_util_ratio: float = 0.0
    cost_source: str = "analytical"
    tactic_id: str = ""


def evaluate_op_tactics(
    op_kind: str,
    env: TacticEnv,
    cost_cache: Optional[TacticCostCache] = None,
    *,
    filter_by_budget: bool = False,
) -> List[TacticProposal]:
    """Query 3.1 OpFamily Tier-1/Tier-2 proposals (CA-measured cache strictly overrides analytical estimates)."""
    return query_op_tactics(op_kind, env, cost_cache=cost_cache, filter_by_budget=filter_by_budget)


def tile_cost_from_proposal(proposal: TacticProposal, sku: Dict[str, Any]) -> TileCost:
    """Convert a 3.1 TacticProposal into a TileCost view for 3.2b reporting and diagnostics."""
    l1_max_lines = (int(sku["l1_kb"]) * 1024) // L1_LINE_BYTES
    l1_peak = proposal.resources.l1_total_lines
    pc = proposal.pipe_cycles
    return TileCost(
        t_tma_ld=pc.t_tma_ld,
        t_mxu_first=pc.t_mxu,
        t_mxu_acc=pc.t_mxu,
        t_ppu=pc.t_ppu,
        t_tma_st=pc.t_tma_st,
        total_cycles=pc.total_cycles,
        l1_peak_lines=l1_peak,
        est_mfu=proposal.est_mfu,
        loop_order=proposal.loop_order,
        inter_tile_pp=proposal.inter_tile_pp,
        ddr_read_bytes=proposal.ddr_read_bytes,
        l1_util_ratio=min(1.0, l1_peak / max(1, l1_max_lines)),
        cost_source=pc.cost_source,
        tactic_id=proposal.tactic_id,
    )


def estimate_gemm_tile_cost(
    m_total: int,
    n_total: int,
    k_total: int,
    m_t: int,
    n_t: int,
    k_t: int,
    sku: Dict[str, Any],
    bias_en: bool = False,
    res_add_en: bool = False,
    per_channel: bool = False,
    loop_order: str = "MN",
    inter_tile_pp: bool = False,
    *,
    cost_cache: Optional[TacticCostCache] = None,
    sku_name: str = "GEN1_4T",
    tactic_id: str = "",
    op_kind: Optional[str] = None,
) -> TileCost:
    """Evaluate 5-pipe GEMM tile cost using 3.1 OpFamily.resources(), hw_cost_primitives & optional TacticCostCache."""
    mt = ceil_div(m_t, M0)
    nt = ceil_div(n_t, N0)
    kt = ceil_div(k_t, K0)
    m_chunks = ceil_div(m_total, m_t)
    n_chunks = ceil_div(n_total, n_t)
    k_chunks = ceil_div(k_total, k_t)

    phys_k0 = int(sku["phys_k0"])
    axi_bytes_per_cyc = int(sku["axi_data_bits"]) // 8
    macs = int(sku["macs_per_core"])
    l1_max_lines = (int(sku["l1_kb"]) * 1024) // L1_LINE_BYTES
    bg_lines = l1_max_lines // COMMON_PARAMS["L1_BANK_GROUPS"]

    # Query 3.1 OpFamily Contract (3) for exact L1 buffer line demands (single source of truth)
    resolved_op_kind = op_kind or _default_acc_op_kind()
    family = get_op_family(resolved_op_kind)
    demand = family.resources(
        m_t,
        k_t,
        n_t,
        k_chunks=k_chunks,
        bias_en=bias_en,
        res_add_en=res_add_en,
        per_channel=per_channel,
        double_buf=(k_chunks >= 2),
    )
    a_lines = demand.l1_buffers["a"].lines
    b_lines = demand.l1_buffers["b"].lines
    out_lines = demand.l1_buffers["out"].lines
    fixed_aux_lines = sum(
        demand.l1_buffers[r].lines for r in ("bias", "scale", "zp") if r in demand.l1_buffers
    )
    res_lines = demand.l1_buffers["res"].lines if "res" in demand.l1_buffers else 0
    aux_lines = fixed_aux_lines + res_lines

    a_bytes = mt * M0 * kt * K0
    b_bytes = kt * nt * 128
    aux_fixed_bytes = fixed_aux_lines * L1_LINE_BYTES
    res_bytes = mt * M0 * nt * N0 if res_add_en else 0

    t_mxu_first = estimate_t_mxu(mt, nt, kt, phys_k0, acc_en=0)
    t_mxu_acc = estimate_t_mxu(mt, nt, kt, phys_k0, acc_en=1)
    t_tma_ld = estimate_t_tma_ld(a_bytes + b_bytes, axi_bytes_per_cyc)
    t_tma_ld_b_only = estimate_t_tma_ld(b_bytes, axi_bytes_per_cyc)
    t_tma_ld_a_only = estimate_t_tma_ld(a_bytes, axi_bytes_per_cyc)
    t_ppu = estimate_t_ppu(mt, nt, bias_en=bias_en)
    t_tma_st = estimate_t_tma_st(mt * M0 * nt * N0, axi_bytes_per_cyc)

    eff_loop_order = loop_order if (k_chunks == 1 and loop_order in ("MN", "NM")) else "MN"
    eff_inter_tile_pp = bool(inter_tile_pp and (m_chunks * n_chunks >= 2))

    # Total DDR read bytes under stationary L1 reuse
    if k_chunks == 1:
        if eff_loop_order == "NM":
            ddr_read_bytes = (
                n_chunks * b_bytes
                + m_chunks * n_chunks * a_bytes
                + n_chunks * aux_fixed_bytes
                + m_chunks * n_chunks * res_bytes
            )
        else:
            ddr_read_bytes = (
                m_chunks * a_bytes
                + m_chunks * n_chunks * b_bytes
                + m_chunks * n_chunks * (aux_fixed_bytes + res_bytes)
            )
    else:
        ddr_read_bytes = m_chunks * n_chunks * (k_chunks * (a_bytes + b_bytes) + aux_fixed_bytes + res_bytes)

    # L1 peak lines & active inter-tile ping-pong eligibility per Bank Group
    out_pp = eff_inter_tile_pp and (2 * out_lines <= bg_lines)
    if not eff_inter_tile_pp:
        l1_peak = demand.l1_total_lines
        stream_pp = False
        aux_pp = False
    else:
        eff_out_lines = 2 * out_lines if out_pp else out_lines
        if k_chunks == 1:
            if eff_loop_order == "NM":
                stream_pp = 2 * a_lines <= bg_lines
                eff_a_lines = 2 * a_lines if stream_pp else a_lines
                eff_b_lines = b_lines
                res_pp = res_add_en and (fixed_aux_lines + 2 * res_lines <= bg_lines)
                aux_pp = (not res_add_en) or res_pp
                eff_aux_lines = fixed_aux_lines + ((2 * res_lines if res_pp else res_lines) if res_add_en else 0)
            else:
                stream_pp = 2 * b_lines <= bg_lines
                eff_a_lines = a_lines
                eff_b_lines = 2 * b_lines if stream_pp else b_lines
                aux_pp = (aux_lines == 0) or (2 * aux_lines <= bg_lines)
                eff_aux_lines = 2 * aux_lines if (aux_lines > 0 and 2 * aux_lines <= bg_lines) else aux_lines
        else:
            stream_pp = True
            eff_a_lines = demand.l1_buffers["a"].effective_lines
            eff_b_lines = demand.l1_buffers["b"].effective_lines
            aux_pp = (aux_lines == 0) or (2 * aux_lines <= bg_lines)
            eff_aux_lines = 2 * aux_lines if (aux_lines > 0 and 2 * aux_lines <= bg_lines) else aux_lines
        l1_peak = eff_a_lines + eff_b_lines + eff_out_lines + eff_aux_lines

    l1_util_ratio = min(1.0, l1_peak / max(1, l1_max_lines))

    # Total execution cycle estimation from shared hw_cost_primitives
    if not eff_inter_tile_pp:
        if k_chunks == 1:
            t_first = t_tma_ld + t_mxu_first + t_ppu + t_tma_st
            if eff_loop_order == "NM":
                t_reuse = t_tma_ld_a_only + t_mxu_first + t_ppu + t_tma_st
                total_cycles = n_chunks * (t_first + (m_chunks - 1) * t_reuse)
            else:
                t_reuse = t_tma_ld_b_only + t_mxu_first + t_ppu + t_tma_st
                total_cycles = m_chunks * (t_first + (n_chunks - 1) * t_reuse)
        else:
            t_tile = (
                t_tma_ld
                + max(t_tma_ld, t_mxu_first)
                + (k_chunks - 2) * max(t_tma_ld, t_mxu_acc)
                + t_mxu_acc
                + t_ppu
                + t_tma_st
            )
            total_cycles = m_chunks * n_chunks * t_tile
    else:
        if k_chunks == 1:
            if eff_loop_order == "NM":
                outer_chunks, inner_chunks = n_chunks, m_chunks
                t_ld_stream = t_tma_ld_a_only
                t_aux_step = estimate_t_tma_ld(res_bytes, axi_bytes_per_cyc) if res_add_en else 0
            else:
                outer_chunks, inner_chunks = m_chunks, n_chunks
                t_ld_stream = t_tma_ld_b_only
                n_aux_cmds = (1 if bias_en else 0) + (2 if per_channel else 0) + (1 if res_add_en else 0)
                t_aux_step = (
                    ceil_div(aux_fixed_bytes + res_bytes, axi_bytes_per_cyc) + AXI_STARTUP_CYC * n_aux_cmds
                    if n_aux_cmds > 0
                    else 0
                )
            t_ld_step = t_ld_stream + t_aux_step
            ii_ld_mxu = max(t_ld_step, t_mxu_first) if stream_pp else (t_ld_step + t_mxu_first)
            ii_ppu_st = max(t_ppu, t_tma_st) if out_pp else (t_ppu + t_tma_st)
            ii_aux = t_ppu if aux_pp else (t_ppu + t_aux_step)
            ii_inner = max(ii_ld_mxu, ii_ppu_st, ii_aux) + TILE_CTRL_OVERHEAD_CYC
            t_outer_body = t_tma_ld + t_mxu_first + TILE_CTRL_OVERHEAD_CYC + (inner_chunks - 1) * ii_inner
            t_drain = t_ppu + t_tma_st
            total_cycles = (outer_chunks * t_outer_body + t_drain) if out_pp else outer_chunks * (t_outer_body + t_drain)
        else:
            n_aux_cmds = (1 if bias_en else 0) + (2 if per_channel else 0) + (1 if res_add_en else 0)
            t_aux_step = (
                ceil_div(aux_fixed_bytes + res_bytes, axi_bytes_per_cyc) + AXI_STARTUP_CYC * n_aux_cmds
                if n_aux_cmds > 0
                else 0
            )
            t_kloop = (
                t_tma_ld
                + max(t_tma_ld, t_mxu_first)
                + (k_chunks - 2) * max(t_tma_ld, t_mxu_acc)
                + t_mxu_acc
            )
            ii_ppu_st = max(t_ppu, t_tma_st) if out_pp else (t_ppu + t_tma_st)
            ii_aux = t_ppu if aux_pp else (t_ppu + t_aux_step)
            ii_k = max(t_kloop, ii_ppu_st, ii_aux) + TILE_CTRL_OVERHEAD_CYC
            total_cycles = m_chunks * n_chunks * ii_k + t_ppu + t_tma_st

    cost_source = "analytical"
    total_macs = m_total * n_total * k_total
    est_mfu = min(1.0, total_macs / max(1, total_cycles * macs))
    if cost_cache is not None and tactic_id:
        shape_key = f"{m_total}x{k_total}x{n_total}"
        resolved_cyc, cost_source = cost_cache.resolve_cycles(sku_name, resolved_op_kind, tactic_id, shape_key, total_cycles)
        if cost_source == "ca_cache":
            total_cycles = resolved_cyc
            hit = cost_cache.get(sku_name, resolved_op_kind, tactic_id, shape_key)
            if hit is not None and hit.est_mfu > 0.0:
                est_mfu = hit.est_mfu

    return TileCost(
        t_tma_ld=t_tma_ld,
        t_mxu_first=t_mxu_first,
        t_mxu_acc=t_mxu_acc,
        t_ppu=t_ppu,
        t_tma_st=t_tma_st,
        total_cycles=total_cycles,
        l1_peak_lines=l1_peak,
        est_mfu=est_mfu,
        t_tma_ld_b_only=t_tma_ld_b_only,
        t_tma_ld_a_only=t_tma_ld_a_only,
        loop_order=eff_loop_order,
        inter_tile_pp=eff_inter_tile_pp,
        ddr_read_bytes=ddr_read_bytes,
        l1_util_ratio=l1_util_ratio,
        cost_source=cost_source,
        tactic_id=tactic_id,
    )


__all__ = [
    "AXI_STARTUP_CYC",
    "K0",
    "L1_LINE_BYTES",
    "M0",
    "MXU_PIPE_DRAIN_CYC",
    "N0",
    "TILE_CTRL_OVERHEAD_CYC",
    "TileCost",
    "ceil_div",
    "estimate_gemm_tile_cost",
    "estimate_t_mxu",
    "estimate_t_ppu",
    "estimate_t_tma_ld",
    "estimate_t_tma_st",
    "estimate_t_vec",
    "evaluate_op_tactics",
    "next_pow2",
    "pp_span",
    "tile_cost_from_proposal",
]
