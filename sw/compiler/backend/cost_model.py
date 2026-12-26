"""3.2b Contract-Driven 5-Pipe Cost Model (delegates to hw_cost_primitives, 3.1 OpFamily & TacticCostCache v1.0).

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §3.2.2, §3.2.4, §3.3
Contracts: sw/common/hw_cost_primitives.py, sw/common/shape_key.py, sw/kernels/base.py, sw/kernels/tactic_cost_cache.py, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from sw.common.hw_cost_primitives import (
    AXI_STARTUP_CYC,
    K0,
    L1_LINE_BYTES,
    M0,
    MXU_PIPE_DRAIN_CYC,
    N0,
    TILE_CTRL_OVERHEAD_CYC,
    ceil_div,
    estimate_ii_aux,
    estimate_t_aux_fix,
    estimate_t_mxu,
    estimate_t_ppu,
    estimate_t_tma_ld,
    estimate_t_tma_st,
    estimate_t_vec,
    next_pow2,
    pp_span,
)
from sw.common.shape_key import canonical_op_kind, canonical_shape_key
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.kernels.base import TacticEnv, TacticProposal
from sw.kernels.registry import KERNEL_REGISTRY, TACTIC_REGISTRY, get_op_family, query_op_tactics
from sw.kernels.tactic_cost_cache import (
    CACHE_SCHEMA_VERSION,
    TacticCostCache,
    get_default_isa_sha256,
    get_default_sku_sha256,
)

CostCacheInput = Union[TacticCostCache, str, Path]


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


def _record_cache_warning(
    warnings_out: Optional[List[str]],
    msg: str,
    *,
    emit_stderr: bool = False,
) -> None:
    if warnings_out is not None and msg not in warnings_out:
        warnings_out.append(msg)
    if emit_stderr:
        print(msg, file=sys.stderr)


def build_canonical_shape_key(op_kind: str, env: TacticEnv) -> str:
    """Build repository-SSOT canonical_shape_key for `op_kind` from `TacticEnv` (§3.2.4)."""
    canon_op = canonical_op_kind(op_kind)
    attrs = env.op_attrs or {}
    params: Dict[str, Any] = {
        "act_dtype": env.act_dtype,
        "wgt_dtype": env.wgt_dtype,
        "out_dtype": env.out_dtype,
        "dtype": env.act_dtype,
    }
    if "a" in env.tensor_shapes:
        a_spec = env.tensor_shapes["a"]
        if a_spec.is_nhwc_4d:
            n, h, w, c = a_spec.nhwc_dims
            params.update({"N": n, "H": h, "W": w, "C": c, "nhwc": (n, h, w, c)})
        elif a_spec.rank in (2, 4):
            params["shape"] = a_spec.shape
    if "out" in env.tensor_shapes:
        o_spec = env.tensor_shapes["out"]
        if o_spec.is_nhwc_4d:
            _, oh, ow, oc = o_spec.nhwc_dims
            params.setdefault("OH", oh)
            params.setdefault("OW", ow)
            params.setdefault("OC", oc)

    if canon_op == "gemm_int8":
        params.update({"M": env.m_total, "K": env.k_total, "N": env.n_total})
    elif canon_op == "conv2d_int8":
        for k in ("N", "H", "W", "C", "KH", "KW", "OC", "SH", "SW", "PT", "PB", "PL", "PR", "DH", "DW",
                  "kernel_hw", "strides", "pads", "dilations", "in_h", "in_w", "in_c", "out_c"):
            if k in attrs and attrs[k] is not None:
                params[k] = attrs[k]
        if "OC" not in params and "out_c" not in params and env.n_total > 0:
            params["OC"] = env.n_total
    elif canon_op == "dwconv_int8":
        for k in ("N", "H", "W", "C", "KH", "KW", "SH", "SW", "PT", "PB", "PL", "PR", "DH", "DW",
                  "kernel_hw", "strides", "pads", "dilations", "groups"):
            if k in attrs and attrs[k] is not None:
                params[k] = attrs[k]
    elif canon_op == "maxpool2d_int8":
        for k in ("N", "H", "W", "C", "KH", "KW", "SH", "SW", "PT", "PB", "PL", "PR",
                  "kernel_hw", "strides", "pads"):
            if k in attrs and attrs[k] is not None:
                params[k] = attrs[k]
    elif canon_op == "resize_int8":
        for k in ("N", "H", "W", "C", "OH", "OW", "out_h", "out_w", "mode", "coord_mode", "align_corners"):
            if k in attrs and attrs[k] is not None:
                params[k] = attrs[k]
    elif canon_op == "silu_lut_int8":
        params["func_id"] = str(attrs.get("func_id", "silu"))
        if "shape" not in params and "nhwc" not in params:
            params.update({"M": env.m_total, "C": env.n_total})
    elif canon_op == "concat_int8":
        for k in ("N", "H", "W", "channels", "axis"):
            if k in attrs and attrs[k] is not None:
                params[k] = attrs[k]
        if "channels" not in params and "in_0" in env.tensor_shapes:
            in_chs: List[int] = []
            idx = 0
            while f"in_{idx}" in env.tensor_shapes:
                sp = env.tensor_shapes[f"in_{idx}"]
                in_chs.append(sp.nhwc_dims[3] if sp.is_nhwc_4d else sp.shape[-1])
                idx += 1
            if len(in_chs) >= 2:
                params["channels"] = tuple(in_chs)
            if "in_0" in env.tensor_shapes and env.tensor_shapes["in_0"].is_nhwc_4d:
                n0, h0, w0, _ = env.tensor_shapes["in_0"].nhwc_dims
                params.setdefault("N", n0)
                params.setdefault("H", h0)
                params.setdefault("W", w0)
    elif canon_op in ("bias_add_int8", "relu_int8", "residual_add_int8"):
        if "shape" not in params and "nhwc" not in params:
            params.update({"M": env.m_total, "N": env.n_total})

    try:
        return canonical_shape_key(canon_op, params)
    except ValueError:
        return env.shape_key


def resolve_cost_cache(
    cost_cache: Optional[CostCacheInput],
    *,
    sku_name: str,
    sku_sha256: str = "",
    isa_sha256: str = "",
    ca_preset: str = "asic",
    warnings_out: Optional[List[str]] = None,
    summary_out: Optional[Dict[str, Any]] = None,
    emit_stderr: bool = False,
) -> Optional[TacticCostCache]:
    """Load/validate a Level-2 TacticCostCache v1.0 with graceful Level-1 fallback & warning aggregation (§3.2.4)."""
    eff_sku_sha = sku_sha256 if sku_sha256 else get_default_sku_sha256()
    eff_isa_sha = isa_sha256 if isa_sha256 else get_default_isa_sha256()
    eff_preset = ca_preset or "asic"

    if summary_out is not None:
        summary_out.setdefault("sku_sha256", eff_sku_sha)
        summary_out.setdefault("isa_sha256", eff_isa_sha)
        summary_out.setdefault("ca_preset", eff_preset)
        summary_out.setdefault("stale_hash_count", 0)
        summary_out.setdefault("warnings", [])

    if cost_cache is None:
        return None

    target_warnings = summary_out["warnings"] if summary_out is not None else warnings_out

    if isinstance(cost_cache, (str, Path)):
        loaded = TacticCostCache.load(
            cost_cache,
            sku_name=sku_name,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
            ca_preset=eff_preset,
            emit_stderr_warnings=False,
        )
        for w in loaded.load_warnings:
            _record_cache_warning(target_warnings, w, emit_stderr=emit_stderr)
            if warnings_out is not None and warnings_out is not target_warnings:
                _record_cache_warning(warnings_out, w, emit_stderr=False)
        stale_cnt = int(loaded.stale_hash_count)
        if summary_out is not None:
            summary_out["stale_hash_count"] = max(int(summary_out.get("stale_hash_count", 0)), stale_cnt)
        if stale_cnt > 0:
            stale_msg = f"CACHE_ENTRY_STALE_HASH(count={stale_cnt})"
            _record_cache_warning(target_warnings, stale_msg, emit_stderr=False)
            if warnings_out is not None and warnings_out is not target_warnings:
                _record_cache_warning(warnings_out, stale_msg, emit_stderr=False)
        return loaded

    # Gate 1: Schema version check on in-memory cache object
    schema_ver = getattr(cost_cache, "schema_version", CACHE_SCHEMA_VERSION)
    if schema_ver != CACHE_SCHEMA_VERSION:
        msg = (
            f"[CACHE_SCHEMA_MISMATCH] cost_cache schema_version={schema_ver!r} "
            f"!= {CACHE_SCHEMA_VERSION!r}; falling back to Level-1 analytical"
        )
        _record_cache_warning(target_warnings, msg, emit_stderr=emit_stderr)
        if warnings_out is not None and warnings_out is not target_warnings:
            _record_cache_warning(warnings_out, msg, emit_stderr=False)
        return None

    for w in getattr(cost_cache, "load_warnings", ()):
        _record_cache_warning(target_warnings, str(w), emit_stderr=False)
        if warnings_out is not None and warnings_out is not target_warnings:
            _record_cache_warning(warnings_out, str(w), emit_stderr=False)

    stale_cnt = int(getattr(cost_cache, "stale_hash_count", 0))
    if stale_cnt == 0 and hasattr(cost_cache, "count_stale_entries"):
        try:
            stale_cnt = int(
                cost_cache.count_stale_entries(
                    sku_name=sku_name,
                    sku_sha256=eff_sku_sha,
                    isa_sha256=eff_isa_sha,
                    ca_preset=eff_preset,
                )
            )
        except Exception:
            stale_cnt = 0
    if summary_out is not None:
        summary_out["stale_hash_count"] = max(int(summary_out.get("stale_hash_count", 0)), stale_cnt)
    if stale_cnt > 0:
        stale_msg = f"CACHE_ENTRY_STALE_HASH(count={stale_cnt})"
        _record_cache_warning(target_warnings, stale_msg, emit_stderr=False)
        if warnings_out is not None and warnings_out is not target_warnings:
            _record_cache_warning(warnings_out, stale_msg, emit_stderr=False)
    return cost_cache


def _validate_cache_hit(
    hit: Any,
    *,
    sku_name: str,
    sku_sha256: str,
    isa_sha256: str,
    ca_preset: str,
    canon_op: str,
    shape_key: str,
    tactic_id: str,
) -> Tuple[bool, str]:
    """Enforce Gates 2 & 3 on a Level-2 TacticCostCache hit (§3.2.4)."""
    # Gate 2: Exact 7-tuple environment fingerprint equality
    hit_sku = getattr(hit, "sku_name", None)
    hit_sku_sha = getattr(hit, "sku_sha256", None)
    hit_isa_sha = getattr(hit, "isa_sha256", None)
    hit_preset = getattr(hit, "ca_preset", None)
    hit_op_raw = getattr(hit, "op_kind", None)
    hit_skey = getattr(hit, "shape_key", None)
    hit_tid = getattr(hit, "tactic_id", None)
    try:
        hit_op = canonical_op_kind(hit_op_raw) if isinstance(hit_op_raw, str) else None
    except ValueError:
        hit_op = None
    if (
        hit_sku != sku_name
        or hit_sku_sha != sku_sha256
        or hit_isa_sha != isa_sha256
        or hit_preset != ca_preset
        or hit_op != canon_op
        or hit_skey != shape_key
        or hit_tid != tactic_id
    ):
        return (
            False,
            f"[CACHE_ENV_MISMATCH] 7-tuple mismatch for ({canon_op}, {shape_key}, {tactic_id}); falling back to analytical",
        )

    # Gate 3: Strong-type poison defense & admission integrity
    ca_cyc = getattr(hit, "ca_cycles", None)
    if type(ca_cyc) is not int or ca_cyc <= 0:
        return (
            False,
            f"[CACHE_POISON_CYCLES] Rejected poisoned ca_cycles={ca_cyc!r} ({type(ca_cyc).__name__}) "
            f"for ({canon_op}, {shape_key}, {tactic_id}); falling back to analytical",
        )
    if getattr(hit, "tail_sentinel_0xde_ok", None) is not True:
        return (
            False,
            f"[CACHE_POISON_SENTINEL] Rejected tail_sentinel_0xde_ok={getattr(hit, 'tail_sentinel_0xde_ok', None)!r} "
            f"for ({canon_op}, {shape_key}, {tactic_id}); falling back to analytical",
        )
    vb = getattr(hit, "verified_backends", None)
    if (
        isinstance(vb, str)
        or not isinstance(vb, Sequence)
        or len(vb) == 0
        or not all(isinstance(b, str) and bool(b.strip()) for b in vb)
    ):
        return (
            False,
            f"[CACHE_POISON_BACKENDS] Rejected invalid verified_backends={vb!r} "
            f"for ({canon_op}, {shape_key}, {tactic_id}); falling back to analytical",
        )
    return True, ""


def _query_cache_7tuple(
    cache: Any,
    *,
    sku_name: str,
    sku_sha256: str,
    isa_sha256: str,
    ca_preset: str,
    canon_op: str,
    shape_key: str,
    tactic_id: str,
) -> Any:
    try:
        return cache.get(
            sku_name,
            canon_op,
            tactic_id,
            shape_key,
            sku_sha256=sku_sha256,
            isa_sha256=isa_sha256,
            ca_preset=ca_preset,
        )
    except TypeError:
        return cache.get(sku_name, canon_op, tactic_id, shape_key)


def evaluate_op_tactics(
    op_kind: str,
    env: TacticEnv,
    cost_cache: Optional[CostCacheInput] = None,
    *,
    filter_by_budget: bool = False,
    warnings_out: Optional[List[str]] = None,
    cost_cache_summary: Optional[Dict[str, Any]] = None,
    emit_stderr: bool = False,
) -> List[TacticProposal]:
    """Query 3.1 OpFamily Tier-1/Tier-2 proposals with 5-gate Level-2 --cost-cache override (§3.2.4)."""
    canon_op = canonical_op_kind(op_kind)
    eff_sku_sha = env.sku_sha256 if env.sku_sha256 else get_default_sku_sha256()
    eff_isa_sha = env.isa_sha256 if env.isa_sha256 else get_default_isa_sha256()
    eff_preset = env.ca_preset or "asic"
    raw_cache = cost_cache if cost_cache is not None else env.cost_cache

    target_warnings = (
        cost_cache_summary.setdefault("warnings", [])
        if cost_cache_summary is not None
        else warnings_out
    )

    def _warn(msg: str) -> None:
        _record_cache_warning(target_warnings, msg, emit_stderr=emit_stderr)
        if warnings_out is not None and warnings_out is not target_warnings:
            _record_cache_warning(warnings_out, msg, emit_stderr=False)

    cache_obj = resolve_cost_cache(
        raw_cache,
        sku_name=env.sku_name,
        sku_sha256=eff_sku_sha,
        isa_sha256=eff_isa_sha,
        ca_preset=eff_preset,
        warnings_out=warnings_out,
        summary_out=cost_cache_summary,
        emit_stderr=emit_stderr,
    )

    # Always obtain clean analytical proposals first so all 5 cache gates & budget rejections run uniformly
    env_clean = replace(
        env,
        cost_cache=None,
        sku_sha256=eff_sku_sha,
        isa_sha256=eff_isa_sha,
        ca_preset=eff_preset,
    )
    raw_proposals = query_op_tactics(op_kind, env_clean, cost_cache=None, filter_by_budget=False)
    skey = build_canonical_shape_key(canon_op, env_clean)
    registered_tactics = set(TACTIC_REGISTRY.list_tactics(canon_op))
    pinned_roles = tuple(env_clean.pinned_inputs.keys())

    # Gate 4a: Detect & warn on cached entries referencing unregistered tactic_ids for this (op, shape)
    if cache_obj is not None and registered_tactics and hasattr(cache_obj, "entries"):
        try:
            entries_map = cache_obj.entries
            if isinstance(entries_map, dict):
                for rec in sorted(entries_map.values(), key=lambda r: str(getattr(r, "tactic_id", ""))):
                    if (
                        getattr(rec, "sku_name", None) == env_clean.sku_name
                        and getattr(rec, "sku_sha256", None) == eff_sku_sha
                        and getattr(rec, "isa_sha256", None) == eff_isa_sha
                        and getattr(rec, "ca_preset", None) == eff_preset
                        and canonical_op_kind(getattr(rec, "op_kind", "")) == canon_op
                        and getattr(rec, "shape_key", None) == skey
                        and getattr(rec, "tactic_id", "") not in registered_tactics
                    ):
                        _warn(
                            f"[CACHE_UNREGISTERED_TACTIC] Cached tactic_id={rec.tactic_id!r} not registered "
                            f"for ({canon_op}, {skey}); skipped"
                        )
        except Exception:
            pass

    final_proposals: List[TacticProposal] = []
    for prop in raw_proposals:
        budget_ok = True
        if env_clean.budget is not None:
            budget_ok = prop.resources.fits_budget(env_clean.budget, pinned_roles=pinned_roles)

        if not budget_ok:
            if filter_by_budget:
                if cache_obj is not None:
                    skipped_hit = _query_cache_7tuple(
                        cache_obj,
                        sku_name=env_clean.sku_name,
                        sku_sha256=eff_sku_sha,
                        isa_sha256=eff_isa_sha,
                        ca_preset=eff_preset,
                        canon_op=canon_op,
                        shape_key=skey,
                        tactic_id=prop.tactic_id,
                    )
                    if skipped_hit is not None:
                        _warn(
                            f"[CACHE_BUDGET_REJECTED] Cached tactic ({canon_op}, {skey}, {prop.tactic_id}) "
                            f"exceeds current 6-dim TacticBudget/L1 Arena; skipped cleanly"
                        )
                continue

        # Gate 4b + Gates 2/3: Apply Level-2 ca_cache override only when registered, budget-legal, and poison-free
        if cache_obj is not None and budget_ok:
            is_reg = (not registered_tactics) or (prop.tactic_id in registered_tactics)
            if not is_reg:
                _warn(
                    f"[CACHE_UNREGISTERED_TACTIC] Proposal tactic_id={prop.tactic_id!r} not in TACTIC_REGISTRY; "
                    f"keeping analytical cost"
                )
            else:
                hit = _query_cache_7tuple(
                    cache_obj,
                    sku_name=env_clean.sku_name,
                    sku_sha256=eff_sku_sha,
                    isa_sha256=eff_isa_sha,
                    ca_preset=eff_preset,
                    canon_op=canon_op,
                    shape_key=skey,
                    tactic_id=prop.tactic_id,
                )
                if hit is not None:
                    valid_hit, err_msg = _validate_cache_hit(
                        hit,
                        sku_name=env_clean.sku_name,
                        sku_sha256=eff_sku_sha,
                        isa_sha256=eff_isa_sha,
                        ca_preset=eff_preset,
                        canon_op=canon_op,
                        shape_key=skey,
                        tactic_id=prop.tactic_id,
                    )
                    if valid_hit:
                        updated_pipe = replace(
                            prop.pipe_cycles,
                            total_cycles=hit.ca_cycles,
                            cost_source="ca_cache",
                        )
                        hit_mfu = getattr(hit, "est_mfu", 0.0)
                        updated_mfu = (
                            float(hit_mfu)
                            if (
                                not isinstance(hit_mfu, bool)
                                and isinstance(hit_mfu, (int, float))
                                and math.isfinite(float(hit_mfu))
                                and 0.0 < float(hit_mfu) <= 1.0
                            )
                            else prop.est_mfu
                        )
                        prop = replace(prop, pipe_cycles=updated_pipe, est_mfu=updated_mfu)
                    else:
                        _warn(err_msg)

        final_proposals.append(prop)

    # Gate 5: Bit-deterministic ordering strictly stripping timestamp_utc and source_plugin
    final_proposals.sort(
        key=lambda p: (
            p.pipe_cycles.total_cycles,
            p.ddr_read_bytes,
            -(p.m_tile * p.n_tile),
            -p.k_tile,
            0 if p.loop_order == "MN" else 1,
            p.tier,
            p.tactic_id,
        )
    )
    return final_proposals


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
    cost_cache: Optional[CostCacheInput] = None,
    sku_name: str = "GEN1_4T",
    tactic_id: str = "",
    op_kind: Optional[str] = None,
    ca_preset: str = "asic",
    sku_sha256: str = "",
    isa_sha256: str = "",
    warnings_out: Optional[List[str]] = None,
) -> TileCost:
    """Evaluate 5-pipe GEMM tile cost using 3.1 OpFamily.resources(), hw_cost_primitives & 5-gate TacticCostCache."""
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
    resolved_op_kind = canonical_op_kind(op_kind or _default_acc_op_kind())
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
    t_ppu = estimate_t_ppu(mt, nt, bias_en=bias_en, per_channel=per_channel)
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
        t_aux_step = estimate_ii_aux(
            mt,
            nt,
            k_chunks,
            axi_bytes_per_cyc,
            bias_en=bias_en,
            per_channel=per_channel,
            res_add_en=res_add_en,
            loop_order=eff_loop_order,
        )
        if k_chunks == 1:
            if eff_loop_order == "NM":
                outer_chunks, inner_chunks = n_chunks, m_chunks
                t_ld_stream = t_tma_ld_a_only
            else:
                outer_chunks, inner_chunks = m_chunks, n_chunks
                t_ld_stream = t_tma_ld_b_only
            t_ld_step = t_ld_stream + t_aux_step
            ii_ld_mxu = max(t_ld_step, t_mxu_first) if stream_pp else (t_ld_step + t_mxu_first)
            ii_ppu_st = max(t_ppu, t_tma_st) if out_pp else (t_ppu + t_tma_st)
            ii_aux = max(t_ppu, t_aux_step) if aux_pp else (t_ppu + t_aux_step)
            ii_inner = max(ii_ld_mxu, ii_ppu_st, ii_aux) + TILE_CTRL_OVERHEAD_CYC
            t_outer_body = t_tma_ld + t_mxu_first + TILE_CTRL_OVERHEAD_CYC + (inner_chunks - 1) * ii_inner
            t_drain = t_ppu + t_tma_st
            total_cycles = (outer_chunks * t_outer_body + t_drain) if out_pp else outer_chunks * (t_outer_body + t_drain)
        else:
            t_kloop = (
                t_tma_ld
                + max(t_tma_ld, t_mxu_first)
                + (k_chunks - 2) * max(t_tma_ld, t_mxu_acc)
                + t_mxu_acc
            )
            ii_ppu_st = max(t_ppu, t_tma_st) if out_pp else (t_ppu + t_tma_st)
            ii_aux = max(t_ppu, t_aux_step) if aux_pp else (t_ppu + t_aux_step)
            ii_k = max(t_kloop, ii_ppu_st, ii_aux) + TILE_CTRL_OVERHEAD_CYC
            total_cycles = m_chunks * n_chunks * ii_k + t_ppu + t_tma_st

    cost_source = "analytical"
    total_macs = m_total * n_total * k_total
    est_mfu = min(1.0, total_macs / max(1, total_cycles * macs))
    if cost_cache is not None and tactic_id:
        eff_sku_sha = sku_sha256 if sku_sha256 else get_default_sku_sha256()
        eff_isa_sha = isa_sha256 if isa_sha256 else get_default_isa_sha256()
        eff_preset = ca_preset or "asic"
        cache_obj = resolve_cost_cache(
            cost_cache,
            sku_name=sku_name,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
            ca_preset=eff_preset,
            warnings_out=warnings_out,
        )
        if cache_obj is not None:
            shape_key = canonical_shape_key(resolved_op_kind, {"M": m_total, "K": k_total, "N": n_total})
            hit = _query_cache_7tuple(
                cache_obj,
                sku_name=sku_name,
                sku_sha256=eff_sku_sha,
                isa_sha256=eff_isa_sha,
                ca_preset=eff_preset,
                canon_op=resolved_op_kind,
                shape_key=shape_key,
                tactic_id=tactic_id,
            )
            if hit is not None:
                ok, err_msg = _validate_cache_hit(
                    hit,
                    sku_name=sku_name,
                    sku_sha256=eff_sku_sha,
                    isa_sha256=eff_isa_sha,
                    ca_preset=eff_preset,
                    canon_op=resolved_op_kind,
                    shape_key=shape_key,
                    tactic_id=tactic_id,
                )
                if ok:
                    total_cycles = hit.ca_cycles
                    cost_source = "ca_cache"
                    hit_mfu = getattr(hit, "est_mfu", 0.0)
                    if (
                        not isinstance(hit_mfu, bool)
                        and isinstance(hit_mfu, (int, float))
                        and math.isfinite(float(hit_mfu))
                        and 0.0 < float(hit_mfu) <= 1.0
                    ):
                        est_mfu = float(hit_mfu)
                else:
                    _record_cache_warning(warnings_out, err_msg)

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
    "CostCacheInput",
    "K0",
    "L1_LINE_BYTES",
    "M0",
    "MXU_PIPE_DRAIN_CYC",
    "N0",
    "TILE_CTRL_OVERHEAD_CYC",
    "TileCost",
    "build_canonical_shape_key",
    "ceil_div",
    "estimate_gemm_tile_cost",
    "estimate_ii_aux",
    "estimate_t_aux_fix",
    "estimate_t_mxu",
    "estimate_t_ppu",
    "estimate_t_tma_ld",
    "estimate_t_tma_st",
    "estimate_t_vec",
    "evaluate_op_tactics",
    "next_pow2",
    "pp_span",
    "resolve_cost_cache",
    "tile_cost_from_proposal",
]
