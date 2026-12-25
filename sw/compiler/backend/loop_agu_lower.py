"""3.2b Declarative Loop/AGU Lowerer: role_specs/bind_roles-driven lowering, Multi-Tile Strip Cascading & Shared L1.

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §4.2, §6.2.4, §7.2.2, §7.2.3, §7.3
Contracts: sw/compiler/ir/op_contract.py, sw/kernels/registry.py, sw/kernels/base.py, sw/compiler/ir/schedule_ir.py
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import OpNode, Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import ENUMS
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.op_contract import ResourceDemand, TacticBudget, TensorRoleSpec
from sw.compiler.ir.schedule_ir import (
    AguSpec,
    BufferAlloc,
    L1Slice,
    LoopSpec,
    ScheduleIR,
    TensorBinding,
    TileSpec,
)
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.kernels.registry import get_op_family
from sw.kernels.tactic_cost_cache import TacticCostCache

from .cost_model import L1_LINE_BYTES
from .l1_allocator import L1ArenaAllocator, allocate_ddr_arena
from .tiler import TilePlan, plan_tiling
from .weight_packer import PackedWeightLayout, pack_weights_for_subgraph


def _resolve_ext_location(
    tensor_name: str,
    ddr_map: Dict[str, BufferAlloc],
    wgt_layout: PackedWeightLayout,
) -> Tuple[int, int]:
    if tensor_name in wgt_layout.offsets:
        return 0, wgt_layout.offsets[tensor_name]
    if tensor_name in ddr_map:
        ba = ddr_map[tensor_name]
        return ba.ext_base_id, ba.ext_offset_bytes
    raise CompilerError("E_SCH_L1_OOM", "scheduler", f"Unresolved DDR location for tensor {tensor_name!r}")


def _alloc_pair(alloc: L1ArenaAllocator, line_count: int, preferred_bg: int, double_slot: bool) -> List[L1Slice]:
    s0 = alloc.alloc_slice(line_count, preferred_bg=preferred_bg, is_ping_pong=False)
    if double_slot:
        s1 = alloc.alloc_slice(line_count, preferred_bg=preferred_bg, is_ping_pong=False)
        return [s0, s1]
    return [s0, s0]


_DEFAULT_ALLOC_PAIR = _alloc_pair


def _resolve_act_zp(node: OpNode, tensors: Dict[str, TensorDesc], x_name: str) -> int:
    """Resolve input activation zero-point (SW-ECO-03): attrs['act_zp'] -> input quant zp -> 0."""
    if "act_zp" in node.attrs:
        return int(node.attrs["act_zp"])
    x_td = tensors.get(x_name)
    if x_td is not None and x_td.quant is not None and x_td.quant.zero_point:
        return int(x_td.quant.zero_point[0])
    return 0


def _resolve_relu_zp(node: OpNode, tensors: Dict[str, TensorDesc], out_name: str) -> int:
    """Resolve output saturation zero-point (SW-ECO-03), strictly orthogonal to act_zp."""
    out_td = tensors.get(out_name)
    if out_td is not None and out_td.quant is not None and out_td.quant.zero_point:
        return int(out_td.quant.zero_point[0])
    if "relu_zp" in node.attrs:
        return int(node.attrs["relu_zp"])
    return 0


def _make_binding(
    name: str,
    l1_slice: L1Slice,
    *,
    already_loaded: bool,
    keep_in_l1: bool,
    ext_offsets: Dict[str, int],
) -> TensorBinding:
    in_l1_only = already_loaded or (name == "out" and keep_in_l1)
    return TensorBinding(
        name=name,
        loc="L1" if in_l1_only else "DDR",
        addr=l1_slice.base_line if in_l1_only else ext_offsets.get(name, 0),
        already_loaded=already_loaded,
        keep_in_l1=keep_in_l1,
        bank_group=l1_slice.bank_group,
    )


def _bind_node_role_tensors(node: OpNode, plan: TilePlan) -> Tuple[Dict[str, TensorRoleSpec], Dict[str, str]]:
    """Use 3.1 OpFamily.get_trait().role_specs & bind_roles() to bind semantic roles declaratively."""
    family = get_op_family(plan.op_kind)
    trait = family.get_trait(node.attrs)
    role_specs: Dict[str, TensorRoleSpec] = {rs.role: rs for rs in trait.role_specs}
    role_tensors = family.bind_roles(node.inputs, node.outputs, node.attrs)

    # Resolve attribute-bound per-channel quant tensors (scale/zp) when present in attrs
    if int(node.attrs.get("quant_gran", 0)) == 1:
        if "scale" not in role_tensors and "quant_scale_tensor" in node.attrs:
            role_tensors["scale"] = str(node.attrs["quant_scale_tensor"])
        if "zp" not in role_tensors and "quant_zp_tensor" in node.attrs:
            role_tensors["zp"] = str(node.attrs["quant_zp_tensor"])
    return role_specs, role_tensors


def _compute_double_slot_roles(
    demand: ResourceDemand,
    plan: TilePlan,
    eff_order: str,
    bg_lines: int,
    *,
    is_multi_out: bool,
    pinned_roles: Dict[str, L1Slice],
    res_en: bool = False,
    rem_budget: Optional[TacticBudget] = None,
) -> List[str]:
    """Determine roles eligible for inter-tile double-slot ping-pong (with OPT-I2-06 / L1-XBG check)."""
    if not is_multi_out or not demand.uses_acc:
        return []
    ds_roles: List[str] = []
    a_lines = demand.l1_buffers["a"].lines if "a" in demand.l1_buffers else 0
    b_lines = demand.l1_buffers["b"].lines if "b" in demand.l1_buffers else 0
    out_lines = demand.l1_buffers["out"].lines if "out" in demand.l1_buffers else 0
    fixed_aux_lines = sum(
        demand.l1_buffers[r].lines for r in ("bias", "scale", "zp") if r in demand.l1_buffers
    )
    res_lines = demand.l1_buffers["res"].lines if "res" in demand.l1_buffers else 0
    total_aux_lines = fixed_aux_lines + res_lines
    rem_bg3 = rem_budget.avail_l1_bg_lines[3] if rem_budget is not None else bg_lines

    if plan.k_chunks == 1:
        if eff_order == "NM":
            if "a" not in pinned_roles and a_lines > 0 and 2 * a_lines <= bg_lines:
                ds_roles.append("a")
        else:
            if "b" not in pinned_roles and b_lines > 0:
                same_bg_ok = 2 * b_lines <= bg_lines
                aux_need = 2 * fixed_aux_lines if (2 * fixed_aux_lines <= bg_lines) else fixed_aux_lines
                xbg_bg3_ok = (not res_en) and (b_lines <= bg_lines) and (b_lines + aux_need <= rem_bg3)
                if same_bg_ok or xbg_bg3_ok:
                    ds_roles.append("b")
    if out_lines > 0 and 2 * out_lines <= bg_lines:
        ds_roles.append("out")
    if plan.k_chunks == 1 and eff_order == "NM":
        if res_lines > 0 and (fixed_aux_lines + 2 * res_lines <= bg_lines):
            ds_roles.append("res")
    else:
        if total_aux_lines > 0 and (2 * total_aux_lines <= bg_lines):
            for aux_r in ("bias", "scale", "zp", "res"):
                if aux_r in demand.l1_buffers:
                    ds_roles.append(aux_r)
    return ds_roles


def _compute_xbg_double_slot_bgs(
    demand: ResourceDemand,
    plan: TilePlan,
    eff_order: str,
    res_en: bool,
    ds_roles: Sequence[str],
    pinned_roles: Dict[str, L1Slice],
    l1_alloc: L1ArenaAllocator,
    rem_budget: TacticBudget,
) -> Dict[str, int]:
    """OPT-I2-06 / L1-XBG: map B_slot1 to light-load BG3 on k_chunks==1 MN layers without residual.

    Falls back gracefully to same-BG1 allocation when BG3 lacks contiguous headroom for B_slot1 + Aux.
    """
    if _alloc_pair is not _DEFAULT_ALLOC_PAIR:
        return {}
    if not demand.uses_acc or plan.k_chunks != 1 or eff_order != "MN" or res_en:
        return {}
    if "b" not in ds_roles or "b" in pinned_roles or "b" not in demand.l1_buffers:
        return {}
    b_lines = demand.l1_buffers["b"].lines
    ds_set = set(ds_roles)
    aux_bg3_lines = sum(
        (2 * demand.l1_buffers[r].lines if r in ds_set else demand.l1_buffers[r].lines)
        for r in ("bias", "scale", "zp")
        if r in demand.l1_buffers and r not in pinned_roles
    )
    if (b_lines + aux_bg3_lines) <= rem_budget.avail_l1_bg_lines[3] and l1_alloc.can_fit_in_bg(
        b_lines, 3, align=4
    ):
        return {"b": 3}
    return {}


def _reconcile_xbg_double_slot_roles(
    demand: ResourceDemand,
    bg_lines: int,
    ds_roles: Sequence[str],
    double_slot_pong_bgs: Dict[str, int],
) -> List[str]:
    """Degrade B to single-slot if it requires cross-BG3 offload (2*b_lines > bg_lines) and XBG failed."""
    if (
        "b" in ds_roles
        and "b" not in double_slot_pong_bgs
        and "b" in demand.l1_buffers
        and 2 * demand.l1_buffers["b"].lines > bg_lines
    ):
        return [r for r in ds_roles if r != "b"]
    return list(ds_roles)


def _emit_tile_for_node(
    *,
    node_idx: int,
    node: OpNode,
    plan: TilePlan,
    tensors: Dict[str, TensorDesc],
    ddr_map: Dict[str, BufferAlloc],
    wgt_layout: PackedWeightLayout,
    role_specs: Dict[str, TensorRoleSpec],
    role_tensors: Dict[str, str],
    demand: ResourceDemand,
    tile_l1_bufs: Dict[str, L1Slice],
    m_idx: int,
    n_idx: int,
    tile_slot: int,
    eff_order: str,
    global_tile_idx: int,
    l1_kb: int,
    l1_max_lines: int,
    force_a_in_l1: bool,
    keep_a_in_l1: bool,
    keep_out_in_l1: bool,
    strip_mode: bool,
) -> Tuple[TileSpec, Optional[LoopSpec], Optional[AguSpec]]:
    """Declaratively assemble one TileSpec + TensorBindings from role_specs, bind_roles & ResourceDemand."""
    family = get_op_family(plan.op_kind)
    layout_spec = family.layout_dtype()
    bias_en = bool(node.attrs.get("bias_en", False))
    res_en = bool(node.attrs.get("res_add_en", False))
    gran = int(node.attrs.get("quant_gran", 0))
    x_name = role_tensors.get("a", node.inputs[0])
    out_name = role_tensors.get("out", node.outputs[0])
    act_zp = _resolve_act_zp(node, tensors, x_name)
    relu_zp = _resolve_relu_zp(node, tensors, out_name)

    m_off = m_idx * plan.m_tile
    m_valid = min(plan.m_tile, plan.m_total - m_off)
    n_off = n_idx * plan.n_tile
    n_valid = min(plan.n_tile, plan.n_total - n_off)
    k_last_valid = plan.k_total - (plan.k_chunks - 1) * plan.k_tile if plan.k_total > 0 else 1

    # Query per-tile demand for exact dynamic AGU slot count (e.g., BiasAdd m_valid==1 vs >1)
    tile_demand = family.resources(
        plan.m_tile,
        plan.k_tile,
        plan.n_tile,
        k_chunks=plan.k_chunks,
        bias_en=bias_en,
        res_add_en=res_en,
        per_channel=(gran == 1),
        double_buf=(plan.k_chunks >= 2),
        m_valid=m_valid,
        n_valid=n_valid,
        act_zp=act_zp,
        relu_zp=relu_zp,
    )
    agu_slots = tuple(range(tile_demand.agu_slots))

    # Determine per-role residency reuse flags
    if not strip_mode and demand.uses_acc and plan.k_chunks == 1 and eff_order == "NM":
        reuse_a = force_a_in_l1
        reuse_b = m_idx > 0
        reuse_bias = bias_en and (m_idx > 0)
        reuse_quant = (gran == 1) and (m_idx > 0)
    elif not strip_mode and demand.uses_acc:
        reuse_a = force_a_in_l1 or (plan.k_chunks == 1 and n_idx > 0)
        reuse_b = False
        reuse_bias = False
        reuse_quant = False
    else:
        reuse_a = force_a_in_l1
        reuse_b = False
        reuse_bias = False
        reuse_quant = False

    keep_b_aux = bool(not strip_mode and demand.uses_acc and plan.k_chunks == 1 and eff_order == "NM" and plan.m_chunks > 1)
    keep_a = bool(keep_a_in_l1 or (not strip_mode and demand.uses_acc and plan.k_chunks == 1 and eff_order == "MN" and plan.n_chunks > 1))

    reuse_map: Dict[str, bool] = {
        "a": reuse_a,
        "b": reuse_b,
        "bias": reuse_bias,
        "scale": reuse_quant,
        "zp": reuse_quant,
        "res": False,
        "out": False,
    }
    keep_map: Dict[str, bool] = {
        "a": keep_a,
        "b": keep_b_aux,
        "bias": keep_b_aux,
        "scale": keep_b_aux,
        "zp": keep_b_aux,
        "res": False,
        "out": keep_out_in_l1,
    }

    ext_base_ids: Dict[str, int] = {}
    ext_offsets: Dict[str, int] = {}
    ext_strides_b: Dict[str, int] = {}

    # Declarative DDR address resolution driven by role_specs + layout_spec
    for role in tile_l1_bufs:
        if role == "out":
            if not keep_out_in_l1:
                ob, oo = _resolve_ext_location(out_name, ddr_map, wgt_layout)
                ext_base_ids["out"] = ob
                ext_offsets["out"] = oo + m_off * plan.n_total + n_off
                ext_strides_b["out"] = plan.n_total
            continue

        if reuse_map.get(role, False):
            continue
        t_name = role_tensors.get(role)
        if not t_name:
            continue
        eb, eo = _resolve_ext_location(t_name, ddr_map, wgt_layout)
        ext_base_ids[role] = eb
        role_layout = layout_spec.input_layouts.get(role, "ND")

        if role == "b" and role_layout == "FRACTAL_6D":
            ext_offsets["b"] = eo + n_idx * wgt_layout.n_macro_step_bytes[t_name]
        elif role == "a":
            row_w = plan.k_total if layout_spec.has_weight_packer else plan.n_total
            ext_offsets["a"] = eo + m_off * row_w + (0 if layout_spec.has_weight_packer else n_off)
            ext_strides_b["a"] = row_w
        elif role == "bias":
            elem_b = 4 if tensors[t_name].dtype == "INT32" else 1
            ext_offsets["bias"] = eo + n_off * elem_b
        elif role in ("scale", "zp"):
            ext_offsets[role] = eo + n_off * 2
        elif role == "res":
            ext_offsets["res"] = eo + m_off * plan.n_total + n_off
            ext_strides_b["res"] = plan.n_total
        else:
            ext_offsets[role] = eo

    # Unified TensorBinding assembly driven by role_specs order (then any extra demand buffers)
    ordered_roles = [r for r in role_specs if r in tile_l1_bufs]
    for r in tile_l1_bufs:
        if r not in ordered_roles:
            ordered_roles.append(r)

    bindings: List[TensorBinding] = [
        _make_binding(
            role,
            tile_l1_bufs[role],
            already_loaded=reuse_map.get(role, False),
            keep_in_l1=keep_map.get(role, False),
            ext_offsets=ext_offsets,
        )
        for role in ordered_roles
    ]

    extra: Dict[str, Any] = {
        "node_idx": node_idx,
        "node_name": node.name,
        "out_tensor": out_name,
        "in_tensors": list(node.inputs),
        "uses_acc": demand.uses_acc,
        "tactic_id": plan.tactic_id,
        "cost_source": plan.cost_source,
        "sku_l1_kb": l1_kb,
        "m_valid": m_valid,
        "n_valid": n_valid,
        "k_last_valid": k_last_valid,
        "ext_offsets": ext_offsets,
        "ext_strides_b": ext_strides_b,
        "out_to_ddr": not keep_out_in_l1,
        "a_in_l1": reuse_a,
        "act_zp": act_zp,
    }

    if demand.uses_acc:
        act_str = str(node.attrs.get("act_type", "NONE"))
        act_id = ENUMS["act_type"][act_str]
        round_id = int(node.attrs.get("round_mode", ENUMS["round_mode"]["RNE"]))
        cmin_i16 = int(node.attrs.get("clamp_min_i16", -128))
        cmax_i16 = int(node.attrs.get("clamp_max_i16", 127))
        postop_cfg = {
            "res_add_en": int(res_en),
            "round_mode": round_id,
            "act_type": act_id,
            "clamp_max": cmax_i16,
            "clamp_min": cmin_i16,
        }
        if gran == 0:
            quant_cfg = {
                "scale_is_fp16": 0,
                "gran": 0,
                "shift_amt": int(node.attrs["quant_shift"]),
                "scale_or_l1": int(node.attrs["quant_scale_u16"]),
                "zp_or_l1": int(node.attrs["quant_zp_i16"]),
            }
        else:
            quant_cfg = {
                "scale_is_fp16": 0,
                "gran": 1,
                "shift_amt": int(node.attrs["quant_shift"]),
                "scale_or_l1": tile_l1_bufs["scale"].base_line,
                "zp_or_l1": tile_l1_bufs["zp"].base_line,
            }
        w_name = role_tensors.get("b", "")
        extra.update(
            {
                "k_step_ext_a_b": plan.k_tile,
                "k_step_ext_b_b": wgt_layout.k_step_bytes[w_name] if w_name in wgt_layout.k_step_bytes else 0,
                "quant_cfg": quant_cfg,
                "postop_cfg": postop_cfg,
                "act_zp": act_zp,
                "b_in_l1": reuse_b,
                "bias_in_l1": reuse_bias,
                "quant_l1_loaded": reuse_quant,
                "loop_order": eff_order,
                "tile_slot": tile_slot,
                "events": {
                    "tma_to_mxu": 0,
                    "mxu_to_tma": 1,
                    "mxu_to_ppu": 2,
                    "ppu_to_st": 3,
                    "tma_to_ppu": 4,
                },
            }
        )
    else:
        extra.update(
            {
                "relu_zp": relu_zp,
                "events": {"tma_to_vec": 5, "vec_to_st": 13},
            }
        )

    spec = TileSpec(
        op_kind=plan.op_kind,
        m_tile=plan.m_tile,
        n_tile=plan.n_tile,
        k_tile=plan.k_tile if demand.uses_acc else 1,
        k_chunks=plan.k_chunks if demand.uses_acc else 1,
        act_dtype="INT8",
        wgt_dtype="INT8",
        out_dtype="INT8",
        l1_bufs=tile_l1_bufs,
        acc_bank_id=(global_tile_idx & 1) if demand.uses_acc else 0,
        ext_base_ids=ext_base_ids,
        quant_slot=0,
        postop_slot=0,
        bias_en=bias_en if demand.uses_acc else False,
        res_add_en=res_en if demand.uses_acc else False,
        gemv_fold_en=False,
        agu_slots=agu_slots,
        extra=extra,
        tensor_bindings=tuple(bindings),
        act_zp=act_zp,
    )
    spec.validate(l1_max_lines=l1_max_lines)

    loop_spec: Optional[LoopSpec] = None
    agu_spec: Optional[AguSpec] = None
    if demand.uses_acc and demand.hw_loop_levels > 0:
        loop_spec = LoopSpec(level=0, count=plan.k_chunks - 2)
        agu_spec = AguSpec(
            slot=0,
            mode="L1",
            init_val=tile_l1_bufs["a"].base_line,
            pp_xor=tile_l1_bufs["a"].pp_xor,
        )
    return spec, loop_spec, agu_spec


def _group_execution_nodes(plans: Sequence[TilePlan]) -> List[Tuple[bool, List[int]]]:
    """Partition node indices into (is_strip_cascade_group, [node_indices]) execution groups."""
    groups: List[Tuple[bool, List[int]]] = []
    n = len(plans)
    i = 0
    while i < n:
        if plans[i].cascade_strip_axis == "M" and plans[i].cascade_out_l1:
            grp = [i]
            while grp[-1] + 1 < n:
                u = grp[-1]
                v = u + 1
                if plans[u].cascade_out_l1 and plans[v].cascade_in_l1 and plans[v].cascade_strip_axis == "M":
                    grp.append(v)
                else:
                    break
            groups.append((len(grp) >= 2, grp))
            i = grp[-1] + 1
        else:
            groups.append((False, [i]))
            i += 1
    return groups


def lower_to_schedule_ir(
    subgraph: Subgraph,
    tensors: Dict[str, TensorDesc],
    data: TensorDataStore,
    sku_name: str = "GEN1_4T",
    isa: IsaSpec | None = None,
    *,
    cost_cache: Optional[TacticCostCache] = None,
) -> Tuple[ScheduleIR, PackedWeightLayout, int]:
    """Run Pass 3-4 (Joint DP Tiler -> WeightPacker -> 6-Dim Budget L1/DDR Arena -> Declarative ScheduleIR)."""
    isa = isa or IsaSpec.load_default()
    sku = isa.get_sku(sku_name)
    l1_kb = int(sku["l1_kb"])
    l1_max_lines = (l1_kb * 1024) // L1_LINE_BYTES

    plans = plan_tiling(subgraph, tensors, sku, sku_name=sku_name, cost_cache=cost_cache)
    wgt_layout = pack_weights_for_subgraph(subgraph, plans, tensors, data)
    ddr_allocs, arena_size = allocate_ddr_arena(subgraph, tensors, plans)
    ddr_map: Dict[str, BufferAlloc] = {ba.tensor_name: ba for ba in ddr_allocs}

    l1_alloc = L1ArenaAllocator(l1_kb=l1_kb, num_bank_groups=COMMON_PARAMS["L1_BANK_GROUPS"])
    bg_lines = l1_alloc.bg_lines
    tiles: List[TileSpec] = []
    loops: List[LoopSpec] = []
    agus: List[AguSpec] = []
    global_tile_idx = 0

    for is_strip_group, grp in _group_execution_nodes(plans):
        if is_strip_group:
            # Interleaved Multi-Tile M-Strip Cascading: for m_idx in 0..m_chunks-1, relay strip in L1 across [u_start..u_end]
            m_chunks = plans[grp[0]].m_chunks
            for m_idx in range(m_chunks):
                for node_idx in grp:
                    node = subgraph.nodes[node_idx]
                    plan = plans[node_idx]
                    l1_alloc.reset_unpinned()
                    family = get_op_family(plan.op_kind)
                    role_specs, role_tensors = _bind_node_role_tensors(node, plan)
                    x_name = role_tensors.get("a", node.inputs[0])
                    out_name = role_tensors.get("out", node.outputs[0])
                    act_zp = _resolve_act_zp(node, tensors, x_name)
                    relu_zp = _resolve_relu_zp(node, tensors, out_name)
                    m_valid = min(plan.m_tile, plan.m_total - m_idx * plan.m_tile)

                    demand = family.resources(
                        plan.m_tile,
                        plan.k_tile,
                        plan.n_tile,
                        k_chunks=plan.k_chunks,
                        bias_en=bool(node.attrs.get("bias_en", False)),
                        res_add_en=bool(node.attrs.get("res_add_en", False)),
                        per_channel=(int(node.attrs.get("quant_gran", 0)) == 1),
                        double_buf=(plan.k_chunks >= 2),
                        m_valid=m_valid if not family.get_trait(node.attrs).uses_acc else None,
                        n_valid=plan.n_total if not family.get_trait(node.attrs).uses_acc else None,
                        act_zp=act_zp,
                        relu_zp=relu_zp,
                    )
                    pinned_roles: Dict[str, L1Slice] = {}
                    if plan.cascade_in_l1 and l1_alloc.is_pinned(x_name):
                        pinned_roles["a"] = l1_alloc.get_pinned(x_name)

                    role_slots = l1_alloc.alloc_for_resource_demand(
                        demand,
                        pinned_roles=pinned_roles,
                        pair_allocator=_alloc_pair,
                        budget=l1_alloc.remaining_budget(),
                    )
                    tile_l1_bufs = {role: pair[0] for role, pair in role_slots.items()}
                    if plan.cascade_out_l1:
                        l1_alloc.pin_slice(out_name, tile_l1_bufs["out"], refcount=1)

                    spec, lp, ag = _emit_tile_for_node(
                        node_idx=node_idx,
                        node=node,
                        plan=plan,
                        tensors=tensors,
                        ddr_map=ddr_map,
                        wgt_layout=wgt_layout,
                        role_specs=role_specs,
                        role_tensors=role_tensors,
                        demand=demand,
                        tile_l1_bufs=tile_l1_bufs,
                        m_idx=m_idx,
                        n_idx=0,
                        tile_slot=0,
                        eff_order="MN",
                        global_tile_idx=global_tile_idx,
                        l1_kb=l1_kb,
                        l1_max_lines=l1_max_lines,
                        force_a_in_l1=plan.cascade_in_l1,
                        keep_a_in_l1=False,
                        keep_out_in_l1=plan.cascade_out_l1,
                        strip_mode=True,
                    )
                    tiles.append(spec)
                    if lp is not None:
                        loops.append(lp)
                    if ag is not None:
                        agus.append(ag)
                    global_tile_idx += 1

                    if plan.cascade_in_l1:
                        l1_alloc.release_pin(x_name)
            continue

        # Standard single-node lowering (supports Mode A 1x1x1 cascade, Mode C, and Multi-Consumer Shared L1)
        node_idx = grp[0]
        node = subgraph.nodes[node_idx]
        plan = plans[node_idx]
        l1_alloc.reset_unpinned()
        family = get_op_family(plan.op_kind)
        role_specs, role_tensors = _bind_node_role_tensors(node, plan)
        x_name = role_tensors.get("a", node.inputs[0])
        out_name = role_tensors.get("out", node.outputs[0])
        act_zp = _resolve_act_zp(node, tensors, x_name)
        relu_zp = _resolve_relu_zp(node, tensors, out_name)
        res_en = bool(node.attrs.get("res_add_en", False))

        demand = family.resources(
            plan.m_tile,
            plan.k_tile,
            plan.n_tile,
            k_chunks=plan.k_chunks,
            bias_en=bool(node.attrs.get("bias_en", False)),
            res_add_en=res_en,
            per_channel=(int(node.attrs.get("quant_gran", 0)) == 1),
            double_buf=(plan.k_chunks >= 2),
            act_zp=act_zp,
            relu_zp=relu_zp,
        )

        is_multi_out = (plan.m_chunks * plan.n_chunks) >= 2
        eff_order = plan.loop_order if (demand.uses_acc and plan.k_chunks == 1 and plan.loop_order in ("MN", "NM")) else "MN"

        use_pinned_a = (plan.cascade_in_l1 or plan.shared_l1_in) and l1_alloc.is_pinned(x_name)
        pinned_roles = {"a": l1_alloc.get_pinned(x_name)} if use_pinned_a else {}
        rem_budget = l1_alloc.remaining_budget()
        double_slot_roles = _compute_double_slot_roles(
            demand,
            plan,
            eff_order,
            bg_lines,
            is_multi_out=is_multi_out,
            pinned_roles=pinned_roles,
            res_en=res_en,
            rem_budget=rem_budget,
        )
        double_slot_pong_bgs = _compute_xbg_double_slot_bgs(
            demand,
            plan,
            eff_order,
            res_en,
            double_slot_roles,
            pinned_roles,
            l1_alloc,
            rem_budget,
        )
        double_slot_roles = _reconcile_xbg_double_slot_roles(
            demand,
            bg_lines,
            double_slot_roles,
            double_slot_pong_bgs,
        )

        role_slots = l1_alloc.alloc_for_resource_demand(
            demand,
            pinned_roles=pinned_roles,
            double_slot_roles=double_slot_roles,
            double_slot_pong_bgs=double_slot_pong_bgs,
            pair_allocator=_alloc_pair,
            budget=rem_budget,
        )

        if not is_multi_out and plan.cascade_out_l1:
            l1_alloc.pin_slice(out_name, role_slots["out"][0], refcount=max(1, plan.shared_l1_refcount))
        if plan.shared_l1_keep and plan.shared_l1_refcount > 0:
            l1_alloc.pin_slice(x_name, role_slots["a"][0], refcount=plan.shared_l1_refcount)

        if demand.uses_acc and plan.k_chunks == 1 and eff_order == "NM":
            tile_coords = [(m_idx, n_idx) for n_idx in range(plan.n_chunks) for m_idx in range(plan.m_chunks)]
        else:
            tile_coords = [(m_idx, n_idx) for m_idx in range(plan.m_chunks) for n_idx in range(plan.n_chunks)]

        keep_shared_a = plan.shared_l1_keep or (use_pinned_a and l1_alloc.pin_refcount(x_name) > 1)

        for local_tile_idx, (m_idx, n_idx) in enumerate(tile_coords):
            tile_slot = (local_tile_idx & 1) if demand.uses_acc else 0
            tile_l1_bufs = {role: pair[tile_slot] for role, pair in role_slots.items()}
            spec, lp, ag = _emit_tile_for_node(
                node_idx=node_idx,
                node=node,
                plan=plan,
                tensors=tensors,
                ddr_map=ddr_map,
                wgt_layout=wgt_layout,
                role_specs=role_specs,
                role_tensors=role_tensors,
                demand=demand,
                tile_l1_bufs=tile_l1_bufs,
                m_idx=m_idx,
                n_idx=n_idx,
                tile_slot=tile_slot,
                eff_order=eff_order,
                global_tile_idx=global_tile_idx,
                l1_kb=l1_kb,
                l1_max_lines=l1_max_lines,
                force_a_in_l1=use_pinned_a,
                keep_a_in_l1=keep_shared_a,
                keep_out_in_l1=plan.cascade_out_l1,
                strip_mode=False,
            )
            tiles.append(spec)
            if lp is not None:
                loops.append(lp)
            if ag is not None:
                agus.append(ag)
            global_tile_idx += 1

        if use_pinned_a:
            l1_alloc.release_pin(x_name)

    return ScheduleIR(subgraph_id=subgraph.subgraph_id, tiles=tiles, ddr_allocs=ddr_allocs, loops=loops, agus=agus), wgt_layout, arena_size
