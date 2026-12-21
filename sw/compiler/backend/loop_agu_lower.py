"""3.2b Loop/AGU Lowerer: lowers GraphIR -> ScheduleIR via 3.1 OpFamily contracts & unified TensorBinding.

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §4.3, §6.4, §7.3, §7.4
Contracts: sw/kernels/registry.py, sw/kernels/base.py, sw/compiler/ir/schedule_ir.py
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import ENUMS
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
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


def lower_to_schedule_ir(
    subgraph: Subgraph,
    tensors: Dict[str, TensorDesc],
    data: TensorDataStore,
    sku_name: str = "GEN1_4T",
    isa: IsaSpec | None = None,
    *,
    cost_cache: Optional[TacticCostCache] = None,
) -> Tuple[ScheduleIR, PackedWeightLayout, int]:
    """Run Pass 3-4 (OpFamily Tiler -> WeightPacker -> ResourceDemand L1/DDR Arena -> ScheduleIR + TensorBinding)."""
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

    for node_idx, (node, plan) in enumerate(zip(subgraph.nodes, plans)):
        l1_alloc.reset_unpinned()
        family = get_op_family(plan.op_kind)
        trait = family.get_trait(node.attrs)
        layout_spec = family.layout_dtype()
        x_name = node.inputs[0]
        out_name = node.outputs[0]

        if trait.uses_acc:
            w_name = node.inputs[1]
            bias_en = bool(node.attrs.get("bias_en", False))
            res_en = bool(node.attrs.get("res_add_en", False))
            gran = int(node.attrs.get("quant_gran", 0))
            b_name = node.inputs[2] if bias_en else None
            res_name = node.inputs[3 if bias_en else 2] if res_en else None

            demand = family.resources(
                plan.m_tile,
                plan.k_tile,
                plan.n_tile,
                k_chunks=plan.k_chunks,
                bias_en=bias_en,
                res_add_en=res_en,
                per_channel=(gran == 1),
                double_buf=(plan.k_chunks >= 2),
            )
            a_lines = demand.l1_buffers["a"].lines
            b_lines = demand.l1_buffers["b"].lines
            out_lines = demand.l1_buffers["out"].lines
            fixed_aux_lines = sum(
                demand.l1_buffers[r].lines for r in ("bias", "scale", "zp") if r in demand.l1_buffers
            )
            res_lines = demand.l1_buffers["res"].lines if "res" in demand.l1_buffers else 0
            total_aux_lines = fixed_aux_lines + res_lines

            is_multi_out = (plan.m_chunks * plan.n_chunks) >= 2
            eff_order = plan.loop_order if (plan.k_chunks == 1 and plan.loop_order in ("MN", "NM")) else "MN"

            pinned_roles: Dict[str, L1Slice] = {}
            double_slot_roles: List[str] = []
            if not is_multi_out:
                if plan.cascade_in_l1 and l1_alloc.is_pinned(x_name):
                    pinned_roles["a"] = l1_alloc.get_pinned(x_name)
            else:
                if plan.k_chunks == 1:
                    if eff_order == "NM":
                        if 2 * a_lines <= bg_lines:
                            double_slot_roles.append("a")
                    else:
                        if 2 * b_lines <= bg_lines:
                            double_slot_roles.append("b")
                if 2 * out_lines <= bg_lines:
                    double_slot_roles.append("out")
                if plan.k_chunks == 1 and eff_order == "NM":
                    if res_en and (fixed_aux_lines + 2 * res_lines <= bg_lines):
                        double_slot_roles.append("res")
                else:
                    if total_aux_lines > 0 and (2 * total_aux_lines <= bg_lines):
                        for aux_r in ("bias", "scale", "zp", "res"):
                            if aux_r in demand.l1_buffers:
                                double_slot_roles.append(aux_r)

            role_slots = l1_alloc.alloc_for_resource_demand(
                demand,
                pinned_roles=pinned_roles,
                double_slot_roles=double_slot_roles,
                pair_allocator=_alloc_pair,
            )
            if not is_multi_out and plan.cascade_out_l1:
                l1_alloc.pin_slice(out_name, role_slots["out"][0])

            x_td = tensors[x_name]
            act_zp = x_td.quant.zero_point[0] if x_td.quant is not None else 0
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

            base_a, off_a_root = (0, 0) if plan.cascade_in_l1 else _resolve_ext_location(x_name, ddr_map, wgt_layout)
            base_b, off_b_root = _resolve_ext_location(w_name, ddr_map, wgt_layout)
            base_out, off_out_root = (0, 0) if plan.cascade_out_l1 else _resolve_ext_location(out_name, ddr_map, wgt_layout)

            k_step_b = wgt_layout.k_step_bytes[w_name]
            n_mac_step_b = wgt_layout.n_macro_step_bytes[w_name]

            if plan.k_chunks == 1 and eff_order == "NM":
                tile_coords = [(m_idx, n_idx) for n_idx in range(plan.n_chunks) for m_idx in range(plan.m_chunks)]
            else:
                tile_coords = [(m_idx, n_idx) for m_idx in range(plan.m_chunks) for n_idx in range(plan.n_chunks)]

            agu_slots = tuple(range(demand.agu_slots))
            keep_a = bool(plan.k_chunks == 1 and eff_order == "MN" and plan.n_chunks > 1)
            keep_b_aux = bool(plan.k_chunks == 1 and eff_order == "NM" and plan.m_chunks > 1)

            for local_tile_idx, (m_idx, n_idx) in enumerate(tile_coords):
                tile_slot = local_tile_idx & 1
                m_off = m_idx * plan.m_tile
                m_valid = min(plan.m_tile, plan.m_total - m_off)
                n_off = n_idx * plan.n_tile
                n_valid = min(plan.n_tile, plan.n_total - n_off)
                k_last_valid = plan.k_total - (plan.k_chunks - 1) * plan.k_tile

                tile_l1_bufs: Dict[str, L1Slice] = {
                    role: pair[tile_slot] for role, pair in role_slots.items()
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

                if plan.k_chunks == 1 and eff_order == "NM":
                    reuse_a_in_l1 = plan.cascade_in_l1
                    reuse_b_in_l1 = m_idx > 0
                    reuse_bias_in_l1 = bias_en and (m_idx > 0)
                    reuse_quant_in_l1 = (gran == 1) and (m_idx > 0)
                else:
                    reuse_a_in_l1 = plan.cascade_in_l1 or (plan.k_chunks == 1 and n_idx > 0)
                    reuse_b_in_l1 = False
                    reuse_bias_in_l1 = False
                    reuse_quant_in_l1 = False

                ext_base_ids: Dict[str, int] = {}
                ext_offsets: Dict[str, int] = {}
                ext_strides_b: Dict[str, int] = {}

                if not reuse_b_in_l1:
                    ext_base_ids["b"] = base_b
                    ext_offsets["b"] = off_b_root + n_idx * n_mac_step_b
                if not reuse_a_in_l1:
                    ext_base_ids["a"] = base_a
                    ext_offsets["a"] = off_a_root + m_off * plan.k_total
                    ext_strides_b["a"] = plan.k_total
                if not plan.cascade_out_l1:
                    ext_base_ids["out"] = base_out
                    ext_offsets["out"] = off_out_root + m_off * plan.n_total + n_off
                    ext_strides_b["out"] = plan.n_total
                if bias_en and b_name is not None and not reuse_bias_in_l1:
                    bb, bo = _resolve_ext_location(b_name, ddr_map, wgt_layout)
                    ext_base_ids["bias"] = bb
                    ext_offsets["bias"] = bo + n_off * 4
                if gran == 1 and not reuse_quant_in_l1:
                    sb, so = _resolve_ext_location(node.attrs["quant_scale_tensor"], ddr_map, wgt_layout)
                    zb, zo = _resolve_ext_location(node.attrs["quant_zp_tensor"], ddr_map, wgt_layout)
                    ext_base_ids["scale"] = sb
                    ext_offsets["scale"] = so + n_off * 2
                    ext_base_ids["zp"] = zb
                    ext_offsets["zp"] = zo + n_off * 2
                if res_en and res_name is not None:
                    rb, ro = _resolve_ext_location(res_name, ddr_map, wgt_layout)
                    ext_base_ids["res"] = rb
                    ext_offsets["res"] = ro + m_off * plan.n_total + n_off
                    ext_strides_b["res"] = plan.n_total

                # Unified TensorBinding contract driving 3.1 emit_ops() without per-op boolean proliferation
                bindings: List[TensorBinding] = [
                    _make_binding("a", tile_l1_bufs["a"], already_loaded=reuse_a_in_l1, keep_in_l1=keep_a, ext_offsets=ext_offsets),
                    _make_binding("b", tile_l1_bufs["b"], already_loaded=reuse_b_in_l1, keep_in_l1=keep_b_aux, ext_offsets=ext_offsets),
                    _make_binding("out", tile_l1_bufs["out"], already_loaded=False, keep_in_l1=plan.cascade_out_l1, ext_offsets=ext_offsets),
                ]
                if "bias" in tile_l1_bufs:
                    bindings.append(
                        _make_binding("bias", tile_l1_bufs["bias"], already_loaded=reuse_bias_in_l1, keep_in_l1=keep_b_aux, ext_offsets=ext_offsets)
                    )
                if "scale" in tile_l1_bufs:
                    bindings.append(
                        _make_binding("scale", tile_l1_bufs["scale"], already_loaded=reuse_quant_in_l1, keep_in_l1=keep_b_aux, ext_offsets=ext_offsets)
                    )
                if "zp" in tile_l1_bufs:
                    bindings.append(
                        _make_binding("zp", tile_l1_bufs["zp"], already_loaded=reuse_quant_in_l1, keep_in_l1=keep_b_aux, ext_offsets=ext_offsets)
                    )
                if "res" in tile_l1_bufs:
                    bindings.append(
                        _make_binding("res", tile_l1_bufs["res"], already_loaded=False, keep_in_l1=False, ext_offsets=ext_offsets)
                    )

                spec = TileSpec(
                    op_kind=plan.op_kind,
                    m_tile=plan.m_tile,
                    n_tile=plan.n_tile,
                    k_tile=plan.k_tile,
                    k_chunks=plan.k_chunks,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs=tile_l1_bufs,
                    acc_bank_id=global_tile_idx & 1,
                    ext_base_ids=ext_base_ids,
                    quant_slot=0,
                    postop_slot=0,
                    bias_en=bias_en,
                    res_add_en=res_en,
                    gemv_fold_en=False,
                    agu_slots=agu_slots,
                    extra={
                        "node_idx": node_idx,
                        "node_name": node.name,
                        "out_tensor": out_name,
                        "in_tensors": list(node.inputs),
                        "uses_acc": trait.uses_acc,
                        "tactic_id": plan.tactic_id,
                        "cost_source": plan.cost_source,
                        "sku_l1_kb": l1_kb,
                        "m_valid": m_valid,
                        "n_valid": n_valid,
                        "k_last_valid": k_last_valid,
                        "ext_offsets": ext_offsets,
                        "ext_strides_b": ext_strides_b,
                        "k_step_ext_a_b": plan.k_tile,
                        "k_step_ext_b_b": k_step_b,
                        "quant_cfg": quant_cfg,
                        "postop_cfg": postop_cfg,
                        "act_zp": act_zp,
                        "out_to_ddr": not plan.cascade_out_l1,
                        "a_in_l1": reuse_a_in_l1,
                        "b_in_l1": reuse_b_in_l1,
                        "bias_in_l1": reuse_bias_in_l1,
                        "quant_l1_loaded": reuse_quant_in_l1,
                        "loop_order": eff_order,
                        "tile_slot": tile_slot,
                        "events": {
                            "tma_to_mxu": 0,
                            "mxu_to_tma": 1,
                            "mxu_to_ppu": 2,
                            "ppu_to_st": 3,
                            "tma_to_ppu": 4,
                        },
                    },
                    tensor_bindings=tuple(bindings),
                )
                spec.validate(l1_max_lines=l1_max_lines)
                tiles.append(spec)
                if demand.hw_loop_levels > 0:
                    loops.append(LoopSpec(level=0, count=plan.k_chunks - 2))
                    agus.append(
                        AguSpec(
                            slot=0,
                            mode="L1",
                            init_val=tile_l1_bufs["a"].base_line,
                            pp_xor=tile_l1_bufs["a"].pp_xor,
                        )
                    )
                global_tile_idx += 1

            if plan.cascade_in_l1:
                l1_alloc.unpin_slice(x_name)

        else:
            # Non-ACC VEC ops: query OpFamily.resources() & layout_dtype() generically
            out_td = tensors[out_name]
            relu_zp = out_td.quant.zero_point[0] if out_td.quant is not None else 0
            demand = family.resources(plan.m_tile, 1, plan.n_tile, relu_zp=relu_zp)
            pinned_roles = {"a": l1_alloc.get_pinned(x_name)} if (plan.cascade_in_l1 and l1_alloc.is_pinned(x_name)) else {}
            role_slots = l1_alloc.alloc_for_resource_demand(
                demand,
                pinned_roles=pinned_roles,
                pair_allocator=_alloc_pair,
            )
            l1_bufs: Dict[str, L1Slice] = {role: pair[0] for role, pair in role_slots.items()}
            if plan.cascade_out_l1:
                l1_alloc.pin_slice(out_name, l1_bufs["out"])

            base_a, off_a_root = (0, 0) if plan.cascade_in_l1 else _resolve_ext_location(x_name, ddr_map, wgt_layout)
            base_out, off_out_root = (0, 0) if plan.cascade_out_l1 else _resolve_ext_location(out_name, ddr_map, wgt_layout)
            has_bias_in = "bias" in layout_spec.input_layouts
            has_res_in = "res" in layout_spec.input_layouts

            for m_idx in range(plan.m_chunks):
                m_off = m_idx * plan.m_tile
                m_valid = min(plan.m_tile, plan.m_total - m_off)
                for n_idx in range(plan.n_chunks):
                    n_off = n_idx * plan.n_tile
                    n_valid = min(plan.n_tile, plan.n_total - n_off)
                    ext_base_ids: Dict[str, int] = {}
                    ext_offsets: Dict[str, int] = {}
                    ext_strides_b: Dict[str, int] = {}
                    if not plan.cascade_in_l1:
                        ext_base_ids["a"] = base_a
                        ext_offsets["a"] = off_a_root + m_off * plan.n_total + n_off
                        ext_strides_b["a"] = plan.n_total
                    if not plan.cascade_out_l1:
                        ext_base_ids["out"] = base_out
                        ext_offsets["out"] = off_out_root + m_off * plan.n_total + n_off
                        ext_strides_b["out"] = plan.n_total
                    if has_bias_in:
                        bb, bo = _resolve_ext_location(node.inputs[1], ddr_map, wgt_layout)
                        ext_base_ids["bias"] = bb
                        ext_offsets["bias"] = bo + n_off
                    if has_res_in:
                        rb, ro = _resolve_ext_location(node.inputs[1], ddr_map, wgt_layout)
                        ext_base_ids["res"] = rb
                        ext_offsets["res"] = ro + m_off * plan.n_total + n_off
                        ext_strides_b["res"] = plan.n_total

                    tile_demand = family.resources(
                        plan.m_tile,
                        1,
                        plan.n_tile,
                        m_valid=m_valid,
                        n_valid=n_valid,
                        relu_zp=relu_zp,
                    )
                    agu_slots = tuple(range(tile_demand.agu_slots))

                    bindings = [
                        _make_binding("a", l1_bufs["a"], already_loaded=plan.cascade_in_l1, keep_in_l1=False, ext_offsets=ext_offsets),
                        _make_binding("out", l1_bufs["out"], already_loaded=False, keep_in_l1=plan.cascade_out_l1, ext_offsets=ext_offsets),
                    ]
                    if "bias" in l1_bufs:
                        bindings.append(
                            _make_binding("bias", l1_bufs["bias"], already_loaded=False, keep_in_l1=False, ext_offsets=ext_offsets)
                        )
                    if "res" in l1_bufs:
                        bindings.append(
                            _make_binding("res", l1_bufs["res"], already_loaded=False, keep_in_l1=False, ext_offsets=ext_offsets)
                        )

                    spec = TileSpec(
                        op_kind=plan.op_kind,
                        m_tile=plan.m_tile,
                        n_tile=plan.n_tile,
                        k_tile=1,
                        k_chunks=1,
                        act_dtype="INT8",
                        wgt_dtype="INT8",
                        out_dtype="INT8",
                        l1_bufs=dict(l1_bufs),
                        acc_bank_id=0,
                        ext_base_ids=ext_base_ids,
                        agu_slots=agu_slots,
                        extra={
                            "node_idx": node_idx,
                            "node_name": node.name,
                            "out_tensor": out_name,
                            "in_tensors": list(node.inputs),
                            "uses_acc": trait.uses_acc,
                            "tactic_id": plan.tactic_id,
                            "cost_source": plan.cost_source,
                            "sku_l1_kb": l1_kb,
                            "m_valid": m_valid,
                            "n_valid": n_valid,
                            "k_last_valid": 1,
                            "ext_offsets": ext_offsets,
                            "ext_strides_b": ext_strides_b,
                            "out_to_ddr": not plan.cascade_out_l1,
                            "a_in_l1": plan.cascade_in_l1,
                            "relu_zp": relu_zp,
                            "events": {"tma_to_vec": 5, "vec_to_st": 13},
                        },
                        tensor_bindings=tuple(bindings),
                    )
                    spec.validate(l1_max_lines=l1_max_lines)
                    tiles.append(spec)
                    global_tile_idx += 1

            if plan.cascade_in_l1:
                l1_alloc.unpin_slice(x_name)

    return ScheduleIR(subgraph_id=subgraph.subgraph_id, tiles=tiles, ddr_allocs=ddr_allocs, loops=loops, agus=agus), wgt_layout, arena_size
