"""3.2b Declarative Loop/AGU Lowerer: Vision 4D/Im2Col, LUT_SRAM 8-Bank, TMA_RESIZE Guard & EXT_BASE[5] Multi-Output.

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §4.2, §6.2.4, §6.2.5, §7.2.2, §7.2.3, §7.3
Contracts: sw/compiler/ir/op_contract.py, sw/kernels/registry.py, sw/kernels/base.py, sw/compiler/ir/schedule_ir.py
"""
from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import OpNode, Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import ENUMS
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.op_contract import ResourceDemand, TacticBudget, TensorRoleSpec
from sw.compiler.ir.schedule_ir import (
    AguSpec,
    BufferAlloc,
    L1Plan,
    L1Slice,
    LoopSpec,
    ScheduleIR,
    TensorBinding,
    TileSpec,
)
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.kernels.registry import get_op_family

from .cost_model import L1_LINE_BYTES, CostCacheInput, ceil_div
from .l1_allocator import (
    L1ArenaAllocator,
    LutAllocation,
    LutSramBankAllocator,
    allocate_ddr_arena,
    validate_lut_sram_bank,
)
from .tiler import (
    TilePlan,
    _is_conv_1x1_fastpath,
    _parse_hw_pair,
    _parse_pads_4,
    plan_tiling,
)
from .weight_packer import PackedWeightLayout, pack_weights_for_subgraph

_DTYPE_BYTES_MAP: Dict[str, int] = {
    "INT8": 1,
    "UINT8": 1,
    "FP8_E4M3": 1,
    "FP8_E5M2": 1,
    "INT16": 2,
    "Q15": 2,
    "FP16": 2,
    "BF16": 2,
    "INT32": 4,
    "FP32": 4,
}


def _dtype_bytes(dtype: str) -> int:
    return _DTYPE_BYTES_MAP.get(str(dtype).strip().upper(), 1)


def _resolve_ext_location(
    tensor_name: str,
    ddr_map: Dict[str, BufferAlloc],
    wgt_layout: PackedWeightLayout,
) -> Tuple[int, int]:
    if tensor_name in wgt_layout.lut_offsets:
        return 6, wgt_layout.lut_offsets[tensor_name]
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

    if int(node.attrs.get("quant_gran", 0)) == 1:
        if "scale" not in role_tensors and "quant_scale_tensor" in node.attrs:
            role_tensors["scale"] = str(node.attrs["quant_scale_tensor"])
        if "zp" not in role_tensors and "quant_zp_tensor" in node.attrs:
            role_tensors["zp"] = str(node.attrs["quant_zp_tensor"])
    return role_specs, role_tensors


def _query_node_resources(
    family: Any,
    node: OpNode,
    plan: TilePlan,
    tensors: Dict[str, TensorDesc],
    role_tensors: Dict[str, str],
    *,
    act_zp: int,
    relu_zp: int,
    m_valid: Optional[int] = None,
    n_valid: Optional[int] = None,
) -> ResourceDemand:
    """Query OpFamily.resources() with vision/4D-aware keyword arguments while keeping 2D calls identical."""
    x_name = role_tensors.get("a", role_tensors.get("in_0", node.inputs[0]))
    out_name = role_tensors.get("out", node.outputs[0])
    act_dt = tensors[x_name].dtype if x_name in tensors else "INT8"
    out_dt = tensors[out_name].dtype if out_name in tensors else "INT8"
    attrs = node.attrs or {}

    kwargs: Dict[str, Any] = {
        "k_chunks": plan.k_chunks,
        "bias_en": bool(attrs.get("bias_en", False)),
        "res_add_en": bool(attrs.get("res_add_en", False)),
        "per_channel": int(attrs.get("quant_gran", 0)) == 1,
        "double_buf": (plan.k_chunks >= 2),
        "m_valid": m_valid,
        "n_valid": n_valid,
        "act_zp": act_zp,
        "relu_zp": relu_zp,
    }
    sig = inspect.signature(family.resources).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())

    if plan.op_kind == "conv2d_int8":
        if "out_dtype" in sig or has_var_kw:
            kwargs["out_dtype"] = out_dt
        if "xbg_weight_pong" in sig or has_var_kw:
            kwargs["xbg_weight_pong"] = bool(plan.xbg_weight_resident)
    elif plan.op_kind == "dwconv_int8":
        kh, kw = _parse_hw_pair(attrs.get("kernel_hw"), (3, 3))
        if "taps" in sig or has_var_kw:
            kwargs["taps"] = kh * kw
        if "out_dtype" in sig or has_var_kw:
            kwargs["out_dtype"] = out_dt
    elif plan.op_kind == "maxpool2d_int8":
        kh, kw = _parse_hw_pair(attrs.get("kernel_hw"), (3, 3))
        sep5 = plan.tactic_id == "maxpool2d_sppf_5x5_sep"
        if "taps" in sig or has_var_kw:
            kwargs["taps"] = kh * kw
        if "separable_5x5" in sig or has_var_kw:
            kwargs["separable_5x5"] = sep5
        if "w_tile" in sig or has_var_kw:
            out_td = tensors.get(out_name)
            w_val = int(out_td.shape[2]) if (out_td is not None and len(out_td.shape) == 4) else max(1, plan.w_tile)
            kwargs["w_tile"] = w_val
    elif plan.op_kind == "resize_int8":
        in_td = tensors.get(x_name)
        out_td = tensors.get(out_name)
        in_h = int(in_td.shape[1]) if (in_td is not None and len(in_td.shape) == 4) else int(attrs.get("H", 2))
        in_w = int(in_td.shape[2]) if (in_td is not None and len(in_td.shape) == 4) else int(attrs.get("W", 20))
        out_h = int(out_td.shape[1]) if (out_td is not None and len(out_td.shape) == 4) else int(attrs.get("OH", in_h * 2))
        out_w = int(out_td.shape[2]) if (out_td is not None and len(out_td.shape) == 4) else int(attrs.get("OW", in_w * 2))
        out_h_strip = plan.h_tile if plan.h_tile > 0 else max(1, min(out_h, plan.m_tile // max(1, out_w)))
        scale_h = out_h / max(1, in_h)
        in_h_strip = max(1, min(in_h, ceil_div(out_h_strip, max(1, int(scale_h))) if scale_h >= 1.0 else in_h))
        if "in_h" in sig or has_var_kw:
            kwargs["in_h"] = in_h_strip
        if "in_w" in sig or has_var_kw:
            kwargs["in_w"] = in_w
        if "out_h" in sig or has_var_kw:
            kwargs["out_h"] = out_h_strip
        if "out_w" in sig or has_var_kw:
            kwargs["out_w"] = out_w
        if "dtype" in sig or has_var_kw:
            kwargs["dtype"] = act_dt
    elif plan.op_kind == "silu_lut_int8":
        if "lut_const_id" in sig or has_var_kw:
            kwargs["lut_const_id"] = attrs.get("lut_const_id")
    elif plan.op_kind == "concat_int8":
        channels = tuple(int(tensors[inp].shape[-1]) for inp in node.inputs if inp in tensors)
        mode = "zero_copy" if plan.tactic_id == "tier2_concat_zero_copy_view" else (
            "l1_copy_2d" if plan.tactic_id == "tier2_concat_l1_copy_2d" else "ddr_strided"
        )
        if "channels" in sig or has_var_kw:
            kwargs["channels"] = channels
        if "mode" in sig or has_var_kw:
            kwargs["mode"] = mode
        if "dtype" in sig or has_var_kw:
            kwargs["dtype"] = act_dt

    return family.resources(plan.m_tile, plan.k_tile, plan.n_tile, **kwargs)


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
    if plan.op_kind == "conv2d_int8" and plan.k_chunks >= 2:
        # Conv2D multi-K uses intra-tile pp_xor on BG0 (a) and BG1<->BG2 (b); keep out/aux single-slot safe in BG3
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
    """OPT-I2-06 / L1-XBG: map B_slot1 to light-load BG3 on k_chunks==1 MN layers without residual."""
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


def _build_resize_tile_cfg(
    node: OpNode,
    plan: TilePlan,
    tensors: Dict[str, TensorDesc],
    x_name: str,
    out_name: str,
    tile_l1_bufs: Dict[str, L1Slice],
    m_idx: int,
) -> Dict[str, Any]:
    attrs = node.attrs or {}
    in_td = tensors[x_name]
    out_td = tensors[out_name]
    _, in_h_tot, in_w, in_c = in_td.shape
    _, out_h_tot, out_w, _ = out_td.shape
    elem_b = _dtype_bytes(in_td.dtype)
    c_lines = ceil_div(in_c * elem_b, L1_LINE_BYTES)
    mode = str(attrs.get("mode", "nearest"))
    coord_mode = str(attrs.get("coord_mode", "asymmetric"))
    align_corners = int(bool(attrs.get("align_corners", 0)))
    scale_h = float(attrs.get("scale_h", out_h_tot / max(1, in_h_tot)))
    scale_w = float(attrs.get("scale_w", out_w / max(1, in_w)))

    out_h_strip_nom = plan.h_tile if plan.h_tile > 0 else max(1, min(out_h_tot, plan.m_tile // max(1, out_w)))
    out_h_off = m_idx * out_h_strip_nom
    out_h_cur = min(out_h_strip_nom, max(1, out_h_tot - out_h_off))
    if scale_h >= 1.0 and float(scale_h).is_integer():
        sh_i = int(scale_h)
        in_h_cur = max(1, min(in_h_tot, ceil_div(out_h_cur, sh_i)))
        y_off = 0 if (mode.lower() == "nearest" and coord_mode.lower() == "asymmetric") else out_h_off
    else:
        in_h_cur = max(1, min(in_h_tot, ceil_div(out_h_cur, max(1, int(scale_h)))))
        y_off = out_h_off

    l1_src = tile_l1_bufs["a"].base_line
    l1_dst = tile_l1_bufs["out"].base_line
    return {
        "in_h": in_h_cur,
        "in_w": in_w,
        "out_h": out_h_cur,
        "out_w": out_w,
        "in_c": in_c,
        "c_lines": c_lines,
        "y_off": y_off,
        "x_off": 0,
        "mode": mode,
        "coord_mode": coord_mode,
        "align_corners": align_corners,
        "scale_h": scale_h,
        "scale_w": scale_w,
        "l1_src": l1_src,
        "l1_dst": l1_dst,
        "in_lines": in_h_cur * in_w * c_lines,
        "out_lines": out_h_cur * out_w * c_lines,
    }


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
    lut_alloc: Optional[LutAllocation] = None,
) -> Tuple[TileSpec, Optional[LoopSpec], Optional[AguSpec]]:
    """Declaratively assemble one TileSpec + TensorBindings + Vision/LUT/Resize metadata (§7.2.2–§7.2.3)."""
    family = get_op_family(plan.op_kind)
    layout_spec = family.layout_dtype()
    attrs = node.attrs or {}
    bias_en = bool(attrs.get("bias_en", False))
    res_en = bool(attrs.get("res_add_en", False))
    gran = int(attrs.get("quant_gran", 0))
    x_name = role_tensors.get("a", role_tensors.get("in_0", node.inputs[0]))
    out_name = role_tensors.get("out", node.outputs[0])
    act_zp = _resolve_act_zp(node, tensors, x_name)
    relu_zp = _resolve_relu_zp(node, tensors, out_name)

    act_dtype = tensors[x_name].dtype if x_name in tensors else "INT8"
    w_name_role = role_tensors.get("b", "")
    wgt_dtype = tensors[w_name_role].dtype if (w_name_role and w_name_role in tensors) else act_dtype
    out_dtype = tensors[out_name].dtype if out_name in tensors else "INT8"
    act_elem_b = _dtype_bytes(act_dtype)
    out_elem_b = _dtype_bytes(out_dtype)

    m_off = m_idx * plan.m_tile
    m_valid = min(plan.m_tile, max(1, plan.m_total - m_off)) if plan.m_total > 0 else plan.m_tile
    n_off = n_idx * plan.n_tile
    n_valid = min(plan.n_tile, max(1, plan.n_total - n_off)) if plan.n_total > 0 else plan.n_tile
    eff_k_tile = plan.k_tile if demand.uses_acc else 1
    k_last_valid = (
        max(1, min(eff_k_tile, plan.k_total - (plan.k_chunks - 1) * plan.k_tile))
        if (demand.uses_acc and plan.k_total > 0)
        else 1
    )

    tile_demand = _query_node_resources(
        family,
        node,
        plan,
        tensors,
        role_tensors,
        act_zp=act_zp,
        relu_zp=relu_zp,
        m_valid=m_valid,
        n_valid=n_valid,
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
    fmap_root_off_a = 0

    for role in tile_l1_bufs:
        if role == "out":
            if not keep_out_in_l1:
                ob, oo = _resolve_ext_location(out_name, ddr_map, wgt_layout)
                ext_base_ids["out"] = ob
                ext_offsets["out"] = oo + (m_off * plan.n_total + n_off) * out_elem_b
                ext_strides_b["out"] = plan.n_total * out_elem_b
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
        elif role == "b" and plan.op_kind == "dwconv_int8":
            ext_offsets["b"] = eo + n_off * 4
            ext_strides_b["b"] = plan.n_total * 4
        elif plan.op_kind == "concat_int8" and role.startswith("in_"):
            ch_i = int(tensors[t_name].shape[-1])
            ext_offsets[role] = eo + m_off * ch_i * act_elem_b
            ext_strides_b[role] = ch_i * act_elem_b
        elif role == "a":
            fmap_root_off_a = eo
            if plan.op_kind == "conv2d_int8":
                in_td = tensors[t_name]
                in_c = int(in_td.shape[3]) if len(in_td.shape) == 4 else plan.k_total
                if _is_conv_1x1_fastpath(node):
                    ext_offsets["a"] = eo + m_off * in_c * act_elem_b
                    ext_strides_b["a"] = in_c * act_elem_b
                else:
                    ext_offsets["a"] = eo
                    ext_strides_b["a"] = in_c * act_elem_b
            elif plan.op_kind in ("dwconv_int8", "maxpool2d_int8"):
                in_td = tensors[t_name]
                in_c = int(in_td.shape[3]) if len(in_td.shape) == 4 else plan.n_total
                ext_offsets["a"] = eo
                ext_strides_b["a"] = in_c * act_elem_b
            elif plan.op_kind == "resize_int8":
                in_td = tensors[t_name]
                out_td = tensors[out_name]
                _, in_h_tot, in_w, in_c = in_td.shape
                _, out_h_tot, out_w, _ = out_td.shape
                scale_h = float(attrs.get("scale_h", out_h_tot / max(1, in_h_tot)))
                out_h_strip_nom = plan.h_tile if plan.h_tile > 0 else max(1, min(out_h_tot, plan.m_tile // max(1, out_w)))
                in_h_off = int((m_idx * out_h_strip_nom) / max(1e-6, scale_h))
                ext_offsets["a"] = eo + in_h_off * in_w * in_c * act_elem_b
                ext_strides_b["a"] = in_c * act_elem_b
            else:
                row_w = plan.k_total if layout_spec.has_weight_packer else plan.n_total
                ext_offsets["a"] = eo + (m_off * row_w + (0 if layout_spec.has_weight_packer else n_off)) * act_elem_b
                ext_strides_b["a"] = row_w * act_elem_b
        elif role == "bias":
            elem_b = 4 if tensors[t_name].dtype == "INT32" else 1
            ext_offsets["bias"] = eo + n_off * elem_b
        elif role in ("scale", "zp"):
            ext_offsets[role] = eo + n_off * 2
        elif role == "res":
            ext_offsets["res"] = eo + (m_off * plan.n_total + n_off) * out_elem_b
            ext_strides_b["res"] = plan.n_total * out_elem_b
        else:
            ext_offsets[role] = eo

    # Ensure concat_int8 ALL branches (in_0..in_{k-1}) & out ext locations advance by m_off * C_i * elem_b
    if plan.op_kind == "concat_int8":
        if "out" not in ext_base_ids and not keep_out_in_l1:
            ob, oo = _resolve_ext_location(out_name, ddr_map, wgt_layout)
            ext_base_ids["out"] = ob
            ext_offsets["out"] = oo + m_off * plan.n_total * out_elem_b
            ext_strides_b["out"] = plan.n_total * out_elem_b
        for b_i, inp in enumerate(node.inputs):
            b_role = f"in_{b_i}"
            if inp in ddr_map and not reuse_map.get(b_role, False):
                eb, eo = _resolve_ext_location(inp, ddr_map, wgt_layout)
                ch_i = int(tensors[inp].shape[-1])
                ext_base_ids[b_role] = eb
                ext_offsets[b_role] = eo + m_off * ch_i * act_elem_b
                ext_strides_b[b_role] = ch_i * act_elem_b

    # Ensure dwconv_int8 per-channel quantization tables (EXT_BASE[0]) are forwarded even if not in l1_bufs
    if plan.op_kind == "dwconv_int8" and gran == 1:
        sc_name = attrs.get("quant_scale_tensor")
        zp_name = attrs.get("quant_zp_tensor")
        if isinstance(sc_name, str) and sc_name in wgt_layout.offsets:
            ext_base_ids.setdefault("scale", 0)
            ext_offsets["scale"] = wgt_layout.offsets[sc_name] + n_off * 2
            sc_fp16 = f"{sc_name}__fp16"
            if sc_fp16 in wgt_layout.offsets:
                ext_base_ids["scale_fp16"] = 0
                ext_offsets["scale_fp16"] = wgt_layout.offsets[sc_fp16] + n_off * 2
            sc_i32 = f"{sc_name}__i32"
            if sc_i32 in wgt_layout.offsets:
                ext_base_ids["scale_i32"] = 0
                ext_offsets["scale_i32"] = wgt_layout.offsets[sc_i32] + n_off * 4
        if isinstance(zp_name, str) and zp_name in wgt_layout.offsets:
            ext_base_ids.setdefault("zp", 0)
            ext_offsets["zp"] = wgt_layout.offsets[zp_name] + n_off * 2
            zp_i32 = f"{zp_name}__i32"
            if zp_i32 in wgt_layout.offsets:
                ext_base_ids["zp_i32"] = 0
                ext_offsets["zp_i32"] = wgt_layout.offsets[zp_i32] + n_off * 4

    # LUT_SRAM EXT_BASE[6] ConstBlob offset when loading LUT table on bank miss/eviction
    if lut_alloc is not None and not lut_alloc.lut_already_loaded:
        ext_base_ids["lut"] = 6
        ext_offsets["lut"] = wgt_layout.lut_offsets.get(lut_alloc.lut_const_id, 0)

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
        act_str = str(attrs.get("act_type", "NONE"))
        act_id = ENUMS["act_type"][act_str]
        round_id = int(attrs.get("round_mode", ENUMS["round_mode"]["RNE"]))
        cmin_i16 = int(attrs.get("clamp_min_i16", -128))
        cmax_i16 = int(attrs.get("clamp_max_i16", 127))
        scale_is_fp16 = 1 if (out_dtype == "FP16" or bool(attrs.get("scale_is_fp16", False))) else 0
        postop_cfg = {
            "res_add_en": int(res_en),
            "round_mode": round_id,
            "act_type": act_id,
            "clamp_max": cmax_i16,
            "clamp_min": cmin_i16,
        }
        if gran == 0:
            quant_cfg = {
                "scale_is_fp16": scale_is_fp16,
                "gran": 0,
                "shift_amt": 0 if scale_is_fp16 else int(attrs.get("quant_shift", 0)),
                "scale_or_l1": int(attrs.get("quant_scale_u16", 1)),
                "zp_or_l1": int(attrs.get("quant_zp_i16", 0)),
            }
        else:
            quant_cfg = {
                "scale_is_fp16": scale_is_fp16,
                "gran": 1,
                "shift_amt": 0 if scale_is_fp16 else int(attrs.get("quant_shift", 0)),
                "scale_or_l1": tile_l1_bufs["scale"].base_line,
                "zp_or_l1": tile_l1_bufs["zp"].base_line,
            }
        w_name = role_tensors.get("b", "")
        ev_map = {
            "tma_to_mxu": 0,
            "mxu_to_tma": 1,
            "mxu_to_ppu": 2,
            "ppu_to_st": 3,
            "tma_to_ppu": 4,
        }
        if "residual_order" in attrs:
            extra["residual_order"] = attrs["residual_order"]
            if str(attrs["residual_order"]).strip().lower() == "add_then_relu":
                ev_map["ppu_to_vec"] = 6
        if "split_post_add_relu" in attrs:
            extra["split_post_add_relu"] = bool(attrs["split_post_add_relu"])
        extra.update(
            {
                "k_step_ext_a_b": plan.k_tile,
                "k_step_ext_b_b": wgt_layout.k_step_bytes[w_name] if w_name in wgt_layout.k_step_bytes else 0,
                "quant_cfg": quant_cfg,
                "postop_cfg": postop_cfg,
                "act_zp": act_zp,
                "relu_zp": relu_zp,
                "b_in_l1": reuse_b,
                "bias_in_l1": reuse_bias,
                "quant_l1_loaded": reuse_quant,
                "loop_order": eff_order,
                "tile_slot": tile_slot,
                "events": ev_map,
            }
        )
        if plan.op_kind == "conv2d_int8":
            in_td = tensors[x_name]
            out_td = tensors[out_name]
            _, in_h, in_w, in_c = in_td.shape
            _, out_h, out_w, _out_c = out_td.shape
            kh, kw = _parse_hw_pair(attrs.get("kernel_hw"), (3, 3))
            sh, sw = _parse_hw_pair(attrs.get("strides"), (1, 1))
            pt, pb, pl, pr = _parse_pads_4(attrs.get("pads"))
            dh, dw = _parse_hw_pair(attrs.get("dilations"), (1, 1))
            ic_tile = plan.ic_tile if plan.ic_tile > 0 else max(1, min(in_c, plan.k_tile // max(1, kh * kw)))
            oh_start = m_off // max(1, out_w)
            ow_start = m_off % max(1, out_w)
            fmap_off = ext_offsets.get("a", fmap_root_off_a) if _is_conv_1x1_fastpath(node) else fmap_root_off_a
            extra["im2col_cfg"] = {
                "in_h": in_h,
                "in_w": in_w,
                "in_c": in_c,
                "kh": kh,
                "kw": kw,
                "stride_h": sh,
                "stride_w": sw,
                "pad_top": pt,
                "pad_bottom": pb,
                "pad_left": pl,
                "pad_right": pr,
                "dil_h": dh,
                "dil_w": dw,
                "out_w": out_w,
                "oh_start": oh_start,
                "ow_start": ow_start,
                "oh_off": 0,
                "out_pix_cnt": m_valid,
                "ic_tile_bytes": ic_tile * act_elem_b,
                "ic_tile_off": 0,
                "fmap_ext_off32": fmap_off,
                "out_layout": 0,
                "force_im2col": bool(attrs.get("force_im2col", False)),
            }
            extra["xbg_weight_resident"] = plan.xbg_weight_resident
            extra["halo_h"] = plan.halo_h
            extra["halo_w"] = plan.halo_w
    else:
        if plan.op_kind == "dwconv_int8":
            in_td = tensors[x_name]
            out_td = tensors[out_name]
            _, in_h, in_w, in_c = in_td.shape
            _, _out_h, out_w, _ = out_td.shape
            kh, kw = _parse_hw_pair(attrs.get("kernel_hw"), (3, 3))
            sh, sw = _parse_hw_pair(attrs.get("strides"), (1, 1))
            pt, pb, pl, pr = _parse_pads_4(attrs.get("pads"))
            dh, dw = _parse_hw_pair(attrs.get("dilations"), (1, 1))
            extra["im2col_cfg"] = {
                "in_h": in_h,
                "in_w": in_w,
                "in_c": in_c,
                "out_c": in_c,
                "groups": in_c,
                "kh": kh,
                "kw": kw,
                "stride_h": sh,
                "stride_w": sw,
                "pad_top": pt,
                "pad_bottom": pb,
                "pad_left": pl,
                "pad_right": pr,
                "dil_h": dh,
                "dil_w": dw,
                "out_w": out_w,
                "oh_start": m_off // max(1, out_w),
                "ow_start": m_off % max(1, out_w),
                "oh_off": 0,
                "out_pix_cnt": m_valid,
                "ic_tile_bytes": n_valid,
                "ic_tile_off": n_off,
                "fmap_ext_off32": fmap_root_off_a,
                "out_layout": 1,
            }
            extra["accum_dtype"] = "INT32"
            extra["groups"] = in_c
            extra["relu_zp"] = relu_zp
            extra["out_zp"] = relu_zp
            extra["quant_gran"] = gran
            extra["quant_shift"] = int(attrs.get("quant_shift", 0))
            if gran == 0:
                extra["quant_scale_u16"] = int(attrs.get("quant_scale_u16", 1))
                extra["quant_zp_i16"] = int(attrs.get("quant_zp_i16", relu_zp))
                extra["quant_cfg"] = {
                    "scale_is_fp16": 0,
                    "gran": 0,
                    "shift_amt": int(attrs.get("quant_shift", 0)),
                    "scale_or_l1": int(attrs.get("quant_scale_u16", 1)),
                    "zp_or_l1": int(attrs.get("quant_zp_i16", relu_zp)),
                }
            else:
                extra["quant_cfg"] = {
                    "scale_is_fp16": 0,
                    "gran": 1,
                    "shift_amt": int(attrs.get("quant_shift", 0)),
                    "scale_or_l1": tile_l1_bufs["scale"].base_line if "scale" in tile_l1_bufs else 0,
                    "zp_or_l1": tile_l1_bufs["zp"].base_line if "zp" in tile_l1_bufs else 0,
                }
            extra["events"] = {"tma_to_vec": 5, "vec_to_st": 13}
        elif plan.op_kind == "maxpool2d_int8":
            in_td = tensors[x_name]
            out_td = tensors[out_name]
            _, in_h, in_w, in_c = in_td.shape
            _, _out_h, out_w, _ = out_td.shape
            kh, kw = _parse_hw_pair(attrs.get("kernel_hw"), (3, 3))
            sh, sw = _parse_hw_pair(attrs.get("strides"), (1, 1))
            pt, pb, pl, pr = _parse_pads_4(attrs.get("pads"))
            q_min_byte = 0x00 if act_dtype == "UINT8" else 0x80
            sep5 = plan.tactic_id == "maxpool2d_sppf_5x5_sep"
            h_tile_cur = plan.h_tile if plan.h_tile > 0 else max(1, ceil_div(m_valid, max(1, out_w)))
            extra["im2col_cfg"] = {
                "in_h": in_h,
                "in_w": in_w,
                "in_c": in_c,
                "kh": kh,
                "kw": kw,
                "stride_h": sh,
                "stride_w": sw,
                "pad_top": pt,
                "pad_bottom": pb,
                "pad_left": pl,
                "pad_right": pr,
                "out_w": out_w,
                "h_tile": h_tile_cur,
                "oh_start": m_off // max(1, out_w),
                "ow_start": m_off % max(1, out_w),
                "oh_off": 0,
                "out_pix_cnt": m_valid,
                "ic_tile_bytes": n_valid,
                "ic_tile_off": n_off,
                "fmap_ext_off32": fmap_root_off_a,
                "out_layout": 1,
            }
            # Strict MaxPool2d boundary padding isolation: ALWAYS q_min (NEVER act_zp!) (§3.2.5 / §7.2.2)
            extra["pad_val_override"] = q_min_byte
            extra["separable_5x5"] = sep5
            extra["relu_zp"] = relu_zp
            extra["events"] = {"tma_to_vec": 5, "vec_to_st": 13}
        elif plan.op_kind == "resize_int8":
            resize_cfg = _build_resize_tile_cfg(node, plan, tensors, x_name, out_name, tile_l1_bufs, m_idx)
            extra["resize_cfg"] = resize_cfg
            extra["relu_zp"] = relu_zp
            extra["events"] = {"tma_ld_to_st": 11}
        elif plan.op_kind == "silu_lut_int8":
            extra["relu_zp"] = relu_zp
            extra["events"] = {"tma_to_vec": 5, "vec_to_st": 13}
            if lut_alloc is not None:
                extra["lut_const_id"] = lut_alloc.lut_const_id
                extra["lut_bank_id"] = lut_alloc.lut_bank_id
                extra["lut_already_loaded"] = lut_alloc.lut_already_loaded
                extra["lut_sync_edges"] = lut_alloc.lut_sync_edges
                extra["sfu_func_id"] = lut_alloc.sfu_func_id
        elif plan.op_kind == "concat_int8":
            channels = tuple(int(tensors[inp].shape[-1]) for inp in node.inputs if inp in tensors)
            mode = "zero_copy" if plan.tactic_id == "tier2_concat_zero_copy_view" else (
                "l1_copy_2d" if plan.tactic_id == "tier2_concat_l1_copy_2d" else "ddr_strided"
            )
            extra["concat_cfg"] = {
                "axis": int(attrs.get("axis", 3)),
                "channels": channels,
                "rows": m_valid,
                "mode": mode,
                "zero_copy_eligible": bool(attrs.get("zero_copy_eligible", False)),
            }
            extra["relu_zp"] = relu_zp
            extra["events"] = {"tma_ld_to_st": 11, "tma_st_to_ld": 12}
        else:
            extra.update(
                {
                    "relu_zp": relu_zp,
                    "events": {"tma_to_vec": 5, "vec_to_st": 13},
                }
            )

    l1_plan: Optional[L1Plan] = None
    if lut_alloc is not None:
        validate_lut_sram_bank(lut_alloc.lut_bank_id)
        l1_plan = L1Plan(
            l1_bufs=dict(tile_l1_bufs),
            lut_const_id=lut_alloc.lut_const_id,
            lut_bank_id=lut_alloc.lut_bank_id,
            lut_already_loaded=lut_alloc.lut_already_loaded,
            lut_sync_edges=lut_alloc.lut_sync_edges,
        )

    spec = TileSpec(
        op_kind=plan.op_kind,
        m_tile=plan.m_tile,
        n_tile=plan.n_tile,
        k_tile=plan.k_tile if demand.uses_acc else 1,
        k_chunks=plan.k_chunks if demand.uses_acc else 1,
        act_dtype=act_dtype,
        wgt_dtype=wgt_dtype,
        out_dtype=out_dtype,
        l1_bufs=tile_l1_bufs,
        acc_bank_id=(global_tile_idx & 1) if demand.uses_acc else 0,
        ext_base_ids=ext_base_ids,
        quant_slot=0,
        postop_slot=0,
        bias_en=bias_en if (demand.uses_acc or plan.op_kind == "dwconv_int8") else False,
        res_add_en=res_en if demand.uses_acc else False,
        gemv_fold_en=False,
        agu_slots=agu_slots,
        extra=extra,
        tensor_bindings=tuple(bindings),
        act_zp=act_zp,
        lut_const_id=lut_alloc.lut_const_id if lut_alloc is not None else None,
        lut_bank_id=lut_alloc.lut_bank_id if lut_alloc is not None else None,
        lut_already_loaded=lut_alloc.lut_already_loaded if lut_alloc is not None else False,
        lut_sync_edges=lut_alloc.lut_sync_edges if lut_alloc is not None else (),
        l1_plan=l1_plan,
    )
    spec.validate(l1_max_lines=l1_max_lines)

    loop_spec: Optional[LoopSpec] = None
    agu_spec: Optional[AguSpec] = None
    if demand.uses_acc and demand.hw_loop_levels > 0 and plan.op_kind != "conv2d_int8":
        loop_spec = LoopSpec(level=0, count=plan.k_chunks - 2)
        agu_spec = AguSpec(
            slot=0,
            mode="L1",
            init_val=tile_l1_bufs["a"].base_line,
            pp_xor=tile_l1_bufs["a"].pp_xor,
        )
    return spec, loop_spec, agu_spec


def _group_execution_nodes(plans: Sequence[TilePlan]) -> List[Tuple[bool, List[int]]]:
    """Partition node indices into (is_strip_cascade_group, [node_indices]) execution groups (M or H strip)."""
    groups: List[Tuple[bool, List[int]]] = []
    n = len(plans)
    i = 0
    while i < n:
        axis = plans[i].cascade_strip_axis
        if axis in ("M", "H") and plans[i].cascade_out_l1:
            grp = [i]
            while grp[-1] + 1 < n:
                u = grp[-1]
                v = u + 1
                if plans[u].cascade_out_l1 and plans[v].cascade_in_l1 and plans[v].cascade_strip_axis == axis:
                    grp.append(v)
                else:
                    break
            groups.append((len(grp) >= 2, grp))
            i = grp[-1] + 1
        else:
            groups.append((False, [i]))
            i += 1
    return groups


def _prescan_lut_sequence(
    subgraph: Subgraph,
    plans: Sequence[TilePlan],
    groups: Sequence[Tuple[bool, List[int]]],
) -> List[str]:
    """Pre-scan full subgraph execution order to collect the exact sequence of `lut_const_id` requests (§6.2.5 (3))."""
    seq: List[str] = []
    for is_strip_group, grp in groups:
        if is_strip_group:
            m_chunks = plans[grp[0]].m_chunks
            for _m_idx in range(m_chunks):
                for node_idx in grp:
                    if plans[node_idx].op_kind == "silu_lut_int8":
                        cid = str((subgraph.nodes[node_idx].attrs or {}).get("lut_const_id", "")).strip()
                        if cid:
                            seq.append(cid)
        else:
            node_idx = grp[0]
            plan = plans[node_idx]
            if plan.op_kind == "silu_lut_int8":
                cid = str((subgraph.nodes[node_idx].attrs or {}).get("lut_const_id", "")).strip()
                if cid:
                    for _ in range(plan.m_chunks * plan.n_chunks):
                        seq.append(cid)
    return seq


def lower_to_schedule_ir(
    subgraph: Subgraph,
    tensors: Dict[str, TensorDesc],
    data: TensorDataStore,
    sku_name: str = "GEN1_4T",
    isa: IsaSpec | None = None,
    *,
    cost_cache: Optional[CostCacheInput] = None,
    ca_preset: str = "asic",
    sku_sha256: str = "",
    isa_sha256: str = "",
    cost_cache_warnings: Optional[List[str]] = None,
    cost_cache_summary: Optional[Dict[str, Any]] = None,
) -> Tuple[ScheduleIR, PackedWeightLayout, int]:
    """Run Pass 3-4 (Joint DP Tiler -> Weight/LUT Packer -> L1/LUT_SRAM/DDR Arena -> Declarative ScheduleIR)."""
    isa = isa or IsaSpec.load_default()
    sku = isa.get_sku(sku_name)
    l1_kb = int(sku["l1_kb"])
    l1_max_lines = (l1_kb * 1024) // L1_LINE_BYTES
    eff_sku_sha = sku_sha256 if sku_sha256 else getattr(isa, "sku_canonical_sha256", "")
    eff_isa_sha = isa_sha256 if isa_sha256 else getattr(isa, "isa_canonical_sha256", "")

    plans = plan_tiling(
        subgraph,
        tensors,
        sku,
        sku_name=sku_name,
        cost_cache=cost_cache,
        ca_preset=ca_preset,
        sku_sha256=eff_sku_sha,
        isa_sha256=eff_isa_sha,
        cost_cache_warnings=cost_cache_warnings,
        cost_cache_summary=cost_cache_summary,
    )
    wgt_layout = pack_weights_for_subgraph(subgraph, plans, tensors, data)
    ddr_allocs, arena_size = allocate_ddr_arena(subgraph, tensors, plans)
    ddr_map: Dict[str, BufferAlloc] = {ba.tensor_name: ba for ba in ddr_allocs}

    l1_alloc = L1ArenaAllocator(l1_kb=l1_kb, num_bank_groups=COMMON_PARAMS["L1_BANK_GROUPS"])
    bg_lines = l1_alloc.bg_lines
    groups = _group_execution_nodes(plans)
    lut_seq = _prescan_lut_sequence(subgraph, plans, groups)
    lut_bank_alloc = LutSramBankAllocator(lut_seq)
    lut_step = 0

    tiles: List[TileSpec] = []
    loops: List[LoopSpec] = []
    agus: List[AguSpec] = []
    global_tile_idx = 0

    for is_strip_group, grp in groups:
        if is_strip_group:
            m_chunks = plans[grp[0]].m_chunks
            for m_idx in range(m_chunks):
                for node_idx in grp:
                    node = subgraph.nodes[node_idx]
                    plan = plans[node_idx]
                    l1_alloc.reset_unpinned()
                    family = get_op_family(plan.op_kind)
                    role_specs, role_tensors = _bind_node_role_tensors(node, plan)
                    x_name = role_tensors.get("a", role_tensors.get("in_0", node.inputs[0]))
                    out_name = role_tensors.get("out", node.outputs[0])
                    act_zp = _resolve_act_zp(node, tensors, x_name)
                    relu_zp = _resolve_relu_zp(node, tensors, out_name)
                    m_valid = min(plan.m_tile, plan.m_total - m_idx * plan.m_tile)

                    demand = _query_node_resources(
                        family,
                        node,
                        plan,
                        tensors,
                        role_tensors,
                        act_zp=act_zp,
                        relu_zp=relu_zp,
                        m_valid=m_valid if not family.get_trait(node.attrs).uses_acc else None,
                        n_valid=plan.n_total if not family.get_trait(node.attrs).uses_acc else None,
                    )
                    pinned_roles: Dict[str, L1Slice] = {}
                    if plan.cascade_in_l1 and l1_alloc.is_pinned(x_name):
                        pinned_roles["a"] = l1_alloc.get_pinned(x_name)

                    rem_budget = l1_alloc.remaining_budget(
                        resident_lut_const_ids=lut_bank_alloc.resident_const_ids
                    )
                    role_slots = l1_alloc.alloc_for_resource_demand(
                        demand,
                        pinned_roles=pinned_roles,
                        pair_allocator=_alloc_pair,
                        budget=rem_budget,
                        op_kind=plan.op_kind,
                        resize_cfg=node.attrs if plan.op_kind == "resize_int8" else None,
                    )
                    tile_l1_bufs = {role: pair[0] for role, pair in role_slots.items()}
                    if plan.cascade_out_l1 and "out" in tile_l1_bufs:
                        l1_alloc.pin_slice(out_name, tile_l1_bufs["out"], refcount=1)

                    cur_lut_alloc: Optional[LutAllocation] = None
                    if plan.op_kind == "silu_lut_int8":
                        cid = str((node.attrs or {}).get("lut_const_id", "")).strip()
                        if cid:
                            cur_lut_alloc = lut_bank_alloc.allocate(cid, step=lut_step, tile_idx=global_tile_idx)
                            lut_step += 1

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
                        lut_alloc=cur_lut_alloc,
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

        # Standard single-node lowering
        node_idx = grp[0]
        node = subgraph.nodes[node_idx]
        plan = plans[node_idx]
        l1_alloc.reset_unpinned()
        family = get_op_family(plan.op_kind)
        role_specs, role_tensors = _bind_node_role_tensors(node, plan)
        x_name = role_tensors.get("a", role_tensors.get("in_0", node.inputs[0]))
        out_name = role_tensors.get("out", node.outputs[0])
        act_zp = _resolve_act_zp(node, tensors, x_name)
        relu_zp = _resolve_relu_zp(node, tensors, out_name)
        res_en = bool(node.attrs.get("res_add_en", False))

        demand = _query_node_resources(
            family,
            node,
            plan,
            tensors,
            role_tensors,
            act_zp=act_zp,
            relu_zp=relu_zp,
        )

        is_multi_out = (plan.m_chunks * plan.n_chunks) >= 2
        eff_order = plan.loop_order if (demand.uses_acc and plan.k_chunks == 1 and plan.loop_order in ("MN", "NM")) else "MN"

        use_pinned_a = (plan.cascade_in_l1 or plan.shared_l1_in) and l1_alloc.is_pinned(x_name)
        pinned_roles = {"a": l1_alloc.get_pinned(x_name)} if use_pinned_a else {}
        rem_budget = l1_alloc.remaining_budget(
            resident_lut_const_ids=lut_bank_alloc.resident_const_ids
        )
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
            op_kind=plan.op_kind,
            resize_cfg=node.attrs if plan.op_kind == "resize_int8" else None,
        )

        if not is_multi_out and plan.cascade_out_l1 and "out" in role_slots:
            l1_alloc.pin_slice(out_name, role_slots["out"][0], refcount=max(1, plan.shared_l1_refcount))
        if plan.shared_l1_keep and plan.shared_l1_refcount > 0 and "a" in role_slots:
            l1_alloc.pin_slice(x_name, role_slots["a"][0], refcount=plan.shared_l1_refcount)

        if demand.uses_acc and plan.k_chunks == 1 and eff_order == "NM":
            tile_coords = [(m_idx, n_idx) for n_idx in range(plan.n_chunks) for m_idx in range(plan.m_chunks)]
        else:
            tile_coords = [(m_idx, n_idx) for m_idx in range(plan.m_chunks) for n_idx in range(plan.n_chunks)]

        keep_shared_a = plan.shared_l1_keep or (use_pinned_a and l1_alloc.pin_refcount(x_name) > 1)

        for local_tile_idx, (m_idx, n_idx) in enumerate(tile_coords):
            tile_slot = (local_tile_idx & 1) if demand.uses_acc else 0
            tile_l1_bufs = {role: pair[tile_slot] for role, pair in role_slots.items()}
            cur_lut_alloc = None
            if plan.op_kind == "silu_lut_int8":
                cid = str((node.attrs or {}).get("lut_const_id", "")).strip()
                if cid:
                    cur_lut_alloc = lut_bank_alloc.allocate(cid, step=lut_step, tile_idx=global_tile_idx)
                    lut_step += 1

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
                lut_alloc=cur_lut_alloc,
            )
            tiles.append(spec)
            if lp is not None:
                loops.append(lp)
            if ag is not None:
                agus.append(ag)
            global_tile_idx += 1

        if use_pinned_a:
            l1_alloc.release_pin(x_name)

    output_offsets = {ba.tensor_name: ba.ext_offset_bytes for ba in ddr_allocs if ba.ext_base_id == 5}
    sched_ir = ScheduleIR(
        subgraph_id=subgraph.subgraph_id,
        tiles=tiles,
        ddr_allocs=ddr_allocs,
        loops=loops,
        agus=agus,
        output_offsets=output_offsets,
    )
    sched_ir.validate_outputs()
    return sched_ir, wgt_layout, arena_size
