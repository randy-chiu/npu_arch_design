"""3.2b Contract-Driven Graph-Level Joint Tiling DP, 4D NHWC+Halo, OPT-I2-L1-XBG & --cost-cache Planner.

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §3.2.3, §3.2.4, §3.2.5, §3.3, §4.2, §4.2.3, §4.3
Contracts: sw/compiler/ir/op_contract.py, sw/common/shape_key.py, sw/kernels/registry.py, sw/kernels/base.py, sw/kernels/tactic_cost_cache.py, sw/compiler/ir/graph_ir.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sw.common.shape_key import canonical_op_kind
from sw.compiler.ir.graph_ir import OpNode, Subgraph, TensorDesc
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS, SKUS
from sw.compiler.ir.op_contract import (
    LUT_NUM_BANKS,
    ResourceDemand,
    TacticBudget,
    TacticEnv,
    TacticProposal,
    TensorShapeSpec,
)
from sw.compiler.ir.schedule_ir import ACC_BANK_BYTES, L1Slice
from sw.compiler.isa_spec import CompilerError
from sw.kernels.registry import KERNEL_REGISTRY, get_op_family
from sw.kernels.tactic_cost_cache import (
    TacticCostCache,
    get_default_isa_sha256,
    get_default_sku_sha256,
)

from .cost_model import (
    AXI_STARTUP_CYC,
    K0,
    L1_LINE_BYTES,
    M0,
    N0,
    CostCacheInput,
    ceil_div,
    estimate_t_tma_ld,
    evaluate_op_tactics,
    resolve_cost_cache,
)

# GraphIR op_type -> 3.1 OpFamily op_kind mapping (unknown op_types fall through to KERNEL_REGISTRY)
OP_TYPE_TO_KIND: Dict[str, str] = {
    "Linear": "gemm_int8",
    "BiasAdd": "bias_add_int8",
    "Relu": "relu_int8",
    "ResidualAdd": "residual_add_int8",
    "Conv2D": "conv2d_int8",
    "DWConv": "dwconv_int8",
    "MaxPool2d": "maxpool2d_int8",
    "Resize": "resize_int8",
    "VecSfuLut": "silu_lut_int8",
    "Concat": "concat_int8",
}

VISION_4D_OP_KINDS = frozenset(
    {"conv2d_int8", "dwconv_int8", "maxpool2d_int8", "resize_int8", "silu_lut_int8", "concat_int8"}
)
STENCIL_IM2COL_OP_KINDS = frozenset({"conv2d_int8", "dwconv_int8", "maxpool2d_int8"})

# Hardware Im2Col & 4 KB IBUF_A hard bounds (§3.2.5)
IM2COL_MAX_OUT_PIX = 128
IM2COL_MAX_IC_BYTES = 256
IBUF_A_MAX_KT_BYTES = 256

_DP_TOP_K = 16
_STRIP_M_CANDIDATES: Tuple[int, ...] = (16, 32, 48, 64, 96, 128)
_STRIP_H_CANDIDATES: Tuple[int, ...] = (1, 2, 4, 8, 16)


def align_up(a: int, m: int) -> int:
    return ((a + m - 1) // m) * m


def _parse_hw_pair(val: Any, default: Tuple[int, int] = (1, 1)) -> Tuple[int, int]:
    if val is None:
        return default
    if isinstance(val, int) and not isinstance(val, bool):
        return (int(val), int(val))
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return (int(val[0]), int(val[1]))
    return default


def _parse_pads_4(val: Any) -> Tuple[int, int, int, int]:
    if val is None:
        return (0, 0, 0, 0)
    if isinstance(val, int) and not isinstance(val, bool):
        p = int(val)
        return (p, p, p, p)
    if isinstance(val, (tuple, list)):
        if len(val) == 2:
            return (int(val[0]), int(val[0]), int(val[1]), int(val[1]))
        if len(val) == 4:
            return (int(val[0]), int(val[1]), int(val[2]), int(val[3]))
    return (0, 0, 0, 0)


def compute_spatial_input_tile_hw(
    h_tile: int,
    w_tile: int,
    *,
    kernel_hw: Tuple[int, int] = (3, 3),
    strides: Tuple[int, int] = (1, 1),
    dilations: Tuple[int, int] = (1, 1),
) -> Tuple[int, int]:
    """Closed-form 4D spatial input window for tile `(H_tile, W_tile)` (§3.2.5):

        H_in,tile = (H_tile - 1) * S_h + (K_h - 1) * D_h + 1
        W_in,tile = (W_tile - 1) * S_w + (K_w - 1) * D_w + 1
    """
    kh, kw = kernel_hw
    sh, sw = strides
    dh, dw = dilations
    h_in_tile = (max(1, int(h_tile)) - 1) * sh + (kh - 1) * dh + 1
    w_in_tile = (max(1, int(w_tile)) - 1) * sw + (kw - 1) * dw + 1
    return (h_in_tile, w_in_tile)


def compute_strip_halo_overlap(kernel_h: int, *, stride_h: int = 1, dil_h: int = 1) -> int:
    """Longitudinal H-strip halo overlap rows `max(0, (K_h - 1) * D_h + 1 - S_h)` (§3.2.5)."""
    return max(0, (int(kernel_h) - 1) * int(dil_h) + 1 - int(stride_h))


def compute_spatial_halo(
    kernel_hw: Tuple[int, int],
    *,
    strides: Tuple[int, int] = (1, 1),
    pads: Tuple[int, int, int, int] = (0, 0, 0, 0),
    dilations: Tuple[int, int] = (1, 1),
) -> Dict[str, Tuple[int, int]]:
    """Compute `TensorShapeSpec.halo` receptive-field borders `(before, after)` for H/W axes (§3.2.5)."""
    kh, kw = kernel_hw
    pt, _pb, pl, _pr = pads
    dh, dw = dilations
    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1
    halo: Dict[str, Tuple[int, int]] = {}
    if eff_kh > 1:
        r_t = min(pt, eff_kh - 1) if pt > 0 else (eff_kh // 2)
        r_b = max(0, eff_kh - 1 - r_t)
        halo["H"] = (r_t, r_b)
    else:
        halo["H"] = (0, 0)
    if eff_kw > 1:
        r_l = min(pl, eff_kw - 1) if pl > 0 else (eff_kw // 2)
        r_r = max(0, eff_kw - 1 - r_l)
        halo["W"] = (r_l, r_r)
    else:
        halo["W"] = (0, 0)
    return halo


def _is_conv_1x1_fastpath(node: OpNode) -> bool:
    attrs = node.attrs or {}
    kh, kw = _parse_hw_pair(attrs.get("kernel_hw"), (1, 1))
    sh, sw = _parse_hw_pair(attrs.get("strides"), (1, 1))
    pt, pb, pl, pr = _parse_pads_4(attrs.get("pads"))
    dh, dw = _parse_hw_pair(attrs.get("dilations"), (1, 1))
    return (
        kh == 1 and kw == 1 and sh == 1 and sw == 1
        and pt == 0 and pb == 0 and pl == 0 and pr == 0
        and dh == 1 and dw == 1
        and not bool(attrs.get("force_im2col", False))
    )


def _supports_l1_cascade_input(op_kind: str, node: OpNode) -> bool:
    """Im2Col ops (non-1x1 Conv2D, DWConv, MaxPool2d) read external DDR directly and cannot consume L1 input."""
    if op_kind == "conv2d_int8":
        return _is_conv_1x1_fastpath(node)
    if op_kind in ("dwconv_int8", "maxpool2d_int8"):
        return False
    return True


def resolve_op_kind(op_type: str) -> str:
    """Resolve GraphIR OpNode.op_type to its registered 3.1 OpFamily op_kind (supports zero-intrusion registration)."""
    op_kind = OP_TYPE_TO_KIND.get(op_type)
    if op_kind is not None:
        return op_kind
    if op_type in KERNEL_REGISTRY:
        return op_type
    try:
        canon = canonical_op_kind(op_type)
        if canon in KERNEL_REGISTRY:
            return canon
    except ValueError:
        pass
    raise CompilerError("E_FE_UNSUPPORTED_OP", "scheduler", f"Unsupported op_type={op_type!r}")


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
    cascade_strip_axis: Optional[str] = None
    shared_l1_in: bool = False
    shared_l1_keep: bool = False
    shared_l1_refcount: int = 0
    h_tile: int = 0
    w_tile: int = 0
    ic_tile: int = 0
    xbg_weight_resident: bool = False
    halo_h: Tuple[int, int] = (0, 0)
    halo_w: Tuple[int, int] = (0, 0)


def _can_fit_single_gemm_tile(
    m_cap: int,
    n_cap: int,
    k_cap: int,
    bg_lines: int,
    l1_max_lines: int,
    bias_en: bool,
    res_en: bool,
    per_ch: bool,
    *,
    op_kind: Optional[str] = None,
) -> bool:
    """Query 3.1 OpFamily.resources() to check if a single 1x1x1 macro-tile fits in ACC & 4-BG L1."""
    resolved_kind = op_kind or OP_TYPE_TO_KIND["Linear"]
    demand = get_op_family(resolved_kind).resources(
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


def _infer_tensor_dims(
    td: TensorDesc,
    role: str,
    *,
    is_weight: bool,
    has_k_reduction: bool,
    is_nhwc: bool = False,
) -> Tuple[Tuple[str, int], ...]:
    shape = td.shape
    rank = len(shape)
    if rank == 2:
        if has_k_reduction:
            if role == "a":
                return (("M", int(shape[0])), ("K", int(shape[1])))
            if role == "b" or is_weight:
                return (("K", int(shape[0])), ("N", int(shape[1])))
        return (("M", int(shape[0])), ("N", int(shape[1])))
    if rank == 1:
        return (("N", int(shape[0])),)
    if rank == 4:
        if is_nhwc or td.layout == "NHWC":
            return (("N", int(shape[0])), ("H", int(shape[1])), ("W", int(shape[2])), ("C", int(shape[3])))
        return (("N_batch", int(shape[0])), ("H", int(shape[1])), ("W", int(shape[2])), ("C", int(shape[3])))
    if rank == 3:
        return (("B", int(shape[0])), ("M", int(shape[1])), ("N", int(shape[2])))
    return tuple((f"D{idx}", int(sz)) for idx, sz in enumerate(shape))


def _build_tactic_env(
    node: OpNode,
    op_kind: str,
    tensors: Dict[str, TensorDesc],
    sku: Dict[str, Any],
    sku_name: str,
    *,
    budget: Optional[TacticBudget] = None,
    consumer_count_out: int = 1,
    external_tile_constraints: Optional[Dict[str, int]] = None,
    pinned_inputs: Optional[Dict[str, L1Slice]] = None,
    cascade_in_l1: bool = False,
    cascade_out_l1: bool = False,
    ca_preset: str = "asic",
    sku_sha256: str = "",
    isa_sha256: str = "",
    lut_bank_state: Optional[Tuple[Optional[str], ...]] = None,
) -> TacticEnv:
    family = get_op_family(op_kind)
    trait = family.get_trait(node.attrs)
    layout_spec = family.layout_dtype()
    has_k_red = "K" in trait.reduction_axes
    role_spec_map = {rs.role: rs for rs in trait.role_specs}
    bound_roles = family.bind_roles(node.inputs, node.outputs, node.attrs)

    attrs = dict(node.attrs)
    halo_a: Dict[str, Tuple[int, int]] = {}
    if op_kind in STENCIL_IM2COL_OP_KINDS:
        kh_kw = _parse_hw_pair(attrs.get("kernel_hw"), (3, 3))
        st_hw = _parse_hw_pair(attrs.get("strides"), (1, 1))
        pads_4 = _parse_pads_4(attrs.get("pads"))
        dil_hw = _parse_hw_pair(attrs.get("dilations"), (1, 1))
        halo_a = compute_spatial_halo(kh_kw, strides=st_hw, pads=pads_4, dilations=dil_hw)

    tensor_shapes: Dict[str, TensorShapeSpec] = {}
    for role, t_name in bound_roles.items():
        if t_name not in tensors:
            continue
        td = tensors[t_name]
        rs = role_spec_map.get(role)
        is_wgt = bool(rs.is_weight) if rs is not None else (role == "b")
        layout = (
            layout_spec.output_layout
            if (rs is not None and rs.direction == "out")
            else layout_spec.input_layouts.get(role, td.layout or "ND")
        )
        is_nhwc = (layout == "NHWC") and (len(td.shape) == 4)
        dims = _infer_tensor_dims(td, role, is_weight=is_wgt, has_k_reduction=has_k_red, is_nhwc=is_nhwc)
        tensor_shapes[role] = TensorShapeSpec(
            name=t_name,
            dims=dims,
            dtype=td.dtype,
            layout=layout,
            halo=halo_a if (role == "a" and halo_a) else {},
            cascadable_strip_axes=trait.cascadable_strip_axes if is_nhwc else (),
        )

    in0_td = tensors[node.inputs[0]]
    out_td = tensors[node.outputs[0]]
    m_total = 0
    k_total = 1
    n_total = 0
    if len(in0_td.shape) == 2:
        if has_k_red and len(node.inputs) >= 2 and len(tensors[node.inputs[1]].shape) == 2:
            m_total, k_total = int(in0_td.shape[0]), int(in0_td.shape[1])
            _, n_total = int(tensors[node.inputs[1]].shape[0]), int(tensors[node.inputs[1]].shape[1])
        else:
            m_total, n_total = int(in0_td.shape[0]), int(in0_td.shape[1])
            k_total = 1
    elif len(in0_td.shape) == 4 and op_kind in (VISION_4D_OP_KINDS | {"relu_int8", "bias_add_int8", "residual_add_int8"}):
        n_b, in_h, in_w, in_c = (int(in0_td.shape[0]), int(in0_td.shape[1]), int(in0_td.shape[2]), int(in0_td.shape[3]))
        _, out_h, out_w, out_c = (int(out_td.shape[0]), int(out_td.shape[1]), int(out_td.shape[2]), int(out_td.shape[3]))
        m_total = out_h * out_w
        n_total = out_c
        if op_kind == "conv2d_int8":
            kh, kw = _parse_hw_pair(attrs.get("kernel_hw"), (3, 3))
            k_total = kh * kw * in_c
            attrs.setdefault("N", n_b)
            attrs.setdefault("H", in_h)
            attrs.setdefault("W", in_w)
            attrs.setdefault("C", in_c)
            attrs.setdefault("OC", out_c)
            attrs.setdefault("OH", out_h)
            attrs.setdefault("OW", out_w)
        elif op_kind in ("dwconv_int8", "maxpool2d_int8"):
            kh, kw = _parse_hw_pair(attrs.get("kernel_hw"), (3, 3))
            k_total = kh * kw
            attrs.setdefault("N", n_b)
            attrs.setdefault("H", in_h)
            attrs.setdefault("W", in_w)
            attrs.setdefault("C", in_c)
            attrs.setdefault("OH", out_h)
            attrs.setdefault("OW", out_w)
        elif op_kind == "resize_int8":
            k_total = 1
            attrs.setdefault("N", n_b)
            attrs.setdefault("H", in_h)
            attrs.setdefault("W", in_w)
            attrs.setdefault("C", in_c)
            attrs.setdefault("OH", out_h)
            attrs.setdefault("OW", out_w)
        elif op_kind == "concat_int8":
            k_total = 1
            attrs.setdefault("N", n_b)
            attrs.setdefault("H", out_h)
            attrs.setdefault("W", out_w)
            if "channels" not in attrs:
                attrs["channels"] = tuple(int(tensors[inp].shape[-1]) for inp in node.inputs if inp in tensors)
            attrs.setdefault("axis", 3)
        else:
            k_total = 1
            attrs.setdefault("N", n_b)
            attrs.setdefault("H", out_h)
            attrs.setdefault("W", out_w)
            attrs.setdefault("C", out_c)
    else:
        # Generalized N-D tensor (e.g. external registered custom OpFamily): leave M/K/N as 0 if absent
        for spec in tensor_shapes.values():
            if m_total == 0:
                m_total = spec.axis_size("M", 0)
            if n_total == 0:
                n_total = spec.axis_size("N", 0)
            if has_k_red and k_total == 1:
                k_sz = spec.axis_size("K", 0)
                if k_sz > 0:
                    k_total = k_sz

    if "act_zp" in node.attrs:
        act_zp = int(node.attrs["act_zp"])
    elif in0_td.quant is not None and in0_td.quant.zero_point:
        act_zp = int(in0_td.quant.zero_point[0])
    else:
        act_zp = 0
    if out_td.quant is not None and out_td.quant.zero_point:
        relu_zp = int(out_td.quant.zero_point[0])
    else:
        relu_zp = int(node.attrs.get("relu_zp", 0))
    wgt_dtype = (
        tensors[node.inputs[1]].dtype
        if len(node.inputs) > 1 and (has_k_red or op_kind in ("conv2d_int8", "dwconv_int8")) and node.inputs[1] in tensors
        else in0_td.dtype
    )
    eff_lut_state = lut_bank_state if lut_bank_state is not None else (None,) * LUT_NUM_BANKS
    eff_budget = budget if budget is not None else TacticBudget.from_sku_params(
        sku, resident_lut_const_ids=tuple(c for c in eff_lut_state if c)
    )
    eff_sku_sha = sku_sha256 if sku_sha256 else get_default_sku_sha256()
    eff_isa_sha = isa_sha256 if isa_sha256 else get_default_isa_sha256()
    return TacticEnv(
        sku_name=sku_name,
        sku_params=sku,
        m_total=m_total,
        k_total=k_total,
        n_total=n_total,
        act_dtype=in0_td.dtype,
        wgt_dtype=wgt_dtype,
        out_dtype=out_td.dtype,
        bias_en=bool(node.attrs.get("bias_en", False)),
        res_add_en=bool(node.attrs.get("res_add_en", False)),
        per_channel=int(node.attrs.get("quant_gran", 0)) == 1,
        cascade_in_l1=cascade_in_l1,
        cascade_out_l1=cascade_out_l1,
        relu_zp=relu_zp,
        tensor_shapes=tensor_shapes,
        op_attrs=attrs,
        budget=eff_budget,
        external_tile_constraints=dict(external_tile_constraints or {}),
        pinned_inputs=dict(pinned_inputs or {}),
        consumer_count_out=consumer_count_out,
        act_zp=act_zp,
        ca_preset=ca_preset or "asic",
        sku_sha256=eff_sku_sha,
        isa_sha256=eff_isa_sha,
        lut_bank_state=eff_lut_state,
    )


def _apply_small_layer_guard(proposals: List[TacticProposal]) -> List[TacticProposal]:
    """3.2b anti-fragmentation guard: preserve 1x1x1 single-macro unless explicit CA cache overrides."""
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
            return eligible
    return proposals


def _filter_vision_im2col_bounds(op_kind: str, node: OpNode, proposals: List[TacticProposal]) -> List[TacticProposal]:
    """Enforce Phase 2A-2 Im2Col hardware limits: out_pix_cnt <= 128, ic_tile_bytes <= 256, IBUF_A K_t <= 256 (§3.2.5)."""
    if op_kind not in STENCIL_IM2COL_OP_KINDS:
        return proposals
    is_1x1 = (op_kind == "conv2d_int8") and _is_conv_1x1_fastpath(node)
    valid: List[TacticProposal] = []
    for p in proposals:
        if op_kind == "maxpool2d_int8" and p.tactic_id == "maxpool2d_sppf_5x5_sep":
            valid.append(p)
            continue
        if p.m_tile > IM2COL_MAX_OUT_PIX:
            continue
        ic_t = int(p.tile_axes.get("IC", p.tile_axes.get("C", p.n_tile)))
        if ic_t > IM2COL_MAX_IC_BYTES:
            continue
        if op_kind == "conv2d_int8" and not is_1x1 and p.k_tile > IBUF_A_MAX_KT_BYTES:
            continue
        valid.append(p)
    return valid if valid else proposals


def _check_xbg_3x3_weight_residency(
    op_kind: str,
    prop: TacticProposal,
    env: TacticEnv,
) -> bool:
    """Check whether a Conv2D proposal qualifies for OPT-I2-L1-XBG cross-BG1/2/3 weight residency (§3.2.5)."""
    if op_kind != "conv2d_int8":
        return False
    b_bd = prop.resources.l1_buffers.get("b")
    if b_bd is not None and b_bd.pong_bank_group is not None and b_bd.pong_bank_group != b_bd.bank_group:
        return True
    if prop.loop_order == "NM" and prop.n_chunks == 1:
        total_w_lines = b_bd.lines * prop.k_chunks if b_bd is not None else 0
        bg_lines = env.budget.avail_l1_bg_lines[1] if env.budget is not None else 2048
        out_bd = prop.resources.l1_buffers.get("out")
        out_lines = out_bd.lines if out_bd is not None else 0
        if 0 < total_w_lines <= (3 * bg_lines - out_lines):
            return True
    return False


def _proposal_to_tile_plan(node: OpNode, env: TacticEnv, prop: TacticProposal) -> TilePlan:
    a_spec = env.tensor_shapes.get("a")
    halo_h = a_spec.halo_for("H") if a_spec is not None else (0, 0)
    halo_w = a_spec.halo_for("W") if a_spec is not None else (0, 0)
    h_tile = int(prop.tile_axes.get("H", 0))
    w_tile = int(prop.tile_axes.get("W", 0))
    ic_tile = int(prop.tile_axes.get("IC", 0))
    xbg_res = _check_xbg_3x3_weight_residency(prop.op_kind, prop, env)
    return TilePlan(
        node_name=node.name,
        op_kind=prop.op_kind,
        m_total=env.m_total,
        n_total=env.n_total,
        k_total=env.k_total,
        m_tile=prop.m_tile,
        n_tile=prop.n_tile,
        k_tile=prop.k_tile,
        m_chunks=prop.m_chunks,
        n_chunks=prop.n_chunks,
        k_chunks=prop.k_chunks,
        loop_order=prop.loop_order,
        tactic_id=prop.tactic_id,
        cost_source=prop.pipe_cycles.cost_source,
        h_tile=h_tile,
        w_tile=w_tile,
        ic_tile=ic_tile,
        xbg_weight_resident=xbg_res,
        halo_h=halo_h,
        halo_w=halo_w,
    )


def _select_best_proposal(
    node_name: str,
    op_kind: str,
    env: TacticEnv,
    cost_cache: Optional[CostCacheInput] = None,
    *,
    warnings_out: Optional[List[str]] = None,
    cost_cache_summary: Optional[Dict[str, Any]] = None,
) -> TacticProposal:
    proposals = evaluate_op_tactics(
        op_kind,
        env,
        cost_cache=cost_cache,
        filter_by_budget=True,
        warnings_out=warnings_out,
        cost_cache_summary=cost_cache_summary,
    )
    if not proposals:
        l1_kb = int(env.sku_params.get("l1_kb", 0))
        raise CompilerError(
            "E_SCH_L1_OOM",
            "scheduler",
            f"No feasible tactic for {node_name!r} ({op_kind}, {env.shape_key}) within L1={l1_kb}KB",
        )
    return _apply_small_layer_guard(proposals)[0]


def _choose_op_tile(
    node: OpNode,
    op_kind: str,
    env: TacticEnv,
    *,
    cost_cache: Optional[CostCacheInput] = None,
) -> TilePlan:
    best = _select_best_proposal(node.name, op_kind, env, cost_cache=cost_cache)
    return _proposal_to_tile_plan(node, env, best)


def _choose_vec_tile(
    node: OpNode,
    op_kind: str,
    m: int,
    n: int,
    sku: Dict[str, Any],
    *,
    sku_name: Optional[str] = None,
    cost_cache: Optional[CostCacheInput] = None,
) -> TilePlan:
    """Contract-driven entry point for non-ACC VEC ops (delegates to 3.1 OpFamily.query_tactics)."""
    resolved_sku = _infer_sku_name(sku, sku_name)
    env = TacticEnv(
        sku_name=resolved_sku,
        sku_params=sku,
        m_total=m,
        k_total=1,
        n_total=n,
        budget=TacticBudget.from_sku_params(sku),
    )
    return _choose_op_tile(node, op_kind, env, cost_cache=cost_cache)


def _l1_row_stride_lines(plan: TilePlan, node: OpNode, role: str) -> int:
    """Query 3.1 OpFamily.resources() to obtain the exact L1 row stride (lines/row) for `role`."""
    family = get_op_family(plan.op_kind)
    trait = family.get_trait(node.attrs)
    m_val = min(plan.m_tile, plan.m_total) if plan.m_chunks > 1 else plan.m_total
    n_val = min(plan.n_tile, plan.n_total) if plan.n_chunks > 1 else plan.n_total
    demand = family.resources(
        plan.m_tile,
        plan.k_tile,
        plan.n_tile,
        k_chunks=plan.k_chunks,
        bias_en=bool(node.attrs.get("bias_en", False)),
        res_add_en=bool(node.attrs.get("res_add_en", False)),
        per_channel=int(node.attrs.get("quant_gran", 0)) == 1,
        double_buf=(plan.k_chunks >= 2),
        m_valid=m_val,
        n_valid=n_val,
    )
    if role not in demand.l1_buffers:
        return -1
    rows = align_up(plan.m_tile, M0) if trait.uses_acc else max(1, m_val)
    return demand.l1_buffers[role].lines // max(1, rows)


def _proposal_row_stride_lines(prop: TacticProposal, node: OpNode, m_total: int, n_total: int, role: str) -> int:
    family = get_op_family(prop.op_kind)
    trait = family.get_trait(node.attrs)
    if trait.uses_acc:
        rows = align_up(prop.m_tile, M0)
    else:
        m_val = min(prop.m_tile, m_total) if prop.m_chunks > 1 else m_total
        rows = max(1, m_val)
    if role == "out" and prop.strip_row_stride_lines > 0 and role not in prop.resources.l1_buffers:
        return prop.strip_row_stride_lines
    if role not in prop.resources.l1_buffers:
        return -1
    return prop.resources.l1_buffers[role].lines // max(1, rows)


def _fits_cascaded_pair_budget(
    base_budget: TacticBudget,
    p_cur: TacticProposal,
    p_nxt: TacticProposal,
) -> bool:
    """Verify p_nxt fits in remaining 6-dim on-chip budget while p_cur's output slice stays pinned in L1."""
    if "out" not in p_cur.resources.l1_buffers or "a" not in p_nxt.resources.l1_buffers:
        return False
    out_bd = p_cur.resources.l1_buffers["out"]
    pinned_bg = out_bd.bank_group % 4
    pinned_lines = out_bd.effective_lines if out_bd.effective_lines > 0 else out_bd.lines
    rem_bg = list(base_budget.avail_l1_bg_lines)
    if rem_bg[pinned_bg] < pinned_lines:
        return False
    rem_bg[pinned_bg] -= pinned_lines
    rem_budget = TacticBudget(
        avail_l1_bg_lines=(rem_bg[0], rem_bg[1], rem_bg[2], rem_bg[3]),
        avail_acc_banks=base_budget.avail_acc_banks,
        avail_lut_bytes=base_budget.avail_lut_bytes,
        avail_agu_slots=base_budget.avail_agu_slots,
        avail_hw_loop_levels=base_budget.avail_hw_loop_levels,
        avail_event_slots=base_budget.avail_event_slots,
        max_intra_events=base_budget.max_intra_events,
        avail_lut_banks=base_budget.avail_lut_banks,
        resident_lut_const_ids=base_budget.resident_lut_const_ids,
    )
    if p_nxt.resources.fits_budget(rem_budget, pinned_roles=("a",)):
        return True
    # Account for BG2 <-> BG0 conflict-free output swap when 'a' is pinned in BG2
    nxt_out = p_nxt.resources.l1_buffers.get("out")
    if nxt_out is not None and (nxt_out.bank_group % 4) == pinned_bg:
        swap_bg = 0 if pinned_bg == 2 else 2
        eff_out = nxt_out.effective_lines if nxt_out.effective_lines > 0 else nxt_out.lines
        adj_bg = list(p_nxt.resources.l1_bg_lines)
        adj_bg[pinned_bg] = max(0, adj_bg[pinned_bg] - eff_out)
        adj_bg[swap_bg] += eff_out
        adj_demand = ResourceDemand(
            l1_buffers=p_nxt.resources.l1_buffers,
            l1_total_lines=p_nxt.resources.l1_total_lines,
            l1_bg_lines=(adj_bg[0], adj_bg[1], adj_bg[2], adj_bg[3]),
            uses_acc=p_nxt.resources.uses_acc,
            acc_banks=p_nxt.resources.acc_banks,
            acc_bytes=p_nxt.resources.acc_bytes,
            lut_bytes=p_nxt.resources.lut_bytes,
            agu_slots=p_nxt.resources.agu_slots,
            srf_regs=p_nxt.resources.srf_regs,
            event_slots=p_nxt.resources.event_slots,
            hw_loop_levels=p_nxt.resources.hw_loop_levels,
            intra_event_count=p_nxt.resources.intra_event_count,
            used_events=p_nxt.resources.used_events,
            lut_const_id=p_nxt.resources.lut_const_id,
            lut_const_ids=p_nxt.resources.lut_const_ids,
        )
        return adj_demand.fits_budget(rem_budget, pinned_roles=("a",))
    return False


def _ddr_roundtrip_save_cycles(tensor_bytes: int, axi_bpc: int) -> int:
    """Cycles saved by eliminating one DDR write-back + DDR reload pair: 2 * (ceil(bytes/B_axi) + 16)."""
    return 2 * (ceil_div(tensor_bytes, axi_bpc) + AXI_STARTUP_CYC)


def _solve_chain_mode_a_and_c(
    chain: Sequence[int],
    nodes: Sequence[OpNode],
    envs: Sequence[TacticEnv],
    top_k: Sequence[List[TacticProposal]],
    tensors: Dict[str, TensorDesc],
    base_budget: TacticBudget,
    axi_bpc: int,
) -> Tuple[int, List[TacticProposal], List[bool]]:
    """Exact 1D DP over a cascadable chain selecting Mode A (1x1x1 L1 cascade) vs Mode C (DDR fallback).

    Returns (best_total_cycles, chosen_proposals, edge_cascaded_flags).
    """
    length = len(chain)
    dp: List[List[int]] = []
    parent: List[List[Tuple[int, bool]]] = []

    idx0 = chain[0]
    cands0 = top_k[idx0]
    dp.append([p.pipe_cycles.total_cycles for p in cands0])
    parent.append([(-1, False) for _ in cands0])

    for pos in range(1, length):
        i_prev = chain[pos - 1]
        i_cur = chain[pos]
        n_prev = nodes[i_prev]
        n_cur = nodes[i_cur]
        cands_prev = top_k[i_prev]
        cands_cur = top_k[i_cur]
        out_t = n_prev.outputs[0]
        edge_bytes = math.prod(tensors[out_t].shape)
        ddr_save = _ddr_roundtrip_save_cycles(edge_bytes, axi_bpc)

        row_dp: List[int] = []
        row_par: List[Tuple[int, bool]] = []
        for k_cur, p_cur in enumerate(cands_cur):
            best_cyc = 1 << 60
            best_prev = 0
            best_casc = False
            cur_cyc = p_cur.pipe_cycles.total_cycles
            for k_prev, p_prev in enumerate(cands_prev):
                prev_cyc = dp[pos - 1][k_prev]
                # Mode C: non-cascaded DDR fallback
                cand_c = prev_cyc + cur_cyc
                if cand_c < best_cyc:
                    best_cyc = cand_c
                    best_prev = k_prev
                    best_casc = False

                # Mode A: 1x1x1 single-macro full-residency L1 cascade
                if (
                    p_prev.m_chunks == 1
                    and p_prev.n_chunks == 1
                    and p_cur.m_chunks == 1
                    and p_cur.n_chunks == 1
                    and p_cur.k_chunks == 1
                ):
                    s_prev = _proposal_row_stride_lines(p_prev, n_prev, envs[i_prev].m_total, envs[i_prev].n_total, "out")
                    s_cur = _proposal_row_stride_lines(p_cur, n_cur, envs[i_cur].m_total, envs[i_cur].n_total, "a")
                    if s_prev > 0 and s_prev == s_cur and _fits_cascaded_pair_budget(base_budget, p_prev, p_cur):
                        cand_a = prev_cyc + cur_cyc - ddr_save
                        if cand_a < best_cyc:
                            best_cyc = cand_a
                            best_prev = k_prev
                            best_casc = True
            row_dp.append(best_cyc)
            row_par.append((best_prev, best_casc))
        dp.append(row_dp)
        parent.append(row_par)

    last_best_k = min(range(len(dp[-1])), key=lambda k: dp[-1][k])
    best_total = dp[-1][last_best_k]

    chosen_idx = [0] * length
    edge_casc = [False] * (length - 1)
    cur_k = last_best_k
    for pos in range(length - 1, -1, -1):
        chosen_idx[pos] = cur_k
        if pos > 0:
            prev_k, is_casc = parent[pos][cur_k]
            edge_casc[pos - 1] = is_casc
            cur_k = prev_k

    chosen_props = [top_k[chain[pos]][chosen_idx[pos]] for pos in range(length)]
    return best_total, chosen_props, edge_casc


def _try_solve_chain_mode_b(
    chain: Sequence[int],
    nodes: Sequence[OpNode],
    op_kinds: Sequence[str],
    envs: Sequence[TacticEnv],
    tensors: Dict[str, TensorDesc],
    sku: Dict[str, Any],
    resolved_sku: str,
    base_budget: TacticBudget,
    axi_bpc: int,
    consumer_cnt: Dict[str, int],
    cost_cache: Optional[TacticCostCache],
    *,
    ca_preset: str = "asic",
    sku_sha256: str = "",
    isa_sha256: str = "",
) -> Optional[Tuple[int, List[TacticProposal], str]]:
    """Evaluate Mode B (Multi-Tile M-Strip or 4D H-Strip+Halo Cascade) over `chain` (§4.2.3)."""
    if len(chain) < 2:
        return None

    # Branch 1: 2D M-strip cascading
    m_total = envs[chain[0]].m_total
    all_m_strip = m_total > M0 and all(
        "M" in get_op_family(op_kinds[idx]).get_trait(nodes[idx].attrs).cascadable_strip_axes
        and envs[idx].m_total == m_total
        for idx in chain
    )
    if all_m_strip:
        m_cap = align_up(m_total, M0)
        strip_cands = [ms for ms in _STRIP_M_CANDIDATES if ms < m_cap and ceil_div(m_total, ms) >= 2]
        if strip_cands:
            acc_node_count = sum(1 for idx in chain if get_op_family(op_kinds[idx]).get_trait(nodes[idx].attrs).uses_acc)
            best_result: Optional[Tuple[int, List[TacticProposal], str]] = None

            for m_strip in strip_cands:
                per_node_props: List[TacticProposal] = []
                feasible = True
                for pos, idx in enumerate(chain):
                    node = nodes[idx]
                    ok = op_kinds[idx]
                    env_strip = _build_tactic_env(
                        node,
                        ok,
                        tensors,
                        sku,
                        resolved_sku,
                        budget=base_budget,
                        consumer_count_out=consumer_cnt.get(node.outputs[0], 1),
                        external_tile_constraints={"M": m_strip},
                        ca_preset=ca_preset,
                        sku_sha256=sku_sha256,
                        isa_sha256=isa_sha256,
                    )
                    props = evaluate_op_tactics(ok, env_strip, cost_cache=cost_cache, filter_by_budget=True)
                    valid = [
                        p
                        for p in props
                        if p.m_tile == m_strip
                        and p.m_chunks >= 2
                        and p.n_chunks == 1
                        and p.strip_axis == "M"
                        and (pos == 0 or p.k_chunks == 1)
                    ]
                    if not valid:
                        feasible = False
                        break
                    per_node_props.append(valid[0])

                if not feasible:
                    continue

                total_ddr_save = 0
                for pos in range(len(chain) - 1):
                    i_cur = chain[pos]
                    i_nxt = chain[pos + 1]
                    p_cur = per_node_props[pos]
                    p_nxt = per_node_props[pos + 1]
                    if p_cur.strip_row_stride_lines != p_nxt.strip_row_stride_lines:
                        feasible = False
                        break
                    s_cur = _proposal_row_stride_lines(p_cur, nodes[i_cur], envs[i_cur].m_total, envs[i_cur].n_total, "out")
                    s_nxt = _proposal_row_stride_lines(p_nxt, nodes[i_nxt], envs[i_nxt].m_total, envs[i_nxt].n_total, "a")
                    if s_cur <= 0 or s_cur != s_nxt or not _fits_cascaded_pair_budget(base_budget, p_cur, p_nxt):
                        feasible = False
                        break
                    edge_bytes = math.prod(tensors[nodes[i_cur].outputs[0]].shape)
                    total_ddr_save += _ddr_roundtrip_save_cycles(edge_bytes, axi_bpc)

                if not feasible:
                    continue

                mode_b_cycles = 0
                for idx, p in zip(chain, per_node_props):
                    mode_b_cycles += p.pipe_cycles.total_cycles
                    if acc_node_count >= 2 and p.resources.uses_acc and p.loop_order == "NM" and p.m_chunks > 1:
                        b_lines = p.resources.l1_buffers["b"].lines
                        b_bytes = b_lines * L1_LINE_BYTES
                        mode_b_cycles += (p.m_chunks - 1) * estimate_t_tma_ld(b_bytes, axi_bpc)
                mode_b_cycles -= total_ddr_save

                if best_result is None or mode_b_cycles < best_result[0]:
                    best_result = (mode_b_cycles, per_node_props, "M")
            return best_result

    # Branch 2: 4D NHWC H-strip cascading (with Halo overlap preservation, §4.2.3)
    all_h_strip = all(
        "H" in get_op_family(op_kinds[idx]).get_trait(nodes[idx].attrs).cascadable_strip_axes
        and "out" in envs[idx].tensor_shapes
        and envs[idx].tensor_shapes["out"].is_nhwc_4d
        for idx in chain
    )
    if not all_h_strip:
        return None
    _, out_h0, out_w0, _ = envs[chain[0]].tensor_shapes["out"].nhwc_dims
    if out_h0 <= 1:
        return None
    if not all(envs[idx].tensor_shapes["out"].nhwc_dims[1:3] == (out_h0, out_w0) for idx in chain):
        return None

    best_h_res: Optional[Tuple[int, List[TacticProposal], str]] = None
    for h_strip in _STRIP_H_CANDIDATES:
        if h_strip >= out_h0 or ceil_div(out_h0, h_strip) < 2:
            continue
        pix_strip = h_strip * out_w0
        if pix_strip > IM2COL_MAX_OUT_PIX:
            continue
        per_node_props = []
        feasible = True
        for pos, idx in enumerate(chain):
            node = nodes[idx]
            ok = op_kinds[idx]
            if pos > 0 and not _supports_l1_cascade_input(ok, node):
                feasible = False
                break
            env_strip = _build_tactic_env(
                node,
                ok,
                tensors,
                sku,
                resolved_sku,
                budget=base_budget,
                consumer_count_out=consumer_cnt.get(node.outputs[0], 1),
                external_tile_constraints={"H": h_strip, "M": pix_strip},
                cascade_in_l1=(pos > 0),
                cascade_out_l1=(pos < len(chain) - 1),
                ca_preset=ca_preset,
                sku_sha256=sku_sha256,
                isa_sha256=isa_sha256,
            )
            props = evaluate_op_tactics(ok, env_strip, cost_cache=cost_cache, filter_by_budget=True)
            valid = [
                p
                for p in props
                if p.m_tile == pix_strip and p.m_chunks >= 2 and p.n_chunks == 1 and p.strip_axis == "H"
            ]
            if not valid:
                feasible = False
                break
            per_node_props.append(valid[0])

        if not feasible:
            continue

        total_ddr_save = 0
        for pos in range(len(chain) - 1):
            i_cur = chain[pos]
            i_nxt = chain[pos + 1]
            p_cur = per_node_props[pos]
            p_nxt = per_node_props[pos + 1]
            s_cur = _proposal_row_stride_lines(p_cur, nodes[i_cur], envs[i_cur].m_total, envs[i_cur].n_total, "out")
            s_nxt = _proposal_row_stride_lines(p_nxt, nodes[i_nxt], envs[i_nxt].m_total, envs[i_nxt].n_total, "a")
            if s_cur <= 0 or s_cur != s_nxt or not _fits_cascaded_pair_budget(base_budget, p_cur, p_nxt):
                feasible = False
                break
            edge_bytes = math.prod(tensors[nodes[i_cur].outputs[0]].shape)
            total_ddr_save += _ddr_roundtrip_save_cycles(edge_bytes, axi_bpc)

        if not feasible:
            continue

        mode_b_cycles = sum(p.pipe_cycles.total_cycles for p in per_node_props) - total_ddr_save
        if best_h_res is None or mode_b_cycles < best_h_res[0]:
            best_h_res = (mode_b_cycles, per_node_props, "H")
    return best_h_res


def _apply_multi_consumer_shared_l1(
    subgraph: Subgraph,
    tensors: Dict[str, TensorDesc],
    mutable: List[TilePlan],
    base_budget: TacticBudget,
    bg_lines: int,
    consumer_cnt: Dict[str, int],
    sg_outs: set[str],
) -> None:
    """Pin single-copy activation tensors in L1 across >=2 primary-slot ('a') consumers when feasible."""
    producer_of: Dict[str, int] = {}
    a_consumers_of: Dict[str, List[int]] = {}
    for i, node in enumerate(subgraph.nodes):
        for o in node.outputs:
            producer_of[o] = i
        if node.inputs:
            a_consumers_of.setdefault(node.inputs[0], []).append(i)

    for t_name, c_indices in a_consumers_of.items():
        if len(c_indices) < 2:
            continue
        td = tensors.get(t_name)
        if td is None or td.is_const:
            continue

        uses_acc_set = set()
        strides = set()
        a_lines_set = set()
        eligible = True
        for ci in c_indices:
            p = mutable[ci]
            node = subgraph.nodes[ci]
            if (
                p.cascade_in_l1
                or p.cascade_strip_axis is not None
                or p.m_chunks != 1
                or p.k_chunks != 1
                or not _supports_l1_cascade_input(p.op_kind, node)
            ):
                eligible = False
                break
            fam = get_op_family(p.op_kind)
            trait = fam.get_trait(node.attrs)
            demand = fam.resources(
                p.m_tile,
                p.k_tile,
                p.n_tile,
                k_chunks=p.k_chunks,
                bias_en=bool(node.attrs.get("bias_en", False)),
                res_add_en=bool(node.attrs.get("res_add_en", False)),
                per_channel=int(node.attrs.get("quant_gran", 0)) == 1,
                double_buf=(p.k_chunks >= 2),
            )
            if "a" not in demand.l1_buffers:
                eligible = False
                break
            a_lines = demand.l1_buffers["a"].lines
            if a_lines > bg_lines // 2:
                eligible = False
                break
            rem_bg = list(base_budget.avail_l1_bg_lines)
            rem_bg[0] = max(0, rem_bg[0] - a_lines)
            rem_budget = TacticBudget(
                avail_l1_bg_lines=(rem_bg[0], rem_bg[1], rem_bg[2], rem_bg[3]),
                avail_acc_banks=base_budget.avail_acc_banks,
                avail_lut_bytes=base_budget.avail_lut_bytes,
                avail_agu_slots=base_budget.avail_agu_slots,
                avail_hw_loop_levels=base_budget.avail_hw_loop_levels,
                avail_event_slots=base_budget.avail_event_slots,
                max_intra_events=base_budget.max_intra_events,
                avail_lut_banks=base_budget.avail_lut_banks,
                resident_lut_const_ids=base_budget.resident_lut_const_ids,
            )
            if not demand.fits_budget(rem_budget, pinned_roles=("a",)):
                eligible = False
                break
            stride_a = _l1_row_stride_lines(p, node, "a")
            if stride_a <= 0:
                eligible = False
                break
            uses_acc_set.add(trait.uses_acc)
            strides.add(stride_a)
            a_lines_set.add(a_lines)

        if not eligible or len(uses_acc_set) != 1 or len(strides) != 1 or len(a_lines_set) != 1:
            continue

        a_stride = next(iter(strides))
        if t_name in producer_of and t_name not in sg_outs and consumer_cnt.get(t_name, 0) == len(c_indices):
            p_idx = producer_of[t_name]
            p_prod = mutable[p_idx]
            prod_trait = get_op_family(p_prod.op_kind).get_trait(subgraph.nodes[p_idx].attrs)
            if (
                prod_trait.cascadable_out
                and p_prod.m_chunks == 1
                and p_prod.n_chunks == 1
                and p_prod.cascade_strip_axis is None
                and _l1_row_stride_lines(p_prod, subgraph.nodes[p_idx], "out") == a_stride
            ):
                mutable[p_idx] = replace(
                    p_prod,
                    cascade_out_l1=True,
                    shared_l1_refcount=len(c_indices),
                )
                for ci in c_indices:
                    mutable[ci] = replace(mutable[ci], cascade_in_l1=True, shared_l1_in=True)
                continue

        i0 = c_indices[0]
        mutable[i0] = replace(
            mutable[i0],
            shared_l1_keep=True,
            shared_l1_refcount=len(c_indices) - 1,
        )
        for ci in c_indices[1:]:
            mutable[ci] = replace(mutable[ci], shared_l1_in=True)


def plan_tiling(
    subgraph: Subgraph,
    tensors: Dict[str, TensorDesc],
    sku: Dict[str, Any],
    *,
    sku_name: Optional[str] = None,
    cost_cache: Optional[CostCacheInput] = None,
    ca_preset: str = "asic",
    sku_sha256: str = "",
    isa_sha256: str = "",
    budget: Optional[TacticBudget] = None,
    cost_cache_warnings: Optional[List[str]] = None,
    cost_cache_summary: Optional[Dict[str, Any]] = None,
) -> List[TilePlan]:
    """Solve graph-level joint Tiling DP (Mode A / Mode B M&H-strip / Mode C DDR), 4D NHWC+Halo & --cost-cache."""
    resolved_sku = _infer_sku_name(sku, sku_name)
    eff_sku_sha = sku_sha256 if sku_sha256 else get_default_sku_sha256()
    eff_isa_sha = isa_sha256 if isa_sha256 else get_default_isa_sha256()
    eff_preset = ca_preset or "asic"
    base_budget = budget if budget is not None else TacticBudget.from_sku_params(sku)
    axi_bpc = int(sku["axi_data_bits"]) // 8
    l1_max_lines = (int(sku["l1_kb"]) * 1024) // L1_LINE_BYTES
    bg_lines = l1_max_lines // COMMON_PARAMS["L1_BANK_GROUPS"]

    resolved_cache = resolve_cost_cache(
        cost_cache,
        sku_name=resolved_sku,
        sku_sha256=eff_sku_sha,
        isa_sha256=eff_isa_sha,
        ca_preset=eff_preset,
        warnings_out=cost_cache_warnings,
        summary_out=cost_cache_summary,
    )

    consumer_cnt: Dict[str, int] = {}
    for node in subgraph.nodes:
        for inp in node.inputs:
            consumer_cnt[inp] = consumer_cnt.get(inp, 0) + 1
    sg_outs = set(subgraph.outputs)

    # Track resident 8-bank LUT_SRAM state across VecSfuLut nodes for accurate Tier-2 tactic pricing
    sim_lut_banks: List[Optional[str]] = [None] * LUT_NUM_BANKS

    op_kinds: List[str] = []
    envs: List[TacticEnv] = []
    top_k: List[List[TacticProposal]] = []
    for node in subgraph.nodes:
        ok = resolve_op_kind(node.op_type)
        env = _build_tactic_env(
            node,
            ok,
            tensors,
            sku,
            resolved_sku,
            budget=base_budget,
            consumer_count_out=consumer_cnt.get(node.outputs[0], 1),
            ca_preset=eff_preset,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
            lut_bank_state=tuple(sim_lut_banks),
        )
        props = evaluate_op_tactics(
            ok,
            env,
            cost_cache=resolved_cache,
            filter_by_budget=True,
            warnings_out=cost_cache_warnings,
            cost_cache_summary=cost_cache_summary,
        )
        props = _filter_vision_im2col_bounds(ok, node, props)
        if not props:
            l1_kb = int(sku.get("l1_kb", 0))
            raise CompilerError(
                "E_SCH_L1_OOM",
                "scheduler",
                f"No feasible tactic for {node.name!r} ({ok}, {env.shape_key}) within L1={l1_kb}KB",
            )
        guarded = _apply_small_layer_guard(props)
        op_kinds.append(ok)
        envs.append(env)
        top_k.append(guarded[:_DP_TOP_K])

        if ok == "silu_lut_int8":
            lut_cid = (node.attrs or {}).get("lut_const_id")
            if isinstance(lut_cid, str) and lut_cid.strip() and lut_cid not in sim_lut_banks:
                for b_i in range(LUT_NUM_BANKS):
                    if sim_lut_banks[b_i] is None:
                        sim_lut_banks[b_i] = lut_cid
                        break

    # Partition nodes into maximal cascadable linear chains
    n_nodes = len(subgraph.nodes)
    mutable: List[Optional[TilePlan]] = [None] * n_nodes
    i = 0
    while i < n_nodes:
        chain = [i]
        while chain[-1] + 1 < n_nodes:
            u = chain[-1]
            v = u + 1
            n_cur = subgraph.nodes[u]
            n_nxt = subgraph.nodes[v]
            out_t = n_cur.outputs[0]
            cur_trait = get_op_family(op_kinds[u]).get_trait(n_cur.attrs)
            nxt_trait = get_op_family(op_kinds[v]).get_trait(n_nxt.attrs)
            if (
                cur_trait.cascadable_out
                and nxt_trait.cascadable_in
                and _supports_l1_cascade_input(op_kinds[v], n_nxt)
                and out_t not in sg_outs
                and consumer_cnt.get(out_t, 0) == 1
                and len(n_nxt.inputs) >= 1
                and n_nxt.inputs[0] == out_t
            ):
                chain.append(v)
            else:
                break

        if len(chain) == 1:
            u = chain[0]
            mutable[u] = _proposal_to_tile_plan(subgraph.nodes[u], envs[u], top_k[u][0])
        else:
            ac_cost, ac_props, ac_edges = _solve_chain_mode_a_and_c(
                chain, subgraph.nodes, envs, top_k, tensors, base_budget, axi_bpc
            )
            use_mode_b = False
            mode_b_props: List[TacticProposal] = []
            mode_b_axis = "M"
            if not all(ac_edges):
                mb = _try_solve_chain_mode_b(
                    chain,
                    subgraph.nodes,
                    op_kinds,
                    envs,
                    tensors,
                    sku,
                    resolved_sku,
                    base_budget,
                    axi_bpc,
                    consumer_cnt,
                    resolved_cache,
                    ca_preset=eff_preset,
                    sku_sha256=eff_sku_sha,
                    isa_sha256=eff_isa_sha,
                )
                if mb is not None and mb[0] < ac_cost:
                    use_mode_b = True
                    mode_b_props = mb[1]
                    mode_b_axis = mb[2]

            if use_mode_b:
                for pos, idx in enumerate(chain):
                    base_plan = _proposal_to_tile_plan(subgraph.nodes[idx], envs[idx], mode_b_props[pos])
                    mutable[idx] = replace(
                        base_plan,
                        cascade_in_l1=(pos > 0),
                        cascade_out_l1=(pos < len(chain) - 1),
                        cascade_strip_axis=mode_b_axis,
                    )
            else:
                for pos, idx in enumerate(chain):
                    base_plan = _proposal_to_tile_plan(subgraph.nodes[idx], envs[idx], ac_props[pos])
                    mutable[idx] = replace(
                        base_plan,
                        cascade_in_l1=(pos > 0 and ac_edges[pos - 1]),
                        cascade_out_l1=(pos < len(chain) - 1 and ac_edges[pos]),
                    )
        i = chain[-1] + 1

    resolved_plans: List[TilePlan] = [p for p in mutable if p is not None]
    _apply_multi_consumer_shared_l1(
        subgraph,
        tensors,
        resolved_plans,
        base_budget,
        bg_lines,
        consumer_cnt,
        sg_outs,
    )
    return resolved_plans
