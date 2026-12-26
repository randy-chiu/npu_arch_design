"""DwConvInt8Kernel (op_kind='dwconv_int8') — Phase 2A-2 Depthwise Conv with mandatory INT32 (INT64-fused) VEC_FMA.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §2.2, §3.1, §3.2, §3.3, §4.5, §4.5.1, §4.5.2
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/common/shape_key.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sw.common.hw_cost_primitives import (
    TILE_CTRL_OVERHEAD_CYC,
    estimate_t_tma_ld,
    estimate_t_tma_st,
)
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.schedule_ir import TensorBinding, TileSpec

from .base import (
    L1_LINE_BYTES,
    SCALAR_BASE,
    BufferDemand,
    FusionShardingSpec,
    KernelExtraConfig,
    KernelOp,
    KernelSegment,
    KernelValidationError,
    LayoutDtypeSpec,
    MicroKernelTemplate,
    OpTrait,
    PipeCycleBreakdown,
    ResourceDemand,
    SyncAnchor,
    TacticEnv,
    TacticProposal,
    TensorRoleSpec,
    agu_alias,
    agu_init_l1,
    agu_step,
    ceil_div,
    cfg_seti,
    dtype_bytes,
    dtype_from_name,
    loop_begin,
    loop_end,
    make_resource_demand,
    movi,
    pack_csr_im2col_fmap,
    pack_csr_im2col_kernel,
    pack_csr_im2col_tile,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    pack_csr_vec_shape,
    register_tactic,
    set_event,
    tma_load_2d_lit,
    tma_load_im2col,
    tma_store_2d_lit,
    validate_segment_events,
    vec_add,
    vec_cast,
    vec_fma,
    vec_max,
    vec_sub,
    wait_event,
)
from .tactic_cost_cache import TacticCostCache


def _extract_dw_cfg(spec: TileSpec, cfg: KernelExtraConfig) -> Dict[str, Any]:
    raw = dict((spec.extra or {}).get("im2col_cfg", {}))
    kh = int(raw.get("kh", 3))
    kw = int(raw.get("kw", 3))
    sh = int(raw.get("stride_h", 1))
    sw = int(raw.get("stride_w", 1))
    pt = int(raw.get("pad_top", 1 if kh == 3 else 0))
    pb = int(raw.get("pad_bottom", 1 if kh == 3 else 0))
    pl = int(raw.get("pad_left", 1 if kw == 3 else 0))
    pr = int(raw.get("pad_right", 1 if kw == 3 else 0))
    dh = int(raw.get("dil_h", 1))
    dw = int(raw.get("dil_w", 1))
    out_pix_cnt = int(raw.get("out_pix_cnt", cfg.m_valid))
    c_tile = int(raw.get("ic_tile_bytes", cfg.n_valid))
    in_c = int(raw.get("in_c", c_tile))
    out_c = int(raw.get("out_c", in_c))
    groups = int(raw.get("groups", (spec.extra or {}).get("groups", in_c)))
    out_w = int(raw.get("out_w", max(1, out_pix_cnt)))
    in_h = int(raw.get("in_h", max(1, ceil_div(out_pix_cnt, out_w) * sh + (kh - 1) * dh)))
    in_w = int(raw.get("in_w", max(1, out_w * sw + (kw - 1) * dw)))
    oh_start = int(raw.get("oh_start", 0))
    ow_start = int(raw.get("ow_start", 0))
    oh_off = int(raw.get("oh_off", 0))
    ic_tile_off = int(raw.get("ic_tile_off", 0))
    fmap_ext_off32 = int(raw.get("fmap_ext_off32", cfg.ext_offsets.get("a", 0)))
    accum_dtype = str((spec.extra or {}).get("accum_dtype", "INT32")).strip().upper()
    return {
        "in_h": in_h,
        "in_w": in_w,
        "in_c": in_c,
        "out_c": out_c,
        "groups": groups,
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
        "oh_off": oh_off,
        "out_pix_cnt": out_pix_cnt,
        "c_tile": c_tile,
        "ic_tile_off": ic_tile_off,
        "fmap_ext_off32": fmap_ext_off32,
        "accum_dtype": accum_dtype,
    }


class DwConvInt8Kernel(MicroKernelTemplate):
    """Phase 2A-2 Depthwise Conv2D micro-kernel: Im2Col(out_layout=1) -> VEC_CAST(->INT32) -> VEC_FMA(INT32, sat=1)."""

    op_kind = "dwconv_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        attrs = op_attrs or {}
        bias_present = True if ("bias_en" not in attrs) else bool(attrs["bias_en"])
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={
                "N": "elementwise",
                "H": "stencil",
                "W": "stencil",
                "C": "elementwise",
                "KH": "reduction",
                "KW": "reduction",
            },
            splittable_axes=("H", "W", "C"),
            reduction_axes=("KH", "KW"),
            online_reduction_mode="none",
            uses_acc=False,
            supported_ranks=(4,),
            cascadable_in=True,
            cascadable_out=True,
            role_specs=(
                TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("b", "in", input_index=1, is_weight=True, l1_bg=1),
                TensorRoleSpec(
                    "bias",
                    "in",
                    input_index=2 if bias_present else None,
                    is_weight=True,
                    optional=True,
                    l1_bg=1,
                ),
                TensorRoleSpec("scale", "in", input_index=None, is_weight=True, optional=True, l1_bg=1),
                TensorRoleSpec("zp", "in", input_index=None, is_weight=True, optional=True, l1_bg=1),
                TensorRoleSpec("rescale_scratch", "scratch", optional=True, l1_bg=0),
                TensorRoleSpec("x_i32", "scratch", optional=False, l1_bg=3),
                TensorRoleSpec("acc_i32", "scratch", optional=False, l1_bg=2),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("H",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"a": "NHWC", "b": "NHWC", "bias": "1D"},
            output_layout="NHWC",
            supported_dtypes=(
                ("INT8", "INT8", "INT32"),
                ("INT8", "INT8", "INT8"),
                ("INT8", "INT8", "UINT8"),
                ("INT8", "INT8", "FP16"),
                ("UINT8", "INT8", "INT32"),
                ("UINT8", "INT8", "UINT8"),
                ("UINT8", "INT8", "INT8"),
                ("UINT8", "INT8", "FP16"),
                ("INT8", "INT32", "INT32"),
                ("INT8", "INT32", "INT8"),
                ("INT8", "INT32", "UINT8"),
                ("INT8", "INT32", "FP16"),
                ("UINT8", "INT32", "INT32"),
                ("UINT8", "INT32", "UINT8"),
            ),
            weight_pack_format="DW_TAP_MAJOR_INT32",
            has_weight_packer=False,
        )

    def resources(
        self,
        m_tile: int,
        k_tile: int,
        n_tile: int,
        *,
        k_chunks: int = 1,
        bias_en: bool = False,
        res_add_en: bool = False,
        per_channel: bool = False,
        double_buf: bool = False,
        m_valid: Optional[int] = None,
        n_valid: Optional[int] = None,
        act_zp: int = 0,
        relu_zp: int = 0,
        taps: int = 9,
        out_dtype: str = "INT32",
    ) -> ResourceDemand:
        out_pix = m_valid if m_valid is not None else m_tile
        c_t = n_valid if n_valid is not None else n_tile
        c_i8_lines = ceil_div(c_t, L1_LINE_BYTES)
        c_i32_lines = ceil_div(c_t * 4, L1_LINE_BYTES)
        out_lines = out_pix * ceil_div(c_t * dtype_bytes(out_dtype), L1_LINE_BYTES)
        bufs: Dict[str, BufferDemand] = {
            "a": BufferDemand(lines=taps * out_pix * c_i8_lines, bank_group=0),
            "b": BufferDemand(lines=taps * c_i32_lines, bank_group=1),
            "x_i32": BufferDemand(lines=out_pix * c_i32_lines, bank_group=3),
            "acc_i32": BufferDemand(lines=out_pix * c_i32_lines, bank_group=2),
        }
        if bias_en:
            bufs["bias"] = BufferDemand(lines=c_i32_lines, bank_group=1)
        if per_channel:
            c_i16_lines = ceil_div(c_t * 2, L1_LINE_BYTES)
            bufs["scale"] = BufferDemand(lines=c_i16_lines, bank_group=1)
            bufs["zp"] = BufferDemand(lines=c_i16_lines, bank_group=1)
        if out_dtype in ("INT8", "UINT8"):
            # Dedicated 3-row INT32 rescaling scratch (scale_i32, zp_i32, t_row) — never aliases a/b/scale/zp
            bufs["rescale_scratch"] = BufferDemand(lines=3 * c_i32_lines, bank_group=0)
        if out_dtype != "INT32":
            bufs["out"] = BufferDemand(lines=out_lines, bank_group=3)
        return make_resource_demand(
            bufs,
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            lut_bytes=0,
            agu_slots=4,
            srf_regs=0,
            event_slots=(0, 1),
            intra_event_count=2,
            hw_loop_levels=2,
        )

    def resources_for_axes(
        self,
        tile_axes: Dict[str, int],
        chunk_axes: Dict[str, int],
        env: TacticEnv,
    ) -> ResourceDemand:
        attrs = env.op_attrs or {}
        kh_kw = attrs.get("kernel_hw", (3, 3))
        taps = int(kh_kw[0]) * int(kh_kw[1]) if isinstance(kh_kw, (tuple, list)) else int(kh_kw) ** 2
        out_pix = int(tile_axes.get("H", 4)) * int(tile_axes.get("W", 4)) if ("H" in tile_axes and "W" in tile_axes) else int(tile_axes.get("M", 16))
        c_t = int(tile_axes.get("C", tile_axes.get("N", 32)))
        return self.resources(
            out_pix,
            taps,
            c_t,
            bias_en=env.bias_en,
            per_channel=env.per_channel,
            act_zp=env.act_zp,
            taps=taps,
            out_dtype=env.out_dtype,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=(),
            ppu_epilogue_order=(),
            supported_sharding_modes=("NONE", "DP_H", "DP_C"),
            requires_cross_core_reduce=False,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        dw = _extract_dw_cfg(spec, cfg)
        if dw["accum_dtype"] != "INT32":
            raise KernelValidationError(
                "E_KRN_DTYPE_UNSUPPORTED",
                f"dwconv_int8 strictly mandates INT32 accumulation (INT64 hardware fusion) to avoid 3x3/5x5 overflow; "
                f"got accum_dtype={dw['accum_dtype']!r}",
            )
        if dw["groups"] != dw["in_c"] or dw["out_c"] != dw["in_c"]:
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID",
                f"dwconv_int8 requires groups == in_c == out_c, got groups={dw['groups']}, in_c={dw['in_c']}, out_c={dw['out_c']}",
            )
        if not (1 <= dw["out_pix_cnt"] <= 128):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR", f"out_pix_cnt={dw['out_pix_cnt']} out of [1..128]"
            )
        if not (1 <= dw["c_tile"] <= 256):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR", f"ic_tile_bytes={dw['c_tile']} out of [1..256]"
            )
        if not (0 <= dw["ow_start"] < dw["out_w"]):
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID", f"ow_start={dw['ow_start']} >= out_w={dw['out_w']}"
            )
        if dw["fmap_ext_off32"] < 0:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", f"Negative fmap_ext_off32={dw['fmap_ext_off32']}")

        for req in ("a", "b", "x_i32", "acc_i32"):
            if req not in spec.l1_bufs:
                raise KernelValidationError("E_KRN_BUF_MISSING", f"dwconv_int8 requires l1_bufs[{req!r}]")
        if spec.bias_en and "bias" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "bias_en=True requires l1_bufs['bias']")
        q = cfg.quant_cfg
        needs_rescale = (spec.out_dtype in ("INT8", "UINT8")) and (
            q.gran == 1 or q.shift_amt > 0 or q.scale_or_l1 != 1 or q.zp_or_l1 != 0
        )
        if needs_rescale and q.gran == 1:
            if "scale" not in spec.l1_bufs or "zp" not in spec.l1_bufs:
                raise KernelValidationError(
                    "E_KRN_BUF_MISSING",
                    "dwconv_int8 per-channel rescaling (quant_cfg.gran=1) requires l1_bufs['scale'] and l1_bufs['zp']",
                )
        if needs_rescale and not (0 <= q.shift_amt <= 47):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"dwconv_int8 shift_amt={q.shift_amt} out of [0..47]")
        if spec.out_dtype != "INT32" and "out" not in spec.l1_bufs:
            raise KernelValidationError(
                "E_KRN_BUF_MISSING", f"dwconv_int8 with out_dtype={spec.out_dtype!r} requires non-overlapping l1_bufs['out']"
            )

        # VEC_CAST unequal-width non-overlap check (a: 1B -> x_i32: 4B; acc_i32: 4B -> out: 1B/2B)
        if spec.l1_bufs["a"].base_line == spec.l1_bufs["x_i32"].base_line:
            raise KernelValidationError(
                "E_KRN_L1_OOB_OR_OVERLAP",
                "VEC_CAST (INT8/UINT8 -> INT32) forbids in-place overwrite between l1_bufs['a'] and l1_bufs['x_i32']",
            )
        if spec.out_dtype != "INT32" and "out" in spec.l1_bufs:
            if spec.l1_bufs["acc_i32"].base_line == spec.l1_bufs["out"].base_line:
                raise KernelValidationError(
                    "E_KRN_L1_OOB_OR_OVERLAP",
                    f"VEC_CAST (INT32 -> {spec.out_dtype}) forbids in-place overwrite between acc_i32 and out",
                )

        taps = dw["kh"] * dw["kw"]
        c_i8_lines = ceil_div(dw["c_tile"], L1_LINE_BYTES)
        c_i32_lines = ceil_div(dw["c_tile"] * 4, L1_LINE_BYTES)
        if spec.l1_bufs["a"].line_count < taps * dw["out_pix_cnt"] * c_i8_lines:
            raise KernelValidationError("E_KRN_L1_SIZE_SHORT", "l1_bufs['a'] too small for Im2Col flat taps")
        if spec.l1_bufs["b"].line_count < taps * c_i32_lines:
            raise KernelValidationError("E_KRN_L1_SIZE_SHORT", "l1_bufs['b'] too small for w_i32[taps, C_t]")
        if spec.l1_bufs["x_i32"].line_count < dw["out_pix_cnt"] * c_i32_lines:
            raise KernelValidationError("E_KRN_L1_SIZE_SHORT", "l1_bufs['x_i32'] too small")
        if spec.l1_bufs["acc_i32"].line_count < dw["out_pix_cnt"] * c_i32_lines:
            raise KernelValidationError("E_KRN_L1_SIZE_SHORT", "l1_bufs['acc_i32'] too small")
        if needs_rescale:
            if "rescale_scratch" not in spec.l1_bufs:
                raise KernelValidationError(
                    "E_KRN_BUF_MISSING",
                    "dwconv_int8 rescaling epilogue requires dedicated l1_bufs['rescale_scratch'] (>= 3*c_i32_lines); "
                    "reusing a/b/scale/zp is forbidden",
                )
            rs = spec.l1_bufs["rescale_scratch"]
            if rs.line_count < 3 * c_i32_lines:
                raise KernelValidationError(
                    "E_KRN_L1_SIZE_SHORT",
                    f"l1_bufs['rescale_scratch'] has {rs.line_count} < {3 * c_i32_lines} lines",
                )
            rs_lo, rs_hi = rs.base_line, rs.base_line + rs.line_count
            for other_role, other_sl in spec.l1_bufs.items():
                if other_role == "rescale_scratch":
                    continue
                o_lo, o_hi = other_sl.base_line, other_sl.base_line + other_sl.line_count
                if not (rs_hi <= o_lo or o_hi <= rs_lo):
                    raise KernelValidationError(
                        "E_KRN_L1_OOB_OR_OVERLAP",
                        f"l1_bufs['rescale_scratch'] [{rs_lo}, {rs_hi}) overlaps l1_bufs[{other_role!r}] [{o_lo}, {o_hi})",
                    )

        if spec.agu_slots and len(spec.agu_slots) < 4:
            raise KernelValidationError("E_KRN_AGU_INVALID", f"dwconv_int8 requires >= 4 AGU slots, got {len(spec.agu_slots)}")
        if not cfg.a_in_l1 and "a" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['a']")
        if not cfg.b_in_l1 and "b" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['b']")
        if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['out']")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        dw = _extract_dw_cfg(spec, cfg)
        ops: List[KernelOp] = []
        anchors: List[SyncAnchor] = []

        act_dt = dtype_from_name(spec.act_dtype)
        out_dt = dtype_from_name(spec.out_dtype)
        taps = dw["kh"] * dw["kw"]
        out_pix = dw["out_pix_cnt"]
        c_t = dw["c_tile"]
        c_i8_lines = ceil_div(c_t, L1_LINE_BYTES)
        c_i32_lines = ceil_div(c_t * 4, L1_LINE_BYTES)
        tap_stride_i8 = out_pix * c_i8_lines
        pad_byte = cfg.act_zp & 0xFF

        a_base = spec.l1_bufs["a"].base_line
        b_base = spec.l1_bufs["b"].base_line
        x_i32_base = spec.l1_bufs["x_i32"].base_line
        acc_i32_base = spec.l1_bufs["acc_i32"].base_line
        out_base = acc_i32_base if spec.out_dtype == "INT32" else spec.l1_bufs["out"].base_line

        agus = spec.agu_slots if len(spec.agu_slots) >= 4 else (0, 1, 2, 3)
        s0, s1, s2, s3 = agus[0], agus[1], agus[2], agus[3]

        ld_a_idx: Optional[int] = None
        ld_b_idx: Optional[int] = None
        ld_bias_idx: Optional[int] = None
        ld_scale_idx: Optional[int] = None
        ld_zp_idx: Optional[int] = None
        loaded = False

        # 1. TMA_LOAD_IM2COL(out_layout=1, pad_val=act_zp) -> BG0 [taps, out_pix, C_t]
        if not cfg.a_in_l1:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(act_dt)), "DW LD_A attr"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(dw["fmap_ext_off32"], c_i8_lines), "DW fmap_ext_off32"))
            ops.append(
                cfg_seti(
                    CsrId.CSR_TMA_LD_SHAPE,
                    pack_csr_tma_shape(taps * out_pix, c_t, pad_byte),
                    f"DW pad_val={pad_byte:#04x} (act_zp={cfg.act_zp})",
                )
            )
            ops.append(
                cfg_seti(
                    CsrId.CSR_IM2COL_FMAP,
                    pack_csr_im2col_fmap(dw["in_h"], dw["in_w"], dw["in_c"], int(act_dt), layout=0),
                    "DW Im2Col FMAP",
                )
            )
            ops.append(
                cfg_seti(
                    CsrId.CSR_IM2COL_KERNEL,
                    pack_csr_im2col_kernel(
                        dw["kh"],
                        dw["kw"],
                        dw["stride_h"],
                        dw["stride_w"],
                        dw["pad_top"],
                        dw["pad_bottom"],
                        dw["pad_left"],
                        dw["pad_right"],
                        dw["dil_h"],
                        dw["dil_w"],
                    ),
                    "DW Im2Col KERNEL",
                )
            )
            ops.append(
                cfg_seti(
                    CsrId.CSR_IM2COL_TILE,
                    pack_csr_im2col_tile(dw["out_w"], dw["oh_start"], dw["ow_start"], out_pix, c_t),
                    "DW Im2Col TILE",
                )
            )
            ld_a_idx = len(ops)
            ops.append(
                tma_load_im2col(
                    spec.ext_base_ids["a"],
                    a_base,
                    oh_off=dw["oh_off"],
                    ic_tile_off=dw["ic_tile_off"],
                    pad_en=1,
                    out_layout=1,
                    comment="DWConv TMA_LOAD_IM2COL(out_layout=1)",
                )
            )
            loaded = True

        # 2. Load pre-widened INT32 weights w_i32[taps, C_t] (+ optional bias_i32[C_t])
        if not cfg.b_in_l1:
            ext_stride_b = cfg.ext_strides_b.get("b", dw["in_c"] * 4)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT32), "DW LD w_i32"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(taps, c_t * 4, 0), "DW w_i32 shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_b, c_i32_lines), "DW w_i32 stride"))
            ld_b_idx = len(ops)
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["b"],
                    b_base,
                    cfg.ext_offsets.get("b", 0),
                    comment="DWConv LD w_i32",
                )
            )
            loaded = True

        if spec.bias_en and not cfg.bias_in_l1:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT32), "DW LD bias_i32"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, c_t * 4, 0), "DW bias_i32 shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(c_t * 4, c_i32_lines), "DW bias_i32 stride"))
            ld_bias_idx = len(ops)
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids.get("bias", spec.ext_base_ids.get("b", 0)),
                    spec.l1_bufs["bias"].base_line,
                    cfg.ext_offsets.get("bias", 0),
                    comment="DWConv LD bias_i32",
                )
            )
            loaded = True

        q = cfg.quant_cfg
        needs_rescale = (spec.out_dtype in ("INT8", "UINT8")) and (
            q.gran == 1 or q.shift_amt > 0 or q.scale_or_l1 != 1 or q.zp_or_l1 != 0
        )
        if needs_rescale and q.gran == 1 and not cfg.quant_l1_loaded:
            c_i16_lines = ceil_div(c_t * 2, L1_LINE_BYTES)
            for qrole in ("scale", "zp"):
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT16), f"DW LD {qrole}"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, c_t * 2, 0), f"DW {qrole} shape"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(c_t * 2, c_i16_lines), f"DW {qrole} stride"))
                q_idx = len(ops)
                if qrole == "scale":
                    ld_scale_idx = q_idx
                else:
                    ld_zp_idx = q_idx
                ops.append(
                    tma_load_2d_lit(
                        spec.ext_base_ids.get(qrole, spec.ext_base_ids.get("b", 0)),
                        spec.l1_bufs[qrole].base_line,
                        cfg.ext_offsets.get(qrole, 0),
                        comment=f"DWConv LD {qrole}",
                    )
                )
            loaded = True

        if loaded:
            e_t2v = cfg.events["tma_to_vec"]
            ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "DW inputs loaded"))
            ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait DW load"))

        # 3. Initialize acc_i32[0..out_pix-1] = bias_i32 (or 0 via S0)
        vec_start_idx = len(ops)
        ops.append(cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(rows=1, vec_len=c_t, row_stride_lines=0, row_bcast_en=0), "DW init acc_i32"))
        ops.append(agu_init_l1(s3, acc_i32_base, comment="AGU3 acc_i32 init"))
        ops.append(agu_step(s3, lvl=0, signed_step=c_i32_lines, comment="STEP3 acc_i32 init"))
        init_src1 = spec.l1_bufs["bias"].base_line if spec.bias_en else SCALAR_BASE
        init_scalar = 0 if spec.bias_en else 1
        ops.append(loop_begin(lvl=0, count=out_pix, end_pc_off=2, comment=f"DW init acc_i32 x{out_pix}"))
        ops.append(
            vec_add(
                agu_alias(s3),
                SCALAR_BASE,
                init_src1,
                dtype=DType.INT32,
                src1_scalar=init_scalar,
                sat_en=1,
                comment="acc_i32[p] = bias_i32 or 0",
            )
        )
        ops.append(loop_end(lvl=0, agu_update_mask=(1 << s3), comment="DW init loop end"))
        init_end_idx = len(ops) - 1

        # 4. Two-level nested HW loop: outer tap loop (lvl=0, cnt=taps) + inner pixel loop (lvl=1, cnt=out_pix)
        ops.append(agu_init_l1(s0, a_base, comment="AGU0 Im2Col tap"))
        ops.append(agu_step(s0, lvl=0, signed_step=tap_stride_i8, comment="STEP0 tap stride"))
        ops.append(agu_init_l1(s1, b_base, comment="AGU1 w_i32 tap"))
        ops.append(agu_step(s1, lvl=0, signed_step=c_i32_lines, comment="STEP1 w_i32 stride"))
        ops.append(agu_init_l1(s2, x_i32_base, reset_on_exit=1, reset_lvl=1, comment="AGU2 x_i32 pix"))
        ops.append(agu_step(s2, lvl=1, signed_step=c_i32_lines, comment="STEP2 x_i32 pix stride"))
        ops.append(agu_init_l1(s3, acc_i32_base, reset_on_exit=1, reset_lvl=1, comment="AGU3 acc_i32 pix"))
        ops.append(agu_step(s3, lvl=1, signed_step=c_i32_lines, comment="STEP3 acc_i32 pix stride"))

        ops.append(loop_begin(lvl=0, count=taps, end_pc_off=7, comment=f"DW outer tap loop x{taps}"))
        ops.append(
            cfg_seti(
                CsrId.CSR_VEC_SHAPE,
                pack_csr_vec_shape(rows=out_pix, vec_len=c_t, row_stride_lines=0, row_bcast_en=0),
                f"VEC_CAST {out_pix}x{c_t} -> INT32",
            )
        )
        ops.append(
            vec_cast(
                x_i32_base,
                agu_alias(s0),
                src_dtype=int(act_dt),
                dst_dtype=DType.INT32,
                round_mode=0,
                sat_en=1,
                comment="DW VEC_CAST(act->INT32)",
            )
        )
        ops.append(
            cfg_seti(
                CsrId.CSR_VEC_SHAPE,
                pack_csr_vec_shape(rows=1, vec_len=c_t, row_stride_lines=0, row_bcast_en=0),
                f"VEC_FMA 1x{c_t} INT32",
            )
        )
        ops.append(loop_begin(lvl=1, count=out_pix, end_pc_off=2, comment=f"DW inner pix loop x{out_pix}"))
        ops.append(
            vec_fma(
                agu_alias(s3),
                agu_alias(s2),
                agu_alias(s1),
                dtype=DType.INT32,
                src1_scalar=0,
                sat_en=1,
                comment="DW VEC_FMA(INT32, sat_en=1, INT64 fusion)",
            )
        )
        ops.append(loop_end(lvl=1, agu_update_mask=(1 << s2) | (1 << s3), comment="DW inner pix loop end"))
        vec_end_idx = len(ops)
        tap_loop_end_idx = vec_end_idx
        ops.append(loop_end(lvl=0, agu_update_mask=(1 << s0) | (1 << s1), comment="DW outer tap loop end"))

        # 5. Epilogue: INT32 direct output, exact VEC_INT32 per-channel/per-tensor rescaling, or raw VEC_CAST
        rescale_start_idx: Optional[int] = None
        rescale_end_idx: Optional[int] = None
        if spec.out_dtype != "INT32":
            if needs_rescale:
                # Dedicated non-overlapping 3-row INT32 scratch (scale_i32, zp_i32, t_row) — never touches a/b/scale/zp
                scratch_base = spec.l1_bufs["rescale_scratch"].base_line
                scale_i32_base = scratch_base
                zp_i32_base = scratch_base + c_i32_lines
                t_row_base = scratch_base + 2 * c_i32_lines
                rescale_start_idx = len(ops)

                s_neg1 = SCALAR_BASE + 4
                s_neg_unit = SCALAR_BASE + 5
                s_yinit = SCALAR_BASE + 6
                s_neg65536 = SCALAR_BASE + 7
                s_tmp_a = SCALAR_BASE + 8
                s_tmp_b = SCALAR_BASE + 9

                ops.append(movi(s_neg1, -1, comment="S4 = -1"))
                ops.append(
                    cfg_seti(
                        CsrId.CSR_VEC_SHAPE,
                        pack_csr_vec_shape(rows=1, vec_len=c_t, row_stride_lines=0, row_bcast_en=0),
                        f"DW rescale 1D prep vec_len={c_t}",
                    )
                )

                if q.gran == 1:
                    # Unpack UINT16 scale -> unsigned INT32[c_t] (exact for all 0..65535)
                    ops.append(movi(s_neg65536, -65536, comment="S7 = -65536 for u16 unpack"))
                    ops.append(
                        vec_cast(
                            scale_i32_base,
                            spec.l1_bufs["scale"].base_line,
                            src_dtype=DType.INT16,
                            dst_dtype=DType.INT32,
                            round_mode=0,
                            sat_en=1,
                            comment="DW scale INT16->INT32",
                        )
                    )
                    ops.append(vec_sub(t_row_base, SCALAR_BASE, scale_i32_base, dtype=DType.INT32, sat_en=1, comment="-scale_s16"))
                    ops.append(vec_max(t_row_base, t_row_base, SCALAR_BASE, dtype=DType.INT32, src1_scalar=1, comment="max(-scale, 0)"))
                    ops.append(vec_sub(t_row_base, SCALAR_BASE, t_row_base, dtype=DType.INT32, sat_en=1, comment="neg mask"))
                    ops.append(vec_max(t_row_base, t_row_base, s_neg1, dtype=DType.INT32, src1_scalar=1, comment="clamp -1"))
                    ops.append(
                        vec_fma(
                            scale_i32_base,
                            t_row_base,
                            s_neg65536,
                            dtype=DType.INT32,
                            src1_scalar=1,
                            sat_en=1,
                            comment="scale_u16 += 65536 if bit15==1",
                        )
                    )
                    ops.append(
                        vec_cast(
                            zp_i32_base,
                            spec.l1_bufs["zp"].base_line,
                            src_dtype=DType.INT16,
                            dst_dtype=DType.INT32,
                            round_mode=0,
                            sat_en=1,
                            comment="DW zp INT16->INT32",
                        )
                    )
                else:
                    ops.append(movi(s_tmp_a, q.scale_or_l1 & 0xFFFF, comment="S8 = per-tensor scale_u16"))
                    ops.append(vec_add(scale_i32_base, SCALAR_BASE, s_tmp_a, dtype=DType.INT32, src1_scalar=1, sat_en=1, comment="bcast scale"))
                    zp_s16 = q.zp_or_l1 if q.zp_or_l1 < 32768 else (q.zp_or_l1 - 65536)
                    ops.append(movi(s_tmp_b, zp_s16, comment="S9 = per-tensor zp_i16"))
                    ops.append(vec_add(zp_i32_base, SCALAR_BASE, s_tmp_b, dtype=DType.INT32, src1_scalar=1, sat_en=1, comment="bcast zp"))

                # Choose exact 9-bit y in [-256, 255] with eff_shift <= 23 (0-ULP for shift<=23, <=1 ULP for shift>23)
                shift_amt = q.shift_amt
                pre_shift = max(0, shift_amt - 23)
                eff_shift = shift_amt - pre_shift

                if pre_shift > 0:
                    # 1D binary search once over C channels: scale_eff = floor((scale + 2^(pre_shift-1)) / 2^pre_shift)
                    # Uses x_i32_base (row 0) temporarily as s_eff accumulator, then copies back to scale_i32_base
                    s_eff_base = x_i32_base
                    ops.append(vec_add(s_eff_base, SCALAR_BASE, SCALAR_BASE, dtype=DType.INT32, src1_scalar=1, sat_en=1, comment="s_eff = 0"))
                    p_unit = 1 << pre_shift
                    p_half = 1 << (pre_shift - 1)
                    ops.append(movi(s_neg_unit, -p_unit, comment=f"S5 = -2^{pre_shift}"))
                    top_bit = max(0, 16 - pre_shift)
                    for bit in range(top_bit, -1, -1):
                        step_s = 1 << bit
                        c_s = (p_half + 1) - step_s * p_unit
                        ops.append(movi(s_tmp_a, c_s, comment=f"pre_shift c_const bit={bit}"))
                        ops.append(movi(s_tmp_b, -step_s, comment=f"pre_shift -step={-step_s}"))
                        ops.append(vec_add(t_row_base, SCALAR_BASE, s_tmp_a, dtype=DType.INT32, src1_scalar=1, sat_en=1, comment="t = c_s"))
                        ops.append(vec_fma(t_row_base, s_eff_base, s_neg_unit, dtype=DType.INT32, src1_scalar=1, sat_en=1, comment="t -= s_eff*2^p"))
                        ops.append(vec_add(t_row_base, t_row_base, scale_i32_base, dtype=DType.INT32, sat_en=1, comment="t += scale"))
                        ops.append(vec_max(t_row_base, t_row_base, SCALAR_BASE, dtype=DType.INT32, src1_scalar=1))
                        ops.append(vec_sub(t_row_base, SCALAR_BASE, t_row_base, dtype=DType.INT32, sat_en=1))
                        ops.append(vec_max(t_row_base, t_row_base, s_neg1, dtype=DType.INT32, src1_scalar=1))
                        ops.append(vec_fma(s_eff_base, t_row_base, s_tmp_b, dtype=DType.INT32, src1_scalar=1, sat_en=1))
                    ops.append(vec_add(scale_i32_base, SCALAR_BASE, s_eff_base, dtype=DType.INT32, sat_en=1, comment="scale_i32 = s_eff"))

                # Preload scalar constants for 9-bit exact INT64-fused binary search outside pixel loop
                unit = 1 << eff_shift
                half = (1 << (eff_shift - 1)) if eff_shift > 0 else 0
                steps = (256, 128, 64, 32, 16, 8, 4, 2, 1)
                ops.append(movi(s_neg_unit, -unit, comment=f"S5 = -2^{eff_shift}"))
                ops.append(movi(s_yinit, -256, comment="S6 = -256 (9-bit y init)"))
                step_sregs: List[int] = []
                const_sregs: List[int] = []
                for idx_st, st_val in enumerate(steps):
                    sr_st = SCALAR_BASE + 10 + idx_st
                    sr_c = SCALAR_BASE + 20 + idx_st
                    c_val = (half + 1) - st_val * unit
                    ops.append(movi(sr_st, -st_val, comment=f"-step={-st_val}"))
                    ops.append(movi(sr_c, c_val, comment=f"c_const(step={st_val})"))
                    step_sregs.append(sr_st)
                    const_sregs.append(sr_c)

                # Pixel loop (lvl=0, cnt=out_pix): AGU3=acc_i32[p], AGU2=x_i32[p] (stores rescaled q_i32[p])
                ops.append(agu_init_l1(s2, x_i32_base, comment="AGU2 q_i32 out row"))
                ops.append(agu_step(s2, lvl=0, signed_step=c_i32_lines, comment="STEP2 q_i32"))
                ops.append(agu_init_l1(s3, acc_i32_base, comment="AGU3 acc_i32 in row"))
                ops.append(agu_step(s3, lvl=0, signed_step=c_i32_lines, comment="STEP3 acc_i32"))

                lb_idx = len(ops)
                ops.append(loop_begin(lvl=0, count=out_pix, end_pc_off=0, comment=f"DW rescale pix loop x{out_pix}"))
                ops.append(vec_add(agu_alias(s2), SCALAR_BASE, s_yinit, dtype=DType.INT32, src1_scalar=1, sat_en=1, comment="q = -256"))
                for sr_st, sr_c in zip(step_sregs, const_sregs):
                    ops.append(vec_add(t_row_base, SCALAR_BASE, sr_c, dtype=DType.INT32, src1_scalar=1, sat_en=1))
                    ops.append(vec_fma(t_row_base, agu_alias(s2), s_neg_unit, dtype=DType.INT32, src1_scalar=1, sat_en=1))
                    ops.append(vec_fma(t_row_base, agu_alias(s3), scale_i32_base, dtype=DType.INT32, src1_scalar=0, sat_en=1))
                    ops.append(vec_max(t_row_base, t_row_base, SCALAR_BASE, dtype=DType.INT32, src1_scalar=1))
                    ops.append(vec_sub(t_row_base, SCALAR_BASE, t_row_base, dtype=DType.INT32, sat_en=1))
                    ops.append(vec_max(t_row_base, t_row_base, s_neg1, dtype=DType.INT32, src1_scalar=1))
                    ops.append(vec_fma(agu_alias(s2), t_row_base, sr_st, dtype=DType.INT32, src1_scalar=1, sat_en=1))
                ops.append(vec_add(agu_alias(s2), agu_alias(s2), zp_i32_base, dtype=DType.INT32, sat_en=1, comment="q += zp_i32"))
                le_idx = len(ops)
                ops.append(loop_end(lvl=0, agu_update_mask=(1 << s2) | (1 << s3), comment="DW rescale pix loop end"))
                ops[lb_idx] = loop_begin(lvl=0, count=out_pix, end_pc_off=le_idx - lb_idx, comment=f"DW rescale pix loop x{out_pix}")
                rescale_end_idx = le_idx

                # Narrow rescaled q_i32 (in x_i32_base) -> out_base (INT8 / UINT8, sat_en=1)
                ops.append(
                    cfg_seti(
                        CsrId.CSR_VEC_SHAPE,
                        pack_csr_vec_shape(rows=out_pix, vec_len=c_t, row_stride_lines=0, row_bcast_en=0),
                        f"DW rescaled VEC_CAST INT32->{spec.out_dtype}",
                    )
                )
                vec_end_idx = len(ops)
                ops.append(
                    vec_cast(
                        out_base,
                        x_i32_base,
                        src_dtype=DType.INT32,
                        dst_dtype=int(out_dt),
                        round_mode=0,
                        sat_en=1,
                        comment=f"DW VEC_CAST(rescaled INT32->{spec.out_dtype}, RNE, sat=1)",
                    )
                )
            else:
                ops.append(
                    cfg_seti(
                        CsrId.CSR_VEC_SHAPE,
                        pack_csr_vec_shape(rows=out_pix, vec_len=c_t, row_stride_lines=0, row_bcast_en=0),
                        f"DW epilogue VEC_CAST INT32->{spec.out_dtype}",
                    )
                )
                vec_end_idx = len(ops)
                ops.append(
                    vec_cast(
                        out_base,
                        acc_i32_base,
                        src_dtype=DType.INT32,
                        dst_dtype=int(out_dt),
                        round_mode=0,
                        sat_en=1,
                        comment=f"DW VEC_CAST(INT32->{spec.out_dtype}, RNE, sat=1)",
                    )
                )

        tma_st_idx: Optional[int] = None
        if cfg.out_to_ddr:
            e_v2s = cfg.events["vec_to_st"]
            out_b = dtype_bytes(spec.out_dtype)
            out_row_stride = ceil_div(c_t * out_b, L1_LINE_BYTES)
            ext_stride_out = cfg.ext_strides_b.get("out", c_t * out_b)
            ops.append(set_event(PipeId.VEC, 1 << e_v2s, "DW VEC done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_v2s, consume=1, comment="ST wait DW"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(out_dt)), f"ST {spec.out_dtype}"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(out_pix, c_t * out_b, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, out_row_stride), "ST stride"))
            tma_st_idx = len(ops)
            ops.append(tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), out_base, comment="DW TMA_STORE_2D"))

        if ld_a_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", ld_a_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", ld_a_idx, loop_depth=0))
        if ld_b_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "b", ld_b_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "b", ld_b_idx, loop_depth=0))
        if ld_bias_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "bias", ld_bias_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "bias", ld_bias_idx, loop_depth=0))
        if ld_scale_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "scale", ld_scale_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "scale", ld_scale_idx, loop_depth=0))
        if ld_zp_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "zp", ld_zp_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "zp", ld_zp_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "a", vec_start_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "a", tap_loop_end_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "b", vec_start_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "b", tap_loop_end_idx, loop_depth=0))
        if spec.bias_en:
            anchors.append(SyncAnchor("l1_read_start", "VEC", "bias", vec_start_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "VEC", "bias", init_end_idx, loop_depth=0))
        if rescale_start_idx is not None and rescale_end_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "VEC", "rescale_scratch", rescale_start_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "VEC", "rescale_scratch", rescale_end_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_start", "VEC", "rescale_scratch", rescale_start_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "VEC", "rescale_scratch", rescale_end_idx, loop_depth=0))
            if q.gran == 1:
                anchors.append(SyncAnchor("l1_read_start", "VEC", "scale", rescale_start_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_read_end", "VEC", "scale", rescale_end_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_read_start", "VEC", "zp", rescale_start_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_read_end", "VEC", "zp", rescale_end_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_start", "VEC", "out", vec_start_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_end", "VEC", "out", vec_end_idx, loop_depth=0))
        if tma_st_idx is not None:
            anchors.append(SyncAnchor("l1_read_start", "TMA_ST", "out", tma_st_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "TMA_ST", "out", tma_st_idx, loop_depth=0))

        used_evts = validate_segment_events(ops)
        seg = KernelSegment(ops=tuple(ops), anchors=tuple(anchors), used_events=used_evts, intra_event_count=len(used_evts))
        seg.validate()
        return seg


@register_tactic("dwconv_int8", "tier1_dwconv_i32_vec", tier=1)
def _tactic_dwconv_tier1(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    attrs = env.op_attrs or {}
    if "a" in env.tensor_shapes and env.tensor_shapes["a"].is_nhwc_4d:
        _, in_h, in_w, c_total = env.tensor_shapes["a"].nhwc_dims
    else:
        in_h = int(attrs.get("H", 16))
        in_w = int(attrs.get("W", 16))
        c_total = int(attrs.get("C", env.n_total or 32))
    kh_kw = attrs.get("kernel_hw", (3, 3))
    kh, kw = (int(kh_kw[0]), int(kh_kw[1])) if isinstance(kh_kw, (tuple, list)) else (int(kh_kw), int(kh_kw))
    taps = kh * kw
    out_pix_total = in_h * in_w

    l1_kb = int(env.sku_params.get("l1_kb", 256))
    num_bgs = max(1, int(env.sku_params.get("l1_bank_groups", 4)))
    bg_default = (l1_kb * 1024 // L1_LINE_BYTES) // num_bgs
    if env.budget is not None and env.budget.avail_l1_bg_lines and len(env.budget.avail_l1_bg_lines) >= 4:
        bg_lims = tuple(min(bg_default, max(1, int(env.budget.avail_l1_bg_lines[i]))) for i in range(4))
    else:
        bg_lims = (bg_default, bg_default, bg_default, bg_default)

    c_cap = min(32, max(1, c_total))
    c_cands = [c_cap]
    for step in (32, 16, 8):
        if step < c_cap and step not in c_cands:
            c_cands.append(step)

    fam = DwConvInt8Kernel()
    best: Optional[tuple] = None
    for c_cand in c_cands:
        max_pix = min(16, 128, out_pix_total)
        for pix_cand in range(max_pix, 0, -1):
            res_cand = fam.resources(
                pix_cand,
                taps,
                c_cand,
                bias_en=env.bias_en,
                per_channel=env.per_channel,
                taps=taps,
                out_dtype=env.out_dtype,
            )
            bg_used = [0, 0, 0, 0]
            for bd in res_cand.l1_buffers.values():
                bg_used[bd.bank_group % 4] += bd.lines
            if all(bg_used[i] <= bg_lims[i] for i in range(4)):
                score = (pix_cand * c_cand, c_cand, pix_cand)
                if best is None or score > best[0]:
                    best = (score, pix_cand, c_cand, res_cand)
                break
    if best is None:
        return []
    _, out_pix_tile, c_tile, res = best

    axi_bpc = int(env.sku_params.get("axi_data_bits", 256)) // 8
    m_chunks = ceil_div(out_pix_total, out_pix_tile)
    n_chunks = ceil_div(c_total, c_tile)
    # Port M7 II=3 for 3-src INT32 VEC_FMA (8/3 elems/cyc) + VEC_CAST (16 elems/cyc)
    t_fma_tile = taps * out_pix_tile * ceil_div(c_tile, 8) * 3
    t_cast_tile = taps * out_pix_tile * ceil_div(c_tile, 16)
    t_vec_total = m_chunks * n_chunks * (t_fma_tile + t_cast_tile + 8)
    ddr_read_bytes = (0 if env.cascade_in_l1 else out_pix_total * taps * c_total) + taps * c_total * 4
    t_ld_total = estimate_t_tma_ld(ddr_read_bytes, axi_bpc)
    t_st_total = 0 if env.cascade_out_l1 else estimate_t_tma_st(out_pix_total * c_total * dtype_bytes(env.out_dtype), axi_bpc)
    total_cycles = max(t_ld_total, t_vec_total, t_st_total) + TILE_CTRL_OVERHEAD_CYC

    return [
        TacticProposal(
            op_kind="dwconv_int8",
            tactic_id="tier1_dwconv_i32_vec",
            tier=1,
            m_tile=out_pix_tile,
            k_tile=taps,
            n_tile=c_tile,
            m_chunks=m_chunks,
            k_chunks=1,
            n_chunks=n_chunks,
            loop_order="MN",
            inter_tile_pp=False,
            resources=res,
            expected_bindings=(
                TensorBinding("a", loc="L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=0),
                TensorBinding("b", loc="DDR", already_loaded=False, bank_group=1),
                TensorBinding("out", loc="L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
            ),
            pipe_cycles=PipeCycleBreakdown(
                t_tma_ld=t_ld_total,
                t_mxu=0,
                t_ppu=0,
                t_vec=t_vec_total,
                t_tma_st=t_st_total,
                total_cycles=total_cycles,
                cost_source="analytical",
            ),
            ddr_read_bytes=ddr_read_bytes,
            est_mfu=0.0,
            notes="Tier-1 DWConv Im2Col(1) + VEC_CAST(->INT32) + VEC_FMA(INT32, sat=1)",
            tile_axes={"M": out_pix_tile, "K": taps, "C": c_tile, "N": c_tile},
            chunk_axes={"M": m_chunks, "K": 1, "C": n_chunks, "N": n_chunks},
            strip_axis="H",
            candidate_layouts={"a": "NHWC", "b": "NHWC", "out": "NHWC"},
        )
    ]


__all__ = ["DwConvInt8Kernel"]
