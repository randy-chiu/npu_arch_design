"""MaxPool2dInt8Kernel (op_kind='maxpool2d_int8') — Phase 2A-2 MaxPool2d with q_min padding & SPPF 5x5 separable Tier-2.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §2.2, §3.1, §3.2, §3.3, §4.6
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/common/shape_key.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sw.common.hw_cost_primitives import (
    TILE_CTRL_OVERHEAD_CYC,
    estimate_t_tma_ld,
    estimate_t_tma_st,
    estimate_t_vec,
)
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.schedule_ir import TensorBinding, TileSpec

from .base import (
    L1_LINE_BYTES,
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
    ceil_div,
    cfg_seti,
    dtype_from_name,
    dtype_qmin_byte,
    make_resource_demand,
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
    vec_max,
    wait_event,
)
from .tactic_cost_cache import TacticCostCache


def maxpool2d_2d_ref(
    x_hwc: Sequence[Sequence[Sequence[int]]],
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    pt: int,
    pb: int,
    pl: int,
    pr: int,
    q_min: int,
) -> List[List[List[int]]]:
    """Exact 2D MaxPool reference with boundary padding = q_min (NEVER act_zp)."""
    h_in = len(x_hwc)
    w_in = len(x_hwc[0])
    c_in = len(x_hwc[0][0])
    h_out = (h_in + pt + pb - kh) // sh + 1
    w_out = (w_in + pl + pr - kw) // sw + 1
    out: List[List[List[int]]] = []
    for oh in range(h_out):
        row_out: List[List[int]] = []
        for ow in range(w_out):
            pix: List[int] = []
            for ch in range(c_in):
                best = q_min
                for r in range(kh):
                    ih = oh * sh - pt + r
                    for s in range(kw):
                        iw = ow * sw - pl + s
                        val = x_hwc[ih][iw][ch] if (0 <= ih < h_in and 0 <= iw < w_in) else q_min
                        if val > best:
                            best = val
                pix.append(best)
            row_out.append(pix)
        out.append(row_out)
    return out


def maxpool2d_separable_5x5_ref(
    x_hwc: Sequence[Sequence[Sequence[int]]],
    q_min: int,
) -> List[List[List[int]]]:
    """Exact 0-ULP separable 1x5 + 5x1 MaxPool reference for YOLOv8s SPPF (5x5, s=1, p=2)."""
    h_in = len(x_hwc)
    w_in = len(x_hwc[0])
    c_in = len(x_hwc[0][0])
    # Pass 1: 1x5 horizontal max (4 comparisons per element)
    horiz: List[List[List[int]]] = []
    for h in range(h_in):
        row_h: List[List[int]] = []
        for w in range(w_in):
            pix: List[int] = []
            for ch in range(c_in):
                best = q_min
                for dx in range(-2, 3):
                    iw = w + dx
                    val = x_hwc[h][iw][ch] if (0 <= iw < w_in) else q_min
                    if val > best:
                        best = val
                pix.append(best)
            row_h.append(pix)
        horiz.append(row_h)
    # Pass 2: 5x1 vertical max (4 comparisons per element)
    out: List[List[List[int]]] = []
    for h in range(h_in):
        row_o: List[List[int]] = []
        for w in range(w_in):
            pix = []
            for ch in range(c_in):
                best = q_min
                for dy in range(-2, 3):
                    ih = h + dy
                    val = horiz[ih][w][ch] if (0 <= ih < h_in) else q_min
                    if val > best:
                        best = val
                pix.append(best)
            row_o.append(pix)
        out.append(row_o)
    return out


def _extract_pool_cfg(spec: TileSpec, cfg: KernelExtraConfig) -> Dict[str, Any]:
    raw = dict((spec.extra or {}).get("im2col_cfg", {}))
    kh = int(raw.get("kh", 3))
    kw = int(raw.get("kw", 3))
    sh = int(raw.get("stride_h", 1))
    sw = int(raw.get("stride_w", 1))
    pt = int(raw.get("pad_top", 0))
    pb = int(raw.get("pad_bottom", 0))
    pl = int(raw.get("pad_left", 0))
    pr = int(raw.get("pad_right", 0))
    out_pix_cnt = int(raw.get("out_pix_cnt", cfg.m_valid))
    c_tile = int(raw.get("ic_tile_bytes", cfg.n_valid))
    in_c = int(raw.get("in_c", c_tile))
    out_w = int(raw.get("out_w", max(1, out_pix_cnt)))
    h_tile = int(raw.get("h_tile", max(1, ceil_div(out_pix_cnt, out_w))))
    in_h = int(raw.get("in_h", max(1, h_tile * sh + kh - 1)))
    in_w = int(raw.get("in_w", max(1, out_w * sw + kw - 1)))
    oh_start = int(raw.get("oh_start", 0))
    ow_start = int(raw.get("ow_start", 0))
    oh_off = int(raw.get("oh_off", 0))
    ic_tile_off = int(raw.get("ic_tile_off", 0))
    fmap_ext_off32 = int(raw.get("fmap_ext_off32", cfg.ext_offsets.get("a", 0)))
    separable_5x5 = bool((spec.extra or {}).get("separable_5x5", False))
    return {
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
        "h_tile": h_tile,
        "oh_start": oh_start,
        "ow_start": ow_start,
        "oh_off": oh_off,
        "out_pix_cnt": out_pix_cnt,
        "c_tile": c_tile,
        "ic_tile_off": ic_tile_off,
        "fmap_ext_off32": fmap_ext_off32,
        "separable_5x5": separable_5x5,
    }


class MaxPool2dInt8Kernel(MicroKernelTemplate):
    """Phase 2A-2 MaxPool2d micro-kernel: forced q_min pad_val, Tier-1 VEC_MAX tree & Tier-2 SPPF 5x5 separable."""

    op_kind = "maxpool2d_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"N": "elementwise", "H": "stencil", "W": "stencil", "C": "elementwise"},
            splittable_axes=("H", "W", "C"),
            reduction_axes=("KH", "KW"),
            online_reduction_mode="none",
            uses_acc=False,
            supported_ranks=(4,),
            cascadable_in=True,
            cascadable_out=True,
            role_specs=(
                TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("tmp", "scratch", optional=True, l1_bg=2),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("H",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"a": "NHWC"},
            output_layout="NHWC",
            supported_dtypes=(
                ("INT8", "INT8", "INT8"),
                ("UINT8", "UINT8", "UINT8"),
            ),
            weight_pack_format="NONE",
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
        separable_5x5: bool = False,
        w_tile: int = 20,
    ) -> ResourceDemand:
        out_pix = m_valid if m_valid is not None else m_tile
        c_t = n_valid if n_valid is not None else n_tile
        c_lines = ceil_div(c_t, L1_LINE_BYTES)
        if separable_5x5:
            h_tile = max(1, ceil_div(out_pix, max(1, w_tile)))
            src_pix_max = min(128, (h_tile + 4) * max(1, w_tile))
            bufs = {
                "a": BufferDemand(lines=5 * src_pix_max * c_lines, bank_group=0),
                "tmp": BufferDemand(lines=src_pix_max * c_lines, bank_group=3),
                "out": BufferDemand(lines=h_tile * max(1, w_tile) * c_lines, bank_group=2),
            }
        else:
            bufs = {
                "a": BufferDemand(lines=taps * out_pix * c_lines, bank_group=0),
                "out": BufferDemand(lines=out_pix * c_lines, bank_group=2),
            }
        return make_resource_demand(
            bufs,
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            lut_bytes=0,
            agu_slots=0,
            srf_regs=0,
            event_slots=(0, 1),
            intra_event_count=2,
            hw_loop_levels=0,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=(),
            ppu_epilogue_order=(),
            supported_sharding_modes=("NONE", "DP_H", "DP_C"),
            requires_cross_core_reduce=False,
        )

    def resources_for_axes(
        self,
        tile_axes: Dict[str, int],
        chunk_axes: Dict[str, int],
        env: TacticEnv,
    ) -> ResourceDemand:
        p = _extract_pool_env(env)
        taps = p["KH"] * p["KW"]
        w_tile = int(tile_axes.get("W", p["OW"]))
        h_tile = int(tile_axes.get("H", max(1, ceil_div(int(tile_axes.get("M", p["OH"] * w_tile)), max(1, w_tile)))))
        c_t = int(tile_axes.get("C", tile_axes.get("N", p["C"])))
        sep5 = (
            p["KH"] == 5
            and p["KW"] == 5
            and p["SH"] == 1
            and p["SW"] == 1
            and p["PT"] == 2
            and p["PB"] == 2
            and p["PL"] == 2
            and p["PR"] == 2
            and bool((env.op_attrs or {}).get("separable_5x5", False))
        )
        return self.resources(
            h_tile * w_tile,
            taps,
            c_t,
            taps=taps,
            separable_5x5=sep5,
            w_tile=w_tile,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        pool = _extract_pool_cfg(spec, cfg)
        expected_qmin = dtype_qmin_byte(spec.act_dtype)
        # Strict q_min pad_val isolation: reject any override != q_min
        if "pad_val_override" in (spec.extra or {}):
            ov = int(spec.extra["pad_val_override"]) & 0xFF
            if ov != expected_qmin:
                raise KernelValidationError(
                    "E_KRN_CSR_RANGE_ERR",
                    f"maxpool2d_int8 strictly mandates pad_val=q_min ({expected_qmin:#04x} for {spec.act_dtype}), "
                    f"forbidding pad_val_override={ov:#04x}",
                )
        if pool["kh"] <= 0 or pool["kw"] <= 0 or pool["kh"] > 16 or pool["kw"] > 16:
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"Invalid MaxPool kernel ({pool['kh']},{pool['kw']})")
        if not (1 <= pool["out_pix_cnt"] <= 128) and not pool["separable_5x5"]:
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"out_pix_cnt={pool['out_pix_cnt']} out of [1..128]")
        if not (1 <= pool["c_tile"] <= 256):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"ic_tile_bytes={pool['c_tile']} out of [1..256]")
        if pool["separable_5x5"]:
            if not (
                pool["kh"] == 5
                and pool["kw"] == 5
                and pool["stride_h"] == 1
                and pool["stride_w"] == 1
                and pool["pad_top"] == 2
                and pool["pad_bottom"] == 2
                and pool["pad_left"] == 2
                and pool["pad_right"] == 2
            ):
                raise KernelValidationError(
                    "E_KRN_SHAPE_INVALID",
                    "separable_5x5 Tier-2 mode requires kh=kw=5, stride=1, pads=(2,2,2,2)",
                )
            if "tmp" not in spec.l1_bufs:
                raise KernelValidationError("E_KRN_BUF_MISSING", "separable_5x5 requires l1_bufs['tmp']")
        for req in ("a", "out"):
            if req not in spec.l1_bufs:
                raise KernelValidationError("E_KRN_BUF_MISSING", f"maxpool2d_int8 requires l1_bufs[{req!r}]")
        if not cfg.a_in_l1 and "a" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['a']")
        if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['out']")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        pool = _extract_pool_cfg(spec, cfg)
        ops: List[KernelOp] = []
        anchors: List[SyncAnchor] = []

        act_dt = dtype_from_name(spec.act_dtype)
        qmin_byte = dtype_qmin_byte(spec.act_dtype)  # INT8: 0x80, UINT8: 0x00 (NEVER act_zp!)
        c_t = pool["c_tile"]
        c_lines = ceil_div(c_t, L1_LINE_BYTES)
        a_base = spec.l1_bufs["a"].base_line
        out_base = spec.l1_bufs["out"].base_line

        ld_idx: Optional[int] = None

        if pool["separable_5x5"]:
            # Tier-2 SPPF 5x5 separable:
            #   Pass 1: TMA_LOAD_IM2COL(kh=1, kw=5, pad=(0,0,2,2), out_layout=1, pad_val=q_min)
            #           + 4 horizontal VEC_MAX -> BG3 tmp[src_h, w_out, c_t] (exact per-row q_min halo)
            # Pass 2: Vertical 5x1 VEC_MAX (4 ops on interior strips / 5 slice ops on boundary/full-frame)
            #         -> BG2 out[h_tile, w_out, c_t] (0-ULP identical to 2D 5x5, >= 3x fewer VEC compares)
            w_out = pool["out_w"]
            in_h = pool["in_h"]
            oh_start = pool["oh_start"]
            ow_start = pool["ow_start"]
            h_tile = min(
                pool["h_tile"],
                max(1, in_h - oh_start),
                max(1, ceil_div(pool["out_pix_cnt"], max(1, w_out))),
            )
            tmp_base = spec.l1_bufs["tmp"].base_line
            row_pix_lines = w_out * c_lines

            y_lo = max(0, oh_start - 2)
            y_hi = min(in_h - 1, oh_start + h_tile + 1)
            src_h = y_hi - y_lo + 1
            src_pix = src_h * w_out

            if src_pix > 128:
                raise KernelValidationError(
                    "E_KRN_CSR_RANGE_ERR",
                    f"SPPF 5x5 separable src_h*out_w={src_pix} exceeds TMA_LOAD_IM2COL 128-pixel limit",
                )
            if spec.l1_bufs["a"].line_count < 5 * src_pix * c_lines:
                raise KernelValidationError(
                    "E_KRN_L1_SIZE_SHORT",
                    f"l1_bufs['a'] has {spec.l1_bufs['a'].line_count} < {5 * src_pix * c_lines} lines for 1x5 Im2Col",
                )
            if spec.l1_bufs["tmp"].line_count < src_pix * c_lines:
                raise KernelValidationError(
                    "E_KRN_L1_SIZE_SHORT",
                    f"l1_bufs['tmp'] has {spec.l1_bufs['tmp'].line_count} < {src_pix * c_lines} lines",
                )
            if spec.l1_bufs["out"].line_count < h_tile * row_pix_lines:
                raise KernelValidationError(
                    "E_KRN_L1_SIZE_SHORT",
                    f"l1_bufs['out'] has {spec.l1_bufs['out'].line_count} < {h_tile * row_pix_lines} lines",
                )

            tap_stride = src_pix * c_lines
            if not cfg.a_in_l1:
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(act_dt)), "SPPF 1x5 LD attr"))
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_STRIDE,
                        pack_csr_tma_stride(pool["fmap_ext_off32"], c_lines),
                        "SPPF 1x5 fmap_ext_off32",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_SHAPE,
                        pack_csr_tma_shape(5 * src_pix, c_t, qmin_byte),
                        f"SPPF 1x5 pad_val=q_min({qmin_byte:#04x})",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_IM2COL_FMAP,
                        pack_csr_im2col_fmap(pool["in_h"], pool["in_w"], pool["in_c"], int(act_dt), layout=0),
                        "SPPF 1x5 Im2Col FMAP",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_IM2COL_KERNEL,
                        pack_csr_im2col_kernel(1, 5, 1, 1, 0, 0, 2, 2),
                        "SPPF 1x5 Im2Col KERNEL (kh=1,kw=5,pad_l=pad_r=2)",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_IM2COL_TILE,
                        pack_csr_im2col_tile(w_out, y_lo, ow_start, src_pix, c_t),
                        f"SPPF 1x5 Im2Col TILE (y_lo={y_lo}, src_pix={src_pix})",
                    )
                )
                ld_idx = len(ops)
                ops.append(
                    tma_load_im2col(
                        spec.ext_base_ids["a"],
                        a_base,
                        oh_off=pool["oh_off"],
                        ic_tile_off=pool["ic_tile_off"],
                        pad_en=1,
                        out_layout=1,
                        comment="SPPF 5x5 Pass-1 TMA_LOAD_IM2COL(1x5, out_layout=1, q_min)",
                    )
                )
                e_t2v = cfg.events["tma_to_vec"]
                ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "SPPF 1x5 taps loaded"))
                ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait SPPF 1x5"))

            # Pass 1: 1x5 horizontal VEC_MAX over 5 aligned taps -> tmp[0..src_h-1] (4 VEC_MAX ops)
            vec_start_idx = len(ops)
            ops.append(
                cfg_seti(
                    CsrId.CSR_VEC_SHAPE,
                    pack_csr_vec_shape(rows=src_pix, vec_len=c_t, row_stride_lines=c_lines, row_bcast_en=0),
                    f"SPPF 1x5 horizontal max ({src_h}x{w_out}x{c_t})",
                )
            )
            ops.append(
                vec_max(
                    tmp_base,
                    a_base,
                    a_base + tap_stride,
                    dtype=int(act_dt),
                    src1_scalar=0,
                    comment="SPPF H-max tap 0..1",
                )
            )
            for dx in (2, 3, 4):
                ops.append(
                    vec_max(
                        tmp_base,
                        tmp_base,
                        a_base + dx * tap_stride,
                        dtype=int(act_dt),
                        src1_scalar=0,
                        comment=f"SPPF H-max tap {dx}",
                    )
                )

            # Pass 2: 5x1 vertical VEC_MAX from tmp[0..src_h-1] -> out[0..h_tile-1]
            vec_end_idx = len(ops) - 1
            if y_lo == oh_start - 2 and y_hi == oh_start + h_tile + 1:
                # Interior strip: all 5 vertical offsets 0..4 are valid for every output row (exactly 4 VEC_MAX)
                ops.append(
                    cfg_seti(
                        CsrId.CSR_VEC_SHAPE,
                        pack_csr_vec_shape(rows=h_tile * w_out, vec_len=c_t, row_stride_lines=c_lines, row_bcast_en=0),
                        f"SPPF 5x1 vertical max interior ({h_tile}x{w_out}x{c_t})",
                    )
                )
                ops.append(
                    vec_max(
                        out_base,
                        tmp_base,
                        tmp_base + row_pix_lines,
                        dtype=int(act_dt),
                        src1_scalar=0,
                        comment="SPPF V-max tap 0..1",
                    )
                )
                for dy in (2, 3, 4):
                    vec_end_idx = len(ops)
                    ops.append(
                        vec_max(
                            out_base,
                            out_base,
                            tmp_base + dy * row_pix_lines,
                            dtype=int(act_dt),
                            src1_scalar=0,
                            comment=f"SPPF V-max tap {dy}",
                        )
                    )
            else:
                # Boundary or full-frame strip: fold exact valid vertical slices (OOB = q_min is identity for max)
                t0 = oh_start - y_lo  # tmp row index corresponding to output row 0
                cur_vec_rows = -1

                def _emit_vslice(dst_r: int, src0_base: int, src0_r: int, src1_r: int, n_rows: int, tag: str) -> None:
                    nonlocal cur_vec_rows, vec_end_idx
                    if n_rows <= 0:
                        return
                    vrows = n_rows * w_out
                    if vrows != cur_vec_rows:
                        ops.append(
                            cfg_seti(
                                CsrId.CSR_VEC_SHAPE,
                                pack_csr_vec_shape(rows=vrows, vec_len=c_t, row_stride_lines=c_lines, row_bcast_en=0),
                                f"SPPF V-max rows={vrows}",
                            )
                        )
                        cur_vec_rows = vrows
                    vec_end_idx = len(ops)
                    ops.append(
                        vec_max(
                            out_base + dst_r * row_pix_lines,
                            src0_base + src0_r * row_pix_lines,
                            tmp_base + src1_r * row_pix_lines,
                            dtype=int(act_dt),
                            src1_scalar=0,
                            comment=tag,
                        )
                    )

                # Step V1: initialize out[0..h_p1_end] with max(dy=0, dy=+1)
                h_p1_end = min(h_tile - 1, y_hi - oh_start - 1)
                if h_p1_end >= 0:
                    _emit_vslice(0, tmp_base, t0, t0 + 1, h_p1_end + 1, "SPPF V-max init dy={0,+1}")
                # Step V2: if last row(s) had dy=+1 OOB (oh == in_h - 1), initialize with dy={0,-1} (or {0} if src_h==1)
                tail_folded_m1 = False
                if h_p1_end < h_tile - 1:
                    r_last = h_tile - 1
                    t_last = t0 + r_last
                    if t_last >= 1:
                        _emit_vslice(r_last, tmp_base, t_last, t_last - 1, 1, "SPPF V-max last row dy={0,-1}")
                        tail_folded_m1 = True
                    else:
                        _emit_vslice(r_last, tmp_base, t_last, t_last, 1, "SPPF V-max single row dy={0}")

                # Step V3: fold dy = -1 over remaining valid rows
                m1_lo = max(0, y_lo - oh_start + 1)
                m1_hi = min(h_tile - 1, y_hi - oh_start + 1)
                if tail_folded_m1 and m1_hi == h_tile - 1:
                    m1_hi -= 1
                if m1_lo <= m1_hi:
                    _emit_vslice(m1_lo, out_base, m1_lo, t0 + m1_lo - 1, m1_hi - m1_lo + 1, "SPPF V-max fold dy=-1")

                # Step V4: fold dy = +2 over valid rows
                p2_lo = max(0, y_lo - oh_start - 2)
                p2_hi = min(h_tile - 1, y_hi - oh_start - 2)
                if p2_lo <= p2_hi:
                    _emit_vslice(p2_lo, out_base, p2_lo, t0 + p2_lo + 2, p2_hi - p2_lo + 1, "SPPF V-max fold dy=+2")

                # Step V5: fold dy = -2 over valid rows
                m2_lo = max(0, y_lo - oh_start + 2)
                m2_hi = min(h_tile - 1, y_hi - oh_start + 2)
                if m2_lo <= m2_hi:
                    _emit_vslice(m2_lo, out_base, m2_lo, t0 + m2_lo - 2, m2_hi - m2_lo + 1, "SPPF V-max fold dy=-2")

            out_rows = h_tile * w_out
        else:
            # Tier-1 universal: TMA_LOAD_IM2COL(out_layout=1, pad_val=q_min) + (T - 1) VEC_MAX reduction tree
            taps = pool["kh"] * pool["kw"]
            out_pix = pool["out_pix_cnt"]
            tap_stride = out_pix * c_lines

            if not cfg.a_in_l1:
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(act_dt)), "MaxPool LD attr"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(pool["fmap_ext_off32"], c_lines), "MaxPool fmap_ext_off32"))
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_SHAPE,
                        pack_csr_tma_shape(taps * out_pix, c_t, qmin_byte),
                        f"MaxPool pad_val=q_min({qmin_byte:#04x})",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_IM2COL_FMAP,
                        pack_csr_im2col_fmap(pool["in_h"], pool["in_w"], pool["in_c"], int(act_dt), layout=0),
                        "MaxPool Im2Col FMAP",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_IM2COL_KERNEL,
                        pack_csr_im2col_kernel(
                            pool["kh"],
                            pool["kw"],
                            pool["stride_h"],
                            pool["stride_w"],
                            pool["pad_top"],
                            pool["pad_bottom"],
                            pool["pad_left"],
                            pool["pad_right"],
                        ),
                        "MaxPool Im2Col KERNEL",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_IM2COL_TILE,
                        pack_csr_im2col_tile(pool["out_w"], pool["oh_start"], pool["ow_start"], out_pix, c_t),
                        "MaxPool Im2Col TILE",
                    )
                )
                ld_idx = len(ops)
                ops.append(
                    tma_load_im2col(
                        spec.ext_base_ids["a"],
                        a_base,
                        oh_off=pool["oh_off"],
                        ic_tile_off=pool["ic_tile_off"],
                        pad_en=1,
                        out_layout=1,
                        comment="MaxPool TMA_LOAD_IM2COL(out_layout=1, q_min)",
                    )
                )
                e_t2v = cfg.events["tma_to_vec"]
                ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "MaxPool taps loaded"))
                ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait MaxPool"))

            ops.append(
                cfg_seti(
                    CsrId.CSR_VEC_SHAPE,
                    pack_csr_vec_shape(rows=out_pix, vec_len=c_t, row_stride_lines=c_lines, row_bcast_en=0),
                    f"MaxPool VEC_MAX {out_pix}x{c_t}",
                )
            )
            vec_start_idx = len(ops)
            vec_end_idx = vec_start_idx
            if taps == 1:
                ops.append(vec_max(out_base, a_base, a_base, dtype=int(act_dt), src1_scalar=0, comment="MaxPool 1x1 copy"))
            else:
                # Balanced binary reduction tree of exactly (taps - 1) VEC_MAX ops
                active = [a_base + t * tap_stride for t in range(taps)]
                step_num = 0
                while len(active) > 1:
                    nxt: List[int] = []
                    for i in range(0, len(active), 2):
                        if i + 1 < len(active):
                            is_final = (len(active) == 2 and i == 0)
                            dst_addr = out_base if is_final else active[i]
                            vec_end_idx = len(ops)
                            ops.append(
                                vec_max(
                                    dst_addr,
                                    active[i],
                                    active[i + 1],
                                    dtype=int(act_dt),
                                    src1_scalar=0,
                                    comment=f"MaxPool tree VEC_MAX #{step_num}",
                                )
                            )
                            step_num += 1
                            nxt.append(dst_addr)
                        else:
                            nxt.append(active[i])
                    active = nxt
            out_rows = out_pix

        tma_st_idx: Optional[int] = None
        if cfg.out_to_ddr:
            e_v2s = cfg.events["vec_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", c_t)
            ops.append(set_event(PipeId.VEC, 1 << e_v2s, "MaxPool VEC done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_v2s, consume=1, comment="ST wait MaxPool"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(act_dt)), f"ST {spec.act_dtype}"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(out_rows, c_t, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, c_lines), "ST stride"))
            tma_st_idx = len(ops)
            ops.append(tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), out_base, comment="MaxPool TMA_STORE_2D"))

        if ld_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", ld_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", ld_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "a", vec_start_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "a", vec_end_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_start", "VEC", "out", vec_start_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_end", "VEC", "out", vec_end_idx, loop_depth=0))
        if tma_st_idx is not None:
            anchors.append(SyncAnchor("l1_read_start", "TMA_ST", "out", tma_st_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "TMA_ST", "out", tma_st_idx, loop_depth=0))

        used_evts = validate_segment_events(ops)
        seg = KernelSegment(ops=tuple(ops), anchors=tuple(anchors), used_events=used_evts, intra_event_count=len(used_evts))
        seg.validate()
        return seg


def _extract_pool_env(env: TacticEnv) -> Dict[str, int]:
    attrs = env.op_attrs or {}
    if "a" in env.tensor_shapes and env.tensor_shapes["a"].is_nhwc_4d:
        _, in_h, in_w, c = env.tensor_shapes["a"].nhwc_dims
    else:
        in_h = int(attrs.get("H", 20))
        in_w = int(attrs.get("W", 20))
        c = int(attrs.get("C", env.n_total or 256))
    kh_kw = attrs.get("kernel_hw", (int(attrs.get("kh", 5)), int(attrs.get("kw", 5))))
    kh, kw = (int(kh_kw[0]), int(kh_kw[1])) if isinstance(kh_kw, (tuple, list)) else (int(kh_kw), int(kh_kw))
    st = attrs.get("strides", (int(attrs.get("stride_h", 1)), int(attrs.get("stride_w", 1))))
    sh, sw = (int(st[0]), int(st[1])) if isinstance(st, (tuple, list)) else (int(st), int(st))
    pads_raw = attrs.get("pads", (2, 2, 2, 2) if (kh == 5 and kw == 5) else (0, 0, 0, 0))
    if isinstance(pads_raw, int):
        pt = pb = pl = pr = pads_raw
    elif len(pads_raw) == 2:
        pt = pb = int(pads_raw[0])
        pl = pr = int(pads_raw[1])
    else:
        pt, pb, pl, pr = (int(pads_raw[0]), int(pads_raw[1]), int(pads_raw[2]), int(pads_raw[3]))
    oh = (in_h + pt + pb - kh) // sh + 1
    ow = (in_w + pl + pr - kw) // sw + 1
    return {"H": in_h, "W": in_w, "C": c, "KH": kh, "KW": kw, "SH": sh, "SW": sw, "PT": pt, "PB": pb, "PL": pl, "PR": pr, "OH": max(1, oh), "OW": max(1, ow)}


def _resolve_bg_limits(env: TacticEnv) -> Tuple[int, int, int, int]:
    l1_kb = int(env.sku_params.get("l1_kb", 256))
    num_bgs = max(1, int(env.sku_params.get("l1_bank_groups", 4)))
    bg_default = (l1_kb * 1024 // L1_LINE_BYTES) // num_bgs
    if env.budget is not None and env.budget.avail_l1_bg_lines and len(env.budget.avail_l1_bg_lines) >= 4:
        return (
            min(bg_default, max(1, int(env.budget.avail_l1_bg_lines[0]))),
            min(bg_default, max(1, int(env.budget.avail_l1_bg_lines[1]))),
            min(bg_default, max(1, int(env.budget.avail_l1_bg_lines[2]))),
            min(bg_default, max(1, int(env.budget.avail_l1_bg_lines[3]))),
        )
    return (bg_default, bg_default, bg_default, bg_default)


def _channel_tile_candidates(c_total: int, max_c: int = 256) -> List[int]:
    c_cap = min(max_c, max(1, c_total))
    cands: List[int] = [c_cap]
    for step in (256, 128, 64, 32, 16):
        if step < c_cap and step not in cands:
            cands.append(step)
    return cands


@register_tactic("maxpool2d_int8", "tier1_maxpool2d_im2col_tree", tier=1)
def _tactic_maxpool_tier1(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    p = _extract_pool_env(env)
    taps = p["KH"] * p["KW"]
    out_pix_total = p["OH"] * p["OW"]
    bg0_lim, _bg1_lim, bg2_lim, _bg3_lim = _resolve_bg_limits(env)

    fam = MaxPool2dInt8Kernel()
    best: Optional[Tuple[Tuple[int, int, int], int, int, ResourceDemand]] = None
    for c_cand in _channel_tile_candidates(p["C"], max_c=256):
        c_lines = ceil_div(c_cand, L1_LINE_BYTES)
        max_pix_bg0 = bg0_lim // max(1, taps * c_lines)
        max_pix_bg2 = bg2_lim // max(1, c_lines)
        max_pix = min(32, 128, out_pix_total, max_pix_bg0, max_pix_bg2)
        if max_pix < 1:
            continue
        res_cand = fam.resources(max_pix, taps, c_cand, taps=taps, separable_5x5=False)
        if res_cand.l1_buffers["a"].lines <= bg0_lim and res_cand.l1_buffers["out"].lines <= bg2_lim:
            score = (max_pix * c_cand, c_cand, max_pix)
            if best is None or score > best[0]:
                best = (score, max_pix, c_cand, res_cand)

    if best is None:
        return []
    _, out_pix_tile, c_tile, res = best
    axi_bpc = int(env.sku_params.get("axi_data_bits", 256)) // 8
    ddr_read_bytes = 0 if env.cascade_in_l1 else out_pix_total * taps * p["C"]
    t_ld = estimate_t_tma_ld(ddr_read_bytes, axi_bpc)
    t_vec = estimate_t_vec(out_pix_total * p["C"], passes=max(1, taps - 1))
    t_st = 0 if env.cascade_out_l1 else estimate_t_tma_st(out_pix_total * p["C"], axi_bpc)
    total = max(t_ld, t_vec, t_st) + TILE_CTRL_OVERHEAD_CYC
    return [
        TacticProposal(
            op_kind="maxpool2d_int8",
            tactic_id="tier1_maxpool2d_im2col_tree",
            tier=1,
            m_tile=out_pix_tile,
            k_tile=taps,
            n_tile=c_tile,
            m_chunks=ceil_div(out_pix_total, out_pix_tile),
            k_chunks=1,
            n_chunks=ceil_div(p["C"], c_tile),
            loop_order="MN",
            inter_tile_pp=False,
            resources=res,
            expected_bindings=(
                TensorBinding("a", loc="L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=0),
                TensorBinding("out", loc="L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
            ),
            pipe_cycles=PipeCycleBreakdown(t_ld, 0, 0, t_vec, t_st, total, "analytical"),
            ddr_read_bytes=ddr_read_bytes,
            est_mfu=0.0,
            notes="Tier-1 MaxPool2d Im2Col(1, q_min) + (kh*kw-1) VEC_MAX tree",
            tile_axes={"M": out_pix_tile, "K": taps, "C": c_tile, "N": c_tile},
            chunk_axes={"M": ceil_div(out_pix_total, out_pix_tile), "K": 1, "C": ceil_div(p["C"], c_tile)},
            strip_axis="H",
            candidate_layouts={"a": "NHWC", "out": "NHWC"},
        )
    ]


@register_tactic("maxpool2d_int8", "maxpool2d_sppf_5x5_sep", tier=2)
def _tactic_maxpool_sppf_5x5_sep(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    """Tier-2 YOLOv8s SPPF 5x5 separable 1x5 + 5x1 VEC_MAX (8 comparisons vs 24 -> 3x speedup)."""
    p = _extract_pool_env(env)
    if not (
        p["KH"] == 5
        and p["KW"] == 5
        and p["SH"] == 1
        and p["SW"] == 1
        and p["PT"] == 2
        and p["PB"] == 2
        and p["PL"] == 2
        and p["PR"] == 2
    ):
        return []
    w_tile = p["OW"]
    if p["H"] * w_tile <= 128:
        max_h_im2col = p["OH"]
    else:
        max_src_h = max(1, 128 // max(1, w_tile))
        if max_src_h <= 4:
            return []
        max_h_im2col = max(1, min(p["OH"], max_src_h - 4))

    bg0_lim, _bg1_lim, bg2_lim, bg3_lim = _resolve_bg_limits(env)
    fam = MaxPool2dInt8Kernel()
    best: Optional[Tuple[Tuple[int, int, int], int, int, ResourceDemand]] = None
    for c_cand in _channel_tile_candidates(p["C"], max_c=256):
        for h_cand in range(max_h_im2col, 0, -1):
            res_cand = fam.resources(h_cand * w_tile, 25, c_cand, taps=25, separable_5x5=True, w_tile=w_tile)
            if (
                res_cand.l1_buffers["a"].lines <= bg0_lim
                and res_cand.l1_buffers["tmp"].lines <= bg3_lim
                and res_cand.l1_buffers["out"].lines <= bg2_lim
            ):
                score = (h_cand * c_cand, c_cand, h_cand)
                if best is None or score > best[0]:
                    best = (score, h_cand, c_cand, res_cand)
                break  # Largest feasible h_cand for this c_cand found

    if best is None:
        return []
    _, h_tile, c_tile, res = best
    axi_bpc = int(env.sku_params.get("axi_data_bits", 256)) // 8
    out_pix_total = p["OH"] * p["OW"]
    # 1x5 Im2Col reads 5x instead of 25x (5x DDR reduction over Tier-1)
    ddr_read_bytes = 0 if env.cascade_in_l1 else 5 * p["H"] * p["W"] * p["C"]
    t_ld = estimate_t_tma_ld(ddr_read_bytes, axi_bpc)
    t_vec = estimate_t_vec(out_pix_total * p["C"], passes=8)
    t_st = 0 if env.cascade_out_l1 else estimate_t_tma_st(out_pix_total * p["C"], axi_bpc)
    total = max(t_ld, t_vec, t_st) + TILE_CTRL_OVERHEAD_CYC
    return [
        TacticProposal(
            op_kind="maxpool2d_int8",
            tactic_id="maxpool2d_sppf_5x5_sep",
            tier=2,
            m_tile=h_tile * w_tile,
            k_tile=8,
            n_tile=c_tile,
            m_chunks=ceil_div(p["OH"], h_tile),
            k_chunks=1,
            n_chunks=ceil_div(p["C"], c_tile),
            loop_order="MN",
            inter_tile_pp=False,
            resources=res,
            expected_bindings=(
                TensorBinding("a", loc="L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=0),
                TensorBinding("out", loc="L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
            ),
            pipe_cycles=PipeCycleBreakdown(t_ld, 0, 0, t_vec, t_st, total, "analytical"),
            ddr_read_bytes=ddr_read_bytes,
            est_mfu=0.0,
            notes="Tier-2 YOLOv8s SPPF 5x5 separable 1x5 + 5x1 VEC_MAX (8 vs 24 compares, 0-ULP)",
            tile_axes={"H": h_tile, "W": w_tile, "M": h_tile * w_tile, "K": 8, "C": c_tile, "N": c_tile},
            chunk_axes={"H": ceil_div(p["OH"], h_tile), "M": ceil_div(p["OH"], h_tile), "K": 1, "C": ceil_div(p["C"], c_tile)},
            strip_axis="H",
            candidate_layouts={"a": "NHWC", "out": "NHWC"},
        )
    ]


__all__ = [
    "maxpool2d_2d_ref",
    "maxpool2d_separable_5x5_ref",
    "MaxPool2dInt8Kernel",
]
