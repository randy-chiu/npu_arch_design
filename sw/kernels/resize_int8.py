"""ResizeInt8Kernel (op_kind='resize_int8') — Phase 2A-2 TMA_RESIZE (Nearest/Bilinear Q16.16) with non-overlap guard.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §2.2, §3.1, §3.2, §3.3, §4.7
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/common/shape_key.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import math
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
    ceil_div,
    cfg_seti,
    dtype_bytes,
    dtype_from_name,
    float_to_fp16_bits,
    make_resource_demand,
    movi,
    pack_csr_resize_ctrl,
    pack_csr_resize_shape,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    register_tactic,
    set_event,
    tma_load_2d_lit,
    tma_resize,
    tma_store_2d_lit,
    validate_segment_events,
    wait_event,
)
from .tactic_cost_cache import TacticCostCache

RESIZE_MAX_DIM = 4095
RESIZE_MIN_SCALE = 1.0 / 65536.0


def compute_resize_strip_y_off(
    strip_idx: int,
    out_h_strip: int,
    scale_h: float,
    *,
    mode: str = "nearest",
    coord_mode: str = "asymmetric",
) -> int:
    """Compute local `y_off` for H-strip tiled TMA_RESIZE (p1_kernels_lld.md §4.7).

    For integer upsampling (e.g., YOLOv8s 2x Nearest + asymmetric) where strip `k` loads
    the exact `in_h_strip = out_h_strip / scale_h` source rows from DDR into `l1_src`,
    `iy_c = clamp((y_off + y_loc) * step_y >>> 16, 0, in_h_strip - 1)` indexes `l1_src`
    locally, so `y_off` MUST be `0` (NOT `strip_idx * out_h_strip`, which would clamp to `in_h_strip - 1`).
    """
    m = mode.strip().lower()
    cm = coord_mode.strip().lower()
    if m == "nearest" and cm == "asymmetric" and scale_h >= 1.0 and float(scale_h).is_integer():
        return 0
    return int(strip_idx * out_h_strip)


def _parse_resize_mode(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool) and val in (0, 1):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "nearest":
            return 0
        if low in ("linear", "bilinear"):
            return 1
    raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"Invalid resize mode={val!r}; expected nearest(0) or bilinear(1)")


def _parse_coord_mode(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool) and val in (0, 1):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "asymmetric":
            return 0
        if low == "half_pixel":
            return 1
    raise KernelValidationError(
        "E_KRN_CSR_RANGE_ERR", f"Invalid resize coord_mode={val!r}; expected asymmetric(0) or half_pixel(1)"
    )


def _extract_resize_cfg(spec: TileSpec, cfg: KernelExtraConfig) -> Dict[str, Any]:
    raw = dict((spec.extra or {}).get("resize_cfg", {}))
    elem_b = dtype_bytes(spec.act_dtype)
    in_h = int(raw.get("in_h", 2))
    in_w = int(raw.get("in_w", 20))
    out_h = int(raw.get("out_h", 4))
    out_w = int(raw.get("out_w", 40))
    c_val = int(raw.get("in_c", cfg.n_valid))
    c_lines = int(raw.get("c_lines", ceil_div(c_val * elem_b, L1_LINE_BYTES)))
    y_off = int(raw.get("y_off", 0))
    x_off = int(raw.get("x_off", 0))
    mode = _parse_resize_mode(raw.get("mode", "nearest"))
    coord_mode = _parse_coord_mode(raw.get("coord_mode", "asymmetric"))
    align_corners = int(bool(raw.get("align_corners", 0)))
    scale_h = float(raw.get("scale_h", out_h / max(1, in_h)))
    scale_w = float(raw.get("scale_w", out_w / max(1, in_w)))
    scale_sreg = int(raw.get("scale_sreg", SCALAR_BASE + 4))
    l1_src = int(raw.get("l1_src", spec.l1_bufs["a"].base_line if "a" in spec.l1_bufs else 0))
    l1_dst = int(raw.get("l1_dst", spec.l1_bufs["out"].base_line if "out" in spec.l1_bufs else 0))
    return {
        "in_h": in_h,
        "in_w": in_w,
        "out_h": out_h,
        "out_w": out_w,
        "c_val": c_val,
        "c_lines": c_lines,
        "y_off": y_off,
        "x_off": x_off,
        "mode": mode,
        "coord_mode": coord_mode,
        "align_corners": align_corners,
        "scale_h": scale_h,
        "scale_w": scale_w,
        "scale_sreg": scale_sreg,
        "l1_src": l1_src,
        "l1_dst": l1_dst,
    }


class ResizeInt8Kernel(MicroKernelTemplate):
    """Phase 2A-2 TMA_RESIZE micro-kernel (Pipe 0 Nearest/Bilinear Q16.16 with strict L1 non-overlap guard)."""

    op_kind = "resize_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"N": "elementwise", "H": "stencil", "W": "stencil", "C": "elementwise"},
            splittable_axes=("H", "C"),
            reduction_axes=(),
            online_reduction_mode="none",
            uses_acc=False,
            supported_ranks=(4,),
            cascadable_in=True,
            cascadable_out=True,
            role_specs=(
                TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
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
                ("FP16", "FP16", "FP16"),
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
        in_h: int = 2,
        in_w: int = 20,
        out_h: int = 4,
        out_w: int = 40,
        dtype: str = "INT8",
    ) -> ResourceDemand:
        c_val = n_valid if n_valid is not None else n_tile
        c_lines = ceil_div(c_val * dtype_bytes(dtype), L1_LINE_BYTES)
        src_lines = in_h * in_w * c_lines
        dst_lines = out_h * out_w * c_lines
        bufs = {
            "a": BufferDemand(lines=src_lines, bank_group=0),
            "out": BufferDemand(lines=dst_lines, bank_group=2, double_buffered=double_buf, pong_bank_group=3 if double_buf else None),
        }
        return make_resource_demand(
            bufs,
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            lut_bytes=0,
            agu_slots=0,
            srf_regs=1,
            event_slots=(0,),
            intra_event_count=1,
            hw_loop_levels=0,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=(),
            ppu_epilogue_order=(),
            supported_sharding_modes=("NONE", "DP_H"),
            requires_cross_core_reduce=False,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        rc = _extract_resize_cfg(spec, cfg)
        for req in ("a", "out"):
            if req not in spec.l1_bufs:
                raise KernelValidationError("E_KRN_BUF_MISSING", f"resize_int8 requires l1_bufs[{req!r}]")
        for dim_name in ("in_h", "in_w", "out_h", "out_w", "c_lines"):
            val = rc[dim_name]
            if not (1 <= val <= RESIZE_MAX_DIM):
                raise KernelValidationError(
                    "E_KRN_SHAPE_INVALID", f"resize {dim_name}={val} must be in [1, {RESIZE_MAX_DIM}]"
                )
        for off_name in ("y_off", "x_off"):
            if not (0 <= rc[off_name] <= RESIZE_MAX_DIM):
                raise KernelValidationError(
                    "E_KRN_CSR_RANGE_ERR", f"resize {off_name}={rc[off_name]} must be in [0, {RESIZE_MAX_DIM}]"
                )
        if rc["align_corners"] == 1 and rc["coord_mode"] == 1:
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                "TMA_RESIZE strictly forbids align_corners=1 combined with coord_mode='half_pixel'",
            )
        for sname in ("scale_h", "scale_w"):
            sv = rc[sname]
            if not math.isfinite(sv) or sv <= RESIZE_MIN_SCALE:
                raise KernelValidationError(
                    "E_KRN_CSR_RANGE_ERR",
                    f"TMA_RESIZE {sname}={sv!r} must be finite and > 2^-16",
                )
        if rc["mode"] == 1 and spec.act_dtype not in ("INT8", "UINT8"):
            raise KernelValidationError(
                "E_KRN_DTYPE_UNSUPPORTED",
                f"Phase 2A-2 TMA_RESIZE Bilinear supports INT8/UINT8 only, got {spec.act_dtype!r}",
            )
        if not (SCALAR_BASE + 4 <= rc["scale_sreg"] <= SCALAR_BASE + 255):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"scale_sreg={rc['scale_sreg']:#06x} must be writable scalar S4..S255",
            )

        l1_max_lines = (cfg.sku_l1_kb * 1024) // L1_LINE_BYTES
        src_lines = rc["in_h"] * rc["in_w"] * rc["c_lines"]
        dst_lines = rc["out_h"] * rc["out_w"] * rc["c_lines"]
        if spec.l1_bufs["a"].line_count < src_lines:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT", f"l1_bufs['a'] has {spec.l1_bufs['a'].line_count} < {src_lines} lines"
            )
        if spec.l1_bufs["out"].line_count < dst_lines:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT", f"l1_bufs['out'] has {spec.l1_bufs['out'].line_count} < {dst_lines} lines"
            )
        s_lo, s_hi = rc["l1_src"], rc["l1_src"] + src_lines
        d_lo, d_hi = rc["l1_dst"], rc["l1_dst"] + dst_lines
        if s_lo < 0 or s_hi > l1_max_lines or d_lo < 0 or d_hi > l1_max_lines:
            raise KernelValidationError(
                "E_KRN_L1_OOB_OR_OVERLAP",
                f"TMA_RESIZE L1 OOB: src=[{s_lo:#x},{s_hi:#x}), dst=[{d_lo:#x},{d_hi:#x}), max={l1_max_lines}",
            )
        if s_lo < d_hi and d_lo < s_hi:
            raise KernelValidationError(
                "E_KRN_L1_OOB_OR_OVERLAP",
                f"TMA_RESIZE forbids overlapping l1_src=[{s_lo:#x},{s_hi:#x}) and l1_dst=[{d_lo:#x},{d_hi:#x})",
            )
        if not cfg.a_in_l1 and "a" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['a']")
        if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['out']")
        if cfg.out_to_ddr and "tma_ld_to_st" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "out_to_ddr=True requires event 'tma_ld_to_st'")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        rc = _extract_resize_cfg(spec, cfg)
        ops: List[KernelOp] = []
        anchors: List[SyncAnchor] = []

        act_dt = dtype_from_name(spec.act_dtype)
        elem_b = dtype_bytes(spec.act_dtype)
        c_bytes = rc["c_val"] * elem_b
        in_pix = rc["in_h"] * rc["in_w"]
        out_pix = rc["out_h"] * rc["out_w"]

        ld_idx: Optional[int] = None
        if not cfg.a_in_l1:
            ext_stride_a = cfg.ext_strides_b.get("a", c_bytes)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(act_dt)), "Resize LD attr"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(in_pix, c_bytes, cfg.act_zp & 0xFF), "Resize LD shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_a, rc["c_lines"]), "Resize LD stride"))
            ld_idx = len(ops)
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["a"],
                    rc["l1_src"],
                    cfg.ext_offsets.get("a", 0),
                    zero_pad_en=1,
                    comment="Resize load source strip into BG0",
                )
            )

        scale_h_u16 = float_to_fp16_bits(rc["scale_h"])
        scale_w_u16 = float_to_fp16_bits(rc["scale_w"])
        scale_imm32 = (scale_h_u16 << 16) | scale_w_u16
        ops.append(
            movi(
                rc["scale_sreg"],
                scale_imm32,
                is_fp16_low=0,
                comment=f"MOVI scale_sreg={{sh={rc['scale_h']},sw={rc['scale_w']}}}={scale_imm32:#010x}",
            )
        )
        ops.append(
            cfg_seti(
                CsrId.CSR_RESIZE_SHAPE,
                pack_csr_resize_shape(rc["in_h"], rc["in_w"], rc["out_h"], rc["out_w"]),
                f"Resize SHAPE {rc['in_h']}x{rc['in_w']}->{rc['out_h']}x{rc['out_w']}",
            )
        )
        ops.append(
            cfg_seti(
                CsrId.CSR_RESIZE_CTRL,
                pack_csr_resize_ctrl(rc["y_off"], rc["x_off"], rc["c_lines"], coord_mode=rc["coord_mode"], layout=0),
                f"Resize CTRL y_off={rc['y_off']},x_off={rc['x_off']},c_lines={rc['c_lines']}",
            )
        )
        resize_idx = len(ops)
        ops.append(
            tma_resize(
                rc["l1_dst"],
                rc["l1_src"],
                rc["scale_sreg"],
                dtype=int(act_dt),
                mode=rc["mode"],
                align_corners=rc["align_corners"],
                comment=f"TMA_RESIZE(mode={'Bilinear' if rc['mode'] else 'Nearest'})",
            )
        )

        tma_st_idx: Optional[int] = None
        if cfg.out_to_ddr:
            e_l2s = cfg.events["tma_ld_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", c_bytes)
            ops.append(set_event(PipeId.TMA_LD, 1 << e_l2s, "TMA_RESIZE done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_l2s, consume=1, comment="ST wait TMA_RESIZE"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(act_dt)), f"ST {spec.act_dtype}"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(out_pix, c_bytes, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, rc["c_lines"]), "ST stride"))
            tma_st_idx = len(ops)
            ops.append(tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), rc["l1_dst"], comment="Resize TMA_STORE_2D"))

        if ld_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", ld_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", ld_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "TMA_LD", "a", resize_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "TMA_LD", "a", resize_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "out", resize_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "out", resize_idx, loop_depth=0))
        if tma_st_idx is not None:
            anchors.append(SyncAnchor("l1_read_start", "TMA_ST", "out", tma_st_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "TMA_ST", "out", tma_st_idx, loop_depth=0))

        used_evts = validate_segment_events(ops)
        seg = KernelSegment(ops=tuple(ops), anchors=tuple(anchors), used_events=used_evts, intra_event_count=len(used_evts))
        seg.validate()
        return seg


@register_tactic("resize_int8", "tier1_resize_tma_strip", tier=1)
def _tactic_resize_tier1(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    attrs = env.op_attrs or {}
    if "a" in env.tensor_shapes and env.tensor_shapes["a"].is_nhwc_4d:
        _, in_h, in_w, c = env.tensor_shapes["a"].nhwc_dims
    else:
        in_h = int(attrs.get("H", attrs.get("in_h", 20)))
        in_w = int(attrs.get("W", attrs.get("in_w", 20)))
        c = int(attrs.get("C", env.n_total or 256))
    out_h = int(attrs.get("OH", attrs.get("out_h", in_h * 2)))
    out_w = int(attrs.get("OW", attrs.get("out_w", in_w * 2)))
    scale_h = out_h / max(1, in_h)
    c_lines = ceil_div(c * dtype_bytes(env.act_dtype), L1_LINE_BYTES)
    # Pick H strip fitting BG2 (<= 2048 lines)
    max_out_h_strip = max(1, min(out_h, 1536 // max(1, out_w * c_lines)))
    if scale_h >= 1.0 and float(scale_h).is_integer():
        sh_i = int(scale_h)
        in_h_strip = max(1, min(in_h, max_out_h_strip // sh_i))
        out_h_strip = min(out_h, in_h_strip * sh_i)
    else:
        out_h_strip = max_out_h_strip
        in_h_strip = max(1, min(in_h, ceil_div(out_h_strip, max(1, int(scale_h)))))

    fam = ResizeInt8Kernel()
    res = fam.resources(
        out_h_strip * out_w,
        1,
        c,
        in_h=in_h_strip,
        in_w=in_w,
        out_h=out_h_strip,
        out_w=out_w,
        dtype=env.act_dtype,
    )
    axi_bpc = int(env.sku_params.get("axi_data_bits", 256)) // 8
    elem_b = dtype_bytes(env.act_dtype)
    ddr_read_bytes = 0 if env.cascade_in_l1 else in_h * in_w * c * elem_b
    t_ld_ddr = estimate_t_tma_ld(ddr_read_bytes, axi_bpc)
    t_resize_l1 = out_h * out_w * c_lines
    t_ld = t_ld_ddr + t_resize_l1
    t_st = 0 if env.cascade_out_l1 else estimate_t_tma_st(out_h * out_w * c * elem_b, axi_bpc)
    total = max(t_ld, t_st) + TILE_CTRL_OVERHEAD_CYC
    m_chunks = ceil_div(out_h, out_h_strip)

    return [
        TacticProposal(
            op_kind="resize_int8",
            tactic_id="tier1_resize_tma_strip",
            tier=1,
            m_tile=out_h_strip * out_w,
            k_tile=1,
            n_tile=c,
            m_chunks=m_chunks,
            k_chunks=1,
            n_chunks=1,
            loop_order="MN",
            inter_tile_pp=False,
            resources=res,
            expected_bindings=(
                TensorBinding("a", loc="L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=0),
                TensorBinding("out", loc="L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
            ),
            pipe_cycles=PipeCycleBreakdown(t_ld, 0, 0, 0, t_st, total, "analytical"),
            ddr_read_bytes=ddr_read_bytes,
            est_mfu=0.0,
            notes="Tier-1 TMA_RESIZE H-strip (non-overlapping BG0->BG2, Pipe 0)",
            tile_axes={"H": out_h_strip, "W": out_w, "C": c, "M": out_h_strip * out_w, "N": c},
            chunk_axes={"H": m_chunks, "M": m_chunks, "K": 1, "N": 1},
            strip_axis="H",
            candidate_layouts={"a": "NHWC", "out": "NHWC"},
        )
    ]


__all__ = ["compute_resize_strip_y_off", "ResizeInt8Kernel"]
