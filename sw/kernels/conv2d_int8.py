"""Conv2dInt8Kernel (op_kind='conv2d_int8') — Phase 2A-2 Vision CNN Conv2D with Im2Col, OPT-I2-L1-XBG & PPU Option A.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §2.2, §3.1, §3.2, §3.3, §4.4, §4.4.1, §4.4.2, §4.4.3
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/common/shape_key.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sw.common.hw_cost_primitives import (
    TILE_CTRL_OVERHEAD_CYC,
    estimate_t_mxu,
    estimate_t_ppu,
    estimate_t_tma_ld,
    estimate_t_tma_st,
    estimate_t_vec,
)
from sw.common.shape_key import canonical_shape_key
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.schedule_ir import ACC_BANK_BYTES, TensorBinding, TileSpec

from .base import (
    ACC_BANK0_BASE,
    ACC_BANK1_BASE,
    K0,
    L1_LINE_BYTES,
    M0,
    N0,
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
    align_up,
    ceil_div,
    cfg_seti,
    dtype_bytes,
    dtype_from_name,
    make_resource_demand,
    movi,
    mxu_gemm,
    pack_csr_im2col_fmap,
    pack_csr_im2col_kernel,
    pack_csr_im2col_tile,
    pack_csr_mxu_shape,
    pack_csr_postop,
    pack_csr_ppu_attr,
    pack_csr_quant,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    pack_csr_vec_shape,
    ppu_store,
    register_tactic,
    set_event,
    tma_load_2d_lit,
    tma_load_im2col,
    tma_store_2d_lit,
    validate_segment_events,
    vec_max,
    wait_event,
)
from .gemm_int8 import pack_fractal_weight_int8
from .tactic_cost_cache import TacticCostCache

IBUF_A_MAX_KT_BYTES = 256
IM2COL_MAX_OUT_PIX = 128
IM2COL_MAX_IC_BYTES = 256


def max_ibuf_a_ic_tile_bytes(kh: int, kw: int) -> int:
    """Closed-form IC slice width fitting 4 KB IBUF_A (kh*kw*ic_tile_bytes <= 256) with K0=8 alignment.

    Per p1_kernels_lld.md §4.4.2:
        ic_tile_bytes <= floor(256 / (8 * kh * kw)) * 8
    """
    taps = kh * kw
    if taps <= 0:
        raise KernelValidationError("E_KRN_SHAPE_INVALID", f"Invalid kernel taps kh*kw={taps}")
    aligned = (IBUF_A_MAX_KT_BYTES // (K0 * taps)) * K0
    if aligned >= K0:
        return min(IM2COL_MAX_IC_BYTES, aligned)
    return max(1, IBUF_A_MAX_KT_BYTES // taps)


def compute_conv2d_halo(
    kh: int,
    kw: int = 3,
    *,
    dil_h: int = 1,
    dil_w: int = 1,
    pad_t: int = 0,
    pad_b: int = 0,
) -> Dict[str, Tuple[int, int]]:
    """Compute spatial H-axis halo `(r_t, r_b)` for strip cascading."""
    eff_kh = (kh - 1) * dil_h + 1
    if eff_kh <= 1:
        return {"H": (0, 0)}
    r_t = min(pad_t, eff_kh - 1) if pad_t > 0 else (eff_kh // 2)
    r_b = max(0, eff_kh - 1 - r_t)
    return {"H": (r_t, r_b)}


def pack_conv2d_weight_int8(
    w_tap_major: Sequence[int],
    *,
    kh: int,
    kw: int,
    in_c: int,
    out_c: int,
    k_tile: int,
    n_tile: int,
    k_chunks: int,
    n_chunks: int,
) -> bytes:
    """Pack tap-major `(r, s, c)` `[kh * kw * in_c, out_c]` INT8 weights into 6D fractal format."""
    k_total = kh * kw * in_c
    return pack_fractal_weight_int8(
        w_tap_major,
        k_total=k_total,
        n_total=out_c,
        k_tile=k_tile,
        n_tile=n_tile,
        k_chunks=k_chunks,
        n_chunks=n_chunks,
    )


def pack_conv2d_ic_sliced_weight_int8(
    w_hwio: Sequence[int],
    *,
    kh: int,
    kw: int,
    in_c: int,
    out_c: int,
    ic_tile: int,
    n_tile: int,
    k_chunks: int,
    n_chunks: int,
) -> Tuple[bytes, int]:
    """Pack HWIO `(kh, kw, in_c, out_c)` INT8 weights into IC-sliced 6D fractal chunks (Scheme A compact tail).

    Each IC chunk `kc` packs `cur_ic = min(ic_tile, in_c - kc * ic_tile)` channels compactly across
    `t_idx = 0..kh*kw-1` at `dst_tap_base = kc * k_tile_pack + t_idx * cur_ic`, matching hardware
    `TMA_LOAD_IM2COL(out_layout=0, ic_tile_bytes=cur_ic)` 1:1. Returns `(packed_bytes, k_step_bytes)`.
    """
    taps = kh * kw
    k_tile_pack = align_up(max(K0, taps * ic_tile), K0)
    n_tile_pack = align_up(max(N0, n_tile), N0)
    total_k_rows = k_chunks * k_tile_pack
    reordered = [0] * (total_k_rows * out_c)
    for kc in range(k_chunks):
        c_base = kc * ic_tile
        cur_ic = min(ic_tile, max(0, in_c - c_base))
        if cur_ic <= 0:
            break
        row_chunk_base = kc * k_tile_pack
        for t_idx in range(taps):
            src_tap_base = t_idx * in_c
            dst_tap_base = row_chunk_base + t_idx * cur_ic
            for c_loc in range(cur_ic):
                src_row = (src_tap_base + c_base + c_loc) * out_c
                dst_row = (dst_tap_base + c_loc) * out_c
                for o in range(out_c):
                    reordered[dst_row + o] = w_hwio[src_row + o]
    packed = pack_fractal_weight_int8(
        reordered,
        k_total=total_k_rows,
        n_total=out_c,
        k_tile=k_tile_pack,
        n_tile=n_tile_pack,
        k_chunks=k_chunks,
        n_chunks=n_chunks,
    )
    k_step_bytes = len(packed) // max(1, n_chunks * k_chunks)
    return packed, k_step_bytes


def _extract_conv2d_attrs(env: TacticEnv) -> Dict[str, Any]:
    attrs = env.op_attrs or {}
    if "a" in env.tensor_shapes and env.tensor_shapes["a"].is_nhwc_4d:
        n, in_h, in_w, in_c = env.tensor_shapes["a"].nhwc_dims
    else:
        n = int(attrs.get("N", 1))
        in_h = int(attrs.get("H", attrs.get("in_h", 16)))
        in_w = int(attrs.get("W", attrs.get("in_w", 16)))
        in_c = int(attrs.get("C", attrs.get("in_c", env.k_total or 32)))
    kh_kw = attrs.get("kernel_hw", (int(attrs.get("kh", 3)), int(attrs.get("kw", 3))))
    kh, kw = (int(kh_kw[0]), int(kh_kw[1])) if isinstance(kh_kw, (tuple, list)) else (int(kh_kw), int(kh_kw))
    st = attrs.get("strides", (int(attrs.get("stride_h", 1)), int(attrs.get("stride_w", 1))))
    sh, sw = (int(st[0]), int(st[1])) if isinstance(st, (tuple, list)) else (int(st), int(st))
    pads_raw = attrs.get("pads", (0, 0, 0, 0))
    if isinstance(pads_raw, int):
        pt = pb = pl = pr = pads_raw
    elif len(pads_raw) == 2:
        pt = pb = int(pads_raw[0])
        pl = pr = int(pads_raw[1])
    else:
        pt, pb, pl, pr = (int(pads_raw[0]), int(pads_raw[1]), int(pads_raw[2]), int(pads_raw[3]))
    dl = attrs.get("dilations", (int(attrs.get("dil_h", 1)), int(attrs.get("dil_w", 1))))
    dh, dw = (int(dl[0]), int(dl[1])) if isinstance(dl, (tuple, list)) else (int(dl), int(dl))

    if "out" in env.tensor_shapes and env.tensor_shapes["out"].is_nhwc_4d:
        _, out_h, out_w, out_c = env.tensor_shapes["out"].nhwc_dims
    else:
        eff_kh = (kh - 1) * dh + 1
        eff_kw = (kw - 1) * dw + 1
        out_h = (in_h + pt + pb - eff_kh) // sh + 1
        out_w = (in_w + pl + pr - eff_kw) // sw + 1
        out_c = int(attrs.get("OC", attrs.get("out_c", env.n_total or 32)))
    return {
        "N": n,
        "H": in_h,
        "W": in_w,
        "C": in_c,
        "KH": kh,
        "KW": kw,
        "OC": out_c,
        "OH": max(1, out_h),
        "OW": max(1, out_w),
        "SH": sh,
        "SW": sw,
        "PT": pt,
        "PB": pb,
        "PL": pl,
        "PR": pr,
        "DH": dh,
        "DW": dw,
    }


def _extract_im2col_cfg(spec: TileSpec, cfg: KernelExtraConfig) -> Dict[str, Any]:
    raw = dict((spec.extra or {}).get("im2col_cfg", {}))
    kh = int(raw.get("kh", raw.get("kernel_h", 3)))
    kw = int(raw.get("kw", raw.get("kernel_w", 3)))
    sh = int(raw.get("stride_h", raw.get("sh", 1)))
    sw = int(raw.get("stride_w", raw.get("sw", 1)))
    pt = int(raw.get("pad_top", raw.get("pt", 0)))
    pb = int(raw.get("pad_bottom", raw.get("pb", 0)))
    pl = int(raw.get("pad_left", raw.get("pl", 0)))
    pr = int(raw.get("pad_right", raw.get("pr", 0)))
    dh = int(raw.get("dil_h", raw.get("dh", 1)))
    dw = int(raw.get("dil_w", raw.get("dw", 1)))
    out_pix_cnt = int(raw.get("out_pix_cnt", cfg.m_valid))
    default_ic = max(1, spec.k_tile // max(1, kh * kw))
    ic_tile_bytes = int(raw.get("ic_tile_bytes", default_ic))
    in_c = int(raw.get("in_c", ic_tile_bytes * spec.k_chunks))
    out_w = int(raw.get("out_w", max(1, out_pix_cnt)))
    in_h = int(raw.get("in_h", max(1, ceil_div(out_pix_cnt, out_w) * sh + (kh - 1) * dh)))
    in_w = int(raw.get("in_w", max(1, out_w * sw + (kw - 1) * dw)))
    oh_start = int(raw.get("oh_start", 0))
    ow_start = int(raw.get("ow_start", 0))
    oh_off = int(raw.get("oh_off", 0))
    ic_tile_off = int(raw.get("ic_tile_off", 0))
    fmap_ext_off32 = int(raw.get("fmap_ext_off32", cfg.ext_offsets.get("a", 0)))
    force_im2col = bool(raw.get("force_im2col", False))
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
        "dil_h": dh,
        "dil_w": dw,
        "out_w": out_w,
        "oh_start": oh_start,
        "ow_start": ow_start,
        "oh_off": oh_off,
        "out_pix_cnt": out_pix_cnt,
        "ic_tile_bytes": ic_tile_bytes,
        "ic_tile_off": ic_tile_off,
        "fmap_ext_off32": fmap_ext_off32,
        "force_im2col": force_im2col,
    }


def _is_1x1_fastpath(im2: Dict[str, Any]) -> bool:
    return (
        im2["kh"] == 1
        and im2["kw"] == 1
        and im2["stride_h"] == 1
        and im2["stride_w"] == 1
        and im2["pad_top"] == 0
        and im2["pad_bottom"] == 0
        and im2["pad_left"] == 0
        and im2["pad_right"] == 0
        and im2["dil_h"] == 1
        and im2["dil_w"] == 1
        and not im2["force_im2col"]
    )


class Conv2dInt8Kernel(MicroKernelTemplate):
    """Phase 2A-2 Vision CNN Conv2D micro-kernel (TMA_LOAD_IM2COL(out_layout=0) + MXU_GEMM + PPU_STORE)."""

    op_kind = "conv2d_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        attrs = op_attrs or {}
        bias_present = True if ("bias_en" not in attrs) else bool(attrs["bias_en"])
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={
                "N": "elementwise",
                "H": "stencil",
                "W": "stencil",
                "OC": "elementwise",
                "IC": "reduction",
                "KH": "reduction",
                "KW": "reduction",
            },
            splittable_axes=("H", "W", "OC", "IC"),
            reduction_axes=("IC", "KH", "KW"),
            online_reduction_mode="none",
            uses_acc=True,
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
                    l1_bg=3,
                ),
                TensorRoleSpec("scale", "in", input_index=None, is_weight=True, optional=True, l1_bg=3),
                TensorRoleSpec("zp", "in", input_index=None, is_weight=True, optional=True, l1_bg=3),
                TensorRoleSpec("res", "in", input_index=3 if bias_present else 2, optional=True, l1_bg=3),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("H",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"a": "NHWC", "b": "FRACTAL_6D", "bias": "1D", "res": "NHWC"},
            output_layout="NHWC",
            supported_dtypes=(
                ("INT8", "INT8", "INT8"),
                ("INT8", "INT8", "UINT8"),
                ("INT8", "INT8", "FP16"),
                ("UINT8", "INT8", "UINT8"),
                ("UINT8", "INT8", "INT8"),
                ("UINT8", "INT8", "FP16"),
            ),
            weight_pack_format="FRACTAL_6D_K0_8_N0_16",
            has_weight_packer=True,
        )

    def pack_weights(
        self,
        w_q: Sequence[int],
        *,
        k_total: int,
        n_total: int,
        k_tile: int,
        n_tile: int,
        k_chunks: int,
        n_chunks: int,
    ) -> bytes:
        return pack_fractal_weight_int8(
            w_q,
            k_total=k_total,
            n_total=n_total,
            k_tile=k_tile,
            n_tile=n_tile,
            k_chunks=k_chunks,
            n_chunks=n_chunks,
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
        out_dtype: str = "INT8",
        xbg_weight_pong: bool = True,
    ) -> ResourceDemand:
        mt = ceil_div(m_tile, M0)
        kt = ceil_div(k_tile, K0)
        nt = ceil_div(n_tile, N0)
        out_b = dtype_bytes(out_dtype)
        db = bool(double_buf or k_chunks >= 2)
        a_lines = mt * M0 * ceil_div(kt * K0, L1_LINE_BYTES)
        b_lines = kt * nt * 4
        out_lines = mt * M0 * ceil_div(nt * N0 * out_b, L1_LINE_BYTES)
        b_pong_bg: Optional[int] = 2 if (db and xbg_weight_pong and not res_add_en) else None
        out_bg = 3 if b_pong_bg == 2 else 2
        bufs: Dict[str, BufferDemand] = {
            "a": BufferDemand(lines=a_lines, bank_group=0, double_buffered=db),
            "b": BufferDemand(lines=b_lines, bank_group=1, double_buffered=db, pong_bank_group=b_pong_bg),
            "out": BufferDemand(lines=out_lines, bank_group=out_bg, double_buffered=False),
        }
        if bias_en:
            bufs["bias"] = BufferDemand(lines=2 * nt, bank_group=3)
        if per_channel:
            bufs["scale"] = BufferDemand(lines=nt, bank_group=3)
            bufs["zp"] = BufferDemand(lines=nt, bank_group=3)
        if res_add_en:
            bufs["res"] = BufferDemand(lines=out_lines, bank_group=3)
        acc_bytes = mt * nt * M0 * N0 * 4
        evts = [0, 2, 3]
        if k_chunks >= 3:
            evts.append(1)
        if bias_en or per_channel or res_add_en:
            evts.append(4)
        return make_resource_demand(
            bufs,
            uses_acc=True,
            acc_banks=1,
            acc_bytes=acc_bytes,
            lut_bytes=0,
            agu_slots=4 if k_chunks >= 3 else 0,
            srf_regs=0,
            event_slots=tuple(sorted(evts)),
            intra_event_count=len(evts),
            hw_loop_levels=1 if k_chunks >= 3 else 0,
        )

    def resources_for_axes(
        self,
        tile_axes: Dict[str, int],
        chunk_axes: Dict[str, int],
        env: TacticEnv,
    ) -> ResourceDemand:
        ca = _extract_conv2d_attrs(env)
        kh, kw = ca["KH"], ca["KW"]
        if "H" in tile_axes and "W" in tile_axes:
            m_tile = int(tile_axes["H"]) * int(tile_axes["W"])
        else:
            m_tile = int(tile_axes.get("M", min(IM2COL_MAX_OUT_PIX, ca["OH"] * ca["OW"])))
        oc_tile = int(tile_axes.get("OC", tile_axes.get("N", ca["OC"])))
        ic_tile = int(tile_axes.get("IC", min(ca["C"], max_ibuf_a_ic_tile_bytes(kh, kw))))
        k_tile = int(tile_axes.get("K", kh * kw * ic_tile))
        k_chunks = int(chunk_axes.get("IC", chunk_axes.get("K", ceil_div(ca["C"], max(1, ic_tile)))))
        return self.resources(
            m_tile,
            k_tile,
            oc_tile,
            k_chunks=k_chunks,
            bias_en=env.bias_en,
            res_add_en=env.res_add_en,
            per_channel=env.per_channel,
            double_buf=(k_chunks >= 2),
            act_zp=env.act_zp,
            relu_zp=env.relu_zp,
            out_dtype=env.out_dtype,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=("BiasAdd", "Requant", "Relu", "Clamp", "Relu6", "ResidualAdd"),
            ppu_epilogue_order=("Bias", "Requant", "Act", "ResAdd"),
            supported_sharding_modes=("NONE", "TP_OC", "DP_H"),
            requires_cross_core_reduce=False,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        im2 = _extract_im2col_cfg(spec, cfg)
        fast_1x1 = _is_1x1_fastpath(im2)

        if im2["in_h"] <= 0 or im2["in_w"] <= 0 or im2["in_c"] <= 0 or im2["out_w"] <= 0:
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID",
                f"Invalid Conv2D fmap/out_w dims: in=({im2['in_h']},{im2['in_w']},{im2['in_c']}), out_w={im2['out_w']}",
            )
        if not (0 <= im2["ow_start"] < im2["out_w"]):
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID",
                f"ow_start={im2['ow_start']} must be in [0, out_w={im2['out_w']})",
            )
        if not (1 <= im2["kh"] <= 16 and 1 <= im2["kw"] <= 16):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"kh/kw out of [1..16]: ({im2['kh']},{im2['kw']})")
        if not (1 <= im2["stride_h"] <= 16 and 1 <= im2["stride_w"] <= 16):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"stride out of [1..16]")
        if not (1 <= im2["dil_h"] <= 16 and 1 <= im2["dil_w"] <= 16):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"dilation out of [1..16]")
        for pname in ("pad_top", "pad_bottom", "pad_left", "pad_right"):
            if not (0 <= im2[pname] <= 15):
                raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"{pname}={im2[pname]} out of [0..15]")
        if not (1 <= im2["out_pix_cnt"] <= IM2COL_MAX_OUT_PIX):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"out_pix_cnt={im2['out_pix_cnt']} exceeds hardware limit {IM2COL_MAX_OUT_PIX}",
            )
        if not (1 <= im2["ic_tile_bytes"] <= IM2COL_MAX_IC_BYTES):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"ic_tile_bytes={im2['ic_tile_bytes']} exceeds hardware limit {IM2COL_MAX_IC_BYTES}",
            )
        if not fast_1x1 and (im2["kh"] * im2["kw"] * im2["ic_tile_bytes"] > IBUF_A_MAX_KT_BYTES):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"kh*kw*ic_tile_bytes={im2['kh'] * im2['kw'] * im2['ic_tile_bytes']} exceeds 4 KB IBUF_A limit {IBUF_A_MAX_KT_BYTES}",
            )
        if im2["fmap_ext_off32"] < 0 or im2["fmap_ext_off32"] > 0xFFFF_FFFF:
            raise KernelValidationError(
                "E_KRN_EXT_BASE_INVALID",
                f"fmap_ext_off32={im2['fmap_ext_off32']} out of uint32 range",
            )
        if im2["ic_tile_off"] < 0 or im2["ic_tile_off"] + im2["ic_tile_bytes"] > im2["in_c"] * dtype_bytes(spec.act_dtype):
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID",
                f"ic_tile_off({im2['ic_tile_off']}) + ic_tile_bytes({im2['ic_tile_bytes']}) exceeds in_c({im2['in_c']})",
            )

        # PPU_STORE FP16 (0x8) strict contract (ISA §5.23 / p1_kernels_lld.md §2.2 & §4.4.1)
        q = cfg.quant_cfg
        p = cfg.postop_cfg
        out_dt_enum = dtype_from_name(spec.out_dtype)
        if out_dt_enum == DType.FP16:
            if q.scale_is_fp16 != 1 or q.shift_amt != 0:
                raise KernelValidationError(
                    "E_KRN_DTYPE_UNSUPPORTED",
                    f"PPU_STORE FP16 (0x8) strictly requires scale_is_fp16=1 and shift_amt=0, "
                    f"got scale_is_fp16={q.scale_is_fp16}, shift_amt={q.shift_amt}",
                )
        else:
            if q.scale_is_fp16 != 0:
                raise KernelValidationError(
                    "E_KRN_DTYPE_UNSUPPORTED",
                    f"scale_is_fp16=1 is only legal with out_dtype='FP16' (0x8), got {spec.out_dtype!r}",
                )
            if not (0 <= q.shift_amt <= 47):
                raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"shift_amt={q.shift_amt} out of [0..47]")

        if q.gran not in (0, 1):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"quant gran={q.gran} out of {{0,1}}")
        if p.res_add_en != int(spec.res_add_en):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"postop_cfg.res_add_en={p.res_add_en} mismatches TileSpec.res_add_en={spec.res_add_en}",
            )
        if p.round_mode not in (0, 1):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"round_mode={p.round_mode} out of {{0,1}}")
        if p.act_type not in (0, 1, 2, 3):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"act_type={p.act_type} out of [0..3]")

        # Option A Residual Order Guard (§4.4.3 / UT-KRN-08)
        residual_order = str((spec.extra or {}).get("residual_order", "")).strip().lower()
        split_post_add_relu = bool((spec.extra or {}).get("split_post_add_relu", False))
        if residual_order == "add_then_relu":
            # Hardware Option A executes Act BEFORE ResAdd; single-pass PPU(res=1, act!=NONE) is ILLEGAL.
            if spec.res_add_en and p.act_type != 0 and not split_post_add_relu:
                raise KernelValidationError(
                    "E_KRN_CSR_RANGE_ERR",
                    "ResNet-18 add_then_relu (ReLU(Conv+x)) cannot use single-pass PPU_STORE(res_add_en=1, act!=NONE) "
                    "under hardware Option A; set act_type=0 with split_post_add_relu=True to emit PPU->VEC_MAX",
                )
            if spec.res_add_en and "ppu_to_vec" not in cfg.events:
                raise KernelValidationError(
                    "E_KRN_EVENT_INVALID",
                    "ResNet-18 add_then_relu split requires event 'ppu_to_vec'",
                )
        elif residual_order == "silu_then_add":
            # YOLOv8s Bottleneck: x + SiLU(Conv2); Conv2 must NOT fuse ResAdd or Act into PPU_STORE.
            if spec.res_add_en or p.res_add_en != 0 or p.act_type != 0:
                raise KernelValidationError(
                    "E_KRN_CSR_RANGE_ERR",
                    "YOLOv8s silu_then_add forbids folding ResAdd/Act into Conv2 PPU_STORE; "
                    "emit PPU_STORE(res_add_en=0, act=NONE) followed by silu_lut_int8 and VEC_ADD",
                )

        # Required L1 buffers & external base IDs
        for req in ("a", "b", "out"):
            if req not in spec.l1_bufs:
                raise KernelValidationError("E_KRN_BUF_MISSING", f"conv2d_int8 requires l1_bufs[{req!r}]")
        if spec.bias_en and "bias" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "bias_en=True requires l1_bufs['bias']")
        if spec.res_add_en and "res" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "res_add_en=True requires l1_bufs['res']")
        if q.gran == 1 and ("scale" not in spec.l1_bufs or "zp" not in spec.l1_bufs):
            raise KernelValidationError("E_KRN_BUF_MISSING", "Per-channel quant requires l1_bufs['scale'] and ['zp']")

        if not cfg.a_in_l1 and "a" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['a']")
        if not cfg.b_in_l1 and "b" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['b']")
        if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['out']")

        # P0-1 WAR event check: k_chunks >= 3 (double-buf) or k_chunks >= 2 (single-buf) requires mxu_to_tma
        a_pp = cfg.a_in_l1 or (spec.l1_bufs["a"].pp_xor > 0)
        b_pp = cfg.b_in_l1 or (spec.l1_bufs["b"].pp_xor > 0)
        reuse_gap = 2 if (a_pp and b_pp) else 1
        if spec.k_chunks > reuse_gap and (not cfg.a_in_l1 or not cfg.b_in_l1):
            if "mxu_to_tma" not in cfg.events:
                raise KernelValidationError(
                    "E_KRN_EVENT_INVALID",
                    f"conv2d_int8 with k_chunks={spec.k_chunks} and reuse_gap={reuse_gap} requires WAR event 'mxu_to_tma'",
                )

        k_eff = im2["kh"] * im2["kw"] * im2["ic_tile_bytes"]
        a_min_lines = im2["out_pix_cnt"] * ceil_div(k_eff, L1_LINE_BYTES)
        if spec.l1_bufs["a"].line_count < a_min_lines:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['a'] has {spec.l1_bufs['a'].line_count} < required {a_min_lines} lines",
            )
        k_tiles = ceil_div(k_eff, K0)
        n_tiles = ceil_div(spec.n_tile, N0)
        b_min_lines = k_tiles * n_tiles * 4
        if spec.l1_bufs["b"].line_count < b_min_lines:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['b'] has {spec.l1_bufs['b'].line_count} < required {b_min_lines} lines",
            )
        out_b = dtype_bytes(spec.out_dtype)
        out_row_stride = n_tiles if out_dt_enum == DType.FP16 else ceil_div(n_tiles * N0 * out_b, L1_LINE_BYTES)
        out_min_lines = im2["out_pix_cnt"] * out_row_stride
        if spec.l1_bufs["out"].line_count < out_min_lines:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['out'] has {spec.l1_bufs['out'].line_count} < required {out_min_lines} lines",
            )

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        im2 = _extract_im2col_cfg(spec, cfg)
        fast_1x1 = _is_1x1_fastpath(im2)
        ops: List[KernelOp] = []
        anchors: List[SyncAnchor] = []

        act_dt = dtype_from_name(spec.act_dtype)
        wgt_dt = dtype_from_name(spec.wgt_dtype)
        out_dt = dtype_from_name(spec.out_dtype)
        act_b = dtype_bytes(spec.act_dtype)
        out_b = dtype_bytes(spec.out_dtype)

        m_pix = im2["out_pix_cnt"]
        m_tiles = ceil_div(m_pix, M0)
        n_tiles = ceil_div(spec.n_tile, N0)
        k_eff = im2["kh"] * im2["kw"] * im2["ic_tile_bytes"]
        k_tiles = ceil_div(k_eff, K0)
        b_lines = k_tiles * n_tiles * 4
        full_b_step_bytes = cfg.k_step_ext_b_b if cfg.k_step_ext_b_b > 0 else (b_lines * L1_LINE_BYTES)
        in_c_bytes = im2["in_c"] * act_b
        acc_addr = ACC_BANK0_BASE if spec.acc_bank_id == 0 else ACC_BANK1_BASE

        a_base = spec.l1_bufs["a"].base_line
        b_base = spec.l1_bufs["b"].base_line
        out_base = spec.l1_bufs["out"].base_line
        pad_byte = cfg.act_zp & 0xFF

        e_t2m = cfg.events["tma_to_mxu"]
        e_m2p = cfg.events["mxu_to_ppu"]
        a_pp = cfg.a_in_l1 or (spec.l1_bufs["a"].pp_xor > 0)
        b_pp = cfg.b_in_l1 or (spec.l1_bufs["b"].pp_xor > 0)
        reuse_gap = 2 if (a_pp and b_pp) else 1
        need_war = (spec.k_chunks > reuse_gap) and (not cfg.a_in_l1 or not cfg.b_in_l1)
        e_m2t = cfg.events["mxu_to_tma"] if need_war else -1

        ld_a_first: Optional[int] = None
        ld_a_last: Optional[int] = None
        ld_b_first: Optional[int] = None
        ld_b_last: Optional[int] = None
        mxu_first: Optional[int] = None
        mxu_last: Optional[int] = None

        prev_mxu_k_tiles = -1

        # Unroll K (IC) slices cleanly (1..k_chunks) with P0-1 WAR sync & P0-2 compact tail truncation
        for kc in range(spec.k_chunks):
            cur_ic_off = im2["ic_tile_off"] + kc * im2["ic_tile_bytes"]
            cur_ic = min(im2["ic_tile_bytes"], in_c_bytes - cur_ic_off)
            if cur_ic <= 0:
                raise KernelValidationError(
                    "E_KRN_SHAPE_INVALID",
                    f"Conv2D slice kc={kc} cur_ic_off={cur_ic_off} >= in_c_bytes={in_c_bytes}",
                )
            cur_k_eff = cur_ic if fast_1x1 else (im2["kh"] * im2["kw"] * cur_ic)
            cur_k_tiles = ceil_div(cur_k_eff, K0)
            cur_a_row_stride = ceil_div(cur_k_eff, L1_LINE_BYTES)
            cur_b_lines = cur_k_tiles * n_tiles * 4

            cur_a_l1 = a_base ^ (spec.l1_bufs["a"].pp_xor if (kc & 1) and spec.l1_bufs["a"].pp_xor else 0)
            cur_b_l1 = b_base ^ (spec.l1_bufs["b"].pp_xor if (kc & 1) and spec.l1_bufs["b"].pp_xor else 0)
            did_ld = False

            # P0-1: Wait for prior MXU consumption before overwriting reused L1 slot
            if need_war and kc >= reuse_gap:
                ops.append(wait_event(PipeId.TMA_LD, 1 << e_m2t, consume=1, comment=f"TMA_LD wait MXU WAR slice {kc}"))

            if not cfg.a_in_l1:
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(act_dt)), "LD_A attr"))
                if fast_1x1:
                    # 1x1, s=1, p=0, d=1 zero-expansion fastpath -> TMA_LOAD_2D
                    ext_stride_a = cfg.ext_strides_b.get("a", in_c_bytes)
                    ops.append(
                        cfg_seti(
                            CsrId.CSR_TMA_LD_SHAPE,
                            pack_csr_tma_shape(m_pix, cur_ic, pad_byte),
                            f"Conv1x1 LD_A shape cur_ic={cur_ic} pad_val={pad_byte:#04x}",
                        )
                    )
                    ops.append(
                        cfg_seti(
                            CsrId.CSR_TMA_LD_STRIDE,
                            pack_csr_tma_stride(ext_stride_a, cur_a_row_stride),
                            "Conv1x1 LD_A stride",
                        )
                    )
                    idx = len(ops)
                    ops.append(
                        tma_load_2d_lit(
                            spec.ext_base_ids["a"],
                            cur_a_l1,
                            im2["fmap_ext_off32"] + cur_ic_off,
                            zero_pad_en=1,
                            comment=f"Conv1x1 TMA_LOAD_2D slice {kc}",
                        )
                    )
                else:
                    ops.append(
                        cfg_seti(
                            CsrId.CSR_TMA_LD_STRIDE,
                            pack_csr_tma_stride(im2["fmap_ext_off32"], cur_a_row_stride),
                            f"Im2Col fmap_ext_off32={im2['fmap_ext_off32']}",
                        )
                    )
                    ops.append(
                        cfg_seti(
                            CsrId.CSR_TMA_LD_SHAPE,
                            pack_csr_tma_shape(m_pix, cur_k_eff, pad_byte),
                            f"Im2Col cur_k_eff={cur_k_eff} pad_val={pad_byte:#04x} (act_zp={cfg.act_zp})",
                        )
                    )
                    ops.append(
                        cfg_seti(
                            CsrId.CSR_IM2COL_FMAP,
                            pack_csr_im2col_fmap(im2["in_h"], im2["in_w"], im2["in_c"], int(act_dt), layout=0),
                            "Im2Col FMAP",
                        )
                    )
                    ops.append(
                        cfg_seti(
                            CsrId.CSR_IM2COL_KERNEL,
                            pack_csr_im2col_kernel(
                                im2["kh"],
                                im2["kw"],
                                im2["stride_h"],
                                im2["stride_w"],
                                im2["pad_top"],
                                im2["pad_bottom"],
                                im2["pad_left"],
                                im2["pad_right"],
                                im2["dil_h"],
                                im2["dil_w"],
                            ),
                            "Im2Col KERNEL",
                        )
                    )
                    ops.append(
                        cfg_seti(
                            CsrId.CSR_IM2COL_TILE,
                            pack_csr_im2col_tile(
                                im2["out_w"],
                                im2["oh_start"],
                                im2["ow_start"],
                                m_pix,
                                cur_ic,
                            ),
                            f"Im2Col TILE cur_ic={cur_ic}",
                        )
                    )
                    idx = len(ops)
                    ops.append(
                        tma_load_im2col(
                            spec.ext_base_ids["a"],
                            cur_a_l1,
                            oh_off=im2["oh_off"],
                            ic_tile_off=cur_ic_off,
                            pad_en=1,
                            out_layout=0,
                            comment=f"Conv2D TMA_LOAD_IM2COL(out_layout=0) slice {kc} cur_ic={cur_ic}",
                        )
                    )
                if ld_a_first is None:
                    ld_a_first = idx
                ld_a_last = idx
                did_ld = True

            if not cfg.b_in_l1:
                b_ext_off = cfg.ext_offsets.get("b", 0) + kc * full_b_step_bytes
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(wgt_dt)), "LD_B attr"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cur_b_lines, L1_LINE_BYTES, 0), f"LD_B shape lines={cur_b_lines}"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(L1_LINE_BYTES, 1), "LD_B stride"))
                idx_b = len(ops)
                ops.append(
                    tma_load_2d_lit(
                        spec.ext_base_ids["b"],
                        cur_b_l1,
                        b_ext_off,
                        zero_pad_en=0,
                        comment=f"Conv2D LD_B 6D slice {kc} lines={cur_b_lines}",
                    )
                )
                if ld_b_first is None:
                    ld_b_first = idx_b
                ld_b_last = idx_b
                did_ld = True

            if did_ld:
                ops.append(set_event(PipeId.TMA_LD, 1 << e_t2m, f"Conv2D slice {kc} loaded"))
                ops.append(wait_event(PipeId.MXU, 1 << e_t2m, consume=1, comment=f"MXU wait slice {kc}"))

            if cur_k_tiles != prev_mxu_k_tiles:
                ops.append(
                    cfg_seti(
                        CsrId.CSR_MXU_SHAPE,
                        pack_csr_mxu_shape(m_tiles, n_tiles, cur_k_tiles, int(wgt_dt)),
                        f"Conv2D MXU shape mt={m_tiles},nt={n_tiles},kt={cur_k_tiles}",
                    )
                )
                prev_mxu_k_tiles = cur_k_tiles

            idx_m = len(ops)
            ops.append(
                mxu_gemm(
                    acc_addr,
                    cur_a_l1,
                    cur_b_l1,
                    act_dtype=int(act_dt),
                    acc_en=0 if kc == 0 else 1,
                    wgt_same_as_act=1 if act_dt == wgt_dt else 0,
                    comment=f"Conv2D MXU_GEMM slice {kc} kt={cur_k_tiles}",
                )
            )
            if mxu_first is None:
                mxu_first = idx_m
            mxu_last = idx_m

            # P0-1: Signal WAR slot release for slices whose L1 buffer will be overwritten later
            if need_war and kc < spec.k_chunks - reuse_gap:
                ops.append(set_event(PipeId.MXU, 1 << e_m2t, f"MXU release L1 slot slice {kc}"))

        # Auxiliary PPU tables (bias / per-channel scale+zp / residual)
        aux_loaded = False
        q = cfg.quant_cfg
        p = cfg.postop_cfg
        residual_order = str((spec.extra or {}).get("residual_order", "")).strip().lower()
        need_post_add_relu = residual_order == "add_then_relu" and spec.res_add_en

        if spec.bias_en and not cfg.bias_in_l1:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT32), "LD Bias INT32"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(2 * n_tiles, L1_LINE_BYTES, 0), "LD Bias shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(L1_LINE_BYTES, 1), "LD Bias stride"))
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids.get("bias", spec.ext_base_ids.get("b", 0)),
                    spec.l1_bufs["bias"].base_line,
                    cfg.ext_offsets.get("bias", 0),
                    comment="Conv2D LD Bias",
                )
            )
            aux_loaded = True

        if q.gran == 1 and not cfg.quant_l1_loaded:
            for qrole in ("scale", "zp"):
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT16), f"LD {qrole}"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(n_tiles, L1_LINE_BYTES, 0), f"LD {qrole} shape"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(L1_LINE_BYTES, 1), f"LD {qrole} stride"))
                ops.append(
                    tma_load_2d_lit(
                        spec.ext_base_ids.get(qrole, spec.ext_base_ids.get("b", 0)),
                        spec.l1_bufs[qrole].base_line,
                        cfg.ext_offsets.get(qrole, 0),
                        comment=f"Conv2D LD {qrole}",
                    )
                )
            aux_loaded = True

        out_row_stride = n_tiles if out_dt == DType.FP16 else ceil_div(n_tiles * N0 * out_b, L1_LINE_BYTES)
        if spec.res_add_en and not cfg.res_in_l1:
            res_ext_stride = cfg.ext_strides_b.get("res", cfg.n_valid * out_b)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(out_dt)), "LD Res"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(m_pix, cfg.n_valid * out_b, 0), "LD Res shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(res_ext_stride, out_row_stride), "LD Res stride"))
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids.get("res", spec.ext_base_ids.get("a", 4)),
                    spec.l1_bufs["res"].base_line,
                    cfg.ext_offsets.get("res", 0),
                    comment="Conv2D LD Res",
                )
            )
            aux_loaded = True

        ops.append(set_event(PipeId.MXU, 1 << e_m2p, "Conv2D MXU done"))
        ops.append(wait_event(PipeId.PPU, 1 << e_m2p, consume=1, comment="PPU wait MXU"))
        if aux_loaded:
            e_t2p = cfg.events["tma_to_ppu"]
            ops.append(set_event(PipeId.TMA_LD, 1 << e_t2p, "Conv2D aux loaded"))
            ops.append(wait_event(PipeId.PPU, 1 << e_t2p, consume=1, comment="PPU wait aux"))

        # PPU_STORE CSRs (enforce act_type=0 when splitting ResNet-18 add_then_relu)
        eff_postop = p
        if need_post_add_relu and p.act_type != 0:
            from .base import PostOpCsrParams

            eff_postop = PostOpCsrParams(
                res_add_en=1,
                round_mode=p.round_mode,
                act_type=0,
                clamp_max=p.clamp_max,
                clamp_min=p.clamp_min,
            )

        res_l1 = spec.l1_bufs["res"].base_line if spec.res_add_en else 0
        ops.append(cfg_seti(int(CsrId.CSR_QUANT_0) + spec.quant_slot, pack_csr_quant(q), "Conv2D CSR_QUANT"))
        ops.append(cfg_seti(int(CsrId.CSR_POSTOP_0) + spec.postop_slot, pack_csr_postop(eff_postop), "Conv2D CSR_POSTOP"))
        ops.append(
            cfg_seti(
                CsrId.CSR_PPU_ATTR,
                pack_csr_ppu_attr(res_l1, out_row_stride, int(out_dt), spec.postop_slot, spec.quant_slot),
                f"Conv2D CSR_PPU_ATTR out_dtype={spec.out_dtype}",
            )
        )
        ppu_idx = len(ops)
        ops.append(
            ppu_store(
                out_base,
                acc_addr,
                bias_l1=spec.l1_bufs["bias"].base_line if spec.bias_en else 0,
                out_dtype=int(out_dt),
                bias_en=int(spec.bias_en),
                acc_is_fp32=0,
                comment=f"Conv2D PPU_STORE({spec.out_dtype}={int(out_dt):#x})",
            )
        )

        # Optional Step 2 for ResNet-18 ReLU(Conv2(x) + x): PPU_STORE(res=1, act=NONE) -> VEC_MAX(relu_zp)
        vec_relu_idx: Optional[int] = None
        if need_post_add_relu:
            e_p2v = cfg.events["ppu_to_vec"]
            ops.append(set_event(PipeId.PPU, 1 << e_p2v, "PPU ResAdd done -> VEC ReLU"))
            ops.append(wait_event(PipeId.VEC, 1 << e_p2v, consume=1, comment="VEC wait PPU ResAdd"))
            s_relu = SCALAR_BASE + 4
            ops.append(movi(s_relu, cfg.relu_zp, comment=f"S4 = relu_zp({cfg.relu_zp})"))
            ops.append(
                cfg_seti(
                    CsrId.CSR_VEC_SHAPE,
                    pack_csr_vec_shape(rows=m_pix, vec_len=cfg.n_valid, row_stride_lines=out_row_stride, row_bcast_en=0),
                    "Post-ResAdd ReLU VEC shape",
                )
            )
            vec_relu_idx = len(ops)
            ops.append(
                vec_max(
                    out_base,
                    out_base,
                    s_relu,
                    dtype=int(out_dt),
                    src1_scalar=1,
                    comment="ResNet-18 Option A split: VEC_MAX(Conv+x, relu_zp)",
                )
            )

        tma_st_idx: Optional[int] = None
        if cfg.out_to_ddr:
            e_p2s = cfg.events["ppu_to_st"]
            src_pipe = PipeId.VEC if need_post_add_relu else PipeId.PPU
            ops.append(set_event(src_pipe, 1 << e_p2s, "Conv2D out ready"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_p2s, consume=1, comment="ST wait Conv2D"))
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid * out_b)
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(out_dt)), f"ST {spec.out_dtype}"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(m_pix, cfg.n_valid * out_b, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, out_row_stride), "ST stride"))
            tma_st_idx = len(ops)
            ops.append(
                tma_store_2d_lit(
                    spec.ext_base_ids["out"],
                    cfg.ext_offsets.get("out", 0),
                    out_base,
                    comment="Conv2D TMA_STORE_2D",
                )
            )

        if ld_a_first is not None and ld_a_last is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", ld_a_first, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", ld_a_last, loop_depth=0))
        if ld_b_first is not None and ld_b_last is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "b", ld_b_first, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "b", ld_b_last, loop_depth=0))
        if mxu_first is not None and mxu_last is not None:
            anchors.append(SyncAnchor("l1_read_start", "MXU", "a", mxu_first, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "MXU", "a", mxu_last, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_start", "MXU", "b", mxu_first, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "MXU", "b", mxu_last, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_start", "PPU", "out", ppu_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_end", "PPU", "out", ppu_idx, loop_depth=0))
        if vec_relu_idx is not None:
            anchors.append(SyncAnchor("l1_read_start", "VEC", "out", vec_relu_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "VEC", "out", vec_relu_idx, loop_depth=0))
        if tma_st_idx is not None:
            anchors.append(SyncAnchor("l1_read_start", "TMA_ST", "out", tma_st_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "TMA_ST", "out", tma_st_idx, loop_depth=0))

        used_evts = validate_segment_events(ops)
        seg = KernelSegment(ops=tuple(ops), anchors=tuple(anchors), used_events=used_evts, intra_event_count=len(used_evts))
        seg.validate()
        return seg


def _build_conv2d_proposal(
    env: TacticEnv,
    cost_cache: Optional[TacticCostCache],
    *,
    tactic_id: str,
    tier: int,
    m_tile: int,
    n_tile: int,
    ic_tile: int,
    loop_order: str,
    xbg_weight_resident: bool,
    notes: str,
) -> Optional[TacticProposal]:
    ca = _extract_conv2d_attrs(env)
    kh, kw, in_c, oc, oh, ow = ca["KH"], ca["KW"], ca["C"], ca["OC"], ca["OH"], ca["OW"]
    m_total = oh * ow
    k_eff_total = kh * kw * in_c
    ic_tile = max(1, min(in_c, ic_tile))
    k_slice = kh * kw * ic_tile
    if k_slice > IBUF_A_MAX_KT_BYTES and not (kh == 1 and kw == 1):
        return None
    mt = ceil_div(m_tile, M0)
    nt = ceil_div(n_tile, N0)
    if mt * nt * M0 * N0 * 4 > ACC_BANK_BYTES:
        return None
    kt = ceil_div(k_slice, K0)
    m_chunks = ceil_div(m_total, m_tile)
    n_chunks = ceil_div(oc, n_tile)
    k_chunks = ceil_div(in_c, ic_tile)

    fam = Conv2dInt8Kernel()
    res = fam.resources(
        m_tile,
        k_slice,
        n_tile,
        k_chunks=k_chunks,
        bias_en=env.bias_en,
        res_add_en=env.res_add_en,
        per_channel=env.per_channel,
        double_buf=(k_chunks >= 2),
        act_zp=env.act_zp,
        relu_zp=env.relu_zp,
        out_dtype=env.out_dtype,
        xbg_weight_pong=xbg_weight_resident,
    )
    phys_k0 = int(env.sku_params.get("phys_k0", 8))
    axi_bpc = int(env.sku_params.get("axi_data_bits", 256)) // 8
    out_b = dtype_bytes(env.out_dtype)

    t_mxu_tile = estimate_t_mxu(mt, nt, kt, phys_k0, 0) + max(0, k_chunks - 1) * estimate_t_mxu(mt, nt, kt, phys_k0, 1)
    t_ppu_tile = estimate_t_ppu(mt, nt, bias_en=env.bias_en, per_channel=env.per_channel)

    im2col_a_bytes = m_total * kh * kw * in_c * n_chunks
    wgt_bytes = k_eff_total * oc if xbg_weight_resident else k_eff_total * oc * m_chunks
    out_bytes = m_total * oc * out_b
    ddr_read_bytes = (0 if env.cascade_in_l1 else im2col_a_bytes) + wgt_bytes

    t_ld_total = estimate_t_tma_ld(ddr_read_bytes, axi_bpc)
    t_mxu_total = m_chunks * n_chunks * t_mxu_tile
    t_ppu_total = m_chunks * n_chunks * t_ppu_tile
    t_st_total = 0 if env.cascade_out_l1 else estimate_t_tma_st(out_bytes, axi_bpc)
    t_vec_total = 0
    conflict_factor = 1.035 if xbg_weight_resident else 1.083
    analytical_total = int(max(t_ld_total, t_mxu_total, t_ppu_total, t_st_total) * conflict_factor) + TILE_CTRL_OVERHEAD_CYC

    # Check canonical Level-2 CA cache
    skey = canonical_shape_key(
        "conv2d_int8",
        {
            "N": ca["N"],
            "H": ca["H"],
            "W": ca["W"],
            "C": ca["C"],
            "KH": kh,
            "KW": kw,
            "OC": oc,
            "SH": ca["SH"],
            "SW": ca["SW"],
            "PT": ca["PT"],
            "PB": ca["PB"],
            "PL": ca["PL"],
            "PR": ca["PR"],
            "DH": ca["DH"],
            "DW": ca["DW"],
            "act_dtype": env.act_dtype,
            "wgt_dtype": env.wgt_dtype,
            "out_dtype": env.out_dtype,
        },
    )
    total_cycles = analytical_total
    cost_source = "analytical"
    eff_cache = cost_cache if cost_cache is not None else env.cost_cache
    if eff_cache is not None:
        hit = eff_cache.get(
            env.sku_name,
            "conv2d_int8",
            tactic_id,
            skey,
            sku_sha256=env.sku_sha256,
            isa_sha256=env.isa_sha256,
            ca_preset=env.ca_preset,
        )
        if hit is not None and type(getattr(hit, "ca_cycles", None)) is int and hit.ca_cycles > 0:
            total_cycles = hit.ca_cycles
            cost_source = "ca_cache"

    ideal_ops = 2 * m_total * k_eff_total * oc
    peak_ops_per_cyc = 2 * M0 * phys_k0 * N0
    est_mfu = min(1.0, (ideal_ops / peak_ops_per_cyc) / max(1, total_cycles))

    h_tile = max(1, min(oh, ceil_div(m_tile, max(1, min(ow, m_tile)))))
    w_tile = max(1, min(ow, m_tile // max(1, h_tile)))
    return TacticProposal(
        op_kind="conv2d_int8",
        tactic_id=tactic_id,
        tier=tier,
        m_tile=m_tile,
        k_tile=k_slice,
        n_tile=n_tile,
        m_chunks=m_chunks,
        k_chunks=k_chunks,
        n_chunks=n_chunks,
        loop_order=loop_order,
        inter_tile_pp=(k_chunks >= 2),
        resources=res,
        expected_bindings=(
            TensorBinding("a", loc="L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=0),
            TensorBinding("b", loc="DDR", already_loaded=False, bank_group=1),
            TensorBinding("out", loc="L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
        ),
        pipe_cycles=PipeCycleBreakdown(
            t_tma_ld=t_ld_total,
            t_mxu=t_mxu_total,
            t_ppu=t_ppu_total,
            t_vec=t_vec_total,
            t_tma_st=t_st_total,
            total_cycles=total_cycles,
            cost_source=cost_source,
        ),
        ddr_read_bytes=ddr_read_bytes,
        est_mfu=est_mfu,
        notes=notes,
        tile_axes={"H": h_tile, "W": w_tile, "OC": n_tile, "IC": ic_tile, "M": m_tile, "K": k_slice, "N": n_tile},
        chunk_axes={"M": m_chunks, "K": k_chunks, "N": n_chunks, "IC": k_chunks, "OC": n_chunks},
        strip_axis="H",
        candidate_layouts={"a": "NHWC", "b": "FRACTAL_6D", "out": "NHWC"},
    )


@register_tactic("conv2d_int8", "tier1_conv2d_fallback", tier=1)
def _tactic_conv2d_tier1_fallback(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    ca = _extract_conv2d_attrs(env)
    kh, kw, in_c, oc = ca["KH"], ca["KW"], ca["C"], ca["OC"]
    m_total = ca["OH"] * ca["OW"]
    m_tile = min(64, align_up(min(m_total, 64), M0))
    n_tile = min(32, align_up(min(oc, 32), N0))
    ic_tile = min(in_c, max_ibuf_a_ic_tile_bytes(kh, kw))
    prop = _build_conv2d_proposal(
        env,
        cost_cache,
        tactic_id="tier1_conv2d_fallback",
        tier=1,
        m_tile=m_tile,
        n_tile=n_tile,
        ic_tile=ic_tile,
        loop_order="MN",
        xbg_weight_resident=False,
        notes="Tier-1 universal Conv2D fallback (IBUF_A K_slice<=256, single-BG safe)",
    )
    return [prop] if prop is not None else []


@register_tactic("conv2d_int8", "conv2d_xbg_32x128x256", tier=2)
def _tactic_conv2d_xbg_32x128x256(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    """Tier-2 OPT-I2-L1-XBG cross-BG weight-resident strategy targeting YOLOv8s 3x3 MFU >= 55%."""
    ca = _extract_conv2d_attrs(env)
    kh, kw, in_c, oc = ca["KH"], ca["KW"], ca["C"], ca["OC"]
    m_total = ca["OH"] * ca["OW"]
    m_tile = min(32, align_up(min(m_total, 32), M0))
    n_tile = min(128, align_up(min(oc, 128), N0))
    # Ensure 16 KB ACC bound (m_tiles * n_tiles <= 16)
    while ceil_div(m_tile, M0) * ceil_div(n_tile, N0) > 16 and n_tile > N0:
        n_tile -= N0
    ic_tile = min(in_c, max_ibuf_a_ic_tile_bytes(kh, kw))
    prop = _build_conv2d_proposal(
        env,
        cost_cache,
        tactic_id="conv2d_xbg_32x128x256",
        tier=2,
        m_tile=m_tile,
        n_tile=n_tile,
        ic_tile=ic_tile,
        loop_order="NM",
        xbg_weight_resident=True,
        notes="Tier-2 OPT-I2-L1-XBG cross-BG weight residency (M_t<=32, N_t<=128, K_slice<=256)",
    )
    return [prop] if prop is not None else []


@register_tactic("conv2d_int8", "conv2d_1x1_fastpath", tier=2)
def _tactic_conv2d_1x1_fastpath(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    """Tier-2 1x1, s=1, p=0, d=1 zero-Im2Col-expansion fastpath (TMA_LOAD_2D)."""
    ca = _extract_conv2d_attrs(env)
    if not (
        ca["KH"] == 1
        and ca["KW"] == 1
        and ca["SH"] == 1
        and ca["SW"] == 1
        and ca["PT"] == 0
        and ca["PB"] == 0
        and ca["PL"] == 0
        and ca["PR"] == 0
        and ca["DH"] == 1
        and ca["DW"] == 1
    ):
        return []
    m_total = ca["OH"] * ca["OW"]
    m_tile = min(32, align_up(min(m_total, 32), M0))
    n_tile = min(128, align_up(min(ca["OC"], 128), N0))
    ic_tile = min(ca["C"], IBUF_A_MAX_KT_BYTES)
    prop = _build_conv2d_proposal(
        env,
        cost_cache,
        tactic_id="conv2d_1x1_fastpath",
        tier=2,
        m_tile=m_tile,
        n_tile=n_tile,
        ic_tile=ic_tile,
        loop_order="NM",
        xbg_weight_resident=True,
        notes="Tier-2 1x1 s=1 p=0 zero-expansion TMA_LOAD_2D fastpath",
    )
    return [prop] if prop is not None else []


__all__ = [
    "IBUF_A_MAX_KT_BYTES",
    "IM2COL_MAX_OUT_PIX",
    "IM2COL_MAX_IC_BYTES",
    "max_ibuf_a_ic_tile_bytes",
    "compute_conv2d_halo",
    "pack_conv2d_weight_int8",
    "pack_conv2d_ic_sliced_weight_int8",
    "Conv2dInt8Kernel",
]
