"""Single-source hardware primitive latency library (shared by 3.1, 3.2b, and 1.4 CA Model).

Design-Doc: verif/ca_model/p1_ca_model_lld.md, sw/compiler/docs/3.2b_scheduler_l1_lld.md, sw/kernels/docs/p1_kernels_lld.md
Sections: §4.2.3, §5.2.1, §5.2.2, §5.2.3, §6.2.3, 附录 A.4, 附录 C.2, §3.2.2, §2.2
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Eliminates three-way drift between compiler cost_model, kernel query_tactics(), and ca_model
by centralizing per-primitive cycle equations derived from `arch/configs/npu_sku_params.jsonc`.
Also provides thin compatibility re-exports of `sw/common/shape_key.py` helpers.
"""
from __future__ import annotations

from typing import Tuple

from sw.common.shape_key import (
    CANONICAL_OP_KINDS,
    canonical_op_kind,
    canonical_shape_key,
    compute_canonical_jsonc_sha256,
)
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS

M0: int = COMMON_PARAMS["M0"]
K0: int = COMMON_PARAMS["K0"]
N0: int = COMMON_PARAMS["N0"]
L1_LINE_BYTES: int = COMMON_PARAMS["L1_LINE_BYTES"]

# Hardware pipeline constants synced with 2.1 RTL & 1.4 CA Model (p1_ca_model_lld.md §4.2.3 / §5.2.1 / §5.2.2 / Appendix C.2)
TILE_CTRL_OVERHEAD_CYC: int = 32   # Per-tile CSR setup & cross-pipe event dispatch overhead
MXU_FILL_LAT_CYC: int = 4          # L_fill = 4: cmd init (1) + 1st L1 sync read return (1) + array entry align (2)
MXU_PIPE_DRAIN_CYC: int = 3        # D_pipe = 3: 3-stage mac_pe drain (AREG/BREG + MREG + PREG -> aux_reg snapshot)
MXU_DRAIN_LAT_CYC: int = 2         # L_drain = 2: final ACC we commit to idle (1) + retire handshake clear busy (1)
AXI_STARTUP_CYC: int = 16          # AXI4 read/write burst startup latency
PPU_PIPE_DRAIN_CYC: int = 3        # 3-stage fused fixed-point PPU pipeline drain latency (INT8/UINT8)
PPU_FP16_PIPE_DRAIN_CYC: int = 5   # 5-stage non-fused FP32 dequant PPU pipeline drain latency (FP16=0x8, 4..5 configurable)
VEC_LANE_WIDTH: int = 16           # 16-lane Vector ALU width (INT8/UINT8/INT16/FP16; 8-lane for INT32/FP32)
VEC_FMA_CAST_PIPE_DRAIN_CYC: int = 3  # 3-stage balanced valid/ready pipeline for VEC_FMA & VEC_CAST
VEC_SFU_LANE_WIDTH: int = 8        # 8-lane SFU / 256 B active LUT cache lookup width
LUT_CACHE_LOAD_CYC: int = 8        # 8-cycle cold-load / snoop-reload penalty for 256 B active LUT cache
IM2COL_INIT_CYC: int = 3           # L_im2col_init = 3: 1-cyc precheck + 2-cyc Stage-0a/0b address pipe fill
RESIZE_OOB_PRECHECK_CYC: int = 2   # L_oob = 2: 2-cyc overflow-free OOB precheck multiplier


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def pp_span(lines: int) -> int:
    return 2 * next_pow2(lines)


def estimate_t_mxu(m_tiles: int, n_tiles: int, k_tiles: int, phys_k0: int, acc_en: int) -> int:
    """Exact closed-form T_mxu equation synced with 2.1 3-stage mac_pe (D_pipe = 3).

    Frozen equation (`p1_ca_model_lld.md` §5.2.1, Appendix C.2):
        T_start  = max(L_fill + L_w4, 16 if acc_en else 0)  # L_fill = 4, L_w4 = 0 for INT8
        T_acc_rw = (32 + D_pipe) if acc_en else 16          # 35 cyc (acc_en=1) vs 16 cyc (acc_en=0)
        T_MXU    = T_start + T_comp + (N_out - 1) * max(T_comp, T_acc_rw) + 16 + D_pipe + L_drain
    """
    f_k = K0 // phys_k0
    n_out = m_tiles * n_tiles
    t_comp = k_tiles * f_k
    t_acc_rw = (32 + MXU_PIPE_DRAIN_CYC) if acc_en else 16
    t_start = max(MXU_FILL_LAT_CYC, 16) if acc_en else MXU_FILL_LAT_CYC
    return t_start + t_comp + (n_out - 1) * max(t_comp, t_acc_rw) + 16 + MXU_PIPE_DRAIN_CYC + MXU_DRAIN_LAT_CYC


def estimate_t_tma_ld(total_bytes: int, axi_bytes_per_cyc: int) -> int:
    """Estimated TMA_LD cycles for transferring `total_bytes` over AXI4 read bus."""
    if total_bytes <= 0:
        return 0
    return ceil_div(total_bytes, axi_bytes_per_cyc) + AXI_STARTUP_CYC


def estimate_t_tma_st(total_bytes: int, axi_bytes_per_cyc: int) -> int:
    """Estimated TMA_ST cycles for writing `total_bytes` over AXI4 write bus."""
    if total_bytes <= 0:
        return 0
    return ceil_div(total_bytes, axi_bytes_per_cyc) + AXI_STARTUP_CYC


def estimate_t_ppu(
    m_tiles: int,
    n_tiles: int,
    bias_en: bool = False,
    per_channel: bool = False,
    *,
    out_dtype: str = "INT8",
) -> int:
    """Estimated PPU_STORE target-state cycles for draining `m_tiles * n_tiles` 16x16 ACC blocks.

    Frozen target equation (`p1_ca_model_lld.md` §5.2.2, `3.2b_scheduler_l1_lld.md` §3.2.2 / Appendix C.1):
        T_PPU,tgt = 2 * n_t * (I_bias + I_per_ch) + 16 * m_t * n_t + L_ppu_pipe(out_dtype)
    where L_ppu_pipe = 3 for INT8/UINT8 (0x0/0x1) and 5 for FP16 (0x8, 4..5 configurable).
    """
    preload = (2 * n_tiles if bias_en else 0) + (2 * n_tiles if per_channel else 0)
    drain = PPU_FP16_PIPE_DRAIN_CYC if out_dtype.upper() == "FP16" else PPU_PIPE_DRAIN_CYC
    return preload + m_tiles * n_tiles * 16 + drain


def estimate_t_aux_fix(
    n_tiles: int,
    axi_bytes_per_cyc: int,
    bias_en: bool = False,
    per_channel: bool = False,
) -> int:
    """Estimated TMA_LD cycles for fixed per-channel auxiliary tables (INT32 bias, UINT16 scale, INT16 zp)."""
    cyc = 0
    if bias_en:
        cyc += estimate_t_tma_ld(64 * n_tiles, axi_bytes_per_cyc)
    if per_channel:
        cyc += 2 * estimate_t_tma_ld(32 * n_tiles, axi_bytes_per_cyc)
    return cyc


def estimate_ii_aux(
    m_tiles: int,
    n_tiles: int,
    k_chunks: int,
    axi_bytes_per_cyc: int,
    *,
    bias_en: bool = False,
    per_channel: bool = False,
    res_add_en: bool = False,
    loop_order: str = "MN",
) -> int:
    """Closed-form `II_aux` auxiliary TMA_LD bottleneck lower bound (`p1_ca_model_lld.md` Appendix C.2)."""
    if k_chunks < 1:
        raise ValueError(f"k_chunks must be >= 1, got {k_chunks}")
    if loop_order not in ("MN", "NM"):
        raise ValueError(f"loop_order must be 'MN' or 'NM', got {loop_order!r}")
    t_aux_fix = estimate_t_aux_fix(n_tiles, axi_bytes_per_cyc, bias_en=bias_en, per_channel=per_channel)
    t_aux_res = estimate_t_tma_ld((m_tiles * M0) * (n_tiles * N0), axi_bytes_per_cyc) if res_add_en else 0
    if k_chunks == 1 and loop_order == "NM":
        return t_aux_res
    return t_aux_fix + t_aux_res


def estimate_t_vec(num_elements: int, passes: int = 1) -> int:
    """Estimated 16-lane Vector ALU cycles for `num_elements` over `passes` sweeps."""
    if num_elements <= 0:
        return 0
    return passes * ceil_div(num_elements, VEC_LANE_WIDTH) + 4


# ---------------------------------------------------------------------------
# Phase 2A-2 Vision CNN Analytical Cycle & Traffic Primitives (§4.2.3 / §5.2.2–§5.2.3)
# ---------------------------------------------------------------------------

def estimate_t_im2col(
    out_pix_cnt: int,
    kh: int,
    kw: int,
    ic_tile_bytes: int,
    axi_bytes_per_cyc: int,
    *,
    out_layout: int = 0,
    valid_taps: int | None = None,
) -> int:
    """Analytical cycle estimate for TMA_LOAD_IM2COL (`p1_ca_model_lld.md` §4.2.3).

    Out-of-bounds pad taps generate 0 AXI reads; L1 Port M0 write lines reflect
    `out_layout=0` (MXU row-major) vs `out_layout=1` (Flat per-tap).
    """
    if out_pix_cnt <= 0 or kh <= 0 or kw <= 0 or ic_tile_bytes <= 0:
        return 0
    if out_layout == 0:
        s_min = ceil_div(kh * kw * ic_tile_bytes, L1_LINE_BYTES)
        l_wr = out_pix_cnt * s_min
    else:
        s_fmin = ceil_div(ic_tile_bytes, L1_LINE_BYTES)
        l_wr = kh * kw * out_pix_cnt * s_fmin
    d_l1 = IM2COL_INIT_CYC + l_wr + 2
    n_valid = (kh * kw * out_pix_cnt) if valid_taps is None else max(0, valid_taps)
    d_axi = estimate_t_tma_ld(n_valid * ic_tile_bytes, axi_bytes_per_cyc) if n_valid > 0 else 0
    return max(d_l1, d_axi)


def estimate_t_resize(
    out_h: int,
    out_w: int,
    c_lines: int,
    *,
    mode: int = 0,
    div_cycles: int = 2,
) -> int:
    """Analytical cycle estimate for TMA_RESIZE (`p1_ca_model_lld.md` §4.2.3).

    - mode=0 (Nearest, II=1): L_oob(2) + L_div + L_out + 1
    - mode=1 (Bilinear 8-Lane, II=4): L_oob(2) + L_div + 4 * L_out + 2
    """
    if out_h <= 0 or out_w <= 0 or c_lines <= 0:
        return 0
    l_out = out_h * out_w * c_lines
    if mode == 0:
        return RESIZE_OOB_PRECHECK_CYC + div_cycles + l_out + 1
    return RESIZE_OOB_PRECHECK_CYC + div_cycles + 4 * l_out + 2


def estimate_t_vec_fma(
    rows: int,
    vec_len: int,
    *,
    elem_bytes: int = 4,
    src1_scalar: bool = False,
) -> int:
    """Analytical cycle estimate for 3-stage VEC_FMA with single Port M7 read floor (§5.2.2)."""
    if rows <= 0 or vec_len <= 0:
        return 0
    w_vec = 8 if elem_bytes >= 4 else VEC_LANE_WIDTH
    b_row = ceil_div(vec_len, w_vec)
    n_l1_srcs = 2 if src1_scalar else 3
    n_rd_row = n_l1_srcs * ceil_div(vec_len * elem_bytes, L1_LINE_BYTES)
    return VEC_FMA_CAST_PIPE_DRAIN_CYC + rows * max(b_row, n_rd_row)


def estimate_t_vec_cast(
    rows: int,
    vec_len: int,
    *,
    src_elem_bytes: int = 1,
    dst_elem_bytes: int = 4,
) -> int:
    """Analytical cycle estimate for 3-stage VEC_CAST (5x5 matrix, §5.2.2)."""
    if rows <= 0 or vec_len <= 0:
        return 0
    w_src = 8 if src_elem_bytes >= 4 else VEC_LANE_WIDTH
    w_dst = 8 if dst_elem_bytes >= 4 else VEC_LANE_WIDTH
    w_cast = min(w_src, w_dst)
    return VEC_FMA_CAST_PIPE_DRAIN_CYC + rows * ceil_div(vec_len, w_cast)


def estimate_t_silu_lut(
    rows: int,
    vec_len: int,
    *,
    lut_cold_miss: bool = False,
) -> int:
    """Analytical cycle estimate for 8-Lane VEC_SFU(LUT) with 256 B active cache (§5.2.2)."""
    if rows <= 0 or vec_len <= 0:
        return 0
    l_miss = LUT_CACHE_LOAD_CYC if lut_cold_miss else 0
    return l_miss + 3 + rows * ceil_div(vec_len, VEC_SFU_LANE_WIDTH)


def estimate_t_lut_load(axi_bytes_per_cyc: int, num_banks: int = 1) -> int:
    """Analytical cycle estimate for TMA_LOAD_2D -> LUT_SRAM direct bypass write (§4.2.3)."""
    if num_banks <= 0:
        return 0
    l_wr = 8 * num_banks
    return max(2 + l_wr, estimate_t_tma_ld(256 * num_banks, axi_bytes_per_cyc))


def estimate_conv2d_io_bytes(
    n: int,
    ih: int,
    iw: int,
    ic: int,
    oc: int,
    kh: int,
    kw: int,
    oh: int,
    ow: int,
    *,
    act_bytes: int = 1,
    wgt_bytes: int = 1,
    out_bytes: int = 1,
    per_channel: bool = True,
) -> Tuple[int, int]:
    """Return `(ext_io_min_bytes, im2col_stream_bytes)` for Conv2D (`p1_ca_model_lld.md` Table 5-1b)."""
    b_aux = (8 * oc) if per_channel else 0
    wgt_b = wgt_bytes * oc * kh * kw * ic
    out_b = out_bytes * n * oh * ow * oc
    min_in_b = act_bytes * n * ih * iw * ic
    im2col_in_b = act_bytes * n * oh * ow * kh * kw * ic
    return (min_in_b + wgt_b + out_b + b_aux, im2col_in_b + wgt_b + out_b + b_aux)


def estimate_dwconv_cycles_and_bytes(
    n: int,
    ih: int,
    iw: int,
    c: int,
    kh: int,
    kw: int,
    oh: int,
    ow: int,
    *,
    src1_scalar: bool = False,
    per_channel: bool = True,
) -> Tuple[int, int]:
    """Return `(vec_fma_cycles, ext_io_min_bytes)` for DWConv INT8 via VEC_FMA(INT32, §5.2.2–§5.2.3)."""
    out_pix = n * oh * ow
    t_fma = kh * kw * estimate_t_vec_fma(out_pix, c, elem_bytes=4, src1_scalar=src1_scalar)
    b_aux = (8 * c) if per_channel else 0
    io_bytes = n * ih * iw * c + c * kh * kw + out_pix * c + b_aux
    return t_fma, io_bytes


def estimate_maxpool2d_cycles_and_bytes(
    n: int,
    ih: int,
    iw: int,
    c: int,
    kh: int,
    kw: int,
    oh: int,
    ow: int,
    *,
    separable: bool = False,
) -> Tuple[int, int]:
    """Return `(vec_max_cycles, ext_io_min_bytes)` for MaxPool2d INT8 via VEC_MAX (§5.2.3)."""
    out_pix = n * oh * ow
    passes = ((kh - 1) + (kw - 1)) if separable else max(1, kh * kw - 1)
    t_vec = passes * (2 + out_pix * ceil_div(c, VEC_LANE_WIDTH))
    io_bytes = n * ih * iw * c + out_pix * c
    return t_vec, io_bytes


__all__ = [
    "CANONICAL_OP_KINDS",
    "canonical_op_kind",
    "canonical_shape_key",
    "compute_canonical_jsonc_sha256",
    "M0",
    "K0",
    "N0",
    "L1_LINE_BYTES",
    "TILE_CTRL_OVERHEAD_CYC",
    "MXU_FILL_LAT_CYC",
    "MXU_PIPE_DRAIN_CYC",
    "MXU_DRAIN_LAT_CYC",
    "AXI_STARTUP_CYC",
    "PPU_PIPE_DRAIN_CYC",
    "PPU_FP16_PIPE_DRAIN_CYC",
    "VEC_LANE_WIDTH",
    "VEC_FMA_CAST_PIPE_DRAIN_CYC",
    "VEC_SFU_LANE_WIDTH",
    "LUT_CACHE_LOAD_CYC",
    "IM2COL_INIT_CYC",
    "RESIZE_OOB_PRECHECK_CYC",
    "ceil_div",
    "next_pow2",
    "pp_span",
    "estimate_t_mxu",
    "estimate_t_tma_ld",
    "estimate_t_tma_st",
    "estimate_t_ppu",
    "estimate_t_aux_fix",
    "estimate_ii_aux",
    "estimate_t_vec",
    "estimate_t_im2col",
    "estimate_t_resize",
    "estimate_t_vec_fma",
    "estimate_t_vec_cast",
    "estimate_t_silu_lut",
    "estimate_t_lut_load",
    "estimate_conv2d_io_bytes",
    "estimate_dwconv_cycles_and_bytes",
    "estimate_maxpool2d_cycles_and_bytes",
]
