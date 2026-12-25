"""Bit-exact integer arithmetic, signed RNE/RTZ rounding, and PPU_STORE Option A pipeline.

Design-Doc: verif/pv_model/p1_pv_model_lld.md, arch/specs/npu_isa_v1.md
Sections: §4.2.3, §4.2.4, §4.3
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations


def s8(val: int) -> int:
    v = val & 0xFF
    return v - 256 if v >= 128 else v


def s16(val: int) -> int:
    v = val & 0xFFFF
    return v - 65536 if v >= 32768 else v


def s32(val: int) -> int:
    v = val & 0xFFFF_FFFF
    return v - 0x1_0000_0000 if v >= 0x8000_0000 else v


def wrap_i8(val: int) -> int:
    return s8(val)


def wrap_i32(val: int) -> int:
    return s32(val)


def sat_i8(val: int) -> int:
    if val < -128:
        return -128
    if val > 127:
        return 127
    return val


def sat_i32(val: int) -> int:
    if val < -0x8000_0000:
        return -0x8000_0000
    if val > 0x7FFF_FFFF:
        return 0x7FFF_FFFF
    return val


def shift_round_signed(prod: int, shift: int, round_mode: int) -> int:
    """Bit-exact signed right shift with RNE (0) or RTZ (1), 0 <= shift <= 47 (PM Ruling #15)."""
    if shift == 0:
        return prod
    neg = prod < 0
    mag = -prod if neg else prod
    quot = mag >> shift
    rem = mag & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if round_mode == 0:  # RNE (ties to even)
        if rem > half or (rem == half and (quot & 1) == 1):
            quot += 1
    # round_mode == 1 (RTZ): keep truncated magnitude quot
    return -quot if neg else quot


def ppu_elem_int8(
    acc_i32: int,
    bias_i32: int,
    scale_u16: int,
    shift_u8: int,
    zp_i16: int,
    round_mode: int,
    act_type: int,
    clamp_min_i16: int,
    clamp_max_i16: int,
    res_add_en: bool,
    res_i8: int,
) -> int:
    """Locked PPU_STORE Option A INT8 pipeline (PM Ruling #15):
    Bias(int64) -> ScaleMul(u16) -> SignedShiftRound(RNE/RTZ) + ZP(i16)
    -> Act/Clamp -> ResidualAdd(i8) -> FinalSat[-128, 127].
    """
    # Stage 1: Bias (64-bit, no premature INT32 wrap) + unsigned 16-bit multiplier
    v = int(acc_i32) + int(bias_i32)
    prod = v * (scale_u16 & 0xFFFF)

    # Stage 2: Signed shift-round + ZP + Act/Clamp
    q = shift_round_signed(prod, shift_u8, round_mode) + int(zp_i16)
    if act_type == 1:  # RELU
        if q < zp_i16:
            q = zp_i16
    elif act_type in (2, 3):  # CLAMP / RELU6 (deterministic min(max(q, min), max))
        if q < clamp_min_i16:
            q = clamp_min_i16
        if q > clamp_max_i16:
            q = clamp_max_i16

    # Stage 3: Optional residual add + final INT8 saturation
    if res_add_en:
        q = q + int(res_i8)
    return sat_i8(q)
