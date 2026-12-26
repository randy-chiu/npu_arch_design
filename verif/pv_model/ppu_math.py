"""Bit-exact integer, IEEE-754 FP16/FP32, Resize Q16.16, and PPU_STORE Option A arithmetic.

Design-Doc: verif/pv_model/p1_pv_model_lld.md, arch/specs/npu_isa_v1.md
Sections: §4.2.3, §4.2.4, §4.2.6, §4.2.8, §4.3.1, §4.3.2
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from typing import Optional, Tuple

from sw.compiler.ir.npu_isa_v1 import DType


def s8(val: int) -> int:
    v = val & 0xFF
    return v - 256 if v >= 128 else v


def u8(val: int) -> int:
    return val & 0xFF


def s16(val: int) -> int:
    v = val & 0xFFFF
    return v - 65536 if v >= 32768 else v


def u16(val: int) -> int:
    return val & 0xFFFF


def s32(val: int) -> int:
    v = val & 0xFFFF_FFFF
    return v - 0x1_0000_0000 if v >= 0x8000_0000 else v


def wrap_i8(val: int) -> int:
    return s8(val)


def wrap_u8(val: int) -> int:
    return val & 0xFF


def wrap_i16(val: int) -> int:
    return s16(val)


def wrap_i32(val: int) -> int:
    return s32(val)


def sat_i8(val: int) -> int:
    if val < -128:
        return -128
    if val > 127:
        return 127
    return val


def sat_u8(val: int) -> int:
    if val < 0:
        return 0
    if val > 255:
        return 255
    return val


def sat_i16(val: int) -> int:
    if val < -32768:
        return -32768
    if val > 32767:
        return 32767
    return val


def sat_i32(val: int) -> int:
    if val < -0x8000_0000:
        return -0x8000_0000
    if val > 0x7FFF_FFFF:
        return 0x7FFF_FFFF
    return val


def shift_round_signed(prod: int, shift: int, round_mode: int) -> int:
    """Bit-exact signed right shift with RNE (0) or RTZ (1), 0 <= shift <= 47."""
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


def round_rne_u16(val_u16: int, shift: int) -> int:
    """Unsigned RNE right shift (used by TMA_RESIZE Q0.8 weights in [0, 256])."""
    return shift_round_signed(val_u16 & 0xFFFF, shift, 0)


def fp16_scale_to_step_q16(scale_u16: int) -> Optional[int]:
    """Pure-integer FP16 -> unsigned 32-bit Q16.16 ceiling reciprocal (ISA §5.15.1 / LLD §4.2.6).

    Returns None when scale is <= 0, NaN, Inf, or overflows Q16.16 (e == 0 && m <= 256).
    """
    scale_u16 &= 0xFFFF
    s = (scale_u16 >> 15) & 1
    e = (scale_u16 >> 10) & 0x1F
    m = scale_u16 & 0x3FF
    if s == 1 or e == 31:
        return None
    if e == 0:
        if m <= 256:  # zero or scale <= 2^-16 -> step_q16 >= 2^32
            return None
        num = 1 << 40
        return (num + m - 1) // m
    num = 1 << (41 - e)
    den = 1024 + m
    return (num + den - 1) // den


# ---------------------------------------------------------------------------
# Pure-integer IEEE-754 binary16 / binary32 arithmetic (zero host-float drift)
# ---------------------------------------------------------------------------

_FP32_QNAN = 0x7FC0_0000
_FP16_QNAN = 0x7E00


def _fp32_is_nan(bits: int) -> bool:
    return ((bits >> 23) & 0xFF) == 0xFF and (bits & 0x7FFFFF) != 0


def _fp32_is_inf(bits: int) -> bool:
    return ((bits >> 23) & 0xFF) == 0xFF and (bits & 0x7FFFFF) == 0


def _fp32_is_zero(bits: int) -> bool:
    return (bits & 0x7FFF_FFFF) == 0


def _fp32_unpack_finite(bits: int) -> Tuple[int, int, int]:
    """Unpack non-zero finite FP32 into (sign, sig, exp2) where val = (-1)^s * sig * 2^exp2."""
    s = (bits >> 31) & 1
    e = (bits >> 23) & 0xFF
    m = bits & 0x7FFFFF
    if e == 0:
        return (s, m, -149)
    return (s, (1 << 23) | m, e - 150)


def _pack_fp32_rne_from_int_exp2(s: int, mag: int, exp2: int) -> int:
    """Pack exact positive magnitude (-1)^s * mag * 2^exp2 into IEEE-754 binary32 RNE."""
    if mag == 0:
        return s << 31
    k = mag.bit_length() - 1
    e_unb = exp2 + k
    if e_unb >= -126:
        sh = k - 23
        if sh <= 0:
            q = mag << (-sh)
        else:
            q = mag >> sh
            rem = mag & ((1 << sh) - 1)
            half = 1 << (sh - 1)
            if rem > half or (rem == half and (q & 1) == 1):
                q += 1
            if q == (1 << 24):
                q >>= 1
                e_unb += 1
        if e_unb > 127:
            return (s << 31) | (0xFF << 23)
        return (s << 31) | ((e_unb + 127) << 23) | (q & 0x7FFFFF)

    # Subnormal / underflow range: LSB weight is 2^-149
    sh = -149 - exp2
    if sh <= 0:
        q = mag << (-sh)
    elif sh > mag.bit_length() + 1:
        q = 0
    else:
        q = mag >> sh
        rem = mag & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
    if q == 0:
        return s << 31
    if q == (1 << 23):
        return (s << 31) | (1 << 23)
    return (s << 31) | q


def fp16_to_fp32_bits(h: int) -> int:
    """Exact lossless IEEE-754 FP16 -> FP32 bit conversion."""
    h &= 0xFFFF
    s = (h >> 15) & 1
    e = (h >> 10) & 0x1F
    m = h & 0x3FF
    if e == 0:
        if m == 0:
            return s << 31
        exp32 = 113  # 127 - 14
        while (m & 0x400) == 0:
            m <<= 1
            exp32 -= 1
        return (s << 31) | (exp32 << 23) | ((m & 0x3FF) << 13)
    if e == 31:
        if m == 0:
            return (s << 31) | (0xFF << 23)
        return _FP32_QNAN
    return (s << 31) | ((e + 112) << 23) | (m << 13)


def int33_to_fp32_rne_bits(v: int) -> int:
    """Bit-exact signed integer (33-bit / 64-bit) -> IEEE-754 FP32 RNE."""
    if v == 0:
        return 0
    s = 1 if v < 0 else 0
    mag = -v if v < 0 else v
    return _pack_fp32_rne_from_int_exp2(s, mag, 0)


def fp32_mul_rne_bits(a_bits: int, b_bits: int) -> int:
    """Bit-exact non-fused IEEE-754 binary32 multiply (RNE, zero double-rounding)."""
    a_bits &= 0xFFFF_FFFF
    b_bits &= 0xFFFF_FFFF
    if _fp32_is_nan(a_bits) or _fp32_is_nan(b_bits):
        return _FP32_QNAN
    rs = ((a_bits >> 31) ^ (b_bits >> 31)) & 1
    a_inf = _fp32_is_inf(a_bits)
    b_inf = _fp32_is_inf(b_bits)
    a_zero = _fp32_is_zero(a_bits)
    b_zero = _fp32_is_zero(b_bits)
    if (a_inf and b_zero) or (b_inf and a_zero):
        return _FP32_QNAN
    if a_inf or b_inf:
        return (rs << 31) | (0xFF << 23)
    if a_zero or b_zero:
        return rs << 31
    _, sig_a, exp2_a = _fp32_unpack_finite(a_bits)
    _, sig_b, exp2_b = _fp32_unpack_finite(b_bits)
    return _pack_fp32_rne_from_int_exp2(rs, sig_a * sig_b, exp2_a + exp2_b)


def fp32_add_rne_bits(a_bits: int, b_bits: int) -> int:
    """Bit-exact non-fused IEEE-754 binary32 add (RNE)."""
    a_bits &= 0xFFFF_FFFF
    b_bits &= 0xFFFF_FFFF
    if _fp32_is_nan(a_bits) or _fp32_is_nan(b_bits):
        return _FP32_QNAN
    sa = (a_bits >> 31) & 1
    sb = (b_bits >> 31) & 1
    a_inf = _fp32_is_inf(a_bits)
    b_inf = _fp32_is_inf(b_bits)
    if a_inf and b_inf:
        return a_bits if sa == sb else _FP32_QNAN
    if a_inf:
        return a_bits
    if b_inf:
        return b_bits
    a_zero = _fp32_is_zero(a_bits)
    b_zero = _fp32_is_zero(b_bits)
    if a_zero and b_zero:
        return (1 << 31) if (sa == 1 and sb == 1) else 0
    if a_zero:
        return b_bits
    if b_zero:
        return a_bits

    _, sig_a, exp2_a = _fp32_unpack_finite(a_bits)
    _, sig_b, exp2_b = _fp32_unpack_finite(b_bits)
    exp2_min = exp2_a if exp2_a <= exp2_b else exp2_b
    va = sig_a << (exp2_a - exp2_min)
    vb = sig_b << (exp2_b - exp2_min)
    total = (-va if sa else va) + (-vb if sb else vb)
    if total == 0:
        return 0  # IEEE-754 RNE exact cancellation -> +0.0
    rs = 1 if total < 0 else 0
    return _pack_fp32_rne_from_int_exp2(rs, -total if total < 0 else total, exp2_min)


def _fp32_lt(a_bits: int, b_bits: int) -> bool:
    """IEEE-754 ordered strictly-less-than for non-NaN binary32 values."""
    if _fp32_is_zero(a_bits) and _fp32_is_zero(b_bits):
        return False
    sa = (a_bits >> 31) & 1
    sb = (b_bits >> 31) & 1
    if sa != sb:
        return sa == 1
    ma = a_bits & 0x7FFF_FFFF
    mb = b_bits & 0x7FFF_FFFF
    return (ma > mb) if sa == 1 else (ma < mb)


def fp32_to_fp16_bits(f32_bits: int, round_mode: int) -> int:
    """Bit-exact IEEE-754 FP32 -> FP16 (RNE=0 / RTZ=1) covering Subnormal/0x0400/±65520/NaN."""
    f32_bits &= 0xFFFF_FFFF
    s = (f32_bits >> 31) & 1
    e32 = (f32_bits >> 23) & 0xFF
    m32 = f32_bits & 0x7FFFFF

    if e32 == 0xFF:
        if m32 != 0:
            return _FP16_QNAN
        return (s << 15) | 0x7C00
    if e32 == 0:
        # Both ±0.0 and FP32 subnormals (|x| < 2^-126 << 2^-25) map to signed zero
        return s << 15

    e_unb = e32 - 127
    sig24 = (1 << 23) | m32

    if e_unb >= -14:
        q = sig24 >> 13
        rem = sig24 & 0x1FFF
        half = 0x1000
        if round_mode == 0:  # RNE
            if rem > half or (rem == half and (q & 1) == 1):
                q += 1
        if q == 0x800:
            q = 0x400
            e_unb += 1
        if e_unb > 15:
            if round_mode == 0:
                return (s << 15) | 0x7C00  # ±Inf
            return (s << 15) | 0x7BFF      # ±65504.0 (RTZ)
        return (s << 15) | ((e_unb + 15) << 10) | (q & 0x3FF)

    if e_unb >= -24:
        d = -14 - e_unb  # 1..10
        sh = 13 + d      # 14..23
        q = sig24 >> sh
        rem = sig24 & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if round_mode == 0:  # RNE
            if rem > half or (rem == half and (q & 1) == 1):
                q += 1
        if q == 0x400:
            return (s << 15) | 0x0400  # Promote to min normal preserving sign
        return (s << 15) | q

    # Deep underflow (e_unb < -24): RNE rounds up to 0x0001 strictly above 2^-25
    if round_mode == 0 and e_unb == -25 and m32 != 0:
        return (s << 15) | 0x0001
    return s << 15


def int_to_fp16_bits(v: int, round_mode: int, sat_en: int) -> int:
    """Bit-exact exact integer -> IEEE-754 FP16 for VEC_CAST (ISA §5.34 / LLD §4.2.8)."""
    if v == 0:
        return 0x0000
    s = 1 if v < 0 else 0
    mag = -v if v < 0 else v
    k = mag.bit_length() - 1
    if k <= 10:
        q = mag << (10 - k)
        return (s << 15) | ((k + 15) << 10) | (q & 0x3FF)
    sh = k - 10
    q = mag >> sh
    rem = mag & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    if round_mode == 0:  # RNE
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
    if q == 0x800:
        q = 0x400
        k += 1
    if k > 15:
        if round_mode == 1:  # RTZ always clamps finite overflow to ±65504
            return (s << 15) | 0x7BFF
        return (s << 15) | (0x7BFF if sat_en else 0x7C00)
    return (s << 15) | ((k + 15) << 10) | (q & 0x3FF)


def fp16_to_int(h: int, dst_dtype: int, round_mode: int, sat_en: int) -> int:
    """Bit-exact IEEE-754 FP16 -> INT8/UINT8/INT16/INT32 for VEC_CAST (ISA §5.34 / LLD §4.2.8)."""
    if dst_dtype == int(DType.INT8):
        dmin, dmax, wrap_fn = -128, 127, wrap_i8
    elif dst_dtype == int(DType.UINT8):
        dmin, dmax, wrap_fn = 0, 255, wrap_u8
    elif dst_dtype == int(DType.INT16):
        dmin, dmax, wrap_fn = -32768, 32767, wrap_i16
    elif dst_dtype == int(DType.INT32):
        dmin, dmax, wrap_fn = -0x8000_0000, 0x7FFF_FFFF, wrap_i32
    else:
        raise ValueError(f"Unsupported integer dst_dtype {dst_dtype:#x}")

    h &= 0xFFFF
    s = (h >> 15) & 1
    e = (h >> 10) & 0x1F
    m = h & 0x3FF

    if e == 31:
        if m != 0:
            return 0  # NaN -> safe 0
        return dmin if s else dmax  # -Inf -> dst_min, +Inf -> dst_max
    if e == 0:
        return 0  # ±0.0 and Subnormal (< 2^-14 < 0.5) -> 0

    e_unb = e - 15
    sig = (1 << 10) | m
    sh = 10 - e_unb
    if sh <= 0:
        mag = sig << (-sh)
    elif sh > 12:
        mag = 0
    else:
        mag = sig >> sh
        rem = sig & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if round_mode == 0:  # RNE
            if rem > half or (rem == half and (mag & 1) == 1):
                mag += 1

    n = -mag if s else mag
    if sat_en:
        if n < dmin:
            return dmin
        if n > dmax:
            return dmax
        return n
    return wrap_fn(n)


# ---------------------------------------------------------------------------
# PPU_STORE Option A element pipelines (INT8 / UINT8 / FP16=0x8)
# ---------------------------------------------------------------------------

def ppu_elem_fixed(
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
    res_val: int,
    out_is_uint8: bool = False,
) -> int:
    """Locked PPU_STORE Option A fixed-point pipeline (INT8=0x0 / UINT8=0x1).

    Bias(int64) -> ScaleMul(u16) -> SignedShiftRound(RNE/RTZ) + ZP(i16)
    -> Act/Clamp (Stage 4) -> ResidualAdd (Stage 5, pre-extended by res_dtype) -> Sat.
    """
    v = int(acc_i32) + int(bias_i32)
    prod = v * (scale_u16 & 0xFFFF)

    q = shift_round_signed(prod, shift_u8, round_mode) + int(zp_i16)
    if act_type == 1:  # RELU
        if q < zp_i16:
            q = zp_i16
    elif act_type in (2, 3):  # CLAMP / RELU6
        if q < clamp_min_i16:
            q = clamp_min_i16
        if q > clamp_max_i16:
            q = clamp_max_i16

    if res_add_en:
        q = q + int(res_val)
    return sat_u8(q) if out_is_uint8 else sat_i8(q)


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
    """Locked PPU_STORE Option A INT8 pipeline (backward-compatible wrapper)."""
    return ppu_elem_fixed(
        acc_i32=acc_i32,
        bias_i32=bias_i32,
        scale_u16=scale_u16,
        shift_u8=shift_u8,
        zp_i16=zp_i16,
        round_mode=round_mode,
        act_type=act_type,
        clamp_min_i16=clamp_min_i16,
        clamp_max_i16=clamp_max_i16,
        res_add_en=res_add_en,
        res_val=res_i8,
        out_is_uint8=False,
    )


def ppu_elem_uint8(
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
    res_val: int,
) -> int:
    """Locked PPU_STORE Option A UINT8 (0x1) pipeline."""
    return ppu_elem_fixed(
        acc_i32=acc_i32,
        bias_i32=bias_i32,
        scale_u16=scale_u16,
        shift_u8=shift_u8,
        zp_i16=zp_i16,
        round_mode=round_mode,
        act_type=act_type,
        clamp_min_i16=clamp_min_i16,
        clamp_max_i16=clamp_max_i16,
        res_add_en=res_add_en,
        res_val=res_val,
        out_is_uint8=True,
    )


def ppu_elem_fp16(
    acc_i32: int,
    bias_i32: int,
    scale_fp16_u16: int,
    zp_fp16_u16: int,
    round_mode: int,
    act_type: int,
    clamp_min_fp16_u16: int,
    clamp_max_fp16_u16: int,
    res_add_en: bool,
    res_fp16_u16: int,
) -> int:
    """Locked PPU_STORE Option A FP16 (0x8) non-fused 5-step FP32 RNE pipeline (LLD §4.2.8).

    Returns raw 16-bit IEEE-754 binary16 word.
    """
    v0 = int(acc_i32) + int(bias_i32)
    f0 = int33_to_fp32_rne_bits(v0)
    s32_f = fp16_to_fp32_bits(scale_fp16_u16)
    z32_f = fp16_to_fp32_bits(zp_fp16_u16)
    f1 = fp32_add_rne_bits(fp32_mul_rne_bits(f0, s32_f), z32_f)

    # Stage 4: Act before ResAdd (Option A)
    f2 = f1
    if not _fp32_is_nan(f2):
        if act_type == 1:  # RELU: strictly < +0.0 -> +0.0
            if _fp32_lt(f2, 0x0000_0000):
                f2 = 0x0000_0000
        elif act_type in (2, 3):  # CLAMP / RELU6
            lo = fp16_to_fp32_bits(clamp_min_fp16_u16)
            hi = fp16_to_fp32_bits(clamp_max_fp16_u16)
            if not _fp32_is_nan(lo) and _fp32_lt(f2, lo):
                f2 = lo
            if not _fp32_is_nan(hi) and _fp32_lt(hi, f2):
                f2 = hi

    # Stage 5: Optional FP16 residual add in FP32 RNE
    f3 = fp32_add_rne_bits(f2, fp16_to_fp32_bits(res_fp16_u16)) if res_add_en else f2

    # Stage 6: FP32 -> FP16 (RNE or RTZ)
    return fp32_to_fp16_bits(f3, round_mode)
