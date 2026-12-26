"""Strictly independent pure-Python IEEE-754 FP64 & Fraction golden mathematical references.

Design-Doc: verif/docs/4.2_kernel_qa_lld.md
Sections: §3.1, §3.2, §3.3, §3.4, 附录 A
Contracts: sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc

BLIND-TEST INVARIANT (4.2 Kernel QA):
    ZERO imports from verif/pv_model/ or sw/kernels/ or sw/compiler/!
    Uses Python IEEE-754 binary64 float (53-bit exact integer mantissa) and
    fractions.Fraction native mathematical round() (ties-to-even) / int() (RTZ)
    to independently break any common-mode PV/RTL bug across GEMM/VEC and
    Phase 2A-2 Vision CNN 6 operators + PPU UINT8/FP16 & ResNet-18 Option A.
"""
from __future__ import annotations

import math
import struct
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


def _clamp_i8(x: int) -> int:
    return -128 if x < -128 else (127 if x > 127 else x)


def _clamp_u8(x: int) -> int:
    return 0 if x < 0 else (255 if x > 255 else x)


def _clamp_i16(x: int) -> int:
    return -32768 if x < -32768 else (32767 if x > 32767 else x)


def _clamp_i32(x: int) -> int:
    return -2147483648 if x < -2147483648 else (2147483647 if x > 2147483647 else x)


def _wrap_i8(x: int) -> int:
    v = x & 0xFF
    return v - 256 if v >= 128 else v


def _wrap_u8(x: int) -> int:
    return x & 0xFF


def _wrap_i16(x: int) -> int:
    v = x & 0xFFFF
    return v - 65536 if v >= 32768 else v


def _wrap_i32(x: int) -> int:
    v = x & 0xFFFFFFFF
    return v - 4294967296 if v >= 2147483648 else v


def _f32(x: float) -> float:
    """Round an IEEE-754 float to exact binary32 (RNE)."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def int_to_fp32_rne(v: int) -> float:
    """Exact single-rounding int -> IEEE-754 binary32 (RNE, zero double rounding)."""
    iv = int(v)
    if iv == 0:
        return 0.0
    sign = 1 if iv < 0 else 0
    mag = -iv if iv < 0 else iv
    bl = mag.bit_length()
    if bl <= 24:
        return _f32(float(iv))
    shift = bl - 24
    q = mag >> shift
    rem = mag & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (q & 1) == 1):
        q += 1
        if q == (1 << 24):
            q >>= 1
            shift += 1
    exp = (bl - 1) + 127
    if (bl - 1) != (shift + 23):
        exp = shift + 23 + 127
    if exp >= 0xFF:
        return float("-inf") if sign else float("inf")
    u32 = (sign << 31) | ((exp & 0xFF) << 23) | (q & 0x7FFFFF)
    return struct.unpack("<f", struct.pack("<I", u32))[0]


def fp16_bits_to_fp32(bits: int) -> float:
    """Decode IEEE-754 binary16 bit pattern (uint16) to exact binary32 float."""
    val = struct.unpack("<e", struct.pack("<H", int(bits) & 0xFFFF))[0]
    return _f32(val)


def float_to_fp16_bits_exact(val: float, round_mode: str = "RNE") -> int:
    """Pure-Python bit-exact IEEE-754 binary32 -> binary16 conversion (RNE / RTZ).

    Matches ISA v1.0 §5.23:
      - NaN canonicalizes to 0x7E00
      - RNE: |f| >= 65520.0 -> +/-Inf (0x7C00 / 0xFC00)
      - RTZ: finite |f| > 65504.0 -> +/-65504.0 (0x7BFF / 0xFBFF)
    """
    f = _f32(val)
    u32 = struct.unpack("<I", struct.pack("<f", f))[0]
    sign = (u32 >> 31) & 1
    exp = (u32 >> 23) & 0xFF
    frac = u32 & 0x7FFFFF

    if exp == 0xFF:
        if frac != 0:
            return 0x7E00
        return (sign << 15) | 0x7C00
    if exp == 0:
        return sign << 15

    e = exp - 127
    if round_mode not in ("RNE", "RTZ"):
        raise ValueError(f"Unsupported round_mode for FP16 conversion: {round_mode!r}")

    if e >= 16:
        if round_mode == "RNE":
            return (sign << 15) | 0x7C00
        return (sign << 15) | 0x7BFF

    if e >= -14:
        exp16 = e + 15
        q = frac >> 13
        rem = frac & 0x1FFF
        half = 0x1000
        if round_mode == "RNE" and (rem > half or (rem == half and (q & 1) == 1)):
            q += 1
            if q == 1024:
                q = 0
                exp16 += 1
                if exp16 >= 31:
                    return (sign << 15) | 0x7C00
        return (sign << 15) | (exp16 << 10) | q

    if e >= -25:
        sig = (1 << 23) | frac
        shift = -1 - e  # e=-15 -> shift=14; e=-24 -> shift=23; e=-25 -> shift=24
        q = sig >> shift
        rem = sig & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if round_mode == "RNE" and (rem > half or (rem == half and (q & 1) == 1)):
            q += 1
        if q >= 1024:
            return (sign << 15) | (1 << 10)
        return (sign << 15) | q

    return sign << 15


def _round_fraction(frac: Fraction, round_mode: str) -> int:
    if round_mode == "RNE":
        return int(round(frac))
    if round_mode == "RTZ":
        return int(frac)
    raise ValueError(f"Unsupported round_mode: {round_mode!r}")


def _unpack_pads4(pads: Union[int, Sequence[int]]) -> Tuple[int, int, int, int]:
    if isinstance(pads, int):
        return (pads, pads, pads, pads)
    if len(pads) == 2:
        return (int(pads[0]), int(pads[0]), int(pads[1]), int(pads[1]))
    if len(pads) == 4:
        return (int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3]))
    raise ValueError(f"Invalid pads specification: {pads!r}")


def _unpack_pair(pair: Union[int, Sequence[int]]) -> Tuple[int, int]:
    if isinstance(pair, int):
        return (pair, pair)
    if len(pair) == 2:
        return (int(pair[0]), int(pair[1]))
    raise ValueError(f"Invalid 2D pair specification: {pair!r}")


# =============================================================================
# Track 1 & Track 2: P1 GEMM & Standalone Vector References (Unchanged API)
# =============================================================================


def ref_gemm_int8_fp64(
    a_i8: Sequence[Sequence[int]],
    b_i8: Sequence[Sequence[int]],
    bias_i32: Optional[Sequence[int]] = None,
    scale_u16: Sequence[int] = (1,),
    shift_u8: int = 0,
    zp_i16: Sequence[int] = (0,),
    round_mode: str = "RNE",
    act_type: str = "NONE",
    clamp_min: int = -128,
    clamp_max: int = 127,
    res_i8: Optional[Sequence[Sequence[int]]] = None,
) -> List[List[int]]:
    """Independent FP64 + exact Fraction reference for INT8 GEMM + Bias + Requant + Act + ResAdd."""
    m_len = len(a_i8)
    k_len = len(a_i8[0]) if m_len > 0 else 0
    n_len = len(b_i8[0]) if k_len > 0 else 0
    denom = 1 << shift_u8
    out: List[List[int]] = [[0] * n_len for _ in range(m_len)]

    for m in range(m_len):
        for n in range(n_len):
            acc_f64 = 0.0
            for k in range(k_len):
                acc_f64 += float(a_i8[m][k]) * float(b_i8[k][n])
            acc_exact = int(acc_f64)
            v = acc_exact + (int(bias_i32[n]) if bias_i32 is not None else 0)
            sc = int(scale_u16[0] if len(scale_u16) == 1 else scale_u16[n])
            zp = int(zp_i16[0] if len(zp_i16) == 1 else zp_i16[n])
            frac = Fraction(v * sc, denom)
            q = _round_fraction(frac, round_mode)
            q += zp
            if act_type == "RELU":
                q = max(q, zp)
            elif act_type in ("CLAMP", "RELU6"):
                q = min(max(q, clamp_min), clamp_max)
            elif act_type != "NONE":
                raise ValueError(f"Unsupported act_type: {act_type}")
            if res_i8 is not None:
                q += int(res_i8[m][n])
            out[m][n] = _clamp_i8(q)
    return out


def ref_gemm_real_fp64(
    a_f64: Sequence[Sequence[float]],
    b_f64: Sequence[Sequence[float]],
    bias_f64: Optional[Sequence[float]] = None,
    act_type: str = "NONE",
    res_f64: Optional[Sequence[Sequence[float]]] = None,
) -> List[List[float]]:
    """Pure floating-point FP64 matmul + bias + act + residual reference."""
    m_len = len(a_f64)
    k_len = len(a_f64[0]) if m_len > 0 else 0
    n_len = len(b_f64[0]) if k_len > 0 else 0
    out: List[List[float]] = [[0.0] * n_len for _ in range(m_len)]
    for m in range(m_len):
        for n in range(n_len):
            s = 0.0
            for k in range(k_len):
                s += float(a_f64[m][k]) * float(b_f64[k][n])
            if bias_f64 is not None:
                s += float(bias_f64[n])
            if act_type == "RELU":
                s = s if s > 0.0 else 0.0
            elif act_type == "RELU6":
                s = min(max(s, 0.0), 6.0)
            if res_f64 is not None:
                s += float(res_f64[m][n])
            out[m][n] = s
    return out


def ref_bias_add_int8(
    x_i8: Sequence[Sequence[int]],
    bias_i8: Sequence[int],
    sat_en: bool = True,
) -> List[List[int]]:
    op = _clamp_i8 if sat_en else _wrap_i8
    return [[op(int(x_i8[m][n]) + int(bias_i8[n])) for n in range(len(bias_i8))] for m in range(len(x_i8))]


def ref_relu_int8(x_i8: Sequence[Sequence[int]], zp: int = 0) -> List[List[int]]:
    return [[max(int(v), int(zp)) for v in row] for row in x_i8]


def ref_residual_add_int8(
    a_i8: Sequence[Sequence[int]],
    b_i8: Sequence[Sequence[int]],
    sat_en: bool = True,
) -> List[List[int]]:
    op = _clamp_i8 if sat_en else _wrap_i8
    return [
        [op(int(a_i8[m][n]) + int(b_i8[m][n])) for n in range(len(a_i8[m]))]
        for m in range(len(a_i8))
    ]


def cosine_similarity_fp64(u: Sequence[float], v: Sequence[float]) -> float:
    if len(u) != len(v):
        raise ValueError(f"Length mismatch: {len(u)} vs {len(v)}")
    dot = sum(float(a) * float(b) for a, b in zip(u, v))
    nu = math.sqrt(sum(float(a) * float(a) for a in u))
    nv = math.sqrt(sum(float(b) * float(b) for b in v))
    if nu == 0.0 and nv == 0.0:
        return 1.0
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return dot / (nu * nv)


# =============================================================================
# Phase 2A-2 Vision CNN 6-Op & PPU UINT8/FP16 Independent Oracles (§3.4)
# =============================================================================


def fold_conv_bn_fp64(
    w_oc_kh_kw_ic: Sequence[Sequence[Sequence[Sequence[float]]]],
    bias_f64: Optional[Sequence[float]],
    gamma: Sequence[float],
    beta: Sequence[float],
    mean: Sequence[float],
    var: Sequence[float],
    eps: float,
    *,
    s_in: float,
    z_in: int,
    s_out: float,
    z_out: int,
    shift_u8: Optional[int] = None,
) -> Dict[str, Any]:
    """Independent FP64 Conv2D + BN algebraic folding and per-channel quantization (Algo §4.4.1).

    Computes alpha_c = gamma_c / sqrt(var_c + eps), W'_c = alpha_c * W_c,
    b'_c = alpha_c * (b_c - mean_c) + beta_c, symmetric INT8 [-127, 127] weights,
    effective INT32 bias absorbing -z_in * sum(q_w), and uint16 requant multipliers.
    """
    oc = len(w_oc_kh_kw_ic)
    kh = len(w_oc_kh_kw_ic[0])
    kw = len(w_oc_kh_kw_ic[0][0])
    ic = len(w_oc_kh_kw_ic[0][0][0])

    w_folded: List[List[List[List[float]]]] = []
    b_folded: List[float] = []
    w_q: List[List[List[List[int]]]] = []
    s_w: List[float] = []
    bias_raw_i32: List[int] = []
    bias_eff_i32: List[int] = []

    for c in range(oc):
        alpha = float(gamma[c]) / math.sqrt(float(var[c]) + float(eps))
        b_c = float(bias_f64[c]) if bias_f64 is not None else 0.0
        b_prime = alpha * (b_c - float(mean[c])) + float(beta[c])
        b_folded.append(b_prime)

        wc_f = [
            [[alpha * float(w_oc_kh_kw_ic[c][r][s][k]) for k in range(ic)] for s in range(kw)]
            for r in range(kh)
        ]
        w_folded.append(wc_f)
        max_abs = max(abs(v) for plane in wc_f for row in plane for v in row)
        sc_w = (max_abs / 127.0) if max_abs > 0.0 else 1.0
        s_w.append(sc_w)

        q_c = [
            [
                [max(-127, min(127, int(round(wc_f[r][s][k] / sc_w)))) for k in range(ic)]
                for s in range(kw)
            ]
            for r in range(kh)
        ]
        w_q.append(q_c)
        w_sum = sum(v for plane in q_c for row in plane for v in row)
        b_raw = int(round(b_prime / (float(s_in) * sc_w)))
        bias_raw_i32.append(b_raw)
        bias_eff_i32.append(b_raw - int(z_in) * w_sum)

    real_mults = [(float(s_in) * s_w[c]) / float(s_out) for c in range(oc)]
    max_m = max(real_mults) if real_mults else 1.0
    if shift_u8 is None:
        if max_m <= 0.0:
            eff_shift = 16
        else:
            # Choose largest shift in [0, 47] keeping max_m * 2^shift <= 65535
            eff_shift = max(0, min(47, int(math.floor(math.log2(65535.0 / max_m)))))
    else:
        eff_shift = int(shift_u8)

    scale_u16 = [
        max(1, min(65535, int(round(rm * (1 << eff_shift)))))
        for rm in real_mults
    ]
    return {
        "w_folded_f64": w_folded,
        "b_folded_f64": b_folded,
        "w_q_i8": w_q,
        "s_w": s_w,
        "bias_raw_i32": bias_raw_i32,
        "bias_eff_i32": bias_eff_i32,
        "scale_u16": scale_u16,
        "shift_u8": eff_shift,
        "zp_i16": [int(z_out)] * oc,
        "act_zp": int(z_in),
    }


def ref_conv2d_bn_int8_fp64(
    x_nhwc: Sequence[Sequence[Sequence[Sequence[int]]]],
    w_oc_kh_kw_ic: Sequence[Sequence[Sequence[Sequence[int]]]],
    *,
    bias_eff_i32: Optional[Sequence[int]] = None,
    scale_u16: Sequence[int] = (1,),
    shift_u8: int = 0,
    zp_i16: Sequence[int] = (0,),
    strides: Union[int, Sequence[int]] = (1, 1),
    pads: Union[int, Sequence[int]] = (0, 0, 0, 0),
    dilations: Union[int, Sequence[int]] = (1, 1),
    act_zp: int = 0,
    subtract_act_zp: bool = False,
    round_mode: str = "RNE",
    act_type: str = "NONE",
    clamp_min: Optional[int] = None,
    clamp_max: Optional[int] = None,
    res_nhwc: Optional[Sequence[Sequence[Sequence[Sequence[int]]]]] = None,
    out_dtype: str = "INT8",
    res_dtype: Optional[str] = None,
) -> List[List[List[List[int]]]]:
    """Independent 4D NHWC Conv2D (+ folded BN / pad_val=act_zp) FP64 + Fraction Oracle (§3.4.3 Oracle 1).

    When `subtract_act_zp=True`, skips out-of-bounds pixels entirely (since `(act_zp - act_zp)*w == 0`)
    and evaluates `sum_in((x - act_zp) * w) + bias_raw`.
    When `subtract_act_zp=False`, evaluates hardware-equivalent `sum_in(x * w) + sum_oob(act_zp * w) + bias_eff`,
    which is algebraically identical whenever `bias_eff = bias_raw - act_zp * sum_all(w)`.
    """
    n_batch = len(x_nhwc)
    in_h = len(x_nhwc[0])
    in_w = len(x_nhwc[0][0])
    in_c = len(x_nhwc[0][0][0])

    oc = len(w_oc_kh_kw_ic)
    kh = len(w_oc_kh_kw_ic[0])
    kw = len(w_oc_kh_kw_ic[0][0])
    if len(w_oc_kh_kw_ic[0][0][0]) != in_c:
        raise ValueError(f"Conv2D weight in_c mismatch: {len(w_oc_kh_kw_ic[0][0][0])} != {in_c}")

    sh, sw = _unpack_pair(strides)
    pt, pb, pl, pr = _unpack_pads4(pads)
    dh, dw = _unpack_pair(dilations)
    out_h = (in_h + pt + pb - dh * (kh - 1) - 1) // sh + 1
    out_w = (in_w + pl + pr - dw * (kw - 1) - 1) // sw + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"Non-positive Conv2D output shape: ({out_h}, {out_w})")

    dt_out = out_dtype.strip().upper()
    if dt_out not in ("INT8", "UINT8"):
        raise ValueError(f"ref_conv2d_bn_int8_fp64 supports INT8/UINT8 out_dtype, got {out_dtype!r}")
    c_min = (-128 if dt_out == "INT8" else 0) if clamp_min is None else int(clamp_min)
    c_max = (127 if dt_out == "INT8" else 255) if clamp_max is None else int(clamp_max)
    eff_res_dt = (res_dtype or dt_out).strip().upper()
    denom = 1 << shift_u8

    out: List[List[List[List[int]]]] = [
        [[[0] * oc for _ in range(out_w)] for _ in range(out_h)] for _ in range(n_batch)
    ]

    for nb in range(n_batch):
        for oh in range(out_h):
            for ow in range(out_w):
                for c_out in range(oc):
                    acc_f64 = 0.0
                    for r in range(kh):
                        ih = oh * sh - pt + r * dh
                        for s in range(kw):
                            iw = ow * sw - pl + s * dw
                            in_bounds = (0 <= ih < in_h) and (0 <= iw < in_w)
                            if subtract_act_zp:
                                if not in_bounds:
                                    continue
                                pix = x_nhwc[nb][ih][iw]
                                w_tap = w_oc_kh_kw_ic[c_out][r][s]
                                for c_in in range(in_c):
                                    acc_f64 += float(int(pix[c_in]) - int(act_zp)) * float(int(w_tap[c_in]))
                            else:
                                w_tap = w_oc_kh_kw_ic[c_out][r][s]
                                if in_bounds:
                                    pix = x_nhwc[nb][ih][iw]
                                    for c_in in range(in_c):
                                        acc_f64 += float(int(pix[c_in])) * float(int(w_tap[c_in]))
                                else:
                                    if act_zp != 0:
                                        for c_in in range(in_c):
                                            acc_f64 += float(int(act_zp)) * float(int(w_tap[c_in]))

                    v = int(acc_f64) + (int(bias_eff_i32[c_out]) if bias_eff_i32 is not None else 0)
                    sc = int(scale_u16[0] if len(scale_u16) == 1 else scale_u16[c_out])
                    zp = int(zp_i16[0] if len(zp_i16) == 1 else zp_i16[c_out])
                    q = _round_fraction(Fraction(v * sc, denom), round_mode) + zp
                    if act_type == "RELU":
                        q = max(q, zp)
                    elif act_type in ("CLAMP", "RELU6"):
                        q = min(max(q, c_min), c_max)
                    elif act_type != "NONE":
                        raise ValueError(f"Unsupported act_type: {act_type!r}")
                    if res_nhwc is not None:
                        rv = int(res_nhwc[nb][oh][ow][c_out])
                        if eff_res_dt == "UINT8":
                            rv = rv & 0xFF
                        elif eff_res_dt == "INT8":
                            rv = _wrap_i8(rv)
                        q += rv
                    out[nb][oh][ow][c_out] = _clamp_i8(q) if dt_out == "INT8" else _clamp_u8(q)
    return out


def ref_vec_fma_exact(
    a: int,
    b: int,
    c: int,
    *,
    dtype: str = "INT32",
    sat_en: bool = True,
) -> int:
    """Exact fused FMA `t = a * b + c` in unbounded integer arithmetic (verifying INT64 intermediate, ISA §5.28)."""
    dt = dtype.strip().upper()
    if dt == "INT8":
        va, vb, vc = _wrap_i8(a), _wrap_i8(b), _wrap_i8(c)
        t = va * vb + vc
        return _clamp_i8(t) if sat_en else _wrap_i8(t)
    if dt == "UINT8":
        va, vb, vc = _wrap_u8(a), _wrap_u8(b), _wrap_u8(c)
        t = va * vb + vc
        return _clamp_u8(t) if sat_en else _wrap_u8(t)
    if dt == "INT16":
        va, vb, vc = _wrap_i16(a), _wrap_i16(b), _wrap_i16(c)
        t = va * vb + vc
        return _clamp_i16(t) if sat_en else _wrap_i16(t)
    if dt == "INT32":
        va, vb, vc = _wrap_i32(a), _wrap_i32(b), _wrap_i32(c)
        t = va * vb + vc
        return _clamp_i32(t) if sat_en else _wrap_i32(t)
    raise ValueError(f"Unsupported VEC_FMA dtype: {dtype!r}")


def ref_dwconv_int8_fp64(
    x_nhwc: Sequence[Sequence[Sequence[Sequence[int]]]],
    w_kh_kw_c: Sequence[Sequence[Sequence[int]]],
    *,
    bias_i32: Optional[Sequence[int]] = None,
    strides: Union[int, Sequence[int]] = (1, 1),
    pads: Union[int, Sequence[int]] = (0, 0, 0, 0),
    dilations: Union[int, Sequence[int]] = (1, 1),
    act_zp: int = 0,
    subtract_act_zp: bool = False,
    out_dtype: str = "INT32",
    scale_u16: Optional[Sequence[int]] = None,
    shift_u8: int = 0,
    zp_i16: Sequence[int] = (0,),
    round_mode: str = "RNE",
    sat_en: bool = True,
) -> List[List[List[List[int]]]]:
    """Independent DWConv exact INT64-fused sliding-window Oracle (§3.4.3 Oracle 2)."""
    n_batch = len(x_nhwc)
    in_h = len(x_nhwc[0])
    in_w = len(x_nhwc[0][0])
    c_dim = len(x_nhwc[0][0][0])

    kh = len(w_kh_kw_c)
    kw = len(w_kh_kw_c[0])
    if len(w_kh_kw_c[0][0]) != c_dim:
        raise ValueError(f"DWConv weight C mismatch: {len(w_kh_kw_c[0][0])} != {c_dim}")

    sh, sw = _unpack_pair(strides)
    pt, pb, pl, pr = _unpack_pads4(pads)
    dh, dw = _unpack_pair(dilations)
    out_h = (in_h + pt + pb - dh * (kh - 1) - 1) // sh + 1
    out_w = (in_w + pl + pr - dw * (kw - 1) - 1) // sw + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"Non-positive DWConv output shape: ({out_h}, {out_w})")

    dt_out = out_dtype.strip().upper()
    denom = 1 << shift_u8
    out: List[List[List[List[int]]]] = [
        [[[0] * c_dim for _ in range(out_w)] for _ in range(out_h)] for _ in range(n_batch)
    ]

    for nb in range(n_batch):
        for oh in range(out_h):
            for ow in range(out_w):
                for ch in range(c_dim):
                    acc = int(bias_i32[ch]) if bias_i32 is not None else 0
                    for r in range(kh):
                        ih = oh * sh - pt + r * dh
                        for s in range(kw):
                            iw = ow * sw - pl + s * dw
                            in_bounds = (0 <= ih < in_h) and (0 <= iw < in_w)
                            if subtract_act_zp:
                                if not in_bounds:
                                    continue
                                xv = int(x_nhwc[nb][ih][iw][ch]) - int(act_zp)
                            else:
                                xv = int(x_nhwc[nb][ih][iw][ch]) if in_bounds else int(act_zp)
                            wv = int(w_kh_kw_c[r][s][ch])
                            acc = ref_vec_fma_exact(xv, wv, acc, dtype="INT32", sat_en=sat_en)

                    if scale_u16 is not None:
                        sc = int(scale_u16[0] if len(scale_u16) == 1 else scale_u16[ch])
                        zp = int(zp_i16[0] if len(zp_i16) == 1 else zp_i16[ch])
                        q = _round_fraction(Fraction(acc * sc, denom), round_mode) + zp
                        if dt_out == "INT8":
                            val = _clamp_i8(q)
                        elif dt_out == "UINT8":
                            val = _clamp_u8(q)
                        else:
                            val = _clamp_i32(q)
                    else:
                        if dt_out == "INT32":
                            val = _clamp_i32(acc) if sat_en else _wrap_i32(acc)
                        elif dt_out == "INT8":
                            val = _clamp_i8(acc) if sat_en else _wrap_i8(acc)
                        elif dt_out == "UINT8":
                            val = _clamp_u8(acc) if sat_en else _wrap_u8(acc)
                        elif dt_out == "FP16":
                            val = float_to_fp16_bits_exact(int_to_fp32_rne(acc), round_mode=round_mode)
                        else:
                            raise ValueError(f"Unsupported DWConv out_dtype: {out_dtype!r}")
                    out[nb][oh][ow][ch] = val
    return out


def ref_maxpool2d_exact(
    x_nhwc: Sequence[Sequence[Sequence[Sequence[int]]]],
    *,
    kernel_hw: Union[int, Sequence[int]] = (2, 2),
    strides: Union[int, Sequence[int]] = (1, 1),
    pads: Union[int, Sequence[int]] = (0, 0, 0, 0),
    dtype: str = "INT8",
) -> List[List[List[List[int]]]]:
    """Independent MaxPool2d exact valid-window Oracle (equivalent to pad_val=q_min, NEVER act_zp, §3.4.3 Oracle 3)."""
    dt = dtype.strip().upper()
    if dt == "INT8":
        q_min = -128
    elif dt == "UINT8":
        q_min = 0
    else:
        raise ValueError(f"ref_maxpool2d_exact supports INT8/UINT8, got {dtype!r}")

    n_batch = len(x_nhwc)
    in_h = len(x_nhwc[0])
    in_w = len(x_nhwc[0][0])
    c_dim = len(x_nhwc[0][0][0])

    kh, kw = _unpack_pair(kernel_hw)
    sh, sw = _unpack_pair(strides)
    pt, pb, pl, pr = _unpack_pads4(pads)
    out_h = (in_h + pt + pb - kh) // sh + 1
    out_w = (in_w + pl + pr - kw) // sw + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"Non-positive MaxPool2d output shape: ({out_h}, {out_w})")

    out: List[List[List[List[int]]]] = [
        [[[q_min] * c_dim for _ in range(out_w)] for _ in range(out_h)] for _ in range(n_batch)
    ]

    for nb in range(n_batch):
        for oh in range(out_h):
            for ow in range(out_w):
                for ch in range(c_dim):
                    best = q_min
                    for r in range(kh):
                        ih = oh * sh - pt + r
                        if not (0 <= ih < in_h):
                            continue
                        for s in range(kw):
                            iw = ow * sw - pl + s
                            if not (0 <= iw < in_w):
                                continue
                            v = int(x_nhwc[nb][ih][iw][ch])
                            if v > best:
                                best = v
                    out[nb][oh][ow][ch] = best
    return out


def ref_resize_step_q16_exact(scale_fp16_bits: int) -> int:
    """Exact integer ceiling Q16.16 reciprocal step from IEEE-754 FP16 bits (ISA §5.15.1)."""
    h = int(scale_fp16_bits) & 0xFFFF
    s = (h >> 15) & 1
    e = (h >> 10) & 0x1F
    m = h & 0x3FF
    if s != 0 or e == 31 or (e == 0 and m == 0):
        raise ValueError(f"Illegal FP16 scale bits={h:#06x} (must be positive finite non-zero)")
    if e >= 1:
        num = 1 << (41 - e)
        den = 1024 + m
    else:
        num = 1 << 40
        den = m
    step = (num + den - 1) // den
    if step >= (1 << 32):
        raise ValueError(f"Scale bits={h:#06x} produces Q16.16 step overflow ({step} >= 2^32)")
    return step


def ref_resize_q16_exact(
    x_nhwc: Sequence[Sequence[Sequence[Sequence[int]]]],
    out_h: int,
    out_w: int,
    *,
    scale_h: Optional[float] = None,
    scale_w: Optional[float] = None,
    scale_h_fp16_bits: Optional[int] = None,
    scale_w_fp16_bits: Optional[int] = None,
    mode: str = "nearest",
    coord_mode: str = "asymmetric",
    align_corners: int = 0,
    y_off: int = 0,
    x_off: int = 0,
    dtype: str = "INT8",
) -> List[List[List[List[int]]]]:
    """Independent TMA_RESIZE Q16.16 bit-exact Nearest & Bilinear (two-stage Fraction RNE) Oracle (§3.4.3 Oracle 4)."""
    m_norm = mode.strip().lower()
    if m_norm == "linear":
        m_norm = "bilinear"
    if m_norm not in ("nearest", "bilinear"):
        raise ValueError(f"Unsupported resize mode: {mode!r}")

    cm_norm = coord_mode.strip().lower()
    if cm_norm not in ("asymmetric", "half_pixel"):
        raise ValueError(f"Unsupported resize coord_mode: {coord_mode!r}")

    ac = int(bool(align_corners))
    if ac == 1 and cm_norm == "half_pixel":
        raise ValueError("TMA_RESIZE forbids align_corners=1 combined with coord_mode='half_pixel'")

    dt = dtype.strip().upper()
    if dt not in ("INT8", "UINT8"):
        raise ValueError(f"ref_resize_q16_exact supports INT8/UINT8, got {dtype!r}")

    n_batch = len(x_nhwc)
    in_h = len(x_nhwc[0])
    in_w = len(x_nhwc[0][0])
    c_dim = len(x_nhwc[0][0][0])
    if in_h <= 0 or in_w <= 0 or out_h <= 0 or out_w <= 0:
        raise ValueError("Resize dimensions must be positive")

    if scale_h_fp16_bits is None:
        sh_f = (float(out_h) / float(in_h)) if scale_h is None else float(scale_h)
        if not math.isfinite(sh_f) or sh_f <= 0.0:
            raise ValueError(f"Illegal scale_h={sh_f!r}")
        scale_h_fp16_bits = float_to_fp16_bits_exact(sh_f, "RNE")
    if scale_w_fp16_bits is None:
        sw_f = (float(out_w) / float(in_w)) if scale_w is None else float(scale_w)
        if not math.isfinite(sw_f) or sw_f <= 0.0:
            raise ValueError(f"Illegal scale_w={sw_f!r}")
        scale_w_fp16_bits = float_to_fp16_bits_exact(sw_f, "RNE")

    step_y = ref_resize_step_q16_exact(scale_h_fp16_bits)
    step_x = ref_resize_step_q16_exact(scale_w_fp16_bits)

    out: List[List[List[List[int]]]] = [
        [[[0] * c_dim for _ in range(out_w)] for _ in range(out_h)] for _ in range(n_batch)
    ]

    max_uy = (in_h - 1) << 16
    max_ux = (in_w - 1) << 16

    for nb in range(n_batch):
        for y_loc in range(out_h):
            y_g = int(y_off) + y_loc
            if ac == 1:
                u_y = 0 if in_h == 1 else (y_g * step_y)
            elif cm_norm == "half_pixel":
                u_y = y_g * step_y + (step_y >> 1) - 32768
            else:
                u_y = y_g * step_y

            for x_loc in range(out_w):
                x_g = int(x_off) + x_loc
                if ac == 1:
                    u_x = 0 if in_w == 1 else (x_g * step_x)
                elif cm_norm == "half_pixel":
                    u_x = x_g * step_x + (step_x >> 1) - 32768
                else:
                    u_x = x_g * step_x

                if m_norm == "nearest":
                    iy = min(max(u_y >> 16, 0), in_h - 1)
                    ix = min(max(u_x >> 16, 0), in_w - 1)
                    src_pix = x_nhwc[nb][iy][ix]
                    out[nb][y_loc][x_loc] = [int(src_pix[c]) for c in range(c_dim)]
                else:
                    uy_c = min(max(u_y, 0), max_uy)
                    ux_c = min(max(u_x, 0), max_ux)
                    y0 = uy_c >> 16
                    y1 = min(y0 + 1, in_h - 1)
                    x0 = ux_c >> 16
                    x1 = min(x0 + 1, in_w - 1)
                    wy = int(round(Fraction(uy_c & 0xFFFF, 256)))
                    wx = int(round(Fraction(ux_c & 0xFFFF, 256)))
                    w00 = (256 - wy) * (256 - wx)
                    w01 = (256 - wy) * wx
                    w10 = wy * (256 - wx)
                    w11 = wy * wx
                    p00 = x_nhwc[nb][y0][x0]
                    p01 = x_nhwc[nb][y0][x1]
                    p10 = x_nhwc[nb][y1][x0]
                    p11 = x_nhwc[nb][y1][x1]
                    dst_pix = []
                    for c in range(c_dim):
                        s_acc = w00 * int(p00[c]) + w01 * int(p01[c]) + w10 * int(p10[c]) + w11 * int(p11[c])
                        q = int(round(Fraction(s_acc, 65536)))
                        dst_pix.append(_clamp_i8(q) if dt == "INT8" else _clamp_u8(q))
                    out[nb][y_loc][x_loc] = dst_pix
    return out


def _eval_unary_fp64(func: Union[str, Callable[[float], float]], x: float) -> float:
    if callable(func):
        return float(func(x))
    fn = func.strip().lower()
    if fn == "silu":
        if x >= 0.0:
            return x / (1.0 + math.exp(-x))
        ex = math.exp(x)
        return x * ex / (1.0 + ex)
    if fn == "sigmoid":
        if x >= 0.0:
            return 1.0 / (1.0 + math.exp(-x))
        ex = math.exp(x)
        return ex / (1.0 + ex)
    if fn == "affine_requant" or fn == "identity":
        return x
    if fn == "relu":
        return x if x > 0.0 else 0.0
    if fn == "gelu":
        return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
    if fn == "hardswish":
        return x * min(max(x + 3.0, 0.0), 6.0) / 6.0
    if fn == "mish":
        return x * math.tanh(math.log1p(math.exp(x)) if x < 20.0 else x)
    raise ValueError(f"Unsupported LUT unary function: {func!r}")


def build_lut256_table_fp64(
    s_in: float,
    z_in: int,
    s_out: float,
    z_out: int,
    *,
    func: Union[str, Callable[[float], float]] = "silu",
    dtype: str = "INT8",
) -> bytes:
    """Closed-form FP64 + RNE 256-entry LUT generator indexed by raw 8-bit uint8(q_in) (Algo §4.3.1)."""
    dt = dtype.strip().upper()
    if dt == "INT8":
        q_min, q_max = -128, 127
    elif dt == "UINT8":
        q_min, q_max = 0, 255
    else:
        raise ValueError(f"build_lut256_table_fp64 supports INT8/UINT8, got {dtype!r}")

    table = bytearray(256)
    for idx in range(256):
        q_in = idx if (dt == "UINT8" or idx <= 127) else (idx - 256)
        x = float(s_in) * float(q_in - int(z_in))
        y = _eval_unary_fp64(func, x)
        u = (y / float(s_out)) + float(z_out)
        q_out = max(q_min, min(q_max, int(round(u))))
        table[idx] = q_out & 0xFF
    return bytes(table)


def ref_lut256_silu_fp64(
    x_vals: Any,
    s_in: float = 0.05,
    z_in: int = 0,
    s_out: float = 0.026,
    z_out: int = -117,
    *,
    func: Union[str, Callable[[float], float]] = "silu",
    dtype: str = "INT8",
    lut_bytes: Optional[bytes] = None,
) -> Any:
    """Independent 256-entry LUT SiLU / unary Oracle by direct raw 8-bit idx = in[i][7:0] (§3.4.3 Oracle 5)."""
    dt = dtype.strip().upper()
    if dt not in ("INT8", "UINT8"):
        raise ValueError(f"ref_lut256_silu_fp64 supports INT8/UINT8, got {dtype!r}")
    table = lut_bytes if lut_bytes is not None else build_lut256_table_fp64(
        s_in, z_in, s_out, z_out, func=func, dtype=dt
    )
    if len(table) != 256:
        raise ValueError(f"LUT table must be exactly 256 bytes, got {len(table)}")

    def _decode(b: int) -> int:
        return b if dt == "UINT8" else (b - 256 if b >= 128 else b)

    def _map(obj: Any) -> Any:
        if isinstance(obj, (bytes, bytearray)):
            return [_decode(table[b & 0xFF]) for b in obj]
        if isinstance(obj, (list, tuple)):
            return [_map(v) for v in obj]
        return _decode(table[int(obj) & 0xFF])

    return _map(x_vals)


def ref_ppu_uint8_fp16_oracle(
    acc_i32: Sequence[Sequence[int]],
    *,
    bias_i32: Optional[Sequence[int]] = None,
    scale_vals: Sequence[int] = (1,),
    shift_u8: int = 0,
    zp_vals: Sequence[int] = (0,),
    out_dtype: str = "UINT8",
    round_mode: str = "RNE",
    act_type: str = "NONE",
    clamp_min: Optional[int] = None,
    clamp_max: Optional[int] = None,
    res_vals: Optional[Sequence[Sequence[int]]] = None,
    res_dtype: Optional[str] = None,
) -> List[List[int]]:
    """Independent PPU UINT8 (0x1) & FP16 (0x8) five-step non-fused FP32 RNE Oracle (§3.4.3 Oracle 6).

    - For `out_dtype='UINT8'`: returns unsigned ints in `[0, 255]`.
    - For `out_dtype='FP16'`: `scale_vals`, `zp_vals`, `clamp_min/max`, and `res_vals` are IEEE-754
      FP16 uint16 bit patterns; executes the exact 5-step non-fused FP32 RNE sequence and returns
      IEEE-754 FP16 uint16 bit patterns for strict 0-ULP bitwise verification.
    """
    dt = out_dtype.strip().upper()
    m_len = len(acc_i32)
    n_len = len(acc_i32[0]) if m_len > 0 else 0
    out: List[List[int]] = [[0] * n_len for _ in range(m_len)]

    if dt == "UINT8":
        denom = 1 << shift_u8
        c_min = 0 if clamp_min is None else int(clamp_min)
        c_max = 255 if clamp_max is None else int(clamp_max)
        eff_res_dt = (res_dtype or "UINT8").strip().upper()
        for m in range(m_len):
            for n in range(n_len):
                v = int(acc_i32[m][n]) + (int(bias_i32[n]) if bias_i32 is not None else 0)
                sc = int(scale_vals[0] if len(scale_vals) == 1 else scale_vals[n])
                zp = int(zp_vals[0] if len(zp_vals) == 1 else zp_vals[n])
                q = _round_fraction(Fraction(v * sc, denom), round_mode) + zp
                if act_type == "RELU":
                    q = max(q, zp)
                elif act_type in ("CLAMP", "RELU6"):
                    q = min(max(q, c_min), c_max)
                elif act_type != "NONE":
                    raise ValueError(f"Unsupported act_type: {act_type!r}")
                if res_vals is not None:
                    rv = int(res_vals[m][n])
                    if eff_res_dt == "INT8":
                        rv = _wrap_i8(rv)
                    elif eff_res_dt == "UINT8":
                        rv = _wrap_u8(rv)
                    else:
                        raise ValueError(f"Unsupported fixed-point res_dtype: {eff_res_dt!r}")
                    q += rv
                out[m][n] = _clamp_u8(q)
        return out

    if dt == "FP16":
        if shift_u8 != 0:
            raise ValueError(f"PPU FP16 (0x8) requires shift_u8 == 0, got {shift_u8}")
        c_min_f32 = fp16_bits_to_fp32(clamp_min) if clamp_min is not None else float("-inf")
        c_max_f32 = fp16_bits_to_fp32(clamp_max) if clamp_max is not None else float("inf")
        for m in range(m_len):
            for n in range(n_len):
                # Step 1: INT64 bias add -> exact FP32 RNE
                v0 = int(acc_i32[m][n]) + (int(bias_i32[n]) if bias_i32 is not None else 0)
                f0 = int_to_fp32_rne(v0)
                # Step 2: Non-fused FP32 mul then FP32 add
                s16 = int(scale_vals[0] if len(scale_vals) == 1 else scale_vals[n])
                z16 = int(zp_vals[0] if len(zp_vals) == 1 else zp_vals[n])
                f_mul = _f32(f0 * fp16_bits_to_fp32(s16))
                f1 = _f32(f_mul + fp16_bits_to_fp32(z16))
                # Step 3: FP32 activation
                if act_type == "NONE":
                    f2 = f1
                elif act_type == "RELU":
                    if math.isnan(f1):
                        f2 = f1
                    else:
                        f2 = 0.0 if f1 < 0.0 else f1
                elif act_type in ("CLAMP", "RELU6"):
                    if math.isnan(f1):
                        f2 = f1
                    else:
                        f2 = min(max(f1, c_min_f32), c_max_f32)
                else:
                    raise ValueError(f"Unsupported act_type: {act_type!r}")
                # Step 4: Optional FP32 residual add
                if res_vals is not None:
                    f3 = _f32(f2 + fp16_bits_to_fp32(int(res_vals[m][n])))
                else:
                    f3 = f2
                # Step 5: Exact FP32 -> FP16 (RNE/RTZ, NaN -> 0x7E00)
                out[m][n] = float_to_fp16_bits_exact(f3, round_mode=round_mode)
        return out

    raise ValueError(f"ref_ppu_uint8_fp16_oracle supports UINT8/FP16, got {out_dtype!r}")


def ref_resnet18_option_a_pair(
    q_val: int,
    res_val: int,
    zp: int = 0,
    *,
    dtype: str = "INT8",
) -> Tuple[int, int]:
    """Return `(resnet18_split_relu_after_res, single_pass_option_a_relu_before_res)` (§3.4.3 Oracle 6).

    For the canonical discrimination point `(q=-10, res=+3, zp=0)`:
      - ResNet-18 split `ReLU(Conv + x)` = `0`
      - Hardware Option A single-pass `ReLU(Conv) + x` = `+3`
    """
    dt = dtype.strip().upper()
    clamp = _clamp_i8 if dt == "INT8" else _clamp_u8
    split_val = max(clamp(int(q_val) + int(res_val)), int(zp))
    opt_a_val = clamp(max(int(q_val), int(zp)) + int(res_val))
    return (split_val, opt_a_val)


def ref_concat_nhwc_exact(
    branches_nhwc: Sequence[Sequence[Sequence[Sequence[Sequence[int]]]]],
) -> List[List[List[List[int]]]]:
    """Independent 4D NHWC channel-axis (axis=3) exact concatenation reference."""
    if len(branches_nhwc) < 2:
        raise ValueError("ref_concat_nhwc_exact requires >= 2 branches")
    n_b = len(branches_nhwc[0])
    h = len(branches_nhwc[0][0])
    w = len(branches_nhwc[0][0][0])
    out: List[List[List[List[int]]]] = []
    for nb in range(n_b):
        h_list = []
        for y in range(h):
            w_list = []
            for x in range(w):
                pix: List[int] = []
                for br in branches_nhwc:
                    pix.extend(int(v) for v in br[nb][y][x])
                w_list.append(pix)
            h_list.append(w_list)
        out.append(h_list)
    return out


__all__ = [
    "build_lut256_table_fp64",
    "cosine_similarity_fp64",
    "float_to_fp16_bits_exact",
    "fold_conv_bn_fp64",
    "fp16_bits_to_fp32",
    "int_to_fp32_rne",
    "ref_bias_add_int8",
    "ref_concat_nhwc_exact",
    "ref_conv2d_bn_int8_fp64",
    "ref_dwconv_int8_fp64",
    "ref_gemm_int8_fp64",
    "ref_gemm_real_fp64",
    "ref_lut256_silu_fp64",
    "ref_maxpool2d_exact",
    "ref_ppu_uint8_fp16_oracle",
    "ref_relu_int8",
    "ref_residual_add_int8",
    "ref_resize_q16_exact",
    "ref_resize_step_q16_exact",
    "ref_resnet18_option_a_pair",
    "ref_vec_fma_exact",
]
