"""Strictly independent pure-Python IEEE-754 FP64 & Fraction golden mathematical references.

Design-Doc: verif/docs/4.2_kernel_qa_lld.md
Sections: §1.1, §2.1, §2.3, §2.4
Contracts: sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc

BLIND-TEST INVARIANT (4.2 Kernel QA):
    ZERO imports from verif/pv_model/ or sw/kernels/ or sw/compiler/!
    Uses Python IEEE-754 binary64 float (53-bit exact integer mantissa) and
    fractions.Fraction native mathematical round() (ties-to-even) / int() (RTZ)
    to independently break any common-mode PV/RTL bug.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import List, Optional, Sequence


def _clamp_i8(x: int) -> int:
    return -128 if x < -128 else (127 if x > 127 else x)


def _wrap_i8(x: int) -> int:
    v = x & 0xFF
    return v - 256 if v >= 128 else v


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
            if round_mode == "RNE":
                q = int(round(frac))  # Native mathematical ties-to-even
            elif round_mode == "RTZ":
                q = int(frac)  # Native mathematical truncation toward zero
            else:
                raise ValueError(f"Unsupported round_mode: {round_mode}")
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
