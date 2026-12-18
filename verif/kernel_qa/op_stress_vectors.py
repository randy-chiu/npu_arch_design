"""Boundary, non-aligned tail, extreme-value, and RNE tie stress vector factory (4.2 Kernel QA)."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class GemmStressCase:
    case_id: str
    m: int
    n: int
    k: int
    a_i8: List[List[int]]
    b_i8: List[List[int]]
    bias_i32: Optional[List[int]]
    scale_u16: List[int]
    shift_u8: int
    zp_i16: List[int]
    round_mode: str
    act_type: str
    clamp_min: int
    clamp_max: int
    res_i8: Optional[List[List[int]]]


def build_gemm_stress_cases() -> List[GemmStressCase]:
    rng = random.Random(20261218)
    cases: List[GemmStressCase] = []

    # 1. Aligned regular shapes (k_chunks=1/2/3)
    for m, n, k in [(16, 16, 8), (16, 16, 32), (32, 16, 48)]:
        cases.append(
            GemmStressCase(
                case_id=f"aligned_{m}x{n}x{k}",
                m=m, n=n, k=k,
                a_i8=[[rng.randint(-40, 40) for _ in range(k)] for _ in range(m)],
                b_i8=[[rng.randint(-40, 40) for _ in range(n)] for _ in range(k)],
                bias_i32=[rng.randint(-2000, 2000) for _ in range(n)],
                scale_u16=[256],
                shift_u8=10,
                zp_i16=[0],
                round_mode="RNE",
                act_type="RELU",
                clamp_min=-128, clamp_max=127,
                res_i8=None,
            )
        )

    # 2. Non-aligned tail tiles (M, N, K not multiples of 16/8)
    for m, n, k in [(1, 1, 1), (7, 13, 5), (13, 15, 24), (17, 31, 48)]:
        cases.append(
            GemmStressCase(
                case_id=f"tail_{m}x{n}x{k}",
                m=m, n=n, k=k,
                a_i8=[[rng.randint(-50, 50) for _ in range(k)] for _ in range(m)],
                b_i8=[[rng.randint(-50, 50) for _ in range(n)] for _ in range(k)],
                bias_i32=[rng.randint(-1000, 1000) for _ in range(n)],
                scale_u16=[rng.randint(100, 500) for _ in range(n)],  # Per-channel
                shift_u8=11,
                zp_i16=[rng.randint(-10, 10) for _ in range(n)],
                round_mode="RNE",
                act_type="RELU",
                clamp_min=-128, clamp_max=127,
                res_i8=[[rng.randint(-20, 20) for _ in range(n)] for _ in range(m)],
            )
        )

    # 3. Extreme values: all -128 * -128, all 0, INT32 bias boundary, residual saturation
    cases.append(
        GemmStressCase(
            case_id="extreme_neg128_max_pos_sat",
            m=16, n=16, k=16,
            a_i8=[[-128] * 16 for _ in range(16)],
            b_i8=[[-128] * 16 for _ in range(16)],
            bias_i32=[0x7FFF_0000] * 16,  # Tests int64 Bias addition (no premature INT32 wrap!)
            scale_u16=[65535],
            shift_u8=31,
            zp_i16=[0],
            round_mode="RNE",
            act_type="NONE",
            clamp_min=-128, clamp_max=127,
            res_i8=[[127] * 16 for _ in range(16)],
        )
    )
    cases.append(
        GemmStressCase(
            case_id="extreme_all_zero_clamp",
            m=16, n=16, k=8,
            a_i8=[[0] * 8 for _ in range(16)],
            b_i8=[[0] * 16 for _ in range(8)],
            bias_i32=[-1000] * 16,
            scale_u16=[1],
            shift_u8=0,
            zp_i16=[5],
            round_mode="RTZ",
            act_type="CLAMP",
            clamp_min=-20, clamp_max=20,
            res_i8=[[-120] * 16 for _ in range(16)],
        )
    )

    # 4. Exact RNE halfway tie-to-even quadrants (+/- 0.5, 1.5, 2.5, 3.5) + RTZ contrast
    tie_a = [[1 if k == 0 else 0 for k in range(8)] for _ in range(16)]
    tie_b = [[0] * 16 for _ in range(8)]
    tie_vals = [-7, -5, -3, -1, 1, 3, 5, 7, -6, -4, -2, 0, 2, 4, 6, 8]
    tie_b[0] = list(tie_vals)
    for rmode in ("RNE", "RTZ"):
        cases.append(
            GemmStressCase(
                case_id=f"halfway_ties_{rmode}",
                m=16, n=16, k=8,
                a_i8=tie_a,
                b_i8=tie_b,
                bias_i32=None,
                scale_u16=[1],
                shift_u8=1,  # divide by 2
                zp_i16=[0],
                round_mode=rmode,
                act_type="NONE",
                clamp_min=-128, clamp_max=127,
                res_i8=None,
            )
        )

    return cases
