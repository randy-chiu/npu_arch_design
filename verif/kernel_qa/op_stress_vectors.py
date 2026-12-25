"""Boundary, non-aligned tail, extreme-value, and RNE tie stress vector factory (4.2 Kernel QA).

Design-Doc: verif/docs/4.2_kernel_qa_lld.md
Sections: §4.1, §4.2, §4.3, §4.4
Contracts: sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc
"""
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


@dataclass(frozen=True)
class GemmKernelRtlCase:
    """Parameterized test vector driving real sw/kernels gemm_int8 across PV & Verilator RTL."""

    case_id: str
    m: int
    n: int
    k_tile: int
    k_chunks: int
    k_last_valid: int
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
    acc_bank_id: int = 0
    act_zp: int = 0

    @property
    def k_total(self) -> int:
        return self.k_tile * (self.k_chunks - 1) + self.k_last_valid

    @property
    def has_bias(self) -> bool:
        return self.bias_i32 is not None

    @property
    def has_res(self) -> bool:
        return self.res_i8 is not None


def build_gemm_stress_cases() -> List[GemmStressCase]:
    rng = random.Random(20261218)
    cases: List[GemmStressCase] = []

    # 1. Aligned regular shapes (K=8/16/32/48/64, M=16/32, N=16/32)
    for m, n, k in [(16, 16, 8), (16, 16, 16), (16, 16, 32), (32, 16, 48), (16, 32, 64)]:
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

    # 2. Non-aligned tail tiles (M=1/7/13/17, N=1/5/13/15/25/31, K not multiples of 16/8)
    for m, n, k in [(1, 1, 1), (1, 5, 16), (7, 13, 5), (13, 25, 24), (17, 31, 48)]:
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

    # 3. Extreme values: all -128 * -128, mixed {0, -128, +127}, all 0, INT32 bias boundary, residual saturation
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
            case_id="extreme_pos127_neg128_neg_sat",
            m=7, n=5, k=16,
            a_i8=[[127 if (i + j) % 3 == 0 else (-128 if (i + j) % 3 == 1 else 0) for j in range(16)] for i in range(7)],
            b_i8=[[-128 if (k + n) % 2 == 0 else 127 for n in range(5)] for k in range(16)],
            bias_i32=[-0x7FFF_0000, 0x7FFF_0000, 0, -100000, 100000],
            scale_u16=[65535],
            shift_u8=24,
            zp_i16=[-5],
            round_mode="RNE",
            act_type="NONE",
            clamp_min=-128, clamp_max=127,
            res_i8=[[-128, 127, 0, -128, 127] for _ in range(7)],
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


def build_gemm_kernel_rtl_cases() -> List[GemmKernelRtlCase]:
    """Comprehensive sw/kernels gemm_int8 matrix for PV + Verilator RTL (PHYS_K0=8 & PHYS_K0=2).

    Systematically covers:
      - k_chunks in {1, 2, 3, 5} (direct, ping-pong, steady HW loop + peeled K-tail)
      - M in {1, 7, 13, 16, 32}
      - N in {5, 16, 25, 32}
      - K in {16, 32, 48, 64} plus non-aligned K tails {11, 27, 73, 75} and multi-chunk 80
      - Extreme INT8 inputs {0, -128, +127} and INT32 bias / INT8 saturation extremes
      - All 8 (bias_en x {NONE, RELU} x res_add_en) combinations + CLAMP/RTZ + ACC bank 0/1
    """
    rng = random.Random(20260402)

    def _rand_case(
        case_id: str,
        m: int,
        n: int,
        k_tile: int,
        k_chunks: int,
        k_last_valid: int,
        bias_en: bool,
        act_type: str,
        res_en: bool,
        per_ch: bool = True,
        round_mode: str = "RNE",
        clamp_min: int = -128,
        clamp_max: int = 127,
        acc_bank_id: int = 0,
        shift_u8: int = 14,
    ) -> GemmKernelRtlCase:
        k_tot = k_tile * (k_chunks - 1) + k_last_valid
        a_mat = [[rng.randint(-128, 127) for _ in range(k_tot)] for _ in range(m)]
        b_mat = [[rng.randint(-128, 127) for _ in range(n)] for _ in range(k_tot)]
        bias = [rng.randint(-2500, 2500) for _ in range(n)] if bias_en else None
        scales = [rng.randint(100, 900) for _ in range(n)] if per_ch else [rng.randint(150, 600)]
        zps = [rng.randint(-12, 12) for _ in range(n)] if per_ch else [rng.randint(-8, 8)]
        res_mat = [[rng.randint(-60, 60) for _ in range(n)] for _ in range(m)] if res_en else None
        return GemmKernelRtlCase(
            case_id=case_id,
            m=m,
            n=n,
            k_tile=k_tile,
            k_chunks=k_chunks,
            k_last_valid=k_last_valid,
            a_i8=a_mat,
            b_i8=b_mat,
            bias_i32=bias,
            scale_u16=scales,
            shift_u8=shift_u8,
            zp_i16=zps,
            round_mode=round_mode,
            act_type=act_type,
            clamp_min=clamp_min,
            clamp_max=clamp_max,
            res_i8=res_mat,
            acc_bank_id=acc_bank_id,
        )

    cases: List[GemmKernelRtlCase] = [
        # --- k_chunks = 1 (direct single chunk, no pp_xor required) ---
        # Combo (T, RELU, T) + M=1, N=5, K=16
        _rand_case("kc1_m1_n5_k16_bias_relu_res", 1, 5, 16, 1, 16, True, "RELU", True, per_ch=True),
        # Combo (T, NONE, F) + M=16, N=16, K=64
        _rand_case("kc1_m16_n16_k64_bias_only", 16, 16, 64, 1, 64, True, "NONE", False, per_ch=False),
        # Combo (F, RELU, F) + M=7, N=16, K=11 (non-aligned K tail) + RTZ
        _rand_case("kc1_m7_n16_k11_relu_only_rtz", 7, 16, 16, 1, 11, False, "RELU", False, per_ch=False, round_mode="RTZ"),

        # --- k_chunks = 2 (ping-pong without HW loop) ---
        # Combo (F, NONE, T) + M=7, N=16, K=32
        _rand_case("kc2_m7_n16_k32_res_only", 7, 16, 16, 2, 16, False, "NONE", True, per_ch=True),
        # Combo (F, NONE, F) + M=1, N=5, K=27 (non-aligned K tail)
        _rand_case("kc2_m1_n5_k27_bare_tail", 1, 5, 16, 2, 11, False, "NONE", False, per_ch=False),
        # Combo (T, RELU, F) + M=16, N=32, K=64 + ACC bank 1
        _rand_case("kc2_m16_n32_k64_bias_relu_acc1", 16, 32, 32, 2, 32, True, "RELU", False, per_ch=True, acc_bank_id=1),

        # --- k_chunks = 3 (1 steady loop iter or peeled K-tail) ---
        # Combo (T, NONE, T) + M=13, N=25, K=48
        _rand_case("kc3_m13_n25_k48_bias_res", 13, 25, 16, 3, 16, True, "NONE", True, per_ch=True),
        # Combo (T, RELU, T) + M=13, N=25, K=75 (peeled K-tail, k_tile=32, k_last=11)
        _rand_case("kc3_m13_n25_k75_peeled_tail", 13, 25, 32, 3, 11, True, "RELU", True, per_ch=True),
        # CLAMP + RTZ + K=48
        _rand_case(
            "kc3_m16_n16_k48_clamp_rtz", 16, 16, 16, 3, 16, False, "CLAMP", True,
            per_ch=False, round_mode="RTZ", clamp_min=-40, clamp_max=40,
        ),

        # --- k_chunks = 5 (multi-iteration HW loop with pp_xor ping-pong across iterations) ---
        # Combo (T, RELU, T) + M=32, N=32, K=80 (3 steady iterations)
        _rand_case("kc5_m32_n32_k80_steady3", 32, 32, 16, 5, 16, True, "RELU", True, per_ch=True),
        # Combo (F, RELU, T) + M=7, N=25, K=73 (2 steady iterations + peeled K-tail k_last=9)
        _rand_case("kc5_m7_n25_k73_steady2_ktail", 7, 25, 16, 5, 9, False, "RELU", True, per_ch=False),
    ]

    # --- Extreme INT8 input cases ({0, -128, +127}, INT32 bias extremes, full +/- saturation) ---
    ext_vals = (-128, 0, 127)
    cases.append(
        GemmKernelRtlCase(
            case_id="extreme_int8_neg128_pos127_0_kc2",
            m=16,
            n=16,
            k_tile=16,
            k_chunks=2,
            k_last_valid=16,
            a_i8=[[ext_vals[(i * 5 + j) % 3] for j in range(32)] for i in range(16)],
            b_i8=[[ext_vals[(k * 3 + n + 1) % 3] for n in range(16)] for k in range(32)],
            bias_i32=[
                0x7FFF_0000 if n % 3 == 0 else (-0x7FFF_0000 if n % 3 == 1 else 0)
                for n in range(16)
            ],
            scale_u16=[65535],
            shift_u8=30,
            zp_i16=[0],
            round_mode="RNE",
            act_type="NONE",
            clamp_min=-128,
            clamp_max=127,
            res_i8=[[ext_vals[(i + j) % 3] for j in range(16)] for i in range(16)],
            acc_bank_id=0,
        )
    )
    cases.append(
        GemmKernelRtlCase(
            case_id="extreme_all_zero_kc3",
            m=7,
            n=5,
            k_tile=16,
            k_chunks=3,
            k_last_valid=16,
            a_i8=[[0] * 48 for _ in range(7)],
            b_i8=[[0] * 5 for _ in range(48)],
            bias_i32=[-128, 0, 127, -50000, 50000],
            scale_u16=[1024],
            shift_u8=10,
            zp_i16=[0],
            round_mode="RNE",
            act_type="NONE",
            clamp_min=-128,
            clamp_max=127,
            res_i8=[[-128, 0, 127, -128, 127] for _ in range(7)],
            acc_bank_id=1,
        )
    )
    cases.append(
        GemmKernelRtlCase(
            case_id="extreme_all_neg128_kc2",
            m=13,
            n=25,
            k_tile=16,
            k_chunks=2,
            k_last_valid=16,
            a_i8=[[-128] * 32 for _ in range(13)],
            b_i8=[[-128 if n % 2 == 0 else 127 for n in range(25)] for _ in range(32)],
            bias_i32=[0x7FFF_0000 if n % 2 == 0 else -0x7FFF_0000 for n in range(25)],
            scale_u16=[65535],
            shift_u8=31,
            zp_i16=[0],
            round_mode="RNE",
            act_type="NONE",
            clamp_min=-128,
            clamp_max=127,
            res_i8=[[127 if n % 2 == 0 else -128 for n in range(25)] for _ in range(13)],
            acc_bank_id=0,
        )
    )

    return cases
