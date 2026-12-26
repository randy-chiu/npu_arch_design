"""Boundary, non-aligned tail, extreme-value, RNE tie & Vision CNN stress vector factory (4.2 Kernel QA).

Design-Doc: verif/docs/4.2_kernel_qa_lld.md
Sections: §3.4, §4.1, §4.2, §4.3, §4.4, 附录 A
Contracts: sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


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


@dataclass(frozen=True)
class VisionOpOracleCase:
    """Phase 2A-2 Vision CNN 6-op + PPU extension + ResNet-18 Option A blind oracle case (LLD §3.4 / Table A-2)."""

    case_id: str
    op_kind: str  # conv2d_int8 | dwconv_int8 | maxpool2d_int8 | resize_int8 | silu_lut_int8 | concat_int8 | ppu_ext | resnet18_opt_a
    params: Dict[str, Any] = field(default_factory=dict)
    expected_pad_val: Optional[int] = None
    expect_error: bool = False
    expected_error_code: Optional[str] = None
    notes: str = ""


def build_vision_op_oracle_cases() -> List[VisionOpOracleCase]:
    """Deterministic Vision CNN 6-op, PPU UINT8/FP16, and ResNet-18 Option A stress vectors (§3.4)."""
    rng = random.Random(20261226)
    cases: List[VisionOpOracleCase] = []

    # 1. Conv2D + BN fold with asymmetric act_zp = -117 (3x3 s=1/2 p=1 + 1x1 fastpath)
    x_c3 = [[[[rng.randint(-128, 127) for _ in range(8)] for _ in range(6)] for _ in range(6)]]
    w_c3_f = [
        [[[rng.uniform(-0.8, 0.8) for _ in range(8)] for _ in range(3)] for _ in range(3)]
        for _ in range(16)
    ]
    cases.append(
        VisionOpOracleCase(
            case_id="vision_conv2d_bn_asym_actzp_neg117_s1_p1",
            op_kind="conv2d_int8",
            params={
                "x_nhwc": x_c3,
                "w_f64": w_c3_f,
                "bias_f64": [rng.uniform(-0.5, 0.5) for _ in range(16)],
                "gamma": [rng.uniform(0.5, 1.5) for _ in range(16)],
                "beta": [rng.uniform(-0.3, 0.3) for _ in range(16)],
                "mean": [rng.uniform(-0.2, 0.2) for _ in range(16)],
                "var": [rng.uniform(0.2, 1.2) for _ in range(16)],
                "eps": 1e-5,
                "s_in": 0.026,
                "z_in": -117,
                "s_out": 0.05,
                "z_out": -12,
                "strides": (1, 1),
                "pads": (1, 1, 1, 1),
            },
            expected_pad_val=(-117) & 0xFF,
            notes="Conv2D+BN fold + 4-side act_zp=-117 padding zero-bias proof",
        )
    )
    cases.append(
        VisionOpOracleCase(
            case_id="vision_conv2d_1x1_fastpath_s1_p0",
            op_kind="conv2d_int8",
            params={
                "x_nhwc": [[[[rng.randint(-60, 60) for _ in range(16)] for _ in range(4)] for _ in range(4)]],
                "w_q_i8": [[[[rng.randint(-40, 40) for _ in range(16)]] for _ in range(1)] for _ in range(16)],
                "strides": (1, 1),
                "pads": (0, 0, 0, 0),
                "act_zp": -20,
                "scale_u16": [128],
                "shift_u8": 12,
                "zp_i16": [5],
            },
            expected_pad_val=(-20) & 0xFF,
            notes="1x1 s=1 p=0 Conv2D fastpath equivalence",
        )
    )

    # 2. DWConv 3x3 (+/-147,456) & 5x5 (+/-409,600) + large channel C=128 (non-aligned tail C=19)
    cases.append(
        VisionOpOracleCase(
            case_id="vision_dwconv_3x3_extreme_147456",
            op_kind="dwconv_int8",
            params={
                "x_nhwc": [[[[-128] * 16 for _ in range(4)] for _ in range(4)]],
                "w_kh_kw_c": [[[-128 if (c % 2 == 0) else 127 for c in range(16)] for _ in range(3)] for _ in range(3)],
                "strides": (1, 1),
                "pads": (1, 1, 1, 1),
                "act_zp": -128,
            },
            expected_pad_val=(-128) & 0xFF,
            notes="3x3 DWConv extreme +/-147,456 exceeds INT16; requires INT32 (INT64-fused) VEC_FMA",
        )
    )
    cases.append(
        VisionOpOracleCase(
            case_id="vision_dwconv_5x5_extreme_409600",
            op_kind="dwconv_int8",
            params={
                "x_nhwc": [[[[-128] * 16 for _ in range(5)] for _ in range(5)]],
                "w_kh_kw_c": [[[-128] * 16 for _ in range(5)] for _ in range(5)],
                "strides": (1, 1),
                "pads": (2, 2, 2, 2),
                "act_zp": -128,
            },
            expected_pad_val=(-128) & 0xFF,
            notes="5x5 DWConv extreme +409,600 far exceeds INT16",
        )
    )

    # 3. MaxPool2d all-negative window ([-90, -40], act_zp=-10 -> must pad with q_min=-128) + 5x5 separable
    cases.append(
        VisionOpOracleCase(
            case_id="vision_maxpool2d_all_neg_qmin_worked_example",
            op_kind="maxpool2d_int8",
            params={
                "x_nhwc": [[
                    [[-90] * 16, [-72] * 16, [-65] * 16, [-80] * 16],
                    [[-55] * 16, [-40] * 16, [-60] * 16, [-70] * 16],
                    [[-85] * 16, [-62] * 16, [-45] * 16, [-58] * 16],
                    [[-78] * 16, [-68] * 16, [-52] * 16, [-42] * 16],
                ]],
                "kernel_hw": (3, 3),
                "strides": (1, 1),
                "pads": (1, 1, 1, 1),
                "act_zp": -10,
                "dtype": "INT8",
            },
            expected_pad_val=0x80,
            notes="Worked Example A: corner max(-128,-90,-72,-55,-40) == -40 (never -10)",
        )
    )

    # 4. Resize Q16.16 worked example B (scale=3.0 -> 21846; bilinear half_pixel 2x -> -2) + negative overlap
    cases.append(
        VisionOpOracleCase(
            case_id="vision_resize_bilinear_worked_example_b",
            op_kind="resize_int8",
            params={
                "x_nhwc": [[
                    [[-10] * 16, [20] * 16],
                    [[4] * 16, [-8] * 16],
                ]],
                "out_h": 4,
                "out_w": 4,
                "scale_h": 2.0,
                "scale_w": 2.0,
                "mode": "bilinear",
                "coord_mode": "half_pixel",
                "align_corners": 0,
                "dtype": "INT8",
            },
            notes="Worked Example B: pixel (1,1) Q16.16 Bilinear RNE == -2 (not -1 RTZ)",
        )
    )
    cases.append(
        VisionOpOracleCase(
            case_id="vision_resize_negative_src_dst_overlap",
            op_kind="resize_int8",
            params={"l1_src": 0x0100, "l1_dst": 0x0108, "in_h": 4, "in_w": 4, "out_h": 8, "out_w": 8, "c_lines": 1},
            expect_error=True,
            expected_error_code="E_KRN_L1_OOB_OR_OVERLAP",
            notes="Negative boundary: overlapping l1_src and l1_dst must be rejected",
        )
    )

    # 5. LUT256 SiLU all 256 codewords (Worked Example C: idx=0xE6 -> -128)
    cases.append(
        VisionOpOracleCase(
            case_id="vision_lut256_silu_all_256_codewords",
            op_kind="silu_lut_int8",
            params={"s_in": 0.05, "z_in": 0, "s_out": 0.026, "z_out": -117, "dtype": "INT8", "func_id": "silu"},
            notes="Worked Example C: valley q_in=-26 (idx=0xE6) -> -128 (0x80), 0-ULP across all 256 entries",
        )
    )

    # 6. PPU UINT8 (0x1) & FP16 (0x8) 5-step non-fused FP32 RNE + ResNet-18 Option A discrimination
    cases.append(
        VisionOpOracleCase(
            case_id="vision_ppu_fp16_edge_inf_nan_rtz",
            op_kind="ppu_ext",
            params={"out_dtype": "FP16", "q_edges": [65520, -65520, 65504, -65504, 0]},
            notes="PPU FP16 (0x8) RNE +/-Inf vs RTZ +/-65504 and NaN -> 0x7E00",
        )
    )
    cases.append(
        VisionOpOracleCase(
            case_id="vision_resnet18_option_a_discrimination",
            op_kind="resnet18_opt_a",
            params={"q_val": -10, "res_val": 3, "zp": 0, "expected_split": 0, "expected_opt_a": 3},
            notes="ResNet-18 Option A reverse discrimination: split ReLU(-10+3)=0 != single-pass ReLU(-10)+3=+3",
        )
    )

    return cases

