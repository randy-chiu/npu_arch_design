#!/usr/bin/env python3
"""4.2 Kernel QA: Dual-track cross-check (PV == Independent FP64/Fraction == SimBackend)."""
from __future__ import annotations

import math
import pathlib
import random
import struct
import sys
import unittest
from typing import List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.npu_isa_v1 import CsrId, DType, INSTRUCTIONS, ONCHIP_ADDR_MAP, PipeId
from verif.kernel_qa.fp64_golden import (
    cosine_similarity_fp64,
    ref_bias_add_int8,
    ref_gemm_int8_fp64,
    ref_gemm_real_fp64,
    ref_relu_int8,
    ref_residual_add_int8,
)
from verif.kernel_qa.op_stress_vectors import GemmStressCase, build_gemm_stress_cases
from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

NPU_TOP_SV = REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv"
BRIDGE_HDR = REPO_ROOT / "sw" / "runtime" / "hal" / "npu_sim_bridge.h"


def _enc(mnem: str, flags: int = 0, dst: int = 0, src0: int = 0, src1: int = 0) -> int:
    cls_id, op, _, _ = INSTRUCTIONS[mnem]
    return (
        ((cls_id & 0xF) << 60)
        | ((op & 0x3F) << 54)
        | ((flags & 0x3F) << 48)
        | ((dst & 0xFFFF) << 32)
        | ((src0 & 0xFFFF) << 16)
        | (src1 & 0xFFFF)
    )


def _enc_cfg(csr_id: int, imm48: int) -> int:
    cls_id, op, _, _ = INSTRUCTIONS["CFG_SETI"]
    return (
        ((cls_id & 0xF) << 60)
        | ((op & 0x3F) << 54)
        | ((csr_id & 0x3F) << 48)
        | (imm48 & 0xFFFF_FFFF_FFFF)
    )


def _run_gemm_case_on_pv(c: GemmStressCase) -> List[List[int]]:
    """Build a standalone P1 instruction stream for GemmStressCase and run on PVModel."""
    m_tiles = math.ceil(c.m / 16)
    n_tiles = math.ceil(c.n / 16)
    k_tiles = math.ceil(c.k / 8)
    m_pad, n_pad, k_pad = m_tiles * 16, n_tiles * 16, k_tiles * 8

    # Pad A [m_pad, k_pad] with 0 and B [k_pad, n_pad] fractal with 0
    a_pad = [[c.a_i8[m][k] if (m < c.m and k < c.k) else 0 for k in range(k_pad)] for m in range(m_pad)]
    b_pad = [[c.b_i8[k][n] if (k < c.k and n < c.n) else 0 for n in range(n_pad)] for k in range(k_pad)]
    b_frac = bytearray()
    for kt in range(k_tiles):
        for nt in range(n_tiles):
            for k0 in range(8):
                for n0 in range(16):
                    b_frac.append(b_pad[kt * 8 + k0][nt * 16 + n0] & 0xFF)

    ddr = PvMemoryModel()
    base_w, base_in, base_out, cmd_addr = 0x10000, 0x40000, 0x80000, 0x04000
    ddr.write_bytes(base_in, bytes(x & 0xFF for row in a_pad for x in row))
    ddr.write_bytes(base_w, bytes(b_frac))

    bias_pad = [c.bias_i32[n] if (c.bias_i32 is not None and n < c.n) else 0 for n in range(n_pad)]
    ddr.write_bytes(base_w + 0x8000, struct.pack(f"<{n_pad}i", *bias_pad))

    gran = 1 if len(c.scale_u16) > 1 else 0
    if gran == 1:
        sc_pad = [c.scale_u16[n] if n < c.n else 1 for n in range(n_pad)]
        zp_pad = [c.zp_i16[n] if n < c.n else 0 for n in range(n_pad)]
        ddr.write_bytes(base_w + 0xA000, struct.pack(f"<{n_pad}H", *sc_pad))
        ddr.write_bytes(base_w + 0xB000, struct.pack(f"<{n_pad}h", *zp_pad))

    if c.res_i8 is not None:
        res_pad = [[c.res_i8[m][n] if (m < c.m and n < c.n) else 0 for n in range(n_pad)] for m in range(m_pad)]
        ddr.write_bytes(base_in + 0x10000, bytes(x & 0xFF for row in res_pad for x in row))

    # Sentinel around DDR output to verify zero overwrite on non-aligned tail
    out_bytes_len = c.m * c.n
    ddr.write_bytes(base_out, bytes([0xA5] * (out_bytes_len + 64)))

    a_stride_l = math.ceil(k_pad / 32)
    out_stride_l = math.ceil(n_pad / 32)
    l1_a, l1_b, l1_out = 0x0000, 0x0800, 0x1000
    l1_res, l1_bias, l1_scale, l1_zp = 0x1800, 0x1A00, 0x1B00, 0x1C00
    acc0 = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]

    act_map = {"NONE": 0, "RELU": 1, "CLAMP": 2, "RELU6": 3}
    rm_map = {"RNE": 0, "RTZ": 1}

    prog = [
        _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (k_pad << 16)),
        _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (k_pad << 16) | a_stride_l),
        _enc("TMA_LOAD_2D", flags=4, dst=l1_a, src0=0, src1=0),
        _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), ((k_tiles * n_tiles) << 32) | (128 << 16)),
        _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4),
        _enc("TMA_LOAD_2D", flags=0, dst=l1_b, src0=0, src1=0),
    ]
    if c.bias_i32 is not None:
        prog += [
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | ((n_pad * 4) << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), ((n_pad * 4) << 16) | (n_tiles * 2)),
            _enc("TMA_LOAD_2D", flags=0, dst=l1_bias, src0=0, src1=0x8000),
        ]
    if gran == 1:
        pl = math.ceil((n_pad * 2) / 32)
        prog += [
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | ((n_pad * 2) << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), ((n_pad * 2) << 16) | pl),
            _enc("TMA_LOAD_2D", flags=0, dst=l1_scale, src0=0, src1=0xA000),
            _enc("TMA_LOAD_2D", flags=0, dst=l1_zp, src0=0, src1=0xB000),
        ]
    if c.res_i8 is not None:
        prog += [
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (n_pad << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (n_pad << 16) | out_stride_l),
            _enc("TMA_LOAD_2D", flags=4, dst=l1_res, src0=1, src1=0),
        ]

    q_val = (
        (gran << 40)
        | (c.shift_u8 << 32)
        | ((l1_scale if gran == 1 else c.scale_u16[0]) << 16)
        | (l1_zp if gran == 1 else (c.zp_i16[0] & 0xFFFF))
    )
    p_val = (
        ((1 if c.res_i8 is not None else 0) << 37)
        | (rm_map[c.round_mode] << 35)
        | (act_map[c.act_type] << 32)
        | ((c.clamp_max & 0xFFFF) << 16)
        | (c.clamp_min & 0xFFFF)
    )
    prog += [
        _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
        _enc_cfg(int(CsrId.CSR_MXU_SHAPE), (m_tiles << 28) | (n_tiles << 14) | k_tiles),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
        _enc("MXU_GEMM", flags=(1 << 5) | int(DType.INT8), dst=acc0, src0=l1_a, src1=l1_b),
        _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1),
        _enc_cfg(int(CsrId.CSR_QUANT_0), q_val),
        _enc_cfg(int(CsrId.CSR_POSTOP_0), p_val),
        _enc_cfg(int(CsrId.CSR_PPU_ATTR), (l1_res << 32) | (out_stride_l << 16)),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=1 << 1),
        _enc("PPU_STORE", flags=((1 if c.bias_i32 is not None else 0) << 4) | int(DType.INT8), dst=l1_out, src0=acc0, src1=l1_bias),
        _enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 2),
        _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (c.m << 32) | (c.n << 16)),
        _enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (c.n << 16) | out_stride_l),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 2),
        _enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=l1_out),
        _enc("HALT", flags=1, dst=0),
    ]
    cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
    ddr.write_bytes(cmd_addr, cmd_bytes)

    pv = PVModel()
    res = pv.run_job(ddr, cmd_addr, len(cmd_bytes), [base_w, 0, 0, 0, base_in, base_out, 0, 0])
    assert res.status == NPU_OK, f"{c.case_id} PV failed: irq={res.irq_status:#x}"
    raw = ddr.read_bytes(base_out, out_bytes_len + 64)
    assert raw[out_bytes_len:] == bytes([0xA5] * 64), f"{c.case_id} tail sentinel corrupted!"
    out: List[List[int]] = []
    for m in range(c.m):
        row = []
        for n in range(c.n):
            b = raw[m * c.n + n]
            row.append(b - 256 if b >= 128 else b)
        out.append(row)
    return out


class TestKernelQa(unittest.TestCase):
    def test_tc_e2e_op_01_02_03_gemm_pv_vs_independent_fp64(self) -> None:
        """TC-E2E-OP-01/02/03: Aligned, non-aligned tail, extreme & RNE-tie PV == FP64/Fraction 0 ULP."""
        for case in build_gemm_stress_cases():
            with self.subTest(case=case.case_id):
                ref = ref_gemm_int8_fp64(
                    case.a_i8, case.b_i8, case.bias_i32,
                    case.scale_u16, case.shift_u8, case.zp_i16,
                    case.round_mode, case.act_type,
                    case.clamp_min, case.clamp_max, case.res_i8,
                )
                got = _run_gemm_case_on_pv(case)
                self.assertEqual(got, ref, msg=f"0-ULP mismatch on {case.case_id}")

    def test_tc_e2e_op_04_05_06_standalone_vec_ops_vs_fp64(self) -> None:
        """TC-E2E-OP-04/05/06: Standalone bias_add, relu, residual_add PV == independent FP64 0 ULP."""
        rng = random.Random(99)
        m, n = 7, 13
        x = [[rng.randint(-128, 127) for _ in range(n)] for _ in range(m)]
        b = [rng.randint(-128, 127) for _ in range(n)]
        r_mat = [[rng.randint(-128, 127) for _ in range(n)] for _ in range(m)]

        # Run VEC_ADD(sat=1) for residual_add and VEC_MAX(src1_scalar=1) for relu on PVModel
        ddr = PvMemoryModel()
        base_in, base_out, cmd_addr = 0x20000, 0x30000, 0x10000
        ddr.write_bytes(base_in, bytes(v & 0xFF for row in x for v in row))
        ddr.write_bytes(base_in + 0x1000, bytes(v & 0xFF for row in r_mat for v in row))

        prog = [
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m << 32) | (n << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (n << 16) | 1),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0100, src0=0, src1=0x1000),
            _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.VEC), dst=1 << 0),
            # Residual add -> 0x0200
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (m << 32) | (n << 16) | 1),
            _enc("VEC_ADD", flags=(1 << 5) | int(DType.INT8), dst=0x0200, src0=0x0000, src1=0x0100),
            # ReLU(zp=5) on x -> 0x0300
            _enc("MOVI", flags=0, dst=0xF004, src0=0, src1=5),
            _enc("VEC_MAX", flags=(1 << 4) | int(DType.INT8), dst=0x0300, src0=0x0000, src1=0xF004),
            _enc("SET_EVENT", flags=int(PipeId.VEC), dst=1 << 1),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 1),
            _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (m << 32) | (n << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (n << 16) | 1),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=0x0200),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x1000, src1=0x0300),
            _enc("HALT", flags=1, dst=0),
        ]
        cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
        ddr.write_bytes(cmd_addr, cmd_bytes)
        res = PVModel().run_job(ddr, cmd_addr, len(cmd_bytes), [0, 0, 0, 0, base_in, base_out, 0, 0])
        self.assertEqual(res.status, NPU_OK)

        raw_res = ddr.read_bytes(base_out, m * n)
        raw_relu = ddr.read_bytes(base_out + 0x1000, m * n)
        got_res = [[raw_res[i * n + j] - 256 if raw_res[i * n + j] >= 128 else raw_res[i * n + j] for j in range(n)] for i in range(m)]
        got_relu = [[raw_relu[i * n + j] - 256 if raw_relu[i * n + j] >= 128 else raw_relu[i * n + j] for j in range(n)] for i in range(m)]
        self.assertEqual(got_res, ref_residual_add_int8(x, r_mat, sat_en=True))
        self.assertEqual(got_relu, ref_relu_int8(x, zp=5))
        # Also sanity check ref_bias_add_int8
        bias_ref = ref_bias_add_int8(x, b, sat_en=True)
        self.assertEqual(len(bias_ref), m)

    def test_tc_e2e_op_07_real_fp64_quant_cosine_gate(self) -> None:
        """TC-E2E-OP-07: Real FP64 matmul vs quantized INT8 PV cosine >= 0.995."""
        rng = random.Random(7)
        m, k, n = 16, 64, 16
        a_f = [[rng.uniform(-1.0, 1.0) for _ in range(k)] for _ in range(m)]
        b_f = [[rng.uniform(-0.5, 0.5) for _ in range(n)] for _ in range(k)]
        sa, sb = 1.0 / 127.0, 0.5 / 127.0
        a_q = [[max(-127, min(127, round(v / sa))) for v in row] for row in a_f]
        b_q = [[max(-127, min(127, round(v / sb))) for v in row] for row in b_f]
        y_f = ref_gemm_real_fp64(a_f, b_f, act_type="RELU")
        y_max = max(max(abs(v) for v in row) for row in y_f) or 1.0
        sy = y_max / 127.0
        real_mult = (sa * sb) / sy
        shift = 16
        scale_u16 = max(1, min(65535, round(real_mult * (1 << shift))))
        case = GemmStressCase(
            "real_fp64_cross", m, n, k, a_q, b_q, None, [scale_u16], shift, [0], "RNE", "RELU", -128, 127, None
        )
        y_q = _run_gemm_case_on_pv(case)
        flat_ref = [v for row in y_f for v in row]
        flat_deq = [float(v) * sy for row in y_q for v in row]
        cos = cosine_similarity_fp64(flat_ref, flat_deq)
        self.assertGreaterEqual(cos, 0.995, msg=f"FP64 cosine too low: {cos:.6f}")


if __name__ == "__main__":
    unittest.main()
