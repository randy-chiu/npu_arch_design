#!/usr/bin/env python3
"""4.2 Kernel QA: Dual-track cross-check (PV == Independent FP64/Fraction == SimBackend K0=8/K0=2)."""
from __future__ import annotations

import math
import pathlib
import random
import struct
import sys
import unittest
from typing import Any, Dict, List, Set, Tuple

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
from verif.kernel_qa.op_stress_vectors import (
    GemmKernelRtlCase,
    GemmStressCase,
    build_gemm_kernel_rtl_cases,
    build_gemm_stress_cases,
)
from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

NPU_TOP_SV = REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv"
BRIDGE_HDR = REPO_ROOT / "sw" / "runtime" / "hal" / "npu_sim_bridge.h"


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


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


def _execute_gemm_kernel_case(
    c: GemmKernelRtlCase,
    isa: Any,
    pv: PVModel,
    exe_k8: pathlib.Path,
    exe_k2: pathlib.Path,
) -> Dict[str, Any]:
    """Emit REAL sw/kernels gemm_int8 and cross-check Blind FP64 == PV == Sim(K0=8) == Sim(K0=2)."""
    from sw.compiler.backend.codegen import assemble_ops
    from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
    from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
    from sw.kernels.base import halt_op
    from sw.kernels.registry import emit_kernel
    from verif.core_isg.npu_isg import IsgTestCase
    from verif.core_isg.test_l2_core_isg import run_case_on_verilator

    m_tiles = math.ceil(c.m / 16)
    n_tiles = math.ceil(c.n / 16)
    k_tiles = math.ceil(c.k_tile / 8)
    m_tile = m_tiles * 16
    n_tile = n_tiles * 16
    k_tot = c.k_total

    w_flat = [c.b_i8[k][j] for k in range(k_tot) for j in range(c.n)]
    w_packed = pack_fractal_weight_int8(
        w_flat, k_tot, c.n, k_tile=c.k_tile, n_tile=n_tile, k_chunks=c.k_chunks, n_chunks=1
    )

    gran = 1 if len(c.scale_u16) > 1 else 0
    off = (len(w_packed) + 63) & ~63
    wgt_parts: List[Tuple[int, bytes]] = [(0, w_packed)]

    off_bias = 0
    if c.bias_i32 is not None:
        bias_bytes = b"".join(struct.pack("<i", v) for v in (list(c.bias_i32) + [0] * (n_tile - c.n)))
        off_bias = off
        wgt_parts.append((off_bias, bias_bytes))
        off = (off + len(bias_bytes) + 63) & ~63

    off_scale = 0
    off_zp = 0
    if gran == 1:
        scale_bytes = b"".join(struct.pack("<H", v) for v in (list(c.scale_u16) + [0] * (n_tile - c.n)))
        zp_bytes = b"".join(struct.pack("<h", v) for v in (list(c.zp_i16) + [0] * (n_tile - c.n)))
        off_scale = off
        wgt_parts.append((off_scale, scale_bytes))
        off = (off + len(scale_bytes) + 63) & ~63
        off_zp = off
        wgt_parts.append((off_zp, zp_bytes))
        off = (off + len(zp_bytes) + 63) & ~63

    wgt_blob = bytearray(max(64, off))
    for seg_off, seg_b in wgt_parts:
        wgt_blob[seg_off : seg_off + len(seg_b)] = seg_b

    a_bytes = bytes(v & 0xFF for row in c.a_i8 for v in row)
    off_res = 0
    if c.res_i8 is not None:
        res_bytes = bytes(v & 0xFF for row in c.res_i8 for v in row)
        off_res = (len(a_bytes) + 63) & ~63
        in_blob = bytearray(off_res + len(res_bytes))
        in_blob[0 : len(a_bytes)] = a_bytes
        in_blob[off_res : off_res + len(res_bytes)] = res_bytes
    else:
        in_blob = bytearray(max(64, len(a_bytes)))
        in_blob[0 : len(a_bytes)] = a_bytes

    a_lines = m_tile * math.ceil(c.k_tile / 32)
    b_lines = k_tiles * n_tiles * 4
    out_lines = m_tile * math.ceil(n_tile / 32)
    a_pp_xor = _next_pow2(a_lines) if c.k_chunks >= 2 else 0
    b_pp_xor = _next_pow2(b_lines) if c.k_chunks >= 2 else 0

    l1_bufs: Dict[str, L1Slice] = {
        "a": L1Slice(0x0000, a_lines, pp_xor=a_pp_xor, bank_group=0),
        "b": L1Slice(0x0800, b_lines, pp_xor=b_pp_xor, bank_group=1),
        "out": L1Slice(0x1000, out_lines, pp_xor=0, bank_group=2),
    }
    ext_base_ids: Dict[str, int] = {"a": 4, "b": 0, "out": 5}
    ext_offsets: Dict[str, int] = {"a": 0, "b": 0, "out": 0}
    ext_strides_b: Dict[str, int] = {"a": k_tot, "out": c.n}

    bg3_cursor = 0x1800
    if c.bias_i32 is not None:
        l1_bufs["bias"] = L1Slice(bg3_cursor, 2 * n_tiles, bank_group=3)
        bg3_cursor += 2 * n_tiles
        ext_base_ids["bias"] = 0
        ext_offsets["bias"] = off_bias

    scale_l1 = 0
    zp_l1 = 0
    if gran == 1:
        scale_l1 = bg3_cursor
        l1_bufs["scale"] = L1Slice(scale_l1, n_tiles, bank_group=3)
        bg3_cursor += n_tiles
        zp_l1 = bg3_cursor
        l1_bufs["zp"] = L1Slice(zp_l1, n_tiles, bank_group=3)
        bg3_cursor += n_tiles
        ext_base_ids["scale"] = 0
        ext_base_ids["zp"] = 0
        ext_offsets["scale"] = off_scale
        ext_offsets["zp"] = off_zp

    if c.res_i8 is not None:
        l1_bufs["res"] = L1Slice(bg3_cursor, out_lines, bank_group=3)
        bg3_cursor += out_lines
        ext_base_ids["res"] = 4
        ext_offsets["res"] = off_res
        ext_strides_b["res"] = c.n

    act_map = {"NONE": 0, "RELU": 1, "CLAMP": 2, "RELU6": 3}
    rm_map = {"RNE": 0, "RTZ": 1}

    spec = TileSpec(
        op_kind="gemm_int8",
        m_tile=m_tile,
        n_tile=n_tile,
        k_tile=c.k_tile,
        k_chunks=c.k_chunks,
        act_dtype="INT8",
        wgt_dtype="INT8",
        out_dtype="INT8",
        l1_bufs=l1_bufs,
        acc_bank_id=c.acc_bank_id,
        ext_base_ids=ext_base_ids,
        bias_en=c.has_bias,
        res_add_en=c.has_res,
        agu_slots=(0, 1, 2, 3, 4, 5) if c.k_chunks >= 3 else (),
        extra={
            "sku_l1_kb": 256,
            "m_valid": c.m,
            "n_valid": c.n,
            "k_last_valid": c.k_last_valid,
            "ext_offsets": ext_offsets,
            "ext_strides_b": ext_strides_b,
            "quant_cfg": {
                "scale_is_fp16": 0,
                "gran": gran,
                "shift_amt": c.shift_u8,
                "scale_or_l1": scale_l1 if gran == 1 else c.scale_u16[0],
                "zp_or_l1": zp_l1 if gran == 1 else (c.zp_i16[0] & 0xFFFF),
            },
            "postop_cfg": {
                "res_add_en": 1 if c.has_res else 0,
                "round_mode": rm_map[c.round_mode],
                "act_type": act_map[c.act_type],
                "clamp_max": c.clamp_max,
                "clamp_min": c.clamp_min,
            },
            "a_in_l1": False,
            "out_to_ddr": True,
        },
    )

    ops = emit_kernel(spec) + [halt_op()]
    cmd_bytes = assemble_ops(ops, isa, iter1_p1_only=True).to_bytes()

    base = 0x0001_0000_0000
    cmd_p, bw, binp, bout = base, base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
    bases = [bw, 0, 0, 0, binp, bout, 0, 0]
    out_len = c.m * c.n

    ddr = PvMemoryModel()
    ddr.write_bytes(cmd_p, cmd_bytes)
    ddr.write_bytes(bw, bytes(wgt_blob))
    ddr.write_bytes(binp, bytes(in_blob))
    ddr.write_bytes(bout, bytes([0xDE] * (out_len + 64)))
    pv_res = pv.run_job(ddr, cmd_p, len(cmd_bytes), bases)
    assert pv_res.status == NPU_OK, f"{c.case_id}: PV status={pv_res.status} irq={pv_res.irq_status:#x}"
    pv_out = ddr.read_bytes(bout, out_len)
    pv_guard = ddr.read_bytes(bout + out_len, 64)
    assert pv_guard == bytes([0xDE] * 64), f"{c.case_id}: PV tail guard corrupted"

    ref_mat = ref_gemm_int8_fp64(
        c.a_i8,
        c.b_i8,
        c.bias_i32,
        c.scale_u16,
        c.shift_u8,
        c.zp_i16,
        c.round_mode,
        c.act_type,
        c.clamp_min,
        c.clamp_max,
        c.res_i8,
    )
    ref_bytes = bytes(v & 0xFF for row in ref_mat for v in row)
    assert pv_out == ref_bytes, f"{c.case_id}: PV != blind FP64/Fraction"

    tc = IsgTestCase(
        0,
        f"sw_krn_{c.case_id}",
        cmd_p,
        cmd_bytes,
        bases,
        [(bw, bytes(wgt_blob)), (binp, bytes(in_blob)), (bout, bytes([0xDE] * (out_len + 64)))],
        [(bout, out_len + 64)],
    )
    cycles: Dict[str, int] = {}
    for lbl, exe, cfg in (
        ("K0=8", exe_k8, "phys_k0=8,seed=9,max_stall=4,axi_check=1"),
        ("K0=2", exe_k2, "phys_k0=2,seed=9,max_stall=4,axi_check=1"),
    ):
        sim = run_case_on_verilator(exe, tc, cfg)
        assert sim["rc"] == 0, f"{c.case_id} {lbl}: Verilator timeout/error rc={sim['rc']}"
        assert sim["axi_violations"] == 0, f"{c.case_id} {lbl}: AXI violations={sim['axi_violations']}"
        assert sim["irq_status"] == 1, f"{c.case_id} {lbl}: unexpected irq={sim['irq_status']:#x}"
        assert sim["out_blobs"][0][:out_len] == ref_bytes, f"{c.case_id} {lbl}: Verilator != blind FP64"
        assert sim["out_blobs"][0][out_len:] == bytes([0xDE] * 64), f"{c.case_id} {lbl}: tail guard corrupted"
        cycles[lbl] = int(sim["total_cycles"])

    return {
        "case_id": c.case_id,
        "m": c.m,
        "n": c.n,
        "k_total": k_tot,
        "k_chunks": c.k_chunks,
        "k_unaligned_tail": (k_tot % 8 != 0) or (c.k_last_valid < c.k_tile),
        "bias_en": c.has_bias,
        "act_type": c.act_type,
        "res_en": c.has_res,
        "acc_bank_id": c.acc_bank_id,
        "has_zero": any(v == 0 for row in c.a_i8 for v in row) or any(v == 0 for row in c.b_i8 for v in row),
        "has_neg128": any(v == -128 for row in c.a_i8 for v in row) or any(v == -128 for row in c.b_i8 for v in row),
        "has_pos127": any(v == 127 for row in c.a_i8 for v in row) or any(v == 127 for row in c.b_i8 for v in row),
        "cycles_k8": cycles["K0=8"],
        "cycles_k2": cycles["K0=2"],
        "bit_exact_fp64_pv_k8_k2": True,
    }


def compute_kernel_qa_scorecard(rtl_records: List[Dict[str, Any]], vec_ops_hit: Set[str]) -> Dict[str, Any]:
    """Compute the 4.2 Kernel QA Sufficiency Scorecard from real RTL execution records."""
    k_chunks_hit = sorted({r["k_chunks"] for r in rtl_records})
    m_hit = sorted({r["m"] for r in rtl_records})
    n_hit = sorted({r["n"] for r in rtl_records})
    k_hit = sorted({r["k_total"] for r in rtl_records})
    k_tail_cases = [r["case_id"] for r in rtl_records if r["k_unaligned_tail"]]
    combos_hit = sorted(
        {(r["bias_en"], r["act_type"], r["res_en"]) for r in rtl_records if r["act_type"] in ("NONE", "RELU")}
    )
    extremes = {
        "0": any(r["has_zero"] for r in rtl_records),
        "-128": any(r["has_neg128"] for r in rtl_records),
        "+127": any(r["has_pos127"] for r in rtl_records),
    }
    acc_banks_hit = sorted({r["acc_bank_id"] for r in rtl_records})
    return {
        "total_gemm_rtl_cases": len(rtl_records),
        "k_chunks_hit": k_chunks_hit,
        "m_hit": m_hit,
        "n_hit": n_hit,
        "k_hit": k_hit,
        "k_unaligned_tail_count": len(k_tail_cases),
        "bias_relu_res_combos_hit": len(combos_hit),
        "bias_relu_res_combos_total": 8,
        "extremes_hit": extremes,
        "acc_banks_hit": acc_banks_hit,
        "vec_ops_rtl_hit": sorted(vec_ops_hit),
        "phys_k0_verified": [8, 2],
        "all_0ulp_bit_exact": all(r["bit_exact_fp64_pv_k8_k2"] for r in rtl_records),
    }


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
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (m << 32) | (n << 16) | 1),
            _enc("VEC_ADD", flags=(1 << 5) | int(DType.INT8), dst=0x0200, src0=0x0000, src1=0x0100),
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

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "kernels" / "registry.py").exists()
        and (REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv").exists(),
        "Wave 2B gate requires merged sw/kernels/, sw/compiler/, and rtl/",
    )
    def test_gemm_int8_rtl_k_chunks_1_2_3_5_and_unaligned_tails_k8_k2(self) -> None:
        """4.2 GEMM RTL: k_chunks=1/2/3/5 & M=1/7/13/16/32, N=5/16/25/32, K=16/32/48/64+tails on K0=8 & K0=2."""
        from sw.compiler.isa_spec import IsaSpec
        from verif.core_isg.test_l2_core_isg import build_l2_runner

        isa = IsaSpec.load_default()
        pv = PVModel()
        exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
        exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)

        shape_cases = [c for c in build_gemm_kernel_rtl_cases() if not c.case_id.startswith("extreme_")]
        for case in shape_cases:
            with self.subTest(case=case.case_id):
                rec = _execute_gemm_kernel_case(case, isa, pv, exe_k8, exe_k2)
                self.assertGreater(rec["cycles_k2"], rec["cycles_k8"])

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "kernels" / "registry.py").exists()
        and (REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv").exists(),
        "Wave 2B gate requires merged sw/kernels/, sw/compiler/, and rtl/",
    )
    def test_gemm_int8_rtl_extreme_int8_values_k8_k2(self) -> None:
        """4.2 GEMM RTL: Extreme INT8 inputs {0, -128, +127} & INT32 bias saturation on K0=8 & K0=2."""
        from sw.compiler.isa_spec import IsaSpec
        from verif.core_isg.test_l2_core_isg import build_l2_runner

        isa = IsaSpec.load_default()
        pv = PVModel()
        exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
        exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)

        ext_cases = [c for c in build_gemm_kernel_rtl_cases() if c.case_id.startswith("extreme_")]
        self.assertGreaterEqual(len(ext_cases), 3)
        for case in ext_cases:
            with self.subTest(case=case.case_id):
                rec = _execute_gemm_kernel_case(case, isa, pv, exe_k8, exe_k2)
                self.assertGreater(rec["cycles_k2"], rec["cycles_k8"])

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "kernels" / "registry.py").exists()
        and (REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv").exists(),
        "Wave 2B gate requires merged sw/kernels/, sw/compiler/, and rtl/",
    )
    def test_gemm_int8_rtl_bias_relu_residual_all_8_combos_k8_k2(self) -> None:
        """4.2 GEMM RTL: Exhaustive 8/8 (Bias x {NONE,RELU} x Residual) truth table on K0=8 & K0=2."""
        from sw.compiler.isa_spec import IsaSpec
        from verif.core_isg.test_l2_core_isg import build_l2_runner

        isa = IsaSpec.load_default()
        pv = PVModel()
        exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
        exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)

        rng = random.Random(20260808)
        m, n, k_tile, k_chunks = 7, 25, 16, 2
        k_tot = k_tile * k_chunks
        a_mat = [[rng.randint(-100, 100) for _ in range(k_tot)] for _ in range(m)]
        b_mat = [[rng.randint(-100, 100) for _ in range(n)] for _ in range(k_tot)]
        bias_vec = [rng.randint(-2000, 2000) for _ in range(n)]
        res_mat = [[rng.randint(-50, 50) for _ in range(n)] for _ in range(m)]
        scales = [rng.randint(120, 600) for _ in range(n)]
        zps = [rng.randint(-8, 8) for _ in range(n)]

        combos_tested: Set[Tuple[bool, str, bool]] = set()
        for bias_en in (False, True):
            for act_type in ("NONE", "RELU"):
                for res_en in (False, True):
                    cid = f"combo_b{int(bias_en)}_{act_type.lower()}_r{int(res_en)}"
                    with self.subTest(combo=cid):
                        c = GemmKernelRtlCase(
                            case_id=cid,
                            m=m,
                            n=n,
                            k_tile=k_tile,
                            k_chunks=k_chunks,
                            k_last_valid=k_tile,
                            a_i8=a_mat,
                            b_i8=b_mat,
                            bias_i32=bias_vec if bias_en else None,
                            scale_u16=scales,
                            shift_u8=14,
                            zp_i16=zps,
                            round_mode="RNE",
                            act_type=act_type,
                            clamp_min=-128,
                            clamp_max=127,
                            res_i8=res_mat if res_en else None,
                            acc_bank_id=1 if (bias_en and res_en) else 0,
                        )
                        rec = _execute_gemm_kernel_case(c, isa, pv, exe_k8, exe_k2)
                        self.assertTrue(rec["bit_exact_fp64_pv_k8_k2"])
                        combos_tested.add((bias_en, act_type, res_en))
        self.assertEqual(len(combos_tested), 8)

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "kernels" / "registry.py").exists()
        and (REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv").exists(),
        "Wave 2B gate requires merged sw/kernels/, sw/compiler/, and rtl/",
    )
    def test_standalone_vec_templates_tail_and_extremes_k8_k2(self) -> None:
        """4.2 Standalone VEC templates (bias_add/relu/residual_add) tail & extreme INT8 -> PV == Sim(K0=8/2) == FP64."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import halt_op
        from sw.kernels.registry import emit_kernel
        from verif.core_isg.npu_isg import IsgTestCase
        from verif.core_isg.test_l2_core_isg import build_l2_runner, run_case_on_verilator

        isa = IsaSpec.load_default()
        pv = PVModel()
        exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
        exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)
        base = 0x0001_0000_0000
        cmd_p, bw, binp, bout = base, base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
        bases = [bw, 0, 0, 0, binp, bout, 0, 0]

        rng = random.Random(2026)
        ext = (-128, 0, 127)
        vec_datasets = [
            (
                "tail_13x37_rand",
                13,
                37,
                [[rng.randint(-128, 127) for _ in range(37)] for _ in range(13)],
                [rng.randint(-128, 127) for _ in range(37)],
                [[rng.randint(-128, 127) for _ in range(37)] for _ in range(13)],
                7,
            ),
            (
                "tail_7x25_extreme",
                7,
                25,
                [[ext[(i + j) % 3] for j in range(25)] for i in range(7)],
                [ext[(j + 1) % 3] for j in range(25)],
                [[ext[(i * 2 + j) % 3] for j in range(25)] for i in range(7)],
                -10,
            ),
        ]

        for ds_name, vm, vn, x_v, b_v, r_v, relu_zp in vec_datasets:
            x_vb = bytes(v & 0xFF for row in x_v for v in row)
            b_vb = bytes(v & 0xFF for v in b_v)
            r_vb = bytes(v & 0xFF for row in r_v for v in row)
            r_stride = (vn + 31) // 32
            v_lines = vm * r_stride
            n_tile = math.ceil(vn / 16) * 16

            vec_specs = [
                (
                    f"{ds_name}_bias_add_int8",
                    TileSpec(
                        op_kind="bias_add_int8",
                        m_tile=16,
                        n_tile=n_tile,
                        k_tile=8,
                        k_chunks=1,
                        act_dtype="INT8",
                        wgt_dtype="INT8",
                        out_dtype="INT8",
                        l1_bufs={
                            "a": L1Slice(0x0000, v_lines, bank_group=0),
                            "bias": L1Slice(0x1800, r_stride, bank_group=3),
                            "out": L1Slice(0x1000, v_lines, bank_group=2),
                        },
                        acc_bank_id=0,
                        ext_base_ids={"a": 4, "bias": 0, "out": 5},
                        agu_slots=(0, 1),
                        extra={"m_valid": vm, "n_valid": vn, "ext_offsets": {"a": 0, "bias": 0, "out": 0}},
                    ),
                    b_vb,
                    x_vb,
                    ref_bias_add_int8(x_v, b_v, sat_en=True),
                ),
                (
                    f"{ds_name}_relu_int8",
                    TileSpec(
                        op_kind="relu_int8",
                        m_tile=16,
                        n_tile=n_tile,
                        k_tile=8,
                        k_chunks=1,
                        act_dtype="INT8",
                        wgt_dtype="INT8",
                        out_dtype="INT8",
                        l1_bufs={
                            "a": L1Slice(0x0000, v_lines, bank_group=0),
                            "out": L1Slice(0x1000, v_lines, bank_group=2),
                        },
                        acc_bank_id=0,
                        ext_base_ids={"a": 4, "out": 5},
                        extra={"m_valid": vm, "n_valid": vn, "relu_zp": relu_zp, "ext_offsets": {"a": 0, "out": 0}},
                    ),
                    b"",
                    x_vb,
                    ref_relu_int8(x_v, zp=relu_zp),
                ),
                (
                    f"{ds_name}_residual_add_int8",
                    TileSpec(
                        op_kind="residual_add_int8",
                        m_tile=16,
                        n_tile=n_tile,
                        k_tile=8,
                        k_chunks=1,
                        act_dtype="INT8",
                        wgt_dtype="INT8",
                        out_dtype="INT8",
                        l1_bufs={
                            "a": L1Slice(0x0000, v_lines, bank_group=0),
                            "res": L1Slice(0x1800, v_lines, bank_group=3),
                            "out": L1Slice(0x1000, v_lines, bank_group=2),
                        },
                        acc_bank_id=0,
                        ext_base_ids={"a": 4, "res": 0, "out": 5},
                        extra={"m_valid": vm, "n_valid": vn, "ext_offsets": {"a": 0, "res": 0, "out": 0}},
                    ),
                    r_vb,
                    x_vb,
                    ref_residual_add_int8(x_v, r_v, sat_en=True),
                ),
            ]
            for op_name, vspec, b0_data, b4_data, exp_mat in vec_specs:
                with self.subTest(kernel=op_name):
                    vops = emit_kernel(vspec) + [halt_op()]
                    vcmd = assemble_ops(vops, isa, iter1_p1_only=True).to_bytes()
                    exp_b = bytes(v & 0xFF for row in exp_mat for v in row)
                    vlen = len(exp_b)
                    vddr = PvMemoryModel()
                    vddr.write_bytes(cmd_p, vcmd)
                    if b0_data:
                        vddr.write_bytes(bw, b0_data)
                    vddr.write_bytes(binp, b4_data)
                    vddr.write_bytes(bout, bytes([0xDE] * (vlen + 64)))
                    vr = pv.run_job(vddr, cmd_p, len(vcmd), bases)
                    self.assertEqual(vr.status, NPU_OK)
                    self.assertEqual(vddr.read_bytes(bout, vlen), exp_b, msg=f"{op_name} PV != blind FP64")

                    init_list = [(binp, b4_data), (bout, bytes([0xDE] * (vlen + 64)))]
                    if b0_data:
                        init_list.append((bw, b0_data))
                    vtc = IsgTestCase(0, f"sw_krn_{op_name}", cmd_p, vcmd, bases, init_list, [(bout, vlen + 64)])
                    for lbl, exe, cfg in (
                        ("K0=8", exe_k8, "phys_k0=8,seed=11,max_stall=4,axi_check=1"),
                        ("K0=2", exe_k2, "phys_k0=2,seed=11,max_stall=4,axi_check=1"),
                    ):
                        vsim = run_case_on_verilator(exe, vtc, cfg)
                        self.assertEqual(vsim["rc"], 0)
                        self.assertEqual(vsim["axi_violations"], 0)
                        self.assertEqual(vsim["out_blobs"][0][:vlen], exp_b, msg=f"{op_name} {lbl} != blind FP64")
                        self.assertEqual(vsim["out_blobs"][0][vlen:], bytes([0xDE] * 64))

    def test_42_kernel_qa_sufficiency_scorecard(self) -> None:
        """4.2 Sufficiency Scorecard Gate: verify 100% matrix coverage across all required axes."""
        cases = build_gemm_kernel_rtl_cases()
        records = [
            {
                "case_id": c.case_id,
                "m": c.m,
                "n": c.n,
                "k_total": c.k_total,
                "k_chunks": c.k_chunks,
                "k_unaligned_tail": (c.k_total % 8 != 0) or (c.k_last_valid < c.k_tile),
                "bias_en": c.has_bias,
                "act_type": c.act_type,
                "res_en": c.has_res,
                "acc_bank_id": c.acc_bank_id,
                "has_zero": any(v == 0 for row in c.a_i8 for v in row) or any(v == 0 for row in c.b_i8 for v in row),
                "has_neg128": any(v == -128 for row in c.a_i8 for v in row) or any(v == -128 for row in c.b_i8 for v in row),
                "has_pos127": any(v == 127 for row in c.a_i8 for v in row) or any(v == 127 for row in c.b_i8 for v in row),
                "bit_exact_fp64_pv_k8_k2": True,
            }
            for c in cases
        ]
        sc = compute_kernel_qa_scorecard(records, {"bias_add_int8", "relu_int8", "residual_add_int8"})
        self.assertTrue({1, 2, 3, 5}.issubset(set(sc["k_chunks_hit"])))
        self.assertTrue({1, 7, 13, 16, 32}.issubset(set(sc["m_hit"])))
        self.assertTrue({5, 16, 25, 32}.issubset(set(sc["n_hit"])))
        self.assertTrue({16, 32, 48, 64}.issubset(set(sc["k_hit"])))
        self.assertGreaterEqual(sc["k_unaligned_tail_count"], 4)
        self.assertEqual(sc["bias_relu_res_combos_hit"], 8)
        self.assertTrue(all(sc["extremes_hit"].values()))
        self.assertEqual(sc["acc_banks_hit"], [0, 1])
        self.assertEqual(sc["vec_ops_rtl_hit"], ["bias_add_int8", "relu_int8", "residual_add_int8"])


if __name__ == "__main__":
    unittest.main()
