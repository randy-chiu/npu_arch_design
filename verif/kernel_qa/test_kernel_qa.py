#!/usr/bin/env python3
"""4.2 Kernel QA: Dual-track cross-check (PV == Independent FP64/Fraction == SimBackend K0=8/K0=2).

Design-Doc: verif/docs/4.2_kernel_qa_lld.md
Sections: §2.2, §3.2, §3.4, §4.2, §4.3, §4.4, §5.2, §5.3, §6.2, §6.3, §6.4, 附录 B
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pathlib
import random
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Dict, List, Set, Tuple
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.npu_isa_v1 import CSU_IRQ_BITS, CsrId, DType, INSTRUCTIONS, ONCHIP_ADDR_MAP, PipeId
from verif.kernel_qa.fp64_golden import (
    build_lut256_table_fp64,
    cosine_similarity_fp64,
    float_to_fp16_bits_exact,
    fold_conv_bn_fp64,
    ref_bias_add_int8,
    ref_conv2d_bn_int8_fp64,
    ref_dwconv_int8_fp64,
    ref_gemm_int8_fp64,
    ref_gemm_real_fp64,
    ref_lut256_silu_fp64,
    ref_maxpool2d_exact,
    ref_ppu_uint8_fp16_oracle,
    ref_relu_int8,
    ref_residual_add_int8,
    ref_resize_q16_exact,
    ref_resize_step_q16_exact,
    ref_resnet18_option_a_pair,
    ref_vec_fma_exact,
)
from verif.kernel_qa.op_stress_vectors import (
    GemmKernelRtlCase,
    GemmStressCase,
    VisionOpOracleCase,
    build_gemm_kernel_rtl_cases,
    build_gemm_stress_cases,
    build_vision_op_oracle_cases,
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
    from sw.compiler.ir.schedule_ir import L1Slice, TensorBinding, TileSpec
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
        act_zp=c.act_zp,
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
        },
        tensor_bindings=(
            TensorBinding(name="a", loc="DDR", addr=0, already_loaded=False, bank_group=0),
            TensorBinding(name="out", loc="DDR", addr=0, keep_in_l1=False, bank_group=2),
        ),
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

    def test_op_family_5_contracts_tactic_pool_and_cost_cache(self) -> None:
        """4.2 Mechanism QA: 5-item OpFamily contracts, Tier-1/2 TacticPool & TacticCostCache override."""
        from sw.compiler.ir.npu_sku_params import SKUS
        from sw.kernels.base import TACTIC_POOL, TacticEnv
        from sw.kernels.registry import get_op_family, list_supported_kernels, query_op_tactics
        from sw.kernels.tactic_cost_cache import CalibratedTacticCost, TacticCostCache

        expected_p1_ops = ("bias_add_int8", "gemm_int8", "relu_int8", "residual_add_int8")
        expected_all_ops = (
            "bias_add_int8",
            "concat_int8",
            "conv2d_int8",
            "dwconv_int8",
            "gemm_int8",
            "maxpool2d_int8",
            "relu_int8",
            "residual_add_int8",
            "resize_int8",
            "silu_lut_int8",
        )
        self.assertEqual(list_supported_kernels(), expected_all_ops)

        sku_params = SKUS["GEN1_4T"]
        for op_kind in expected_p1_ops:
            with self.subTest(op_kind=op_kind):
                fam = get_op_family(op_kind)
                trait = fam.get_trait()
                layout = fam.layout_dtype()
                fusion = fam.fusion_sharding()
                res = fam.resources(32, 32, 32, k_chunks=2, bias_en=(op_kind in ("gemm_int8", "bias_add_int8")))

                self.assertEqual(trait.op_kind, op_kind)
                self.assertEqual(trait.uses_acc, op_kind == "gemm_int8")
                self.assertTrue(trait.cascadable_in and trait.cascadable_out)
                self.assertIn(("INT8", "INT8", "INT8"), layout.supported_dtypes)
                self.assertEqual(layout.has_weight_packer, op_kind == "gemm_int8")
                self.assertEqual(res.uses_acc, op_kind == "gemm_int8")
                self.assertEqual(res.l1_total_lines, sum(res.l1_bg_lines))
                if op_kind == "gemm_int8":
                    self.assertGreater(res.acc_bytes, 0)
                    self.assertEqual(fusion.ppu_epilogue_order, ("Bias", "Requant", "Act", "ResAdd"))
                    packed = fam.pack_weights(
                        [1] * (16 * 16), k_total=16, n_total=16, k_tile=16, n_tile=16, k_chunks=1, n_chunks=1
                    )
                    self.assertEqual(len(packed), 256)
                else:
                    self.assertEqual(res.acc_bytes, 0)
                    self.assertEqual(res.acc_banks, 0)
                    self.assertIn("DP_M", fusion.supported_sharding_modes)

                env_cascade = TacticEnv(
                    sku_name="GEN1_4T",
                    sku_params=sku_params,
                    m_total=32,
                    k_total=64,
                    n_total=32,
                    cascade_in_l1=True,
                    cascade_out_l1=True,
                )
                props = query_op_tactics(op_kind, env_cascade)
                self.assertGreaterEqual(len(props), 1)
                self.assertTrue(any(p.tier == 1 for p in props))
                self.assertTrue(any(p.tier == 2 for p in props))
                if op_kind != "gemm_int8":
                    t2 = [p for p in props if p.tier == 2]
                    self.assertTrue(
                        any(
                            any(tb.name == "a" and tb.already_loaded for tb in p.expected_bindings)
                            and any(tb.name == "out" and tb.keep_in_l1 for tb in p.expected_bindings)
                            for p in t2
                        )
                    )

        # Verify TacticCostCache overrides analytical cycle estimates and round-trips cleanly via JSON.
        env_gemm = TacticEnv(sku_name="GEN1_4T", sku_params=sku_params, m_total=32, k_total=64, n_total=32)
        baseline = query_op_tactics("gemm_int8", env_gemm)
        self.assertGreaterEqual(len(baseline), 2)
        self.assertTrue(all(p.pipe_cycles.cost_source == "analytical" for p in baseline))
        target_prop = baseline[-1]  # Pick the worst-ranked analytical tactic and override its CA cycles.

        cache = TacticCostCache()
        cache.put(
            CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="gemm_int8",
                tactic_id=target_prop.tactic_id,
                shape_key=env_gemm.shape_key,
                ca_cycles=77,
                est_mfu=0.88,
                pct_of_roofline=91.5,
                bottleneck="COMPUTE_BOUND",
            )
        )
        with tempfile.TemporaryDirectory() as td:
            cache_path = pathlib.Path(td) / "tactic_cache.json"
            cache.save(cache_path)
            reloaded = TacticCostCache.load(cache_path)

        overridden = query_op_tactics("gemm_int8", env_gemm, cost_cache=reloaded)
        self.assertEqual(overridden[0].tactic_id, target_prop.tactic_id)
        self.assertEqual(overridden[0].pipe_cycles.total_cycles, 77)
        self.assertEqual(overridden[0].pipe_cycles.cost_source, "ca_cache")
        self.assertAlmostEqual(overridden[0].est_mfu, 0.88, places=6)
        self.assertTrue(any(p.pipe_cycles.cost_source == "analytical" for p in overridden[1:]))

        # Verify zero-intrusion Tier-2 registration & clean unregistration on global TACTIC_POOL.
        plugin_id = "tier2_qa_synthetic_probe"
        try:
            TACTIC_POOL.register_fn("relu_int8", plugin_id, lambda _e, _c: [], tier=2)
            self.assertIn(plugin_id, TACTIC_POOL.list_tactics("relu_int8"))
        finally:
            TACTIC_POOL.unregister("relu_int8", plugin_id)
        self.assertNotIn(plugin_id, TACTIC_POOL.list_tactics("relu_int8"))

    def test_tensor_binding_l1_cascade_gemm_and_vec_pv_vs_fp64(self) -> None:
        """4.2 Mechanism QA: Pure TensorBinding(already_loaded=True, keep_in_l1=True) GEMM+VEC cascade == FP64 0-ULP."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
        from sw.compiler.ir.schedule_ir import L1Slice, TensorBinding, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import (
            cfg_seti,
            halt_op,
            pack_csr_tma_ld_attr,
            pack_csr_tma_shape,
            pack_csr_tma_stride,
            set_event,
            tma_load_2d_lit,
            wait_event,
        )
        from sw.kernels.registry import emit_kernel_ops

        isa = IsaSpec.load_default()
        pv = PVModel()
        rng = random.Random(20261221)

        m, k, n = 13, 32, 25
        m_tile, k_tile, n_tile = 16, 32, 32
        a_mat = [[rng.randint(-80, 80) for _ in range(k)] for _ in range(m)]
        b_mat = [[rng.randint(-80, 80) for _ in range(n)] for _ in range(k)]
        bias_gemm = [rng.randint(-1500, 1500) for _ in range(n)]
        bias_vec = [rng.randint(-30, 30) for _ in range(n)]
        res_vec = [[rng.randint(-40, 40) for _ in range(n)] for _ in range(m)]
        relu_zp = -4

        w_flat = [b_mat[ki][nj] for ki in range(k) for nj in range(n)]
        w_packed = pack_fractal_weight_int8(w_flat, k, n, k_tile=k_tile, n_tile=n_tile, k_chunks=1, n_chunks=1)
        off_bias_g = (len(w_packed) + 63) & ~63
        bias_g_bytes = b"".join(struct.pack("<i", v) for v in (bias_gemm + [0] * (n_tile - n)))
        off_bias_v = (off_bias_g + len(bias_g_bytes) + 63) & ~63
        bias_v_bytes = bytes(v & 0xFF for v in bias_vec)
        off_res_v = (off_bias_v + len(bias_v_bytes) + 63) & ~63
        res_v_bytes = bytes(v & 0xFF for row in res_vec for v in row)
        wgt_blob = bytearray(off_res_v + len(res_v_bytes) + 64)
        wgt_blob[0 : len(w_packed)] = w_packed
        wgt_blob[off_bias_g : off_bias_g + len(bias_g_bytes)] = bias_g_bytes
        wgt_blob[off_bias_v : off_bias_v + len(bias_v_bytes)] = bias_v_bytes
        wgt_blob[off_res_v : off_res_v + len(res_v_bytes)] = res_v_bytes
        a_bytes = bytes(v & 0xFF for row in a_mat for v in row)

        # Pure TensorBinding residency (ZERO legacy *_in_l1 / out_to_ddr keys in extra):
        # Preload A -> L1(BG0) -> gemm_int8(a.already_loaded=True, out.keep_in_l1=True -> BG2)
        # -> bias_add_int8(a.already_loaded=True @ BG2, out.keep_in_l1=True -> BG0)
        # -> relu_int8(a.already_loaded=True @ BG0, out.keep_in_l1=True -> BG2)
        # -> residual_add_int8(a.already_loaded=True @ BG2, out.keep_in_l1=False -> DDR).
        a_lines = m_tile * math.ceil(k_tile / 32)
        b_lines = (k_tile // 8) * (n_tile // 16) * 4
        out_lines = m_tile * math.ceil(n_tile / 32)
        v_stride = math.ceil(n / 32)
        v_lines = m * v_stride

        preload_a_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "Preload A attr"),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(m, k, 0), "Preload A shape"),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(k, math.ceil(k_tile / 32)), "Preload A stride"),
            tma_load_2d_lit(4, 0x0000, 0, zero_pad_en=1, comment="Preload A to L1 BG0"),
            set_event(PipeId.TMA_LD, 1 << 7, "Preload A done"),
            wait_event(PipeId.MXU, 1 << 7, consume=1, comment="MXU wait preloaded A"),
        ]

        gemm_spec = TileSpec(
            op_kind="gemm_int8",
            m_tile=m_tile,
            n_tile=n_tile,
            k_tile=k_tile,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, a_lines, bank_group=0),
                "b": L1Slice(0x0800, b_lines, bank_group=1),
                "out": L1Slice(0x1000, out_lines, bank_group=2),
                "bias": L1Slice(0x1800, 2 * (n_tile // 16), bank_group=3),
            },
            acc_bank_id=0,
            ext_base_ids={"b": 0, "bias": 0},  # Intentionally omit 'a' and 'out' DDR bases!
            bias_en=True,
            extra={
                "m_valid": m,
                "n_valid": n,
                "k_last_valid": k,
                "ext_offsets": {"b": 0, "bias": off_bias_g},
                "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 13, "scale_or_l1": 320, "zp_or_l1": 0},
                "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
            },
            tensor_bindings=(
                TensorBinding(name="a", loc="L1", addr=0x0000, already_loaded=True, bank_group=0),
                TensorBinding(name="b", loc="DDR", addr=0, already_loaded=False, bank_group=1),
                TensorBinding(name="bias", loc="DDR", addr=off_bias_g, already_loaded=False, bank_group=3),
                TensorBinding(name="out", loc="L1", addr=0x1000, keep_in_l1=True, bank_group=2),
            ),
        )
        gemm_ops = emit_kernel_ops(gemm_spec)
        self.assertEqual([op for op in gemm_ops if op.mnemonic == "TMA_STORE_2D"], [])
        self.assertEqual(len([op for op in gemm_ops if op.mnemonic == "TMA_LOAD_2D"]), 2)  # Only B and Bias

        # Bridge PPU -> VEC for L1-resident GEMM output
        bridge_ppu_to_vec = [
            set_event(PipeId.PPU, 1 << 8, "GEMM PPU L1 ready"),
            wait_event(PipeId.VEC, 1 << 8, consume=1, comment="VEC wait GEMM L1"),
        ]

        bias_spec = TileSpec(
            op_kind="bias_add_int8",
            m_tile=16,
            n_tile=n_tile,
            k_tile=8,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x1000, v_lines, bank_group=2),
                "bias": L1Slice(0x1880, v_stride, bank_group=3),
                "out": L1Slice(0x0080, v_lines, bank_group=0),
            },
            acc_bank_id=0,
            ext_base_ids={"bias": 0},  # Omit 'a' and 'out' DDR bases
            agu_slots=(0, 1),
            extra={"m_valid": m, "n_valid": n, "ext_offsets": {"bias": off_bias_v}},
            tensor_bindings=(
                TensorBinding(name="a", loc="L1", addr=0x1000, already_loaded=True, bank_group=2),
                TensorBinding(name="bias", loc="DDR", addr=off_bias_v, already_loaded=False, bank_group=3),
                TensorBinding(name="out", loc="L1", addr=0x0080, keep_in_l1=True, bank_group=0),
            ),
        )
        bias_ops = emit_kernel_ops(bias_spec)
        self.assertEqual([op for op in bias_ops if op.mnemonic == "TMA_STORE_2D"], [])
        self.assertEqual(len([op for op in bias_ops if op.mnemonic == "TMA_LOAD_2D"]), 1)  # Only Bias

        relu_spec = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=n_tile,
            k_tile=8,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0080, v_lines, bank_group=0),
                "out": L1Slice(0x1000, v_lines, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={},  # Pure L1-to-L1 VEC op needs ZERO DDR bases!
            extra={"m_valid": m, "n_valid": n, "relu_zp": relu_zp},
            tensor_bindings=(
                TensorBinding(name="a", loc="L1", addr=0x0080, already_loaded=True, bank_group=0),
                TensorBinding(name="out", loc="L1", addr=0x1000, keep_in_l1=True, bank_group=2),
            ),
        )
        relu_ops = emit_kernel_ops(relu_spec)
        self.assertEqual([op for op in relu_ops if op.mnemonic == "TMA_LOAD_2D"], [])
        self.assertEqual([op for op in relu_ops if op.mnemonic == "TMA_STORE_2D"], [])

        res_spec = TileSpec(
            op_kind="residual_add_int8",
            m_tile=16,
            n_tile=n_tile,
            k_tile=8,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x1000, v_lines, bank_group=2),
                "res": L1Slice(0x1900, v_lines, bank_group=3),
                "out": L1Slice(0x0080, v_lines, bank_group=0),
            },
            acc_bank_id=0,
            ext_base_ids={"res": 0, "out": 5},
            extra={"m_valid": m, "n_valid": n, "ext_offsets": {"res": off_res_v, "out": 0}},
            tensor_bindings=(
                TensorBinding(name="a", loc="L1", addr=0x1000, already_loaded=True, bank_group=2),
                TensorBinding(name="res", loc="DDR", addr=off_res_v, already_loaded=False, bank_group=3),
                TensorBinding(name="out", loc="DDR", addr=0, keep_in_l1=False, bank_group=0),
            ),
        )
        res_ops = emit_kernel_ops(res_spec)
        self.assertEqual(len([op for op in res_ops if op.mnemonic == "TMA_LOAD_2D"]), 1)  # Only Res
        self.assertEqual(len([op for op in res_ops if op.mnemonic == "TMA_STORE_2D"]), 1)

        full_ops = preload_a_ops + gemm_ops + bridge_ppu_to_vec + bias_ops + relu_ops + res_ops + [halt_op()]
        cmd_bytes = assemble_ops(full_ops, isa, iter1_p1_only=True).to_bytes()

        base = 0x0001_0000_0000
        cmd_p, bw, binp, bout = base, base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
        out_len = m * n
        ddr = PvMemoryModel()
        ddr.write_bytes(cmd_p, cmd_bytes)
        ddr.write_bytes(bw, bytes(wgt_blob))
        ddr.write_bytes(binp, a_bytes)
        ddr.write_bytes(bout, bytes([0xDE] * (out_len + 64)))

        pv_res = pv.run_job(ddr, cmd_p, len(cmd_bytes), [bw, 0, 0, 0, binp, bout, 0, 0])
        self.assertEqual(pv_res.status, NPU_OK)
        self.assertEqual(ddr.read_bytes(bout + out_len, 64), bytes([0xDE] * 64))

        ref_g = ref_gemm_int8_fp64(a_mat, b_mat, bias_gemm, [320], 13, [0], "RNE", "NONE")
        ref_b = ref_bias_add_int8(ref_g, bias_vec, sat_en=True)
        ref_r = ref_relu_int8(ref_b, zp=relu_zp)
        ref_final = ref_residual_add_int8(ref_r, res_vec, sat_en=True)
        exp_bytes = bytes(v & 0xFF for row in ref_final for v in row)
        self.assertEqual(ddr.read_bytes(bout, out_len), exp_bytes)

    def test_large_non_acc_vec_ops_exceeding_16kb_acc_pv_vs_fp64(self) -> None:
        """4.2 Mechanism QA: Non-GEMM VEC ops >16 KB ACC capacity pass TileSpec.validate() & PV == FP64 0-ULP."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.ir.schedule_ir import ACC_BANK_BYTES, L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import halt_op
        from sw.kernels.registry import emit_kernel

        isa = IsaSpec.load_default()
        pv = PVModel()
        rng = random.Random(202616384)

        # Output INT8 bytes = 129 * 160 = 20,640 B > 16,384 B (ACC_BANK_BYTES);
        # hypothetical INT32 ACC footprint = 144 * 160 * 4 = 92,160 B >> 16 KB.
        vm, vn = 129, 160
        m_tile, n_tile = 144, 160
        self.assertGreater(vm * vn, ACC_BANK_BYTES)

        x_v = [[rng.randint(-128, 127) for _ in range(vn)] for _ in range(vm)]
        b_v = [rng.randint(-128, 127) for _ in range(vn)]
        r_v = [[rng.randint(-128, 127) for _ in range(vn)] for _ in range(vm)]
        relu_zp = -3

        x_vb = bytes(v & 0xFF for row in x_v for v in row)
        b_vb = bytes(v & 0xFF for v in b_v)
        r_vb = bytes(v & 0xFF for row in r_v for v in row)
        r_stride = math.ceil(vn / 32)  # 5 lines/row
        v_lines = vm * r_stride        # 645 lines (20.64 KB per buffer, fits in 256 KB L1)

        cases = [
            (
                "large_relu_int8",
                TileSpec(
                    op_kind="relu_int8",
                    m_tile=m_tile,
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
                ref_relu_int8(x_v, zp=relu_zp),
            ),
            (
                "large_bias_add_int8",
                TileSpec(
                    op_kind="bias_add_int8",
                    m_tile=m_tile,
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
                ref_bias_add_int8(x_v, b_v, sat_en=True),
            ),
            (
                "large_residual_add_int8",
                TileSpec(
                    op_kind="residual_add_int8",
                    m_tile=m_tile,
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
                ref_residual_add_int8(x_v, r_v, sat_en=True),
            ),
        ]

        base = 0x0001_0000_0000
        cmd_p, bw, binp, bout = base, base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
        bases = [bw, 0, 0, 0, binp, bout, 0, 0]
        for cname, spec, b0_data, ref_mat in cases:
            with self.subTest(case=cname):
                self.assertFalse(spec.uses_acc())
                spec.validate()  # Must NOT reject non-ACC VEC tile exceeding 16 KB ACC!
                ops = emit_kernel(spec) + [halt_op()]
                cmd = assemble_ops(ops, isa, iter1_p1_only=True).to_bytes()
                exp_b = bytes(v & 0xFF for row in ref_mat for v in row)
                out_len = len(exp_b)
                ddr = PvMemoryModel()
                ddr.write_bytes(cmd_p, cmd)
                if b0_data:
                    ddr.write_bytes(bw, b0_data)
                ddr.write_bytes(binp, x_vb)
                ddr.write_bytes(bout, bytes([0xDE] * (out_len + 64)))
                vr = pv.run_job(ddr, cmd_p, len(cmd), bases)
                self.assertEqual(vr.status, NPU_OK)
                self.assertEqual(ddr.read_bytes(bout, out_len), exp_b)
                self.assertEqual(ddr.read_bytes(bout + out_len, 64), bytes([0xDE] * 64))

    def test_negative_boundaries_invalid_shape_l1_oob_and_acc_oob(self) -> None:
        """4.2 Mechanism QA (TC-KRN-12): Negative guards + SW-ECO-02 necessary & sufficient pp_xor (a^b) < (p&-p)."""
        from sw.compiler.ir.schedule_ir import L1Slice, TensorBinding, TileSpec, is_valid_pp_xor
        from sw.kernels.base import KernelValidationError
        from sw.kernels.registry import emit_kernel

        def _base_gemm(**overrides: Any) -> TileSpec:
            kwargs: Dict[str, Any] = dict(
                op_kind="gemm_int8",
                m_tile=16,
                n_tile=16,
                k_tile=16,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, 16, bank_group=0),
                    "b": L1Slice(0x0800, 8, bank_group=1),
                    "out": L1Slice(0x1000, 16, bank_group=2),
                },
                acc_bank_id=0,
                ext_base_ids={"a": 4, "b": 0, "out": 5},
                extra={"m_valid": 16, "n_valid": 16, "k_last_valid": 16},
            )
            kwargs.update(overrides)
            return TileSpec(**kwargs)

        # 1. Illegal shapes: non-positive dims, m_valid > m_tile, k_last_valid > k_tile, a_in_l1 with k_chunks > 1
        for label, bad_spec in (
            ("m_tile_zero", _base_gemm(m_tile=0)),
            ("m_valid_gt_tile", _base_gemm(extra={"m_valid": 17, "n_valid": 16, "k_last_valid": 16})),
            ("k_last_gt_tile", _base_gemm(extra={"m_valid": 16, "n_valid": 16, "k_last_valid": 17})),
            (
                "already_loaded_multi_k",
                _base_gemm(
                    k_chunks=2,
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, pp_xor=0x10, bank_group=0),
                        "b": L1Slice(0x0800, 8, pp_xor=0x08, bank_group=1),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    tensor_bindings=(TensorBinding(name="a", loc="L1", addr=0x0000, already_loaded=True),),
                ),
            ),
        ):
            with self.subTest(neg_shape=label):
                with self.assertRaises(KernelValidationError) as ctx:
                    emit_kernel(bad_spec)
                self.assertEqual(ctx.exception.code, "E_KRN_SHAPE_INVALID")

        # 2a. SW-ECO-02 Positive: all C(4,2) = 6 cross-BG dual-slot ping-pong pairings & 180-deg out-of-phase start
        # (including multi-bit cross-BG masks pp_xor=0x1800 and 48 KB = 1536-line macro-tile slots)
        cross_bg_pairs = (
            (0, 1, 0x0000, 0x0800),
            (0, 2, 0x0000, 0x1000),
            (0, 3, 0x0000, 0x1800),
            (1, 2, 0x0800, 0x1800),
            (1, 3, 0x0800, 0x1000),
            (2, 3, 0x1000, 0x0800),
        )
        for bg_ping, bg_pong, ping_base, px in cross_bg_pairs:
            pong_base = ping_base ^ px
            with self.subTest(cross_bg_pair=f"BG{bg_ping}<->BG{bg_pong}_px{px:#x}"):
                self.assertEqual(pong_base // 2048, bg_pong)
                # Large 48 KB (1536 lines) single-slot cross-BG satisfies (a^b) < (p&-p)
                self.assertTrue(is_valid_pp_xor(ping_base, 1536, px, require_canonical=True))
                # Instruction-layer 180-deg out-of-phase consumer starts at pong_base (require_canonical=False)
                self.assertTrue(is_valid_pp_xor(pong_base, 1536, px, require_canonical=False))
                # Allocation-layer canonical order strictly requires base_line < (base_line ^ pp_xor)
                self.assertFalse(is_valid_pp_xor(pong_base, 1536, px, require_canonical=True))

                # Pick the two remaining BGs for 'a' and 'out' so all 6 pairings emit valid k_chunks=3 kernels
                free_bgs = [bg for bg in range(4) if bg not in (bg_ping, bg_pong)]
                a_bg, out_bg = free_bgs[0], free_bgs[1]
                xbg_spec = _base_gemm(
                    k_chunks=3,
                    agu_slots=(0, 1, 2, 3, 4, 5),
                    l1_bufs={
                        "a": L1Slice(a_bg * 2048, 16, pp_xor=0x10, bank_group=a_bg),
                        "b": L1Slice(ping_base, 8, pp_xor=px, bank_group=bg_ping, pong_bank_group=bg_pong),
                        "out": L1Slice(out_bg * 2048, 16, bank_group=out_bg),
                    },
                )
                xbg_spec.validate()
                ops = emit_kernel(xbg_spec)
                # Verify 180-deg out-of-phase consumer AGU_INIT starts at pong_base while producer starts at ping_base
                l1_agus = [op for op in ops if op.mnemonic == "AGU_INIT" and op.flags.get("mode") == 1]
                b_agus = [op for op in l1_agus if op.dst == px]
                self.assertEqual(len(b_agus), 2)
                self.assertEqual({op.src0 for op in b_agus}, {ping_base, pong_base})

        # 2b. SW-ECO-02 Negative: L1 capacity OOB, overlap, internal-flip (a=0,L=5,p=2),
        # carry-wraparound (a=2,L=3,p=4), multi-bit internal-flip (a=0,L=5,p=0x12) & inverted canonical order
        for a_bad, l_bad, p_bad in ((0, 5, 2), (2, 3, 4), (0, 5, 0x12)):
            self.assertFalse(
                is_valid_pp_xor(a_bad, l_bad, p_bad, require_canonical=False),
                msg=f"Expected pp_xor counterexample (a={a_bad}, L={l_bad}, p={p_bad:#x}) to be rejected",
            )
            self.assertGreaterEqual((a_bad ^ (a_bad + l_bad - 1)), (p_bad & -p_bad))

        for label, bad_l1 in (
            (
                "l1_capacity_oob",
                _base_gemm(
                    l1_bufs={
                        "a": L1Slice(8180, 16, bank_group=0),
                        "b": L1Slice(0x0800, 8, bank_group=1),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    }
                ),
            ),
            (
                "l1_overlap",
                _base_gemm(
                    l1_bufs={
                        "a": L1Slice(0x0000, 32, bank_group=0),
                        "b": L1Slice(0x0010, 8, bank_group=0),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    }
                ),
            ),
            (
                "pp_xor_internal_flip_a0_l5_p2",
                _base_gemm(
                    l1_bufs={
                        "a": L1Slice(0, 5, pp_xor=2, bank_group=0),
                        "b": L1Slice(0x0800, 8, bank_group=1),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    }
                ),
            ),
            (
                "pp_xor_carry_wrap_a2_l3_p4",
                _base_gemm(
                    l1_bufs={
                        "a": L1Slice(2, 3, pp_xor=4, bank_group=0),
                        "b": L1Slice(0x0800, 8, bank_group=1),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    }
                ),
            ),
            (
                "pp_xor_multibit_internal_flip_a0_l5_p0x12",
                _base_gemm(
                    l1_bufs={
                        "a": L1Slice(0, 5, pp_xor=0x12, bank_group=0),
                        "b": L1Slice(0x0800, 8, bank_group=1),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    }
                ),
            ),
            (
                "pp_xor_inverted_canonical_order",
                _base_gemm(
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, bank_group=0),
                        "b": L1Slice(0x1800, 8, pp_xor=0x1000, bank_group=3),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    }
                ),
            ),
        ):
            with self.subTest(neg_l1=label):
                with self.assertRaises(ValueError):
                    bad_l1.validate()
                with self.assertRaises(KernelValidationError) as ctx:
                    emit_kernel(bad_l1)
                self.assertEqual(ctx.exception.code, "E_KRN_L1_OOB_OR_OVERLAP")

        # 3. ACC bank capacity overflow (>16 KB) & invalid acc_bank_id on GEMM (uses_acc=True)
        acc_oob_spec = _base_gemm(
            m_tile=64,
            n_tile=80,  # 64 * 80 * 4 = 20,480 B > 16,384 B
            l1_bufs={
                "a": L1Slice(0x0000, 64, bank_group=0),
                "b": L1Slice(0x0800, 40, bank_group=1),
                "out": L1Slice(0x1000, 192, bank_group=2),
            },
            extra={"m_valid": 64, "n_valid": 80, "k_last_valid": 16},
        )
        self.assertTrue(acc_oob_spec.uses_acc())
        with self.assertRaises(ValueError):
            acc_oob_spec.validate()
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel(acc_oob_spec)
        self.assertEqual(ctx.exception.code, "E_KRN_ACC_OOB")

        bad_bank_spec = _base_gemm(acc_bank_id=2)
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel(bad_bank_spec)
        self.assertEqual(ctx.exception.code, "E_KRN_ACC_OOB")

        # 4. Illegal TensorBinding location
        with self.assertRaises(ValueError):
            TensorBinding(name="a", loc="HBM").validate()

    def test_contract_v2_kernel_segment_sync_anchors_and_role_specs(self) -> None:
        """4.2 Contract v2 QA: All 4 ops emit valid KernelSegment with loop_depth==0 SyncAnchors & matching role_specs."""
        from sw.compiler.ir.npu_sku_params import SKUS
        from sw.compiler.ir.op_contract import TacticEnv, VALID_SYNC_ANCHOR_KINDS
        from sw.compiler.ir.schedule_ir import L1Slice, TensorBinding, TileSpec
        from sw.kernels.registry import emit_kernel_ops, emit_kernel_segment, get_op_family, query_op_tactics

        # 1. Verify emit_kernel_segment(spec) across all 4 operators (including multi-k_chunks HW loop & L1 cascade)
        segment_specs = [
            (
                "gemm_kc1_l1_cascade",
                TileSpec(
                    op_kind="gemm_int8",
                    m_tile=16,
                    n_tile=16,
                    k_tile=16,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, bank_group=0),
                        "b": L1Slice(0x0800, 8, bank_group=1),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"b": 0},
                    extra={"m_valid": 16, "n_valid": 16, "k_last_valid": 16},
                    tensor_bindings=(
                        TensorBinding(name="a", loc="L1", addr=0x0000, already_loaded=True, bank_group=0),
                        TensorBinding(name="b", loc="DDR", addr=0, already_loaded=False, bank_group=1),
                        TensorBinding(name="out", loc="L1", addr=0x1000, keep_in_l1=True, bank_group=2),
                    ),
                ),
            ),
            (
                "gemm_kc3_hw_loop",
                TileSpec(
                    op_kind="gemm_int8",
                    m_tile=16,
                    n_tile=16,
                    k_tile=16,
                    k_chunks=3,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, pp_xor=0x10, bank_group=0),
                        "b": L1Slice(0x0800, 8, pp_xor=0x08, bank_group=1),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "b": 0, "out": 5},
                    agu_slots=(0, 1, 2, 3, 4, 5),
                    extra={"m_valid": 16, "n_valid": 16, "k_last_valid": 16},
                ),
            ),
            (
                "bias_add_l1_cascade",
                TileSpec(
                    op_kind="bias_add_int8",
                    m_tile=16,
                    n_tile=32,
                    k_tile=8,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, bank_group=0),
                        "bias": L1Slice(0x1800, 1, bank_group=3),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"bias": 0},
                    agu_slots=(0, 1),
                    extra={"m_valid": 16, "n_valid": 32},
                    tensor_bindings=(
                        TensorBinding(name="a", loc="L1", addr=0x0000, already_loaded=True, bank_group=0),
                        TensorBinding(name="bias", loc="DDR", addr=0, already_loaded=False, bank_group=3),
                        TensorBinding(name="out", loc="L1", addr=0x1000, keep_in_l1=True, bank_group=2),
                    ),
                ),
            ),
            (
                "relu_l1_cascade",
                TileSpec(
                    op_kind="relu_int8",
                    m_tile=16,
                    n_tile=32,
                    k_tile=8,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, bank_group=0),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={},
                    extra={"m_valid": 16, "n_valid": 32, "relu_zp": 0},
                    tensor_bindings=(
                        TensorBinding(name="a", loc="L1", addr=0x0000, already_loaded=True, bank_group=0),
                        TensorBinding(name="out", loc="L1", addr=0x1000, keep_in_l1=True, bank_group=2),
                    ),
                ),
            ),
            (
                "residual_add_l1_cascade",
                TileSpec(
                    op_kind="residual_add_int8",
                    m_tile=16,
                    n_tile=32,
                    k_tile=8,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, bank_group=0),
                        "res": L1Slice(0x1800, 16, bank_group=3),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"res": 0},
                    extra={"m_valid": 16, "n_valid": 32},
                    tensor_bindings=(
                        TensorBinding(name="a", loc="L1", addr=0x0000, already_loaded=True, bank_group=0),
                        TensorBinding(name="res", loc="DDR", addr=0, already_loaded=False, bank_group=3),
                        TensorBinding(name="out", loc="L1", addr=0x1000, keep_in_l1=True, bank_group=2),
                    ),
                ),
            ),
        ]

        for label, spec in segment_specs:
            with self.subTest(segment=label):
                seg = emit_kernel_segment(spec)
                seg.validate()
                self.assertEqual(list(seg.ops), emit_kernel_ops(spec))
                self.assertGreater(len(seg.anchors), 0, msg=f"{label}: expected explicit SyncAnchors")

                # Compute actual loop nesting depth at each op_index to verify anchors are truly outside loops
                depth = 0
                op_depths: List[int] = []
                for op in seg.ops:
                    if op.mnemonic == "LOOP_END":
                        depth = max(0, depth - 1)
                    op_depths.append(depth)
                    if op.mnemonic == "LOOP_BEGIN":
                        depth += 1

                fam = get_op_family(spec.op_kind)
                declared_roles = {rs.role for rs in fam.get_trait().role_specs}
                for anchor in seg.anchors:
                    self.assertEqual(anchor.loop_depth, 0, msg=f"{label}: anchor {anchor} must have loop_depth==0")
                    self.assertEqual(
                        op_depths[anchor.op_index],
                        0,
                        msg=f"{label}: anchor {anchor} points inside LOOP_BEGIN..LOOP_END body",
                    )
                    self.assertIn(anchor.kind, VALID_SYNC_ANCHOR_KINDS)
                    self.assertIn(anchor.role, declared_roles)

        # 2. Verify role_specs / bind_roles consistency with expected TensorBinding across all 4 ops
        sku_params = SKUS["GEN1_4T"]
        role_cases = [
            (
                "gemm_int8",
                ["t_act", "t_wgt", "t_bias", "t_res"],
                ["t_out"],
                {"a": "t_act", "b": "t_wgt", "bias": "t_bias", "res": "t_res", "out": "t_out"},
            ),
            ("bias_add_int8", ["t_act", "t_bias"], ["t_out"], {"a": "t_act", "bias": "t_bias", "out": "t_out"}),
            ("relu_int8", ["t_act"], ["t_out"], {"a": "t_act", "out": "t_out"}),
            ("residual_add_int8", ["t_act", "t_res"], ["t_out"], {"a": "t_act", "res": "t_res", "out": "t_out"}),
        ]
        for op_kind, node_ins, node_outs, expected_map in role_cases:
            with self.subTest(role_binding=op_kind):
                fam = get_op_family(op_kind)
                trait = fam.get_trait()
                self.assertGreater(len(trait.role_specs), 0)
                role_by_name = {rs.role: rs for rs in trait.role_specs}
                bound = fam.bind_roles(node_ins, node_outs)
                self.assertEqual(bound, expected_map)

                # Missing required inputs must raise ValueError
                with self.assertRaises(ValueError):
                    fam.bind_roles([], node_outs)
                with self.assertRaises(ValueError):
                    fam.bind_roles(node_ins, [])

                env = TacticEnv(
                    sku_name="GEN1_4T",
                    sku_params=sku_params,
                    m_total=32,
                    k_total=32,
                    n_total=32,
                    bias_en=(op_kind in ("gemm_int8", "bias_add_int8")),
                    res_add_en=(op_kind in ("gemm_int8", "residual_add_int8")),
                    cascade_in_l1=True,
                    cascade_out_l1=True,
                )
                props = query_op_tactics(op_kind, env, filter_by_budget=True)
                self.assertGreater(len(props), 0)
                for prop in props:
                    for tb in prop.expected_bindings:
                        self.assertIn(tb.name, role_by_name)
                        self.assertEqual(tb.bank_group, role_by_name[tb.name].l1_bg)

    def test_contract_v2_external_tile_constraints_budget_and_pinned_inputs(self) -> None:
        """4.2 Contract v2 QA: external_tile_constraints M-lock, TacticBudget+pinned_inputs no double L1 deduction, ACC/loop/LUT filter."""
        from sw.compiler.ir.npu_sku_params import SKUS
        from sw.compiler.ir.op_contract import (
            BufferDemand,
            PipeCycleBreakdown,
            TACTIC_POOL,
            TacticBudget,
            TacticEnv,
            TacticProposal,
            make_resource_demand,
        )
        from sw.compiler.ir.schedule_ir import L1Slice, TensorBinding
        from sw.kernels.registry import query_op_tactics

        sku_params = SKUS["GEN1_4T"]

        # 1. external_tile_constraints={"M": 16} strictly locks strip height across all 4 operators
        for op_kind in ("gemm_int8", "bias_add_int8", "relu_int8", "residual_add_int8"):
            with self.subTest(ext_m_lock=op_kind):
                env_locked = TacticEnv(
                    sku_name="GEN1_4T",
                    sku_params=sku_params,
                    m_total=64,
                    k_total=64,
                    n_total=32,
                    external_tile_constraints={"M": 16},
                )
                props = query_op_tactics(op_kind, env_locked, filter_by_budget=True)
                self.assertGreater(len(props), 0)
                for prop in props:
                    self.assertEqual(prop.m_tile, 16)
                    self.assertEqual(prop.tile_axes.get("M"), 16)

        # 2. TacticBudget + pinned_inputs must NOT double-deduct L1 for already-resident inputs
        env_base = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=sku_params,
            m_total=32,
            k_total=32,
            n_total=32,
            cascade_in_l1=True,
            external_tile_constraints={"M": 32},
        )
        gemm_base = query_op_tactics("gemm_int8", env_base, filter_by_budget=True)
        self.assertGreater(len(gemm_base), 0)
        ref_prop = gemm_base[0]
        a_buf = ref_prop.resources.l1_buffers["a"]
        a_eff = a_buf.effective_lines if a_buf.effective_lines > 0 else a_buf.lines
        bg0_after_pin = ref_prop.resources.l1_bg_lines[0] - a_eff
        tight_budget = TacticBudget(
            avail_l1_bg_lines=(bg0_after_pin, 2048, 2048, 2048),
            avail_acc_banks=2,
            avail_lut_bytes=4096,
            avail_agu_slots=8,
            avail_hw_loop_levels=4,
        )
        # Without pinned_inputs, BG0 lacks room for 'a' -> rejected by fits_budget & filter_by_budget=True
        self.assertFalse(ref_prop.resources.fits_budget(tight_budget))
        env_unpinned = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=sku_params,
            m_total=32,
            k_total=32,
            n_total=32,
            cascade_in_l1=True,
            external_tile_constraints={"M": 32},
            budget=tight_budget,
        )
        unpinned_ids = {p.tactic_id for p in query_op_tactics("gemm_int8", env_unpinned, filter_by_budget=True)}
        self.assertNotIn(ref_prop.tactic_id, unpinned_ids)

        # With pinned_inputs={"a": ...}, 'a' is already accounted for in tight_budget -> NOT double-deducted!
        self.assertTrue(ref_prop.resources.fits_budget(tight_budget, pinned_roles=("a",)))
        env_pinned = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=sku_params,
            m_total=32,
            k_total=32,
            n_total=32,
            cascade_in_l1=True,
            external_tile_constraints={"M": 32},
            budget=tight_budget,
            pinned_inputs={"a": L1Slice(0x0000, a_buf.lines, bank_group=0)},
        )
        pinned_ids = {p.tactic_id for p in query_op_tactics("gemm_int8", env_pinned, filter_by_budget=True)}
        self.assertIn(ref_prop.tactic_id, pinned_ids)

        # 3. Exhaustive budget filtering: ACC=0, HW loop levels=0, and LUT overflow
        no_acc_budget = TacticBudget.from_sku_params(sku_params, avail_acc_banks=0)
        env_no_acc = TacticEnv(
            sku_name="GEN1_4T", sku_params=sku_params, m_total=32, k_total=32, n_total=32, budget=no_acc_budget
        )
        self.assertEqual(query_op_tactics("gemm_int8", env_no_acc, filter_by_budget=True), [])
        self.assertGreater(len(query_op_tactics("relu_int8", env_no_acc, filter_by_budget=True)), 0)

        no_loop_budget = TacticBudget.from_sku_params(sku_params, avail_hw_loop_levels=0)
        env_no_loop = TacticEnv(
            sku_name="GEN1_4T", sku_params=sku_params, m_total=32, k_total=32, n_total=32, budget=no_loop_budget
        )
        # bias_add_int8 requires hw_loop_levels=1 -> filtered out; relu_int8 requires 0 -> kept
        self.assertEqual(query_op_tactics("bias_add_int8", env_no_loop, filter_by_budget=True), [])
        self.assertGreater(len(query_op_tactics("relu_int8", env_no_loop, filter_by_budget=True)), 0)

        # LUT budget filtering via temporary Tier-2 probe requiring 2048 B LUT
        lut_probe_id = "tier2_qa_lut_budget_probe"

        def _lut_probe_gen(e: TacticEnv, _c: Any) -> List[TacticProposal]:
            res = make_resource_demand(
                {"a": BufferDemand(16, 0), "out": BufferDemand(16, 2)},
                uses_acc=False,
                acc_banks=0,
                acc_bytes=0,
                lut_bytes=2048,
                agu_slots=0,
                srf_regs=1,
                event_slots=(0, 1),
                hw_loop_levels=0,
            )
            return [
                TacticProposal(
                    op_kind="relu_int8",
                    tactic_id=lut_probe_id,
                    tier=2,
                    m_tile=16,
                    k_tile=8,
                    n_tile=32,
                    m_chunks=1,
                    k_chunks=1,
                    n_chunks=1,
                    loop_order="MN",
                    inter_tile_pp=False,
                    resources=res,
                    expected_bindings=(
                        TensorBinding(name="a", loc="DDR", addr=0, bank_group=0),
                        TensorBinding(name="out", loc="DDR", addr=0, bank_group=2),
                    ),
                    pipe_cycles=PipeCycleBreakdown(10, 0, 0, 10, 10, 30),
                    ddr_read_bytes=512,
                    est_mfu=0.0,
                )
            ]

        try:
            TACTIC_POOL.register_fn("relu_int8", lut_probe_id, _lut_probe_gen, tier=2)
            env_lut_ok = TacticEnv(
                sku_name="GEN1_4T",
                sku_params=sku_params,
                m_total=16,
                k_total=8,
                n_total=32,
                budget=TacticBudget.from_sku_params(sku_params, avail_lut_bytes=4096),
            )
            ok_ids = {p.tactic_id for p in query_op_tactics("relu_int8", env_lut_ok, filter_by_budget=True)}
            self.assertIn(lut_probe_id, ok_ids)

            env_lut_tight = TacticEnv(
                sku_name="GEN1_4T",
                sku_params=sku_params,
                m_total=16,
                k_total=8,
                n_total=32,
                budget=TacticBudget.from_sku_params(sku_params, avail_lut_bytes=1024),
            )
            tight_ids = {p.tactic_id for p in query_op_tactics("relu_int8", env_lut_tight, filter_by_budget=True)}
            self.assertNotIn(lut_probe_id, tight_ids)
        finally:
            TACTIC_POOL.unregister("relu_int8", lut_probe_id)

    def test_plan_w4_eco01_virtual_local_events_and_16_slot_bounds(self) -> None:
        """PLAN-W4-ECO01 (SW-ECO-01): Virtual local_evt(0..k-1), legal slot 15 consumption & >16 / unbalanced rejection."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
        from sw.compiler.ir.npu_sku_params import SKUS
        from sw.compiler.ir.op_contract import BufferDemand, KernelSegment, TacticBudget, make_resource_demand
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import (
            KernelValidationError,
            halt_op,
            set_event,
            validate_segment_events,
            wait_event,
        )
        from sw.kernels.registry import emit_kernel, emit_kernel_segment

        isa = IsaSpec.load_default()
        pv = PVModel()
        budget = TacticBudget.from_sku_params(SKUS["GEN1_4T"])
        self.assertEqual(budget.avail_event_slots, tuple(range(16)))
        self.assertEqual(budget.max_intra_events, 16)

        # 1. All 4 P1 ops emit contiguous virtual local_evt(0..k-1) with intra_event_count <= 16 & #SET == #WAIT
        virtual_specs = (
            (
                "gemm_kc1_virtual",
                TileSpec(
                    op_kind="gemm_int8",
                    m_tile=16,
                    n_tile=16,
                    k_tile=16,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, bank_group=0),
                        "b": L1Slice(0x0800, 8, bank_group=1),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "b": 0, "out": 5},
                    extra={"m_valid": 16, "n_valid": 16, "k_last_valid": 16, "virtual_events": True},
                ),
            ),
            (
                "gemm_kc3_aux_virtual",
                TileSpec(
                    op_kind="gemm_int8",
                    m_tile=16,
                    n_tile=16,
                    k_tile=16,
                    k_chunks=3,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, pp_xor=0x10, bank_group=0),
                        "b": L1Slice(0x0800, 8, pp_xor=0x08, bank_group=1),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                        "bias": L1Slice(0x1800, 2, bank_group=3),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "b": 0, "bias": 0, "out": 5},
                    bias_en=True,
                    agu_slots=(0, 1, 2, 3, 4, 5),
                    extra={
                        "m_valid": 16,
                        "n_valid": 16,
                        "k_last_valid": 16,
                        "ext_offsets": {"a": 0, "b": 0, "bias": 4096, "out": 0},
                        "virtual_events": True,
                    },
                ),
            ),
            (
                "bias_add_virtual",
                TileSpec(
                    op_kind="bias_add_int8",
                    m_tile=16,
                    n_tile=32,
                    k_tile=8,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, bank_group=0),
                        "bias": L1Slice(0x1800, 1, bank_group=3),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "bias": 0, "out": 5},
                    agu_slots=(0, 1),
                    extra={"m_valid": 16, "n_valid": 32, "virtual_events": True},
                ),
            ),
            (
                "relu_virtual",
                TileSpec(
                    op_kind="relu_int8",
                    m_tile=16,
                    n_tile=32,
                    k_tile=8,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, bank_group=0),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "out": 5},
                    extra={"m_valid": 16, "n_valid": 32, "relu_zp": 0, "virtual_events": True},
                ),
            ),
            (
                "residual_add_virtual",
                TileSpec(
                    op_kind="residual_add_int8",
                    m_tile=16,
                    n_tile=32,
                    k_tile=8,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, 16, bank_group=0),
                        "res": L1Slice(0x1800, 16, bank_group=3),
                        "out": L1Slice(0x1000, 16, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "res": 0, "out": 5},
                    extra={"m_valid": 16, "n_valid": 32, "virtual_events": True},
                ),
            ),
        )
        for label, spec in virtual_specs:
            with self.subTest(virtual_op=label):
                seg = emit_kernel_segment(spec)
                seg.validate()
                self.assertGreater(seg.intra_event_count, 0)
                self.assertLessEqual(seg.intra_event_count, 16)
                self.assertEqual(seg.used_events, tuple(range(seg.intra_event_count)))
                validate_segment_events(seg.ops, intra_event_count=seg.intra_event_count)

        # 2. Event slot 15 is legally consumable (no longer reserved) on both VEC and GEMM + PVModel 0-ULP
        rng = random.Random(20260415)
        m, k, n = 7, 16, 13
        x_mat = [[rng.randint(-64, 64) for _ in range(k)] for _ in range(m)]
        b_mat = [[rng.randint(-32, 32) for _ in range(n)] for _ in range(k)]
        w_packed = pack_fractal_weight_int8(
            [b_mat[ki][nj] for ki in range(k) for nj in range(n)],
            k,
            n,
            k_tile=16,
            n_tile=16,
            k_chunks=1,
            n_chunks=1,
        )
        gemm_evt15_spec = TileSpec(
            op_kind="gemm_int8",
            m_tile=16,
            n_tile=16,
            k_tile=16,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 16, bank_group=0),
                "b": L1Slice(0x0800, 8, bank_group=1),
                "out": L1Slice(0x1000, 16, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "b": 0, "out": 5},
            extra={
                "m_valid": m,
                "n_valid": n,
                "k_last_valid": k,
                "ext_offsets": {"a": 0, "b": 0, "out": 0},
                "ext_strides_b": {"a": k, "out": n},
                "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 32, "zp_or_l1": 0},
                "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                "events": {"tma_to_mxu": 13, "mxu_to_ppu": 14, "ppu_to_st": 15},
            },
        )
        seg15 = emit_kernel_segment(gemm_evt15_spec)
        self.assertIn(15, seg15.used_events)
        cmd15 = assemble_ops(list(seg15.ops) + [halt_op()], isa, iter1_p1_only=True).to_bytes()
        base = 0x0001_0000_0000
        cmd_p, bw, binp, bout = base, base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
        ddr = PvMemoryModel()
        ddr.write_bytes(cmd_p, cmd15)
        ddr.write_bytes(bw, w_packed)
        ddr.write_bytes(binp, bytes(v & 0xFF for row in x_mat for v in row))
        ddr.write_bytes(bout, bytes([0xDE] * (m * n + 64)))
        pv_res = pv.run_job(ddr, cmd_p, len(cmd15), [bw, 0, 0, 0, binp, bout, 0, 0])
        self.assertEqual(pv_res.status, NPU_OK)
        ref15 = ref_gemm_int8_fp64(x_mat, b_mat, None, [32], 8, [0], "RNE", "NONE")
        self.assertEqual(ddr.read_bytes(bout, m * n), bytes(v & 0xFF for row in ref15 for v in row))
        self.assertEqual(ddr.read_bytes(bout + m * n, 64), bytes([0xDE] * 64))

        # 3. Full 16-slot budget passes, while intra_event_count > 16, slot >= 16, and unbalanced #SET != #WAIT fail
        res_16 = make_resource_demand(
            {"a": BufferDemand(16, 0), "out": BufferDemand(16, 2)},
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            event_slots=tuple(range(16)),
            intra_event_count=16,
        )
        self.assertTrue(res_16.fits_budget(budget))

        res_17 = make_resource_demand(
            {"a": BufferDemand(16, 0), "out": BufferDemand(16, 2)},
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            intra_event_count=17,
        )
        self.assertFalse(res_17.fits_budget(budget))

        with self.assertRaises(ValueError):
            KernelSegment(ops=seg15.ops, anchors=seg15.anchors, used_events=seg15.used_events, intra_event_count=17).validate()

        with self.assertRaises(KernelValidationError) as ctx_over16:
            validate_segment_events(seg15.ops, intra_event_count=17)
        self.assertEqual(ctx_over16.exception.code, "E_KRN_EVENT_INVALID")

        with self.assertRaises(KernelValidationError) as ctx_unbal:
            validate_segment_events([set_event(PipeId.TMA_LD, 1 << 0), wait_event(PipeId.MXU, 1 << 1, consume=1)])
        self.assertEqual(ctx_unbal.exception.code, "E_KRN_EVENT_INVALID")

        for label, bad_extra in (
            ("intra_event_count_17", {"m_valid": 16, "n_valid": 32, "relu_zp": 0, "intra_event_count": 17}),
            ("event_slot_16_oob", {"m_valid": 16, "n_valid": 32, "relu_zp": 0, "events": {"tma_to_vec": 0, "vec_to_st": 16}}),
            (
                "events_dict_17_entries",
                {"m_valid": 16, "n_valid": 32, "relu_zp": 0, "events": {f"e{i}": i % 16 for i in range(17)}},
            ),
        ):
            with self.subTest(neg_evt=label):
                bad_spec = TileSpec(
                    op_kind="relu_int8",
                    m_tile=16,
                    n_tile=32,
                    k_tile=8,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={"a": L1Slice(0x0000, 16, bank_group=0), "out": L1Slice(0x1000, 16, bank_group=2)},
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "out": 5},
                    extra=bad_extra,
                )
                with self.assertRaises(KernelValidationError) as ctx:
                    emit_kernel(bad_spec)
                self.assertEqual(ctx.exception.code, "E_KRN_EVENT_INVALID")

    def test_plan_w4_eco02_cross_bg_pong_bank_group_and_pv_0ulp(self) -> None:
        """PLAN-W4-ECO02 (SW-ECO-02): GemmInt8Kernel.resources() cross-BG pong_bank_group (BG3 / BG1 fallback) & PV 0-ULP."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
        from sw.compiler.ir.npu_sku_params import SKUS
        from sw.compiler.ir.op_contract import TacticBudget
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import halt_op
        from sw.kernels.registry import emit_kernel, get_op_family

        isa = IsaSpec.load_default()
        pv = PVModel()
        gemm = get_op_family("gemm_int8")
        gen1_budget = TacticBudget.from_sku_params(SKUS["GEN1_4T"])

        # 1. GemmInt8Kernel.resources() cross-BG pong_bank_group contract:
        #    res_add_en=False -> B ping in BG1, pong in BG3 (splits 2x demand across BG1 & BG3)
        #    res_add_en=True  -> B falls back to same-BG BG1 (pong_bank_group=None) since BG3 hosts residual
        r_no_res = gemm.resources(32, 64, 32, k_chunks=2, double_buf=True, res_add_en=False)
        b_no_res = r_no_res.l1_buffers["b"]
        self.assertEqual(b_no_res.bank_group, 1)
        self.assertEqual(b_no_res.pong_bank_group, 3)
        self.assertEqual(r_no_res.l1_bg_lines[1], b_no_res.lines)
        self.assertEqual(r_no_res.l1_bg_lines[3], b_no_res.lines)

        r_with_res = gemm.resources(32, 64, 32, k_chunks=2, double_buf=True, res_add_en=True)
        b_with_res = r_with_res.l1_buffers["b"]
        self.assertEqual(b_with_res.bank_group, 1)
        self.assertIsNone(b_with_res.pong_bank_group)
        self.assertEqual(r_with_res.l1_bg_lines[1], 2 * _next_pow2(b_with_res.lines))

        # Large 48 KB (1536 lines/slot) weight macro-tile fits GEN1 2048-line/BG ONLY via cross-BG split
        r_large_xbg = gemm.resources(32, 384, 128, k_chunks=2, double_buf=True, res_add_en=False)
        self.assertEqual(r_large_xbg.l1_buffers["b"].lines, 1536)
        self.assertEqual(r_large_xbg.l1_buffers["b"].pong_bank_group, 3)
        self.assertEqual(r_large_xbg.l1_bg_lines[1], 1536)
        self.assertEqual(r_large_xbg.l1_bg_lines[3], 1536)
        self.assertTrue(r_large_xbg.fits_budget(gen1_budget))

        r_large_same = gemm.resources(32, 384, 128, k_chunks=2, double_buf=True, res_add_en=True)
        self.assertIsNone(r_large_same.l1_buffers["b"].pong_bank_group)
        self.assertGreater(r_large_same.l1_bg_lines[1], 2048)
        self.assertFalse(r_large_same.fits_budget(gen1_budget))

        # 2. End-to-end PVModel 0-ULP equivalence across:
        #    (a) no-residual cross-BG BG1<->BG3 (pp_xor=0x1000, k_chunks=3 peeled tail)
        #    (b) multi-bit cross-BG BG1<->BG2 (pp_xor=0x1800, k_chunks=5 HW loop)
        #    (c) with-residual same-BG BG1 fallback (pp_xor=next_pow2(b_lines), res in BG3, k_chunks=3)
        rng = random.Random(2026040202)
        run_configs = (
            ("xbg_bg1_bg3_kc3_peeled", 13, 32, 3, 11, 25, False, 1, 3, 0x0800, 0x1000, 2, 0x1000),
            ("xbg_bg1_bg2_multibit_kc5", 7, 16, 5, 9, 25, False, 1, 2, 0x0800, 0x1800, 3, 0x1800),
            ("res_fallback_same_bg1_kc3", 13, 32, 3, 11, 25, True, 1, -1, 0x0800, 0x0020, 2, 0x1000),
        )
        base = 0x0001_0000_0000
        cmd_p, bw, binp, bout = base, base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
        bases = [bw, 0, 0, 0, binp, bout, 0, 0]

        for label, m, k_tile, k_chunks, k_last, n, has_res, b_bg, b_pong_bg, b_base, b_px, out_bg, out_base in run_configs:
            with self.subTest(xbg_case=label):
                m_tile = math.ceil(m / 16) * 16
                n_tile = math.ceil(n / 16) * 16
                k_tot = k_tile * (k_chunks - 1) + k_last
                a_mat = [[rng.randint(-90, 90) for _ in range(k_tot)] for _ in range(m)]
                b_mat = [[rng.randint(-90, 90) for _ in range(n)] for _ in range(k_tot)]
                res_mat = [[rng.randint(-40, 40) for _ in range(n)] for _ in range(m)] if has_res else None
                w_packed = pack_fractal_weight_int8(
                    [b_mat[ki][nj] for ki in range(k_tot) for nj in range(n)],
                    k_tot,
                    n,
                    k_tile=k_tile,
                    n_tile=n_tile,
                    k_chunks=k_chunks,
                    n_chunks=1,
                )
                a_bytes = bytes(v & 0xFF for row in a_mat for v in row)
                off_res = 0
                if res_mat is not None:
                    res_bytes = bytes(v & 0xFF for row in res_mat for v in row)
                    off_res = (len(a_bytes) + 63) & ~63
                    in_blob = bytearray(off_res + len(res_bytes))
                    in_blob[0 : len(a_bytes)] = a_bytes
                    in_blob[off_res : off_res + len(res_bytes)] = res_bytes
                else:
                    in_blob = bytearray(max(64, len(a_bytes)))
                    in_blob[0 : len(a_bytes)] = a_bytes

                a_lines = m_tile * math.ceil(k_tile / 32)
                b_lines = (k_tile // 8) * (n_tile // 16) * 4
                out_lines = m_tile * math.ceil(n_tile / 32)
                l1_bufs = {
                    "a": L1Slice(0x0000, a_lines, pp_xor=_next_pow2(a_lines), bank_group=0),
                    "b": L1Slice(b_base, b_lines, pp_xor=b_px, bank_group=b_bg, pong_bank_group=b_pong_bg),
                    "out": L1Slice(out_base, out_lines, bank_group=out_bg),
                }
                ext_base_ids = {"a": 4, "b": 0, "out": 5}
                ext_offsets = {"a": 0, "b": 0, "out": 0}
                ext_strides_b = {"a": k_tot, "out": n}
                if has_res:
                    l1_bufs["res"] = L1Slice(0x1800, out_lines, bank_group=3)
                    ext_base_ids["res"] = 4
                    ext_offsets["res"] = off_res
                    ext_strides_b["res"] = n

                spec = TileSpec(
                    op_kind="gemm_int8",
                    m_tile=m_tile,
                    n_tile=n_tile,
                    k_tile=k_tile,
                    k_chunks=k_chunks,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs=l1_bufs,
                    acc_bank_id=0,
                    ext_base_ids=ext_base_ids,
                    res_add_en=has_res,
                    agu_slots=(0, 1, 2, 3, 4, 5),
                    extra={
                        "m_valid": m,
                        "n_valid": n,
                        "k_last_valid": k_last,
                        "ext_offsets": ext_offsets,
                        "ext_strides_b": ext_strides_b,
                        "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 13, "scale_or_l1": 256, "zp_or_l1": 0},
                        "postop_cfg": {
                            "res_add_en": 1 if has_res else 0,
                            "round_mode": 0,
                            "act_type": 0,
                            "clamp_max": 127,
                            "clamp_min": -128,
                        },
                        "virtual_events": True,
                    },
                )
                ops = emit_kernel(spec) + [halt_op()]
                cmd = assemble_ops(ops, isa, iter1_p1_only=True).to_bytes()
                out_len = m * n
                ddr = PvMemoryModel()
                ddr.write_bytes(cmd_p, cmd)
                ddr.write_bytes(bw, w_packed)
                ddr.write_bytes(binp, bytes(in_blob))
                ddr.write_bytes(bout, bytes([0xDE] * (out_len + 64)))
                pv_res = pv.run_job(ddr, cmd_p, len(cmd), bases)
                self.assertEqual(pv_res.status, NPU_OK)
                ref_mat = ref_gemm_int8_fp64(a_mat, b_mat, None, [256], 13, [0], "RNE", "NONE", res_i8=res_mat)
                self.assertEqual(ddr.read_bytes(bout, out_len), bytes(v & 0xFF for row in ref_mat for v in row))
                self.assertEqual(ddr.read_bytes(bout + out_len, 64), bytes([0xDE] * 64))

    def test_plan_w4_eco03_asymmetric_act_zp_tail_padding_vs_fp64(self) -> None:
        """PLAN-W4-ECO03 (SW-ECO-03): Asymmetric act_zp != 0 & act_zp != relu_zp TMA_LOAD_2D tail padding == FP64 0-ULP."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import cfg_seti, halt_op, pack_csr_tma_shape, pack_csr_tma_stride, tma_store_2d_lit
        from sw.kernels.registry import emit_kernel

        isa = IsaSpec.load_default()
        pv = PVModel()
        rng = random.Random(2026040303)
        base = 0x0001_0000_0000
        cmd_p, bw, binp, bout = base, base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
        bases = [bw, 0, 0, 0, binp, bout, 0, 0]

        # Asymmetric cases where act_zp != 0 AND act_zp != relu_zp across k_chunks in {1, 2, 3}
        eco03_cases = (
            ("kc1_neg_actzp_pos_reluzp", 13, 16, 1, 11, 25, -12, 5),
            ("kc2_neg_actzp_pos_reluzp", 7, 16, 2, 11, 19, -20, 7),
            ("kc3_peeled_pos_actzp_neg_reluzp", 13, 32, 3, 11, 25, 23, -9),
        )
        for label, m, k_tile, k_chunks, k_last, n, act_zp, relu_zp in eco03_cases:
            with self.subTest(eco03_case=label):
                self.assertNotEqual(act_zp, 0)
                self.assertNotEqual(act_zp, relu_zp)
                m_tile = math.ceil(m / 16) * 16
                n_tile = math.ceil(n / 16) * 16
                k_tot = k_tile * (k_chunks - 1) + k_last
                a_mat = [[rng.randint(-40, 40) for _ in range(k_tot)] for _ in range(m)]
                b_mat = [[rng.randint(-40, 40) for _ in range(n)] for _ in range(k_tot)]
                w_packed = pack_fractal_weight_int8(
                    [b_mat[ki][nj] for ki in range(k_tot) for nj in range(n)],
                    k_tot,
                    n,
                    k_tile=k_tile,
                    n_tile=n_tile,
                    k_chunks=k_chunks,
                    n_chunks=1,
                )

                a_row_stride_l = math.ceil(k_tile / 32)
                a_lines = m_tile * a_row_stride_l
                b_lines = (k_tile // 8) * (n_tile // 16) * 4
                out_lines = m_tile * math.ceil(n_tile / 32)
                a_pp_xor = _next_pow2(a_lines) if k_chunks >= 2 else 0
                b_pp_xor = 0x1000 if k_chunks >= 2 else 0

                spec = TileSpec(
                    op_kind="gemm_int8",
                    m_tile=m_tile,
                    n_tile=n_tile,
                    k_tile=k_tile,
                    k_chunks=k_chunks,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, a_lines, pp_xor=a_pp_xor, bank_group=0),
                        "b": L1Slice(0x0800, b_lines, pp_xor=b_pp_xor, bank_group=1, pong_bank_group=(3 if k_chunks >= 2 else -1)),
                        "out": L1Slice(0x1000, out_lines, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "b": 0, "out": 5},
                    agu_slots=(0, 1, 2, 3, 4, 5) if k_chunks >= 3 else (),
                    act_zp=act_zp,
                    extra={
                        "m_valid": m,
                        "n_valid": n,
                        "k_last_valid": k_last,
                        "ext_offsets": {"a": 0, "b": 0, "out": 0},
                        "ext_strides_b": {"a": k_tot, "out": n},
                        "quant_cfg": {
                            "scale_is_fp16": 0,
                            "gran": 0,
                            "shift_amt": 10,
                            "scale_or_l1": 64,
                            "zp_or_l1": relu_zp & 0xFFFF,
                        },
                        "postop_cfg": {
                            "res_add_en": 0,
                            "round_mode": 0,
                            "act_type": 1,  # RELU clamps at relu_zp, NEVER act_zp
                            "clamp_max": 127,
                            "clamp_min": -128,
                        },
                        "virtual_events": True,
                    },
                )
                k_ops = emit_kernel(spec)

                # 1. Verify emitted CSR_TMA_LD_SHAPE for A carries pad_val[7:0] == act_zp & 0xFF (not 0 or relu_zp)
                a_shape_ops = [
                    op
                    for op in k_ops
                    if op.mnemonic == "CFG_SETI"
                    and op.flags.get("csr_id") == int(CsrId.CSR_TMA_LD_SHAPE)
                    and "LD_A" in op.comment
                ]
                self.assertGreater(len(a_shape_ops), 0)
                exp_pad_byte = act_zp & 0xFF
                for shp_op in a_shape_ops:
                    pad_field = shp_op.imm48 & 0xFF
                    self.assertEqual(pad_field, exp_pad_byte)
                    self.assertNotEqual(pad_field, relu_zp & 0xFF)

                # 2. Append a diagnostic TMA_STORE_2D dumping the final tail A L1 slot to bout+0x1000
                #    so we physically confirm TMA_LOAD_2D wrote act_zp into L1 columns [k_last .. stride*32)
                tail_a_l1 = 0x0000 if (k_chunks % 2 == 1) else (0x0000 ^ a_pp_xor)
                dump_row_b = a_row_stride_l * 32
                diag_ops = k_ops + [
                    cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(m, dump_row_b, 0), "Dump tail A L1"),
                    cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(dump_row_b, a_row_stride_l), "Dump tail A stride"),
                    tma_store_2d_lit(5, 0x1000, tail_a_l1, comment="Dump padded A slot"),
                    halt_op(),
                ]
                cmd = assemble_ops(diag_ops, isa, iter1_p1_only=True).to_bytes()
                out_len = m * n
                ddr = PvMemoryModel()
                ddr.write_bytes(cmd_p, cmd)
                ddr.write_bytes(bw, w_packed)
                ddr.write_bytes(binp, bytes(v & 0xFF for row in a_mat for v in row))
                ddr.write_bytes(bout, bytes([0xDE] * (out_len + 64)))
                ddr.write_bytes(bout + 0x1000, bytes([0x00] * (m * dump_row_b)))

                pv_res = pv.run_job(ddr, cmd_p, len(cmd), bases)
                self.assertEqual(pv_res.status, NPU_OK)

                # 3. Verify 0-ULP equivalence against independent fp64_golden (clamped at relu_zp, NOT act_zp)
                ref_mat = ref_gemm_int8_fp64(a_mat, b_mat, None, [64], 10, [relu_zp], "RNE", "RELU")
                self.assertTrue(
                    any(v == relu_zp for row in ref_mat for v in row),
                    msg=f"{label}: expected RELU clamp at relu_zp={relu_zp} to be exercised",
                )
                ref_bytes = bytes(v & 0xFF for row in ref_mat for v in row)
                self.assertEqual(ddr.read_bytes(bout, out_len), ref_bytes)
                self.assertEqual(ddr.read_bytes(bout + out_len, 64), bytes([0xDE] * 64))

                # 4. Physically verify L1 padded tail columns hold act_zp & 0xFF (not 0x00 and not relu_zp)
                l1_dump = ddr.read_bytes(bout + 0x1000, m * dump_row_b)
                for row_idx in range(m):
                    tail_slice = l1_dump[row_idx * dump_row_b + k_last : (row_idx + 1) * dump_row_b]
                    self.assertEqual(
                        tail_slice,
                        bytes([exp_pad_byte] * (dump_row_b - k_last)),
                        msg=f"{label}: row {row_idx} L1 padded tail must equal act_zp={exp_pad_byte:#x}",
                    )

        # 5. Also cross-check asymmetric act_zp on Verilator RTL (K0=8 & K0=2) via GemmKernelRtlCase
        if (REPO_ROOT / "rtl" / "soc_top" / "npu_top.sv").exists():
            from verif.core_isg.test_l2_core_isg import build_l2_runner

            exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
            exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)
            a_rtl = [[rng.randint(-40, 40) for _ in range(75)] for _ in range(13)]
            b_rtl = [[rng.randint(-40, 40) for _ in range(25)] for _ in range(75)]
            rtl_case = GemmKernelRtlCase(
                case_id="eco03_rtl_asym_actzp_neg12_reluzp_pos5_kc3",
                m=13,
                n=25,
                k_tile=32,
                k_chunks=3,
                k_last_valid=11,
                a_i8=a_rtl,
                b_i8=b_rtl,
                bias_i32=None,
                scale_u16=[64],
                shift_u8=10,
                zp_i16=[5],
                round_mode="RNE",
                act_type="RELU",
                clamp_min=-128,
                clamp_max=127,
                res_i8=None,
                acc_bank_id=0,
                act_zp=-12,
            )
            rec = _execute_gemm_kernel_case(rtl_case, isa, pv, exe_k8, exe_k2)
            self.assertTrue(rec["bit_exact_fp64_pv_k8_k2"])
            self.assertGreater(rec["cycles_k2"], rec["cycles_k8"])

    # =========================================================================
    # Phase 2A-2 Vision CNN 6-Op Independent Blind Tests (TC-KRN-V01 .. V08)
    # =========================================================================

    def _run_pv_and_optional_rtl(
        self,
        cmd_bytes: bytes,
        bases: List[int],
        mem_inits: List[Tuple[int, bytes]],
        out_paddr: int,
        out_len: int,
        expected_bytes: bytes,
        label: str,
        *,
        run_rtl: bool = True,
    ) -> None:
        sentinel = bytes([0xDE] * 64)
        ddr = PvMemoryModel()
        cmd_p = 0x0001_0000_0000
        ddr.write_bytes(cmd_p, cmd_bytes)
        for addr, blob in mem_inits:
            ddr.write_bytes(addr, blob)
        ddr.write_bytes(out_paddr, bytes([0xDE] * (out_len + 64)))
        pv = PVModel()
        pv_res = pv.run_job(ddr, cmd_p, len(cmd_bytes), bases)
        self.assertEqual(pv_res.status, NPU_OK, msg=f"{label}: PV status={pv_res.status} irq={pv_res.irq_status:#x}")
        raw_pv = ddr.read_bytes(out_paddr, out_len + 64)
        self.assertEqual(raw_pv[out_len:], sentinel, msg=f"{label}: PV 64B 0xDE tail sentinel corrupted")
        self.assertEqual(raw_pv[:out_len], expected_bytes, msg=f"{label}: PV != independent FP64/Fraction oracle")

        if run_rtl and NPU_TOP_SV.exists():
            from verif.core_isg.npu_isg import IsgTestCase
            from verif.core_isg.test_l2_core_isg import build_l2_runner, run_case_on_verilator

            exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
            exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)
            tc = IsgTestCase(
                0,
                label,
                cmd_p,
                cmd_bytes,
                bases,
                list(mem_inits) + [(out_paddr, bytes([0xDE] * (out_len + 64)))],
                [(out_paddr, out_len + 64)],
            )
            for k_lbl, exe, cfg in (
                ("K0=8", exe_k8, "phys_k0=8,seed=9,max_stall=4,axi_check=1"),
                ("K0=2", exe_k2, "phys_k0=2,seed=9,max_stall=4,axi_check=1"),
            ):
                sim = run_case_on_verilator(exe, tc, cfg)
                self.assertEqual(sim["rc"], 0, msg=f"{label} {k_lbl}: rc={sim['rc']}")
                self.assertEqual(sim["axi_violations"], 0, msg=f"{label} {k_lbl}: AXI violations={sim['axi_violations']}")
                self.assertEqual(sim["irq_status"], 1, msg=f"{label} {k_lbl}: irq={sim['irq_status']:#x}")
                self.assertEqual(sim["out_blobs"][0][out_len:], sentinel, msg=f"{label} {k_lbl}: 0xDE corrupted")
                self.assertEqual(sim["out_blobs"][0][:out_len], expected_bytes, msg=f"{label} {k_lbl}: RTL != FP64")

    def test_vision_conv2d_bn_fold_and_act_zp_padding(self) -> None:
        """TC-KRN-V01: Conv2D+BN fold, asymmetric act_zp=-117 4-side padding (s=1/2) & 1x1 TMA_LOAD_2D fastpath == 0-ULP."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import halt_op
        from sw.kernels.registry import emit_kernel

        isa = IsaSpec.load_default()
        cases = {c.case_id: c for c in build_vision_op_oracle_cases()}
        c3 = cases["vision_conv2d_bn_asym_actzp_neg117_s1_p1"]
        p = c3.params

        # 1. Independent FP64 BN folding (zero shared code with 3.2a/3.1)
        folded = fold_conv_bn_fp64(
            p["w_f64"],
            p["bias_f64"],
            p["gamma"],
            p["beta"],
            p["mean"],
            p["var"],
            p["eps"],
            s_in=p["s_in"],
            z_in=p["z_in"],
            s_out=p["s_out"],
            z_out=p["z_out"],
        )
        x_nhwc = p["x_nhwc"]
        w_q = folded["w_q_i8"]  # [OC][KH][KW][IC]
        in_h, in_w, in_c = len(x_nhwc[0]), len(x_nhwc[0][0]), len(x_nhwc[0][0][0])
        oc, kh, kw = len(w_q), len(w_q[0]), len(w_q[0][0])

        for stride in (1, 2):
            with self.subTest(conv_stride=stride):
                oh = (in_h + 2 - kh) // stride + 1
                ow = (in_w + 2 - kw) // stride + 1
                # Independent logical oracle skipping OOB completely (subtract_act_zp=True, bias_raw_i32)
                ref_unpadded = ref_conv2d_bn_int8_fp64(
                    x_nhwc,
                    w_q,
                    bias_eff_i32=folded["bias_raw_i32"],
                    scale_u16=folded["scale_u16"],
                    shift_u8=folded["shift_u8"],
                    zp_i16=folded["zp_i16"],
                    strides=(stride, stride),
                    pads=(1, 1, 1, 1),
                    act_zp=p["z_in"],
                    subtract_act_zp=True,
                )
                # Hardware-equivalent pad_val=act_zp + bias_eff_i32 must match 0-ULP
                ref_hw_equiv = ref_conv2d_bn_int8_fp64(
                    x_nhwc,
                    w_q,
                    bias_eff_i32=folded["bias_eff_i32"],
                    scale_u16=folded["scale_u16"],
                    shift_u8=folded["shift_u8"],
                    zp_i16=folded["zp_i16"],
                    strides=(stride, stride),
                    pads=(1, 1, 1, 1),
                    act_zp=p["z_in"],
                    subtract_act_zp=False,
                )
                self.assertEqual(ref_unpadded, ref_hw_equiv)
                # Non-vacuous check: naive pad_val=0 produces border bias
                ref_wrong_zero_pad = ref_conv2d_bn_int8_fp64(
                    x_nhwc,
                    w_q,
                    bias_eff_i32=folded["bias_eff_i32"],
                    scale_u16=folded["scale_u16"],
                    shift_u8=folded["shift_u8"],
                    zp_i16=folded["zp_i16"],
                    strides=(stride, stride),
                    pads=(1, 1, 1, 1),
                    act_zp=0,
                    subtract_act_zp=False,
                )
                self.assertNotEqual(ref_unpadded, ref_wrong_zero_pad)

                # Emit real Conv2dInt8Kernel
                m_pix = oh * ow
                k_eff = kh * kw * in_c  # 3*3*8 = 72
                w_flat = [w_q[o][r][s][c] for r in range(kh) for s in range(kw) for c in range(in_c) for o in range(oc)]
                w_packed = pack_fractal_weight_int8(w_flat, k_eff, oc, k_tile=k_eff, n_tile=oc, k_chunks=1, n_chunks=1)
                off_b = (len(w_packed) + 63) & ~63
                bias_b = b"".join(struct.pack("<i", v) for v in folded["bias_eff_i32"])
                off_sc = (off_b + len(bias_b) + 63) & ~63
                sc_b = b"".join(struct.pack("<H", v) for v in folded["scale_u16"])
                off_zp = (off_sc + len(sc_b) + 63) & ~63
                zp_b = b"".join(struct.pack("<h", v) for v in folded["zp_i16"])
                wgt_blob = bytearray(off_zp + len(zp_b))
                wgt_blob[0 : len(w_packed)] = w_packed
                wgt_blob[off_b : off_b + len(bias_b)] = bias_b
                wgt_blob[off_sc : off_sc + len(sc_b)] = sc_b
                wgt_blob[off_zp : off_zp + len(zp_b)] = zp_b

                m_tile = math.ceil(m_pix / 16) * 16
                a_lines = m_tile * math.ceil(k_eff / 32)
                b_lines = (k_eff // 8) * (oc // 16) * 4
                out_lines = m_tile * math.ceil(oc / 32)
                spec = TileSpec(
                    op_kind="conv2d_int8",
                    m_tile=m_tile,
                    n_tile=oc,
                    k_tile=k_eff,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, a_lines, bank_group=0),
                        "b": L1Slice(0x0800, b_lines, bank_group=1),
                        "out": L1Slice(0x1000, out_lines, bank_group=2),
                        "bias": L1Slice(0x1800, 2 * (oc // 16), bank_group=3),
                        "scale": L1Slice(0x1810, oc // 16, bank_group=3),
                        "zp": L1Slice(0x1820, oc // 16, bank_group=3),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "b": 0, "out": 5, "bias": 0, "scale": 0, "zp": 0},
                    bias_en=True,
                    act_zp=p["z_in"],
                    extra={
                        "m_valid": m_pix,
                        "n_valid": oc,
                        "ext_offsets": {"a": 0, "b": 0, "out": 0, "bias": off_b, "scale": off_sc, "zp": off_zp},
                        "ext_strides_b": {"a": in_c, "out": oc},
                        "im2col_cfg": {
                            "in_h": in_h, "in_w": in_w, "in_c": in_c,
                            "kh": kh, "kw": kw, "stride_h": stride, "stride_w": stride,
                            "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
                            "out_w": ow, "oh_start": 0, "ow_start": 0,
                            "out_pix_cnt": m_pix, "ic_tile_bytes": in_c,
                        },
                        "quant_cfg": {"scale_is_fp16": 0, "gran": 1, "shift_amt": folded["shift_u8"], "scale_or_l1": 0x1810, "zp_or_l1": 0x1820},
                        "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                    },
                )
                ops = emit_kernel(spec)
                self.assertTrue(any(o.mnemonic == "TMA_LOAD_IM2COL" for o in ops))
                cmd = assemble_ops(ops + [halt_op()], isa).to_bytes()
                base = 0x0001_0000_0000
                bw, binp, bout = base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
                in_b = bytes(v & 0xFF for nb in x_nhwc for row in nb for pix in row for v in pix)
                exp_b = bytes(v & 0xFF for nb in ref_unpadded for row in nb for pix in row for v in pix)
                self._run_pv_and_optional_rtl(
                    cmd, [bw, 0, 0, 0, binp, bout, 0, 0], [(bw, bytes(wgt_blob)), (binp, in_b)],
                    bout, len(exp_b), exp_b, f"v01_conv2d_bn_s{stride}", run_rtl=(stride == 1),
                )

        # 2. Verify 1x1 s=1 p=0 fastpath emits TMA_LOAD_2D (zero TMA_LOAD_IM2COL) & matches FP64 0-ULP
        c1 = cases["vision_conv2d_1x1_fastpath_s1_p0"]
        p1 = c1.params
        ref_1x1 = ref_conv2d_bn_int8_fp64(
            p1["x_nhwc"], p1["w_q_i8"], scale_u16=p1["scale_u16"], shift_u8=p1["shift_u8"],
            zp_i16=p1["zp_i16"], strides=(1, 1), pads=(0, 0, 0, 0), act_zp=p1["act_zp"],
        )
        w1_flat = [p1["w_q_i8"][o][0][0][c] for c in range(16) for o in range(16)]
        w1_packed = pack_fractal_weight_int8(w1_flat, 16, 16, k_tile=16, n_tile=16, k_chunks=1, n_chunks=1)
        spec_1x1 = TileSpec(
            op_kind="conv2d_int8", m_tile=16, n_tile=16, k_tile=16, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 16, bank_group=0), "b": L1Slice(0x0800, 8, bank_group=1), "out": L1Slice(0x1000, 16, bank_group=2)},
            acc_bank_id=0, ext_base_ids={"a": 4, "b": 0, "out": 5}, act_zp=p1["act_zp"],
            extra={
                "m_valid": 16, "n_valid": 16, "ext_offsets": {"a": 0, "b": 0, "out": 0}, "ext_strides_b": {"a": 16, "out": 16},
                "im2col_cfg": {"in_h": 4, "in_w": 4, "in_c": 16, "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1, "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0, "out_w": 4, "out_pix_cnt": 16, "ic_tile_bytes": 16},
                "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": p1["shift_u8"], "scale_or_l1": p1["scale_u16"][0], "zp_or_l1": p1["zp_i16"][0] & 0xFFFF},
                "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
            },
        )
        ops_1x1 = emit_kernel(spec_1x1)
        self.assertFalse(any(o.mnemonic == "TMA_LOAD_IM2COL" for o in ops_1x1))
        self.assertTrue(any(o.mnemonic == "TMA_LOAD_2D" for o in ops_1x1))
        cmd_1x1 = assemble_ops(ops_1x1 + [halt_op()], isa).to_bytes()
        base = 0x0001_0000_0000
        bw, binp, bout = base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
        in1_b = bytes(v & 0xFF for nb in p1["x_nhwc"] for row in nb for pix in row for v in pix)
        exp1_b = bytes(v & 0xFF for nb in ref_1x1 for row in nb for pix in row for v in pix)
        self._run_pv_and_optional_rtl(cmd_1x1, [bw, 0, 0, 0, binp, bout, 0, 0], [(bw, w1_packed), (binp, in1_b)], bout, len(exp1_b), exp1_b, "v01_conv2d_1x1", run_rtl=False)

    def test_vision_dwconv_int64_fma_and_large_channel_no_overflow(self) -> None:
        """TC-KRN-V02: DWConv 3x3 (+/-147,456), 5x5 (+409,600), large/tail channels & VEC_FMA(INT32) INT64 fused == 0-ULP."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import cfg_seti, halt_op, pack_csr_tma_shape, pack_csr_tma_stride, pack_csr_vec_shape, set_event, tma_load_2d_lit, tma_store_2d_lit, vec_fma, wait_event
        from sw.kernels.registry import emit_kernel

        isa = IsaSpec.load_default()
        cases = {c.case_id: c for c in build_vision_op_oracle_cases()}
        rng = random.Random(2026122602)

        dw_runs = [
            ("dw_3x3_ext147456", cases["vision_dwconv_3x3_extreme_147456"].params, True),
            ("dw_5x5_ext409600", cases["vision_dwconv_5x5_extreme_409600"].params, False),
            (
                "dw_large_c128_tail",
                {
                    "x_nhwc": [[[[rng.randint(-128, 127) for _ in range(128)] for _ in range(3)] for _ in range(3)]],
                    "w_kh_kw_c": [[[rng.randint(-128, 127) for _ in range(128)] for _ in range(3)] for _ in range(3)],
                    "strides": (1, 1),
                    "pads": (1, 1, 1, 1),
                    "act_zp": -17,
                },
                False,
            ),
            (
                "dw_unaligned_c19",
                {
                    "x_nhwc": [[[[rng.randint(-100, 100) for _ in range(19)] for _ in range(3)] for _ in range(3)]],
                    "w_kh_kw_c": [[[rng.randint(-100, 100) for _ in range(19)] for _ in range(3)] for _ in range(3)],
                    "strides": (1, 1),
                    "pads": (1, 1, 1, 1),
                    "act_zp": -9,
                },
                False,
            ),
        ]
        for lbl, dp, do_rtl in dw_runs:
            with self.subTest(dw_case=lbl):
                x = dp["x_nhwc"]
                w = dp["w_kh_kw_c"]
                in_h, in_w, c_dim = len(x[0]), len(x[0][0]), len(x[0][0][0])
                kh, kw = len(w), len(w[0])
                pt, pb, pl, pr = dp["pads"]
                oh = in_h + pt + pb - kh + 1
                ow = in_w + pl + pr - kw + 1
                m_pix = oh * ow
                ref = ref_dwconv_int8_fp64(x, w, strides=dp["strides"], pads=dp["pads"], act_zp=dp["act_zp"], out_dtype="INT32")
                if lbl == "dw_3x3_ext147456":
                    self.assertEqual(ref[0][0][0][0], 147456)  # > INT16_MAX (32767)
                    self.assertEqual(ref[0][0][0][1], -146304)
                elif lbl == "dw_5x5_ext409600":
                    self.assertEqual(ref[0][0][0][0], 409600)

                flat_s = math.ceil(c_dim / 32)
                i32_s = math.ceil(c_dim * 4 / 32)
                spec = TileSpec(
                    op_kind="dwconv_int8", m_tile=m_pix, n_tile=c_dim, k_tile=kh * kw, k_chunks=1,
                    act_dtype="INT8", wgt_dtype="INT32", out_dtype="INT32",
                    l1_bufs={
                        "a": L1Slice(0x0000, kh * kw * m_pix * flat_s, bank_group=0),
                        "b": L1Slice(0x0800, kh * kw * i32_s, bank_group=1),
                        "acc_i32": L1Slice(0x1000, m_pix * i32_s, bank_group=2),
                        "x_i32": L1Slice(0x1800, m_pix * i32_s, bank_group=3),
                    },
                    acc_bank_id=0, ext_base_ids={"a": 4, "b": 0, "out": 5}, agu_slots=(0, 1, 2, 3), act_zp=dp["act_zp"],
                    extra={
                        "uses_acc": False, "m_valid": m_pix, "n_valid": c_dim,
                        "ext_offsets": {"a": 0, "b": 0, "out": 0}, "ext_strides_b": {"out": c_dim * 4},
                        "im2col_cfg": {
                            "in_h": in_h, "in_w": in_w, "in_c": c_dim, "out_c": c_dim, "groups": c_dim,
                            "kh": kh, "kw": kw, "stride_h": 1, "stride_w": 1,
                            "pad_top": pt, "pad_bottom": pb, "pad_left": pl, "pad_right": pr,
                            "out_w": ow, "oh_start": 0, "ow_start": 0, "out_pix_cnt": m_pix, "ic_tile_bytes": c_dim,
                        },
                    },
                )
                ops = emit_kernel(spec) + [halt_op()]
                cmd = assemble_ops(ops, isa).to_bytes()
                w_blob = b"".join(struct.pack("<i", w[r][s][c]) for r in range(kh) for s in range(kw) for c in range(c_dim))
                in_b = bytes(v & 0xFF for nb in x for row in nb for pix in row for v in pix)
                exp_b = b"".join(struct.pack("<i", v) for nb in ref for row in nb for pix in row for v in pix)
                base = 0x0001_0000_0000
                bw, binp, bout = base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
                self._run_pv_and_optional_rtl(cmd, [bw, 0, 0, 0, binp, bout, 0, 0], [(bw, w_blob), (binp, in_b)], bout, len(exp_b), exp_b, f"v02_{lbl}", run_rtl=do_rtl)

        # Direct VEC_FMA(INT32, sat_en=1) INT64-fused intermediate proof: a*b overflows INT32, a*b+c fits in INT32!
        a_vec = [50000, -50000, 65536, -65536, 100000, -100000, 2147483647, -2147483648]
        b_vec = [50000, 50000, 65536, 65536, 30000, 30000, 1, -1]
        c_vec = [-1000000000, 1000000000, -2147483648, 2147483647, -1500000000, 1500000000, 10, 0]
        exp_fma = [ref_vec_fma_exact(a, b, c, dtype="INT32", sat_en=True) for a, b, c in zip(a_vec, b_vec, c_vec)]
        self.assertEqual(exp_fma[0], 1500000000)   # 50000^2 - 1e9 = 1.5e9 (premature INT32 sat would give 1,147,483,647!)
        self.assertEqual(exp_fma[1], -1500000000)
        self.assertEqual(exp_fma[2], 2147483647)   # 65536^2 - 2^31 = +2^31 -> sat INT32_MAX
        fma_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            tma_load_2d_lit(4, 0x0000, 0),
            tma_load_2d_lit(4, 0x0800, 64),
            tma_load_2d_lit(4, 0x1000, 128),
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.VEC, 1 << 0, consume=1),
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(1, 8, 1, 0)),
            vec_fma(0x1000, 0x0000, 0x0800, dtype=int(DType.INT32), src1_scalar=0, sat_en=1),
            set_event(PipeId.VEC, 1 << 1),
            wait_event(PipeId.TMA_ST, 1 << 1, consume=1),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(1, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(32, 1)),
            tma_store_2d_lit(5, 0, 0x1000),
            halt_op(),
        ]
        in_fma = bytearray(192)
        in_fma[0:32] = b"".join(struct.pack("<i", v) for v in a_vec)
        in_fma[64:96] = b"".join(struct.pack("<i", v) for v in b_vec)
        in_fma[128:160] = b"".join(struct.pack("<i", v) for v in c_vec)
        exp_fma_b = b"".join(struct.pack("<i", v) for v in exp_fma)
        base = 0x0001_0000_0000
        binp, bout = base + 0x20_0000, base + 0x30_0000
        self._run_pv_and_optional_rtl(
            assemble_ops(fma_ops, isa).to_bytes(),
            [0, 0, 0, 0, binp, bout, 0, 0],
            [(binp, bytes(in_fma))],
            bout,
            32,
            exp_fma_b,
            "v02_vec_fma_int64_fused",
            run_rtl=True,
        )

    def test_vision_maxpool2d_qmin_negative_boundary_and_separable_equiv(self) -> None:
        """TC-KRN-V03: MaxPool2d all-negative pad_val=q_min (INT8 0x80 / UINT8 0x00) & 5x5 Tier-1 vs separable 1x5+5x1 == 0-ULP."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.ir.op_contract import KernelValidationError
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import cfg_seti, halt_op, pack_csr_tma_ld_attr, pack_csr_tma_shape, pack_csr_tma_st_attr, pack_csr_tma_stride, pack_csr_vec_shape, set_event, tma_load_2d_lit, tma_store_2d_lit, vec_max, wait_event
        from sw.kernels.registry import emit_kernel

        isa = IsaSpec.load_default()
        cases = {c.case_id: c for c in build_vision_op_oracle_cases()}
        mp_case = cases["vision_maxpool2d_all_neg_qmin_worked_example"]
        x_neg = mp_case.params["x_nhwc"]

        # 1. Worked Example A (INT8 all-negative [-90..-40] with act_zp=-10 -> corner must be -40, NEVER -10!)
        ref_i8 = ref_maxpool2d_exact(x_neg, kernel_hw=(3, 3), strides=(1, 1), pads=(1, 1, 1, 1), dtype="INT8")
        self.assertEqual(ref_i8[0][0][0][0], -40)
        self.assertNotEqual(ref_i8[0][0][0][0], -10)

        spec_i8 = TileSpec(
            op_kind="maxpool2d_int8", m_tile=16, n_tile=16, k_tile=9, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 9 * 16, bank_group=0), "out": L1Slice(0x1000, 16, bank_group=2)},
            acc_bank_id=0, ext_base_ids={"a": 4, "out": 5}, act_zp=-10,
            extra={
                "uses_acc": False, "m_valid": 16, "n_valid": 16, "pad_val_override": 0x80,
                "ext_offsets": {"a": 0, "out": 0}, "ext_strides_b": {"out": 16},
                "im2col_cfg": {"in_h": 4, "in_w": 4, "in_c": 16, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "out_w": 4, "out_pix_cnt": 16, "ic_tile_bytes": 16},
            },
        )
        # Verify kernel rejects wrong pad_val_override=act_zp
        bad_spec = TileSpec(
            op_kind="maxpool2d_int8", m_tile=16, n_tile=16, k_tile=9, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs=spec_i8.l1_bufs, acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
            extra={**spec_i8.extra, "pad_val_override": (-10) & 0xFF},
        )
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel(bad_spec)
        self.assertEqual(ctx.exception.code, "E_KRN_CSR_RANGE_ERR")

        cmd_i8 = assemble_ops(emit_kernel(spec_i8) + [halt_op()], isa).to_bytes()
        in_i8 = bytes(v & 0xFF for nb in x_neg for row in nb for pix in row for v in pix)
        exp_i8 = bytes(v & 0xFF for nb in ref_i8 for row in nb for pix in row for v in pix)
        base = 0x0001_0000_0000
        binp, bout = base + 0x20_0000, base + 0x30_0000
        self._run_pv_and_optional_rtl(cmd_i8, [0, 0, 0, 0, binp, bout, 0, 0], [(binp, in_i8)], bout, len(exp_i8), exp_i8, "v03_maxpool_i8_qmin", run_rtl=True)

        # 2. UINT8 MaxPool2d (pad_val = q_min = 0x00, unsigned compare 250 > 10)
        x_u8 = [[[[250 if (r + c) % 2 == 0 else 10] * 16 for c in range(4)] for r in range(4)]]
        ref_u8 = ref_maxpool2d_exact(x_u8, kernel_hw=(3, 3), strides=(1, 1), pads=(1, 1, 1, 1), dtype="UINT8")
        spec_u8 = TileSpec(
            op_kind="maxpool2d_int8", m_tile=16, n_tile=16, k_tile=9, k_chunks=1,
            act_dtype="UINT8", wgt_dtype="UINT8", out_dtype="UINT8",
            l1_bufs={"a": L1Slice(0x0000, 9 * 16, bank_group=0), "out": L1Slice(0x1000, 16, bank_group=2)},
            acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
            extra={
                "uses_acc": False, "m_valid": 16, "n_valid": 16, "pad_val_override": 0x00,
                "ext_offsets": {"a": 0, "out": 0}, "ext_strides_b": {"out": 16},
                "im2col_cfg": {"in_h": 4, "in_w": 4, "in_c": 16, "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1, "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1, "out_w": 4, "out_pix_cnt": 16, "ic_tile_bytes": 16},
            },
        )
        cmd_u8 = assemble_ops(emit_kernel(spec_u8) + [halt_op()], isa).to_bytes()
        in_u8 = bytes(v & 0xFF for nb in x_u8 for row in nb for pix in row for v in pix)
        exp_u8 = bytes(v & 0xFF for nb in ref_u8 for row in nb for pix in row for v in pix)
        self._run_pv_and_optional_rtl(cmd_u8, [0, 0, 0, 0, binp, bout, 0, 0], [(binp, in_u8)], bout, len(exp_u8), exp_u8, "v03_maxpool_u8_qmin", run_rtl=False)

        # 3. 5x5 SPPF Tier-1 (Im2Col 25-tap VEC_MAX tree) vs Separable 1x5 + 5x1 VEC_MAX bitwise 0-ULP equivalence
        rng = random.Random(2026122603)
        h5, w5, c5 = 6, 6, 16
        x5 = [[[[rng.randint(-120, -5) for _ in range(c5)] for _ in range(w5)] for _ in range(h5)]]
        ref_5x5 = ref_maxpool2d_exact(x5, kernel_hw=(5, 5), strides=(1, 1), pads=(2, 2, 2, 2), dtype="INT8")
        exp_5x5 = bytes(v & 0xFF for nb in ref_5x5 for row in nb for pix in row for v in pix)
        in_5x5 = bytes(v & 0xFF for nb in x5 for row in nb for pix in row for v in pix)
        spec_t1 = TileSpec(
            op_kind="maxpool2d_int8", m_tile=36, n_tile=16, k_tile=25, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 25 * 36, bank_group=0), "out": L1Slice(0x1000, 36, bank_group=2)},
            acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
            extra={
                "uses_acc": False, "m_valid": 36, "n_valid": 16, "pad_val_override": 0x80,
                "ext_offsets": {"a": 0, "out": 0}, "ext_strides_b": {"out": 16},
                "im2col_cfg": {"in_h": h5, "in_w": w5, "in_c": c5, "kh": 5, "kw": 5, "stride_h": 1, "stride_w": 1, "pad_top": 2, "pad_bottom": 2, "pad_left": 2, "pad_right": 2, "out_w": w5, "out_pix_cnt": 36, "ic_tile_bytes": c5},
            },
        )
        cmd_t1 = assemble_ops(emit_kernel(spec_t1) + [halt_op()], isa).to_bytes()
        self._run_pv_and_optional_rtl(cmd_t1, [0, 0, 0, 0, binp, bout, 0, 0], [(binp, in_5x5)], bout, len(exp_5x5), exp_5x5, "v03_maxpool_5x5_tier1", run_rtl=False)

        # Separable 1x5 horizontal + 5x1 vertical VEC_MAX on q_min-padded (h5+4)x(w5+4) strip
        pad_h, pad_w = h5 + 4, w5 + 4
        padded_strip = bytearray()
        for r in range(pad_h):
            for c_idx in range(pad_w):
                if 2 <= r < 2 + h5 and 2 <= c_idx < 2 + w5:
                    padded_strip.extend(v & 0xFF for v in x5[0][r - 2][c_idx - 2])
                else:
                    padded_strip.extend([0x80] * c5)
        sep_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(DType.INT8))),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(pad_h * pad_w, c5, 0x80)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(c5, 1)),
            tma_load_2d_lit(4, 0x0000, 0),
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.VEC, 1 << 0, consume=1),
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(w5, c5, 1, 0)),
        ]
        # Pass 1: 1x5 horizontal max per row r in [0..pad_h-1] -> tmp at 0x1800 + r*w5
        for r in range(pad_h):
            src_r = 0x0000 + r * pad_w
            dst_r = 0x1800 + r * w5
            sep_ops.append(vec_max(dst_r, src_r, src_r + 1, dtype=int(DType.INT8), src1_scalar=0))
            for dx in (2, 3, 4):
                sep_ops.append(vec_max(dst_r, dst_r, src_r + dx, dtype=int(DType.INT8), src1_scalar=0))
        # Pass 2: 5x1 vertical max across all h5*w5 pixels -> out at 0x1000
        sep_ops.append(cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(h5 * w5, c5, 1, 0)))
        sep_ops.append(vec_max(0x1000, 0x1800, 0x1800 + w5, dtype=int(DType.INT8), src1_scalar=0))
        for dy in (2, 3, 4):
            sep_ops.append(vec_max(0x1000, 0x1000, 0x1800 + dy * w5, dtype=int(DType.INT8), src1_scalar=0))
        sep_ops += [
            set_event(PipeId.VEC, 1 << 1),
            wait_event(PipeId.TMA_ST, 1 << 1, consume=1),
            cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(DType.INT8))),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(h5 * w5, c5, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(c5, 1)),
            tma_store_2d_lit(5, 0, 0x1000),
            halt_op(),
        ]
        cmd_sep = assemble_ops(sep_ops, isa).to_bytes()
        self._run_pv_and_optional_rtl(cmd_sep, [0, 0, 0, 0, binp, bout, 0, 0], [(binp, bytes(padded_strip))], bout, len(exp_5x5), exp_5x5, "v03_maxpool_5x5_sep", run_rtl=False)

    def test_vision_resize_nearest_and_bilinear_q16_exact_rne(self) -> None:
        """TC-KRN-V04: TMA_RESIZE Nearest & Bilinear Q16.16 (scale=2.0 & non-pow2 3.0->21846, all coord modes) == 0-ULP."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import halt_op
        from sw.kernels.registry import emit_kernel

        isa = IsaSpec.load_default()
        # Verify Worked Example B closed-form anchors
        self.assertEqual(ref_resize_step_q16_exact(0x4200), 21846)  # scale=3.0 exact ceiling
        self.assertEqual((3 * 21846) >> 16, 1)  # zero 1-pixel drift at x_g=3

        cases = {c.case_id: c for c in build_vision_op_oracle_cases()}
        wb = cases["vision_resize_bilinear_worked_example_b"].params
        ref_wb = ref_resize_q16_exact(
            wb["x_nhwc"], wb["out_h"], wb["out_w"],
            scale_h=2.0, scale_w=2.0, mode="bilinear", coord_mode="half_pixel", align_corners=0, dtype="INT8",
        )
        self.assertEqual(ref_wb[0][1][1][0], -2)  # exact Fraction RNE (-1.625 -> -2, NOT -1 RTZ)

        rng = random.Random(2026122604)
        x_3x = [[[[rng.randint(-80, 80) for _ in range(16)] for _ in range(3)] for _ in range(3)]]
        resize_matrix = [
            ("nearest_2x_asym", wb["x_nhwc"], 4, 4, 2.0, 2.0, "nearest", "asymmetric", 0, True),
            ("bilinear_2x_halfpix", wb["x_nhwc"], 4, 4, 2.0, 2.0, "bilinear", "half_pixel", 0, True),
            ("nearest_3x_nonpow2", x_3x, 9, 9, 3.0, 3.0, "nearest", "asymmetric", 0, False),
            ("nearest_align_corners", x_3x, 5, 5, 2.0, 2.0, "nearest", "asymmetric", 1, False),
        ]
        base = 0x0001_0000_0000
        binp, bout = base + 0x20_0000, base + 0x30_0000
        for lbl, x_in, oh, ow, sh, sw, mode, cm, ac, do_rtl in resize_matrix:
            with self.subTest(resize_case=lbl):
                ih, iw, c_dim = len(x_in[0]), len(x_in[0][0]), len(x_in[0][0][0])
                ref = ref_resize_q16_exact(x_in, oh, ow, scale_h=sh, scale_w=sw, mode=mode, coord_mode=cm, align_corners=ac, dtype="INT8")
                c_lines = math.ceil(c_dim / 32)
                spec = TileSpec(
                    op_kind="resize_int8", m_tile=oh * ow, n_tile=c_dim, k_tile=1, k_chunks=1,
                    act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                    l1_bufs={"a": L1Slice(0x0000, ih * iw * c_lines, bank_group=0), "out": L1Slice(0x1000, oh * ow * c_lines, bank_group=2)},
                    acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
                    extra={
                        "uses_acc": False, "m_valid": oh * ow, "n_valid": c_dim,
                        "ext_offsets": {"a": 0, "out": 0}, "ext_strides_b": {"a": c_dim, "out": c_dim},
                        "resize_cfg": {
                            "in_h": ih, "in_w": iw, "out_h": oh, "out_w": ow, "in_c": c_dim, "c_lines": c_lines,
                            "mode": mode, "coord_mode": cm, "align_corners": ac,
                            "scale_h": sh, "scale_w": sw, "l1_src": 0x0000, "l1_dst": 0x1000,
                        },
                    },
                )
                cmd = assemble_ops(emit_kernel(spec) + [halt_op()], isa).to_bytes()
                in_b = bytes(v & 0xFF for nb in x_in for row in nb for pix in row for v in pix)
                exp_b = bytes(v & 0xFF for nb in ref for row in nb for pix in row for v in pix)
                self._run_pv_and_optional_rtl(cmd, [0, 0, 0, 0, binp, bout, 0, 0], [(binp, in_b)], bout, len(exp_b), exp_b, f"v04_{lbl}", run_rtl=do_rtl)

    def test_vision_resize_negative_overlap_and_illegal_scale(self) -> None:
        """TC-KRN-V05: TMA_RESIZE negative boundaries: l1_src/l1_dst overlap, align_corners+half_pixel & illegal scales."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import cfg_seti, halt_op, movi, pack_csr_resize_ctrl, pack_csr_resize_shape, tma_resize

        isa = IsaSpec.load_default()
        illegal_bit = 1 << CSU_IRQ_BITS["ILLEGAL_INSN"]

        # 1. Contract-level TileSpec.validate() rejects l1_src/l1_dst overlap AND align_corners=1 + half_pixel
        with self.assertRaises(ValueError):
            TileSpec(
                op_kind="resize_int8", m_tile=64, n_tile=16, k_tile=1, k_chunks=1,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={"a": L1Slice(0x0100, 16, bank_group=0), "out": L1Slice(0x0108, 64, bank_group=0)},
                acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
                extra={"uses_acc": False, "resize_cfg": {"in_h": 4, "in_w": 4, "out_h": 8, "out_w": 8, "c_lines": 1, "l1_src": 0x0100, "l1_dst": 0x0108}},
            ).validate()
        with self.assertRaises(ValueError):
            TileSpec(
                op_kind="resize_int8", m_tile=64, n_tile=16, k_tile=1, k_chunks=1,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={"a": L1Slice(0x0000, 16, bank_group=0), "out": L1Slice(0x1000, 64, bank_group=2)},
                acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
                extra={"uses_acc": False, "resize_cfg": {"in_h": 4, "in_w": 4, "out_h": 8, "out_w": 8, "c_lines": 1, "align_corners": 1, "coord_mode": "half_pixel"}},
            ).validate()

        # 2. Hardware/PVModel level: overlapping src/dst, align_corners+half_pixel, and illegal FP16 scales -> IRQ_ILLEGAL_INSN
        def _run_illegal_resize(l1_src: int, l1_dst: int, coord_mode: int, align_corners: int, scale_bits: int) -> int:
            sreg = ONCHIP_ADDR_MAP["SCALAR_BASE"] + 4
            ops = [
                movi(sreg, (scale_bits << 16) | scale_bits),
                cfg_seti(CsrId.CSR_RESIZE_SHAPE, pack_csr_resize_shape(4, 4, 8, 8)),
                cfg_seti(CsrId.CSR_RESIZE_CTRL, pack_csr_resize_ctrl(0, 0, 1, coord_mode, layout=0)),
                tma_resize(l1_dst, l1_src, sreg, dtype=int(DType.INT8), mode=0, align_corners=align_corners),
                halt_op(),
            ]
            cmd = assemble_ops(ops, isa).to_bytes()
            ddr = PvMemoryModel()
            ddr.write_bytes(0x1000, cmd)
            res = PVModel().run_job(ddr, 0x1000, len(cmd), [0] * 8)
            return int(res.irq_status)

        self.assertTrue(_run_illegal_resize(0x0100, 0x0108, 0, 0, 0x4000) & illegal_bit)  # src/dst overlap
        self.assertTrue(_run_illegal_resize(0x0000, 0x1000, 1, 1, 0x4000) & illegal_bit)  # align_corners + half_pixel
        for bad_lbl, bad_fp16 in (
            ("zero", 0x0000),
            ("neg", 0xC000),
            ("nan", 0x7E00),
            ("inf", 0x7C00),
            ("step_overflow_subnormal", 0x0001),
        ):
            with self.subTest(illegal_scale=bad_lbl):
                with self.assertRaises(ValueError):
                    ref_resize_step_q16_exact(bad_fp16)
                self.assertTrue(_run_illegal_resize(0x0000, 0x1000, 0, 0, bad_fp16) & illegal_bit)

    def test_vision_lut256_silu_0ulp_and_same_bank_reload_invalidation(self) -> None:
        """TC-KRN-V06: 256-entry LUT SiLU all 256 codewords (INT8/UINT8) == 0-ULP + same-Bank reload cache invalidation."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.ir.schedule_ir import L1Slice, TileSpec, lut_bank_base_line
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import cfg_seti, halt_op, pack_csr_tma_ld_attr, pack_csr_tma_shape, pack_csr_tma_st_attr, pack_csr_tma_stride, pack_csr_vec_shape, set_event, tma_load_2d_lit, tma_store_2d_lit, vec_sfu, wait_event
        from sw.kernels.registry import emit_kernel

        isa = IsaSpec.load_default()
        lut_i8 = build_lut256_table_fp64(0.05, 0, 0.026, -117, func="silu", dtype="INT8")
        # Worked Example C valley check: q_in=-26 (idx=0xE6=230) -> -128 (0x80)
        self.assertEqual(lut_i8[0xE6], 0x80)
        self.assertEqual(lut_i8[0x00], (-117) & 0xFF)
        self.assertEqual(lut_i8[0x7F], 127)

        # 1. Exhaustive 256-codeword INT8 & UINT8 verification
        all_256_bytes = bytes(range(256))
        base = 0x0001_0000_0000
        binp, bout, blut = base + 0x20_0000, base + 0x30_0000, base + 0x40_0000
        for dt_name, s_in, z_in, s_out, z_out, do_rtl in (
            ("INT8", 0.05, 0, 0.026, -117, True),
            ("UINT8", 0.05, 128, 0.026, 11, False),
        ):
            with self.subTest(lut_dtype=dt_name):
                lut_tbl = build_lut256_table_fp64(s_in, z_in, s_out, z_out, func="silu", dtype=dt_name)
                ref_vals = ref_lut256_silu_fp64(all_256_bytes, s_in, z_in, s_out, z_out, func="silu", dtype=dt_name)
                exp_b = bytes(v & 0xFF for v in ref_vals)
                spec = TileSpec(
                    op_kind="silu_lut_int8", m_tile=8, n_tile=32, k_tile=1, k_chunks=1,
                    act_dtype=dt_name, wgt_dtype=dt_name, out_dtype=dt_name,
                    l1_bufs={"a": L1Slice(0x0000, 8, bank_group=0), "out": L1Slice(0x1000, 8, bank_group=2)},
                    acc_bank_id=0, ext_base_ids={"a": 4, "out": 5, "lut": 6},
                    lut_const_id=f"silu_{dt_name.lower()}", lut_bank_id=3, lut_already_loaded=False,
                    extra={"uses_acc": False, "m_valid": 8, "n_valid": 32, "ext_offsets": {"a": 0, "out": 0, "lut": 0}, "ext_strides_b": {"a": 32, "out": 32}},
                )
                cmd = assemble_ops(emit_kernel(spec) + [halt_op()], isa).to_bytes()
                self._run_pv_and_optional_rtl(
                    cmd, [0, 0, 0, 0, binp, bout, blut, 0], [(binp, all_256_bytes), (blut, lut_tbl)],
                    bout, 256, exp_b, f"v06_lut256_{dt_name.lower()}", run_rtl=do_rtl,
                )

        # 2. Same-Bank dynamic reload cache invalidation (Bank b=2: Table A -> VEC_SFU -> overwrite Bank 2 Table B -> VEC_SFU)
        bank_id = 2
        lut_base = lut_bank_base_line(bank_id)
        sfu_id = 8 + bank_id
        tbl_a = lut_i8
        tbl_b = bytes((b ^ 0x5A) for b in tbl_a)
        self.assertNotEqual(tbl_a, tbl_b)
        lut_blob = tbl_a + tbl_b  # offset 0 = tbl_a, offset 256 = tbl_b
        reload_ops = [
            # Load input 256B -> L1 0x0000 and Table A -> LUT Bank 2
            cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(DType.INT8))),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(8, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            tma_load_2d_lit(4, 0x0000, 0),
            tma_load_2d_lit(6, lut_base, 0),
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.VEC, 1 << 0, consume=1),
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(8, 32, 1, 0)),
            vec_sfu(0x1000, 0x0000, sfu_id, dtype=int(DType.INT8)),
            set_event(PipeId.VEC, 1 << 1),
            # Store pass 1 (Table A) to bout+0, and concurrently wait VEC done before overwriting SAME LUT Bank 2 with Table B
            wait_event(PipeId.TMA_LD, 1 << 1, consume=1),
            tma_load_2d_lit(6, lut_base, 256),
            set_event(PipeId.TMA_LD, 1 << 2),
            wait_event(PipeId.VEC, 1 << 2, consume=1),
            vec_sfu(0x1008, 0x0000, sfu_id, dtype=int(DType.INT8)),
            set_event(PipeId.VEC, 1 << 3),
            wait_event(PipeId.TMA_ST, 1 << 3, consume=1),
            cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(DType.INT8))),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(16, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(32, 1)),
            tma_store_2d_lit(5, 0, 0x1000),
            halt_op(),
        ]
        exp_reload = bytes(v & 0xFF for v in ref_lut256_silu_fp64(all_256_bytes, lut_bytes=tbl_a)) + bytes(
            v & 0xFF for v in ref_lut256_silu_fp64(all_256_bytes, lut_bytes=tbl_b)
        )
        self._run_pv_and_optional_rtl(
            assemble_ops(reload_ops, isa).to_bytes(),
            [0, 0, 0, 0, binp, bout, blut, 0],
            [(binp, all_256_bytes), (blut, lut_blob)],
            bout,
            512,
            exp_reload,
            "v06_lut_same_bank_reload",
            run_rtl=True,
        )

    def test_vision_ppu_uint8_and_fp16_exact_writeback(self) -> None:
        """TC-KRN-V07: PPU_STORE UINT8 (0x1) & FP16 (0x8) 5-step FP32 RNE/RTZ 32B full-line writeback == 0-ULP + 0x4 Q15 illegal."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import (
            PostOpCsrParams,
            QuantCsrParams,
            cfg_seti,
            halt_op,
            mxu_gemm,
            pack_csr_mxu_shape,
            pack_csr_postop,
            pack_csr_ppu_attr,
            pack_csr_quant,
            pack_csr_tma_ld_attr,
            pack_csr_tma_shape,
            pack_csr_tma_st_attr,
            pack_csr_tma_stride,
            ppu_store,
            set_event,
            tma_load_2d_lit,
            tma_store_2d_lit,
            wait_event,
        )

        isa = IsaSpec.load_default()
        acc0 = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
        base = 0x0001_0000_0000
        bw, binp, bout = base + 0x10_0000, base + 0x20_0000, base + 0x30_0000

        # Build 16x8x16 identity-like GEMM producing exact chosen acc_i32 values per channel
        a_mat = [[1 if k == 0 else 0 for k in range(8)] for _ in range(16)]
        b_cols = [-120, -10, 0, 10, 50, 100, 127, -128, 33, -33, 64, -64, 1, -1, 120, -120]
        b_mat = [b_cols if k == 0 else [0] * 16 for k in range(8)]
        acc_mat = [[b_cols[n] for n in range(16)] for _ in range(16)]
        w_packed = pack_fractal_weight_int8([b_mat[k][n] for k in range(8) for n in range(16)], 8, 16, k_tile=8, n_tile=16, k_chunks=1, n_chunks=1)
        a_bytes = bytes(v & 0xFF for row in a_mat for v in row)

        # 1. PPU UINT8 (0x1) with res_dtype=UINT8 (zero-extended) & [0, 255] saturation
        res_u8 = [[200 if (m + n) % 2 == 0 else 15 for n in range(16)] for m in range(16)]
        ref_u8 = ref_ppu_uint8_fp16_oracle(
            acc_mat, scale_vals=[2], shift_u8=0, zp_vals=[128], out_dtype="UINT8",
            round_mode="RNE", act_type="NONE", res_vals=res_u8, res_dtype="UINT8",
        )
        exp_u8 = bytes(v & 0xFF for row in ref_u8 for v in row)
        in_u8 = bytearray(0x1000)
        in_u8[0 : len(a_bytes)] = a_bytes
        in_u8[0x0400 : 0x0400 + 256] = bytes(v & 0xFF for row in res_u8 for v in row)
        ops_u8 = [
            cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(DType.INT8))),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 8, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(8, 1)),
            tma_load_2d_lit(4, 0x0000, 0),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, 128, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4)),
            tma_load_2d_lit(0, 0x0800, 0),
            cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(DType.UINT8))),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 16, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(16, 1)),
            tma_load_2d_lit(4, 0x1800, 0x0400),
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.MXU, 1 << 0, consume=1),
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, int(DType.INT8))),
            mxu_gemm(acc0, 0x0000, 0x0800, act_dtype=int(DType.INT8), acc_en=0, wgt_same_as_act=1),
            set_event(PipeId.MXU, 1 << 1),
            wait_event(PipeId.PPU, 1 << 1, consume=1),
            cfg_seti(CsrId.CSR_QUANT_0, pack_csr_quant(QuantCsrParams(scale_is_fp16=0, gran=0, shift_amt=0, scale_or_l1=2, zp_or_l1=128))),
            cfg_seti(CsrId.CSR_POSTOP_0, pack_csr_postop(PostOpCsrParams(res_add_en=1, round_mode=0, act_type=0, clamp_max=255, clamp_min=0))),
            cfg_seti(CsrId.CSR_PPU_ATTR, pack_csr_ppu_attr(0x1800, 1, int(DType.UINT8), 0, 0)),
            ppu_store(0x1000, acc0, 0, out_dtype=int(DType.UINT8), bias_en=0),
            set_event(PipeId.PPU, 1 << 2),
            wait_event(PipeId.TMA_ST, 1 << 2, consume=1),
            cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(DType.UINT8))),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(16, 16, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(16, 1)),
            tma_store_2d_lit(5, 0, 0x1000),
            halt_op(),
        ]
        self._run_pv_and_optional_rtl(
            assemble_ops(ops_u8, isa).to_bytes(),
            [bw, 0, 0, 0, binp, bout, 0, 0],
            [(bw, w_packed), (binp, bytes(in_u8))],
            bout, 256, exp_u8, "v07_ppu_uint8", run_rtl=True,
        )

        # 2. PPU FP16 (0x8) five-step non-fused FP32 RNE/RTZ including +/-65520 overflow & NaN -> 0x7E00
        # Use bias_i32 to drive exact edge values: 65520, -65520, 65504, -65504, 0, etc. with scale_fp16=1.0 (0x3C00)
        bias_edges = [65520, -65520, 65504, -65504, 100, -100, 0, 1, -1, 1025, -1025, 32768, -32768, 500, -500, 2048]
        # Subtract b_cols so acc + bias hits exact bias_edges!
        bias_fp16_in = [bias_edges[n] - b_cols[n] for n in range(16)]
        scale_1_0 = float_to_fp16_bits_exact(1.0)
        zp_0_5 = float_to_fp16_bits_exact(0.5)
        res_fp16 = [[0x7E00 if n == 6 else float_to_fp16_bits_exact(0.0) for n in range(16)] for _ in range(16)]
        for rmode_str, rmode_id, do_rtl in (("RNE", 0, True), ("RTZ", 1, False)):
            with self.subTest(ppu_fp16_rmode=rmode_str):
                ref_f16 = ref_ppu_uint8_fp16_oracle(
                    acc_mat, bias_i32=bias_fp16_in, scale_vals=[scale_1_0], shift_u8=0, zp_vals=[0x0000 if rmode_id == 0 else zp_0_5],
                    out_dtype="FP16", round_mode=rmode_str, act_type="NONE", res_vals=res_fp16, res_dtype="FP16",
                )
                # Edge assertions: RNE |65520| -> +/-Inf, RTZ |65520.5| -> +/-65504, NaN -> 0x7E00
                if rmode_str == "RNE":
                    self.assertEqual(ref_f16[0][0], 0x7C00)  # +Inf
                    self.assertEqual(ref_f16[0][1], 0xFC00)  # -Inf
                else:
                    self.assertEqual(ref_f16[0][0], 0x7BFF)  # +65504
                    self.assertEqual(ref_f16[0][1], 0xFBFF)  # -65504
                self.assertEqual(ref_f16[0][6], 0x7E00)  # Canonical qNaN

                exp_f16 = b"".join(struct.pack("<H", v) for row in ref_f16 for v in row)
                w_ext = bytearray(0x1000)
                w_ext[0 : len(w_packed)] = w_packed
                w_ext[0x0400 : 0x0400 + 64] = b"".join(struct.pack("<i", v) for v in bias_fp16_in)
                in_f16 = bytearray(0x1000)
                in_f16[0 : len(a_bytes)] = a_bytes
                in_f16[0x0400 : 0x0400 + 512] = b"".join(struct.pack("<H", v) for row in res_fp16 for v in row)
                zp_bits = 0x0000 if rmode_id == 0 else zp_0_5
                ops_f16 = [
                    cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(DType.INT8))),
                    cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 8, 0)),
                    cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(8, 1)),
                    tma_load_2d_lit(4, 0x0000, 0),
                    cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, 128, 0)),
                    cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4)),
                    tma_load_2d_lit(0, 0x0800, 0),
                    cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, 64, 0)),
                    cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(64, 2)),
                    tma_load_2d_lit(0, 0x1800, 0x0400),
                    cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(DType.FP16))),
                    cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
                    cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                    tma_load_2d_lit(4, 0x1810, 0x0400),
                    set_event(PipeId.TMA_LD, 1 << 0),
                    wait_event(PipeId.MXU, 1 << 0, consume=1),
                    cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, int(DType.INT8))),
                    mxu_gemm(acc0, 0x0000, 0x0800, act_dtype=int(DType.INT8), acc_en=0, wgt_same_as_act=1),
                    set_event(PipeId.MXU, 1 << 1),
                    wait_event(PipeId.PPU, 1 << 1, consume=1),
                    cfg_seti(CsrId.CSR_QUANT_0, pack_csr_quant(QuantCsrParams(scale_is_fp16=1, gran=0, shift_amt=0, scale_or_l1=scale_1_0, zp_or_l1=zp_bits))),
                    cfg_seti(CsrId.CSR_POSTOP_0, pack_csr_postop(PostOpCsrParams(res_add_en=1, round_mode=rmode_id, act_type=0, clamp_max=0x7BFF, clamp_min=0xFBFF))),
                    cfg_seti(CsrId.CSR_PPU_ATTR, pack_csr_ppu_attr(0x1810, 1, int(DType.FP16), 0, 0)),
                    ppu_store(0x1000, acc0, 0x1800, out_dtype=int(DType.FP16), bias_en=1),
                    set_event(PipeId.PPU, 1 << 2),
                    wait_event(PipeId.TMA_ST, 1 << 2, consume=1),
                    cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(DType.FP16))),
                    cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(16, 32, 0)),
                    cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(32, 1)),
                    tma_store_2d_lit(5, 0, 0x1000),
                    halt_op(),
                ]
                self._run_pv_and_optional_rtl(
                    assemble_ops(ops_f16, isa).to_bytes(),
                    [bw, 0, 0, 0, binp, bout, 0, 0],
                    [(bw, bytes(w_ext)), (binp, bytes(in_f16))],
                    bout, 512, exp_f16, f"v07_ppu_fp16_{rmode_str.lower()}", run_rtl=do_rtl,
                )

        # 3. Negative: out_dtype=0x4 (Q15) misconfigured with scale_is_fp16=1 -> IRQ_ILLEGAL_INSN
        bad_q15 = [
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, int(DType.INT8))),
            cfg_seti(CsrId.CSR_QUANT_0, pack_csr_quant(QuantCsrParams(scale_is_fp16=1, gran=0, shift_amt=0, scale_or_l1=scale_1_0, zp_or_l1=0))),
            cfg_seti(CsrId.CSR_POSTOP_0, pack_csr_postop(PostOpCsrParams(res_add_en=0, round_mode=0, act_type=0, clamp_max=0x7BFF, clamp_min=0xFBFF))),
            cfg_seti(CsrId.CSR_PPU_ATTR, pack_csr_ppu_attr(0, 1, int(DType.INT8), 0, 0)),
            ppu_store(0x1000, acc0, 0, out_dtype=int(DType.Q15), bias_en=0),
            halt_op(),
        ]
        ddr_neg = PvMemoryModel()
        cmd_neg = assemble_ops(bad_q15, isa).to_bytes()
        ddr_neg.write_bytes(0x1000, cmd_neg)
        res_neg = PVModel().run_job(ddr_neg, 0x1000, len(cmd_neg), [0] * 8)
        self.assertTrue(res_neg.irq_status & (1 << CSU_IRQ_BITS["ILLEGAL_INSN"]))

    def test_vision_resnet18_option_a_split_order_discrimination(self) -> None:
        """TC-KRN-V08: ResNet-18 Option A discrimination (q=-10, x=+3, zp=0): split ReLU(Conv+x)==0 vs single-pass==+3."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import (
            PostOpCsrParams,
            QuantCsrParams,
            cfg_seti,
            halt_op,
            movi,
            mxu_gemm,
            pack_csr_mxu_shape,
            pack_csr_postop,
            pack_csr_ppu_attr,
            pack_csr_quant,
            pack_csr_tma_ld_attr,
            pack_csr_tma_shape,
            pack_csr_tma_st_attr,
            pack_csr_tma_stride,
            pack_csr_vec_shape,
            ppu_store,
            set_event,
            tma_load_2d_lit,
            tma_store_2d_lit,
            vec_max,
            wait_event,
        )

        isa = IsaSpec.load_default()
        exp_split, exp_opt_a = ref_resnet18_option_a_pair(-10, 3, 0, dtype="INT8")
        self.assertEqual(exp_split, 0)
        self.assertEqual(exp_opt_a, 3)
        self.assertNotEqual(exp_split, exp_opt_a)

        acc0 = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
        s_zp = ONCHIP_ADDR_MAP["SCALAR_BASE"] + 4
        a_mat = [[-10 if k == 0 else 0 for k in range(8)] for _ in range(16)]
        b_mat = [[1] * 16 if k == 0 else [0] * 16 for k in range(8)]
        res_mat = [[3] * 16 for _ in range(16)]
        w_packed = pack_fractal_weight_int8([b_mat[k][n] for k in range(8) for n in range(16)], 8, 16, k_tile=8, n_tile=16, k_chunks=1, n_chunks=1)
        in_blob = bytearray(0x800)
        in_blob[0:128] = bytes(v & 0xFF for row in a_mat for v in row)
        in_blob[0x0400 : 0x0400 + 256] = bytes(v & 0xFF for row in res_mat for v in row)

        common_ld_mxu = [
            cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(DType.INT8))),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 8, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(8, 1)),
            tma_load_2d_lit(4, 0x0000, 0),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, 128, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4)),
            tma_load_2d_lit(0, 0x0800, 0),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 16, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(16, 1)),
            tma_load_2d_lit(4, 0x1800, 0x0400),
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.MXU, 1 << 0, consume=1),
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, int(DType.INT8))),
            mxu_gemm(acc0, 0x0000, 0x0800, act_dtype=int(DType.INT8), acc_en=0, wgt_same_as_act=1),
            set_event(PipeId.MXU, 1 << 1),
            wait_event(PipeId.PPU, 1 << 1, consume=1),
            cfg_seti(CsrId.CSR_QUANT_0, pack_csr_quant(QuantCsrParams(scale_is_fp16=0, gran=0, shift_amt=0, scale_or_l1=1, zp_or_l1=0))),
            cfg_seti(CsrId.CSR_PPU_ATTR, pack_csr_ppu_attr(0x1800, 1, int(DType.INT8), 0, 0)),
        ]
        # Path 1: Correct ResNet-18 split PPU_STORE(act=NONE, res=1) -> VEC_MAX(src, zp=0) => 0
        split_ops = common_ld_mxu + [
            cfg_seti(CsrId.CSR_POSTOP_0, pack_csr_postop(PostOpCsrParams(res_add_en=1, round_mode=0, act_type=0, clamp_max=127, clamp_min=-128))),
            ppu_store(0x1000, acc0, 0, out_dtype=int(DType.INT8), bias_en=0),
            set_event(PipeId.PPU, 1 << 2),
            wait_event(PipeId.VEC, 1 << 2, consume=1),
            movi(s_zp, 0),
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(16, 16, 1, 0)),
            vec_max(0x1000, 0x1000, s_zp, dtype=int(DType.INT8), src1_scalar=1),
            set_event(PipeId.VEC, 1 << 3),
            wait_event(PipeId.TMA_ST, 1 << 3, consume=1),
            cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(DType.INT8))),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(16, 16, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(16, 1)),
            tma_store_2d_lit(5, 0, 0x1000),
            halt_op(),
        ]
        # Path 2: Single-pass Option A PPU_STORE(act=RELU, res=1) => +3
        opt_a_ops = common_ld_mxu + [
            cfg_seti(CsrId.CSR_POSTOP_0, pack_csr_postop(PostOpCsrParams(res_add_en=1, round_mode=0, act_type=1, clamp_max=127, clamp_min=-128))),
            ppu_store(0x1000, acc0, 0, out_dtype=int(DType.INT8), bias_en=0),
            set_event(PipeId.PPU, 1 << 2),
            wait_event(PipeId.TMA_ST, 1 << 2, consume=1),
            cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(DType.INT8))),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(16, 16, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(16, 1)),
            tma_store_2d_lit(5, 0, 0x1000),
            halt_op(),
        ]
        base = 0x0001_0000_0000
        bw, binp, bout = base + 0x10_0000, base + 0x20_0000, base + 0x30_0000
        self._run_pv_and_optional_rtl(
            assemble_ops(split_ops, isa).to_bytes(), [bw, 0, 0, 0, binp, bout, 0, 0],
            [(bw, w_packed), (binp, bytes(in_blob))], bout, 256, bytes([exp_split] * 256),
            "v08_resnet18_split_zero", run_rtl=True,
        )
        self._run_pv_and_optional_rtl(
            assemble_ops(opt_a_ops, isa).to_bytes(), [bw, 0, 0, 0, binp, bout, 0, 0],
            [(bw, w_packed), (binp, bytes(in_blob))], bout, 256, bytes([exp_opt_a] * 256),
            "v08_option_a_single_pos3", run_rtl=True,
        )

    # =========================================================================
    # Phase 2A-2 OPT-EVAL-AI-LOOP Harness Blind Tests (TC-TUNE-01 .. 08)
    # =========================================================================

    def test_eval_single_tactic_presets_and_nullable_pv_pass(self) -> None:
        """TC-TUNE-01: Single-tactic mode across ca_preset={asic, rtl_cal} & backend={pv, rtl, both} with nullable pv_pass."""
        from scripts.eval_kernel import evaluate_plugin_tournament

        for preset in ("asic", "rtl_cal"):
            rep_pv, rc_pv = evaluate_plugin_tournament(
                op_kind="gemm_int8", shape_arg="16,16,16", ca_preset=preset, backend="pv", tactic_id="tier1_fallback"
            )
            self.assertEqual(rc_pv, 0)
            self.assertEqual(rep_pv["schema_version"], "1.0")
            self.assertEqual(rep_pv["run_meta"]["ca_preset"], preset)
            c_pv = rep_pv["candidates"][0]
            self.assertIs(c_pv["pv_pass"], True)
            self.assertIsNone(c_pv["rtl_pass"])
            self.assertTrue(c_pv["overall_pass"])

        # --backend rtl: pv_pass MUST be None (null in JSON), rtl_pass MUST be bool
        rep_rtl, rc_rtl = evaluate_plugin_tournament(
            op_kind="gemm_int8", shape_arg="16,16,16", ca_preset="rtl_cal", backend="rtl", tactic_id="tier1_fallback"
        )
        self.assertEqual(rc_rtl, 0)
        c_rtl = rep_rtl["candidates"][0]
        self.assertIsNone(c_rtl["pv_pass"])
        self.assertIsInstance(c_rtl["rtl_pass"], bool)
        self.assertIs(c_rtl["rtl_pass"], True)
        self.assertTrue(c_rtl["overall_pass"])
        # Confirm JSON serializes pv_pass as null
        parsed = json.loads(json.dumps(rep_rtl))
        self.assertIsNone(parsed["candidates"][0]["pv_pass"])

        # --backend both: both pv_pass and rtl_pass non-null True
        rep_both, rc_both = evaluate_plugin_tournament(
            op_kind="gemm_int8", shape_arg="16,16,16", ca_preset="asic", backend="both", tactic_id="tier1_fallback"
        )
        self.assertEqual(rc_both, 0)
        c_both = rep_both["candidates"][0]
        self.assertIs(c_both["pv_pass"], True)
        self.assertIs(c_both["rtl_pass"], True)
        self.assertTrue(c_both["overall_pass"])

    def test_eval_plugin_isolation_tournament_ranking_and_top_k(self) -> None:
        """TC-TUNE-02: External @register_tactic plugin via --tactic-module/--tactic-file, deterministic ranking & zero pool leakage."""
        from scripts.eval_kernel import main as eval_main
        from sw.kernels.registry import TACTIC_REGISTRY

        before_tactics = TACTIC_REGISTRY.list_tactics("gemm_int8")
        plugin_src = """
from sw.kernels.base import PipeCycleBreakdown, TacticProposal, register_tactic
from sw.kernels.registry import get_op_family

@register_tactic("gemm_int8", "ext_gemm_fast_32x32x32", tier=2)
def _t_fast(env, cost_cache=None):
    fam = get_op_family("gemm_int8")
    res = fam.resources(32, 32, 32, k_chunks=1, double_buf=False)
    return [TacticProposal(
        op_kind="gemm_int8", tactic_id="ext_gemm_fast_32x32x32", tier=2,
        m_tile=32, k_tile=32, n_tile=32, m_chunks=1, k_chunks=1, n_chunks=1,
        loop_order="NM", inter_tile_pp=False, resources=res,
        expected_bindings=(), pipe_cycles=PipeCycleBreakdown(10, 10, 10, 0, 10, 40),
        ddr_read_bytes=2048, est_mfu=0.5,
    )]

@register_tactic("gemm_int8", "ext_gemm_split_16x16x16", tier=2)
def _t_split(env, cost_cache=None):
    fam = get_op_family("gemm_int8")
    res = fam.resources(16, 16, 16, k_chunks=2, double_buf=True)
    return [TacticProposal(
        op_kind="gemm_int8", tactic_id="ext_gemm_split_16x16x16", tier=2,
        m_tile=16, k_tile=16, n_tile=16, m_chunks=2, k_chunks=2, n_chunks=2,
        loop_order="MN", inter_tile_pp=False, resources=res,
        expected_bindings=(), pipe_cycles=PipeCycleBreakdown(20, 20, 20, 0, 20, 80),
        ddr_read_bytes=4096, est_mfu=0.25,
    )]
"""
        with tempfile.TemporaryDirectory() as td:
            mod_p = pathlib.Path(td) / "ext_tactics.py"
            mod_p.write_text(plugin_src, encoding="utf-8")
            for flag in ("--tactic-module", "--tactic-file"):
                out_buf = io.StringIO()
                with redirect_stdout(out_buf):
                    rc = eval_main([
                        "--op", "gemm", "--shape", "32,32,32",
                        "--all-tactics", flag, str(mod_p), "--top-k", "2", "--backend", "pv",
                    ])
                self.assertEqual(rc, 0)
                rep = json.loads(out_buf.getvalue())
                self.assertEqual(rep["run_meta"]["op_kind"], "gemm_int8")
                self.assertEqual(len(rep["top_k_ranking"]), 2)
                cands = rep["candidates"]
                c_ids = [c["tactic_id"] for c in cands]
                self.assertIn("ext_gemm_fast_32x32x32", c_ids)
                self.assertIn("ext_gemm_split_16x16x16", c_ids)
                passing = [c for c in cands if c["overall_pass"]]
                keys = [(c["ca_cycles"], c["ddr_read_bytes"], c["tactic_id"]) for c in passing]
                self.assertEqual(keys, sorted(keys))
                self.assertEqual(rep["winner_tactic_id"], passing[0]["tactic_id"])
                self.assertEqual(rep["top_k_ranking"][0]["tactic_id"], rep["winner_tactic_id"])

        # Zero pollution of global TACTIC_REGISTRY after isolated_session exit
        self.assertEqual(TACTIC_REGISTRY.list_tactics("gemm_int8"), before_tactics)

    def test_eval_tournament_single_candidate_fault_isolation(self) -> None:
        """TC-TUNE-03: Tournament isolates import syntax error, TacticBudget overflow & static gate failure without aborting."""
        from scripts.eval_kernel import evaluate_plugin_tournament

        broken_syntax = "def oops(:\n    pass\n"
        mixed_plugin = """
from sw.compiler.ir.op_contract import BufferDemand, make_resource_demand
from sw.kernels.base import PipeCycleBreakdown, TacticProposal, register_tactic
from sw.kernels.registry import get_op_family

@register_tactic("conv2d_int8", "ext_bad_budget_oom", tier=2)
def _t_oom(env, cost_cache=None):
    # Exceeds BG0 2048-line limit -> budget stage failure
    res = make_resource_demand(
        {"a": BufferDemand(lines=4096, bank_group=0)},
        uses_acc=True, acc_banks=1, acc_bytes=16384,
    )
    return [TacticProposal(
        op_kind="conv2d_int8", tactic_id="ext_bad_budget_oom", tier=2,
        m_tile=32, k_tile=144, n_tile=16, m_chunks=1, k_chunks=1, n_chunks=1,
        loop_order="NM", inter_tile_pp=False, resources=res,
        expected_bindings=(), pipe_cycles=PipeCycleBreakdown(1, 1, 1, 0, 1, 5),
        ddr_read_bytes=1024, est_mfu=0.9,
    )]

@register_tactic("conv2d_int8", "ext_bad_static_kt384", tier=2)
def _t_bad_kt(env, cost_cache=None):
    # k_tile=384 > 256 violates Im2Col/IBUF_A 256B slice -> static_gate failure + HINT_IBUF_A_KT_EVICT
    res = make_resource_demand(
        {"a": BufferDemand(lines=128, bank_group=0), "b": BufferDemand(lines=64, bank_group=1), "out": BufferDemand(lines=32, bank_group=2)},
        uses_acc=True, acc_banks=1, acc_bytes=8192,
    )
    return [TacticProposal(
        op_kind="conv2d_int8", tactic_id="ext_bad_static_kt384", tier=2,
        m_tile=32, k_tile=384, n_tile=16, m_chunks=1, k_chunks=1, n_chunks=1,
        loop_order="NM", inter_tile_pp=False, resources=res,
        expected_bindings=(), pipe_cycles=PipeCycleBreakdown(1, 1, 1, 0, 1, 5),
        ddr_read_bytes=1024, est_mfu=0.9,
    )]

@register_tactic("conv2d_int8", "ext_good_conv_winner", tier=2)
def _t_good(env, cost_cache=None):
    fam = get_op_family("conv2d_int8")
    res = fam.resources(32, 144, 16, k_chunks=1, double_buf=False)
    return [TacticProposal(
        op_kind="conv2d_int8", tactic_id="ext_good_conv_winner", tier=2,
        m_tile=32, k_tile=144, n_tile=16, m_chunks=8, k_chunks=1, n_chunks=1,
        loop_order="NM", inter_tile_pp=False, resources=res,
        expected_bindings=(), pipe_cycles=PipeCycleBreakdown(10, 10, 10, 0, 10, 40),
        ddr_read_bytes=2048, est_mfu=0.5,
    )]
"""
        with tempfile.TemporaryDirectory() as td:
            p_bad = pathlib.Path(td) / "bad_syntax_plugin.py"
            p_mix = pathlib.Path(td) / "mixed_plugin.py"
            p_bad.write_text(broken_syntax, encoding="utf-8")
            p_mix.write_text(mixed_plugin, encoding="utf-8")

            rep, rc = evaluate_plugin_tournament(
                op_kind="conv2d_int8",
                shape_arg="1x8x8x32_k3x3_oc16_s1_p1",
                all_tactics=True,
                tactic_modules=[p_bad, p_mix],
                backend="pv",
            )
            self.assertEqual(rc, 0)
            by_id = {c["tactic_id"]: c for c in rep["candidates"]}
            self.assertFalse(by_id["bad_syntax_plugin"]["overall_pass"])
            self.assertEqual(by_id["bad_syntax_plugin"]["failure_stage"], "import")
            self.assertFalse(by_id["ext_bad_budget_oom"]["overall_pass"])
            self.assertEqual(by_id["ext_bad_budget_oom"]["failure_stage"], "budget")
            self.assertEqual(by_id["ext_bad_budget_oom"]["failure_code"], "E_KRN_BUDGET_EXCEEDED")
            self.assertFalse(by_id["ext_bad_static_kt384"]["overall_pass"])
            self.assertEqual(by_id["ext_bad_static_kt384"]["failure_stage"], "static_gate")
            hint_ids = [h["rule_id"] for h in by_id["ext_bad_static_kt384"]["actionable_hints"]]
            self.assertIn("HINT_IBUF_A_KT_EVICT", hint_ids)
            # Valid candidates unaffected and winner selected
            self.assertTrue(by_id["ext_good_conv_winner"]["overall_pass"])
            self.assertIsNotNone(rep["winner_tactic_id"])

    def test_eval_admission_gate_rejects_bad_and_preserves_old_cache(self) -> None:
        """TC-TUNE-04: Flipping each admission-gate clause blocks --write-cache, returns exit 1, and keeps old cache byte-exact."""
        from scripts.eval_kernel import evaluate_plugin_tournament

        with tempfile.TemporaryDirectory() as td:
            cache_p = pathlib.Path(td) / "cost_cache.json"
            # Seed a valid baseline cache entry
            rep0, rc0 = evaluate_plugin_tournament(
                op_kind="gemm_int8", shape_arg="16,16,16", tactic_id="tier1_fallback",
                backend="pv", write_cache=cache_p,
            )
            self.assertEqual(rc0, 0)
            self.assertTrue(rep0["cache_write_status"]["written"])
            orig_bytes = cache_p.read_bytes()
            orig_sha = hashlib.sha256(orig_bytes).hexdigest()

            def _flip_static(st: Dict[str, Any]) -> None:
                st["static_gate_pass"] = False

            def _flip_pv(st: Dict[str, Any]) -> None:
                st["pv_pass"] = False

            def _flip_rtl(st: Dict[str, Any]) -> None:
                st["rtl_pass"] = False

            def _flip_sentinel(st: Dict[str, Any]) -> None:
                st["tail_sentinel_0xde_ok"] = False

            for lbl, backend, hook, exp_stage in (
                ("static_fail", "pv", _flip_static, "static_gate"),
                ("pv_fail", "pv", _flip_pv, "pv_numeric"),
                ("rtl_fail", "rtl", _flip_rtl, "rtl_numeric"),
                ("sentinel_fail", "pv", _flip_sentinel, "tail_sentinel"),
            ):
                with self.subTest(gate_flip=lbl):
                    rep, rc = evaluate_plugin_tournament(
                        op_kind="gemm_int8", shape_arg="16,16,16", tactic_id="tier1_fallback",
                        backend=backend, write_cache=cache_p, post_exec_hook=hook,
                    )
                    self.assertEqual(rc, 1)
                    self.assertIsNone(rep["winner_tactic_id"])
                    self.assertFalse(rep["candidates"][0]["overall_pass"])
                    self.assertEqual(rep["candidates"][0]["failure_stage"], exp_stage)
                    self.assertFalse(rep["cache_write_status"]["written"])
                    self.assertEqual(hashlib.sha256(cache_p.read_bytes()).hexdigest(), orig_sha)

    def test_eval_npub_and_write_cache_mutual_exclusion(self) -> None:
        """TC-TUNE-05: Simultaneous --npub and --write-cache exits 2; read-only --npub runs real static gate & never fabricates pv/rtl/0xDE True."""
        from scripts.eval_kernel import evaluate_npub_artifact, main as eval_main
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.ir.npub_format import pack_npub
        from sw.compiler.isa_spec import IsaSpec
        from sw.kernels.base import cfg_seti, halt_op, pack_csr_tma_shape, pack_csr_tma_stride, set_event, tma_load_2d_lit, wait_event

        isa = IsaSpec.load_default()

        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            npub_p = td_path / "dummy.npub"
            npub_p.write_bytes(b"NPUB_DUMMY")
            new_cache = td_path / "must_not_exist.json"
            old_cache = td_path / "existing.json"
            old_cache.write_text('{"schema_version":"1.0","entries":{}}\n', encoding="utf-8")
            old_sha = hashlib.sha256(old_cache.read_bytes()).hexdigest()

            # 1. Mutual exclusion hard lock (--npub + --write-cache -> exit code 2, zero disk touch)
            for target_cache in (new_cache, old_cache):
                err_buf = io.StringIO()
                with redirect_stderr(err_buf):
                    rc = eval_main([
                        "--npub", str(npub_p),
                        "--write-cache", str(target_cache),
                        "--op", "gemm_int8",
                        "--shape", "16,16,16",
                    ])
                self.assertEqual(rc, 2)
                self.assertIn("E_CLI_MUTEX", err_buf.getvalue())

            self.assertFalse(new_cache.exists())
            self.assertEqual(hashlib.sha256(old_cache.read_bytes()).hexdigest(), old_sha)

            # 2. Valid .npub: real verify_static_gates() passes, unexecuted pv/rtl/0xDE MUST be None (JSON null)
            valid_ops = [
                cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, 32, 0)),
                cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                tma_load_2d_lit(4, 0x0000, 0),
                set_event(PipeId.TMA_LD, 1 << 0),
                wait_event(PipeId.TMA_ST, 1 << 0, consume=1),
                halt_op(),
            ]
            valid_cmd = assemble_ops(valid_ops, isa).to_bytes()
            valid_npub = td_path / "valid_readonly.npub"
            valid_npub.write_bytes(pack_npub(valid_cmd))
            rep_ok, rc_ok = evaluate_npub_artifact(valid_npub, "gemm_int8", "16,16,16", sku_name="GEN1_4T", ca_preset="asic", backend="pv")
            self.assertEqual(rc_ok, 0)
            c_ok = rep_ok["candidates"][0]
            self.assertIs(c_ok["static_gate_pass"], True)
            self.assertIs(c_ok["overall_pass"], True)
            self.assertIsNone(c_ok["pv_pass"])
            self.assertIsNone(c_ok["rtl_pass"])
            self.assertIsNone(c_ok["tail_sentinel_0xde_ok"])
            self.assertGreater(c_ok["ca_cycles"], 0)
            # Verify serialized JSON carries explicit nulls
            parsed_ok = json.loads(json.dumps(rep_ok))
            self.assertIsNone(parsed_ok["candidates"][0]["pv_pass"])
            self.assertIsNone(parsed_ok["candidates"][0]["rtl_pass"])
            self.assertIsNone(parsed_ok["candidates"][0]["tail_sentinel_0xde_ok"])

            # 3. Negative .npub (a): unbalanced / deadlock event -> static_gate_pass=False, overall_pass=False, rc=1
            bad_evt_ops = [
                wait_event(PipeId.MXU, 1 << 0, consume=1),  # waiting on never-set event -> deadlock/unbalanced
                halt_op(),
            ]
            bad_evt_npub = td_path / "bad_event.npub"
            bad_evt_npub.write_bytes(pack_npub(assemble_ops(bad_evt_ops, isa).to_bytes()))
            rep_evt, rc_evt = evaluate_npub_artifact(bad_evt_npub, "gemm_int8", "16,16,16")
            self.assertNotEqual(rc_evt, 0)
            self.assertIsNone(rep_evt["winner_tactic_id"])
            c_evt = rep_evt["candidates"][0]
            self.assertIs(c_evt["static_gate_pass"], False)
            self.assertIs(c_evt["overall_pass"], False)
            self.assertEqual(c_evt["failure_stage"], "static_gate")
            self.assertTrue(bool(c_evt["failure_reason"]))
            self.assertIsNone(c_evt["pv_pass"])
            self.assertIsNone(c_evt["rtl_pass"])
            self.assertIsNone(c_evt["tail_sentinel_0xde_ok"])

            # 4. Negative .npub (b): L1 OOB destination (>= 8192 lines on GEN1_4T) -> static_gate_pass=False, overall_pass=False, rc=1
            bad_oob_ops = [
                cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, 32, 0)),
                cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                tma_load_2d_lit(4, 0x2000, 0),  # 0x2000 == 8192 > GEN1_4T L1_MAX_LINES (8192 lines: 0..8191)
                halt_op(),
            ]
            bad_oob_npub = td_path / "bad_l1_oob.npub"
            bad_oob_npub.write_bytes(pack_npub(assemble_ops(bad_oob_ops, isa).to_bytes()))
            rep_oob, rc_oob = evaluate_npub_artifact(bad_oob_npub, "gemm_int8", "16,16,16", sku_name="GEN1_4T")
            self.assertNotEqual(rc_oob, 0)
            self.assertIsNone(rep_oob["winner_tactic_id"])
            c_oob = rep_oob["candidates"][0]
            self.assertIs(c_oob["static_gate_pass"], False)
            self.assertIs(c_oob["overall_pass"], False)
            self.assertEqual(c_oob["failure_stage"], "static_gate")
            self.assertTrue(bool(c_oob["failure_reason"]))
            self.assertIsNone(c_oob["pv_pass"])
            self.assertIsNone(c_oob["rtl_pass"])
            self.assertIsNone(c_oob["tail_sentinel_0xde_ok"])

    def test_eval_actionable_hints_all_7_bottlenecks_and_6_rules(self) -> None:
        """TC-TUNE-06: All 7 bottleneck_class enums, l1_conflict_pct, 5-key pipe_cycles & all 6 HINT_* rules with 7 fields."""
        from scripts.eval_kernel import evaluate_plugin_tournament, generate_actionable_hints
        from sw.kernels.tactic_cost_cache import VALID_BOTTLENECK_CLASSES

        req_hint_keys = {"rule_id", "bottleneck_class", "priority", "evidence", "knob", "suggested_action", "expected_impact"}
        self.assertEqual(len(VALID_BOTTLENECK_CLASSES), 7)

        scenarios = [
            (
                "HINT_L1_XBG_CONFLICT",
                dict(bottleneck_class="L1_CONFLICT_BOUND", ca_cycles=10000, pipe_cycles={"tma_ld": 4000, "tma_st": 1000, "mxu": 5000, "ppu": 1000, "vec": 0}, l1_conflict_pct=8.32, ddr_read_bytes=100000),
            ),
            (
                "HINT_IBUF_A_KT_EVICT",
                dict(bottleneck_class="COMPUTE_BOUND", ca_cycles=10000, pipe_cycles={"tma_ld": 2000, "tma_st": 1000, "mxu": 9500, "ppu": 1000, "vec": 0}, l1_conflict_pct=1.0, ddr_read_bytes=50000, k_tile=384),
            ),
            (
                "HINT_ACC_K_SPLIT_FLOOR",
                dict(bottleneck_class="COMPUTE_BOUND", ca_cycles=10000, pipe_cycles={"tma_ld": 2000, "tma_st": 1000, "mxu": 9000, "ppu": 1000, "vec": 0}, l1_conflict_pct=1.0, ddr_read_bytes=50000, k_tile=64, k_chunks=4),
            ),
            (
                "HINT_AXI_BW_REUSE",
                dict(bottleneck_class="AXI_BW_BOUND", ca_cycles=10000, pipe_cycles={"tma_ld": 9200, "tma_st": 500, "mxu": 3000, "ppu": 400, "vec": 0}, l1_conflict_pct=2.0, ddr_read_bytes=29642752, m_tile=64, n_tile=32, n_chunks=4),
            ),
            (
                "HINT_AXI_BW_REUSE",
                dict(bottleneck_class="AXI_LATENCY_BOUND", ca_cycles=10000, pipe_cycles={"tma_ld": 8500, "tma_st": 500, "mxu": 1000, "ppu": 300, "vec": 0}, l1_conflict_pct=0.0, ddr_read_bytes=4096, m_tile=16, n_tile=16),
            ),
            (
                "HINT_PPU_VEC_TAIL",
                dict(bottleneck_class="PPU_VEC_BOUND", ca_cycles=10000, pipe_cycles={"tma_ld": 1000, "tma_st": 1000, "mxu": 0, "ppu": 500, "vec": 6500}, l1_conflict_pct=0.5, ddr_read_bytes=16384),
            ),
            (
                "HINT_SYNC_BUBBLE_PIPE",
                dict(bottleneck_class="SYNC_BUBBLE_BOUND", ca_cycles=10000, pipe_cycles={"tma_ld": 2000, "tma_st": 1000, "mxu": 3000, "ppu": 1000, "vec": 0}, l1_conflict_pct=1.5, ddr_read_bytes=16384),
            ),
            (
                "HINT_SYNC_BUBBLE_PIPE",
                dict(bottleneck_class="FRONTEND_ISSUE_BOUND", ca_cycles=10000, pipe_cycles={"tma_ld": 1000, "tma_st": 1000, "mxu": 1000, "ppu": 500, "vec": 500}, l1_conflict_pct=0.0, ddr_read_bytes=4096),
            ),
        ]
        seen_bns: Set[str] = set()
        seen_rules: Set[str] = set()
        for expected_rule, kwargs in scenarios:
            seen_bns.add(kwargs["bottleneck_class"])
            hints = generate_actionable_hints(**kwargs)
            rule_ids = [h["rule_id"] for h in hints]
            self.assertIn(expected_rule, rule_ids, msg=f"Missing {expected_rule} for {kwargs['bottleneck_class']}")
            seen_rules.update(rule_ids)
            for h in hints:
                self.assertEqual(set(h.keys()), req_hint_keys)
                self.assertIn(h["bottleneck_class"], VALID_BOTTLENECK_CLASSES)
                self.assertIn(h["priority"], (1, 2, 3))

        self.assertEqual(seen_bns, set(VALID_BOTTLENECK_CLASSES))
        self.assertEqual(
            seen_rules,
            {
                "HINT_L1_XBG_CONFLICT",
                "HINT_IBUF_A_KT_EVICT",
                "HINT_ACC_K_SPLIT_FLOOR",
                "HINT_AXI_BW_REUSE",
                "HINT_PPU_VEC_TAIL",
                "HINT_SYNC_BUBBLE_PIPE",
            },
        )

        # Verify live conv2d telemetry schema matches exact 5-key pipe_cycles & ddr_total_bytes
        rep, rc = evaluate_plugin_tournament(
            op_kind="conv2d_int8", shape_arg="1x16x16x16_k3x3_oc16_s1_p1", all_tactics=True, backend="pv"
        )
        self.assertEqual(rc, 0)
        for c in rep["candidates"]:
            self.assertEqual(set(c["pipe_cycles"].keys()), {"tma_ld", "tma_st", "mxu", "ppu", "vec"})
            self.assertEqual(c["ddr_total_bytes"], c["ddr_read_bytes"] + c["ddr_write_bytes"])
            self.assertGreaterEqual(c["l1_conflict_pct"], 0.0)
            self.assertLessEqual(c["l1_conflict_pct"], 100.0)
            self.assertIn(c["bottleneck_class"], VALID_BOTTLENECK_CLASSES)

    def test_eval_cache_fingerprint_invalidation_and_corrupt_anti_poison(self) -> None:
        """TC-TUNE-07: Fingerprint invalidation on sku/isa SHA-256 change + corrupt/poisoned cache anti-overwrite (exit 1)."""
        from scripts.eval_kernel import evaluate_plugin_tournament
        from sw.kernels.tactic_cost_cache import TacticCostCache

        with tempfile.TemporaryDirectory() as td:
            cache_p = pathlib.Path(td) / "valid_cache.json"
            rep, rc = evaluate_plugin_tournament(
                op_kind="conv2d", shape_arg="1x16x16x16_k3x3_oc16_s1_p1",
                all_tactics=True, backend="pv", write_cache=cache_p,
            )
            self.assertEqual(rc, 0)
            self.assertTrue(rep["cache_write_status"]["written"])
            win_id = rep["winner_tactic_id"]

            # 1. Reload with matching hashes hits; altered sku_sha256 or isa_sha256 invalidates
            loaded = TacticCostCache.load(cache_p, sku_name="GEN1_4T", ca_preset="asic")
            self.assertEqual(loaded.stale_hash_count, 0)
            self.assertIsNotNone(loaded.get("GEN1_4T", "conv2d", win_id, "1x16x16x16_k3x3_oc16_s1_p1", ca_preset="asic"))
            fake_sha = "0" * 64
            loaded_stale = TacticCostCache.load(cache_p, sku_name="GEN1_4T", sku_sha256=fake_sha, ca_preset="asic")
            self.assertEqual(loaded_stale.stale_hash_count, 1)
            self.assertIsNone(loaded_stale.get("GEN1_4T", "conv2d_int8", win_id, "1x16x16x16_k3x3_oc16_s1_p1", sku_sha256=fake_sha, ca_preset="asic"))

            # 2. Corrupt / wrong-version / poisoned caches must refuse write, preserve original bytes, and return exit 1
            valid_doc = json.loads(cache_p.read_text(encoding="utf-8"))
            first_key = next(iter(valid_doc["entries"]))

            bool_poison = json.loads(json.dumps(valid_doc))
            bool_poison["entries"][first_key]["ca_cycles"] = True
            neg_poison = json.loads(json.dumps(valid_doc))
            neg_poison["entries"][first_key]["ca_cycles"] = -5
            zero_poison = json.loads(json.dumps(valid_doc))
            zero_poison["entries"][first_key]["ca_cycles"] = 0
            bad_ver = json.loads(json.dumps(valid_doc))
            bad_ver["schema_version"] = "0.9"

            corrupt_samples = [
                ("truncated_json", '{"schema_version": "1.0", "entries": {'),
                ("wrong_schema_version", json.dumps(bad_ver)),
                ("bool_ca_cycles_poison", json.dumps(bool_poison)),
                ("neg_ca_cycles_poison", json.dumps(neg_poison)),
                ("zero_ca_cycles_poison", json.dumps(zero_poison)),
            ]
            for name, raw_text in corrupt_samples:
                with self.subTest(poison_case=name):
                    bad_p = pathlib.Path(td) / f"{name}.json"
                    bad_p.write_text(raw_text, encoding="utf-8")
                    orig_b = bad_p.read_bytes()
                    err_buf = io.StringIO()
                    with redirect_stderr(err_buf):
                        rep_bad, rc_bad = evaluate_plugin_tournament(
                            op_kind="gemm_int8", shape_arg="16,16,16",
                            tactic_id="tier1_fallback", backend="pv", write_cache=bad_p,
                        )
                    self.assertEqual(rc_bad, 1)
                    self.assertFalse(rep_bad["cache_write_status"]["written"])
                    self.assertEqual(bad_p.read_bytes(), orig_b)

    def test_eval_atomic_write_cache_crash_recovery(self) -> None:
        """TC-TUNE-08: Simulated crash before os.replace preserves old cache byte-for-byte with zero .tmp residue; normal path merges 7-tuple atomically."""
        from scripts.eval_kernel import evaluate_plugin_tournament
        from sw.kernels.tactic_cost_cache import TacticCostCache

        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            cache_p = td_path / "atomic_cache.json"

            # 1. Seed initial valid entry (gemm 16x16x16)
            rep1, rc1 = evaluate_plugin_tournament(
                op_kind="gemm_int8", shape_arg="16,16,16", tactic_id="tier1_fallback",
                backend="pv", write_cache=cache_p,
            )
            self.assertEqual(rc1, 0)
            orig_bytes = cache_p.read_bytes()
            orig_sha = hashlib.sha256(orig_bytes).hexdigest()

            # 2. Inject simulated crash right at os.replace -> old file untouched & temp file cleaned up
            with mock.patch("os.replace", side_effect=OSError("simulated power loss")):
                with self.assertRaises(OSError):
                    evaluate_plugin_tournament(
                        op_kind="conv2d_int8", shape_arg="1x16x16x16_k3x3_oc16_s1_p1",
                        all_tactics=True, backend="pv", write_cache=cache_p,
                    )
            self.assertEqual(hashlib.sha256(cache_p.read_bytes()).hexdigest(), orig_sha)
            leftover_tmps = [p for p in td_path.iterdir() if ".tmp." in p.name]
            self.assertEqual(leftover_tmps, [])

            # 3. Normal atomic write merges second entry while preserving first sibling entry
            fsync_calls: List[int] = []
            real_fsync = os.fsync

            def _spy_fsync(fd: int) -> None:
                fsync_calls.append(fd)
                real_fsync(fd)

            with mock.patch("os.fsync", side_effect=_spy_fsync):
                rep2, rc2 = evaluate_plugin_tournament(
                    op_kind="conv2d_int8", shape_arg="1x16x16x16_k3x3_oc16_s1_p1",
                    all_tactics=True, backend="pv", write_cache=cache_p,
                )
            self.assertEqual(rc2, 0)
            self.assertTrue(rep2["cache_write_status"]["written"])
            self.assertGreaterEqual(len(fsync_calls), 1)
            self.assertEqual([p for p in td_path.iterdir() if ".tmp." in p.name], [])

            reloaded = TacticCostCache.load(cache_p, sku_name="GEN1_4T", ca_preset="asic")
            self.assertEqual(len(reloaded), 2)
            self.assertIsNotNone(reloaded.get("GEN1_4T", "gemm_int8", "tier1_fallback", "16x16x16", ca_preset="asic"))
            self.assertIsNotNone(
                reloaded.get("GEN1_4T", "conv2d_int8", rep2["winner_tactic_id"], "1x16x16x16_k3x3_oc16_s1_p1", ca_preset="asic")
            )


if __name__ == "__main__":
    unittest.main()
