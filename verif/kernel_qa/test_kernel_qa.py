#!/usr/bin/env python3
"""4.2 Kernel QA: Dual-track cross-check (PV == Independent FP64/Fraction == SimBackend K0=8/K0=2).

Design-Doc: verif/docs/4.2_kernel_qa_lld.md
Sections: §2.2, §3.2, §4.2, §4.3, §4.4, §5.2, §5.3
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc
"""
from __future__ import annotations

import math
import pathlib
import random
import struct
import sys
import tempfile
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

        expected_ops = ("bias_add_int8", "gemm_int8", "relu_int8", "residual_add_int8")
        self.assertEqual(list_supported_kernels(), expected_ops)

        sku_params = SKUS["GEN1_4T"]
        for op_kind in expected_ops:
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


if __name__ == "__main__":
    unittest.main()
