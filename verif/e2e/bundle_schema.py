"""Unified Self-Contained Test Bundle Format (manifest.json + .npub + raw .bin + SHA-256).

Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
Sections: §1.4, §2.1, §4.2, §4.3, §4.4
Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py

Consumed identically by:
  1) Python PVModel
  2) C PVBackend
  3) C++ Verilator SimBackend (PHYS_K0=8 & PHYS_K0=2)
  4) KV260 ARM64 LinuxUioBackend (WP-17b)
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from sw.compiler.ir.npu_isa_v1 import CsrId, DType, INSTRUCTIONS, ONCHIP_ADDR_MAP, PipeId
from sw.compiler.ir.npub_format import pack_npub, unpack_npub
from verif.kernel_qa.fp64_golden import cosine_similarity_fp64, ref_gemm_int8_fp64, ref_gemm_real_fp64
from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel, PvRunResult


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _align64(n: int) -> int:
    return (n + 63) & ~63


def _pack_fractal_b(b_pad: List[List[int]], k_tiles: int, n_tiles: int) -> bytes:
    out = bytearray()
    for kt in range(k_tiles):
        for nt in range(n_tiles):
            for k0 in range(8):
                for n0 in range(16):
                    out.append(b_pad[kt * 8 + k0][nt * 16 + n0] & 0xFF)
    return bytes(out)


@dataclass
class BundleManifest:
    root: pathlib.Path
    manifest: Dict[str, Any]
    npub_bytes: bytes
    input_bytes: bytes
    expected_output_bytes: bytes
    fp64_ref_values: List[float]


def build_mlp2_golden_bundle(
    bundle_dir: pathlib.Path,
    *,
    bundle_id: str,
    m: int,
    d_in: int,
    d_hid: int,
    d_out: int,
    seed: int = 2026,
) -> BundleManifest:
    """Build a self-contained 2-Layer INT8 MLP + Bias + ReLU + Residual Test Bundle.

    Layer 1: H = ReLU(Requant(X * W1 + B1))
    Layer 2: Y = Clamp(Requant(H * W2 + B2) + X)  (requires d_out == d_in for residual)
    """
    assert d_in == d_out, "Residual MLP requires d_in == d_out"
    rng = random.Random(seed)
    m_tiles = math.ceil(m / 16)
    k1_tiles = math.ceil(d_in / 8)
    n1_tiles = math.ceil(d_hid / 16)
    k2_tiles = math.ceil(d_hid / 8)
    n2_tiles = math.ceil(d_out / 16)
    assert m_tiles * n1_tiles <= 16 and m_tiles * n2_tiles <= 16

    m_pad = m_tiles * 16
    din_pad = max(k1_tiles * 8, n2_tiles * 16)
    dhid_pad = max(n1_tiles * 16, k2_tiles * 8)

    # Generate float model & quantize symmetrically
    x_f = [[rng.uniform(-1.0, 1.0) for _ in range(d_in)] for _ in range(m)]
    w1_f = [[rng.gauss(0.0, 0.2) for _ in range(d_hid)] for _ in range(d_in)]
    b1_f = [rng.uniform(-0.05, 0.05) for _ in range(d_hid)]
    w2_f = [[rng.gauss(0.0, 0.2) for _ in range(d_out)] for _ in range(d_hid)]
    b2_f = [rng.uniform(-0.05, 0.05) for _ in range(d_out)]

    h_f = ref_gemm_real_fp64(x_f, w1_f, b1_f, act_type="RELU")
    y_f = ref_gemm_real_fp64(h_f, w2_f, b2_f, act_type="NONE", res_f64=x_f)

    # Shared scale for X and Y so residual add (q2 + X) is exact in quantized space
    xy_max = max(
        max(abs(v) for row in x_f for v in row),
        max(abs(v) for row in y_f for v in row),
    ) or 1.0
    s_xy = xy_max / 120.0
    s_w1 = (max(abs(v) for row in w1_f for v in row) or 1.0) / 127.0
    s_h = (max(abs(v) for row in h_f for v in row) or 1.0) / 127.0
    s_w2 = (max(abs(v) for row in w2_f for v in row) or 1.0) / 127.0

    x_q = [[max(-127, min(127, round(v / s_xy))) for v in row] for row in x_f]
    w1_q = [[max(-127, min(127, round(v / s_w1))) for v in row] for row in w1_f]
    b1_q = [round(v / (s_xy * s_w1)) for v in b1_f]
    w2_q = [[max(-127, min(127, round(v / s_w2))) for v in row] for row in w2_f]
    b2_q = [round(v / (s_h * s_w2)) for v in b2_f]

    shift1 = 16
    scale1 = max(1, min(65535, round(((s_xy * s_w1) / s_h) * (1 << shift1))))
    shift2 = 16
    scale2 = max(1, min(65535, round(((s_h * s_w2) / s_xy) * (1 << shift2))))

    # Independent FP64/Fraction expected INT8 output
    h_q_ref = ref_gemm_int8_fp64(x_q, w1_q, b1_q, [scale1], shift1, [0], "RNE", "RELU")
    y_q_ref = ref_gemm_int8_fp64(h_q_ref, w2_q, b2_q, [scale2], shift2, [0], "RNE", "NONE", res_i8=x_q)

    # Pack weights + biases into EXT_BASE_0 (.npub wgt)
    w1_pad = [[w1_q[k][n] if (k < d_in and n < d_hid) else 0 for n in range(dhid_pad)] for k in range(k1_tiles * 8)]
    b1_pad = [b1_q[n] if n < d_hid else 0 for n in range(dhid_pad)]
    w2_pad = [[w2_q[k][n] if (k < d_hid and n < d_out) else 0 for n in range(n2_tiles * 16)] for k in range(k2_tiles * 8)]
    b2_pad = [b2_q[n] if n < d_out else 0 for n in range(n2_tiles * 16)]

    w1_blob = _pack_fractal_b(w1_pad, k1_tiles, n1_tiles)
    b1_blob = struct.pack(f"<{len(b1_pad)}i", *b1_pad)
    w2_blob = _pack_fractal_b(w2_pad, k2_tiles, n2_tiles)
    b2_blob = struct.pack(f"<{len(b2_pad)}i", *b2_pad)

    wgt_buf = bytearray()
    off_w1 = 0
    wgt_buf.extend(w1_blob); wgt_buf.extend(b"\x00" * (_align64(len(wgt_buf)) - len(wgt_buf)))
    off_b1 = len(wgt_buf)
    wgt_buf.extend(b1_blob); wgt_buf.extend(b"\x00" * (_align64(len(wgt_buf)) - len(wgt_buf)))
    off_w2 = len(wgt_buf)
    wgt_buf.extend(w2_blob); wgt_buf.extend(b"\x00" * (_align64(len(wgt_buf)) - len(wgt_buf)))
    off_b2 = len(wgt_buf)
    wgt_buf.extend(b2_blob); wgt_buf.extend(b"\x00" * (_align64(len(wgt_buf)) - len(wgt_buf)))

    # L1 layout (block-partitioned BG0=X, BG1=W, BG2=H/Y, BG3=Bias)
    l1_x = 0x0000
    l1_w1 = 0x0800
    l1_w2 = 0x0C00
    l1_h = 0x1000
    l1_y = 0x1400
    l1_b1 = 0x1800
    l1_b2 = 0x1900
    acc0 = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
    acc1 = ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]

    x_stride_l = math.ceil((k1_tiles * 8) / 32)
    h_stride_l = math.ceil((n1_tiles * 16) / 32)
    y_stride_l = math.ceil((n2_tiles * 16) / 32)

    prog: List[int] = [
        # Preload X (with zero_pad_en=1 for non-aligned d_in), W1, B1, W2, B2
        _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m << 32) | (d_in << 16) | 0),
        _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (d_in << 16) | x_stride_l),
        _enc("TMA_LOAD_2D", flags=(1 << 5) | 4, dst=l1_x, src0=0, src1=0),
        _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), ((k1_tiles * n1_tiles) << 32) | (128 << 16)),
        _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4),
        _enc("TMA_LOAD_2D", flags=0, dst=l1_w1, src0=(off_w1 >> 16), src1=(off_w1 & 0xFFFF)),
        _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (len(b1_blob) << 16)),
        _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (len(b1_blob) << 16) | (n1_tiles * 2)),
        _enc("TMA_LOAD_2D", flags=0, dst=l1_b1, src0=(off_b1 >> 16), src1=(off_b1 & 0xFFFF)),
        _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
        # Also preload W2 & B2 while Layer 1 computes
        _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), ((k2_tiles * n2_tiles) << 32) | (128 << 16)),
        _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4),
        _enc("TMA_LOAD_2D", flags=0, dst=l1_w2, src0=(off_w2 >> 16), src1=(off_w2 & 0xFFFF)),
        _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (len(b2_blob) << 16)),
        _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (len(b2_blob) << 16) | (n2_tiles * 2)),
        _enc("TMA_LOAD_2D", flags=0, dst=l1_b2, src0=(off_b2 >> 16), src1=(off_b2 & 0xFFFF)),
        _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 3),
        # Layer 1 MXU + PPU (Bias + ReLU -> L1_H, cascaded in L1!)
        _enc_cfg(int(CsrId.CSR_MXU_SHAPE), (m_tiles << 28) | (n1_tiles << 14) | k1_tiles),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
        _enc("MXU_GEMM", flags=(1 << 5) | int(DType.INT8), dst=acc0, src0=l1_x, src1=l1_w1),
        _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1),
        _enc_cfg(int(CsrId.CSR_QUANT_0), (shift1 << 32) | (scale1 << 16) | 0),
        _enc_cfg(int(CsrId.CSR_POSTOP_0), (0 << 37) | (0 << 35) | (1 << 32) | (127 << 16) | 0xFF80),
        _enc_cfg(int(CsrId.CSR_PPU_ATTR), (0 << 32) | (h_stride_l << 16)),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=1 << 1),
        _enc("PPU_STORE", flags=(1 << 4) | int(DType.INT8), dst=l1_h, src0=acc0, src1=l1_b1),
        _enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 2),
        # Layer 2 MXU + PPU (Bias + Residual(+L1_X) -> L1_Y)
        _enc_cfg(int(CsrId.CSR_MXU_SHAPE), (m_tiles << 28) | (n2_tiles << 14) | k2_tiles),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=(1 << 2) | (1 << 3)),
        _enc("MXU_GEMM", flags=(1 << 5) | int(DType.INT8), dst=acc1, src0=l1_h, src1=l1_w2),
        _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 4),
        _enc_cfg(int(CsrId.CSR_QUANT_1), (shift2 << 32) | (scale2 << 16) | 0),
        _enc_cfg(int(CsrId.CSR_POSTOP_1), (1 << 37) | (0 << 35) | (0 << 32) | (127 << 16) | 0xFF80),
        _enc_cfg(int(CsrId.CSR_PPU_ATTR), (l1_x << 32) | (y_stride_l << 16) | (1 << 2) | 1),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=1 << 4),
        _enc("PPU_STORE", flags=(1 << 4) | int(DType.INT8), dst=l1_y, src0=acc1, src1=l1_b2),
        _enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 5),
        # Store exact [m, d_out] -> EXT_BASE_5
        _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (m << 32) | (d_out << 16)),
        _enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (d_out << 16) | y_stride_l),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 5),
        _enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=l1_y),
        _enc("HALT", flags=1, dst=0),
    ]
    input_bytes = bytes(v & 0xFF for row in x_q for v in row)
    expected_bytes = bytes(v & 0xFF for row in y_q_ref for v in row)
    cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
    npub_bytes = pack_npub(
        cmd_bytes,
        wgt_bytes=bytes(wgt_buf),
        req_cap_mask=0x1,
        arena_size=4096,
        ext_io_min_bytes=(len(input_bytes), len(expected_bytes), 0),
    )
    fp64_flat = [float(v) for row in y_f for v in row]
    fp64_bytes = struct.pack(f"<{len(fp64_flat)}d", *fp64_flat)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "model.npub").write_bytes(npub_bytes)
    (bundle_dir / "input_0.bin").write_bytes(input_bytes)
    (bundle_dir / "expected_output_0.bin").write_bytes(expected_bytes)
    (bundle_dir / "fp64_reference_0.bin").write_bytes(fp64_bytes)

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "bundle_id": bundle_id,
        "model_name": "2-Layer INT8 MLP + Bias + ReLU + Residual",
        "npub_file": "model.npub",
        "npub_sha256": _sha256(npub_bytes),
        "sku_target": "GEN1_4T",
        "req_cap_mask": "0x0000000000000001",
        "inputs": [
            {
                "name": "x",
                "file": "input_0.bin",
                "sha256": _sha256(input_bytes),
                "ext_base_slot": 4,
                "shape": [m, d_in],
                "dtype": "INT8",
                "layout": "ROW_MAJOR",
                "byte_size": len(input_bytes),
                "scale": s_xy,
                "zero_point": 0,
            }
        ],
        "outputs": [
            {
                "name": "y",
                "expected_file": "expected_output_0.bin",
                "expected_sha256": _sha256(expected_bytes),
                "fp64_ref_file": "fp64_reference_0.bin",
                "ext_base_slot": 5,
                "shape": [m, d_out],
                "dtype": "INT8",
                "layout": "ROW_MAJOR",
                "byte_size": len(expected_bytes),
                "scale": s_xy,
                "zero_point": 0,
            }
        ],
        "acceptance": {
            "bit_exact_ulp": 0,
            "fp64_min_cosine": 0.99,
            "timeout_ms": 5000,
        },
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return load_and_verify_bundle(bundle_dir)


def load_and_verify_bundle(bundle_dir: pathlib.Path) -> BundleManifest:
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    npub_bytes = (bundle_dir / manifest["npub_file"]).read_bytes()
    if _sha256(npub_bytes) != manifest["npub_sha256"]:
        raise ValueError("Bundle npub_sha256 mismatch")
    unpack_npub(npub_bytes)  # Also verifies header & payload CRC32

    in_meta = manifest["inputs"][0]
    in_bytes = (bundle_dir / in_meta["file"]).read_bytes()
    if _sha256(in_bytes) != in_meta["sha256"]:
        raise ValueError("Bundle input_0 sha256 mismatch")

    out_meta = manifest["outputs"][0]
    exp_bytes = (bundle_dir / out_meta["expected_file"]).read_bytes()
    if _sha256(exp_bytes) != out_meta["expected_sha256"]:
        raise ValueError("Bundle expected_output_0 sha256 mismatch")

    fp64_raw = (bundle_dir / out_meta["fp64_ref_file"]).read_bytes()
    fp64_vals = list(struct.unpack(f"<{len(fp64_raw) // 8}d", fp64_raw))
    return BundleManifest(bundle_dir, manifest, npub_bytes, in_bytes, exp_bytes, fp64_vals)


def run_bundle_on_pv(
    bundle: BundleManifest,
    *,
    high_48b_base: int = 0x0001_0000_0000,
) -> Tuple[PvRunResult, bytes]:
    hdr, cmd, wgt, const = unpack_npub(bundle.npub_bytes)
    ddr = PvMemoryModel()
    cmd_paddr = high_48b_base + 0x0000_0000
    base_w = high_48b_base + 0x0010_0000
    base_arena = high_48b_base + 0x0020_0000
    base_in = high_48b_base + 0x0030_0000
    base_out = high_48b_base + 0x0040_0000
    base_const = high_48b_base + 0x0050_0000

    ddr.write_bytes(cmd_paddr, cmd)
    ddr.write_bytes(base_w, wgt)
    if const:
        ddr.write_bytes(base_const, const)
    ddr.write_bytes(base_in, bundle.input_bytes)
    out_len = len(bundle.expected_output_bytes)
    ddr.write_bytes(base_out, bytes([0xDE] * (out_len + 64)))

    pv = PVModel()
    res = pv.run_job(
        ddr,
        cmd_paddr,
        len(cmd),
        [base_w, base_arena, 0, 0, base_in, base_out, base_const, 0],
    )
    out_bytes = ddr.read_bytes(base_out, out_len)
    return res, out_bytes
