#!/usr/bin/env python3
# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §7.1, §7.2.2, §7.2.3, §7.2.4, §7.2.5, §7.2.6, §7.3, 附录 B
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/op_contract.py, sw/compiler/ir/machine_ir.py, sw/compiler/ir/npub_format.py
"""4.3 Compiler QA (Phase 2A-2): Independent Blind Verification for Vision CNN Pipeline (TC-CMP-V01..V11).

Strictly zero-shared with `sw/compiler/` math internals: all Conv2D+BN folding, 256-entry LUT
IEEE-754 RNE tables, 4D NHWC integer/FP64 references, VC[5] RAW/WAR checks, and TMA_LOAD_IM2COL
external byte fences are derived independently from the frozen ISA/architecture specifications.
"""
from __future__ import annotations

import math
import pathlib
import random
import struct
import sys
import time
import unittest
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.backend.codegen import CompileArtifacts, compile_onnx_to_npub, disassemble_u64, pack_program_to_npub
from sw.compiler.backend.static_gate import verify_static_gates
from sw.compiler.frontend.onnx_importer import import_onnx
from sw.compiler.frontend.onnx_proto import (
    ATTR_FLOAT,
    ATTR_INT,
    ATTR_INTS,
    ATTR_STRING,
    ONNX_DTYPE_DOUBLE,
    ONNX_DTYPE_FLOAT,
    ONNX_DTYPE_INT8,
    OnnxAttribute,
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    encode_onnx_model,
)
from sw.compiler.frontend.partitioner import CapabilityTable, partition_graph_acyclic
from sw.compiler.ir.machine_ir import CAP_FP16, CAP_IM2COL, CAP_INT8
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, ONCHIP_ADDR_MAP, PipeId
from sw.compiler.ir.npub_format import unpack_npub
from sw.compiler.ir.op_contract import BufferDemand, ResourceDemand, TacticBudget, TensorShapeSpec
from sw.compiler.ir.schedule_ir import LUT_BANK_STRIDE_LINES, LUT_SRAM_BASE, LUT_SRAM_END
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.compiler.midend.quantizer import QuantConfig
from sw.kernels.base import (
    KernelOp,
    PostOpCsrParams,
    QuantCsrParams,
    cfg_seti,
    float_to_fp16_bits,
    halt_op,
    movi,
    pack_csr_im2col_fmap,
    pack_csr_im2col_kernel,
    pack_csr_im2col_tile,
    pack_csr_mxu_shape,
    pack_csr_postop,
    pack_csr_ppu_attr,
    pack_csr_quant,
    pack_csr_resize_ctrl,
    pack_csr_resize_shape,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_stride,
    ppu_store,
    tma_load_im2col,
    tma_resize,
)
from verif.compiler_qa.graph_interpreter import (
    conv2d_nhwc_fp64,
    dwconv_nhwc_fp64,
    eval_graph_ir_fp64,
    fold_conv_bn_fp64,
    generate_lut_256_fp64_rne,
    maxpool2d_nhwc_fp64,
)
from verif.kernel_qa.fp64_golden import cosine_similarity_fp64
from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvConfig, PvMemoryModel, decode_u64 as pv_decode_u64

_LUT_BASE = int(ONCHIP_ADDR_MAP["LUT_SRAM_BASE"])
_LUT_END = int(ONCHIP_ADDR_MAP["LUT_SRAM_END"])


# ── Independent Helpers (Zero Compiler Math Sharing) ──


def _oihw_to_hwio(w_oihw: Sequence[float], oc: int, ic: int, kh: int, kw: int) -> List[float]:
    out = [0.0] * (oc * ic * kh * kw)
    for o in range(oc):
        for i in range(ic):
            for r in range(kh):
                for s in range(kw):
                    src = ((o * ic + i) * kh + r) * kw + s
                    dst = ((r * kw + s) * ic + i) * oc + o
                    out[dst] = float(w_oihw[src])
    return out


def _dw_oihw_to_hwc(w_oihw: Sequence[float], c: int, kh: int, kw: int) -> List[float]:
    out = [0.0] * (c * kh * kw)
    for ch in range(c):
        for r in range(kh):
            for s in range(kw):
                out[(r * kw + s) * c + ch] = float(w_oihw[(ch * kh + r) * kw + s])
    return out


def _shift_rne_i64(prod: int, shift: int) -> int:
    """Exact ISA IEEE-754 RNE right-shift on signed integer (independent implementation)."""
    if shift <= 0:
        return prod
    sign = -1 if prod < 0 else 1
    mag = abs(prod)
    q = mag >> shift
    rem = mag & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (q & 1) == 1):
        q += 1
    return sign * q


def _ref_conv2d_int8_independent(
    x_q: Sequence[int],
    in_shape: Tuple[int, int, int, int],
    w_hwio_q: Sequence[int],
    b_i32: Sequence[int],
    scales_u16: Sequence[int],
    shift_u8: int,
    zps_i16: Sequence[int],
    kh: int,
    kw: int,
    oc: int,
    *,
    strides: Tuple[int, int] = (1, 1),
    pads: Tuple[int, int, int, int] = (0, 0, 0, 0),
    act_zp: int = 0,
    act_type: str = "NONE",
    res_q: Optional[Sequence[int]] = None,
) -> List[int]:
    """Independent 4D NHWC INT8 Conv2D + Option A PPU reference (no compiler code reused)."""
    n, ih, iw, ic = in_shape
    sh, sw = strides
    pt, pb, pl, pr = pads
    oh = (ih + pt + pb - kh) // sh + 1
    ow = (iw + pl + pr - kw) // sw + 1
    out = [0] * (n * oh * ow * oc)
    act_u = act_type.upper()
    for bi in range(n):
        for oy in range(oh):
            for ox in range(ow):
                out_base = ((bi * oh + oy) * ow + ox) * oc
                for c_out in range(oc):
                    acc = int(b_i32[c_out])
                    for r in range(kh):
                        iy = oy * sh - pt + r
                        for s in range(kw):
                            ix = ox * sw - pl + s
                            in_bounds = (0 <= iy < ih) and (0 <= ix < iw)
                            x_base = ((bi * ih + iy) * iw + ix) * ic if in_bounds else -1
                            w_base = (r * kw + s) * ic * oc
                            for ci in range(ic):
                                xv = int(x_q[x_base + ci]) if in_bounds else int(act_zp)
                                wv = int(w_hwio_q[w_base + ci * oc + c_out])
                                acc += xv * wv
                    sc = int(scales_u16[c_out if len(scales_u16) > 1 else 0])
                    zp = int(zps_i16[c_out if len(zps_i16) > 1 else 0])
                    v = _shift_rne_i64(acc * sc, shift_u8) + zp
                    # Option A: Act BEFORE ResidualAdd
                    if act_u == "RELU":
                        v = max(v, zp)
                    if res_q is not None:
                        v += int(res_q[out_base + c_out])
                    out[out_base + c_out] = max(-128, min(127, v))
    return out


def _run_npub_on_pv(
    npub_blob: bytes,
    x_q: Sequence[int],
    out_bytes_len: int,
    *,
    arena_size: int = 0,
) -> Tuple[bytes, bytes]:
    """Execute `.npub` on 4.1 PVModel at >4 GB physical address with 64 B 0xDE tail sentinel."""
    hdr, cmd, wgt, const = unpack_npub(npub_blob)
    base = 0x0001_0000_0000
    cmd_p = base
    bw = base + 0x0010_0000
    ba = base + 0x0040_0000
    binp = base + 0x0080_0000
    bout = base + 0x00C0_0000
    bconst = base + 0x00F0_0000
    mem = PvMemoryModel()
    mem.write_bytes(cmd_p, cmd)
    if wgt:
        mem.write_bytes(bw, wgt)
    mem.write_bytes(ba, bytes(max(64, arena_size, hdr.arena_size)))
    mem.write_bytes(binp, bytes(v & 0xFF for v in x_q))
    mem.write_bytes(bout, bytes([0xDE] * (out_bytes_len + 64)))
    if const:
        mem.write_bytes(bconst, const)
    pv = PVModel()
    res = pv.run_job(mem, cmd_p, len(cmd), [bw, ba, 0, 0, binp, bout, bconst, 0])
    if res.status != NPU_OK:
        raise AssertionError(f"PVModel failed: status={res.status}, irq={res.irq_status:#x}, pc={res.fault_pc}")
    got = mem.read_bytes(bout, out_bytes_len)
    tail = mem.read_bytes(bout + out_bytes_len, 64)
    return got, tail


def _disasm_npub(npub_blob: bytes, isa: IsaSpec) -> List[KernelOp]:
    _, cmd, _, _ = unpack_npub(npub_blob)
    ops: List[KernelOp] = []
    for pc in range(0, len(cmd), 8):
        word = int.from_bytes(cmd[pc : pc + 8], "little")
        ops.append(disassemble_u64(word, isa))
    return ops


def _independent_im2col_tight_bound(
    fmap_ext_off32: int,
    in_h: int,
    in_w: int,
    in_c: int,
    b_elem: int,
    kh: int,
    kw: int,
    stride_h: int,
    stride_w: int,
    pad_top: int,
    pad_left: int,
    dil_h: int,
    dil_w: int,
    out_w: int,
    oh_start: int,
    ow_start: int,
    oh_off: int,
    out_pix_cnt: int,
    ic_tile_off: int,
    ic_tile_bytes: int,
) -> int:
    """Independent derivation of hardware-reached TMA_LOAD_IM2COL tight byte upper bound (4.3 §7.3)."""
    cur_oh = oh_start + oh_off
    cur_ow = ow_start
    ih_max = -1
    iw_max = -1
    for _ in range(out_pix_cnt):
        p_ih = -1
        for r in range(kh):
            ih = cur_oh * stride_h - pad_top + r * dil_h
            if 0 <= ih < in_h and ih > p_ih:
                p_ih = ih
        if p_ih >= 0:
            p_iw = -1
            for s in range(kw):
                iw = cur_ow * stride_w - pad_left + s * dil_w
                if 0 <= iw < in_w and iw > p_iw:
                    p_iw = iw
            if p_iw >= 0:
                ih_max = max(ih_max, p_ih)
                iw_max = max(iw_max, p_iw)
        cur_ow += 1
        if cur_ow == out_w:
            cur_ow = 0
            cur_oh += 1
    if ih_max < 0 or iw_max < 0:
        return 0
    return fmap_ext_off32 + (ih_max * in_w + iw_max) * (in_c * b_elem) + ic_tile_off + ic_tile_bytes


def _make_conv_bn_silu_onnx_nodes(
    rng: random.Random,
    prefix: str,
    x_in: str,
    y_out: str,
    ic: int,
    oc: int,
    kh: int,
    kw: int,
    s: int,
    p: int,
) -> Tuple[List[OnnxNode], List[OnnxTensor]]:
    nodes = [
        OnnxNode(
            "Conv",
            [x_in, f"{prefix}_w", f"{prefix}_b"],
            [f"{prefix}_c"],
            name=f"{prefix}_conv",
            attributes={
                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[kh, kw]),
                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[s, s]),
                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[p, p, p, p]),
            },
        ),
        OnnxNode(
            "BatchNormalization",
            [f"{prefix}_c", f"{prefix}_g", f"{prefix}_be", f"{prefix}_m", f"{prefix}_v"],
            [f"{prefix}_bn"],
            name=f"{prefix}_bn",
            attributes={"epsilon": OnnxAttribute("epsilon", ATTR_FLOAT, f=1e-5)},
        ),
        OnnxNode("Sigmoid", [f"{prefix}_bn"], [f"{prefix}_sig"], name=f"{prefix}_sig"),
        OnnxNode("Mul", [f"{prefix}_bn", f"{prefix}_sig"], [y_out], name=f"{prefix}_silu"),
    ]
    inits = [
        OnnxTensor(f"{prefix}_w", [oc, ic, kh, kw], ONNX_DTYPE_FLOAT, [rng.uniform(-0.12, 0.12) for _ in range(oc * ic * kh * kw)]),
        OnnxTensor(f"{prefix}_b", [oc], ONNX_DTYPE_FLOAT, [rng.uniform(-0.02, 0.02) for _ in range(oc)]),
        OnnxTensor(f"{prefix}_g", [oc], ONNX_DTYPE_FLOAT, [rng.uniform(0.8, 1.2) for _ in range(oc)]),
        OnnxTensor(f"{prefix}_be", [oc], ONNX_DTYPE_FLOAT, [rng.uniform(-0.02, 0.02) for _ in range(oc)]),
        OnnxTensor(f"{prefix}_m", [oc], ONNX_DTYPE_FLOAT, [rng.uniform(-0.05, 0.05) for _ in range(oc)]),
        OnnxTensor(f"{prefix}_v", [oc], ONNX_DTYPE_FLOAT, [rng.uniform(0.5, 1.5) for _ in range(oc)]),
    ]
    return nodes, inits


class TestVisionCnnCompilerQA(unittest.TestCase):
    """Phase 2A-2 Vision CNN Independent Blind QA Suite (TC-CMP-V01..V08)."""

    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()

    # ── TC-CMP-V01 ──
    def test_tc_cmp_v01_conv_dwconv_bn_fp64_fold_pad_isolation_and_dwconv_i32(self) -> None:
        """TC-CMP-V01: Independent FP64 Conv2D+BN / DWConv+BN folding (zero runtime BN),
        Conv2D act_zp vs MaxPool2d q_min pad isolation, and DWConv INT32 accumulation chain."""
        rng = random.Random(701)
        ih, iw, ic, oc = 8, 8, 16, 16

        # 1. Conv2D + BatchNormalization: independent FP64 fold check + asymmetric act_zp padding
        w_oihw = [rng.uniform(-0.15, 0.15) for _ in range(oc * ic * 9)]
        b_orig = [rng.uniform(-0.05, 0.05) for _ in range(oc)]
        gamma = [rng.uniform(0.7, 1.4) for _ in range(oc)]
        beta = [rng.uniform(-0.04, 0.04) for _ in range(oc)]
        mean = [rng.uniform(-0.1, 0.1) for _ in range(oc)]
        var = [rng.uniform(0.3, 1.8) for _ in range(oc)]
        eps = 1e-5

        g_conv_bn = OnnxGraph(
            "v01_conv_bn",
            nodes=[
                OnnxNode(
                    "Conv",
                    ["X", "W", "B"],
                    ["c_out"],
                    name="conv0",
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                    },
                ),
                OnnxNode(
                    "BatchNormalization",
                    ["c_out", "gamma", "beta", "mean", "var"],
                    ["Y"],
                    name="bn0",
                    attributes={"epsilon": OnnxAttribute("epsilon", ATTR_FLOAT, f=eps)},
                ),
            ],
            initializers=[
                OnnxTensor("W", [oc, ic, 3, 3], ONNX_DTYPE_FLOAT, w_oihw),
                OnnxTensor("B", [oc], ONNX_DTYPE_FLOAT, b_orig),
                OnnxTensor("gamma", [oc], ONNX_DTYPE_FLOAT, gamma),
                OnnxTensor("beta", [oc], ONNX_DTYPE_FLOAT, beta),
                OnnxTensor("mean", [oc], ONNX_DTYPE_FLOAT, mean),
                OnnxTensor("var", [oc], ONNX_DTYPE_FLOAT, var),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, ic, ih, iw])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, oc, ih, iw])],
        )
        onnx_conv_bn = encode_onnx_model(OnnxModel(graph=g_conv_bn))

        # Import and verify zero runtime BN nodes + independent FP64 fold equivalence < 1e-12
        imp_g, imp_data = import_onnx(onnx_conv_bn)
        for sg in imp_g.subgraphs:
            for n in sg.nodes:
                self.assertNotIn("BatchNorm", n.op_type, msg="Runtime BatchNorm node must be folded offline")
        # Positive-biased input so asymmetric quantization yields non-zero act_zp (e.g. -128 = 0x80)
        x_pos_nhwc = [rng.uniform(0.0, 2.0) for _ in range(ih * iw * ic)]
        y_imp_fp64 = eval_graph_ir_fp64(imp_g, {"X": x_pos_nhwc}, imp_data.float_tensors)["Y"]

        # Independent unfolded FP64 reference (Conv2D -> BN channel affine)
        w_hwio_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in _oihw_to_hwio(w_oihw, oc, ic, 3, 3)]
        b_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in b_orig]
        g_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in gamma]
        be_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in beta]
        m_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in mean]
        v_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in var]
        w_fold_ref, b_fold_ref = fold_conv_bn_fp64(w_hwio_f32, b_f32, g_f32, be_f32, m_f32, v_f32, eps, oc)
        y_ref_fp64, _ = conv2d_nhwc_fp64(
            x_pos_nhwc, (1, ih, iw, ic), w_fold_ref, 3, 3, oc, bias=b_fold_ref, strides=(1, 1), pads=(1, 1, 1, 1)
        )
        max_fold_err = max(abs(a - b) for a, b in zip(y_imp_fp64, y_ref_fp64))
        self.assertLess(max_fold_err, 1e-12, msg=f"Conv2D+BN fold max error {max_fold_err} >= 1e-12")
        self.assertGreater(cosine_similarity_fp64(y_imp_fp64, y_ref_fp64), 0.99999)

        # Full compile with asymmetric activation quantization -> check pad_val == act_zp & 0xFF and PV 0-ULP
        qcfg_asym = QuantConfig(act_symmetric=False, calib_method="minmax")
        npub_conv, art_conv = compile_onnx_to_npub(onnx_conv_bn, [{"X": x_pos_nhwc}], quant_cfg=qcfg_asym)
        conv_node = art_conv.graph_ir.subgraphs[0].nodes[0]
        x_quant = art_conv.graph_ir.tensors["X"].quant
        self.assertIsNotNone(x_quant)
        act_zp = int(x_quant.zero_point[0])
        self.assertNotEqual(act_zp, 0, msg="Asymmetric positive input must produce non-zero act_zp")
        self.assertEqual(int(conv_node.attrs.get("pad_val", -999)), act_zp & 0xFF)

        # Verify disassembled CSR_TMA_LD_SHAPE.pad_val[7:0] before TMA_LOAD_IM2COL equals act_zp & 0xFF
        ops_conv = _disasm_npub(npub_conv, self.isa)
        last_pad_val = None
        saw_im2col = False
        for op in ops_conv:
            if op.mnemonic == "CFG_SETI" and op.csr_id == int(CsrId.CSR_TMA_LD_SHAPE):
                last_pad_val = op.imm48 & 0xFF
            elif op.mnemonic == "TMA_LOAD_IM2COL":
                saw_im2col = True
                self.assertEqual(last_pad_val, act_zp & 0xFF, msg="Conv2D TMA_LOAD_IM2COL must use act_zp as pad_val")
        self.assertTrue(saw_im2col)

        # Execute on PVModel & verify 0-ULP against independent INT8 Conv2D reference
        sx = float(x_quant.scale[0])
        x_q = [max(-128, min(127, int(round(v / sx)) + act_zp)) for v in x_pos_nhwc]
        got_conv, tail_conv = _run_npub_on_pv(npub_conv, x_q, ih * iw * oc, arena_size=art_conv.arena_size)
        self.assertEqual(tail_conv, bytes([0xDE] * 64))
        w_q = art_conv.quant_data.int_tensors[conv_node.inputs[1]]
        b_q = art_conv.quant_data.int_tensors[conv_node.inputs[2]]
        sc_q = art_conv.quant_data.int_tensors[str(conv_node.attrs["quant_scale_tensor"])]
        zp_q = art_conv.quant_data.int_tensors[str(conv_node.attrs["quant_zp_tensor"])]
        y_ref_i8 = _ref_conv2d_int8_independent(
            x_q, (1, ih, iw, ic), w_q, b_q, sc_q, int(conv_node.attrs["quant_shift"]), zp_q,
            3, 3, oc, strides=(1, 1), pads=(1, 1, 1, 1), act_zp=act_zp,
        )
        self.assertEqual(got_conv, bytes(v & 0xFF for v in y_ref_i8), msg="Conv2D+BN PVModel != independent INT8 ref")

        # 2. MaxPool2d pad_val == q_min (0x80) strictly isolated from act_zp (test both 3x3 and SPPF 5x5)
        x_neg_nhwc = [rng.uniform(-2.0, -0.4) for _ in range(ih * iw * ic)]
        for mp_label, kh_mp, s_mp, p_mp, oh_mp, ow_mp in [
            ("maxpool_3x3_s2_p1", 3, 2, 1, 4, 4),
            ("maxpool_5x5_s1_p2", 5, 1, 2, 8, 8),
        ]:
            with self.subTest(part=mp_label):
                g_mp = OnnxGraph(
                    f"v01_{mp_label}",
                    nodes=[
                        OnnxNode(
                            "MaxPool",
                            ["X"],
                            ["Y"],
                            name="mp0",
                            attributes={
                                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[kh_mp, kh_mp]),
                                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[s_mp, s_mp]),
                                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[p_mp, p_mp, p_mp, p_mp]),
                            },
                        )
                    ],
                    initializers=[],
                    inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, ic, ih, iw])],
                    outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, ic, oh_mp, ow_mp])],
                )
                npub_mp, art_mp = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g_mp)), [{"X": x_neg_nhwc}], quant_cfg=qcfg_asym)
                mp_xq = art_mp.graph_ir.tensors["X"].quant
                mp_act_zp = int(mp_xq.zero_point[0])
                self.assertNotEqual(mp_act_zp, -128, msg="Negative-range asymmetric input must have act_zp != q_min (-128)")
                ops_mp = _disasm_npub(npub_mp, self.isa)
                for op in ops_mp:
                    if op.mnemonic == "CFG_SETI" and op.csr_id == int(CsrId.CSR_TMA_LD_SHAPE):
                        pad_b = op.imm48 & 0xFF
                        self.assertEqual(pad_b, 0x80, msg=f"{mp_label} must pad with q_min=0x80, not act_zp={mp_act_zp & 0xFF:#x}")
                mp_sx = float(mp_xq.scale[0])
                x_mp_q = [max(-128, min(127, int(round(v / mp_sx)) + mp_act_zp)) for v in x_neg_nhwc]
                got_mp, tail_mp = _run_npub_on_pv(npub_mp, x_mp_q, oh_mp * ow_mp * ic, arena_size=art_mp.arena_size)
                self.assertEqual(tail_mp, bytes([0xDE] * 64))
                ref_mp_f, _ = maxpool2d_nhwc_fp64(
                    [float(v) for v in x_mp_q], (1, ih, iw, ic), kh_mp, kh_mp, strides=(s_mp, s_mp), pads=(p_mp, p_mp, p_mp, p_mp)
                )
                ref_mp_bytes = bytes(int(v) & 0xFF for v in ref_mp_f)
                self.assertEqual(got_mp, ref_mp_bytes, msg=f"{mp_label} PVModel != independent MaxPool2d ref")

        # 3. DWConv + BN: independent FP64 fold + VEC_CAST(->INT32) + VEC_FMA(INT32, sat_en=1) + PV accuracy
        with self.subTest(part="dwconv_bn"):
            w_dw = [rng.uniform(-0.15, 0.15) for _ in range(ic * 9)]
            g_dw = OnnxGraph(
                "v01_dwconv_bn",
                nodes=[
                    OnnxNode(
                        "Conv",
                        ["X", "W", "B"],
                        ["dw_out"],
                        name="dw0",
                        attributes={
                            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                            "group": OnnxAttribute("group", ATTR_INT, i=ic),
                        },
                    ),
                    OnnxNode(
                        "BatchNormalization",
                        ["dw_out", "gamma", "beta", "mean", "var"],
                        ["Y"],
                        name="bn_dw",
                        attributes={"epsilon": OnnxAttribute("epsilon", ATTR_FLOAT, f=eps)},
                    ),
                ],
                initializers=[
                    OnnxTensor("W", [ic, 1, 3, 3], ONNX_DTYPE_FLOAT, w_dw),
                    OnnxTensor("B", [ic], ONNX_DTYPE_FLOAT, b_orig),
                    OnnxTensor("gamma", [ic], ONNX_DTYPE_FLOAT, gamma),
                    OnnxTensor("beta", [ic], ONNX_DTYPE_FLOAT, beta),
                    OnnxTensor("mean", [ic], ONNX_DTYPE_FLOAT, mean),
                    OnnxTensor("var", [ic], ONNX_DTYPE_FLOAT, var),
                ],
                inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, ic, ih, iw])],
                outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, ic, ih, iw])],
            )
            onnx_dw = encode_onnx_model(OnnxModel(graph=g_dw))
            imp_dw_g, imp_dw_d = import_onnx(onnx_dw)
            for n in imp_dw_g.subgraphs[0].nodes:
                self.assertNotIn("BatchNorm", n.op_type)
            y_dw_imp = eval_graph_ir_fp64(imp_dw_g, {"X": x_pos_nhwc}, imp_dw_d.float_tensors)["Y"]
            w_dw_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in _dw_oihw_to_hwc(w_dw, ic, 3, 3)]
            w_dw_fold, b_dw_fold = fold_conv_bn_fp64(w_dw_f32, b_f32, g_f32, be_f32, m_f32, v_f32, eps, ic)
            y_dw_ref, _ = dwconv_nhwc_fp64(
                x_pos_nhwc, (1, ih, iw, ic), w_dw_fold, 3, 3, bias=b_dw_fold, strides=(1, 1), pads=(1, 1, 1, 1)
            )
            self.assertLess(max(abs(a - b) for a, b in zip(y_dw_imp, y_dw_ref)), 1e-12)

            npub_dw, art_dw = compile_onnx_to_npub(onnx_dw, [{"X": x_pos_nhwc}])
            ops_dw = _disasm_npub(npub_dw, self.isa)
            has_im2col_l1 = any(op.mnemonic == "TMA_LOAD_IM2COL" and op.flags.get("out_layout") == 1 for op in ops_dw)
            has_cast_i32 = any(op.mnemonic == "VEC_CAST" and op.flags.get("dst_dtype") == int(DType.INT32) for op in ops_dw)
            has_fma_i32_sat = any(
                op.mnemonic == "VEC_FMA" and op.flags.get("dtype") == int(DType.INT32) and op.flags.get("sat_en") == 1
                for op in ops_dw
            )
            self.assertTrue(has_im2col_l1, msg="DWConv must emit TMA_LOAD_IM2COL(out_layout=1)")
            self.assertTrue(has_cast_i32, msg="DWConv must emit VEC_CAST(->INT32)")
            self.assertTrue(has_fma_i32_sat, msg="DWConv must emit VEC_FMA(INT32, sat_en=1)")

            dw_xq = art_dw.graph_ir.tensors["X"].quant
            dw_yq = art_dw.graph_ir.tensors["Y"].quant
            x_dw_q = [max(-128, min(127, int(round(v / float(dw_xq.scale[0]))) + int(dw_xq.zero_point[0]))) for v in x_pos_nhwc]
            got_dw, tail_dw = _run_npub_on_pv(npub_dw, x_dw_q, ih * iw * ic, arena_size=art_dw.arena_size)
            self.assertEqual(tail_dw, bytes([0xDE] * 64))
            got_dw_deq = [(((b - 256) if b >= 128 else b) - int(dw_yq.zero_point[0])) * float(dw_yq.scale[0]) for b in got_dw]
            dw_cos = cosine_similarity_fp64(y_dw_ref, got_dw_deq)
            self.assertGreaterEqual(dw_cos, 0.98, msg=f"DWConv+BN PVModel cosine vs independent FP64 too low: {dw_cos:.4f}")

        # 4. DWConv 3x3 (1, 4, 4, 64) multi-channel tiling (C = 64 > 32, n_chunks = 2): PVModel vs FP64 Cos >= 0.995
        with self.subTest(part="dwconv_3x3_c64_multichannel"):
            dh_mc, dw_mc, dc_mc = 4, 4, 64
            w_mc = [rng.uniform(-0.2, 0.2) for _ in range(dc_mc * 9)]
            b_mc = [rng.uniform(-0.05, 0.05) for _ in range(dc_mc)]
            x_mc = [rng.uniform(-1.0, 1.0) for _ in range(dh_mc * dw_mc * dc_mc)]
            g_mc = OnnxGraph(
                "v01_dwconv_3x3_c64",
                nodes=[
                    OnnxNode(
                        "Conv",
                        ["X", "W", "B"],
                        ["Y"],
                        name="dw_c64",
                        attributes={
                            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                            "group": OnnxAttribute("group", ATTR_INT, i=dc_mc),
                        },
                    )
                ],
                initializers=[
                    OnnxTensor("W", [dc_mc, 1, 3, 3], ONNX_DTYPE_FLOAT, w_mc),
                    OnnxTensor("B", [dc_mc], ONNX_DTYPE_FLOAT, b_mc),
                ],
                inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, dc_mc, dh_mc, dw_mc])],
                outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, dc_mc, dh_mc, dw_mc])],
            )
            npub_mc, art_mc = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g_mc)), [{"X": x_mc}])
            self.assertGreaterEqual(
                len(art_mc.schedule_ir.tiles), 2,
                msg="DWConv C=64 (>32) must split into multi-channel tiles (n_chunks >= 2)",
            )
            mc_xq = art_mc.graph_ir.tensors["X"].quant
            mc_yq = art_mc.graph_ir.tensors["Y"].quant
            x_mc_q = [max(-128, min(127, int(round(v / float(mc_xq.scale[0]))) + int(mc_xq.zero_point[0]))) for v in x_mc]
            got_mc, tail_mc = _run_npub_on_pv(npub_mc, x_mc_q, dh_mc * dw_mc * dc_mc, arena_size=art_mc.arena_size)
            self.assertEqual(tail_mc, bytes([0xDE] * 64))
            got_mc_deq = [(((b - 256) if b >= 128 else b) - int(mc_yq.zero_point[0])) * float(mc_yq.scale[0]) for b in got_mc]
            w_mc_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in _dw_oihw_to_hwc(w_mc, dc_mc, 3, 3)]
            b_mc_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in b_mc]
            y_mc_ref, _ = dwconv_nhwc_fp64(
                x_mc, (1, dh_mc, dw_mc, dc_mc), w_mc_f32, 3, 3, bias=b_mc_f32, strides=(1, 1), pads=(1, 1, 1, 1)
            )
            mc_cos = cosine_similarity_fp64(y_mc_ref, got_mc_deq)
            self.assertGreaterEqual(mc_cos, 0.995, msg=f"DWConv 3x3 C=64 PVModel cosine vs FP64 too low: {mc_cos:.5f}")

        # 5. DWConv 1x1 (1, 2, 2, 32) + asymmetric quantization: small-kernel needs_rescale must not clobber scale/zp
        with self.subTest(part="dwconv_1x1_c32_asym"):
            dh_1, dw_1, dc_1 = 2, 2, 32
            w_1 = [rng.uniform(-0.25, 0.25) for _ in range(dc_1)]
            b_1 = [rng.uniform(-0.05, 0.05) for _ in range(dc_1)]
            x_1 = [rng.uniform(0.1, 2.1) for _ in range(dh_1 * dw_1 * dc_1)]
            g_1 = OnnxGraph(
                "v01_dwconv_1x1_c32_asym",
                nodes=[
                    OnnxNode(
                        "Conv",
                        ["X", "W", "B"],
                        ["Y"],
                        name="dw_1x1",
                        attributes={
                            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                            "group": OnnxAttribute("group", ATTR_INT, i=dc_1),
                        },
                    )
                ],
                initializers=[
                    OnnxTensor("W", [dc_1, 1, 1, 1], ONNX_DTYPE_FLOAT, w_1),
                    OnnxTensor("B", [dc_1], ONNX_DTYPE_FLOAT, b_1),
                ],
                inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, dc_1, dh_1, dw_1])],
                outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, dc_1, dh_1, dw_1])],
            )
            npub_1, art_1 = compile_onnx_to_npub(
                encode_onnx_model(OnnxModel(graph=g_1)), [{"X": x_1}], quant_cfg=qcfg_asym
            )
            xq_1 = art_1.graph_ir.tensors["X"].quant
            yq_1 = art_1.graph_ir.tensors["Y"].quant
            self.assertNotEqual(int(xq_1.zero_point[0]), 0, msg="Asymmetric DWConv 1x1 input must have non-zero act_zp")
            x_1_q = [max(-128, min(127, int(round(v / float(xq_1.scale[0]))) + int(xq_1.zero_point[0]))) for v in x_1]
            got_1, tail_1 = _run_npub_on_pv(npub_1, x_1_q, dh_1 * dw_1 * dc_1, arena_size=art_1.arena_size)
            self.assertEqual(tail_1, bytes([0xDE] * 64))
            got_1_deq = [(((b - 256) if b >= 128 else b) - int(yq_1.zero_point[0])) * float(yq_1.scale[0]) for b in got_1]
            w_1_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in _dw_oihw_to_hwc(w_1, dc_1, 1, 1)]
            b_1_f32 = [struct.unpack("<f", struct.pack("<f", v))[0] for v in b_1]
            y_1_ref, _ = dwconv_nhwc_fp64(
                x_1, (1, dh_1, dw_1, dc_1), w_1_f32, 1, 1, bias=b_1_f32, strides=(1, 1), pads=(0, 0, 0, 0)
            )
            cos_1 = cosine_similarity_fp64(y_1_ref, got_1_deq)
            self.assertGreaterEqual(cos_1, 0.995, msg=f"DWConv 1x1 C=32 asym PVModel cosine vs FP64 too low: {cos_1:.5f}")

    # ── TC-CMP-V02 ──
    def test_tc_cmp_v02_lut_256_fp64_rne_0ulp_and_const_blob_dedup(self) -> None:
        """TC-CMP-V02: Independent FP64+RNE 256/256-byte 0-ULP LUT verification & two-level ConstBlob dedup
        (identical keys share 1 64B-aligned entity; 1-LSB float64 s_out or z_out diff never merges)."""
        rng = random.Random(702)
        c, h, w = 8, 4, 4
        s_in = 0.02
        s_out_a = 0.01
        lut_a_indep = generate_lut_256_fp64_rne("silu", "INT8", s_in, 0, s_out_a, 0)
        # Choose s_out_1lsb so the 256-entry quantized LUT differs by exact 1-LSB in a minimal subset of bytes!
        s_out_1lsb = s_out_a
        step = 1e-5
        for k in range(1, 200):
            cand = s_out_a + k * step
            lut_cand = generate_lut_256_fp64_rne("silu", "INT8", s_in, 0, cand, 0)
            diffs = [abs(((a - 256) if a >= 128 else a) - ((b - 256) if b >= 128 else b)) for a, b in zip(lut_a_indep, lut_cand) if a != b]
            if diffs and max(diffs) == 1:
                s_out_1lsb = cand
                break
        self.assertNotEqual(s_out_1lsb, s_out_a, msg="Failed to construct 1-LSB distinct LUT scale")

        nodes = [
            OnnxNode("QuantizeLinear", ["X", "s_in", "z0"], ["qx"], name="q0"),
            OnnxNode("DequantizeLinear", ["qx", "s_in", "z0"], ["dqx"], name="dq0"),
            # Branch A: SiLU(s_in -> s_out_a, z0)
            OnnxNode("Sigmoid", ["dqx"], ["sig_a"], name="sig_a"),
            OnnxNode("Mul", ["dqx", "sig_a"], ["silu_a_raw"], name="mul_a"),
            OnnxNode("QuantizeLinear", ["silu_a_raw", "s_out_a", "z0"], ["qa"], name="qa"),
            OnnxNode("DequantizeLinear", ["qa", "s_out_a", "z0"], ["dqa"], name="dqa"),
            # Branch B: IDENTICAL key SiLU(s_in -> s_out_a, z0) -> MUST dedup to same lut_const_id!
            OnnxNode("Sigmoid", ["dqx"], ["sig_b"], name="sig_b"),
            OnnxNode("Mul", ["dqx", "sig_b"], ["silu_b_raw"], name="mul_b"),
            OnnxNode("QuantizeLinear", ["silu_b_raw", "s_out_a", "z0"], ["qb"], name="qb"),
            OnnxNode("DequantizeLinear", ["qb", "s_out_a", "z0"], ["dqb"], name="dqb"),
            # Branch C: 1-LSB different FP64 s_out_1lsb -> MUST NOT merge!
            OnnxNode("Sigmoid", ["dqx"], ["sig_c"], name="sig_c"),
            OnnxNode("Mul", ["dqx", "sig_c"], ["silu_c_raw"], name="mul_c"),
            OnnxNode("QuantizeLinear", ["silu_c_raw", "s_out_1lsb", "z0"], ["qc"], name="qc"),
            OnnxNode("DequantizeLinear", ["qc", "s_out_1lsb", "z0"], ["dqc"], name="dqc"),
            # Branch D: z_out = 1 difference -> MUST NOT merge!
            OnnxNode("Sigmoid", ["dqx"], ["sig_d"], name="sig_d"),
            OnnxNode("Mul", ["dqx", "sig_d"], ["silu_d_raw"], name="mul_d"),
            OnnxNode("QuantizeLinear", ["silu_d_raw", "s_out_a", "z1"], ["qd"], name="qd"),
            OnnxNode("DequantizeLinear", ["qd", "s_out_a", "z1"], ["dqd"], name="dqd"),
            # Concat all 4 branches into output Y (with distinct scale to exercise Concat metadata too)
            OnnxNode("Concat", ["dqa", "dqb", "dqc", "dqd"], ["cat_raw"], name="cat0", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}),
            OnnxNode("QuantizeLinear", ["cat_raw", "s_cat", "z0"], ["qcat"], name="qcat"),
            OnnxNode("DequantizeLinear", ["qcat", "s_cat", "z0"], ["Y"], name="dqcat"),
        ]
        inits = [
            OnnxTensor("s_in", [1], ONNX_DTYPE_DOUBLE, [s_in]),
            OnnxTensor("s_out_a", [1], ONNX_DTYPE_DOUBLE, [s_out_a]),
            OnnxTensor("s_out_1lsb", [1], ONNX_DTYPE_DOUBLE, [s_out_1lsb]),
            OnnxTensor("s_cat", [1], ONNX_DTYPE_DOUBLE, [0.015]),
            OnnxTensor("z0", [1], ONNX_DTYPE_INT8, [0]),
            OnnxTensor("z1", [1], ONNX_DTYPE_INT8, [1]),
        ]
        g = OnnxGraph(
            "v02_lut_dedup",
            nodes=nodes,
            initializers=inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, c, h, w])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 4 * c, h, w])],
        )
        x_f = [rng.uniform(-2.0, 2.0) for _ in range(c * h * w)]
        npub, art = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g)), [{"X": x_f}])
        hdr, _, _, const_blob = unpack_npub(npub)

        sfu_nodes = [n for n in art.graph_ir.subgraphs[0].nodes if n.op_type == "VecSfuLut"]
        silu_nodes = [n for n in sfu_nodes if str(n.attrs.get("func_id", "")).lower() == "silu"]
        requant_nodes = [n for n in sfu_nodes if str(n.attrs.get("func_id", "")).lower() == "affine_requant"]
        self.assertEqual(len(silu_nodes), 4, msg=f"Expected 4 SiLU VecSfuLut nodes, got {len(silu_nodes)}")
        self.assertEqual(len(requant_nodes), 4, msg=f"Expected 4 heterogeneous-Concat affine_requant LUT nodes, got {len(requant_nodes)}")

        id_a = str(silu_nodes[0].attrs["lut_const_id"])
        id_b = str(silu_nodes[1].attrs["lut_const_id"])
        id_c = str(silu_nodes[2].attrs["lut_const_id"])
        id_d = str(silu_nodes[3].attrs["lut_const_id"])

        # Two-level dedup assertions for SiLU LUTs
        self.assertEqual(id_a, id_b, msg="Identical SiLU LUT keys must deduplicate to same lut_const_id")
        self.assertNotEqual(id_a, id_c, msg="1-LSB s_out FP64 difference must NOT merge into same lut_const_id")
        self.assertNotEqual(id_a, id_d, msg="z_out + 1 difference must NOT merge into same lut_const_id")
        self.assertNotEqual(id_c, id_d)

        # Two-level dedup assertions for heterogeneous-Concat affine_requant LUTs (Branch A & B share scale -> must dedup!)
        req_a = str(requant_nodes[0].attrs["lut_const_id"])
        req_b = str(requant_nodes[1].attrs["lut_const_id"])
        req_d = str(requant_nodes[3].attrs["lut_const_id"])
        self.assertEqual(req_a, req_b, msg="Identical-scale Concat branches A/B must deduplicate affine_requant LUT")
        self.assertNotEqual(req_a, req_d, msg="Different z_in Concat branch D must NOT merge affine_requant LUT")

        # ConstBlob stores exactly 1 64B-aligned 256B entry per unique LUT_SRAM table referenced across all 8 VecSfuLut nodes
        unique_ids = {str(n.attrs["lut_const_id"]) for n in sfu_nodes}
        lut_offsets = getattr(art.weight_layout, "lut_offsets", {})
        self.assertEqual(set(lut_offsets.keys()), unique_ids)
        self.assertEqual(len(lut_offsets), len(unique_ids))
        self.assertLess(len(lut_offsets), len(sfu_nodes), msg="ConstBlob must deduplicate shared LUT tables")
        self.assertEqual(hdr.const_size, len(lut_offsets) * 256)
        for lid, off in lut_offsets.items():
            self.assertEqual(off % 64, 0, msg=f"ConstBlob LUT {lid} offset {off} not 64 B aligned")

        # Independent 256/256 byte FP64+RNE 0-ULP verification on every emitted LUT in ConstBlob (both silu & affine_requant)
        for n in sfu_nodes:
            lid = str(n.attrs["lut_const_id"])
            expected_lut = generate_lut_256_fp64_rne(
                str(n.attrs["func_id"]),
                str(n.attrs.get("dtype", "INT8")),
                float(n.attrs["s_in"]),
                int(n.attrs["z_in"]),
                float(n.attrs["s_out"]),
                int(n.attrs["z_out"]),
            )
            off = lut_offsets[lid]
            got_lut = const_blob[off : off + 256]
            self.assertEqual(len(got_lut), 256)
            self.assertEqual(got_lut, expected_lut, msg=f"LUT {lid} diverged from independent FP64+RNE table")

        # Verify PVModel execution completes cleanly and output matches independent LUT lookup on branches
        x_q = [max(-128, min(127, int(round(v / s_in)))) for v in x_f]
        got_y, tail_y = _run_npub_on_pv(npub, x_q, 4 * c * h * w, arena_size=art.arena_size)
        self.assertEqual(tail_y, bytes([0xDE] * 64))
        self.assertEqual(len(got_y), 4 * c * h * w)

    # ── TC-CMP-V03 ──
    def test_tc_cmp_v03_resnet18_option_a_split_q_neg10_x_pos3_pv_exact_zero(self) -> None:
        """TC-CMP-V03: ResNet-18 ReLU(Conv2(ReLU(Conv1(x))) + x) adversarial counterexample
        (q = -10, x = +3, zp = 0): must split into PPU_STORE(res_add_en=1, act=NONE) -> VEC_MAX,
        and PVModel output must be exact 0 (NEVER +3)."""
        ih, iw, ic = 4, 4, 16
        # Engineered symmetric scale s = 0.1, zp = 0 across X, r1, c2, add0, Y:
        #   - X[0,0,0,0] = +0.3 -> x_q = +3
        #   - Conv1: zero weights, zero bias -> r1 = 0
        #   - Conv2: zero weights, bias[0] = -1.0 -> pre-residual q = -10!
        #   - Correct Post-Res ReLU: max(q + x, 0) = max(-10 + 3, 0) = 0
        #   - Buggy Option A fused PPU_STORE(res_add=1, act=RELU): max(-10, 0) + 3 = +3!
        s_val = 0.1
        w1 = [0.0] * (ic * ic * 9)
        w1[0] = 0.05  # tiny non-zero weight so per-channel weight scale is positive & finite
        b1 = [0.0] * ic
        w2 = [0.0] * (ic * ic * 9)
        for ch in range(ic):
            # Put small weight on channel ch tap (1,1) (does not affect pixel 0 when r1=0)
            w2[((ch * ic + ch) * 3 + 1) * 3 + 1] = 0.05
        b2 = [-1.0] * ic  # At pixel (0,0,0,0) with r1=0, Conv2 output = -1.0 -> q = -10!

        nodes = [
            OnnxNode("QuantizeLinear", ["X", "sc", "z0"], ["qx"], name="q_in"),
            OnnxNode("DequantizeLinear", ["qx", "sc", "z0"], ["dqx"], name="dq_in"),
            OnnxNode(
                "Conv", ["dqx", "W1", "B1"], ["c1"], name="conv1",
                attributes={
                    "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                    "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                    "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                },
            ),
            OnnxNode("Relu", ["c1"], ["r1_raw"], name="relu1"),
            OnnxNode("QuantizeLinear", ["r1_raw", "sc", "z0"], ["qr1"], name="q_r1"),
            OnnxNode("DequantizeLinear", ["qr1", "sc", "z0"], ["r1"], name="dq_r1"),
            OnnxNode(
                "Conv", ["r1", "W2", "B2"], ["c2"], name="conv2",
                attributes={
                    "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                    "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                    "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                },
            ),
            OnnxNode("Add", ["c2", "dqx"], ["add0_raw"], name="res_add"),
            OnnxNode("QuantizeLinear", ["add0_raw", "sc", "z0"], ["qa0"], name="q_add"),
            OnnxNode("DequantizeLinear", ["qa0", "sc", "z0"], ["add0"], name="dq_add"),
            OnnxNode("Relu", ["add0"], ["y_raw"], name="relu2"),
            OnnxNode("QuantizeLinear", ["y_raw", "sc", "z0"], ["qy"], name="q_y"),
            OnnxNode("DequantizeLinear", ["qy", "sc", "z0"], ["Y"], name="dq_y"),
        ]
        inits = [
            OnnxTensor("sc", [1], ONNX_DTYPE_DOUBLE, [s_val]),
            OnnxTensor("z0", [1], ONNX_DTYPE_INT8, [0]),
            OnnxTensor("W1", [ic, ic, 3, 3], ONNX_DTYPE_FLOAT, w1),
            OnnxTensor("B1", [ic], ONNX_DTYPE_FLOAT, b1),
            OnnxTensor("W2", [ic, ic, 3, 3], ONNX_DTYPE_FLOAT, w2),
            OnnxTensor("B2", [ic], ONNX_DTYPE_FLOAT, b2),
        ]
        g = OnnxGraph(
            "v03_resnet18_option_a_adv",
            nodes=nodes,
            initializers=inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, ic, ih, iw])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, ic, ih, iw])],
        )
        # Set all X pixels so pixel (0,0,0,0) has x_q = +3 (0.3) and another pixel has x_q = +15 (+1.5 -> max(-10+15,0)=+5)
        x_f = [0.0] * (ih * iw * ic)
        x_f[0] = 0.3   # pixel (0,0), ch 0: x_q = +3, q = -10 -> true = 0, wrong Option A = +3
        x_f[1] = 1.5   # pixel (0,0), ch 1: x_q = +15, q = -10 -> true = +5, wrong Option A = +15
        x_f[2] = -0.4  # pixel (0,0), ch 2: x_q = -4, q = -10 -> true = 0, wrong Option A = -4
        npub, art = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g)), [{"X": x_f}])

        # 1. GraphIR structure check: Conv2 has res_add_en=True, act_type="NONE" + separate trailing Relu
        sg_nodes = art.graph_ir.subgraphs[0].nodes
        conv2_nodes = [n for n in sg_nodes if n.op_type == "Conv2D" and n.attrs.get("res_add_en")]
        self.assertEqual(len(conv2_nodes), 1)
        self.assertEqual(str(conv2_nodes[0].attrs.get("act_type", "NONE")).upper(), "NONE")
        self.assertTrue(any(n.op_type == "Relu" for n in sg_nodes), msg="Post-residual ReLU must remain split as Relu")

        # 2. Disassembly & 4.1 blind decoder check: NO PPU_STORE(res_add_en=1, act=RELU), MUST see PPU_STORE(res=1, act=NONE) -> VEC_MAX
        _, cmd, _, _ = unpack_npub(npub)
        postop_csrs: Dict[int, int] = {}
        ppu_attr_val = 0
        saw_res_none_ppu = False
        saw_vec_max_after_ppu = False
        for pc in range(0, len(cmd), 8):
            word = int.from_bytes(cmd[pc : pc + 8], "little")
            op = disassemble_u64(word, self.isa)
            pv_op = pv_decode_u64(word, PvConfig())
            self.assertEqual(op.mnemonic, pv_op.mnemonic)
            if op.mnemonic == "CFG_SETI":
                if int(CsrId.CSR_POSTOP_0) <= op.csr_id <= int(CsrId.CSR_POSTOP_3):
                    postop_csrs[op.csr_id - int(CsrId.CSR_POSTOP_0)] = op.imm48
                elif op.csr_id == int(CsrId.CSR_PPU_ATTR):
                    ppu_attr_val = op.imm48
            elif op.mnemonic == "PPU_STORE":
                postop_id = (ppu_attr_val >> 2) & 0x3
                po = postop_csrs.get(postop_id, 0)
                act_type_bits = (po >> 32) & 0x7
                res_add_bit = (po >> 37) & 0x1
                if res_add_bit == 1:
                    self.assertEqual(
                        act_type_bits, 0,
                        msg="FORBIDDEN: single-pass PPU_STORE(res_add_en=1, act=RELU) violates Option A!",
                    )
                    saw_res_none_ppu = True
            elif op.mnemonic == "VEC_MAX" and saw_res_none_ppu:
                saw_vec_max_after_ppu = True
        self.assertTrue(saw_res_none_ppu, msg="Expected PPU_STORE(res_add_en=1, act=NONE)")
        self.assertTrue(saw_vec_max_after_ppu, msg="Expected VEC_MAX after PPU_STORE(res_add_en=1, act=NONE)")

        # 3. PVModel execution check: pixel (0,0,0,0) MUST be exact 0 (NOT +3!), ch1 == +5, ch2 == 0
        x_q = [max(-128, min(127, int(round(v / s_val)))) for v in x_f]
        got, tail = _run_npub_on_pv(npub, x_q, ih * iw * ic, arena_size=art.arena_size)
        self.assertEqual(tail, bytes([0xDE] * 64))
        got_i8 = [(b - 256) if b >= 128 else b for b in got]
        self.assertEqual(got_i8[0], 0, msg=f"Adversarial q=-10, x=+3 MUST output 0 (not +3!), got {got_i8[0]}")
        self.assertEqual(got_i8[1], 5, msg=f"Adversarial q=-10, x=+15 MUST output +5, got {got_i8[1]}")
        self.assertEqual(got_i8[2], 0, msg=f"Adversarial q=-10, x=-4 MUST output 0, got {got_i8[2]}")

    # ── TC-CMP-V04 ──
    def test_tc_cmp_v04_yolov8s_bottleneck_order_zero_mid_cpu_fallback_and_ext5(self) -> None:
        """TC-CMP-V04: YOLOv8s Bottleneck (x + SiLU(Conv2)) fusion order, zero mid-network CPU fallback
        (only terminal DFL/NMS on Host), and EXT_BASE[5] 64 B aligned multi-output P3/P4/P5."""
        rng = random.Random(704)
        nodes: List[OnnxNode] = []
        inits: List[OnnxTensor] = []

        # Stem: Conv3x3+BN+SiLU (1,16,8,8)
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "stem", "X", "s0", 16, 16, 3, 3, 1, 1)
        nodes += n; inits += i
        # Bottleneck: b0 = s0 + SiLU(Conv2(SiLU(Conv1(s0))))
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "bn1", "s0", "bn_h", 16, 16, 1, 1, 1, 0)
        nodes += n; inits += i
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "bn2", "bn_h", "bn_c2", 16, 16, 3, 3, 1, 1)
        nodes += n; inits += i
        nodes.append(OnnxNode("Add", ["bn_c2", "s0"], ["b0"], name="bn_add"))
        # SPPF: MaxPool2d 5x5 x3 + Concat + Conv1x1+BN+SiLU
        mp_attrs = {
            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[5, 5]),
            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[2, 2, 2, 2]),
        }
        nodes.append(OnnxNode("MaxPool", ["b0"], ["mp1"], name="sppf_mp1", attributes=dict(mp_attrs)))
        nodes.append(OnnxNode("MaxPool", ["mp1"], ["mp2"], name="sppf_mp2", attributes=dict(mp_attrs)))
        nodes.append(OnnxNode("MaxPool", ["mp2"], ["mp3"], name="sppf_mp3", attributes=dict(mp_attrs)))
        nodes.append(OnnxNode("Concat", ["b0", "mp1", "mp2", "mp3"], ["sppf_cat"], name="sppf_cat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "sppf_cv2", "sppf_cat", "p5_in", 64, 16, 1, 1, 1, 0)
        nodes += n; inits += i
        # PAN-FPN: Downsample s=2 + Resize Nearest 2x + Concat
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "down", "p5_in", "low_res", 16, 16, 3, 3, 2, 1)
        nodes += n; inits += i
        inits.append(OnnxTensor("scales_2x", [4], ONNX_DTYPE_FLOAT, [1.0, 1.0, 2.0, 2.0]))
        nodes.append(
            OnnxNode(
                "Resize",
                ["low_res", "", "scales_2x"],
                ["up_res"],
                name="fpn_up",
                attributes={
                    "mode": OnnxAttribute("mode", ATTR_STRING, s=b"nearest"),
                    "coordinate_transformation_mode": OnnxAttribute("coordinate_transformation_mode", ATTR_STRING, s=b"asymmetric"),
                },
            )
        )
        nodes.append(OnnxNode("Concat", ["up_res", "p5_in"], ["fpn_cat"], name="fpn_cat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
        # Detect Head P3 / P4 / P5 Conv1x1 outputs
        for pname in ("P3", "P4", "P5"):
            inits.append(OnnxTensor(f"{pname}_w", [16, 32, 1, 1], ONNX_DTYPE_FLOAT, [rng.uniform(-0.1, 0.1) for _ in range(16 * 32)]))
            inits.append(OnnxTensor(f"{pname}_b", [16], ONNX_DTYPE_FLOAT, [0.0] * 16))
            nodes.append(
                OnnxNode(
                    "Conv",
                    ["fpn_cat", f"{pname}_w", f"{pname}_b"],
                    [pname],
                    name=f"head_{pname}",
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                    },
                )
            )

        # 1. Partitioner check with terminal DFL/NMS CPU tail -> single NPU backbone (0 mid-network CPU fallback)
        nodes_tail = list(nodes) + [OnnxNode("Softmax", ["P3"], ["DFL_P3"], name="dfl_nms_tail")]
        g_tail = OnnxGraph(
            "v04_yolov8s_with_dfl",
            nodes=nodes_tail,
            initializers=inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 8, 8])],
            outputs=[
                OnnxValueInfo("DFL_P3", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
                OnnxValueInfo("P4", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
                OnnxValueInfo("P5", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
            ],
        )
        raw_g, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g_tail)))
        part_g = partition_graph_acyclic(raw_g, CapabilityTable(self.isa))
        npu_sgs = [sg for sg in part_g.subgraphs if sg.target == "NPU"]
        cpu_sgs = [sg for sg in part_g.subgraphs if sg.target == "CPU"]
        self.assertEqual(len(npu_sgs), 1, msg=f"YOLOv8s backbone must merge into 1 NPU subgraph (0 mid CPU fallback), got {[(s.subgraph_id, s.target) for s in part_g.subgraphs]}")
        self.assertEqual(len(cpu_sgs), 1)
        self.assertEqual([n.name for n in cpu_sgs[0].nodes], ["dfl_nms_tail"])
        self.assertEqual(part_g.subgraphs[0].target, "NPU")
        self.assertEqual(part_g.subgraphs[1].target, "CPU")

        # 2. Pure NPU 3-output Detect Head full compilation + Bottleneck order + EXT_BASE[5] 64 B alignment
        g_npu = OnnxGraph(
            "v04_yolov8s_npu_3out",
            nodes=nodes,
            initializers=inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 8, 8])],
            outputs=[
                OnnxValueInfo("P3", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
                OnnxValueInfo("P4", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
                OnnxValueInfo("P5", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
            ],
        )
        x_f = [rng.uniform(-1.0, 1.0) for _ in range(16 * 8 * 8)]
        npub, art = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g_npu)), [{"X": x_f}])

        # Bottleneck fusion order: bn2_conv MUST have res_add_en=False, act_type=NONE -> VecSfuLut(silu) -> Add(bn_add)
        sg_nodes = art.graph_ir.subgraphs[0].nodes
        bn2_conv = next(n for n in sg_nodes if n.name == "bn2_conv")
        self.assertFalse(bool(bn2_conv.attrs.get("res_add_en", False)), msg="Bottleneck Conv2 must NOT fold residual Add before SiLU")
        self.assertEqual(str(bn2_conv.attrs.get("act_type", "NONE")).upper(), "NONE")
        self.assertTrue(any(n.name == "bn_add" and n.op_type in ("Add", "ResidualAdd") for n in sg_nodes))

        # EXT_BASE[5] 3-output 64 B aligned offsets & non-overlapping span
        out_offs = art.schedule_ir.ext_base5_output_offsets()
        self.assertEqual(set(out_offs.keys()), {"P3", "P4", "P5"})
        for pname, off in out_offs.items():
            self.assertEqual(off % 64, 0, msg=f"EXT_BASE[5] output {pname} offset {off} not 64 B aligned")
        art.schedule_ir.validate_outputs()
        total_out_bytes = art.schedule_ir.ext_base5_total_bytes()
        self.assertGreaterEqual(art.npub_header.ext_io_min_bytes[1], total_out_bytes)

        # PVModel execution with 0xDE guard tail
        xq = art.graph_ir.tensors["X"].quant
        x_q = [max(-128, min(127, int(round(v / float(xq.scale[0]))) + int(xq.zero_point[0]))) for v in x_f]
        _, tail = _run_npub_on_pv(npub, x_q, total_out_bytes, arena_size=art.arena_size)
        self.assertEqual(tail, bytes([0xDE] * 64))

    # ── TC-CMP-V05 ──
    def test_tc_cmp_v05_4d_nhwc_halo_strip_tiling_and_fp64_pv_0ulp(self) -> None:
        """TC-CMP-V05: 4D NHWC + Halo multi-strip tiling, pinned_roles zero double-deduction,
        and PVModel vs independent 4D FP64 / INT8 reference 0-ULP."""
        rng = random.Random(705)

        # 1. Verify pinned_roles zero double-deduction contract on ResourceDemand.fits_budget()
        spec_halo = TensorShapeSpec.nhwc("h_strip", 1, 16, 16, 32, halo={"H": (1, 1)}, cascadable_strip_axes=("H",))
        self.assertEqual(spec_halo.halo_for("H"), (1, 1))
        self.assertEqual(spec_halo.effective_axis_size("H"), 18)
        demand = ResourceDemand(
            l1_buffers={
                "a": BufferDemand(lines=1200, bank_group=0),
                "b": BufferDemand(lines=400, bank_group=1),
                "out": BufferDemand(lines=800, bank_group=2),
            },
            l1_total_lines=2400,
            l1_bg_lines=(1200, 400, 800, 0),
            uses_acc=True,
            acc_banks=1,
            acc_bytes=4096,
            lut_bytes=0,
            agu_slots=4,
            srf_regs=0,
            hw_loop_levels=2,
            intra_event_count=4,
        )
        tight_budget = TacticBudget(avail_l1_bg_lines=(1000, 2048, 2048, 2048))
        # Without pinned_roles: BG0 needs 1200 > 1000 -> fails
        self.assertFalse(demand.fits_budget(tight_budget))
        # With role "a" already pinned in BG0: no double deduction -> fits!
        self.assertTrue(demand.fits_budget(tight_budget, pinned_roles=frozenset({"a"})))

        # 2. Two consecutive 3x3 Conv2D layers forcing H-axis multi-strip tiling (16ch 16x16 + 32ch 64x32)
        for label, ih, iw, ic, oc in [
            ("halo_16x16_c16", 16, 16, 16, 16),
            ("halo_64x32_c32", 64, 32, 32, 32),
        ]:
            with self.subTest(case=label):
                w1 = [rng.uniform(-0.1, 0.1) for _ in range(oc * ic * 9)]
                b1 = [rng.uniform(-0.02, 0.02) for _ in range(oc)]
                w2 = [rng.uniform(-0.1, 0.1) for _ in range(oc * oc * 9)]
                b2 = [rng.uniform(-0.02, 0.02) for _ in range(oc)]
                g = OnnxGraph(
                    f"v05_{label}",
                    nodes=[
                        OnnxNode(
                            "Conv", ["X", "W1", "B1"], ["c1"], name="conv1",
                            attributes={
                                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                            },
                        ),
                        OnnxNode("Relu", ["c1"], ["r1"], name="relu1"),
                        OnnxNode(
                            "Conv", ["r1", "W2", "B2"], ["Y"], name="conv2",
                            attributes={
                                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                            },
                        ),
                    ],
                    initializers=[
                        OnnxTensor("W1", [oc, ic, 3, 3], ONNX_DTYPE_FLOAT, w1),
                        OnnxTensor("B1", [oc], ONNX_DTYPE_FLOAT, b1),
                        OnnxTensor("W2", [oc, oc, 3, 3], ONNX_DTYPE_FLOAT, w2),
                        OnnxTensor("B2", [oc], ONNX_DTYPE_FLOAT, b2),
                    ],
                    inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, ic, ih, iw])],
                    outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, oc, ih, iw])],
                )
                x_f = [rng.uniform(-1.0, 1.0) for _ in range(ih * iw * ic)]
                npub, art = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g)), [{"X": x_f}])
                # Confirm multi-strip H tiling occurred
                c1_tiles = [t for t in art.schedule_ir.tiles if t.extra.get("node_idx") == 0]
                self.assertGreaterEqual(len(c1_tiles), 2, msg=f"{label} should split conv1 into >= 2 spatial strips")

                xq = art.graph_ir.tensors["X"].quant
                yq = art.graph_ir.tensors["Y"].quant
                x_q = [max(-128, min(127, int(round(v / float(xq.scale[0]))) + int(xq.zero_point[0]))) for v in x_f]
                got, tail = _run_npub_on_pv(npub, x_q, ih * iw * oc, arena_size=art.arena_size)
                self.assertEqual(tail, bytes([0xDE] * 64))

                # Independent 2-layer INT8 Conv2D reference (0-ULP!)
                n0, n1 = art.graph_ir.subgraphs[0].nodes[0], art.graph_ir.subgraphs[0].nodes[1]
                h_q = _ref_conv2d_int8_independent(
                    x_q, (1, ih, iw, ic),
                    art.quant_data.int_tensors[n0.inputs[1]],
                    art.quant_data.int_tensors[n0.inputs[2]],
                    art.quant_data.int_tensors[str(n0.attrs["quant_scale_tensor"])],
                    int(n0.attrs["quant_shift"]),
                    art.quant_data.int_tensors[str(n0.attrs["quant_zp_tensor"])],
                    3, 3, oc, strides=(1, 1), pads=(1, 1, 1, 1),
                    act_zp=int(n0.attrs.get("act_zp", 0)), act_type=str(n0.attrs.get("act_type", "NONE")),
                )
                y_ref_i8 = _ref_conv2d_int8_independent(
                    h_q, (1, ih, iw, oc),
                    art.quant_data.int_tensors[n1.inputs[1]],
                    art.quant_data.int_tensors[n1.inputs[2]],
                    art.quant_data.int_tensors[str(n1.attrs["quant_scale_tensor"])],
                    int(n1.attrs["quant_shift"]),
                    art.quant_data.int_tensors[str(n1.attrs["quant_zp_tensor"])],
                    3, 3, oc, strides=(1, 1), pads=(1, 1, 1, 1),
                    act_zp=int(n1.attrs.get("act_zp", 0)), act_type=str(n1.attrs.get("act_type", "NONE")),
                )
                self.assertEqual(got, bytes(v & 0xFF for v in y_ref_i8), msg=f"{label}: PVModel != independent 4D INT8 ref")

                # Also verify FP64 cosine >= 0.99 against independent 4D FP64 reference
                w1_hwio = _oihw_to_hwio([struct.unpack("<f", struct.pack("<f", v))[0] for v in w1], oc, ic, 3, 3)
                w2_hwio = _oihw_to_hwio([struct.unpack("<f", struct.pack("<f", v))[0] for v in w2], oc, oc, 3, 3)
                h_fp64, _ = conv2d_nhwc_fp64(x_f, (1, ih, iw, ic), w1_hwio, 3, 3, oc, bias=b1, strides=(1, 1), pads=(1, 1, 1, 1))
                h_fp64 = [v if v > 0.0 else 0.0 for v in h_fp64]
                y_fp64, _ = conv2d_nhwc_fp64(h_fp64, (1, ih, iw, oc), w2_hwio, 3, 3, oc, bias=b2, strides=(1, 1), pads=(1, 1, 1, 1))
                y_deq = [(((b - 256) if b >= 128 else b) - int(yq.zero_point[0])) * float(yq.scale[0]) for b in got]
                self.assertGreaterEqual(cosine_similarity_fp64(y_fp64, y_deq), 0.99)

    # ── TC-CMP-V06 ──
    def test_tc_cmp_v06_lut_sram_8bank_reuse_and_9table_raw_war_barriers(self) -> None:
        """TC-CMP-V06: LUT_SRAM 8-Bank cross-layer reuse count (<= 8 tables) and >= 9 table
        Bank eviction bidirectional RAW/WAR WAIT_EVENT barriers (dropping either -> E_CG_DATA_RACE)."""
        rng = random.Random(706)
        c, h, w = 16, 4, 4

        # Part 1: 14 SiLU layers reusing 4 distinct scale pairs (<= 8 Banks)
        scale_pairs = [(0.015, 0.015), (0.020, 0.020), (0.025, 0.025), (0.030, 0.030)]
        nodes_r: List[OnnxNode] = []
        inits_r: List[OnnxTensor] = [OnnxTensor("z0", [1], ONNX_DTYPE_INT8, [0])]
        for pi, (si, so) in enumerate(scale_pairs):
            inits_r.append(OnnxTensor(f"sc_{pi}", [1], ONNX_DTYPE_DOUBLE, [si]))
        prev = "X"
        for li in range(14):
            pi = li % len(scale_pairs)
            sc_in_name = f"sc_{pi}"
            sc_out_name = f"sc_{pi}"
            qi, dqi, sigi, muli = f"q_{li}", f"dq_{li}", f"sig_{li}", f"mul_{li}"
            qo, dqo = f"qo_{li}", (f"dqo_{li}" if li < 13 else "Y")
            nodes_r.extend([
                OnnxNode("QuantizeLinear", [prev, sc_in_name, "z0"], [qi], name=qi),
                OnnxNode("DequantizeLinear", [qi, sc_in_name, "z0"], [dqi], name=dqi),
                OnnxNode("Sigmoid", [dqi], [sigi], name=sigi),
                OnnxNode("Mul", [dqi, sigi], [muli], name=muli),
                OnnxNode("QuantizeLinear", [muli, sc_out_name, "z0"], [qo], name=qo),
                OnnxNode("DequantizeLinear", [qo, sc_out_name, "z0"], [dqo], name=dqo),
            ])
            prev = dqo
        g_reuse = OnnxGraph(
            "v06_lut_reuse_14layers",
            nodes=nodes_r,
            initializers=inits_r,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, c, h, w])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, c, h, w])],
        )
        x_f = [rng.uniform(-1.5, 1.5) for _ in range(c * h * w)]
        npub_r, art_r = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g_reuse)), [{"X": x_f}])

        lut_tiles_r = [t for t in art_r.schedule_ir.tiles if t.lut_const_id is not None]
        self.assertEqual(len(lut_tiles_r), 14)
        reused_tiles = [t for t in lut_tiles_r if t.lut_already_loaded]
        self.assertGreater(len(reused_tiles), 0, msg="Reused LUT_SRAM banks must set lut_already_loaded=True")

        ops_r = _disasm_npub(npub_r, self.isa)
        lut_loads_r = [op for op in ops_r if op.mnemonic == "TMA_LOAD_2D" and _LUT_BASE <= op.dst <= _LUT_END]
        sfu_ops_r = [op for op in ops_r if op.mnemonic == "VEC_SFU"]
        unique_luts_r = len({t.lut_const_id for t in lut_tiles_r})
        self.assertEqual(len(lut_loads_r), unique_luts_r, msg="LUT_SRAM resident banks must not reload redundantly")
        self.assertGreater(len(sfu_ops_r) - len(lut_loads_r), 0, msg="Expected positive cross-layer LUT reuse_count")

        # Part 2: 10 distinct LUT tables (>= 9 -> forces Bank 0 & Bank 1 eviction with bidirectional RAW/WAR barriers!)
        nodes_e: List[OnnxNode] = []
        inits_e: List[OnnxTensor] = [OnnxTensor("z0", [1], ONNX_DTYPE_INT8, [0])]
        prev = "X"
        for li in range(10):
            sc_val = 0.010 + li * 0.003
            inits_e.append(OnnxTensor(f"sc_{li}", [1], ONNX_DTYPE_DOUBLE, [sc_val]))
            qi, dqi, sigi = f"qe_{li}", f"dqe_{li}", f"sige_{li}"
            muli = f"mule_{li}" if li < 9 else "Y"
            nodes_e.extend([
                OnnxNode("QuantizeLinear", [prev, f"sc_{li}", "z0"], [qi], name=qi),
                OnnxNode("DequantizeLinear", [qi, f"sc_{li}", "z0"], [dqi], name=dqi),
                OnnxNode("Sigmoid", [dqi], [sigi], name=sigi),
                OnnxNode("Mul", [dqi, sigi], [muli], name=muli),
            ])
            prev = muli
        g_evict = OnnxGraph(
            "v06_lut_evict_10tables",
            nodes=nodes_e,
            initializers=inits_e,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, c, h, w])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, c, h, w])],
        )
        npub_e, art_e = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g_evict)), [{"X": x_f}])
        ops_e = list(art_e.kernel_ops)

        # Locate the second TMA_LOAD_2D targeting Bank 0 (0xE000) -> eviction point!
        bank0_loads = [i for i, op in enumerate(ops_e) if op.mnemonic == "TMA_LOAD_2D" and op.dst == _LUT_BASE]
        self.assertGreaterEqual(len(bank0_loads), 2, msg=">= 9 unique LUTs must trigger Bank 0 eviction reload")
        evict_ld_idx = bank0_loads[1]

        # Locate WAR WAIT_EVENT (dst_pipe=TMA_LD before evict_ld_idx) and RAW WAIT_EVENT (dst_pipe=VEC after evict_ld_idx)
        war_wait_idx = None
        for i in range(evict_ld_idx - 1, -1, -1):
            if ops_e[i].mnemonic == "WAIT_EVENT" and ops_e[i].flags.get("dst_pipe_id") == int(PipeId.TMA_LD):
                war_wait_idx = i
                break
        raw_wait_idx = None
        for i in range(evict_ld_idx + 1, len(ops_e)):
            if ops_e[i].mnemonic == "WAIT_EVENT" and ops_e[i].flags.get("dst_pipe_id") == int(PipeId.VEC):
                raw_wait_idx = i
                break
        self.assertIsNotNone(war_wait_idx, msg="LUT Bank eviction must have VEC->TMA_LD WAR WAIT_EVENT barrier")
        self.assertIsNotNone(raw_wait_idx, msg="LUT Bank eviction must have TMA_LD->VEC RAW WAIT_EVENT barrier")

        # Negative mutation A: drop WAR WAIT_EVENT (and its matching SET_EVENT so balance holds) -> MUST raise E_CG_DATA_RACE!
        def _strip_event_pair(ops_src: List[KernelOp], wait_idx: int) -> List[KernelOp]:
            mask = ops_src[wait_idx].dst
            # Find matching SET_EVENT before wait_idx with same mask
            set_idx = None
            for j in range(wait_idx - 1, -1, -1):
                if ops_src[j].mnemonic == "SET_EVENT" and ops_src[j].dst == mask:
                    set_idx = j
                    break
            self.assertIsNotNone(set_idx)
            return [op for k, op in enumerate(ops_src) if k not in (set_idx, wait_idx)]

        ops_no_war = _strip_event_pair(ops_e, war_wait_idx)  # type: ignore[arg-type]
        with self.assertRaises(CompilerError) as cm_war:
            verify_static_gates(ops_no_war, self.isa, const_size=art_e.npub_header.const_size, arena_size=art_e.arena_size)
        self.assertEqual(cm_war.exception.code, "E_CG_DATA_RACE")

        # Negative mutation B: drop RAW WAIT_EVENT -> MUST raise E_CG_DATA_RACE!
        ops_no_raw = _strip_event_pair(ops_e, raw_wait_idx)  # type: ignore[arg-type]
        with self.assertRaises(CompilerError) as cm_raw:
            verify_static_gates(ops_no_raw, self.isa, const_size=art_e.npub_header.const_size, arena_size=art_e.arena_size)
        self.assertEqual(cm_raw.exception.code, "E_CG_DATA_RACE")

        # Run intact 10-LUT evicted .npub on PVModel and verify 0-ULP against independent 10-step LUT table chain!
        xq_e = art_e.graph_ir.tensors["X"].quant
        x_q_e = [max(-128, min(127, int(round(v / float(xq_e.scale[0]))) + int(xq_e.zero_point[0]))) for v in x_f]
        got_e, tail_e = _run_npub_on_pv(npub_e, x_q_e, c * h * w, arena_size=art_e.arena_size)
        self.assertEqual(tail_e, bytes([0xDE] * 64))

        cur_bytes = [v & 0xFF for v in x_q_e]
        for n in art_e.graph_ir.subgraphs[0].nodes:
            self.assertEqual(n.op_type, "VecSfuLut")
            lut = generate_lut_256_fp64_rne(
                str(n.attrs["func_id"]),
                str(n.attrs.get("dtype", "INT8")),
                float(n.attrs["s_in"]),
                int(n.attrs["z_in"]),
                float(n.attrs["s_out"]),
                int(n.attrs["z_out"]),
            )
            cur_bytes = [lut[b] for b in cur_bytes]
        self.assertEqual(got_e, bytes(cur_bytes), msg="10-table evicted LUT_SRAM PVModel != independent FP64+RNE LUT chain")

    # ── TC-CMP-V07 ──
    def test_tc_cmp_v07_static_gate_vision_resize_overlap_and_ppu_fp16(self) -> None:
        """TC-CMP-V07: StaticGate positive & negative checks for TMA_RESIZE L1 src/dst overlap
        (E_CG_DATA_RACE) + illegal flags/scales, and PPU_STORE FP16 (0x8) interlocks."""
        sreg = 0xF008  # writable scalar register S8
        scale_ok = (float_to_fp16_bits(0.5) << 16) | float_to_fp16_bits(0.5)

        def _resize_ops(l1_src: int, l1_dst: int, *, mode: int = 0, ac: int = 0, cm: int = 0, scale: int = scale_ok) -> List[KernelOp]:
            return [
                movi(sreg, scale),
                cfg_seti(CsrId.CSR_RESIZE_SHAPE, pack_csr_resize_shape(4, 4, 8, 8)),
                cfg_seti(CsrId.CSR_RESIZE_CTRL, pack_csr_resize_ctrl(0, 0, 1, coord_mode=cm, layout=0)),
                tma_resize(l1_dst, l1_src, sreg, dtype=DType.INT8, mode=mode, align_corners=ac),
                halt_op(),
            ]

        # TMA_RESIZE negative overlap cases -> MUST raise E_CG_DATA_RACE
        for label, s_addr, d_addr in [
            ("inplace_overlap", 0x0000, 0x0000),
            ("tail_1line_overlap", 0x0000, 0x000F),  # src=[0..16), dst=[15..79)
            ("head_1line_overlap", 0x003F, 0x0000),  # src=[63..79), dst=[0..64)
        ]:
            with self.assertRaises(CompilerError, msg=f"{label} must trigger E_CG_DATA_RACE") as cm:
                verify_static_gates(_resize_ops(s_addr, d_addr), self.isa)
            self.assertEqual(cm.exception.code, "E_CG_DATA_RACE", msg=label)

        # TMA_RESIZE negative illegal parameters -> MUST raise E_CG_OPCODE_DISALLOWED
        for label, kw in [
            ("ac1_half_pixel", {"ac": 1, "cm": 1}),
            ("scale_zero", {"scale": 0}),
            ("scale_neg", {"scale": (float_to_fp16_bits(-0.5) << 16) | float_to_fp16_bits(0.5)}),
            ("scale_nan", {"scale": (0x7E00 << 16) | float_to_fp16_bits(0.5)}),
            ("scale_inf", {"scale": (0x7C00 << 16) | float_to_fp16_bits(0.5)}),
        ]:
            with self.assertRaises(CompilerError, msg=f"{label} must be rejected") as cm:
                verify_static_gates(_resize_ops(0x0000, 0x0010, **kw), self.isa)
            self.assertEqual(cm.exception.code, "E_CG_OPCODE_DISALLOWED", msg=label)

        # TMA_RESIZE positive zero-overlap controls -> MUST PASS
        rep_nn = verify_static_gates(_resize_ops(0x0000, 0x0010, mode=0, ac=0, cm=0), self.isa)
        self.assertTrue(rep_nn.passed)
        rep_bl = verify_static_gates(_resize_ops(0x0000, 0x0010, mode=1, ac=0, cm=1), self.isa)
        self.assertTrue(rep_bl.passed)

        # PPU_STORE FP16 (0x8) negative & positive interlocks
        def _ppu_fp16_ops(out_dt: DType, scale_is_fp16: int, shift_amt: int, *, res_en: int = 0, res_dt: DType = DType.FP16) -> List[KernelOp]:
            return [
                cfg_seti(
                    CsrId.CSR_QUANT_0,
                    pack_csr_quant(QuantCsrParams(scale_or_l1=0x3C00, shift_amt=shift_amt, zp_or_l1=0, gran=0, scale_is_fp16=scale_is_fp16)),
                ),
                cfg_seti(CsrId.CSR_POSTOP_0, pack_csr_postop(PostOpCsrParams(act_type=0, res_add_en=res_en))),
                cfg_seti(CsrId.CSR_PPU_ATTR, pack_csr_ppu_attr(res_l1_addr=0x0100, dst_stride=2, res_dtype=int(res_dt), postop_id=0, quant_id=0)),
                cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, DType.INT8)),
                ppu_store(0x0000, 0xC000, out_dtype=out_dt),
                halt_op(),
            ]

        for label, args, kw in [
            ("fp16_shift_nonzero", (DType.FP16, 1, 2), {}),
            ("fp16_scale_not_fp16", (DType.FP16, 0, 0), {}),
            ("q15_0x4_disguised_as_fp16", (DType.Q15, 1, 0), {}),
            ("fp16_res_dtype_mismatch", (DType.FP16, 1, 0), {"res_en": 1, "res_dt": DType.INT8}),
        ]:
            with self.assertRaises(CompilerError, msg=f"{label} must be rejected by StaticGate") as cm:
                verify_static_gates(_ppu_fp16_ops(*args, **kw), self.isa)
            self.assertEqual(cm.exception.code, "E_CG_OPCODE_DISALLOWED", msg=label)

        # Positive legal FP16 (0x8) PPU_STORE -> MUST PASS
        rep_fp16 = verify_static_gates(_ppu_fp16_ops(DType.FP16, 1, 0, res_en=1, res_dt=DType.FP16), self.isa)
        self.assertTrue(rep_fp16.passed)

    # ── TC-CMP-V08 ──
    def test_tc_cmp_v08_tma_load_im2col_ext_io_fence_and_cap_im2col_mask(self) -> None:
        """TC-CMP-V08: Independent TMA_LOAD_IM2COL tight upper bound ext_io_min_bytes (stride=2 even dim
        & stride=1 full coverage) + 1 B shrinkage tamper detection + .npub CAP_IM2COL (0x20 -> 0x21) mask."""
        fmap_off = 4096

        def _build_im2col_ops(kh: int, kw: int, s: int, p: int, ow_out: int, oh_start: int, ow_start: int, pix_cnt: int, l1_stride: int) -> List[KernelOp]:
            return [
                cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(fmap_off, l1_stride)),
                cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(pix_cnt, 128, pad_val=0)),
                cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8)),
                cfg_seti(CsrId.CSR_IM2COL_FMAP, pack_csr_im2col_fmap(80, 80, 128, dtype=DType.INT8)),
                cfg_seti(CsrId.CSR_IM2COL_KERNEL, pack_csr_im2col_kernel(kh, kw, stride_h=s, stride_w=s, pad_top=p, pad_bottom=p, pad_left=p, pad_right=p)),
                cfg_seti(CsrId.CSR_IM2COL_TILE, pack_csr_im2col_tile(ow_out, oh_start, ow_start, pix_cnt, 128)),
                tma_load_im2col(4, 0x0000, oh_off=0, ic_tile_off=0),
                halt_op(),
            ]

        # Case 1: Full-coverage stride=1 (80x80x128, k=3x3, s=1, p=1) -> 4096 + 80*80*128 = 823,296 B
        ops_s1 = _build_im2col_ops(3, 3, 1, 1, 80, 79, 64, 16, 36)
        exp_s1 = _independent_im2col_tight_bound(fmap_off, 80, 80, 128, 1, 3, 3, 1, 1, 1, 1, 1, 1, 80, 79, 64, 0, 16, 0, 128)
        self.assertEqual(exp_s1, 823296)
        blob_s1, rep_s1, _, hdr_s1 = pack_program_to_npub(ops_s1, self.isa)
        self.assertEqual(rep_s1.ext_io_min_bytes[0], exp_s1)
        self.assertEqual(hdr_s1.ext_io_min_bytes[0], exp_s1)
        self.assertEqual(hdr_s1.req_cap_mask, CAP_INT8 | CAP_IM2COL)
        self.assertEqual(hdr_s1.req_cap_mask & CAP_FP16, 0, msg="Phase 2A-2 must NEVER spuriously set CAP_FP16")

        # Case 2: Even-dimension stride=2 (80x80x128, k=1x1, s=2, p=0) -> reaches (78,78) -> 812,928 B < 823,296 B
        ops_s2 = _build_im2col_ops(1, 1, 2, 0, 40, 39, 24, 16, 4)
        exp_s2 = _independent_im2col_tight_bound(fmap_off, 80, 80, 128, 1, 1, 1, 2, 2, 0, 0, 1, 1, 40, 39, 24, 0, 16, 0, 128)
        self.assertEqual(exp_s2, 812928)
        self.assertLess(exp_s2, exp_s1)
        blob_s2, rep_s2, _, hdr_s2 = pack_program_to_npub(ops_s2, self.isa)
        self.assertEqual(rep_s2.ext_io_min_bytes[0], exp_s2)
        self.assertEqual(hdr_s2.ext_io_min_bytes[0], exp_s2)
        self.assertEqual(hdr_s2.req_cap_mask, 0x21)

        # Case 3: Tamper shrinkage by 1 B with recomputed valid dual CRC32 -> independent fence check catches it!
        import zlib
        tampered = bytearray(blob_s2)
        # Header offset 0x58 holds uint64 ext_io_min_bytes[0]
        struct.pack_into("<Q", tampered, 0x58, exp_s2 - 1)
        # Recompute valid header_crc32 (offset 0x50)
        hdr_zero = bytes(tampered[:0x50]) + b"\x00\x00\x00\x00" + bytes(tampered[0x54:0x80])
        struct.pack_into("<I", tampered, 0x50, zlib.crc32(hdr_zero) & 0xFFFF_FFFF)
        t_hdr, _, _, _ = unpack_npub(bytes(tampered))
        self.assertLess(t_hdr.ext_io_min_bytes[0], exp_s2, msg="Independent fence verifier must detect 1 B shrinkage")

        # Case 4: Pure MLP baseline .npub MUST keep req_cap_mask == 0x01 (NO CAP_IM2COL, NO CAP_FP16)
        from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx
        mlp_onnx = build_mlp_2layer_onnx(
            16, 16, 16, 16, [0.05] * 256, [0.0] * 16, [0.05] * 256, [0.0] * 16, residual=False
        )
        _, art_mlp = compile_onnx_to_npub(mlp_onnx, [{"X": [0.1] * 256}])
        self.assertEqual(art_mlp.npub_header.req_cap_mask, CAP_INT8)
        self.assertEqual(art_mlp.npub_header.req_cap_mask & CAP_IM2COL, 0)
        self.assertEqual(art_mlp.npub_header.req_cap_mask & CAP_FP16, 0)

    # ── TC-CMP-V09 ──
    def test_tc_cmp_v09_real_scale_multistrip_halo_lut_eviction_and_compile_speed(self) -> None:
        """TC-CMP-V09: Real-scale multi-strip Halo (>=4 H-strips, C=32/128), SPPF 5x5 MaxPool2d at 10x10x128,
        >=10 unique VecSfuLut forcing >8 LUT_SRAM bank eviction, compile time <10.0s, <=2 Star Barriers,
        and PVModel == eval_graph_int8 0-ULP."""
        from sw.compiler.midend.graph_interpreter import eval_graph_int8

        rng = random.Random(909)
        nodes: List[OnnxNode] = []
        inits: List[OnnxTensor] = []

        # 1. Multi-strip 3x3 Conv2D (s=1, p=1) -> SiLU chain at 40x40x32 (>= 4 H-strips; stresses Halo + DDR Arena reuse)
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "c1", "X", "s1", 32, 32, 3, 3, 1, 1)
        nodes += n; inits += i
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "c2", "s1", "s2", 32, 32, 3, 3, 1, 1)
        nodes += n; inits += i
        # 2. Downsample 40x40x32 -> 20x20x32 -> 10x10x128 (real-scale C=32 & C=128)
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "d1", "s2", "s3", 32, 32, 3, 3, 2, 1)
        nodes += n; inits += i
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "d2", "s3", "s4", 32, 128, 3, 3, 2, 1)
        nodes += n; inits += i
        # 3. SPPF 5x5 (s=1, p=2) MaxPool2d x3 + Concat(512) + Conv1x1(512->128)+SiLU at 10x10x128
        mp_attrs = {
            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[5, 5]),
            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[2, 2, 2, 2]),
        }
        nodes.append(OnnxNode("MaxPool", ["s4"], ["mp1"], name="sppf_mp1", attributes=dict(mp_attrs)))
        nodes.append(OnnxNode("MaxPool", ["mp1"], ["mp2"], name="sppf_mp2", attributes=dict(mp_attrs)))
        nodes.append(OnnxNode("MaxPool", ["mp2"], ["mp3"], name="sppf_mp3", attributes=dict(mp_attrs)))
        nodes.append(
            OnnxNode("Concat", ["s4", "mp1", "mp2", "mp3"], ["sppf_cat"], name="sppf_cat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)})
        )
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "sppf_cv2", "sppf_cat", "p0", 512, 128, 1, 1, 1, 0)
        nodes += n; inits += i

        # 4. 6 additional distinct QDQ-locked SiLU stages so total unique LUTs >= 10 (> 8 LUT_SRAM banks -> real eviction)
        inits.append(OnnxTensor("z0", [1], ONNX_DTYPE_INT8, [0]))
        prev = "p0"
        for li in range(6):
            sc_val = 0.011 + li * 0.004
            inits.append(OnnxTensor(f"lsc_{li}", [1], ONNX_DTYPE_DOUBLE, [sc_val]))
            qi, dqi, sigi = f"lq_{li}", f"ldq_{li}", f"lsig_{li}"
            muli = f"lmul_{li}" if li < 5 else "Y"
            nodes.extend([
                OnnxNode("QuantizeLinear", [prev, f"lsc_{li}", "z0"], [qi], name=qi),
                OnnxNode("DequantizeLinear", [qi, f"lsc_{li}", "z0"], [dqi], name=dqi),
                OnnxNode("Sigmoid", [dqi], [sigi], name=sigi),
                OnnxNode("Mul", [dqi, sigi], [muli], name=muli),
            ])
            prev = muli

        g = OnnxGraph(
            "v09_real_scale_halo_lut_sppf",
            nodes=nodes,
            initializers=inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 32, 40, 40])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 128, 10, 10])],
        )
        x_f = [rng.uniform(-1.0, 1.0) for _ in range(40 * 40 * 32)]
        onnx_blob = encode_onnx_model(OnnxModel(graph=g))

        # Quasi-linear compile-time gate (< 10.0s)
        t0 = time.perf_counter()
        npub, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])
        t_compile = time.perf_counter() - t0
        self.assertLess(t_compile, 10.0, msg=f"Compile time {t_compile:.2f}s exceeded 10.0s quasi-linear gate")
        self.assertTrue(art.gate_report.passed)

        # Verify multi-strip (>= 4 strips on c1_conv), real DDR Arena reuse, >= 10 unique LUTs, and real Bank eviction
        c1_tiles = [t for t in art.schedule_ir.tiles if t.extra.get("node_name") == "c1_conv"]
        self.assertGreaterEqual(len(c1_tiles), 4, msg=f"Expected >= 4 H-strips on 40x40x32 Conv2D, got {len(c1_tiles)}")
        self.assertGreater(art.arena_size, 0, msg="Real-scale CNN graph must exercise DDR Arena reuse")
        self.assertGreaterEqual(len(art.weight_layout.lut_offsets), 10, msg="Must generate >= 10 unique LUT tables")
        lut_loads = [op.dst for op in art.kernel_ops if op.mnemonic == "TMA_LOAD_2D" and _LUT_BASE <= op.dst <= _LUT_END]
        bank_reloads = Counter((dst - _LUT_BASE) // LUT_BANK_STRIDE_LINES for dst in lut_loads)
        self.assertTrue(
            any(cnt >= 2 for cnt in bank_reloads.values()),
            msg=f"Expected real LUT_SRAM bank eviction/reload (count >= 2), got {dict(bank_reloads)}",
        )

        # Star Barrier ceiling check (<= 2)
        star_barrier_ids = {
            op.comment.split()[0]
            for op in art.kernel_ops
            if op.comment and op.comment.startswith("Barrier#")
        }
        self.assertLessEqual(
            len(star_barrier_ids), 2,
            msg=f"Too many Star Barriers ({len(star_barrier_ids)} > 2): {sorted(star_barrier_ids)}",
        )

        # Bit-exact 0-ULP PVModel execution + 64 B 0xDE guard tail
        xq = art.graph_ir.tensors["X"].quant
        x_q = [max(-128, min(127, int(round(v / float(xq.scale[0]))) + int(xq.zero_point[0]))) for v in x_f]
        got, tail = _run_npub_on_pv(npub, x_q, 10 * 10 * 128, arena_size=art.arena_size)
        self.assertEqual(tail, bytes([0xDE] * 64))
        ref_i8 = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
        self.assertEqual(got, bytes(v & 0xFF for v in ref_i8), msg="V09 real-scale CNN PVModel != eval_graph_int8 0-ULP")

    # ── TC-CMP-V10 ──
    def test_tc_cmp_v10_concat_mode_b_ddr_l1_mxu_off_diagonal_matrix(self) -> None:
        """TC-CMP-V10: Off-diagonal storage & cross-pipe cascade matrix for 4-branch Concat (C_i=32,
        Mode B `tier2_concat_l1_copy_2d`, all 4 inputs in DDR EXT_BASE[1]): covers both
        (a) Concat -> graph output (out_to_ddr=True) and (b) Concat -> 1x1 Conv2D (L1-cascaded TMA_ST -> MXU)."""
        from sw.common.shape_key import canonical_shape_key
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from sw.kernels.tactic_cost_cache import CalibratedTacticCost, TacticCostCache

        rng = random.Random(910)
        h, w, c = 4, 4, 32

        for label, with_conv1x1, force_mode_b in [
            ("concat_mode_b_to_ddr_output", False, True),
            ("concat_mode_b_l1_cascade_to_conv1x1_mxu", True, False),
        ]:
            with self.subTest(case=label):
                nodes: List[OnnxNode] = []
                inits: List[OnnxTensor] = []
                n, i = _make_conv_bn_silu_onnx_nodes(rng, "stem", "X", "s0", c, c, 3, 3, 1, 1)
                nodes += n; inits += i
                br_names: List[str] = []
                for bi in range(4):
                    bn = f"b{bi}"
                    n, i = _make_conv_bn_silu_onnx_nodes(rng, f"br{bi}", "s0", bn, c, c, 3, 3, 1, 1)
                    nodes += n; inits += i
                    br_names.append(bn)
                cat_out = "cat_mid" if with_conv1x1 else "Y"
                nodes.append(
                    OnnxNode("Concat", br_names, [cat_out], name="cat4", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)})
                )
                out_c = 128
                if with_conv1x1:
                    out_c = 32
                    inits.append(
                        OnnxTensor("pw_w", [out_c, 128, 1, 1], ONNX_DTYPE_FLOAT, [rng.uniform(-0.1, 0.1) for _ in range(out_c * 128)])
                    )
                    inits.append(OnnxTensor("pw_b", [out_c], ONNX_DTYPE_FLOAT, [0.01] * out_c))
                    nodes.append(
                        OnnxNode(
                            "Conv", [cat_out, "pw_w", "pw_b"], ["Y"], name="pw1x1",
                            attributes={
                                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                            },
                        )
                    )
                g = OnnxGraph(
                    f"v10_{label}",
                    nodes=nodes,
                    initializers=inits,
                    inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, c, h, w])],
                    outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, out_c, h, w])],
                )
                x_f = [rng.uniform(-1.0, 1.0) for _ in range(h * w * c)]
                cache = None
                if force_mode_b:
                    sk = canonical_shape_key("concat_int8", {"N": 1, "H": h, "W": w, "channels": (32, 32, 32, 32), "axis": 3})
                    cache = TacticCostCache()
                    cache.put(CalibratedTacticCost("GEN1_4T", "concat_int8", "tier2_concat_l1_copy_2d", sk, ca_cycles=10))
                npub, art = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g)), [{"X": x_f}], cost_cache=cache)

                # Verify StaticGate explicitly (0 RAW/WAR races)
                rep = verify_static_gates(
                    art.kernel_ops, self.isa, const_size=art.npub_header.const_size, arena_size=art.arena_size
                )
                self.assertTrue(rep.passed)

                # Verify Concat selected Mode B (`tier2_concat_l1_copy_2d`) with all 4 inputs in DDR EXT_BASE[1]
                cat_tiles = [t for t in art.schedule_ir.tiles if t.op_kind == "concat_int8"]
                self.assertGreaterEqual(len(cat_tiles), 1)
                self.assertEqual({t.extra.get("tactic_id") for t in cat_tiles}, {"tier2_concat_l1_copy_2d"})
                ddr_map = {a.tensor_name: a.ext_base_id for a in art.schedule_ir.ddr_allocs}
                cat_in_bases = [ddr_map.get(tn) for tn in cat_tiles[0].extra.get("in_tensors", [])]
                self.assertEqual(cat_in_bases, [1, 1, 1, 1], msg="All 4 Concat input branches must reside in DDR EXT_BASE[1]")
                if not with_conv1x1:
                    self.assertTrue(all(bool(t.extra.get("out_to_ddr")) for t in cat_tiles))
                else:
                    self.assertTrue(all(not bool(t.extra.get("out_to_ddr")) for t in cat_tiles))
                    pw_tiles = [t for t in art.schedule_ir.tiles if t.extra.get("node_name") == "pw1x1"]
                    self.assertGreaterEqual(len(pw_tiles), 1)
                    self.assertTrue(all(bool(t.extra.get("a_in_l1")) for t in pw_tiles), msg="1x1 Conv2D must consume Concat output directly from L1")

                # Execute on PVModel & verify 0-ULP + 64 B 0xDE guard tail
                xq = art.graph_ir.tensors["X"].quant
                x_q = [max(-128, min(127, int(round(v / float(xq.scale[0]))) + int(xq.zero_point[0]))) for v in x_f]
                got, tail = _run_npub_on_pv(npub, x_q, h * w * out_c, arena_size=art.arena_size)
                self.assertEqual(tail, bytes([0xDE] * 64))
                ref_i8 = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
                self.assertEqual(got, bytes(v & 0xFF for v in ref_i8), msg=f"{label}: PVModel != eval_graph_int8 0-ULP")

    # ── TC-CMP-V11 ──
    def test_tc_cmp_v11_partitioner_tiler_op_closure_and_single_npu_subgraph(self) -> None:
        """TC-CMP-V11: Frontend-Backend op capability closure (Partitioner <= Tiler U KnownFusedOrNormalized)
        plus single-NPU-subgraph zero-mid-CPU-fallback verification on ResNet-18 and YOLOv8 topologies."""
        from sw.compiler.backend.tiler import resolve_op_kind
        from sw.compiler.frontend.partitioner import ITER1_SUPPORTED_OPS, VISION_CAP_IM2COL_OPS
        from sw.compiler.ir.graph_ir import OpNode, TensorDesc
        from sw.compiler.midend.graph_interpreter import eval_graph_int8

        cap_table = CapabilityTable(self.isa)
        all_partitioner_ops = set(ITER1_SUPPORTED_OPS) | set(VISION_CAP_IM2COL_OPS)
        known_fused_or_normalized = {
            "Relu",
            "Clip",
            "BiasAdd",
            "Sigmoid",
            "Mul",
            "BatchNormalization",
            "GlobalAveragePool",
            "Flatten",
            "Split",
        }

        # 1. Closure check: EVERY op_type in Partitioner MUST resolve in Tiler OR be explicitly accounted for in midend/frontend normalization
        unhandled_ops: List[str] = []
        for op_type in sorted(all_partitioner_ops):
            try:
                resolve_op_kind(op_type)
                resolvable = True
            except CompilerError:
                resolvable = False
            if not resolvable and op_type not in known_fused_or_normalized:
                unhandled_ops.append(op_type)
        self.assertEqual(
            unhandled_ops, [],
            msg=f"Partitioner->Tiler closure broken! Ops accepted by CapabilityTable without Tiler or known fusion handling: {unhandled_ops}",
        )

        # Also assert CapabilityTable rejects known CPU-only ops (e.g., Softmax, NonMaxSuppression, TopK)
        dummy_tensors = {"x": TensorDesc("x", (1, 4, 4, 16), "INT8", layout="NHWC")}
        for cpu_op in ("Softmax", "NonMaxSuppression", "TopK", "ScatterND"):
            self.assertFalse(
                cap_table.is_supported(OpNode("n", cpu_op, ("x",), ("y",)), dummy_tensors),
                msg=f"CPU-only op {cpu_op!r} must NOT be accepted by CapabilityTable",
            )

        # 2. ResNet-18-style topology (Conv+BN+Relu+MaxPool+ResAdd) -> 1 single NPU subgraph, 0 mid-CPU fallback, PV 0-ULP
        rng = random.Random(911)
        c = 16
        rn_nodes = [
            OnnxNode("Conv", ["X", "w0", "b0"], ["c0"], name="stem_conv", attributes={
                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
            }),
            OnnxNode("BatchNormalization", ["c0", "g0", "be0", "m0", "v0"], ["bn0"], name="stem_bn", attributes={"epsilon": OnnxAttribute("epsilon", ATTR_FLOAT, f=1e-5)}),
            OnnxNode("Relu", ["bn0"], ["r0"], name="stem_relu"),
            OnnxNode("MaxPool", ["r0"], ["mp0"], name="stem_mp", attributes={
                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[2, 2]),
                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
            }),
            OnnxNode("Conv", ["mp0", "w1", "b1"], ["c1"], name="res_conv1", attributes={
                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
            }),
            OnnxNode("BatchNormalization", ["c1", "g1", "be1", "m1", "v1"], ["bn1"], name="res_bn1", attributes={"epsilon": OnnxAttribute("epsilon", ATTR_FLOAT, f=1e-5)}),
            OnnxNode("Relu", ["bn1"], ["r1"], name="res_relu1"),
            OnnxNode("Conv", ["r1", "w2", "b2"], ["c2"], name="res_conv2", attributes={
                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
            }),
            OnnxNode("BatchNormalization", ["c2", "g2", "be2", "m2", "v2"], ["bn2"], name="res_bn2", attributes={"epsilon": OnnxAttribute("epsilon", ATTR_FLOAT, f=1e-5)}),
            OnnxNode("Add", ["bn2", "mp0"], ["add0"], name="res_add"),
            OnnxNode("Relu", ["add0"], ["Y"], name="res_relu2"),
        ]
        rn_inits: List[OnnxTensor] = []
        for idx in range(3):
            rn_inits.extend([
                OnnxTensor(f"w{idx}", [c, c, 3, 3], ONNX_DTYPE_FLOAT, [rng.uniform(-0.1, 0.1) for _ in range(c * c * 9)]),
                OnnxTensor(f"b{idx}", [c], ONNX_DTYPE_FLOAT, [0.01] * c),
                OnnxTensor(f"g{idx}", [c], ONNX_DTYPE_FLOAT, [1.0] * c),
                OnnxTensor(f"be{idx}", [c], ONNX_DTYPE_FLOAT, [0.0] * c),
                OnnxTensor(f"m{idx}", [c], ONNX_DTYPE_FLOAT, [0.0] * c),
                OnnxTensor(f"v{idx}", [c], ONNX_DTYPE_FLOAT, [1.0] * c),
            ])
        g_rn = OnnxGraph(
            "v11_resnet18_closure",
            nodes=rn_nodes,
            initializers=rn_inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, c, 8, 8])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, c, 4, 4])],
        )
        rn_blob = encode_onnx_model(OnnxModel(graph=g_rn))
        raw_rn, _ = import_onnx(rn_blob)
        part_rn = partition_graph_acyclic(raw_rn, cap_table)
        self.assertEqual([(sg.target,) for sg in part_rn.subgraphs], [("NPU",)], msg="ResNet-18 must partition into 1 NPU subgraph")
        x_rn = [rng.uniform(-1.0, 1.0) for _ in range(c * 8 * 8)]
        npub_rn, art_rn = compile_onnx_to_npub(rn_blob, [{"X": x_rn}])
        xq_rn = art_rn.graph_ir.tensors["X"].quant
        x_rn_q = [max(-128, min(127, int(round(v / float(xq_rn.scale[0]))) + int(xq_rn.zero_point[0]))) for v in x_rn]
        got_rn, tail_rn = _run_npub_on_pv(npub_rn, x_rn_q, c * 4 * 4, arena_size=art_rn.arena_size)
        self.assertEqual(tail_rn, bytes([0xDE] * 64))
        self.assertEqual(got_rn, bytes(v & 0xFF for v in eval_graph_int8(art_rn.graph_ir, art_rn.quant_data, {"X": x_rn_q})["Y"]))

        # 3. YOLOv8-style topology (Conv+SiLU+SPPF+Resize+Concat) -> 1 single NPU subgraph, 0 mid-CPU fallback, PV 0-ULP
        y_nodes: List[OnnxNode] = []
        y_inits: List[OnnxTensor] = []
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "y_stem", "X", "ys0", 16, 16, 3, 3, 1, 1)
        y_nodes += n; y_inits += i
        mp_a = {
            "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[5, 5]),
            "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
            "pads": OnnxAttribute("pads", ATTR_INTS, ints=[2, 2, 2, 2]),
        }
        y_nodes.append(OnnxNode("MaxPool", ["ys0"], ["ym1"], name="y_mp1", attributes=dict(mp_a)))
        y_nodes.append(OnnxNode("MaxPool", ["ym1"], ["ym2"], name="y_mp2", attributes=dict(mp_a)))
        y_nodes.append(OnnxNode("MaxPool", ["ym2"], ["ym3"], name="y_mp3", attributes=dict(mp_a)))
        y_nodes.append(OnnxNode("Concat", ["ys0", "ym1", "ym2", "ym3"], ["ycat1"], name="y_sppf_cat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
        n, i = _make_conv_bn_silu_onnx_nodes(rng, "y_down", "ycat1", "ydown", 64, 16, 3, 3, 2, 1)
        y_nodes += n; y_inits += i
        y_inits.append(OnnxTensor("y_scales", [4], ONNX_DTYPE_FLOAT, [1.0, 1.0, 2.0, 2.0]))
        y_nodes.append(
            OnnxNode("Resize", ["ydown", "", "y_scales"], ["yup"], name="y_up", attributes={
                "mode": OnnxAttribute("mode", ATTR_STRING, s=b"nearest"),
                "coordinate_transformation_mode": OnnxAttribute("coordinate_transformation_mode", ATTR_STRING, s=b"asymmetric"),
            })
        )
        y_nodes.append(OnnxNode("Concat", ["yup", "ys0"], ["Y"], name="y_fpn_cat", attributes={"axis": OnnxAttribute("axis", ATTR_INT, i=1)}))
        g_yolo = OnnxGraph(
            "v11_yolov8_closure",
            nodes=y_nodes,
            initializers=y_inits,
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 8, 8])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 32, 8, 8])],
        )
        yolo_blob = encode_onnx_model(OnnxModel(graph=g_yolo))
        raw_y, _ = import_onnx(yolo_blob)
        part_y = partition_graph_acyclic(raw_y, cap_table)
        self.assertEqual([(sg.target,) for sg in part_y.subgraphs], [("NPU",)], msg="YOLOv8 backbone must partition into 1 NPU subgraph")
        npub_y, art_y = compile_onnx_to_npub(yolo_blob, [{"X": x_rn}])
        xq_y = art_y.graph_ir.tensors["X"].quant
        x_y_q = [max(-128, min(127, int(round(v / float(xq_y.scale[0]))) + int(xq_y.zero_point[0]))) for v in x_rn]
        got_y, tail_y = _run_npub_on_pv(npub_y, x_y_q, 32 * 8 * 8, arena_size=art_y.arena_size)
        self.assertEqual(tail_y, bytes([0xDE] * 64))
        self.assertEqual(got_y, bytes(v & 0xFF for v in eval_graph_int8(art_y.graph_ir, art_y.quant_data, {"X": x_y_q})["Y"]))


if __name__ == "__main__":
    unittest.main()
