"""Unit & Negative-Injection Test Suite for 3.1 P1 + Phase 2A-2 Vision CNN Micro-Kernels & Auto-Tuning Infrastructure.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §3.2, §3.3, §4.2, §4.4, §4.5, §4.6, §4.7, §4.8, §4.9, §5.2, §5.3, §5.4, §6.2
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/machine_ir.py, sw/common/shape_key.py
"""
from __future__ import annotations

import contextlib
import io
import json
import random
import struct
import tempfile
import unittest
from pathlib import Path

from sw.common.shape_key import canonical_op_kind, canonical_shape_key
from sw.compiler.backend.codegen import assemble_ops, disassemble_u64
from sw.compiler.backend.pipe_scheduler import verify_static_gates
from sw.compiler.backend.weight_packer import pack_fractal_weight_int8 as compiler_pack_fractal
from sw.compiler.ir import op_contract
from sw.compiler.ir.machine_ir import PHASE2A2_HW_CAP_MASK, MachineInsn, MachineProgram
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, ENUMS, PipeId
from sw.compiler.ir.npu_sku_params import SKUS
from sw.compiler.ir.schedule_ir import LUT_SRAM_BASE, L1Slice, TensorBinding, TileSpec
from sw.compiler.isa_spec import IsaSpec
from sw.compiler.midend.graph_interpreter import shift_round_signed
from sw.kernels import (
    CACHE_SCHEMA_VERSION,
    TACTIC_POOL,
    TACTIC_REGISTRY,
    CalibratedTacticCost,
    KernelExtraConfig,
    KernelSegment,
    KernelValidationError,
    MicroKernelTemplate,
    OpFamily,
    OpTrait,
    PipeCycleBreakdown,
    SyncAnchor,
    TacticBudget,
    TacticCostCache,
    TacticCostCacheError,
    TacticEnv,
    TacticPluginError,
    TacticPool,
    TacticProposal,
    TensorRoleSpec,
    TensorShapeSpec,
    compute_resize_strip_y_off,
    emit_kernel,
    emit_kernel_ops,
    emit_kernel_segment,
    get_default_isa_sha256,
    get_default_sku_sha256,
    get_op_family,
    list_supported_kernels,
    max_ibuf_a_ic_tile_bytes,
    maxpool2d_2d_ref,
    maxpool2d_separable_5x5_ref,
    pack_conv2d_ic_sliced_weight_int8,
    query_op_tactics,
    register_tactic,
    validate_segment_events,
)
from sw.kernels.base import SCALAR_BASE, halt_op, set_event, wait_event
from verif.pv_model.npu_pv_model import PVModel, PvMemoryModel


def _make_gemm_spec(
    *,
    m_tile: int = 16,
    n_tile: int = 16,
    k_tile: int = 64,
    k_chunks: int = 1,
    m_valid: int | None = None,
    n_valid: int | None = None,
    k_last_valid: int | None = None,
    bias_en: bool = False,
    res_add_en: bool = False,
    act_type: int = 0,
    gran: int = 0,
    round_mode: int = 0,
    a_in_l1: bool = False,
    b_in_l1: bool = False,
    out_to_ddr: bool = True,
) -> TileSpec:
    mt = (m_tile + 15) // 16
    nt = (n_tile + 15) // 16
    kt = (k_tile + 7) // 8
    a_lines = mt * 16 * ((kt * 8 + 31) // 32)
    b_lines = kt * nt * 4
    out_lines = mt * 16 * ((nt * 16 + 31) // 32)
    pp = k_chunks >= 2

    def _p2(x: int) -> int:
        return 1 if x <= 1 else (1 << (x - 1).bit_length())

    a_xor = _p2(a_lines) if (pp and not a_in_l1) else 0
    b_xor = _p2(b_lines) if pp else 0

    l1_bufs = {
        "a": L1Slice(0x0000, a_lines, pp_xor=a_xor, bank_group=0),
        "b": L1Slice(0x0800, b_lines, pp_xor=b_xor, bank_group=1),
        "out": L1Slice(0x1000, out_lines, pp_xor=0, bank_group=2),
    }
    bg3_cur = 0x1800
    ext_base_ids: dict[str, int] = {}
    if not b_in_l1:
        ext_base_ids["b"] = 0
    if not a_in_l1:
        ext_base_ids["a"] = 4
    if out_to_ddr:
        ext_base_ids["out"] = 5
    if bias_en:
        l1_bufs["bias"] = L1Slice(bg3_cur, 2 * nt, bank_group=3)
        bg3_cur += 2 * nt
        ext_base_ids["bias"] = 0
    if gran == 1:
        l1_bufs["scale"] = L1Slice(bg3_cur, nt, bank_group=3)
        bg3_cur += nt
        l1_bufs["zp"] = L1Slice(bg3_cur, nt, bank_group=3)
        bg3_cur += nt
        ext_base_ids["scale"] = 0
        ext_base_ids["zp"] = 0
    if res_add_en:
        l1_bufs["res"] = L1Slice(bg3_cur, out_lines, bank_group=3)
        bg3_cur += out_lines
        ext_base_ids["res"] = 4

    q_cfg = {
        "scale_is_fp16": 0,
        "gran": gran,
        "shift_amt": 8,
        "scale_or_l1": l1_bufs["scale"].base_line if gran == 1 else 256,
        "zp_or_l1": l1_bufs["zp"].base_line if gran == 1 else 0,
    }
    p_cfg = {
        "res_add_en": int(res_add_en),
        "round_mode": round_mode,
        "act_type": act_type,
        "clamp_max": 127,
        "clamp_min": -128,
    }
    return TileSpec(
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
        bias_en=bias_en,
        res_add_en=res_add_en,
        agu_slots=(0, 1, 2, 3, 4, 5) if k_chunks >= 3 else (),
        extra={
            "sku_l1_kb": 256,
            "m_valid": m_valid if m_valid is not None else m_tile,
            "n_valid": n_valid if n_valid is not None else n_tile,
            "k_last_valid": k_last_valid if k_last_valid is not None else k_tile,
            "ext_offsets": {"a": 0, "b": 0, "bias": 0, "scale": 0, "zp": 0, "res": 0, "out": 0},
            "ext_strides_b": {"a": k_tile * k_chunks, "res": n_tile, "out": n_tile},
            "quant_cfg": q_cfg,
            "postop_cfg": p_cfg,
            "a_in_l1": a_in_l1,
            "b_in_l1": b_in_l1,
            "out_to_ddr": out_to_ddr,
        },
    )


class TestP1Kernels(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()

    def test_supported_registry(self) -> None:
        self.assertEqual(
            set(list_supported_kernels()),
            {
                "gemm_int8",
                "bias_add_int8",
                "relu_int8",
                "residual_add_int8",
                "conv2d_int8",
                "dwconv_int8",
                "maxpool2d_int8",
                "resize_int8",
                "silu_lut_int8",
                "concat_int8",
            },
        )
        # Verify canonical short aliases resolve cleanly
        for alias, expected in (
            ("gemm", "gemm_int8"),
            ("conv2d", "conv2d_int8"),
            ("dwconv", "dwconv_int8"),
            ("maxpool2d", "maxpool2d_int8"),
            ("resize", "resize_int8"),
            ("vec_sfu_lut", "silu_lut_int8"),
            ("silu_lut", "silu_lut_int8"),
            ("lut_act_int8", "silu_lut_int8"),
            ("concat", "concat_int8"),
        ):
            self.assertEqual(get_op_family(alias).op_kind, expected)

    def test_ut_krn_01_gemm_three_branches_event_conservation(self) -> None:
        for kc in (1, 2, 3, 4, 8):
            spec = _make_gemm_spec(k_chunks=kc)
            ops = emit_kernel(spec) + [halt_op()]
            rep = verify_static_gates(ops, self.isa)
            self.assertTrue(rep.passed)
            self.assertTrue(all(v == 0 for v in rep.final_events.values()))
            self.assertTrue(all(v <= 2 for v in rep.max_in_flight_events.values()))
            prog = assemble_ops(ops, self.isa)
            for mi in prog.insns:
                disassemble_u64(mi.encode_u64(), self.isa)

    def test_ut_krn_02_gemm_all_fusion_combos(self) -> None:
        for bias_en in (False, True):
            for act in (0, 1, 2):
                for res_en in (False, True):
                    for gran in (0, 1):
                        for rmode in (0, 1):
                            spec = _make_gemm_spec(
                                k_chunks=2,
                                bias_en=bias_en,
                                res_add_en=res_en,
                                act_type=act,
                                gran=gran,
                                round_mode=rmode,
                            )
                            ops = emit_kernel(spec) + [halt_op()]
                            rep = verify_static_gates(ops, self.isa)
                            self.assertTrue(rep.passed)

    def test_ut_krn_03_gemm_unaligned_tail_tiles(self) -> None:
        cases = [
            (16, 16, 8, 1, 1, 1, 1),
            (16, 16, 8, 1, 7, 13, 5),
            (16, 32, 32, 3, 13, 25, 3),   # k=67 = 32+32+3 (k_chunks=3, has_k_tail=True -> steady_cnt=0)
            (32, 48, 32, 5, 17, 33, 3),   # k=131 = 4*32 + 3 (k_chunks=5, has_k_tail=True -> steady_cnt=2)
        ]
        for mt, nt, kt, kc, mv, nv, klv in cases:
            spec = _make_gemm_spec(
                m_tile=mt, n_tile=nt, k_tile=kt, k_chunks=kc,
                m_valid=mv, n_valid=nv, k_last_valid=klv, bias_en=True,
            )
            ops = emit_kernel(spec) + [halt_op()]
            rep = verify_static_gates(ops, self.isa)
            self.assertTrue(rep.passed)

    def test_ut_krn_04_gemm_l1_cascading(self) -> None:
        spec = _make_gemm_spec(k_chunks=1, a_in_l1=True, out_to_ddr=False)
        ops = emit_kernel(spec) + [halt_op()]
        # Must not emit TMA_STORE_2D and only loads B (1 TMA_LOAD_2D)
        self.assertEqual(sum(1 for o in ops if o.mnemonic == "TMA_STORE_2D"), 0)
        self.assertEqual(sum(1 for o in ops if o.mnemonic == "TMA_LOAD_2D"), 1)
        self.assertTrue(verify_static_gates(ops, self.isa).passed)

    def test_ut_krn_04b_gemm_b_in_l1_stationary_reuse(self) -> None:
        spec = _make_gemm_spec(k_chunks=1, a_in_l1=False, b_in_l1=True, bias_en=True, out_to_ddr=True)
        # Also test bias_in_l1=True + b_in_l1=True (B-stationary NM inner tile)
        spec_reuse_aux = TileSpec(
            **{
                **spec.__dict__,
                "ext_base_ids": {k: v for k, v in spec.ext_base_ids.items() if k != "bias"},
                "extra": {**spec.extra, "bias_in_l1": True},
            }
        )
        ops = emit_kernel(spec_reuse_aux) + [halt_op()]
        tma_loads = [o for o in ops if o.mnemonic == "TMA_LOAD_2D"]
        self.assertEqual(len(tma_loads), 1)
        self.assertEqual(tma_loads[0].dst, spec.l1_bufs["a"].base_line)
        self.assertNotIn("b", spec_reuse_aux.ext_base_ids)
        rep = verify_static_gates(ops, self.isa)
        self.assertTrue(rep.passed)
        prog = assemble_ops(ops, self.isa)
        for mi in prog.insns:
            disassemble_u64(mi.encode_u64(), self.isa)

    def test_ut_krn_05_bias_add_single_and_multi_row(self) -> None:
        for m_val, n_val in ((1, 16), (13, 25)):
            stride = (n_val + 31) // 32
            spec = TileSpec(
                op_kind="bias_add_int8",
                m_tile=((m_val + 15) // 16) * 16,
                n_tile=((n_val + 15) // 16) * 16,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, m_val * stride, bank_group=0),
                    "out": L1Slice(0x1000, m_val * stride, bank_group=2),
                    "bias": L1Slice(0x1800, stride, bank_group=3),
                },
                acc_bank_id=0,
                ext_base_ids={"a": 4, "bias": 0, "out": 5},
                agu_slots=(0, 1) if m_val > 1 else (),
                extra={"m_valid": m_val, "n_valid": n_val},
            )
            ops = emit_kernel(spec) + [halt_op()]
            if m_val == 1:
                self.assertEqual(sum(1 for o in ops if o.mnemonic == "LOOP_BEGIN"), 0)
            else:
                self.assertEqual(sum(1 for o in ops if o.mnemonic == "LOOP_BEGIN"), 1)
            self.assertTrue(verify_static_gates(ops, self.isa).passed)

    def test_ut_krn_06_relu_sym_and_asym(self) -> None:
        for zp in (0, -12):
            m_val, n_val = 13, 33
            stride = (n_val + 31) // 32
            spec = TileSpec(
                op_kind="relu_int8",
                m_tile=16,
                n_tile=48,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, m_val * stride, bank_group=0),
                    "out": L1Slice(0x1000, m_val * stride, bank_group=2),
                },
                acc_bank_id=0,
                ext_base_ids={"a": 4, "out": 5},
                extra={"m_valid": m_val, "n_valid": n_val, "relu_zp": zp},
            )
            ops = emit_kernel(spec) + [halt_op()]
            self.assertEqual(sum(1 for o in ops if o.mnemonic == "MOVI"), 0 if zp == 0 else 1)
            self.assertTrue(verify_static_gates(ops, self.isa).passed)

    def test_ut_krn_07_residual_add(self) -> None:
        m_val, n_val = 7, 19
        stride = (n_val + 31) // 32
        spec = TileSpec(
            op_kind="residual_add_int8",
            m_tile=16,
            n_tile=32,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, m_val * stride, bank_group=0),
                "out": L1Slice(0x1000, m_val * stride, bank_group=2),
                "res": L1Slice(0x1800, m_val * stride, bank_group=3),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "res": 1, "out": 5},
            extra={"m_valid": m_val, "n_valid": n_val},
        )
        ops = emit_kernel(spec) + [halt_op()]
        self.assertTrue(verify_static_gates(ops, self.isa).passed)

    # ── Negative Injection Validation Tests (UT-KRN-NEG-01..06) ──

    def test_neg_01_acc_oob(self) -> None:
        spec = _make_gemm_spec(m_tile=64, n_tile=128, k_tile=32, k_chunks=1)
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel(spec)
        self.assertEqual(ctx.exception.code, "E_KRN_ACC_OOB")

    def test_neg_02_pp_xor_aliasing(self) -> None:
        spec = _make_gemm_spec(k_chunks=1)
        bad = TileSpec(
            **{
                **spec.__dict__,
                "l1_bufs": {
                    **spec.l1_bufs,
                    "a": L1Slice(0x0040, 64, pp_xor=0x0040, bank_group=0),
                },
            }
        )
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel(bad)
        self.assertEqual(ctx.exception.code, "E_KRN_L1_OOB_OR_OVERLAP")

    def test_neg_03_event_duplicate_and_oob(self) -> None:
        spec = _make_gemm_spec(k_chunks=1)
        bad = TileSpec(**{**spec.__dict__, "extra": {**spec.extra, "events": {"tma_to_mxu": 0, "mxu_to_ppu": 0, "ppu_to_st": 3}}})
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel(bad)
        self.assertEqual(ctx.exception.code, "E_KRN_EVENT_INVALID")

        bad2 = TileSpec(**{**spec.__dict__, "extra": {**spec.extra, "events": {"tma_to_mxu": 16, "mxu_to_ppu": 2, "ppu_to_st": 3}}})
        with self.assertRaises(KernelValidationError) as ctx2:
            emit_kernel(bad2)
        self.assertEqual(ctx2.exception.code, "E_KRN_EVENT_INVALID")

    def test_neg_04_agu_short_and_dup(self) -> None:
        spec = _make_gemm_spec(k_chunks=4)
        bad = TileSpec(**{**spec.__dict__, "agu_slots": (0, 1, 2, 3)})
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel(bad)
        self.assertEqual(ctx.exception.code, "E_KRN_AGU_INVALID")

        bad2 = TileSpec(**{**spec.__dict__, "agu_slots": (0, 1, 2, 2, 4, 5)})
        with self.assertRaises(KernelValidationError) as ctx2:
            emit_kernel(bad2)
        self.assertEqual(ctx2.exception.code, "E_KRN_AGU_INVALID")

    def test_neg_05_res_add_mismatch(self) -> None:
        spec = _make_gemm_spec(k_chunks=1, res_add_en=True)
        bad_post = dict(spec.extra["postop_cfg"])
        bad_post["res_add_en"] = 0
        bad = TileSpec(**{**spec.__dict__, "extra": {**spec.extra, "postop_cfg": bad_post}})
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel(bad)
        self.assertEqual(ctx.exception.code, "E_KRN_CSR_RANGE_ERR")

    def test_neg_06_per_ch_missing_zp_and_casc_kchunks(self) -> None:
        spec = _make_gemm_spec(k_chunks=1, gran=1)
        l1_no_zp = {k: v for k, v in spec.l1_bufs.items() if k != "zp"}
        bad = TileSpec(**{**spec.__dict__, "l1_bufs": l1_no_zp})
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel(bad)
        self.assertEqual(ctx.exception.code, "E_KRN_BUF_MISSING")

        bad_casc = _make_gemm_spec(k_chunks=2, a_in_l1=True)
        with self.assertRaises(KernelValidationError) as ctx2:
            emit_kernel(bad_casc)
        self.assertEqual(ctx2.exception.code, "E_KRN_SHAPE_INVALID")

        bad_b_l1 = _make_gemm_spec(k_chunks=2, b_in_l1=True)
        with self.assertRaises(KernelValidationError) as ctx3:
            emit_kernel(bad_b_l1)
        self.assertEqual(ctx3.exception.code, "E_KRN_SHAPE_INVALID")

        spec_no_b = _make_gemm_spec(k_chunks=1, b_in_l1=False)
        bad_no_b = TileSpec(**{**spec_no_b.__dict__, "ext_base_ids": {k: v for k, v in spec_no_b.ext_base_ids.items() if k != "b"}})
        with self.assertRaises(KernelValidationError) as ctx4:
            emit_kernel(bad_no_b)
        self.assertEqual(ctx4.exception.code, "E_KRN_EXT_BASE_INVALID")

    # ── 5-Item White-Box Contracts, TensorBinding & TacticPool Tests (UT-KRN-08..12) ──

    def test_ut_krn_08_five_whitebox_contracts_all_four_ops(self) -> None:
        sku = SKUS["GEN1_4T"]
        for op_kind in ("gemm_int8", "bias_add_int8", "relu_int8", "residual_add_int8"):
            fam = get_op_family(op_kind)
            trait = fam.get_trait()
            self.assertEqual(trait.op_kind, op_kind)
            self.assertEqual(trait.uses_acc, op_kind == "gemm_int8")

            ld = fam.layout_dtype()
            self.assertEqual(ld.output_layout, "ND")
            self.assertIn(("INT8", "INT8", "INT8"), ld.supported_dtypes)
            self.assertEqual(ld.has_weight_packer, op_kind == "gemm_int8")

            fs = fam.fusion_sharding()
            self.assertIn("NONE", fs.supported_sharding_modes)
            if op_kind == "gemm_int8":
                self.assertIn("BiasAdd", fs.ppu_fusable_epilogues)
                self.assertIn("Relu", fs.ppu_fusable_epilogues)
            else:
                self.assertEqual(fs.ppu_fusable_epilogues, ())

            res = fam.resources(16, 64 if op_kind == "gemm_int8" else 1, 64, bias_en=(op_kind == "gemm_int8"))
            self.assertEqual(res.uses_acc, op_kind == "gemm_int8")
            if op_kind == "gemm_int8":
                self.assertEqual(res.acc_bytes, 4096)
            else:
                self.assertEqual(res.acc_bytes, 0)

            env = TacticEnv(
                sku_name="GEN1_4T",
                sku_params=sku,
                m_total=64,
                k_total=64 if op_kind == "gemm_int8" else 1,
                n_total=64,
                bias_en=(op_kind == "gemm_int8"),
            )
            props = query_op_tactics(op_kind, env)
            self.assertGreaterEqual(len(props), 1)
            self.assertEqual(props[0].op_kind, op_kind)
            self.assertGreater(props[0].pipe_cycles.total_cycles, 0)
            self.assertEqual(props[0].pipe_cycles.cost_source, "analytical")
            self.assertGreaterEqual(len(props[0].expected_bindings), 2)

        # Verify gemm_int8 weight packing callback matches compiler_pack_fractal byte-for-byte
        gemm_fam = get_op_family("gemm_int8")
        w_raw = [(i * 7 - 53) % 127 for i in range(13 * 25)]
        packed_krn = gemm_fam.pack_weights(
            w_raw, k_total=13, n_total=25, k_tile=16, n_tile=32, k_chunks=1, n_chunks=1
        )
        packed_ref = compiler_pack_fractal(w_raw, 13, 25, 16, 32, 1, 1)
        self.assertEqual(packed_krn, packed_ref)

        # VEC ops reject pack_weights()
        with self.assertRaises(KernelValidationError) as ctx_vec:
            get_op_family("relu_int8").pack_weights(
                [], k_total=1, n_total=16, k_tile=1, n_tile=16, k_chunks=1, n_chunks=1
            )
        self.assertEqual(ctx_vec.exception.code, "E_KRN_UNSUPPORTED_OP")

    def test_ut_krn_09_tensor_binding_driven_emission_zero_bool_switches(self) -> None:
        # Build GEMM TileSpec with ZERO *_in_l1 / out_to_ddr keys in extra — driven purely by tensor_bindings
        base_spec = _make_gemm_spec(k_chunks=1, bias_en=True, res_add_en=False, gran=1)
        clean_extra = {
            k: v
            for k, v in base_spec.extra.items()
            if k not in ("a_in_l1", "b_in_l1", "bias_in_l1", "res_in_l1", "quant_l1_loaded", "out_to_ddr")
        }
        bindings = (
            TensorBinding(name="a", loc="L1", addr=0x0000, already_loaded=True, keep_in_l1=False, bank_group=0),
            TensorBinding(name="b", loc="DDR", addr=0, already_loaded=False, keep_in_l1=False, bank_group=1),
            TensorBinding(name="bias", loc="L1", addr=0x1800, already_loaded=True, keep_in_l1=False, bank_group=3),
            TensorBinding(name="scale", loc="L1", addr=0x1802, already_loaded=True, keep_in_l1=False, bank_group=3),
            TensorBinding(name="zp", loc="L1", addr=0x1803, already_loaded=True, keep_in_l1=False, bank_group=3),
            TensorBinding(name="out", loc="L1", addr=0x1000, already_loaded=False, keep_in_l1=True, bank_group=2),
        )
        tb_spec = TileSpec(
            **{
                **base_spec.__dict__,
                "ext_base_ids": {"b": 0},
                "extra": clean_extra,
                "tensor_bindings": bindings,
            }
        )
        cfg = KernelExtraConfig.from_tile_spec(tb_spec)
        self.assertTrue(cfg.a_in_l1)
        self.assertFalse(cfg.b_in_l1)
        self.assertTrue(cfg.bias_in_l1)
        self.assertTrue(cfg.quant_l1_loaded)
        self.assertFalse(cfg.out_to_ddr)

        ops = emit_kernel_ops(tb_spec) + [halt_op()]
        self.assertEqual(sum(1 for o in ops if o.mnemonic == "TMA_LOAD_2D"), 1)  # only B loaded
        self.assertEqual(sum(1 for o in ops if o.mnemonic == "TMA_STORE_2D"), 0)  # out kept in L1
        self.assertTrue(verify_static_gates(ops, self.isa).passed)

        # Also test VEC relu_int8 driven purely by TensorBinding (zero DDR traffic cascaded ReLU)
        vec_spec = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=64,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 32, bank_group=0), "out": L1Slice(0x1000, 32, bank_group=2)},
            acc_bank_id=0,
            ext_base_ids={},
            extra={"m_valid": 16, "n_valid": 64},
            tensor_bindings=(
                TensorBinding(name="a", loc="L1", addr=0x0000, already_loaded=True, keep_in_l1=False, bank_group=0),
                TensorBinding(name="out", loc="L1", addr=0x1000, already_loaded=False, keep_in_l1=True, bank_group=2),
            ),
        )
        vec_ops = emit_kernel_ops(vec_spec) + [halt_op()]
        self.assertEqual(sum(1 for o in vec_ops if o.mnemonic == "TMA_LOAD_2D"), 0)
        self.assertEqual(sum(1 for o in vec_ops if o.mnemonic == "TMA_STORE_2D"), 0)
        self.assertTrue(verify_static_gates(vec_ops, self.isa).passed)

    def test_ut_krn_10_tactic_pool_zero_intrusion_decorator(self) -> None:
        tactic_id = "tier2_ut_custom_fast"

        @register_tactic("relu_int8", tactic_id, tier=2)
        def _custom_relu_tactic(env: TacticEnv, cost_cache: TacticCostCache | None):
            fam = get_op_family("relu_int8")
            res = fam.resources(env.m_total, 1, env.n_total)
            return [
                TacticProposal(
                    op_kind="relu_int8",
                    tactic_id=tactic_id,
                    tier=2,
                    m_tile=env.m_total,
                    k_tile=1,
                    n_tile=env.n_total,
                    m_chunks=1,
                    k_chunks=1,
                    n_chunks=1,
                    loop_order="MN",
                    inter_tile_pp=False,
                    resources=res,
                    expected_bindings=(
                        TensorBinding(name="a", loc="L1", already_loaded=True, bank_group=0),
                        TensorBinding(name="out", loc="L1", keep_in_l1=True, bank_group=2),
                    ),
                    pipe_cycles=PipeCycleBreakdown(0, 0, 0, 7, 0, total_cycles=7, cost_source="analytical"),
                    ddr_read_bytes=0,
                    est_mfu=0.0,
                    notes="Synthetic UT custom tactic",
                )
            ]

        try:
            self.assertIn(tactic_id, TACTIC_POOL.list_tactics("relu_int8"))
            env = TacticEnv(sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"], m_total=16, k_total=1, n_total=64)
            props = query_op_tactics("relu_int8", env)
            self.assertEqual(props[0].tactic_id, tactic_id)
            self.assertEqual(props[0].pipe_cycles.total_cycles, 7)
        finally:
            TACTIC_POOL.unregister("relu_int8", tactic_id)
        self.assertNotIn(tactic_id, TACTIC_POOL.list_tactics("relu_int8"))

    def test_ut_krn_11_tactic_cost_cache_overrides_analytical(self) -> None:
        env = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=SKUS["GEN1_4T"],
            m_total=64,
            k_total=192,
            n_total=192,
            bias_en=True,
        )
        baseline = query_op_tactics("gemm_int8", env)
        self.assertGreaterEqual(len(baseline), 2)
        target_tactic = baseline[-1].tactic_id
        self.assertEqual(baseline[-1].pipe_cycles.cost_source, "analytical")

        cache = TacticCostCache()
        cache.put(
            CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="gemm_int8",
                tactic_id=target_tactic,
                shape_key=env.shape_key,
                ca_cycles=123,
                est_mfu=0.91,
            )
        )
        calibrated = query_op_tactics("gemm_int8", env, cost_cache=cache)
        self.assertEqual(calibrated[0].tactic_id, target_tactic)
        self.assertEqual(calibrated[0].pipe_cycles.total_cycles, 123)
        self.assertEqual(calibrated[0].pipe_cycles.cost_source, "ca_cache")
        self.assertAlmostEqual(calibrated[0].est_mfu, 0.91)

    def test_ut_krn_12_large_dim_non_acc_vec_no_acc_16kb_error(self) -> None:
        # 16x1024 would exceed 16 KB ACC if mistakenly checked (16*1024*4 = 64 KB > 16 KB)
        fam = get_op_family("relu_int8")
        res = fam.resources(16, 1, 1024)
        self.assertFalse(res.uses_acc)
        self.assertEqual(res.acc_bytes, 0)
        self.assertEqual(res.l1_buffers["a"].lines, 16 * 32)

        env = TacticEnv(sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"], m_total=16, k_total=1, n_total=1024)
        props = query_op_tactics("relu_int8", env)
        self.assertEqual(props[0].n_tile, 1024)
        self.assertEqual(props[0].n_chunks, 1)

        spec = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=1024,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 512, bank_group=0), "out": L1Slice(0x1000, 512, bank_group=2)},
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
            extra={"m_valid": 16, "n_valid": 1024},
        )
        ops = emit_kernel_ops(spec) + [halt_op()]
        self.assertTrue(verify_static_gates(ops, self.isa).passed)

    # ── Contract v2 Upgrade Tests (UT-KRN-13..16) ──

    def test_ut_krn_13_contract_v2_reexport_and_role_specs_bind_roles(self) -> None:
        # 1. Verify sw.kernels.base re-exports SSOT types directly from sw.compiler.ir.op_contract
        self.assertIs(OpTrait, op_contract.OpTrait)
        self.assertIs(TensorRoleSpec, op_contract.TensorRoleSpec)
        self.assertIs(TacticBudget, op_contract.TacticBudget)
        self.assertIs(TacticPool, op_contract.TacticPool)
        self.assertIs(TACTIC_POOL, op_contract.TACTIC_POOL)
        self.assertIs(OpFamily, op_contract.OpFamily)
        self.assertIs(SyncAnchor, op_contract.SyncAnchor)
        self.assertIs(KernelSegment, op_contract.KernelSegment)
        self.assertTrue(issubclass(MicroKernelTemplate, op_contract.OpFamily))

        # 2. Verify declarative role_specs & cascadable_strip_axes across all 4 operators
        expected_roles = {
            "gemm_int8": ("a", "b", "bias", "scale", "zp", "res", "out"),
            "bias_add_int8": ("a", "bias", "out"),
            "relu_int8": ("a", "out"),
            "residual_add_int8": ("a", "res", "out"),
        }
        for op_kind, roles_exp in expected_roles.items():
            fam = get_op_family(op_kind)
            trait = fam.get_trait()
            self.assertEqual(tuple(rs.role for rs in trait.role_specs), roles_exp)
            self.assertEqual(trait.cascadable_strip_axes, ("M",))

        # 3. Verify bind_roles() without any `if trait.uses_acc` branch
        gemm = get_op_family("gemm_int8")
        self.assertEqual(gemm.bind_roles(["x0", "w0"], ["y0"]), {"a": "x0", "b": "w0", "out": "y0"})
        self.assertEqual(
            gemm.bind_roles(["x0", "w0", "b0", "r0"], ["y0"]),
            {"a": "x0", "b": "w0", "bias": "b0", "res": "r0", "out": "y0"},
        )
        self.assertEqual(
            gemm.bind_roles(["x0", "w0", "r0"], ["y0"], {"bias_en": False, "res_add_en": True}),
            {"a": "x0", "b": "w0", "res": "r0", "out": "y0"},
        )
        self.assertEqual(
            gemm.bind_roles(["x0", "w0"], ["y0"], {"scale": "sc0", "zp": "zp0"}),
            {"a": "x0", "b": "w0", "scale": "sc0", "zp": "zp0", "out": "y0"},
        )
        self.assertEqual(
            get_op_family("bias_add_int8").bind_roles(["x0", "b0"], ["y0"]),
            {"a": "x0", "bias": "b0", "out": "y0"},
        )
        self.assertEqual(
            get_op_family("relu_int8").bind_roles(["x0"], ["y0"]),
            {"a": "x0", "out": "y0"},
        )
        self.assertEqual(
            get_op_family("residual_add_int8").bind_roles(["x0", "r0"], ["y0"]),
            {"a": "x0", "res": "r0", "out": "y0"},
        )

    def test_ut_krn_14_external_tile_constraints_and_proposal_v2_fields(self) -> None:
        sku = SKUS["GEN1_4T"]
        # GEMM locked on M=16 for multi-tile strip cascading
        env_m = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=sku,
            m_total=64,
            k_total=64,
            n_total=64,
            bias_en=True,
            external_tile_constraints={"M": 16},
        )
        gemm_props = query_op_tactics("gemm_int8", env_m)
        self.assertGreaterEqual(len(gemm_props), 1)
        for p in gemm_props:
            self.assertEqual(p.m_tile, 16)
            self.assertEqual(p.tile_axes["M"], 16)
            self.assertEqual(p.chunk_axes["M"], 4)
            self.assertEqual(p.strip_axis, "M")
            self.assertGreater(p.strip_row_stride_lines, 0)
            self.assertEqual(p.candidate_layouts.get("a"), "ND")
            self.assertEqual(p.candidate_layouts.get("b"), "FRACTAL_6D")
            self.assertEqual(p.candidate_layouts.get("bias"), "1D")
            self.assertEqual(p.candidate_layouts.get("out"), "ND")

        # GEMM locked on N=32
        env_n = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=sku,
            m_total=64,
            k_total=64,
            n_total=64,
            external_tile_constraints={"N": 32},
        )
        gemm_n_props = query_op_tactics("gemm_int8", env_n)
        self.assertGreaterEqual(len(gemm_n_props), 1)
        for p in gemm_n_props:
            self.assertEqual(p.n_tile, 32)
            self.assertEqual(p.tile_axes["N"], 32)
            self.assertEqual(p.chunk_axes["N"], 2)

        # VEC ops locked on M=16 with cascade_in_l1=True (multi-tile M-strip cascade)
        for op_kind in ("bias_add_int8", "relu_int8", "residual_add_int8"):
            env_v = TacticEnv(
                sku_name="GEN1_4T",
                sku_params=sku,
                m_total=64,
                k_total=1,
                n_total=64,
                cascade_in_l1=True,
                external_tile_constraints={"M": 16},
            )
            props = query_op_tactics(op_kind, env_v)
            tactic_ids = {p.tactic_id for p in props}
            self.assertIn("tier1_vec_row_strip", tactic_ids)
            self.assertIn("tier2_vec_l1_cascade", tactic_ids)
            for p in props:
                self.assertEqual(p.m_tile, 16)
                self.assertEqual(p.m_chunks, 4)
                self.assertEqual(p.tile_axes, {"M": 16, "N": 64})
                self.assertEqual(p.chunk_axes, {"M": 4, "N": 1})
                self.assertEqual(p.strip_axis, "M")
                self.assertEqual(p.strip_row_stride_lines, 2)
                self.assertEqual(p.candidate_layouts["a"], "ND")
                self.assertEqual(p.candidate_layouts["out"], "ND")

    def test_ut_krn_15_filter_by_budget_and_pinned_inputs_exclusion(self) -> None:
        sku = SKUS["GEN1_4T"]
        # Zero remaining BG0 lines: without pinned_inputs, gemm_int8 fails filter_by_budget=True
        tight_bg0 = TacticBudget(avail_l1_bg_lines=(0, 2048, 2048, 2048))
        env_unpinned = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=sku,
            m_total=32,
            k_total=64,
            n_total=32,
            budget=tight_bg0,
        )
        self.assertGreater(len(query_op_tactics("gemm_int8", env_unpinned, filter_by_budget=False)), 0)
        self.assertEqual(query_op_tactics("gemm_int8", env_unpinned, filter_by_budget=True), [])

        # Pinning role 'a' (BG0) prevents double deduction so filter_by_budget=True succeeds
        env_pinned = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=sku,
            m_total=32,
            k_total=64,
            n_total=32,
            cascade_in_l1=True,
            budget=tight_bg0,
            pinned_inputs={"a": L1Slice(0x0000, 64, bank_group=0)},
        )
        pinned_props = query_op_tactics("gemm_int8", env_pinned, filter_by_budget=True)
        self.assertGreaterEqual(len(pinned_props), 1)
        self.assertTrue(all(p.resources.fits_budget(tight_bg0, pinned_roles=("a",)) for p in pinned_props))

        # Same pinned_inputs check for VEC relu_int8
        env_vec_unpinned = TacticEnv(
            sku_name="GEN1_4T", sku_params=sku, m_total=16, k_total=1, n_total=64, budget=tight_bg0
        )
        self.assertEqual(query_op_tactics("relu_int8", env_vec_unpinned, filter_by_budget=True), [])
        env_vec_pinned = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=sku,
            m_total=16,
            k_total=1,
            n_total=64,
            cascade_in_l1=True,
            budget=tight_bg0,
            pinned_inputs={"a": L1Slice(0x0000, 32, bank_group=0)},
        )
        vec_pinned_props = query_op_tactics("relu_int8", env_vec_pinned, filter_by_budget=True)
        self.assertGreaterEqual(len(vec_pinned_props), 1)

        # Tier-1 fallback downgrades tile size to fit a tight symmetric L1 budget
        tight_all = TacticBudget(avail_l1_bg_lines=(64, 64, 64, 64))
        env_tight = TacticEnv(
            sku_name="GEN1_4T", sku_params=sku, m_total=64, k_total=64, n_total=64, budget=tight_all
        )
        fit_props = query_op_tactics("gemm_int8", env_tight, filter_by_budget=True)
        self.assertGreaterEqual(len(fit_props), 1)
        self.assertTrue(all(p.resources.fits_budget(tight_all) for p in fit_props))

    def test_ut_krn_16_emit_segment_explicit_out_of_loop_sync_anchors(self) -> None:
        def _assert_out_of_loop_anchors(seg: KernelSegment) -> None:
            seg.validate()
            # Compute actual loop depth at each op index (LOOP_BEGIN / LOOP_END themselves are loop_depth 0 boundaries)
            depth = 0
            op_depths: list[int] = []
            for op in seg.ops:
                if op.mnemonic == "LOOP_END":
                    depth -= 1
                    op_depths.append(depth)
                elif op.mnemonic == "LOOP_BEGIN":
                    op_depths.append(depth)
                    depth += 1
                else:
                    op_depths.append(depth)
            self.assertEqual(depth, 0)
            self.assertGreater(len(seg.anchors), 0)
            for a in seg.anchors:
                self.assertEqual(a.loop_depth, 0)
                self.assertTrue(0 <= a.op_index < len(seg.ops))
                self.assertEqual(op_depths[a.op_index], 0, f"Anchor {a} points inside loop body")

        # 1. GEMM across k_chunks in {1, 2, 3, 5} with aux tensors & K-tail
        for kc, klv in ((1, 64), (2, 64), (3, 64), (5, 13)):
            spec = _make_gemm_spec(
                m_tile=16, n_tile=32, k_tile=32 if kc >= 3 else 64, k_chunks=kc,
                k_last_valid=klv if kc == 5 else (32 if kc >= 3 else 64),
                bias_en=True, res_add_en=True, gran=1,
            )
            seg = emit_kernel_segment(spec)
            _assert_out_of_loop_anchors(seg)
            self.assertEqual(list(seg.ops), emit_kernel(spec))
            self.assertEqual(len(seg.anchors_for_role("a", "l1_read_start")), 1)
            self.assertEqual(len(seg.anchors_for_role("a", "l1_read_end")), 1)
            self.assertEqual(len(seg.anchors_for_role("out", "l1_write_end")), 1)
            self.assertEqual(len(seg.anchors_for_role("out", "l1_read_end")), 1)

        # 2. GEMM L1-cascaded (a_in_l1=True, out_to_ddr=False) omits TMA_LD(a) & TMA_ST(out) anchors
        spec_casc = _make_gemm_spec(k_chunks=1, a_in_l1=True, out_to_ddr=False)
        seg_casc = emit_kernel_segment(spec_casc)
        _assert_out_of_loop_anchors(seg_casc)
        self.assertEqual(seg_casc.anchors_for_role("a", "l1_write_start"), ())
        self.assertEqual(seg_casc.anchors_for_role("out", "l1_read_start"), ())
        self.assertEqual(seg_casc.anchors_for_role("a", "l1_read_start")[0].pipe, "MXU")
        self.assertEqual(seg_casc.anchors_for_role("out", "l1_write_end")[0].pipe, "PPU")

        # 3. BiasAdd single-row (m=1) & multi-row looped (m=13) — anchors strictly outside LOOP
        for m_val, n_val in ((1, 16), (13, 25)):
            stride = (n_val + 31) // 32
            spec_b = TileSpec(
                op_kind="bias_add_int8",
                m_tile=((m_val + 15) // 16) * 16,
                n_tile=((n_val + 15) // 16) * 16,
                k_tile=1, k_chunks=1, act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, m_val * stride, bank_group=0),
                    "out": L1Slice(0x1000, m_val * stride, bank_group=2),
                    "bias": L1Slice(0x1800, stride, bank_group=3),
                },
                acc_bank_id=0, ext_base_ids={"a": 4, "bias": 0, "out": 5},
                agu_slots=(0, 1) if m_val > 1 else (),
                extra={"m_valid": m_val, "n_valid": n_val},
            )
            seg_b = emit_kernel_segment(spec_b)
            _assert_out_of_loop_anchors(seg_b)
            if m_val > 1:
                a_start = seg_b.anchors_for_role("a", "l1_read_start")[0]
                a_end = seg_b.anchors_for_role("a", "l1_read_end")[0]
                self.assertEqual(seg_b.ops[a_start.op_index].mnemonic, "LOOP_BEGIN")
                self.assertEqual(seg_b.ops[a_end.op_index].mnemonic, "LOOP_END")

        # 4. Relu & ResidualAdd
        spec_r = TileSpec(
            op_kind="relu_int8", m_tile=16, n_tile=32, k_tile=1, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 16, bank_group=0), "out": L1Slice(0x1000, 16, bank_group=2)},
            acc_bank_id=0, ext_base_ids={"a": 4, "out": 5}, extra={"m_valid": 16, "n_valid": 32},
        )
        seg_r = emit_kernel_segment(spec_r)
        _assert_out_of_loop_anchors(seg_r)
        self.assertEqual(seg_r.anchors_for_role("out", "l1_write_end")[0].pipe, "VEC")

        spec_res = TileSpec(
            op_kind="residual_add_int8", m_tile=16, n_tile=32, k_tile=1, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 16, bank_group=0),
                "out": L1Slice(0x1000, 16, bank_group=2),
                "res": L1Slice(0x1800, 16, bank_group=3),
            },
            acc_bank_id=0, ext_base_ids={"a": 4, "res": 1, "out": 5}, extra={"m_valid": 16, "n_valid": 32},
        )
        seg_res = emit_kernel_segment(spec_res)
        _assert_out_of_loop_anchors(seg_res)
        self.assertEqual(len(seg_res.anchors_for_role("res", "l1_read_end")), 1)

    # ── SW-ECO-01..03 & k_chunks==2 / per_channel Sync Tests (UT-KRN-17..20) ──

    def test_ut_krn_17_sw_eco01_intra_event_count_and_virtual_local_events(self) -> None:
        # 1. ResourceDemand.intra_event_count populated accurately across all 4 ops
        gemm = get_op_family("gemm_int8")
        self.assertEqual(gemm.resources(16, 64, 64, k_chunks=1).intra_event_count, 3)
        self.assertEqual(gemm.resources(16, 64, 64, k_chunks=3).intra_event_count, 4)
        self.assertEqual(gemm.resources(16, 64, 64, k_chunks=3, bias_en=True).intra_event_count, 5)
        for vop in ("bias_add_int8", "relu_int8", "residual_add_int8"):
            self.assertEqual(get_op_family(vop).resources(16, 1, 64).intra_event_count, 2)

        # 2. GEMM virtual local events 0..k-1 vs legacy extra["events"] compatibility
        for kc, bias_en, out_to_ddr, exp_k in (
            (1, False, False, 2),
            (1, False, True, 3),
            (2, False, True, 3),
            (3, False, True, 4),
            (3, True, True, 5),
        ):
            spec = _make_gemm_spec(k_chunks=kc, bias_en=bias_en, out_to_ddr=out_to_ddr)
            vspec = TileSpec(**{**spec.__dict__, "extra": {**spec.extra, "virtual_events": True}})
            seg = emit_kernel_segment(vspec)
            self.assertEqual(seg.intra_event_count, exp_k)
            self.assertEqual(seg.used_events, tuple(range(exp_k)))
            self.assertTrue(verify_static_gates(list(seg.ops) + [halt_op()], self.isa).passed)

        # Legacy explicit extra["events"] still honored smoothly
        spec_leg = _make_gemm_spec(k_chunks=1, bias_en=False, out_to_ddr=True)
        spec_custom = TileSpec(
            **{
                **spec_leg.__dict__,
                "extra": {
                    **spec_leg.extra,
                    "events": {"tma_to_mxu": 7, "mxu_to_ppu": 9, "ppu_to_st": 11},
                },
            }
        )
        seg_custom = emit_kernel_segment(spec_custom)
        self.assertEqual(seg_custom.used_events, (7, 9, 11))
        self.assertEqual(seg_custom.intra_event_count, 3)

        # 3. VEC virtual local events 0..k-1 (no hardcoded slots 5/13 when virtual_events=True)
        vec_specs = [
            TileSpec(
                op_kind="relu_int8", m_tile=16, n_tile=32, k_tile=1, k_chunks=1,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={"a": L1Slice(0x0000, 16, bank_group=0), "out": L1Slice(0x1000, 16, bank_group=2)},
                acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
                extra={"m_valid": 16, "n_valid": 32, "virtual_events": True},
            ),
            TileSpec(
                op_kind="bias_add_int8", m_tile=16, n_tile=32, k_tile=1, k_chunks=1,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, 16, bank_group=0),
                    "out": L1Slice(0x1000, 16, bank_group=2),
                    "bias": L1Slice(0x1800, 1, bank_group=3),
                },
                acc_bank_id=0, ext_base_ids={"a": 4, "bias": 0, "out": 5},
                agu_slots=(0, 1),
                extra={"m_valid": 16, "n_valid": 32, "events": "virtual"},
            ),
            TileSpec(
                op_kind="residual_add_int8", m_tile=16, n_tile=32, k_tile=1, k_chunks=1,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, 16, bank_group=0),
                    "out": L1Slice(0x1000, 16, bank_group=2),
                    "res": L1Slice(0x1800, 16, bank_group=3),
                },
                acc_bank_id=0, ext_base_ids={"a": 4, "res": 1, "out": 5},
                extra={"m_valid": 16, "n_valid": 32, "virtual_events": True},
            ),
        ]
        for vs in vec_specs:
            seg_v = emit_kernel_segment(vs)
            self.assertEqual(seg_v.used_events, (0, 1))
            self.assertEqual(seg_v.intra_event_count, 2)
            self.assertTrue(verify_static_gates(list(seg_v.ops) + [halt_op()], self.isa).passed)

        # Fully cascaded VEC op emits 0 events under virtual_events=True
        vec_casc = TileSpec(
            op_kind="relu_int8", m_tile=16, n_tile=32, k_tile=1, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 16, bank_group=0), "out": L1Slice(0x1000, 16, bank_group=2)},
            acc_bank_id=0, ext_base_ids={},
            extra={"m_valid": 16, "n_valid": 32, "virtual_events": True},
            tensor_bindings=(
                TensorBinding("a", loc="L1", addr=0x0000, already_loaded=True, bank_group=0),
                TensorBinding("out", loc="L1", addr=0x1000, keep_in_l1=True, bank_group=2),
            ),
        )
        seg_vc = emit_kernel_segment(vec_casc)
        self.assertEqual(seg_vc.used_events, ())
        self.assertEqual(seg_vc.intra_event_count, 0)

        # 4. UT-KRN-05 negative: intra_event_count > 16 or unbalanced #SET != #WAIT -> E_KRN_EVENT_INVALID
        spec_ovf = TileSpec(**{**spec_leg.__dict__, "extra": {**spec_leg.extra, "intra_event_count": 17}})
        with self.assertRaises(KernelValidationError) as ctx_ovf:
            emit_kernel_segment(spec_ovf)
        self.assertEqual(ctx_ovf.exception.code, "E_KRN_EVENT_INVALID")

        with self.assertRaises(KernelValidationError) as ctx_unbal:
            validate_segment_events([set_event(PipeId.TMA_LD, 1 << 0)])
        self.assertEqual(ctx_unbal.exception.code, "E_KRN_EVENT_INVALID")

        with self.assertRaises(KernelValidationError) as ctx_cnt:
            validate_segment_events(
                [set_event(PipeId.TMA_LD, 1 << 0), wait_event(PipeId.MXU, 1 << 0)],
                intra_event_count=17,
            )
        self.assertEqual(ctx_cnt.exception.code, "E_KRN_EVENT_INVALID")

    def test_ut_krn_18_sw_eco02_cross_bg_pong_bank_group_pp_xor_and_180deg_agu(self) -> None:
        gemm = get_op_family("gemm_int8")
        budget_256k = TacticBudget.from_sku_params(SKUS["GEN1_4T"])

        # 1. Light-Aux double-buffered GEMM declares b.pong_bank_group == 3 (BG1 <-> BG3)
        #    48 KB weight macro-tile (16x256x192 -> b_lines=1536): fits without false OOM!
        res_xbg = gemm.resources(
            16, 256, 192, k_chunks=2, bias_en=True, per_channel=True, res_add_en=False, double_buf=True
        )
        self.assertEqual(res_xbg.l1_buffers["b"].bank_group, 1)
        self.assertEqual(res_xbg.l1_buffers["b"].pong_bank_group, 3)
        self.assertEqual(res_xbg.l1_bg_lines[1], 1536)
        self.assertEqual(res_xbg.l1_bg_lines[3], 1536 + 24 + 12 + 12)
        self.assertTrue(res_xbg.fits_budget(budget_256k))

        # Heavy-Aux (res_add_en=True) or single-buffered keeps pong_bank_group=None
        res_heavy = gemm.resources(
            16, 64, 64, k_chunks=2, bias_en=True, res_add_en=True, double_buf=True
        )
        self.assertIsNone(res_heavy.l1_buffers["b"].pong_bank_group)
        res_single = gemm.resources(16, 64, 64, k_chunks=1, res_add_en=False, double_buf=False)
        self.assertIsNone(res_single.l1_buffers["b"].pong_bank_group)

        # 2. p1_kernels_lld.md §4.2 Example 2: cross-BG B (BG1 0x0800 <-> BG3 0x1800, pp_xor=0x1000)
        #    AND 2-bit cross-BG mask (BG1 0x0800 <-> BG2 0x1000, pp_xor=0x1800) with 180-deg AGU_INIT
        for b_pp_xor, b_pong_bg, out_base, out_bg in (
            (0x1000, 3, 0x1000, 2),  # BG1 <-> BG3 (OPT-I2-06 / L1-XBG)
            (0x1800, 2, 0x1800, 3),  # BG1 <-> BG2 (2-bit non-pow2 pp_xor!)
        ):
            spec_xbg = TileSpec(
                op_kind="gemm_int8",
                m_tile=16, n_tile=32, k_tile=64, k_chunks=3,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, 32, pp_xor=0x0020, bank_group=0),
                    "b": L1Slice(0x0800, 64, pp_xor=b_pp_xor, bank_group=1, pong_bank_group=b_pong_bg),
                    "out": L1Slice(out_base, 16, pp_xor=0, bank_group=out_bg),
                },
                acc_bank_id=0,
                ext_base_ids={"a": 4, "b": 0, "out": 5},
                agu_slots=(0, 1, 2, 3, 4, 5),
                act_zp=-12,
                extra={
                    "sku_l1_kb": 256,
                    "m_valid": 13,
                    "n_valid": 25,
                    "k_last_valid": 64,
                    "ext_offsets": {"a": 0, "b": 0, "out": 0},
                    "ext_strides_b": {"a": 192, "out": 25},
                    "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 256, "zp_or_l1": 0},
                    "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                },
            )
            seg = emit_kernel_segment(spec_xbg)
            rep = verify_static_gates(list(seg.ops) + [halt_op()], self.isa)
            self.assertTrue(rep.passed)
            self.assertTrue(all(v == 0 for v in rep.final_events.values()))

            # Verify 180-deg out-of-phase AGU_INIT placed after Peel Iter 0 MXU and before LOOP_BEGIN
            mxu_indices = [i for i, o in enumerate(seg.ops) if o.mnemonic == "MXU_GEMM"]
            loop_indices = [i for i, o in enumerate(seg.ops) if o.mnemonic == "LOOP_BEGIN"]
            agu_l1_inits = [
                (i, o) for i, o in enumerate(seg.ops) if o.mnemonic == "AGU_INIT" and o.flags.get("mode") == 1
            ]
            self.assertEqual(len(loop_indices), 1)
            self.assertEqual(seg.ops[loop_indices[0]].dst, 1)  # k_chunks - 2 = 1
            self.assertEqual(len(agu_l1_inits), 4)
            for idx, _ in agu_l1_inits:
                self.assertGreater(idx, mxu_indices[0])
                self.assertLess(idx, loop_indices[0])
            by_slot = {o.flags["slot"]: o for _, o in agu_l1_inits}
            self.assertEqual(by_slot[0].src0, 0x0000)                  # a_ld  = PING
            self.assertEqual(by_slot[1].src0, 0x0000 ^ 0x0020)         # a_mxu = PONG (180-deg)
            self.assertEqual(by_slot[2].src0, 0x0800)                  # b_ld  = PING
            self.assertEqual(by_slot[3].src0, 0x0800 ^ b_pp_xor)       # b_mxu = PONG (180-deg)
            self.assertEqual(by_slot[3].dst, b_pp_xor)

            # Verify #SET(raw)=3 == #WAIT(raw)=3, #SET(war)=2 == #WAIT(war)=2 (static unrolled loop cnt=1)
            e_raw, e_war = 0, 1
            self.assertEqual(sum(1 for o in seg.ops if o.mnemonic == "SET_EVENT" and o.dst == (1 << e_raw)), 3)
            self.assertEqual(sum(1 for o in seg.ops if o.mnemonic == "WAIT_EVENT" and o.dst == (1 << e_raw)), 3)
            self.assertEqual(sum(1 for o in seg.ops if o.mnemonic == "SET_EVENT" and o.dst == (1 << e_war)), 2)
            self.assertEqual(sum(1 for o in seg.ops if o.mnemonic == "WAIT_EVENT" and o.dst == (1 << e_war)), 2)

        # 3. UT-KRN-04 negative: (a ^ b) >= (pp_xor & -pp_xor) & non-canonical rejected as E_KRN_L1_OOB_OR_OVERLAP
        base_spec = _make_gemm_spec(k_chunks=1)
        for bad_slice in (
            L1Slice(0, 5, pp_xor=2, bank_group=0),          # internal flip counterexample
            L1Slice(2, 3, pp_xor=4, bank_group=0),          # carry wraparound counterexample
            L1Slice(0x1000, 32, pp_xor=0x1000, bank_group=2),  # non-canonical reversed ping/pong
        ):
            bad_spec = TileSpec(**{**base_spec.__dict__, "l1_bufs": {**base_spec.l1_bufs, "a": bad_slice}})
            with self.assertRaises(KernelValidationError) as ctx:
                emit_kernel_segment(bad_spec)
            self.assertEqual(ctx.exception.code, "E_KRN_L1_OOB_OR_OVERLAP")

    def test_ut_krn_19_sw_eco03_act_zp_tail_padding_separated_from_relu_zp(self) -> None:
        # 1. GEMM top-level TileSpec.act_zp=-12 (no extra["act_zp"]) with distinct relu_zp=5
        for kc in (1, 2, 3):
            base = _make_gemm_spec(
                m_tile=16, n_tile=32, k_tile=64, k_chunks=kc,
                m_valid=13, n_valid=25, k_last_valid=19 if kc == 1 else 64,
            )
            extra_clean = {k: v for k, v in base.extra.items() if k != "act_zp"}
            extra_clean["relu_zp"] = 5
            spec = TileSpec(**{**base.__dict__, "act_zp": -12, "extra": extra_clean})
            ops = emit_kernel(spec)
            ld_a_shapes = [
                o for o in ops
                if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_SHAPE and "LD_A" in o.comment
            ]
            self.assertGreaterEqual(len(ld_a_shapes), 1)
            for op in ld_a_shapes:
                self.assertEqual(op.imm48 & 0xFFFF, 0xF4, f"Expected pad_val=0xF4 (-12 & 0xFF), got {op.imm48 & 0xFFFF:#x}")
            self.assertTrue(verify_static_gates(ops + [halt_op()], self.isa).passed)

        # 2. Backward-compatible fallback via extra["act_zp"] when top-level act_zp omitted
        base_fb = _make_gemm_spec(n_tile=32, k_chunks=1, m_valid=13, n_valid=25, k_last_valid=19)
        spec_fb = TileSpec(**{**base_fb.__dict__, "extra": {**base_fb.extra, "act_zp": -7}})
        ops_fb = emit_kernel(spec_fb)
        ld_a_fb = [
            o for o in ops_fb
            if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_SHAPE and "LD_A" in o.comment
        ]
        self.assertEqual(ld_a_fb[0].imm48 & 0xFFFF, (-7) & 0xFF)

        # 3. ReluInt8Kernel strictly separates act_zp (TMA pad_val=0xF4) from relu_zp (MOVI S4 = 5)
        spec_relu = TileSpec(
            op_kind="relu_int8", m_tile=16, n_tile=48, k_tile=1, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 26, bank_group=0), "out": L1Slice(0x1000, 26, bank_group=2)},
            acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
            act_zp=-12,
            extra={"m_valid": 13, "n_valid": 33, "relu_zp": 5},
        )
        relu_ops = emit_kernel(spec_relu)
        ld_shapes = [o for o in relu_ops if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_SHAPE]
        self.assertEqual(len(ld_shapes), 1)
        self.assertEqual(ld_shapes[0].imm48 & 0xFFFF, 0xF4)  # act_zp=-12, NOT relu_zp=5
        movi_ops = [o for o in relu_ops if o.mnemonic == "MOVI"]
        self.assertEqual(len(movi_ops), 1)
        self.assertEqual(((movi_ops[0].src0 << 16) | movi_ops[0].src1), 5)

        # 4. Out-of-range act_zp rejected as E_KRN_CSR_RANGE_ERR
        for bad_zp in (-129, 256):
            bad = TileSpec(**{**base_fb.__dict__, "act_zp": bad_zp})
            with self.assertRaises(KernelValidationError) as ctx:
                emit_kernel(bad)
            self.assertEqual(ctx.exception.code, "E_KRN_CSR_RANGE_ERR")

    def test_ut_krn_20_k_chunks_2_static_unroll_vs_loop_begin_and_per_ch_t_ppu(self) -> None:
        # 1. k_chunks == 2 static unroll strictly mutually exclusive with LOOP_BEGIN / AGU_INIT
        spec_k2 = _make_gemm_spec(k_chunks=2)
        ops_k2 = emit_kernel(spec_k2)
        self.assertEqual(sum(1 for o in ops_k2 if o.mnemonic == "LOOP_BEGIN"), 0)
        self.assertEqual(sum(1 for o in ops_k2 if o.mnemonic == "LOOP_END"), 0)
        self.assertEqual(sum(1 for o in ops_k2 if o.mnemonic == "AGU_INIT"), 0)
        mxus_k2 = [o for o in ops_k2 if o.mnemonic == "MXU_GEMM"]
        self.assertEqual(len(mxus_k2), 2)
        self.assertEqual(mxus_k2[0].flags["acc_en"], 0)
        self.assertEqual(mxus_k2[1].flags["acc_en"], 1)
        self.assertTrue(verify_static_gates(ops_k2 + [halt_op()], self.isa).passed)

        # 2. k_chunks == 3 with has_k_tail=True (steady_cnt == 0) NEVER emits LOOP_BEGIN(cnt=0)
        spec_k3_tail = _make_gemm_spec(m_tile=16, n_tile=32, k_tile=32, k_chunks=3, k_last_valid=13)
        ops_k3_tail = emit_kernel(spec_k3_tail)
        self.assertEqual(sum(1 for o in ops_k3_tail if o.mnemonic == "LOOP_BEGIN"), 0)
        self.assertEqual(sum(1 for o in ops_k3_tail if o.mnemonic == "AGU_INIT"), 0)
        self.assertTrue(verify_static_gates(ops_k3_tail + [halt_op()], self.isa).passed)

        # 3. k_chunks >= 3 with steady_cnt > 0 emits strictly positive LOOP_BEGIN(cnt=steady_cnt)
        for kc, klv, exp_cnt in ((3, 32, 1), (4, 32, 2), (5, 13, 2)):
            sp = _make_gemm_spec(m_tile=16, n_tile=32, k_tile=32, k_chunks=kc, k_last_valid=klv)
            ops = emit_kernel(sp)
            loops = [o for o in ops if o.mnemonic == "LOOP_BEGIN"]
            self.assertEqual(len(loops), 1)
            self.assertEqual(loops[0].dst, exp_cnt)
            self.assertGreater(loops[0].dst, 0)
            self.assertTrue(verify_static_gates(ops + [halt_op()], self.isa).passed)

        # 4. estimate_t_ppu(..., per_channel=env.per_channel) wired in gemm_int8 proposal builder
        sku = SKUS["GEN1_4T"]
        env_pt = TacticEnv(
            sku_name="GEN1_4T", sku_params=sku, m_total=16, k_total=64, n_total=64,
            bias_en=True, per_channel=False,
        )
        env_pc = TacticEnv(
            sku_name="GEN1_4T", sku_params=sku, m_total=16, k_total=64, n_total=64,
            bias_en=True, per_channel=True,
        )
        p_pt = next(p for p in query_op_tactics("gemm_int8", env_pt) if p.tactic_id == "tier2_single_macro")
        p_pc = next(p for p in query_op_tactics("gemm_int8", env_pc) if p.tactic_id == "tier2_single_macro")
        # m_tiles=1, n_tiles=4: bias=8, per_ch=+8, drain=1*4*16+3=67 -> 75 vs 83 cycles
        self.assertEqual(p_pt.pipe_cycles.t_ppu, 75)
        self.assertEqual(p_pc.pipe_cycles.t_ppu, 83)
        self.assertEqual(p_pc.pipe_cycles.t_ppu - p_pt.pipe_cycles.t_ppu, 8)


def _encode_phase2a2_program(ops: list, isa: IsaSpec, sg_id: str = "p2a2") -> MachineProgram:
    """Assemble, round-trip disassemble, and verify 3.2c Phase 2A-2 static gates on emitted KernelOps."""
    prog = assemble_ops(ops, isa, subgraph_id=sg_id, phase2a2_only=True)
    prog.validate_phase2a2_active()
    for mi in prog.insns:
        disassemble_u64(mi.encode_u64(), isa)
    rep = verify_static_gates(ops, isa, phase2a2_only=True)
    if not rep.passed:
        raise AssertionError(f"Static gate failed for {sg_id}: {rep}")
    return prog


class TestPhase2A2VisionAndAutoTune(unittest.TestCase):
    """Phase 2A-2 white-box verification matrix UT-KRN-07..16 (p1_kernels_lld.md §6.2 Table 6-2)."""

    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()
        self.sku = SKUS["GEN1_4T"]

    # ── UT-KRN-07: conv2d_int8 Im2Col, 1x1 fastpath, FP16(0x8) & OPT-I2-L1-XBG ──
    def test_ut_krn_07_conv2d_im2col_1x1_fastpath_and_fp16_ppu(self) -> None:
        # 1. Closed-form 4 KB IBUF_A IC slice width for 3x3: floor(256/(8*9))*8 = 24
        self.assertEqual(max_ibuf_a_ic_tile_bytes(3, 3), 24)
        self.assertLessEqual(3 * 3 * max_ibuf_a_ic_tile_bytes(3, 3), 256)

        # 2. 3x3 Conv2D with act_zp=-12 -> TMA_LOAD_IM2COL(out_layout=0, pad_val=0xF4, fmap_ext_off32=4096)
        spec_3x3 = TileSpec(
            op_kind="conv2d",  # short alias -> conv2d_int8
            m_tile=32,
            n_tile=32,
            k_tile=216,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 32 * 7, bank_group=0),
                "b": L1Slice(0x0800, 27 * 2 * 4, bank_group=1),
                "out": L1Slice(0x1000, 32 * 1, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "b": 0, "out": 5},
            act_zp=-12,
            extra={
                "virtual_events": True,
                "im2col_cfg": {
                    "in_h": 80,
                    "in_w": 80,
                    "in_c": 128,
                    "kh": 3,
                    "kw": 3,
                    "stride_h": 1,
                    "stride_w": 1,
                    "pad_top": 1,
                    "pad_bottom": 1,
                    "pad_left": 1,
                    "pad_right": 1,
                    "out_w": 80,
                    "oh_start": 0,
                    "ow_start": 0,
                    "out_pix_cnt": 32,
                    "ic_tile_bytes": 24,
                    "fmap_ext_off32": 4096,
                },
                "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 256, "zp_or_l1": 0},
                "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
            },
        )
        seg_3x3 = emit_kernel_segment(spec_3x3)
        im2_ops = [o for o in seg_3x3.ops if o.mnemonic == "TMA_LOAD_IM2COL"]
        self.assertEqual(len(im2_ops), 1)
        self.assertEqual(im2_ops[0].flags["out_layout"], 0)
        self.assertEqual(im2_ops[0].flags["pad_en"], 1)
        ld_shapes = [o for o in seg_3x3.ops if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_SHAPE and "Im2Col" in o.comment]
        self.assertEqual(ld_shapes[0].imm48 & 0xFF, 0xF4)  # -12 & 0xFF
        ld_strides = [o for o in seg_3x3.ops if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_STRIDE and "fmap_ext_off32" in o.comment]
        self.assertEqual((ld_strides[0].imm48 >> 16) & 0xFFFF_FFFF, 4096)
        prog_3x3 = _encode_phase2a2_program(list(seg_3x3.ops) + [halt_op()], self.isa)
        self.assertEqual(prog_3x3.infer_req_cap_mask(), PHASE2A2_HW_CAP_MASK)

        # 3. 1x1, s=1, p=0, d=1 downgrades to TMA_LOAD_2D (zero TMA_LOAD_IM2COL)
        spec_1x1 = TileSpec(
            op_kind="conv2d_int8",
            m_tile=16,
            n_tile=32,
            k_tile=64,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="UINT8",
            l1_bufs={
                "a": L1Slice(0x0000, 16 * 2, bank_group=0),
                "b": L1Slice(0x0800, 8 * 2 * 4, bank_group=1),
                "out": L1Slice(0x1000, 16 * 1, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "b": 0, "out": 5},
            act_zp=128,
            extra={
                "virtual_events": True,
                "im2col_cfg": {
                    "in_h": 16, "in_w": 16, "in_c": 64,
                    "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1,
                    "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
                    "out_w": 16, "out_pix_cnt": 16, "ic_tile_bytes": 64,
                },
                "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 256, "zp_or_l1": 0},
                "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 255, "clamp_min": 0},
            },
        )
        seg_1x1 = emit_kernel_segment(spec_1x1)
        self.assertEqual(sum(1 for o in seg_1x1.ops if o.mnemonic == "TMA_LOAD_IM2COL"), 0)
        self.assertGreaterEqual(sum(1 for o in seg_1x1.ops if o.mnemonic == "TMA_LOAD_2D"), 2)
        ppu_u8 = [o for o in seg_1x1.ops if o.mnemonic == "PPU_STORE"][0]
        self.assertEqual(ppu_u8.flags["out_dtype"], int(DType.UINT8))  # 0x1

        # 4. FP16 (0x8) PPU_STORE strict check: requires scale_is_fp16=1 and shift_amt=0
        spec_fp16 = TileSpec(
            op_kind="conv2d_int8",
            m_tile=16,
            n_tile=32,
            k_tile=64,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="FP16",
            l1_bufs={
                "a": L1Slice(0x0000, 16 * 2, bank_group=0),
                "b": L1Slice(0x0800, 8 * 2 * 4, bank_group=1),
                "out": L1Slice(0x1000, 16 * 2, bank_group=2),  # FP16: n_tiles=2 lines/row
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "b": 0, "out": 5},
            extra={
                "virtual_events": True,
                "im2col_cfg": {
                    "in_h": 16, "in_w": 16, "in_c": 64,
                    "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1,
                    "out_w": 16, "out_pix_cnt": 16, "ic_tile_bytes": 64,
                },
                "quant_cfg": {"scale_is_fp16": 1, "gran": 0, "shift_amt": 0, "scale_or_l1": 0x3C00, "zp_or_l1": 0},
                "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 0x7BFF, "clamp_min": 0xFBFF},
            },
        )
        seg_fp16 = emit_kernel_segment(spec_fp16)
        ppu_f16 = [o for o in seg_fp16.ops if o.mnemonic == "PPU_STORE"][0]
        self.assertEqual(ppu_f16.flags["out_dtype"], int(DType.FP16))  # 0x8 (NOT 0x4!)
        self.assertEqual(ppu_f16.flags["out_dtype"], 0x8)
        _encode_phase2a2_program(list(seg_fp16.ops) + [halt_op()], self.isa)

        # Negative FP16 with scale_is_fp16=0 or shift_amt!=0 rejected
        bad_fp16 = TileSpec(
            **{
                **spec_fp16.__dict__,
                "extra": {
                    **spec_fp16.extra,
                    "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 256, "zp_or_l1": 0},
                },
            }
        )
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel_segment(bad_fp16)
        self.assertEqual(ctx.exception.code, "E_KRN_DTYPE_UNSUPPORTED")

        # Negative IBUF_A overflow (3*3*32 = 288 > 256) and out_pix_cnt > 128 rejected
        bad_ibuf = TileSpec(
            **{
                **spec_3x3.__dict__,
                "extra": {
                    **spec_3x3.extra,
                    "im2col_cfg": {**spec_3x3.extra["im2col_cfg"], "ic_tile_bytes": 32},
                },
            }
        )
        with self.assertRaises(KernelValidationError) as ctx2:
            emit_kernel_segment(bad_ibuf)
        self.assertEqual(ctx2.exception.code, "E_KRN_CSR_RANGE_ERR")

        # 5. Tier-2 OPT-I2-L1-XBG tactic beats Tier-1 on YOLOv8s P3 80x80x128 -> 80x80x128 3x3
        env_p3 = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=self.sku,
            tensor_shapes={
                "a": TensorShapeSpec.nhwc("a", 1, 80, 80, 128, halo={"H": (1, 1)}),
                "out": TensorShapeSpec.nhwc("out", 1, 80, 80, 128),
            },
            op_attrs={"kernel_hw": (3, 3), "strides": (1, 1), "pads": (1, 1, 1, 1), "OC": 128},
            bias_en=True,
            per_channel=True,
        )
        props = query_op_tactics("conv2d", env_p3)
        ids = [p.tactic_id for p in props]
        self.assertIn("tier1_conv2d_fallback", ids)
        self.assertIn("conv2d_xbg_32x128x256", ids)
        self.assertEqual(props[0].tactic_id, "conv2d_xbg_32x128x256")
        self.assertLessEqual(props[0].k_tile, 256)
        self.assertGreaterEqual(props[0].est_mfu, 0.55)

    # ── UT-KRN-08: conv2d_int8 Option A Residual Order Guard (ResNet-18 vs YOLOv8s) ──
    def test_ut_krn_08_conv2d_residual_option_a_resnet18_vs_yolov8s(self) -> None:
        base_extra = {
            "virtual_events": True,
            "im2col_cfg": {
                "in_h": 16, "in_w": 16, "in_c": 32,
                "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
                "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
                "out_w": 16, "out_pix_cnt": 16, "ic_tile_bytes": 24,
            },
            "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 256, "zp_or_l1": 0},
        }
        l1_map = {
            "a": L1Slice(0x0000, 16 * 7, bank_group=0),
            "b": L1Slice(0x0800, 27 * 2 * 4, bank_group=1),
            "out": L1Slice(0x1000, 16 * 1, bank_group=2),
            "res": L1Slice(0x1800, 16 * 1, bank_group=3),
        }

        # 1. Negative: ResNet-18 ReLU(Conv+x) forbids single-pass PPU_STORE(res_add_en=1, act=RELU)
        bad_resnet = TileSpec(
            op_kind="conv2d_int8", m_tile=16, n_tile=32, k_tile=216, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs=l1_map, acc_bank_id=0, ext_base_ids={"a": 4, "b": 0, "res": 4, "out": 5},
            res_add_en=True,
            extra={
                **base_extra,
                "residual_order": "add_then_relu",
                "postop_cfg": {"res_add_en": 1, "round_mode": 0, "act_type": 1, "clamp_max": 127, "clamp_min": -128},
            },
        )
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel_segment(bad_resnet)
        self.assertEqual(ctx.exception.code, "E_KRN_CSR_RANGE_ERR")

        # 2. Positive: ResNet-18 split emits PPU_STORE(res=1, act=NONE) -> VEC_MAX(relu_zp)
        good_resnet = TileSpec(
            **{
                **bad_resnet.__dict__,
                "extra": {
                    **bad_resnet.extra,
                    "split_post_add_relu": True,
                    "relu_zp": 0,
                },
            }
        )
        seg_res = emit_kernel_segment(good_resnet)
        ppu_op = [o for o in seg_res.ops if o.mnemonic == "PPU_STORE"][0]
        vmax_ops = [o for o in seg_res.ops if o.mnemonic == "VEC_MAX"]
        self.assertEqual(len(vmax_ops), 1)
        # Verify CSR_POSTOP had act_type=0 (NONE) and res_add_en=1
        postop_csr = [o for o in seg_res.ops if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_POSTOP_0][0]
        self.assertEqual((postop_csr.imm48 >> 37) & 0x1, 1)  # res_add_en=1
        self.assertEqual((postop_csr.imm48 >> 32) & 0x7, 0)  # act_type=NONE
        self.assertGreater(seg_res.ops.index(vmax_ops[0]), seg_res.ops.index(ppu_op))
        _encode_phase2a2_program(list(seg_res.ops) + [halt_op()], self.isa)

        # 3. YOLOv8s silu_then_add forbids folding res_add_en into Conv2 PPU_STORE
        bad_yolo = TileSpec(
            **{
                **bad_resnet.__dict__,
                "extra": {
                    **base_extra,
                    "residual_order": "silu_then_add",
                    "postop_cfg": {"res_add_en": 1, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                },
            }
        )
        with self.assertRaises(KernelValidationError) as ctx2:
            emit_kernel_segment(bad_yolo)
        self.assertEqual(ctx2.exception.code, "E_KRN_CSR_RANGE_ERR")

    # ── UT-KRN-09: dwconv_int8 mandatory INT32 accumulation & 3x3 template ──
    def test_ut_krn_09_dwconv_mandatory_int32_fma_and_3x3_template(self) -> None:
        fam = get_op_family("dwconv")
        self.assertFalse(fam.get_trait().uses_acc)

        spec_dw = TileSpec(
            op_kind="dwconv",
            m_tile=16,
            n_tile=32,
            k_tile=9,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT32",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 144, bank_group=0),
                "b": L1Slice(0x0800, 36, bank_group=1),
                "bias": L1Slice(0x0824, 4, bank_group=1),
                "acc_i32": L1Slice(0x1000, 64, bank_group=2),
                "x_i32": L1Slice(0x1800, 64, bank_group=3),
                "out": L1Slice(0x1840, 16, bank_group=3),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "b": 0, "bias": 0, "out": 5},
            bias_en=True,
            agu_slots=(0, 1, 2, 3),
            act_zp=-5,
            extra={
                "virtual_events": True,
                "im2col_cfg": {
                    "in_h": 16, "in_w": 16, "in_c": 32, "out_c": 32, "groups": 32,
                    "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
                    "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
                    "out_w": 16, "out_pix_cnt": 16, "ic_tile_bytes": 32,
                },
            },
        )
        seg = emit_kernel_segment(spec_dw)
        im2 = [o for o in seg.ops if o.mnemonic == "TMA_LOAD_IM2COL"]
        self.assertEqual(len(im2), 1)
        self.assertEqual(im2[0].flags["out_layout"], 1)  # Flat layout for DWConv
        casts = [o for o in seg.ops if o.mnemonic == "VEC_CAST"]
        self.assertEqual(len(casts), 2)  # widen INT8->INT32 + epilogue INT32->INT8
        self.assertEqual(casts[0].flags["dst_dtype"], int(DType.INT32))
        self.assertEqual(casts[1].flags["dst_dtype"], int(DType.INT8))
        fmas = [o for o in seg.ops if o.mnemonic == "VEC_FMA"]
        self.assertEqual(len(fmas), 1)
        self.assertEqual(fmas[0].flags["dtype"], int(DType.INT32))
        self.assertEqual(fmas[0].flags["sat_en"], 1)
        prog = _encode_phase2a2_program(list(seg.ops) + [halt_op()], self.isa)
        self.assertEqual(prog.infer_req_cap_mask(), PHASE2A2_HW_CAP_MASK)

        # Negative: INT8 / INT16 accumulation strictly forbidden
        for bad_acc in ("INT8", "INT16"):
            bad = TileSpec(**{**spec_dw.__dict__, "extra": {**spec_dw.extra, "accum_dtype": bad_acc}})
            with self.assertRaises(KernelValidationError) as ctx:
                emit_kernel_segment(bad)
            self.assertEqual(ctx.exception.code, "E_KRN_DTYPE_UNSUPPORTED")

        # Negative: groups != C rejected
        bad_grp = TileSpec(
            **{
                **spec_dw.__dict__,
                "extra": {**spec_dw.extra, "im2col_cfg": {**spec_dw.extra["im2col_cfg"], "groups": 16}},
            }
        )
        with self.assertRaises(KernelValidationError) as ctx2:
            emit_kernel_segment(bad_grp)
        self.assertEqual(ctx2.exception.code, "E_KRN_SHAPE_INVALID")

    # ── UT-KRN-10: maxpool2d_int8 q_min isolation & SPPF 5x5 separable ──
    def test_ut_krn_10_maxpool2d_qmin_padding_and_sppf_5x5_separable(self) -> None:
        # 1. INT8 with non-zero act_zp=-10 MUST still program pad_val = 0x80 (-128)
        spec_i8 = TileSpec(
            op_kind="maxpool2d",
            m_tile=16,
            n_tile=32,
            k_tile=9,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 9 * 16 * 1, bank_group=0),
                "out": L1Slice(0x1000, 16 * 1, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
            act_zp=-10,
            extra={
                "virtual_events": True,
                "im2col_cfg": {
                    "in_h": 16, "in_w": 16, "in_c": 32,
                    "kh": 3, "kw": 3, "stride_h": 1, "stride_w": 1,
                    "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
                    "out_w": 16, "out_pix_cnt": 16, "ic_tile_bytes": 32,
                },
            },
        )
        seg_i8 = emit_kernel_segment(spec_i8)
        ld_shape_i8 = [o for o in seg_i8.ops if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_SHAPE][0]
        self.assertEqual(ld_shape_i8.imm48 & 0xFF, 0x80)  # q_min for INT8, NOT act_zp (-10 = 0xF6)!
        self.assertEqual(sum(1 for o in seg_i8.ops if o.mnemonic == "VEC_MAX"), 8)  # 3*3 - 1 = 8
        _encode_phase2a2_program(list(seg_i8.ops) + [halt_op()], self.isa)

        # 2. UINT8 with act_zp=120 MUST still program pad_val = 0x00
        spec_u8 = TileSpec(**{**spec_i8.__dict__, "act_dtype": "UINT8", "wgt_dtype": "UINT8", "out_dtype": "UINT8", "act_zp": 120})
        seg_u8 = emit_kernel_segment(spec_u8)
        ld_shape_u8 = [o for o in seg_u8.ops if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_SHAPE][0]
        self.assertEqual(ld_shape_u8.imm48 & 0xFF, 0x00)

        # Negative: overriding pad_val with act_zp instead of q_min raises E_KRN_CSR_RANGE_ERR
        bad_pad = TileSpec(**{**spec_i8.__dict__, "extra": {**spec_i8.extra, "pad_val_override": 0xF6}})
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel_segment(bad_pad)
        self.assertEqual(ctx.exception.code, "E_KRN_CSR_RANGE_ERR")

        # 3. Tier-2 SPPF 5x5 separable: interior strip emits exactly 8 VEC_MAX (4 horiz + 4 vert);
        #    full-frame boundary strip handles exact q_min top/bottom/left/right boundaries with 0-ULP parity
        spec_sppf_interior = TileSpec(
            op_kind="maxpool2d_int8",
            m_tile=32,
            n_tile=64,
            k_tile=25,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 5 * 8 * 8 * 2, bank_group=0),
                "tmp": L1Slice(0x1800, 8 * 8 * 2, bank_group=3),
                "out": L1Slice(0x1000, 4 * 8 * 2, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
            act_zp=-10,
            extra={
                "virtual_events": True,
                "separable_5x5": True,
                "im2col_cfg": {
                    "in_h": 16, "in_w": 8, "in_c": 64,
                    "kh": 5, "kw": 5, "stride_h": 1, "stride_w": 1,
                    "pad_top": 2, "pad_bottom": 2, "pad_left": 2, "pad_right": 2,
                    "out_w": 8, "h_tile": 4, "oh_start": 4, "ow_start": 0,
                    "out_pix_cnt": 32, "ic_tile_bytes": 64,
                },
            },
        )
        seg_sppf = emit_kernel_segment(spec_sppf_interior)
        self.assertEqual(sum(1 for o in seg_sppf.ops if o.mnemonic == "VEC_MAX"), 8)  # 4 horiz + 4 vert
        _encode_phase2a2_program(list(seg_sppf.ops) + [halt_op()], self.isa)

        # Full-frame 8x8x16 SPPF separable (exact shape tested in eval_kernel.py PV+RTL)
        spec_sppf_full = TileSpec(
            op_kind="maxpool2d_int8",
            m_tile=64,
            n_tile=16,
            k_tile=8,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 5 * 64, bank_group=0),
                "out": L1Slice(0x1000, 64, bank_group=2),
                "tmp": L1Slice(0x1800, 64, bank_group=3),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
            act_zp=-10,
            extra={
                "virtual_events": True,
                "separable_5x5": True,
                "im2col_cfg": {
                    "in_h": 8, "in_w": 8, "in_c": 16,
                    "kh": 5, "kw": 5, "stride_h": 1, "stride_w": 1,
                    "pad_top": 2, "pad_bottom": 2, "pad_left": 2, "pad_right": 2,
                    "out_w": 8, "h_tile": 8, "oh_start": 0, "ow_start": 0,
                    "out_pix_cnt": 64, "ic_tile_bytes": 16,
                },
            },
        )
        seg_sppf_full = emit_kernel_segment(spec_sppf_full)
        self.assertEqual(sum(1 for o in seg_sppf_full.ops if o.mnemonic == "VEC_MAX"), 9)  # 4 horiz + 5 boundary vert
        _encode_phase2a2_program(list(seg_sppf_full.ops) + [halt_op()], self.isa)

        # Verify 0-ULP equivalence on all-negative 7x7x4 tensor (negative window corner check)
        x_neg = [[[-50 + (h * 7 + w) % 30 - ch * 3 for ch in range(4)] for w in range(7)] for h in range(7)]
        ref_2d = maxpool2d_2d_ref(x_neg, 5, 5, 1, 1, 2, 2, 2, 2, q_min=-128)
        ref_sep = maxpool2d_separable_5x5_ref(x_neg, q_min=-128)
        self.assertEqual(ref_2d, ref_sep)
        # Verify corner output is strictly < act_zp (-10), proving q_min=-128 prevented pollution
        self.assertLess(ref_2d[0][0][3], -10)

        # Verify Tier-2 SPPF tactic ranks ahead of Tier-1 on 20x20x256 5x5 s=1 p=2
        env_sppf = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=self.sku,
            tensor_shapes={"a": TensorShapeSpec.nhwc("a", 1, 20, 20, 256)},
            op_attrs={"kernel_hw": (5, 5), "strides": (1, 1), "pads": (2, 2, 2, 2)},
        )
        props_sppf = query_op_tactics("maxpool2d_int8", env_sppf)
        self.assertEqual(props_sppf[0].tactic_id, "maxpool2d_sppf_5x5_sep")

    # ── UT-KRN-11: resize_int8 non-overlap, align_corners mutex & strip y_off ──
    def test_ut_krn_11_resize_non_overlap_align_corners_and_strip_y_off(self) -> None:
        # 1. Strip y_off for YOLOv8s 2x Nearest + asymmetric is 0 for every strip index k
        for k in (0, 1, 5, 9):
            self.assertEqual(
                compute_resize_strip_y_off(k, out_h_strip=4, scale_h=2.0, mode="nearest", coord_mode="asymmetric"),
                0,
            )

        # 2. Valid 20x20x256 -> 40x40x256 strip (in_h=2 -> out_h=4, c_lines=8) BG0 -> BG2
        spec_res = TileSpec(
            op_kind="resize",
            m_tile=160,
            n_tile=256,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 2 * 20 * 8, bank_group=0),
                "out": L1Slice(0x1000, 4 * 40 * 8, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
            extra={
                "virtual_events": True,
                "resize_cfg": {
                    "in_h": 2, "in_w": 20, "out_h": 4, "out_w": 40, "c_lines": 8,
                    "y_off": 0, "x_off": 0, "mode": "nearest", "coord_mode": "asymmetric",
                    "align_corners": 0, "scale_h": 2.0, "scale_w": 2.0,
                    "l1_src": 0x0000, "l1_dst": 0x1000,
                },
            },
        )
        seg = emit_kernel_segment(spec_res)
        movis = [o for o in seg.ops if o.mnemonic == "MOVI"]
        self.assertEqual(len(movis), 1)
        self.assertEqual((movis[0].src0 << 16) | movis[0].src1, 0x4000_4000)  # FP16(2.0) | FP16(2.0)
        res_ops = [o for o in seg.ops if o.mnemonic == "TMA_RESIZE"]
        self.assertEqual(len(res_ops), 1)
        self.assertEqual(res_ops[0].flags["mode"], 0)
        self.assertEqual(res_ops[0].dst, 0x1000)
        self.assertEqual(res_ops[0].src0, 0x0000)
        prog = _encode_phase2a2_program(list(seg.ops) + [halt_op()], self.isa)
        self.assertEqual(prog.infer_req_cap_mask(), PHASE2A2_HW_CAP_MASK)

        # 3. Negative: l1_src / l1_dst overlap -> E_KRN_L1_OOB_OR_OVERLAP
        bad_overlap = TileSpec(
            **{
                **spec_res.__dict__,
                "extra": {
                    **spec_res.extra,
                    "resize_cfg": {**spec_res.extra["resize_cfg"], "l1_src": 0x0000, "l1_dst": 0x0080},
                },
            }
        )
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel_segment(bad_overlap)
        self.assertEqual(ctx.exception.code, "E_KRN_L1_OOB_OR_OVERLAP")

        # 4. Negative: align_corners=1 && coord_mode='half_pixel' -> E_KRN_CSR_RANGE_ERR
        bad_ac = TileSpec(
            **{
                **spec_res.__dict__,
                "extra": {
                    **spec_res.extra,
                    "resize_cfg": {**spec_res.extra["resize_cfg"], "align_corners": 1, "coord_mode": "half_pixel"},
                },
            }
        )
        with self.assertRaises(KernelValidationError) as ctx2:
            emit_kernel_segment(bad_ac)
        self.assertEqual(ctx2.exception.code, "E_KRN_CSR_RANGE_ERR")

    # ── UT-KRN-12: silu_lut_int8 LUT_SRAM sync & 8-Bank resident reuse ──
    def test_ut_krn_12_silu_lut_sram_sync_and_8bank_resident_reuse(self) -> None:
        # 1. Path A: lut_already_loaded=False -> TMA_LOAD_2D(base6 -> 0xE000+b*16, 8 Lines) + TMA_LD->VEC + VEC_SFU(8+b)
        spec_miss = TileSpec(
            op_kind="vec_sfu_lut",  # alias -> silu_lut_int8
            m_tile=32,
            n_tile=128,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 32 * 4, bank_group=0),
                "out": L1Slice(0x1000, 32 * 4, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "lut": 6, "out": 5},
            lut_const_id="lut_silu_p3_001",
            lut_bank_id=3,
            lut_already_loaded=False,
            extra={"virtual_events": True, "a_in_l1": True, "out_to_ddr": False, "ext_offsets": {"lut": 256}},
        )
        seg_miss = emit_kernel_segment(spec_miss)
        tma_loads = [o for o in seg_miss.ops if o.mnemonic == "TMA_LOAD_2D"]
        self.assertEqual(len(tma_loads), 1)
        self.assertEqual(tma_loads[0].flags["base_id"], 6)
        self.assertEqual(tma_loads[0].dst, LUT_SRAM_BASE + 3 * 16)  # 0xE030
        set_evts = [o for o in seg_miss.ops if o.mnemonic == "SET_EVENT"]
        wait_evts = [o for o in seg_miss.ops if o.mnemonic == "WAIT_EVENT"]
        self.assertEqual(len(set_evts), 1)
        self.assertEqual(set_evts[0].flags["src_pipe_id"], int(PipeId.TMA_LD))
        self.assertEqual(wait_evts[0].flags["dst_pipe_id"], int(PipeId.VEC))
        sfu_ops = [o for o in seg_miss.ops if o.mnemonic == "VEC_SFU"]
        self.assertEqual(len(sfu_ops), 1)
        self.assertEqual(sfu_ops[0].src1, 8 + 3)  # LUT_BANK3 = 11
        prog_miss = _encode_phase2a2_program(list(seg_miss.ops) + [halt_op()], self.isa)
        self.assertEqual(prog_miss.infer_req_cap_mask(), PHASE2A2_HW_CAP_MASK)

        # 2. Path B: lut_already_loaded=True -> skips TMA_LOAD_2D & TMA_LD->VEC sync completely
        spec_hit = TileSpec(**{**spec_miss.__dict__, "lut_already_loaded": True})
        seg_hit = emit_kernel_segment(spec_hit)
        self.assertEqual(sum(1 for o in seg_hit.ops if o.mnemonic == "TMA_LOAD_2D"), 0)
        self.assertEqual(sum(1 for o in seg_hit.ops if o.mnemonic == "SET_EVENT"), 0)
        sfu_hit = [o for o in seg_hit.ops if o.mnemonic == "VEC_SFU"]
        self.assertEqual(len(sfu_hit), 1)
        self.assertEqual(sfu_hit[0].src1, 8 + 3)

        # 3. Resident 8-Bank tactic prefers zero reload when lut_const_id is in lut_bank_state
        env_res = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=self.sku,
            tensor_shapes={"a": TensorShapeSpec.nhwc("a", 1, 80, 80, 128)},
            op_attrs={"lut_const_id": "lut_silu_p3_001"},
            cascade_in_l1=True,
            lut_bank_state=(None, None, None, "lut_silu_p3_001", None, None, None, None),
        )
        props = query_op_tactics("silu_lut_int8", env_res)
        self.assertEqual(props[0].tactic_id, "tier2_silu_lut_resident_8bank")
        self.assertEqual(props[0].ddr_read_bytes, 0)

        # Negative: out-of-range lut_bank_id=8 -> E_KRN_CSR_RANGE_ERR
        bad_bank = TileSpec(**{**spec_miss.__dict__, "lut_bank_id": 8})
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel_segment(bad_bank)
        self.assertEqual(ctx.exception.code, "E_KRN_CSR_RANGE_ERR")

    # ── UT-KRN-13: concat_int8 three zero-compute modes & zero arithmetic invariant ──
    def test_ut_krn_13_concat_three_modes_and_zero_compute_invariant(self) -> None:
        compute_ops = {"MXU_GEMM", "PPU_STORE", "VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_FMA", "VEC_MAX", "VEC_CAST", "VEC_SFU"}

        # Mode A: zero_copy logical view -> 0 instructions
        spec_zc = TileSpec(
            op_kind="concat",
            m_tile=16, n_tile=512, k_tile=1, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={}, acc_bank_id=0, ext_base_ids={},
            extra={"concat_cfg": {"axis": 3, "channels": [256, 256], "rows": 16, "zero_copy_eligible": True}},
        )
        seg_zc = emit_kernel_segment(spec_zc)
        self.assertEqual(len(seg_zc.ops), 0)

        # Mode B: SPPF 4x256 in L1 (32B aligned) -> 4 TMA_COPY_L1(mode_2d=1), 0 compute ops
        spec_l1 = TileSpec(
            op_kind="concat_int8",
            m_tile=4, n_tile=1024, k_tile=1, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={
                "in_0": L1Slice(0x0000, 32, bank_group=0),
                "in_1": L1Slice(0x0020, 32, bank_group=0),
                "in_2": L1Slice(0x0800, 32, bank_group=1),
                "in_3": L1Slice(0x0820, 32, bank_group=1),
                "out": L1Slice(0x1000, 128, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={},
            extra={
                "inputs_in_l1": True,
                "out_to_ddr": False,
                "concat_cfg": {"axis": 3, "channels": [256, 256, 256, 256], "rows": 4},
            },
        )
        seg_l1 = emit_kernel_segment(spec_l1)
        copies = [o for o in seg_l1.ops if o.mnemonic == "TMA_COPY_L1"]
        self.assertEqual(len(copies), 4)
        self.assertTrue(all(o.flags["mode_2d"] == 1 for o in copies))
        self.assertFalse(any(o.mnemonic in compute_ops for o in seg_l1.ops))
        _encode_phase2a2_program(list(seg_l1.ops) + [halt_op()], self.isa)

        # Mode C: unaligned channels (24, 40) -> DDR strided fallback via TMA_STORE_2D(ext_stride=64)
        spec_ddr = TileSpec(
            op_kind="concat_int8",
            m_tile=8, n_tile=64, k_tile=1, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"scratch": L1Slice(0x0000, 16, bank_group=0)},
            acc_bank_id=0,
            ext_base_ids={"in_0": 4, "in_1": 4, "out": 5},
            extra={
                "virtual_events": True,
                "concat_cfg": {"axis": 3, "channels": [24, 40], "rows": 8},
                "ext_offsets": {"in_0": 0, "in_1": 1024, "out": 0},
            },
        )
        seg_ddr = emit_kernel_segment(spec_ddr)
        self.assertEqual(sum(1 for o in seg_ddr.ops if o.mnemonic == "TMA_COPY_L1"), 0)
        self.assertEqual(sum(1 for o in seg_ddr.ops if o.mnemonic == "TMA_STORE_2D"), 2)
        self.assertFalse(any(o.mnemonic in compute_ops for o in seg_ddr.ops))
        _encode_phase2a2_program(list(seg_ddr.ops) + [halt_op()], self.isa)

        # Negative: axis != 3 rejected; mismatched branch scales rejected
        bad_ax = TileSpec(**{**spec_zc.__dict__, "extra": {"concat_cfg": {"axis": 1, "channels": [256, 256], "rows": 16}}})
        with self.assertRaises(KernelValidationError) as ctx:
            emit_kernel_segment(bad_ax)
        self.assertEqual(ctx.exception.code, "E_KRN_SHAPE_INVALID")

    # ── UT-KRN-14: TacticRegistry isolation, conflict rejection & atomic rollback ──
    def test_ut_krn_14_tactic_registry_isolation_conflict_and_rollback(self) -> None:
        baseline_entries = TACTIC_REGISTRY.list_entries()
        self.assertTrue(all(e.source == "builtin" for e in baseline_entries))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            # Plugin 1: valid external tactic
            p_good = td_path / "good_plugin.py"
            p_good.write_text(
                "from sw.kernels import register_tactic\n"
                "@register_tactic('conv2d', 'ext_yolo_probe_tactic', tier=2)\n"
                "def _gen(env, cache=None):\n"
                "    return []\n",
                encoding="utf-8",
            )

            # Plugin 2: conflicts with built-in tactic after registering a fresh tactic first
            p_conflict = td_path / "conflict_plugin.py"
            p_conflict.write_text(
                "from sw.kernels import register_tactic\n"
                "@register_tactic('conv2d_int8', 'ext_partial_before_conflict', tier=2)\n"
                "def _ok(env, cache=None):\n"
                "    return []\n"
                "@register_tactic('conv2d_int8', 'conv2d_xbg_32x128x256', tier=2)\n"
                "def _dup(env, cache=None):\n"
                "    return []\n",
                encoding="utf-8",
            )

            # Plugin 3: registers 1 tactic then crashes mid-import -> must rollback with 0 residue
            p_crash = td_path / "crash_plugin.py"
            p_crash.write_text(
                "from sw.kernels import register_tactic\n"
                "@register_tactic('conv2d_int8', 'ext_should_rollback', tier=2)\n"
                "def _ok(env, cache=None):\n"
                "    return []\n"
                "raise RuntimeError('simulated plugin syntax/import crash')\n",
                encoding="utf-8",
            )

            # Plugin 4: empty module (0 registrations) -> E_TACTIC_EMPTY_MODULE warning
            p_empty = td_path / "empty_plugin.py"
            p_empty.write_text("X = 42\n", encoding="utf-8")

            with TACTIC_REGISTRY.isolated_session() as sess:
                res_good = sess.load_module(p_good)
                self.assertEqual(len(res_good.entries), 1)
                self.assertEqual(res_good.entries[0].op_kind, "conv2d_int8")
                self.assertEqual(res_good.entries[0].tactic_id, "ext_yolo_probe_tactic")
                self.assertEqual(res_good.entries[0].source, f"external:{p_good.resolve()}")
                self.assertIn("ext_yolo_probe_tactic", TACTIC_POOL.list_tactics("conv2d_int8"))

                # Conflict raises TacticPluginError (subclass of ValueError) with E_TACTIC_CONFLICT & rolls back partial
                with self.assertRaises(TacticPluginError) as ctx_c:
                    sess.load_module(p_conflict)
                self.assertIsInstance(ctx_c.exception, ValueError)
                self.assertEqual(ctx_c.exception.code, "E_TACTIC_CONFLICT")
                self.assertNotIn("ext_partial_before_conflict", TACTIC_POOL.list_tactics("conv2d_int8"))
                self.assertIn("ext_yolo_probe_tactic", TACTIC_POOL.list_tactics("conv2d_int8"))

                # Crash mid-import rolls back with 0 residue while preserving p_good
                with self.assertRaises(TacticPluginError) as ctx_r:
                    sess.load_module(p_crash)
                self.assertEqual(ctx_r.exception.code, "E_TACTIC_LOAD_FAILED")
                self.assertNotIn("ext_should_rollback", TACTIC_POOL.list_tactics("conv2d_int8"))
                self.assertIn("ext_yolo_probe_tactic", TACTIC_POOL.list_tactics("conv2d_int8"))

                # Empty module produces E_TACTIC_EMPTY_MODULE diagnostic
                res_empty = sess.load_module(p_empty)
                self.assertEqual(len(res_empty.entries), 0)
                self.assertTrue(any("E_TACTIC_EMPTY_MODULE" in w for w in res_empty.warnings))

        # Exiting isolated_session guarantees 0 pollution of built-in pool
        self.assertNotIn("ext_yolo_probe_tactic", TACTIC_POOL.list_tactics("conv2d_int8"))
        self.assertEqual(TACTIC_REGISTRY.list_entries(), baseline_entries)

    # ── UT-KRN-15: canonical_shape_key all 10 families & anti-collision checks ──
    def test_ut_krn_15_canonical_shape_key_all_10_families_and_collision_guards(self) -> None:
        self.assertEqual(canonical_shape_key("gemm", {"M": 64, "K": 192, "N": 192}), "64x192x192")
        self.assertEqual(
            canonical_shape_key("gemm_int8", {"M": 64, "K": 192, "N": 192, "out_dtype": "FP16"}),
            "64x192x192_dt=i8_i8_f16",
        )
        self.assertEqual(
            canonical_shape_key("conv2d", {"N": 1, "H": 80, "W": 80, "C": 128, "kernel_hw": (3, 3), "OC": 128, "strides": 1, "pads": 1}),
            "1x80x80x128_k3x3_oc128_s1_p1",
        )
        self.assertEqual(
            canonical_shape_key("conv2d_int8", {"N": 1, "H": 80, "W": 80, "C": 128, "kernel_hw": (3, 3), "OC": 128, "strides": (1, 2), "pads": (1, 0, 1, 0), "dilations": 2}),
            "1x80x80x128_k3x3_oc128_s1x2_p1x0x1x0_d2",
        )
        self.assertEqual(
            canonical_shape_key("dwconv", {"N": 1, "H": 80, "W": 80, "C": 128, "kernel_hw": (3, 3), "strides": 1, "pads": 1}),
            "1x80x80x128_k3x3_s1_p1",
        )
        self.assertEqual(
            canonical_shape_key("maxpool2d", {"N": 1, "H": 20, "W": 20, "C": 256, "kernel_hw": (5, 5), "strides": 1, "pads": 2, "dtype": "UINT8"}),
            "1x20x20x256_k5x5_s1_p2_dt=u8",
        )
        self.assertEqual(
            canonical_shape_key("resize", {"N": 1, "H": 20, "W": 20, "C": 256, "OH": 40, "OW": 40, "mode": "nearest", "coord_mode": "asymmetric"}),
            "1x20x20x256_to_40x40_nearest_asymmetric",
        )
        self.assertEqual(
            canonical_shape_key("vec_sfu_lut", {"N": 1, "H": 80, "W": 80, "C": 128, "func_id": "silu"}),
            "1x80x80x128_silu",
        )
        self.assertEqual(
            canonical_shape_key("concat", {"N": 1, "H": 20, "W": 20, "channels": [256, 256, 256, 256], "axis": 3}),
            "1x20x20_c256+256+256+256_ax3",
        )
        for op in ("bias_add", "relu", "residual_add"):
            self.assertEqual(canonical_shape_key(op, {"M": 64, "N": 192}), "64x192")

        # Reject bool and non-positive dims
        with self.assertRaises(ValueError):
            canonical_shape_key("gemm_int8", {"M": True, "K": 64, "N": 64})
        with self.assertRaises(ValueError):
            canonical_shape_key("gemm_int8", {"M": 0, "K": 64, "N": 64})

    # ── UT-KRN-16: TacticCostCache v1.0 atomic write, corrupt refuse-overwrite, poison defense & stale_hash_count ──
    def test_ut_krn_16_tactic_cost_cache_v1_atomic_write_poison_defense_and_stale_count(self) -> None:
        sku_sha = get_default_sku_sha256()
        isa_sha = get_default_isa_sha256()
        skey = "1x80x80x128_k3x3_oc128_s1_p1"

        rec_a = CalibratedTacticCost(
            sku_name="GEN1_4T",
            op_kind="conv2d",  # alias must normalize to conv2d_int8
            tactic_id="conv2d_xbg_32x128x256",
            shape_key=skey,
            ca_cycles=623930,
            est_mfu=0.7385,
            pct_of_roofline=73.85,
            bottleneck_class="COMPUTE_BOUND",
            sku_sha256=sku_sha,
            isa_sha256=isa_sha,
            ca_preset="asic",
            verified_backends=("pv", "rtl_k8", "rtl_k2"),
            tail_sentinel_0xde_ok=True,
            source_plugin="external:opt_plugins/yolo.py",
            timestamp_utc="2026-12-26T02:30:00Z",
        )
        self.assertEqual(rec_a.op_kind, "conv2d_int8")

        rec_sibling = CalibratedTacticCost(
            sku_name="KV260_ITER1_K2",
            op_kind="conv2d_int8",
            tactic_id="conv2d_xbg_32x128x256",
            shape_key=skey,
            ca_cycles=1840000,
            est_mfu=0.61,
            pct_of_roofline=82.0,
            bottleneck_class="AXI_BW_BOUND",
            sku_sha256=sku_sha,
            isa_sha256=isa_sha,
            ca_preset="kv260",
        )

        # 1. Atomic create & merge preserving sibling SKU/preset entries + alias lookup
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cost_cache.json"
            TacticCostCache.upsert_and_save_atomic(p, rec_a)
            TacticCostCache.upsert_and_save_atomic(p, rec_sibling)
            # Zero leftover .tmp files
            self.assertEqual([f.name for f in Path(td).iterdir()], ["cost_cache.json"])

            loaded = TacticCostCache.load(p, sku_name="GEN1_4T", ca_preset="asic")
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded.load_warnings, [])
            self.assertEqual(loaded.stale_hash_count, 1)  # rec_sibling mismatches GEN1_4T/asic
            # Alias 'conv2d' hits canonical 'conv2d_int8'
            hit = loaded.get("GEN1_4T", "conv2d", "conv2d_xbg_32x128x256", skey, sku_sha256=sku_sha, isa_sha256=isa_sha, ca_preset="asic")
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit.ca_cycles, 623930)

            # Full 64-char hex match: same 16-char prefix with altered suffix MUST miss
            tampered_isa = isa_sha[:63] + ("0" if isa_sha[-1] != "0" else "1")
            self.assertIsNone(
                loaded.get("GEN1_4T", "conv2d_int8", "conv2d_xbg_32x128x256", skey, sku_sha256=sku_sha, isa_sha256=tampered_isa, ca_preset="asic")
            )

            # 2. Write-path refuse-overwrite on corrupt JSON, wrong schema_version, and poisoned entries
            for fname, raw_bytes in (
                ("corrupt.json", b"{not valid json!!!"),
                ("bad_ver.json", json.dumps({"schema_version": "0.9", "entries": {}}).encode("utf-8")),
                (
                    "poisoned_bool.json",
                    json.dumps(
                        {
                            "schema_version": CACHE_SCHEMA_VERSION,
                            "entries": {
                                rec_a.disk_key: {**rec_a.to_disk_dict(), "ca_cycles": True},
                            },
                        }
                    ).encode("utf-8"),
                ),
            ):
                bad_path = Path(td) / fname
                bad_path.write_bytes(raw_bytes)
                with self.assertRaises(TacticCostCacheError):
                    TacticCostCache.upsert_and_save_atomic(bad_path, rec_a)
                # Original file MUST remain byte-for-byte identical
                self.assertEqual(bad_path.read_bytes(), raw_bytes)

            # 3. Read-path graceful fallback on corrupt container + poison defense keeping valid siblings
            corrupt_loaded = TacticCostCache.load(Path(td) / "corrupt.json")
            self.assertEqual(len(corrupt_loaded), 0)
            self.assertGreaterEqual(len(corrupt_loaded.load_warnings), 1)

            old_isa = "0" * 64
            rec_stale = CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="conv2d_int8",
                tactic_id="tier1_conv2d_fallback",
                shape_key=skey,
                ca_cycles=1030800,
                est_mfu=0.447,
                pct_of_roofline=60.0,
                bottleneck_class="AXI_BW_BOUND",
                sku_sha256=sku_sha,
                isa_sha256=old_isa,
                ca_preset="asic",
            )
            mixed_doc = {
                "schema_version": CACHE_SCHEMA_VERSION,
                "entries": {
                    rec_a.disk_key: rec_a.to_disk_dict(),
                    rec_stale.disk_key: rec_stale.to_disk_dict(),
                    rec_sibling.disk_key: rec_sibling.to_disk_dict(),
                    # Poisoned entries: bool, 0, negative, float, sentinel=False, bad bottleneck
                    f"GEN1_4T|{sku_sha[:16]}|{isa_sha[:16]}|asic|conv2d_int8|{skey}|p_bool": {
                        **rec_a.to_disk_dict(),
                        "key": {**rec_a.to_disk_dict()["key"], "tactic_id": "p_bool"},
                        "ca_cycles": True,
                    },
                    f"GEN1_4T|{sku_sha[:16]}|{isa_sha[:16]}|asic|conv2d_int8|{skey}|p_zero": {
                        **rec_a.to_disk_dict(),
                        "key": {**rec_a.to_disk_dict()["key"], "tactic_id": "p_zero"},
                        "ca_cycles": 0,
                    },
                    f"GEN1_4T|{sku_sha[:16]}|{isa_sha[:16]}|asic|conv2d_int8|{skey}|p_float": {
                        **rec_a.to_disk_dict(),
                        "key": {**rec_a.to_disk_dict()["key"], "tactic_id": "p_float"},
                        "ca_cycles": 623930.5,
                    },
                    f"GEN1_4T|{sku_sha[:16]}|{isa_sha[:16]}|asic|conv2d_int8|{skey}|p_sentinel": {
                        **rec_a.to_disk_dict(),
                        "key": {**rec_a.to_disk_dict()["key"], "tactic_id": "p_sentinel"},
                        "tail_sentinel_0xde_ok": False,
                    },
                    f"GEN1_4T|{sku_sha[:16]}|{isa_sha[:16]}|asic|conv2d_int8|{skey}|p_bn": {
                        **rec_a.to_disk_dict(),
                        "key": {**rec_a.to_disk_dict()["key"], "tactic_id": "p_bn"},
                        "bottleneck_class": "INVALID_BOUND",
                    },
                },
            }
            mixed_path = Path(td) / "mixed.json"
            mixed_path.write_text(json.dumps(mixed_doc, indent=2), encoding="utf-8")

            mixed_loaded = TacticCostCache.load(mixed_path, sku_name="GEN1_4T", ca_preset="asic")
            self.assertEqual(len(mixed_loaded), 3)  # rec_a + rec_stale + rec_sibling survived
            self.assertEqual(len(mixed_loaded.load_warnings), 5)  # all 5 poisoned entries skipped
            self.assertEqual(mixed_loaded.stale_hash_count, 2)  # rec_stale + rec_sibling

            # 4. Stale hash mismatches NEVER spam stderr (even when emit_stderr_warnings=True)
            clean_stale_path = Path(td) / "clean_stale.json"
            TacticCostCache(entries={rec_a.key_tuple: rec_a, rec_stale.key_tuple: rec_stale, rec_sibling.key_tuple: rec_sibling}).save(clean_stale_path)
            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                st_loaded = TacticCostCache.load(
                    clean_stale_path, sku_name="GEN1_4T", ca_preset="asic", emit_stderr_warnings=True
                )
            self.assertEqual(stderr_buf.getvalue(), "")
            self.assertEqual(st_loaded.stale_hash_count, 2)

            # 5. Constructor rejects bool/non-positive ca_cycles directly
            for bad_cyc in (True, False, 0, -10, 12.5):
                with self.assertRaises(TacticCostCacheError):
                    CalibratedTacticCost("GEN1_4T", "gemm_int8", "t1", "64x64x64", ca_cycles=bad_cyc)  # type: ignore[arg-type]

            # 6. Non-UTF-8 binary corruption (4.3 BUG-1): load gracefully falls back; upsert refuses overwrite
            non_utf8_bytes = b"\xff\xfe\x80\x81\x00invalid-utf8-payload"
            non_utf8_path = Path(td) / "non_utf8.json"
            non_utf8_path.write_bytes(non_utf8_bytes)
            nu_loaded = TacticCostCache.load(non_utf8_path)
            self.assertEqual(len(nu_loaded), 0)
            self.assertGreaterEqual(len(nu_loaded.load_warnings), 1)
            with self.assertRaises(TacticCostCacheError):
                TacticCostCache.upsert_and_save_atomic(non_utf8_path, rec_a)
            self.assertEqual(non_utf8_path.read_bytes(), non_utf8_bytes)

    # ── Regression: Conv2D 3x3 multi-chunk IC tail truncation + WAR sync (in_c=32/64/128) -> PV 0-ULP ──
    def test_ut_krn_17_conv2d_3x3_multichunk_ic_tail_and_war_pv_0ulp(self) -> None:
        rng = random.Random(2026)
        h_in, w_in, oc = 4, 4, 32
        kh, kw, pt, pb, pl, pr = 3, 3, 1, 1, 1, 1
        ic_tile = 24  # max_ibuf_a_ic_tile_bytes(3, 3)
        act_zp = -7
        shift_amt = 10
        scale_u16 = 320
        zp_out = 5

        for in_c, use_pp in ((32, False), (32, True), (64, True), (128, True)):
            k_chunks = (in_c + ic_tile - 1) // ic_tile
            x_nhwc = [rng.randint(-40, 40) for _ in range(h_in * w_in * in_c)]
            w_hwio = [rng.randint(-30, 30) for _ in range(kh * kw * in_c * oc)]
            packed_w, k_step_b = pack_conv2d_ic_sliced_weight_int8(
                w_hwio, kh=kh, kw=kw, in_c=in_c, out_c=oc, ic_tile=ic_tile, n_tile=oc, k_chunks=k_chunks, n_chunks=1
            )

            # Exact integer reference matching hardware Im2Col + MXU + PPU_STORE
            ref_out = bytearray(h_in * w_in * oc)
            for oh in range(h_in):
                for ow in range(w_in):
                    for o in range(oc):
                        acc = 0
                        for r in range(kh):
                            ih = oh - pt + r
                            for s in range(kw):
                                iw = ow - pl + s
                                w_tap = (r * kw + s) * in_c
                                for c in range(in_c):
                                    xv = x_nhwc[(ih * w_in + iw) * in_c + c] if (0 <= ih < h_in and 0 <= iw < w_in) else act_zp
                                    acc += xv * w_hwio[(w_tap + c) * oc + o]
                        q = shift_round_signed(acc * scale_u16, shift_amt, 0) + zp_out
                        ref_out[(oh * w_in + ow) * oc + o] = max(-128, min(127, q)) & 0xFF

            a_lines = 16 * 7  # 112 lines -> pp_xor=128 (0x80)
            b_lines = 27 * 2 * 4  # 216 lines -> pp_xor=256 (0x100)
            spec = TileSpec(
                op_kind="conv2d_int8",
                m_tile=16,
                n_tile=oc,
                k_tile=kh * kw * ic_tile,
                k_chunks=k_chunks,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, a_lines, pp_xor=0x80 if use_pp else 0, bank_group=0),
                    "b": L1Slice(0x0800, b_lines, pp_xor=0x100 if use_pp else 0, bank_group=1),
                    "out": L1Slice(0x1000, 16, bank_group=2),
                },
                acc_bank_id=0,
                ext_base_ids={"a": 4, "b": 0, "out": 5},
                act_zp=act_zp,
                extra={
                    "virtual_events": True,
                    "k_step_ext_b_b": k_step_b,
                    "im2col_cfg": {
                        "in_h": h_in, "in_w": w_in, "in_c": in_c,
                        "kh": kh, "kw": kw, "stride_h": 1, "stride_w": 1,
                        "pad_top": pt, "pad_bottom": pb, "pad_left": pl, "pad_right": pr,
                        "out_w": w_in, "oh_start": 0, "ow_start": 0,
                        "out_pix_cnt": h_in * w_in, "ic_tile_bytes": ic_tile, "fmap_ext_off32": 0,
                    },
                    "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": shift_amt, "scale_or_l1": scale_u16, "zp_or_l1": zp_out},
                    "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                },
            )
            seg = emit_kernel_segment(spec)
            ops = list(seg.ops) + [halt_op()]
            prog = _encode_phase2a2_program(ops, self.isa, sg_id=f"conv3x3_ic{in_c}")

            # Execute on PVModel and assert exact 0-ULP parity
            pv = PVModel()
            ddr = PvMemoryModel()
            w_addr, a_addr, out_addr, cmd_addr = 0x10000, 0x200000, 0x300000, 0x1000
            cmd_bytes = prog.to_bytes()
            ddr.write(cmd_addr, cmd_bytes)
            ddr.write(w_addr, packed_w)
            ddr.write(a_addr, bytes(v & 0xFF for v in x_nhwc))
            ddr.write(out_addr, b"\xde" * (len(ref_out) + 64))
            ext_bases = [w_addr, 0, 0, 0, a_addr, out_addr, 0, 0]
            res = pv.run_job(ddr, cmd_addr, len(cmd_bytes), ext_bases)
            self.assertEqual(res.status, 0, f"PV fault for in_c={in_c}, use_pp={use_pp}: {res}")
            got = ddr.read_bytes(out_addr, len(ref_out))
            self.assertEqual(got, bytes(ref_out), f"Conv2D 3x3 in_c={in_c} use_pp={use_pp} PV mismatch vs 0-ULP oracle")
            self.assertEqual(ddr.read_bytes(out_addr + len(ref_out), 64), b"\xde" * 64)

    # ── Regression: DWConv 3x3 per-channel rescaling (gran=1, shift=20 & 24) -> PV <= 1 ULP (0 saturation) ──
    def test_ut_krn_18_dwconv_3x3_per_channel_rescaling_pv(self) -> None:
        rng = random.Random(2027)
        h_in, w_in, c_dim = 4, 4, 16
        kh, kw = 3, 3
        act_zp = -3

        for shift_amt, max_allowed_ulp in ((20, 0), (24, 1)):
            x_nhwc = [rng.randint(-90, 90) for _ in range(h_in * w_in * c_dim)]
            w_hwc = [rng.randint(-120, 120) for _ in range(kh * kw * c_dim)]
            bias_i32 = [rng.randint(-5000, 5000) for _ in range(c_dim)]
            # Include high-bit UINT16 scales (> 32767) and non-zero signed ZPs
            scales_u16 = [rng.randint(18000, 62000) for _ in range(c_dim)]
            scales_u16[0] = 65535
            scales_u16[1] = 32768
            zps_i16 = [rng.randint(-20, 20) for _ in range(c_dim)]

            # Exact oracle matching graph_interpreter.eval_graph_int8 DWConv
            ref_out = bytearray(h_in * w_in * c_dim)
            for oh in range(h_in):
                for ow in range(w_in):
                    for c in range(c_dim):
                        acc = bias_i32[c]
                        for r in range(kh):
                            ih = oh - 1 + r
                            for s in range(kw):
                                iw = ow - 1 + s
                                xv = x_nhwc[(ih * w_in + iw) * c_dim + c] if (0 <= ih < h_in and 0 <= iw < w_in) else act_zp
                                acc += xv * w_hwc[(r * kw + s) * c_dim + c]
                        q = shift_round_signed(acc * scales_u16[c], shift_amt, 0) + zps_i16[c]
                        ref_out[(oh * w_in + ow) * c_dim + c] = max(-128, min(127, q)) & 0xFF

            # Verify test case isn't trivially all-saturated
            signed_ref = [b - 256 if b >= 128 else b for b in ref_out]
            self.assertGreater(sum(1 for v in signed_ref if -120 < v < 120), 64)

            w_bytes = struct.pack(f"<{len(w_hwc)}i", *w_hwc)
            b_bytes = struct.pack(f"<{len(bias_i32)}i", *bias_i32)
            sc_bytes = struct.pack(f"<{len(scales_u16)}H", *scales_u16)
            zp_bytes = struct.pack(f"<{len(zps_i16)}h", *zps_i16)
            off_w = 0
            off_b = ((len(w_bytes) + 63) // 64) * 64
            off_sc = ((off_b + len(b_bytes) + 63) // 64) * 64
            off_zp = ((off_sc + len(sc_bytes) + 63) // 64) * 64
            wgt_blob = bytearray(off_zp + len(zp_bytes) + 64)
            wgt_blob[off_w : off_w + len(w_bytes)] = w_bytes
            wgt_blob[off_b : off_b + len(b_bytes)] = b_bytes
            wgt_blob[off_sc : off_sc + len(sc_bytes)] = sc_bytes
            wgt_blob[off_zp : off_zp + len(zp_bytes)] = zp_bytes

            spec = TileSpec(
                op_kind="dwconv_int8",
                m_tile=16,
                n_tile=c_dim,
                k_tile=9,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT32",
                out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, 9 * 16, bank_group=0),
                    "rescale_scratch": L1Slice(0x0100, 3 * 2, bank_group=0),
                    "b": L1Slice(0x0800, 9 * 2, bank_group=1),
                    "bias": L1Slice(0x0820, 2, bank_group=1),
                    "scale": L1Slice(0x0824, 1, bank_group=1),
                    "zp": L1Slice(0x0828, 1, bank_group=1),
                    "acc_i32": L1Slice(0x1000, 16 * 2, bank_group=2),
                    "x_i32": L1Slice(0x1800, 16 * 2, bank_group=3),
                    "out": L1Slice(0x1840, 16, bank_group=3),
                },
                acc_bank_id=0,
                ext_base_ids={"a": 4, "b": 0, "bias": 0, "scale": 0, "zp": 0, "out": 5},
                bias_en=True,
                agu_slots=(0, 1, 2, 3),
                act_zp=act_zp,
                extra={
                    "virtual_events": True,
                    "ext_offsets": {"a": 0, "b": off_w, "bias": off_b, "scale": off_sc, "zp": off_zp, "out": 0},
                    "quant_cfg": {"scale_is_fp16": 0, "gran": 1, "shift_amt": shift_amt, "scale_or_l1": 0x0824, "zp_or_l1": 0x0828},
                    "im2col_cfg": {
                        "in_h": h_in, "in_w": w_in, "in_c": c_dim, "out_c": c_dim, "groups": c_dim,
                        "kh": kh, "kw": kw, "stride_h": 1, "stride_w": 1,
                        "pad_top": 1, "pad_bottom": 1, "pad_left": 1, "pad_right": 1,
                        "out_w": w_in, "out_pix_cnt": h_in * w_in, "ic_tile_bytes": c_dim,
                    },
                },
            )
            seg = emit_kernel_segment(spec)
            ops = list(seg.ops) + [halt_op()]
            prog = _encode_phase2a2_program(ops, self.isa, sg_id=f"dwconv_sh{shift_amt}")

            pv = PVModel()
            ddr = PvMemoryModel()
            w_addr, a_addr, out_addr, cmd_addr = 0x10000, 0x200000, 0x300000, 0x1000
            cmd_bytes = prog.to_bytes()
            ddr.write(cmd_addr, cmd_bytes)
            ddr.write(w_addr, bytes(wgt_blob))
            ddr.write(a_addr, bytes(v & 0xFF for v in x_nhwc))
            ddr.write(out_addr, b"\xde" * (len(ref_out) + 64))
            ext_bases = [w_addr, 0, 0, 0, a_addr, out_addr, 0, 0]
            res = pv.run_job(ddr, cmd_addr, len(cmd_bytes), ext_bases)
            self.assertEqual(res.status, 0, f"DWConv PV fault shift={shift_amt}: {res}")
            got = ddr.read_bytes(out_addr, len(ref_out))
            self.assertEqual(ddr.read_bytes(out_addr + len(ref_out), 64), b"\xde" * 64)

            max_err = 0
            for g_b, r_b in zip(got, ref_out):
                g_s = g_b - 256 if g_b >= 128 else g_b
                r_s = r_b - 256 if r_b >= 128 else r_b
                max_err = max(max_err, abs(g_s - r_s))
            self.assertLessEqual(max_err, max_allowed_ulp, f"DWConv shift={shift_amt} max_err={max_err} > {max_allowed_ulp}")

    # ── Regression: MaxPool2d SPPF 5x5 resources() / resources_for_axes() parity (4.3 BUG-4) ──
    def test_ut_krn_19_maxpool2d_sppf_resources_parity(self) -> None:
        fam = get_op_family("maxpool2d_int8")
        # 1x8x8x16 k=5x5 s=1 p=2: resources() MUST declare >= emit_segment() required lines for a & tmp
        res_4 = fam.resources(32, 25, 16, taps=25, separable_5x5=True, w_tile=8)
        self.assertGreaterEqual(res_4.l1_buffers["a"].lines, 5 * 64)
        self.assertGreaterEqual(res_4.l1_buffers["tmp"].lines, 64)
        env = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=self.sku,
            tensor_shapes={"a": TensorShapeSpec.nhwc("a", 1, 8, 8, 16)},
            op_attrs={"kernel_hw": (5, 5), "strides": (1, 1), "pads": (2, 2, 2, 2), "separable_5x5": True},
        )
        props = query_op_tactics("maxpool2d_int8", env)
        sppf_prop = next(p for p in props if p.tactic_id == "maxpool2d_sppf_5x5_sep")
        self.assertGreaterEqual(sppf_prop.resources.l1_buffers["a"].lines, 5 * 64)
        self.assertGreaterEqual(sppf_prop.resources.l1_buffers["tmp"].lines, 64)

    # ── Regression: 5.1 Red-Team [P0-1] DWConv C=64 weight stride & [P1-1] dedicated rescale_scratch E2E ──
    def test_ut_krn_20_dwconv_redteam_multichannel_and_1x1_asymmetric_e2e(self) -> None:
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.frontend.onnx_proto import (
            ATTR_INT,
            ATTR_INTS,
            ONNX_DTYPE_FLOAT,
            OnnxAttribute,
            OnnxGraph,
            OnnxModel,
            OnnxNode,
            OnnxTensor,
            OnnxValueInfo,
            encode_onnx_model,
        )
        from sw.compiler.ir.npub_format import unpack_npub
        from sw.compiler.midend.quantizer import QuantConfig

        # 1. Negative guards on rescale_scratch (missing / short / overlap)
        base_bufs = {
            "a": L1Slice(0x0000, 4, bank_group=0),
            "b": L1Slice(0x0800, 4, bank_group=1),
            "bias": L1Slice(0x0804, 4, bank_group=1),
            "scale": L1Slice(0x0808, 2, bank_group=1),
            "zp": L1Slice(0x080A, 2, bank_group=1),
            "acc_i32": L1Slice(0x1000, 16, bank_group=2),
            "x_i32": L1Slice(0x1800, 16, bank_group=3),
            "out": L1Slice(0x1810, 4, bank_group=3),
        }
        def _mk_dw1x1(bufs: dict) -> TileSpec:
            return TileSpec(
                op_kind="dwconv_int8",
                m_tile=4,
                n_tile=32,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT32",
                out_dtype="INT8",
                l1_bufs=bufs,
                acc_bank_id=0,
                ext_base_ids={"a": 4, "b": 0, "bias": 0, "scale": 0, "zp": 0, "out": 5},
                bias_en=True,
                agu_slots=(0, 1, 2, 3),
                extra={
                    "virtual_events": True,
                    "quant_cfg": {"scale_is_fp16": 0, "gran": 1, "shift_amt": 20, "scale_or_l1": 0x0808, "zp_or_l1": 0x080A},
                    "im2col_cfg": {
                        "in_h": 2, "in_w": 2, "in_c": 32, "out_c": 32, "groups": 32,
                        "kh": 1, "kw": 1, "stride_h": 1, "stride_w": 1,
                        "pad_top": 0, "pad_bottom": 0, "pad_left": 0, "pad_right": 0,
                        "out_w": 2, "out_pix_cnt": 4, "ic_tile_bytes": 32,
                    },
                },
            )

        with self.assertRaises(KernelValidationError) as ctx_miss:
            emit_kernel_segment(_mk_dw1x1(dict(base_bufs)))
        self.assertEqual(ctx_miss.exception.code, "E_KRN_BUF_MISSING")

        short_bufs = dict(base_bufs, rescale_scratch=L1Slice(0x0010, 8, bank_group=0))
        with self.assertRaises(KernelValidationError) as ctx_short:
            emit_kernel_segment(_mk_dw1x1(short_bufs))
        self.assertEqual(ctx_short.exception.code, "E_KRN_L1_SIZE_SHORT")

        overlap_bufs = dict(base_bufs, rescale_scratch=L1Slice(0x0800, 12, bank_group=1))
        with self.assertRaises(KernelValidationError) as ctx_ovl:
            emit_kernel_segment(_mk_dw1x1(overlap_bufs))
        self.assertEqual(ctx_ovl.exception.code, "E_KRN_L1_OOB_OR_OVERLAP")

        # Valid 1x1 DWConv emits SyncAnchors for rescale_scratch and passes validation
        ok_bufs = dict(base_bufs, rescale_scratch=L1Slice(0x0010, 12, bank_group=0))
        seg_ok = emit_kernel_segment(_mk_dw1x1(ok_bufs))
        self.assertTrue(any(a.role == "rescale_scratch" and a.kind == "l1_write_start" for a in seg_ok.anchors))

        # 2. Full E2E compile_onnx_to_npub + StaticGate + PVModel on both 5.1 counterexamples
        def _cosine(a_vec: list, b_vec: list) -> float:
            dot = sum(float(x) * float(y) for x, y in zip(a_vec, b_vec))
            na = sum(float(x) * float(x) for x in a_vec) ** 0.5
            nb = sum(float(y) * float(y) for y in b_vec) ** 0.5
            return dot / max(1e-12, na * nb)

        def _run_dw_e2e(
            *,
            h_in: int,
            w_in: int,
            c_in: int,
            kh: int,
            kw: int,
            pad: int,
            act_symmetric: bool,
            seed: int,
            non_neg_io: bool = False,
        ) -> tuple:
            rng = random.Random(seed)
            if non_neg_io:
                x_nchw = [rng.uniform(0.0, 2.0) for _ in range(c_in * h_in * w_in)]
                w_oihw = [rng.uniform(0.1, 0.8) for _ in range(c_in * kh * kw)]
                b_c = [rng.uniform(0.0, 0.5) for _ in range(c_in)]
            else:
                x_nchw = [rng.uniform(-1.5, 1.5) for _ in range(c_in * h_in * w_in)]
                w_oihw = [rng.uniform(-0.8, 0.8) for _ in range(c_in * kh * kw)]
                b_c = [rng.uniform(-0.3, 0.3) for _ in range(c_in)]

            model = OnnxModel(
                ir_version=8,
                opset_version=13,
                graph=OnnxGraph(
                    name=f"dw_k{kh}_c{c_in}",
                    inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, c_in, h_in, w_in])],
                    outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, c_in, h_in, w_in])],
                    initializers=[
                        OnnxTensor("W", [c_in, 1, kh, kw], ONNX_DTYPE_FLOAT, values=list(w_oihw)),
                        OnnxTensor("B", [c_in], ONNX_DTYPE_FLOAT, values=list(b_c)),
                    ],
                    nodes=[
                        OnnxNode(
                            op_type="Conv",
                            inputs=["X", "W", "B"],
                            outputs=["Y"],
                            name="dwconv0",
                            attributes={
                                "group": OnnxAttribute("group", ATTR_INT, i=c_in),
                                "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[kh, kw]),
                                "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                                "pads": OnnxAttribute("pads", ATTR_INTS, ints=[pad, pad, pad, pad]),
                            },
                        ),
                    ],
                ),
            )
            onnx_bytes = encode_onnx_model(model)
            # Calibration input in NHWC
            x_nhwc_f = [
                x_nchw[(c * h_in + hh) * w_in + ww]
                for hh in range(h_in)
                for ww in range(w_in)
                for c in range(c_in)
            ]
            npub_bytes, arts = compile_onnx_to_npub(
                onnx_bytes,
                calib_inputs=[{"X": x_nhwc_f}],
                sku_name="GEN1_4T",
                quant_cfg=QuantConfig(act_symmetric=act_symmetric),
            )
            _hdr, cmd_bytes, wgt_bytes, const_bytes = unpack_npub(npub_bytes)
            x_td = arts.graph_ir.tensors["X"]
            y_td = arts.graph_ir.tensors["Y"]
            assert x_td.quant is not None and y_td.quant is not None
            x_scale = float(x_td.quant.scale[0])
            x_zp = int(x_td.quant.zero_point[0])
            y_scale = float(y_td.quant.scale[0])
            y_zp = int(y_td.quant.zero_point[0])
            x_q = [max(-128, min(127, int(round(v / x_scale)) + x_zp)) for v in x_nhwc_f]

            pv = PVModel()
            ddr = PvMemoryModel()
            cmd_addr, wgt_addr, arena_addr, in_addr, out_addr, cst_addr = (
                0x1000, 0x100000, 0x200000, 0x300000, 0x400000, 0x500000
            )
            ddr.write(cmd_addr, cmd_bytes)
            ddr.write(wgt_addr, wgt_bytes)
            if const_bytes:
                ddr.write(cst_addr, const_bytes)
            ddr.write(in_addr, bytes(v & 0xFF for v in x_q))
            n_out = h_in * w_in * c_in
            ddr.write(out_addr, b"\xde" * (n_out + 64))
            ext_bases = [wgt_addr, arena_addr, 0, 0, in_addr, out_addr, cst_addr, 0]
            res = pv.run_job(ddr, cmd_addr, len(cmd_bytes), ext_bases)
            self.assertEqual(res.status, 0, f"DWConv E2E PV fault: {res}")
            self.assertEqual(ddr.read_bytes(out_addr + n_out, 64), b"\xde" * 64)
            got_q = [b - 256 if b >= 128 else b for b in ddr.read_bytes(out_addr, n_out)]
            got_f = [(q - y_zp) * y_scale for q in got_q]

            # Independent FP64 golden reference directly on NHWC float
            ref_f = []
            for oh in range(h_in):
                for ow in range(w_in):
                    for c in range(c_in):
                        acc = b_c[c]
                        for r in range(kh):
                            ih = oh - pad + r
                            for s in range(kw):
                                iw = ow - pad + s
                                if 0 <= ih < h_in and 0 <= iw < w_in:
                                    acc += x_nchw[(c * h_in + ih) * w_in + iw] * w_oihw[(c * kh + r) * kw + s]
                        ref_f.append(acc)
            return _cosine(got_f, ref_f), y_zp, got_q

        # Counterexample 1: DWConv 3x3 (1, 4, 4, 64) -> n_chunks=2 (tests ext_strides_b['b'] = 64*4)
        cos_c64, _zp64, _ = _run_dw_e2e(h_in=4, w_in=4, c_in=64, kh=3, kw=3, pad=1, act_symmetric=True, seed=5101)
        self.assertGreater(cos_c64, 0.999, f"DWConv 3x3 C=64 cosine={cos_c64:.6f} <= 0.999")

        # Counterexample 2: DWConv 1x1 (1, 2, 2, 32) + act_symmetric=False (out_zp == -128, a/b only 4 lines!)
        cos_1x1, zp_1x1, _ = _run_dw_e2e(
            h_in=2, w_in=2, c_in=32, kh=1, kw=1, pad=0, act_symmetric=False, seed=5102, non_neg_io=True
        )
        self.assertEqual(zp_1x1, -128)
        self.assertGreater(cos_1x1, 0.999, f"DWConv 1x1 asymmetric (zp=-128) cosine={cos_1x1:.6f} <= 0.999")

    # ── Regression: YOLOv8n/s SPPF MaxPool2d 5x5 (10x10x128 / 20x20x128 / 10x10x256 / 20x20x256) BG<=2048 & 0-ULP ──
    def test_ut_krn_21_maxpool2d_sppf_yolov8_shapes_bg_budget_and_e2e_0ulp(self) -> None:
        from sw.compiler.backend.codegen import optimize_csrs
        from sw.compiler.backend.loop_agu_lower import lower_to_schedule_ir
        from sw.compiler.backend.pipe_scheduler import schedule_tiles
        from sw.compiler.frontend.onnx_importer import TensorDataStore
        from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph, TensorDesc
        from sw.compiler.midend.graph_interpreter import eval_graph_int8

        bg_lines = (int(self.sku["l1_kb"]) * 1024 // 32) // 4
        self.assertEqual(bg_lines, 2048)

        # 1. Verify BOTH Tier-1 & Tier-2 SPPF proposals fit within bg_lines=2048 across all YOLOv8n/s SPPF shapes
        for h_in, w_in, c_in in ((10, 10, 128), (20, 20, 128), (10, 10, 256), (20, 20, 256)):
            env = TacticEnv(
                sku_name="GEN1_4T",
                sku_params=self.sku,
                tensor_shapes={"a": TensorShapeSpec.nhwc("a", 1, h_in, w_in, c_in)},
                op_attrs={"kernel_hw": (5, 5), "strides": (1, 1), "pads": (2, 2, 2, 2)},
                m_total=h_in * w_in,
                k_total=25,
                n_total=c_in,
            )
            props = query_op_tactics("maxpool2d_int8", env)
            by_id = {p.tactic_id: p for p in props}
            self.assertIn("tier1_maxpool2d_im2col_tree", by_id)
            self.assertIn("maxpool2d_sppf_5x5_sep", by_id)
            for tid, prop in by_id.items():
                bg_used = [0, 0, 0, 0]
                for bd in prop.resources.l1_buffers.values():
                    bg_used[bd.bank_group % 4] += bd.lines
                self.assertTrue(
                    all(u <= bg_lines for u in bg_used),
                    f"MaxPool2d {h_in}x{w_in}x{c_in} {tid} overflowed BG budget: {bg_used} > {bg_lines}",
                )

        # 2. Verify DWConv 7x7x512 (ResNet-18 GAP) fits BG budget cleanly
        dw_env = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=self.sku,
            tensor_shapes={"a": TensorShapeSpec.nhwc("a", 1, 7, 7, 512)},
            op_attrs={"kernel_hw": (7, 7), "strides": (1, 1), "pads": (0, 0, 0, 0)},
            bias_en=True,
            per_channel=True,
            out_dtype="INT8",
            m_total=1,
            k_total=49,
            n_total=512,
        )
        dw_props = query_op_tactics("dwconv_int8", dw_env)
        self.assertGreaterEqual(len(dw_props), 1)
        for prop in dw_props:
            bg_used = [0, 0, 0, 0]
            for bd in prop.resources.l1_buffers.values():
                bg_used[bd.bank_group % 4] += bd.lines
            self.assertTrue(all(u <= bg_lines for u in bg_used), f"DWConv 7x7x512 overflowed BG: {bg_used}")

        # 3. Full compiler backend + StaticGate + PVModel 0-ULP on 10x10x128 (non-divisible h_tile tail) & 20x20x256
        rng = random.Random(2028)
        for h_in, w_in, c_in in ((10, 10, 128), (20, 20, 256)):
            x_vals = [rng.randint(-120, 120) for _ in range(h_in * w_in * c_in)]
            tensors = {
                "x": TensorDesc("x", (1, h_in, w_in, c_in), "INT8", "NHWC"),
                "y": TensorDesc("y", (1, h_in, w_in, c_in), "INT8", "NHWC"),
            }
            node = OpNode("mp_sppf", "MaxPool2d", ("x",), ("y",), {"kernel_hw": (5, 5), "strides": (1, 1), "pads": (2, 2, 2, 2)})
            sg = Subgraph(subgraph_id="sg_sppf", target="NPU", nodes=[node], inputs=["x"], outputs=["y"])
            g = GraphIR(model_name="sppf_test", tensors=tensors, subgraphs=[sg])
            data = TensorDataStore()

            sched, _wgt, _arena = lower_to_schedule_ir(sg, tensors, data, sku_name="GEN1_4T", isa=self.isa)
            segs = [emit_kernel_segment(t) for t in sched.tiles]
            ops = optimize_csrs(schedule_tiles(segs, sched.tiles), self.isa)
            verify_static_gates(ops, self.isa, sku_name="GEN1_4T")
            prog = assemble_ops(ops, self.isa, subgraph_id="sg_sppf")

            ref = eval_graph_int8(g, data, {"x": x_vals})["y"]
            pv = PVModel()
            ddr = PvMemoryModel()
            cmd_addr, in_addr, out_addr = 0x1000, 0x200000, 0x400000
            cmd_bytes = prog.to_bytes()
            ddr.write(cmd_addr, cmd_bytes)
            ddr.write(in_addr, bytes(v & 0xFF for v in x_vals))
            ddr.write(out_addr, b"\xde" * (len(ref) + 64))
            res = pv.run_job(ddr, cmd_addr, len(cmd_bytes), [0x10000, 0x100000, 0, 0, in_addr, out_addr, 0, 0])
            self.assertEqual(res.status, 0, f"SPPF {h_in}x{w_in}x{c_in} PV fault: {res}")
            got = [b - 256 if b >= 128 else b for b in ddr.read_bytes(out_addr, len(ref))]
            self.assertEqual(got, ref, f"SPPF {h_in}x{w_in}x{c_in} PV output != 0-ULP oracle")
            self.assertEqual(ddr.read_bytes(out_addr + len(ref), 64), b"\xde" * 64)

    # ── Regression: 4-branch Concat (l1_copy_2d) with DDR inputs (YOLOv8n /model.4/Concat) 0-ULP ──
    def test_ut_krn_22_concat_l1_copy_2d_ddr_inputs_4branch_pv_0ulp(self) -> None:
        rng = random.Random(2029)
        rows = 64  # e.g. 8x8 spatial, 4 branches x 32 ch = 128 ch (8192 bytes)
        channels = (32, 32, 32, 32)
        c_total = sum(channels)
        branches = [[rng.randint(-120, 120) for _ in range(rows * ch)] for ch in channels]
        ref_out = bytearray()
        for r in range(rows):
            for b_idx, ch in enumerate(channels):
                off = r * ch
                ref_out.extend(v & 0xFF for v in branches[b_idx][off : off + ch])

        # 1. Direct TileSpec: out_to_ddr=True and out_to_ddr=False (L1-cascaded consumer)
        for out_to_ddr in (True, False):
            spec = TileSpec(
                op_kind="concat_int8",
                m_tile=rows,
                n_tile=c_total,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={
                    "in_0": L1Slice(0x0000, rows * 1, bank_group=0),
                    "in_1": L1Slice(0x0800, rows * 1, bank_group=1),
                    "in_2": L1Slice(0x0040, rows * 1, bank_group=0),
                    "in_3": L1Slice(0x0840, rows * 1, bank_group=1),
                    "out": L1Slice(0x1000, rows * 4, bank_group=2),
                },
                acc_bank_id=0,
                ext_base_ids={"in_0": 1, "in_1": 1, "in_2": 1, "in_3": 1, "out": 5} if out_to_ddr else {"in_0": 1, "in_1": 1, "in_2": 1, "in_3": 1},
                tensor_bindings=tuple(
                    TensorBinding(f"in_{i}", loc="DDR", already_loaded=False, bank_group=i % 2)
                    for i in range(4)
                ),
                extra={
                    "virtual_events": True,
                    "out_to_ddr": out_to_ddr,
                    "ext_offsets": {f"in_{i}": i * rows * 32 for i in range(4)} | ({"out": 0} if out_to_ddr else {}),
                    "concat_cfg": {"axis": 3, "channels": channels, "rows": rows, "mode": "l1_copy_2d"},
                },
            )
            seg = emit_kernel_segment(spec)
            loads = [o for o in seg.ops if o.mnemonic == "TMA_LOAD_2D"]
            copies = [o for o in seg.ops if o.mnemonic == "TMA_COPY_L1"]
            stores = [o for o in seg.ops if o.mnemonic == "TMA_STORE_2D"]
            sets = [o for o in seg.ops if o.mnemonic == "SET_EVENT"]
            waits = [o for o in seg.ops if o.mnemonic == "WAIT_EVENT"]
            self.assertEqual(len(loads), 4, "Must emit 4 TMA_LOAD_2D for 4 non-L1-resident DDR branches")
            self.assertEqual(len(copies), 4, "Must emit 4 TMA_COPY_L1(mode_2d=1)")
            self.assertEqual(len(sets), 1)
            self.assertEqual(len(waits), 1)
            self.assertEqual(len(stores), 1 if out_to_ddr else 0)
            self.assertGreaterEqual(seg.intra_event_count, 1)
            # Verify SyncAnchors record TMA_LD write for every DDR branch
            for i in range(4):
                self.assertTrue(any(a.pipe == "TMA_LD" and a.role == f"in_{i}" and a.kind == "l1_write_start" for a in seg.anchors))

            ops = list(seg.ops)
            if not out_to_ddr:
                # Append standalone readout store (outside concat seg) to verify L1 out[0x1000] is 0-ULP bit-exact
                from sw.kernels.base import cfg_seti, pack_csr_tma_shape, pack_csr_tma_st_attr, pack_csr_tma_stride, tma_store_2d_lit

                ops.extend(
                    [
                        cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "readout L1 out"),
                        cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(rows, c_total, 0), "readout shape"),
                        cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(c_total, c_total // 32), "readout stride"),
                        tma_store_2d_lit(5, 0, 0x1000, comment="readout L1 out -> DDR"),
                    ]
                )
            ops.append(halt_op())
            verify_static_gates(ops, self.isa, sku_name="GEN1_4T")
            prog = _encode_phase2a2_program(ops, self.isa, sg_id=f"concat_l1_ddr_{out_to_ddr}")

            pv = PVModel()
            ddr = PvMemoryModel()
            cmd_addr, arena_addr, out_addr = 0x1000, 0x100000, 0x300000
            cmd_bytes = prog.to_bytes()
            ddr.write(cmd_addr, cmd_bytes)
            for i in range(4):
                ddr.write(arena_addr + i * rows * 32, bytes(v & 0xFF for v in branches[i]))
            ddr.write(out_addr, b"\xde" * (len(ref_out) + 64))
            res = pv.run_job(ddr, cmd_addr, len(cmd_bytes), [0, arena_addr, 0, 0, 0, out_addr, 0, 0])
            self.assertEqual(res.status, 0, f"Concat l1_copy_2d out_to_ddr={out_to_ddr} PV fault: {res}")
            got = ddr.read_bytes(out_addr, len(ref_out))
            self.assertEqual(got, bytes(ref_out), f"Concat 4-branch DDR->l1_copy_2d (out_to_ddr={out_to_ddr}) must be 0-ULP")
            self.assertEqual(ddr.read_bytes(out_addr + len(ref_out), 64), b"\xde" * 64)

        # 2. Verify YOLOv8s 4x256=1024ch tactic fits within BG=2048 lines and sets accurate ddr_read_bytes
        env_s = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=self.sku,
            op_attrs={"H": 20, "W": 20, "channels": (256, 256, 256, 256)},
            cascade_in_l1=False,
        )
        props = query_op_tactics("concat_int8", env_s)
        l1_prop = next(p for p in props if p.tactic_id == "tier2_concat_l1_copy_2d")
        self.assertGreater(l1_prop.ddr_read_bytes, 0)
        bg_used = [0, 0, 0, 0]
        for bd in l1_prop.resources.l1_buffers.values():
            bg_used[bd.bank_group % 4] += bd.lines
        self.assertTrue(all(u <= 2048 for u in bg_used), f"Concat 4x256 overflowed BG: {bg_used}")


if __name__ == "__main__":
    unittest.main()
