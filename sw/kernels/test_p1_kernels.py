"""Unit & Negative-Injection Test Suite for 3.1 P1 Micro-Kernel Templates & 5-Item White-Box Contracts v2.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §3.2, §3.3, §4.2, §6.2
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py
"""
from __future__ import annotations

import unittest

from sw.compiler.backend.codegen import assemble_ops, disassemble_u64
from sw.compiler.backend.pipe_scheduler import verify_static_gates
from sw.compiler.backend.weight_packer import pack_fractal_weight_int8 as compiler_pack_fractal
from sw.compiler.ir import op_contract
from sw.compiler.ir.npu_isa_v1 import CsrId, ENUMS, PipeId
from sw.compiler.ir.npu_sku_params import SKUS
from sw.compiler.ir.schedule_ir import L1Slice, TensorBinding, TileSpec
from sw.compiler.isa_spec import IsaSpec
from sw.kernels import (
    TACTIC_POOL,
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
    TacticEnv,
    TacticPool,
    TacticProposal,
    TensorRoleSpec,
    emit_kernel,
    emit_kernel_ops,
    emit_kernel_segment,
    get_op_family,
    list_supported_kernels,
    query_op_tactics,
    register_tactic,
    validate_segment_events,
)
from sw.kernels.base import halt_op, set_event, wait_event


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
            {"gemm_int8", "bias_add_int8", "relu_int8", "residual_add_int8"},
        )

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


if __name__ == "__main__":
    unittest.main()
