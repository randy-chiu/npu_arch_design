"""Unit & Negative-Injection Test Suite for 3.1 P1 Micro-Kernel Templates (UT-KRN-01..07 & NEG-01..06)."""
from __future__ import annotations

import unittest

from sw.compiler.backend.codegen import assemble_ops, disassemble_u64
from sw.compiler.backend.pipe_scheduler import verify_static_gates
from sw.compiler.ir.npu_isa_v1 import ENUMS
from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
from sw.compiler.isa_spec import IsaSpec
from sw.kernels import (
    KernelValidationError,
    emit_kernel,
    list_supported_kernels,
)
from sw.kernels.base import halt_op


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


if __name__ == "__main__":
    unittest.main()
