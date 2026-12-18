#!/usr/bin/env python3
"""4.3 Compiler QA: 12-Class Negative-Injection Static Gate Matrix (TC-NPUSW-NEG-01..12)."""
from __future__ import annotations

import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.machine_ir import EventSlotBudget, MachineInsn, MachineProgram
from sw.compiler.ir.npu_isa_v1 import CSU_IRQ_BITS, CsrId, InsnClass, INSTRUCTIONS
from sw.compiler.ir.npub_format import pack_npub, unpack_npub
from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
from verif.pv_model.npu_pv_model import NPU_ERR_HW_FAULT, NPU_ERR_TIMEOUT, PVModel, PvMemoryModel


def _make_tile(**kwargs) -> TileSpec:
    defaults = dict(
        op_kind="gemm_int8",
        m_tile=16,
        n_tile=16,
        k_tile=16,
        k_chunks=1,
        act_dtype="INT8",
        wgt_dtype="INT8",
        out_dtype="INT8",
        l1_bufs={"a": L1Slice(0x0000, 16)},
        acc_bank_id=0,
        ext_base_ids={"a": 4},
    )
    defaults.update(kwargs)
    return TileSpec(**defaults)


def _run_pv(words: list[int]):
    ddr = PvMemoryModel()
    blob = b"".join(w.to_bytes(8, "little") for w in words)
    ddr.write_bytes(0x1000, blob)
    return PVModel().run_job(ddr, 0x1000, len(blob), [0] * 8, max_steps=300)


class TestCompilerNegativeGates(unittest.TestCase):
    def test_neg_01_l1_oob(self) -> None:
        """TC-NPUSW-NEG-01: L1 slice exceeding 8192 lines must be rejected."""
        bad = _make_tile(l1_bufs={"a": L1Slice(0x1FF0, 32)})
        with self.assertRaises(ValueError):
            bad.validate()

    def test_neg_02_l1_overlap(self) -> None:
        """TC-NPUSW-NEG-02: 1-line overlap between concurrent L1 slices must be rejected."""
        bad = _make_tile(l1_bufs={"a": L1Slice(0x0000, 0x40), "b": L1Slice(0x003F, 0x40)})
        with self.assertRaises(ValueError):
            bad.validate()

    def test_neg_03_pp_xor_invalid(self) -> None:
        """TC-NPUSW-NEG-03: pp_xor base collision, carry-bit aliasing, and Pong OOB."""
        for bad_slice in [
            L1Slice(0x1000, 32, pp_xor=0x1000),  # base & pp_xor != 0
            L1Slice(0x00F0, 32, pp_xor=0x0100),  # carry bit crossing
            L1Slice(0x1800, 32, pp_xor=0x2000),  # pong >= 8192
        ]:
            with self.assertRaises(ValueError):
                _make_tile(l1_bufs={"a": bad_slice}).validate()

    def test_neg_04_acc_overflow_and_bad_bank(self) -> None:
        """TC-NPUSW-NEG-04: ACC tile > 16KB and invalid acc_bank_id=2."""
        with self.assertRaises(ValueError):
            _make_tile(m_tile=64, n_tile=128).validate()
        with self.assertRaises(ValueError):
            _make_tile(acc_bank_id=2).validate()

    def test_neg_05_event_underflow(self) -> None:
        """TC-NPUSW-NEG-05: WAIT before SET rejected."""
        eb = EventSlotBudget()
        with self.assertRaises(ValueError):
            eb.record_wait(1 << 0, consume=True)

    def test_neg_06_event_overflow(self) -> None:
        """TC-NPUSW-NEG-06: >15 in-flight event tokens rejected."""
        eb = EventSlotBudget()
        for _ in range(15):
            eb.record_set(1 << 3)
        with self.assertRaises(ValueError):
            eb.record_set(1 << 3)

    def test_neg_07_event_imbalance_at_halt(self) -> None:
        """TC-NPUSW-NEG-07: Unbalanced #SET != #WAIT at HALT rejected."""
        eb = EventSlotBudget()
        for _ in range(3):
            eb.record_set(1 << 2)
        for _ in range(2):
            eb.record_wait(1 << 2, consume=True)
        with self.assertRaises(ValueError):
            eb.verify_balanced()

    def test_neg_08_cross_pipe_deadlock_detected(self) -> None:
        """TC-NPUSW-NEG-08: Pipe0 WAIT(e1)->SET(e0) + Pipe2 WAIT(e0)->SET(e1) circular deadlock."""
        cls_s, op_set, _, _ = INSTRUCTIONS["SET_EVENT"]
        _, op_wait, _, _ = INSTRUCTIONS["WAIT_EVENT"]
        _, op_halt, _, _ = INSTRUCTIONS["HALT"]
        prog = [
            MachineInsn("WAIT_EVENT", cls_s, op_wait, (1 << 3) | 0, 1 << 1).encode_u64(),
            MachineInsn("SET_EVENT", cls_s, op_set, 0, 1 << 0).encode_u64(),
            MachineInsn("WAIT_EVENT", cls_s, op_wait, (1 << 3) | 2, 1 << 0).encode_u64(),
            MachineInsn("SET_EVENT", cls_s, op_set, 2, 1 << 1).encode_u64(),
            MachineInsn("HALT", cls_s, op_halt, 1, 0).encode_u64(),
        ]
        res = _run_pv(prog)
        self.assertEqual(res.status, NPU_ERR_TIMEOUT)
        self.assertEqual(res.irq_status, 1 << CSU_IRQ_BITS["WDT_TIMEOUT"])

    def test_neg_09_illegal_g0_csr_and_undefined_csr(self) -> None:
        """TC-NPUSW-NEG-09: CFG_SETI writing Host-only G0 or undefined CSR 0x14."""
        cls_c, op_cfg, _, _ = INSTRUCTIONS["CFG_SETI"]
        cls_s, op_halt, _, _ = INSTRUCTIONS["HALT"]
        for bad_csr in (int(CsrId.CSR_EXT_BASE_0), 0x14, 0x3F):
            res = _run_pv([
                MachineInsn("CFG_SETI", cls_c, op_cfg, bad_csr, imm48=0).encode_u64(),
                MachineInsn("HALT", cls_s, op_halt, 1).encode_u64(),
            ])
            self.assertEqual(res.status, NPU_ERR_HW_FAULT)
            self.assertEqual(res.irq_status, 1 << CSU_IRQ_BITS["ILLEGAL_INSN"])

    def test_neg_10_loop_stack_overflow_duplicate_level(self) -> None:
        """TC-NPUSW-NEG-10: Duplicate active loop level triggers LOOP_STACK_ERR."""
        cls_l, op_lb, _, _ = INSTRUCTIONS["LOOP_BEGIN"]
        _, op_le, _, _ = INSTRUCTIONS["LOOP_END"]
        cls_s, op_halt, _, _ = INSTRUCTIONS["HALT"]
        res = _run_pv([
            MachineInsn("LOOP_BEGIN", cls_l, op_lb, 0, dst=2, src0=4).encode_u64(),
            MachineInsn("LOOP_BEGIN", cls_l, op_lb, 0, dst=2, src0=2).encode_u64(),
            MachineInsn("LOOP_END", cls_l, op_le, 0).encode_u64(),
            MachineInsn("LOOP_END", cls_l, op_le, 0).encode_u64(),
            MachineInsn("HALT", cls_s, op_halt, 1).encode_u64(),
        ])
        self.assertEqual(res.status, NPU_ERR_HW_FAULT)
        self.assertEqual(res.irq_status, 1 << CSU_IRQ_BITS["LOOP_STACK_ERR"])

    def test_neg_11_p2_opcode_and_nonzero_rsvd(self) -> None:
        """TC-NPUSW-NEG-11: P2 instruction TMA_LOAD_IM2COL & non-zero NOP rsvd rejected in Iter-1."""
        cls_im, op_im, _, _ = INSTRUCTIONS["TMA_LOAD_IM2COL"]
        cls_s, op_nop, _, _ = INSTRUCTIONS["NOP"]
        _, op_halt, _, _ = INSTRUCTIONS["HALT"]
        for bad in (
            MachineInsn("TMA_LOAD_IM2COL", cls_im, op_im).encode_u64(),
            MachineInsn("NOP", cls_s, op_nop, src1=1).encode_u64(),
        ):
            res = _run_pv([bad, MachineInsn("HALT", cls_s, op_halt, 1).encode_u64()])
            self.assertEqual(res.status, NPU_ERR_HW_FAULT)
            self.assertEqual(res.irq_status, 1 << CSU_IRQ_BITS["ILLEGAL_INSN"])

    def test_neg_12_malformed_npub_binaries(self) -> None:
        """TC-NPUSW-NEG-12: Bad magic, truncated, unaligned cmd, corrupted header/payload CRC32."""
        valid = pack_npub(MachineProgram("sg0", [MachineInsn("HALT", InsnClass.SYS, 0x3F)]).to_bytes())
        # 1. Bad magic
        b1 = bytearray(valid); b1[0:4] = b"NPXX"
        with self.assertRaises(ValueError):
            unpack_npub(bytes(b1))
        # 2. Truncated < 128B
        with self.assertRaises(ValueError):
            unpack_npub(valid[:64])
        # 3. cmd_bytes not multiple of 8
        with self.assertRaises(ValueError):
            pack_npub(b"\x00" * 7)
        # 4. Header 1-bit flip
        b4 = bytearray(valid); b4[8] ^= 0x01
        with self.assertRaises(ValueError):
            unpack_npub(bytes(b4))
        # 5. Payload 1-bit flip
        b5 = bytearray(valid); b5[-1] ^= 0x01
        with self.assertRaises(ValueError):
            unpack_npub(bytes(b5))
        # 6. Unsupported req_cap_mask (FP16 bit 1 on INT8-only SKU)
        hdr, _, _, _ = unpack_npub(pack_npub(valid[128:136], req_cap_mask=0x2))
        hw_cap = PVModel().query_caps()["cap_mask"]
        self.assertNotEqual(hdr.req_cap_mask & ~hw_cap, 0)

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "pipe_scheduler.py").exists(),
        "Wave 2B gate requires merged sw/compiler/backend/pipe_scheduler.py",
    )
    def test_wave2b_real_compiler_static_gate_catches_negative_injections(self) -> None:
        """Wave 2B: Prove REAL sw/compiler verify_static_gates & assemble_ops reject all blind faults."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.pipe_scheduler import verify_static_gates
        from sw.compiler.ir.npu_isa_v1 import DType, PipeId
        from sw.compiler.isa_spec import CompilerError, IsaSpec
        from sw.kernels.base import (
            KernelOp,
            cfg_seti,
            halt_op,
            loop_begin,
            loop_end,
            mxu_gemm,
            pack_csr_mxu_shape,
            pack_csr_tma_shape,
            pack_csr_tma_stride,
            set_event,
            tma_load_2d_lit,
            wait_event,
        )

        isa = IsaSpec.load_default()
        bad_gate_programs = [
            (
                "E_CG_L1_OOB",
                [
                    cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
                    cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                    tma_load_2d_lit(4, 0x1FF8, 0),
                    halt_op(),
                ],
            ),
            (
                "E_CG_ACC_OOB",
                [
                    cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, DType.INT8)),
                    mxu_gemm(0xC200, 0x0000, 0x0800),
                    halt_op(),
                ],
            ),
            (
                "E_CG_EVT_OVF",
                [set_event(PipeId.TMA_LD, 1 << 0) for _ in range(16)] + [halt_op()],
            ),
            (
                "E_CG_EVT_UNBALANCED",
                [set_event(PipeId.TMA_LD, 1 << 3), halt_op()],
            ),
            (
                "E_CG_EVT_DEADLOCK",
                [
                    wait_event(PipeId.TMA_LD, 1 << 1, consume=1),
                    set_event(PipeId.TMA_LD, 1 << 0),
                    wait_event(PipeId.MXU, 1 << 0, consume=1),
                    set_event(PipeId.MXU, 1 << 1),
                    halt_op(),
                ],
            ),
            (
                "E_CG_HOST_CSR_WRITE",
                [cfg_seti(CsrId.CSR_EXT_BASE_0, 0x1000), halt_op()],
            ),
            (
                "E_CG_LOOP_ERR",
                [
                    loop_begin(0, 2, end_pc_off=3),
                    loop_begin(0, 2, end_pc_off=1),
                    loop_end(0, 0),
                    loop_end(0, 0),
                    halt_op(),
                ],
            ),
        ]
        for expected_code, ops in bad_gate_programs:
            with self.subTest(fault=expected_code):
                with self.assertRaises(CompilerError) as ctx:
                    verify_static_gates(ops, isa, iter1_p1_only=True)
                self.assertEqual(ctx.exception.code, expected_code)

        # Illegal P2 opcode rejected by assemble_ops under iter1_p1_only=True
        with self.assertRaises(CompilerError) as ctx_p2:
            assemble_ops([KernelOp("TMA_LOAD_IM2COL"), halt_op()], isa, iter1_p1_only=True)
        self.assertEqual(ctx_p2.exception.code, "E_CG_OPCODE_DISALLOWED")

        # Non-zero rsvd(0) in NOP rejected by assemble_ops
        with self.assertRaises(CompilerError) as ctx_rsvd:
            assemble_ops([KernelOp("NOP", src1=1), halt_op()], isa, iter1_p1_only=True)
        self.assertEqual(ctx_rsvd.exception.code, "E_CG_RSVD_NONZERO")


if __name__ == "__main__":
    unittest.main()
