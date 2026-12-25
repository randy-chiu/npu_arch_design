#!/usr/bin/env python3
# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §1.2, §2.3, §4.1, §4.2.2, §4.2.3, §4.3
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/npub_format.py
"""4.3 Compiler QA: Full Negative-Injection Static Gate Matrix (12 IR/PV + 23/23 CompilerError Codes)."""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
import struct
import sys
import tempfile
import unittest
import zlib
from typing import Callable, Dict, List, Set, Tuple
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.graph_ir import GraphIR, OpNode, Subgraph, TensorDesc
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


def discover_compiler_error_codes() -> Set[str]:
    """Scan production sw/compiler/**/*.py (excluding test_*.py) for all CompilerError codes."""
    codes: Set[str] = set()
    compiler_dir = REPO_ROOT / "sw" / "compiler"
    for p in sorted(compiler_dir.rglob("*.py")):
        if p.name.startswith("test_"):
            continue
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r'CompilerError\(\s*"(E_[A-Z0-9_]+)"', text):
            codes.add(m.group(1))
    return codes


def build_all_23_compiler_error_triggers() -> Dict[str, Callable[[], None]]:
    """Independent negative trigger registry covering 100% (23/23) of sw/compiler CompilerError codes."""
    from sw.compiler.backend.codegen import assemble_ops, compile_onnx_to_npub
    from sw.compiler.backend.l1_allocator import L1ArenaAllocator, allocate_ddr_arena
    from sw.compiler.backend.pipe_scheduler import verify_static_gates
    from sw.compiler.backend.tiler import plan_tiling
    from sw.compiler.frontend.onnx_importer import import_onnx
    from sw.compiler.frontend.onnx_proto import (
        OnnxGraph,
        OnnxModel,
        OnnxNode,
        OnnxTensor,
        OnnxValueInfo,
        build_mlp_2layer_onnx,
        decode_onnx_bytes,
        encode_onnx_model,
    )
    from sw.compiler.frontend.partitioner import CapabilityTable, partition_graph_acyclic
    from sw.compiler.ir.npu_isa_v1 import DType, PipeId
    from sw.compiler.isa_spec import IsaSpec
    from sw.compiler.midend.quantizer import derive_fixed_point_scale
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

    def _valid_tiny_onnx() -> bytes:
        return build_mlp_2layer_onnx(
            16, 16, 16, 16,
            [0.05] * 256, [0.01] * 16,
            [0.05] * 256, [0.01] * 16,
            residual=False,
        )

    def _trig_e_cg_acc_oob() -> None:
        verify_static_gates(
            [
                cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, DType.INT8)),
                mxu_gemm(0xC200, 0x0000, 0x0800),
                halt_op(),
            ],
            isa,
            iter1_p1_only=True,
        )

    def _trig_e_cg_data_race() -> None:
        # TMA_LD writes L1[0x0000..0x0010), MXU immediately reads L1[0x0000..0x0010) with NO sync event!
        verify_static_gates(
            [
                cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
                cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                tma_load_2d_lit(4, 0x0000, 0),
                cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, DType.INT8)),
                mxu_gemm(0xC000, 0x0000, 0x0800),
                halt_op(),
            ],
            isa,
            iter1_p1_only=True,
        )

    def _trig_e_cg_evt_deadlock() -> None:
        verify_static_gates(
            [
                wait_event(PipeId.TMA_LD, 1 << 1, consume=1),
                set_event(PipeId.TMA_LD, 1 << 0),
                wait_event(PipeId.MXU, 1 << 0, consume=1),
                set_event(PipeId.MXU, 1 << 1),
                halt_op(),
            ],
            isa,
            iter1_p1_only=True,
        )

    def _trig_e_cg_evt_ovf() -> None:
        verify_static_gates(
            [set_event(PipeId.TMA_LD, 1 << 0) for _ in range(16)] + [halt_op()],
            isa,
            iter1_p1_only=True,
        )

    def _trig_e_cg_evt_unbalanced() -> None:
        verify_static_gates([set_event(PipeId.TMA_LD, 1 << 3), halt_op()], isa, iter1_p1_only=True)

    def _trig_e_cg_host_csr_write() -> None:
        verify_static_gates([cfg_seti(CsrId.CSR_EXT_BASE_0, 0x1000), halt_op()], isa, iter1_p1_only=True)

    def _trig_e_cg_l1_oob() -> None:
        verify_static_gates(
            [
                cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
                cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                tma_load_2d_lit(4, 0x1FF8, 0),
                halt_op(),
            ],
            isa,
            iter1_p1_only=True,
        )

    def _trig_e_cg_loop_err() -> None:
        verify_static_gates(
            [
                loop_begin(0, 2, end_pc_off=3),
                loop_begin(0, 2, end_pc_off=1),
                loop_end(0, 0),
                loop_end(0, 0),
                halt_op(),
            ],
            isa,
            iter1_p1_only=True,
        )

    def _trig_e_cg_missing_halt() -> None:
        verify_static_gates([KernelOp("NOP")], isa, iter1_p1_only=True)

    def _trig_e_cg_opcode_disallowed() -> None:
        assemble_ops([KernelOp("TMA_LOAD_IM2COL"), halt_op()], isa, iter1_p1_only=True)

    def _trig_e_cg_rsvd_nonzero() -> None:
        assemble_ops([KernelOp("NOP", src1=1), halt_op()], isa, iter1_p1_only=True)

    def _trig_e_cg_sreg_ro() -> None:
        # MOVI writing read-only scalar slot 0xF000 (SREG_0..3 are RO!)
        verify_static_gates(
            [KernelOp("MOVI", flags={}, dst=0xF000, src0=0, src1=1), halt_op()],
            isa,
            iter1_p1_only=True,
        )

    def _trig_e_cg_ssot_drift() -> None:
        import sw.compiler.isa_spec as isa_mod

        saved = IsaSpec._default_instance
        try:
            IsaSpec._default_instance = None
            with mock.patch.object(isa_mod, "ISA_SHA256", "0" * 64):
                IsaSpec.load_default()
        finally:
            IsaSpec._default_instance = saved

    def _trig_e_fe_cycle_graph() -> None:
        tensors = {
            "a": TensorDesc("a", (16, 16), "FP32"),
            "b": TensorDesc("b", (16, 16), "FP32"),
        }
        cyc = GraphIR(
            "cyclic_model",
            tensors,
            [
                Subgraph(
                    "sg0",
                    "NPU",
                    ["a"],
                    ["b"],
                    [
                        OpNode("r1", "Relu", ("b",), ("a",)),
                        OpNode("r2", "Relu", ("a",), ("b",)),
                    ],
                )
            ],
        )
        partition_graph_acyclic(cyc, CapabilityTable(isa))

    def _trig_e_fe_dynamic_shape() -> None:
        m = OnnxModel(
            ir_version=8,
            opset_version=13,
            graph=OnnxGraph(
                name="dyn_shape",
                inputs=[OnnxValueInfo("X", 1, [0, 16])],  # dim 0 -> dynamic/non-positive
                outputs=[OnnxValueInfo("Y", 1, [0, 16])],
                nodes=[OnnxNode(op_type="Relu", name="r0", inputs=["X"], outputs=["Y"])],
                initializers=[],
            ),
        )
        import_onnx(encode_onnx_model(m))

    def _trig_e_fe_proto_corrupt() -> None:
        decode_onnx_bytes(b"\x80\x80\x80")  # truncated protobuf varint

    def _trig_e_fe_unsupported_op() -> None:
        m = OnnxModel(
            ir_version=8,
            opset_version=13,
            graph=OnnxGraph(
                name="unsupp_softmax",
                inputs=[OnnxValueInfo("X", 1, [16, 16])],
                outputs=[OnnxValueInfo("Y", 1, [16, 16])],
                nodes=[OnnxNode(op_type="Softmax", name="sm0", inputs=["X"], outputs=["Y"])],
                initializers=[],
            ),
        )
        compile_onnx_to_npub(encode_onnx_model(m), [{"X": [0.1] * 256}])

    def _trig_e_mid_calib_empty() -> None:
        compile_onnx_to_npub(_valid_tiny_onnx(), calib_inputs=[])

    def _trig_e_mid_quant_overflow() -> None:
        derive_fixed_point_scale(70000.0)

    def _trig_e_sch_io_unsupported() -> None:
        tensors = {
            "x0": TensorDesc("x0", (16, 16), "INT8"),
            "x1": TensorDesc("x1", (16, 16), "INT8"),
            "x2": TensorDesc("x2", (16, 16), "INT8"),
            "y": TensorDesc("y", (16, 16), "INT8"),
        }
        sg = Subgraph(
            "sg0",
            "NPU",
            ["x0", "x1", "x2"],  # >2 user inputs disallowed in Iter-1
            ["y"],
            [OpNode("r0", "Relu", ("x0",), ("y",))],
        )
        allocate_ddr_arena(sg, tensors, [])

    def _trig_e_sch_l1_oom() -> None:
        L1ArenaAllocator(l1_kb=256).alloc_slice(4096, preferred_bg=0, is_ping_pong=True)

    def _trig_e_sch_pp_xor_align() -> None:
        # Fault-inject misaligned base into defensive pp_xor carry-bit check in L1ArenaAllocator
        import sw.compiler.backend.l1_allocator as l1_mod

        alloc = L1ArenaAllocator(l1_kb=256)
        with mock.patch.object(l1_mod, "_align_up", return_value=0x10):
            alloc.alloc_slice(16, preferred_bg=0, is_ping_pong=True)

    def _trig_e_sch_unknown_sku() -> None:
        isa.get_sku("NONEXISTENT_SKU_99T")

    return {
        "E_CG_ACC_OOB": _trig_e_cg_acc_oob,
        "E_CG_DATA_RACE": _trig_e_cg_data_race,
        "E_CG_EVT_DEADLOCK": _trig_e_cg_evt_deadlock,
        "E_CG_EVT_OVF": _trig_e_cg_evt_ovf,
        "E_CG_EVT_UNBALANCED": _trig_e_cg_evt_unbalanced,
        "E_CG_HOST_CSR_WRITE": _trig_e_cg_host_csr_write,
        "E_CG_L1_OOB": _trig_e_cg_l1_oob,
        "E_CG_LOOP_ERR": _trig_e_cg_loop_err,
        "E_CG_MISSING_HALT": _trig_e_cg_missing_halt,
        "E_CG_OPCODE_DISALLOWED": _trig_e_cg_opcode_disallowed,
        "E_CG_RSVD_NONZERO": _trig_e_cg_rsvd_nonzero,
        "E_CG_SREG_RO": _trig_e_cg_sreg_ro,
        "E_CG_SSOT_DRIFT": _trig_e_cg_ssot_drift,
        "E_FE_CYCLE_GRAPH": _trig_e_fe_cycle_graph,
        "E_FE_DYNAMIC_SHAPE": _trig_e_fe_dynamic_shape,
        "E_FE_PROTO_CORRUPT": _trig_e_fe_proto_corrupt,
        "E_FE_UNSUPPORTED_OP": _trig_e_fe_unsupported_op,
        "E_MID_CALIB_EMPTY": _trig_e_mid_calib_empty,
        "E_MID_QUANT_OVERFLOW": _trig_e_mid_quant_overflow,
        "E_SCH_IO_UNSUPPORTED": _trig_e_sch_io_unsupported,
        "E_SCH_L1_OOM": _trig_e_sch_l1_oom,
        "E_SCH_PP_XOR_ALIGN": _trig_e_sch_pp_xor_align,
        "E_SCH_UNKNOWN_SKU": _trig_e_sch_unknown_sku,
    }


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
        b1 = bytearray(valid); b1[0:4] = b"NPXX"
        with self.assertRaises(ValueError):
            unpack_npub(bytes(b1))
        with self.assertRaises(ValueError):
            unpack_npub(valid[:64])
        with self.assertRaises(ValueError):
            pack_npub(b"\x00" * 7)
        b4 = bytearray(valid); b4[8] ^= 0x01
        with self.assertRaises(ValueError):
            unpack_npub(bytes(b4))
        b5 = bytearray(valid); b5[-1] ^= 0x01
        with self.assertRaises(ValueError):
            unpack_npub(bytes(b5))
        hdr, _, _, _ = unpack_npub(pack_npub(valid[128:136], req_cap_mask=0x2))
        hw_cap = PVModel().query_caps()["cap_mask"]
        self.assertNotEqual(hdr.req_cap_mask & ~hw_cap, 0)

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "pipe_scheduler.py").exists(),
        "Wave 2B gate requires merged sw/compiler/backend/pipe_scheduler.py",
    )
    def test_all_23_compiler_error_codes_hit_and_100pct_scorecard(self) -> None:
        """4.3 Full Negative Matrix: 100% (23/23) of sw/compiler CompilerError codes independently triggered & verified."""
        from sw.compiler.isa_spec import CompilerError

        live_codes = discover_compiler_error_codes()
        triggers = build_all_23_compiler_error_triggers()

        missing = live_codes - set(triggers.keys())
        self.assertEqual(
            missing,
            set(),
            msg=f"Uncovered CompilerError codes in sw/compiler/: {sorted(missing)}",
        )

        hit_codes: Set[str] = set()
        for expected_code, fn in sorted(triggers.items()):
            with self.subTest(error_code=expected_code):
                with self.assertRaises(CompilerError) as ctx:
                    fn()
                self.assertEqual(
                    ctx.exception.code,
                    expected_code,
                    msg=f"Expected {expected_code}, got {ctx.exception.code} ({ctx.exception})",
                )
                hit_codes.add(ctx.exception.code)

        self.assertEqual(hit_codes, live_codes)
        self.assertGreaterEqual(len(hit_codes), 23)

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "pipe_scheduler.py").exists(),
        "Wave 2B gate requires merged sw/compiler/backend/pipe_scheduler.py",
    )
    def test_extra_negative_edge_cases_nan_calib_war_race_and_csr_opt_loop_err(self) -> None:
        """4.3 Extra Negative Edges: NaN calibration, 5-level loop overflow, CSR optimizer mismatch, 2-output IO."""
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.backend.csr_optimizer import optimize_csrs
        from sw.compiler.backend.l1_allocator import allocate_ddr_arena
        from sw.compiler.backend.pipe_scheduler import verify_static_gates
        from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx
        from sw.compiler.isa_spec import CompilerError, IsaSpec
        from sw.kernels.base import halt_op, loop_begin, loop_end

        isa = IsaSpec.load_default()
        tiny_onnx = build_mlp_2layer_onnx(
            16, 16, 16, 16, [0.05] * 256, [0.0] * 16, [0.05] * 256, [0.0] * 16, residual=False
        )

        # 1. NaN in calibration data -> E_MID_QUANT_OVERFLOW
        with self.assertRaises(CompilerError) as c_nan:
            compile_onnx_to_npub(tiny_onnx, [{"X": [float("nan")] * 256}])
        self.assertEqual(c_nan.exception.code, "E_MID_QUANT_OVERFLOW")

        # 2. Wrong calibration tensor length -> E_MID_CALIB_EMPTY
        with self.assertRaises(CompilerError) as c_len:
            compile_onnx_to_npub(tiny_onnx, [{"X": [0.1] * 10}])
        self.assertEqual(c_len.exception.code, "E_MID_CALIB_EMPTY")

        # 3. 5-level hardware loop nesting (exceeds HW_LOOP_LEVELS=4) -> E_CG_LOOP_ERR
        five_lvl = [
            loop_begin(0, 2, end_pc_off=9),
            loop_begin(1, 2, end_pc_off=7),
            loop_begin(2, 2, end_pc_off=5),
            loop_begin(3, 2, end_pc_off=3),
            loop_begin(0, 2, end_pc_off=1),
            loop_end(0, 0),
            loop_end(3, 0),
            loop_end(2, 0),
            loop_end(1, 0),
            loop_end(0, 0),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c_loop5:
            verify_static_gates(five_lvl, isa, iter1_p1_only=True)
        self.assertEqual(c_loop5.exception.code, "E_CG_LOOP_ERR")

        # 4. Unclosed LOOP_BEGIN in csr_optimizer -> E_CG_LOOP_ERR
        with self.assertRaises(CompilerError) as c_unclosed:
            optimize_csrs([loop_begin(0, 2, end_pc_off=1), halt_op()], isa)
        self.assertEqual(c_unclosed.exception.code, "E_CG_LOOP_ERR")

        # 5. Subgraph with 2 user outputs -> E_SCH_IO_UNSUPPORTED
        tensors = {
            "x": TensorDesc("x", (16, 16), "INT8"),
            "y0": TensorDesc("y0", (16, 16), "INT8"),
            "y1": TensorDesc("y1", (16, 16), "INT8"),
        }
        sg_2out = Subgraph("sg0", "NPU", ["x"], ["y0", "y1"], [OpNode("r0", "Relu", ("x",), ("y0",))])
        with self.assertRaises(CompilerError) as c_2out:
            allocate_ddr_arena(sg_2out, tensors, [])
        self.assertEqual(c_2out.exception.code, "E_SCH_IO_UNSUPPORTED")

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "pipe_scheduler.py").exists(),
        "Requires sw/compiler/backend/pipe_scheduler.py",
    )
    def test_tc_cmp_eco_01_full_16slot_evt_coloring_cond_b_and_virtual_local_evt(self) -> None:
        """TC-CMP-ECO-01: SW-ECO-01 full 16-slot interference coloring (EVT 15 unlocked),
        heterogeneous concurrent edges disjoint slots, Condition B negative tests,
        and 3.1 kernel virtual local_evt verification."""
        from sw.compiler.backend.pipe_scheduler import color_event_edges
        from sw.compiler.ir.npu_isa_v1 import PipeId
        from sw.kernels.registry import emit_kernel_segment

        # 1) Overlapping heterogeneous edges (MXU->PPU vs TMA_LD->VEC) AND statically disjoint lines
        #    without static prec_hb isolation MUST be assigned strictly distinct physical slots.
        edges_het_overlap = [
            ("e_mxu_ppu", int(PipeId.MXU), int(PipeId.PPU), 0, 10, 1, None),
            ("e_ld_vec", int(PipeId.TMA_LD), int(PipeId.VEC), 2, 8, 1, None),
        ]
        c_overlap = color_event_edges(edges_het_overlap)
        self.assertNotEqual(c_overlap["e_mxu_ppu"], c_overlap["e_ld_vec"])

        # Statically non-overlapping positions [0..3] vs [5..8] across unrelated pipes (no prec_hb path)
        edges_het_no_hb = [
            ("e3_mxu_ppu", int(PipeId.MXU), int(PipeId.PPU), 0, 3, 1, None),
            ("e5_ld_vec", int(PipeId.TMA_LD), int(PipeId.VEC), 5, 8, 1, None),
        ]
        c_no_hb = color_event_edges(edges_het_no_hb)
        self.assertNotEqual(c_no_hb["e3_mxu_ppu"], c_no_hb["e5_ld_vec"])

        # 2) 16 pairwise interfering heterogeneous edges unlock all 16 physical slots including EVT 15!
        all_pairs = [(sp, dp) for sp in range(5) for dp in range(5) if sp != dp]
        edges16 = [(f"h{i}", all_pairs[i][0], all_pairs[i][1], i, 32 - i, 1, None) for i in range(16)]
        c16 = color_event_edges(edges16)
        self.assertEqual(sorted(c16.values()), list(range(16)))
        self.assertIn(15, c16.values(), msg="EVT 15 must be unlocked under SW-ECO-01")

        # 3) Condition B negative tests (3.2c §3.2.3): same ordered pipe pair MUST NOT share a slot when:
        #    (a) combined max in-flight weight exceeds 4-bit counter limit 15 (e.g. 8 + 8 = 16 > 15)
        edges_cb_ovf = [
            ("a", int(PipeId.TMA_LD), int(PipeId.MXU), 0, 10, 8, None),
            ("b", int(PipeId.TMA_LD), int(PipeId.MXU), 1, 11, 8, None),
        ]
        c_cb_ovf = color_event_edges(edges_cb_ovf)
        self.assertNotEqual(c_cb_ovf["a"], c_cb_ovf["b"])

        #    (b) reversed crossing enqueue/dequeue order (set_a < set_b and wait_b < wait_a)
        edges_cb_cross = [
            ("a", int(PipeId.TMA_LD), int(PipeId.MXU), 0, 12, 1, None),
            ("b", int(PipeId.TMA_LD), int(PipeId.MXU), 2, 8, 1, None),
        ]
        c_cb_cross = color_event_edges(edges_cb_cross)
        self.assertNotEqual(c_cb_cross["a"], c_cb_cross["b"])

        # 4) Verify 3.1 kernels emit symbolic tile-local KernelSegments (intra_event_count == len(used_events),
        #    seg.validate() passes, and colliding tile-local event IDs across heterogeneous tiles are dynamically
        #    recolored to strictly disjoint physical EVT slots by schedule_tiles).
        from sw.compiler.backend.pipe_scheduler import schedule_tiles
        from sw.compiler.ir.op_contract import KernelSegment
        from sw.kernels.base import set_event, wait_event

        gemm_tile = TileSpec(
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
                "b": L1Slice(0x0800, 16, bank_group=1),
                "out": L1Slice(0x1000, 16, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "b": 0, "out": 5},
        )
        vec_tile = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=16,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 16, bank_group=0), "out": L1Slice(0x1000, 16, bank_group=2)},
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
        )
        for t_spec in (gemm_tile, vec_tile):
            seg = emit_kernel_segment(t_spec)
            seg.validate()
            self.assertGreater(seg.intra_event_count, 0)
            self.assertEqual(len(seg.used_events), seg.intra_event_count)
            self.assertNotIn(15, seg.used_events, msg="3.1 local segment should not hardcode EVT 15")

        # Two heterogeneous tiles both emitting identical virtual local_evt bit 0 -> dynamically recolored disjoint
        s0 = KernelSegment(
            ops=[set_event(PipeId.MXU, 1 << 0), wait_event(PipeId.PPU, 1 << 0, consume=1)],
            anchors=[],
            intra_event_count=1,
        )
        s1 = KernelSegment(
            ops=[set_event(PipeId.TMA_LD, 1 << 0), wait_event(PipeId.VEC, 1 << 0, consume=1)],
            anchors=[],
            intra_event_count=1,
        )
        vec_tile_2 = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=16,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0010, 16, bank_group=0), "out": L1Slice(0x1010, 16, bank_group=2)},
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
        )
        recolored = schedule_tiles([s0, s1], [vec_tile, vec_tile_2], append_halt=True)
        set_masks = [op.dst for op in recolored if op.mnemonic == "SET_EVENT"]
        self.assertEqual(len(set_masks), 2)
        self.assertNotEqual(set_masks[0], set_masks[1], msg="Virtual local_evt 0 must be recolored to disjoint slots")

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "pipe_scheduler.py").exists(),
        "Requires sw/compiler/backend/pipe_scheduler.py",
    )
    def test_tc_cmp_eco_02_17edge_chi_gt_16_star_barrier_backtrack_vc5(self) -> None:
        """TC-CMP-ECO-02: 17 pairwise interfering heterogeneous edges (chi(G) > 16) trigger loop_depth==0
        star-barrier fallback, verified by independent VC[5] vector-clock replay, static gate, and PVModel."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.pipe_scheduler import color_event_edges, schedule_tiles
        from sw.compiler.backend.static_gate import verify_static_gates
        from sw.compiler.ir.op_contract import KernelSegment
        from sw.compiler.isa_spec import CompilerError, IsaSpec
        from sw.kernels.base import loop_begin, loop_end, set_event, wait_event
        from verif.pv_model.npu_pv_model import NPU_OK

        isa = IsaSpec.load_default()
        all_pairs = [(sp, dp) for sp in range(5) for dp in range(5) if sp != dp]
        self.assertEqual(len(all_pairs), 20)

        # Confirm raw 17-edge clique exceeds 16 colors directly in color_event_edges
        edges17 = [(f"e{i}", all_pairs[i][0], all_pairs[i][1], i, 34 - i, 1, None) for i in range(17)]
        with self.assertRaises(CompilerError) as ctx_ovf:
            color_event_edges(edges17)
        self.assertEqual(ctx_ovf.exception.code, "E_CG_EVT_OVF")

        # Build 2 tiles with 9 + 8 = 17 pairwise disjoint ordered pipe pairs (tile 0 wrapped in a hardware loop)
        p_t0 = all_pairs[:9]
        p_t1 = all_pairs[9:17]
        self.assertTrue(set(p_t0).isdisjoint(set(p_t1)))

        def _make_seg(pairs: List[Tuple[int, int]], wrap_loop: bool = False) -> KernelSegment:
            body = [set_event(sp, 1 << i) for i, (sp, _dp) in enumerate(pairs)]
            body += [wait_event(dp, 1 << i, consume=1) for i, (_sp, dp) in enumerate(pairs)]
            if wrap_loop:
                ops = [loop_begin(0, 1, end_pc_off=len(body) + 1)] + body + [loop_end(0, 0)]
            else:
                ops = body
            return KernelSegment(ops=ops, anchors=[], intra_event_count=len(pairs))

        t0 = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=16,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 16, bank_group=0), "out": L1Slice(0x1000, 16, bank_group=2)},
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
        )
        t1 = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=16,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0010, 16, bank_group=0), "out": L1Slice(0x1010, 16, bank_group=2)},
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
        )
        spliced = schedule_tiles([_make_seg(p_t0, wrap_loop=True), _make_seg(p_t1, wrap_loop=False)], [t0, t1], append_halt=True)
        # Star barrier injects 16 sync ops at loop_depth == 0 between tile 0 and tile 1
        raw_len = (len(p_t0) * 2 + 2) + (len(p_t1) * 2) + 1
        self.assertGreater(len(spliced), raw_len, msg="Expected chi(G)>16 star barrier insertion")

        # Independent zero-shared loop-depth + 5-pipe VC[5] replay verifier
        depth = 0
        vc = [[0] * 5 for _ in range(5)]
        queues: Dict[int, List[List[int]]] = {s: [] for s in range(16)}
        peak: Dict[int, int] = {s: 0 for s in range(16)}
        barrier_ops_seen = 0
        for op in spliced:
            if op.mnemonic == "LOOP_BEGIN":
                depth += 1
            elif op.mnemonic == "LOOP_END":
                depth -= 1
                self.assertGreaterEqual(depth, 0)
            elif op.mnemonic == "SET_EVENT":
                if "Barrier" in op.comment:
                    self.assertEqual(depth, 0, msg=f"Barrier SET_EVENT emitted inside loop (depth={depth})")
                    barrier_ops_seen += 1
                sp = int(op.flags["src_pipe_id"])
                vc[sp][sp] += 1
                for slot in range(16):
                    if (op.dst >> slot) & 1:
                        queues[slot].append(list(vc[sp]))
                        peak[slot] = max(peak[slot], len(queues[slot]))
                        self.assertLessEqual(len(queues[slot]), 15, msg=f"EVT[{slot}] overflow > 15")
            elif op.mnemonic == "WAIT_EVENT":
                if "Barrier" in op.comment:
                    self.assertEqual(depth, 0, msg=f"Barrier WAIT_EVENT emitted inside loop (depth={depth})")
                    barrier_ops_seen += 1
                dp = int(op.flags["dst_pipe_id"])
                for slot in range(16):
                    if (op.dst >> slot) & 1:
                        self.assertTrue(queues[slot], msg=f"Independent VC[5] detected deadlock/underflow on EVT[{slot}]")
                        tok = queues[slot].pop(0)
                        for p in range(5):
                            vc[dp][p] = max(vc[dp][p], tok[p])
        self.assertGreaterEqual(barrier_ops_seen, 8)
        self.assertTrue(all(len(q) == 0 for q in queues.values()), msg="Unbalanced event tokens at HALT")

        # Cross-verify via compiler static gate AND live PVModel execution (0 deadlock, NPU_OK)
        rep = verify_static_gates(spliced, isa, iter1_p1_only=True)
        self.assertTrue(rep.passed)
        self.assertTrue(all(v <= 15 for v in rep.max_in_flight_events.values()))
        self.assertTrue(all(v == 0 for v in rep.final_events.values()))
        prog = assemble_ops(spliced, isa, iter1_p1_only=True)
        pv_res = _run_pv([ins.encode_u64() for ins in prog.insns])
        self.assertEqual(pv_res.status, NPU_OK, msg=f"PVModel failed on 17-edge star-barrier stream: {pv_res}")

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "static_gate.py").exists(),
        "Requires sw/compiler/backend/static_gate.py",
    )
    def test_tc_cmp_eco_03_pp_xor_internal_flip_reject_and_180deg_out_of_phase_allow(self) -> None:
        """TC-CMP-ECO-03: SW-ECO-02 internal bit-flip counterexamples (0,5,b=4,pp=2) and (2,3,b=4,pp=4)
        rejected across TileSpec/L1ArenaAllocator/static_gate, while 180-deg out-of-phase consumer passes."""
        import sw.compiler.backend.l1_allocator as l1_mod
        from sw.compiler.backend.l1_allocator import L1ArenaAllocator
        from sw.compiler.backend.static_gate import verify_static_gates
        from sw.compiler.ir.npu_isa_v1 import DType, PipeId
        from sw.compiler.isa_spec import CompilerError, IsaSpec
        from sw.kernels.base import (
            agu_alias,
            agu_init_l1,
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

        # 1) Both internal-flip counterexamples MUST fail in TileSpec.validate() (ValueError),
        #    L1ArenaAllocator (E_SCH_PP_XOR_ALIGN), AND verify_static_gates (E_CG_L1_OOB)
        for a, length, pp_xor in ((0, 5, 2), (2, 3, 4)):
            b = a + length - 1
            self.assertGreaterEqual(a ^ b, pp_xor & -pp_xor)
            with self.subTest(counterexample=(a, length, b, pp_xor)):
                with self.assertRaises(ValueError):
                    _make_tile(l1_bufs={"a": L1Slice(a, length, pp_xor=pp_xor)}).validate()

                bad_ops = [
                    cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(length, 32, 0)),
                    cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                    agu_init_l1(0, a, pp_xor=pp_xor),
                    tma_load_2d_lit(4, agu_alias(0), 0),
                    halt_op(),
                ]
                with self.assertRaises(CompilerError) as ctx_cg:
                    verify_static_gates(bad_ops, isa, iter1_p1_only=True)
                self.assertEqual(ctx_cg.exception.code, "E_CG_L1_OOB")

        # Fault-inject internal flip into L1ArenaAllocator defensive check -> E_SCH_PP_XOR_ALIGN
        alloc = L1ArenaAllocator(l1_kb=256)
        with mock.patch.object(l1_mod, "_align_up", return_value=2):
            with self.assertRaises(CompilerError) as ctx_sch:
                alloc.alloc_slice(3, preferred_bg=0, is_ping_pong=True)
        self.assertEqual(ctx_sch.exception.code, "E_SCH_PP_XOR_ALIGN")

        # 2) Allocation-layer canonical order rejects base > (base ^ pp_xor), while instruction-layer
        #    180-deg out-of-phase consumer AGU_INIT(init_l1 = base ^ pp_xor) is legally allowed!
        with self.assertRaises(ValueError):
            _make_tile(l1_bufs={"a": L1Slice(0x0010, 16, pp_xor=0x0010)}).validate()

        for label, prod_base, pp_xor in (
            ("intra_bg_single_bit", 0x0000, 0x0010),
            ("cross_bg_two_bit_bg1_bg2", 0x0810, 0x1800),
        ):
            cons_init_180 = prod_base ^ pp_xor
            self.assertGreater(cons_init_180, prod_base)
            # Choose disjoint weight B base outside prod_base / cons_init_180
            wgt_base = 0x1800 if label.startswith("cross_bg") else 0x0800
            with self.subTest(out_of_phase_case=label):
                ops_180 = [
                    cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
                    cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                    cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, DType.INT8)),
                    agu_init_l1(0, prod_base, pp_xor=pp_xor, pp_lvl_mask=1),
                    agu_init_l1(1, cons_init_180, pp_xor=pp_xor, pp_lvl_mask=1),
                    tma_load_2d_lit(4, cons_init_180, 0),
                    set_event(PipeId.TMA_LD, 1 << 0),
                    loop_begin(0, 2, end_pc_off=7),
                    wait_event(PipeId.MXU, 1 << 0, consume=1),
                    mxu_gemm(0xC000, agu_alias(1), wgt_base),
                    tma_load_2d_lit(4, agu_alias(0), 0),
                    set_event(PipeId.TMA_LD, 1 << 0),
                    set_event(PipeId.MXU, 1 << 1),
                    wait_event(PipeId.TMA_LD, 1 << 1, consume=1),
                    loop_end(0, 0),
                    wait_event(PipeId.MXU, 1 << 0, consume=1),
                    halt_op(),
                ]
                rep = verify_static_gates(ops_180, isa, iter1_p1_only=True)
                self.assertTrue(rep.passed)

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "codegen.py").exists(),
        "Requires sw/compiler/backend/codegen.py",
    )
    def test_tc_cmp_eco_06_ext_io_min_bytes_independent_span_tamper_and_npuc_inspect(self) -> None:
        """TC-CMP-ECO-06: Independent Phase-2 external DMA span re-derivation matches .npub 0x58-0x6F
        ext_io_min_bytes[3] byte-for-byte; tamper on 0x58-0x6F, dirty 0x70-0x7F, shrunk fence caught;
        legacy [0,0,0] backward compat and npuc inspect verified."""
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.cli import main as cli_main
        from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx
        from sw.compiler.ir.npub_format import _HDR_FMT
        from verif.pv_model.isa_decode import decode_u64
        from verif.pv_model.state import PvConfig

        def _independent_derive_ext_io_min_bytes(cmd_bytes: bytes) -> Tuple[int, int, int]:
            """Zero-shared independent Phase-2 external DMA trace span calculator using 4.1 PV decoder."""
            cfg = PvConfig(iter1_p1_profile=True)
            insns = [
                decode_u64(int.from_bytes(cmd_bytes[i : i + 8], "little"), cfg, pc=i // 8)
                for i in range(0, len(cmd_bytes), 8)
            ]
            csrs: Dict[int, int] = {}
            agu_val: Dict[int, int] = {i: 0 for i in range(8)}
            agu_init_v: Dict[int, int] = {i: 0 for i in range(8)}
            agu_step_v: Dict[Tuple[int, int], int] = {}
            agu_reset_lvl: Dict[int, int] = {}
            loop_stack: List[Tuple[int, int, int]] = []  # (lvl, rem, body_start_pc)
            max_end: Dict[int, int] = {4: 0, 5: 0, 7: 0}

            pc = 0
            steps = 0
            while pc < len(insns) and steps < 500000:
                steps += 1
                ins = insns[pc]
                m = ins.mnemonic
                if m == "CFG_SETI":
                    csrs[ins.flags] = ins.imm48
                elif m == "AGU_INIT":
                    slot = ins.flags & 0x7
                    is_ext = (ins.flags >> 3) & 1
                    reset_en = (ins.flags >> 4) & 1
                    if is_ext:
                        val = (ins.src0 << 16) | ins.dst
                        agu_val[slot] = val
                        agu_init_v[slot] = val
                        if reset_en:
                            agu_reset_lvl[slot] = (ins.src1 >> 4) & 0x3
                elif m == "AGU_STEP":
                    slot = ins.flags & 0x7
                    lvl = (ins.flags >> 3) & 0x3
                    step32 = (ins.src0 << 16) | ins.dst
                    if step32 >= (1 << 31):
                        step32 -= 1 << 32
                    agu_step_v[(slot, lvl)] = step32
                elif m == "LOOP_BEGIN":
                    lvl = ins.flags & 0x3
                    cnt = ins.dst
                    if cnt == 0:
                        pc += ins.src0 + 1
                        continue
                    loop_stack.append((lvl, cnt, pc + 1))
                elif m == "LOOP_END":
                    lvl = ins.flags & 0x3
                    st_lvl, rem, body_pc = loop_stack.pop()
                    assert st_lvl == lvl
                    if rem > 1:
                        for s in range(8):
                            agu_val[s] += agu_step_v.get((s, lvl), 0)
                        loop_stack.append((lvl, rem - 1, body_pc))
                        pc = body_pc
                        continue
                    else:
                        for s, rlvl in agu_reset_lvl.items():
                            if rlvl == lvl:
                                agu_val[s] = agu_init_v[s]
                elif m == "TMA_LOAD_2D":
                    ext_id = ins.flags & 0x7
                    if ext_id in max_end:
                        use_agu = (ins.flags >> 3) & 1
                        off = agu_val[ins.src0 - 0xEF00] if use_agu else ((ins.src1 << 16) | ins.src0)
                        shp = csrs.get(int(CsrId.CSR_TMA_LD_SHAPE), 0)
                        strd = csrs.get(int(CsrId.CSR_TMA_LD_STRIDE), 0)
                        rows = (shp >> 32) & 0xFFFF
                        rbytes = (shp >> 16) & 0xFFFF
                        ext_stride = (strd >> 16) & 0xFFFF_FFFF
                        if rows > 0 and rbytes > 0:
                            end_b = off + (rows - 1) * ext_stride + rbytes
                            if end_b > max_end[ext_id]:
                                max_end[ext_id] = end_b
                elif m == "TMA_STORE_2D":
                    ext_id = ins.flags & 0x7
                    if ext_id in max_end:
                        use_agu = (ins.flags >> 3) & 1
                        off = agu_val[ins.dst - 0xEF00] if use_agu else ((ins.src0 << 16) | ins.dst)
                        shp = csrs.get(int(CsrId.CSR_TMA_ST_SHAPE), 0)
                        strd = csrs.get(int(CsrId.CSR_TMA_ST_STRIDE), 0)
                        rows = (shp >> 32) & 0xFFFF
                        rbytes = (shp >> 16) & 0xFFFF
                        ext_stride = (strd >> 16) & 0xFFFF_FFFF
                        if rows > 0 and rbytes > 0:
                            end_b = off + (rows - 1) * ext_stride + rbytes
                            if end_b > max_end[ext_id]:
                                max_end[ext_id] = end_b
                elif m == "HALT":
                    break
                pc += 1
            return (max_end[4], max_end[5], max_end[7])

        # 1) Verify independent span == header ext_io_min_bytes[3] across aligned, tail (481 B), and multi-tile
        cases = [
            ("aligned_16x64x64", 16, 64, 64, 64, True, False, (1024, 1024, 0)),
            ("tail_13x37x45x37_postrelu", 13, 37, 45, 37, True, True, (481, 481, 0)),
            ("multitile_48x64x128x64", 48, 64, 128, 64, False, False, (3072, 3072, 0)),
        ]
        last_blob = b""
        last_expected = (0, 0, 0)
        for label, m, di, dh, do, res_en, post_relu, expected_fence in cases:
            with self.subTest(case=label):
                w1 = [0.05] * (di * dh)
                b1 = [0.01] * dh
                w2 = [0.05] * (dh * do)
                b2 = [0.01] * do
                xf = [0.2] * (m * di)
                onnx_b = build_mlp_2layer_onnx(m, di, dh, do, w1, b1, w2, b2, residual=res_en, post_res_relu=post_relu)
                npub_b, art = compile_onnx_to_npub(onnx_b, [{"X": xf}])
                hdr, cmd_b, _wgt_b, _const_b = unpack_npub(npub_b)
                indep_span = _independent_derive_ext_io_min_bytes(cmd_b)
                self.assertEqual(indep_span, expected_fence)
                self.assertEqual(hdr.ext_io_min_bytes, indep_span)
                self.assertEqual(art.gate_report.ext_io_min_bytes, indep_span)
                self.assertEqual(npub_b[0x70:0x80], b"\x00" * 16)
                last_blob = npub_b
                last_expected = expected_fence

        # 2) Layer-1 tamper: single-bit flip in 0x58-0x6F AND dirty byte in 0x70-0x7F -> 100% rejected
        for byte_off in (0x58, 0x60, 0x68, 0x70, 0x7F):
            tampered = bytearray(last_blob)
            tampered[byte_off] ^= 0x01
            with self.assertRaises(ValueError, msg=f"Failed to reject tamper at offset {byte_off:#x}"):
                unpack_npub(bytes(tampered))

        # 3) Layer-2 shrunk-fence attack (recalculated valid CRC32 with shrunk ext_io_min_bytes[0]):
        #    independent Phase-2 span check catches under-reported fence!
        fields = list(struct.unpack(_HDR_FMT, last_blob[:128]))
        fields[14] = max(0, fields[14] - 1)  # shrink Slot 4 fence by 1 byte
        fields[12] = 0
        fields[12] = zlib.crc32(struct.pack(_HDR_FMT, *fields)) & 0xFFFF_FFFF
        shrunk_blob = struct.pack(_HDR_FMT, *fields) + last_blob[128:]
        shdr, scmd, swgt, sconst = unpack_npub(shrunk_blob)
        indep_check = _independent_derive_ext_io_min_bytes(scmd)
        self.assertLess(shdr.ext_io_min_bytes[0], indep_check[0])

        # 4) Legacy [0,0,0] backward compatibility + npuc inspect --json verification
        legacy_blob = pack_npub(
            scmd,
            wgt_bytes=swgt,
            const_bytes=sconst,
            isa_major=shdr.isa_major,
            isa_minor=shdr.isa_minor,
            req_cap_mask=shdr.req_cap_mask,
            arena_size=shdr.arena_size,
            kv_size=shdr.kv_size,
            ext_io_min_bytes=(0, 0, 0),
        )
        lhdr, _, _, _ = unpack_npub(legacy_blob)
        self.assertEqual(lhdr.ext_io_min_bytes, (0, 0, 0))
        with tempfile.TemporaryDirectory() as td:
            p_new = pathlib.Path(td) / "new.npub"
            p_leg = pathlib.Path(td) / "legacy.npub"
            p_new.write_bytes(last_blob)
            p_leg.write_bytes(legacy_blob)
            buf_new = io.StringIO()
            with contextlib.redirect_stdout(buf_new):
                self.assertEqual(cli_main(["inspect", "--json", str(p_new)]), 0)
            self.assertEqual(json.loads(buf_new.getvalue())["ext_io_min_bytes"], list(last_expected))
            buf_leg = io.StringIO()
            with contextlib.redirect_stdout(buf_leg):
                self.assertEqual(cli_main(["inspect", "--json", str(p_leg)]), 0)
            self.assertEqual(json.loads(buf_leg.getvalue())["ext_io_min_bytes"], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
