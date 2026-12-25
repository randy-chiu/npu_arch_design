"""Comprehensive Pure-Stdlib Unit Test Suite for CA Model (TC-CA-UT-01 .. TC-CA-UT-17).

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §6.2, §6.4, 附录 B
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Runs natively under Python 3.14.6 stdlib unittest (zero numpy/pytest dependency):
    python3 -m unittest verif/ca_model/test_ca_model.py -v
"""
from __future__ import annotations

import ast
import json
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import List

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sw.compiler.ir.machine_ir import MachineInsn
from sw.compiler.ir.npu_isa_v1 import (
    CsrId,
    DType,
    INSTRUCTIONS,
    ISA_SHA256,
    ONCHIP_ADDR_MAP,
    PipeId,
)
from sw.compiler.ir.npu_sku_params import SKU_SHA256
from sw.compiler.ir.npub_format import pack_npub

from verif.ca_model.npu_ca_model import (
    BottleneckClass,
    CaDeadlockError,
    CaEventOverflowError,
    CaIllegalInsnError,
    CaL1OobError,
    CaLoopStackError,
    CaModel,
    CaNpubFormatError,
    MicroarchTimingProfile,
    PRESET_ASIC_GEN1_4T,
    PRESET_ITER1_RTL_CALIBRATED,
    PRESET_ITER1_VERILATOR,
    PRESET_KV260_BOARD,
    PRESET_PHASE2A_RTL_CALIBRATED,
    RtlPerfSnapshot,
    SkuHardwareConfig,
    WorkloadMeta,
    bank_of,
    build_axi_bursts,
    decode_u64,
)

# ---------------------------------------------------------------------------
# SSOT-Driven Instruction Encoding Helpers (Test-Only)
# ---------------------------------------------------------------------------

def _enc(mnem: str, flags: int = 0, dst: int = 0, src0: int = 0, src1: int = 0, imm48: int = 0) -> int:
    cls_id, op, _phase, _pipe = INSTRUCTIONS[mnem]
    return MachineInsn(
        mnemonic=mnem,
        class_id=cls_id,
        opcode=op,
        flags=flags,
        dst=dst,
        src0=src0,
        src1=src1,
        imm48=imm48,
    ).encode_u64()


def _cfg(csr: CsrId, imm48: int) -> int:
    return _enc("CFG_SETI", flags=int(csr), imm48=imm48)


def _mxu_shape(m_t: int, n_t: int, k_t: int, wgt_dt: int = 0, gemv_fold: int = 0, sparse: int = 0) -> int:
    return (
        ((sparse & 0x1) << 47)
        | ((gemv_fold & 0x1) << 46)
        | ((wgt_dt & 0xF) << 42)
        | ((m_t & 0x3FFF) << 28)
        | ((n_t & 0x3FFF) << 14)
        | (k_t & 0x3FFF)
    )


def _tma_shape(rows: int, row_bytes: int, pad_val: int = 0) -> int:
    return ((rows & 0xFFFF) << 32) | ((row_bytes & 0xFFFF) << 16) | (pad_val & 0xFFFF)


def _tma_stride(ext_stride_b: int, l1_stride_lines: int) -> int:
    return ((ext_stride_b & 0xFFFF_FFFF) << 16) | (l1_stride_lines & 0xFFFF)


def _quant_csr(scale_or_addr: int, zp_or_addr: int = 0, shift: int = 8, gran: int = 0, fp16: int = 0) -> int:
    return (
        ((fp16 & 0x1) << 42)
        | ((gran & 0x3) << 40)
        | ((shift & 0xFF) << 32)
        | ((scale_or_addr & 0xFFFF) << 16)
        | (zp_or_addr & 0xFFFF)
    )


def _postop_csr(res_add: int = 0, rnd: int = 0, act: int = 0, cmax: int = 127, cmin: int = -128) -> int:
    return (
        ((res_add & 0x1) << 37)
        | ((rnd & 0x3) << 35)
        | ((act & 0x7) << 32)
        | ((cmax & 0xFFFF) << 16)
        | (cmin & 0xFFFF)
    )


def _ppu_attr(res_l1: int = 0, dst_stride: int = 0, res_dt: int = 0, postop_id: int = 0, quant_id: int = 0) -> int:
    return (
        ((res_l1 & 0xFFFF) << 32)
        | ((dst_stride & 0xFFFF) << 16)
        | ((res_dt & 0xF) << 12)
        | ((postop_id & 0x3) << 2)
        | (quant_id & 0x3)
    )


def _vec_shape(rows: int, vec_len: int, row_stride_lines: int = 0, row_bcast: int = 0) -> int:
    return (
        ((row_bcast & 0x1) << 47)
        | ((rows & 0x7FFF) << 32)
        | ((vec_len & 0xFFFF) << 16)
        | (row_stride_lines & 0xFFFF)
    )


def _to_cmd_bytes(words: List[int]) -> bytes:
    return b"".join(w.to_bytes(8, "little") for w in words)


def _build_2layer_mlp_insns() -> List[int]:
    """Synthetic 2-Layer INT8 MLP (16x64 -> 16x64 + Bias + ReLU -> 16x64 + Bias + Residual) in BG0..BG3."""
    acc0 = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
    acc1 = ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]
    insns: List[int] = [
        # Layer 1: X[16x64] (BG0 0x0000) x W1[64x64] (BG1 0x0800) + Bias1 (BG3 0x1800) -> H[16x64] (BG2 0x1000)
        _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(16, 64)),
        _cfg(CsrId.CSR_TMA_LD_STRIDE, _tma_stride(64, 2)),
        _enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0),          # X -> BG0
        _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(1, 4096)),
        _cfg(CsrId.CSR_TMA_LD_STRIDE, _tma_stride(4096, 128)),
        _enc("TMA_LOAD_2D", flags=0, dst=0x0800, src0=0, src1=0),          # W1 -> BG1
        _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(1, 256)),
        _cfg(CsrId.CSR_TMA_LD_STRIDE, _tma_stride(256, 8)),
        _enc("TMA_LOAD_2D", flags=0, dst=0x1800, src0=0, src1=4096),       # Bias1 -> BG3
        _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),

        _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(1, 4, 8)),
        _cfg(CsrId.CSR_QUANT_0, _quant_csr(scale_or_addr=128, zp_or_addr=0, shift=8)),
        _cfg(CsrId.CSR_POSTOP_0, _postop_csr(res_add=0, rnd=0, act=1)),    # ReLU
        _cfg(CsrId.CSR_PPU_ATTR, _ppu_attr(res_l1=0, dst_stride=0, postop_id=0, quant_id=0)),

        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
        _enc("MXU_GEMM", flags=(1 << 5), dst=acc0, src0=0x0000, src1=0x0800),
        _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1),

        # Prefetch W2 & Bias2 overlapped with Layer 1 PPU!
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=1 << 1),
        _enc("PPU_STORE", flags=(1 << 4), dst=0x1000, src0=acc0, src1=0x1800),  # H -> BG2
        _enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 2),

        # Layer 2: H[16x64] (BG2 0x1000) x W2[64x64] (BG1 0x0900) + Bias2 (BG3 0x1820) + Res X (BG0 0x0000) -> Out (BG2 0x1100)
        _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(1, 4096)),
        _cfg(CsrId.CSR_TMA_LD_STRIDE, _tma_stride(4096, 128)),
        _enc("TMA_LOAD_2D", flags=0, dst=0x0900, src0=0, src1=4352),       # W2 -> BG1 (non-overlapping)
        _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(1, 256)),
        _cfg(CsrId.CSR_TMA_LD_STRIDE, _tma_stride(256, 8)),
        _enc("TMA_LOAD_2D", flags=0, dst=0x1820, src0=0, src1=8448),       # Bias2 -> BG3
        _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 3),

        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=(1 << 2) | (1 << 3)),
        _enc("MXU_GEMM", flags=(1 << 5), dst=acc1, src0=0x1000, src1=0x0900),
        _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 4),

        _cfg(CsrId.CSR_POSTOP_1, _postop_csr(res_add=1, rnd=0, act=0)),    # Residual Add with X (0x0000)
        _cfg(CsrId.CSR_PPU_ATTR, _ppu_attr(res_l1=0x0000, dst_stride=0, postop_id=1, quant_id=0)),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=1 << 4),
        _enc("PPU_STORE", flags=(1 << 4), dst=0x1100, src0=acc1, src1=0x1820),
        _enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 5),

        _cfg(CsrId.CSR_TMA_ST_SHAPE, _tma_shape(16, 64)),
        _cfg(CsrId.CSR_TMA_ST_STRIDE, _tma_stride(64, 2)),
        _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 5),
        _enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=0x1100),
        _enc("HALT", flags=1, dst=0),
    ]
    return insns


class TestCaModelP1(unittest.TestCase):
    """Implements TC-CA-UT-01 through TC-CA-UT-17 + Decoupling & Speed Gates."""

    def test_00_strict_decoupling_from_pv_model(self) -> None:
        """Verify ZERO imports of verif.pv_model across every file in verif/ca_model/."""
        ca_dir = _REPO_ROOT / "verif" / "ca_model"
        for py_file in ca_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("pv_model", alias.name, f"Forbidden import in {py_file.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn("pv_model", node.module, f"Forbidden import in {py_file.name}")

    def test_tc_ca_ut_01_ssot_loading(self) -> None:
        """TC-CA-UT-01: SSOT loading & derived parameters across all 4 SKUs."""
        self.assertTrue(len(ISA_SHA256) == 64 and len(SKU_SHA256) == 64)
        k8 = SkuHardwareConfig.from_sku("GEN1_4T")
        self.assertEqual((k8.k_fold_factor, k8.axi_beat_bytes, k8.l1_max_lines, k8.l1_addr_width), (1, 32, 8192, 13))
        self.assertEqual((k8.macs_per_core, k8.axi_outstanding, k8.ibuf_a_kb, k8.ibuf_b_kb, k8.ibuf_a_slots), (2048, 16, 4, 2, 4))

        k2 = SkuHardwareConfig.from_sku("KV260_ITER1_K2")
        self.assertEqual((k2.k_fold_factor, k2.axi_beat_bytes, k2.l1_max_lines, k2.axi_outstanding), (4, 16, 8192, 8))
        self.assertEqual((k2.macs_per_core, k2.freq_mhz, k2.ibuf_a_kb, k2.ibuf_b_kb), (512, 100, 4, 2))

        k4 = SkuHardwareConfig.from_sku("KV260_ITER3A_K4")
        self.assertEqual((k4.k_fold_factor, k4.macs_per_core), (2, 1024))

        g2 = SkuHardwareConfig.from_sku("GEN2_20T")
        self.assertEqual((g2.num_cores, g2.l1_max_lines, g2.l1_addr_width, g2.vec_lanes), (4, 16384, 14, 32))

    def test_tc_ca_ut_02_decoder_p0_4_and_p0_5_csr_reset(self) -> None:
        """TC-CA-UT-02: Full 23 P1 decode, rsvd(0), P0-4 Iter-1 gates, and P0-5 DOORBELL CSR reset."""
        # Decode all 23 P1 instructions in p1_full mode
        p1_samples = [
            _enc("NOP"),
            _enc("SET_EVENT", flags=0, dst=1),
            _enc("WAIT_EVENT", flags=0x8 | 2, dst=1),
            _enc("HALT", flags=1, dst=0),
            _enc("LOOP_BEGIN", flags=0, dst=2, src0=2),
            _enc("LOOP_END", flags=0, dst=0x01),
            _enc("AGU_INIT", flags=0x08, dst=0x0400, src0=0x0000, src1=0x01),
            _enc("AGU_STEP", flags=0, dst=0, src0=4),
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(1, 1, 8)),
            _enc("MOVI", flags=0, dst=0xF004, src0=0, src1=42),
            _enc("TMA_LOAD_2D", flags=0, dst=0, src0=0, src1=0),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=0),
            _enc("TMA_COPY_L1", flags=0, dst=0x1000, src0=0x0000, src1=4),
            _enc("MXU_GEMM", flags=1 << 5, dst=0xC000, src0=0, src1=0x0800),
            _enc("PPU_STORE", flags=0, dst=0x1000, src0=0xC000, src1=0),
            _enc("VEC_ADD", flags=0, dst=0x1000, src0=0x0000, src1=0x0800),
            _enc("VEC_SUB", flags=0, dst=0x1000, src0=0x0000, src1=0x0800),
            _enc("VEC_MUL", flags=0, dst=0x1000, src0=0x0000, src1=0x0800),
            _enc("VEC_FMA", flags=0, dst=0x1000, src0=0x0000, src1=0x0800),
            _enc("VEC_MAX", flags=0, dst=0x1000, src0=0x0000, src1=0x0800),
            _enc("VEC_CAST", flags=0, dst=0x1000, src0=0x0000, src1=0),
            _enc("VEC_REDUCE", flags=0, dst=0xF004, src0=0x0000, src1=0),
            _enc("VEC_SFU", flags=int(DType.FP16), dst=0x1000, src0=0x0000, src1=0),
        ]
        self.assertEqual(len(p1_samples), 23)
        for idx, w in enumerate(p1_samples):
            d = decode_u64(w, idx, "p1_full")
            self.assertIsNotNone(d.mnemonic)

        # Negative P0-4 checks in iter1_19 mode
        illegal_cases = [
            _enc("NOP", dst=1),                                                # NOP rsvd != 0
            _cfg(CsrId.CSR_EXT_BASE_0, 0x1000),                                # Host-only G0 CSR
            _enc("MOVI", dst=0xF000, src1=1),                                  # Read-only S0
            _cfg(CsrId.CSR_QUANT_0, _quant_csr(1, fp16=1)),                    # scale_is_fp16=1
            _cfg(CsrId.CSR_QUANT_0, _quant_csr(1, gran=2)),                    # gran>=2
            _cfg(CsrId.CSR_QUANT_0, _quant_csr(1, shift=48)),                  # shift_amt>47
            _cfg(CsrId.CSR_TMA_LD_ATTR, 1 << 4),                               # sparse_24_en=1
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(1, 1, 1, sparse=1)),          # sparse=1
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(1, 1, 1, gemv_fold=1)),       # gemv_fold=1
            _enc("PPU_STORE", flags=int(DType.INT32), dst=0x1000, src0=0xC000),# out_dtype!=INT8
            _enc("TMA_LOAD_2D", flags=1 << 4, dst=0),                          # bcast_en=1
            _enc("LOOP_BEGIN", flags=1 << 2, dst=0x0010, src0=1),              # dyn_sreg OOB
            _enc("VEC_FMA", flags=0, dst=0x1000, src0=0, src1=0x0800),         # disabled in iter1_19
        ]
        for bad in illegal_cases:
            with self.assertRaises(CaIllegalInsnError):
                decode_u64(bad, 0, "iter1_19")

        # P0-5: verify DOORBELL resets G1..G6 (CSR_POSTOP_0..3 = 0x0000_007F_FF80, no leak across jobs)
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False)
        model = CaModel.from_sku("GEN1_4T", profile=prof)
        job1 = [
            _cfg(CsrId.CSR_POSTOP_0, _postop_csr(res_add=1, act=1)),
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(2, 2, 8)),
            _enc("HALT", flags=1, dst=7),
        ]
        r1 = model.simulate_insns(job1)
        self.assertEqual(r1.completion_code, 7)
        # Job 2 runs PPU_STORE without writing CSR_MXU_SHAPE -> M_t=N_t=0 after DOORBELL reset => 1-cycle retire
        job2 = [
            _enc("PPU_STORE", flags=0, dst=0x1000, src0=0xC000, src1=0),
            _enc("HALT", flags=1, dst=0),
        ]
        r2 = model.simulate_insns(job2)
        self.assertEqual(r2.pipe_busy[int(PipeId.PPU)], 1)

    def test_tc_ca_ut_03_hw_loops_and_agu_pingpong(self) -> None:
        """TC-CA-UT-03: 4-level HW loop (incl. cnt=0 skip), @AGU ping-pong & nested reset_on_exit."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False)
        model = CaModel.from_sku("GEN1_4T", profile=prof)

        # Outer loop 2x, inner loop 3x, plus skipped cnt=0 loop; AGU0 L1 pp_xor=0x1000 + reset_on_exit lvl=1
        insns = [
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(1, 1, 8)),
            _enc("AGU_INIT", flags=(1 << 4) | (1 << 3) | 0, dst=0x1000, src0=0x0000, src1=(1 << 4) | (1 << 1)),
            _enc("AGU_STEP", flags=(1 << 3) | 0, dst=0, src0=0),  # step=0 on lvl 1 (ping-pong flip only)
            # Skipped loop cnt=0 (jumps over 2 insns)
            _enc("LOOP_BEGIN", flags=0, dst=0, src0=2),
            _enc("NOP"),
            _enc("LOOP_END", flags=0, dst=0),
            # Nested 2x3 loop executing MXU_GEMM 6 times
            _enc("LOOP_BEGIN", flags=0, dst=2, src0=5),
            _enc("LOOP_BEGIN", flags=1, dst=3, src0=2),
            _enc("MXU_GEMM", flags=1 << 5, dst=0xC000, src0=0xEF00, src1=0x0800),
            _enc("LOOP_END", flags=1, dst=0x01),
            _enc("LOOP_END", flags=0, dst=0x00),
            _enc("HALT", flags=1, dst=0),
        ]
        res = model.simulate_insns(insns)
        self.assertEqual(res.pipes[PipeId.MXU].retired_cmds, 6)
        # Verify Ping (BG0) and Pong (BG2) both received hits due to pp_xor=0x1000!
        self.assertGreater(res.l1.bg_access_counts[0], 0)
        self.assertGreater(res.l1.bg_access_counts[2], 0)

        # Loop stack overflow (>4 levels) raises CaLoopStackError
        overflow_insns = [
            _enc("LOOP_BEGIN", flags=0, dst=1, src0=8),
            _enc("LOOP_BEGIN", flags=1, dst=1, src0=6),
            _enc("LOOP_BEGIN", flags=2, dst=1, src0=4),
            _enc("LOOP_BEGIN", flags=3, dst=1, src0=2),
            _enc("LOOP_BEGIN", flags=0, dst=1, src0=1),
            _enc("HALT", flags=1, dst=0),
        ]
        with self.assertRaises(CaLoopStackError):
            model.simulate_insns(overflow_insns)

    def test_tc_ca_ut_04_events_overflow_and_deadlock(self) -> None:
        """TC-CA-UT-04: 16x4b Event sync, PIPE_ISSUE wait, overflow (>15), and deadlock detection."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False)
        model = CaModel.from_sku("GEN1_4T", profile=prof)

        # Normal SET_EVENT -> WAIT_EVENT(PIPE_ISSUE=7)
        insns_issue_wait = [
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(1, 1, 8)),
            _enc("MXU_GEMM", flags=1 << 5, dst=0xC000, src0=0x0000, src1=0x0800),
            _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 0),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.ISSUE), dst=1 << 0),
            _enc("NOP"),
            _enc("HALT", flags=1, dst=0),
        ]
        res = model.simulate_insns(insns_issue_wait)
        self.assertGreater(res.frontend_event_stall_cycles, 20)

        # 16 consecutive SET_EVENT on slot 0 -> CaEventOverflowError (max count = 15)
        ovf_insns = [_enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 0) for _ in range(16)] + [
            _enc("HALT", flags=1, dst=0)
        ]
        with self.assertRaises(CaEventOverflowError):
            model.simulate_insns(ovf_insns)

        # Deadlock: MXU waits on EVT[0] that is never set
        dl_insns = [
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
            _enc("HALT", flags=1, dst=0),
        ]
        with self.assertRaises(CaDeadlockError):
            model.simulate_insns(dl_insns)

    def test_tc_ca_ut_05_mxu_p1_2_closed_form_and_phys_k0_folding(self) -> None:
        """TC-CA-UT-05: Verify exact 3-stage mac_pe (D_pipe=3) T_mxu anchors for target & rtl_cal."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False)
        m_k8 = CaModel.from_sku("GEN1_4T", profile=prof)
        m_k2 = CaModel.from_sku("KV260_ITER1_K2", profile=prof)

        cases = [
            # (m_t, n_t, k_t, acc_en, expected_k8, expected_k2)
            # acc_en=0: T_start + T_comp + (N_out-1)*max(T_comp, 16) + 16 + 3 + 2
            # acc_en=1: T_start + T_comp + (N_out-1)*max(T_comp, 35) + 16 + 3 + 2
            (1, 1, 1, 0, 26, 29),
            (1, 1, 8, 0, 33, 57),
            (1, 4, 8, 1, 150, 174),
            (4, 4, 8, 0, 273, 537),
            (4, 4, 8, 1, 570, 594),
            (4, 4, 32, 0, 537, 2073),
        ]
        for m_t, n_t, k_t, acc_en, exp_k8, exp_k2 in cases:
            prog = [
                _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(m_t, n_t, k_t)),
                _enc("MXU_GEMM", flags=(1 << 5) | (acc_en << 4), dst=0xC000, src0=0x0000, src1=0x0800),
                _enc("HALT", flags=1, dst=0),
            ]
            r8 = m_k8.simulate_insns(prog)
            r2 = m_k2.simulate_insns(prog)
            self.assertEqual(r8.pipe_busy[int(PipeId.MXU)], exp_k8, f"K8 mismatch for {(m_t, n_t, k_t, acc_en)}")
            self.assertEqual(r2.pipe_busy[int(PipeId.MXU)], exp_k2, f"K2 mismatch for {(m_t, n_t, k_t, acc_en)}")

        # Also verify Phase 2A-1 CONTRACT-ECO-21C-04 4KB (4-slot) diagonal IBUF_A & serial MXU_PRELOAD_ACC anchors
        prof_rtl = replace(
            PRESET_PHASE2A_RTL_CALIBRATED,
            model_ifetch_axi=False,
            ifetch_blocking_window=False,
            ifetch_cold_start_cycles=0,
        )
        m_rtl_k8 = CaModel.from_sku("GEN1_4T", profile=prof_rtl)
        m_rtl_k2 = CaModel.from_sku("KV260_ITER1_K2", profile=prof_rtl)
        for m_t, n_t, k_t, acc_en, exp_k8, exp_k2 in [
            (1, 1, 8, 0, 39, 63),
            (4, 4, 8, 0, 279, 543),
            (4, 4, 16, 0, 303, 1063),
            (4, 4, 32, 0, 626, 2087),
            (1, 4, 8, 1, 188, 284),
            (4, 4, 8, 1, 716, 1100),
        ]:
            prog = [
                _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(m_t, n_t, k_t)),
                _enc("MXU_GEMM", flags=(1 << 5) | (acc_en << 4), dst=0xC000, src0=0x0000, src1=0x0800),
                _enc("HALT", flags=1, dst=0),
            ]
            self.assertEqual(m_rtl_k8.simulate_insns(prog).pipe_busy[int(PipeId.MXU)], exp_k8)
            self.assertEqual(m_rtl_k2.simulate_insns(prog).pipe_busy[int(PipeId.MXU)], exp_k2)

        # Regime B (K_t > 256, num_slices >= 5): 4-slot sliding-window streaming (4x4x48 live RTL: 1487/3111)
        prog_s6 = [
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(4, 4, 48)),
            _enc("MXU_GEMM", flags=1 << 5, dst=0xC000, src0=0x0000, src1=0x0800),
            _enc("HALT", flags=1, dst=0),
        ]
        s6_k8 = m_rtl_k8.simulate_insns(prog_s6).pipe_busy[int(PipeId.MXU)]
        s6_k2 = m_rtl_k2.simulate_insns(prog_s6).pipe_busy[int(PipeId.MXU)]
        self.assertLessEqual(abs(s6_k8 - 1487) / 1487.0, 0.06)
        self.assertEqual(s6_k2, 3111)

    def test_tc_ca_ut_06_ppu_store_bias_perch_res(self) -> None:
        """TC-CA-UT-06: PPU_STORE 16 elems/cyc, bias=2*N_t, gran=1 (never special-casing zp_addr=0), res_add."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False)
        model = CaModel.from_sku("GEN1_4T", profile=prof)

        # 4x4 INT8 no bias: 16 * 16 + 3 = 259 cyc
        p_nobias = [
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(4, 4, 8)),
            _enc("PPU_STORE", flags=0, dst=0x1000, src0=0xC000, src1=0),
            _enc("HALT", flags=1, dst=0),
        ]
        self.assertEqual(model.simulate_insns(p_nobias).pipe_busy[int(PipeId.PPU)], 259)

        # 4x4 INT8 with bias: 2*4 + 256 + 3 = 267 cyc
        p_bias = [
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(4, 4, 8)),
            _enc("PPU_STORE", flags=1 << 4, dst=0x1000, src0=0xC000, src1=0x1800),
            _enc("HALT", flags=1, dst=0),
        ]
        self.assertEqual(model.simulate_insns(p_bias).pipe_busy[int(PipeId.PPU)], 267)

        # gran=1 (PerChannel) with l1_zp_addr=0x0000 MUST STILL read 2*N_t=8 lines (+8 cyc = 275)
        p_perch = [
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(4, 4, 8)),
            _cfg(CsrId.CSR_QUANT_0, _quant_csr(scale_or_addr=0x1820, zp_or_addr=0x0000, shift=8, gran=1)),
            _cfg(CsrId.CSR_POSTOP_0, _postop_csr(res_add=1)),
            _cfg(CsrId.CSR_PPU_ATTR, _ppu_attr(res_l1=0x0000, dst_stride=0, postop_id=0, quant_id=0)),
            _enc("PPU_STORE", flags=1 << 4, dst=0x1000, src0=0xC000, src1=0x1800),
            _enc("HALT", flags=1, dst=0),
        ]
        r_perch = model.simulate_insns(p_perch)
        self.assertEqual(r_perch.pipe_busy[int(PipeId.PPU)], 275)
        # Read lines = bias(8) + scale(4) + zp(4) + res(64*2=128) = 144
        self.assertEqual(r_perch.l1.total_read_lines, 144)

    def test_tc_ca_ut_07_axi_4kb_split_unaligned_cap_and_outstanding(self) -> None:
        """TC-CA-UT-07: AXI 4KB split, P1-6(c) max_burst_bytes cap (<=16 beats), and Little's Law outstanding."""
        # 4KB crossing
        b_4kb, splits = build_axi_bursts(0x0FC0, 1, 256, 256, beat_bytes=32, max_beats=16)
        self.assertEqual(splits, 1)
        self.assertEqual(len(b_4kb), 2)
        self.assertTrue(all(1 <= b.beats <= 16 for b in b_4kb))

        # P1-6(c): unaligned addr=0x0010, len=512B on 32B beat -> MUST NOT emit illegal 17-beat burst!
        b_unaligned, _ = build_axi_bursts(0x0010, 1, 512, 512, beat_bytes=32, max_beats=16)
        self.assertEqual(len(b_unaligned), 2)
        self.assertEqual(b_unaligned[0].nbytes, 496)  # 512 - 16
        self.assertEqual(b_unaligned[0].beats, 16)
        self.assertEqual(b_unaligned[1].nbytes, 16)
        self.assertEqual(b_unaligned[1].beats, 1)

        # Little's Law: 16 KB load under high latency (100 cyc) with outstanding=1 vs 8 vs 16
        prog = [
            _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(1, 16384)),
            _cfg(CsrId.CSR_TMA_LD_STRIDE, _tma_stride(16384, 512)),
            _enc("TMA_LOAD_2D", flags=0, dst=0x0000, src0=0, src1=0),
            _enc("HALT", flags=1, dst=0),
        ]
        prof_hi_lat = replace(PRESET_ASIC_GEN1_4T, model_ifetch_axi=False, axi_ddr_eff_bw_gbps=0.0)
        sku_o1 = replace(SkuHardwareConfig.from_sku("GEN1_4T"), axi_outstanding=1)
        sku_o8 = replace(SkuHardwareConfig.from_sku("GEN1_4T"), axi_outstanding=8)
        sku_o16 = SkuHardwareConfig.from_sku("GEN1_4T")
        r1 = CaModel(sku_o1, prof_hi_lat).simulate_insns(prog)
        r8 = CaModel(sku_o8, prof_hi_lat).simulate_insns(prog)
        r16 = CaModel(sku_o16, prof_hi_lat).simulate_insns(prog)
        self.assertGreater(r1.total_cycles, r8.total_cycles * 3)
        self.assertGreaterEqual(r8.total_cycles, r16.total_cycles)
        self.assertGreater(r16.axi.axi_bw_utilization, r1.axi.axi_bw_utilization)

    def test_tc_ca_ut_08_tma_copy_l1_disjoint_vs_same_bank_conflict(self) -> None:
        """TC-CA-UT-08: TMA_COPY_L1 BG0->BG2 (0 conflict, 66 cyc) vs same-bank lockstep conflict."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False)
        model = CaModel.from_sku("GEN1_4T", profile=prof)

        # Case A: BG0 (0x0000) -> BG2 (0x1000), 64 lines -> exact 2 + 64 = 66 cyc, 0 conflict
        prog_ok = [
            _enc("TMA_COPY_L1", flags=0, dst=0x1000, src0=0x0000, src1=64),
            _enc("HALT", flags=1, dst=0),
        ]
        r_ok = model.simulate_insns(prog_ok)
        self.assertEqual(r_ok.pipe_busy[int(PipeId.TMA_ST)], 66)
        self.assertEqual(r_ok.l1.total_conflict_stall_cycles, 0)

        # Case B: Same-BG self-collision via generic rho_self (p1_ca_model_lld.md §4.2.1 / §4.3 Ex 1):
        # D_base=66, N_self_overlap=64 -> rho_self=66/130 -> T_actual=130 cyc, T_stall=64 cyc
        prog_bad = [
            _enc("TMA_COPY_L1", flags=0, dst=0x0041, src0=0x0000, src1=64),
            _enc("HALT", flags=1, dst=0),
        ]
        r_bad = model.simulate_insns(prog_bad)
        self.assertEqual(r_bad.l1.total_conflict_stall_cycles, 64)
        self.assertEqual(r_bad.pipe_busy[int(PipeId.TMA_ST)], 130)

    def test_tc_ca_ut_09_vec_all_p1_vector_and_scalar(self) -> None:
        """TC-CA-UT-09: All 8 P1 VEC_* ops (vector + 1-lane scalar + P1-3 stride=0 + P1-4 row_bcast)."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False, isa_subset_mode="p1_full")
        model = CaModel.from_sku("GEN1_4T", profile=prof)

        # VEC_ADD INT8 rows=4, vec_len=64, row_stride_lines=0 (P1-3 auto-stride=2): 2 + 4*(64/16) = 18 cyc
        p_add = [
            _cfg(CsrId.CSR_VEC_SHAPE, _vec_shape(4, 64, row_stride_lines=0)),
            _enc("VEC_ADD", flags=int(DType.INT8), dst=0x1000, src0=0x0000, src1=0x0800),
            _enc("HALT", flags=1, dst=0),
        ]
        self.assertEqual(model.simulate_insns(p_add).pipe_busy[int(PipeId.VEC)], 18)

        # VEC_ADD INT32 rows=2, vec_len=32 -> 8 elems/cyc -> 2 + 2*4 = 10 cyc
        p_i32 = [
            _cfg(CsrId.CSR_VEC_SHAPE, _vec_shape(2, 32, row_stride_lines=0)),
            _enc("VEC_ADD", flags=int(DType.INT32), dst=0x1000, src0=0x0000, src1=0x0800),
            _enc("HALT", flags=1, dst=0),
        ]
        self.assertEqual(model.simulate_insns(p_i32).pipe_busy[int(PipeId.VEC)], 10)

        # 1-lane scalar mode (S4 = S5 + S6) -> 2 cyc, 0 L1 traffic
        p_scalar = [
            _enc("VEC_ADD", flags=int(DType.INT32), dst=0xF004, src0=0xF005, src1=0xF006),
            _enc("HALT", flags=1, dst=0),
        ]
        r_sc = model.simulate_insns(p_scalar)
        self.assertEqual(r_sc.pipe_busy[int(PipeId.VEC)], 2)
        self.assertEqual(r_sc.l1.total_read_lines + r_sc.l1.total_write_lines, 0)

        # VEC_FMA (3 + 4*4 = 19), VEC_CAST (2 + 4*4 = 18), VEC_REDUCE (1 + 1*4 + 2 = 7), VEC_SFU (3 + 2*(64/8) = 19)
        p_ext = [
            _cfg(CsrId.CSR_VEC_SHAPE, _vec_shape(4, 64, row_bcast=1)),
            _enc("VEC_FMA", flags=int(DType.INT8), dst=0x1000, src0=0x0000, src1=0x1800),
            _enc("VEC_CAST", flags=int(DType.FP16), dst=0x1200, src0=0x0000, src1=int(DType.INT8)),
            _cfg(CsrId.CSR_VEC_SHAPE, _vec_shape(1, 64)),
            _enc("VEC_REDUCE", flags=int(DType.FP16), dst=0xF004, src0=0x1200, src1=0),
            _cfg(CsrId.CSR_VEC_SHAPE, _vec_shape(2, 64)),
            _enc("VEC_SFU", flags=int(DType.FP16), dst=0x1400, src0=0x1200, src1=0),
            _enc("HALT", flags=1, dst=0),
        ]
        self.assertEqual(model.simulate_insns(p_ext).pipe_busy[int(PipeId.VEC)], 19 + 18 + 7 + 19)

        # VEC_REDUCE writing S4 with rows=2 -> CaIllegalInsnError
        p_bad_red = [
            _cfg(CsrId.CSR_VEC_SHAPE, _vec_shape(2, 64)),
            _enc("VEC_REDUCE", flags=int(DType.FP16), dst=0xF004, src0=0x0000, src1=0),
            _enc("HALT", flags=1, dst=0),
        ]
        with self.assertRaises(CaIllegalInsnError):
            model.simulate_insns(p_bad_red)

    def test_tc_ca_ut_10_l1_cross_pipe_isolation_vs_collision(self) -> None:
        """TC-CA-UT-10: Concurrent TMA_LD + MXU_GEMM isolated across BGs (0 conflict) vs same-BG collision."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False, axi_rd_latency_cycles=1)
        model = CaModel.from_sku("GEN1_4T", profile=prof)
        sku = model.sku
        self.assertEqual(bank_of(0x0000, sku), 0)
        self.assertEqual(bank_of(0x0800, sku), 4)
        self.assertEqual(bank_of(0x1000, sku), 8)
        self.assertEqual(bank_of(0x1800, sku), 12)

        # Disjoint: MXU reads BG0(0x0000) & BG1(0x0800) while TMA_LD writes BG2(0x1000)
        prog_iso = [
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(4, 4, 32)),
            _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(1, 16384)),
            _cfg(CsrId.CSR_TMA_LD_STRIDE, _tma_stride(16384, 512)),
            _enc("MXU_GEMM", flags=1 << 5, dst=0xC000, src0=0x0000, src1=0x0800),
            _enc("TMA_LOAD_2D", flags=0, dst=0x1000, src0=0, src1=0),
            _enc("HALT", flags=1, dst=0),
        ]
        r_iso = model.simulate_insns(prog_iso)
        self.assertEqual(r_iso.l1.total_conflict_stall_cycles, 0)

        # Colliding: TMA_LD writes into BG0 (0x0400, same banks 0..3 as MXU A!)
        prog_col = [
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(4, 4, 32)),
            _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(1, 16384)),
            _cfg(CsrId.CSR_TMA_LD_STRIDE, _tma_stride(16384, 512)),
            _enc("MXU_GEMM", flags=1 << 5, dst=0xC000, src0=0x0000, src1=0x0800),
            _enc("TMA_LOAD_2D", flags=0, dst=0x0400, src0=0, src1=0),
            _enc("HALT", flags=1, dst=0),
        ]
        r_col = model.simulate_insns(prog_col)
        self.assertGreater(r_col.l1.total_conflict_stall_cycles, 0)
        self.assertGreater(r_col.total_cycles, r_iso.total_cycles)

        # Verify fixed_priority symmetrically enforces l1_model_atomic_group_contention
        prof_fp = replace(prof, l1_arb_policy="fixed_priority", l1_model_atomic_group_contention=True)
        r_fp_iso = CaModel.from_sku("GEN1_4T", profile=prof_fp).simulate_insns(prog_iso)
        r_fp_col = CaModel.from_sku("GEN1_4T", profile=prof_fp).simulate_insns(prog_col)
        self.assertEqual(r_fp_iso.l1.total_conflict_stall_cycles, 0)
        self.assertGreater(r_fp_col.l1.total_conflict_stall_cycles, 0)
        self.assertGreater(r_fp_col.total_cycles, r_fp_iso.total_cycles)

    def test_tc_ca_ut_11_pingpong_double_buffering_and_chrome_trace(self) -> None:
        """TC-CA-UT-11: Ping-Pong 5-pipe overlap (total_cycles << sum(pipe_busy)) + Chrome Trace export."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False)
        model = CaModel.from_sku("GEN1_4T", profile=prof)
        # 6-chunk Ping-Pong loop overlapping TMA_LD (BG2/BG3) with MXU (BG0/BG1)
        insns = [
            _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(1, 4096)),
            _cfg(CsrId.CSR_TMA_LD_STRIDE, _tma_stride(4096, 128)),
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(4, 4, 16)),
            _enc("AGU_INIT", flags=(1 << 3) | 0, dst=0x1000, src0=0x0000, src1=0x01),  # LD A: BG0/BG2
            _enc("AGU_INIT", flags=(1 << 3) | 1, dst=0x1000, src0=0x1000, src1=0x01),  # MXU A: BG2/BG0
            # Prologue chunk 0 -> BG0
            _enc("TMA_LOAD_2D", flags=0, dst=0x0000, src0=0, src1=0),
            _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            # Steady-state 5 iterations
            _enc("LOOP_BEGIN", flags=0, dst=5, src0=6),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
            _enc("TMA_LOAD_2D", flags=0, dst=0xEF00, src0=0, src1=0),
            _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            _enc("MXU_GEMM", flags=1 << 5, dst=0xC000, src0=0xEF01, src1=0x0800),
            _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1),
            _enc("LOOP_END", flags=0, dst=0x03),
            _enc("HALT", flags=1, dst=0),
        ]
        res = model.simulate_insns(insns, record_trace=True)
        self.assertLess(res.total_cycles, sum(res.pipe_busy) * 0.75)
        self.assertGreater(len(res.trace_events), 0)

        with tempfile.TemporaryDirectory() as td:
            trace_path = Path(td) / "trace.json"
            CaModel.export_chrome_trace(res, trace_path)
            parsed = json.loads(trace_path.read_text(encoding="utf-8"))
            self.assertIn("traceEvents", parsed)
            self.assertGreater(len(parsed["traceEvents"]), len(res.trace_events))

    def test_tc_ca_ut_12_command_fifo_full_backpressure(self) -> None:
        """TC-CA-UT-12: Issuing 16 back-to-back MXU_GEMM commands stalls Frontend when depth-8 FIFO fills."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False, pipe_fifo_depth=8)
        model = CaModel.from_sku("GEN1_4T", profile=prof)
        prog = [_cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(1, 1, 8))] + [
            _enc("MXU_GEMM", flags=1 << 5, dst=0xC000, src0=0x0000, src1=0x0800) for _ in range(16)
        ] + [_enc("HALT", flags=1, dst=0)]
        res = model.simulate_insns(prog)
        self.assertEqual(res.pipes[PipeId.MXU].retired_cmds, 16)
        self.assertEqual(res.pipe_busy[int(PipeId.MXU)], 16 * 33)
        self.assertGreater(res.frontend_fifo_stall_cycles, 0)

    def test_tc_ca_ut_13_dual_config_invariants_and_mlp_speed(self) -> None:
        """TC-CA-UT-13 + TC-PERF-CAL-08: 2-Layer MLP dual-config invariants & <50 ms stdlib speed gate."""
        cmd = _to_cmd_bytes(_build_2layer_mlp_insns())
        npub = pack_npub(cmd, wgt_bytes=b"\x00" * 8704, arena_size=4096)
        meta = WorkloadMeta(name="mlp_2layer_16x64x64", effective_macs=2 * 16 * 64 * 64)

        t0 = time.perf_counter()
        cmp_out = CaModel.compare_dual_config(npub, is_npub=True, meta=meta)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertTrue(cmp_out["all_invariants_passed"], f"Failed invariants: {cmp_out['checks']}")
        self.assertLess(elapsed_ms, 50.0, f"Dual-config MLP simulation took {elapsed_ms:.2f} ms >= 50 ms")
        r8 = cmp_out["k8_result"]
        r2 = cmp_out["k2_result"]
        self.assertGreater(r2.total_cycles, r8.total_cycles)
        self.assertGreater(r8.mfu_hw_peak, 0.0)
        self.assertEqual(r8.l1.total_conflict_stall_cycles, 0)

    def test_tc_ca_ut_14_zero_size_tail_padding_and_l1_oob(self) -> None:
        """TC-CA-UT-14: Zero-size retire, tail MFU effective < hw, and L1/L2_WIN OOB traps."""
        prof = replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False)
        model = CaModel.from_sku("GEN1_4T", profile=prof)

        # Zero-size TMA_LOAD_2D safely retires in 1 cycle
        p_zero = [
            _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(0, 0)),
            _enc("TMA_LOAD_2D", flags=0, dst=0, src0=0, src1=0),
            _enc("HALT", flags=1, dst=0),
        ]
        r_zero = model.simulate_insns(p_zero)
        self.assertEqual(r_zero.pipe_busy[int(PipeId.TMA_LD)], 1)
        self.assertEqual(r_zero.axi.read_bytes, 0)

        # Non-aligned tail M=13, N=20, K=24 -> hw uses (1, 2, 3) = 12288 MACs vs eff 6240 MACs
        p_tail = [
            _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(1, 2, 3)),
            _enc("MXU_GEMM", flags=1 << 5, dst=0xC000, src0=0x0000, src1=0x0800),
            _enc("HALT", flags=1, dst=0),
        ]
        r_tail = model.simulate_insns(p_tail, meta=WorkloadMeta(effective_macs=13 * 20 * 24))
        self.assertLess(r_tail.mfu_effective, r_tail.mfu_hw_peak)

        # L1 OOB (0x2000 == 256 KB boundary) & L2_WIN (0xD000)
        for bad_addr in (0x2000, 0xD000):
            p_oob = [
                _cfg(CsrId.CSR_TMA_LD_SHAPE, _tma_shape(1, 32)),
                _enc("TMA_LOAD_2D", flags=0, dst=bad_addr, src0=0, src1=0),
                _enc("HALT", flags=1, dst=0),
            ]
            with self.assertRaises(CaL1OobError):
                model.simulate_insns(p_oob)

    def test_tc_ca_ut_15_npub_integration_and_crc_corruption(self) -> None:
        """TC-CA-UT-15: .npub unpack parity with raw cmd_bytes + CRC corruption rejection."""
        cmd = _to_cmd_bytes(_build_2layer_mlp_insns())
        npub = pack_npub(cmd)
        model = CaModel.from_sku("GEN1_4T", profile=PRESET_ITER1_VERILATOR)

        r_npub = model.simulate_npub(npub)
        r_cmd = model.simulate_cmd_bytes(cmd)
        self.assertEqual(r_npub.total_cycles, r_cmd.total_cycles)
        self.assertEqual(r_npub.pipe_busy, r_cmd.pipe_busy)

        corrupted = bytearray(npub)
        corrupted[-1] ^= 0xFF
        with self.assertRaises(CaNpubFormatError):
            model.simulate_npub(bytes(corrupted))

    def test_tc_ca_ut_16_rtl_calibration_15pct_gate(self) -> None:
        """TC-CA-UT-16: CalibrationReport <15% gate PASS vs FAIL & per-pipe diagnosis."""
        model = CaModel.from_sku("GEN1_4T", profile=PRESET_ITER1_VERILATOR)
        res = model.simulate_cmd_bytes(_to_cmd_bytes(_build_2layer_mlp_insns()))

        # 8% error -> PASS
        rtl_pass = RtlPerfSnapshot(
            sku_name="GEN1_4T",
            phys_k0=8,
            total_cycles=int(round(res.total_cycles * 1.08)),
            pipe_busy=res.pipe_busy,
        )
        rep_pass = CaModel.calibrate_against_rtl(res, rtl_pass, workload_name="mlp_pass")
        self.assertTrue(rep_pass.passed_15pct_gate)
        self.assertLess(rep_pass.total_cycle_rel_error, 0.15)

        # 20% error -> FAIL
        rtl_fail = RtlPerfSnapshot(
            sku_name="GEN1_4T",
            phys_k0=8,
            total_cycles=int(round(res.total_cycles * 1.25)),
            pipe_busy=tuple(int(x * 1.5) for x in res.pipe_busy),
        )
        rep_fail = CaModel.calibrate_against_rtl(res, rtl_fail, workload_name="mlp_fail")
        self.assertFalse(rep_fail.passed_15pct_gate)
        self.assertGreaterEqual(rep_fail.total_cycle_rel_error, 0.15)

    def test_tc_perf_cal_wave2b_real_onnx_rtl_calibration(self) -> None:
        """TC-PERF-CAL-01..06: Verify <=10% single-point & <=5% MAE vs Phase 2A-1 full-pipelined Verilator RTL."""
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.frontend import build_mlp_2layer_onnx

        def _det_w(n: int, seed: int, scale: float = 0.08) -> List[float]:
            out, x = [], seed
            for _ in range(n):
                x = (1103515245 * x + 12345) & 0x7FFF_FFFF
                out.append((((x % 2001) - 1000) / 1000.0) * scale)
            return out

        m_k8 = CaModel.from_sku("GEN1_4T", profile=PRESET_PHASE2A_RTL_CALIBRATED)
        m_k2 = CaModel.from_sku("KV260_ITER1_K2", profile=PRESET_PHASE2A_RTL_CALIBRATED)

        # Locked Phase 2A-1 Verilator npu_top RTL measurements (live Vnpu_top + l2_runner PMU
        # CSU_PERF_CYCLE/PIPE_BUSY0..4, seed=17, max_stall=0, axi_check=1, 0 AXI violations) after
        # OPT-I2-01..05 + CONTRACT-ECO-21C-04 (4KB 4-slot diagonal IBUF_A = 8x32x128b, K_t <= 256)
        # and W4-2B software stack (OPT-I2-06 / L1-XBG, SW-ECO-01..03).
        mlp_rtl_baselines = [
            ("mlp_16x64x64_res", 16, 64, 64, 64, False, 744, (422, 55, 174, 176, 0), 1227, (774, 87, 318, 176, 0), True),
            ("mlp_13x48x48_tail", 13, 48, 32, 48, False, 509, (250, 46, 120, 116, 0), 689, (380, 59, 158, 116, 0), True),
            ("mlp_13x37x53_postrelu", 13, 37, 45, 53, True, 621, (285, 54, 153, 156, 0), 895, (482, 76, 218, 156, 0), True),
            ("mlp_32x128x128_res", 32, 128, 128, 128, False, 2358, (1414, 167, 606, 592, 0), 5176, (2758, 295, 2126, 592, 0), True),
            ("mlp_64x192x192_res", 64, 192, 192, 192, False, 6346, (4347, 1608, 3768, 1728, 0), 13551, (7426, 2248, 9606, 1718, 0), False),
        ]
        rel_errs: List[float] = []
        for name, m, di, dh, do, post_relu, rtl8, pb8, rtl2, pb2, expect_zero_l1c in mlp_rtl_baselines:
            w1, b1 = _det_w(di * dh, 11), _det_w(dh, 12)
            w2, b2 = _det_w(dh * do, 13), _det_w(do, 14)
            onnx_blob = build_mlp_2layer_onnx(
                m, di, dh, do, w1, b1, w2, b2, residual=(di == do), post_res_relu=post_relu, trans_b=True
            )
            npub_blob = compile_onnx_to_npub(onnx_blob, [{"X": _det_w(m * di, 15, scale=0.8)}])[0]
            meta = WorkloadMeta(name=name, effective_macs=m * di * dh + m * dh * do)

            ca8 = m_k8.simulate_npub(npub_blob, meta=meta)
            ca2 = m_k2.simulate_npub(npub_blob, meta=meta)
            rep8 = CaModel.calibrate_against_rtl(
                ca8, RtlPerfSnapshot("GEN1_4T", 8, rtl8, pb8), workload_name=f"{name}_k8", error_gate=0.10
            )
            rep2 = CaModel.calibrate_against_rtl(
                ca2, RtlPerfSnapshot("KV260_ITER1_K2", 2, rtl2, pb2), workload_name=f"{name}_k2", error_gate=0.10
            )
            rel_errs.extend([rep8.total_cycle_rel_error, rep2.total_cycle_rel_error])
            self.assertTrue(rep8.passed_15pct_gate, f"{name} K8 failed <=10%: err={rep8.total_cycle_rel_error:.3f}")
            self.assertTrue(rep2.passed_15pct_gate, f"{name} K2 failed <=10%: err={rep2.total_cycle_rel_error:.3f}")
            if expect_zero_l1c:
                self.assertEqual(ca8.l1.total_conflict_stall_cycles, 0)
                self.assertEqual(ca2.l1.total_conflict_stall_cycles, 0)
            else:
                # mlp_64x192x192_res exhibits real BG1/BG3 M4-vs-M0/M5 atomic group contention in RTL
                self.assertGreater(ca8.l1.total_conflict_stall_cycles, 0)
                self.assertGreater(ca2.l1.total_conflict_stall_cycles, 0)
        self.assertLessEqual(sum(rel_errs) / len(rel_errs), 0.05)

    def test_tc_ca_ut_17_roofline_and_hw_cost_primitives_parity(self) -> None:
        """TC-CA-UT-17: Verify roofline.py multi-SKU ceilings & hw_cost_primitives.py SSOT parity."""
        from sw.common.hw_cost_primitives import (
            MXU_DRAIN_LAT_CYC,
            MXU_FILL_LAT_CYC,
            MXU_PIPE_DRAIN_CYC,
            PPU_PIPE_DRAIN_CYC,
            VEC_LANE_WIDTH,
            estimate_ii_aux,
            estimate_t_aux_fix,
            estimate_t_mxu,
            estimate_t_ppu,
        )
        from verif.ca_model.roofline import compute_roofline

        # 1. Single-source constant parity between hw_cost_primitives.py and MicroarchTimingProfile
        prof = MicroarchTimingProfile()
        self.assertEqual(MXU_FILL_LAT_CYC, 4)
        self.assertEqual(MXU_DRAIN_LAT_CYC, 2)
        self.assertEqual(prof.mxu_pipe_drain_cycles, MXU_PIPE_DRAIN_CYC)
        self.assertEqual(prof.ppu_pipe_stages, PPU_PIPE_DRAIN_CYC)
        self.assertEqual(SkuHardwareConfig.from_sku("GEN1_4T").vec_lanes, VEC_LANE_WIDTH)

        # 2. Closed-form T_mxu exact parity between hw_cost_primitives.estimate_t_mxu and CaModel
        acc0 = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
        for sku_name, phys_k0 in (("GEN1_4T", 8), ("KV260_ITER1_K2", 2)):
            model = CaModel.from_sku(sku_name, profile=PRESET_ITER1_VERILATOR)
            for m_t, n_t, k_t, acc_en in ((1, 1, 8, 0), (4, 4, 8, 0), (4, 4, 8, 1), (4, 4, 32, 0)):
                insns = [
                    _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(m_t, n_t, k_t)),
                    _enc("MXU_GEMM", flags=(1 << 5) | (acc_en << 4), dst=acc0, src0=0x0000, src1=0x0800),
                    _enc("HALT", flags=1, dst=0),
                ]
                res = model.simulate_insns(insns)
                self.assertEqual(
                    res.pipe_busy[2],
                    estimate_t_mxu(m_t, n_t, k_t, phys_k0, acc_en),
                    f"T_mxu mismatch for {sku_name} ({m_t},{k_t},{n_t}) acc_en={acc_en}",
                )

        # 2b. Closed-form T_PPU,tgt exact parity with CaModel (incl. per_channel +2*n_t preload)
        ppu_model = CaModel.from_sku("GEN1_4T", profile=replace(PRESET_ITER1_VERILATOR, model_ifetch_axi=False))
        for m_t, n_t, bias_en, per_ch, exp_cyc in (
            (4, 4, False, False, 259),
            (4, 4, True, False, 267),
            (4, 4, False, True, 267),
            (4, 4, True, True, 275),
            (4, 3, True, False, 201),   # Linear(64,192,192) GEN1_4T baseline
            (4, 3, True, True, 207),    # Linear(64,192,192) GEN1_4T target (+6 cyc)
            (4, 2, True, False, 135),   # Linear(64,192,192) KV260_K2 baseline
            (4, 2, True, True, 139),    # Linear(64,192,192) KV260_K2 target (+4 cyc)
        ):
            self.assertEqual(estimate_t_ppu(m_t, n_t, bias_en=bias_en, per_channel=per_ch), exp_cyc)
            ppu_insns = [
                _cfg(CsrId.CSR_MXU_SHAPE, _mxu_shape(m_t, n_t, 8)),
                _cfg(CsrId.CSR_QUANT_0, _quant_csr(scale_or_addr=0x1820, zp_or_addr=0x1840, shift=8, gran=int(per_ch))),
                _enc("PPU_STORE", flags=(1 << 4) if bias_en else 0, dst=0x1000, src0=acc0, src1=0x1800 if bias_en else 0),
                _enc("HALT", flags=1, dst=0),
            ]
            self.assertEqual(ppu_model.simulate_insns(ppu_insns).pipe_busy[int(PipeId.PPU)], exp_cyc)

        # 2c. Closed-form T_aux_fix & II_aux anchors (p1_ca_model_lld.md Appendix C.2 & 3.2b §3.3)
        self.assertEqual(estimate_t_aux_fix(3, 32, bias_en=False, per_channel=False), 0)
        self.assertEqual(estimate_t_aux_fix(3, 32, bias_en=True, per_channel=False), 22)
        self.assertEqual(estimate_t_aux_fix(3, 32, bias_en=False, per_channel=True), 38)
        self.assertEqual(estimate_t_aux_fix(3, 32, bias_en=True, per_channel=True), 60)   # GEN1_4T: 22 + 19 + 19
        self.assertEqual(estimate_t_aux_fix(2, 16, bias_en=True, per_channel=True), 64)   # KV260_K2: 24 + 20 + 20
        self.assertEqual(estimate_ii_aux(4, 3, 1, 32, bias_en=True, per_channel=True, loop_order="MN"), 60)
        self.assertEqual(estimate_ii_aux(4, 3, 1, 32, bias_en=True, per_channel=True, loop_order="NM"), 0)
        self.assertEqual(
            estimate_ii_aux(4, 3, 1, 32, bias_en=True, per_channel=True, res_add_en=True, loop_order="NM"),
            112,
        )
        self.assertEqual(
            estimate_ii_aux(4, 3, 2, 32, bias_en=True, per_channel=True, res_add_en=True, loop_order="NM"),
            172,
        )
        with self.assertRaises(ValueError):
            estimate_ii_aux(4, 3, 1, 32, loop_order="INVALID")
        with self.assertRaises(ValueError):
            estimate_ii_aux(4, 3, 0, 32)

        # 3. Theoretical Roofline multi-SKU ceilings (GEN1_4T 128 Ops/B, GEN2_20T ~205 Ops/B, W4A8, FP16)
        rf_4t_mem = compute_roofline("GEN1_4T", "gemm_int8", (64, 192, 192), dtype="INT8")
        self.assertEqual(rf_4t_mem.bound_type, "MEMORY_BOUND")
        self.assertAlmostEqual(rf_4t_mem.arithmetic_intensity, 76.8, places=1)
        self.assertAlmostEqual(rf_4t_mem.memory_bound_cycles, 1920.0, places=1)

        rf_4t_comp = compute_roofline("GEN1_4T", "gemm_int8", (256, 512, 256), dtype="INT8")
        self.assertEqual(rf_4t_comp.bound_type, "COMPUTE_BOUND")

        rf_20t = compute_roofline("GEN2_20T", "gemm_int8", (512, 512, 512), dtype="INT8")
        # GEN2_20T: 4 cores * 2048 MAC * 2 = 16384 Ops/cyc; 100 GB/s @ 1.25 GHz = 80 B/cyc -> Ridge 204.8 Ops/B
        self.assertEqual(rf_20t.bound_type, "COMPUTE_BOUND")
        self.assertAlmostEqual(rf_20t.compute_bound_cycles, (2 * 512 * 512 * 512) / 16384.0, places=1)

        rf_w4a8 = compute_roofline("GEN1_4T", "gemm", (1, 4096, 4096), dtype="W4A8")
        # W4A8: act=1B (4096+4096), wgt=0.5B (8,388,608) -> total_bytes = 8,396,800
        self.assertEqual(rf_w4a8.total_bytes, 4096 + 8388608 + 4096)
        self.assertEqual(rf_w4a8.bound_type, "MEMORY_BOUND")

        rf_fp16 = compute_roofline("GEN1_4T", "gemm", (256, 512, 256), dtype="FP16")
        # FP16 halves MAC throughput (D_type=2) -> 2x compute_bound_cycles of INT8
        self.assertAlmostEqual(rf_fp16.compute_bound_cycles, 2.0 * rf_4t_comp.compute_bound_cycles, places=1)


if __name__ == "__main__":
    unittest.main()
