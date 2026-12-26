#!/usr/bin/env python3
"""Comprehensive unit tests for Bit-Exact PV Model & PVBackend IPC worker.

Design-Doc: verif/pv_model/p1_pv_model_lld.md, arch/specs/npu_isa_v1.md
Sections: §3.2, §4.2.3, §4.2.4, §4.2.5, §4.2.6, §4.2.7, §4.2.8, §4.3.2, §5.2, §6.2, §7.1, 附录 B
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import mmap
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sw.compiler.ir.npu_isa_v1 import (
    CSU_IRQ_BITS,
    CsrId,
    CsuMmio,
    DType,
    INSTRUCTIONS,
    ONCHIP_ADDR_MAP,
    PipeId,
)
from verif.pv_model.npu_pv_model import (
    AXI_RESP_SLVERR,
    CSU_CAP_MASK_LO_ITER1_VAL,
    CSU_CAP_MASK_LO_VAL,
    CSU_ISA_VER_VAL,
    CSU_SKU_GEOM_VAL,
    CoreState,
    ITER1_P1_MNEMONICS,
    NPU_ERR_HW_FAULT,
    NPU_ERR_TIMEOUT,
    NPU_OK,
    PHASE2A2_VISION_MNEMONICS,
    PVModel,
    PvConfig,
    PvMemoryModel,
    fp16_scale_to_step_q16,
    fp16_to_int,
    fp32_to_fp16_bits,
    int33_to_fp32_rne_bits,
    int_to_fp16_bits,
    ppu_elem_fp16,
    ppu_elem_int8,
    ppu_elem_uint8,
    shift_round_signed,
)
from verif.pv_model.pv_worker import (
    MSG_QUERY_CAPS,
    MSG_SHUTDOWN,
    MSG_SOFT_RESET,
    MSG_SUBMIT_JOB,
    RSP_FLAG,
)


def enc(mnemonic: str, flags: int = 0, dst: int = 0, src0: int = 0, src1: int = 0) -> int:
    cls_id, op, _, _ = INSTRUCTIONS[mnemonic]
    return (
        ((cls_id & 0xF) << 60)
        | ((op & 0x3F) << 54)
        | ((flags & 0x3F) << 48)
        | ((dst & 0xFFFF) << 32)
        | ((src0 & 0xFFFF) << 16)
        | (src1 & 0xFFFF)
    )


def enc_cfg(csr_id: int, imm48: int) -> int:
    cls_id, op, _, _ = INSTRUCTIONS["CFG_SETI"]
    return (
        ((cls_id & 0xF) << 60)
        | ((op & 0x3F) << 54)
        | ((csr_id & 0x3F) << 48)
        | (imm48 & 0xFFFF_FFFF_FFFF)
    )


def pack_prog(words: list[int]) -> bytes:
    return b"".join(w.to_bytes(8, "little") for w in words)


def pack_fractal_b_int8(b_mat: list[list[int]]) -> bytes:
    """Pack [K, N] INT8 (K%8==0, N%16==0) into canonical fractal (k_t, n_t, 8, 16)."""
    k_len = len(b_mat)
    n_len = len(b_mat[0])
    k_tiles = k_len // 8
    n_tiles = n_len // 16
    out = bytearray()
    for k_t in range(k_tiles):
        for n_t in range(n_tiles):
            for k0 in range(8):
                for n0 in range(16):
                    out.append(b_mat[k_t * 8 + k0][n_t * 16 + n0] & 0xFF)
    return bytes(out)


class TestPvModel(unittest.TestCase):
    def test_csu_identity_and_mmio(self) -> None:
        pv = PVModel()
        self.assertEqual(pv.mmio_read32(int(CsuMmio.CSU_ISA_VER)), CSU_ISA_VER_VAL)
        self.assertEqual(pv.mmio_read32(int(CsuMmio.CSU_CAP_MASK_LO)), CSU_CAP_MASK_LO_VAL)
        self.assertEqual(pv.mmio_read32(int(CsuMmio.CSU_CAP_MASK_HI)), 0)
        self.assertEqual(pv.mmio_read32(int(CsuMmio.CSU_SKU_GEOM)), CSU_SKU_GEOM_VAL)

        # RO protection
        pv.mmio_write32(int(CsuMmio.CSU_ISA_VER), 0xDEAD_BEEF)
        self.assertEqual(pv.mmio_read32(int(CsuMmio.CSU_ISA_VER)), CSU_ISA_VER_VAL)

        # 48-bit EXT_BASE roundtrip >4GB
        addr48 = 0x000A_BEEF_1234_5640 & 0xFFFF_FFFF_FFFF
        pv.mmio_write32(int(CsuMmio.CSU_EXT_BASE0_LO), addr48 & 0xFFFF_FFFF)
        pv.mmio_write32(int(CsuMmio.CSU_EXT_BASE0_HI), (addr48 >> 32) & 0xFFFF)
        lo = pv.mmio_read32(int(CsuMmio.CSU_EXT_BASE0_LO))
        hi = pv.mmio_read32(int(CsuMmio.CSU_EXT_BASE0_HI))
        self.assertEqual((hi << 32) | lo, addr48)

    def test_rne_and_rtz_halfway_ties(self) -> None:
        # shift=1 (divisor 2): check all 4 tie-to-even quadrants
        self.assertEqual(shift_round_signed(+1, 1, 0), 0)   # +0.5 -> 0 (even)
        self.assertEqual(shift_round_signed(+3, 1, 0), +2)  # +1.5 -> +2 (even)
        self.assertEqual(shift_round_signed(+5, 1, 0), +2)  # +2.5 -> +2 (even)
        self.assertEqual(shift_round_signed(+7, 1, 0), +4)  # +3.5 -> +4 (even)
        self.assertEqual(shift_round_signed(-1, 1, 0), 0)   # -0.5 -> 0 (even)
        self.assertEqual(shift_round_signed(-3, 1, 0), -2)  # -1.5 -> -2 (even)
        self.assertEqual(shift_round_signed(-5, 1, 0), -2)  # -2.5 -> -2 (even)
        self.assertEqual(shift_round_signed(-7, 1, 0), -4)  # -3.5 -> -4 (even)
        # RTZ truncates toward zero
        self.assertEqual(shift_round_signed(+3, 1, 1), +1)
        self.assertEqual(shift_round_signed(-3, 1, 1), -1)
        # shift=0 passthrough
        self.assertEqual(shift_round_signed(-1234567, 0, 0), -1234567)

    def test_ppu_stage_order_act_before_resadd(self) -> None:
        # q = -10, RELU(zp=0) -> 0, then + res(-5) = -5 (Option A: Act before ResAdd)
        self.assertEqual(
            ppu_elem_int8(-10, 0, 1, 0, 0, 0, 1, -128, 127, True, -5),
            -5,
        )
        # q = -10, RELU(zp=0) -> 0, then + res(+120) = +120
        self.assertEqual(
            ppu_elem_int8(-10, 0, 1, 0, 0, 0, 1, -128, 127, True, 120),
            120,
        )
        # Final INT8 saturation
        self.assertEqual(
            ppu_elem_int8(100, 0, 1, 0, 0, 0, 0, -128, 127, True, 50),
            127,
        )
        self.assertEqual(
            ppu_elem_int8(-100, 0, 1, 0, 0, 0, 0, -128, 127, True, -50),
            -128,
        )

    def test_end_to_end_gemm_bias_relu_res_gt4gb(self) -> None:
        """Full 16x64 x 64x16 INT8 GEMM + Bias + PerChannel(l1_zp_addr=0x0000) + ReLU + Residual @ >4GB."""
        ddr = PvMemoryModel()
        base_w = 0x0001_0000_0000  # > 4GB!
        base_in = 0x0002_0000_0000
        base_out = 0x0003_0000_0000
        cmd_addr = 0x0001_8000_0000  # 64B aligned, > 4GB!

        a_mat = [[((m * 3 - k) % 17) - 8 for k in range(64)] for m in range(16)]
        b_mat = [[((k * 5 + n * 2) % 15) - 7 for n in range(16)] for k in range(64)]
        bias = [(n - 8) * 100 for n in range(16)]
        scales = [128 + n * 4 for n in range(16)]
        zps = [(n % 5) - 2 for n in range(16)]  # Non-zero ZPs placed at L1 addr 0x0000!
        res_mat = [[((m + n) % 9) - 4 for n in range(16)] for m in range(16)]

        # Pack DDR buffers
        a_bytes = bytes(x & 0xFF for row in a_mat for x in row)
        b_bytes = pack_fractal_b_int8(b_mat)
        bias_bytes = struct.pack("<16i", *bias)
        scale_bytes = struct.pack("<16H", *scales)
        zp_bytes = struct.pack("<16h", *zps)
        res_bytes = bytes(x & 0xFF for row in res_mat for x in row)

        ddr.write_bytes(base_in + 0, a_bytes)
        ddr.write_bytes(base_in + 4096, res_bytes)
        ddr.write_bytes(base_w + 0, b_bytes)
        ddr.write_bytes(base_w + 2048, bias_bytes)
        ddr.write_bytes(base_w + 2560, scale_bytes)
        ddr.write_bytes(base_w + 2624, zp_bytes)

        # L1 map: zp=0x0000 (tests no special-casing of 0x0000!), a=0x0010, b=0x0800, out=0x1000, res=0x1800, bias=0x1820, scale=0x1830
        l1_zp = 0x0000
        l1_a = 0x0010
        l1_b = 0x0800
        l1_out = 0x1000
        l1_res = 0x1800
        l1_bias = 0x1820
        l1_scale = 0x1830
        acc0 = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]

        prog = [
            # Load ZP into L1 0x0000 (1 row, 32B)
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("TMA_LOAD_2D", flags=0, dst=l1_zp, src0=0, src1=2624),
            # Load Scale into l1_scale (1 row, 32B)
            enc("TMA_LOAD_2D", flags=0, dst=l1_scale, src0=0, src1=2560),
            # Load Bias (1 row, 64B = 2 lines)
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (64 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (64 << 16) | 2),
            enc("TMA_LOAD_2D", flags=0, dst=l1_bias, src0=0, src1=2048),
            # Load A (16 rows x 64B, stride 2 lines)
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (16 << 32) | (64 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (64 << 16) | 2),
            enc("TMA_LOAD_2D", flags=4, dst=l1_a, src0=0, src1=0),
            # Load B fractal (8 blocks x 128B, stride 4 lines)
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (8 << 32) | (128 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4),
            enc("TMA_LOAD_2D", flags=0, dst=l1_b, src0=0, src1=0),
            # Load Res (16 rows x 16B, stride 1 line)
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (16 << 32) | (16 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (16 << 16) | 1),
            enc("TMA_LOAD_2D", flags=4, dst=l1_res, src0=0, src1=4096),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            # MXU_GEMM: M_tiles=1, N_tiles=1, K_tiles=8
            enc_cfg(int(CsrId.CSR_MXU_SHAPE), (1 << 28) | (1 << 14) | 8),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
            enc("MXU_GEMM", flags=(1 << 5) | int(DType.INT8), dst=acc0, src0=l1_a, src1=l1_b),
            enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1),
            # PPU_STORE: gran=1 (PerChannel), shift=10, l1_scale, l1_zp=0x0000, RELU + ResAdd
            enc_cfg(int(CsrId.CSR_QUANT_0), (1 << 40) | (10 << 32) | (l1_scale << 16) | l1_zp),
            enc_cfg(int(CsrId.CSR_POSTOP_0), (1 << 37) | (0 << 35) | (1 << 32) | (127 << 16) | (0xFF80)),
            enc_cfg(int(CsrId.CSR_PPU_ATTR), (l1_res << 32) | (0 << 16) | (0 << 12) | (0 << 2) | 0),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=1 << 1),
            enc("PPU_STORE", flags=(1 << 4) | int(DType.INT8), dst=l1_out, src0=acc0, src1=l1_bias),
            enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 2),
            # TMA_STORE_2D -> base_out (slot 5)
            enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (16 << 32) | (16 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (16 << 16) | 1),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 2),
            enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=l1_out),
            enc("HALT", flags=1, dst=0x42),
        ]
        cmd_bytes = pack_prog(prog)
        ddr.write_bytes(cmd_addr, cmd_bytes)

        pv = PVModel()
        ext_bases = [base_w, 0, 0, 0, base_in, base_out, 0, 0]
        res = pv.run_job(ddr, cmd_addr, len(cmd_bytes), ext_bases)
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(res.comp_code, 0x42)
        self.assertEqual(res.irq_status, 1 << CSU_IRQ_BITS["ALL_DONE"])
        self.assertEqual(pv.core.evt, [0] * 16)

        actual = ddr.read_bytes(base_out, 16 * 16)
        expected = bytearray()
        for m in range(16):
            for n in range(16):
                acc = sum(a_mat[m][k] * b_mat[k][n] for k in range(64))
                val = ppu_elem_int8(acc, bias[n], scales[n], 10, zps[n], 0, 1, -128, 127, True, res_mat[m][n])
                expected.append(val & 0xFF)
        self.assertEqual(actual, bytes(expected))

    def test_nested_loop_agu_reset_on_exit_and_step_order(self) -> None:
        """Verify #23 P1-1 (LOOP_BEGIN snapshots init_saved) and #22 P2-2 (AGU_STEP before AGU_INIT)."""
        ddr = PvMemoryModel()
        cmd_addr = 0x1000
        out_addr = 0x2000
        # Populate 16 lines in L1 via DDR (each line i filled with byte i)
        in_addr = 0x4000
        ddr.write_bytes(in_addr, b"".join(bytes([i]) * 32 for i in range(16)))

        # Outer loop (lvl=1, cnt=2): AGU0 steps +4 lines/outer;
        # Inner loop (lvl=0, cnt=3): AGU0 steps +1 line/inner, reset_on_exit=1 at lvl=0!
        # Expected copied lines from AGU0: [0, 1, 2] then reset to 0 +4 -> [4, 5, 6]
        prog = [
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (16 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 0),
            # AGU_STEP intentionally BEFORE AGU_INIT (#22 P2-2)!
            enc("AGU_STEP", flags=(0 << 3) | 0, dst=0, src0=1),  # slot=0, lvl=0, step=+1
            enc("AGU_STEP", flags=(1 << 3) | 0, dst=0, src0=4),  # slot=0, lvl=1, step=+4
            enc("AGU_INIT", flags=(1 << 4) | (1 << 3) | 0, dst=0, src0=0x0000, src1=(0 << 4) | 0),  # L1, rst_on_exit@lvl0
            enc("AGU_INIT", flags=(1 << 3) | 1, dst=0, src0=0x0100, src1=0),  # slot=1 dst cursor @0x0100
            enc("AGU_STEP", flags=(0 << 3) | 1, dst=0, src0=1),
            enc("AGU_STEP", flags=(1 << 3) | 1, dst=0, src0=1),
            enc("LOOP_BEGIN", flags=1, dst=2, src0=5),   # outer lvl=1, cnt=2
            enc("LOOP_BEGIN", flags=0, dst=3, src0=2),   # inner lvl=0, cnt=3 -> snapshots init_saved!
            enc("TMA_COPY_L1", flags=0, dst=0xEF01, src0=0xEF00, src1=1),
            enc("LOOP_END", flags=0, dst=0b11),          # update AGU0 & AGU1 (on exit AGU0 resets to outer base!)
            enc("LOOP_END", flags=1, dst=0b11),          # step AGU0 += 4, AGU1 += 1
            # Store 6 copied lines (0x0100..0x0105) -> out_addr
            enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (6 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (32 << 16) | 1),
            enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=0x0100),
            enc("HALT", flags=1, dst=0),
        ]
        cmd_bytes = pack_prog(prog)
        ddr.write_bytes(cmd_addr, cmd_bytes)
        pv = PVModel()
        res = pv.run_job(ddr, cmd_addr, len(cmd_bytes), [0, 0, 0, 0, in_addr, out_addr, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        got_first_bytes = [ddr.read_bytes(out_addr + i * 32, 1)[0] for i in range(6)]
        self.assertEqual(got_first_bytes, [0, 1, 2, 4, 5, 6])

        # SW-ECO-02: All 6 cross-BG pp_xor pairs + 180-deg out-of-phase BG1<->BG2 (pp_xor=0x1800) ping-pong
        bg_bases = (0x0000, 0x0800, 0x1000, 0x1800)
        for i in range(4):
            for j in range(i + 1, 4):
                a_lo, b_lo = bg_bases[i] + 0x0010, bg_bases[j] + 0x0010
                pp_xor = a_lo ^ b_lo
                # Non-aliasing invariant: (a ^ (a + L - 1)) < (pp_xor & -pp_xor) for L=16 lines
                self.assertLess(a_lo ^ (a_lo + 15), pp_xor & -pp_xor)
                self.assertEqual(a_lo ^ pp_xor, b_lo)
                self.assertEqual(b_lo ^ pp_xor, a_lo)

        # Live 4-iteration 180-deg out-of-phase producer (AGU0 @ BG1=0x0810) / consumer (AGU1 @ BG2=0x1010)
        # with pp_xor=0x1800: iter0 loads BG1->stores BG2 (preloaded seed 0xF0), iter1 loads BG2->stores BG1, etc.
        ddr_pp = PvMemoryModel()
        ddr_pp.write_bytes(in_addr + 0, bytes([0xF0] * 32))  # initial BG2 seed
        for it in range(4):
            ddr_pp.write_bytes(in_addr + 32 * (it + 1), bytes([0x10 + it] * 32))
        prog_pp = [
            # Pre-seed BG2 (0x1010) with 0xF0
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("TMA_LOAD_2D", flags=4, dst=0x1010, src0=0, src1=0),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 0),
            # AGU0: L1 producer @ BG1 0x0810, pp_xor=0x1800, pp_lvl_mask=0b0001
            enc("AGU_INIT", flags=(1 << 3) | 0, dst=0x1800, src0=0x0810, src1=0x01),
            # AGU1: L1 consumer @ BG2 0x1010 (180-deg out-of-phase!), pp_xor=0x1800, pp_lvl_mask=0b0001
            enc("AGU_INIT", flags=(1 << 3) | 1, dst=0x1800, src0=0x1010, src1=0x01),
            # AGU2: EXT input cursor (+32B/iter starting at +32B); AGU3: EXT output cursor (+32B/iter)
            enc("AGU_INIT", flags=2, dst=0, src0=32, src1=0),
            enc("AGU_STEP", flags=(0 << 3) | 2, dst=0, src0=32),
            enc("AGU_INIT", flags=3, dst=0, src0=0, src1=0),
            enc("AGU_STEP", flags=(0 << 3) | 3, dst=0, src0=32),
            enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (1 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (32 << 16) | 1),
            enc("LOOP_BEGIN", flags=0, dst=4, src0=5),
            enc("TMA_LOAD_2D", flags=(1 << 3) | 4, dst=0xEF00, src0=0xEF02, src1=0),
            enc("TMA_STORE_2D", flags=(1 << 3) | 5, dst=0xEF03, src0=0, src1=0xEF01),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 1),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 1),
            enc("LOOP_END", flags=0, dst=0b1111),
            # Epilogue: LOOP_END does not flip/step on exit, so AGU0 holds iter3 (0x13 @ BG2=0x1010)
            enc("TMA_STORE_2D", flags=5, dst=0, src0=128, src1=0xEF00),
            enc("HALT", flags=1, dst=0x52),
        ]
        cmd_pp = pack_prog(prog_pp)
        ddr_pp.write_bytes(cmd_addr, cmd_pp)
        res_pp = pv.run_job(ddr_pp, cmd_addr, len(cmd_pp), [0, 0, 0, 0, in_addr, out_addr, 0, 0])
        self.assertEqual(res_pp.status, NPU_OK)
        self.assertEqual([ddr_pp.read_bytes(out_addr + i * 32, 1)[0] for i in range(5)], [0xF0, 0x10, 0x11, 0x12, 0x13])

    def test_tma_copy_l1_2d_tail_masking_and_vec_p1_ops(self) -> None:
        """Verify #23 P1-3 (VEC row_stride=0), P1-4 (row_bcast_en=1), P1-5 (TMA_COPY_L1 tail wstrb)."""
        ddr = PvMemoryModel()
        cmd_addr = 0x1000
        in_addr = 0x2000
        out_addr = 0x3000

        # Prepare 2 rows x 32B source (bytes 0..31) + sentinel 0xA5 in destination
        src_data = bytes(range(1, 33)) + bytes(range(33, 65))
        sentinel = bytes([0xA5] * 64)
        bcast_vec = bytes([10, 20]) + bytes(30)  # row0 += 10, row1 += 20
        ddr.write_bytes(in_addr + 0, src_data)
        ddr.write_bytes(in_addr + 64, sentinel)
        ddr.write_bytes(in_addr + 128, bcast_vec)

        prog = [
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (2 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0),
            enc("TMA_LOAD_2D", flags=4, dst=0x0010, src0=0, src1=64),  # fill dst with 0xA5
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (32 << 16)),
            enc("TMA_LOAD_2D", flags=4, dst=0x0020, src0=0, src1=128),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 0),
            # TMA_COPY_L1 2D: 2 rows x 13B -> 0x0010 (bytes 13..31 must stay 0xA5!)
            enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (2 << 32) | (13 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), 1),
            enc("TMA_COPY_L1", flags=1, dst=0x0010, src0=0x0000, src1=1),
            enc("SET_EVENT", flags=int(PipeId.TMA_ST), dst=1 << 1),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.VEC), dst=1 << 1),
            # VEC_ADD INT8 sat_en=1, row_bcast_en=1, rows=2, vec_len=13, row_stride_lines=0 (default=1!)
            enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 47) | (2 << 32) | (13 << 16) | 0),
            enc("VEC_ADD", flags=(1 << 5) | int(DType.INT8), dst=0x0010, src0=0x0010, src1=0x0020),
            enc("SET_EVENT", flags=int(PipeId.VEC), dst=1 << 2),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 2),
            enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (2 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (32 << 16) | 1),
            enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=0x0010),
            enc("HALT", flags=1, dst=0),
        ]
        cmd_bytes = pack_prog(prog)
        ddr.write_bytes(cmd_addr, cmd_bytes)
        pv = PVModel()
        res = pv.run_job(ddr, cmd_addr, len(cmd_bytes), [0, 0, 0, 0, in_addr, out_addr, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        out = ddr.read_bytes(out_addr, 64)
        # Row 0: [1..13] + 10 = [11..23], tail [13..31] == 0xA5
        self.assertEqual(list(out[0:13]), [i + 10 for i in range(1, 14)])
        self.assertEqual(out[13:32], bytes([0xA5] * 19))
        # Row 1: [33..45] + 20 = [53..65], tail [13..31] == 0xA5
        self.assertEqual(list(out[32:45]), [i + 20 for i in range(33, 46)])
        self.assertEqual(out[45:64], bytes([0xA5] * 19))

        # SW-ECO-03: TMA_LOAD_2D zero_pad_en=1 fills tail with pad_val=act_zp (-20 = 0xEC),
        # while zero_pad_en=0 preserves existing L1 tail sentinel (0xA5).
        prog_zp = [
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (2 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("TMA_LOAD_2D", flags=4, dst=0x0030, src0=0, src1=64),  # fill 0x0030..0x0031 with 0xA5
            # Load 13B with zpad=1, pad_val=0xEC (-20) -> 0x0030
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (13 << 16) | 0xEC),
            enc("TMA_LOAD_2D", flags=(1 << 5) | 4, dst=0x0030, src0=0, src1=0),
            # Load 13B with zpad=0 -> 0x0031 (tail [13..31] must stay 0xA5)
            enc("TMA_LOAD_2D", flags=4, dst=0x0031, src0=0, src1=0),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 0),
            enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (2 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (32 << 16) | 1),
            enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=0x0030),
            enc("HALT", flags=1, dst=0),
        ]
        cmd_zp = pack_prog(prog_zp)
        ddr.write_bytes(cmd_addr, cmd_zp)
        res_zp = pv.run_job(ddr, cmd_addr, len(cmd_zp), [0, 0, 0, 0, in_addr, out_addr + 256, 0, 0])
        self.assertEqual(res_zp.status, NPU_OK)
        out_zp = ddr.read_bytes(out_addr + 256, 64)
        self.assertEqual(list(out_zp[0:13]), list(range(1, 14)))
        self.assertEqual(out_zp[13:32], bytes([0xEC] * 19))
        self.assertEqual(list(out_zp[32:45]), list(range(1, 14)))
        self.assertEqual(out_zp[45:64], bytes([0xA5] * 19))

    def test_all_fault_irqs_and_doorbell_csr_reset(self) -> None:
        """Verify all 6 error IRQs + #23 P0-4 decode-time faults + P0-5 Doorbell CSR reset."""
        pv = PVModel()
        cmd_addr = 0x1000

        def run_words(words: list[int], ddr: PvMemoryModel | None = None):
            mem = ddr or PvMemoryModel()
            blob = pack_prog(words)
            mem.write_bytes(cmd_addr, blob)
            return pv.run_job(mem, cmd_addr, len(blob), [0] * 8, max_steps=200)

        # 1. ILLEGAL_INSN: CFG_SETI writing G0, shift_amt=48, gemv_fold=1, bcast_en=1,
        #    PPU out_dtype=0x4(Q15), NOP rsvd!=0, MOVI S0, VEC_ADD scalar OOB (fault_pc == 0),
        #    plus PPU_STORE bidirectional scale_is_fp16=1+shift=1 fault (fault_pc == 1, aligned w/ RTL & CA)
        for bad_word in [
            enc_cfg(int(CsrId.CSR_EXT_BASE_0), 0),
            enc_cfg(int(CsrId.CSR_QUANT_0), 48 << 32),
            enc_cfg(int(CsrId.CSR_MXU_SHAPE), 1 << 46),  # gemv_fold=1
            enc("TMA_LOAD_2D", flags=(1 << 4), dst=0, src0=0, src1=0),  # bcast_en=1
            enc("PPU_STORE", flags=int(DType.Q15), dst=0, src0=0xC000, src1=0),  # 0x4 (Q15) rejected
            enc("NOP", flags=0, dst=0, src0=0, src1=1),  # non-zero rsvd
            enc("MOVI", flags=0, dst=0xF000, src0=0, src1=1),  # write S0 RO
            enc("VEC_ADD", flags=(1 << 4) | int(DType.INT8), dst=0, src0=0, src1=0x0010),  # src1_scalar OOB
        ]:
            r = run_words([bad_word, enc("HALT", flags=1)])
            self.assertEqual(r.status, NPU_ERR_HW_FAULT)
            self.assertEqual(r.irq_status, 1 << CSU_IRQ_BITS["ILLEGAL_INSN"])
            self.assertEqual(r.fault_pc, 0)

        # Phase 2A-2: scale_is_fp16=1 + shift_amt!=0 is checked at PPU_STORE (fault_pc == 1)
        r_fp_sh = run_words([
            enc_cfg(int(CsrId.CSR_QUANT_0), (1 << 42) | (1 << 32)),
            enc("PPU_STORE", flags=int(DType.FP16), dst=0, src0=0xC000, src1=0),
            enc("HALT", flags=1),
        ])
        self.assertEqual(r_fp_sh.status, NPU_ERR_HW_FAULT)
        self.assertEqual(r_fp_sh.irq_status, 1 << CSU_IRQ_BITS["ILLEGAL_INSN"])
        self.assertEqual(r_fp_sh.fault_pc, 1)

        # Iter-1 compat gate also rejects bare scale_is_fp16=1 even when shift_amt==0
        pv_i1 = PVModel(PvConfig(iter1_p1_profile=True))
        mem_i1 = PvMemoryModel()
        blob_i1 = pack_prog([enc_cfg(int(CsrId.CSR_QUANT_0), 1 << 42), enc("HALT", flags=1)])
        mem_i1.write_bytes(cmd_addr, blob_i1)
        r_i1 = pv_i1.run_job(mem_i1, cmd_addr, len(blob_i1), [0] * 8)
        self.assertEqual(r_i1.status, NPU_ERR_HW_FAULT)
        self.assertEqual(r_i1.irq_status, 1 << CSU_IRQ_BITS["ILLEGAL_INSN"])
        self.assertEqual(r_i1.fault_pc, 0)

        # 2. L1_OOB (incl. 17-bit non-wraparound 0xFFFF / 0xFFE1 / large vlen / row_stride wrap, zero partial dirty write)
        for oob_prog in [
            [
                enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (32 << 16)),
                enc("TMA_LOAD_2D", flags=0, dst=0x2000, src0=0, src1=0),
                enc("HALT", flags=1),
            ],
            [
                enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (64 << 16)),
                enc("TMA_LOAD_2D", flags=0, dst=0xFFFF, src0=0, src1=0),
                enc("HALT", flags=1),
            ],
            [
                enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (0xFFE1 << 16)),
                enc("TMA_LOAD_2D", flags=0, dst=0x1900, src0=0, src1=0),
                enc("HALT", flags=1),
            ],
            [
                enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (0xFFFF << 16)),
                enc("TMA_LOAD_2D", flags=0, dst=0x1900, src0=0, src1=0),
                enc("HALT", flags=1),
            ],
            [
                enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (1 << 32) | (0xFFFF << 16)),
                enc("TMA_STORE_2D", flags=0, dst=0, src0=0, src1=0x1900),
                enc("HALT", flags=1),
            ],
            [
                enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (1 << 32) | (0xFFFF << 16)),
                enc("TMA_COPY_L1", flags=1, dst=0x1900, src0=0x0000, src1=1),
                enc("HALT", flags=1),
            ],
            [
                enc_cfg(int(CsrId.CSR_MXU_SHAPE), (1 << 28) | (1 << 14) | 1),
                enc("MXU_GEMM", flags=(1 << 5) | int(DType.INT8), dst=0xC000, src0=0xFFFF, src1=0x0800),
                enc("HALT", flags=1),
            ],
        ]:
            r = run_words(oob_prog)
            self.assertEqual(r.irq_status, 1 << CSU_IRQ_BITS["L1_OOB"])

        # Vector 17-bit non-wraparound OOB pre-check (INT8 vlen=65505, INT32 vlen=16384, row_stride wrap) + zero dirty write
        for vec_shape, vec_flags, v_dst, v_s0, v_s1 in [
            ((1 << 32) | (0xFFE1 << 16) | 0, (1 << 5) | int(DType.INT8), 0x1900, 0x0000, 0x0000),
            ((1 << 32) | (16384 << 16) | 0, (1 << 5) | int(DType.INT32), 0x1900, 0x0000, 0x0000),
            ((2 << 32) | (32 << 16) | 0xF000, (1 << 5) | int(DType.INT8), 0x1000, 0x0000, 0x0000),
        ]:
            pv.core.l1[v_dst * 32 : (v_dst + 1) * 32] = bytes([0xEE] * 32)
            r = run_words([
                enc_cfg(int(CsrId.CSR_VEC_SHAPE), vec_shape),
                enc("VEC_ADD", flags=vec_flags, dst=v_dst, src0=v_s0, src1=v_s1),
                enc("HALT", flags=1),
            ])
            self.assertEqual(r.irq_status, 1 << CSU_IRQ_BITS["L1_OOB"])
            self.assertEqual(bytes(pv.core.l1[v_dst * 32 : (v_dst + 1) * 32]), bytes([0xEE] * 32))

        # 3. AXI_BUS_ERR
        fault_ddr = PvMemoryModel(fault_ranges=[(0x5000, 0x5100, AXI_RESP_SLVERR)])
        r = run_words([
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (32 << 16)),
            enc("TMA_LOAD_2D", flags=0, dst=0x0000, src0=0, src1=0x5000),
            enc("HALT", flags=1),
        ], fault_ddr)
        self.assertEqual(r.irq_status, 1 << CSU_IRQ_BITS["AXI_BUS_ERR"])

        # 4. SW-ECO-01: Symmetric EVT[0..15] incl. EVT[15] (15 SET+WAIT succeeds; 16th SET -> EVENT_OVF)
        r = run_words(
            [enc("SET_EVENT", flags=0, dst=1 << 15)] * 15
            + [enc("WAIT_EVENT", flags=(1 << 3) | 1, dst=1 << 15)] * 15
            + [enc("HALT", flags=1)]
        )
        self.assertEqual(r.status, NPU_OK)
        self.assertEqual(pv.core.evt, [0] * 16)
        for ev_slot in (0, 15):
            r = run_words([enc("SET_EVENT", flags=0, dst=1 << ev_slot)] * 16 + [enc("HALT", flags=1)])
            self.assertEqual(r.irq_status, 1 << CSU_IRQ_BITS["EVENT_OVF"])

        # 5. LOOP_STACK_ERR (orphan LOOP_END)
        r = run_words([enc("LOOP_END", flags=0, dst=0), enc("HALT", flags=1)])
        self.assertEqual(r.irq_status, 1 << CSU_IRQ_BITS["LOOP_STACK_ERR"])

        # 6. WDT_TIMEOUT (deadlock WAIT_EVENT with no SET_EVENT)
        r = run_words([enc("WAIT_EVENT", flags=(1 << 3) | 0, dst=1 << 0), enc("HALT", flags=1)])
        self.assertEqual(r.status, NPU_ERR_TIMEOUT)
        self.assertEqual(r.irq_status, 1 << CSU_IRQ_BITS["WDT_TIMEOUT"])

        # 7. Doorbell Shadow CSR reset (#23 P0-5): CSR_POSTOP_0 resets to 0x0000_007F_FF80,
        #    and CSR_TMA_LD_AUX0..2 (0x1B..0x1D) reset to 0.
        pv.core.csr[int(CsrId.CSR_POSTOP_0)] = 0x1234
        pv.core.csr[int(CsrId.CSR_TMA_LD_AUX0)] = 0xAAAA
        pv.core.csr[int(CsrId.CSR_TMA_LD_AUX1)] = 0xBBBB
        pv.core.csr[int(CsrId.CSR_TMA_LD_AUX2)] = 0xCCCC
        r = run_words([enc("NOP"), enc("HALT", flags=1)])
        self.assertEqual(r.status, NPU_OK)
        self.assertEqual(pv.core.csr[int(CsrId.CSR_POSTOP_0)], 0x0000_007F_FF80)
        self.assertEqual(pv.core.csr[int(CsrId.CSR_MXU_SHAPE)], 0)
        self.assertEqual(pv.core.csr[int(CsrId.CSR_TMA_LD_AUX0)], 0)
        self.assertEqual(pv.core.csr[int(CsrId.CSR_TMA_LD_AUX1)], 0)
        self.assertEqual(pv.core.csr[int(CsrId.CSR_TMA_LD_AUX2)], 0)

    def test_pv_worker_ipc_roundtrip(self) -> None:
        """Live subprocess test of verif/pv_model/pv_worker.py matching #23 P0-1 verbatim."""
        shm_size = 65536
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            shm_path = tf.name
            tf.truncate(shm_size)

        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(_REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"),
                    "--shm",
                    shm_path,
                    "--shm-size",
                    str(shm_size),
                    "--iter1-p1",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            assert proc.stdin is not None and proc.stdout is not None

            def rpc(msg_type: int, payload: bytes) -> tuple[int, bytes]:
                proc.stdin.write(struct.pack("<II", msg_type, len(payload)) + payload)
                proc.stdin.flush()
                hdr = proc.stdout.read(8)
                self.assertEqual(len(hdr), 8)
                rt, rl = struct.unpack("<II", hdr)
                self.assertEqual(rt, msg_type | RSP_FLAG)
                body = proc.stdout.read(rl)
                self.assertEqual(len(body), rl)
                return rt, body

            # 1. QUERY_CAPS
            _, body = rpc(MSG_QUERY_CAPS, b"")
            st, isa_ver, cap_mask, sku_geom, ncores, l1_kb, l2_kb = struct.unpack("<iIQIIII", body)
            self.assertEqual(st, NPU_OK)
            self.assertEqual(isa_ver, CSU_ISA_VER_VAL)
            self.assertEqual(cap_mask, CSU_CAP_MASK_LO_VAL)
            self.assertEqual(sku_geom, CSU_SKU_GEOM_VAL)
            self.assertEqual((ncores, l1_kb, l2_kb), (1, 256, 0))

            # 2. Write NOP + HALT into shared mmap at offset 0 mapped to >4GB paddr
            cmd_paddr = 0x0001_0000_0000
            cmd_bytes = pack_prog([enc("NOP"), enc("HALT", flags=1, dst=0x77)])
            with open(shm_path, "r+b") as f:
                mm = mmap.mmap(f.fileno(), shm_size)
                mm[0 : len(cmd_bytes)] = cmd_bytes
                mm.close()

            job_payload = struct.pack(
                "<IQII8QI",
                1,
                cmd_paddr,
                len(cmd_bytes),
                1000,
                0, 0, 0, 0, 0, 0, 0, 0,
                1,
            ) + struct.pack("<QQQ", cmd_paddr, 4096, 0)
            _, body = rpc(MSG_SUBMIT_JOB, job_payload)
            res = struct.unpack("<iQ5IIII", body)
            self.assertEqual(res[0], NPU_OK)
            self.assertGreater(res[1], 0)
            self.assertEqual(res[7], 0x77)
            self.assertEqual(res[8], 1)

            # 3. SOFT_RESET (0x8000_0000 = GLOBAL_RST)
            _, body = rpc(MSG_SOFT_RESET, struct.pack("<I", 0x8000_0000))
            self.assertEqual(struct.unpack("<i", body)[0], NPU_OK)

            # 4. SHUTDOWN
            _, body = rpc(MSG_SHUTDOWN, b"")
            self.assertEqual(struct.unpack("<i", body)[0], NPU_OK)
            proc.stdin.close()
            proc.stdout.close()
            self.assertEqual(proc.wait(timeout=5), 0)
        finally:
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    # ------------------------------------------------------------------
    # Phase 2A-2 Vision & Mixed-Precision Unit Tests (PV-V01 .. PV-V05)
    # ------------------------------------------------------------------

    def test_pv_v01_tma_load_im2col_layouts_pad_and_faults(self) -> None:
        """PV-V01: TMA_LOAD_IM2COL fmap_ext_off32, division-free roll, layout 0/1, pad_val, zero-DDR OOB & faults."""
        ddr = PvMemoryModel()
        cmd_addr = 0x1000
        base_fmap = 0x0001_0010_0000  # > 4GB
        fmap_ext_off32 = 0x0200
        # 3x3x4 INT8 feature map: pixel (h, w) has 4 unique bytes [10*(h*3+w)+c]
        fmap = bytearray()
        for idx in range(9):
            for c in range(4):
                fmap.append((idx * 10 + c + 1) & 0xFF)
        ddr.write_bytes(base_fmap + fmap_ext_off32, bytes(fmap))
        # Place AXI fault ranges immediately before/after the valid 36B feature map
        # to prove out-of-bounds kernel taps perform ZERO external DDR reads!
        ddr.add_fault_range(base_fmap, fmap_ext_off32, AXI_RESP_SLVERR)
        ddr.add_fault_range(base_fmap + fmap_ext_off32 + len(fmap), 4096, AXI_RESP_SLVERR)

        # ISA §5.14.3 worked example: 3x3x4 INT8, 2x2 kh/kw, s=1, d=1, pad_top=1, pad_left=1,
        # out_w=3, oh_start=0, ow_start=2, out_pix_cnt=2, ic_tile_bytes=4, pad_val=0xFE (-2)
        csr_fmap = (0 << 46) | (int(DType.INT8) << 42) | (3 << 28) | (3 << 14) | 4
        csr_kern = (0 << 40) | (0 << 36) | (0 << 32) | (1 << 28) | (1 << 24) | (0 << 20) | (0 << 16) | (1 << 12) | (0 << 8) | (1 << 4) | 0
        csr_tile = (3 << 37) | (0 << 26) | (2 << 15) | (1 << 8) | 3  # pix_cnt=2, ic_tile=4

        prog = [
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (fmap_ext_off32 << 16) | 0),
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), 0xFE),  # pad_val = act_zp = -2 (0xFE)
            enc_cfg(int(CsrId.CSR_IM2COL_FMAP), csr_fmap),
            enc_cfg(int(CsrId.CSR_IM2COL_KERNEL), csr_kern),
            enc_cfg(int(CsrId.CSR_IM2COL_TILE), csr_tile),
            # out_layout=0 (MXU row-major) -> L1 0x0100..0x0101
            enc("TMA_LOAD_IM2COL", flags=(0 << 4) | (1 << 3) | 1, dst=0x0100, src0=0, src1=0),
            # out_layout=1 (Flat tap-major) -> L1 0x0200..0x0207
            enc("TMA_LOAD_IM2COL", flags=(1 << 4) | (1 << 3) | 1, dst=0x0200, src0=0, src1=0),
            # MaxPool2d pad_val = q_min (0x80 = -128) on out_layout=1 -> L1 0x0300..0x0307
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), 0x80),
            enc("TMA_LOAD_IM2COL", flags=(1 << 4) | (1 << 3) | 1, dst=0x0300, src0=0, src1=0),
            # pad_en=0 -> fills 0x00 regardless of pad_val -> L1 0x0400..0x0401
            enc("TMA_LOAD_IM2COL", flags=(0 << 4) | (0 << 3) | 1, dst=0x0400, src0=0, src1=0),
            enc("HALT", flags=1, dst=0xA1),
        ]
        blob = pack_prog(prog)
        ddr.write_bytes(cmd_addr, blob)
        pv = PVModel()
        res = pv.run_job(ddr, cmd_addr, len(blob), [0, base_fmap, 0, 0, 0, 0, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(res.comp_code, 0xA1)

        def px(h: int, w: int) -> bytes:
            idx = h * 3 + w
            return bytes(fmap[idx * 4 : idx * 4 + 4])

        fe4 = bytes([0xFE] * 4)
        fe16 = bytes([0xFE] * 16)
        fe28 = bytes([0xFE] * 28)
        # Verify out_layout = 0 (ISA §5.14.3 exact byte layout)
        self.assertEqual(bytes(pv.core.l1[0x0100 * 32 : 0x0101 * 32]), fe4 + fe4 + px(0, 1) + px(0, 2) + fe16)
        self.assertEqual(bytes(pv.core.l1[0x0101 * 32 : 0x0102 * 32]), fe4 + px(0, 0) + fe4 + px(1, 0) + fe16)

        # Verify out_layout = 1 (8 lines: 4 taps x 2 pix, bytes [4..31] = 0xFE)
        expected_flat = [
            fe4 + fe28,        # t=0, p=0 (-1,1)
            fe4 + fe28,        # t=0, p=1 (0,-1)
            fe4 + fe28,        # t=1, p=0 (-1,2)
            px(0, 0) + fe28,   # t=1, p=1 (0,0)
            px(0, 1) + fe28,   # t=2, p=0 (0,1)
            fe4 + fe28,        # t=2, p=1 (1,-1)
            px(0, 2) + fe28,   # t=3, p=0 (0,2)
            px(1, 0) + fe28,   # t=3, p=1 (1,0)
        ]
        for i, exp_line in enumerate(expected_flat):
            got = bytes(pv.core.l1[(0x0200 + i) * 32 : (0x0201 + i) * 32])
            self.assertEqual(got, exp_line, msg=f"layout=1 line {i}")

        # Verify MaxPool2d pad_val = 0x80 (-128)
        self.assertEqual(bytes(pv.core.l1[0x0300 * 32 : 0x0301 * 32]), bytes([0x80] * 32))
        self.assertEqual(bytes(pv.core.l1[0x0303 * 32 : 0x0304 * 32]), px(0, 0) + bytes([0x80] * 28))

        # Verify pad_en = 0 -> 0x00 fill despite pad_val = 0x80
        z4 = bytes(4)
        self.assertEqual(bytes(pv.core.l1[0x0400 * 32 : 0x0401 * 32]), z4 + z4 + px(0, 1) + px(0, 2) + bytes(16))

        # Verify zero-dirty-write fault pre-checks (ILLEGAL_INSN & 17-bit L1_OOB)
        pv.core.l1[0x0500 * 32 : 0x0501 * 32] = bytes([0xCC] * 32)
        bad_cases = [
            (csr_fmap | (1 << 47), csr_kern, csr_tile, 0, 0x0500, 0, "ILLEGAL_INSN"),  # fmap rsvd
            (csr_fmap | (1 << 46), csr_kern, csr_tile, 0, 0x0500, 0, "ILLEGAL_INSN"),  # layout=1
            (csr_fmap, csr_kern | (1 << 40), csr_tile, 0, 0x0500, 0, "ILLEGAL_INSN"),  # deconv=1
            (csr_fmap, csr_kern, (3 << 37) | (3 << 15) | 3, 0, 0x0500, 0, "ILLEGAL_INSN"),  # ow_start >= out_w
            (csr_fmap, csr_kern, csr_tile, 0, 0x0500, 1, "ILLEGAL_INSN"),  # ic_tile_off(1)+4 > in_c(4)
            (csr_fmap, csr_kern, csr_tile, 0, 0x1FFF, 0, "L1_OOB"),  # 17-bit OOB (l_tot=2 crosses 0x2000)
            (csr_fmap, csr_kern, csr_tile, 0, 0xFFFF, 0, "L1_OOB"),  # 17-bit non-wraparound OOB
        ]
        for cf, ck, ct, st_l, dst_l, ic_off, exp_irq in bad_cases:
            p_bad = [
                enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (fmap_ext_off32 << 16) | st_l),
                enc_cfg(int(CsrId.CSR_IM2COL_FMAP), cf),
                enc_cfg(int(CsrId.CSR_IM2COL_KERNEL), ck),
                enc_cfg(int(CsrId.CSR_IM2COL_TILE), ct),
                enc("TMA_LOAD_IM2COL", flags=(1 << 3) | 1, dst=dst_l, src0=0, src1=ic_off),
                enc("HALT", flags=1),
            ]
            b_bad = pack_prog(p_bad)
            ddr.write_bytes(cmd_addr, b_bad)
            r_bad = pv.run_job(ddr, cmd_addr, len(b_bad), [0, base_fmap, 0, 0, 0, 0, 0, 0])
            self.assertEqual(r_bad.status, NPU_ERR_HW_FAULT)
            self.assertEqual(r_bad.irq_status, 1 << CSU_IRQ_BITS[exp_irq])
        self.assertEqual(bytes(pv.core.l1[0x0500 * 32 : 0x0501 * 32]), bytes([0xCC] * 32))

    def test_pv_v02_tma_resize_q16_interp_overlap_and_oob(self) -> None:
        """PV-V02: TMA_RESIZE pure-int Q16.16 ceiling div, Nearest/Bilinear, overlap & OOB pre-checks."""
        # 1. Pure-integer FP16 -> Q16.16 ceiling reciprocal exactness
        self.assertEqual(fp16_scale_to_step_q16(0x4000), 32768)   # 2.0 -> 0.5
        self.assertEqual(fp16_scale_to_step_q16(0x4400), 16384)   # 4.0 -> 0.25
        self.assertEqual(fp16_scale_to_step_q16(0x3800), 131072)  # 0.5 -> 2.0
        self.assertEqual(fp16_scale_to_step_q16(0x4200), 21846)   # 3.0 -> ceil(2^25/1536) = 21846 (LLD §4.3.2)
        self.assertEqual(fp16_scale_to_step_q16(0x0101), ((1 << 40) + 256) // 257)  # e=0, m=257 valid!
        for bad_scale in (0x0000, 0x8000, 0xC000, 0x7C00, 0x7E00, 0x0100, 0x0001):
            self.assertIsNone(fp16_scale_to_step_q16(bad_scale), msg=f"scale={bad_scale:#06x}")

        # 2. End-to-end 2x2 -> 4x4 Nearest (asymmetric) + Bilinear (half_pixel, INT8 & UINT8)
        ddr = PvMemoryModel()
        cmd_addr = 0x1000
        pv = PVModel()
        # Seed 2x2x32B source at L1 0x0000..0x0003:
        # Channel 0 uses LLD §4.3.2 INT8 values (-10, 2, 6, 14); Channel 1 uses UINT8 (10, 200, 50, 250)
        src_vals = [(-10, 10), (2, 200), (6, 50), (14, 250)]
        in_addr = 0x2000
        src_blob = bytearray(4 * 32)
        for p_idx, (i8_v, u8_v) in enumerate(src_vals):
            src_blob[p_idx * 32 + 0] = i8_v & 0xFF
            src_blob[p_idx * 32 + 1] = u8_v & 0xFF
        ddr.write_bytes(in_addr, bytes(src_blob))

        scale_2x = (0x4000 << 16) | 0x4000  # {scale_h=2.0, scale_w=2.0}
        shape_2to4 = (2 << 36) | (2 << 24) | (4 << 12) | 4
        ctrl_asym = (0 << 36) | (0 << 24) | (1 << 12) | (0 << 1) | 0
        ctrl_half = (0 << 36) | (0 << 24) | (1 << 12) | (1 << 1) | 0
        # align_corners=1 for 2x2 -> 3x3: scale = (3-1)/(2-1) = 2.0
        shape_2to3 = (2 << 36) | (2 << 24) | (3 << 12) | 3

        prog = [
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (4 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0),
            enc("MOVI", flags=0, dst=0xF004, src0=(scale_2x >> 16), src1=(scale_2x & 0xFFFF)),
            # Nearest asymmetric -> 0x0100 (16 lines)
            enc_cfg(int(CsrId.CSR_RESIZE_SHAPE), shape_2to4),
            enc_cfg(int(CsrId.CSR_RESIZE_CTRL), ctrl_asym),
            enc("TMA_RESIZE", flags=(0 << 5) | (0 << 4) | int(DType.INT8), dst=0x0100, src0=0x0000, src1=0xF004),
            # Bilinear half_pixel INT8 -> 0x0200 (16 lines)
            enc_cfg(int(CsrId.CSR_RESIZE_CTRL), ctrl_half),
            enc("TMA_RESIZE", flags=(0 << 5) | (1 << 4) | int(DType.INT8), dst=0x0200, src0=0x0000, src1=0xF004),
            # Bilinear half_pixel UINT8 -> 0x0300 (16 lines)
            enc("TMA_RESIZE", flags=(0 << 5) | (1 << 4) | int(DType.UINT8), dst=0x0300, src0=0x0000, src1=0xF004),
            # Bilinear align_corners=1 2x2 -> 3x3 INT8 -> 0x0400 (9 lines)
            enc_cfg(int(CsrId.CSR_RESIZE_SHAPE), shape_2to3),
            enc_cfg(int(CsrId.CSR_RESIZE_CTRL), ctrl_asym),
            enc("TMA_RESIZE", flags=(1 << 5) | (1 << 4) | int(DType.INT8), dst=0x0400, src0=0x0000, src1=0xF004),
            enc("HALT", flags=1),
        ]
        blob = pack_prog(prog)
        ddr.write_bytes(cmd_addr, blob)
        res = pv.run_job(ddr, cmd_addr, len(blob), [0, 0, 0, 0, in_addr, 0, 0, 0])
        self.assertEqual(res.status, NPU_OK)

        # Nearest 2x2 -> 4x4 copies quadrants cleanly
        self.assertEqual(pv.core.l1[(0x0100 + 0) * 32], (-10) & 0xFF)
        self.assertEqual(pv.core.l1[(0x0100 + 1) * 32], (-10) & 0xFF)
        self.assertEqual(pv.core.l1[(0x0100 + 2) * 32], 2)
        self.assertEqual(pv.core.l1[(0x0100 + 15) * 32], 14)

        # Bilinear half_pixel INT8 at (y=1, x=1) -> w_y=64, w_x=64 -> LLD §4.3.2 exact result -3!
        self.assertEqual(pv.core.l1[(0x0200 + 1 * 4 + 1) * 32], (-3) & 0xFF)
        # Bilinear half_pixel UINT8 at (y=1, x=1): (36864*10 + 12288*200 + 12288*50 + 4096*250)/65536 = 68.125 -> 68
        self.assertEqual(pv.core.l1[(0x0300 + 1 * 4 + 1) * 32 + 1], 68)
        # Bilinear align_corners=1 2x2 -> 3x3 at center (1,1): average of (-10,2,6,14) = 12/4 = 3
        self.assertEqual(pv.core.l1[(0x0400 + 1 * 3 + 1) * 32], 3)

        # 3. Zero-dirty-write overlap (IRQ_ILLEGAL_INSN) and 17-bit OOB (IRQ_L1_OOB)
        pv.core.l1[0x0002 * 32 : 0x0003 * 32] = bytes([0xBB] * 32)
        for dst_l, src_l, scale_w, ctrl_w, flg, exp_irq in [
            (0x0002, 0x0000, scale_2x, ctrl_asym, int(DType.INT8), "ILLEGAL_INSN"),  # partial overlap
            (0x0000, 0x0000, scale_2x, ctrl_asym, int(DType.INT8), "ILLEGAL_INSN"),  # exact overlap
            (0x0500, 0x0000, (0x0100 << 16) | 0x4000, ctrl_asym, int(DType.INT8), "ILLEGAL_INSN"),  # m=256 overflow
            (0x0500, 0x0000, scale_2x, ctrl_half, (1 << 5) | int(DType.INT8), "ILLEGAL_INSN"),  # align+half_pixel
            (0x0500, 0x0000, scale_2x, ctrl_asym, (1 << 4) | int(DType.FP16), "ILLEGAL_INSN"),  # Bilinear FP16
            (0x1FF8, 0x0000, scale_2x, ctrl_asym, int(DType.INT8), "L1_OOB"),  # dst 0x1FF8+16 > 0x2000
            (0xFFFF, 0x0000, scale_2x, ctrl_asym, int(DType.INT8), "L1_OOB"),  # 17-bit wraparound OOB
        ]:
            p_err = [
                enc("MOVI", flags=0, dst=0xF004, src0=(scale_w >> 16), src1=(scale_w & 0xFFFF)),
                enc_cfg(int(CsrId.CSR_RESIZE_SHAPE), shape_2to4),
                enc_cfg(int(CsrId.CSR_RESIZE_CTRL), ctrl_w),
                enc("TMA_RESIZE", flags=flg, dst=dst_l, src0=src_l, src1=0xF004),
                enc("HALT", flags=1),
            ]
            b_err = pack_prog(p_err)
            ddr.write_bytes(cmd_addr, b_err)
            r_err = pv.run_job(ddr, cmd_addr, len(b_err), [0] * 8)
            self.assertEqual(r_err.status, NPU_ERR_HW_FAULT)
            self.assertEqual(r_err.irq_status, 1 << CSU_IRQ_BITS[exp_irq])
        self.assertEqual(bytes(pv.core.l1[0x0002 * 32 : 0x0003 * 32]), bytes([0xBB] * 32))

    def test_pv_v03_lut_sram_and_vec_sfu_dynamic_reload(self) -> None:
        """PV-V03: 4KB LUT_SRAM direct write, raw 8-bit VEC_SFU lookup (all 256 codes), dynamic reload & OOB."""
        ddr = PvMemoryModel()
        cmd_addr = 0x1000
        base_lut = 0x0002_0000_0000
        base_in = 0x0002_0001_0000

        # Bank 0 table A: lut_a[i] = (i ^ 0x5A), with index 230 (0xE6 = INT8 -26) set to 0x80 (-128, LLD §4.3.2)
        lut_a = bytearray((i ^ 0x5A) & 0xFF for i in range(256))
        lut_a[0xE6] = 0x80
        # Bank 1 table B: lut_b[i] = (255 - i)
        lut_b = bytes((255 - i) & 0xFF for i in range(256))
        # Bank 0 reload table A': lut_a2[i] = ((i * 3 + 7) & 0xFF)
        lut_a2 = bytes((i * 3 + 7) & 0xFF for i in range(256))
        # Input vector: all 256 byte values 0x00..0xFF
        vec_in = bytes(range(256))

        ddr.write_bytes(base_lut + 0, bytes(lut_a))
        ddr.write_bytes(base_lut + 256, lut_b)
        ddr.write_bytes(base_lut + 512, lut_a2)
        ddr.write_bytes(base_in, vec_in)

        prog = [
            # Load all 256 inputs into L1 0x0000..0x0007
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (8 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0),
            # Load Bank 0 (0xE000..0xE007) & Bank 1 (0xE010..0xE017)
            enc("TMA_LOAD_2D", flags=6, dst=0xE000, src0=0, src1=0),
            # Bank 1 intentionally loaded with l1_stride_lines=0 -> auto eff_stride=row_lines=1 (2.1b §3.2.4)
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 0),
            enc("TMA_LOAD_2D", flags=6, dst=0xE010, src0=0, src1=256),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.VEC), dst=1 << 0),
            # VEC_SFU INT8 Bank 0 (sfu_func_id=8) -> L1 0x0100..0x0107
            enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 32) | (256 << 16) | 0),
            enc("VEC_SFU", flags=int(DType.INT8), dst=0x0100, src0=0x0000, src1=8),
            # VEC_SFU UINT8 Bank 1 (sfu_func_id=9) -> L1 0x0110..0x0117
            enc("VEC_SFU", flags=int(DType.UINT8), dst=0x0110, src0=0x0000, src1=9),
            # 1-lane scalar VEC_SFU: INT8 0xE6 -> 0x80 sign-extended to 0xFFFF_FF80; UINT8 -> 0x0000_0080
            enc("MOVI", flags=0, dst=0xF004, src0=0, src1=0x00E6),
            enc("VEC_SFU", flags=int(DType.INT8), dst=0xF005, src0=0xF004, src1=8),
            enc("VEC_SFU", flags=int(DType.UINT8), dst=0xF006, src0=0xF004, src1=8),
            enc("SET_EVENT", flags=int(PipeId.VEC), dst=1 << 1),
            # Dynamic reload of Bank 0 with lut_a2 after VEC completes
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_LD), dst=1 << 1),
            enc("TMA_LOAD_2D", flags=6, dst=0xE000, src0=0, src1=512),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 2),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.VEC), dst=1 << 2),
            # Re-run Bank 0 (must immediately see lut_a2) and Bank 1 (must stay unpolluted lut_b)
            enc("VEC_SFU", flags=int(DType.INT8), dst=0x0120, src0=0x0000, src1=8),
            enc("VEC_SFU", flags=int(DType.UINT8), dst=0x0130, src0=0x0000, src1=9),
            enc("HALT", flags=1),
        ]
        blob = pack_prog(prog)
        ddr.write_bytes(cmd_addr, blob)
        pv = PVModel()
        res = pv.run_job(ddr, cmd_addr, len(blob), [0, 0, 0, 0, base_in, 0, base_lut, 0])
        self.assertEqual(res.status, NPU_OK)

        self.assertEqual(bytes(pv.core.l1[0x0100 * 32 : 0x0108 * 32]), bytes(lut_a))
        self.assertEqual(bytes(pv.core.l1[0x0110 * 32 : 0x0118 * 32]), lut_b)
        self.assertEqual(pv.core.read_sreg(0xF005), 0xFFFF_FF80)  # INT8 sign-extended
        self.assertEqual(pv.core.read_sreg(0xF006), 0x0000_0080)  # UINT8 zero-extended
        self.assertEqual(bytes(pv.core.l1[0x0120 * 32 : 0x0128 * 32]), lut_a2)
        self.assertEqual(bytes(pv.core.l1[0x0130 * 32 : 0x0138 * 32]), lut_b)

        # LUT_SRAM OOB at 0xE080 & crossing 0xE07F->0xE080 -> IRQ_L1_OOB
        for bad_lut_dst, n_rows in ((0xE080, 1), (0xE07F, 2)):
            p_oob = [
                enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (n_rows << 32) | (32 << 16)),
                enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
                enc("TMA_LOAD_2D", flags=6, dst=bad_lut_dst, src0=0, src1=0),
                enc("HALT", flags=1),
            ]
            b_oob = pack_prog(p_oob)
            ddr.write_bytes(cmd_addr, b_oob)
            r_oob = pv.run_job(ddr, cmd_addr, len(b_oob), [0, 0, 0, 0, 0, 0, base_lut, 0])
            self.assertEqual(r_oob.irq_status, 1 << CSU_IRQ_BITS["L1_OOB"])

        # Illegal VEC_SFU: sfu_func_id < 8, FP16 dtype, row_bcast_en = 1
        for bad_prog in (
            [enc("VEC_SFU", flags=int(DType.INT8), dst=0x0100, src0=0x0000, src1=4), enc("HALT", flags=1)],
            [enc("VEC_SFU", flags=int(DType.FP16), dst=0x0100, src0=0x0000, src1=8), enc("HALT", flags=1)],
            [
                enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 47) | (1 << 32) | (16 << 16)),
                enc("VEC_SFU", flags=int(DType.INT8), dst=0x0100, src0=0x0000, src1=8),
                enc("HALT", flags=1),
            ],
        ):
            b_bad = pack_prog(bad_prog)
            ddr.write_bytes(cmd_addr, b_bad)
            r_bad = pv.run_job(ddr, cmd_addr, len(b_bad), [0] * 8)
            self.assertEqual(r_bad.irq_status, 1 << CSU_IRQ_BITS["ILLEGAL_INSN"])

    def test_pv_v04_vec_uint8_fma_int64_and_cast_5x5(self) -> None:
        """PV-V04: VEC UINT8 ops, VEC_FMA INT32->INT64 no-overflow fusion, VEC_CAST 5x5 + scalar FP16."""
        ddr = PvMemoryModel()
        cmd_addr = 0x1000
        pv = PVModel()

        # 1. VEC_ADD / SUB / MUL / MAX UINT8 (vector + 1-lane scalar zero-extension)
        in_a = bytes([200, 10, 20, 0xFF, 0x01] + [0] * 27)
        in_b = bytes([100, 25, 20, 0x01, 0xFF] + [0] * 27)
        in_base = 0x4000
        ddr.write_bytes(in_base + 0, in_a)
        ddr.write_bytes(in_base + 32, in_b)

        prog_u8 = [
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (2 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.VEC), dst=1 << 0),
            enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 32) | (5 << 16) | 0),
            enc("VEC_ADD", flags=(1 << 5) | int(DType.UINT8), dst=0x0010, src0=0x0000, src1=0x0001),
            enc("VEC_SUB", flags=(1 << 5) | int(DType.UINT8), dst=0x0011, src0=0x0000, src1=0x0001),
            enc("VEC_MUL", flags=(1 << 5) | int(DType.UINT8), dst=0x0012, src0=0x0000, src1=0x0001),
            enc("VEC_MAX", flags=int(DType.UINT8), dst=0x0013, src0=0x0000, src1=0x0001),
            # Scalar UINT8: 0xFF vs 0x01 -> high 24 bits strictly 0
            enc("MOVI", flags=0, dst=0xF004, src0=0xFFFF, src1=0x00FF),
            enc("MOVI", flags=0, dst=0xF005, src0=0xFFFF, src1=0x0001),
            enc("VEC_MAX", flags=int(DType.UINT8), dst=0xF006, src0=0xF004, src1=0xF005),
            enc("VEC_SUB", flags=(1 << 5) | int(DType.UINT8), dst=0xF007, src0=0xF005, src1=0xF004),
            enc("HALT", flags=1),
        ]
        blob = pack_prog(prog_u8)
        ddr.write_bytes(cmd_addr, blob)
        res = pv.run_job(ddr, cmd_addr, len(blob), [0, 0, 0, 0, in_base, 0, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(list(pv.core.l1[0x0010 * 32 : 0x0010 * 32 + 5]), [255, 35, 40, 255, 255])
        self.assertEqual(list(pv.core.l1[0x0011 * 32 : 0x0011 * 32 + 5]), [100, 0, 0, 254, 0])
        self.assertEqual(list(pv.core.l1[0x0012 * 32 : 0x0012 * 32 + 5]), [255, 250, 255, 255, 255])
        self.assertEqual(list(pv.core.l1[0x0013 * 32 : 0x0013 * 32 + 5]), [200, 25, 20, 255, 255])
        self.assertEqual(pv.core.read_sreg(0xF006), 0x0000_00FF)
        self.assertEqual(pv.core.read_sreg(0xF007), 0x0000_0000)

        # 2. VEC_FMA INT32 -> INT64 fusion (a*b overflows INT32, + c pulls back in range!)
        fma_a = struct.pack("<8i", 100_000, -100_000, 2_000_000_000, -0x8000_0000, 7, 0, 0, 0)
        fma_b = struct.pack("<8i", 100_000, 100_000, 2, -0x8000_0000, -8, 0, 0, 0)
        # Note lane 0: 10^10 + (-2^31) still saturates to +INT32_MAX; test exact recovery with 50000*50000 = 2.5e9 + (-2e9) = +5e8!
        fma_a = struct.pack("<8i", 50_000, -50_000, 100_000, -0x8000_0000, 7, 0, 0, 0)
        fma_b = struct.pack("<8i", 50_000, 50_000, 100_000, -0x8000_0000, -8, 0, 0, 0)
        fma_c = struct.pack("<8i", -2_000_000_000, 2_000_000_000, 10, -0x8000_0000, 100, 0, 0, 0)
        ddr.write_bytes(in_base + 128, fma_a + fma_b + fma_c)
        prog_fma = [
            enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (3 << 32) | (32 << 16)),
            enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            enc("TMA_LOAD_2D", flags=4, dst=0x0020, src0=0, src1=128),
            enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.VEC), dst=1 << 0),
            enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 32) | (5 << 16) | 0),
            enc("VEC_FMA", flags=(1 << 5) | int(DType.INT32), dst=0x0022, src0=0x0020, src1=0x0021),
            enc("HALT", flags=1),
        ]
        blob = pack_prog(prog_fma)
        ddr.write_bytes(cmd_addr, blob)
        res = pv.run_job(ddr, cmd_addr, len(blob), [0, 0, 0, 0, in_base, 0, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        got_fma = struct.unpack_from("<5i", pv.core.l1, 0x0022 * 32)
        self.assertEqual(got_fma, (500_000_000, -500_000_000, 0x7FFF_FFFF, 0x7FFF_FFFF, 44))

        # 3. VEC_CAST full 5x5 matrix + IEEE-754 boundaries + scalar FP16 zero-extension
        # Direct math boundary checks
        self.assertEqual(int_to_fp16_bits(65520, 0, 1), 0x7BFF)   # RNE sat=1 -> +65504
        self.assertEqual(int_to_fp16_bits(65520, 0, 0), 0x7C00)   # RNE sat=0 -> +Inf
        self.assertEqual(int_to_fp16_bits(-65520, 0, 0), 0xFC00)  # RNE sat=0 -> -Inf
        self.assertEqual(int_to_fp16_bits(65520, 1, 0), 0x7BFF)   # RTZ always clamps to +65504
        self.assertEqual(int_to_fp16_bits(-100000, 1, 0), 0xFBFF) # RTZ -> -65504
        self.assertEqual(fp16_to_int(0x7E01, int(DType.INT32), 0, 1), 0)       # NaN -> 0
        self.assertEqual(fp16_to_int(0x7C00, int(DType.INT8), 0, 1), 127)      # +Inf -> dst_max
        self.assertEqual(fp16_to_int(0xFC00, int(DType.UINT8), 0, 1), 0)       # -Inf -> dst_min
        self.assertEqual(fp16_to_int(0x03FF, int(DType.INT16), 0, 1), 0)       # Subnormal -> 0
        self.assertEqual(fp16_to_int(0x3E00, int(DType.INT8), 0, 1), 2)        # +1.5 RNE -> 2
        self.assertEqual(fp16_to_int(0x3E00, int(DType.INT8), 1, 1), 1)        # +1.5 RTZ -> 1

        # Exercise all 25 (src_dtype, dst_dtype) pairs via live VEC_CAST instruction
        cast_dtypes = (DType.INT8, DType.UINT8, DType.INT16, DType.INT32, DType.FP16)
        prog_cast: list[int] = [enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 32) | (4 << 16) | 0)]
        # Seed scalar S4 = -2 (INT8/16/32) or 0xC000 (-2.0 FP16) / +5 for UINT8
        for src_dt in cast_dtypes:
            for dst_dt in cast_dtypes:
                init_val = 0xC000 if src_dt == DType.FP16 else (5 if src_dt == DType.UINT8 else 0xFFFF_FFFE)
                prog_cast.append(enc("MOVI", flags=0, dst=0xF004, src0=(init_val >> 16) & 0xFFFF, src1=init_val & 0xFFFF))
                prog_cast.append(
                    enc(
                        "VEC_CAST",
                        flags=(0 << 4) | int(dst_dt),
                        dst=0xF005,
                        src0=0xF004,
                        src1=(1 << 4) | int(src_dt),
                    )
                )
        # Final scalar INT32(-2) -> FP16(-2.0 = 0xC000): verify S[idx][31:16] == 0x0000!
        prog_cast.append(enc("MOVI", flags=0, dst=0xF004, src0=0xFFFF, src1=0xFFFE))
        prog_cast.append(enc("VEC_CAST", flags=(0 << 4) | int(DType.FP16), dst=0xF008, src0=0xF004, src1=(1 << 4) | int(DType.INT32)))
        prog_cast.append(enc("HALT", flags=1))
        blob = pack_prog(prog_cast)
        ddr.write_bytes(cmd_addr, blob)
        res = pv.run_job(ddr, cmd_addr, len(blob), [0] * 8)
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(pv.core.read_sreg(0xF008), 0x0000_C000)

        # VEC_CAST illegal stride / row_bcast / unequal-width overlap -> IRQ_ILLEGAL_INSN
        for v_shape, v_dst, v_s0, v_s1 in (
            ((1 << 47) | (1 << 32) | (8 << 16) | 0, 0x0100, 0x0000, (1 << 4) | int(DType.INT8)),  # row_bcast=1
            ((1 << 32) | (16 << 16) | 1, 0x0100, 0x0000, (1 << 4) | int(DType.INT8)),  # INT8->INT32 dst_lines=2 > stride=1
            ((1 << 32) | (16 << 16) | 0, 0x0000, 0x0000, (1 << 4) | int(DType.INT8)),  # unequal-width overlap
        ):
            p_bad = [
                enc_cfg(int(CsrId.CSR_VEC_SHAPE), v_shape),
                enc("VEC_CAST", flags=(0 << 4) | int(DType.INT32), dst=v_dst, src0=v_s0, src1=v_s1),
                enc("HALT", flags=1),
            ]
            b_bad = pack_prog(p_bad)
            ddr.write_bytes(cmd_addr, b_bad)
            r_bad = pv.run_job(ddr, cmd_addr, len(b_bad), [0] * 8)
            self.assertEqual(r_bad.irq_status, 1 << CSU_IRQ_BITS["ILLEGAL_INSN"])

    def test_pv_v05_ppu_uint8_fp16_and_cap_im2col(self) -> None:
        """PV-V05: PPU_STORE INT8/UINT8 2x2 res_dtype combos, FP16(0x8) full IEEE-754 boundaries & CAP_IM2COL."""
        # 1. Verify CSU_CAP_MASK_LO = 0x21 (CAP_INT8 | CAP_IM2COL, CAP_FP16 = 0) & 24 active insns
        pv = PVModel()
        self.assertEqual(pv.mmio_read32(int(CsuMmio.CSU_CAP_MASK_LO)), 0x0000_0021)
        self.assertEqual(pv.query_caps()["cap_mask"], 0x0000_0021)
        self.assertEqual(len(PHASE2A2_VISION_MNEMONICS), 24)
        self.assertEqual(len(ITER1_P1_MNEMONICS), 19)
        self.assertEqual(PVModel(PvConfig(iter1_p1_profile=True)).query_caps()["cap_mask"], CSU_CAP_MASK_LO_ITER1_VAL)

        # 2. Fixed-point PPU_STORE 2x2 combinations of out_dtype in {INT8, UINT8} x res_dtype in {INT8, UINT8}
        ddr = PvMemoryModel()
        cmd_addr = 0x1000
        acc0 = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
        # Seed ACC_BANK0 tile (16x16): row 0 col 0 = -100, row 0 col 1 = -20
        acc_tile = [0] * 256
        acc_tile[0] = -100
        acc_tile[1] = -20
        struct.pack_into("<256i", pv.core.acc[0], 0, *acc_tile)
        # Seed residual at L1 0x0200: col 0 = 0xC8 (UINT8: 200, INT8: -56), col 1 = 0xFB (UINT8: 251, INT8: -5)
        pv.core.l1[0x0200 * 32 + 0] = 0xC8
        pv.core.l1[0x0200 * 32 + 1] = 0xFB

        # Combo matrix: (out_dt, res_dt, zp, act, exp_col0, exp_col1)
        # (a) out=INT8,  res=UINT8: col0 = -100 + zext(0xC8=+200) = +100 (NO 256-ULP bug!); col1 = -20 + 251 = 231 -> sat 127
        # (b) out=INT8,  res=INT8:  col0 = -100 + sext(0xC8=-56)  = -156 -> sat -128;       col1 = -20 + (-5) = -25
        # (c) out=UINT8, res=UINT8: zp=100, RELU: col0 = max(0,100)+200=300->255;           col1 = max(80,100)+251=351->255
        # (d) out=UINT8, res=INT8:  zp=100, RELU: col0 = max(0,100)+(-56)=44;               col1 = max(80,100)+(-5)=95
        combos = [
            (DType.INT8, DType.UINT8, 0, 0, 100, 127),
            (DType.INT8, DType.INT8, 0, 0, (-128) & 0xFF, (-25) & 0xFF),
            (DType.UINT8, DType.UINT8, 100, 1, 255, 255),
            (DType.UINT8, DType.INT8, 100, 1, 44, 95),
        ]
        for out_dt, res_dt, zp, act_t, exp0, exp1 in combos:
            prog_c = [
                enc_cfg(int(CsrId.CSR_MXU_SHAPE), (1 << 28) | (1 << 14) | 1),
                enc_cfg(int(CsrId.CSR_QUANT_0), (0 << 40) | (0 << 32) | (1 << 16) | (zp & 0xFFFF)),
                enc_cfg(int(CsrId.CSR_POSTOP_0), (1 << 37) | (0 << 35) | (act_t << 32) | (127 << 16) | 0xFF80),
                enc_cfg(int(CsrId.CSR_PPU_ATTR), (0x0200 << 32) | (0 << 16) | (int(res_dt) << 12)),
                enc("PPU_STORE", flags=int(out_dt), dst=0x0300, src0=acc0, src1=0),
                enc("HALT", flags=1),
            ]
            b_c = pack_prog(prog_c)
            ddr.write_bytes(cmd_addr, b_c)
            r_c = pv.run_job(ddr, cmd_addr, len(b_c), [0] * 8)
            self.assertEqual(r_c.status, NPU_OK)
            self.assertEqual(pv.core.l1[0x0300 * 32 + 0], exp0, msg=f"out={out_dt} res={res_dt} col0")
            self.assertEqual(pv.core.l1[0x0300 * 32 + 1], exp1, msg=f"out={out_dt} res={res_dt} col1")
        # Direct helper sanity
        self.assertEqual(ppu_elem_uint8(-20, 0, 1, 0, 100, 0, 1, 0, 255, True, 200), 255)

        # 3. FP16 (0x8) IEEE-754 full boundary unit checks (LLD §4.2.8 & §4.3.2)
        self.assertEqual(int33_to_fp32_rne_bits(-0x1_0000_0000), 0xCF80_0000)  # -2^32 exact
        self.assertEqual(fp32_to_fp16_bits(0x3800_0000, 0), 0x0200)           # 2^-15 subnormal
        self.assertEqual(fp32_to_fp16_bits(0x387F_E000, 0), 0x0400)           # 2^-14 - 2^-25 RNE -> 0x0400!
        self.assertEqual(fp32_to_fp16_bits(0xB87F_E000, 0), 0x8400)           # negative promotion -> -0x0400
        self.assertEqual(fp32_to_fp16_bits(0x3300_0000, 0), 0x0000)           # exact 2^-25 ties to even -> +0.0
        self.assertEqual(fp32_to_fp16_bits(0x3300_0001, 0), 0x0001)           # > 2^-25 RNE -> min subnormal
        self.assertEqual(fp32_to_fp16_bits(0x477F_F000, 0), 0x7C00)           # +65520.0 RNE -> +Inf
        self.assertEqual(fp32_to_fp16_bits(0x477F_F000, 1), 0x7BFF)           # +65520.0 RTZ -> +65504.0
        self.assertEqual(fp32_to_fp16_bits(0xC77F_F000, 0), 0xFC00)           # -65520.0 RNE -> -Inf
        self.assertEqual(fp32_to_fp16_bits(0xC77F_F000, 1), 0xFBFF)           # -65520.0 RTZ -> -65504.0
        self.assertEqual(fp32_to_fp16_bits(0x7FC1_2345, 0), 0x7E00)           # NaN -> 0x7E00
        # Option A Act before ResAdd in FP16: acc=-10, scale=1.0(0x3C00), zp=0, RELU -> 0.0, + res(-2.5=0xC100) -> -2.5(0xC100)
        self.assertEqual(ppu_elem_fp16(-10, 0, 0x3C00, 0x0000, 0, 1, 0xFBFF, 0x7BFF, True, 0xC100), 0xC100)

        # 4. Live PPU_STORE FP16 (0x8) full 32B line writeback with PerChannel scale/zp (zp at L1 0x0000!)
        acc_fp = [0] * 256
        acc_fp[0] = 65520   # * 1.0 -> +65520 -> RNE +Inf (0x7C00), RTZ +65504 (0x7BFF)
        acc_fp[1] = -10     # RELU -> +0.0, + res(-2.5 = 0xC100) -> -2.5 (0xC100)
        acc_fp[2] = 1       # * 2^-15 (0x0200) -> 0x0200 subnormal
        acc_fp[3] = 1       # * NaN (0x7E01) -> 0x7E00
        struct.pack_into("<256i", pv.core.acc[0], 0, *acc_fp)
        scales_fp16 = [0x3C00, 0x3C00, 0x0200, 0x7E01] + [0x3C00] * 12
        zps_fp16 = [0x0000] * 16
        res_fp16 = [0x0000, 0xC100, 0x0000, 0x0000] + [0x0000] * 12
        struct.pack_into("<16H", pv.core.l1, 0x0000 * 32, *zps_fp16)     # l1_zp = 0x0000!
        struct.pack_into("<16H", pv.core.l1, 0x0010 * 32, *scales_fp16)  # l1_scale = 0x0010
        struct.pack_into("<16H", pv.core.l1, 0x0020 * 32, *res_fp16)     # l1_res = 0x0020

        prog_fp16 = [
            enc_cfg(int(CsrId.CSR_MXU_SHAPE), (1 << 28) | (1 << 14) | 1),
            enc_cfg(int(CsrId.CSR_QUANT_0), (1 << 42) | (1 << 40) | (0 << 32) | (0x0010 << 16) | 0x0000),
            enc_cfg(int(CsrId.CSR_POSTOP_0), (1 << 37) | (0 << 35) | (1 << 32) | (0x7BFF << 16) | 0xFBFF),
            enc_cfg(int(CsrId.CSR_PPU_ATTR), (0x0020 << 32) | (0 << 16) | (int(DType.FP16) << 12)),
            enc("PPU_STORE", flags=int(DType.FP16), dst=0x0400, src0=acc0, src1=0),
            # Same with RTZ (round_mode=1) -> L1 0x0500
            enc_cfg(int(CsrId.CSR_POSTOP_0), (1 << 37) | (1 << 35) | (1 << 32) | (0x7BFF << 16) | 0xFBFF),
            enc("PPU_STORE", flags=int(DType.FP16), dst=0x0500, src0=acc0, src1=0),
            enc("HALT", flags=1),
        ]
        b_fp = pack_prog(prog_fp16)
        ddr.write_bytes(cmd_addr, b_fp)
        r_fp = pv.run_job(ddr, cmd_addr, len(b_fp), [0] * 8)
        self.assertEqual(r_fp.status, NPU_OK)
        out_rne = struct.unpack_from("<4H", pv.core.l1, 0x0400 * 32)
        out_rtz = struct.unpack_from("<4H", pv.core.l1, 0x0500 * 32)
        self.assertEqual(out_rne, (0x7C00, 0xC100, 0x0200, 0x7E00))
        self.assertEqual(out_rtz, (0x7BFF, 0xC100, 0x0200, 0x7E00))

        # 5. Bidirectional FP16 binding & Q15 (0x4) rejection checks
        for bad_q, bad_post, bad_attr, bad_out in (
            ((1 << 42) | (1 << 32), 0, 0, DType.FP16),                          # scale_is_fp16=1, shift=1
            (1 << 42, 0, 0, DType.INT8),                                         # scale_is_fp16=1, out=INT8
            (0, 0, 0, DType.FP16),                                               # scale_is_fp16=0, out=FP16
            (1 << 42, (1 << 37), (int(DType.INT8) << 12), DType.FP16),          # FP16 + res_dtype=INT8
            (0, 0, 0, DType.Q15),                                                # Q15 (0x4) rejected
        ):
            p_b = [
                enc_cfg(int(CsrId.CSR_MXU_SHAPE), (1 << 28) | (1 << 14) | 1),
                enc_cfg(int(CsrId.CSR_QUANT_0), bad_q),
                enc_cfg(int(CsrId.CSR_POSTOP_0), bad_post),
                enc_cfg(int(CsrId.CSR_PPU_ATTR), bad_attr),
                enc("PPU_STORE", flags=int(bad_out), dst=0x0600, src0=acc0, src1=0),
                enc("HALT", flags=1),
            ]
            bb = pack_prog(p_b)
            ddr.write_bytes(cmd_addr, bb)
            rb = pv.run_job(ddr, cmd_addr, len(bb), [0] * 8)
            self.assertEqual(rb.status, NPU_ERR_HW_FAULT)
            self.assertEqual(rb.irq_status, 1 << CSU_IRQ_BITS["ILLEGAL_INSN"])
            self.assertEqual(rb.fault_pc, 4)  # Always faults at PPU_STORE (PC=4), matching RTL & CA


if __name__ == "__main__":
    unittest.main()
