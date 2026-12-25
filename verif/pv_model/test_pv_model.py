#!/usr/bin/env python3
"""Comprehensive unit tests for Bit-Exact P1 PV Model & PVBackend IPC worker.

Design-Doc: verif/pv_model/p1_pv_model_lld.md, arch/specs/npu_isa_v1.md
Sections: §3.2, §4.2, §5.2, §6.2, §7.1, 附录 B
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
    CSU_CAP_MASK_LO_VAL,
    CSU_ISA_VER_VAL,
    CSU_SKU_GEOM_VAL,
    CoreState,
    NPU_ERR_HW_FAULT,
    NPU_ERR_TIMEOUT,
    NPU_OK,
    PVModel,
    PvConfig,
    PvMemoryModel,
    ppu_elem_int8,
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

        # 1. ILLEGAL_INSN: CFG_SETI writing G0, shift_amt=48, bcast_en=1, PPU out_dtype=UINT8
        for bad_word in [
            enc_cfg(int(CsrId.CSR_EXT_BASE_0), 0),
            enc_cfg(int(CsrId.CSR_QUANT_0), 48 << 32),
            enc_cfg(int(CsrId.CSR_QUANT_0), 1 << 42),  # scale_is_fp16=1
            enc_cfg(int(CsrId.CSR_MXU_SHAPE), 1 << 46),  # gemv_fold=1
            enc("TMA_LOAD_2D", flags=(1 << 4), dst=0, src0=0, src1=0),  # bcast_en=1
            enc("PPU_STORE", flags=int(DType.UINT8), dst=0, src0=0xC000, src1=0),
            enc("NOP", flags=0, dst=0, src0=0, src1=1),  # non-zero rsvd
            enc("MOVI", flags=0, dst=0xF000, src0=0, src1=1),  # write S0 RO
            enc("VEC_ADD", flags=(1 << 4) | int(DType.INT8), dst=0, src0=0, src1=0x0010),  # src1_scalar OOB
        ]:
            r = run_words([bad_word, enc("HALT", flags=1)])
            self.assertEqual(r.status, NPU_ERR_HW_FAULT)
            self.assertEqual(r.irq_status, 1 << CSU_IRQ_BITS["ILLEGAL_INSN"])
            self.assertEqual(r.fault_pc, 0)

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

        # 7. Doorbell Shadow CSR reset (#23 P0-5): CSR_POSTOP_0 resets to 0x0000_007F_FF80
        pv.core.csr[int(CsrId.CSR_POSTOP_0)] = 0x1234
        r = run_words([enc("NOP"), enc("HALT", flags=1)])
        self.assertEqual(r.status, NPU_OK)
        self.assertEqual(pv.core.csr[int(CsrId.CSR_POSTOP_0)], 0x0000_007F_FF80)
        self.assertEqual(pv.core.csr[int(CsrId.CSR_MXU_SHAPE)], 0)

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


if __name__ == "__main__":
    unittest.main()
