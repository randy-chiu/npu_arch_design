"""Deterministic State-Ledger L2 Instruction Stream Generator (ISG) for P1 ISA v1.0.

Generates valid randomized multi-tile GEMM + Bias + Requant + Act + Residual + VEC
programs (including >4GB 48-bit DDR bases, non-aligned tails, Per-Tensor/Per-Channel,
double-buffered @AGU K-loops, and directed fault-injection programs).
"""
from __future__ import annotations

import random
import struct
from dataclasses import dataclass
from typing import Dict, List, Tuple

from sw.compiler.ir.npu_isa_v1 import (
    CSU_IRQ_BITS,
    CsrId,
    DType,
    INSTRUCTIONS,
    ONCHIP_ADDR_MAP,
    PipeId,
)
from verif.pv_model.npu_pv_model import PvMemoryModel


def _enc(mnemonic: str, flags: int = 0, dst: int = 0, src0: int = 0, src1: int = 0) -> int:
    cls_id, op, _, _ = INSTRUCTIONS[mnemonic]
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


def _pack_fractal_b(b_mat: List[List[int]], k_tiles: int, n_tiles: int) -> bytes:
    out = bytearray()
    for kt in range(k_tiles):
        for nt in range(n_tiles):
            for k0 in range(8):
                for n0 in range(16):
                    out.append(b_mat[kt * 8 + k0][nt * 16 + n0] & 0xFF)
    return bytes(out)


@dataclass
class IsgTestCase:
    seed: int
    name: str
    cmd_paddr: int
    cmd_bytes: bytes
    ext_bases: List[int]
    ddr_init: List[Tuple[int, bytes]]  # [(paddr48, bytes)]
    output_regions: List[Tuple[int, int]]  # [(paddr48, byte_len)]
    expected_irq_bit: int = CSU_IRQ_BITS["ALL_DONE"]
    expected_comp_code: int = 0

    def build_pv_memory(self) -> PvMemoryModel:
        mem = PvMemoryModel()
        mem.write_bytes(self.cmd_paddr, self.cmd_bytes)
        for addr, data in self.ddr_init:
            mem.write_bytes(addr, data)
        return mem


class NpuIsg:
    """Deterministic Python state-ledger ISG (zero SMT overhead, 100% reproducible by seed)."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    def generate_gemm_ppu_program(self, *, high_48b_addr: bool = True) -> IsgTestCase:
        """Generate a valid randomized GEMM + PPU (+ optional VEC/LOOP/@AGU) program."""
        r = self.rng
        m_tiles = r.choice([1, 2])
        n_tiles = r.choice([1, 2])
        k_chunks = r.choice([1, 2, 3, 4])
        k_tiles_per_chunk = r.choice([1, 2, 4])
        m_valid = r.choice([m_tiles * 16, max(1, m_tiles * 16 - r.randint(1, 7))])
        n_valid = r.choice([n_tiles * 16, max(1, n_tiles * 16 - r.randint(1, 7))])
        k_total = k_chunks * k_tiles_per_chunk * 8
        m_pad = m_tiles * 16
        n_pad = n_tiles * 16

        bias_en = r.choice([0, 1])
        res_add_en = r.choice([0, 1])
        gran = r.choice([0, 1])
        round_mode = r.choice([0, 1])
        act_type = r.choice([0, 1, 2, 3])
        shift_u8 = r.randint(4, 14)
        clamp_min = r.choice([-128, -64, -10])
        clamp_max = r.choice([127, 64, 60])
        acc_bank = r.choice([0, 1])
        acc_addr = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"] if acc_bank == 0 else ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]
        comp_code = r.randint(1, 0xFFFE)

        # 48-bit bases (exercise >4GB addressing when high_48b_addr=True)
        hi = (r.randint(1, 15) << 32) if high_48b_addr else 0
        base_w = hi | 0x0010_0000
        base_in = hi | 0x0020_0000
        base_out = hi | 0x0030_0000
        cmd_paddr = hi | 0x0008_0000  # 64B aligned

        # Generate random INT8 matrices & params (including extreme values)
        def rand_i8() -> int:
            mode = r.random()
            if mode < 0.05:
                return -128
            if mode < 0.10:
                return 127
            return r.randint(-32, 32)

        a_mat = [[rand_i8() for _ in range(k_total)] for _ in range(m_pad)]
        b_mat = [[rand_i8() for _ in range(n_pad)] for _ in range(k_total)]
        bias = [r.randint(-5000, 5000) for _ in range(n_pad)]
        scales = [r.randint(64, 1024) for _ in range(n_pad)]
        zps = [r.randint(-16, 16) for _ in range(n_pad)]
        res_mat = [[rand_i8() for _ in range(n_pad)] for _ in range(m_pad)]

        # Pack A per chunk, B fractal per chunk
        k_chunk_w = k_tiles_per_chunk * 8
        a_l1_stride = (k_chunk_w + 31) // 32
        b_chunk_lines = k_tiles_per_chunk * n_tiles * 4
        out_l1_stride = (n_pad + 31) // 32

        ddr_init: List[Tuple[int, bytes]] = []
        # Store full row-major A [m_pad, k_total]
        a_ddr = bytes(x & 0xFF for row in a_mat for x in row)
        ddr_init.append((base_in + 0, a_ddr))
        res_off = 0x10000
        res_ddr = bytes(x & 0xFF for row in res_mat for x in row)
        ddr_init.append((base_in + res_off, res_ddr))

        # Store chunked fractal B in base_w
        b_ddr = bytearray()
        for kc in range(k_chunks):
            sub_b = [b_mat[kc * k_chunk_w + kk] for kk in range(k_chunk_w)]
            b_ddr.extend(_pack_fractal_b(sub_b, k_tiles_per_chunk, n_tiles))
        b_chunk_bytes = k_tiles_per_chunk * n_tiles * 128
        ddr_init.append((base_w + 0, bytes(b_ddr)))

        bias_off = 0x20000
        scale_off = 0x24000
        zp_off = 0x26000
        ddr_init.append((base_w + bias_off, struct.pack(f"<{n_pad}i", *bias)))
        ddr_init.append((base_w + scale_off, struct.pack(f"<{n_pad}H", *scales)))
        ddr_init.append((base_w + zp_off, struct.pack(f"<{n_pad}h", *zps)))

        # Sentinel bytes around output to verify exact WSTRB / no overwrite
        out_total_bytes = m_valid * n_valid
        ddr_init.append((base_out + 0, bytes([0xA5] * (out_total_bytes + 64))))

        # L1 block-partitioned BG assignment (BG0=A, BG1=B, BG2=Out, BG3=Aux)
        l1_a = 0x0000
        l1_b = 0x0800
        l1_out = 0x1000
        l1_res = 0x1800
        l1_bias = 0x1A00
        l1_scale = 0x1B00
        l1_zp = 0x1C00

        prog: List[int] = []
        # Preload Bias / Scale / ZP / Res into BG3
        if bias_en:
            prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | ((n_pad * 4) << 16)))
            prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), ((n_pad * 4) << 16) | (n_tiles * 2)))
            prog.append(_enc("TMA_LOAD_2D", flags=0, dst=l1_bias, src0=(bias_off >> 16), src1=(bias_off & 0xFFFF)))
        if gran == 1:
            param_b = n_pad * 2
            param_l = (param_b + 31) // 32
            prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (param_b << 16)))
            prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (param_b << 16) | param_l))
            prog.append(_enc("TMA_LOAD_2D", flags=0, dst=l1_scale, src0=(scale_off >> 16), src1=(scale_off & 0xFFFF)))
            prog.append(_enc("TMA_LOAD_2D", flags=0, dst=l1_zp, src0=(zp_off >> 16), src1=(zp_off & 0xFFFF)))
        if res_add_en:
            prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (n_pad << 16)))
            prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (n_pad << 16) | out_l1_stride))
            prog.append(_enc("TMA_LOAD_2D", flags=4, dst=l1_res, src0=(res_off >> 16), src1=(res_off & 0xFFFF)))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 4))

        # K-chunks accumulation using AGU0 (A ext) & AGU1 (B ext) + HW LOOP for k_chunks >= 2
        prog.append(_enc_cfg(int(CsrId.CSR_MXU_SHAPE), (m_tiles << 28) | (n_tiles << 14) | k_tiles_per_chunk))
        prog.append(_enc("AGU_INIT", flags=(0 << 3) | 0, dst=0, src0=0, src1=0))  # AGU0: A ext=0
        prog.append(_enc("AGU_STEP", flags=(0 << 3) | 0, dst=0, src0=k_chunk_w))
        prog.append(_enc("AGU_INIT", flags=(0 << 3) | 1, dst=0, src0=0, src1=0))  # AGU1: B ext=0
        prog.append(_enc("AGU_STEP", flags=(0 << 3) | 1, dst=(b_chunk_bytes >> 16), src0=(b_chunk_bytes & 0xFFFF)))

        # Chunk 0 (acc_en=0)
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (k_chunk_w << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (k_total << 16) | a_l1_stride))
        prog.append(_enc("TMA_LOAD_2D", flags=(1 << 3) | 4, dst=l1_a, src0=0xEF00, src1=0))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), ((k_tiles_per_chunk * n_tiles) << 32) | (128 << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4))
        prog.append(_enc("TMA_LOAD_2D", flags=(1 << 3) | 0, dst=l1_b, src0=0xEF01, src1=0))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0))
        prog.append(_enc("MXU_GEMM", flags=(1 << 5) | (0 << 4) | int(DType.INT8), dst=acc_addr, src0=l1_a, src1=l1_b))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1))

        if k_chunks >= 2:
            # Advance AGUs to chunk 1 by re-initing at offset 1*step, then LOOP(cnt=k_chunks-1)
            prog.append(_enc("AGU_INIT", flags=(0 << 3) | 0, dst=0, src0=k_chunk_w, src1=0))
            prog.append(_enc("AGU_INIT", flags=(0 << 3) | 1, dst=(b_chunk_bytes >> 16), src0=(b_chunk_bytes & 0xFFFF), src1=0))
            body = [
                _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_LD), dst=1 << 1),
                _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (k_chunk_w << 16)),
                _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (k_total << 16) | a_l1_stride),
                _enc("TMA_LOAD_2D", flags=(1 << 3) | 4, dst=l1_a, src0=0xEF00, src1=0),
                _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), ((k_tiles_per_chunk * n_tiles) << 32) | (128 << 16)),
                _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4),
                _enc("TMA_LOAD_2D", flags=(1 << 3) | 0, dst=l1_b, src0=0xEF01, src1=0),
                _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
                _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
                _enc("MXU_GEMM", flags=(1 << 5) | (1 << 4) | int(DType.INT8), dst=acc_addr, src0=l1_a, src1=l1_b),
                _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1),
            ]
            prog.append(_enc("LOOP_BEGIN", flags=0, dst=k_chunks - 1, src0=len(body) + 1))
            prog.extend(body)
            prog.append(_enc("LOOP_END", flags=0, dst=0b11))

        # PPU_STORE waits for MXU(evt 1) and Aux(evt 4)
        q_val = (
            (gran << 40)
            | (shift_u8 << 32)
            | ((l1_scale if gran == 1 else scales[0]) << 16)
            | (l1_zp if gran == 1 else (zps[0] & 0xFFFF))
        )
        p_val = (
            (res_add_en << 37)
            | (round_mode << 35)
            | (act_type << 32)
            | ((clamp_max & 0xFFFF) << 16)
            | (clamp_min & 0xFFFF)
        )
        prog.append(_enc_cfg(int(CsrId.CSR_QUANT_0), q_val))
        prog.append(_enc_cfg(int(CsrId.CSR_POSTOP_0), p_val))
        prog.append(_enc_cfg(int(CsrId.CSR_PPU_ATTR), (l1_res << 32) | (out_l1_stride << 16)))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=(1 << 1) | (1 << 4)))
        prog.append(_enc("PPU_STORE", flags=(bias_en << 4) | int(DType.INT8), dst=l1_out, src0=acc_addr, src1=l1_bias))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 2))

        # TMA_STORE_2D exact valid region [m_valid, n_valid]
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (m_valid << 32) | (n_valid << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (n_valid << 16) | out_l1_stride))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 2))
        prog.append(_enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=l1_out))
        prog.append(_enc("HALT", flags=1, dst=comp_code))

        cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
        return IsgTestCase(
            seed=self.seed,
            name=f"isg_seed{self.seed}_m{m_valid}x{n_valid}xk{k_total}_g{gran}_r{res_add_en}",
            cmd_paddr=cmd_paddr,
            cmd_bytes=cmd_bytes,
            ext_bases=[base_w, 0, 0, 0, base_in, base_out, 0, 0],
            ddr_init=ddr_init,
            output_regions=[(base_out, out_total_bytes + 64)],
            expected_irq_bit=CSU_IRQ_BITS["ALL_DONE"],
            expected_comp_code=comp_code,
        )

    def generate_fault_case(self, fault_kind: str) -> IsgTestCase:
        """Generate a directed fault-injection program for TC-CORE-ISG-03."""
        cmd_paddr = 0x0001_0008_0000
        if fault_kind == "ILLEGAL_INSN":
            prog = [_enc_cfg(int(CsrId.CSR_EXT_BASE_0), 0x1234), _enc("HALT", flags=1)]
            exp_bit = CSU_IRQ_BITS["ILLEGAL_INSN"]
        elif fault_kind == "L1_OOB":
            prog = [
                _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (32 << 16)),
                _enc("TMA_LOAD_2D", flags=0, dst=0x2000, src0=0, src1=0),
                _enc("HALT", flags=1),
            ]
            exp_bit = CSU_IRQ_BITS["L1_OOB"]
        elif fault_kind == "EVENT_OVF":
            prog = [_enc("SET_EVENT", flags=0, dst=1 << 0)] * 16 + [_enc("HALT", flags=1)]
            exp_bit = CSU_IRQ_BITS["EVENT_OVF"]
        elif fault_kind == "LOOP_STACK_ERR":
            prog = [_enc("LOOP_END", flags=0, dst=0), _enc("HALT", flags=1)]
            exp_bit = CSU_IRQ_BITS["LOOP_STACK_ERR"]
        else:
            raise ValueError(f"Unknown fault_kind: {fault_kind}")

        cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
        return IsgTestCase(
            seed=self.seed,
            name=f"isg_fault_{fault_kind}_seed{self.seed}",
            cmd_paddr=cmd_paddr,
            cmd_bytes=cmd_bytes,
            ext_bases=[0x0001_0010_0000, 0, 0, 0, 0, 0, 0, 0],
            ddr_init=[],
            output_regions=[],
            expected_irq_bit=exp_bit,
            expected_comp_code=0,
        )
