"""Multi-Template Deterministic State-Ledger L2 Instruction Stream Generator (ISG).

Design-Doc: verif/docs/4.1_hw_dv_lld.md
Sections: §1.3, §4.1, §4.2, §4.3, §5.2, §7.2, §7.4
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc

Provides 5 independent randomized templates achieving 100% RTL hit rate across all
24 Phase 2A-2 active P1/Vision ISA instructions:
  Template A: GEMM + PPU + single-level K-loop (non-aligned tails, Bias/ReLU/CLAMP/RELU6/Residual)
  Template B: True concurrent multi-pipe Ping-Pong overlap (L1 pp_xor + RAW/WAR dual events)
  Template C: 2-4 level nested HW loops (reset_on_exit=1, static & dynamic cnt==0 skip, neg step)
  Template D: Full 4 VEC ops (ADD/SUB/MUL/MAX, row_bcast, INT8/INT32, scalar) + TMA_COPY_L1 + MXU/PPU
  Template E: Phase 2A-2 Vision CNN concurrent pipeline (TMA_LOAD_IM2COL 0/1, MXU, PPU INT8/UINT8/FP16,
              LUT_SRAM dynamic reload + VEC_SFU, TMA_RESIZE || TMA_ST Port M1 RR, VEC_CAST + VEC_FMA)

Plus full 6-fault directed generator (ILLEGAL_INSN, L1_OOB, AXI_BUS_ERR, EVENT_OVF,
LOOP_STACK_ERR, WDT_TIMEOUT) runnable on BOTH PVModel and Verilator RTL.
"""
from __future__ import annotations

import random
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from sw.compiler.ir.npu_isa_v1 import (
    CSU_IRQ_BITS,
    CsrId,
    DType,
    INSTRUCTIONS,
    ONCHIP_ADDR_MAP,
    PipeId,
)
from verif.pv_model.isa_decode import ITER1_P1_MNEMONICS, PHASE2A2_VISION_MNEMONICS, decode_u64
from verif.pv_model.npu_pv_model import AXI_RESP_SLVERR, PvConfig, PvMemoryModel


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
    template: str = "A"
    inject_slverr_addr: int = 0
    requires_short_wdt: bool = False
    meta: Dict[str, object] = field(default_factory=dict)

    def build_pv_memory(self) -> PvMemoryModel:
        mem = PvMemoryModel()
        mem.write_bytes(self.cmd_paddr, self.cmd_bytes)
        for addr, data in self.ddr_init:
            mem.write_bytes(addr, data)
        if self.inject_slverr_addr != 0:
            mem.add_fault_range(self.inject_slverr_addr, 32, AXI_RESP_SLVERR)
        return mem


def count_executed_mnemonics(tc: IsgTestCase) -> Dict[str, int]:
    """Compute exact dynamic executed instruction counts per mnemonic for a valid program."""
    words = [
        int.from_bytes(tc.cmd_bytes[i : i + 8], "little")
        for i in range(0, len(tc.cmd_bytes), 8)
    ]
    cfg = PvConfig()  # Phase 2A-2 default profile (24 active vision/core mnemonics)
    counts: Dict[str, int] = {}
    sreg = [0] * 256
    sreg[2] = 1
    loop_active = [False] * 4
    loop_start = [0] * 4
    loop_cnt = [0] * 4
    pc = 0
    steps = 0
    while pc < len(words) and steps < 500_000:
        steps += 1
        try:
            insn = decode_u64(words[pc], cfg, pc)
        except Exception:
            break
        m = insn.mnemonic
        counts[m] = counts.get(m, 0) + 1
        if m == "HALT":
            break
        elif m == "MOVI":
            is_fp16 = insn.flags & 1
            val = insn.src1 if is_fp16 else ((insn.src0 << 16) | insn.src1)
            if 0xF004 <= insn.dst <= 0xF0FF:
                sreg[insn.dst - 0xF000] = val
            pc += 1
        elif m == "LOOP_BEGIN":
            lvl = insn.flags & 0x3
            dyn = (insn.flags >> 2) & 1
            cnt = (sreg[insn.dst - 0xF000] & 0xFFFF) if (dyn and 0xF000 <= insn.dst <= 0xF0FF) else insn.dst
            if cnt == 0:
                pc = pc + 1 + insn.src0
            else:
                loop_active[lvl] = True
                loop_start[lvl] = pc + 1
                loop_cnt[lvl] = cnt
                pc += 1
        elif m == "LOOP_END":
            lvl = insn.flags & 0x3
            if not loop_active[lvl]:
                break
            if loop_cnt[lvl] > 1:
                loop_cnt[lvl] -= 1
                pc = loop_start[lvl]
            else:
                loop_active[lvl] = False
                pc += 1
        else:
            pc += 1
    return counts


class NpuIsg:
    """Deterministic Python state-ledger ISG (zero SMT overhead, 100% reproducible by seed)."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    def _rand_i8(self) -> int:
        r = self.rng
        mode = r.random()
        if mode < 0.06:
            return -128
        if mode < 0.12:
            return 127
        return r.randint(-32, 32)

    def _make_bases(self, high_48b_addr: bool) -> Tuple[int, int, int, int]:
        hi = (self.rng.randint(1, 15) << 32) if high_48b_addr else 0
        return (
            hi | 0x0010_0000,  # base_w (0)
            hi | 0x0020_0000,  # base_in (4)
            hi | 0x0030_0000,  # base_out (5)
            hi | 0x0008_0000,  # cmd_paddr (64B aligned)
        )

    def generate_by_template(self, template: str, *, high_48b_addr: bool = True) -> IsgTestCase:
        t = template.upper()
        if t == "A":
            return self.generate_gemm_ppu_program(high_48b_addr=high_48b_addr)
        if t == "B":
            return self.generate_pingpong_overlap_program(high_48b_addr=high_48b_addr)
        if t == "C":
            return self.generate_nested_loop_program(high_48b_addr=high_48b_addr)
        if t == "D":
            return self.generate_vec_copy_mixed_program(high_48b_addr=high_48b_addr)
        if t == "E":
            return self.generate_vision_cnn_program(high_48b_addr=high_48b_addr)
        raise ValueError(f"Unknown template: {template}")

    # =========================================================================
    # Template A: GEMM + PPU + Single-Level K-loop (non-aligned tails & postops)
    # =========================================================================
    def generate_gemm_ppu_program(self, *, high_48b_addr: bool = True) -> IsgTestCase:
        """Template A: randomized GEMM + PPU + single-level K-loop."""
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
        shift_u8 = r.choice([0, r.randint(1, 14)])
        clamp_min = r.choice([-128, -64, -10])
        clamp_max = r.choice([127, 64, 60])
        acc_bank = r.choice([0, 1])
        q_slot = r.randint(0, 3)
        p_slot = r.randint(0, 3)
        zpad_en = r.choice([0, 1])
        acc_addr = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"] if acc_bank == 0 else ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]
        comp_code = r.randint(1, 0xFFFE)

        base_w, base_in, base_out, cmd_paddr = self._make_bases(high_48b_addr)

        a_mat = [[self._rand_i8() for _ in range(k_total)] for _ in range(m_pad)]
        b_mat = [[self._rand_i8() for _ in range(n_pad)] for _ in range(k_total)]
        bias = [r.randint(-5000, 5000) for _ in range(n_pad)]
        scales = [r.randint(1, 1024) for _ in range(n_pad)]
        zps = [r.randint(-16, 16) for _ in range(n_pad)]
        res_mat = [[self._rand_i8() for _ in range(n_pad)] for _ in range(m_pad)]

        k_chunk_w = k_tiles_per_chunk * 8
        a_l1_stride = (k_chunk_w + 31) // 32
        out_l1_stride = (n_pad + 31) // 32

        ddr_init: List[Tuple[int, bytes]] = []
        ddr_init.append((base_in + 0, bytes(x & 0xFF for row in a_mat for x in row)))
        res_off = 0x10000
        ddr_init.append((base_in + res_off, bytes(x & 0xFF for row in res_mat for x in row)))

        b_ddr = bytearray()
        for kc in range(k_chunks):
            sub_b = [b_mat[kc * k_chunk_w + kk] for kk in range(k_chunk_w)]
            b_ddr.extend(_pack_fractal_b(sub_b, k_tiles_per_chunk, n_tiles))
        b_chunk_bytes = k_tiles_per_chunk * n_tiles * 128
        ddr_init.append((base_w + 0, bytes(b_ddr)))

        bias_off, scale_off, zp_off = 0x20000, 0x24000, 0x26000
        ddr_init.append((base_w + bias_off, struct.pack(f"<{n_pad}i", *bias)))
        ddr_init.append((base_w + scale_off, struct.pack(f"<{n_pad}H", *scales)))
        ddr_init.append((base_w + zp_off, struct.pack(f"<{n_pad}h", *zps)))

        out_total_bytes = m_valid * n_valid
        ddr_init.append((base_out + 0, bytes([0xA5] * (out_total_bytes + 64))))

        # Exercise l1_zp = 0x0000 on odd seeds when gran == 1
        if gran == 1 and (self.seed % 2 == 1):
            l1_zp = 0x0000
            l1_a = 0x0010
        else:
            l1_zp = 0x1C00
            l1_a = 0x0000
        l1_b = 0x0800
        l1_out = 0x1000
        l1_res = 0x1800
        l1_bias = 0x1A00
        l1_scale = 0x1B00

        prog: List[int] = [_enc("NOP")]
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

        prog.append(_enc_cfg(int(CsrId.CSR_MXU_SHAPE), (m_tiles << 28) | (n_tiles << 14) | k_tiles_per_chunk))
        prog.append(_enc("AGU_INIT", flags=0, dst=0, src0=0, src1=0))
        prog.append(_enc("AGU_STEP", flags=0, dst=0, src0=k_chunk_w))
        prog.append(_enc("AGU_INIT", flags=1, dst=0, src0=0, src1=0))
        prog.append(_enc("AGU_STEP", flags=1, dst=(b_chunk_bytes >> 16), src0=(b_chunk_bytes & 0xFFFF)))

        # Chunk 0 (acc_en=0)
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (k_chunk_w << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (k_total << 16) | a_l1_stride))
        prog.append(_enc("TMA_LOAD_2D", flags=(zpad_en << 5) | (1 << 3) | 4, dst=l1_a, src0=0xEF00, src1=0))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), ((k_tiles_per_chunk * n_tiles) << 32) | (128 << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4))
        prog.append(_enc("TMA_LOAD_2D", flags=(1 << 3) | 0, dst=l1_b, src0=0xEF01, src1=0))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0))
        prog.append(_enc("MXU_GEMM", flags=(1 << 5) | (0 << 4) | int(DType.INT8), dst=acc_addr, src0=l1_a, src1=l1_b))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1))

        if k_chunks >= 2:
            prog.append(_enc("AGU_INIT", flags=0, dst=0, src0=k_chunk_w, src1=0))
            prog.append(_enc("AGU_INIT", flags=1, dst=(b_chunk_bytes >> 16), src0=(b_chunk_bytes & 0xFFFF), src1=0))
            body = [
                _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_LD), dst=1 << 1),
                _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (k_chunk_w << 16)),
                _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (k_total << 16) | a_l1_stride),
                _enc("TMA_LOAD_2D", flags=(zpad_en << 5) | (1 << 3) | 4, dst=l1_a, src0=0xEF00, src1=0),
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
        prog.append(_enc_cfg(int(CsrId.CSR_QUANT_0) + q_slot, q_val))
        prog.append(_enc_cfg(int(CsrId.CSR_POSTOP_0) + p_slot, p_val))
        prog.append(_enc_cfg(int(CsrId.CSR_PPU_ATTR), (l1_res << 32) | (out_l1_stride << 16) | (p_slot << 2) | q_slot))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=(1 << 1) | (1 << 4)))
        prog.append(_enc("PPU_STORE", flags=(bias_en << 4) | int(DType.INT8), dst=l1_out, src0=acc_addr, src1=l1_bias))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 2))

        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (m_valid << 32) | (n_valid << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (n_valid << 16) | out_l1_stride))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 2))
        prog.append(_enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=l1_out))
        prog.append(_enc("HALT", flags=1, dst=comp_code))

        cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
        return IsgTestCase(
            seed=self.seed,
            name=f"tplA_seed{self.seed}_m{m_valid}x{n_valid}xk{k_total}_g{gran}_r{res_add_en}",
            cmd_paddr=cmd_paddr,
            cmd_bytes=cmd_bytes,
            ext_bases=[base_w, 0, 0, 0, base_in, base_out, 0, 0],
            ddr_init=ddr_init,
            output_regions=[(base_out, out_total_bytes + 64)],
            expected_irq_bit=CSU_IRQ_BITS["ALL_DONE"],
            expected_comp_code=comp_code,
            template="A",
        )

    # =========================================================================
    # Template B: True Concurrent Multi-Pipe Ping-Pong Overlap (L1 pp_xor + RAW/WAR)
    # =========================================================================
    def generate_pingpong_overlap_program(self, *, high_48b_addr: bool = True) -> IsgTestCase:
        """Template B: True concurrent TMA_LD || MXU Ping-Pong overlap via L1 pp_xor & RAW/WAR events."""
        r = self.rng
        m_tiles = r.choice([1, 2])
        n_tiles = r.choice([1, 2])
        k_chunks = r.choice([3, 4, 5, 6])
        k_tiles_per_chunk = r.choice([1, 2, 4])
        m_valid = r.choice([m_tiles * 16, max(1, m_tiles * 16 - r.randint(1, 5))])
        n_valid = r.choice([n_tiles * 16, max(1, n_tiles * 16 - r.randint(1, 5))])
        m_pad = m_tiles * 16
        n_pad = n_tiles * 16
        k_chunk_w = k_tiles_per_chunk * 8
        k_total = k_chunks * k_chunk_w

        bias_en = r.choice([0, 1])
        act_type = r.choice([0, 1, 2, 3])
        round_mode = r.choice([0, 1])
        shift_u8 = r.randint(5, 13)
        scale_u16 = r.randint(64, 512)
        zp_i16 = r.randint(-12, 12)
        acc_bank = r.choice([0, 1])
        acc_addr = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"] if acc_bank == 0 else ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]
        comp_code = r.randint(1, 0xFFFE)

        base_w, base_in, base_out, cmd_paddr = self._make_bases(high_48b_addr)

        a_mat = [[self._rand_i8() for _ in range(k_total)] for _ in range(m_pad)]
        b_mat = [[self._rand_i8() for _ in range(n_pad)] for _ in range(k_total)]
        bias = [r.randint(-3000, 3000) for _ in range(n_pad)]

        a_l1_stride = (k_chunk_w + 31) // 32
        out_l1_stride = (n_pad + 31) // 32
        b_chunk_bytes = k_tiles_per_chunk * n_tiles * 128

        ddr_init: List[Tuple[int, bytes]] = []
        ddr_init.append((base_in + 0, bytes(x & 0xFF for row in a_mat for x in row)))
        b_ddr = bytearray()
        for kc in range(k_chunks):
            sub_b = [b_mat[kc * k_chunk_w + kk] for kk in range(k_chunk_w)]
            b_ddr.extend(_pack_fractal_b(sub_b, k_tiles_per_chunk, n_tiles))
        ddr_init.append((base_w + 0, bytes(b_ddr)))
        bias_off = 0x20000
        ddr_init.append((base_w + bias_off, struct.pack(f"<{n_pad}i", *bias)))
        out_total_bytes = m_valid * n_valid
        ddr_init.append((base_out + 0, bytes([0xA5] * (out_total_bytes + 64))))

        # Ping/Pong inside BG0 (A: 0x0000 ^ 0x0200) & BG1 (B: 0x0800 ^ 0x0200)
        pp_xor = 0x0200
        l1_ping_a, l1_pong_a = 0x0000, 0x0000 ^ pp_xor
        l1_ping_b, l1_pong_b = 0x0800, 0x0800 ^ pp_xor
        l1_out = 0x1000
        l1_bias = 0x1800

        prog: List[int] = [_enc("NOP")]
        if bias_en:
            prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | ((n_pad * 4) << 16)))
            prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), ((n_pad * 4) << 16) | (n_tiles * 2)))
            prog.append(_enc("TMA_LOAD_2D", flags=0, dst=l1_bias, src0=(bias_off >> 16), src1=(bias_off & 0xFFFF)))
            prog.append(_enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 4))

        # Setup 6 AGUs: 0=LD_A(Ping), 1=MXU_A(Pong), 2=LD_B(Ping), 3=MXU_B(Pong), 4=EXT_A, 5=EXT_B
        prog.append(_enc("AGU_INIT", flags=(1 << 3) | 0, dst=pp_xor, src0=l1_ping_a, src1=0b0001))
        prog.append(_enc("AGU_INIT", flags=(1 << 3) | 1, dst=pp_xor, src0=l1_pong_a, src1=0b0001))
        prog.append(_enc("AGU_INIT", flags=(1 << 3) | 2, dst=pp_xor, src0=l1_ping_b, src1=0b0001))
        prog.append(_enc("AGU_INIT", flags=(1 << 3) | 3, dst=pp_xor, src0=l1_pong_b, src1=0b0001))
        prog.append(_enc("AGU_INIT", flags=4, dst=((2 * k_chunk_w) >> 16), src0=((2 * k_chunk_w) & 0xFFFF), src1=0))
        prog.append(_enc("AGU_STEP", flags=4, dst=(k_chunk_w >> 16), src0=(k_chunk_w & 0xFFFF)))
        prog.append(_enc("AGU_INIT", flags=5, dst=((2 * b_chunk_bytes) >> 16), src0=((2 * b_chunk_bytes) & 0xFFFF), src1=0))
        prog.append(_enc("AGU_STEP", flags=5, dst=(b_chunk_bytes >> 16), src0=(b_chunk_bytes & 0xFFFF)))

        prog.append(_enc_cfg(int(CsrId.CSR_MXU_SHAPE), (m_tiles << 28) | (n_tiles << 14) | k_tiles_per_chunk))

        # Prologue: Load Chunk 0 -> Ping; then overlap Load Chunk 1 -> Pong || MXU Chunk 0 (Ping)!
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (k_chunk_w << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (k_total << 16) | a_l1_stride))
        prog.append(_enc("TMA_LOAD_2D", flags=4, dst=l1_ping_a, src0=0, src1=0))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), ((k_tiles_per_chunk * n_tiles) << 32) | (128 << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4))
        prog.append(_enc("TMA_LOAD_2D", flags=0, dst=l1_ping_b, src0=0, src1=0))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0))  # RAW for C0

        # Enqueue MXU C0 wait (does NOT stall TMA_LD!)
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0))
        # Immediately enqueue TMA_LD C1 -> Pong concurrently with MXU C0!
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (k_chunk_w << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (k_total << 16) | a_l1_stride))
        prog.append(_enc("TMA_LOAD_2D", flags=4, dst=l1_pong_a, src0=(k_chunk_w >> 16), src1=(k_chunk_w & 0xFFFF)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), ((k_tiles_per_chunk * n_tiles) << 32) | (128 << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4))
        prog.append(_enc("TMA_LOAD_2D", flags=0, dst=l1_pong_b, src0=(b_chunk_bytes >> 16), src1=(b_chunk_bytes & 0xFFFF)))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0))  # RAW for C1
        # Issue MXU C0 on Ping -> emits WAR evt1 when Ping becomes free!
        prog.append(_enc("MXU_GEMM", flags=(1 << 5) | (0 << 4) | int(DType.INT8), dst=acc_addr, src0=l1_ping_a, src1=l1_ping_b))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1))     # WAR: Ping free!

        # Steady-State Overlap Loop: k_chunks - 2 iterations
        # Each iteration: TMA_LD waits WAR(evt1) and prefetches next chunk into @AGU0/@AGU2,
        # while MXU waits RAW(evt0) and computes current chunk from @AGU1/@AGU3!
        body = [
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_LD), dst=1 << 1),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (m_pad << 32) | (k_chunk_w << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (k_total << 16) | a_l1_stride),
            _enc("TMA_LOAD_2D", flags=(1 << 3) | 4, dst=0xEF00, src0=0xEF04, src1=0),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), ((k_tiles_per_chunk * n_tiles) << 32) | (128 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4),
            _enc("TMA_LOAD_2D", flags=(1 << 3) | 0, dst=0xEF02, src0=0xEF05, src1=0),
            _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            _enc("MXU_GEMM", flags=(1 << 5) | (1 << 4) | int(DType.INT8), dst=acc_addr, src0=0xEF01, src1=0xEF03),
            _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1),
        ]
        prog.append(_enc("LOOP_BEGIN", flags=0, dst=k_chunks - 2, src0=len(body) + 1))
        prog.extend(body)
        prog.append(_enc("LOOP_END", flags=0, dst=0b0011_1111))

        # Epilogue: drain last WAR evt1, wait last RAW evt0, run final MXU on @AGU0/@AGU2 (no flip on loop exit!)
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_LD), dst=1 << 1))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0))
        prog.append(_enc("MXU_GEMM", flags=(1 << 5) | (1 << 4) | int(DType.INT8), dst=acc_addr, src0=0xEF00, src1=0xEF02))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 2))

        q_val = (shift_u8 << 32) | (scale_u16 << 16) | (zp_i16 & 0xFFFF)
        p_val = (round_mode << 35) | (act_type << 32) | (127 << 16) | (0xFF80)
        prog.append(_enc_cfg(int(CsrId.CSR_QUANT_0), q_val))
        prog.append(_enc_cfg(int(CsrId.CSR_POSTOP_0), p_val))
        prog.append(_enc_cfg(int(CsrId.CSR_PPU_ATTR), (out_l1_stride << 16)))
        ppu_wait = (1 << 2) | ((1 << 4) if bias_en else 0)
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=ppu_wait))
        prog.append(_enc("PPU_STORE", flags=(bias_en << 4) | int(DType.INT8), dst=l1_out, src0=acc_addr, src1=l1_bias))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 3))

        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (m_valid << 32) | (n_valid << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (n_valid << 16) | out_l1_stride))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 3))
        prog.append(_enc("TMA_STORE_2D", flags=5, dst=0, src0=0, src1=l1_out))
        prog.append(_enc("HALT", flags=1, dst=comp_code))

        cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
        return IsgTestCase(
            seed=self.seed,
            name=f"tplB_pp_seed{self.seed}_m{m_valid}x{n_valid}xk{k_total}_kc{k_chunks}",
            cmd_paddr=cmd_paddr,
            cmd_bytes=cmd_bytes,
            ext_bases=[base_w, 0, 0, 0, base_in, base_out, 0, 0],
            ddr_init=ddr_init,
            output_regions=[(base_out, out_total_bytes + 64)],
            expected_irq_bit=CSU_IRQ_BITS["ALL_DONE"],
            expected_comp_code=comp_code,
            template="B",
            meta={"k_chunks": k_chunks},
        )

    # =========================================================================
    # Template C: 2-4 Level Nested Hardware Loops (reset_on_exit + cnt==0 skip)
    # =========================================================================
    def generate_nested_loop_program(self, *, high_48b_addr: bool = True) -> IsgTestCase:
        """Template C: 2, 3, or 4-level nested LOOP_BEGIN/END with reset_on_exit & cnt==0 skip."""
        r = self.rng
        depth = [2, 3, 4][self.seed % 3]
        counts = [r.randint(2, 3) for _ in range(depth)]
        total_iters = 1
        for c in counts:
            total_iters *= c
        comp_code = r.randint(1, 0xFFFE)
        base_w, base_in, base_out, cmd_paddr = self._make_bases(high_48b_addr)

        # Prepare 8 distinct 32B source lines in DDR (4 ping @ 0x0000..0x0003, 4 pong @ 0x0100..0x0103)
        n_src_lines = 4
        ping_data = [bytes([(self.seed * 7 + ln * 19 + b) & 0xFF for b in range(32)]) for ln in range(n_src_lines)]
        pong_data = [bytes([(self.seed * 13 + ln * 23 + b + 0x80) & 0xFF for b in range(32)]) for ln in range(n_src_lines)]
        ddr_init: List[Tuple[int, bytes]] = [
            (base_in + 0x0000, b"".join(ping_data)),
            (base_in + 0x0100, b"".join(pong_data)),
            (base_out + 0x0000, bytes([0xA5] * (total_iters * 32 + 64))),
        ]

        # Choose positive (+1 from 0x0000) or negative (-1 from 0x0003) innermost L1 walk
        neg_step = r.choice([False, True])
        inner_lvl = depth - 1
        reset_lvl = inner_lvl
        l1_init = 0x0003 if neg_step else 0x0000
        l1_step = (-1) & 0xFFFF_FFFF if neg_step else 1
        pp_xor = 0x0100

        prog: List[int] = [
            _enc("NOP"),
            # Preload ping lines -> L1 0x0000..0x0003, pong lines -> L1 0x0100..0x0103
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (4 << 32) | (32 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0x0000),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0100, src0=0, src1=0x0100),
            _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 0),
            # Setup S4=0 (counter), S5=1 (inc), S6=0 (dyn cnt==0 skip), S7=counts[inner_lvl] (dyn inner cnt)
            _enc("MOVI", flags=0, dst=0xF004, src0=0, src1=0),
            _enc("MOVI", flags=0, dst=0xF005, src0=0, src1=1),
            _enc("MOVI", flags=0, dst=0xF006, src0=0, src1=0),
            _enc("MOVI", flags=0, dst=0xF007, src0=0, src1=counts[inner_lvl]),
            # 1) Static cnt==0 loop skip (body has illegal G0 write -> proves exact skip!)
            _enc("LOOP_BEGIN", flags=0, dst=0, src0=2),
            _enc_cfg(int(CsrId.CSR_EXT_BASE_0), 0x1234),
            _enc("LOOP_END", flags=0, dst=0),
            # 2) Dynamic cnt==0 loop skip via S6==0
            _enc("LOOP_BEGIN", flags=(1 << 2) | 0, dst=0xF006, src0=2),
            _enc_cfg(int(CsrId.CSR_EXT_BASE_0), 0x5678),
            _enc("LOOP_END", flags=0, dst=0),
            # AGU0: EXT output offset, step +32 on ALL active levels so every iter writes next 32B slot
            _enc("AGU_INIT", flags=0, dst=0, src0=0, src1=0),
        ]
        for lvl in range(depth):
            prog.append(_enc("AGU_STEP", flags=(lvl << 3) | 0, dst=0, src0=32))

        # AGU1: L1 source line with reset_on_exit=1 on inner_lvl AND pp_xor toggling on lvl=0!
        prog.append(
            _enc(
                "AGU_INIT",
                flags=(1 << 4) | (1 << 3) | 1,
                dst=pp_xor,
                src0=l1_init,
                src1=(reset_lvl << 4) | 0b0001,  # pp flips on outer lvl=0, base resets on inner_lvl exit!
            )
        )
        prog.append(
            _enc(
                "AGU_STEP",
                flags=(inner_lvl << 3) | 1,
                dst=(l1_step >> 16) & 0xFFFF,
                src0=l1_step & 0xFFFF,
            )
        )

        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (1 << 32) | (32 << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (32 << 16) | 1))

        # Emit nested LOOP_BEGIN(0..depth-1)
        body_insns = [
            _enc("TMA_STORE_2D", flags=(1 << 3) | 5, dst=0xEF00, src0=0, src1=0xEF01),
            _enc("VEC_ADD", flags=int(DType.INT32), dst=0xF004, src0=0xF004, src1=0xF005),
        ]
        for lvl in range(depth):
            # end_pc_off = remaining nested BEGINs + body + nested ENDs + this END
            inner_depth = depth - 1 - lvl
            end_off = inner_depth * 2 + len(body_insns) + 1
            if lvl == inner_lvl:
                # Dynamic loop count from S7!
                prog.append(_enc("LOOP_BEGIN", flags=(1 << 2) | lvl, dst=0xF007, src0=end_off))
            else:
                prog.append(_enc("LOOP_BEGIN", flags=lvl, dst=counts[lvl], src0=end_off))

        prog.extend(body_insns)

        # Emit LOOP_END(depth-1 .. 0)
        for lvl in range(depth - 1, -1, -1):
            # Update AGU0 on all levels; update AGU1 on inner_lvl (step) & lvl=0 (pp_xor flip)
            upd = 0b01
            if lvl == inner_lvl or lvl == 0:
                upd |= 0b10
            prog.append(_enc("LOOP_END", flags=lvl, dst=upd))

        # Sync VEC scalar S4 via WAIT_EVENT(PIPE_ISSUE=7), store S4 to DDR base_out + total_iters*32
        prog.append(_enc("SET_EVENT", flags=int(PipeId.VEC), dst=1 << 2))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.ISSUE), dst=1 << 2))
        prog.append(_enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 32) | (1 << 16) | 1))
        prog.append(_enc("VEC_ADD", flags=(1 << 4) | int(DType.INT32), dst=0x0200, src0=0xF004, src1=0xF000))
        prog.append(_enc("SET_EVENT", flags=int(PipeId.VEC), dst=1 << 3))
        prog.append(_enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 3))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (1 << 32) | (4 << 16)))
        prog.append(_enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (4 << 16) | 1))
        cnt_off = total_iters * 32
        prog.append(_enc("TMA_STORE_2D", flags=5, dst=(cnt_off >> 16), src0=(cnt_off & 0xFFFF), src1=0x0200))
        prog.append(_enc("HALT", flags=1, dst=comp_code))

        cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
        return IsgTestCase(
            seed=self.seed,
            name=f"tplC_nest{depth}_seed{self.seed}_it{total_iters}_{'neg' if neg_step else 'pos'}",
            cmd_paddr=cmd_paddr,
            cmd_bytes=cmd_bytes,
            ext_bases=[base_w, 0, 0, 0, base_in, base_out, 0, 0],
            ddr_init=ddr_init,
            output_regions=[(base_out, total_iters * 32 + 64)],
            expected_irq_bit=CSU_IRQ_BITS["ALL_DONE"],
            expected_comp_code=comp_code,
            template="C",
            meta={"depth": depth, "total_iters": total_iters, "neg_step": neg_step},
        )

    # =========================================================================
    # Template D: Full 4 VEC Ops + TMA_COPY_L1 (1D/2D) + Mixed MXU/PPU/VEC
    # =========================================================================
    def generate_vec_copy_mixed_program(self, *, high_48b_addr: bool = True) -> IsgTestCase:
        """Template D: MXU -> PPU -> TMA_COPY_L1 (1D+2D) -> VEC_ADD/SUB/MUL/MAX (+row_bcast/scalar)."""
        r = self.rng
        comp_code = r.randint(1, 0xFFFE)
        base_w, base_in, base_out, cmd_paddr = self._make_bases(high_48b_addr)

        # 16x16 INT8 GEMM (K=16 -> 2 K-tiles) -> PPU -> TMA_COPY_L1 (1D & 2D tail) -> 4 VEC ops
        a_mat = [[self._rand_i8() for _ in range(16)] for _ in range(16)]
        b_mat = [[self._rand_i8() for _ in range(16)] for _ in range(16)]
        aux_vec = [[self._rand_i8() for _ in range(16)] for _ in range(16)]
        bcast_i8 = [self._rand_i8() for _ in range(16)]
        # Also prepare INT32 vectors (2 rows x 6 elems = 24B/row)
        a32 = [r.choice([-2147483648, 2147483647, r.randint(-50000, 50000)]) for _ in range(16)]
        b32 = [r.choice([-1, 1, r.randint(-50000, 50000)]) for _ in range(16)]

        s_add = r.randint(-20, 20) & 0xFFFF
        s_mul = r.choice([-3, -2, 2, 3]) & 0xFFFF
        s_max = r.randint(-15, 15) & 0xFFFF
        sat0 = r.choice([0, 1])
        sat1 = r.choice([0, 1])
        cp_rows = r.randint(4, 12)
        cp_row_bytes = r.choice([11, 13, 15, 16])  # exercises non-aligned 2D tail clipping!
        vec_len = r.choice([11, 13, 15, 16])

        ddr_init: List[Tuple[int, bytes]] = [
            (base_in + 0x0000, bytes(x & 0xFF for row in a_mat for x in row)),
            (base_w + 0x0000, _pack_fractal_b(b_mat, 2, 1)),
            (base_in + 0x0200, bytes(x & 0xFF for row in aux_vec for x in row)),
            (base_in + 0x0400, bytes(x & 0xFF for x in bcast_i8) + bytes(16)),
            (base_in + 0x0500, bytes([0xEE] * (16 * 32))),  # sentinel prefill for tail checks
            (base_in + 0x0800, struct.pack("<16i", *a32)),
            (base_in + 0x0900, struct.pack("<16i", *b32)),
            (base_out + 0x0000, bytes([0xA5] * 0x1000)),
        ]

        # L1 layout:
        #   BG0: 0x0000=A(16 lines), 0x0020=aux(16 lines), 0x0040=bcast_i8(1 line),
        #        0x0050=a32(2 lines), 0x0060=b32(2 lines)
        #   BG1: 0x0800=B(8 lines)
        #   BG2: 0x1000=PPU_out(16 lines), 0x1020=copy1d(16 lines), 0x1040=vec_add,
        #        0x1060=vec_sub, 0x1080=vec_mul, 0x10A0=vec_max, 0x10C0=vec32_out
        #   BG3: 0x1800=copy2d_dst (prefilled with 0xEE!)
        prog: List[int] = [
            _enc("NOP"),
            # Load A (16x16), B (2x128B), aux (16x16), bcast (1x32B), sentinel->0x1800, a32/b32
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (16 << 32) | (16 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (16 << 16) | 1),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0x0000),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0020, src0=0, src1=0x0200),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (2 << 32) | (128 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4),
            _enc("TMA_LOAD_2D", flags=0, dst=0x0800, src0=0, src1=0x0000),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (32 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0040, src0=0, src1=0x0400),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (16 << 32) | (32 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            _enc("TMA_LOAD_2D", flags=4, dst=0x1800, src0=0, src1=0x0500),
            _enc("TMA_LOAD_2D", flags=4, dst=0x1040, src0=0, src1=0x0500),
            _enc("TMA_LOAD_2D", flags=4, dst=0x10A0, src0=0, src1=0x0500),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (2 << 32) | (32 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0050, src0=0, src1=0x0800),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0060, src0=0, src1=0x0900),
            _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 0),

            # MXU_GEMM 1x1x2 -> ACC0
            _enc_cfg(int(CsrId.CSR_MXU_SHAPE), (1 << 28) | (1 << 14) | 2),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
            _enc("MXU_GEMM", flags=(1 << 5) | int(DType.INT8), dst=ONCHIP_ADDR_MAP["ACC_BANK0_BASE"], src0=0x0000, src1=0x0800),
            _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 1),

            # PPU_STORE ACC0 -> 0x1000
            _enc_cfg(int(CsrId.CSR_QUANT_0), (7 << 32) | (128 << 16)),
            _enc_cfg(int(CsrId.CSR_POSTOP_0), (127 << 16) | 0xFF80),
            _enc_cfg(int(CsrId.CSR_PPU_ATTR), (1 << 16)),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=1 << 1),
            _enc("PPU_STORE", flags=int(DType.INT8), dst=0x1000, src0=ONCHIP_ADDR_MAP["ACC_BANK0_BASE"], src1=0),
            _enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 2),

            # TMA_COPY_L1 (1D copy 16 lines 0x1000 -> 0x1020) AND (2D non-aligned copy -> 0x1800)
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 2),
            _enc("TMA_COPY_L1", flags=0, dst=0x1020, src0=0x1000, src1=16),
            _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (cp_rows << 32) | (cp_row_bytes << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (32 << 16) | 1),
            _enc("TMA_COPY_L1", flags=1, dst=0x1800, src0=0x1020, src1=1),
            _enc("SET_EVENT", flags=int(PipeId.TMA_ST), dst=1 << 3),

            # MOVI scalar constants (both 32-bit & fp16_low)
            _enc("MOVI", flags=0, dst=0xF004, src0=(0xFFFF if (s_add & 0x8000) else 0), src1=s_add),
            _enc("MOVI", flags=0, dst=0xF005, src0=(0xFFFF if (s_mul & 0x8000) else 0), src1=s_mul),
            _enc("MOVI", flags=0, dst=0xF006, src0=(0xFFFF if (s_max & 0x8000) else 0), src1=s_max),
            _enc("MOVI", flags=1, dst=0xF007, src0=0, src1=5),

            # VEC pipeline: 1-lane scalar + full 4 ops (ADD row_bcast, SUB vec, MUL scalar, MAX scalar + INT32)
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.VEC), dst=1 << 3),
            # 1-lane scalar: S10 = S4 + S7
            _enc("VEC_ADD", flags=int(DType.INT32), dst=0xF00A, src0=0xF004, src1=0xF007),
            # 1) VEC_ADD with row_bcast_en=1 & non-aligned vec_len (0x1020 + bcast(0x0040) -> 0x1040)
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 47) | (16 << 32) | (vec_len << 16) | 1),
            _enc("VEC_ADD", flags=(sat0 << 5) | int(DType.INT8), dst=0x1040, src0=0x1020, src1=0x0040),
            # 2) VEC_SUB elementwise (0x1040 - aux(0x0020) -> 0x1060)
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (16 << 32) | (16 << 16) | 0),  # row_stride=0 auto!
            _enc("VEC_SUB", flags=(sat1 << 5) | int(DType.INT8), dst=0x1060, src0=0x1040, src1=0x0020),
            # 3) VEC_MUL with src1_scalar=1 (0x1060 * S5 -> 0x1080)
            _enc("VEC_MUL", flags=(1 << 5) | (1 << 4) | int(DType.INT8), dst=0x1080, src0=0x1060, src1=0xF005),
            # 4) VEC_MAX with src1_scalar=1 (max(0x1080, S10) -> 0x10A0, non-aligned vec_len)
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (16 << 32) | (vec_len << 16) | 1),
            _enc("VEC_MAX", flags=(1 << 4) | int(DType.INT8), dst=0x10A0, src0=0x1080, src1=0xF00A),
            # 5) INT32 VEC_ADD/SUB/MUL/MAX chain (2 rows x 6 elems)
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (2 << 32) | (6 << 16) | 1),
            _enc("VEC_ADD", flags=(1 << 5) | int(DType.INT32), dst=0x10C0, src0=0x0050, src1=0x0060),
            _enc("VEC_SUB", flags=(1 << 5) | int(DType.INT32), dst=0x10C4, src0=0x10C0, src1=0x0060),
            _enc("VEC_MUL", flags=(1 << 5) | int(DType.INT32), dst=0x10C8, src0=0x0050, src1=0x0060),
            _enc("VEC_MAX", flags=int(DType.INT32), dst=0x10CC, src0=0x10C4, src1=0x10C8),
            _enc("SET_EVENT", flags=int(PipeId.VEC), dst=1 << 4),

            # Store copy2d (0x1800, 16x32B), vec_add (0x1040), vec_max (0x10A0), and vec32 (0x10CC) to DDR
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 4),
            _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (16 << 32) | (32 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (32 << 16) | 1),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0000, src1=0x1800),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0200, src1=0x1040),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0400, src1=0x10A0),
            _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (2 << 32) | (24 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (24 << 16) | 1),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0600, src1=0x10CC),
            _enc("HALT", flags=1, dst=comp_code),
        ]

        cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
        return IsgTestCase(
            seed=self.seed,
            name=f"tplD_vec_copy_seed{self.seed}_cp{cp_rows}x{cp_row_bytes}_vl{vec_len}",
            cmd_paddr=cmd_paddr,
            cmd_bytes=cmd_bytes,
            ext_bases=[base_w, 0, 0, 0, base_in, base_out, 0, 0],
            ddr_init=ddr_init,
            output_regions=[(base_out, 0x0700)],
            expected_irq_bit=CSU_IRQ_BITS["ALL_DONE"],
            expected_comp_code=comp_code,
            template="D",
        )

    # =========================================================================
    # Template E: Phase 2A-2 Vision CNN Concurrent Pipeline (TC-DV-V10)
    #   TMA_LOAD_IM2COL (0/1) -> MXU -> PPU (INT8/UINT8/FP16) -> LUT_SRAM reload
    #   + VEC_SFU -> TMA_RESIZE || TMA_ST (Port M1 RR) -> VEC_CAST + VEC_FMA
    # =========================================================================
    def generate_vision_cnn_program(self, *, high_48b_addr: bool = True) -> IsgTestCase:
        """Template E: randomized Phase 2A-2 Vision CNN multi-pipe concurrent program."""
        r = self.rng
        comp_code = r.randint(1, 0xFFFE)
        base_w, base_in, base_out, cmd_paddr = self._make_bases(high_48b_addr)
        hi_mask = base_w & ~0xFFFF_FFFF
        base_fmap = hi_mask | 0x0040_0000
        base_lut = hi_mask | 0x0050_0000

        # 1) Choose Im2Col geometry feeding 16x(k_tiles*8) directly into MXU_GEMM
        im2_cfg = r.choice([
            # (in_h, in_w, in_c, kh, kw, sh, sw, pad_t, pad_l, out_w, ic_b, k_tiles)
            (6, 6, 4, 2, 2, 1, 1, 1, 1, 6, 4, 2),   # k_eff=16 -> 1 line/row, k_tiles=2
            (6, 6, 8, 2, 2, 1, 1, 0, 0, 5, 8, 4),   # k_eff=32 -> 1 line/row, k_tiles=4
            (6, 6, 4, 3, 3, 1, 1, 1, 1, 6, 4, 8),   # k_eff=36 -> 2 lines/row (64B), k_tiles=8
            (8, 8, 8, 2, 2, 2, 2, 0, 0, 4, 8, 4),   # stride=2, k_eff=32, k_tiles=4
        ])
        in_h, in_w, in_c, kh, kw, sh, sw, pad_t, pad_l, out_w, ic_b, k_tiles = im2_cfg
        ow_start = r.randint(0, out_w - 1)
        pad_en = r.choice([0, 1])
        pad_val = r.choice([0x00, 0x80, 0x8B, 0xFE])
        fmap_off = r.choice([0x0100, 0x0FD5, 0x0FE8])  # includes 4KB-crossing offsets!

        fmap_bytes = bytes(self._rand_i8() & 0xFF for _ in range(in_h * in_w * in_c))
        b_mat = [[self._rand_i8() for _ in range(16)] for _ in range(k_tiles * 8)]
        b_frac = _pack_fractal_b(b_mat, k_tiles, 1)

        # PPU output mode balanced across INT8 / UINT8 / FP16 (0x8)
        ppu_mode = ("INT8", "UINT8", "FP16")[self.seed % 3]
        acc_bank = r.choice([0, 1])
        acc_addr = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"] if acc_bank == 0 else ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]
        res_add_en = r.choice([0, 1])
        round_mode = r.choice([0, 1])
        act_type = r.choice([0, 1, 2])

        # Prepare residual lines (16 x 32B) in DDR
        if ppu_mode == "FP16":
            fp16_pool = [0x0000, 0x3C00, 0xBC00, 0x3800, 0x4000, 0xC100, 0x0200]
            res_blob = b"".join(struct.pack("<H", r.choice(fp16_pool)) for _ in range(16 * 16))
            res_dtype = int(DType.FP16)
            ppu_out_dtype = int(DType.FP16)
            ppu_row_bytes = 32
            scale_fp16 = r.choice([0x3C00, 0x3800, 0x3400, 0x4000])
            zp_fp16 = r.choice([0x0000, 0x3800, 0xB800])
            q_val = (1 << 42) | (scale_fp16 << 16) | zp_fp16
            p_val = (res_add_en << 37) | (round_mode << 35) | (act_type << 32) | (0x7BFF << 16) | 0xFBFF
        else:
            res_blob = bytes(r.randint(0, 255) for _ in range(16 * 32))
            res_dtype = r.choice([int(DType.INT8), int(DType.UINT8)])
            ppu_out_dtype = int(DType.UINT8) if ppu_mode == "UINT8" else int(DType.INT8)
            ppu_row_bytes = 16
            shift_u8 = r.randint(2, 8)
            scale_u16 = r.randint(1, 32)
            zp_i16 = r.randint(0, 128) if ppu_mode == "UINT8" else r.randint(-20, 20)
            q_val = (shift_u8 << 32) | (scale_u16 << 16) | (zp_i16 & 0xFFFF)
            cmin, cmax = (0, 255) if ppu_mode == "UINT8" else (-128, 127)
            p_val = (res_add_en << 37) | (round_mode << 35) | (act_type << 32) | ((cmax & 0xFFFF) << 16) | (cmin & 0xFFFF)

        # LUT tables for 2 distinct banks (b0 reloaded dynamically to test write-snoop!)
        b0 = self.seed % 8
        b1 = (b0 + 1 + (self.seed % 6)) % 8
        lut_a = bytes((i * 3 + self.seed * 7) & 0xFF for i in range(256))
        lut_b = bytes(((255 - i) ^ (self.seed * 13)) & 0xFF for i in range(256))
        lut_a2 = bytes((i * 5 + self.seed * 11 + 19) & 0xFF for i in range(256))

        # TMA_RESIZE config (4x4 -> 4x4, c_lines=1, reading from 0x0200 [16 lines] -> 0x1200)
        rsz_mode = r.choice([0, 1])  # 0=Nearest, 1=Bilinear
        rsz_dtype = r.choice([int(DType.INT8), int(DType.UINT8)])
        rsz_sc_h = r.choice([0x4000, 0x3800, 0x4200, 0x3E00])  # mix fast m==0 & slow m!=0!
        rsz_sc_w = r.choice([0x4000, 0x3800, 0x4200, 0x3E00])
        coord_mode, align_corners = r.choice([(0, 0), (1, 0), (0, 1)])

        # VEC_CAST randomized pair + VEC_FMA dtype + UINT8 ops
        cast_dst_dt = r.choice([int(DType.INT8), int(DType.UINT8), int(DType.INT16), int(DType.INT32), int(DType.FP16)])
        cast_src_dt = r.choice([int(DType.INT8), int(DType.UINT8)])
        cast_rm = r.choice([0, 1])
        cast_sat = r.choice([0, 1])
        fma_dt = r.choice([int(DType.INT8), int(DType.UINT8), int(DType.INT16), int(DType.INT32)])
        sfu_dt = r.choice([int(DType.INT8), int(DType.UINT8)])

        # Seed FMA inputs (3 lines @ bases[4]+0x0400) & 0xEE tail sentinel (4 lines @ bases[4]+0x0500)
        fma_init = bytes(r.randint(0, 255) for _ in range(3 * 32))
        ee_sent = bytes([0xEE] * (4 * 32))

        ddr_init: List[Tuple[int, bytes]] = [
            (base_fmap + fmap_off, fmap_bytes),
            (base_w + 0x0000, b_frac),
            (base_in + 0x0000, res_blob),
            (base_in + 0x0400, fma_init),
            (base_in + 0x0500, ee_sent),
            (base_lut + 0x0000, lut_a),
            (base_lut + 0x0100, lut_b),
            (base_lut + 0x0200, lut_a2),
            (base_out + 0x0000, bytes([0xA5] * (0x0C00 + 64))),
        ]

        csr_fmap = (int(DType.INT8) << 42) | (in_h << 28) | (in_w << 14) | in_c
        csr_kern = ((kh - 1) << 28) | ((kw - 1) << 24) | ((sh - 1) << 20) | ((sw - 1) << 16) | (pad_t << 12) | (pad_l << 4)
        csr_tile = (out_w << 37) | (0 << 26) | (ow_start << 15) | (15 << 8) | (ic_b - 1)

        # Flat layout=1 Im2Col: 2x2 taps x 4 pix = 16 lines -> L1 0x0200..0x020F
        csr_kern_flat = (1 << 28) | (1 << 24) | (1 << 12) | (1 << 4)
        csr_tile_flat = (in_w << 37) | (0 << 26) | (0 << 15) | (3 << 8) | (min(in_c, 8) - 1)

        prog: List[int] = [
            _enc("NOP"),
            # 1) TMA_LOAD_IM2COL (out_layout=0 -> L1 0x0000, 16 rows for MXU A)
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (fmap_off << 16) | 0),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), pad_val),
            _enc_cfg(int(CsrId.CSR_IM2COL_FMAP), csr_fmap),
            _enc_cfg(int(CsrId.CSR_IM2COL_KERNEL), csr_kern),
            _enc_cfg(int(CsrId.CSR_IM2COL_TILE), csr_tile),
            _enc("TMA_LOAD_IM2COL", flags=(0 << 4) | (pad_en << 3) | 1, dst=0x0000, src0=0, src1=0),
            # 2) TMA_LOAD_IM2COL (out_layout=1 -> L1 0x0200, 16 lines for SFU / RESIZE / CAST)
            _enc_cfg(int(CsrId.CSR_IM2COL_KERNEL), csr_kern_flat),
            _enc_cfg(int(CsrId.CSR_IM2COL_TILE), csr_tile_flat),
            _enc("TMA_LOAD_IM2COL", flags=(1 << 4) | (1 << 3) | 1, dst=0x0200, src0=0, src1=0),
            # 3) Load fractal B -> 0x0800, residual -> 0x0A00, fma_init -> 0x0B00, LUT_A -> Bank b0
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (k_tiles << 32) | (128 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4),
            _enc("TMA_LOAD_2D", flags=0, dst=0x0800, src0=0, src1=0),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (16 << 32) | (32 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0A00, src0=0, src1=0),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (3 << 32) | (32 << 16)),
            _enc("TMA_LOAD_2D", flags=4, dst=0x0B00, src0=0, src1=0x0400),
            # Prefill partial-line VEC destinations (0x1300, 0x1320..0x1323, 0x1330) with 0xEE sentinels
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (32 << 16)),
            _enc("TMA_LOAD_2D", flags=4, dst=0x1300, src0=0, src1=0x0500),
            _enc("TMA_LOAD_2D", flags=4, dst=0x1330, src0=0, src1=0x0500),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (4 << 32) | (32 << 16)),
            _enc("TMA_LOAD_2D", flags=4, dst=0x1320, src0=0, src1=0x0500),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (8 << 32) | (32 << 16)),
            _enc("TMA_LOAD_2D", flags=6, dst=0xE000 + b0 * 0x10, src0=0, src1=0x0000),
            _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=(1 << 0) | (1 << 1)),

            # 4) MXU_GEMM -> PPU_STORE (INT8 / UINT8 / FP16)
            _enc_cfg(int(CsrId.CSR_MXU_SHAPE), (1 << 28) | (1 << 14) | k_tiles),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.MXU), dst=1 << 0),
            _enc("MXU_GEMM", flags=(1 << 5) | int(DType.INT8), dst=acc_addr, src0=0x0000, src1=0x0800),
            _enc("SET_EVENT", flags=int(PipeId.MXU), dst=1 << 2),
            _enc_cfg(int(CsrId.CSR_QUANT_0), q_val),
            _enc_cfg(int(CsrId.CSR_POSTOP_0), p_val),
            _enc_cfg(int(CsrId.CSR_PPU_ATTR), (0x0A00 << 32) | (0 << 16) | (res_dtype << 12)),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.PPU), dst=1 << 2),
            _enc("PPU_STORE", flags=ppu_out_dtype, dst=0x1000, src0=acc_addr, src1=0),
            _enc("SET_EVENT", flags=int(PipeId.PPU), dst=1 << 3),

            # 5) VEC_SFU on Bank b0 (cold load), then dynamic reload Bank b0 + write Bank b1 -> VEC_SFU both!
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.VEC), dst=1 << 1),
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (4 << 32) | (32 << 16) | 1),
            _enc("VEC_SFU", flags=sfu_dt, dst=0x1100, src0=0x0200, src1=8 + b0),
            _enc("SET_EVENT", flags=int(PipeId.VEC), dst=1 << 4),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_LD), dst=1 << 4),
            _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (8 << 32) | (32 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (32 << 16) | 1),
            _enc("TMA_LOAD_2D", flags=6, dst=0xE000 + b1 * 0x10, src0=0, src1=0x0100),  # cross-bank
            _enc("TMA_LOAD_2D", flags=6, dst=0xE000 + b0 * 0x10, src0=0, src1=0x0200),  # same-bank snoop invalidate!
            _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=(1 << 5) | (1 << 6)),

            # 6) Concurrent Port M1 RR contention: Pipe 0 TMA_RESIZE (0x0200 -> 0x1200) || Pipe 1 TMA_STORE_2D (ppu_out)!
            _enc("MOVI", flags=0, dst=0xF004, src0=rsz_sc_h, src1=rsz_sc_w),
            _enc_cfg(int(CsrId.CSR_RESIZE_SHAPE), (4 << 36) | (4 << 24) | (4 << 12) | 4),
            _enc_cfg(int(CsrId.CSR_RESIZE_CTRL), (1 << 12) | (coord_mode << 1)),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_LD), dst=1 << 6),
            _enc("TMA_RESIZE", flags=(align_corners << 5) | (rsz_mode << 4) | rsz_dtype, dst=0x1200, src0=0x0200, src1=0xF004),
            _enc("SET_EVENT", flags=int(PipeId.TMA_LD), dst=1 << 7),
            # Pipe 1 starts concurrently once PPU done!
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=1 << 3),
            _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (16 << 32) | (ppu_row_bytes << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (32 << 16) | 1),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0000, src1=0x1000),  # base_out + 0x0000 (512B)

            # 7) Pipe 4 VEC: post-reload SFU(b0) & SFU(b1) + VEC_CAST (vec + scalar FP16) + VEC_FMA + UINT8 ops
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.VEC), dst=1 << 5),
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (4 << 32) | (32 << 16) | 1),
            _enc("VEC_SFU", flags=sfu_dt, dst=0x1110, src0=0x0200, src1=8 + b0),
            _enc("VEC_SFU", flags=sfu_dt, dst=0x1120, src0=0x0200, src1=8 + b1),
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 32) | (8 << 16) | 0),
            _enc("VEC_CAST", flags=(cast_rm << 4) | cast_dst_dt, dst=0x1300, src0=0x0200, src1=(cast_sat << 4) | cast_src_dt),
            _enc("VEC_FMA", flags=(1 << 5) | fma_dt, dst=0x0B02, src0=0x0B00, src1=0x0B01),
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 32) | (16 << 16) | 0),
            _enc("VEC_ADD", flags=(1 << 5) | int(DType.UINT8), dst=0x1320, src0=0x0B00, src1=0x0B01),
            _enc("VEC_SUB", flags=(1 << 5) | int(DType.UINT8), dst=0x1321, src0=0x0B00, src1=0x0B01),
            _enc("VEC_MUL", flags=(1 << 5) | int(DType.UINT8), dst=0x1322, src0=0x0B00, src1=0x0B01),
            _enc("VEC_MAX", flags=int(DType.UINT8), dst=0x1323, src0=0x0B00, src1=0x0B01),
            # Scalar INT16 -> FP16 zero-extension check
            _enc("MOVI", flags=0, dst=0xF00C, src0=0xDEAD, src1=0xBEEF),
            _enc("MOVI", flags=0, dst=0xF00D, src0=0xFFFF, src1=0xFFF9),
            _enc("VEC_CAST", flags=(0 << 4) | int(DType.FP16), dst=0xF00C, src0=0xF00D, src1=(1 << 4) | int(DType.INT16)),
            _enc("SET_EVENT", flags=int(PipeId.VEC), dst=1 << 8),
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.ISSUE), dst=1 << 8),
            _enc_cfg(int(CsrId.CSR_VEC_SHAPE), (1 << 32) | (1 << 16) | 1),
            _enc("VEC_ADD", flags=(1 << 4) | int(DType.INT32), dst=0x1330, src0=0xF00C, src1=0xF000),
            _enc("SET_EVENT", flags=int(PipeId.VEC), dst=1 << 9),

            # 8) Store RESIZE (0x1200, 16 lines), SFU (0x1100/1110/1120), CAST/FMA/UINT8/scalar to DDR
            _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.TMA_ST), dst=(1 << 7) | (1 << 9)),
            _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (16 << 32) | (32 << 16)),
            _enc_cfg(int(CsrId.CSR_TMA_ST_STRIDE), (32 << 16) | 1),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0200, src1=0x1200),  # 512B resize
            _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (4 << 32) | (32 << 16)),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0400, src1=0x1100),  # 128B sfu b0 (table A)
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0480, src1=0x1110),  # 128B sfu b0 (table A')
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0500, src1=0x1120),  # 128B sfu b1 (table B)
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0580, src1=0x1320),  # 128B UINT8 4-op
            _enc_cfg(int(CsrId.CSR_TMA_ST_SHAPE), (1 << 32) | (32 << 16)),
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0600, src1=0x1300),  # 32B cast
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0620, src1=0x0B02),  # 32B fma
            _enc("TMA_STORE_2D", flags=5, dst=0, src0=0x0640, src1=0x1330),  # 32B scalar fp16
            _enc("HALT", flags=1, dst=comp_code),
        ]

        cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
        return IsgTestCase(
            seed=self.seed,
            name=f"tplE_vision_seed{self.seed}_{ppu_mode}_b{b0}b{b1}_rsz{rsz_mode}",
            cmd_paddr=cmd_paddr,
            cmd_bytes=cmd_bytes,
            ext_bases=[base_w, base_fmap, 0, 0, base_in, base_out, base_lut, 0],
            ddr_init=ddr_init,
            output_regions=[(base_out, 0x0C00 + 64)],
            expected_irq_bit=CSU_IRQ_BITS["ALL_DONE"],
            expected_comp_code=comp_code,
            template="E",
            meta={"ppu_mode": ppu_mode, "b0": b0, "b1": b1, "rsz_mode": rsz_mode},
        )

    # =========================================================================
    # Full 6-Fault Directed Generator (PVModel & Verilator RTL dual-verified!)
    # =========================================================================
    def generate_fault_case(self, fault_kind: str) -> IsgTestCase:
        """Generate a directed fault-injection program for ALL 6 hardware fault codes."""
        cmd_paddr = 0x0001_0008_0000
        base_w = 0x0001_0010_0000
        base_in = 0x0002_0000_0000
        base_out = 0x0003_0000_0000
        inject_slverr = 0
        short_wdt = False

        if fault_kind == "ILLEGAL_INSN":
            prog = [_enc_cfg(int(CsrId.CSR_EXT_BASE_0), 0x1234), _enc("HALT", flags=1)]
            exp_bit = CSU_IRQ_BITS["ILLEGAL_INSN"]
        elif fault_kind == "ILLEGAL_INSN_BARRIER_P3":
            # Verify P3 BARRIER traps ILLEGAL_INSN in Iter-1 profile
            prog = [_enc("BARRIER", flags=0x11, dst=0), _enc("HALT", flags=1)]
            exp_bit = CSU_IRQ_BITS["ILLEGAL_INSN"]
        elif fault_kind == "L1_OOB":
            prog = [
                _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (32 << 16)),
                _enc("TMA_LOAD_2D", flags=0, dst=0x2000, src0=0, src1=0),
                _enc("HALT", flags=1),
            ]
            exp_bit = CSU_IRQ_BITS["L1_OOB"]
        elif fault_kind == "AXI_BUS_ERR":
            inject_slverr = base_in + 0x0040  # mid-burst SLVERR on 128B load!
            prog = [
                _enc_cfg(int(CsrId.CSR_TMA_LD_SHAPE), (1 << 32) | (128 << 16)),
                _enc_cfg(int(CsrId.CSR_TMA_LD_STRIDE), (128 << 16) | 4),
                _enc("TMA_LOAD_2D", flags=4, dst=0x0000, src0=0, src1=0),
                _enc("HALT", flags=1),
            ]
            exp_bit = CSU_IRQ_BITS["AXI_BUS_ERR"]
        elif fault_kind == "EVENT_OVF":
            prog = [_enc("SET_EVENT", flags=0, dst=1 << 0)] * 16 + [_enc("HALT", flags=1)]
            exp_bit = CSU_IRQ_BITS["EVENT_OVF"]
        elif fault_kind == "LOOP_STACK_ERR":
            prog = [_enc("LOOP_END", flags=0, dst=0), _enc("HALT", flags=1)]
            exp_bit = CSU_IRQ_BITS["LOOP_STACK_ERR"]
        elif fault_kind == "WDT_TIMEOUT":
            short_wdt = True
            prog = [
                _enc("WAIT_EVENT", flags=(1 << 3) | int(PipeId.ISSUE), dst=1 << 0),
                _enc("HALT", flags=1),
            ]
            exp_bit = CSU_IRQ_BITS["WDT_TIMEOUT"]
        else:
            raise ValueError(f"Unknown fault_kind: {fault_kind}")

        cmd_bytes = b"".join(w.to_bytes(8, "little") for w in prog)
        return IsgTestCase(
            seed=self.seed,
            name=f"isg_fault_{fault_kind}_seed{self.seed}",
            cmd_paddr=cmd_paddr,
            cmd_bytes=cmd_bytes,
            ext_bases=[base_w, 0, 0, 0, base_in, base_out, 0, 0],
            ddr_init=[],
            output_regions=[],
            expected_irq_bit=exp_bit,
            expected_comp_code=0,
            template="FAULT",
            inject_slverr_addr=inject_slverr,
            requires_short_wdt=short_wdt,
        )
