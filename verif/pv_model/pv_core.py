"""Core 5-pipe asynchronous execution engine & Global CSU MMIO for Bit-Exact P1 PV Model.

Design-Doc: verif/docs/4.1_hw_dv_lld.md, arch/specs/npu_isa_v1.md
Sections: §1.3, §2.1, §2.3, §2.4, §3.4, §3.5
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import math
import struct
from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from sw.compiler.ir.npu_isa_v1 import (
    CSU_IRQ_BITS,
    CsrId,
    CsuMmio,
    DType,
    ONCHIP_ADDR_MAP,
    PipeId,
)

from .isa_decode import decode_u64
from .ppu_math import ppu_elem_int8, s8, s16, s32, sat_i8, sat_i32, wrap_i8, wrap_i32
from .state import (
    AXI_RESP_OKAY,
    CSU_CAP_MASK_HI_VAL,
    CSU_CAP_MASK_LO_VAL,
    CSU_ISA_VER_VAL,
    CSU_SKU_GEOM_VAL,
    CoreState,
    DecodedInsn,
    EXT_ADDR_LIMIT,
    NPU_ERR_HW_FAULT,
    NPU_ERR_TIMEOUT,
    NPU_OK,
    PipeMicroOp,
    PvConfig,
    PvCoreState,
    PvFault,
    PvMemoryModel,
    PvRunResult,
)

IRQ_ALL_DONE = CSU_IRQ_BITS["ALL_DONE"]
IRQ_ILLEGAL_INSN = CSU_IRQ_BITS["ILLEGAL_INSN"]
IRQ_L1_OOB = CSU_IRQ_BITS["L1_OOB"]
IRQ_AXI_BUS_ERR = CSU_IRQ_BITS["AXI_BUS_ERR"]
IRQ_EVENT_OVF = CSU_IRQ_BITS["EVENT_OVF"]
IRQ_LOOP_STACK_ERR = CSU_IRQ_BITS["LOOP_STACK_ERR"]
IRQ_WDT_TIMEOUT = CSU_IRQ_BITS["WDT_TIMEOUT"]

ACC_BANK0_BASE = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]  # 0xC000
ACC_BANK0_END = ONCHIP_ADDR_MAP["ACC_BANK0_END"]    # 0xC1FF
ACC_BANK1_BASE = ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]  # 0xC800
ACC_BANK1_END = ONCHIP_ADDR_MAP["ACC_BANK1_END"]    # 0xC9FF
LUT_BASE = ONCHIP_ADDR_MAP["LUT_SRAM_BASE"]         # 0xE000
LUT_END = ONCHIP_ADDR_MAP["LUT_SRAM_END"]           # 0xE07F
AGU_BASE = ONCHIP_ADDR_MAP["AGU_ALIAS_BASE"]        # 0xEF00
AGU_END = ONCHIP_ADDR_MAP["AGU_ALIAS_END"]          # 0xEF07
SCALAR_BASE = ONCHIP_ADDR_MAP["SCALAR_BASE"]        # 0xF000
SCALAR_END = ONCHIP_ADDR_MAP["SCALAR_END"]          # 0xF0FF


def _is_agu(addr: int) -> bool:
    return AGU_BASE <= addr <= AGU_END


def _is_sreg(addr: int) -> bool:
    return SCALAR_BASE <= addr <= SCALAR_END


def _resolve_agu(core: PvCoreState, addr: int) -> int:
    if _is_agu(addr):
        return core.agu[addr - AGU_BASE].eff_addr()
    return addr


def _check_l1_lines(
    core: PvCoreState, start_line: int, line_cnt: int, pc: int, *, allow_lut: bool = False
) -> str:
    """Validate on-chip line range and return 'L1' or 'LUT'. Raises PvFault(IRQ_L1_OOB) on OOB."""
    if line_cnt == 0:
        if allow_lut and LUT_BASE <= start_line <= LUT_END:
            return "LUT"
        if 0 <= start_line < core.cfg.l1_lines:
            return "L1"
        raise PvFault(IRQ_L1_OOB, pc, f"Zero-len base line {start_line:#x} out of bounds")
    end_line = start_line + line_cnt - 1
    if 0 <= start_line and end_line < core.cfg.l1_lines:
        return "L1"
    if allow_lut and LUT_BASE <= start_line and end_line <= LUT_END:
        return "LUT"
    raise PvFault(
        IRQ_L1_OOB,
        pc,
        f"On-chip access [{start_line:#x}, {end_line:#x}] out of physical bounds",
    )


def _check_acc_lines(acc_addr: int, total_lines: int, pc: int) -> Tuple[int, int]:
    """Validate ACC Bank 0 or Bank 1 range. Returns (bank_id, line_offset_within_bank)."""
    if total_lines == 0:
        if ACC_BANK0_BASE <= acc_addr <= ACC_BANK0_END:
            return (0, acc_addr - ACC_BANK0_BASE)
        if ACC_BANK1_BASE <= acc_addr <= ACC_BANK1_END:
            return (1, acc_addr - ACC_BANK1_BASE)
        raise PvFault(IRQ_L1_OOB, pc, f"ACC base {acc_addr:#x} out of bounds")
    end = acc_addr + total_lines - 1
    if ACC_BANK0_BASE <= acc_addr and end <= ACC_BANK0_END:
        return (0, acc_addr - ACC_BANK0_BASE)
    if ACC_BANK1_BASE <= acc_addr and end <= ACC_BANK1_END:
        return (1, acc_addr - ACC_BANK1_BASE)
    raise PvFault(
        IRQ_L1_OOB,
        pc,
        f"ACC access [{acc_addr:#x}, {end:#x}] exceeds single 16KB ACC bank",
    )


def _snapshot_csrs(core: PvCoreState, mnemonic: str) -> Dict[int, int]:
    """By-value Issue-stage snapshot of all CSRs consumed by target pipeline (ISA §3.5 rule 2)."""
    snap: Dict[int, int] = {}
    if mnemonic == "TMA_LOAD_2D":
        for cid in range(8):
            snap[cid] = core.csr[cid]
        for cid in (
            int(CsrId.CSR_EXT_AXI_ATTR),
            int(CsrId.CSR_TMA_LD_STRIDE),
            int(CsrId.CSR_TMA_LD_SHAPE),
            int(CsrId.CSR_TMA_LD_ATTR),
        ):
            snap[cid] = core.csr[cid]
    elif mnemonic == "TMA_STORE_2D":
        for cid in range(8):
            snap[cid] = core.csr[cid]
        for cid in (
            int(CsrId.CSR_EXT_AXI_ATTR),
            int(CsrId.CSR_TMA_ST_STRIDE),
            int(CsrId.CSR_TMA_ST_SHAPE),
            int(CsrId.CSR_TMA_ST_ATTR),
        ):
            snap[cid] = core.csr[cid]
    elif mnemonic == "TMA_COPY_L1":
        for cid in (int(CsrId.CSR_TMA_ST_STRIDE), int(CsrId.CSR_TMA_ST_SHAPE)):
            snap[cid] = core.csr[cid]
    elif mnemonic == "MXU_GEMM":
        snap[int(CsrId.CSR_MXU_SHAPE)] = core.csr[int(CsrId.CSR_MXU_SHAPE)]
        snap[int(CsrId.CSR_WGT_DEQUANT)] = core.csr[int(CsrId.CSR_WGT_DEQUANT)]
    elif mnemonic == "PPU_STORE":
        snap[int(CsrId.CSR_MXU_SHAPE)] = core.csr[int(CsrId.CSR_MXU_SHAPE)]
        ppu_attr = core.csr[int(CsrId.CSR_PPU_ATTR)]
        snap[int(CsrId.CSR_PPU_ATTR)] = ppu_attr
        qid = ppu_attr & 0x3
        pid = (ppu_attr >> 2) & 0x3
        snap[int(CsrId.CSR_QUANT_0) + qid] = core.csr[int(CsrId.CSR_QUANT_0) + qid]
        snap[int(CsrId.CSR_POSTOP_0) + pid] = core.csr[int(CsrId.CSR_POSTOP_0) + pid]
    elif mnemonic in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX"):
        snap[int(CsrId.CSR_VEC_SHAPE)] = core.csr[int(CsrId.CSR_VEC_SHAPE)]
    return snap


def _exec_tma_load_2d(core: PvCoreState, ddr: PvMemoryModel, op: PipeMicroOp) -> None:
    flags = op.insn.flags
    base_id = flags & 0x7
    use_agu_ext = (flags >> 3) & 1
    zero_pad_en = (flags >> 5) & 1

    ext_base = core.csr[base_id] if base_id not in op.csr_snap else op.csr_snap[base_id]
    stride_csr = op.csr_snap[int(CsrId.CSR_TMA_LD_STRIDE)]
    shape_csr = op.csr_snap[int(CsrId.CSR_TMA_LD_SHAPE)]
    ext_stride_b = (stride_csr >> 16) & 0xFFFF_FFFF
    l1_stride_lines = stride_csr & 0xFFFF
    rows = (shape_csr >> 32) & 0xFFFF
    row_bytes = (shape_csr >> 16) & 0xFFFF
    pad_val = shape_csr & 0xFF

    dst_line = op.resolved_dst
    ext_off32 = op.resolved_src0 if use_agu_ext else ((op.insn.src0 << 16) | op.insn.src1)

    if rows == 0 or row_bytes == 0:
        return

    row_lines = (row_bytes + 31) // 32
    for r in range(rows):
        cur_line = dst_line + r * l1_stride_lines
        region = _check_l1_lines(core, cur_line, row_lines, op.pc, allow_lut=True)
        ea = ext_base + ext_off32 + r * ext_stride_b
        if ea + row_bytes > EXT_ADDR_LIMIT:
            raise PvFault(IRQ_AXI_BUS_ERR, op.pc, f"TMA_LOAD_2D 48-bit overflow at {ea:#x}")
        resp, data = ddr.read(ea, row_bytes)
        if resp != AXI_RESP_OKAY:
            raise PvFault(IRQ_AXI_BUS_ERR, op.pc, f"TMA_LOAD_2D AXI resp={resp} at {ea:#x}")
        if region == "L1":
            off = cur_line * 32
            core.l1[off : off + row_bytes] = data
            if zero_pad_en and (row_bytes % 32) != 0:
                pad_len = row_lines * 32 - row_bytes
                core.l1[off + row_bytes : off + row_bytes + pad_len] = bytes([pad_val]) * pad_len
        else:
            off = (cur_line - LUT_BASE) * 32
            core.lut_sram[off : off + row_bytes] = data
            if zero_pad_en and (row_bytes % 32) != 0:
                pad_len = row_lines * 32 - row_bytes
                core.lut_sram[off + row_bytes : off + row_bytes + pad_len] = (
                    bytes([pad_val]) * pad_len
                )


def _exec_tma_store_2d(core: PvCoreState, ddr: PvMemoryModel, op: PipeMicroOp) -> None:
    flags = op.insn.flags
    base_id = flags & 0x7
    use_agu_ext = (flags >> 3) & 1

    ext_base = op.csr_snap[base_id]
    stride_csr = op.csr_snap[int(CsrId.CSR_TMA_ST_STRIDE)]
    shape_csr = op.csr_snap[int(CsrId.CSR_TMA_ST_SHAPE)]
    ext_stride_b = (stride_csr >> 16) & 0xFFFF_FFFF
    l1_stride_lines = stride_csr & 0xFFFF
    rows = (shape_csr >> 32) & 0xFFFF
    row_bytes = (shape_csr >> 16) & 0xFFFF

    ext_off32 = op.resolved_dst if use_agu_ext else ((op.insn.dst << 16) | op.insn.src0)
    src_line = op.resolved_src1

    if rows == 0 or row_bytes == 0:
        return

    row_lines = (row_bytes + 31) // 32
    for r in range(rows):
        cur_line = src_line + r * l1_stride_lines
        _check_l1_lines(core, cur_line, row_lines, op.pc, allow_lut=False)
        off = cur_line * 32
        data = bytes(core.l1[off : off + row_bytes])
        ea = ext_base + ext_off32 + r * ext_stride_b
        if ea + row_bytes > EXT_ADDR_LIMIT:
            raise PvFault(IRQ_AXI_BUS_ERR, op.pc, f"TMA_STORE_2D 48-bit overflow at {ea:#x}")
        resp = ddr.write(ea, data)
        if resp != AXI_RESP_OKAY:
            raise PvFault(IRQ_AXI_BUS_ERR, op.pc, f"TMA_STORE_2D AXI resp={resp} at {ea:#x}")
        core.epoch_write_log.append((core.epoch_id, ea, data))


def _exec_tma_copy_l1(core: PvCoreState, op: PipeMicroOp) -> None:
    mode_2d = op.insn.flags & 1
    dst_line = op.resolved_dst
    src_line = op.resolved_src0
    if mode_2d == 0:
        line_cnt = op.insn.src1
        if line_cnt == 0:
            return
        _check_l1_lines(core, src_line, line_cnt, op.pc)
        _check_l1_lines(core, dst_line, line_cnt, op.pc)
        buf = bytes(core.l1[src_line * 32 : (src_line + line_cnt) * 32])
        core.l1[dst_line * 32 : (dst_line + line_cnt) * 32] = buf
    else:
        shape_csr = op.csr_snap[int(CsrId.CSR_TMA_ST_SHAPE)]
        dst_stride = op.csr_snap[int(CsrId.CSR_TMA_ST_STRIDE)] & 0xFFFF
        src_stride = op.insn.src1
        rows = (shape_csr >> 32) & 0xFFFF
        row_bytes = (shape_csr >> 16) & 0xFFFF
        if rows == 0 or row_bytes == 0:
            return
        row_lines = (row_bytes + 31) // 32
        # Snapshot source rows first for overlap safety; mask destination tail bytes (#23 P1-5)
        row_bufs: List[bytes] = []
        for r in range(rows):
            s_cur = src_line + r * src_stride
            d_cur = dst_line + r * dst_stride
            _check_l1_lines(core, s_cur, row_lines, op.pc)
            _check_l1_lines(core, d_cur, row_lines, op.pc)
            row_bufs.append(bytes(core.l1[s_cur * 32 : s_cur * 32 + row_bytes]))
        for r, rdata in enumerate(row_bufs):
            d_off = (dst_line + r * dst_stride) * 32
            core.l1[d_off : d_off + row_bytes] = rdata


def _exec_mxu_gemm(core: PvCoreState, op: PipeMicroOp) -> None:
    flags = op.insn.flags
    acc_en = (flags >> 4) & 1
    wgt_same_as_act = (flags >> 5) & 1

    mxu_shape = op.csr_snap[int(CsrId.CSR_MXU_SHAPE)]
    wgt_dtype = (mxu_shape >> 42) & 0xF
    m_tiles = (mxu_shape >> 28) & 0x3FFF
    n_tiles = (mxu_shape >> 14) & 0x3FFF
    k_tiles = mxu_shape & 0x3FFF

    if core.cfg.iter1_p1_profile and wgt_same_as_act == 0 and wgt_dtype != int(DType.INT8):
        raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"Iter-1 MXU_GEMM wgt_dtype={wgt_dtype} != INT8")

    if m_tiles == 0 or n_tiles == 0 or k_tiles == 0:
        return

    acc_dst = op.resolved_dst
    l1_a = op.resolved_src0
    l1_b = op.resolved_src1

    acc_total_lines = m_tiles * n_tiles * 32
    bank_id, acc_bank_line_off = _check_acc_lines(acc_dst, acc_total_lines, op.pc)

    a_row_stride_lines = (k_tiles * 8 + 31) // 32
    a_total_lines = (m_tiles * 16) * a_row_stride_lines
    _check_l1_lines(core, l1_a, a_total_lines, op.pc)

    b_total_lines = k_tiles * n_tiles * 4
    _check_l1_lines(core, l1_b, b_total_lines, op.pc)

    a_row_stride_b = a_row_stride_lines * 32
    acc_mem = core.acc[bank_id]
    l1 = core.l1

    for m_t in range(m_tiles):
        for n_t in range(n_tiles):
            tile_byte_base = (acc_bank_line_off + (m_t * n_tiles + n_t) * 32) * 32
            if acc_en == 0:
                acc_blk = [0] * 256
            else:
                acc_blk = list(struct.unpack_from("<256i", acc_mem, tile_byte_base))

            for k_t in range(k_tiles):
                b_blk_base = l1_b * 32 + (k_t * n_tiles + n_t) * 128
                for m0 in range(16):
                    a_row_base = l1_a * 32 + (m_t * 16 + m0) * a_row_stride_b + k_t * 8
                    a_vec = [s8(l1[a_row_base + k0]) for k0 in range(8)]
                    row_idx = m0 * 16
                    for n0 in range(16):
                        dot = 0
                        for k0 in range(8):
                            dot += a_vec[k0] * s8(l1[b_blk_base + k0 * 16 + n0])
                        acc_blk[row_idx + n0] = wrap_i32(acc_blk[row_idx + n0] + dot)

            struct.pack_into("<256i", acc_mem, tile_byte_base, *acc_blk)


def _exec_ppu_store(core: PvCoreState, op: PipeMicroOp) -> None:
    flags = op.insn.flags
    bias_en = (flags >> 4) & 1

    mxu_shape = op.csr_snap[int(CsrId.CSR_MXU_SHAPE)]
    m_tiles = (mxu_shape >> 28) & 0x3FFF
    n_tiles = (mxu_shape >> 14) & 0x3FFF
    if m_tiles == 0 or n_tiles == 0:
        return

    ppu_attr = op.csr_snap[int(CsrId.CSR_PPU_ATTR)]
    res_l1_addr = (ppu_attr >> 32) & 0xFFFF
    dst_stride_csr = (ppu_attr >> 16) & 0xFFFF
    res_dtype = (ppu_attr >> 12) & 0xF
    postop_id = (ppu_attr >> 2) & 0x3
    quant_id = ppu_attr & 0x3

    quant_csr = op.csr_snap[int(CsrId.CSR_QUANT_0) + quant_id]
    postop_csr = op.csr_snap[int(CsrId.CSR_POSTOP_0) + postop_id]

    gran = (quant_csr >> 40) & 0x3
    shift_u8 = (quant_csr >> 32) & 0xFF
    scale_field = (quant_csr >> 16) & 0xFFFF
    zp_field = quant_csr & 0xFFFF

    res_add_en = bool((postop_csr >> 37) & 1)
    round_mode = (postop_csr >> 35) & 0x3
    act_type = (postop_csr >> 32) & 0x7
    clamp_max_i16 = s16((postop_csr >> 16) & 0xFFFF)
    clamp_min_i16 = s16(postop_csr & 0xFFFF)

    if core.cfg.iter1_p1_profile and res_add_en and res_dtype != int(DType.INT8):
        raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"Iter-1 PPU_STORE res_dtype={res_dtype} != INT8")

    l1_dst = op.resolved_dst
    acc_src = op.resolved_src0
    l1_bias = op.resolved_src1

    bank_id, acc_bank_line_off = _check_acc_lines(acc_src, m_tiles * n_tiles * 32, op.pc)
    n_total = n_tiles * 16
    m_total = m_tiles * 16

    eff_stride_lines = dst_stride_csr if dst_stride_csr != 0 else ((n_total + 31) // 32)
    row_lines = (n_total + 31) // 32
    for r in range(m_total):
        _check_l1_lines(core, l1_dst + r * eff_stride_lines, row_lines, op.pc)
        if res_add_en:
            _check_l1_lines(core, res_l1_addr + r * eff_stride_lines, row_lines, op.pc)

    # Load Bias if enabled
    if bias_en:
        _check_l1_lines(core, l1_bias, n_tiles * 2, op.pc)
        bias_vals = list(struct.unpack_from(f"<{n_total}i", core.l1, l1_bias * 32))
    else:
        bias_vals = [0] * n_total

    # Load Scale / ZP (gran=0 PerTensor, gran=1 PerChannel; NEVER special-case l1_zp_addr==0!)
    if gran == 0:
        scale_vals = [scale_field] * n_total
        zp_vals = [s16(zp_field)] * n_total
    else:
        param_lines = (n_total * 2 + 31) // 32
        _check_l1_lines(core, scale_field, param_lines, op.pc)
        _check_l1_lines(core, zp_field, param_lines, op.pc)
        scale_vals = list(struct.unpack_from(f"<{n_total}H", core.l1, scale_field * 32))
        zp_vals = list(struct.unpack_from(f"<{n_total}h", core.l1, zp_field * 32))

    acc_mem = core.acc[bank_id]
    l1 = core.l1

    for m_t in range(m_tiles):
        for n_t in range(n_tiles):
            tile_byte_base = (acc_bank_line_off + (m_t * n_tiles + n_t) * 32) * 32
            acc_blk = struct.unpack_from("<256i", acc_mem, tile_byte_base)
            for m0 in range(16):
                row = m_t * 16 + m0
                dst_row_off = (l1_dst + row * eff_stride_lines) * 32 + n_t * 16
                res_row_off = (res_l1_addr + row * eff_stride_lines) * 32 + n_t * 16
                for n0 in range(16):
                    col = n_t * 16 + n0
                    res_val = s8(l1[res_row_off + n0]) if res_add_en else 0
                    out_v = ppu_elem_int8(
                        acc_i32=acc_blk[m0 * 16 + n0],
                        bias_i32=bias_vals[col],
                        scale_u16=scale_vals[col],
                        shift_u8=shift_u8,
                        zp_i16=zp_vals[col],
                        round_mode=round_mode,
                        act_type=act_type,
                        clamp_min_i16=clamp_min_i16,
                        clamp_max_i16=clamp_max_i16,
                        res_add_en=res_add_en,
                        res_i8=res_val,
                    )
                    l1[dst_row_off + n0] = out_v & 0xFF


def _vec_alu(mnemonic: str, a: int, b: int, dtype: int, sat_en: int) -> int:
    if mnemonic == "VEC_ADD":
        raw = a + b
    elif mnemonic == "VEC_SUB":
        raw = a - b
    elif mnemonic == "VEC_MUL":
        raw = a * b
    elif mnemonic == "VEC_MAX":
        return a if a >= b else b
    else:
        raise ValueError(f"Unexpected VEC op {mnemonic}")

    if dtype == int(DType.INT8):
        return sat_i8(raw) if sat_en else wrap_i8(raw)
    return sat_i32(raw) if sat_en else wrap_i32(raw)


def _exec_vec_p1(core: PvCoreState, op: PipeMicroOp) -> None:
    mnemonic = op.insn.mnemonic
    flags = op.insn.flags
    dtype = flags & 0xF
    src1_scalar = (flags >> 4) & 1
    sat_en = (flags >> 5) & 1 if mnemonic != "VEC_MAX" else 0

    dst = op.resolved_dst
    src0 = op.resolved_src0
    src1 = op.resolved_src1

    # #23 P0-4 operand legality checks
    for operand in (dst, src0, src1):
        if operand > SCALAR_END:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"{mnemonic} operand {operand:#x} > 0xF0FF")
    if src1_scalar == 1 and not _is_sreg(src1):
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            f"{mnemonic} src1_scalar=1 requires SRC1 in [0xF000,0xF0FF], got {src1:#x}",
        )

    eb = 1 if dtype == int(DType.INT8) else 4

    def _read_first_elem(addr: int) -> int:
        if _is_sreg(addr):
            v32 = core.read_sreg(addr)
            return s8(v32) if eb == 1 else s32(v32)
        _check_l1_lines(core, addr, 1, op.pc)
        if eb == 1:
            return s8(core.l1[addr * 32])
        return struct.unpack_from("<i", core.l1, addr * 32)[0]

    # 1-lane scalar degradation when DST in [0xF000, 0xF0FF]
    if _is_sreg(dst):
        if dst < 0xF004:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"{mnemonic} illegal write to RO {dst:#x}")
        a = _read_first_elem(src0)
        b = _read_first_elem(src1)
        res = _vec_alu(mnemonic, a, b, dtype, sat_en)
        core.write_sreg(dst, res & 0xFFFF_FFFF)
        return

    # Vector L1 mode
    vec_shape = op.csr_snap[int(CsrId.CSR_VEC_SHAPE)]
    row_bcast_en = (vec_shape >> 47) & 1
    rows = (vec_shape >> 32) & 0x7FFF
    vec_len = (vec_shape >> 16) & 0xFFFF
    row_stride_csr = vec_shape & 0xFFFF
    if rows == 0 or vec_len == 0:
        return

    # #23 P1-3: row_stride_lines == 0 defaults to ceil(vec_len * eb / 32)
    row_lines = (vec_len * eb + 31) // 32
    eff_stride = row_stride_csr if row_stride_csr != 0 else row_lines

    src0_is_sreg = _is_sreg(src0)
    src1_is_sreg = (src1_scalar == 1) or _is_sreg(src1)

    # Validate L1 bounds up front
    for r in range(rows):
        _check_l1_lines(core, dst + r * eff_stride, row_lines, op.pc)
        if not src0_is_sreg:
            _check_l1_lines(core, src0 + r * eff_stride, row_lines, op.pc)
        if (not src1_is_sreg) and (row_bcast_en == 0):
            _check_l1_lines(core, src1 + r * eff_stride, row_lines, op.pc)
    if (not src1_is_sreg) and (row_bcast_en == 1):
        bcast_lines = (rows * eb + 31) // 32
        _check_l1_lines(core, src1, bcast_lines, op.pc)

    s0_val = (s8(core.read_sreg(src0)) if eb == 1 else s32(core.read_sreg(src0))) if src0_is_sreg else 0
    s1_val = (s8(core.read_sreg(src1)) if eb == 1 else s32(core.read_sreg(src1))) if src1_is_sreg else 0
    l1 = core.l1

    # Compute row-by-row into temporary buffer to be safe for in-place dst==src0/src1
    for r in range(rows):
        dst_base = (dst + r * eff_stride) * 32
        s0_base = (src0 + r * eff_stride) * 32
        s1_base = (src1 + r * eff_stride) * 32
        if (not src1_is_sreg) and (row_bcast_en == 1):
            # #23 P1-4: packed 1D SRC1[r] at byte offset src1 * 32 + r * eb
            b_off = src1 * 32 + r * eb
            b_row_val = s8(l1[b_off]) if eb == 1 else struct.unpack_from("<i", l1, b_off)[0]
        else:
            b_row_val = s1_val

        row_out = bytearray(vec_len * eb)
        for c in range(vec_len):
            if src0_is_sreg:
                a = s0_val
            elif eb == 1:
                a = s8(l1[s0_base + c])
            else:
                a = struct.unpack_from("<i", l1, s0_base + c * 4)[0]

            if src1_is_sreg or row_bcast_en == 1:
                b = b_row_val
            elif eb == 1:
                b = s8(l1[s1_base + c])
            else:
                b = struct.unpack_from("<i", l1, s1_base + c * 4)[0]

            res = _vec_alu(mnemonic, a, b, dtype, sat_en)
            if eb == 1:
                row_out[c] = res & 0xFF
            else:
                struct.pack_into("<i", row_out, c * 4, res)

        l1[dst_base : dst_base + vec_len * eb] = row_out


def _exec_pipe_op(core: PvCoreState, ddr: PvMemoryModel, op: PipeMicroOp) -> None:
    m = op.insn.mnemonic
    if m == "TMA_LOAD_2D":
        _exec_tma_load_2d(core, ddr, op)
    elif m == "TMA_STORE_2D":
        _exec_tma_store_2d(core, ddr, op)
    elif m == "TMA_COPY_L1":
        _exec_tma_copy_l1(core, op)
    elif m == "MXU_GEMM":
        _exec_mxu_gemm(core, op)
    elif m == "PPU_STORE":
        _exec_ppu_store(core, op)
    elif m in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX"):
        _exec_vec_p1(core, op)
    else:
        raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"Unsupported pipe op {m}")


class PVModel:
    """Bit-Exact P1 Programmer's View (PV) Functional Model."""

    def __init__(self, cfg: Optional[PvConfig] = None) -> None:
        self.cfg = cfg or PvConfig()
        self.core = PvCoreState(self.cfg)
        self._attached_ddr: Optional[PvMemoryModel] = None

    def attach_ddr(self, ddr: PvMemoryModel) -> None:
        self._attached_ddr = ddr

    def reset(self, global_rst: bool = True) -> None:
        self.core.reset(global_rst=global_rst)

    def query_caps(self) -> Dict[str, int]:
        return {
            "isa_ver": CSU_ISA_VER_VAL,
            "cap_mask": self.cfg.cap_mask,
            "sku_geom": CSU_SKU_GEOM_VAL,
            "num_cores": self.cfg.num_cores,
            "l1_kb": self.cfg.l1_kb,
            "l2_kb": 0,
        }

    def mmio_read32(self, offset: int) -> int:
        c = self.core
        if offset == int(CsuMmio.CSU_ISA_VER):
            return CSU_ISA_VER_VAL
        if offset == int(CsuMmio.CSU_CAP_MASK_LO):
            return self.cfg.cap_mask & 0xFFFF_FFFF
        if offset == int(CsuMmio.CSU_CAP_MASK_HI):
            return (self.cfg.cap_mask >> 32) & 0xFFFF_FFFF
        if offset == int(CsuMmio.CSU_SKU_GEOM):
            return CSU_SKU_GEOM_VAL
        if offset == int(CsuMmio.CSU_IRQ_STATUS):
            return c.irq_status & 0xFFFF_FFFF
        if offset == int(CsuMmio.CSU_IRQ_ENABLE):
            return c.irq_enable & 0xFFFF_FFFF
        if offset == int(CsuMmio.CSU_CORE_HALT_MASK):
            return c.core_halt_mask & 0xFFFF_FFFF
        core0 = int(CsuMmio.CSU_CORE0_BASE)
        if offset == core0 + int(CsuMmio.CSU_CORE_CMD_BASE_LO_OFF):
            return c.cmd_base & 0xFFFF_FFFF
        if offset == core0 + int(CsuMmio.CSU_CORE_CMD_BASE_HI_OFF):
            return (c.cmd_base >> 32) & 0xFFFF
        if offset == core0 + int(CsuMmio.CSU_CORE_CMD_LEN_OFF):
            return c.cmd_len_bytes & 0xFFFF_FFFF
        if offset == core0 + int(CsuMmio.CSU_CORE_STATUS_OFF):
            cur_pc = c.fault_pc if c.state == CoreState.FAULT else c.pc
            return ((int(c.state) & 0x3) << 30) | (cur_pc & 0x3FFF_FFFF)
        if offset == core0 + int(CsuMmio.CSU_CORE_COMP_CODE_OFF):
            return c.comp_code & 0xFFFF
        ext0 = int(CsuMmio.CSU_EXT_BASE0_LO)
        if ext0 <= offset < ext0 + 64 and (offset - ext0) % 4 == 0:
            idx = (offset - ext0) // 8
            is_hi = ((offset - ext0) % 8) == 4
            val = c.csr[idx]
            return ((val >> 32) & 0xFFFF) if is_hi else (val & 0xFFFF_FFFF)
        if offset == int(CsuMmio.CSU_PERF_CYCLE_LO):
            return c.total_cycles & 0xFFFF_FFFF
        if offset == int(CsuMmio.CSU_PERF_CYCLE_HI):
            return (c.total_cycles >> 32) & 0xFFFF_FFFF
        pb0 = int(CsuMmio.CSU_PERF_PIPE_BUSY0)
        if pb0 <= offset < pb0 + 20 and (offset - pb0) % 4 == 0:
            return c.pipe_busy[(offset - pb0) // 4] & 0xFFFF_FFFF
        return 0

    def mmio_write32(self, offset: int, val: int) -> None:
        val &= 0xFFFF_FFFF
        c = self.core
        # RO identity registers ignore writes cleanly
        if offset in (
            int(CsuMmio.CSU_ISA_VER),
            int(CsuMmio.CSU_CAP_MASK_LO),
            int(CsuMmio.CSU_CAP_MASK_HI),
            int(CsuMmio.CSU_SKU_GEOM),
            int(CsuMmio.CSU_CORE_HALT_MASK),
        ):
            return
        if offset == int(CsuMmio.CSU_IRQ_STATUS):
            c.irq_status &= ~val  # RW1C
            return
        if offset == int(CsuMmio.CSU_IRQ_ENABLE):
            c.irq_enable = val & 0x7F
            return
        if offset == int(CsuMmio.CSU_SOFT_RESET):
            if val & 0x8000_0000:
                c.reset(global_rst=True)
            elif val & 0x1:
                c.reset(global_rst=False)
            return
        core0 = int(CsuMmio.CSU_CORE0_BASE)
        if offset == core0 + int(CsuMmio.CSU_CORE_CMD_BASE_LO_OFF):
            c.cmd_base = (c.cmd_base & 0xFFFF_0000_0000) | val
            return
        if offset == core0 + int(CsuMmio.CSU_CORE_CMD_BASE_HI_OFF):
            c.cmd_base = (c.cmd_base & 0x0000_FFFF_FFFF) | ((val & 0xFFFF) << 32)
            return
        if offset == core0 + int(CsuMmio.CSU_CORE_CMD_LEN_OFF):
            c.cmd_len_bytes = val
            return
        if offset == core0 + int(CsuMmio.CSU_CORE_DOORBELL_OFF):
            if (val & 1) and self._attached_ddr is not None:
                self._execute_attached(self._attached_ddr)
            return
        ext0 = int(CsuMmio.CSU_EXT_BASE0_LO)
        if ext0 <= offset < ext0 + 64 and (offset - ext0) % 4 == 0:
            idx = (offset - ext0) // 8
            is_hi = ((offset - ext0) % 8) == 4
            if is_hi:
                c.csr[idx] = (c.csr[idx] & 0x0000_FFFF_FFFF) | ((val & 0xFFFF) << 32)
            else:
                c.csr[idx] = (c.csr[idx] & 0xFFFF_0000_0000) | val
            return

    def _raise_fault_result(self, irq_bit: int, fault_pc: int) -> PvRunResult:
        c = self.core
        c.state = CoreState.FAULT
        c.halted_fetch = True
        c.fault_pc = fault_pc
        c.irq_status |= 1 << irq_bit
        status = NPU_ERR_TIMEOUT if irq_bit == IRQ_WDT_TIMEOUT else NPU_ERR_HW_FAULT
        return PvRunResult(
            status=status,
            total_cycles=c.total_cycles,
            pipe_busy=(
                c.pipe_busy[0],
                c.pipe_busy[1],
                c.pipe_busy[2],
                c.pipe_busy[3],
                c.pipe_busy[4],
            ),
            comp_code=c.comp_code,
            irq_status=c.irq_status,
            fault_pc=c.fault_pc,
            insns_executed=c.insns_executed,
            epoch_write_log=list(c.epoch_write_log),
        )

    def _execute_attached(
        self, ddr: PvMemoryModel, max_steps: Optional[int] = None
    ) -> PvRunResult:
        c = self.core
        c.clear_per_job_state()
        c.state = CoreState.RUN
        c.pc = 0

        # Validate command stream alignment (64B base / 8B length)
        if (c.cmd_base & 0x3F) != 0 or c.cmd_len_bytes == 0 or (c.cmd_len_bytes & 0x7) != 0:
            return self._raise_fault_result(IRQ_ILLEGAL_INSN, 0)

        pipe_q: List[Deque[PipeMicroOp]] = [deque() for _ in range(5)]
        issue_wait_mask = 0
        issue_wait_consume = False
        step_limit = max_steps if max_steps is not None else self.cfg.max_steps

        for _ in range(step_limit):
            c.total_cycles += 1
            made_progress = False

            # Step A: Advance all 5 async execution pipelines
            for pid in range(5):
                if not pipe_q[pid]:
                    continue
                head = pipe_q[pid][0]
                m = head.insn.mnemonic
                if m == "WAIT_EVENT":
                    mask = head.insn.dst
                    consume = bool((head.insn.flags >> 3) & 1)
                    if all(c.evt[i] > 0 for i in range(16) if (mask >> i) & 1):
                        if consume:
                            for i in range(16):
                                if (mask >> i) & 1:
                                    c.evt[i] -= 1
                        pipe_q[pid].popleft()
                        made_progress = True
                    continue
                if m == "SET_EVENT":
                    mask = head.insn.dst
                    for i in range(16):
                        if (mask >> i) & 1:
                            if c.evt[i] >= 15:
                                return self._raise_fault_result(IRQ_EVENT_OVF, head.pc)
                            c.evt[i] += 1
                    c.epoch_id += 1
                    pipe_q[pid].popleft()
                    made_progress = True
                    continue
                try:
                    _exec_pipe_op(c, ddr, head)
                except PvFault as pf:
                    return self._raise_fault_result(pf.irq_bit, pf.pc)
                pipe_q[pid].popleft()
                c.pipe_busy[pid] += 1
                made_progress = True

            # Step B: Check Issue-stage WAIT_EVENT(PIPE_ISSUE=7)
            if issue_wait_mask != 0:
                if all(c.evt[i] > 0 for i in range(16) if (issue_wait_mask >> i) & 1):
                    if issue_wait_consume:
                        for i in range(16):
                            if (issue_wait_mask >> i) & 1:
                                c.evt[i] -= 1
                    issue_wait_mask = 0
                    made_progress = True

            # Step C: Fetch, decode, and issue 1 instruction
            if (not c.halted_fetch) and (issue_wait_mask == 0):
                byte_off = c.pc * 8
                if byte_off + 8 > c.cmd_len_bytes:
                    return self._raise_fault_result(IRQ_ILLEGAL_INSN, c.pc)
                ea = c.cmd_base + byte_off
                if ea + 8 > EXT_ADDR_LIMIT:
                    return self._raise_fault_result(IRQ_AXI_BUS_ERR, c.pc)
                resp, raw8 = ddr.read(ea, 8)
                if resp != AXI_RESP_OKAY:
                    return self._raise_fault_result(IRQ_AXI_BUS_ERR, c.pc)
                word = int.from_bytes(raw8, "little")
                cur_pc = c.pc
                try:
                    insn = decode_u64(word, self.cfg, cur_pc)
                except PvFault as pf:
                    return self._raise_fault_result(pf.irq_bit, pf.pc)

                c.insns_executed += 1
                made_progress = True
                try:
                    wait_info = self._issue_one(insn, cur_pc, pipe_q)
                except PvFault as pf:
                    return self._raise_fault_result(pf.irq_bit, pf.pc)
                if wait_info is not None:
                    issue_wait_mask, issue_wait_consume = wait_info

            # Step D: HALT drain completion check
            if c.halted_fetch and all(len(q) == 0 for q in pipe_q):
                c.state = CoreState.HALT
                c.core_halt_mask = 1
                if c.halt_notify_host:
                    c.irq_status |= 1 << IRQ_ALL_DONE
                return PvRunResult(
                    status=NPU_OK,
                    total_cycles=c.total_cycles,
                    pipe_busy=(
                        c.pipe_busy[0],
                        c.pipe_busy[1],
                        c.pipe_busy[2],
                        c.pipe_busy[3],
                        c.pipe_busy[4],
                    ),
                    comp_code=c.comp_code,
                    irq_status=c.irq_status,
                    fault_pc=0,
                    insns_executed=c.insns_executed,
                    epoch_write_log=list(c.epoch_write_log),
                )

            # Step E: True deadlock detection
            if not made_progress:
                return self._raise_fault_result(IRQ_WDT_TIMEOUT, c.pc)

        return self._raise_fault_result(IRQ_WDT_TIMEOUT, c.pc)

    def _issue_one(
        self,
        insn: DecodedInsn,
        cur_pc: int,
        pipe_q: List[Deque[PipeMicroOp]],
    ) -> Optional[Tuple[int, bool]]:
        c = self.core
        m = insn.mnemonic

        if m == "NOP":
            c.pc += 1
            return None

        if m == "HALT":
            c.halted_fetch = True
            c.halt_notify_host = bool(insn.flags & 1)
            c.comp_code = insn.dst
            c.pc += 1
            return None

        if m == "SET_EVENT":
            src_pipe = insn.flags & 0x7
            pipe_q[src_pipe].append(PipeMicroOp(cur_pc, insn, insn.dst, 0, 0, {}))
            c.pc += 1
            return None

        if m == "WAIT_EVENT":
            dst_pipe = insn.flags & 0x7
            consume = bool((insn.flags >> 3) & 1)
            c.pc += 1
            if dst_pipe == int(PipeId.ISSUE):
                return (insn.dst, consume)
            pipe_q[dst_pipe].append(PipeMicroOp(cur_pc, insn, insn.dst, 0, 0, {}))
            return None

        if m == "CFG_SETI":
            csr_id = insn.flags
            c.csr[csr_id] = insn.imm48 & 0xFFFF_FFFF_FFFF
            c.pc += 1
            return None

        if m == "MOVI":
            is_fp16_low = insn.flags & 1
            val = insn.src1 if is_fp16_low else ((insn.src0 << 16) | insn.src1)
            c.write_sreg(insn.dst, val)
            c.pc += 1
            return None

        if m == "AGU_INIT":
            slot = insn.flags & 0x7
            mode = (insn.flags >> 3) & 1
            rst_on_exit = bool((insn.flags >> 4) & 1)
            pp_lvl_mask = insn.src1 & 0xF
            rst_lvl = (insn.src1 >> 4) & 0x3
            a = c.agu[slot]
            a.mode = mode
            if mode == 0:
                init_val = ((insn.dst << 16) | insn.src0) & 0xFFFF_FFFF
                a.pp_xor = 0
            else:
                init_val = insn.src0 & 0xFFFF
                a.pp_xor = insn.dst & 0xFFFF
            a.base_acc = init_val
            a.init_saved = init_val
            a.pp_phase = 0
            a.pp_lvl_mask = pp_lvl_mask
            a.reset_on_exit = rst_on_exit
            a.reset_lvl = rst_lvl
            c.pc += 1
            return None

        if m == "AGU_STEP":
            slot = insn.flags & 0x7
            lvl = (insn.flags >> 3) & 0x3
            raw32 = (insn.dst << 16) | insn.src0
            # #22 P2-2: always store raw signed 32-bit step; truncate at LOOP_END for L1 mode
            c.agu[slot].steps[lvl] = s32(raw32)
            c.pc += 1
            return None

        if m == "LOOP_BEGIN":
            lvl = insn.flags & 0x3
            dyn = (insn.flags >> 2) & 1
            if c.loops[lvl].active:
                raise PvFault(IRQ_LOOP_STACK_ERR, cur_pc, f"LOOP_BEGIN level {lvl} already active")
            cnt = (c.read_sreg(insn.dst) & 0xFFFF) if dyn else insn.dst
            if cnt == 0:
                c.pc = cur_pc + 1 + insn.src0
            else:
                lf = c.loops[lvl]
                lf.active = True
                lf.start_pc = cur_pc + 1
                lf.init_cnt = cnt
                lf.cur_cnt = cnt
                # #23 P1-1: snapshot base_acc at LOOP_BEGIN entry for nested loops
                for a in c.agu:
                    if a.reset_on_exit and a.reset_lvl == lvl:
                        a.init_saved = a.base_acc
                c.pc += 1
            return None

        if m == "LOOP_END":
            lvl = insn.flags & 0x3
            agu_mask = insn.dst & 0xFF
            lf = c.loops[lvl]
            if not lf.active:
                raise PvFault(IRQ_LOOP_STACK_ERR, cur_pc, f"LOOP_END level {lvl} not active")
            if lf.cur_cnt > 1:
                lf.cur_cnt -= 1
                for s in range(8):
                    if (agu_mask >> s) & 1:
                        a = c.agu[s]
                        if a.mode == 0:
                            a.base_acc = (a.base_acc + a.steps[lvl]) & 0xFFFF_FFFF
                        else:
                            a.base_acc = (a.base_acc + (a.steps[lvl] & 0xFFFF)) & 0xFFFF
                        if (a.pp_lvl_mask >> lvl) & 1:
                            a.pp_phase ^= 1
                c.pc = lf.start_pc
            else:
                lf.active = False
                for a in c.agu:
                    if a.reset_on_exit and a.reset_lvl == lvl:
                        a.base_acc = a.init_saved
                        a.pp_phase = 0
                c.pc += 1
            return None

        # Data-plane pipe instructions: resolve @AGU & snapshot CSRs at Issue stage
        if m == "TMA_LOAD_2D":
            use_agu_ext = (insn.flags >> 3) & 1
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0) if use_agu_ext else insn.src0
            rsrc1 = insn.src1
            pid = int(PipeId.TMA_LD)
        elif m == "TMA_STORE_2D":
            use_agu_ext = (insn.flags >> 3) & 1
            rdst = _resolve_agu(c, insn.dst) if use_agu_ext else insn.dst
            rsrc0 = insn.src0
            rsrc1 = _resolve_agu(c, insn.src1)
            pid = int(PipeId.TMA_ST)
        elif m == "TMA_COPY_L1":
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0)
            rsrc1 = insn.src1
            pid = int(PipeId.TMA_ST)
        elif m == "MXU_GEMM":
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0)
            rsrc1 = _resolve_agu(c, insn.src1)
            pid = int(PipeId.MXU)
        elif m == "PPU_STORE":
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0)
            rsrc1 = _resolve_agu(c, insn.src1)
            pid = int(PipeId.PPU)
        elif m in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX"):
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0)
            rsrc1 = _resolve_agu(c, insn.src1)
            pid = int(PipeId.VEC)
        else:
            raise PvFault(IRQ_ILLEGAL_INSN, cur_pc, f"Unhandled mnemonic {m}")

        snap = _snapshot_csrs(c, m)
        pipe_q[pid].append(PipeMicroOp(cur_pc, insn, rdst, rsrc0, rsrc1, snap))
        c.pc += 1
        return None

    def run_job(
        self,
        ddr: PvMemoryModel,
        cmd_paddr: int,
        cmd_len_bytes: int,
        ext_bases: Sequence[int],
        max_steps: Optional[int] = None,
    ) -> PvRunResult:
        """Program CSU EXT_BASE / CMD_BASE / CMD_LEN, clear stale IRQ, and ring DOORBELL."""
        if len(ext_bases) != 8:
            raise ValueError(f"ext_bases must have length 8, got {len(ext_bases)}")
        self.core.irq_status = 0
        for i, base in enumerate(ext_bases):
            self.core.csr[i] = int(base) & 0xFFFF_FFFF_FFFF
        self.core.cmd_base = int(cmd_paddr) & 0xFFFF_FFFF_FFFF
        self.core.cmd_len_bytes = int(cmd_len_bytes) & 0xFFFF_FFFF
        return self._execute_attached(ddr, max_steps=max_steps)
