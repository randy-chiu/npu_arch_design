"""Core 5-pipe asynchronous execution engine & Global CSU MMIO for Bit-Exact PV Model.

Design-Doc: verif/pv_model/p1_pv_model_lld.md, arch/specs/npu_isa_v1.md
Sections: §3.2, §4.2.1, §4.2.3, §4.2.4, §4.2.5, §4.2.6, §4.2.7, §4.2.8, §5.2, 附录 A.2
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import math
import struct
from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

_USE_NUMPY: bool = np is not None

from sw.compiler.ir.npu_isa_v1 import (
    CSU_IRQ_BITS,
    CsrId,
    CsuMmio,
    DType,
    ONCHIP_ADDR_MAP,
    PipeId,
)

from .isa_decode import decode_u64
from .ppu_math import (
    fp16_scale_to_step_q16,
    fp16_to_int,
    int_to_fp16_bits,
    ppu_elem_fixed,
    ppu_elem_fp16,
    round_rne_u16,
    s8,
    s16,
    s32,
    sat_i8,
    sat_i16,
    sat_i32,
    sat_u8,
    shift_round_signed,
    u8,
    wrap_i8,
    wrap_i16,
    wrap_i32,
    wrap_u8,
)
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
    ShmMappedMemoryModel,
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


# ---------------------------------------------------------------------------
# Optional 100% Bit-Exact (0-ULP) NumPy Vectorized Helpers
# ---------------------------------------------------------------------------

def _np_shift_round_signed(prod_i64: "np.ndarray", shift: int, round_mode: int) -> "np.ndarray":
    """Vectorized bit-exact signed right shift with RNE (0) or RTZ (1), 0 <= shift <= 47."""
    if shift == 0:
        return prod_i64
    neg = prod_i64 < 0
    mag = np.where(neg, -prod_i64, prod_i64).astype(np.uint64)
    sh = np.uint64(shift)
    quot = mag >> sh
    if round_mode == 0:  # RNE (ties to even)
        mask = (np.uint64(1) << sh) - np.uint64(1)
        half = np.uint64(1) << np.uint64(shift - 1)
        rem = mag & mask
        inc = (rem > half) | ((rem == half) & ((quot & np.uint64(1)) != np.uint64(0)))
        quot = quot + inc.astype(np.uint64)
    q_i64 = quot.astype(np.int64)
    return np.where(neg, -q_i64, q_i64)


def _np_fp32_to_fp16_bits(f32_arr: "np.ndarray", round_mode: int) -> "np.ndarray":
    """Vectorized bit-exact IEEE-754 FP32 -> FP16 (RNE=0 / RTZ=1), pure-integer bit ops."""
    bits = np.ascontiguousarray(f32_arr, dtype=np.float32).view(np.uint32)
    s16 = ((bits >> np.uint32(31)) << np.uint32(15)).astype(np.uint16)
    e32 = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    m32 = bits & np.uint32(0x7FFFFF)
    e_unb = e32 - 127
    sig24 = (np.uint32(1) << np.uint32(23)) | m32

    out = s16.copy()

    # Normal range: e32 < 255 and e_unb >= -14
    mask_norm = (e32 < 255) & (e_unb >= -14)
    if np.any(mask_norm):
        sn = sig24[mask_norm]
        en = e_unb[mask_norm]
        qn = sn >> np.uint32(13)
        if round_mode == 0:
            rem = sn & np.uint32(0x1FFF)
            inc = (rem > np.uint32(0x1000)) | (
                (rem == np.uint32(0x1000)) & ((qn & np.uint32(1)) != np.uint32(0))
            )
            qn = qn + inc.astype(np.uint32)
        carry = qn == np.uint32(0x800)
        qn = np.where(carry, np.uint32(0x400), qn)
        en = en + carry.astype(np.int32)
        ovf_val = np.uint16(0x7C00) if round_mode == 0 else np.uint16(0x7BFF)
        sn16 = s16[mask_norm]
        packed = sn16 | (
            ((en + 15).astype(np.uint16) << np.uint16(10))
            | (qn.astype(np.uint16) & np.uint16(0x3FF))
        )
        out[mask_norm] = np.where(en > 15, sn16 | ovf_val, packed)

    # Subnormal range: e32 > 0 and -24 <= e_unb <= -15
    mask_sub = (e32 > 0) & (e_unb >= -24) & (e_unb <= -15)
    if np.any(mask_sub):
        d = (-14 - e_unb[mask_sub]).astype(np.uint32)
        sh = np.uint32(13) + d
        ss = sig24[mask_sub]
        qs = ss >> sh
        if round_mode == 0:
            rem = ss & ((np.uint32(1) << sh) - np.uint32(1))
            half = np.uint32(1) << (sh - np.uint32(1))
            inc = (rem > half) | ((rem == half) & ((qs & np.uint32(1)) != np.uint32(0)))
            qs = qs + inc.astype(np.uint32)
        ss16 = s16[mask_sub]
        out[mask_sub] = np.where(
            qs == np.uint32(0x400),
            ss16 | np.uint16(0x0400),
            ss16 | qs.astype(np.uint16),
        )

    # Deep underflow RNE edge: e_unb == -25 and m32 != 0 -> min subnormal 0x0001
    if round_mode == 0:
        mask_du = (e_unb == -25) & (m32 != np.uint32(0))
        if np.any(mask_du):
            out[mask_du] = s16[mask_du] | np.uint16(0x0001)

    # Inf & NaN: e32 == 255
    mask_spec = e32 == 255
    if np.any(mask_spec):
        m_sp = m32[mask_spec]
        s_sp = s16[mask_spec]
        out[mask_spec] = np.where(
            m_sp != np.uint32(0), np.uint16(0x7E00), s_sp | np.uint16(0x7C00)
        )

    return out


def _np_dtype_for_isa(dtype: int) -> "np.dtype":
    if dtype == int(DType.INT8):
        return np.dtype(np.int8)
    if dtype == int(DType.UINT8):
        return np.dtype(np.uint8)
    if dtype == int(DType.INT16):
        return np.dtype(np.int16)
    if dtype == int(DType.FP16):
        return np.dtype(np.uint16)
    return np.dtype(np.int32)


def _np_l1_strided_view(
    l1: bytearray, start_line: int, rows: int, cols: int, row_stride_lines: int, np_dt: "np.dtype"
) -> "np.ndarray":
    """Zero-copy 2D strided view into L1 bytearray (caller MUST pre-check bounds)."""
    eb = np_dt.itemsize
    base = np.frombuffer(l1, dtype=np_dt, offset=start_line * 32)
    return np.lib.stride_tricks.as_strided(
        base, shape=(rows, cols), strides=(row_stride_lines * 32, eb)
    )


def _np_finalize_int(arr_i64: "np.ndarray", dtype: int, sat_en: int) -> "np.ndarray":
    if dtype == int(DType.INT8):
        if sat_en:
            return np.clip(arr_i64, -128, 127).astype(np.int8)
        return (arr_i64 & 0xFF).astype(np.uint8).view(np.int8)
    if dtype == int(DType.UINT8):
        if sat_en:
            return np.clip(arr_i64, 0, 255).astype(np.uint8)
        return (arr_i64 & 0xFF).astype(np.uint8)
    if dtype == int(DType.INT16):
        if sat_en:
            return np.clip(arr_i64, -32768, 32767).astype(np.int16)
        return (arr_i64 & 0xFFFF).astype(np.uint16).view(np.int16)
    # INT32
    if sat_en:
        return np.clip(arr_i64, -0x8000_0000, 0x7FFF_FFFF).astype(np.int32)
    return (arr_i64 & 0xFFFF_FFFF).astype(np.uint32).view(np.int32)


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
    elif mnemonic == "TMA_LOAD_IM2COL":
        for cid in range(8):
            snap[cid] = core.csr[cid]
        for cid in (
            int(CsrId.CSR_EXT_AXI_ATTR),
            int(CsrId.CSR_TMA_LD_STRIDE),
            int(CsrId.CSR_TMA_LD_SHAPE),
            int(CsrId.CSR_TMA_LD_ATTR),
            int(CsrId.CSR_TMA_LD_AUX0),
            int(CsrId.CSR_TMA_LD_AUX1),
            int(CsrId.CSR_TMA_LD_AUX2),
        ):
            snap[cid] = core.csr[cid]
    elif mnemonic == "TMA_RESIZE":
        for cid in (int(CsrId.CSR_TMA_LD_AUX0), int(CsrId.CSR_TMA_LD_AUX1)):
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
    elif mnemonic in (
        "VEC_ADD",
        "VEC_SUB",
        "VEC_MUL",
        "VEC_MAX",
        "VEC_FMA",
        "VEC_CAST",
        "VEC_SFU",
    ):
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
    # Pre-check all rows in 17-bit non-wraparound space before any write (zero partial dirty write)
    first_region = _check_l1_lines(core, dst_line, row_lines, op.pc, allow_lut=True)
    eff_stride = (
        (l1_stride_lines if l1_stride_lines != 0 else row_lines)
        if first_region == "LUT"
        else l1_stride_lines
    )
    for r in range(1, rows):
        cur_line = dst_line + r * eff_stride
        reg = _check_l1_lines(core, cur_line, row_lines, op.pc, allow_lut=True)
        if reg != first_region:
            raise PvFault(
                IRQ_L1_OOB,
                op.pc,
                f"TMA_LOAD_2D crosses L1/LUT boundary at row {r} line {cur_line:#x}",
            )

    for r in range(rows):
        cur_line = dst_line + r * eff_stride
        ea = ext_base + ext_off32 + r * ext_stride_b
        if ea + row_bytes > EXT_ADDR_LIMIT:
            raise PvFault(IRQ_AXI_BUS_ERR, op.pc, f"TMA_LOAD_2D 48-bit overflow at {ea:#x}")
        resp, data = ddr.read(ea, row_bytes)
        if resp != AXI_RESP_OKAY:
            raise PvFault(IRQ_AXI_BUS_ERR, op.pc, f"TMA_LOAD_2D AXI resp={resp} at {ea:#x}")
        if first_region == "L1":
            off = cur_line * 32
            core.l1[off : off + row_bytes] = data
            if zero_pad_en and (row_bytes % 32) != 0:
                pad_len = row_lines * 32 - row_bytes
                core.l1[off + row_bytes : off + row_bytes + pad_len] = bytes([pad_val]) * pad_len
        else:
            # LUT_SRAM (0xE000..0xE07F): whole-line write, non-32B tail padded with pad_val[7:0]
            off = (cur_line - LUT_BASE) * 32
            core.lut_sram[off : off + row_bytes] = data
            if (row_bytes % 32) != 0:
                pad_len = row_lines * 32 - row_bytes
                core.lut_sram[off + row_bytes : off + row_bytes + pad_len] = (
                    bytes([pad_val]) * pad_len
                )


def _exec_tma_load_im2col(core: PvCoreState, ddr: PvMemoryModel, op: PipeMicroOp) -> None:
    """Bit-exact TMA_LOAD_IM2COL (ISA §5.14 / LLD §4.2.5)."""
    flags = op.insn.flags
    base_id = flags & 0x7
    pad_en = (flags >> 3) & 1
    out_layout = (flags >> 4) & 1

    ext_base = op.csr_snap[base_id]
    stride_csr = op.csr_snap[int(CsrId.CSR_TMA_LD_STRIDE)]
    shape_csr = op.csr_snap[int(CsrId.CSR_TMA_LD_SHAPE)]
    fmap_csr = op.csr_snap[int(CsrId.CSR_TMA_LD_AUX0)]
    kern_csr = op.csr_snap[int(CsrId.CSR_TMA_LD_AUX1)]
    tile_csr = op.csr_snap[int(CsrId.CSR_TMA_LD_AUX2)]

    fmap_ext_off32 = (stride_csr >> 16) & 0xFFFF_FFFF
    l1_stride_lines = stride_csr & 0xFFFF
    pad_byte = (shape_csr & 0xFF) if pad_en else 0x00

    # CSR_IM2COL_FMAP (0x1B)
    fmap_rsvd = (fmap_csr >> 47) & 1
    fmap_layout = (fmap_csr >> 46) & 1
    fmap_dtype = (fmap_csr >> 42) & 0xF
    in_h = (fmap_csr >> 28) & 0x3FFF
    in_w = (fmap_csr >> 14) & 0x3FFF
    in_c = fmap_csr & 0x3FFF

    # CSR_IM2COL_KERNEL (0x1C)
    kern_rsvd = kern_csr >> 41
    deconv_zero_ins = (kern_csr >> 40) & 1
    dil_h = ((kern_csr >> 36) & 0xF) + 1
    dil_w = ((kern_csr >> 32) & 0xF) + 1
    kh = ((kern_csr >> 28) & 0xF) + 1
    kw = ((kern_csr >> 24) & 0xF) + 1
    sh = ((kern_csr >> 20) & 0xF) + 1
    sw = ((kern_csr >> 16) & 0xF) + 1
    pad_top = (kern_csr >> 12) & 0xF
    pad_left = (kern_csr >> 4) & 0xF

    # CSR_IM2COL_TILE (0x1D)
    out_w = (tile_csr >> 37) & 0x7FF
    oh_start = (tile_csr >> 26) & 0x7FF
    ow_start = (tile_csr >> 15) & 0x7FF
    out_pix_cnt = ((tile_csr >> 8) & 0x7F) + 1
    ic_tile_bytes = (tile_csr & 0xFF) + 1

    l1_dst = op.resolved_dst
    oh_off = op.resolved_src0
    ic_tile_off = op.resolved_src1

    # Zero-dirty-write entry pre-check: illegal params -> IRQ_ILLEGAL_INSN
    if (
        fmap_rsvd != 0
        or fmap_layout != 0
        or fmap_dtype not in (int(DType.INT8), int(DType.UINT8))
        or in_h == 0
        or in_w == 0
        or in_c == 0
        or kern_rsvd != 0
        or deconv_zero_ins != 0
        or out_w == 0
        or ow_start >= out_w
    ):
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            "TMA_LOAD_IM2COL illegal CSR_IM2COL_FMAP/KERNEL/TILE parameter",
        )

    elem_b = 1  # Phase 2A-2: INT8 / UINT8
    row_c_bytes = in_c * elem_b
    if ic_tile_off + ic_tile_bytes > row_c_bytes:
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            f"TMA_LOAD_IM2COL ic_tile_off({ic_tile_off}) + ic_tile_bytes({ic_tile_bytes}) > in_c({row_c_bytes})",
        )

    num_taps = kh * kw
    if out_layout == 0:
        k_eff = num_taps * ic_tile_bytes
        s_min = (k_eff + 31) // 32
        if l1_stride_lines != 0 and l1_stride_lines < s_min:
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                op.pc,
                f"TMA_LOAD_IM2COL out_layout=0 l1_stride_lines({l1_stride_lines}) < S_min({s_min})",
            )
        s_line = l1_stride_lines if l1_stride_lines != 0 else s_min
        l_tot = (out_pix_cnt - 1) * s_line + s_min
    else:
        s_fmin = (ic_tile_bytes + 31) // 32
        if l1_stride_lines != 0 and l1_stride_lines < s_fmin:
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                op.pc,
                f"TMA_LOAD_IM2COL out_layout=1 l1_stride_lines({l1_stride_lines}) < S_fmin({s_fmin})",
            )
        s_flat = l1_stride_lines if l1_stride_lines != 0 else s_fmin
        s_tap = out_pix_cnt * s_flat
        l_tot = (num_taps * out_pix_cnt - 1) * s_flat + s_fmin

    # 17-bit non-wraparound L1 OOB pre-check -> IRQ_L1_OOB
    if l1_dst < 0 or l1_dst >= core.cfg.l1_lines or (l1_dst + l_tot) > core.cfg.l1_lines:
        raise PvFault(
            IRQ_L1_OOB,
            op.pc,
            f"TMA_LOAD_IM2COL L1 OOB: l1_dst={l1_dst:#x}, l_tot={l_tot}",
        )

    base_fmap = ext_base + fmap_ext_off32
    oh = oh_start + oh_off
    ow = ow_start

    # Bit-exact NumPy fast path when DDR has no injected fault ranges
    if _USE_NUMPY and not ddr._fault_ranges:
        p_idx = np.arange(out_pix_cnt, dtype=np.int64)
        tot_w = ow_start + p_idx
        oh_arr = (oh_start + oh_off) + (tot_w // out_w)
        ow_arr = tot_w % out_w
        r_arr = np.arange(kh, dtype=np.int64)
        s_arr = np.arange(kw, dtype=np.int64)
        ih_grid = oh_arr[:, None] * sh - pad_top + r_arr[None, :] * dil_h  # (P, kh)
        iw_grid = ow_arr[:, None] * sw - pad_left + s_arr[None, :] * dil_w  # (P, kw)
        valid_h = (ih_grid >= 0) & (ih_grid < in_h)
        valid_w = (iw_grid >= 0) & (iw_grid < in_w)
        valid = valid_h[:, :, None] & valid_w[:, None, :]  # (P, kh, kw)

        if not np.any(valid):
            # All taps out-of-bounds: zero DDR reads, fill destination with pad_byte
            l1 = core.l1
            if out_layout == 0:
                fill_row = bytes([pad_byte]) * (s_min * 32)
                for p in range(out_pix_cnt):
                    dst_off = (l1_dst + p * s_line) * 32
                    l1[dst_off : dst_off + s_min * 32] = fill_row
            else:
                fill_flat = bytes([pad_byte]) * (s_fmin * 32)
                for t in range(num_taps):
                    for p in range(out_pix_cnt):
                        dst_off = (l1_dst + t * s_tap + p * s_flat) * 32
                        l1[dst_off : dst_off + s_fmin * 32] = fill_flat
            return

        # Compute exact bounding row span of touched input rows
        ih_valid_vals = ih_grid[valid_h]
        ih_min = int(ih_valid_vals.min())
        ih_max = int(ih_valid_vals.max())
        slice_rows = ih_max - ih_min + 1
        slice_addr = base_fmap + ih_min * in_w * row_c_bytes
        slice_len = slice_rows * in_w * row_c_bytes

        fmap_slice: Optional["np.ndarray"] = None
        if slice_addr + slice_len <= EXT_ADDR_LIMIT:
            if isinstance(ddr, ShmMappedMemoryModel):
                shm_off = ddr._find_region(slice_addr, slice_len)
                if shm_off is not None:
                    fmap_slice = np.frombuffer(
                        ddr._shm, dtype=np.uint8, count=slice_len, offset=shm_off
                    ).reshape(slice_rows, in_w, row_c_bytes)
            else:
                resp, raw_slice = ddr.read(slice_addr, slice_len)
                if resp == AXI_RESP_OKAY:
                    fmap_slice = np.frombuffer(raw_slice, dtype=np.uint8).reshape(
                        slice_rows, in_w, row_c_bytes
                    )

        if fmap_slice is not None:
            ih_cl = np.clip(ih_grid - ih_min, 0, slice_rows - 1)
            iw_cl = np.clip(iw_grid, 0, in_w - 1)
            fmap_ic = fmap_slice[:, :, ic_tile_off : ic_tile_off + ic_tile_bytes]
            gathered = fmap_ic[ih_cl[:, :, None], iw_cl[:, None, :]]  # (P, kh, kw, ic_b)
            if not np.all(valid):
                gathered = np.where(valid[:, :, :, None], gathered, np.uint8(pad_byte))

            l1 = core.l1
            if out_layout == 0:
                row_span_b = s_min * 32
                out_2d = np.full((out_pix_cnt, row_span_b), pad_byte, dtype=np.uint8)
                out_2d[:, : num_taps * ic_tile_bytes] = gathered.reshape(
                    out_pix_cnt, num_taps * ic_tile_bytes
                )
                if s_line >= s_min:
                    dst_view = _np_l1_strided_view(
                        l1, l1_dst, out_pix_cnt, row_span_b, s_line, np.dtype(np.uint8)
                    )
                    dst_view[...] = out_2d
                else:
                    for p in range(out_pix_cnt):
                        dst_off = (l1_dst + p * s_line) * 32
                        l1[dst_off : dst_off + row_span_b] = out_2d[p].tobytes()
            else:
                flat_span_b = s_fmin * 32
                out_3d = np.full((num_taps, out_pix_cnt, flat_span_b), pad_byte, dtype=np.uint8)
                out_3d[:, :, :ic_tile_bytes] = gathered.reshape(
                    out_pix_cnt, num_taps, ic_tile_bytes
                ).transpose(1, 0, 2)
                if s_flat >= s_fmin:
                    for t in range(num_taps):
                        dst_view = _np_l1_strided_view(
                            l1,
                            l1_dst + t * s_tap,
                            out_pix_cnt,
                            flat_span_b,
                            s_flat,
                            np.dtype(np.uint8),
                        )
                        dst_view[...] = out_3d[t]
                else:
                    for t in range(num_taps):
                        for p in range(out_pix_cnt):
                            dst_off = (l1_dst + t * s_tap + p * s_flat) * 32
                            l1[dst_off : dst_off + flat_span_b] = out_3d[t, p].tobytes()
            return

    # Stage output lines (pre-filled with pad_byte for both OOB taps and mandatory tail padding)
    if out_layout == 0:
        staged_rows = [bytearray([pad_byte] * (s_min * 32)) for _ in range(out_pix_cnt)]
    else:
        staged_taps = [
            [bytearray([pad_byte] * (s_fmin * 32)) for _ in range(out_pix_cnt)]
            for _ in range(num_taps)
        ]

    for p in range(out_pix_cnt):
        for r in range(kh):
            ih = oh * sh - pad_top + r * dil_h
            for s in range(kw):
                iw = ow * sw - pad_left + s * dil_w
                if ih < 0 or ih >= in_h or iw < 0 or iw >= in_w:
                    # Out-of-bounds: zero external DDR read; staged buffer already holds pad_byte
                    continue
                ea = base_fmap + (ih * in_w + iw) * row_c_bytes + ic_tile_off
                if ea + ic_tile_bytes > EXT_ADDR_LIMIT:
                    raise PvFault(
                        IRQ_AXI_BUS_ERR,
                        op.pc,
                        f"TMA_LOAD_IM2COL 48-bit overflow at {ea:#x}",
                    )
                resp, data = ddr.read(ea, ic_tile_bytes)
                if resp != AXI_RESP_OKAY:
                    raise PvFault(
                        IRQ_AXI_BUS_ERR,
                        op.pc,
                        f"TMA_LOAD_IM2COL AXI resp={resp} at {ea:#x}",
                    )
                t = r * kw + s
                if out_layout == 0:
                    off = t * ic_tile_bytes
                    staged_rows[p][off : off + ic_tile_bytes] = data
                else:
                    staged_taps[t][p][0:ic_tile_bytes] = data

        # Division-free (oh, ow) coordinate roll
        if ow + 1 == out_w:
            ow = 0
            oh += 1
        else:
            ow += 1

    # Commit staged data to L1
    l1 = core.l1
    if out_layout == 0:
        row_span_b = s_min * 32
        for p in range(out_pix_cnt):
            dst_off = (l1_dst + p * s_line) * 32
            l1[dst_off : dst_off + row_span_b] = staged_rows[p]
    else:
        flat_span_b = s_fmin * 32
        for t in range(num_taps):
            for p in range(out_pix_cnt):
                dst_off = (l1_dst + t * s_tap + p * s_flat) * 32
                l1[dst_off : dst_off + flat_span_b] = staged_taps[t][p]


def _exec_tma_resize(core: PvCoreState, op: PipeMicroOp) -> None:
    """Bit-exact TMA_RESIZE (ISA §5.15 / LLD §4.2.6)."""
    flags = op.insn.flags
    dtype = flags & 0xF
    mode = (flags >> 4) & 1
    align_corners = (flags >> 5) & 1

    l1_dst = op.resolved_dst
    l1_src = op.resolved_src0
    scale_sreg = op.resolved_src1

    if not _is_sreg(scale_sreg):
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            f"TMA_RESIZE SRC1 must be scalar S0..S255, got {scale_sreg:#x}",
        )

    shape_csr = op.csr_snap[int(CsrId.CSR_TMA_LD_AUX0)]
    ctrl_csr = op.csr_snap[int(CsrId.CSR_TMA_LD_AUX1)]

    in_h = (shape_csr >> 36) & 0xFFF
    in_w = (shape_csr >> 24) & 0xFFF
    out_h = (shape_csr >> 12) & 0xFFF
    out_w = shape_csr & 0xFFF

    y_off = (ctrl_csr >> 36) & 0xFFF
    x_off = (ctrl_csr >> 24) & 0xFFF
    c_lines = (ctrl_csr >> 12) & 0xFFF
    ctrl_rsvd = (ctrl_csr >> 2) & 0x3FF
    coord_mode = (ctrl_csr >> 1) & 1
    layout = ctrl_csr & 1

    if (
        in_h == 0
        or in_w == 0
        or out_h == 0
        or out_w == 0
        or c_lines == 0
        or ctrl_rsvd != 0
        or layout != 0
        or (align_corners == 1 and coord_mode == 1)
    ):
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            "TMA_RESIZE illegal CSR_RESIZE_SHAPE/CTRL or align_corners+half_pixel",
        )

    if mode == 1 and dtype not in (int(DType.INT8), int(DType.UINT8)):
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            f"TMA_RESIZE Bilinear unsupported dtype {dtype:#x}",
        )

    scale_u32 = op.sreg_snap.get(scale_sreg, 0)
    scale_h_fp16 = (scale_u32 >> 16) & 0xFFFF
    scale_w_fp16 = scale_u32 & 0xFFFF
    step_y = fp16_scale_to_step_q16(scale_h_fp16)
    step_x = fp16_scale_to_step_q16(scale_w_fp16)
    if step_y is None or step_x is None:
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            f"TMA_RESIZE illegal FP16 scale_h={scale_h_fp16:#06x} scale_w={scale_w_fp16:#06x}",
        )

    src_lines = in_h * in_w * c_lines
    dst_lines = out_h * out_w * c_lines
    l1_max = core.cfg.l1_lines

    # 17-bit non-wraparound L1 OOB pre-check -> IRQ_L1_OOB
    if (
        l1_src < 0
        or l1_src >= l1_max
        or (l1_src + src_lines) > l1_max
        or l1_dst < 0
        or l1_dst >= l1_max
        or (l1_dst + dst_lines) > l1_max
    ):
        raise PvFault(
            IRQ_L1_OOB,
            op.pc,
            f"TMA_RESIZE L1 OOB: src=[{l1_src:#x},+{src_lines}) dst=[{l1_dst:#x},+{dst_lines})",
        )

    # Zero-dirty-write L1 src/dst overlap intercept -> IRQ_ILLEGAL_INSN
    if core.cfg.strict_resize_non_overlap:
        if l1_src < (l1_dst + dst_lines) and l1_dst < (l1_src + src_lines):
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                op.pc,
                f"TMA_RESIZE L1 src/dst overlap: src=[{l1_src:#x},+{src_lines}) dst=[{l1_dst:#x},+{dst_lines})",
            )

    l1 = core.l1
    c_bytes = c_lines * 32
    max_uy = (in_h - 1) << 16
    max_ux = (in_w - 1) << 16

    # Bit-exact NumPy fast path (non-overlapping src/dst guaranteed when strict_resize_non_overlap=True)
    if _USE_NUMPY and not (l1_src < (l1_dst + dst_lines) and l1_dst < (l1_src + src_lines)):
        yg = np.arange(y_off, y_off + out_h, dtype=np.int64)
        xg = np.arange(x_off, x_off + out_w, dtype=np.int64)
        if align_corners == 1:
            uy = np.zeros(out_h, dtype=np.int64) if in_h == 1 else (yg * step_y)
            ux = np.zeros(out_w, dtype=np.int64) if in_w == 1 else (xg * step_x)
        elif coord_mode == 1:
            uy = yg * step_y + (step_y >> 1) - 32768
            ux = xg * step_x + (step_x >> 1) - 32768
        else:
            uy = yg * step_y
            ux = xg * step_x

        src_3d = np.frombuffer(
            l1, dtype=np.uint8, count=src_lines * 32, offset=l1_src * 32
        ).reshape(in_h, in_w, c_bytes)
        dst_3d = np.frombuffer(
            l1, dtype=np.uint8, count=dst_lines * 32, offset=l1_dst * 32
        ).reshape(out_h, out_w, c_bytes)

        if mode == 0:
            iy_c = np.clip(uy >> 16, 0, in_h - 1)
            ix_c = np.clip(ux >> 16, 0, in_w - 1)
            dst_3d[...] = src_3d[iy_c[:, None], ix_c[None, :], :]
        else:
            uy_c = np.clip(uy, 0, max_uy)
            ux_c = np.clip(ux, 0, max_ux)
            y0 = uy_c >> 16
            y1 = np.minimum(y0 + 1, in_h - 1)
            x0 = ux_c >> 16
            x1 = np.minimum(x0 + 1, in_w - 1)
            wy = _np_shift_round_signed(uy_c & 0xFFFF, 8, 0)
            wx = _np_shift_round_signed(ux_c & 0xFFFF, 8, 0)
            w00 = ((256 - wy)[:, None] * (256 - wx)[None, :])[:, :, None]
            w01 = ((256 - wy)[:, None] * wx[None, :])[:, :, None]
            w10 = (wy[:, None] * (256 - wx)[None, :])[:, :, None]
            w11 = (wy[:, None] * wx[None, :])[:, :, None]
            if dtype == int(DType.INT8):
                s_i64 = src_3d.view(np.int8).astype(np.int64)
            else:
                s_i64 = src_3d.astype(np.int64)
            s_acc = (
                w00 * s_i64[y0[:, None], x0[None, :]]
                + w01 * s_i64[y0[:, None], x1[None, :]]
                + w10 * s_i64[y1[:, None], x0[None, :]]
                + w11 * s_i64[y1[:, None], x1[None, :]]
            )
            res_i64 = _np_shift_round_signed(s_acc, 16, 0)
            if dtype == int(DType.INT8):
                dst_3d[...] = np.clip(res_i64, -128, 127).astype(np.int8).view(np.uint8)
            else:
                dst_3d[...] = np.clip(res_i64, 0, 255).astype(np.uint8)
        return

    for y_loc in range(out_h):
        y_g = y_off + y_loc
        if align_corners == 1:
            u_y = 0 if in_h == 1 else (y_g * step_y)
        elif coord_mode == 1:  # half_pixel
            u_y = y_g * step_y + (step_y >> 1) - 32768
        else:  # asymmetric
            u_y = y_g * step_y

        for x_loc in range(out_w):
            x_g = x_off + x_loc
            if align_corners == 1:
                u_x = 0 if in_w == 1 else (x_g * step_x)
            elif coord_mode == 1:  # half_pixel
                u_x = x_g * step_x + (step_x >> 1) - 32768
            else:  # asymmetric
                u_x = x_g * step_x

            dst_base = (l1_dst + (y_loc * out_w + x_loc) * c_lines) * 32

            if mode == 0:  # Nearest: transparent 32B line copy
                iy_c = u_y >> 16
                if iy_c < 0:
                    iy_c = 0
                elif iy_c >= in_h:
                    iy_c = in_h - 1
                ix_c = u_x >> 16
                if ix_c < 0:
                    ix_c = 0
                elif ix_c >= in_w:
                    ix_c = in_w - 1
                src_base = (l1_src + (iy_c * in_w + ix_c) * c_lines) * 32
                l1[dst_base : dst_base + c_bytes] = l1[src_base : src_base + c_bytes]
            else:  # Bilinear (INT8 / UINT8, Q0.8 + symmetric RNE >> 16)
                uy_c = 0 if u_y < 0 else (max_uy if u_y > max_uy else u_y)
                ux_c = 0 if u_x < 0 else (max_ux if u_x > max_ux else u_x)
                y0 = uy_c >> 16
                y1 = y0 + 1 if (y0 + 1) < in_h else (in_h - 1)
                x0 = ux_c >> 16
                x1 = x0 + 1 if (x0 + 1) < in_w else (in_w - 1)
                wy = round_rne_u16(uy_c & 0xFFFF, 8)
                wx = round_rne_u16(ux_c & 0xFFFF, 8)
                w00 = (256 - wy) * (256 - wx)
                w01 = (256 - wy) * wx
                w10 = wy * (256 - wx)
                w11 = wy * wx

                b00 = (l1_src + (y0 * in_w + x0) * c_lines) * 32
                b01 = (l1_src + (y0 * in_w + x1) * c_lines) * 32
                b10 = (l1_src + (y1 * in_w + x0) * c_lines) * 32
                b11 = (l1_src + (y1 * in_w + x1) * c_lines) * 32

                if dtype == int(DType.INT8):
                    for k in range(c_bytes):
                        s_acc = (
                            w00 * s8(l1[b00 + k])
                            + w01 * s8(l1[b01 + k])
                            + w10 * s8(l1[b10 + k])
                            + w11 * s8(l1[b11 + k])
                        )
                        l1[dst_base + k] = sat_i8(shift_round_signed(s_acc, 16, 0)) & 0xFF
                else:  # UINT8
                    for k in range(c_bytes):
                        s_acc = (
                            w00 * l1[b00 + k]
                            + w01 * l1[b01 + k]
                            + w10 * l1[b10 + k]
                            + w11 * l1[b11 + k]
                        )
                        l1[dst_base + k] = sat_u8(shift_round_signed(s_acc, 16, 0)) & 0xFF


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

    if (
        (core.cfg.iter1_p1_profile or core.cfg.phase2a2_vision_profile)
        and wgt_same_as_act == 0
        and wgt_dtype != int(DType.INT8)
    ):
        raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"MXU_GEMM wgt_dtype={wgt_dtype} != INT8")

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

    # Bit-exact NumPy fast path: exact matmul with 32-bit two's-complement wrap
    if _USE_NUMPY:
        m_total = m_tiles * 16
        n_total = n_tiles * 16
        k_total = k_tiles * 8
        a_arr = np.frombuffer(
            l1, dtype=np.int8, count=m_total * a_row_stride_b, offset=l1_a * 32
        ).reshape(m_total, a_row_stride_b)[:, :k_total]
        b_arr = (
            np.frombuffer(
                l1, dtype=np.int8, count=k_tiles * n_tiles * 128, offset=l1_b * 32
            )
            .reshape(k_tiles, n_tiles, 8, 16)
            .transpose(0, 2, 1, 3)
            .reshape(k_total, n_total)
        )
        # For K <= 1_000_000, max |dot| <= 16384 * K <= 1.6e10 << 2^53 (exact in IEEE-754 float64!)
        # float64 @ float64 dispatches to BLAS/AMX dgemm (~100x faster than int64 matmul) with 0 rounding error.
        if k_total <= 1_000_000:
            dot_i64 = np.rint(a_arr.astype(np.float64) @ b_arr.astype(np.float64)).astype(np.int64)
        else:
            dot_i64 = a_arr.astype(np.int64) @ b_arr.astype(np.int64)

        dot_tiles = dot_i64.reshape(m_tiles, 16, n_tiles, 16).transpose(0, 2, 1, 3)
        acc_view = np.frombuffer(
            acc_mem, dtype=np.int32, count=m_tiles * n_tiles * 256, offset=acc_bank_line_off * 32
        ).reshape(m_tiles, n_tiles, 16, 16)
        if acc_en == 0:
            acc_view[...] = (dot_tiles & 0xFFFF_FFFF).astype(np.uint32).view(np.int32)
        else:
            total = acc_view.astype(np.int64) + dot_tiles
            acc_view[...] = (total & 0xFFFF_FFFF).astype(np.uint32).view(np.int32)
        return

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
    out_dtype = flags & 0xF
    bias_en = (flags >> 4) & 1

    mxu_shape = op.csr_snap[int(CsrId.CSR_MXU_SHAPE)]
    m_tiles = (mxu_shape >> 28) & 0x3FFF
    n_tiles = (mxu_shape >> 14) & 0x3FFF

    ppu_attr = op.csr_snap[int(CsrId.CSR_PPU_ATTR)]
    res_l1_addr = (ppu_attr >> 32) & 0xFFFF
    dst_stride_csr = (ppu_attr >> 16) & 0xFFFF
    res_dtype = (ppu_attr >> 12) & 0xF
    postop_id = (ppu_attr >> 2) & 0x3
    quant_id = ppu_attr & 0x3

    quant_csr = op.csr_snap[int(CsrId.CSR_QUANT_0) + quant_id]
    postop_csr = op.csr_snap[int(CsrId.CSR_POSTOP_0) + postop_id]

    scale_is_fp16 = (quant_csr >> 42) & 1
    gran = (quant_csr >> 40) & 0x3
    shift_u8 = (quant_csr >> 32) & 0xFF
    scale_field = (quant_csr >> 16) & 0xFFFF
    zp_field = quant_csr & 0xFFFF

    res_add_en = bool((postop_csr >> 37) & 1)
    round_mode = (postop_csr >> 35) & 0x3
    act_type = (postop_csr >> 32) & 0x7
    clamp_max_u16 = (postop_csr >> 16) & 0xFFFF
    clamp_min_u16 = postop_csr & 0xFFFF
    clamp_max_i16 = s16(clamp_max_u16)
    clamp_min_i16 = s16(clamp_min_u16)

    # Bidirectional strong validation for scale_is_fp16 / out_dtype / shift_amt / res_dtype
    if scale_is_fp16 == 1:
        if core.cfg.iter1_p1_profile:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, "Iter-1 PPU_STORE forbids scale_is_fp16=1")
        if out_dtype != int(DType.FP16):
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                op.pc,
                f"PPU_STORE scale_is_fp16=1 requires out_dtype=FP16(0x8), got {out_dtype:#x}",
            )
        if shift_u8 != 0:
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                op.pc,
                f"PPU_STORE scale_is_fp16=1 requires shift_amt==0, got {shift_u8}",
            )
        if res_add_en and res_dtype != int(DType.FP16):
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                op.pc,
                f"PPU_STORE FP16 with res_add_en=1 requires res_dtype=FP16(0x8), got {res_dtype:#x}",
            )
    else:
        if out_dtype == int(DType.FP16):
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                op.pc,
                "PPU_STORE out_dtype=FP16(0x8) requires scale_is_fp16=1",
            )
        if core.cfg.iter1_p1_profile:
            if out_dtype != int(DType.INT8):
                raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"Iter-1 PPU_STORE out_dtype={out_dtype:#x} != INT8")
            if res_add_en and res_dtype != int(DType.INT8):
                raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"Iter-1 PPU_STORE res_dtype={res_dtype:#x} != INT8")
        else:
            if out_dtype not in (int(DType.INT8), int(DType.UINT8)):
                raise PvFault(
                    IRQ_ILLEGAL_INSN,
                    op.pc,
                    f"PPU_STORE scale_is_fp16=0 requires out_dtype INT8/UINT8, got {out_dtype:#x}",
                )
            if res_add_en and res_dtype not in (int(DType.INT8), int(DType.UINT8)):
                raise PvFault(
                    IRQ_ILLEGAL_INSN,
                    op.pc,
                    f"PPU_STORE scale_is_fp16=0 requires res_dtype INT8/UINT8, got {res_dtype:#x}",
                )

    if m_tiles == 0 or n_tiles == 0:
        return

    l1_dst = op.resolved_dst
    acc_src = op.resolved_src0
    l1_bias = op.resolved_src1

    bank_id, acc_bank_line_off = _check_acc_lines(acc_src, m_tiles * n_tiles * 32, op.pc)
    n_total = n_tiles * 16
    m_total = m_tiles * 16

    is_fp16 = out_dtype == int(DType.FP16)
    out_elem_b = 2 if is_fp16 else 1
    row_lines = (n_total * out_elem_b + 31) // 32
    eff_stride_lines = dst_stride_csr if dst_stride_csr != 0 else row_lines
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
        zp_vals = [zp_field] * n_total if is_fp16 else [s16(zp_field)] * n_total
    else:
        param_lines = (n_total * 2 + 31) // 32
        _check_l1_lines(core, scale_field, param_lines, op.pc)
        _check_l1_lines(core, zp_field, param_lines, op.pc)
        scale_vals = list(struct.unpack_from(f"<{n_total}H", core.l1, scale_field * 32))
        if is_fp16:
            zp_vals = list(struct.unpack_from(f"<{n_total}H", core.l1, zp_field * 32))
        else:
            zp_vals = list(struct.unpack_from(f"<{n_total}h", core.l1, zp_field * 32))

    acc_mem = core.acc[bank_id]
    l1 = core.l1

    # Bit-exact NumPy fast path for both FP16 (0x8) and INT8/UINT8 fixed-point PPU_STORE
    if _USE_NUMPY:
        acc_2d = (
            np.frombuffer(
                acc_mem,
                dtype=np.int32,
                count=m_tiles * n_tiles * 256,
                offset=acc_bank_line_off * 32,
            )
            .reshape(m_tiles, n_tiles, 16, 16)
            .transpose(0, 2, 1, 3)
            .reshape(m_total, n_total)
            .astype(np.int64)
        )
        if bias_en:
            bias_1d = np.frombuffer(
                l1, dtype=np.int32, count=n_total, offset=l1_bias * 32
            ).astype(np.int64)
            v0 = acc_2d + bias_1d[None, :]
        else:
            v0 = acc_2d

        if is_fp16:
            f0 = v0.astype(np.float32)  # exact single-rounding int33 -> FP32 RNE
            if gran == 0:
                s_u16 = np.uint16(scale_field & 0xFFFF)
                z_u16 = np.uint16(zp_field & 0xFFFF)
                s_f32 = s_u16.view(np.float16).astype(np.float32)
                z_f32 = z_u16.view(np.float16).astype(np.float32)
            else:
                s_f32 = (
                    np.frombuffer(l1, dtype=np.uint16, count=n_total, offset=scale_field * 32)
                    .view(np.float16)
                    .astype(np.float32)[None, :]
                )
                z_f32 = (
                    np.frombuffer(l1, dtype=np.uint16, count=n_total, offset=zp_field * 32)
                    .view(np.float16)
                    .astype(np.float32)[None, :]
                )
            # Strict non-fused FP32 RNE mul then add
            f_mul = np.multiply(f0, s_f32, dtype=np.float32)
            f1 = np.add(f_mul, z_f32, dtype=np.float32)
            # Stage 4: Act before ResAdd (Option A)
            f2 = f1
            if act_type == 1:
                f2 = np.where(
                    (~np.isnan(f1)) & (f1 < np.float32(0.0)), np.float32(0.0), f1
                )
            elif act_type in (2, 3):
                lo_f32 = np.uint16(clamp_min_u16).view(np.float16).astype(np.float32)
                hi_f32 = np.uint16(clamp_max_u16).view(np.float16).astype(np.float32)
                if not np.isnan(lo_f32):
                    f2 = np.where((~np.isnan(f2)) & (f2 < lo_f32), lo_f32, f2)
                if not np.isnan(hi_f32):
                    f2 = np.where((~np.isnan(f2)) & (hi_f32 < f2), hi_f32, f2)
            # Stage 5: Optional FP16 residual add in FP32 RNE
            if res_add_en:
                res_u16 = _np_l1_strided_view(
                    l1, res_l1_addr, m_total, n_total, eff_stride_lines, np.dtype(np.uint16)
                )
                f3 = np.add(f2, res_u16.view(np.float16).astype(np.float32), dtype=np.float32)
            else:
                f3 = f2
            # Stage 6: Bit-exact FP32 -> FP16 (RNE=0 / RTZ=1)
            out_u16 = _np_fp32_to_fp16_bits(f3, round_mode)
            if eff_stride_lines >= row_lines:
                dst_view = _np_l1_strided_view(
                    l1, l1_dst, m_total, n_total, eff_stride_lines, np.dtype(np.uint16)
                )
                dst_view[...] = out_u16
            else:
                for row in range(m_total):
                    dst_off = (l1_dst + row * eff_stride_lines) * 32
                    l1[dst_off : dst_off + n_total * 2] = out_u16[row].tobytes()
            return

        # Fixed-point INT8 / UINT8 path
        out_is_uint8 = out_dtype == int(DType.UINT8)
        res_is_uint8 = res_dtype == int(DType.UINT8)
        if gran == 0:
            scale_i64 = np.int64(scale_field & 0xFFFF)
            zp_i64 = np.int64(s16(zp_field))
            prod = v0 * scale_i64
            q = _np_shift_round_signed(prod, shift_u8, round_mode) + zp_i64
            if act_type == 1:
                q = np.maximum(q, zp_i64)
            elif act_type in (2, 3):
                q = np.clip(q, clamp_min_i16, clamp_max_i16)
        else:
            scale_1d = np.frombuffer(
                l1, dtype=np.uint16, count=n_total, offset=scale_field * 32
            ).astype(np.int64)[None, :]
            zp_1d = np.frombuffer(
                l1, dtype=np.int16, count=n_total, offset=zp_field * 32
            ).astype(np.int64)[None, :]
            prod = v0 * scale_1d
            q = _np_shift_round_signed(prod, shift_u8, round_mode) + zp_1d
            if act_type == 1:
                q = np.maximum(q, zp_1d)
            elif act_type in (2, 3):
                q = np.clip(q, clamp_min_i16, clamp_max_i16)

        if res_add_en:
            res_dt = np.dtype(np.uint8) if res_is_uint8 else np.dtype(np.int8)
            res_2d = _np_l1_strided_view(
                l1, res_l1_addr, m_total, n_total, eff_stride_lines, res_dt
            ).astype(np.int64)
            q = q + res_2d

        if out_is_uint8:
            out_u8 = np.clip(q, 0, 255).astype(np.uint8)
        else:
            out_u8 = np.clip(q, -128, 127).astype(np.int8).view(np.uint8)

        if eff_stride_lines >= row_lines:
            dst_view = _np_l1_strided_view(
                l1, l1_dst, m_total, n_total, eff_stride_lines, np.dtype(np.uint8)
            )
            dst_view[...] = out_u8
        else:
            for row in range(m_total):
                dst_off = (l1_dst + row * eff_stride_lines) * 32
                l1[dst_off : dst_off + n_total] = out_u8[row].tobytes()
        return

    if is_fp16:
        for m_t in range(m_tiles):
            for n_t in range(n_tiles):
                tile_byte_base = (acc_bank_line_off + (m_t * n_tiles + n_t) * 32) * 32
                acc_blk = struct.unpack_from("<256i", acc_mem, tile_byte_base)
                for m0 in range(16):
                    row = m_t * 16 + m0
                    dst_row_off = (l1_dst + row * eff_stride_lines + n_t) * 32
                    res_row_off = (res_l1_addr + row * eff_stride_lines + n_t) * 32
                    res_line = (
                        struct.unpack_from("<16H", l1, res_row_off)
                        if res_add_en
                        else (0,) * 16
                    )
                    out_line = [0] * 16
                    for n0 in range(16):
                        col = n_t * 16 + n0
                        out_line[n0] = ppu_elem_fp16(
                            acc_i32=acc_blk[m0 * 16 + n0],
                            bias_i32=bias_vals[col],
                            scale_fp16_u16=scale_vals[col],
                            zp_fp16_u16=zp_vals[col],
                            round_mode=round_mode,
                            act_type=act_type,
                            clamp_min_fp16_u16=clamp_min_u16,
                            clamp_max_fp16_u16=clamp_max_u16,
                            res_add_en=res_add_en,
                            res_fp16_u16=res_line[n0],
                        )
                    struct.pack_into("<16H", l1, dst_row_off, *out_line)
        return

    out_is_uint8 = out_dtype == int(DType.UINT8)
    # Stage 5 residual extension is STRICTLY and UNIQUELY determined by res_dtype (0x0->sext64, 0x1->zext64)
    res_is_uint8 = res_dtype == int(DType.UINT8)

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
                    if res_add_en:
                        raw_res_b = l1[res_row_off + n0]
                        res_val = u8(raw_res_b) if res_is_uint8 else s8(raw_res_b)
                    else:
                        res_val = 0
                    out_v = ppu_elem_fixed(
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
                        res_val=res_val,
                        out_is_uint8=out_is_uint8,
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
    if dtype == int(DType.UINT8):
        return sat_u8(raw) if sat_en else wrap_u8(raw)
    return sat_i32(raw) if sat_en else wrap_i32(raw)


def _dtype_elem_bytes(dtype: int) -> int:
    if dtype in (int(DType.INT8), int(DType.UINT8)):
        return 1
    if dtype in (int(DType.INT16), int(DType.FP16)):
        return 2
    if dtype == int(DType.INT32):
        return 4
    raise ValueError(f"Unsupported dtype {dtype:#x}")


def _read_elem_from_sreg(val32: int, dtype: int) -> int:
    if dtype == int(DType.INT8):
        return s8(val32)
    if dtype == int(DType.UINT8):
        return u8(val32)
    if dtype == int(DType.INT16):
        return s16(val32)
    if dtype == int(DType.FP16):
        return val32 & 0xFFFF
    return s32(val32)


def _read_elem_from_l1(l1: bytearray, byte_off: int, dtype: int) -> int:
    if dtype == int(DType.INT8):
        return s8(l1[byte_off])
    if dtype == int(DType.UINT8):
        return l1[byte_off] & 0xFF
    if dtype == int(DType.INT16):
        return struct.unpack_from("<h", l1, byte_off)[0]
    if dtype == int(DType.FP16):
        return struct.unpack_from("<H", l1, byte_off)[0]
    return struct.unpack_from("<i", l1, byte_off)[0]


def _pack_elem_into_buf(buf: bytearray, byte_off: int, val: int, dtype: int) -> None:
    if dtype in (int(DType.INT8), int(DType.UINT8)):
        buf[byte_off] = val & 0xFF
    elif dtype == int(DType.INT16):
        struct.pack_into("<h", buf, byte_off, s16(val))
    elif dtype == int(DType.FP16):
        struct.pack_into("<H", buf, byte_off, val & 0xFFFF)
    else:
        struct.pack_into("<i", buf, byte_off, s32(val))


def _sreg_encode_result(val: int, dtype: int) -> int:
    """Encode 1-lane scalar result for S4..S255 writeback (UINT8/FP16 zero-extended, signed sign-extended)."""
    if dtype == int(DType.UINT8):
        return val & 0xFF
    if dtype == int(DType.FP16):
        return val & 0xFFFF
    return val & 0xFFFF_FFFF


def _exec_vec_p1(core: PvCoreState, op: PipeMicroOp) -> None:
    mnemonic = op.insn.mnemonic
    flags = op.insn.flags
    dtype = flags & 0xF
    src1_scalar = (flags >> 4) & 1
    sat_en = (flags >> 5) & 1 if mnemonic != "VEC_MAX" else 0

    dst = op.resolved_dst
    src0 = op.resolved_src0
    src1 = op.resolved_src1

    # Operand legality checks
    for operand in (dst, src0, src1):
        if operand > SCALAR_END:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"{mnemonic} operand {operand:#x} > 0xF0FF")
    if src1_scalar == 1 and not _is_sreg(src1):
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            f"{mnemonic} src1_scalar=1 requires SRC1 in [0xF000,0xF0FF], got {src1:#x}",
        )

    eb = _dtype_elem_bytes(dtype)

    def _read_first_elem(addr: int) -> int:
        if _is_sreg(addr):
            return _read_elem_from_sreg(core.read_sreg(addr), dtype)
        _check_l1_lines(core, addr, 1, op.pc)
        return _read_elem_from_l1(core.l1, addr * 32, dtype)

    # 1-lane scalar degradation when DST in [0xF000, 0xF0FF]
    if _is_sreg(dst):
        if dst < 0xF004:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"{mnemonic} illegal write to RO {dst:#x}")
        a = _read_first_elem(src0)
        b = _read_first_elem(src1)
        res = _vec_alu(mnemonic, a, b, dtype, sat_en)
        core.write_sreg(dst, _sreg_encode_result(res, dtype))
        return

    # Vector L1 mode
    vec_shape = op.csr_snap[int(CsrId.CSR_VEC_SHAPE)]
    row_bcast_en = (vec_shape >> 47) & 1
    rows = (vec_shape >> 32) & 0x7FFF
    vec_len = (vec_shape >> 16) & 0xFFFF
    row_stride_csr = vec_shape & 0xFFFF
    if rows == 0 or vec_len == 0:
        return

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

    s0_val = _read_elem_from_sreg(core.read_sreg(src0), dtype) if src0_is_sreg else 0
    s1_val = _read_elem_from_sreg(core.read_sreg(src1), dtype) if src1_is_sreg else 0
    l1 = core.l1

    # Bit-exact NumPy fast path for VEC_ADD / SUB / MUL / MAX when rows do not overlap
    if _USE_NUMPY and eff_stride >= row_lines:
        np_dt = _np_dtype_for_isa(dtype)
        a_arr = (
            np.int64(s0_val)
            if src0_is_sreg
            else _np_l1_strided_view(l1, src0, rows, vec_len, eff_stride, np_dt).astype(np.int64)
        )
        if src1_is_sreg:
            b_arr = np.int64(s1_val)
        elif row_bcast_en == 1:
            b_arr = np.frombuffer(
                l1, dtype=np_dt, count=rows, offset=src1 * 32
            ).astype(np.int64)[:, None]
        else:
            b_arr = _np_l1_strided_view(l1, src1, rows, vec_len, eff_stride, np_dt).astype(np.int64)

        if mnemonic == "VEC_ADD":
            raw = a_arr + b_arr
            out_arr = _np_finalize_int(np.broadcast_to(raw, (rows, vec_len)), dtype, sat_en)
        elif mnemonic == "VEC_SUB":
            raw = a_arr - b_arr
            out_arr = _np_finalize_int(np.broadcast_to(raw, (rows, vec_len)), dtype, sat_en)
        elif mnemonic == "VEC_MUL":
            raw = a_arr * b_arr
            out_arr = _np_finalize_int(np.broadcast_to(raw, (rows, vec_len)), dtype, sat_en)
        else:  # VEC_MAX
            raw = np.maximum(a_arr, b_arr)
            out_arr = np.broadcast_to(raw, (rows, vec_len)).astype(np_dt)

        dst_view = _np_l1_strided_view(l1, dst, rows, vec_len, eff_stride, np_dt)
        dst_view[...] = out_arr
        return

    # Compute row-by-row into temporary buffer to be safe for in-place dst==src0/src1
    for r in range(rows):
        dst_base = (dst + r * eff_stride) * 32
        s0_base = (src0 + r * eff_stride) * 32
        s1_base = (src1 + r * eff_stride) * 32
        if (not src1_is_sreg) and (row_bcast_en == 1):
            b_row_val = _read_elem_from_l1(l1, src1 * 32 + r * eb, dtype)
        else:
            b_row_val = s1_val

        row_out = bytearray(vec_len * eb)
        for c in range(vec_len):
            a = s0_val if src0_is_sreg else _read_elem_from_l1(l1, s0_base + c * eb, dtype)
            b = (
                b_row_val
                if (src1_is_sreg or row_bcast_en == 1)
                else _read_elem_from_l1(l1, s1_base + c * eb, dtype)
            )
            res = _vec_alu(mnemonic, a, b, dtype, sat_en)
            _pack_elem_into_buf(row_out, c * eb, res, dtype)

        l1[dst_base : dst_base + vec_len * eb] = row_out


def _fma_finalize(val: int, dtype: int, sat_en: int) -> int:
    if dtype == int(DType.INT8):
        return sat_i8(val) if sat_en else wrap_i8(val)
    if dtype == int(DType.UINT8):
        return sat_u8(val) if sat_en else wrap_u8(val)
    if dtype == int(DType.INT16):
        return sat_i16(val) if sat_en else wrap_i16(val)
    return sat_i32(val) if sat_en else wrap_i32(val)


def _exec_vec_fma(core: PvCoreState, op: PipeMicroOp) -> None:
    """Bit-exact VEC_FMA: DST = SRC0 * SRC1 + DST with overflow-free wide fusion (LLD §4.2.8)."""
    flags = op.insn.flags
    dtype = flags & 0xF
    src1_scalar = (flags >> 4) & 1
    sat_en = (flags >> 5) & 1

    dst = op.resolved_dst
    src0 = op.resolved_src0
    src1 = op.resolved_src1

    for operand in (dst, src0, src1):
        if operand > SCALAR_END:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"VEC_FMA operand {operand:#x} > 0xF0FF")
    if src1_scalar == 1 and not _is_sreg(src1):
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            f"VEC_FMA src1_scalar=1 requires SRC1 in [0xF000,0xF0FF], got {src1:#x}",
        )

    eb = _dtype_elem_bytes(dtype)

    def _read_first_elem(addr: int) -> int:
        if _is_sreg(addr):
            return _read_elem_from_sreg(core.read_sreg(addr), dtype)
        _check_l1_lines(core, addr, 1, op.pc)
        return _read_elem_from_l1(core.l1, addr * 32, dtype)

    # 1-lane scalar mode
    if _is_sreg(dst):
        if dst < 0xF004:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"VEC_FMA illegal write to RO {dst:#x}")
        a = _read_first_elem(src0)
        b = _read_first_elem(src1)
        c_acc = _read_elem_from_sreg(core.read_sreg(dst), dtype)
        res = _fma_finalize(a * b + c_acc, dtype, sat_en)
        core.write_sreg(dst, _sreg_encode_result(res, dtype))
        return

    vec_shape = op.csr_snap[int(CsrId.CSR_VEC_SHAPE)]
    row_bcast_en = (vec_shape >> 47) & 1
    rows = (vec_shape >> 32) & 0x7FFF
    vec_len = (vec_shape >> 16) & 0xFFFF
    row_stride_csr = vec_shape & 0xFFFF
    if rows == 0 or vec_len == 0:
        return

    row_lines = (vec_len * eb + 31) // 32
    eff_stride = row_stride_csr if row_stride_csr != 0 else row_lines

    src0_is_sreg = _is_sreg(src0)
    src1_is_sreg = (src1_scalar == 1) or _is_sreg(src1)

    for r in range(rows):
        _check_l1_lines(core, dst + r * eff_stride, row_lines, op.pc)
        if not src0_is_sreg:
            _check_l1_lines(core, src0 + r * eff_stride, row_lines, op.pc)
        if (not src1_is_sreg) and (row_bcast_en == 0):
            _check_l1_lines(core, src1 + r * eff_stride, row_lines, op.pc)
    if (not src1_is_sreg) and (row_bcast_en == 1):
        bcast_lines = (rows * eb + 31) // 32
        _check_l1_lines(core, src1, bcast_lines, op.pc)

    s0_val = _read_elem_from_sreg(core.read_sreg(src0), dtype) if src0_is_sreg else 0
    s1_val = _read_elem_from_sreg(core.read_sreg(src1), dtype) if src1_is_sreg else 0
    l1 = core.l1

    # Bit-exact NumPy fast path for VEC_FMA (INT8/UINT8/INT16/INT32 -> exact INT64 fusion)
    if _USE_NUMPY and eff_stride >= row_lines:
        np_dt = _np_dtype_for_isa(dtype)
        a_arr = (
            np.int64(s0_val)
            if src0_is_sreg
            else _np_l1_strided_view(l1, src0, rows, vec_len, eff_stride, np_dt).astype(np.int64)
        )
        if src1_is_sreg:
            b_arr = np.int64(s1_val)
        elif row_bcast_en == 1:
            b_arr = np.frombuffer(
                l1, dtype=np_dt, count=rows, offset=src1 * 32
            ).astype(np.int64)[:, None]
        else:
            b_arr = _np_l1_strided_view(l1, src1, rows, vec_len, eff_stride, np_dt).astype(np.int64)
        dst_view = _np_l1_strided_view(l1, dst, rows, vec_len, eff_stride, np_dt)
        c_arr = dst_view.astype(np.int64)
        # For INT32: |a*b + c| <= 2^62 + 2^31 < 2^63 -> zero INT64 overflow!
        res_arr = _np_finalize_int(a_arr * b_arr + c_arr, dtype, sat_en)
        dst_view[...] = res_arr
        return

    for r in range(rows):
        dst_base = (dst + r * eff_stride) * 32
        s0_base = (src0 + r * eff_stride) * 32
        s1_base = (src1 + r * eff_stride) * 32
        if (not src1_is_sreg) and (row_bcast_en == 1):
            b_row_val = _read_elem_from_l1(l1, src1 * 32 + r * eb, dtype)
        else:
            b_row_val = s1_val

        row_out = bytearray(vec_len * eb)
        for c in range(vec_len):
            a = s0_val if src0_is_sreg else _read_elem_from_l1(l1, s0_base + c * eb, dtype)
            b = (
                b_row_val
                if (src1_is_sreg or row_bcast_en == 1)
                else _read_elem_from_l1(l1, s1_base + c * eb, dtype)
            )
            c_acc = _read_elem_from_l1(l1, dst_base + c * eb, dtype)
            res = _fma_finalize(a * b + c_acc, dtype, sat_en)
            _pack_elem_into_buf(row_out, c * eb, res, dtype)

        l1[dst_base : dst_base + vec_len * eb] = row_out


def _cast_elem(val: int, src_dtype: int, dst_dtype: int, round_mode: int, sat_en: int) -> int:
    """Bit-exact 5x5 cast across {INT8, UINT8, INT16, INT32, FP16}."""
    fp16 = int(DType.FP16)
    if src_dtype == fp16 and dst_dtype == fp16:
        return val & 0xFFFF
    if src_dtype == fp16:
        return fp16_to_int(val, dst_dtype, round_mode, sat_en)
    if dst_dtype == fp16:
        return int_to_fp16_bits(val, round_mode, sat_en)
    # Integer -> Integer
    return _fma_finalize(val, dst_dtype, sat_en)


def _exec_vec_cast(core: PvCoreState, op: PipeMicroOp) -> None:
    """Bit-exact VEC_CAST 5x5 matrix + scalar FP16 zero-extension (ISA §5.34 / LLD §4.2.8)."""
    flags = op.insn.flags
    dst_dtype = flags & 0xF
    round_mode = (flags >> 4) & 0x3
    src_dtype = op.insn.src1 & 0xF
    sat_en = (op.insn.src1 >> 4) & 1

    dst = op.resolved_dst
    src0 = op.resolved_src0

    for operand in (dst, src0):
        if operand > SCALAR_END:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"VEC_CAST operand {operand:#x} > 0xF0FF")

    vec_shape = op.csr_snap[int(CsrId.CSR_VEC_SHAPE)]
    row_bcast_en = (vec_shape >> 47) & 1
    if row_bcast_en != 0:
        raise PvFault(IRQ_ILLEGAL_INSN, op.pc, "VEC_CAST forbids CSR_VEC_SHAPE.row_bcast_en=1")

    src_eb = _dtype_elem_bytes(src_dtype)
    dst_eb = _dtype_elem_bytes(dst_dtype)

    # 1-lane scalar mode
    if _is_sreg(dst):
        if dst < 0xF004:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"VEC_CAST illegal write to RO {dst:#x}")
        if _is_sreg(src0):
            s_val = _read_elem_from_sreg(core.read_sreg(src0), src_dtype)
        else:
            _check_l1_lines(core, src0, 1, op.pc)
            s_val = _read_elem_from_l1(core.l1, src0 * 32, src_dtype)
        res = _cast_elem(s_val, src_dtype, dst_dtype, round_mode, sat_en)
        core.write_sreg(dst, _sreg_encode_result(res, dst_dtype))
        return

    rows = (vec_shape >> 32) & 0x7FFF
    vec_len = (vec_shape >> 16) & 0xFFFF
    row_stride_csr = vec_shape & 0xFFFF
    if rows == 0 or vec_len == 0:
        return

    src_lines = (vec_len * src_eb + 31) // 32
    dst_lines = (vec_len * dst_eb + 31) // 32
    if row_stride_csr != 0:
        if row_stride_csr < max(src_lines, dst_lines):
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                op.pc,
                f"VEC_CAST row_stride_lines({row_stride_csr}) < max(S_src={src_lines}, S_dst={dst_lines})",
            )
        src_stride = row_stride_csr
        dst_stride = row_stride_csr
    else:
        src_stride = src_lines
        dst_stride = dst_lines

    src0_is_sreg = _is_sreg(src0)
    for r in range(rows):
        _check_l1_lines(core, dst + r * dst_stride, dst_lines, op.pc)
        if not src0_is_sreg:
            _check_l1_lines(core, src0 + r * src_stride, src_lines, op.pc)

    # Unequal-width transforms forbid L1 src/dst overlap (ISA §5.34)
    if (not src0_is_sreg) and (src_eb != dst_eb):
        src_span = (rows - 1) * src_stride + src_lines
        dst_span = (rows - 1) * dst_stride + dst_lines
        if src0 < (dst + dst_span) and dst < (src0 + src_span):
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                op.pc,
                f"VEC_CAST unequal-width L1 overlap: src=[{src0:#x},+{src_span}) dst=[{dst:#x},+{dst_span})",
            )

    l1 = core.l1
    s0_val = _read_elem_from_sreg(core.read_sreg(src0), src_dtype) if src0_is_sreg else 0

    # Bit-exact NumPy fast path for VEC_CAST (int <-> int, FP16 -> FP16, and INT8/UINT8 -> FP16)
    if _USE_NUMPY and dst_stride >= dst_lines and (
        (src_dtype != int(DType.FP16) and dst_dtype != int(DType.FP16))
        or (src_dtype == int(DType.FP16) and dst_dtype == int(DType.FP16))
        or (src_dtype in (int(DType.INT8), int(DType.UINT8)) and dst_dtype == int(DType.FP16))
    ):
        src_np_dt = _np_dtype_for_isa(src_dtype)
        dst_np_dt = _np_dtype_for_isa(dst_dtype)
        if src0_is_sreg:
            src_arr = np.full((rows, vec_len), s0_val, dtype=np.int64)
        else:
            src_arr = _np_l1_strided_view(l1, src0, rows, vec_len, src_stride, src_np_dt)
        if src_dtype == int(DType.FP16) and dst_dtype == int(DType.FP16):
            out_arr = np.array(src_arr, dtype=np.uint16, copy=True)
        elif dst_dtype == int(DType.FP16):
            # INT8 [-128,127] & UINT8 [0,255] convert 100% losslessly to FP16
            out_arr = src_arr.astype(np.float16).view(np.uint16)
        else:
            out_arr = _np_finalize_int(src_arr.astype(np.int64), dst_dtype, sat_en)
        dst_view = _np_l1_strided_view(l1, dst, rows, vec_len, dst_stride, dst_np_dt)
        dst_view[...] = out_arr
        return

    staged_rows: List[bytearray] = []
    for r in range(rows):
        s0_base = (src0 + r * src_stride) * 32
        row_out = bytearray(vec_len * dst_eb)
        for c in range(vec_len):
            v = s0_val if src0_is_sreg else _read_elem_from_l1(l1, s0_base + c * src_eb, src_dtype)
            res = _cast_elem(v, src_dtype, dst_dtype, round_mode, sat_en)
            _pack_elem_into_buf(row_out, c * dst_eb, res, dst_dtype)
        staged_rows.append(row_out)

    for r, row_out in enumerate(staged_rows):
        dst_base = (dst + r * dst_stride) * 32
        l1[dst_base : dst_base + vec_len * dst_eb] = row_out


def _exec_vec_sfu(core: PvCoreState, op: PipeMicroOp) -> None:
    """Bit-exact VEC_SFU (INT8/UINT8, sfu_func_id=8..15) raw 8-bit LUT_SRAM lookup (LLD §4.2.7)."""
    flags = op.insn.flags
    dtype = flags & 0xF
    sfu_func_id = op.insn.src1 & 0xF

    if dtype not in (int(DType.INT8), int(DType.UINT8)) or sfu_func_id < 8:
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            op.pc,
            f"VEC_SFU requires INT8/UINT8 & sfu_func_id in 8..15, got dtype={dtype:#x}, id={sfu_func_id}",
        )

    dst = op.resolved_dst
    src0 = op.resolved_src0
    for operand in (dst, src0):
        if operand > SCALAR_END:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"VEC_SFU operand {operand:#x} > 0xF0FF")

    vec_shape = op.csr_snap[int(CsrId.CSR_VEC_SHAPE)]
    row_bcast_en = (vec_shape >> 47) & 1
    if row_bcast_en != 0:
        raise PvFault(IRQ_ILLEGAL_INSN, op.pc, "VEC_SFU forbids CSR_VEC_SHAPE.row_bcast_en=1")

    bank = sfu_func_id - 8  # 0..7
    bank_base_byte = bank * 16 * 32  # 512 B per bank; low 256 B (8 lines) holds INT8/UINT8 LUT
    lut = core.lut_sram

    # 1-lane scalar mode
    if _is_sreg(dst):
        if dst < 0xF004:
            raise PvFault(IRQ_ILLEGAL_INSN, op.pc, f"VEC_SFU illegal write to RO {dst:#x}")
        if _is_sreg(src0):
            idx = core.read_sreg(src0) & 0xFF
        else:
            _check_l1_lines(core, src0, 1, op.pc)
            idx = core.l1[src0 * 32] & 0xFF
        # Raw 8-bit bit-pattern index (ZERO +128 offset!)
        out_u8 = lut[bank_base_byte + idx]
        out_val = s8(out_u8) if dtype == int(DType.INT8) else out_u8
        core.write_sreg(dst, _sreg_encode_result(out_val, dtype))
        return

    rows = (vec_shape >> 32) & 0x7FFF
    vec_len = (vec_shape >> 16) & 0xFFFF
    row_stride_csr = vec_shape & 0xFFFF
    if rows == 0 or vec_len == 0:
        return

    row_lines = (vec_len + 31) // 32
    eff_stride = row_stride_csr if row_stride_csr != 0 else row_lines

    src0_is_sreg = _is_sreg(src0)
    for r in range(rows):
        _check_l1_lines(core, dst + r * eff_stride, row_lines, op.pc)
        if not src0_is_sreg:
            _check_l1_lines(core, src0 + r * eff_stride, row_lines, op.pc)

    l1 = core.l1
    s0_out_u8 = lut[bank_base_byte + (core.read_sreg(src0) & 0xFF)] if src0_is_sreg else 0

    # Bit-exact NumPy fast path for VEC_SFU (256-entry LUT_SRAM raw 8-bit gather)
    if _USE_NUMPY and eff_stride >= row_lines:
        dst_view = _np_l1_strided_view(l1, dst, rows, vec_len, eff_stride, np.dtype(np.uint8))
        if src0_is_sreg:
            dst_view[...] = np.uint8(s0_out_u8)
        else:
            lut_tbl = np.frombuffer(lut, dtype=np.uint8, count=256, offset=bank_base_byte)
            src_view = _np_l1_strided_view(l1, src0, rows, vec_len, eff_stride, np.dtype(np.uint8))
            dst_view[...] = lut_tbl[src_view]
        return

    for r in range(rows):
        dst_base = (dst + r * eff_stride) * 32
        s0_base = (src0 + r * eff_stride) * 32
        row_out = bytearray(vec_len)
        if src0_is_sreg:
            row_out[:] = bytes([s0_out_u8]) * vec_len
        else:
            for c in range(vec_len):
                idx = l1[s0_base + c] & 0xFF
                row_out[c] = lut[bank_base_byte + idx]
        l1[dst_base : dst_base + vec_len] = row_out


def _exec_pipe_op(core: PvCoreState, ddr: PvMemoryModel, op: PipeMicroOp) -> None:
    m = op.insn.mnemonic
    if m == "TMA_LOAD_2D":
        _exec_tma_load_2d(core, ddr, op)
    elif m == "TMA_LOAD_IM2COL":
        _exec_tma_load_im2col(core, ddr, op)
    elif m == "TMA_RESIZE":
        _exec_tma_resize(core, op)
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
    elif m == "VEC_FMA":
        _exec_vec_fma(core, op)
    elif m == "VEC_CAST":
        _exec_vec_cast(core, op)
    elif m == "VEC_SFU":
        _exec_vec_sfu(core, op)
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

        # Data-plane pipe instructions: resolve @AGU & snapshot CSRs (and TMA_RESIZE SRC1 scalar) at Issue stage
        sreg_snap: Dict[int, int] = {}
        if m == "TMA_LOAD_2D":
            use_agu_ext = (insn.flags >> 3) & 1
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0) if use_agu_ext else insn.src0
            rsrc1 = insn.src1
            pid = int(PipeId.TMA_LD)
        elif m == "TMA_LOAD_IM2COL":
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0)
            rsrc1 = _resolve_agu(c, insn.src1)
            pid = int(PipeId.TMA_LD)
        elif m == "TMA_RESIZE":
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0)
            rsrc1 = insn.src1
            if not _is_sreg(rsrc1):
                raise PvFault(
                    IRQ_ILLEGAL_INSN,
                    cur_pc,
                    f"TMA_RESIZE SRC1 must be scalar S0..S255, got {rsrc1:#x}",
                )
            sreg_snap[rsrc1] = c.read_sreg(rsrc1)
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
        elif m in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX", "VEC_FMA"):
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0)
            rsrc1 = _resolve_agu(c, insn.src1)
            pid = int(PipeId.VEC)
        elif m in ("VEC_CAST", "VEC_SFU"):
            rdst = _resolve_agu(c, insn.dst)
            rsrc0 = _resolve_agu(c, insn.src0)
            rsrc1 = insn.src1
            pid = int(PipeId.VEC)
        else:
            raise PvFault(IRQ_ILLEGAL_INSN, cur_pc, f"Unhandled mnemonic {m}")

        snap = _snapshot_csrs(c, m)
        pipe_q[pid].append(PipeMicroOp(cur_pc, insn, rdst, rsrc0, rsrc1, snap, sreg_snap))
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
