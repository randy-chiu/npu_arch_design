"""Independent 64-bit ISA v1.0 Decoder & Strict Iter-1 / Phase 2A-2 / P1 Gate Checker for CA Model.

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §1.2, §3.2.2, §4.2.3, §5.2.2, 附录 A
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Derived directly from frozen SSOT sw/compiler/ir/npu_isa_v1.py & npub_format.py.
Zero dependency on verif/pv_model/.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Tuple

from sw.compiler.ir.npu_isa_v1 import (
    CsrId,
    DType,
    INSTRUCTIONS,
    ONCHIP_ADDR_MAP,
)
from sw.compiler.ir.npub_format import NpubHeader, unpack_npub

from .sku_config import CaIllegalInsnError, CaNpubFormatError, IsaSubsetMode

# Reverse lookup: (class_id, opcode) -> (mnemonic, phase, pipe_name)
_DECODE_TABLE: Dict[Tuple[int, int], Tuple[str, str, str]] = {
    (cls_id, op): (mnem, phase, pipe_name)
    for mnem, (cls_id, op, phase, pipe_name) in INSTRUCTIONS.items()
}

ITER1_19_MNEMONICS: FrozenSet[str] = frozenset(
    {
        "NOP",
        "SET_EVENT",
        "WAIT_EVENT",
        "HALT",
        "LOOP_BEGIN",
        "LOOP_END",
        "AGU_INIT",
        "AGU_STEP",
        "CFG_SETI",
        "MOVI",
        "TMA_LOAD_2D",
        "TMA_STORE_2D",
        "TMA_COPY_L1",
        "MXU_GEMM",
        "PPU_STORE",
        "VEC_ADD",
        "VEC_SUB",
        "VEC_MUL",
        "VEC_MAX",
    }
)

# Phase 2A-2 Vision CNN active subset: 19 Iter-1 + 5 Vision instructions = 24 active mnemonics (CAP_IM2COL)
PHASE2A_24_MNEMONICS: FrozenSet[str] = ITER1_19_MNEMONICS | frozenset(
    {
        "TMA_LOAD_IM2COL",
        "TMA_RESIZE",
        "VEC_FMA",
        "VEC_CAST",
        "VEC_SFU",
    }
)

P1_FULL_MNEMONICS: FrozenSet[str] = frozenset(
    mnem for mnem, (_, _, phase, _) in INSTRUCTIONS.items() if phase == "P1"
)

# Full P1 + Phase 2A-2 vision superset used by `p1_full` (asic preset)
_P1_PLUS_VISION_MNEMONICS: FrozenSet[str] = P1_FULL_MNEMONICS | PHASE2A_24_MNEMONICS

# Valid P1 CSR IDs (G0 0x00..0x07 are Host-only and forbidden for CFG_SETI)
VALID_P1_RW_CSRS: FrozenSet[int] = frozenset(
    {
        int(CsrId.CSR_QUANT_0),
        int(CsrId.CSR_QUANT_1),
        int(CsrId.CSR_QUANT_2),
        int(CsrId.CSR_QUANT_3),
        int(CsrId.CSR_POSTOP_0),
        int(CsrId.CSR_POSTOP_1),
        int(CsrId.CSR_POSTOP_2),
        int(CsrId.CSR_POSTOP_3),
        int(CsrId.CSR_EXT_AXI_ATTR),
        int(CsrId.CSR_WGT_DEQUANT),
        int(CsrId.CSR_TMA_LD_STRIDE),
        int(CsrId.CSR_TMA_LD_SHAPE),
        int(CsrId.CSR_TMA_LD_ATTR),
        int(CsrId.CSR_TMA_ST_STRIDE),
        int(CsrId.CSR_TMA_ST_SHAPE),
        int(CsrId.CSR_TMA_ST_ATTR),
        int(CsrId.CSR_MXU_SHAPE),
        int(CsrId.CSR_PPU_ATTR),
        int(CsrId.CSR_VEC_SHAPE),
    }
)

# Phase 2A-2 activates CSR_TMA_LD_AUX0..2 (0x1B..0x1D) for Im2Col & Resize
VALID_PHASE2A_RW_CSRS: FrozenSet[int] = VALID_P1_RW_CSRS | frozenset(
    {
        int(CsrId.CSR_TMA_LD_AUX0),
        int(CsrId.CSR_TMA_LD_AUX1),
        int(CsrId.CSR_TMA_LD_AUX2),
    }
)

_SCALAR_BASE = ONCHIP_ADDR_MAP["SCALAR_BASE"]  # 0xF000
_SCALAR_END = ONCHIP_ADDR_MAP["SCALAR_END"]    # 0xF0FF
_AGU_BASE = ONCHIP_ADDR_MAP["AGU_ALIAS_BASE"]  # 0xEF00
_AGU_END = ONCHIP_ADDR_MAP["AGU_ALIAS_END"]    # 0xEF07

_VALID_DTYPE_VALUES: FrozenSet[int] = frozenset(int(dt) for dt in DType)
_PHASE2A_PPU_DTYPES: FrozenSet[int] = frozenset(
    {int(DType.INT8), int(DType.UINT8), int(DType.FP16)}
)
_PHASE2A_VEC_ALU_DTYPES: FrozenSet[int] = frozenset(
    {int(DType.INT8), int(DType.UINT8), int(DType.INT32)}
)
_PHASE2A_VEC_FMA_DTYPES: FrozenSet[int] = frozenset(
    {int(DType.INT8), int(DType.UINT8), int(DType.INT16), int(DType.INT32)}
)
_PHASE2A_VEC_CAST_DTYPES: FrozenSet[int] = frozenset(
    {int(DType.INT8), int(DType.UINT8), int(DType.INT16), int(DType.INT32), int(DType.FP16)}
)

_ELEM_BYTES_MAP: Dict[int, float] = {
    int(DType.INT8): 1.0,
    int(DType.UINT8): 1.0,
    int(DType.INT16): 2.0,
    int(DType.INT32): 4.0,
    int(DType.Q15): 2.0,
    int(DType.INT4): 0.5,
    int(DType.UINT4): 0.5,
    int(DType.FP16): 2.0,
    int(DType.BF16): 2.0,
    int(DType.FP32): 4.0,
    int(DType.FP8_E4M3): 1.0,
    int(DType.FP8_E5M2): 1.0,
}


def elem_bytes(dtype_id: int) -> float:
    if dtype_id not in _ELEM_BYTES_MAP:
        raise ValueError(f"Unsupported dtype_id={dtype_id:#x}")
    return _ELEM_BYTES_MAP[dtype_id]


def is_sreg_addr(addr: int) -> bool:
    return _SCALAR_BASE <= addr <= _SCALAR_END


def is_agu_alias(addr: int) -> bool:
    return _AGU_BASE <= addr <= _AGU_END


@dataclass(frozen=True)
class DecodedInsn:
    pc: int
    raw_u64: int
    mnemonic: str
    class_id: int
    opcode: int
    flags: int
    dst: int
    src0: int
    src1: int
    imm48: int
    pipe_name: str


def validate_cfg_seti_imm48(
    csr_id: int,
    imm48: int,
    pc: int,
    raw_u64: int,
    isa_subset_mode: IsaSubsetMode,
) -> None:
    """Validate CSR write permissions, reserved bits, and Iter-1 / Phase 2A-2 feature gates at decode time."""
    if 0x00 <= csr_id <= 0x07:
        raise CaIllegalInsnError(pc, raw_u64, f"CFG_SETI cannot write Host-only G0 CSR 0x{csr_id:02x}")
    valid_csrs = VALID_P1_RW_CSRS if isa_subset_mode == "iter1_19" else VALID_PHASE2A_RW_CSRS
    if csr_id not in valid_csrs:
        raise CaIllegalInsnError(pc, raw_u64, f"CFG_SETI writes undefined/disabled CSR 0x{csr_id:02x}")

    if 0x08 <= csr_id <= 0x0B:  # CSR_QUANT_0..3
        if (imm48 >> 43) != 0:
            raise CaIllegalInsnError(pc, raw_u64, "CSR_QUANT rsvd[47:43] != 0")
        scale_is_fp16 = (imm48 >> 42) & 0x1
        gran = (imm48 >> 40) & 0x3
        shift_amt = (imm48 >> 32) & 0xFF
        if isa_subset_mode == "iter1_19":
            if scale_is_fp16 != 0:
                raise CaIllegalInsnError(pc, raw_u64, "Iter-1 forbids CSR_QUANT.scale_is_fp16=1")
            if gran >= 2:
                raise CaIllegalInsnError(pc, raw_u64, f"Iter-1 forbids CSR_QUANT.gran={gran}")
            if shift_amt > 47:
                raise CaIllegalInsnError(pc, raw_u64, f"Iter-1 forbids CSR_QUANT.shift_amt={shift_amt} > 47")
        elif isa_subset_mode == "phase2a_24":
            if gran >= 2:
                raise CaIllegalInsnError(pc, raw_u64, f"Phase 2A-2 forbids CSR_QUANT.gran={gran}")
            if shift_amt > 47:
                raise CaIllegalInsnError(pc, raw_u64, f"Phase 2A-2 forbids CSR_QUANT.shift_amt={shift_amt} > 47")
    elif 0x0C <= csr_id <= 0x0F:  # CSR_POSTOP_0..3
        if (imm48 >> 38) != 0:
            raise CaIllegalInsnError(pc, raw_u64, "CSR_POSTOP rsvd[47:38] != 0")
        round_mode = (imm48 >> 35) & 0x3
        act_type = (imm48 >> 32) & 0x7
        if act_type >= 4:
            raise CaIllegalInsnError(pc, raw_u64, f"CSR_POSTOP reserved act_type={act_type}")
        if isa_subset_mode in ("iter1_19", "phase2a_24") and round_mode >= 2:
            raise CaIllegalInsnError(pc, raw_u64, f"{isa_subset_mode} forbids CSR_POSTOP.round_mode={round_mode}")
    elif csr_id == int(CsrId.CSR_EXT_AXI_ATTR):
        if (imm48 >> 24) != 0:
            raise CaIllegalInsnError(pc, raw_u64, "CSR_EXT_AXI_ATTR rsvd[47:24] != 0")
    elif csr_id == int(CsrId.CSR_WGT_DEQUANT):
        if (imm48 >> 41) != 0:
            raise CaIllegalInsnError(pc, raw_u64, "CSR_WGT_DEQUANT rsvd[47:41] != 0")
    elif csr_id == int(CsrId.CSR_TMA_LD_ATTR):
        if (imm48 >> 5) != 0:
            raise CaIllegalInsnError(pc, raw_u64, "CSR_TMA_LD_ATTR rsvd[47:5] != 0")
        sparse_24 = (imm48 >> 4) & 0x1
        if isa_subset_mode in ("iter1_19", "phase2a_24") and sparse_24 != 0:
            raise CaIllegalInsnError(pc, raw_u64, f"{isa_subset_mode} forbids CSR_TMA_LD_ATTR.sparse_24_en=1")
    elif csr_id == int(CsrId.CSR_TMA_ST_ATTR):
        if (imm48 >> 4) != 0:
            raise CaIllegalInsnError(pc, raw_u64, "CSR_TMA_ST_ATTR rsvd[47:4] != 0")
    elif csr_id == int(CsrId.CSR_MXU_SHAPE):
        sparse = (imm48 >> 47) & 0x1
        gemv_fold = (imm48 >> 46) & 0x1
        if isa_subset_mode in ("iter1_19", "phase2a_24"):
            if sparse != 0:
                raise CaIllegalInsnError(pc, raw_u64, f"{isa_subset_mode} forbids CSR_MXU_SHAPE.sparse=1")
            if gemv_fold != 0:
                raise CaIllegalInsnError(pc, raw_u64, f"{isa_subset_mode} forbids CSR_MXU_SHAPE.gemv_fold=1")
    elif csr_id == int(CsrId.CSR_PPU_ATTR):
        if ((imm48 >> 4) & 0xFF) != 0:
            raise CaIllegalInsnError(pc, raw_u64, "CSR_PPU_ATTR rsvd[11:4] != 0")


def decode_u64(
    word: int,
    pc: int,
    isa_subset_mode: IsaSubsetMode = "phase2a_24",
) -> DecodedInsn:
    """Decode one 64-bit ISA v1.0 word with strict rsvd(0) and phase feature gate checks."""
    word &= 0xFFFF_FFFF_FFFF_FFFF
    class_id = (word >> 60) & 0xF
    opcode = (word >> 54) & 0x3F
    flags = (word >> 48) & 0x3F
    dst = (word >> 32) & 0xFFFF
    src0 = (word >> 16) & 0xFFFF
    src1 = word & 0xFFFF
    imm48 = word & 0xFFFF_FFFF_FFFF

    entry = _DECODE_TABLE.get((class_id, opcode))
    if entry is None:
        raise CaIllegalInsnError(
            pc, word, f"Undefined (class=0x{class_id:x}, opcode=0x{opcode:02x})"
        )
    mnemonic, phase, pipe_name = entry

    if isa_subset_mode == "iter1_19":
        allowed = ITER1_19_MNEMONICS
    elif isa_subset_mode == "phase2a_24":
        allowed = PHASE2A_24_MNEMONICS
    else:
        allowed = _P1_PLUS_VISION_MNEMONICS
    if mnemonic not in allowed:
        raise CaIllegalInsnError(
            pc,
            word,
            f"Instruction {mnemonic} (phase={phase}) disabled in isa_subset_mode={isa_subset_mode!r}",
        )

    # Strict per-instruction rsvd(0) & field legality checks (aligned with p1_mas_pinlist.md §2.1 & npu_isa_v1.md §5)
    if mnemonic == "NOP":
        if (word & 0x003F_FFFF_FFFF_FFFF) != 0:
            raise CaIllegalInsnError(pc, word, "NOP low 54 bits must be 0")
    elif mnemonic == "SET_EVENT":
        src_pipe = flags & 0x7
        if (flags >> 3) != 0 or src0 != 0 or src1 != 0 or src_pipe > 4:
            raise CaIllegalInsnError(pc, word, f"SET_EVENT illegal flags/rsvd (flags=0x{flags:02x})")
    elif mnemonic == "WAIT_EVENT":
        dst_pipe = flags & 0x7
        if (flags >> 4) != 0 or src0 != 0 or src1 != 0 or dst_pipe not in (0, 1, 2, 3, 4, 7):
            raise CaIllegalInsnError(pc, word, f"WAIT_EVENT illegal flags/rsvd (flags=0x{flags:02x})")
    elif mnemonic == "HALT":
        if (flags >> 1) != 0 or src0 != 0 or src1 != 0:
            raise CaIllegalInsnError(pc, word, "HALT reserved bits must be 0")
    elif mnemonic == "LOOP_BEGIN":
        dyn_sreg = (flags >> 2) & 0x1
        if (flags >> 3) != 0 or src1 != 0:
            raise CaIllegalInsnError(pc, word, "LOOP_BEGIN reserved bits must be 0")
        if dyn_sreg == 1 and not is_sreg_addr(dst):
            raise CaIllegalInsnError(
                pc, word, f"LOOP_BEGIN(dyn_sreg=1) DST=0x{dst:04x} outside [0xF000, 0xF0FF]"
            )
    elif mnemonic == "LOOP_END":
        if (flags >> 2) != 0 or (dst >> 8) != 0 or src0 != 0 or src1 != 0:
            raise CaIllegalInsnError(pc, word, "LOOP_END reserved bits must be 0")
    elif mnemonic == "AGU_INIT":
        if (flags >> 5) != 0 or (src1 >> 6) != 0:
            raise CaIllegalInsnError(pc, word, "AGU_INIT reserved bits must be 0")
    elif mnemonic == "AGU_STEP":
        if (flags >> 5) != 0 or src1 != 0:
            raise CaIllegalInsnError(pc, word, "AGU_STEP reserved bits must be 0")
    elif mnemonic == "CFG_SETI":
        validate_cfg_seti_imm48(flags, imm48, pc, word, isa_subset_mode)
    elif mnemonic == "MOVI":
        is_fp16_low = flags & 0x1
        if (flags >> 1) != 0:
            raise CaIllegalInsnError(pc, word, "MOVI FLAGS[5:1] != 0")
        if is_fp16_low == 1 and src0 != 0:
            raise CaIllegalInsnError(pc, word, "MOVI(is_fp16_low=1) requires SRC0 == 0")
        if not ((_SCALAR_BASE + 4) <= dst <= _SCALAR_END):
            raise CaIllegalInsnError(
                pc, word, f"MOVI DST=0x{dst:04x} must be writable scalar S4..S255"
            )
    elif mnemonic == "TMA_LOAD_2D":
        use_agu = (flags >> 3) & 0x1
        bcast_en = (flags >> 4) & 0x1
        if use_agu == 1 and src1 != 0:
            raise CaIllegalInsnError(pc, word, "TMA_LOAD_2D(use_agu=1) requires SRC1 == 0")
        if isa_subset_mode in ("iter1_19", "phase2a_24") and bcast_en != 0:
            raise CaIllegalInsnError(pc, word, f"{isa_subset_mode} forbids TMA_LOAD_2D.bcast_en=1")
    elif mnemonic == "TMA_LOAD_IM2COL":
        if (flags >> 5) != 0:
            raise CaIllegalInsnError(pc, word, "TMA_LOAD_IM2COL FLAGS[5] != 0")
    elif mnemonic == "TMA_RESIZE":
        dtype = flags & 0xF
        mode = (flags >> 4) & 0x1
        if dtype not in _VALID_DTYPE_VALUES:
            raise CaIllegalInsnError(pc, word, f"TMA_RESIZE invalid dtype={dtype}")
        if not is_sreg_addr(src1):
            raise CaIllegalInsnError(
                pc, word, f"TMA_RESIZE SRC1=0x{src1:04x} must be scalar S0..S255"
            )
        if isa_subset_mode == "phase2a_24" and mode == 1 and dtype not in (int(DType.INT8), int(DType.UINT8)):
            raise CaIllegalInsnError(
                pc, word, f"Phase 2A-2 TMA_RESIZE(Bilinear) only supports INT8/UINT8, got {dtype}"
            )
    elif mnemonic == "TMA_STORE_2D":
        use_agu = (flags >> 3) & 0x1
        if (flags >> 5) != 0:
            raise CaIllegalInsnError(pc, word, "TMA_STORE_2D FLAGS[5] != 0")
        if use_agu == 1 and src0 != 0:
            raise CaIllegalInsnError(pc, word, "TMA_STORE_2D(use_agu=1) requires SRC0 == 0")
    elif mnemonic == "TMA_COPY_L1":
        if (flags >> 1) != 0:
            raise CaIllegalInsnError(pc, word, "TMA_COPY_L1 FLAGS[5:1] != 0")
    elif mnemonic == "MXU_GEMM":
        act_dtype = flags & 0xF
        if act_dtype not in _VALID_DTYPE_VALUES:
            raise CaIllegalInsnError(pc, word, f"MXU_GEMM invalid act_dtype={act_dtype}")
        if isa_subset_mode in ("iter1_19", "phase2a_24") and act_dtype != int(DType.INT8):
            raise CaIllegalInsnError(pc, word, f"{isa_subset_mode} MXU_GEMM requires INT8, got {act_dtype}")
    elif mnemonic == "PPU_STORE":
        out_dtype = flags & 0xF
        acc_fp32 = (flags >> 5) & 0x1
        if out_dtype not in _VALID_DTYPE_VALUES:
            raise CaIllegalInsnError(pc, word, f"PPU_STORE invalid out_dtype={out_dtype}")
        if isa_subset_mode == "iter1_19":
            if acc_fp32 != 0:
                raise CaIllegalInsnError(pc, word, "Iter-1 PPU_STORE forbids acc_is_fp32=1")
            if out_dtype != int(DType.INT8):
                raise CaIllegalInsnError(
                    pc, word, f"Iter-1 PPU_STORE requires out_dtype=INT8(0), got {out_dtype}"
                )
        elif isa_subset_mode == "phase2a_24":
            if acc_fp32 != 0:
                raise CaIllegalInsnError(pc, word, "Phase 2A-2 PPU_STORE forbids acc_is_fp32=1")
            if out_dtype not in _PHASE2A_PPU_DTYPES:
                raise CaIllegalInsnError(
                    pc, word, f"Phase 2A-2 PPU_STORE supports INT8/UINT8/FP16(0x8), got 0x{out_dtype:x}"
                )
    elif mnemonic in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX"):
        dtype = flags & 0xF
        if dtype not in _VALID_DTYPE_VALUES:
            raise CaIllegalInsnError(pc, word, f"{mnemonic} invalid dtype={dtype}")
        if mnemonic == "VEC_MAX" and (flags >> 5) != 0:
            raise CaIllegalInsnError(pc, word, "VEC_MAX FLAGS[5] != 0")
        if isa_subset_mode == "iter1_19" and dtype not in (int(DType.INT8), int(DType.INT32)):
            raise CaIllegalInsnError(
                pc, word, f"Iter-1 {mnemonic} only supports INT8/INT32, got {dtype}"
            )
        if isa_subset_mode == "phase2a_24" and dtype not in _PHASE2A_VEC_ALU_DTYPES:
            raise CaIllegalInsnError(
                pc, word, f"Phase 2A-2 {mnemonic} only supports INT8/UINT8/INT32, got {dtype}"
            )
    elif mnemonic == "VEC_FMA":
        dtype = flags & 0xF
        if dtype not in _VALID_DTYPE_VALUES:
            raise CaIllegalInsnError(pc, word, f"VEC_FMA invalid dtype={dtype}")
        if isa_subset_mode == "phase2a_24" and dtype not in _PHASE2A_VEC_FMA_DTYPES:
            raise CaIllegalInsnError(
                pc, word, f"Phase 2A-2 VEC_FMA only supports INT8/UINT8/INT16/INT32, got {dtype}"
            )
    elif mnemonic == "VEC_CAST":
        dst_dt = flags & 0xF
        round_mode = (flags >> 4) & 0x3
        src_dt = src1 & 0xF
        if (src1 >> 5) != 0 or dst_dt not in _VALID_DTYPE_VALUES or src_dt not in _VALID_DTYPE_VALUES:
            raise CaIllegalInsnError(pc, word, "VEC_CAST invalid dtype or reserved bits")
        if isa_subset_mode == "phase2a_24":
            if round_mode not in (0, 1):
                raise CaIllegalInsnError(pc, word, f"Phase 2A-2 VEC_CAST forbids round_mode={round_mode}")
            if dst_dt not in _PHASE2A_VEC_CAST_DTYPES or src_dt not in _PHASE2A_VEC_CAST_DTYPES:
                raise CaIllegalInsnError(
                    pc,
                    word,
                    f"Phase 2A-2 VEC_CAST only supports 5x5 {{INT8,UINT8,INT16,INT32,FP16}}, got {src_dt:#x}->{dst_dt:#x}",
                )
    elif mnemonic == "VEC_REDUCE":
        dtype = flags & 0xF
        red_func = src1 & 0xF
        if (flags >> 5) != 0 or (src1 >> 4) != 0 or dtype not in _VALID_DTYPE_VALUES or red_func > 5:
            raise CaIllegalInsnError(pc, word, "VEC_REDUCE invalid flags/func/rsvd")
    elif mnemonic == "VEC_SFU":
        dtype = flags & 0xF
        sfu_func_id = src1 & 0xF
        if (flags >> 4) != 0 or (src1 >> 4) != 0 or dtype not in _VALID_DTYPE_VALUES:
            raise CaIllegalInsnError(pc, word, "VEC_SFU invalid flags/func/rsvd")
        if dtype in (int(DType.INT8), int(DType.UINT8)) and sfu_func_id < 8:
            raise CaIllegalInsnError(
                pc, word, f"VEC_SFU INT8/UINT8 LUT mode requires sfu_func_id in [8..15], got {sfu_func_id}"
            )
        if isa_subset_mode == "phase2a_24" and dtype not in (int(DType.INT8), int(DType.UINT8)):
            raise CaIllegalInsnError(
                pc, word, f"Phase 2A-2 VEC_SFU only supports INT8/UINT8 LUT mode, got dtype={dtype:#x}"
            )

    return DecodedInsn(
        pc=pc,
        raw_u64=word,
        mnemonic=mnemonic,
        class_id=class_id,
        opcode=opcode,
        flags=flags,
        dst=dst,
        src0=src0,
        src1=src1,
        imm48=imm48,
        pipe_name=pipe_name,
    )


def decode_cmd_bytes(
    cmd_bytes: bytes,
    isa_subset_mode: IsaSubsetMode = "phase2a_24",
) -> List[DecodedInsn]:
    """Decode little-endian 64-bit instruction stream bytes."""
    if len(cmd_bytes) % 8 != 0:
        raise CaNpubFormatError(f"cmd_bytes length {len(cmd_bytes)} is not a multiple of 8 bytes")
    count = len(cmd_bytes) // 8
    words = struct.unpack(f"<{count}Q", cmd_bytes) if count > 0 else ()
    return [decode_u64(w, pc, isa_subset_mode) for pc, w in enumerate(words)]


def unpack_npub_cmd(npub_blob: bytes) -> Tuple[NpubHeader, bytes]:
    """Unpack .npub container via frozen SSOT unpack_npub(), wrapping errors in CaNpubFormatError."""
    try:
        hdr, cmd_bytes, _wgt, _const = unpack_npub(npub_blob)
    except (ValueError, struct.error) as exc:
        raise CaNpubFormatError(str(exc)) from exc
    if len(cmd_bytes) % 8 != 0:
        raise CaNpubFormatError(f"NPUB cmd_size={len(cmd_bytes)} not a multiple of 8")
    return hdr, cmd_bytes
