"""Strict 64-bit ISA v1.0 decoder, rsvd(0) checker, and Iter-1 P1 feature gate (#23 P0-4).

Design-Doc: verif/docs/4.1_hw_dv_lld.md, arch/specs/npu_isa_v1.md
Sections: §2.1, §2.4, §3.1, §3.2, §3.3
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from typing import Dict, Set, Tuple

from sw.compiler.ir.npu_isa_v1 import (
    CSU_IRQ_BITS,
    CsrId,
    DType,
    INSTRUCTIONS,
)

from .state import DecodedInsn, PvConfig, PvFault

# Build reverse lookup (class_id, opcode) -> (mnemonic, phase, pipe) strictly from SSOT
_OP_LOOKUP: Dict[Tuple[int, int], Tuple[str, str, str]] = {
    (cls_id, op): (mnem, phase, pipe)
    for mnem, (cls_id, op, phase, pipe) in INSTRUCTIONS.items()
}

# Iter-1 19 implemented P1 instructions (PM Ruling #15)
ITER1_P1_MNEMONICS: Set[str] = {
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

# All 23 P1 instructions from npu_isa_v1.jsonc
ALL_P1_MNEMONICS: Set[str] = {
    mnem for mnem, (_, _, phase, _) in INSTRUCTIONS.items() if phase == "P1"
}

# Writable P1 CSR IDs in Iter-1 (G1..G6, excluding G0 host-only 0x00..0x07 and P2/P3 CSRs)
ITER1_WRITABLE_CSRS: Set[int] = {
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

IRQ_ILLEGAL_INSN = CSU_IRQ_BITS["ILLEGAL_INSN"]


def _is_agu_alias(addr: int) -> bool:
    return 0xEF00 <= addr <= 0xEF07


def _is_scalar_addr(addr: int) -> bool:
    return 0xF000 <= addr <= 0xF0FF


def validate_cfg_seti(csr_id: int, imm48: int, cfg: PvConfig, pc: int) -> None:
    """Validate CFG_SETI CSR ownership, reserved bits, and Iter-1 unsupported feature bits (#23 P0-4)."""
    if 0x00 <= csr_id <= 0x07:
        raise PvFault(IRQ_ILLEGAL_INSN, pc, f"CFG_SETI cannot write Host-only G0 CSR {csr_id:#x}")
    if csr_id not in ITER1_WRITABLE_CSRS:
        raise PvFault(IRQ_ILLEGAL_INSN, pc, f"CFG_SETI undefined/unsupported CSR {csr_id:#x}")

    if not cfg.strict_rsvd_zero:
        return

    if csr_id in (0x08, 0x09, 0x0A, 0x0B):  # CSR_QUANT_0..3
        if (imm48 >> 43) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"CSR_QUANT rsvd[47:43] non-zero: {imm48:#x}")
        scale_is_fp16 = (imm48 >> 42) & 1
        gran = (imm48 >> 40) & 0x3
        shift_amt = (imm48 >> 32) & 0xFF
        if gran == 3:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "CSR_QUANT gran=3 reserved")
        if cfg.iter1_p1_profile:
            if scale_is_fp16 != 0:
                raise PvFault(IRQ_ILLEGAL_INSN, pc, "Iter-1 forbids CSR_QUANT.scale_is_fp16=1")
            if gran >= 2:
                raise PvFault(IRQ_ILLEGAL_INSN, pc, f"Iter-1 forbids CSR_QUANT.gran={gran}")
            if shift_amt > 47:
                raise PvFault(IRQ_ILLEGAL_INSN, pc, f"CSR_QUANT.shift_amt={shift_amt} > 47")
    elif csr_id in (0x0C, 0x0D, 0x0E, 0x0F):  # CSR_POSTOP_0..3
        if (imm48 >> 38) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"CSR_POSTOP rsvd[47:38] non-zero: {imm48:#x}")
        round_mode = (imm48 >> 35) & 0x3
        act_type = (imm48 >> 32) & 0x7
        if round_mode >= 2:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"CSR_POSTOP illegal round_mode={round_mode}")
        if act_type >= 4:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"CSR_POSTOP illegal act_type={act_type}")
    elif csr_id == 0x10:  # CSR_EXT_AXI_ATTR
        if (imm48 >> 24) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "CSR_EXT_AXI_ATTR rsvd[47:24] non-zero")
    elif csr_id == 0x11:  # CSR_WGT_DEQUANT
        if (imm48 >> 41) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "CSR_WGT_DEQUANT rsvd[47:41] non-zero")
    elif csr_id == 0x1A:  # CSR_TMA_LD_ATTR
        if (imm48 >> 5) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "CSR_TMA_LD_ATTR rsvd[47:5] non-zero")
        if cfg.iter1_p1_profile and ((imm48 >> 4) & 1) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "Iter-1 forbids CSR_TMA_LD_ATTR.sparse_24_en=1")
    elif csr_id == 0x22:  # CSR_TMA_ST_ATTR
        if (imm48 >> 4) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "CSR_TMA_ST_ATTR rsvd[47:4] non-zero")
    elif csr_id == 0x28:  # CSR_MXU_SHAPE
        if cfg.iter1_p1_profile:
            if ((imm48 >> 47) & 1) != 0:
                raise PvFault(IRQ_ILLEGAL_INSN, pc, "Iter-1 forbids CSR_MXU_SHAPE.sparse=1")
            if ((imm48 >> 46) & 1) != 0:
                raise PvFault(IRQ_ILLEGAL_INSN, pc, "Iter-1 forbids CSR_MXU_SHAPE.gemv_fold=1")
    elif csr_id == 0x29:  # CSR_PPU_ATTR
        if ((imm48 >> 4) & 0xFF) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "CSR_PPU_ATTR rsvd[11:4] non-zero")


def decode_u64(word: int, cfg: PvConfig, pc: int = 0) -> DecodedInsn:
    """Decode a 64-bit instruction word and enforce all SSOT rsvd(0) & Iter-1 P1 checks."""
    word &= 0xFFFF_FFFF_FFFF_FFFF
    class_id = (word >> 60) & 0xF
    opcode = (word >> 54) & 0x3F
    flags = (word >> 48) & 0x3F
    dst = (word >> 32) & 0xFFFF
    src0 = (word >> 16) & 0xFFFF
    src1 = word & 0xFFFF
    imm48 = word & 0xFFFF_FFFF_FFFF

    entry = _OP_LOOKUP.get((class_id, opcode))
    if entry is None:
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            pc,
            f"Unknown instruction class={class_id:#x} opcode={opcode:#x}",
        )
    mnemonic, _phase, pipe = entry

    allowed = ITER1_P1_MNEMONICS if cfg.iter1_p1_profile else ALL_P1_MNEMONICS
    if mnemonic not in allowed:
        raise PvFault(
            IRQ_ILLEGAL_INSN,
            pc,
            f"Instruction {mnemonic} disabled under iter1_p1_profile={cfg.iter1_p1_profile}",
        )

    if cfg.strict_rsvd_zero:
        _check_insn_fields(mnemonic, word, flags, dst, src0, src1, imm48, cfg, pc)

    return DecodedInsn(
        raw_u64=word,
        class_id=class_id,
        opcode=opcode,
        flags=flags,
        dst=dst,
        src0=src0,
        src1=src1,
        imm48=imm48,
        mnemonic=mnemonic,
        pipe=pipe,
    )


def _check_insn_fields(
    mnemonic: str,
    word: int,
    flags: int,
    dst: int,
    src0: int,
    src1: int,
    imm48: int,
    cfg: PvConfig,
    pc: int,
) -> None:
    if mnemonic == "NOP":
        if (word & 0x003F_FFFF_FFFF_FFFF) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"NOP non-zero reserved bits: {word:#018x}")
    elif mnemonic == "SET_EVENT":
        src_pipe = flags & 0x7
        if (flags >> 3) != 0 or src_pipe > 4 or src0 != 0 or src1 != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"SET_EVENT invalid fields: {word:#018x}")
    elif mnemonic == "WAIT_EVENT":
        dst_pipe = flags & 0x7
        if (flags >> 4) != 0 or dst_pipe in (5, 6) or src0 != 0 or src1 != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"WAIT_EVENT invalid fields: {word:#018x}")
    elif mnemonic == "HALT":
        if (flags >> 1) != 0 or src0 != 0 or src1 != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"HALT non-zero reserved bits: {word:#018x}")
    elif mnemonic == "LOOP_BEGIN":
        dyn = (flags >> 2) & 1
        if (flags >> 3) != 0 or src1 != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"LOOP_BEGIN non-zero reserved bits: {word:#018x}")
        if dyn == 1 and not _is_scalar_addr(dst):
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                pc,
                f"LOOP_BEGIN dyn_sreg_cnt=1 requires dst in [0xF000,0xF0FF], got {dst:#x}",
            )
    elif mnemonic == "LOOP_END":
        if (flags >> 2) != 0 or (dst >> 8) != 0 or src0 != 0 or src1 != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"LOOP_END non-zero reserved bits: {word:#018x}")
    elif mnemonic == "AGU_INIT":
        if (flags >> 5) != 0 or (src1 >> 6) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"AGU_INIT non-zero reserved bits: {word:#018x}")
    elif mnemonic == "AGU_STEP":
        if (flags >> 5) != 0 or src1 != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"AGU_STEP non-zero reserved bits: {word:#018x}")
    elif mnemonic == "CFG_SETI":
        validate_cfg_seti(flags, imm48, cfg, pc)
    elif mnemonic == "MOVI":
        is_fp16_low = flags & 1
        if (flags >> 1) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"MOVI non-zero reserved flags: {flags:#x}")
        if dst < 0xF004 or dst > 0xF0FF:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"MOVI illegal dst sreg {dst:#x}")
        if is_fp16_low == 1 and src0 != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "MOVI is_fp16_low=1 requires src0==0")
    elif mnemonic == "TMA_LOAD_2D":
        use_agu_ext = (flags >> 3) & 1
        bcast_en = (flags >> 4) & 1
        if cfg.iter1_p1_profile and bcast_en != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "Iter-1 forbids TMA_LOAD_2D.bcast_en=1 (#23 P0-4)")
        if use_agu_ext == 1 and (src1 != 0 or not _is_agu_alias(src0)):
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                pc,
                f"TMA_LOAD_2D use_agu_ext=1 requires src0=@AGU and src1=0, got {src0:#x}/{src1:#x}",
            )
    elif mnemonic == "TMA_STORE_2D":
        use_agu_ext = (flags >> 3) & 1
        if (flags >> 5) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "TMA_STORE_2D flags[5] must be 0")
        if use_agu_ext == 1 and (src0 != 0 or not _is_agu_alias(dst)):
            raise PvFault(
                IRQ_ILLEGAL_INSN,
                pc,
                f"TMA_STORE_2D use_agu_ext=1 requires dst=@AGU and src0=0, got {dst:#x}/{src0:#x}",
            )
    elif mnemonic == "TMA_COPY_L1":
        if (flags >> 1) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "TMA_COPY_L1 flags[5:1] must be 0")
    elif mnemonic == "MXU_GEMM":
        act_dtype = flags & 0xF
        if cfg.iter1_p1_profile and act_dtype != int(DType.INT8):
            raise PvFault(IRQ_ILLEGAL_INSN, pc, f"Iter-1 MXU_GEMM requires INT8, got {act_dtype}")
    elif mnemonic == "PPU_STORE":
        out_dtype = flags & 0xF
        acc_is_fp32 = (flags >> 5) & 1
        if cfg.iter1_p1_profile:
            if out_dtype != int(DType.INT8):
                raise PvFault(
                    IRQ_ILLEGAL_INSN,
                    pc,
                    f"Iter-1 PPU_STORE requires out_dtype=INT8(0), got {out_dtype}",
                )
            if acc_is_fp32 != 0:
                raise PvFault(IRQ_ILLEGAL_INSN, pc, "Iter-1 PPU_STORE forbids acc_is_fp32=1")
    elif mnemonic in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX"):
        dtype = flags & 0xF
        if mnemonic == "VEC_MAX" and ((flags >> 5) & 1) != 0:
            raise PvFault(IRQ_ILLEGAL_INSN, pc, "VEC_MAX flags[5] must be 0")
        if cfg.iter1_p1_profile and dtype not in (int(DType.INT8), int(DType.INT32)):
            raise PvFault(
                IRQ_ILLEGAL_INSN, pc, f"Iter-1 {mnemonic} requires INT8/INT32, got {dtype}"
            )
