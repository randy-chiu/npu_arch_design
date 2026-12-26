"""MachineIR, Phase 2A-2 Active ISA/CSR Constants & Event Conservation Contract (Owned by 1.3).

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md, docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §4.4, §4.5, §5.1, §5.2.3, §6.2.1, §6.3
Contracts: arch/configs/npu_isa_v1.jsonc, sw/compiler/ir/npu_isa_v1.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List

from .npu_isa_v1 import (
    CSU_CAP_BITS,
    CsrId,
    DType,
    INSTRUCTIONS,
    ONCHIP_ADDR_MAP,
)

# ── Phase 2A-2 Capability Constants (aligned with arch/configs/npu_isa_v1.jsonc) ──

CAP_INT8: int = 1 << CSU_CAP_BITS["INT8"]        # bit 0 = 0x01
CAP_FP16: int = 1 << CSU_CAP_BITS["FP16"]        # bit 1 = 0x02
CAP_IM2COL: int = 1 << CSU_CAP_BITS["IM2COL"]    # bit 5 = 0x20
PHASE2A2_HW_CAP_MASK: int = CAP_INT8 | CAP_IM2COL  # 0x21 (CSU_CAP_MASK_LO)

# ── Phase 2A-2 Active 24 Instructions (19 Iter-1 + 5 Vision CNN / LUT) ──

ITER1_ACTIVE_INSNS: FrozenSet[str] = frozenset({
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
})

PHASE2A2_DELTA_INSNS: FrozenSet[str] = frozenset({
    "TMA_LOAD_IM2COL",
    "TMA_RESIZE",
    "VEC_FMA",
    "VEC_CAST",
    "VEC_SFU",
})

PHASE2A2_ACTIVE_INSNS: FrozenSet[str] = ITER1_ACTIVE_INSNS | PHASE2A2_DELTA_INSNS

# ── Phase 2A-2 Multiplexed TMA_LD AUX CSRs (0x1B..0x1D) & Writable CSR Set ──

TMA_LD_AUX_CSRS: FrozenSet[int] = frozenset({
    int(CsrId.CSR_TMA_LD_AUX0),  # 0x1B: CSR_IM2COL_FMAP / CSR_RESIZE_SHAPE
    int(CsrId.CSR_TMA_LD_AUX1),  # 0x1C: CSR_IM2COL_KERNEL / CSR_RESIZE_CTRL
    int(CsrId.CSR_TMA_LD_AUX2),  # 0x1D: CSR_IM2COL_TILE
})

PHASE2A2_WRITABLE_CSRS: FrozenSet[int] = frozenset({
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
    int(CsrId.CSR_TMA_LD_AUX0),
    int(CsrId.CSR_TMA_LD_AUX1),
    int(CsrId.CSR_TMA_LD_AUX2),
    int(CsrId.CSR_TMA_ST_STRIDE),
    int(CsrId.CSR_TMA_ST_SHAPE),
    int(CsrId.CSR_TMA_ST_ATTR),
    int(CsrId.CSR_MXU_SHAPE),
    int(CsrId.CSR_PPU_ATTR),
    int(CsrId.CSR_VEC_SHAPE),
})

_LUT_SRAM_BASE: int = int(ONCHIP_ADDR_MAP["LUT_SRAM_BASE"])
_LUT_SRAM_END: int = int(ONCHIP_ADDR_MAP["LUT_SRAM_END"])


@dataclass(frozen=True)
class MachineInsn:
    mnemonic: str
    class_id: int
    opcode: int
    flags: int = 0
    dst: int = 0
    src0: int = 0
    src1: int = 0
    imm48: int = 0  # used by CFG_SETI

    def encode_u64(self) -> int:
        if self.mnemonic == "CFG_SETI":
            return (
                ((self.class_id & 0xF) << 60)
                | ((self.opcode & 0x3F) << 54)
                | ((self.flags & 0x3F) << 48)
                | (self.imm48 & 0xFFFF_FFFF_FFFF)
            )
        return (
            ((self.class_id & 0xF) << 60)
            | ((self.opcode & 0x3F) << 54)
            | ((self.flags & 0x3F) << 48)
            | ((self.dst & 0xFFFF) << 32)
            | ((self.src0 & 0xFFFF) << 16)
            | (self.src1 & 0xFFFF)
        )

    def is_phase2a2_active(self) -> bool:
        """Return True iff mnemonic is in the 24 Phase 2A-2 active instructions and matches ISA SSOT."""
        if self.mnemonic not in PHASE2A2_ACTIVE_INSNS:
            return False
        exp_cls, exp_op, _, _ = INSTRUCTIONS[self.mnemonic]
        return self.class_id == exp_cls and self.opcode == exp_op

    def requires_cap_im2col(self) -> bool:
        """Return True iff executing this instruction requires CAP_IM2COL (bit 5 = 0x20)."""
        if self.mnemonic in PHASE2A2_DELTA_INSNS:
            return True
        if self.mnemonic == "TMA_LOAD_2D" and (_LUT_SRAM_BASE <= self.dst <= _LUT_SRAM_END):
            return True
        if self.mnemonic == "PPU_STORE" and (self.flags & 0xF) in (int(DType.UINT8), int(DType.FP16)):
            return True
        if self.mnemonic == "CFG_SETI" and (self.flags & 0x3F) in TMA_LD_AUX_CSRS:
            return True
        return False


@dataclass
class EventSlotBudget:
    """Static verification of #SET == #WAIT conservation and <=15 in-flight token bound."""
    max_tokens: int = 15
    set_counts: Dict[int, int] = field(default_factory=lambda: {i: 0 for i in range(16)})
    wait_counts: Dict[int, int] = field(default_factory=lambda: {i: 0 for i in range(16)})
    in_flight: Dict[int, int] = field(default_factory=lambda: {i: 0 for i in range(16)})

    def record_set(self, event_mask: int) -> None:
        for slot in range(16):
            if event_mask & (1 << slot):
                self.set_counts[slot] += 1
                self.in_flight[slot] += 1
                if self.in_flight[slot] > self.max_tokens:
                    raise ValueError(f"Event slot {slot} overflow: in_flight={self.in_flight[slot]} > {self.max_tokens}")

    def record_wait(self, event_mask: int, consume: bool = True) -> None:
        for slot in range(16):
            if event_mask & (1 << slot):
                if consume:
                    self.wait_counts[slot] += 1
                    self.in_flight[slot] -= 1
                    if self.in_flight[slot] < 0:
                        raise ValueError(f"Event slot {slot} underflow: WAIT before SET")

    def verify_balanced(self) -> None:
        for slot in range(16):
            if self.set_counts[slot] != self.wait_counts[slot]:
                raise ValueError(
                    f"Event slot {slot} unbalanced at HALT: SET={self.set_counts[slot]} != WAIT={self.wait_counts[slot]}"
                )


@dataclass
class MachineProgram:
    subgraph_id: str
    insns: List[MachineInsn]

    def to_bytes(self) -> bytes:
        return b"".join(i.encode_u64().to_bytes(8, "little") for i in self.insns)

    def infer_req_cap_mask(self) -> int:
        """Infer required .npub capability mask (0x01 baseline, 0x21 with Phase 2A-2 vision/LUT ops)."""
        mask = CAP_INT8
        if any(insn.requires_cap_im2col() for insn in self.insns):
            mask |= CAP_IM2COL
        return mask

    def validate_phase2a2_active(self) -> None:
        """Validate every instruction belongs to the 24 Phase 2A-2 active ops and matches ISA SSOT."""
        for idx, insn in enumerate(self.insns):
            if not insn.is_phase2a2_active():
                raise ValueError(
                    f"MachineProgram({self.subgraph_id!r}) PC={idx}: instruction "
                    f"{insn.mnemonic!r} (class={insn.class_id:#x}, op={insn.opcode:#x}) "
                    f"is not in the 24 Phase 2A-2 active instructions"
                )
