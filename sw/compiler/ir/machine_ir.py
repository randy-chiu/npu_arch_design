"""MachineIR & Event Conservation Contract (Pass 5-6 Output, Owned by 1.3 / Consumed by 3.2c).

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md, docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §4.4, §5.1, §5.2.3, §6.2.1, §6.3
Contracts: arch/configs/npu_isa_v1.jsonc
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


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
