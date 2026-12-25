"""Bit-Exact P1 Programmer's View (PV) Model for Edge-AI NPU ISA v1.0.

Design-Doc: verif/pv_model/p1_pv_model_lld.md, arch/specs/npu_isa_v1.md
Sections: §1.1, §1.2, §2.3, 附录 A
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc

Blind-test golden functional model derived strictly from frozen SSOTs.
"""
from .npu_pv_model import (
    CoreState,
    PVModel,
    PvConfig,
    PvFault,
    PvMemoryModel,
    PvRunResult,
    ShmMappedMemoryModel,
)

__all__ = [
    "CoreState",
    "PVModel",
    "PvConfig",
    "PvFault",
    "PvMemoryModel",
    "PvRunResult",
    "ShmMappedMemoryModel",
]
