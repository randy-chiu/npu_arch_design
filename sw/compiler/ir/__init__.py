"""Edge-AI NPU Compiler IR & Binary Format Contracts (Frozen G1 SSOT).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md, sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §1.4, §2.3, §3.2
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from .npu_isa_v1 import (
    CSU_CAP_BITS,
    CSU_IRQ_BITS,
    CsrId,
    CsuMmio,
    DType,
    ENUMS,
    INSTRUCTIONS,
    ISA_SHA256,
    ISA_VERSION,
    InsnClass,
    ONCHIP_ADDR_MAP,
    PipeId,
)
from .npu_sku_params import COMMON_PARAMS, DEFAULT_SKU, SKUS, SKU_SHA256
from .graph_ir import GraphIR, OpNode, QuantParam, Subgraph, TensorDesc
from .schedule_ir import AguSpec, BufferAlloc, L1Slice, LoopSpec, ScheduleIR, TileSpec
from .machine_ir import EventSlotBudget, MachineInsn, MachineProgram
from .npub_format import NPUB_HEADER_SIZE, NPUB_MAGIC, NpubHeader, pack_npub, unpack_npub

__all__ = [
    "InsnClass", "PipeId", "DType", "CsrId", "CsuMmio",
    "INSTRUCTIONS", "ONCHIP_ADDR_MAP", "CSU_IRQ_BITS", "CSU_CAP_BITS", "ENUMS",
    "ISA_VERSION", "ISA_SHA256", "COMMON_PARAMS", "DEFAULT_SKU", "SKUS", "SKU_SHA256",
    "TensorDesc", "QuantParam", "OpNode", "Subgraph", "GraphIR",
    "L1Slice", "TileSpec", "BufferAlloc", "LoopSpec", "AguSpec", "ScheduleIR",
    "MachineInsn", "EventSlotBudget", "MachineProgram",
    "NPUB_MAGIC", "NPUB_HEADER_SIZE", "NpubHeader", "pack_npub", "unpack_npub",
]
