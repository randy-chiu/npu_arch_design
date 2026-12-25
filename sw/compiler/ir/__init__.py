"""Edge-AI NPU Compiler IR & Binary Format Contracts (Frozen G1/SW-ECO-01..03 SSOT).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md, sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §2.3, §4.1, §4.2, §4.3, §4.4, §5.1, §6.2.2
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
from .schedule_ir import (
    AguSpec,
    BufferAlloc,
    L1Slice,
    LoopSpec,
    ScheduleIR,
    TensorBinding,
    TileSpec,
    is_valid_pp_xor,
)
from .op_contract import (
    ALL_EVENT_SLOTS,
    TACTIC_POOL,
    VALID_ROLE_DIRECTIONS,
    VALID_SYNC_ANCHOR_KINDS,
    VALID_SYNC_ANCHOR_PIPES,
    BufferDemand,
    CostCacheProtocol,
    FusionShardingSpec,
    KernelSegment,
    KernelValidationError,
    LayoutDtypeSpec,
    OpFamily,
    OpTrait,
    PipeCycleBreakdown,
    ResourceDemand,
    SyncAnchor,
    TacticBudget,
    TacticEnv,
    TacticGenerator,
    TacticPool,
    TacticProposal,
    TensorRoleSpec,
    TensorShapeSpec,
    make_resource_demand,
    register_tactic,
)
from .machine_ir import EventSlotBudget, MachineInsn, MachineProgram
from .npub_format import NPUB_HEADER_SIZE, NPUB_MAGIC, NpubHeader, pack_npub, unpack_npub

__all__ = [
    "InsnClass", "PipeId", "DType", "CsrId", "CsuMmio",
    "INSTRUCTIONS", "ONCHIP_ADDR_MAP", "CSU_IRQ_BITS", "CSU_CAP_BITS", "ENUMS",
    "ISA_VERSION", "ISA_SHA256", "COMMON_PARAMS", "DEFAULT_SKU", "SKUS", "SKU_SHA256",
    "TensorDesc", "QuantParam", "OpNode", "Subgraph", "GraphIR",
    "L1Slice", "TensorBinding", "TileSpec", "BufferAlloc", "LoopSpec", "AguSpec", "ScheduleIR",
    "is_valid_pp_xor",
    "ALL_EVENT_SLOTS",
    "KernelValidationError", "CostCacheProtocol", "TensorShapeSpec", "TacticBudget",
    "VALID_ROLE_DIRECTIONS", "TensorRoleSpec", "OpTrait", "LayoutDtypeSpec",
    "BufferDemand", "ResourceDemand", "TacticEnv", "PipeCycleBreakdown",
    "TacticProposal", "FusionShardingSpec", "VALID_SYNC_ANCHOR_KINDS", "VALID_SYNC_ANCHOR_PIPES", "SyncAnchor",
    "KernelSegment", "TacticGenerator", "TacticPool", "TACTIC_POOL", "OpFamily",
    "make_resource_demand", "register_tactic",
    "MachineInsn", "EventSlotBudget", "MachineProgram",
    "NPUB_MAGIC", "NPUB_HEADER_SIZE", "NpubHeader", "pack_npub", "unpack_npub",
]
