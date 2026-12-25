"""3.2b/3.2c Compiler Backend: Cost Model, Tiler, Weight Packer, L1 Arena, Scheduler, CSR Opt, Codegen.

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §2.3, §3.1, §4
Contracts: sw/compiler/ir/schedule_ir.py, sw/compiler/ir/machine_ir.py, sw/compiler/ir/npub_format.py
"""
from .codegen import CompileArtifacts, assemble_ops, compile_onnx_to_npub, disassemble_u64
from .cost_model import TileCost, estimate_gemm_tile_cost, estimate_t_mxu
from .csr_optimizer import optimize_csrs
from .l1_allocator import L1ArenaAllocator, allocate_ddr_arena
from .loop_agu_lower import lower_to_schedule_ir
from .pipe_scheduler import GateReport, schedule_tiles, verify_static_gates
from .tiler import TilePlan, plan_tiling
from .weight_packer import PackedWeightLayout, pack_fractal_weight_int8, pack_weights_for_subgraph

__all__ = [
    "TileCost",
    "estimate_t_mxu",
    "estimate_gemm_tile_cost",
    "TilePlan",
    "plan_tiling",
    "PackedWeightLayout",
    "pack_fractal_weight_int8",
    "pack_weights_for_subgraph",
    "L1ArenaAllocator",
    "allocate_ddr_arena",
    "lower_to_schedule_ir",
    "optimize_csrs",
    "GateReport",
    "schedule_tiles",
    "verify_static_gates",
    "CompileArtifacts",
    "assemble_ops",
    "disassemble_u64",
    "compile_onnx_to_npub",
]
