# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §1.0, §2.1, §5, §5.3.1, §6, §6.2.6
# Contracts: sw/compiler/ir/graph_ir.py
"""3.2a Compiler Midend: Operator Fusion, Static INT8/UINT8/FP16 Quantization, 256-entry LUT, and GraphIR Interpreter."""
from .graph_fusion import (
    DEFAULT_MACRO_REGISTRY,
    MACRO_PATTERN_REGISTRY,
    PPU_EPILOGUE_CAPABILITIES,
    PPU_FUSABLE_PRODUCERS,
    MacroFusionRegistry,
    PpuEpilogueCapability,
    fuse_graph,
    register_macro_pattern,
)
from .graph_interpreter import eval_graph_fp64, eval_graph_int8, eval_unary_lut_fp64, shift_round_signed
from .quantizer import LutDedupPool, QuantConfig, derive_fixed_point_scale, generate_lut_256, quantize_graph

__all__ = [
    "PpuEpilogueCapability",
    "PPU_EPILOGUE_CAPABILITIES",
    "PPU_FUSABLE_PRODUCERS",
    "MacroFusionRegistry",
    "DEFAULT_MACRO_REGISTRY",
    "MACRO_PATTERN_REGISTRY",
    "register_macro_pattern",
    "fuse_graph",
    "QuantConfig",
    "LutDedupPool",
    "derive_fixed_point_scale",
    "generate_lut_256",
    "quantize_graph",
    "eval_unary_lut_fp64",
    "eval_graph_fp64",
    "eval_graph_int8",
    "shift_round_signed",
]
