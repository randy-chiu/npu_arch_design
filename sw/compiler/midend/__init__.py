"""3.2a Compiler Midend: Operator Fusion, Static INT8 Quantization, and GraphIR Interpreter."""
from .graph_fusion import fuse_graph
from .graph_interpreter import eval_graph_fp64, eval_graph_int8, shift_round_signed
from .quantizer import QuantConfig, derive_fixed_point_scale, quantize_graph

__all__ = [
    "fuse_graph",
    "QuantConfig",
    "derive_fixed_point_scale",
    "quantize_graph",
    "eval_graph_fp64",
    "eval_graph_int8",
    "shift_round_signed",
]
