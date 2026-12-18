"""4.2 Kernel QA: Strictly independent pure-Python IEEE-754 FP64 + Fraction golden references."""
from .fp64_golden import (
    cosine_similarity_fp64,
    ref_bias_add_int8,
    ref_gemm_int8_fp64,
    ref_gemm_real_fp64,
    ref_relu_int8,
    ref_residual_add_int8,
)

__all__ = [
    "cosine_similarity_fp64",
    "ref_bias_add_int8",
    "ref_gemm_int8_fp64",
    "ref_gemm_real_fp64",
    "ref_relu_int8",
    "ref_residual_add_int8",
]
