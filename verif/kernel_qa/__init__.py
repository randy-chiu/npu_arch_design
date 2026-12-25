"""4.2 Kernel QA: Strictly independent pure-Python IEEE-754 FP64 + Fraction golden references.

Design-Doc: verif/docs/4.2_kernel_qa_lld.md
Sections: §1.2, §3.2, §3.4
Contracts: sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc
"""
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
