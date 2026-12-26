"""4.2 Kernel QA: Strictly independent pure-Python IEEE-754 FP64 + Fraction golden references.

Design-Doc: verif/docs/4.2_kernel_qa_lld.md
Sections: §1.2, §3.2, §3.4, 附录 A
Contracts: sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc
"""
from .fp64_golden import (
    build_lut256_table_fp64,
    cosine_similarity_fp64,
    float_to_fp16_bits_exact,
    fold_conv_bn_fp64,
    fp16_bits_to_fp32,
    int_to_fp32_rne,
    ref_bias_add_int8,
    ref_concat_nhwc_exact,
    ref_conv2d_bn_int8_fp64,
    ref_dwconv_int8_fp64,
    ref_gemm_int8_fp64,
    ref_gemm_real_fp64,
    ref_lut256_silu_fp64,
    ref_maxpool2d_exact,
    ref_ppu_uint8_fp16_oracle,
    ref_relu_int8,
    ref_residual_add_int8,
    ref_resize_q16_exact,
    ref_resize_step_q16_exact,
    ref_resnet18_option_a_pair,
    ref_vec_fma_exact,
)

__all__ = [
    "build_lut256_table_fp64",
    "cosine_similarity_fp64",
    "float_to_fp16_bits_exact",
    "fold_conv_bn_fp64",
    "fp16_bits_to_fp32",
    "int_to_fp32_rne",
    "ref_bias_add_int8",
    "ref_concat_nhwc_exact",
    "ref_conv2d_bn_int8_fp64",
    "ref_dwconv_int8_fp64",
    "ref_gemm_int8_fp64",
    "ref_gemm_real_fp64",
    "ref_lut256_silu_fp64",
    "ref_maxpool2d_exact",
    "ref_ppu_uint8_fp16_oracle",
    "ref_relu_int8",
    "ref_residual_add_int8",
    "ref_resize_q16_exact",
    "ref_resize_step_q16_exact",
    "ref_resnet18_option_a_pair",
    "ref_vec_fma_exact",
]
