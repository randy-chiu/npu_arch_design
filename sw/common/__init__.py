"""Shared low-level software primitives used across 3.1 kernels, 3.2b scheduler, and 1.4 CA model.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §5.3, §4.6.3
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc
"""
from .shape_key import (
    CANONICAL_OP_KINDS,
    canonical_op_kind,
    canonical_shape_key,
    compute_canonical_jsonc_sha256,
    load_canonical_jsonc,
    strip_jsonc_comments,
)

__all__ = [
    "CANONICAL_OP_KINDS",
    "canonical_op_kind",
    "canonical_shape_key",
    "strip_jsonc_comments",
    "load_canonical_jsonc",
    "compute_canonical_jsonc_sha256",
]
