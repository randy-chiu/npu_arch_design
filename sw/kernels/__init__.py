"""3.1 NPU Micro-Kernel Templates (Iter-1 P1) — strictly consumes frozen TileSpec."""
from .base import (
    KernelExtraConfig,
    KernelOp,
    KernelValidationError,
    MicroKernelTemplate,
    PostOpCsrParams,
    QuantCsrParams,
    pack_csr_mxu_shape,
    pack_csr_postop,
    pack_csr_ppu_attr,
    pack_csr_quant,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    pack_csr_vec_shape,
)
from .gemm_int8 import GemmInt8Kernel
from .registry import KERNEL_REGISTRY, emit_kernel, get_kernel, list_supported_kernels
from .vec_p1 import BiasAddInt8Kernel, ReluInt8Kernel, ResidualAddInt8Kernel

__all__ = [
    "KernelOp",
    "KernelValidationError",
    "QuantCsrParams",
    "PostOpCsrParams",
    "KernelExtraConfig",
    "MicroKernelTemplate",
    "GemmInt8Kernel",
    "BiasAddInt8Kernel",
    "ReluInt8Kernel",
    "ResidualAddInt8Kernel",
    "KERNEL_REGISTRY",
    "get_kernel",
    "emit_kernel",
    "list_supported_kernels",
    "pack_csr_quant",
    "pack_csr_postop",
    "pack_csr_tma_stride",
    "pack_csr_tma_shape",
    "pack_csr_tma_ld_attr",
    "pack_csr_tma_st_attr",
    "pack_csr_mxu_shape",
    "pack_csr_ppu_attr",
    "pack_csr_vec_shape",
]
