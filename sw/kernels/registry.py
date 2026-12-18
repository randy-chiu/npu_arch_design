"""Micro-kernel template registry (3.1 -> 3.2c single entrypoint)."""
from __future__ import annotations

from typing import Dict, List, Tuple

from sw.compiler.ir.schedule_ir import TileSpec

from .base import KernelOp, KernelValidationError, MicroKernelTemplate
from .gemm_int8 import GemmInt8Kernel
from .vec_p1 import BiasAddInt8Kernel, ReluInt8Kernel, ResidualAddInt8Kernel

KERNEL_REGISTRY: Dict[str, MicroKernelTemplate] = {
    "gemm_int8": GemmInt8Kernel(),
    "bias_add_int8": BiasAddInt8Kernel(),
    "relu_int8": ReluInt8Kernel(),
    "residual_add_int8": ResidualAddInt8Kernel(),
}


def get_kernel(op_kind: str) -> MicroKernelTemplate:
    if op_kind not in KERNEL_REGISTRY:
        raise KernelValidationError(
            "E_KRN_UNSUPPORTED_OP",
            f"Unsupported kernel op_kind={op_kind!r}; supported={sorted(KERNEL_REGISTRY)}",
        )
    return KERNEL_REGISTRY[op_kind]


def emit_kernel(spec: TileSpec) -> List[KernelOp]:
    return get_kernel(spec.op_kind).emit(spec)


def list_supported_kernels() -> Tuple[str, ...]:
    return tuple(sorted(KERNEL_REGISTRY.keys()))
