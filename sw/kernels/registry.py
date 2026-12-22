"""Micro-kernel & OpFamily registry (3.1 -> 3.2b/3.2c single entrypoint).

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §1.2, §1.3, §2.4
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from sw.compiler.ir.schedule_ir import TileSpec

from .base import (
    TACTIC_POOL,
    KernelOp,
    KernelSegment,
    KernelValidationError,
    MicroKernelTemplate,
    OpFamily,
    TacticEnv,
    TacticProposal,
    register_tactic,
)
from .gemm_int8 import GemmInt8Kernel
from .tactic_cost_cache import TacticCostCache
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


def get_op_family(op_kind: str) -> OpFamily:
    """Return the 5-item white-box contract OpFamily registered for `op_kind`."""
    return get_kernel(op_kind)


def query_op_tactics(
    op_kind: str,
    env: TacticEnv,
    cost_cache: Optional[TacticCostCache] = None,
    *,
    filter_by_budget: bool = False,
) -> List[TacticProposal]:
    """Query Tier-1 + Tier-2 TacticPool proposals for `op_kind` under `env`."""
    return get_op_family(op_kind).query_tactics(
        env, cost_cache=cost_cache, filter_by_budget=filter_by_budget
    )


def emit_kernel(spec: TileSpec) -> List[KernelOp]:
    return get_kernel(spec.op_kind).emit(spec)


def emit_kernel_ops(spec: TileSpec) -> List[KernelOp]:
    """Emit symbolic KernelOp stream via OpFamily.emit_ops(spec)."""
    return get_op_family(spec.op_kind).emit_ops(spec)


def emit_kernel_segment(spec: TileSpec) -> KernelSegment:
    """Emit symbolic KernelSegment with explicit out-of-loop SyncAnchors."""
    return get_op_family(spec.op_kind).emit_segment(spec)


def list_supported_kernels() -> Tuple[str, ...]:
    return tuple(sorted(KERNEL_REGISTRY.keys()))


__all__ = [
    "KERNEL_REGISTRY",
    "TACTIC_POOL",
    "get_kernel",
    "get_op_family",
    "query_op_tactics",
    "register_tactic",
    "emit_kernel",
    "emit_kernel_ops",
    "emit_kernel_segment",
    "list_supported_kernels",
]
