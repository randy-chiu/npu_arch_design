"""Micro-kernel OpFamily registry & TacticRegistry isolated plugin loader with atomic rollback.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §4.1, §4.3, §5.2, §5.5
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/common/shape_key.py

Provides:
- All 10 standard OpFamily registrations (4 P1 + 6 Phase 2A-2 Vision CNN) with canonical
  short-alias normalization via `canonical_op_kind()`.
- `TacticRegistry` (`TACTIC_REGISTRY`) wrapping `TACTIC_POOL` with:
  1. Source tagging (`"builtin"` vs `"external:<abspath>"`) and strict duplicate rejection
     raising `TacticPluginError("E_TACTIC_CONFLICT", ...)` (subclass of `ValueError`).
  2. `isolated_session()` snapshot isolation guaranteeing zero pollution of built-in pool on exit.
  3. `sess.load_module(py_path)` per-file sub-snapshot atomic rollback on import/runtime failure
     and `E_TACTIC_EMPTY_MODULE` diagnostic when a loaded module registers 0 tactics.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from sw.common.shape_key import canonical_op_kind
from sw.compiler.ir.schedule_ir import TileSpec

from .base import (
    TACTIC_POOL,
    KernelOp,
    KernelSegment,
    KernelValidationError,
    MicroKernelTemplate,
    OpFamily,
    TacticEnv,
    TacticGenerator,
    TacticPool,
    TacticProposal,
)
from .concat_int8 import ConcatInt8Kernel
from .conv2d_int8 import Conv2dInt8Kernel
from .dwconv_int8 import DwConvInt8Kernel
from .gemm_int8 import GemmInt8Kernel
from .maxpool2d_int8 import MaxPool2dInt8Kernel
from .resize_int8 import ResizeInt8Kernel
from .silu_lut_int8 import SiluLutInt8Kernel
from .tactic_cost_cache import TacticCostCache
from .vec_p1 import BiasAddInt8Kernel, ReluInt8Kernel, ResidualAddInt8Kernel


class TacticPluginError(ValueError):
    """Deterministic plugin registration / isolation error (inherits ValueError)."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class TacticEntry:
    """Metadata record for every built-in or external registered tactic."""

    op_kind: str
    tactic_id: str
    tier: int
    fn: TacticGenerator
    source: str = "builtin"  # "builtin" | "external:<abspath>"


@dataclass(frozen=True)
class TacticLoadResult:
    """Structured result returned by `IsolatedTacticSession.load_module(py_path)`."""

    module_path: str
    entries: Tuple[TacticEntry, ...]
    warnings: Tuple[str, ...] = ()


class IsolatedTacticSession:
    """Context manager isolating external tactic plugins from the global built-in TacticRegistry."""

    def __init__(self, registry: "TacticRegistry") -> None:
        self._registry = registry
        self._entry_snapshot: Optional[Tuple[Dict[str, Dict[str, TacticEntry]], Dict[str, Dict[str, Tuple[int, TacticGenerator]]]]] = None
        self.loaded_entries: List[TacticEntry] = []
        self.warnings: List[str] = []

    def __enter__(self) -> "IsolatedTacticSession":
        self._entry_snapshot = self._registry._take_snapshot()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self._entry_snapshot is not None:
            self._registry._restore_snapshot(self._entry_snapshot)
            self._entry_snapshot = None
        return False

    def load_module(self, py_path: Union[str, Path]) -> TacticLoadResult:
        """Load an external `.py` tactic plugin with per-file sub-snapshot atomic rollback."""
        if self._entry_snapshot is None:
            raise TacticPluginError(
                "E_TACTIC_INVALID",
                "load_module() must be called inside an active `with TACTIC_REGISTRY.isolated_session() as sess:` block",
            )
        p = Path(py_path)
        if not p.exists() or not p.is_file():
            raise TacticPluginError(
                "E_TACTIC_LOAD_FAILED",
                f"External tactic module does not exist: {p}",
            )
        abs_path = str(p.resolve())
        path_hash = hashlib.sha256(abs_path.encode("utf-8")).hexdigest()[:12]
        mod_name = f"_ext_tactic_{path_hash}"

        sub_snapshot = self._registry._take_snapshot()
        added = self._registry._exec_external_module(abs_path, mod_name, sub_snapshot)

        mod_warnings: List[str] = []
        if not added:
            warn_msg = (
                f"[E_TACTIC_EMPTY_MODULE] External tactic module {abs_path!r} imported cleanly "
                f"but registered 0 tactics via @register_tactic"
            )
            mod_warnings.append(warn_msg)
            self.warnings.append(warn_msg)
        else:
            self.loaded_entries.extend(added)

        return TacticLoadResult(
            module_path=abs_path,
            entries=tuple(added),
            warnings=tuple(mod_warnings),
        )


class TacticRegistry:
    """Managed tactic registry wrapping global TACTIC_POOL with source tags, conflict guard & rollback."""

    def __init__(self, pool: TacticPool) -> None:
        self._pool = pool
        self._entries: Dict[str, Dict[str, TacticEntry]] = {}
        self._active_source: Optional[str] = None
        self._active_added: Optional[List[TacticEntry]] = None
        self._orig_pool_register_fn = pool.register_fn
        self._orig_pool_unregister = pool.unregister

        # Mirror all already-registered built-in tactics from TACTIC_POOL with source="builtin"
        for op_kind, bucket in pool._entries.items():
            canon = canonical_op_kind(op_kind)
            dest = self._entries.setdefault(canon, {})
            for tactic_id, (tier, fn) in bucket.items():
                dest[tactic_id] = TacticEntry(
                    op_kind=canon,
                    tactic_id=tactic_id,
                    tier=tier,
                    fn=fn,
                    source="builtin",
                )

        # Bind TACTIC_POOL.register_fn & unregister through TacticRegistry so every import path
        # (sw.kernels.register_tactic, sw.kernels.base.register_tactic, op_contract.register_tactic)
        # enforces conflict checks, source tagging, and session rollback uniformly.
        pool.register_fn = self._pool_register_bridge  # type: ignore[method-assign]
        pool.unregister = self._pool_unregister_bridge  # type: ignore[method-assign]

    def _pool_register_bridge(
        self,
        op_kind: str,
        tactic_id: str,
        fn: TacticGenerator,
        *,
        tier: int = 2,
    ) -> None:
        self.register_fn(op_kind, tactic_id, fn, tier=tier)

    def _pool_unregister_bridge(self, op_kind: str, tactic_id: str) -> None:
        self.unregister(op_kind, tactic_id)

    def _take_snapshot(
        self,
    ) -> Tuple[Dict[str, Dict[str, TacticEntry]], Dict[str, Dict[str, Tuple[int, TacticGenerator]]]]:
        entries_copy = {op: dict(bucket) for op, bucket in self._entries.items()}
        pool_copy = {op: dict(bucket) for op, bucket in self._pool._entries.items()}
        return (entries_copy, pool_copy)

    def _restore_snapshot(
        self,
        snapshot: Tuple[Dict[str, Dict[str, TacticEntry]], Dict[str, Dict[str, Tuple[int, TacticGenerator]]]],
    ) -> None:
        entries_copy, pool_copy = snapshot
        self._entries.clear()
        for op, bucket in entries_copy.items():
            self._entries[op] = dict(bucket)
        self._pool._entries.clear()
        for op, bucket in pool_copy.items():
            self._pool._entries[op] = dict(bucket)

    def _exec_external_module(
        self,
        abs_path: str,
        mod_name: str,
        sub_snapshot: Tuple[Dict[str, Dict[str, TacticEntry]], Dict[str, Dict[str, Tuple[int, TacticGenerator]]]],
    ) -> List[TacticEntry]:
        prev_source = self._active_source
        prev_added = self._active_added
        captured: List[TacticEntry] = []
        self._active_source = f"external:{abs_path}"
        self._active_added = captured
        try:
            spec = importlib.util.spec_from_file_location(mod_name, abs_path)
            if spec is None or spec.loader is None:
                raise TacticPluginError(
                    "E_TACTIC_LOAD_FAILED",
                    f"Cannot create module spec for external tactic file {abs_path!r}",
                )
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
            return list(captured)
        except TacticPluginError:
            self._restore_snapshot(sub_snapshot)
            raise
        except Exception as exc:
            self._restore_snapshot(sub_snapshot)
            raise TacticPluginError(
                "E_TACTIC_LOAD_FAILED",
                f"Failed loading external tactic module {abs_path!r} ({type(exc).__name__}: {exc}); rolled back cleanly",
            ) from exc
        finally:
            sys.modules.pop(mod_name, None)
            self._active_source = prev_source
            self._active_added = prev_added

    @staticmethod
    def _is_builtin_dual_import(
        existing: TacticEntry,
        fn: TacticGenerator,
        tier: int,
        eff_source: str,
    ) -> bool:
        """Allow idempotent re-import ONLY when Python loads the exact same built-in kernel file under
        a second module alias (e.g. `sw.kernels.concat_int8` vs `kernels.concat_int8` under pytest).

        Never permits external plugins, different functions/lines/tiers, or duplicate calls from the
        same module to silently overwrite.
        """
        if eff_source != "builtin" or existing.source != "builtin":
            return False
        if existing.tier != tier or existing.fn is fn:
            return False
        old_code = getattr(existing.fn, "__code__", None)
        new_code = getattr(fn, "__code__", None)
        if old_code is None or new_code is None:
            return False
        old_mod = getattr(existing.fn, "__module__", None)
        new_mod = getattr(fn, "__module__", None)
        if not old_mod or not new_mod or old_mod == new_mod:
            return False
        if old_code.co_firstlineno != new_code.co_firstlineno:
            return False
        if getattr(existing.fn, "__qualname__", None) != getattr(fn, "__qualname__", None):
            return False
        try:
            old_path = Path(old_code.co_filename).resolve()
            new_path = Path(new_code.co_filename).resolve()
            builtin_dir = Path(__file__).resolve().parent
        except OSError:
            return False
        return old_path == new_path and builtin_dir in old_path.parents

    def register_fn(
        self,
        op_kind: str,
        tactic_id: str,
        fn: TacticGenerator,
        *,
        tier: int = 2,
        source: Optional[str] = None,
    ) -> TacticEntry:
        """Register a tactic with strict duplicate-conflict rejection (never silently overwrites)."""
        if tier not in (1, 2):
            raise TacticPluginError("E_TACTIC_INVALID", f"Tactic tier must be 1 or 2, got {tier!r}")
        if not isinstance(tactic_id, str) or not tactic_id.strip():
            raise TacticPluginError("E_TACTIC_INVALID", f"tactic_id must be non-empty str, got {tactic_id!r}")
        if not callable(fn):
            raise TacticPluginError("E_TACTIC_INVALID", f"Tactic generator for {tactic_id!r} must be callable")
        canon = canonical_op_kind(op_kind)
        eff_source = source if source is not None else (self._active_source or "builtin")
        bucket = self._entries.setdefault(canon, {})
        if tactic_id in bucket:
            if self._is_builtin_dual_import(bucket[tactic_id], fn, tier, eff_source):
                return bucket[tactic_id]
            existing_src = bucket[tactic_id].source
            raise TacticPluginError(
                "E_TACTIC_CONFLICT",
                f"Tactic ({canon!r}, {tactic_id!r}) already registered (existing source={existing_src!r}); "
                f"silent overwrite is forbidden",
            )
        if tactic_id in self._pool._entries.get(canon, {}):
            raise TacticPluginError(
                "E_TACTIC_CONFLICT",
                f"Tactic ({canon!r}, {tactic_id!r}) already registered (existing source='builtin'); "
                f"silent overwrite is forbidden",
            )
        entry = TacticEntry(
            op_kind=canon,
            tactic_id=tactic_id,
            tier=tier,
            fn=fn,
            source=eff_source,
        )
        bucket[tactic_id] = entry
        self._pool._entries.setdefault(canon, {})[tactic_id] = (tier, fn)
        if self._active_added is not None:
            self._active_added.append(entry)
        return entry

    def register(
        self,
        op_kind: str,
        tactic_id: str,
        *,
        tier: int = 2,
        source: Optional[str] = None,
    ) -> Callable[[TacticGenerator], TacticGenerator]:
        def _decorator(fn: TacticGenerator) -> TacticGenerator:
            self.register_fn(op_kind, tactic_id, fn, tier=tier, source=source)
            return fn

        return _decorator

    def unregister(self, op_kind: str, tactic_id: str) -> None:
        canon = canonical_op_kind(op_kind)
        bucket = self._entries.get(canon)
        if bucket is not None:
            bucket.pop(tactic_id, None)
        pool_bucket = self._pool._entries.get(canon)
        if pool_bucket is not None:
            pool_bucket.pop(tactic_id, None)

    def get_entry(self, op_kind: str, tactic_id: str) -> Optional[TacticEntry]:
        canon = canonical_op_kind(op_kind)
        return self._entries.get(canon, {}).get(tactic_id)

    def list_tactics(self, op_kind: str) -> Tuple[str, ...]:
        canon = canonical_op_kind(op_kind)
        return tuple(sorted(self._entries.get(canon, {}).keys()))

    def list_entries(self, op_kind: Optional[str] = None) -> Tuple[TacticEntry, ...]:
        if op_kind is not None:
            canon = canonical_op_kind(op_kind)
            bucket = self._entries.get(canon, {})
            return tuple(bucket[k] for k in sorted(bucket.keys()))
        out: List[TacticEntry] = []
        for op in sorted(self._entries.keys()):
            for tid in sorted(self._entries[op].keys()):
                out.append(self._entries[op][tid])
        return tuple(out)

    def isolated_session(self) -> IsolatedTacticSession:
        """Create an isolated plugin loading session that restores the registry unconditionally on exit."""
        return IsolatedTacticSession(self)


_EXISTING_MANAGED_REGISTRY = getattr(TACTIC_POOL, "_managed_registry", None)
if _EXISTING_MANAGED_REGISTRY is not None:
    TACTIC_REGISTRY = _EXISTING_MANAGED_REGISTRY
    TacticPluginError = getattr(_EXISTING_MANAGED_REGISTRY, "_error_cls", TacticPluginError)  # type: ignore[misc]
    TacticEntry = getattr(_EXISTING_MANAGED_REGISTRY, "_entry_cls", TacticEntry)  # type: ignore[misc]
    TacticLoadResult = getattr(_EXISTING_MANAGED_REGISTRY, "_load_result_cls", TacticLoadResult)  # type: ignore[misc]
    IsolatedTacticSession = getattr(_EXISTING_MANAGED_REGISTRY, "_session_cls", IsolatedTacticSession)  # type: ignore[misc]
else:
    TACTIC_REGISTRY = TacticRegistry(TACTIC_POOL)
    setattr(TACTIC_REGISTRY, "_error_cls", TacticPluginError)
    setattr(TACTIC_REGISTRY, "_entry_cls", TacticEntry)
    setattr(TACTIC_REGISTRY, "_load_result_cls", TacticLoadResult)
    setattr(TACTIC_REGISTRY, "_session_cls", IsolatedTacticSession)
    setattr(TACTIC_POOL, "_managed_registry", TACTIC_REGISTRY)


def register_tactic(
    op_kind: str,
    tactic_id: str,
    *,
    tier: int = 2,
) -> Callable[[TacticGenerator], TacticGenerator]:
    """Zero-intrusion decorator registering Tier-1/Tier-2 strategies via TACTIC_REGISTRY."""
    return TACTIC_REGISTRY.register(op_kind, tactic_id, tier=tier)


# ── 10 Standard OpFamily Registrations (4 P1 + 6 Phase 2A-2 Vision CNN) ──

KERNEL_REGISTRY: Dict[str, MicroKernelTemplate] = {
    "gemm_int8": GemmInt8Kernel(),
    "bias_add_int8": BiasAddInt8Kernel(),
    "relu_int8": ReluInt8Kernel(),
    "residual_add_int8": ResidualAddInt8Kernel(),
    "conv2d_int8": Conv2dInt8Kernel(),
    "dwconv_int8": DwConvInt8Kernel(),
    "maxpool2d_int8": MaxPool2dInt8Kernel(),
    "resize_int8": ResizeInt8Kernel(),
    "silu_lut_int8": SiluLutInt8Kernel(),
    "concat_int8": ConcatInt8Kernel(),
}


def get_kernel(op_kind: str) -> MicroKernelTemplate:
    try:
        canon = canonical_op_kind(op_kind)
    except ValueError as exc:
        raise KernelValidationError("E_KRN_UNSUPPORTED_OP", str(exc)) from exc
    if canon not in KERNEL_REGISTRY:
        raise KernelValidationError(
            "E_KRN_UNSUPPORTED_OP",
            f"Unsupported kernel op_kind={op_kind!r} (canonical={canon!r}); supported={sorted(KERNEL_REGISTRY)}",
        )
    return KERNEL_REGISTRY[canon]


def get_op_family(op_kind: str) -> OpFamily:
    """Return the 5-item white-box contract OpFamily registered for `op_kind` (supports short aliases)."""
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
    "TACTIC_REGISTRY",
    "TacticEntry",
    "TacticLoadResult",
    "TacticPluginError",
    "IsolatedTacticSession",
    "TacticRegistry",
    "get_kernel",
    "get_op_family",
    "query_op_tactics",
    "register_tactic",
    "emit_kernel",
    "emit_kernel_ops",
    "emit_kernel_segment",
    "list_supported_kernels",
]
