"""Frozen 5-Item White-Box Operator Contract v2 (Owned by 1.3; Shared by 3.1 / 3.2b / 3.2c).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md, sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §2.3, §3.1, §3.2, §4.2, §4.3, §5.1
Contracts: sw/compiler/ir/schedule_ir.py, arch/configs/npu_sku_params.jsonc

Centralizes the cross-module operator contract types, generalized N-D dimension model,
bidirectional resource budget (`TacticBudget`), declarative tensor role specs (`TensorRoleSpec`),
explicit cross-segment sync anchors (`SyncAnchor` / `KernelSegment`), `TacticPool`, and `OpFamily`
abstract base class under `sw/compiler/ir/` (zero circular dependency on `sw/kernels/`).
Aligned with SW-ECO-01 (16-slot intra_event_count), SW-ECO-02 (cross-BG pong_bank_group),
and SW-ECO-03 (act_zp / relu_zp separation); see 3.2 Appendix A / C.
"""
from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from .npu_sku_params import COMMON_PARAMS
from .schedule_ir import L1Slice, TensorBinding, TileSpec

ALL_EVENT_SLOTS: Tuple[int, ...] = tuple(range(int(COMMON_PARAMS.get("EVENT_SLOTS", 16))))


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _pp_span(lines: int) -> int:
    return 2 * _next_pow2(lines)


class KernelValidationError(ValueError):
    """Typed validation error with stable machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


class CostCacheProtocol(Protocol):
    """Structural typing protocol for Level-2 CA-measured tactic cost caches."""

    def get(self, sku_name: str, op_kind: str, tactic_id: str, shape_key: str) -> Any:
        ...


# ── 1. Generalized N-D Shape Model & Bidirectional Resource Budget ──


@dataclass(frozen=True)
class TensorShapeSpec:
    """Generalized N-D tensor shape, dtype, layout, and optional per-axis halo specification."""

    name: str
    dims: Tuple[Tuple[str, int], ...]
    dtype: str = "INT8"
    layout: str = "ND"
    halo: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return len(self.dims)

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(size for _, size in self.dims)

    def dim_map(self) -> Dict[str, int]:
        return dict(self.dims)

    def axis_size(self, axis: str, default: int = 0) -> int:
        for axis_name, size in self.dims:
            if axis_name == axis:
                return size
        return default


@dataclass(frozen=True)
class TacticBudget:
    """Bidirectional remaining on-chip resource budget passed from 3.2b down to 3.1."""

    avail_l1_bg_lines: Tuple[int, int, int, int] = (2048, 2048, 2048, 2048)
    avail_acc_banks: int = 2
    avail_lut_bytes: int = 4096
    avail_agu_slots: int = 8
    avail_hw_loop_levels: int = 4
    avail_event_slots: Tuple[int, ...] = ALL_EVENT_SLOTS
    max_intra_events: int = int(COMMON_PARAMS.get("EVENT_SLOTS", 16))

    def __post_init__(self) -> None:
        if self.max_intra_events < 0:
            raise ValueError(
                f"TacticBudget.max_intra_events must be >= 0, got {self.max_intra_events}"
            )

    @property
    def avail_l1_total_lines(self) -> int:
        return sum(self.avail_l1_bg_lines)

    @classmethod
    def from_sku_params(
        cls,
        sku_params: Dict[str, Any],
        *,
        avail_acc_banks: int = 2,
        avail_lut_bytes: int = 4096,
        avail_agu_slots: int = 8,
        avail_hw_loop_levels: int = 4,
        avail_event_slots: Tuple[int, ...] = ALL_EVENT_SLOTS,
        max_intra_events: Optional[int] = None,
    ) -> "TacticBudget":
        l1_kb = int(sku_params.get("l1_kb", sku_params.get("L1_KB", 256)))
        line_bytes = int(COMMON_PARAMS.get("L1_LINE_BYTES", 32))
        num_bgs = int(COMMON_PARAMS["L1_BANK_GROUPS"])
        total_lines = (l1_kb * 1024) // line_bytes
        per_bg = total_lines // num_bgs
        eff_max_evts = (
            int(COMMON_PARAMS.get("EVENT_SLOTS", 16))
            if max_intra_events is None
            else int(max_intra_events)
        )
        return cls(
            avail_l1_bg_lines=(per_bg,) * num_bgs,
            avail_acc_banks=avail_acc_banks,
            avail_lut_bytes=avail_lut_bytes,
            avail_agu_slots=avail_agu_slots,
            avail_hw_loop_levels=avail_hw_loop_levels,
            avail_event_slots=avail_event_slots,
            max_intra_events=eff_max_evts,
        )


# ── 2. Declarative Tensor Roles & 5-Item White-Box Contract Dataclasses ──


VALID_ROLE_DIRECTIONS = frozenset({"in", "out", "scratch"})


@dataclass(frozen=True)
class TensorRoleSpec:
    """Declarative tensor role binding eliminating hardcoded `if trait.uses_acc` dispatch."""

    role: str
    direction: str  # "in" | "out" | "scratch"
    input_index: Optional[int] = None
    is_weight: bool = False
    optional: bool = False
    l1_bg: int = 0

    def __post_init__(self) -> None:
        if self.direction not in VALID_ROLE_DIRECTIONS:
            raise ValueError(
                f"TensorRoleSpec({self.role!r}) direction must be one of "
                f"{sorted(VALID_ROLE_DIRECTIONS)}, got {self.direction!r}"
            )


@dataclass(frozen=True)
class OpTrait:
    """Contract (1): Geometric axis dependencies, reduction mode, ACC usage, ranks & declarative roles."""

    op_kind: str
    axis_dependencies: Dict[str, str]
    splittable_axes: Tuple[str, ...]
    reduction_axes: Tuple[str, ...] = ()
    online_reduction_mode: str = "none"  # "none" | "1-pass" | "2-pass" | "1-pass-or-2-pass"
    uses_acc: bool = False
    supported_ranks: Tuple[int, ...] = (2,)
    cascadable_in: bool = True
    cascadable_out: bool = True
    role_specs: Tuple[TensorRoleSpec, ...] = ()
    cascadable_strip_axes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class LayoutDtypeSpec:
    """Contract (2): Tensor layouts, supported (act, wgt, out) dtypes & weight packing metadata."""

    input_layouts: Dict[str, str]
    output_layout: str
    supported_dtypes: Tuple[Tuple[str, str, str], ...]
    weight_pack_format: str = "NONE"
    has_weight_packer: bool = False


@dataclass(frozen=True)
class BufferDemand:
    """Per-tensor L1 line demand and recommended Bank Group (supports SW-ECO-02 cross-BG ping-pong)."""

    lines: int
    bank_group: int
    double_buffered: bool = False
    effective_lines: int = 0
    pong_bank_group: Optional[int] = None

    def __post_init__(self) -> None:
        if self.pong_bank_group is not None and not (0 <= self.pong_bank_group < 4):
            raise ValueError(
                f"BufferDemand.pong_bank_group must be None or in [0, 4), got {self.pong_bank_group}"
            )

    def bg_line_demands(self, num_bgs: int = 4) -> Tuple[Tuple[int, int], ...]:
        """Return per-BG (bg_idx, lines) contributions; splits Ping/Pong across two BGs when cross-BG."""
        ping_bg = self.bank_group % num_bgs
        if self.double_buffered and self.pong_bank_group is not None and (self.pong_bank_group % num_bgs) != ping_bg:
            pong_bg = self.pong_bank_group % num_bgs
            return ((ping_bg, self.lines), (pong_bg, self.lines))
        eff = (
            self.effective_lines
            if self.effective_lines > 0
            else (_pp_span(self.lines) if self.double_buffered else self.lines)
        )
        return ((ping_bg, eff),)


@dataclass(frozen=True)
class ResourceDemand:
    """Contract (3): Complete on-chip resource demand (L1 per role/BG, ACC, LUT, AGU, SRF, Events)."""

    l1_buffers: Dict[str, BufferDemand]
    l1_total_lines: int
    l1_bg_lines: Tuple[int, int, int, int]
    uses_acc: bool
    acc_banks: int
    acc_bytes: int
    lut_bytes: int
    agu_slots: int
    srf_regs: int
    event_slots: Tuple[int, ...] = ()
    hw_loop_levels: int = 0
    intra_event_count: int = 0
    used_events: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.intra_event_count < 0:
            raise ValueError(
                f"ResourceDemand.intra_event_count must be >= 0, got {self.intra_event_count}"
            )
        if not self.event_slots and self.used_events:
            object.__setattr__(self, "event_slots", tuple(self.used_events))
        elif not self.used_events and self.event_slots:
            object.__setattr__(self, "used_events", tuple(self.event_slots))
        if self.intra_event_count == 0 and (self.event_slots or self.used_events):
            inferred = max(len(set(self.event_slots)), len(set(self.used_events)))
            object.__setattr__(self, "intra_event_count", inferred)

    def budget_violations(
        self,
        budget: TacticBudget,
        pinned_roles: Sequence[str] = (),
    ) -> Tuple[str, ...]:
        """Return all violated budget constraints (empty tuple iff completely feasible).

        Roles listed in `pinned_roles` are already resident in L1 (accounted for in the
        remaining `budget.avail_l1_bg_lines`) and are excluded from per-BG and total L1
        checks to avoid double deduction.
        """
        violations: List[str] = []
        eff_bg_lines = list(self.l1_bg_lines)
        eff_total_lines = self.l1_total_lines
        if pinned_roles:
            pinned_set = set(pinned_roles)
            num_bgs = len(eff_bg_lines)
            for role, bd in self.l1_buffers.items():
                if role in pinned_set:
                    for bg_idx, used_lines in bd.bg_line_demands(num_bgs):
                        eff_bg_lines[bg_idx] = max(0, eff_bg_lines[bg_idx] - used_lines)
                        eff_total_lines = max(0, eff_total_lines - used_lines)

        for bg_idx, (used, avail) in enumerate(zip(eff_bg_lines, budget.avail_l1_bg_lines)):
            if used > avail:
                violations.append(f"l1_bg{bg_idx}: {used} > {avail} lines")
        if eff_total_lines > budget.avail_l1_total_lines:
            violations.append(
                f"l1_total: {eff_total_lines} > {budget.avail_l1_total_lines} lines"
            )
        needed_acc_banks = max(self.acc_banks, 1 if self.uses_acc else 0)
        if needed_acc_banks > budget.avail_acc_banks:
            violations.append(f"acc_banks: {needed_acc_banks} > {budget.avail_acc_banks}")
        if self.uses_acc:
            max_acc_bytes = budget.avail_acc_banks * int(COMMON_PARAMS["ACC_BANK_KB"]) * 1024
            if self.acc_bytes > max_acc_bytes:
                violations.append(f"acc_bytes: {self.acc_bytes} > {max_acc_bytes}")
        if self.lut_bytes > budget.avail_lut_bytes:
            violations.append(f"lut_bytes: {self.lut_bytes} > {budget.avail_lut_bytes}")
        if self.agu_slots > budget.avail_agu_slots:
            violations.append(f"agu_slots: {self.agu_slots} > {budget.avail_agu_slots}")
        if self.hw_loop_levels > budget.avail_hw_loop_levels:
            violations.append(
                f"hw_loop_levels: {self.hw_loop_levels} > {budget.avail_hw_loop_levels}"
            )
        # SW-ECO-01: check concurrent intra-kernel event count against full 16-slot capacity
        eff_intra = max(self.intra_event_count, len(set(self.event_slots)))
        if eff_intra > budget.max_intra_events:
            violations.append(
                f"intra_event_count: {eff_intra} > {budget.max_intra_events}"
            )
        # Backward-compat: preserve explicit restricted avail_event_slots checks for legacy callers
        if self.event_slots:
            avail_evts = set(budget.avail_event_slots)
            disallowed_evts = [slot for slot in self.event_slots if slot not in avail_evts]
            if disallowed_evts:
                violations.append(
                    f"event_slots: {disallowed_evts} not in available {budget.avail_event_slots}"
                )
        return tuple(violations)

    def fits_budget(
        self,
        budget: TacticBudget,
        pinned_roles: Sequence[str] = (),
    ) -> bool:
        """Return True iff L1 per-BG (excluding `pinned_roles`), ACC, LUT, AGU, HW loop & Events fit."""
        return len(self.budget_violations(budget, pinned_roles=pinned_roles)) == 0


@dataclass(frozen=True)
class TacticEnv:
    """Scheduling query environment passed from 3.2b to 3.1 query_tactics()."""

    sku_name: str
    sku_params: Dict[str, Any]
    m_total: int = 0
    k_total: int = 0
    n_total: int = 0
    act_dtype: str = "INT8"
    wgt_dtype: str = "INT8"
    out_dtype: str = "INT8"
    bias_en: bool = False
    res_add_en: bool = False
    per_channel: bool = False
    cascade_in_l1: bool = False
    cascade_out_l1: bool = False
    relu_zp: int = 0
    tensor_shapes: Dict[str, TensorShapeSpec] = field(default_factory=dict)
    op_attrs: Dict[str, Any] = field(default_factory=dict)
    budget: Optional[TacticBudget] = None
    external_tile_constraints: Dict[str, int] = field(default_factory=dict)
    pinned_inputs: Dict[str, L1Slice] = field(default_factory=dict)
    consumer_count_out: int = 1
    act_zp: int = 0

    def __post_init__(self) -> None:
        if not (-128 <= self.act_zp <= 255):
            raise ValueError(
                f"TacticEnv.act_zp must be in [-128, 255] for 8-bit pad_val, got {self.act_zp}"
            )
        if self.budget is None:
            object.__setattr__(self, "budget", TacticBudget.from_sku_params(self.sku_params))
        if self.tensor_shapes:
            axis_sizes: Dict[str, int] = {}
            all_2d_mkn = True
            for spec in self.tensor_shapes.values():
                if spec.rank > 2 or any(ax not in ("M", "K", "N") for ax, _ in spec.dims):
                    all_2d_mkn = False
                for axis_name, size in spec.dims:
                    axis_sizes.setdefault(axis_name, size)
            if all_2d_mkn:
                if self.m_total == 0 and "M" in axis_sizes:
                    object.__setattr__(self, "m_total", int(axis_sizes["M"]))
                if self.k_total == 0 and "K" in axis_sizes:
                    object.__setattr__(self, "k_total", int(axis_sizes["K"]))
                if self.n_total == 0 and "N" in axis_sizes:
                    object.__setattr__(self, "n_total", int(axis_sizes["N"]))

    @property
    def shape_key(self) -> str:
        if self.tensor_shapes and (self.m_total == 0 and self.k_total == 0 and self.n_total == 0):
            parts = []
            for role in sorted(self.tensor_shapes.keys()):
                spec = self.tensor_shapes[role]
                dims_str = "x".join(str(sz) for _, sz in spec.dims)
                parts.append(f"{role}:{dims_str}")
            return "|".join(parts)
        return f"{self.m_total}x{self.k_total}x{self.n_total}"


@dataclass(frozen=True)
class PipeCycleBreakdown:
    """5-pipe cycle breakdown from Level-1 hw_cost_primitives or Level-2 CA cache."""

    t_tma_ld: int
    t_mxu: int
    t_ppu: int
    t_vec: int
    t_tma_st: int
    total_cycles: int
    cost_source: str = "analytical"  # "analytical" | "ca_cache"


@dataclass(frozen=True)
class TacticProposal:
    """Contract (4) output: candidate tiling, loop order, L1 demand, TensorBindings & 5-pipe cost."""

    op_kind: str
    tactic_id: str
    tier: int  # 1 = Tier-1 Fallback, 2 = Tier-2 Specialized
    m_tile: int
    k_tile: int
    n_tile: int
    m_chunks: int
    k_chunks: int
    n_chunks: int
    loop_order: str
    inter_tile_pp: bool
    resources: ResourceDemand
    expected_bindings: Tuple[TensorBinding, ...]
    pipe_cycles: PipeCycleBreakdown
    ddr_read_bytes: int
    est_mfu: float
    notes: str = ""
    tile_axes: Dict[str, int] = field(default_factory=dict)
    chunk_axes: Dict[str, int] = field(default_factory=dict)
    strip_axis: Optional[str] = None
    strip_row_stride_lines: int = 0
    candidate_layouts: Dict[str, str] = field(default_factory=dict)
    supported_consumer_modes: Tuple[str, ...] = ("ddr", "single_l1", "strip_l1")

    def __post_init__(self) -> None:
        if not self.tile_axes and (self.m_tile > 0 or self.k_tile > 0 or self.n_tile > 0):
            object.__setattr__(
                self,
                "tile_axes",
                {"M": self.m_tile, "K": self.k_tile, "N": self.n_tile},
            )
        elif self.tile_axes:
            if self.m_tile == 0 and "M" in self.tile_axes:
                object.__setattr__(self, "m_tile", int(self.tile_axes["M"]))
            if self.k_tile == 0 and "K" in self.tile_axes:
                object.__setattr__(self, "k_tile", int(self.tile_axes["K"]))
            if self.n_tile == 0 and "N" in self.tile_axes:
                object.__setattr__(self, "n_tile", int(self.tile_axes["N"]))

        if not self.chunk_axes and (self.m_chunks > 0 or self.k_chunks > 0 or self.n_chunks > 0):
            object.__setattr__(
                self,
                "chunk_axes",
                {"M": self.m_chunks, "K": self.k_chunks, "N": self.n_chunks},
            )
        elif self.chunk_axes:
            if self.m_chunks == 0 and "M" in self.chunk_axes:
                object.__setattr__(self, "m_chunks", int(self.chunk_axes["M"]))
            if self.k_chunks == 0 and "K" in self.chunk_axes:
                object.__setattr__(self, "k_chunks", int(self.chunk_axes["K"]))
            if self.n_chunks == 0 and "N" in self.chunk_axes:
                object.__setattr__(self, "n_chunks", int(self.chunk_axes["N"]))


@dataclass(frozen=True)
class FusionShardingSpec:
    """Contract (5): PPU epilogue absorption capabilities and multi-core sharding modes."""

    ppu_fusable_epilogues: Tuple[str, ...]
    ppu_epilogue_order: Tuple[str, ...]
    supported_sharding_modes: Tuple[str, ...]
    requires_cross_core_reduce: bool = False


# ── 3. Explicit Cross-Segment Sync Anchors & KernelSegment (3.1 -> 3.2c) ──


VALID_SYNC_ANCHOR_KINDS = frozenset(
    {"l1_read_start", "l1_read_end", "l1_write_start", "l1_write_end"}
)
VALID_SYNC_ANCHOR_PIPES = frozenset(
    {"TMA_LD", "TMA_ST", "MXU", "PPU", "VEC", "CTRL"}
)


@dataclass(frozen=True)
class SyncAnchor:
    """Explicit L1 lifetime sync anchor emitted by 3.1 so 3.2c stitches events without guessing."""

    kind: str  # "l1_read_start" | "l1_read_end" | "l1_write_start" | "l1_write_end"
    pipe: str  # "TMA_LD" | "TMA_ST" | "MXU" | "PPU" | "VEC" | "CTRL"
    role: str
    op_index: int
    loop_depth: int = 0

    def validate(self) -> None:
        if self.kind not in VALID_SYNC_ANCHOR_KINDS:
            raise ValueError(
                f"SyncAnchor.kind must be one of {sorted(VALID_SYNC_ANCHOR_KINDS)}, got {self.kind!r}"
            )
        if self.pipe not in VALID_SYNC_ANCHOR_PIPES:
            raise ValueError(
                f"SyncAnchor.pipe must be one of {sorted(VALID_SYNC_ANCHOR_PIPES)}, got {self.pipe!r}"
            )
        if self.op_index < 0:
            raise ValueError(f"SyncAnchor.op_index must be >= 0, got {self.op_index}")
        if self.loop_depth < 0:
            raise ValueError(f"SyncAnchor.loop_depth must be >= 0, got {self.loop_depth}")


@dataclass(frozen=True)
class KernelSegment:
    """Symbolic instruction segment with explicit sync anchors and intra-kernel event demand."""

    ops: Tuple[Any, ...]
    anchors: Tuple[SyncAnchor, ...] = ()
    used_events: Tuple[int, ...] = ()
    intra_event_count: int = 0

    def __post_init__(self) -> None:
        if self.intra_event_count < 0:
            raise ValueError(
                f"KernelSegment.intra_event_count must be >= 0, got {self.intra_event_count}"
            )
        if self.intra_event_count == 0 and self.used_events:
            object.__setattr__(self, "intra_event_count", len(set(self.used_events)))

    def validate(self) -> None:
        n_ops = len(self.ops)
        if n_ops == 0 and self.anchors:
            raise ValueError("KernelSegment with empty ops cannot carry SyncAnchors")
        for anchor in self.anchors:
            anchor.validate()
            if not (0 <= anchor.op_index < n_ops):
                raise ValueError(
                    f"SyncAnchor({anchor.kind}, role={anchor.role!r}) op_index={anchor.op_index} "
                    f"out of valid instruction index range [0, {n_ops})"
                )
        max_evt = int(COMMON_PARAMS.get("EVENT_SLOTS", 16))
        if self.intra_event_count > max_evt:
            raise ValueError(
                f"KernelSegment intra_event_count={self.intra_event_count} exceeds hardware limit {max_evt}"
            )
        for ev in self.used_events:
            if not (0 <= ev < max_evt):
                raise ValueError(f"KernelSegment used event slot {ev} out of [0, {max_evt})")

    def anchors_for_role(
        self, role: str, kind: Optional[str] = None
    ) -> Tuple[SyncAnchor, ...]:
        return tuple(
            a for a in self.anchors if a.role == role and (kind is None or a.kind == kind)
        )


# ── 4. Normalized ResourceDemand Builder, Two-Tier TacticPool & OpFamily ABC ──


TacticGenerator = Callable[[TacticEnv, Optional[CostCacheProtocol]], List[TacticProposal]]


def make_resource_demand(
    l1_buffers: Dict[str, BufferDemand],
    *,
    uses_acc: bool,
    acc_banks: int,
    acc_bytes: int,
    lut_bytes: int = 0,
    agu_slots: int = 0,
    srf_regs: int = 0,
    event_slots: Tuple[int, ...] = (),
    hw_loop_levels: int = 0,
    intra_event_count: int = 0,
    used_events: Tuple[int, ...] = (),
) -> ResourceDemand:
    """Build a normalized ResourceDemand with per-BG totals, cross-BG ping-pong split, and event budget."""
    norm_bufs: Dict[str, BufferDemand] = {}
    bg_totals = [0, 0, 0, 0]
    for name, bd in l1_buffers.items():
        bg_contribs = bd.bg_line_demands(num_bgs=4)
        eff = sum(lines for _, lines in bg_contribs)
        norm_bufs[name] = BufferDemand(
            lines=bd.lines,
            bank_group=bd.bank_group,
            double_buffered=bd.double_buffered,
            effective_lines=eff,
            pong_bank_group=bd.pong_bank_group,
        )
        for bg_idx, lines in bg_contribs:
            bg_totals[bg_idx] += lines
    eff_event_slots = tuple(event_slots) if event_slots else tuple(used_events)
    eff_used_events = tuple(used_events) if used_events else eff_event_slots
    eff_intra = (
        intra_event_count
        if intra_event_count > 0
        else max(len(set(eff_event_slots)), len(set(eff_used_events)))
    )
    return ResourceDemand(
        l1_buffers=norm_bufs,
        l1_total_lines=sum(bg_totals),
        l1_bg_lines=(bg_totals[0], bg_totals[1], bg_totals[2], bg_totals[3]),
        uses_acc=uses_acc,
        acc_banks=acc_banks,
        acc_bytes=acc_bytes,
        lut_bytes=lut_bytes,
        agu_slots=agu_slots,
        srf_regs=srf_regs,
        event_slots=eff_event_slots,
        hw_loop_levels=hw_loop_levels,
        intra_event_count=eff_intra,
        used_events=eff_used_events,
    )


class TacticPool:
    """Two-tier strategy pool (Tier-1 fallback + Tier-2 zero-intrusion @register_tactic plugins)."""

    def __init__(self) -> None:
        self._entries: Dict[str, Dict[str, Tuple[int, TacticGenerator]]] = {}

    def register_fn(self, op_kind: str, tactic_id: str, fn: TacticGenerator, *, tier: int = 2) -> None:
        if tier not in (1, 2):
            raise ValueError(f"Tactic tier must be 1 or 2, got {tier}")
        self._entries.setdefault(op_kind, {})[tactic_id] = (tier, fn)

    def register(
        self, op_kind: str, tactic_id: str, *, tier: int = 2
    ) -> Callable[[TacticGenerator], TacticGenerator]:
        def _decorator(fn: TacticGenerator) -> TacticGenerator:
            self.register_fn(op_kind, tactic_id, fn, tier=tier)
            return fn

        return _decorator

    def unregister(self, op_kind: str, tactic_id: str) -> None:
        bucket = self._entries.get(op_kind)
        if bucket is not None:
            bucket.pop(tactic_id, None)

    def list_tactics(self, op_kind: str) -> Tuple[str, ...]:
        bucket = self._entries.get(op_kind, {})
        return tuple(sorted(bucket.keys()))

    def query(
        self,
        op_kind: str,
        env: TacticEnv,
        cost_cache: Optional[CostCacheProtocol] = None,
        *,
        filter_by_budget: bool = False,
    ) -> List[TacticProposal]:
        bucket = self._entries.get(op_kind, {})
        proposals: List[TacticProposal] = []
        pinned_roles = tuple(env.pinned_inputs.keys())
        # Deterministic evaluation order: Tier-1 first, then Tier-2 sorted by tactic_id
        for _tactic_id, (_tier, fn) in sorted(bucket.items(), key=lambda kv: (kv[1][0], kv[0])):
            for prop in fn(env, cost_cache):
                if (
                    filter_by_budget
                    and env.budget is not None
                    and not prop.resources.fits_budget(env.budget, pinned_roles=pinned_roles)
                ):
                    continue
                if cost_cache is not None and prop.pipe_cycles.cost_source != "ca_cache":
                    hit = cost_cache.get(env.sku_name, op_kind, prop.tactic_id, env.shape_key)
                    if hit is not None:
                        updated_pipe = replace(
                            prop.pipe_cycles,
                            total_cycles=hit.ca_cycles,
                            cost_source="ca_cache",
                        )
                        updated_mfu = hit.est_mfu if hit.est_mfu > 0.0 else prop.est_mfu
                        prop = replace(prop, pipe_cycles=updated_pipe, est_mfu=updated_mfu)
                proposals.append(prop)
        proposals.sort(
            key=lambda p: (
                p.pipe_cycles.total_cycles,
                p.ddr_read_bytes,
                -(p.m_tile * p.n_tile),
                -p.k_tile,
                0 if p.loop_order == "MN" else 1,
                p.tier,
                p.tactic_id,
            )
        )
        return proposals


TACTIC_POOL = TacticPool()


def register_tactic(
    op_kind: str, tactic_id: str, *, tier: int = 2
) -> Callable[[TacticGenerator], TacticGenerator]:
    """Zero-intrusion decorator for registering Tier-1/Tier-2 strategies into global TACTIC_POOL."""
    return TACTIC_POOL.register(op_kind, tactic_id, tier=tier)


class OpFamily(ABC):
    """5-Item White-Box Contract v2 interface exposed by every 3.1 operator family to 3.2b/3.2c."""

    op_kind: str

    @abstractmethod
    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        ...

    @abstractmethod
    def layout_dtype(self) -> LayoutDtypeSpec:
        ...

    def pack_weights(
        self,
        w_q: Sequence[int],
        *,
        k_total: int,
        n_total: int,
        k_tile: int,
        n_tile: int,
        k_chunks: int,
        n_chunks: int,
    ) -> bytes:
        raise KernelValidationError(
            "E_KRN_UNSUPPORTED_OP",
            f"OpFamily {self.op_kind!r} does not define a weight packing callback",
        )

    @abstractmethod
    def resources(
        self,
        m_tile: int,
        k_tile: int,
        n_tile: int,
        *,
        k_chunks: int = 1,
        bias_en: bool = False,
        res_add_en: bool = False,
        per_channel: bool = False,
        double_buf: bool = False,
        m_valid: Optional[int] = None,
        n_valid: Optional[int] = None,
        act_zp: int = 0,
        relu_zp: int = 0,
    ) -> ResourceDemand:
        ...

    def resources_for_axes(
        self,
        tile_axes: Dict[str, int],
        chunk_axes: Dict[str, int],
        env: TacticEnv,
    ) -> ResourceDemand:
        """Generalized N-D resource query; defaults to delegating to legacy 2D `resources()`."""
        m_tile = int(tile_axes.get("M", env.m_total))
        k_tile = int(tile_axes.get("K", env.k_total or 1))
        n_tile = int(tile_axes.get("N", env.n_total))
        k_chunks = int(chunk_axes.get("K", 1))
        kwargs: Dict[str, Any] = {
            "k_chunks": k_chunks,
            "bias_en": env.bias_en,
            "res_add_en": env.res_add_en,
            "per_channel": env.per_channel,
            "double_buf": (k_chunks >= 2),
            "relu_zp": env.relu_zp,
        }
        sig_params = inspect.signature(self.resources).parameters
        if "act_zp" in sig_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        ):
            kwargs["act_zp"] = env.act_zp
        return self.resources(m_tile, k_tile, n_tile, **kwargs)

    def bind_roles(
        self,
        node_inputs: Sequence[str],
        node_outputs: Sequence[str],
        node_attrs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """Bind GraphIR node input/output tensor names to semantic roles via `OpTrait.role_specs`."""
        attrs = node_attrs or {}
        trait = self.get_trait(attrs)
        mapping: Dict[str, str] = {}
        if trait.role_specs:
            for rs in trait.role_specs:
                if rs.direction == "scratch":
                    continue
                if rs.direction == "in":
                    if rs.input_index is not None:
                        if 0 <= rs.input_index < len(node_inputs) and node_inputs[rs.input_index]:
                            mapping[rs.role] = node_inputs[rs.input_index]
                        elif not rs.optional:
                            raise ValueError(
                                f"Missing required input role {rs.role!r} (index={rs.input_index}) "
                                f"for op_kind={self.op_kind!r}"
                            )
                    elif rs.role in attrs and attrs[rs.role]:
                        mapping[rs.role] = str(attrs[rs.role])
                    elif not rs.optional:
                        raise ValueError(
                            f"Missing required attribute-bound input role {rs.role!r} "
                            f"for op_kind={self.op_kind!r}"
                        )
                elif rs.direction == "out":
                    out_idx = rs.input_index if rs.input_index is not None else 0
                    if 0 <= out_idx < len(node_outputs) and node_outputs[out_idx]:
                        mapping[rs.role] = node_outputs[out_idx]
                    elif not rs.optional:
                        raise ValueError(
                            f"Missing required output role {rs.role!r} (index={out_idx}) "
                            f"for op_kind={self.op_kind!r}"
                        )
            return mapping

        # Backward-compatible fallback for legacy OpFamily implementations without role_specs
        if trait.uses_acc:
            if len(node_inputs) >= 1:
                mapping["a"] = node_inputs[0]
            if len(node_inputs) >= 2:
                mapping["b"] = node_inputs[1]
            if len(node_inputs) >= 3 and node_inputs[2]:
                mapping["bias"] = node_inputs[2]
            if len(node_inputs) >= 4 and node_inputs[3]:
                mapping["res"] = node_inputs[3]
        else:
            if len(node_inputs) >= 1:
                mapping["a"] = node_inputs[0]
            if len(node_inputs) >= 2 and node_inputs[1]:
                mapping["b"] = node_inputs[1]
        if len(node_outputs) >= 1:
            mapping["out"] = node_outputs[0]
        return mapping

    def query_tactics(
        self,
        env: TacticEnv,
        cost_cache: Optional[CostCacheProtocol] = None,
        *,
        filter_by_budget: bool = False,
    ) -> List[TacticProposal]:
        return TACTIC_POOL.query(
            self.op_kind,
            env,
            cost_cache=cost_cache,
            filter_by_budget=filter_by_budget,
        )

    @abstractmethod
    def fusion_sharding(self) -> FusionShardingSpec:
        ...

    @abstractmethod
    def emit_ops(self, spec: TileSpec) -> List[Any]:
        ...

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        """Emit a `KernelSegment` wrapping symbolic ops; override to attach explicit SyncAnchors."""
        return KernelSegment(ops=tuple(self.emit_ops(spec)))
