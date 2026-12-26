"""3.2b L1 256 KB Block-Partitioned Bank-Group Arena, LUT_SRAM 8-Bank Allocator & DDR EXT_BASE[1/5] Allocator.

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §4.2.4, §6.2, §6.2.5, §6.3
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sw.compiler.ir.graph_ir import Subgraph, TensorDesc
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.op_contract import ALL_EVENT_SLOTS, ResourceDemand, TacticBudget
from sw.compiler.ir.schedule_ir import (
    LUT_BANK_ACTIVE_LINES,
    LUT_BANK_STRIDE_LINES,
    LUT_NUM_BANKS,
    LUT_SRAM_BASE,
    LUT_SRAM_END,
    RESIZE_OP_KINDS,
    BufferAlloc,
    L1Slice,
    LutSyncEdge,
    is_valid_pp_xor,
    lut_bank_base_line,
    pack_ext_base5_outputs,
)
from sw.compiler.isa_spec import CompilerError

from .cost_model import L1_LINE_BYTES, next_pow2
from .tiler import TilePlan

LUT_SFU_BASE_FUNC_ID = 8

_DTYPE_BYTES_MAP: Dict[str, int] = {
    "INT8": 1,
    "UINT8": 1,
    "FP8_E4M3": 1,
    "FP8_E5M2": 1,
    "INT16": 2,
    "Q15": 2,
    "FP16": 2,
    "BF16": 2,
    "INT32": 4,
    "FP32": 4,
}


def _dtype_bytes(dtype: str) -> int:
    return _DTYPE_BYTES_MAP.get(str(dtype).strip().upper(), 1)


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def validate_lut_sram_bank(bank_id: int, active_lines: int = LUT_BANK_ACTIVE_LINES) -> int:
    """Validate `bank_id in [0..7]` and span `[base, base + active_lines) ⊆ [0xE000, 0xE080)` (§6.2.5 / §7.2.3)."""
    base = lut_bank_base_line(bank_id)
    if isinstance(active_lines, bool) or not isinstance(active_lines, int) or active_lines <= 0:
        raise ValueError(f"LUT_SRAM active_lines must be positive int (not bool), got {active_lines!r}")
    if active_lines > LUT_BANK_STRIDE_LINES:
        raise ValueError(
            f"LUT_SRAM bank {bank_id} active_lines={active_lines} exceeds bank stride {LUT_BANK_STRIDE_LINES}"
        )
    if base < LUT_SRAM_BASE or (base + active_lines) > (LUT_SRAM_END + 1):
        raise ValueError(
            f"LUT_SRAM bank {bank_id} span [{base:#x}, {base + active_lines:#x}) "
            f"exceeds [{LUT_SRAM_BASE:#x}, {LUT_SRAM_END + 1:#x})"
        )
    return base


def validate_resize_non_overlap(
    src_slice: L1Slice,
    dst_slice: L1Slice,
    l1_max_lines: int,
    *,
    align_corners: int = 0,
    coord_mode: str = "asymmetric",
    scale_h: float = 1.0,
    scale_w: float = 1.0,
) -> None:
    """Hard check TMA_RESIZE L1 src/dst pairwise non-overlap, bounds, scale > 0 & mode exclusion (§6.2.5 (2))."""
    if isinstance(scale_h, bool) or not isinstance(scale_h, (int, float)) or not math.isfinite(float(scale_h)) or float(scale_h) <= 0.0:
        raise ValueError(f"TMA_RESIZE requires finite scale_h > 0, got {scale_h!r}")
    if isinstance(scale_w, bool) or not isinstance(scale_w, (int, float)) or not math.isfinite(float(scale_w)) or float(scale_w) <= 0.0:
        raise ValueError(f"TMA_RESIZE requires finite scale_w > 0, got {scale_w!r}")
    cm_norm = coord_mode.strip().lower() if isinstance(coord_mode, str) else coord_mode
    if int(bool(align_corners)) == 1 and cm_norm in (1, "half_pixel"):
        raise ValueError("TMA_RESIZE forbids align_corners=1 combined with coord_mode='half_pixel'")

    src_ranges = src_slice.ranges()
    dst_ranges = dst_slice.ranges()
    for s_lo, s_hi in src_ranges:
        if s_lo < 0 or s_hi > l1_max_lines:
            raise ValueError(f"TMA_RESIZE l1_src [{s_lo:#x}, {s_hi:#x}) exceeds L1 capacity {l1_max_lines}")
    for d_lo, d_hi in dst_ranges:
        if d_lo < 0 or d_hi > l1_max_lines:
            raise ValueError(f"TMA_RESIZE l1_dst [{d_lo:#x}, {d_hi:#x}) exceeds L1 capacity {l1_max_lines}")
    for s_lo, s_hi in src_ranges:
        for d_lo, d_hi in dst_ranges:
            if s_lo < d_hi and d_lo < s_hi:
                raise ValueError(
                    f"TMA_RESIZE forbids overlapping l1_src [{s_lo:#x}, {s_hi:#x}) and "
                    f"l1_dst [{d_lo:#x}, {d_hi:#x})"
                )


@dataclass(frozen=True)
class LutAllocation:
    """Result of one offline 8-Bank LUT_SRAM allocation decision (§6.2.5 (3))."""

    lut_const_id: str
    lut_bank_id: int
    base_line: int
    sfu_func_id: int
    lut_already_loaded: bool
    lut_sync_edges: Tuple[LutSyncEdge, ...]
    evicted_const_id: Optional[str] = None


class LutSramBankAllocator:
    """Offline 8-Bank LUT_SRAM (0xE000..0xE07F) resident allocator & deterministic eviction scheduler (§6.2.5 (3)).

    Eviction key when all 8 banks are full (minimized deterministically):
      1. Farthest next use (`-next_use_dist`; no future use = farthest)
      2. Lowest remaining access frequency (`rem_freq`)
      3. Least recently used (`last_used_step`, LRU)
      4. Smallest Bank ID (`b in 0..7`)
    """

    def __init__(self, future_lut_sequence: Sequence[str] = ()) -> None:
        self._future_uses: Dict[str, List[int]] = {}
        for step_idx, cid in enumerate(future_lut_sequence):
            if isinstance(cid, str) and cid.strip():
                self._future_uses.setdefault(cid, []).append(step_idx)
        self._bank_const_id: List[Optional[str]] = [None] * LUT_NUM_BANKS
        self._bank_last_used_step: List[int] = [-1] * LUT_NUM_BANKS
        self._bank_last_vec_tile_idx: List[int] = [-1] * LUT_NUM_BANKS

    @property
    def bank_state(self) -> Tuple[Optional[str], ...]:
        return tuple(self._bank_const_id)

    @property
    def resident_const_ids(self) -> Tuple[str, ...]:
        return tuple(cid for cid in self._bank_const_id if cid is not None)

    def find_resident_bank(self, lut_const_id: str) -> Optional[int]:
        for b, cid in enumerate(self._bank_const_id):
            if cid == lut_const_id:
                return b
        return None

    def allocate(
        self,
        lut_const_id: str,
        *,
        step: int,
        tile_idx: int,
    ) -> LutAllocation:
        if not isinstance(lut_const_id, str) or not lut_const_id.strip():
            raise ValueError(f"lut_const_id must be a non-empty str, got {lut_const_id!r}")

        # 1. Resident hit -> zero TMA_LOAD_2D reload, zero sync bubbles
        hit_b = self.find_resident_bank(lut_const_id)
        if hit_b is not None:
            base = validate_lut_sram_bank(hit_b)
            self._bank_last_used_step[hit_b] = step
            self._bank_last_vec_tile_idx[hit_b] = tile_idx
            return LutAllocation(
                lut_const_id=lut_const_id,
                lut_bank_id=hit_b,
                base_line=base,
                sfu_func_id=LUT_SFU_BASE_FUNC_ID + hit_b,
                lut_already_loaded=True,
                lut_sync_edges=(),
                evicted_const_id=None,
            )

        # 2. Free bank available -> smallest bank id, emit RAW_LUT (TMA_LD -> VEC)
        for b in range(LUT_NUM_BANKS):
            if self._bank_const_id[b] is None:
                base = validate_lut_sram_bank(b)
                self._bank_const_id[b] = lut_const_id
                self._bank_last_used_step[b] = step
                self._bank_last_vec_tile_idx[b] = tile_idx
                raw_edge = LutSyncEdge(
                    kind="RAW_LUT",
                    lut_bank_id=b,
                    lut_const_id=lut_const_id,
                    src_pipe="TMA_LD",
                    dst_pipe="VEC",
                    producer_tile_idx=tile_idx,
                    consumer_tile_idx=tile_idx,
                )
                raw_edge.validate()
                return LutAllocation(
                    lut_const_id=lut_const_id,
                    lut_bank_id=b,
                    base_line=base,
                    sfu_func_id=LUT_SFU_BASE_FUNC_ID + b,
                    lut_already_loaded=False,
                    lut_sync_edges=(raw_edge,),
                    evicted_const_id=None,
                )

        # 3. All 8 banks full -> farthest-next-use -> lowest-remaining-freq -> LRU -> smallest bank id
        def _evict_key(b: int) -> Tuple[int, int, int, int]:
            cid = self._bank_const_id[b] or ""
            rem = [s for s in self._future_uses.get(cid, ()) if s > step]
            next_dist = (rem[0] - step) if rem else (1 << 60)
            rem_freq = len(rem)
            last_used = self._bank_last_used_step[b]
            return (-next_dist, rem_freq, last_used, b)

        victim_b = min(range(LUT_NUM_BANKS), key=_evict_key)
        base = validate_lut_sram_bank(victim_b)
        evicted_cid = self._bank_const_id[victim_b]
        prev_vec_tile = self._bank_last_vec_tile_idx[victim_b]

        edges: List[LutSyncEdge] = []
        if evicted_cid is not None:
            war_edge = LutSyncEdge(
                kind="WAR_LUT",
                lut_bank_id=victim_b,
                lut_const_id=evicted_cid,
                src_pipe="VEC",
                dst_pipe="TMA_LD",
                producer_tile_idx=prev_vec_tile,
                consumer_tile_idx=tile_idx,
            )
            war_edge.validate()
            edges.append(war_edge)

        raw_edge = LutSyncEdge(
            kind="RAW_LUT",
            lut_bank_id=victim_b,
            lut_const_id=lut_const_id,
            src_pipe="TMA_LD",
            dst_pipe="VEC",
            producer_tile_idx=tile_idx,
            consumer_tile_idx=tile_idx,
        )
        raw_edge.validate()
        edges.append(raw_edge)

        self._bank_const_id[victim_b] = lut_const_id
        self._bank_last_used_step[victim_b] = step
        self._bank_last_vec_tile_idx[victim_b] = tile_idx

        return LutAllocation(
            lut_const_id=lut_const_id,
            lut_bank_id=victim_b,
            base_line=base,
            sfu_func_id=LUT_SFU_BASE_FUNC_ID + victim_b,
            lut_already_loaded=False,
            lut_sync_edges=tuple(edges),
            evicted_const_id=evicted_cid,
        )


def _default_pair_allocator(
    alloc: "L1ArenaAllocator",
    line_count: int,
    preferred_bg: int,
    double_slot: bool,
) -> List[L1Slice]:
    s0 = alloc.alloc_slice(line_count, preferred_bg=preferred_bg, is_ping_pong=False)
    if double_slot:
        s1 = alloc.alloc_slice(line_count, preferred_bg=preferred_bg, is_ping_pong=False)
        return [s0, s1]
    return [s0, s0]


class L1ArenaAllocator:
    """Block-partitioned 4-BG L1 static allocator (BG = line_addr[12:11] for 256KB) with live pinning."""

    def __init__(self, l1_kb: int = 256, num_bank_groups: int = 4) -> None:
        self.l1_kb = l1_kb
        self.l1_max_lines = (l1_kb * 1024) // L1_LINE_BYTES
        self.num_bank_groups = num_bank_groups
        self.bg_lines = self.l1_max_lines // num_bank_groups
        self._pinned: Dict[str, L1Slice] = {}
        self._pin_refcounts: Dict[str, int] = {}
        self._ephemeral: List[L1Slice] = []

    def remaining_budget(
        self,
        *,
        avail_acc_banks: int = 2,
        avail_lut_bytes: int = 4096,
        avail_agu_slots: int = 8,
        avail_hw_loop_levels: int = 4,
        avail_event_slots: Tuple[int, ...] = ALL_EVENT_SLOTS,
        max_intra_events: int = int(COMMON_PARAMS.get("EVENT_SLOTS", 16)),
        avail_lut_banks: int = LUT_NUM_BANKS,
        resident_lut_const_ids: Tuple[str, ...] = (),
    ) -> TacticBudget:
        """Compute remaining 6-dimensional on-chip budget after deducting live pinned L1 slices."""
        bg_avail = [self.bg_lines] * self.num_bank_groups
        for sl in self._pinned.values():
            for lo, hi in sl.ranges():
                bg_idx = (lo // self.bg_lines) % self.num_bank_groups
                bg_avail[bg_idx] = max(0, bg_avail[bg_idx] - (hi - lo))
        return TacticBudget(
            avail_l1_bg_lines=(bg_avail[0], bg_avail[1], bg_avail[2], bg_avail[3]),
            avail_acc_banks=avail_acc_banks,
            avail_lut_bytes=avail_lut_bytes,
            avail_agu_slots=avail_agu_slots,
            avail_hw_loop_levels=avail_hw_loop_levels,
            avail_event_slots=avail_event_slots,
            max_intra_events=max_intra_events,
            avail_lut_banks=avail_lut_banks,
            resident_lut_const_ids=tuple(resident_lut_const_ids),
        )

    def _occupied_intervals_in_bg(self, bg: int) -> List[Tuple[int, int]]:
        bg_lo = bg * self.bg_lines
        bg_hi = bg_lo + self.bg_lines
        iv: List[Tuple[int, int]] = []
        for sl in list(self._pinned.values()) + self._ephemeral:
            for lo, hi in sl.ranges():
                if hi > bg_lo and lo < bg_hi:
                    iv.append((max(lo, bg_lo), min(hi, bg_hi)))
        iv.sort()
        return iv

    def can_fit_in_bg(self, line_count: int, bg: int, *, align: int = 1) -> bool:
        """Return True iff `bg` has a contiguous `align`-aligned free window of `line_count` lines."""
        if line_count <= 0 or not (0 <= bg < self.num_bank_groups):
            return False
        bg_lo = bg * self.bg_lines
        bg_hi = bg_lo + self.bg_lines
        occupied = self._occupied_intervals_in_bg(bg)
        eff_align = max(1, align)
        cand = _align_up(bg_lo, eff_align)
        for occ_lo, occ_hi in occupied:
            if cand + line_count <= occ_lo:
                break
            if cand < occ_hi:
                cand = _align_up(occ_hi, eff_align)
        return cand + line_count <= bg_hi

    def alloc_slice(
        self,
        line_count: int,
        preferred_bg: int,
        is_ping_pong: bool = False,
        pong_bg: Optional[int] = None,
        *,
        align: int = 1,
    ) -> L1Slice:
        if line_count <= 0:
            raise CompilerError("E_SCH_L1_OOM", "scheduler", f"Invalid line_count={line_count}")
        if pong_bg is not None and not (0 <= pong_bg < self.num_bank_groups):
            raise CompilerError("E_SCH_L1_OOM", "scheduler", f"Invalid pong_bg={pong_bg}")

        # SW-ECO-02: Cross-BG ping-pong allocation (4-line aligned common offset across two distinct BGs)
        if is_ping_pong and pong_bg is not None:
            bg_a = preferred_bg % self.num_bank_groups
            bg_b = pong_bg % self.num_bank_groups
            if bg_a != bg_b:
                lo_bg, hi_bg = (bg_a, bg_b) if bg_a < bg_b else (bg_b, bg_a)
                bg0_base = lo_bg * self.bg_lines
                bg1_base = hi_bg * self.bg_lines
                pp_xor = bg0_base ^ bg1_base
                if line_count <= self.bg_lines:
                    rel_occ: List[Tuple[int, int]] = [
                        (lo - bg0_base, hi - bg0_base) for lo, hi in self._occupied_intervals_in_bg(lo_bg)
                    ] + [
                        (lo - bg1_base, hi - bg1_base) for lo, hi in self._occupied_intervals_in_bg(hi_bg)
                    ]
                    rel_occ.sort()
                    rel_cand = 0
                    for occ_lo, occ_hi in rel_occ:
                        if rel_cand + line_count <= occ_lo:
                            break
                        if rel_cand < occ_hi:
                            rel_cand = _align_up(occ_hi, 4)
                    if rel_cand + line_count <= self.bg_lines:
                        base_line = bg0_base + rel_cand
                        sl = L1Slice(
                            base_line=base_line,
                            line_count=line_count,
                            pp_xor=pp_xor,
                            bank_group=lo_bg,
                            pong_bank_group=hi_bg,
                        )
                        if not is_valid_pp_xor(sl.base_line, sl.line_count, sl.pp_xor, require_canonical=True):
                            raise CompilerError(
                                "E_SCH_PP_XOR_ALIGN", "scheduler", f"Cross-BG pp_xor alignment failure: {sl}"
                            )
                        self._ephemeral.append(sl)
                        return sl

        if is_ping_pong:
            pp_xor = next_pow2(line_count)
            span = 2 * pp_xor
            eff_align = max(span, align)
        else:
            pp_xor = 0
            span = line_count
            eff_align = max(1, align)

        bg_order = [(preferred_bg + i) % self.num_bank_groups for i in range(self.num_bank_groups)]
        for bg in bg_order:
            bg_lo = bg * self.bg_lines
            bg_hi = bg_lo + self.bg_lines
            occupied = self._occupied_intervals_in_bg(bg)
            cand = _align_up(bg_lo, eff_align)
            for occ_lo, occ_hi in occupied:
                if cand + span <= occ_lo:
                    break
                if cand < occ_hi:
                    cand = _align_up(occ_hi, eff_align)
            if cand + span <= bg_hi:
                sl = L1Slice(base_line=cand, line_count=line_count, pp_xor=pp_xor, bank_group=bg)
                if pp_xor > 0 and not is_valid_pp_xor(sl.base_line, sl.line_count, sl.pp_xor, require_canonical=True):
                    raise CompilerError("E_SCH_PP_XOR_ALIGN", "scheduler", f"Internal pp_xor alignment failure: {sl}")
                self._ephemeral.append(sl)
                return sl

        raise CompilerError(
            "E_SCH_L1_OOM",
            "scheduler",
            f"L1 OOM allocating line_count={line_count} (pp={is_ping_pong}, span={span}) in {self.l1_kb}KB L1",
        )

    def alloc_xbg_weight_slices(
        self,
        slice_lines: Sequence[int],
        *,
        candidate_bgs: Tuple[int, ...] = (1, 2, 3),
        align: int = 4,
    ) -> List[L1Slice]:
        """OPT-I2-L1-XBG: place 3x3 Conv2D weight slices across BG1/BG2/BG3 keeping BG0 free for Im2Col PP (§3.2.5)."""
        allocated: List[L1Slice] = []
        bg_idx = 0
        for lc in slice_lines:
            placed: Optional[L1Slice] = None
            for offset in range(len(candidate_bgs)):
                bg = candidate_bgs[(bg_idx + offset) % len(candidate_bgs)]
                if self.can_fit_in_bg(lc, bg, align=align):
                    placed = self.alloc_slice(lc, preferred_bg=bg, is_ping_pong=False, align=align)
                    if placed.bank_group in candidate_bgs:
                        bg_idx = candidate_bgs.index(placed.bank_group)
                    break
            if placed is None:
                # Roll back partial ephemeral allocations from this call on failure
                for prev in allocated:
                    if prev in self._ephemeral:
                        self._ephemeral.remove(prev)
                raise CompilerError(
                    "E_SCH_L1_OOM",
                    "scheduler",
                    f"OPT-I2-L1-XBG cannot fit weight slice {lc}L across BGs {candidate_bgs}",
                )
            allocated.append(placed)
        return allocated

    def alloc_resize_pair(
        self,
        src_lines: int,
        dst_lines: int,
        *,
        src_bg: int = 0,
        dst_bg: int = 2,
        pinned_src: Optional[L1Slice] = None,
        align_corners: int = 0,
        coord_mode: str = "asymmetric",
        scale_h: float = 1.0,
        scale_w: float = 1.0,
    ) -> Tuple[L1Slice, L1Slice]:
        """Allocate strictly non-overlapping TMA_RESIZE (l1_src, l1_dst) preferring distinct BGs (§6.2.5 (2))."""
        if pinned_src is not None:
            src_sl = pinned_src
        else:
            src_sl = self.alloc_slice(src_lines, preferred_bg=src_bg, is_ping_pong=False)
        eff_dst_bg = dst_bg if dst_bg != src_sl.bank_group else ((src_sl.bank_group + 2) % self.num_bank_groups)
        dst_sl = self.alloc_slice(dst_lines, preferred_bg=eff_dst_bg, is_ping_pong=False)
        validate_resize_non_overlap(
            src_sl,
            dst_sl,
            self.l1_max_lines,
            align_corners=align_corners,
            coord_mode=coord_mode,
            scale_h=scale_h,
            scale_w=scale_w,
        )
        return src_sl, dst_sl

    def alloc_for_resource_demand(
        self,
        demand: ResourceDemand,
        *,
        pinned_roles: Optional[Dict[str, L1Slice]] = None,
        double_slot_roles: Sequence[str] = (),
        double_slot_pong_bgs: Optional[Dict[str, int]] = None,
        pair_allocator: Optional[Callable[["L1ArenaAllocator", int, int, bool], List[L1Slice]]] = None,
        budget: Optional[TacticBudget] = None,
        op_kind: str = "",
        resize_cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[L1Slice]]:
        """Allocate 4-BG L1 slices directly from 3.1 OpFamily.resources() after 6-dim fits_budget validation."""
        pinned = pinned_roles or {}
        eff_budget = budget if budget is not None else self.remaining_budget()
        pinned_role_names = tuple(pinned.keys())
        if not demand.fits_budget(eff_budget, pinned_roles=pinned_role_names):
            # Account for BG2 <-> BG0 conflict-free relay when 'a' is pinned in 'out's preferred BG
            violations = demand.budget_violations(eff_budget, pinned_roles=pinned_role_names)
            non_bg_swap_only = True
            if "a" in pinned and "out" in demand.l1_buffers:
                out_bd = demand.l1_buffers["out"]
                if pinned["a"].bank_group == out_bd.bank_group:
                    swapped_bg = 0 if out_bd.bank_group == 2 else 2
                    adj_bg = list(demand.l1_bg_lines)
                    eff_out = out_bd.effective_lines if out_bd.effective_lines > 0 else out_bd.lines
                    adj_bg[out_bd.bank_group % 4] = max(0, adj_bg[out_bd.bank_group % 4] - eff_out)
                    adj_bg[swapped_bg] += eff_out
                    adj_demand = ResourceDemand(
                        l1_buffers=demand.l1_buffers,
                        l1_total_lines=demand.l1_total_lines,
                        l1_bg_lines=(adj_bg[0], adj_bg[1], adj_bg[2], adj_bg[3]),
                        uses_acc=demand.uses_acc,
                        acc_banks=demand.acc_banks,
                        acc_bytes=demand.acc_bytes,
                        lut_bytes=demand.lut_bytes,
                        agu_slots=demand.agu_slots,
                        srf_regs=demand.srf_regs,
                        event_slots=demand.event_slots,
                        hw_loop_levels=demand.hw_loop_levels,
                        intra_event_count=demand.intra_event_count,
                        used_events=demand.used_events,
                        lut_const_id=demand.lut_const_id,
                        lut_const_ids=demand.lut_const_ids,
                    )
                    if adj_demand.fits_budget(eff_budget, pinned_roles=pinned_role_names):
                        non_bg_swap_only = False
            if non_bg_swap_only:
                raise CompilerError(
                    "E_SCH_L1_OOM",
                    "scheduler",
                    f"ResourceDemand exceeds 6-dim on-chip budget: {'; '.join(violations)}",
                )

        ds_set = set(double_slot_roles)
        ds_pong_map = double_slot_pong_bgs or {}
        alloc_pair_fn = pair_allocator or _default_pair_allocator
        slots: Dict[str, List[L1Slice]] = {}

        for role, bd in demand.l1_buffers.items():
            if role in pinned:
                s = pinned[role]
                slots[role] = [s, s]
                continue

            pref_bg = bd.bank_group
            # Preserve BG2 <-> BG0 conflict-free relay when input 'a' is cascaded/pinned in output's BG
            if role == "out" and "a" in pinned and pinned["a"].bank_group == pref_bg:
                pref_bg = 0 if pref_bg == 2 else 2

            if bd.double_buffered:
                s = self.alloc_slice(bd.lines, preferred_bg=pref_bg, is_ping_pong=True, pong_bg=bd.pong_bank_group)
                slots[role] = [s, s]
            elif role in ds_set:
                slot1_bg = ds_pong_map.get(role)
                if slot1_bg is not None and slot1_bg != pref_bg:
                    s0 = self.alloc_slice(bd.lines, preferred_bg=pref_bg, is_ping_pong=False, align=4)
                    if self.can_fit_in_bg(bd.lines, slot1_bg, align=4):
                        s1 = self.alloc_slice(bd.lines, preferred_bg=slot1_bg, is_ping_pong=False, align=4)
                    else:
                        s1 = self.alloc_slice(bd.lines, preferred_bg=pref_bg, is_ping_pong=False)
                    slots[role] = [s0, s1]
                else:
                    slots[role] = alloc_pair_fn(self, bd.lines, pref_bg, True)
            else:
                s = self.alloc_slice(bd.lines, preferred_bg=pref_bg, is_ping_pong=False)
                slots[role] = [s, s]

        # Hard TMA_RESIZE non-overlap verification at allocation time (§6.2.5 (2))
        if (op_kind.strip().lower() in RESIZE_OP_KINDS or resize_cfg is not None) and "a" in slots and "out" in slots:
            rc = resize_cfg or {}
            validate_resize_non_overlap(
                slots["a"][0],
                slots["out"][0],
                self.l1_max_lines,
                align_corners=int(bool(rc.get("align_corners", 0))),
                coord_mode=str(rc.get("coord_mode", "asymmetric")),
                scale_h=float(rc.get("scale_h", 1.0)),
                scale_w=float(rc.get("scale_w", 1.0)),
            )

        return slots

    def pin_slice(self, tensor_name: str, sl: L1Slice, refcount: int = 1) -> None:
        """Pin an L1Slice with an explicit consumer reference count (default=1)."""
        self._pinned[tensor_name] = sl
        self._pin_refcounts[tensor_name] = max(1, int(refcount))

    def release_pin(self, tensor_name: str) -> bool:
        """Decrement pin reference count; unpin and return True iff refcount reaches 0."""
        if tensor_name not in self._pinned:
            return False
        rem = self._pin_refcounts.get(tensor_name, 1) - 1
        if rem <= 0:
            self._pinned.pop(tensor_name, None)
            self._pin_refcounts.pop(tensor_name, None)
            return True
        self._pin_refcounts[tensor_name] = rem
        return False

    def pin_refcount(self, tensor_name: str) -> int:
        return self._pin_refcounts.get(tensor_name, 0)

    def unpin_slice(self, tensor_name: str) -> None:
        self._pinned.pop(tensor_name, None)
        self._pin_refcounts.pop(tensor_name, None)

    def get_pinned(self, tensor_name: str) -> L1Slice:
        return self._pinned[tensor_name]

    def is_pinned(self, tensor_name: str) -> bool:
        return tensor_name in self._pinned

    def reset_unpinned(self) -> None:
        """Release all temporary tile slices while preserving live cross-layer cascaded slices."""
        self._ephemeral.clear()

    def reset(self) -> None:
        self._pinned.clear()
        self._pin_refcounts.clear()
        self._ephemeral.clear()


def group_execution_nodes(plans: Sequence[TilePlan]) -> List[Tuple[bool, List[int]]]:
    """Partition node indices into (is_strip_cascade_group, [node_indices]) execution groups (M or H strip)."""
    groups: List[Tuple[bool, List[int]]] = []
    n = len(plans)
    i = 0
    while i < n:
        axis = plans[i].cascade_strip_axis
        if axis in ("M", "H") and plans[i].cascade_out_l1:
            grp = [i]
            while grp[-1] + 1 < n:
                u = grp[-1]
                v = u + 1
                if plans[u].cascade_out_l1 and plans[v].cascade_in_l1 and plans[v].cascade_strip_axis == axis:
                    grp.append(v)
                else:
                    break
            groups.append((len(grp) >= 2, grp))
            i = grp[-1] + 1
        else:
            groups.append((False, [i]))
            i += 1
    return groups


def allocate_ddr_arena(
    subgraph: Subgraph,
    tensors: Dict[str, TensorDesc],
    plans: List[TilePlan],
    *,
    execution_groups: Optional[Sequence[Tuple[bool, Sequence[int]]]] = None,
) -> Tuple[List[BufferAlloc], int]:
    """Allocate 64B-aligned EXT_BASE[1] Activation Arena & multi-output EXT_BASE[5] concatenation (§6.3)."""
    sg_in_nonconst = {t for t in subgraph.inputs if not tensors[t].is_const}
    sg_outs = set(subgraph.outputs)
    cascaded_out_tensors = {
        subgraph.nodes[i].outputs[0] for i, p in enumerate(plans) if p.cascade_out_l1
    }

    n_nodes = len(subgraph.nodes)
    if execution_groups is not None:
        groups = [(bool(is_strip), list(grp)) for is_strip, grp in execution_groups]
    elif len(plans) == n_nodes:
        groups = group_execution_nodes(plans)
    else:
        groups = [(False, [i]) for i in range(n_nodes)]

    # Map each node to its execution-group span [g_min, g_max].
    # Under strip-cascading (interleaved tiles u_s0, v_s0, u_s1, v_s1, ...), every DDR
    # tensor read or written by any node in the group is live across the entire group
    # [g_min, g_max], preventing earlier strip outputs from overwriting later strip inputs/halos.
    node_group_span: Dict[int, Tuple[int, int]] = {}
    for _is_strip, grp in groups:
        if not grp:
            continue
        g_min = min(grp)
        g_max = max(grp)
        for idx in grp:
            node_group_span[idx] = (g_min, g_max)

    # Compute live intervals [birth_op, last_use_op] for intermediate activation tensors
    birth: Dict[str, int] = {}
    last_use: Dict[str, int] = {}
    for idx, node in enumerate(subgraph.nodes):
        g_min, g_max = node_group_span.get(idx, (idx, idx))
        for o in node.outputs:
            if o not in sg_outs and o not in cascaded_out_tensors:
                birth[o] = min(birth[o], g_min) if o in birth else g_min
                last_use[o] = max(last_use.get(o, g_max), g_max)
        for inp in node.inputs:
            if inp in birth:
                last_use[inp] = max(last_use[inp], g_max)

    # Greedy interval coloring on EXT_BASE_1 (64B aligned)
    assigned: List[Tuple[int, int, int, int, str]] = []  # (off, end, b, e, name)
    allocs: List[BufferAlloc] = []
    peak = 0

    for name in sorted(birth.keys(), key=lambda t: (birth[t], t)):
        td = tensors[name]
        size_b = _align_up(math.prod(td.shape) * _dtype_bytes(td.dtype), 64)
        b_op, e_op = birth[name], last_use[name]
        overlaps = sorted(
            (off, end) for off, end, ob, oe, _ in assigned if not (oe < b_op or e_op < ob)
        )
        cand = 0
        for o_lo, o_hi in overlaps:
            if cand + size_b <= o_lo:
                break
            if cand < o_hi:
                cand = _align_up(o_hi, 64)
        assigned.append((cand, cand + size_b, b_op, e_op, name))
        peak = max(peak, cand + size_b)
        allocs.append(BufferAlloc(tensor_name=name, ext_base_id=1, ext_offset_bytes=cand, size_bytes=size_b))

    # User I/O bindings (npu_isa_v1.md Table 2-3 & 3.2b §6.3):
    # input 0 -> EXT_BASE[4], input 1 -> EXT_BASE[7], 1+ outputs -> 64B-aligned contiguous EXT_BASE[5]
    in_list = [t for t in subgraph.inputs if t in sg_in_nonconst]
    if len(in_list) > 2:
        raise CompilerError("E_SCH_IO_UNSUPPORTED", "scheduler", f"NPU subgraph supports <= 2 user inputs, got {in_list}")
    for slot, inp in zip((4, 7), in_list):
        in_td = tensors[inp]
        allocs.append(
            BufferAlloc(
                tensor_name=inp,
                ext_base_id=slot,
                ext_offset_bytes=0,
                size_bytes=math.prod(in_td.shape) * _dtype_bytes(in_td.dtype),
            )
        )

    if len(subgraph.outputs) == 0:
        raise CompilerError("E_SCH_IO_UNSUPPORTED", "scheduler", "Subgraph must declare >= 1 user output for EXT_BASE[5]")
    out_sizes = [
        (out, math.prod(tensors[out].shape) * _dtype_bytes(tensors[out].dtype))
        for out in subgraph.outputs
    ]
    out_allocs, _ = pack_ext_base5_outputs(out_sizes)
    allocs.extend(out_allocs)

    return allocs, _align_up(peak, 64)
