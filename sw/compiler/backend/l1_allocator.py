"""3.2b L1 256 KB Block-Partitioned Bank-Group Arena (ResourceDemand-driven) & DDR EXT_BASE_1 Allocator.

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §4.3, §6.3, §6.4
Contracts: sw/kernels/base.py, sw/compiler/ir/schedule_ir.py, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from sw.compiler.ir.graph_ir import Subgraph, TensorDesc
from sw.compiler.ir.op_contract import ResourceDemand, TacticBudget
from sw.compiler.ir.schedule_ir import BufferAlloc, L1Slice
from sw.compiler.isa_spec import CompilerError

from .cost_model import L1_LINE_BYTES, next_pow2
from .tiler import TilePlan


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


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
        avail_event_slots: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 13),
    ) -> TacticBudget:
        """Compute remaining 6-dimensional on-chip budget after deducting live pinned L1 slices."""
        bg_avail = [self.bg_lines] * self.num_bank_groups
        for sl in self._pinned.values():
            used = sum(hi - lo for lo, hi in sl.ranges())
            bg_idx = sl.bank_group % self.num_bank_groups
            bg_avail[bg_idx] = max(0, bg_avail[bg_idx] - used)
        return TacticBudget(
            avail_l1_bg_lines=(bg_avail[0], bg_avail[1], bg_avail[2], bg_avail[3]),
            avail_acc_banks=avail_acc_banks,
            avail_lut_bytes=avail_lut_bytes,
            avail_agu_slots=avail_agu_slots,
            avail_hw_loop_levels=avail_hw_loop_levels,
            avail_event_slots=avail_event_slots,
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

    def alloc_slice(self, line_count: int, preferred_bg: int, is_ping_pong: bool = False) -> L1Slice:
        if line_count <= 0:
            raise CompilerError("E_SCH_L1_OOM", "scheduler", f"Invalid line_count={line_count}")
        if is_ping_pong:
            pp_xor = next_pow2(line_count)
            span = 2 * pp_xor
            align = span
        else:
            pp_xor = 0
            span = line_count
            align = 1

        bg_order = [(preferred_bg + i) % self.num_bank_groups for i in range(self.num_bank_groups)]
        for bg in bg_order:
            bg_lo = bg * self.bg_lines
            bg_hi = bg_lo + self.bg_lines
            occupied = self._occupied_intervals_in_bg(bg)
            cand = _align_up(bg_lo, align)
            for occ_lo, occ_hi in occupied:
                if cand + span <= occ_lo:
                    break
                if cand < occ_hi:
                    cand = _align_up(occ_hi, align)
            if cand + span <= bg_hi:
                sl = L1Slice(base_line=cand, line_count=line_count, pp_xor=pp_xor, bank_group=bg)
                if pp_xor > 0:
                    if (sl.base_line & pp_xor) != 0 or ((sl.base_line + line_count - 1) & pp_xor) != 0:
                        raise CompilerError("E_SCH_PP_XOR_ALIGN", "scheduler", f"Internal pp_xor alignment failure: {sl}")
                self._ephemeral.append(sl)
                return sl

        raise CompilerError(
            "E_SCH_L1_OOM",
            "scheduler",
            f"L1 OOM allocating line_count={line_count} (pp={is_ping_pong}, span={span}) in {self.l1_kb}KB L1",
        )

    def alloc_for_resource_demand(
        self,
        demand: ResourceDemand,
        *,
        pinned_roles: Optional[Dict[str, L1Slice]] = None,
        double_slot_roles: Sequence[str] = (),
        pair_allocator: Optional[Callable[["L1ArenaAllocator", int, int, bool], List[L1Slice]]] = None,
        budget: Optional[TacticBudget] = None,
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
                s = self.alloc_slice(bd.lines, preferred_bg=pref_bg, is_ping_pong=True)
                slots[role] = [s, s]
            elif role in ds_set:
                slots[role] = alloc_pair_fn(self, bd.lines, pref_bg, True)
            else:
                s = self.alloc_slice(bd.lines, preferred_bg=pref_bg, is_ping_pong=False)
                slots[role] = [s, s]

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


def allocate_ddr_arena(
    subgraph: Subgraph,
    tensors: Dict[str, TensorDesc],
    plans: List[TilePlan],
) -> Tuple[List[BufferAlloc], int]:
    """Allocate 64B-aligned EXT_BASE_1 Activation Arena for non-cascaded intermediate tensors."""
    sg_in_nonconst = {t for t in subgraph.inputs if not tensors[t].is_const}
    sg_outs = set(subgraph.outputs)
    cascaded_out_tensors = {
        subgraph.nodes[i].outputs[0] for i, p in enumerate(plans) if p.cascade_out_l1
    }

    # Compute live intervals [birth_op, last_use_op] for intermediate activation tensors
    birth: Dict[str, int] = {}
    last_use: Dict[str, int] = {}
    for idx, node in enumerate(subgraph.nodes):
        for o in node.outputs:
            if o not in sg_outs and o not in cascaded_out_tensors:
                birth[o] = idx
                last_use[o] = idx
        for inp in node.inputs:
            if inp in birth:
                last_use[inp] = idx

    # Greedy interval coloring on EXT_BASE_1 (64B aligned)
    assigned: List[Tuple[int, int, int, int, str]] = []  # (off, end, b, e, name)
    allocs: List[BufferAlloc] = []
    peak = 0

    for name in sorted(birth.keys(), key=lambda t: (birth[t], t)):
        td = tensors[name]
        size_b = _align_up(math.prod(td.shape), 64)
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

    # User I/O bindings (npu_isa_v1.md Table 2-3): input 0 -> EXT_BASE_4, input 1 -> EXT_BASE_7, output -> EXT_BASE_5
    in_list = [t for t in subgraph.inputs if t in sg_in_nonconst]
    if len(in_list) > 2:
        raise CompilerError("E_SCH_IO_UNSUPPORTED", "scheduler", f"Iter-1 supports <= 2 user inputs, got {in_list}")
    for slot, inp in zip((4, 7), in_list):
        allocs.append(BufferAlloc(tensor_name=inp, ext_base_id=slot, ext_offset_bytes=0, size_bytes=math.prod(tensors[inp].shape)))
    if len(subgraph.outputs) != 1:
        raise CompilerError("E_SCH_IO_UNSUPPORTED", "scheduler", f"Iter-1 supports exactly 1 user output, got {subgraph.outputs}")
    for out in subgraph.outputs:
        allocs.append(BufferAlloc(tensor_name=out, ext_base_id=5, ext_offset_bytes=0, size_bytes=math.prod(tensors[out].shape)))

    return allocs, _align_up(peak, 64)
