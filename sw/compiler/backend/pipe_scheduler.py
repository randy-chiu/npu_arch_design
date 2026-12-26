"""3.2c Cross-Tile/Layer Static Linker & Full 16-Slot EVT[0..15] Interference-Graph Colorer (SW-ECO-01 & Phase 2A-2).

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §3.2, §3.2.4, §3.3, §5.2, §5.3
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/op_contract.py, sw/compiler/ir/machine_ir.py

Implements:
  - Explicit `SyncAnchor`-driven cross-tile/layer dependency edge synthesis (RAW-1/2, WAR-1a/1b/2/3/4)
    with loop-exterior alignment invariant (`loop_depth == 0`).
  - Phase 2A-2 `LUT_SRAM` 8-bank bidirectional synchronization (`RAW-LUT: TMA_LD -> VEC` & `WAR-LUT: VEC -> TMA_LD`),
    consuming both explicit `TileSpec.lut_sync_edges` and per-bank write/read ledgers with opposite-direction
    interference-graph isolation.
  - SW-ECO-01 unified full 16-slot `EVT[0..15]` live-range interference-graph coloring across both
    intra-tile (virtual local events `0..k-1` or legacy slots) and inter-tile sync channels,
    enforcing the Happens-Before `prec_hb` Condition A/B co-coloring theorem, unlocking `EVT 15`,
    and safely falling back to loop-exterior serializing barriers when chromatic number > 16.
  - Thin re-export of `GateReport` & `verify_static_gates` from `static_gate.py` for 100% compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from sw.compiler.ir.npu_isa_v1 import ONCHIP_ADDR_MAP, PipeId
from sw.compiler.ir.op_contract import KernelSegment
from sw.compiler.ir.schedule_ir import (
    LUT_BANK_STRIDE_LINES,
    LUT_NUM_BANKS,
    LUT_SRAM_BASE,
    LUT_SRAM_END,
    L1Slice,
    LutSyncEdge,
    TensorBinding,
    TileSpec,
)
from sw.compiler.isa_spec import CompilerError
from sw.kernels.base import KernelOp, halt_op, set_event, wait_event

# Thin re-exports from static_gate.py (1.3 architecture ruling: Wave 4 split)
from .static_gate import (
    ACC_BANK0_BASE,
    ACC_BANK0_END,
    ACC_BANK1_BASE,
    ACC_BANK1_END,
    AGU_ALIAS_BASE,
    AGU_ALIAS_END,
    L1_LINE_BYTES,
    SCALAR_BASE,
    SCALAR_END,
    GateReport,
    verify_static_gates,
)

# Semantic affinity hint slots (SW-ECO-01: all 16 slots EVT[0..15] are unified in the coloring pool;
# hint-first preserves canonical slot placement on homogeneous chains while re-coloring freely on conflict)
EVT_LUT_RAW = 5       # RAW-LUT hint: TMA_LD -> VEC on LUT_SRAM bank load (3.2c LLD §3.2.4)
EVT_ST2PPU = 6        # WAR/WAW hint: TMA_ST/MXU/VEC -> PPU on L1_out / L1 strip reuse
EVT_MXU2LD_TILE = 7   # WAR hint: MXU/VEC -> TMA_LD on L1_a/b or LUT_SRAM bank reuse
EVT_LUT_WAR = 7       # WAR-LUT hint: VEC -> TMA_LD on LUT_SRAM bank eviction (recolors if conflicting)
EVT_PPU2LD_AUX = 8    # WAR/WAW hint: PPU/VEC -> TMA_LD on L1_aux / L1 reuse
EVT_PPU2MXU_ACC0 = 9  # WAR hint: PPU -> MXU on ACC_BANK0 reuse
EVT_PPU2MXU_ACC1 = 10 # WAR hint: PPU -> MXU on ACC_BANK1 reuse
EVT_ST2LD_DDR = 11    # RAW/WAR hint: TMA_ST -> TMA_LD across layers via EXT_BASE_1 or L1 BG swap
EVT_CASC_TO_MXU = 12  # RAW hint: PPU/VEC/TMA_LD -> MXU across L1-cascaded layers
EVT_CASC_TO_VEC = 14  # RAW/WAR hint: PPU/MXU/TMA_ST/TMA_LD -> VEC

_NUM_EVENT_SLOTS = 16
_MAX_EVENT_TOKENS = 15

_ANCHOR_PIPE_TO_ID: Dict[str, int] = {
    "TMA_LD": PipeId.TMA_LD,
    "TMA_ST": PipeId.TMA_ST,
    "MXU": PipeId.MXU,
    "PPU": PipeId.PPU,
    "VEC": PipeId.VEC,
}
_COMPUTE_READ_PIPES = frozenset({"MXU", "PPU", "VEC"})
_COMPUTE_WRITE_PIPES = frozenset({"PPU", "VEC"})
_TMA_LD_MNEMS = ("TMA_LOAD_2D", "TMA_LOAD_IM2COL", "TMA_RESIZE")
_VEC_MNEMS = ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_FMA", "VEC_MAX", "VEC_MIN", "VEC_CAST", "VEC_SFU")


def _slice_lines(sl: L1Slice) -> Set[int]:
    lines: Set[int] = set()
    for lo, hi in sl.ranges():
        lines.update(range(lo, hi))
    return lines


def _tile_binding_map(spec: TileSpec) -> Dict[str, TensorBinding]:
    return {tb.name: tb for tb in spec.tensor_bindings}


def _is_role_already_loaded(spec: TileSpec, role: str, tb_map: Dict[str, TensorBinding]) -> bool:
    if role in tb_map:
        return bool(tb_map[role].already_loaded)
    ex = spec.extra or {}
    if role == "a":
        return bool(ex.get("a_in_l1", False))
    if role == "b":
        return bool(ex.get("b_in_l1", False))
    if role == "bias":
        return bool(ex.get("bias_in_l1", False))
    if role == "res":
        return bool(ex.get("res_in_l1", False))
    if role in ("scale", "zp"):
        return bool(ex.get("quant_l1_loaded", False))
    return False


def _is_out_to_ddr(spec: TileSpec, tb_map: Dict[str, TensorBinding]) -> bool:
    if "out" in tb_map:
        return not bool(tb_map["out"].keep_in_l1)
    ex = spec.extra or {}
    return bool(ex.get("out_to_ddr", True))


def _tile_l1_sets(spec: TileSpec) -> Tuple[Set[int], Set[int], Set[int]]:
    """Return (ab_lines, aux_lines, out_lines) read/written by compute/store pipes for a TileSpec."""
    ab: Set[int] = set()
    aux: Set[int] = set()
    out: Set[int] = set()
    for k, sl in spec.l1_bufs.items():
        if k in ("a", "b"):
            ab |= _slice_lines(sl)
        elif k in ("bias", "res", "scale", "zp"):
            aux |= _slice_lines(sl)
        elif k == "out":
            out |= _slice_lines(sl)
    return ab, aux, out


def _tile_loaded_l1_sets(spec: TileSpec) -> Tuple[Set[int], Set[int]]:
    """Return (loaded_ab_lines, loaded_aux_lines) actually written by TMA_LOAD_2D in this tile."""
    tb_map = _tile_binding_map(spec)
    loaded_ab: Set[int] = set()
    loaded_aux: Set[int] = set()
    for k, sl in spec.l1_bufs.items():
        if k in ("a", "b") and not _is_role_already_loaded(spec, k, tb_map):
            loaded_ab |= _slice_lines(sl)
        elif k in ("bias", "scale", "zp", "res") and not _is_role_already_loaded(spec, k, tb_map):
            loaded_aux |= _slice_lines(sl)
    return loaded_ab, loaded_aux


def _find_op_idx(ops: List[KernelOp], mnemonics: Tuple[str, ...], first: bool = True) -> int:
    indices = [i for i, op in enumerate(ops) if op.mnemonic in mnemonics]
    if not indices:
        return -1
    return indices[0] if first else indices[-1]


def _find_first_load_idx(ops: List[KernelOp], target_lines: Set[int], include_agu: bool = False) -> int:
    for i, op in enumerate(ops):
        if op.mnemonic in _TMA_LD_MNEMS and (
            op.dst in target_lines or (include_agu and AGU_ALIAS_BASE <= op.dst <= AGU_ALIAS_END)
        ):
            return i
    return -1


def _lut_bank_of_tma_load(op: KernelOp) -> Optional[int]:
    if op.mnemonic != "TMA_LOAD_2D":
        return None
    if LUT_SRAM_BASE <= op.dst <= LUT_SRAM_END:
        return (op.dst - LUT_SRAM_BASE) // LUT_BANK_STRIDE_LINES
    return None


def _lut_bank_of_vec_sfu(op: KernelOp) -> Optional[int]:
    if op.mnemonic != "VEC_SFU":
        return None
    func_id = op.src1 & 0xF
    if 8 <= func_id <= 15:
        return func_id - 8
    return None


def _find_lut_load_idx(ops: Sequence[KernelOp], bank_id: int, *, first: bool = True) -> int:
    indices = [i for i, op in enumerate(ops) if _lut_bank_of_tma_load(op) == bank_id]
    if not indices:
        return -1
    return indices[0] if first else indices[-1]


def _find_lut_sfu_idx(ops: Sequence[KernelOp], bank_id: int, *, first: bool = True) -> int:
    indices = [i for i, op in enumerate(ops) if _lut_bank_of_vec_sfu(op) == bank_id]
    if not indices:
        return -1
    return indices[0] if first else indices[-1]


def _has_intra_tile_pipe_sync(
    ops: Sequence[KernelOp],
    start_idx: int,
    end_idx: int,
    src_pipe: int,
    dst_pipe: int,
) -> bool:
    """Return True if ops[start_idx+1:end_idx] already contains a matched SET(src_pipe) -> WAIT(dst_pipe)."""
    set_mask = 0
    for idx in range(start_idx + 1, end_idx):
        op = ops[idx]
        if op.mnemonic == "SET_EVENT" and int(op.flags.get("src_pipe_id", -1)) == src_pipe:
            set_mask |= op.dst & 0xFFFF
        elif (
            op.mnemonic == "WAIT_EVENT"
            and int(op.flags.get("dst_pipe_id", -1)) == dst_pipe
            and (op.dst & set_mask) != 0
        ):
            return True
    return False


def _compute_outermost_loops(ops: Sequence[KernelOp]) -> List[Optional[Tuple[int, int]]]:
    """Map each op index in ops to its enclosing outermost [loop_begin, loop_end] span, or None."""
    outer: List[Optional[Tuple[int, int]]] = [None] * len(ops)
    stack: List[int] = []
    for i, op in enumerate(ops):
        if op.mnemonic == "LOOP_BEGIN":
            stack.append(i)
        elif op.mnemonic == "LOOP_END":
            if stack:
                b_idx = stack.pop()
                if not stack:
                    span = (b_idx, i)
                    for k in range(b_idx, i + 1):
                        outer[k] = span
    return outer


def _select_l1_sync_slot(prod_pipe: int, cons_pipe: int, prod_roles: Set[str]) -> int:
    """Map (producer_pipe, consumer_pipe, roles) to a semantic affinity hint slot."""
    if cons_pipe == PipeId.TMA_LD:
        if prod_pipe == PipeId.TMA_ST:
            return EVT_ST2LD_DDR
        if prod_pipe == PipeId.MXU:
            return EVT_MXU2LD_TILE
        if prod_pipe == PipeId.PPU:
            return EVT_PPU2LD_AUX
        return EVT_MXU2LD_TILE if (prod_roles & {"a", "b"}) else EVT_PPU2LD_AUX
    if cons_pipe == PipeId.MXU:
        return EVT_CASC_TO_MXU
    if cons_pipe == PipeId.PPU:
        return EVT_ST2PPU
    if cons_pipe == PipeId.VEC:
        return EVT_CASC_TO_VEC
    return EVT_ST2PPU


def _tile_role_accesses(
    spec: TileSpec,
    seg: Optional[KernelSegment],
    tb_map: Dict[str, TensorBinding],
    ops: Optional[Sequence[KernelOp]] = None,
) -> Tuple[
    Dict[str, Set[int]],
    List[Tuple[int, str, Set[int]]],
    List[Tuple[int, str, Set[int]]],
    List[Tuple[str, Set[int]]],
]:
    """Extract (tma_ld_writes, compute_reads, compute_writes, tma_st_reads) for a tile.

    Prefers explicit `KernelSegment.anchors` when present, AND supplements any `spec.l1_bufs`
    roles omitted from partial anchor lists (e.g., `bias`/`scale`/`zp`/`res` aux buffers read by
    `PPU_STORE` and loaded by `TMA_LOAD_2D`) so cross-tile WAR/RAW barriers are never missed.
    Falls back cleanly to `TensorBinding` / legacy `TileSpec.extra` switches when anchors are absent.
    """
    tma_ld_writes: Dict[str, Set[int]] = {}
    compute_reads: List[Tuple[int, str, Set[int]]] = []
    compute_writes: List[Tuple[int, str, Set[int]]] = []
    tma_st_reads: List[Tuple[str, Set[int]]] = []

    is_gemm = spec.uses_acc()
    ab_pipe = PipeId.MXU if is_gemm else PipeId.VEC
    aux_pipe = PipeId.PPU if is_gemm else PipeId.VEC
    wr_pipe = PipeId.PPU if is_gemm else PipeId.VEC
    out_to_ddr = _is_out_to_ddr(spec, tb_map)

    if seg is not None and seg.anchors:
        seen_ld: Set[str] = set()
        seen_cr: Set[Tuple[int, str]] = set()
        seen_cr_roles: Set[str] = set()
        seen_cw: Set[Tuple[int, str]] = set()
        seen_cw_roles: Set[str] = set()
        seen_st: Set[str] = set()
        for a in seg.anchors:
            sl = spec.l1_bufs.get(a.role)
            if sl is None:
                continue
            if a.kind == "l1_write_start" and a.pipe == "TMA_LD":
                if a.role not in seen_ld:
                    seen_ld.add(a.role)
                    tma_ld_writes[a.role] = _slice_lines(sl)
            elif a.kind == "l1_read_start" and a.pipe in _COMPUTE_READ_PIPES:
                pid = _ANCHOR_PIPE_TO_ID[a.pipe]
                key = (pid, a.role)
                if key not in seen_cr:
                    seen_cr.add(key)
                    seen_cr_roles.add(a.role)
                    compute_reads.append((pid, a.role, _slice_lines(sl)))
            elif a.kind == "l1_write_start" and a.pipe in _COMPUTE_WRITE_PIPES:
                pid = _ANCHOR_PIPE_TO_ID[a.pipe]
                key = (pid, a.role)
                if key not in seen_cw:
                    seen_cw.add(key)
                    seen_cw_roles.add(a.role)
                    compute_writes.append((pid, a.role, _slice_lines(sl)))
            elif a.kind == "l1_read_start" and a.pipe == "TMA_ST":
                if a.role not in seen_st:
                    seen_st.add(a.role)
                    tma_st_reads.append((a.role, _slice_lines(sl)))

        # Supplement any roles in spec.l1_bufs omitted by partial SyncAnchors (e.g., Conv2D aux bias/scale/zp/res)
        seg_ops = ops if ops is not None else seg.ops
        tma_ld_dsts: Set[int] = {
            op.dst for op in seg_ops if op.mnemonic in _TMA_LD_MNEMS
        }
        has_agu_ld = any(AGU_ALIAS_BASE <= d <= AGU_ALIAS_END for d in tma_ld_dsts)
        has_ppu = any(op.mnemonic == "PPU_STORE" for op in seg_ops)
        for role, sl in spec.l1_bufs.items():
            lines = _slice_lines(sl)
            if role == "out":
                if "out" not in seen_cw_roles:
                    seen_cw_roles.add("out")
                    compute_writes.append((wr_pipe, "out", lines))
                if out_to_ddr and "out" not in seen_st:
                    seen_st.add("out")
                    tma_st_reads.append(("out", lines))
            else:
                # Track TMA_LD write if this tile actually emits a TMA_LD targeting this role's L1 slice
                if role not in seen_ld and (
                    bool(tma_ld_dsts & lines)
                    or (has_agu_ld and not _is_role_already_loaded(spec, role, tb_map))
                ):
                    seen_ld.add(role)
                    tma_ld_writes[role] = lines
                # Track compute read (especially PPU_STORE reads of bias/scale/zp/res)
                if role not in seen_cr_roles:
                    if is_gemm:
                        rd_pipe = PipeId.MXU if role in ("a", "b") else (PipeId.PPU if has_ppu else aux_pipe)
                    else:
                        rd_pipe = ab_pipe if role in ("a", "b") else aux_pipe
                    seen_cr_roles.add(role)
                    compute_reads.append((rd_pipe, role, lines))
        return tma_ld_writes, compute_reads, compute_writes, tma_st_reads

    # Legacy fallback when kernel only implements emit() without explicit SyncAnchors
    for role, sl in spec.l1_bufs.items():
        lines = _slice_lines(sl)
        if role == "out":
            compute_writes.append((wr_pipe, role, lines))
            if out_to_ddr:
                tma_st_reads.append((role, lines))
        else:
            if not _is_role_already_loaded(spec, role, tb_map):
                tma_ld_writes[role] = lines
            rd_pipe = ab_pipe if role in ("a", "b") else aux_pipe
            compute_reads.append((rd_pipe, role, lines))
    return tma_ld_writes, compute_reads, compute_writes, tma_st_reads


# ── SW-ECO-01: Unified Full 16-Slot EVT[0..15] Live-Range Interference-Graph Colorer ──


@dataclass
class _TaggedOp:
    """Instruction annotated with tile provenance and logical sync channel IDs (prior to coloring)."""

    op: KernelOp
    tile_idx: int
    channel_ids: Tuple[Any, ...] = ()


@dataclass
class _SyncChannel:
    """One logical synchronization channel (intra-tile local slot or inter-tile/barrier edge)."""

    cid: Any
    set_positions: List[int]
    wait_positions: List[int]
    set_sync_idxs: List[int]
    wait_sync_idxs: List[int]
    src_pipes: Set[int]
    dst_pipes: Set[int]
    w_max: int
    hint_slot: Optional[int]
    outer_loop: Optional[Tuple[int, int]]
    in_skippable_loop: bool
    first_tile: int
    last_tile: int
    order_tie: int

    @property
    def first_set(self) -> int:
        return min(self.set_positions) if self.set_positions else -1

    @property
    def last_set(self) -> int:
        return max(self.set_positions) if self.set_positions else -1

    @property
    def first_wait(self) -> int:
        return min(self.wait_positions) if self.wait_positions else -1

    @property
    def last_wait(self) -> int:
        return max(self.wait_positions) if self.wait_positions else -1

    @property
    def eff_set_lo(self) -> int:
        lo = self.first_set
        if self.outer_loop is not None and lo >= 0:
            return min(lo, self.outer_loop[0])
        return lo

    @property
    def eff_set_hi(self) -> int:
        hi = self.last_set
        if self.outer_loop is not None and hi >= 0:
            return max(hi, self.outer_loop[1])
        return hi

    @property
    def eff_wait_lo(self) -> int:
        lo = self.first_wait
        if self.outer_loop is not None and lo >= 0:
            return min(lo, self.outer_loop[0])
        return lo

    @property
    def eff_wait_hi(self) -> int:
        hi = self.last_wait
        if self.outer_loop is not None and hi >= 0:
            return max(hi, self.outer_loop[1])
        return hi


def _extract_mask_bits(mask: int) -> Tuple[int, ...]:
    bits: List[int] = []
    m = mask & 0xFFFF
    slot = 0
    while m:
        if m & 1:
            bits.append(slot)
        m >>= 1
        slot += 1
    return tuple(bits)


def _estimate_intra_channel_wmax(tile_ops: Sequence[KernelOp], local_slot: int) -> int:
    """Compute exact peak in-flight tokens for an intra-tile local event slot (respecting HW loops)."""
    bit = 1 << local_slot
    in_flight = 0
    peak = 0
    pc = 0
    n = len(tile_ops)
    loop_start = [0] * 4
    loop_rem = [0] * 4
    steps = 0
    max_steps = 4096
    while pc < n and steps < max_steps:
        steps += 1
        op = tile_ops[pc]
        m = op.mnemonic
        if m == "LOOP_BEGIN":
            lvl = int(op.flags.get("lvl", 0))
            dyn = int(op.flags.get("dyn_sreg_cnt", 0))
            cnt = 2 if dyn else int(op.dst)
            if cnt == 0:
                pc = pc + 1 + op.src0
            else:
                loop_start[lvl] = pc + 1
                loop_rem[lvl] = min(cnt, 16)
                pc += 1
        elif m == "LOOP_END":
            lvl = int(op.flags.get("lvl", 0))
            if loop_rem[lvl] > 1:
                loop_rem[lvl] -= 1
                pc = loop_start[lvl]
            else:
                pc += 1
        elif m == "SET_EVENT":
            if op.dst & bit:
                in_flight += 1
                if in_flight > peak:
                    peak = in_flight
            pc += 1
        elif m == "WAIT_EVENT":
            if (op.dst & bit) and int(op.flags.get("consume_en", 1)):
                in_flight = max(0, in_flight - 1)
            pc += 1
        else:
            pc += 1
    return max(1, peak)


def _color_tagged_stream(
    tagged_ops: Sequence[_TaggedOp],
    chan_hints: Dict[Any, Optional[int]],
    chan_wmax: Dict[Any, int],
    *,
    use_hints: bool = True,
    explicit_loops: Optional[Dict[Any, Tuple[int, int]]] = None,
) -> Tuple[bool, Dict[Any, int], Optional[int], Optional[int], int]:
    """Run SW-ECO-01 full 16-slot interference-graph coloring on a tagged instruction stream.

    Returns:
      (ok, color_map, fail_tile, first_16th_tile, suggested_barrier_start_pipe)
    """
    ops = [t.op for t in tagged_ops]
    outer_loops = _compute_outermost_loops(ops)

    # Identify skippable loops (cnt == 0 or dyn_sreg_cnt == 1) and multi-iteration loops
    loop_skippable: Dict[Tuple[int, int], bool] = {}
    loop_multi_iter: Dict[Tuple[int, int], bool] = {}
    for idx, op in enumerate(ops):
        if op.mnemonic == "LOOP_BEGIN":
            span = outer_loops[idx]
            if span is not None and span[0] == idx:
                dyn = bool(op.flags.get("dyn_sreg_cnt", 0))
                cnt = int(op.dst)
                loop_skippable[span] = dyn or (cnt == 0)
                loop_multi_iter[span] = dyn or (cnt != 1)

    # Collect sync-event positions for the forward Happens-Before DAG H
    pos_to_sync_idx: Dict[int, int] = {}
    pipe_sync_idxs: List[List[int]] = [[] for _ in range(5)]
    pipe_wait_idxs: List[List[int]] = [[] for _ in range(5)]
    channels: Dict[Any, _SyncChannel] = {}
    same_op_pairs: Set[Tuple[Any, Any]] = set()
    order_counter = 0

    for pos, item in enumerate(tagged_ops):
        op = item.op
        if op.mnemonic not in ("SET_EVENT", "WAIT_EVENT"):
            continue
        if op.mnemonic == "SET_EVENT":
            pipe = int(op.flags.get("src_pipe_id", 0))
            is_set = True
        else:
            pipe = int(op.flags.get("dst_pipe_id", 0))
            is_set = False

        sync_idx = len(pos_to_sync_idx)
        pos_to_sync_idx[pos] = sync_idx
        if 0 <= pipe < 5:
            pipe_sync_idxs[pipe].append(sync_idx)
            if not is_set:
                pipe_wait_idxs[pipe].append(sync_idx)

        cids = item.channel_ids
        if len(cids) > 1:
            for a_i in range(len(cids)):
                for b_i in range(a_i + 1, len(cids)):
                    same_op_pairs.add((cids[a_i], cids[b_i]))
                    same_op_pairs.add((cids[b_i], cids[a_i]))

        enclosing = outer_loops[pos]
        eff_loop = enclosing if (enclosing is not None and loop_multi_iter.get(enclosing, False)) else None
        is_skip = enclosing is not None and loop_skippable.get(enclosing, False)

        for cid in cids:
            cid_eff_loop = (
                explicit_loops.get(cid)
                if explicit_loops is not None
                else eff_loop
            )
            ch = channels.get(cid)
            if ch is None:
                ch = _SyncChannel(
                    cid=cid,
                    set_positions=[],
                    wait_positions=[],
                    set_sync_idxs=[],
                    wait_sync_idxs=[],
                    src_pipes=set(),
                    dst_pipes=set(),
                    w_max=chan_wmax.get(cid, 1),
                    hint_slot=chan_hints.get(cid) if use_hints else None,
                    outer_loop=cid_eff_loop,
                    in_skippable_loop=is_skip,
                    first_tile=item.tile_idx,
                    last_tile=item.tile_idx,
                    order_tie=order_counter,
                )
                order_counter += 1
                channels[cid] = ch
            else:
                if cid_eff_loop is not None and ch.outer_loop is None:
                    ch.outer_loop = cid_eff_loop
                if is_skip:
                    ch.in_skippable_loop = True
                if item.tile_idx < ch.first_tile:
                    ch.first_tile = item.tile_idx
                if item.tile_idx > ch.last_tile:
                    ch.last_tile = item.tile_idx

            if is_set:
                ch.set_positions.append(pos)
                ch.set_sync_idxs.append(sync_idx)
                ch.src_pipes.add(pipe)
            else:
                ch.wait_positions.append(pos)
                ch.wait_sync_idxs.append(sync_idx)
                ch.dst_pipes.add(pipe)

    if not channels:
        return True, {}, None, None, 0

    # Build strict forward Happens-Before DAG H over 0..M-1 (every edge goes strictly u -> v with u < v)
    num_sync = len(pos_to_sync_idx)
    adj: List[List[int]] = [[] for _ in range(num_sync)]
    for p in range(5):
        seq = pipe_sync_idxs[p]
        for k in range(len(seq) - 1):
            adj[seq[k]].append(seq[k + 1])

    for ch in channels.values():
        if ch.in_skippable_loop:
            continue
        if len(ch.set_sync_idxs) == 1 and len(ch.wait_sync_idxs) == 1:
            s_i = ch.set_sync_idxs[0]
            w_i = ch.wait_sync_idxs[0]
            if s_i < w_i:
                adj[s_i].append(w_i)
        elif len(ch.src_pipes) > 1 and len(ch.dst_pipes) == 1 and ch.wait_sync_idxs:
            # Multi-producer fan-in barrier: all producer SETs must complete before the final WAIT retires
            last_w = ch.wait_sync_idxs[-1]
            for s_i in ch.set_sync_idxs:
                if s_i < last_w:
                    adj[s_i].append(last_w)
        else:
            # 1:1 FIFO pairing for multi-pair intra-tile channels (e.g. K-loop double buffering)
            for s_i, w_i in zip(ch.set_sync_idxs, ch.wait_sync_idxs):
                if s_i < w_i:
                    adj[s_i].append(w_i)

    # Transitive closure bitsets in O(M * edges / 64)
    reach: List[int] = [0] * num_sync
    for u in range(num_sync - 1, -1, -1):
        bits = 0
        for v in adj[u]:
            bits |= (1 << v) | reach[v]
        reach[u] = bits

    def _ordered_strictly_no_theft(first: _SyncChannel, second: _SyncChannel) -> bool:
        """Return True iff `first` completely retires before `second` can either produce OR steal a token.

        On non-blocking 5-pipe FIFOs with untagged EVT[0..15]:
          1) Every `first.wait` must happen-before every `second.set` (prevents token production overlap);
          2) Every `second.wait` must be blocked behind `first.wait` so `second.dst_pipe` cannot sit at
             its FIFO head and steal `first`'s token before `first.wait` retires:
             - Same consumer pipe (`first.dst_pipes == second.dst_pipes`): `first.last_wait < second.first_wait`;
             - Different consumer pipe: there must exist a preceding `WAIT_EVENT` guard `w_guard` on each
               `second.dst_pipe` with `w_guard < second.wait` and `first.wait <_hb w_guard`.
        """
        if not all((reach[w] >> s) & 1 for w in first.wait_sync_idxs for s in second.set_sync_idxs):
            return False
        if len(first.dst_pipes) == 1 and first.dst_pipes == second.dst_pipes:
            return first.last_wait < second.first_wait
        # Different consumer pipe(s): every wait of `second` must have an earlier WAIT guard on its pipe
        # that strictly happens-after all waits of `first`.
        for dp in second.dst_pipes:
            if not (0 <= dp < 5):
                return False
            dp_waits = pipe_wait_idxs[dp]
            first_sec_w = min(second.wait_sync_idxs)
            has_guard = False
            for w_guard in dp_waits:
                if w_guard >= first_sec_w:
                    break
                if all((reach[fw] >> w_guard) & 1 for fw in first.wait_sync_idxs):
                    has_guard = True
                    break
            if not has_guard:
                return False
        return True

    def _cond_a(u: _SyncChannel, v: _SyncChannel) -> bool:
        if (u.cid, v.cid) in same_op_pairs:
            return False
        if u.outer_loop is not None and u.outer_loop == v.outer_loop:
            return False
        if not u.set_sync_idxs or not u.wait_sync_idxs or not v.set_sync_idxs or not v.wait_sync_idxs:
            return False
        return _ordered_strictly_no_theft(u, v) or _ordered_strictly_no_theft(v, u)

    def _cond_b(u: _SyncChannel, v: _SyncChannel) -> bool:
        if (u.cid, v.cid) in same_op_pairs:
            return False
        if u.outer_loop is not None and u.outer_loop == v.outer_loop:
            return False
        if len(u.src_pipes) != 1 or len(u.dst_pipes) != 1:
            return False
        if u.src_pipes != v.src_pipes or u.dst_pipes != v.dst_pipes:
            return False
        # Only hardware execution pipes 0..4 guarantee strict FIFO head-of-line retirement
        sp = next(iter(u.src_pipes))
        dp = next(iter(u.dst_pipes))
        if not (0 <= sp < 5 and 0 <= dp < 5):
            return False
        if u.eff_set_hi < v.eff_set_lo and u.eff_wait_hi < v.eff_wait_lo:
            return True
        if v.eff_set_hi < u.eff_set_lo and v.eff_wait_hi < u.eff_wait_lo:
            return True
        return False

    def _interferes(u: _SyncChannel, v: _SyncChannel) -> bool:
        return (not _cond_a(u, v)) and (not _cond_b(u, v))

    # Deterministic total ordering: (first_set, first_wait, src_pipe, dst_pipe, order_tie)
    ordered = sorted(
        channels.values(),
        key=lambda c: (
            c.first_set,
            c.first_wait,
            min(c.src_pipes) if c.src_pipes else 9,
            min(c.dst_pipes) if c.dst_pipes else 9,
            c.order_tie,
        ),
    )

    color_members: Dict[int, List[_SyncChannel]] = {s: [] for s in range(_NUM_EVENT_SLOTS)}
    assigned: Dict[Any, int] = {}
    used_colors: Set[int] = set()
    tile_at_color_count: Dict[int, int] = {}

    for ch in ordered:
        if ch.hint_slot is not None and 0 <= ch.hint_slot < _NUM_EVENT_SLOTS:
            candidates = [ch.hint_slot] + [s for s in range(_NUM_EVENT_SLOTS) if s != ch.hint_slot]
        else:
            candidates = list(range(_NUM_EVENT_SLOTS))

        chosen: Optional[int] = None
        for slot in candidates:
            members = color_members[slot]
            if any(_interferes(ch, m) for m in members):
                continue
            # Enforce <= 15 concurrent in-flight tokens across overlapping Condition-B peers
            overlap_u = ch.w_max + sum(m.w_max for m in members if not _cond_a(ch, m))
            if overlap_u > _MAX_EVENT_TOKENS:
                continue
            cap_ok = True
            for m in members:
                if not _cond_a(ch, m):
                    overlap_m = m.w_max + ch.w_max + sum(
                        w.w_max for w in members if w is not m and not _cond_a(m, w)
                    )
                    if overlap_m > _MAX_EVENT_TOKENS:
                        cap_ok = False
                        break
            if not cap_ok:
                continue
            chosen = slot
            break

        if chosen is None:
            # Prefer backtracking to where <= 11 colors were live so the 5-slot Star Barrier always fits
            cut_hint = tile_at_color_count.get(12) or tile_at_color_count.get(16)
            return False, {}, ch.first_tile, cut_hint, 0

        assigned[ch.cid] = chosen
        color_members[chosen].append(ch)
        if chosen not in used_colors:
            used_colors.add(chosen)
            n_used = len(used_colors)
            if n_used not in tile_at_color_count:
                tile_at_color_count[n_used] = ch.first_tile

    return True, assigned, None, tile_at_color_count.get(16), 0


def _build_serializing_barrier_ops(
    cut_tile: int,
    barrier_seq: int,
    start_pipe: int = 0,
) -> Tuple[List[_TaggedOp], Dict[Any, Optional[int]], Dict[Any, int]]:
    """Build a deadlock-free, token-theft-free all-5-pipe Star Barrier at loop_depth == 0.

    Phase 1 (Fan-in to hub pipe `p0`, 1 transient slot):
      Pipes {p1, p2, p3, p4} each emit SET_EVENT(s_in); hub `p0` emits 4x WAIT_EVENT(s_in).
      Single consumer (`p0`) eliminates any possibility of cross-pipe token theft; peak = 4 <= 15.
    Phase 2 (Fan-out from hub `p0`, 4 transient slots — each reusable with same-dst prior channels):
      Hub `p0` emits SET_EVENT(s_k) -> pipe `p_k` emits WAIT_EVENT(s_k) for each k in {1..4}.
    Result: establishes strict `u.wait <_hb v.set` AND a blocking `w_guard < v.wait` on every pipe
    0..4, freeing all 16 physical slots EVT[0..15] for tiles >= cut_tile with 0 deadlock & 0 races.
    """
    hub = start_pipe % 5
    others = [(hub + d) % 5 for d in range(1, 5)]
    ops_out: List[_TaggedOp] = []
    hints: Dict[Any, Optional[int]] = {}
    wmax: Dict[Any, int] = {}

    cid_in = ("barrier_in", barrier_seq)
    hints[cid_in] = None
    wmax[cid_in] = 4
    for p in others:
        ops_out.append(
            _TaggedOp(set_event(p, 1, f"Barrier#{barrier_seq} in {p}->{hub}"), cut_tile, (cid_in,))
        )
    for k in range(4):
        ops_out.append(
            _TaggedOp(wait_event(hub, 1, consume=1, comment=f"Barrier#{barrier_seq} in wait {k}"), cut_tile, (cid_in,))
        )

    for p in others:
        cid_out = ("barrier_out", barrier_seq, p)
        hints[cid_out] = None
        wmax[cid_out] = 1
        ops_out.append(
            _TaggedOp(set_event(hub, 1, f"Barrier#{barrier_seq} out {hub}->{p}"), cut_tile, (cid_out,))
        )
        ops_out.append(
            _TaggedOp(wait_event(p, 1, consume=1, comment=f"Barrier#{barrier_seq} out wait {p}"), cut_tile, (cid_out,))
        )
    return ops_out, hints, wmax


def color_event_edges(
    edges: Sequence[Tuple[str, int, int, int, int, int, Optional[Tuple[int, int]]]],
    *,
    use_hints: bool = False,
    hints: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Pure SW-ECO-01 full 16-slot graph coloring helper over abstract sync edges (mirrors LLD §3.3).

    Each edge tuple is `(edge_id, src_pipe, dst_pipe, set_pos, wait_pos, w_max, loop_span_or_None)`.
    Returns `{edge_id: physical_slot_in_0..15}` using exact Condition A/B `prec_hb` interference rules.
    """
    if not edges:
        return {}
    # Synthesize a minimal ordered sequence of TaggedOps at the exact relative positions
    events_by_pos: List[Tuple[int, int, str, bool, int]] = []
    wmax_map: Dict[Any, int] = {}
    hint_map: Dict[Any, Optional[int]] = {}
    explicit_loops_raw: Dict[Any, Tuple[int, int]] = {}
    for eid, sp, dp, spos, wpos, wm, lspan in edges:
        wmax_map[eid] = max(1, int(wm))
        hint_map[eid] = hints.get(eid) if (use_hints and hints) else None
        if lspan is not None:
            explicit_loops_raw[eid] = lspan
        events_by_pos.append((spos, 0, eid, True, sp))
        events_by_pos.append((wpos, 1, eid, False, dp))
    events_by_pos.sort(key=lambda x: (x[0], x[1], x[2]))

    min_p = min(
        [e[0] for e in events_by_pos]
        + [ls[0] for ls in explicit_loops_raw.values()]
    )
    max_p = max(
        [e[0] for e in events_by_pos]
        + [ls[1] for ls in explicit_loops_raw.values()]
    )
    by_coord: Dict[int, List[Tuple[str, bool, int]]] = {}
    for pos, _ko, eid, is_set, pipe in events_by_pos:
        by_coord.setdefault(pos, []).append((eid, is_set, pipe))

    tagged: List[_TaggedOp] = []
    coord_start: Dict[int, int] = {}
    coord_end: Dict[int, int] = {}
    for coord in range(min_p, max_p + 1):
        coord_start[coord] = len(tagged)
        items = by_coord.get(coord, ())
        if items:
            for eid, is_set, pipe in items:
                op = set_event(pipe, 1, eid) if is_set else wait_event(pipe, 1, consume=1, comment=eid)
                tagged.append(_TaggedOp(op, 0, (eid,)))
        else:
            tagged.append(_TaggedOp(KernelOp("NOP"), 0, ()))
        coord_end[coord] = len(tagged) - 1

    explicit_loops = {
        eid: (coord_start[lb], coord_end[le])
        for eid, (lb, le) in explicit_loops_raw.items()
    }
    ok, cmap, _ft, _t16, _sp = _color_tagged_stream(
        tagged, hint_map, wmax_map, use_hints=use_hints, explicit_loops=explicit_loops
    )
    if not ok:
        raise CompilerError("E_CG_EVT_OVF", "codegen", "Event edge set requires >16 concurrent physical slots")
    return {str(k): v for k, v in cmap.items()}


def schedule_tiles(
    tile_op_lists: Sequence[Union[Sequence[KernelOp], KernelSegment]],
    tiles: Sequence[TileSpec],
    *,
    append_halt: bool = True,
) -> List[KernelOp]:
    """Splice per-tile KernelSegments / KernelOp lists with line-granular 1:1 paired cross-tile WAR & cross-layer RAW sync,
    then run SW-ECO-01 unified full 16-slot `EVT[0..15]` interference-graph coloring.

    Consumes explicit `KernelSegment.anchors` (`SyncAnchor`) when provided by 3.1 kernels (calling
    `seg.validate()`), with automatic fallback to `_compute_outermost_loops()` + mnemonic search for
    legacy `emit()`-only kernels. Supports both 3.1 virtual local events (`local_evt(0..k-1)`) and
    legacy fixed local events; all injected cross-tile `SET_EVENT / WAIT_EVENT` instructions are
    double-guarded to remain strictly outside outermost hardware loops (`loop_depth == 0`).
    """
    if len(tile_op_lists) != len(tiles):
        raise CompilerError("E_CG_EVT_UNBALANCED", "codegen", "tile_op_lists length mismatches tiles")
    if not tiles:
        return [halt_op()] if append_halt else []

    norm_ops: List[List[KernelOp]] = []
    segments: List[Optional[KernelSegment]] = []
    for item in tile_op_lists:
        if isinstance(item, KernelSegment):
            if item.anchors:
                item.validate()
                segments.append(item)
            else:
                segments.append(None)
            norm_ops.append(list(item.ops))
        else:
            norm_ops.append(list(item))
            segments.append(None)

    # Per-tile mutable insertion maps: tile_idx -> {op_idx: [_TaggedOp]}
    before_ins: List[Dict[int, List[_TaggedOp]]] = [{} for _ in tiles]
    after_ins: List[Dict[int, List[_TaggedOp]]] = [{} for _ in tiles]
    outer_loops: List[List[Optional[Tuple[int, int]]]] = [_compute_outermost_loops(ops) for ops in norm_ops]
    inter_hints: Dict[Any, Optional[int]] = {}
    inter_wmax: Dict[Any, int] = {}
    inter_seq = 0

    def _add_before(t_idx: int, op_idx: int, tagged: _TaggedOp) -> None:
        span = outer_loops[t_idx][op_idx]
        target_idx = span[0] if span is not None else op_idx
        before_ins[t_idx].setdefault(target_idx, []).append(tagged)

    def _add_after(t_idx: int, op_idx: int, tagged: _TaggedOp) -> None:
        span = outer_loops[t_idx][op_idx]
        target_idx = span[1] if span is not None else op_idx
        after_ins[t_idx].setdefault(target_idx, []).append(tagged)

    def _find_anchor_idx(
        t_idx: int,
        pipe_id: int,
        kind: str,
        roles: Optional[Set[str]] = None,
        *,
        pick_first: bool = True,
        strict_roles: bool = False,
    ) -> int:
        seg = segments[t_idx]
        if seg is None or not seg.anchors:
            return -1
        matches = [
            a.op_index
            for a in seg.anchors
            if a.kind == kind
            and _ANCHOR_PIPE_TO_ID.get(a.pipe) == pipe_id
            and (roles is None or a.role in roles)
        ]
        if not matches and roles is not None and not strict_roles:
            matches = [
                a.op_index
                for a in seg.anchors
                if a.kind == kind and _ANCHOR_PIPE_TO_ID.get(a.pipe) == pipe_id
            ]
        if not matches:
            return -1
        return min(matches) if pick_first else max(matches)

    def _resolve_set_idx(t_idx: int, pipe_id: int, kind: str, roles: Optional[Set[str]] = None) -> int:
        idx = _find_anchor_idx(t_idx, pipe_id, kind, roles, pick_first=False)
        if idx >= 0:
            return idx
        ops = norm_ops[t_idx]
        if pipe_id == PipeId.TMA_LD:
            return _find_op_idx(ops, _TMA_LD_MNEMS, first=False)
        if pipe_id == PipeId.TMA_ST:
            return _find_op_idx(ops, ("TMA_STORE_2D",), first=False)
        if pipe_id == PipeId.MXU:
            return _find_op_idx(ops, ("MXU_GEMM",), first=False)
        if pipe_id == PipeId.PPU:
            return _find_op_idx(ops, ("PPU_STORE",), first=False)
        if pipe_id == PipeId.VEC:
            return _find_op_idx(ops, _VEC_MNEMS, first=False)
        return -1

    def _resolve_wait_idx(
        t_idx: int,
        pipe_id: int,
        kind: str,
        roles: Optional[Set[str]] = None,
        *,
        conflict_lines: Optional[Set[int]] = None,
        include_agu: bool = False,
    ) -> int:
        # 1) Prefer exact-role SyncAnchor match first
        idx = _find_anchor_idx(t_idx, pipe_id, kind, roles, pick_first=True, strict_roles=True)
        if idx >= 0:
            return idx
        ops = norm_ops[t_idx]
        # 2) For TMA_LD with known conflicting lines (e.g., partial anchors omitting bias/scale/zp),
        #    pin WAIT_EVENT right before the exact conflicting load so independent loads still overlap
        if pipe_id == PipeId.TMA_LD and conflict_lines:
            found = _find_first_load_idx(ops, conflict_lines, include_agu=include_agu)
            if found >= 0:
                return found
        # 3) Fallback to pipe-level anchor, then mnemonic scan
        idx = _find_anchor_idx(t_idx, pipe_id, kind, roles, pick_first=True, strict_roles=False)
        if idx >= 0:
            return idx
        if pipe_id == PipeId.TMA_LD:
            return _find_op_idx(ops, _TMA_LD_MNEMS, first=True)
        if pipe_id == PipeId.TMA_ST:
            return _find_op_idx(ops, ("TMA_STORE_2D",), first=True)
        if pipe_id == PipeId.MXU:
            return _find_op_idx(ops, ("MXU_GEMM",), first=True)
        if pipe_id == PipeId.PPU:
            return _find_op_idx(ops, ("PPU_STORE",), first=True)
        if pipe_id == PipeId.VEC:
            return _find_op_idx(ops, _VEC_MNEMS, first=True)
        return -1

    # Line-granular writer & per-pipe reader tracking enables zero-wait inter-tile ping-pong,
    # multi-consumer shared L1 residency (e.g. X -> {Q, K, V}), and multi-tile strip reuse WAR/RAW.
    last_l1_writer_by_line: Dict[int, Tuple[int, int, str]] = {}          # line -> (tile_idx, writer_pipe, role)
    last_readers_by_line: Dict[int, Dict[int, Tuple[int, str]]] = {}      # line -> {reader_pipe: (tile_idx, role)}
    last_acc_ppu: Dict[int, int] = {}                                     # acc_bank_id -> last tile_idx whose PPU read it
    ddr_writers: Dict[str, List[int]] = {}                                # tensor_name -> tile indices writing EXT_BASE_1
    last_synced: Dict[Tuple[int, int, int], int] = {}                     # (prod_pipe, cons_pipe, hint_slot) -> prod_t

    # Phase 2A-2 LUT_SRAM 8-bank bidirectional RAW-LUT (TMA_LD -> VEC) & WAR-LUT (VEC -> TMA_LD) ledger
    last_lut_writer: Dict[int, Tuple[int, int]] = {}                      # bank_id -> (tile_idx, load_op_idx)
    last_lut_reader: Dict[int, Tuple[int, int]] = {}                      # bank_id -> (tile_idx, sfu_op_idx)
    synced_lut_raw: Set[Tuple[int, int, int]] = set()                     # (bank_id, prod_t, prod_op_idx)
    synced_lut_war: Set[Tuple[int, int, int]] = set()                     # (bank_id, prev_t, prev_op_idx)

    def _emit_lut_sync_edge(
        kind: str,
        bank_id: int,
        prod_t: int,
        prod_op_idx: int,
        cons_t: int,
        cons_op_idx: int,
        label: str,
    ) -> None:
        nonlocal inter_seq
        if prod_t < 0 or cons_t < 0 or prod_op_idx < 0 or cons_op_idx < 0:
            return
        if prod_t == cons_t and prod_op_idx >= cons_op_idx:
            return
        if kind == "RAW_LUT":
            dedup_key = (bank_id, prod_t, prod_op_idx)
            if dedup_key in synced_lut_raw:
                return
            if prod_t == cons_t and _has_intra_tile_pipe_sync(
                norm_ops[prod_t], prod_op_idx, cons_op_idx, PipeId.TMA_LD, PipeId.VEC
            ):
                synced_lut_raw.add(dedup_key)
                return
            prod_pipe, cons_pipe, hint = PipeId.TMA_LD, PipeId.VEC, EVT_LUT_RAW
            synced_lut_raw.add(dedup_key)
        else:
            dedup_key = (bank_id, prod_t, prod_op_idx)
            if dedup_key in synced_lut_war:
                return
            if prod_t == cons_t and _has_intra_tile_pipe_sync(
                norm_ops[prod_t], prod_op_idx, cons_op_idx, PipeId.VEC, PipeId.TMA_LD
            ):
                synced_lut_war.add(dedup_key)
                return
            prod_pipe, cons_pipe, hint = PipeId.VEC, PipeId.TMA_LD, EVT_LUT_WAR
            synced_lut_war.add(dedup_key)

        cid = ("inter_lut", inter_seq)
        inter_seq += 1
        inter_hints[cid] = hint
        inter_wmax[cid] = 1
        _add_after(
            prod_t,
            prod_op_idx,
            _TaggedOp(set_event(prod_pipe, 1 << hint, label), prod_t, (cid,)),
        )
        _add_before(
            cons_t,
            cons_op_idx,
            _TaggedOp(wait_event(cons_pipe, 1 << hint, consume=1, comment=f"Wait {label}"), cons_t, (cid,)),
        )

    def _emit_sync_if_newer(
        prod_t: int,
        prod_pipe: int,
        prod_kind: str,
        prod_roles: Optional[Set[str]],
        cons_t: int,
        cons_pipe: int,
        cons_kind: str,
        cons_roles: Optional[Set[str]],
        evt_slot_hint: int,
        label: str,
        *,
        conflict_lines: Optional[Set[int]] = None,
        include_agu: bool = False,
    ) -> None:
        nonlocal inter_seq
        if prod_pipe == cons_pipe:
            return
        key = (prod_pipe, cons_pipe, evt_slot_hint)
        if prod_t <= last_synced.get(key, -1):
            return
        prod_op_idx = _resolve_set_idx(prod_t, prod_pipe, prod_kind, prod_roles)
        cons_op_idx = _resolve_wait_idx(
            cons_t,
            cons_pipe,
            cons_kind,
            cons_roles,
            conflict_lines=conflict_lines,
            include_agu=include_agu,
        )
        if prod_op_idx < 0 or cons_op_idx < 0:
            return
        cid = ("inter", inter_seq)
        inter_seq += 1
        inter_hints[cid] = evt_slot_hint
        inter_wmax[cid] = 1
        _add_after(
            prod_t,
            prod_op_idx,
            _TaggedOp(set_event(prod_pipe, 1 << evt_slot_hint, label), prod_t, (cid,)),
        )
        _add_before(
            cons_t,
            cons_op_idx,
            _TaggedOp(wait_event(cons_pipe, 1 << evt_slot_hint, consume=1, comment=f"Wait {label}"), cons_t, (cid,)),
        )
        last_synced[key] = prod_t

    for t, (spec, seg) in enumerate(zip(tiles, segments)):
        tb_map = _tile_binding_map(spec)
        tma_ld_writes, compute_reads, compute_writes, tma_st_reads = _tile_role_accesses(
            spec, seg, tb_map, ops=norm_ops[t]
        )
        loaded_ab_lines: Set[int] = set()
        for r, ls in tma_ld_writes.items():
            if r in ("a", "b"):
                loaded_ab_lines |= ls
        is_gemm = spec.uses_acc()
        ex = spec.extra or {}
        out_to_ddr = _is_out_to_ddr(spec, tb_map)
        out_tensor = ex.get("out_tensor", "")
        in_tensors = list(ex.get("in_tensors", []))

        # ── RAW-1: Cross-layer DDR Arena (EXT_BASE_1) RAW (single-token coalesced hint 11) ──
        if tma_ld_writes:
            for in_t in in_tensors:
                if in_t in ddr_writers:
                    writers = ddr_writers[in_t]
                    last_wt = writers[-1]
                    _emit_sync_if_newer(
                        last_wt,
                        PipeId.TMA_ST,
                        "l1_read_end",
                        {"out"},
                        t,
                        PipeId.TMA_LD,
                        "l1_write_start",
                        None,
                        EVT_ST2LD_DDR,
                        f"DDR RAW {in_t}",
                    )

        # ── RAW-2: Cross-layer L1 Cascading & Multi-Consumer Shared L1 RAW ──
        raw_conflicts: Dict[Tuple[int, int], Tuple[int, Set[str], Set[str]]] = {}
        for cons_pipe, cons_role, lines in compute_reads:
            if cons_role in tma_ld_writes:
                continue
            for line in lines:
                wr = last_l1_writer_by_line.get(line)
                if wr is None:
                    continue
                wt, wpipe, wrole = wr
                if wpipe == cons_pipe:
                    continue
                k = (wpipe, cons_pipe)
                cur = raw_conflicts.get(k)
                if cur is None:
                    raw_conflicts[k] = (wt, {wrole}, {cons_role})
                elif wt > cur[0]:
                    raw_conflicts[k] = (wt, {wrole}, cur[2] | {cons_role})
                elif wt == cur[0]:
                    raw_conflicts[k] = (cur[0], cur[1] | {wrole}, cur[2] | {cons_role})
                else:
                    raw_conflicts[k] = (cur[0], cur[1], cur[2] | {cons_role})
        for (wpipe, cons_pipe) in sorted(raw_conflicts.keys()):
            wt, wroles, croles = raw_conflicts[(wpipe, cons_pipe)]
            casc_evt = _select_l1_sync_slot(wpipe, cons_pipe, wroles)
            _emit_sync_if_newer(
                wt,
                wpipe,
                "l1_write_end",
                wroles,
                t,
                cons_pipe,
                "l1_read_start",
                croles,
                casc_evt,
                f"L1 RAW {','.join(sorted(croles))}",
            )

        # ── WAR / WAW on TMA_LD writes (WAR-1b ST->LD, WAR-2 MXU/VEC->LD, WAR-3 PPU/VEC->LD) ──
        if tma_ld_writes:
            ld_war: Dict[Tuple[int, int], Tuple[int, str, Set[str], Set[str], Set[int]]] = {}
            for cons_role, lines in tma_ld_writes.items():
                for line in lines:
                    readers = last_readers_by_line.get(line)
                    if readers:
                        for prev_pipe, (pt, prole) in readers.items():
                            if prev_pipe == PipeId.TMA_LD:
                                continue
                            slot = _select_l1_sync_slot(prev_pipe, PipeId.TMA_LD, {prole})
                            k = (prev_pipe, slot)
                            cur = ld_war.get(k)
                            if cur is None:
                                ld_war[k] = (pt, "l1_read_end", {prole}, {cons_role}, {line})
                            elif pt > cur[0]:
                                ld_war[k] = (pt, "l1_read_end", {prole}, cur[3] | {cons_role}, cur[4] | {line})
                            elif pt == cur[0]:
                                ld_war[k] = (cur[0], "l1_read_end", cur[2] | {prole}, cur[3] | {cons_role}, cur[4] | {line})
                            else:
                                ld_war[k] = (cur[0], cur[1], cur[2], cur[3] | {cons_role}, cur[4] | {line})
                    else:
                        wr = last_l1_writer_by_line.get(line)
                        if wr is not None and wr[1] != PipeId.TMA_LD:
                            wt, wpipe, wrole = wr
                            slot = _select_l1_sync_slot(wpipe, PipeId.TMA_LD, {wrole})
                            k = (wpipe, slot)
                            cur = ld_war.get(k)
                            if cur is None:
                                ld_war[k] = (wt, "l1_write_end", {wrole}, {cons_role}, {line})
                            elif wt > cur[0]:
                                ld_war[k] = (wt, "l1_write_end", {wrole}, cur[3] | {cons_role}, cur[4] | {line})
                            else:
                                ld_war[k] = (cur[0], cur[1], cur[2], cur[3] | {cons_role}, cur[4] | {line})

            for (prev_pipe, slot) in sorted(ld_war.keys()):
                prev_t, prev_kind, proles, croles, clines = ld_war[(prev_pipe, slot)]
                _emit_sync_if_newer(
                    prev_t,
                    prev_pipe,
                    prev_kind,
                    proles,
                    t,
                    PipeId.TMA_LD,
                    "l1_write_start",
                    croles,
                    slot,
                    f"WAR->LD {','.join(sorted(croles))}",
                    conflict_lines=clines,
                    include_agu=bool(clines & loaded_ab_lines),
                )

        # ── WAR / WAW on Compute Writes (WAR-1a TMA_ST->PPU/VEC & Multi-Tile Strip Cascading) ──
        for wr_pipe, wr_role, out_lines in compute_writes:
            cw_war: Dict[Tuple[int, int], Tuple[int, str, Set[str]]] = {}
            for line in out_lines:
                readers = last_readers_by_line.get(line)
                if readers:
                    for prev_pipe, (pt, prole) in readers.items():
                        if prev_pipe == wr_pipe:
                            continue
                        slot = _select_l1_sync_slot(prev_pipe, wr_pipe, {prole})
                        k = (prev_pipe, slot)
                        cur = cw_war.get(k)
                        if cur is None:
                            cw_war[k] = (pt, "l1_read_end", {prole})
                        elif pt > cur[0]:
                            cw_war[k] = (pt, "l1_read_end", {prole})
                        elif pt == cur[0]:
                            cw_war[k] = (cur[0], "l1_read_end", cur[2] | {prole})
                else:
                    wr = last_l1_writer_by_line.get(line)
                    if wr is not None and wr[1] != wr_pipe:
                        wt, wpipe, wrole = wr
                        slot = _select_l1_sync_slot(wpipe, wr_pipe, {wrole})
                        k = (wpipe, slot)
                        cur = cw_war.get(k)
                        if cur is None or wt > cur[0]:
                            cw_war[k] = (wt, "l1_write_end", {wrole})

            for (prev_pipe, slot) in sorted(cw_war.keys()):
                prev_t, prev_kind, proles = cw_war[(prev_pipe, slot)]
                _emit_sync_if_newer(
                    prev_t,
                    prev_pipe,
                    prev_kind,
                    proles,
                    t,
                    wr_pipe,
                    "l1_write_start",
                    {wr_role},
                    slot,
                    f"WAR L1_{wr_role}",
                )

        # ── WAR-4: PPU -> MXU per ACC_BANK0/1 reuse (hints 9 / 10) ──
        if is_gemm:
            b = spec.acc_bank_id
            if b in last_acc_ppu:
                prev_t = last_acc_ppu[b]
                evt_acc = EVT_PPU2MXU_ACC0 if b == 0 else EVT_PPU2MXU_ACC1
                _emit_sync_if_newer(
                    prev_t,
                    PipeId.PPU,
                    "l1_write_end",
                    {"out"},
                    t,
                    PipeId.MXU,
                    "l1_read_start",
                    {"a", "b"},
                    evt_acc,
                    f"WAR ACC{b}",
                )
            last_acc_ppu[b] = t

        # ── Phase 2A-2 LUT_SRAM 8-Bank Bidirectional RAW-LUT / WAR-LUT Sync (3.2c LLD §3.2.4) ──
        cur_ops = norm_ops[t]
        tile_lut_load_idxs: Dict[int, List[int]] = {}
        tile_lut_sfu_idxs: Dict[int, List[int]] = {}
        for op_i, op in enumerate(cur_ops):
            b_ld = _lut_bank_of_tma_load(op)
            if b_ld is not None:
                tile_lut_load_idxs.setdefault(b_ld, []).append(op_i)
            b_sfu = _lut_bank_of_vec_sfu(op)
            if b_sfu is not None:
                tile_lut_sfu_idxs.setdefault(b_sfu, []).append(op_i)

        # 1) Consume explicit TileSpec.lut_sync_edges (validated against LutSyncEdge contract)
        for edge in spec.lut_sync_edges:
            edge.validate()
            b = edge.lut_bank_id
            if edge.kind == "WAR_LUT":
                prev_t = edge.producer_tile_idx if edge.producer_tile_idx >= 0 else (
                    last_lut_reader[b][0] if b in last_lut_reader else -1
                )
                cons_t = edge.consumer_tile_idx if edge.consumer_tile_idx >= 0 else t
                if 0 <= prev_t < len(norm_ops) and 0 <= cons_t < len(norm_ops):
                    p_idx = (
                        last_lut_reader[b][1]
                        if (b in last_lut_reader and last_lut_reader[b][0] == prev_t)
                        else _find_lut_sfu_idx(norm_ops[prev_t], b, first=False)
                    )
                    c_idx = _find_lut_load_idx(norm_ops[cons_t], b, first=True)
                    _emit_lut_sync_edge(
                        "WAR_LUT", b, prev_t, p_idx, cons_t, c_idx, f"WAR-LUT bank{b} {edge.lut_const_id}"
                    )
            elif edge.kind == "RAW_LUT":
                prod_t = edge.producer_tile_idx if edge.producer_tile_idx >= 0 else (
                    t if b in tile_lut_load_idxs else (last_lut_writer[b][0] if b in last_lut_writer else -1)
                )
                cons_t = edge.consumer_tile_idx if edge.consumer_tile_idx >= 0 else t
                if 0 <= prod_t < len(norm_ops) and 0 <= cons_t < len(norm_ops):
                    p_idx = (
                        tile_lut_load_idxs[b][-1]
                        if (prod_t == t and b in tile_lut_load_idxs)
                        else (
                            last_lut_writer[b][1]
                            if (b in last_lut_writer and last_lut_writer[b][0] == prod_t)
                            else _find_lut_load_idx(norm_ops[prod_t], b, first=False)
                        )
                    )
                    c_idx = _find_lut_sfu_idx(norm_ops[cons_t], b, first=True)
                    _emit_lut_sync_edge(
                        "RAW_LUT", b, prod_t, p_idx, cons_t, c_idx, f"RAW-LUT bank{b} {edge.lut_const_id}"
                    )

        # 2) Ledger-driven LUT_SRAM bidirectional sync (closes any bank load/read/eviction in exact op order)
        for op_i, op in enumerate(cur_ops):
            b_ld = _lut_bank_of_tma_load(op)
            if b_ld is not None:
                if b_ld in last_lut_reader:
                    prev_t, prev_sfu_idx = last_lut_reader[b_ld]
                    _emit_lut_sync_edge(
                        "WAR_LUT", b_ld, prev_t, prev_sfu_idx, t, op_i, f"WAR-LUT bank{b_ld}"
                    )
                last_lut_writer[b_ld] = (t, op_i)
                last_lut_reader.pop(b_ld, None)
            b_sfu = _lut_bank_of_vec_sfu(op)
            if b_sfu is not None:
                if b_sfu in last_lut_writer:
                    wt, w_idx = last_lut_writer[b_sfu]
                    _emit_lut_sync_edge(
                        "RAW_LUT", b_sfu, wt, w_idx, t, op_i, f"RAW-LUT bank{b_sfu}"
                    )
                last_lut_reader[b_sfu] = (t, op_i)

        # ── Update line-granular state in exact intra-tile execution order ──
        for role, lines in tma_ld_writes.items():
            for line in lines:
                last_l1_writer_by_line[line] = (t, PipeId.TMA_LD, role)
                last_readers_by_line.pop(line, None)
        for rd_pipe, role, _lines in compute_reads:
            if role in tma_ld_writes and rd_pipe != PipeId.TMA_LD:
                intra_slot = _select_l1_sync_slot(PipeId.TMA_LD, rd_pipe, {role})
                key = (PipeId.TMA_LD, rd_pipe, intra_slot)
                if t > last_synced.get(key, -1):
                    last_synced[key] = t

        for rd_pipe, role, lines in compute_reads:
            for line in lines:
                last_readers_by_line.setdefault(line, {})[rd_pipe] = (t, role)

        has_mxu_read = any(rp == PipeId.MXU for rp, _, _ in compute_reads)
        has_ppu_write = any(wp == PipeId.PPU for wp, _, _ in compute_writes)
        if has_mxu_read and has_ppu_write:
            mxu_ppu_key = (PipeId.MXU, PipeId.PPU, EVT_ST2PPU)
            if t > last_synced.get(mxu_ppu_key, -1):
                last_synced[mxu_ppu_key] = t
        for wr_pipe, role, lines in compute_writes:
            for line in lines:
                last_l1_writer_by_line[line] = (t, wr_pipe, role)
                last_readers_by_line.pop(line, None)

        for role, lines in tma_st_reads:
            for line in lines:
                last_readers_by_line.setdefault(line, {})[PipeId.TMA_ST] = (t, role)
        if out_to_ddr and out_tensor and spec.ext_base_ids.get("out") == 1:
            ddr_writers.setdefault(out_tensor, []).append(t)

    # ── Build per-tile tagged streams (tagging both intra-tile virtual/legacy slots and inter-tile edges) ──
    base_hints: Dict[Any, Optional[int]] = dict(inter_hints)
    base_wmax: Dict[Any, int] = dict(inter_wmax)
    tile_tagged: List[List[_TaggedOp]] = []

    for t, (ops, spec) in enumerate(zip(norm_ops, tiles)):
        ex = spec.extra or {}
        is_virtual = bool(ex.get("virtual_events", False)) or (ex.get("events") == "virtual")
        local_wmax_cache: Dict[int, int] = {}
        bmap = before_ins[t]
        amap = after_ins[t]
        t_list: List[_TaggedOp] = []
        for idx, op in enumerate(ops):
            if idx in bmap:
                t_list.extend(bmap[idx])
            if op.mnemonic in ("SET_EVENT", "WAIT_EVENT"):
                bits = _extract_mask_bits(op.dst)
                cids: List[Any] = []
                for s in bits:
                    cid = ("intra", t, s)
                    if cid not in base_hints:
                        base_hints[cid] = None if is_virtual else s
                    if cid not in base_wmax:
                        if s not in local_wmax_cache:
                            local_wmax_cache[s] = _estimate_intra_channel_wmax(ops, s)
                        base_wmax[cid] = local_wmax_cache[s]
                    cids.append(cid)
                t_list.append(_TaggedOp(op, t, tuple(cids)))
            else:
                t_list.append(_TaggedOp(op, t, ()))
            if idx in amap:
                t_list.extend(amap[idx])
        tile_tagged.append(t_list)

    # ── SW-ECO-01 Full 16-Slot Interference-Graph Coloring with Loop-Exterior Barrier Backtracking ──
    barriers: Dict[int, Tuple[int, int]] = {}  # cut_tile -> (barrier_seq, start_pipe)
    barrier_seq = 0
    num_tiles = len(tile_tagged)

    while True:
        flat_tagged: List[_TaggedOp] = []
        cur_hints = dict(base_hints)
        cur_wmax = dict(base_wmax)
        for t in range(num_tiles):
            if t in barriers:
                b_seq, b_pipe = barriers[t]
                b_ops, b_h, b_w = _build_serializing_barrier_ops(t, b_seq, b_pipe)
                flat_tagged.extend(b_ops)
                cur_hints.update(b_h)
                cur_wmax.update(b_w)
            flat_tagged.extend(tile_tagged[t])

        ok, color_map, fail_tile, first_16th_tile, start_pipe = _color_tagged_stream(
            flat_tagged, cur_hints, cur_wmax, use_hints=True
        )
        if ok:
            break

        # Backtrack to nearest loop_depth == 0 tile boundary before full 16-slot saturation
        cut_tile: Optional[int] = None
        if (
            first_16th_tile is not None
            and fail_tile is not None
            and 0 < first_16th_tile <= fail_tile
            and first_16th_tile not in barriers
        ):
            cut_tile = first_16th_tile
        elif fail_tile is not None:
            for cand in range(fail_tile, 0, -1):
                if cand not in barriers:
                    cut_tile = cand
                    break
        if cut_tile is None:
            for cand in range(1, num_tiles):
                if cand not in barriers:
                    cut_tile = cand
                    break
        if cut_tile is None:
            raise CompilerError(
                "E_CG_EVT_OVF",
                "codegen",
                f"SW-ECO-01 event coloring exceeded 16 physical slots with no available cut boundary (tile={fail_tile})",
            )
        barriers[cut_tile] = (barrier_seq, start_pipe)
        barrier_seq += 1

    # Rewrite SET_EVENT / WAIT_EVENT bitmasks with colored physical slots in 0..15
    combined: List[KernelOp] = []
    for item in flat_tagged:
        op = item.op
        if op.mnemonic in ("SET_EVENT", "WAIT_EVENT") and item.channel_ids:
            new_mask = 0
            for cid in item.channel_ids:
                new_mask |= 1 << color_map[cid]
            if new_mask != op.dst:
                op = KernelOp(
                    mnemonic=op.mnemonic,
                    flags=dict(op.flags),
                    dst=new_mask,
                    src0=op.src0,
                    src1=op.src1,
                    imm48=op.imm48,
                    csr_id=op.csr_id,
                    comment=op.comment,
                )
        combined.append(op)

    if append_halt:
        combined.append(halt_op(notify_host=1, completion_code=0, comment="Subgraph HALT"))
    return combined
