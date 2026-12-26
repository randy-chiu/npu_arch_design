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

from bisect import bisect_left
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
_COMPUTE_READ_PIPES = frozenset({"MXU", "PPU", "VEC", "TMA_LD"})
_COMPUTE_WRITE_PIPES = frozenset({"PPU", "VEC", "TMA_ST"})
_TMA_LD_MNEMS = ("TMA_LOAD_2D", "TMA_LOAD_IM2COL", "TMA_RESIZE")
_TMA_ST_MNEMS = ("TMA_STORE_2D", "TMA_COPY_L1")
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
    if role.startswith("in_"):
        return bool(ex.get("inputs_in_l1", False))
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

    seg_ops = ops if ops is not None else (seg.ops if seg is not None else ())
    if ops is not None and len(seg_ops) == 0:
        return tma_ld_writes, compute_reads, compute_writes, tma_st_reads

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
        written_roles: Set[str] = set()

        # Pass 1: Collect all L1 writers in this tile (TMA_LD, PPU, VEC, TMA_ST/TMA_COPY_L1)
        for a in seg.anchors:
            sl = spec.l1_bufs.get(a.role)
            if sl is None:
                continue
            if a.kind == "l1_write_start" and a.pipe == "TMA_LD":
                if a.role not in seen_ld:
                    seen_ld.add(a.role)
                    written_roles.add(a.role)
                    tma_ld_writes[a.role] = _slice_lines(sl)
            elif a.kind == "l1_write_start" and a.pipe in _COMPUTE_WRITE_PIPES:
                pid = _ANCHOR_PIPE_TO_ID[a.pipe]
                key = (pid, a.role)
                if key not in seen_cw:
                    seen_cw.add(key)
                    seen_cw_roles.add(a.role)
                    written_roles.add(a.role)
                    compute_writes.append((pid, a.role, _slice_lines(sl)))

        # Pass 2: Collect all L1 readers.
        # TMA_ST reads of roles NOT written in this tile (e.g., Concat Mode B TMA_COPY_L1 reading
        # L1-resident in_0/in_1, or Mode C strided TMA_STORE_2D reading L1-resident inputs) belong to
        # Phase-2 `compute_reads` so cross-tile RAW-2 syncs them; TMA_ST reads of roles written in
        # this tile (e.g., post-write TMA_STORE_2D of `out`) belong to Phase-4 `tma_st_reads`.
        for a in seg.anchors:
            sl = spec.l1_bufs.get(a.role)
            if sl is None:
                continue
            if a.kind == "l1_read_start" and a.pipe in _COMPUTE_READ_PIPES:
                pid = _ANCHOR_PIPE_TO_ID[a.pipe]
                key = (pid, a.role)
                if key not in seen_cr:
                    seen_cr.add(key)
                    seen_cr_roles.add(a.role)
                    compute_reads.append((pid, a.role, _slice_lines(sl)))
            elif a.kind == "l1_read_start" and a.pipe == "TMA_ST":
                if a.role in written_roles:
                    if a.role not in seen_st:
                        seen_st.add(a.role)
                        tma_st_reads.append((a.role, _slice_lines(sl)))
                else:
                    key = (PipeId.TMA_ST, a.role)
                    if key not in seen_cr:
                        seen_cr.add(key)
                        seen_cr_roles.add(a.role)
                        seen_st.add(a.role)
                        compute_reads.append((PipeId.TMA_ST, a.role, _slice_lines(sl)))

        # Supplement any roles in spec.l1_bufs omitted by partial SyncAnchors (e.g., Conv2D aux bias/scale/zp/res)
        tma_ld_dsts: Set[int] = {
            op.dst for op in seg_ops if op.mnemonic in _TMA_LD_MNEMS
        }
        has_agu_ld = any(AGU_ALIAS_BASE <= d <= AGU_ALIAS_END for d in tma_ld_dsts)
        has_ppu = any(op.mnemonic == "PPU_STORE" for op in seg_ops)
        has_vec = any(op.mnemonic in _VEC_MNEMS for op in seg_ops)
        has_copy_l1 = any(op.mnemonic == "TMA_COPY_L1" for op in seg_ops)
        has_tma_st_2d = any(op.mnemonic == "TMA_STORE_2D" for op in seg_ops)
        for role, sl in spec.l1_bufs.items():
            lines = _slice_lines(sl)
            if role == "out":
                if "out" not in seen_cw_roles and "out" not in seen_ld and (has_ppu or has_vec or has_copy_l1):
                    eff_wr = PipeId.PPU if has_ppu else (PipeId.VEC if has_vec else PipeId.TMA_ST)
                    seen_cw_roles.add("out")
                    compute_writes.append((eff_wr, "out", lines))
                if out_to_ddr and "out" not in seen_st and has_tma_st_2d:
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
                if role not in seen_cr_roles and role not in seen_st:
                    if is_gemm:
                        rd_pipe = PipeId.MXU if role in ("a", "b") else (PipeId.PPU if has_ppu else aux_pipe)
                    else:
                        rd_pipe = ab_pipe if role in ("a", "b") else aux_pipe
                    seen_cr_roles.add(role)
                    compute_reads.append((rd_pipe, role, lines))
        return tma_ld_writes, compute_reads, compute_writes, tma_st_reads

    # Legacy fallback when kernel only implements emit() without explicit SyncAnchors
    has_copy_l1 = any(op.mnemonic == "TMA_COPY_L1" for op in seg_ops)
    has_resize = any(op.mnemonic == "TMA_RESIZE" for op in seg_ops)
    has_ppu_or_vec = any(op.mnemonic == "PPU_STORE" or op.mnemonic in _VEC_MNEMS for op in seg_ops)
    for role, sl in spec.l1_bufs.items():
        lines = _slice_lines(sl)
        if role == "out":
            if has_resize and not has_ppu_or_vec:
                tma_ld_writes[role] = lines
            elif has_copy_l1 and not has_ppu_or_vec:
                compute_writes.append((PipeId.TMA_ST, role, lines))
            else:
                compute_writes.append((wr_pipe, role, lines))
            if out_to_ddr:
                tma_st_reads.append((role, lines))
        else:
            if not _is_role_already_loaded(spec, role, tb_map):
                tma_ld_writes[role] = lines
            if has_resize and not has_ppu_or_vec:
                rd_pipe = PipeId.TMA_LD
            elif has_copy_l1 and not has_ppu_or_vec:
                rd_pipe = PipeId.TMA_ST
            else:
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
    max_steps = max(4096, n * 16)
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
    node_pipe: List[int] = []
    node_seq: List[int] = []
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

        sync_idx = len(node_pipe)
        node_pipe.append(pipe)
        if 0 <= pipe < 5:
            node_seq.append(len(pipe_sync_idxs[pipe]))
            pipe_sync_idxs[pipe].append(sync_idx)
            if not is_set:
                pipe_wait_idxs[pipe].append(sync_idx)
        else:
            node_seq.append(-1)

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
    num_sync = len(node_pipe)
    preds: List[List[int]] = [[] for _ in range(num_sync)]
    for p in range(5):
        seq = pipe_sync_idxs[p]
        for k in range(1, len(seq)):
            preds[seq[k]].append(seq[k - 1])

    for ch in channels.values():
        if ch.in_skippable_loop:
            continue
        if len(ch.set_sync_idxs) == 1 and len(ch.wait_sync_idxs) == 1:
            s_i = ch.set_sync_idxs[0]
            w_i = ch.wait_sync_idxs[0]
            if s_i < w_i:
                preds[w_i].append(s_i)
        elif len(ch.src_pipes) > 1 and len(ch.dst_pipes) == 1 and ch.wait_sync_idxs:
            # Multi-producer fan-in barrier: all producer SETs must complete before the final WAIT retires
            last_w = ch.wait_sync_idxs[-1]
            for s_i in ch.set_sync_idxs:
                if s_i < last_w:
                    preds[last_w].append(s_i)
        else:
            # 1:1 FIFO pairing for multi-pair intra-tile channels (e.g. K-loop double buffering)
            for s_i, w_i in zip(ch.set_sync_idxs, ch.wait_sync_idxs):
                if s_i < w_i:
                    preds[w_i].append(s_i)

    # O(5 * M) 5-pipe Vector Clock transitive closure:
    # For any u, v on hardware pipes 0..4, (u ->+ v) iff (u < v and vc[v][node_pipe[u]] >= node_seq[u]).
    all_std_pipes = all(0 <= p < 5 for p in node_pipe)
    vc0 = [-1] * num_sync
    vc1 = [-1] * num_sync
    vc2 = [-1] * num_sync
    vc3 = [-1] * num_sync
    vc4 = [-1] * num_sync
    reach_fallback: Optional[List[int]] = None

    if all_std_pipes:
        for u in range(num_sync):
            v0 = v1 = v2 = v3 = v4 = -1
            p = node_pipe[u]
            s = node_seq[u]
            if p == 0:
                v0 = s
            elif p == 1:
                v1 = s
            elif p == 2:
                v2 = s
            elif p == 3:
                v3 = s
            else:
                v4 = s
            for pr in preds[u]:
                pv = vc0[pr]
                if pv > v0:
                    v0 = pv
                pv = vc1[pr]
                if pv > v1:
                    v1 = pv
                pv = vc2[pr]
                if pv > v2:
                    v2 = pv
                pv = vc3[pr]
                if pv > v3:
                    v3 = pv
                pv = vc4[pr]
                if pv > v4:
                    v4 = pv
            vc0[u] = v0
            vc1[u] = v1
            vc2[u] = v2
            vc3[u] = v3
            vc4[u] = v4
    else:
        # Rare synthetic-pipe fallback (pipes outside 0..4)
        adj_fb: List[List[int]] = [[] for _ in range(num_sync)]
        for v_i, pr_list in enumerate(preds):
            for u_i in pr_list:
                adj_fb[u_i].append(v_i)
        reach_fallback = [0] * num_sync
        for u in range(num_sync - 1, -1, -1):
            bits = 0
            for v in adj_fb[u]:
                bits |= (1 << v) | reach_fallback[v]
            reach_fallback[u] = bits

    @dataclass
    class _FastCh:
        cid: Any
        w_max: int
        hint_slot: Optional[int]
        outer_loop: Optional[Tuple[int, int]]
        first_tile: int
        order_tie: int
        first_set: int
        first_wait: int
        last_wait: int
        eff_set_lo: int
        eff_set_hi: int
        eff_wait_lo: int
        eff_wait_hi: int
        max_pos_end: int
        single_src_pipe: int
        single_dst_pipe: int
        min_src_pipe: int
        min_dst_pipe: int
        valid_hw: bool
        min_set_sync: int
        max_wait_sync: int
        wait_req: Tuple[Tuple[int, int], ...]
        min_set_vc: Tuple[int, int, int, int, int]
        has_all_guards: bool
        guard_min_sync: int
        guard_min_vc: Tuple[int, int, int, int, int]
        raw: _SyncChannel

    fast_channels: List[_FastCh] = []
    for ch in channels.values():
        fs = ch.first_set
        ls = ch.last_set
        fw = ch.first_wait
        lw = ch.last_wait
        ol = ch.outer_loop
        eff_sl = min(fs, ol[0]) if (ol is not None and fs >= 0) else fs
        eff_sh = max(ls, ol[1]) if (ol is not None and ls >= 0) else ls
        eff_wl = min(fw, ol[0]) if (ol is not None and fw >= 0) else fw
        eff_wh = max(lw, ol[1]) if (ol is not None and lw >= 0) else lw
        max_pe = max(ls, lw, ol[1] if ol is not None else -1)

        sp = next(iter(ch.src_pipes)) if len(ch.src_pipes) == 1 else -1
        dp = next(iter(ch.dst_pipes)) if len(ch.dst_pipes) == 1 else -1
        if not (0 <= sp < 5):
            sp = -1
        if not (0 <= dp < 5):
            dp = -1

        valid_hw = bool(ch.set_sync_idxs and ch.wait_sync_idxs)
        min_ss = min(ch.set_sync_idxs) if ch.set_sync_idxs else -1
        max_ws = max(ch.wait_sync_idxs) if ch.wait_sync_idxs else -1
        min_ws = min(ch.wait_sync_idxs) if ch.wait_sync_idxs else -1

        wait_req_list: List[Tuple[int, int]] = []
        min_set_vc = (-1, -1, -1, -1, -1)
        has_guards = False
        guard_min_sync = -1
        guard_min_vc = (-1, -1, -1, -1, -1)

        if all_std_pipes and valid_hw:
            req_by_p: Dict[int, int] = {}
            for w_i in ch.wait_sync_idxs:
                wp = node_pipe[w_i]
                ws_seq = node_seq[w_i]
                if ws_seq > req_by_p.get(wp, -1):
                    req_by_p[wp] = ws_seq
            wait_req_list = list(req_by_p.items())

            s_idxs = ch.set_sync_idxs
            if len(s_idxs) == 1:
                si = s_idxs[0]
                min_set_vc = (vc0[si], vc1[si], vc2[si], vc3[si], vc4[si])
            else:
                min_set_vc = (
                    min(vc0[si] for si in s_idxs),
                    min(vc1[si] for si in s_idxs),
                    min(vc2[si] for si in s_idxs),
                    min(vc3[si] for si in s_idxs),
                    min(vc4[si] for si in s_idxs),
                )

            # Precompute latest WAIT_EVENT guard strictly before min_ws on each dst_pipe via O(log M) bisect:
            # Because pipe_wait_idxs[d] is a FIFO chain, VC is monotonic along it, so checking the largest
            # w_guard < min_ws is 100% equivalent to checking all w_guard < min_ws!
            guards: List[int] = []
            ok_g = True
            for d in ch.dst_pipes:
                if not (0 <= d < 5):
                    ok_g = False
                    break
                dw = pipe_wait_idxs[d]
                idx = bisect_left(dw, min_ws) - 1
                if idx < 0:
                    ok_g = False
                    break
                guards.append(dw[idx])
            if ok_g and guards:
                has_guards = True
                if len(guards) == 1:
                    gi = guards[0]
                    guard_min_sync = gi
                    guard_min_vc = (vc0[gi], vc1[gi], vc2[gi], vc3[gi], vc4[gi])
                else:
                    guard_min_sync = min(guards)
                    guard_min_vc = (
                        min(vc0[gi] for gi in guards),
                        min(vc1[gi] for gi in guards),
                        min(vc2[gi] for gi in guards),
                        min(vc3[gi] for gi in guards),
                        min(vc4[gi] for gi in guards),
                    )

        fast_channels.append(
            _FastCh(
                cid=ch.cid,
                w_max=ch.w_max,
                hint_slot=ch.hint_slot,
                outer_loop=ol,
                first_tile=ch.first_tile,
                order_tie=ch.order_tie,
                first_set=fs,
                first_wait=fw,
                last_wait=lw,
                eff_set_lo=eff_sl,
                eff_set_hi=eff_sh,
                eff_wait_lo=eff_wl,
                eff_wait_hi=eff_wh,
                max_pos_end=max_pe,
                single_src_pipe=sp,
                single_dst_pipe=dp,
                min_src_pipe=min(ch.src_pipes) if ch.src_pipes else 9,
                min_dst_pipe=min(ch.dst_pipes) if ch.dst_pipes else 9,
                valid_hw=valid_hw,
                min_set_sync=min_ss,
                max_wait_sync=max_ws,
                wait_req=tuple(wait_req_list),
                min_set_vc=min_set_vc,
                has_all_guards=has_guards,
                guard_min_sync=guard_min_sync,
                guard_min_vc=guard_min_vc,
                raw=ch,
            )
        )

    if all_std_pipes:
        def _ordered_strictly_no_theft(first: _FastCh, second: _FastCh) -> bool:
            if first.max_wait_sync >= second.min_set_sync:
                return False
            svc = second.min_set_vc
            for p, req in first.wait_req:
                if svc[p] < req:
                    return False
            if first.single_dst_pipe >= 0 and first.single_dst_pipe == second.single_dst_pipe:
                return first.last_wait < second.first_wait
            if not second.has_all_guards or first.max_wait_sync >= second.guard_min_sync:
                return False
            gvc = second.guard_min_vc
            for p, req in first.wait_req:
                if gvc[p] < req:
                    return False
            return True
    else:
        assert reach_fallback is not None
        rf = reach_fallback

        def _ordered_strictly_no_theft(first: _FastCh, second: _FastCh) -> bool:
            f_raw = first.raw
            s_raw = second.raw
            if not all((rf[w] >> s) & 1 for w in f_raw.wait_sync_idxs for s in s_raw.set_sync_idxs):
                return False
            if len(f_raw.dst_pipes) == 1 and f_raw.dst_pipes == s_raw.dst_pipes:
                return first.last_wait < second.first_wait
            for dp in s_raw.dst_pipes:
                if not (0 <= dp < 5):
                    return False
                dp_waits = pipe_wait_idxs[dp]
                first_sec_w = min(s_raw.wait_sync_idxs)
                idx = bisect_left(dp_waits, first_sec_w) - 1
                if idx < 0:
                    return False
                w_guard = dp_waits[idx]
                if not all((rf[fw] >> w_guard) & 1 for fw in f_raw.wait_sync_idxs):
                    return False
            return True

    def _cond_a(u: _FastCh, v: _FastCh) -> bool:
        if same_op_pairs and (u.cid, v.cid) in same_op_pairs:
            return False
        if u.outer_loop is not None and u.outer_loop == v.outer_loop:
            return False
        if not u.valid_hw or not v.valid_hw:
            return False
        return _ordered_strictly_no_theft(u, v) or _ordered_strictly_no_theft(v, u)

    def _cond_b(u: _FastCh, v: _FastCh) -> bool:
        if same_op_pairs and (u.cid, v.cid) in same_op_pairs:
            return False
        if u.outer_loop is not None and u.outer_loop == v.outer_loop:
            return False
        if u.single_src_pipe < 0 or u.single_dst_pipe < 0:
            return False
        if u.single_src_pipe != v.single_src_pipe or u.single_dst_pipe != v.single_dst_pipe:
            return False
        if u.eff_set_hi < v.eff_set_lo and u.eff_wait_hi < v.eff_wait_lo:
            return True
        if v.eff_set_hi < u.eff_set_lo and v.eff_wait_hi < u.eff_wait_lo:
            return True
        return False

    # Deterministic total ordering: (first_set, first_wait, src_pipe, dst_pipe, order_tie)
    ordered = sorted(
        fast_channels,
        key=lambda c: (
            c.first_set,
            c.first_wait,
            c.min_src_pipe,
            c.min_dst_pipe,
            c.order_tie,
        ),
    )

    # Exact per-slot frontier compression: safe whenever all valid channels have first_set <= first_wait
    # (100% of forward sync graphs). Any older member `m` on the same dst_pipe strictly ordered before
    # newly placed `ch` with `m.max_pos_end < ch.first_set` is transitively guaranteed to satisfy
    # Condition A with every future channel compatible with `ch`, keeping per-slot active sets O(1).
    can_compress = all_std_pipes and not any(
        c.valid_hw and c.first_wait < c.first_set for c in ordered
    )
    active_members: List[List[_FastCh]] = [[] for _ in range(_NUM_EVENT_SLOTS)]
    retired_overlap: Dict[Any, int] = {}
    assigned: Dict[Any, int] = {}
    used_colors: Set[int] = set()
    tile_at_color_count: Dict[int, int] = {}
    all_slots = tuple(range(_NUM_EVENT_SLOTS))

    for ch in ordered:
        h = ch.hint_slot
        if h is not None and 0 <= h < _NUM_EVENT_SLOTS:
            candidates = (h,) + tuple(s for s in all_slots if s != h)
        else:
            candidates = all_slots

        chosen: Optional[int] = None
        for slot in candidates:
            members = active_members[slot]
            conflict = False
            overlapping: List[_FastCh] = []
            overlap_u = ch.w_max
            # Walk newest-first to fail fast on live conflicts
            for m in reversed(members):
                if _cond_a(ch, m):
                    continue
                if not _cond_b(ch, m):
                    conflict = True
                    break
                overlapping.append(m)
                overlap_u += m.w_max
                if overlap_u > _MAX_EVENT_TOKENS:
                    conflict = True
                    break
            if conflict:
                continue

            # Enforce <= 15 concurrent in-flight tokens across overlapping Condition-B peers
            if overlapping:
                cap_ok = True
                for m in overlapping:
                    overlap_m = m.w_max + ch.w_max + retired_overlap.get(m.cid, 0)
                    for w in members:
                        if w is not m and not _cond_a(m, w):
                            overlap_m += w.w_max
                            if overlap_m > _MAX_EVENT_TOKENS:
                                cap_ok = False
                                break
                    if not cap_ok:
                        break
                if not cap_ok:
                    continue

            chosen = slot
            break

        if chosen is None:
            # Find where the live 16-slot clique around ch.first_tile first exceeded 11 live slots
            slot_latest = sorted(
                max(m.first_tile for m in active_members[s])
                for s in range(_NUM_EVENT_SLOTS)
                if active_members[s]
            )
            cut_hint: Optional[int] = None
            for cand_t in reversed(slot_latest[:12]):
                if 0 < cand_t < ch.first_tile:
                    cut_hint = cand_t
                    break
            if cut_hint is None:
                cut_hint = tile_at_color_count.get(12) or tile_at_color_count.get(16)
            return False, {}, ch.first_tile, cut_hint, 0

        assigned[ch.cid] = chosen
        members = active_members[chosen]
        if can_compress and ch.valid_hw and ch.single_dst_pipe >= 0 and members:
            ch_dp = ch.single_dst_pipe
            ch_fs = ch.first_set
            kept: List[_FastCh] = []
            retired_now: List[_FastCh] = []
            for m in members:
                if (
                    m.valid_hw
                    and m.single_dst_pipe == ch_dp
                    and m.max_pos_end < ch_fs
                    and _ordered_strictly_no_theft(m, ch)
                ):
                    retired_now.append(m)
                else:
                    kept.append(m)
            if retired_now:
                for r in retired_now:
                    for w in kept:
                        if not _cond_a(r, w):
                            retired_overlap[w.cid] = retired_overlap.get(w.cid, 0) + r.w_max
                kept.append(ch)
                active_members[chosen] = kept
            else:
                members.append(ch)
        else:
            members.append(ch)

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

    def _eff_before_idx(t_idx: int, op_idx: int) -> int:
        span = outer_loops[t_idx][op_idx]
        return span[0] if span is not None else op_idx

    def _eff_after_idx(t_idx: int, op_idx: int) -> int:
        span = outer_loops[t_idx][op_idx]
        return span[1] if span is not None else op_idx

    def _add_before(t_idx: int, op_idx: int, tagged: _TaggedOp) -> None:
        target_idx = _eff_before_idx(t_idx, op_idx)
        before_ins[t_idx].setdefault(target_idx, []).append(tagged)

    def _add_after(t_idx: int, op_idx: int, tagged: _TaggedOp) -> None:
        target_idx = _eff_after_idx(t_idx, op_idx)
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
            if kind == "l1_read_end":
                found = _find_op_idx(ops, ("TMA_RESIZE",), first=False)
                if found >= 0:
                    return found
            return _find_op_idx(ops, _TMA_LD_MNEMS, first=False)
        if pipe_id == PipeId.TMA_ST:
            if kind == "l1_write_end":
                found = _find_op_idx(ops, ("TMA_COPY_L1",), first=False)
                if found >= 0:
                    return found
            elif kind == "l1_read_end" and roles == {"out"}:
                found = _find_op_idx(ops, ("TMA_STORE_2D",), first=False)
                if found >= 0:
                    return found
            return _find_op_idx(ops, _TMA_ST_MNEMS, first=False)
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
            if kind == "l1_read_start":
                found = _find_op_idx(ops, ("TMA_RESIZE",), first=True)
                if found >= 0:
                    return found
            return _find_op_idx(ops, _TMA_LD_MNEMS, first=True)
        if pipe_id == PipeId.TMA_ST:
            if kind == "l1_write_start":
                found = _find_op_idx(ops, ("TMA_COPY_L1",), first=True)
                if found >= 0:
                    return found
            elif kind == "l1_read_start" and roles == {"out"}:
                found = _find_op_idx(ops, ("TMA_STORE_2D",), first=True)
                if found >= 0:
                    return found
            return _find_op_idx(ops, _TMA_ST_MNEMS, first=True)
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
    # Exact direct + transitive 5x5 FIFO Happens-Before Vector Clock across hardware pipes 0..4:
    # - max_prev_prod[(p, c)] = max direct (prod_t, eff_prod_op) synced on (p, c) in earlier tiles < t
    # - pipe_vc[c][p] = max transitive (prod_t, eff_prod_op) guaranteed to happen-before tile `t` on `c`
    # - cur_tile_syncs[(p, c)] = [(prod_t, eff_prod_op, eff_cons_op)] already synced in current tile t
    max_prev_prod: Dict[Tuple[int, int], Tuple[int, int]] = {}
    pipe_vc: List[List[Tuple[int, int]]] = [[(-1, -1)] * 5 for _ in range(5)]
    cur_tile_syncs: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    tile_start_vc: List[List[Tuple[Tuple[int, int], ...]]] = []
    tile_end_vc: List[List[Tuple[Tuple[int, int], ...]]] = []
    tile_pipe_last_op: List[List[int]] = []

    def _op_pipe_id(op: KernelOp) -> int:
        m = op.mnemonic
        if m in _TMA_LD_MNEMS:
            return PipeId.TMA_LD
        if m in _TMA_ST_MNEMS:
            return PipeId.TMA_ST
        if m == "MXU_GEMM":
            return PipeId.MXU
        if m == "PPU_STORE":
            return PipeId.PPU
        if m in _VEC_MNEMS:
            return PipeId.VEC
        return -1

    def _absorb_vc(dst_vec: List[Tuple[int, int]], src_vec: Sequence[Tuple[int, int]]) -> None:
        for k in range(5):
            if src_vec[k] > dst_vec[k]:
                dst_vec[k] = src_vec[k]

    def _propagate_edge_to_vc(
        dst_vec: List[Tuple[int, int]],
        prod_pipe: int,
        prod_t: int,
        eff_p: int,
    ) -> None:
        if not (0 <= prod_pipe < 5):
            return
        pos_p = (prod_t, eff_p)
        if pos_p > dst_vec[prod_pipe]:
            dst_vec[prod_pipe] = pos_p
        if 0 <= prod_t < len(tile_start_vc):
            _absorb_vc(dst_vec, tile_start_vc[prod_t][prod_pipe])
            if prod_t < len(tile_end_vc) and eff_p >= tile_pipe_last_op[prod_t][prod_pipe]:
                _absorb_vc(dst_vec, tile_end_vc[prod_t][prod_pipe])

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
        *,
        cur_t: int = -1,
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

        eff_p = _eff_after_idx(prod_t, prod_op_idx)
        eff_c = _eff_before_idx(cons_t, cons_op_idx)
        pipe_pair = (prod_pipe, cons_pipe)
        if prod_t < cons_t and cons_t == cur_t:
            if (prod_t, eff_p) <= pipe_vc[cons_pipe][prod_pipe]:
                return
            if any(
                (prod_t, eff_p) <= (pt, po) and co <= eff_c
                for pt, po, co in cur_tile_syncs.get(pipe_pair, ())
            ):
                return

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
        if prod_t < cons_t and cons_t == cur_t:
            cur_tile_syncs.setdefault(pipe_pair, []).append((prod_t, eff_p, eff_c))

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
        eff_p = _eff_after_idx(prod_t, prod_op_idx)
        eff_c = _eff_before_idx(cons_t, cons_op_idx)
        pipe_pair = (prod_pipe, cons_pipe)
        if (prod_t, eff_p) <= max_prev_prod.get(pipe_pair, (-1, -1)):
            return
        if (
            cons_t - prod_t > 2
            and 0 <= prod_pipe < 5
            and 0 <= cons_pipe < 5
            and (prod_t, eff_p) <= pipe_vc[cons_pipe][prod_pipe]
        ):
            return
        if any(
            (prod_t, eff_p) <= (pt, po) and co <= eff_c
            for pt, po, co in cur_tile_syncs.get(pipe_pair, ())
        ):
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
        cur_tile_syncs.setdefault(pipe_pair, []).append((prod_t, eff_p, eff_c))

    for t, (spec, seg) in enumerate(zip(tiles, segments)):
        tile_start_vc.append([tuple(pipe_vc[p]) for p in range(5)])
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
        raw_conflicts: Dict[Tuple[int, int], List[Any]] = {}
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
                    raw_conflicts[k] = [wt, {wrole}, {cons_role}]
                else:
                    if wt > cur[0]:
                        cur[0] = wt
                        cur[1] = {wrole}
                    elif wt == cur[0]:
                        cur[1].add(wrole)
                    cur[2].add(cons_role)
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
            ld_war: Dict[Tuple[int, int], List[Any]] = {}
            for cons_role, lines in tma_ld_writes.items():
                for line in lines:
                    readers = last_readers_by_line.get(line)
                    if readers:
                        for prev_pipe, (pt, prole) in readers.items():
                            if prev_pipe == PipeId.TMA_LD:
                                continue
                            if prev_pipe == PipeId.TMA_ST:
                                slot = EVT_ST2LD_DDR
                            elif prev_pipe == PipeId.MXU:
                                slot = EVT_MXU2LD_TILE
                            elif prev_pipe == PipeId.PPU:
                                slot = EVT_PPU2LD_AUX
                            else:
                                slot = EVT_MXU2LD_TILE if (prole == "a" or prole == "b") else EVT_PPU2LD_AUX
                            k = (prev_pipe, slot)
                            cur = ld_war.get(k)
                            if cur is None:
                                ld_war[k] = [pt, "l1_read_end", {prole}, {cons_role}, {line}]
                            else:
                                if pt > cur[0]:
                                    cur[0] = pt
                                    cur[1] = "l1_read_end"
                                    cur[2] = {prole}
                                elif pt == cur[0]:
                                    cur[1] = "l1_read_end"
                                    cur[2].add(prole)
                                cur[3].add(cons_role)
                                cur[4].add(line)
                    else:
                        wr = last_l1_writer_by_line.get(line)
                        if wr is not None and wr[1] != PipeId.TMA_LD:
                            wt, wpipe, wrole = wr
                            if wpipe == PipeId.TMA_ST:
                                slot = EVT_ST2LD_DDR
                            elif wpipe == PipeId.MXU:
                                slot = EVT_MXU2LD_TILE
                            elif wpipe == PipeId.PPU:
                                slot = EVT_PPU2LD_AUX
                            else:
                                slot = EVT_MXU2LD_TILE if (wrole == "a" or wrole == "b") else EVT_PPU2LD_AUX
                            k = (wpipe, slot)
                            cur = ld_war.get(k)
                            if cur is None:
                                ld_war[k] = [wt, "l1_write_end", {wrole}, {cons_role}, {line}]
                            else:
                                if wt > cur[0]:
                                    cur[0] = wt
                                    cur[1] = "l1_write_end"
                                    cur[2] = {wrole}
                                cur[3].add(cons_role)
                                cur[4].add(line)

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
            cw_war: Dict[Tuple[int, int], List[Any]] = {}
            for line in out_lines:
                readers = last_readers_by_line.get(line)
                if readers:
                    for prev_pipe, (pt, prole) in readers.items():
                        if prev_pipe == wr_pipe:
                            continue
                        slot = EVT_CASC_TO_VEC if wr_pipe == PipeId.VEC else EVT_ST2PPU
                        k = (prev_pipe, slot)
                        cur = cw_war.get(k)
                        if cur is None:
                            cw_war[k] = [pt, "l1_read_end", {prole}]
                        elif pt > cur[0]:
                            cur[0] = pt
                            cur[1] = "l1_read_end"
                            cur[2] = {prole}
                        elif pt == cur[0]:
                            cur[1] = "l1_read_end"
                            cur[2].add(prole)
                else:
                    wr = last_l1_writer_by_line.get(line)
                    if wr is not None and wr[1] != wr_pipe:
                        wt, wpipe, wrole = wr
                        slot = EVT_CASC_TO_VEC if wr_pipe == PipeId.VEC else EVT_ST2PPU
                        k = (wpipe, slot)
                        cur = cw_war.get(k)
                        if cur is None:
                            cw_war[k] = [wt, "l1_write_end", {wrole}]
                        elif wt > cur[0]:
                            cur[0] = wt
                            cur[1] = "l1_write_end"
                            cur[2] = {wrole}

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
                        "WAR_LUT", b, prev_t, p_idx, cons_t, c_idx, f"WAR-LUT bank{b} {edge.lut_const_id}", cur_t=t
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
                        "RAW_LUT", b, prod_t, p_idx, cons_t, c_idx, f"RAW-LUT bank{b} {edge.lut_const_id}", cur_t=t
                    )

        # 2) Ledger-driven LUT_SRAM bidirectional sync (closes any bank load/read/eviction in exact op order)
        for op_i, op in enumerate(cur_ops):
            b_ld = _lut_bank_of_tma_load(op)
            if b_ld is not None:
                if b_ld in last_lut_reader:
                    prev_t, prev_sfu_idx = last_lut_reader[b_ld]
                    _emit_lut_sync_edge(
                        "WAR_LUT", b_ld, prev_t, prev_sfu_idx, t, op_i, f"WAR-LUT bank{b_ld}", cur_t=t
                    )
                last_lut_writer[b_ld] = (t, op_i)
                last_lut_reader.pop(b_ld, None)
            b_sfu = _lut_bank_of_vec_sfu(op)
            if b_sfu is not None:
                if b_sfu in last_lut_writer:
                    wt, w_idx = last_lut_writer[b_sfu]
                    _emit_lut_sync_edge(
                        "RAW_LUT", b_sfu, wt, w_idx, t, op_i, f"RAW-LUT bank{b_sfu}", cur_t=t
                    )
                last_lut_reader[b_sfu] = (t, op_i)

        # ── Update 5x5 transitive pipe VC & line-granular state in exact intra-tile execution order ──
        def _record_direct_prod(p_pipe: int, c_pipe: int, prod_pos: Tuple[int, int]) -> None:
            pair = (p_pipe, c_pipe)
            if prod_pos > max_prev_prod.get(pair, (-1, -1)):
                max_prev_prod[pair] = prod_pos

        # 1) Fold cross-tile syncs injected into tile `t`
        for (p_pipe, c_pipe), edges in cur_tile_syncs.items():
            for pt, po, _co in edges:
                _record_direct_prod(p_pipe, c_pipe, (pt, po))
                if 0 <= p_pipe < 5 and 0 <= c_pipe < 5:
                    _propagate_edge_to_vc(pipe_vc[c_pipe], p_pipe, pt, po)
        cur_tile_syncs.clear()

        # 2) Fold proven non-skippable intra-tile SET_EVENT -> WAIT_EVENT chains & track per-pipe last op
        cur_outer = outer_loops[t]
        skip_spans: Set[Tuple[int, int]] = set()
        for op_i, op in enumerate(cur_ops):
            if op.mnemonic == "LOOP_BEGIN":
                sp_l = cur_outer[op_i]
                if sp_l is not None and sp_l[0] == op_i:
                    if bool(op.flags.get("dyn_sreg_cnt", 0)) or int(op.dst) == 0:
                        skip_spans.add(sp_l)

        last_op_by_pipe = [-1, -1, -1, -1, -1]
        evt_vc_local: Dict[int, Tuple[List[Tuple[int, int]], Optional[Tuple[int, int]]]] = {}
        for op_i, op in enumerate(cur_ops):
            sp_l = cur_outer[op_i]
            eff_i = sp_l[1] if sp_l is not None else op_i
            m = op.mnemonic
            if m == "SET_EVENT":
                sp = int(op.flags.get("src_pipe_id", -1))
                if 0 <= sp < 5:
                    if eff_i > last_op_by_pipe[sp]:
                        last_op_by_pipe[sp] = eff_i
                    if sp_l not in skip_spans:
                        snap = list(pipe_vc[sp])
                        for b_bit in _extract_mask_bits(op.dst):
                            evt_vc_local[b_bit] = (snap, sp_l)
            elif m == "WAIT_EVENT":
                dp = int(op.flags.get("dst_pipe_id", -1))
                if 0 <= dp < 5:
                    if eff_i > last_op_by_pipe[dp]:
                        last_op_by_pipe[dp] = eff_i
                    if sp_l not in skip_spans:
                        for b_bit in _extract_mask_bits(op.dst):
                            rec = evt_vc_local.get(b_bit)
                            if rec is not None and (rec[1] is None or rec[1] == sp_l):
                                _absorb_vc(pipe_vc[dp], rec[0])
            else:
                pid = _op_pipe_id(op)
                if 0 <= pid < 5:
                    if eff_i > last_op_by_pipe[pid]:
                        last_op_by_pipe[pid] = eff_i
                    if sp_l not in skip_spans and (t, eff_i) > pipe_vc[pid][pid]:
                        pipe_vc[pid][pid] = (t, eff_i)

        tile_pipe_last_op.append(last_op_by_pipe)
        tile_end_vc.append([tuple(pipe_vc[p]) for p in range(5)])

        for role, lines in tma_ld_writes.items():
            for line in lines:
                last_l1_writer_by_line[line] = (t, PipeId.TMA_LD, role)
                last_readers_by_line.pop(line, None)
        for rd_pipe, role, _lines in compute_reads:
            if role in tma_ld_writes and rd_pipe != PipeId.TMA_LD:
                raw_p = _resolve_set_idx(t, PipeId.TMA_LD, "l1_write_end", {role})
                if raw_p >= 0:
                    _record_direct_prod(PipeId.TMA_LD, rd_pipe, (t, _eff_after_idx(t, raw_p)))

        for rd_pipe, role, lines in compute_reads:
            for line in lines:
                last_readers_by_line.setdefault(line, {})[rd_pipe] = (t, role)

        has_mxu_read = any(rp == PipeId.MXU for rp, _, _ in compute_reads)
        has_ppu_write = any(wp == PipeId.PPU for wp, _, _ in compute_writes)
        if has_mxu_read and has_ppu_write:
            raw_p = _resolve_set_idx(t, PipeId.MXU, "l1_read_end", {"a", "b"})
            if raw_p >= 0:
                _record_direct_prod(PipeId.MXU, PipeId.PPU, (t, _eff_after_idx(t, raw_p)))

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
    bad_cuts: Set[int] = set()
    last_added_cut: Optional[int] = None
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

        # If the previously inserted barrier did not move fail_tile strictly past it, discard it
        if last_added_cut is not None and fail_tile is not None and fail_tile <= last_added_cut:
            barriers.pop(last_added_cut, None)
            bad_cuts.add(last_added_cut)

        # Backtrack to nearest loop_depth == 0 tile boundary before full 16-slot saturation
        cut_tile: Optional[int] = None
        if (
            first_16th_tile is not None
            and fail_tile is not None
            and 0 < first_16th_tile <= fail_tile
            and first_16th_tile not in barriers
            and first_16th_tile not in bad_cuts
        ):
            cut_tile = first_16th_tile
        elif fail_tile is not None:
            for cand in range(fail_tile, 0, -1):
                if cand not in barriers and cand not in bad_cuts:
                    cut_tile = cand
                    break
        if cut_tile is None:
            for cand in range(1, num_tiles):
                if cand not in barriers and cand not in bad_cuts:
                    cut_tile = cand
                    break
        if cut_tile is None:
            raise CompilerError(
                "E_CG_EVT_OVF",
                "codegen",
                f"SW-ECO-01 event coloring exceeded 16 physical slots with no available cut boundary (tile={fail_tile})",
            )
        barriers[cut_tile] = (barrier_seq, start_pipe)
        last_added_cut = cut_tile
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
