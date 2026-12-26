"""ScheduleIR, L1Plan & TileSpec Contract (Pass 3-4 Output, Owned by 1.3 / Unidirectional 3.2b -> 3.1).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md, sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §2.3, §3.1, §4.2, §4.5, §5.1, §6.2.5, §7.2.3
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Aligned with SW-ECO-02 (necessary & sufficient pp_xor invariant `(a ^ b) < (pp_xor & -pp_xor)`,
allocation-layer canonical order `base_line < (base_line ^ pp_xor)`, cross-BG `pong_bank_group`),
SW-ECO-03 (top-level `TileSpec.act_zp` separated from `relu_zp`), and Phase 2A-2 (`L1Plan` & `TileSpec`
LUT_SRAM 8-bank `lut_const_id / lut_bank_id / lut_already_loaded / lut_sync_edges`, `TMA_RESIZE`
strict non-overlap guard, and multi-output `EXT_BASE[5]` 64 B aligned concatenation).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

L1_GEN1_MAX_LINES = 8192       # 256 KB / 32B per line
ACC_BANK_BYTES = 16384         # 16 KB per ACC bank
LUT_SRAM_BASE = 0xE000         # 4 KB LUT_SRAM base line (8 Banks x 16 Lines)
LUT_SRAM_END = 0xE07F          # Inclusive end line of 4 KB LUT_SRAM
LUT_NUM_BANKS = 8              # 8 physical LUT_SRAM banks (0..7 -> sfu_func_id 8..15)
LUT_BANK_STRIDE_LINES = 16     # 512 B (16 Lines) per physical LUT bank
LUT_BANK_ACTIVE_LINES = 8      # 256 B (8 Lines) active per bank in Phase 2A-2
EXT_BASE_ALIGN_BYTES = 64      # 64 B alignment for EXT_BASE[0..7] segments and multi-output EXT_BASE[5]

VALID_LUT_SYNC_KINDS = frozenset({"RAW_LUT", "WAR_LUT"})
RESIZE_OP_KINDS = frozenset({"resize_int8", "resize", "tma_resize"})


def _align64(n: int) -> int:
    return (n + 63) & ~63


def lut_bank_base_line(bank_id: int) -> int:
    """Return the 16-bit LUT_SRAM base line (`0xE000 + bank_id * 16`) for Bank `bank_id` in [0..7]."""
    if isinstance(bank_id, bool) or not isinstance(bank_id, int) or not (0 <= bank_id < LUT_NUM_BANKS):
        raise ValueError(f"lut_bank_id must be an int in [0, {LUT_NUM_BANKS}), got {bank_id!r}")
    return LUT_SRAM_BASE + bank_id * LUT_BANK_STRIDE_LINES


def is_valid_pp_xor(
    base_line: int,
    line_count: int,
    pp_xor: int,
    *,
    require_canonical: bool = True,
) -> bool:
    """Check SW-ECO-02 necessary & sufficient carry-free non-aliasing pp_xor invariant.

    With a = base_line, b = base_line + line_count - 1 (line_count >= 1, pp_xor > 0):
      - Carry-free & disjoint iff: (a ^ b) < (pp_xor & -pp_xor).
      - Allocation-layer canonical order (require_canonical=True): a < (a ^ pp_xor).
      - Instruction-layer 180-deg out-of-phase consumer AGU_INIT passes require_canonical=False.
    """
    if base_line < 0 or line_count <= 0 or pp_xor < 0:
        return False
    if pp_xor == 0:
        return True
    a = base_line
    b = base_line + line_count - 1
    if (a ^ b) >= (pp_xor & -pp_xor):
        return False
    if require_canonical and not (a < (a ^ pp_xor)):
        return False
    return True


@dataclass(frozen=True)
class L1Slice:
    base_line: int
    line_count: int
    pp_xor: int = 0
    bank_group: int = 0
    pong_bank_group: int = -1

    def validate_pp_xor(self, name: str = "", *, require_canonical: bool = True) -> None:
        prefix = f"L1Slice {name!r} " if name else "L1Slice "
        if self.base_line < 0:
            raise ValueError(f"{prefix}has negative base_line={self.base_line}")
        if self.line_count <= 0:
            raise ValueError(f"{prefix}has non-positive line_count={self.line_count}")
        if self.pp_xor < 0:
            raise ValueError(f"{prefix}has negative pp_xor={self.pp_xor}")
        if self.pp_xor > 0:
            a = self.base_line
            b = self.base_line + self.line_count - 1
            lsb = self.pp_xor & -self.pp_xor
            if (a ^ b) >= lsb:
                raise ValueError(
                    f"{prefix}violates SW-ECO-02 pp_xor invariant (a^b) < (pp_xor & -pp_xor): "
                    f"a={a:#x}, b={b:#x}, a^b={a ^ b:#x}, lsb={lsb:#x}, pp_xor={self.pp_xor:#x}"
                )
            pong_base = a ^ self.pp_xor
            if require_canonical and not (a < pong_base):
                raise ValueError(
                    f"{prefix}violates canonical ping/pong order base_line < (base_line ^ pp_xor): "
                    f"base_line={a:#x}, pong_base={pong_base:#x}, pp_xor={self.pp_xor:#x}"
                )

    def ranges(self) -> List[Tuple[int, int]]:
        self.validate_pp_xor(require_canonical=True)
        r = [(self.base_line, self.base_line + self.line_count)]
        if self.pp_xor > 0:
            pong_base = self.base_line ^ self.pp_xor
            r.append((pong_base, pong_base + self.line_count))
        return r


@dataclass(frozen=True)
class LutSyncEdge:
    """Logical TMA_LD <-> VEC sync edge for LUT_SRAM bank load (RAW_LUT) or eviction (WAR_LUT)."""

    kind: str  # "RAW_LUT" (TMA_LD -> VEC) | "WAR_LUT" (VEC -> TMA_LD)
    lut_bank_id: int
    lut_const_id: str
    src_pipe: str
    dst_pipe: str
    producer_tile_idx: int = -1
    consumer_tile_idx: int = -1

    def validate(self) -> None:
        if self.kind not in VALID_LUT_SYNC_KINDS:
            raise ValueError(
                f"LutSyncEdge.kind must be one of {sorted(VALID_LUT_SYNC_KINDS)}, got {self.kind!r}"
            )
        lut_bank_base_line(self.lut_bank_id)
        if not isinstance(self.lut_const_id, str) or not self.lut_const_id.strip():
            raise ValueError(
                f"LutSyncEdge.lut_const_id must be a non-empty str, got {self.lut_const_id!r}"
            )
        if self.kind == "RAW_LUT":
            if (self.src_pipe, self.dst_pipe) != ("TMA_LD", "VEC"):
                raise ValueError(
                    f"RAW_LUT sync edge requires (TMA_LD -> VEC), got ({self.src_pipe!r} -> {self.dst_pipe!r})"
                )
        elif self.kind == "WAR_LUT":
            if (self.src_pipe, self.dst_pipe) != ("VEC", "TMA_LD"):
                raise ValueError(
                    f"WAR_LUT sync edge requires (VEC -> TMA_LD), got ({self.src_pipe!r} -> {self.dst_pipe!r})"
                )


def _validate_lut_fields(
    lut_const_id: Optional[str],
    lut_bank_id: Optional[int],
    lut_already_loaded: bool,
    lut_sync_edges: Sequence[LutSyncEdge],
) -> None:
    if lut_const_id is not None and (not isinstance(lut_const_id, str) or not lut_const_id.strip()):
        raise ValueError(f"lut_const_id must be None or non-empty str, got {lut_const_id!r}")
    if lut_bank_id is not None:
        base = lut_bank_base_line(lut_bank_id)
        if base + LUT_BANK_ACTIVE_LINES > LUT_SRAM_END + 1:
            raise ValueError(
                f"LUT_SRAM bank {lut_bank_id} span [{base:#x}, {base + LUT_BANK_ACTIVE_LINES:#x}) "
                f"exceeds LUT_SRAM_END={LUT_SRAM_END:#x}"
            )
    if lut_already_loaded:
        if not lut_const_id:
            raise ValueError("lut_already_loaded=True requires a non-empty lut_const_id")
        if lut_bank_id is None:
            raise ValueError("lut_already_loaded=True requires lut_bank_id in [0..7]")
    for edge in lut_sync_edges:
        if not isinstance(edge, LutSyncEdge):
            raise ValueError(f"lut_sync_edges items must be LutSyncEdge, got {type(edge).__name__}")
        edge.validate()


def _validate_l1_slices(
    l1_bufs: Dict[str, L1Slice],
    l1_max_lines: int = L1_GEN1_MAX_LINES,
) -> None:
    intervals: List[Tuple[int, int, str]] = []
    bg_lines = l1_max_lines // 4
    for name, sl in l1_bufs.items():
        sl.validate_pp_xor(name=name, require_canonical=True)
        if sl.pong_bank_group != -1:
            if sl.pp_xor <= 0:
                raise ValueError(
                    f"L1Slice {name!r} sets pong_bank_group={sl.pong_bank_group} but pp_xor={sl.pp_xor} <= 0"
                )
            if not (0 <= sl.pong_bank_group < 4):
                raise ValueError(
                    f"L1Slice {name!r} pong_bank_group must be -1 or in [0, 4), got {sl.pong_bank_group}"
                )
            expected_pong_bg = (sl.base_line ^ sl.pp_xor) // bg_lines
            if sl.pong_bank_group != expected_pong_bg:
                raise ValueError(
                    f"L1Slice {name!r} pong_bank_group={sl.pong_bank_group} mismatches "
                    f"computed pong BG {expected_pong_bg} for base_line={sl.base_line:#x}, "
                    f"pp_xor={sl.pp_xor:#x}, l1_max_lines={l1_max_lines}"
                )
        for lo, hi in sl.ranges():
            if lo < 0 or hi > l1_max_lines:
                raise ValueError(f"L1Slice {name!r} [{lo}, {hi}) exceeds L1 capacity {l1_max_lines} lines")
            intervals.append((lo, hi, name))

    intervals.sort()
    for i in range(1, len(intervals)):
        prev_lo, prev_hi, prev_name = intervals[i - 1]
        cur_lo, cur_hi, cur_name = intervals[i]
        if cur_lo < prev_hi:
            raise ValueError(
                f"L1Slice overlap: {prev_name!r}[{prev_lo},{prev_hi}) vs {cur_name!r}[{cur_lo},{cur_hi})"
            )


def _validate_resize_non_overlap(
    l1_bufs: Dict[str, L1Slice],
    resize_cfg: Optional[Dict[str, Any]],
    l1_max_lines: int,
) -> None:
    """Enforce Phase 2A-2 TMA_RESIZE strict src/dst L1 non-overlap and align_corners/half_pixel exclusion."""
    src_slice: Optional[L1Slice] = None
    dst_slice: Optional[L1Slice] = None
    for key in ("a", "src", "l1_src"):
        if key in l1_bufs:
            src_slice = l1_bufs[key]
            break
    for key in ("out", "dst", "l1_dst"):
        if key in l1_bufs:
            dst_slice = l1_bufs[key]
            break

    if src_slice is not None and dst_slice is not None:
        for s_lo, s_hi in src_slice.ranges():
            for d_lo, d_hi in dst_slice.ranges():
                if s_lo < d_hi and d_lo < s_hi:
                    raise ValueError(
                        f"TMA_RESIZE L1 src [{s_lo:#x},{s_hi:#x}) and dst [{d_lo:#x},{d_hi:#x}) must not overlap"
                    )

    if isinstance(resize_cfg, dict):
        ac = resize_cfg.get("align_corners", 0)
        cm = resize_cfg.get("coord_mode", "asymmetric")
        if int(bool(ac)) == 1 and cm in (1, "half_pixel"):
            raise ValueError("TMA_RESIZE forbids align_corners=1 combined with coord_mode='half_pixel'")

        if "l1_src" in resize_cfg and "l1_dst" in resize_cfg:
            src_base = int(resize_cfg["l1_src"])
            dst_base = int(resize_cfg["l1_dst"])
            in_lines = int(resize_cfg.get("in_lines", 0))
            out_lines = int(resize_cfg.get("out_lines", 0))
            if in_lines == 0 and all(k in resize_cfg for k in ("in_h", "in_w", "c_lines")):
                in_lines = int(resize_cfg["in_h"]) * int(resize_cfg["in_w"]) * int(resize_cfg["c_lines"])
            if out_lines == 0 and all(k in resize_cfg for k in ("out_h", "out_w", "c_lines")):
                out_lines = int(resize_cfg["out_h"]) * int(resize_cfg["out_w"]) * int(resize_cfg["c_lines"])
            if in_lines <= 0 or out_lines <= 0:
                raise ValueError(
                    f"TMA_RESIZE resize_cfg must specify positive in_lines/out_lines, got ({in_lines}, {out_lines})"
                )
            src_hi = src_base + in_lines
            dst_hi = dst_base + out_lines
            if src_base < 0 or src_hi > l1_max_lines:
                raise ValueError(f"TMA_RESIZE l1_src [{src_base:#x},{src_hi:#x}) exceeds L1 capacity {l1_max_lines}")
            if dst_base < 0 or dst_hi > l1_max_lines:
                raise ValueError(f"TMA_RESIZE l1_dst [{dst_base:#x},{dst_hi:#x}) exceeds L1 capacity {l1_max_lines}")
            if src_base < dst_hi and dst_base < src_hi:
                raise ValueError(
                    f"TMA_RESIZE resize_cfg l1_src [{src_base:#x},{src_hi:#x}) overlaps "
                    f"l1_dst [{dst_base:#x},{dst_hi:#x})"
                )


@dataclass(frozen=True)
class L1Plan:
    """Per-tile on-chip L1 & LUT_SRAM 8-bank allocation plan (3.2b -> 3.1 / 3.2c)."""

    l1_bufs: Dict[str, L1Slice] = field(default_factory=dict)
    lut_const_id: Optional[str] = None
    lut_bank_id: Optional[int] = None
    lut_already_loaded: bool = False
    lut_sync_edges: Tuple[LutSyncEdge, ...] = ()

    @property
    def lut_base_line(self) -> Optional[int]:
        return lut_bank_base_line(self.lut_bank_id) if self.lut_bank_id is not None else None

    def validate(
        self,
        l1_max_lines: int = L1_GEN1_MAX_LINES,
        *,
        op_kind: str = "",
        resize_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        _validate_l1_slices(self.l1_bufs, l1_max_lines=l1_max_lines)
        _validate_lut_fields(
            self.lut_const_id,
            self.lut_bank_id,
            self.lut_already_loaded,
            self.lut_sync_edges,
        )
        if op_kind.strip().lower() in RESIZE_OP_KINDS or resize_cfg is not None:
            _validate_resize_non_overlap(self.l1_bufs, resize_cfg, l1_max_lines)


ACC_CONSUMING_OP_PREFIXES = ("gemm", "linear", "conv", "matmul")


@dataclass(frozen=True)
class TensorBinding:
    """Unified single-tile tensor residency abstraction replacing per-op *_in_l1 switches."""

    name: str
    loc: str = "DDR"  # "DDR" | "L1"
    addr: int = 0
    already_loaded: bool = False
    keep_in_l1: bool = False
    bank_group: int = 0

    def validate(self) -> None:
        if self.loc not in ("DDR", "L1"):
            raise ValueError(f"TensorBinding({self.name!r}) loc must be 'DDR' or 'L1', got {self.loc!r}")


@dataclass(frozen=True)
class TileSpec:
    op_kind: str
    m_tile: int
    n_tile: int
    k_tile: int
    k_chunks: int
    act_dtype: str
    wgt_dtype: str
    out_dtype: str
    l1_bufs: Dict[str, L1Slice]
    acc_bank_id: int
    ext_base_ids: Dict[str, int]
    quant_slot: int = 0
    postop_slot: int = 0
    bias_en: bool = False
    res_add_en: bool = False
    gemv_fold_en: bool = False
    agu_slots: Tuple[int, ...] = ()
    extra: Dict[str, Any] = field(default_factory=dict)
    tensor_bindings: Tuple[TensorBinding, ...] = ()
    act_zp: int = 0
    lut_const_id: Optional[str] = None
    lut_bank_id: Optional[int] = None
    lut_already_loaded: bool = False
    lut_sync_edges: Tuple[LutSyncEdge, ...] = ()
    l1_plan: Optional[L1Plan] = None

    def __post_init__(self) -> None:
        if self.act_zp == 0 and "act_zp" in self.extra:
            object.__setattr__(self, "act_zp", int(self.extra["act_zp"]))
        if self.l1_plan is not None:
            if self.lut_const_id is None and self.l1_plan.lut_const_id is not None:
                object.__setattr__(self, "lut_const_id", self.l1_plan.lut_const_id)
            if self.lut_bank_id is None and self.l1_plan.lut_bank_id is not None:
                object.__setattr__(self, "lut_bank_id", self.l1_plan.lut_bank_id)
            if not self.lut_already_loaded and self.l1_plan.lut_already_loaded:
                object.__setattr__(self, "lut_already_loaded", True)
            if not self.lut_sync_edges and self.l1_plan.lut_sync_edges:
                object.__setattr__(self, "lut_sync_edges", tuple(self.l1_plan.lut_sync_edges))
        if self.lut_const_id is None and "lut_const_id" in self.extra:
            object.__setattr__(self, "lut_const_id", self.extra["lut_const_id"])
        if self.lut_bank_id is None and "lut_bank_id" in self.extra:
            object.__setattr__(self, "lut_bank_id", self.extra["lut_bank_id"])
        if not self.lut_already_loaded and self.extra.get("lut_already_loaded"):
            object.__setattr__(self, "lut_already_loaded", bool(self.extra["lut_already_loaded"]))
        if not self.lut_sync_edges and self.extra.get("lut_sync_edges"):
            raw_edges = self.extra["lut_sync_edges"]
            norm_edges: List[LutSyncEdge] = []
            for e in raw_edges:
                if isinstance(e, LutSyncEdge):
                    norm_edges.append(e)
                elif isinstance(e, dict):
                    norm_edges.append(LutSyncEdge(**e))
                else:
                    raise ValueError(f"Unsupported lut_sync_edges item: {e!r}")
            object.__setattr__(self, "lut_sync_edges", tuple(norm_edges))

    def uses_acc(self) -> bool:
        """Return True iff this op consumes the 16 KB/bank MXU accumulator."""
        if "uses_acc" in self.extra:
            return bool(self.extra["uses_acc"])
        low = self.op_kind.lower()
        return low.startswith(ACC_CONSUMING_OP_PREFIXES)

    def validate(self, l1_max_lines: int = L1_GEN1_MAX_LINES) -> None:
        if self.acc_bank_id not in (0, 1):
            raise ValueError(f"acc_bank_id must be 0 or 1, got {self.acc_bank_id}")
        if isinstance(self.act_zp, bool) or not (-128 <= self.act_zp <= 255):
            raise ValueError(f"act_zp must be in [-128, 255] for 8-bit pad_val, got {self.act_zp}")
        if self.uses_acc():
            acc_bytes = math.ceil(self.m_tile / 16) * math.ceil(self.n_tile / 16) * 16 * 16 * 4
            if acc_bytes > ACC_BANK_BYTES:
                raise ValueError(
                    f"ACC tile {self.m_tile}x{self.n_tile} needs {acc_bytes}B > {ACC_BANK_BYTES}B"
                )
        for tb in self.tensor_bindings:
            tb.validate()
        if self.op_kind == "linear_w4a8_gemv_decode" and self.m_tile == 1 and not self.gemv_fold_en:
            raise ValueError("linear_w4a8_gemv_decode with m_tile==1 requires gemv_fold_en=True")

        _validate_l1_slices(self.l1_bufs, l1_max_lines=l1_max_lines)
        _validate_lut_fields(
            self.lut_const_id,
            self.lut_bank_id,
            self.lut_already_loaded,
            self.lut_sync_edges,
        )
        resize_cfg = self.extra.get("resize_cfg")
        if self.op_kind.strip().lower() in RESIZE_OP_KINDS or resize_cfg is not None:
            _validate_resize_non_overlap(self.l1_bufs, resize_cfg, l1_max_lines)
        if self.l1_plan is not None:
            self.l1_plan.validate(
                l1_max_lines=l1_max_lines,
                op_kind=self.op_kind,
                resize_cfg=resize_cfg,
            )


@dataclass(frozen=True)
class BufferAlloc:
    tensor_name: str
    ext_base_id: int
    ext_offset_bytes: int
    size_bytes: int

    def validate(self, *, require_64b_align: bool = False) -> None:
        if isinstance(self.ext_base_id, bool) or not (0 <= self.ext_base_id < 8):
            raise ValueError(f"BufferAlloc({self.tensor_name!r}) ext_base_id must be in [0..7], got {self.ext_base_id!r}")
        if isinstance(self.ext_offset_bytes, bool) or self.ext_offset_bytes < 0:
            raise ValueError(
                f"BufferAlloc({self.tensor_name!r}) ext_offset_bytes must be >= 0, got {self.ext_offset_bytes!r}"
            )
        if isinstance(self.size_bytes, bool) or self.size_bytes < 0:
            raise ValueError(
                f"BufferAlloc({self.tensor_name!r}) size_bytes must be >= 0, got {self.size_bytes!r}"
            )
        if require_64b_align and (self.ext_offset_bytes % EXT_BASE_ALIGN_BYTES != 0):
            raise ValueError(
                f"BufferAlloc({self.tensor_name!r}) ext_offset_bytes={self.ext_offset_bytes} "
                f"must be {EXT_BASE_ALIGN_BYTES}B aligned"
            )


def pack_ext_base5_outputs(
    output_sizes: Sequence[Tuple[str, int]],
) -> Tuple[List[BufferAlloc], int]:
    """Pack one or more subgraph outputs contiguously into EXT_BASE[5] at 64 B aligned offsets.

    Returns `(allocs, total_aligned_bytes)` matching Phase 2A-2 multi-output Detect Head contract.
    """
    if not output_sizes:
        raise ValueError("EXT_BASE[5] requires at least one output tensor")
    allocs: List[BufferAlloc] = []
    seen: set[str] = set()
    cursor = 0
    for name, sz in output_sizes:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Output tensor name must be a non-empty str, got {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate output tensor {name!r} in EXT_BASE[5] layout")
        if isinstance(sz, bool) or not isinstance(sz, int) or sz <= 0:
            raise ValueError(f"Output tensor {name!r} size_bytes must be positive int (not bool), got {sz!r}")
        seen.add(name)
        allocs.append(BufferAlloc(tensor_name=name, ext_base_id=5, ext_offset_bytes=cursor, size_bytes=sz))
        cursor = _align64(cursor + sz)
    return allocs, cursor


@dataclass(frozen=True)
class LoopSpec:
    level: int
    count: int
    dynamic_scalar_slot: int = -1  # -1 = static


@dataclass(frozen=True)
class AguSpec:
    slot: int
    mode: str  # "L1" | "EXT"
    init_val: int
    pp_xor: int = 0
    steps_by_level: Tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class ScheduleIR:
    subgraph_id: str
    tiles: List[TileSpec]
    ddr_allocs: List[BufferAlloc]
    loops: List[LoopSpec] = field(default_factory=list)
    agus: List[AguSpec] = field(default_factory=list)
    output_offsets: Dict[str, int] = field(default_factory=dict)

    def ext_base5_output_offsets(self) -> Dict[str, int]:
        """Return `{tensor_name: ext_offset_bytes}` for all EXT_BASE[5] outputs."""
        out: Dict[str, int] = {}
        for alloc in self.ddr_allocs:
            if alloc.ext_base_id == 5:
                out[alloc.tensor_name] = alloc.ext_offset_bytes
        if not out and self.output_offsets:
            return dict(self.output_offsets)
        return out

    def ext_base5_total_bytes(self) -> int:
        """Return 64 B aligned total span covering all EXT_BASE[5] output allocations."""
        self.validate_outputs()
        out_allocs = [a for a in self.ddr_allocs if a.ext_base_id == 5]
        if not out_allocs:
            return 0
        return _align64(max(a.ext_offset_bytes + a.size_bytes for a in out_allocs))

    def validate_outputs(self) -> None:
        """Validate EXT_BASE[5] multi-output 64 B alignment and pairwise non-overlap."""
        out_allocs = [a for a in self.ddr_allocs if a.ext_base_id == 5]
        for a in out_allocs:
            a.validate(require_64b_align=True)
            if a.size_bytes <= 0:
                raise ValueError(
                    f"EXT_BASE[5] output {a.tensor_name!r} must have size_bytes > 0, got {a.size_bytes}"
                )
        out_allocs_sorted = sorted(out_allocs, key=lambda a: (a.ext_offset_bytes, a.tensor_name))
        for i in range(1, len(out_allocs_sorted)):
            prev = out_allocs_sorted[i - 1]
            cur = out_allocs_sorted[i]
            prev_end = prev.ext_offset_bytes + prev.size_bytes
            if cur.ext_offset_bytes < prev_end:
                raise ValueError(
                    f"EXT_BASE[5] output overlap: {prev.tensor_name!r}[{prev.ext_offset_bytes},{prev_end}) "
                    f"vs {cur.tensor_name!r}[{cur.ext_offset_bytes},{cur.ext_offset_bytes + cur.size_bytes})"
                )
        if self.output_offsets:
            for name, off in self.output_offsets.items():
                if isinstance(off, bool) or not isinstance(off, int) or off < 0 or off % EXT_BASE_ALIGN_BYTES != 0:
                    raise ValueError(
                        f"ScheduleIR.output_offsets[{name!r}]={off!r} must be non-negative 64 B aligned int"
                    )

    def validate(self, l1_max_lines: int = L1_GEN1_MAX_LINES) -> None:
        for t in self.tiles:
            t.validate(l1_max_lines=l1_max_lines)
        for a in self.ddr_allocs:
            a.validate(require_64b_align=(a.ext_base_id in (1, 5, 6)))
        self.validate_outputs()
