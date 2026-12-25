"""ScheduleIR & TileSpec Contract (Pass 3-4 Output, Owned by 1.3 / Unidirectional 3.2b -> 3.1).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md, sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §2.3, §3.1, §4.2, §5.1, §6.2, §7.2
Contracts: arch/configs/npu_sku_params.jsonc

Aligned with SW-ECO-02 (necessary & sufficient pp_xor invariant `(a ^ b) < (pp_xor & -pp_xor)`,
allocation-layer canonical order `base_line < (base_line ^ pp_xor)`, cross-BG `pong_bank_group`)
and SW-ECO-03 (top-level `TileSpec.act_zp` separated from `relu_zp`); see 3.2 / 3.2b Appendix A & C.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

L1_GEN1_MAX_LINES = 8192  # 256 KB / 32B per line
ACC_BANK_BYTES = 16384    # 16 KB per ACC bank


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

    def __post_init__(self) -> None:
        if self.act_zp == 0 and "act_zp" in self.extra:
            object.__setattr__(self, "act_zp", int(self.extra["act_zp"]))

    def uses_acc(self) -> bool:
        """Return True iff this op consumes the 16 KB/bank MXU accumulator."""
        if "uses_acc" in self.extra:
            return bool(self.extra["uses_acc"])
        low = self.op_kind.lower()
        return low.startswith(ACC_CONSUMING_OP_PREFIXES)

    def validate(self, l1_max_lines: int = L1_GEN1_MAX_LINES) -> None:
        if self.acc_bank_id not in (0, 1):
            raise ValueError(f"acc_bank_id must be 0 or 1, got {self.acc_bank_id}")
        if not (-128 <= self.act_zp <= 255):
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

        intervals: List[Tuple[int, int, str]] = []
        bg_lines = l1_max_lines // 4
        for name, sl in self.l1_bufs.items():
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


@dataclass(frozen=True)
class BufferAlloc:
    tensor_name: str
    ext_base_id: int
    ext_offset_bytes: int
    size_bytes: int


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
