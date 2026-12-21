"""ScheduleIR & TileSpec Contract (Pass 3-4 Output, Owned by 1.3 / Unidirectional 3.2b -> 3.1).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §1.3, §2.3, §3.2, §3.3, §4.4
Contracts: arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

L1_GEN1_MAX_LINES = 8192  # 256 KB / 32B per line
ACC_BANK_BYTES = 16384    # 16 KB per ACC bank


@dataclass(frozen=True)
class L1Slice:
    base_line: int
    line_count: int
    pp_xor: int = 0
    bank_group: int = 0

    def ranges(self) -> List[Tuple[int, int]]:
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

    def uses_acc(self) -> bool:
        """Return True iff this op consumes the 16 KB/bank MXU accumulator."""
        if "uses_acc" in self.extra:
            return bool(self.extra["uses_acc"])
        low = self.op_kind.lower()
        return low.startswith(ACC_CONSUMING_OP_PREFIXES)

    def validate(self, l1_max_lines: int = L1_GEN1_MAX_LINES) -> None:
        if self.acc_bank_id not in (0, 1):
            raise ValueError(f"acc_bank_id must be 0 or 1, got {self.acc_bank_id}")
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
        for name, sl in self.l1_bufs.items():
            if sl.line_count <= 0:
                raise ValueError(f"L1Slice {name!r} has non-positive line_count={sl.line_count}")
            if sl.pp_xor > 0:
                # Guard against XOR carry-bit aliasing & Ping/Pong self-overlap
                if (sl.base_line & sl.pp_xor) != 0:
                    raise ValueError(f"L1Slice {name!r} base_line {sl.base_line:#x} collides with pp_xor {sl.pp_xor:#x}")
                if (sl.base_line + sl.line_count - 1) & sl.pp_xor:
                    raise ValueError(f"L1Slice {name!r} range crosses pp_xor carry bit {sl.pp_xor:#x}")
                pong_base = sl.base_line ^ sl.pp_xor
                if not (sl.base_line + sl.line_count <= pong_base or pong_base + sl.line_count <= sl.base_line):
                    raise ValueError(f"L1Slice {name!r} Ping and Pong buffers overlap")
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
