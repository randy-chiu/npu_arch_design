"""Discrete-Event 5-Pipe Timing Simulation Engine with Piecewise-Constant L1/AXI Arbitration.

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §2.2, §2.3, §3.1, §3.2, §3.3, §5.2, 附录 A, 附录 C
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Implements verif/ca_model/p1_ca_model_lld.md §2–§5 & Appendix C verbatim.
Zero dependency on verif/pv_model/ or third-party packages.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from sw.compiler.ir.npu_isa_v1 import CsrId, DType, ONCHIP_ADDR_MAP, PipeId

from .axi_model import AxiSubsystemModel
from .decoder import (
    DecodedInsn,
    elem_bytes,
    is_agu_alias,
    is_sreg_addr,
)
from .l1_model import (
    L1AccessProfile,
    accumulate_2d_bank_hits,
    bank_of,
    compute_l1_arb_rates,
    make_l1_profile,
    validate_acc_range,
    validate_l1_range,
)
from .sku_config import (
    BottleneckClass,
    CaDeadlockError,
    CaEventOverflowError,
    CaIllegalInsnError,
    CaLoopStackError,
    CaSimResult,
    CaWatchdogTimeoutError,
    L1Metrics,
    MicroarchTimingProfile,
    PipeMetrics,
    SkuHardwareConfig,
    WorkloadMeta,
)

_SCALAR_BASE = ONCHIP_ADDR_MAP["SCALAR_BASE"]  # 0xF000
_SCALAR_END = ONCHIP_ADDR_MAP["SCALAR_END"]    # 0xF0FF
_CSR_POSTOP_RESET_VAL = 0x0000_007F_FF80       # clamp_max=+127 (0x007F), clamp_min=-128 (0xFF80)
_EPS = 1e-9


# ---------------------------------------------------------------------------
# Internal Core Control & Pipeline State
# ---------------------------------------------------------------------------

@dataclass
class AguState:
    mode: int = 0            # 0: EXT_32B, 1: L1_16B
    base_acc: int = 0
    pp_xor: int = 0
    pp_phase: int = 0
    pp_lvl_mask: int = 0
    reset_on_exit: int = 0
    reset_lvl: int = 0
    steps: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    init_saved: int = 0
    pp_saved: int = 0

    def eff_addr(self) -> int:
        if self.mode == 1:
            return (self.base_acc ^ (self.pp_xor if self.pp_phase else 0)) & 0xFFFF
        return self.base_acc & 0xFFFF_FFFF


@dataclass
class LoopFrame:
    lvl: int
    start_pc: int
    cnt: int
    init_cnt: int


@dataclass
class FifoItem:
    kind: str  # "SET_EVENT" | "WAIT_EVENT" | "EXEC_CMD"
    pc: int
    mnemonic: str
    event_mask: int = 0
    consume_en: int = 0
    # Execution payload
    nominal_work: float = 0.0
    l1_profile: Optional[L1AccessProfile] = None
    # TMA deferred AXI submission parameters (populated only for TMA_LOAD_2D / TMA_STORE_2D)
    axi_op: Optional[str] = None  # "LOAD" | "STORE"
    ext_start: int = 0
    rows: int = 0
    row_bytes: int = 0
    ext_stride_b: int = 0
    hw_macs: int = 0


@dataclass
class ActiveCmd:
    item: FifoItem
    start_cycle: float
    rem_work: float
    axi_min_end_cycle: float
    bank_rate: Optional[Tuple[float, ...]]
    rho_self: float = 1.0
    atomic_group_bgs: int = 0

    def is_complete(self, now: float) -> bool:
        return self.rem_work <= _EPS and now >= self.axi_min_end_cycle - _EPS


class CoreTimingState:
    """Mutable simulation state; strictly mirrors DOORBELL hardware reset contract (P0-5)."""

    def __init__(
        self,
        sku: SkuHardwareConfig,
        prof: MicroarchTimingProfile,
        meta: WorkloadMeta,
    ) -> None:
        self.sku = sku
        self.prof = prof
        self.meta = meta

        self.pc: int = 0
        self.halted: bool = False
        self.completion_code: int = 0
        self.dynamic_insn_count: int = 0

        # Shadow CSRs (64 slots x 48-bit): P0-5 exact reset values (#30)
        self.shadow_csr: List[int] = [0] * 64
        for idx in range(min(sku.ext_base_slots, len(meta.ext_base_addrs))):
            self.shadow_csr[idx] = meta.ext_base_addrs[idx] & ((1 << sku.ext_addr_bits) - 1)
        for csr_id in (
            int(CsrId.CSR_POSTOP_0),
            int(CsrId.CSR_POSTOP_1),
            int(CsrId.CSR_POSTOP_2),
            int(CsrId.CSR_POSTOP_3),
        ):
            self.shadow_csr[csr_id] = _CSR_POSTOP_RESET_VAL

        # Scalar RF S0..S255
        self.sregs: List[int] = [0] * sku.scalar_rf_slots
        self.sregs[0] = 0
        self.sregs[1] = 0              # CORE_ID = 0
        self.sregs[2] = sku.num_cores  # NUM_CORES
        self.sregs[3] = 0              # CYCLE_LO (updated dynamically on read)
        for slot_idx, val in meta.initial_sregs.items():
            if 4 <= slot_idx < sku.scalar_rf_slots:
                self.sregs[slot_idx] = val & 0xFFFF_FFFF

        # 8-slot AGU & 4-level HW Loop stack
        self.agus: List[AguState] = [AguState() for _ in range(sku.agu_slots)]
        self.loop_stack: List[LoopFrame] = []

        # 16x4-bit Event Scoreboard
        self.evt_cnt: List[int] = [0] * sku.event_slots

        # 5-Pipe Command FIFOs & active slots
        self.fifos: List[Deque[FifoItem]] = [deque() for _ in range(5)]
        self.active: List[Optional[ActiveCmd]] = [None] * 5
        self.blocked_wait_since: List[Optional[float]] = [None] * 5
        self.pipe_ready_cycle: List[float] = [0.0] * 5

        # Frontend tracking
        self.frontend_next_cycle: float = 0.0
        self.frontend_issue_cycles: int = 0
        self.fifo_stall_since: Optional[float] = None
        self.frontend_fifo_stall: float = 0.0
        self.issue_wait_mask: int = 0
        self.issue_wait_consume: int = 0
        self.issue_wait_since: float = 0.0
        self.frontend_event_stall: float = 0.0

        # Per-pipe counters
        self.pipe_busy: List[float] = [0.0] * 5
        self.wait_stall: List[float] = [0.0] * 5
        self.l1_conflict_stall: List[float] = [0.0] * 5
        self.axi_stall: List[float] = [0.0] * 5
        self.issued_cmds: List[int] = [0] * 5
        self.retired_cmds: List[int] = [0] * 5

        # L1 & MAC totals
        self.l1_read_lines: int = 0
        self.l1_write_lines: int = 0
        self.l1_bank_hits: List[int] = [0] * sku.l1_num_banks
        self.hw_macs: int = 0

        # AXI subsystem
        self.axi = AxiSubsystemModel(sku, prof)

        # Optional Chrome Trace log
        self.trace_events: List[Dict[str, object]] = []

    def resolve_operand(self, field_val: int) -> int:
        if is_agu_alias(field_val):
            return self.agus[field_val & 0x7].eff_addr()
        return field_val

    def read_sreg(self, addr: int, now: float) -> int:
        slot = addr - _SCALAR_BASE
        if slot == 3:
            return int(now) & 0xFFFF_FFFF
        return self.sregs[slot]


def _iter_mask_bits(mask: int) -> List[int]:
    return [i for i in range(16) if (mask >> i) & 1]


def _vec_eff_lanes(dtype_id: int, sku: SkuHardwareConfig, prof: MicroarchTimingProfile) -> int:
    eb = elem_bytes(dtype_id)
    if eb == 1.0 and prof.vec_pack_int8_to_32b:
        return min(32, 2 * sku.vec_lanes)
    return max(1, min(sku.vec_lanes, int(sku.l1_line_bytes // eb)))


# ---------------------------------------------------------------------------
# Per-Instruction Snapshot & Formula Builders (All 23 P1 Instructions)
# ---------------------------------------------------------------------------

def _build_tma_load_item(state: CoreTimingState, insn: DecodedInsn) -> FifoItem:
    sku = state.sku
    prof = state.prof
    base_id = insn.flags & 0x7
    use_agu_ext = (insn.flags >> 3) & 0x1

    l1_dst = state.resolve_operand(insn.dst)
    if use_agu_ext:
        if not is_agu_alias(insn.src0):
            raise CaIllegalInsnError(insn.pc, insn.raw_u64, "TMA_LOAD_2D(use_agu=1) SRC0 must be @AGU")
        ext_off32 = state.agus[insn.src0 & 0x7].eff_addr()
    else:
        ext_off32 = ((insn.src0 & 0xFFFF) << 16) | (insn.src1 & 0xFFFF)

    ext_base = state.shadow_csr[base_id]
    ext_start = (ext_base + ext_off32) & ((1 << sku.ext_addr_bits) - 1)

    shape = state.shadow_csr[int(CsrId.CSR_TMA_LD_SHAPE)]
    stride = state.shadow_csr[int(CsrId.CSR_TMA_LD_STRIDE)]
    rows = (shape >> 32) & 0xFFFF
    row_bytes = (shape >> 16) & 0xFFFF
    ext_stride_b = (stride >> 16) & 0xFFFF_FFFF
    l1_stride_lines = stride & 0xFFFF

    row_lines = math.ceil(row_bytes / sku.l1_line_bytes) if row_bytes > 0 else 0
    eff_l1_stride = l1_stride_lines if l1_stride_lines != 0 else row_lines
    region = validate_l1_range(insn.pc, l1_dst, rows, row_lines, eff_l1_stride, sku, allow_lut=True)

    if rows == 0 or row_bytes == 0:
        return FifoItem(
            kind="EXEC_CMD",
            pc=insn.pc,
            mnemonic=insn.mnemonic,
            nominal_work=1.0,
            l1_profile=L1AccessProfile.empty(sku.l1_num_banks),
        )

    total_lines = rows * row_lines
    hits = [0] * sku.l1_num_banks
    if region == "L1":
        accumulate_2d_bank_hits(
            hits, l1_dst, rows, row_lines, eff_l1_stride, sku, prof.l1_bank_map_mode, weight=1
        )
        l1_prof = make_l1_profile(hits, read_lines=0, write_lines=total_lines, nominal_cycles=total_lines)
    else:
        l1_prof = L1AccessProfile.empty(sku.l1_num_banks)

    return FifoItem(
        kind="EXEC_CMD",
        pc=insn.pc,
        mnemonic=insn.mnemonic,
        nominal_work=float(total_lines),
        l1_profile=l1_prof,
        axi_op="LOAD",
        ext_start=ext_start,
        rows=rows,
        row_bytes=row_bytes,
        ext_stride_b=ext_stride_b,
    )


def _build_tma_store_item(state: CoreTimingState, insn: DecodedInsn) -> FifoItem:
    sku = state.sku
    prof = state.prof
    base_id = insn.flags & 0x7
    use_agu_ext = (insn.flags >> 3) & 0x1

    if use_agu_ext:
        if not is_agu_alias(insn.dst):
            raise CaIllegalInsnError(insn.pc, insn.raw_u64, "TMA_STORE_2D(use_agu=1) DST must be @AGU")
        ext_off32 = state.agus[insn.dst & 0x7].eff_addr()
    else:
        ext_off32 = ((insn.dst & 0xFFFF) << 16) | (insn.src0 & 0xFFFF)
    l1_src = state.resolve_operand(insn.src1)

    ext_base = state.shadow_csr[base_id]
    ext_start = (ext_base + ext_off32) & ((1 << sku.ext_addr_bits) - 1)

    shape = state.shadow_csr[int(CsrId.CSR_TMA_ST_SHAPE)]
    stride = state.shadow_csr[int(CsrId.CSR_TMA_ST_STRIDE)]
    rows = (shape >> 32) & 0xFFFF
    row_bytes = (shape >> 16) & 0xFFFF
    ext_stride_b = (stride >> 16) & 0xFFFF_FFFF
    l1_stride_lines = stride & 0xFFFF

    row_lines = math.ceil(row_bytes / sku.l1_line_bytes) if row_bytes > 0 else 0
    eff_l1_stride = l1_stride_lines if l1_stride_lines != 0 else row_lines
    validate_l1_range(insn.pc, l1_src, rows, row_lines, eff_l1_stride, sku, allow_lut=False)

    if rows == 0 or row_bytes == 0:
        return FifoItem(
            kind="EXEC_CMD",
            pc=insn.pc,
            mnemonic=insn.mnemonic,
            nominal_work=1.0,
            l1_profile=L1AccessProfile.empty(sku.l1_num_banks),
        )

    total_lines = rows * row_lines
    hits = [0] * sku.l1_num_banks
    accumulate_2d_bank_hits(
        hits, l1_src, rows, row_lines, eff_l1_stride, sku, prof.l1_bank_map_mode, weight=1
    )
    l1_prof = make_l1_profile(hits, read_lines=total_lines, write_lines=0, nominal_cycles=total_lines)

    return FifoItem(
        kind="EXEC_CMD",
        pc=insn.pc,
        mnemonic=insn.mnemonic,
        nominal_work=float(total_lines),
        l1_profile=l1_prof,
        axi_op="STORE",
        ext_start=ext_start,
        rows=rows,
        row_bytes=row_bytes,
        ext_stride_b=ext_stride_b,
    )


def _build_tma_copy_l1_item(state: CoreTimingState, insn: DecodedInsn) -> FifoItem:
    sku = state.sku
    prof = state.prof
    mode_2d = insn.flags & 0x1
    l1_dst = state.resolve_operand(insn.dst)
    l1_src = state.resolve_operand(insn.src0)

    if mode_2d == 0:
        rows = 1
        row_lines = insn.src1
        src_stride = row_lines
        dst_stride = row_lines
    else:
        shape = state.shadow_csr[int(CsrId.CSR_TMA_ST_SHAPE)]
        st_stride = state.shadow_csr[int(CsrId.CSR_TMA_ST_STRIDE)]
        rows = (shape >> 32) & 0xFFFF
        row_bytes = (shape >> 16) & 0xFFFF
        row_lines = math.ceil(row_bytes / sku.l1_line_bytes) if row_bytes > 0 else 0
        src_stride = insn.src1 if insn.src1 != 0 else row_lines
        dst_stride_raw = st_stride & 0xFFFF
        dst_stride = dst_stride_raw if dst_stride_raw != 0 else row_lines

    validate_l1_range(insn.pc, l1_src, rows, row_lines, src_stride, sku, allow_lut=False)
    validate_l1_range(insn.pc, l1_dst, rows, row_lines, dst_stride, sku, allow_lut=False)

    total_lines = rows * row_lines
    if total_lines == 0:
        return FifoItem(
            kind="EXEC_CMD",
            pc=insn.pc,
            mnemonic=insn.mnemonic,
            nominal_work=1.0,
            l1_profile=L1AccessProfile.empty(sku.l1_num_banks),
        )

    rd_hits = [0] * sku.l1_num_banks
    wr_hits = [0] * sku.l1_num_banks
    accumulate_2d_bank_hits(rd_hits, l1_src, rows, row_lines, src_stride, sku, prof.l1_bank_map_mode, 1)
    accumulate_2d_bank_hits(wr_hits, l1_dst, rows, row_lines, dst_stride, sku, prof.l1_bank_map_mode, 1)
    hits = [rd_hits[b] + wr_hits[b] for b in range(sku.l1_num_banks)]

    nominal = float(prof.tma_copy_l1_pipe_stages + total_lines * max(1, prof.tma_copy_l1_cycles_per_line))
    # Generic intra-pipe read/write self-collision (p1_ca_model_lld.md §4.2.1):
    # Applies when pipelined 1 line/cyc copy drives M1 read and M2 write simultaneously on overlapping banks.
    self_overlap = (
        sum(min(rd_hits[b], wr_hits[b]) for b in range(sku.l1_num_banks))
        if prof.tma_copy_l1_cycles_per_line == 1
        else 0
    )
    l1_prof = make_l1_profile(
        hits,
        read_lines=total_lines,
        write_lines=total_lines,
        nominal_cycles=nominal,
        self_overlap_lines=self_overlap,
    )

    return FifoItem(
        kind="EXEC_CMD",
        pc=insn.pc,
        mnemonic=insn.mnemonic,
        nominal_work=nominal,
        l1_profile=l1_prof,
    )


def _build_mxu_gemm_item(state: CoreTimingState, insn: DecodedInsn) -> FifoItem:
    sku = state.sku
    prof = state.prof

    act_dtype = insn.flags & 0xF
    acc_en = (insn.flags >> 4) & 0x1
    wgt_same = (insn.flags >> 5) & 0x1

    mxu_shape = state.shadow_csr[int(CsrId.CSR_MXU_SHAPE)]
    gemv_fold = (mxu_shape >> 46) & 0x1
    wgt_dtype_csr = (mxu_shape >> 42) & 0xF
    m_tiles = (mxu_shape >> 28) & 0x3FFF
    n_tiles = (mxu_shape >> 14) & 0x3FFF
    k_tiles = mxu_shape & 0x3FFF

    eff_wgt_dtype = act_dtype if wgt_same else wgt_dtype_csr
    if prof.isa_subset_mode == "iter1_19" and eff_wgt_dtype != int(DType.INT8):
        raise CaIllegalInsnError(
            insn.pc, insn.raw_u64, f"Iter-1 MXU_GEMM requires eff_wgt_dtype=INT8, got {eff_wgt_dtype}"
        )

    acc_dst = state.resolve_operand(insn.dst)
    l1_a = state.resolve_operand(insn.src0)
    l1_b = state.resolve_operand(insn.src1)

    n_out = m_tiles * n_tiles
    if n_out == 0 or k_tiles == 0:
        validate_acc_range(insn.pc, acc_dst, 1, sku)
        return FifoItem(
            kind="EXEC_CMD",
            pc=insn.pc,
            mnemonic=insn.mnemonic,
            nominal_work=1.0,
            l1_profile=L1AccessProfile.empty(sku.l1_num_banks),
        )

    # Validate ACC and L1 A/B bounds per canonical layouts (#15)
    validate_acc_range(insn.pc, acc_dst, n_out, sku)
    eb_a = elem_bytes(act_dtype)
    eb_b = elem_bytes(eff_wgt_dtype)

    a_rows = m_tiles * sku.m0
    a_row_lines = math.ceil((k_tiles * sku.k0 * eb_a) / sku.l1_line_bytes)
    validate_l1_range(insn.pc, l1_a, a_rows, a_row_lines, a_row_lines, sku, allow_lut=False)

    b_lines_per_block = math.ceil((sku.k0 * sku.n0 * eb_b) / sku.l1_line_bytes)  # 4 for INT8, 2 for INT4
    b_total_lines = k_tiles * n_tiles * b_lines_per_block
    validate_l1_range(insn.pc, l1_b, 1, b_total_lines, b_total_lines, sku, allow_lut=False)

    # Exact closed-form T_mxu aligned with @chip-rtl #24 (P1-2)
    f_k = sku.k_fold_factor
    d_type = 1 if eb_a <= 1.0 else 2
    l_a_tile = math.ceil((sku.m0 * sku.k0 * eb_a) / sku.l1_line_bytes)
    l_b_tile = b_lines_per_block

    c_mac = f_k * d_type
    c_l1_feed = math.ceil((l_a_tile + l_b_tile) / max(1, prof.mxu_l1_rd_lines_per_cyc))
    c_step = max(c_mac, c_l1_feed) if prof.mxu_overlap_l1_compute else (c_mac + c_l1_feed)

    if gemv_fold == 1 and m_tiles == 1:
        n_out_eff = n_tiles
        k_eff = math.ceil(k_tiles / sku.m0)
        hw_macs = n_tiles * k_tiles * sku.k0 * sku.n0  # M=1 effective row
    else:
        n_out_eff = n_out
        k_eff = k_tiles
        hw_macs = m_tiles * n_tiles * k_tiles * sku.m0 * sku.k0 * sku.n0

    t_comp = k_eff * c_step
    t_flush = prof.mxu_acc_flush_cycles
    t_preload = prof.mxu_acc_preload_cycles
    d_pipe = prof.mxu_pipe_drain_cycles
    # 3-stage mac_pe pipeline (rtl/mxu/mac_pe.sv + mxu_top.sv):
    #   acc_en == 0: last_k_can_fire (flush_row_q >= 12) hides D_pipe=3 on intermediate tiles -> t_acc_rw = 16;
    #                command tail adds +D_pipe (3) cycles.
    #   acc_en == 1: single-port ACC must finish D_pipe + 16 = 19 cyc drain+flush before 16-cyc preload ->
    #                target background lower bound = 32 + D_pipe = 35 cyc; Iter-1 serial MXU_PRELOAD_ACC FSM
    #                serializes (D_pipe + 16) flush wait + (16 + 1) preload + T_comp per tile.
    t_acc_rw = (t_flush + t_preload + d_pipe) if acc_en else t_flush
    w4_extra = prof.mxu_w4_dequant_fill if eff_wgt_dtype in (int(DType.INT4), int(DType.UINT4)) else 0

    # CONTRACT-ECO-21C-04: Phase 2A-1 4KB diagonal-interleaved 8x(32x128b) 1R1W IBUF_A (rtl/mxu/mxu_top.sv)
    #   slots = sku.ibuf_a_slots (4 slots = 4 KB, covering K_t <= 256 zero-eviction reuse across n_tiles)
    if prof.mxu_ibuf_a_diag_sram:
        slots = sku.ibuf_a_slots
        num_slices = math.ceil(k_eff / 8)
        slice_fill = 8 if a_row_lines <= 2 else 16
        # MXU_CHK_BOUNDS(1) + initial slice fill(8 or 16) + 1-cyc M3 sync rsp / IBUF_A read align(1)
        t_cold = slice_fill + 2 + w4_extra
        full_s_comp = 8 * c_step
        last_s_k = k_eff - 8 * (num_slices - 1)
        last_s_comp = last_s_k * c_step

        if num_slices == 1:
            if acc_en and prof.mxu_serial_acc_preload:
                t_step_acc = (t_flush + d_pipe) + (t_preload + 1) + t_comp
                nominal = float(
                    t_cold
                    + (t_preload + 1)
                    + t_comp
                    + (n_out_eff - 1) * t_step_acc
                    + t_flush
                    + d_pipe
                    + prof.mxu_drain_cycles
                )
            else:
                t_start = max(t_cold, t_preload if acc_en else 0)
                nominal = float(
                    t_start
                    + t_comp
                    + (n_out_eff - 1) * max(t_comp, t_acc_rw)
                    + t_flush
                    + d_pipe
                    + prof.mxu_drain_cycles
                )
        elif num_slices <= slots:
            # Regime A (2 <= num_slices <= 4): all slices of row-band m stay resident across n_tiles;
            # free slots (slots - num_slices) early-prefetch m+1 slices during earlier n_tiles, and
            # cur_slice_done_rd releases finished slots of m during the last column (k >= 6).
            t_m0_n0 = (num_slices - 1) * max(full_s_comp, slice_fill) + last_s_comp
            tile_steady = max(t_comp, t_acc_rw)
            free_slots = slots - num_slices
            prefilled_m_next = min(free_slots, ((n_tiles - 1) * tile_steady) // slice_fill)
            rem_slices = num_slices - prefilled_m_next
            if rem_slices <= 0:
                t_m_next_n0 = tile_steady
            else:
                # Overlap window during final column of m after k=6 releases slot 0
                overlap_budget = max(0, tile_steady - 6 * c_step)
                refill_span = rem_slices * slice_fill + last_s_comp - overlap_budget
                # When refill extends past tile_steady on K8, add 3-cyc M3 rsp + sync read alignment
                m_switch_sync = 3 if (refill_span > tile_steady and full_s_comp < slice_fill) else 0
                t_m_next_n0 = max(tile_steady, refill_span + m_switch_sync)

            if acc_en and prof.mxu_serial_acc_preload:
                t_step_acc = (t_flush + d_pipe) + (t_preload + 1) + t_comp
                nominal = float(
                    t_cold
                    + (t_preload + 1)
                    + t_m0_n0
                    + (n_out_eff - 1) * t_step_acc
                    + t_flush
                    + d_pipe
                    + prof.mxu_drain_cycles
                )
            else:
                if gemv_fold == 1 and m_tiles == 1:
                    tile_sum = t_m0_n0 + (n_out_eff - 1) * tile_steady
                else:
                    tile_sum = (
                        t_m0_n0
                        + (n_tiles - 1) * tile_steady
                        + (m_tiles - 1) * (t_m_next_n0 + (n_tiles - 1) * tile_steady)
                    )
                nominal = float(t_cold + tile_sum + t_flush + d_pipe + prof.mxu_drain_cycles)
        else:
            # Regime B (num_slices >= 5): 4-slot sliding-window streaming with 3-slice lookahead
            full_s_cyc = max(full_s_comp, slice_fill)
            tile_nonlast = (num_slices - 1) * full_s_cyc + max(last_s_comp, slice_fill)
            tile_last = (num_slices - 1) * full_s_cyc + last_s_comp
            if acc_en and prof.mxu_serial_acc_preload:
                t_step_acc = (t_flush + d_pipe) + (t_preload + 1) + tile_nonlast
                nominal = float(
                    t_cold
                    + (t_preload + 1)
                    + (n_out_eff - 1) * t_step_acc
                    + tile_last
                    + t_flush
                    + d_pipe
                    + prof.mxu_drain_cycles
                )
            else:
                nominal = float(
                    t_cold
                    + (n_out_eff - 1) * max(tile_nonlast, t_acc_rw)
                    + tile_last
                    + t_flush
                    + d_pipe
                    + prof.mxu_drain_cycles
                )
    # Iter-1 legacy 2KB IBUF_A capacity threshold (a_row_lines <= 4)
    elif prof.mxu_ibuf_a_fast_max_stride > 0 and a_row_lines > prof.mxu_ibuf_a_fast_max_stride:
        # Slow mode: per output tile fetches 16 lines at 1 line/cyc for each 4-k_t block
        k_blocks = math.ceil(k_eff / 4)
        t_tile_slow = k_blocks * prof.mxu_slow_a_block_cycles + t_comp
        if acc_en and prof.mxu_serial_acc_preload:
            t_start = prof.mxu_fill_cycles + w4_extra + t_preload + 1
            t_step_slow = (
                max(prof.mxu_slow_a_block_cycles, t_flush + d_pipe)
                + (t_preload + 1)
                + (k_blocks - 1) * prof.mxu_slow_a_block_cycles
                + t_comp
            )
            nominal = float(
                t_start
                + t_tile_slow
                + (n_out_eff - 1) * t_step_slow
                + t_flush
                + d_pipe
                + prof.mxu_drain_cycles
            )
        else:
            t_start = max(prof.mxu_fill_cycles + w4_extra, t_preload if acc_en else 0)
            nominal = float(
                t_start
                + t_tile_slow
                + (n_out_eff - 1) * max(t_tile_slow, t_acc_rw)
                + t_flush
                + d_pipe
                + prof.mxu_drain_cycles
            )
    else:
        a_fill_cyc = math.ceil((sku.m0 * a_row_lines) / 4) if prof.mxu_fast_a_refill_per_mt else 0
        t_fill_eff = max(prof.mxu_fill_cycles + w4_extra, a_fill_cyc + 2 if a_fill_cyc > 0 else 0)
        if acc_en and prof.mxu_serial_acc_preload:
            t_start = t_fill_eff + t_preload + 1
            t_step_acc = (t_flush + d_pipe) + (t_preload + 1) + t_comp
            mt_refill_extra = (
                (m_tiles - 1) * max(0, a_fill_cyc - (t_flush + d_pipe))
                if (prof.mxu_fast_a_refill_per_mt and m_tiles > 1)
                else 0
            )
            nominal = float(
                t_start
                + t_comp
                + (n_out_eff - 1) * t_step_acc
                + mt_refill_extra
                + t_flush
                + d_pipe
                + prof.mxu_drain_cycles
            )
        else:
            t_start = max(t_fill_eff, t_preload if acc_en else 0)
            mt_refill_extra = (m_tiles - 1) * a_fill_cyc if (prof.mxu_fast_a_refill_per_mt and m_tiles > 1) else 0
            nominal = float(
                t_start
                + t_comp
                + (n_out_eff - 1) * max(t_comp, t_acc_rw)
                + mt_refill_extra
                + t_flush
                + d_pipe
                + prof.mxu_drain_cycles
            )

    # L1 bank hits: A reused N_tiles times across output columns, B reused M_tiles times across rows
    hits = [0] * sku.l1_num_banks
    accumulate_2d_bank_hits(
        hits, l1_a, a_rows, a_row_lines, a_row_lines, sku, prof.l1_bank_map_mode, weight=n_tiles
    )
    accumulate_2d_bank_hits(
        hits, l1_b, 1, b_total_lines, b_total_lines, sku, prof.l1_bank_map_mode, weight=m_tiles
    )
    bpg = sku.banks_per_group
    ag_bgs = 0
    for g in range(sku.l1_bank_groups):
        if sum(hits[g * bpg : (g + 1) * bpg]) > 0:
            ag_bgs |= (1 << g)
    total_rd_lines = (a_rows * a_row_lines * n_tiles) + (b_total_lines * m_tiles)
    l1_prof = make_l1_profile(
        hits,
        read_lines=total_rd_lines,
        write_lines=0,
        nominal_cycles=nominal,
        atomic_group_bgs=ag_bgs,
    )

    return FifoItem(
        kind="EXEC_CMD",
        pc=insn.pc,
        mnemonic=insn.mnemonic,
        nominal_work=nominal,
        l1_profile=l1_prof,
        hw_macs=hw_macs,
    )


def _build_ppu_store_item(state: CoreTimingState, insn: DecodedInsn) -> FifoItem:
    sku = state.sku
    prof = state.prof

    out_dtype = insn.flags & 0xF
    bias_en = (insn.flags >> 4) & 0x1

    mxu_shape = state.shadow_csr[int(CsrId.CSR_MXU_SHAPE)]
    m_tiles = (mxu_shape >> 28) & 0x3FFF
    n_tiles = (mxu_shape >> 14) & 0x3FFF
    n_out = m_tiles * n_tiles

    ppu_attr = state.shadow_csr[int(CsrId.CSR_PPU_ATTR)]
    res_l1_addr = (ppu_attr >> 32) & 0xFFFF
    dst_stride_raw = (ppu_attr >> 16) & 0xFFFF
    res_dtype = (ppu_attr >> 12) & 0xF
    postop_id = (ppu_attr >> 2) & 0x3
    quant_id = ppu_attr & 0x3

    quant_csr = state.shadow_csr[int(CsrId.CSR_QUANT_0) + quant_id]
    postop_csr = state.shadow_csr[int(CsrId.CSR_POSTOP_0) + postop_id]
    gran = (quant_csr >> 40) & 0x3
    scale_l1_addr = (quant_csr >> 16) & 0xFFFF
    zp_l1_addr = quant_csr & 0xFFFF
    res_add_en = (postop_csr >> 37) & 0x1

    l1_dst = state.resolve_operand(insn.dst)
    acc_src = state.resolve_operand(insn.src0)
    l1_bias = state.resolve_operand(insn.src1)

    if n_out == 0:
        validate_acc_range(insn.pc, acc_src, 1, sku)
        return FifoItem(
            kind="EXEC_CMD",
            pc=insn.pc,
            mnemonic=insn.mnemonic,
            nominal_work=1.0,
            l1_profile=L1AccessProfile.empty(sku.l1_num_banks),
        )

    validate_acc_range(insn.pc, acc_src, n_out, sku)
    eb_out = elem_bytes(out_dtype)
    out_rows = m_tiles * sku.m0
    out_row_lines = math.ceil((n_tiles * sku.n0 * eb_out) / sku.l1_line_bytes)
    eff_dst_stride = dst_stride_raw if dst_stride_raw != 0 else out_row_lines
    validate_l1_range(insn.pc, l1_dst, out_rows, out_row_lines, eff_dst_stride, sku, allow_lut=False)

    hits = [0] * sku.l1_num_banks
    wr_hits = [0] * sku.l1_num_banks
    res_rd_hits = [0] * sku.l1_num_banks
    read_lines = 0
    write_lines = out_rows * out_row_lines
    accumulate_2d_bank_hits(
        wr_hits, l1_dst, out_rows, out_row_lines, eff_dst_stride, sku, prof.l1_bank_map_mode, 1
    )
    for b in range(sku.l1_num_banks):
        hits[b] += wr_hits[b]

    l_bias = 0
    if bias_en:
        bias_lines = 2 * n_tiles  # N_t * 16 * 4B / 32B
        validate_l1_range(insn.pc, l1_bias, 1, bias_lines, bias_lines, sku, allow_lut=False)
        accumulate_2d_bank_hits(hits, l1_bias, 1, bias_lines, bias_lines, sku, prof.l1_bank_map_mode, 1)
        read_lines += bias_lines
        l_bias = math.ceil(bias_lines / max(1, prof.ppu_bias_lines_per_cyc)) * prof.ppu_param_cycles_per_line

    # Per #15 ruling: gran=1 ALWAYS reads both scale (N_t lines) & zp (N_t lines); NEVER special-case zp_l1_addr==0
    l_qparam = 0
    if gran == 1:
        q_lines = n_tiles  # N_t * 16 * 2B / 32B
        validate_l1_range(insn.pc, scale_l1_addr, 1, q_lines, q_lines, sku, allow_lut=False)
        validate_l1_range(insn.pc, zp_l1_addr, 1, q_lines, q_lines, sku, allow_lut=False)
        accumulate_2d_bank_hits(hits, scale_l1_addr, 1, q_lines, q_lines, sku, prof.l1_bank_map_mode, 1)
        accumulate_2d_bank_hits(hits, zp_l1_addr, 1, q_lines, q_lines, sku, prof.l1_bank_map_mode, 1)
        read_lines += 2 * q_lines
        l_qparam = 2 * q_lines * prof.ppu_param_cycles_per_line

    l_res = 0
    if res_add_en:
        eb_res = elem_bytes(res_dtype) if res_dtype in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12) else eb_out
        res_row_lines = math.ceil((n_tiles * sku.n0 * eb_res) / sku.l1_line_bytes)
        res_stride = dst_stride_raw if dst_stride_raw != 0 else res_row_lines
        validate_l1_range(insn.pc, res_l1_addr, out_rows, res_row_lines, res_stride, sku, allow_lut=False)
        accumulate_2d_bank_hits(
            res_rd_hits, res_l1_addr, out_rows, res_row_lines, res_stride, sku, prof.l1_bank_map_mode, 1
        )
        for b in range(sku.l1_num_banks):
            hits[b] += res_rd_hits[b]
        read_lines += out_rows * res_row_lines
        l_res = 0 if prof.ppu_overlap_res_read else 1

    w_ppu = max(1, min(prof.ppu_elems_per_cyc, int((prof.ppu_wr_lines_per_cyc * sku.l1_line_bytes) // eb_out)))
    row_cyc = prof.ppu_cycles_per_row + (prof.ppu_res_extra_cycles_per_row if res_add_en else 0)
    stream_cycles = n_out * math.ceil((sku.m0 * sku.n0) / w_ppu) * row_cyc
    preload_tail = prof.ppu_preload_tail_cycles if (l_bias + l_qparam) > 0 else 0
    nominal = float(l_bias + l_qparam + preload_tail + l_res + stream_cycles + prof.ppu_pipe_stages)

    # Generic intra-pipe read/write self-collision when pipelined M5 residual & M6 output share banks
    self_overlap = (
        sum(min(res_rd_hits[b], wr_hits[b]) for b in range(sku.l1_num_banks))
        if (res_add_en and prof.ppu_cycles_per_row == 1)
        else 0
    )
    l1_prof = make_l1_profile(
        hits,
        read_lines=read_lines,
        write_lines=write_lines,
        nominal_cycles=nominal,
        self_overlap_lines=self_overlap,
    )
    return FifoItem(
        kind="EXEC_CMD",
        pc=insn.pc,
        mnemonic=insn.mnemonic,
        nominal_work=nominal,
        l1_profile=l1_prof,
    )


def _build_vec_item(state: CoreTimingState, insn: DecodedInsn) -> FifoItem:
    sku = state.sku
    prof = state.prof
    mnem = insn.mnemonic

    vec_shape = state.shadow_csr[int(CsrId.CSR_VEC_SHAPE)]
    row_bcast_en = (vec_shape >> 47) & 0x1
    rows = (vec_shape >> 32) & 0x7FFF
    vec_len = (vec_shape >> 16) & 0xFFFF
    row_stride_raw = vec_shape & 0xFFFF

    dst = state.resolve_operand(insn.dst)
    src0 = state.resolve_operand(insn.src0)
    src1 = state.resolve_operand(insn.src1)

    # Check illegal scalar addresses > 0xF0FF (P0-4)
    for op_val in (dst, src0):
        if op_val > _SCALAR_END:
            raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"{mnem} operand 0x{op_val:04x} > 0xF0FF")

    uses_src1_addr = mnem in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_FMA", "VEC_MAX")
    if uses_src1_addr:
        if src1 > _SCALAR_END:
            raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"{mnem} SRC1 0x{src1:04x} > 0xF0FF")
        src1_scalar = (insn.flags >> 4) & 0x1
        if src1_scalar == 1 and not is_sreg_addr(src1):
            raise CaIllegalInsnError(
                insn.pc, insn.raw_u64, f"{mnem}(src1_scalar=1) SRC1=0x{src1:04x} outside [0xF000,0xF0FF]"
            )

    # 1-lane scalar degradation check
    if uses_src1_addr:
        all_scalar = is_sreg_addr(dst) and is_sreg_addr(src0) and is_sreg_addr(src1)
    elif mnem in ("VEC_CAST", "VEC_SFU"):
        all_scalar = is_sreg_addr(dst) and is_sreg_addr(src0)
    else:
        all_scalar = False

    if all_scalar:
        if dst < _SCALAR_BASE + 4:
            raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"{mnem} cannot write read-only S0..S3")
        lat = float(prof.vec_sfu_pipe_stages if mnem == "VEC_SFU" else prof.vec_scalar_latency)
        return FifoItem(
            kind="EXEC_CMD",
            pc=insn.pc,
            mnemonic=mnem,
            nominal_work=lat,
            l1_profile=L1AccessProfile.empty(sku.l1_num_banks),
        )

    # Special rule: VEC_REDUCE writing S4..S255 requires rows == 1
    if mnem == "VEC_REDUCE" and is_sreg_addr(dst):
        if dst < _SCALAR_BASE + 4:
            raise CaIllegalInsnError(insn.pc, insn.raw_u64, "VEC_REDUCE cannot write read-only S0..S3")
        if rows != 1:
            raise CaIllegalInsnError(
                insn.pc, insn.raw_u64, f"VEC_REDUCE writing scalar DST requires rows==1, got {rows}"
            )

    if rows == 0 or vec_len == 0:
        return FifoItem(
            kind="EXEC_CMD",
            pc=insn.pc,
            mnemonic=mnem,
            nominal_work=1.0,
            l1_profile=L1AccessProfile.empty(sku.l1_num_banks),
        )

    hits = [0] * sku.l1_num_banks
    read_lines = 0
    write_lines = 0

    if mnem == "VEC_CAST":
        dst_dt = insn.flags & 0xF
        src_dt = insn.src1 & 0xF
        eb_src = elem_bytes(src_dt)
        eb_dst = elem_bytes(dst_dt)
        w_eff = min(_vec_eff_lanes(src_dt, sku, prof), _vec_eff_lanes(dst_dt, sku, prof))
        b_row = math.ceil(vec_len / w_eff)
        nominal = float(prof.vec_alu_pipe_stages + rows * b_row)
        src_rl = math.ceil((vec_len * eb_src) / sku.l1_line_bytes)
        dst_rl = math.ceil((vec_len * eb_dst) / sku.l1_line_bytes)
        s_stride = row_stride_raw if row_stride_raw != 0 else src_rl
        d_stride = row_stride_raw if row_stride_raw != 0 else dst_rl
        if not is_sreg_addr(src0):
            validate_l1_range(insn.pc, src0, rows, src_rl, s_stride, sku)
            accumulate_2d_bank_hits(hits, src0, rows, src_rl, s_stride, sku, prof.l1_bank_map_mode, 1)
            read_lines += rows * src_rl
        if not is_sreg_addr(dst):
            validate_l1_range(insn.pc, dst, rows, dst_rl, d_stride, sku)
            accumulate_2d_bank_hits(hits, dst, rows, dst_rl, d_stride, sku, prof.l1_bank_map_mode, 1)
            write_lines += rows * dst_rl
    else:
        dt = insn.flags & 0xF
        eb = elem_bytes(dt)
        row_lines = math.ceil((vec_len * eb) / sku.l1_line_bytes)
        # P1-3: row_stride_lines == 0 defaults to ceil(vec_len * elem_B / 32)
        eff_stride = row_stride_raw if row_stride_raw != 0 else row_lines
        w_eff = _vec_eff_lanes(dt, sku, prof)
        b_row = math.ceil(vec_len / w_eff)

        if mnem in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX"):
            src1_is_s = ((insn.flags >> 4) & 0x1) == 1 or is_sreg_addr(src1)
            cyc_per_beat = prof.vec_scalar_src1_cycles_per_beat if src1_is_s else prof.vec_cycles_per_beat
            if (
                prof.vec_single_m7_i32_ii2
                and eb >= 4.0
                and not src1_is_s
                and not is_sreg_addr(src0)
                and not row_bcast_en
            ):
                cyc_per_beat = max(cyc_per_beat, 2)
            extra_ovh = (
                max(0, prof.vec_chk_and_fetch_overhead - (1 if src1_is_s else 0))
                if prof.vec_chk_and_fetch_overhead > 0
                else 0
            )
            nominal = float(prof.vec_alu_pipe_stages + extra_ovh + rows * b_row * cyc_per_beat)
        elif mnem == "VEC_FMA":
            nominal = float(prof.vec_fma_pipe_stages + rows * b_row)
        elif mnem == "VEC_REDUCE":
            acc_to_dst = (insn.flags >> 4) & 0x1
            nominal = float(1 + rows * b_row + prof.vec_reduce_tree_stages + (1 if acc_to_dst else 0))
        elif mnem == "VEC_SFU":
            sfu_lanes = max(1, prof.vec_sfu_lanes)
            nominal = float(prof.vec_sfu_pipe_stages + rows * math.ceil(vec_len / sfu_lanes))
        else:
            raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"Unhandled VEC op {mnem}")

        # SRC0 L1 read (unless scalar S0..S255)
        if not is_sreg_addr(src0):
            validate_l1_range(insn.pc, src0, rows, row_lines, eff_stride, sku)
            accumulate_2d_bank_hits(hits, src0, rows, row_lines, eff_stride, sku, prof.l1_bank_map_mode, 1)
            read_lines += rows * row_lines

        # SRC1 L1 read (for binary/ternary ALU ops)
        if uses_src1_addr:
            src1_scalar = (insn.flags >> 4) & 0x1
            if src1_scalar == 0 and not is_sreg_addr(src1):
                if row_bcast_en:
                    # P1-4: packed 1D [rows] vector at byte offset src1 * 32 + r * elem_B
                    bcast_lines = math.ceil((rows * eb) / sku.l1_line_bytes)
                    validate_l1_range(insn.pc, src1, 1, bcast_lines, bcast_lines, sku)
                    accumulate_2d_bank_hits(hits, src1, 1, bcast_lines, bcast_lines, sku, prof.l1_bank_map_mode, 1)
                    read_lines += bcast_lines
                else:
                    validate_l1_range(insn.pc, src1, rows, row_lines, eff_stride, sku)
                    accumulate_2d_bank_hits(hits, src1, rows, row_lines, eff_stride, sku, prof.l1_bank_map_mode, 1)
                    read_lines += rows * row_lines

        # DST L1 write (and RMW read for VEC_FMA)
        if not is_sreg_addr(dst):
            if mnem == "VEC_REDUCE":
                red_func = insn.src1 & 0xF
                out_eb = (eb + 2.0) if red_func in (4, 5) else eb  # ARGMAX/ARGMIN outputs (val, u16)
                out_lines = math.ceil((rows * out_eb) / sku.l1_line_bytes)
                validate_l1_range(insn.pc, dst, 1, out_lines, out_lines, sku)
                accumulate_2d_bank_hits(hits, dst, 1, out_lines, out_lines, sku, prof.l1_bank_map_mode, 1)
                write_lines += out_lines
            else:
                validate_l1_range(insn.pc, dst, rows, row_lines, eff_stride, sku)
                w_mult = 2 if mnem == "VEC_FMA" else 1
                accumulate_2d_bank_hits(
                    hits, dst, rows, row_lines, eff_stride, sku, prof.l1_bank_map_mode, w_mult
                )
                write_lines += rows * row_lines
                if mnem == "VEC_FMA":
                    read_lines += rows * row_lines

    l1_prof = make_l1_profile(hits, read_lines=read_lines, write_lines=write_lines, nominal_cycles=nominal)
    return FifoItem(
        kind="EXEC_CMD",
        pc=insn.pc,
        mnemonic=mnem,
        nominal_work=nominal,
        l1_profile=l1_prof,
    )


# ---------------------------------------------------------------------------
# Frontend Issue Step
# ---------------------------------------------------------------------------

_PIPE_NAME_TO_ID: Dict[str, int] = {
    "TMA_LD": int(PipeId.TMA_LD),
    "TMA_ST": int(PipeId.TMA_ST),
    "MXU": int(PipeId.MXU),
    "PPU": int(PipeId.PPU),
    "VEC": int(PipeId.VEC),
}


def _try_issue_one_insn(
    state: CoreTimingState,
    insns: Sequence[DecodedInsn],
    t_now: float,
) -> str:
    """Issue one instruction at state.pc; returns ISSUED / FIFO_FULL_STALL / ISSUE_WAIT_BLOCKED / HALT_ISSUED."""
    sku = state.sku
    prof = state.prof

    if state.pc < 0 or state.pc >= len(insns):
        raise CaWatchdogTimeoutError(
            int(t_now), state.pc, len(insns), "PC ran past instruction stream without HALT"
        )
    if state.dynamic_insn_count >= prof.max_dynamic_insns:
        raise CaWatchdogTimeoutError(
            int(t_now), state.pc, prof.max_dynamic_insns, "Exceeded max_dynamic_insns limit"
        )

    insn = insns[state.pc]
    mnem = insn.mnemonic

    # Check FIFO availability BEFORE mutating state if the instruction enqueues to a pipe FIFO
    target_pipe: Optional[int] = None
    if mnem == "SET_EVENT":
        target_pipe = insn.flags & 0x7
    elif mnem == "WAIT_EVENT":
        dst_pipe = insn.flags & 0x7
        if dst_pipe != int(PipeId.ISSUE):
            target_pipe = dst_pipe
    elif insn.pipe_name in _PIPE_NAME_TO_ID:
        target_pipe = _PIPE_NAME_TO_ID[insn.pipe_name]

    if target_pipe is not None and len(state.fifos[target_pipe]) >= prof.pipe_fifo_depth:
        return "FIFO_FULL_STALL"

    # Space is guaranteed -> commit issue
    state.dynamic_insn_count += 1
    state.frontend_issue_cycles += 1

    if mnem == "NOP":
        state.pc += 1
        return "ISSUED"

    if mnem == "CFG_SETI":
        state.shadow_csr[insn.flags] = insn.imm48
        state.pc += 1
        return "ISSUED"

    if mnem == "MOVI":
        is_fp16_low = insn.flags & 0x1
        val = insn.src1 if is_fp16_low else (((insn.src0 & 0xFFFF) << 16) | (insn.src1 & 0xFFFF))
        state.sregs[insn.dst - _SCALAR_BASE] = val & 0xFFFF_FFFF
        state.pc += 1
        return "ISSUED"

    if mnem == "AGU_INIT":
        slot = insn.flags & 0x7
        mode = (insn.flags >> 3) & 0x1
        rst_on_exit = (insn.flags >> 4) & 0x1
        agu = state.agus[slot]
        agu.mode = mode
        agu.reset_on_exit = rst_on_exit
        agu.pp_phase = 0
        agu.pp_lvl_mask = insn.src1 & 0xF
        agu.reset_lvl = (insn.src1 >> 4) & 0x3
        if mode == 0:
            agu.base_acc = ((insn.dst & 0xFFFF) << 16) | (insn.src0 & 0xFFFF)
            agu.pp_xor = 0
        else:
            agu.base_acc = insn.src0 & 0xFFFF
            agu.pp_xor = insn.dst & 0xFFFF
        agu.init_saved = agu.base_acc
        agu.pp_saved = 0
        state.pc += 1
        return "ISSUED"

    if mnem == "AGU_STEP":
        slot = insn.flags & 0x7
        lvl = (insn.flags >> 3) & 0x3
        raw32 = ((insn.dst & 0xFFFF) << 16) | (insn.src0 & 0xFFFF)
        step_i32 = raw32 - 0x1_0000_0000 if (raw32 & 0x8000_0000) else raw32
        state.agus[slot].steps[lvl] = step_i32
        state.pc += 1
        return "ISSUED"

    if mnem == "LOOP_BEGIN":
        lvl = insn.flags & 0x3
        dyn_sreg = (insn.flags >> 2) & 0x1
        end_pc_off = insn.src0
        if len(state.loop_stack) >= sku.hw_loop_levels:
            raise CaLoopStackError(insn.pc, lvl, len(state.loop_stack), "Loop stack overflow (>4)")
        if any(f.lvl == lvl for f in state.loop_stack):
            raise CaLoopStackError(insn.pc, lvl, len(state.loop_stack), f"Duplicate active loop lvl={lvl}")
        cnt = state.read_sreg(insn.dst, t_now) if dyn_sreg else insn.dst
        if cnt == 0:
            target_pc = insn.pc + 1 + end_pc_off
            if target_pc > len(insns):
                raise CaLoopStackError(insn.pc, lvl, len(state.loop_stack), "LOOP_BEGIN end_pc_off OOB")
            state.pc = target_pc
            return "ISSUED"
        # Snapshot base_acc at LOOP_BEGIN entry for nested reset_on_exit (P1-1)
        for agu in state.agus:
            if agu.reset_on_exit and agu.reset_lvl == lvl:
                agu.init_saved = agu.base_acc
                agu.pp_saved = agu.pp_phase
        state.loop_stack.append(LoopFrame(lvl=lvl, start_pc=insn.pc + 1, cnt=cnt, init_cnt=cnt))
        state.pc += 1
        return "ISSUED"

    if mnem == "LOOP_END":
        lvl = insn.flags & 0x3
        upd_mask = insn.dst & 0xFF
        if not state.loop_stack or state.loop_stack[-1].lvl != lvl:
            raise CaLoopStackError(
                insn.pc, lvl, len(state.loop_stack), "LOOP_END stack empty or level mismatch"
            )
        frame = state.loop_stack[-1]
        if frame.cnt > 1:
            frame.cnt -= 1
            for s in range(sku.agu_slots):
                if (upd_mask >> s) & 1:
                    agu = state.agus[s]
                    if agu.mode == 1:
                        step16 = agu.steps[lvl] & 0xFFFF
                        if step16 >= 0x8000:
                            step16 -= 0x10000
                        agu.base_acc = (agu.base_acc + step16) & 0xFFFF
                    else:
                        agu.base_acc = (agu.base_acc + agu.steps[lvl]) & 0xFFFF_FFFF
                    if (agu.pp_lvl_mask >> lvl) & 1:
                        agu.pp_phase ^= 1
            state.pc = frame.start_pc
        else:
            state.loop_stack.pop()
            for agu in state.agus:
                if agu.reset_on_exit and agu.reset_lvl == lvl:
                    agu.base_acc = agu.init_saved
                    agu.pp_phase = agu.pp_saved
            state.pc += 1
        return "ISSUED"

    if mnem == "SET_EVENT":
        assert target_pipe is not None
        state.fifos[target_pipe].append(
            FifoItem(kind="SET_EVENT", pc=insn.pc, mnemonic=mnem, event_mask=insn.dst)
        )
        state.pc += 1
        return "ISSUED"

    if mnem == "WAIT_EVENT":
        dst_pipe = insn.flags & 0x7
        consume_en = (insn.flags >> 3) & 0x1
        if dst_pipe == int(PipeId.ISSUE):
            # Frontend ISSUE-level sync
            bits = _iter_mask_bits(insn.dst)
            if all(state.evt_cnt[i] > 0 for i in bits):
                if consume_en:
                    for i in bits:
                        state.evt_cnt[i] -= 1
                state.pc += 1
                return "ISSUED"
            state.issue_wait_mask = insn.dst
            state.issue_wait_consume = consume_en
            state.issue_wait_since = t_now
            state.pc += 1
            return "ISSUE_WAIT_BLOCKED"
        assert target_pipe is not None
        state.fifos[target_pipe].append(
            FifoItem(
                kind="WAIT_EVENT",
                pc=insn.pc,
                mnemonic=mnem,
                event_mask=insn.dst,
                consume_en=consume_en,
            )
        )
        state.pc += 1
        return "ISSUED"

    if mnem == "HALT":
        state.halted = True
        state.completion_code = insn.dst
        state.pc += 1
        return "HALT_ISSUED"

    # Execution instructions
    assert target_pipe is not None
    if mnem == "TMA_LOAD_2D":
        item = _build_tma_load_item(state, insn)
    elif mnem == "TMA_STORE_2D":
        item = _build_tma_store_item(state, insn)
    elif mnem == "TMA_COPY_L1":
        item = _build_tma_copy_l1_item(state, insn)
    elif mnem == "MXU_GEMM":
        item = _build_mxu_gemm_item(state, insn)
    elif mnem == "PPU_STORE":
        item = _build_ppu_store_item(state, insn)
    elif insn.pipe_name == "VEC":
        item = _build_vec_item(state, insn)
    else:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"Unsupported execution mnemonic {mnem}")

    state.fifos[target_pipe].append(item)
    state.issued_cmds[target_pipe] += 1
    state.pc += 1
    return "ISSUED"


# ---------------------------------------------------------------------------
# Main Event-Driven 5-Pipe Simulation Loop
# ---------------------------------------------------------------------------

def _start_exec_cmd(state: CoreTimingState, p: int, item: FifoItem, t_now: float) -> ActiveCmd:
    axi_end = t_now
    if item.axi_op == "LOAD":
        axi_end = state.axi.schedule_tma_load(
            item.ext_start, item.rows, item.row_bytes, item.ext_stride_b, t_now
        )
    elif item.axi_op == "STORE":
        axi_end = state.axi.schedule_tma_store(
            item.ext_start, item.rows, item.row_bytes, item.ext_stride_b, t_now
        )

    l1p = item.l1_profile
    if l1p is not None:
        state.l1_read_lines += l1p.read_lines
        state.l1_write_lines += l1p.write_lines
        for b, h in enumerate(l1p.bank_hits):
            state.l1_bank_hits[b] += h
    state.hw_macs += item.hw_macs

    return ActiveCmd(
        item=item,
        start_cycle=t_now,
        rem_work=item.nominal_work,
        axi_min_end_cycle=axi_end,
        bank_rate=l1p.bank_rate if l1p is not None else None,
        rho_self=l1p.rho_self if l1p is not None else 1.0,
        atomic_group_bgs=l1p.atomic_group_bgs if l1p is not None else 0,
    )


def _classify_bottleneck(
    total_cycles: int,
    pipe_utils: List[float],
    l1_conflict_total: int,
    frontend_stall_total: int,
    axi_bw_util: float,
) -> BottleneckClass:
    cyc = max(1, total_cycles)
    if (l1_conflict_total / cyc) > 0.10:
        return BottleneckClass.L1_CONFLICT_BOUND
    if (frontend_stall_total / cyc) > 0.30 and max(pipe_utils) < 0.40:
        return BottleneckClass.FRONTEND_ISSUE_BOUND
    u_ld, u_st, u_mxu, u_ppu, u_vec = pipe_utils
    if u_mxu >= max(u_ld, u_st, u_ppu, u_vec) and u_mxu >= 0.45:
        return BottleneckClass.COMPUTE_BOUND
    if max(u_ld, u_st) >= 0.45:
        return BottleneckClass.AXI_BW_BOUND if axi_bw_util >= 0.50 else BottleneckClass.AXI_LATENCY_BOUND
    if max(u_ppu, u_vec) >= 0.45:
        return BottleneckClass.PPU_VEC_BOUND
    return BottleneckClass.SYNC_BUBBLE_BOUND


def run_simulation(
    insns: Sequence[DecodedInsn],
    sku: SkuHardwareConfig,
    prof: MicroarchTimingProfile,
    meta: Optional[WorkloadMeta] = None,
    *,
    record_trace: bool = False,
) -> CaSimResult:
    """Run piecewise-constant discrete-event timing simulation on decoded P1 instructions."""
    if meta is None:
        meta = WorkloadMeta()
    state = CoreTimingState(sku, prof, meta)

    t_now: float = (
        state.axi.schedule_ifetch_cold_fill(len(insns) * 8) + float(prof.ifetch_cold_start_cycles)
        if (prof.model_ifetch_axi and len(insns) > 0)
        else 0.0
    )
    state.frontend_next_cycle = t_now

    pipe_names = ("TMA_LD", "TMA_ST", "MXU", "PPU", "VEC")

    while True:
        # ── Step A: Fixed-point zero-delay state transitions at t_now ──
        progressed = True
        while progressed:
            progressed = False

            # A1. Retire completed active commands
            for p in range(5):
                act = state.active[p]
                if act is not None and act.is_complete(t_now):
                    state.retired_cmds[p] += 1
                    if record_trace:
                        state.trace_events.append(
                            {
                                "name": f"{act.item.mnemonic}@PC{act.item.pc}",
                                "cat": pipe_names[p],
                                "ph": "X",
                                "pid": 0,
                                "tid": p + 1,
                                "ts": round(act.start_cycle, 3),
                                "dur": round(max(0.0, t_now - act.start_cycle), 3),
                            }
                        )
                    state.active[p] = None
                    progressed = True

            # A2. Drain SET_EVENT / WAIT_EVENT at pipe FIFO heads & start next EXEC_CMD
            for p in range(5):
                if state.active[p] is not None:
                    continue
                if t_now < state.pipe_ready_cycle[p] - _EPS:
                    continue
                while state.fifos[p]:
                    if t_now < state.pipe_ready_cycle[p] - _EPS:
                        break
                    head = state.fifos[p][0]
                    if head.kind == "SET_EVENT":
                        bits = _iter_mask_bits(head.event_mask)
                        if any(state.evt_cnt[i] >= sku.event_max_count for i in bits):
                            raise CaEventOverflowError(head.pc, head.event_mask, int(t_now))
                        for i in bits:
                            state.evt_cnt[i] += 1
                        state.fifos[p].popleft()
                        if state.fifo_stall_since is not None:
                            state.frontend_fifo_stall += (t_now - state.fifo_stall_since)
                            state.fifo_stall_since = None
                        if prof.pipe_event_handoff_cycles > 0:
                            state.pipe_ready_cycle[p] = max(state.pipe_ready_cycle[p], t_now + 1.0)
                        progressed = True
                    elif head.kind == "WAIT_EVENT":
                        bits = _iter_mask_bits(head.event_mask)
                        if all(state.evt_cnt[i] > 0 for i in bits):
                            if head.consume_en:
                                for i in bits:
                                    state.evt_cnt[i] -= 1
                            was_blocked = state.blocked_wait_since[p] is not None
                            if was_blocked:
                                state.wait_stall[p] += (t_now - state.blocked_wait_since[p])
                                state.blocked_wait_since[p] = None
                            state.fifos[p].popleft()
                            if state.fifo_stall_since is not None:
                                state.frontend_fifo_stall += (t_now - state.fifo_stall_since)
                                state.fifo_stall_since = None
                            if prof.pipe_event_handoff_cycles > 0:
                                delay = float(prof.pipe_event_handoff_cycles if was_blocked else 1)
                                state.pipe_ready_cycle[p] = max(state.pipe_ready_cycle[p], t_now + delay)
                            progressed = True
                        else:
                            if state.blocked_wait_since[p] is None:
                                state.blocked_wait_since[p] = t_now
                            break
                    else:
                        item = state.fifos[p].popleft()
                        if state.fifo_stall_since is not None:
                            state.frontend_fifo_stall += (t_now - state.fifo_stall_since)
                            state.fifo_stall_since = None
                        state.active[p] = _start_exec_cmd(state, p, item, t_now)
                        progressed = True
                        break

            # A3. Frontend wakeup (WAIT_EVENT(PIPE_ISSUE)) & in-order 1-insn/cyc issue
            if not state.halted and t_now >= state.frontend_next_cycle - _EPS:
                if state.issue_wait_mask != 0:
                    bits = _iter_mask_bits(state.issue_wait_mask)
                    if all(state.evt_cnt[i] > 0 for i in bits):
                        if state.issue_wait_consume:
                            for i in bits:
                                state.evt_cnt[i] -= 1
                        state.frontend_event_stall += (t_now - state.issue_wait_since)
                        state.issue_wait_mask = 0
                        state.frontend_next_cycle = t_now + prof.wait_wake_latency
                        progressed = True
                elif state.fifo_stall_since is None:
                    issued_mnem = insns[state.pc].mnemonic if 0 <= state.pc < len(insns) else ""
                    status = _try_issue_one_insn(state, insns, t_now)
                    if status in ("ISSUED", "HALT_ISSUED"):
                        extra = float(prof.loop_end_bubbles) if issued_mnem == "LOOP_END" else 0.0
                        state.frontend_next_cycle = t_now + 1.0 + extra
                        progressed = True
                    elif status == "FIFO_FULL_STALL":
                        state.fifo_stall_since = t_now
                    elif status == "ISSUE_WAIT_BLOCKED":
                        progressed = True

        # ── Step B: Halt & drain completion check ──
        all_pipes_idle = all(
            state.active[p] is None and len(state.fifos[p]) == 0 for p in range(5)
        )
        if state.halted and all_pipes_idle and t_now >= state.axi.all_drained_cycle - _EPS:
            final_cycles = max(1, math.ceil(t_now - _EPS) + prof.halt_drain_overhead)
            return _build_result(state, final_cycles)

        # ── Step C: Compute piecewise-constant L1 arbitration rates rho[0..4] (P2-3) ──
        rho = compute_l1_arb_rates(state.active, sku, prof)

        # ── Step D: Find earliest next event timestamp t_next ──
        candidates: List[float] = []
        if (not state.halted) and (state.issue_wait_mask == 0) and (state.fifo_stall_since is None):
            if state.frontend_next_cycle > t_now + _EPS:
                candidates.append(state.frontend_next_cycle)

        for p in range(5):
            act = state.active[p]
            if act is None:
                if state.fifos[p] and state.pipe_ready_cycle[p] > t_now + _EPS:
                    candidates.append(state.pipe_ready_cycle[p])
                continue
            # Include BOTH work-finish time (to drop L1 demand per P2-3 immediately!) AND axi_min_end_cycle
            if act.rem_work > _EPS:
                if rho[p] > 0.0:
                    candidates.append(t_now + (act.rem_work / rho[p]))
            if act.axi_min_end_cycle > t_now + _EPS:
                candidates.append(act.axi_min_end_cycle)

        if state.halted and all_pipes_idle and state.axi.all_drained_cycle > t_now + _EPS:
            candidates.append(state.axi.all_drained_cycle)

        if not candidates:
            blocked = tuple(
                p for p in range(5) if state.blocked_wait_since[p] is not None
            ) + ((int(PipeId.ISSUE),) if state.issue_wait_mask != 0 else ())
            raise CaDeadlockError(int(t_now), blocked, tuple(state.evt_cnt))

        t_next = min(candidates)
        if t_next > prof.max_sim_cycles:
            raise CaWatchdogTimeoutError(
                int(t_next), state.pc, prof.max_sim_cycles, "Exceeded max_sim_cycles watchdog"
            )

        # ── Step E: Advance active pipes across [t_now, t_next) ──
        dt = t_next - t_now
        for p in range(5):
            act = state.active[p]
            if act is None:
                continue
            # CSU_PERF_PIPE_BUSY[p]: excludes WAIT_EVENT, includes active L1/AXI stalls (#14)
            state.pipe_busy[p] += dt
            if act.rem_work > _EPS:
                work_done = min(act.rem_work, rho[p] * dt)
                act.rem_work = max(0.0, act.rem_work - work_done)
                if rho[p] < 1.0 - _EPS:
                    state.l1_conflict_stall[p] += (1.0 - rho[p]) * dt
            else:
                # L1 work finished; waiting solely on AXI completion / BRESP
                state.axi_stall[p] += dt
        t_now = t_next


def _build_result(state: CoreTimingState, total_cycles: int) -> CaSimResult:
    sku = state.sku
    prof = state.prof
    meta = state.meta

    pipe_ids = (PipeId.TMA_LD, PipeId.TMA_ST, PipeId.MXU, PipeId.PPU, PipeId.VEC)
    pipe_busy_ints = tuple(int(round(state.pipe_busy[p])) for p in range(5))
    pipes_dict: Dict[PipeId, PipeMetrics] = {}
    pipe_utils: List[float] = []

    for idx, pid in enumerate(pipe_ids):
        util = pipe_busy_ints[idx] / max(1, total_cycles)
        pipe_utils.append(util)
        pipes_dict[pid] = PipeMetrics(
            pipe=pid,
            busy_cycles=pipe_busy_ints[idx],
            wait_event_stall_cycles=int(round(state.wait_stall[idx])),
            l1_conflict_stall_cycles=int(round(state.l1_conflict_stall[idx])),
            axi_stall_cycles=int(round(state.axi_stall[idx])),
            issued_cmds=state.issued_cmds[idx],
            retired_cmds=state.retired_cmds[idx],
            utilization=util,
        )

    bpg = sku.banks_per_group
    bg_counts = tuple(
        sum(state.l1_bank_hits[g * bpg : (g + 1) * bpg]) for g in range(sku.l1_bank_groups)
    )
    total_l1_conflict = sum(int(round(x)) for x in state.l1_conflict_stall)
    sum_busy = sum(pipe_busy_ints)
    l1_metrics = L1Metrics(
        total_read_lines=state.l1_read_lines,
        total_write_lines=state.l1_write_lines,
        bank_access_counts=tuple(state.l1_bank_hits),
        bg_access_counts=bg_counts,
        total_conflict_stall_cycles=total_l1_conflict,
        critical_conflict_stall_cycles=total_l1_conflict,
        conflict_rate=(total_l1_conflict / max(1, sum_busy)),
    )

    axi_metrics = state.axi.build_metrics(total_cycles)

    eff_macs = meta.effective_macs if meta.effective_macs is not None else state.hw_macs
    denom_peak = max(1, total_cycles * sku.macs_per_core)
    mfu_hw = state.hw_macs / denom_peak
    mfu_eff = eff_macs / denom_peak
    mxu_act_eff = (
        state.hw_macs / (pipe_busy_ints[2] * sku.macs_per_core)
        if pipe_busy_ints[2] > 0
        else 0.0
    )

    fe_fifo_stall = int(round(state.frontend_fifo_stall))
    fe_evt_stall = int(round(state.frontend_event_stall))
    bottleneck = _classify_bottleneck(
        total_cycles,
        pipe_utils,
        total_l1_conflict,
        fe_fifo_stall + fe_evt_stall,
        axi_metrics.axi_bw_utilization,
    )

    return CaSimResult(
        sku_name=sku.sku_name,
        profile_name=prof.profile_name,
        phys_k0=sku.phys_k0,
        k_fold_factor=sku.k_fold_factor,
        freq_mhz=sku.freq_mhz,
        total_cycles=total_cycles,
        wall_time_us=total_cycles / float(sku.freq_mhz),
        pipe_busy=pipe_busy_ints,
        pipes=pipes_dict,
        frontend_issue_cycles=state.frontend_issue_cycles,
        frontend_fifo_stall_cycles=fe_fifo_stall,
        frontend_event_stall_cycles=fe_evt_stall,
        l1=l1_metrics,
        axi=axi_metrics,
        hw_macs=state.hw_macs,
        effective_macs=eff_macs,
        mfu_hw_peak=mfu_hw,
        mfu_effective=mfu_eff,
        mxu_active_efficiency=mxu_act_eff,
        bottleneck_class=bottleneck,
        dynamic_insn_count=state.dynamic_insn_count,
        completion_code=state.completion_code,
        trace_events=tuple(state.trace_events),
    )
