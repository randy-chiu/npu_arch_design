"""Discrete-Event 5-Pipe Timing Simulation Engine with Piecewise-Constant L1/Port-M1/AXI Arbitration.

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §2.2, §2.3, §3.1, §3.2, §3.3, §4.2.3, §5.2, §6.2.3, 附录 A, 附录 C
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Implements verif/ca_model/p1_ca_model_lld.md §2–§6 & Appendix A/C verbatim, including Phase 2A-2
Vision CNN paths (TMA_LOAD_IM2COL, TMA_RESIZE + Port M1 2:1 RR, LUT_SRAM direct bypass + write-snoop
invalidation, VEC_FMA/VEC_CAST 3-stage, VEC_SFU 8-lane active cache, PPU_STORE UINT8/FP16=0x8)
and OPT-EVAL-AI-LOOP 7-enum bottleneck classification & telemetry export.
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
    compute_l1_arb_rates_detailed,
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
_LUT_SRAM_BASE = ONCHIP_ADDR_MAP["LUT_SRAM_BASE"]  # 0xE000
_CSR_POSTOP_RESET_VAL = 0x0000_007F_FF80       # clamp_max=+127 (0x007F), clamp_min=-128 (0xFF80)
_EPS = 1e-9


def _time_eps(t_now: float) -> float:
    """Scale time tolerance with |t_now| to avoid IEEE-754 float64 sub-ULP Zeno stalls.

    At t_now <= 1e3 cycles, returns _EPS (1e-9) identically for zero regression on short tests.
    At large cycle counts (t_now > 2^24, where 0.5*ulp(t_now) > 1e-9), scales as |t_now| * 1e-12
    (thousands of ULPs above float64 rounding noise while keeping cycle drift < 1e-4 at 1e8 cycles).
    """
    return max(_EPS, abs(t_now) * 1e-12)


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
    # TMA deferred AXI submission parameters (TMA_LOAD_2D / TMA_STORE_2D / TMA_LOAD_IM2COL)
    axi_op: Optional[str] = None  # "LOAD" | "STORE" | "IM2COL"
    ext_start: int = 0
    rows: int = 0
    row_bytes: int = 0
    ext_stride_b: int = 0
    im2col_spans: Optional[Tuple[Tuple[int, int], ...]] = None
    # LUT_SRAM write-snoop & VEC_SFU active cache fields
    lut_wr_bank_mask: int = 0
    sfu_lut_bank: int = -1  # 0..7 for INT8/UINT8 256-entry LUT lookup, -1 otherwise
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
    port_m1_rd_rate: float = 0.0

    def is_complete(self, now: float, eps: Optional[float] = None) -> bool:
        tol = _time_eps(now) if eps is None else eps
        return self.rem_work <= tol and (self.axi_min_end_cycle - now) <= tol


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

        # VEC_SFU 256B active LUT cache state mirror (cleared on DOORBELL reset, §5.2.2)
        self.active_lut_valid: bool = False
        self.active_lut_bank: int = 0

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
        self.port_m1_stall: List[float] = [0.0] * 5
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


def _fp16_resize_div_info(fp16_u16: int) -> Tuple[int, int]:
    """Decode IEEE-754 FP16 scale -> `(step_q16, div_cycles)` per ISA §5.15.1 & LLD §4.2.3.

    Raises ValueError if scale is <= 0, NaN, Inf, or underflows (step_q16 >= 2^32).
    """
    s = (fp16_u16 >> 15) & 0x1
    e = (fp16_u16 >> 10) & 0x1F
    m = fp16_u16 & 0x3FF
    if s != 0 or e == 31 or (e == 0 and m == 0):
        raise ValueError(f"Illegal FP16 resize scale 0x{fp16_u16:04x}")
    if e >= 1:
        num = 1 << (41 - e)
        den = 1024 + m
        step_q16 = (num + den - 1) // den
        div_cyc = 1 if m == 0 else (32 - e)
    else:
        num = 1 << 40
        step_q16 = (num + m - 1) // m
        div_cyc = 33
    if step_q16 >= (1 << 32):
        raise ValueError(f"FP16 resize scale 0x{fp16_u16:04x} overflows Q16.16 step_q16={step_q16}")
    return step_q16, div_cyc


# ---------------------------------------------------------------------------
# Per-Instruction Snapshot & Formula Builders (All 24 Phase 2A-2 + P1 Instructions)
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
    lut_wr_bank_mask = 0
    if region == "L1":
        accumulate_2d_bank_hits(
            hits, l1_dst, rows, row_lines, eff_l1_stride, sku, prof.l1_bank_map_mode, weight=1
        )
        nominal = float(total_lines)
        l1_prof = make_l1_profile(hits, read_lines=0, write_lines=total_lines, nominal_cycles=nominal)
    else:
        # §4.2.3: 0xE000..0xE07F bypasses l1_xbar (0 L1 bank hits / 0 Port M0), 2 + L_tot direct 256b write
        nominal = float(prof.lut_sram_wr_setup_cycles + total_lines)
        l1_prof = L1AccessProfile.empty(sku.l1_num_banks)
        for r in range(rows):
            row_base = l1_dst + r * eff_l1_stride
            for c in range(row_lines):
                bank_idx = ((row_base + c) - _LUT_SRAM_BASE) >> 4
                if 0 <= bank_idx < 8:
                    lut_wr_bank_mask |= (1 << bank_idx)

    return FifoItem(
        kind="EXEC_CMD",
        pc=insn.pc,
        mnemonic=insn.mnemonic,
        nominal_work=nominal,
        l1_profile=l1_prof,
        axi_op="LOAD",
        ext_start=ext_start,
        rows=rows,
        row_bytes=row_bytes,
        ext_stride_b=ext_stride_b,
        lut_wr_bank_mask=lut_wr_bank_mask,
    )


def _build_tma_im2col_item(state: CoreTimingState, insn: DecodedInsn) -> FifoItem:
    """Build TMA_LOAD_IM2COL timing & valid-tap AXI/L1 profile (ISA §5.14 & LLD §4.2.3)."""
    sku = state.sku
    prof = state.prof

    base_id = insn.flags & 0x7
    out_layout = (insn.flags >> 4) & 0x1

    l1_dst = state.resolve_operand(insn.dst)
    oh_off = state.resolve_operand(insn.src0)
    ic_tile_off = state.resolve_operand(insn.src1)

    ext_base = state.shadow_csr[base_id]
    ld_stride = state.shadow_csr[int(CsrId.CSR_TMA_LD_STRIDE)]
    fmap_ext_off32 = (ld_stride >> 16) & 0xFFFF_FFFF
    l1_stride_lines = ld_stride & 0xFFFF

    fmap_csr = state.shadow_csr[int(CsrId.CSR_IM2COL_FMAP)]
    fmap_rsvd = (fmap_csr >> 47) & 0x1
    layout = (fmap_csr >> 46) & 0x1
    dtype = (fmap_csr >> 42) & 0xF
    in_h = (fmap_csr >> 28) & 0x3FFF
    in_w = (fmap_csr >> 14) & 0x3FFF
    in_c = fmap_csr & 0x3FFF

    kern_csr = state.shadow_csr[int(CsrId.CSR_IM2COL_KERNEL)]
    kern_rsvd = (kern_csr >> 41) & 0x7F
    deconv_zero_ins = (kern_csr >> 40) & 0x1
    dil_h = ((kern_csr >> 36) & 0xF) + 1
    dil_w = ((kern_csr >> 32) & 0xF) + 1
    kh = ((kern_csr >> 28) & 0xF) + 1
    kw = ((kern_csr >> 24) & 0xF) + 1
    sh = ((kern_csr >> 20) & 0xF) + 1
    sw = ((kern_csr >> 16) & 0xF) + 1
    pad_top = (kern_csr >> 12) & 0xF
    pad_left = (kern_csr >> 4) & 0xF

    tile_csr = state.shadow_csr[int(CsrId.CSR_IM2COL_TILE)]
    out_w = (tile_csr >> 37) & 0x7FF
    oh_start = (tile_csr >> 26) & 0x7FF
    ow_start = (tile_csr >> 15) & 0x7FF
    out_pix_cnt = ((tile_csr >> 8) & 0x7F) + 1
    ic_tile_bytes = (tile_csr & 0xFF) + 1

    # Strict zero-dirty-write legality checks (ISA §5.14.4)
    if fmap_rsvd != 0 or layout != 0:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, "TMA_LOAD_IM2COL illegal CSR_IM2COL_FMAP rsvd/layout")
    allowed_dt = (
        (int(DType.INT8), int(DType.UINT8))
        if prof.isa_subset_mode == "phase2a_24"
        else (int(DType.INT8), int(DType.UINT8), int(DType.FP16), int(DType.BF16))
    )
    if dtype not in allowed_dt:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"TMA_LOAD_IM2COL unsupported dtype={dtype:#x}")
    if in_h == 0 or in_w == 0 or in_c == 0:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, "TMA_LOAD_IM2COL requires in_h/in_w/in_c > 0")
    if kern_rsvd != 0 or (prof.isa_subset_mode == "phase2a_24" and deconv_zero_ins != 0):
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, "TMA_LOAD_IM2COL illegal CSR_IM2COL_KERNEL rsvd/deconv")
    if out_w == 0 or ow_start >= out_w:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"TMA_LOAD_IM2COL illegal out_w={out_w}, ow_start={ow_start}")
    eb = int(elem_bytes(dtype))
    if ic_tile_off + ic_tile_bytes > in_c * eb:
        raise CaIllegalInsnError(
            insn.pc,
            insn.raw_u64,
            f"TMA_LOAD_IM2COL ic_tile_off({ic_tile_off})+ic_tile_bytes({ic_tile_bytes}) > in_c*eb({in_c * eb})",
        )

    if out_layout == 0:
        s_min = math.ceil((kh * kw * ic_tile_bytes) / sku.l1_line_bytes)
        if l1_stride_lines != 0 and l1_stride_lines < s_min:
            raise CaIllegalInsnError(
                insn.pc, insn.raw_u64, f"TMA_LOAD_IM2COL l1_stride_lines({l1_stride_lines}) < S_min({s_min})"
            )
        s_line = l1_stride_lines if l1_stride_lines != 0 else s_min
        validate_l1_range(insn.pc, l1_dst, out_pix_cnt, s_min, s_line, sku, allow_lut=False)
        l_wr = out_pix_cnt * s_min
        wr_rows, wr_row_lines, wr_stride = out_pix_cnt, s_min, s_line
    else:
        s_fmin = math.ceil(ic_tile_bytes / sku.l1_line_bytes)
        if l1_stride_lines != 0 and l1_stride_lines < s_fmin:
            raise CaIllegalInsnError(
                insn.pc, insn.raw_u64, f"TMA_LOAD_IM2COL l1_stride_lines({l1_stride_lines}) < S_fmin({s_fmin})"
            )
        s_flat = l1_stride_lines if l1_stride_lines != 0 else s_fmin
        n_flat_rows = kh * kw * out_pix_cnt
        validate_l1_range(insn.pc, l1_dst, n_flat_rows, s_fmin, s_flat, sku, allow_lut=False)
        l_wr = n_flat_rows * s_fmin
        wr_rows, wr_row_lines, wr_stride = n_flat_rows, s_fmin, s_flat

    # Division-free (oh, ow) rolling coordinates; OOB pad_val taps generate 0 AXI reads
    oh = oh_start + oh_off
    ow = ow_start
    row_stride_ext = in_c * eb
    base_fmap_addr = ext_base + fmap_ext_off32
    addr_mask = (1 << sku.ext_addr_bits) - 1
    valid_spans: List[Tuple[int, int]] = []

    for _ in range(out_pix_cnt):
        for r in range(kh):
            ih = oh * sh - pad_top + r * dil_h
            if 0 <= ih < in_h:
                ih_w = ih * in_w
                for s in range(kw):
                    iw = ow * sw - pad_left + s * dil_w
                    if 0 <= iw < in_w:
                        ext_a = (base_fmap_addr + (ih_w + iw) * row_stride_ext + ic_tile_off) & addr_mask
                        valid_spans.append((ext_a, ic_tile_bytes))
        if ow + 1 == out_w:
            ow = 0
            oh += 1
        else:
            ow += 1

    nominal = float(prof.im2col_init_cycles + l_wr + prof.im2col_out_pipe_cycles)
    if prof.tma_im2col_rfifo_beat_model:
        # tma_top.sv: AXI_DATA_W-wide ld_rfifo streams both valid & synthetic OOB pad taps
        # at ceil(ic_tile_bytes / axi_beat_bytes) beats/tap + CHK0..3(4) + S0a/b(2) + S1/S2 drain(tma_l1_tail_cycles=7)
        n_taps = kh * kw * out_pix_cnt
        beats_per_tap = math.ceil(ic_tile_bytes / sku.axi_beat_bytes)
        rfifo_cycles = float(4 + 2 + prof.tma_l1_tail_cycles + n_taps * beats_per_tap)
        if rfifo_cycles > nominal:
            nominal = rfifo_cycles
    hits = [0] * sku.l1_num_banks
    accumulate_2d_bank_hits(
        hits, l1_dst, wr_rows, wr_row_lines, wr_stride, sku, prof.l1_bank_map_mode, weight=1
    )
    l1_prof = make_l1_profile(hits, read_lines=0, write_lines=l_wr, nominal_cycles=nominal)

    return FifoItem(
        kind="EXEC_CMD",
        pc=insn.pc,
        mnemonic=insn.mnemonic,
        nominal_work=nominal,
        l1_profile=l1_prof,
        axi_op="IM2COL",
        im2col_spans=tuple(valid_spans),
    )


def _build_tma_resize_item(state: CoreTimingState, insn: DecodedInsn, t_now: float) -> FifoItem:
    """Build TMA_RESIZE timing, restoring divider latency & Port M1 2:1 RR profile (ISA §5.15 & LLD §4.2.3)."""
    sku = state.sku
    prof = state.prof

    mode = (insn.flags >> 4) & 0x1  # 0: Nearest, 1: Bilinear
    align_corners = (insn.flags >> 5) & 0x1

    l1_dst = state.resolve_operand(insn.dst)
    l1_src = state.resolve_operand(insn.src0)
    scale_u32 = state.read_sreg(insn.src1, t_now)
    scale_h_fp16 = (scale_u32 >> 16) & 0xFFFF
    scale_w_fp16 = scale_u32 & 0xFFFF

    rsz_shape = state.shadow_csr[int(CsrId.CSR_RESIZE_SHAPE)]
    in_h = (rsz_shape >> 36) & 0xFFF
    in_w = (rsz_shape >> 24) & 0xFFF
    out_h = (rsz_shape >> 12) & 0xFFF
    out_w = rsz_shape & 0xFFF

    rsz_ctrl = state.shadow_csr[int(CsrId.CSR_RESIZE_CTRL)]
    y_off = (rsz_ctrl >> 36) & 0xFFF
    x_off = (rsz_ctrl >> 24) & 0xFFF
    c_lines = (rsz_ctrl >> 12) & 0xFFF
    ctrl_rsvd = (rsz_ctrl >> 2) & 0x3FF
    coord_mode = (rsz_ctrl >> 1) & 0x1
    layout = rsz_ctrl & 0x1

    # Strict zero-dirty-write legality checks (ISA §5.15.3)
    if in_h == 0 or in_w == 0 or out_h == 0 or out_w == 0 or c_lines == 0:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, "TMA_RESIZE requires in_h/in_w/out_h/out_w/c_lines > 0")
    if ctrl_rsvd != 0 or layout != 0:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, "TMA_RESIZE illegal CSR_RESIZE_CTRL rsvd/layout")
    if align_corners == 1 and coord_mode == 1:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, "TMA_RESIZE forbids align_corners=1 with coord_mode=1")

    try:
        step_y, div_h = _fp16_resize_div_info(scale_h_fp16)
        step_x, div_w = _fp16_resize_div_info(scale_w_fp16)
    except ValueError as exc:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, str(exc)) from exc

    src_lines = in_h * in_w * c_lines
    dst_lines = out_h * out_w * c_lines
    if l1_src < l1_dst + dst_lines and l1_dst < l1_src + src_lines:
        raise CaIllegalInsnError(
            insn.pc,
            insn.raw_u64,
            f"TMA_RESIZE overlapping L1 src=[0x{l1_src:04x},+{src_lines}) and dst=[0x{l1_dst:04x},+{dst_lines})",
        )
    validate_l1_range(insn.pc, l1_src, 1, src_lines, src_lines, sku, allow_lut=False)
    validate_l1_range(insn.pc, l1_dst, 1, dst_lines, dst_lines, sku, allow_lut=False)

    # Restoring divider latency: time-multiplexed across H/W; isotropic copies 2nd axis in 1 cycle (§4.2.3)
    l_div = div_h + (1 if scale_h_fp16 == scale_w_fp16 else div_w)
    l_out = dst_lines

    if prof.tma_resize_per_pixel_fsm:
        # tma_top.sv exact per-pixel FSM:
        # CHK0..3 (4) + DIV_INIT/RUN/CEIL (isotropic 2nd axis copied same cycle) + INIT0..3 (4) + per-pixel + DRAIN (1)
        def _rtl_div_axis(fp16_u16: int) -> int:
            e = (fp16_u16 >> 10) & 0x1F
            m = fp16_u16 & 0x3FF
            if e >= 1 and m == 0:
                return 1
            if e >= 1:
                return 33 - e
            return 34

        l_div_rtl = _rtl_div_axis(scale_h_fp16) + (
            0 if scale_h_fp16 == scale_w_fp16 else _rtl_div_axis(scale_w_fp16)
        )
        setup_and_drain = 4 + l_div_rtl + 4 + 1
        if mode == 0:
            nominal = float(setup_and_drain + out_h * out_w * (c_lines + 4))
            rd_lines = l_out
        else:
            max_uy = (in_h - 1) << 16
            max_ux = (in_w - 1) << 16
            y_counts: List[int] = []
            for yl in range(out_h):
                yg = y_off + yl
                if align_corners == 1 and in_h == 1:
                    uy = 0
                elif align_corners == 0 and coord_mode == 1:
                    uy = yg * step_y + (step_y >> 1) - 32768
                else:
                    uy = yg * step_y
                uy_c = 0 if uy < 0 else (max_uy if uy > max_uy else uy)
                y0 = uy_c >> 16
                y1 = min(y0 + 1, in_h - 1)
                y_counts.append(1 if y0 == y1 else 2)
            x_counts: List[int] = []
            for xl in range(out_w):
                xg = x_off + xl
                if align_corners == 1 and in_w == 1:
                    ux = 0
                elif align_corners == 0 and coord_mode == 1:
                    ux = xg * step_x + (step_x >> 1) - 32768
                else:
                    ux = xg * step_x
                ux_c = 0 if ux < 0 else (max_ux if ux > max_ux else ux)
                x0 = ux_c >> 16
                x1 = min(x0 + 1, in_w - 1)
                x_counts.append(1 if x0 == x1 else 2)
            rd_lines = sum(y_counts) * sum(x_counts) * c_lines
            # Per-pixel BI_RUN: PIX_PREP0/1(2) + l=0 fetch+handoff(n_nbr+2)
            #                   + (c_lines-1)*max(4, n_nbr+2) + final 4-chunk + B1a/B1b/exit(7)
            pix_cycles = 0
            for cy in y_counts:
                for cx in x_counts:
                    n_nbr = cy * cx
                    line_step = max(4, n_nbr + 2)
                    pix_cycles += 2 + (n_nbr + 2) + (c_lines - 1) * line_step + 7
            nominal = float(setup_and_drain + pix_cycles)
    elif mode == 0:
        # Target Nearest: II = 1 Line/cyc
        nominal = float(prof.resize_oob_precheck_cycles + l_div + l_out + 1)
        rd_lines = l_out
    else:
        # Target Bilinear 8-Lane 2-stage: II = 4 cyc/Line; exact separable deduplicated neighbor read count
        nominal = float(prof.resize_oob_precheck_cycles + l_div + 4 * l_out + 2)
        max_uy = (in_h - 1) << 16
        max_ux = (in_w - 1) << 16
        ny = 0
        for yl in range(out_h):
            yg = y_off + yl
            if align_corners == 1 and in_h == 1:
                uy = 0
            elif align_corners == 0 and coord_mode == 1:
                uy = yg * step_y + (step_y >> 1) - 32768
            else:
                uy = yg * step_y
            uy_c = 0 if uy < 0 else (max_uy if uy > max_uy else uy)
            y0 = uy_c >> 16
            y1 = min(y0 + 1, in_h - 1)
            ny += 1 if y0 == y1 else 2
        nx = 0
        for xl in range(out_w):
            xg = x_off + xl
            if align_corners == 1 and in_w == 1:
                ux = 0
            elif align_corners == 0 and coord_mode == 1:
                ux = xg * step_x + (step_x >> 1) - 32768
            else:
                ux = xg * step_x
            ux_c = 0 if ux < 0 else (max_ux if ux > max_ux else ux)
            x0 = ux_c >> 16
            x1 = min(x0 + 1, in_w - 1)
            nx += 1 if x0 == x1 else 2
        rd_lines = ny * nx * c_lines

    # 16-Bank L1 hit profile + intra-pipe self-collision + Port M1 read demand rate
    src_base_hits = [0] * sku.l1_num_banks
    accumulate_2d_bank_hits(src_base_hits, l1_src, 1, src_lines, src_lines, sku, prof.l1_bank_map_mode, 1)
    scale_rd = rd_lines / max(1, src_lines)
    rd_hits = [int(round(h * scale_rd)) for h in src_base_hits]
    wr_hits = [0] * sku.l1_num_banks
    accumulate_2d_bank_hits(wr_hits, l1_dst, 1, dst_lines, dst_lines, sku, prof.l1_bank_map_mode, 1)
    hits = [rd_hits[b] + wr_hits[b] for b in range(sku.l1_num_banks)]
    self_overlap = sum(min(rd_hits[b], wr_hits[b]) for b in range(sku.l1_num_banks))
    port_m1_rate = min(1.0, float(rd_lines) / max(1.0, nominal))

    l1_prof = make_l1_profile(
        hits,
        read_lines=rd_lines,
        write_lines=dst_lines,
        nominal_cycles=nominal,
        self_overlap_lines=self_overlap,
        port_m1_rd_rate=port_m1_rate,
    )

    return FifoItem(
        kind="EXEC_CMD",
        pc=insn.pc,
        mnemonic=insn.mnemonic,
        nominal_work=nominal,
        l1_profile=l1_prof,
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
    l1_prof = make_l1_profile(
        hits,
        read_lines=total_lines,
        write_lines=0,
        nominal_cycles=total_lines,
        port_m1_rd_rate=1.0,
    )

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
        port_m1_rd_rate=min(1.0, float(total_lines) / max(1.0, nominal)),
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
    if prof.isa_subset_mode in ("iter1_19", "phase2a_24") and eff_wgt_dtype != int(DType.INT8):
        raise CaIllegalInsnError(
            insn.pc,
            insn.raw_u64,
            f"{prof.isa_subset_mode} MXU_GEMM requires eff_wgt_dtype=INT8, got {eff_wgt_dtype}",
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

    validate_acc_range(insn.pc, acc_dst, n_out, sku)
    eb_a = elem_bytes(act_dtype)
    eb_b = elem_bytes(eff_wgt_dtype)

    a_rows = m_tiles * sku.m0
    a_row_lines = math.ceil((k_tiles * sku.k0 * eb_a) / sku.l1_line_bytes)
    validate_l1_range(insn.pc, l1_a, a_rows, a_row_lines, a_row_lines, sku, allow_lut=False)

    b_lines_per_block = math.ceil((sku.k0 * sku.n0 * eb_b) / sku.l1_line_bytes)
    b_total_lines = k_tiles * n_tiles * b_lines_per_block
    validate_l1_range(insn.pc, l1_b, 1, b_total_lines, b_total_lines, sku, allow_lut=False)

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
        hw_macs = n_tiles * k_tiles * sku.k0 * sku.n0
    else:
        n_out_eff = n_out
        k_eff = k_tiles
        hw_macs = m_tiles * n_tiles * k_tiles * sku.m0 * sku.k0 * sku.n0

    t_comp = k_eff * c_step
    t_flush = prof.mxu_acc_flush_cycles
    t_preload = prof.mxu_acc_preload_cycles
    d_pipe = prof.mxu_pipe_drain_cycles
    t_acc_rw = (t_flush + t_preload + d_pipe) if acc_en else t_flush
    w4_extra = prof.mxu_w4_dequant_fill if eff_wgt_dtype in (int(DType.INT4), int(DType.UINT4)) else 0

    if prof.mxu_ibuf_a_diag_sram:
        slots = sku.ibuf_a_slots
        num_slices = math.ceil(k_eff / 8)
        slice_fill = 8 if a_row_lines <= 2 else 16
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
            t_m0_n0 = (num_slices - 1) * max(full_s_comp, slice_fill) + last_s_comp
            tile_steady = max(t_comp, t_acc_rw)
            free_slots = slots - num_slices
            prefilled_m_next = min(free_slots, ((n_tiles - 1) * tile_steady) // slice_fill)
            rem_slices = num_slices - prefilled_m_next
            if rem_slices <= 0:
                t_m_next_n0 = tile_steady
            else:
                overlap_budget = max(0, tile_steady - 6 * c_step)
                refill_span = rem_slices * slice_fill + last_s_comp - overlap_budget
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
    elif prof.mxu_ibuf_a_fast_max_stride > 0 and a_row_lines > prof.mxu_ibuf_a_fast_max_stride:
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
    scale_is_fp16 = (quant_csr >> 42) & 0x1
    gran = (quant_csr >> 40) & 0x3
    shift_amt = (quant_csr >> 32) & 0xFF
    scale_l1_addr = (quant_csr >> 16) & 0xFFFF
    zp_l1_addr = quant_csr & 0xFFFF
    res_add_en = (postop_csr >> 37) & 0x1

    # Strict bidirectional scale_is_fp16 / out_dtype=FP16(0x8) / shift_amt==0 / res_dtype legality checks (§5.2.2)
    if scale_is_fp16 == 1:
        if out_dtype != int(DType.FP16) or shift_amt != 0:
            raise CaIllegalInsnError(
                insn.pc,
                insn.raw_u64,
                f"PPU_STORE(scale_is_fp16=1) requires out_dtype=FP16(0x8) & shift_amt=0, "
                f"got out_dtype=0x{out_dtype:x}, shift_amt={shift_amt}",
            )
        if res_add_en == 1 and res_dtype != int(DType.FP16):
            raise CaIllegalInsnError(
                insn.pc,
                insn.raw_u64,
                f"PPU_STORE(FP16, res_add=1) requires res_dtype=FP16(0x8), got 0x{res_dtype:x}",
            )
    else:
        if out_dtype == int(DType.FP16):
            raise CaIllegalInsnError(
                insn.pc,
                insn.raw_u64,
                "PPU_STORE(out_dtype=FP16) requires CSR_QUANT.scale_is_fp16=1",
            )
        if (
            res_add_en == 1
            and out_dtype in (int(DType.INT8), int(DType.UINT8))
            and res_dtype not in (int(DType.INT8), int(DType.UINT8))
        ):
            raise CaIllegalInsnError(
                insn.pc,
                insn.raw_u64,
                f"PPU_STORE(INT8/UINT8, res_add=1) requires res_dtype in {{INT8,UINT8}}, got 0x{res_dtype:x}",
            )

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
        q_lines = n_tiles  # N_t * 16 * 2B / 32B (both fixed-point U16/I16 and FP16/FP16)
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

    # §5.2.2: INT8/UINT8 3-stage half-line (16 B), FP16(0x8) 4..5-stage full 32 B line (II=1, 16 elems/cyc)
    w_ppu = max(1, min(prof.ppu_elems_per_cyc, int((prof.ppu_wr_lines_per_cyc * sku.l1_line_bytes) // eb_out)))
    row_cyc = prof.ppu_cycles_per_row + (prof.ppu_res_extra_cycles_per_row if res_add_en else 0)
    stream_cycles = n_out * math.ceil((sku.m0 * sku.n0) / w_ppu) * row_cyc
    preload_tail = prof.ppu_preload_tail_cycles if (l_bias + l_qparam) > 0 else 0
    pipe_drain = prof.ppu_fp16_pipe_stages if out_dtype == int(DType.FP16) else prof.ppu_pipe_stages
    nominal = float(l_bias + l_qparam + preload_tail + l_res + stream_cycles + pipe_drain)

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

    # ISA §5.34 & §5.39: VEC_CAST & VEC_SFU strictly require row_bcast_en == 0
    if mnem in ("VEC_CAST", "VEC_SFU") and row_bcast_en != 0:
        raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"{mnem} forbids CSR_VEC_SHAPE.row_bcast_en=1")

    sfu_lut_bank = -1
    if mnem == "VEC_SFU":
        sfu_dt = insn.flags & 0xF
        sfu_func = insn.src1 & 0xF
        if sfu_dt in (int(DType.INT8), int(DType.UINT8)) and sfu_func >= 8:
            sfu_lut_bank = sfu_func - 8

    # 1-lane scalar degradation check (ISA §2.3 / vector_top.sv: triggered by dst_is_sreg for non-VEC_REDUCE)
    if mnem != "VEC_REDUCE" and is_sreg_addr(dst):
        if dst < _SCALAR_BASE + 4:
            raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"{mnem} cannot write read-only S0..S3")
        sc_hits = [0] * sku.l1_num_banks
        sc_rd_lines = 0
        if not is_sreg_addr(src0):
            validate_l1_range(insn.pc, src0, 1, 1, 1, sku)
            accumulate_2d_bank_hits(sc_hits, src0, 1, 1, 1, sku, prof.l1_bank_map_mode, 1)
            sc_rd_lines += 1
        if uses_src1_addr:
            src1_scalar_flag = (insn.flags >> 4) & 0x1
            if src1_scalar_flag == 0 and not is_sreg_addr(src1):
                validate_l1_range(insn.pc, src1, 1, 1, 1, sku)
                accumulate_2d_bank_hits(sc_hits, src1, 1, 1, 1, sku, prof.l1_bank_map_mode, 1)
                sc_rd_lines += 1
        if mnem == "VEC_SFU":
            lat = float(prof.vec_sfu_pipe_stages + (1 if sc_rd_lines > 0 else 0))
        elif mnem in ("VEC_FMA", "VEC_CAST"):
            lat = float(prof.vec_fma_cast_stages + sc_rd_lines)
        else:
            lat = float(prof.vec_scalar_latency + sc_rd_lines)
        sc_l1_prof = (
            make_l1_profile(sc_hits, read_lines=sc_rd_lines, write_lines=0, nominal_cycles=lat)
            if sc_rd_lines > 0
            else L1AccessProfile.empty(sku.l1_num_banks)
        )
        return FifoItem(
            kind="EXEC_CMD",
            pc=insn.pc,
            mnemonic=mnem,
            nominal_work=lat,
            l1_profile=sc_l1_prof,
            sfu_lut_bank=sfu_lut_bank,
        )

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
            sfu_lut_bank=sfu_lut_bank,
        )

    hits = [0] * sku.l1_num_banks
    read_lines = 0
    write_lines = 0
    self_overlap = 0

    if mnem == "VEC_CAST":
        dst_dt = insn.flags & 0xF
        src_dt = insn.src1 & 0xF
        eb_src = elem_bytes(src_dt)
        eb_dst = elem_bytes(dst_dt)
        w_eff = (
            prof.vec_cast_lanes_override
            if prof.vec_cast_lanes_override is not None
            else min(_vec_eff_lanes(src_dt, sku, prof), _vec_eff_lanes(dst_dt, sku, prof))
        )
        b_row = math.ceil(vec_len / w_eff)
        # §5.2.2: 3-stage balanced VEC_CAST pipeline (+ VEC_CHK_BOUNDS/M7 fill when calibrated)
        extra_ovh = max(0, prof.vec_chk_and_fetch_overhead - 1) if prof.vec_chk_and_fetch_overhead > 0 else 0
        nominal = float(prof.vec_fma_cast_stages + extra_ovh + rows * b_row)
        src_rl = math.ceil((vec_len * eb_src) / sku.l1_line_bytes)
        dst_rl = math.ceil((vec_len * eb_dst) / sku.l1_line_bytes)
        if row_stride_raw != 0 and row_stride_raw < max(src_rl, dst_rl):
            raise CaIllegalInsnError(
                insn.pc,
                insn.raw_u64,
                f"VEC_CAST row_stride_lines({row_stride_raw}) < max(src_rl={src_rl}, dst_rl={dst_rl})",
            )
        s_stride = row_stride_raw if row_stride_raw != 0 else src_rl
        d_stride = row_stride_raw if row_stride_raw != 0 else dst_rl
        if eb_src != eb_dst and (not is_sreg_addr(src0)) and (not is_sreg_addr(dst)):
            src_span = (rows - 1) * s_stride + src_rl
            dst_span = (rows - 1) * d_stride + dst_rl
            if src0 < dst + dst_span and dst < src0 + src_span:
                raise CaIllegalInsnError(
                    insn.pc, insn.raw_u64, "VEC_CAST forbids overlapping src0/dst when elem widths differ"
                )
        rd_hits = [0] * sku.l1_num_banks
        wr_hits = [0] * sku.l1_num_banks
        if not is_sreg_addr(src0):
            validate_l1_range(insn.pc, src0, rows, src_rl, s_stride, sku)
            accumulate_2d_bank_hits(rd_hits, src0, rows, src_rl, s_stride, sku, prof.l1_bank_map_mode, 1)
            read_lines += rows * src_rl
        if not is_sreg_addr(dst):
            validate_l1_range(insn.pc, dst, rows, dst_rl, d_stride, sku)
            accumulate_2d_bank_hits(wr_hits, dst, rows, dst_rl, d_stride, sku, prof.l1_bank_map_mode, 1)
            write_lines += rows * dst_rl
        hits = [rd_hits[b] + wr_hits[b] for b in range(sku.l1_num_banks)]
        self_overlap = sum(min(rd_hits[b], wr_hits[b]) for b in range(sku.l1_num_banks))
    else:
        dt = insn.flags & 0xF
        eb = elem_bytes(dt)
        row_lines = math.ceil((vec_len * eb) / sku.l1_line_bytes)
        eff_stride = row_stride_raw if row_stride_raw != 0 else row_lines
        w_eff = _vec_eff_lanes(dt, sku, prof)
        b_row = math.ceil(vec_len / w_eff)

        if mnem in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX"):
            src1_is_s = ((insn.flags >> 4) & 0x1) == 1 or is_sreg_addr(src1)
            cyc_per_beat = prof.vec_scalar_src1_cycles_per_beat if src1_is_s else prof.vec_cycles_per_beat
            row_beats = b_row * cyc_per_beat
            if prof.vec_single_m7_i32_ii2:
                # vector_top.sv single Port M7 (1 line/cyc): each line-group fetches src0 then src1 sequentially,
                # so per-row cycles are bounded below by total L1 read lines per row (covers INT32 II=2 & INT8 vlen<=16 II=2)
                src0_rd_rl = 0 if is_sreg_addr(src0) else row_lines
                src1_rd_rl = 0 if (src1_is_s or row_bcast_en) else row_lines
                row_beats = max(row_beats, src0_rd_rl + src1_rd_rl)
            extra_ovh = (
                max(0, prof.vec_chk_and_fetch_overhead - (1 if src1_is_s else 0))
                if prof.vec_chk_and_fetch_overhead > 0
                else 0
            )
            nominal = float(prof.vec_alu_pipe_stages + extra_ovh + rows * row_beats)
        elif mnem == "VEC_FMA":
            # §5.2.2: 3-stage balanced VEC_FMA + single Port M7 (32 B/cyc) 3-src/2-src read floor
            src0_rd_rl = 0 if is_sreg_addr(src0) else row_lines
            dst_rd_rl = 0 if is_sreg_addr(dst) else row_lines
            src1_is_s = ((insn.flags >> 4) & 0x1) == 1 or is_sreg_addr(src1)
            src1_rd_rl = 0 if (src1_is_s or row_bcast_en) else row_lines
            n_rd_row = src0_rd_rl + src1_rd_rl + dst_rd_rl
            extra_ovh = max(0, prof.vec_chk_and_fetch_overhead - 1) if prof.vec_chk_and_fetch_overhead > 0 else 0
            nominal = float(prof.vec_fma_cast_stages + extra_ovh + rows * max(b_row, n_rd_row))
        elif mnem == "VEC_REDUCE":
            acc_to_dst = (insn.flags >> 4) & 0x1
            nominal = float(1 + rows * b_row + prof.vec_reduce_tree_stages + (1 if acc_to_dst else 0))
        elif mnem == "VEC_SFU":
            # Dynamic L_lut_miss (0 hit vs +8 cold/snoop reload) is added in _start_exec_cmd
            sfu_lanes = max(1, prof.vec_sfu_lanes)
            extra_ovh = max(0, prof.vec_chk_and_fetch_overhead - 1) if prof.vec_chk_and_fetch_overhead > 0 else 0
            nominal = float(prof.vec_sfu_pipe_stages + extra_ovh + rows * math.ceil(vec_len / sfu_lanes))
        else:
            raise CaIllegalInsnError(insn.pc, insn.raw_u64, f"Unhandled VEC op {mnem}")

        src_rd_hits = [0] * sku.l1_num_banks
        dst_wr_hits = [0] * sku.l1_num_banks

        # SRC0 L1 read (unless scalar S0..S255)
        if not is_sreg_addr(src0):
            validate_l1_range(insn.pc, src0, rows, row_lines, eff_stride, sku)
            accumulate_2d_bank_hits(src_rd_hits, src0, rows, row_lines, eff_stride, sku, prof.l1_bank_map_mode, 1)
            read_lines += rows * row_lines

        # SRC1 L1 read (for binary/ternary ALU ops)
        if uses_src1_addr:
            src1_scalar = (insn.flags >> 4) & 0x1
            if src1_scalar == 0 and not is_sreg_addr(src1):
                if row_bcast_en:
                    bcast_lines = math.ceil((rows * eb) / sku.l1_line_bytes)
                    validate_l1_range(insn.pc, src1, 1, bcast_lines, bcast_lines, sku)
                    accumulate_2d_bank_hits(src_rd_hits, src1, 1, bcast_lines, bcast_lines, sku, prof.l1_bank_map_mode, 1)
                    read_lines += bcast_lines
                else:
                    validate_l1_range(insn.pc, src1, rows, row_lines, eff_stride, sku)
                    accumulate_2d_bank_hits(src_rd_hits, src1, rows, row_lines, eff_stride, sku, prof.l1_bank_map_mode, 1)
                    read_lines += rows * row_lines

        # DST L1 write (and RMW read for VEC_FMA)
        if not is_sreg_addr(dst):
            if mnem == "VEC_REDUCE":
                red_func = insn.src1 & 0xF
                out_eb = (eb + 2.0) if red_func in (4, 5) else eb
                out_lines = math.ceil((rows * out_eb) / sku.l1_line_bytes)
                validate_l1_range(insn.pc, dst, 1, out_lines, out_lines, sku)
                accumulate_2d_bank_hits(dst_wr_hits, dst, 1, out_lines, out_lines, sku, prof.l1_bank_map_mode, 1)
                write_lines += out_lines
            else:
                validate_l1_range(insn.pc, dst, rows, row_lines, eff_stride, sku)
                accumulate_2d_bank_hits(
                    dst_wr_hits, dst, rows, row_lines, eff_stride, sku, prof.l1_bank_map_mode, 1
                )
                write_lines += rows * row_lines
                if mnem == "VEC_FMA":
                    read_lines += rows * row_lines

        for b in range(sku.l1_num_banks):
            hits[b] = src_rd_hits[b] + dst_wr_hits[b] * (2 if mnem == "VEC_FMA" else 1)
        if mnem == "VEC_FMA":
            # §5.2.2: if DST shares banks/BG with SRC0/SRC1, overlay §4.2.1 intra-pipe self-collision
            self_overlap = sum(min(src_rd_hits[b], dst_wr_hits[b]) for b in range(sku.l1_num_banks))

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
        mnemonic=mnem,
        nominal_work=nominal,
        l1_profile=l1_prof,
        sfu_lut_bank=sfu_lut_bank,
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
    elif mnem == "TMA_LOAD_IM2COL":
        item = _build_tma_im2col_item(state, insn)
    elif mnem == "TMA_RESIZE":
        item = _build_tma_resize_item(state, insn, t_now)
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
    elif item.axi_op == "IM2COL":
        axi_end = state.axi.schedule_tma_im2col(item.im2col_spans or (), t_now)
    elif item.axi_op == "STORE":
        axi_end = state.axi.schedule_tma_store(
            item.ext_start, item.rows, item.row_bytes, item.ext_stride_b, t_now
        )

    eff_nominal = item.nominal_work
    l1p = item.l1_profile
    bank_rate = l1p.bank_rate if l1p is not None else None

    # §5.2.2: VEC_SFU(LUT) 256B active cache hit (0 cyc) vs cold/bank-switch/write-snoop miss (+8 cyc)
    if item.sfu_lut_bank >= 0:
        if not (state.active_lut_valid and state.active_lut_bank == item.sfu_lut_bank):
            eff_nominal += float(state.prof.lut_cache_load_cycles)
            state.active_lut_valid = True
            state.active_lut_bank = item.sfu_lut_bank
            if l1p is not None and eff_nominal > 0.0:
                bank_rate = tuple(h / eff_nominal for h in l1p.bank_hits)

    if l1p is not None:
        state.l1_read_lines += l1p.read_lines
        state.l1_write_lines += l1p.write_lines
        for b, h in enumerate(l1p.bank_hits):
            state.l1_bank_hits[b] += h
    state.hw_macs += item.hw_macs

    return ActiveCmd(
        item=item,
        start_cycle=t_now,
        rem_work=eff_nominal,
        axi_min_end_cycle=axi_end,
        bank_rate=bank_rate,
        rho_self=l1p.rho_self if l1p is not None else 1.0,
        atomic_group_bgs=l1p.atomic_group_bgs if l1p is not None else 0,
        port_m1_rd_rate=l1p.port_m1_rd_rate if l1p is not None else 0.0,
    )


def _classify_bottleneck(
    pipe_utils: Sequence[float],
    l1_conflict_pct: float,
    frontend_fifo_stall_cycles: int,
    total_wait_event_stall_cycles: int,
    axi_bw_util: float,
) -> BottleneckClass:
    """Exact 7-enum bottleneck priority decision tree (p1_ca_model_lld.md §6.2.3).

    Rule 1: l1_conflict_pct > 10.0 -> L1_CONFLICT_BOUND
    Rule 2: max(pipe_utils) >= 0.45 -> dominant pipe:
            - TMA_LD/TMA_ST -> AXI_BW_BOUND (axi_bw_util >= 0.50) else AXI_LATENCY_BOUND
            - MXU -> COMPUTE_BOUND
            - PPU/VEC -> PPU_VEC_BOUND
    Rule 3: all pipes < 0.45 -> FRONTEND_ISSUE_BOUND if fe_fifo_stall > sum(wait_stall) else SYNC_BUBBLE_BOUND
    """
    if l1_conflict_pct > 10.0:
        return BottleneckClass.L1_CONFLICT_BOUND

    u_ld, u_st, u_mxu, u_ppu, u_vec = pipe_utils
    r_max = max(pipe_utils)
    if r_max >= 0.45:
        u_tma = max(u_ld, u_st)
        u_pv = max(u_ppu, u_vec)
        if u_tma >= u_mxu and u_tma >= u_pv:
            return BottleneckClass.AXI_BW_BOUND if axi_bw_util >= 0.50 else BottleneckClass.AXI_LATENCY_BOUND
        if u_mxu >= u_pv:
            return BottleneckClass.COMPUTE_BOUND
        return BottleneckClass.PPU_VEC_BOUND

    if frontend_fifo_stall_cycles > total_wait_event_stall_cycles:
        return BottleneckClass.FRONTEND_ISSUE_BOUND
    return BottleneckClass.SYNC_BUBBLE_BOUND


def run_simulation(
    insns: Sequence[DecodedInsn],
    sku: SkuHardwareConfig,
    prof: MicroarchTimingProfile,
    meta: Optional[WorkloadMeta] = None,
    *,
    record_trace: bool = False,
) -> CaSimResult:
    """Run piecewise-constant discrete-event timing simulation on decoded instructions."""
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
        eps_t = _time_eps(t_now)

        # ── Step A: Fixed-point zero-delay state transitions at t_now ──
        progressed = True
        while progressed:
            progressed = False

            # A1. Retire completed active commands (including LUT_SRAM same-bank write-snoop invalidation)
            for p in range(5):
                act = state.active[p]
                if act is None:
                    continue
                if act.rem_work <= eps_t:
                    act.rem_work = 0.0
                if act.is_complete(t_now, eps_t):
                    state.retired_cmds[p] += 1
                    # §4.2.3: TMA_LOAD_2D -> LUT_SRAM same-bank write snoop invalidates active LUT cache
                    if act.item.lut_wr_bank_mask != 0 and state.active_lut_valid:
                        if (act.item.lut_wr_bank_mask >> state.active_lut_bank) & 1:
                            state.active_lut_valid = False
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
                if (state.pipe_ready_cycle[p] - t_now) > eps_t:
                    continue
                while state.fifos[p]:
                    if (state.pipe_ready_cycle[p] - t_now) > eps_t:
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
            if not state.halted and (state.frontend_next_cycle - t_now) <= eps_t:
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
        if state.halted and all_pipes_idle and (state.axi.all_drained_cycle - t_now) <= eps_t:
            final_cycles = max(1, math.ceil(t_now - eps_t) + prof.halt_drain_overhead)
            return _build_result(state, final_cycles)

        # ── Step C: Compute piecewise-constant L1 + Port M1 arbitration rates rho[0..4] ──
        rho, rho_bank = compute_l1_arb_rates_detailed(state.active, sku, prof, work_eps=eps_t)

        # ── Step D: Compute earliest next time increment dt directly (avoids large-t_now cancellation) ──
        dt_candidates: List[float] = []
        if (not state.halted) and (state.issue_wait_mask == 0) and (state.fifo_stall_since is None):
            fe_dt = state.frontend_next_cycle - t_now
            if fe_dt > eps_t:
                dt_candidates.append(fe_dt)

        for p in range(5):
            act = state.active[p]
            if act is None:
                if state.fifos[p]:
                    rd_dt = state.pipe_ready_cycle[p] - t_now
                    if rd_dt > eps_t:
                        dt_candidates.append(rd_dt)
                continue
            if act.rem_work > eps_t:
                if rho[p] > 0.0:
                    dt_candidates.append(act.rem_work / rho[p])
            axi_dt = act.axi_min_end_cycle - t_now
            if axi_dt > eps_t:
                dt_candidates.append(axi_dt)

        if state.halted and all_pipes_idle:
            drain_dt = state.axi.all_drained_cycle - t_now
            if drain_dt > eps_t:
                dt_candidates.append(drain_dt)

        if not dt_candidates:
            blocked = tuple(
                p for p in range(5) if state.blocked_wait_since[p] is not None
            ) + ((int(PipeId.ISSUE),) if state.issue_wait_mask != 0 else ())
            raise CaDeadlockError(int(t_now), blocked, tuple(state.evt_cnt))

        dt = min(dt_candidates)
        t_next = t_now + dt
        if t_next <= t_now:
            t_next = math.nextafter(t_now, math.inf)
            dt = t_next - t_now

        if t_next > prof.max_sim_cycles:
            raise CaWatchdogTimeoutError(
                int(t_next), state.pc, prof.max_sim_cycles, "Exceeded max_sim_cycles watchdog"
            )

        # ── Step E: Advance active pipes across [t_now, t_next) ──
        eps_next = _time_eps(t_next)
        for p in range(5):
            act = state.active[p]
            if act is None:
                continue
            state.pipe_busy[p] += dt
            if act.rem_work > eps_t:
                work_done = rho[p] * dt
                if act.rem_work <= work_done + eps_next:
                    act.rem_work = 0.0
                else:
                    act.rem_work = max(0.0, act.rem_work - work_done)
                if rho[p] < 1.0 - _EPS:
                    state.l1_conflict_stall[p] += (1.0 - rho[p]) * dt
                if rho[p] < rho_bank[p] - _EPS:
                    state.port_m1_stall[p] += (rho_bank[p] - rho[p]) * dt
            else:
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
    total_port_m1_stall = sum(int(round(x)) for x in state.port_m1_stall)
    sum_busy = sum(pipe_busy_ints)
    conflict_rate = total_l1_conflict / max(1, sum_busy)
    l1_metrics = L1Metrics(
        total_read_lines=state.l1_read_lines,
        total_write_lines=state.l1_write_lines,
        bank_access_counts=tuple(state.l1_bank_hits),
        bg_access_counts=bg_counts,
        total_conflict_stall_cycles=total_l1_conflict,
        critical_conflict_stall_cycles=total_l1_conflict,
        conflict_rate=conflict_rate,
        port_m1_stall_cycles=total_port_m1_stall,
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
    total_wait_stall = sum(int(round(w)) for w in state.wait_stall) + fe_evt_stall
    bottleneck = _classify_bottleneck(
        pipe_utils,
        conflict_rate * 100.0,
        fe_fifo_stall,
        total_wait_stall,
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
        ca_preset=prof.ca_preset,
        active_lut_valid=state.active_lut_valid,
        active_lut_bank=state.active_lut_bank,
    )
