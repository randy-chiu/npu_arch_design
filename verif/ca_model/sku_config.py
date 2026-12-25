"""Layer-1 SSOT hardware config & Layer-2 microarchitecture timing profiles for CA Model.

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §1.2, §1.3, §2.2, 附录 A, 附录 C
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Zero dependency on verif/pv_model/ or third-party libraries (pure Python stdlib).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Dict, Literal, Optional, Tuple

from sw.common.hw_cost_primitives import (
    MXU_PIPE_DRAIN_CYC,
    PPU_PIPE_DRAIN_CYC,
)
from sw.compiler.ir.npu_isa_v1 import PipeId
from sw.compiler.ir.npu_sku_params import (
    COMMON_PARAMS,
    DEFAULT_SKU,
    SKU_SHA256,
    SKUS,
)


# ---------------------------------------------------------------------------
# Exception hierarchy (aligned with CSU_IRQ_BITS in npu_isa_v1.jsonc)
# ---------------------------------------------------------------------------

class CaModelError(Exception):
    """Base exception for all Cycle-Accurate Model errors."""


class CaIllegalInsnError(CaModelError):
    """Maps to CSU_IRQ_BITS['ILLEGAL_INSN'] (bit 1)."""

    def __init__(self, pc: int, raw_u64: int, reason: str) -> None:
        self.pc = pc
        self.raw_u64 = raw_u64
        self.reason = reason
        super().__init__(f"ILLEGAL_INSN at PC={pc} (0x{raw_u64:016x}): {reason}")


class CaL1OobError(CaModelError):
    """Maps to CSU_IRQ_BITS['L1_OOB'] (bit 2)."""

    def __init__(self, pc: int, addr_line: int, region: str, limit: str) -> None:
        self.pc = pc
        self.addr_line = addr_line
        self.region = region
        self.limit = limit
        super().__init__(
            f"L1_OOB at PC={pc}: addr=0x{addr_line:04x} outside {region} ({limit})"
        )


class CaEventOverflowError(CaModelError):
    """Maps to CSU_IRQ_BITS['EVENT_OVF'] (bit 4)."""

    def __init__(self, pc: int, event_mask: int, cycle: int) -> None:
        self.pc = pc
        self.event_mask = event_mask
        self.cycle = cycle
        super().__init__(
            f"EVENT_OVF at PC={pc}, cycle={cycle}: event_mask=0x{event_mask:04x} reached max count"
        )


class CaLoopStackError(CaModelError):
    """Maps to CSU_IRQ_BITS['LOOP_STACK_ERR'] (bit 5)."""

    def __init__(self, pc: int, lvl: int, stack_depth: int, reason: str = "") -> None:
        self.pc = pc
        self.lvl = lvl
        self.stack_depth = stack_depth
        self.reason = reason
        msg = f"LOOP_STACK_ERR at PC={pc}, lvl={lvl}, depth={stack_depth}"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class CaDeadlockError(CaModelError):
    """Maps to CSU_IRQ_BITS['WDT_TIMEOUT'] (bit 6) via static/dynamic deadlock."""

    def __init__(
        self,
        cycle: int,
        blocked_pipes: Tuple[int, ...],
        evt_cnt: Tuple[int, ...],
    ) -> None:
        self.cycle = cycle
        self.blocked_pipes = blocked_pipes
        self.evt_cnt = evt_cnt
        super().__init__(
            f"DEADLOCK_DETECTED at cycle={cycle}: blocked_pipes={blocked_pipes}, evt_cnt={evt_cnt}"
        )


class CaWatchdogTimeoutError(CaModelError):
    """Maps to CSU_IRQ_BITS['WDT_TIMEOUT'] (bit 6)."""

    def __init__(self, cycle: int, pc: int, limit: int, reason: str = "") -> None:
        self.cycle = cycle
        self.pc = pc
        self.limit = limit
        self.reason = reason
        msg = f"WDT_TIMEOUT at PC={pc}, cycle={cycle} (limit={limit})"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class CaNpubFormatError(CaModelError):
    """Host-side .npub container validation failure (magic/CRC/alignment)."""


# ---------------------------------------------------------------------------
# Layer-1 SSOT Hardware Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SkuHardwareConfig:
    """Layer-1 hardware invariants loaded strictly from npu_sku_params.py (SSOT)."""
    sku_name: str
    # Common invariants
    m0: int
    k0: int
    n0: int
    l1_line_bytes: int
    l1_num_banks: int
    l1_bank_groups: int
    acc_num_banks: int
    acc_bank_kb: int
    lut_sram_kb: int
    scalar_rf_slots: int
    agu_slots: int
    hw_loop_levels: int
    event_slots: int
    event_max_count: int
    ext_addr_bits: int
    ext_base_slots: int
    # Per-SKU params
    num_cores: int
    phys_k0: int
    freq_mhz: int
    macs_per_core: int
    l1_kb: int
    ibuf_each_kb: int
    inst_fifo_kb: int
    vec_lanes: int
    shared_l2_kb: int
    axi_data_bits: int
    axi_num_ports: int
    axi_outstanding: int
    ibuf_a_kb: int = 4
    ibuf_b_kb: int = 2
    sku_sha256: str = SKU_SHA256

    @classmethod
    def from_sku(
        cls,
        sku_name: str = DEFAULT_SKU,
        *,
        phys_k0_override: Optional[int] = None,
    ) -> "SkuHardwareConfig":
        if sku_name not in SKUS:
            raise ValueError(f"Unknown SKU {sku_name!r}; available: {sorted(SKUS.keys())}")
        s = SKUS[sku_name]
        c = COMMON_PARAMS
        phys_k0 = s["phys_k0"] if phys_k0_override is None else phys_k0_override
        if phys_k0 <= 0 or c["K0"] % phys_k0 != 0:
            raise ValueError(f"Invalid phys_k0={phys_k0}; must divide K0={c['K0']}")
        macs = c["M0"] * phys_k0 * c["N0"] if phys_k0_override is not None else s["macs_per_core"]
        return cls(
            sku_name=sku_name,
            m0=c["M0"],
            k0=c["K0"],
            n0=c["N0"],
            l1_line_bytes=c["L1_LINE_BYTES"],
            l1_num_banks=c["L1_NUM_BANKS"],
            l1_bank_groups=c["L1_BANK_GROUPS"],
            acc_num_banks=c["ACC_NUM_BANKS"],
            acc_bank_kb=c["ACC_BANK_KB"],
            lut_sram_kb=c["LUT_SRAM_KB"],
            scalar_rf_slots=c["SCALAR_RF_SLOTS"],
            agu_slots=c["AGU_SLOTS"],
            hw_loop_levels=c["HW_LOOP_LEVELS"],
            event_slots=c["EVENT_SLOTS"],
            event_max_count=c["EVENT_MAX_COUNT"],
            ext_addr_bits=c["EXT_ADDR_BITS"],
            ext_base_slots=c["EXT_BASE_SLOTS"],
            num_cores=s["num_cores"],
            phys_k0=phys_k0,
            freq_mhz=s["freq_mhz"],
            macs_per_core=macs,
            l1_kb=s["l1_kb"],
            ibuf_each_kb=s["ibuf_each_kb"],
            ibuf_a_kb=s.get("ibuf_a_kb", s["ibuf_each_kb"]),
            ibuf_b_kb=s.get("ibuf_b_kb", s["ibuf_each_kb"]),
            inst_fifo_kb=s["inst_fifo_kb"],
            vec_lanes=s["vec_lanes"],
            shared_l2_kb=s["shared_l2_kb"],
            axi_data_bits=s["axi_data_bits"],
            axi_num_ports=s["axi_num_ports"],
            axi_outstanding=s["axi_outstanding"],
        )

    @property
    def k_fold_factor(self) -> int:
        return self.k0 // self.phys_k0

    @property
    def l1_max_lines(self) -> int:
        return (self.l1_kb * 1024) // self.l1_line_bytes

    @property
    def l1_addr_width(self) -> int:
        return (self.l1_max_lines - 1).bit_length()

    @property
    def axi_beat_bytes(self) -> int:
        return self.axi_data_bits // 8

    @property
    def banks_per_group(self) -> int:
        return self.l1_num_banks // self.l1_bank_groups

    @property
    def acc_bank_lines(self) -> int:
        return (self.acc_bank_kb * 1024) // self.l1_line_bytes

    @property
    def lut_sram_lines(self) -> int:
        return (self.lut_sram_kb * 1024) // self.l1_line_bytes

    @property
    def ibuf_a_slots(self) -> int:
        """Number of 1 KB (16 rows x 64 B) K-slice slots in diagonal IBUF_A (4 KB -> 4 slots)."""
        return max(1, self.ibuf_a_kb)


# ---------------------------------------------------------------------------
# Layer-2 Calibratable Microarchitecture Timing Profile
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MicroarchTimingProfile:
    """Layer-2 microarchitecture timing parameters aligned with Iter-1 MAS (#14, #24, #30)."""
    profile_name: str = "iter1_verilator_default"
    # Frontend & Scoreboard
    issue_width: int = 1
    pipe_fifo_depth: int = 8
    loop_end_bubbles: int = 0
    wait_wake_latency: int = 0
    pipe_event_handoff_cycles: int = 0         # Registered SET_EVENT + WAIT_EVENT FIFO-head handoff (core_frontend.sv: 2 cyc)
    halt_drain_overhead: int = 1
    model_ifetch_axi: bool = True
    ifetch_blocking_window: bool = False       # True: core_frontend.sv single-port BRAM FE_FETCH_WAIT fills min(N,512) insns before FE_RUN
    ifetch_cold_start_cycles: int = 0          # Additional CSU->IFETCH->InstFIFO->Decode startup latency (Phase 2A-1 RTL: 5 w/ blocking window, 9 legacy)
    # MXU (3-stage pipelined mac_pe AREG/MREG/PREG + 2x1KB PREG/aux_reg + 64 B/cyc 512b ACC SRAM)
    mxu_fill_cycles: int = 4
    mxu_drain_cycles: int = 2
    mxu_pipe_drain_cycles: int = MXU_PIPE_DRAIN_CYC  # 3-stage mac_pe drain depth D_pipe=3 (Stage2 MREG + Stage3 PREG + s3_done->aux_reg)
    mxu_acc_flush_cycles: int = 16
    mxu_acc_preload_cycles: int = 16
    mxu_l1_rd_lines_per_cyc: int = 8
    mxu_overlap_l1_compute: bool = True
    mxu_w4_dequant_fill: int = 2
    mxu_ibuf_a_diag_sram: bool = False         # True: Phase 2A-1 CONTRACT-ECO-21C-04 diagonal 1R1W IBUF_A (slots = sku.ibuf_a_slots, 4 KB = 4 slots)
    mxu_ibuf_a_fast_max_stride: int = 0        # 0: ideal unlimited IBUF_A; 4: Iter-1 legacy 2KB IBUF_A fast/slow mode threshold
    mxu_slow_a_block_cycles: int = 18          # Iter-1 legacy slow mode: 16 lines @ 1 line/cyc + 2 FSM cycles per 4-k_t block
    mxu_fast_a_refill_per_mt: bool = False     # True: Iter-1 legacy 4-line/cyc IBUF_A reload on each m_t band
    mxu_serial_acc_preload: bool = False       # False: overlapped target max(T_comp, 32+D_pipe); True: RTL serial MXU_PRELOAD_ACC FSM
    # PPU (16 elems/cyc, 3-stage pipe, bias preload = 2*N_tiles)
    ppu_elems_per_cyc: int = 16
    ppu_pipe_stages: int = PPU_PIPE_DRAIN_CYC
    ppu_preload_tail_cycles: int = 0           # Phase 2A-1 ppu_top.sv: +1 cyc sync read tail when preload_lines > 0
    ppu_bias_lines_per_cyc: int = 1
    ppu_wr_lines_per_cyc: int = 1
    ppu_overlap_res_read: bool = True
    ppu_cycles_per_row: int = 1                # 1: pipelined 16 elems/cyc target; 4: Iter-1 legacy sequential row FSM
    ppu_res_extra_cycles_per_row: int = 0      # 0: overlapped res read; 2: Iter-1 legacy RES_REQ/RES_RSP states
    ppu_param_cycles_per_line: int = 1         # 1: pipelined preload; 2: Iter-1 legacy REQ/RSP per param line
    # VEC (16 elems/cyc INT8/FP16, 8 elems/cyc INT32, 2-stage ALU)
    vec_alu_pipe_stages: int = 2
    vec_chk_and_fetch_overhead: int = 0        # Phase 2A-1 vector_top.sv: VEC_CHK_BOUNDS + M7 sync fetch fill (4 cyc L1 src1 / 3 cyc scalar)
    vec_single_m7_i32_ii2: bool = False        # True: single Port M7 II=2 for INT32 L1+L1 binary ops (CONTRACT-ECO-21C-02)
    vec_fma_pipe_stages: int = 3
    vec_reduce_tree_stages: int = 2
    vec_sfu_pipe_stages: int = 3
    vec_sfu_lanes: int = 8
    vec_scalar_latency: int = 2
    vec_pack_int8_to_32b: bool = False
    vec_cycles_per_beat: int = 1               # 1: pipelined SIMD target; 6: Iter-1 legacy sequential RD0/RD1/EXEC/WR FSM
    vec_scalar_src1_cycles_per_beat: int = 1   # 1: pipelined; 4: Iter-1 legacy sequential RD0/EXEC/WR when src1 is scalar
    # TMA & AXI4
    axi_max_burst_beats: int = 16
    axi_4kb_boundary_bytes: int = 4096
    axi_rd_latency_cycles: int = 8
    axi_wr_bresp_latency_cycles: int = 6
    axi_wr_inter_burst_bubble_cycles: int = 0  # Verilator npu_sim_bridge.cpp: 1 cyc BRESP-head bubble between W bursts
    axi_ddr_eff_bw_gbps: float = 0.0
    axi_port_count_override: Optional[int] = 1
    axi_outstanding_override: Optional[int] = None  # None: use sku.axi_outstanding; 1: Iter-1 legacy single-burst-in-flight FSM
    tma_coalesce_contiguous: bool = True
    tma_l1_tail_cycles: int = 1
    tma_st_pipe_latency_cycles: int = 0        # Phase 2A-1 tma_top.sv OPT-I2-03: 7 cyc streaming pipeline startup+drain
    tma_ld_burst_setup_cycles: int = 0         # Iter-1 legacy LD_AR + turnaround overhead per burst (2 cyc)
    tma_ld_row_overhead_cycles: int = 0        # Iter-1 legacy LD_ROW_CHK overhead per row (1 cyc)
    tma_ld_l1_wr_serial: bool = False          # True: Iter-1 legacy LD_WR_L1 runs serially after LD_R_BEAT (+1 cyc/line)
    tma_st_serial_per_line: bool = False       # True: Iter-1 legacy ST_RD_L1 -> AW -> W -> BRESP serialized per 32B line
    tma_st_row_overhead_cycles: int = 0        # Iter-1 legacy ST_ROW_CHK overhead per row (1 cyc)
    tma_copy_l1_pipe_stages: int = 2
    tma_copy_l1_cycles_per_line: int = 1       # 1: pipelined target; 3: RTL STM_CP_RD_REQ->RD_RSP->WR_REQ serial copy
    # L1 Crossbar (block-partitioned BG + Per-Bank RR)
    l1_bank_map_mode: Literal["block_bg", "low_interleave"] = "block_bg"
    l1_arb_policy: Literal["round_robin", "fixed_priority"] = "round_robin"
    l1_bg_port_cap: int = 4
    l1_model_atomic_group_contention: bool = False  # True in Phase 2A-1 RTL preset: models M3/M4 4-line atomic BG contention in l1_xbar.sv
    # Phase gate & watchdog
    isa_subset_mode: Literal["iter1_19", "p1_full"] = "iter1_19"
    max_dynamic_insns: int = 10_000_000
    max_sim_cycles: int = 100_000_000


PRESET_ITER1_VERILATOR = MicroarchTimingProfile(
    profile_name="iter1_verilator_default",
    axi_rd_latency_cycles=8,
    axi_wr_bresp_latency_cycles=6,
    axi_ddr_eff_bw_gbps=0.0,
    axi_port_count_override=1,
    isa_subset_mode="iter1_19",
)

PRESET_PHASE2A_RTL_CALIBRATED = MicroarchTimingProfile(
    profile_name="phase2a_rtl_full_pipelined_calibrated",
    # Derived 100% from white-box RTL pipeline stages in Phase 2A-1 OPT-I2-01..05 + CONTRACT-ECO-21C-04:
    # - core_frontend.sv: single-port BRAM FE_FETCH_WAIT blocking window + 5 cyc CSU/FE/BRAM startup
    #   + 2 cyc registered SET_EVENT/WAIT_EVENT FIFO-head handoff
    # - tma_top.sv (OPT-I2-01/03): 16/8-Outst 3-stage TMA_LD (7 cyc pipe), 16-beat streaming TMA_ST (7 cyc pipe),
    #   and Verilator npu_sim_bridge.cpp 1-cyc BRESP-head W bubble between bursts
    # - mxu_top.sv (CONTRACT-ECO-21C-04): 4KB diagonal 8x(32x128b) 1R1W 4-slot IBUF_A (8/16 cyc/slice) + serial ACC preload
    # - ppu_top.sv (OPT-I2-02): true 3-stage pipeline II=1 cyc/half-line (7 cyc pipe + 1 cyc preload tail)
    # - vector_top.sv (OPT-I2-05): true 2-stage SIMD II=1 (16 INT8/cyc, 4 cyc CHK+M7 fill overhead; INT32 L1+L1 II=2)
    ifetch_blocking_window=True,
    ifetch_cold_start_cycles=5,
    pipe_event_handoff_cycles=2,
    axi_rd_latency_cycles=0,
    axi_wr_bresp_latency_cycles=0,
    axi_wr_inter_burst_bubble_cycles=1,
    axi_ddr_eff_bw_gbps=0.0,
    axi_port_count_override=1,
    axi_outstanding_override=None,
    tma_coalesce_contiguous=False,
    tma_l1_tail_cycles=7,
    tma_st_pipe_latency_cycles=7,
    tma_ld_burst_setup_cycles=0,
    tma_ld_row_overhead_cycles=0,
    tma_ld_l1_wr_serial=False,
    tma_st_serial_per_line=False,
    tma_st_row_overhead_cycles=0,
    tma_copy_l1_pipe_stages=0,
    tma_copy_l1_cycles_per_line=3,
    mxu_fill_cycles=4,
    mxu_drain_cycles=2,
    mxu_pipe_drain_cycles=3,
    mxu_ibuf_a_diag_sram=True,
    mxu_ibuf_a_fast_max_stride=0,
    mxu_fast_a_refill_per_mt=False,
    mxu_serial_acc_preload=True,
    ppu_pipe_stages=7,
    ppu_preload_tail_cycles=1,
    ppu_cycles_per_row=1,
    ppu_res_extra_cycles_per_row=0,
    ppu_param_cycles_per_line=1,
    vec_alu_pipe_stages=2,
    vec_chk_and_fetch_overhead=4,
    vec_single_m7_i32_ii2=True,
    vec_cycles_per_beat=1,
    vec_scalar_src1_cycles_per_beat=1,
    l1_model_atomic_group_contention=True,
    isa_subset_mode="iter1_19",
)

# Active live RTL calibrated preset tracks current Phase 2A-1 full-pipelined RTL
PRESET_ITER1_RTL_CALIBRATED = PRESET_PHASE2A_RTL_CALIBRATED

PRESET_ITER1_RTL_LEGACY = MicroarchTimingProfile(
    profile_name="iter1_rtl_wave2b_legacy",
    # Historical Iter-1 serial FSM baseline (pre-OPT-I2-01..05) retained for before/after comparison
    ifetch_cold_start_cycles=9,
    axi_rd_latency_cycles=0,
    axi_wr_bresp_latency_cycles=0,
    axi_ddr_eff_bw_gbps=0.0,
    axi_port_count_override=1,
    axi_outstanding_override=1,
    tma_coalesce_contiguous=False,
    tma_l1_tail_cycles=0,
    tma_ld_burst_setup_cycles=2,
    tma_ld_row_overhead_cycles=1,
    tma_ld_l1_wr_serial=True,
    tma_st_serial_per_line=True,
    tma_st_row_overhead_cycles=1,
    mxu_fill_cycles=4,
    mxu_drain_cycles=2,
    mxu_pipe_drain_cycles=3,
    mxu_ibuf_a_fast_max_stride=4,
    mxu_slow_a_block_cycles=18,
    mxu_fast_a_refill_per_mt=True,
    mxu_serial_acc_preload=True,
    ppu_pipe_stages=1,
    ppu_cycles_per_row=4,
    ppu_res_extra_cycles_per_row=2,
    ppu_param_cycles_per_line=2,
    vec_alu_pipe_stages=0,
    vec_cycles_per_beat=6,
    vec_scalar_src1_cycles_per_beat=4,
    isa_subset_mode="iter1_19",
)

PRESET_ASIC_GEN1_4T = MicroarchTimingProfile(
    profile_name="asic_gen1_4t_lpddr5",
    axi_rd_latency_cycles=100,
    axi_wr_bresp_latency_cycles=40,
    axi_ddr_eff_bw_gbps=32.0,
    axi_port_count_override=None,
    isa_subset_mode="p1_full",
)

PRESET_KV260_BOARD = MicroarchTimingProfile(
    profile_name="kv260_iter1_board",
    axi_rd_latency_cycles=20,
    axi_wr_bresp_latency_cycles=12,
    axi_ddr_eff_bw_gbps=10.0,
    axi_port_count_override=1,
    isa_subset_mode="iter1_19",
)


# ---------------------------------------------------------------------------
# Workload Metadata & Simulation Output Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WorkloadMeta:
    """Optional workload metadata for effective MACs, EXT_BASE alignment, and scalar init."""
    name: str = "unnamed"
    effective_macs: Optional[int] = None
    ext_base_addrs: Tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)
    initial_sregs: Dict[int, int] = field(default_factory=dict)


class BottleneckClass(str, Enum):
    COMPUTE_BOUND = "COMPUTE_BOUND"
    AXI_BW_BOUND = "AXI_BW_BOUND"
    AXI_LATENCY_BOUND = "AXI_LATENCY_BOUND"
    L1_CONFLICT_BOUND = "L1_CONFLICT_BOUND"
    SYNC_BUBBLE_BOUND = "SYNC_BUBBLE_BOUND"
    PPU_VEC_BOUND = "PPU_VEC_BOUND"
    FRONTEND_ISSUE_BOUND = "FRONTEND_ISSUE_BOUND"


@dataclass(frozen=True)
class PipeMetrics:
    pipe: PipeId
    busy_cycles: int
    wait_event_stall_cycles: int
    l1_conflict_stall_cycles: int
    axi_stall_cycles: int
    issued_cmds: int
    retired_cmds: int
    utilization: float


@dataclass(frozen=True)
class L1Metrics:
    total_read_lines: int
    total_write_lines: int
    bank_access_counts: Tuple[int, ...]
    bg_access_counts: Tuple[int, ...]
    total_conflict_stall_cycles: int
    critical_conflict_stall_cycles: int
    conflict_rate: float


@dataclass(frozen=True)
class AxiMetrics:
    read_bytes: int
    write_bytes: int
    ifetch_bytes: int
    read_bursts: int
    write_bursts: int
    boundary_4kb_splits: int
    peak_rd_outstanding: int
    peak_wr_outstanding: int
    avg_rd_burst_latency: float
    avg_wr_burst_latency: float
    achieved_rd_bw_gbps: float
    achieved_wr_bw_gbps: float
    achieved_total_bw_gbps: float
    axi_bw_utilization: float


@dataclass(frozen=True)
class CaSimResult:
    sku_name: str
    profile_name: str
    phys_k0: int
    k_fold_factor: int
    freq_mhz: int
    total_cycles: int
    wall_time_us: float
    pipe_busy: Tuple[int, int, int, int, int]
    pipes: Dict[PipeId, PipeMetrics]
    frontend_issue_cycles: int
    frontend_fifo_stall_cycles: int
    frontend_event_stall_cycles: int
    l1: L1Metrics
    axi: AxiMetrics
    hw_macs: int
    effective_macs: int
    mfu_hw_peak: float
    mfu_effective: float
    mxu_active_efficiency: float
    bottleneck_class: BottleneckClass
    dynamic_insn_count: int
    completion_code: int
    trace_events: Tuple[Dict[str, object], ...] = ()

    def to_dict(self) -> Dict[str, object]:
        raw = asdict(self)
        raw["bottleneck_class"] = self.bottleneck_class.value
        raw["pipes"] = {
            p.name: {
                **asdict(m),
                "pipe": p.name,
            }
            for p, m in self.pipes.items()
        }
        return raw


@dataclass(frozen=True)
class RtlPerfSnapshot:
    """RTL / SimBackend / KV260 hardware PMU snapshot (matching npu_job_result_t)."""
    sku_name: str
    phys_k0: int
    total_cycles: int
    pipe_busy: Tuple[int, int, int, int, int]
    completion_code: int = 0
    irq_status: int = 0x1


@dataclass(frozen=True)
class CalibrationReport:
    workload_name: str
    sku_name: str
    phys_k0: int
    ca_total_cycles: int
    rtl_total_cycles: int
    total_cycle_rel_error: float
    passed_15pct_gate: bool
    pipe_ca_busy: Tuple[int, int, int, int, int]
    pipe_rtl_busy: Tuple[int, int, int, int, int]
    pipe_norm_errors: Tuple[float, float, float, float, float]
    pipe_rel_errors: Tuple[Optional[float], ...]
    diagnosis_notes: Tuple[str, ...]
