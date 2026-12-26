"""PV Model architectural state, 48-bit sparse DDR memory model, and SHM mapper.

Design-Doc: verif/pv_model/p1_pv_model_lld.md, arch/specs/npu_isa_v1.md
Sections: §2.3, §3.2.2, §3.2.4, §4.2.1, §4.2.7, §5.2.1, 附录 A.2
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import mmap
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

from sw.compiler.ir.npu_isa_v1 import CSU_IRQ_BITS, CsrId

# Frozen hardware identity constants (Phase 2A-2: bit 0 CAP_INT8 | bit 5 CAP_IM2COL, bit 1 CAP_FP16 = 0)
CSU_ISA_VER_VAL = 0x0101_0000
CSU_CAP_MASK_LO_ITER1_VAL = 0x0000_0001  # Iter-1 compat: Bit 0 INT8 only
CSU_CAP_MASK_LO_VAL = 0x0000_0021        # Phase 2A-2: Bit 0 INT8 | Bit 5 IM2COL
CSU_CAP_MASK_HI_VAL = 0x0000_0000
CSU_SKU_GEOM_VAL = 0x1040_0448  # NUM_CORES=1, L1=4*64KB, L2=0, MXU={M0/4=4,N0/4=4,K0=8}

# Frozen Shadow CSR reset value for CSR_POSTOP_0..3 (Board #23 P0-5 / #30)
CSR_POSTOP_RESET_VAL = 0x0000_007F_FF80  # clamp_max=+127(0x007F), clamp_min=-128(0xFF80)

# AXI4 response codes
AXI_RESP_OKAY = 0
AXI_RESP_SLVERR = 2
AXI_RESP_DECERR = 3

# NPU HAL status codes (matching sw/runtime/include/npu_hal.h)
NPU_OK = 0
NPU_ERR_INVALID_ARG = -1
NPU_ERR_NO_MEM = -2
NPU_ERR_CAP_MISMATCH = -3
NPU_ERR_HW_FAULT = -4
NPU_ERR_TIMEOUT = -5
NPU_ERR_IO = -6

EXT_ADDR_LIMIT = 1 << 48
PAGE_SIZE = 4096


class CoreState(IntEnum):
    IDLE = 0
    RUN = 1
    HALT = 2
    FAULT = 3


class PvFault(Exception):
    """Architectural fault carrying exact CSU_IRQ_STATUS bit index and fault PC."""

    def __init__(self, irq_bit: int, pc: int, message: str = "") -> None:
        self.irq_bit = irq_bit
        self.pc = pc
        super().__init__(f"PvFault(irq_bit={irq_bit}, pc={pc}): {message}")


@dataclass(frozen=True)
class PvConfig:
    sku_name: str = "GEN1_4T"
    num_cores: int = 1
    l1_kb: int = 256
    iter1_p1_profile: Optional[bool] = None
    phase2a2_vision_profile: Optional[bool] = None
    strict_resize_non_overlap: bool = True
    cap_mask: Optional[int] = None
    strict_rsvd_zero: bool = True
    max_steps: int = 2_000_000

    def __post_init__(self) -> None:
        if self.iter1_p1_profile is None and self.phase2a2_vision_profile is None:
            iter1 = False
            p2a2 = True
        elif self.iter1_p1_profile is True and self.phase2a2_vision_profile is None:
            iter1 = True
            p2a2 = False
        elif self.iter1_p1_profile is False and self.phase2a2_vision_profile is None:
            # Explicit iter1_p1_profile=False keeps full P1 decoding without Phase 2A-2 restriction
            iter1 = False
            p2a2 = False
        elif self.phase2a2_vision_profile is True and self.iter1_p1_profile is None:
            iter1 = False
            p2a2 = True
        elif self.phase2a2_vision_profile is False and self.iter1_p1_profile is None:
            iter1 = True
            p2a2 = False
        else:
            iter1 = bool(self.iter1_p1_profile)
            p2a2 = bool(self.phase2a2_vision_profile)

        object.__setattr__(self, "iter1_p1_profile", iter1)
        object.__setattr__(self, "phase2a2_vision_profile", p2a2)

        if self.cap_mask is None:
            default_cap = (
                CSU_CAP_MASK_LO_ITER1_VAL
                if (iter1 and not p2a2)
                else CSU_CAP_MASK_LO_VAL
            )
            object.__setattr__(self, "cap_mask", default_cap)

    @property
    def l1_lines(self) -> int:
        return (self.l1_kb * 1024) // 32


@dataclass
class AguState:
    mode: int = 0  # 0: EXT_32B, 1: L1_16B
    base_acc: int = 0
    init_saved: int = 0
    pp_xor: int = 0
    pp_phase: int = 0
    pp_lvl_mask: int = 0
    reset_on_exit: bool = False
    reset_lvl: int = 0
    steps: List[int] = field(default_factory=lambda: [0, 0, 0, 0])

    def eff_addr(self) -> int:
        if self.mode == 1:
            return (self.base_acc ^ (self.pp_xor if self.pp_phase else 0)) & 0xFFFF
        return self.base_acc & 0xFFFF_FFFF


@dataclass
class LoopFrame:
    active: bool = False
    start_pc: int = 0
    init_cnt: int = 0
    cur_cnt: int = 0


@dataclass(frozen=True)
class DecodedInsn:
    raw_u64: int
    class_id: int
    opcode: int
    flags: int
    dst: int
    src0: int
    src1: int
    imm48: int
    mnemonic: str
    pipe: str


@dataclass
class PipeMicroOp:
    pc: int
    insn: DecodedInsn
    resolved_dst: int
    resolved_src0: int
    resolved_src1: int
    csr_snap: Dict[int, int]
    sreg_snap: Dict[int, int] = field(default_factory=dict)


@dataclass
class PvRunResult:
    status: int
    total_cycles: int
    pipe_busy: Tuple[int, int, int, int, int]
    comp_code: int
    irq_status: int
    fault_pc: int
    insns_executed: int
    epoch_write_log: List[Tuple[int, int, bytes]] = field(default_factory=list)


class PvMemoryModel:
    """48-bit sparse byte-addressable DDR model with AXI fault range injection."""

    def __init__(
        self,
        fault_ranges: Optional[Sequence[Tuple[int, int, int]]] = None,
    ) -> None:
        # page_idx -> bytearray(4096)
        self._pages: Dict[int, bytearray] = {}
        # list of (start_addr, end_addr_exclusive, axi_resp)
        self._fault_ranges: List[Tuple[int, int, int]] = list(fault_ranges or [])

    def add_fault_range(
        self, start_addr: int, size_bytes: int, resp: int = AXI_RESP_SLVERR
    ) -> None:
        self._fault_ranges.append((start_addr, start_addr + size_bytes, resp))

    def _check_fault(self, paddr48: int, length: int) -> int:
        if paddr48 < 0 or length < 0 or (paddr48 + length) > EXT_ADDR_LIMIT:
            return AXI_RESP_DECERR
        end = paddr48 + length
        for f_lo, f_hi, f_resp in self._fault_ranges:
            if paddr48 < f_hi and end > f_lo:
                return f_resp
        return AXI_RESP_OKAY

    def read(self, paddr48: int, length: int) -> Tuple[int, bytes]:
        if length == 0:
            return (AXI_RESP_OKAY, b"")
        resp = self._check_fault(paddr48, length)
        if resp != AXI_RESP_OKAY:
            return (resp, b"")
        out = bytearray(length)
        pos = 0
        addr = paddr48
        while pos < length:
            page_idx = addr >> 12
            off = addr & 0xFFF
            chunk = min(PAGE_SIZE - off, length - pos)
            pg = self._pages.get(page_idx)
            if pg is not None:
                out[pos : pos + chunk] = pg[off : off + chunk]
            pos += chunk
            addr += chunk
        return (AXI_RESP_OKAY, bytes(out))

    def write(self, paddr48: int, data: bytes) -> int:
        length = len(data)
        if length == 0:
            return AXI_RESP_OKAY
        resp = self._check_fault(paddr48, length)
        if resp != AXI_RESP_OKAY:
            return resp
        pos = 0
        addr = paddr48
        while pos < length:
            page_idx = addr >> 12
            off = addr & 0xFFF
            chunk = min(PAGE_SIZE - off, length - pos)
            pg = self._pages.get(page_idx)
            if pg is None:
                pg = bytearray(PAGE_SIZE)
                self._pages[page_idx] = pg
            pg[off : off + chunk] = data[pos : pos + chunk]
            pos += chunk
            addr += chunk
        return AXI_RESP_OKAY

    def write_bytes(self, paddr48: int, data: bytes) -> None:
        resp = self.write(paddr48, data)
        if resp != AXI_RESP_OKAY:
            raise ValueError(f"DDR write failed at {paddr48:#x} len={len(data)} resp={resp}")

    def read_bytes(self, paddr48: int, length: int) -> bytes:
        resp, data = self.read(paddr48, length)
        if resp != AXI_RESP_OKAY:
            raise ValueError(f"DDR read failed at {paddr48:#x} len={length} resp={resp}")
        return data

    def snapshot_region(self, paddr48: int, length: int) -> bytes:
        return self.read_bytes(paddr48, length)


class ShmMappedMemoryModel(PvMemoryModel):
    """Zero-copy 48-bit DDR view backed by a single POSIX mmap region + inline region table."""

    def __init__(
        self,
        shm_buf: mmap.mmap,
        shm_size: int,
        regions: Sequence[Tuple[int, int, int]],
    ) -> None:
        super().__init__()
        self._shm = shm_buf
        self._shm_size = shm_size
        # list of (dma_paddr, size_bytes, shm_offset)
        self._regions = list(regions)

    def _find_region(self, paddr48: int, length: int) -> Optional[int]:
        if paddr48 < 0 or length < 0 or (paddr48 + length) > EXT_ADDR_LIMIT:
            return None
        end = paddr48 + length
        for base, sz, shm_off in self._regions:
            if paddr48 >= base and end <= (base + sz):
                off = shm_off + (paddr48 - base)
                if off >= 0 and (off + length) <= self._shm_size:
                    return off
        return None

    def read(self, paddr48: int, length: int) -> Tuple[int, bytes]:
        if length == 0:
            return (AXI_RESP_OKAY, b"")
        off = self._find_region(paddr48, length)
        if off is None:
            return (AXI_RESP_DECERR, b"")
        return (AXI_RESP_OKAY, bytes(self._shm[off : off + length]))

    def write(self, paddr48: int, data: bytes) -> int:
        length = len(data)
        if length == 0:
            return AXI_RESP_OKAY
        off = self._find_region(paddr48, length)
        if off is None:
            return AXI_RESP_DECERR
        self._shm[off : off + length] = data
        return AXI_RESP_OKAY


class PvCoreState:
    """Complete architectural state for 1x Global CSU + 1x NPU Core (Gen-1)."""

    def __init__(self, cfg: PvConfig) -> None:
        self.cfg = cfg
        self.l1 = bytearray(cfg.l1_kb * 1024)
        self.acc = [bytearray(16 * 1024), bytearray(16 * 1024)]
        self.lut_sram = bytearray(4 * 1024)
        self.sreg: List[int] = [0] * 256
        self.agu: List[AguState] = [AguState() for _ in range(8)]
        self.loops: List[LoopFrame] = [LoopFrame() for _ in range(4)]
        self.csr: List[int] = [0] * 64
        self.evt: List[int] = [0] * 16
        self.v_mask: int = 0

        # Global CSU registers
        self.cmd_base: int = 0
        self.cmd_len_bytes: int = 0
        self.state: CoreState = CoreState.IDLE
        self.pc: int = 0
        self.fault_pc: int = 0
        self.comp_code: int = 0
        self.core_halt_mask: int = 0
        self.irq_status: int = 0
        self.irq_enable: int = 0
        self.total_cycles: int = 0
        self.pipe_busy: List[int] = [0, 0, 0, 0, 0]
        self.halted_fetch: bool = False
        self.halt_notify_host: bool = False
        self.insns_executed: int = 0
        self.epoch_id: int = 0
        self.epoch_write_log: List[Tuple[int, int, bytes]] = []

        self.reset(global_rst=True)

    def reset_shadow_csrs_g1_g6(self) -> None:
        """Reset G1..G6 Shadow CSRs to exact p1_mas_pinlist.md §2.2 values (#23 P0-5)."""
        for cid in range(8, 64):
            self.csr[cid] = 0
        for cid in (
            CsrId.CSR_POSTOP_0,
            CsrId.CSR_POSTOP_1,
            CsrId.CSR_POSTOP_2,
            CsrId.CSR_POSTOP_3,
        ):
            self.csr[int(cid)] = CSR_POSTOP_RESET_VAL

    def clear_per_job_state(self) -> None:
        """Auto-clear on DOORBELL=1 (ISA §3.5 rule 1 + #23 P0-5)."""
        self.evt = [0] * 16
        self.loops = [LoopFrame() for _ in range(4)]
        self.agu = [AguState() for _ in range(8)]
        self.v_mask = 0
        self.reset_shadow_csrs_g1_g6()
        self.core_halt_mask = 0
        self.comp_code = 0
        self.fault_pc = 0
        self.total_cycles = 0
        self.pipe_busy = [0, 0, 0, 0, 0]
        self.halted_fetch = False
        self.halt_notify_host = False
        self.insns_executed = 0
        self.epoch_id = 0
        self.epoch_write_log = []

    def reset(self, global_rst: bool = True) -> None:
        self.clear_per_job_state()
        self.sreg = [0] * 256
        self.sreg[0] = 0
        self.sreg[1] = 0  # CORE_ID = 0
        self.sreg[2] = self.cfg.num_cores  # NUM_CORES
        self.sreg[3] = 0  # CYCLE_LO
        self.state = CoreState.IDLE
        self.pc = 0
        if global_rst:
            for cid in range(8):
                self.csr[cid] = 0
            self.cmd_base = 0
            self.cmd_len_bytes = 0
            self.irq_status = 0
            self.irq_enable = 0

    def read_sreg(self, addr: int) -> int:
        if addr < 0xF000 or addr > 0xF0FF:
            raise PvFault(
                CSU_IRQ_BITS["ILLEGAL_INSN"],
                self.pc,
                f"Scalar register address {addr:#x} out of [0xF000, 0xF0FF]",
            )
        idx = addr - 0xF000
        if idx == 0:
            return 0
        if idx == 1:
            return 0
        if idx == 2:
            return self.cfg.num_cores
        if idx == 3:
            return self.total_cycles & 0xFFFF_FFFF
        return self.sreg[idx] & 0xFFFF_FFFF

    def write_sreg(self, addr: int, val: int) -> None:
        if addr < 0xF004 or addr > 0xF0FF:
            raise PvFault(
                CSU_IRQ_BITS["ILLEGAL_INSN"],
                self.pc,
                f"Illegal write to scalar register {addr:#x} (only S4..S255 writable)",
            )
        self.sreg[addr - 0xF000] = val & 0xFFFF_FFFF
