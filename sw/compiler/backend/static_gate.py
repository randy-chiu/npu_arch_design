"""3.2c 5-Pipe Abstract State Machine, Vector-Clock VC[5] Formal Static Gate & External Span Derivation.

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §5.1, §5.2, §5.2.1, §5.2.2, §5.2.3, §5.2.4, §5.3
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/machine_ir.py

Extracted from `pipe_scheduler.py` per 1.3 architecture ruling (Wave 4).
Implements:
  - Phase 1: Structural, Phase 2A-2 24-insn (or strict Iter-1 19-insn) whitelist, CSR payload, rsvd(0),
    SREG RO & 4-level HW loop stack checks.
  - Phase 2: Dynamic loop + 8-slot @AGU unrolling, SW-ECO-02 carry-free pp_xor validation, L1/ACC/LUT_SRAM/SREG
    OOB checks, Phase 2A-2 Vision/LUT rules (`TMA_LOAD_IM2COL` unique DDR tight bound & `pad_val`, `TMA_RESIZE`
    FP16 scale & strict L1 non-overlap, `TMA_LOAD_2D -> LUT_SRAM`, `PPU_STORE UINT8/FP16=0x8` interlock,
    `VEC_ADD/SUB/MUL/MAX UINT8`, `VEC_FMA` RMW, `VEC_CAST` 5x5 + unequal-width non-overlap, `VEC_SFU` LUT 8..15),
    and SW-ECO-03 static derivation of `ext_io_min_bytes` (Slots 4, 5, 7) + `req_cap_mask`.
  - Phase 3: 5-pipe FIFO discrete-event abstract interpreter + VC[5] Happens-Before RAW/WAR/WAW race proof
    covering `("L1", line)`, `("ACC", bank)`, and `("LUT_BANK", b)` (uninitialized read, missing RAW-LUT/WAR-LUT).
  - Phase 4: Final 16-slot event conservation (`#SET == #WAIT`, all 16 counters == 0 at HALT).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Set, Tuple

from sw.compiler.ir.machine_ir import (
    CAP_IM2COL,
    CAP_INT8,
    EventSlotBudget,
    PHASE2A2_DELTA_INSNS,
    TMA_LD_AUX_CSRS,
)
from sw.compiler.ir.npu_isa_v1 import DType, ONCHIP_ADDR_MAP, PipeId
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.schedule_ir import (
    LUT_BANK_STRIDE_LINES,
    LUT_SRAM_BASE,
    LUT_SRAM_END,
    is_valid_pp_xor,
)
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.kernels.base import KernelOp, ceil_div

L1_LINE_BYTES = COMMON_PARAMS["L1_LINE_BYTES"]
AGU_ALIAS_BASE = ONCHIP_ADDR_MAP["AGU_ALIAS_BASE"]
AGU_ALIAS_END = ONCHIP_ADDR_MAP["AGU_ALIAS_END"]
ACC_BANK0_BASE = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
ACC_BANK0_END = ONCHIP_ADDR_MAP["ACC_BANK0_END"]
ACC_BANK1_BASE = ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]
ACC_BANK1_END = ONCHIP_ADDR_MAP["ACC_BANK1_END"]
SCALAR_BASE = ONCHIP_ADDR_MAP["SCALAR_BASE"]
SCALAR_END = ONCHIP_ADDR_MAP["SCALAR_END"]
LUT_ARCH_END = 0xEEFF

_EXT_IO_FENCE_SLOTS: Tuple[int, int, int] = (4, 5, 7)
_VEC_BASIC_DTYPES_P2A2 = frozenset({int(DType.INT8), int(DType.UINT8), int(DType.INT32)})
_VEC_BASIC_DTYPES_ITER1 = frozenset({int(DType.INT8), int(DType.INT32)})
_VEC_FMA_DTYPES = frozenset({int(DType.INT8), int(DType.UINT8), int(DType.INT16), int(DType.INT32)})
_VEC_CAST_DTYPES = frozenset({int(DType.INT8), int(DType.UINT8), int(DType.INT16), int(DType.INT32), int(DType.FP16)})
_RESIZE_NEAREST_DTYPES = _VEC_CAST_DTYPES
_RESIZE_BILINEAR_DTYPES = frozenset({int(DType.INT8), int(DType.UINT8)})
_DTYPE_ELEM_BYTES: Dict[int, int] = {
    int(DType.INT8): 1,
    int(DType.UINT8): 1,
    int(DType.INT16): 2,
    int(DType.INT32): 4,
    int(DType.FP16): 2,
}


@dataclass(frozen=True)
class GateReport:
    passed: bool
    total_insns: int
    max_in_flight_events: Dict[int, int]
    final_events: Dict[int, int]
    max_l1_line_used: int
    max_loop_depth: int
    ext_io_min_bytes: Tuple[int, int, int] = (0, 0, 0)
    req_cap_mask: int = CAP_INT8


@dataclass
class _SimAgu:
    mode: int = 0
    base_acc: int = 0
    pp_xor: int = 0
    pp_lvl_mask: int = 0
    pp_phase: int = 0
    reset_on_exit: int = 0
    reset_lvl: int = 0
    init_saved: int = 0
    steps: List[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.steps is None:
            self.steps = [0, 0, 0, 0]

    def eff_addr(self) -> int:
        if self.mode == 1:
            return (self.base_acc ^ (self.pp_xor if self.pp_phase else 0)) & 0xFFFF
        return self.base_acc & 0xFFFF_FFFF


@dataclass
class _PipeEventItem:
    mnemonic: str
    pipe_id: int
    dst: int
    consume: int
    reads: Set[Tuple[str, int]]
    writes: Set[Tuple[str, int]]
    pc: int


def _resolve_onchip(addr: int, agus: List[_SimAgu]) -> int:
    if AGU_ALIAS_BASE <= addr <= AGU_ALIAS_END:
        slot = addr - AGU_ALIAS_BASE
        return agus[slot].eff_addr()
    return addr


def _resolve_ext_offset(
    use_agu_ext: int,
    hi_or_alias: int,
    lo: int,
    agus: List[_SimAgu],
    pc: int,
    what: str,
) -> int:
    if use_agu_ext:
        if not (AGU_ALIAS_BASE <= hi_or_alias <= AGU_ALIAS_END):
            raise CompilerError(
                "E_CG_L1_OOB",
                "codegen",
                f"pc={pc}: {what} uses invalid EXT AGU alias {hi_or_alias:#x}",
            )
        slot = hi_or_alias - AGU_ALIAS_BASE
        return agus[slot].eff_addr()
    return ((hi_or_alias & 0xFFFF) << 16) | (lo & 0xFFFF)


def _check_l1_range(base: int, count: int, l1_max_lines: int, pc: int, what: str) -> Set[int]:
    if base < 0 or count <= 0 or base + count > l1_max_lines:
        raise CompilerError(
            "E_CG_L1_OOB",
            "codegen",
            f"pc={pc}: {what} L1 range [{base:#x}, {base + count:#x}) exceeds L1 capacity {l1_max_lines:#x}",
        )
    return set(range(base, base + count))


def _check_l1_agu_and_range(
    raw_addr: int,
    span: int,
    agus: List[_SimAgu],
    l1_max_lines: int,
    pc: int,
    what: str,
) -> Tuple[int, Set[int]]:
    """Resolve optional @AGU alias, validate SW-ECO-02 pp_xor invariant & Ping/Pong L1 bounds."""
    if AGU_ALIAS_BASE <= raw_addr <= AGU_ALIAS_END:
        slot = raw_addr - AGU_ALIAS_BASE
        a = agus[slot]
        eff = a.eff_addr()
        lines = _check_l1_range(eff, span, l1_max_lines, pc, what)
        if a.mode == 1 and a.pp_xor > 0:
            if not is_valid_pp_xor(eff, span, a.pp_xor, require_canonical=False):
                raise CompilerError(
                    "E_CG_L1_OOB",
                    "codegen",
                    f"pc={pc}: {what} @AGU{slot} violates SW-ECO-02 pp_xor invariant "
                    f"(eff={eff:#x}, span={span}, pp_xor={a.pp_xor:#x})",
                )
            partner = (eff ^ a.pp_xor) & 0xFFFF
            _check_l1_range(partner, span, l1_max_lines, pc, f"{what} @AGU{slot} pp_partner")
        return eff, lines
    eff = raw_addr
    lines = _check_l1_range(eff, span, l1_max_lines, pc, what)
    return eff, lines


def _check_acc_addr(addr: int, m_tiles: int, n_tiles: int, pc: int) -> int:
    need = m_tiles * n_tiles * 32
    if ACC_BANK0_BASE <= addr <= ACC_BANK0_END and addr + need - 1 <= ACC_BANK0_END:
        return 0
    if ACC_BANK1_BASE <= addr <= ACC_BANK1_END and addr + need - 1 <= ACC_BANK1_END:
        return 1
    raise CompilerError(
        "E_CG_ACC_OOB", "codegen", f"pc={pc}: ACC range [{addr:#x}, {addr + need:#x}) out of ACC_BANK0/1 bounds"
    )


def _check_fp16_resize_scale(bits16: int, pc: int, axis_name: str) -> int:
    """Validate positive finite IEEE-754 FP16 scale and compute exact Q16.16 reciprocal step (ISA §5.15.1)."""
    sign = (bits16 >> 15) & 0x1
    exp = (bits16 >> 10) & 0x1F
    mant = bits16 & 0x3FF
    if sign != 0 or exp == 31 or (exp == 0 and mant == 0):
        raise CompilerError(
            "E_CG_OPCODE_DISALLOWED",
            "codegen",
            f"pc={pc}: TMA_RESIZE {axis_name} FP16={bits16:#06x} must be positive finite",
        )
    if exp >= 1:
        denom = 1024 + mant
        num = 1 << (41 - exp)
    else:
        denom = mant
        num = 1 << 40
    step_q16 = (num + denom - 1) // denom
    if step_q16 >= (1 << 32):
        raise CompilerError(
            "E_CG_OPCODE_DISALLOWED",
            "codegen",
            f"pc={pc}: TMA_RESIZE {axis_name} FP16={bits16:#06x} yields step_q16={step_q16} >= 2^32",
        )
    return step_q16


def _check_lut_sram_range(
    raw_addr: int,
    span: int,
    agus: List[_SimAgu],
    pc: int,
    what: str,
) -> Tuple[int, Set[int]]:
    """Validate TMA_LOAD_2D target inside physical 4 KB LUT_SRAM [0xE000, 0xE07F] and return touched banks."""
    if AGU_ALIAS_BASE <= raw_addr <= AGU_ALIAS_END:
        slot = raw_addr - AGU_ALIAS_BASE
        a = agus[slot]
        eff = a.eff_addr()
        if a.mode == 1 and a.pp_xor > 0:
            if not is_valid_pp_xor(eff, span, a.pp_xor, require_canonical=False):
                raise CompilerError(
                    "E_CG_L1_OOB",
                    "codegen",
                    f"pc={pc}: {what} @AGU{slot} violates pp_xor invariant in LUT_SRAM",
                )
            partner = (eff ^ a.pp_xor) & 0xFFFF
            if partner < LUT_SRAM_BASE or span <= 0 or partner + span > LUT_SRAM_END + 1:
                raise CompilerError(
                    "E_CG_L1_OOB",
                    "codegen",
                    f"pc={pc}: {what} @AGU{slot} partner [{partner:#x}, {partner + span:#x}) exceeds LUT_SRAM",
                )
    else:
        eff = raw_addr

    if eff < LUT_SRAM_BASE or span <= 0 or eff + span > LUT_SRAM_END + 1:
        raise CompilerError(
            "E_CG_L1_OOB",
            "codegen",
            f"pc={pc}: {what} LUT_SRAM range [{eff:#x}, {eff + span:#x}) out of [0xE000, 0xE080)",
        )
    banks = {(ln - LUT_SRAM_BASE) // LUT_BANK_STRIDE_LINES for ln in range(eff, eff + span)}
    return eff, banks


def verify_static_gates(
    ops: List[KernelOp],
    isa: IsaSpec,
    sku_name: str = "GEN1_4T",
    iter1_p1_only: Optional[bool] = None,
    *,
    phase2a2_only: bool = True,
    const_size: Optional[int] = None,
    arena_size: Optional[int] = None,
) -> GateReport:
    """Exhaustive 4-phase static gate: opcode/CSR/rsvd, HW loops, @AGU SW-ECO-02 pp_xor & L1/ACC/LUT/SREG OOB,
    Phase 2A-2 Vision/LUT rules, SW-ECO-03 external I/O min-byte fence derivation, 5-pipe FIFO deadlock/overflow/
    balance, and Vector-Clock VC[5] RAW/WAR/WAW race detection."""
    if not ops:
        raise CompilerError("E_CG_MISSING_HALT", "codegen", "Program is empty (missing HALT)")
    if ops[-1].mnemonic != "HALT":
        raise CompilerError("E_CG_MISSING_HALT", "codegen", f"Program must end with HALT, got {ops[-1].mnemonic!r}")

    # Resolve whitelist & feature mode cleanly while preserving strict legacy iter1_p1_only=True callers
    if iter1_p1_only is True:
        strict_iter1 = True
        phase2a2_mode = False
        enforce_whitelist = True
    elif iter1_p1_only is False:
        strict_iter1 = False
        phase2a2_mode = True
        enforce_whitelist = False
    else:
        strict_iter1 = False
        phase2a2_mode = True
        enforce_whitelist = bool(phase2a2_only)

    sku = isa.get_sku(sku_name)
    l1_max_lines = (int(sku["l1_kb"]) * 1024) // L1_LINE_BYTES

    # ── Phase 1: Structural, Opcode, CSR, rsvd(0), and HW Loop Verification ──
    loop_stack: List[Tuple[int, int]] = []
    active_lvls: Set[int] = set()
    max_loop_depth = 0
    loop_begin_to_end: Dict[int, int] = {}
    req_cap_mask = CAP_INT8

    for pc, op in enumerate(ops):
        desc = isa.get_insn(op.mnemonic)
        if enforce_whitelist:
            allowed = isa.is_iter1_p1_allowed(op.mnemonic) if strict_iter1 else isa.is_phase2a2_allowed(op.mnemonic)
            if not allowed:
                stage_lbl = "Iter-1 19-insn P1" if strict_iter1 else "Phase 2A-2 24-insn active"
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: {op.mnemonic!r} disallowed in {stage_lbl} set"
                )
        if op.mnemonic == "CFG_SETI":
            cid = op.csr_id if op.csr_id is not None else int(op.flags.get("csr_id", -1))
            isa.validate_csr_payload(cid, op.imm48, phase2a2=phase2a2_mode)
            if cid in TMA_LD_AUX_CSRS:
                req_cap_mask |= CAP_IM2COL
        else:
            f_u6 = isa.pack_flags(op.mnemonic, op.flags)
            word = (
                ((desc.class_id & 0xF) << 60)
                | ((desc.opcode & 0x3F) << 54)
                | ((f_u6 & 0x3F) << 48)
                | ((op.dst & 0xFFFF) << 32)
                | ((op.src0 & 0xFFFF) << 16)
                | (op.src1 & 0xFFFF)
            )
            if word & isa.rsvd_zero_mask(op.mnemonic, f_u6):
                raise CompilerError("E_CG_RSVD_NONZERO", "codegen", f"pc={pc}: {op.mnemonic} has non-zero rsvd(0)")

            if op.mnemonic in PHASE2A2_DELTA_INSNS:
                req_cap_mask |= CAP_IM2COL

            if op.mnemonic == "TMA_LOAD_2D" and int(op.flags.get("bcast_en", 0)) != 0 and enforce_whitelist:
                raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: disallows bcast_en=1")
            if op.mnemonic == "MOVI":
                if not (SCALAR_BASE + 4 <= op.dst <= SCALAR_END):
                    raise CompilerError("E_CG_SREG_RO", "codegen", f"pc={pc}: MOVI target {op.dst:#x} is RO or OOB")
            elif op.mnemonic == "MXU_GEMM" and enforce_whitelist:
                if int(op.flags.get("act_dtype", 0)) != int(DType.INT8):
                    raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: MXU_GEMM requires INT8")
            elif op.mnemonic == "PPU_STORE":
                out_dt = int(op.flags.get("out_dtype", 0))
                acc_fp32 = int(op.flags.get("acc_is_fp32", 0))
                if enforce_whitelist and acc_fp32 != 0:
                    raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: PPU_STORE requires acc_is_fp32=0")
                if strict_iter1:
                    if out_dt != int(DType.INT8):
                        raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: Iter-1 PPU_STORE requires INT8")
                elif enforce_whitelist:
                    if out_dt not in (int(DType.INT8), int(DType.UINT8), int(DType.FP16)):
                        raise CompilerError(
                            "E_CG_OPCODE_DISALLOWED",
                            "codegen",
                            f"pc={pc}: Phase 2A-2 PPU_STORE out_dtype={out_dt:#x} disallowed (only INT8=0x0, UINT8=0x1, FP16=0x8; Q15=0x4 forbidden)",
                        )
                if out_dt in (int(DType.UINT8), int(DType.FP16)):
                    req_cap_mask |= CAP_IM2COL
            elif op.mnemonic in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX") and enforce_whitelist:
                vdt = int(op.flags.get("dtype", 0))
                valid_vdt = _VEC_BASIC_DTYPES_ITER1 if strict_iter1 else _VEC_BASIC_DTYPES_P2A2
                if vdt not in valid_vdt:
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: {op.mnemonic} dtype={vdt:#x} disallowed"
                    )
            elif op.mnemonic == "VEC_FMA" and enforce_whitelist:
                vdt = int(op.flags.get("dtype", 0))
                if vdt not in _VEC_FMA_DTYPES:
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: VEC_FMA dtype={vdt:#x} disallowed"
                    )
                if "dwconv" in op.comment.lower() and not (vdt == int(DType.INT32) and int(op.flags.get("sat_en", 0)) == 1):
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: DWConv VEC_FMA requires dtype=INT32 and sat_en=1",
                    )
            elif op.mnemonic == "VEC_CAST" and enforce_whitelist:
                dst_dt = int(op.flags.get("dst_dtype", 0))
                rm = int(op.flags.get("round_mode", 0))
                src_dt = op.src1 & 0xF
                if rm not in (0, 1) or dst_dt not in _VEC_CAST_DTYPES or src_dt not in _VEC_CAST_DTYPES:
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: VEC_CAST disallowed src_dtype={src_dt:#x} dst_dtype={dst_dt:#x} round_mode={rm}",
                    )
            elif op.mnemonic == "VEC_SFU" and enforce_whitelist:
                vdt = int(op.flags.get("dtype", 0))
                fid = op.src1 & 0xF
                if vdt not in (int(DType.INT8), int(DType.UINT8)) or not (8 <= fid <= 15):
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: Phase 2A-2 VEC_SFU requires INT8/UINT8 and sfu_func_id in [8..15], got dtype={vdt:#x} fid={fid}",
                    )
            elif op.mnemonic == "TMA_RESIZE":
                mode = int(op.flags.get("mode", 0))
                rdt = int(op.flags.get("dtype", 0))
                if not (SCALAR_BASE <= op.src1 <= SCALAR_END):
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: TMA_RESIZE SRC1={op.src1:#x} must be scalar S0..S255",
                    )
                if enforce_whitelist:
                    valid_rdt = _RESIZE_BILINEAR_DTYPES if mode == 1 else _RESIZE_NEAREST_DTYPES
                    if rdt not in valid_rdt:
                        raise CompilerError(
                            "E_CG_OPCODE_DISALLOWED",
                            "codegen",
                            f"pc={pc}: TMA_RESIZE mode={mode} disallows dtype={rdt:#x}",
                        )

        if op.mnemonic == "LOOP_BEGIN":
            lvl = int(op.flags.get("lvl", 0))
            if lvl in active_lvls or len(loop_stack) >= COMMON_PARAMS["HW_LOOP_LEVELS"]:
                raise CompilerError("E_CG_LOOP_ERR", "codegen", f"pc={pc}: Loop stack depth/re-entry error lvl={lvl}")
            if op.flags.get("dyn_sreg_cnt", 0) and not (SCALAR_BASE <= op.dst <= SCALAR_END):
                raise CompilerError("E_CG_SREG_RO", "codegen", f"pc={pc}: LOOP_BEGIN dyn_sreg {op.dst:#x} OOB")
            active_lvls.add(lvl)
            loop_stack.append((pc, lvl))
            max_loop_depth = max(max_loop_depth, len(loop_stack))
        elif op.mnemonic == "LOOP_END":
            lvl = int(op.flags.get("lvl", 0))
            if not loop_stack or loop_stack[-1][1] != lvl:
                raise CompilerError("E_CG_LOOP_ERR", "codegen", f"pc={pc}: Mismatched LOOP_END lvl={lvl}")
            b_pc, _ = loop_stack.pop()
            active_lvls.remove(lvl)
            if ops[b_pc].src0 != (pc - b_pc):
                raise CompilerError(
                    "E_CG_LOOP_ERR",
                    "codegen",
                    f"pc={b_pc}: LOOP_BEGIN end_pc_off={ops[b_pc].src0} != actual {pc - b_pc}",
                )
            loop_begin_to_end[b_pc] = pc

    if loop_stack:
        raise CompilerError("E_CG_LOOP_ERR", "codegen", f"Unclosed LOOP_BEGIN at pc={loop_stack[-1][0]}")

    # ── Phase 2: Dynamic Loop + @AGU Expansion, SW-ECO-02 pp_xor, Vision/LUT & External Span Derivation ──
    csrs: Dict[int, int] = {i: 0 for i in range(64)}
    for cid in range(0x0C, 0x10):
        csrs[cid] = 0x0000_007F_FF80  # Doorbell reset defaults (#30 P0-5)
    sregs: Dict[int, int] = {i: 0 for i in range(256)}
    agus = [_SimAgu() for _ in range(COMMON_PARAMS["AGU_SLOTS"])]
    pipe_q: List[Deque[_PipeEventItem]] = [deque() for _ in range(5)]

    # Loop runtime state per level
    loop_start_pc = [0] * 4
    loop_rem = [0] * 4
    loop_init = [0] * 4
    max_l1_used = 0
    ext_io_max: Dict[int, int] = {s: 0 for s in _EXT_IO_FENCE_SLOTS}
    pc = 0
    dyn_steps = 0
    # Scale simulation step budget with static program size so legitimate large-resolution
    # models (e.g. YOLOv8n/s-640 with 575K~1M+ ops and K-loops) never false-positive while
    # short/nested runaway loops still trip E_CG_LOOP_ERR promptly.
    max_dyn_steps = max(200_000, len(ops) * 16)

    while pc < len(ops):
        dyn_steps += 1
        if dyn_steps > max_dyn_steps:
            raise CompilerError(
                "E_CG_LOOP_ERR",
                "codegen",
                f"Static simulation exceeded max_dyn_steps={max_dyn_steps} (infinite/runaway loop?)",
            )
        op = ops[pc]
        m = op.mnemonic

        if m == "NOP":
            pc += 1
        elif m == "MOVI":
            sidx = op.dst - SCALAR_BASE
            if int(op.flags.get("is_fp16_low", 0)):
                sregs[sidx] = op.src1 & 0xFFFF
            else:
                sregs[sidx] = ((op.src0 & 0xFFFF) << 16) | (op.src1 & 0xFFFF)
            pc += 1
        elif m == "HALT":
            break
        elif m == "CFG_SETI":
            cid = op.csr_id if op.csr_id is not None else int(op.flags["csr_id"])
            csrs[cid] = op.imm48
            pc += 1
        elif m == "AGU_INIT":
            slot = int(op.flags["slot"])
            mode = int(op.flags["mode"])
            roe = int(op.flags.get("reset_on_exit", 0))
            a = agus[slot]
            a.mode = mode
            a.reset_on_exit = roe
            a.pp_phase = 0
            a.reset_lvl = (op.src1 >> 4) & 0x3
            if mode == 1:
                a.pp_xor = op.dst
                a.base_acc = op.src0
                a.pp_lvl_mask = op.src1 & 0xF
                # SW-ECO-02: allow 180-deg out-of-phase init_l1 = base ^ pp_xor (require_canonical=False);
                # full span check (eff ^ (eff + span - 1)) < (pp_xor & -pp_xor) runs at every L1 dereference.
                if a.pp_xor > 0 and not is_valid_pp_xor(a.base_acc, 1, a.pp_xor, require_canonical=False):
                    raise CompilerError(
                        "E_CG_L1_OOB",
                        "codegen",
                        f"pc={pc}: AGU_INIT slot={slot} invalid pp_xor={a.pp_xor:#x} for init_l1={a.base_acc:#x}",
                    )
            else:
                a.pp_xor = 0
                a.base_acc = ((op.dst & 0xFFFF) << 16) | (op.src0 & 0xFFFF)
                a.pp_lvl_mask = 0
            a.init_saved = a.base_acc
            pc += 1
        elif m == "AGU_STEP":
            slot = int(op.flags["slot"])
            lvl = int(op.flags["lvl"])
            raw_u32 = ((op.dst & 0xFFFF) << 16) | (op.src0 & 0xFFFF)
            step_i32 = raw_u32 - (1 << 32) if (raw_u32 & (1 << 31)) else raw_u32
            agus[slot].steps[lvl] = step_i32
            pc += 1
        elif m == "LOOP_BEGIN":
            lvl = int(op.flags["lvl"])
            cnt = op.dst
            for a in agus:
                if a.reset_on_exit and a.reset_lvl == lvl:
                    a.init_saved = a.base_acc
            if cnt == 0:
                pc = pc + 1 + op.src0
            else:
                loop_start_pc[lvl] = pc + 1
                loop_rem[lvl] = cnt
                loop_init[lvl] = cnt
                pc += 1
        elif m == "LOOP_END":
            lvl = int(op.flags["lvl"])
            if loop_rem[lvl] > 1:
                loop_rem[lvl] -= 1
                mask = op.dst & 0xFF
                for s in range(8):
                    if (mask >> s) & 1:
                        a = agus[s]
                        if a.mode == 1:
                            step16 = a.steps[lvl] & 0xFFFF
                            a.base_acc = (a.base_acc + step16) & 0xFFFF
                        else:
                            a.base_acc = (a.base_acc + a.steps[lvl]) & 0xFFFF_FFFF
                        if (a.pp_lvl_mask >> lvl) & 1:
                            a.pp_phase ^= 1
                pc = loop_start_pc[lvl]
            else:
                loop_rem[lvl] = loop_init[lvl]
                for a in agus:
                    if a.reset_on_exit and a.reset_lvl == lvl:
                        a.base_acc = a.init_saved
                        a.pp_phase = 0
                pc += 1
        elif m == "SET_EVENT":
            sp = int(op.flags["src_pipe_id"])
            pipe_q[sp].append(_PipeEventItem("SET_EVENT", sp, op.dst, 0, set(), set(), pc))
            pc += 1
        elif m == "WAIT_EVENT":
            dp = int(op.flags["dst_pipe_id"])
            if dp < 5:
                pipe_q[dp].append(
                    _PipeEventItem("WAIT_EVENT", dp, op.dst, int(op.flags.get("consume_en", 1)), set(), set(), pc)
                )
            pc += 1
        elif m == "TMA_LOAD_2D":
            rows = (csrs[0x19] >> 32) & 0xFFFF
            row_bytes = (csrs[0x19] >> 16) & 0xFFFF
            l1_stride = csrs[0x18] & 0xFFFF
            eff_stride = l1_stride if l1_stride > 0 else ceil_div(row_bytes, L1_LINE_BYTES)
            row_lines = ceil_div(row_bytes, L1_LINE_BYTES)
            span = (rows - 1) * eff_stride + row_lines if rows > 0 else 0
            dst_raw_eff = _resolve_onchip(op.dst, agus)
            base_id = int(op.flags.get("base_id", 0))
            ext_end = 0
            if rows > 0:
                ext_off = _resolve_ext_offset(
                    int(op.flags.get("use_agu_ext", 0)), op.src0, op.src1, agus, pc, "TMA_LOAD_2D ext"
                )
                ext_stride = (csrs[0x18] >> 16) & 0xFFFF_FFFF
                eff_ext_stride = ext_stride if ext_stride > 0 else row_bytes
                ext_end = ext_off + (rows - 1) * eff_ext_stride + row_bytes
                if base_id in ext_io_max and ext_end > ext_io_max[base_id]:
                    ext_io_max[base_id] = ext_end

            if LUT_SRAM_BASE <= dst_raw_eff <= LUT_ARCH_END:
                if strict_iter1:
                    raise CompilerError("E_CG_L1_OOB", "codegen", f"pc={pc}: Iter-1 disallows LUT_SRAM target {dst_raw_eff:#x}")
                _lut_eff, lut_banks = _check_lut_sram_range(op.dst, span, agus, pc, "TMA_LOAD_2D LUT_SRAM")
                if base_id == 6 and const_size is not None and ext_end > const_size:
                    raise CompilerError(
                        "E_CG_L1_OOB",
                        "codegen",
                        f"pc={pc}: TMA_LOAD_2D LUT ConstBlob end {ext_end} exceeds const_size {const_size}",
                    )
                req_cap_mask |= CAP_IM2COL
                pipe_q[PipeId.TMA_LD].append(
                    _PipeEventItem(m, PipeId.TMA_LD, 0, 0, set(), {("LUT_BANK", b) for b in lut_banks}, pc)
                )
            else:
                dst_l1, w_lines = _check_l1_agu_and_range(op.dst, span, agus, l1_max_lines, pc, "TMA_LOAD_2D dst")
                max_l1_used = max(max_l1_used, dst_l1 + span)
                pipe_q[PipeId.TMA_LD].append(
                    _PipeEventItem(m, PipeId.TMA_LD, 0, 0, set(), {("L1", l) for l in w_lines}, pc)
                )
            pc += 1
        elif m == "TMA_LOAD_IM2COL":
            req_cap_mask |= CAP_IM2COL
            fmap_csr = csrs[0x1B]
            kern_csr = csrs[0x1C]
            tile_csr = csrs[0x1D]

            if (fmap_csr >> 47) & 0x1:
                raise CompilerError("E_CG_RSVD_NONZERO", "codegen", f"pc={pc}: CSR_IM2COL_FMAP[47] rsvd(0) non-zero")
            if (kern_csr >> 41) & 0x7F:
                raise CompilerError("E_CG_RSVD_NONZERO", "codegen", f"pc={pc}: CSR_IM2COL_KERNEL[47:41] rsvd(0) non-zero")

            fmap_layout = (fmap_csr >> 46) & 0x1
            fmap_dtype = (fmap_csr >> 42) & 0xF
            in_h = (fmap_csr >> 28) & 0x3FFF
            in_w = (fmap_csr >> 14) & 0x3FFF
            in_c = fmap_csr & 0x3FFF
            if fmap_layout != 0 or fmap_dtype not in (int(DType.INT8), int(DType.UINT8)):
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"pc={pc}: TMA_LOAD_IM2COL requires NHWC (layout=0) and INT8/UINT8, got layout={fmap_layout} dtype={fmap_dtype:#x}",
                )
            if in_h == 0 or in_w == 0 or in_c == 0:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"pc={pc}: TMA_LOAD_IM2COL zero fmap dim ({in_h}, {in_w}, {in_c})",
                )

            deconv_zero_ins = (kern_csr >> 40) & 0x1
            if deconv_zero_ins != 0:
                raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: TMA_LOAD_IM2COL deconv_zero_ins=1 disallowed")
            dil_h = ((kern_csr >> 36) & 0xF) + 1
            dil_w = ((kern_csr >> 32) & 0xF) + 1
            kh = ((kern_csr >> 28) & 0xF) + 1
            kw = ((kern_csr >> 24) & 0xF) + 1
            stride_h = ((kern_csr >> 20) & 0xF) + 1
            stride_w = ((kern_csr >> 16) & 0xF) + 1
            pad_top = (kern_csr >> 12) & 0xF
            pad_left = (kern_csr >> 4) & 0xF

            out_w = (tile_csr >> 37) & 0x7FF
            oh_start = (tile_csr >> 26) & 0x7FF
            ow_start = (tile_csr >> 15) & 0x7FF
            out_pix_cnt = ((tile_csr >> 8) & 0x7F) + 1
            ic_tile_bytes = (tile_csr & 0xFF) + 1
            if out_w == 0 or ow_start >= out_w:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"pc={pc}: TMA_LOAD_IM2COL invalid tile out_w={out_w} ow_start={ow_start}",
                )

            oh_off = _resolve_onchip(op.src0, agus)
            ic_tile_off = _resolve_onchip(op.src1, agus)
            b_elem = 1
            if ic_tile_off + ic_tile_bytes > in_c * b_elem:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"pc={pc}: TMA_LOAD_IM2COL ic_tile [{ic_tile_off}, {ic_tile_off + ic_tile_bytes}) exceeds in_c*B={in_c * b_elem}",
                )

            pad_en = int(op.flags.get("pad_en", 0))
            out_layout = int(op.flags.get("out_layout", 0))
            base_id = int(op.flags.get("base_id", 0))
            fmap_ext_off32 = (csrs[0x18] >> 16) & 0xFFFF_FFFF
            l1_stride_lines = csrs[0x18] & 0xFFFF
            pad_val = csrs[0x19] & 0xFFFF
            if pad_en == 1:
                if (pad_val >> 8) != 0:
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: TMA_LOAD_IM2COL 8-bit pad_val={pad_val:#x} must have pad_val[15:8]==0",
                    )
                if "maxpool" in op.comment.lower():
                    exp_qmin = 0x80 if fmap_dtype == int(DType.INT8) else 0x00
                    if (pad_val & 0xFF) != exp_qmin:
                        raise CompilerError(
                            "E_CG_OPCODE_DISALLOWED",
                            "codegen",
                            f"pc={pc}: MaxPool2d TMA_LOAD_IM2COL pad_val={pad_val:#x} must equal q_min={exp_qmin:#x}",
                        )

            if out_layout == 0:
                s_min = ceil_div(kh * kw * ic_tile_bytes, L1_LINE_BYTES)
                if l1_stride_lines != 0 and l1_stride_lines < s_min:
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: TMA_LOAD_IM2COL layout=0 l1_stride={l1_stride_lines} < S_min={s_min}",
                    )
                s_line = l1_stride_lines if l1_stride_lines != 0 else s_min
                l_tot = (out_pix_cnt - 1) * s_line + s_min
            else:
                s_fmin = ceil_div(ic_tile_bytes, L1_LINE_BYTES)
                if l1_stride_lines != 0 and l1_stride_lines < s_fmin:
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: TMA_LOAD_IM2COL layout=1 l1_stride={l1_stride_lines} < S_fmin={s_fmin}",
                    )
                s_flat = l1_stride_lines if l1_stride_lines != 0 else s_fmin
                l_tot = (kh * kw * out_pix_cnt - 1) * s_flat + s_fmin

            dst_l1, w_lines = _check_l1_agu_and_range(op.dst, l_tot, agus, l1_max_lines, pc, "TMA_LOAD_IM2COL dst")
            max_l1_used = max(max_l1_used, dst_l1 + l_tot)

            # Exact hardware-reached unique DDR tight upper bound (3.2c LLD §5.2.2 & §5.2.4):
            # E_ext,im2col = fmap_ext_off32 + (ih_max * W_in + iw_max) * (C_in * B_elem) + ic_tile_off + ic_tile_bytes
            cur_oh = oh_start + oh_off
            cur_ow = ow_start
            ih_max = -1
            iw_max = -1
            for _p in range(out_pix_cnt):
                p_ih_max = -1
                for r in range(kh):
                    ih = cur_oh * stride_h - pad_top + r * dil_h
                    if 0 <= ih < in_h and ih > p_ih_max:
                        p_ih_max = ih
                if p_ih_max >= 0:
                    p_iw_max = -1
                    for s_tap in range(kw):
                        iw = cur_ow * stride_w - pad_left + s_tap * dil_w
                        if 0 <= iw < in_w and iw > p_iw_max:
                            p_iw_max = iw
                    if p_iw_max >= 0:
                        if p_ih_max > ih_max:
                            ih_max = p_ih_max
                        if p_iw_max > iw_max:
                            iw_max = p_iw_max
                if cur_ow + 1 == out_w:
                    cur_ow = 0
                    cur_oh += 1
                else:
                    cur_ow += 1

            e_ext_im2col = (
                fmap_ext_off32 + (ih_max * in_w + iw_max) * (in_c * b_elem) + ic_tile_off + ic_tile_bytes
                if (ih_max >= 0 and iw_max >= 0)
                else 0
            )
            if base_id in ext_io_max and e_ext_im2col > ext_io_max[base_id]:
                ext_io_max[base_id] = e_ext_im2col
            if base_id == 1 and arena_size is not None and e_ext_im2col > arena_size:
                raise CompilerError(
                    "E_CG_L1_OOB",
                    "codegen",
                    f"pc={pc}: TMA_LOAD_IM2COL Arena read end {e_ext_im2col} exceeds arena_size {arena_size}",
                )

            pipe_q[PipeId.TMA_LD].append(
                _PipeEventItem(m, PipeId.TMA_LD, 0, 0, set(), {("L1", l) for l in w_lines}, pc)
            )
            pc += 1
        elif m == "TMA_RESIZE":
            req_cap_mask |= CAP_IM2COL
            rshape = csrs[0x1B]
            rctrl = csrs[0x1C]
            in_h = (rshape >> 36) & 0xFFF
            in_w = (rshape >> 24) & 0xFFF
            out_h = (rshape >> 12) & 0xFFF
            out_w = rshape & 0xFFF
            if in_h == 0 or in_w == 0 or out_h == 0 or out_w == 0:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"pc={pc}: TMA_RESIZE zero dim ({in_h}, {in_w}, {out_h}, {out_w})",
                )
            if (rctrl >> 2) & 0x3FF:
                raise CompilerError("E_CG_RSVD_NONZERO", "codegen", f"pc={pc}: CSR_RESIZE_CTRL[11:2] rsvd(0) non-zero")
            c_lines = (rctrl >> 12) & 0xFFF
            coord_mode = (rctrl >> 1) & 0x1
            layout = rctrl & 0x1
            if c_lines == 0 or layout != 0:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"pc={pc}: TMA_RESIZE requires c_lines>0 and NHWC layout=0, got c_lines={c_lines} layout={layout}",
                )
            align_corners = int(op.flags.get("align_corners", 0))
            if align_corners == 1 and coord_mode == 1:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"pc={pc}: TMA_RESIZE forbids align_corners=1 combined with coord_mode=1 (half_pixel)",
                )
            sval = sregs[op.src1 - SCALAR_BASE]
            _check_fp16_resize_scale((sval >> 16) & 0xFFFF, pc, "scale_h")
            _check_fp16_resize_scale(sval & 0xFFFF, pc, "scale_w")

            src_span = in_h * in_w * c_lines
            dst_span = out_h * out_w * c_lines
            src_l1, r_lines = _check_l1_agu_and_range(op.src0, src_span, agus, l1_max_lines, pc, "TMA_RESIZE src")
            dst_l1, w_lines = _check_l1_agu_and_range(op.dst, dst_span, agus, l1_max_lines, pc, "TMA_RESIZE dst")
            max_l1_used = max(max_l1_used, src_l1 + src_span, dst_l1 + dst_span)
            if src_l1 < dst_l1 + dst_span and dst_l1 < src_l1 + src_span:
                raise CompilerError(
                    "E_CG_DATA_RACE",
                    "codegen",
                    f"pc={pc}: TMA_RESIZE L1 src [{src_l1:#x}, {src_l1 + src_span:#x}) overlaps dst [{dst_l1:#x}, {dst_l1 + dst_span:#x})",
                )
            pipe_q[PipeId.TMA_LD].append(
                _PipeEventItem(
                    m, PipeId.TMA_LD, 0, 0, {("L1", l) for l in r_lines}, {("L1", l) for l in w_lines}, pc
                )
            )
            pc += 1
        elif m == "TMA_STORE_2D":
            rows = (csrs[0x21] >> 32) & 0xFFFF
            row_bytes = (csrs[0x21] >> 16) & 0xFFFF
            l1_stride = csrs[0x20] & 0xFFFF
            eff_stride = l1_stride if l1_stride > 0 else ceil_div(row_bytes, L1_LINE_BYTES)
            row_lines = ceil_div(row_bytes, L1_LINE_BYTES)
            span = (rows - 1) * eff_stride + row_lines if rows > 0 else 0
            src_l1, r_lines = _check_l1_agu_and_range(op.src1, span, agus, l1_max_lines, pc, "TMA_STORE_2D src")
            max_l1_used = max(max_l1_used, src_l1 + span)
            base_id = int(op.flags.get("base_id", 0))
            if rows > 0 and base_id in ext_io_max:
                ext_off = _resolve_ext_offset(
                    int(op.flags.get("use_agu_ext", 0)), op.dst, op.src0, agus, pc, "TMA_STORE_2D ext"
                )
                ext_stride = (csrs[0x20] >> 16) & 0xFFFF_FFFF
                eff_ext_stride = ext_stride if ext_stride > 0 else row_bytes
                ext_end = ext_off + (rows - 1) * eff_ext_stride + row_bytes
                if ext_end > ext_io_max[base_id]:
                    ext_io_max[base_id] = ext_end
            pipe_q[PipeId.TMA_ST].append(
                _PipeEventItem(m, PipeId.TMA_ST, 0, 0, {("L1", l) for l in r_lines}, set(), pc)
            )
            pc += 1
        elif m == "TMA_COPY_L1":
            if op.flags.get("mode_2d", 0) == 0:
                cnt = op.src1
                src_l1, r_lines = _check_l1_agu_and_range(op.src0, cnt, agus, l1_max_lines, pc, "TMA_COPY_L1 src")
                dst_l1, w_lines = _check_l1_agu_and_range(op.dst, cnt, agus, l1_max_lines, pc, "TMA_COPY_L1 dst")
                max_l1_used = max(max_l1_used, src_l1 + cnt, dst_l1 + cnt)
            else:
                rows = (csrs[0x21] >> 32) & 0xFFFF
                row_bytes = (csrs[0x21] >> 16) & 0xFFFF
                dst_st = csrs[0x20] & 0xFFFF
                src_st = op.src1
                rl = ceil_div(row_bytes, L1_LINE_BYTES)
                s_span = (rows - 1) * (src_st or rl) + rl if rows > 0 else 0
                d_span = (rows - 1) * (dst_st or rl) + rl if rows > 0 else 0
                src_l1, r_lines = _check_l1_agu_and_range(op.src0, s_span, agus, l1_max_lines, pc, "TMA_COPY_L1 2d src")
                dst_l1, w_lines = _check_l1_agu_and_range(op.dst, d_span, agus, l1_max_lines, pc, "TMA_COPY_L1 2d dst")
                max_l1_used = max(max_l1_used, src_l1 + s_span, dst_l1 + d_span)
            pipe_q[PipeId.TMA_ST].append(
                _PipeEventItem(
                    m, PipeId.TMA_ST, 0, 0, {("L1", l) for l in r_lines}, {("L1", l) for l in w_lines}, pc
                )
            )
            pc += 1
        elif m == "MXU_GEMM":
            acc_ea = _resolve_onchip(op.dst, agus)
            mxu_s = csrs[0x28]
            mt = (mxu_s >> 28) & 0x3FFF
            nt = (mxu_s >> 14) & 0x3FFF
            kt = mxu_s & 0x3FFF
            bank_id = _check_acc_addr(acc_ea, mt, nt, pc)
            a_span = mt * 16 * ceil_div(kt * 8, L1_LINE_BYTES)
            b_span = kt * nt * 4
            a_ea, ra = _check_l1_agu_and_range(op.src0, a_span, agus, l1_max_lines, pc, "MXU_GEMM A")
            b_ea, rb = _check_l1_agu_and_range(op.src1, b_span, agus, l1_max_lines, pc, "MXU_GEMM B")
            max_l1_used = max(max_l1_used, a_ea + a_span, b_ea + b_span)
            reads = {("L1", l) for l in (ra | rb)}
            if op.flags.get("acc_en", 0):
                reads.add(("ACC", bank_id))
            writes = {("ACC", bank_id)}
            pipe_q[PipeId.MXU].append(_PipeEventItem(m, PipeId.MXU, 0, 0, reads, writes, pc))
            pc += 1
        elif m == "PPU_STORE":
            acc_ea = _resolve_onchip(op.src0, agus)
            mxu_s = csrs[0x28]
            mt = (mxu_s >> 28) & 0x3FFF
            nt = (mxu_s >> 14) & 0x3FFF
            bank_id = _check_acc_addr(acc_ea, mt, nt, pc)
            out_dt = int(op.flags.get("out_dtype", 0))
            ppu_attr = csrs[0x29]
            res_l1 = (ppu_attr >> 32) & 0xFFFF
            dst_stride = (ppu_attr >> 16) & 0xFFFF
            res_dtype = (ppu_attr >> 12) & 0xF
            postop_id = (ppu_attr >> 2) & 0x3
            quant_id = ppu_attr & 0x3
            q_csr = csrs[0x08 + quant_id]
            p_csr = csrs[0x0C + postop_id]
            scale_is_fp16 = (q_csr >> 42) & 0x1
            shift_amt = (q_csr >> 32) & 0xFF
            res_add_en = (p_csr >> 37) & 0x1

            # Strict PPU_STORE out_dtype <-> scale_is_fp16 / shift_amt / res_dtype interlock (3.2c LLD §5.2.2)
            if out_dt == int(DType.FP16):
                if scale_is_fp16 != 1 or shift_amt != 0:
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: PPU_STORE(FP16=0x8) requires scale_is_fp16==1 && shift_amt==0 (got fp16={scale_is_fp16}, shift={shift_amt})",
                    )
                if res_add_en and res_dtype != int(DType.FP16):
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: PPU_STORE(FP16) with res_add_en=1 requires res_dtype=FP16(0x8), got {res_dtype:#x}",
                    )
            else:
                if scale_is_fp16 != 0 or shift_amt > 47:
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: PPU_STORE(INT8/UINT8) requires scale_is_fp16==0 && shift_amt<=47 (got fp16={scale_is_fp16}, shift={shift_amt})",
                    )
                if res_add_en and res_dtype not in (int(DType.INT8), int(DType.UINT8)):
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: PPU_STORE(INT8/UINT8) with res_add_en=1 requires res_dtype in INT8/UINT8, got {res_dtype:#x}",
                    )

            b_out = 2 if out_dt == int(DType.FP16) else 1
            s_out_min = ceil_div(nt * 16 * b_out, L1_LINE_BYTES)
            if dst_stride != 0 and dst_stride < s_out_min:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"pc={pc}: PPU_STORE dst_stride={dst_stride} < S_out_min={s_out_min}",
                )
            eff_st = dst_stride if dst_stride > 0 else s_out_min
            out_span = (mt * 16 - 1) * eff_st + s_out_min if mt > 0 else 0
            dst_l1, w_out = _check_l1_agu_and_range(op.dst, out_span, agus, l1_max_lines, pc, "PPU_STORE dst")
            max_l1_used = max(max_l1_used, dst_l1 + out_span)
            reads: Set[Tuple[str, int]] = {("ACC", bank_id)}
            if op.flags.get("bias_en", 0):
                bias_l1, rb = _check_l1_agu_and_range(op.src1, 2 * nt, agus, l1_max_lines, pc, "PPU_STORE bias")
                max_l1_used = max(max_l1_used, bias_l1 + 2 * nt)
                reads |= {("L1", l) for l in rb}
            if ((q_csr >> 40) & 0x3) == 1:  # Per-Channel
                sc_l1 = (q_csr >> 16) & 0xFFFF
                zp_l1 = q_csr & 0xFFFF
                rsc = _check_l1_range(sc_l1, nt, l1_max_lines, pc, "PPU_STORE scale")
                rzp = _check_l1_range(zp_l1, nt, l1_max_lines, pc, "PPU_STORE zp")
                max_l1_used = max(max_l1_used, sc_l1 + nt, zp_l1 + nt)
                reads |= {("L1", l) for l in (rsc | rzp)}
            if res_add_en:
                rres = _check_l1_range(res_l1, out_span, l1_max_lines, pc, "PPU_STORE res")
                max_l1_used = max(max_l1_used, res_l1 + out_span)
                reads |= {("L1", l) for l in rres}
            pipe_q[PipeId.PPU].append(
                _PipeEventItem(m, PipeId.PPU, 0, 0, reads, {("L1", l) for l in w_out}, pc)
            )
            pc += 1
        elif m in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX", "VEC_FMA"):
            dst_ea = _resolve_onchip(op.dst, agus)
            s0_ea = _resolve_onchip(op.src0, agus)
            s1_ea = _resolve_onchip(op.src1, agus)
            vs = csrs[0x30]
            rows = (vs >> 32) & 0x7FFF
            vlen = (vs >> 16) & 0xFFFF
            rst = vs & 0xFFFF
            vdt = int(op.flags.get("dtype", 0))
            eb = _DTYPE_ELEM_BYTES.get(vdt, 1)
            rl = ceil_div(vlen * eb, L1_LINE_BYTES)
            eff_st = rst if rst > 0 else rl
            span = (rows - 1) * eff_st + rl if rows > 0 else 0
            reads = set()
            writes = set()
            if SCALAR_BASE <= dst_ea <= SCALAR_END:
                if dst_ea < SCALAR_BASE + 4:
                    raise CompilerError("E_CG_SREG_RO", "codegen", f"pc={pc}: {m} writes RO scalar {dst_ea:#x}")
            else:
                dst_ea, wl = _check_l1_agu_and_range(op.dst, span, agus, l1_max_lines, pc, f"{m} dst")
                max_l1_used = max(max_l1_used, dst_ea + span)
                writes |= {("L1", l) for l in wl}
                if m == "VEC_FMA":
                    # In-place DST = SRC0 * SRC1 + DST: DST MUST enter both reads and writes
                    reads |= {("L1", l) for l in wl}
            if not (SCALAR_BASE <= s0_ea <= SCALAR_END):
                s0_ea, r0 = _check_l1_agu_and_range(op.src0, span, agus, l1_max_lines, pc, f"{m} src0")
                max_l1_used = max(max_l1_used, s0_ea + span)
                reads |= {("L1", l) for l in r0}
            if op.flags.get("src1_scalar", 0):
                if not (SCALAR_BASE <= s1_ea <= SCALAR_END):
                    raise CompilerError("E_CG_SREG_RO", "codegen", f"pc={pc}: {m} src1_scalar {s1_ea:#x} OOB")
            elif not (SCALAR_BASE <= s1_ea <= SCALAR_END):
                s1_ea, r1 = _check_l1_agu_and_range(op.src1, span, agus, l1_max_lines, pc, f"{m} src1")
                max_l1_used = max(max_l1_used, s1_ea + span)
                reads |= {("L1", l) for l in r1}
            pipe_q[PipeId.VEC].append(_PipeEventItem(m, PipeId.VEC, 0, 0, reads, writes, pc))
            pc += 1
        elif m == "VEC_CAST":
            req_cap_mask |= CAP_IM2COL
            vs = csrs[0x30]
            if (vs >> 47) & 0x1:
                raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: VEC_CAST forbids row_bcast_en=1")
            rows = (vs >> 32) & 0x7FFF
            vlen = (vs >> 16) & 0xFFFF
            rst = vs & 0xFFFF
            dst_dt = int(op.flags.get("dst_dtype", 0))
            src_dt = op.src1 & 0xF
            b_src = _DTYPE_ELEM_BYTES[src_dt]
            b_dst = _DTYPE_ELEM_BYTES[dst_dt]
            s_src = ceil_div(vlen * b_src, L1_LINE_BYTES)
            s_dst = ceil_div(vlen * b_dst, L1_LINE_BYTES)
            dst_ea = _resolve_onchip(op.dst, agus)
            s0_ea = _resolve_onchip(op.src0, agus)
            dst_is_scalar = SCALAR_BASE <= dst_ea <= SCALAR_END
            src_is_scalar = SCALAR_BASE <= s0_ea <= SCALAR_END
            reads = set()
            writes = set()
            if dst_is_scalar:
                if dst_ea < SCALAR_BASE + 4:
                    raise CompilerError("E_CG_SREG_RO", "codegen", f"pc={pc}: VEC_CAST writes RO scalar {dst_ea:#x}")
                if dst_dt == int(DType.FP16):
                    # Scalar FP16 occupies low 16 bits [15:0] with high 16 bits zero-extended
                    sregs[dst_ea - SCALAR_BASE] &= 0xFFFF
            if not (dst_is_scalar and src_is_scalar):
                if rst != 0 and rst < max(s_src, s_dst):
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"pc={pc}: VEC_CAST row_stride_lines={rst} < max(S_src={s_src}, S_dst={s_dst})",
                    )
                eff_st_src = rst if rst > 0 else s_src
                eff_st_dst = rst if rst > 0 else s_dst
                src_span = (rows - 1) * eff_st_src + s_src if rows > 0 else 0
                dst_span = (rows - 1) * eff_st_dst + s_dst if rows > 0 else 0
                if not src_is_scalar:
                    s0_ea, r0 = _check_l1_agu_and_range(op.src0, src_span, agus, l1_max_lines, pc, "VEC_CAST src0")
                    max_l1_used = max(max_l1_used, s0_ea + src_span)
                    reads |= {("L1", l) for l in r0}
                if not dst_is_scalar:
                    dst_ea, wl = _check_l1_agu_and_range(op.dst, dst_span, agus, l1_max_lines, pc, "VEC_CAST dst")
                    max_l1_used = max(max_l1_used, dst_ea + dst_span)
                    writes |= {("L1", l) for l in wl}
                if (not src_is_scalar) and (not dst_is_scalar) and b_src != b_dst:
                    if s0_ea < dst_ea + dst_span and dst_ea < s0_ea + src_span:
                        raise CompilerError(
                            "E_CG_DATA_RACE",
                            "codegen",
                            f"pc={pc}: VEC_CAST unequal-width src [{s0_ea:#x},{s0_ea + src_span:#x}) overlaps dst [{dst_ea:#x},{dst_ea + dst_span:#x})",
                        )
            pipe_q[PipeId.VEC].append(_PipeEventItem(m, PipeId.VEC, 0, 0, reads, writes, pc))
            pc += 1
        elif m == "VEC_SFU":
            req_cap_mask |= CAP_IM2COL
            vs = csrs[0x30]
            if (vs >> 47) & 0x1:
                raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: VEC_SFU forbids row_bcast_en=1")
            rows = (vs >> 32) & 0x7FFF
            vlen = (vs >> 16) & 0xFFFF
            rst = vs & 0xFFFF
            bank_id = (op.src1 & 0xF) - 8
            rl = ceil_div(vlen, L1_LINE_BYTES)
            eff_st = rst if rst > 0 else rl
            span = (rows - 1) * eff_st + rl if rows > 0 else 0
            dst_ea = _resolve_onchip(op.dst, agus)
            s0_ea = _resolve_onchip(op.src0, agus)
            reads = {("LUT_BANK", bank_id)}
            writes = set()
            if SCALAR_BASE <= dst_ea <= SCALAR_END:
                if dst_ea < SCALAR_BASE + 4:
                    raise CompilerError("E_CG_SREG_RO", "codegen", f"pc={pc}: VEC_SFU writes RO scalar {dst_ea:#x}")
            else:
                dst_ea, wl = _check_l1_agu_and_range(op.dst, span, agus, l1_max_lines, pc, "VEC_SFU dst")
                max_l1_used = max(max_l1_used, dst_ea + span)
                writes |= {("L1", l) for l in wl}
            if not (SCALAR_BASE <= s0_ea <= SCALAR_END):
                s0_ea, r0 = _check_l1_agu_and_range(op.src0, span, agus, l1_max_lines, pc, "VEC_SFU src0")
                max_l1_used = max(max_l1_used, s0_ea + span)
                reads |= {("L1", l) for l in r0}
            pipe_q[PipeId.VEC].append(_PipeEventItem(m, PipeId.VEC, 0, 0, reads, writes, pc))
            pc += 1
        else:
            pc += 1

    # ── Phase 3: 5-Pipe Discrete-Event Simulation + Vector-Clock RAW/WAR/WAW Race Detection ──
    evt = [0] * 16
    max_in_flight = {i: 0 for i in range(16)}
    token_vc_q: List[Deque[List[int]]] = [deque() for _ in range(16)]
    budget = EventSlotBudget(max_tokens=15)
    vc: List[List[int]] = [[0] * 5 for _ in range(5)]
    last_wr: Dict[Tuple[str, int], Tuple[int, List[int], int]] = {}          # res -> (pipe, vc, pc)
    last_rds: Dict[Tuple[str, int], Dict[int, Tuple[List[int], int]]] = {}  # res -> {pipe: (vc, pc)}

    while any(pipe_q[p] for p in range(5)):
        progressed = False
        for p in range(5):
            if not pipe_q[p]:
                continue
            head = pipe_q[p][0]
            if head.mnemonic == "WAIT_EVENT":
                mask = head.dst
                if all(evt[s] > 0 for s in range(16) if (mask >> s) & 1):
                    for s in range(16):
                        if (mask >> s) & 1:
                            tok_vc = token_vc_q[s][0]
                            for q_idx in range(5):
                                if tok_vc[q_idx] > vc[p][q_idx]:
                                    vc[p][q_idx] = tok_vc[q_idx]
                            if head.consume:
                                token_vc_q[s].popleft()
                                evt[s] -= 1
                    try:
                        budget.record_wait(mask, consume=bool(head.consume))
                    except ValueError as exc:
                        raise CompilerError("E_CG_EVT_DEADLOCK", "codegen", str(exc)) from exc
                    pipe_q[p].popleft()
                    progressed = True
            elif head.mnemonic == "SET_EVENT":
                vc[p][p] += 1
                mask = head.dst
                for s in range(16):
                    if (mask >> s) & 1:
                        evt[s] += 1
                        if evt[s] > max_in_flight[s]:
                            max_in_flight[s] = evt[s]
                        if evt[s] > 15:
                            raise CompilerError(
                                "E_CG_EVT_OVF", "codegen", f"pc={head.pc}: Event slot {s} overflow (>15)"
                            )
                        token_vc_q[s].append(list(vc[p]))
                try:
                    budget.record_set(mask)
                except ValueError as exc:
                    raise CompilerError("E_CG_EVT_OVF", "codegen", str(exc)) from exc
                pipe_q[p].popleft()
                progressed = True
            else:
                vc[p][p] += 1
                # Check RAW: every read must happen-after any cross-pipe writer;
                # LUT_BANK reads additionally require prior TMA_LOAD_2D initialization.
                for res in head.reads:
                    if res[0] == "LUT_BANK" and res not in last_wr:
                        raise CompilerError(
                            "E_CG_DATA_RACE",
                            "codegen",
                            f"Uninitialized LUT_BANK read on {res} at pipe {p}@pc={head.pc}",
                        )
                    if res in last_wr:
                        wp, wvc, wpc = last_wr[res]
                        if wp != p and wvc[wp] > vc[p][wp]:
                            raise CompilerError(
                                "E_CG_DATA_RACE",
                                "codegen",
                                f"RAW race on {res}: pipe {wp}@pc={wpc} -> pipe {p}@pc={head.pc}",
                            )
                # Check WAW & WAR: every write must happen-after any cross-pipe writer or reader
                for res in head.writes:
                    if res in last_wr:
                        wp, wvc, wpc = last_wr[res]
                        if wp != p and wvc[wp] > vc[p][wp]:
                            raise CompilerError(
                                "E_CG_DATA_RACE",
                                "codegen",
                                f"WAW race on {res}: pipe {wp}@pc={wpc} -> pipe {p}@pc={head.pc}",
                            )
                    if res in last_rds:
                        for rp, (rvc, rpc) in last_rds[res].items():
                            if rp != p and rvc[rp] > vc[p][rp]:
                                raise CompilerError(
                                    "E_CG_DATA_RACE",
                                    "codegen",
                                    f"WAR race on {res}: pipe {rp}@pc={rpc} -> pipe {p}@pc={head.pc}",
                                )
                # Update last_rds / last_wr
                vc_snap = list(vc[p])
                for res in head.reads:
                    last_rds.setdefault(res, {})[p] = (vc_snap, head.pc)
                for res in head.writes:
                    last_wr[res] = (p, vc_snap, head.pc)
                    last_rds.pop(res, None)
                pipe_q[p].popleft()
                progressed = True

        if not progressed:
            blocked = {p: (pipe_q[p][0].mnemonic, hex(pipe_q[p][0].dst)) for p in range(5) if pipe_q[p]}
            raise CompilerError(
                "E_CG_EVT_DEADLOCK", "codegen", f"5-pipe deadlock: blocked={blocked}, evt={evt}"
            )

    # ── Phase 4: Final Event Conservation ──
    try:
        budget.verify_balanced()
    except ValueError as exc:
        raise CompilerError("E_CG_EVT_UNBALANCED", "codegen", str(exc)) from exc
    if any(v != 0 for v in evt):
        raise CompilerError("E_CG_EVT_UNBALANCED", "codegen", f"Non-zero events at HALT: {evt}")

    return GateReport(
        passed=True,
        total_insns=len(ops),
        max_in_flight_events=max_in_flight,
        final_events={i: evt[i] for i in range(16)},
        max_l1_line_used=max_l1_used,
        max_loop_depth=max_loop_depth,
        ext_io_min_bytes=(ext_io_max[4], ext_io_max[5], ext_io_max[7]),
        req_cap_mask=req_cap_mask,
    )
