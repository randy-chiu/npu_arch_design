"""3.2c Cross-Tile/Layer Event Scheduler (P0-3) & 5-Pipe Abstract-State-Machine Static Gate."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Set, Tuple

from sw.compiler.ir.machine_ir import EventSlotBudget
from sw.compiler.ir.npu_isa_v1 import ONCHIP_ADDR_MAP, PipeId
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.kernels.base import KernelOp, ceil_div, halt_op, set_event, wait_event

# Orthogonal cross-tile / cross-layer event slots (P0-3: slots 0..5 & 13 intra-tile; 6..12 inter-tile/layer)
EVT_ST2PPU = 6        # WAR: TMA_ST -> PPU/VEC on L1_out reuse
EVT_MXU2LD_TILE = 7   # WAR: MXU/VEC -> TMA_LD on L1_a/b reuse
EVT_PPU2LD_AUX = 8    # WAR: PPU -> TMA_LD on L1_bias/res/scale/zp reuse
EVT_PPU2MXU_ACC0 = 9  # WAR: PPU -> MXU on ACC_BANK0 reuse
EVT_PPU2MXU_ACC1 = 10 # WAR: PPU -> MXU on ACC_BANK1 reuse
EVT_ST2LD_DDR = 11    # RAW: TMA_ST -> TMA_LD across layers via EXT_BASE_1
EVT_CASC_TO_MXU = 12  # RAW: PPU/VEC -> MXU across L1-cascaded layers
EVT_CASC_TO_VEC = 14  # RAW: PPU/VEC -> VEC across L1-cascaded layers (prevents VEC stealing MXU cascade token)

L1_LINE_BYTES = COMMON_PARAMS["L1_LINE_BYTES"]
AGU_ALIAS_BASE = ONCHIP_ADDR_MAP["AGU_ALIAS_BASE"]
AGU_ALIAS_END = ONCHIP_ADDR_MAP["AGU_ALIAS_END"]
ACC_BANK0_BASE = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
ACC_BANK0_END = ONCHIP_ADDR_MAP["ACC_BANK0_END"]
ACC_BANK1_BASE = ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]
ACC_BANK1_END = ONCHIP_ADDR_MAP["ACC_BANK1_END"]
SCALAR_BASE = ONCHIP_ADDR_MAP["SCALAR_BASE"]
SCALAR_END = ONCHIP_ADDR_MAP["SCALAR_END"]


@dataclass(frozen=True)
class GateReport:
    passed: bool
    total_insns: int
    max_in_flight_events: Dict[int, int]
    final_events: Dict[int, int]
    max_l1_line_used: int
    max_loop_depth: int


def _slice_lines(sl: L1Slice) -> Set[int]:
    lines: Set[int] = set()
    for lo, hi in sl.ranges():
        lines.update(range(lo, hi))
    return lines


def _tile_l1_sets(spec: TileSpec) -> Tuple[Set[int], Set[int], Set[int]]:
    """Return (ab_lines, aux_lines, out_lines) for a TileSpec."""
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


def _find_op_idx(ops: List[KernelOp], mnemonics: Tuple[str, ...], first: bool = True) -> int:
    indices = [i for i, op in enumerate(ops) if op.mnemonic in mnemonics]
    if not indices:
        return -1
    return indices[0] if first else indices[-1]


def _find_first_aux_load_idx(ops: List[KernelOp], aux_lines: Set[int]) -> int:
    for i, op in enumerate(ops):
        if op.mnemonic == "TMA_LOAD_2D" and op.dst in aux_lines:
            return i
    return -1


def _find_first_ab_load_idx(ops: List[KernelOp], ab_lines: Set[int]) -> int:
    for i, op in enumerate(ops):
        if op.mnemonic == "TMA_LOAD_2D" and (op.dst in ab_lines or AGU_ALIAS_BASE <= op.dst <= AGU_ALIAS_END):
            return i
    return -1


def schedule_tiles(
    tile_op_lists: List[List[KernelOp]],
    tiles: List[TileSpec],
    *,
    append_halt: bool = True,
) -> List[KernelOp]:
    """Splice per-tile KernelOp lists with exact 1:1 paired cross-tile WAR & cross-layer RAW sync (P0-3)."""
    if len(tile_op_lists) != len(tiles):
        raise CompilerError("E_CG_EVT_UNBALANCED", "codegen", "tile_op_lists length mismatches tiles")
    if not tiles:
        return [halt_op()] if append_halt else []

    # Per-tile mutable insertion maps: tile_idx -> {op_idx: ([before_ops], [after_ops])}
    before_ins: List[Dict[int, List[KernelOp]]] = [{} for _ in tiles]
    after_ins: List[Dict[int, List[KernelOp]]] = [{} for _ in tiles]

    def _add_before(t_idx: int, op_idx: int, op: KernelOp) -> None:
        before_ins[t_idx].setdefault(op_idx, []).append(op)

    def _add_after(t_idx: int, op_idx: int, op: KernelOp) -> None:
        after_ins[t_idx].setdefault(op_idx, []).append(op)

    # Track last producer/reader tile per resource category
    last_st_tile: Optional[Tuple[int, Set[int]]] = None          # (t, out_lines read by TMA_ST)
    last_ab_reader: Optional[Tuple[int, int, Set[int]]] = None   # (t, pipe_id, ab_lines read by MXU/VEC)
    last_aux_reader: Optional[Tuple[int, int, Set[int]]] = None  # (t, pipe_id, aux_lines read by PPU/VEC)
    last_acc_ppu: Dict[int, int] = {}                            # acc_bank_id -> last tile_idx whose PPU read it
    ddr_writers: Dict[str, List[int]] = {}                       # tensor_name -> list of tile indices writing EXT_BASE_1
    casc_writer: Dict[str, Tuple[int, int]] = {}                 # tensor_name -> (tile_idx, writer_pipe)

    for t, (ops, spec) in enumerate(zip(tile_op_lists, tiles)):
        ab_lines, aux_lines, out_lines = _tile_l1_sets(spec)
        is_gemm = spec.op_kind == "gemm_int8"
        ex = spec.extra or {}
        out_to_ddr = bool(ex.get("out_to_ddr", True))
        a_in_l1 = bool(ex.get("a_in_l1", False))
        out_tensor = ex.get("out_tensor", "")
        in_tensors = list(ex.get("in_tensors", []))

        # ── RAW-1: Cross-layer DDR Arena (EXT_BASE_1) RAW (e_st2ld_ddr = 11) ──
        # TMA_ST is strictly in-order FIFO: signaling after the LAST writer tile (writers[-1])
        # guarantees all earlier writer tiles have retired (BRESP) with max_in_flight == 1 (never > 15).
        first_ld_idx = _find_op_idx(ops, ("TMA_LOAD_2D",), first=True)
        for in_t in in_tensors:
            if in_t in ddr_writers and first_ld_idx >= 0:
                writers = ddr_writers.pop(in_t)
                last_wt = writers[-1]
                st_idx = _find_op_idx(tile_op_lists[last_wt], ("TMA_STORE_2D",), first=False)
                if st_idx >= 0:
                    _add_after(last_wt, st_idx, set_event(PipeId.TMA_ST, 1 << EVT_ST2LD_DDR, f"DDR RAW {in_t}"))
                    _add_before(t, first_ld_idx, wait_event(PipeId.TMA_LD, 1 << EVT_ST2LD_DDR, consume=1, comment=f"Wait DDR {in_t}"))

        # ── RAW-2: Cross-layer L1 Cascading RAW (dedicated slot per consumer pipe: MXU=12, VEC=14) ──
        if a_in_l1 and in_tensors and in_tensors[0] in casc_writer:
            wt, wpipe = casc_writer.pop(in_tensors[0])
            prod_mnem = ("PPU_STORE",) if wpipe == PipeId.PPU else ("VEC_ADD", "VEC_MAX")
            cons_mnem = ("MXU_GEMM",) if is_gemm else ("VEC_ADD", "VEC_MAX")
            cons_pipe = PipeId.MXU if is_gemm else PipeId.VEC
            casc_evt = EVT_CASC_TO_MXU if cons_pipe == PipeId.MXU else EVT_CASC_TO_VEC
            p_idx = _find_op_idx(tile_op_lists[wt], prod_mnem, first=False)
            c_idx = _find_op_idx(ops, cons_mnem, first=True)
            if p_idx >= 0 and c_idx >= 0:
                _add_after(wt, p_idx, set_event(wpipe, 1 << casc_evt, f"L1 Casc RAW {in_tensors[0]}"))
                _add_before(t, c_idx, wait_event(cons_pipe, 1 << casc_evt, consume=1, comment=f"Wait L1 Casc {in_tensors[0]}"))

        # ── WAR-1: TMA_ST -> PPU/VEC on L1_out reuse (e_st2ppu = 6) ──
        if last_st_tile is not None:
            prev_t, prev_out = last_st_tile
            if prev_out & out_lines:
                st_idx = _find_op_idx(tile_op_lists[prev_t], ("TMA_STORE_2D",), first=False)
                wr_mnem = ("PPU_STORE",) if is_gemm else ("VEC_ADD", "VEC_MAX")
                wr_pipe = PipeId.PPU if is_gemm else PipeId.VEC
                wr_idx = _find_op_idx(ops, wr_mnem, first=True)
                if st_idx >= 0 and wr_idx >= 0:
                    _add_after(prev_t, st_idx, set_event(PipeId.TMA_ST, 1 << EVT_ST2PPU, "WAR L1_out"))
                    _add_before(t, wr_idx, wait_event(wr_pipe, 1 << EVT_ST2PPU, consume=1, comment="Wait WAR L1_out"))
            # Also if Tile t TMA_LD loads into prev_out lines (e.g., after BG swap), protect TMA_ST -> TMA_LD
            ld_ab_idx = _find_first_ab_load_idx(ops, ab_lines)
            if (prev_out & (ab_lines | aux_lines)) and ld_ab_idx >= 0:
                st_idx = _find_op_idx(tile_op_lists[prev_t], ("TMA_STORE_2D",), first=False)
                if st_idx >= 0:
                    _add_after(prev_t, st_idx, set_event(PipeId.TMA_ST, 1 << EVT_ST2LD_DDR, "WAR ST->LD"))
                    _add_before(t, ld_ab_idx, wait_event(PipeId.TMA_LD, 1 << EVT_ST2LD_DDR, consume=1, comment="Wait WAR ST->LD"))

        # ── WAR-2: MXU/VEC -> TMA_LD on L1_a / L1_b reuse (e_mxu2ld_tile = 7) ──
        if last_ab_reader is not None:
            prev_t, prev_pipe, prev_ab = last_ab_reader
            ld_ab_idx = _find_first_ab_load_idx(ops, ab_lines)
            if (prev_ab & ab_lines) and ld_ab_idx >= 0:
                rd_mnem = ("MXU_GEMM",) if prev_pipe == PipeId.MXU else ("VEC_ADD", "VEC_MAX")
                rd_idx = _find_op_idx(tile_op_lists[prev_t], rd_mnem, first=False)
                if rd_idx >= 0:
                    _add_after(prev_t, rd_idx, set_event(prev_pipe, 1 << EVT_MXU2LD_TILE, "WAR L1_a/b"))
                    _add_before(t, ld_ab_idx, wait_event(PipeId.TMA_LD, 1 << EVT_MXU2LD_TILE, consume=1, comment="Wait WAR L1_a/b"))

        # ── WAR-3: PPU/VEC -> TMA_LD on L1_bias/res/scale/zp reuse (e_ppu2ld_aux = 8) ──
        if last_aux_reader is not None:
            prev_t, prev_pipe, prev_aux = last_aux_reader
            ld_aux_idx = _find_first_aux_load_idx(ops, aux_lines)
            if (prev_aux & aux_lines) and ld_aux_idx >= 0:
                rd_mnem = ("PPU_STORE",) if prev_pipe == PipeId.PPU else ("VEC_ADD", "VEC_MAX")
                rd_idx = _find_op_idx(tile_op_lists[prev_t], rd_mnem, first=False)
                if rd_idx >= 0:
                    _add_after(prev_t, rd_idx, set_event(prev_pipe, 1 << EVT_PPU2LD_AUX, "WAR L1_aux"))
                    _add_before(t, ld_aux_idx, wait_event(PipeId.TMA_LD, 1 << EVT_PPU2LD_AUX, consume=1, comment="Wait WAR L1_aux"))

        # ── WAR-4: PPU -> MXU per ACC_BANK0/1 reuse (e_ppu2mxu_acc0 = 9 / acc1 = 10) ──
        if is_gemm:
            b = spec.acc_bank_id
            if b in last_acc_ppu:
                prev_t = last_acc_ppu[b]
                ppu_idx = _find_op_idx(tile_op_lists[prev_t], ("PPU_STORE",), first=False)
                mxu_idx = _find_op_idx(ops, ("MXU_GEMM",), first=True)
                evt_acc = EVT_PPU2MXU_ACC0 if b == 0 else EVT_PPU2MXU_ACC1
                if ppu_idx >= 0 and mxu_idx >= 0:
                    _add_after(prev_t, ppu_idx, set_event(PipeId.PPU, 1 << evt_acc, f"WAR ACC{b}"))
                    _add_before(t, mxu_idx, wait_event(PipeId.MXU, 1 << evt_acc, consume=1, comment=f"Wait WAR ACC{b}"))
            last_acc_ppu[b] = t

        # Update tracking tables for subsequent tiles
        if out_to_ddr:
            last_st_tile = (t, out_lines)
            if out_tensor and spec.ext_base_ids.get("out") == 1:
                ddr_writers.setdefault(out_tensor, []).append(t)
        else:
            if out_tensor:
                casc_writer[out_tensor] = (t, PipeId.PPU if is_gemm else PipeId.VEC)

        if ab_lines:
            last_ab_reader = (t, PipeId.MXU if is_gemm else PipeId.VEC, ab_lines)
        if aux_lines:
            last_aux_reader = (t, PipeId.PPU if is_gemm else PipeId.VEC, aux_lines)

    # Materialize combined instruction list (note: insertions are strictly outside loops, so end_pc_off stays exact)
    combined: List[KernelOp] = []
    for t, ops in enumerate(tile_op_lists):
        bmap = before_ins[t]
        amap = after_ins[t]
        for idx, op in enumerate(ops):
            if idx in bmap:
                combined.extend(bmap[idx])
            combined.append(op)
            if idx in amap:
                combined.extend(amap[idx])

    if append_halt:
        combined.append(halt_op(notify_host=1, completion_code=0, comment="Subgraph HALT"))
    return combined


# ── 5-Pipe Abstract State Machine + Vector-Clock Happens-Before Static Verification Gate ──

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


def _check_l1_range(base: int, count: int, l1_max_lines: int, pc: int, what: str) -> Set[int]:
    if base < 0 or count <= 0 or base + count > l1_max_lines:
        raise CompilerError(
            "E_CG_L1_OOB",
            "codegen",
            f"pc={pc}: {what} L1 range [{base:#x}, {base + count:#x}) exceeds L1 capacity {l1_max_lines:#x}",
        )
    return set(range(base, base + count))


def _check_acc_addr(addr: int, m_tiles: int, n_tiles: int, pc: int) -> int:
    need = m_tiles * n_tiles * 32
    if ACC_BANK0_BASE <= addr <= ACC_BANK0_END and addr + need - 1 <= ACC_BANK0_END:
        return 0
    if ACC_BANK1_BASE <= addr <= ACC_BANK1_END and addr + need - 1 <= ACC_BANK1_END:
        return 1
    raise CompilerError(
        "E_CG_ACC_OOB", "codegen", f"pc={pc}: ACC range [{addr:#x}, {addr + need:#x}) out of ACC_BANK0/1 bounds"
    )


def verify_static_gates(
    ops: List[KernelOp],
    isa: IsaSpec,
    sku_name: str = "GEN1_4T",
    iter1_p1_only: bool = True,
) -> GateReport:
    """Exhaustive static gate: opcode/CSR/rsvd, HW loops, @AGU L1/ACC/SREG OOB,
    5-pipe FIFO deadlock/overflow/balance, and Vector-Clock RAW/WAR/WAW race detection."""
    if not ops:
        raise CompilerError("E_CG_MISSING_HALT", "codegen", "Program is empty (missing HALT)")
    if ops[-1].mnemonic != "HALT":
        raise CompilerError("E_CG_MISSING_HALT", "codegen", f"Program must end with HALT, got {ops[-1].mnemonic!r}")

    sku = isa.get_sku(sku_name)
    l1_max_lines = (int(sku["l1_kb"]) * 1024) // L1_LINE_BYTES

    # ── Phase 1: Structural, Opcode, CSR, rsvd(0), and HW Loop Verification ──
    loop_stack: List[Tuple[int, int]] = []
    active_lvls: Set[int] = set()
    max_loop_depth = 0
    loop_begin_to_end: Dict[int, int] = {}

    for pc, op in enumerate(ops):
        desc = isa.get_insn(op.mnemonic)
        if iter1_p1_only and not isa.is_iter1_p1_allowed(op.mnemonic):
            raise CompilerError(
                "E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: {op.mnemonic!r} disallowed in Iter-1 19-insn P1 set"
            )
        if op.mnemonic == "CFG_SETI":
            cid = op.csr_id if op.csr_id is not None else int(op.flags.get("csr_id", -1))
            isa.validate_csr_iter1_payload(cid, op.imm48)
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
            if iter1_p1_only:
                if op.mnemonic == "PPU_STORE" and int(op.flags.get("out_dtype", 0)) != 0:
                    raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: Iter-1 PPU_STORE requires INT8")
                if op.mnemonic == "TMA_LOAD_2D" and int(op.flags.get("bcast_en", 0)) != 0:
                    raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: Iter-1 disallows bcast_en=1")
                if op.mnemonic == "MOVI":
                    if not (SCALAR_BASE + 4 <= op.dst <= SCALAR_END):
                        raise CompilerError("E_CG_SREG_RO", "codegen", f"pc={pc}: MOVI target {op.dst:#x} is RO or OOB")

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

    # ── Phase 2: Dynamic Loop + @AGU Expansion & L1/ACC/SREG OOB + Resource Extraction ──
    csrs: Dict[int, int] = {i: 0 for i in range(64)}
    for cid in range(0x0C, 0x10):
        csrs[cid] = 0x0000_007F_FF80  # Doorbell reset defaults (#30 P0-5)
    agus = [_SimAgu() for _ in range(COMMON_PARAMS["AGU_SLOTS"])]
    pipe_q: List[Deque[_PipeEventItem]] = [deque() for _ in range(5)]

    # Loop runtime state per level
    loop_start_pc = [0] * 4
    loop_rem = [0] * 4
    loop_init = [0] * 4
    max_l1_used = 0
    pc = 0
    dyn_steps = 0
    max_dyn_steps = 200_000

    while pc < len(ops):
        dyn_steps += 1
        if dyn_steps > max_dyn_steps:
            raise CompilerError("E_CG_LOOP_ERR", "codegen", "Static simulation exceeded max_dyn_steps (infinite loop?)")
        op = ops[pc]
        m = op.mnemonic

        if m == "NOP" or m == "MOVI":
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
            dst_l1 = _resolve_onchip(op.dst, agus)
            rows = (csrs[0x19] >> 32) & 0xFFFF
            row_bytes = (csrs[0x19] >> 16) & 0xFFFF
            l1_stride = csrs[0x18] & 0xFFFF
            eff_stride = l1_stride if l1_stride > 0 else ceil_div(row_bytes, L1_LINE_BYTES)
            row_lines = ceil_div(row_bytes, L1_LINE_BYTES)
            span = (rows - 1) * eff_stride + row_lines if rows > 0 else 0
            w_lines = _check_l1_range(dst_l1, span, l1_max_lines, pc, "TMA_LOAD_2D dst")
            max_l1_used = max(max_l1_used, dst_l1 + span)
            pipe_q[PipeId.TMA_LD].append(
                _PipeEventItem(m, PipeId.TMA_LD, 0, 0, set(), {("L1", l) for l in w_lines}, pc)
            )
            pc += 1
        elif m == "TMA_STORE_2D":
            src_l1 = _resolve_onchip(op.src1, agus)
            rows = (csrs[0x21] >> 32) & 0xFFFF
            row_bytes = (csrs[0x21] >> 16) & 0xFFFF
            l1_stride = csrs[0x20] & 0xFFFF
            eff_stride = l1_stride if l1_stride > 0 else ceil_div(row_bytes, L1_LINE_BYTES)
            row_lines = ceil_div(row_bytes, L1_LINE_BYTES)
            span = (rows - 1) * eff_stride + row_lines if rows > 0 else 0
            r_lines = _check_l1_range(src_l1, span, l1_max_lines, pc, "TMA_STORE_2D src")
            max_l1_used = max(max_l1_used, src_l1 + span)
            pipe_q[PipeId.TMA_ST].append(
                _PipeEventItem(m, PipeId.TMA_ST, 0, 0, {("L1", l) for l in r_lines}, set(), pc)
            )
            pc += 1
        elif m == "TMA_COPY_L1":
            dst_l1 = _resolve_onchip(op.dst, agus)
            src_l1 = _resolve_onchip(op.src0, agus)
            if op.flags.get("mode_2d", 0) == 0:
                cnt = op.src1
                r_lines = _check_l1_range(src_l1, cnt, l1_max_lines, pc, "TMA_COPY_L1 src")
                w_lines = _check_l1_range(dst_l1, cnt, l1_max_lines, pc, "TMA_COPY_L1 dst")
                max_l1_used = max(max_l1_used, src_l1 + cnt, dst_l1 + cnt)
            else:
                rows = (csrs[0x21] >> 32) & 0xFFFF
                row_bytes = (csrs[0x21] >> 16) & 0xFFFF
                dst_st = csrs[0x20] & 0xFFFF
                src_st = op.src1
                rl = ceil_div(row_bytes, L1_LINE_BYTES)
                s_span = (rows - 1) * (src_st or rl) + rl if rows > 0 else 0
                d_span = (rows - 1) * (dst_st or rl) + rl if rows > 0 else 0
                r_lines = _check_l1_range(src_l1, s_span, l1_max_lines, pc, "TMA_COPY_L1 2d src")
                w_lines = _check_l1_range(dst_l1, d_span, l1_max_lines, pc, "TMA_COPY_L1 2d dst")
                max_l1_used = max(max_l1_used, src_l1 + s_span, dst_l1 + d_span)
            pipe_q[PipeId.TMA_ST].append(
                _PipeEventItem(
                    m, PipeId.TMA_ST, 0, 0, {("L1", l) for l in r_lines}, {("L1", l) for l in w_lines}, pc
                )
            )
            pc += 1
        elif m == "MXU_GEMM":
            acc_ea = _resolve_onchip(op.dst, agus)
            a_ea = _resolve_onchip(op.src0, agus)
            b_ea = _resolve_onchip(op.src1, agus)
            mxu_s = csrs[0x28]
            mt = (mxu_s >> 28) & 0x3FFF
            nt = (mxu_s >> 14) & 0x3FFF
            kt = mxu_s & 0x3FFF
            bank_id = _check_acc_addr(acc_ea, mt, nt, pc)
            a_span = mt * 16 * ceil_div(kt * 8, L1_LINE_BYTES)
            b_span = kt * nt * 4
            ra = _check_l1_range(a_ea, a_span, l1_max_lines, pc, "MXU_GEMM A")
            rb = _check_l1_range(b_ea, b_span, l1_max_lines, pc, "MXU_GEMM B")
            max_l1_used = max(max_l1_used, a_ea + a_span, b_ea + b_span)
            reads = {("L1", l) for l in (ra | rb)}
            if op.flags.get("acc_en", 0):
                reads.add(("ACC", bank_id))
            writes = {("ACC", bank_id)}
            pipe_q[PipeId.MXU].append(_PipeEventItem(m, PipeId.MXU, 0, 0, reads, writes, pc))
            pc += 1
        elif m == "PPU_STORE":
            dst_l1 = _resolve_onchip(op.dst, agus)
            acc_ea = _resolve_onchip(op.src0, agus)
            bias_l1 = _resolve_onchip(op.src1, agus)
            mxu_s = csrs[0x28]
            mt = (mxu_s >> 28) & 0x3FFF
            nt = (mxu_s >> 14) & 0x3FFF
            bank_id = _check_acc_addr(acc_ea, mt, nt, pc)
            ppu_attr = csrs[0x29]
            res_l1 = (ppu_attr >> 32) & 0xFFFF
            dst_stride = (ppu_attr >> 16) & 0xFFFF
            postop_id = (ppu_attr >> 2) & 0x3
            quant_id = ppu_attr & 0x3
            eff_st = dst_stride if dst_stride > 0 else ceil_div(nt * 16, L1_LINE_BYTES)
            out_span = mt * 16 * eff_st
            w_out = _check_l1_range(dst_l1, out_span, l1_max_lines, pc, "PPU_STORE dst")
            max_l1_used = max(max_l1_used, dst_l1 + out_span)
            reads: Set[Tuple[str, int]] = {("ACC", bank_id)}
            if op.flags.get("bias_en", 0):
                rb = _check_l1_range(bias_l1, 2 * nt, l1_max_lines, pc, "PPU_STORE bias")
                max_l1_used = max(max_l1_used, bias_l1 + 2 * nt)
                reads |= {("L1", l) for l in rb}
            q_csr = csrs[0x08 + quant_id]
            if ((q_csr >> 40) & 0x3) == 1:  # Per-Channel
                sc_l1 = (q_csr >> 16) & 0xFFFF
                zp_l1 = q_csr & 0xFFFF
                rsc = _check_l1_range(sc_l1, nt, l1_max_lines, pc, "PPU_STORE scale")
                rzp = _check_l1_range(zp_l1, nt, l1_max_lines, pc, "PPU_STORE zp")
                max_l1_used = max(max_l1_used, sc_l1 + nt, zp_l1 + nt)
                reads |= {("L1", l) for l in (rsc | rzp)}
            p_csr = csrs[0x0C + postop_id]
            if (p_csr >> 37) & 1:  # res_add_en
                rres = _check_l1_range(res_l1, out_span, l1_max_lines, pc, "PPU_STORE res")
                max_l1_used = max(max_l1_used, res_l1 + out_span)
                reads |= {("L1", l) for l in rres}
            pipe_q[PipeId.PPU].append(
                _PipeEventItem(m, PipeId.PPU, 0, 0, reads, {("L1", l) for l in w_out}, pc)
            )
            pc += 1
        elif m in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX"):
            dst_ea = _resolve_onchip(op.dst, agus)
            s0_ea = _resolve_onchip(op.src0, agus)
            s1_ea = _resolve_onchip(op.src1, agus)
            vs = csrs[0x30]
            rows = (vs >> 32) & 0x7FFF
            vlen = (vs >> 16) & 0xFFFF
            rst = vs & 0xFFFF
            eb = 4 if int(op.flags.get("dtype", 0)) == 3 else 1
            rl = ceil_div(vlen * eb, L1_LINE_BYTES)
            eff_st = rst if rst > 0 else rl
            span = (rows - 1) * eff_st + rl if rows > 0 else 0
            reads = set()
            writes = set()
            if SCALAR_BASE <= dst_ea <= SCALAR_END:
                if dst_ea < SCALAR_BASE + 4:
                    raise CompilerError("E_CG_SREG_RO", "codegen", f"pc={pc}: {m} writes RO scalar {dst_ea:#x}")
            else:
                wl = _check_l1_range(dst_ea, span, l1_max_lines, pc, f"{m} dst")
                max_l1_used = max(max_l1_used, dst_ea + span)
                writes |= {("L1", l) for l in wl}
            if not (SCALAR_BASE <= s0_ea <= SCALAR_END):
                r0 = _check_l1_range(s0_ea, span, l1_max_lines, pc, f"{m} src0")
                max_l1_used = max(max_l1_used, s0_ea + span)
                reads |= {("L1", l) for l in r0}
            if op.flags.get("src1_scalar", 0):
                if not (SCALAR_BASE <= s1_ea <= SCALAR_END):
                    raise CompilerError("E_CG_SREG_RO", "codegen", f"pc={pc}: {m} src1_scalar {s1_ea:#x} OOB")
            elif not (SCALAR_BASE <= s1_ea <= SCALAR_END):
                r1 = _check_l1_range(s1_ea, span, l1_max_lines, pc, f"{m} src1")
                max_l1_used = max(max_l1_used, s1_ea + span)
                reads |= {("L1", l) for l in r1}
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
                # Check RAW: every read must happen-after any cross-pipe writer
                for res in head.reads:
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
    )
