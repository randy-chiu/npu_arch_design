"""L1 16-Bank / 4-Bank-Group Address Mapping & Piecewise-Constant Contention Arbiter.

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §1.3, §5.1, §5.3, §5.4
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Aligned with @sw-compiler (#12), @chip-rtl (#14), PM ruling (#15), and Red-Team P2-3 (#23):
- block_bg mapping: BG = line_addr[L1_ADDR_W-1 : L1_ADDR_W-2], bank_in_bg = line_addr[1:0],
  bank_id = (BG << 2) | bank_in_bg.
- Per-Bank Round-Robin (default) or Fixed-Priority arbitration.
- Pipes with rem_work <= 1e-9 (waiting purely on AXI BRESP) are excluded from L1 contention.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Tuple

from sw.compiler.ir.npu_isa_v1 import ONCHIP_ADDR_MAP

from .sku_config import CaL1OobError, MicroarchTimingProfile, SkuHardwareConfig

_ACC_BANK0_BASE = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]  # 0xC000
_ACC_BANK1_BASE = ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]  # 0xC800
_LUT_SRAM_BASE = ONCHIP_ADDR_MAP["LUT_SRAM_BASE"]    # 0xE000


class ActiveCmdView(Protocol):
    rem_work: float
    bank_rate: Optional[Tuple[float, ...]]


@dataclass(frozen=True)
class L1AccessProfile:
    read_lines: int
    write_lines: int
    bank_hits: Tuple[int, ...]   # len == sku.l1_num_banks (16)
    bank_rate: Tuple[float, ...] # average requests/nominal-cycle per bank

    @classmethod
    def empty(cls, num_banks: int = 16) -> "L1AccessProfile":
        zeros_i = (0,) * num_banks
        zeros_f = (0.0,) * num_banks
        return cls(read_lines=0, write_lines=0, bank_hits=zeros_i, bank_rate=zeros_f)


def bank_of(line_addr: int, sku: SkuHardwareConfig, map_mode: str = "block_bg") -> int:
    """Map 16-bit L1 line address to physical bank_id in [0, sku.l1_num_banks)."""
    if map_mode == "block_bg":
        bg_shift = sku.l1_addr_width - 2
        bg = (line_addr >> bg_shift) & (sku.l1_bank_groups - 1)
        bank_in_bg = line_addr & (sku.banks_per_group - 1)
        return (bg << 2) | bank_in_bg
    # low_interleave fallback
    return line_addr & (sku.l1_num_banks - 1)


def validate_l1_range(
    pc: int,
    base_line: int,
    rows: int,
    row_lines: int,
    stride_lines: int,
    sku: SkuHardwareConfig,
    *,
    allow_lut: bool = False,
) -> str:
    """Validate L1 (or optional LUT_SRAM) address bounds; returns region name ('L1' or 'LUT_SRAM')."""
    if rows <= 0 or row_lines <= 0:
        if allow_lut and _LUT_SRAM_BASE <= base_line < _LUT_SRAM_BASE + sku.lut_sram_lines:
            return "LUT_SRAM"
        if 0 <= base_line < sku.l1_max_lines:
            return "L1"
        raise CaL1OobError(pc, base_line, "L1", f"[0x0000, 0x{sku.l1_max_lines - 1:04x}]")

    last_line = base_line + (rows - 1) * stride_lines + (row_lines - 1)
    if allow_lut and base_line >= _LUT_SRAM_BASE:
        lut_end = _LUT_SRAM_BASE + sku.lut_sram_lines - 1
        if base_line > lut_end or last_line > lut_end:
            raise CaL1OobError(
                pc, last_line, "LUT_SRAM", f"[0x{_LUT_SRAM_BASE:04x}, 0x{lut_end:04x}]"
            )
        return "LUT_SRAM"

    if base_line < 0 or base_line >= sku.l1_max_lines or last_line >= sku.l1_max_lines:
        bad = base_line if (base_line < 0 or base_line >= sku.l1_max_lines) else last_line
        raise CaL1OobError(pc, bad, "L1", f"[0x0000, 0x{sku.l1_max_lines - 1:04x}]")
    return "L1"


def validate_acc_range(pc: int, acc_base: int, num_tiles: int, sku: SkuHardwareConfig) -> int:
    """Validate ACC_BANK0 or ACC_BANK1 access (32 lines per 16x16 INT32 tile); returns bank_id (0 or 1)."""
    lines_needed = max(1, num_tiles) * 32
    b0_end = _ACC_BANK0_BASE + sku.acc_bank_lines - 1
    b1_end = _ACC_BANK1_BASE + sku.acc_bank_lines - 1
    if _ACC_BANK0_BASE <= acc_base <= b0_end:
        if acc_base + lines_needed - 1 > b0_end:
            raise CaL1OobError(
                pc,
                acc_base + lines_needed - 1,
                "ACC_BANK0",
                f"[0x{_ACC_BANK0_BASE:04x}, 0x{b0_end:04x}]",
            )
        return 0
    if _ACC_BANK1_BASE <= acc_base <= b1_end:
        if acc_base + lines_needed - 1 > b1_end:
            raise CaL1OobError(
                pc,
                acc_base + lines_needed - 1,
                "ACC_BANK1",
                f"[0x{_ACC_BANK1_BASE:04x}, 0x{b1_end:04x}]",
            )
        return 1
    raise CaL1OobError(
        pc,
        acc_base,
        "ACC_BANK0/1",
        f"[0x{_ACC_BANK0_BASE:04x}..0x{b0_end:04x}] or [0x{_ACC_BANK1_BASE:04x}..0x{b1_end:04x}]",
    )


def accumulate_2d_bank_hits(
    hits: List[int],
    base_line: int,
    rows: int,
    row_lines: int,
    stride_lines: int,
    sku: SkuHardwareConfig,
    map_mode: str = "block_bg",
    weight: int = 1,
) -> None:
    """Accumulate exact 16-bank access counts for a 2D L1 access in O(1)-bounded time."""
    if rows <= 0 or row_lines <= 0 or weight <= 0:
        return
    bpg = sku.banks_per_group  # 4
    bg_shift = sku.l1_addr_width - 2
    bg_size = 1 << bg_shift  # 2048 lines for 256KB

    if rows <= 64:
        for r in range(rows):
            row_base = base_line + r * stride_lines
            c = 0
            while c < row_lines:
                addr = row_base + c
                if map_mode == "block_bg":
                    cur_bg = (addr >> bg_shift) & (sku.l1_bank_groups - 1)
                    to_bg_end = ((cur_bg + 1) * bg_size) - addr
                    span = min(row_lines - c, max(1, to_bg_end))
                    full_quads, rem = divmod(span, bpg)
                    if full_quads > 0:
                        b0 = cur_bg << 2
                        inc = full_quads * weight
                        for k in range(bpg):
                            hits[b0 + k] += inc
                    tail_start = addr + full_quads * bpg
                    for k in range(rem):
                        hits[bank_of(tail_start + k, sku, map_mode)] += weight
                    c += span
                else:
                    full_cycles, rem = divmod(row_lines - c, sku.l1_num_banks)
                    if full_cycles > 0:
                        inc = full_cycles * weight
                        for b in range(sku.l1_num_banks):
                            hits[b] += inc
                    tail_start = addr + full_cycles * sku.l1_num_banks
                    for k in range(rem):
                        hits[bank_of(tail_start + k, sku, map_mode)] += weight
                    break
    else:
        # Bounded representative sampling for very large 2D spans
        sample_rows = 64
        scale = rows / sample_rows
        tmp = [0] * sku.l1_num_banks
        for idx in range(sample_rows):
            r = (idx * rows) // sample_rows
            accumulate_2d_bank_hits(
                tmp,
                base_line + r * stride_lines,
                1,
                row_lines,
                0,
                sku,
                map_mode,
                weight,
            )
        for b in range(sku.l1_num_banks):
            hits[b] += round(tmp[b] * scale)


def make_l1_profile(
    hits: Sequence[int],
    read_lines: int,
    write_lines: int,
    nominal_cycles: float,
) -> L1AccessProfile:
    denom = max(1.0, float(nominal_cycles))
    bank_hits = tuple(int(h) for h in hits)
    bank_rate = tuple(h / denom for h in bank_hits)
    return L1AccessProfile(
        read_lines=read_lines,
        write_lines=write_lines,
        bank_hits=bank_hits,
        bank_rate=bank_rate,
    )


def compute_l1_arb_rates(
    active: Sequence[Optional[ActiveCmdView]],
    sku: SkuHardwareConfig,
    prof: MicroarchTimingProfile,
) -> List[float]:
    """Compute effective progress rate rho[p] in (0, 1] for each of the 5 pipes.

    Per Red-Team P2-3: exclude any pipe whose rem_work <= 1e-9 (e.g., waiting purely for AXI BRESP).
    """
    rho = [1.0, 1.0, 1.0, 1.0, 1.0]
    num_banks = sku.l1_num_banks
    num_bgs = sku.l1_bank_groups
    bpg = sku.banks_per_group

    bank_total = [0.0] * num_banks
    bg_total = [0.0] * num_bgs

    for act in active:
        if act is None or act.bank_rate is None or act.rem_work <= 1e-9:
            continue
        br = act.bank_rate
        for b in range(num_banks):
            r = br[b]
            if r > 0.0:
                bank_total[b] += r
                bg_total[b // bpg] += r

    if prof.l1_arb_policy == "round_robin":
        for p, act in enumerate(active):
            if act is None or act.bank_rate is None or act.rem_work <= 1e-9:
                continue
            br = act.bank_rate
            rate = 1.0
            for b in range(num_banks):
                if br[b] > 0.0 and bank_total[b] > 1.0:
                    cand = 1.0 / bank_total[b]
                    if cand < rate:
                        rate = cand
            for g in range(num_bgs):
                bg_req_p = sum(br[g * bpg : (g + 1) * bpg])
                if bg_req_p > 0.0 and bg_total[g] > prof.l1_bg_port_cap:
                    cand = prof.l1_bg_port_cap / bg_total[g]
                    if cand < rate:
                        rate = cand
            rho[p] = rate
    else:
        # Fixed-priority order: MXU(2) > PPU(3) > TMA_LD(0) > TMA_ST(1) > VEC(4)
        rem_cap = [1.0] * num_banks
        for p in (2, 3, 0, 1, 4):
            act = active[p]
            if act is None or act.bank_rate is None or act.rem_work <= 1e-9:
                continue
            br = act.bank_rate
            rate = 1.0
            for b in range(num_banks):
                req = br[b]
                if req > 0.0:
                    cand = rem_cap[b] / req
                    if cand < rate:
                        rate = cand
            rate = max(0.0, min(1.0, rate))
            rho[p] = rate
            for b in range(num_banks):
                rem_cap[b] = max(0.0, rem_cap[b] - br[b] * rate)
    return rho
