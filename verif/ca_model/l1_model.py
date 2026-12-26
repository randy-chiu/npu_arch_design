"""L1 16-Bank / 4-Bank-Group Address Mapping, Piecewise-Constant Contention & Port M1 2:1 RR Arbiter.

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §4.1, §4.2.1, §4.2.3, §4.3, 附录 A
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Aligned with @sw-compiler (#12), @chip-rtl (#14), PM ruling (#15), Red-Team P2-3 (#23),
and Phase 2A-2 tma_top Port M1 2:1 RR sharing (TMA_RESIZE || TMA_ST/COPY_L1):
- block_bg mapping: BG = line_addr[L1_ADDR_W-1 : L1_ADDR_W-2], bank_in_bg = line_addr[1:0],
  bank_id = (BG << 2) | bank_in_bg.
- Per-Bank Round-Robin (default) or Fixed-Priority arbitration.
- Port M1 2:1 RR sharing between Pipe 0 (TMA_RESIZE) and Pipe 1 (TMA_ST / TMA_COPY_L1).
- Pipes with rem_work <= 1e-9 (waiting purely on AXI BRESP) are immediately excluded from both
  16-Bank L1 contention and Port M1 contention.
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
    rho_self: float
    atomic_group_bgs: int
    port_m1_rd_rate: float


@dataclass(frozen=True)
class L1AccessProfile:
    read_lines: int
    write_lines: int
    bank_hits: Tuple[int, ...]   # len == sku.l1_num_banks (16)
    bank_rate: Tuple[float, ...] # average requests/nominal-cycle per bank
    rho_self: float = 1.0        # p1_ca_model_lld.md §4.2.1: D_base / (D_base + N_self_overlap)
    atomic_group_bgs: int = 0    # bitmask of BGs accessed via 4-line all-or-nothing group reads (M3/M4)
    port_m1_rd_rate: float = 0.0 # p1_ca_model_lld.md §4.2.3: Port M1 L1-read demand rate (TMA_RESIZE / TMA_ST / COPY_L1)

    @classmethod
    def empty(cls, num_banks: int = 16) -> "L1AccessProfile":
        zeros_i = (0,) * num_banks
        zeros_f = (0.0,) * num_banks
        return cls(
            read_lines=0,
            write_lines=0,
            bank_hits=zeros_i,
            bank_rate=zeros_f,
            rho_self=1.0,
            atomic_group_bgs=0,
            port_m1_rd_rate=0.0,
        )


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
    *,
    self_overlap_lines: int = 0,
    atomic_group_bgs: int = 0,
    port_m1_rd_rate: float = 0.0,
) -> L1AccessProfile:
    denom = max(1.0, float(nominal_cycles))
    bank_hits = tuple(int(h) for h in hits)
    bank_rate = tuple(h / denom for h in bank_hits)
    # Generic intra-pipe read/write self-collision factor (p1_ca_model_lld.md §4.2.1)
    rho_self = (denom / (denom + float(self_overlap_lines))) if self_overlap_lines > 0 else 1.0
    return L1AccessProfile(
        read_lines=read_lines,
        write_lines=write_lines,
        bank_hits=bank_hits,
        bank_rate=bank_rate,
        rho_self=rho_self,
        atomic_group_bgs=atomic_group_bgs,
        port_m1_rd_rate=max(0.0, float(port_m1_rd_rate)),
    )


def compute_l1_arb_rates_detailed(
    active: Sequence[Optional[ActiveCmdView]],
    sku: SkuHardwareConfig,
    prof: MicroarchTimingProfile,
    *,
    work_eps: float = 1e-9,
) -> Tuple[List[float], List[float]]:
    """Compute `(rho_eff[0..4], rho_bank[0..4])` combining 16-Bank L1 arbitration and Port M1 2:1 RR.

    Implements `p1_ca_model_lld.md` §4.2.1 & §4.2.3:
      rho_bank_p = min(1.0, rho_self_p, min_{b}(1.0/R_b), min_{g}(C_bg/R_g), atomic_bg_cap)
      rho_M1_p   = min(1.0, 1.0 / (r_{M1,0} + r_{M1,1}))  for p in {0, 1} with r_{M1,p} > 0
      rho_eff_p  = min(rho_bank_p, rho_M1_p)
    BRESP-only pipes (`rem_work <= 1e-9`) are immediately excluded from both 16-Bank and Port M1 contention.
    """
    rho_bank = [1.0, 1.0, 1.0, 1.0, 1.0]
    num_banks = sku.l1_num_banks
    num_bgs = sku.l1_bank_groups
    bpg = sku.banks_per_group

    bank_total = [0.0] * num_banks
    bg_total = [0.0] * num_bgs
    bg_contenders = [0] * num_bgs
    bg_has_atomic = [False] * num_bgs
    bg_excl_demand = [0.0] * num_bgs

    for act in active:
        if act is None or act.bank_rate is None or act.rem_work <= work_eps:
            continue
        br = act.bank_rate
        ag_mask = getattr(act, "atomic_group_bgs", 0)
        for b in range(num_banks):
            r = br[b]
            if r > 0.0:
                bank_total[b] += r
                bg_total[b // bpg] += r
        for g in range(num_bgs):
            bg_req = sum(br[g * bpg : (g + 1) * bpg])
            if bg_req > 0.0:
                bg_contenders[g] += 1
                if (ag_mask >> g) & 1:
                    bg_has_atomic[g] = True
                    bg_excl_demand[g] += min(1.0, bg_req / float(bpg))
                else:
                    bg_excl_demand[g] += min(1.0, bg_req)

    if prof.l1_arb_policy == "round_robin":
        for p, act in enumerate(active):
            if act is None or act.bank_rate is None or act.rem_work <= work_eps:
                continue
            br = act.bank_rate
            rate = min(1.0, float(getattr(act, "rho_self", 1.0)))
            for b in range(num_banks):
                if br[b] > 0.0 and bank_total[b] > 1.0:
                    cand = 1.0 / bank_total[b]
                    if cand < rate:
                        rate = cand
            for g in range(num_bgs):
                bg_req_p = sum(br[g * bpg : (g + 1) * bpg])
                if bg_req_p > 0.0:
                    if bg_total[g] > prof.l1_bg_port_cap:
                        cand = prof.l1_bg_port_cap / bg_total[g]
                        if cand < rate:
                            rate = cand
                    if (
                        prof.l1_model_atomic_group_contention
                        and bg_has_atomic[g]
                        and bg_contenders[g] >= 2
                        and bg_excl_demand[g] > 1.0
                    ):
                        cand = 1.0 / bg_excl_demand[g]
                        if cand < rate:
                            rate = cand
            rho_bank[p] = rate
    else:
        # Fixed-priority order: MXU(2) > PPU(3) > TMA_LD(0) > TMA_ST(1) > VEC(4)
        rem_cap = [1.0] * num_banks
        rem_bg_cap = [float(prof.l1_bg_port_cap)] * num_bgs
        rem_bg_excl = [1.0] * num_bgs
        for p in (2, 3, 0, 1, 4):
            act = active[p]
            if act is None or act.bank_rate is None or act.rem_work <= work_eps:
                continue
            br = act.bank_rate
            ag_mask = getattr(act, "atomic_group_bgs", 0)
            rate = min(1.0, float(getattr(act, "rho_self", 1.0)))
            for b in range(num_banks):
                req = br[b]
                if req > 0.0:
                    cand = rem_cap[b] / req
                    if cand < rate:
                        rate = cand
            for g in range(num_bgs):
                bg_req_p = sum(br[g * bpg : (g + 1) * bpg])
                if bg_req_p > 0.0:
                    cand = rem_bg_cap[g] / bg_req_p
                    if cand < rate:
                        rate = cand
                    if (
                        prof.l1_model_atomic_group_contention
                        and bg_has_atomic[g]
                        and bg_contenders[g] >= 2
                    ):
                        excl_p = (
                            min(1.0, bg_req_p / float(bpg))
                            if ((ag_mask >> g) & 1)
                            else min(1.0, bg_req_p)
                        )
                        if excl_p > 0.0:
                            cand = rem_bg_excl[g] / excl_p
                            if cand < rate:
                                rate = cand
            rate = max(0.0, min(1.0, rate))
            rho_bank[p] = rate
            for b in range(num_banks):
                rem_cap[b] = max(0.0, rem_cap[b] - br[b] * rate)
            for g in range(num_bgs):
                bg_req_p = sum(br[g * bpg : (g + 1) * bpg])
                if bg_req_p > 0.0:
                    rem_bg_cap[g] = max(0.0, rem_bg_cap[g] - bg_req_p * rate)
                    if (
                        prof.l1_model_atomic_group_contention
                        and bg_has_atomic[g]
                        and bg_contenders[g] >= 2
                    ):
                        excl_p = (
                            min(1.0, bg_req_p / float(bpg))
                            if ((ag_mask >> g) & 1)
                            else min(1.0, bg_req_p)
                        )
                        rem_bg_excl[g] = max(0.0, rem_bg_excl[g] - excl_p * rate)

    rho_eff = list(rho_bank)
    if prof.port_m1_rr_arbitration:
        r_m1_0 = (
            float(getattr(active[0], "port_m1_rd_rate", 0.0))
            if (active[0] is not None and active[0].rem_work > work_eps)
            else 0.0
        )
        r_m1_1 = (
            float(getattr(active[1], "port_m1_rd_rate", 0.0))
            if (active[1] is not None and active[1].rem_work > work_eps)
            else 0.0
        )
        r_m1_tot = r_m1_0 + r_m1_1
        if r_m1_0 > 0.0 and r_m1_1 > 0.0 and r_m1_tot > 1.0:
            rho_m1 = 1.0 / r_m1_tot
            if rho_m1 < rho_eff[0]:
                rho_eff[0] = rho_m1
            if rho_m1 < rho_eff[1]:
                rho_eff[1] = rho_m1

    return rho_eff, rho_bank


def compute_l1_arb_rates(
    active: Sequence[Optional[ActiveCmdView]],
    sku: SkuHardwareConfig,
    prof: MicroarchTimingProfile,
    *,
    work_eps: float = 1e-9,
) -> List[float]:
    """Compute effective progress rate rho[p] in (0, 1] for each of the 5 pipes."""
    rho_eff, _ = compute_l1_arb_rates_detailed(active, sku, prof, work_eps=work_eps)
    return rho_eff
