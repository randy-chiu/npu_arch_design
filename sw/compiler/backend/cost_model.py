"""3.2b 5-Pipe Roofline Analytical Cost Model (aligned 100% with #14 & #24 chip-rtl T_mxu)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

from sw.compiler.ir.npu_sku_params import COMMON_PARAMS

M0 = COMMON_PARAMS["M0"]
K0 = COMMON_PARAMS["K0"]
N0 = COMMON_PARAMS["N0"]
L1_LINE_BYTES = COMMON_PARAMS["L1_LINE_BYTES"]


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def pp_span(lines: int) -> int:
    return 2 * next_pow2(lines)


@dataclass(frozen=True)
class TileCost:
    t_tma_ld: int
    t_mxu_first: int
    t_mxu_acc: int
    t_ppu: int
    t_tma_st: int
    total_cycles: int
    l1_peak_lines: int
    est_mfu: float
    t_tma_ld_b_only: int = 0


def estimate_t_mxu(m_tiles: int, n_tiles: int, k_tiles: int, phys_k0: int, acc_en: int) -> int:
    """Exact closed-form T_mxu equation locked in #24 (P1-2)."""
    f_k = K0 // phys_k0
    n_out = m_tiles * n_tiles
    t_comp = k_tiles * f_k
    t_acc_rw = 32 if acc_en else 16
    t_start = 16 if acc_en else 4
    return t_start + t_comp + (n_out - 1) * max(t_comp, t_acc_rw) + 16 + 2


def estimate_gemm_tile_cost(
    m_total: int,
    n_total: int,
    k_total: int,
    m_t: int,
    n_t: int,
    k_t: int,
    sku: Dict[str, Any],
    bias_en: bool = False,
    res_add_en: bool = False,
    per_channel: bool = False,
) -> TileCost:
    mt = ceil_div(m_t, M0)
    nt = ceil_div(n_t, N0)
    kt = ceil_div(k_t, K0)
    m_chunks = ceil_div(m_total, m_t)
    n_chunks = ceil_div(n_total, n_t)
    k_chunks = ceil_div(k_total, k_t)

    phys_k0 = int(sku["phys_k0"])
    axi_bytes_per_cyc = int(sku["axi_data_bits"]) // 8
    macs = int(sku["macs_per_core"])

    a_lines = mt * M0 * ceil_div(kt * K0, L1_LINE_BYTES)
    b_lines = kt * nt * 4
    out_lines = mt * M0 * ceil_div(nt * N0, L1_LINE_BYTES)
    aux_lines = (2 * nt if bias_en else 0) + (2 * nt if per_channel else 0) + (out_lines if res_add_en else 0)
    l1_peak = (pp_span(a_lines) + pp_span(b_lines) if k_chunks >= 2 else (a_lines + b_lines)) + out_lines + aux_lines

    t_mxu_first = estimate_t_mxu(mt, nt, kt, phys_k0, acc_en=0)
    t_mxu_acc = estimate_t_mxu(mt, nt, kt, phys_k0, acc_en=1)
    t_tma_ld = ceil_div(mt * M0 * kt * K0 + kt * nt * 128, axi_bytes_per_cyc) + 16
    t_tma_ld_b_only = ceil_div(kt * nt * 128, axi_bytes_per_cyc) + 16
    t_ppu = (2 * nt if bias_en else 0) + mt * nt * 16 + 3
    t_tma_st = ceil_div(mt * M0 * nt * N0, axi_bytes_per_cyc) + 16

    if k_chunks == 1:
        t_first_n = t_tma_ld + t_mxu_first + t_ppu + t_tma_st
        t_reuse_n = t_tma_ld_b_only + t_mxu_first + t_ppu + t_tma_st
        total_cycles = m_chunks * (t_first_n + (n_chunks - 1) * t_reuse_n)
    else:
        t_tile = (
            t_tma_ld
            + max(t_tma_ld, t_mxu_first)
            + (k_chunks - 2) * max(t_tma_ld, t_mxu_acc)
            + t_mxu_acc
            + t_ppu
            + t_tma_st
        )
        total_cycles = m_chunks * n_chunks * t_tile
    total_macs = m_total * n_total * k_total
    est_mfu = min(1.0, total_macs / max(1, total_cycles * macs))
    return TileCost(
        t_tma_ld=t_tma_ld,
        t_mxu_first=t_mxu_first,
        t_mxu_acc=t_mxu_acc,
        t_ppu=t_ppu,
        t_tma_st=t_tma_st,
        total_cycles=total_cycles,
        l1_peak_lines=l1_peak,
        est_mfu=est_mfu,
        t_tma_ld_b_only=t_tma_ld_b_only,
    )
