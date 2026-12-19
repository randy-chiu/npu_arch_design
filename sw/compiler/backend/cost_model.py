"""3.2b 5-Pipe Roofline Analytical Cost Model (synced with 2.1 3-stage mac_pe & 1.4 CA Model)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from sw.compiler.ir.npu_sku_params import COMMON_PARAMS

M0 = COMMON_PARAMS["M0"]
K0 = COMMON_PARAMS["K0"]
N0 = COMMON_PARAMS["N0"]
L1_LINE_BYTES = COMMON_PARAMS["L1_LINE_BYTES"]
TILE_CTRL_OVERHEAD_CYC = 32  # Per-tile CSR setup & cross-pipe event dispatch overhead
MXU_PIPE_DRAIN_CYC = 3       # 3-stage DSP48E2/ASIC mac_pe drain depth (MREG + PREG + s3_done->aux_reg)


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
    t_tma_ld_a_only: int = 0
    loop_order: str = "MN"
    inter_tile_pp: bool = False
    ddr_read_bytes: int = 0
    l1_util_ratio: float = 0.0


def estimate_t_mxu(m_tiles: int, n_tiles: int, k_tiles: int, phys_k0: int, acc_en: int) -> int:
    """Exact closed-form T_mxu equation synced with 2.1 3-stage mac_pe (D_pipe = 3)."""
    f_k = K0 // phys_k0
    n_out = m_tiles * n_tiles
    t_comp = k_tiles * f_k
    t_acc_rw = (32 + MXU_PIPE_DRAIN_CYC) if acc_en else 16
    t_start = 16 if acc_en else 4
    return t_start + t_comp + (n_out - 1) * max(t_comp, t_acc_rw) + 16 + MXU_PIPE_DRAIN_CYC + 2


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
    loop_order: str = "MN",
    inter_tile_pp: bool = False,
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
    l1_max_lines = (int(sku["l1_kb"]) * 1024) // L1_LINE_BYTES
    bg_lines = l1_max_lines // COMMON_PARAMS["L1_BANK_GROUPS"]

    a_lines = mt * M0 * ceil_div(kt * K0, L1_LINE_BYTES)
    b_lines = kt * nt * 4
    out_lines = mt * M0 * ceil_div(nt * N0, L1_LINE_BYTES)
    fixed_aux_lines = (2 * nt if bias_en else 0) + (2 * nt if per_channel else 0)
    aux_lines = fixed_aux_lines + (out_lines if res_add_en else 0)

    a_bytes = mt * M0 * kt * K0
    b_bytes = kt * nt * 128
    aux_fixed_bytes = (nt * 64 if bias_en else 0) + (nt * 64 if per_channel else 0)
    res_bytes = mt * M0 * nt * N0 if res_add_en else 0

    t_mxu_first = estimate_t_mxu(mt, nt, kt, phys_k0, acc_en=0)
    t_mxu_acc = estimate_t_mxu(mt, nt, kt, phys_k0, acc_en=1)
    t_tma_ld = ceil_div(a_bytes + b_bytes, axi_bytes_per_cyc) + 16
    t_tma_ld_b_only = ceil_div(b_bytes, axi_bytes_per_cyc) + 16
    t_tma_ld_a_only = ceil_div(a_bytes, axi_bytes_per_cyc) + 16
    t_ppu = (2 * nt if bias_en else 0) + mt * nt * 16 + 3
    t_tma_st = ceil_div(mt * M0 * nt * N0, axi_bytes_per_cyc) + 16

    eff_loop_order = loop_order if (k_chunks == 1 and loop_order in ("MN", "NM")) else "MN"
    eff_inter_tile_pp = bool(inter_tile_pp and (m_chunks * n_chunks >= 2))

    # Total DDR read bytes under stationary L1 reuse
    if k_chunks == 1:
        if eff_loop_order == "NM":
            ddr_read_bytes = (
                n_chunks * b_bytes
                + m_chunks * n_chunks * a_bytes
                + n_chunks * aux_fixed_bytes
                + m_chunks * n_chunks * res_bytes
            )
        else:
            ddr_read_bytes = (
                m_chunks * a_bytes
                + m_chunks * n_chunks * b_bytes
                + m_chunks * n_chunks * (aux_fixed_bytes + res_bytes)
            )
    else:
        ddr_read_bytes = m_chunks * n_chunks * (k_chunks * (a_bytes + b_bytes) + aux_fixed_bytes + res_bytes)

    # L1 peak lines & active inter-tile ping-pong eligibility per Bank Group
    out_pp = eff_inter_tile_pp and (2 * out_lines <= bg_lines)
    if not eff_inter_tile_pp:
        l1_peak = (pp_span(a_lines) + pp_span(b_lines) if k_chunks >= 2 else (a_lines + b_lines)) + out_lines + aux_lines
        stream_pp = False
        aux_pp = False
    else:
        eff_out_lines = 2 * out_lines if out_pp else out_lines
        if k_chunks == 1:
            if eff_loop_order == "NM":
                stream_pp = 2 * a_lines <= bg_lines
                eff_a_lines = 2 * a_lines if stream_pp else a_lines
                eff_b_lines = b_lines
                res_pp = res_add_en and (fixed_aux_lines + 2 * out_lines <= bg_lines)
                aux_pp = (not res_add_en) or res_pp
                eff_aux_lines = fixed_aux_lines + ((2 * out_lines if res_pp else out_lines) if res_add_en else 0)
            else:
                stream_pp = 2 * b_lines <= bg_lines
                eff_a_lines = a_lines
                eff_b_lines = 2 * b_lines if stream_pp else b_lines
                aux_pp = (aux_lines == 0) or (2 * aux_lines <= bg_lines)
                eff_aux_lines = (2 * aux_lines if (aux_lines > 0 and 2 * aux_lines <= bg_lines) else aux_lines)
        else:
            stream_pp = True
            eff_a_lines = pp_span(a_lines)
            eff_b_lines = pp_span(b_lines)
            aux_pp = (aux_lines == 0) or (2 * aux_lines <= bg_lines)
            eff_aux_lines = (2 * aux_lines if (aux_lines > 0 and 2 * aux_lines <= bg_lines) else aux_lines)
        l1_peak = eff_a_lines + eff_b_lines + eff_out_lines + eff_aux_lines

    l1_util_ratio = min(1.0, l1_peak / max(1, l1_max_lines))

    # Total execution cycle estimation
    if not eff_inter_tile_pp:
        if k_chunks == 1:
            t_first = t_tma_ld + t_mxu_first + t_ppu + t_tma_st
            if eff_loop_order == "NM":
                t_reuse = t_tma_ld_a_only + t_mxu_first + t_ppu + t_tma_st
                total_cycles = n_chunks * (t_first + (m_chunks - 1) * t_reuse)
            else:
                t_reuse = t_tma_ld_b_only + t_mxu_first + t_ppu + t_tma_st
                total_cycles = m_chunks * (t_first + (n_chunks - 1) * t_reuse)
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
    else:
        if k_chunks == 1:
            if eff_loop_order == "NM":
                outer_chunks, inner_chunks = n_chunks, m_chunks
                t_ld_stream = t_tma_ld_a_only
                t_aux_step = (ceil_div(res_bytes, axi_bytes_per_cyc) + 16) if res_add_en else 0
            else:
                outer_chunks, inner_chunks = m_chunks, n_chunks
                t_ld_stream = t_tma_ld_b_only
                n_aux_cmds = (1 if bias_en else 0) + (2 if per_channel else 0) + (1 if res_add_en else 0)
                t_aux_step = (
                    ceil_div(aux_fixed_bytes + res_bytes, axi_bytes_per_cyc) + 16 * n_aux_cmds
                    if n_aux_cmds > 0
                    else 0
                )
            t_ld_step = t_ld_stream + t_aux_step
            ii_ld_mxu = max(t_ld_step, t_mxu_first) if stream_pp else (t_ld_step + t_mxu_first)
            ii_ppu_st = max(t_ppu, t_tma_st) if out_pp else (t_ppu + t_tma_st)
            ii_aux = t_ppu if aux_pp else (t_ppu + t_aux_step)
            ii_inner = max(ii_ld_mxu, ii_ppu_st, ii_aux) + TILE_CTRL_OVERHEAD_CYC
            t_outer_body = t_tma_ld + t_mxu_first + TILE_CTRL_OVERHEAD_CYC + (inner_chunks - 1) * ii_inner
            t_drain = t_ppu + t_tma_st
            if out_pp:
                total_cycles = outer_chunks * t_outer_body + t_drain
            else:
                total_cycles = outer_chunks * (t_outer_body + t_drain)
        else:
            n_aux_cmds = (1 if bias_en else 0) + (2 if per_channel else 0) + (1 if res_add_en else 0)
            t_aux_step = (
                ceil_div(aux_fixed_bytes + res_bytes, axi_bytes_per_cyc) + 16 * n_aux_cmds
                if n_aux_cmds > 0
                else 0
            )
            t_kloop = (
                t_tma_ld
                + max(t_tma_ld, t_mxu_first)
                + (k_chunks - 2) * max(t_tma_ld, t_mxu_acc)
                + t_mxu_acc
            )
            ii_ppu_st = max(t_ppu, t_tma_st) if out_pp else (t_ppu + t_tma_st)
            ii_aux = t_ppu if aux_pp else (t_ppu + t_aux_step)
            ii_k = max(t_kloop, ii_ppu_st, ii_aux) + TILE_CTRL_OVERHEAD_CYC
            total_cycles = m_chunks * n_chunks * ii_k + t_ppu + t_tma_st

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
        t_tma_ld_a_only=t_tma_ld_a_only,
        loop_order=eff_loop_order,
        inter_tile_pp=eff_inter_tile_pp,
        ddr_read_bytes=ddr_read_bytes,
        l1_util_ratio=l1_util_ratio,
    )
