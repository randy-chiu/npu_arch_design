"""Single-source hardware primitive latency library (shared by 3.1, 3.2b, and 1.4 CA Model).

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §1.3, §4.4, §5.3, §5.4, §5.5
Contracts: arch/configs/npu_sku_params.jsonc

Eliminates three-way drift between compiler cost_model, kernel query_tactics(), and ca_model
by centralizing per-primitive cycle equations derived from `arch/configs/npu_sku_params.jsonc`.
"""
from __future__ import annotations

from sw.compiler.ir.npu_sku_params import COMMON_PARAMS

M0: int = COMMON_PARAMS["M0"]
K0: int = COMMON_PARAMS["K0"]
N0: int = COMMON_PARAMS["N0"]
L1_LINE_BYTES: int = COMMON_PARAMS["L1_LINE_BYTES"]

# Hardware pipeline constants synced with 2.1 RTL & 1.4 CA Model
TILE_CTRL_OVERHEAD_CYC: int = 32   # Per-tile CSR setup & cross-pipe event dispatch overhead
MXU_PIPE_DRAIN_CYC: int = 3        # 3-stage DSP48E2/ASIC mac_pe drain depth (MREG + PREG + aux_reg)
AXI_STARTUP_CYC: int = 16          # AXI4 read/write burst startup latency
PPU_PIPE_DRAIN_CYC: int = 3        # 3-stage PPU drain latency
VEC_LANE_WIDTH: int = 16           # 16-lane Vector ALU width


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def pp_span(lines: int) -> int:
    return 2 * next_pow2(lines)


def estimate_t_mxu(m_tiles: int, n_tiles: int, k_tiles: int, phys_k0: int, acc_en: int) -> int:
    """Exact closed-form T_mxu equation synced with 2.1 3-stage mac_pe (D_pipe = 3)."""
    f_k = K0 // phys_k0
    n_out = m_tiles * n_tiles
    t_comp = k_tiles * f_k
    t_acc_rw = (32 + MXU_PIPE_DRAIN_CYC) if acc_en else 16
    t_start = 16 if acc_en else 4
    return t_start + t_comp + (n_out - 1) * max(t_comp, t_acc_rw) + 16 + MXU_PIPE_DRAIN_CYC + 2


def estimate_t_tma_ld(total_bytes: int, axi_bytes_per_cyc: int) -> int:
    """Estimated TMA_LD cycles for transferring `total_bytes` over AXI4 read bus."""
    if total_bytes <= 0:
        return 0
    return ceil_div(total_bytes, axi_bytes_per_cyc) + AXI_STARTUP_CYC


def estimate_t_tma_st(total_bytes: int, axi_bytes_per_cyc: int) -> int:
    """Estimated TMA_ST cycles for writing `total_bytes` over AXI4 write bus."""
    if total_bytes <= 0:
        return 0
    return ceil_div(total_bytes, axi_bytes_per_cyc) + AXI_STARTUP_CYC


def estimate_t_ppu(m_tiles: int, n_tiles: int, bias_en: bool = False) -> int:
    """Estimated PPU_STORE cycles for draining `m_tiles * n_tiles` 16x16 ACC blocks."""
    return (2 * n_tiles if bias_en else 0) + m_tiles * n_tiles * 16 + PPU_PIPE_DRAIN_CYC


def estimate_t_vec(num_elements: int, passes: int = 1) -> int:
    """Estimated 16-lane Vector ALU cycles for `num_elements` over `passes` sweeps."""
    if num_elements <= 0:
        return 0
    return passes * ceil_div(num_elements, VEC_LANE_WIDTH) + 4
