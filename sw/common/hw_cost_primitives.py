"""Single-source hardware primitive latency library (shared by 3.1, 3.2b, and 1.4 CA Model).

Design-Doc: verif/ca_model/p1_ca_model_lld.md, sw/compiler/docs/3.2b_scheduler_l1_lld.md, sw/kernels/docs/p1_kernels_lld.md
Sections: §5.2.1, §5.2.2, 附录 C.2, §3.2.2, §2.2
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

# Hardware pipeline constants synced with 2.1 RTL & 1.4 CA Model (p1_ca_model_lld.md §5.2.1 / §5.2.2 / Appendix C.2)
TILE_CTRL_OVERHEAD_CYC: int = 32   # Per-tile CSR setup & cross-pipe event dispatch overhead
MXU_FILL_LAT_CYC: int = 4          # L_fill = 4: cmd init (1) + 1st L1 sync read return (1) + array entry align (2)
MXU_PIPE_DRAIN_CYC: int = 3        # D_pipe = 3: 3-stage mac_pe drain (AREG/BREG + MREG + PREG -> aux_reg snapshot)
MXU_DRAIN_LAT_CYC: int = 2         # L_drain = 2: final ACC we commit to idle (1) + retire handshake clear busy (1)
AXI_STARTUP_CYC: int = 16          # AXI4 read/write burst startup latency
PPU_PIPE_DRAIN_CYC: int = 3        # 3-stage fused PPU pipeline drain latency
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
    """Exact closed-form T_mxu equation synced with 2.1 3-stage mac_pe (D_pipe = 3).

    Frozen equation (`p1_ca_model_lld.md` §5.2.1, Appendix C.2):
        T_start  = max(L_fill + L_w4, 16 if acc_en else 0)  # L_fill = 4, L_w4 = 0 for INT8
        T_acc_rw = (32 + D_pipe) if acc_en else 16          # 35 cyc (acc_en=1) vs 16 cyc (acc_en=0)
        T_MXU    = T_start + T_comp + (N_out - 1) * max(T_comp, T_acc_rw) + 16 + D_pipe + L_drain
    where:
    - L_fill = MXU_FILL_LAT_CYC = 4: cmd init (1) + 1st L1 sync read return (1) + array entry align (2);
    - D_pipe = MXU_PIPE_DRAIN_CYC = 3: 3-stage mac_pe drain to aux_reg snapshot;
    - 16: final 1 KB output micro-tile flush to 64 B/cyc ACC port;
    - L_drain = MXU_DRAIN_LAT_CYC = 2: final ACC write-enable commit to idle (1) + retire handshake clear busy (1).
    """
    f_k = K0 // phys_k0
    n_out = m_tiles * n_tiles
    t_comp = k_tiles * f_k
    t_acc_rw = (32 + MXU_PIPE_DRAIN_CYC) if acc_en else 16
    t_start = max(MXU_FILL_LAT_CYC, 16) if acc_en else MXU_FILL_LAT_CYC
    return t_start + t_comp + (n_out - 1) * max(t_comp, t_acc_rw) + 16 + MXU_PIPE_DRAIN_CYC + MXU_DRAIN_LAT_CYC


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


def estimate_t_ppu(
    m_tiles: int,
    n_tiles: int,
    bias_en: bool = False,
    per_channel: bool = False,
) -> int:
    """Estimated PPU_STORE target-state cycles for draining `m_tiles * n_tiles` 16x16 ACC blocks.

    Frozen target equation (`p1_ca_model_lld.md` §5.2.2, `3.2b_scheduler_l1_lld.md` §3.2.2 / Appendix C.1):
        T_PPU,tgt = 2 * n_t * (I_bias + I_per_ch) + 16 * m_t * n_t + PPU_PIPE_DRAIN_CYC
    where:
    - 2 * n_t * I_bias: INT32 bias preload (2 L1 lines per 16-ch tile);
    - 2 * n_t * I_per_ch: per-channel UINT16 scale (1 line/tile) + INT16 zp (1 line/tile) preload;
    - 16 * m_t * n_t: 16 elems/cyc steady-state drain of 16x16 ACC blocks (16 cyc/block);
    - PPU_PIPE_DRAIN_CYC = 3: 3-stage fused PPU pipeline drain.

    `per_channel` defaults to `False` so existing call sites omitting it stay backward-compatible.
    """
    preload = (2 * n_tiles if bias_en else 0) + (2 * n_tiles if per_channel else 0)
    return preload + m_tiles * n_tiles * 16 + PPU_PIPE_DRAIN_CYC


def estimate_t_aux_fix(
    n_tiles: int,
    axi_bytes_per_cyc: int,
    bias_en: bool = False,
    per_channel: bool = False,
) -> int:
    """Estimated TMA_LD cycles for fixed per-channel auxiliary tables (INT32 bias, UINT16 scale, INT16 zp).

    Per 16-ch output tile (`n_t`): bias = 64 B (1 burst), scale = 32 B (1 burst), zp = 32 B (1 burst).
    Scale and ZP are distinct tables so each incurs `AXI_STARTUP_CYC = 16` (`3.2b_scheduler_l1_lld.md` §3.2.2).
    """
    cyc = 0
    if bias_en:
        cyc += estimate_t_tma_ld(64 * n_tiles, axi_bytes_per_cyc)
    if per_channel:
        cyc += 2 * estimate_t_tma_ld(32 * n_tiles, axi_bytes_per_cyc)
    return cyc


def estimate_ii_aux(
    m_tiles: int,
    n_tiles: int,
    k_chunks: int,
    axi_bytes_per_cyc: int,
    *,
    bias_en: bool = False,
    per_channel: bool = False,
    res_add_en: bool = False,
    loop_order: str = "MN",
) -> int:
    """Closed-form `II_aux` auxiliary TMA_LD bottleneck lower bound (`p1_ca_model_lld.md` Appendix C.2).

    Hardware has a single off-chip read pipe (`Pipe 0: TMA_LD`) and no dedicated 6th auxiliary pipe:
    - `k_chunks == 1`: `II_aux = T_aux_step` (serialized into `T_ld_step = T_stream + T_aux_step`,
      serving as an independent safety lower bound; under `"NM"` order fixed bias/scale/zp stay stationary
      in BG3 so `T_aux_step = T_aux_res` only, whereas under `"MN"` order `T_aux_step = T_aux_fix + T_aux_res`).
    - `k_chunks >= 2`: `II_aux = T_aux_fix + T_aux_res` (cross-tile auxiliary prefetch overlapped with
      `T_kloop` which loads only A + B).
    """
    if k_chunks < 1:
        raise ValueError(f"k_chunks must be >= 1, got {k_chunks}")
    if loop_order not in ("MN", "NM"):
        raise ValueError(f"loop_order must be 'MN' or 'NM', got {loop_order!r}")
    t_aux_fix = estimate_t_aux_fix(n_tiles, axi_bytes_per_cyc, bias_en=bias_en, per_channel=per_channel)
    t_aux_res = estimate_t_tma_ld((m_tiles * M0) * (n_tiles * N0), axi_bytes_per_cyc) if res_add_en else 0
    if k_chunks == 1 and loop_order == "NM":
        return t_aux_res
    return t_aux_fix + t_aux_res


def estimate_t_vec(num_elements: int, passes: int = 1) -> int:
    """Estimated 16-lane Vector ALU cycles for `num_elements` over `passes` sweeps."""
    if num_elements <= 0:
        return 0
    return passes * ceil_div(num_elements, VEC_LANE_WIDTH) + 4
