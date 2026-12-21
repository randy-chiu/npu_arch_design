"""Base classes, 5-item OpFamily white-box contracts, TacticPool, TensorBinding parser & CSR packers.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §1.3, §3.3, §3.4, §3.5
Contracts: sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc

Strictly consumes frozen `sw.compiler.ir.schedule_ir.TileSpec` and `TensorBinding`
(never modifies `sw/compiler/ir/*`).
All constants derived from frozen `sw.compiler.ir.npu_isa_v1` & `npu_sku_params`.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sw.common.hw_cost_primitives import next_pow2, pp_span
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, ENUMS, ONCHIP_ADDR_MAP, PipeId
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.schedule_ir import ACC_BANK_BYTES, TensorBinding, TileSpec
from .tactic_cost_cache import TacticCostCache

M0 = COMMON_PARAMS["M0"]
K0 = COMMON_PARAMS["K0"]
N0 = COMMON_PARAMS["N0"]
L1_LINE_BYTES = COMMON_PARAMS["L1_LINE_BYTES"]
AGU_ALIAS_BASE = ONCHIP_ADDR_MAP["AGU_ALIAS_BASE"]
SCALAR_BASE = ONCHIP_ADDR_MAP["SCALAR_BASE"]
ACC_BANK0_BASE = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
ACC_BANK1_BASE = ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def align_up(a: int, m: int) -> int:
    return ((a + m - 1) // m) * m


def agu_alias(slot: int) -> int:
    if not (0 <= slot < COMMON_PARAMS["AGU_SLOTS"]):
        raise KernelValidationError("E_KRN_AGU_INVALID", f"AGU slot out of range: {slot}")
    return AGU_ALIAS_BASE + slot


class KernelValidationError(ValueError):
    """Typed validation error with stable machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class KernelOp:
    """Symbolic instruction emitted by 3.1 kernels and lowered by 3.2c codegen."""

    mnemonic: str
    flags: Dict[str, int] = field(default_factory=dict)
    dst: int = 0
    src0: int = 0
    src1: int = 0
    imm48: int = 0
    csr_id: Optional[int] = None
    comment: str = ""


@dataclass(frozen=True)
class QuantCsrParams:
    scale_is_fp16: int = 0
    gran: int = 0  # 0=PerTensor, 1=PerChannel
    shift_amt: int = 0
    scale_or_l1: int = 1
    zp_or_l1: int = 0


@dataclass(frozen=True)
class PostOpCsrParams:
    res_add_en: int = 0
    round_mode: int = ENUMS["round_mode"]["RNE"]
    act_type: int = ENUMS["act_type"]["NONE"]
    clamp_max: int = 127
    clamp_min: int = -128


@dataclass(frozen=True)
class KernelExtraConfig:
    sku_l1_kb: int
    m_valid: int
    n_valid: int
    k_last_valid: int
    ext_offsets: Dict[str, int]
    ext_strides_b: Dict[str, int]
    k_step_ext_a_b: int
    k_step_ext_b_b: int
    quant_cfg: QuantCsrParams
    postop_cfg: PostOpCsrParams
    events: Dict[str, int]
    act_zp: int = 0
    out_to_ddr: bool = True
    a_in_l1: bool = False
    b_in_l1: bool = False
    res_in_l1: bool = False
    bias_in_l1: bool = False
    quant_l1_loaded: bool = False
    relu_zp: int = 0
    vec_loop_lvl: int = 0
    k_loop_lvl: int = 0
    tensor_bindings: Dict[str, TensorBinding] = field(default_factory=dict)

    @classmethod
    def from_tile_spec(cls, spec: TileSpec) -> "KernelExtraConfig":
        ex: Dict[str, Any] = dict(spec.extra) if spec.extra else {}
        sku_l1_kb = int(ex.get("sku_l1_kb", 256))
        m_valid = int(ex.get("m_valid", spec.m_tile))
        n_valid = int(ex.get("n_valid", spec.n_tile))
        k_last_valid = int(ex.get("k_last_valid", spec.k_tile))

        tb_map: Dict[str, TensorBinding] = {}
        for tb in spec.tensor_bindings:
            tb.validate()
            tb_map[tb.name] = tb

        ext_offsets = {k: int(v) for k, v in ex.get("ext_offsets", {}).items()}
        for name, tb in tb_map.items():
            if tb.loc == "DDR" and name not in ext_offsets:
                ext_offsets[name] = int(tb.addr)
        ext_strides_b = {k: int(v) for k, v in ex.get("ext_strides_b", {}).items()}

        k_tiles = ceil_div(spec.k_tile, K0) if spec.k_tile > 0 else 1
        n_tiles = ceil_div(spec.n_tile, N0) if spec.n_tile > 0 else 1
        k_step_ext_a_b = int(ex.get("k_step_ext_a_b", spec.k_tile))
        k_step_ext_b_b = int(ex.get("k_step_ext_b_b", k_tiles * n_tiles * 128))

        qraw = ex.get("quant_cfg", {})
        if isinstance(qraw, QuantCsrParams):
            quant_cfg = qraw
        else:
            quant_cfg = QuantCsrParams(
                scale_is_fp16=int(qraw.get("scale_is_fp16", 0)),
                gran=int(qraw.get("gran", 0)),
                shift_amt=int(qraw.get("shift_amt", 0)),
                scale_or_l1=int(qraw.get("scale_or_l1", 1)),
                zp_or_l1=int(qraw.get("zp_or_l1", 0)),
            )

        praw = ex.get("postop_cfg", {})
        if isinstance(praw, PostOpCsrParams):
            postop_cfg = praw
        else:
            postop_cfg = PostOpCsrParams(
                res_add_en=int(praw.get("res_add_en", int(spec.res_add_en))),
                round_mode=int(praw.get("round_mode", ENUMS["round_mode"]["RNE"])),
                act_type=int(praw.get("act_type", ENUMS["act_type"]["NONE"])),
                clamp_max=int(praw.get("clamp_max", 127)),
                clamp_min=int(praw.get("clamp_min", -128)),
            )

        default_events: Dict[str, int]
        if spec.op_kind == "gemm_int8":
            default_events = {
                "tma_to_mxu": 0,
                "mxu_to_tma": 1,
                "mxu_to_ppu": 2,
                "ppu_to_st": 3,
                "tma_to_ppu": 4,
            }
        else:
            # VEC kernels use dedicated slots so every event slot has exactly ONE producer pipe and
            # ONE consumer pipe across the whole program (required for exact FIFO token matching).
            default_events = {"tma_to_vec": 5, "vec_to_st": 13}

        events_raw = ex.get("events", default_events)
        events = {str(k): int(v) for k, v in events_raw.items()}

        # Unified TensorBinding precedence: resolve residency & writeback from spec.tensor_bindings
        # first, falling back to legacy extra switches only when a tensor is absent from tensor_bindings.
        a_in_l1 = bool(tb_map["a"].already_loaded) if "a" in tb_map else bool(ex.get("a_in_l1", False))
        b_in_l1 = bool(tb_map["b"].already_loaded) if "b" in tb_map else bool(ex.get("b_in_l1", False))
        bias_in_l1 = bool(tb_map["bias"].already_loaded) if "bias" in tb_map else bool(ex.get("bias_in_l1", False))
        res_in_l1 = bool(tb_map["res"].already_loaded) if "res" in tb_map else bool(ex.get("res_in_l1", False))
        if "scale" in tb_map and "zp" in tb_map:
            quant_l1_loaded = bool(tb_map["scale"].already_loaded and tb_map["zp"].already_loaded)
        elif "scale" in tb_map:
            quant_l1_loaded = bool(tb_map["scale"].already_loaded)
        elif "zp" in tb_map:
            quant_l1_loaded = bool(tb_map["zp"].already_loaded)
        else:
            quant_l1_loaded = bool(ex.get("quant_l1_loaded", False))
        out_to_ddr = (not bool(tb_map["out"].keep_in_l1)) if "out" in tb_map else bool(ex.get("out_to_ddr", True))

        return cls(
            sku_l1_kb=sku_l1_kb,
            m_valid=m_valid,
            n_valid=n_valid,
            k_last_valid=k_last_valid,
            ext_offsets=ext_offsets,
            ext_strides_b=ext_strides_b,
            k_step_ext_a_b=k_step_ext_a_b,
            k_step_ext_b_b=k_step_ext_b_b,
            quant_cfg=quant_cfg,
            postop_cfg=postop_cfg,
            events=events,
            act_zp=int(ex.get("act_zp", 0)),
            out_to_ddr=out_to_ddr,
            a_in_l1=a_in_l1,
            b_in_l1=b_in_l1,
            res_in_l1=res_in_l1,
            bias_in_l1=bias_in_l1,
            quant_l1_loaded=quant_l1_loaded,
            relu_zp=int(ex.get("relu_zp", 0)),
            vec_loop_lvl=int(ex.get("vec_loop_lvl", 0)),
            k_loop_lvl=int(ex.get("k_loop_lvl", 0)),
            tensor_bindings=tb_map,
        )


# ── Pure CSR 48-bit Payload Packers (aligned 1:1 with npu_isa_v1.md §3.4) ──

def pack_csr_quant(q: QuantCsrParams) -> int:
    return (
        ((q.scale_is_fp16 & 0x1) << 42)
        | ((q.gran & 0x3) << 40)
        | ((q.shift_amt & 0xFF) << 32)
        | ((q.scale_or_l1 & 0xFFFF) << 16)
        | (q.zp_or_l1 & 0xFFFF)
    )


def pack_csr_postop(p: PostOpCsrParams) -> int:
    return (
        ((p.res_add_en & 0x1) << 37)
        | ((p.round_mode & 0x3) << 35)
        | ((p.act_type & 0x7) << 32)
        | ((p.clamp_max & 0xFFFF) << 16)
        | (p.clamp_min & 0xFFFF)
    )


def pack_csr_tma_stride(ext_stride_b: int, l1_stride_lines: int) -> int:
    return ((ext_stride_b & 0xFFFF_FFFF) << 16) | (l1_stride_lines & 0xFFFF)


def pack_csr_tma_shape(rows: int, row_bytes: int, pad_val: int = 0) -> int:
    return ((rows & 0xFFFF) << 32) | ((row_bytes & 0xFFFF) << 16) | (pad_val & 0xFFFF)


def pack_csr_tma_ld_attr(ld_dtype: int, sparse_24_en: int = 0) -> int:
    return ((sparse_24_en & 0x1) << 4) | (ld_dtype & 0xF)


def pack_csr_tma_st_attr(st_dtype: int) -> int:
    return st_dtype & 0xF


def pack_csr_mxu_shape(
    m_tiles: int,
    n_tiles: int,
    k_tiles: int,
    wgt_dtype: int,
    gemv_fold: int = 0,
    sparse: int = 0,
) -> int:
    return (
        ((sparse & 0x1) << 47)
        | ((gemv_fold & 0x1) << 46)
        | ((wgt_dtype & 0xF) << 42)
        | ((m_tiles & 0x3FFF) << 28)
        | ((n_tiles & 0x3FFF) << 14)
        | (k_tiles & 0x3FFF)
    )


def pack_csr_ppu_attr(
    res_l1_addr: int,
    dst_stride: int,
    res_dtype: int,
    postop_id: int,
    quant_id: int,
) -> int:
    return (
        ((res_l1_addr & 0xFFFF) << 32)
        | ((dst_stride & 0xFFFF) << 16)
        | ((res_dtype & 0xF) << 12)
        | ((postop_id & 0x3) << 2)
        | (quant_id & 0x3)
    )


def pack_csr_vec_shape(
    rows: int,
    vec_len: int,
    row_stride_lines: int,
    row_bcast_en: int = 0,
) -> int:
    return (
        ((row_bcast_en & 0x1) << 47)
        | ((rows & 0x7FFF) << 32)
        | ((vec_len & 0xFFFF) << 16)
        | (row_stride_lines & 0xFFFF)
    )


# ── Symbolic KernelOp Builders ──

def cfg_seti(csr_id: int, imm48: int, comment: str = "") -> KernelOp:
    return KernelOp(
        mnemonic="CFG_SETI",
        flags={"csr_id": int(csr_id)},
        imm48=imm48 & 0xFFFF_FFFF_FFFF,
        csr_id=int(csr_id),
        comment=comment,
    )


def set_event(src_pipe: int, event_mask: int, comment: str = "") -> KernelOp:
    return KernelOp(
        mnemonic="SET_EVENT",
        flags={"src_pipe_id": int(src_pipe)},
        dst=event_mask & 0xFFFF,
        comment=comment,
    )


def wait_event(dst_pipe: int, event_mask: int, consume: int = 1, comment: str = "") -> KernelOp:
    return KernelOp(
        mnemonic="WAIT_EVENT",
        flags={"dst_pipe_id": int(dst_pipe), "consume_en": int(consume) & 1},
        dst=event_mask & 0xFFFF,
        comment=comment,
    )


def loop_begin(lvl: int, count: int, end_pc_off: int, dyn_sreg_cnt: int = 0, comment: str = "") -> KernelOp:
    return KernelOp(
        mnemonic="LOOP_BEGIN",
        flags={"lvl": int(lvl) & 0x3, "dyn_sreg_cnt": int(dyn_sreg_cnt) & 1},
        dst=count & 0xFFFF,
        src0=end_pc_off & 0xFFFF,
        comment=comment,
    )


def loop_end(lvl: int, agu_update_mask: int, comment: str = "") -> KernelOp:
    return KernelOp(
        mnemonic="LOOP_END",
        flags={"lvl": int(lvl) & 0x3},
        dst=agu_update_mask & 0xFF,
        comment=comment,
    )


def agu_init_l1(
    slot: int,
    init_l1: int,
    pp_xor: int = 0,
    pp_lvl_mask: int = 0,
    reset_on_exit: int = 0,
    reset_lvl: int = 0,
    comment: str = "",
) -> KernelOp:
    return KernelOp(
        mnemonic="AGU_INIT",
        flags={"slot": slot & 0x7, "mode": 1, "reset_on_exit": reset_on_exit & 1},
        dst=pp_xor & 0xFFFF,
        src0=init_l1 & 0xFFFF,
        src1=((reset_lvl & 0x3) << 4) | (pp_lvl_mask & 0xF),
        comment=comment,
    )


def agu_init_ext(
    slot: int,
    init_ext: int,
    reset_on_exit: int = 0,
    reset_lvl: int = 0,
    comment: str = "",
) -> KernelOp:
    return KernelOp(
        mnemonic="AGU_INIT",
        flags={"slot": slot & 0x7, "mode": 0, "reset_on_exit": reset_on_exit & 1},
        dst=(init_ext >> 16) & 0xFFFF,
        src0=init_ext & 0xFFFF,
        src1=(reset_lvl & 0x3) << 4,
        comment=comment,
    )


def agu_step(slot: int, lvl: int, signed_step: int, comment: str = "") -> KernelOp:
    step_u32 = signed_step & 0xFFFF_FFFF
    return KernelOp(
        mnemonic="AGU_STEP",
        flags={"slot": slot & 0x7, "lvl": lvl & 0x3},
        dst=(step_u32 >> 16) & 0xFFFF,
        src0=step_u32 & 0xFFFF,
        comment=comment,
    )


def movi(sreg_dst: int, imm32: int, is_fp16_low: int = 0, comment: str = "") -> KernelOp:
    u32 = imm32 & 0xFFFF_FFFF
    return KernelOp(
        mnemonic="MOVI",
        flags={"is_fp16_low": is_fp16_low & 1},
        dst=sreg_dst & 0xFFFF,
        src0=0 if is_fp16_low else ((u32 >> 16) & 0xFFFF),
        src1=u32 & 0xFFFF,
        comment=comment,
    )


def tma_load_2d_lit(
    base_id: int, l1_dst: int, ext_off32: int, zero_pad_en: int = 0, comment: str = ""
) -> KernelOp:
    return KernelOp(
        mnemonic="TMA_LOAD_2D",
        flags={"base_id": base_id & 0x7, "use_agu_ext": 0, "bcast_en": 0, "zero_pad_en": zero_pad_en & 1},
        dst=l1_dst & 0xFFFF,
        src0=(ext_off32 >> 16) & 0xFFFF,
        src1=ext_off32 & 0xFFFF,
        comment=comment,
    )


def tma_load_2d_agu(
    base_id: int, l1_dst_or_agu: int, agu_ext_alias: int, zero_pad_en: int = 0, comment: str = ""
) -> KernelOp:
    return KernelOp(
        mnemonic="TMA_LOAD_2D",
        flags={"base_id": base_id & 0x7, "use_agu_ext": 1, "bcast_en": 0, "zero_pad_en": zero_pad_en & 1},
        dst=l1_dst_or_agu & 0xFFFF,
        src0=agu_ext_alias & 0xFFFF,
        src1=0,
        comment=comment,
    )


def tma_store_2d_lit(
    base_id: int, ext_off32: int, l1_src: int, clip_en: int = 0, comment: str = ""
) -> KernelOp:
    """Normative ISA §5.17: use_agu_ext=0 -> {DST, SRC0}=ext_off32, SRC1=l1_src."""
    return KernelOp(
        mnemonic="TMA_STORE_2D",
        flags={"base_id": base_id & 0x7, "use_agu_ext": 0, "clip_en": clip_en & 1},
        dst=(ext_off32 >> 16) & 0xFFFF,
        src0=ext_off32 & 0xFFFF,
        src1=l1_src & 0xFFFF,
        comment=comment,
    )


def mxu_gemm(
    acc_dst: int,
    l1_a: int,
    l1_b: int,
    act_dtype: int = DType.INT8,
    acc_en: int = 0,
    wgt_same_as_act: int = 1,
    comment: str = "",
) -> KernelOp:
    return KernelOp(
        mnemonic="MXU_GEMM",
        flags={
            "act_dtype": int(act_dtype) & 0xF,
            "acc_en": int(acc_en) & 1,
            "wgt_same_as_act": int(wgt_same_as_act) & 1,
        },
        dst=acc_dst & 0xFFFF,
        src0=l1_a & 0xFFFF,
        src1=l1_b & 0xFFFF,
        comment=comment,
    )


def ppu_store(
    dst: int,
    acc_src: int,
    bias_l1: int = 0,
    out_dtype: int = DType.INT8,
    bias_en: int = 0,
    acc_is_fp32: int = 0,
    comment: str = "",
) -> KernelOp:
    return KernelOp(
        mnemonic="PPU_STORE",
        flags={
            "out_dtype": int(out_dtype) & 0xF,
            "bias_en": int(bias_en) & 1,
            "acc_is_fp32": int(acc_is_fp32) & 1,
        },
        dst=dst & 0xFFFF,
        src0=acc_src & 0xFFFF,
        src1=(bias_l1 & 0xFFFF) if bias_en else 0,
        comment=comment,
    )


def vec_add(
    dst: int,
    src0: int,
    src1: int,
    dtype: int = DType.INT8,
    src1_scalar: int = 0,
    sat_en: int = 1,
    comment: str = "",
) -> KernelOp:
    return KernelOp(
        mnemonic="VEC_ADD",
        flags={"dtype": int(dtype) & 0xF, "src1_scalar": src1_scalar & 1, "sat_en": sat_en & 1},
        dst=dst & 0xFFFF,
        src0=src0 & 0xFFFF,
        src1=src1 & 0xFFFF,
        comment=comment,
    )


def vec_max(
    dst: int,
    src0: int,
    src1: int,
    dtype: int = DType.INT8,
    src1_scalar: int = 1,
    comment: str = "",
) -> KernelOp:
    return KernelOp(
        mnemonic="VEC_MAX",
        flags={"dtype": int(dtype) & 0xF, "src1_scalar": src1_scalar & 1},
        dst=dst & 0xFFFF,
        src0=src0 & 0xFFFF,
        src1=src1 & 0xFFFF,
        comment=comment,
    )


def halt_op(notify_host: int = 1, completion_code: int = 0, comment: str = "HALT") -> KernelOp:
    return KernelOp(
        mnemonic="HALT",
        flags={"notify_host": notify_host & 1},
        dst=completion_code & 0xFFFF,
        comment=comment,
    )


# ── 5-Item White-Box Contracts & Two-Tier TacticPool (DEC-I2-KRN-SCHED-BOUNDARY) ──


@dataclass(frozen=True)
class OpTrait:
    """Contract (1): Geometric axis dependencies, reduction mode, ACC usage & rank support."""

    op_kind: str
    axis_dependencies: Dict[str, str]
    splittable_axes: Tuple[str, ...]
    reduction_axes: Tuple[str, ...] = ()
    online_reduction_mode: str = "none"  # "none" | "1-pass" | "2-pass" | "1-pass-or-2-pass"
    uses_acc: bool = False
    supported_ranks: Tuple[int, ...] = (2,)
    cascadable_in: bool = True
    cascadable_out: bool = True


@dataclass(frozen=True)
class LayoutDtypeSpec:
    """Contract (2): Tensor layouts, supported (act, wgt, out) dtypes & weight packing metadata."""

    input_layouts: Dict[str, str]
    output_layout: str
    supported_dtypes: Tuple[Tuple[str, str, str], ...]
    weight_pack_format: str = "NONE"
    has_weight_packer: bool = False


@dataclass(frozen=True)
class BufferDemand:
    """Per-tensor L1 line demand and recommended Bank Group."""

    lines: int
    bank_group: int
    double_buffered: bool = False
    effective_lines: int = 0


@dataclass(frozen=True)
class ResourceDemand:
    """Contract (3): Complete on-chip resource demand (L1 per role/BG, ACC, LUT, AGU, SRF, Events)."""

    l1_buffers: Dict[str, BufferDemand]
    l1_total_lines: int
    l1_bg_lines: Tuple[int, int, int, int]
    uses_acc: bool
    acc_banks: int
    acc_bytes: int
    lut_bytes: int
    agu_slots: int
    srf_regs: int
    event_slots: Tuple[int, ...]
    hw_loop_levels: int


@dataclass(frozen=True)
class TacticEnv:
    """Scheduling query environment passed from 3.2b to 3.1 query_tactics()."""

    sku_name: str
    sku_params: Dict[str, Any]
    m_total: int
    k_total: int
    n_total: int
    act_dtype: str = "INT8"
    wgt_dtype: str = "INT8"
    out_dtype: str = "INT8"
    bias_en: bool = False
    res_add_en: bool = False
    per_channel: bool = False
    cascade_in_l1: bool = False
    cascade_out_l1: bool = False
    relu_zp: int = 0

    @property
    def shape_key(self) -> str:
        return f"{self.m_total}x{self.k_total}x{self.n_total}"


@dataclass(frozen=True)
class PipeCycleBreakdown:
    """5-pipe cycle breakdown from Level-1 hw_cost_primitives or Level-2 CA cache."""

    t_tma_ld: int
    t_mxu: int
    t_ppu: int
    t_vec: int
    t_tma_st: int
    total_cycles: int
    cost_source: str = "analytical"  # "analytical" | "ca_cache"


@dataclass(frozen=True)
class TacticProposal:
    """Contract (4) output: candidate tiling, loop order, L1 demand, TensorBindings & 5-pipe cost."""

    op_kind: str
    tactic_id: str
    tier: int  # 1 = Tier-1 Fallback, 2 = Tier-2 Specialized
    m_tile: int
    k_tile: int
    n_tile: int
    m_chunks: int
    k_chunks: int
    n_chunks: int
    loop_order: str
    inter_tile_pp: bool
    resources: ResourceDemand
    expected_bindings: Tuple[TensorBinding, ...]
    pipe_cycles: PipeCycleBreakdown
    ddr_read_bytes: int
    est_mfu: float
    notes: str = ""


@dataclass(frozen=True)
class FusionShardingSpec:
    """Contract (5): PPU epilogue absorption capabilities and multi-core sharding modes."""

    ppu_fusable_epilogues: Tuple[str, ...]
    ppu_epilogue_order: Tuple[str, ...]
    supported_sharding_modes: Tuple[str, ...]
    requires_cross_core_reduce: bool = False


TacticGenerator = Callable[[TacticEnv, Optional[TacticCostCache]], List[TacticProposal]]


def make_resource_demand(
    l1_buffers: Dict[str, BufferDemand],
    *,
    uses_acc: bool,
    acc_banks: int,
    acc_bytes: int,
    lut_bytes: int = 0,
    agu_slots: int = 0,
    srf_regs: int = 0,
    event_slots: Tuple[int, ...] = (),
    hw_loop_levels: int = 0,
) -> ResourceDemand:
    """Build a normalized ResourceDemand with per-BG totals and effective ping-pong line counts."""
    norm_bufs: Dict[str, BufferDemand] = {}
    bg_totals = [0, 0, 0, 0]
    for name, bd in l1_buffers.items():
        eff = bd.effective_lines if bd.effective_lines > 0 else (pp_span(bd.lines) if bd.double_buffered else bd.lines)
        norm_bufs[name] = BufferDemand(
            lines=bd.lines,
            bank_group=bd.bank_group,
            double_buffered=bd.double_buffered,
            effective_lines=eff,
        )
        bg_totals[bd.bank_group % 4] += eff
    return ResourceDemand(
        l1_buffers=norm_bufs,
        l1_total_lines=sum(bg_totals),
        l1_bg_lines=(bg_totals[0], bg_totals[1], bg_totals[2], bg_totals[3]),
        uses_acc=uses_acc,
        acc_banks=acc_banks,
        acc_bytes=acc_bytes,
        lut_bytes=lut_bytes,
        agu_slots=agu_slots,
        srf_regs=srf_regs,
        event_slots=event_slots,
        hw_loop_levels=hw_loop_levels,
    )


class TacticPool:
    """Two-tier strategy pool (Tier-1 fallback + Tier-2 zero-intrusion @register_tactic plugins)."""

    def __init__(self) -> None:
        self._entries: Dict[str, Dict[str, Tuple[int, TacticGenerator]]] = {}

    def register_fn(self, op_kind: str, tactic_id: str, fn: TacticGenerator, *, tier: int = 2) -> None:
        if tier not in (1, 2):
            raise ValueError(f"Tactic tier must be 1 or 2, got {tier}")
        self._entries.setdefault(op_kind, {})[tactic_id] = (tier, fn)

    def register(
        self, op_kind: str, tactic_id: str, *, tier: int = 2
    ) -> Callable[[TacticGenerator], TacticGenerator]:
        def _decorator(fn: TacticGenerator) -> TacticGenerator:
            self.register_fn(op_kind, tactic_id, fn, tier=tier)
            return fn

        return _decorator

    def unregister(self, op_kind: str, tactic_id: str) -> None:
        bucket = self._entries.get(op_kind)
        if bucket is not None:
            bucket.pop(tactic_id, None)

    def list_tactics(self, op_kind: str) -> Tuple[str, ...]:
        bucket = self._entries.get(op_kind, {})
        return tuple(sorted(bucket.keys()))

    def query(
        self,
        op_kind: str,
        env: TacticEnv,
        cost_cache: Optional[TacticCostCache] = None,
    ) -> List[TacticProposal]:
        bucket = self._entries.get(op_kind, {})
        proposals: List[TacticProposal] = []
        # Deterministic evaluation order: Tier-1 first, then Tier-2 sorted by tactic_id
        for tactic_id, (_tier, fn) in sorted(bucket.items(), key=lambda kv: (kv[1][0], kv[0])):
            for prop in fn(env, cost_cache):
                if cost_cache is not None and prop.pipe_cycles.cost_source != "ca_cache":
                    hit = cost_cache.get(env.sku_name, op_kind, prop.tactic_id, env.shape_key)
                    if hit is not None:
                        updated_pipe = replace(
                            prop.pipe_cycles,
                            total_cycles=hit.ca_cycles,
                            cost_source="ca_cache",
                        )
                        updated_mfu = hit.est_mfu if hit.est_mfu > 0.0 else prop.est_mfu
                        prop = replace(prop, pipe_cycles=updated_pipe, est_mfu=updated_mfu)
                proposals.append(prop)
        proposals.sort(
            key=lambda p: (
                p.pipe_cycles.total_cycles,
                p.ddr_read_bytes,
                -(p.m_tile * p.n_tile),
                -p.k_tile,
                0 if p.loop_order == "MN" else 1,
                p.tier,
                p.tactic_id,
            )
        )
        return proposals


TACTIC_POOL = TacticPool()


def register_tactic(
    op_kind: str, tactic_id: str, *, tier: int = 2
) -> Callable[[TacticGenerator], TacticGenerator]:
    """Zero-intrusion decorator for registering Tier-1/Tier-2 strategies into global TACTIC_POOL."""
    return TACTIC_POOL.register(op_kind, tactic_id, tier=tier)


class OpFamily(ABC):
    """5-Item White-Box Contract interface exposed by every 3.1 operator family to 3.2b/3.2c."""

    op_kind: str

    @abstractmethod
    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        ...

    @abstractmethod
    def layout_dtype(self) -> LayoutDtypeSpec:
        ...

    def pack_weights(
        self,
        w_q: Sequence[int],
        *,
        k_total: int,
        n_total: int,
        k_tile: int,
        n_tile: int,
        k_chunks: int,
        n_chunks: int,
    ) -> bytes:
        raise KernelValidationError(
            "E_KRN_UNSUPPORTED_OP",
            f"OpFamily {self.op_kind!r} does not define a weight packing callback",
        )

    @abstractmethod
    def resources(
        self,
        m_tile: int,
        k_tile: int,
        n_tile: int,
        *,
        k_chunks: int = 1,
        bias_en: bool = False,
        res_add_en: bool = False,
        per_channel: bool = False,
        double_buf: bool = False,
        m_valid: Optional[int] = None,
        n_valid: Optional[int] = None,
        relu_zp: int = 0,
    ) -> ResourceDemand:
        ...

    def query_tactics(
        self,
        env: TacticEnv,
        cost_cache: Optional[TacticCostCache] = None,
    ) -> List[TacticProposal]:
        return TACTIC_POOL.query(self.op_kind, env, cost_cache=cost_cache)

    @abstractmethod
    def fusion_sharding(self) -> FusionShardingSpec:
        ...

    @abstractmethod
    def emit_ops(self, spec: TileSpec) -> List[KernelOp]:
        ...


class MicroKernelTemplate(OpFamily):
    """Abstract base class for all 3.1 micro-kernel templates (implements OpFamily + TileSpec validate)."""

    op_kind: str

    def emit_ops(self, spec: TileSpec) -> List[KernelOp]:
        return self.emit(spec)

    def validate(self, spec: TileSpec) -> KernelExtraConfig:
        if spec.op_kind != self.op_kind:
            raise KernelValidationError(
                "E_KRN_UNSUPPORTED_OP",
                f"Template {self.op_kind!r} cannot emit op_kind={spec.op_kind!r}",
            )
        if spec.act_dtype != "INT8" or spec.wgt_dtype != "INT8" or spec.out_dtype != "INT8":
            raise KernelValidationError(
                "E_KRN_DTYPE_UNSUPPORTED",
                f"Iter-1 P1 supports INT8 only, got ({spec.act_dtype}, {spec.wgt_dtype}, {spec.out_dtype})",
            )
        if spec.m_tile <= 0 or spec.n_tile <= 0 or spec.k_tile <= 0 or spec.k_chunks <= 0:
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID",
                f"Non-positive tile dims: m={spec.m_tile}, n={spec.n_tile}, k={spec.k_tile}, k_chunks={spec.k_chunks}",
            )

        cfg = KernelExtraConfig.from_tile_spec(spec)
        if not (1 <= cfg.m_valid <= spec.m_tile):
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID", f"m_valid={cfg.m_valid} out of [1, {spec.m_tile}]"
            )
        if not (1 <= cfg.n_valid <= spec.n_tile):
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID", f"n_valid={cfg.n_valid} out of [1, {spec.n_tile}]"
            )
        if not (1 <= cfg.k_last_valid <= spec.k_tile):
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID", f"k_last_valid={cfg.k_last_valid} out of [1, {spec.k_tile}]"
            )
        if cfg.sku_l1_kb <= 0 or (cfg.sku_l1_kb * 1024) % L1_LINE_BYTES != 0:
            raise KernelValidationError("E_KRN_L1_OOB_OR_OVERLAP", f"Invalid sku_l1_kb={cfg.sku_l1_kb}")
        l1_max_lines = (cfg.sku_l1_kb * 1024) // L1_LINE_BYTES

        # ACC capacity & bank check applies ONLY to ACC-consuming ops (GEMM/Conv/MatMul),
        # never to pure VEC ops (Add/Sub/Mul/Relu/Softmax/RMSNorm) that bypass ACC SRAM.
        if spec.uses_acc():
            if spec.acc_bank_id not in (0, 1):
                raise KernelValidationError("E_KRN_ACC_OOB", f"acc_bank_id={spec.acc_bank_id} not in {{0,1}}")
            acc_bytes = math.ceil(spec.m_tile / M0) * math.ceil(spec.n_tile / N0) * M0 * N0 * 4
            if acc_bytes > ACC_BANK_BYTES:
                raise KernelValidationError(
                    "E_KRN_ACC_OOB",
                    f"ACC tile {spec.m_tile}x{spec.n_tile} needs {acc_bytes}B > {ACC_BANK_BYTES}B",
                )

        # pp_xor power-of-two guard + frozen TileSpec L1 overlap/OOB validation
        for bname, sl in spec.l1_bufs.items():
            if sl.pp_xor < 0 or (sl.pp_xor > 0 and (sl.pp_xor & (sl.pp_xor - 1)) != 0):
                raise KernelValidationError(
                    "E_KRN_L1_OOB_OR_OVERLAP",
                    f"L1Slice {bname!r} pp_xor={sl.pp_xor:#x} is not a power of 2",
                )
        try:
            spec.validate(l1_max_lines=l1_max_lines)
        except ValueError as exc:
            raise KernelValidationError("E_KRN_L1_OOB_OR_OVERLAP", str(exc)) from exc

        # External base IDs
        for name, bid in spec.ext_base_ids.items():
            if not (0 <= bid < COMMON_PARAMS["EXT_BASE_SLOTS"]):
                raise KernelValidationError(
                    "E_KRN_EXT_BASE_INVALID", f"ext_base_ids[{name!r}]={bid} out of 0..7"
                )

        # Event slots: range & uniqueness
        seen_evts = set()
        for ename, eslot in cfg.events.items():
            if not (0 <= eslot < COMMON_PARAMS["EVENT_SLOTS"]):
                raise KernelValidationError(
                    "E_KRN_EVENT_INVALID", f"Event {ename!r} slot={eslot} out of 0..15"
                )
            if eslot in seen_evts:
                raise KernelValidationError(
                    "E_KRN_EVENT_INVALID", f"Duplicate event slot {eslot} for {ename!r}"
                )
            seen_evts.add(eslot)

        # AGU slots: range & uniqueness
        seen_agus = set()
        for aslot in spec.agu_slots:
            if not (0 <= aslot < COMMON_PARAMS["AGU_SLOTS"]):
                raise KernelValidationError("E_KRN_AGU_INVALID", f"AGU slot {aslot} out of 0..7")
            if aslot in seen_agus:
                raise KernelValidationError("E_KRN_AGU_INVALID", f"Duplicate AGU slot {aslot}")
            seen_agus.add(aslot)

        self._validate_specific(spec, cfg)
        return cfg

    @abstractmethod
    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        ...

    @abstractmethod
    def emit(self, spec: TileSpec) -> List[KernelOp]:
        ...
