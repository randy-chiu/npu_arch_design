"""Base classes, 5-item OpFamily white-box contracts (re-exported from op_contract), TensorBinding parser & CSR packers.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §2.2, §3.1, §3.2, §3.3, §4.4, §4.5, §4.6, §4.7, §4.8, §4.9
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/common/shape_key.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc

Strictly consumes frozen `sw.compiler.ir.op_contract` and `sw.compiler.ir.schedule_ir`
(never modifies `sw/compiler/ir/*`).
All constants derived from frozen `sw.compiler.ir.npu_isa_v1` & `npu_sku_params`.
"""
from __future__ import annotations

import math
import struct
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sw.common.shape_key import canonical_op_kind
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, ENUMS, ONCHIP_ADDR_MAP, PipeId
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.op_contract import (
    TACTIC_POOL,
    VALID_ROLE_DIRECTIONS,
    VALID_SYNC_ANCHOR_KINDS,
    VALID_SYNC_ANCHOR_PIPES,
    BufferDemand,
    CostCacheProtocol,
    FusionShardingSpec,
    KernelSegment,
    KernelValidationError,
    LayoutDtypeSpec,
    OpFamily,
    OpTrait,
    PipeCycleBreakdown,
    ResourceDemand,
    SyncAnchor,
    TacticBudget,
    TacticEnv,
    TacticGenerator,
    TacticPool,
    TacticProposal,
    TensorRoleSpec,
    TensorShapeSpec,
    make_resource_demand,
    register_tactic,
)
from sw.compiler.ir.schedule_ir import (
    ACC_BANK_BYTES,
    LUT_BANK_ACTIVE_LINES,
    LUT_BANK_STRIDE_LINES,
    LUT_NUM_BANKS,
    LUT_SRAM_BASE,
    LUT_SRAM_END,
    TensorBinding,
    TileSpec,
    is_valid_pp_xor,
    lut_bank_base_line,
)
from .tactic_cost_cache import TacticCostCache

M0 = COMMON_PARAMS["M0"]
K0 = COMMON_PARAMS["K0"]
N0 = COMMON_PARAMS["N0"]
L1_LINE_BYTES = COMMON_PARAMS["L1_LINE_BYTES"]
AGU_ALIAS_BASE = ONCHIP_ADDR_MAP["AGU_ALIAS_BASE"]
SCALAR_BASE = ONCHIP_ADDR_MAP["SCALAR_BASE"]
ACC_BANK0_BASE = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"]
ACC_BANK1_BASE = ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]

DTYPE_NAME_TO_ENUM: Dict[str, DType] = {
    "INT8": DType.INT8,
    "UINT8": DType.UINT8,
    "INT16": DType.INT16,
    "INT32": DType.INT32,
    "Q15": DType.Q15,
    "INT4": DType.INT4,
    "UINT4": DType.UINT4,
    "FP16": DType.FP16,
    "BF16": DType.BF16,
    "FP32": DType.FP32,
    "FP8_E4M3": DType.FP8_E4M3,
    "FP8_E5M2": DType.FP8_E5M2,
}

DTYPE_BYTE_WIDTH: Dict[str, int] = {
    "INT8": 1,
    "UINT8": 1,
    "INT16": 2,
    "Q15": 2,
    "FP16": 2,
    "BF16": 2,
    "INT32": 4,
    "FP32": 4,
    "FP8_E4M3": 1,
    "FP8_E5M2": 1,
}


def dtype_from_name(name: str) -> DType:
    key = name.strip().upper() if isinstance(name, str) else ""
    if key not in DTYPE_NAME_TO_ENUM:
        raise KernelValidationError("E_KRN_DTYPE_UNSUPPORTED", f"Unsupported dtype name: {name!r}")
    return DTYPE_NAME_TO_ENUM[key]


def dtype_bytes(name: str) -> int:
    key = name.strip().upper() if isinstance(name, str) else ""
    if key not in DTYPE_BYTE_WIDTH:
        raise KernelValidationError("E_KRN_DTYPE_UNSUPPORTED", f"Unsupported byte width for dtype: {name!r}")
    return DTYPE_BYTE_WIDTH[key]


def dtype_qmin_byte(name: str) -> int:
    """Return 8-bit quantization domain lower bound q_min byte (INT8: 0x80, UINT8: 0x00)."""
    key = name.strip().upper() if isinstance(name, str) else ""
    if key == "INT8":
        return 0x80
    if key == "UINT8":
        return 0x00
    raise KernelValidationError(
        "E_KRN_DTYPE_UNSUPPORTED",
        f"q_min byte only defined for INT8/UINT8, got {name!r}",
    )


def float_to_fp16_bits(val: float) -> int:
    """Convert finite Python float to IEEE-754 binary16 uint16 bit pattern."""
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"FP16 value must be finite number, got {val!r}")
    try:
        raw = struct.pack("<e", float(val))
    except OverflowError as exc:
        raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"Value {val!r} overflows IEEE-754 FP16") from exc
    return int(struct.unpack("<H", raw)[0])


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def align_up(a: int, m: int) -> int:
    return ((a + m - 1) // m) * m


def agu_alias(slot: int) -> int:
    if not (0 <= slot < COMMON_PARAMS["AGU_SLOTS"]):
        raise KernelValidationError("E_KRN_AGU_INVALID", f"AGU slot out of range: {slot}")
    return AGU_ALIAS_BASE + slot


def collect_used_events(ops: Sequence["KernelOp"]) -> Tuple[int, ...]:
    """Extract sorted unique event slot indices referenced by SET_EVENT / WAIT_EVENT ops."""
    used = set()
    for op in ops:
        if op.mnemonic in ("SET_EVENT", "WAIT_EVENT"):
            mask = int(op.dst) & 0xFFFF
            slot = 0
            while mask:
                if mask & 1:
                    used.add(slot)
                mask >>= 1
                slot += 1
    return tuple(sorted(used))


def validate_segment_events(
    ops: Sequence["KernelOp"],
    *,
    intra_event_count: Optional[int] = None,
) -> Tuple[int, ...]:
    """Validate SW-ECO-01 intra-kernel event slot bounds (<= 16), non-zero loop counts & #SET == #WAIT."""
    max_evt = int(COMMON_PARAMS.get("EVENT_SLOTS", 16))
    used = collect_used_events(ops)
    eff_count = len(used) if intra_event_count is None else int(intra_event_count)
    if eff_count < 0 or eff_count > max_evt or len(used) > max_evt:
        raise KernelValidationError(
            "E_KRN_EVENT_INVALID",
            f"intra_event_count={eff_count} (used={len(used)}) exceeds hardware limit {max_evt}",
        )

    set_counts: Dict[int, int] = {}
    wait_counts: Dict[int, int] = {}
    loop_stack: List[int] = []
    mult = 1
    for op in ops:
        if op.mnemonic == "LOOP_BEGIN":
            cnt = int(op.dst)
            dyn = int(op.flags.get("dyn_sreg_cnt", 0))
            if dyn == 0 and cnt <= 0:
                raise KernelValidationError(
                    "E_KRN_CSR_RANGE_ERR",
                    f"Static LOOP_BEGIN must have count > 0, got cnt={cnt}",
                )
            loop_mult = cnt if dyn == 0 else 1
            loop_stack.append(loop_mult)
            mult *= loop_mult
        elif op.mnemonic == "LOOP_END":
            if loop_stack:
                top = loop_stack.pop()
                mult //= top
        elif op.mnemonic in ("SET_EVENT", "WAIT_EVENT"):
            raw_mask = int(op.dst)
            if raw_mask <= 0 or (raw_mask >> max_evt) != 0:
                raise KernelValidationError(
                    "E_KRN_EVENT_INVALID",
                    f"{op.mnemonic} has invalid event mask {raw_mask:#x} for {max_evt} slots",
                )
            consume = int(op.flags.get("consume_en", 1)) if op.mnemonic == "WAIT_EVENT" else 1
            slot = 0
            mask = raw_mask
            while mask:
                if mask & 1:
                    if op.mnemonic == "SET_EVENT":
                        set_counts[slot] = set_counts.get(slot, 0) + mult
                    elif consume:
                        wait_counts[slot] = wait_counts.get(slot, 0) + mult
                mask >>= 1
                slot += 1

    for slot in sorted(set(set_counts) | set(wait_counts)):
        sc = set_counts.get(slot, 0)
        wc = wait_counts.get(slot, 0)
        if sc != wc:
            raise KernelValidationError(
                "E_KRN_EVENT_INVALID",
                f"Unbalanced intra-kernel event slot {slot}: #SET={sc} != #WAIT={wc}",
            )
    return used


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
    virtual_events: bool = False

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

        # SW-ECO-01: support virtual local events 0..k-1 for 3.2c full 16-slot graph coloring
        # while retaining smooth backward compatibility with legacy default / explicit extra["events"].
        canon_op = canonical_op_kind(spec.op_kind)
        raw_evts = ex.get("events")
        use_virtual_events = bool(ex.get("virtual_events", False)) or (raw_evts == "virtual")
        if isinstance(raw_evts, dict):
            events = {str(k): int(v) for k, v in raw_evts.items()}
            use_virtual_events = False
        elif use_virtual_events:
            events = {}
            nxt_evt = 0
            if canon_op in ("gemm_int8", "conv2d_int8"):
                events["tma_to_mxu"] = nxt_evt
                nxt_evt += 1
                if spec.k_chunks >= 3 or (canon_op == "conv2d_int8" and spec.k_chunks >= 2):
                    events["mxu_to_tma"] = nxt_evt
                    nxt_evt += 1
                events["mxu_to_ppu"] = nxt_evt
                nxt_evt += 1
                needs_aux = (
                    (spec.bias_en and not bias_in_l1)
                    or (spec.res_add_en and not res_in_l1)
                    or (quant_cfg.gran == 1 and not quant_l1_loaded)
                )
                if needs_aux:
                    events["tma_to_ppu"] = nxt_evt
                    nxt_evt += 1
                if canon_op == "conv2d_int8" and ex.get("residual_order") == "add_then_relu":
                    events["ppu_to_vec"] = nxt_evt
                    nxt_evt += 1
                if out_to_ddr:
                    events["ppu_to_st"] = nxt_evt
                    nxt_evt += 1
            elif canon_op == "resize_int8":
                if out_to_ddr:
                    events["tma_ld_to_st"] = nxt_evt
                    nxt_evt += 1
            elif canon_op == "concat_int8":
                events["tma_ld_to_st"] = nxt_evt
                nxt_evt += 1
                events["tma_st_to_ld"] = nxt_evt
                nxt_evt += 1
            else:
                needs_vec_ld = (not a_in_l1)
                if canon_op == "bias_add_int8":
                    needs_vec_ld = needs_vec_ld or (not bias_in_l1)
                elif canon_op == "residual_add_int8":
                    needs_vec_ld = needs_vec_ld or (not res_in_l1)
                elif canon_op == "dwconv_int8":
                    needs_vec_ld = needs_vec_ld or (not b_in_l1) or (spec.bias_en and not bias_in_l1)
                elif canon_op == "silu_lut_int8":
                    needs_vec_ld = needs_vec_ld or (not bool(spec.lut_already_loaded))
                if needs_vec_ld:
                    events["tma_to_vec"] = nxt_evt
                    nxt_evt += 1
                if out_to_ddr:
                    events["vec_to_st"] = nxt_evt
                    nxt_evt += 1
        else:
            if canon_op in ("gemm_int8", "conv2d_int8"):
                events = {
                    "tma_to_mxu": 0,
                    "mxu_to_tma": 1,
                    "mxu_to_ppu": 2,
                    "ppu_to_st": 3,
                    "tma_to_ppu": 4,
                }
                if canon_op == "conv2d_int8" and ex.get("residual_order") == "add_then_relu":
                    events["ppu_to_vec"] = 5
            elif canon_op == "resize_int8":
                events = {"tma_ld_to_st": 0}
            elif canon_op == "concat_int8":
                events = {"tma_ld_to_st": 0, "tma_st_to_ld": 1}
            else:
                # Legacy VEC default slots (retained until 3.2c W4-2C activates full 16-slot coloring)
                events = {"tma_to_vec": 5, "vec_to_st": 13}

        # SW-ECO-03: read top-level TileSpec.act_zp first, falling back to extra["act_zp"]
        act_zp = int(spec.act_zp) if getattr(spec, "act_zp", 0) != 0 else int(ex.get("act_zp", 0))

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
            act_zp=act_zp,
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
            virtual_events=use_virtual_events,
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


def pack_csr_im2col_fmap(
    in_h: int,
    in_w: int,
    in_c: int,
    dtype: int = DType.INT8,
    layout: int = 0,
) -> int:
    """Pack CSR_IM2COL_FMAP (0x1B): [47]rsvd(0), [46]layout, [45:42]dtype, [41:28]in_h, [27:14]in_w, [13:0]in_c."""
    return (
        ((layout & 0x1) << 46)
        | ((int(dtype) & 0xF) << 42)
        | ((in_h & 0x3FFF) << 28)
        | ((in_w & 0x3FFF) << 14)
        | (in_c & 0x3FFF)
    )


def pack_csr_im2col_kernel(
    kh: int,
    kw: int,
    stride_h: int = 1,
    stride_w: int = 1,
    pad_top: int = 0,
    pad_bottom: int = 0,
    pad_left: int = 0,
    pad_right: int = 0,
    dil_h: int = 1,
    dil_w: int = 1,
    deconv_zero_ins: int = 0,
) -> int:
    """Pack CSR_IM2COL_KERNEL (0x1C) with val-1 encoding for dil/kh/kw/stride."""
    return (
        ((deconv_zero_ins & 0x1) << 40)
        | (((dil_h - 1) & 0xF) << 36)
        | (((dil_w - 1) & 0xF) << 32)
        | (((kh - 1) & 0xF) << 28)
        | (((kw - 1) & 0xF) << 24)
        | (((stride_h - 1) & 0xF) << 20)
        | (((stride_w - 1) & 0xF) << 16)
        | ((pad_top & 0xF) << 12)
        | ((pad_bottom & 0xF) << 8)
        | ((pad_left & 0xF) << 4)
        | (pad_right & 0xF)
    )


def pack_csr_im2col_tile(
    out_w: int,
    oh_start: int,
    ow_start: int,
    out_pix_cnt: int,
    ic_tile_bytes: int,
) -> int:
    """Pack CSR_IM2COL_TILE (0x1D): [47:37]out_w, [36:26]oh_start, [25:15]ow_start, [14:8]pix_m1, [7:0]ic_m1."""
    return (
        ((out_w & 0x7FF) << 37)
        | ((oh_start & 0x7FF) << 26)
        | ((ow_start & 0x7FF) << 15)
        | (((out_pix_cnt - 1) & 0x7F) << 8)
        | ((ic_tile_bytes - 1) & 0xFF)
    )


def pack_csr_resize_shape(in_h: int, in_w: int, out_h: int, out_w: int) -> int:
    """Pack CSR_RESIZE_SHAPE (0x1B): [47:36]in_h, [35:24]in_w, [23:12]out_h, [11:0]out_w."""
    return (
        ((in_h & 0xFFF) << 36)
        | ((in_w & 0xFFF) << 24)
        | ((out_h & 0xFFF) << 12)
        | (out_w & 0xFFF)
    )


def pack_csr_resize_ctrl(
    y_off: int,
    x_off: int,
    c_lines: int,
    coord_mode: int = 0,
    layout: int = 0,
) -> int:
    """Pack CSR_RESIZE_CTRL (0x1C): [47:36]y_off, [35:24]x_off, [23:12]c_lines, [11:2]rsvd(0), [1]coord_mode, [0]layout."""
    return (
        ((y_off & 0xFFF) << 36)
        | ((x_off & 0xFFF) << 24)
        | ((c_lines & 0xFFF) << 12)
        | ((coord_mode & 0x1) << 1)
        | (layout & 0x1)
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


def vec_sub(
    dst: int,
    src0: int,
    src1: int,
    dtype: int = DType.INT8,
    src1_scalar: int = 0,
    sat_en: int = 1,
    comment: str = "",
) -> KernelOp:
    return KernelOp(
        mnemonic="VEC_SUB",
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


def tma_load_im2col(
    base_id: int,
    l1_dst: int,
    oh_off: int = 0,
    ic_tile_off: int = 0,
    *,
    pad_en: int = 1,
    out_layout: int = 0,
    comment: str = "",
) -> KernelOp:
    """Normative ISA §5.14 TMA_LOAD_IM2COL."""
    return KernelOp(
        mnemonic="TMA_LOAD_IM2COL",
        flags={
            "base_id": base_id & 0x7,
            "pad_en": pad_en & 1,
            "out_layout": out_layout & 1,
        },
        dst=l1_dst & 0xFFFF,
        src0=oh_off & 0xFFFF,
        src1=ic_tile_off & 0xFFFF,
        comment=comment,
    )


def tma_resize(
    l1_dst: int,
    l1_src: int,
    scale_sreg_addr: int,
    *,
    dtype: int = DType.INT8,
    mode: int = 0,
    align_corners: int = 0,
    comment: str = "",
) -> KernelOp:
    """Normative ISA §5.15 TMA_RESIZE (mode: 0=Nearest, 1=Bilinear)."""
    return KernelOp(
        mnemonic="TMA_RESIZE",
        flags={
            "dtype": int(dtype) & 0xF,
            "mode": mode & 1,
            "align_corners": align_corners & 1,
        },
        dst=l1_dst & 0xFFFF,
        src0=l1_src & 0xFFFF,
        src1=scale_sreg_addr & 0xFFFF,
        comment=comment,
    )


def tma_copy_l1(
    l1_dst: int,
    l1_src: int,
    line_cnt_or_src_stride: int,
    *,
    mode_2d: int = 0,
    comment: str = "",
) -> KernelOp:
    """Normative ISA §5.19 TMA_COPY_L1 (mode_2d=0: SRC1=line_cnt; mode_2d=1: SRC1=src_l1_stride_lines)."""
    return KernelOp(
        mnemonic="TMA_COPY_L1",
        flags={"mode_2d": mode_2d & 1},
        dst=l1_dst & 0xFFFF,
        src0=l1_src & 0xFFFF,
        src1=line_cnt_or_src_stride & 0xFFFF,
        comment=comment,
    )


def vec_fma(
    dst: int,
    src0: int,
    src1: int,
    *,
    dtype: int = DType.INT32,
    src1_scalar: int = 0,
    sat_en: int = 1,
    comment: str = "",
) -> KernelOp:
    """Normative ISA §5.28 VEC_FMA (DST = SRC0 * SRC1 + DST)."""
    return KernelOp(
        mnemonic="VEC_FMA",
        flags={"dtype": int(dtype) & 0xF, "src1_scalar": src1_scalar & 1, "sat_en": sat_en & 1},
        dst=dst & 0xFFFF,
        src0=src0 & 0xFFFF,
        src1=src1 & 0xFFFF,
        comment=comment,
    )


def vec_cast(
    dst: int,
    src0: int,
    *,
    src_dtype: int = DType.INT8,
    dst_dtype: int = DType.INT32,
    round_mode: int = 0,
    sat_en: int = 1,
    comment: str = "",
) -> KernelOp:
    """Normative ISA §5.34 VEC_CAST (SRC1[3:0]=src_dtype, SRC1[4]=sat_en, SRC1[15:5]=0)."""
    return KernelOp(
        mnemonic="VEC_CAST",
        flags={"dst_dtype": int(dst_dtype) & 0xF, "round_mode": round_mode & 0x3},
        dst=dst & 0xFFFF,
        src0=src0 & 0xFFFF,
        src1=((sat_en & 1) << 4) | (int(src_dtype) & 0xF),
        comment=comment,
    )


def vec_sfu(
    dst: int,
    src0: int,
    sfu_func_id: int,
    *,
    dtype: int = DType.INT8,
    comment: str = "",
) -> KernelOp:
    """Normative ISA §5.39 VEC_SFU (SRC1[3:0]=sfu_func_id: 8..15 = Custom LUT Bank 0..7)."""
    return KernelOp(
        mnemonic="VEC_SFU",
        flags={"dtype": int(dtype) & 0xF},
        dst=dst & 0xFFFF,
        src0=src0 & 0xFFFF,
        src1=sfu_func_id & 0xF,
        comment=comment,
    )


def halt_op(notify_host: int = 1, completion_code: int = 0, comment: str = "HALT") -> KernelOp:
    return KernelOp(
        mnemonic="HALT",
        flags={"notify_host": notify_host & 1},
        dst=completion_code & 0xFFFF,
        comment=comment,
    )


# ── 5-Item White-Box Contracts v2 re-exported from sw.compiler.ir.op_contract ──
# OpTrait, TensorRoleSpec, LayoutDtypeSpec, BufferDemand, ResourceDemand,
# TensorShapeSpec, TacticBudget, TacticEnv, PipeCycleBreakdown, TacticProposal,
# FusionShardingSpec, SyncAnchor, KernelSegment, TacticPool, TACTIC_POOL,
# register_tactic, make_resource_demand, OpFamily, KernelValidationError,
# CostCacheProtocol are imported and re-exported above for 100% compatibility.


class MicroKernelTemplate(OpFamily):
    """Abstract base class for all 3.1 micro-kernel templates (implements OpFamily + TileSpec validate)."""

    op_kind: str

    def emit_ops(self, spec: TileSpec) -> List[KernelOp]:
        return self.emit(spec)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        """Emit a validated KernelSegment (subclasses override to attach explicit out-of-loop SyncAnchors)."""
        ops = tuple(self.emit(spec))
        used_evts = validate_segment_events(ops)
        seg = KernelSegment(
            ops=ops,
            anchors=(),
            used_events=used_evts,
            intra_event_count=len(used_evts),
        )
        seg.validate()
        return seg

    def validate(self, spec: TileSpec) -> KernelExtraConfig:
        if canonical_op_kind(spec.op_kind) != self.op_kind:
            raise KernelValidationError(
                "E_KRN_UNSUPPORTED_OP",
                f"Template {self.op_kind!r} cannot emit op_kind={spec.op_kind!r}",
            )
        dtype_triple = (spec.act_dtype, spec.wgt_dtype, spec.out_dtype)
        supported_dtypes = self.layout_dtype().supported_dtypes
        if dtype_triple not in supported_dtypes:
            raise KernelValidationError(
                "E_KRN_DTYPE_UNSUPPORTED",
                f"{self.op_kind} does not support dtype triple {dtype_triple}; supported={supported_dtypes}",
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
        if not (-128 <= cfg.act_zp <= 255):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR", f"act_zp={cfg.act_zp} out of [-128, 255] for pad_val[7:0]"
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

        # SW-ECO-02 necessary & sufficient pp_xor guard + frozen TileSpec L1 overlap/OOB validation
        for bname, sl in spec.l1_bufs.items():
            if not is_valid_pp_xor(sl.base_line, sl.line_count, sl.pp_xor, require_canonical=True):
                raise KernelValidationError(
                    "E_KRN_L1_OOB_OR_OVERLAP",
                    f"L1Slice {bname!r} violates SW-ECO-02 pp_xor invariant (a^b) < (pp_xor & -pp_xor): "
                    f"base={sl.base_line:#x}, lines={sl.line_count}, pp_xor={sl.pp_xor:#x}",
                )
        try:
            spec.validate(l1_max_lines=l1_max_lines)
        except ValueError as exc:
            msg = str(exc)
            if "align_corners" in msg or "half_pixel" in msg or "lut_bank_id" in msg:
                raise KernelValidationError("E_KRN_CSR_RANGE_ERR", msg) from exc
            if "lut_const_id" in msg:
                raise KernelValidationError("E_KRN_BUF_MISSING", msg) from exc
            raise KernelValidationError("E_KRN_L1_OOB_OR_OVERLAP", msg) from exc

        # External base IDs
        for name, bid in spec.ext_base_ids.items():
            if not (0 <= bid < COMMON_PARAMS["EXT_BASE_SLOTS"]):
                raise KernelValidationError(
                    "E_KRN_EXT_BASE_INVALID", f"ext_base_ids[{name!r}]={bid} out of 0..7"
                )

        # Event slots: SW-ECO-01 count <= 16, range & uniqueness
        max_evt_slots = int(COMMON_PARAMS["EVENT_SLOTS"])
        if len(cfg.events) > max_evt_slots:
            raise KernelValidationError(
                "E_KRN_EVENT_INVALID",
                f"Event count {len(cfg.events)} exceeds hardware limit {max_evt_slots}",
            )
        req_intra_cnt = int((spec.extra or {}).get("intra_event_count", 0))
        if req_intra_cnt < 0 or req_intra_cnt > max_evt_slots:
            raise KernelValidationError(
                "E_KRN_EVENT_INVALID",
                f"intra_event_count={req_intra_cnt} out of [0, {max_evt_slots}]",
            )
        seen_evts = set()
        for ename, eslot in cfg.events.items():
            if not (0 <= eslot < max_evt_slots):
                raise KernelValidationError(
                    "E_KRN_EVENT_INVALID", f"Event {ename!r} slot={eslot} out of 0..{max_evt_slots - 1}"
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
