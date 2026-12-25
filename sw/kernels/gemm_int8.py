"""GemmInt8Kernel (op_kind='gemm_int8') — P1 INT8 GEMM + fused PPU_STORE + 5-item OpFamily contracts v2.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §2.2, §3.1, §3.2, §4.1, §4.2
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sw.common.hw_cost_primitives import (
    TILE_CTRL_OVERHEAD_CYC,
    estimate_ii_aux,
    estimate_t_mxu,
    estimate_t_ppu,
    estimate_t_tma_ld,
    estimate_t_tma_st,
    pp_span,
)
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.schedule_ir import ACC_BANK_BYTES, TensorBinding, TileSpec, is_valid_pp_xor

from .base import (
    ACC_BANK0_BASE,
    ACC_BANK1_BASE,
    K0,
    L1_LINE_BYTES,
    M0,
    N0,
    BufferDemand,
    FusionShardingSpec,
    KernelExtraConfig,
    KernelOp,
    KernelSegment,
    KernelValidationError,
    LayoutDtypeSpec,
    MicroKernelTemplate,
    OpTrait,
    PipeCycleBreakdown,
    ResourceDemand,
    SyncAnchor,
    TacticEnv,
    TacticProposal,
    TensorRoleSpec,
    agu_alias,
    agu_init_ext,
    agu_init_l1,
    agu_step,
    align_up,
    ceil_div,
    cfg_seti,
    collect_used_events,
    loop_begin,
    loop_end,
    make_resource_demand,
    mxu_gemm,
    pack_csr_mxu_shape,
    pack_csr_postop,
    pack_csr_ppu_attr,
    pack_csr_quant,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    ppu_store,
    register_tactic,
    set_event,
    tma_load_2d_agu,
    tma_load_2d_lit,
    tma_store_2d_lit,
    validate_segment_events,
    wait_event,
)
from .tactic_cost_cache import TacticCostCache


def pack_fractal_weight_int8(
    w_q: Sequence[int],
    k_total: int,
    n_total: int,
    k_tile: int,
    n_tile: int,
    k_chunks: int,
    n_chunks: int,
) -> bytes:
    """Pack row-major [K, N] INT8 weights into canonical 6D fractal (n_mac, k_mac, k_sub, n_sub, K0=8, N0=16)."""
    k_pad = k_chunks * k_tile
    n_pad = n_chunks * n_tile
    if k_pad < k_total or n_pad < n_total or k_tile % K0 != 0 or n_tile % N0 != 0:
        raise KernelValidationError(
            "E_KRN_SHAPE_INVALID",
            f"Invalid fractal pack dims: ({k_total},{n_total}) with tile=({k_tile},{n_tile}), chunks=({k_chunks},{n_chunks})",
        )
    k_sub_cnt = k_tile // K0
    n_sub_cnt = n_tile // N0
    out = bytearray(n_chunks * k_chunks * k_sub_cnt * n_sub_cnt * K0 * N0)
    pos = 0
    for n_mac in range(n_chunks):
        n_base = n_mac * n_tile
        for k_mac in range(k_chunks):
            k_base = k_mac * k_tile
            for k_sub in range(k_sub_cnt):
                k_off = k_base + k_sub * K0
                for n_sub in range(n_sub_cnt):
                    n_off = n_base + n_sub * N0
                    for k0 in range(K0):
                        kr = k_off + k0
                        if kr < k_total:
                            row_base = kr * n_total
                            for n0 in range(N0):
                                nc = n_off + n0
                                out[pos] = (w_q[row_base + nc] & 0xFF) if nc < n_total else 0
                                pos += 1
                        else:
                            pos += N0
    return bytes(out)


class GemmInt8Kernel(MicroKernelTemplate):
    op_kind = "gemm_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        bias_present = (
            True if (op_attrs is None or "bias_en" not in op_attrs) else bool(op_attrs["bias_en"])
        )
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"M": "elementwise", "K": "reduction", "N": "elementwise"},
            splittable_axes=("M", "K", "N"),
            reduction_axes=("K",),
            online_reduction_mode="none",
            uses_acc=True,
            supported_ranks=(2,),
            cascadable_in=True,
            cascadable_out=True,
            role_specs=(
                TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("b", "in", input_index=1, is_weight=True, l1_bg=1),
                TensorRoleSpec(
                    "bias",
                    "in",
                    input_index=2 if bias_present else None,
                    is_weight=True,
                    optional=True,
                    l1_bg=3,
                ),
                TensorRoleSpec("scale", "in", input_index=None, is_weight=True, optional=True, l1_bg=3),
                TensorRoleSpec("zp", "in", input_index=None, is_weight=True, optional=True, l1_bg=3),
                TensorRoleSpec("res", "in", input_index=3 if bias_present else 2, optional=True, l1_bg=3),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("M",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"a": "ND", "b": "FRACTAL_6D", "bias": "1D", "res": "ND"},
            output_layout="ND",
            supported_dtypes=(("INT8", "INT8", "INT8"),),
            weight_pack_format="FRACTAL_6D_K0_8_N0_16",
            has_weight_packer=True,
        )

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
        return pack_fractal_weight_int8(
            w_q,
            k_total=k_total,
            n_total=n_total,
            k_tile=k_tile,
            n_tile=n_tile,
            k_chunks=k_chunks,
            n_chunks=n_chunks,
        )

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
        act_zp: int = 0,
        relu_zp: int = 0,
    ) -> ResourceDemand:
        mt = ceil_div(m_tile, M0)
        kt = ceil_div(k_tile, K0)
        nt = ceil_div(n_tile, N0)
        db = bool(double_buf or k_chunks >= 2)
        a_lines = mt * M0 * ceil_div(kt * K0, L1_LINE_BYTES)
        b_lines = kt * nt * 4
        out_lines = mt * M0 * ceil_div(nt * N0, L1_LINE_BYTES)
        # SW-ECO-02 (OPT-I2-06 / L1-XBG): split double-buffered weights across BG1 <-> BG3 under light Aux
        b_pong_bg: Optional[int] = 3 if (db and not res_add_en) else None
        bufs: Dict[str, BufferDemand] = {
            "a": BufferDemand(lines=a_lines, bank_group=0, double_buffered=db),
            "b": BufferDemand(lines=b_lines, bank_group=1, double_buffered=db, pong_bank_group=b_pong_bg),
            "out": BufferDemand(lines=out_lines, bank_group=2, double_buffered=False),
        }
        if bias_en:
            bufs["bias"] = BufferDemand(lines=2 * nt, bank_group=3)
        if per_channel:
            bufs["scale"] = BufferDemand(lines=nt, bank_group=3)
            bufs["zp"] = BufferDemand(lines=nt, bank_group=3)
        if res_add_en:
            bufs["res"] = BufferDemand(lines=out_lines, bank_group=3)
        acc_bytes = mt * nt * M0 * N0 * 4
        evts: List[int] = [0, 2, 3]
        if k_chunks >= 3:
            evts.append(1)
        if bias_en or per_channel or res_add_en:
            evts.append(4)
        return make_resource_demand(
            bufs,
            uses_acc=True,
            acc_banks=1,
            acc_bytes=acc_bytes,
            lut_bytes=0,
            agu_slots=6 if k_chunks >= 3 else 0,
            srf_regs=0,
            event_slots=tuple(sorted(evts)),
            intra_event_count=len(evts),
            hw_loop_levels=1 if k_chunks >= 3 else 0,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=("BiasAdd", "Requant", "Relu", "Clamp", "ResidualAdd"),
            ppu_epilogue_order=("Bias", "Requant", "Act", "ResAdd"),
            supported_sharding_modes=("NONE", "TP_N", "DP_M"),
            requires_cross_core_reduce=False,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        if cfg.a_in_l1 and spec.k_chunks != 1:
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID", f"a_in_l1=True requires k_chunks==1, got {spec.k_chunks}"
            )
        if cfg.b_in_l1 and spec.k_chunks != 1:
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID", f"b_in_l1=True requires k_chunks==1, got {spec.k_chunks}"
            )
        if spec.gemv_fold_en:
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR", "gemv_fold_en=True is P2 only (traps in Iter-1 P1)"
            )
        if spec.quant_slot not in (0, 1, 2, 3) or spec.postop_slot not in (0, 1, 2, 3):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"quant_slot={spec.quant_slot} or postop_slot={spec.postop_slot} out of 0..3",
            )
        q = cfg.quant_cfg
        p = cfg.postop_cfg
        if q.scale_is_fp16 != 0:
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", "Iter-1 requires scale_is_fp16 == 0")
        if q.gran not in (0, 1):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"Iter-1 quant gran must be 0 or 1, got {q.gran}")
        if not (0 <= q.shift_amt <= 47):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"shift_amt={q.shift_amt} out of 0..47")
        if p.res_add_en != int(spec.res_add_en):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"postop_cfg.res_add_en={p.res_add_en} mismatches TileSpec.res_add_en={spec.res_add_en}",
            )
        if p.round_mode not in (0, 1):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"Iter-1 round_mode must be 0(RNE) or 1(RTZ), got {p.round_mode}")
        if p.act_type not in (0, 1, 2, 3):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"act_type={p.act_type} out of 0..3")
        if p.clamp_min > p.clamp_max:
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR", f"clamp_min={p.clamp_min} > clamp_max={p.clamp_max}"
            )
        if not (0 <= cfg.k_loop_lvl <= 3):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"k_loop_lvl={cfg.k_loop_lvl} out of 0..3")

        # Required L1 buffers
        for req in ("a", "b", "out"):
            if req not in spec.l1_bufs:
                raise KernelValidationError("E_KRN_BUF_MISSING", f"Missing required l1_bufs[{req!r}]")
        if spec.bias_en and "bias" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "bias_en=True requires l1_bufs['bias']")
        if spec.res_add_en and "res" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "res_add_en=True requires l1_bufs['res']")
        if q.gran == 1:
            if "scale" not in spec.l1_bufs or "zp" not in spec.l1_bufs:
                raise KernelValidationError(
                    "E_KRN_BUF_MISSING", "Per-Channel quant (gran=1) requires l1_bufs['scale'] and l1_bufs['zp']"
                )

        # Canonical L1 size checks
        m_tiles = ceil_div(spec.m_tile, M0)
        n_tiles = ceil_div(spec.n_tile, N0)
        k_tiles = ceil_div(spec.k_tile, K0)
        a_l1_stride = ceil_div(k_tiles * K0, L1_LINE_BYTES)
        out_l1_stride = ceil_div(n_tiles * N0, L1_LINE_BYTES)

        min_a = m_tiles * M0 * a_l1_stride
        min_b = k_tiles * n_tiles * 4
        min_out = m_tiles * M0 * out_l1_stride
        if spec.l1_bufs["a"].line_count < min_a:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT", f"l1_bufs['a'] has {spec.l1_bufs['a'].line_count} < {min_a} lines"
            )
        if spec.l1_bufs["b"].line_count < min_b:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT", f"l1_bufs['b'] has {spec.l1_bufs['b'].line_count} < {min_b} lines"
            )
        if spec.l1_bufs["out"].line_count < min_out:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT", f"l1_bufs['out'] has {spec.l1_bufs['out'].line_count} < {min_out} lines"
            )
        if spec.bias_en and spec.l1_bufs["bias"].line_count < 2 * n_tiles:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['bias'] has {spec.l1_bufs['bias'].line_count} < {2 * n_tiles} lines",
            )
        if spec.res_add_en and spec.l1_bufs["res"].line_count < min_out:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['res'] has {spec.l1_bufs['res'].line_count} < {min_out} lines",
            )
        if q.gran == 1:
            if spec.l1_bufs["scale"].line_count < n_tiles or spec.l1_bufs["zp"].line_count < n_tiles:
                raise KernelValidationError(
                    "E_KRN_L1_SIZE_SHORT", f"Per-channel scale/zp need >= {n_tiles} lines each"
                )

        # Double-buffering requirement
        if spec.k_chunks >= 2:
            if spec.l1_bufs["b"].pp_xor == 0:
                raise KernelValidationError("E_KRN_PP_REQUIRED", "k_chunks >= 2 requires pp_xor > 0 for b")
            if not cfg.a_in_l1 and spec.l1_bufs["a"].pp_xor == 0:
                raise KernelValidationError("E_KRN_PP_REQUIRED", "k_chunks >= 2 requires pp_xor > 0 for a")

        # Required external bases
        if not cfg.a_in_l1 and "a" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['a']")
        if not cfg.b_in_l1 and "b" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['b']")
        if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['out']")
        if spec.bias_en and not cfg.bias_in_l1 and "bias" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['bias']")
        if spec.res_add_en and not cfg.res_in_l1 and "res" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['res']")
        if q.gran == 1 and not cfg.quant_l1_loaded:
            if "scale" not in spec.ext_base_ids or "zp" not in spec.ext_base_ids:
                raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['scale'/'zp']")

        # Required events
        for req_e in ("tma_to_mxu", "mxu_to_ppu"):
            if req_e not in cfg.events:
                raise KernelValidationError("E_KRN_EVENT_INVALID", f"Missing event {req_e!r}")
        if spec.k_chunks >= 3 and "mxu_to_tma" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "k_chunks >= 3 requires event 'mxu_to_tma'")
        if cfg.out_to_ddr and "ppu_to_st" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "out_to_ddr=True requires event 'ppu_to_st'")
        needs_aux_load = (
            (spec.bias_en and not cfg.bias_in_l1)
            or (spec.res_add_en and not cfg.res_in_l1)
            or (q.gran == 1 and not cfg.quant_l1_loaded)
        )
        if needs_aux_load and "tma_to_ppu" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "Aux L1 load requires event 'tma_to_ppu'")

        # Required AGU slots for k_chunks >= 3
        if spec.k_chunks >= 3 and len(spec.agu_slots) < 6:
            raise KernelValidationError(
                "E_KRN_AGU_INVALID", f"k_chunks >= 3 requires >= 6 AGU slots, got {len(spec.agu_slots)}"
            )

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        ops: List[KernelOp] = []
        first_ld_a_idx: Optional[int] = None
        last_ld_a_idx: Optional[int] = None
        first_ld_b_idx: Optional[int] = None
        last_ld_b_idx: Optional[int] = None
        first_mxu_idx: Optional[int] = None
        last_mxu_idx: Optional[int] = None
        ld_bias_idx: Optional[int] = None
        ld_scale_idx: Optional[int] = None
        ld_zp_idx: Optional[int] = None
        ld_res_idx: Optional[int] = None
        tma_st_idx: Optional[int] = None

        m_tiles = ceil_div(spec.m_tile, M0)
        n_tiles = ceil_div(spec.n_tile, N0)
        k_tiles = ceil_div(spec.k_tile, K0)
        a_l1_stride = ceil_div(k_tiles * K0, L1_LINE_BYTES)
        out_l1_stride = ceil_div(n_tiles * N0, L1_LINE_BYTES)
        acc_addr = ACC_BANK0_BASE if spec.acc_bank_id == 0 else ACC_BANK1_BASE

        # Step 1: Static CSR setup (G1/G3/G5; never G0)
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "TMA_LD INT8"))
        ops.append(
            cfg_seti(
                CsrId.CSR_MXU_SHAPE,
                pack_csr_mxu_shape(m_tiles, n_tiles, k_tiles, DType.INT8, gemv_fold=0, sparse=0),
                f"MXU {m_tiles}x{n_tiles}x{k_tiles}",
            )
        )
        ops.append(
            cfg_seti(
                CsrId.CSR_QUANT_0 + spec.quant_slot,
                pack_csr_quant(cfg.quant_cfg),
                f"QUANT[{spec.quant_slot}]",
            )
        )
        ops.append(
            cfg_seti(
                CsrId.CSR_POSTOP_0 + spec.postop_slot,
                pack_csr_postop(cfg.postop_cfg),
                f"POSTOP[{spec.postop_slot}]",
            )
        )
        res_l1 = spec.l1_bufs["res"].base_line if spec.res_add_en else 0
        ops.append(
            cfg_seti(
                CsrId.CSR_PPU_ATTR,
                pack_csr_ppu_attr(
                    res_l1_addr=res_l1,
                    dst_stride=out_l1_stride,
                    res_dtype=DType.INT8,
                    postop_id=spec.postop_slot,
                    quant_id=spec.quant_slot,
                ),
                "PPU_ATTR",
            )
        )

        ext_off_a0 = cfg.ext_offsets.get("a", 0)
        ext_off_b0 = cfg.ext_offsets.get("b", 0)
        ext_stride_a = cfg.ext_strides_b.get("a", spec.k_tile * spec.k_chunks)

        def emit_load_ab_literal(dst_a: int, dst_b: int, off_a: int, off_b: int, k_valid_b: int) -> None:
            nonlocal first_ld_a_idx, last_ld_a_idx, first_ld_b_idx, last_ld_b_idx
            if not cfg.a_in_l1:
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_SHAPE,
                        pack_csr_tma_shape(cfg.m_valid, k_valid_b, cfg.act_zp & 0xFF),
                        f"LD_A shape {cfg.m_valid}x{k_valid_b}",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_STRIDE,
                        pack_csr_tma_stride(ext_stride_a, a_l1_stride),
                        f"LD_A stride ext={ext_stride_a} l1={a_l1_stride}",
                    )
                )
                idx_a = len(ops)
                ops.append(
                    tma_load_2d_lit(spec.ext_base_ids["a"], dst_a, off_a, zero_pad_en=1, comment="Load A")
                )
                if first_ld_a_idx is None:
                    first_ld_a_idx = idx_a
                last_ld_a_idx = idx_a
            if not cfg.b_in_l1:
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_SHAPE,
                        pack_csr_tma_shape(k_tiles * n_tiles, 128, 0),
                        f"LD_B fractal {k_tiles*n_tiles}x128B",
                    )
                )
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4), "LD_B stride"))
                idx_b = len(ops)
                ops.append(
                    tma_load_2d_lit(spec.ext_base_ids["b"], dst_b, off_b, zero_pad_en=0, comment="Load B")
                )
                if first_ld_b_idx is None:
                    first_ld_b_idx = idx_b
                last_ld_b_idx = idx_b

        # Step 2: 3-branch K-dimension double-buffered loop
        a_ping = spec.l1_bufs["a"].base_line
        b_ping = spec.l1_bufs["b"].base_line
        e_raw = cfg.events["tma_to_mxu"]
        e_m2p = cfg.events["mxu_to_ppu"]

        if spec.k_chunks == 1:
            emit_load_ab_literal(a_ping, b_ping, ext_off_a0, ext_off_b0, cfg.k_last_valid)
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C0"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait C0"))
            first_mxu_idx = len(ops)
            last_mxu_idx = first_mxu_idx
            ops.append(mxu_gemm(acc_addr, a_ping, b_ping, DType.INT8, acc_en=0, wgt_same_as_act=1, comment="GEMM C0"))
            ops.append(set_event(PipeId.MXU, 1 << e_m2p, "MXU done"))

        elif spec.k_chunks == 2:
            a_pong = a_ping ^ spec.l1_bufs["a"].pp_xor
            b_pong = b_ping ^ spec.l1_bufs["b"].pp_xor
            emit_load_ab_literal(a_ping, b_ping, ext_off_a0, ext_off_b0, spec.k_tile)
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C0"))
            emit_load_ab_literal(
                a_pong,
                b_pong,
                ext_off_a0 + cfg.k_step_ext_a_b,
                ext_off_b0 + cfg.k_step_ext_b_b,
                cfg.k_last_valid,
            )
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C1"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait C0"))
            first_mxu_idx = len(ops)
            ops.append(mxu_gemm(acc_addr, a_ping, b_ping, DType.INT8, acc_en=0, wgt_same_as_act=1, comment="GEMM C0"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait C1"))
            last_mxu_idx = len(ops)
            ops.append(mxu_gemm(acc_addr, a_pong, b_pong, DType.INT8, acc_en=1, wgt_same_as_act=1, comment="GEMM C1"))
            ops.append(set_event(PipeId.MXU, 1 << e_m2p, "MXU done"))

        else:  # spec.k_chunks >= 3 (strictly mutually exclusive with k_chunks == 2 static unroll)
            e_war = cfg.events["mxu_to_tma"]
            a_pp_xor = spec.l1_bufs["a"].pp_xor
            b_pp_xor = spec.l1_bufs["b"].pp_xor
            a_pong = a_ping ^ a_pp_xor
            b_pong = b_ping ^ b_pp_xor
            lvl = cfg.k_loop_lvl
            s_ald, s_amx, s_bld, s_bmx, s_ea, s_eb = spec.agu_slots[:6]
            has_k_tail = cfg.k_last_valid < spec.k_tile
            steady_cnt = (spec.k_chunks - 3) if has_k_tail else (spec.k_chunks - 2)

            # Prologue & Peel Iter 0: Load C0 -> Ping, Load C1 -> Pong, MXU C0 (acc=0) + WAR
            emit_load_ab_literal(a_ping, b_ping, ext_off_a0, ext_off_b0, spec.k_tile)
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C0"))
            emit_load_ab_literal(
                a_pong,
                b_pong,
                ext_off_a0 + cfg.k_step_ext_a_b,
                ext_off_b0 + cfg.k_step_ext_b_b,
                spec.k_tile,
            )
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C1"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait C0"))
            first_mxu_idx = len(ops)
            ops.append(mxu_gemm(acc_addr, a_ping, b_ping, DType.INT8, acc_en=0, wgt_same_as_act=1, comment="GEMM C0"))
            ops.append(set_event(PipeId.MXU, 1 << e_war, "WAR C0"))

            # Steady hardware loop (strictly guarded by steady_cnt > 0; never emits LOOP_BEGIN(cnt=0))
            if steady_cnt > 0:
                # SW-ECO-02: 180-deg out-of-phase AGU_INIT immediately before LOOP_BEGIN
                # Producer starts at PING (writes freed PING), consumer starts at PONG = base_line ^ pp_xor
                if not is_valid_pp_xor(a_pong, spec.l1_bufs["a"].line_count, a_pp_xor, require_canonical=False):
                    raise KernelValidationError(
                        "E_KRN_AGU_INVALID",
                        f"180-deg out-of-phase consumer AGU init invalid for 'a': init={a_pong:#x}, pp_xor={a_pp_xor:#x}",
                    )
                if not is_valid_pp_xor(b_pong, spec.l1_bufs["b"].line_count, b_pp_xor, require_canonical=False):
                    raise KernelValidationError(
                        "E_KRN_AGU_INVALID",
                        f"180-deg out-of-phase consumer AGU init invalid for 'b': init={b_pong:#x}, pp_xor={b_pp_xor:#x}",
                    )
                ops.append(agu_init_l1(s_ald, a_ping, a_pp_xor, pp_lvl_mask=1 << lvl, comment="AGU a_ld"))
                ops.append(agu_init_l1(s_amx, a_pong, a_pp_xor, pp_lvl_mask=1 << lvl, comment="AGU a_mxu"))
                ops.append(agu_init_l1(s_bld, b_ping, b_pp_xor, pp_lvl_mask=1 << lvl, comment="AGU b_ld"))
                ops.append(agu_init_l1(s_bmx, b_pong, b_pp_xor, pp_lvl_mask=1 << lvl, comment="AGU b_mxu"))
                ops.append(agu_init_ext(s_ea, ext_off_a0 + 2 * cfg.k_step_ext_a_b, comment="AGU ext_a"))
                ops.append(agu_init_ext(s_eb, ext_off_b0 + 2 * cfg.k_step_ext_b_b, comment="AGU ext_b"))
                # Explicit zero steps for L1 ping/pong slots: never rely on AGU_INIT clearing stale steps
                for s_l1 in (s_ald, s_amx, s_bld, s_bmx):
                    ops.append(agu_step(s_l1, lvl, 0, comment="STEP l1 pp = 0"))
                ops.append(agu_step(s_ea, lvl, cfg.k_step_ext_a_b, comment="STEP ext_a"))
                ops.append(agu_step(s_eb, lvl, cfg.k_step_ext_b_b, comment="STEP ext_b"))
                agu_mask = (1 << s_ald) | (1 << s_amx) | (1 << s_bld) | (1 << s_bmx) | (1 << s_ea) | (1 << s_eb)

                body_ops: List[KernelOp] = []
                body_ops.append(wait_event(PipeId.TMA_LD, 1 << e_war, consume=1, comment="Wait WAR"))
                if not cfg.a_in_l1:
                    body_ops.append(
                        cfg_seti(
                            CsrId.CSR_TMA_LD_SHAPE,
                            pack_csr_tma_shape(cfg.m_valid, spec.k_tile, cfg.act_zp & 0xFF),
                            "Steady LD_A shape",
                        )
                    )
                    body_ops.append(
                        cfg_seti(
                            CsrId.CSR_TMA_LD_STRIDE,
                            pack_csr_tma_stride(ext_stride_a, a_l1_stride),
                            "Steady LD_A stride",
                        )
                    )
                    body_ops.append(
                        tma_load_2d_agu(spec.ext_base_ids["a"], agu_alias(s_ald), agu_alias(s_ea), zero_pad_en=1, comment="Steady Load A")
                    )
                body_ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_SHAPE,
                        pack_csr_tma_shape(k_tiles * n_tiles, 128, 0),
                        "Steady LD_B shape",
                    )
                )
                body_ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4), "Steady LD_B stride"))
                body_ops.append(
                    tma_load_2d_agu(spec.ext_base_ids["b"], agu_alias(s_bld), agu_alias(s_eb), zero_pad_en=0, comment="Steady Load B")
                )
                body_ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "Steady RAW"))
                body_ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Steady Wait RAW"))
                body_ops.append(
                    mxu_gemm(acc_addr, agu_alias(s_amx), agu_alias(s_bmx), DType.INT8, acc_en=1, wgt_same_as_act=1, comment="Steady GEMM")
                )
                body_ops.append(set_event(PipeId.MXU, 1 << e_war, "Steady WAR"))
                ops.append(loop_begin(lvl, steady_cnt, end_pc_off=len(body_ops) + 1, comment=f"K-loop x{steady_cnt}"))
                ops.extend(body_ops)
                loop_end_idx = len(ops)
                ops.append(loop_end(lvl, agu_update_mask=agu_mask, comment="K-loop end"))
                if not cfg.a_in_l1:
                    last_ld_a_idx = loop_end_idx
                if not cfg.b_in_l1:
                    last_ld_b_idx = loop_end_idx

            # Peeled K-tail chunk (prevents DDR over-read on unaligned K)
            if has_k_tail:
                last_idx = spec.k_chunks - 1
                ld_a_tail = a_ping if (last_idx % 2 == 0) else a_pong
                ld_b_tail = b_ping if (last_idx % 2 == 0) else b_pong
                mx_a_prev = a_ping if ((last_idx - 1) % 2 == 0) else a_pong
                mx_b_prev = b_ping if ((last_idx - 1) % 2 == 0) else b_pong
                ops.append(wait_event(PipeId.TMA_LD, 1 << e_war, consume=1, comment="Wait WAR before K-tail"))
                emit_load_ab_literal(
                    ld_a_tail,
                    ld_b_tail,
                    ext_off_a0 + last_idx * cfg.k_step_ext_a_b,
                    ext_off_b0 + last_idx * cfg.k_step_ext_b_b,
                    cfg.k_last_valid,
                )
                ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW K-tail"))
                ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait prev before K-tail"))
                ops.append(mxu_gemm(acc_addr, mx_a_prev, mx_b_prev, DType.INT8, acc_en=1, wgt_same_as_act=1, comment="GEMM prev"))
                ops.append(set_event(PipeId.MXU, 1 << e_war, "WAR prev"))

            # Epilogue: Drain residual WAR + final MXU chunk
            last_a = a_ping if ((spec.k_chunks - 1) % 2 == 0) else a_pong
            last_b = b_ping if ((spec.k_chunks - 1) % 2 == 0) else b_pong
            ops.append(wait_event(PipeId.TMA_LD, 1 << e_war, consume=1, comment="Drain residual WAR"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait final RAW"))
            last_mxu_idx = len(ops)
            ops.append(mxu_gemm(acc_addr, last_a, last_b, DType.INT8, acc_en=1, wgt_same_as_act=1, comment="GEMM final"))
            ops.append(set_event(PipeId.MXU, 1 << e_m2p, "MXU done"))

        # Step 3: Load PPU auxiliary tensors (Bias / Per-Ch Scale & ZP / Residual)
        aux_loaded = False
        if spec.bias_en and not cfg.bias_in_l1:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT32), "LD Bias INT32"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(n_tiles, 64, 0), "LD Bias shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(64, 2), "LD Bias stride"))
            ld_bias_idx = len(ops)
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["bias"],
                    spec.l1_bufs["bias"].base_line,
                    cfg.ext_offsets.get("bias", 0),
                    zero_pad_en=0,
                    comment="Load Bias",
                )
            )
            aux_loaded = True

        if cfg.quant_cfg.gran == 1 and not cfg.quant_l1_loaded:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT16), "LD Scale/ZP"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(n_tiles, 32, 0), "LD Scale/ZP shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1), "LD Scale/ZP stride"))
            ld_scale_idx = len(ops)
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["scale"],
                    spec.l1_bufs["scale"].base_line,
                    cfg.ext_offsets.get("scale", 0),
                    zero_pad_en=0,
                    comment="Load PerCh Scale",
                )
            )
            ld_zp_idx = len(ops)
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["zp"],
                    spec.l1_bufs["zp"].base_line,
                    cfg.ext_offsets.get("zp", 0),
                    zero_pad_en=0,
                    comment="Load PerCh ZP",
                )
            )
            aux_loaded = True

        if spec.res_add_en and not cfg.res_in_l1:
            ext_stride_res = cfg.ext_strides_b.get("res", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD Res INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "LD Res shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_res, out_l1_stride), "LD Res stride"))
            ld_res_idx = len(ops)
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["res"],
                    spec.l1_bufs["res"].base_line,
                    cfg.ext_offsets.get("res", 0),
                    zero_pad_en=1,
                    comment="Load Residual",
                )
            )
            aux_loaded = True

        if aux_loaded:
            e_aux = cfg.events["tma_to_ppu"]
            ops.append(set_event(PipeId.TMA_LD, 1 << e_aux, "Aux loaded"))
            ops.append(wait_event(PipeId.PPU, (1 << e_m2p) | (1 << e_aux), consume=1, comment="PPU wait MXU+Aux"))
        else:
            ops.append(wait_event(PipeId.PPU, 1 << e_m2p, consume=1, comment="PPU wait MXU"))

        # Step 4: PPU_STORE
        bias_l1 = spec.l1_bufs["bias"].base_line if spec.bias_en else 0
        ppu_store_idx = len(ops)
        ops.append(
            ppu_store(
                dst=spec.l1_bufs["out"].base_line,
                acc_src=acc_addr,
                bias_l1=bias_l1,
                out_dtype=DType.INT8,
                bias_en=int(spec.bias_en),
                acc_is_fp32=0,
                comment="PPU_STORE",
            )
        )

        # Step 5: Optional TMA_STORE_2D to DDR
        if cfg.out_to_ddr:
            e_p2s = cfg.events["ppu_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid)
            ops.append(set_event(PipeId.PPU, 1 << e_p2s, "PPU done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_p2s, consume=1, comment="ST wait PPU"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "ST INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, out_l1_stride), "ST stride"))
            tma_st_idx = len(ops)
            ops.append(
                tma_store_2d_lit(
                    spec.ext_base_ids["out"],
                    cfg.ext_offsets.get("out", 0),
                    spec.l1_bufs["out"].base_line,
                    comment="Store Out",
                )
            )

        # Explicit out-of-loop SyncAnchors (all strictly loop_depth == 0)
        anchors: List[SyncAnchor] = []
        if first_ld_a_idx is not None and last_ld_a_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", first_ld_a_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", last_ld_a_idx, loop_depth=0))
        assert first_mxu_idx is not None and last_mxu_idx is not None
        anchors.append(SyncAnchor("l1_read_start", "MXU", "a", first_mxu_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "MXU", "a", last_mxu_idx, loop_depth=0))

        if first_ld_b_idx is not None and last_ld_b_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "b", first_ld_b_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "b", last_ld_b_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "MXU", "b", first_mxu_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "MXU", "b", last_mxu_idx, loop_depth=0))

        if spec.bias_en:
            if ld_bias_idx is not None:
                anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "bias", ld_bias_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "bias", ld_bias_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_start", "PPU", "bias", ppu_store_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "PPU", "bias", ppu_store_idx, loop_depth=0))

        if cfg.quant_cfg.gran == 1:
            if ld_scale_idx is not None:
                anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "scale", ld_scale_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "scale", ld_scale_idx, loop_depth=0))
            if ld_zp_idx is not None:
                anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "zp", ld_zp_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "zp", ld_zp_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_start", "PPU", "scale", ppu_store_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "PPU", "scale", ppu_store_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_start", "PPU", "zp", ppu_store_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "PPU", "zp", ppu_store_idx, loop_depth=0))

        if spec.res_add_en:
            if ld_res_idx is not None:
                anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "res", ld_res_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "res", ld_res_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_start", "PPU", "res", ppu_store_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "PPU", "res", ppu_store_idx, loop_depth=0))

        anchors.append(SyncAnchor("l1_write_start", "PPU", "out", ppu_store_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_end", "PPU", "out", ppu_store_idx, loop_depth=0))
        if tma_st_idx is not None:
            anchors.append(SyncAnchor("l1_read_start", "TMA_ST", "out", tma_st_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "TMA_ST", "out", tma_st_idx, loop_depth=0))

        used_evts = validate_segment_events(ops)
        seg = KernelSegment(
            ops=tuple(ops),
            anchors=tuple(anchors),
            used_events=used_evts,
            intra_event_count=len(used_evts),
        )
        seg.validate()
        return seg


# ── Built-in Tier-1 & Tier-2 TacticPool Registrations for gemm_int8 ──

_GEMM_KERNEL_FOR_TACTICS = GemmInt8Kernel()


def _build_gemm_proposal(
    env: TacticEnv,
    *,
    tactic_id: str,
    tier: int,
    m_t: int,
    k_t: int,
    n_t: int,
    loop_order: str,
    inter_tile_pp: bool,
    cost_cache: Optional[TacticCostCache],
    notes: str = "",
) -> Optional[TacticProposal]:
    m_chunks = ceil_div(env.m_total, m_t)
    k_chunks = ceil_div(env.k_total, k_t)
    n_chunks = ceil_div(env.n_total, n_t)

    l1_max_lines = (int(env.sku_params["l1_kb"]) * 1024) // L1_LINE_BYTES
    bg_lines = l1_max_lines // COMMON_PARAMS["L1_BANK_GROUPS"]
    demand = _GEMM_KERNEL_FOR_TACTICS.resources(
        m_t,
        k_t,
        n_t,
        k_chunks=k_chunks,
        bias_en=env.bias_en,
        res_add_en=env.res_add_en,
        per_channel=env.per_channel,
        double_buf=(k_chunks >= 2),
        act_zp=env.act_zp,
        relu_zp=env.relu_zp,
    )
    if demand.acc_bytes > ACC_BANK_BYTES:
        return None
    if any(bg > bg_lines for bg in demand.l1_bg_lines) or demand.l1_total_lines > l1_max_lines:
        return None

    mt = ceil_div(m_t, M0)
    kt = ceil_div(k_t, K0)
    nt = ceil_div(n_t, N0)
    phys_k0 = int(env.sku_params["phys_k0"])
    axi_bpc = int(env.sku_params["axi_data_bits"]) // 8
    macs = int(env.sku_params["macs_per_core"])

    a_bytes = mt * M0 * kt * K0
    b_bytes = kt * nt * 128
    aux_fixed_bytes = (nt * 64 if env.bias_en else 0) + (nt * 64 if env.per_channel else 0)
    res_bytes = mt * M0 * nt * N0 if env.res_add_en else 0
    out_bytes = mt * M0 * nt * N0

    t_mxu_first = estimate_t_mxu(mt, nt, kt, phys_k0, acc_en=0)
    t_mxu_acc = estimate_t_mxu(mt, nt, kt, phys_k0, acc_en=1)
    a_ld_bytes = 0 if (env.cascade_in_l1 and k_chunks == 1) else a_bytes
    t_tma_ld = estimate_t_tma_ld(a_ld_bytes + b_bytes, axi_bpc)
    t_tma_ld_b_only = estimate_t_tma_ld(b_bytes, axi_bpc)
    t_tma_ld_a_only = estimate_t_tma_ld(a_ld_bytes, axi_bpc)
    t_ppu = estimate_t_ppu(mt, nt, bias_en=env.bias_en, per_channel=env.per_channel)
    t_tma_st = 0 if env.cascade_out_l1 else estimate_t_tma_st(out_bytes, axi_bpc)

    eff_order = loop_order if (k_chunks == 1 and loop_order in ("MN", "NM")) else "MN"
    eff_pp = bool(inter_tile_pp and (m_chunks * n_chunks >= 2))

    if k_chunks == 1:
        if eff_order == "NM":
            ddr_read_bytes = (
                n_chunks * b_bytes
                + m_chunks * n_chunks * a_ld_bytes
                + n_chunks * aux_fixed_bytes
                + m_chunks * n_chunks * res_bytes
            )
        else:
            ddr_read_bytes = (
                m_chunks * a_ld_bytes
                + m_chunks * n_chunks * b_bytes
                + m_chunks * n_chunks * (aux_fixed_bytes + res_bytes)
            )
    else:
        ddr_read_bytes = m_chunks * n_chunks * (k_chunks * (a_bytes + b_bytes) + aux_fixed_bytes + res_bytes)

    a_lines = demand.l1_buffers["a"].lines
    b_lines = demand.l1_buffers["b"].lines
    out_lines = demand.l1_buffers["out"].lines
    fixed_aux_lines = (2 * nt if env.bias_en else 0) + (2 * nt if env.per_channel else 0)
    aux_lines = fixed_aux_lines + (out_lines if env.res_add_en else 0)
    out_pp = eff_pp and (2 * out_lines <= bg_lines)

    if not eff_pp:
        if k_chunks == 1:
            t_first = t_tma_ld + t_mxu_first + t_ppu + t_tma_st
            if eff_order == "NM":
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
        t_aux_step = estimate_ii_aux(
            mt,
            nt,
            k_chunks,
            axi_bpc,
            bias_en=env.bias_en,
            per_channel=env.per_channel,
            res_add_en=env.res_add_en,
            loop_order=eff_order,
        )
        if k_chunks == 1:
            if eff_order == "NM":
                outer_chunks, inner_chunks = n_chunks, m_chunks
                stream_pp = 2 * a_lines <= bg_lines
                t_ld_stream = t_tma_ld_a_only
                res_pp = env.res_add_en and (fixed_aux_lines + 2 * out_lines <= bg_lines)
                aux_pp = (not env.res_add_en) or res_pp
            else:
                outer_chunks, inner_chunks = m_chunks, n_chunks
                stream_pp = 2 * b_lines <= bg_lines
                t_ld_stream = t_tma_ld_b_only
                aux_pp = (aux_lines == 0) or (2 * aux_lines <= bg_lines)
            t_ld_step = t_ld_stream + t_aux_step
            ii_ld_mxu = max(t_ld_step, t_mxu_first) if stream_pp else (t_ld_step + t_mxu_first)
            ii_ppu_st = max(t_ppu, t_tma_st) if out_pp else (t_ppu + t_tma_st)
            ii_aux = max(t_ppu, t_aux_step) if aux_pp else (t_ppu + t_aux_step)
            ii_inner = max(ii_ld_mxu, ii_ppu_st, ii_aux) + TILE_CTRL_OVERHEAD_CYC
            t_outer_body = t_tma_ld + t_mxu_first + TILE_CTRL_OVERHEAD_CYC + (inner_chunks - 1) * ii_inner
            t_drain = t_ppu + t_tma_st
            total_cycles = (outer_chunks * t_outer_body + t_drain) if out_pp else outer_chunks * (t_outer_body + t_drain)
        else:
            t_kloop = (
                t_tma_ld
                + max(t_tma_ld, t_mxu_first)
                + (k_chunks - 2) * max(t_tma_ld, t_mxu_acc)
                + t_mxu_acc
            )
            ii_ppu_st = max(t_ppu, t_tma_st) if out_pp else (t_ppu + t_tma_st)
            aux_pp = (aux_lines == 0) or (2 * aux_lines <= bg_lines)
            ii_aux = max(t_ppu, t_aux_step) if aux_pp else (t_ppu + t_aux_step)
            ii_k = max(t_kloop, ii_ppu_st, ii_aux) + TILE_CTRL_OVERHEAD_CYC
            total_cycles = m_chunks * n_chunks * ii_k + t_ppu + t_tma_st

    cost_source = "analytical"
    est_mfu = min(1.0, (env.m_total * env.k_total * env.n_total) / max(1, total_cycles * macs))
    if cost_cache is not None:
        resolved_cyc, cost_source = cost_cache.resolve_cycles(
            env.sku_name, "gemm_int8", tactic_id, env.shape_key, total_cycles
        )
        if cost_source == "ca_cache":
            total_cycles = resolved_cyc
            hit = cost_cache.get(env.sku_name, "gemm_int8", tactic_id, env.shape_key)
            if hit is not None and hit.est_mfu > 0.0:
                est_mfu = hit.est_mfu

    bindings: List[TensorBinding] = [
        TensorBinding(
            name="a",
            loc="L1" if (env.cascade_in_l1 and k_chunks == 1) else "DDR",
            already_loaded=bool(env.cascade_in_l1 and k_chunks == 1),
            keep_in_l1=bool(k_chunks == 1 and eff_order == "MN" and n_chunks > 1),
            bank_group=0,
        ),
        TensorBinding(
            name="b",
            loc="DDR",
            already_loaded=False,
            keep_in_l1=bool(k_chunks == 1 and eff_order == "NM" and m_chunks > 1),
            bank_group=1,
        ),
        TensorBinding(
            name="out",
            loc="L1" if env.cascade_out_l1 else "DDR",
            already_loaded=False,
            keep_in_l1=bool(env.cascade_out_l1),
            bank_group=2,
        ),
    ]
    if env.bias_en:
        bindings.append(
            TensorBinding(
                name="bias",
                loc="DDR",
                already_loaded=False,
                keep_in_l1=bool(k_chunks == 1 and eff_order == "NM" and m_chunks > 1),
                bank_group=3,
            )
        )
    if env.per_channel:
        keep_q = bool(k_chunks == 1 and eff_order == "NM" and m_chunks > 1)
        bindings.append(TensorBinding(name="scale", loc="DDR", already_loaded=False, keep_in_l1=keep_q, bank_group=3))
        bindings.append(TensorBinding(name="zp", loc="DDR", already_loaded=False, keep_in_l1=keep_q, bank_group=3))
    if env.res_add_en:
        bindings.append(TensorBinding(name="res", loc="DDR", already_loaded=False, keep_in_l1=False, bank_group=3))

    candidate_layouts: Dict[str, str] = {"a": "ND", "b": "FRACTAL_6D", "out": "ND"}
    if env.bias_en:
        candidate_layouts["bias"] = "1D"
    if env.res_add_en:
        candidate_layouts["res"] = "ND"

    return TacticProposal(
        op_kind="gemm_int8",
        tactic_id=tactic_id,
        tier=tier,
        m_tile=m_t,
        k_tile=k_t,
        n_tile=n_t,
        m_chunks=m_chunks,
        k_chunks=k_chunks,
        n_chunks=n_chunks,
        loop_order=eff_order,
        inter_tile_pp=eff_pp,
        resources=demand,
        expected_bindings=tuple(bindings),
        pipe_cycles=PipeCycleBreakdown(
            t_tma_ld=t_tma_ld,
            t_mxu=t_mxu_first if k_chunks == 1 else t_mxu_acc,
            t_ppu=t_ppu,
            t_vec=0,
            t_tma_st=t_tma_st,
            total_cycles=total_cycles,
            cost_source=cost_source,
        ),
        ddr_read_bytes=ddr_read_bytes,
        est_mfu=est_mfu,
        notes=notes,
        tile_axes={"M": m_t, "K": k_t, "N": n_t},
        chunk_axes={"M": m_chunks, "K": k_chunks, "N": n_chunks},
        strip_axis="M",
        strip_row_stride_lines=ceil_div(nt * N0, L1_LINE_BYTES),
        candidate_layouts=candidate_layouts,
    )


def _gemm_candidate_dims(env: TacticEnv) -> Tuple[List[int], List[int], List[int]]:
    m_cap = align_up(env.m_total, M0)
    k_cap = align_up(env.k_total, K0)
    n_cap = align_up(env.n_total, N0)
    ext = env.external_tile_constraints
    if "M" in ext:
        m_lock = int(ext["M"])
        m_cands = [m_lock] if m_lock > 0 else []
    else:
        m_cands = sorted({min(c, m_cap) for c in (16, 32, 48, 64, 96, 128, 192, 256) if min(c, m_cap) >= M0})
    if "N" in ext:
        n_lock = int(ext["N"])
        n_cands = [n_lock] if n_lock > 0 else []
    else:
        n_cands = sorted({min(c, n_cap) for c in (16, 32, 48, 64, 96, 128, 192, 256) if min(c, n_cap) >= N0})
    if "K" in ext:
        k_lock = int(ext["K"])
        k_cands = [k_lock] if k_lock > 0 else []
    else:
        k_cands = sorted(
            {min(c, k_cap) for c in (8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 2048) if min(c, k_cap) >= K0}
        )
    return m_cands, k_cands, n_cands


@register_tactic("gemm_int8", "tier1_fallback", tier=1)
def _tactic_gemm_tier1_fallback(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    """Tier-1 universal fallback covering 100% of legal (M, K, N) shapes."""
    m_cap = align_up(env.m_total, M0)
    k_cap = align_up(env.k_total, K0)
    n_cap = align_up(env.n_total, N0)
    ext = env.external_tile_constraints
    m_list = [int(ext["M"])] if "M" in ext else [min(64, m_cap), min(32, m_cap), M0]
    n_list = [int(ext["N"])] if "N" in ext else [min(64, n_cap), min(32, n_cap), N0]
    k_list = [int(ext["K"])] if "K" in ext else [min(64, k_cap), min(32, k_cap), min(16, k_cap), K0]
    if any(x <= 0 for x in m_list + n_list + k_list):
        return []

    pinned_roles = tuple(env.pinned_inputs.keys())
    first_prop: Optional[TacticProposal] = None
    budget_prop: Optional[TacticProposal] = None
    for m_t in m_list:
        for n_t in n_list:
            for k_t in k_list:
                prop = _build_gemm_proposal(
                    env,
                    tactic_id="tier1_fallback",
                    tier=1,
                    m_t=m_t,
                    k_t=k_t,
                    n_t=n_t,
                    loop_order="MN",
                    inter_tile_pp=False,
                    cost_cache=cost_cache,
                    notes="Tier-1 universal fallback",
                )
                if prop is None:
                    continue
                if first_prop is None:
                    first_prop = prop
                if env.budget is None or prop.resources.fits_budget(env.budget, pinned_roles=pinned_roles):
                    budget_prop = prop
                    break
            if budget_prop is not None:
                break
        if budget_prop is not None:
            break

    if first_prop is None:
        return []
    if budget_prop is not None and budget_prop != first_prop:
        return [first_prop, budget_prop]
    return [first_prop]


@register_tactic("gemm_int8", "tier2_single_macro", tier=2)
def _tactic_gemm_tier2_single_macro(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    """Tier-2 single-macro tile preserving 1x1x1 for zero-DDR L1 Cascading."""
    m_cap = align_up(env.m_total, M0)
    k_cap = align_up(env.k_total, K0)
    n_cap = align_up(env.n_total, N0)
    ext = env.external_tile_constraints
    m_t = int(ext["M"]) if "M" in ext else m_cap
    k_t = int(ext["K"]) if "K" in ext else k_cap
    n_t = int(ext["N"]) if "N" in ext else n_cap
    if m_t <= 0 or k_t <= 0 or n_t <= 0:
        return []
    if ceil_div(env.m_total, m_t) != 1 or ceil_div(env.k_total, k_t) != 1 or ceil_div(env.n_total, n_t) != 1:
        return []
    prop = _build_gemm_proposal(
        env,
        tactic_id="tier2_single_macro",
        tier=2,
        m_t=m_t,
        k_t=k_t,
        n_t=n_t,
        loop_order="MN",
        inter_tile_pp=False,
        cost_cache=cost_cache,
        notes="Tier-2 1x1x1 single macro-tile (L1 Cascading friendly)",
    )
    return [prop] if prop is not None else []


@register_tactic("gemm_int8", "tier2_a_stationary_mn", tier=2)
def _tactic_gemm_tier2_a_stationary(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    """Tier-2 A-Stationary MN loop order with inter-tile ping-pong (k_chunks == 1)."""
    m_cands, _k_cands, n_cands = _gemm_candidate_dims(env)
    k_cap = align_up(env.k_total, K0)
    k_t = int(env.external_tile_constraints["K"]) if "K" in env.external_tile_constraints else k_cap
    if k_t <= 0 or ceil_div(env.k_total, k_t) != 1:
        return []
    best: Optional[TacticProposal] = None
    for m_t in m_cands:
        for n_t in n_cands:
            m_chunks = ceil_div(env.m_total, m_t)
            n_chunks = ceil_div(env.n_total, n_t)
            if m_chunks * n_chunks < 2:
                continue
            prop = _build_gemm_proposal(
                env,
                tactic_id="tier2_a_stationary_mn",
                tier=2,
                m_t=m_t,
                k_t=k_t,
                n_t=n_t,
                loop_order="MN",
                inter_tile_pp=True,
                cost_cache=cost_cache,
                notes="Tier-2 A-Stationary MN + inter-tile PP",
            )
            if prop is None:
                continue
            if best is None or (prop.pipe_cycles.total_cycles, prop.ddr_read_bytes) < (
                best.pipe_cycles.total_cycles,
                best.ddr_read_bytes,
            ):
                best = prop
    return [best] if best is not None else []


@register_tactic("gemm_int8", "tier2_b_stationary_nm", tier=2)
def _tactic_gemm_tier2_b_stationary(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    """Tier-2 B-Stationary NM loop order reusing weights/bias/scale in BG1/BG3 (k_chunks == 1)."""
    m_cands, _k_cands, n_cands = _gemm_candidate_dims(env)
    k_cap = align_up(env.k_total, K0)
    k_t = int(env.external_tile_constraints["K"]) if "K" in env.external_tile_constraints else k_cap
    if k_t <= 0 or ceil_div(env.k_total, k_t) != 1:
        return []
    best: Optional[TacticProposal] = None
    for m_t in m_cands:
        if ceil_div(env.m_total, m_t) <= 1:
            continue
        for n_t in n_cands:
            prop = _build_gemm_proposal(
                env,
                tactic_id="tier2_b_stationary_nm",
                tier=2,
                m_t=m_t,
                k_t=k_t,
                n_t=n_t,
                loop_order="NM",
                inter_tile_pp=True,
                cost_cache=cost_cache,
                notes="Tier-2 B-Stationary NM + inter-tile PP",
            )
            if prop is None:
                continue
            if best is None or (prop.pipe_cycles.total_cycles, prop.ddr_read_bytes) < (
                best.pipe_cycles.total_cycles,
                best.ddr_read_bytes,
            ):
                best = prop
    return [best] if best is not None else []


@register_tactic("gemm_int8", "tier2_ksplit_doublebuf", tier=2)
def _tactic_gemm_tier2_ksplit(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    """Tier-2 K-split Ping/Pong double-buffered tactic for large-K layers (k_chunks >= 2)."""
    m_cands, k_cands, n_cands = _gemm_candidate_dims(env)
    best: Optional[TacticProposal] = None
    for m_t in m_cands:
        for n_t in n_cands:
            for k_t in k_cands:
                if ceil_div(env.k_total, k_t) < 2:
                    continue
                prop = _build_gemm_proposal(
                    env,
                    tactic_id="tier2_ksplit_doublebuf",
                    tier=2,
                    m_t=m_t,
                    k_t=k_t,
                    n_t=n_t,
                    loop_order="MN",
                    inter_tile_pp=(ceil_div(env.m_total, m_t) * ceil_div(env.n_total, n_t) >= 2),
                    cost_cache=cost_cache,
                    notes="Tier-2 K-split Ping/Pong double-buffered",
                )
                if prop is None:
                    continue
                if best is None or (prop.pipe_cycles.total_cycles, prop.ddr_read_bytes) < (
                    best.pipe_cycles.total_cycles,
                    best.ddr_read_bytes,
                ):
                    best = prop
    return [best] if best is not None else []
