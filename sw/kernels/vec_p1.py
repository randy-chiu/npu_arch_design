"""Standalone P1 Vector Micro-Kernels: BiasAddInt8Kernel, ReluInt8Kernel, ResidualAddInt8Kernel.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §3.1, §3.2, §4.1, §4.3
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sw.common.hw_cost_primitives import (
    estimate_t_tma_ld,
    estimate_t_tma_st,
    estimate_t_vec,
)
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.schedule_ir import TensorBinding, TileSpec

from .base import (
    L1_LINE_BYTES,
    M0,
    N0,
    SCALAR_BASE,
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
    agu_init_l1,
    agu_step,
    align_up,
    ceil_div,
    cfg_seti,
    collect_used_events,
    loop_begin,
    loop_end,
    make_resource_demand,
    movi,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    pack_csr_vec_shape,
    register_tactic,
    set_event,
    tma_load_2d_lit,
    tma_store_2d_lit,
    validate_segment_events,
    vec_add,
    vec_max,
    wait_event,
)
from .tactic_cost_cache import TacticCostCache


def _check_vec_common(spec: TileSpec, cfg: KernelExtraConfig) -> int:
    row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)
    for req in ("a", "out"):
        if req not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", f"Missing required l1_bufs[{req!r}]")
        if spec.l1_bufs[req].line_count < cfg.m_valid * row_stride:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs[{req!r}] has {spec.l1_bufs[req].line_count} < {cfg.m_valid * row_stride} lines",
            )
    if not cfg.a_in_l1 and "a" not in spec.ext_base_ids:
        raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['a']")
    if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
        raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['out']")
    if cfg.out_to_ddr and "vec_to_st" not in cfg.events:
        raise KernelValidationError("E_KRN_EVENT_INVALID", "out_to_ddr=True requires event 'vec_to_st'")
    return row_stride


class BiasAddInt8Kernel(MicroKernelTemplate):
    """Standalone 1D Bias broadcast across M rows: Out[m, n] = sat_i8(X[m, n] + Bias[n])."""

    op_kind = "bias_add_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"M": "elementwise", "N": "broadcast_1d"},
            splittable_axes=("M", "N"),
            reduction_axes=(),
            online_reduction_mode="none",
            uses_acc=False,
            supported_ranks=(2,),
            cascadable_in=True,
            cascadable_out=True,
            role_specs=(
                TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("bias", "in", input_index=1, is_weight=True, l1_bg=3),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("M",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"a": "ND", "bias": "1D"},
            output_layout="ND",
            supported_dtypes=(("INT8", "INT8", "INT8"),),
            weight_pack_format="NONE",
            has_weight_packer=False,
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
        mv = m_valid if m_valid is not None else m_tile
        nv = n_valid if n_valid is not None else n_tile
        row_stride = ceil_div(nv, L1_LINE_BYTES)
        bufs = {
            "a": BufferDemand(lines=mv * row_stride, bank_group=0),
            "out": BufferDemand(lines=mv * row_stride, bank_group=2),
            "bias": BufferDemand(lines=row_stride, bank_group=3),
        }
        return make_resource_demand(
            bufs,
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            lut_bytes=0,
            agu_slots=2 if mv > 1 else 0,
            srf_regs=0,
            event_slots=(5, 13),
            intra_event_count=2,
            hw_loop_levels=1 if mv > 1 else 0,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=(),
            ppu_epilogue_order=(),
            supported_sharding_modes=("NONE", "DP_M", "DP_N"),
            requires_cross_core_reduce=False,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        row_stride = _check_vec_common(spec, cfg)
        if "bias" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "bias_add_int8 requires l1_bufs['bias']")
        if spec.l1_bufs["bias"].line_count < row_stride:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['bias'] has {spec.l1_bufs['bias'].line_count} < {row_stride} lines",
            )
        if not cfg.bias_in_l1 and "bias" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['bias']")
        if (not cfg.a_in_l1 or not cfg.bias_in_l1) and "tma_to_vec" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "TMA load requires event 'tma_to_vec'")
        if cfg.m_valid > 1 and len(spec.agu_slots) < 2:
            raise KernelValidationError(
                "E_KRN_AGU_INVALID", f"bias_add_int8 with m_valid={cfg.m_valid} > 1 requires >= 2 AGU slots"
            )
        if not (0 <= cfg.vec_loop_lvl <= 3):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"vec_loop_lvl={cfg.vec_loop_lvl} out of 0..3")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        ops: List[KernelOp] = []
        row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)
        loaded = False
        ld_a_idx: Optional[int] = None
        ld_bias_idx: Optional[int] = None
        tma_st_idx: Optional[int] = None

        if not cfg.a_in_l1:
            ext_stride_a = cfg.ext_strides_b.get("a", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD X INT8"))
            ops.append(
                cfg_seti(
                    CsrId.CSR_TMA_LD_SHAPE,
                    pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, cfg.act_zp & 0xFF),
                    "LD X shape",
                )
            )
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_a, row_stride), "LD X stride"))
            ld_a_idx = len(ops)
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["a"], spec.l1_bufs["a"].base_line, cfg.ext_offsets.get("a", 0), zero_pad_en=1, comment="Load X")
            )
            loaded = True

        if not cfg.bias_in_l1:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD Bias INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, cfg.n_valid, 0), "LD Bias shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(cfg.n_valid, row_stride), "LD Bias stride"))
            ld_bias_idx = len(ops)
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["bias"], spec.l1_bufs["bias"].base_line, cfg.ext_offsets.get("bias", 0), zero_pad_en=1, comment="Load Bias")
            )
            loaded = True

        if loaded:
            e_t2v = cfg.events["tma_to_vec"]
            ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "Bias inputs loaded"))
            ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait load"))

        ops.append(
            cfg_seti(
                CsrId.CSR_VEC_SHAPE,
                pack_csr_vec_shape(rows=1, vec_len=cfg.n_valid, row_stride_lines=row_stride, row_bcast_en=0),
                f"VEC bias 1x{cfg.n_valid}",
            )
        )
        bias_base = spec.l1_bufs["bias"].base_line
        if cfg.m_valid == 1:
            vec_start_idx = len(ops)
            vec_end_idx = vec_start_idx
            ops.append(
                vec_add(
                    spec.l1_bufs["out"].base_line,
                    spec.l1_bufs["a"].base_line,
                    bias_base,
                    dtype=DType.INT8,
                    src1_scalar=0,
                    sat_en=1,
                    comment="BiasAdd single row",
                )
            )
        else:
            lvl = cfg.vec_loop_lvl
            s_x, s_y = spec.agu_slots[0], spec.agu_slots[1]
            ops.append(agu_init_l1(s_x, spec.l1_bufs["a"].base_line, comment="AGU bias X"))
            ops.append(agu_init_l1(s_y, spec.l1_bufs["out"].base_line, comment="AGU bias Y"))
            ops.append(agu_step(s_x, lvl, row_stride, comment="STEP X"))
            ops.append(agu_step(s_y, lvl, row_stride, comment="STEP Y"))
            vec_start_idx = len(ops)
            ops.append(loop_begin(lvl, cfg.m_valid, end_pc_off=2, comment=f"Bias row loop x{cfg.m_valid}"))
            ops.append(
                vec_add(
                    agu_alias(s_y),
                    agu_alias(s_x),
                    bias_base,
                    dtype=DType.INT8,
                    src1_scalar=0,
                    sat_en=1,
                    comment="BiasAdd row",
                )
            )
            vec_end_idx = len(ops)
            ops.append(loop_end(lvl, agu_update_mask=(1 << s_x) | (1 << s_y), comment="Bias loop end"))

        if cfg.out_to_ddr:
            e_v2s = cfg.events["vec_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid)
            ops.append(set_event(PipeId.VEC, 1 << e_v2s, "VEC bias done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_v2s, consume=1, comment="ST wait VEC"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "ST INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, row_stride), "ST stride"))
            tma_st_idx = len(ops)
            ops.append(
                tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), spec.l1_bufs["out"].base_line, comment="Store Out")
            )

        anchors: List[SyncAnchor] = []
        if ld_a_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", ld_a_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", ld_a_idx, loop_depth=0))
        if ld_bias_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "bias", ld_bias_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "bias", ld_bias_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "a", vec_start_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "a", vec_end_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "bias", vec_start_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "bias", vec_end_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_start", "VEC", "out", vec_start_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_end", "VEC", "out", vec_end_idx, loop_depth=0))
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


class ReluInt8Kernel(MicroKernelTemplate):
    """Standalone quantized ReLU: Out[m, n] = max(X[m, n], relu_zp)."""

    op_kind = "relu_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"M": "elementwise", "N": "elementwise"},
            splittable_axes=("M", "N"),
            reduction_axes=(),
            online_reduction_mode="none",
            uses_acc=False,
            supported_ranks=(2,),
            cascadable_in=True,
            cascadable_out=True,
            role_specs=(
                TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("M",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"a": "ND"},
            output_layout="ND",
            supported_dtypes=(("INT8", "INT8", "INT8"),),
            weight_pack_format="NONE",
            has_weight_packer=False,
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
        mv = m_valid if m_valid is not None else m_tile
        nv = n_valid if n_valid is not None else n_tile
        row_stride = ceil_div(nv, L1_LINE_BYTES)
        bufs = {
            "a": BufferDemand(lines=mv * row_stride, bank_group=0),
            "out": BufferDemand(lines=mv * row_stride, bank_group=2),
        }
        return make_resource_demand(
            bufs,
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            lut_bytes=0,
            agu_slots=0,
            srf_regs=0 if relu_zp == 0 else 1,
            event_slots=(5, 13),
            intra_event_count=2,
            hw_loop_levels=0,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=(),
            ppu_epilogue_order=(),
            supported_sharding_modes=("NONE", "DP_M", "DP_N"),
            requires_cross_core_reduce=False,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        _check_vec_common(spec, cfg)
        if not cfg.a_in_l1 and "tma_to_vec" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "TMA load requires event 'tma_to_vec'")
        if not (-128 <= cfg.relu_zp <= 127):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"relu_zp={cfg.relu_zp} out of [-128, 127]")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        ops: List[KernelOp] = []
        row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)
        ld_a_idx: Optional[int] = None
        tma_st_idx: Optional[int] = None

        if not cfg.a_in_l1:
            e_t2v = cfg.events["tma_to_vec"]
            ext_stride_a = cfg.ext_strides_b.get("a", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD X INT8"))
            ops.append(
                cfg_seti(
                    CsrId.CSR_TMA_LD_SHAPE,
                    pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, cfg.act_zp & 0xFF),
                    "LD X shape",
                )
            )
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_a, row_stride), "LD X stride"))
            ld_a_idx = len(ops)
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["a"], spec.l1_bufs["a"].base_line, cfg.ext_offsets.get("a", 0), zero_pad_en=1, comment="Load X")
            )
            ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "ReLU input loaded"))
            ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait load"))

        if cfg.relu_zp == 0:
            sreg_zp = SCALAR_BASE  # S0 = hardwired ZERO
        else:
            sreg_zp = SCALAR_BASE + 4  # S4
            ops.append(movi(sreg_zp, cfg.relu_zp & 0xFFFF_FFFF, is_fp16_low=0, comment=f"S4 = relu_zp({cfg.relu_zp})"))

        ops.append(
            cfg_seti(
                CsrId.CSR_VEC_SHAPE,
                pack_csr_vec_shape(rows=cfg.m_valid, vec_len=cfg.n_valid, row_stride_lines=row_stride, row_bcast_en=0),
                f"VEC ReLU {cfg.m_valid}x{cfg.n_valid}",
            )
        )
        vec_idx = len(ops)
        ops.append(
            vec_max(
                spec.l1_bufs["out"].base_line,
                spec.l1_bufs["a"].base_line,
                sreg_zp,
                dtype=DType.INT8,
                src1_scalar=1,
                comment="ReLU VEC_MAX",
            )
        )

        if cfg.out_to_ddr:
            e_v2s = cfg.events["vec_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid)
            ops.append(set_event(PipeId.VEC, 1 << e_v2s, "VEC ReLU done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_v2s, consume=1, comment="ST wait VEC"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "ST INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, row_stride), "ST stride"))
            tma_st_idx = len(ops)
            ops.append(
                tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), spec.l1_bufs["out"].base_line, comment="Store Out")
            )

        anchors: List[SyncAnchor] = []
        if ld_a_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", ld_a_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", ld_a_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "a", vec_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "a", vec_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_start", "VEC", "out", vec_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_end", "VEC", "out", vec_idx, loop_depth=0))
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


class ResidualAddInt8Kernel(MicroKernelTemplate):
    """Standalone saturating elementwise INT8 Residual Add: Out = sat_i8(A + Res)."""

    op_kind = "residual_add_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"M": "elementwise", "N": "elementwise"},
            splittable_axes=("M", "N"),
            reduction_axes=(),
            online_reduction_mode="none",
            uses_acc=False,
            supported_ranks=(2,),
            cascadable_in=True,
            cascadable_out=True,
            role_specs=(
                TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("res", "in", input_index=1, l1_bg=3),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("M",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"a": "ND", "res": "ND"},
            output_layout="ND",
            supported_dtypes=(("INT8", "INT8", "INT8"),),
            weight_pack_format="NONE",
            has_weight_packer=False,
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
        mv = m_valid if m_valid is not None else m_tile
        nv = n_valid if n_valid is not None else n_tile
        row_stride = ceil_div(nv, L1_LINE_BYTES)
        bufs = {
            "a": BufferDemand(lines=mv * row_stride, bank_group=0),
            "res": BufferDemand(lines=mv * row_stride, bank_group=3),
            "out": BufferDemand(lines=mv * row_stride, bank_group=2),
        }
        return make_resource_demand(
            bufs,
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            lut_bytes=0,
            agu_slots=0,
            srf_regs=0,
            event_slots=(5, 13),
            intra_event_count=2,
            hw_loop_levels=0,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=(),
            ppu_epilogue_order=(),
            supported_sharding_modes=("NONE", "DP_M", "DP_N"),
            requires_cross_core_reduce=False,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        row_stride = _check_vec_common(spec, cfg)
        if "res" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "residual_add_int8 requires l1_bufs['res']")
        if spec.l1_bufs["res"].line_count < cfg.m_valid * row_stride:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['res'] has {spec.l1_bufs['res'].line_count} < {cfg.m_valid * row_stride} lines",
            )
        if not cfg.res_in_l1 and "res" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['res']")
        if (not cfg.a_in_l1 or not cfg.res_in_l1) and "tma_to_vec" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "TMA load requires event 'tma_to_vec'")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        ops: List[KernelOp] = []
        row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)
        loaded = False
        ld_a_idx: Optional[int] = None
        ld_res_idx: Optional[int] = None
        tma_st_idx: Optional[int] = None

        if not cfg.a_in_l1:
            ext_stride_a = cfg.ext_strides_b.get("a", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD A INT8"))
            ops.append(
                cfg_seti(
                    CsrId.CSR_TMA_LD_SHAPE,
                    pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, cfg.act_zp & 0xFF),
                    "LD A shape",
                )
            )
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_a, row_stride), "LD A stride"))
            ld_a_idx = len(ops)
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["a"], spec.l1_bufs["a"].base_line, cfg.ext_offsets.get("a", 0), zero_pad_en=1, comment="Load A")
            )
            loaded = True

        if not cfg.res_in_l1:
            ext_stride_res = cfg.ext_strides_b.get("res", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD Res INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "LD Res shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_res, row_stride), "LD Res stride"))
            ld_res_idx = len(ops)
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["res"], spec.l1_bufs["res"].base_line, cfg.ext_offsets.get("res", 0), zero_pad_en=1, comment="Load Res")
            )
            loaded = True

        if loaded:
            e_t2v = cfg.events["tma_to_vec"]
            ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "Res inputs loaded"))
            ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait load"))

        ops.append(
            cfg_seti(
                CsrId.CSR_VEC_SHAPE,
                pack_csr_vec_shape(rows=cfg.m_valid, vec_len=cfg.n_valid, row_stride_lines=row_stride, row_bcast_en=0),
                f"VEC ResAdd {cfg.m_valid}x{cfg.n_valid}",
            )
        )
        vec_idx = len(ops)
        ops.append(
            vec_add(
                spec.l1_bufs["out"].base_line,
                spec.l1_bufs["a"].base_line,
                spec.l1_bufs["res"].base_line,
                dtype=DType.INT8,
                src1_scalar=0,
                sat_en=1,
                comment="Residual VEC_ADD",
            )
        )

        if cfg.out_to_ddr:
            e_v2s = cfg.events["vec_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid)
            ops.append(set_event(PipeId.VEC, 1 << e_v2s, "VEC ResAdd done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_v2s, consume=1, comment="ST wait VEC"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "ST INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, row_stride), "ST stride"))
            tma_st_idx = len(ops)
            ops.append(
                tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), spec.l1_bufs["out"].base_line, comment="Store Out")
            )

        anchors: List[SyncAnchor] = []
        if ld_a_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", ld_a_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", ld_a_idx, loop_depth=0))
        if ld_res_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "res", ld_res_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "res", ld_res_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "a", vec_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "a", vec_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "res", vec_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "res", vec_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_start", "VEC", "out", vec_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_end", "VEC", "out", vec_idx, loop_depth=0))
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


# ── Built-in Tier-1 & Tier-2 TacticPool Registrations for P1 VEC Ops ──

_VEC_KERNELS_FOR_TACTICS: Dict[str, MicroKernelTemplate] = {
    "bias_add_int8": BiasAddInt8Kernel(),
    "relu_int8": ReluInt8Kernel(),
    "residual_add_int8": ResidualAddInt8Kernel(),
}


def _build_vec_proposal(
    op_kind: str,
    env: TacticEnv,
    *,
    tactic_id: str,
    tier: int,
    cascade_in: bool,
    cascade_out: bool,
    cost_cache: Optional[TacticCostCache],
    notes: str = "",
) -> Optional[TacticProposal]:
    l1_kb = int(env.sku_params["l1_kb"])
    l1_max_lines = (l1_kb * 1024) // L1_LINE_BYTES
    bg_lines = l1_max_lines // COMMON_PARAMS["L1_BANK_GROUPS"]
    axi_bpc = int(env.sku_params["axi_data_bits"]) // 8

    # Non-ACC VEC ops tile up to single Bank Group L1 capacity (no artificial ACC 16 KB / n_t <= 256 cap)
    ext = env.external_tile_constraints
    n_aligned = align_up(env.n_total, N0)
    max_n_by_bg = (bg_lines // M0) * L1_LINE_BYTES
    if "N" in ext:
        n_t = int(ext["N"])
        if n_t <= 0:
            return None
    else:
        n_t = min(n_aligned, max(N0, (max_n_by_bg // N0) * N0))
    lines_per_row = ceil_div(n_t, L1_LINE_BYTES)
    max_m_by_bg = (bg_lines // max(1, lines_per_row) // M0) * M0
    if "M" in ext:
        m_t = int(ext["M"])
        if m_t <= 0:
            return None
    else:
        m_t = min(align_up(env.m_total, M0), max(M0, max_m_by_bg))

    m_chunks = ceil_div(env.m_total, m_t)
    n_chunks = ceil_div(env.n_total, n_t)
    if (cascade_in or cascade_out) and (n_chunks > 1 or (m_chunks > 1 and "M" not in ext)):
        return None

    kernel = _VEC_KERNELS_FOR_TACTICS[op_kind]
    demand = kernel.resources(m_t, 1, n_t, act_zp=env.act_zp, relu_zp=env.relu_zp)
    if any(bg > bg_lines for bg in demand.l1_bg_lines) or demand.l1_total_lines > l1_max_lines:
        return None

    tile_elems = min(env.m_total, m_t) * min(env.n_total, n_t)
    t_ld_a = 0 if cascade_in else estimate_t_tma_ld(tile_elems, axi_bpc)
    t_ld_aux = 0
    aux_bytes = 0
    if op_kind == "bias_add_int8":
        aux_bytes = min(env.n_total, n_t)
        t_ld_aux = estimate_t_tma_ld(aux_bytes, axi_bpc)
    elif op_kind == "residual_add_int8":
        aux_bytes = tile_elems
        t_ld_aux = estimate_t_tma_ld(aux_bytes, axi_bpc)

    t_tma_ld = t_ld_a + t_ld_aux
    t_vec = estimate_t_vec(tile_elems, passes=1)
    t_tma_st = 0 if cascade_out else estimate_t_tma_st(tile_elems, axi_bpc)
    total_cycles = m_chunks * n_chunks * (t_tma_ld + t_vec + t_tma_st)
    ddr_read_bytes = m_chunks * n_chunks * ((0 if cascade_in else tile_elems) + aux_bytes)

    cost_source = "analytical"
    if cost_cache is not None:
        total_cycles, cost_source = cost_cache.resolve_cycles(
            env.sku_name, op_kind, tactic_id, env.shape_key, total_cycles
        )

    bindings: List[TensorBinding] = [
        TensorBinding(
            name="a",
            loc="L1" if cascade_in else "DDR",
            already_loaded=cascade_in,
            keep_in_l1=False,
            bank_group=0,
        ),
        TensorBinding(
            name="out",
            loc="L1" if cascade_out else "DDR",
            already_loaded=False,
            keep_in_l1=cascade_out,
            bank_group=2,
        ),
    ]
    if op_kind == "bias_add_int8":
        bindings.append(TensorBinding(name="bias", loc="DDR", already_loaded=False, keep_in_l1=False, bank_group=3))
    elif op_kind == "residual_add_int8":
        bindings.append(TensorBinding(name="res", loc="DDR", already_loaded=False, keep_in_l1=False, bank_group=3))

    candidate_layouts: Dict[str, str] = {"a": "ND", "out": "ND"}
    if op_kind == "bias_add_int8":
        candidate_layouts["bias"] = "1D"
    elif op_kind == "residual_add_int8":
        candidate_layouts["res"] = "ND"

    return TacticProposal(
        op_kind=op_kind,
        tactic_id=tactic_id,
        tier=tier,
        m_tile=m_t,
        k_tile=1,
        n_tile=n_t,
        m_chunks=m_chunks,
        k_chunks=1,
        n_chunks=n_chunks,
        loop_order="MN",
        inter_tile_pp=False,
        resources=demand,
        expected_bindings=tuple(bindings),
        pipe_cycles=PipeCycleBreakdown(
            t_tma_ld=t_tma_ld,
            t_mxu=0,
            t_ppu=0,
            t_vec=t_vec,
            t_tma_st=t_tma_st,
            total_cycles=total_cycles,
            cost_source=cost_source,
        ),
        ddr_read_bytes=ddr_read_bytes,
        est_mfu=0.0,
        notes=notes,
        tile_axes={"M": m_t, "N": n_t},
        chunk_axes={"M": m_chunks, "N": n_chunks},
        strip_axis="M",
        strip_row_stride_lines=lines_per_row,
        candidate_layouts=candidate_layouts,
    )


def _register_vec_tactics(op_kind: str) -> None:
    @register_tactic(op_kind, "tier1_vec_row_strip", tier=1)
    def _tier1(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
        prop = _build_vec_proposal(
            op_kind,
            env,
            tactic_id="tier1_vec_row_strip",
            tier=1,
            cascade_in=False,
            cascade_out=False,
            cost_cache=cost_cache,
            notes="Tier-1 universal row-strip fallback (no ACC 16 KB cap)",
        )
        return [prop] if prop is not None else []

    @register_tactic(op_kind, "tier2_vec_l1_cascade", tier=2)
    def _tier2_cascade(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
        if not (env.cascade_in_l1 or env.cascade_out_l1):
            return []
        prop = _build_vec_proposal(
            op_kind,
            env,
            tactic_id="tier2_vec_l1_cascade",
            tier=2,
            cascade_in=env.cascade_in_l1,
            cascade_out=env.cascade_out_l1,
            cost_cache=cost_cache,
            notes="Tier-2 zero-DDR L1 cascaded VEC strip",
        )
        return [prop] if prop is not None else []


for _vec_op in ("bias_add_int8", "relu_int8", "residual_add_int8"):
    _register_vec_tactics(_vec_op)
