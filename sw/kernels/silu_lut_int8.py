"""SiluLutInt8Kernel (op_kind='silu_lut_int8') — Phase 2A-2 256-entry 0-ULP LUT_SRAM 8-Bank VEC_SFU micro-kernel.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §2.2, §3.1, §3.2, §3.3, §4.8
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/common/shape_key.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sw.common.hw_cost_primitives import (
    TILE_CTRL_OVERHEAD_CYC,
    estimate_t_tma_ld,
    estimate_t_tma_st,
)
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.schedule_ir import (
    LUT_BANK_ACTIVE_LINES,
    LUT_BANK_STRIDE_LINES,
    LUT_NUM_BANKS,
    LUT_SRAM_BASE,
    LUT_SRAM_END,
    TensorBinding,
    TileSpec,
    lut_bank_base_line,
)

from .base import (
    L1_LINE_BYTES,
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
    ceil_div,
    cfg_seti,
    dtype_from_name,
    make_resource_demand,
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
    vec_sfu,
    wait_event,
)
from .tactic_cost_cache import TacticCostCache

LUT_TABLE_BYTES = 256
LUT_SFU_BANK_BASE_FUNC_ID = 8
LUT_SFU_ELEMS_PER_CYC = 8
LUT_BANK_SWITCH_CYC = 8
LUT_SFU_DRAIN_CYC = 3


def estimate_t_sfu(num_elements: int, *, bank_switch: bool = False) -> int:
    """Closed-form T_SFU = 8 * I_bank_switch + ceil(N_elem / 8) + 3 (p1_kernels_lld.md §2.2)."""
    if num_elements <= 0:
        return 0
    return (LUT_BANK_SWITCH_CYC if bank_switch else 0) + ceil_div(num_elements, LUT_SFU_ELEMS_PER_CYC) + LUT_SFU_DRAIN_CYC


class SiluLutInt8Kernel(MicroKernelTemplate):
    """Phase 2A-2 256-entry LUT_SRAM + VEC_SFU(8..15) micro-kernel (SiLU / GELU / HardSwish / AffineRequant)."""

    op_kind = "silu_lut_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"N": "elementwise", "H": "elementwise", "W": "elementwise", "C": "elementwise"},
            splittable_axes=("H", "W", "C"),
            reduction_axes=(),
            online_reduction_mode="none",
            uses_acc=False,
            supported_ranks=(2, 4),
            cascadable_in=True,
            cascadable_out=True,
            role_specs=(
                TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("H",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"a": "NHWC"},
            output_layout="NHWC",
            supported_dtypes=(
                ("INT8", "INT8", "INT8"),
                ("UINT8", "UINT8", "UINT8"),
            ),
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
        lut_const_id: Optional[str] = None,
        in_place: bool = False,
    ) -> ResourceDemand:
        mv = m_valid if m_valid is not None else m_tile
        nv = n_valid if n_valid is not None else n_tile
        row_stride = ceil_div(nv, L1_LINE_BYTES)
        bufs: Dict[str, BufferDemand] = {
            "a": BufferDemand(lines=mv * row_stride, bank_group=2 if in_place else 0, lut_bytes=LUT_TABLE_BYTES, lut_const_id=lut_const_id),
        }
        if not in_place:
            bufs["out"] = BufferDemand(lines=mv * row_stride, bank_group=2)
        return make_resource_demand(
            bufs,
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            lut_bytes=LUT_TABLE_BYTES,
            agu_slots=0,
            srf_regs=0,
            event_slots=(0, 1),
            intra_event_count=2,
            hw_loop_levels=0,
            lut_const_id=lut_const_id,
        )

    def resources_for_axes(
        self,
        tile_axes: Dict[str, int],
        chunk_axes: Dict[str, int],
        env: TacticEnv,
    ) -> ResourceDemand:
        attrs = env.op_attrs or {}
        lut_cid = attrs.get("lut_const_id")
        if "H" in tile_axes and "W" in tile_axes:
            mv = int(tile_axes["H"]) * int(tile_axes["W"])
        else:
            mv = int(tile_axes.get("M", env.m_total or 32))
        nv = int(tile_axes.get("C", tile_axes.get("N", env.n_total or 128)))
        in_place = env.consumer_count_out <= 1 and env.cascade_in_l1
        return self.resources(mv, 1, nv, lut_const_id=lut_cid, in_place=in_place)

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=(),
            ppu_epilogue_order=(),
            supported_sharding_modes=("NONE", "DP_H", "DP_C"),
            requires_cross_core_reduce=False,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        in_place = bool((spec.extra or {}).get("in_place", False))
        if "a" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "silu_lut_int8 requires l1_bufs['a']")
        if not in_place and "out" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "silu_lut_int8 requires l1_bufs['out'] unless in_place=True")
        row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)
        need_lines = cfg.m_valid * row_stride
        if spec.l1_bufs["a"].line_count < need_lines:
            raise KernelValidationError("E_KRN_L1_SIZE_SHORT", f"l1_bufs['a'] has {spec.l1_bufs['a'].line_count} < {need_lines}")
        if not in_place and spec.l1_bufs["out"].line_count < need_lines:
            raise KernelValidationError("E_KRN_L1_SIZE_SHORT", f"l1_bufs['out'] has {spec.l1_bufs['out'].line_count} < {need_lines}")

        # LUT_SRAM bank & metadata validation
        if not spec.lut_const_id or not isinstance(spec.lut_const_id, str) or not spec.lut_const_id.strip():
            raise KernelValidationError("E_KRN_BUF_MISSING", "silu_lut_int8 requires non-empty lut_const_id")
        if spec.lut_bank_id is None or isinstance(spec.lut_bank_id, bool) or not (0 <= spec.lut_bank_id < LUT_NUM_BANKS):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"silu_lut_int8 requires lut_bank_id in [0..{LUT_NUM_BANKS - 1}], got {spec.lut_bank_id!r}",
            )
        lut_base = lut_bank_base_line(spec.lut_bank_id)
        if lut_base < LUT_SRAM_BASE or (lut_base + LUT_BANK_ACTIVE_LINES) > (LUT_SRAM_END + 1):
            raise KernelValidationError(
                "E_KRN_L1_OOB_OR_OVERLAP",
                f"LUT_SRAM span [{lut_base:#x}, {lut_base + LUT_BANK_ACTIVE_LINES:#x}) out of [{LUT_SRAM_BASE:#x}, {LUT_SRAM_END:#x}]",
            )

        if not cfg.a_in_l1 and "a" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['a']")
        if not spec.lut_already_loaded:
            lut_bid = spec.ext_base_ids.get("lut", 6)
            if not (0 <= lut_bid < 8):
                raise KernelValidationError("E_KRN_EXT_BASE_INVALID", f"Invalid ext_base_ids['lut']={lut_bid}")
            if "tma_to_vec" not in cfg.events:
                raise KernelValidationError(
                    "E_KRN_EVENT_INVALID",
                    "lut_already_loaded=False requires TMA_LD -> VEC event 'tma_to_vec' before VEC_SFU",
                )
        if not cfg.a_in_l1 and "tma_to_vec" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "Loading activation requires event 'tma_to_vec'")
        if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['out']")
        if cfg.out_to_ddr and "vec_to_st" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "out_to_ddr=True requires event 'vec_to_st'")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        ops: List[KernelOp] = []
        anchors: List[SyncAnchor] = []

        act_dt = dtype_from_name(spec.act_dtype)
        in_place = bool((spec.extra or {}).get("in_place", False))
        a_base = spec.l1_bufs["a"].base_line
        out_base = a_base if in_place else spec.l1_bufs["out"].base_line
        row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)

        bank_id = int(spec.lut_bank_id)
        lut_base = lut_bank_base_line(bank_id)  # 0xE000 + b * 16
        sfu_func_id = LUT_SFU_BANK_BASE_FUNC_ID + bank_id  # 8 + b

        ld_a_idx: Optional[int] = None
        ld_lut_idx: Optional[int] = None
        did_ld = False

        if not cfg.a_in_l1:
            ext_stride_a = cfg.ext_strides_b.get("a", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(act_dt)), f"LUT LD_A {spec.act_dtype}"))
            ops.append(
                cfg_seti(
                    CsrId.CSR_TMA_LD_SHAPE,
                    pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, cfg.act_zp & 0xFF),
                    "LUT LD_A shape",
                )
            )
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_a, row_stride), "LUT LD_A stride"))
            ld_a_idx = len(ops)
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["a"],
                    a_base,
                    cfg.ext_offsets.get("a", 0),
                    zero_pad_en=1,
                    comment="Load activation for VEC_SFU",
                )
            )
            did_ld = True

        # Path A: Bank miss (lut_already_loaded=False) -> TMA_LOAD_2D(base6 -> 0xE000+b*16, 8 Lines=256B)
        if not spec.lut_already_loaded:
            lut_base_id = spec.ext_base_ids.get("lut", 6)
            lut_ext_off = cfg.ext_offsets.get("lut", 0)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(act_dt)), "LD LUT_SRAM attr"))
            ops.append(
                cfg_seti(
                    CsrId.CSR_TMA_LD_SHAPE,
                    pack_csr_tma_shape(LUT_BANK_ACTIVE_LINES, L1_LINE_BYTES, 0),
                    "LD LUT_SRAM 8 Lines = 256B",
                )
            )
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(L1_LINE_BYTES, 1), "LD LUT_SRAM stride"))
            ld_lut_idx = len(ops)
            ops.append(
                tma_load_2d_lit(
                    lut_base_id,
                    lut_base,
                    lut_ext_off,
                    zero_pad_en=0,
                    comment=f"Load 256B LUT ({spec.lut_const_id}) -> LUT_SRAM Bank {bank_id} ({lut_base:#06x})",
                )
            )
            did_ld = True

        # Mandatory TMA_LD -> VEC virtual event sync before VEC_SFU whenever activation or LUT was loaded
        if did_ld:
            e_t2v = cfg.events["tma_to_vec"]
            ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "TMA_LD -> VEC (LUT/Act ready)"))
            ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait TMA_LD"))

        # Path B (lut_already_loaded=True) lands straight here with zero TMA_LOAD_2D for LUT
        ops.append(
            cfg_seti(
                CsrId.CSR_VEC_SHAPE,
                pack_csr_vec_shape(rows=cfg.m_valid, vec_len=cfg.n_valid, row_stride_lines=row_stride, row_bcast_en=0),
                f"VEC_SFU LUT {cfg.m_valid}x{cfg.n_valid}",
            )
        )
        sfu_idx = len(ops)
        ops.append(
            vec_sfu(
                out_base,
                a_base,
                sfu_func_id=sfu_func_id,
                dtype=int(act_dt),
                comment=f"VEC_SFU(LUT_BANK{bank_id}={sfu_func_id}, 0-ULP 8 elems/cyc)",
            )
        )

        tma_st_idx: Optional[int] = None
        if cfg.out_to_ddr:
            e_v2s = cfg.events["vec_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid)
            ops.append(set_event(PipeId.VEC, 1 << e_v2s, "VEC_SFU done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_v2s, consume=1, comment="ST wait VEC_SFU"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(act_dt)), f"ST {spec.act_dtype}"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, row_stride), "ST stride"))
            tma_st_idx = len(ops)
            ops.append(tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), out_base, comment="LUT TMA_STORE_2D"))

        if ld_a_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "a", ld_a_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "a", ld_a_idx, loop_depth=0))
        if ld_lut_idx is not None:
            anchors.append(SyncAnchor("l1_write_start", "TMA_LD", "lut", ld_lut_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_write_end", "TMA_LD", "lut", ld_lut_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "a", sfu_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "a", sfu_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_start", "VEC", "lut", sfu_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_read_end", "VEC", "lut", sfu_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_start", "VEC", "out", sfu_idx, loop_depth=0))
        anchors.append(SyncAnchor("l1_write_end", "VEC", "out", sfu_idx, loop_depth=0))
        if tma_st_idx is not None:
            anchors.append(SyncAnchor("l1_read_start", "TMA_ST", "out", tma_st_idx, loop_depth=0))
            anchors.append(SyncAnchor("l1_read_end", "TMA_ST", "out", tma_st_idx, loop_depth=0))

        used_evts = validate_segment_events(ops)
        seg = KernelSegment(ops=tuple(ops), anchors=tuple(anchors), used_events=used_evts, intra_event_count=len(used_evts))
        seg.validate()
        return seg


def _extract_lut_env(env: TacticEnv) -> Dict[str, Any]:
    attrs = env.op_attrs or {}
    if "a" in env.tensor_shapes and env.tensor_shapes["a"].is_nhwc_4d:
        _, h, w, c = env.tensor_shapes["a"].nhwc_dims
        m_total = h * w
        n_total = c
    else:
        m_total = env.m_total or int(attrs.get("H", 80)) * int(attrs.get("W", 80))
        n_total = env.n_total or int(attrs.get("C", 128))
    lut_cid = attrs.get("lut_const_id", "lut_silu_default")
    return {"M": max(1, m_total), "N": max(1, n_total), "lut_const_id": lut_cid}


@register_tactic("silu_lut_int8", "tier1_silu_lut_256", tier=1)
def _tactic_silu_lut_tier1(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    info = _extract_lut_env(env)
    m_total, n_total, lut_cid = info["M"], info["N"], info["lut_const_id"]
    m_tile = min(32, m_total)
    fam = SiluLutInt8Kernel()
    res = fam.resources(m_tile, 1, n_total, lut_const_id=lut_cid, in_place=False)
    axi_bpc = int(env.sku_params.get("axi_data_bits", 256)) // 8
    resident = env.find_resident_lut_bank(lut_cid) is not None
    lut_ld_bytes = 0 if resident else LUT_TABLE_BYTES
    ddr_read_bytes = (0 if env.cascade_in_l1 else m_total * n_total) + lut_ld_bytes
    t_ld = estimate_t_tma_ld(ddr_read_bytes, axi_bpc)
    t_vec = estimate_t_sfu(m_total * n_total, bank_switch=not resident)
    t_st = 0 if env.cascade_out_l1 else estimate_t_tma_st(m_total * n_total, axi_bpc)
    total = max(t_ld, t_vec, t_st) + TILE_CTRL_OVERHEAD_CYC
    return [
        TacticProposal(
            op_kind="silu_lut_int8",
            tactic_id="tier1_silu_lut_256",
            tier=1,
            m_tile=m_tile,
            k_tile=1,
            n_tile=n_total,
            m_chunks=ceil_div(m_total, m_tile),
            k_chunks=1,
            n_chunks=1,
            loop_order="MN",
            inter_tile_pp=False,
            resources=res,
            expected_bindings=(
                TensorBinding("a", loc="L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=0),
                TensorBinding("out", loc="L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
            ),
            pipe_cycles=PipeCycleBreakdown(t_ld, 0, 0, t_vec, t_st, total, "analytical"),
            ddr_read_bytes=ddr_read_bytes,
            est_mfu=0.0,
            notes="Tier-1 256-entry 0-ULP LUT_SRAM + VEC_SFU(8..15)",
            tile_axes={"M": m_tile, "C": n_total, "N": n_total},
            chunk_axes={"M": ceil_div(m_total, m_tile), "K": 1, "N": 1},
            strip_axis="H",
            candidate_layouts={"a": "NHWC", "out": "NHWC"},
        )
    ]


@register_tactic("silu_lut_int8", "tier2_silu_lut_resident_8bank", tier=2)
def _tactic_silu_lut_resident(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    """Tier-2 resident 8-Bank LUT reuse + single-consumer in-place L1 cascade."""
    info = _extract_lut_env(env)
    m_total, n_total, lut_cid = info["M"], info["N"], info["lut_const_id"]
    if env.find_resident_lut_bank(lut_cid) is None and not env.cascade_in_l1:
        return []
    m_tile = min(64, m_total)
    in_place = env.consumer_count_out <= 1 and env.cascade_in_l1
    fam = SiluLutInt8Kernel()
    res = fam.resources(m_tile, 1, n_total, lut_const_id=lut_cid, in_place=in_place)
    axi_bpc = int(env.sku_params.get("axi_data_bits", 256)) // 8
    resident = env.find_resident_lut_bank(lut_cid) is not None
    ddr_read_bytes = (0 if env.cascade_in_l1 else m_total * n_total) + (0 if resident else LUT_TABLE_BYTES)
    t_ld = estimate_t_tma_ld(ddr_read_bytes, axi_bpc)
    t_vec = estimate_t_sfu(m_total * n_total, bank_switch=False)
    t_st = 0 if env.cascade_out_l1 else estimate_t_tma_st(m_total * n_total, axi_bpc)
    total = max(t_ld, t_vec, t_st) + 8
    return [
        TacticProposal(
            op_kind="silu_lut_int8",
            tactic_id="tier2_silu_lut_resident_8bank",
            tier=2,
            m_tile=m_tile,
            k_tile=1,
            n_tile=n_total,
            m_chunks=ceil_div(m_total, m_tile),
            k_chunks=1,
            n_chunks=1,
            loop_order="MN",
            inter_tile_pp=False,
            resources=res,
            expected_bindings=(
                TensorBinding("a", loc="L1" if env.cascade_in_l1 else "DDR", already_loaded=env.cascade_in_l1, bank_group=2 if in_place else 0),
                TensorBinding("out", loc="L1" if env.cascade_out_l1 else "DDR", keep_in_l1=env.cascade_out_l1, bank_group=2),
            ),
            pipe_cycles=PipeCycleBreakdown(t_ld, 0, 0, t_vec, t_st, total, "analytical"),
            ddr_read_bytes=ddr_read_bytes,
            est_mfu=0.0,
            notes="Tier-2 8-Bank LUT_SRAM resident hit (0 reload, 0 switch cyc, optional in-place)",
            tile_axes={"M": m_tile, "C": n_total, "N": n_total},
            chunk_axes={"M": ceil_div(m_total, m_tile), "K": 1, "N": 1},
            strip_axis="H",
            candidate_layouts={"a": "NHWC", "out": "NHWC"},
        )
    ]


__all__ = [
    "LUT_TABLE_BYTES",
    "LUT_SFU_BANK_BASE_FUNC_ID",
    "estimate_t_sfu",
    "SiluLutInt8Kernel",
]
