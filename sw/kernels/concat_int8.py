"""ConcatInt8Kernel (op_kind='concat_int8') — Phase 2A-2 Zero-Compute 3-Mode NHWC Channel Concatenation.

Design-Doc: sw/kernels/docs/p1_kernels_lld.md
Sections: §2.1, §2.2, §3.1, §3.2, §3.3, §4.9
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/common/shape_key.py, arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc

Implements the 3 zero-compute modes (p1_kernels_lld.md §4.9 Table 4-4):
- Mode A (`zero_copy`): 0 micro-kernel instructions (upstream strided writes into shared DDR buffer).
- Mode B (`l1_copy_2d`): on-chip `TMA_COPY_L1(mode_2d=1)` when inputs are in L1 and all `C_i * B_elem % 32 == 0`.
- Mode C (`ddr_strided`): fallback via `TMA_LOAD_2D` + strided `TMA_STORE_2D(ext_stride_B = C_total * B_elem)`.
Strictly emits ZERO MXU / PPU / VEC arithmetic instructions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from sw.common.hw_cost_primitives import (
    TILE_CTRL_OVERHEAD_CYC,
    estimate_t_tma_ld,
    estimate_t_tma_st,
)
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.schedule_ir import TensorBinding, TileSpec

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
    dtype_bytes,
    dtype_from_name,
    make_resource_demand,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    register_tactic,
    set_event,
    tma_copy_l1,
    tma_load_2d_lit,
    tma_store_2d_lit,
    validate_segment_events,
    wait_event,
)
from .tactic_cost_cache import TacticCostCache

VALID_CONCAT_MODES = frozenset({"auto", "zero_copy", "l1_copy_2d", "ddr_strided"})


def _extract_concat_cfg(spec: TileSpec, cfg: KernelExtraConfig) -> Dict[str, Any]:
    raw = dict((spec.extra or {}).get("concat_cfg", {}))
    axis = int(raw.get("axis", 3))
    channels_raw = raw.get("channels", ())
    if not isinstance(channels_raw, (tuple, list)) or len(channels_raw) < 2:
        raise KernelValidationError(
            "E_KRN_SHAPE_INVALID",
            f"concat_int8 requires concat_cfg['channels'] with >= 2 positive ints, got {channels_raw!r}",
        )
    channels: List[int] = []
    for ch in channels_raw:
        if isinstance(ch, bool) or not isinstance(ch, int) or ch <= 0:
            raise KernelValidationError("E_KRN_SHAPE_INVALID", f"Invalid concat channel size: {ch!r}")
        channels.append(ch)
    rows = int(raw.get("rows", cfg.m_valid))
    mode_req = str(raw.get("mode", "auto")).strip().lower()
    if mode_req not in VALID_CONCAT_MODES:
        raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"Invalid concat mode={mode_req!r}")
    zero_copy_eligible = bool(raw.get("zero_copy_eligible", False))
    branch_scales = raw.get("branch_scales")
    branch_zps = raw.get("branch_zps")
    return {
        "axis": axis,
        "channels": tuple(channels),
        "rows": rows,
        "mode_req": mode_req,
        "zero_copy_eligible": zero_copy_eligible,
        "branch_scales": branch_scales,
        "branch_zps": branch_zps,
    }


def _is_branch_in_l1(spec: TileSpec, cfg: KernelExtraConfig, role: str) -> bool:
    return (role in cfg.tensor_bindings and cfg.tensor_bindings[role].already_loaded) or bool(
        (spec.extra or {}).get("inputs_in_l1", False)
    )


def _resolve_concat_mode(spec: TileSpec, cfg: KernelExtraConfig, cc: Dict[str, Any]) -> str:
    elem_b = dtype_bytes(spec.act_dtype)
    all_line_aligned = all((c * elem_b) % L1_LINE_BYTES == 0 for c in cc["channels"])
    num_branches = len(cc["channels"])
    all_branches_in_l1 = all(
        f"in_{i}" in spec.l1_bufs and _is_branch_in_l1(spec, cfg, f"in_{i}")
        for i in range(num_branches)
    )
    req = cc["mode_req"]
    if req == "zero_copy":
        return "zero_copy"
    if req == "l1_copy_2d":
        if not all_line_aligned:
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID",
                f"concat_int8 l1_copy_2d requires every branch C_i*B_elem % 32 == 0, got channels={cc['channels']}",
            )
        return "l1_copy_2d"
    if req == "ddr_strided":
        return "ddr_strided"
    # Auto selection per Table 4-4
    if cc["zero_copy_eligible"]:
        return "zero_copy"
    if all_branches_in_l1 and all_line_aligned and "out" in spec.l1_bufs:
        return "l1_copy_2d"
    return "ddr_strided"


class ConcatInt8Kernel(MicroKernelTemplate):
    """Phase 2A-2 Zero-Compute 3-Mode NHWC Channel Concatenation micro-kernel."""

    op_kind = "concat_int8"

    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait:
        attrs = op_attrs or {}
        ch_attr = attrs.get("channels")
        num_in = len(ch_attr) if isinstance(ch_attr, (tuple, list)) and len(ch_attr) >= 2 else 4
        role_list: List[TensorRoleSpec] = [
            TensorRoleSpec(f"in_{i}", "in", input_index=i, optional=(i >= 2), l1_bg=i % 2)
            for i in range(max(4, num_in))
        ]
        role_list.append(TensorRoleSpec("out", "out", input_index=0, l1_bg=2))
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"N": "elementwise", "H": "elementwise", "W": "elementwise", "C": "concat"},
            splittable_axes=("H", "W"),
            reduction_axes=(),
            online_reduction_mode="none",
            uses_acc=False,
            supported_ranks=(4,),
            cascadable_in=True,
            cascadable_out=True,
            role_specs=tuple(role_list),
            cascadable_strip_axes=("H",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"in_0": "NHWC", "in_1": "NHWC"},
            output_layout="NHWC",
            supported_dtypes=(
                ("INT8", "INT8", "INT8"),
                ("UINT8", "UINT8", "UINT8"),
                ("FP16", "FP16", "FP16"),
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
        channels: Sequence[int] = (256, 256),
        mode: str = "l1_copy_2d",
        dtype: str = "INT8",
        inputs_in_l1: bool = False,
    ) -> ResourceDemand:
        if mode == "zero_copy":
            return make_resource_demand(
                {},
                uses_acc=False,
                acc_banks=0,
                acc_bytes=0,
                lut_bytes=0,
                agu_slots=0,
                srf_regs=0,
                event_slots=(),
                intra_event_count=0,
                hw_loop_levels=0,
            )
        rows = m_valid if m_valid is not None else m_tile
        elem_b = dtype_bytes(dtype)
        bufs: Dict[str, BufferDemand] = {}
        if mode == "l1_copy_2d":
            c_tot_lines = ceil_div(sum(channels) * elem_b, L1_LINE_BYTES)
            for idx, ch in enumerate(channels):
                bufs[f"in_{idx}"] = BufferDemand(lines=rows * ceil_div(ch * elem_b, L1_LINE_BYTES), bank_group=idx % 2)
            bufs["out"] = BufferDemand(lines=rows * c_tot_lines, bank_group=2)
            evts: Tuple[int, ...] = () if inputs_in_l1 else (0,)
        else:
            max_ch_lines = max(ceil_div(ch * elem_b, L1_LINE_BYTES) for ch in channels)
            bufs["in_0"] = BufferDemand(lines=rows * max_ch_lines, bank_group=0)
            evts = (0,)
        return make_resource_demand(
            bufs,
            uses_acc=False,
            acc_banks=0,
            acc_bytes=0,
            lut_bytes=0,
            agu_slots=0,
            srf_regs=0,
            event_slots=evts,
            intra_event_count=len(evts),
            hw_loop_levels=0,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=(),
            ppu_epilogue_order=(),
            supported_sharding_modes=("NONE", "DP_H"),
            requires_cross_core_reduce=False,
        )

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        cc = _extract_concat_cfg(spec, cfg)
        if cc["axis"] != 3:
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID", f"concat_int8 supports NHWC channel axis==3 only, got axis={cc['axis']}"
            )
        if cc["rows"] <= 0:
            raise KernelValidationError("E_KRN_SHAPE_INVALID", f"concat rows must be > 0, got {cc['rows']}")
        # Verify identical (scale, zp) across all branches when declared
        if cc["branch_scales"] is not None:
            scales = list(cc["branch_scales"])
            if len(scales) != len(cc["channels"]) or len(set(scales)) > 1:
                raise KernelValidationError(
                    "E_KRN_CSR_RANGE_ERR",
                    "concat_int8 requires all branches to share identical quant scale (insert silu_lut_int8 affine_requant first)",
                )
        if cc["branch_zps"] is not None:
            zps = list(cc["branch_zps"])
            if len(zps) != len(cc["channels"]) or len(set(zps)) > 1:
                raise KernelValidationError(
                    "E_KRN_CSR_RANGE_ERR",
                    "concat_int8 requires all branches to share identical quant zero_point",
                )

        mode = _resolve_concat_mode(spec, cfg, cc)
        elem_b = dtype_bytes(spec.act_dtype)
        rows = cc["rows"]
        if mode == "zero_copy":
            return
        if mode == "l1_copy_2d":
            if "out" not in spec.l1_bufs:
                raise KernelValidationError("E_KRN_BUF_MISSING", "concat l1_copy_2d requires l1_bufs['out']")
            if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
                raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "concat l1_copy_2d with out_to_ddr=True requires ext_base_ids['out']")
            c_tot_lines = sum(c * elem_b // L1_LINE_BYTES for c in cc["channels"])
            if spec.l1_bufs["out"].line_count < rows * c_tot_lines:
                raise KernelValidationError("E_KRN_L1_SIZE_SHORT", "l1_bufs['out'] too small for l1_copy_2d concat")
            needs_ddr_load = False
            for idx, ch in enumerate(cc["channels"]):
                role = f"in_{idx}"
                if role not in spec.l1_bufs:
                    raise KernelValidationError("E_KRN_BUF_MISSING", f"concat l1_copy_2d requires l1_bufs[{role!r}]")
                need = rows * (ch * elem_b // L1_LINE_BYTES)
                if spec.l1_bufs[role].line_count < need:
                    raise KernelValidationError("E_KRN_L1_SIZE_SHORT", f"l1_bufs[{role!r}] too small")
                if not _is_branch_in_l1(spec, cfg, role):
                    needs_ddr_load = True
                    if role not in spec.ext_base_ids and "a" not in spec.ext_base_ids:
                        raise KernelValidationError("E_KRN_EXT_BASE_INVALID", f"Missing ext_base_ids for DDR branch {role!r}")
            if needs_ddr_load and "tma_ld_to_st" not in cfg.events:
                raise KernelValidationError("E_KRN_EVENT_INVALID", "concat l1_copy_2d with DDR inputs requires event 'tma_ld_to_st'")
        else:  # ddr_strided
            if "out" not in spec.ext_base_ids:
                raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "concat ddr_strided requires ext_base_ids['out']")
            if "tma_ld_to_st" not in cfg.events:
                raise KernelValidationError("E_KRN_EVENT_INVALID", "concat ddr_strided requires event 'tma_ld_to_st'")
            for idx in range(len(cc["channels"])):
                role = f"in_{idx}"
                in_l1 = _is_branch_in_l1(spec, cfg, role)
                if not in_l1 and role not in spec.ext_base_ids and "a" not in spec.ext_base_ids:
                    raise KernelValidationError("E_KRN_EXT_BASE_INVALID", f"Missing ext_base_ids for branch {role!r}")
                if role not in spec.l1_bufs and "scratch" not in spec.l1_bufs and "in_0" not in spec.l1_bufs:
                    raise KernelValidationError("E_KRN_BUF_MISSING", f"Missing L1 staging buffer for branch {role!r}")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        return list(self.emit_segment(spec).ops)

    def emit_segment(self, spec: TileSpec) -> KernelSegment:
        cfg = self.validate(spec)
        cc = _extract_concat_cfg(spec, cfg)
        mode = _resolve_concat_mode(spec, cfg, cc)
        ops: List[KernelOp] = []
        anchors: List[SyncAnchor] = []

        if mode == "zero_copy":
            # Mode A: Zero-copy logical view -> 0 instructions, 0 events
            seg = KernelSegment(ops=(), anchors=(), used_events=(), intra_event_count=0)
            seg.validate()
            return seg

        act_dt = dtype_from_name(spec.act_dtype)
        elem_b = dtype_bytes(spec.act_dtype)
        rows = cc["rows"]
        channels = cc["channels"]
        c_total_bytes = sum(channels) * elem_b

        if mode == "l1_copy_2d":
            # Mode B: Load any non-L1-resident DDR branches via TMA_LOAD_2D, then on-chip TMA_COPY_L1(mode_2d=1)
            out_base = spec.l1_bufs["out"].base_line
            c_total_lines = c_total_bytes // L1_LINE_BYTES
            loaded_any = False

            for idx, ch in enumerate(channels):
                role = f"in_{idx}"
                if _is_branch_in_l1(spec, cfg, role):
                    continue
                in_base = spec.l1_bufs[role].base_line
                c_i_bytes = ch * elem_b
                c_i_lines = c_i_bytes // L1_LINE_BYTES
                in_bid = spec.ext_base_ids.get(role, spec.ext_base_ids.get("a", 4))
                in_ext_off = cfg.ext_offsets.get(role, 0)
                in_ext_stride = cfg.ext_strides_b.get(role, c_i_bytes)
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(act_dt)), f"Concat L1-copy LD {role}"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(rows, c_i_bytes, 0), f"Concat L1-copy LD shape {role}"))
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(in_ext_stride, c_i_lines), f"Concat L1-copy LD stride {role}"))
                ld_idx = len(ops)
                ops.append(tma_load_2d_lit(in_bid, in_base, in_ext_off, zero_pad_en=0, comment=f"Concat L1-copy load {role}"))
                anchors.append(SyncAnchor("l1_write_start", "TMA_LD", role, ld_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_write_end", "TMA_LD", role, ld_idx, loop_depth=0))
                loaded_any = True

            if loaded_any:
                e_l2s = cfg.events.get("tma_ld_to_st", 0)
                ops.append(set_event(PipeId.TMA_LD, 1 << e_l2s, "Concat L1-copy DDR inputs loaded"))
                ops.append(wait_event(PipeId.TMA_ST, 1 << e_l2s, consume=1, comment="TMA_ST wait Concat L1-copy loads"))

            dst_line_off = 0
            copy_first: Optional[int] = None
            copy_last: Optional[int] = None

            for idx, ch in enumerate(channels):
                role = f"in_{idx}"
                in_base = spec.l1_bufs[role].base_line
                c_i_bytes = ch * elem_b
                c_i_lines = c_i_bytes // L1_LINE_BYTES
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_ST_SHAPE,
                        pack_csr_tma_shape(rows=rows, row_bytes=c_i_bytes, pad_val=0),
                        f"Concat L1 copy branch {idx}: {rows}x{c_i_bytes}B",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_ST_STRIDE,
                        pack_csr_tma_stride(ext_stride_b=0, l1_stride_lines=c_total_lines),
                        f"Concat L1 dst_stride={c_total_lines}L",
                    )
                )
                c_idx = len(ops)
                ops.append(
                    tma_copy_l1(
                        out_base + dst_line_off,
                        in_base,
                        c_i_lines,
                        mode_2d=1,
                        comment=f"Concat TMA_COPY_L1(mode_2d=1) branch {idx}",
                    )
                )
                anchors.append(SyncAnchor("l1_read_start", "TMA_ST", role, c_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_read_end", "TMA_ST", role, c_idx, loop_depth=0))
                if copy_first is None:
                    copy_first = c_idx
                copy_last = c_idx
                dst_line_off += c_i_lines

            if copy_first is not None and copy_last is not None:
                anchors.append(SyncAnchor("l1_write_start", "TMA_ST", "out", copy_first, loop_depth=0))
                anchors.append(SyncAnchor("l1_write_end", "TMA_ST", "out", copy_last, loop_depth=0))

            if cfg.out_to_ddr:
                ext_stride_out = cfg.ext_strides_b.get("out", c_total_bytes)
                ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(act_dt)), f"ST {spec.act_dtype}"))
                ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(rows, c_total_bytes, 0), "Concat ST shape"))
                ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, c_total_lines), "Concat ST stride"))
                st_idx = len(ops)
                ops.append(tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), out_base, comment="Concat TMA_STORE_2D"))
                anchors.append(SyncAnchor("l1_read_start", "TMA_ST", "out", st_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_read_end", "TMA_ST", "out", st_idx, loop_depth=0))
        else:
            # Mode C: DDR strided fallback via TMA_LOAD_2D + strided TMA_STORE_2D(ext_stride_B = C_total)
            e_l2s = cfg.events["tma_ld_to_st"]
            e_s2l = cfg.events.get("tma_st_to_ld")
            out_ext_base = spec.ext_base_ids["out"]
            out_ext_off_root = cfg.ext_offsets.get("out", 0)
            ext_stride_out = cfg.ext_strides_b.get("out", c_total_bytes)
            byte_off = 0
            previously_stored_bases: set[int] = set()

            for idx, ch in enumerate(channels):
                role = f"in_{idx}"
                c_i_bytes = ch * elem_b
                c_i_lines = ceil_div(c_i_bytes, L1_LINE_BYTES)
                stage_role = role if role in spec.l1_bufs else ("scratch" if "scratch" in spec.l1_bufs else "in_0")
                stage_base = spec.l1_bufs[stage_role].base_line
                in_l1 = (role in cfg.tensor_bindings and cfg.tensor_bindings[role].already_loaded) or bool(
                    (spec.extra or {}).get("inputs_in_l1", False)
                )

                if not in_l1:
                    # WAR protection when reusing the same L1 staging buffer across branches
                    if stage_base in previously_stored_bases:
                        if e_s2l is None:
                            raise KernelValidationError(
                                "E_KRN_EVENT_INVALID",
                                "Reusing concat L1 scratch buffer across branches requires WAR event 'tma_st_to_ld'",
                            )
                        ops.append(set_event(PipeId.TMA_ST, 1 << e_s2l, f"Concat ST done reading scratch before {role}"))
                        ops.append(wait_event(PipeId.TMA_LD, 1 << e_s2l, consume=1, comment=f"LD wait WAR before {role}"))

                    in_bid = spec.ext_base_ids.get(role, spec.ext_base_ids.get("a", 4))
                    in_ext_off = cfg.ext_offsets.get(role, 0)
                    in_ext_stride = cfg.ext_strides_b.get(role, c_i_bytes)
                    ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(int(act_dt)), f"Concat LD {role}"))
                    ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(rows, c_i_bytes, 0), f"Concat LD shape {role}"))
                    ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(in_ext_stride, c_i_lines), f"Concat LD stride {role}"))
                    ld_idx = len(ops)
                    ops.append(tma_load_2d_lit(in_bid, stage_base, in_ext_off, zero_pad_en=0, comment=f"Concat load {role}"))
                    anchors.append(SyncAnchor("l1_write_start", "TMA_LD", stage_role, ld_idx, loop_depth=0))
                    anchors.append(SyncAnchor("l1_write_end", "TMA_LD", stage_role, ld_idx, loop_depth=0))
                    ops.append(set_event(PipeId.TMA_LD, 1 << e_l2s, f"Concat {role} loaded"))
                    ops.append(wait_event(PipeId.TMA_ST, 1 << e_l2s, consume=1, comment=f"ST wait {role}"))

                ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(int(act_dt)), f"Concat ST {role}"))
                ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(rows, c_i_bytes, 0), f"Concat ST shape {role}"))
                ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, c_i_lines), f"Concat ST ext_stride={ext_stride_out}"))
                st_idx = len(ops)
                ops.append(
                    tma_store_2d_lit(
                        out_ext_base,
                        out_ext_off_root + byte_off,
                        stage_base,
                        comment=f"Concat strided TMA_STORE_2D {role} @+{byte_off}B",
                    )
                )
                anchors.append(SyncAnchor("l1_read_start", "TMA_ST", stage_role, st_idx, loop_depth=0))
                anchors.append(SyncAnchor("l1_read_end", "TMA_ST", stage_role, st_idx, loop_depth=0))
                previously_stored_bases.add(stage_base)
                byte_off += c_i_bytes

        used_evts = validate_segment_events(ops)
        seg = KernelSegment(ops=tuple(ops), anchors=tuple(anchors), used_events=used_evts, intra_event_count=len(used_evts))
        seg.validate()
        return seg


def _resolve_bg_limits(env: TacticEnv) -> Tuple[int, int, int, int]:
    l1_kb = int(env.sku_params.get("l1_kb", 256))
    num_bgs = max(1, int(env.sku_params.get("l1_bank_groups", 4)))
    bg_default = (l1_kb * 1024 // L1_LINE_BYTES) // num_bgs
    if env.budget is not None and env.budget.avail_l1_bg_lines and len(env.budget.avail_l1_bg_lines) >= 4:
        return (
            min(bg_default, max(1, int(env.budget.avail_l1_bg_lines[0]))),
            min(bg_default, max(1, int(env.budget.avail_l1_bg_lines[1]))),
            min(bg_default, max(1, int(env.budget.avail_l1_bg_lines[2]))),
            min(bg_default, max(1, int(env.budget.avail_l1_bg_lines[3]))),
        )
    return (bg_default, bg_default, bg_default, bg_default)


def _extract_concat_env(env: TacticEnv) -> Dict[str, Any]:
    attrs = env.op_attrs or {}
    h = int(attrs.get("H", 20))
    w = int(attrs.get("W", 20))
    channels = tuple(int(c) for c in attrs.get("channels", (256, 256)))
    return {"H": h, "W": w, "rows": h * w, "channels": channels, "c_total": sum(channels)}


@register_tactic("concat_int8", "tier1_concat_ddr_strided", tier=1)
def _tactic_concat_ddr_strided(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    info = _extract_concat_env(env)
    rows = info["rows"]
    c_total = info["c_total"]
    channels = info["channels"]
    elem_b = dtype_bytes(env.act_dtype)
    bg0_lim, _bg1_lim, _bg2_lim, _bg3_lim = _resolve_bg_limits(env)
    max_ch_lines = max(ceil_div(ch * elem_b, L1_LINE_BYTES) for ch in channels)
    max_rows = min(32, rows, bg0_lim // max(1, max_ch_lines))
    if max_rows < 1:
        return []
    m_tile = max_rows
    fam = ConcatInt8Kernel()
    res = fam.resources(m_tile, 1, c_total, channels=channels, mode="ddr_strided", dtype=env.act_dtype)
    axi_bpc = int(env.sku_params.get("axi_data_bits", 256)) // 8
    ddr_read_bytes = 0 if env.cascade_in_l1 else rows * c_total * elem_b
    t_ld = estimate_t_tma_ld(ddr_read_bytes, axi_bpc)
    t_st = estimate_t_tma_st(rows * c_total * elem_b, axi_bpc)
    total = max(t_ld, t_st) + TILE_CTRL_OVERHEAD_CYC
    return [
        TacticProposal(
            op_kind="concat_int8",
            tactic_id="tier1_concat_ddr_strided",
            tier=1,
            m_tile=m_tile,
            k_tile=1,
            n_tile=c_total,
            m_chunks=ceil_div(rows, m_tile),
            k_chunks=1,
            n_chunks=1,
            loop_order="MN",
            inter_tile_pp=False,
            resources=res,
            expected_bindings=(
                TensorBinding("in_0", loc="DDR", bank_group=0),
                TensorBinding("out", loc="DDR", bank_group=2),
            ),
            pipe_cycles=PipeCycleBreakdown(t_ld, 0, 0, 0, t_st, total, "analytical"),
            ddr_read_bytes=ddr_read_bytes,
            est_mfu=0.0,
            notes="Tier-1 zero-compute DDR strided fallback (supports unaligned channels)",
            tile_axes={"M": m_tile, "C": c_total, "N": c_total},
            chunk_axes={"M": ceil_div(rows, m_tile), "K": 1, "N": 1},
            strip_axis="H",
            candidate_layouts={"in_0": "NHWC", "out": "NHWC"},
        )
    ]


@register_tactic("concat_int8", "tier2_concat_l1_copy_2d", tier=2)
def _tactic_concat_l1_copy(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    info = _extract_concat_env(env)
    channels = info["channels"]
    elem_b = dtype_bytes(env.act_dtype)
    if not all((c * elem_b) % L1_LINE_BYTES == 0 for c in channels):
        return []
    rows = info["rows"]
    c_total = info["c_total"]
    bg0_lim, bg1_lim, bg2_lim, _bg3_lim = _resolve_bg_limits(env)
    bg0_per_row = sum((ch * elem_b) // L1_LINE_BYTES for i, ch in enumerate(channels) if i % 2 == 0)
    bg1_per_row = sum((ch * elem_b) // L1_LINE_BYTES for i, ch in enumerate(channels) if i % 2 == 1)
    bg2_per_row = (c_total * elem_b) // L1_LINE_BYTES
    max_rows_bg0 = bg0_lim // max(1, bg0_per_row)
    max_rows_bg1 = (bg1_lim // bg1_per_row) if bg1_per_row > 0 else rows
    max_rows_bg2 = bg2_lim // max(1, bg2_per_row)
    max_rows = min(32, rows, max_rows_bg0, max_rows_bg1, max_rows_bg2)
    if max_rows < 1:
        return []
    m_tile = max_rows
    fam = ConcatInt8Kernel()
    res = fam.resources(
        m_tile,
        1,
        c_total,
        channels=channels,
        mode="l1_copy_2d",
        dtype=env.act_dtype,
        inputs_in_l1=env.cascade_in_l1,
    )
    axi_bpc = int(env.sku_params.get("axi_data_bits", 256)) // 8
    ddr_read_bytes = 0 if env.cascade_in_l1 else rows * c_total * elem_b
    t_ld = estimate_t_tma_ld(ddr_read_bytes, axi_bpc)
    t_copy = rows * bg2_per_row
    t_st_ddr = 0 if env.cascade_out_l1 else estimate_t_tma_st(rows * c_total * elem_b, axi_bpc)
    t_st = t_copy + t_st_ddr
    total = max(t_ld, t_st) + TILE_CTRL_OVERHEAD_CYC
    return [
        TacticProposal(
            op_kind="concat_int8",
            tactic_id="tier2_concat_l1_copy_2d",
            tier=2,
            m_tile=m_tile,
            k_tile=1,
            n_tile=c_total,
            m_chunks=ceil_div(rows, m_tile),
            k_chunks=1,
            n_chunks=1,
            loop_order="MN",
            inter_tile_pp=False,
            resources=res,
            expected_bindings=(
                TensorBinding(
                    "in_0",
                    loc="L1" if env.cascade_in_l1 else "DDR",
                    already_loaded=env.cascade_in_l1,
                    bank_group=0,
                ),
                TensorBinding("out", loc="L1", keep_in_l1=env.cascade_out_l1, bank_group=2),
            ),
            pipe_cycles=PipeCycleBreakdown(t_ld, 0, 0, 0, t_st, total, "analytical"),
            ddr_read_bytes=ddr_read_bytes,
            est_mfu=0.0,
            notes="Tier-2 zero-compute L1 TMA_COPY_L1(mode_2d=1) (32B aligned SPPF/C2f, auto DDR load when not L1-resident)",
            tile_axes={"M": m_tile, "C": c_total, "N": c_total},
            chunk_axes={"M": ceil_div(rows, m_tile), "K": 1, "N": 1},
            strip_axis="H",
            candidate_layouts={"in_0": "NHWC", "out": "NHWC"},
        )
    ]


@register_tactic("concat_int8", "tier2_concat_zero_copy_view", tier=2)
def _tactic_concat_zero_copy(env: TacticEnv, cost_cache: Optional[TacticCostCache]) -> List[TacticProposal]:
    if not (env.op_attrs or {}).get("zero_copy_eligible", False):
        return []
    info = _extract_concat_env(env)
    rows = info["rows"]
    c_total = info["c_total"]
    fam = ConcatInt8Kernel()
    res = fam.resources(rows, 1, c_total, channels=info["channels"], mode="zero_copy", dtype=env.act_dtype)
    return [
        TacticProposal(
            op_kind="concat_int8",
            tactic_id="tier2_concat_zero_copy_view",
            tier=2,
            m_tile=rows,
            k_tile=1,
            n_tile=c_total,
            m_chunks=1,
            k_chunks=1,
            n_chunks=1,
            loop_order="MN",
            inter_tile_pp=False,
            resources=res,
            expected_bindings=(TensorBinding("out", loc="DDR", bank_group=2),),
            pipe_cycles=PipeCycleBreakdown(0, 0, 0, 0, 0, 0, "analytical"),
            ddr_read_bytes=0,
            est_mfu=0.0,
            notes="Tier-2 zero-copy logical view (0 instructions, upstream strided DDR writes)",
            tile_axes={"M": rows, "C": c_total, "N": c_total},
            chunk_axes={"M": 1, "K": 1, "N": 1},
            strip_axis="H",
            candidate_layouts={"in_0": "NHWC", "out": "NHWC"},
        )
    ]


__all__ = ["ConcatInt8Kernel"]
