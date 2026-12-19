"""3.2b Loop/AGU Lowerer: lowers quantized GraphIR subgraph -> frozen ScheduleIR + PackedWeightLayout."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import ENUMS
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.schedule_ir import AguSpec, BufferAlloc, L1Slice, LoopSpec, ScheduleIR, TileSpec
from sw.compiler.isa_spec import CompilerError, IsaSpec

from .cost_model import K0, L1_LINE_BYTES, M0, N0, ceil_div
from .l1_allocator import L1ArenaAllocator, allocate_ddr_arena
from .tiler import TilePlan, plan_tiling
from .weight_packer import PackedWeightLayout, pack_weights_for_subgraph


def _resolve_ext_location(
    tensor_name: str,
    ddr_map: Dict[str, BufferAlloc],
    wgt_layout: PackedWeightLayout,
) -> Tuple[int, int]:
    if tensor_name in wgt_layout.offsets:
        return 0, wgt_layout.offsets[tensor_name]
    if tensor_name in ddr_map:
        ba = ddr_map[tensor_name]
        return ba.ext_base_id, ba.ext_offset_bytes
    raise CompilerError("E_SCH_L1_OOM", "scheduler", f"Unresolved DDR location for tensor {tensor_name!r}")


def _alloc_pair(alloc: L1ArenaAllocator, line_count: int, preferred_bg: int, double_slot: bool) -> List[L1Slice]:
    s0 = alloc.alloc_slice(line_count, preferred_bg=preferred_bg, is_ping_pong=False)
    if double_slot:
        s1 = alloc.alloc_slice(line_count, preferred_bg=preferred_bg, is_ping_pong=False)
        return [s0, s1]
    return [s0, s0]


def lower_to_schedule_ir(
    subgraph: Subgraph,
    tensors: Dict[str, TensorDesc],
    data: TensorDataStore,
    sku_name: str = "GEN1_4T",
    isa: IsaSpec | None = None,
) -> Tuple[ScheduleIR, PackedWeightLayout, int]:
    """Run Pass 3-4 (Tiler -> WeightPacker -> L1/DDR Arena -> ScheduleIR)."""
    isa = isa or IsaSpec.load_default()
    sku = isa.get_sku(sku_name)
    l1_kb = int(sku["l1_kb"])
    l1_max_lines = (l1_kb * 1024) // L1_LINE_BYTES

    plans = plan_tiling(subgraph, tensors, sku)
    wgt_layout = pack_weights_for_subgraph(subgraph, plans, tensors, data)
    ddr_allocs, arena_size = allocate_ddr_arena(subgraph, tensors, plans)
    ddr_map: Dict[str, BufferAlloc] = {ba.tensor_name: ba for ba in ddr_allocs}

    l1_alloc = L1ArenaAllocator(l1_kb=l1_kb, num_bank_groups=COMMON_PARAMS["L1_BANK_GROUPS"])
    bg_lines = l1_alloc.bg_lines
    tiles: List[TileSpec] = []
    loops: List[LoopSpec] = []
    agus: List[AguSpec] = []
    global_tile_idx = 0

    for node_idx, (node, plan) in enumerate(zip(subgraph.nodes, plans)):
        l1_alloc.reset_unpinned()
        x_name = node.inputs[0]
        out_name = node.outputs[0]

        if node.op_type == "Linear":
            w_name = node.inputs[1]
            bias_en = bool(node.attrs.get("bias_en", False))
            res_en = bool(node.attrs.get("res_add_en", False))
            gran = int(node.attrs.get("quant_gran", 0))
            b_name = node.inputs[2] if bias_en else None
            res_name = node.inputs[3 if bias_en else 2] if res_en else None

            mt = ceil_div(plan.m_tile, M0)
            nt = ceil_div(plan.n_tile, N0)
            kt = ceil_div(plan.k_tile, K0)
            a_l1_stride = ceil_div(kt * K0, L1_LINE_BYTES)
            out_l1_stride = ceil_div(nt * N0, L1_LINE_BYTES)
            a_lines = mt * M0 * a_l1_stride
            b_lines = kt * nt * 4
            out_lines = mt * M0 * out_l1_stride
            fixed_aux_lines = (2 * nt if bias_en else 0) + (2 * nt if gran == 1 else 0)
            total_aux_lines = fixed_aux_lines + (out_lines if res_en else 0)

            is_multi_out = (plan.m_chunks * plan.n_chunks) >= 2
            eff_order = plan.loop_order if (plan.k_chunks == 1 and plan.loop_order in ("MN", "NM")) else "MN"

            # Allocate L1 slices: preserve single-slot cascading for 1x1x1 layers;
            # enable Bank-Group-isolated double-slot inter-tile ping-pong for multi-output-tile layers.
            bias_slots: Optional[List[L1Slice]] = None
            scale_slots: Optional[List[L1Slice]] = None
            zp_slots: Optional[List[L1Slice]] = None
            res_slots: Optional[List[L1Slice]] = None

            if not is_multi_out:
                if plan.cascade_in_l1 and l1_alloc.is_pinned(x_name):
                    s_a = l1_alloc.get_pinned(x_name)
                    out_pref_bg = 0 if s_a.bank_group == 2 else 2
                else:
                    s_a = l1_alloc.alloc_slice(a_lines, preferred_bg=0, is_ping_pong=(plan.k_chunks >= 2))
                    out_pref_bg = 2
                s_b = l1_alloc.alloc_slice(b_lines, preferred_bg=1, is_ping_pong=(plan.k_chunks >= 2))
                s_out = l1_alloc.alloc_slice(out_lines, preferred_bg=out_pref_bg, is_ping_pong=False)
                a_slots = [s_a, s_a]
                b_slots = [s_b, s_b]
                out_slots = [s_out, s_out]
                if bias_en:
                    s_bi = l1_alloc.alloc_slice(2 * nt, preferred_bg=3, is_ping_pong=False)
                    bias_slots = [s_bi, s_bi]
                if gran == 1:
                    s_sc = l1_alloc.alloc_slice(nt, preferred_bg=3, is_ping_pong=False)
                    s_zp = l1_alloc.alloc_slice(nt, preferred_bg=3, is_ping_pong=False)
                    scale_slots = [s_sc, s_sc]
                    zp_slots = [s_zp, s_zp]
                if res_en:
                    s_rs = l1_alloc.alloc_slice(out_lines, preferred_bg=3, is_ping_pong=False)
                    res_slots = [s_rs, s_rs]
                if plan.cascade_out_l1:
                    l1_alloc.pin_slice(out_name, s_out)
            else:
                # Multi-output-tile layer: BG0(A), BG1(B), BG2(Out), BG3(Aux) double-slot inter-tile ping-pong
                if plan.k_chunks >= 2:
                    s_a = l1_alloc.alloc_slice(a_lines, preferred_bg=0, is_ping_pong=True)
                    s_b = l1_alloc.alloc_slice(b_lines, preferred_bg=1, is_ping_pong=True)
                    a_slots = [s_a, s_a]
                    b_slots = [s_b, s_b]
                elif eff_order == "NM":
                    # B stationary in BG1; streaming A double-slotted in BG0 if 2*a_lines <= bg_lines
                    a_slots = _alloc_pair(l1_alloc, a_lines, preferred_bg=0, double_slot=(2 * a_lines <= bg_lines))
                    s_b = l1_alloc.alloc_slice(b_lines, preferred_bg=1, is_ping_pong=False)
                    b_slots = [s_b, s_b]
                else:
                    # A stationary in BG0; streaming B double-slotted in BG1 if 2*b_lines <= bg_lines
                    s_a = l1_alloc.alloc_slice(a_lines, preferred_bg=0, is_ping_pong=False)
                    a_slots = [s_a, s_a]
                    b_slots = _alloc_pair(l1_alloc, b_lines, preferred_bg=1, double_slot=(2 * b_lines <= bg_lines))

                out_slots = _alloc_pair(l1_alloc, out_lines, preferred_bg=2, double_slot=(2 * out_lines <= bg_lines))

                if plan.k_chunks == 1 and eff_order == "NM":
                    # In NM mode, bias/scale/zp stay stationary per n_idx in fixed BG3 slots; only res double-slots
                    if bias_en:
                        bias_slots = _alloc_pair(l1_alloc, 2 * nt, preferred_bg=3, double_slot=False)
                    if gran == 1:
                        scale_slots = _alloc_pair(l1_alloc, nt, preferred_bg=3, double_slot=False)
                        zp_slots = _alloc_pair(l1_alloc, nt, preferred_bg=3, double_slot=False)
                    if res_en:
                        res_pp = (fixed_aux_lines + 2 * out_lines) <= bg_lines
                        res_slots = _alloc_pair(l1_alloc, out_lines, preferred_bg=3, double_slot=res_pp)
                else:
                    aux_pp = total_aux_lines > 0 and (2 * total_aux_lines <= bg_lines)
                    if bias_en:
                        bias_slots = _alloc_pair(l1_alloc, 2 * nt, preferred_bg=3, double_slot=aux_pp)
                    if gran == 1:
                        scale_slots = _alloc_pair(l1_alloc, nt, preferred_bg=3, double_slot=aux_pp)
                        zp_slots = _alloc_pair(l1_alloc, nt, preferred_bg=3, double_slot=aux_pp)
                    if res_en:
                        res_slots = _alloc_pair(l1_alloc, out_lines, preferred_bg=3, double_slot=aux_pp)

            x_td = tensors[x_name]
            act_zp = x_td.quant.zero_point[0] if x_td.quant is not None else 0
            act_str = str(node.attrs.get("act_type", "NONE"))
            act_id = ENUMS["act_type"][act_str]
            round_id = int(node.attrs.get("round_mode", ENUMS["round_mode"]["RNE"]))
            cmin_i16 = int(node.attrs.get("clamp_min_i16", -128))
            cmax_i16 = int(node.attrs.get("clamp_max_i16", 127))

            postop_cfg = {
                "res_add_en": int(res_en),
                "round_mode": round_id,
                "act_type": act_id,
                "clamp_max": cmax_i16,
                "clamp_min": cmin_i16,
            }

            base_a, off_a_root = (0, 0) if plan.cascade_in_l1 else _resolve_ext_location(x_name, ddr_map, wgt_layout)
            base_b, off_b_root = _resolve_ext_location(w_name, ddr_map, wgt_layout)
            base_out, off_out_root = (0, 0) if plan.cascade_out_l1 else _resolve_ext_location(out_name, ddr_map, wgt_layout)

            k_step_b = wgt_layout.k_step_bytes[w_name]
            n_mac_step_b = wgt_layout.n_macro_step_bytes[w_name]

            if plan.k_chunks == 1 and eff_order == "NM":
                tile_coords = [(m_idx, n_idx) for n_idx in range(plan.n_chunks) for m_idx in range(plan.m_chunks)]
            else:
                tile_coords = [(m_idx, n_idx) for m_idx in range(plan.m_chunks) for n_idx in range(plan.n_chunks)]

            for local_tile_idx, (m_idx, n_idx) in enumerate(tile_coords):
                tile_slot = local_tile_idx & 1
                m_off = m_idx * plan.m_tile
                m_valid = min(plan.m_tile, plan.m_total - m_off)
                n_off = n_idx * plan.n_tile
                n_valid = min(plan.n_tile, plan.n_total - n_off)
                k_last_valid = plan.k_total - (plan.k_chunks - 1) * plan.k_tile

                tile_l1_bufs: Dict[str, L1Slice] = {
                    "a": a_slots[tile_slot],
                    "b": b_slots[tile_slot],
                    "out": out_slots[tile_slot],
                }
                if bias_slots is not None:
                    tile_l1_bufs["bias"] = bias_slots[tile_slot]
                if scale_slots is not None and zp_slots is not None:
                    tile_l1_bufs["scale"] = scale_slots[tile_slot]
                    tile_l1_bufs["zp"] = zp_slots[tile_slot]
                if res_slots is not None:
                    tile_l1_bufs["res"] = res_slots[tile_slot]

                if gran == 0:
                    quant_cfg = {
                        "scale_is_fp16": 0,
                        "gran": 0,
                        "shift_amt": int(node.attrs["quant_shift"]),
                        "scale_or_l1": int(node.attrs["quant_scale_u16"]),
                        "zp_or_l1": int(node.attrs["quant_zp_i16"]),
                    }
                else:
                    quant_cfg = {
                        "scale_is_fp16": 0,
                        "gran": 1,
                        "shift_amt": int(node.attrs["quant_shift"]),
                        "scale_or_l1": tile_l1_bufs["scale"].base_line,
                        "zp_or_l1": tile_l1_bufs["zp"].base_line,
                    }

                if plan.k_chunks == 1 and eff_order == "NM":
                    reuse_a_in_l1 = plan.cascade_in_l1
                    reuse_b_in_l1 = m_idx > 0
                    reuse_bias_in_l1 = bias_en and (m_idx > 0)
                    reuse_quant_in_l1 = (gran == 1) and (m_idx > 0)
                else:
                    reuse_a_in_l1 = plan.cascade_in_l1 or (plan.k_chunks == 1 and n_idx > 0)
                    reuse_b_in_l1 = False
                    reuse_bias_in_l1 = False
                    reuse_quant_in_l1 = False

                ext_base_ids: Dict[str, int] = {}
                ext_offsets: Dict[str, int] = {}
                ext_strides_b: Dict[str, int] = {}

                if not reuse_b_in_l1:
                    ext_base_ids["b"] = base_b
                    ext_offsets["b"] = off_b_root + n_idx * n_mac_step_b
                if not reuse_a_in_l1:
                    ext_base_ids["a"] = base_a
                    ext_offsets["a"] = off_a_root + m_off * plan.k_total
                    ext_strides_b["a"] = plan.k_total
                if not plan.cascade_out_l1:
                    ext_base_ids["out"] = base_out
                    ext_offsets["out"] = off_out_root + m_off * plan.n_total + n_off
                    ext_strides_b["out"] = plan.n_total
                if bias_en and b_name is not None and not reuse_bias_in_l1:
                    bb, bo = _resolve_ext_location(b_name, ddr_map, wgt_layout)
                    ext_base_ids["bias"] = bb
                    ext_offsets["bias"] = bo + n_off * 4
                if gran == 1 and not reuse_quant_in_l1:
                    sb, so = _resolve_ext_location(node.attrs["quant_scale_tensor"], ddr_map, wgt_layout)
                    zb, zo = _resolve_ext_location(node.attrs["quant_zp_tensor"], ddr_map, wgt_layout)
                    ext_base_ids["scale"] = sb
                    ext_offsets["scale"] = so + n_off * 2
                    ext_base_ids["zp"] = zb
                    ext_offsets["zp"] = zo + n_off * 2
                if res_en and res_name is not None:
                    rb, ro = _resolve_ext_location(res_name, ddr_map, wgt_layout)
                    ext_base_ids["res"] = rb
                    ext_offsets["res"] = ro + m_off * plan.n_total + n_off
                    ext_strides_b["res"] = plan.n_total

                agu_slots = (0, 1, 2, 3, 4, 5) if plan.k_chunks >= 3 else ()
                spec = TileSpec(
                    op_kind="gemm_int8",
                    m_tile=plan.m_tile,
                    n_tile=plan.n_tile,
                    k_tile=plan.k_tile,
                    k_chunks=plan.k_chunks,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs=tile_l1_bufs,
                    acc_bank_id=global_tile_idx & 1,
                    ext_base_ids=ext_base_ids,
                    quant_slot=0,
                    postop_slot=0,
                    bias_en=bias_en,
                    res_add_en=res_en,
                    gemv_fold_en=False,
                    agu_slots=agu_slots,
                    extra={
                        "node_idx": node_idx,
                        "node_name": node.name,
                        "out_tensor": out_name,
                        "in_tensors": list(node.inputs),
                        "sku_l1_kb": l1_kb,
                        "m_valid": m_valid,
                        "n_valid": n_valid,
                        "k_last_valid": k_last_valid,
                        "ext_offsets": ext_offsets,
                        "ext_strides_b": ext_strides_b,
                        "k_step_ext_a_b": plan.k_tile,
                        "k_step_ext_b_b": k_step_b,
                        "quant_cfg": quant_cfg,
                        "postop_cfg": postop_cfg,
                        "act_zp": act_zp,
                        "out_to_ddr": not plan.cascade_out_l1,
                        "a_in_l1": reuse_a_in_l1,
                        "b_in_l1": reuse_b_in_l1,
                        "bias_in_l1": reuse_bias_in_l1,
                        "quant_l1_loaded": reuse_quant_in_l1,
                        "loop_order": eff_order,
                        "tile_slot": tile_slot,
                        "events": {
                            "tma_to_mxu": 0,
                            "mxu_to_tma": 1,
                            "mxu_to_ppu": 2,
                            "ppu_to_st": 3,
                            "tma_to_ppu": 4,
                        },
                    },
                )
                spec.validate(l1_max_lines=l1_max_lines)
                tiles.append(spec)
                if plan.k_chunks >= 3:
                    loops.append(LoopSpec(level=0, count=plan.k_chunks - 2))
                    agus.append(
                        AguSpec(
                            slot=0,
                            mode="L1",
                            init_val=tile_l1_bufs["a"].base_line,
                            pp_xor=tile_l1_bufs["a"].pp_xor,
                        )
                    )
                global_tile_idx += 1

            if plan.cascade_in_l1:
                l1_alloc.unpin_slice(x_name)

        else:
            # Standalone VEC ops: bias_add_int8, relu_int8, residual_add_int8
            row_stride = ceil_div(plan.n_tile, L1_LINE_BYTES)
            buf_lines = plan.m_tile * row_stride
            l1_bufs: Dict[str, L1Slice] = {}
            if plan.cascade_in_l1 and l1_alloc.is_pinned(x_name):
                l1_bufs["a"] = l1_alloc.get_pinned(x_name)
                out_pref_bg = 0 if l1_bufs["a"].bank_group == 2 else 2
            else:
                l1_bufs["a"] = l1_alloc.alloc_slice(buf_lines, preferred_bg=0)
                out_pref_bg = 2
            l1_bufs["out"] = l1_alloc.alloc_slice(buf_lines, preferred_bg=out_pref_bg)
            if plan.op_kind == "bias_add_int8":
                l1_bufs["bias"] = l1_alloc.alloc_slice(row_stride, preferred_bg=3)
            elif plan.op_kind == "residual_add_int8":
                l1_bufs["res"] = l1_alloc.alloc_slice(buf_lines, preferred_bg=3)

            if plan.cascade_out_l1:
                l1_alloc.pin_slice(out_name, l1_bufs["out"])

            base_a, off_a_root = (0, 0) if plan.cascade_in_l1 else _resolve_ext_location(x_name, ddr_map, wgt_layout)
            base_out, off_out_root = (0, 0) if plan.cascade_out_l1 else _resolve_ext_location(out_name, ddr_map, wgt_layout)
            out_td = tensors[out_name]
            relu_zp = out_td.quant.zero_point[0] if out_td.quant is not None else 0

            for m_idx in range(plan.m_chunks):
                m_off = m_idx * plan.m_tile
                m_valid = min(plan.m_tile, plan.m_total - m_off)
                for n_idx in range(plan.n_chunks):
                    n_off = n_idx * plan.n_tile
                    n_valid = min(plan.n_tile, plan.n_total - n_off)
                    ext_base_ids = {}
                    ext_offsets = {}
                    ext_strides_b = {}
                    if not plan.cascade_in_l1:
                        ext_base_ids["a"] = base_a
                        ext_offsets["a"] = off_a_root + m_off * plan.n_total + n_off
                        ext_strides_b["a"] = plan.n_total
                    if not plan.cascade_out_l1:
                        ext_base_ids["out"] = base_out
                        ext_offsets["out"] = off_out_root + m_off * plan.n_total + n_off
                        ext_strides_b["out"] = plan.n_total
                    if plan.op_kind == "bias_add_int8":
                        bb, bo = _resolve_ext_location(node.inputs[1], ddr_map, wgt_layout)
                        ext_base_ids["bias"] = bb
                        ext_offsets["bias"] = bo + n_off
                    elif plan.op_kind == "residual_add_int8":
                        rb, ro = _resolve_ext_location(node.inputs[1], ddr_map, wgt_layout)
                        ext_base_ids["res"] = rb
                        ext_offsets["res"] = ro + m_off * plan.n_total + n_off
                        ext_strides_b["res"] = plan.n_total

                    agu_slots = (0, 1) if (plan.op_kind == "bias_add_int8" and m_valid > 1) else ()
                    spec = TileSpec(
                        op_kind=plan.op_kind,
                        m_tile=plan.m_tile,
                        n_tile=plan.n_tile,
                        k_tile=1,
                        k_chunks=1,
                        act_dtype="INT8",
                        wgt_dtype="INT8",
                        out_dtype="INT8",
                        l1_bufs=dict(l1_bufs),
                        acc_bank_id=0,
                        ext_base_ids=ext_base_ids,
                        agu_slots=agu_slots,
                        extra={
                            "node_idx": node_idx,
                            "node_name": node.name,
                            "out_tensor": out_name,
                            "in_tensors": list(node.inputs),
                            "sku_l1_kb": l1_kb,
                            "m_valid": m_valid,
                            "n_valid": n_valid,
                            "k_last_valid": 1,
                            "ext_offsets": ext_offsets,
                            "ext_strides_b": ext_strides_b,
                            "out_to_ddr": not plan.cascade_out_l1,
                            "a_in_l1": plan.cascade_in_l1,
                            "relu_zp": relu_zp,
                            "events": {"tma_to_vec": 5, "vec_to_st": 13},
                        },
                    )
                    spec.validate(l1_max_lines=l1_max_lines)
                    tiles.append(spec)
                    global_tile_idx += 1

            if plan.cascade_in_l1:
                l1_alloc.unpin_slice(x_name)

    return ScheduleIR(subgraph_id=subgraph.subgraph_id, tiles=tiles, ddr_allocs=ddr_allocs, loops=loops, agus=agus), wgt_layout, arena_size
