"""3.2b Contract-Driven Weight & ConstBlob Packer: 3.1 OpFamily.pack_weights() + Conv2D 6D + EXT_BASE[6] LUT dedup.

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §5.2, §5.2.3, §5.3
Contracts: sw/kernels/registry.py, sw/kernels/base.py, sw/compiler/ir/npub_format.py, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import OpNode, Subgraph, TensorDesc
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.compiler.ir.npub_format import LUT_ENTRY_BYTES, pack_lut_const_blob
from sw.kernels.registry import KERNEL_REGISTRY, get_op_family

from .tiler import TilePlan, align_up

K0 = COMMON_PARAMS["K0"]
N0 = COMMON_PARAMS["N0"]


def _align64(buf: bytearray) -> int:
    rem = len(buf) & 63
    if rem:
        buf.extend(b"\x00" * (64 - rem))
    return len(buf)


@dataclass(frozen=True)
class PackedWeightLayout:
    wgt_bytes: bytes
    const_bytes: bytes
    offsets: Dict[str, int]
    k_step_bytes: Dict[str, int]
    n_macro_step_bytes: Dict[str, int]
    lut_offsets: Dict[str, int] = field(default_factory=dict)


def _default_weight_packer_op_kind() -> str:
    """Resolve the default OpFamily providing fractal weight packing from KERNEL_REGISTRY."""
    for kind, fam in KERNEL_REGISTRY.items():
        if fam.layout_dtype().has_weight_packer:
            return kind
    raise KeyError("No OpFamily with has_weight_packer=True registered in KERNEL_REGISTRY")


def pack_fractal_weight_int8(
    w_q: Sequence[int],
    k_total: int,
    n_total: int,
    k_tile: int,
    n_tile: int,
    k_chunks: int,
    n_chunks: int,
    *,
    op_kind: Optional[str] = None,
) -> bytes:
    """Delegate 6D fractal weight packing to 3.1 OpFamily.pack_weights() single source of truth."""
    return get_op_family(op_kind or _default_weight_packer_op_kind()).pack_weights(
        w_q,
        k_total=k_total,
        n_total=n_total,
        k_tile=k_tile,
        n_tile=n_tile,
        k_chunks=k_chunks,
        n_chunks=n_chunks,
    )


def _prepare_conv2d_ic_sliced_weights(
    w_hwio: Sequence[int],
    *,
    kh: int,
    kw: int,
    in_c: int,
    out_c: int,
    ic_tile: int,
    k_tile_pack: int,
    k_chunks: int,
) -> Tuple[List[int], int]:
    """Reorder HWIO `(kh, kw, in_c, out_c)` into chunk-major `(k_chunks, k_tile_pack, out_c)` matching Im2Col IC slices.

    For every chunk `kc`, uses exact `cur_ic = min(ic_tile, in_c - kc * ic_tile)` as the tap-to-tap
    stride inside the chunk so tail chunks (e.g. 3x3 C_in=32 -> ic_tile=24, tail cur_ic=8) match
    `TMA_LOAD_IM2COL(ic_tile_bytes=cur_ic)` 1:1 while keeping chunk starts aligned at `kc * k_step_bytes`.
    """
    if k_chunks == 1 and kh * kw * in_c == k_tile_pack:
        return list(w_hwio), kh * kw * in_c
    total_k_rows = k_chunks * k_tile_pack
    reordered = [0] * (total_k_rows * out_c)
    taps = kh * kw
    for kc in range(k_chunks):
        c_base = kc * ic_tile
        cur_ic = max(0, min(ic_tile, in_c - c_base))
        if cur_ic <= 0:
            continue
        row_chunk_base = kc * k_tile_pack
        for t_idx in range(taps):
            src_tap_base = t_idx * in_c
            dst_tap_base = row_chunk_base + t_idx * cur_ic
            for c_loc in range(cur_ic):
                c_glob = c_base + c_loc
                src_row = (src_tap_base + c_glob) * out_c
                dst_row = (dst_tap_base + c_loc) * out_c
                for o in range(out_c):
                    reordered[dst_row + o] = w_hwio[src_row + o]
    return reordered, total_k_rows


def _resolve_lut_bytes(lut_id: str, data: TensorDataStore) -> Optional[bytes]:
    """Retrieve exact 256-byte LUT payload from `TensorDataStore.raw_bytes` or `int_tensors`."""
    if lut_id in data.raw_bytes:
        return bytes(data.raw_bytes[lut_id])
    if lut_id in data.int_tensors:
        vals = data.int_tensors[lut_id]
        if len(vals) == LUT_ENTRY_BYTES:
            return bytes(int(v) & 0xFF for v in vals)
    return None


def _pack_conv2d_weights_via_callback(
    family: Any,
    node: OpNode,
    plan: TilePlan,
    tensors: Dict[str, TensorDesc],
    raw_w: Sequence[int],
) -> bytes:
    """Invoke `OpFamily.pack_weights` for 4D Conv2D with K0/N0 alignment and IC-slice ordering (§5.2.3)."""
    w_name = node.inputs[1]
    w_td = tensors.get(w_name)
    attrs = node.attrs or {}
    if w_td is not None and len(w_td.shape) == 4:
        kh, kw, in_c, out_c = (int(w_td.shape[0]), int(w_td.shape[1]), int(w_td.shape[2]), int(w_td.shape[3]))
    else:
        kh_kw = attrs.get("kernel_hw", (1, 1))
        kh, kw = (int(kh_kw[0]), int(kh_kw[1])) if isinstance(kh_kw, (tuple, list)) else (int(kh_kw), int(kh_kw))
        in_c = max(1, plan.k_total // max(1, kh * kw))
        out_c = plan.n_total

    ic_tile = plan.ic_tile if plan.ic_tile > 0 else max(1, plan.k_tile // max(1, kh * kw))
    k_tile_pack = align_up(max(K0, plan.k_tile), K0)
    n_tile_pack = align_up(max(N0, plan.n_tile), N0)
    if plan.k_chunks >= 2 or (kh * kw * in_c != k_tile_pack and plan.k_chunks == 1 and plan.k_tile % K0 != 0):
        w_in, k_total_pack = _prepare_conv2d_ic_sliced_weights(
            raw_w,
            kh=kh,
            kw=kw,
            in_c=in_c,
            out_c=out_c,
            ic_tile=ic_tile,
            k_tile_pack=k_tile_pack,
            k_chunks=plan.k_chunks,
        )
    else:
        w_in = raw_w
        k_total_pack = plan.k_total

    return family.pack_weights(
        w_in,
        k_total=k_total_pack,
        n_total=out_c,
        k_tile=k_tile_pack,
        n_tile=n_tile_pack,
        k_chunks=plan.k_chunks,
        n_chunks=plan.n_chunks,
    )


def pack_weights_for_subgraph(
    subgraph: Subgraph,
    plans: List[TilePlan],
    tensors: Dict[str, TensorDesc],
    data: TensorDataStore,
) -> PackedWeightLayout:
    """Pack weights, biases, per-channel scales/zps (`EXT_BASE[0]`) & deduplicated 256B LUTs (`EXT_BASE[6]`)."""
    wgt_buf = bytearray()
    offsets: Dict[str, int] = {}
    k_step_bytes: Dict[str, int] = {}
    n_macro_step_bytes: Dict[str, int] = {}
    lut_tables: List[Tuple[str, bytes]] = []

    for node, plan in zip(subgraph.nodes, plans):
        family = get_op_family(plan.op_kind)
        layout_spec = family.layout_dtype()

        if layout_spec.has_weight_packer:
            w_name = node.inputs[1]
            if w_name not in offsets:
                off = _align64(wgt_buf)
                if plan.op_kind == "conv2d_int8":
                    packed_w = _pack_conv2d_weights_via_callback(
                        family, node, plan, tensors, data.int_tensors[w_name]
                    )
                else:
                    packed_w = family.pack_weights(
                        data.int_tensors[w_name],
                        k_total=plan.k_total,
                        n_total=plan.n_total,
                        k_tile=plan.k_tile,
                        n_tile=plan.n_tile,
                        k_chunks=plan.k_chunks,
                        n_chunks=plan.n_chunks,
                    )
                wgt_buf.extend(packed_w)
                offsets[w_name] = off
                ks = len(packed_w) // max(1, plan.n_chunks * plan.k_chunks)
                k_step_bytes[w_name] = ks
                n_macro_step_bytes[w_name] = plan.k_chunks * ks

            n_pad = plan.n_chunks * align_up(max(N0, plan.n_tile), N0)
            if node.attrs.get("bias_en", False) and len(node.inputs) >= 3:
                b_name = node.inputs[2]
                if b_name not in offsets and b_name in data.int_tensors:
                    off = _align64(wgt_buf)
                    b_vals = list(data.int_tensors[b_name])
                    b_vals.extend([0] * max(0, n_pad - len(b_vals)))
                    wgt_buf.extend(struct.pack(f"<{len(b_vals)}i", *b_vals))
                    offsets[b_name] = off

            if int(node.attrs.get("quant_gran", 0)) == 1:
                sc_name = node.attrs["quant_scale_tensor"]
                zp_name = node.attrs["quant_zp_tensor"]
                if sc_name not in offsets:
                    off = _align64(wgt_buf)
                    sc_vals = list(data.int_tensors[sc_name])
                    sc_vals.extend([0] * max(0, n_pad - len(sc_vals)))
                    wgt_buf.extend(struct.pack(f"<{len(sc_vals)}H", *sc_vals))
                    offsets[sc_name] = off
                if zp_name not in offsets:
                    off = _align64(wgt_buf)
                    zp_vals = list(data.int_tensors[zp_name])
                    pad_zp = zp_vals[0] if zp_vals else 0
                    zp_vals.extend([pad_zp] * max(0, n_pad - len(zp_vals)))
                    wgt_buf.extend(struct.pack(f"<{len(zp_vals)}h", *zp_vals))
                    offsets[zp_name] = off

        elif layout_spec.weight_pack_format == "DW_TAP_MAJOR_INT32" and len(node.inputs) >= 2:
            # DWConv pre-widened INT32 tap-major weights w_i32[taps, C] (+ optional INT32 bias & per-ch scale/zp)
            w_name = node.inputs[1]
            if w_name not in offsets and w_name in data.int_tensors:
                off = _align64(wgt_buf)
                w_vals = [int(v) for v in data.int_tensors[w_name]]
                wgt_buf.extend(struct.pack(f"<{len(w_vals)}i", *w_vals))
                offsets[w_name] = off
            if node.attrs.get("bias_en", False) and len(node.inputs) >= 3:
                b_name = node.inputs[2]
                if b_name not in offsets and b_name in data.int_tensors:
                    off = _align64(wgt_buf)
                    b_vals = [int(v) for v in data.int_tensors[b_name]]
                    wgt_buf.extend(struct.pack(f"<{len(b_vals)}i", *b_vals))
                    offsets[b_name] = off
            if int(node.attrs.get("quant_gran", 0)) == 1:
                sc_name = node.attrs.get("quant_scale_tensor")
                zp_name = node.attrs.get("quant_zp_tensor")
                q_shift = int(node.attrs.get("quant_shift", 0))
                if isinstance(sc_name, str) and sc_name in data.int_tensors and sc_name not in offsets:
                    sc_vals = [int(v) for v in data.int_tensors[sc_name]]
                    off = _align64(wgt_buf)
                    wgt_buf.extend(struct.pack(f"<{len(sc_vals)}H", *sc_vals))
                    offsets[sc_name] = off

                    sc_fp16_name = f"{sc_name}__fp16"
                    off_fp16 = _align64(wgt_buf)
                    denom = float(1 << q_shift) if q_shift >= 0 else 1.0
                    fp16_vals = [float(v) / denom for v in sc_vals]
                    wgt_buf.extend(struct.pack(f"<{len(fp16_vals)}e", *fp16_vals))
                    offsets[sc_fp16_name] = off_fp16

                    sc_i32_name = f"{sc_name}__i32"
                    off_i32 = _align64(wgt_buf)
                    wgt_buf.extend(struct.pack(f"<{len(sc_vals)}i", *sc_vals))
                    offsets[sc_i32_name] = off_i32

                if isinstance(zp_name, str) and zp_name in data.int_tensors and zp_name not in offsets:
                    zp_vals = [int(v) for v in data.int_tensors[zp_name]]
                    off = _align64(wgt_buf)
                    wgt_buf.extend(struct.pack(f"<{len(zp_vals)}h", *zp_vals))
                    offsets[zp_name] = off

                    zp_i32_name = f"{zp_name}__i32"
                    off_z32 = _align64(wgt_buf)
                    wgt_buf.extend(struct.pack(f"<{len(zp_vals)}i", *zp_vals))
                    offsets[zp_i32_name] = off_z32

        elif "bias" in layout_spec.input_layouts and len(node.inputs) >= 2:
            b_name = node.inputs[1]
            if b_name not in offsets and b_name in data.int_tensors:
                off = _align64(wgt_buf)
                b_vals = list(data.int_tensors[b_name])
                wgt_buf.extend(struct.pack(f"<{len(b_vals)}b", *b_vals))
                offsets[b_name] = off

        # Collect Phase 2A-2 256 B LUT tables for EXT_BASE[6] ConstBlob deduplicated 64B packing (§5.2.3)
        lut_id = node.attrs.get("lut_const_id") if node.attrs else None
        if isinstance(lut_id, str) and lut_id.strip():
            raw_lut = _resolve_lut_bytes(lut_id, data)
            if raw_lut is not None:
                lut_tables.append((lut_id, raw_lut))

    _align64(wgt_buf)

    const_bytes = b""
    lut_offsets: Dict[str, int] = {}
    if lut_tables:
        const_bytes, lut_offsets = pack_lut_const_blob(lut_tables)
        for lut_id, lut_off in lut_offsets.items():
            offsets[lut_id] = lut_off

    return PackedWeightLayout(
        wgt_bytes=bytes(wgt_buf),
        const_bytes=const_bytes,
        offsets=offsets,
        k_step_bytes=k_step_bytes,
        n_macro_step_bytes=n_macro_step_bytes,
        lut_offsets=lut_offsets,
    )
