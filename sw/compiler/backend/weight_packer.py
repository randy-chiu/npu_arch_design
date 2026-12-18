"""3.2b Fractal Weight Packer: (n_mac, k_mac, k_sub, n_sub, k0=8, n0=16) + Bias + Per-Ch Scale/ZP."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import Subgraph, TensorDesc
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS

from .tiler import TilePlan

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


def pack_fractal_weight_int8(
    w_q: List[int],
    k_total: int,
    n_total: int,
    k_tile: int,
    n_tile: int,
    k_chunks: int,
    n_chunks: int,
) -> bytes:
    """Pack [K, N] INT8 into canonical 6D fractal (n_mac, k_mac, k_sub, n_sub, K0=8, N0=16)."""
    k_pad = k_chunks * k_tile
    n_pad = n_chunks * n_tile
    assert k_pad >= k_total and n_pad >= n_total
    assert k_tile % K0 == 0 and n_tile % N0 == 0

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


def pack_weights_for_subgraph(
    subgraph: Subgraph,
    plans: List[TilePlan],
    tensors: Dict[str, TensorDesc],
    data: TensorDataStore,
) -> PackedWeightLayout:
    """Pack all weights, biases, and per-channel scales/zps into a single 64B-aligned `wgt_bytes`."""
    wgt_buf = bytearray()
    offsets: Dict[str, int] = {}
    k_step_bytes: Dict[str, int] = {}
    n_macro_step_bytes: Dict[str, int] = {}

    for node, plan in zip(subgraph.nodes, plans):
        if node.op_type == "Linear":
            w_name = node.inputs[1]
            if w_name not in offsets:
                off = _align64(wgt_buf)
                packed_w = pack_fractal_weight_int8(
                    data.int_tensors[w_name],
                    plan.k_total,
                    plan.n_total,
                    plan.k_tile,
                    plan.n_tile,
                    plan.k_chunks,
                    plan.n_chunks,
                )
                wgt_buf.extend(packed_w)
                offsets[w_name] = off
                ks = (plan.k_tile // K0) * (plan.n_tile // N0) * 128
                k_step_bytes[w_name] = ks
                n_macro_step_bytes[w_name] = plan.k_chunks * ks

            n_pad = plan.n_chunks * plan.n_tile
            if node.attrs.get("bias_en", False):
                b_name = node.inputs[2]
                if b_name not in offsets:
                    off = _align64(wgt_buf)
                    b_vals = list(data.int_tensors[b_name])
                    b_vals.extend([0] * (n_pad - len(b_vals)))
                    wgt_buf.extend(struct.pack(f"<{n_pad}i", *b_vals))
                    offsets[b_name] = off

            if int(node.attrs.get("quant_gran", 0)) == 1:
                sc_name = node.attrs["quant_scale_tensor"]
                zp_name = node.attrs["quant_zp_tensor"]
                if sc_name not in offsets:
                    off = _align64(wgt_buf)
                    sc_vals = list(data.int_tensors[sc_name])
                    sc_vals.extend([0] * (n_pad - len(sc_vals)))
                    wgt_buf.extend(struct.pack(f"<{n_pad}H", *sc_vals))
                    offsets[sc_name] = off
                if zp_name not in offsets:
                    off = _align64(wgt_buf)
                    zp_vals = list(data.int_tensors[zp_name])
                    pad_zp = zp_vals[0] if zp_vals else 0
                    zp_vals.extend([pad_zp] * (n_pad - len(zp_vals)))
                    wgt_buf.extend(struct.pack(f"<{n_pad}h", *zp_vals))
                    offsets[zp_name] = off

        elif node.op_type == "BiasAdd":
            b_name = node.inputs[1]
            if b_name not in offsets:
                off = _align64(wgt_buf)
                b_vals = list(data.int_tensors[b_name])
                wgt_buf.extend(struct.pack(f"<{len(b_vals)}b", *b_vals))
                offsets[b_name] = off

    _align64(wgt_buf)
    return PackedWeightLayout(
        wgt_bytes=bytes(wgt_buf),
        const_bytes=b"",
        offsets=offsets,
        k_step_bytes=k_step_bytes,
        n_macro_step_bytes=n_macro_step_bytes,
    )
