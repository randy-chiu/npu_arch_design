"""3.2b Contract-Driven Weight Packer: delegates fractal packing to 3.1 OpFamily.pack_weights() + 64B alignment.

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §1.3, §5.3, §5.4
Contracts: sw/kernels/registry.py, sw/kernels/base.py, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import Subgraph, TensorDesc
from sw.compiler.ir.npu_sku_params import COMMON_PARAMS
from sw.kernels.registry import KERNEL_REGISTRY, get_op_family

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


def pack_weights_for_subgraph(
    subgraph: Subgraph,
    plans: List[TilePlan],
    tensors: Dict[str, TensorDesc],
    data: TensorDataStore,
) -> PackedWeightLayout:
    """Pack weights, biases, and per-channel scales/zps via 3.1 OpFamily callbacks into 64B-aligned `wgt_bytes`."""
    wgt_buf = bytearray()
    offsets: Dict[str, int] = {}
    k_step_bytes: Dict[str, int] = {}
    n_macro_step_bytes: Dict[str, int] = {}

    for node, plan in zip(subgraph.nodes, plans):
        family = get_op_family(plan.op_kind)
        layout_spec = family.layout_dtype()

        if layout_spec.has_weight_packer:
            w_name = node.inputs[1]
            if w_name not in offsets:
                off = _align64(wgt_buf)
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

        elif "bias" in layout_spec.input_layouts and len(node.inputs) >= 2:
            b_name = node.inputs[1]
            if b_name not in offsets and b_name in data.int_tensors:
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
