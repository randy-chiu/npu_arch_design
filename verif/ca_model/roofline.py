"""Theoretical Roofline ceiling calculator for Edge-AI NPU SKUs (Matrix + Vision CNN + YOLOv8s Projection).

Design-Doc: verif/ca_model/p1_ca_model_lld.md, docs/architecture_rationale_4t_20t.md
Sections: §5.2.3, §5.2.4, §5.3, §4.1, 附录 A
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Given a target SKU and an operator/shape (supporting GEMM and Phase 2A-2 Vision CNN operators:
conv2d_int8 / dwconv_int8 / maxpool2d_int8 / resize_int8 / silu_lut_int8 plus short aliases),
computes ideal Compute-Bound cycles, Memory-Bound cycles (unique minimum external DDR bytes
`ext_io_min_bytes`), Roofline lower-bound cycles, bottleneck classification, `% of Roofline`,
and the phased `YOLOv8s INT8` 4T analytical projection (`MFU 58%-68%`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sw.common.hw_cost_primitives import VEC_LANE_WIDTH, VEC_SFU_LANE_WIDTH
from sw.common.shape_key import canonical_op_kind, canonical_shape_key
from sw.compiler.ir.npu_sku_params import SKUS

_DTYPE_BYTES: Dict[str, float] = {
    "INT8": 1.0,
    "UINT8": 1.0,
    "INT4": 0.5,
    "UINT4": 0.5,
    "W4A8": 1.0,
    "FP16": 2.0,
    "BF16": 2.0,
    "INT32": 4.0,
    "FP32": 4.0,
}

# Off-chip effective DDR bandwidth ceiling (GB/s) per SKU, aligned with
# docs/architecture_rationale_4t_20t.md §4.1 and sku_config.py presets.
_SKU_EFF_DDR_BW_GBPS: Dict[str, float] = {
    "GEN1_4T": 32.0,         # 64-bit LPDDR5-5500 effective 32 GB/s -> 32 B/cyc @ 1.0 GHz (Ridge 128 Ops/B)
    "GEN2_20T": 100.0,       # 128-bit LPDDR5X-8533 effective 100 GB/s -> 80 B/cyc @ 1.25 GHz (Ridge 204.8 Ops/B)
    "KV260_ITER1_K2": 10.0,  # ZynqMP HP0 DDR4 (capped by 1x128b AXI = 16 B/cyc @ 100 MHz -> Ridge 64 Ops/B)
    "KV260_ITER3A_K4": 10.0, # ZynqMP HP0+HP1 DDR4 (capped by 2x128b AXI = 32 B/cyc @ 200 MHz -> Ridge 64 Ops/B)
}

_CONV_KEY_RE = re.compile(
    r"^(?P<n>\d+)x(?P<h>\d+)x(?P<w>\d+)x(?P<c>\d+)_k(?P<kh>\d+)x(?P<kw>\d+)"
    r"(?:_oc(?P<oc>\d+))?_s(?P<sh>\d+)(?:x(?P<sw>\d+))?_p(?P<pads>\d+(?:x\d+){0,3})"
    r"(?:_d(?P<dh>\d+)(?:x(?P<dw>\d+))?)?(?:_dt=(?P<dt>[a-z0-9_]+))?$"
)
_RESIZE_KEY_RE = re.compile(
    r"^(?P<n>\d+)x(?P<ih>\d+)x(?P<iw>\d+)x(?P<c>\d+)_to_(?P<oh>\d+)x(?P<ow>\d+)"
    r"_(?P<mode>nearest|linear|bilinear)_(?P<coord>asymmetric|half_pixel)"
    r"(?P<ac>_ac1)?(?:_dt=(?P<dt>[a-z0-9_]+))?$"
)
_SILU_KEY_RE = re.compile(
    r"^(?P<dims>\d+(?:x\d+){1,3})_(?P<func>[a-z0-9_]+?)(?:_dt=(?P<dt>[a-z0-9_]+))?$"
)
_GEMM_KEY_RE = re.compile(
    r"^(?P<m>\d+)x(?P<k>\d+)x(?P<n>\d+)(?:_dt=(?P<dt>[a-z0-9_]+))?$"
)


def _parse_pads_str(pads_str: str) -> Tuple[int, int, int, int]:
    parts = [int(x) for x in pads_str.split("x")]
    if len(parts) == 1:
        p = parts[0]
        return (p, p, p, p)
    if len(parts) == 2:
        return (parts[0], parts[0], parts[1], parts[1])
    if len(parts) == 4:
        return (parts[0], parts[1], parts[2], parts[3])
    raise ValueError(f"Invalid pads encoding {pads_str!r}")


def parse_shape_key(op_kind: str, shape_str: str) -> Dict[str, Any]:
    """Parse a canonical ASCII shape_key string into a structured parameter dict."""
    op = canonical_op_kind(op_kind)
    s = shape_str.strip()
    if op == "gemm_int8":
        m = _GEMM_KEY_RE.match(s)
        if not m:
            raise ValueError(f"Invalid gemm_int8 shape_key {shape_str!r}")
        return {"M": int(m.group("m")), "K": int(m.group("k")), "N": int(m.group("n"))}
    if op in ("conv2d_int8", "dwconv_int8", "maxpool2d_int8"):
        m = _CONV_KEY_RE.match(s)
        if not m:
            raise ValueError(f"Invalid {op} shape_key {shape_str!r}")
        sh = int(m.group("sh"))
        sw = int(m.group("sw")) if m.group("sw") is not None else sh
        dh = int(m.group("dh")) if m.group("dh") is not None else 1
        dw = int(m.group("dw")) if m.group("dw") is not None else dh
        out: Dict[str, Any] = {
            "N": int(m.group("n")),
            "H": int(m.group("h")),
            "W": int(m.group("w")),
            "C": int(m.group("c")),
            "KH": int(m.group("kh")),
            "KW": int(m.group("kw")),
            "strides": (sh, sw),
            "pads": _parse_pads_str(m.group("pads")),
            "dilations": (dh, dw),
        }
        if op == "conv2d_int8":
            if m.group("oc") is None:
                raise ValueError(f"conv2d_int8 shape_key missing _oc<OC>: {shape_str!r}")
            out["OC"] = int(m.group("oc"))
        return out
    if op == "resize_int8":
        m = _RESIZE_KEY_RE.match(s)
        if not m:
            raise ValueError(f"Invalid resize_int8 shape_key {shape_str!r}")
        return {
            "N": int(m.group("n")),
            "H": int(m.group("ih")),
            "W": int(m.group("iw")),
            "C": int(m.group("c")),
            "OH": int(m.group("oh")),
            "OW": int(m.group("ow")),
            "mode": "linear" if m.group("mode") == "bilinear" else m.group("mode"),
            "coord_mode": m.group("coord"),
            "align_corners": 1 if m.group("ac") else 0,
        }
    if op == "silu_lut_int8":
        m = _SILU_KEY_RE.match(s)
        if not m:
            raise ValueError(f"Invalid silu_lut_int8 shape_key {shape_str!r}")
        dims = tuple(int(x) for x in m.group("dims").split("x"))
        return {"shape": dims, "func_id": m.group("func")}
    raise ValueError(f"Unsupported op_kind for parse_shape_key: {op_kind!r}")


@dataclass(frozen=True)
class RooflineResult:
    sku_name: str
    op_kind: str
    shape: Tuple[int, ...]
    dtype: str
    total_ops: int
    total_bytes: int
    arithmetic_intensity: float
    compute_bound_cycles: float
    memory_bound_cycles: float
    roofline_cycles: float
    bound_type: str
    shape_key: str = ""
    total_macs: int = 0
    ext_io_min_bytes: int = 0
    im2col_stream_bytes: Optional[int] = None
    im2col_memory_bound_cycles: Optional[float] = None
    engine_name: str = "MXU"

    def pct_of_roofline(self, measured_cycles: float) -> float:
        """Return achieved percentage of theoretical Roofline ceiling (0..100%)."""
        if measured_cycles <= 0:
            return 0.0
        return round(min(100.0, (self.roofline_cycles / measured_cycles) * 100.0), 2)


def _conv_out_dim(in_d: int, k: int, s: int, p0: int, p1: int, d: int = 1) -> int:
    out_d = (in_d + p0 + p1 - d * (k - 1) - 1) // s + 1
    if out_d <= 0:
        raise ValueError(f"Non-positive conv/pool output dim={out_d} for in={in_d}, k={k}, s={s}, pads=({p0},{p1}), d={d}")
    return out_d


def _extract_conv_like_params(
    op: str,
    shape: Union[Tuple[int, ...], str, Mapping[str, Any]],
    params: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    if isinstance(shape, str):
        p = parse_shape_key(op, shape)
    elif isinstance(shape, Mapping):
        p = dict(shape)
    else:
        p = dict(params) if params is not None else {}
        if shape:
            if op == "conv2d_int8":
                if len(shape) == 7:
                    n, h, w, c, oc, kh, kw = shape
                    p.setdefault("N", n); p.setdefault("H", h); p.setdefault("W", w); p.setdefault("C", c)
                    p.setdefault("OC", oc); p.setdefault("KH", kh); p.setdefault("KW", kw)
                elif len(shape) == 11:
                    n, h, w, c, oc, kh, kw, sh, sw, ph, pw = shape
                    p.setdefault("N", n); p.setdefault("H", h); p.setdefault("W", w); p.setdefault("C", c)
                    p.setdefault("OC", oc); p.setdefault("KH", kh); p.setdefault("KW", kw)
                    p.setdefault("strides", (sh, sw)); p.setdefault("pads", (ph, ph, pw, pw))
                elif len(shape) == 15:
                    n, h, w, c, oc, kh, kw, sh, sw, pt, pb, pl, pr, dh, dw = shape
                    p.setdefault("N", n); p.setdefault("H", h); p.setdefault("W", w); p.setdefault("C", c)
                    p.setdefault("OC", oc); p.setdefault("KH", kh); p.setdefault("KW", kw)
                    p.setdefault("strides", (sh, sw)); p.setdefault("pads", (pt, pb, pl, pr))
                    p.setdefault("dilations", (dh, dw))
                elif len(shape) == 4 and "OC" in p and ("KH" in p or "kernel_hw" in p or "kernel" in p):
                    n, h, w, c = shape
                    p.setdefault("N", n); p.setdefault("H", h); p.setdefault("W", w); p.setdefault("C", c)
                else:
                    raise ValueError(
                        f"conv2d_int8 shape tuple must have 7, 11, or 15 ints (or 4D NHWC + params), got {shape}"
                    )
            else:
                if len(shape) == 6:
                    n, h, w, c, kh, kw = shape
                    p.setdefault("N", n); p.setdefault("H", h); p.setdefault("W", w); p.setdefault("C", c)
                    p.setdefault("KH", kh); p.setdefault("KW", kw)
                elif len(shape) == 10:
                    n, h, w, c, kh, kw, sh, sw, ph, pw = shape
                    p.setdefault("N", n); p.setdefault("H", h); p.setdefault("W", w); p.setdefault("C", c)
                    p.setdefault("KH", kh); p.setdefault("KW", kw)
                    p.setdefault("strides", (sh, sw)); p.setdefault("pads", (ph, ph, pw, pw))
                elif len(shape) == 4 and ("KH" in p or "kernel_hw" in p or "kernel" in p):
                    n, h, w, c = shape
                    p.setdefault("N", n); p.setdefault("H", h); p.setdefault("W", w); p.setdefault("C", c)
                else:
                    raise ValueError(
                        f"{op} shape tuple must have 6 or 10 ints (or 4D NHWC + params), got {shape}"
                    )
    if params is not None:
        for k, v in params.items():
            p.setdefault(k, v)
    return p


def _norm_2d_pair(val: Any, default: Tuple[int, int]) -> Tuple[int, int]:
    if val is None:
        return default
    if isinstance(val, int):
        return (val, val)
    return (int(val[0]), int(val[1]))


def _norm_pads(val: Any) -> Tuple[int, int, int, int]:
    if val is None:
        return (0, 0, 0, 0)
    if isinstance(val, int):
        return (val, val, val, val)
    if len(val) == 2:
        return (int(val[0]), int(val[0]), int(val[1]), int(val[1]))
    return (int(val[0]), int(val[1]), int(val[2]), int(val[3]))


def compute_roofline(
    sku_name: str,
    op_kind: str,
    shape: Union[Tuple[int, ...], str, Mapping[str, Any]],
    dtype: str = "INT8",
    wgt_dtype: Optional[str] = None,
    *,
    params: Optional[Mapping[str, Any]] = None,
    per_channel: bool = True,
    onchip_input: bool = False,
) -> RooflineResult:
    """Compute theoretical Compute-Bound and Memory-Bound cycle limits for (sku, op_kind, shape)."""
    if sku_name not in SKUS:
        raise KeyError(f"Unknown SKU {sku_name!r}; available: {sorted(SKUS.keys())}")
    sku = SKUS[sku_name]
    num_cores = int(sku.get("num_cores", 1))
    macs_per_cyc = int(sku["macs_per_core"]) * num_cores
    freq_mhz = int(sku.get("freq_mhz", 1000))
    axi_port_bytes_per_cyc = (int(sku["axi_data_bits"]) // 8) * int(sku.get("axi_num_ports", 1))
    ddr_bw_gbps = _SKU_EFF_DDR_BW_GBPS.get(sku_name, 0.0)
    if ddr_bw_gbps > 0.0:
        eff_bytes_per_cyc = min(float(axi_port_bytes_per_cyc), (ddr_bw_gbps * 1000.0) / float(freq_mhz))
    else:
        eff_bytes_per_cyc = float(axi_port_bytes_per_cyc)
    vec_lanes = int(sku.get("vec_lanes", VEC_LANE_WIDTH)) * num_cores

    dt_upper = dtype.upper()
    act_b = _DTYPE_BYTES.get(dt_upper, 1.0)
    if wgt_dtype is not None:
        wgt_b = _DTYPE_BYTES.get(wgt_dtype.upper(), act_b)
    elif dt_upper == "W4A8":
        wgt_b = 0.5
    else:
        wgt_b = act_b
    out_b = act_b
    d_type = 1 if act_b <= 1.0 else 2
    ops_per_cyc = (2 * macs_per_cyc) / float(d_type)

    op_raw = op_kind.strip().lower()
    op = canonical_op_kind(op_raw)
    if op in ("linear", "matmul"):
        op = "gemm_int8"

    total_macs = 0
    im2col_stream_bytes: Optional[int] = None
    im2col_mem_cyc: Optional[float] = None
    engine_name = "MXU"
    shape_key = ""
    shape_tuple: Tuple[int, ...] = ()

    if op == "gemm_int8":
        if isinstance(shape, str):
            gp = parse_shape_key("gemm_int8", shape)
            m, k, n = gp["M"], gp["K"], gp["N"]
        elif isinstance(shape, Mapping):
            m, k, n = int(shape["M"]), int(shape["K"]), int(shape["N"])
        else:
            if len(shape) != 3:
                raise ValueError(f"GEMM shape must be (M, K, N), got {shape}")
            m, k, n = int(shape[0]), int(shape[1]), int(shape[2])
        shape_tuple = (m, k, n)
        total_macs = m * k * n
        total_ops = 2 * total_macs
        total_bytes = int(math.ceil(m * k * act_b + k * n * wgt_b + m * n * out_b))
        compute_cycles = total_ops / float(ops_per_cyc)
        sk_params: Dict[str, Any] = {"M": m, "K": k, "N": n}
        if dt_upper == "W4A8":
            sk_params.update({"act_dtype": "INT8", "wgt_dtype": "INT4", "out_dtype": "INT8"})
        elif dt_upper != "INT8":
            sk_params["dtype"] = dt_upper
        shape_key = canonical_shape_key("gemm_int8", sk_params)

    elif op == "conv2d_int8":
        p = _extract_conv_like_params(op, shape, params)
        n, ih, iw, ic = int(p.get("N", 1)), int(p["H"]), int(p["W"]), int(p["C"])
        oc = int(p["OC"])
        kh, kw = (
            _norm_2d_pair(p.get("kernel_hw", p.get("kernel")), (1, 1))
            if ("kernel_hw" in p or "kernel" in p)
            else (int(p["KH"]), int(p["KW"]))
        )
        sh, sw = _norm_2d_pair(p.get("strides", p.get("stride")), (1, 1))
        pt, pb, pl, pr = _norm_pads(p.get("pads", p.get("pad")))
        dh, dw = _norm_2d_pair(p.get("dilations", p.get("dilation")), (1, 1))
        oh = _conv_out_dim(ih, kh, sh, pt, pb, dh)
        ow = _conv_out_dim(iw, kw, sw, pl, pr, dw)
        total_macs = n * oh * ow * oc * kh * kw * ic
        total_ops = 2 * total_macs
        b_aux = (8 * oc) if per_channel else 0
        total_bytes = int(math.ceil(act_b * n * ih * iw * ic + wgt_b * oc * kh * kw * ic + out_b * n * oh * ow * oc + b_aux))
        im2col_stream_bytes = int(
            math.ceil(act_b * n * oh * ow * kh * kw * ic + wgt_b * oc * kh * kw * ic + out_b * n * oh * ow * oc + b_aux)
        )
        im2col_mem_cyc = round(im2col_stream_bytes / eff_bytes_per_cyc, 2)
        compute_cycles = total_ops / float(ops_per_cyc)
        shape_tuple = (n, ih, iw, ic, oc, kh, kw)
        sk_p = {
            "N": n, "H": ih, "W": iw, "C": ic, "OC": oc,
            "KH": kh, "KW": kw, "strides": (sh, sw), "pads": (pt, pb, pl, pr), "dilations": (dh, dw),
        }
        if dt_upper == "W4A8":
            sk_p.update({"act_dtype": "INT8", "wgt_dtype": "INT4", "out_dtype": "INT8"})
        elif dt_upper != "INT8":
            sk_p["dtype"] = dt_upper
        shape_key = canonical_shape_key("conv2d_int8", sk_p)

    elif op == "dwconv_int8":
        p = _extract_conv_like_params(op, shape, params)
        n, ih, iw, c = int(p.get("N", 1)), int(p["H"]), int(p["W"]), int(p["C"])
        kh, kw = (
            _norm_2d_pair(p.get("kernel_hw", p.get("kernel")), (3, 3))
            if ("kernel_hw" in p or "kernel" in p)
            else (int(p["KH"]), int(p["KW"]))
        )
        sh, sw = _norm_2d_pair(p.get("strides", p.get("stride")), (1, 1))
        pt, pb, pl, pr = _norm_pads(p.get("pads", p.get("pad")))
        dh, dw = _norm_2d_pair(p.get("dilations", p.get("dilation")), (1, 1))
        oh = _conv_out_dim(ih, kh, sh, pt, pb, dh)
        ow = _conv_out_dim(iw, kw, sw, pl, pr, dw)
        total_macs = n * oh * ow * c * kh * kw
        total_ops = 2 * total_macs
        b_aux = (8 * c) if per_channel else 0
        total_bytes = int(math.ceil(act_b * n * ih * iw * c + wgt_b * c * kh * kw + out_b * n * oh * ow * c + b_aux))
        # Table 5-1b: VEC_FMA (INT32) 8-Lane II=3 -> effective (8/3) MAC/cyc per core
        compute_cycles = total_macs / ((8.0 / 3.0) * num_cores)
        engine_name = "VEC_FMA"
        shape_tuple = (n, ih, iw, c, kh, kw)
        sk_p = {
            "N": n, "H": ih, "W": iw, "C": c,
            "KH": kh, "KW": kw, "strides": (sh, sw), "pads": (pt, pb, pl, pr), "dilations": (dh, dw),
        }
        if dt_upper != "INT8":
            sk_p["dtype"] = dt_upper
        shape_key = canonical_shape_key("dwconv_int8", sk_p)

    elif op == "maxpool2d_int8":
        p = _extract_conv_like_params(op, shape, params)
        n, ih, iw, c = int(p.get("N", 1)), int(p["H"]), int(p["W"]), int(p["C"])
        kh, kw = (
            _norm_2d_pair(p.get("kernel_hw", p.get("kernel")), (2, 2))
            if ("kernel_hw" in p or "kernel" in p)
            else (int(p["KH"]), int(p["KW"]))
        )
        sh, sw = _norm_2d_pair(p.get("strides", p.get("stride")), (1, 1))
        pt, pb, pl, pr = _norm_pads(p.get("pads", p.get("pad")))
        oh = _conv_out_dim(ih, kh, sh, pt, pb, 1)
        ow = _conv_out_dim(iw, kw, sw, pl, pr, 1)
        total_macs = 0
        total_ops = n * oh * ow * c * max(1, kh * kw - 1)
        total_bytes = int(math.ceil(act_b * n * ih * iw * c + out_b * n * oh * ow * c))
        compute_cycles = total_ops / float(vec_lanes)
        engine_name = "VEC_MAX"
        shape_tuple = (n, ih, iw, c, kh, kw)
        sk_p = {
            "N": n, "H": ih, "W": iw, "C": c,
            "KH": kh, "KW": kw, "strides": (sh, sw), "pads": (pt, pb, pl, pr),
        }
        if dt_upper != "INT8":
            sk_p["dtype"] = dt_upper
        shape_key = canonical_shape_key("maxpool2d_int8", sk_p)

    elif op == "resize_int8":
        if isinstance(shape, str):
            p = parse_shape_key("resize_int8", shape)
        elif isinstance(shape, Mapping):
            p = dict(shape)
        else:
            p = dict(params) if params is not None else {}
            if len(shape) == 6:
                n, ih, iw, c, oh, ow = shape
                p.setdefault("N", n); p.setdefault("H", ih); p.setdefault("W", iw); p.setdefault("C", c)
                p.setdefault("OH", oh); p.setdefault("OW", ow)
            else:
                raise ValueError(f"resize_int8 shape must be (N, IH, IW, C, OH, OW) or shape_key, got {shape}")
        if params is not None:
            for k, v in params.items():
                p.setdefault(k, v)
        n, ih, iw, c = int(p.get("N", 1)), int(p["H"]), int(p["W"]), int(p["C"])
        oh, ow = int(p["OH"]), int(p["OW"])
        mode_raw = str(p.get("mode", "nearest")).strip().lower()
        mode = "linear" if mode_raw == "bilinear" else mode_raw
        coord_mode = str(p.get("coord_mode", "asymmetric")).strip().lower()
        align_corners = int(p.get("align_corners", 0))
        total_macs = 0
        out_elems = n * oh * ow * c
        total_ops = (1 if mode == "nearest" else 7) * out_elems
        total_bytes = int(math.ceil(act_b * n * ih * iw * c + out_b * out_elems))
        # Table 5-1b: TMA_RESIZE Nearest 32 B/cyc, Bilinear 8 B/cyc per core
        rsz_bytes_per_cyc = (32.0 if mode == "nearest" else 8.0) * num_cores
        compute_cycles = (out_b * out_elems) / rsz_bytes_per_cyc
        engine_name = "TMA_RESIZE"
        shape_tuple = (n, ih, iw, c, oh, ow)
        sk_p = {
            "N": n, "H": ih, "W": iw, "C": c, "OH": oh, "OW": ow,
            "mode": mode, "coord_mode": coord_mode, "align_corners": align_corners,
        }
        if dt_upper != "INT8":
            sk_p["dtype"] = dt_upper
        shape_key = canonical_shape_key("resize_int8", sk_p)

    elif op == "silu_lut_int8":
        if isinstance(shape, str):
            p = parse_shape_key("silu_lut_int8", shape)
            dims = tuple(int(x) for x in p["shape"])
            func_id = str(p.get("func_id", "silu"))
        elif isinstance(shape, Mapping):
            p = dict(shape)
            dims = tuple(int(x) for x in p["shape"]) if "shape" in p else (int(p.get("N", 1)), int(p["H"]), int(p["W"]), int(p["C"]))
            func_id = str(p.get("func_id", "silu"))
        else:
            dims = tuple(int(x) for x in shape)
            func_id = str((params or {}).get("func_id", "silu"))
        n_elems = math.prod(dims)
        total_macs = 0
        total_ops = n_elems
        # Table 5-1b: standalone = act_b*N + out_b*N + 256B; fused on-chip = 256B LUT load only
        total_bytes = 256 if onchip_input else int(math.ceil(act_b * n_elems + out_b * n_elems + 256))
        compute_cycles = float(math.ceil(n_elems / float(VEC_SFU_LANE_WIDTH * num_cores)))
        engine_name = "VEC_SFU"
        shape_tuple = dims
        sk_p: Dict[str, Any] = {"shape": dims, "func_id": func_id}
        if dt_upper != "INT8":
            sk_p["dtype"] = dt_upper
        shape_key = canonical_shape_key("silu_lut_int8", sk_p)

    elif op in ("bias_add_int8", "relu_int8", "residual_add_int8", "rmsnorm", "softmax"):
        if isinstance(shape, (str, Mapping)):
            raise ValueError(f"{op} requires integer shape tuple, got {shape!r}")
        if len(shape) < 2:
            raise ValueError(f"VEC shape must be at least 2D (M, N), got {shape}")
        shape_tuple = tuple(int(x) for x in shape)
        elems = math.prod(shape_tuple)
        ops_factor = 4 if op in ("rmsnorm", "softmax") else 1
        io_tensors = 3 if op == "residual_add_int8" else 2
        total_ops = elems * ops_factor
        total_bytes = int(math.ceil(elems * act_b * io_tensors))
        compute_cycles = total_ops / float(vec_lanes)
        engine_name = "VEC"
        if op in ("bias_add_int8", "relu_int8", "residual_add_int8"):
            sk_p = {"shape": shape_tuple}
            if dt_upper != "INT8":
                sk_p["dtype"] = dt_upper
            shape_key = canonical_shape_key(op, sk_p)
    else:
        raise ValueError(f"Unsupported op_kind for Roofline calculator: {op_kind!r}")

    memory_cycles = total_bytes / eff_bytes_per_cyc
    roofline_cycles = max(compute_cycles, memory_cycles)
    bound_type = "COMPUTE_BOUND" if compute_cycles >= memory_cycles else "MEMORY_BOUND"
    ai = total_ops / float(max(1, total_bytes))

    return RooflineResult(
        sku_name=sku_name,
        op_kind=op,
        shape=shape_tuple,
        dtype=dt_upper,
        total_ops=total_ops,
        total_bytes=total_bytes,
        arithmetic_intensity=round(ai, 2),
        compute_bound_cycles=round(compute_cycles, 2),
        memory_bound_cycles=round(memory_cycles, 2),
        roofline_cycles=round(roofline_cycles, 2),
        bound_type=bound_type,
        shape_key=shape_key,
        total_macs=total_macs,
        ext_io_min_bytes=total_bytes,
        im2col_stream_bytes=im2col_stream_bytes,
        im2col_memory_bound_cycles=im2col_mem_cyc,
        engine_name=engine_name,
    )


def project_yolov8s_int8_4t(sku_name: str = "GEN1_4T") -> Dict[str, Any]:
    """Return phased analytical Roofline & MFU projection for YOLOv8s INT8 (640x640x3, §5.2.4 Table 5-1c)."""
    if sku_name not in SKUS:
        raise KeyError(f"Unknown SKU {sku_name!r}; available: {sorted(SKUS.keys())}")
    sku = SKUS[sku_name]
    num_cores = int(sku.get("num_cores", 1))
    freq_mhz = int(sku.get("freq_mhz", 1000))
    ops_per_cyc = 2 * int(sku["macs_per_core"]) * num_cores
    peak_tops = (ops_per_cyc * freq_mhz) / 1e6

    total_gops = 28.6
    ideal_comp_cyc = (total_gops * 1e9) / float(ops_per_cyc)

    # Scale relative to GEN1_4T (4096 Ops/cyc) reference Table 5-1c
    scale_factor = 4096.0 / float(ops_per_cyc)
    stages = [
        {
            "stage": "stem",
            "description": "Stem entry (C_in=3->32, padding tax + high-res input traffic)",
            "gops": 0.60,
            "gops_share_pct": 2.1,
            "mfu_range_pct": [25.0, 35.0],
            "projected_cycles_m_range": [round(0.42 * scale_factor, 2), round(0.59 * scale_factor, 2)],
        },
        {
            "stage": "p3_p4_hot_conv",
            "description": "P3/P4 3x3 & 1x1 hot Conv2D (xBG weight resident + K_t<=256 4KB IBUF_A)",
            "gops": 23.60,
            "gops_share_pct": 82.5,
            "mfu_range_pct": [70.0, 85.0],
            "projected_cycles_m_range": [round(6.78 * scale_factor, 2), round(8.23 * scale_factor, 2)],
        },
        {
            "stage": "p5_large_weight",
            "description": "P5 deep large-weight layers (20x20x512, streaming weights + acc_en=1)",
            "gops": 4.40,
            "gops_share_pct": 15.4,
            "mfu_range_pct": [55.0, 62.0],
            "projected_cycles_m_range": [round(1.73 * scale_factor, 2), round(1.95 * scale_factor, 2)],
        },
        {
            "stage": "non_matrix_tail",
            "description": "Exposed tail of VEC_SFU(SiLU) + SPPF MaxPool2d 5x5 + PAN-FPN Resize 2x + Concat",
            "gops": 0.0,
            "gops_share_pct": 0.0,
            "mfu_range_pct": None,
            "projected_cycles_m_range": [round(1.00 * scale_factor, 2), round(1.30 * scale_factor, 2)],
        },
    ]

    tot_cyc_m_lo = round(10.25 * scale_factor, 2)
    tot_cyc_m_hi = round(12.02 * scale_factor, 2)
    mfu_lo = round((ideal_comp_cyc / (tot_cyc_m_hi * 1e6)), 4)
    mfu_hi = round((ideal_comp_cyc / (tot_cyc_m_lo * 1e6)), 4)
    fps_lo = round((freq_mhz * 1e6) / (tot_cyc_m_hi * 1e6), 1)
    fps_hi = round((freq_mhz * 1e6) / (tot_cyc_m_lo * 1e6), 1)

    return {
        "model": "YOLOv8s_INT8",
        "input_shape": [1, 640, 640, 3],
        "sku_name": sku_name,
        "peak_tops_int8": round(peak_tops, 3),
        "total_gops": total_gops,
        "ideal_compute_cycles": int(round(ideal_comp_cyc)),
        "stages": stages,
        "total_projected_cycles_m_range": [tot_cyc_m_lo, tot_cyc_m_hi],
        "projected_mfu_range": [mfu_lo, mfu_hi],
        "projected_fps_range": [fps_lo, fps_hi],
        "passes_55pct_mfu_gate": mfu_lo >= 0.55,
    }


def _parse_cli_shape(shape_arg: str) -> Union[Tuple[int, ...], str]:
    s = shape_arg.strip()
    if "," in s:
        return tuple(int(x.strip()) for x in s.split(",") if x.strip())
    return s


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Edge-AI NPU Theoretical Roofline Ceiling Calculator")
    parser.add_argument("--sku", default="GEN1_4T", choices=sorted(SKUS.keys()))
    parser.add_argument(
        "--op",
        default="gemm_int8",
        help="Operator kind (gemm_int8, conv2d_int8, dwconv_int8, maxpool2d_int8, resize_int8, silu_lut_int8, etc.)",
    )
    parser.add_argument(
        "--shape",
        default=None,
        help="Comma-separated dims (e.g. 64,192,192) or canonical shape_key (e.g. 1x80x80x128_k3x3_oc128_s1_p1)",
    )
    parser.add_argument("--dtype", default="INT8")
    parser.add_argument("--measured-cycles", type=float, default=None)
    parser.add_argument("--no-per-channel", action="store_true", help="Exclude 8*OC per-channel aux table bytes")
    parser.add_argument("--onchip-input", action="store_true", help="Fused on-chip input for silu_lut_int8")
    parser.add_argument(
        "--yolov8s-projection",
        action="store_true",
        help="Output phased YOLOv8s INT8 (640x640x3) analytical Roofline projection (LLD §5.2.4 Table 5-1c)",
    )
    args = parser.parse_args(argv)

    if args.yolov8s_projection:
        print(json.dumps(project_yolov8s_int8_4t(args.sku), indent=2, ensure_ascii=False))
        return 0

    if not args.shape:
        parser.error("--shape is required unless --yolov8s-projection is specified")

    parsed_shape = _parse_cli_shape(args.shape)
    res = compute_roofline(
        args.sku,
        args.op,
        parsed_shape,
        dtype=args.dtype,
        per_channel=not args.no_per_channel,
        onchip_input=args.onchip_input,
    )
    out = asdict(res)
    if args.measured_cycles is not None:
        out["measured_cycles"] = args.measured_cycles
        out["pct_of_roofline"] = res.pct_of_roofline(args.measured_cycles)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
