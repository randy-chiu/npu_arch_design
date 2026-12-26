"""Single Source of Truth for canonical op_kind, shape_key, and JSONC SHA-256 hashing.

# Design-Doc: sw/kernels/docs/p1_kernels_lld.md, sw/compiler/docs/3.2_compiler_overview_lld.md
# Sections: §5.3, §5.4.1, §4.6.3
# Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Pure Python standard-library module with zero internal dependencies, shared across
3.1 kernels, 3.2b/3.2c compiler passes, 1.4 CA model, and 4.2 eval_kernel.py to
eliminate shape_key and JSONC hash drift.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple, Union

# ── 1. Canonical Op Kind Normalization (10 Active OpFamilies + Short Aliases) ──

CANONICAL_OP_KINDS: Tuple[str, ...] = (
    "gemm_int8",
    "conv2d_int8",
    "dwconv_int8",
    "maxpool2d_int8",
    "resize_int8",
    "silu_lut_int8",
    "concat_int8",
    "bias_add_int8",
    "relu_int8",
    "residual_add_int8",
)

_OP_KIND_ALIASES: Mapping[str, str] = {
    # Canonical self-mappings
    "gemm_int8": "gemm_int8",
    "conv2d_int8": "conv2d_int8",
    "dwconv_int8": "dwconv_int8",
    "maxpool2d_int8": "maxpool2d_int8",
    "resize_int8": "resize_int8",
    "silu_lut_int8": "silu_lut_int8",
    "concat_int8": "concat_int8",
    "bias_add_int8": "bias_add_int8",
    "relu_int8": "relu_int8",
    "residual_add_int8": "residual_add_int8",
    # Short aliases mandated by p1_kernels_lld.md §2.1 & §5.3
    "gemm": "gemm_int8",
    "conv2d": "conv2d_int8",
    "dwconv": "dwconv_int8",
    "maxpool2d": "maxpool2d_int8",
    "resize": "resize_int8",
    "vec_sfu_lut": "silu_lut_int8",
    "silu_lut": "silu_lut_int8",
    "lut_act_int8": "silu_lut_int8",
    "concat": "concat_int8",
    "bias_add": "bias_add_int8",
    "relu": "relu_int8",
    "residual_add": "residual_add_int8",
}

# Dtype short codes (p1_kernels_lld.md §5.3)
_DTYPE_SHORT_MAP: Mapping[str, str] = {
    "INT8": "i8",
    "I8": "i8",
    "UINT8": "u8",
    "U8": "u8",
    "INT16": "i16",
    "I16": "i16",
    "INT32": "i32",
    "I32": "i32",
    "FP16": "f16",
    "F16": "f16",
    "BF16": "bf16",
    "FP32": "f32",
    "F32": "f32",
    "INT4": "i4",
    "I4": "i4",
    "UINT4": "u4",
    "U4": "u4",
    "Q15": "q15",
    "FP8_E4M3": "fp8_e4m3",
    "FP8_E5M2": "fp8_e5m2",
}

_FUNC_ID_RE = re.compile(r"^[a-z0-9_]+$")

# Matches JSON double-quoted strings, // line comments, or /* ... */ block comments
_JSONC_TOKEN_RE = re.compile(
    r'("(?:\\.|[^"\\])*")|//[^\r\n]*|/\*[\s\S]*?\*/',
)


def canonical_op_kind(op_kind: str) -> str:
    """Normalize an operator kind name or short alias to its canonical lower-case form."""
    if not isinstance(op_kind, str):
        raise ValueError(f"op_kind must be a non-empty str, got {type(op_kind).__name__}")
    norm = op_kind.strip().lower()
    if not norm:
        raise ValueError("op_kind must be a non-empty str")
    return _OP_KIND_ALIASES.get(norm, norm)


# ── 2. Strict Parameter Validators (Reject bool & Non-Positive Dimensions) ──


def _require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Parameter {name!r} must be a positive int (not bool), got {val!r}")
    return val


def _require_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"Parameter {name!r} must be a non-negative int (not bool), got {val!r}")
    return val


def _lookup_first(params: Mapping[str, Any], keys: Sequence[str], *, default: Any = None) -> Tuple[bool, Any]:
    for k in keys:
        if k in params and params[k] is not None:
            return True, params[k]
    return False, default


def _require_param_pos_int(params: Mapping[str, Any], keys: Sequence[str], name: str, *, default: Any = None) -> int:
    found, val = _lookup_first(params, keys, default=default)
    if not found and default is None:
        raise ValueError(f"Missing required integer parameter {name!r} (checked keys: {tuple(keys)})")
    return _require_pos_int(val, name)


def _norm_dtype_short(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Parameter {name!r} must be a non-empty dtype string, got {val!r}")
    key = val.strip().upper()
    if key not in _DTYPE_SHORT_MAP:
        raise ValueError(f"Unsupported dtype {val!r} for {name!r}")
    return _DTYPE_SHORT_MAP[key]


def _parse_pair_pos(params: Mapping[str, Any], pair_keys: Sequence[str], h_keys: Sequence[str], w_keys: Sequence[str], name: str, *, default: Tuple[int, int] | None = None) -> Tuple[int, int]:
    found, val = _lookup_first(params, pair_keys)
    if found:
        if isinstance(val, bool):
            raise ValueError(f"Parameter {name!r} must be an int or 2-int sequence (not bool), got {val!r}")
        if isinstance(val, int):
            v = _require_pos_int(val, name)
            return (v, v)
        if isinstance(val, (tuple, list)) and len(val) == 2:
            return (_require_pos_int(val[0], f"{name}[0]"), _require_pos_int(val[1], f"{name}[1]"))
        raise ValueError(f"Parameter {name!r} must be a positive int or 2-element sequence, got {val!r}")
    fh, vh = _lookup_first(params, h_keys)
    fw, vw = _lookup_first(params, w_keys)
    if fh or fw:
        if not (fh and fw):
            raise ValueError(f"Both height and width must be specified for {name!r}")
        return (_require_pos_int(vh, f"{name}_h"), _require_pos_int(vw, f"{name}_w"))
    if default is not None:
        return default
    raise ValueError(f"Missing required 2D parameter {name!r}")


def _parse_pads_4(params: Mapping[str, Any]) -> Tuple[int, int, int, int]:
    found, val = _lookup_first(params, ("pads", "pad", "p"))
    if found:
        if isinstance(val, bool):
            raise ValueError(f"Parameter 'pads' must not be bool, got {val!r}")
        if isinstance(val, int):
            p = _require_nonneg_int(val, "pads")
            return (p, p, p, p)
        if isinstance(val, (tuple, list)):
            if len(val) == 2:
                ph = _require_nonneg_int(val[0], "pads[0]")
                pw = _require_nonneg_int(val[1], "pads[1]")
                return (ph, ph, pw, pw)
            if len(val) == 4:
                return (
                    _require_nonneg_int(val[0], "pads[0]"),
                    _require_nonneg_int(val[1], "pads[1]"),
                    _require_nonneg_int(val[2], "pads[2]"),
                    _require_nonneg_int(val[3], "pads[3]"),
                )
        raise ValueError(f"Parameter 'pads' must be int, 2-tuple, or 4-tuple, got {val!r}")
    f_pt, pt = _lookup_first(params, ("PT", "pt", "pad_t"))
    f_pb, pb = _lookup_first(params, ("PB", "pb", "pad_b"))
    f_pl, pl = _lookup_first(params, ("PL", "pl", "pad_l"))
    f_pr, pr = _lookup_first(params, ("PR", "pr", "pad_r"))
    if any((f_pt, f_pb, f_pl, f_pr)):
        return (
            _require_nonneg_int(pt if f_pt else 0, "PT"),
            _require_nonneg_int(pb if f_pb else 0, "PB"),
            _require_nonneg_int(pl if f_pl else 0, "PL"),
            _require_nonneg_int(pr if f_pr else 0, "PR"),
        )
    return (0, 0, 0, 0)


def _format_strides(sh: int, sw: int) -> str:
    return f"s{sh}" if sh == sw else f"s{sh}x{sw}"


def _format_pads(pt: int, pb: int, pl: int, pr: int) -> str:
    if pt == pb == pl == pr:
        return f"p{pt}"
    return f"p{pt}x{pb}x{pl}x{pr}"


def _format_dilations(dh: int, dw: int) -> str:
    if dh == 1 and dw == 1:
        return ""
    return f"_d{dh}" if dh == dw else f"_d{dh}x{dw}"


def _format_tri_dtype_suffix(params: Mapping[str, Any]) -> str:
    base_dt = params.get("dtype", "INT8")
    act_dt = _norm_dtype_short(params.get("act_dtype", params.get("in_dtype", base_dt)), "act_dtype")
    wgt_dt = _norm_dtype_short(params.get("wgt_dtype", "INT8"), "wgt_dtype")
    out_dt = _norm_dtype_short(params.get("out_dtype", base_dt), "out_dtype")
    if (act_dt, wgt_dt, out_dt) == ("i8", "i8", "i8"):
        return ""
    return f"_dt={act_dt}_{wgt_dt}_{out_dt}"


def _format_single_dtype_suffix(params: Mapping[str, Any]) -> str:
    in_raw = params.get("dtype", params.get("act_dtype", params.get("in_dtype", "INT8")))
    in_dt = _norm_dtype_short(in_raw, "dtype")
    out_raw = params.get("out_dtype")
    if out_raw is not None:
        out_dt = _norm_dtype_short(out_raw, "out_dtype")
        if out_dt != in_dt:
            return f"_dt={in_dt}_{out_dt}"
    if in_dt == "i8":
        return ""
    return f"_dt={in_dt}"


def _extract_nhwc(params: Mapping[str, Any]) -> Tuple[int, int, int, int]:
    found_shape, shp = _lookup_first(params, ("nhwc", "in_shape", "shape"))
    if found_shape:
        if not isinstance(shp, (tuple, list)) or len(shp) != 4:
            raise ValueError(f"Expected 4D NHWC shape sequence, got {shp!r}")
        return (
            _require_pos_int(shp[0], "N"),
            _require_pos_int(shp[1], "H"),
            _require_pos_int(shp[2], "W"),
            _require_pos_int(shp[3], "C"),
        )
    n = _require_param_pos_int(params, ("N", "n", "batch"), "N", default=1)
    h = _require_param_pos_int(params, ("H", "h", "IH", "ih", "in_h", "IN_H"), "H")
    w = _require_param_pos_int(params, ("W", "w", "IW", "iw", "in_w", "IN_W"), "W")
    c = _require_param_pos_int(params, ("C", "c", "in_c", "IN_C", "c_in", "C_in", "ic", "IC"), "C")
    return (n, h, w, c)


# ── 3. Canonical Shape Key Generator (p1_kernels_lld.md §5.3 Table 5-1) ──


def canonical_shape_key(op_kind: str, params: Mapping[str, Any]) -> str:
    """Return the repository-wide canonical ASCII shape_key string (p1_kernels_lld.md §5.3 Table 5-1).

    Strictly rejects `bool` values and non-positive dimensions, expands asymmetric
    pads (`p{PT}x{PB}x{PL}x{PR}`) and strides (`s{SH}x{SW}`), omits `_dt=` only when
    all dtypes are default `INT8`, and enforces non-default `_dt=<short>` suffixes.
    """
    if not isinstance(params, Mapping):
        raise ValueError(f"params must be a Mapping, got {type(params).__name__}")
    op = canonical_op_kind(op_kind)

    if op == "gemm_int8":
        m = _require_param_pos_int(params, ("M", "m", "m_total"), "M")
        k = _require_param_pos_int(params, ("K", "k", "k_total"), "K")
        n = _require_param_pos_int(params, ("N", "n", "n_total"), "N")
        return f"{m}x{k}x{n}{_format_tri_dtype_suffix(params)}"

    if op == "conv2d_int8":
        n, h, w, c = _extract_nhwc(params)
        kh, kw = _parse_pair_pos(params, ("kernel_hw", "kernel", "k"), ("KH", "kh", "k_h"), ("KW", "kw", "k_w"), "kernel_hw")
        oc = _require_param_pos_int(params, ("OC", "oc", "out_c", "c_out"), "OC")
        sh, sw = _parse_pair_pos(params, ("strides", "stride", "s"), ("SH", "sh", "s_h"), ("SW", "sw", "s_w"), "strides", default=(1, 1))
        pt, pb, pl, pr = _parse_pads_4(params)
        dh, dw = _parse_pair_pos(params, ("dilations", "dilation", "d"), ("DH", "dh", "d_h"), ("DW", "dw", "d_w"), "dilations", default=(1, 1))
        return (
            f"{n}x{h}x{w}x{c}_k{kh}x{kw}_oc{oc}_{_format_strides(sh, sw)}_"
            f"{_format_pads(pt, pb, pl, pr)}{_format_dilations(dh, dw)}{_format_tri_dtype_suffix(params)}"
        )

    if op == "dwconv_int8":
        n, h, w, c = _extract_nhwc(params)
        found_grp, grp = _lookup_first(params, ("groups", "group"))
        if found_grp:
            grp_i = _require_pos_int(grp, "groups")
            if grp_i != c:
                raise ValueError(f"dwconv_int8 requires groups == C ({c}), got groups={grp_i}")
        found_oc, oc = _lookup_first(params, ("OC", "oc", "out_c", "c_out"))
        if found_oc:
            oc_i = _require_pos_int(oc, "OC")
            if oc_i != c:
                raise ValueError(f"dwconv_int8 requires OC == C ({c}), got OC={oc_i}")
        kh, kw = _parse_pair_pos(params, ("kernel_hw", "kernel", "k"), ("KH", "kh", "k_h"), ("KW", "kw", "k_w"), "kernel_hw")
        sh, sw = _parse_pair_pos(params, ("strides", "stride", "s"), ("SH", "sh", "s_h"), ("SW", "sw", "s_w"), "strides", default=(1, 1))
        pt, pb, pl, pr = _parse_pads_4(params)
        dh, dw = _parse_pair_pos(params, ("dilations", "dilation", "d"), ("DH", "dh", "d_h"), ("DW", "dw", "d_w"), "dilations", default=(1, 1))
        return (
            f"{n}x{h}x{w}x{c}_k{kh}x{kw}_{_format_strides(sh, sw)}_"
            f"{_format_pads(pt, pb, pl, pr)}{_format_dilations(dh, dw)}{_format_tri_dtype_suffix(params)}"
        )

    if op == "maxpool2d_int8":
        n, h, w, c = _extract_nhwc(params)
        kh, kw = _parse_pair_pos(params, ("kernel_hw", "kernel", "k"), ("KH", "kh", "k_h"), ("KW", "kw", "k_w"), "kernel_hw")
        sh, sw = _parse_pair_pos(params, ("strides", "stride", "s"), ("SH", "sh", "s_h"), ("SW", "sw", "s_w"), "strides", default=(1, 1))
        pt, pb, pl, pr = _parse_pads_4(params)
        return (
            f"{n}x{h}x{w}x{c}_k{kh}x{kw}_{_format_strides(sh, sw)}_"
            f"{_format_pads(pt, pb, pl, pr)}{_format_single_dtype_suffix(params)}"
        )

    if op == "resize_int8":
        n, ih, iw, c = _extract_nhwc(params)
        oh = _require_param_pos_int(params, ("OH", "oh", "out_h"), "OH")
        ow = _require_param_pos_int(params, ("OW", "ow", "out_w"), "OW")
        mode_raw = params.get("mode", "nearest")
        if not isinstance(mode_raw, str):
            raise ValueError(f"resize_int8 mode must be str, got {mode_raw!r}")
        mode = mode_raw.strip().lower()
        if mode == "bilinear":
            mode = "linear"
        if mode not in ("nearest", "linear"):
            raise ValueError(f"resize_int8 mode must be 'nearest' or 'linear', got {mode_raw!r}")

        coord_raw = params.get("coord_mode", "asymmetric")
        if not isinstance(coord_raw, str):
            raise ValueError(f"resize_int8 coord_mode must be str, got {coord_raw!r}")
        coord_mode = coord_raw.strip().lower()
        if coord_mode not in ("asymmetric", "half_pixel"):
            raise ValueError(
                f"resize_int8 coord_mode must be 'asymmetric' or 'half_pixel', got {coord_raw!r}"
            )

        ac_raw = params.get("align_corners", 0)
        if isinstance(ac_raw, bool):
            align_corners = 1 if ac_raw else 0
        elif isinstance(ac_raw, int) and ac_raw in (0, 1):
            align_corners = ac_raw
        else:
            raise ValueError(f"resize_int8 align_corners must be 0, 1, or bool, got {ac_raw!r}")

        if align_corners == 1 and coord_mode == "half_pixel":
            raise ValueError("resize_int8 forbids align_corners=1 combined with coord_mode='half_pixel'")

        ac_suffix = "_ac1" if align_corners == 1 else ""
        return (
            f"{n}x{ih}x{iw}x{c}_to_{oh}x{ow}_{mode}_{coord_mode}"
            f"{ac_suffix}{_format_single_dtype_suffix(params)}"
        )

    if op == "silu_lut_int8":
        func_raw = params.get("func_id", "silu")
        if not isinstance(func_raw, str) or not func_raw.strip():
            raise ValueError(f"silu_lut_int8 func_id must be a non-empty str, got {func_raw!r}")
        func_id = func_raw.strip().lower()
        if not _FUNC_ID_RE.match(func_id):
            raise ValueError(f"silu_lut_int8 func_id must be ASCII [a-z0-9_]+, got {func_raw!r}")

        found_shape, shp = _lookup_first(params, ("nhwc", "in_shape", "shape"))
        if found_shape:
            if not isinstance(shp, (tuple, list)) or len(shp) not in (2, 4):
                raise ValueError(f"silu_lut_int8 shape must be 2D or 4D sequence, got {shp!r}")
            dims = [_require_pos_int(v, f"shape[{i}]") for i, v in enumerate(shp)]
            dim_prefix = "x".join(str(d) for d in dims)
        elif any(k in params and params[k] is not None for k in ("H", "h", "in_h", "W", "w", "in_w")):
            n, h, w, c = _extract_nhwc(params)
            dim_prefix = f"{n}x{h}x{w}x{c}"
        else:
            m = _require_param_pos_int(params, ("M", "m", "m_total"), "M")
            c = _require_param_pos_int(params, ("C", "c", "N", "n", "n_total"), "C")
            dim_prefix = f"{m}x{c}"
        return f"{dim_prefix}_{func_id}{_format_single_dtype_suffix(params)}"

    if op == "concat_int8":
        n = _require_param_pos_int(params, ("N", "n", "batch"), "N", default=1)
        h = _require_param_pos_int(params, ("H", "h", "in_h"), "H")
        w = _require_param_pos_int(params, ("W", "w", "in_w"), "W")
        found_c, ch_seq = _lookup_first(params, ("channels", "c_list", "in_channels", "channel_list"))
        if not found_c or not isinstance(ch_seq, (tuple, list)) or len(ch_seq) < 2:
            raise ValueError(
                f"concat_int8 requires 'channels' as a sequence of >= 2 positive ints, got {ch_seq!r}"
            )
        ch_vals = [_require_pos_int(ch, f"channels[{i}]") for i, ch in enumerate(ch_seq)]
        found_ax, ax_raw = _lookup_first(params, ("axis", "ax"), default=3)
        axis = _require_nonneg_int(ax_raw if found_ax else 3, "axis")
        if axis >= 4:
            raise ValueError(f"concat_int8 axis must be in [0, 4) for 4D NHWC, got {axis}")
        ch_str = "+".join(str(v) for v in ch_vals)
        return f"{n}x{h}x{w}_c{ch_str}_ax{axis}{_format_single_dtype_suffix(params)}"

    if op in ("bias_add_int8", "relu_int8", "residual_add_int8"):
        found_shape, shp = _lookup_first(params, ("nhwc", "in_shape", "shape"))
        if found_shape:
            if not isinstance(shp, (tuple, list)) or len(shp) not in (2, 4):
                raise ValueError(f"{op} shape must be 2D or 4D sequence, got {shp!r}")
            dims = [_require_pos_int(v, f"shape[{i}]") for i, v in enumerate(shp)]
            dim_prefix = "x".join(str(d) for d in dims)
        elif any(k in params and params[k] is not None for k in ("H", "h", "in_h", "W", "w", "in_w")):
            n, h, w, c = _extract_nhwc(params)
            dim_prefix = f"{n}x{h}x{w}x{c}"
        else:
            m = _require_param_pos_int(params, ("M", "m", "m_total"), "M")
            n = _require_param_pos_int(params, ("N", "n", "n_total", "C", "c"), "N")
            dim_prefix = f"{m}x{n}"
        return f"{dim_prefix}{_format_single_dtype_suffix(params)}"

    raise ValueError(f"Unsupported op_kind for canonical_shape_key: {op_kind!r}")


# ── 4. Canonical JSONC SHA-256 Fingerprinting (Comment-Insensitive SSOT) ──


def strip_jsonc_comments(text: str) -> str:
    """Strip // line comments and /* ... */ block comments while preserving string literals."""
    return _JSONC_TOKEN_RE.sub(lambda m: m.group(1) if m.group(1) is not None else "", text)


def load_canonical_jsonc(path: Union[str, os.PathLike[str]]) -> Any:
    """Read and parse a JSONC file after stripping comments."""
    raw = Path(path).read_text(encoding="utf-8")
    return json.loads(strip_jsonc_comments(raw))


def compute_canonical_jsonc_sha256(path: Union[str, os.PathLike[str]]) -> str:
    """Compute canonical 64-char lowercase hex SHA-256 of a JSONC config file.

    Strips `//` and `/* ... */` comments, parses JSON, and hashes
    `json.dumps(obj, sort_keys=True, separators=(",", ":"))` UTF-8 bytes so
    comment-only or whitespace-only edits never invalidate cached performance entries.
    """
    obj = load_canonical_jsonc(path)
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


__all__ = [
    "CANONICAL_OP_KINDS",
    "canonical_op_kind",
    "canonical_shape_key",
    "strip_jsonc_comments",
    "load_canonical_jsonc",
    "compute_canonical_jsonc_sha256",
]
