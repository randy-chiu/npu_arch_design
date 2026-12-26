# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §1.2, §6.1, §6.2.2, §6.2.3, §6.2.4, §6.2.5, §6.2.6, §6.3, §6.4, §8.3, 附录 A.3
# Contracts: sw/compiler/ir/graph_ir.py, arch/configs/npu_isa_v1.jsonc
"""3.2a Static INT8/UINT8/FP16 PTQ/QAT Quantizer & 256-entry LUT ConstBlob Deduplicator."""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import numpy as _np
except ImportError:  # pragma: no cover - pure-Python fallback
    _np = None

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import GraphIR, OpNode, QuantParam, Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import ENUMS, DType
from sw.compiler.isa_spec import CompilerError

from .graph_interpreter import _eval_graph_fp64_np, eval_graph_fp64, eval_unary_lut_fp64

_MSE_GRID_STEPS = 50
_MSE_MAX_EVAL_SAMPLES = 32768


@dataclass(frozen=True)
class QuantConfig:
    weight_granularity: str = "per_channel"  # "per_channel" | "per_tensor"
    act_symmetric: bool = True
    round_mode: str = "RNE"  # "RNE" | "RTZ"
    calib_percentile: float = 0.9999
    calib_method: str = "mse"  # "mse" | "percentile" | "minmax"
    act_dtype: str = "INT8"  # "INT8" | "UINT8"
    fp16_output_nodes: Tuple[str, ...] = ()  # Node names or output tensor names for PPU_STORE FP16 (0x8)


def _round_rne(x: float) -> int:
    # Python's built-in round() is IEEE-754 round-half-to-even (RNE)
    return int(round(x))


def _clamp_int(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def _f64_bits(val: float) -> int:
    """Canonical IEEE-754 float64 bit pattern (normalizes -0.0 -> +0.0)."""
    v = 0.0 if val == 0.0 else float(val)
    return int(struct.unpack("<Q", struct.pack("<d", v))[0])


def _fp64_to_fp16_u16_rne(val: float, context: str = "") -> int:
    """Convert finite FP64 scalar to IEEE-754 binary16 (FP16) uint16 bits with overflow/underflow guard (§6.2.3)."""
    v = float(val)
    if not math.isfinite(v) or abs(v) > 65504.0:
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"FP16 overflow {context}: val={v}")
    bits = int(struct.unpack("<H", struct.pack("<e", v))[0])
    if v != 0.0 and (bits & 0x7FFF) == 0:
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"FP16 underflow to zero {context}: val={v}")
    return bits


def generate_lut_256(
    func_id: str,
    dtype: str,
    s_in: float,
    z_in: int,
    s_out: float,
    z_out: int,
    *,
    out_dtype: Optional[str] = None,
) -> bytes:
    """Closed-form FP64 + RNE 256-entry INT8/UINT8 LUT generator (0-ULP, zero-adder raw-byte indexing, §6.2.6)."""
    eff_out_dt = dtype if out_dtype is None else out_dtype
    if dtype not in ("INT8", "UINT8") or eff_out_dt not in ("INT8", "UINT8"):
        raise CompilerError(
            "E_MID_QUANT_OVERFLOW", "midend", f"LUT dtype must be INT8 or UINT8, got ({dtype!r}, {eff_out_dt!r})"
        )
    if not (math.isfinite(s_in) and s_in > 0.0 and math.isfinite(s_out) and s_out > 0.0):
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"LUT requires finite positive scales: ({s_in}, {s_out})")
    q_min_in, q_max_in = (-128, 127) if dtype == "INT8" else (0, 255)
    q_min_out, q_max_out = (-128, 127) if eff_out_dt == "INT8" else (0, 255)
    if not (q_min_in <= int(z_in) <= q_max_in) or not (q_min_out <= int(z_out) <= q_max_out):
        raise CompilerError(
            "E_MID_QUANT_OVERFLOW",
            "midend",
            f"LUT zero_point ({z_in}, {z_out}) out of ({dtype}[{q_min_in},{q_max_in}], {eff_out_dt}[{q_min_out},{q_max_out}])",
        )
    lut = bytearray(256)
    s_in_f = float(s_in)
    s_out_f = float(s_out)
    z_in_i = int(z_in)
    z_out_i = int(z_out)
    for idx in range(256):
        q_in = idx if (dtype == "UINT8" or idx <= 127) else (idx - 256)
        x = s_in_f * (q_in - z_in_i)
        y = eval_unary_lut_fp64(func_id, x)
        u = y / s_out_f + z_out_i
        q_out = _clamp_int(_round_rne(u), q_min_out, q_max_out)
        lut[idx] = q_out & 0xFF
    return bytes(lut)


class LutDedupPool:
    """Two-level ConstBlob LUT deduplicator: Level-1 canonical param key + Level-2 SHA-256(256 B) content hash (§6.2.6)."""

    def __init__(self) -> None:
        self._param_to_id: Dict[Tuple[str, str, int, int, int, int], str] = {}
        self._sha_to_id: Dict[str, str] = {}
        self._id_to_bytes: Dict[str, bytes] = {}
        self.total_requests: int = 0

    def get_or_create(
        self,
        func_id: str,
        dtype: str,
        s_in: float,
        z_in: int,
        s_out: float,
        z_out: int,
        *,
        out_dtype: Optional[str] = None,
    ) -> Tuple[str, bytes]:
        self.total_requests += 1
        fid = func_id.lower()
        eff_out_dt = dtype if out_dtype is None else out_dtype
        dt_key = dtype if dtype == eff_out_dt else f"{dtype}->{eff_out_dt}"
        param_key = (fid, dt_key, _f64_bits(s_in), int(z_in), _f64_bits(s_out), int(z_out))
        cached_id = self._param_to_id.get(param_key)
        if cached_id is not None:
            return cached_id, self._id_to_bytes[cached_id]

        lut_bytes = generate_lut_256(fid, dtype, s_in, z_in, s_out, z_out, out_dtype=eff_out_dt)
        sha_hex = hashlib.sha256(lut_bytes).hexdigest()
        existing_id = self._sha_to_id.get(sha_hex)
        if existing_id is not None:
            self._param_to_id[param_key] = existing_id
            return existing_id, self._id_to_bytes[existing_id]

        const_id = f"lut_{sha_hex[:16]}"
        self._sha_to_id[sha_hex] = const_id
        self._id_to_bytes[const_id] = lut_bytes
        self._param_to_id[param_key] = const_id
        return const_id, lut_bytes

    @property
    def unique_count(self) -> int:
        return len(self._id_to_bytes)

    def items(self) -> List[Tuple[str, bytes]]:
        return sorted(self._id_to_bytes.items())


def _quantile_sorted(sv: Sequence[float], q: float) -> float:
    n = len(sv)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sv[0])
    pos = max(0.0, min(float(n - 1), q * (n - 1)))
    lo_idx = int(math.floor(pos))
    hi_idx = min(n - 1, lo_idx + 1)
    frac = pos - lo_idx
    return float(sv[lo_idx]) * (1.0 - frac) + float(sv[hi_idx]) * frac


def _scale_zp_from_range(lo: float, hi: float, force_sym: bool, dtype: str = "INT8") -> Tuple[float, int]:
    q_min, q_max = (-128, 127) if dtype == "INT8" else (0, 255)
    if dtype == "UINT8":
        if force_sym:
            # Residual lock z_C == 0 for non-negative UINT8 range
            hi_q = max(hi, 1e-8)
            return hi_q / 255.0, 0
        lo_q = min(lo, 0.0)
        hi_q = max(hi, 0.0)
        span = max(hi_q - lo_q, 1e-8)
        s = span / 255.0
        z = _clamp_int(_round_rne(-lo_q / s) + q_min, q_min, q_max)
        return s, z

    if force_sym:
        amax = max(abs(lo), abs(hi), 1e-8)
        return amax / 127.0, 0
    # Affine INT8 requires 0.0 in [lo_q, hi_q] so zero_point fits in [-128, 127] without zero-point drift
    lo_q = min(lo, 0.0)
    hi_q = max(hi, 0.0)
    span = max(hi_q - lo_q, 1e-8)
    s = span / 255.0
    z = _clamp_int(_round_rne(-lo_q / s) + q_min, q_min, q_max)
    return s, z


def _quantile_sorted_np(sv: Any, q: float) -> float:
    n = int(sv.size)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sv[0])
    pos = max(0.0, min(float(n - 1), q * (n - 1)))
    lo_idx = int(math.floor(pos))
    hi_idx = min(n - 1, lo_idx + 1)
    frac = pos - lo_idx
    return float(sv[lo_idx]) * (1.0 - frac) + float(sv[hi_idx]) * frac


def _calibrate_percentile(vals: Any, percentile: float, force_sym: bool, dtype: str = "INT8") -> Tuple[float, int]:
    if _np is not None and isinstance(vals, _np.ndarray):
        if vals.size == 0:
            return _scale_zp_from_range(0.0, 0.0, force_sym, dtype=dtype)
        if percentile >= 1.0 or vals.size == 1:
            return _scale_zp_from_range(float(vals.min()), float(vals.max()), force_sym, dtype=dtype)
        sv = _np.sort(vals)
        q_lo = _quantile_sorted_np(sv, 1.0 - percentile)
        q_hi = _quantile_sorted_np(sv, percentile)
        return _scale_zp_from_range(min(q_lo, 0.0), max(q_hi, 0.0), force_sym, dtype=dtype)

    if not vals:
        return _scale_zp_from_range(0.0, 0.0, force_sym, dtype=dtype)
    if percentile >= 1.0 or len(vals) == 1:
        return _scale_zp_from_range(min(vals), max(vals), force_sym, dtype=dtype)
    sv = sorted(vals)
    q_lo = 1.0 - percentile
    q_hi = percentile
    # Include 0.0 in clipped interval to prevent zero-point drift
    lo = min(_quantile_sorted(sv, q_lo), 0.0)
    hi = max(_quantile_sorted(sv, q_hi), 0.0)
    return _scale_zp_from_range(lo, hi, force_sym, dtype=dtype)


def _calibrate_mse(
    vals: Any,
    force_sym: bool,
    steps: int = _MSE_GRID_STEPS,
    dtype: str = "INT8",
) -> Tuple[float, int]:
    """Deterministic grid search over [0.75..1.00] minimizing sum((x - dequant(quant(x)))^2),
    with high-quantile winsorization pre-guard against isolated extreme outlier spikes."""
    if _np is not None and isinstance(vals, _np.ndarray):
        if vals.size == 0:
            return _scale_zp_from_range(0.0, 0.0, force_sym, dtype=dtype)
        abs_v = _np.abs(vals)
        nz = _np.sort(abs_v[abs_v > 1e-12])
        work = vals
        if nz.size >= 16:
            p90 = _quantile_sorted_np(nz, 0.90)
            if p90 > 1e-12 and float(nz[-1]) > 6.0 * p90:
                fence = 6.0 * p90
                filtered = vals[abs_v <= fence]
                if filtered.size > 0:
                    work = filtered
        base_lo = float(work.min())
        base_hi = float(work.max())
        if max(abs(base_lo), abs(base_hi)) <= 1e-12:
            return _scale_zp_from_range(base_lo, base_hi, force_sym, dtype=dtype)
        if work.size > _MSE_MAX_EVAL_SAMPLES:
            sw = _np.sort(work)
            m = sw.size
            idx = (_np.arange(_MSE_MAX_EVAL_SAMPLES, dtype=_np.int64) * (m - 1)) // (_MSE_MAX_EVAL_SAMPLES - 1)
            eval_arr = sw[idx]
        else:
            eval_arr = work
        q_min, q_max = (-128, 127) if dtype == "INT8" else (0, 255)
        best_err = float("inf")
        best_sz = _scale_zp_from_range(base_lo, base_hi, force_sym, dtype=dtype)
        for step in range(steps, -1, -1):
            ratio = 0.75 + 0.25 * (step / steps)
            s, z = _scale_zp_from_range(base_lo * ratio, base_hi * ratio, force_sym, dtype=dtype)
            q = _np.clip(_np.rint(eval_arr * (1.0 / s)) + z, q_min, q_max)
            d = eval_arr - (q - z) * s
            err = float(_np.dot(d, d))
            if err < best_err - 1e-18:
                best_err = err
                best_sz = (s, z)
        return best_sz

    if not vals:
        return _scale_zp_from_range(0.0, 0.0, force_sym, dtype=dtype)
    nz = sorted(abs(v) for v in vals if abs(v) > 1e-12)
    work: Sequence[float] = vals
    if len(nz) >= 16:
        p90 = _quantile_sorted(nz, 0.90)
        if p90 > 1e-12 and nz[-1] > 6.0 * p90:
            fence = 6.0 * p90
            filtered = [v for v in vals if abs(v) <= fence]
            if filtered:
                work = filtered

    base_lo = min(work)
    base_hi = max(work)
    if max(abs(base_lo), abs(base_hi)) <= 1e-12:
        return _scale_zp_from_range(base_lo, base_hi, force_sym, dtype=dtype)

    if len(work) > _MSE_MAX_EVAL_SAMPLES:
        sw = sorted(work)
        m = len(sw)
        eval_vals: Sequence[float] = [
            sw[int(i * (m - 1) / (_MSE_MAX_EVAL_SAMPLES - 1))] for i in range(_MSE_MAX_EVAL_SAMPLES)
        ]
    else:
        eval_vals = work

    q_min, q_max = (-128, 127) if dtype == "INT8" else (0, 255)
    best_err = float("inf")
    best_sz = _scale_zp_from_range(base_lo, base_hi, force_sym, dtype=dtype)
    # Deterministic sweep from 1.00 down to 0.75 so exact zero-error ties keep unclipped 1.00
    for step in range(steps, -1, -1):
        ratio = 0.75 + 0.25 * (step / steps)
        s, z = _scale_zp_from_range(base_lo * ratio, base_hi * ratio, force_sym, dtype=dtype)
        inv_s = 1.0 / s
        err = 0.0
        for x in eval_vals:
            q = _clamp_int(_round_rne(x * inv_s) + z, q_min, q_max)
            d = x - (q - z) * s
            err += d * d
        if err < best_err - 1e-18:
            best_err = err
            best_sz = (s, z)
    return best_sz


def derive_fixed_point_scale(real_multiplier: float, max_shift: int = 47) -> Tuple[int, int]:
    """Find (scale_u16, shift_u8) with scale_u16 in [0..65535], shift_u8 in [0..max_shift]
    minimizing relative error to `real_multiplier`."""
    if not math.isfinite(real_multiplier) or real_multiplier < 0.0:
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"Invalid real_multiplier={real_multiplier}")
    if real_multiplier == 0.0:
        return 0, 0
    if real_multiplier > 65535.0:
        raise CompilerError(
            "E_MID_QUANT_OVERFLOW", "midend", f"real_multiplier={real_multiplier} exceeds uint16 max 65535"
        )
    # Pick largest shift s in [0..max_shift] such that round(real_multiplier * 2^s) <= 65535
    best_s = 0
    best_m = _clamp_int(_round_rne(real_multiplier), 1, 65535)
    for s in range(max_shift + 1):
        m = _round_rne(real_multiplier * (1 << s))
        if m <= 65535:
            best_s = s
            best_m = m
        else:
            break
    return best_m, best_s


def quantize_graph(
    graph: GraphIR,
    data: TensorDataStore,
    calib_inputs: List[Dict[str, List[float]]],
    cfg: QuantConfig = QuantConfig(),
) -> Tuple[GraphIR, TensorDataStore]:
    """Calibrate activations in FP64 (or preserve QAT QDQ scales) and quantize NPU subgraphs to bit-exact INT8/UINT8/FP16."""
    if cfg.weight_granularity not in ("per_tensor", "per_channel"):
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"Invalid weight_granularity={cfg.weight_granularity!r}")
    if cfg.calib_method not in ("mse", "percentile", "minmax"):
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"Invalid calib_method={cfg.calib_method!r}")
    if not math.isfinite(cfg.calib_percentile) or not (0.5 < cfg.calib_percentile <= 1.0):
        raise CompilerError(
            "E_MID_QUANT_OVERFLOW",
            "midend",
            f"Invalid calib_percentile={cfg.calib_percentile!r}; expected in (0.5, 1.0]",
        )
    if cfg.round_mode not in ("RNE", "RTZ"):
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"Invalid round_mode={cfg.round_mode!r}")
    if cfg.act_dtype not in ("INT8", "UINT8"):
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"Invalid act_dtype={cfg.act_dtype!r}")

    fp16_targets = set(cfg.fp16_output_nodes)
    fp16_out_tensors: Set[str] = set()
    npu_live_acts: Set[str] = set()
    for sg in graph.subgraphs:
        if sg.target != "NPU":
            continue
        for t in sg.inputs + sg.outputs:
            if t in graph.tensors and not graph.tensors[t].is_const:
                npu_live_acts.add(t)
        for node in sg.nodes:
            if node.op_type in ("Linear", "Conv2D") and (
                node.attrs.get("out_dtype") == "FP16"
                or node.name in fp16_targets
                or (node.outputs and node.outputs[0] in fp16_targets)
            ):
                fp16_out_tensors.add(node.outputs[0])
            for t in tuple(node.inputs) + tuple(node.outputs):
                if t in graph.tensors and not graph.tensors[t].is_const:
                    npu_live_acts.add(t)

    calib_required_acts = npu_live_acts - fp16_out_tensors
    all_acts_qdq = bool(calib_required_acts) and all(graph.tensors[t].quant is not None for t in calib_required_acts)
    if not calib_inputs and not all_acts_qdq:
        raise CompilerError("E_MID_CALIB_EMPTY", "midend", "Calibration input list is empty")

    # 1. Run FP64 calibration forward passes on NPU subgraphs
    t_min: Dict[str, float] = {}
    t_max: Dict[str, float] = {}
    t_samples: Dict[str, List[float]] = {}
    t_samples_np: Dict[str, List[Any]] = {}
    need_samples = cfg.calib_method in ("mse", "percentile")
    for sample in calib_inputs:
        for sg in graph.subgraphs:
            if sg.target != "NPU":
                continue
            for inp in sg.inputs:
                td = graph.tensors[inp]
                if not td.is_const and inp not in t_min and inp in sample:
                    expected = math.prod(td.shape)
                    if len(sample[inp]) != expected:
                        raise CompilerError(
                            "E_MID_CALIB_EMPTY",
                            "midend",
                            f"Calibration tensor {inp!r} len={len(sample[inp])} != expected {expected}",
                        )
        if _np is not None:
            arr_env = _eval_graph_fp64_np(graph, data, sample, skip_cpu_subgraphs=True)
            for name, arr in arr_env.items():
                if name not in graph.tensors or graph.tensors[name].is_const:
                    continue
                if arr.size == 0:
                    continue
                lo = float(arr.min())
                hi = float(arr.max())
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"Non-finite calibration value on {name!r}")
                t_min[name] = lo if name not in t_min else min(t_min[name], lo)
                t_max[name] = hi if name not in t_max else max(t_max[name], hi)
                if need_samples:
                    t_samples_np.setdefault(name, []).append(arr)
        else:
            env = eval_graph_fp64(graph, data, sample, skip_cpu_subgraphs=True)
            for name, vals in env.items():
                if name not in graph.tensors or graph.tensors[name].is_const:
                    continue
                lo = min(vals)
                hi = max(vals)
                if not (math.isfinite(lo) and math.isfinite(hi)):
                    raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"Non-finite calibration value on {name!r}")
                t_min[name] = lo if name not in t_min else min(t_min[name], lo)
                t_max[name] = hi if name not in t_max else max(t_max[name], hi)
                if need_samples:
                    t_samples.setdefault(name, []).extend(vals)

    # 2. Identify Residual & Scale-Preserving Equivalence Classes via Union-Find (force residual z_C = 0!)
    act_names = [k for k, td in graph.tensors.items() if not td.is_const]
    parent: Dict[str, str] = {k: k for k in act_names}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        if a not in parent or b not in parent:
            return
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    residual_members: Set[str] = set()
    concat_nodes: List[OpNode] = []
    for sg in graph.subgraphs:
        if sg.target != "NPU":
            continue
        for node in sg.nodes:
            if node.op_type == "ResidualAdd":
                a, r, o = node.inputs[0], node.inputs[1], node.outputs[0]
                _union(a, r)
                _union(a, o)
                residual_members.update((a, r, o))
            elif node.op_type in ("Linear", "Conv2D") and node.attrs.get("res_add_en", False):
                out_t = node.outputs[0]
                if out_t not in fp16_out_tensors:
                    res_idx = 3 if node.attrs.get("bias_en", False) else 2
                    res_t = node.inputs[res_idx]
                    _union(res_t, out_t)
                    residual_members.update((res_t, out_t))
            elif node.op_type in ("Relu", "BiasAdd", "MaxPool2d", "Flatten"):
                _union(node.inputs[0], node.outputs[0])
            elif node.op_type == "Resize" and str(node.attrs.get("mode", "nearest")).lower() == "nearest":
                _union(node.inputs[0], node.outputs[0])
            elif node.op_type == "Split":
                for o_t in node.outputs:
                    _union(node.inputs[0], o_t)
            elif node.op_type == "Concat":
                concat_nodes.append(node)

    # SPPF / same-class Concat: if all Concat inputs already share one equivalence class, union output for 0-requant
    for cnode in concat_nodes:
        in_roots = {_find(inp) for inp in cnode.inputs if inp in parent}
        if len(in_roots) == 1:
            _union(cnode.inputs[0], cnode.outputs[0])

    res_roots = {_find(t) for t in residual_members}
    classes: Dict[str, List[str]] = {}
    for k in act_names:
        classes.setdefault(_find(k), []).append(k)

    # 3. Derive activation (dtype, scale, zp) per equivalence class (preserving QAT QDQ locked params if present)
    act_scale: Dict[str, float] = {}
    act_zp: Dict[str, int] = {}
    act_dtype_map: Dict[str, str] = {}
    for root, members in classes.items():
        locked_qps: List[Tuple[QuantParam, str]] = [
            (graph.tensors[m].quant, graph.tensors[m].dtype)  # type: ignore[misc]
            for m in members
            if graph.tensors[m].quant is not None
        ]
        if locked_qps:
            q_dt = "UINT8" if any(dt == "UINT8" for _, dt in locked_qps) else "INT8"
            if root in res_roots:
                q_dt = "INT8"
                if all(int(qp.zero_point[0]) == 0 for qp, _ in locked_qps):
                    s = max(max(float(qp.scale[0]) for qp, _ in locked_qps), 1e-8)
                else:
                    amax = max(
                        max(
                            abs((-128 - int(qp.zero_point[0])) * float(qp.scale[0])),
                            abs((127 - int(qp.zero_point[0])) * float(qp.scale[0])),
                        )
                        for qp, _ in locked_qps
                    )
                    s = max(amax, 1e-8) / 127.0
                z = 0
            else:
                qp0, _ = locked_qps[0]
                q_lo, q_hi = (0, 255) if q_dt == "UINT8" else (-128, 127)
                s = max(float(qp0.scale[0]), 1e-8)
                z = _clamp_int(int(qp0.zero_point[0]), q_lo, q_hi)
        else:
            lo_all = min(t_min.get(m, 0.0) for m in members)
            hi_all = max(t_max.get(m, 0.0) for m in members)
            # UINT8 residual class can only lock z_C=0 when all values are non-negative; fall back to INT8 if negative
            if cfg.act_dtype == "UINT8" and (root not in res_roots or lo_all >= 0.0):
                q_dt = "UINT8"
            else:
                q_dt = "INT8"
            force_sym = (cfg.act_symmetric and q_dt == "INT8") or (root in res_roots)
            if cfg.calib_method == "minmax":
                s, z = _scale_zp_from_range(lo_all, hi_all, force_sym, dtype=q_dt)
            elif cfg.calib_method == "percentile":
                if _np is not None:
                    chunks = [c for m in members for c in t_samples_np.get(m, ())]
                    pooled_np = (
                        chunks[0]
                        if len(chunks) == 1
                        else (_np.concatenate(chunks) if chunks else _np.empty(0, dtype=_np.float64))
                    )
                    s, z = _calibrate_percentile(pooled_np, cfg.calib_percentile, force_sym, dtype=q_dt)
                else:
                    pooled_p: List[float] = []
                    for m in members:
                        pooled_p.extend(t_samples.get(m, ()))
                    s, z = _calibrate_percentile(pooled_p, cfg.calib_percentile, force_sym, dtype=q_dt)
            else:
                if _np is not None:
                    chunks = [c for m in members for c in t_samples_np.get(m, ())]
                    pooled_np = (
                        chunks[0]
                        if len(chunks) == 1
                        else (_np.concatenate(chunks) if chunks else _np.empty(0, dtype=_np.float64))
                    )
                    s, z = _calibrate_mse(pooled_np, force_sym, dtype=q_dt)
                else:
                    pooled_m: List[float] = []
                    for m in members:
                        pooled_m.extend(t_samples.get(m, ()))
                    s, z = _calibrate_mse(pooled_m, force_sym, dtype=q_dt)
        for m in members:
            act_scale[m] = s
            act_zp[m] = z
            act_dtype_map[m] = q_dt

    # 4. Build quantized TensorDesc map & quantized TensorDataStore
    q_tensors: Dict[str, TensorDesc] = {}
    q_data = TensorDataStore(
        float_tensors=dict(data.float_tensors),
        int_tensors=dict(data.int_tensors),
        raw_bytes=dict(data.raw_bytes),
    )

    for name, td in graph.tensors.items():
        if not td.is_const:
            if name in fp16_out_tensors:
                q_tensors[name] = TensorDesc(
                    name=name, shape=td.shape, dtype="FP16", layout=td.layout, is_const=False, quant=None
                )
            elif name in npu_live_acts:
                q_tensors[name] = TensorDesc(
                    name=name,
                    shape=td.shape,
                    dtype=act_dtype_map[name],
                    layout=td.layout,
                    is_const=False,
                    quant=QuantParam(
                        granularity="per_tensor",
                        scale=(act_scale[name],),
                        zero_point=(act_zp[name],),
                    ),
                )
            else:
                q_tensors[name] = td
        else:
            q_tensors[name] = td

    def _tensor_zp(t_name: str) -> int:
        td_q = q_tensors.get(t_name)
        if td_q is not None and td_q.quant is not None and td_q.quant.zero_point:
            return int(td_q.quant.zero_point[0])
        return 0

    def _quantize_sym_weights_2d(
        w_name: str,
        k_eff: int,
        n_dim: int,
        w_shape: Tuple[int, ...],
        w_layout: str,
    ) -> Tuple[List[float], List[int], str]:
        """Quantize [K_eff, N] flattened symmetric INT8 weights (shared by Linear, Conv2D & DWConv)."""
        w_td = graph.tensors[w_name]
        w_qp: Optional[QuantParam] = w_td.quant
        if w_qp is not None and w_qp.granularity in ("per_tensor", "per_channel"):
            if any(int(zv) != 0 for zv in w_qp.zero_point):
                raise CompilerError(
                    "E_MID_QUANT_OVERFLOW", "midend", f"QDQ weight {w_name!r} must have symmetric zero_point=0"
                )
            eff_w_gran = w_qp.granularity
            if eff_w_gran == "per_tensor":
                sw0 = max(float(w_qp.scale[0]), 1e-8)
                s_w_list = [sw0] * n_dim
                w_quant_param = QuantParam("per_tensor", (sw0,), (0,))
            else:
                if len(w_qp.scale) != n_dim:
                    raise CompilerError(
                        "E_FE_DYNAMIC_SHAPE", "midend", f"QDQ weight {w_name!r} scale len {len(w_qp.scale)} != N={n_dim}"
                    )
                s_w_list = [max(float(sv), 1e-8) for sv in w_qp.scale]
                w_quant_param = QuantParam("per_channel", tuple(s_w_list), tuple([0] * n_dim))
            if w_name in data.int_tensors and len(data.int_tensors[w_name]) == k_eff * n_dim:
                w_q = [_clamp_int(int(v), -128, 127) for v in data.int_tensors[w_name]]
            else:
                w_f = data.float_tensors[w_name]
                w_q = [
                    _clamp_int(_round_rne(w_f[ki * n_dim + ni] / s_w_list[ni]), -127, 127)
                    for ki in range(k_eff)
                    for ni in range(n_dim)
                ]
            w_col_sum = [0] * n_dim
            for ki in range(k_eff):
                row_off = ki * n_dim
                for ni in range(n_dim):
                    w_col_sum[ni] += w_q[row_off + ni]
        else:
            eff_w_gran = cfg.weight_granularity
            w_f = data.float_tensors[w_name]
            if _np is not None:
                w_mat = _np.asarray(w_f, dtype=_np.float64).reshape(k_eff, n_dim)
                if eff_w_gran == "per_tensor":
                    w_max = float(_np.max(_np.abs(w_mat))) if w_mat.size else 1e-8
                    sw0 = max(w_max, 1e-8) / 127.0
                    s_w_list = [sw0] * n_dim
                    w_quant_param = QuantParam("per_tensor", (sw0,), (0,))
                    w_q_mat = _np.clip(_np.rint(w_mat / sw0), -127, 127).astype(_np.int64)
                else:
                    cmax = _np.max(_np.abs(w_mat), axis=0) if k_eff > 0 else _np.full(n_dim, 1e-8, dtype=_np.float64)
                    sw_arr = _np.maximum(cmax, 1e-8) / 127.0
                    s_w_list = sw_arr.tolist()
                    w_quant_param = QuantParam("per_channel", tuple(s_w_list), tuple([0] * n_dim))
                    w_q_mat = _np.clip(_np.rint(w_mat / sw_arr.reshape(1, n_dim)), -127, 127).astype(_np.int64)
                w_col_sum = w_q_mat.sum(axis=0).tolist()
                w_q = w_q_mat.ravel().tolist()
            else:
                w_q = [0] * (k_eff * n_dim)
                if eff_w_gran == "per_tensor":
                    w_max = max((abs(v) for v in w_f), default=1e-8)
                    s_w_list = [max(w_max, 1e-8) / 127.0] * n_dim
                    w_quant_param = QuantParam("per_tensor", (s_w_list[0],), (0,))
                else:
                    s_w_list = []
                    for ni in range(n_dim):
                        cmax = max((abs(w_f[ki * n_dim + ni]) for ki in range(k_eff)), default=1e-8)
                        s_w_list.append(max(cmax, 1e-8) / 127.0)
                    w_quant_param = QuantParam("per_channel", tuple(s_w_list), tuple([0] * n_dim))

                w_col_sum = [0] * n_dim
                for ki in range(k_eff):
                    row_off = ki * n_dim
                    for ni in range(n_dim):
                        qval = _clamp_int(_round_rne(w_f[row_off + ni] / s_w_list[ni]), -127, 127)
                        w_q[row_off + ni] = qval
                        w_col_sum[ni] += qval

        q_data.int_tensors[w_name] = w_q
        q_tensors[w_name] = TensorDesc(
            name=w_name, shape=w_shape, dtype="INT8", layout=w_layout, is_const=True, quant=w_quant_param
        )
        return s_w_list, w_col_sum, eff_w_gran

    round_id = ENUMS["round_mode"][cfg.round_mode]
    lut_pool = LutDedupPool()
    q_subgraphs: List[Subgraph] = []

    def _register_lut(
        func_id: str,
        dt: str,
        s_in: float,
        z_in: int,
        s_out: float,
        z_out: int,
        extra_inputs: List[str],
        *,
        out_dtype: Optional[str] = None,
    ) -> str:
        lut_id, lut_bytes = lut_pool.get_or_create(func_id, dt, s_in, z_in, s_out, z_out, out_dtype=out_dtype)
        q_data.raw_bytes[lut_id] = lut_bytes
        if lut_id not in q_tensors:
            q_tensors[lut_id] = TensorDesc(name=lut_id, shape=(256,), dtype="UINT8", layout="1D", is_const=True)
        if lut_id not in extra_inputs:
            extra_inputs.append(lut_id)
        return lut_id

    for sg in graph.subgraphs:
        if sg.target != "NPU":
            q_subgraphs.append(
                Subgraph(
                    subgraph_id=sg.subgraph_id,
                    target=sg.target,
                    inputs=list(sg.inputs),
                    outputs=list(sg.outputs),
                    nodes=list(sg.nodes),
                )
            )
            continue

        new_nodes: List[OpNode] = []
        extra_sg_inputs: List[str] = []
        for node in sg.nodes:
            if node.op_type in ("Linear", "Conv2D"):
                x_name = node.inputs[0]
                w_name = node.inputs[1]
                out_name = node.outputs[0]
                w_td = graph.tensors[w_name]
                if node.op_type == "Linear":
                    k_eff, n_dim = w_td.shape
                    w_layout = "ND"
                else:
                    kh, kw, c_in, c_out = w_td.shape
                    k_eff, n_dim = kh * kw * c_in, c_out
                    w_layout = "HWIO"

                s_x = act_scale[x_name]
                z_x = _tensor_zp(x_name)
                is_fp16_out = out_name in fp16_out_tensors
                out_dt = "FP16" if is_fp16_out else q_tensors[out_name].dtype
                s_y = 1.0 if is_fp16_out else act_scale[out_name]
                z_y = 0 if is_fp16_out else _tensor_zp(out_name)

                s_w_list, w_col_sum, eff_w_gran = _quantize_sym_weights_2d(w_name, k_eff, n_dim, w_td.shape, w_layout)

                orig_bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                if is_fp16_out and res_en:
                    res_src_idx = 3 if orig_bias_en else 2
                    if q_tensors[node.inputs[res_src_idx]].dtype != "FP16":
                        raise CompilerError(
                            "E_MID_QUANT_OVERFLOW",
                            "midend",
                            f"{node.name!r} FP16 (0x8) residual add requires res_dtype == FP16",
                        )

                eff_bias_en = orig_bias_en or (z_x != 0)
                b_vals_f = data.float_tensors[node.inputs[2]] if orig_bias_en else [0.0] * n_dim
                b_q_name = node.inputs[2] if orig_bias_en else f"{node.name}__zp_fold_bias"

                # For FP16 (0x8) tail export (§6.2.3), split extreme float bias into z16[c] if near INT32 limit
                fp16_z16_bits = [0] * n_dim
                if eff_bias_en:
                    b_eff: List[int] = []
                    for ni in range(n_dim):
                        denom = s_x * s_w_list[ni]
                        if is_fp16_out and abs(b_vals_f[ni] / denom) > (1 << 30):
                            fp16_z16_bits[ni] = _fp64_to_fp16_u16_rne(b_vals_f[ni], context=f"{node.name}[{ni}] bias")
                            b_eff.append(_clamp_int(-z_x * w_col_sum[ni], -(1 << 31), (1 << 31) - 1))
                        else:
                            b_eff.append(
                                _clamp_int(
                                    _round_rne(b_vals_f[ni] / denom) - z_x * w_col_sum[ni],
                                    -(1 << 31),
                                    (1 << 31) - 1,
                                )
                            )
                    q_data.int_tensors[b_q_name] = b_eff
                    q_tensors[b_q_name] = TensorDesc(
                        name=b_q_name, shape=(n_dim,), dtype="INT32", layout="ND", is_const=True
                    )
                    if not orig_bias_en:
                        extra_sg_inputs.append(b_q_name)

                attrs = dict(node.attrs)
                attrs["bias_en"] = eff_bias_en
                attrs["round_mode"] = round_id
                attrs["act_zp"] = z_x
                attrs["relu_zp"] = z_y
                attrs["out_dtype"] = out_dt
                if node.op_type == "Conv2D":
                    attrs["pad_val"] = z_x & 0xFF

                if is_fp16_out:
                    # ISA v1.0 §5.23: FP16 is strictly 0x8 (0x4 is Q15), scale_is_fp16=1, shift_amt=0
                    attrs["scale_is_fp16"] = True
                    attrs["out_dtype_code"] = int(DType.FP16)
                    attrs["quant_shift"] = 0
                    attrs["clamp_min_i16"] = -128
                    attrs["clamp_max_i16"] = 127
                    if eff_w_gran == "per_tensor" and all(z == 0 for z in fp16_z16_bits):
                        s16_u16 = _fp64_to_fp16_u16_rne(s_x * s_w_list[0], context=f"{node.name} scale")
                        attrs["quant_gran"] = 0
                        attrs["quant_scale_u16"] = s16_u16
                        attrs["quant_zp_i16"] = 0
                    else:
                        scales_u16 = [
                            _fp64_to_fp16_u16_rne(s_x * sw, context=f"{node.name}[{ci}] scale")
                            for ci, sw in enumerate(s_w_list)
                        ]
                        zps_i16 = [b - 65536 if b >= 32768 else b for b in fp16_z16_bits]
                        sc_name = f"{node.name}__ppu_scale_u16"
                        zp_name = f"{node.name}__ppu_zp_i16"
                        q_data.int_tensors[sc_name] = scales_u16
                        q_data.int_tensors[zp_name] = zps_i16
                        q_tensors[sc_name] = TensorDesc(name=sc_name, shape=(n_dim,), dtype="INT16", layout="ND", is_const=True)
                        q_tensors[zp_name] = TensorDesc(name=zp_name, shape=(n_dim,), dtype="INT16", layout="ND", is_const=True)
                        extra_sg_inputs.extend([sc_name, zp_name])
                        attrs["quant_gran"] = 1
                        attrs["quant_scale_tensor"] = sc_name
                        attrs["quant_zp_tensor"] = zp_name
                else:
                    attrs["scale_is_fp16"] = False
                    q_lo_o, q_hi_o = (0, 255) if out_dt == "UINT8" else (-128, 127)
                    if attrs.get("act_type") in ("CLAMP", "RELU6"):
                        cmin_f = float(attrs.get("clamp_min", float(q_lo_o)))
                        cmax_f = float(attrs.get("clamp_max", float(q_hi_o)))
                        attrs["clamp_min_i16"] = _clamp_int(_round_rne(cmin_f / s_y) + z_y, -32768, 32767)
                        attrs["clamp_max_i16"] = _clamp_int(_round_rne(cmax_f / s_y) + z_y, -32768, 32767)
                    else:
                        attrs["clamp_min_i16"] = q_lo_o
                        attrs["clamp_max_i16"] = q_hi_o

                    if eff_w_gran == "per_tensor":
                        m_u16, sh_u8 = derive_fixed_point_scale((s_x * s_w_list[0]) / s_y)
                        attrs["quant_gran"] = 0
                        attrs["quant_shift"] = sh_u8
                        attrs["quant_scale_u16"] = m_u16
                        attrs["quant_zp_i16"] = z_y
                    else:
                        mults = [(s_x * sw) / s_y for sw in s_w_list]
                        _, common_sh = derive_fixed_point_scale(max(mults))
                        scales_u16 = [
                            _clamp_int(_round_rne(mv * (1 << common_sh)), 0, 65535) for mv in mults
                        ]
                        zps_i16 = [z_y] * n_dim
                        sc_name = f"{node.name}__ppu_scale_u16"
                        zp_name = f"{node.name}__ppu_zp_i16"
                        q_data.int_tensors[sc_name] = scales_u16
                        q_data.int_tensors[zp_name] = zps_i16
                        q_tensors[sc_name] = TensorDesc(name=sc_name, shape=(n_dim,), dtype="INT16", layout="ND", is_const=True)
                        q_tensors[zp_name] = TensorDesc(name=zp_name, shape=(n_dim,), dtype="INT16", layout="ND", is_const=True)
                        extra_sg_inputs.extend([sc_name, zp_name])
                        attrs["quant_gran"] = 1
                        attrs["quant_shift"] = common_sh
                        attrs["quant_scale_tensor"] = sc_name
                        attrs["quant_zp_tensor"] = zp_name

                new_inputs: List[str] = [x_name, w_name]
                if eff_bias_en:
                    new_inputs.append(b_q_name)
                if res_en:
                    res_src_idx = 3 if orig_bias_en else 2
                    new_inputs.append(node.inputs[res_src_idx])

                new_nodes.append(
                    OpNode(
                        name=node.name,
                        op_type=node.op_type,
                        inputs=tuple(new_inputs),
                        outputs=node.outputs,
                        attrs=attrs,
                        target=node.target,
                    )
                )

            elif node.op_type == "DWConv":
                x_name = node.inputs[0]
                w_name = node.inputs[1]
                out_name = node.outputs[0]
                w_td = graph.tensors[w_name]
                kh, kw, c_dim = w_td.shape
                k_tap = kh * kw
                s_x = act_scale[x_name]
                z_x = _tensor_zp(x_name)
                s_y = act_scale[out_name]
                z_y = _tensor_zp(out_name)

                s_w_list, w_col_sum, eff_w_gran = _quantize_sym_weights_2d(w_name, k_tap, c_dim, w_td.shape, "HWC")

                orig_bias_en = bool(node.attrs.get("bias_en", False))
                eff_bias_en = orig_bias_en or (z_x != 0)
                b_vals_f = data.float_tensors[node.inputs[2]] if orig_bias_en else [0.0] * c_dim
                b_q_name = node.inputs[2] if orig_bias_en else f"{node.name}__zp_fold_bias"
                if eff_bias_en:
                    b_eff = [
                        _clamp_int(
                            _round_rne(b_vals_f[ci] / (s_x * s_w_list[ci])) - z_x * w_col_sum[ci],
                            -(1 << 31),
                            (1 << 31) - 1,
                        )
                        for ci in range(c_dim)
                    ]
                    q_data.int_tensors[b_q_name] = b_eff
                    q_tensors[b_q_name] = TensorDesc(
                        name=b_q_name, shape=(c_dim,), dtype="INT32", layout="1D", is_const=True
                    )
                    if not orig_bias_en:
                        extra_sg_inputs.append(b_q_name)

                attrs = dict(node.attrs)
                attrs["bias_en"] = eff_bias_en
                attrs["round_mode"] = round_id
                attrs["acc_dtype"] = "INT32"  # Mandatory INT32 accumulation to prevent 3x3/5x5 INT16 overflow
                attrs["act_zp"] = z_x
                attrs["pad_val"] = z_x & 0xFF
                attrs["relu_zp"] = z_y
                attrs["out_dtype"] = q_tensors[out_name].dtype

                if eff_w_gran == "per_tensor":
                    m_u16, sh_u8 = derive_fixed_point_scale((s_x * s_w_list[0]) / s_y)
                    attrs["quant_gran"] = 0
                    attrs["quant_shift"] = sh_u8
                    attrs["quant_scale_u16"] = m_u16
                    attrs["quant_zp_i16"] = z_y
                else:
                    mults = [(s_x * sw) / s_y for sw in s_w_list]
                    _, common_sh = derive_fixed_point_scale(max(mults))
                    scales_u16 = [
                        _clamp_int(_round_rne(mv * (1 << common_sh)), 0, 65535) for mv in mults
                    ]
                    zps_i16 = [z_y] * c_dim
                    sc_name = f"{node.name}__ppu_scale_u16"
                    zp_name = f"{node.name}__ppu_zp_i16"
                    q_data.int_tensors[sc_name] = scales_u16
                    q_data.int_tensors[zp_name] = zps_i16
                    q_tensors[sc_name] = TensorDesc(name=sc_name, shape=(c_dim,), dtype="INT16", layout="1D", is_const=True)
                    q_tensors[zp_name] = TensorDesc(name=zp_name, shape=(c_dim,), dtype="INT16", layout="1D", is_const=True)
                    extra_sg_inputs.extend([sc_name, zp_name])
                    attrs["quant_gran"] = 1
                    attrs["quant_shift"] = common_sh
                    attrs["quant_scale_tensor"] = sc_name
                    attrs["quant_zp_tensor"] = zp_name

                dw_inputs = (x_name, w_name, b_q_name) if eff_bias_en else (x_name, w_name)
                new_nodes.append(
                    OpNode(
                        name=node.name,
                        op_type="DWConv",
                        inputs=dw_inputs,
                        outputs=node.outputs,
                        attrs=attrs,
                        target=node.target,
                    )
                )

            elif node.op_type == "MaxPool2d":
                x_name = node.inputs[0]
                out_name = node.outputs[0]
                in_dt = q_tensors[x_name].dtype
                # Strict isolation: MaxPool2d pad_val MUST be q_min (INT8: 0x80 / UINT8: 0x00), NEVER act_zp!
                q_min_u8 = 0x00 if in_dt == "UINT8" else 0x80
                attrs = dict(node.attrs)
                attrs["dtype"] = in_dt
                attrs["pad_val_policy"] = "q_min"
                attrs["pad_val"] = q_min_u8
                attrs["pad_val_override"] = q_min_u8
                attrs["act_zp"] = _tensor_zp(x_name)
                attrs["relu_zp"] = _tensor_zp(out_name)
                new_nodes.append(
                    OpNode(
                        name=node.name,
                        op_type="MaxPool2d",
                        inputs=node.inputs,
                        outputs=node.outputs,
                        attrs=attrs,
                        target=node.target,
                    )
                )

            elif node.op_type == "VecSfuLut":
                x_name = node.inputs[0]
                out_name = node.outputs[0]
                in_dt = q_tensors[x_name].dtype
                out_dt = q_tensors[out_name].dtype
                if in_dt != out_dt:
                    # Single VEC_SFU shares one dtype[3:0]; harmonize to input dtype
                    out_dt = in_dt
                    q_tensors[out_name] = TensorDesc(
                        name=out_name,
                        shape=q_tensors[out_name].shape,
                        dtype=in_dt,
                        layout=q_tensors[out_name].layout,
                        is_const=False,
                        quant=q_tensors[out_name].quant,
                    )
                func_id = str(node.attrs.get("func_id", "silu")).lower()
                s_in, z_in = act_scale[x_name], _tensor_zp(x_name)
                s_out, z_out = act_scale[out_name], _tensor_zp(out_name)
                lut_id = _register_lut(func_id, in_dt, s_in, z_in, s_out, z_out, extra_sg_inputs)
                attrs = dict(node.attrs)
                attrs["func_id"] = func_id
                attrs["dtype"] = in_dt
                attrs["lut_const_id"] = lut_id
                attrs["lut_table_bytes"] = 256
                attrs["s_in"] = float(s_in)
                attrs["z_in"] = int(z_in)
                attrs["s_out"] = float(s_out)
                attrs["z_out"] = int(z_out)
                attrs["act_zp"] = int(z_in)
                attrs["relu_zp"] = int(z_out)
                new_nodes.append(
                    OpNode(
                        name=node.name,
                        op_type="VecSfuLut",
                        inputs=node.inputs,
                        outputs=node.outputs,
                        attrs=attrs,
                        target=node.target,
                    )
                )

            elif node.op_type == "Concat":
                out_name = node.outputs[0]
                out_dt = q_tensors[out_name].dtype
                s_out, z_out = act_scale[out_name], _tensor_zp(out_name)
                aligned_inputs: List[str] = []
                for idx_i, inp_t in enumerate(node.inputs):
                    in_td = q_tensors[inp_t]
                    in_dt = in_td.dtype
                    s_i, z_i = act_scale[inp_t], _tensor_zp(inp_t)
                    if in_dt == out_dt and _f64_bits(s_i) == _f64_bits(s_out) and z_i == z_out:
                        aligned_inputs.append(inp_t)
                    else:
                        # Materialize explicit VecSfuLut(affine_requant) before zero-compute Concat (p1_kernels_lld.md §4.9)
                        lut_id = _register_lut(
                            "affine_requant",
                            in_dt,
                            s_i,
                            z_i,
                            s_out,
                            z_out,
                            extra_sg_inputs,
                            out_dtype=out_dt,
                        )
                        req_node_name = f"{node.name}__requant_in{idx_i}"
                        req_out_name = f"{node.name}__requant_in{idx_i}_out"
                        q_tensors[req_out_name] = TensorDesc(
                            name=req_out_name,
                            shape=in_td.shape,
                            dtype=out_dt,
                            layout=in_td.layout,
                            is_const=False,
                            quant=QuantParam(
                                granularity="per_tensor",
                                scale=(s_out,),
                                zero_point=(z_out,),
                            ),
                        )
                        act_scale[req_out_name] = s_out
                        act_zp[req_out_name] = z_out
                        act_dtype_map[req_out_name] = out_dt
                        new_nodes.append(
                            OpNode(
                                name=req_node_name,
                                op_type="VecSfuLut",
                                inputs=(inp_t,),
                                outputs=(req_out_name,),
                                attrs={
                                    "func_id": "affine_requant",
                                    "dtype": out_dt,
                                    "in_dtype": in_dt,
                                    "out_dtype": out_dt,
                                    "lut_const_id": lut_id,
                                    "lut_table_bytes": 256,
                                    "s_in": float(s_i),
                                    "z_in": int(z_i),
                                    "s_out": float(s_out),
                                    "z_out": int(z_out),
                                    "act_zp": int(z_i),
                                    "relu_zp": int(z_out),
                                },
                                target=node.target,
                            )
                        )
                        aligned_inputs.append(req_out_name)

                attrs = dict(node.attrs)
                attrs.pop("requant_lut_ids", None)
                attrs["dtype"] = out_dt
                attrs["act_zp"] = z_out
                attrs["relu_zp"] = z_out
                new_nodes.append(
                    OpNode(
                        name=node.name,
                        op_type="Concat",
                        inputs=tuple(aligned_inputs),
                        outputs=node.outputs,
                        attrs=attrs,
                        target=node.target,
                    )
                )

            elif node.op_type == "GlobalAveragePool":
                x_name = node.inputs[0]
                out_name = node.outputs[0]
                _, h_in, w_in, _ = graph.tensors[x_name].shape
                area = h_in * w_in
                s_x, z_x = act_scale[x_name], _tensor_zp(x_name)
                s_y, z_y = act_scale[out_name], _tensor_zp(out_name)
                m_u16, sh_u8 = derive_fixed_point_scale((s_x / float(area)) / s_y)
                attrs = dict(node.attrs)
                attrs["quant_gran"] = 0
                attrs["quant_shift"] = sh_u8
                attrs["quant_scale_u16"] = m_u16
                attrs["quant_zp_i16"] = z_y
                attrs["round_mode"] = round_id
                attrs["act_zp"] = z_x
                attrs["relu_zp"] = z_y
                new_nodes.append(
                    OpNode(
                        name=node.name,
                        op_type="GlobalAveragePool",
                        inputs=node.inputs,
                        outputs=node.outputs,
                        attrs=attrs,
                        target=node.target,
                    )
                )

            elif node.op_type == "BiasAdd":
                x_name, b_name = node.inputs[0], node.inputs[1]
                s_x = act_scale[x_name]
                b_f = data.float_tensors[b_name]
                b_i8 = [_clamp_int(_round_rne(v / s_x), -128, 127) for v in b_f]
                q_data.int_tensors[b_name] = b_i8
                q_tensors[b_name] = TensorDesc(
                    name=b_name, shape=graph.tensors[b_name].shape, dtype="INT8", layout="ND", is_const=True
                )
                attrs = dict(node.attrs)
                attrs["act_zp"] = _tensor_zp(x_name)
                attrs["relu_zp"] = _tensor_zp(node.outputs[0]) if node.outputs else 0
                new_nodes.append(
                    OpNode(
                        name=node.name,
                        op_type=node.op_type,
                        inputs=node.inputs,
                        outputs=node.outputs,
                        attrs=attrs,
                        target=node.target,
                    )
                )

            elif node.inputs and node.inputs[0] in q_tensors and not q_tensors[node.inputs[0]].is_const:
                attrs = dict(node.attrs)
                attrs["dtype"] = q_tensors[node.inputs[0]].dtype
                attrs["act_zp"] = _tensor_zp(node.inputs[0])
                attrs["relu_zp"] = _tensor_zp(node.outputs[0]) if node.outputs else 0
                new_nodes.append(
                    OpNode(
                        name=node.name,
                        op_type=node.op_type,
                        inputs=node.inputs,
                        outputs=node.outputs,
                        attrs=attrs,
                        target=node.target,
                    )
                )

            else:
                new_nodes.append(node)

        q_subgraphs.append(
            Subgraph(
                subgraph_id=sg.subgraph_id,
                target=sg.target,
                inputs=list(dict.fromkeys(list(sg.inputs) + extra_sg_inputs)),
                outputs=list(sg.outputs),
                nodes=new_nodes,
            )
        )

    out_graph = GraphIR(
        model_name=graph.model_name,
        tensors=q_tensors,
        subgraphs=q_subgraphs,
        schema_version=graph.schema_version,
    )
    out_graph.validate()
    return out_graph, q_data
