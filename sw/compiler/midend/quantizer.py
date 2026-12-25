# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §1.2, §6.1, §6.2.2, §6.2.4, §6.2.5, §6.3, §6.4, §8.3, 附录 A.3
# Contracts: sw/compiler/ir/graph_ir.py, arch/configs/npu_isa_v1.jsonc
"""3.2a Static INT8 PTQ/QAT Quantizer (Configurable Granularity/Symmetry/Calib, Residual z_C=0, Fixed-Point Solver)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import GraphIR, OpNode, QuantParam, Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import ENUMS
from sw.compiler.isa_spec import CompilerError

from .graph_interpreter import eval_graph_fp64

_MSE_GRID_STEPS = 50
_MSE_MAX_EVAL_SAMPLES = 32768


@dataclass(frozen=True)
class QuantConfig:
    weight_granularity: str = "per_channel"  # "per_channel" | "per_tensor"
    act_symmetric: bool = True
    round_mode: str = "RNE"  # "RNE" | "RTZ"
    calib_percentile: float = 0.9999
    calib_method: str = "mse"  # "mse" | "percentile" | "minmax"


def _round_rne(x: float) -> int:
    # Python's built-in round() is IEEE-754 round-half-to-even (RNE)
    return int(round(x))


def _clamp_int(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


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


def _scale_zp_from_range(lo: float, hi: float, force_sym: bool) -> Tuple[float, int]:
    if force_sym:
        amax = max(abs(lo), abs(hi), 1e-8)
        return amax / 127.0, 0
    # Affine INT8 requires 0.0 in [lo_q, hi_q] so zero_point fits in [-128, 127] without zero-point drift
    lo_q = min(lo, 0.0)
    hi_q = max(hi, 0.0)
    span = max(hi_q - lo_q, 1e-8)
    s = span / 255.0
    z = _clamp_int(_round_rne(-lo_q / s) - 128, -128, 127)
    return s, z


def _calibrate_percentile(vals: Sequence[float], percentile: float, force_sym: bool) -> Tuple[float, int]:
    if not vals:
        return _scale_zp_from_range(0.0, 0.0, force_sym)
    if percentile >= 1.0 or len(vals) == 1:
        return _scale_zp_from_range(min(vals), max(vals), force_sym)
    sv = sorted(vals)
    q_lo = 1.0 - percentile
    q_hi = percentile
    # Include 0.0 in clipped interval to prevent zero-point drift
    lo = min(_quantile_sorted(sv, q_lo), 0.0)
    hi = max(_quantile_sorted(sv, q_hi), 0.0)
    return _scale_zp_from_range(lo, hi, force_sym)


def _calibrate_mse(vals: Sequence[float], force_sym: bool, steps: int = _MSE_GRID_STEPS) -> Tuple[float, int]:
    """Deterministic grid search over [0.75..1.00] minimizing sum((x - dequant(quant(x)))^2),
    with high-quantile winsorization pre-guard against isolated extreme outlier spikes."""
    if not vals:
        return _scale_zp_from_range(0.0, 0.0, force_sym)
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
        return _scale_zp_from_range(base_lo, base_hi, force_sym)

    if len(work) > _MSE_MAX_EVAL_SAMPLES:
        sw = sorted(work)
        m = len(sw)
        eval_vals: Sequence[float] = [
            sw[int(i * (m - 1) / (_MSE_MAX_EVAL_SAMPLES - 1))] for i in range(_MSE_MAX_EVAL_SAMPLES)
        ]
    else:
        eval_vals = work

    best_err = float("inf")
    best_sz = _scale_zp_from_range(base_lo, base_hi, force_sym)
    # Deterministic sweep from 1.00 down to 0.75 so exact zero-error ties keep unclipped 1.00
    for step in range(steps, -1, -1):
        ratio = 0.75 + 0.25 * (step / steps)
        s, z = _scale_zp_from_range(base_lo * ratio, base_hi * ratio, force_sym)
        inv_s = 1.0 / s
        err = 0.0
        for x in eval_vals:
            q = _clamp_int(_round_rne(x * inv_s) + z, -128, 127)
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
    """Calibrate activations in FP64 (or preserve QAT QDQ scales) and quantize NPU subgraphs to bit-exact INT8."""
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

    live_acts: Set[str] = set()
    for sg in graph.subgraphs:
        for t in sg.inputs + sg.outputs:
            if t in graph.tensors and not graph.tensors[t].is_const:
                live_acts.add(t)
        for node in sg.nodes:
            for t in tuple(node.inputs) + tuple(node.outputs):
                if t in graph.tensors and not graph.tensors[t].is_const:
                    live_acts.add(t)
    all_acts_qdq = bool(live_acts) and all(graph.tensors[t].quant is not None for t in live_acts)
    if not calib_inputs and not all_acts_qdq:
        raise CompilerError("E_MID_CALIB_EMPTY", "midend", "Calibration input list is empty")

    # 1. Run FP64 calibration forward passes to collect activation min/max and sample distributions
    t_min: Dict[str, float] = {}
    t_max: Dict[str, float] = {}
    t_samples: Dict[str, List[float]] = {}
    need_samples = cfg.calib_method in ("mse", "percentile")
    for sample in calib_inputs:
        for sg in graph.subgraphs:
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
        env = eval_graph_fp64(graph, data, sample)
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

    # 2. Identify Residual Equivalence Classes via Union-Find (P1-6a: force symmetric z_C = 0!)
    act_names = [k for k, td in graph.tensors.items() if not td.is_const]
    parent: Dict[str, str] = {k: k for k in act_names}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    residual_members: Set[str] = set()
    for sg in graph.subgraphs:
        for node in sg.nodes:
            if node.op_type == "ResidualAdd":
                a, r, o = node.inputs[0], node.inputs[1], node.outputs[0]
                _union(a, r)
                _union(a, o)
                residual_members.update((a, r, o))
            elif node.op_type == "Linear" and node.attrs.get("res_add_en", False):
                res_idx = 3 if node.attrs.get("bias_en", False) else 2
                res_t = node.inputs[res_idx]
                out_t = node.outputs[0]
                _union(res_t, out_t)
                residual_members.update((res_t, out_t))
            elif node.op_type in ("Relu", "BiasAdd"):
                # Standalone Relu / INT8 BiasAdd (VEC) cannot rescale: input and output share (scale, zp)
                _union(node.inputs[0], node.outputs[0])

    # Expand residual_members to full equivalence classes
    res_roots = {_find(t) for t in residual_members}
    classes: Dict[str, List[str]] = {}
    for k in act_names:
        classes.setdefault(_find(k), []).append(k)

    # 3. Derive activation (scale, zp) per equivalence class (preserving QAT QDQ locked params if present)
    act_scale: Dict[str, float] = {}
    act_zp: Dict[str, int] = {}
    for root, members in classes.items():
        locked_qps: List[QuantParam] = [
            graph.tensors[m].quant  # type: ignore[misc]
            for m in members
            if graph.tensors[m].quant is not None
        ]
        if locked_qps:
            if root in res_roots:
                # Hardware PPU_STORE residual direct-add requires symmetric z_C == 0 across equivalence class
                if all(int(qp.zero_point[0]) == 0 for qp in locked_qps):
                    s = max(max(float(qp.scale[0]) for qp in locked_qps), 1e-8)
                else:
                    amax = max(
                        max(
                            abs((-128 - int(qp.zero_point[0])) * float(qp.scale[0])),
                            abs((127 - int(qp.zero_point[0])) * float(qp.scale[0])),
                        )
                        for qp in locked_qps
                    )
                    s = max(amax, 1e-8) / 127.0
                z = 0
            else:
                qp0 = locked_qps[0]
                s = max(float(qp0.scale[0]), 1e-8)
                z = _clamp_int(int(qp0.zero_point[0]), -128, 127)
        else:
            force_sym = cfg.act_symmetric or (root in res_roots)
            if cfg.calib_method == "minmax":
                lo = min(t_min.get(m, 0.0) for m in members)
                hi = max(t_max.get(m, 0.0) for m in members)
                s, z = _scale_zp_from_range(lo, hi, force_sym)
            elif cfg.calib_method == "percentile":
                pooled_p: List[float] = []
                for m in members:
                    pooled_p.extend(t_samples.get(m, ()))
                s, z = _calibrate_percentile(pooled_p, cfg.calib_percentile, force_sym)
            else:
                pooled_m: List[float] = []
                for m in members:
                    pooled_m.extend(t_samples.get(m, ()))
                s, z = _calibrate_mse(pooled_m, force_sym)
        for m in members:
            act_scale[m] = s
            act_zp[m] = z

    # 4. Build quantized TensorDesc map & quantized TensorDataStore
    q_tensors: Dict[str, TensorDesc] = {}
    q_data = TensorDataStore(
        float_tensors=dict(data.float_tensors),
        int_tensors=dict(data.int_tensors),
        raw_bytes=dict(data.raw_bytes),
    )

    for name, td in graph.tensors.items():
        if not td.is_const:
            q_tensors[name] = TensorDesc(
                name=name,
                shape=td.shape,
                dtype="INT8",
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

    def _tensor_zp(t_name: str) -> int:
        td_q = q_tensors.get(t_name)
        if td_q is not None and td_q.quant is not None and td_q.quant.zero_point:
            return int(td_q.quant.zero_point[0])
        return 0

    round_id = ENUMS["round_mode"][cfg.round_mode]
    q_subgraphs: List[Subgraph] = []

    for sg in graph.subgraphs:
        new_nodes: List[OpNode] = []
        extra_sg_inputs: List[str] = []
        for node in sg.nodes:
            if node.op_type == "Linear":
                x_name = node.inputs[0]
                w_name = node.inputs[1]
                out_name = node.outputs[0]
                w_td = graph.tensors[w_name]
                k_dim, n_dim = w_td.shape
                s_x = act_scale[x_name]
                z_x = _tensor_zp(x_name)
                s_y = act_scale[out_name]
                z_y = _tensor_zp(out_name)

                # Symmetric INT8 weight quantization (preserve QAT QDQ pre-quantized weights if present)
                w_qp: Optional[QuantParam] = w_td.quant
                if w_qp is not None and w_qp.granularity in ("per_tensor", "per_channel"):
                    if any(int(zv) != 0 for zv in w_qp.zero_point):
                        raise CompilerError(
                            "E_MID_QUANT_OVERFLOW",
                            "midend",
                            f"QDQ weight {w_name!r} must have symmetric zero_point=0",
                        )
                    eff_w_gran = w_qp.granularity
                    if eff_w_gran == "per_tensor":
                        sw0 = max(float(w_qp.scale[0]), 1e-8)
                        s_w_list = [sw0] * n_dim
                        w_quant_param = QuantParam("per_tensor", (sw0,), (0,))
                    else:
                        if len(w_qp.scale) != n_dim:
                            raise CompilerError(
                                "E_FE_DYNAMIC_SHAPE",
                                "midend",
                                f"QDQ weight {w_name!r} scale len {len(w_qp.scale)} != N={n_dim}",
                            )
                        s_w_list = [max(float(sv), 1e-8) for sv in w_qp.scale]
                        w_quant_param = QuantParam("per_channel", tuple(s_w_list), tuple([0] * n_dim))
                    if w_name in data.int_tensors and len(data.int_tensors[w_name]) == k_dim * n_dim:
                        w_q = [_clamp_int(int(v), -128, 127) for v in data.int_tensors[w_name]]
                    else:
                        w_f = data.float_tensors[w_name]
                        w_q = [
                            _clamp_int(_round_rne(w_f[ki * n_dim + ni] / s_w_list[ni]), -127, 127)
                            for ki in range(k_dim)
                            for ni in range(n_dim)
                        ]
                    w_col_sum = [0] * n_dim
                    for ki in range(k_dim):
                        row_off = ki * n_dim
                        for ni in range(n_dim):
                            w_col_sum[ni] += w_q[row_off + ni]
                else:
                    eff_w_gran = cfg.weight_granularity
                    w_f = data.float_tensors[w_name]
                    w_q = [0] * (k_dim * n_dim)
                    if eff_w_gran == "per_tensor":
                        w_max = max((abs(v) for v in w_f), default=1e-8)
                        s_w_list = [max(w_max, 1e-8) / 127.0] * n_dim
                        w_quant_param = QuantParam("per_tensor", (s_w_list[0],), (0,))
                    else:
                        s_w_list = []
                        for ni in range(n_dim):
                            cmax = max((abs(w_f[ki * n_dim + ni]) for ki in range(k_dim)), default=1e-8)
                            s_w_list.append(max(cmax, 1e-8) / 127.0)
                        w_quant_param = QuantParam("per_channel", tuple(s_w_list), tuple([0] * n_dim))

                    w_col_sum = [0] * n_dim
                    for ki in range(k_dim):
                        for ni in range(n_dim):
                            qval = _clamp_int(_round_rne(w_f[ki * n_dim + ni] / s_w_list[ni]), -127, 127)
                            w_q[ki * n_dim + ni] = qval
                            w_col_sum[ni] += qval

                q_data.int_tensors[w_name] = w_q
                q_tensors[w_name] = TensorDesc(
                    name=w_name, shape=(k_dim, n_dim), dtype="INT8", layout="ND", is_const=True, quant=w_quant_param
                )

                # Bias quantization + offline asymmetric a_zp folding: b_eff[n] = b_q[n] - z_x * sum_k(w_q[k, n])
                orig_bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                eff_bias_en = orig_bias_en or (z_x != 0)
                b_vals_f = data.float_tensors[node.inputs[2]] if orig_bias_en else [0.0] * n_dim
                b_q_name = node.inputs[2] if orig_bias_en else f"{node.name}__zp_fold_bias"
                if eff_bias_en:
                    b_eff = [
                        _clamp_int(
                            _round_rne(b_vals_f[ni] / (s_x * s_w_list[ni])) - z_x * w_col_sum[ni],
                            -(1 << 31),
                            (1 << 31) - 1,
                        )
                        for ni in range(n_dim)
                    ]
                    q_data.int_tensors[b_q_name] = b_eff
                    q_tensors[b_q_name] = TensorDesc(
                        name=b_q_name, shape=(n_dim,), dtype="INT32", layout="ND", is_const=True
                    )
                    if not orig_bias_en:
                        extra_sg_inputs.append(b_q_name)

                # Derive fixed-point (scale_u16, shift_u8) & SW-ECO-03 orthogonal act_zp / relu_zp
                attrs = dict(node.attrs)
                attrs["bias_en"] = eff_bias_en
                attrs["round_mode"] = round_id
                attrs["act_zp"] = z_x
                attrs["relu_zp"] = z_y
                if attrs.get("act_type") in ("CLAMP", "RELU6"):
                    cmin_f = float(attrs.get("clamp_min", -128.0))
                    cmax_f = float(attrs.get("clamp_max", 127.0))
                    attrs["clamp_min_i16"] = _clamp_int(_round_rne(cmin_f / s_y) + z_y, -32768, 32767)
                    attrs["clamp_max_i16"] = _clamp_int(_round_rne(cmax_f / s_y) + z_y, -32768, 32767)
                else:
                    attrs["clamp_min_i16"] = -128
                    attrs["clamp_max_i16"] = 127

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
                        op_type="Linear",
                        inputs=tuple(new_inputs),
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
