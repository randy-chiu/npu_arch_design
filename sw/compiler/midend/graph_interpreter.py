# Design-Doc: sw/compiler/docs/3.2a_frontend_quant_lld.md
# Sections: §2.3, §6.1, §6.2.5, §7.3, §8.3
# Contracts: sw/compiler/ir/graph_ir.py, arch/configs/npu_isa_v1.jsonc
"""Pure-Python FP64 & Bit-Exact INT8 GraphIR Reference Interpreter (aligned with #15 Option A)."""
from __future__ import annotations

from typing import Dict, List

from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import GraphIR
from sw.compiler.ir.npu_isa_v1 import ENUMS
from sw.compiler.isa_spec import CompilerError


def shift_round_signed(prod: int, shift_u8: int, round_mode: int = 0) -> int:
    """Bit-exact signed right-shift with RNE(0) or RTZ(1), matching #15 PPU_STORE ruling."""
    if not (0 <= shift_u8 <= 47):
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"shift_amt={shift_u8} out of 0..47")
    if shift_u8 == 0:
        return prod
    neg = prod < 0
    mag = -prod if neg else prod
    quot = mag >> shift_u8
    rem = mag & ((1 << shift_u8) - 1)
    half = 1 << (shift_u8 - 1)
    if round_mode == ENUMS["round_mode"]["RNE"]:
        if rem > half or (rem == half and (quot & 1) == 1):
            quot += 1
    elif round_mode == ENUMS["round_mode"]["RTZ"]:
        pass
    else:
        raise CompilerError("E_MID_QUANT_OVERFLOW", "midend", f"Unsupported round_mode={round_mode}")
    return -quot if neg else quot


def _clamp_i8(v: int) -> int:
    if v < -128:
        return -128
    if v > 127:
        return 127
    return v


def eval_graph_fp64(
    graph: GraphIR,
    data: TensorDataStore,
    inputs: Dict[str, List[float]],
) -> Dict[str, List[float]]:
    """Execute GraphIR in IEEE-754 FP64; returns dict of all tensor values for calibration/QA."""
    env: Dict[str, List[float]] = {}
    for k, vals in data.float_tensors.items():
        env[k] = [float(v) for v in vals]
    for k, vals in inputs.items():
        env[k] = [float(v) for v in vals]

    for sg in graph.subgraphs:
        for node in sg.nodes:
            op = node.op_type
            if op == "Linear":
                x = env[node.inputs[0]]
                w = env[node.inputs[1]]
                m, k_dim = graph.tensors[node.inputs[0]].shape
                _, n_dim = graph.tensors[node.inputs[1]].shape
                bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                act_type = str(node.attrs.get("act_type", "NONE"))
                idx_next = 2
                b = env[node.inputs[idx_next]] if bias_en else None
                if bias_en:
                    idx_next += 1
                res = env[node.inputs[idx_next]] if res_en else None

                out = [0.0] * (m * n_dim)
                cmin = float(node.attrs.get("clamp_min", -1e30))
                cmax = float(node.attrs.get("clamp_max", 1e30))
                for mi in range(m):
                    x_row = mi * k_dim
                    o_row = mi * n_dim
                    for ni in range(n_dim):
                        acc = 0.0
                        for ki in range(k_dim):
                            acc += x[x_row + ki] * w[ki * n_dim + ni]
                        if b is not None:
                            acc += b[ni]
                        if act_type == "RELU":
                            acc = acc if acc > 0.0 else 0.0
                        elif act_type in ("CLAMP", "RELU6"):
                            acc = min(max(acc, cmin), cmax)
                        if res is not None:
                            acc += res[o_row + ni]
                        out[o_row + ni] = acc
                env[node.outputs[0]] = out

            elif op == "BiasAdd":
                x = env[node.inputs[0]]
                b = env[node.inputs[1]]
                m, n_dim = graph.tensors[node.inputs[0]].shape
                env[node.outputs[0]] = [x[mi * n_dim + ni] + b[ni] for mi in range(m) for ni in range(n_dim)]

            elif op == "Relu":
                x = env[node.inputs[0]]
                env[node.outputs[0]] = [v if v > 0.0 else 0.0 for v in x]

            elif op == "Clip":
                x = env[node.inputs[0]]
                cmin = float(node.attrs.get("clamp_min", -128.0))
                cmax = float(node.attrs.get("clamp_max", 127.0))
                env[node.outputs[0]] = [min(max(v, cmin), cmax) for v in x]

            elif op == "ResidualAdd":
                a = env[node.inputs[0]]
                r = env[node.inputs[1]]
                env[node.outputs[0]] = [av + rv for av, rv in zip(a, r)]

            else:
                raise CompilerError("E_FE_UNSUPPORTED_OP", "midend", f"FP64 interpreter unsupported op {op!r}")
    return env


def eval_graph_int8(
    graph: GraphIR,
    data: TensorDataStore,
    inputs_i8: Dict[str, List[int]],
) -> Dict[str, List[int]]:
    """Bit-exact INT8 GraphIR reference matching locked #15 Option A PPU_STORE & VEC arithmetic."""
    env: Dict[str, List[int]] = {}
    for k, vals in data.int_tensors.items():
        env[k] = [int(v) for v in vals]
    for k, vals in inputs_i8.items():
        env[k] = [int(v) for v in vals]

    for sg in graph.subgraphs:
        for node in sg.nodes:
            op = node.op_type
            if op == "Linear":
                x = env[node.inputs[0]]
                w = env[node.inputs[1]]
                m, k_dim = graph.tensors[node.inputs[0]].shape
                _, n_dim = graph.tensors[node.inputs[1]].shape
                bias_en = bool(node.attrs.get("bias_en", False))
                res_en = bool(node.attrs.get("res_add_en", False))
                act_type = str(node.attrs.get("act_type", "NONE"))
                idx_next = 2
                b = env[node.inputs[idx_next]] if bias_en else None
                if bias_en:
                    idx_next += 1
                res = env[node.inputs[idx_next]] if res_en else None

                gran = int(node.attrs.get("quant_gran", 0))
                shift_amt = int(node.attrs.get("quant_shift", 0))
                round_mode = int(node.attrs.get("round_mode", ENUMS["round_mode"]["RNE"]))
                cmin = int(node.attrs.get("clamp_min_i16", -128))
                cmax = int(node.attrs.get("clamp_max_i16", 127))
                if gran == 0:
                    scales = [int(node.attrs["quant_scale_u16"])] * n_dim
                    zps = [int(node.attrs["quant_zp_i16"])] * n_dim
                else:
                    scales = env[node.attrs["quant_scale_tensor"]]
                    zps = env[node.attrs["quant_zp_tensor"]]

                out = [0] * (m * n_dim)
                for mi in range(m):
                    x_row = mi * k_dim
                    o_row = mi * n_dim
                    for ni in range(n_dim):
                        acc = 0
                        for ki in range(k_dim):
                            acc += x[x_row + ki] * w[ki * n_dim + ni]
                        # Wrap to signed 32-bit like ACC SRAM, then widen to int64 for Bias
                        acc = ((acc + (1 << 31)) & 0xFFFF_FFFF) - (1 << 31)
                        v = acc + (b[ni] if b is not None else 0)
                        prod = v * scales[ni]
                        zp = zps[ni]
                        q = shift_round_signed(prod, shift_amt, round_mode) + zp
                        if act_type == "RELU":
                            a = q if q > zp else zp
                        elif act_type in ("CLAMP", "RELU6"):
                            a = min(max(q, cmin), cmax)
                        else:
                            a = q
                        r = (a + res[o_row + ni]) if res is not None else a
                        out[o_row + ni] = _clamp_i8(r)
                env[node.outputs[0]] = out

            elif op == "BiasAdd":
                x = env[node.inputs[0]]
                b = env[node.inputs[1]]
                m, n_dim = graph.tensors[node.inputs[0]].shape
                env[node.outputs[0]] = [_clamp_i8(x[mi * n_dim + ni] + b[ni]) for mi in range(m) for ni in range(n_dim)]

            elif op == "Relu":
                x = env[node.inputs[0]]
                out_td = graph.tensors[node.outputs[0]]
                zp = out_td.quant.zero_point[0] if out_td.quant is not None else 0
                env[node.outputs[0]] = [v if v > zp else zp for v in x]

            elif op == "ResidualAdd":
                a = env[node.inputs[0]]
                r = env[node.inputs[1]]
                env[node.outputs[0]] = [_clamp_i8(av + rv) for av, rv in zip(a, r)]

            else:
                raise CompilerError("E_FE_UNSUPPORTED_OP", "midend", f"INT8 interpreter unsupported op {op!r}")
    return env
