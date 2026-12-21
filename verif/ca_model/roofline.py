"""Theoretical Roofline ceiling calculator for Edge-AI NPU SKUs.

Design-Doc: verif/ca_model/p1_ca_model_lld.md, docs/architecture_rationale_4t_20t.md
Sections: §1.3, §5.4, §6.3, §4.1
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Given a target SKU and an operator/shape, computes ideal Compute-Bound cycles,
Memory-Bound cycles, Roofline lower-bound cycles, bottleneck classification,
and `% of Roofline` for any measured cycle count.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sw.common.hw_cost_primitives import VEC_LANE_WIDTH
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
    "GEN2_20T": 100.0,       # 128-bit LPDDR5X-8533 effective 100 GB/s -> 80 B/cyc @ 1.25 GHz (Ridge ~205 Ops/B)
    "KV260_ITER1_K2": 10.0,  # ZynqMP HP0 DDR4 (capped by 1x128b AXI = 16 B/cyc @ 100 MHz)
    "KV260_ITER3A_K4": 10.0, # ZynqMP HP0+HP1 DDR4 (capped by 2x128b AXI = 32 B/cyc @ 200 MHz)
}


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

    def pct_of_roofline(self, measured_cycles: float) -> float:
        """Return achieved percentage of theoretical Roofline ceiling (0..100+%)."""
        if measured_cycles <= 0:
            return 0.0
        return round(min(100.0, (self.roofline_cycles / measured_cycles) * 100.0), 2)


def compute_roofline(
    sku_name: str,
    op_kind: str,
    shape: Tuple[int, ...],
    dtype: str = "INT8",
    wgt_dtype: str | None = None,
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
    d_type = 1 if act_b <= 1.0 else 2
    ops_per_cyc = (2 * macs_per_cyc) / float(d_type)
    op = op_kind.lower()

    if op in ("gemm", "gemm_int8", "linear", "matmul"):
        if len(shape) != 3:
            raise ValueError(f"GEMM shape must be (M, K, N), got {shape}")
        m, k, n = shape
        total_ops = 2 * m * k * n
        total_bytes = int(math.ceil(m * k * act_b + k * n * wgt_b + m * n * act_b))
        compute_cycles = total_ops / float(ops_per_cyc)
    elif op in ("bias_add", "bias_add_int8", "relu", "relu_int8", "residual_add", "residual_add_int8", "rmsnorm", "softmax"):
        if len(shape) < 2:
            raise ValueError(f"VEC shape must be at least 2D (M, N), got {shape}")
        elems = math.prod(shape)
        ops_factor = 4 if op in ("rmsnorm", "softmax") else 1
        io_tensors = 3 if op in ("residual_add", "residual_add_int8") else 2
        total_ops = elems * ops_factor
        total_bytes = int(math.ceil(elems * act_b * io_tensors))
        compute_cycles = total_ops / float(vec_lanes)
    else:
        raise ValueError(f"Unsupported op_kind for Roofline calculator: {op_kind!r}")

    memory_cycles = total_bytes / eff_bytes_per_cyc
    roofline_cycles = max(compute_cycles, memory_cycles)
    bound_type = "COMPUTE_BOUND" if compute_cycles >= memory_cycles else "MEMORY_BOUND"
    ai = total_ops / float(max(1, total_bytes))

    return RooflineResult(
        sku_name=sku_name,
        op_kind=op_kind,
        shape=tuple(shape),
        dtype=dtype.upper(),
        total_ops=total_ops,
        total_bytes=total_bytes,
        arithmetic_intensity=round(ai, 2),
        compute_bound_cycles=round(compute_cycles, 2),
        memory_bound_cycles=round(memory_cycles, 2),
        roofline_cycles=round(roofline_cycles, 2),
        bound_type=bound_type,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Edge-AI NPU Theoretical Roofline Ceiling Calculator")
    parser.add_argument("--sku", default="GEN1_4T", choices=sorted(SKUS.keys()))
    parser.add_argument("--op", default="gemm_int8", help="Operator kind (e.g. gemm_int8, relu_int8, rmsnorm)")
    parser.add_argument("--shape", required=True, help="Comma-separated shape, e.g. 64,192,192 (M,K,N)")
    parser.add_argument("--dtype", default="INT8")
    parser.add_argument("--measured-cycles", type=float, default=None)
    args = parser.parse_args(argv)

    shape = tuple(int(x.strip()) for x in args.shape.split(",") if x.strip())
    res = compute_roofline(args.sku, args.op, shape, dtype=args.dtype)
    out = asdict(res)
    if args.measured_cycles is not None:
        out["measured_cycles"] = args.measured_cycles
        out["pct_of_roofline"] = res.pct_of_roofline(args.measured_cycles)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
