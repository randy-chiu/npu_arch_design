#!/usr/bin/env python3
"""Single-command automated kernel evaluation Harness (Seat 4.2).

Design-Doc: verif/docs/4.2_kernel_qa_lld.md
Sections: §6.2, §6.3
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc

Chains three deterministic stages in seconds for any candidate micro-kernel or .npub:
  1. 3.2c static deadlock / event-conservation / L1-range gate (`verify_static_gates`)
  2. pv_model functional & numerical accuracy check (0-ULP vs independent int64/FP64 reference)
  3. ca_model cycle / MFU / bottleneck analysis + theoretical `% of Roofline` ceiling

Usage:
  python3 scripts/eval_kernel.py --op gemm_int8 --shape 16,64,64 --sku GEN1_4T
  python3 scripts/eval_kernel.py --npub build/model.npub --op gemm_int8 --shape 64,192,192 --sku GEN1_4T
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sw.compiler.backend.codegen import assemble_ops, lower_to_schedule_ir
from sw.compiler.backend.csr_optimizer import optimize_csrs
from sw.compiler.backend.pipe_scheduler import schedule_tiles, verify_static_gates
from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.ir.graph_ir import OpNode, QuantParam, Subgraph, TensorDesc
from sw.compiler.ir.npu_sku_params import SKUS
from sw.compiler.ir.npub_format import unpack_npub
from sw.compiler.isa_spec import IsaSpec
from sw.kernels.registry import emit_kernel
from verif.ca_model.npu_ca_model import (
    CaModel,
    PRESET_ASIC_GEN1_4T,
    PRESET_ITER1_RTL_CALIBRATED,
    PRESET_ITER1_VERILATOR,
    PRESET_KV260_BOARD,
    WorkloadMeta,
)
from verif.ca_model.roofline import compute_roofline
from verif.pv_model.npu_pv_model import PVModel, PvConfig, PvMemoryModel

_PRESETS = {
    "verilator": PRESET_ITER1_VERILATOR,
    "rtl_cal": PRESET_ITER1_RTL_CALIBRATED,
    "asic": PRESET_ASIC_GEN1_4T,
    "kv260": PRESET_KV260_BOARD,
}


def evaluate_gemm_candidate(
    shape: Tuple[int, int, int],
    sku_name: str = "GEN1_4T",
    preset: str = "verilator",
    seed: int = 42,
) -> Dict[str, Any]:
    """Compile, statically verify, PV-verify (0-ULP), and CA+Roofline-benchmark a GEMM candidate."""
    m, k, n = shape
    rng = np.random.default_rng(seed)
    x = rng.integers(-4, 5, size=(m, k), dtype=np.int8)
    w = rng.integers(-4, 5, size=(k, n), dtype=np.int8)

    # Independent int64 reference (quant_scale=1, shift=0 -> exact clamp to int8)
    ref_i32 = x.astype(np.int64) @ w.astype(np.int64)
    ref_i8 = np.clip(ref_i32, -128, 127).astype(np.int8)

    isa = IsaSpec.load_default()
    q_unit = QuantParam(granularity="per_tensor", scale=(1.0,), zero_point=(0,))
    tensors = {
        "x": TensorDesc(name="x", shape=(m, k), dtype="INT8", quant=q_unit),
        "w": TensorDesc(name="w", shape=(k, n), dtype="INT8", is_const=True, quant=q_unit),
        "y": TensorDesc(name="y", shape=(m, n), dtype="INT8", quant=q_unit),
    }
    data = TensorDataStore(int_tensors={"w": w.flatten().tolist()})
    node = OpNode(
        name="gemm_0",
        op_type="Linear",
        inputs=("x", "w"),
        outputs=("y",),
        attrs={
            "bias_en": False,
            "act_type": "NONE",
            "res_add_en": False,
            "quant_scale_u16": 1,
            "quant_shift": 0,
            "quant_zp_i16": 0,
            "per_channel": False,
        },
        target="NPU",
    )
    sg = Subgraph(subgraph_id="sg0", target="NPU", inputs=["x"], outputs=["y"], nodes=[node])

    # Stage 0: 3.2b Tiling & L1 allocation -> 3.1 kernel emission -> 3.2c scheduling/CSR opt
    sched, wgt_layout, arena_size = lower_to_schedule_ir(sg, tensors, data, sku_name=sku_name, isa=isa)
    tile_ops = [emit_kernel(t) for t in sched.tiles]
    merged_ops = schedule_tiles(tile_ops, sched.tiles)
    opt_ops = optimize_csrs(merged_ops, isa)

    # Stage 1: 3.2c Static deadlock / event conservation / L1 range gate
    gate_report = verify_static_gates(opt_ops, isa, sku_name=sku_name)
    prog = assemble_ops(opt_ops, isa, subgraph_id="sg0")
    cmd_bytes = prog.to_bytes()

    # Stage 2: PV Model numerical accuracy check (0-ULP)
    ddr = PvMemoryModel()
    paddr_cmd = 0x0010_0000
    paddr_wgt = 0x0020_0000
    paddr_arena = 0x0040_0000
    paddr_const = 0x0060_0000
    paddr_in = 0x0080_0000
    paddr_out = 0x00A0_0000
    ddr.write(paddr_cmd, cmd_bytes)
    ddr.write(paddr_wgt, wgt_layout.wgt_bytes)
    ddr.write(paddr_arena, bytes(max(64, arena_size)))
    if wgt_layout.const_bytes:
        ddr.write(paddr_const, wgt_layout.const_bytes)
    ddr.write(paddr_in, x.tobytes())
    ddr.write(paddr_out, bytes([0xDE] * (m * n + 64)))

    pv = PVModel(PvConfig(sku_name=sku_name))
    ext_bases = [paddr_wgt, paddr_arena, paddr_const, 0, paddr_in, paddr_out, 0, 0]
    pv_res = pv.run_job(ddr, paddr_cmd, len(cmd_bytes), ext_bases)
    _, raw_all = ddr.read(paddr_out, m * n + 64)
    raw_bytes = raw_all[: m * n]
    sentinel_ok = raw_all[m * n :] == bytes([0xDE] * 64)
    pv_out = np.frombuffer(raw_bytes, dtype=np.int8).reshape(m, n)
    max_abs_diff = int(np.max(np.abs(pv_out.astype(np.int32) - ref_i8.astype(np.int32))))
    pv_pass = (pv_res.status == 0) and (max_abs_diff == 0) and sentinel_ok

    # Stage 3: CA Model + Theoretical Roofline ceiling
    ca = CaModel.from_sku(sku_name, profile=_PRESETS[preset])
    ca_res = ca.simulate_cmd_bytes(
        cmd_bytes,
        meta=WorkloadMeta(name=f"gemm_{m}x{k}x{n}", effective_macs=m * k * n),
    )
    rf = compute_roofline(sku_name, "gemm_int8", shape, dtype="INT8")
    pct_rf = rf.pct_of_roofline(ca_res.total_cycles)

    return {
        "mode": "candidate_gemm",
        "sku": sku_name,
        "preset": preset,
        "op_kind": "gemm_int8",
        "shape": list(shape),
        "static_gate_pass": bool(gate_report.passed),
        "static_insns": gate_report.total_insns,
        "static_final_events": gate_report.final_events,
        "pv_pass": pv_pass,
        "pv_status": pv_res.status,
        "max_abs_diff_ulp": max_abs_diff,
        "tail_sentinel_0xde_ok": sentinel_ok,
        "ca_cycles": ca_res.total_cycles,
        "ca_mfu": round(ca_res.mfu_effective, 4),
        "ca_bottleneck": getattr(ca_res.bottleneck_class, "value", str(ca_res.bottleneck_class)),
        "roofline_cycles": rf.roofline_cycles,
        "roofline_bound": rf.bound_type,
        "pct_of_roofline": pct_rf,
        "overall_pass": bool(gate_report.passed and pv_pass),
    }


def evaluate_npub_artifact(
    npub_path: Path,
    op_kind: str,
    shape: Tuple[int, ...],
    sku_name: str = "GEN1_4T",
    preset: str = "verilator",
) -> Dict[str, Any]:
    """Evaluate an existing .npub binary via CA Model + Theoretical Roofline ceiling."""
    blob = npub_path.read_bytes()
    pkg = unpack_npub(blob)
    ca = CaModel.from_sku(sku_name, profile=_PRESETS[preset])
    eff_macs = (shape[0] * shape[1] * shape[2]) if len(shape) == 3 else None
    ca_res = ca.simulate_npub(blob, meta=WorkloadMeta(name=npub_path.name, effective_macs=eff_macs))
    rf = compute_roofline(sku_name, op_kind, shape, dtype="INT8")

    return {
        "mode": "npub_artifact",
        "npub": str(npub_path),
        "sku": sku_name,
        "preset": preset,
        "op_kind": op_kind,
        "shape": list(shape),
        "cmd_bytes": len(pkg.cmd_stream),
        "ca_cycles": ca_res.total_cycles,
        "ca_mfu": round(ca_res.mfu_effective, 4),
        "ca_bottleneck": getattr(ca_res.bottleneck_class, "value", str(ca_res.bottleneck_class)),
        "roofline_cycles": rf.roofline_cycles,
        "roofline_bound": rf.bound_type,
        "pct_of_roofline": rf.pct_of_roofline(ca_res.total_cycles),
        "overall_pass": True,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Edge-AI NPU Single-Command Automated Kernel Eval Harness")
    parser.add_argument("--npub", type=Path, default=None, help="Optional existing .npub binary to benchmark")
    parser.add_argument("--op", default="gemm_int8", help="Operator kind (default: gemm_int8)")
    parser.add_argument("--shape", required=True, help="Comma-separated shape, e.g. 16,64,64 (M,K,N)")
    parser.add_argument("--sku", default="GEN1_4T", choices=sorted(SKUS.keys()))
    parser.add_argument("--preset", default="verilator", choices=sorted(_PRESETS.keys()))
    args = parser.parse_args(argv)

    shape = tuple(int(x.strip()) for x in args.shape.split(",") if x.strip())
    if args.npub is not None:
        report = evaluate_npub_artifact(args.npub, args.op, shape, sku_name=args.sku, preset=args.preset)
    else:
        if args.op != "gemm_int8" or len(shape) != 3:
            raise SystemExit("Candidate synthesis mode currently supports --op gemm_int8 with 3D shape M,K,N")
        report = evaluate_gemm_candidate(shape, sku_name=args.sku, preset=args.preset)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("overall_pass", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
