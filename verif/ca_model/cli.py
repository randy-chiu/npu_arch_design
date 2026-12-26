"""CLI entrypoint for Edge-AI NPU Cycle-Accurate Model (CA Model).

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §6.2.3, §7.1, §7.2, §7.3, §7.4, 附录 A
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Usage:
    python3 -m verif.ca_model.cli --npub model.npub --sku GEN1_4T --preset verilator
    python3 -m verif.ca_model.cli --npub model.npub --sku GEN1_4T --preset asic --telemetry-json
    python3 -m verif.ca_model.cli --npub model.npub --dual-config
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from verif.ca_model.npu_ca_model import (
    CA_PRESETS,
    CaModel,
    PRESET_ITER1_RTL_LEGACY,
    PRESET_PHASE2A_RTL_CALIBRATED,
    RtlPerfSnapshot,
    WorkloadMeta,
)

_PRESETS = {
    **CA_PRESETS,
    "phase2a_rtl": PRESET_PHASE2A_RTL_CALIBRATED,
    "iter1_legacy": PRESET_ITER1_RTL_LEGACY,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Edge-AI NPU Cycle-Accurate Performance Model CLI")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--npub", type=Path, help="Path to .npub binary package")
    src.add_argument("--cmd-bin", type=Path, help="Path to raw 64-bit little-endian command stream")
    parser.add_argument("--sku", default="GEN1_4T", help="SKU name in npu_sku_params.jsonc")
    parser.add_argument("--preset", choices=sorted(_PRESETS.keys()), default="verilator")
    parser.add_argument("--dual-config", action="store_true", help="Compare GEN1_4T vs KV260_ITER1_K2")
    parser.add_argument("--effective-macs", type=int, default=None, help="Optional unpadded workload MAC count")
    parser.add_argument("--trace-out", type=Path, default=None, help="Export Chrome Trace JSON")
    parser.add_argument("--rtl-json", type=Path, default=None, help="Optional RTL PMU snapshot JSON for calibration")
    parser.add_argument("--telemetry-json", action="store_true", help="Append OPT-EVAL-AI-LOOP white-box telemetry block")
    parser.add_argument("--op", default="", help="Optional op_kind for telemetry/Roofline binding")
    parser.add_argument("--shape-key", default="", help="Optional canonical shape_key for telemetry/Roofline binding")
    parser.add_argument("--tactic-id", default="", help="Optional tactic_id for telemetry binding")
    args = parser.parse_args(argv)

    is_npub = args.npub is not None
    blob = (args.npub if is_npub else args.cmd_bin).read_bytes()
    meta = WorkloadMeta(name=(args.npub or args.cmd_bin).name, effective_macs=args.effective_macs)
    prof = _PRESETS[args.preset]

    if args.dual_config:
        cmp_out = CaModel.compare_dual_config(
            blob, is_npub=is_npub, profile_k8=prof, profile_k2=prof, meta=meta
        )
        summary = {
            "all_invariants_passed": cmp_out["all_invariants_passed"],
            "checks": cmp_out["checks"],
            "total_cycle_ratio_k2_over_k8": cmp_out["total_cycle_ratio_k2_over_k8"],
            "mxu_busy_ratio_k2_over_k8": cmp_out["mxu_busy_ratio_k2_over_k8"],
            "GEN1_4T": cmp_out["k8_result"].to_dict(),
            "KV260_ITER1_K2": cmp_out["k2_result"].to_dict(),
        }
        print(json.dumps(summary, indent=2))
        return 0 if cmp_out["all_invariants_passed"] else 1

    model = CaModel.from_sku(args.sku, profile=prof)
    record_trace = args.trace_out is not None
    res = (
        model.simulate_npub(blob, meta=meta, record_trace=record_trace)
        if is_npub
        else model.simulate_cmd_bytes(blob, meta=meta, record_trace=record_trace)
    )
    if args.trace_out is not None:
        CaModel.export_chrome_trace(res, args.trace_out)

    out: dict[str, object] = {"simulation": res.to_dict()}
    if args.telemetry_json:
        rf_res = None
        if args.op and args.shape_key:
            from verif.ca_model.roofline import compute_roofline

            rf_res = compute_roofline(args.sku, args.op, args.shape_key)
        out["telemetry"] = res.to_eval_telemetry(
            rf_res,
            op_kind=args.op,
            shape_key=args.shape_key,
            tactic_id=args.tactic_id,
        ).to_dict()

    if args.rtl_json is not None:
        raw_rtl = json.loads(args.rtl_json.read_text(encoding="utf-8"))
        snap = RtlPerfSnapshot(
            sku_name=raw_rtl.get("sku_name", args.sku),
            phys_k0=int(raw_rtl.get("phys_k0", model.sku.phys_k0)),
            total_cycles=int(raw_rtl["total_cycles"]),
            pipe_busy=tuple(int(x) for x in raw_rtl["pipe_busy"]),
            completion_code=int(raw_rtl.get("completion_code", 0)),
            irq_status=int(raw_rtl.get("irq_status", 1)),
        )
        rep = CaModel.calibrate_against_rtl(res, snap, workload_name=meta.name)
        out["calibration"] = {
            "passed_15pct_gate": rep.passed_15pct_gate,
            "total_cycle_rel_error": rep.total_cycle_rel_error,
            "pipe_norm_errors": rep.pipe_norm_errors,
            "diagnosis_notes": rep.diagnosis_notes,
        }
        print(json.dumps(out, indent=2))
        return 0 if rep.passed_15pct_gate else 1

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
