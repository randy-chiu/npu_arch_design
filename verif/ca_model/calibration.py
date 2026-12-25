"""RTL Calibration Interface (CSU_PERF_*), Dual-Config Invariant Checker & Chrome Trace Export.

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §6.1, §6.2, §6.3, 附录 A, 附录 C
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .sku_config import (
    CaSimResult,
    CalibrationReport,
    MicroarchTimingProfile,
    PRESET_ITER1_VERILATOR,
    RtlPerfSnapshot,
    SkuHardwareConfig,
    WorkloadMeta,
)

_PIPE_NAMES = ("TMA_LD", "TMA_ST", "MXU", "PPU", "VEC")


def calibrate_against_rtl(
    ca_res: CaSimResult,
    rtl_snap: RtlPerfSnapshot,
    *,
    workload_name: str = "unnamed",
    error_gate: float = 0.15,
) -> CalibrationReport:
    """Compare CA Model predictions against RTL CSU_PERF_CYCLE and CSU_PERF_PIPE_BUSY0..4."""
    rtl_tot = max(1, rtl_snap.total_cycles)
    tot_err = abs(ca_res.total_cycles - rtl_snap.total_cycles) / rtl_tot

    norm_errs: List[float] = []
    rel_errs: List[Optional[float]] = []
    notes: List[str] = []

    if ca_res.phys_k0 != rtl_snap.phys_k0:
        notes.append(
            f"CONFIG_MISMATCH: CA phys_k0={ca_res.phys_k0} != RTL phys_k0={rtl_snap.phys_k0}"
        )

    for idx, pname in enumerate(_PIPE_NAMES):
        ca_p = ca_res.pipe_busy[idx]
        rtl_p = rtl_snap.pipe_busy[idx]
        n_err = abs(ca_p - rtl_p) / rtl_tot
        norm_errs.append(n_err)
        if rtl_p > 0:
            r_err = abs(ca_p - rtl_p) / rtl_p
            rel_errs.append(r_err)
        else:
            rel_errs.append(None)
        if n_err > 0.10:
            direction = "over-predicted" if ca_p > rtl_p else "under-predicted"
            notes.append(
                f"PIPE_{pname}: {direction} by {n_err * 100:.1f}% of total cycles "
                f"(CA={ca_p}, RTL={rtl_p})"
            )

    if tot_err >= error_gate:
        direction = "higher" if ca_res.total_cycles > rtl_snap.total_cycles else "lower"
        notes.append(
            f"GATE_FAIL: total cycle error {tot_err * 100:.2f}% >= {error_gate * 100:.1f}% "
            f"(CA={ca_res.total_cycles} is {direction} than RTL={rtl_snap.total_cycles})"
        )
    else:
        notes.append(
            f"GATE_PASS: total cycle error {tot_err * 100:.2f}% < {error_gate * 100:.1f}% "
            f"(CA={ca_res.total_cycles}, RTL={rtl_snap.total_cycles}, bottleneck={ca_res.bottleneck_class.value})"
        )

    return CalibrationReport(
        workload_name=workload_name,
        sku_name=ca_res.sku_name,
        phys_k0=ca_res.phys_k0,
        ca_total_cycles=ca_res.total_cycles,
        rtl_total_cycles=rtl_snap.total_cycles,
        total_cycle_rel_error=tot_err,
        passed_15pct_gate=(tot_err < error_gate and ca_res.phys_k0 == rtl_snap.phys_k0),
        pipe_ca_busy=ca_res.pipe_busy,
        pipe_rtl_busy=rtl_snap.pipe_busy,
        pipe_norm_errors=(
            norm_errs[0],
            norm_errs[1],
            norm_errs[2],
            norm_errs[3],
            norm_errs[4],
        ),
        pipe_rel_errors=tuple(rel_errs),
        diagnosis_notes=tuple(notes),
    )


def verify_dual_config_invariants(res_k8: CaSimResult, res_k2: CaSimResult) -> Dict[str, object]:
    """Verify §6.2.1 binary-compatibility and scaling invariants between GEN1_4T (K8) and KV260_ITER1_K2 (K2)."""
    checks: Dict[str, bool] = {
        "dynamic_insn_equal": res_k8.dynamic_insn_count == res_k2.dynamic_insn_count,
        "l1_read_lines_equal": res_k8.l1.total_read_lines == res_k2.l1.total_read_lines,
        "l1_write_lines_equal": res_k8.l1.total_write_lines == res_k2.l1.total_write_lines,
        "axi_read_bytes_equal": res_k8.axi.read_bytes == res_k2.axi.read_bytes,
        "axi_write_bytes_equal": res_k8.axi.write_bytes == res_k2.axi.write_bytes,
        "hw_macs_equal": res_k8.hw_macs == res_k2.hw_macs,
        "completion_code_equal": res_k8.completion_code == res_k2.completion_code,
        "k2_cycles_ge_k8": res_k2.total_cycles >= res_k8.total_cycles,
    }
    cycle_ratio = res_k2.total_cycles / max(1, res_k8.total_cycles)
    mxu_ratio = (
        res_k2.pipe_busy[2] / res_k8.pipe_busy[2]
        if res_k8.pipe_busy[2] > 0
        else 1.0
    )
    return {
        "all_invariants_passed": all(checks.values()),
        "checks": checks,
        "total_cycle_ratio_k2_over_k8": cycle_ratio,
        "mxu_busy_ratio_k2_over_k8": mxu_ratio,
        "k8_result": res_k8,
        "k2_result": res_k2,
    }


def export_chrome_trace(res: CaSimResult, out_path: str | Path) -> None:
    """Write Chrome Tracing / Perfetto JSON with 5-pipe metadata and recorded spans."""
    meta_events: List[Dict[str, object]] = [
        {"name": "process_name", "ph": "M", "pid": 0, "args": {"name": f"NPU ({res.sku_name}, PHYS_K0={res.phys_k0})"}},
    ]
    for idx, pname in enumerate(_PIPE_NAMES):
        meta_events.append(
            {"name": "thread_name", "ph": "M", "pid": 0, "tid": idx + 1, "args": {"name": pname}}
        )
    payload = {
        "displayTimeUnit": "ns",
        "traceEvents": meta_events + list(res.trace_events),
    }
    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
