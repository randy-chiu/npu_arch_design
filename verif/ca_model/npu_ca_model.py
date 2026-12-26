"""Cycle-Accurate Performance Model (CA Model) Public Facade — Edge-AI NPU Phase 2A-2.

Design-Doc: verif/ca_model/p1_ca_model_lld.md
Sections: §1.1, §1.2, §2.2, §2.3, §4.2.3, §5.2.2, §5.2.3, §6.2.3, 附录 A
Contracts: arch/configs/npu_sku_params.jsonc, arch/configs/npu_isa_v1.jsonc

Completely independent from verif/pv_model/ (zero imports, zero tensor arithmetic).
Pure Python 3 stdlib only. Supports GEN1_4T (PHYS_K0=8), KV260_ITER1_K2 (PHYS_K0=2),
KV260_ITER3A_K4 (PHYS_K0=4), and GEN2_20T single-core slices via frozen SSOT configs,
with orthogonal `ca_preset` ('asic' | 'verilator' | 'kv260' | 'rtl_cal').
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

from sw.compiler.ir.npu_sku_params import DEFAULT_SKU

from .axi_model import AxiBurst, AxiSubsystemModel, build_axi_bursts, build_axi_bursts_from_spans
from .calibration import (
    calibrate_against_rtl,
    export_chrome_trace,
    verify_dual_config_invariants,
)
from .decoder import (
    DecodedInsn,
    ITER1_19_MNEMONICS,
    P1_FULL_MNEMONICS,
    PHASE2A_24_MNEMONICS,
    decode_cmd_bytes,
    decode_u64,
    unpack_npub_cmd,
)
from .engine import run_simulation
from .l1_model import L1AccessProfile, bank_of, compute_l1_arb_rates, compute_l1_arb_rates_detailed
from .sku_config import (
    AxiMetrics,
    BottleneckClass,
    CA_PRESETS,
    CaDeadlockError,
    CaEventOverflowError,
    CaIllegalInsnError,
    CaL1OobError,
    CaLoopStackError,
    CaModelError,
    CaNpubFormatError,
    CaSimResult,
    CaTelemetrySnapshot,
    CaWatchdogTimeoutError,
    CalibrationReport,
    L1Metrics,
    MicroarchTimingProfile,
    PRESET_ASIC_GEN1_4T,
    PRESET_ITER1_RTL_CALIBRATED,
    PRESET_ITER1_RTL_LEGACY,
    PRESET_ITER1_VERILATOR,
    PRESET_KV260_BOARD,
    PRESET_PHASE2A_RTL_CALIBRATED,
    PipeMetrics,
    RtlPerfSnapshot,
    SkuHardwareConfig,
    WorkloadMeta,
    get_timing_profile,
)


class CaModel:
    """Top-level Cycle-Accurate Performance Model API (per p1_ca_model_lld.md §1.2–§1.3 & Appendix A)."""

    def __init__(
        self,
        sku: SkuHardwareConfig,
        profile: Optional[MicroarchTimingProfile] = None,
    ) -> None:
        self.sku = sku
        self.profile = profile if profile is not None else PRESET_ITER1_VERILATOR

    @classmethod
    def from_sku(
        cls,
        sku_name: str = DEFAULT_SKU,
        profile: Optional[MicroarchTimingProfile] = None,
        *,
        ca_preset: Optional[str] = None,
        phys_k0_override: Optional[int] = None,
    ) -> "CaModel":
        sku = SkuHardwareConfig.from_sku(sku_name, phys_k0_override=phys_k0_override)
        eff_profile = profile
        if eff_profile is None and ca_preset is not None:
            eff_profile = get_timing_profile(ca_preset)
        return cls(sku=sku, profile=eff_profile)

    def simulate_npub(
        self,
        npub_blob: bytes,
        *,
        meta: Optional[WorkloadMeta] = None,
        record_trace: bool = False,
    ) -> CaSimResult:
        _hdr, cmd_bytes = unpack_npub_cmd(npub_blob)
        return self.simulate_cmd_bytes(cmd_bytes, meta=meta, record_trace=record_trace)

    def simulate_cmd_bytes(
        self,
        cmd_bytes: bytes,
        *,
        meta: Optional[WorkloadMeta] = None,
        record_trace: bool = False,
    ) -> CaSimResult:
        insns = decode_cmd_bytes(cmd_bytes, self.profile.isa_subset_mode)
        return run_simulation(insns, self.sku, self.profile, meta=meta, record_trace=record_trace)

    def simulate_insns(
        self,
        insns_u64: Sequence[int],
        *,
        meta: Optional[WorkloadMeta] = None,
        record_trace: bool = False,
    ) -> CaSimResult:
        insns = [
            decode_u64(w, pc, self.profile.isa_subset_mode) for pc, w in enumerate(insns_u64)
        ]
        return run_simulation(insns, self.sku, self.profile, meta=meta, record_trace=record_trace)

    @staticmethod
    def calibrate_against_rtl(
        ca_res: CaSimResult,
        rtl_snap: RtlPerfSnapshot,
        *,
        workload_name: str = "unnamed",
        error_gate: float = 0.15,
    ) -> CalibrationReport:
        return calibrate_against_rtl(
            ca_res, rtl_snap, workload_name=workload_name, error_gate=error_gate
        )

    @staticmethod
    def compare_dual_config(
        cmd_or_npub: bytes,
        *,
        is_npub: bool = True,
        profile_k8: Optional[MicroarchTimingProfile] = None,
        profile_k2: Optional[MicroarchTimingProfile] = None,
        meta: Optional[WorkloadMeta] = None,
    ) -> Dict[str, object]:
        m_k8 = CaModel.from_sku("GEN1_4T", profile=profile_k8 or PRESET_ITER1_VERILATOR)
        m_k2 = CaModel.from_sku("KV260_ITER1_K2", profile=profile_k2 or PRESET_ITER1_VERILATOR)
        if is_npub:
            r_k8 = m_k8.simulate_npub(cmd_or_npub, meta=meta)
            r_k2 = m_k2.simulate_npub(cmd_or_npub, meta=meta)
        else:
            r_k8 = m_k8.simulate_cmd_bytes(cmd_or_npub, meta=meta)
            r_k2 = m_k2.simulate_cmd_bytes(cmd_or_npub, meta=meta)
        return verify_dual_config_invariants(r_k8, r_k2)

    @staticmethod
    def export_chrome_trace(res: CaSimResult, out_path: str | Path) -> None:
        export_chrome_trace(res, out_path)


__all__ = [
    "AxiBurst",
    "AxiMetrics",
    "AxiSubsystemModel",
    "BottleneckClass",
    "CA_PRESETS",
    "CaDeadlockError",
    "CaEventOverflowError",
    "CaIllegalInsnError",
    "CaL1OobError",
    "CaLoopStackError",
    "CaModel",
    "CaModelError",
    "CaNpubFormatError",
    "CaSimResult",
    "CaTelemetrySnapshot",
    "CaWatchdogTimeoutError",
    "CalibrationReport",
    "DecodedInsn",
    "ITER1_19_MNEMONICS",
    "L1AccessProfile",
    "L1Metrics",
    "MicroarchTimingProfile",
    "P1_FULL_MNEMONICS",
    "PHASE2A_24_MNEMONICS",
    "PRESET_ASIC_GEN1_4T",
    "PRESET_ITER1_RTL_CALIBRATED",
    "PRESET_ITER1_RTL_LEGACY",
    "PRESET_ITER1_VERILATOR",
    "PRESET_KV260_BOARD",
    "PRESET_PHASE2A_RTL_CALIBRATED",
    "PipeMetrics",
    "RtlPerfSnapshot",
    "SkuHardwareConfig",
    "WorkloadMeta",
    "bank_of",
    "build_axi_bursts",
    "build_axi_bursts_from_spans",
    "calibrate_against_rtl",
    "compute_l1_arb_rates",
    "compute_l1_arb_rates_detailed",
    "decode_cmd_bytes",
    "decode_u64",
    "export_chrome_trace",
    "get_timing_profile",
    "run_simulation",
    "unpack_npub_cmd",
    "verify_dual_config_invariants",
]
