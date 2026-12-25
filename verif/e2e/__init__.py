"""4.4 Sys & E2E QA: Unified Test Bundle schema, driver robustness, WP-17a & WP-17b KV260 smoke.

Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
Sections: §1.4, §2.1, §4.2, §4.3, §4.4
Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py
"""
from .bundle_schema import (
    BundleManifest,
    build_mlp2_golden_bundle,
    load_and_verify_bundle,
    run_bundle_on_pv,
)

__all__ = [
    "BundleManifest",
    "build_mlp2_golden_bundle",
    "load_and_verify_bundle",
    "run_bundle_on_pv",
]
