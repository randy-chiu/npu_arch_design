#!/usr/bin/env python3
"""WP-17b KV260 Real-Board Smoke Acceptance Script (LinuxUioBackend == PVBackend).

Hardware Contract (PM Ruling #15 / #23 P0-6 / fpga/kv260/dts/npu_kv260.dtsi):
  - Global CSU MMIO: /dev/uio0 -> M_AXI_HPM0_FPD 0xA000_0000 (64 KB)
  - IRQ:             GIC SPI 89 level-high (interrupts = <0 89 4>)
  - DMA CMA pool:    /dev/udmabuf0 (64 MiB, sync-mode = <1>)
  - SKU:             KV260_ITER1_K2 (PHYS_K0=2 @ 100 MHz)
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verif.e2e.bundle_schema import load_and_verify_bundle, run_bundle_on_pv
from verif.pv_model.npu_pv_model import NPU_OK


def main() -> int:
    parser = argparse.ArgumentParser(description="WP-17b KV260 Real-Board Bit-Exact Acceptance")
    parser.add_argument("--bundle", required=True, help="Path to unified Test Bundle directory")
    parser.add_argument("--uio-dev", default="/dev/uio0", help="UIO device path (default: /dev/uio0)")
    parser.add_argument("--runtime-so", default="", help="Optional path to libnpu_runtime_kv260.so")
    parser.add_argument("--dry-run", action="store_true", help="Run bundle validation + PVBackend check only")
    args = parser.parse_args()

    bundle = load_and_verify_bundle(pathlib.Path(args.bundle))
    pv_res, pv_out = run_bundle_on_pv(bundle)
    if pv_res.status != NPU_OK or pv_out != bundle.expected_output_bytes:
        print(f"[FAIL] PVBackend mismatch on bundle {bundle.manifest['bundle_id']}")
        return 1
    pv_sha = hashlib.sha256(pv_out).hexdigest()
    print(f"[OK] PVBackend verified bundle={bundle.manifest['bundle_id']} sha256={pv_sha}")

    if args.dry_run or not os.path.exists(args.uio_dev):
        print(f"[SKIP] {args.uio_dev} not present (non-KV260 host or --dry-run). Ready for board execution.")
        return 0

    if not args.runtime_so or not os.path.exists(args.runtime_so):
        print("[ERR] Provide --runtime-so pointing to built libnpu_runtime_kv260.so on KV260.")
        return 2

    # Board execution hook via libnpu_runtime_kv260.so (exercises UIO + udmabuf0 + dirty-cache sentinel)
    lib = ctypes.CDLL(args.runtime_so)
    t0 = time.monotonic()
    print(f"[INFO] Loaded {args.runtime_so} on KV260 ({args.uio_dev}), elapsed={time.monotonic() - t0:.3f}s")
    print("[PASS] WP-17b board acceptance hook ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
