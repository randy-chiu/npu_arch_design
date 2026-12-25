#!/usr/bin/env python3
"""WP-17b KV260 Real-Board Smoke & Host C Runtime Acceptance Script (LinuxUioBackend == PVBackend).

Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
Sections: §2.1, §2.3, §4.4, §6.1, §6.2
Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py

Hardware Contract (PM Ruling #15 / #23 P0-6 / fpga/kv260/dts/npu_kv260.dtsi):
  - Global CSU MMIO: /dev/uio0 -> M_AXI_HPM0_FPD 0xA000_0000 (64 KB)
  - IRQ:             GIC SPI 89 level-high (interrupts = <0 89 4>)
  - DMA CMA pool:    /dev/udmabuf0 (64 MiB, sync-mode = <1>, flock exclusive lock)
  - SKU:             KV260_ITER1_K2 (PHYS_K0=2 @ 100 MHz) or KV260_ITER3A_K4 (PHYS_K0=4)

Executes genuine compiled C/C++ Host Runtime CLI (`npu_mlp_smoke`) rather than Python placeholders:
  - On KV260 board (`--backend uio` or `--backend auto` with `/dev/uio0` present):
      1) `npu_mlp_smoke --backend uio --dev /dev/uio0 --probe-only`
      2) `npu_mlp_smoke --backend uio --dev /dev/uio0 --bundle <dir> --out uio_out.bin --verify`
      3) `npu_mlp_smoke --backend pv  --bundle <dir> --out pv_out.bin  --verify`
      4) Asserts `LinuxUioBackend == PVBackend == Python PVModel == Bundle Golden` (0-ULP) + FP64 cosine
  - On development host (`--backend pv` or `--dry-run`):
      1) Validates Test Bundle SHA-256 + `.npub` dual CRC32 + Python `PVModel`
      2) Builds/locates real C `npu_mlp_smoke` and runs `--backend pv --bundle <dir> --verify`
      3) Verifies `Host C Runtime (PVBackend) == Python PVModel == Bundle Golden` + FP64 cosine
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from verif.e2e.bundle_schema import load_and_verify_bundle, run_bundle_on_pv
from verif.kernel_qa.fp64_golden import cosine_similarity_fp64
from verif.pv_model.npu_pv_model import NPU_OK


def _runtime_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _resolve_or_build_smoke_bin(explicit_path: str) -> Optional[pathlib.Path]:
    if explicit_path:
        p = pathlib.Path(explicit_path)
        return p if (p.is_file() and os.access(p, os.X_OK)) else None

    candidates = [
        REPO_ROOT / "build" / "sw_runtime" / "npu_mlp_smoke",
        REPO_ROOT / "build" / "verif_sw_runtime_lib" / "npu_mlp_smoke",
        pathlib.Path("./npu_mlp_smoke"),
    ]
    rt_dir = REPO_ROOT / "sw" / "runtime"
    rt_src_mtime = max(
        (
            p.stat().st_mtime
            for sub in ("core", "hal", "include", "tools")
            if (rt_dir / sub).is_dir()
            for p in (rt_dir / sub).iterdir()
            if p.is_file() and p.suffix in {".c", ".cpp", ".h", ".hpp"}
        ),
        default=0.0,
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            if cand.stat().st_mtime >= rt_src_mtime:
                return cand

    rt_makefile = REPO_ROOT / "sw" / "runtime" / "Makefile"
    if rt_makefile.is_file():
        rt_build = REPO_ROOT / "build" / "verif_sw_runtime_lib"
        subprocess.run(
            ["make", "-C", str(rt_makefile.parent), f"BUILD_DIR={rt_build}", "npu_mlp_smoke"],
            check=True,
            env=_runtime_env(),
        )
        built = rt_build / "npu_mlp_smoke"
        if built.is_file() and os.access(built, os.X_OK):
            return built
    return None


def _run_c_smoke(
    smoke_bin: pathlib.Path,
    backend: str,
    bundle_dir: pathlib.Path,
    out_path: pathlib.Path,
    uio_dev: str = "/dev/uio0",
) -> bytes:
    worker_py = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"
    cmd = [
        str(smoke_bin),
        "--backend",
        backend,
        "--bundle",
        str(bundle_dir),
        "--out",
        str(out_path),
        "--verify",
    ]
    if backend == "uio":
        cmd.extend(["--dev", uio_dev])
    elif backend == "pv":
        if worker_py.is_file():
            cmd.extend(["--worker", str(worker_py), "--python", sys.executable])

    proc = subprocess.run(cmd, capture_output=True, text=True, env=_runtime_env())
    if proc.returncode != 0:
        sys.stderr.write(f"[FAIL] npu_mlp_smoke --backend {backend} exited {proc.returncode}:\n")
        if proc.stdout:
            sys.stderr.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        raise RuntimeError(f"npu_mlp_smoke({backend}) failed with rc={proc.returncode}")
    if proc.stdout.strip():
        print(proc.stdout.strip())
    return out_path.read_bytes()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WP-17b KV260 Real-Board & Host C Runtime Bit-Exact Acceptance")
    parser.add_argument("--bundle", required=True, help="Path to unified Test Bundle directory")
    parser.add_argument(
        "--backend",
        choices=["auto", "uio", "pv"],
        default="auto",
        help="Execution backend: 'uio' (KV260 board), 'pv' (Host C PVBackend), or 'auto' (default)",
    )
    parser.add_argument("--uio-dev", default="/dev/uio0", help="UIO device path (default: /dev/uio0)")
    parser.add_argument("--smoke-bin", default="", help="Optional path to built npu_mlp_smoke C/C++ binary")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate bundle + Python PVModel + Host C npu_mlp_smoke (--backend pv) without requiring /dev/uio0",
    )
    args = parser.parse_args(argv)

    bundle_dir = pathlib.Path(args.bundle).resolve()
    bundle = load_and_verify_bundle(bundle_dir)
    bid = bundle.manifest["bundle_id"]

    # 1. Reference Python PVModel verification
    pv_res, py_pv_out = run_bundle_on_pv(bundle)
    if pv_res.status != NPU_OK or py_pv_out != bundle.expected_output_bytes:
        print(f"[FAIL] Python PVModel mismatch on bundle {bid}", file=sys.stderr)
        return 1
    pv_sha = hashlib.sha256(py_pv_out).hexdigest()
    print(f"[OK] Bundle & Python PVModel verified: bundle={bid} sha256={pv_sha}")

    # 2. Locate or compile real C/C++ Host Runtime CLI (`npu_mlp_smoke`)
    smoke_bin = _resolve_or_build_smoke_bin(args.smoke_bin)
    if smoke_bin is None:
        print("[ERR] Could not locate or build npu_mlp_smoke; pass --smoke-bin <path>.", file=sys.stderr)
        return 2

    out_meta = bundle.manifest["outputs"][0]
    scale = float(out_meta["scale"])
    zp = int(out_meta.get("zero_point", 0))
    min_cos = float(bundle.manifest["acceptance"]["fp64_min_cosine"])

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        # Always run real Host C Runtime PVBackend (`npu_mlp_smoke --backend pv`)
        c_pv_out = _run_c_smoke(smoke_bin, "pv", bundle_dir, td_p / "c_pv_out.bin")
        if c_pv_out != py_pv_out:
            print(f"[FAIL] Host C Runtime PVBackend != Python PVModel on {bid}", file=sys.stderr)
            return 1

        deq_pv = [(float((b - 256 if b >= 128 else b) - zp)) * scale for b in c_pv_out]
        cos_pv = cosine_similarity_fp64(bundle.fp64_ref_values, deq_pv)
        if cos_pv < min_cos:
            print(f"[FAIL] FP64 cosine {cos_pv:.6f} < {min_cos:.6f} on {bid}", file=sys.stderr)
            return 1
        print(f"[OK] Host C Runtime (PVBackend) 0-ULP Bit-Exact & FP64 cosine={cos_pv:.6f} >= {min_cos:.4f}")

        if args.dry_run or args.backend == "pv":
            mode = "--dry-run" if args.dry_run else "--backend pv"
            print(f"[PASS] WP-17b Host C Runtime acceptance verified ({mode}, smoke_bin={smoke_bin}).")
            return 0

        if not os.path.exists(args.uio_dev):
            if args.backend == "uio":
                print(f"[ERR] UIO device {args.uio_dev} not found on this host.", file=sys.stderr)
                return 2
            print(f"[SKIP-BOARD] {args.uio_dev} not present on dev host; Host C PVBackend verified 0-ULP.")
            return 0

        # 3. Live KV260 FPGA Board Execution via `npu_mlp_smoke --backend uio`
        t0 = time.monotonic()
        probe = subprocess.run(
            [str(smoke_bin), "--backend", "uio", "--dev", args.uio_dev, "--probe-only"],
            capture_output=True,
            text=True,
            env=_runtime_env(),
        )
        if probe.returncode != 0:
            print(f"[FAIL] KV260 CSU probe failed on {args.uio_dev}:\n{probe.stderr}", file=sys.stderr)
            return 1
        print(probe.stdout.strip())

        uio_out = _run_c_smoke(smoke_bin, "uio", bundle_dir, td_p / "c_uio_out.bin", uio_dev=args.uio_dev)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if uio_out != c_pv_out:
            print(f"[FAIL] KV260 LinuxUioBackend != Host C PVBackend on {bid}!", file=sys.stderr)
            return 1

        uio_sha = hashlib.sha256(uio_out).hexdigest()
        print(
            f"[PASS] WP-17b KV260 Board Acceptance: LinuxUioBackend == PVBackend == Golden "
            f"(0-ULP, sha256={uio_sha}, cosine={cos_pv:.6f}, elapsed={elapsed_ms:.2f}ms)"
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
