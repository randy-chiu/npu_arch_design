#!/usr/bin/env python3
"""Deterministic generator & integrity checker for standard on-disk E2E `.onnx` + `calib.json` fixtures.

Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
Sections: §1.4, §2.1, §4.3, §4.4
Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py

Produces git-tracked, human-inspectable binary `.onnx` models and multi-sample calibration JSON files
under `verif/e2e/fixtures/` for genuine CLI -> `.npub` -> Host C Runtime -> Verilator RTL / KV260 testing:
  1) mlp2_16x64x64_res.onnx       + mlp2_16x64x64_res_calib.json   (aligned 2-Layer MLP: (M,K,N)=(16,64,64)->(16,64,64)+Res)
  2) mlp2_13x48x48_tail.onnx      + mlp2_13x48x48_tail_calib.json  (non-aligned tail MLP: (M,K,N)=(13,48,32)->(13,32,48)+Res)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx, decode_onnx_file

FIXTURES_DIR = pathlib.Path(__file__).resolve().parent

FIXTURE_SPECS: List[Tuple[str, int, int, int, int, int]] = [
    # (stem, M, K1/d_in, N1/d_hid, N2/d_out, base_seed)
    ("mlp2_16x64x64_res", 16, 64, 64, 64, 202601),
    ("mlp2_13x48x48_tail", 13, 48, 32, 48, 202602),
]


def det_floats(count: int, seed: int, scale: float = 0.08) -> List[float]:
    """Deterministic platform-independent LCG float sequence rounded to 6 decimals."""
    out: List[float] = []
    x = seed & 0x7FFF_FFFF
    for _ in range(count):
        x = (1103515245 * x + 12345) & 0x7FFF_FFFF
        val = (((x % 2001) - 1000) / 1000.0) * scale
        out.append(round(val, 6))
    return out


def build_fixture_payloads(
    stem: str,
    m: int,
    d_in: int,
    d_hid: int,
    d_out: int,
    base_seed: int,
    num_calib_samples: int = 4,
) -> Tuple[bytes, str]:
    w1 = det_floats(d_in * d_hid, base_seed + 11, scale=0.10)
    b1 = det_floats(d_hid, base_seed + 12, scale=0.05)
    w2 = det_floats(d_hid * d_out, base_seed + 13, scale=0.10)
    b2 = det_floats(d_out, base_seed + 14, scale=0.05)

    onnx_bytes = build_mlp_2layer_onnx(
        m,
        d_in,
        d_hid,
        d_out,
        w1,
        b1,
        w2,
        b2,
        residual=True,
        post_res_relu=False,
        trans_b=True,
        model_name=stem,
    )

    calib_samples: List[Dict[str, Any]] = []
    for s_idx in range(num_calib_samples):
        # Slightly varied amplitude across calibration batches to exercise MSE/Percentile calibrators
        amp = 0.85 + 0.10 * s_idx
        x_sample = det_floats(m * d_in, base_seed + 100 + s_idx, scale=amp)
        calib_samples.append({"X": x_sample})

    sample_lines = [
        "  " + json.dumps(sample, separators=(", ", ": ")) for sample in calib_samples
    ]
    calib_text = "[\n" + ",\n".join(sample_lines) + "\n]\n"
    return onnx_bytes, calib_text


def generate_all(out_dir: pathlib.Path = FIXTURES_DIR) -> Dict[str, Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Dict[str, Any]] = {}
    for stem, m, di, dh, do, seed in FIXTURE_SPECS:
        onnx_b, calib_txt = build_fixture_payloads(stem, m, di, dh, do, seed)
        onnx_p = out_dir / f"{stem}.onnx"
        calib_p = out_dir / f"{stem}_calib.json"
        onnx_p.write_bytes(onnx_b)
        calib_p.write_text(calib_txt, encoding="utf-8")
        # Validate freshly written .onnx decodes cleanly as standard ONNX ModelProto
        model = decode_onnx_file(str(onnx_p))
        summary[stem] = {
            "onnx_path": str(onnx_p),
            "onnx_bytes": len(onnx_b),
            "onnx_sha256": hashlib.sha256(onnx_b).hexdigest(),
            "calib_path": str(calib_p),
            "calib_bytes": len(calib_txt.encode("utf-8")),
            "graph_name": model.graph.name,
            "nodes": [n.op_type for n in model.graph.nodes],
            "input_shape": model.graph.inputs[0].dims,
            "output_shape": model.graph.outputs[0].dims,
        }
    return summary


def verify_all(out_dir: pathlib.Path = FIXTURES_DIR) -> None:
    for stem, m, di, dh, do, seed in FIXTURE_SPECS:
        exp_onnx, exp_calib = build_fixture_payloads(stem, m, di, dh, do, seed)
        onnx_p = out_dir / f"{stem}.onnx"
        calib_p = out_dir / f"{stem}_calib.json"
        if not onnx_p.is_file() or not calib_p.is_file():
            raise FileNotFoundError(f"Missing fixture file for {stem} in {out_dir}")
        if onnx_p.read_bytes() != exp_onnx:
            raise ValueError(f"Fixture {onnx_p} bytes drifted from deterministic generator")
        if calib_p.read_text(encoding="utf-8") != exp_calib:
            raise ValueError(f"Fixture {calib_p} text drifted from deterministic generator")
        model = decode_onnx_file(str(onnx_p))
        if model.graph.inputs[0].dims != [m, di] or model.graph.outputs[0].dims != [m, do]:
            raise ValueError(f"Decoded ONNX shape mismatch on {onnx_p}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify standard E2E .onnx + calib.json fixtures")
    parser.add_argument("--verify", action="store_true", help="Verify on-disk fixtures match deterministic spec")
    args = parser.parse_args()
    if args.verify:
        verify_all(FIXTURES_DIR)
        print(f"[OK] Verified {len(FIXTURE_SPECS)} E2E .onnx + calib.json fixtures in {FIXTURES_DIR}")
        return 0
    summary = generate_all(FIXTURES_DIR)
    for stem, meta in summary.items():
        print(
            f"[GEN] {stem}: onnx={meta['onnx_bytes']}B (sha256={meta['onnx_sha256'][:16]}...), "
            f"calib={meta['calib_bytes']}B, nodes={meta['nodes']}, "
            f"in={meta['input_shape']} -> out={meta['output_shape']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
