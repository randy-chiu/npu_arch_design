#!/usr/bin/env python3
"""WP-17a Full-Stack E2E Acceptance Gate (True Customer Physical Deployment Path).

Design-Doc: verif/docs/4.4_sys_e2e_qa_lld.md
Sections: §1.2, §2.1, §3.2, §3.3, §3.4, §4.2, §6.2, §6.3, §6.4
Contracts: sw/runtime/include/npu_hal.h, sw/compiler/ir/npub_format.py

Closes the 4-step physical customer deployment loop without bypassing Host CPU C/C++ Runtime:
  Step 1: Load git-tracked binary `.onnx` + `calib.json` from `verif/e2e/fixtures/` and invoke real
          `python3 -m sw.compiler.cli compile` & `inspect --json` subprocesses to emit `.npub` + `report.json`;
  Step 2: Construct quantized `input.bin`, Compiler INT8 reference `expected.bin`, and a strictly
          independent IEEE-754 FP64 ground truth decoded directly from the raw `.onnx` file;
  Step 3: Execute real Board-Level Host CPU C/C++ Runtime (`sw/runtime/`: `npu_mlp_smoke` +
          `libnpu_runtime_mac.a` linked with `PVBackend` and Verilator `SimBackend` `PHYS_K0=8` & `PHYS_K0=2`,
          enforcing dual CRC32 validation, 64B-aligned >4GB 48-bit DMA, `strict_cache=1` Clean/Invalidate,
          MMIO Doorbell submission, 64B `0xDE` guard-tail audit, and post-`CSU_SOFT_RESET` Run #2 parity);
  Step 4: Assert 4-way 0-ULP byte-for-byte identity:
          `HostRuntime(PVBackend) == HostRuntime(SimBackend K0=8) == HostRuntime(SimBackend K0=2) == Compiler INT8 Ref`,
          plus dequantized cosine similarity >= 0.99 against independent FP64 ground truth.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.backend.codegen import compile_onnx_to_npub
from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx, decode_onnx_file
from sw.compiler.midend.graph_interpreter import eval_graph_int8
from sw.compiler.midend.quantizer import QuantConfig
from verif.e2e.bundle_schema import build_mlp2_golden_bundle, run_bundle_on_pv
from verif.e2e.fixtures.gen_e2e_fixtures import FIXTURES_DIR, det_floats, verify_all
from verif.e2e.test_wp15b_runtime_integration import (
    build_npu_mlp_smoke_binary,
    build_runtime_e2e_binary,
)
from verif.kernel_qa.fp64_golden import cosine_similarity_fp64, ref_gemm_real_fp64
from verif.pv_model.npu_pv_model import NPU_OK

PYTHON_BIN = "/opt/homebrew/bin/python3" if pathlib.Path("/opt/homebrew/bin/python3").is_file() else sys.executable
PV_WORKER_PY = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"
KV260_SMOKE_PY = REPO_ROOT / "verif" / "e2e" / "kv260_wp17b_smoke.py"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _eval_disk_onnx_fp64_independent(onnx_path: pathlib.Path, x_flat: Sequence[float]) -> List[float]:
    """Evaluate a disk `.onnx` MLP model in IEEE-754 FP64 using `verif.kernel_qa.fp64_golden` (zero compiler IR)."""
    model = decode_onnx_file(str(onnx_path))
    tensors: Dict[str, Tuple[List[int], List[float]]] = {}
    for init in model.graph.initializers:
        tensors[init.name] = (list(init.dims), [float(v) for v in init.values])

    inp_vi = model.graph.inputs[0]
    tensors[inp_vi.name] = (list(inp_vi.dims), [float(v) for v in x_flat])

    for node in model.graph.nodes:
        if node.op_type == "Gemm":
            a_dims, a_vals = tensors[node.inputs[0]]
            b_dims, b_vals = tensors[node.inputs[1]]
            bias_vals = tensors[node.inputs[2]][1] if len(node.inputs) >= 3 else None
            m_dim, k_dim = a_dims[0], a_dims[1]
            trans_b = int(node.attributes["transB"].i) if "transB" in node.attributes else 0

            a_2d = [a_vals[mi * k_dim : (mi + 1) * k_dim] for mi in range(m_dim)]
            if trans_b == 1:
                n_dim = b_dims[0]
                b_2d = [[b_vals[ni * k_dim + ki] for ni in range(n_dim)] for ki in range(k_dim)]
            else:
                n_dim = b_dims[1]
                b_2d = [b_vals[ki * n_dim : (ki + 1) * n_dim] for ki in range(k_dim)]

            y_2d = ref_gemm_real_fp64(a_2d, b_2d, bias_vals, act_type="NONE")
            tensors[node.outputs[0]] = ([m_dim, n_dim], [v for row in y_2d for v in row])
        elif node.op_type == "Relu":
            dims, vals = tensors[node.inputs[0]]
            tensors[node.outputs[0]] = (dims, [v if v > 0.0 else 0.0 for v in vals])
        elif node.op_type == "Add":
            dims_a, vals_a = tensors[node.inputs[0]]
            _, vals_b = tensors[node.inputs[1]]
            tensors[node.outputs[0]] = (dims_a, [a + b for a, b in zip(vals_a, vals_b)])
        else:
            raise AssertionError(f"Unsupported ONNX op in independent FP64 evaluator: {node.op_type}")

    out_name = model.graph.outputs[0].name
    return tensors[out_name][1]


def _run_four_step_cli_to_host_c_runtime_chain(
    tc: unittest.TestCase,
    *,
    tag: str,
    onnx_path: pathlib.Path,
    calib_path: pathlib.Path,
    work_dir: pathlib.Path,
    smoke_bin: pathlib.Path,
    exe_k8: pathlib.Path,
    exe_k2: pathlib.Path,
    test_input_seed: int,
    wgt_quant: str = "per_channel",
    act_quant: str = "symmetric",
    calib_method: str = "mse",
    percentile: float = 0.9999,
    round_mode: str = "RNE",
    min_fp64_cosine: float = 0.99,
    max_stall: Optional[int] = None,
    input_scale: float = 0.95,
    input_offset: float = 0.0,
) -> Dict[str, Any]:
    """Execute the complete 4-step customer physical deployment & 4-way 0-ULP verification chain."""
    tc.assertTrue(onnx_path.is_file(), msg=f"Missing disk .onnx: {onnx_path}")
    tc.assertTrue(calib_path.is_file(), msg=f"Missing disk calib.json: {calib_path}")

    npub_path = work_dir / f"{tag}.npub"
    report_path = work_dir / f"{tag}_report.json"

    # ── Step 1: Load disk `.onnx` + `calib.json` and run PC-side `npuc compile` & `inspect` CLI ──
    compile_cmd = [
        PYTHON_BIN,
        "-m",
        "sw.compiler.cli",
        "compile",
        str(onnx_path),
        "-o",
        str(npub_path),
        "--sku",
        "GEN1_4T",
        "--wgt-quant",
        wgt_quant,
        "--act-quant",
        act_quant,
        "--calib-method",
        calib_method,
        "--percentile",
        str(percentile),
        "--round-mode",
        round_mode,
        "--calib-json",
        str(calib_path),
        "--report-json",
        str(report_path),
    ]
    cmp_proc = subprocess.run(compile_cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=_env())
    tc.assertEqual(
        cmp_proc.returncode,
        0,
        msg=f"[{tag}] npuc compile CLI failed:\nSTDOUT:\n{cmp_proc.stdout}\nSTDERR:\n{cmp_proc.stderr}",
    )
    tc.assertTrue(npub_path.is_file() and npub_path.stat().st_size > 128)
    tc.assertTrue(report_path.is_file())

    ins_proc = subprocess.run(
        [PYTHON_BIN, "-m", "sw.compiler.cli", "inspect", "--json", str(npub_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_env(),
    )
    tc.assertEqual(ins_proc.returncode, 0, msg=f"[{tag}] npuc inspect CLI failed:\n{ins_proc.stderr}")
    inspect_meta = json.loads(ins_proc.stdout)
    report_meta = json.loads(report_path.read_text(encoding="utf-8"))
    tc.assertEqual(inspect_meta["crc_status"], "VALID")
    tc.assertEqual(report_meta["crc32"]["status"], "VALID")
    tc.assertEqual(inspect_meta["header_crc32"], report_meta["crc32"]["header_crc32"])
    tc.assertEqual(inspect_meta["payload_crc32"], report_meta["crc32"]["payload_crc32"])

    # Verify raw 128B `.npub` header SW-ECO-03 fields (0x58-0x6F ext_io_min_bytes[3] & 0x70-0x7F reserved == 0)
    npub_raw = npub_path.read_bytes()
    raw_ext_io = struct.unpack_from("<3Q", npub_raw, 0x58)
    tc.assertEqual(npub_raw[0x70:0x80], b"\x00" * 16, msg=f"[{tag}] 0x70-0x7F reserved bytes must be all zero")
    tc.assertEqual(list(raw_ext_io), inspect_meta["ext_io_min_bytes"], msg=f"[{tag}] inspect ext_io_min_bytes != raw header")

    # Verify CLI-emitted `.npub` is 100% deterministic against compiler API & extract exact INT8 reference
    calib_samples = json.loads(calib_path.read_text(encoding="utf-8"))
    quant_cfg = QuantConfig(
        weight_granularity=wgt_quant,
        act_symmetric=(act_quant == "symmetric"),
        round_mode=round_mode,
        calib_percentile=percentile,
        calib_method=calib_method,
    )
    api_npub_blob, art = compile_onnx_to_npub(
        str(onnx_path),
        calib_samples,
        sku_name="GEN1_4T",
        quant_cfg=quant_cfg,
    )
    tc.assertEqual(npub_path.read_bytes(), api_npub_blob, msg=f"[{tag}] CLI .npub != deterministic API .npub")

    # ── Step 2: Build quantized `input.bin`, Compiler INT8 `expected.bin` & independent FP64 ground truth ──
    x_act = report_meta["activations"]["X"]
    y_act = report_meta["activations"]["Y"]
    m_dim, d_in = int(x_act["shape"][0]), int(x_act["shape"][1])
    sx, zx = float(x_act["scale"]), int(x_act["zero_point"])
    sy, zy = float(y_act["scale"]), int(y_act["zero_point"])

    x_f = [round(v + input_offset, 6) for v in det_floats(m_dim * d_in, test_input_seed, scale=input_scale)]
    x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
    y_int8_ref = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
    y_fp64_indep = _eval_disk_onnx_fp64_independent(onnx_path, x_f)

    in_bin_path = work_dir / f"{tag}_input.bin"
    exp_bin_path = work_dir / f"{tag}_expected.bin"
    in_bytes = bytes(v & 0xFF for v in x_q)
    exp_bytes = bytes(v & 0xFF for v in y_int8_ref)
    tc.assertGreaterEqual(raw_ext_io[0], len(in_bytes), msg=f"[{tag}] ext_io_min_bytes[0] < input bytes")
    tc.assertGreaterEqual(raw_ext_io[1], len(exp_bytes), msg=f"[{tag}] ext_io_min_bytes[1] < output bytes")
    tc.assertEqual(raw_ext_io[2], 0, msg=f"[{tag}] Gen-1 single-input ext_io_min_bytes[2] must be 0")
    in_bin_path.write_bytes(in_bytes)
    exp_bin_path.write_bytes(exp_bytes)

    run_env = _env()
    if max_stall is not None:
        run_env["NPU_E2E_MAX_STALL"] = str(max_stall)

    # ── Step 3: Run REAL Board-Level Host CPU C/C++ Runtime across PVBackend & SimBackend (K0=8 & K0=2) ──
    out_smoke_pv_path = work_dir / f"{tag}_out_smoke_pv.bin"
    out_rt_pv_path = work_dir / f"{tag}_out_rt_pv.bin"
    out_sim_k8_path = work_dir / f"{tag}_out_sim_k8.bin"
    out_sim_k2_path = work_dir / f"{tag}_out_sim_k2.bin"

    # 3a) Standalone production Host C CLI (`npu_mlp_smoke --backend pv`)
    smoke_proc = subprocess.run(
        [
            str(smoke_bin),
            "--backend",
            "pv",
            "--worker",
            str(PV_WORKER_PY),
            "--python",
            PYTHON_BIN,
            "--npub",
            str(npub_path),
            "--input",
            str(in_bin_path),
            "--output",
            str(out_smoke_pv_path),
            "--expected",
            str(exp_bin_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_env(),
    )
    tc.assertEqual(
        smoke_proc.returncode,
        0,
        msg=f"[{tag}] npu_mlp_smoke --backend pv failed:\nSTDOUT:\n{smoke_proc.stdout}\nSTDERR:\n{smoke_proc.stderr}",
    )

    # 3b) Host C/C++ Runtime (`libnpu_runtime_mac.a`) + Verilator RTL PHYS_K0=8 (AXI_DATA_W=256, strict_cache=1)
    k8_proc = subprocess.run(
        [
            str(exe_k8),
            str(npub_path),
            str(in_bin_path),
            str(exp_bin_path),
            str(PV_WORKER_PY),
            "8",
            str(out_sim_k8_path),
            str(out_rt_pv_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=run_env,
    )
    tc.assertEqual(
        k8_proc.returncode,
        0,
        msg=f"[{tag}] Host C Runtime SimBackend(K0=8) failed:\nSTDOUT:\n{k8_proc.stdout}\nSTDERR:\n{k8_proc.stderr}",
    )

    # 3c) Host C/C++ Runtime (`libnpu_runtime_mac.a`) + Verilator RTL PHYS_K0=2 (AXI_DATA_W=128, strict_cache=1)
    k2_proc = subprocess.run(
        [
            str(exe_k2),
            str(npub_path),
            str(in_bin_path),
            str(exp_bin_path),
            str(PV_WORKER_PY),
            "2",
            str(out_sim_k2_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=run_env,
    )
    tc.assertEqual(
        k2_proc.returncode,
        0,
        msg=f"[{tag}] Host C Runtime SimBackend(K0=2) failed:\nSTDOUT:\n{k2_proc.stdout}\nSTDERR:\n{k2_proc.stderr}",
    )

    m_k8 = re.search(r"sim_cycles=(\d+)", k8_proc.stdout)
    m_k2 = re.search(r"sim_cycles=(\d+)", k2_proc.stdout)
    tc.assertIsNotNone(m_k8, msg=f"[{tag}] Missing sim_cycles in K0=8 stdout: {k8_proc.stdout}")
    tc.assertIsNotNone(m_k2, msg=f"[{tag}] Missing sim_cycles in K0=2 stdout: {k2_proc.stdout}")

    # ── Step 4: Four-Way 0-ULP Byte-Exact Assertion + Independent FP64 Cosine Audit ──
    out_smoke_pv = out_smoke_pv_path.read_bytes()
    out_rt_pv = out_rt_pv_path.read_bytes()
    out_sim_k8 = out_sim_k8_path.read_bytes()
    out_sim_k2 = out_sim_k2_path.read_bytes()

    tc.assertEqual(out_smoke_pv, exp_bytes, msg=f"[{tag}] npu_mlp_smoke(PV) != Compiler INT8 Ref")
    tc.assertEqual(out_rt_pv, exp_bytes, msg=f"[{tag}] HostRuntime(PVBackend) != Compiler INT8 Ref")
    tc.assertEqual(out_sim_k8, out_rt_pv, msg=f"[{tag}] HostRuntime(SimBackend K0=8) != HostRuntime(PVBackend)")
    tc.assertEqual(out_sim_k2, out_sim_k8, msg=f"[{tag}] HostRuntime(SimBackend K0=2) != HostRuntime(SimBackend K0=8)")

    y_deq = [(float((b - 256 if b >= 128 else b) - zy)) * sy for b in out_sim_k8]
    cos_fp64 = cosine_similarity_fp64(y_fp64_indep, y_deq)
    tc.assertGreaterEqual(
        cos_fp64,
        min_fp64_cosine,
        msg=f"[{tag}] Dequantized RTL output cosine {cos_fp64:.6f} < {min_fp64_cosine}",
    )
    return {
        "report": report_meta,
        "inspect": inspect_meta,
        "cosine_fp64": cos_fp64,
        "ext_io_min_bytes": raw_ext_io,
        "sim_cycles_k8": int(m_k8.group(1)),
        "sim_cycles_k2": int(m_k2.group(1)),
    }


class TestE2EWp17a(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.smoke_bin = build_npu_mlp_smoke_binary()
        cls.exe_k8 = build_runtime_e2e_binary(phys_k0=8, axi_data_w=256)
        cls.exe_k2 = build_runtime_e2e_binary(phys_k0=2, axi_data_w=128)

    def test_wp17a_disk_onnx_cli_to_host_c_runtime_pv_eq_verilator_rtl(self) -> None:
        """Flagship 4-Step Customer Physical Path:
        Disk `verif/e2e/fixtures/*.onnx` -> `npuc compile` CLI -> `.npub` -> Host C Runtime (`sw/runtime/`) ->
        `HostRuntime(PVBackend) == HostRuntime(SimBackend K0=8) == HostRuntime(SimBackend K0=2) == Compiler INT8 Ref`
        (0-ULP) + Independent FP64 cosine >= 0.99.
        """
        verify_all(FIXTURES_DIR)
        cases = [
            (
                "fixture_16x64x64_per_channel_sym_mse",
                FIXTURES_DIR / "mlp2_16x64x64_res.onnx",
                FIXTURES_DIR / "mlp2_16x64x64_res_calib.json",
                9001,
                "per_channel",
                "symmetric",
                "mse",
            ),
            (
                "fixture_13x48x48_tail_per_channel_sym_mse",
                FIXTURES_DIR / "mlp2_13x48x48_tail.onnx",
                FIXTURES_DIR / "mlp2_13x48x48_tail_calib.json",
                9002,
                "per_channel",
                "symmetric",
                "mse",
            ),
            (
                "fixture_13x48x48_tail_per_tensor_asym_percentile",
                FIXTURES_DIR / "mlp2_13x48x48_tail.onnx",
                FIXTURES_DIR / "mlp2_13x48x48_tail_calib.json",
                9003,
                "per_tensor",
                "asymmetric",
                "percentile",
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            for tag, onnx_p, calib_p, seed, wgt_q, act_q, cmeth in cases:
                with self.subTest(case=tag):
                    res = _run_four_step_cli_to_host_c_runtime_chain(
                        self,
                        tag=tag,
                        onnx_path=onnx_p,
                        calib_path=calib_p,
                        work_dir=td_p,
                        smoke_bin=self.smoke_bin,
                        exe_k8=self.exe_k8,
                        exe_k2=self.exe_k2,
                        test_input_seed=seed,
                        wgt_quant=wgt_q,
                        act_quant=act_q,
                        calib_method=cmeth,
                    )
                    self.assertEqual(res["report"]["arena_size"], 0)

    def test_wp17a_unified_bundles_host_c_runtime_and_kv260_wp17b_smoke_cli(self) -> None:
        """Unified Self-Contained Test Bundles (`manifest.json + model.npub + input_0.bin + expected + fp64_ref`)
        verified end-to-end through Host C Runtime (`npu_mlp_smoke`, `kv260_wp17b_smoke.py`, `SimBackend` K0=8 & K0=2).
        """
        specs = [
            ("mlp2_int8_16x64x64_res", 16, 64, 64, 64, 2026),
            ("mlp2_int8_13x48x48_tail", 13, 48, 32, 48, 2027),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            for bid, m, di, dh, do, seed in specs:
                with self.subTest(bundle=bid):
                    bdir = td_p / bid
                    b = build_mlp2_golden_bundle(
                        bdir, bundle_id=bid, m=m, d_in=di, d_hid=dh, d_out=do, seed=seed
                    )
                    pv_res, py_pv_out = run_bundle_on_pv(b)
                    self.assertEqual(pv_res.status, NPU_OK)
                    self.assertEqual(py_pv_out, b.expected_output_bytes)

                    # Exercise updated `kv260_wp17b_smoke.py` (`--backend pv` & `--dry-run`) invoking real `npu_mlp_smoke`
                    for flag in (["--backend", "pv"], ["--dry-run"]):
                        proc = subprocess.run(
                            [
                                PYTHON_BIN,
                                str(KV260_SMOKE_PY),
                                "--bundle",
                                str(bdir),
                                "--smoke-bin",
                                str(self.smoke_bin),
                                *flag,
                            ],
                            cwd=REPO_ROOT,
                            capture_output=True,
                            text=True,
                            env=_env(),
                        )
                        self.assertEqual(
                            proc.returncode,
                            0,
                            msg=f"kv260_wp17b_smoke.py ({flag}) failed on {bid}:\n{proc.stdout}\n{proc.stderr}",
                        )

                    # Exercise Host C/C++ Runtime (`libnpu_runtime_mac.a`) + Verilator SimBackend (K0=8 & K0=2) on Bundle
                    npub_p = bdir / "model.npub"
                    in_p = bdir / "input_0.bin"
                    exp_p = bdir / "expected_output_0.bin"
                    sim_k8_out = td_p / f"{bid}_sim_k8.bin"
                    sim_k2_out = td_p / f"{bid}_sim_k2.bin"

                    for k0, exe, out_p in ((8, self.exe_k8, sim_k8_out), (2, self.exe_k2, sim_k2_out)):
                        rproc = subprocess.run(
                            [
                                str(exe),
                                str(npub_p),
                                str(in_p),
                                str(exp_p),
                                str(PV_WORKER_PY),
                                str(k0),
                                str(out_p),
                            ],
                            cwd=REPO_ROOT,
                            capture_output=True,
                            text=True,
                            env=_env(),
                        )
                        self.assertEqual(
                            rproc.returncode,
                            0,
                            msg=f"Bundle {bid} Host C Runtime K0={k0} failed:\n{rproc.stdout}\n{rproc.stderr}",
                        )
                        self.assertEqual(out_p.read_bytes(), b.expected_output_bytes)

                    scale = float(b.manifest["outputs"][0]["scale"])
                    deq = [float(x - 256 if x >= 128 else x) * scale for x in sim_k8_out.read_bytes()]
                    cos = cosine_similarity_fp64(b.fp64_ref_values, deq)
                    self.assertGreaterEqual(cos, b.manifest["acceptance"]["fp64_min_cosine"])

    def test_wp17a_extended_topologies_and_multi_tile_arena_via_cli_and_host_c_runtime(self) -> None:
        """Extended ONNX Topologies (Post-Residual VEC ReLU `13x37x37`, Multi-Tile `32x128x128`,
        and Multi-Tile DDR Arena Spill `48x64x128` with `arena_size > 0`):
        All written as `.onnx` + `calib.json` on disk -> `npuc compile` CLI -> Host C Runtime (PV == K0=8 == K0=2).
        """
        workloads = [
            ("onnx_mlp_13x37x37_post_res_relu", 13, 37, 45, 37, True, True, False),
            ("onnx_mlp_32x128x128_res", 32, 128, 128, 128, True, False, False),
            ("onnx_mlp_48x64x128_arena_gt0", 48, 64, 128, 64, False, False, True),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            for idx, (name, m, di, dh, do, res_en, post_relu, expect_arena_gt0) in enumerate(workloads):
                with self.subTest(workload=name):
                    w1 = det_floats(di * dh, 310 + idx * 10 + 1, scale=0.08)
                    b1 = det_floats(dh, 310 + idx * 10 + 2, scale=0.04)
                    w2 = det_floats(dh * do, 310 + idx * 10 + 3, scale=0.08)
                    b2 = det_floats(do, 310 + idx * 10 + 4, scale=0.04)
                    onnx_b = build_mlp_2layer_onnx(
                        m, di, dh, do, w1, b1, w2, b2, residual=res_en, post_res_relu=post_relu, model_name=name
                    )
                    calib_samples = [
                        {"X": det_floats(m * di, 500 + idx * 10 + s, scale=0.9 + 0.1 * s)} for s in range(3)
                    ]
                    onnx_p = td_p / f"{name}.onnx"
                    calib_p = td_p / f"{name}_calib.json"
                    onnx_p.write_bytes(onnx_b)
                    calib_p.write_text(json.dumps(calib_samples), encoding="utf-8")

                    res = _run_four_step_cli_to_host_c_runtime_chain(
                        self,
                        tag=name,
                        onnx_path=onnx_p,
                        calib_path=calib_p,
                        work_dir=td_p,
                        smoke_bin=self.smoke_bin,
                        exe_k8=self.exe_k8,
                        exe_k2=self.exe_k2,
                        test_input_seed=700 + idx,
                    )
                    if expect_arena_gt0:
                        self.assertGreater(res["report"]["arena_size"], 0)

    def test_w4_e2e_full_pipeline_mlp_64x192x192_and_ext_io_header(self) -> None:
        """W4-E2E-FULLPIPE-01: Full-stack disk ONNX -> npuc -> .npub (0x58-0x6F ext_io_min_bytes[3]) ->
        C/C++ Host Runtime (O(1) 8-slot fence) -> PVModel & Full-Pipeline Verilator RTL (K0=8 & K0=2).
        Asserts `mlp_64x192x192` achieves `< 6,500` RTL cycles (max_stall=0) with 0 AXI violations & 0-ULP.
        """
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            m, di, dh, do = 64, 192, 192, 192
            w1 = det_floats(di * dh, 811, scale=0.06)
            b1 = det_floats(dh, 812, scale=0.03)
            w2 = det_floats(dh * do, 813, scale=0.06)
            b2 = det_floats(do, 814, scale=0.03)
            onnx_b = build_mlp_2layer_onnx(
                m, di, dh, do, w1, b1, w2, b2, residual=True, post_res_relu=False, model_name="mlp_64x192x192_res"
            )
            calib_samples = [
                {"X": det_floats(m * di, 850 + s, scale=0.85 + 0.08 * s)} for s in range(3)
            ]
            onnx_p = td_p / "mlp_64x192x192_res.onnx"
            calib_p = td_p / "mlp_64x192x192_res_calib.json"
            onnx_p.write_bytes(onnx_b)
            calib_p.write_text(json.dumps(calib_samples), encoding="utf-8")

            res = _run_four_step_cli_to_host_c_runtime_chain(
                self,
                tag="w4_mlp_64x192x192_res",
                onnx_path=onnx_p,
                calib_path=calib_p,
                work_dir=td_p,
                smoke_bin=self.smoke_bin,
                exe_k8=self.exe_k8,
                exe_k2=self.exe_k2,
                test_input_seed=9101,
                max_stall=0,
            )
            self.assertEqual(res["ext_io_min_bytes"], (m * di, m * do, 0))
            self.assertLess(
                res["sim_cycles_k8"],
                6500,
                msg=f"Phase 2A-1 full-pipeline RTL cycle gate failed: mlp_64x192x192 got {res['sim_cycles_k8']} >= 6500",
            )
            self.assertGreater(res["sim_cycles_k2"], res["sim_cycles_k8"])

    def test_w4_e2e_sw_eco03_asymmetric_act_zp_ne_relu_zp(self) -> None:
        """W4-E2E-ASYM-01: SW-ECO-03 asymmetric quantization with `act_zp != relu_zp` (including non-zero
        input `act_zp` on non-aligned M=13, K=37 tail so TMA zero-pad must use `act_zp`, not 0 or `relu_zp`):
        disk ONNX -> npuc -> .npub -> Host C Runtime -> PV == Sim(K0=8) == Sim(K0=2) == INT8 Ref (0-ULP).
        """
        cases = [
            ("w4_asym_nonres_13x37x45", False, True),
            ("w4_asym_res_13x37x45", True, False),
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            for tag, res_en, expect_nonzero_act_zp in cases:
                with self.subTest(case=tag):
                    m, di, dh, do = 13, 37, 45, 37
                    w1 = det_floats(di * dh, 411, scale=0.12)
                    b1 = det_floats(dh, 412, scale=0.05)
                    w2 = det_floats(dh * do, 413, scale=0.12)
                    b2 = det_floats(do, 414, scale=0.05)
                    onnx_b = build_mlp_2layer_onnx(
                        m, di, dh, do, w1, b1, w2, b2, residual=res_en, post_res_relu=False, model_name=tag
                    )
                    # Skewed activation distribution forces non-zero act_zp != relu_zp (-128)
                    calib_samples = [
                        {"X": [round(v + 0.35, 6) for v in det_floats(m * di, 500 + s, scale=0.60)]}
                        for s in range(4)
                    ]
                    onnx_p = td_p / f"{tag}.onnx"
                    calib_p = td_p / f"{tag}_calib.json"
                    onnx_p.write_bytes(onnx_b)
                    calib_p.write_text(json.dumps(calib_samples), encoding="utf-8")

                    res = _run_four_step_cli_to_host_c_runtime_chain(
                        self,
                        tag=tag,
                        onnx_path=onnx_p,
                        calib_path=calib_p,
                        work_dir=td_p,
                        smoke_bin=self.smoke_bin,
                        exe_k8=self.exe_k8,
                        exe_k2=self.exe_k2,
                        test_input_seed=9201,
                        wgt_quant="per_channel",
                        act_quant="asymmetric",
                        calib_method="minmax",
                        input_scale=0.60,
                        input_offset=0.35,
                    )
                    acts = res["report"]["activations"]
                    act_zp = int(acts["X"]["zero_point"])
                    relu_zp = int(acts["relu1_out"]["zero_point"])
                    self.assertNotEqual(
                        act_zp,
                        relu_zp,
                        msg=f"[{tag}] Expected act_zp != relu_zp, got act_zp={act_zp}, relu_zp={relu_zp}",
                    )
                    if expect_nonzero_act_zp:
                        self.assertNotEqual(act_zp, 0, msg=f"[{tag}] Expected non-zero act_zp for skewed non-res MLP")


if __name__ == "__main__":
    unittest.main()
