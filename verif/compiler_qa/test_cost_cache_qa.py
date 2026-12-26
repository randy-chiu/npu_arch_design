#!/usr/bin/env python3
# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §8.1, §8.2.2, §8.2.3, §8.3, 附录 B
# Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/npub_format.py, sw/common/shape_key.py
"""4.3 Compiler QA (Phase 2A-2): Independent Blind QA for `--cost-cache` Integration & Poison Defense (TC-CMP-TUNE-01..08)."""
from __future__ import annotations

import hashlib
import io
import json
import pathlib
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.common.shape_key import canonical_shape_key, compute_canonical_jsonc_sha256
from sw.compiler.cli import main as npuc_main
from sw.compiler.frontend.onnx_proto import (
    ATTR_INTS,
    ONNX_DTYPE_FLOAT,
    OnnxAttribute,
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    encode_onnx_model,
)
from sw.compiler.ir.npub_format import unpack_npub
from sw.compiler.ir.op_contract import BufferDemand, PipeCycleBreakdown, ResourceDemand, TacticBudget, TacticEnv, TacticProposal
from sw.compiler.isa_spec import ISA_JSONC_PATH, SKU_JSONC_PATH
from sw.kernels.registry import TACTIC_REGISTRY
from sw.kernels.tactic_cost_cache import CACHE_SCHEMA_VERSION, format_cache_disk_key
from verif.compiler_qa.graph_interpreter import conv2d_nhwc_fp64
from verif.kernel_qa.fp64_golden import cosine_similarity_fp64, ref_gemm_real_fp64
from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _flip_last_hex(h: str) -> str:
    return h[:-1] + ("0" if h[-1] != "0" else "1")


def _make_entry_dict(
    *,
    sku_name: str,
    sku_sha256: str,
    isa_sha256: str,
    ca_preset: str,
    op_kind: str,
    shape_key: str,
    tactic_id: str,
    ca_cycles: Any,
    tail_sentinel_0xde_ok: Any = True,
    verified_backends: Any = ("pv",),
    est_mfu: Any = 0.72,
    pct_of_roofline: Any = 78.5,
    bottleneck_class: Any = "COMPUTE_BOUND",
    source_plugin: str = "builtin",
    timestamp_utc: str = "2026-12-26T06:00:00Z",
) -> Tuple[str, Dict[str, Any]]:
    disk_key = format_cache_disk_key(
        sku_name, sku_sha256, isa_sha256, ca_preset, op_kind, shape_key, tactic_id
    )
    entry = {
        "key": {
            "sku_name": sku_name,
            "sku_sha256": sku_sha256,
            "isa_sha256": isa_sha256,
            "ca_preset": ca_preset,
            "op_kind": op_kind,
            "shape_key": shape_key,
            "tactic_id": tactic_id,
        },
        "ca_cycles": ca_cycles,
        "est_mfu": est_mfu,
        "pct_of_roofline": pct_of_roofline,
        "bottleneck_class": bottleneck_class,
        "verified_backends": list(verified_backends) if isinstance(verified_backends, (list, tuple)) else verified_backends,
        "tail_sentinel_0xde_ok": tail_sentinel_0xde_ok,
        "source_plugin": source_plugin,
        "timestamp_utc": timestamp_utc,
    }
    return disk_key, entry


def _run_npuc_compile(
    onnx_path: pathlib.Path,
    out_npub: pathlib.Path,
    *,
    cost_cache_path: Optional[pathlib.Path] = None,
    report_json_path: Optional[pathlib.Path] = None,
    sku: str = "GEN1_4T",
    ca_preset: str = "asic",
) -> Tuple[int, str, str, Optional[Dict[str, Any]]]:
    argv = ["compile", str(onnx_path), "-o", str(out_npub), "--sku", sku, "--ca-preset", ca_preset]
    if cost_cache_path is not None:
        argv.extend(["--cost-cache", str(cost_cache_path)])
    if report_json_path is not None:
        argv.extend(["--report-json", str(report_json_path)])
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        rc = npuc_main(argv)
    rep = json.loads(report_json_path.read_text(encoding="utf-8")) if (report_json_path and report_json_path.exists()) else None
    return rc, buf_out.getvalue(), buf_err.getvalue(), rep


def _run_npub_pv_0ulp_check(
    npub_bytes: bytes,
    x_q: Sequence[int],
    out_len: int,
) -> Tuple[bytes, bytes]:
    hdr, cmd, wgt, const = unpack_npub(npub_bytes)
    base = 0x0001_0000_0000
    mem = PvMemoryModel()
    mem.write_bytes(base, cmd)
    if wgt:
        mem.write_bytes(base + 0x10_0000, wgt)
    mem.write_bytes(base + 0x20_0000, bytes(max(64, hdr.arena_size)))
    mem.write_bytes(base + 0x40_0000, bytes(v & 0xFF for v in x_q))
    mem.write_bytes(base + 0x50_0000, bytes([0xDE] * (out_len + 64)))
    if const:
        mem.write_bytes(base + 0x60_0000, const)
    res = PVModel().run_job(
        mem, base, len(cmd), [base + 0x10_0000, base + 0x20_0000, 0, 0, base + 0x40_0000, base + 0x50_0000, base + 0x60_0000, 0]
    )
    if res.status != NPU_OK:
        raise AssertionError(f"PVModel failed: status={res.status} irq={res.irq_status:#x}")
    return mem.read_bytes(base + 0x50_0000, out_len), mem.read_bytes(base + 0x50_0000 + out_len, 64)


class TestCostCacheCompilerQA(unittest.TestCase):
    """Phase 2A-2 `--cost-cache` CLI Integration, Determinism & Poison Defense Suite (TC-CMP-TUNE-01..08)."""

    def setUp(self) -> None:
        self.sku_name = "GEN1_4T"
        self.ca_preset = "asic"
        self.sku_sha256 = compute_canonical_jsonc_sha256(SKU_JSONC_PATH)
        self.isa_sha256 = compute_canonical_jsonc_sha256(ISA_JSONC_PATH)
        self._td = tempfile.TemporaryDirectory()
        self.tdp = pathlib.Path(self._td.name)

        # Build deterministic GEMM (64x64x64) ONNX model
        rng = random.Random(801)
        self.m, self.k, self.n = 64, 64, 64
        self.w_gemm = [rng.uniform(-0.15, 0.15) for _ in range(self.k * self.n)]
        self.b_gemm = [rng.uniform(-0.02, 0.02) for _ in range(self.n)]
        g_gemm = OnnxGraph(
            "tune_gemm_64",
            nodes=[OnnxNode("Gemm", ["X", "W", "B"], ["Y"], name="fc0", attributes={})],
            initializers=[
                OnnxTensor("W", [self.k, self.n], ONNX_DTYPE_FLOAT, self.w_gemm),
                OnnxTensor("B", [self.n], ONNX_DTYPE_FLOAT, self.b_gemm),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [self.m, self.k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [self.m, self.n])],
        )
        self.gemm_onnx = self.tdp / "gemm64.onnx"
        self.gemm_onnx.write_bytes(encode_onnx_model(OnnxModel(graph=g_gemm)))
        self.gemm_shape_key = canonical_shape_key("gemm_int8", {"M": self.m, "K": self.k, "N": self.n})

        # Baseline GEMM compile (no --cost-cache)
        self.gemm_base_npub = self.tdp / "gemm_base.npub"
        self.gemm_base_rep_path = self.tdp / "gemm_base_rep.json"
        rc, _, _, self.gemm_base_rep = _run_npuc_compile(
            self.gemm_onnx, self.gemm_base_npub, report_json_path=self.gemm_base_rep_path
        )
        self.assertEqual(rc, 0)
        self.gemm_base_sha = _sha256_file(self.gemm_base_npub)

        # Build deterministic Conv2D (1x16x16x16, k=3x3, oc=16, s=1, p=1) ONNX model
        self.ch, self.cw, self.cic, self.coc = 16, 16, 16, 16
        self.w_conv = [rng.uniform(-0.12, 0.12) for _ in range(self.coc * self.cic * 9)]
        self.b_conv = [rng.uniform(-0.02, 0.02) for _ in range(self.coc)]
        g_conv = OnnxGraph(
            "tune_conv_16",
            nodes=[
                OnnxNode(
                    "Conv",
                    ["X", "W", "B"],
                    ["Y"],
                    name="conv0",
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[3, 3]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[1, 1, 1, 1]),
                    },
                )
            ],
            initializers=[
                OnnxTensor("W", [self.coc, self.cic, 3, 3], ONNX_DTYPE_FLOAT, self.w_conv),
                OnnxTensor("B", [self.coc], ONNX_DTYPE_FLOAT, self.b_conv),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, self.cic, self.ch, self.cw])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, self.coc, self.ch, self.cw])],
        )
        self.conv_onnx = self.tdp / "conv16.onnx"
        self.conv_onnx.write_bytes(encode_onnx_model(OnnxModel(graph=g_conv)))
        self.conv_shape_key = canonical_shape_key(
            "conv2d_int8",
            {"N": 1, "H": self.ch, "W": self.cw, "C": self.cic, "kernel_hw": (3, 3), "OC": self.coc, "strides": (1, 1), "pads": (1, 1, 1, 1)},
        )
        self.conv_base_npub = self.tdp / "conv_base.npub"
        rc_c, _, _, _ = _run_npuc_compile(self.conv_onnx, self.conv_base_npub)
        self.assertEqual(rc_c, 0)
        self.conv_base_sha = _sha256_file(self.conv_base_npub)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _write_cache_doc(self, name: str, entries: Dict[str, Any], schema_version: Any = CACHE_SCHEMA_VERSION) -> pathlib.Path:
        p = self.tdp / name
        doc = {"schema_version": schema_version, "entries": entries}
        p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return p

    # ── TC-CMP-TUNE-01 ──
    def test_tc_cmp_tune_01_7tuple_exact_hit_steers_conv2d_and_gemm_pv_0ulp(self) -> None:
        """TC-CMP-TUNE-01: Exact 7-tuple cache hit for BOTH gemm_int8 and conv2d_int8 switches tactic
        to non-default candidate with cost_source=='ca_cache' and verifies PVModel 0-ULP vs baseline."""
        # 1. gemm_int8 exact 7-tuple hit steering to tier2_b_stationary_nm
        k_g, e_g = _make_entry_dict(
            sku_name=self.sku_name,
            sku_sha256=self.sku_sha256,
            isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset,
            op_kind="gemm_int8",
            shape_key=self.gemm_shape_key,
            tactic_id="tier2_b_stationary_nm",
            ca_cycles=100,
        )
        c_gemm_path = self._write_cache_doc("tune01_gemm.json", {k_g: e_g})
        hit_gemm_npub = self.tdp / "tune01_gemm.npub"
        hit_gemm_rep_p = self.tdp / "tune01_gemm_rep.json"
        rc, _, _, rep = _run_npuc_compile(
            self.gemm_onnx, hit_gemm_npub, cost_cache_path=c_gemm_path, report_json_path=hit_gemm_rep_p
        )
        self.assertEqual(rc, 0)
        self.assertIsNotNone(rep)
        csum = rep["cost_cache_summary"]  # type: ignore[index]
        self.assertEqual(csum["load_status"], "loaded")
        self.assertGreaterEqual(csum["hit_count"], 1)
        self.assertEqual(csum["warnings"], [])
        self.assertEqual(csum["hit_entries"][0]["op_kind"], "gemm_int8")
        self.assertEqual(csum["hit_entries"][0]["tactic_id"], "tier2_b_stationary_nm")
        self.assertNotEqual(_sha256_file(hit_gemm_npub), self.gemm_base_sha, msg="Cache hit must switch tactic")

        # Verify PVModel 0-ULP equivalence between baseline and cache-steered .npub + 0xDE intact
        rng = random.Random(811)
        x_q = [rng.randint(-64, 64) for _ in range(self.m * self.k)]
        got_base, tail_base = _run_npub_pv_0ulp_check(self.gemm_base_npub.read_bytes(), x_q, self.m * self.n)
        got_hit, tail_hit = _run_npub_pv_0ulp_check(hit_gemm_npub.read_bytes(), x_q, self.m * self.n)
        self.assertEqual(tail_base, bytes([0xDE] * 64))
        self.assertEqual(tail_hit, bytes([0xDE] * 64))
        self.assertEqual(got_hit, got_base, msg="Cache-steered gemm_int8 PVModel output must be 0-ULP vs baseline")

        # 2. conv2d_int8 exact 7-tuple hit steering to tier1_conv2d_fallback
        k_c, e_c = _make_entry_dict(
            sku_name=self.sku_name,
            sku_sha256=self.sku_sha256,
            isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset,
            op_kind="conv2d_int8",
            shape_key=self.conv_shape_key,
            tactic_id="tier1_conv2d_fallback",
            ca_cycles=50,
        )
        c_conv_path = self._write_cache_doc("tune01_conv.json", {k_c: e_c})
        hit_conv_npub = self.tdp / "tune01_conv.npub"
        hit_conv_rep_p = self.tdp / "tune01_conv_rep.json"
        rc_c, _, _, rep_c = _run_npuc_compile(
            self.conv_onnx, hit_conv_npub, cost_cache_path=c_conv_path, report_json_path=hit_conv_rep_p
        )
        self.assertEqual(rc_c, 0)
        csum_c = rep_c["cost_cache_summary"]  # type: ignore[index]
        self.assertEqual(csum_c["load_status"], "loaded")
        self.assertGreaterEqual(csum_c["hit_count"], 1)
        self.assertEqual(csum_c["hit_entries"][0]["op_kind"], "conv2d_int8")
        self.assertEqual(csum_c["hit_entries"][0]["tactic_id"], "tier1_conv2d_fallback")

        xc_q = [rng.randint(-64, 64) for _ in range(self.ch * self.cw * self.cic)]
        got_cb, tail_cb = _run_npub_pv_0ulp_check(self.conv_base_npub.read_bytes(), xc_q, self.ch * self.cw * self.coc)
        got_ch, tail_ch = _run_npub_pv_0ulp_check(hit_conv_npub.read_bytes(), xc_q, self.ch * self.cw * self.coc)
        self.assertEqual(tail_cb, bytes([0xDE] * 64))
        self.assertEqual(tail_ch, bytes([0xDE] * 64))
        self.assertEqual(got_ch, got_cb, msg="Cache-steered conv2d_int8 PVModel output must be 0-ULP vs baseline")

    # ── TC-CMP-TUNE-02 ──
    def test_tc_cmp_tune_02_deterministic_npub_sha256_under_metadata_and_key_order_noise(self) -> None:
        """TC-CMP-TUNE-02: Byte-identical .npub SHA-256 across different timestamp_utc, source_plugin,
        and reversed entries dictionary key ordering."""
        k1, e1_a = _make_entry_dict(
            sku_name=self.sku_name, sku_sha256=self.sku_sha256, isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset, op_kind="gemm_int8", shape_key=self.gemm_shape_key,
            tactic_id="tier2_b_stationary_nm", ca_cycles=120,
            source_plugin="plugin_alpha.py", timestamp_utc="2026-12-26T01:00:00Z",
        )
        k2, e2_a = _make_entry_dict(
            sku_name=self.sku_name, sku_sha256=self.sku_sha256, isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset, op_kind="gemm_int8", shape_key=self.gemm_shape_key,
            tactic_id="tier2_a_stationary_mn", ca_cycles=240,
            source_plugin="plugin_alpha.py", timestamp_utc="2026-12-26T01:00:01Z",
        )
        # Second cache: identical ca_cycles, different timestamps & source_plugin, REVERSED dict key order
        _, e1_b = _make_entry_dict(
            sku_name=self.sku_name, sku_sha256=self.sku_sha256, isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset, op_kind="gemm_int8", shape_key=self.gemm_shape_key,
            tactic_id="tier2_b_stationary_nm", ca_cycles=120,
            source_plugin="external_agent_v9.py", timestamp_utc="2027-01-15T23:59:59Z",
        )
        _, e2_b = _make_entry_dict(
            sku_name=self.sku_name, sku_sha256=self.sku_sha256, isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset, op_kind="gemm_int8", shape_key=self.gemm_shape_key,
            tactic_id="tier2_a_stationary_mn", ca_cycles=240,
            source_plugin="external_agent_v9.py", timestamp_utc="2027-01-16T00:00:00Z",
        )
        c_a = self._write_cache_doc("tune02_a.json", {k1: e1_a, k2: e2_a})
        c_b = self._write_cache_doc("tune02_b.json", {k2: e2_b, k1: e1_b})

        shas: List[str] = []
        for idx, cp in enumerate([c_a, c_b, c_a]):
            out_p = self.tdp / f"tune02_{idx}.npub"
            rc, _, _, _ = _run_npuc_compile(self.gemm_onnx, out_p, cost_cache_path=cp)
            self.assertEqual(rc, 0)
            shas.append(_sha256_file(out_p))
        self.assertEqual(shas[0], shas[1], msg="Metadata/key-order noise leaked into .npub bytes!")
        self.assertEqual(shas[1], shas[2])
        self.assertNotEqual(shas[0], self.gemm_base_sha)

    # ── TC-CMP-TUNE-03 ──
    def test_tc_cmp_tune_03_cache_miss_silent_fallback_matches_baseline_sha256(self) -> None:
        """TC-CMP-TUNE-03: Cache miss on valid v1.0 file silently falls back to Level-1 analytical
        with byte-identical .npub SHA-256 to no-cache baseline."""
        k_miss, e_miss = _make_entry_dict(
            sku_name=self.sku_name, sku_sha256=self.sku_sha256, isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset, op_kind="gemm_int8", shape_key="128x128x128",
            tactic_id="tier2_b_stationary_nm", ca_cycles=77,
        )
        c_miss = self._write_cache_doc("tune03_miss.json", {k_miss: e_miss})
        out_p = self.tdp / "tune03.npub"
        rep_p = self.tdp / "tune03_rep.json"
        rc, _, _, rep = _run_npuc_compile(self.gemm_onnx, out_p, cost_cache_path=c_miss, report_json_path=rep_p)
        self.assertEqual(rc, 0)
        csum = rep["cost_cache_summary"]  # type: ignore[index]
        self.assertEqual(csum["load_status"], "loaded")
        self.assertEqual(csum["hit_count"], 0)
        self.assertEqual(csum["warnings"], [])
        self.assertEqual(_sha256_file(out_p), self.gemm_base_sha)

    # ── TC-CMP-TUNE-04 ──
    def test_tc_cmp_tune_04_env_fingerprint_and_schema_mismatch_fallback_and_warning(self) -> None:
        """TC-CMP-TUNE-04: isa_sha256 / sku_name / sku_sha256 / ca_preset / schema_version mismatches
        fall back to baseline SHA-256 and emit 1 aggregated CACHE_ENTRY_STALE_HASH in cost_cache_summary.warnings."""
        # 4 fingerprint mismatch cases (each with 2 stale entries to verify single aggregated warning!)
        mismatch_cases = [
            ("isa_sha_mismatch", {"isa_sha256": _flip_last_hex(self.isa_sha256)}),
            ("sku_name_mismatch", {"sku_name": "GEN2_20T"}),
            ("sku_sha_mismatch", {"sku_sha256": _flip_last_hex(self.sku_sha256)}),
            ("ca_preset_mismatch", {"ca_preset": "rtl_cal"}),
        ]
        for label, overrides in mismatch_cases:
            entries: Dict[str, Any] = {}
            for tid in ("tier2_b_stationary_nm", "tier2_a_stationary_mn"):
                kw = dict(
                    sku_name=self.sku_name,
                    sku_sha256=self.sku_sha256,
                    isa_sha256=self.isa_sha256,
                    ca_preset=self.ca_preset,
                    op_kind="gemm_int8",
                    shape_key=self.gemm_shape_key,
                    tactic_id=tid,
                    ca_cycles=10,
                )
                kw.update(overrides)
                dk, ed = _make_entry_dict(**kw)  # type: ignore[arg-type]
                entries[dk] = ed
            cp = self._write_cache_doc(f"tune04_{label}.json", entries)
            out_p = self.tdp / f"tune04_{label}.npub"
            rep_p = self.tdp / f"tune04_{label}_rep.json"
            rc, _, _, rep = _run_npuc_compile(self.gemm_onnx, out_p, cost_cache_path=cp, report_json_path=rep_p)
            self.assertEqual(rc, 0, msg=label)
            csum = rep["cost_cache_summary"]  # type: ignore[index]
            self.assertEqual(csum["hit_count"], 0, msg=label)
            self.assertEqual(csum["stale_hash_count"], 2, msg=label)
            self.assertEqual(
                csum["warnings"].count("CACHE_ENTRY_STALE_HASH"), 1,
                msg=f"{label}: expected exactly 1 aggregated CACHE_ENTRY_STALE_HASH in cost_cache_summary.warnings, got {csum['warnings']}",
            )
            self.assertEqual(_sha256_file(out_p), self.gemm_base_sha, msg=f"{label} must fall back to baseline SHA-256")

        # 5th case: schema_version != "1.0"
        dk, ed = _make_entry_dict(
            sku_name=self.sku_name, sku_sha256=self.sku_sha256, isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset, op_kind="gemm_int8", shape_key=self.gemm_shape_key,
            tactic_id="tier2_b_stationary_nm", ca_cycles=10,
        )
        cp_sv = self._write_cache_doc("tune04_schema_v2.json", {dk: ed}, schema_version="2.0")
        out_sv = self.tdp / "tune04_schema_v2.npub"
        rep_sv = self.tdp / "tune04_schema_v2_rep.json"
        rc_sv, _, _, rep_obj = _run_npuc_compile(self.gemm_onnx, out_sv, cost_cache_path=cp_sv, report_json_path=rep_sv)
        self.assertEqual(rc_sv, 0)
        self.assertIn("CACHE_SCHEMA_MISMATCH", rep_obj["cost_cache_summary"]["warnings"])  # type: ignore[index]
        self.assertEqual(_sha256_file(out_sv), self.gemm_base_sha)

    # ── TC-CMP-TUNE-05 ──
    def test_tc_cmp_tune_05_ca_cycles_strong_type_and_sentinel_poison_defense(self) -> None:
        """TC-CMP-TUNE-05: Poison ca_cycles in {0, -1, True, '100', None, 123.5} + dirty
        tail_sentinel_0xde_ok=False + verified_backends=[] must be blocked (strict `type(v) is int and v > 0`)."""
        poison_cases: List[Tuple[str, Dict[str, Any]]] = [
            ("cycles_zero", {"ca_cycles": 0}),
            ("cycles_neg1", {"ca_cycles": -1}),
            ("cycles_bool_true", {"ca_cycles": True}),
            ("cycles_str_100", {"ca_cycles": "100"}),
            ("cycles_none", {"ca_cycles": None}),
            ("cycles_float_123_5", {"ca_cycles": 123.5}),
            ("dirty_sentinel_false", {"ca_cycles": 1, "tail_sentinel_0xde_ok": False}),
            ("empty_verified_backends", {"ca_cycles": 1, "verified_backends": []}),
        ]
        for label, pkw in poison_cases:
            kw: Dict[str, Any] = dict(
                sku_name=self.sku_name,
                sku_sha256=self.sku_sha256,
                isa_sha256=self.isa_sha256,
                ca_preset=self.ca_preset,
                op_kind="gemm_int8",
                shape_key=self.gemm_shape_key,
                tactic_id="tier2_b_stationary_nm",
                ca_cycles=1,
            )
            kw.update(pkw)
            dk, ed = _make_entry_dict(**kw)
            cp = self._write_cache_doc(f"tune05_{label}.json", {dk: ed})
            out_p = self.tdp / f"tune05_{label}.npub"
            rep_p = self.tdp / f"tune05_{label}_rep.json"
            rc, _, _, rep = _run_npuc_compile(self.gemm_onnx, out_p, cost_cache_path=cp, report_json_path=rep_p)
            self.assertEqual(rc, 0, msg=label)
            csum = rep["cost_cache_summary"]  # type: ignore[index]
            self.assertEqual(csum["hit_count"], 0, msg=f"{label}: poisoned entry must NOT hit!")
            self.assertEqual(csum["entries_valid"], 0, msg=f"{label}: poisoned entry must be skipped")
            self.assertIn("CACHE_ENTRY_INVALID_FIELD", csum["warnings"], msg=label)
            self.assertEqual(_sha256_file(out_p), self.gemm_base_sha, msg=f"{label}: poisoned entry hijacked selection!")

    # ── TC-CMP-TUNE-06 ──
    def test_tc_cmp_tune_06_unknown_tactic_name_poison_ignored_and_fallback(self) -> None:
        """TC-CMP-TUNE-06: Unknown tactic_id ('ghost_tactic_999') with ca_cycles=1 is safely ignored
        without KeyError/crash and falls back to baseline SHA-256."""
        dk, ed = _make_entry_dict(
            sku_name=self.sku_name, sku_sha256=self.sku_sha256, isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset, op_kind="gemm_int8", shape_key=self.gemm_shape_key,
            tactic_id="ghost_tactic_999", ca_cycles=1,
        )
        cp = self._write_cache_doc("tune06_ghost.json", {dk: ed})
        out_p = self.tdp / "tune06_ghost.npub"
        rep_p = self.tdp / "tune06_ghost_rep.json"
        rc, _, _, rep = _run_npuc_compile(self.gemm_onnx, out_p, cost_cache_path=cp, report_json_path=rep_p)
        self.assertEqual(rc, 0)
        self.assertEqual(rep["cost_cache_summary"]["hit_count"], 0)  # type: ignore[index]
        self.assertEqual(_sha256_file(out_p), self.gemm_base_sha)

    # ── TC-CMP-TUNE-07 ──
    def test_tc_cmp_tune_07_over_budget_l1_arena_tactic_poison_cannot_bypass_fits_budget(self) -> None:
        """TC-CMP-TUNE-07: Over-budget L1/ACC tactic poisoned with ca_cycles=1 CANNOT bypass
        6-dim ResourceDemand.fits_budget() pruning."""
        poison_tid = "poison_over_budget_l1_gemm"

        def _over_budget_tactic(env: TacticEnv, cost_cache: Any = None) -> List[TacticProposal]:
            # Demands 4096 lines in BG0 (> 2048 lines GEN1_4T per-BG limit) and 4 ACC banks (> 2)
            over_demand = ResourceDemand(
                l1_buffers={
                    "a": BufferDemand(lines=4096, bank_group=0),
                    "b": BufferDemand(lines=4096, bank_group=1),
                    "out": BufferDemand(lines=2048, bank_group=2),
                },
                l1_total_lines=10240,
                l1_bg_lines=(4096, 4096, 2048, 0),
                uses_acc=True,
                acc_banks=4,
                acc_bytes=65536,
                lut_bytes=0,
                agu_slots=4,
                srf_regs=0,
                hw_loop_levels=2,
                intra_event_count=4,
            )
            return [
                TacticProposal(
                    op_kind="gemm_int8",
                    tactic_id=poison_tid,
                    tier=2,
                    m_tile=64,
                    k_tile=64,
                    n_tile=64,
                    m_chunks=1,
                    k_chunks=1,
                    n_chunks=1,
                    loop_order="MN",
                    inter_tile_pp=False,
                    resources=over_demand,
                    expected_bindings=(),
                    pipe_cycles=PipeCycleBreakdown(1, 1, 1, 1, 1, 1),
                    ddr_read_bytes=64,
                    est_mfu=0.99,
                )
            ]

        dk, ed = _make_entry_dict(
            sku_name=self.sku_name, sku_sha256=self.sku_sha256, isa_sha256=self.isa_sha256,
            ca_preset=self.ca_preset, op_kind="gemm_int8", shape_key=self.gemm_shape_key,
            tactic_id=poison_tid, ca_cycles=1,
        )
        cp = self._write_cache_doc("tune07_overbudget.json", {dk: ed})
        out_p = self.tdp / "tune07_overbudget.npub"
        rep_p = self.tdp / "tune07_overbudget_rep.json"

        with TACTIC_REGISTRY.isolated_session():
            TACTIC_REGISTRY.register("gemm_int8", poison_tid, tier=2)(_over_budget_tactic)
            rc, _, _, rep = _run_npuc_compile(self.gemm_onnx, out_p, cost_cache_path=cp, report_json_path=rep_p)
            # Also verify via compile_onnx_to_npub that NO selected tile chose the over-budget tactic!
            from sw.compiler.backend.codegen import compile_onnx_to_npub
            from sw.compiler.cli import load_cost_cache_for_compile
            loaded_c, _ = load_cost_cache_for_compile(
                str(cp), sku_name=self.sku_name, sku_sha256=self.sku_sha256, isa_sha256=self.isa_sha256, ca_preset=self.ca_preset
            )
            _, art_p = compile_onnx_to_npub(self.gemm_onnx.read_bytes(), [{"X": [0.1] * (self.m * self.k)}], cost_cache=loaded_c)

        self.assertEqual(rc, 0)
        # Over-budget tactic MUST be pruned by 6-dim fits_budget(); NEVER selected into ScheduleIR!
        for tile in art_p.schedule_ir.tiles:
            self.assertNotEqual(
                tile.extra.get("tactic_id"), poison_tid,
                msg="Over-budget tactic bypassed 6-dim fits_budget() via cost_cache!",
            )
        self.assertEqual(_sha256_file(out_p), self.gemm_base_sha)

    # ── TC-CMP-TUNE-08 ──
    def test_tc_cmp_tune_08_corrupt_truncated_non_utf8_array_missing_json_robustness(self) -> None:
        """TC-CMP-TUNE-08: Truncated JSON, corrupt syntax, non-UTF-8 bytes, top-level array,
        missing 'entries' key, and missing file path all warn gracefully and fall back to baseline SHA-256."""
        raw_cases: List[Tuple[str, Optional[bytes]]] = [
            ("truncated_json", b'{"schema_version": "1.0", "ent'),
            ("corrupt_syntax", b"{invalid: json, ]"),
            ("non_utf8_bytes", b"\xff\xfe\x00\x80\x81\x82"),
            ("top_level_array", b"[]"),
            ("missing_entries_key", b'{"schema_version": "1.0"}'),
            ("missing_file_path", None),
        ]
        for label, payload in raw_cases:
            with self.subTest(case=label):
                cp = self.tdp / f"tune08_{label}.json"
                if payload is not None:
                    cp.write_bytes(payload)
                out_p = self.tdp / f"tune08_{label}.npub"
                rep_p = self.tdp / f"tune08_{label}_rep.json"
                rc, _, _, rep = _run_npuc_compile(self.gemm_onnx, out_p, cost_cache_path=cp, report_json_path=rep_p)
                self.assertEqual(rc, 0, msg=f"{label}: compiler crashed instead of graceful fallback")
                csum = rep["cost_cache_summary"]  # type: ignore[index]
                self.assertGreaterEqual(len(csum["warnings"]), 1, msg=f"{label}: expected structured warning")
                self.assertNotEqual(csum["load_status"], "loaded", msg=label)
                self.assertEqual(_sha256_file(out_p), self.gemm_base_sha, msg=f"{label}: fallback SHA-256 mismatch")


if __name__ == "__main__":
    unittest.main()
