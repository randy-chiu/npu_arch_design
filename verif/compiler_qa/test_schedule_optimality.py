#!/usr/bin/env python3
# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §2.3, §5.1, §5.2.2, §5.3, §6.4
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/npub_format.py
"""4.3 Compiler QA: Schedule Optimality, DDR Traffic, L1 Efficiency & Verilator RTL 0-ULP Suite.

Independently audits the 3.2b Scheme-1 scheduler upgrades (K_t > 256 uncapping, A/B-stationary MN/NM
loop ordering, inter-tile B/A + Out + Aux double-slot ping-pong, and 3.2c line-granular WAR sync)
across 6 representative large/medium/small workloads using:
  1) Independent Cycle-Accurate Model (`verif/ca_model/npu_ca_model.py`, both `PRESET_ITER1_VERILATOR`
     and `PRESET_ITER1_RTL_CALIBRATED`) with competing-tiling enumeration;
  2) Independent Functional Reference (`verif/pv_model/npu_pv_model.py`, >4GB base + 64B `0xDE` guard);
  3) Live Verilator RTL (`Vnpu_top`, `PHYS_K0=8/256b` & `PHYS_K0=2/128b`) through real Host C/C++
     Runtime (`libnpu_runtime_mac.a`, `strict_cache=1`, `axi_check=1`) for 4-way 0-ULP sign-off.
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.backend.codegen import assemble_ops, compile_onnx_to_npub
from sw.compiler.backend.csr_optimizer import optimize_csrs
from sw.compiler.backend.loop_agu_lower import _alloc_pair as _orig_alloc_pair
from sw.compiler.backend.loop_agu_lower import lower_to_schedule_ir
from sw.compiler.backend.pipe_scheduler import GateReport, schedule_tiles, verify_static_gates
from sw.compiler.backend.tiler import TilePlan, ceil_div
from sw.compiler.frontend.onnx_importer import TensorDataStore
from sw.compiler.frontend.onnx_proto import (
    ATTR_FLOAT,
    ATTR_INT,
    ONNX_DTYPE_FLOAT,
    OnnxAttribute,
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    build_mlp_2layer_onnx,
    encode_onnx_model,
)
from sw.compiler.ir.graph_ir import GraphIR, OpNode, QuantParam, Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS
from sw.compiler.ir.npub_format import pack_npub, unpack_npub
from sw.compiler.ir.schedule_ir import ScheduleIR, TileSpec
from sw.compiler.isa_spec import IsaSpec
from sw.compiler.midend.graph_interpreter import eval_graph_int8
from sw.kernels.registry import emit_kernel
from verif.ca_model.npu_ca_model import (
    PRESET_ITER1_RTL_CALIBRATED,
    PRESET_ITER1_VERILATOR,
    CaModel,
    WorkloadMeta,
)
from verif.e2e.test_wp15b_runtime_integration import build_runtime_e2e_binary
from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

PV_WORKER_PY = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"
_SIM_CYCLES_RE = re.compile(r"sim_cycles=(\d+)")


def _env() -> Dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _det_floats(n: int, seed: int, scale: float = 0.08) -> List[float]:
    """Deterministic LCG float generator (matches verif/ca_model/test_ca_model.py baseline)."""
    out: List[float] = []
    x = seed
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFF_FFFF
        out.append((((x % 2001) - 1000) / 1000.0) * scale)
    return out


def _det_ints(n: int, seed: int, lo: int = -16, hi: int = 16) -> List[int]:
    span = hi - lo + 1
    out: List[int] = []
    x = seed
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFF_FFFF
        out.append(lo + (x % span))
    return out


def _build_single_gemm_onnx(
    m: int,
    k: int,
    n: int,
    *,
    seed: int,
    relu: bool = True,
    model_name: str = "single_gemm_int8",
) -> bytes:
    """Build a genuine standard `.onnx` binary for 1-Layer Gemm(transB=1) + Bias (+ optional ReLU)."""
    w_kn = _det_floats(k * n, seed, scale=0.08)
    b_n = _det_floats(n, seed + 1, scale=0.04)
    w_nk = [0.0] * (n * k)
    for ki in range(k):
        row_off = ki * n
        for ni in range(n):
            w_nk[ni * k + ki] = w_kn[row_off + ni]

    gemm_attrs = {
        "alpha": OnnxAttribute("alpha", ATTR_FLOAT, f=1.0),
        "beta": OnnxAttribute("beta", ATTR_FLOAT, f=1.0),
        "transA": OnnxAttribute("transA", ATTR_INT, i=0),
        "transB": OnnxAttribute("transB", ATTR_INT, i=1),
    }
    nodes = [OnnxNode("Gemm", ["X", "W", "B"], ["fc_out" if relu else "Y"], name="fc", attributes=gemm_attrs)]
    if relu:
        nodes.append(OnnxNode("Relu", ["fc_out"], ["Y"], name="relu"))

    graph = OnnxGraph(
        name=model_name,
        nodes=nodes,
        initializers=[
            OnnxTensor("W", [n, k], ONNX_DTYPE_FLOAT, w_nk),
            OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, b_n),
        ],
        inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
        outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
    )
    return encode_onnx_model(OnnxModel(graph=graph))


def _compile_quantized_graph(
    quant_graph: GraphIR,
    quant_data: TensorDataStore,
    *,
    forced_plans: Optional[List[TilePlan]] = None,
    disable_inter_tile_pp: bool = False,
    sku_name: str = "GEN1_4T",
    isa: Optional[IsaSpec] = None,
) -> Tuple[bytes, ScheduleIR, int, GateReport]:
    """Run Pass 3-6 (lower -> 3.1 kernels -> pipe_scheduler -> csr_opt -> static gate -> .npub)
    on a quantized GraphIR, with optional forced TilePlans or inter-tile ping-pong disabled."""
    isa = isa or IsaSpec.load_default()
    sg = quant_graph.subgraphs[0]

    def _no_pp_alloc(alloc: Any, line_count: int, preferred_bg: int, double_slot: bool) -> Any:
        return _orig_alloc_pair(alloc, line_count, preferred_bg, False)

    if forced_plans is not None and disable_inter_tile_pp:
        with (
            patch("sw.compiler.backend.loop_agu_lower.plan_tiling", return_value=forced_plans),
            patch("sw.compiler.backend.loop_agu_lower._alloc_pair", side_effect=_no_pp_alloc),
        ):
            sched_ir, wgt_layout, arena_size = lower_to_schedule_ir(
                sg, quant_graph.tensors, quant_data, sku_name=sku_name, isa=isa
            )
    elif forced_plans is not None:
        with patch("sw.compiler.backend.loop_agu_lower.plan_tiling", return_value=forced_plans):
            sched_ir, wgt_layout, arena_size = lower_to_schedule_ir(
                sg, quant_graph.tensors, quant_data, sku_name=sku_name, isa=isa
            )
    elif disable_inter_tile_pp:
        with patch("sw.compiler.backend.loop_agu_lower._alloc_pair", side_effect=_no_pp_alloc):
            sched_ir, wgt_layout, arena_size = lower_to_schedule_ir(
                sg, quant_graph.tensors, quant_data, sku_name=sku_name, isa=isa
            )
    else:
        sched_ir, wgt_layout, arena_size = lower_to_schedule_ir(
            sg, quant_graph.tensors, quant_data, sku_name=sku_name, isa=isa
        )

    tile_op_lists = [emit_kernel(tile) for tile in sched_ir.tiles]
    spliced = schedule_tiles(tile_op_lists, sched_ir.tiles, append_halt=True)
    opt_ops = optimize_csrs(spliced, isa)
    gate_report = verify_static_gates(opt_ops, isa, sku_name=sku_name, iter1_p1_only=True)
    prog = assemble_ops(opt_ops, isa, subgraph_id=sg.subgraph_id, iter1_p1_only=True)
    npub_blob = pack_npub(
        prog.to_bytes(),
        wgt_bytes=wgt_layout.wgt_bytes,
        const_bytes=wgt_layout.const_bytes,
        isa_major=isa.isa_version["major"],
        isa_minor=isa.isa_version["minor"],
        req_cap_mask=(1 << CSU_CAP_BITS["INT8"]),
        arena_size=arena_size,
        kv_size=0,
    )
    unpack_npub(npub_blob)
    return npub_blob, sched_ir, arena_size, gate_report


def _build_quantized_ffn_2layer_graph(
    m: int,
    d_in: int,
    d_hid: int,
    d_out: int,
    *,
    residual: bool = True,
    seed: int = 301,
) -> Tuple[GraphIR, TensorDataStore, List[int]]:
    """Construct a valid quantized 2-layer FFN/MLP GraphIR for deep-K backend + PVModel testing."""
    w1_i8 = _det_ints(d_in * d_hid, seed, -8, 8)
    b1_i32 = _det_ints(d_hid, seed + 1, -64, 64)
    w2_i8 = _det_ints(d_hid * d_out, seed + 2, -8, 8)
    b2_i32 = _det_ints(d_out, seed + 3, -64, 64)
    x_i8 = _det_ints(m * d_in, seed + 4, -12, 12)

    s1_u16 = [120 + ((i * 7) % 40) for i in range(d_hid)]
    z1_i16 = [0] * d_hid
    s2_u16 = [60 + ((i * 5) % 30) for i in range(d_out)]
    z2_i16 = [0] * d_out

    q_sym = QuantParam(scale=(0.01,), zero_point=(0,), granularity="per_tensor")
    q_w1 = QuantParam(scale=(0.01,) * d_hid, zero_point=(0,) * d_hid, granularity="per_channel")
    q_w2 = QuantParam(scale=(0.01,) * d_out, zero_point=(0,) * d_out, granularity="per_channel")

    tensors = {
        "X": TensorDesc("X", (m, d_in), "INT8", quant=q_sym),
        "W1": TensorDesc("W1", (d_in, d_hid), "INT8", is_const=True, quant=q_w1),
        "B1": TensorDesc("B1", (d_hid,), "INT32", is_const=True),
        "S1": TensorDesc("S1", (d_hid,), "UINT16", is_const=True),
        "Z1": TensorDesc("Z1", (d_hid,), "INT16", is_const=True),
        "H": TensorDesc("H", (m, d_hid), "INT8", quant=q_sym),
        "W2": TensorDesc("W2", (d_hid, d_out), "INT8", is_const=True, quant=q_w2),
        "B2": TensorDesc("B2", (d_out,), "INT32", is_const=True),
        "S2": TensorDesc("S2", (d_out,), "UINT16", is_const=True),
        "Z2": TensorDesc("Z2", (d_out,), "INT16", is_const=True),
        "Y": TensorDesc("Y", (m, d_out), "INT8", quant=q_sym),
    }
    n1 = OpNode(
        "fc1",
        "Linear",
        ("X", "W1", "B1"),
        ("H",),
        {
            "bias_en": True,
            "act_type": "RELU",
            "res_add_en": False,
            "quant_gran": 1,
            "quant_shift": 16,
            "quant_scale_tensor": "S1",
            "quant_zp_tensor": "Z1",
            "round_mode": 0,
            "clamp_min_i16": -128,
            "clamp_max_i16": 127,
        },
    )
    n2_inputs = ("H", "W2", "B2", "X") if residual else ("H", "W2", "B2")
    n2 = OpNode(
        "fc2",
        "Linear",
        n2_inputs,
        ("Y",),
        {
            "bias_en": True,
            "act_type": "NONE",
            "res_add_en": residual,
            "quant_gran": 1,
            "quant_shift": 16,
            "quant_scale_tensor": "S2",
            "quant_zp_tensor": "Z2",
            "round_mode": 0,
            "clamp_min_i16": -128,
            "clamp_max_i16": 127,
        },
    )
    graph = GraphIR(
        f"ffn_{m}x{d_in}x{d_hid}x{d_out}",
        tensors,
        [Subgraph("sg0_npu", "NPU", ["X"], ["Y"], [n1, n2])],
    )
    graph.validate()
    store = TensorDataStore(
        int_tensors={
            "W1": w1_i8,
            "B1": b1_i32,
            "S1": s1_u16,
            "Z1": z1_i16,
            "W2": w2_i8,
            "B2": b2_i32,
            "S2": s2_u16,
            "Z2": z2_i16,
        }
    )
    return graph, store, x_i8


def _assert_4bg_tensor_isolation(tc: unittest.TestCase, tiles: Sequence[TileSpec], tag: str) -> None:
    """Verify every GEMM tile isolates A, B, Out, and Aux into disjoint L1 Bank Groups,
    allowing OPT-I2-06 / L1-XBG cross-BG weight ping-pong (B_slot1 in BG3 alongside light
    bias/scale/zp aux when k_chunks==1 and no residual tensor occupies BG3)."""
    for idx, t in enumerate(tiles):
        if t.op_kind != "gemm_int8":
            continue
        t.validate()
        bg_a = t.l1_bufs["a"].bank_group
        bg_b = t.l1_bufs["b"].bank_group
        bg_out = t.l1_bufs["out"].bank_group
        tc.assertNotEqual(bg_a, bg_b, msg=f"[{tag}] tile {idx}: A and B collide in BG{bg_a}")
        tc.assertNotEqual(bg_a, bg_out, msg=f"[{tag}] tile {idx}: A and Out collide in BG{bg_a}")
        tc.assertNotEqual(bg_b, bg_out, msg=f"[{tag}] tile {idx}: B and Out collide in BG{bg_b}")
        allow_b_slot1_in_bg3 = (
            t.k_chunks == 1
            and (not t.res_add_en)
            and ("res" not in t.l1_bufs)
            and bg_b == 3
        )
        for aux_key in ("bias", "scale", "zp", "res"):
            if aux_key in t.l1_bufs:
                bg_aux = t.l1_bufs[aux_key].bank_group
                if allow_b_slot1_in_bg3 and aux_key in ("bias", "scale", "zp") and bg_aux == 3:
                    # OPT-I2-06 / L1-XBG: B_slot1 shares BG3 with light aux on strictly disjoint lines
                    tc.assertNotIn(
                        bg_aux,
                        (bg_a, bg_out),
                        msg=f"[{tag}] tile {idx}: aux {aux_key!r} (BG{bg_aux}) collides with A/Out ({bg_a}/{bg_out})",
                    )
                else:
                    tc.assertNotIn(
                        bg_aux,
                        (bg_a, bg_b, bg_out),
                        msg=f"[{tag}] tile {idx}: aux {aux_key!r} (BG{bg_aux}) collides with A/B/Out ({bg_a}/{bg_b}/{bg_out})",
                    )


def _quantize_input_x(graph_ir: GraphIR, x_f: Sequence[float]) -> List[int]:
    sx = graph_ir.tensors["X"].quant.scale[0]
    zx = graph_ir.tensors["X"].quant.zero_point[0]
    return [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]


def _verify_pv_0ulp(
    tc: unittest.TestCase,
    npub_blob: bytes,
    graph_ir: GraphIR,
    quant_data: TensorDataStore,
    arena_size: int,
    x_q: Sequence[int],
    m: int,
    n_out: int,
    tag: str,
) -> bytes:
    """Execute `.npub` on PVModel (>4GB base + 64B 0xDE guard tail) and assert 0-ULP vs eval_graph_int8."""
    _hdr, cmd, wgt, const = unpack_npub(npub_blob)
    y_ref_i8 = eval_graph_int8(graph_ir, quant_data, {"X": list(x_q)})["Y"]
    exp_bytes = bytes(v & 0xFF for v in y_ref_i8)

    base = 0x0001_0000_0000
    cmd_p = base
    bw = base + 0x0100_0000
    ba = base + 0x0400_0000
    binp = base + 0x0800_0000
    bout = base + 0x0A00_0000
    bconst = base + 0x0C00_0000

    mem = PvMemoryModel()
    mem.write_bytes(cmd_p, cmd)
    mem.write_bytes(bw, wgt)
    mem.write_bytes(ba, bytes(max(64, arena_size)))
    mem.write_bytes(binp, bytes(v & 0xFF for v in x_q))
    mem.write_bytes(bout, bytes([0xDE] * (m * n_out + 64)))
    if const:
        mem.write_bytes(bconst, const)

    res = PVModel().run_job(mem, cmd_p, len(cmd), [bw, ba, 0, 0, binp, bout, bconst, 0])
    tc.assertEqual(res.status, NPU_OK, msg=f"[{tag}] PVModel failed: status={res.status} irq={res.irq_status:#x}")
    got_bytes = mem.read_bytes(bout, m * n_out)
    tc.assertEqual(got_bytes, exp_bytes, msg=f"[{tag}] PVModel output != eval_graph_int8 (non-0-ULP)")
    tc.assertEqual(
        mem.read_bytes(bout + m * n_out, 64),
        bytes([0xDE] * 64),
        msg=f"[{tag}] PVModel overwrote 64B 0xDE output guard tail",
    )
    return exp_bytes


def _verify_verilator_rtl_0ulp(
    tc: unittest.TestCase,
    *,
    tag: str,
    npub_blob: bytes,
    graph_ir: GraphIR,
    quant_data: TensorDataStore,
    x_q: Sequence[int],
    exe_k8: pathlib.Path,
    exe_k2: pathlib.Path,
) -> Tuple[int, int]:
    """Run real Host C/C++ Runtime + PVBackend + Verilator RTL (`K0=8` & `K0=2`), asserting 4-way 0-ULP."""
    y_ref_i8 = eval_graph_int8(graph_ir, quant_data, {"X": list(x_q)})["Y"]
    exp_bytes = bytes(v & 0xFF for v in y_ref_i8)
    in_bytes = bytes(v & 0xFF for v in x_q)

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        npub_p = td_p / f"{tag}.npub"
        in_p = td_p / f"{tag}_in.bin"
        exp_p = td_p / f"{tag}_exp.bin"
        out_k8_p = td_p / f"{tag}_out_k8.bin"
        out_pv_p = td_p / f"{tag}_out_pv.bin"
        out_k2_p = td_p / f"{tag}_out_k2.bin"

        npub_p.write_bytes(npub_blob)
        in_p.write_bytes(in_bytes)
        exp_p.write_bytes(exp_bytes)

        p8 = subprocess.run(
            [str(exe_k8), str(npub_p), str(in_p), str(exp_p), str(PV_WORKER_PY), "8", str(out_k8_p), str(out_pv_p)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=_env(),
        )
        tc.assertEqual(p8.returncode, 0, msg=f"[{tag}] Verilator K0=8 failed:\n{p8.stdout}\n{p8.stderr}")

        p2 = subprocess.run(
            [str(exe_k2), str(npub_p), str(in_p), str(exp_p), str(PV_WORKER_PY), "2", str(out_k2_p)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            env=_env(),
        )
        tc.assertEqual(p2.returncode, 0, msg=f"[{tag}] Verilator K0=2 failed:\n{p2.stdout}\n{p2.stderr}")

        out_pv = out_pv_p.read_bytes()
        out_k8 = out_k8_p.read_bytes()
        out_k2 = out_k2_p.read_bytes()
        tc.assertEqual(out_pv, exp_bytes, msg=f"[{tag}] PVBackend != eval_graph_int8")
        tc.assertEqual(out_k8, out_pv, msg=f"[{tag}] Verilator RTL(K0=8) != PVBackend")
        tc.assertEqual(out_k2, out_k8, msg=f"[{tag}] Verilator RTL(K0=2) != Verilator RTL(K0=8)")

        m8 = _SIM_CYCLES_RE.search(p8.stdout)
        m2 = _SIM_CYCLES_RE.search(p2.stdout)
        tc.assertIsNotNone(m8, msg=f"[{tag}] Missing sim_cycles in K0=8 stdout: {p8.stdout}")
        tc.assertIsNotNone(m2, msg=f"[{tag}] Missing sim_cycles in K0=2 stdout: {p2.stdout}")
        return int(m8.group(1)), int(m2.group(1))


class TestScheduleOptimalitySuite(unittest.TestCase):
    """Independent 4.3 Compiler QA suite verifying scheduler optimality, DDR traffic, L1 efficiency & RTL 0-ULP."""

    exe_k8: pathlib.Path
    exe_k2: pathlib.Path
    ca_verilator: CaModel
    ca_rtl_cal_k8: CaModel
    ca_rtl_cal_k2: CaModel
    isa: IsaSpec

    @classmethod
    def setUpClass(cls) -> None:
        cls.isa = IsaSpec.load_default()
        cls.ca_verilator = CaModel.from_sku("GEN1_4T", profile=PRESET_ITER1_VERILATOR)
        cls.ca_rtl_cal_k8 = CaModel.from_sku("GEN1_4T", profile=PRESET_ITER1_RTL_CALIBRATED)
        cls.ca_rtl_cal_k2 = CaModel.from_sku("KV260_ITER1_K2", profile=PRESET_ITER1_RTL_CALIBRATED)
        cls.exe_k8 = build_runtime_e2e_binary(phys_k0=8, axi_data_w=256)
        cls.exe_k2 = build_runtime_e2e_binary(phys_k0=2, axi_data_w=128)

    def test_01_ffn_256x512x256_ca_optimality_and_competing_tilings(self) -> None:
        """Class 1: 256x512x256 FFN single layer — enumerate competing tilings on CaModel(PRESET_ITER1_VERILATOR)."""
        m, k, n = 256, 512, 256
        onnx_blob = _build_single_gemm_onnx(m, k, n, seed=101, model_name="ffn_256x512x256")
        x_f = _det_floats(m * k, 201, scale=0.8)
        npub_opt, art_opt = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

        tiles_opt = art_opt.schedule_ir.tiles
        self.assertTrue(art_opt.gate_report.passed)
        self.assertGreater(tiles_opt[0].k_tile, 256, msg="Expected uncapped K_t > 256 on 256x512x256")
        self.assertEqual(tiles_opt[0].k_chunks, 1)
        _assert_4bg_tensor_isolation(self, tiles_opt, "ffn_256x512x256")

        meta = WorkloadMeta(name="ffn_256x512x256", effective_macs=m * k * n)
        res_opt_v = self.ca_verilator.simulate_npub(npub_opt, meta=meta)
        res_opt_rtl = self.ca_rtl_cal_k8.simulate_npub(npub_opt, meta=meta)

        # Gate 1 (OPT-I2-06 / L1-XBG + Phase 2A-1 CA): cross-BG BG1<->BG3 crushes L1 conflict_rate < 1%
        # on BOTH PRESET_ITER1_VERILATOR and PRESET_PHASE2A_RTL_CALIBRATED!
        self.assertLess(
            res_opt_rtl.l1.conflict_rate,
            0.01,
            msg=f"256x512x256 PHASE2A_RTL conflict_rate={res_opt_rtl.l1.conflict_rate:.4f} >= 1%",
        )
        self.assertLess(
            res_opt_v.l1.conflict_rate,
            0.01,
            msg=f"256x512x256 VERILATOR conflict_rate={res_opt_v.l1.conflict_rate:.4f} >= 1%",
        )

        # Enumerate competing legal tilings (reusing quantized GraphIR to keep regression fast)
        node_name = art_opt.graph_ir.subgraphs[0].nodes[0].name
        competing_specs = [
            ("naive_16x64x16_MN_nopp", 16, 64, 16, "MN", True),
            ("old_kt256_64x256x64_MN_nopp", 64, 256, 64, "MN", True),
            ("old_kt256_64x256x64_MN_pp", 64, 256, 64, "MN", False),
            ("old_kt256_128x256x32_MN_pp", 128, 256, 32, "MN", False),
            ("same_tile_128x512x32_MN_nopp", 128, 512, 32, "MN", True),
            ("cand_64x512x64_MN_nopp", 64, 512, 64, "MN", True),
            ("cand_64x512x64_MN_pp", 64, 512, 64, "MN", False),
            ("cand_64x512x64_NM_pp", 64, 512, 64, "NM", False),
            ("cand_32x512x128_NM_pp", 32, 512, 128, "NM", False),
            ("cand_32x512x128_MN_pp", 32, 512, 128, "MN", False),
            ("cand_128x512x32_NM_pp", 128, 512, 32, "NM", False),
            ("cand_64x512x32_MN_pp", 64, 512, 32, "MN", False),
            ("cand_32x512x64_NM_pp", 32, 512, 64, "NM", False),
        ]

        results: Dict[str, Any] = {}
        for label, mt, kt, nt, order, no_pp in competing_specs:
            plan = TilePlan(
                node_name=node_name,
                op_kind="gemm_int8",
                m_total=m,
                n_total=n,
                k_total=k,
                m_tile=mt,
                n_tile=nt,
                k_tile=kt,
                m_chunks=ceil_div(m, mt),
                n_chunks=ceil_div(n, nt),
                k_chunks=ceil_div(k, kt),
                loop_order=order,
            )
            nb, _sir, _arena, gate = _compile_quantized_graph(
                art_opt.graph_ir,
                art_opt.quant_data,
                forced_plans=[plan],
                disable_inter_tile_pp=no_pp,
                isa=self.isa,
            )
            self.assertTrue(gate.passed, msg=f"Competing plan {label} failed static gates")
            results[label] = self.ca_verilator.simulate_npub(nb, meta=meta)

        # No-ping-pong baseline on identical tile MUST have strictly 0 L1 bank conflict on VERILATOR
        res_nopp = results["same_tile_128x512x32_MN_nopp"]
        self.assertEqual(res_nopp.l1.total_conflict_stall_cycles, 0)
        self.assertLess(
            res_opt_v.total_cycles,
            res_nopp.total_cycles,
            msg="Inter-tile ping-pong must strictly beat non-ping-pong on same tile",
        )

        # Gate 2: DDR read traffic drop vs old K_t <= 256 (64,256,64) >= 40%
        rd_old = results["old_kt256_64x256x64_MN_nopp"].axi.read_bytes
        rd_opt = res_opt_v.axi.read_bytes
        rd_drop_ratio = (rd_old - rd_opt) / rd_old
        self.assertGreaterEqual(
            rd_drop_ratio,
            0.40,
            msg=f"DDR read drop vs old K_t<=256 is {rd_drop_ratio*100:.1f}% < 40% ({rd_opt} vs {rd_old})",
        )

        # Gate 3a: Speedup vs naive small tile (16,64,16) >= 4x
        cyc_naive = results["naive_16x64x16_MN_nopp"].total_cycles
        speedup_vs_naive = cyc_naive / res_opt_v.total_cycles
        self.assertGreaterEqual(
            speedup_vs_naive,
            4.0,
            msg=f"Speedup vs naive (16,64,16) is {speedup_vs_naive:.2f}x < 4.0x",
        )

        # Gate 3b: Within <= 5% of global best enumerated candidate
        best_enum_cyc = min([res_opt_v.total_cycles] + [r.total_cycles for r in results.values()])
        rel_gap = (res_opt_v.total_cycles - best_enum_cyc) / best_enum_cyc
        self.assertLessEqual(
            rel_gap,
            0.05,
            msg=f"Tiler cycle gap vs best enumerated candidate is {rel_gap*100:.2f}% > 5.0%",
        )

        # Gate 3c: CaModel measured MFU >= 55%
        self.assertGreaterEqual(
            res_opt_v.mfu_effective,
            0.55,
            msg=f"256x512x256 CaModel MFU={res_opt_v.mfu_effective*100:.2f}% < 55%",
        )

    def test_02_tall_256x64x64_b_stationary_nm_ca_and_verilator_rtl_0ulp(self) -> None:
        """Class 2: Tall 256x64x64 — auto B-stationary 'NM' beats forced 'MN' & passes Verilator RTL K0=8/2 0-ULP."""
        m, k, n = 256, 64, 64
        onnx_blob = _build_single_gemm_onnx(m, k, n, seed=102, model_name="tall_256x64x64")
        x_f = _det_floats(m * k, 202, scale=0.8)
        npub_nm, art_nm = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

        tiles = art_nm.schedule_ir.tiles
        self.assertTrue(art_nm.gate_report.passed)
        self.assertEqual(tiles[0].extra["loop_order"], "NM")
        self.assertEqual(tiles[0].k_chunks, 1)
        self.assertGreater(len(tiles), 1)
        self.assertEqual([bool(t.extra["b_in_l1"]) for t in tiles], [i > 0 for i in range(len(tiles))])
        self.assertEqual([bool(t.extra["bias_in_l1"]) for t in tiles], [i > 0 for i in range(len(tiles))])
        self.assertEqual([bool(t.extra["quant_l1_loaded"]) for t in tiles], [i > 0 for i in range(len(tiles))])
        _assert_4bg_tensor_isolation(self, tiles, "tall_256x64x64_nm")

        meta = WorkloadMeta(name="tall_256x64x64", effective_macs=m * k * n)
        res_nm_v = self.ca_verilator.simulate_npub(npub_nm, meta=meta)
        res_nm_rtl = self.ca_rtl_cal_k8.simulate_npub(npub_nm, meta=meta)
        self.assertEqual(res_nm_v.l1.total_conflict_stall_cycles, 0)
        # Phase 2A-1 CA models real M3/M4 4-line atomic BG contention on pipelined tiles
        self.assertLess(res_nm_rtl.l1.conflict_rate, 0.12)

        # Compare against forced "MN" (both same tile and 64x64x64 best MN)
        node_name = art_nm.graph_ir.subgraphs[0].nodes[0].name
        for mt_mn in (tiles[0].m_tile, 64):
            plan_mn = TilePlan(
                node_name=node_name,
                op_kind="gemm_int8",
                m_total=m,
                n_total=n,
                k_total=k,
                m_tile=mt_mn,
                n_tile=64,
                k_tile=64,
                m_chunks=ceil_div(m, mt_mn),
                n_chunks=1,
                k_chunks=1,
                loop_order="MN",
            )
            nb_mn, _, _, gate_mn = _compile_quantized_graph(
                art_nm.graph_ir, art_nm.quant_data, forced_plans=[plan_mn], isa=self.isa
            )
            self.assertTrue(gate_mn.passed)
            res_mn_v = self.ca_verilator.simulate_npub(nb_mn, meta=meta)
            self.assertLess(
                res_nm_v.axi.read_bytes,
                int(res_mn_v.axi.read_bytes * 0.70),
                msg=f"NM DDR read ({res_nm_v.axi.read_bytes}) not >=30% lower than MN(mt={mt_mn}) ({res_mn_v.axi.read_bytes})",
            )
            self.assertLess(
                res_nm_v.total_cycles,
                int(res_mn_v.total_cycles * 0.75),
                msg=f"NM cycles ({res_nm_v.total_cycles}) not >=25% faster than MN(mt={mt_mn}) ({res_mn_v.total_cycles})",
            )

        # Live Verilator RTL (K0=8 & K0=2) 4-way 0-ULP sign-off
        x_q = _quantize_input_x(art_nm.graph_ir, x_f)
        cyc_k8, cyc_k2 = _verify_verilator_rtl_0ulp(
            self,
            tag="tall_256x64x64_nm",
            npub_blob=npub_nm,
            graph_ir=art_nm.graph_ir,
            quant_data=art_nm.quant_data,
            x_q=x_q,
            exe_k8=self.exe_k8,
            exe_k2=self.exe_k2,
        )
        self.assertGreater(cyc_k8, 0)
        self.assertGreater(cyc_k2, cyc_k8)

    def test_03_wide_64x64x256_a_stationary_mn_ca_and_verilator_rtl_0ulp(self) -> None:
        """Class 3: Wide 64x64x256 — auto A-stationary 'MN' beats forced 'NM' & passes Verilator RTL K0=8/2 0-ULP."""
        m, k, n = 64, 64, 256
        onnx_blob = _build_single_gemm_onnx(m, k, n, seed=103, model_name="wide_64x64x256")
        x_f = _det_floats(m * k, 203, scale=0.8)
        npub_mn, art_mn = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

        tiles = art_mn.schedule_ir.tiles
        self.assertTrue(art_mn.gate_report.passed)
        self.assertEqual(tiles[0].extra["loop_order"], "MN")
        self.assertEqual(tiles[0].k_chunks, 1)
        self.assertGreater(len(tiles), 1)
        self.assertEqual([bool(t.extra["a_in_l1"]) for t in tiles], [i > 0 for i in range(len(tiles))])
        _assert_4bg_tensor_isolation(self, tiles, "wide_64x64x256_mn")

        meta = WorkloadMeta(name="wide_64x64x256", effective_macs=m * k * n)
        res_mn_v = self.ca_verilator.simulate_npub(npub_mn, meta=meta)
        res_mn_rtl = self.ca_rtl_cal_k8.simulate_npub(npub_mn, meta=meta)
        self.assertEqual(res_mn_v.l1.total_conflict_stall_cycles, 0)
        self.assertLess(res_mn_rtl.l1.conflict_rate, 0.02)

        # Compare against forced "NM" (both same tile and 32x64x64 NM)
        node_name = art_mn.graph_ir.subgraphs[0].nodes[0].name
        for mt_nm, nt_nm in ((tiles[0].m_tile, tiles[0].n_tile), (32, 64)):
            plan_nm = TilePlan(
                node_name=node_name,
                op_kind="gemm_int8",
                m_total=m,
                n_total=n,
                k_total=k,
                m_tile=mt_nm,
                n_tile=nt_nm,
                k_tile=64,
                m_chunks=ceil_div(m, mt_nm),
                n_chunks=ceil_div(n, nt_nm),
                k_chunks=1,
                loop_order="NM",
            )
            nb_nm, _, _, gate_nm = _compile_quantized_graph(
                art_mn.graph_ir, art_mn.quant_data, forced_plans=[plan_nm], isa=self.isa
            )
            self.assertTrue(gate_nm.passed)
            res_nm_v = self.ca_verilator.simulate_npub(nb_nm, meta=meta)
            self.assertLess(
                res_mn_v.axi.read_bytes,
                int(res_nm_v.axi.read_bytes * 0.70),
                msg=f"MN DDR read ({res_mn_v.axi.read_bytes}) not >=30% lower than NM({mt_nm}x{nt_nm}) ({res_nm_v.axi.read_bytes})",
            )
            self.assertLess(
                res_mn_v.total_cycles,
                int(res_nm_v.total_cycles * 0.85),
                msg=f"MN cycles ({res_mn_v.total_cycles}) not >=15% faster than NM({mt_nm}x{nt_nm}) ({res_nm_v.total_cycles})",
            )

        # Live Verilator RTL (K0=8 & K0=2) 4-way 0-ULP sign-off
        x_q = _quantize_input_x(art_mn.graph_ir, x_f)
        cyc_k8, cyc_k2 = _verify_verilator_rtl_0ulp(
            self,
            tag="wide_64x64x256_mn",
            npub_blob=npub_mn,
            graph_ir=art_mn.graph_ir,
            quant_data=art_mn.quant_data,
            x_q=x_q,
            exe_k8=self.exe_k8,
            exe_k2=self.exe_k2,
        )
        self.assertGreater(cyc_k8, 0)
        self.assertGreater(cyc_k2, cyc_k8)

    def test_04_mlp_64x192x192_res_inter_tile_pp_arena_and_verilator_rtl(self) -> None:
        """Class 4: mlp_64x192x192_res (Inter-Tile PP + EXT_BASE_1 Arena) — Verilator K0=8/2 0-ULP & speedup vs 25,897/36,450."""
        m, di, dh, do = 64, 192, 192, 192
        w1, b1 = _det_floats(di * dh, 11), _det_floats(dh, 12)
        w2, b2 = _det_floats(dh * do, 13), _det_floats(do, 14)
        x_f = _det_floats(m * di, 15, scale=0.8)
        onnx_blob = build_mlp_2layer_onnx(m, di, dh, do, w1, b1, w2, b2, residual=True, trans_b=True)
        npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

        tiles = art.schedule_ir.tiles
        self.assertTrue(art.gate_report.passed)
        self.assertGreater(art.arena_size, 0, msg="Expected EXT_BASE_1 DDR Activation Arena > 0")
        self.assertGreaterEqual(len(tiles), 6)
        _assert_4bg_tensor_isolation(self, tiles, "mlp_64x192x192_res")

        # Verify inter-tile ping-pong actually alternates disjoint B and Out L1 slots within each layer
        for node_idx in (0, 1):
            layer_tiles = [t for t in tiles if t.extra["node_idx"] == node_idx]
            self.assertGreaterEqual(len(layer_tiles), 2)
            self.assertNotEqual(
                layer_tiles[0].l1_bufs["b"].base_line,
                layer_tiles[1].l1_bufs["b"].base_line,
                msg=f"Layer {node_idx} missing B inter-tile ping-pong slots",
            )
            self.assertNotEqual(
                layer_tiles[0].l1_bufs["out"].base_line,
                layer_tiles[1].l1_bufs["out"].base_line,
                msg=f"Layer {node_idx} missing Out inter-tile ping-pong slots",
            )

        meta = WorkloadMeta(name="mlp_64x192x192_res", effective_macs=m * di * dh + m * dh * do)
        res_v = self.ca_verilator.simulate_npub(npub_blob, meta=meta)
        res_c8 = self.ca_rtl_cal_k8.simulate_npub(npub_blob, meta=meta)
        res_c2 = self.ca_rtl_cal_k2.simulate_npub(npub_blob, meta=meta)

        self.assertLess(res_c8.l1.conflict_rate, 0.12)
        self.assertLess(res_c2.l1.conflict_rate, 0.05)
        self.assertLess(res_v.l1.conflict_rate, 0.10)
        # Significant CA improvement over pre-Scheme-1 calibrated baseline (25,160 / 35,707)
        self.assertLess(res_c8.total_cycles, int(25_160 * 0.85))
        self.assertLess(res_c2.total_cycles, int(35_707 * 0.85))

        # Live Verilator RTL (K0=8 & K0=2) 0-ULP + significant speedup vs pre-Scheme-1 RTL baseline (25,897 / 36,450)
        x_q = _quantize_input_x(art.graph_ir, x_f)
        rtl_k8, rtl_k2 = _verify_verilator_rtl_0ulp(
            self,
            tag="mlp_64x192x192_res",
            npub_blob=npub_blob,
            graph_ir=art.graph_ir,
            quant_data=art.quant_data,
            x_q=x_q,
            exe_k8=self.exe_k8,
            exe_k2=self.exe_k2,
        )
        self.assertLess(
            rtl_k8,
            int(25_897 * 0.90),
            msg=f"mlp_64x192x192_res RTL K0=8 ({rtl_k8}) did not drop >=10% below pre-opt baseline 25,897",
        )
        self.assertLess(
            rtl_k2,
            int(36_450 * 0.90),
            msg=f"mlp_64x192x192_res RTL K0=2 ({rtl_k2}) did not drop >=10% below pre-opt baseline 36,450",
        )

    def test_05_deep_k_reduction_64x384x64_64x384x128_and_128x384x1536x384(self) -> None:
        """Class 5: Deep-K reduction — 64x384x64, 64x384x128 (K_t=384, kc=1) & 128x384x1536x384 (L1 kc=1 + L2 kc=6 @AGU0..5)."""
        # 5a) 64x384x64: single-output tile where auto k_chunks=2 (K_t=192) beats forced k_chunks=1 (K_t=384),
        #     and BOTH pass 0-race + PVModel 0-ULP.
        onnx_5a = _build_single_gemm_onnx(64, 384, 64, seed=105, model_name="deepk_64x384x64")
        x_5a = _det_floats(64 * 384, 205, scale=0.8)
        nb_5a, art_5a = compile_onnx_to_npub(onnx_5a, [{"X": x_5a}])
        self.assertTrue(art_5a.gate_report.passed)
        t5a = art_5a.schedule_ir.tiles[0]
        self.assertEqual((t5a.m_tile, t5a.k_tile, t5a.n_tile, t5a.k_chunks), (64, 192, 64, 2))
        _assert_4bg_tensor_isolation(self, art_5a.schedule_ir.tiles, "deepk_64x384x64")

        meta_5a = WorkloadMeta(name="deepk_64x384x64", effective_macs=64 * 384 * 64)
        res_5a_v = self.ca_verilator.simulate_npub(nb_5a, meta=meta_5a)
        res_5a_rtl = self.ca_rtl_cal_k8.simulate_npub(nb_5a, meta=meta_5a)
        self.assertLess(res_5a_rtl.l1.conflict_rate, 0.20)
        self.assertLess(res_5a_v.l1.conflict_rate, 0.10)

        # Forced K_t=384, k_chunks=1 on 64x384x64: verify uncapped K_t=384 is legal, 0-conflict, 0-ULP,
        # and that auto k_chunks=2 genuinely beat it in CaModel cycles!
        plan_kt384 = TilePlan(
            node_name=art_5a.graph_ir.subgraphs[0].nodes[0].name,
            op_kind="gemm_int8",
            m_total=64,
            n_total=64,
            k_total=384,
            m_tile=64,
            n_tile=64,
            k_tile=384,
            m_chunks=1,
            n_chunks=1,
            k_chunks=1,
            loop_order="MN",
        )
        nb_5a_kc1, sir_5a_kc1, arena_5a_kc1, gate_5a_kc1 = _compile_quantized_graph(
            art_5a.graph_ir, art_5a.quant_data, forced_plans=[plan_kt384], isa=self.isa
        )
        self.assertTrue(gate_5a_kc1.passed)
        self.assertEqual(sir_5a_kc1.tiles[0].k_tile, 384)
        self.assertEqual(sir_5a_kc1.tiles[0].k_chunks, 1)
        res_5a_kc1_v = self.ca_verilator.simulate_npub(nb_5a_kc1, meta=meta_5a)
        self.assertEqual(res_5a_kc1_v.l1.total_conflict_stall_cycles, 0)
        self.assertLess(res_5a_v.total_cycles, res_5a_kc1_v.total_cycles)

        x_5a_q = _quantize_input_x(art_5a.graph_ir, x_5a)
        _verify_pv_0ulp(self, nb_5a, art_5a.graph_ir, art_5a.quant_data, art_5a.arena_size, x_5a_q, 64, 64, "64x384x64_auto")
        _verify_pv_0ulp(
            self, nb_5a_kc1, art_5a.graph_ir, art_5a.quant_data, arena_5a_kc1, x_5a_q, 64, 64, "64x384x64_kt384"
        )

        # 5b) 64x384x128: multi-output tile where tiler automatically unlocks K_t=384, k_chunks=1
        onnx_5b = _build_single_gemm_onnx(64, 384, 128, seed=106, model_name="deepk_64x384x128")
        x_5b = _det_floats(64 * 384, 206, scale=0.8)
        nb_5b, art_5b = compile_onnx_to_npub(onnx_5b, [{"X": x_5b}])
        self.assertTrue(art_5b.gate_report.passed)
        t5b = art_5b.schedule_ir.tiles[0]
        self.assertEqual((t5b.k_tile, t5b.k_chunks), (384, 1))
        _assert_4bg_tensor_isolation(self, art_5b.schedule_ir.tiles, "deepk_64x384x128")
        meta_5b = WorkloadMeta(name="deepk_64x384x128", effective_macs=64 * 384 * 128)
        self.assertLess(self.ca_rtl_cal_k8.simulate_npub(nb_5b, meta=meta_5b).l1.conflict_rate, 0.01)
        self.assertLess(self.ca_verilator.simulate_npub(nb_5b, meta=meta_5b).l1.conflict_rate, 0.01)
        _verify_pv_0ulp(
            self,
            nb_5b,
            art_5b.graph_ir,
            art_5b.quant_data,
            art_5b.arena_size,
            _quantize_input_x(art_5b.graph_ir, x_5b),
            64,
            128,
            "64x384x128_kt384",
        )

        # 5c) 128x384x1536x384 2-layer residual FFN: Layer 1 unlocks K_t=384 (kc=1),
        #     Layer 2 exercises k_chunks=6 K-loop @AGU0..5 double-buffering (0 race + PVModel 0-ULP).
        g_5c, d_5c, x_5c_q = _build_quantized_ffn_2layer_graph(128, 384, 1536, 384, residual=True, seed=305)
        nb_5c, sir_5c, arena_5c, gate_5c = _compile_quantized_graph(g_5c, d_5c, isa=self.isa)
        self.assertTrue(gate_5c.passed)
        self.assertGreater(arena_5c, 0)
        _assert_4bg_tensor_isolation(self, sir_5c.tiles, "ffn_128x384x1536x384")

        l1_tiles = [t for t in sir_5c.tiles if t.extra["node_idx"] == 0]
        l2_tiles = [t for t in sir_5c.tiles if t.extra["node_idx"] == 1]
        self.assertEqual((l1_tiles[0].k_tile, l1_tiles[0].k_chunks), (384, 1))
        self.assertEqual((l2_tiles[0].k_tile, l2_tiles[0].k_chunks), (256, 6))
        self.assertEqual(l2_tiles[0].agu_slots, (0, 1, 2, 3, 4, 5))
        self.assertGreater(l2_tiles[0].l1_bufs["a"].pp_xor, 0)
        self.assertGreater(l2_tiles[0].l1_bufs["b"].pp_xor, 0)

        meta_5c = WorkloadMeta(name="ffn_128x384x1536x384", effective_macs=128 * 384 * 1536 + 128 * 1536 * 384)
        res_5c_v = self.ca_verilator.simulate_npub(nb_5c, meta=meta_5c)
        res_5c_rtl = self.ca_rtl_cal_k8.simulate_npub(nb_5c, meta=meta_5c)
        self.assertLess(res_5c_rtl.l1.conflict_rate, 0.20)
        self.assertLess(res_5c_v.l1.conflict_rate, 0.10)
        self.assertGreaterEqual(res_5c_v.mfu_effective, 0.55)

        _verify_pv_0ulp(self, nb_5c, g_5c, d_5c, arena_5c, x_5c_q, 128, 384, "ffn_128x384x1536x384")

    def test_06_small_residual_mlp_16x64x64_and_13x48x48_l1_cascading_no_regression(self) -> None:
        """Class 6: Small residual MLPs (16x64x64 & 13x48x48) — single-tile L1 Cascading (arena_size==0) zero regression."""
        cases = [
            # Updated +3 cyc from pre-v1.6 (616/1695 & 362/1038) to reflect v1.6 mac_pe 3-stage
            # DSP48E2 pipeline drain depth D_pipe=3 (mxu_pipe_drain_cycles=3 in ca_model/sku_config.py):
            # Layer 1 MXU_GEMM is on the critical path (+3 cyc), whereas Layer 2 MXU_GEMM's +3 cyc
            # drain is completely hidden behind the parallel residual TMA_LOAD_2D (slack >= 3 cyc).
            ("mlp_16x64x64_res", 16, 64, 64, 64, 619, 1698),
            ("mlp_13x48x48_tail", 13, 48, 32, 48, 365, 1041),
        ]
        for label, m, di, dh, do, max_ca_v, max_ca_rtl in cases:
            with self.subTest(workload=label):
                w1, b1 = _det_floats(di * dh, 11), _det_floats(dh, 12)
                w2, b2 = _det_floats(dh * do, 13), _det_floats(do, 14)
                x_f = _det_floats(m * di, 15, scale=0.8)
                onnx_blob = build_mlp_2layer_onnx(m, di, dh, do, w1, b1, w2, b2, residual=True, trans_b=True)
                npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

                tiles = art.schedule_ir.tiles
                self.assertTrue(art.gate_report.passed)
                self.assertEqual(art.arena_size, 0, msg=f"{label}: expected L1 Cascading arena_size == 0")
                self.assertEqual(len(tiles), 2, msg=f"{label}: expected 1x1x1 single-tile per layer")
                self.assertEqual([bool(t.extra["a_in_l1"]) for t in tiles], [False, True])
                self.assertEqual([bool(t.extra["out_to_ddr"]) for t in tiles], [False, True])
                self.assertEqual([t.k_chunks for t in tiles], [1, 1])
                # Verify BG2 -> BG0 output swap across L1-cascaded layers
                self.assertEqual(tiles[0].l1_bufs["out"].bank_group, 2)
                self.assertEqual(tiles[1].l1_bufs["a"].bank_group, 2)
                self.assertEqual(tiles[1].l1_bufs["out"].bank_group, 0)
                _assert_4bg_tensor_isolation(self, tiles, label)

                meta = WorkloadMeta(name=label, effective_macs=m * di * dh + m * dh * do)
                res_v = self.ca_verilator.simulate_npub(npub_blob, meta=meta)
                res_rtl = self.ca_rtl_cal_k8.simulate_npub(npub_blob, meta=meta)
                self.assertEqual(res_v.l1.total_conflict_stall_cycles, 0)
                self.assertEqual(res_rtl.l1.total_conflict_stall_cycles, 0)
                self.assertLessEqual(res_v.total_cycles, max_ca_v, msg=f"{label}: CA VERILATOR regressed")
                self.assertLessEqual(res_rtl.total_cycles, max_ca_rtl, msg=f"{label}: CA RTL_CAL regressed")

                x_q = _quantize_input_x(art.graph_ir, x_f)
                _verify_pv_0ulp(self, npub_blob, art.graph_ir, art.quant_data, art.arena_size, x_q, m, do, label)

    def test_tc_cmp_eco_04_all_6_cross_bg_pp_xor_and_256x512x256_bg1_bg3_zero_contention(self) -> None:
        """TC-CMP-ECO-04: SW-ECO-02 / OPT-I2-06 all C(4,2)=6 cross-BG pp_xor pairs (256KB & 512KB L1,
        incl. 2-bit BG1<->BG2 0x1800) AND Linear(256,512,256) BG1<->BG3 L1 conflict < 1% with positive
        gain over same-BG allocation + PVModel 0-ULP."""
        from sw.compiler.backend.l1_allocator import L1ArenaAllocator
        from sw.compiler.ir.npu_isa_v1 import CsrId, PipeId
        from sw.compiler.ir.schedule_ir import L1Slice
        from sw.kernels.base import (
            agu_alias,
            agu_init_l1,
            cfg_seti,
            halt_op,
            pack_csr_tma_shape,
            pack_csr_tma_stride,
            tma_load_2d_lit,
        )

        # Part 1: Verify all C(4,2)=6 cross-BG ping-pong pairs at both 256 KB (2048 L/BG) & 512 KB (4096 L/BG)
        expected_pairs = [
            (0, 1, 0x0800, 0x1000),
            (0, 2, 0x1000, 0x2000),
            (0, 3, 0x1800, 0x3000),
            (1, 2, 0x1800, 0x3000),
            (1, 3, 0x1000, 0x2000),
            (2, 3, 0x0800, 0x1000),
        ]
        for l1_kb, sku_name, max_lines in ((256, "GEN1_4T", 8192), (512, "GEN2_20T", 16384)):
            bg_lines = max_lines // 4
            for bg_a, bg_b, mask_256, mask_512 in expected_pairs:
                exp_mask = mask_256 if l1_kb == 256 else mask_512
                with self.subTest(l1_kb=l1_kb, pair=f"BG{bg_a}<->BG{bg_b}"):
                    alloc = L1ArenaAllocator(l1_kb=l1_kb)
                    # Pre-occupy 16 lines at head of bg_b (simulating aux table) to verify non-zero rel_off%4==0!
                    alloc.alloc_slice(16, preferred_bg=bg_b, is_ping_pong=False)
                    sl = alloc.alloc_slice(512, preferred_bg=bg_a, is_ping_pong=True, pong_bg=bg_b)
                    self.assertEqual(sl.bank_group, bg_a)
                    self.assertEqual(sl.pong_bank_group, bg_b)
                    self.assertEqual(sl.pp_xor, exp_mask)
                    self.assertEqual((sl.base_line % bg_lines) % 4, 0)
                    self.assertEqual((sl.base_line ^ sl.pp_xor) // bg_lines, bg_b)
                    sl.validate_pp_xor(require_canonical=True)

                    # Validate in TileSpec (non-ACC relu_int8 to test large 512-line slices cleanly)
                    ts = TileSpec(
                        op_kind="relu_int8",
                        m_tile=16,
                        n_tile=16,
                        k_tile=1,
                        k_chunks=1,
                        act_dtype="INT8",
                        wgt_dtype="INT8",
                        out_dtype="INT8",
                        l1_bufs={"a": sl},
                        acc_bank_id=0,
                        ext_base_ids={"a": 4},
                    )
                    ts.validate(l1_max_lines=max_lines)

                    # Verify static gate accepts both ping and 180-deg pong deref for 2-bit & 1-bit masks
                    for init_addr in (sl.base_line, sl.base_line ^ sl.pp_xor):
                        ops = [
                            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
                            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                            agu_init_l1(0, init_addr, pp_xor=sl.pp_xor),
                            tma_load_2d_lit(4, agu_alias(0), 0),
                            halt_op(),
                        ]
                        rep = verify_static_gates(ops, self.isa, sku_name=sku_name, iter1_p1_only=True)
                        self.assertTrue(rep.passed)

        # Part 2: Linear(256, 512, 256) OPT-I2-06 / L1-XBG (auto BG1<->BG3) vs forced same-BG (BG1<->BG1)
        m, k, n = 256, 512, 256
        onnx_blob = _build_single_gemm_onnx(m, k, n, seed=101, model_name="ffn_256x512x256_xbg")
        x_f = _det_floats(m * k, 201, scale=0.8)
        npub_xbg, art_xbg = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])

        b_bgs_xbg = [t.l1_bufs["b"].bank_group for t in art_xbg.schedule_ir.tiles]
        self.assertIn(1, b_bgs_xbg)
        self.assertIn(3, b_bgs_xbg, msg="Expected OPT-I2-06 / L1-XBG to map B_slot1 to BG3")
        _assert_4bg_tensor_isolation(self, art_xbg.schedule_ir.tiles, "ffn_256x512x256_xbg")

        # Compile identical graph with cross-BG disabled (forced same-BG BG1<->BG1)
        orig_alloc_slice = L1ArenaAllocator.alloc_slice
        orig_alloc_rd = L1ArenaAllocator.alloc_for_resource_demand

        def _same_bg_slice(slf: Any, line_count: int, preferred_bg: int, is_ping_pong: bool = False, pong_bg: Any = None, *, align: int = 1) -> Any:
            return orig_alloc_slice(slf, line_count, preferred_bg, is_ping_pong=is_ping_pong, pong_bg=None, align=align)

        def _same_bg_rd(slf: Any, demand: Any, *, pinned_roles: Any = None, double_slot_roles: Any = (), double_slot_pong_bgs: Any = None, pair_allocator: Any = None, budget: Any = None, **kwargs: Any) -> Any:
            return orig_alloc_rd(
                slf, demand, pinned_roles=pinned_roles, double_slot_roles=double_slot_roles,
                double_slot_pong_bgs=None, pair_allocator=pair_allocator, budget=budget, **kwargs,
            )

        with (
            patch.object(L1ArenaAllocator, "alloc_slice", _same_bg_slice),
            patch.object(L1ArenaAllocator, "alloc_for_resource_demand", _same_bg_rd),
        ):
            npub_same, art_same = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])
        self.assertEqual(set(t.l1_bufs["b"].bank_group for t in art_same.schedule_ir.tiles), {1})

        meta = WorkloadMeta(name="ffn_256x512x256_xbg", effective_macs=m * k * n)
        rv_xbg = self.ca_verilator.simulate_npub(npub_xbg, meta=meta)
        rv_same = self.ca_verilator.simulate_npub(npub_same, meta=meta)
        rp_xbg = self.ca_rtl_cal_k8.simulate_npub(npub_xbg, meta=meta)
        rp_same = self.ca_rtl_cal_k8.simulate_npub(npub_same, meta=meta)

        # Assert L1 conflict crushed to < 1% and strict positive gain over same-BG on BOTH CA presets!
        self.assertLess(rv_xbg.l1.conflict_rate, 0.01, msg=f"XBG VERILATOR conflict {rv_xbg.l1.conflict_rate:.4%} >= 1%")
        self.assertGreater(rv_same.l1.conflict_rate, 0.05, msg="Expected same-BG baseline conflict > 5%")
        self.assertLess(rv_xbg.total_cycles, rv_same.total_cycles, msg="XBG must strictly beat same-BG cycles (VER)")
        self.assertGreaterEqual(rv_xbg.mfu_effective, 0.70, msg=f"XBG MFU {rv_xbg.mfu_effective:.4f} < 70%")

        self.assertLess(rp_xbg.l1.conflict_rate, 0.01, msg=f"XBG PHASE2A conflict {rp_xbg.l1.conflict_rate:.4%} >= 1%")
        self.assertLess(rp_xbg.total_cycles, rp_same.total_cycles, msg="XBG must strictly beat same-BG cycles (P2A)")

        # Functional 0-ULP + 0xDE guard verification on PVModel(>4GB)
        x_q = _quantize_input_x(art_xbg.graph_ir, x_f)
        _verify_pv_0ulp(self, npub_xbg, art_xbg.graph_ir, art_xbg.quant_data, art_xbg.arena_size, x_q, m, n, "ffn_256x512x256_xbg")


if __name__ == "__main__":
    unittest.main()
