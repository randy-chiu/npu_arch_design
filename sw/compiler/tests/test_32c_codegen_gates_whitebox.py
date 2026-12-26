"""White-box unit tests for 3.2c Codegen, Pipe Scheduler, CSR Optimizer, 39-ISA Encode/Disasm & .npub Layout.

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §3.2, §3.2.4, §3.3, §4.2.2, §4.3, §5.2.2, §5.2.4, §5.3, §6.2.2, §6.3, §7.2, §7.2.2, §7.2.3
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, sw/compiler/ir/npub_format.py, sw/compiler/ir/machine_ir.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import struct
import tempfile
import unittest
import zlib
from typing import Dict, List, Tuple

from sw.common.shape_key import compute_canonical_jsonc_sha256
from sw.compiler.backend.codegen import (
    assemble_ops,
    compile_onnx_to_npub,
    disassemble_u64,
    pack_program_to_npub,
)
from sw.compiler.backend.csr_optimizer import optimize_csrs
from sw.compiler.backend.pipe_scheduler import (
    EVT_CASC_TO_MXU,
    EVT_CASC_TO_VEC,
    EVT_LUT_RAW,
    EVT_LUT_WAR,
    EVT_MXU2LD_TILE,
    EVT_PPU2LD_AUX,
    EVT_PPU2MXU_ACC0,
    EVT_PPU2MXU_ACC1,
    EVT_ST2LD_DDR,
    EVT_ST2PPU,
    color_event_edges,
    schedule_tiles,
)
from sw.compiler.backend.static_gate import GateReport, verify_static_gates
from sw.compiler.cli import main as cli_main
from sw.compiler.frontend import build_mlp_2layer_onnx
from sw.compiler.ir.machine_ir import CAP_FP16, CAP_IM2COL, CAP_INT8, PHASE2A2_HW_CAP_MASK
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.npub_format import NPUB_HEADER_SIZE, NPUB_MAGIC, pack_npub, unpack_npub
from sw.compiler.ir.op_contract import KernelSegment, SyncAnchor
from sw.compiler.ir.schedule_ir import (
    LUT_SRAM_BASE,
    L1Slice,
    LutSyncEdge,
    TensorBinding,
    TileSpec,
    pack_ext_base5_outputs,
)
from sw.compiler.isa_spec import (
    ISA_JSONC_PATH,
    ITER1_P1_ALLOWED_INSNS,
    PHASE2A2_ALLOWED_INSNS,
    SKU_JSONC_PATH,
    CompilerError,
    IsaSpec,
)
from sw.kernels.tactic_cost_cache import CalibratedTacticCost, TacticCostCache
from sw.kernels.base import (
    KernelOp,
    agu_alias,
    agu_init_ext,
    agu_init_l1,
    agu_step,
    cfg_seti,
    halt_op,
    loop_begin,
    loop_end,
    movi,
    mxu_gemm,
    pack_csr_mxu_shape,
    pack_csr_postop,
    pack_csr_ppu_attr,
    pack_csr_quant,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_stride,
    pack_csr_vec_shape,
    ppu_store,
    set_event,
    tma_load_2d_agu,
    tma_load_2d_lit,
    tma_store_2d_lit,
    vec_add,
    vec_max,
    wait_event,
)
from sw.kernels.registry import emit_kernel, emit_kernel_segment


def _det_vals(n: int, seed: int = 29, scale: float = 0.08) -> List[float]:
    out: List[float] = []
    x = seed
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFF_FFFF
        out.append((((x % 2001) - 1000) / 1000.0) * scale)
    return out


def _make_gemm_tile(
    *,
    acc_bank_id: int = 0,
    a_base: int = 0x0000,
    b_base: int = 0x0800,
    out_base: int = 0x1000,
    bias_base: int = 0x1800,
    bias_en: bool = True,
    out_to_ddr: bool = True,
    a_in_l1: bool = False,
    out_ext_base: int = 5,
    a_ext_base: int = 4,
    out_tensor: str = "Y",
    in_tensors: List[str] | None = None,
) -> TileSpec:
    l1_bufs = {
        "a": L1Slice(a_base, 16, bank_group=a_base // 2048),
        "b": L1Slice(b_base, 8, bank_group=b_base // 2048),
        "out": L1Slice(out_base, 16, bank_group=out_base // 2048),
    }
    ext_base_ids = {"b": 0}
    if not a_in_l1:
        ext_base_ids["a"] = a_ext_base
    if out_to_ddr:
        ext_base_ids["out"] = out_ext_base
    if bias_en:
        l1_bufs["bias"] = L1Slice(bias_base, 2, bank_group=bias_base // 2048)
        ext_base_ids["bias"] = 0
    return TileSpec(
        op_kind="gemm_int8",
        m_tile=16,
        n_tile=16,
        k_tile=16,
        k_chunks=1,
        act_dtype="INT8",
        wgt_dtype="INT8",
        out_dtype="INT8",
        l1_bufs=l1_bufs,
        acc_bank_id=acc_bank_id,
        ext_base_ids=ext_base_ids,
        bias_en=bias_en,
        extra={
            "m_valid": 16,
            "n_valid": 16,
            "k_last_valid": 16,
            "ext_offsets": {"a": 0, "b": 0, "out": 0, "bias": 0},
            "ext_strides_b": {"a": 16, "out": 16},
            "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 256, "zp_or_l1": 0},
            "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
            "act_zp": 0,
            "out_to_ddr": out_to_ddr,
            "a_in_l1": a_in_l1,
            "out_tensor": out_tensor,
            "in_tensors": in_tensors if in_tensors is not None else ["X", "W"],
            "events": {"tma_to_mxu": 0, "mxu_to_tma": 1, "mxu_to_ppu": 2, "ppu_to_st": 3, "tma_to_ppu": 4},
        },
    )


class Test32cPipeSchedulerAndVectorClockWhitebox(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()

    def test_schedule_tiles_inserts_all_cross_tile_war_events_and_dual_acc_slots(self) -> None:
        # 4 tiles reusing same L1_a/b/out/bias and alternating ACC_BANK0/1:
        # Tile0(ACC0) -> Tile1(ACC1) -> Tile2(ACC0) -> Tile3(ACC1)
        tiles = [_make_gemm_tile(acc_bank_id=(i & 1)) for i in range(4)]
        tile_ops = [emit_kernel(t) for t in tiles]
        spliced = schedule_tiles(tile_ops, tiles, append_halt=True)

        # Must pass exhaustive 5-pipe + Vector-Clock static gates!
        rep = verify_static_gates(spliced, self.isa)
        self.assertTrue(rep.passed)
        # Verify exact cross-tile WAR event slots were injected and exercised
        self.assertGreater(rep.max_in_flight_events[EVT_ST2PPU], 0)        # WAR-1: TMA_ST -> PPU on L1_out
        self.assertGreater(rep.max_in_flight_events[EVT_MXU2LD_TILE], 0)   # WAR-2: MXU -> TMA_LD on L1_a/b
        self.assertGreater(rep.max_in_flight_events[EVT_PPU2LD_AUX], 0)    # WAR-3: PPU -> TMA_LD on L1_bias
        self.assertGreater(rep.max_in_flight_events[EVT_PPU2MXU_ACC0], 0)  # WAR-4: PPU -> MXU on ACC0 (T0->T2)
        self.assertGreater(rep.max_in_flight_events[EVT_PPU2MXU_ACC1], 0)  # WAR-4: PPU -> MXU on ACC1 (T1->T3)
        self.assertTrue(all(v == 0 for v in rep.final_events.values()))

    def test_schedule_tiles_ddr_raw_coalescing_over_16_writer_tiles_never_overflows(self) -> None:
        # Layer 1 writes 20 tiles (> 15 event counter limit!) to EXT_BASE_1 tensor "H1";
        # Layer 2 reads "H1" from EXT_BASE_1.
        # RAW-1 MUST signal EVT_ST2LD_DDR=11 ONLY after the LAST writer tile (writers[-1]), keeping max_in_flight == 1!
        l1_tiles = [
            _make_gemm_tile(acc_bank_id=(i & 1), out_ext_base=1, out_tensor="H1", in_tensors=["X", "W1"])
            for i in range(20)
        ]
        l2_tile = _make_gemm_tile(
            acc_bank_id=0, a_ext_base=1, out_ext_base=5, out_tensor="Y", in_tensors=["H1", "W2"]
        )
        all_tiles = l1_tiles + [l2_tile]
        spliced = schedule_tiles([emit_kernel(t) for t in all_tiles], all_tiles, append_halt=True)

        ddr_raw_sets = [
            op for op in spliced if op.mnemonic == "SET_EVENT" and (op.dst & (1 << EVT_ST2LD_DDR))
        ]
        self.assertEqual(len(ddr_raw_sets), 1)
        rep = verify_static_gates(spliced, self.isa)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.max_in_flight_events[EVT_ST2LD_DDR], 1)

    def test_schedule_tiles_cascading_splits_mxu_and_vec_event_slots(self) -> None:
        # 2-Layer MLP with post-residual Relu (single-tile):
        # Layer1(PPU) -> Layer2(MXU) uses EVT_CASC_TO_MXU=12;
        # Layer2(PPU) -> PostRelu(VEC) uses EVT_CASC_TO_VEC=14 (prevents VEC stealing MXU token!).
        m, d = 16, 64
        blob = build_mlp_2layer_onnx(
            m, d, d, d,
            _det_vals(d * d, 1), _det_vals(d, 2),
            _det_vals(d * d, 3), _det_vals(d, 4),
            residual=True, post_res_relu=True,
        )
        _, art = compile_onnx_to_npub(blob, [{"X": _det_vals(m * d, 5, scale=1.0)}])
        self.assertTrue(art.gate_report.passed)
        self.assertGreater(art.gate_report.max_in_flight_events[EVT_CASC_TO_MXU], 0)
        self.assertGreater(art.gate_report.max_in_flight_events[EVT_CASC_TO_VEC], 0)

    def test_bias_add_loop_exterior_sync_cascading_and_pvmodel_0ulp(self) -> None:
        # RT-P0-01 regression: BiasAdd(16,64) [uses LOOP_BEGIN..LOOP_END around VEC_ADD] -> Relu -> ResidualAdd
        # pure-VEC 3-stage L1 cascading must align SET_EVENT/WAIT_EVENT strictly outside hardware loops.
        from sw.compiler.frontend.onnx_proto import (
            ONNX_DTYPE_FLOAT,
            OnnxGraph,
            OnnxModel,
            OnnxNode,
            OnnxTensor,
            OnnxValueInfo,
            encode_onnx_model,
        )
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

        m, n = 16, 64
        x_f = _det_vals(m * n, seed=101, scale=0.8)
        b_f = _det_vals(n, seed=202, scale=0.2)
        g = OnnxGraph(
            name="bias_relu_res_casc_16x64",
            nodes=[
                OnnxNode("Add", ["X", "B"], ["t_bias"], name="vec_bias"),
                OnnxNode("Relu", ["t_bias"], ["t_relu"], name="vec_relu"),
                OnnxNode("Add", ["t_relu", "X"], ["Y"], name="vec_res"),
            ],
            initializers=[OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, b_f)],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, n])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        onnx_blob = encode_onnx_model(OnnxModel(graph=g))

        # 1) Full compile_onnx_to_npub pipeline
        npub_blob, art = compile_onnx_to_npub(onnx_blob, [{"X": x_f}])
        self.assertTrue(art.gate_report.passed)
        self.assertEqual([nd.op_type for nd in art.graph_ir.subgraphs[0].nodes], ["BiasAdd", "Relu", "ResidualAdd"])
        self.assertTrue(any(op.mnemonic == "LOOP_BEGIN" for op in art.kernel_ops))

        def _assert_no_sync_inside_loops(ops_seq: List[KernelOp], tag: str) -> None:
            depth = 0
            for idx, op in enumerate(ops_seq):
                if op.mnemonic == "LOOP_BEGIN":
                    depth += 1
                elif op.mnemonic == "LOOP_END":
                    depth -= 1
                elif depth > 0:
                    self.assertNotIn(
                        op.mnemonic,
                        ("SET_EVENT", "WAIT_EVENT"),
                        f"{tag}: {op.mnemonic} at pc={idx} illegally inside hardware loop (depth={depth})",
                    )
            self.assertEqual(depth, 0)

        _assert_no_sync_inside_loops(art.kernel_ops, "opt_ops")

        # 2) Direct schedule_tiles + verify_static_gates (bypassing csr_optimizer) must pass with 0 errors
        raw_tile_ops = [emit_kernel(t) for t in art.schedule_ir.tiles]
        spliced = schedule_tiles(raw_tile_ops, art.schedule_ir.tiles, append_halt=True)
        _assert_no_sync_inside_loops(spliced, "spliced_direct")
        direct_rep = verify_static_gates(spliced, self.isa)
        self.assertTrue(direct_rep.passed)
        self.assertTrue(all(v == 0 for v in direct_rep.final_events.values()))

        # 3) PVModel 0-ULP bit-exact check
        sx = art.graph_ir.tensors["X"].quant.scale[0]
        zx = art.graph_ir.tensors["X"].quant.zero_point[0]
        x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
        y_ref = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]

        _, cmd_b, wgt_b, const_b = unpack_npub(npub_blob)
        mem = PvMemoryModel()
        base = 0x1_0000_0000
        b_cmd, b_wgt, b_arena, b_in, b_out, b_const = (
            base,
            base + 0x10_0000,
            base + 0x20_0000,
            base + 0x30_0000,
            base + 0x40_0000,
            base + 0x50_0000,
        )
        mem.write_bytes(b_cmd, cmd_b)
        mem.write_bytes(b_wgt, wgt_b)
        mem.write_bytes(b_const, const_b)
        mem.write_bytes(b_in, bytes(v & 0xFF for v in x_q))
        res = PVModel().run_job(mem, b_cmd, len(cmd_b), [b_wgt, b_arena, 0, 0, b_in, b_out, b_const, 0])
        self.assertEqual(res.status, NPU_OK)
        got_raw = mem.read_bytes(b_out, m * n)
        got_i8 = [b - 256 if b >= 128 else b for b in got_raw]
        self.assertEqual(got_i8, y_ref)

        # 4) Nested 2-level hardware loop alignment: SET_EVENT after outermost LOOP_END, WAIT_EVENT before outermost LOOP_BEGIN
        t0 = TileSpec(
            op_kind="bias_add_int8",
            m_tile=16,
            n_tile=32,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0, 16, 0), "bias": L1Slice(16, 1, 0), "out": L1Slice(32, 16, 0)},
            acc_bank_id=0,
            ext_base_ids={"a": 4, "bias": 0},
            extra={"out_to_ddr": False, "a_in_l1": False, "out_tensor": "H_NEST", "in_tensors": ["X", "B"]},
        )
        t1 = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=32,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(32, 16, 0), "out": L1Slice(64, 16, 0)},
            acc_bank_id=0,
            ext_base_ids={"out": 5},
            extra={"out_to_ddr": True, "a_in_l1": True, "out_tensor": "Y_NEST", "in_tensors": ["H_NEST"]},
        )
        nested_t0_ops = [
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(1, 32, 1)),
            loop_begin(0, 2, end_pc_off=4),
            loop_begin(1, 2, end_pc_off=2),
            vec_add(32, 0, 16),
            loop_end(1, 0),
            loop_end(0, 0),
        ]
        nested_t1_ops = [
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(1, 32, 1)),
            loop_begin(0, 2, end_pc_off=4),
            loop_begin(1, 2, end_pc_off=2),
            vec_max(64, 32, 0xF004, src1_scalar=1),
            loop_end(1, 0),
            loop_end(0, 0),
        ]
        spliced_nested = schedule_tiles([nested_t0_ops, nested_t1_ops], [t0, t1], append_halt=True)
        _assert_no_sync_inside_loops(spliced_nested, "nested_2level")
        self.assertTrue(verify_static_gates(spliced_nested, self.isa).passed)

    def test_schedule_tiles_consumes_explicit_sync_anchors_and_validates_loop_depth(self) -> None:
        # TC-32C-SYNC-03: Verify explicit KernelSegment.anchors consumption, seg.validate(),
        # loop_depth == 0 double-guard lifting, and legacy emit()-only fallback.
        # 1) Real 3.1 emit_kernel_segment on k_chunks=3 GEMM (hardware K-loop) + BiasAdd (row loop)
        t_gemm = _make_gemm_tile(
            acc_bank_id=0,
            a_base=0x0000,
            b_base=0x0800,
            out_base=0x1000,
            bias_base=0x1800,
            out_to_ddr=False,
            out_tensor="H_SEG",
            in_tensors=["X", "W"],
        )
        t_bias = TileSpec(
            op_kind="bias_add_int8",
            m_tile=16,
            n_tile=16,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x1000, 16, 0), "bias": L1Slice(0x1900, 1, 0), "out": L1Slice(0x1200, 16, 0)},
            acc_bank_id=0,
            ext_base_ids={"bias": 0, "out": 5},
            agu_slots=(0, 1),
            extra={
                "m_valid": 16,
                "n_valid": 16,
                "ext_offsets": {"bias": 0, "out": 0},
                "ext_strides_b": {"out": 16},
                "out_to_ddr": True,
                "a_in_l1": True,
                "out_tensor": "Y_SEG",
                "in_tensors": ["H_SEG", "B"],
            },
        )
        seg0 = emit_kernel_segment(t_gemm)
        seg1 = emit_kernel_segment(t_bias)
        self.assertTrue(len(seg0.anchors) > 0 and len(seg1.anchors) > 0)

        spliced = schedule_tiles([seg0, seg1], [t_gemm, t_bias], append_halt=True)
        rep = verify_static_gates(spliced, self.isa)
        self.assertTrue(rep.passed)
        self.assertGreater(rep.max_in_flight_events[EVT_CASC_TO_VEC], 0)
        self.assertTrue(all(v == 0 for v in rep.final_events.values()))

        # Ensure zero SET_EVENT / WAIT_EVENT inside any hardware loop
        depth = 0
        for op in spliced:
            if op.mnemonic == "LOOP_BEGIN":
                depth += 1
            elif op.mnemonic == "LOOP_END":
                depth -= 1
            elif depth > 0:
                self.assertNotIn(op.mnemonic, ("SET_EVENT", "WAIT_EVENT"))
        self.assertEqual(depth, 0)

        # 2) Double-guard: even if a custom SyncAnchor points inside a loop (loop_depth=1),
        #    schedule_tiles still lifts SET/WAIT strictly outside the outermost loop (loop_depth == 0).
        t_inloop_prod = TileSpec(
            op_kind="bias_add_int8",
            m_tile=16,
            n_tile=32,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(0, 16, 0), "bias": L1Slice(16, 1, 0), "out": L1Slice(32, 16, 0)},
            acc_bank_id=0,
            ext_base_ids={"a": 4, "bias": 0},
            extra={"out_to_ddr": False, "a_in_l1": False, "out_tensor": "H_LP", "in_tensors": ["X", "B"]},
        )
        t_inloop_cons = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=32,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(32, 16, 0), "out": L1Slice(64, 16, 0)},
            acc_bank_id=0,
            ext_base_ids={"out": 5},
            extra={"out_to_ddr": True, "a_in_l1": True, "out_tensor": "Y_LP", "in_tensors": ["H_LP"]},
        )
        inloop_ops0 = (
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(1, 32, 1)),
            loop_begin(0, 2, end_pc_off=2),
            vec_add(32, 0, 16),  # idx=2, inside loop
            loop_end(0, 0),
        )
        inloop_ops1 = (
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(1, 32, 1)),
            loop_begin(0, 2, end_pc_off=2),
            vec_max(64, 32, 0xF004, src1_scalar=1),  # idx=2, inside loop
            loop_end(0, 0),
        )
        seg_in0 = KernelSegment(
            ops=inloop_ops0,
            anchors=(
                SyncAnchor("l1_write_start", "VEC", "out", op_index=2, loop_depth=1),
                SyncAnchor("l1_write_end", "VEC", "out", op_index=2, loop_depth=1),
            ),
        )
        seg_in1 = KernelSegment(
            ops=inloop_ops1,
            anchors=(
                SyncAnchor("l1_read_start", "VEC", "a", op_index=2, loop_depth=1),
                SyncAnchor("l1_read_end", "VEC", "a", op_index=2, loop_depth=1),
            ),
        )
        spliced_inloop = schedule_tiles([seg_in0, seg_in1], [t_inloop_prod, t_inloop_cons], append_halt=True)
        self.assertTrue(verify_static_gates(spliced_inloop, self.isa).passed)

        # 3) Invalid KernelSegment anchor (op_index OOB) must fail seg.validate()
        bad_seg = KernelSegment(
            ops=seg0.ops,
            anchors=(SyncAnchor("l1_write_end", "PPU", "out", op_index=len(seg0.ops) + 5, loop_depth=0),),
        )
        with self.assertRaises(ValueError):
            schedule_tiles([bad_seg], [t_gemm], append_halt=True)

        # 4) Legacy fallback: KernelSegment with empty anchors still schedules identically via _compute_outermost_loops
        legacy_seg0 = KernelSegment(ops=seg0.ops, anchors=())
        legacy_seg1 = KernelSegment(ops=seg1.ops, anchors=())
        spliced_legacy = schedule_tiles([legacy_seg0, legacy_seg1], [t_gemm, t_bias], append_halt=True)
        self.assertTrue(verify_static_gates(spliced_legacy, self.isa).passed)

    def test_schedule_tiles_multitile_strip_cascading_reuse_raw_war_closed_loop(self) -> None:
        # TC-32C-SYNC-04: Interleaved Multi-Tile strip cascading reusing the SAME L1 strip address (0x1000):
        # Producer_strip0 (PPU->0x1000) -> Consumer_strip0 (MXU reads 0x1000, writes 0x1200->DDR)
        # -> Producer_strip1 (PPU overwrites 0x1000) -> Consumer_strip1 (MXU reads 0x1000, writes 0x1200->DDR)
        # -> Producer_strip2 (PPU overwrites 0x1000) -> Consumer_strip2 (MXU reads 0x1000, writes 0x1200->DDR)
        strip_addr = 0x1000
        cons_out_addr = 0x1200
        tiles: List[TileSpec] = []
        for strip_idx in range(3):
            p_tile = _make_gemm_tile(
                acc_bank_id=0,
                a_base=0x0000,
                b_base=0x0800,
                out_base=strip_addr,
                bias_base=0x1800,
                out_to_ddr=False,
                a_in_l1=False,
                out_tensor=f"H_strip{strip_idx}",
                in_tensors=[f"X_strip{strip_idx}", "W1"],
            )
            c_tile = _make_gemm_tile(
                acc_bank_id=1,
                a_base=strip_addr,
                b_base=0x0900,
                out_base=cons_out_addr,
                bias_base=0x1900,
                out_to_ddr=True,
                a_in_l1=True,
                out_ext_base=5,
                out_tensor=f"Y_strip{strip_idx}",
                in_tensors=[f"H_strip{strip_idx}", "W2"],
            )
            tiles.extend([p_tile, c_tile])

        segs = [emit_kernel_segment(t) for t in tiles]
        spliced = schedule_tiles(segs, tiles, append_halt=True)

        # Must pass 5-pipe Vector-Clock gate with 0 data races, 0 overflow, 0 deadlock, 0 unbalanced events
        rep = verify_static_gates(spliced, self.isa)
        self.assertTrue(rep.passed)
        self.assertGreater(rep.max_in_flight_events[EVT_CASC_TO_MXU], 0)
        self.assertGreater(rep.max_in_flight_events[EVT_ST2PPU], 0)
        self.assertTrue(all(v == 0 for v in rep.final_events.values()))

        # Part B: Heterogeneous Producer(GEMM/PPU->0x1000) -> Consumer(VEC Relu reads 0x1000) ->
        # Producer(GEMM/PPU overwrites 0x1000) -> Consumer(VEC Relu reads 0x1000).
        # Here VEC and PPU are independent pipes, so explicit VEC -> PPU WAR (EVT_ST2PPU) is mandatory!
        het_tiles: List[TileSpec] = []
        for strip_idx in range(3):
            p_tile = _make_gemm_tile(
                acc_bank_id=(strip_idx & 1),
                a_base=0x0000,
                b_base=0x0800,
                out_base=strip_addr,
                bias_base=0x1800,
                out_to_ddr=False,
                a_in_l1=False,
                out_tensor=f"H_het{strip_idx}",
                in_tensors=[f"X_het{strip_idx}", "W1"],
            )
            c_vec = TileSpec(
                op_kind="relu_int8",
                m_tile=16,
                n_tile=16,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(strip_addr, 16, bank_group=2),
                    "out": L1Slice(cons_out_addr, 16, bank_group=2),
                },
                acc_bank_id=0,
                ext_base_ids={"out": 5},
                tensor_bindings=(
                    TensorBinding(name="a", loc="L1", addr=strip_addr, already_loaded=True, keep_in_l1=False, bank_group=2),
                    TensorBinding(name="out", loc="DDR", addr=0, already_loaded=False, keep_in_l1=False, bank_group=2),
                ),
                extra={
                    "m_valid": 16,
                    "n_valid": 16,
                    "ext_offsets": {"out": 0},
                    "ext_strides_b": {"out": 16},
                    "relu_zp": 0,
                    "out_tensor": f"Y_het{strip_idx}",
                    "in_tensors": [f"H_het{strip_idx}"],
                },
            )
            het_tiles.extend([p_tile, c_vec])

        het_segs = [emit_kernel_segment(t) for t in het_tiles]
        het_spliced = schedule_tiles(het_segs, het_tiles, append_halt=True)
        het_rep = verify_static_gates(het_spliced, self.isa)
        self.assertTrue(het_rep.passed)
        self.assertGreater(het_rep.max_in_flight_events[EVT_CASC_TO_VEC], 0)
        self.assertGreater(het_rep.max_in_flight_events[EVT_ST2PPU], 0)
        self.assertTrue(all(v == 0 for v in het_rep.final_events.values()))

        # Explicitly verify WAR (VEC -> PPU via EVT_ST2PPU) between Consumer_strip{i} and Producer_strip{i+1}
        vec_to_ppu_war_sets = [
            op
            for op in het_spliced
            if op.mnemonic == "SET_EVENT"
            and op.flags.get("src_pipe_id") == PipeId.VEC
            and (op.dst & (1 << EVT_ST2PPU))
        ]
        self.assertEqual(len(vec_to_ppu_war_sets), 2)  # strip0->strip1 and strip1->strip2

    def test_schedule_tiles_multi_consumer_shared_l1_resident_raw_and_last_consumer_war(self) -> None:
        # TC-32C-SYNC-05: Multi-consumer shared L1 resident tensor X -> {Q, K, V} -> Overwrite_X.
        # Case A: 3 homogeneous MXU consumers (Q, K, V) all marked already_loaded=True via TensorBinding,
        # followed by Tile 4 overwriting X@0x1000 via TMA_LD.
        # Verify: RAW covers all consumers, WAR is released ONLY after the LAST consumer (V, Tile 3), and events conserve.
        shared_x = 0x1000
        prod = TileSpec(
            op_kind="gemm_int8",
            m_tile=16,
            n_tile=16,
            k_tile=16,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 16, bank_group=0),
                "b": L1Slice(0x0800, 8, bank_group=1),
                "out": L1Slice(shared_x, 16, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "b": 0},
            bias_en=False,
            tensor_bindings=(
                TensorBinding(name="a", loc="DDR", addr=0, already_loaded=False, keep_in_l1=False, bank_group=0),
                TensorBinding(name="b", loc="DDR", addr=0, already_loaded=False, keep_in_l1=False, bank_group=1),
                TensorBinding(name="out", loc="L1", addr=shared_x, already_loaded=False, keep_in_l1=True, bank_group=2),
            ),
            extra={
                "m_valid": 16,
                "n_valid": 16,
                "k_last_valid": 16,
                "ext_offsets": {"a": 0, "b": 0},
                "ext_strides_b": {"a": 16},
                "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 256, "zp_or_l1": 0},
                "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                "act_zp": 0,
                "out_tensor": "X_SHARED",
                "in_tensors": ["IN", "W0"],
            },
        )

        def _make_qkv_consumer(tag: str, acc_bank: int, out_base: int) -> TileSpec:
            return TileSpec(
                op_kind="gemm_int8",
                m_tile=16,
                n_tile=16,
                k_tile=16,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(shared_x, 16, bank_group=2),
                    "b": L1Slice(0x0900, 8, bank_group=1),
                    "out": L1Slice(out_base, 16, bank_group=out_base // 2048),
                },
                acc_bank_id=acc_bank,
                ext_base_ids={"b": 0, "out": 5},
                bias_en=False,
                tensor_bindings=(
                    TensorBinding(name="a", loc="L1", addr=shared_x, already_loaded=True, keep_in_l1=False, bank_group=2),
                    TensorBinding(name="b", loc="DDR", addr=0, already_loaded=False, keep_in_l1=False, bank_group=1),
                    TensorBinding(name="out", loc="DDR", addr=0, already_loaded=False, keep_in_l1=False, bank_group=out_base // 2048),
                ),
                extra={
                    "m_valid": 16,
                    "n_valid": 16,
                    "k_last_valid": 16,
                    "ext_offsets": {"b": 0, "out": 0},
                    "ext_strides_b": {"out": 16},
                    "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 256, "zp_or_l1": 0},
                    "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                    "act_zp": 0,
                    "out_tensor": tag,
                    "in_tensors": ["X_SHARED", f"W_{tag}"],
                },
            )

        q_tile = _make_qkv_consumer("Q", acc_bank=1, out_base=0x1100)
        k_tile = _make_qkv_consumer("K", acc_bank=0, out_base=0x1200)
        v_tile = _make_qkv_consumer("V", acc_bank=1, out_base=0x1300)
        # Tile 4 overwrites shared_x (0x1000) via TMA_LD
        overwrite_tile = _make_gemm_tile(
            acc_bank_id=0,
            a_base=shared_x,
            b_base=0x0A00,
            out_base=0x1400,
            bias_en=False,
            out_to_ddr=True,
            a_in_l1=False,
            out_tensor="NEXT",
            in_tensors=["Z", "W_NEXT"],
        )

        tiles_a = [prod, q_tile, k_tile, v_tile, overwrite_tile]
        segs_a = [emit_kernel_segment(t) for t in tiles_a]
        spliced_a = schedule_tiles(segs_a, tiles_a, append_halt=True)
        rep_a = verify_static_gates(spliced_a, self.isa)
        self.assertTrue(rep_a.passed)
        self.assertEqual(rep_a.max_in_flight_events[EVT_CASC_TO_MXU], 1)
        self.assertTrue(all(v == 0 for v in rep_a.final_events.values()))

        # Verify WAR on shared_x (EVT_MXU2LD_TILE) happens AFTER V's MXU_GEMM (the 4th MXU_GEMM overall),
        # and BEFORE Tile 4's TMA_LOAD_2D into shared_x.
        mxu_pcs = [i for i, op in enumerate(spliced_a) if op.mnemonic == "MXU_GEMM"]
        self.assertEqual(len(mxu_pcs), 5)  # prod, Q, K, V, overwrite
        v_mxu_pc = mxu_pcs[3]
        ow_ld_pc = next(
            i for i, op in enumerate(spliced_a) if op.mnemonic == "TMA_LOAD_2D" and op.dst == shared_x
        )
        war_sets_after_v = [
            i
            for i, op in enumerate(spliced_a)
            if v_mxu_pc < i < ow_ld_pc
            and op.mnemonic == "SET_EVENT"
            and op.flags.get("src_pipe_id") == PipeId.MXU
            and (op.dst & (1 << EVT_MXU2LD_TILE))
        ]
        self.assertEqual(len(war_sets_after_v), 1)

        # Case B: Mixed-pipe 3 consumers: Q (MXU), K (MXU), V (VEC Relu) all sharing X@0x1000,
        # followed by Tile 4 overwriting X@0x1000 via TMA_LD.
        v_vec_tile = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=16,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={"a": L1Slice(shared_x, 16, bank_group=2), "out": L1Slice(0x1300, 16, bank_group=2)},
            acc_bank_id=0,
            ext_base_ids={"out": 5},
            tensor_bindings=(
                TensorBinding(name="a", loc="L1", addr=shared_x, already_loaded=True, keep_in_l1=False, bank_group=2),
                TensorBinding(name="out", loc="DDR", addr=0, already_loaded=False, keep_in_l1=False, bank_group=2),
            ),
            extra={
                "m_valid": 16,
                "n_valid": 16,
                "ext_offsets": {"out": 0},
                "ext_strides_b": {"out": 16},
                "relu_zp": 0,
                "out_tensor": "V_VEC",
                "in_tensors": ["X_SHARED"],
            },
        )
        tiles_b = [prod, q_tile, k_tile, v_vec_tile, overwrite_tile]
        segs_b = [emit_kernel_segment(t) for t in tiles_b]
        spliced_b = schedule_tiles(segs_b, tiles_b, append_halt=True)
        rep_b = verify_static_gates(spliced_b, self.isa)
        self.assertTrue(rep_b.passed)
        # Both MXU and VEC consumers must receive RAW cascade sync from Producer PPU!
        self.assertGreater(rep_b.max_in_flight_events[EVT_CASC_TO_MXU], 0)
        self.assertGreater(rep_b.max_in_flight_events[EVT_CASC_TO_VEC], 0)
        self.assertTrue(all(v == 0 for v in rep_b.final_events.values()))

    def test_vector_clock_detects_raw_war_waw_and_accepts_transitive_happens_before(self) -> None:
        setup = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(16, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(32, 1)),
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 4, DType.INT8)),
            cfg_seti(CsrId.CSR_PPU_ATTR, pack_csr_ppu_attr(0, 1, DType.INT8, 0, 0)),
        ]

        # 1) Direct RAW race: TMA_LD writes 0x0000, MXU reads 0x0000 with NO event!
        raw_ops = setup + [
            tma_load_2d_lit(4, 0x0000, 0),
            tma_load_2d_lit(0, 0x0800, 0),
            mxu_gemm(0xC000, 0x0000, 0x0800),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c_raw:
            verify_static_gates(raw_ops, self.isa)
        self.assertEqual(c_raw.exception.code, "E_CG_DATA_RACE")
        self.assertIn("RAW", str(c_raw.exception))

        # 2) Direct WAW race: TMA_LD writes 0x1000 AND PPU_STORE writes 0x1000 concurrently without sync!
        waw_ops = setup + [
            tma_load_2d_lit(4, 0x0000, 0),
            tma_load_2d_lit(0, 0x0800, 0),
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.MXU, 1 << 0, consume=1),
            mxu_gemm(0xC000, 0x0000, 0x0800),
            set_event(PipeId.MXU, 1 << 2),
            wait_event(PipeId.PPU, 1 << 2, consume=1),
            # TMA_LD also writes 0x1000 without any happens-before relative to PPU_STORE!
            tma_load_2d_lit(4, 0x1000, 0),
            ppu_store(0x1000, 0xC000, 0, DType.INT8, bias_en=0, acc_is_fp32=0),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c_waw:
            verify_static_gates(waw_ops, self.isa)
        self.assertEqual(c_waw.exception.code, "E_CG_DATA_RACE")
        self.assertIn("WAW", str(c_waw.exception))

        # 3) Transitive Happens-Before: TMA_LD ->(e0)-> MXU ->(e2)-> PPU ->(e3)-> TMA_ST reads 0x0000
        #    TMA_ST never directly waited on TMA_LD, yet VC proves TMA_LD < MXU < PPU < TMA_ST -> PASSES!
        trans_ops = setup + [
            tma_load_2d_lit(4, 0x0000, 0),
            tma_load_2d_lit(0, 0x0800, 0),
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.MXU, 1 << 0, consume=1),
            mxu_gemm(0xC000, 0x0000, 0x0800),
            set_event(PipeId.MXU, 1 << 2),
            wait_event(PipeId.PPU, 1 << 2, consume=1),
            ppu_store(0x1000, 0xC000, 0, DType.INT8, bias_en=0, acc_is_fp32=0),
            set_event(PipeId.PPU, 1 << 3),
            wait_event(PipeId.TMA_ST, 1 << 3, consume=1),
            tma_store_2d_lit(5, 0, 0x0000),  # Reads TMA_LD's 0x0000 via transitive chain!
            halt_op(),
        ]
        rep = verify_static_gates(trans_ops, self.isa)
        self.assertTrue(rep.passed)

    def test_static_gates_edge_cases_cnt0_negative_step_copy_l1_and_csr_p0_4(self) -> None:
        # 1) LOOP_BEGIN(cnt=0) skips body completely (even an OOB load inside skipped body is never executed!)
        skip_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
            loop_begin(0, 0, end_pc_off=2),
            tma_load_2d_lit(4, 0x1FFF, 0),  # would OOB if executed, skipped because cnt==0
            loop_end(0, 0),
            halt_op(),
        ]
        self.assertTrue(verify_static_gates(skip_ops, self.isa).passed)

        # 2) Negative AGU_STEP (-16 lines per iter): 0x0040 -> 0x0030 -> 0x0020 (valid)
        neg_step_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            agu_init_l1(0, 0x0040),
            agu_step(0, 0, -16),
            loop_begin(0, 3, end_pc_off=2),
            tma_load_2d_lit(4, agu_alias(0), 0),
            loop_end(0, agu_update_mask=1 << 0),
            halt_op(),
        ]
        self.assertTrue(verify_static_gates(neg_step_ops, self.isa).passed)

        # 3) Missing HALT -> E_CG_MISSING_HALT
        with self.assertRaises(CompilerError) as c_nh:
            verify_static_gates([KernelOp("NOP")], self.isa)
        self.assertEqual(c_nh.exception.code, "E_CG_MISSING_HALT")

        # 4) Wrong LOOP_BEGIN.end_pc_off -> E_CG_LOOP_ERR
        with self.assertRaises(CompilerError) as c_lp:
            verify_static_gates([loop_begin(0, 2, end_pc_off=99), KernelOp("NOP"), loop_end(0, 0), halt_op()], self.isa)
        self.assertEqual(c_lp.exception.code, "E_CG_LOOP_ERR")

        # 5) VEC writing RO scalar S0 (0xF000) -> E_CG_SREG_RO
        with self.assertRaises(CompilerError) as c_ro:
            verify_static_gates(
                [cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(1, 16, 1)), vec_add(0xF000, 0x0000, 0x0000), halt_op()],
                self.isa,
            )
        self.assertEqual(c_ro.exception.code, "E_CG_SREG_RO")

        # 6) P0-4 / Phase 2A-2 CSR payload gates:
        #    shift_amt=48, gran=2, scale_is_fp16=1 with shift_amt!=0, sparse_24_en=1, gemv_fold=1 -> E_CG_OPCODE_DISALLOWED
        #    Phase 2A-2 allows scale_is_fp16=1 && shift_amt==0 at CFG_SETI beat (rejected only under strict iter1_p1_only=True)
        self.assertTrue(verify_static_gates([cfg_seti(CsrId.CSR_QUANT_0, (1 << 42)), halt_op()], self.isa).passed)
        with self.assertRaises(CompilerError) as c_iter1_fp16:
            verify_static_gates([cfg_seti(CsrId.CSR_QUANT_0, (1 << 42)), halt_op()], self.isa, iter1_p1_only=True)
        self.assertEqual(c_iter1_fp16.exception.code, "E_CG_OPCODE_DISALLOWED")

        for bad_csr in (
            cfg_seti(CsrId.CSR_QUANT_0, (48 << 32) | (256 << 16)),  # shift=48 > 47
            cfg_seti(CsrId.CSR_QUANT_0, (2 << 40)),                 # gran=2 (per-group P2)
            cfg_seti(CsrId.CSR_QUANT_0, (1 << 42) | (1 << 32)),     # scale_is_fp16=1 with shift_amt=1 != 0
            cfg_seti(CsrId.CSR_TMA_LD_ATTR, 1 << 4),                # sparse_24_en=1
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, DType.INT8, gemv_fold=1)),
        ):
            with self.assertRaises(CompilerError) as c_p04:
                verify_static_gates([bad_csr, halt_op()], self.isa)
            self.assertEqual(c_p04.exception.code, "E_CG_OPCODE_DISALLOWED")

        # 7) CSR rsvd(0) non-zero bit -> E_CG_RSVD_NONZERO
        with self.assertRaises(CompilerError) as c_rsvd:
            verify_static_gates([cfg_seti(CsrId.CSR_PPU_ATTR, 1 << 5), halt_op()], self.isa)
        self.assertEqual(c_rsvd.exception.code, "E_CG_RSVD_NONZERO")


class Test32cCsrOptimizerWhitebox(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()

    def test_back_edge_kill_set_preserves_first_write_inside_single_and_nested_loops(self) -> None:
        # Outer pre-loop sets CSR_TMA_LD_SHAPE = S_A.
        # Outer loop writes S_A (before inner loop), inner loop writes S_B.
        # On outer loop iteration 2 (back-edge), CSR_TMA_LD_SHAPE holds S_B, so outer's S_A MUST NOT be deleted!
        s_a = cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0))
        s_b = cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(4, 128, 0))
        ops = [
            s_a,
            loop_begin(0, 3, end_pc_off=7),
            s_a,
            tma_load_2d_lit(4, 0x0000, 0),
            loop_begin(1, 2, end_pc_off=3),
            s_b,
            tma_load_2d_lit(0, 0x0800, 0),
            loop_end(1, 0),
            loop_end(0, 0),
            halt_op(),
        ]
        opt = optimize_csrs(ops, self.isa)
        lb0 = next(i for i, o in enumerate(opt) if o.mnemonic == "LOOP_BEGIN" and o.flags["lvl"] == 0)
        le0 = next(i for i, o in enumerate(opt) if o.mnemonic == "LOOP_END" and o.flags["lvl"] == 0)
        lb1 = next(i for i, o in enumerate(opt) if o.mnemonic == "LOOP_BEGIN" and o.flags["lvl"] == 1)
        le1 = next(i for i, o in enumerate(opt) if o.mnemonic == "LOOP_END" and o.flags["lvl"] == 1)

        # Outer loop body MUST retain both S_A (before lb1) and S_B (hoisted before lb1 or inside inner loop)
        outer_tma_writes = [o.imm48 for o in opt[lb0 + 1 : le0] if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_SHAPE]
        self.assertIn(s_a.imm48, outer_tma_writes)
        self.assertIn(s_b.imm48, outer_tma_writes)
        # Loop offsets MUST be exact after optimization
        self.assertEqual(opt[lb0].src0, le0 - lb0)
        self.assertEqual(opt[lb1].src0, le1 - lb1)

    def test_licm_refuses_hoisting_when_consumer_precedes_single_write_in_loop(self) -> None:
        # Regression test for Pass A LICM soundness:
        # Pre-loop sets S_0. Loop executes TMA_LOAD_2D (needs S_0 on iter 0!) THEN writes S_1 (for iter 1, 2).
        # Even though S_1 is the ONLY value written inside the loop, hoisting S_1 before LOOP_BEGIN would corrupt iter 0!
        s_0 = cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0))
        s_1 = cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(8, 32, 0))
        ops = [
            s_0,
            loop_begin(0, 3, end_pc_off=4),
            tma_load_2d_lit(4, 0x0000, 0),
            s_1,
            tma_load_2d_lit(4, 0x0100, 0),
            loop_end(0, 0),
            halt_op(),
        ]
        opt = optimize_csrs(ops, self.isa)
        lb = next(i for i, o in enumerate(opt) if o.mnemonic == "LOOP_BEGIN")
        le = next(i for i, o in enumerate(opt) if o.mnemonic == "LOOP_END")
        # S_1 MUST NOT be hoisted before LOOP_BEGIN!
        pre_loop_vals = [o.imm48 for o in opt[:lb] if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_SHAPE]
        self.assertEqual(pre_loop_vals, [s_0.imm48])
        # S_1 MUST remain inside the loop AFTER the first TMA_LOAD_2D
        body = opt[lb + 1 : le]
        first_ld = next(i for i, o in enumerate(body) if o.mnemonic == "TMA_LOAD_2D")
        s1_idx = next(i for i, o in enumerate(body) if o.mnemonic == "CFG_SETI" and o.imm48 == s_1.imm48)
        self.assertGreater(s1_idx, first_ld)

    def test_zero_or_dynamic_count_loop_invalidates_post_loop_shadow_state(self) -> None:
        # Regression test for Pass B post-loop kill invalidation:
        # Loop with cnt==0 (or dyn_sreg_cnt==1) writes CSR_MXU_SHAPE = M2 inside body.
        # Because loop may execute 0 times, a post-loop CFG_SETI(CSR_MXU_SHAPE, M2) MUST NOT be eliminated!
        m1 = cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 4, DType.INT8))
        m2 = cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(2, 2, 8, DType.INT8))
        for lb_op in (
            loop_begin(0, 0, end_pc_off=2),
            KernelOp("LOOP_BEGIN", flags={"lvl": 0, "dyn_sreg_cnt": 1}, dst=0xF004, src0=2),
        ):
            ops = [m1, lb_op, m2, loop_end(0, 0), m2, halt_op()]
            opt = optimize_csrs(ops, self.isa)
            le = next(i for i, o in enumerate(opt) if o.mnemonic == "LOOP_END")
            post_writes = [o.imm48 for o in opt[le + 1 :] if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_MXU_SHAPE]
            self.assertEqual(post_writes, [m2.imm48], f"Post-loop CSR write wrongly eliminated for {lb_op.flags}")

    def test_linear_redundancy_eliminated_and_g0_write_rejected(self) -> None:
        m1 = cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 4, DType.INT8))
        opt = optimize_csrs([m1, KernelOp("NOP"), m1, halt_op()], self.isa)
        self.assertEqual(sum(1 for o in opt if o.mnemonic == "CFG_SETI"), 1)

        with self.assertRaises(CompilerError) as c_g0:
            optimize_csrs([cfg_seti(CsrId.CSR_EXT_BASE_7, 0x1000), halt_op()], self.isa)
        self.assertEqual(c_g0.exception.code, "E_CG_HOST_CSR_WRITE")


class Test32cFull39IsaCodegenAndNpubWhitebox(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()

    def test_all_39_isa_instructions_min_and_max_boundary_roundtrip(self) -> None:
        # Exhaustive white-box test covering ALL 39 frozen ISA v1.0 instructions from arch/configs/npu_isa_v1.jsonc!
        # Each tuple: (mnemonic, max_flags, max_dst, max_src0, max_src1, imm48)
        all_39_max: List[Tuple[str, Dict[str, int], int, int, int, int]] = [
            ("NOP", {}, 0, 0, 0, 0),
            ("SET_EVENT", {"src_pipe_id": 7}, 0xFFFF, 0, 0, 0),
            ("WAIT_EVENT", {"dst_pipe_id": 7, "consume_en": 1}, 0xFFFF, 0, 0, 0),
            ("BARRIER", {"core_mask": 0xF, "fence_axi_bresp": 1, "fence_l2_vis": 1}, 0x000F, 0, 0, 0),
            ("HALT", {"notify_host": 1}, 0xFFFF, 0, 0, 0),
            ("LOOP_BEGIN", {"lvl": 3, "dyn_sreg_cnt": 1}, 0xFFFF, 0xFFFF, 0, 0),
            ("LOOP_END", {"lvl": 3}, 0x00FF, 0, 0, 0),
            ("AGU_INIT", {"slot": 7, "mode": 1, "reset_on_exit": 1}, 0xFFFF, 0xFFFF, 0x003F, 0),
            ("AGU_STEP", {"slot": 7, "lvl": 3}, 0xFFFF, 0xFFFF, 0, 0),
            ("CFG_SETI", {"csr_id": CsrId.CSR_TMA_LD_SHAPE}, 0, 0, 0, 0xFFFF_FFFF_FFFF),
            ("CFG_SET", {"wr_hi16_en": 1, "wr_lo32_en": 1}, 0x003F, 0xFFFF, 0xFFFF, 0),
            ("MOVI", {"is_fp16_low": 0}, 0xF0FF, 0xFFFF, 0xFFFF, 0),
            ("TMA_LOAD_2D", {"base_id": 7, "use_agu_ext": 0, "bcast_en": 1, "zero_pad_en": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("TMA_LOAD_IM2COL", {"base_id": 7, "pad_en": 1, "out_layout": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("TMA_RESIZE", {"dtype": 0xF, "mode": 1, "align_corners": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("TMA_GATHER", {"base_id": 7, "idx_dtype": 3}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("TMA_STORE_2D", {"base_id": 7, "use_agu_ext": 0, "clip_en": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("TMA_KV_APPEND", {"base_id": 7, "paged_en": 1, "auto_inc_pos": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("TMA_COPY_L1", {"mode_2d": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("TMA_TRANSPOSE", {"elem_bytes": 3}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("TMA_SCATTER", {"base_id": 7, "idx_dtype": 3}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("MXU_GEMM", {"act_dtype": 0xF, "acc_en": 1, "wgt_same_as_act": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("PPU_STORE", {"out_dtype": 0xF, "bias_en": 1, "acc_is_fp32": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("ACC_RESCALE", {"acc_is_fp32": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("VEC_ADD", {"dtype": 0xF, "src1_scalar": 1, "sat_en": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("VEC_SUB", {"dtype": 0xF, "src1_scalar": 1, "sat_en": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("VEC_MUL", {"dtype": 0xF, "src1_scalar": 1, "sat_en": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("VEC_FMA", {"dtype": 0xF, "src1_scalar": 1, "sat_en": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("VEC_MAX", {"dtype": 0xF, "src1_scalar": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("VEC_MIN", {"dtype": 0xF, "src1_scalar": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("VEC_ABS", {"dtype": 0xF, "sat_en": 1}, 0xFFFF, 0xFFFF, 0, 0),
            ("VEC_CMP", {"dtype": 0xF, "src1_scalar": 1}, 0x0007, 0xFFFF, 0xFFFF, 0),
            ("VEC_SEL", {"dtype": 0xF, "src1_scalar": 1, "invert_mask": 1}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("VEC_CAST", {"dst_dtype": 0xF, "round_mode": 3}, 0xFFFF, 0xFFFF, 0x001F, 0),
            ("VEC_QUANT", {"dst_dtype": 0xF, "is_dequant": 1}, 0xFFFF, 0xFFFF, 0x003F, 0),
            ("VEC_PERM", {"dtype": 0xF, "perm_mode": 3}, 0xFFFF, 0xFFFF, 0xFFFF, 0),
            ("VEC_REDUCE", {"dtype": 0xF, "acc_to_dst": 1}, 0xFFFF, 0xFFFF, 0x000F, 0),
            ("VEC_TOPK", {"dtype": 0xF, "largest": 1, "sorted_out": 1}, 0xFFFF, 0xFFFF, 0x00FF, 0),
            ("VEC_SFU", {"dtype": 0xF}, 0xFFFF, 0xFFFF, 0x000F, 0),
        ]
        # Verify exact 1:1 coverage of all 39 SSOT instructions
        self.assertEqual(len(all_39_max), 39)
        self.assertEqual({row[0] for row in all_39_max}, set(self.isa.insns_by_mnemonic.keys()))

        # Test BOTH max-boundary and min-boundary (all-zero legal operands)
        for mode_label, use_max in (("max_boundary", True), ("min_boundary", False)):
            ops: List[KernelOp] = []
            for mnem, flg, dst, s0, s1, imm in all_39_max:
                if mnem == "CFG_SETI":
                    cid = int(flg["csr_id"])
                    ops.append(KernelOp(mnem, flags={"csr_id": cid}, csr_id=cid, imm48=(imm if use_max else 0)))
                else:
                    use_flg = flg if use_max else {k: 0 for k in flg}
                    ops.append(
                        KernelOp(
                            mnem,
                            flags=use_flg,
                            dst=(dst if use_max else 0),
                            src0=(s0 if use_max else 0),
                            src1=(s1 if use_max else 0),
                        )
                    )
            prog = assemble_ops(ops, self.isa, iter1_p1_only=False)
            self.assertEqual(len(prog.insns), 39)
            for orig, mi in zip(ops, prog.insns):
                desc = self.isa.get_insn(orig.mnemonic)
                word = mi.encode_u64()
                # Check exact bit positions of CLASS[63:60] and OPCODE[59:54]
                self.assertEqual((word >> 60) & 0xF, desc.class_id, f"{mode_label}:{orig.mnemonic}")
                self.assertEqual((word >> 54) & 0x3F, desc.opcode, f"{mode_label}:{orig.mnemonic}")
                dec = disassemble_u64(word, self.isa)
                self.assertEqual(dec.mnemonic, orig.mnemonic, f"{mode_label}:{orig.mnemonic}")
                self.assertEqual(dec.flags, orig.flags, f"{mode_label}:{orig.mnemonic}")
                self.assertEqual(dec.dst, orig.dst, f"{mode_label}:{orig.mnemonic}")
                self.assertEqual(dec.src0, orig.src0, f"{mode_label}:{orig.mnemonic}")
                self.assertEqual(dec.src1, orig.src1, f"{mode_label}:{orig.mnemonic}")
                self.assertEqual(dec.imm48, orig.imm48, f"{mode_label}:{orig.mnemonic}")

    def test_all_39_isa_rsvd_zero_dynamic_masks_and_p1_gating(self) -> None:
        # 1) Every static rsvd(0) mask bit triggers E_CG_RSVD_NONZERO on disassemble_u64
        for mnem, desc in self.isa.insns_by_mnemonic.items():
            if mnem == "CFG_SETI":
                continue
            rsvd_mask = self.isa.rsvd_zero_mask(mnem, 0)
            if rsvd_mask == 0:
                continue
            # Pick lowest reserved bit and inject 1
            low_bit = rsvd_mask & -rsvd_mask
            bad_word = ((desc.class_id & 0xF) << 60) | ((desc.opcode & 0x3F) << 54) | low_bit
            with self.assertRaises(CompilerError) as ctx:
                disassemble_u64(bad_word, self.isa)
            self.assertEqual(ctx.exception.code, "E_CG_RSVD_NONZERO", f"Failed rsvd check on {mnem}")

        # 2) Dynamic conditional rsvd(0) masks: MOVI(is_fp16_low=1)->SRC0=0, TMA_LOAD_2D(use_agu_ext=1)->SRC1=0, TMA_STORE_2D(use_agu_ext=1)->SRC0=0
        for bad_op in (
            KernelOp("MOVI", flags={"is_fp16_low": 1}, dst=0xF004, src0=1, src1=0x1234),
            KernelOp("TMA_LOAD_2D", flags={"base_id": 0, "use_agu_ext": 1}, dst=0, src0=0xEF00, src1=1),
            KernelOp("TMA_STORE_2D", flags={"base_id": 0, "use_agu_ext": 1}, dst=0xEF00, src0=1, src1=0),
        ):
            with self.assertRaises(CompilerError) as c_dyn:
                assemble_ops([bad_op], self.isa, iter1_p1_only=True)
            self.assertEqual(c_dyn.exception.code, "E_CG_RSVD_NONZERO")

        # 3) Iter-1 P1 gate rejects all 20 P2/P3 instructions when iter1_p1_only=True
        p2_p3 = set(self.isa.insns_by_mnemonic.keys()) - set(ITER1_P1_ALLOWED_INSNS)
        self.assertEqual(len(p2_p3), 20)
        for mnem in sorted(p2_p3):
            with self.assertRaises(CompilerError) as c_gate:
                assemble_ops([KernelOp(mnem)], self.isa, iter1_p1_only=True)
            self.assertEqual(c_gate.exception.code, "E_CG_OPCODE_DISALLOWED")

        # 4) Unknown (class_id=0x3 RESERVED_3, opcode=0) -> E_CG_OPCODE_DISALLOWED
        with self.assertRaises(CompilerError) as c_unk:
            disassemble_u64(0x3 << 60, self.isa)
        self.assertEqual(c_unk.exception.code, "E_CG_OPCODE_DISALLOWED")

    def test_npub_header_exact_byte_offsets_64b_padding_and_dual_crc32(self) -> None:
        # Non-64B-multiple sections to exercise every padding & alignment boundary:
        # cmd=8B (pad 56B -> wgt_off=192), wgt=13B (pad 51B -> const_off=256), const=5B
        cmd = b"\x01\x02\x03\x04\x05\x06\x07\x08"
        wgt = bytes(range(1, 14))
        const = b"CONST"
        blob = pack_npub(
            cmd,
            wgt_bytes=wgt,
            const_bytes=const,
            isa_major=1,
            isa_minor=2,
            req_cap_mask=0x15,
            arena_size=4096,
            kv_size=8192,
        )

        # Exact total length: 128 + (8+56) + (13+51) + 5 = 261 bytes
        self.assertEqual(len(blob), 261)

        # Verify every single header field at its exact frozen byte offset!
        self.assertEqual(blob[0x00:0x04], NPUB_MAGIC)
        self.assertEqual(struct.unpack_from("<H", blob, 0x04)[0], 1)     # isa_major
        self.assertEqual(struct.unpack_from("<H", blob, 0x06)[0], 2)     # isa_minor
        self.assertEqual(struct.unpack_from("<Q", blob, 0x08)[0], 0x15)  # req_cap_mask
        self.assertEqual(struct.unpack_from("<Q", blob, 0x10)[0], 128)   # cmd_offset
        self.assertEqual(struct.unpack_from("<Q", blob, 0x18)[0], 8)     # cmd_size
        self.assertEqual(struct.unpack_from("<Q", blob, 0x20)[0], 192)   # wgt_offset (64B aligned)
        self.assertEqual(struct.unpack_from("<Q", blob, 0x28)[0], 13)    # wgt_size
        self.assertEqual(struct.unpack_from("<Q", blob, 0x30)[0], 256)   # const_offset (64B aligned)
        self.assertEqual(struct.unpack_from("<Q", blob, 0x38)[0], 5)     # const_size
        self.assertEqual(struct.unpack_from("<Q", blob, 0x40)[0], 4096)  # arena_size
        self.assertEqual(struct.unpack_from("<Q", blob, 0x48)[0], 8192)  # kv_size
        hdr_crc = struct.unpack_from("<I", blob, 0x50)[0]
        pay_crc = struct.unpack_from("<I", blob, 0x54)[0]
        self.assertEqual(blob[0x58:0x80], b"\x00" * 40)                  # 40B zero reserved

        # Verify 64B zero-padding regions between sections
        self.assertEqual(blob[128 + 8 : 192], b"\x00" * 56)
        self.assertEqual(blob[192 + 13 : 256], b"\x00" * 51)
        self.assertEqual(blob[256:261], const)

        # Independently recompute dual IEEE CRC32
        expected_pay_crc = zlib.crc32(blob[NPUB_HEADER_SIZE:]) & 0xFFFF_FFFF
        hdr_with_zero_crc = blob[:0x50] + b"\x00\x00\x00\x00" + blob[0x54:NPUB_HEADER_SIZE]
        expected_hdr_crc = zlib.crc32(hdr_with_zero_crc) & 0xFFFF_FFFF
        self.assertEqual(pay_crc, expected_pay_crc)
        self.assertEqual(hdr_crc, expected_hdr_crc)

        # Roundtrip unpack_npub
        hdr, u_cmd, u_wgt, u_const = unpack_npub(blob)
        self.assertEqual((u_cmd, u_wgt, u_const), (cmd, wgt, const))
        self.assertEqual(hdr.header_crc32, expected_hdr_crc)
        self.assertEqual(hdr.payload_crc32, expected_pay_crc)

        # Corrupt header byte (offset 0x40 arena_size) -> header CRC32 mismatch
        bad_hdr = bytearray(blob)
        bad_hdr[0x40] ^= 0x01
        with self.assertRaisesRegex(ValueError, "header CRC32 mismatch"):
            unpack_npub(bytes(bad_hdr))

        # Corrupt reserved header byte (offset 0x7F) -> header CRC32 mismatch
        bad_rsvd = bytearray(blob)
        bad_rsvd[0x7F] ^= 0x80
        with self.assertRaisesRegex(ValueError, "header CRC32 mismatch"):
            unpack_npub(bytes(bad_rsvd))

        # Corrupt payload padding byte (offset 140) -> payload CRC32 mismatch
        bad_pad = bytearray(blob)
        bad_pad[140] ^= 0x01
        with self.assertRaisesRegex(ValueError, "payload CRC32 mismatch"):
            unpack_npub(bytes(bad_pad))

        # Bad magic, truncated header, non-8B cmd_bytes
        bad_magic = b"NOPE" + blob[4:]
        with self.assertRaisesRegex(ValueError, "Invalid NPUB magic"):
            unpack_npub(bad_magic)
        with self.assertRaisesRegex(ValueError, "truncated"):
            unpack_npub(blob[:64])
        with self.assertRaises(ValueError):
            pack_npub(b"\x01\x02\x03")

    def test_sw_eco01_full_16slot_graph_coloring_heterogeneous_evt15_and_overflow_fallback(self) -> None:
        # 1) SW-ECO-01 Condition A (zero head-of-line theft) & Condition B coloring verification
        edges_33 = [
            ("e0", PipeId.MXU, PipeId.PPU, 10, 20, 1, None),
            ("e1", PipeId.TMA_LD, PipeId.MXU, 13, 15, 2, (12, 28)),
            ("e2", PipeId.MXU, PipeId.TMA_LD, 17, 12, 2, (12, 28)),
            ("e3", PipeId.TMA_LD, PipeId.VEC, 11, 19, 1, None),
            ("e4", PipeId.PPU, PipeId.MXU, 22, 31, 1, None),
            ("e5", PipeId.TMA_LD, PipeId.MXU, 29, 33, 1, None),
            ("e6", PipeId.PPU, PipeId.VEC, 23, 34, 1, None),
            # e7 waits on same dst_pipe=PPU after e0.wait@20 -> e4(22->31 on MXU) -> e7(32->36 on MXU->PPU)
            ("e7", PipeId.MXU, PipeId.PPU, 32, 36, 1, None),
        ]
        cmap_33 = color_event_edges(edges_33, use_hints=False)
        self.assertEqual(len({cmap_33["e0"], cmap_33["e1"], cmap_33["e2"], cmap_33["e3"]}), 4)
        self.assertEqual(cmap_33["e5"], cmap_33["e1"])     # Cond B reuse: same (TMA_LD->MXU), monotonic, w=2+1<=15
        self.assertEqual(cmap_33["e7"], cmap_33["e0"])     # Cond A reuse: e0.wait@20 <_hb e7.set@32 & same dst_pipe=PPU
        self.assertNotEqual(cmap_33["e5"], cmap_33["e3"])  # Critical: 19 < 29 has NO HB (VEC vs TMA_LD) -> MUST NOT co-color
        self.assertNotEqual(cmap_33["e4"], cmap_33["e0"])  # Head-of-line theft guard: MXU must not steal PPU's e0 token
        self.assertNotEqual(cmap_33["e6"], cmap_33["e4"])  # Heterogeneous overlap -> distinct slot

        # 2) Virtual local events (3.1 local_evt 0..k-1) on overlapping heterogeneous GEMM + VEC tiles:
        #    Both segments emit virtual local slot 0 (TMA_LD->MXU vs TMA_LD->VEC) with disjoint L1 slices.
        t_gemm_v = TileSpec(
            op_kind="gemm_int8",
            m_tile=16,
            n_tile=16,
            k_tile=16,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 16, bank_group=0),
                "b": L1Slice(0x0800, 8, bank_group=1),
                "out": L1Slice(0x1000, 16, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "b": 0, "out": 5},
            bias_en=False,
            extra={
                "virtual_events": True,
                "m_valid": 16,
                "n_valid": 16,
                "k_last_valid": 16,
                "ext_offsets": {"a": 0, "b": 0, "out": 0},
                "ext_strides_b": {"a": 16, "out": 16},
                "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 8, "scale_or_l1": 256, "zp_or_l1": 0},
                "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                "out_to_ddr": True,
                "out_tensor": "Y0",
                "in_tensors": ["X0", "W0"],
            },
        )
        t_vec_v = TileSpec(
            op_kind="relu_int8",
            m_tile=16,
            n_tile=16,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0200, 16, bank_group=0),
                "out": L1Slice(0x1200, 16, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
            extra={
                "virtual_events": True,
                "m_valid": 16,
                "n_valid": 16,
                "ext_offsets": {"a": 256, "out": 256},
                "ext_strides_b": {"a": 16, "out": 16},
                "relu_zp": 0,
                "out_to_ddr": True,
                "out_tensor": "Y1",
                "in_tensors": ["X1"],
            },
        )
        seg_g = emit_kernel_segment(t_gemm_v)
        seg_v = emit_kernel_segment(t_vec_v)
        # Confirm both segments independently started from virtual local slot 0
        self.assertIn(0, seg_g.used_events)
        self.assertIn(0, seg_v.used_events)
        spliced_v = schedule_tiles([seg_g, seg_v], [t_gemm_v, t_vec_v], append_halt=True)
        rep_v = verify_static_gates(spliced_v, self.isa)
        self.assertTrue(rep_v.passed)
        self.assertTrue(all(v == 0 for v in rep_v.final_events.values()))
        self.assertTrue(all(v <= 15 for v in rep_v.max_in_flight_events.values()))

        # 3) Full 16-slot unlocking (EVT 15 actively used) AND >16 chromatic-number Star Barrier fallback:
        #    Each independent tile emits 8x SET(TMA_LD) + 8x WAIT(MXU) (w_max=8; 8+8=16 > 15 hardware limit,
        #    and no reverse MXU->TMA_LD HB edge), forcing exact pairwise conflict across all tiles!
        def _make_dummy_tile(idx: int) -> TileSpec:
            base = idx * 32
            return TileSpec(
                op_kind="relu_int8",
                m_tile=16,
                n_tile=16,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={"a": L1Slice(base, 16, bank_group=base // 2048), "out": L1Slice(base + 16, 16, bank_group=(base + 16) // 2048)},
                acc_bank_id=0,
                ext_base_ids={"out": 5},
                extra={"virtual_events": True, "a_in_l1": True, "out_to_ddr": False},
            )

        def _make_w8_ops(tag: str) -> List[KernelOp]:
            return (
                [set_event(PipeId.TMA_LD, 1 << 0, f"{tag}_s{k}") for k in range(8)]
                + [wait_event(PipeId.MXU, 1 << 0, consume=1, comment=f"{tag}_w{k}") for k in range(8)]
            )

        # 3a) Exactly 16 mutually conflicting tiles -> MUST use all 16 slots EVT[0..15] including EVT 15
        tiles_16 = [_make_dummy_tile(i) for i in range(16)]
        ops_16 = [_make_w8_ops(f"t16_{i}") for i in range(16)]
        spliced_16 = schedule_tiles(ops_16, tiles_16, append_halt=True)
        rep_16 = verify_static_gates(spliced_16, self.isa)
        self.assertTrue(rep_16.passed)
        self.assertGreater(rep_16.max_in_flight_events[15], 0)
        self.assertTrue(all(rep_16.max_in_flight_events[s] > 0 for s in range(16)))
        self.assertTrue(all(v == 0 for v in rep_16.final_events.values()))

        # 3b) 18 mutually conflicting tiles (chromatic number 18 > 16!) -> MUST trigger Star Barrier fallback
        tiles_18 = [_make_dummy_tile(i) for i in range(18)]
        ops_18 = [_make_w8_ops(f"t18_{i}") for i in range(18)]
        spliced_18 = schedule_tiles(ops_18, tiles_18, append_halt=True)
        self.assertTrue(any("Barrier#" in op.comment for op in spliced_18))
        rep_18 = verify_static_gates(spliced_18, self.isa)
        self.assertTrue(rep_18.passed)
        self.assertTrue(all(v == 0 for v in rep_18.final_events.values()))
        self.assertTrue(all(v <= 15 for v in rep_18.max_in_flight_events.values()))

    def test_sw_eco02_agu_pp_xor_gate_counterexamples_cross_bg_and_out_of_phase(self) -> None:
        # 1) Counterexample 1: (a=0, span=5, b=4, pp_xor=2) internal flip -> E_CG_L1_OOB
        ce1_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(5, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            agu_init_l1(0, init_l1=0x0000, pp_xor=0x0002, pp_lvl_mask=0x1),
            tma_load_2d_lit(4, agu_alias(0), 0),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c1:
            verify_static_gates(ce1_ops, self.isa)
        self.assertEqual(c1.exception.code, "E_CG_L1_OOB")

        # 2) Counterexample 2: (a=2, span=3, b=4, pp_xor=4) carry wrap -> E_CG_L1_OOB
        ce2_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(3, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            agu_init_l1(0, init_l1=0x0002, pp_xor=0x0004, pp_lvl_mask=0x1),
            tma_load_2d_lit(4, agu_alias(0), 0),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c2:
            verify_static_gates(ce2_ops, self.isa)
        self.assertEqual(c2.exception.code, "E_CG_L1_OOB")

        # 3) Partner OOB: init_l1=0x0000, pp_xor=0x2000 -> pong=0x2000 exceeds 256 KB (0x2000 lines)
        oob_partner = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            agu_init_l1(0, init_l1=0x0000, pp_xor=0x2000, pp_lvl_mask=0x1),
            tma_load_2d_lit(4, agu_alias(0), 0),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c3:
            verify_static_gates(oob_partner, self.isa)
        self.assertEqual(c3.exception.code, "E_CG_L1_OOB")

        # 4) All 6 cross-BG pairs (including 2-bit masks 0x1800 for BG0<->BG3 and BG1<->BG2),
        #    verifying BOTH canonical Ping init_l1=base AND 180-deg out-of-phase consumer init_l1=base^pp_xor!
        all_6_cross_bg = [
            (0x0000, 0x0800),  # BG0 <-> BG1
            (0x0000, 0x1000),  # BG0 <-> BG2
            (0x0000, 0x1800),  # BG0 <-> BG3 (2-bit mask)
            (0x0800, 0x1800),  # BG1 <-> BG2 (2-bit mask)
            (0x0800, 0x1000),  # BG1 <-> BG3
            (0x1000, 0x0800),  # BG2 <-> BG3
        ]
        for base_l1, pp_xor in all_6_cross_bg:
            pong_l1 = base_l1 ^ pp_xor
            for phase_tag, init_l1 in (("canonical_ping", base_l1), ("out_of_phase_pong", pong_l1)):
                with self.subTest(base=hex(base_l1), pp_xor=hex(pp_xor), phase=phase_tag):
                    loop_ops = [
                        cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
                        cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
                        agu_init_l1(0, init_l1=init_l1, pp_xor=pp_xor, pp_lvl_mask=0x1),
                        loop_begin(0, 2, end_pc_off=2),
                        tma_load_2d_lit(4, agu_alias(0), 0),
                        loop_end(0, agu_update_mask=1 << 0),
                        halt_op(),
                    ]
                    rep = verify_static_gates(loop_ops, self.isa)
                    self.assertIsInstance(rep, GateReport)
                    self.assertTrue(rep.passed)

    def test_sw_eco03_ext_io_min_bytes_derivation_npub_0x58_crc32_and_legacy_fallback(self) -> None:
        # 1) Static gate derives ext_io_min_bytes for Slot 4 (lit + @AGU), Slot 5 (lit), and Slot 7 (@AGU)
        ext_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 24, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(24, 1)),
            agu_init_ext(0, 0),
            agu_step(0, 0, 128),
            loop_begin(0, 2, end_pc_off=2),
            tma_load_2d_agu(4, 0x0000, agu_alias(0)),  # iter0: 0+384=384; iter1: 128+384=512
            loop_end(0, agu_update_mask=1 << 0),
            # Slot 7 load: rows=4, row_bytes=64, ext_stride=128, ext_off=64 -> 64 + 3*128 + 64 = 512
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(4, 64, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 2)),
            tma_load_2d_lit(7, 0x0400, 64),
            # Sync TMA_LD -> TMA_ST then store Slot 5: rows=16, row_bytes=16, ext_stride=16, ext_off=0 -> 256
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.TMA_ST, 1 << 0, consume=1),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(16, 16, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(16, 1)),
            tma_store_2d_lit(5, 0, 0x0000),
            halt_op(),
        ]
        rep = verify_static_gates(ext_ops, self.isa)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.ext_io_min_bytes, (512, 256, 512))

        # 2) LLD §6.3 bit-exact 4-insn + 140B weight .npub anchor verification (target vs legacy CRC32)
        ops_4 = [
            mxu_gemm(0xC800, 0x0200, 0x0100, DType.INT8, acc_en=0, wgt_same_as_act=1),
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, DType.INT8)),
            wait_event(PipeId.MXU, 1 << 12, consume=1),
            halt_op(notify_host=1, completion_code=0),
        ]
        cmd_4 = assemble_ops(ops_4, self.isa).to_bytes()
        wgt_140 = bytes(range(140))
        blob_eco = pack_npub(cmd_4, wgt_bytes=wgt_140, arena_size=1024, ext_io_min_bytes=(384, 256, 0))
        blob_leg = pack_npub(cmd_4, wgt_bytes=wgt_140, arena_size=1024, ext_io_min_bytes=(0, 0, 0))
        self.assertEqual(len(blob_eco), 384)
        self.assertEqual(struct.unpack_from("<3Q", blob_eco, 0x58), (384, 256, 0))
        self.assertEqual(blob_eco[0x70:0x80], b"\x00" * 16)
        hdr_eco, _, _, _ = unpack_npub(blob_eco)
        hdr_leg, _, _, _ = unpack_npub(blob_leg)
        self.assertEqual(hdr_eco.payload_crc32, 0x3DFEFBDC)
        self.assertEqual(hdr_leg.payload_crc32, 0x3DFEFBDC)
        self.assertEqual(hdr_eco.header_crc32, 0x63D2F3DE)
        self.assertEqual(hdr_leg.header_crc32, 0xE9401652)
        self.assertEqual(hdr_eco.ext_io_min_bytes, (384, 256, 0))
        self.assertEqual(hdr_leg.ext_io_min_bytes, (0, 0, 0))

    def test_cli_inspect_ext_io_fence_json_legacy_and_disasm_closed_loop(self) -> None:
        # Verify canonical mlp2_16x64x64_res.onnx benchmark (66 insns, 9,920 B, SW-ECO-03 CRC 0x4e401961 / 0xad8a9078)
        # AND legacy (0,0,0) fallback (header CRC 0x948a92c0 / payload 0xad8a9078) via CLI inspect/disasm.
        fixture = pathlib.Path(__file__).resolve().parents[3] / "verif" / "e2e" / "fixtures" / "mlp2_16x64x64_res.onnx"
        self.assertTrue(fixture.is_file(), f"Missing benchmark fixture: {fixture}")

        with tempfile.TemporaryDirectory() as td:
            npub_p = pathlib.Path(td) / "mlp2_eco03.npub"
            legacy_p = pathlib.Path(td) / "mlp2_legacy.npub"
            rep_p = pathlib.Path(td) / "report.json"

            buf_cmp = io.StringIO()
            with contextlib.redirect_stdout(buf_cmp):
                rc_cmp = cli_main(["compile", str(fixture), "-o", str(npub_p), "--report-json", str(rep_p)])
            self.assertEqual(rc_cmp, 0)

            hdr, cmd_b, wgt_b, const_b = unpack_npub(npub_p.read_bytes())
            self.assertEqual(hdr.cmd_size, 66 * 8)
            self.assertEqual(hdr.ext_io_min_bytes, (1024, 1024, 0))
            self.assertEqual(hdr.header_crc32, 0x4E401961)
            self.assertEqual(hdr.payload_crc32, 0xAD8A9078)

            # Inspect text output
            buf_ins = io.StringIO()
            with contextlib.redirect_stdout(buf_ins):
                rc_ins = cli_main(["inspect", str(npub_p)])
            self.assertEqual(rc_ins, 0)
            ins_txt = buf_ins.getvalue()
            self.assertIn("header=0x4e401961, payload=0xad8a9078", ins_txt)
            self.assertIn("Ext IO Fence   : input0=1024 B, output=1024 B, ext7=0 B", ins_txt)

            # Inspect --json output
            buf_json = io.StringIO()
            with contextlib.redirect_stdout(buf_json):
                rc_json = cli_main(["inspect", "--json", str(npub_p)])
            self.assertEqual(rc_json, 0)
            jdata = json.loads(buf_json.getvalue())
            self.assertEqual(jdata["ext_io_min_bytes"], [1024, 1024, 0])
            self.assertEqual(jdata["header_crc32"], "0x4e401961")
            self.assertEqual(jdata["payload_crc32"], "0xad8a9078")

            # Legacy (0,0,0) .npub backward compatibility check
            legacy_blob = pack_npub(
                cmd_b,
                wgt_bytes=wgt_b,
                const_bytes=const_b,
                isa_major=hdr.isa_major,
                isa_minor=hdr.isa_minor,
                req_cap_mask=hdr.req_cap_mask,
                arena_size=hdr.arena_size,
                kv_size=hdr.kv_size,
                ext_io_min_bytes=(0, 0, 0),
            )
            legacy_p.write_bytes(legacy_blob)
            buf_leg = io.StringIO()
            with contextlib.redirect_stdout(buf_leg):
                rc_leg = cli_main(["inspect", str(legacy_p)])
            self.assertEqual(rc_leg, 0)
            leg_txt = buf_leg.getvalue()
            self.assertIn("header=0x948a92c0, payload=0xad8a9078", leg_txt)
            self.assertIn("Ext IO Fence   : input0=0 B, output=0 B, ext7=0 B", leg_txt)

            # Disasm check
            buf_dis = io.StringIO()
            with contextlib.redirect_stdout(buf_dis):
                rc_dis = cli_main(["disasm", str(npub_p)])
            self.assertEqual(rc_dis, 0)
            self.assertIn("0065: 0x0fc1000000000000  HALT", buf_dis.getvalue())


def _pack_im2col_fmap(in_h: int, in_w: int, in_c: int, *, dtype: int = int(DType.INT8), layout: int = 0, rsvd: int = 0) -> int:
    return (
        ((rsvd & 0x1) << 47)
        | ((layout & 0x1) << 46)
        | ((dtype & 0xF) << 42)
        | ((in_h & 0x3FFF) << 28)
        | ((in_w & 0x3FFF) << 14)
        | (in_c & 0x3FFF)
    )


def _pack_im2col_kernel(
    kh: int,
    kw: int,
    *,
    sh: int = 1,
    sw: int = 1,
    dh: int = 1,
    dw: int = 1,
    pt: int = 0,
    pb: int = 0,
    pl: int = 0,
    pr: int = 0,
    deconv: int = 0,
    rsvd: int = 0,
) -> int:
    return (
        ((rsvd & 0x7F) << 41)
        | ((deconv & 0x1) << 40)
        | (((dh - 1) & 0xF) << 36)
        | (((dw - 1) & 0xF) << 32)
        | (((kh - 1) & 0xF) << 28)
        | (((kw - 1) & 0xF) << 24)
        | (((sh - 1) & 0xF) << 20)
        | (((sw - 1) & 0xF) << 16)
        | ((pt & 0xF) << 12)
        | ((pb & 0xF) << 8)
        | ((pl & 0xF) << 4)
        | (pr & 0xF)
    )


def _pack_im2col_tile(out_w: int, oh_start: int, ow_start: int, out_pix_cnt: int, ic_tile_bytes: int) -> int:
    return (
        ((out_w & 0x7FF) << 37)
        | ((oh_start & 0x7FF) << 26)
        | ((ow_start & 0x7FF) << 15)
        | (((out_pix_cnt - 1) & 0x7F) << 8)
        | ((ic_tile_bytes - 1) & 0xFF)
    )


def _pack_resize_shape(in_h: int, in_w: int, out_h: int, out_w: int) -> int:
    return ((in_h & 0xFFF) << 36) | ((in_w & 0xFFF) << 24) | ((out_h & 0xFFF) << 12) | (out_w & 0xFFF)


def _pack_resize_ctrl(
    y_off: int,
    x_off: int,
    c_lines: int,
    *,
    coord_mode: int = 0,
    layout: int = 0,
    rsvd: int = 0,
) -> int:
    return (
        ((y_off & 0xFFF) << 36)
        | ((x_off & 0xFFF) << 24)
        | ((c_lines & 0xFFF) << 12)
        | ((rsvd & 0x3FF) << 2)
        | ((coord_mode & 0x1) << 1)
        | (layout & 0x1)
    )


class Test32cPhase2A2VisionLutAndCostCacheWhitebox(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()

    def test_phase2a2_24_active_insns_encoding_and_csr_aux_optimizer(self) -> None:
        # 1) Exact 24 active Phase 2A-2 instructions (19 Iter-1 + 5 Vision/LUT), 15 disallowed
        self.assertEqual(len(PHASE2A2_ALLOWED_INSNS), 24)
        disallowed_15 = set(self.isa.insns_by_mnemonic.keys()) - set(PHASE2A2_ALLOWED_INSNS)
        self.assertEqual(len(disallowed_15), 15)
        for mnem in sorted(disallowed_15):
            with self.assertRaises(CompilerError) as c_dis:
                assemble_ops([KernelOp(mnem)], self.isa)
            self.assertEqual(c_dis.exception.code, "E_CG_OPCODE_DISALLOWED")

        # 2) CSR alias resolution for multiplexed AUX slots 0x1B..0x1D
        self.assertEqual(self.isa.resolve_csr_id("CSR_IM2COL_FMAP"), 0x1B)
        self.assertEqual(self.isa.resolve_csr_id("CSR_RESIZE_SHAPE"), 0x1B)
        self.assertEqual(self.isa.resolve_csr_id("CSR_IM2COL_KERNEL"), 0x1C)
        self.assertEqual(self.isa.resolve_csr_id("CSR_RESIZE_CTRL"), 0x1C)
        self.assertEqual(self.isa.resolve_csr_id("CSR_IM2COL_TILE"), 0x1D)

        # 3) Roundtrip encode/disasm of the 5 Phase 2A-2 vision instructions + AUX0..2 full 48-bit CSRs
        vision_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_AUX0, 0xFFFF_FFFF_FFFF),
            cfg_seti(CsrId.CSR_TMA_LD_AUX1, 0xABCD_1234_5678),
            cfg_seti(CsrId.CSR_TMA_LD_AUX2, 0x1234_5678_9ABC),
            cfg_seti(CsrId.CSR_QUANT_0, (1 << 42) | (0x3C00 << 16)),  # scale_is_fp16=1, shift=0
            KernelOp("TMA_LOAD_IM2COL", flags={"base_id": 4, "pad_en": 1, "out_layout": 1}, dst=0x0100, src0=2, src1=64),
            KernelOp("TMA_RESIZE", flags={"dtype": int(DType.UINT8), "mode": 1, "align_corners": 0}, dst=0x1000, src0=0x0000, src1=0xF004),
            KernelOp("VEC_FMA", flags={"dtype": int(DType.INT32), "src1_scalar": 0, "sat_en": 1}, dst=0x0400, src0=0x0100, src1=0x0200),
            KernelOp("VEC_CAST", flags={"dst_dtype": int(DType.FP16), "round_mode": 0}, dst=0x0500, src0=0x0100, src1=(1 << 4) | int(DType.INT8)),
            KernelOp("VEC_SFU", flags={"dtype": int(DType.INT8)}, dst=0x0600, src0=0x0100, src1=8),
            halt_op(),
        ]
        prog = assemble_ops(vision_ops, self.isa)
        self.assertEqual(len(prog.insns), len(vision_ops))
        for orig, mi in zip(vision_ops, prog.insns):
            dec = disassemble_u64(mi.encode_u64(), self.isa)
            self.assertEqual(dec.mnemonic, orig.mnemonic)
            self.assertEqual(dec.flags, orig.flags)
            self.assertEqual((dec.dst, dec.src0, dec.src1, dec.imm48), (orig.dst, orig.src0, orig.src1, orig.imm48))

        # 4) CSR Optimizer: allows scale_is_fp16=1 && shift_amt==0 & full 48-bit 0x1B..0x1D;
        #    rejects scale_is_fp16=1 && shift_amt!=0; respects TMA_LOAD_IM2COL as consumer of 0x1B..0x1D (blocks unsafe LICM)
        with self.assertRaises(CompilerError) as c_badq:
            optimize_csrs([cfg_seti(CsrId.CSR_QUANT_0, (1 << 42) | (4 << 32)), halt_op()], self.isa)
        self.assertEqual(c_badq.exception.code, "E_CG_OPCODE_DISALLOWED")

        fmap_0 = cfg_seti(CsrId.CSR_TMA_LD_AUX0, _pack_im2col_fmap(8, 8, 32))
        fmap_1 = cfg_seti(CsrId.CSR_TMA_LD_AUX0, _pack_im2col_fmap(16, 16, 32))
        loop_im2col = [
            fmap_0,
            loop_begin(0, 2, end_pc_off=3),
            KernelOp("TMA_LOAD_IM2COL", flags={"base_id": 4, "pad_en": 0, "out_layout": 0}, dst=0x0000, src0=0, src1=0),
            fmap_1,
            loop_end(0, 0),
            halt_op(),
        ]
        opt_im = optimize_csrs(loop_im2col, self.isa)
        lb = next(i for i, o in enumerate(opt_im) if o.mnemonic == "LOOP_BEGIN")
        # fmap_1 MUST NOT be hoisted before LOOP_BEGIN because TMA_LOAD_IM2COL reads 0x1B before the write
        pre_vals = [o.imm48 for o in opt_im[:lb] if o.mnemonic == "CFG_SETI" and o.csr_id == CsrId.CSR_TMA_LD_AUX0]
        self.assertEqual(pre_vals, [fmap_0.imm48])

    def test_phase2a2_lut_sram_bidirectional_sync_coloring_and_race_gates(self) -> None:
        # 1) LLD §3.2.4 2-Bank concurrent replacement via TileSpec.lut_sync_edges + schedule_tiles 16-Event coloring:
        #    Tile 0: load Bank 0 (T0) & VEC_SFU(8)
        #    Tile 1: preload Bank 1 (T1) while Bank 0 finishes
        #    Tile 2: evict & overwrite Bank 0 (T2) -> needs WAR-LUT (Tile 0 VEC -> Tile 2 TMA_LD)
        #    Tile 3: consume Bank 1 (T1) -> needs RAW-LUT (Tile 1 TMA_LD -> Tile 3 VEC)
        #    Tile 4: consume Bank 0 (T2) -> needs RAW-LUT (Tile 2 TMA_LD -> Tile 4 VEC)
        #    Tile 5: reuse resident Bank 0 (T2, lut_already_loaded=True) -> zero duplicate RAW-LUT!
        def _lut_tile(
            in_base: int,
            out_base: int,
            *,
            bank_id: int,
            lut_id: str,
            already_loaded: bool = False,
            sync_edges: Tuple[LutSyncEdge, ...] = (),
        ) -> TileSpec:
            return TileSpec(
                op_kind="silu_lut_int8",
                m_tile=16,
                n_tile=32,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(in_base, 16, bank_group=in_base // 2048),
                    "out": L1Slice(out_base, 16, bank_group=out_base // 2048),
                },
                acc_bank_id=0,
                ext_base_ids={"out": 5},
                lut_const_id=lut_id,
                lut_bank_id=bank_id,
                lut_already_loaded=already_loaded,
                lut_sync_edges=sync_edges,
                extra={"a_in_l1": True, "out_to_ddr": False},
            )

        t0 = _lut_tile(
            0x0000, 0x0100, bank_id=0, lut_id="silu_t0",
            sync_edges=(LutSyncEdge("RAW_LUT", 0, "silu_t0", "TMA_LD", "VEC", producer_tile_idx=0, consumer_tile_idx=0),),
        )
        t1 = _lut_tile(0x0020, 0x0120, bank_id=1, lut_id="silu_t1")
        t2 = _lut_tile(
            0x0040, 0x0140, bank_id=0, lut_id="silu_t2",
            sync_edges=(LutSyncEdge("WAR_LUT", 0, "silu_t2", "VEC", "TMA_LD", producer_tile_idx=0, consumer_tile_idx=2),),
        )
        t3 = _lut_tile(
            0x0060, 0x0160, bank_id=1, lut_id="silu_t1",
            sync_edges=(LutSyncEdge("RAW_LUT", 1, "silu_t1", "TMA_LD", "VEC", producer_tile_idx=1, consumer_tile_idx=3),),
        )
        t4 = _lut_tile(
            0x0080, 0x0180, bank_id=0, lut_id="silu_t2",
            sync_edges=(LutSyncEdge("RAW_LUT", 0, "silu_t2", "TMA_LD", "VEC", producer_tile_idx=2, consumer_tile_idx=4),),
        )
        t5 = _lut_tile(0x00A0, 0x01A0, bank_id=0, lut_id="silu_t2", already_loaded=True)

        ops_t0 = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(8, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(16, 32, 1)),
            tma_load_2d_lit(6, LUT_SRAM_BASE + 0 * 16, 0),
            KernelOp("VEC_SFU", flags={"dtype": int(DType.INT8)}, dst=0x0100, src0=0x0000, src1=8),
        ]
        ops_t1 = [
            tma_load_2d_lit(6, LUT_SRAM_BASE + 1 * 16, 256),
        ]
        ops_t2 = [
            tma_load_2d_lit(6, LUT_SRAM_BASE + 0 * 16, 512),
        ]
        ops_t3 = [
            KernelOp("VEC_SFU", flags={"dtype": int(DType.INT8)}, dst=0x0160, src0=0x0060, src1=9),
        ]
        ops_t4 = [
            KernelOp("VEC_SFU", flags={"dtype": int(DType.INT8)}, dst=0x0180, src0=0x0080, src1=8),
        ]
        ops_t5 = [
            KernelOp("VEC_SFU", flags={"dtype": int(DType.INT8)}, dst=0x01A0, src0=0x00A0, src1=8),
        ]

        spliced = schedule_tiles([ops_t0, ops_t1, ops_t2, ops_t3, ops_t4, ops_t5], [t0, t1, t2, t3, t4, t5], append_halt=True)
        rep = verify_static_gates(spliced, self.isa, const_size=768)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.req_cap_mask, PHASE2A2_HW_CAP_MASK)
        self.assertTrue(all(v == 0 for v in rep.final_events.values()))

        # Opposite-direction overlapping edges MUST get distinct physical event slots
        raw_lut_slots = {
            op.dst for op in spliced
            if op.mnemonic == "SET_EVENT" and op.flags.get("src_pipe_id") == PipeId.TMA_LD and "RAW-LUT" in op.comment
        }
        war_lut_slots = {
            op.dst for op in spliced
            if op.mnemonic == "SET_EVENT" and op.flags.get("src_pipe_id") == PipeId.VEC and "WAR-LUT" in op.comment
        }
        self.assertTrue(raw_lut_slots and war_lut_slots)
        self.assertEqual(raw_lut_slots & war_lut_slots, set())
        # Verify exactly 3 RAW-LUT sets (T0, T1, T2) -> T5 reuse added 0 duplicate barriers!
        raw_lut_set_ops = [
            op for op in spliced
            if op.mnemonic == "SET_EVENT" and op.flags.get("src_pipe_id") == PipeId.TMA_LD and "RAW-LUT" in op.comment
        ]
        self.assertEqual(len(raw_lut_set_ops), 3)

        # 2) StaticGate negative tests for LUT_SRAM:
        base_cfg = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(8, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(16, 32, 1)),
        ]
        # 2a) Uninitialized LUT_BANK read -> E_CG_DATA_RACE
        with self.assertRaises(CompilerError) as c_uninit:
            verify_static_gates(
                base_cfg + [KernelOp("VEC_SFU", flags={"dtype": int(DType.INT8)}, dst=0x0100, src0=0x0000, src1=8), halt_op()],
                self.isa,
            )
        self.assertEqual(c_uninit.exception.code, "E_CG_DATA_RACE")

        # 2b) Missing RAW-LUT (TMA_LD -> VEC) -> E_CG_DATA_RACE
        with self.assertRaises(CompilerError) as c_no_raw:
            verify_static_gates(
                base_cfg + [
                    tma_load_2d_lit(6, LUT_SRAM_BASE, 0),
                    KernelOp("VEC_SFU", flags={"dtype": int(DType.INT8)}, dst=0x0100, src0=0x0000, src1=8),
                    halt_op(),
                ],
                self.isa,
            )
        self.assertEqual(c_no_raw.exception.code, "E_CG_DATA_RACE")

        # 2c) Missing WAR-LUT (VEC -> TMA_LD overwrite same bank) -> E_CG_DATA_RACE
        with self.assertRaises(CompilerError) as c_no_war:
            verify_static_gates(
                base_cfg + [
                    tma_load_2d_lit(6, LUT_SRAM_BASE, 0),
                    set_event(PipeId.TMA_LD, 1 << EVT_LUT_RAW),
                    wait_event(PipeId.VEC, 1 << EVT_LUT_RAW, consume=1),
                    KernelOp("VEC_SFU", flags={"dtype": int(DType.INT8)}, dst=0x0100, src0=0x0000, src1=8),
                    # Overwrite Bank 0 without WAR-LUT from VEC!
                    tma_load_2d_lit(6, LUT_SRAM_BASE, 256),
                    halt_op(),
                ],
                self.isa,
            )
        self.assertEqual(c_no_war.exception.code, "E_CG_DATA_RACE")

        # 2d) LUT_SRAM OOB (> 0xE07F) and ConstBlob fence overflow -> E_CG_L1_OOB
        with self.assertRaises(CompilerError) as c_lut_oob:
            verify_static_gates(base_cfg + [tma_load_2d_lit(6, 0xE07C, 0), halt_op()], self.isa)
        self.assertEqual(c_lut_oob.exception.code, "E_CG_L1_OOB")

        with self.assertRaises(CompilerError) as c_const_oob:
            verify_static_gates(base_cfg + [tma_load_2d_lit(6, LUT_SRAM_BASE, 256), halt_op()], self.isa, const_size=256)
        self.assertEqual(c_const_oob.exception.code, "E_CG_L1_OOB")

    def test_phase2a2_tma_load_im2col_gates_pad_val_and_tight_ext_io_min_bytes(self) -> None:
        # 1) LLD §5.2.4 Example A: YOLOv8s P3 80x80x128 INT8 3x3 s=1 p=1
        #    Tile 0 (oh=0, ow=0, out_pix_cnt=32, ic=128) -> 14,464 B;
        #    Last tile (oh=79, ow=48, out_pix_cnt=32, ic=128) -> 819,200 B (exact unique DDR fmap, NOT 9x = 7,372,800 B!)
        tile0_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(0, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(0, 0, 0x0000)),
            cfg_seti(CsrId.CSR_TMA_LD_AUX0, _pack_im2col_fmap(80, 80, 128)),
            cfg_seti(CsrId.CSR_TMA_LD_AUX1, _pack_im2col_kernel(3, 3, sh=1, sw=1, pt=1, pb=1, pl=1, pr=1)),
            cfg_seti(CsrId.CSR_TMA_LD_AUX2, _pack_im2col_tile(80, 0, 0, 32, 128)),
            KernelOp("TMA_LOAD_IM2COL", flags={"base_id": 4, "pad_en": 1, "out_layout": 0}, dst=0x0000, src0=0, src1=0),
            halt_op(),
        ]
        rep0 = verify_static_gates(tile0_ops, self.isa)
        self.assertTrue(rep0.passed)
        self.assertEqual(rep0.ext_io_min_bytes, (14464, 0, 0))
        self.assertEqual(rep0.req_cap_mask, PHASE2A2_HW_CAP_MASK)

        full_ops = tile0_ops[:-1] + [
            cfg_seti(CsrId.CSR_TMA_LD_AUX2, _pack_im2col_tile(80, 79, 48, 32, 128)),
            KernelOp("TMA_LOAD_IM2COL", flags={"base_id": 4, "pad_en": 1, "out_layout": 0}, dst=0x0000, src0=0, src1=0),
            halt_op(),
        ]
        rep_full = verify_static_gates(full_ops, self.isa)
        self.assertTrue(rep_full.passed)
        self.assertEqual(rep_full.ext_io_min_bytes, (819200, 0, 0))

        # 2) Even-size stride=2 downsampling tight bound (80x80x128, 1x1 s=2 p=0, fmap_ext_off32=4096):
        #    last tile reaches (ih_max, iw_max) = (78, 78) -> 4096 + (78*80 + 78)*128 + 128 = 812,928 B
        s2_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(4096, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(0, 0, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_AUX0, _pack_im2col_fmap(80, 80, 128)),
            cfg_seti(CsrId.CSR_TMA_LD_AUX1, _pack_im2col_kernel(1, 1, sh=2, sw=2)),
            cfg_seti(CsrId.CSR_TMA_LD_AUX2, _pack_im2col_tile(40, 39, 0, 40, 128)),
            KernelOp("TMA_LOAD_IM2COL", flags={"base_id": 4, "pad_en": 0, "out_layout": 0}, dst=0x0000, src0=0, src1=0),
            halt_op(),
        ]
        rep_s2 = verify_static_gates(s2_ops, self.isa)
        self.assertTrue(rep_s2.passed)
        self.assertEqual(rep_s2.ext_io_min_bytes, (812928, 0, 0))

        # 3) Flat out_layout=1 + MaxPool2d pad_val q_min enforcement
        mp_ok = [
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(0, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(0, 0, 0x0080)),  # INT8 q_min=-128 (0x80)
            cfg_seti(CsrId.CSR_TMA_LD_AUX0, _pack_im2col_fmap(8, 8, 32)),
            cfg_seti(CsrId.CSR_TMA_LD_AUX1, _pack_im2col_kernel(3, 3, pt=1, pb=1, pl=1, pr=1)),
            cfg_seti(CsrId.CSR_TMA_LD_AUX2, _pack_im2col_tile(8, 0, 0, 8, 32)),
            KernelOp("TMA_LOAD_IM2COL", flags={"base_id": 4, "pad_en": 1, "out_layout": 1}, dst=0x0000, src0=0, src1=0, comment="MaxPool2d"),
            halt_op(),
        ]
        self.assertTrue(verify_static_gates(mp_ok, self.isa).passed)

        # MaxPool2d with act_zp=0 instead of q_min=0x80 -> E_CG_OPCODE_DISALLOWED
        mp_bad = list(mp_ok)
        mp_bad[1] = cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(0, 0, 0x0000))
        with self.assertRaises(CompilerError) as c_mp:
            verify_static_gates(mp_bad, self.isa)
        self.assertEqual(c_mp.exception.code, "E_CG_OPCODE_DISALLOWED")

        # 4) Reserved bits & illegal params on AUX0/AUX1/AUX2
        bad_rsvd_aux0 = list(tile0_ops)
        bad_rsvd_aux0[2] = cfg_seti(CsrId.CSR_TMA_LD_AUX0, _pack_im2col_fmap(80, 80, 128, rsvd=1))
        with self.assertRaises(CompilerError) as c_r0:
            verify_static_gates(bad_rsvd_aux0, self.isa)
        self.assertEqual(c_r0.exception.code, "E_CG_RSVD_NONZERO")

        bad_rsvd_aux1 = list(tile0_ops)
        bad_rsvd_aux1[3] = cfg_seti(CsrId.CSR_TMA_LD_AUX1, _pack_im2col_kernel(3, 3, rsvd=1))
        with self.assertRaises(CompilerError) as c_r1:
            verify_static_gates(bad_rsvd_aux1, self.isa)
        self.assertEqual(c_r1.exception.code, "E_CG_RSVD_NONZERO")

        bad_ic_oob = list(tile0_ops)
        bad_ic_oob[5] = KernelOp("TMA_LOAD_IM2COL", flags={"base_id": 4, "pad_en": 1, "out_layout": 0}, dst=0x0000, src0=0, src1=64)
        with self.assertRaises(CompilerError) as c_ic:
            verify_static_gates(bad_ic_oob, self.isa)
        self.assertEqual(c_ic.exception.code, "E_CG_OPCODE_DISALLOWED")

    def test_phase2a2_tma_resize_non_overlap_and_vision_vec_ppu_gates(self) -> None:
        # 1) TMA_RESIZE (LLD §5.2.4 Example B): 2x nearest 2x20x8 -> 4x40x8, scale=2.0 (0x4000)
        resize_ok = [
            movi(0xF004, 0x4000_4000),  # {scale_h=2.0, scale_w=2.0}
            cfg_seti(CsrId.CSR_TMA_LD_AUX0, _pack_resize_shape(2, 20, 4, 40)),
            cfg_seti(CsrId.CSR_TMA_LD_AUX1, _pack_resize_ctrl(0, 0, 8, coord_mode=0, layout=0)),
            KernelOp("TMA_RESIZE", flags={"dtype": int(DType.INT8), "mode": 0, "align_corners": 0}, dst=0x1000, src0=0x0000, src1=0xF004),
            halt_op(),
        ]
        rep_r = verify_static_gates(resize_ok, self.isa)
        self.assertTrue(rep_r.passed)
        self.assertEqual(rep_r.req_cap_mask, PHASE2A2_HW_CAP_MASK)

        # Overlap counterexample: l1_dst=0x0100 overlaps src [0x0000, 0x0140) -> E_CG_DATA_RACE!
        resize_overlap = list(resize_ok)
        resize_overlap[3] = KernelOp("TMA_RESIZE", flags={"dtype": int(DType.INT8), "mode": 0, "align_corners": 0}, dst=0x0100, src0=0x0000, src1=0xF004)
        with self.assertRaises(CompilerError) as c_ov:
            verify_static_gates(resize_overlap, self.isa)
        self.assertEqual(c_ov.exception.code, "E_CG_DATA_RACE")

        # align_corners=1 && half_pixel (coord_mode=1) -> E_CG_OPCODE_DISALLOWED
        resize_ac_hp = list(resize_ok)
        resize_ac_hp[2] = cfg_seti(CsrId.CSR_TMA_LD_AUX1, _pack_resize_ctrl(0, 0, 8, coord_mode=1, layout=0))
        resize_ac_hp[3] = KernelOp("TMA_RESIZE", flags={"dtype": int(DType.INT8), "mode": 0, "align_corners": 1}, dst=0x1000, src0=0x0000, src1=0xF004)
        with self.assertRaises(CompilerError) as c_achp:
            verify_static_gates(resize_ac_hp, self.isa)
        self.assertEqual(c_achp.exception.code, "E_CG_OPCODE_DISALLOWED")

        # Invalid FP16 scales (0, negative, Inf, NaN, <= 2^-16) -> E_CG_OPCODE_DISALLOWED
        for bad_scale in (0x0000_4000, 0xC000_4000, 0x7C00_4000, 0x7E00_4000, 0x0100_4000):
            bad_s = list(resize_ok)
            bad_s[0] = movi(0xF004, bad_scale)
            with self.assertRaises(CompilerError) as c_sc:
                verify_static_gates(bad_s, self.isa)
            self.assertEqual(c_sc.exception.code, "E_CG_OPCODE_DISALLOWED")

        # 2) VEC_ADD/SUB/MUL/MAX UINT8 (0x1) pass
        vec_u8 = [
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(4, 32, 1)),
            vec_add(0x0100, 0x0000, 0x0020, DType.UINT8, src1_scalar=0, sat_en=1),
            KernelOp("VEC_SUB", flags={"dtype": int(DType.UINT8), "src1_scalar": 0, "sat_en": 1}, dst=0x0100, src0=0x0000, src1=0x0020),
            KernelOp("VEC_MUL", flags={"dtype": int(DType.UINT8), "src1_scalar": 0, "sat_en": 1}, dst=0x0100, src0=0x0000, src1=0x0020),
            vec_max(0x0100, 0x0000, 0x0020, DType.UINT8, src1_scalar=0),
            halt_op(),
        ]
        self.assertTrue(verify_static_gates(vec_u8, self.isa).passed)

        # 3) VEC_FMA: DST enters BOTH read and write sets -> missing TMA_LD->VEC sync on DST raises E_CG_DATA_RACE!
        fma_race = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(4, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(4, 8, 1)),
            tma_load_2d_lit(4, 0x0300, 0),  # initializes accumulator buffer at 0x0300
            KernelOp("VEC_FMA", flags={"dtype": int(DType.INT32), "src1_scalar": 0, "sat_en": 1}, dst=0x0300, src0=0x0100, src1=0x0200, comment="DWConv tap0"),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c_fma_race:
            verify_static_gates(fma_race, self.isa)
        self.assertEqual(c_fma_race.exception.code, "E_CG_DATA_RACE")

        fma_synced = fma_race[:4] + [
            set_event(PipeId.TMA_LD, 1 << 5),
            wait_event(PipeId.VEC, 1 << 5, consume=1),
            fma_race[4],
            halt_op(),
        ]
        self.assertTrue(verify_static_gates(fma_synced, self.isa).passed)

        # 4) VEC_CAST: 5x5 pass, unequal-width overlap -> E_CG_DATA_RACE, equal-width in-place pass, scalar FP16 low-16 pass
        cast_equal_ok = [
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(4, 32, 1)),
            KernelOp("VEC_CAST", flags={"dst_dtype": int(DType.UINT8), "round_mode": 0}, dst=0x0100, src0=0x0100, src1=(1 << 4) | int(DType.INT8)),
            KernelOp("VEC_CAST", flags={"dst_dtype": int(DType.FP16), "round_mode": 1}, dst=0xF005, src0=0xF004, src1=(1 << 4) | int(DType.INT32)),
            halt_op(),
        ]
        self.assertTrue(verify_static_gates(cast_equal_ok, self.isa).passed)

        cast_unequal_overlap = [
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(4, 32, 0)),
            KernelOp("VEC_CAST", flags={"dst_dtype": int(DType.INT32), "round_mode": 0}, dst=0x0102, src0=0x0100, src1=(1 << 4) | int(DType.INT8)),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c_cu:
            verify_static_gates(cast_unequal_overlap, self.isa)
        self.assertEqual(c_cu.exception.code, "E_CG_DATA_RACE")

        # 5) PPU_STORE: UINT8(0x1) & FP16(0x8) with scale_is_fp16==1 && shift_amt==0 pass; Q15(0x4) & mismatched interlock fail
        ppu_base = [
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 2, 1, DType.INT8)),
            cfg_seti(CsrId.CSR_PPU_ATTR, pack_csr_ppu_attr(0, 0, DType.FP16, 0, 0)),
        ]
        ppu_fp16_ok = ppu_base + [
            cfg_seti(CsrId.CSR_QUANT_0, (1 << 42) | (0x3C00 << 16)),  # scale_is_fp16=1, shift=0
            ppu_store(0x1000, 0xC000, 0, DType.FP16, bias_en=0, acc_is_fp32=0),
            halt_op(),
        ]
        rep_fp16 = verify_static_gates(ppu_fp16_ok, self.isa)
        self.assertTrue(rep_fp16.passed)
        self.assertEqual(rep_fp16.req_cap_mask, PHASE2A2_HW_CAP_MASK)
        self.assertEqual(rep_fp16.req_cap_mask & CAP_FP16, 0)

        # Reject Q15 (0x4)
        with self.assertRaises(CompilerError) as c_q15:
            verify_static_gates(
                ppu_base + [ppu_store(0x1000, 0xC000, 0, DType.Q15, bias_en=0, acc_is_fp32=0), halt_op()],
                self.isa,
            )
        self.assertEqual(c_q15.exception.code, "E_CG_OPCODE_DISALLOWED")

        # Reject FP16(0x8) with scale_is_fp16=0
        with self.assertRaises(CompilerError) as c_fp16_bad:
            verify_static_gates(
                ppu_base + [
                    cfg_seti(CsrId.CSR_QUANT_0, (8 << 32) | (256 << 16)),
                    ppu_store(0x1000, 0xC000, 0, DType.FP16, bias_en=0, acc_is_fp32=0),
                    halt_op(),
                ],
                self.isa,
            )
        self.assertEqual(c_fp16_bad.exception.code, "E_CG_OPCODE_DISALLOWED")

    def test_phase2a2_cap_im2col_ext_base5_multi_output_and_ext_base6_lut_fence(self) -> None:
        # Pack a vision program using LUT_SRAM (dedup 256B tables in EXT_BASE[6]) + multi-output EXT_BASE[5]
        out_allocs, total_out_b = pack_ext_base5_outputs([("P3", 200), ("P4", 128), ("P5", 64)])
        self.assertEqual([a.ext_offset_bytes for a in out_allocs], [0, 256, 384])
        self.assertEqual(total_out_b, 448)

        lut_silu = bytes(range(256))
        ops = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(8, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(4, 32, 1)),
            tma_load_2d_lit(6, LUT_SRAM_BASE, 0),
            set_event(PipeId.TMA_LD, 1 << EVT_LUT_RAW),
            wait_event(PipeId.VEC, 1 << EVT_LUT_RAW, consume=1),
            KernelOp("VEC_SFU", flags={"dtype": int(DType.INT8)}, dst=0x0100, src0=0x0000, src1=8),
            set_event(PipeId.VEC, 1 << 13),
            wait_event(PipeId.TMA_ST, 1 << 13, consume=1),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(1, 200, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(200, 7)),
            tma_store_2d_lit(5, out_allocs[0].ext_offset_bytes, 0x0100),
            cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(1, 64, 0)),
            cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(64, 2)),
            tma_store_2d_lit(5, out_allocs[2].ext_offset_bytes, 0x0100),
            halt_op(),
        ]
        blob, rep, prog, hdr = pack_program_to_npub(
            ops,
            self.isa,
            lut_tables=[("silu_p3", lut_silu), ("silu_p3", lut_silu)],  # deduplicated to 256B!
            ext_base5_min_bytes=total_out_b,
        )
        self.assertTrue(rep.passed)
        self.assertEqual(hdr.req_cap_mask, 0x21)
        self.assertEqual(hdr.req_cap_mask & CAP_FP16, 0)
        self.assertEqual(hdr.const_size, 256)
        self.assertEqual(hdr.ext_io_min_bytes[1], 448)
        self.assertEqual(prog.infer_req_cap_mask(), 0x21)

        with tempfile.TemporaryDirectory() as td:
            npub_p = pathlib.Path(td) / "vision.npub"
            npub_p.write_bytes(blob)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["inspect", "--json", str(npub_p)])
            self.assertEqual(rc, 0)
            info = json.loads(buf.getvalue())
            self.assertEqual(info["req_cap_mask"], "0x21")
            self.assertEqual(info["req_cap_names"], ["INT8", "IM2COL"])

    def test_cli_compile_cost_cache_hit_stale_warning_fallback_and_npub_determinism(self) -> None:
        fixture = pathlib.Path(__file__).resolve().parents[3] / "verif" / "e2e" / "fixtures" / "mlp2_16x64x64_res.onnx"
        self.assertTrue(fixture.is_file())
        sku_sha = compute_canonical_jsonc_sha256(SKU_JSONC_PATH)
        isa_sha = compute_canonical_jsonc_sha256(ISA_JSONC_PATH)
        bad_sha = "0" * 64

        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)

            # 1) Default (no --cost-cache): load_status == "disabled", warnings == []
            npub_def = td_p / "def.npub"
            rep_def = td_p / "def_rep.json"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = cli_main(["compile", str(fixture), "-o", str(npub_def), "--report-json", str(rep_def)])
            self.assertEqual(rc, 0)
            r_def = json.loads(rep_def.read_text(encoding="utf-8"))
            self.assertEqual(r_def["cost_cache_summary"]["load_status"], "disabled")
            self.assertEqual(r_def["cost_cache_summary"]["warnings"], [])

            # 2) Missing file -> graceful fallback, rc == 0, CACHE_FILE_NOT_FOUND
            npub_miss = td_p / "miss.npub"
            rep_miss = td_p / "miss_rep.json"
            err_miss = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_miss):
                rc = cli_main([
                    "compile", str(fixture), "-o", str(npub_miss),
                    "--cost-cache", str(td_p / "nonexistent.json"),
                    "--report-json", str(rep_miss),
                ])
            self.assertEqual(rc, 0)
            r_miss = json.loads(rep_miss.read_text(encoding="utf-8"))
            self.assertEqual(r_miss["cost_cache_summary"]["load_status"], "missing_fallback")
            self.assertEqual(r_miss["cost_cache_summary"]["warnings"], ["CACHE_FILE_NOT_FOUND"])

            # 3) Corrupt JSON -> graceful fallback, CACHE_JSON_CORRUPT
            corrupt_p = td_p / "corrupt.json"
            corrupt_p.write_text("{not valid json", encoding="utf-8")
            rep_cor = td_p / "cor_rep.json"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = cli_main([
                    "compile", str(fixture), "-o", str(td_p / "cor.npub"),
                    "--cost-cache", str(corrupt_p),
                    "--report-json", str(rep_cor),
                ])
            self.assertEqual(rc, 0)
            r_cor = json.loads(rep_cor.read_text(encoding="utf-8"))
            self.assertEqual(r_cor["cost_cache_summary"]["load_status"], "corrupt_fallback")
            self.assertEqual(r_cor["cost_cache_summary"]["warnings"], ["CACHE_JSON_CORRUPT"])

            # 3b) Corrupt non-UTF-8 raw bytes -> graceful fallback, CACHE_JSON_CORRUPT (zero UnicodeDecodeError)
            non_utf8_p = td_p / "non_utf8.json"
            non_utf8_p.write_bytes(b"\xff\xfe\x00\x80not-utf8")
            rep_nu = td_p / "nu_rep.json"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc_nu = cli_main([
                    "compile", str(fixture), "-o", str(td_p / "nu.npub"),
                    "--cost-cache", str(non_utf8_p),
                    "--report-json", str(rep_nu),
                ])
            self.assertEqual(rc_nu, 0)
            r_nu = json.loads(rep_nu.read_text(encoding="utf-8"))
            self.assertEqual(r_nu["cost_cache_summary"]["load_status"], "corrupt_fallback")
            self.assertEqual(r_nu["cost_cache_summary"]["warnings"], ["CACHE_JSON_CORRUPT"])

            # 4) Wrong schema_version -> CACHE_SCHEMA_MISMATCH
            bad_ver_p = td_p / "bad_ver.json"
            bad_ver_p.write_text(json.dumps({"schema_version": "0.9", "entries": {}}), encoding="utf-8")
            rep_bv = td_p / "bv_rep.json"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = cli_main([
                    "compile", str(fixture), "-o", str(td_p / "bv.npub"),
                    "--cost-cache", str(bad_ver_p),
                    "--report-json", str(rep_bv),
                ])
            self.assertEqual(rc, 0)
            r_bv = json.loads(rep_bv.read_text(encoding="utf-8"))
            self.assertEqual(r_bv["cost_cache_summary"]["load_status"], "corrupt_fallback")
            self.assertEqual(r_bv["cost_cache_summary"]["warnings"], ["CACHE_SCHEMA_MISMATCH"])

            # 5) Valid v1.0 cache with 1 matching entry + 3 stale-hash entries + 1 poisoned bool entry:
            #    MUST aggregate into ONE CACHE_ENTRY_STALE_HASH in cost_cache_summary.warnings with NO per-entry stderr spam!
            valid_rec = CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="gemm_int8",
                tactic_id="gemm_tier1_single_macro_16x64x64",
                shape_key="16x64x64",
                ca_cycles=280,
                est_mfu=0.65,
                pct_of_roofline=88.0,
                bottleneck_class="COMPUTE_BOUND",
                sku_sha256=sku_sha,
                isa_sha256=isa_sha,
                ca_preset="asic",
                verified_backends=("pv", "rtl_k8"),
                tail_sentinel_0xde_ok=True,
                source_plugin="external:test_plugin_A.py",
                timestamp_utc="2026-12-26T01:00:00Z",
            )
            stale_1 = CalibratedTacticCost(
                sku_name="GEN1_4T", op_kind="gemm_int8", tactic_id="t_stale1", shape_key="16x64x64",
                ca_cycles=300, sku_sha256=bad_sha, isa_sha256=isa_sha, ca_preset="asic",
                timestamp_utc="2026-12-26T01:00:00Z",
            )
            stale_2 = CalibratedTacticCost(
                sku_name="GEN1_4T", op_kind="gemm_int8", tactic_id="t_stale2", shape_key="16x64x64",
                ca_cycles=310, sku_sha256=sku_sha, isa_sha256=bad_sha, ca_preset="asic",
                timestamp_utc="2026-12-26T01:00:00Z",
            )
            stale_3 = CalibratedTacticCost(
                sku_name="GEN1_4T", op_kind="gemm_int8", tactic_id="t_stale3", shape_key="16x64x64",
                ca_cycles=320, sku_sha256=sku_sha, isa_sha256=isa_sha, ca_preset="fpga_kv260",
                timestamp_utc="2026-12-26T01:00:00Z",
            )
            c_obj = TacticCostCache()
            for r in (valid_rec, stale_1, stale_2, stale_3):
                c_obj.put(r)
            payload = c_obj.to_payload()
            # Inject 1 poisoned entry (bool ca_cycles)
            poison_dict = valid_rec.to_disk_dict()
            poison_dict["key"]["tactic_id"] = "t_poison_bool"
            poison_dict["ca_cycles"] = True
            payload["entries"][f"GEN1_4T|{sku_sha[:16]}|{isa_sha[:16]}|asic|gemm_int8|16x64x64|t_poison_bool"] = poison_dict

            cache1_p = td_p / "cache_a.json"
            cache1_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            npub_c1 = td_p / "c1.npub"
            rep_c1 = td_p / "c1_rep.json"
            err_c1 = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_c1):
                rc = cli_main([
                    "compile", str(fixture), "-o", str(npub_c1),
                    "--cost-cache", str(cache1_p),
                    "--ca-preset", "asic",
                    "--report-json", str(rep_c1),
                ])
            self.assertEqual(rc, 0)
            r_c1 = json.loads(rep_c1.read_text(encoding="utf-8"))
            ccs = r_c1["cost_cache_summary"]
            self.assertEqual(ccs["load_status"], "loaded")
            self.assertEqual(ccs["entries_total"], 5)
            self.assertEqual(ccs["entries_valid"], 1)
            self.assertEqual(ccs["entries_skipped"], 4)
            self.assertEqual(ccs["stale_hash_count"], 3)
            # Exactly 1 aggregated CACHE_ENTRY_STALE_HASH + 1 CACHE_ENTRY_INVALID_FIELD
            self.assertEqual(ccs["warnings"].count("CACHE_ENTRY_STALE_HASH"), 1)
            self.assertEqual(ccs["warnings"].count("CACHE_ENTRY_INVALID_FIELD"), 1)
            # Zero per-entry spam in stderr: only the single summary line
            stderr_lines = [ln for ln in err_c1.getvalue().splitlines() if ln.strip()]
            self.assertEqual(len(stderr_lines), 1)
            self.assertIn("[npuc] cost_cache status=loaded", stderr_lines[0])
            self.assertNotIn("t_stale1", err_c1.getvalue())

            # 6) Determinism & zero .npub pollution: change timestamp_utc, source_plugin & cache path -> identical .npub SHA-256!
            valid_rec_b = CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="gemm_int8",
                tactic_id="gemm_tier1_single_macro_16x64x64",
                shape_key="16x64x64",
                ca_cycles=280,
                est_mfu=0.65,
                pct_of_roofline=88.0,
                bottleneck_class="COMPUTE_BOUND",
                sku_sha256=sku_sha,
                isa_sha256=isa_sha,
                ca_preset="asic",
                verified_backends=("pv", "rtl_k8"),
                tail_sentinel_0xde_ok=True,
                source_plugin="external:totally_different_plugin_B.py",
                timestamp_utc="2099-01-01T23:59:59Z",
            )
            c_obj_b = TacticCostCache()
            c_obj_b.put(valid_rec_b)
            cache2_p = td_p / "cache_b_different_name.json"
            c_obj_b.save(cache2_p)
            npub_c2 = td_p / "c2.npub"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc2 = cli_main([
                    "compile", str(fixture), "-o", str(npub_c2),
                    "--cost-cache", str(cache2_p),
                    "--ca-preset", "asic",
                ])
            self.assertEqual(rc2, 0)
            b1 = npub_c1.read_bytes()
            b2 = npub_c2.read_bytes()
            self.assertEqual(hashlib.sha256(b1).hexdigest(), hashlib.sha256(b2).hexdigest())
            self.assertNotIn(b"test_plugin_A", b1)
            self.assertNotIn(b"2026-12-26", b1)
            self.assertNotIn(b"cache_a.json", b1)

    def test_phase2a2_conv3x3_and_dual_branch_detect_head_ppu_aux_war_and_cli_fp16_output_nodes(self) -> None:
        # Regression for Bug #2 (PPU -> TMA_LD aux BG3 WAR barrier when partial SyncAnchors omit bias/scale/zp),
        # CLI --fp16-output-nodes, and 1.3 P2-2 Conv2D/DWConv quantization diagnostics in --report-json.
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

        # 1) Single-layer 1x16x16x16 Conv3x3 OC=16 s=1 p=1 (multi-M-tile with alternating ACC0/1 & BG3 aux reuse)
        g_conv = OnnxGraph(
            name="conv3x3_1x16x16x16",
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
                OnnxTensor("W", [16, 16, 3, 3], ONNX_DTYPE_FLOAT, _det_vals(16 * 16 * 3 * 3, seed=11)),
                OnnxTensor("B", [16], ONNX_DTYPE_FLOAT, _det_vals(16, seed=12)),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 16, 16])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, 16, 16, 16])],
        )
        npub_conv, art_conv = compile_onnx_to_npub(
            encode_onnx_model(OnnxModel(graph=g_conv)),
            [{"X": _det_vals(16 * 16 * 16, seed=13, scale=1.0)}],
        )
        self.assertTrue(art_conv.gate_report.passed)
        self.assertEqual(art_conv.npub_header.req_cap_mask, 0x21)
        self.assertTrue(len(npub_conv) > NPUB_HEADER_SIZE)

        # 2) Dual-branch Detect Head (conv_bbox FP16 + conv_cls INT8) sharing BG3 aux slot 0x1800 (line 6144)
        #    via npuc compile --fp16-output-nodes conv_bbox --report-json
        g_dh = OnnxGraph(
            name="detect_head_fp16_int8",
            nodes=[
                OnnxNode(
                    "Conv",
                    ["X", "W_bbox", "B_bbox"],
                    ["Y_bbox"],
                    name="conv_bbox",
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                    },
                ),
                OnnxNode(
                    "Conv",
                    ["X", "W_cls", "B_cls"],
                    ["Y_cls"],
                    name="conv_cls",
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                    },
                ),
            ],
            initializers=[
                OnnxTensor("W_bbox", [16, 16, 1, 1], ONNX_DTYPE_FLOAT, _det_vals(16 * 16, seed=21)),
                OnnxTensor("B_bbox", [16], ONNX_DTYPE_FLOAT, _det_vals(16, seed=22)),
                OnnxTensor("W_cls", [16, 16, 1, 1], ONNX_DTYPE_FLOAT, _det_vals(16 * 16, seed=23)),
                OnnxTensor("B_cls", [16], ONNX_DTYPE_FLOAT, _det_vals(16, seed=24)),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, 16, 8, 8])],
            outputs=[
                OnnxValueInfo("Y_bbox", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
                OnnxValueInfo("Y_cls", ONNX_DTYPE_FLOAT, [1, 16, 8, 8]),
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            dh_onnx = td_p / "detect_head.onnx"
            dh_npub = td_p / "detect_head.npub"
            dh_rep = td_p / "detect_head_rep.json"
            dh_onnx.write_bytes(encode_onnx_model(OnnxModel(graph=g_dh)))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = cli_main([
                    "compile", str(dh_onnx), "-o", str(dh_npub),
                    "--fp16-output-nodes", "conv_bbox",
                    "--report-json", str(dh_rep),
                ])
            self.assertEqual(rc, 0)
            hdr, cmd_b, _, _ = unpack_npub(dh_npub.read_bytes())
            self.assertEqual(hdr.req_cap_mask, 0x21)
            self.assertEqual(hdr.req_cap_mask & CAP_FP16, 0)
            # Confirm PPU -> TMA_LD WAR barrier was injected before reusing BG3 aux
            ops_dec = [
                disassemble_u64(int.from_bytes(cmd_b[i : i + 8], "little"), self.isa)
                for i in range(0, len(cmd_b), 8)
            ]
            self.assertTrue(verify_static_gates(ops_dec, self.isa).passed)
            self.assertTrue(
                any(
                    op.mnemonic == "SET_EVENT"
                    and op.flags.get("src_pipe_id") == PipeId.PPU
                    and (op.dst & (1 << EVT_PPU2LD_AUX))
                    for op in ops_dec
                )
            )
            rep = json.loads(dh_rep.read_text(encoding="utf-8"))
            self.assertEqual(rep["quant_config"]["fp16_output_nodes"], ["conv_bbox"])
            by_name = {ly["name"]: ly for ly in rep["layers"]}
            self.assertEqual(by_name["conv_bbox"]["op_type"], "Conv2D")
            self.assertEqual(by_name["conv_bbox"]["out_dtype"], "FP16")
            self.assertTrue(by_name["conv_bbox"]["scale_is_fp16"])
            self.assertIn("quant_granularity", by_name["conv_bbox"])
            self.assertEqual(by_name["conv_cls"]["op_type"], "Conv2D")
            self.assertEqual(by_name["conv_cls"]["out_dtype"], "INT8")
            self.assertFalse(by_name["conv_cls"]["scale_is_fp16"])

    def test_phase2a2_l1_cascaded_concat_tma_copy_l1_to_conv1x1_raw_and_war_sync(self) -> None:
        """Regression for YOLOv8n L1-cascaded Concat (TMA_COPY_L1 on TMA_ST) -> 1x1 Conv2D (MXU) RAW/WAR."""
        from sw.kernels.concat_int8 import ConcatInt8Kernel
        from sw.kernels.conv2d_int8 import Conv2dInt8Kernel
        from sw.kernels.resize_int8 import ResizeInt8Kernel

        concat_krn = ConcatInt8Kernel()
        conv_krn = Conv2dInt8Kernel()
        resize_krn = ResizeInt8Kernel()

        # Layout (all disjoint non-overlapping L1 slices, 16 rows x 32 B / 64 B):
        #   - in_up_src: BG0 0x0000 (4 lines = 2x2x32B) -> Resize 2x -> in_0 (BG0 0x0010, 16 lines = 4x4x32B)
        #   - in_1:      BG1 0x0800 (16 lines = 4x4x32B, preloaded)
        #   - concat out: BG2 0x1000 (32 lines = 16 rows x 64B = 64 ch) -> consumed directly by 1x1 Conv2D MXU
        #   - conv wgt:  BG1 0x0900 (64 lines = 64x32B), conv out: BG2 0x1100 (16 lines)
        spec_resize = TileSpec(
            op_kind="resize_int8",
            m_tile=16,
            n_tile=32,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 4, bank_group=0),
                "out": L1Slice(0x0010, 16, bank_group=0),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "out": 5},
            tensor_bindings=(
                TensorBinding("a", loc="DDR", already_loaded=False, bank_group=0),
                TensorBinding("out", loc="L1", keep_in_l1=True, bank_group=0),
            ),
            extra={
                "a_in_l1": False,
                "out_to_ddr": False,
                "m_valid": 16,
                "n_valid": 32,
                "resize_cfg": {
                    "in_h": 2,
                    "in_w": 2,
                    "out_h": 4,
                    "out_w": 4,
                    "channels": 32,
                    "mode": 0,
                    "coord_mode": 0,
                    "align_corners": 0,
                },
            },
        )
        spec_concat_0 = TileSpec(
            op_kind="concat_int8",
            m_tile=16,
            n_tile=64,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "in_0": L1Slice(0x0010, 16, bank_group=0),
                "in_1": L1Slice(0x0800, 16, bank_group=1),
                "out": L1Slice(0x1000, 32, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"out": 5},
            tensor_bindings=(
                TensorBinding("in_0", loc="L1", already_loaded=True, bank_group=0),
                TensorBinding("in_1", loc="L1", already_loaded=True, bank_group=1),
                TensorBinding("out", loc="L1", keep_in_l1=True, bank_group=2),
            ),
            extra={
                "inputs_in_l1": True,
                "out_to_ddr": False,
                "m_valid": 16,
                "n_valid": 64,
                "concat_cfg": {
                    "axis": 3,
                    "channels": (32, 32),
                    "rows": 16,
                    "mode": "l1_copy_2d",
                },
            },
        )
        spec_conv1x1 = TileSpec(
            op_kind="conv2d_int8",
            m_tile=16,
            n_tile=32,
            k_tile=64,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x1000, 32, bank_group=2),
                "b": L1Slice(0x0900, 64, bank_group=1),
                "out": L1Slice(0x1100, 16, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"a": 4, "b": 2, "out": 5},
            tensor_bindings=(
                TensorBinding("a", loc="L1", already_loaded=True, bank_group=2),
                TensorBinding("b", loc="DDR", already_loaded=False, bank_group=1),
                TensorBinding("out", loc="DDR", keep_in_l1=False, bank_group=2),
            ),
            extra={
                "a_in_l1": True,
                "b_in_l1": False,
                "out_to_ddr": True,
                "m_valid": 16,
                "n_valid": 32,
                "conv_cfg": {
                    "in_h": 4,
                    "in_w": 4,
                    "in_c": 64,
                    "out_h": 4,
                    "out_w": 4,
                    "out_c": 32,
                    "kh": 1,
                    "kw": 1,
                    "sh": 1,
                    "sw": 1,
                    "dh": 1,
                    "dw": 1,
                    "pt": 0,
                    "pb": 0,
                    "pl": 0,
                    "pr": 0,
                    "oh_start": 0,
                    "ow_start": 0,
                    "out_pix_cnt": 16,
                    "ic_tile_bytes": 64,
                },
            },
        )
        # Second Concat tile reusing L1 out 0x1000 -> requires MXU -> TMA_ST WAR barrier!
        spec_concat_1 = TileSpec(
            op_kind="concat_int8",
            m_tile=16,
            n_tile=64,
            k_tile=1,
            k_chunks=1,
            act_dtype="INT8",
            wgt_dtype="INT8",
            out_dtype="INT8",
            l1_bufs={
                "in_0": L1Slice(0x0010, 16, bank_group=0),
                "in_1": L1Slice(0x0800, 16, bank_group=1),
                "out": L1Slice(0x1000, 32, bank_group=2),
            },
            acc_bank_id=0,
            ext_base_ids={"out": 5},
            tensor_bindings=(
                TensorBinding("in_0", loc="L1", already_loaded=True, bank_group=0),
                TensorBinding("in_1", loc="L1", already_loaded=True, bank_group=1),
                TensorBinding("out", loc="L1", keep_in_l1=True, bank_group=2),
            ),
            extra={
                "inputs_in_l1": True,
                "out_to_ddr": False,
                "m_valid": 16,
                "n_valid": 64,
                "concat_cfg": {
                    "axis": 3,
                    "channels": (32, 32),
                    "rows": 16,
                    "mode": "l1_copy_2d",
                },
            },
        )

        # 1) Explicit SyncAnchor path: Resize(TMA_LD) -> Concat(TMA_ST) -> 1x1 Conv2D(MXU) -> Concat(TMA_ST)
        seg_resize = resize_krn.emit_segment(spec_resize)
        seg_cat0 = concat_krn.emit_segment(spec_concat_0)
        seg_conv = conv_krn.emit_segment(spec_conv1x1)
        seg_cat1 = concat_krn.emit_segment(spec_concat_1)

        spliced = schedule_tiles(
            [seg_resize, seg_cat0, seg_conv, seg_cat1],
            [spec_resize, spec_concat_0, spec_conv1x1, spec_concat_1],
            append_halt=True,
        )
        rep = verify_static_gates(spliced, self.isa)
        self.assertTrue(rep.passed)
        self.assertTrue(all(v == 0 for v in rep.final_events.values()))

        # Verify all 3 cross-pipe barriers exist:
        # (a) TMA_LD -> TMA_ST RAW (Resize out -> Concat in_0)
        # (b) TMA_ST -> MXU RAW (Concat out -> 1x1 Conv2D a)
        # (c) MXU -> TMA_ST WAR (1x1 Conv2D a -> next Concat out reuse)
        def _has_pipe_edge(ops_seq: List[KernelOp], sp: int, dp: int) -> bool:
            set_masks: Dict[int, int] = {}
            for op in ops_seq:
                if op.mnemonic == "SET_EVENT" and op.flags.get("src_pipe_id") == sp:
                    set_masks[op.dst] = set_masks.get(op.dst, 0) + 1
                elif op.mnemonic == "WAIT_EVENT" and op.flags.get("dst_pipe_id") == dp:
                    if set_masks.get(op.dst, 0) > 0:
                        return True
            return False

        self.assertTrue(_has_pipe_edge(spliced, PipeId.TMA_LD, PipeId.TMA_ST))
        self.assertTrue(_has_pipe_edge(spliced, PipeId.TMA_ST, PipeId.MXU))
        self.assertTrue(_has_pipe_edge(spliced, PipeId.MXU, PipeId.TMA_ST))

        # 2) Legacy anchorless emit() fallback path for Concat(TMA_COPY_L1) -> 1x1 Conv2D(MXU) -> Concat(TMA_COPY_L1)
        spliced_fallback = schedule_tiles(
            [list(seg_resize.ops), list(seg_cat0.ops), list(seg_conv.ops), list(seg_cat1.ops)],
            [spec_resize, spec_concat_0, spec_conv1x1, spec_concat_1],
            append_halt=True,
        )
        rep_fb = verify_static_gates(spliced_fallback, self.isa)
        self.assertTrue(rep_fb.passed)
        self.assertTrue(all(v == 0 for v in rep_fb.final_events.values()))
        self.assertTrue(_has_pipe_edge(spliced_fallback, PipeId.TMA_ST, PipeId.MXU))
        self.assertTrue(_has_pipe_edge(spliced_fallback, PipeId.MXU, PipeId.TMA_ST))

    def test_phase2a2_static_gate_large_program_over_200k_ops_and_runaway_loop_rejection(self) -> None:
        """Regression for YOLOv8n-640 (>200K valid ops) vs. runaway nested loop E_CG_LOOP_ERR."""
        # 1) Legitimate >200,000-op program (210,000 NOPs + small 4x hardware loop + HALT) MUST pass
        nop = KernelOp("NOP")
        long_ops: List[KernelOp] = [nop] * 210_000 + [
            loop_begin(0, 4, end_pc_off=2),
            nop,
            loop_end(0, 0),
            halt_op(),
        ]
        rep_long = verify_static_gates(long_ops, self.isa)
        self.assertTrue(rep_long.passed)
        self.assertEqual(rep_long.total_insns, len(long_ops))
        self.assertEqual(rep_long.max_loop_depth, 1)

        # 2) Short program with genuine runaway nested loop (1000 x 1000 = 1,000,000 > 200,000)
        #    MUST still be caught cleanly as E_CG_LOOP_ERR
        runaway_ops: List[KernelOp] = [
            loop_begin(0, 1000, end_pc_off=4),
            loop_begin(1, 1000, end_pc_off=2),
            nop,
            loop_end(1, 0),
            loop_end(0, 0),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c_run:
            verify_static_gates(runaway_ops, self.isa)
        self.assertEqual(c_run.exception.code, "E_CG_LOOP_ERR")
        self.assertIn("max_dyn_steps", str(c_run.exception))


if __name__ == "__main__":
    unittest.main()
