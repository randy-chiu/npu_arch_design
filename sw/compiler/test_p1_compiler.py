"""Unit, Negative-Injection & End-to-End Test Suite for 3.2a/b/c P1 Compiler.

Design-Doc: sw/compiler/docs/3.2_compiler_overview_lld.md, sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §4.2.2, §6.2, §7.2.2
Contracts: arch/configs/npu_isa_v1.jsonc, sw/compiler/ir/npub_format.py
"""
from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from typing import List

from sw.compiler.backend.codegen import assemble_ops, compile_onnx_to_npub, disassemble_u64
from sw.compiler.backend.cost_model import estimate_t_mxu
from sw.compiler.backend.csr_optimizer import optimize_csrs
from sw.compiler.backend.l1_allocator import L1ArenaAllocator
from sw.compiler.backend.pipe_scheduler import verify_static_gates
from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
from sw.compiler.cli import main as cli_main
from sw.compiler.frontend import (
    CapabilityTable,
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    build_mlp_2layer_onnx,
    decode_onnx_bytes,
    encode_onnx_model,
    import_onnx,
    partition_graph_acyclic,
)
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.npub_format import unpack_npub
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.compiler.midend import (
    QuantConfig,
    derive_fixed_point_scale,
    eval_graph_fp64,
    eval_graph_int8,
    fuse_graph,
    quantize_graph,
)
from sw.kernels.base import (
    KernelOp,
    agu_init_l1,
    agu_step,
    cfg_seti,
    halt_op,
    loop_begin,
    loop_end,
    movi,
    mxu_gemm,
    pack_csr_mxu_shape,
    pack_csr_tma_shape,
    pack_csr_tma_stride,
    ppu_store,
    set_event,
    tma_load_2d_lit,
    tma_store_2d_lit,
    vec_add,
    vec_max,
    wait_event,
)


def _det_weights(n: int, seed: int = 7, scale: float = 0.08) -> List[float]:
    vals: List[float] = []
    x = seed
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFF_FFFF
        vals.append((((x % 2001) - 1000) / 1000.0) * scale)
    return vals


def _cosine_sim(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(na * nb, 1e-12)


class TestP1Compiler(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()

    # ── 3.2a Frontend & Midend Tests ──

    def test_ut_fe_01_real_onnx_protobuf_roundtrip(self) -> None:
        m, d_in, d_hid, d_out = 16, 64, 64, 64
        w1 = _det_weights(d_in * d_hid, seed=1)
        b1 = _det_weights(d_hid, seed=2)
        w2 = _det_weights(d_hid * d_out, seed=3)
        b2 = _det_weights(d_out, seed=4)
        blob = build_mlp_2layer_onnx(m, d_in, d_hid, d_out, w1, b1, w2, b2, residual=True, trans_b=True)
        model = decode_onnx_bytes(blob)
        self.assertEqual(model.ir_version, 8)
        self.assertEqual(model.opset_version, 13)
        self.assertEqual(len(model.graph.nodes), 4)
        self.assertEqual(len(model.graph.initializers), 4)
        blob2 = encode_onnx_model(model)
        self.assertEqual(blob, blob2)

    def test_ut_fe_02_union_find_acyclic_partitioning(self) -> None:
        # Graph: X -> Relu(NPU) -> CustomCpu(CPU) -> Relu(NPU) -> Y
        g = OnnxGraph(
            name="cpu_split",
            nodes=[
                OnnxNode("Relu", ["X"], ["h1"], name="r1"),
                OnnxNode("CustomTopP", ["h1"], ["h2"], name="cpu_op"),
                OnnxNode("Relu", ["h2"], ["Y"], name="r2"),
            ],
            inputs=[OnnxValueInfo("X", 1, [16, 32])],
            outputs=[OnnxValueInfo("Y", 1, [16, 32])],
        )
        gir, _ = import_onnx(encode_onnx_model(OnnxModel(graph=g)))
        part = partition_graph_acyclic(gir, CapabilityTable(self.isa))
        self.assertEqual([sg.target for sg in part.subgraphs], ["NPU", "CPU", "NPU"])

    def test_ut_mid_01_fusion_equivalence_pre_and_post_res_relu(self) -> None:
        m, d = 16, 32
        w1, b1 = _det_weights(d * d, 11), _det_weights(d, 12)
        w2, b2 = _det_weights(d * d, 13), _det_weights(d, 14)
        x_in = _det_weights(m * d, 15, scale=1.0)

        # Case 1: Linear1+Bias1+ReLU -> Linear2+Bias2+Res (2 fused Linear nodes)
        blob1 = build_mlp_2layer_onnx(m, d, d, d, w1, b1, w2, b2, residual=True, post_res_relu=False)
        g1, d1 = import_onnx(blob1)
        fg1, fd1 = fuse_graph(g1, d1)
        self.assertEqual([n.op_type for n in fg1.subgraphs[0].nodes], ["Linear", "Linear"])
        self.assertTrue(fg1.subgraphs[0].nodes[1].attrs["res_add_en"])
        y_raw = eval_graph_fp64(g1, d1, {"X": x_in})["Y"]
        y_fus = eval_graph_fp64(fg1, fd1, {"X": x_in})["Y"]
        self.assertLess(max(abs(a - b) for a, b in zip(y_raw, y_fus)), 1e-6)

        # Case 2: Post-Residual ReLU MUST stay unfused (Option A hardware order: Act -> ResAdd)
        blob2 = build_mlp_2layer_onnx(m, d, d, d, w1, b1, w2, b2, residual=True, post_res_relu=True)
        g2, d2 = import_onnx(blob2)
        fg2, fd2 = fuse_graph(g2, d2)
        self.assertEqual([n.op_type for n in fg2.subgraphs[0].nodes], ["Linear", "Linear", "Relu"])
        y_raw2 = eval_graph_fp64(g2, d2, {"X": x_in})["Y"]
        y_fus2 = eval_graph_fp64(fg2, fd2, {"X": x_in})["Y"]
        self.assertLess(max(abs(a - b) for a, b in zip(y_raw2, y_fus2)), 1e-6)

    def test_ut_mid_02_quant_accuracy_and_p1_6a_residual_zero_point(self) -> None:
        m, d_in, d_hid, d_out = 16, 32, 48, 32
        w1, b1 = _det_weights(d_in * d_hid, 21), _det_weights(d_hid, 22)
        w2, b2 = _det_weights(d_hid * d_out, 23), _det_weights(d_out, 24)
        x_in = [abs(v) + 0.1 for v in _det_weights(m * d_in, 25, scale=1.0)]  # skewed positive to test asym!
        blob = build_mlp_2layer_onnx(m, d_in, d_hid, d_out, w1, b1, w2, b2, residual=True)
        g, d = import_onnx(blob)
        fg, fd = fuse_graph(g, d)

        # P1-6a: Even with act_symmetric=False, residual equivalence class {X, Y} MUST force z_C == 0!
        qg, qd = quantize_graph(fg, fd, [{"X": x_in}], cfg=QuantConfig(weight_granularity="per_channel", act_symmetric=False))
        self.assertEqual(qg.tensors["X"].quant.zero_point, (0,))
        self.assertEqual(qg.tensors["Y"].quant.zero_point, (0,))
        self.assertEqual(qg.tensors["X"].quant.scale, qg.tensors["Y"].quant.scale)

        # Quantization cosine similarity > 0.995 vs FP64
        sx = qg.tensors["X"].quant.scale[0]
        sy = qg.tensors["Y"].quant.scale[0]
        x_q = [max(-128, min(127, int(round(v / sx)))) for v in x_in]
        y_fp64 = eval_graph_fp64(fg, fd, {"X": x_in})["Y"]
        y_i8 = eval_graph_int8(qg, qd, {"X": x_q})["Y"]
        y_deq = [v * sy for v in y_i8]
        self.assertGreater(_cosine_sim(y_fp64, y_deq), 0.995)

        # Fixed-point scale accuracy
        for mult in (0.00037, 0.01234, 1.5, 42.125):
            sc, sh = derive_fixed_point_scale(mult)
            approx = sc / (1 << sh)
            self.assertLess(abs(approx - mult) / mult, 2e-4)

    # ── 3.2b Scheduler, Cost Model, Fractal Packing & L1 Pinning Tests ──

    def test_ut_sch_01_cost_model_p1_2_anchors_fractal_and_l1_pinning(self) -> None:
        # Exact 3-stage mac_pe (D_pipe=3) anchors:
        # (16x64x16 acc0 -> 33/57, 64x64x64 acc0 -> 273/537, acc1 -> 570/594)
        self.assertEqual(estimate_t_mxu(1, 1, 8, phys_k0=8, acc_en=0), 33)
        self.assertEqual(estimate_t_mxu(1, 1, 8, phys_k0=2, acc_en=0), 57)
        self.assertEqual(estimate_t_mxu(4, 4, 8, phys_k0=8, acc_en=0), 273)
        self.assertEqual(estimate_t_mxu(4, 4, 8, phys_k0=2, acc_en=0), 537)
        self.assertEqual(estimate_t_mxu(4, 4, 8, phys_k0=8, acc_en=1), 570)
        self.assertEqual(estimate_t_mxu(4, 4, 8, phys_k0=2, acc_en=1), 594)

        # Fractal pack + unpack roundtrip on unaligned K=13, N=25 (clamped K_t=16, N_t=32)
        k_tot, n_tot = 13, 25
        w_orig = [((k * 31 + n * 17) % 251) - 125 for k in range(k_tot) for n in range(n_tot)]
        packed = pack_fractal_weight_int8(w_orig, k_tot, n_tot, k_tile=16, n_tile=32, k_chunks=1, n_chunks=1)
        self.assertEqual(len(packed), 16 * 32)
        # Verify element (k=12, n=24) -> k_sub=1, k0=4, n_sub=1, n0=8
        off = ((1 * 2 + 1) * 128) + 4 * 16 + 8
        val_i8 = packed[off] - 256 if packed[off] >= 128 else packed[off]
        self.assertEqual(val_i8, w_orig[12 * n_tot + 24])

        # P1-6b L1ArenaAllocator pin_slice protection across layers
        alloc = L1ArenaAllocator(l1_kb=256)
        h_slice = alloc.alloc_slice(64, preferred_bg=2, is_ping_pong=False)
        alloc.pin_slice("H", h_slice)
        alloc.reset_unpinned()
        new_in_bg2 = alloc.alloc_slice(64, preferred_bg=2, is_ping_pong=False)
        self.assertGreaterEqual(new_in_bg2.base_line, h_slice.base_line + h_slice.line_count)

    def test_ut_sch_02_deterministic_build_sha256(self) -> None:
        m, d = 16, 64
        blob = build_mlp_2layer_onnx(
            m, d, d, d, _det_weights(d * d, 1), _det_weights(d, 2), _det_weights(d * d, 3), _det_weights(d, 4)
        )
        calib = [{"X": _det_weights(m * d, 5, scale=1.0)}]
        npub1, _ = compile_onnx_to_npub(blob, calib)
        npub2, _ = compile_onnx_to_npub(blob, calib)
        self.assertEqual(hashlib.sha256(npub1).hexdigest(), hashlib.sha256(npub2).hexdigest())

    # ── 3.2c Codegen, Disasm Roundtrip, CSR Opt & Negative Gates ──

    def test_ut_cg_01_all_19_p1_insns_roundtrip(self) -> None:
        sample_ops = [
            KernelOp("NOP"),
            set_event(PipeId.TMA_LD, 0x0003),
            wait_event(PipeId.MXU, 0x0003, consume=1),
            loop_begin(0, 4, end_pc_off=3),
            loop_end(0, agu_update_mask=0x3F),
            agu_init_l1(0, 0x0000, pp_xor=0x0040, pp_lvl_mask=0x1),
            agu_step(0, 0, 128),
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 8, DType.INT8)),
            movi(0xF004, 0x1234_5678),
            tma_load_2d_lit(4, 0x0000, 0x0001_0040, zero_pad_en=1),
            tma_store_2d_lit(5, 0x0002_0080, 0x1000, clip_en=0),
            KernelOp("TMA_COPY_L1", flags={"mode_2d": 0}, dst=0x0200, src0=0x0100, src1=16),
            mxu_gemm(0xC000, 0x0000, 0x0800, DType.INT8, acc_en=0, wgt_same_as_act=1),
            ppu_store(0x1000, 0xC000, 0x1800, DType.INT8, bias_en=1, acc_is_fp32=0),
            vec_add(0x1000, 0x0000, 0x1800, DType.INT8, src1_scalar=0, sat_en=1),
            KernelOp("VEC_SUB", flags={"dtype": 0, "src1_scalar": 0, "sat_en": 1}, dst=0x1000, src0=0x0000, src1=0x1800),
            KernelOp("VEC_MUL", flags={"dtype": 0, "src1_scalar": 0, "sat_en": 1}, dst=0x1000, src0=0x0000, src1=0x1800),
            vec_max(0x1000, 0x0000, 0xF000, DType.INT8, src1_scalar=1),
            halt_op(notify_host=1, completion_code=0),
        ]
        self.assertEqual(len({o.mnemonic for o in sample_ops}), 19)
        prog = assemble_ops(sample_ops, self.isa)
        for orig, mi in zip(sample_ops, prog.insns):
            word = mi.encode_u64()
            dec = disassemble_u64(word, self.isa)
            self.assertEqual(dec.mnemonic, orig.mnemonic)
            self.assertEqual(dec.flags, orig.flags)
            self.assertEqual(dec.dst, orig.dst)
            self.assertEqual(dec.src0, orig.src0)
            self.assertEqual(dec.src1, orig.src1)
            self.assertEqual(dec.imm48, orig.imm48)

    def test_ut_cg_02_csr_optimizer_licm_and_kill_set(self) -> None:
        # Loop body has one invariant CSR_MXU_SHAPE (hoisted) and one varying CSR_TMA_LD_SHAPE (preserved)
        inv = cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 4, DType.INT8))
        sh_a = cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0))
        sh_b = cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(4, 128, 0))
        ops = [
            sh_a,  # same as first write inside loop, MUST NOT be eliminated inside loop due to kill-set!
            loop_begin(0, 3, end_pc_off=4),
            inv,
            sh_a,
            sh_b,
            loop_end(0, 0),
            halt_op(),
        ]
        opt = optimize_csrs(ops, self.isa)
        lb_idx = next(i for i, o in enumerate(opt) if o.mnemonic == "LOOP_BEGIN")
        le_idx = next(i for i, o in enumerate(opt) if o.mnemonic == "LOOP_END")
        # Invariant CSR_MXU_SHAPE hoisted before LOOP_BEGIN
        self.assertTrue(any(o.csr_id == CsrId.CSR_MXU_SHAPE for o in opt[:lb_idx]))
        self.assertFalse(any(o.csr_id == CsrId.CSR_MXU_SHAPE for o in opt[lb_idx + 1 : le_idx]))
        # Varying CSR_TMA_LD_SHAPE kept intact (2 writes inside loop) and end_pc_off updated
        self.assertEqual(sum(1 for o in opt[lb_idx + 1 : le_idx] if o.csr_id == CsrId.CSR_TMA_LD_SHAPE), 2)
        self.assertEqual(opt[lb_idx].src0, le_idx - lb_idx)

    def test_ut_cmp_neg_01_deadlock_and_wait_before_set(self) -> None:
        # Cross-pipe deadlock: TMA_LD waits EVT1 then sets EVT0; MXU waits EVT0 then sets EVT1
        deadlock_ops = [
            wait_event(PipeId.TMA_LD, 1 << 1, consume=1),
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.MXU, 1 << 0, consume=1),
            set_event(PipeId.MXU, 1 << 1),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as ctx:
            verify_static_gates(deadlock_ops, self.isa)
        self.assertEqual(ctx.exception.code, "E_CG_EVT_DEADLOCK")

    def test_ut_cmp_neg_02_event_overflow_and_unbalanced(self) -> None:
        ovf_ops = [set_event(PipeId.TMA_LD, 1 << 0) for _ in range(16)] + [halt_op()]
        with self.assertRaises(CompilerError) as ctx:
            verify_static_gates(ovf_ops, self.isa)
        self.assertEqual(ctx.exception.code, "E_CG_EVT_OVF")

        unbal_ops = [set_event(PipeId.TMA_LD, 1 << 2), halt_op()]
        with self.assertRaises(CompilerError) as ctx2:
            verify_static_gates(unbal_ops, self.isa)
        self.assertEqual(ctx2.exception.code, "E_CG_EVT_UNBALANCED")

    def test_ut_cmp_neg_03_l1_and_acc_oob(self) -> None:
        oob_l1 = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            tma_load_2d_lit(4, 0x1FF8, 0),  # 0x1FF8 + 16 > 0x2000 (256 KB)
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as ctx:
            verify_static_gates(oob_l1, self.isa)
        self.assertEqual(ctx.exception.code, "E_CG_L1_OOB")

        oob_acc = [
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 1, DType.INT8)),
            mxu_gemm(0xC200, 0x0000, 0x0800),  # Past ACC_BANK0_END
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as ctx2:
            verify_static_gates(oob_acc, self.isa)
        self.assertEqual(ctx2.exception.code, "E_CG_ACC_OOB")

    def test_ut_cmp_neg_04_host_csr_ro_sreg_rsvd_loop_p2(self) -> None:
        with self.assertRaises(CompilerError) as c1:
            verify_static_gates([cfg_seti(CsrId.CSR_EXT_BASE_0, 0x1000), halt_op()], self.isa)
        self.assertEqual(c1.exception.code, "E_CG_HOST_CSR_WRITE")

        with self.assertRaises(CompilerError) as c2:
            verify_static_gates([movi(0xF000, 42), halt_op()], self.isa)  # S0 is RO
        self.assertEqual(c2.exception.code, "E_CG_SREG_RO")

        with self.assertRaises(CompilerError) as c3:
            verify_static_gates([KernelOp("NOP", dst=1), halt_op()], self.isa)
        self.assertEqual(c3.exception.code, "E_CG_RSVD_NONZERO")

        with self.assertRaises(CompilerError) as c4:
            verify_static_gates([KernelOp("TMA_LOAD_IM2COL"), halt_op()], self.isa)
        self.assertEqual(c4.exception.code, "E_CG_OPCODE_DISALLOWED")

        # 5-level nested loop (re-entering lvl=0 or exceeding depth 4)
        bad_loop = [
            loop_begin(0, 1, 9),
            loop_begin(1, 1, 7),
            loop_begin(2, 1, 5),
            loop_begin(3, 1, 3),
            loop_begin(0, 1, 1),
            loop_end(0, 0),
            loop_end(3, 0),
            loop_end(2, 0),
            loop_end(1, 0),
            loop_end(0, 0),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as c5:
            verify_static_gates(bad_loop, self.isa)
        self.assertEqual(c5.exception.code, "E_CG_LOOP_ERR")

    def test_ut_cmp_neg_05_corrupt_onnx_and_dynamic_shape(self) -> None:
        with self.assertRaises(CompilerError) as c1:
            decode_onnx_bytes(b"\xff\xff\xff")
        self.assertEqual(c1.exception.code, "E_FE_PROTO_CORRUPT")

        dyn_g = OnnxGraph(
            name="dyn",
            nodes=[OnnxNode("Relu", ["X"], ["Y"])],
            inputs=[OnnxValueInfo("X", 1, [-1, 32])],
            outputs=[OnnxValueInfo("Y", 1, [-1, 32])],
        )
        with self.assertRaises(CompilerError) as c2:
            import_onnx(encode_onnx_model(OnnxModel(graph=dyn_g)))
        self.assertEqual(c2.exception.code, "E_FE_DYNAMIC_SHAPE")

    def test_ut_cmp_neg_06_p0_3_cross_tile_war_race_detected(self) -> None:
        # Tile 0 MXU reads L1 0x0000; Tile 1 TMA_LD immediately overwrites 0x0000 with NO WAR event!
        racy_ops = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(1, 1, 4, DType.INT8)),
            tma_load_2d_lit(4, 0x0000, 0),
            tma_load_2d_lit(0, 0x0800, 0),
            set_event(PipeId.TMA_LD, 1 << 0),
            wait_event(PipeId.MXU, 1 << 0, consume=1),
            mxu_gemm(0xC000, 0x0000, 0x0800),
            # Missing WAR SET(MXU -> TMA_LD) before next TMA_LOAD_2D to 0x0000!
            tma_load_2d_lit(4, 0x0000, 512),
            halt_op(),
        ]
        with self.assertRaises(CompilerError) as ctx:
            verify_static_gates(racy_ops, self.isa)
        self.assertEqual(ctx.exception.code, "E_CG_DATA_RACE")

    # ── End-to-End Real `.onnx` -> `.npub` Compilation Matrix (UT-CMP-E2E-01) ──

    def test_ut_cmp_e2e_01_real_onnx_mlp_aligned_tail_multitile_and_postres(self) -> None:
        configs = [
            # (M, D_in, D_hid, D_out, residual, post_res_relu, gran, label)
            (16, 64, 64, 64, True, False, "per_channel", "16x64x64_aligned"),
            (13, 48, 48, 48, True, False, "per_channel", "13x48x48_tail"),
            (13, 37, 53, 37, True, True, "per_tensor", "13x37x53_unaligned_postres_relu"),
            (32, 128, 128, 128, True, False, "per_channel", "32x128x128_multitile_kloop"),
            (64, 192, 192, 192, True, False, "per_channel", "64x192x192_multitile_acc_pp_ddr_arena"),
            (96, 128, 160, 128, True, True, "per_tensor", "96x128x160_multitile_postres_relu"),
        ]
        for m, di, dh, do, res, prr, gran, label in configs:
            with self.subTest(case=label):
                w1 = _det_weights(di * dh, 101)
                b1 = _det_weights(dh, 102)
                w2 = _det_weights(dh * do, 103)
                b2 = _det_weights(do, 104)
                onnx_blob = build_mlp_2layer_onnx(
                    m, di, dh, do, w1, b1, w2, b2, residual=res, post_res_relu=prr, model_name=label
                )
                calib = [{"X": _det_weights(m * di, 105, scale=1.0)}]
                npub_blob, art = compile_onnx_to_npub(
                    onnx_blob, calib, sku_name="GEN1_4T", quant_cfg=QuantConfig(weight_granularity=gran)
                )
                hdr, cmd, wgt, const = unpack_npub(npub_blob)
                self.assertEqual(hdr.isa_major, 1)
                self.assertEqual(hdr.isa_minor, 0)
                self.assertEqual(hdr.req_cap_mask, 0x1)
                self.assertEqual(hdr.cmd_offset % 64, 0)
                self.assertEqual(hdr.wgt_offset % 64, 0)
                self.assertEqual(len(cmd) % 8, 0)
                self.assertGreater(len(wgt), 0)
                self.assertTrue(art.gate_report.passed)
                self.assertEqual(hdr.ext_io_min_bytes, art.gate_report.ext_io_min_bytes)
                self.assertGreater(hdr.ext_io_min_bytes[0], 0)
                self.assertGreater(hdr.ext_io_min_bytes[1], 0)
                self.assertEqual(hdr.ext_io_min_bytes[2], 0)
                # Disassemble every emitted 64-bit word cleanly
                for off in range(0, len(cmd), 8):
                    word = int.from_bytes(cmd[off : off + 8], "little")
                    disassemble_u64(word, self.isa)

    def test_cli_compile_and_disasm_real_onnx_file(self) -> None:
        m, d = 16, 64
        onnx_blob = build_mlp_2layer_onnx(
            m, d, d, d, _det_weights(d * d, 1), _det_weights(d, 2), _det_weights(d * d, 3), _det_weights(d, 4)
        )
        with tempfile.TemporaryDirectory() as td:
            onnx_p = Path(td) / "mlp.onnx"
            npub_p = Path(td) / "mlp.npub"
            onnx_p.write_bytes(onnx_blob)
            rc1 = cli_main(["compile", str(onnx_p), "--sku", "GEN1_4T", "-o", str(npub_p)])
            self.assertEqual(rc1, 0)
            self.assertTrue(npub_p.exists())
            rc2 = cli_main(["disasm", str(npub_p)])
            self.assertEqual(rc2, 0)
            rc3 = cli_main(["inspect", str(npub_p)])
            self.assertEqual(rc3, 0)


if __name__ == "__main__":
    unittest.main()
