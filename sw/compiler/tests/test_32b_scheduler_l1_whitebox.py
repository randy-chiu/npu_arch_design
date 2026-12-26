"""White-box unit tests for 3.2b Scheduler & L1 Planning (cost_model, tiler, weight_packer, l1_allocator, loop_agu_lower).

Design-Doc: sw/compiler/docs/3.2b_scheduler_l1_lld.md
Sections: §3.2.4, §3.2.5, §3.3, §4.2.3, §4.3, §5.2.3, §5.3, §6.2, §6.2.5, §6.3, §7.2.3, §8.2.2, 附录 B, 附录 C
Contracts: sw/compiler/ir/op_contract.py, sw/compiler/ir/schedule_ir.py, sw/common/shape_key.py, sw/kernels/registry.py, sw/kernels/tactic_cost_cache.py
"""
from __future__ import annotations

import struct
import unittest
from typing import List

from sw.compiler.backend.cost_model import (
    K0,
    L1_LINE_BYTES,
    M0,
    N0,
    estimate_gemm_tile_cost,
    estimate_t_mxu,
    next_pow2,
    pp_span,
)
from sw.compiler.backend.l1_allocator import L1ArenaAllocator, allocate_ddr_arena
from sw.compiler.backend.loop_agu_lower import lower_to_schedule_ir
from sw.compiler.backend.pipe_scheduler import verify_static_gates
from sw.compiler.backend.tiler import TilePlan, plan_tiling
from sw.compiler.backend.weight_packer import pack_fractal_weight_int8, pack_weights_for_subgraph
from sw.compiler.frontend import (
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    TensorDataStore,
    build_mlp_2layer_onnx,
    encode_onnx_model,
    import_onnx,
)
from sw.compiler.frontend.onnx_proto import ONNX_DTYPE_FLOAT
from sw.compiler.ir.graph_ir import OpNode, QuantParam, Subgraph, TensorDesc
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.schedule_ir import L1Slice, is_valid_pp_xor
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.compiler.midend import QuantConfig, fuse_graph, quantize_graph
from sw.kernels.base import (
    agu_alias,
    agu_init_l1,
    agu_step,
    cfg_seti,
    halt_op,
    loop_begin,
    loop_end,
    pack_csr_tma_shape,
    pack_csr_tma_stride,
    tma_load_2d_lit,
)


def _det_vals(n: int, seed: int = 19, scale: float = 0.1) -> List[float]:
    out: List[float] = []
    x = seed
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFF_FFFF
        out.append((((x % 2001) - 1000) / 1000.0) * scale)
    return out


class Test32bCostModelWhitebox(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()
        self.sku_4t = self.isa.get_sku("GEN1_4T")
        self.sku_k2 = self.isa.get_sku("KV260_ITER1_K2")
        self.sku_k4 = self.isa.get_sku("KV260_ITER3A_K4")

    def test_roofline_compute_bound_vs_memory_bound_discrimination(self) -> None:
        # 1) Memory-Bound regime on GEN1_4T (low arithmetic intensity: 16x16x64, small M_t*N_t)
        #    TMA_LD loads A(1024B) + B(1024B) = 2048B -> 2048/32 + 16 = 80 cyc
        #    MXU (1,1,8, phys_k0=8, acc=0, D_pipe=3) = 33 cyc -> t_tma_ld (80) > t_mxu_first (33): MEMORY BOUND!
        c_mem = estimate_gemm_tile_cost(16, 16, 256, 16, 16, 64, self.sku_4t)
        self.assertEqual(c_mem.t_tma_ld, 80)
        self.assertEqual(c_mem.t_mxu_first, 33)
        self.assertGreater(c_mem.t_tma_ld, c_mem.t_mxu_first)
        self.assertGreater(c_mem.t_tma_ld, c_mem.t_mxu_acc)
        self.assertGreater(c_mem.est_mfu, 0.0)
        self.assertLess(c_mem.est_mfu, 0.5)

        # 2) Compute-Bound regime on KV260_ITER1_K2 (high arithmetic intensity: 64x64x128, phys_k0=2)
        #    A=8192B, B=16*4*128=8192B -> TMA_LD (16B/cyc) = 1024 + 16 = 1040 cyc
        #    MXU (4,4,16, phys_k0=2, acc=0, D_pipe=3): t_comp=64, 4 + 64 + 15*64 + 21 = 1049 cyc > 1040 -> COMPUTE BOUND!
        c_comp_k2 = estimate_gemm_tile_cost(64, 64, 256, 64, 64, 128, self.sku_k2)
        self.assertGreater(c_comp_k2.t_mxu_first, c_comp_k2.t_tma_ld)
        self.assertGreater(c_comp_k2.t_mxu_acc, c_comp_k2.t_tma_ld)

        # 3) Compute/ACC-Bound regime on GEN1_4T with acc_en=1 (64x64x64: A=4096B, B=4096B -> TMA_LD=272 cyc)
        #    t_mxu_first=273, t_mxu_acc=570 >> 272 (strongly compute/ACC-bound with 35-cyc acc_en=1 floor!)
        c_4t = estimate_gemm_tile_cost(64, 64, 256, 64, 64, 64, self.sku_4t)
        self.assertEqual(c_4t.t_tma_ld, 272)
        self.assertEqual(c_4t.t_mxu_first, 273)
        self.assertEqual(c_4t.t_mxu_acc, 570)
        self.assertGreater(c_4t.t_mxu_acc, c_4t.t_tma_ld)

    def test_phys_k0_folding_anchors_and_double_buffer_overlap(self) -> None:
        # Cross-SKU folding anchors with 3-stage mac_pe (D_pipe=3): phys_k0 = 8, 4, 2 on (4, 4, 8)
        self.assertEqual(estimate_t_mxu(1, 1, 1, phys_k0=8, acc_en=0), 26)   # k_t=1 extreme anchor
        self.assertEqual(estimate_t_mxu(4, 4, 8, phys_k0=8, acc_en=0), 273)  # t_comp=8 < 16
        self.assertEqual(estimate_t_mxu(4, 4, 8, phys_k0=4, acc_en=0), 281)  # t_comp=16 == 16
        self.assertEqual(estimate_t_mxu(4, 4, 8, phys_k0=2, acc_en=0), 537)  # t_comp=32 > 16
        self.assertEqual(estimate_t_mxu(4, 4, 8, phys_k0=4, acc_en=1), 578)  # t_comp=16 < 35
        self.assertEqual(estimate_t_mxu(4, 4, 8, phys_k0=2, acc_en=1), 594)  # t_comp=32 < 35

        # k_chunks == 1 vs k_chunks == 4: verify pp_span L1 doubling & exact overlap formula
        c1 = estimate_gemm_tile_cost(32, 32, 64, 32, 32, 64, self.sku_4t, bias_en=True, res_add_en=True, per_channel=True)
        c4 = estimate_gemm_tile_cost(32, 32, 256, 32, 32, 64, self.sku_4t, bias_en=True, res_add_en=True, per_channel=True)
        self.assertEqual(c1.total_cycles, c1.t_tma_ld + c1.t_mxu_first + c1.t_ppu + c1.t_tma_st)
        expected_c4 = (
            c4.t_tma_ld
            + max(c4.t_tma_ld, c4.t_mxu_first)
            + 2 * max(c4.t_tma_ld, c4.t_mxu_acc)
            + c4.t_mxu_acc
            + c4.t_ppu
            + c4.t_tma_st
        )
        self.assertEqual(c4.total_cycles, expected_c4)
        # Double-buffering increases l1_peak_lines by pp_span(a)+pp_span(b) - (a+b)
        a_lines = 32 * (64 // L1_LINE_BYTES)  # 64
        b_lines = 8 * 2 * 4  # 64
        self.assertEqual(c4.l1_peak_lines - c1.l1_peak_lines, (pp_span(a_lines) - a_lines) + (pp_span(b_lines) - b_lines))
        self.assertEqual(next_pow2(0), 1)
        self.assertEqual(next_pow2(1), 1)
        self.assertEqual(next_pow2(17), 32)

        # Target-state T_PPU,tgt (per_channel=True adds +2*n_t preload cycles): Linear(64,192,192)
        c_tgt_4t = estimate_gemm_tile_cost(
            64, 192, 192, 64, 48, 192, self.sku_4t, bias_en=True, per_channel=True, loop_order="MN", inter_tile_pp=True
        )
        c_tgt_k2 = estimate_gemm_tile_cost(
            64, 192, 192, 64, 32, 192, self.sku_k2, bias_en=True, per_channel=True, loop_order="MN", inter_tile_pp=True
        )
        self.assertEqual((c_tgt_4t.t_ppu, c_tgt_4t.total_cycles), (207, 2540))
        self.assertEqual((c_tgt_k2.t_ppu, c_tgt_k2.total_cycles), (139, 6401))

    def test_estimate_ii_aux_reexport_and_max_t_ppu_t_aux_step(self) -> None:
        from sw.compiler.backend.cost_model import (
            TILE_CTRL_OVERHEAD_CYC,
            estimate_ii_aux,
            estimate_t_aux_fix,
        )

        # Verify re-exports match hw_cost_primitives and avoid merging ceil_div across bursts
        # axi_bytes_per_cyc=32, nt=1: bias(64B->18), scale(32B->17), zp(32B->17) => 52 cyc
        self.assertEqual(estimate_t_aux_fix(1, 32, bias_en=True, per_channel=True), 52)
        self.assertEqual(
            estimate_ii_aux(1, 1, 1, 32, bias_en=True, per_channel=True, res_add_en=False, loop_order="MN"),
            52,
        )
        self.assertEqual(
            estimate_ii_aux(1, 1, 1, 32, bias_en=True, per_channel=True, res_add_en=False, loop_order="NM"),
            0,
        )

        # Small tile (16x16x16, k_chunks=2, bias+per_channel+res_add) where t_aux_step > t_ppu with aux_pp=True:
        # t_ppu = 2*1 + 2*1 + 16*1*1 + 3 = 23; t_aux_step = 52 + (256/32 + 16) = 76 > 23
        c_aux = estimate_gemm_tile_cost(
            16, 32, 32, 16, 16, 16, self.sku_4t,
            bias_en=True, res_add_en=True, per_channel=True, loop_order="MN", inter_tile_pp=True,
        )
        t_aux_step = estimate_ii_aux(1, 1, 2, 32, bias_en=True, per_channel=True, res_add_en=True, loop_order="MN")
        self.assertEqual((c_aux.t_ppu, t_aux_step), (23, 76))
        t_kloop = c_aux.t_tma_ld + max(c_aux.t_tma_ld, c_aux.t_mxu_first) + c_aux.t_mxu_acc
        ii_ppu_st = max(c_aux.t_ppu, c_aux.t_tma_st)
        ii_aux = max(c_aux.t_ppu, t_aux_step)
        expected_cyc = 2 * (max(t_kloop, ii_ppu_st, ii_aux) + TILE_CTRL_OVERHEAD_CYC) + c_aux.t_ppu + c_aux.t_tma_st
        self.assertEqual(c_aux.total_cycles, expected_cyc)

    def test_intra_op_l1_a_stationary_reuse_cost_model_k1_nchunks(self) -> None:
        # (M, K, N) = (16, 64, 64) split along N into 4 macro-tiles (M_t, K_t, N_t) = (16, 64, 16)
        # Note estimate_gemm_tile_cost signature: (m_total, n_total, k_total, m_t, n_t, k_t, sku, ...)
        c_n4 = estimate_gemm_tile_cost(16, 64, 64, 16, 16, 64, self.sku_4t, bias_en=True)
        self.assertEqual(c_n4.t_tma_ld, 80)          # (1024 + 1024)/32 + 16 = 80
        self.assertEqual(c_n4.t_tma_ld_b_only, 48)   # 1024/32 + 16 = 48 (A stays in L1 BG0!)
        self.assertEqual(c_n4.t_mxu_first, 33)
        self.assertEqual(c_n4.t_ppu, 21)
        self.assertEqual(c_n4.t_tma_st, 24)
        # n_idx=0: 80+33+21+24 = 158; n_idx=1..3: 48+33+21+24 = 126 -> 158 + 3*126 = 536 (saves 96 cyc)
        self.assertEqual(c_n4.total_cycles, 536)

        # Split along N into 2 macro-tiles (16, 64, 32) -> n_idx=0: 232, n_idx=1: 200 -> 432 cyc
        c_n2 = estimate_gemm_tile_cost(16, 64, 64, 16, 32, 64, self.sku_4t, bias_en=True)
        self.assertEqual((c_n2.t_tma_ld, c_n2.t_tma_ld_b_only, c_n2.total_cycles), (112, 80, 432))

        # Single macro-tile (16, 64, 64) -> n_chunks=1 -> 176+81+75+48 = 380 cyc (still globally optimal)
        c_n1 = estimate_gemm_tile_cost(16, 64, 64, 16, 64, 64, self.sku_4t, bias_en=True)
        self.assertEqual((c_n1.t_tma_ld, c_n1.t_tma_ld_b_only, c_n1.total_cycles), (176, 144, 380))

        # KV260_ITER1_K2 (16 B/cyc AXI, phys_k0=2) on (16, 64, 16) x 4: 254 + 3*190 = 824 cyc
        c_k2_n4 = estimate_gemm_tile_cost(16, 64, 64, 16, 16, 64, self.sku_k2, bias_en=True)
        self.assertEqual((c_k2_n4.t_tma_ld, c_k2_n4.t_tma_ld_b_only, c_k2_n4.total_cycles), (144, 80, 824))


class Test32bTilerAndDdrSpillWhitebox(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()
        self.sku_4t = self.isa.get_sku("GEN1_4T")

    def test_large_tensor_multitile_and_ddr_arena_spill(self) -> None:
        # 2-Layer MLP with large dims: M=96, D_in=192, D_hid=256, D_out=192
        # Exceeds 16KB ACC per bank (64x64 max) -> forces multi-tile m_chunks>1, n_chunks>1, k_chunks>1
        # AND disables L1 cascading so intermediate tensor spills to DDR EXT_BASE_1 (arena_size > 0)!
        m, di, dh, do = 96, 192, 256, 192
        blob = build_mlp_2layer_onnx(
            m, di, dh, do,
            _det_vals(di * dh, 1), _det_vals(dh, 2),
            _det_vals(dh * do, 3), _det_vals(do, 4),
            residual=True,
        )
        gir, ds = fuse_graph(*import_onnx(blob))
        qg, qd = quantize_graph(gir, ds, [{"X": _det_vals(m * di, 5, scale=1.0)}])
        sg = qg.subgraphs[0]

        plans = plan_tiling(sg, qg.tensors, self.sku_4t)
        self.assertEqual(len(plans), 2)
        for p in plans:
            self.assertGreater(p.m_chunks * p.n_chunks, 1)
            self.assertFalse(p.cascade_out_l1)
            self.assertFalse(p.cascade_in_l1)
            # ACC bank 16KB invariant
            self.assertLessEqual((p.m_tile // M0) * (p.n_tile // N0), 16)

        sched, wgt_layout, arena_size = lower_to_schedule_ir(sg, qg.tensors, qd, sku_name="GEN1_4T", isa=self.isa)
        self.assertGreater(arena_size, 0)
        self.assertEqual(arena_size % 64, 0)
        self.assertGreaterEqual(arena_size, m * dh)
        # Verify intermediate tensor is explicitly mapped to EXT_BASE_1
        ext1_allocs = [ba for ba in sched.ddr_allocs if ba.ext_base_id == 1]
        self.assertEqual(len(ext1_allocs), 1)
        self.assertEqual(ext1_allocs[0].ext_offset_bytes, 0)

    def test_small_single_tile_cascades_in_l1_with_zero_arena_and_3axis_clamping(self) -> None:
        # Unaligned small 2-layer MLP: M=7, D_in=13, D_hid=19, D_out=13 -> 3-axis clamping keeps tiles tight!
        m, di, dh, do = 7, 13, 19, 13
        blob = build_mlp_2layer_onnx(
            m, di, dh, do,
            _det_vals(di * dh, 10), _det_vals(dh, 11),
            _det_vals(dh * do, 12), _det_vals(do, 13),
            residual=True,
        )
        gir, ds = fuse_graph(*import_onnx(blob))
        qg, qd = quantize_graph(gir, ds, [{"X": _det_vals(m * di, 14, scale=1.0)}])
        sg = qg.subgraphs[0]
        plans = plan_tiling(sg, qg.tensors, self.sku_4t)
        # Layer 1: M=7->16, N=19->32, K=13->16 (clamped, NOT inflated to 64!)
        self.assertEqual((plans[0].m_tile, plans[0].n_tile, plans[0].k_tile), (16, 32, 16))
        # Layer 2: M=7->16, N=13->16, K=19->24
        self.assertEqual((plans[1].m_tile, plans[1].n_tile, plans[1].k_tile), (16, 16, 24))
        # Both have L1 row stride = ceil(32/32)=1 and ceil(24/32)=1 -> eligible for L1 cascading!
        self.assertTrue(plans[0].cascade_out_l1)
        self.assertTrue(plans[1].cascade_in_l1)
        _, _, arena_size = lower_to_schedule_ir(sg, qg.tensors, qd, sku_name="GEN1_4T", isa=self.isa)
        self.assertEqual(arena_size, 0)

    def test_multi_consumer_disables_cascading_and_tight_l1_triggers_oom(self) -> None:
        # Multi-consumer intermediate h1 (used by Relu AND ResidualAdd) cannot cascade in L1 -> arena_size > 0
        m, d = 16, 32
        g = OnnxGraph(
            name="multicons_spill",
            nodes=[
                OnnxNode("MatMul", ["X", "W"], ["h1"], name="mm1"),
                OnnxNode("Relu", ["h1"], ["r1"], name="relu1"),
                OnnxNode("Add", ["r1", "h1"], ["Y"], name="add1"),
            ],
            initializers=[OnnxTensor("W", [d, d], ONNX_DTYPE_FLOAT, _det_vals(d * d, 21))],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, d])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, d])],
        )
        gir, ds = fuse_graph(*import_onnx(encode_onnx_model(OnnxModel(graph=g))))
        qg, qd = quantize_graph(gir, ds, [{"X": _det_vals(m * d, 22, scale=1.0)}])
        sg = qg.subgraphs[0]
        plans = plan_tiling(sg, qg.tensors, self.sku_4t)
        self.assertFalse(plans[0].cascade_out_l1)
        _, _, arena_size = lower_to_schedule_ir(sg, qg.tensors, qd, sku_name="GEN1_4T", isa=self.isa)
        self.assertGreater(arena_size, 0)

        # Tiny synthetic L1 (1 KB = 32 lines -> 8 lines/BG) triggers E_SCH_L1_OOM for both GEMM and VEC
        tiny_sku = dict(self.sku_4t, l1_kb=1)
        with self.assertRaises(CompilerError) as c_oom:
            plan_tiling(sg, qg.tensors, tiny_sku)
        self.assertEqual(c_oom.exception.code, "E_SCH_L1_OOM")

        # Pure VEC op bypasses ACC SRAM: tile up to single-BG L1 capacity (48x304 fits easily in 64 KB BG)
        vec_sg = Subgraph(
            "sg_vec", "NPU", ["X"], ["Y"],
            [OpNode("r", "Relu", ("X",), ("Y",))],
        )
        vec_tensors = {
            "X": TensorDesc("X", (40, 300), "INT8", quant=QuantParam("per_tensor", (0.1,), (0,))),
            "Y": TensorDesc("Y", (40, 300), "INT8", quant=QuantParam("per_tensor", (0.1,), (0,))),
        }
        v_plans = plan_tiling(vec_sg, vec_tensors, self.sku_4t)
        self.assertEqual((v_plans[0].m_tile, v_plans[0].n_tile), (48, 304))
        self.assertEqual((v_plans[0].m_chunks, v_plans[0].n_chunks), (1, 1))


class Test32bWeightPackerWhitebox(unittest.TestCase):
    def test_fractal_weight_packing_unaligned_k_n_exact_layout_and_zero_padding(self) -> None:
        # Unaligned multi-chunk K=29, N=53 with k_tile=16 (k_chunks=2 -> k_pad=32), n_tile=32 (n_chunks=2 -> n_pad=64)
        k_tot, n_tot = 29, 53
        k_tile, n_tile = 16, 32
        k_chunks, n_chunks = 2, 2
        # Include extreme signed INT8 values: -128, -1, 0, +127
        w_q = [((k * 37 + n * 53) % 256) - 128 for k in range(k_tot) for n in range(n_tot)]
        w_q[0] = -128
        w_q[1] = -1
        w_q[2] = 127
        w_q[k_tot * n_tot - 1] = -128

        packed = pack_fractal_weight_int8(w_q, k_tot, n_tot, k_tile, n_tile, k_chunks, n_chunks)
        self.assertEqual(len(packed), n_chunks * k_chunks * k_tile * n_tile)

        k_sub_cnt = k_tile // K0
        n_sub_cnt = n_tile // N0
        pos = 0
        padded_zeros_checked = 0
        valid_elems_checked = 0
        for n_mac in range(n_chunks):
            for k_mac in range(k_chunks):
                for k_sub in range(k_sub_cnt):
                    for n_sub in range(n_sub_cnt):
                        for k0 in range(K0):
                            kr = k_mac * k_tile + k_sub * K0 + k0
                            for n0 in range(N0):
                                nc = n_mac * n_tile + n_sub * N0 + n0
                                byte_val = packed[pos]
                                pos += 1
                                if kr < k_tot and nc < n_tot:
                                    expected_u8 = w_q[kr * n_tot + nc] & 0xFF
                                    self.assertEqual(byte_val, expected_u8, f"Mismatch at (k={kr}, n={nc})")
                                    valid_elems_checked += 1
                                else:
                                    self.assertEqual(byte_val, 0, f"Non-zero pad at out-of-bounds (k={kr}, n={nc})")
                                    padded_zeros_checked += 1

        self.assertEqual(valid_elems_checked, k_tot * n_tot)
        self.assertEqual(padded_zeros_checked, (k_chunks * k_tile) * (n_chunks * n_tile) - k_tot * n_tot)

    def test_pack_weights_for_subgraph_64b_alignment_and_bias_scale_zp_padding(self) -> None:
        # Unaligned N=21 -> n_tile=32, n_chunks=1, n_pad=32 (11 padded channels)
        k_tot, n_tot = 13, 21
        w_q = [((i % 19) - 9) for i in range(k_tot * n_tot)]
        b_q = [100 + i for i in range(n_tot)]
        sc_q = [33000 + i for i in range(n_tot)]
        zp_q = [-7] * n_tot

        sg = Subgraph(
            "sg0", "NPU", ["X", "W", "B", "SC", "ZP"], ["Y"],
            [
                OpNode(
                    "fc0", "Linear", ("X", "W", "B"), ("Y",),
                    attrs={"bias_en": True, "quant_gran": 1, "quant_scale_tensor": "SC", "quant_zp_tensor": "ZP"},
                )
            ],
        )
        tensors = {
            "X": TensorDesc("X", (16, k_tot), "INT8"),
            "W": TensorDesc("W", (k_tot, n_tot), "INT8", is_const=True),
            "B": TensorDesc("B", (n_tot,), "INT32", is_const=True),
            "SC": TensorDesc("SC", (n_tot,), "INT16", is_const=True),
            "ZP": TensorDesc("ZP", (n_tot,), "INT16", is_const=True),
            "Y": TensorDesc("Y", (16, n_tot), "INT8"),
        }
        plans = [TilePlan("fc0", "gemm_int8", 16, n_tot, k_tot, 16, 32, 16, 1, 1, 1)]
        data = TensorDataStore(int_tensors={"W": w_q, "B": b_q, "SC": sc_q, "ZP": zp_q})
        layout = pack_weights_for_subgraph(sg, plans, tensors, data)

        self.assertEqual(len(layout.wgt_bytes) % 64, 0)
        for name in ("W", "B", "SC", "ZP"):
            self.assertEqual(layout.offsets[name] % 64, 0, f"{name} offset not 64B aligned")

        # Verify Bias zero-padding from 21..31
        b_off = layout.offsets["B"]
        b_unpacked = list(struct.unpack("<32i", layout.wgt_bytes[b_off : b_off + 32 * 4]))
        self.assertEqual(b_unpacked[:n_tot], b_q)
        self.assertEqual(b_unpacked[n_tot:], [0] * (32 - n_tot))

        # Verify Per-Ch Scale zero-padding & ZP pad_zp fill from 21..31
        sc_off = layout.offsets["SC"]
        sc_unpacked = list(struct.unpack("<32H", layout.wgt_bytes[sc_off : sc_off + 32 * 2]))
        self.assertEqual(sc_unpacked[:n_tot], sc_q)
        self.assertEqual(sc_unpacked[n_tot:], [0] * (32 - n_tot))

        zp_off = layout.offsets["ZP"]
        zp_unpacked = list(struct.unpack("<32h", layout.wgt_bytes[zp_off : zp_off + 32 * 2]))
        self.assertEqual(zp_unpacked, [-7] * 32)
        self.assertEqual(layout.k_step_bytes["W"], (16 // K0) * (32 // N0) * 128)


class Test32bL1AllocatorWhitebox(unittest.TestCase):
    def test_tight_l1_bank_group_isolation_spill_and_oom(self) -> None:
        # Tight 16 KB L1 = 512 lines -> 4 BGs × 128 lines/BG
        alloc = L1ArenaAllocator(l1_kb=16, num_bank_groups=4)
        self.assertEqual(alloc.bg_lines, 128)

        # Allocate 128 lines in preferred BG 0, 1, 2, 3 -> zero conflict (each hits its own BG)
        s0 = alloc.alloc_slice(128, preferred_bg=0)
        s1 = alloc.alloc_slice(128, preferred_bg=1)
        s2 = alloc.alloc_slice(128, preferred_bg=2)
        self.assertEqual((s0.bank_group, s1.bank_group, s2.bank_group), (0, 1, 2))
        self.assertEqual((s0.base_line, s1.base_line, s2.base_line), (0, 128, 256))

        # Request preferred_bg=0 when BG0/1/2 are full -> automatically spills to BG3 without OOM!
        s3 = alloc.alloc_slice(128, preferred_bg=0)
        self.assertEqual(s3.bank_group, 3)
        self.assertEqual(s3.base_line, 384)

        # Now all 4 BGs are 100% full -> next 1-line allocation MUST raise E_SCH_L1_OOM
        with self.assertRaises(CompilerError) as c_oom:
            alloc.alloc_slice(1, preferred_bg=0)
        self.assertEqual(c_oom.exception.code, "E_SCH_L1_OOM")

        # Invalid non-positive line_count -> E_SCH_L1_OOM
        with self.assertRaises(CompilerError) as c_neg:
            alloc.alloc_slice(0, preferred_bg=0)
        self.assertEqual(c_neg.exception.code, "E_SCH_L1_OOM")

    def test_pp_xor_carry_free_alignment_and_fragmented_hole_reuse(self) -> None:
        # Test non-power-of-2 line counts on 256 KB L1 (2048 lines/BG)
        for lc in (1, 3, 5, 7, 17, 33, 65, 100, 255, 513, 1024):
            alloc = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
            # Occupy an awkward unaligned prefix [0..13) in BG0 first to stress alignment!
            prefix = alloc.alloc_slice(13, preferred_bg=0, is_ping_pong=False)
            sl = alloc.alloc_slice(lc, preferred_bg=0, is_ping_pong=True)
            # Verify carry-free XOR invariants:
            self.assertEqual(sl.pp_xor, next_pow2(lc))
            self.assertEqual(sl.base_line & sl.pp_xor, 0, f"base_line collides with pp_xor for lc={lc}")
            self.assertEqual((sl.base_line + lc - 1) & sl.pp_xor, 0, f"carry into pp_xor bit for lc={lc}")
            pong_base = sl.base_line ^ sl.pp_xor
            self.assertGreaterEqual(pong_base, sl.base_line + lc)
            # Both Ping and Pong remain strictly within the same Bank Group
            bg_lo = sl.bank_group * alloc.bg_lines
            bg_hi = bg_lo + alloc.bg_lines
            self.assertGreaterEqual(sl.base_line, bg_lo)
            self.assertLessEqual(pong_base + lc, bg_hi)
            # No overlap with prefix if in same BG
            if sl.bank_group == prefix.bank_group:
                self.assertGreaterEqual(sl.base_line, prefix.base_line + prefix.line_count)

        # Oversized ping-pong (1025 lines -> pp_xor=2048, span=4096 > 2048 lines/BG) -> E_SCH_L1_OOM
        alloc_big = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
        with self.assertRaises(CompilerError) as c_pp_oom:
            alloc_big.alloc_slice(1025, preferred_bg=0, is_ping_pong=True)
        self.assertEqual(c_pp_oom.exception.code, "E_SCH_L1_OOM")

        # Fragmented hole reuse: pin [0..10) and [64..80) in BG0, release ephemeral, then alloc pp lc=16 (align=32)
        # MUST land cleanly inside the [32..64) hole (Ping [32..48), Pong [48..64))!
        alloc_hole = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
        p1 = alloc_hole.alloc_slice(10, preferred_bg=0)
        tmp = alloc_hole.alloc_slice(54, preferred_bg=0)  # occupies [10..64)
        p2 = alloc_hole.alloc_slice(16, preferred_bg=0)   # occupies [64..80)
        alloc_hole.pin_slice("p1", p1)
        alloc_hole.pin_slice("p2", p2)
        alloc_hole.reset_unpinned()  # frees [10..64)
        self.assertEqual(tmp.base_line, 10)
        hole_pp = alloc_hole.alloc_slice(16, preferred_bg=0, is_ping_pong=True)
        self.assertEqual(hole_pp.base_line, 32)
        self.assertEqual(hole_pp.pp_xor, 16)
        self.assertEqual(hole_pp.ranges(), [(32, 48), (48, 64)])

        # SW-ECO-02 necessary & sufficient pp_xor invariant: catch internal aliasing a=0, L=5, p=2 (b=4)
        self.assertFalse(is_valid_pp_xor(0, 5, 2, require_canonical=True))
        self.assertFalse(is_valid_pp_xor(0, 5, 2, require_canonical=False))
        self.assertFalse(is_valid_pp_xor(2, 3, 4, require_canonical=True))
        with self.assertRaises(ValueError):
            L1Slice(base_line=0, line_count=5, pp_xor=2, bank_group=0).validate_pp_xor()
        # 180-deg out-of-phase consumer AGU_INIT (a' = a ^ p) passes require_canonical=False, fails canonical=True
        self.assertTrue(is_valid_pp_xor(0x1810, 16, 0x1000, require_canonical=False))
        self.assertFalse(is_valid_pp_xor(0x1810, 16, 0x1000, require_canonical=True))

        # SW-ECO-02 all 6 cross-BG pairs unlocked with 4-line aligned common offset (supports >1024L per slot)
        all_6_pairs = (
            (0, 1, 0x0800),
            (0, 2, 0x1000),
            (0, 3, 0x1800),
            (1, 2, 0x1800),
            (1, 3, 0x1000),
            (2, 3, 0x0800),
        )
        for bg0, bg1, exp_xor in all_6_pairs:
            with self.subTest(cross_bg=(bg0, bg1)):
                alloc_x = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
                alloc_x.alloc_slice(13, preferred_bg=bg1, is_ping_pong=False)  # unaligned prefix -> aligns to 16
                sl_x = alloc_x.alloc_slice(1536, preferred_bg=bg0, is_ping_pong=True, pong_bg=bg1)
                self.assertEqual(sl_x.pp_xor, exp_xor)
                self.assertEqual(sl_x.bank_group, bg0)
                self.assertEqual(sl_x.pong_bank_group, bg1)
                self.assertEqual(sl_x.base_line, bg0 * 2048 + 16)
                self.assertEqual(sl_x.base_line % 4, 0)
                self.assertTrue(is_valid_pp_xor(sl_x.base_line, sl_x.line_count, sl_x.pp_xor, require_canonical=True))
                self.assertEqual(
                    sl_x.ranges(),
                    [(bg0 * 2048 + 16, bg0 * 2048 + 1552), (bg1 * 2048 + 16, bg1 * 2048 + 1552)],
                )
                # Reversed (preferred_bg=bg1, pong_bg=bg0) still records canonical order lo_bg < hi_bg
                alloc_rev = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
                sl_rev = alloc_rev.alloc_slice(512, preferred_bg=bg1, is_ping_pong=True, pong_bg=bg0)
                self.assertEqual((sl_rev.bank_group, sl_rev.pong_bank_group, sl_rev.pp_xor), (bg0, bg1, exp_xor))
                self.assertLess(sl_rev.base_line, sl_rev.base_line ^ sl_rev.pp_xor)

    def test_ddr_arena_greedy_interval_coloring_reuse_and_io_limits(self) -> None:
        # 4-layer non-cascaded chain: X -> t1 -> t2 -> t3 -> Y
        # Live intervals: t1=[0,1], t2=[1,2], t3=[2,3] -> t3 MUST reuse t1's offset 0!
        sg = Subgraph(
            "sg0", "NPU", ["X"], ["Y"],
            [
                OpNode("n0", "Relu", ("X",), ("t1",)),
                OpNode("n1", "Relu", ("t1",), ("t2",)),
                OpNode("n2", "Relu", ("t2",), ("t3",)),
                OpNode("n3", "Relu", ("t3",), ("Y",)),
            ],
        )
        tensors = {k: TensorDesc(k, (16, 16), "INT8") for k in ("X", "t1", "t2", "t3", "Y")}
        plans = [TilePlan(f"n{i}", "relu_int8", 16, 16, 1, 16, 16, 1, 1, 1, 1, False, False) for i in range(4)]
        allocs, arena_size = allocate_ddr_arena(sg, tensors, plans)
        by_name = {a.tensor_name: a for a in allocs}
        self.assertEqual(by_name["t1"].ext_offset_bytes, 0)
        self.assertEqual(by_name["t2"].ext_offset_bytes, 256)
        self.assertEqual(by_name["t3"].ext_offset_bytes, 0)  # Reused t1's slot!
        self.assertEqual(arena_size, 512)  # 2 * 256B, NOT 3 * 256B!

        # >2 user inputs -> E_SCH_IO_UNSUPPORTED
        bad_in_sg = Subgraph("bad", "NPU", ["X0", "X1", "X2"], ["Y"], [OpNode("n0", "Relu", ("X0",), ("Y",))])
        bad_tensors = {k: TensorDesc(k, (16, 16), "INT8") for k in ("X0", "X1", "X2", "Y")}
        with self.assertRaises(CompilerError) as c_in:
            allocate_ddr_arena(bad_in_sg, bad_tensors, [plans[0]])
        self.assertEqual(c_in.exception.code, "E_SCH_IO_UNSUPPORTED")

        # 0 user outputs -> E_SCH_IO_UNSUPPORTED (Phase 2A-2 Appendix C Table C-4)
        bad_out_sg = Subgraph("bad_zero_out", "NPU", ["X0"], [], [OpNode("n0", "Relu", ("X0",), ("Y0",))])
        bad_tensors2 = {k: TensorDesc(k, (16, 16), "INT8") for k in ("X0", "Y0")}
        with self.assertRaises(CompilerError) as c_out:
            allocate_ddr_arena(bad_out_sg, bad_tensors2, [plans[0]])
        self.assertEqual(c_out.exception.code, "E_SCH_IO_UNSUPPORTED")

        # Multi-output EXT_BASE[5] 64 B aligned contiguous concatenation (e.g. YOLOv8s Detect Head P3/P4/P5)
        multi_out_sg = Subgraph(
            "sg_multi_out",
            "NPU",
            ["X0"],
            ["P3", "P4", "P5"],
            [
                OpNode("n0", "Relu", ("X0",), ("P3",)),
                OpNode("n1", "Relu", ("X0",), ("P4",)),
                OpNode("n2", "Relu", ("X0",), ("P5",)),
            ],
        )
        multi_tensors = {
            "X0": TensorDesc("X0", (16, 16), "INT8"),
            "P3": TensorDesc("P3", (1, 10, 10, 1), "INT8"),   # 100 B -> offset 0, next aligned = 128
            "P4": TensorDesc("P4", (1, 10, 20, 1), "INT8"),   # 200 B -> offset 128, next aligned = 384
            "P5": TensorDesc("P5", (1, 10, 30, 1), "INT8"),   # 300 B -> offset 384, end = 684 -> total 704
        }
        multi_plans = [TilePlan(f"n{i}", "relu_int8", 16, 16, 1, 16, 16, 1, 1, 1, 1, False, False) for i in range(3)]
        m_allocs, m_arena = allocate_ddr_arena(multi_out_sg, multi_tensors, multi_plans)
        self.assertEqual(m_arena, 0)
        out_by_name = {a.tensor_name: a for a in m_allocs if a.ext_base_id == 5}
        self.assertEqual(set(out_by_name.keys()), {"P3", "P4", "P5"})
        self.assertEqual(out_by_name["P3"].ext_offset_bytes, 0)
        self.assertEqual(out_by_name["P4"].ext_offset_bytes, 128)
        self.assertEqual(out_by_name["P5"].ext_offset_bytes, 384)
        for a in out_by_name.values():
            self.assertEqual(a.ext_offset_bytes % 64, 0)


class Test32bLoopAguLowerWhitebox(unittest.TestCase):
    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()

    def test_k_chunks_loop_agu_slot_allocation_and_acc_bank_alternation(self) -> None:
        # Force k_chunks >= 3 and m_chunks*n_chunks >= 4: M=64, K=320, N=128 on GEN1_4T
        m, k, n = 64, 320, 128
        g = OnnxGraph(
            name="deep_k_multitile",
            nodes=[OnnxNode("MatMul", ["X", "W"], ["Y"], name="fc")],
            initializers=[OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, _det_vals(k * n, 91))],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        gir, ds = fuse_graph(*import_onnx(encode_onnx_model(OnnxModel(graph=g))))
        qg, qd = quantize_graph(gir, ds, [{"X": _det_vals(m * k, 92, scale=1.0)}])
        sched, _, _ = lower_to_schedule_ir(qg.subgraphs[0], qg.tensors, qd, sku_name="GEN1_4T", isa=self.isa)

        self.assertGreaterEqual(len(sched.tiles), 2)
        # Verify alternating ACC banks 0, 1, 0, 1... across output tiles
        for idx, tile in enumerate(sched.tiles):
            self.assertEqual(tile.acc_bank_id, idx & 1)
            if tile.k_chunks >= 3:
                self.assertEqual(tile.agu_slots, (0, 1, 2, 3, 4, 5))
                self.assertGreater(tile.l1_bufs["a"].pp_xor, 0)
                self.assertGreater(tile.l1_bufs["b"].pp_xor, 0)
            elif tile.k_chunks == 2:
                self.assertEqual(tile.agu_slots, ())
                self.assertGreater(tile.l1_bufs["a"].pp_xor, 0)
            else:
                self.assertEqual(tile.agu_slots, ())
                self.assertEqual(tile.l1_bufs["a"].pp_xor, 0)

        # If k_chunks >= 3, LoopSpec and AguSpec must be emitted cleanly per tile
        if sched.tiles[0].k_chunks >= 3:
            self.assertEqual(len(sched.loops), len(sched.tiles))
            self.assertEqual(len(sched.agus), len(sched.tiles))
            for lp, tile in zip(sched.loops, sched.tiles):
                self.assertEqual(lp.level, 0)
                self.assertEqual(lp.count, tile.k_chunks - 2)

    def test_cascaded_layer_bg_swap_and_standalone_bias_agu_slots(self) -> None:
        # 2-Layer single-tile MLP: Layer 1 out in BG2 pinned -> Layer 2 a reuses BG2 and out swaps to BG0!
        m, d = 16, 64
        blob = build_mlp_2layer_onnx(
            m, d, d, d,
            _det_vals(d * d, 1), _det_vals(d, 2),
            _det_vals(d * d, 3), _det_vals(d, 4),
            residual=False,
        )
        gir, ds = fuse_graph(*import_onnx(blob))
        qg, qd = quantize_graph(gir, ds, [{"X": _det_vals(m * d, 5, scale=1.0)}])
        sched, _, arena_size = lower_to_schedule_ir(qg.subgraphs[0], qg.tensors, qd, sku_name="GEN1_4T", isa=self.isa)
        self.assertEqual(arena_size, 0)
        t0, t1 = sched.tiles[0], sched.tiles[1]
        self.assertEqual(t0.l1_bufs["out"].bank_group, 2)
        self.assertEqual(t1.l1_bufs["a"], t0.l1_bufs["out"])
        self.assertEqual(t1.l1_bufs["out"].bank_group, 0)  # Swapped BG2 -> BG0!

        # Standalone BiasAdd: m_valid == 1 -> agu_slots == (), m_valid > 1 -> agu_slots == (0, 1)
        for m_val, expected_agu in ((1, ()), (5, (0, 1))):
            sg_b = Subgraph("sg_b", "NPU", ["X", "B"], ["Y"], [OpNode("ba", "BiasAdd", ("X", "B"), ("Y",))])
            ts_b = {
                "X": TensorDesc("X", (m_val, 32), "INT8", quant=QuantParam("per_tensor", (0.1,), (0,))),
                "B": TensorDesc("B", (32,), "INT8", is_const=True),
                "Y": TensorDesc("Y", (m_val, 32), "INT8", quant=QuantParam("per_tensor", (0.1,), (0,))),
            }
            ds_b = TensorDataStore(int_tensors={"B": [1] * 32})
            sc_b, _, _ = lower_to_schedule_ir(sg_b, ts_b, ds_b, sku_name="GEN1_4T", isa=self.isa)
            self.assertEqual(sc_b.tiles[0].agu_slots, expected_agu)

    def test_four_level_nested_hw_loop_with_agu_reset_on_exit_and_slot_reuse(self) -> None:
        # White-box boundary check of 4-level HW loops (max depth=4) + AGU reset_on_exit + slot reuse
        # Outer lvl=0 (2x) -> lvl=1 (2x) -> lvl=2 (2x) -> inner lvl=3 (2x)
        # AGU0 advances +16 lines per lvl=3 iter, resets on exit of lvl=3 (reset_on_exit=1, reset_lvl=3)!
        # Without reset_on_exit, 16 total iters * 16 lines = 256 lines; WITH reset_on_exit, max addr = 0x10 + 16 = 0x20!
        ops = [
            cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(16, 32, 0)),
            cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)),
            agu_init_l1(0, 0x0010, pp_xor=0x0040, pp_lvl_mask=1 << 3, reset_on_exit=1, reset_lvl=3),
            agu_step(0, 3, 16),
            loop_begin(0, 2, end_pc_off=8),
            loop_begin(1, 2, end_pc_off=6),
            loop_begin(2, 2, end_pc_off=4),
            loop_begin(3, 2, end_pc_off=2),
            tma_load_2d_lit(4, agu_alias(0), 0),
            loop_end(3, agu_update_mask=1 << 0),
            loop_end(2, agu_update_mask=0),
            loop_end(1, agu_update_mask=0),
            loop_end(0, agu_update_mask=0),
            # Reuse AGU slot 0 after 4-level loop completes with fresh base=0x0100
            agu_init_l1(0, 0x0100, pp_xor=0, pp_lvl_mask=0),
            tma_load_2d_lit(4, agu_alias(0), 0),
            halt_op(),
        ]
        rep = verify_static_gates(ops, self.isa)
        self.assertTrue(rep.passed)
        self.assertEqual(rep.max_loop_depth, 4)
        # Reused AGU0 at 0x0100 + 16 lines = 0x0110; inside 4-level loop max was (0x10+0x10)^0x40 + 16 = 0x70
        self.assertEqual(rep.max_l1_line_used, 0x0100 + 16)

    def test_intra_op_l1_a_stationary_reuse_k1_nchunks_e2e_pv_bit_exact(self) -> None:
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.ir.npub_format import unpack_npub
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from sw.kernels import emit_kernel
        from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

        # Wide shapes where A-stationary ("MN") is optimal:
        # 1) M=64, K=64, N=128 -> m_chunks=1, k_chunks=1, n_chunks>=2
        # 2) M=128, K=64, N=128 -> m_chunks=1, k_chunks=1, n_chunks>=4
        # 3) M=384, K=64, N=512 -> m_chunks=3 and n_chunks=16: verifies cross-m_idx A reload + line-granular WAR-2!
        for m, k, n in (
            (64, 64, 128),
            (128, 64, 128),
            (384, 64, 512),
        ):
            with self.subTest(shape=(m, k, n)):
                g = OnnxGraph(
                    name=f"a_reuse_{m}x{k}x{n}",
                    nodes=[
                        OnnxNode("MatMul", ["X", "W"], ["mm"], name="fc"),
                        OnnxNode("Add", ["mm", "B"], ["Y"], name="bias"),
                    ],
                    initializers=[
                        OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, _det_vals(k * n, 311, scale=0.12)),
                        OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, _det_vals(n, 312, scale=0.05)),
                    ],
                    inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
                    outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
                )
                x_f = _det_vals(m * k, 313, scale=1.0)
                npub_blob, art = compile_onnx_to_npub(
                    encode_onnx_model(OnnxModel(graph=g)),
                    [{"X": x_f}],
                    sku_name="GEN1_4T",
                )
                self.assertTrue(art.gate_report.passed)
                tiles = art.schedule_ir.tiles
                self.assertEqual(tiles[0].extra["loop_order"], "MN")
                m_chunks = (m + tiles[0].m_tile - 1) // tiles[0].m_tile
                n_chunks = (n + tiles[0].n_tile - 1) // tiles[0].n_tile
                self.assertGreaterEqual(n_chunks, 2)
                exp_a_in_l1 = [n_idx > 0 for _ in range(m_chunks) for n_idx in range(n_chunks)]
                if m == 384:
                    self.assertGreaterEqual(m_chunks, 2)
                self.assertEqual(len(tiles), len(exp_a_in_l1))
                self.assertEqual([bool(t.extra["a_in_l1"]) for t in tiles], exp_a_in_l1)

                a_base = tiles[0].l1_bufs["a"].base_line
                for t_idx, (tile, expected_reuse) in enumerate(zip(tiles, exp_a_in_l1)):
                    self.assertEqual(tile.k_chunks, 1)
                    t_ops = emit_kernel(tile)
                    a_loads = [op for op in t_ops if op.mnemonic == "TMA_LOAD_2D" and op.dst == a_base]
                    if not expected_reuse:
                        self.assertIn("a", tile.ext_base_ids)
                        self.assertEqual(len(a_loads), 1, f"tile[{t_idx}] should load A once")
                    else:
                        self.assertNotIn("a", tile.ext_base_ids)
                        self.assertEqual(len(a_loads), 0, f"tile[{t_idx}] must reuse L1 A without TMA_LOAD_2D")

                total_a_loads = [op for op in art.kernel_ops if op.mnemonic == "TMA_LOAD_2D" and op.dst == a_base]
                self.assertEqual(len(total_a_loads), exp_a_in_l1.count(False))

                # Bit-exact PVModel verification against eval_graph_int8
                _, cmd, wgt, const = unpack_npub(npub_blob)
                sx = art.graph_ir.tensors["X"].quant.scale[0]
                zx = art.graph_ir.tensors["X"].quant.zero_point[0]
                x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
                y_ref = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]

                base = 0x0001_0000_0000
                cmd_p, bw, ba, binp, bout, bconst = (
                    base,
                    base + 0x10_0000,
                    base + 0x20_0000,
                    base + 0x40_0000,
                    base + 0x50_0000,
                    base + 0x60_0000,
                )
                mem = PvMemoryModel()
                mem.write_bytes(cmd_p, cmd)
                mem.write_bytes(bw, wgt)
                mem.write_bytes(ba, bytes(max(64, art.arena_size)))
                mem.write_bytes(binp, bytes(v & 0xFF for v in x_q))
                mem.write_bytes(bout, bytes([0xAA] * (m * n)))
                if const:
                    mem.write_bytes(bconst, const)
                res = PVModel().run_job(mem, cmd_p, len(cmd), [bw, ba, 0, 0, binp, bout, bconst, 0])
                self.assertEqual(res.status, NPU_OK)
                self.assertEqual(mem.read_bytes(bout, m * n), bytes(v & 0xFF for v in y_ref))

    def test_uncapped_k_tile_over_256_reduces_ddr_and_pv_bit_exact(self) -> None:
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.ir.npub_format import unpack_npub
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

        sku_4t = self.isa.get_sku("GEN1_4T")
        # 1) 256x512x256: must uncap K_t=512 (k_chunks=1), slashing DDR reads by >= 37.5% vs legacy K_t=256
        sg_big = Subgraph(
            "sg_k512", "NPU", ["X", "W", "B"], ["Y"],
            [OpNode("fc", "Linear", ("X", "W", "B"), ("Y",), attrs={"bias_en": True, "quant_gran": 1})],
        )
        ts_big = {
            "X": TensorDesc("X", (256, 512), "INT8"),
            "W": TensorDesc("W", (512, 256), "INT8", is_const=True),
            "B": TensorDesc("B", (256,), "INT32", is_const=True),
            "Y": TensorDesc("Y", (256, 256), "INT8"),
        }
        plan_big = plan_tiling(sg_big, ts_big, sku_4t)[0]
        self.assertEqual(plan_big.k_tile, 512)
        self.assertEqual(plan_big.k_chunks, 1)
        c_new = estimate_gemm_tile_cost(
            256, 256, 512, plan_big.m_tile, plan_big.n_tile, plan_big.k_tile, sku_4t,
            bias_en=True, per_channel=True, loop_order=plan_big.loop_order, inter_tile_pp=True,
        )
        c_old_k256 = estimate_gemm_tile_cost(
            256, 256, 512, 64, 64, 256, sku_4t, bias_en=True, per_channel=True, loop_order="MN", inter_tile_pp=False,
        )
        ddr_reduction = (c_old_k256.ddr_read_bytes - c_new.ddr_read_bytes) / c_old_k256.ddr_read_bytes
        self.assertGreaterEqual(ddr_reduction, 0.375)

        # 2) E2E PVModel 0-ULP verification on 128x512x128 with K_t=512, k_chunks=1
        m, k, n = 128, 512, 128
        g = OnnxGraph(
            name="k512_e2e",
            nodes=[
                OnnxNode("MatMul", ["X", "W"], ["mm"], name="fc"),
                OnnxNode("Add", ["mm", "B"], ["Y"], name="bias"),
            ],
            initializers=[
                OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, _det_vals(k * n, 401, scale=0.08)),
                OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, _det_vals(n, 402, scale=0.04)),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        x_f = _det_vals(m * k, 403, scale=1.0)
        npub_blob, art = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g)), [{"X": x_f}], sku_name="GEN1_4T")
        self.assertTrue(art.gate_report.passed)
        self.assertEqual(art.schedule_ir.tiles[0].k_tile, 512)
        self.assertEqual(art.schedule_ir.tiles[0].k_chunks, 1)
        # OPT-I2-06 / L1-XBG: on k_chunks==1 MN light-Aux layer, B_slot0 @ BG1 and B_slot1 @ BG3 (4-line aligned)
        self.assertEqual(art.schedule_ir.tiles[0].l1_bufs["b"].bank_group, 1)
        self.assertEqual(art.schedule_ir.tiles[1].l1_bufs["b"].bank_group, 3)
        self.assertEqual(art.schedule_ir.tiles[0].l1_bufs["b"].base_line % 4, 0)
        self.assertEqual(art.schedule_ir.tiles[1].l1_bufs["b"].base_line % 4, 0)
        _, cmd, wgt, _ = unpack_npub(npub_blob)
        sx, zx = art.graph_ir.tensors["X"].quant.scale[0], art.graph_ir.tensors["X"].quant.zero_point[0]
        x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
        y_ref = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
        base = 0x0001_0000_0000
        mem = PvMemoryModel()
        mem.write_bytes(base, cmd)
        mem.write_bytes(base + 0x10_0000, wgt)
        mem.write_bytes(base + 0x30_0000, bytes(max(64, art.arena_size)))
        mem.write_bytes(base + 0x50_0000, bytes(v & 0xFF for v in x_q))
        mem.write_bytes(base + 0x70_0000, bytes(m * n))
        res = PVModel().run_job(mem, base, len(cmd), [base + 0x10_0000, base + 0x30_0000, 0, 0, base + 0x50_0000, base + 0x70_0000, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(mem.read_bytes(base + 0x70_0000, m * n), bytes(v & 0xFF for v in y_ref))

    def test_b_stationary_nm_order_reuse_with_res_and_pv_bit_exact(self) -> None:
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.ir.npub_format import unpack_npub
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from sw.kernels import emit_kernel
        from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

        # 1) Tall matrix 256x64x64: must pick loop_order="NM", loading B/Bias/Scale/ZP only ONCE!
        m, k, n = 256, 64, 64
        g = OnnxGraph(
            name="b_stationary_256x64x64",
            nodes=[
                OnnxNode("MatMul", ["X", "W"], ["mm"], name="fc"),
                OnnxNode("Add", ["mm", "B"], ["Y"], name="bias"),
            ],
            initializers=[
                OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, _det_vals(k * n, 501, scale=0.1)),
                OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, _det_vals(n, 502, scale=0.05)),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        x_f = _det_vals(m * k, 503, scale=1.0)
        npub_blob, art = compile_onnx_to_npub(encode_onnx_model(OnnxModel(graph=g)), [{"X": x_f}], sku_name="GEN1_4T")
        self.assertTrue(art.gate_report.passed)
        tiles = art.schedule_ir.tiles
        self.assertEqual(tiles[0].extra["loop_order"], "NM")
        m_chunks = (m + tiles[0].m_tile - 1) // tiles[0].m_tile
        n_chunks = (n + tiles[0].n_tile - 1) // tiles[0].n_tile
        self.assertEqual(n_chunks, 1)
        self.assertGreaterEqual(m_chunks, 4)
        exp_b_in_l1 = [m_idx > 0 for m_idx in range(m_chunks)]
        self.assertEqual([bool(t.extra["b_in_l1"]) for t in tiles], exp_b_in_l1)
        self.assertEqual([bool(t.extra["bias_in_l1"]) for t in tiles], exp_b_in_l1)
        self.assertEqual([bool(t.extra["quant_l1_loaded"]) for t in tiles], exp_b_in_l1)

        b_base = tiles[0].l1_bufs["b"].base_line
        total_b_loads = [op for op in art.kernel_ops if op.mnemonic == "TMA_LOAD_2D" and op.dst == b_base]
        self.assertEqual(len(total_b_loads), 1)
        for t_idx, tile in enumerate(tiles):
            t_ops = emit_kernel(tile)
            b_lds = [op for op in t_ops if op.mnemonic == "TMA_LOAD_2D" and op.dst == b_base]
            self.assertEqual(len(b_lds), 1 if t_idx == 0 else 0)

        # PVModel 0-ULP check on 256x64x64
        _, cmd, wgt, _ = unpack_npub(npub_blob)
        sx, zx = art.graph_ir.tensors["X"].quant.scale[0], art.graph_ir.tensors["X"].quant.zero_point[0]
        x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
        y_ref = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q})["Y"]
        base = 0x0001_0000_0000
        mem = PvMemoryModel()
        mem.write_bytes(base, cmd)
        mem.write_bytes(base + 0x10_0000, wgt)
        mem.write_bytes(base + 0x20_0000, bytes(max(64, art.arena_size)))
        mem.write_bytes(base + 0x40_0000, bytes(v & 0xFF for v in x_q))
        mem.write_bytes(base + 0x50_0000, bytes(m * n))
        res = PVModel().run_job(mem, base, len(cmd), [base + 0x10_0000, base + 0x20_0000, 0, 0, base + 0x40_0000, base + 0x50_0000, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(mem.read_bytes(base + 0x50_0000, m * n), bytes(v & 0xFF for v in y_ref))

        # 2) 2-layer residual MLP (M=128, di=64, dh=128, do=64): Layer 2 uses NM + fixed bias/scale/zp + double-slot res!
        m2, di, dh, do = 128, 64, 128, 64
        blob2 = build_mlp_2layer_onnx(
            m2, di, dh, do,
            _det_vals(di * dh, 511), _det_vals(dh, 512),
            _det_vals(dh * do, 513), _det_vals(do, 514),
            residual=True,
        )
        xf2 = _det_vals(m2 * di, 515, scale=1.0)
        npub2, art2 = compile_onnx_to_npub(blob2, [{"X": xf2}], sku_name="GEN1_4T")
        self.assertTrue(art2.gate_report.passed)
        l1_tiles = [t for t in art2.schedule_ir.tiles if t.extra["node_idx"] == 1]
        self.assertEqual(l1_tiles[0].extra["loop_order"], "NM")
        # bias stays fixed while res alternates disjoint slots
        self.assertEqual(l1_tiles[0].l1_bufs["bias"].base_line, l1_tiles[1].l1_bufs["bias"].base_line)
        self.assertNotEqual(l1_tiles[0].l1_bufs["res"].base_line, l1_tiles[1].l1_bufs["res"].base_line)
        _, cmd2, wgt2, _ = unpack_npub(npub2)
        sx2, zx2 = art2.graph_ir.tensors["X"].quant.scale[0], art2.graph_ir.tensors["X"].quant.zero_point[0]
        xq2 = [max(-128, min(127, int(round(v / sx2)) + zx2)) for v in xf2]
        y_ref2 = eval_graph_int8(art2.graph_ir, art2.quant_data, {"X": xq2})["Y"]
        mem2 = PvMemoryModel()
        mem2.write_bytes(base, cmd2)
        mem2.write_bytes(base + 0x10_0000, wgt2)
        mem2.write_bytes(base + 0x20_0000, bytes(max(64, art2.arena_size)))
        mem2.write_bytes(base + 0x40_0000, bytes(v & 0xFF for v in xq2))
        mem2.write_bytes(base + 0x50_0000, bytes(m2 * do))
        res2 = PVModel().run_job(mem2, base, len(cmd2), [base + 0x10_0000, base + 0x20_0000, 0, 0, base + 0x40_0000, base + 0x50_0000, 0, 0])
        self.assertEqual(res2.status, NPU_OK)
        self.assertEqual(mem2.read_bytes(base + 0x50_0000, m2 * do), bytes(v & 0xFF for v in y_ref2))

    def test_inter_tile_ping_pong_disjoint_slots_pv_exact_and_ca_speedup(self) -> None:
        from sw.compiler.backend import loop_agu_lower as lal
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.ir.npub_format import unpack_npub
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from verif.ca_model.npu_ca_model import PRESET_ITER1_VERILATOR, CaModel
        from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

        m, k, n = 64, 192, 192
        g = OnnxGraph(
            name="inter_tile_pp_64x192x192",
            nodes=[
                OnnxNode("MatMul", ["X", "W"], ["mm"], name="fc"),
                OnnxNode("Add", ["mm", "B"], ["Y"], name="bias"),
            ],
            initializers=[
                OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, _det_vals(k * n, 601, scale=0.1)),
                OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, _det_vals(n, 602, scale=0.05)),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        onnx_blob = encode_onnx_model(OnnxModel(graph=g))
        x_f = _det_vals(m * k, 603, scale=1.0)

        # Compile WITH inter-tile ping-pong (default)
        npub_pp, art_pp = compile_onnx_to_npub(onnx_blob, [{"X": x_f}], sku_name="GEN1_4T")
        self.assertTrue(art_pp.gate_report.passed)
        t0, t1 = art_pp.schedule_ir.tiles[0], art_pp.schedule_ir.tiles[1]
        self.assertEqual(t0.extra["loop_order"], "MN")
        # OPT-I2-06 / L1-XBG: B_slot0 @ BG1 vs B_slot1 @ BG3 on light-Aux MN layer
        self.assertEqual(t0.l1_bufs["b"].bank_group, 1)
        self.assertEqual(t1.l1_bufs["b"].bank_group, 3)

        # Verify even/odd slots are strictly disjoint for streaming B, out, bias, scale, zp
        def _lines(sl: L1Slice) -> set[int]:
            out_s: set[int] = set()
            for lo, hi in sl.ranges():
                out_s.update(range(lo, hi))
            return out_s

        for buf_name in ("b", "out", "bias", "scale", "zp"):
            self.assertEqual(_lines(t0.l1_bufs[buf_name]) & _lines(t1.l1_bufs[buf_name]), set(), f"{buf_name} overlaps")

        # Verify PVModel 0-ULP bit-exact
        _, cmd, wgt, _ = unpack_npub(npub_pp)
        sx, zx = art_pp.graph_ir.tensors["X"].quant.scale[0], art_pp.graph_ir.tensors["X"].quant.zero_point[0]
        x_q = [max(-128, min(127, int(round(v / sx)) + zx)) for v in x_f]
        y_ref = eval_graph_int8(art_pp.graph_ir, art_pp.quant_data, {"X": x_q})["Y"]
        base = 0x0001_0000_0000
        mem = PvMemoryModel()
        mem.write_bytes(base, cmd)
        mem.write_bytes(base + 0x10_0000, wgt)
        mem.write_bytes(base + 0x20_0000, bytes(max(64, art_pp.arena_size)))
        mem.write_bytes(base + 0x40_0000, bytes(v & 0xFF for v in x_q))
        mem.write_bytes(base + 0x50_0000, bytes(m * n))
        res = PVModel().run_job(mem, base, len(cmd), [base + 0x10_0000, base + 0x20_0000, 0, 0, base + 0x40_0000, base + 0x50_0000, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(mem.read_bytes(base + 0x50_0000, m * n), bytes(v & 0xFF for v in y_ref))

        # Compile identical tiling WITHOUT inter-tile ping-pong and verify CaModel speedup >= 15%
        orig_ap = lal._alloc_pair
        lal._alloc_pair = lambda alloc, lc, preferred_bg, double_slot: orig_ap(alloc, lc, preferred_bg, False)
        try:
            npub_nopp, art_nopp = compile_onnx_to_npub(onnx_blob, [{"X": x_f}], sku_name="GEN1_4T")
        finally:
            lal._alloc_pair = orig_ap
        self.assertTrue(art_nopp.gate_report.passed)

        ca = CaModel.from_sku("GEN1_4T", profile=PRESET_ITER1_VERILATOR)
        cyc_pp = ca.simulate_npub(npub_pp).total_cycles
        cyc_nopp = ca.simulate_npub(npub_nopp).total_cycles
        self.assertLess(cyc_pp, int(cyc_nopp * 0.85), f"Expected >=15% CaModel speedup, got pp={cyc_pp} vs nopp={cyc_nopp}")

        # OPT-I2-06 graceful fallback: when BG3 lacks space for B_slot1, fall back cleanly to same-BG1
        from sw.compiler.backend.tiler import _build_tactic_env
        from sw.kernels.registry import get_op_family

        alloc_fb = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
        pin_bg3 = alloc_fb.alloc_slice(1900, preferred_bg=3)
        alloc_fb.pin_slice("bg3_busy", pin_bg3)
        dem_fb = get_op_family("gemm_int8").resources(64, 192, 48, k_chunks=1, bias_en=True, per_channel=True)
        slots_fb = alloc_fb.alloc_for_resource_demand(
            dem_fb, double_slot_roles=("b",), double_slot_pong_bgs={"b": 3}
        )
        self.assertEqual(slots_fb["b"][0].bank_group, 1)
        self.assertEqual(slots_fb["b"][1].bank_group, 1)

        # SW-ECO-03: strict separation of input act_zp vs output relu_zp in TacticEnv & TileSpec
        lin_attrs = {
            "bias_en": True,
            "act_type": "NONE",
            "res_add_en": False,
            "quant_gran": 0,
            "quant_shift": 16,
            "quant_scale_u16": 200,
            "quant_zp_i16": 27,
            "act_zp": -13,
            "relu_zp": 27,
            "round_mode": 0,
            "clamp_min_i16": -128,
            "clamp_max_i16": 127,
        }
        sg_zp = Subgraph(
            "sg_zp",
            "NPU",
            ["X"],
            ["Y"],
            [OpNode("fc_zp", "Linear", ("X", "W", "B"), ("Y",), attrs=lin_attrs)],
        )
        ts_zp = {
            "X": TensorDesc("X", (13, 32), "INT8", quant=QuantParam("per_tensor", (0.1,), (-13,))),
            "W": TensorDesc("W", (32, 32), "INT8", is_const=True),
            "B": TensorDesc("B", (32,), "INT32", is_const=True),
            "Y": TensorDesc("Y", (13, 32), "INT8", quant=QuantParam("per_tensor", (0.1,), (27,))),
        }
        ds_zp = TensorDataStore(int_tensors={"W": [1] * (32 * 32), "B": [0] * 32})
        env_zp = _build_tactic_env(sg_zp.nodes[0], "gemm_int8", ts_zp, self.isa.get_sku("GEN1_4T"), "GEN1_4T")
        self.assertEqual(env_zp.act_zp, -13)
        self.assertEqual(env_zp.relu_zp, 27)
        sched_zp, _, _ = lower_to_schedule_ir(sg_zp, ts_zp, ds_zp, sku_name="GEN1_4T", isa=self.isa)
        t_zp = sched_zp.tiles[0]
        self.assertEqual(t_zp.act_zp, -13)
        self.assertEqual(t_zp.extra["act_zp"], -13)
        self.assertNotEqual(t_zp.act_zp, 27)
        # Fallback when node.attrs omits act_zp -> reads tensors['X'].quant.zero_point[0]; missing quant -> 0
        node_no_attr = OpNode("fc_zp2", "Linear", ("X", "W", "B"), ("Y",), attrs={k: v for k, v in lin_attrs.items() if k != "act_zp"})
        env_fb_q = _build_tactic_env(node_no_attr, "gemm_int8", ts_zp, self.isa.get_sku("GEN1_4T"), "GEN1_4T")
        self.assertEqual(env_fb_q.act_zp, -13)
        ts_no_q = dict(ts_zp, X=TensorDesc("X", (13, 32), "INT8"))
        env_fb_0 = _build_tactic_env(node_no_attr, "gemm_int8", ts_no_q, self.isa.get_sku("GEN1_4T"), "GEN1_4T")
        self.assertEqual(env_fb_0.act_zp, 0)

    def test_tiler_matches_exhaustive_legal_enumeration_optimality(self) -> None:
        from sw.compiler.backend.tiler import _can_fit_single_gemm_tile, align_up

        cases = [
            # (m, k, n, bias_en, res_en, per_ch, sku_name)
            (16, 64, 64, True, True, True, "GEN1_4T"),
            (13, 48, 48, True, True, True, "GEN1_4T"),
            (32, 128, 128, True, True, True, "GEN1_4T"),
            (64, 64, 128, True, False, True, "GEN1_4T"),
            (256, 64, 64, True, False, True, "GEN1_4T"),
            (64, 192, 192, True, True, True, "GEN1_4T"),
            (128, 384, 128, True, True, True, "GEN1_4T"),
            (256, 512, 256, True, False, True, "GEN1_4T"),
            (128, 1536, 128, True, True, True, "GEN1_4T"),
            (128, 384, 128, True, False, True, "KV260_ITER1_K2"),
        ]
        for m, k, n, bias_en, res_en, per_ch, sku_name in cases:
            with self.subTest(case=(m, k, n, sku_name)):
                sku = self.isa.get_sku(sku_name)
                l1_max = (int(sku["l1_kb"]) * 1024) // L1_LINE_BYTES
                bg_lines = l1_max // 4
                sg = Subgraph(
                    "sg_opt", "NPU", ["X", "W"], ["Y"],
                    [OpNode("fc", "Linear", ("X", "W"), ("Y",), attrs={
                        "bias_en": bias_en, "res_add_en": res_en, "quant_gran": 1 if per_ch else 0,
                    })],
                )
                ts = {
                    "X": TensorDesc("X", (m, k), "INT8"),
                    "W": TensorDesc("W", (k, n), "INT8", is_const=True),
                    "Y": TensorDesc("Y", (m, n), "INT8"),
                }
                plan = plan_tiling(sg, ts, sku)[0]

                m_cap, n_cap, k_cap = align_up(m, M0), align_up(n, N0), align_up(k, K0)
                fits_single = _can_fit_single_gemm_tile(m_cap, n_cap, k_cap, bg_lines, l1_max, bias_en, res_en, per_ch)

                m_cands = sorted({min(c, m_cap) for c in (16, 32, 48, 64, 96, 128, 192, 256) if min(c, m_cap) >= M0})
                n_cands = sorted({min(c, n_cap) for c in (16, 32, 48, 64, 96, 128, 192, 256) if min(c, n_cap) >= N0})
                k_cands = sorted({min(c, k_cap) for c in (8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024, 2048) if min(c, k_cap) >= K0})

                best_key = None
                best_choice = None
                for mt_v in m_cands:
                    for nt_v in n_cands:
                        mt, nt = mt_v // M0, nt_v // N0
                        if mt * nt > 16:
                            continue
                        out_l = mt_v * ((nt_v + L1_LINE_BYTES - 1) // L1_LINE_BYTES)
                        aux_l = (2 * nt if bias_en else 0) + (2 * nt if per_ch else 0) + (out_l if res_en else 0)
                        if out_l > bg_lines or aux_l > bg_lines:
                            continue
                        for kt_v in k_cands:
                            kt = kt_v // K0
                            kc = (k + kt_v - 1) // kt_v
                            a_l = mt_v * ((kt_v + L1_LINE_BYTES - 1) // L1_LINE_BYTES)
                            b_l = kt * nt * 4
                            na = pp_span(a_l) if kc >= 2 else a_l
                            nb = pp_span(b_l) if kc >= 2 else b_l
                            if na > bg_lines or nb > bg_lines or na + nb + out_l + aux_l > l1_max:
                                continue
                            mc = (m + mt_v - 1) // mt_v
                            nc = (n + nt_v - 1) // nt_v
                            use_pp = (not fits_single) and (mc * nc >= 2)
                            orders = ("MN", "NM") if (kc == 1 and mc > 1) else ("MN",)
                            for order in orders:
                                c = estimate_gemm_tile_cost(
                                    m, n, k, mt_v, nt_v, kt_v, sku,
                                    bias_en=bias_en, res_add_en=res_en, per_channel=per_ch,
                                    loop_order=order, inter_tile_pp=use_pp,
                                )
                                key = (c.total_cycles, c.ddr_read_bytes, -(mt_v * nt_v), -kt_v, 0 if order == "MN" else 1, mt_v, nt_v)
                                if best_key is None or key < best_key:
                                    best_key = key
                                    best_choice = (mt_v, nt_v, kt_v, order)

                self.assertEqual((plan.m_tile, plan.n_tile, plan.k_tile, plan.loop_order), best_choice)
                if fits_single:
                    self.assertEqual((plan.m_chunks, plan.n_chunks, plan.k_chunks), (1, 1, 1))


class Test32bOpFamilyContractAndTensorBindingWhitebox(unittest.TestCase):
    """White-box verification of 3.1 5-item OpFamily contracts, TacticCostCache priority, and TensorBinding."""

    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()
        self.sku_4t = self.isa.get_sku("GEN1_4T")

    def test_tiler_and_cost_cache_override_changes_selected_tactic(self) -> None:
        from sw.kernels.tactic_cost_cache import CalibratedTacticCost, TacticCostCache

        # Shape (M=64, K=192, N=192) on GEN1_4T: analytical chooses tier2_a_stationary_mn (MN)
        sg = Subgraph(
            "sg_cache", "NPU", ["X", "W", "B"], ["Y"],
            [OpNode("fc", "Linear", ("X", "W", "B"), ("Y",), attrs={"bias_en": True, "quant_gran": 1})],
        )
        ts = {
            "X": TensorDesc("X", (64, 192), "INT8"),
            "W": TensorDesc("W", (192, 192), "INT8", is_const=True),
            "B": TensorDesc("B", (192,), "INT32", is_const=True),
            "Y": TensorDesc("Y", (64, 192), "INT8"),
        }
        plan_ana = plan_tiling(sg, ts, self.sku_4t, sku_name="GEN1_4T")[0]
        self.assertEqual(plan_ana.tactic_id, "tier2_a_stationary_mn")
        self.assertEqual(plan_ana.cost_source, "analytical")

        # Inject a CA-calibrated cache entry favoring tier2_ksplit_doublebuf with lower cycles
        cache = TacticCostCache()
        cache.put(
            CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="gemm_int8",
                tactic_id="tier2_ksplit_doublebuf",
                shape_key="64x192x192",
                ca_cycles=999,
                est_mfu=0.88,
            )
        )
        plan_ca = plan_tiling(sg, ts, self.sku_4t, sku_name="GEN1_4T", cost_cache=cache)[0]
        self.assertEqual(plan_ca.tactic_id, "tier2_ksplit_doublebuf")
        self.assertEqual(plan_ca.cost_source, "ca_cache")
        self.assertGreaterEqual(plan_ca.k_chunks, 2)

    def test_weight_packer_and_l1_allocator_consume_op_family_contracts(self) -> None:
        from unittest.mock import patch

        from sw.kernels.registry import get_op_family

        # 1) Weight packer delegates directly to OpFamily.pack_weights() when has_weight_packer=True
        family = get_op_family("gemm_int8")
        self.assertTrue(family.layout_dtype().has_weight_packer)
        sg = Subgraph("sg_wp", "NPU", ["X", "W"], ["Y"], [OpNode("fc", "Linear", ("X", "W"), ("Y",))])
        ts = {
            "X": TensorDesc("X", (16, 16), "INT8"),
            "W": TensorDesc("W", (16, 16), "INT8", is_const=True),
            "Y": TensorDesc("Y", (16, 16), "INT8"),
        }
        plans = plan_tiling(sg, ts, self.sku_4t)
        data = TensorDataStore(int_tensors={"W": [1] * 256})
        with patch.object(family, "pack_weights", wraps=family.pack_weights) as spy_pack:
            layout = pack_weights_for_subgraph(sg, plans, ts, data)
            self.assertEqual(spy_pack.call_count, 1)
        self.assertEqual(layout.k_step_bytes["W"], 256)

        # 2) L1ArenaAllocator.alloc_for_resource_demand allocates directly from OpFamily.resources()
        demand = family.resources(32, 64, 32, k_chunks=2, bias_en=True, per_channel=True, double_buf=True)
        alloc = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
        slots = alloc.alloc_for_resource_demand(demand)
        self.assertEqual(set(slots.keys()), set(demand.l1_buffers.keys()))
        for role, bd in demand.l1_buffers.items():
            sl = slots[role][0]
            self.assertEqual(sl.line_count, bd.lines)
            self.assertEqual(sl.bank_group, bd.bank_group)
            if bd.double_buffered:
                self.assertGreater(sl.pp_xor, 0)
            else:
                self.assertEqual(sl.pp_xor, 0)

    def test_tensor_bindings_drive_31_emit_without_legacy_boolean_switches(self) -> None:
        from dataclasses import replace

        from sw.kernels.registry import emit_kernel_ops

        # 1) Cascaded 2-layer MLP: verify tensor_bindings on both tiles & zero-boolean emission parity
        m, d = 16, 64
        blob = build_mlp_2layer_onnx(
            m, d, d, d,
            _det_vals(d * d, 71), _det_vals(d, 72),
            _det_vals(d * d, 73), _det_vals(d, 74),
            residual=True,
        )
        gir, ds = fuse_graph(*import_onnx(blob))
        qg, qd = quantize_graph(gir, ds, [{"X": _det_vals(m * d, 75, scale=1.0)}])
        sched, _, arena_size = lower_to_schedule_ir(qg.subgraphs[0], qg.tensors, qd, sku_name="GEN1_4T", isa=self.isa)
        self.assertEqual(arena_size, 0)
        self.assertEqual(len(sched.tiles), 2)

        tb0 = {tb.name: tb for tb in sched.tiles[0].tensor_bindings}
        tb1 = {tb.name: tb for tb in sched.tiles[1].tensor_bindings}
        self.assertEqual(tb0["a"].loc, "DDR")
        self.assertFalse(tb0["a"].already_loaded)
        self.assertEqual(tb0["out"].loc, "L1")
        self.assertTrue(tb0["out"].keep_in_l1)
        self.assertEqual(tb1["a"].loc, "L1")
        self.assertTrue(tb1["a"].already_loaded)
        self.assertEqual(tb1["a"].addr, sched.tiles[0].l1_bufs["out"].base_line)
        self.assertEqual(tb1["out"].loc, "DDR")
        self.assertFalse(tb1["out"].keep_in_l1)
        self.assertIn("res", tb1)

        # Strip all legacy *_in_l1 / out_to_ddr keys from extra and prove 3.1 emits identical KernelOps!
        legacy_keys = ("a_in_l1", "b_in_l1", "bias_in_l1", "res_in_l1", "quant_l1_loaded", "out_to_ddr")
        for tile in sched.tiles:
            ops_full = emit_kernel_ops(tile)
            clean_extra = {k: v for k, v in tile.extra.items() if k not in legacy_keys}
            tile_tb_only = replace(tile, extra=clean_extra)
            ops_tb_only = emit_kernel_ops(tile_tb_only)
            self.assertEqual(ops_full, ops_tb_only)

        # 2) Standalone VEC op (BiasAdd): verify tensor_bindings & zero-boolean emission parity
        sg_v = Subgraph("sg_v", "NPU", ["X", "B"], ["Y"], [OpNode("ba", "BiasAdd", ("X", "B"), ("Y",))])
        ts_v = {
            "X": TensorDesc("X", (4, 32), "INT8", quant=QuantParam("per_tensor", (0.1,), (0,))),
            "B": TensorDesc("B", (32,), "INT8", is_const=True),
            "Y": TensorDesc("Y", (4, 32), "INT8", quant=QuantParam("per_tensor", (0.1,), (0,))),
        }
        ds_v = TensorDataStore(int_tensors={"B": [2] * 32})
        sched_v, _, _ = lower_to_schedule_ir(sg_v, ts_v, ds_v, sku_name="GEN1_4T", isa=self.isa)
        t_v = sched_v.tiles[0]
        tb_v = {tb.name: tb for tb in t_v.tensor_bindings}
        self.assertEqual(set(tb_v.keys()), {"a", "bias", "out"})
        clean_v = replace(t_v, extra={k: v for k, v in t_v.extra.items() if k not in legacy_keys})
        self.assertEqual(emit_kernel_ops(t_v), emit_kernel_ops(clean_v))

    def test_graph_level_dp_joint_selection_and_zero_intrusion_op_registration(self) -> None:
        from sw.compiler.backend.tiler import _build_tactic_env, resolve_op_kind
        from sw.compiler.ir.op_contract import (
            BufferDemand,
            FusionShardingSpec,
            LayoutDtypeSpec,
            OpFamily,
            OpTrait,
            PipeCycleBreakdown,
            TacticEnv,
            TacticProposal,
            TensorRoleSpec,
            make_resource_demand,
        )
        from sw.kernels.registry import KERNEL_REGISTRY

        # 1) Zero-intrusion external 4D OpFamily registered directly into KERNEL_REGISTRY (not in OP_TYPE_TO_KIND)
        class _Mock4DConvFamily(OpFamily):
            op_kind = "mock_conv2d_4d_test"

            def get_trait(self, op_attrs=None):
                return OpTrait(
                    op_kind=self.op_kind,
                    axis_dependencies={"H": "window", "W": "window", "C": "reduction"},
                    splittable_axes=("H", "W"),
                    reduction_axes=("C",),
                    uses_acc=False,
                    supported_ranks=(4,),
                    cascadable_in=False,
                    cascadable_out=False,
                    role_specs=(
                        TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                        TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
                    ),
                )

            def layout_dtype(self):
                return LayoutDtypeSpec(
                    input_layouts={"a": "NHWC"},
                    output_layout="NHWC",
                    supported_dtypes=(("INT8", "INT8", "INT8"),),
                )

            def resources(self, m_tile, k_tile, n_tile, **kwargs):
                return make_resource_demand(
                    {"a": BufferDemand(lines=16, bank_group=0), "out": BufferDemand(lines=16, bank_group=2)},
                    uses_acc=False,
                    acc_banks=0,
                    acc_bytes=0,
                )

            def fusion_sharding(self):
                return FusionShardingSpec((), (), ("NONE",))

            def query_tactics(self, env: TacticEnv, cost_cache=None, *, filter_by_budget=False):
                demand = self.resources(8, 1, 32)
                return [
                    TacticProposal(
                        op_kind=self.op_kind,
                        tactic_id="mock_4d_tactic",
                        tier=2,
                        m_tile=8,
                        k_tile=1,
                        n_tile=32,
                        m_chunks=1,
                        k_chunks=1,
                        n_chunks=1,
                        loop_order="MN",
                        inter_tile_pp=False,
                        resources=demand,
                        expected_bindings=(),
                        pipe_cycles=PipeCycleBreakdown(10, 0, 0, 20, 10, 40),
                        ddr_read_bytes=512,
                        est_mfu=0.0,
                        tile_axes={"H": 8, "W": 8, "C": 32},
                        chunk_axes={"H": 1, "W": 1, "C": 1},
                    )
                ]

            def emit_ops(self, spec):
                return []

        KERNEL_REGISTRY["mock_conv2d_4d_test"] = _Mock4DConvFamily()  # type: ignore[assignment]
        try:
            self.assertEqual(resolve_op_kind("mock_conv2d_4d_test"), "mock_conv2d_4d_test")
            sg_4d = Subgraph(
                "sg_4d",
                "NPU",
                ["X4D"],
                ["Y4D"],
                [OpNode("conv0", "mock_conv2d_4d_test", ("X4D",), ("Y4D",), attrs={"stride": 1})],
            )
            ts_4d = {
                "X4D": TensorDesc("X4D", (1, 8, 8, 32), "INT8"),
                "Y4D": TensorDesc("Y4D", (1, 8, 8, 32), "INT8"),
            }
            env_4d = _build_tactic_env(
                sg_4d.nodes[0],
                "mock_conv2d_4d_test",
                ts_4d,
                self.sku_4t,
                "GEN1_4T",
                consumer_count_out=2,
                external_tile_constraints={"H": 8},
            )
            self.assertIn("a", env_4d.tensor_shapes)
            self.assertEqual(env_4d.tensor_shapes["a"].shape, (1, 8, 8, 32))
            self.assertEqual(env_4d.op_attrs["stride"], 1)
            self.assertEqual(env_4d.consumer_count_out, 2)
            self.assertEqual(env_4d.external_tile_constraints, {"H": 8})
            self.assertIsNotNone(env_4d.budget)
            plans_4d = plan_tiling(sg_4d, ts_4d, self.sku_4t, sku_name="GEN1_4T")
            self.assertEqual(plans_4d[0].tactic_id, "mock_4d_tactic")
        finally:
            KERNEL_REGISTRY.pop("mock_conv2d_4d_test", None)

    def test_multitile_strip_cascading_linear_relu_linear_zero_arena_and_pv_0ulp(self) -> None:
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.csr_optimizer import optimize_csrs
        from sw.compiler.backend.pipe_scheduler import schedule_tiles
        from sw.compiler.ir.graph_ir import GraphIR
        from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS
        from sw.compiler.ir.npub_format import pack_npub, unpack_npub
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from sw.kernels.registry import emit_kernel
        from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

        # Large M=128, K=64, N=64: exceeds single 16KB ACC bank (max 64x64) -> forces m_chunks=2, n_chunks=1
        # Chain: Linear1 -> Relu -> Linear2 (unfused standalone Relu exercises 3-stage M-strip L1 relay!)
        m, d = 128, 64
        x_q = [((i * 17 + 5) % 25) - 12 for i in range(m * d)]
        w1_q = [((i * 13 + 3) % 17) - 8 for i in range(d * d)]
        b1_q = [((i * 11) % 61) - 30 for i in range(d)]
        w2_q = [((i * 19 + 7) % 17) - 8 for i in range(d * d)]
        b2_q = [((i * 7) % 61) - 30 for i in range(d)]

        q_sym = QuantParam("per_tensor", (0.01,), (0,))
        tensors = {
            "X": TensorDesc("X", (m, d), "INT8", quant=q_sym),
            "W1": TensorDesc("W1", (d, d), "INT8", is_const=True, quant=q_sym),
            "B1": TensorDesc("B1", (d,), "INT32", is_const=True),
            "H1": TensorDesc("H1", (m, d), "INT8", quant=q_sym),
            "R1": TensorDesc("R1", (m, d), "INT8", quant=q_sym),
            "W2": TensorDesc("W2", (d, d), "INT8", is_const=True, quant=q_sym),
            "B2": TensorDesc("B2", (d,), "INT32", is_const=True),
            "Y": TensorDesc("Y", (m, d), "INT8", quant=q_sym),
        }
        lin_attrs = {
            "bias_en": True,
            "act_type": "NONE",
            "res_add_en": False,
            "quant_gran": 0,
            "quant_shift": 16,
            "quant_scale_u16": 200,
            "quant_zp_i16": 0,
            "round_mode": 0,
            "clamp_min_i16": -128,
            "clamp_max_i16": 127,
        }
        sg = Subgraph(
            "sg_strip",
            "NPU",
            ["X"],
            ["Y"],
            [
                OpNode("fc1", "Linear", ("X", "W1", "B1"), ("H1",), attrs=dict(lin_attrs)),
                OpNode("relu1", "Relu", ("H1",), ("R1",)),
                OpNode("fc2", "Linear", ("R1", "W2", "B2"), ("Y",), attrs=dict(lin_attrs)),
            ],
        )
        gir = GraphIR("strip_cascade_128x64", tensors, [sg])
        gir.validate()
        ds = TensorDataStore(int_tensors={"W1": w1_q, "B1": b1_q, "W2": w2_q, "B2": b2_q})

        plans = plan_tiling(sg, tensors, self.sku_4t, sku_name="GEN1_4T")
        self.assertEqual([p.cascade_strip_axis for p in plans], ["M", "M", "M"])
        self.assertEqual([p.m_chunks for p in plans], [2, 2, 2])
        self.assertEqual([p.n_chunks for p in plans], [1, 1, 1])
        self.assertEqual([p.cascade_out_l1 for p in plans], [True, True, False])
        self.assertEqual([p.cascade_in_l1 for p in plans], [False, True, True])

        sched, wgt_layout, arena_size = lower_to_schedule_ir(sg, tensors, ds, sku_name="GEN1_4T", isa=self.isa)
        self.assertEqual(arena_size, 0, "Multi-Tile M-strip cascading must eliminate all intermediate DDR arena!")
        # Verify interleaved strip emission order: [fc1_s0, relu1_s0, fc2_s0, fc1_s1, relu1_s1, fc2_s1]
        self.assertEqual([t.extra["node_idx"] for t in sched.tiles], [0, 1, 2, 0, 1, 2])

        tile_op_lists = [emit_kernel(t) for t in sched.tiles]
        spliced = schedule_tiles(tile_op_lists, sched.tiles, append_halt=True)
        opt_ops = optimize_csrs(spliced, self.isa)
        gate_rep = verify_static_gates(opt_ops, self.isa, sku_name="GEN1_4T", iter1_p1_only=True)
        self.assertTrue(gate_rep.passed)

        prog = assemble_ops(opt_ops, self.isa, subgraph_id=sg.subgraph_id, iter1_p1_only=True)
        npub_blob = pack_npub(
            prog.to_bytes(),
            wgt_bytes=wgt_layout.wgt_bytes,
            const_bytes=wgt_layout.const_bytes,
            isa_major=self.isa.isa_version["major"],
            isa_minor=self.isa.isa_version["minor"],
            req_cap_mask=(1 << CSU_CAP_BITS["INT8"]),
            arena_size=arena_size,
            kv_size=0,
        )
        _, cmd, wgt, _ = unpack_npub(npub_blob)
        y_ref = eval_graph_int8(gir, ds, {"X": x_q})["Y"]

        base = 0x0001_0000_0000
        mem = PvMemoryModel()
        mem.write_bytes(base, cmd)
        mem.write_bytes(base + 0x10_0000, wgt)
        mem.write_bytes(base + 0x20_0000, bytes(64))
        mem.write_bytes(base + 0x40_0000, bytes(v & 0xFF for v in x_q))
        mem.write_bytes(base + 0x50_0000, bytes([0xCC] * (m * d)))
        res = PVModel().run_job(mem, base, len(cmd), [base + 0x10_0000, base + 0x20_0000, 0, 0, base + 0x40_0000, base + 0x50_0000, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(mem.read_bytes(base + 0x50_0000, m * d), bytes(v & 0xFF for v in y_ref))

    def test_multi_consumer_shared_l1_qkv_pin_refcount_and_pv_0ulp(self) -> None:
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.csr_optimizer import optimize_csrs
        from sw.compiler.backend.pipe_scheduler import schedule_tiles
        from sw.compiler.ir.graph_ir import GraphIR
        from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS
        from sw.compiler.ir.npub_format import pack_npub, unpack_npub
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from sw.kernels.registry import emit_kernel
        from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

        # 1) Direct L1ArenaAllocator pin refcount unit check
        alloc = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
        sl = alloc.alloc_slice(64, preferred_bg=0)
        alloc.pin_slice("X_shared", sl, refcount=2)
        self.assertTrue(alloc.is_pinned("X_shared"))
        self.assertEqual(alloc.pin_refcount("X_shared"), 2)
        self.assertFalse(alloc.release_pin("X_shared"))
        self.assertTrue(alloc.is_pinned("X_shared"))
        self.assertEqual(alloc.pin_refcount("X_shared"), 1)
        self.assertTrue(alloc.release_pin("X_shared"))
        self.assertFalse(alloc.is_pinned("X_shared"))

        # 2) QKV multi-consumer graph: X -> {Linear_Q, Linear_K, Linear_V} -> Add(Q,K) -> Add(QK,V) -> Y
        m, d = 16, 64
        x_q = [((i * 11 + 3) % 23) - 11 for i in range(m * d)]
        wq = [((i * 7 + 1) % 15) - 7 for i in range(d * d)]
        wk = [((i * 13 + 2) % 15) - 7 for i in range(d * d)]
        wv = [((i * 17 + 5) % 15) - 7 for i in range(d * d)]
        bq = [((i * 5) % 41) - 20 for i in range(d)]
        bk = [((i * 3) % 41) - 20 for i in range(d)]
        bv = [((i * 9) % 41) - 20 for i in range(d)]

        q_sym = QuantParam("per_tensor", (0.01,), (0,))
        tensors = {
            "X": TensorDesc("X", (m, d), "INT8", quant=q_sym),
            "WQ": TensorDesc("WQ", (d, d), "INT8", is_const=True, quant=q_sym),
            "BQ": TensorDesc("BQ", (d,), "INT32", is_const=True),
            "WK": TensorDesc("WK", (d, d), "INT8", is_const=True, quant=q_sym),
            "BK": TensorDesc("BK", (d,), "INT32", is_const=True),
            "WV": TensorDesc("WV", (d, d), "INT8", is_const=True, quant=q_sym),
            "BV": TensorDesc("BV", (d,), "INT32", is_const=True),
            "Q": TensorDesc("Q", (m, d), "INT8", quant=q_sym),
            "K": TensorDesc("K", (m, d), "INT8", quant=q_sym),
            "V": TensorDesc("V", (m, d), "INT8", quant=q_sym),
            "QK": TensorDesc("QK", (m, d), "INT8", quant=q_sym),
            "Y": TensorDesc("Y", (m, d), "INT8", quant=q_sym),
        }
        lin_attrs = {
            "bias_en": True,
            "act_type": "NONE",
            "res_add_en": False,
            "quant_gran": 0,
            "quant_shift": 16,
            "quant_scale_u16": 220,
            "quant_zp_i16": 0,
            "round_mode": 0,
            "clamp_min_i16": -128,
            "clamp_max_i16": 127,
        }
        sg = Subgraph(
            "sg_qkv",
            "NPU",
            ["X"],
            ["Y"],
            [
                OpNode("lin_q", "Linear", ("X", "WQ", "BQ"), ("Q",), attrs=dict(lin_attrs)),
                OpNode("lin_k", "Linear", ("X", "WK", "BK"), ("K",), attrs=dict(lin_attrs)),
                OpNode("lin_v", "Linear", ("X", "WV", "BV"), ("V",), attrs=dict(lin_attrs)),
                OpNode("add_qk", "ResidualAdd", ("Q", "K"), ("QK",)),
                OpNode("add_qkv", "ResidualAdd", ("QK", "V"), ("Y",)),
            ],
        )
        gir = GraphIR("qkv_shared_l1", tensors, [sg])
        gir.validate()
        ds = TensorDataStore(int_tensors={"WQ": wq, "BQ": bq, "WK": wk, "BK": bk, "WV": wv, "BV": bv})

        plans = plan_tiling(sg, tensors, self.sku_4t, sku_name="GEN1_4T")
        self.assertTrue(plans[0].shared_l1_keep)
        self.assertEqual(plans[0].shared_l1_refcount, 2)
        self.assertTrue(plans[1].shared_l1_in)
        self.assertTrue(plans[2].shared_l1_in)

        sched, wgt_layout, arena_size = lower_to_schedule_ir(sg, tensors, ds, sku_name="GEN1_4T", isa=self.isa)
        t_q, t_k, t_v = sched.tiles[0], sched.tiles[1], sched.tiles[2]
        self.assertEqual(t_k.l1_bufs["a"], t_q.l1_bufs["a"])
        self.assertEqual(t_v.l1_bufs["a"], t_q.l1_bufs["a"])
        tb_k = {tb.name: tb for tb in t_k.tensor_bindings}
        tb_v = {tb.name: tb for tb in t_v.tensor_bindings}
        self.assertTrue(tb_k["a"].already_loaded)
        self.assertEqual(tb_k["a"].loc, "L1")
        self.assertTrue(tb_v["a"].already_loaded)
        self.assertEqual(tb_v["a"].loc, "L1")

        # Verify X is loaded from DDR exactly ONCE across Q, K, V
        x_base = t_q.l1_bufs["a"].base_line
        qkv_ops = [emit_kernel(t) for t in (t_q, t_k, t_v)]
        x_loads = [op for ops in qkv_ops for op in ops if op.mnemonic == "TMA_LOAD_2D" and op.dst == x_base]
        self.assertEqual(len(x_loads), 1, "Shared input X must be loaded from DDR only once across Q/K/V")

        tile_op_lists = [emit_kernel(t) for t in sched.tiles]
        spliced = schedule_tiles(tile_op_lists, sched.tiles, append_halt=True)
        opt_ops = optimize_csrs(spliced, self.isa)
        gate_rep = verify_static_gates(opt_ops, self.isa, sku_name="GEN1_4T", iter1_p1_only=True)
        self.assertTrue(gate_rep.passed)

        prog = assemble_ops(opt_ops, self.isa, subgraph_id=sg.subgraph_id, iter1_p1_only=True)
        npub_blob = pack_npub(
            prog.to_bytes(),
            wgt_bytes=wgt_layout.wgt_bytes,
            const_bytes=wgt_layout.const_bytes,
            isa_major=self.isa.isa_version["major"],
            isa_minor=self.isa.isa_version["minor"],
            req_cap_mask=(1 << CSU_CAP_BITS["INT8"]),
            arena_size=arena_size,
            kv_size=0,
        )
        _, cmd, wgt, _ = unpack_npub(npub_blob)
        y_ref = eval_graph_int8(gir, ds, {"X": x_q})["Y"]

        base = 0x0001_0000_0000
        mem = PvMemoryModel()
        mem.write_bytes(base, cmd)
        mem.write_bytes(base + 0x10_0000, wgt)
        mem.write_bytes(base + 0x20_0000, bytes(max(64, arena_size)))
        mem.write_bytes(base + 0x40_0000, bytes(v & 0xFF for v in x_q))
        mem.write_bytes(base + 0x50_0000, bytes([0xBB] * (m * d)))
        res = PVModel().run_job(mem, base, len(cmd), [base + 0x10_0000, base + 0x20_0000, 0, 0, base + 0x40_0000, base + 0x50_0000, 0, 0])
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(mem.read_bytes(base + 0x50_0000, m * d), bytes(v & 0xFF for v in y_ref))

    def test_6dim_fits_budget_enforcement_rejects_lut_and_hw_loop_overflow(self) -> None:
        from sw.compiler.ir.op_contract import BufferDemand, make_resource_demand

        alloc = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
        base_bufs = {"a": BufferDemand(lines=16, bank_group=0), "out": BufferDemand(lines=16, bank_group=2)}

        # LUT overflow (> 4096 B) -> E_SCH_L1_OOM
        d_lut = make_resource_demand(base_bufs, uses_acc=False, acc_banks=0, acc_bytes=0, lut_bytes=8192)
        with self.assertRaises(CompilerError) as c_lut:
            alloc.alloc_for_resource_demand(d_lut)
        self.assertEqual(c_lut.exception.code, "E_SCH_L1_OOM")
        self.assertIn("lut_bytes", str(c_lut.exception))

        # HW loop depth overflow (> 4) -> E_SCH_L1_OOM
        d_loop = make_resource_demand(base_bufs, uses_acc=False, acc_banks=0, acc_bytes=0, hw_loop_levels=5)
        with self.assertRaises(CompilerError) as c_loop:
            alloc.alloc_for_resource_demand(d_loop)
        self.assertEqual(c_loop.exception.code, "E_SCH_L1_OOM")
        self.assertIn("hw_loop_levels", str(c_loop.exception))

        # AGU slots overflow (> 8) -> E_SCH_L1_OOM
        d_agu = make_resource_demand(base_bufs, uses_acc=False, acc_banks=0, acc_bytes=0, agu_slots=9)
        with self.assertRaises(CompilerError) as c_agu:
            alloc.alloc_for_resource_demand(d_agu)
        self.assertEqual(c_agu.exception.code, "E_SCH_L1_OOM")
        self.assertIn("agu_slots", str(c_agu.exception))

        # SW-ECO-01: remaining_budget exposes all 16 event slots; intra_event_count=17 -> E_SCH_L1_OOM
        rem = alloc.remaining_budget()
        self.assertEqual(rem.max_intra_events, 16)
        self.assertEqual(rem.avail_event_slots, tuple(range(16)))
        d_evt_ok = make_resource_demand(
            base_bufs, uses_acc=False, acc_banks=0, acc_bytes=0, event_slots=(0, 15), intra_event_count=16
        )
        self.assertTrue(d_evt_ok.fits_budget(rem))
        d_evt = make_resource_demand(
            base_bufs, uses_acc=False, acc_banks=0, acc_bytes=0, intra_event_count=17
        )
        with self.assertRaises(CompilerError) as c_evt:
            alloc.alloc_for_resource_demand(d_evt)
        self.assertEqual(c_evt.exception.code, "E_SCH_L1_OOM")
        self.assertIn("intra_event_count", str(c_evt.exception))

        # ACC bank count overflow (> 2) -> E_SCH_L1_OOM
        d_acc = make_resource_demand(base_bufs, uses_acc=True, acc_banks=3, acc_bytes=16384)
        with self.assertRaises(CompilerError) as c_acc:
            alloc.alloc_for_resource_demand(d_acc)
        self.assertEqual(c_acc.exception.code, "E_SCH_L1_OOM")
        self.assertIn("acc_banks", str(c_acc.exception))

    def test_xbg_fragmented_bg3_degrades_oversized_b_to_single_slot(self) -> None:
        from sw.compiler.backend.loop_agu_lower import (
            _compute_double_slot_roles,
            _compute_xbg_double_slot_bgs,
            _reconcile_xbg_double_slot_roles,
        )
        from sw.compiler.ir.op_contract import BufferDemand, make_resource_demand

        # BG capacity = 128 lines (16 KB L1 / 4 BGs); b_lines = 80 => 2*b_lines=160 > 128 (not same_bg_ok).
        # Fragment BG3 by pinning a 12-line slice in the middle so total free lines = 116 >= 80+4,
        # yet max contiguous free span in BG3 is < 80 lines -> XBG fails and must degrade B to single-slot.
        alloc = L1ArenaAllocator(l1_kb=16, num_bank_groups=4)
        bg_lines = alloc.bg_lines
        self.assertEqual(bg_lines, 128)
        tmp_lo = alloc.alloc_slice(56, preferred_bg=3)
        mid_pin = alloc.alloc_slice(12, preferred_bg=3)
        alloc.pin_slice("bg3_frag_mid", mid_pin)
        alloc.reset_unpinned()
        _ = tmp_lo
        rem_budget = alloc.remaining_budget()
        self.assertGreaterEqual(rem_budget.avail_l1_bg_lines[3], 84)
        self.assertFalse(alloc.can_fit_in_bg(80, 3, align=4))

        demand = make_resource_demand(
            {
                "a": BufferDemand(lines=16, bank_group=0),
                "b": BufferDemand(lines=80, bank_group=1),
                "out": BufferDemand(lines=16, bank_group=2),
                "bias": BufferDemand(lines=2, bank_group=3),
            },
            uses_acc=True,
            acc_banks=2,
            acc_bytes=4096,
        )
        plan = TilePlan(
            node_name="fc_frag",
            op_kind="gemm_int8",
            m_total=16,
            n_total=32,
            k_total=64,
            m_tile=16,
            n_tile=16,
            k_tile=64,
            m_chunks=1,
            n_chunks=2,
            k_chunks=1,
            loop_order="MN",
        )
        ds_roles = _compute_double_slot_roles(
            demand, plan, "MN", bg_lines, is_multi_out=True, pinned_roles={}, res_en=False, rem_budget=rem_budget
        )
        self.assertIn("b", ds_roles)
        pong_bgs = _compute_xbg_double_slot_bgs(demand, plan, "MN", False, ds_roles, {}, alloc, rem_budget)
        self.assertEqual(pong_bgs, {})

        reconciled = _reconcile_xbg_double_slot_roles(demand, bg_lines, ds_roles, pong_bgs)
        self.assertNotIn("b", reconciled)
        self.assertIn("out", reconciled)

        # Allocation succeeds cleanly with B degraded to single-slot (slot0 == slot1 in BG1)
        slots = alloc.alloc_for_resource_demand(
            demand,
            double_slot_roles=reconciled,
            double_slot_pong_bgs=pong_bgs,
            budget=rem_budget,
        )
        self.assertEqual(slots["b"][0].bank_group, 1)
        self.assertEqual(slots["b"][0], slots["b"][1])


class Test32bPhase2A2VisionLutAndCostCacheWhitebox(unittest.TestCase):
    """Phase 2A-2 white-box tests: 4D NHWC+Halo, OPT-I2-L1-XBG, TMA_RESIZE, LUT_SRAM 8-Bank & --cost-cache."""

    def setUp(self) -> None:
        self.isa = IsaSpec.load_default()
        self.sku_4t = self.isa.get_sku("GEN1_4T")

    def test_vision_4d_nhwc_halo_spatial_tiling_conv2d_packing_and_maxpool_qmin_isolation(self) -> None:
        from unittest.mock import patch

        from sw.compiler.backend.tiler import (
            IBUF_A_MAX_KT_BYTES,
            IM2COL_MAX_IC_BYTES,
            IM2COL_MAX_OUT_PIX,
            _build_tactic_env,
            compute_spatial_halo,
            compute_spatial_input_tile_hw,
            compute_strip_halo_overlap,
        )
        from sw.kernels.registry import emit_kernel_segment, get_op_family

        # 1) Exact 4D spatial input window & Halo formulas (§3.2.5)
        self.assertEqual(compute_spatial_input_tile_hw(4, 8, kernel_hw=(3, 3), strides=(1, 1), dilations=(1, 1)), (6, 10))
        self.assertEqual(compute_spatial_input_tile_hw(4, 8, kernel_hw=(3, 3), strides=(2, 2), dilations=(1, 1)), (9, 17))
        self.assertEqual(compute_spatial_input_tile_hw(2, 4, kernel_hw=(3, 3), strides=(1, 1), dilations=(2, 2)), (6, 8))
        self.assertEqual(compute_strip_halo_overlap(3, stride_h=1, dil_h=1), 2)
        self.assertEqual(compute_spatial_halo((3, 3), strides=(1, 1), pads=(1, 1, 1, 1), dilations=(1, 1)), {"H": (1, 1), "W": (1, 1)})

        # 2) Conv2D 4D NHWC + Halo -> 6D fractal weight callback packing -> ScheduleIR -> 3.1 emit_segment
        conv_attrs = {
            "kernel_hw": (3, 3),
            "strides": (1, 1),
            "pads": (1, 1, 1, 1),
            "dilations": (1, 1),
            "groups": 1,
            "bias_en": True,
            "act_type": "NONE",
            "res_add_en": False,
            "quant_gran": 0,
            "quant_shift": 16,
            "quant_scale_u16": 200,
            "quant_zp_i16": 11,
            "act_zp": -9,
            "relu_zp": 11,
            "round_mode": 0,
            "clamp_min_i16": -128,
            "clamp_max_i16": 127,
        }
        sg_conv = Subgraph(
            "sg_conv4d",
            "NPU",
            ["X", "W", "B"],
            ["Y"],
            [OpNode("conv0", "Conv2D", ("X", "W", "B"), ("Y",), attrs=conv_attrs)],
        )
        ts_conv = {
            "X": TensorDesc("X", (1, 8, 8, 32), "INT8", layout="NHWC", quant=QuantParam("per_tensor", (0.1,), (-9,))),
            "W": TensorDesc("W", (3, 3, 32, 32), "INT8", layout="HWIO", is_const=True),
            "B": TensorDesc("B", (32,), "INT32", layout="1D", is_const=True),
            "Y": TensorDesc("Y", (1, 8, 8, 32), "INT8", layout="NHWC", quant=QuantParam("per_tensor", (0.1,), (11,))),
        }
        ds_conv = TensorDataStore(
            int_tensors={"W": [((i * 7) % 15) - 7 for i in range(3 * 3 * 32 * 32)], "B": [0] * 32}
        )
        env_c = _build_tactic_env(sg_conv.nodes[0], "conv2d_int8", ts_conv, self.sku_4t, "GEN1_4T")
        self.assertTrue(env_c.tensor_shapes["a"].is_nhwc_4d)
        self.assertEqual(env_c.tensor_shapes["a"].halo, {"H": (1, 1), "W": (1, 1)})

        plans_c = plan_tiling(sg_conv, ts_conv, self.sku_4t, sku_name="GEN1_4T")
        p0 = plans_c[0]
        self.assertLessEqual(p0.m_tile, IM2COL_MAX_OUT_PIX)
        self.assertLessEqual(p0.ic_tile, IM2COL_MAX_IC_BYTES)
        self.assertLessEqual(p0.k_tile, IBUF_A_MAX_KT_BYTES)
        self.assertEqual(p0.halo_h, (1, 1))

        conv_fam = get_op_family("conv2d_int8")
        with patch.object(conv_fam, "pack_weights", wraps=conv_fam.pack_weights) as spy_pack:
            sched_c, wgt_c, _ = lower_to_schedule_ir(sg_conv, ts_conv, ds_conv, sku_name="GEN1_4T", isa=self.isa)
            self.assertEqual(spy_pack.call_count, 1)
        self.assertEqual(len(wgt_c.wgt_bytes) % 64, 0)
        self.assertEqual(wgt_c.offsets["W"] % 64, 0)
        for t in sched_c.tiles:
            self.assertEqual(t.act_zp, -9)
            self.assertIn("im2col_cfg", t.extra)
            self.assertLessEqual(t.extra["im2col_cfg"]["out_pix_cnt"], IM2COL_MAX_OUT_PIX)
            self.assertLessEqual(t.extra["im2col_cfg"]["ic_tile_bytes"], IM2COL_MAX_IC_BYTES)
            seg = emit_kernel_segment(t)
            self.assertGreater(len(seg.ops), 0)

        # 3) MaxPool2d strict q_min pad_val_override isolation (NEVER act_zp!)
        for dt, exp_qmin in (("INT8", 0x80), ("UINT8", 0x00)):
            sg_mp = Subgraph(
                f"sg_mp_{dt}",
                "NPU",
                ["X"],
                ["Y"],
                [
                    OpNode(
                        "mp0",
                        "MaxPool2d",
                        ("X",),
                        ("Y",),
                        attrs={"kernel_hw": (3, 3), "strides": (1, 1), "pads": (1, 1, 1, 1), "act_zp": 37},
                    )
                ],
            )
            ts_mp = {
                "X": TensorDesc("X", (1, 4, 4, 32), dt, layout="NHWC", quant=QuantParam("per_tensor", (0.1,), (37,))),
                "Y": TensorDesc("Y", (1, 4, 4, 32), dt, layout="NHWC", quant=QuantParam("per_tensor", (0.1,), (37,))),
            }
            sched_mp, _, _ = lower_to_schedule_ir(sg_mp, ts_mp, TensorDataStore(), sku_name="GEN1_4T", isa=self.isa)
            self.assertEqual(sched_mp.tiles[0].extra["pad_val_override"], exp_qmin)
            self.assertNotEqual(sched_mp.tiles[0].extra["pad_val_override"], 37)
            seg_mp = emit_kernel_segment(sched_mp.tiles[0])
            self.assertGreater(len(seg_mp.ops), 0)

    def test_opt_i2_l1_xbg_3x3_conv2d_weight_residency_yolov8s_p3(self) -> None:
        from sw.compiler.backend.cost_model import evaluate_op_tactics
        from sw.compiler.backend.tiler import _build_tactic_env
        from sw.kernels.registry import emit_kernel_segment

        # YOLOv8s P3 3x3 Conv2D: 80x80x128 -> 80x80x128, s=1, p=1 (144 KB weights)
        conv_attrs = {
            "kernel_hw": (3, 3),
            "strides": (1, 1),
            "pads": (1, 1, 1, 1),
            "dilations": (1, 1),
            "groups": 1,
            "bias_en": True,
            "act_type": "NONE",
            "res_add_en": False,
            "quant_gran": 0,
            "quant_shift": 16,
            "quant_scale_u16": 200,
            "quant_zp_i16": 0,
            "round_mode": 0,
            "clamp_min_i16": -128,
            "clamp_max_i16": 127,
        }
        sg = Subgraph(
            "sg_yolov8s_p3",
            "NPU",
            ["X", "W", "B"],
            ["Y"],
            [OpNode("p3_conv3x3", "Conv2D", ("X", "W", "B"), ("Y",), attrs=conv_attrs)],
        )
        ts = {
            "X": TensorDesc("X", (1, 80, 80, 128), "INT8", layout="NHWC"),
            "W": TensorDesc("W", (3, 3, 128, 128), "INT8", layout="HWIO", is_const=True),
            "B": TensorDesc("B", (128,), "INT32", layout="1D", is_const=True),
            "Y": TensorDesc("Y", (1, 80, 80, 128), "INT8", layout="NHWC"),
        }
        env = _build_tactic_env(sg.nodes[0], "conv2d_int8", ts, self.sku_4t, "GEN1_4T")
        props = evaluate_op_tactics("conv2d_int8", env, filter_by_budget=True)
        best_prop = props[0]
        self.assertEqual(best_prop.tactic_id, "conv2d_xbg_32x128x256")
        self.assertGreaterEqual(best_prop.est_mfu, 0.55)

        plans = plan_tiling(sg, ts, self.sku_4t, sku_name="GEN1_4T")
        p0 = plans[0]
        self.assertEqual(p0.tactic_id, "conv2d_xbg_32x128x256")
        self.assertTrue(p0.xbg_weight_resident)
        self.assertEqual((p0.m_tile, p0.n_tile), (32, 128))
        self.assertLessEqual(p0.k_tile, 256)

        # Verify OPT-I2-L1-XBG 144 KB multi-slice placement across BG1/2/3 + BG0 Im2Col ping-pong (Table 3-4)
        alloc = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
        a_pp = alloc.alloc_slice(256, preferred_bg=0, is_ping_pong=True)  # BG0: 2 x 8 KB = 16 KB (512 L)
        self.assertEqual(a_pp.bank_group, 0)
        self.assertEqual(a_pp.pp_xor, 0x0100)
        w_slices = alloc.alloc_xbg_weight_slices([1024, 1024, 1024, 1024, 512], candidate_bgs=(1, 2, 3))
        self.assertEqual([sl.bank_group for sl in w_slices], [1, 1, 2, 2, 3])
        self.assertTrue(alloc.can_fit_in_bg(512, 3))  # BG3 still has > 31 KB headroom for out + aux!

        # Verify lower_to_schedule_ir lowers cross-BG Conv2D cleanly (BG0 PP 'a', BG1<->BG2 PP 'b', BG3 'out')
        ds = TensorDataStore(int_tensors={"W": [1] * (3 * 3 * 128 * 128), "B": [0] * 128})
        sched, _, _ = lower_to_schedule_ir(sg, ts, ds, sku_name="GEN1_4T", isa=self.isa)
        t0 = sched.tiles[0]
        self.assertEqual(t0.l1_bufs["a"].bank_group, 0)
        self.assertGreater(t0.l1_bufs["a"].pp_xor, 0)
        self.assertEqual((t0.l1_bufs["b"].bank_group, t0.l1_bufs["b"].pong_bank_group), (1, 2))
        self.assertEqual(t0.l1_bufs["b"].pp_xor, 0x1800)
        self.assertEqual(t0.l1_bufs["out"].bank_group, 3)
        self.assertTrue(t0.extra["xbg_weight_resident"])
        seg = emit_kernel_segment(t0)
        self.assertGreater(len(seg.ops), 0)

    def test_tma_resize_non_overlap_guard_and_mode_exclusion(self) -> None:
        from sw.compiler.backend.l1_allocator import validate_resize_non_overlap
        from sw.kernels.registry import emit_kernel_segment

        # 1) Direct L1ArenaAllocator.alloc_resize_pair disjoint BG allocation
        alloc = L1ArenaAllocator(l1_kb=256, num_bank_groups=4)
        src_sl, dst_sl = alloc.alloc_resize_pair(160, 640, src_bg=0, dst_bg=2, scale_h=2.0, scale_w=2.0)
        self.assertNotEqual(src_sl.bank_group, dst_sl.bank_group)
        validate_resize_non_overlap(src_sl, dst_sl, alloc.l1_max_lines, scale_h=2.0, scale_w=2.0)

        # 2) Hard interception of overlapping src/dst, OOB, invalid scale, and align_corners=1 + half_pixel
        with self.assertRaises(ValueError):
            validate_resize_non_overlap(L1Slice(0, 64, bank_group=0), L1Slice(32, 64, bank_group=0), 8192)
        with self.assertRaises(ValueError):
            validate_resize_non_overlap(L1Slice(0, 64, bank_group=0), L1Slice(8160, 64, bank_group=3), 8192)
        with self.assertRaises(ValueError):
            validate_resize_non_overlap(L1Slice(0, 64, bank_group=0), L1Slice(2048, 64, bank_group=1), 8192, scale_h=0.0)
        with self.assertRaises(ValueError):
            validate_resize_non_overlap(
                L1Slice(0, 64, bank_group=0),
                L1Slice(4096, 64, bank_group=2),
                8192,
                align_corners=1,
                coord_mode="half_pixel",
            )

        # 3) Full lowering of 4D Resize -> TileSpec.validate() + ResizeInt8Kernel.emit_segment()
        sg = Subgraph(
            "sg_resize",
            "NPU",
            ["X"],
            ["Y"],
            [
                OpNode(
                    "up0",
                    "Resize",
                    ("X",),
                    ("Y",),
                    attrs={"mode": "nearest", "coord_mode": "asymmetric", "align_corners": 0},
                )
            ],
        )
        ts = {
            "X": TensorDesc("X", (1, 4, 20, 64), "INT8", layout="NHWC"),
            "Y": TensorDesc("Y", (1, 8, 40, 64), "INT8", layout="NHWC"),
        }
        sched, _, _ = lower_to_schedule_ir(sg, ts, TensorDataStore(), sku_name="GEN1_4T", isa=self.isa)
        self.assertGreaterEqual(len(sched.tiles), 1)
        for t in sched.tiles:
            rc = t.extra["resize_cfg"]
            self.assertNotEqual(t.l1_bufs["a"].bank_group, t.l1_bufs["out"].bank_group)
            self.assertEqual(rc["l1_src"], t.l1_bufs["a"].base_line)
            self.assertEqual(rc["l1_dst"], t.l1_bufs["out"].base_line)
            seg = emit_kernel_segment(t)
            self.assertGreater(len(seg.ops), 0)

        # 4) Reject illegal align_corners=1 + half_pixel during lowering
        bad_sg = Subgraph(
            "sg_resize_bad",
            "NPU",
            ["X"],
            ["Y"],
            [
                OpNode(
                    "up_bad",
                    "Resize",
                    ("X",),
                    ("Y",),
                    attrs={"mode": "linear", "coord_mode": "half_pixel", "align_corners": 1},
                )
            ],
        )
        with self.assertRaises(ValueError):
            lower_to_schedule_ir(bad_sg, ts, TensorDataStore(), sku_name="GEN1_4T", isa=self.isa)

    def test_lut_sram_8bank_residency_eviction_war_raw_sync_and_const_blob_dedup(self) -> None:
        from sw.compiler.backend.l1_allocator import LutSramBankAllocator, validate_lut_sram_bank
        from sw.compiler.backend.pipe_scheduler import schedule_tiles
        from sw.kernels.registry import emit_kernel_segment

        # 1) LUT_SRAM [0xE000, 0xE080) boundary validation
        self.assertEqual(validate_lut_sram_bank(0), 0xE000)
        self.assertEqual(validate_lut_sram_bank(7), 0xE070)
        with self.assertRaises(ValueError):
            validate_lut_sram_bank(8)
        with self.assertRaises(ValueError):
            validate_lut_sram_bank(-1)
        with self.assertRaises(ValueError):
            validate_lut_sram_bank(0, active_lines=17)

        # 2) Exact reproduction of LLD Example 6-2 (11 VecSfuLut nodes, 9 deduplicated 256B LUTs L0..L8)
        #    Sequence: [L0, L0, L1, L2, L3, L4, L5, L6, L7, L0, L8]
        lut_seq = ["L0", "L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L0", "L8"]
        nodes = []
        tensors = {"X0": TensorDesc("X0", (1, 2, 4, 32), "INT8", layout="NHWC")}
        raw_bytes = {}
        for i in range(9):
            raw_bytes[f"L{i}"] = bytes((j + i) & 0xFF for j in range(256))
        for step, cid in enumerate(lut_seq):
            in_t = f"X{step}"
            out_t = f"X{step + 1}"
            tensors[out_t] = TensorDesc(out_t, (1, 2, 4, 32), "INT8", layout="NHWC")
            nodes.append(
                OpNode(
                    f"silu_{step}",
                    "VecSfuLut",
                    (in_t,),
                    (out_t,),
                    attrs={"func_id": "silu", "lut_const_id": cid},
                )
            )
        sg = Subgraph("sg_lut_ex62", "NPU", ["X0"], [f"X{len(lut_seq)}"], nodes)
        ds = TensorDataStore(raw_bytes=raw_bytes)
        sched, wgt_layout, _ = lower_to_schedule_ir(sg, tensors, ds, sku_name="GEN1_4T", isa=self.isa)

        # ConstBlob (EXT_BASE[6]) deduplicates 11 refs -> 9 * 256 B = 2304 B, all 64B aligned
        self.assertEqual(len(wgt_layout.const_bytes), 9 * 256)
        self.assertEqual(len(wgt_layout.lut_offsets), 9)
        for cid, off in wgt_layout.lut_offsets.items():
            self.assertEqual(off % 64, 0, f"LUT {cid} offset {off} not 64B aligned")

        self.assertEqual(len(sched.tiles), 11)
        # Step 0: cold load L0 -> Bank 0 (0xE000, sfu=8), RAW_LUT only
        self.assertEqual(sched.tiles[0].lut_bank_id, 0)
        self.assertFalse(sched.tiles[0].lut_already_loaded)
        self.assertEqual([e.kind for e in sched.tiles[0].lut_sync_edges], ["RAW_LUT"])
        self.assertEqual(sched.tiles[0].ext_base_ids["lut"], 6)
        self.assertEqual(sched.tiles[0].extra["sfu_func_id"], 8)
        # Step 1: resident hit L0 -> Bank 0, lut_already_loaded=True, 0 sync edges
        self.assertEqual(sched.tiles[1].lut_bank_id, 0)
        self.assertTrue(sched.tiles[1].lut_already_loaded)
        self.assertEqual(sched.tiles[1].lut_sync_edges, ())
        # Steps 2..8: cold load L1..L7 -> Banks 1..7
        for step in range(2, 9):
            self.assertEqual(sched.tiles[step].lut_bank_id, step - 1)
            self.assertFalse(sched.tiles[step].lut_already_loaded)
            self.assertEqual([e.kind for e in sched.tiles[step].lut_sync_edges], ["RAW_LUT"])
        # Step 9: resident hit L0 -> Bank 0 (updates LRU!)
        self.assertEqual(sched.tiles[9].lut_bank_id, 0)
        self.assertTrue(sched.tiles[9].lut_already_loaded)
        self.assertEqual(sched.tiles[9].lut_sync_edges, ())
        # Step 10: L8 evicts Bank 1 (L1, last_used=2 -> LRU tie-break) with BOTH WAR_LUT & RAW_LUT
        t10 = sched.tiles[10]
        self.assertEqual(t10.lut_bank_id, 1)
        self.assertFalse(t10.lut_already_loaded)
        self.assertEqual(t10.extra["sfu_func_id"], 9)
        self.assertEqual([e.kind for e in t10.lut_sync_edges], ["WAR_LUT", "RAW_LUT"])
        war_e, raw_e = t10.lut_sync_edges
        self.assertEqual((war_e.src_pipe, war_e.dst_pipe, war_e.producer_tile_idx, war_e.consumer_tile_idx), ("VEC", "TMA_LD", 2, 10))
        self.assertEqual((raw_e.src_pipe, raw_e.dst_pipe, raw_e.producer_tile_idx, raw_e.consumer_tile_idx), ("TMA_LD", "VEC", 10, 10))

        # Verify 3.1 emit_segment + 3.2c schedule_tiles consumes the 11 lowered LUT tiles seamlessly
        segs = [emit_kernel_segment(t) for t in sched.tiles]
        spliced = schedule_tiles(segs, sched.tiles, append_halt=True)
        self.assertGreater(len(spliced), 0)

        # 3) Verify farthest-next-use & remaining-frequency priority beats naive LRU
        # Fill Banks 0..7 with A0..A7 (steps 0..7); at step 8 request B0; future uses: A0 at step 9 (near), A1..A7 never
        # Wait: make A0..A6 all used at step 9, A7 used at step 12, so Bank 7 (farthest next use) is evicted despite being MRU!
        seq_belady = ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "B0", "A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7"]
        ba = LutSramBankAllocator(seq_belady)
        for st in range(8):
            ba.allocate(seq_belady[st], step=st, tile_idx=st)
        ev = ba.allocate("B0", step=8, tile_idx=8)
        self.assertEqual(ev.lut_bank_id, 7)
        self.assertEqual(ev.evicted_const_id, "A7")

    def test_cost_cache_7tuple_override_five_gate_poison_defense_and_npub_determinism(self) -> None:
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from sw.common.shape_key import canonical_shape_key
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.backend.cost_model import evaluate_op_tactics
        from sw.compiler.backend.tiler import _build_tactic_env
        from sw.compiler.ir.op_contract import TacticBudget
        from sw.kernels.tactic_cost_cache import (
            CalibratedTacticCost,
            TacticCostCache,
            get_default_isa_sha256,
            get_default_sku_sha256,
        )

        sku_sha = get_default_sku_sha256()
        isa_sha = get_default_isa_sha256()

        # 1) Conv2D 7-tuple canonical_shape_key hit overrides selected tactic (Table 3-5)
        conv_attrs = {
            "kernel_hw": (3, 3),
            "strides": (1, 1),
            "pads": (1, 1, 1, 1),
            "dilations": (1, 1),
            "groups": 1,
            "bias_en": True,
            "quant_gran": 1,
        }
        sg_c = Subgraph("sg_c", "NPU", ["X", "W", "B"], ["Y"], [OpNode("c0", "Conv2D", ("X", "W", "B"), ("Y",), attrs=conv_attrs)])
        ts_c = {
            "X": TensorDesc("X", (1, 80, 80, 128), "INT8", layout="NHWC"),
            "W": TensorDesc("W", (3, 3, 128, 128), "INT8", layout="HWIO", is_const=True),
            "B": TensorDesc("B", (128,), "INT32", layout="1D", is_const=True),
            "Y": TensorDesc("Y", (1, 80, 80, 128), "INT8", layout="NHWC"),
        }
        conv_skey = canonical_shape_key(
            "conv2d_int8",
            {"N": 1, "H": 80, "W": 80, "C": 128, "KH": 3, "KW": 3, "OC": 128, "SH": 1, "SW": 1, "pads": (1, 1, 1, 1)},
        )
        self.assertEqual(conv_skey, "1x80x80x128_k3x3_oc128_s1_p1")

        cache_conv = TacticCostCache()
        cache_conv.put(
            CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="conv2d_int8",
                tactic_id="tier1_conv2d_fallback",
                shape_key=conv_skey,
                ca_cycles=12345,
                est_mfu=0.77,
                sku_sha256=sku_sha,
                isa_sha256=isa_sha,
                ca_preset="asic",
            )
        )
        plan_conv_hit = plan_tiling(sg_c, ts_c, self.sku_4t, sku_name="GEN1_4T", cost_cache=cache_conv)[0]
        self.assertEqual(plan_conv_hit.tactic_id, "tier1_conv2d_fallback")
        self.assertEqual(plan_conv_hit.cost_source, "ca_cache")

        # 2) Five-gate poison defense on Linear(64,192,192)
        sg_l = Subgraph(
            "sg_l", "NPU", ["X", "W", "B"], ["Y"],
            [OpNode("fc", "Linear", ("X", "W", "B"), ("Y",), attrs={"bias_en": True, "quant_gran": 1})],
        )
        ts_l = {
            "X": TensorDesc("X", (64, 192), "INT8"),
            "W": TensorDesc("W", (192, 192), "INT8", is_const=True),
            "B": TensorDesc("B", (192,), "INT32", is_const=True),
            "Y": TensorDesc("Y", (64, 192), "INT8"),
        }
        env_l = _build_tactic_env(sg_l.nodes[0], "gemm_int8", ts_l, self.sku_4t, "GEN1_4T")

        # 2a) Poisoned in-memory cache objects: bool ca_cycles, non-positive ca_cycles, sentinel=False, empty backends
        class _PoisonCache:
            schema_version = "1.0"

            def __init__(self, fake_hit):
                self._hit = fake_hit

            def get(self, *args, **kwargs):
                return self._hit

        for label, bad_fields in (
            ("bool_cycles", {"ca_cycles": True, "tail_sentinel_0xde_ok": True, "verified_backends": ("pv",)}),
            ("zero_cycles", {"ca_cycles": 0, "tail_sentinel_0xde_ok": True, "verified_backends": ("pv",)}),
            ("bad_sentinel", {"ca_cycles": 100, "tail_sentinel_0xde_ok": False, "verified_backends": ("pv",)}),
            ("empty_backends", {"ca_cycles": 100, "tail_sentinel_0xde_ok": True, "verified_backends": ()}),
        ):
            with self.subTest(poison=label):
                fake_hit = SimpleNamespace(
                    sku_name="GEN1_4T",
                    sku_sha256=sku_sha,
                    isa_sha256=isa_sha,
                    ca_preset="asic",
                    op_kind="gemm_int8",
                    shape_key="64x192x192",
                    tactic_id="tier2_ksplit_doublebuf",
                    est_mfu=0.9,
                    **bad_fields,
                )
                summary = {}
                plan_p = plan_tiling(
                    sg_l, ts_l, self.sku_4t, sku_name="GEN1_4T", cost_cache=_PoisonCache(fake_hit), cost_cache_summary=summary
                )[0]
                self.assertEqual(plan_p.cost_source, "analytical")
                self.assertEqual(plan_p.tactic_id, "tier2_a_stationary_mn")
                self.assertGreater(len(summary["warnings"]), 0)

        # 2b) File-based corrupt JSON, wrong schema_version, stale SHA-256 -> graceful fallback + warnings/stale_hash_count
        with tempfile.TemporaryDirectory() as td:
            corrupt_p = Path(td) / "corrupt.json"
            corrupt_p.write_text("{not valid json", encoding="utf-8")
            sum_corrupt = {}
            plan_cor = plan_tiling(
                sg_l, ts_l, self.sku_4t, sku_name="GEN1_4T", cost_cache=corrupt_p, cost_cache_summary=sum_corrupt
            )[0]
            self.assertEqual(plan_cor.cost_source, "analytical")
            self.assertTrue(any("CORRUPT" in w for w in sum_corrupt["warnings"]))

            bad_ver_p = Path(td) / "bad_ver.json"
            bad_ver_p.write_text(json.dumps({"schema_version": "9.9", "entries": {}}), encoding="utf-8")
            sum_ver = {}
            plan_ver = plan_tiling(
                sg_l, ts_l, self.sku_4t, sku_name="GEN1_4T", cost_cache=bad_ver_p, cost_cache_summary=sum_ver
            )[0]
            self.assertEqual(plan_ver.cost_source, "analytical")
            self.assertTrue(any("SCHEMA_MISMATCH" in w for w in sum_ver["warnings"]))

            stale_cache = TacticCostCache()
            stale_cache.put(
                CalibratedTacticCost(
                    sku_name="GEN1_4T",
                    op_kind="gemm_int8",
                    tactic_id="tier2_ksplit_doublebuf",
                    shape_key="64x192x192",
                    ca_cycles=500,
                    sku_sha256="0" * 64,
                    isa_sha256=isa_sha,
                    ca_preset="asic",
                )
            )
            stale_p = Path(td) / "stale.json"
            stale_cache.save(stale_p)
            sum_stale = {}
            plan_st = plan_tiling(
                sg_l, ts_l, self.sku_4t, sku_name="GEN1_4T", cost_cache=stale_p, cost_cache_summary=sum_stale
            )[0]
            self.assertEqual(plan_st.cost_source, "analytical")
            self.assertEqual(sum_stale["stale_hash_count"], 1)
            self.assertTrue(any("STALE_HASH" in w for w in sum_stale["warnings"]))

        # 2c) Gate 4: Cached tactic that exceeds tight current 6-dim TacticBudget is skipped without OOM
        #     Also unregistered cached tactic is warned and never selected.
        unreg_and_over = TacticCostCache()
        unreg_and_over.put(
            CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="gemm_int8",
                tactic_id="nonexistent_magic_tactic",
                shape_key="64x192x192",
                ca_cycles=1,
                sku_sha256=sku_sha,
                isa_sha256=isa_sha,
                ca_preset="asic",
            )
        )
        unreg_and_over.put(
            CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="gemm_int8",
                tactic_id="tier2_ksplit_doublebuf",
                shape_key="64x192x192",
                ca_cycles=10,
                sku_sha256=sku_sha,
                isa_sha256=isa_sha,
                ca_preset="asic",
            )
        )
        # Tight BG0 remaining L1 (e.g., upstream pinned slice leaves 256 lines in BG0):
        # tier2_ksplit_doublebuf requires double-buffered BG0 > 256 lines -> rejected by Gate 4, smaller tactic wins!
        tight_budget = TacticBudget(
            avail_l1_bg_lines=(256, 2048, 2048, 2048),
            avail_acc_banks=2,
            avail_lut_bytes=4096,
            avail_agu_slots=8,
            avail_hw_loop_levels=4,
        )
        sum_bud = {}
        props_bud = evaluate_op_tactics(
            "gemm_int8",
            _build_tactic_env(sg_l.nodes[0], "gemm_int8", ts_l, self.sku_4t, "GEN1_4T", budget=tight_budget),
            cost_cache=unreg_and_over,
            filter_by_budget=True,
            cost_cache_summary=sum_bud,
        )
        self.assertGreater(len(props_bud), 0)
        self.assertNotEqual(props_bud[0].tactic_id, "tier2_ksplit_doublebuf")
        self.assertNotEqual(props_bud[0].tactic_id, "nonexistent_magic_tactic")
        self.assertTrue(any("UNREGISTERED_TACTIC" in w for w in sum_bud["warnings"]))
        self.assertTrue(any("BUDGET_REJECTED" in w for w in sum_bud["warnings"]))

        # 3) Gate 5: .npub bit-determinism stripping timestamp_utc & source_plugin
        m, k, n = 64, 192, 192
        g_det = OnnxGraph(
            name="cache_det",
            nodes=[OnnxNode("MatMul", ["X", "W"], ["mm"], name="fc"), OnnxNode("Add", ["mm", "B"], ["Y"], name="bias")],
            initializers=[
                OnnxTensor("W", [k, n], ONNX_DTYPE_FLOAT, _det_vals(k * n, 801, scale=0.1)),
                OnnxTensor("B", [n], ONNX_DTYPE_FLOAT, _det_vals(n, 802, scale=0.05)),
            ],
            inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [m, k])],
            outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [m, n])],
        )
        onnx_blob = encode_onnx_model(OnnxModel(graph=g_det))
        x_f = _det_vals(m * k, 803, scale=1.0)
        c1, c2 = TacticCostCache(), TacticCostCache()
        c1.put(
            CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="gemm_int8",
                tactic_id="tier2_ksplit_doublebuf",
                shape_key="64x192x192",
                ca_cycles=999,
                source_plugin="external:/tmp/alpha.py",
                timestamp_utc="2026-01-01T00:00:00Z",
            )
        )
        c2.put(
            CalibratedTacticCost(
                sku_name="GEN1_4T",
                op_kind="gemm_int8",
                tactic_id="tier2_ksplit_doublebuf",
                shape_key="64x192x192",
                ca_cycles=999,
                source_plugin="external:/var/beta.py",
                timestamp_utc="2026-12-31T23:59:59Z",
            )
        )
        blob1, art1 = compile_onnx_to_npub(onnx_blob, [{"X": x_f}], sku_name="GEN1_4T", cost_cache=c1)
        blob2, art2 = compile_onnx_to_npub(onnx_blob, [{"X": x_f}], sku_name="GEN1_4T", cost_cache=c2)
        self.assertEqual(art1.schedule_ir.tiles[0].extra["cost_source"], "ca_cache")
        self.assertEqual(art2.schedule_ir.tiles[0].extra["cost_source"], "ca_cache")
        self.assertEqual(hashlib.sha256(blob1).hexdigest(), hashlib.sha256(blob2).hexdigest())

    def test_multitile_concat_int8_branch_ext_offsets_all_branches_advance(self) -> None:
        from sw.kernels.registry import emit_kernel_segment

        # Regression for Bug #3 (PAN-FPN Concat([up, p3], axis=3) -> [1, 8, 8, 32], 64 rows split into 2 M=32 tiles)
        # Ensure BOTH in_0 (staged in l1_bufs) AND in_1 advance ext_offsets by row_off * C_i * elem_bytes!
        sg = Subgraph(
            "sg_pan_concat",
            "NPU",
            ["X_in", "P3"],
            ["Y_cat"],
            [
                OpNode("up0", "Resize", ("X_in",), ("UP",), attrs={"mode": "nearest", "coord_mode": "asymmetric"}),
                OpNode("cat0", "Concat", ("UP", "P3"), ("Y_cat",), attrs={"axis": 3}),
            ],
        )
        ts = {
            "X_in": TensorDesc("X_in", (1, 4, 4, 16), "INT8", layout="NHWC"),
            "UP": TensorDesc("UP", (1, 8, 8, 16), "INT8", layout="NHWC"),
            "P3": TensorDesc("P3", (1, 8, 8, 16), "INT8", layout="NHWC"),
            "Y_cat": TensorDesc("Y_cat", (1, 8, 8, 32), "INT8", layout="NHWC"),
        }
        sched, _, arena_sz = lower_to_schedule_ir(sg, ts, TensorDataStore(), sku_name="GEN1_4T", isa=self.isa)
        self.assertGreaterEqual(arena_sz, 8 * 8 * 16)
        cat_tiles = [t for t in sched.tiles if t.op_kind == "concat_int8"]
        self.assertEqual(len(cat_tiles), 2)
        t0, t1 = cat_tiles[0], cat_tiles[1]
        up_base_off = t0.extra["ext_offsets"]["in_0"]
        p3_base_off = t0.extra["ext_offsets"]["in_1"]
        out_base_off = t0.extra["ext_offsets"]["out"]
        # Tile 1 (rows 32..63) MUST advance in_0 by 32*16=512, in_1 by 32*16=512, out by 32*32=1024!
        self.assertEqual(t1.extra["ext_offsets"]["in_0"], up_base_off + 32 * 16)
        self.assertEqual(t1.extra["ext_offsets"]["in_1"], p3_base_off + 32 * 16)
        self.assertEqual(t1.extra["ext_offsets"]["out"], out_base_off + 32 * 32)
        tb1 = {tb.name: tb for tb in t1.tensor_bindings}
        self.assertEqual(tb1["in_0"].addr, up_base_off + 32 * 16)
        for t in cat_tiles:
            seg = emit_kernel_segment(t)
            self.assertGreater(len(seg.ops), 0)

    def test_dwconv_per_channel_quant_packing_and_param_forwarding(self) -> None:
        from sw.kernels.registry import emit_kernel_segment

        # Regression for Bug #4a: DWConv per-channel scale/zp/shift packing & forwarding to 3.1 (multi-C-tile C=64)
        c_dim = 64
        sc_vals = [1000 + i * 7 for i in range(c_dim)]
        zp_vals = [-5 + (i % 9) for i in range(c_dim)]
        w_vals = [((i * 5) % 13) - 6 for i in range(3 * 3 * c_dim)]
        b_vals = [i * 11 for i in range(c_dim)]
        sg = Subgraph(
            "sg_dw_q",
            "NPU",
            ["X", "W", "B", "SC", "ZP"],
            ["Y"],
            [
                OpNode(
                    "dw0",
                    "DWConv",
                    ("X", "W", "B"),
                    ("Y",),
                    attrs={
                        "kernel_hw": (3, 3),
                        "strides": (1, 1),
                        "pads": (1, 1, 1, 1),
                        "dilations": (1, 1),
                        "groups": c_dim,
                        "bias_en": True,
                        "quant_gran": 1,
                        "quant_shift": 18,
                        "quant_scale_tensor": "SC",
                        "quant_zp_tensor": "ZP",
                        "act_zp": -4,
                        "relu_zp": 7,
                    },
                )
            ],
        )
        ts = {
            "X": TensorDesc("X", (1, 4, 4, c_dim), "INT8", layout="NHWC", quant=QuantParam("per_tensor", (0.1,), (-4,))),
            "W": TensorDesc("W", (3, 3, c_dim), "INT8", layout="HWC", is_const=True),
            "B": TensorDesc("B", (c_dim,), "INT32", layout="1D", is_const=True),
            "SC": TensorDesc("SC", (c_dim,), "INT16", layout="1D", is_const=True),
            "ZP": TensorDesc("ZP", (c_dim,), "INT16", layout="1D", is_const=True),
            "Y": TensorDesc("Y", (1, 4, 4, c_dim), "INT8", layout="NHWC", quant=QuantParam("per_tensor", (0.1,), (7,))),
        }
        ds = TensorDataStore(int_tensors={"W": w_vals, "B": b_vals, "SC": sc_vals, "ZP": zp_vals})
        sched, wgt_layout, _ = lower_to_schedule_ir(sg, ts, ds, sku_name="GEN1_4T", isa=self.isa)

        # Verify 64 B aligned packing of SC, ZP, SC__fp16, SC__i32, ZP__i32 in EXT_BASE[0]
        for key in ("W", "B", "SC", "ZP", "SC__fp16", "SC__i32", "ZP__i32"):
            self.assertIn(key, wgt_layout.offsets)
            self.assertEqual(wgt_layout.offsets[key] % 64, 0)
        sc_off = wgt_layout.offsets["SC"]
        self.assertEqual(list(struct.unpack(f"<{c_dim}H", wgt_layout.wgt_bytes[sc_off : sc_off + c_dim * 2])), sc_vals)
        zp_off = wgt_layout.offsets["ZP"]
        self.assertEqual(list(struct.unpack(f"<{c_dim}h", wgt_layout.wgt_bytes[zp_off : zp_off + c_dim * 2])), zp_vals)

        # C=64 with c_tile=32 -> 2 channel tiles; verify scale/zp/b offsets advance by 32*2=64B / 32*4=128B
        self.assertEqual(len(sched.tiles), 2)
        t0, t1 = sched.tiles[0], sched.tiles[1]
        self.assertEqual((t0.extra["quant_gran"], t0.extra["quant_shift"], t0.extra["out_zp"]), (1, 18, 7))
        self.assertEqual(t0.ext_base_ids["scale"], 0)
        self.assertEqual(t0.ext_base_ids["zp"], 0)
        self.assertEqual(t0.extra["ext_offsets"]["scale"], sc_off)
        self.assertEqual(t1.extra["ext_offsets"]["scale"], sc_off + 32 * 2)
        self.assertEqual(t0.extra["ext_offsets"]["zp"], zp_off)
        self.assertEqual(t1.extra["ext_offsets"]["zp"], zp_off + 32 * 2)
        self.assertEqual(t1.extra["ext_offsets"]["b"], t0.extra["ext_offsets"]["b"] + 32 * 4)
        for t in sched.tiles:
            seg = emit_kernel_segment(t)
            self.assertGreater(len(seg.ops), 0)

    def test_conv2d_3x3_cin32_tail_chunk_weight_packing_matches_cur_ic(self) -> None:
        # Regression for Bug #4b / [P0-2] Scheme A: Conv2D 3x3 C_in in (32, 64)
        # C_in=32: ic_tile=24 -> chunk0 cur_ic=24, tail chunk1 cur_ic=8 (rows 0..71, zero-pad 72..215)
        # C_in=64: ic_tile=24 -> chunk0/1 cur_ic=24, tail chunk2 cur_ic=16 (rows 0..143, zero-pad 144..215)
        for in_c, exp_k_chunks, exp_tail_ic in ((32, 2, 8), (64, 3, 16)):
            with self.subTest(in_c=in_c):
                kh, kw, out_c = 3, 3, 32
                w_hwio = [0] * (kh * kw * in_c * out_c)
                for t_idx in range(kh * kw):
                    for c in range(in_c):
                        for o in range(out_c):
                            w_hwio[(t_idx * in_c + c) * out_c + o] = ((t_idx * 17 + c * 3 + o) % 127) + 1

                sg = Subgraph(
                    f"sg_c{in_c}",
                    "NPU",
                    ["X", "W"],
                    ["Y"],
                    [
                        OpNode(
                            f"c{in_c}",
                            "Conv2D",
                            ("X", "W"),
                            ("Y",),
                            attrs={"kernel_hw": (3, 3), "strides": (1, 1), "pads": (1, 1, 1, 1), "dilations": (1, 1)},
                        )
                    ],
                )
                ts = {
                    "X": TensorDesc("X", (1, 8, 8, in_c), "INT8", layout="NHWC"),
                    "W": TensorDesc("W", (3, 3, in_c, out_c), "INT8", layout="HWIO", is_const=True),
                    "Y": TensorDesc("Y", (1, 8, 8, out_c), "INT8", layout="NHWC"),
                }
                plans = plan_tiling(sg, ts, self.sku_4t, sku_name="GEN1_4T")
                p0 = plans[0]
                self.assertEqual((p0.ic_tile, p0.k_chunks, p0.k_tile), (24, exp_k_chunks, 216))
                layout = pack_weights_for_subgraph(sg, plans, ts, TensorDataStore(int_tensors={"W": w_hwio}))

                k_step = layout.k_step_bytes["W"]
                n_sub_cnt = p0.n_tile // N0
                self.assertEqual(k_step, (216 // K0) * n_sub_cnt * 128)
                w_off = layout.offsets["W"]

                # Verify tail chunk kc = exp_k_chunks - 1 starts at w_off + (exp_k_chunks - 1) * k_step
                tail_kc = exp_k_chunks - 1
                c_base = tail_kc * 24
                chunk_tail_base = w_off + tail_kc * k_step
                for t_idx in range(9):
                    for c_loc in range(exp_tail_ic):
                        kr_local = t_idx * exp_tail_ic + c_loc  # Tight cur_ic packing (zero inter-tap padding!)
                        k_sub, k0 = divmod(kr_local, K0)
                        for o in range(p0.n_tile):
                            n_sub, n0 = divmod(o, N0)
                            pos = chunk_tail_base + (((k_sub * n_sub_cnt + n_sub) * K0 + k0) * N0 + n0)
                            expected = w_hwio[(t_idx * in_c + (c_base + c_loc)) * out_c + o] & 0xFF
                            self.assertEqual(
                                layout.wgt_bytes[pos], expected, f"Mismatch at in_c={in_c}, tap={t_idx}, c={c_base+c_loc}, o={o}"
                            )
                # Verify trailing zero-padding strictly after [kh*kw*exp_tail_ic .. 216)
                for kr_pad in range(9 * exp_tail_ic, 216):
                    k_sub, k0 = divmod(kr_pad, K0)
                    for o in range(p0.n_tile):
                        n_sub, n0 = divmod(o, N0)
                        pos = chunk_tail_base + (((k_sub * n_sub_cnt + n_sub) * K0 + k0) * N0 + n0)
                        self.assertEqual(layout.wgt_bytes[pos], 0, f"Non-zero tail pad at kr={kr_pad}, o={o}")

    def test_strip_cascade_conv2d_halo_lut_no_ddr_arena_aliasing(self) -> None:
        """Regression for P0 YOLOv8n DDR Arena aliasing across strip-cascaded Conv2D 3x3 (halo) -> VecSfuLut."""
        from sw.compiler.backend.codegen import assemble_ops
        from sw.compiler.backend.csr_optimizer import optimize_csrs
        from sw.compiler.backend.pipe_scheduler import schedule_tiles
        from sw.compiler.ir.graph_ir import GraphIR
        from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS
        from sw.compiler.ir.npub_format import pack_npub, unpack_npub
        from sw.compiler.midend.graph_interpreter import eval_graph_int8
        from sw.kernels.registry import emit_kernel
        from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvMemoryModel

        # Chain: X_in (1,16,16,16) --[Conv0 3x3]--> T_in (EXT_BASE[1])
        #   --[Conv1 3x3 s=1 p=1 (halo)]==L1 H-strip==>[SiLU1]--> T_out (EXT_BASE[1])
        #   --[Conv2 3x3]--> Y_out (EXT_BASE[5])
        h, w, c = 16, 16, 16
        q_sym = QuantParam("per_tensor", (0.05,), (0,))
        lut_bytes = bytes(((i * 3 + 7) % 127) for i in range(256))
        w0 = [((i * 5 + 1) % 9) - 4 for i in range(3 * 3 * c * c)]
        w1 = [((i * 7 + 3) % 9) - 4 for i in range(3 * 3 * c * c)]
        w2 = [((i * 11 + 2) % 9) - 4 for i in range(3 * 3 * c * c)]
        x_q = [((i * 13 + 5) % 21) - 10 for i in range(h * w * c)]

        conv_attrs = {
            "kernel_hw": (3, 3),
            "strides": (1, 1),
            "pads": (1, 1, 1, 1),
            "dilations": (1, 1),
            "bias_en": False,
            "act_type": "NONE",
            "res_add_en": False,
            "quant_gran": 0,
            "quant_shift": 10,
            "quant_scale_u16": 200,
            "quant_zp_i16": 0,
            "round_mode": 0,
            "clamp_min_i16": -128,
            "clamp_max_i16": 127,
        }
        sg = Subgraph(
            "sg_yolo_strip_ddr",
            "NPU",
            ["X_in"],
            ["Y_out"],
            [
                OpNode("conv0", "Conv2D", ("X_in", "W0"), ("T_in",), attrs=dict(conv_attrs)),
                OpNode("conv1", "Conv2D", ("T_in", "W1"), ("T_mid",), attrs=dict(conv_attrs)),
                OpNode("silu1", "VecSfuLut", ("T_mid",), ("T_out",), attrs={"lut_const_id": "lut_silu_0", "lut_table_bytes": lut_bytes}),
                OpNode("conv2", "Conv2D", ("T_out", "W2"), ("Y_out",), attrs=dict(conv_attrs)),
            ],
        )
        ts = {
            "X_in": TensorDesc("X_in", (1, h, w, c), "INT8", layout="NHWC", quant=q_sym),
            "W0": TensorDesc("W0", (3, 3, c, c), "INT8", layout="HWIO", is_const=True, quant=q_sym),
            "T_in": TensorDesc("T_in", (1, h, w, c), "INT8", layout="NHWC", quant=q_sym),
            "W1": TensorDesc("W1", (3, 3, c, c), "INT8", layout="HWIO", is_const=True, quant=q_sym),
            "T_mid": TensorDesc("T_mid", (1, h, w, c), "INT8", layout="NHWC", quant=q_sym),
            "T_out": TensorDesc("T_out", (1, h, w, c), "INT8", layout="NHWC", quant=q_sym),
            "W2": TensorDesc("W2", (3, 3, c, c), "INT8", layout="HWIO", is_const=True, quant=q_sym),
            "Y_out": TensorDesc("Y_out", (1, h, w, c), "INT8", layout="NHWC", quant=q_sym),
        }
        gir = GraphIR("yolo_strip_ddr_no_alias", ts, [sg])
        gir.validate()
        ds = TensorDataStore(int_tensors={"W0": w0, "W1": w1, "W2": w2}, raw_bytes={"lut_silu_0": lut_bytes})

        plans = plan_tiling(sg, ts, self.sku_4t, sku_name="GEN1_4T")
        self.assertTrue(plans[1].cascade_out_l1)
        self.assertTrue(plans[2].cascade_in_l1)
        self.assertIn(plans[1].cascade_strip_axis, ("H", "M"))
        self.assertGreaterEqual(plans[1].m_chunks, 2)

        # Direct allocate_ddr_arena check: T_in and T_out MUST have disjoint EXT_BASE[1] ranges
        allocs, arena_sz = allocate_ddr_arena(sg, ts, plans)
        by_name = {ba.tensor_name: ba for ba in allocs}
        self.assertIn("T_in", by_name)
        self.assertIn("T_out", by_name)
        self.assertNotIn("T_mid", by_name)
        tin_lo, tin_hi = by_name["T_in"].ext_offset_bytes, by_name["T_in"].ext_offset_bytes + by_name["T_in"].size_bytes
        tout_lo, tout_hi = by_name["T_out"].ext_offset_bytes, by_name["T_out"].ext_offset_bytes + by_name["T_out"].size_bytes
        self.assertTrue(
            tin_hi <= tout_lo or tout_hi <= tin_lo,
            f"DDR Arena aliasing across strip cascade! T_in=[{tin_lo},{tin_hi}) overlaps T_out=[{tout_lo},{tout_hi})",
        )
        self.assertGreaterEqual(arena_sz, by_name["T_in"].size_bytes + by_name["T_out"].size_bytes)

        # Full lower + interleaved tile check + PVModel 0-ULP end-to-end check
        sched, wgt_layout, sched_arena = lower_to_schedule_ir(sg, ts, ds, sku_name="GEN1_4T", isa=self.isa)
        self.assertEqual(sched_arena, arena_sz)
        cascade_seq = [t.extra["node_idx"] for t in sched.tiles if t.extra["node_idx"] in (1, 2)]
        self.assertEqual(cascade_seq, [1, 2] * plans[1].m_chunks)
        for t in sched.tiles:
            if t.extra["node_idx"] == 2:
                out_off = t.extra["ext_offsets"]["out"]
                self.assertFalse(
                    tin_lo <= out_off < tin_hi,
                    f"SiLU strip write offset {out_off} aliases Conv2D input T_in=[{tin_lo},{tin_hi})!",
                )

        tile_op_lists = [emit_kernel(t) for t in sched.tiles]
        spliced = schedule_tiles(tile_op_lists, sched.tiles, append_halt=True)
        opt_ops = optimize_csrs(spliced, self.isa)
        prog = assemble_ops(opt_ops, self.isa, subgraph_id=sg.subgraph_id, iter1_p1_only=False)
        npub_blob = pack_npub(
            prog.to_bytes(),
            wgt_bytes=wgt_layout.wgt_bytes,
            const_bytes=wgt_layout.const_bytes,
            isa_major=self.isa.isa_version["major"],
            isa_minor=self.isa.isa_version["minor"],
            req_cap_mask=(1 << CSU_CAP_BITS["INT8"]),
            arena_size=sched_arena,
            kv_size=0,
        )
        _, cmd, wgt, const_b = unpack_npub(npub_blob)
        y_ref = eval_graph_int8(gir, ds, {"X_in": x_q})["Y_out"]

        base = 0x0001_0000_0000
        mem = PvMemoryModel()
        mem.write_bytes(base, cmd)
        mem.write_bytes(base + 0x10_0000, wgt)
        mem.write_bytes(base + 0x20_0000, bytes(max(64, sched_arena)))
        mem.write_bytes(base + 0x40_0000, bytes(v & 0xFF for v in x_q))
        mem.write_bytes(base + 0x50_0000, bytes([0xEE] * (h * w * c)))
        mem.write_bytes(base + 0x60_0000, const_b if const_b else bytes(64))
        res = PVModel().run_job(
            mem,
            base,
            len(cmd),
            [base + 0x10_0000, base + 0x20_0000, 0, 0, base + 0x40_0000, base + 0x50_0000, base + 0x60_0000, 0],
        )
        self.assertEqual(res.status, NPU_OK)
        self.assertEqual(mem.read_bytes(base + 0x50_0000, h * w * c), bytes(v & 0xFF for v in y_ref))


if __name__ == "__main__":
    unittest.main()
