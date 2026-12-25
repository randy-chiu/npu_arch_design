#!/usr/bin/env python3
"""Unit tests for Frozen G1/SW-ECO-01..03 Software Contracts (GraphIR, TileSpec, EventBudget, .npub).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md, sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §4.2, §4.3, §4.4, §5.1, §6.1, §6.2.2
Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/op_contract.py, sw/compiler/ir/machine_ir.py, sw/compiler/ir/npub_format.py

Maps to 3.2 Appendix B Table B-1 (TC-IR-01..10) plus SW-ECO-01..03 white-box assertions.
"""
import pathlib
import struct
import sys
import unittest
import zlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir import (
    ALL_EVENT_SLOTS,
    INSTRUCTIONS,
    NPUB_HEADER_SIZE,
    SKUS,
    TACTIC_POOL,
    BufferDemand,
    EventSlotBudget,
    FusionShardingSpec,
    GraphIR,
    InsnClass,
    KernelSegment,
    L1Slice,
    LayoutDtypeSpec,
    MachineInsn,
    MachineProgram,
    NpubHeader,
    OpFamily,
    OpNode,
    OpTrait,
    PipeCycleBreakdown,
    ResourceDemand,
    Subgraph,
    SyncAnchor,
    TacticBudget,
    TacticEnv,
    TacticPool,
    TacticProposal,
    TensorBinding,
    TensorDesc,
    TensorRoleSpec,
    TensorShapeSpec,
    TileSpec,
    is_valid_pp_xor,
    make_resource_demand,
    pack_npub,
    unpack_npub,
)


class TestIrContracts(unittest.TestCase):
    def test_isa_ssot_count(self):
        self.assertEqual(len(INSTRUCTIONS), 39)
        self.assertEqual(INSTRUCTIONS["MXU_GEMM"][0], InsnClass.MXU)

    def test_graph_ir_roundtrip(self):
        g = GraphIR(
            model_name="mlp_2layer",
            tensors={
                "x": TensorDesc("x", (16, 64), "INT8"),
                "w": TensorDesc("w", (64, 16), "INT8", is_const=True),
                "y": TensorDesc("y", (16, 16), "INT8"),
            },
            subgraphs=[
                Subgraph("sg0", "NPU", ["x", "w"], ["y"], [OpNode("fc0", "Linear", ("x", "w"), ("y",))])
            ],
        )
        g.validate()
        g2 = GraphIR.from_json(g.to_json())
        self.assertEqual(g2.model_name, "mlp_2layer")
        self.assertEqual(g2.tensors["x"].shape, (16, 64))

    def test_tilespec_validation_and_pp_xor_guard(self):
        good = TileSpec(
            op_kind="gemm_int8", m_tile=16, n_tile=64, k_tile=64, k_chunks=4,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={
                "a": L1Slice(0x0000, 32, pp_xor=0x1000),
                "b": L1Slice(0x0100, 128, pp_xor=0x1000),
                "out": L1Slice(0x0400, 32),
            },
            acc_bank_id=0, ext_base_ids={"a": 4, "b": 0, "out": 5},
        )
        good.validate()

        bad_xor = TileSpec(
            op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=64, k_chunks=2,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x1000, 32, pp_xor=0x1000)},
            acc_bank_id=0, ext_base_ids={"a": 4},
        )
        with self.assertRaises(ValueError):
            bad_xor.validate()

    def test_event_conservation_and_overflow(self):
        eb = EventSlotBudget()
        eb.record_set(1 << 0)
        eb.record_wait(1 << 0, consume=True)
        eb.verify_balanced()

        eb2 = EventSlotBudget()
        eb2.record_set(1 << 1)
        with self.assertRaises(ValueError):
            eb2.verify_balanced()

    def test_npub_pack_unpack_crc(self):
        prog = MachineProgram("sg0", [MachineInsn("HALT", InsnClass.SYS, 0x3F)])
        blob = pack_npub(prog.to_bytes(), wgt_bytes=b"\x01\x02\x03\x04", arena_size=4096)
        hdr, cmd, wgt, const = unpack_npub(blob)
        self.assertEqual(hdr.isa_major, 1)
        self.assertEqual(cmd, prog.to_bytes())
        self.assertEqual(wgt, b"\x01\x02\x03\x04")
        self.assertEqual(const, b"")

        corrupted = bytearray(blob)
        corrupted[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            unpack_npub(bytes(corrupted))


class _DummyGemmFamily(OpFamily):
    op_kind = "gemm_int8"

    def get_trait(self, op_attrs=None) -> OpTrait:
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"M": "1:1", "N": "1:1", "K": "reduce"},
            splittable_axes=("M", "N", "K"),
            reduction_axes=("K",),
            online_reduction_mode="1-pass",
            uses_acc=True,
            supported_ranks=(2,),
            role_specs=(
                TensorRoleSpec("a", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("b", "in", input_index=1, is_weight=True, l1_bg=1),
                TensorRoleSpec("bias", "in", input_index=2, is_weight=True, optional=True, l1_bg=2),
                TensorRoleSpec("res", "in", input_index=3, optional=True, l1_bg=3),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("M",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"a": "ND", "b": "FRACTAL_6D"},
            output_layout="ND",
            supported_dtypes=(("INT8", "INT8", "INT8"),),
            weight_pack_format="FRACTAL_6D",
            has_weight_packer=True,
        )

    def resources(
        self, m_tile, k_tile, n_tile, *, k_chunks=1, bias_en=False, res_add_en=False,
        per_channel=False, double_buf=False, m_valid=None, n_valid=None, relu_zp=0,
    ) -> ResourceDemand:
        a_lines = (m_tile * k_tile + 31) // 32
        b_lines = (k_tile * n_tile + 31) // 32
        o_lines = (m_tile * n_tile + 31) // 32
        return make_resource_demand(
            {
                "a": BufferDemand(a_lines, bank_group=0, double_buffered=double_buf),
                "b": BufferDemand(b_lines, bank_group=1, double_buffered=double_buf),
                "out": BufferDemand(o_lines, bank_group=2, double_buffered=False),
            },
            uses_acc=True,
            acc_banks=1,
            acc_bytes=m_tile * n_tile * 4,
            agu_slots=4 if double_buf else 2,
            event_slots=(0, 1, 2, 3) if double_buf else (0, 2, 3),
            hw_loop_levels=1 if k_chunks >= 3 else 0,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec(
            ppu_fusable_epilogues=("bias", "requant", "relu", "res_add"),
            ppu_epilogue_order=("bias", "requant", "relu", "res_add"),
            supported_sharding_modes=("DP4", "TP4_COL", "TP4_ROW"),
        )

    def emit_ops(self, spec: TileSpec):
        return [("MXU_GEMM", spec.m_tile, spec.n_tile, spec.k_tile)]


class _DummyAttentionFamily(OpFamily):
    op_kind = "flash_attn_online_softmax"

    def get_trait(self, op_attrs=None) -> OpTrait:
        return OpTrait(
            op_kind=self.op_kind,
            axis_dependencies={"B": "1:1", "H": "1:1", "S_q": "1:1", "S_kv": "reduce", "D": "1:1"},
            splittable_axes=("B", "H", "S_q", "S_kv"),
            reduction_axes=("S_kv",),
            online_reduction_mode="1-pass",
            uses_acc=True,
            supported_ranks=(4,),
            role_specs=(
                TensorRoleSpec("q", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("k", "in", input_index=1, l1_bg=1),
                TensorRoleSpec("v", "in", input_index=2, l1_bg=3),
                TensorRoleSpec("mask", "in", input_index=3, optional=True, l1_bg=2),
                TensorRoleSpec("scratch_s", "scratch", l1_bg=2),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("S_q",),
        )

    def layout_dtype(self) -> LayoutDtypeSpec:
        return LayoutDtypeSpec(
            input_layouts={"q": "BHSD", "k": "BHSD", "v": "BHSD"},
            output_layout="BHSD",
            supported_dtypes=(("FP16", "FP16", "FP16"),),
        )

    def resources(self, m_tile, k_tile, n_tile, **kwargs) -> ResourceDemand:
        return make_resource_demand(
            {"q": BufferDemand(64, 0), "k": BufferDemand(64, 1, True), "v": BufferDemand(64, 3, True), "out": BufferDemand(64, 2)},
            uses_acc=True,
            acc_banks=2,
            acc_bytes=32768,
            lut_bytes=1024,
            agu_slots=6,
            event_slots=(0, 1, 2, 3, 4, 5),
            hw_loop_levels=2,
        )

    def fusion_sharding(self) -> FusionShardingSpec:
        return FusionShardingSpec((), (), ("DP4", "TP4_HEAD"))

    def emit_ops(self, spec: TileSpec):
        return [("FLASH_ATTN",)]


class TestOpContractV2(unittest.TestCase):
    def test_2d_gemm_contract_v2_and_backward_compat(self):
        fam = _DummyGemmFamily()
        # Generalized tensor_shapes auto-derives m_total / k_total / n_total
        env = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=SKUS["GEN1_4T"],
            tensor_shapes={
                "a": TensorShapeSpec("x", (("M", 64), ("K", 128)), "INT8", "ND"),
                "b": TensorShapeSpec("w", (("K", 128), ("N", 64)), "INT8", "FRACTAL_6D"),
            },
            consumer_count_out=3,
        )
        self.assertEqual((env.m_total, env.k_total, env.n_total), (64, 128, 64))
        self.assertEqual(env.shape_key, "64x128x64")
        self.assertIsNotNone(env.budget)
        self.assertEqual(env.budget.avail_l1_bg_lines, (2048, 2048, 2048, 2048))

        # GEN2_20T SKU (l1_kb=512 -> 4096 lines/BG across 4 BGs)
        gen2_budget = TacticBudget.from_sku_params(SKUS["GEN2_20T"])
        self.assertEqual(gen2_budget.avail_l1_bg_lines, (4096, 4096, 4096, 4096))
        self.assertEqual(gen2_budget.avail_l1_total_lines, 16384)
        self.assertEqual(
            TacticBudget.from_sku_params({"L1_KB": 512}).avail_l1_bg_lines,
            (4096, 4096, 4096, 4096),
        )

        # Declarative role binding (optional bias/res omitted cleanly)
        roles = fam.bind_roles(["x_in", "w0"], ["y_out"])
        self.assertEqual(roles, {"a": "x_in", "b": "w0", "out": "y_out"})
        roles_full = fam.bind_roles(["x_in", "w0", "b0", "r0"], ["y_out"])
        self.assertEqual(roles_full, {"a": "x_in", "b": "w0", "bias": "b0", "res": "r0", "out": "y_out"})

        # resources_for_axes delegates to legacy resources() seamlessly
        dem = fam.resources_for_axes({"M": 32, "K": 64, "N": 32}, {"M": 2, "K": 2, "N": 2}, env)
        self.assertTrue(dem.fits_budget(env.budget))
        self.assertEqual(dem.acc_banks, 1)

        prop = TacticProposal(
            op_kind="gemm_int8", tactic_id="t1_default", tier=1,
            m_tile=32, k_tile=64, n_tile=32, m_chunks=2, k_chunks=2, n_chunks=2,
            loop_order="MN", inter_tile_pp=False, resources=dem,
            expected_bindings=(TensorBinding("a", "DDR"), TensorBinding("out", "L1", keep_in_l1=True)),
            pipe_cycles=PipeCycleBreakdown(128, 256, 64, 0, 0, 320),
            ddr_read_bytes=4096, est_mfu=0.62,
        )
        self.assertEqual(prop.tile_axes, {"M": 32, "K": 64, "N": 32})
        self.assertEqual(prop.chunk_axes, {"M": 2, "K": 2, "N": 2})

    def test_4d_conv2d_halo_strip_cascading(self):
        x_spec = TensorShapeSpec(
            name="conv1_in",
            dims=(("N", 1), ("H", 64), ("W", 64), ("C_in", 64)),
            dtype="INT8",
            layout="NHWC",
            halo={"H": (1, 1), "W": (1, 1)},
        )
        w_spec = TensorShapeSpec(
            name="conv1_w",
            dims=(("K_h", 3), ("K_w", 3), ("C_in", 64), ("C_out", 64)),
            dtype="INT8",
            layout="FRACTAL_CONV",
        )
        self.assertEqual(x_spec.rank, 4)
        self.assertEqual(x_spec.axis_size("H"), 64)
        self.assertEqual(x_spec.halo["H"], (1, 1))

        # Upstream Conv1 cascades 8-row strip (+2 Halo rows = 1280L) into Conv2 via pinned_inputs
        pinned_strip = L1Slice(base_line=0x0000, line_count=1280, pp_xor=0, bank_group=0)
        env = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=SKUS["GEN1_4T"],
            tensor_shapes={"x": x_spec, "w": w_spec},
            op_attrs={"stride": (1, 1), "pad": (1, 1)},
            budget=TacticBudget(avail_l1_bg_lines=(768, 2048, 2048, 2048)),
            external_tile_constraints={"H": 8},
            pinned_inputs={"x": pinned_strip},
        )
        self.assertEqual(env.m_total, 0)
        self.assertIn("x:1x64x64x64", env.shape_key)

        dem = make_resource_demand(
            {
                "x": BufferDemand(lines=1280, bank_group=0, double_buffered=False),
                "w": BufferDemand(lines=1152, bank_group=1, double_buffered=False),
                "out": BufferDemand(lines=1024, bank_group=2, double_buffered=False),
            },
            uses_acc=True, acc_banks=1, acc_bytes=16384, agu_slots=5, event_slots=(0, 1, 2, 3), hw_loop_levels=2,
        )
        # Without pinned_roles, x=1280L double-counts against avail_bg0=768 -> FAIL
        self.assertFalse(dem.fits_budget(env.budget))
        self.assertTrue(any("l1_bg0" in v for v in dem.budget_violations(env.budget)))
        # With pinned_roles=("x",), resident x is excluded from remaining BG0/total -> PASS
        self.assertTrue(dem.fits_budget(env.budget, pinned_roles=("x",)))
        self.assertEqual(dem.budget_violations(env.budget, pinned_roles=("x",)), ())

        prop = TacticProposal(
            op_kind="conv2d_im2col", tactic_id="conv_strip_h8", tier=2,
            m_tile=0, k_tile=0, n_tile=0, m_chunks=1, k_chunks=1, n_chunks=1,
            loop_order="H_STRIP", inter_tile_pp=True, resources=dem,
            expected_bindings=(
                TensorBinding("x", "L1", addr=0x0000, already_loaded=True, bank_group=0),
                TensorBinding("out", "L1", addr=0x1000, keep_in_l1=True, bank_group=2),
            ),
            pipe_cycles=PipeCycleBreakdown(200, 900, 128, 0, 0, 980),
            ddr_read_bytes=36864, est_mfu=0.71,
            tile_axes={"H": 8, "W": 64, "C_in": 64, "C_out": 64},
            chunk_axes={"H": 8, "W": 1, "C_in": 1, "C_out": 1},
            strip_axis="H",
            strip_row_stride_lines=128,
            candidate_layouts={"x": "NHWC", "out": "NHWC"},
            supported_consumer_modes=("ddr", "strip_l1"),
        )
        # TacticPool.query(filter_by_budget=True) automatically passes env.pinned_inputs keys
        pool = TacticPool()
        pool.register_fn("conv2d_im2col", "conv_strip_h8", lambda _e, _c: [prop], tier=2)
        self.assertEqual([p.tactic_id for p in pool.query("conv2d_im2col", env, filter_by_budget=True)], ["conv_strip_h8"])
        self.assertEqual(prop.strip_axis, "H")
        self.assertEqual(prop.strip_row_stride_lines, 128)
        self.assertEqual(prop.tile_axes["H"], 8)

    def test_3d_2pass_online_softmax_and_sync_anchors(self):
        x_spec = TensorShapeSpec("logits", (("B", 1), ("S", 2048), ("D", 4096)), "FP16", "ND")
        trait = OpTrait(
            op_kind="softmax_fp16",
            axis_dependencies={"B": "1:1", "S": "1:1", "D": "reduce"},
            splittable_axes=("B", "S", "D"),
            reduction_axes=("D",),
            online_reduction_mode="2-pass",
            uses_acc=False,
            supported_ranks=(2, 3),
            role_specs=(
                TensorRoleSpec("x", "in", input_index=0, l1_bg=0),
                TensorRoleSpec("scratch_ml", "scratch", l1_bg=2),
                TensorRoleSpec("out", "out", input_index=0, l1_bg=2),
            ),
            cascadable_strip_axes=("S",),
        )
        self.assertEqual(trait.online_reduction_mode, "2-pass")
        self.assertFalse(trait.uses_acc)

        # D=4096 FP16 tiled into d_tile=512 (d_chunks=8) across 2-Pass online reduction
        dem = make_resource_demand(
            {
                "x": BufferDemand(lines=512, bank_group=0, double_buffered=True),
                "scratch_ml": BufferDemand(lines=4, bank_group=2, double_buffered=False),
                "out": BufferDemand(lines=512, bank_group=2, double_buffered=False),
            },
            uses_acc=False, acc_banks=0, acc_bytes=0, lut_bytes=1024,
            agu_slots=4, event_slots=(5, 13), hw_loop_levels=2,
        )
        env = TacticEnv(sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"], tensor_shapes={"x": x_spec})
        self.assertTrue(dem.fits_budget(env.budget))

        seg = KernelSegment(
            ops=("LOOP_BEGIN", "TMA_LOAD_2D", "VEC_REDUCE", "VEC_SFU", "LOOP_END", "TMA_STORE_2D"),
            anchors=(
                SyncAnchor("l1_read_start", "VEC", "x", op_index=2, loop_depth=1),
                SyncAnchor("l1_read_end", "VEC", "x", op_index=3, loop_depth=1),
                SyncAnchor("l1_write_start", "VEC", "out", op_index=3, loop_depth=1),
                SyncAnchor("l1_write_end", "VEC", "out", op_index=4, loop_depth=1),
            ),
            used_events=(5, 13),
        )
        seg.validate()
        self.assertEqual(len(seg.anchors_for_role("out", "l1_write_end")), 1)

        with self.assertRaises(ValueError):
            SyncAnchor("invalid_kind", "VEC", "x", op_index=0).validate()
        with self.assertRaises(ValueError):
            SyncAnchor("l1_read_start", "INVALID_PIPE", "x", op_index=0).validate()
        SyncAnchor("l1_read_start", "CTRL", "x", op_index=0).validate()
        with self.assertRaises(ValueError):
            KernelSegment(ops=(), anchors=(SyncAnchor("l1_read_start", "VEC", "x", op_index=0),)).validate()
        with self.assertRaises(ValueError):
            KernelSegment(ops=("OP0",), anchors=(SyncAnchor("l1_read_start", "VEC", "x", op_index=1),)).validate()
        with self.assertRaises(ValueError):
            KernelSegment(ops=("OP0",), anchors=(SyncAnchor("l1_read_start", "VEC", "x", op_index=5),)).validate()
        with self.assertRaises(ValueError):
            KernelSegment(ops=("OP0",), used_events=(16,)).validate()

    def test_attention_multi_role_and_shared_l1_multi_consumer(self):
        attn = _DummyAttentionFamily()
        roles = attn.bind_roles(["q_t", "k_t", "v_t", "causal_mask"], ["attn_out"])
        self.assertEqual(roles, {"q": "q_t", "k": "k_t", "v": "v_t", "mask": "causal_mask", "out": "attn_out"})

        # Missing required input 'v' must raise ValueError
        with self.assertRaises(ValueError):
            attn.bind_roles(["q_t", "k_t"], ["attn_out"])

        # X -> {Q, K, V} multi-consumer shared L1
        env_x = TacticEnv(
            sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"],
            m_total=64, k_total=128, n_total=128, consumer_count_out=3,
        )
        self.assertEqual(env_x.consumer_count_out, 3)

    def test_resource_demand_fits_budget_rejects_all_overflows(self):
        base_budget = TacticBudget(
            avail_l1_bg_lines=(1024, 1024, 1024, 1024),
            avail_acc_banks=1,
            avail_lut_bytes=2048,
            avail_agu_slots=6,
            avail_hw_loop_levels=2,
            avail_event_slots=(0, 1, 2, 3, 4, 5, 13),
        )
        ok_dem = make_resource_demand(
            {"a": BufferDemand(256, 0, True), "b": BufferDemand(256, 1, True)},
            uses_acc=True, acc_banks=1, acc_bytes=16384, lut_bytes=1024,
            agu_slots=4, event_slots=(0, 1, 2, 3), hw_loop_levels=2,
        )
        self.assertTrue(ok_dem.fits_budget(base_budget))

        # 1. L1 per-BG overflow (BG0 needs pp_span(600)=2048 > 1024)
        bad_bg = make_resource_demand(
            {"a": BufferDemand(600, 0, True)},
            uses_acc=False, acc_banks=0, acc_bytes=0,
        )
        self.assertFalse(bad_bg.fits_budget(base_budget))
        self.assertTrue(any("l1_bg0" in v for v in bad_bg.budget_violations(base_budget)))

        # 2. ACC banks overflow (FlashAttention needs 2 > 1)
        bad_acc = make_resource_demand(
            {"q": BufferDemand(64, 0)}, uses_acc=True, acc_banks=2, acc_bytes=32768,
        )
        self.assertFalse(bad_acc.fits_budget(base_budget))
        self.assertTrue(any("acc_banks" in v for v in bad_acc.budget_violations(base_budget)))

        # 2b. ACC bytes overflow (acc_banks=1 fits, but acc_bytes=20480 > 1 * 16KB when uses_acc=True)
        bad_acc_bytes = make_resource_demand(
            {"q": BufferDemand(64, 0)}, uses_acc=True, acc_banks=1, acc_bytes=20480,
        )
        self.assertFalse(bad_acc_bytes.fits_budget(base_budget))
        self.assertTrue(any("acc_bytes" in v for v in bad_acc_bytes.budget_violations(base_budget)))

        # 3. LUT bytes overflow (4096 > 2048)
        bad_lut = make_resource_demand(
            {"x": BufferDemand(64, 0)}, uses_acc=False, acc_banks=0, acc_bytes=0, lut_bytes=4096,
        )
        self.assertFalse(bad_lut.fits_budget(base_budget))
        self.assertTrue(any("lut_bytes" in v for v in bad_lut.budget_violations(base_budget)))

        # 4. AGU slots overflow (7 > 6)
        bad_agu = make_resource_demand(
            {"x": BufferDemand(64, 0)}, uses_acc=False, acc_banks=0, acc_bytes=0, agu_slots=7,
        )
        self.assertFalse(bad_agu.fits_budget(base_budget))
        self.assertTrue(any("agu_slots" in v for v in bad_agu.budget_violations(base_budget)))

        # 5. HW loop nesting overflow (3 > 2)
        bad_loop = make_resource_demand(
            {"x": BufferDemand(64, 0)}, uses_acc=False, acc_banks=0, acc_bytes=0, hw_loop_levels=3,
        )
        self.assertFalse(bad_loop.fits_budget(base_budget))
        self.assertTrue(any("hw_loop_levels" in v for v in bad_loop.budget_violations(base_budget)))

        # 6. Event slot reserved for 3.2c cross-op stitching (slot 6 disallowed)
        bad_evt = make_resource_demand(
            {"x": BufferDemand(64, 0)}, uses_acc=False, acc_banks=0, acc_bytes=0, event_slots=(0, 6),
        )
        self.assertFalse(bad_evt.fits_budget(base_budget))
        self.assertTrue(any("event_slots" in v for v in bad_evt.budget_violations(base_budget)))

        # 7. TacticPool.query(filter_by_budget=True) automatically filters infeasible proposals
        pool = TacticPool()
        pool.register_fn(
            "demo_op", "too_big",
            lambda e, _c: [TacticProposal("demo_op", "too_big", 2, 16, 16, 16, 1, 1, 1, "MN", False, bad_acc, (), PipeCycleBreakdown(1, 1, 1, 0, 0, 10), 64, 0.9)],
        )
        pool.register_fn(
            "demo_op", "fits",
            lambda e, _c: [TacticProposal("demo_op", "fits", 1, 16, 16, 16, 1, 1, 1, "MN", False, ok_dem, (), PipeCycleBreakdown(1, 1, 1, 0, 0, 20), 64, 0.5)],
            tier=1,
        )
        env = TacticEnv(sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"], m_total=16, k_total=16, n_total=16, budget=base_budget)
        filtered = pool.query("demo_op", env, filter_by_budget=True)
        self.assertEqual([p.tactic_id for p in filtered], ["fits"])

        # 8. OpFamily.query_tactics forwards filter_by_budget to TACTIC_POOL.query
        fam = _DummyGemmFamily()
        TACTIC_POOL.register_fn(
            fam.op_kind, "__test_too_big",
            lambda e, _c: [TacticProposal(fam.op_kind, "__test_too_big", 2, 16, 16, 16, 1, 1, 1, "MN", False, bad_acc, (), PipeCycleBreakdown(1, 1, 1, 0, 0, 10), 64, 0.9)],
        )
        TACTIC_POOL.register_fn(
            fam.op_kind, "__test_fits",
            lambda e, _c: [TacticProposal(fam.op_kind, "__test_fits", 1, 16, 16, 16, 1, 1, 1, "MN", False, ok_dem, (), PipeCycleBreakdown(1, 1, 1, 0, 0, 20), 64, 0.5)],
            tier=1,
        )
        try:
            unfiltered_ids = [p.tactic_id for p in fam.query_tactics(env, filter_by_budget=False)]
            filtered_ids = [p.tactic_id for p in fam.query_tactics(env, filter_by_budget=True)]
            self.assertIn("__test_too_big", unfiltered_ids)
            self.assertIn("__test_fits", unfiltered_ids)
            self.assertNotIn("__test_too_big", filtered_ids)
            self.assertIn("__test_fits", filtered_ids)
        finally:
            TACTIC_POOL.unregister(fam.op_kind, "__test_too_big")
            TACTIC_POOL.unregister(fam.op_kind, "__test_fits")


class TestSwEcoContracts(unittest.TestCase):
    def test_sw_eco01_intra_event_count_16_slots_and_legacy_compat(self):
        # Default TacticBudget unlocks all 16 hardware event slots
        default_budget = TacticBudget()
        self.assertEqual(default_budget.max_intra_events, 16)
        self.assertEqual(default_budget.avail_event_slots, ALL_EVENT_SLOTS)
        self.assertEqual(default_budget.avail_event_slots, tuple(range(16)))
        sku_budget = TacticBudget.from_sku_params(SKUS["GEN1_4T"])
        self.assertEqual(sku_budget.max_intra_events, 16)
        self.assertEqual(sku_budget.avail_event_slots, tuple(range(16)))

        base_bufs = {"a": BufferDemand(16, 0), "out": BufferDemand(16, 2)}

        # Virtual local_evt(0..15): intra_event_count=16 fits full 16-slot budget
        d16 = make_resource_demand(
            base_bufs, uses_acc=False, acc_banks=0, acc_bytes=0, intra_event_count=16,
        )
        self.assertEqual(d16.intra_event_count, 16)
        self.assertTrue(d16.fits_budget(default_budget))

        # intra_event_count=17 overflows 16-slot limit
        d17 = make_resource_demand(
            base_bufs, uses_acc=False, acc_banks=0, acc_bytes=0, intra_event_count=17,
        )
        self.assertFalse(d17.fits_budget(default_budget))
        self.assertTrue(any("intra_event_count" in v for v in d17.budget_violations(default_budget)))

        # Narrowed max_intra_events budget also rejects excess concurrent count
        tight_evt_budget = TacticBudget(max_intra_events=8)
        d9 = make_resource_demand(
            base_bufs, uses_acc=False, acc_banks=0, acc_bytes=0, intra_event_count=9,
        )
        self.assertFalse(d9.fits_budget(tight_evt_budget))
        self.assertTrue(any("intra_event_count" in v for v in d9.budget_violations(tight_evt_budget)))

        # Backward compat: omitting intra_event_count auto-derives len(used_events) / len(event_slots)
        d_legacy_used = make_resource_demand(
            base_bufs, uses_acc=False, acc_banks=0, acc_bytes=0, used_events=(0, 1, 2, 15),
        )
        self.assertEqual(d_legacy_used.intra_event_count, 4)
        self.assertEqual(d_legacy_used.used_events, (0, 1, 2, 15))
        self.assertEqual(d_legacy_used.event_slots, (0, 1, 2, 15))
        self.assertTrue(d_legacy_used.fits_budget(default_budget))

        # Explicit legacy restricted avail_event_slots still rejects slot 15 (TC-32B-26 compat)
        legacy_budget = TacticBudget(avail_event_slots=(0, 1, 2, 3, 4, 5, 13))
        self.assertFalse(d_legacy_used.fits_budget(legacy_budget))
        self.assertTrue(any("event_slots" in v for v in d_legacy_used.budget_violations(legacy_budget)))

        # KernelSegment: supports virtual intra_event_count <= 16 and legacy used_events derivation
        seg_virt = KernelSegment(ops=("OP0",), intra_event_count=16)
        seg_virt.validate()
        self.assertEqual(seg_virt.intra_event_count, 16)
        with self.assertRaises(ValueError):
            KernelSegment(ops=("OP0",), intra_event_count=17).validate()
        seg_legacy = KernelSegment(ops=("OP0",), used_events=(5, 13))
        seg_legacy.validate()
        self.assertEqual(seg_legacy.intra_event_count, 2)

    def test_sw_eco02_pp_xor_necessary_sufficient_and_cross_bg_budget(self):
        # 1. Counterexample (a=0, L=5, b=4, pp_xor=2): old endpoint check missed internal aliasing
        self.assertFalse(is_valid_pp_xor(0, 5, 2))
        bad_internal = L1Slice(base_line=0, line_count=5, pp_xor=2, bank_group=0)
        with self.assertRaises(ValueError):
            bad_internal.ranges()
        bad_tile = TileSpec(
            op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=16, k_chunks=2,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": bad_internal}, acc_bank_id=0, ext_base_ids={"a": 4},
        )
        with self.assertRaises(ValueError):
            bad_tile.validate()

        # Counterexample (a=2, L=3, b=4, pp_xor=4): carry wraparound aliases 0
        self.assertFalse(is_valid_pp_xor(2, 3, 4))
        with self.assertRaises(ValueError):
            L1Slice(base_line=2, line_count=3, pp_xor=4, bank_group=0).ranges()

        # 2. Allocation-layer canonical order rejects reversed ping/pong, while AGU consumer allows 180-deg phase
        self.assertFalse(is_valid_pp_xor(0x1000, 32, 0x1000, require_canonical=True))
        self.assertTrue(is_valid_pp_xor(0x1000, 32, 0x1000, require_canonical=False))
        self.assertFalse(is_valid_pp_xor(0x1000, 16, 0x1800, require_canonical=True))
        self.assertTrue(is_valid_pp_xor(0x1000, 16, 0x1800, require_canonical=False))
        with self.assertRaises(ValueError):
            L1Slice(base_line=0x1000, line_count=16, pp_xor=0x1800, bank_group=2, pong_bank_group=1).ranges()

        # 3. All 6 cross-BG pairs on 256 KB L1 (including non-zero offset & full 64 KB) pass cleanly
        cross_bg_256k = [
            (0x0000, 2048, 0x0800, 0, 1, (0x0000, 0x0800), (0x0800, 0x1000)),  # BG0 <-> BG1
            (0x0000, 2048, 0x1000, 0, 2, (0x0000, 0x0800), (0x1000, 0x1800)),  # BG0 <-> BG2
            (0x0000, 2048, 0x1800, 0, 3, (0x0000, 0x0800), (0x1800, 0x2000)),  # BG0 <-> BG3
            (0x0800, 2048, 0x1800, 1, 2, (0x0800, 0x1000), (0x1000, 0x1800)),  # BG1 <-> BG2 (full 64KB)
            (0x0810, 16,   0x1800, 1, 2, (0x0810, 0x0820), (0x1010, 0x1020)),  # BG1 <-> BG2 (non-zero off)
            (0x0800, 2048, 0x1000, 1, 3, (0x0800, 0x1000), (0x1800, 0x2000)),  # BG1 <-> BG3 (OPT-I2-L1-XBG)
            (0x1000, 2048, 0x0800, 2, 3, (0x1000, 0x1800), (0x1800, 0x2000)),  # BG2 <-> BG3
        ]
        for base, cnt, xor_mask, bg0, bg1, exp_ping, exp_pong in cross_bg_256k:
            sl = L1Slice(base_line=base, line_count=cnt, pp_xor=xor_mask, bank_group=bg0, pong_bank_group=bg1)
            self.assertEqual(sl.ranges(), [exp_ping, exp_pong])
            spec = TileSpec(
                op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=64, k_chunks=2,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={"b": sl}, acc_bank_id=0, ext_base_ids={"b": 0},
            )
            spec.validate(l1_max_lines=8192)

        # 512 KB GEN2 cross-BG full 128 KB BG1 <-> BG2 pair
        sl_512k = L1Slice(base_line=0x1000, line_count=4096, pp_xor=0x3000, bank_group=1, pong_bank_group=2)
        self.assertEqual(sl_512k.ranges(), [(0x1000, 0x2000), (0x2000, 0x3000)])
        TileSpec(
            op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=64, k_chunks=2,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"b": sl_512k}, acc_bank_id=0, ext_base_ids={"b": 0},
        ).validate(l1_max_lines=16384)

        # Out-of-bounds Pong slot (> l1_max_lines) must be rejected
        oob_pong = L1Slice(base_line=0x0800, line_count=2048, pp_xor=0x2000, bank_group=1)
        with self.assertRaises(ValueError):
            TileSpec(
                op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=64, k_chunks=2,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={"b": oob_pong}, acc_bank_id=0, ext_base_ids={"b": 0},
            ).validate(l1_max_lines=8192)

        # 4. BufferDemand.pong_bank_group eliminates false OOM by splitting Ping/Pong across two BGs
        budget_256k = TacticBudget.from_sku_params(SKUS["GEN1_4T"])
        same_bg_big = make_resource_demand(
            {"b": BufferDemand(lines=1536, bank_group=1, double_buffered=True)},
            uses_acc=True, acc_banks=1, acc_bytes=16384,
        )
        self.assertEqual(same_bg_big.l1_bg_lines, (0, 4096, 0, 0))
        self.assertFalse(same_bg_big.fits_budget(budget_256k))

        cross_bg_big = make_resource_demand(
            {"b": BufferDemand(lines=1536, bank_group=1, double_buffered=True, pong_bank_group=3)},
            uses_acc=True, acc_banks=1, acc_bytes=16384,
        )
        self.assertEqual(cross_bg_big.l1_bg_lines, (0, 1536, 0, 1536))
        self.assertEqual(cross_bg_big.l1_total_lines, 3072)
        self.assertTrue(cross_bg_big.fits_budget(budget_256k))

        # Tightening BG3 below 1536 triggers l1_bg3 violation; pinning 'b' deducts both BG1 and BG3
        tight_bg3 = TacticBudget(avail_l1_bg_lines=(2048, 2048, 2048, 1024))
        self.assertFalse(cross_bg_big.fits_budget(tight_bg3))
        self.assertTrue(any("l1_bg3" in v for v in cross_bg_big.budget_violations(tight_bg3)))
        self.assertTrue(cross_bg_big.fits_budget(tight_bg3, pinned_roles=("b",)))

        # 5. BufferDemand rejects negative/out-of-range pong_bank_group & single-slot accounting when double_buffered=False
        with self.assertRaises(ValueError):
            BufferDemand(lines=64, bank_group=1, double_buffered=True, pong_bank_group=-1)
        with self.assertRaises(ValueError):
            BufferDemand(lines=64, bank_group=1, double_buffered=True, pong_bank_group=4)

        single_slot_with_pong = make_resource_demand(
            {"b": BufferDemand(lines=256, bank_group=1, double_buffered=False, pong_bank_group=3)},
            uses_acc=False, acc_banks=0, acc_bytes=0,
        )
        self.assertEqual(single_slot_with_pong.l1_bg_lines, (0, 256, 0, 0))
        self.assertEqual(single_slot_with_pong.l1_total_lines, 256)

        # 6. TileSpec.validate checks pong_bank_group consistency when pong_bank_group != -1
        for bad_sl in (
            L1Slice(base_line=0x0800, line_count=64, pp_xor=0, bank_group=1, pong_bank_group=3),
            L1Slice(base_line=0x0800, line_count=64, pp_xor=0x1000, bank_group=1, pong_bank_group=-2),
            L1Slice(base_line=0x0800, line_count=64, pp_xor=0x1000, bank_group=1, pong_bank_group=4),
            L1Slice(base_line=0x0800, line_count=64, pp_xor=0x1000, bank_group=1, pong_bank_group=2),
        ):
            with self.assertRaises(ValueError):
                TileSpec(
                    op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=64, k_chunks=2,
                    act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                    l1_bufs={"b": bad_sl}, acc_bank_id=0, ext_base_ids={"b": 0},
                ).validate(l1_max_lines=8192)

        # 7. ResourceDemand.budget_violations uses max(intra_event_count, len(set(event_slots)))
        under_declared = make_resource_demand(
            {"a": BufferDemand(16, 0)},
            uses_acc=False, acc_banks=0, acc_bytes=0,
            intra_event_count=2, event_slots=(0, 1, 2, 3),
        )
        self.assertFalse(under_declared.fits_budget(TacticBudget(max_intra_events=3)))
        self.assertTrue(
            any("intra_event_count: 4 > 3" in v for v in under_declared.budget_violations(TacticBudget(max_intra_events=3)))
        )

    def test_sw_eco03_act_zp_separation_and_npub_ext_io_fence(self):
        # 1. TacticEnv & TileSpec top-level act_zp default=0 and separation from relu_zp
        env_default = TacticEnv(sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"], m_total=16, k_total=64, n_total=64)
        self.assertEqual((env_default.act_zp, env_default.relu_zp), (0, 0))

        env_sep = TacticEnv(
            sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"],
            m_total=13, k_total=75, n_total=25, act_zp=-12, relu_zp=5,
        )
        self.assertEqual(env_sep.act_zp, -12)
        self.assertEqual(env_sep.relu_zp, 5)

        spec_default = TileSpec(
            op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=64, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0, 32)}, acc_bank_id=0, ext_base_ids={"a": 4},
        )
        self.assertEqual(spec_default.act_zp, 0)
        spec_default.validate()

        spec_top = TileSpec(
            op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=64, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0, 32)}, acc_bank_id=0, ext_base_ids={"a": 4},
            act_zp=-12,
        )
        self.assertEqual(spec_top.act_zp, -12)
        spec_top.validate()

        # Backward compat: extra["act_zp"] populates top-level act_zp when omitted
        spec_extra = TileSpec(
            op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=64, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0, 32)}, acc_bank_id=0, ext_base_ids={"a": 4},
            extra={"act_zp": -7},
        )
        self.assertEqual(spec_extra.act_zp, -7)
        spec_extra.validate()

        # Out-of-range act_zp (>255 or <-128) rejected by TacticEnv.__post_init__ & TileSpec.validate()
        TacticEnv(sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"], m_total=16, k_total=64, n_total=64, act_zp=-128)
        TacticEnv(sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"], m_total=16, k_total=64, n_total=64, act_zp=255)
        for bad_zp in (-129, 256):
            with self.assertRaises(ValueError):
                TacticEnv(
                    sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"],
                    m_total=16, k_total=64, n_total=64, act_zp=bad_zp,
                )
        with self.assertRaises(ValueError):
            TileSpec(
                op_kind="gemm_int8", m_tile=16, n_tile=16, k_tile=64, k_chunks=1,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={"a": L1Slice(0, 32)}, acc_bank_id=0, ext_base_ids={"a": 4},
                act_zp=256,
            ).validate()

        # 2. NpubHeader 128B <4sHHQQQQQQQQQII3Q16s: 3.2c §6.3 Step 5 exact golden CRC32 verification
        cmd_4 = b"".join(
            w.to_bytes(8, "little")
            for w in (
                0x6020_C800_0200_0100,
                0x2028_0000_1000_4001,
                0x014A_1000_0000_0000,
                0x0FC1_0000_0000_0000,
            )
        )
        wgt_140 = bytes(range(140))

        # Target SW-ECO-03 blob with ext_io_min_bytes=(384, 256, 0)
        blob_eco = pack_npub(
            cmd_4, wgt_bytes=wgt_140, const_bytes=b"",
            arena_size=1024, ext_io_min_bytes=(384, 256, 0),
        )
        self.assertEqual(len(blob_eco), 384)
        self.assertEqual(struct.unpack_from("<3Q", blob_eco, 0x58), (384, 256, 0))
        self.assertEqual(blob_eco[0x70:0x80], b"\x00" * 16)

        hdr_eco, u_cmd, u_wgt, u_const = unpack_npub(blob_eco)
        self.assertEqual((u_cmd, u_wgt, u_const), (cmd_4, wgt_140, b""))
        self.assertEqual(hdr_eco.ext_io_min_bytes, (384, 256, 0))
        self.assertEqual(hdr_eco.payload_crc32, 0x3DFEFBDC)
        self.assertEqual(hdr_eco.header_crc32, 0x63D2F3DE)

        # Legacy compatible blob (default ext_io_min_bytes=(0,0,0)) matches legacy CRC32 bit-for-bit
        blob_legacy = pack_npub(cmd_4, wgt_bytes=wgt_140, const_bytes=b"", arena_size=1024)
        self.assertEqual(blob_legacy[0x58:0x80], b"\x00" * 40)
        hdr_leg, _, _, _ = unpack_npub(blob_legacy)
        self.assertEqual(hdr_leg.ext_io_min_bytes, (0, 0, 0))
        self.assertEqual(hdr_leg.payload_crc32, 0x3DFEFBDC)
        self.assertEqual(hdr_leg.header_crc32, 0xE9401652)

        # Tampering with ext_io_min_bytes (0x58-0x6F) or reserved (0x70-0x7F) fails header CRC32
        tampered_fence = bytearray(blob_eco)
        tampered_fence[0x58] ^= 0x01
        with self.assertRaisesRegex(ValueError, "header CRC32 mismatch"):
            unpack_npub(bytes(tampered_fence))

        tampered_rsvd = bytearray(blob_eco)
        tampered_rsvd[0x7F] ^= 0x01
        with self.assertRaisesRegex(ValueError, "header CRC32 mismatch"):
            unpack_npub(bytes(tampered_rsvd))

        # Invalid ext_io_min_bytes shapes/values rejected
        with self.assertRaises(ValueError):
            pack_npub(cmd_4, ext_io_min_bytes=(384, 256))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            pack_npub(cmd_4, ext_io_min_bytes=(-1, 0, 0))


if __name__ == "__main__":
    unittest.main()
