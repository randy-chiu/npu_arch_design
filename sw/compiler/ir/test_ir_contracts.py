#!/usr/bin/env python3
"""Unit tests for Frozen G1/SW-ECO-01..03/Phase 2A-2 Software Contracts (shape_key, GraphIR, TileSpec/L1Plan, EventBudget, .npub).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md, sw/compiler/docs/3.2c_codegen_npub_lld.md, sw/kernels/docs/p1_kernels_lld.md
Sections: §4.2, §4.3, §4.4, §4.5, §4.6, §5.1, §5.3, §5.4.1, §6.1, §6.2.2
Contracts: sw/common/shape_key.py, sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/op_contract.py, sw/compiler/ir/machine_ir.py, sw/compiler/ir/npub_format.py, sw/runtime/include/npu_hal.h

Maps to 3.2 Appendix B Table B-1 (TC-IR-01..10) plus SW-ECO-01..03 & Phase 2A-2 white-box assertions.
"""
import pathlib
import struct
import sys
import tempfile
import unittest
import zlib
from types import SimpleNamespace

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from sw.common.shape_key import (
    CANONICAL_OP_KINDS,
    canonical_op_kind,
    canonical_shape_key,
    compute_canonical_jsonc_sha256,
    strip_jsonc_comments,
)
from sw.compiler.ir import (
    ALL_EVENT_SLOTS,
    CAP_FP16,
    CAP_IM2COL,
    CAP_INT8,
    INSTRUCTIONS,
    ITER1_ACTIVE_INSNS,
    LUT_ENTRY_BYTES,
    LUT_SRAM_BASE,
    NPUB_HEADER_SIZE,
    PHASE2A2_ACTIVE_INSNS,
    PHASE2A2_CAP_MASK,
    PHASE2A2_DELTA_INSNS,
    PHASE2A2_HW_CAP_MASK,
    SKUS,
    TACTIC_POOL,
    TMA_LD_AUX_CSRS,
    BufferAlloc,
    BufferDemand,
    CsrId,
    DType,
    EventSlotBudget,
    FusionShardingSpec,
    GraphIR,
    InsnClass,
    KernelSegment,
    L1Plan,
    L1Slice,
    LayoutDtypeSpec,
    LutSyncEdge,
    MachineInsn,
    MachineProgram,
    NpubHeader,
    OpFamily,
    OpNode,
    OpTrait,
    PipeCycleBreakdown,
    ResourceDemand,
    ScheduleIR,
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
    lut_bank_base_line,
    make_resource_demand,
    pack_ext_base5_outputs,
    pack_lut_const_blob,
    pack_npub,
    unpack_npub,
    validate_const_blob_lut_fence,
    validate_req_cap_mask,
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


class TestShapeKeyAndJsoncSha256(unittest.TestCase):
    def test_canonical_op_kind_all_families_and_aliases(self):
        self.assertEqual(len(CANONICAL_OP_KINDS), 10)
        for kind in CANONICAL_OP_KINDS:
            self.assertEqual(canonical_op_kind(kind), kind)
            self.assertEqual(canonical_op_kind(f"  {kind.upper()}  "), kind)

        alias_cases = {
            "gemm": "gemm_int8",
            "conv2d": "conv2d_int8",
            "Conv2D": "conv2d_int8",
            "dwconv": "dwconv_int8",
            "maxpool2d": "maxpool2d_int8",
            "resize": "resize_int8",
            "vec_sfu_lut": "silu_lut_int8",
            "silu_lut": "silu_lut_int8",
            "lut_act_int8": "silu_lut_int8",
            "concat": "concat_int8",
            "bias_add": "bias_add_int8",
            "relu": "relu_int8",
            "residual_add": "residual_add_int8",
        }
        for alias, expected in alias_cases.items():
            self.assertEqual(canonical_op_kind(alias), expected)

        for bad in ("", "   ", None, 123, True):
            with self.assertRaises(ValueError):
                canonical_op_kind(bad)  # type: ignore[arg-type]

    def test_canonical_shape_key_all_grammars_positive(self):
        # 1. gemm_int8
        self.assertEqual(
            canonical_shape_key("gemm_int8", {"M": 64, "K": 192, "N": 192}),
            "64x192x192",
        )
        self.assertEqual(
            canonical_shape_key("gemm", {"M": 64, "K": 192, "N": 192, "out_dtype": "FP16"}),
            "64x192x192_dt=i8_i8_f16",
        )
        self.assertEqual(
            canonical_shape_key("gemm_int8", {"M": 16, "K": 64, "N": 64, "act_dtype": "UINT8"}),
            "16x64x64_dt=u8_i8_i8",
        )

        # 2. conv2d_int8 (symmetric, asymmetric pads/strides, dilation, FP16 out)
        self.assertEqual(
            canonical_shape_key(
                "conv2d",
                {"N": 1, "H": 80, "W": 80, "C": 128, "kernel_hw": (3, 3), "OC": 128, "strides": 1, "pads": 1},
            ),
            "1x80x80x128_k3x3_oc128_s1_p1",
        )
        self.assertEqual(
            canonical_shape_key(
                "conv2d_int8",
                {
                    "N": 1, "H": 80, "W": 80, "C": 128,
                    "kernel_hw": (3, 3), "OC": 128,
                    "strides": (1, 2), "pads": (1, 0, 1, 0), "dilations": 2,
                },
            ),
            "1x80x80x128_k3x3_oc128_s1x2_p1x0x1x0_d2",
        )
        self.assertEqual(
            canonical_shape_key(
                "conv2d_int8",
                {
                    "nhwc": (1, 40, 40, 256),
                    "kernel_hw": (1, 1), "OC": 64,
                    "strides": (1, 1), "pads": (0, 0, 0, 0), "dilations": (1, 2),
                    "out_dtype": "FP16",
                },
            ),
            "1x40x40x256_k1x1_oc64_s1_p0_d1x2_dt=i8_i8_f16",
        )

        # 3. dwconv_int8
        self.assertEqual(
            canonical_shape_key(
                "dwconv",
                {"N": 1, "H": 80, "W": 80, "C": 128, "groups": 128, "kernel_hw": (3, 3), "strides": 1, "pads": 1},
            ),
            "1x80x80x128_k3x3_s1_p1",
        )
        self.assertEqual(
            canonical_shape_key(
                "dwconv_int8",
                {
                    "N": 1, "H": 16, "W": 16, "C": 32,
                    "kernel_hw": (3, 3), "strides": (2, 1), "pads": (1, 0, 0, 1), "out_dtype": "INT32",
                },
            ),
            "1x16x16x32_k3x3_s2x1_p1x0x0x1_dt=i8_i8_i32",
        )

        # 4. maxpool2d_int8
        self.assertEqual(
            canonical_shape_key(
                "maxpool2d",
                {"N": 1, "H": 20, "W": 20, "C": 256, "kernel_hw": (5, 5), "strides": 1, "pads": 2},
            ),
            "1x20x20x256_k5x5_s1_p2",
        )
        self.assertEqual(
            canonical_shape_key(
                "maxpool2d_int8",
                {"N": 1, "H": 20, "W": 20, "C": 256, "kernel_hw": (5, 5), "strides": 1, "pads": 2, "dtype": "UINT8"},
            ),
            "1x20x20x256_k5x5_s1_p2_dt=u8",
        )

        # 5. resize_int8
        self.assertEqual(
            canonical_shape_key(
                "resize",
                {
                    "N": 1, "IH": 20, "IW": 20, "C": 256,
                    "OH": 40, "OW": 40, "mode": "nearest", "coord_mode": "asymmetric",
                },
            ),
            "1x20x20x256_to_40x40_nearest_asymmetric",
        )
        self.assertEqual(
            canonical_shape_key(
                "resize_int8",
                {
                    "N": 1, "IH": 20, "IW": 20, "C": 256,
                    "OH": 40, "OW": 40, "mode": "bilinear", "coord_mode": "asymmetric",
                    "align_corners": 1, "dtype": "UINT8",
                },
            ),
            "1x20x20x256_to_40x40_linear_asymmetric_ac1_dt=u8",
        )
        self.assertEqual(
            canonical_shape_key(
                "resize_int8",
                {
                    "N": 1, "IH": 20, "IW": 20, "C": 256,
                    "OH": 40, "OW": 40, "mode": "linear", "coord_mode": "half_pixel",
                },
            ),
            "1x20x20x256_to_40x40_linear_half_pixel",
        )

        # 6. silu_lut_int8 (all aliases, 4D & 2D, UINT8)
        self.assertEqual(
            canonical_shape_key("vec_sfu_lut", {"N": 1, "H": 80, "W": 80, "C": 128, "func_id": "SiLU"}),
            "1x80x80x128_silu",
        )
        self.assertEqual(
            canonical_shape_key("silu_lut", {"N": 1, "H": 80, "W": 80, "C": 128, "dtype": "UINT8"}),
            "1x80x80x128_silu_dt=u8",
        )
        self.assertEqual(
            canonical_shape_key("lut_act_int8", {"M": 64, "C": 128, "func_id": "affine_requant"}),
            "64x128_affine_requant",
        )

        # 7. concat_int8 (preserves channel order)
        self.assertEqual(
            canonical_shape_key("concat", {"N": 1, "H": 20, "W": 20, "channels": [256, 256, 256, 256], "axis": 3}),
            "1x20x20_c256+256+256+256_ax3",
        )
        k_ab = canonical_shape_key("concat_int8", {"N": 1, "H": 40, "W": 40, "channels": [64, 128]})
        k_ba = canonical_shape_key("concat_int8", {"N": 1, "H": 40, "W": 40, "channels": [128, 64]})
        self.assertNotEqual(k_ab, k_ba)

        # 8. bias_add_int8 / relu_int8 / residual_add_int8 (2D & 4D)
        self.assertEqual(canonical_shape_key("bias_add_int8", {"M": 64, "N": 192}), "64x192")
        self.assertEqual(canonical_shape_key("relu_int8", {"N": 1, "H": 80, "W": 80, "C": 128}), "1x80x80x128")
        self.assertEqual(
            canonical_shape_key("residual_add_int8", {"M": 64, "N": 192, "dtype": "UINT8"}),
            "64x192_dt=u8",
        )

    def test_canonical_shape_key_rejects_bool_nonpos_and_invalid_combos(self):
        # Bool poisoning rejected across every numeric parameter
        bool_cases = [
            ("gemm_int8", {"M": True, "K": 64, "N": 64}),
            ("gemm_int8", {"M": 16, "K": False, "N": 64}),
            ("conv2d_int8", {"N": True, "H": 8, "W": 8, "C": 16, "kernel_hw": (3, 3), "OC": 16}),
            ("conv2d_int8", {"N": 1, "H": 8, "W": 8, "C": 16, "kernel_hw": (3, 3), "OC": 16, "strides": True}),
            ("conv2d_int8", {"N": 1, "H": 8, "W": 8, "C": 16, "kernel_hw": (3, 3), "OC": 16, "pads": (True, 0, 0, 0)}),
            ("conv2d_int8", {"N": 1, "H": 8, "W": 8, "C": 16, "kernel_hw": (3, 3), "OC": 16, "dilations": True}),
            ("concat_int8", {"N": 1, "H": 8, "W": 8, "channels": [True, 16], "axis": 3}),
            ("concat_int8", {"N": 1, "H": 8, "W": 8, "channels": [16, 16], "axis": True}),
            ("dwconv_int8", {"N": 1, "H": 8, "W": 8, "C": 16, "groups": True, "kernel_hw": (3, 3)}),
        ]
        for op, params in bool_cases:
            with self.assertRaises(ValueError, msg=f"Should reject bool in {op}: {params}"):
                canonical_shape_key(op, params)

        # Non-positive dims, negative pads, mismatched groups, resize mutual exclusion, bad dtype/op
        invalid_cases = [
            ("gemm_int8", {"M": 0, "K": 64, "N": 64}),
            ("gemm_int8", {"M": 16, "K": -8, "N": 64}),
            ("conv2d_int8", {"N": 1, "H": 8, "W": 8, "C": 16, "kernel_hw": (3, 3), "OC": 16, "pads": -1}),
            ("dwconv_int8", {"N": 1, "H": 8, "W": 8, "C": 16, "groups": 8, "kernel_hw": (3, 3)}),
            (
                "resize_int8",
                {"N": 1, "IH": 20, "IW": 20, "C": 16, "OH": 40, "OW": 40, "mode": "linear", "coord_mode": "half_pixel", "align_corners": 1},
            ),
            ("concat_int8", {"N": 1, "H": 8, "W": 8, "channels": [16], "axis": 3}),
            ("concat_int8", {"N": 1, "H": 8, "W": 8, "channels": [16, 16], "axis": 4}),
            ("silu_lut_int8", {"M": 16, "C": 16, "func_id": "bad func!"}),
            ("gemm_int8", {"M": 16, "K": 16, "N": 16, "out_dtype": "INVALID_DT"}),
            ("unknown_op_xyz", {"M": 16, "K": 16, "N": 16}),
        ]
        for op, params in invalid_cases:
            with self.assertRaises(ValueError, msg=f"Should reject invalid {op}: {params}"):
                canonical_shape_key(op, params)

    def test_compute_canonical_jsonc_sha256_comment_insensitive_and_string_safe(self):
        sku_sha = compute_canonical_jsonc_sha256(REPO_ROOT / "arch/configs/npu_sku_params.jsonc")
        isa_sha = compute_canonical_jsonc_sha256(REPO_ROOT / "arch/configs/npu_isa_v1.jsonc")
        for digest in (sku_sha, isa_sha):
            self.assertEqual(len(digest), 64)
            self.assertEqual(digest, digest.lower())
            int(digest, 16)
        self.assertNotEqual(sku_sha, isa_sha)

        # String literal containing // and /* must survive comment stripping intact
        stripped = strip_jsonc_comments('{\n  // header comment\n  "url": "https://a.b/*keep*/" /* trailing */\n}\n')
        self.assertIn("https://a.b/*keep*/", stripped)

        with tempfile.TemporaryDirectory() as td:
            p1 = pathlib.Path(td) / "a.jsonc"
            p2 = pathlib.Path(td) / "b.jsonc"
            p3 = pathlib.Path(td) / "c.jsonc"
            p1.write_text('// comment A\n{"b": 2, "a": 1, "note": "x//y"}\n', encoding="utf-8")
            p2.write_text('/* block\ncomment */\n{\n  "note": "x//y",\n  "a": 1,\n  "b": 2 // inline\n}\n', encoding="utf-8")
            p3.write_text('{"b": 3, "a": 1, "note": "x//y"}\n', encoding="utf-8")
            self.assertEqual(compute_canonical_jsonc_sha256(p1), compute_canonical_jsonc_sha256(p2))
            self.assertNotEqual(compute_canonical_jsonc_sha256(p1), compute_canonical_jsonc_sha256(p3))


class TestPhase2A2IrContracts(unittest.TestCase):
    def test_op_contract_4d_nhwc_lut_and_cost_cache_injection(self):
        # 1. TensorShapeSpec 4D NHWC + halo + cascadable_strip_axes
        x_nhwc = TensorShapeSpec.nhwc(
            "fmap_in", 1, 80, 80, 128, dtype="INT8", halo={"H": (1, 1), "W": (1, 1)}, cascadable_strip_axes=("H",)
        )
        self.assertTrue(x_nhwc.is_nhwc_4d)
        self.assertEqual(x_nhwc.nhwc_dims, (1, 80, 80, 128))
        self.assertEqual(x_nhwc.halo_for("H"), (1, 1))
        self.assertEqual(x_nhwc.effective_axis_size("H", tile_size=8), 10)
        self.assertEqual(x_nhwc.cascadable_strip_axes, ("H",))

        with self.assertRaises(ValueError):
            TensorShapeSpec.nhwc("bad", 1, True, 80, 128)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TensorShapeSpec.nhwc("bad_halo", 1, 80, 80, 128, halo={"H": (-1, 1)})

        # 2. BufferDemand / ResourceDemand / TacticBudget LUT tracking & resident dedup
        lut_dem = make_resource_demand(
            {"a": BufferDemand(64, bank_group=0, lut_bytes=256, lut_const_id="lut_silu_0")},
            uses_acc=False, acc_banks=0, acc_bytes=0, intra_event_count=2,
        )
        self.assertEqual(lut_dem.lut_bytes, 256)
        self.assertEqual(lut_dem.lut_const_id, "lut_silu_0")
        self.assertEqual(lut_dem.lut_const_ids, ("lut_silu_0",))

        no_lut_budget = TacticBudget(avail_lut_bytes=0, avail_lut_banks=0)
        self.assertFalse(lut_dem.fits_budget(no_lut_budget))
        resident_budget = TacticBudget(avail_lut_bytes=0, avail_lut_banks=0, resident_lut_const_ids=("lut_silu_0",))
        self.assertTrue(lut_dem.fits_budget(resident_budget))

        # 3. TacticEnv cost_cache, ca_preset, sha256, lut_bank_state & anti-poisoning in TacticPool
        class _FakeCache7:
            def __init__(self, cyc):
                self.cyc = cyc
                self.last_call = None

            def get(self, sku_name, op_kind, tactic_id, shape_key, *, sku_sha256="", isa_sha256="", ca_preset="asic"):
                self.last_call = (sku_name, op_kind, tactic_id, shape_key, sku_sha256, isa_sha256, ca_preset)
                if tactic_id == "t_fast_cached":
                    return SimpleNamespace(ca_cycles=self.cyc, est_mfu=0.74)
                return None

        good_cache = _FakeCache7(623930)
        sku_sha = compute_canonical_jsonc_sha256(REPO_ROOT / "arch/configs/npu_sku_params.jsonc")
        isa_sha = compute_canonical_jsonc_sha256(REPO_ROOT / "arch/configs/npu_isa_v1.jsonc")
        env = TacticEnv(
            sku_name="GEN1_4T",
            sku_params=SKUS["GEN1_4T"],
            m_total=64, k_total=128, n_total=64,
            cost_cache=good_cache,
            ca_preset="asic",
            sku_sha256=sku_sha,
            isa_sha256=isa_sha,
            lut_bank_state=("lut_silu_0", None, None, None, None, None, None, None),
        )
        self.assertEqual(env.find_resident_lut_bank("lut_silu_0"), 0)
        self.assertIsNone(env.find_resident_lut_bank("lut_other"))
        with self.assertRaises(ValueError):
            TacticEnv(sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"], lut_bank_state=(None,) * 4)

        pool = TacticPool()
        dem = make_resource_demand({"a": BufferDemand(32, 0)}, uses_acc=True, acc_banks=1, acc_bytes=4096)
        pool.register_fn(
            "conv2d", "t_fast_cached",
            lambda _e, _c: [
                TacticProposal("conv2d_int8", "t_fast_cached", 2, 32, 64, 32, 2, 2, 2, "MN", False, dem, (), PipeCycleBreakdown(1, 1, 1, 0, 0, 999999), 4096, 0.3)
            ],
        )
        props = pool.query("conv2d_int8", env)
        self.assertEqual(len(props), 1)
        self.assertEqual(props[0].pipe_cycles.cost_source, "ca_cache")
        self.assertEqual(props[0].pipe_cycles.total_cycles, 623930)
        self.assertAlmostEqual(props[0].est_mfu, 0.74)
        self.assertEqual(good_cache.last_call[1], "conv2d_int8")
        self.assertEqual(good_cache.last_call[4:7], (sku_sha, isa_sha, "asic"))

        # Bool / non-positive ca_cycles poisoning is ignored (falls back to analytical)
        for poisoned in (True, False, 0, -100, 623930.0):
            bad_env = TacticEnv(
                sku_name="GEN1_4T", sku_params=SKUS["GEN1_4T"],
                m_total=64, k_total=128, n_total=64,
                cost_cache=_FakeCache7(poisoned),
            )
            p_fb = pool.query("conv2d_int8", bad_env)[0]
            self.assertEqual(p_fb.pipe_cycles.cost_source, "analytical")
            self.assertEqual(p_fb.pipe_cycles.total_cycles, 999999)

    def test_schedule_ir_lut_plan_resize_non_overlap_and_multi_output_ext_base5(self):
        # 1. LutSyncEdge & L1Plan & TileSpec LUT fields
        self.assertEqual(lut_bank_base_line(0), LUT_SRAM_BASE)
        self.assertEqual(lut_bank_base_line(7), 0xE070)
        with self.assertRaises(ValueError):
            lut_bank_base_line(8)
        with self.assertRaises(ValueError):
            lut_bank_base_line(True)  # type: ignore[arg-type]

        raw_edge = LutSyncEdge("RAW_LUT", 0, "lut_silu_0", "TMA_LD", "VEC", 0, 0)
        war_edge = LutSyncEdge("WAR_LUT", 0, "lut_silu_1", "VEC", "TMA_LD", 0, 1)
        raw_edge.validate()
        war_edge.validate()
        with self.assertRaises(ValueError):
            LutSyncEdge("RAW_LUT", 0, "lut_silu_0", "VEC", "TMA_LD").validate()

        plan = L1Plan(
            l1_bufs={"a": L1Slice(0x0000, 64, bank_group=0), "out": L1Slice(0x1000, 64, bank_group=2)},
            lut_const_id="lut_silu_0",
            lut_bank_id=0,
            lut_already_loaded=False,
            lut_sync_edges=(raw_edge,),
        )
        plan.validate()
        self.assertEqual(plan.lut_base_line, 0xE000)

        lut_tile = TileSpec(
            op_kind="silu_lut_int8", m_tile=16, n_tile=128, k_tile=1, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs=plan.l1_bufs, acc_bank_id=0, ext_base_ids={"a": 4, "out": 5, "lut": 6},
            l1_plan=plan,
        )
        self.assertEqual(lut_tile.lut_const_id, "lut_silu_0")
        self.assertEqual(lut_tile.lut_bank_id, 0)
        self.assertEqual(lut_tile.lut_sync_edges, (raw_edge,))
        lut_tile.validate()

        # lut_already_loaded=True requires non-empty lut_const_id and valid lut_bank_id
        with self.assertRaises(ValueError):
            TileSpec(
                op_kind="silu_lut_int8", m_tile=16, n_tile=128, k_tile=1, k_chunks=1,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={"a": L1Slice(0, 64)}, acc_bank_id=0, ext_base_ids={"a": 4},
                lut_already_loaded=True,
            ).validate()

        # 2. TMA_RESIZE strict non-overlap & align_corners/half_pixel mutual exclusion
        good_resize = TileSpec(
            op_kind="resize_int8", m_tile=16, n_tile=256, k_tile=1, k_chunks=1,
            act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
            l1_bufs={"a": L1Slice(0x0000, 320, bank_group=0), "out": L1Slice(0x1000, 1280, bank_group=2)},
            acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
            extra={"resize_cfg": {"l1_src": 0x0000, "in_lines": 320, "l1_dst": 0x1000, "out_lines": 1280, "coord_mode": "asymmetric", "align_corners": 0}},
        )
        good_resize.validate()

        with self.assertRaisesRegex(ValueError, "overlap"):
            TileSpec(
                op_kind="resize_int8", m_tile=16, n_tile=256, k_tile=1, k_chunks=1,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={"a": L1Slice(0x0000, 320, bank_group=0)},
                acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
                extra={"resize_cfg": {"l1_src": 0x0000, "in_lines": 320, "l1_dst": 0x0100, "out_lines": 320}},
            ).validate()

        with self.assertRaisesRegex(ValueError, "align_corners"):
            TileSpec(
                op_kind="resize_int8", m_tile=16, n_tile=256, k_tile=1, k_chunks=1,
                act_dtype="INT8", wgt_dtype="INT8", out_dtype="INT8",
                l1_bufs={"a": L1Slice(0x0000, 320, bank_group=0), "out": L1Slice(0x1000, 1280, bank_group=2)},
                acc_bank_id=0, ext_base_ids={"a": 4, "out": 5},
                extra={"resize_cfg": {"coord_mode": "half_pixel", "align_corners": 1}},
            ).validate()

        # 3. Multi-output EXT_BASE[5] 64 B aligned concatenation
        out_allocs, total_b = pack_ext_base5_outputs([
            ("p3_bbox", 1000),
            ("p3_cls", 500),
            ("p4_bbox", 256),
        ])
        self.assertEqual([a.ext_offset_bytes for a in out_allocs], [0, 1024, 1536])
        self.assertEqual(total_b, 1792)
        sched = ScheduleIR("yolo_head", tiles=[lut_tile], ddr_allocs=out_allocs)
        sched.validate()
        self.assertEqual(sched.ext_base5_output_offsets(), {"p3_bbox": 0, "p3_cls": 1024, "p4_bbox": 1536})
        self.assertEqual(sched.ext_base5_total_bytes(), 1792)

        # Unaligned or overlapping EXT_BASE[5] outputs rejected
        bad_unaligned = ScheduleIR("bad1", tiles=[], ddr_allocs=[BufferAlloc("y0", 5, 32, 64)])
        with self.assertRaises(ValueError):
            bad_unaligned.validate_outputs()
        bad_overlap = ScheduleIR(
            "bad2", tiles=[], ddr_allocs=[BufferAlloc("y0", 5, 0, 128), BufferAlloc("y1", 5, 64, 64)]
        )
        with self.assertRaises(ValueError):
            bad_overlap.validate_outputs()

    def test_machine_ir_24_active_insns_aux_csrs_and_npub_cap_lut_fence(self):
        # 1. Phase 2A-2 24 active instructions & CSR_TMA_LD_AUX0..2 (0x1B..0x1D)
        self.assertEqual(len(ITER1_ACTIVE_INSNS), 19)
        self.assertEqual(len(PHASE2A2_DELTA_INSNS), 5)
        self.assertEqual(len(PHASE2A2_ACTIVE_INSNS), 24)
        self.assertTrue(PHASE2A2_ACTIVE_INSNS.issubset(INSTRUCTIONS.keys()))
        self.assertEqual(TMA_LD_AUX_CSRS, frozenset({0x1B, 0x1C, 0x1D}))
        self.assertEqual(int(CsrId.CSR_IM2COL_FMAP), 0x1B)
        self.assertEqual(int(CsrId.CSR_IM2COL_KERNEL), 0x1C)
        self.assertEqual(int(CsrId.CSR_IM2COL_TILE), 0x1D)
        self.assertEqual(CAP_INT8, 0x01)
        self.assertEqual(CAP_FP16, 0x02)
        self.assertEqual(CAP_IM2COL, 0x20)
        self.assertEqual(PHASE2A2_HW_CAP_MASK, 0x21)
        self.assertEqual(PHASE2A2_CAP_MASK, 0x21)

        # Baseline program infers 0x01; vision/LUT/FP16-PPU programs infer 0x21 (never CAP_FP16)
        prog_base = MachineProgram("base", [
            MachineInsn("MXU_GEMM", InsnClass.MXU, 0x00, flags=0x20),
            MachineInsn("PPU_STORE", InsnClass.PPU, 0x00, flags=int(DType.INT8)),
            MachineInsn("HALT", InsnClass.SYS, 0x3F),
        ])
        prog_base.validate_phase2a2_active()
        self.assertEqual(prog_base.infer_req_cap_mask(), CAP_INT8)

        for vis_insn in (
            MachineInsn("TMA_LOAD_IM2COL", InsnClass.TMA_LD, 0x01),
            MachineInsn("TMA_RESIZE", InsnClass.TMA_LD, 0x02),
            MachineInsn("VEC_FMA", InsnClass.VEC, 0x03, flags=int(DType.INT32)),
            MachineInsn("VEC_CAST", InsnClass.VEC, 0x09, flags=int(DType.INT32)),
            MachineInsn("VEC_SFU", InsnClass.VEC_EXT, 0x08, flags=int(DType.INT8), src1=8),
            MachineInsn("TMA_LOAD_2D", InsnClass.TMA_LD, 0x00, dst=LUT_SRAM_BASE),
            MachineInsn("PPU_STORE", InsnClass.PPU, 0x00, flags=int(DType.FP16)),
            MachineInsn("CFG_SETI", InsnClass.CFG, 0x00, flags=int(CsrId.CSR_TMA_LD_AUX0)),
        ):
            p_vis = MachineProgram("vis", [vis_insn, MachineInsn("HALT", InsnClass.SYS, 0x3F)])
            p_vis.validate_phase2a2_active()
            self.assertEqual(p_vis.infer_req_cap_mask(), PHASE2A2_HW_CAP_MASK)
            self.assertEqual(p_vis.infer_req_cap_mask() & CAP_FP16, 0)

        # Inactive Phase 2/3 ops rejected by validate_phase2a2_active()
        for bad_op in ("VEC_REDUCE", "VEC_QUANT", "TMA_GATHER"):
            cls_id, op_id, _, _ = INSTRUCTIONS[bad_op]
            with self.assertRaises(ValueError):
                MachineProgram("bad", [MachineInsn(bad_op, cls_id, op_id)]).validate_phase2a2_active()

        # 2. npub_format req_cap_mask validation & EXT_BASE[6] ConstBlob 256B LUT fence
        validate_req_cap_mask(CAP_INT8, hw_cap_mask=0x01)
        validate_req_cap_mask(PHASE2A2_CAP_MASK, hw_cap_mask=0x21)
        with self.assertRaisesRegex(ValueError, "NPU_ERR_CAP_MISMATCH"):
            validate_req_cap_mask(PHASE2A2_CAP_MASK, hw_cap_mask=0x01)
        with self.assertRaises(ValueError):
            validate_req_cap_mask(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            validate_req_cap_mask(0)
        with self.assertRaises(ValueError):
            validate_req_cap_mask(1 << 60)

        lut0 = bytes(range(LUT_ENTRY_BYTES))
        lut1 = bytes((255 - i) for i in range(LUT_ENTRY_BYTES))
        const_blob, lut_offs = pack_lut_const_blob([("silu_0", lut0), ("silu_0", lut0), ("silu_1", lut1)])
        self.assertEqual(len(const_blob), 512)
        self.assertEqual(lut_offs, {"silu_0": 0, "silu_1": 256})

        blob = pack_npub(
            prog_base.to_bytes(),
            const_bytes=const_blob,
            req_cap_mask=PHASE2A2_CAP_MASK,
            ext_io_min_bytes=(1024, 1792, 0),
            lut_offsets=tuple(lut_offs.values()),
        )
        hdr, _, _, u_const = unpack_npub(blob)
        self.assertEqual(hdr.req_cap_mask, 0x21)
        self.assertEqual(hdr.const_size, 512)
        self.assertEqual(u_const, const_blob)
        self.assertTrue(hdr.check_hw_cap_compat(0x21))
        self.assertFalse(hdr.check_hw_cap_compat(0x01))
        hdr.validate_const_lut_fence(tuple(lut_offs.values()))

        # ConstBlob LUT fence rejects unaligned offset or OOB read
        with self.assertRaises(ValueError):
            validate_const_blob_lut_fence(512, (32,))
        with self.assertRaises(ValueError):
            validate_const_blob_lut_fence(512, (320,))
        with self.assertRaises(ValueError):
            pack_lut_const_blob([("short_lut", b"\x00" * 128)])

        # 3. Verify sw/runtime/include/npu_hal.h exposes NPU_ERR_CAP_MISMATCH (-3) & CAP_IM2COL (1u << 5)
        hal_h = (REPO_ROOT / "sw/runtime/include/npu_hal.h").read_text(encoding="utf-8")
        self.assertIn("NPU_ERR_CAP_MISMATCH    = -3", hal_h)
        self.assertIn("#define CAP_IM2COL", hal_h)
        self.assertIn("(1u << 5u)", hal_h)


if __name__ == "__main__":
    unittest.main()
