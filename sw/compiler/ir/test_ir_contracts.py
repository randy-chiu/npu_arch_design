#!/usr/bin/env python3
"""Unit tests for Frozen G1 Software Contracts (GraphIR, TileSpec, EventBudget, .npub).

Design-Doc: docs/software_design_master.md, sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §2.3, §5.4, §6.2
Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/machine_ir.py, sw/compiler/ir/npub_format.py
"""
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir import (
    INSTRUCTIONS,
    EventSlotBudget,
    GraphIR,
    InsnClass,
    L1Slice,
    MachineInsn,
    MachineProgram,
    OpNode,
    Subgraph,
    TensorDesc,
    TileSpec,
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


if __name__ == "__main__":
    unittest.main()
