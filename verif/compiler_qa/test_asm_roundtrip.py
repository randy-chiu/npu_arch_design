#!/usr/bin/env python3
"""4.3 Compiler QA: 64-bit ISA Encode/Decode Round-Trip & Deterministic Build (TC-NPUSW-RT-*)."""
from __future__ import annotations

import hashlib
import pathlib
import random
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.machine_ir import MachineInsn, MachineProgram
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, INSTRUCTIONS
from sw.compiler.ir.npub_format import pack_npub
from verif.pv_model.isa_decode import ITER1_P1_MNEMONICS, decode_u64
from verif.pv_model.state import PvConfig


class TestAsmRoundtrip(unittest.TestCase):
    def test_tc_npusw_rt_01_all_19_p1_encode_decode_roundtrip(self) -> None:
        """TC-NPUSW-RT-01: Every one of the 19 Iter-1 P1 instructions round-trips bit-exact."""
        cfg = PvConfig(iter1_p1_profile=True)
        rng = random.Random(2026)

        def make_legal(mnem: str) -> MachineInsn:
            cls_id, op, _, _ = INSTRUCTIONS[mnem]
            if mnem == "NOP":
                return MachineInsn(mnem, cls_id, op)
            if mnem == "SET_EVENT":
                return MachineInsn(mnem, cls_id, op, rng.randint(0, 4), rng.randint(1, 0xFFFF))
            if mnem == "WAIT_EVENT":
                pipe = rng.choice([0, 1, 2, 3, 4, 7])
                return MachineInsn(mnem, cls_id, op, (rng.randint(0, 1) << 3) | pipe, rng.randint(1, 0xFFFF))
            if mnem == "HALT":
                return MachineInsn(mnem, cls_id, op, rng.randint(0, 1), rng.randint(0, 0xFFFF))
            if mnem == "LOOP_BEGIN":
                dyn = rng.randint(0, 1)
                dst = rng.randint(0xF000, 0xF0FF) if dyn else rng.randint(0, 100)
                return MachineInsn(mnem, cls_id, op, (dyn << 2) | rng.randint(0, 3), dst, rng.randint(1, 50))
            if mnem == "LOOP_END":
                return MachineInsn(mnem, cls_id, op, rng.randint(0, 3), rng.randint(0, 0xFF))
            if mnem == "AGU_INIT":
                return MachineInsn(
                    mnem, cls_id, op,
                    (rng.randint(0, 1) << 4) | (rng.randint(0, 1) << 3) | rng.randint(0, 7),
                    rng.randint(0, 0xFFFF), rng.randint(0, 0xFFFF), rng.randint(0, 0x3F),
                )
            if mnem == "AGU_STEP":
                return MachineInsn(
                    mnem, cls_id, op,
                    (rng.randint(0, 3) << 3) | rng.randint(0, 7),
                    rng.randint(0, 0xFFFF), rng.randint(0, 0xFFFF), 0,
                )
            if mnem == "CFG_SETI":
                return MachineInsn(mnem, cls_id, op, int(CsrId.CSR_TMA_LD_SHAPE), imm48=rng.randint(0, (1 << 48) - 1))
            if mnem == "MOVI":
                low = rng.randint(0, 1)
                return MachineInsn(mnem, cls_id, op, low, rng.randint(0xF004, 0xF0FF), 0 if low else rng.randint(0, 0xFFFF), rng.randint(0, 0xFFFF))
            if mnem == "TMA_LOAD_2D":
                use_agu = rng.randint(0, 1)
                flags = (rng.randint(0, 1) << 5) | (use_agu << 3) | rng.randint(0, 7)
                return MachineInsn(
                    mnem, cls_id, op, flags,
                    rng.randint(0, 0x1FFF),
                    rng.randint(0xEF00, 0xEF07) if use_agu else rng.randint(0, 0xFFFF),
                    0 if use_agu else rng.randint(0, 0xFFFF),
                )
            if mnem == "TMA_STORE_2D":
                use_agu = rng.randint(0, 1)
                flags = (rng.randint(0, 1) << 4) | (use_agu << 3) | rng.randint(0, 7)
                return MachineInsn(
                    mnem, cls_id, op, flags,
                    rng.randint(0xEF00, 0xEF07) if use_agu else rng.randint(0, 0xFFFF),
                    0 if use_agu else rng.randint(0, 0xFFFF),
                    rng.randint(0, 0x1FFF),
                )
            if mnem == "TMA_COPY_L1":
                return MachineInsn(mnem, cls_id, op, rng.randint(0, 1), rng.randint(0, 0x1FFF), rng.randint(0, 0x1FFF), rng.randint(1, 32))
            if mnem == "MXU_GEMM":
                return MachineInsn(mnem, cls_id, op, (1 << 5) | (rng.randint(0, 1) << 4) | int(DType.INT8), 0xC000, rng.randint(0, 0x1000), rng.randint(0, 0x1000))
            if mnem == "PPU_STORE":
                return MachineInsn(mnem, cls_id, op, (rng.randint(0, 1) << 4) | int(DType.INT8), rng.randint(0, 0x1FFF), 0xC000, rng.randint(0, 0x1FFF))
            if mnem in ("VEC_ADD", "VEC_SUB", "VEC_MUL", "VEC_MAX"):
                dt = rng.choice([int(DType.INT8), int(DType.INT32)])
                sat = 0 if mnem == "VEC_MAX" else rng.randint(0, 1)
                s1s = rng.randint(0, 1)
                return MachineInsn(
                    mnem, cls_id, op, (sat << 5) | (s1s << 4) | dt,
                    rng.randint(0, 0x1FFF), rng.randint(0, 0x1FFF),
                    rng.randint(0xF000, 0xF0FF) if s1s else rng.randint(0, 0x1FFF),
                )
            raise AssertionError(f"Unhandled {mnem}")

        for mnem in sorted(ITER1_P1_MNEMONICS):
            for _ in range(25):
                insn = make_legal(mnem)
                w = insn.encode_u64()
                dec = decode_u64(w, cfg)
                self.assertEqual(dec.mnemonic, mnem)
                re_insn = MachineInsn(
                    dec.mnemonic, dec.class_id, dec.opcode, dec.flags,
                    dec.dst, dec.src0, dec.src1, dec.imm48,
                )
                self.assertEqual(re_insn.encode_u64(), w)

    def test_tc_npusw_rt_02_deterministic_npub_sha256(self) -> None:
        """TC-NPUSW-RT-02: Identical MachineProgram packs to byte-identical SHA-256 .npub."""
        cls_s, op_nop, _, _ = INSTRUCTIONS["NOP"]
        _, op_halt, _, _ = INSTRUCTIONS["HALT"]
        prog = MachineProgram("sg0", [MachineInsn("NOP", cls_s, op_nop), MachineInsn("HALT", cls_s, op_halt, 1, 0)])
        h1 = hashlib.sha256(pack_npub(prog.to_bytes(), wgt_bytes=b"\x01\x02\x03\x04", arena_size=4096)).hexdigest()
        h2 = hashlib.sha256(pack_npub(prog.to_bytes(), wgt_bytes=b"\x01\x02\x03\x04", arena_size=4096)).hexdigest()
        self.assertEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()
