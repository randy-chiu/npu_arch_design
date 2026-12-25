#!/usr/bin/env python3
# Design-Doc: verif/docs/4.3_compiler_qa_lld.md
# Sections: §2.3, §5.1, §5.2.3
# Contracts: sw/compiler/ir/graph_ir.py, sw/compiler/ir/schedule_ir.py, sw/compiler/ir/npub_format.py
"""4.3 Compiler QA: 64-bit ISA Encode/Decode Round-Trip & Deterministic Build (TC-NPUSW-RT-*)."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import random
import re
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sw.compiler.ir.machine_ir import MachineInsn, MachineProgram
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, INSTRUCTIONS
from sw.compiler.ir.npub_format import pack_npub
from verif.pv_model.isa_decode import ITER1_P1_MNEMONICS, decode_u64
from verif.pv_model.state import PvConfig


def _make_legal_p1_insn(mnem: str, rng: random.Random) -> MachineInsn:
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


class TestAsmRoundtrip(unittest.TestCase):
    def test_tc_npusw_rt_01_all_19_p1_encode_decode_roundtrip(self) -> None:
        """TC-NPUSW-RT-01: Every one of the 19 Iter-1 P1 instructions round-trips bit-exact."""
        cfg = PvConfig(iter1_p1_profile=True)
        rng = random.Random(2026)

        for mnem in sorted(ITER1_P1_MNEMONICS):
            for _ in range(25):
                insn = _make_legal_p1_insn(mnem, rng)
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

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "codegen.py").exists(),
        "Requires sw/compiler/backend/codegen.py",
    )
    def test_tc_npusw_rt_03_compiler_disasm_reassemble_all_19_p1(self) -> None:
        """TC-NPUSW-RT-03: All 19 P1 instructions round-trip bit-exact through sw/compiler disassemble_u64 -> assemble_ops."""
        from sw.compiler.backend.codegen import assemble_ops, disassemble_u64
        from sw.compiler.isa_spec import IsaSpec

        isa = IsaSpec.load_default()
        cfg = PvConfig(iter1_p1_profile=True)
        rng = random.Random(20260403)
        self.assertEqual(len(ITER1_P1_MNEMONICS), 19)

        for mnem in sorted(ITER1_P1_MNEMONICS):
            with self.subTest(mnemonic=mnem):
                for _ in range(20):
                    w_orig = _make_legal_p1_insn(mnem, rng).encode_u64()
                    # Cross-check independent PV decoder vs compiler disassembler + re-assembler
                    pv_dec = decode_u64(w_orig, cfg)
                    kop = disassemble_u64(w_orig, isa)
                    self.assertEqual(kop.mnemonic, pv_dec.mnemonic)
                    re_prog = assemble_ops([kop], isa, iter1_p1_only=True)
                    w_re = re_prog.insns[0].encode_u64()
                    self.assertEqual(w_re, w_orig, msg=f"{mnem}: {w_re:#018x} != {w_orig:#018x}")

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "codegen.py").exists(),
        "Requires sw/compiler/backend/codegen.py",
    )
    def test_tc_npusw_rt_04_full_onnx_to_npub_sha256_determinism(self) -> None:
        """TC-NPUSW-RT-04: Full ONNX->.npub pipeline produces byte-identical SHA-256 across repeated builds
        for aligned (arena=0), non-aligned tail (arena=0), and multi-tile DDR spill (arena>0)."""
        from sw.compiler.backend.codegen import compile_onnx_to_npub
        from sw.compiler.frontend.onnx_proto import build_mlp_2layer_onnx

        models = [
            ("aligned_arena0", 16, 64, 64, 64, True, False),
            ("tail_arena0", 13, 37, 45, 37, True, True),
            ("multitile_arena_gt0", 48, 64, 128, 64, False, False),
        ]
        for label, m, di, dh, do, res_en, post_relu in models:
            with self.subTest(model=label):
                rng = random.Random(9001 + m + dh)
                w1 = [rng.uniform(-0.15, 0.15) for _ in range(di * dh)]
                b1 = [rng.uniform(-0.05, 0.05) for _ in range(dh)]
                w2 = [rng.uniform(-0.15, 0.15) for _ in range(dh * do)]
                b2 = [rng.uniform(-0.05, 0.05) for _ in range(do)]
                x_f = [rng.uniform(-1.0, 1.0) for _ in range(m * di)]
                onnx_b = build_mlp_2layer_onnx(
                    m, di, dh, do, w1, b1, w2, b2, residual=res_en, post_res_relu=post_relu
                )

                digests = []
                blobs = []
                for _ in range(3):
                    npub, _ = compile_onnx_to_npub(onnx_b, [{"X": list(x_f)}])
                    blobs.append(npub)
                    digests.append(hashlib.sha256(npub).hexdigest())
                self.assertEqual(digests[0], digests[1], msg=f"{label}: run1 != run2 SHA-256")
                self.assertEqual(digests[1], digests[2], msg=f"{label}: run2 != run3 SHA-256")
                self.assertEqual(blobs[0], blobs[2])

    @unittest.skipUnless(
        (REPO_ROOT / "verif" / "e2e" / "fixtures" / "mlp2_16x64x64_res.onnx").exists(),
        "Requires canonical mlp2_16x64x64_res.onnx fixture",
    )
    def test_tc_cmp_eco_07_mlp2_crc32_eco03_0x4e401961_and_legacy_0x948a92c0_compat(self) -> None:
        """TC-CMP-ECO-07: Canonical mlp2_16x64x64_res.npub (66 insns / 9,920 B) SW-ECO-03 header CRC32
        0x4e401961 / payload CRC32 0xad8a9078 / ext_io_min_bytes=(1024,1024,0) 3-run determinism
        plus legacy (0,0,0) header CRC32 0x948a92c0 backward compatibility."""
        from sw.compiler.cli import main as cli_main
        from sw.compiler.ir.npub_format import unpack_npub

        fixture = REPO_ROOT / "verif" / "e2e" / "fixtures" / "mlp2_16x64x64_res.onnx"
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            digests = []
            blobs = []
            for run_idx in range(3):
                out_p = td_p / f"mlp2_run{run_idx}.npub"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(["compile", str(fixture), "-o", str(out_p)])
                self.assertEqual(rc, 0, msg=f"npuc compile run {run_idx} failed: {buf.getvalue()}")
                blob = out_p.read_bytes()
                blobs.append(blob)
                digests.append(hashlib.sha256(blob).hexdigest())

            self.assertEqual(digests[0], digests[1])
            self.assertEqual(digests[1], digests[2])
            self.assertEqual(blobs[0], blobs[2])

            npub_blob = blobs[0]
            self.assertEqual(len(npub_blob), 9920)
            hdr, cmd_b, wgt_b, const_b = unpack_npub(npub_blob)
            self.assertEqual(hdr.cmd_offset, 128)
            self.assertEqual(hdr.cmd_size, 66 * 8)
            self.assertEqual(hdr.wgt_offset, 704)
            self.assertEqual(hdr.wgt_size, 9216)
            self.assertEqual(hdr.arena_size, 0)
            self.assertEqual(hdr.ext_io_min_bytes, (1024, 1024, 0))
            self.assertEqual(hdr.header_crc32, 0x4E401961)
            self.assertEqual(hdr.payload_crc32, 0xAD8A9078)
            self.assertEqual(npub_blob[0x70:0x80], b"\x00" * 16)

            # Verify npuc inspect text and JSON report SW-ECO-03 CRC & fence fields
            npub_p = td_p / "mlp2_run0.npub"
            buf_txt = io.StringIO()
            with contextlib.redirect_stdout(buf_txt):
                self.assertEqual(cli_main(["inspect", str(npub_p)]), 0)
            self.assertIn("header=0x4e401961, payload=0xad8a9078", buf_txt.getvalue())
            self.assertIn("input0=1024 B, output=1024 B, ext7=0 B", buf_txt.getvalue())

            buf_js = io.StringIO()
            with contextlib.redirect_stdout(buf_js):
                self.assertEqual(cli_main(["inspect", "--json", str(npub_p)]), 0)
            jdata = json.loads(buf_js.getvalue())
            self.assertEqual(jdata["header_crc32"], "0x4e401961")
            self.assertEqual(jdata["payload_crc32"], "0xad8a9078")
            self.assertEqual(jdata["ext_io_min_bytes"], [1024, 1024, 0])

            # Legacy (0,0,0) backward compatibility check: identical payload CRC, legacy header CRC 0x948a92c0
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
            self.assertEqual(len(legacy_blob), 9920)
            lhdr, lcmd, lwgt, lconst = unpack_npub(legacy_blob)
            self.assertEqual(lhdr.header_crc32, 0x948A92C0)
            self.assertEqual(lhdr.payload_crc32, 0xAD8A9078)
            self.assertEqual(lhdr.ext_io_min_bytes, (0, 0, 0))
            self.assertEqual((lcmd, lwgt, lconst), (cmd_b, wgt_b, const_b))

            legacy_p = td_p / "mlp2_legacy.npub"
            legacy_p.write_bytes(legacy_blob)
            buf_leg = io.StringIO()
            with contextlib.redirect_stdout(buf_leg):
                self.assertEqual(cli_main(["inspect", str(legacy_p)]), 0)
            self.assertIn("header=0x948a92c0, payload=0xad8a9078", buf_leg.getvalue())
            self.assertIn("input0=0 B, output=0 B, ext7=0 B", buf_leg.getvalue())

    @unittest.skipUnless(
        (REPO_ROOT / "sw" / "compiler" / "backend" / "codegen.py").exists(),
        "Requires sw/compiler/backend/codegen.py",
    )
    def test_tc_cmp_eco_08_all_39_isa_triangular_bijection_and_dynamic_rsvd_masks(self) -> None:
        """TC-CMP-ECO-08: Extend 64-bit triangular bijection from 19 P1 to all 39/39 ISA instructions
        (cross-checked against independent arch/configs/npu_isa_v1.jsonc SSOT & PV decoder for all 23 P1),
        plus all 3 dynamic conditional rsvd(0) masks (MOVI, TMA_LOAD_2D, TMA_STORE_2D)."""
        from sw.compiler.backend.codegen import assemble_ops, disassemble_u64
        from sw.compiler.isa_spec import CompilerError, IsaSpec
        from sw.kernels.base import KernelOp, halt_op
        from verif.pv_model.isa_decode import ALL_P1_MNEMONICS
        from verif.pv_model.state import PvFault

        # Independent JSONC SSOT parse (zero dependency on compiler's IsaSpec loader)
        jsonc_path = REPO_ROOT / "arch" / "configs" / "npu_isa_v1.jsonc"
        raw_jsonc = jsonc_path.read_text(encoding="utf-8")
        cleaned = re.sub(r"//[^\n]*", "", raw_jsonc)
        ssot = json.loads(cleaned)
        ssot_insns = {entry["mnemonic"]: entry for entry in ssot["instructions"]}
        self.assertEqual(len(ssot_insns), 39)
        self.assertEqual(len(INSTRUCTIONS), 39)
        self.assertEqual(set(ssot_insns.keys()), set(INSTRUCTIONS.keys()))

        isa = IsaSpec.load_default()
        cfg_p1 = PvConfig(iter1_p1_profile=False)
        rng = random.Random(20260408)

        def _make_valid_word_for_any_isa(mnem: str, cls_id: int, op: int, rsvd: int, extreme: str) -> int:
            if extreme == "zeros":
                lo54 = 0
            elif extreme == "ones":
                lo54 = ((1 << 54) - 1) & ~rsvd
            else:
                lo54 = rng.getrandbits(54) & ~rsvd

            flags = (lo54 >> 48) & 0x3F
            dst = (lo54 >> 32) & 0xFFFF
            src0 = (lo54 >> 16) & 0xFFFF
            src1 = lo54 & 0xFFFF

            # Enforce legal domain & dynamic conditional rsvd(0) constraints
            if mnem == "CFG_SETI":
                flags = int(CsrId.CSR_TMA_LD_STRIDE)
                if extreme == "zeros":
                    dst = src0 = src1 = 0
            elif mnem == "SET_EVENT":
                flags = 0 if extreme == "zeros" else (4 if extreme == "ones" else rng.randint(0, 4))
            elif mnem == "WAIT_EVENT":
                pipe = 0 if extreme == "zeros" else (7 if extreme == "ones" else rng.choice([0, 1, 2, 3, 4, 7]))
                c_en = 0 if extreme == "zeros" else (1 if extreme == "ones" else rng.randint(0, 1))
                flags = (c_en << 3) | pipe
            elif mnem == "MOVI":
                low = 0 if extreme == "zeros" else (1 if extreme == "ones" else rng.randint(0, 1))
                flags = low
                dst = 0xF004 if extreme == "zeros" else (0xF0FF if extreme == "ones" else rng.randint(0xF004, 0xF0FF))
                if low == 1:
                    src0 = 0
            elif mnem == "LOOP_BEGIN":
                if (flags >> 2) & 1:
                    dst = 0xF000 if extreme == "zeros" else (0xF0FF if extreme == "ones" else rng.randint(0xF000, 0xF0FF))
            elif mnem == "TMA_LOAD_2D":
                if (flags >> 3) & 1:
                    src0 = 0xEF00 if extreme == "zeros" else (0xEF07 if extreme == "ones" else rng.randint(0xEF00, 0xEF07))
                    src1 = 0
            elif mnem == "TMA_STORE_2D":
                if (flags >> 3) & 1:
                    dst = 0xEF00 if extreme == "zeros" else (0xEF07 if extreme == "ones" else rng.randint(0xEF00, 0xEF07))
                    src0 = 0

            w = (cls_id << 60) | (op << 54) | (flags << 48) | (dst << 32) | (src0 << 16) | src1
            self.assertEqual(w & rsvd, 0, msg=f"{mnem}: constructed word violates rsvd mask")
            return w

        for mnem in sorted(INSTRUCTIONS.keys()):
            cls_id, op, phase, _pipe = INSTRUCTIONS[mnem]
            ssot_entry = ssot_insns[mnem]
            self.assertEqual(cls_id, ssot_entry["class_id"], msg=f"{mnem}: class_id drift vs JSONC")
            self.assertEqual(op, ssot_entry["opcode"], msg=f"{mnem}: opcode drift vs JSONC")
            rsvd = isa.rsvd_zero_mask(mnem)
            with self.subTest(mnemonic=mnem, phase=phase):
                modes = ["zeros", "ones"] + ["rand"] * 10
                for mode in modes:
                    w_orig = _make_valid_word_for_any_isa(mnem, cls_id, op, rsvd, mode)
                    # Independent field extraction from raw 64-bit word vs compiler disasm + re-asm
                    kop = disassemble_u64(w_orig, isa)
                    self.assertEqual(kop.mnemonic, mnem)
                    re_prog = assemble_ops([kop], isa, iter1_p1_only=False)
                    w_re = re_prog.insns[0].encode_u64()
                    self.assertEqual(w_re, w_orig, msg=f"{mnem} ({mode}): {w_re:#018x} != {w_orig:#018x}")
                    if mnem in ALL_P1_MNEMONICS:
                        pv_dec = decode_u64(w_orig, cfg_p1)
                        self.assertEqual(pv_dec.mnemonic, mnem)
                        self.assertEqual(pv_dec.class_id, cls_id)
                        self.assertEqual(pv_dec.opcode, op)
                        self.assertEqual(pv_dec.flags, (w_orig >> 48) & 0x3F)
                        self.assertEqual(pv_dec.dst, (w_orig >> 32) & 0xFFFF)
                        self.assertEqual(pv_dec.src0, (w_orig >> 16) & 0xFFFF)
                        self.assertEqual(pv_dec.src1, w_orig & 0xFFFF)

        # Verify all 3 dynamic conditional rsvd(0) masks are strictly rejected by BOTH compiler and PV decoder
        dyn_rsvd_cases = [
            (
                "MOVI_is_fp16_low_nonzero_src0",
                KernelOp("MOVI", flags={"is_fp16_low": 1}, dst=0xF004, src0=0x0001, src1=0x1234),
                MachineInsn("MOVI", *INSTRUCTIONS["MOVI"][:2], 1, 0xF004, 0x0001, 0x1234).encode_u64(),
            ),
            (
                "TMA_LOAD_2D_use_agu_ext_nonzero_src1",
                KernelOp("TMA_LOAD_2D", flags={"use_agu_ext": 1, "ext_base_id": 4}, dst=0x0000, src0=0xEF00, src1=0x0001),
                MachineInsn("TMA_LOAD_2D", *INSTRUCTIONS["TMA_LOAD_2D"][:2], (1 << 3) | 4, 0x0000, 0xEF00, 0x0001).encode_u64(),
            ),
            (
                "TMA_STORE_2D_use_agu_ext_nonzero_src0",
                KernelOp("TMA_STORE_2D", flags={"use_agu_ext": 1, "ext_base_id": 5}, dst=0xEF00, src0=0x0001, src1=0x0000),
                MachineInsn("TMA_STORE_2D", *INSTRUCTIONS["TMA_STORE_2D"][:2], (1 << 3) | 5, 0xEF00, 0x0001, 0x0000).encode_u64(),
            ),
        ]
        for label, bad_kop, bad_word in dyn_rsvd_cases:
            with self.subTest(dyn_rsvd=label):
                with self.assertRaises(CompilerError) as ctx:
                    assemble_ops([bad_kop, halt_op()], isa, iter1_p1_only=True)
                self.assertEqual(ctx.exception.code, "E_CG_RSVD_NONZERO")
                with self.assertRaises(PvFault):
                    decode_u64(bad_word, PvConfig(iter1_p1_profile=True))


if __name__ == "__main__":
    unittest.main()
