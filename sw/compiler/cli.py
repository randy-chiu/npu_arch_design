"""CLI entrypoint for Edge-AI NPU Compiler: compile `.onnx` -> `.npub` and disassemble `.npub`."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Dict, List

from sw.compiler.backend.codegen import compile_onnx_to_npub, disassemble_u64
from sw.compiler.frontend.onnx_importer import import_onnx
from sw.compiler.ir.npub_format import unpack_npub
from sw.compiler.isa_spec import IsaSpec
from sw.compiler.midend.quantizer import QuantConfig


def _default_calib_from_onnx(onnx_path: str) -> List[Dict[str, List[float]]]:
    g, _ = import_onnx(onnx_path)
    sample: Dict[str, List[float]] = {}
    for sg in g.subgraphs:
        for inp in sg.inputs:
            td = g.tensors[inp]
            if not td.is_const:
                n = math.prod(td.shape)
                sample[inp] = [((i % 17) - 8) * 0.125 for i in range(n)]
    return [sample]


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="npuc", description="Edge-AI NPU Compiler (Iter-1 P1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compile", help="Compile real .onnx model to .npub binary")
    p_cmp.add_argument("onnx_path", help="Input .onnx file path")
    p_cmp.add_argument("-o", "--output", required=True, help="Output .npub file path")
    p_cmp.add_argument("--sku", default="GEN1_4T", help="Target SKU name (default: GEN1_4T)")
    p_cmp.add_argument("--gran", choices=["per_tensor", "per_channel"], default="per_channel")
    p_cmp.add_argument("--calib-json", default=None, help="Optional JSON file with calibration samples")

    p_dis = sub.add_parser("disasm", help="Disassemble 64-bit command stream inside .npub")
    p_dis.add_argument("npub_path", help="Input .npub file path")

    args = parser.parse_args(argv)
    if args.cmd == "compile":
        if args.calib_json:
            calib = json.loads(pathlib.Path(args.calib_json).read_text(encoding="utf-8"))
        else:
            calib = _default_calib_from_onnx(args.onnx_path)
        blob, art = compile_onnx_to_npub(
            args.onnx_path,
            calib,
            sku_name=args.sku,
            quant_cfg=QuantConfig(weight_granularity=args.gran),
        )
        pathlib.Path(args.output).write_bytes(blob)
        print(
            f"Compiled {args.onnx_path} -> {args.output} ({len(blob)} B): "
            f"insns={art.gate_report.total_insns}, wgt={art.npub_header.wgt_size} B, "
            f"arena={art.arena_size} B, max_l1={art.gate_report.max_l1_line_used} lines"
        )
        return 0

    if args.cmd == "disasm":
        isa = IsaSpec.load_default()
        hdr, cmd, _, _ = unpack_npub(pathlib.Path(args.npub_path).read_bytes())
        print(f"NPUB ISA v{hdr.isa_major}.{hdr.isa_minor} cap={hdr.req_cap_mask:#x} cmd={hdr.cmd_size}B")
        for pc in range(0, len(cmd), 8):
            word = int.from_bytes(cmd[pc : pc + 8], "little")
            op = disassemble_u64(word, isa)
            print(f"{pc // 8:04d}: {word:#018x}  {op.mnemonic:14s} flags={op.flags} dst={op.dst:#x} src0={op.src0:#x} src1={op.src1:#x}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
