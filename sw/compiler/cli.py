"""CLI entrypoint (`npuc`) for Edge-AI NPU Compiler: `compile`, `disasm`, and `inspect`.

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §6.2, §7.2.1
Contracts: sw/compiler/ir/npub_format.py, arch/configs/npu_isa_v1.jsonc
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List

from sw.compiler.backend.codegen import CompileArtifacts, compile_onnx_to_npub, disassemble_u64
from sw.compiler.frontend.onnx_importer import import_onnx
from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS
from sw.compiler.ir.npub_format import NpubHeader, unpack_npub
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.compiler.midend.quantizer import QuantConfig


def _flatten_floats(obj: Any) -> List[float]:
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, list):
        out: List[float] = []
        for item in obj:
            if isinstance(item, list):
                out.extend(_flatten_floats(item))
            else:
                out.append(float(item))
        return out
    raise CompilerError("E_MID_CALIB_EMPTY", "cli", f"Unsupported calibration value type: {type(obj).__name__}")


def _load_calib_json(calib_path: str) -> List[Dict[str, List[float]]]:
    raw = json.loads(pathlib.Path(calib_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        samples_raw = raw["samples"] if ("samples" in raw and isinstance(raw["samples"], list)) else [raw]
    elif isinstance(raw, list):
        samples_raw = raw
    else:
        raise CompilerError("E_MID_CALIB_EMPTY", "cli", "Calibration JSON must be a list of dicts or a sample dict")

    normalized: List[Dict[str, List[float]]] = []
    for sample in samples_raw:
        if not isinstance(sample, dict):
            raise CompilerError("E_MID_CALIB_EMPTY", "cli", "Each calibration sample must be a tensor->values dict")
        normalized.append({str(k): _flatten_floats(v) for k, v in sample.items()})
    return normalized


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


def _decode_cap_names(req_cap_mask: int) -> List[str]:
    names: List[str] = []
    for cap_name, bit_idx in sorted(CSU_CAP_BITS.items(), key=lambda kv: kv[1]):
        if req_cap_mask & (1 << bit_idx):
            names.append(cap_name)
    return names


def _build_compile_report(
    onnx_path: str,
    output_path: str,
    sku_name: str,
    quant_cfg: QuantConfig,
    npub_blob: bytes,
    art: CompileArtifacts,
) -> Dict[str, Any]:
    sg = art.graph_ir.subgraphs[0]
    hdr = art.npub_header
    layers: List[Dict[str, Any]] = []
    for node in sg.nodes:
        entry: Dict[str, Any] = {
            "name": node.name,
            "op_type": node.op_type,
            "inputs": list(node.inputs),
            "outputs": list(node.outputs),
        }
        if node.op_type == "Linear":
            entry["act_type"] = str(node.attrs.get("act_type", "NONE"))
            entry["bias_en"] = bool(node.attrs.get("bias_en", False))
            entry["res_add_en"] = bool(node.attrs.get("res_add_en", False))
            gran_id = int(node.attrs.get("quant_gran", 0))
            sh_u8 = int(node.attrs.get("quant_shift", 0))
            entry["shift_u8"] = sh_u8
            if gran_id == 0:
                entry["quant_granularity"] = "per_tensor"
                entry["scale_u16"] = int(node.attrs["quant_scale_u16"])
                entry["zp_i16"] = int(node.attrs["quant_zp_i16"])
            else:
                sc_tensor = str(node.attrs["quant_scale_tensor"])
                zp_tensor = str(node.attrs["quant_zp_tensor"])
                scales = [int(v) for v in art.quant_data.int_tensors[sc_tensor]]
                zps = [int(v) for v in art.quant_data.int_tensors[zp_tensor]]
                entry["quant_granularity"] = "per_channel"
                entry["num_channels"] = len(scales)
                entry["scale_u16_min"] = min(scales) if scales else 0
                entry["scale_u16_max"] = max(scales) if scales else 0
                entry["scale_u16_mean"] = round(sum(scales) / len(scales), 2) if scales else 0.0
                entry["scale_u16_preview"] = scales[:8]
                entry["zp_i16"] = zps[0] if zps else 0
        layers.append(entry)

    activations: Dict[str, Any] = {}
    for tname, td in art.graph_ir.tensors.items():
        if not td.is_const and td.quant is not None:
            activations[tname] = {
                "shape": list(td.shape),
                "dtype": td.dtype,
                "scale": float(td.quant.scale[0]),
                "zero_point": int(td.quant.zero_point[0]),
            }

    tiling: List[Dict[str, Any]] = []
    for idx, tile in enumerate(art.schedule_ir.tiles):
        tiling.append(
            {
                "tile_index": idx,
                "op_kind": tile.op_kind,
                "m_tile": tile.m_tile,
                "k_tile": tile.k_tile,
                "n_tile": tile.n_tile,
                "k_chunks": tile.k_chunks,
                "acc_bank_id": tile.acc_bank_id,
                "bias_en": tile.bias_en,
                "res_add_en": tile.res_add_en,
                "a_in_l1": bool(tile.extra.get("a_in_l1", False)),
                "keep_out_in_l1": bool(tile.extra.get("keep_out_in_l1", False)),
            }
        )

    return {
        "model_name": art.graph_ir.model_name,
        "onnx_path": str(onnx_path),
        "output_npub": str(output_path),
        "sku": sku_name,
        "npub_size_bytes": len(npub_blob),
        "isa_version": f"{hdr.isa_major}.{hdr.isa_minor}",
        "req_cap_mask": f"0x{hdr.req_cap_mask:x}",
        "fused_node_count": len(sg.nodes),
        "quant_config": {
            "weight_granularity": quant_cfg.weight_granularity,
            "act_quant": "symmetric" if quant_cfg.act_symmetric else "asymmetric",
            "act_symmetric": quant_cfg.act_symmetric,
            "calib_method": quant_cfg.calib_method,
            "calib_percentile": quant_cfg.calib_percentile,
            "round_mode": quant_cfg.round_mode,
        },
        "activations": activations,
        "layers": layers,
        "tiling": tiling,
        "arena_size": art.arena_size,
        "ext_io_min_bytes": list(hdr.ext_io_min_bytes),
        "max_l1_lines": art.gate_report.max_l1_line_used,
        "total_insns": art.gate_report.total_insns,
        "sections": {
            "CmdStream": {"offset": hdr.cmd_offset, "size": hdr.cmd_size},
            "WeightBlob": {"offset": hdr.wgt_offset, "size": hdr.wgt_size},
            "ConstBlob": {"offset": hdr.const_offset, "size": hdr.const_size},
        },
        "crc32": {
            "status": "VALID",
            "header_crc32": f"0x{hdr.header_crc32:08x}",
            "payload_crc32": f"0x{hdr.payload_crc32:08x}",
            "header_crc32_u32": hdr.header_crc32,
            "payload_crc32_u32": hdr.payload_crc32,
        },
    }


def _build_inspect_dict(npub_path: str, blob: bytes, hdr: NpubHeader) -> Dict[str, Any]:
    cap_names = _decode_cap_names(hdr.req_cap_mask)
    return {
        "npub_path": str(npub_path),
        "crc_status": "VALID",
        "header_crc32": f"0x{hdr.header_crc32:08x}",
        "payload_crc32": f"0x{hdr.payload_crc32:08x}",
        "isa_version": f"{hdr.isa_major}.{hdr.isa_minor}",
        "isa_major": hdr.isa_major,
        "isa_minor": hdr.isa_minor,
        "req_cap_mask": f"0x{hdr.req_cap_mask:x}",
        "req_cap_names": cap_names,
        "total_bytes": len(blob),
        "total_insns": hdr.cmd_size // 8,
        "arena_size": hdr.arena_size,
        "kv_size": hdr.kv_size,
        "ext_io_min_bytes": list(hdr.ext_io_min_bytes),
        "sections": {
            "CmdStream": {"offset": hdr.cmd_offset, "size": hdr.cmd_size},
            "WeightBlob": {"offset": hdr.wgt_offset, "size": hdr.wgt_size},
            "ConstBlob": {"offset": hdr.const_offset, "size": hdr.const_size},
        },
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="npuc", description="Edge-AI NPU Compiler CLI (compile / disasm / inspect)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compile", help="Compile real .onnx model to .npub binary")
    p_cmp.add_argument("onnx_path", help="Input .onnx file path")
    p_cmp.add_argument("-o", "--output", required=True, help="Output .npub file path")
    p_cmp.add_argument("--sku", default="GEN1_4T", help="Target SKU name (default: GEN1_4T)")
    p_cmp.add_argument(
        "--wgt-quant",
        "--gran",
        dest="wgt_quant",
        choices=["per_channel", "per_tensor"],
        default="per_channel",
        help="Weight quantization granularity (default: per_channel; --gran is a compatible alias)",
    )
    p_cmp.add_argument(
        "--act-quant",
        choices=["symmetric", "asymmetric"],
        default="symmetric",
        help="Activation quantization symmetry (default: symmetric)",
    )
    p_cmp.add_argument(
        "--calib-method",
        choices=["mse", "percentile", "minmax"],
        default="mse",
        help="Activation calibration algorithm (default: mse)",
    )
    p_cmp.add_argument(
        "--percentile",
        type=float,
        default=0.9999,
        help="Two-sided clipping quantile in (0.5, 1.0] when --calib-method=percentile (default: 0.9999)",
    )
    p_cmp.add_argument(
        "--round-mode",
        choices=["RNE", "RTZ"],
        default="RNE",
        help="PPU fixed-point shift rounding mode (default: RNE)",
    )
    p_cmp.add_argument("--calib-json", default=None, help="Optional JSON file with calibration samples")
    p_cmp.add_argument("--report-json", default=None, help="Optional output path for structured JSON compile report")

    p_dis = sub.add_parser("disasm", help="Disassemble 64-bit command stream inside .npub")
    p_dis.add_argument("npub_path", help="Input .npub file path")

    p_ins = sub.add_parser("inspect", help="Validate dual CRC32 and inspect .npub header & section layout")
    p_ins.add_argument("npub_path", help="Input .npub file path")
    p_ins.add_argument("--json", action="store_true", dest="as_json", help="Emit inspection result as JSON")

    args = parser.parse_args(argv)
    if args.cmd == "compile":
        if args.calib_json:
            calib = _load_calib_json(args.calib_json)
        else:
            calib = _default_calib_from_onnx(args.onnx_path)
        quant_cfg = QuantConfig(
            weight_granularity=args.wgt_quant,
            act_symmetric=(args.act_quant == "symmetric"),
            round_mode=args.round_mode,
            calib_percentile=args.percentile,
            calib_method=args.calib_method,
        )
        blob, art = compile_onnx_to_npub(
            args.onnx_path,
            calib,
            sku_name=args.sku,
            quant_cfg=quant_cfg,
        )
        out_p = pathlib.Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(blob)
        if args.report_json:
            rep = _build_compile_report(args.onnx_path, args.output, args.sku, quant_cfg, blob, art)
            rep_p = pathlib.Path(args.report_json)
            rep_p.parent.mkdir(parents=True, exist_ok=True)
            rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(
            f"Compiled {args.onnx_path} -> {args.output} ({len(blob)} B): "
            f"insns={art.gate_report.total_insns}, wgt={art.npub_header.wgt_size} B, "
            f"arena={art.arena_size} B, max_l1={art.gate_report.max_l1_line_used} lines, "
            f"quant={quant_cfg.weight_granularity}/{'sym' if quant_cfg.act_symmetric else 'asym'}/{quant_cfg.calib_method}"
        )
        return 0

    if args.cmd == "disasm":
        isa = IsaSpec.load_default()
        hdr, cmd, _, _ = unpack_npub(pathlib.Path(args.npub_path).read_bytes())
        print(f"NPUB ISA v{hdr.isa_major}.{hdr.isa_minor} cap={hdr.req_cap_mask:#x} cmd={hdr.cmd_size}B")
        for pc in range(0, len(cmd), 8):
            word = int.from_bytes(cmd[pc : pc + 8], "little")
            op = disassemble_u64(word, isa)
            print(
                f"{pc // 8:04d}: {word:#018x}  {op.mnemonic:14s} "
                f"flags={op.flags} dst={op.dst:#x} src0={op.src0:#x} src1={op.src1:#x}"
            )
        return 0

    if args.cmd == "inspect":
        blob = pathlib.Path(args.npub_path).read_bytes()
        try:
            hdr, _, _, _ = unpack_npub(blob)
        except ValueError as exc:
            if args.as_json:
                print(
                    json.dumps(
                        {"npub_path": str(args.npub_path), "crc_status": "INVALID", "error": str(exc)},
                        indent=2,
                    )
                )
            else:
                print(f"NPUB Inspect [{args.npub_path}]: CRC32 INVALID ({exc})")
            return 1

        info = _build_inspect_dict(args.npub_path, blob, hdr)
        if args.as_json:
            print(json.dumps(info, indent=2))
        else:
            caps_str = ",".join(info["req_cap_names"]) if info["req_cap_names"] else "NONE"
            print(f"NPUB Package   : {args.npub_path}")
            print(f"CRC32 Check    : VALID (header={info['header_crc32']}, payload={info['payload_crc32']})")
            print(f"ISA Version    : v{info['isa_version']}")
            print(f"req_cap_mask   : {info['req_cap_mask']} ({caps_str})")
            print(f"Total Size     : {info['total_bytes']} B")
            print(f"Total Insns    : {info['total_insns']}")
            print(f"Arena Size     : {info['arena_size']} B (kv_size={info['kv_size']} B)")
            e_in0, e_out, e_ext7 = info["ext_io_min_bytes"]
            print(f"Ext IO Fence   : input0={e_in0} B, output={e_out} B, ext7={e_ext7} B")
            for sec_name in ("CmdStream", "WeightBlob", "ConstBlob"):
                sec = info["sections"][sec_name]
                print(f"{sec_name:14s} : offset={sec['offset']} (0x{sec['offset']:x}), size={sec['size']} B")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
