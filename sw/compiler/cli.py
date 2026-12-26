"""CLI entrypoint (`npuc`) for Edge-AI NPU Compiler: `compile`, `disasm`, and `inspect`.

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §6.2, §7.2.1, §7.2.2
Contracts: sw/compiler/ir/npub_format.py, arch/configs/npu_isa_v1.jsonc, sw/common/shape_key.py
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

from sw.common.shape_key import canonical_op_kind, compute_canonical_jsonc_sha256
from sw.compiler.backend.codegen import CompileArtifacts, compile_onnx_to_npub, disassemble_u64
from sw.compiler.frontend.onnx_importer import import_onnx
from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS
from sw.compiler.ir.npub_format import NpubHeader, unpack_npub
from sw.compiler.isa_spec import CompilerError, ISA_JSONC_PATH, IsaSpec, SKU_JSONC_PATH
from sw.compiler.midend.quantizer import QuantConfig
from sw.kernels.tactic_cost_cache import CACHE_SCHEMA_VERSION, CacheKey7, CalibratedTacticCost, TacticCostCache


class _TrackingCostCache(TacticCostCache):
    """Read-only Level-2 TacticCostCache v1.0 adapter with hit/fallback telemetry & stale-hash accounting."""

    def __init__(
        self,
        *,
        sku_name: str,
        sku_sha256: str,
        isa_sha256: str,
        ca_preset: str,
        entries: Optional[Dict[CacheKey7, CalibratedTacticCost]] = None,
        stale_hash_count: int = 0,
        invalid_field_count: int = 0,
        entries_total: int = 0,
        entries_valid: int = 0,
        entries_skipped: int = 0,
    ) -> None:
        super().__init__(entries=entries, stale_hash_count=stale_hash_count)
        self.sku_name = sku_name
        self.sku_sha256 = sku_sha256
        self.isa_sha256 = isa_sha256
        self.ca_preset = ca_preset
        self.invalid_field_count = int(invalid_field_count)
        self.entries_total = int(entries_total)
        self.entries_valid = int(entries_valid)
        self.entries_skipped = int(entries_skipped)
        self.hit_count = 0
        self.fallback_count = 0
        self._hit_records_by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    def _lookup_raw(
        self,
        sku_name: str,
        op_kind: str,
        tactic_id: str,
        shape_key: str,
        *,
        sku_sha256: str = "",
        isa_sha256: str = "",
        ca_preset: str = "",
    ) -> Optional[CalibratedTacticCost]:
        eff_sku_sha = sku_sha256 if sku_sha256 else self.sku_sha256
        eff_isa_sha = isa_sha256 if isa_sha256 else self.isa_sha256
        eff_preset = ca_preset if ca_preset else self.ca_preset
        if eff_sku_sha != self.sku_sha256 or eff_isa_sha != self.isa_sha256 or eff_preset != self.ca_preset:
            return None
        return super().get(
            sku_name,
            op_kind,
            tactic_id,
            shape_key,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
            ca_preset=eff_preset,
        )

    def _record_result(self, hit: Optional[CalibratedTacticCost]) -> None:
        if hit is not None:
            self.hit_count += 1
            dedup = (hit.op_kind, hit.shape_key, hit.tactic_id)
            if dedup not in self._hit_records_by_key:
                self._hit_records_by_key[dedup] = {
                    "op_kind": hit.op_kind,
                    "shape_key": hit.shape_key,
                    "tactic_id": hit.tactic_id,
                    "ca_cycles": int(hit.ca_cycles),
                    "verified_backends": list(hit.verified_backends),
                }
        else:
            self.fallback_count += 1

    def get(
        self,
        sku_name: str,
        op_kind: str,
        tactic_id: str,
        shape_key: str,
        *,
        sku_sha256: str = "",
        isa_sha256: str = "",
        ca_preset: str = "",
    ) -> Optional[CalibratedTacticCost]:
        hit = self._lookup_raw(
            sku_name,
            op_kind,
            tactic_id,
            shape_key,
            sku_sha256=sku_sha256,
            isa_sha256=isa_sha256,
            ca_preset=ca_preset,
        )
        self._record_result(hit)
        return hit

    def resolve_cycles(
        self,
        sku_name: str,
        op_kind: str,
        tactic_id: str,
        shape_key: str,
        analytical_cycles: int,
        *,
        sku_sha256: str = "",
        isa_sha256: str = "",
        ca_preset: str = "",
    ) -> Tuple[int, str]:
        hit = self._lookup_raw(
            sku_name,
            op_kind,
            tactic_id,
            shape_key,
            sku_sha256=sku_sha256,
            isa_sha256=isa_sha256,
            ca_preset=ca_preset,
        )
        self._record_result(hit)
        if hit is not None:
            return hit.ca_cycles, "ca_cache"
        return analytical_cycles, "analytical"

    @property
    def hit_entries(self) -> List[Dict[str, Any]]:
        return [self._hit_records_by_key[k] for k in sorted(self._hit_records_by_key)]


def load_cost_cache_for_compile(
    cache_path: Optional[str],
    *,
    sku_name: str,
    sku_sha256: str,
    isa_sha256: str,
    ca_preset: str = "asic",
) -> Tuple[Optional[_TrackingCostCache], Dict[str, Any]]:
    """Load TacticCostCache v1.0 JSON via `TacticCostCache.load` with structured warnings & Level-1 fallback (3.2c LLD §7.2.2)."""
    summary: Dict[str, Any] = {
        "cache_path": str(cache_path) if cache_path is not None else None,
        "load_status": "disabled",
        "sku_sha256": sku_sha256,
        "isa_sha256": isa_sha256,
        "ca_preset": ca_preset,
        "entries_total": 0,
        "entries_valid": 0,
        "entries_skipped": 0,
        "stale_hash_count": 0,
        "hit_count": 0,
        "fallback_count": 0,
        "hit_entries": [],
        "warnings": [],
    }
    if cache_path is None:
        return None, summary

    p = pathlib.Path(cache_path)
    try:
        raw_text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        summary["load_status"] = "corrupt_fallback"
        summary["warnings"].append("CACHE_JSON_CORRUPT")
        print(
            f"[npuc] warning: corrupt non-UTF-8 cost cache file ({cache_path}: {exc}); "
            "falling back to Level-1 analytical cost model",
            file=sys.stderr,
        )
        return None, summary
    except OSError as exc:
        summary["load_status"] = "missing_fallback"
        summary["warnings"].append("CACHE_FILE_NOT_FOUND")
        print(
            f"[npuc] warning: cost cache file not found or unreadable ({cache_path}: {exc}); "
            "falling back to Level-1 analytical cost model",
            file=sys.stderr,
        )
        return None, summary

    try:
        raw = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        summary["load_status"] = "corrupt_fallback"
        summary["warnings"].append("CACHE_JSON_CORRUPT")
        print(
            f"[npuc] warning: corrupt cost cache JSON at {cache_path} (line {exc.lineno}, col {exc.colno}); "
            "falling back to Level-1 analytical cost model",
            file=sys.stderr,
        )
        return None, summary

    if not isinstance(raw, dict):
        summary["load_status"] = "corrupt_fallback"
        summary["warnings"].append("CACHE_JSON_CORRUPT")
        print(
            f"[npuc] warning: cost cache top-level JSON must be an object ({cache_path}); "
            "falling back to Level-1 analytical cost model",
            file=sys.stderr,
        )
        return None, summary

    if raw.get("schema_version") != CACHE_SCHEMA_VERSION or not isinstance(raw.get("entries"), dict):
        summary["load_status"] = "corrupt_fallback"
        summary["warnings"].append("CACHE_SCHEMA_MISMATCH")
        print(
            f"[npuc] warning: cost cache schema_version={raw.get('schema_version')!r} != {CACHE_SCHEMA_VERSION!r} ({cache_path}); "
            "falling back to Level-1 analytical cost model",
            file=sys.stderr,
        )
        return None, summary

    entries_total = len(raw["entries"])
    # Delegate per-entry strict poison defense & stale-hash counting to TacticCostCache.load (emit_stderr_warnings=False!)
    loaded = TacticCostCache.load(
        p,
        sku_name=sku_name,
        sku_sha256=sku_sha256,
        isa_sha256=isa_sha256,
        ca_preset=ca_preset,
        emit_stderr_warnings=False,
    )
    stale_hash_count = int(loaded.stale_hash_count)
    invalid_field_count = sum(1 for w in loaded.load_warnings if "[CACHE_POISON_SKIPPED]" in w)

    # Filter loaded entries to strictly active (sku_name, sku_sha256, isa_sha256, ca_preset)
    active_entries: Dict[CacheKey7, CalibratedTacticCost] = {
        k: rec
        for k, rec in loaded.entries.items()
        if (
            rec.sku_name == sku_name
            and rec.sku_sha256 == sku_sha256
            and rec.isa_sha256 == isa_sha256
            and rec.ca_preset == ca_preset
        )
    }
    entries_valid = len(active_entries)
    entries_skipped = entries_total - entries_valid

    warnings: List[str] = []
    if stale_hash_count > 0:
        # Aggregated single warning in cost_cache_summary.warnings (zero per-entry stderr spam)
        warnings.append("CACHE_ENTRY_STALE_HASH")
    if invalid_field_count > 0:
        warnings.append("CACHE_ENTRY_INVALID_FIELD")

    cache = _TrackingCostCache(
        sku_name=sku_name,
        sku_sha256=sku_sha256,
        isa_sha256=isa_sha256,
        ca_preset=ca_preset,
        entries=active_entries,
        stale_hash_count=stale_hash_count,
        invalid_field_count=invalid_field_count,
        entries_total=entries_total,
        entries_valid=entries_valid,
        entries_skipped=entries_skipped,
    )
    summary.update(
        {
            "load_status": "loaded",
            "entries_total": entries_total,
            "entries_valid": entries_valid,
            "entries_skipped": entries_skipped,
            "stale_hash_count": stale_hash_count,
            "warnings": warnings,
        }
    )
    return cache, summary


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
    cost_cache_summary: Optional[Dict[str, Any]] = None,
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
        if node.op_type in ("Linear", "Conv2D", "DWConv"):
            entry["act_type"] = str(node.attrs.get("act_type", "NONE"))
            entry["bias_en"] = bool(node.attrs.get("bias_en", False))
            entry["res_add_en"] = bool(node.attrs.get("res_add_en", False))
            entry["out_dtype"] = str(node.attrs.get("out_dtype", "INT8"))
            entry["scale_is_fp16"] = bool(node.attrs.get("scale_is_fp16", False))
            gran_id = int(node.attrs.get("quant_gran", 0))
            sh_u8 = int(node.attrs.get("quant_shift", 0))
            entry["shift_u8"] = sh_u8
            if gran_id == 0:
                entry["quant_granularity"] = "per_tensor"
                if "quant_scale_u16" in node.attrs:
                    entry["scale_u16"] = int(node.attrs["quant_scale_u16"])
                if "quant_zp_i16" in node.attrs:
                    entry["zp_i16"] = int(node.attrs["quant_zp_i16"])
            else:
                sc_tensor = str(node.attrs.get("quant_scale_tensor", ""))
                zp_tensor = str(node.attrs.get("quant_zp_tensor", ""))
                scales = [int(v) for v in art.quant_data.int_tensors.get(sc_tensor, [])]
                zps = [int(v) for v in art.quant_data.int_tensors.get(zp_tensor, [])]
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
            "fp16_output_nodes": list(quant_cfg.fp16_output_nodes),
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
        "cost_cache_summary": cost_cache_summary if cost_cache_summary is not None else {
            "cache_path": None,
            "load_status": "disabled",
            "sku_sha256": compute_canonical_jsonc_sha256(SKU_JSONC_PATH),
            "isa_sha256": compute_canonical_jsonc_sha256(ISA_JSONC_PATH),
            "ca_preset": "asic",
            "entries_total": 0,
            "entries_valid": 0,
            "entries_skipped": 0,
            "stale_hash_count": 0,
            "hit_count": 0,
            "fallback_count": 0,
            "hit_entries": [],
            "warnings": [],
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
    p_cmp.add_argument(
        "--fp16-output-nodes",
        default=None,
        help="Optional comma-separated node or output tensor names to export as FP16 (0x8) via PPU_STORE",
    )
    p_cmp.add_argument("--calib-json", default=None, help="Optional JSON file with calibration samples")
    p_cmp.add_argument("--cost-cache", default=None, help="Optional TacticCostCache v1.0 JSON path (default: None)")
    p_cmp.add_argument(
        "--ca-preset",
        default="asic",
        help="CA model preset name for TacticCostCache key matching (default: asic)",
    )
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
        fp16_nodes: Tuple[str, ...] = ()
        if args.fp16_output_nodes:
            fp16_nodes = tuple(tok.strip() for tok in args.fp16_output_nodes.split(",") if tok.strip())
        quant_cfg = QuantConfig(
            weight_granularity=args.wgt_quant,
            act_symmetric=(args.act_quant == "symmetric"),
            round_mode=args.round_mode,
            calib_percentile=args.percentile,
            calib_method=args.calib_method,
            fp16_output_nodes=fp16_nodes,
        )
        sku_sha256 = compute_canonical_jsonc_sha256(SKU_JSONC_PATH)
        isa_sha256 = compute_canonical_jsonc_sha256(ISA_JSONC_PATH)
        cost_cache, cost_cache_summary = load_cost_cache_for_compile(
            args.cost_cache,
            sku_name=args.sku,
            sku_sha256=sku_sha256,
            isa_sha256=isa_sha256,
            ca_preset=args.ca_preset,
        )
        blob, art = compile_onnx_to_npub(
            args.onnx_path,
            calib,
            sku_name=args.sku,
            quant_cfg=quant_cfg,
            cost_cache=cost_cache,
            ca_preset=args.ca_preset,
        )
        if cost_cache is not None:
            cost_cache_summary["hit_count"] = cost_cache.hit_count
            cost_cache_summary["fallback_count"] = cost_cache.fallback_count
            cost_cache_summary["hit_entries"] = cost_cache.hit_entries
        if args.cost_cache is not None:
            print(
                f"[npuc] cost_cache status={cost_cache_summary['load_status']} "
                f"hits={cost_cache_summary['hit_count']} "
                f"fallbacks={cost_cache_summary['fallback_count']} "
                f"skipped={cost_cache_summary['entries_skipped']}",
                file=sys.stderr,
            )
        out_p = pathlib.Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(blob)
        if args.report_json:
            rep = _build_compile_report(
                args.onnx_path,
                args.output,
                args.sku,
                quant_cfg,
                blob,
                art,
                cost_cache_summary=cost_cache_summary,
            )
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
