"""Core execution engine for Edge-AI NPU Phase 2A Interactive Vision Demo App.

Drives the 100% genuine full stack:
  Official Pretrained ONNX -> sw/compiler (compile_onnx_to_npub) -> .npub
  -> Host C/C++ Runtime (`npu_mlp_smoke` linking `libnpu_runtime_kv260.a`)
  -> `PVBackend` (`pv_worker.py` Bit-Exact PVModel)
  + side-by-side FP32 Golden Reference (`graph_interpreter._eval_graph_fp64_np`)
  + Gen-1 4T ASIC `CaModel` telemetry + one-click Verilator RTL (`K0=8/2`) 0-ULP verification.
"""
from __future__ import annotations

import base64
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from apps.vision_demo.fetch_models import MODELS_DIR
from apps.vision_demo.model_prep import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    YOLOV8_HEAD_OUTPUTS,
    cosine_and_sqnr,
    decode_yolov8_heads,
    prepare_resnet18_npu_onnx,
    prepare_yolov8_npu_onnx,
    softmax_top_k,
)
from sw.compiler.backend.codegen import compile_onnx_to_npub
from sw.compiler.frontend.onnx_importer import import_onnx
from sw.compiler.frontend.onnx_proto import (
    ATTR_INTS,
    ONNX_DTYPE_FLOAT,
    OnnxAttribute,
    OnnxGraph,
    OnnxModel,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    decode_onnx_bytes,
    decode_onnx_file,
    encode_onnx_model,
)
from sw.compiler.midend.graph_interpreter import _eval_graph_fp64_np, eval_graph_int8
from sw.compiler.midend.quantizer import QuantConfig
from verif.ca_model import CaModel
from verif.e2e.test_wp15b_runtime_integration import (
    build_npu_mlp_smoke_binary,
    build_runtime_e2e_binary,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / "build" / "vision_demo_cache"
PV_WORKER_PY = REPO_ROOT / "verif" / "pv_model" / "pv_worker.py"
PYTHON_BIN = str(REPO_ROOT / ".venv" / "bin" / "python") if (REPO_ROOT / ".venv" / "bin" / "python").is_file() else sys.executable


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    title: str
    subtitle: str
    task: str  # "detect" or "classify"
    src_filename: str
    img_size: int
    approx_gops: float


MODEL_SPECS: Tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="yolov8n_320",
        title="YOLOv8n · 320×320",
        subtitle="COCO 80 类实时目标检测（12 MB 官方权重 · 推荐）",
        task="detect",
        src_filename="yolov8n.onnx",
        img_size=320,
        approx_gops=2.18,
    ),
    ModelSpec(
        model_id="resnet18_224",
        title="ResNet-18 · 224×224",
        subtitle="ImageNet-1K 图像分类（45 MB 官方权重）",
        task="classify",
        src_filename="resnet18-v1-7.onnx",
        img_size=224,
        approx_gops=3.64,
    ),
    ModelSpec(
        model_id="yolov8s_320",
        title="YOLOv8s · 320×320",
        subtitle="COCO 80 类高精度目标检测（43 MB 官方权重）",
        task="detect",
        src_filename="yolov8s.onnx",
        img_size=320,
        approx_gops=7.15,
    ),
    ModelSpec(
        model_id="yolov8n_640",
        title="YOLOv8n · 640×640",
        subtitle="COCO 80 类高清全分辨率检测（8400 锚点）",
        task="detect",
        src_filename="yolov8n.onnx",
        img_size=640,
        approx_gops=8.70,
    ),
)

MODEL_SPEC_MAP: Dict[str, ModelSpec] = {s.model_id: s for s in MODEL_SPECS}

SAMPLE_PHOTOS: Tuple[Dict[str, str], ...] = (
    {"filename": "bus.jpg", "label": "街景巴士 (bus.jpg)"},
    {"filename": "zidane.jpg", "label": "球星人物 (zidane.jpg)"},
)


def _runtime_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/opt/homebrew/bin:{env.get('PATH', '')}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    return env


def _decode_image_rgb_macos(img_path: pathlib.Path, img_size: int, task: str) -> np.ndarray:
    """Decode JPEG/PNG via macOS `sips` -> 24-bit BMP -> resized NHWC uint8 RGB (zero Pillow dep)."""
    with tempfile.TemporaryDirectory() as td:
        bmp_path = pathlib.Path(td) / "img.bmp"
        subprocess.run(
            ["sips", "-s", "format", "bmp", str(img_path), "--out", str(bmp_path)],
            check=True,
            capture_output=True,
        )
        raw = bmp_path.read_bytes()
        pix_off = struct.unpack_from("<I", raw, 10)[0]
        w, h = struct.unpack_from("<ii", raw, 18)
        bpp = struct.unpack_from("<H", raw, 28)[0]
        flip = h > 0
        h = abs(h)
        if bpp not in (24, 32):
            raise RuntimeError(f"Unsupported BMP bpp={bpp}")
        ch = bpp // 8
        stride = ((w * ch + 3) // 4) * 4
        arr = np.frombuffer(raw, dtype=np.uint8, offset=pix_off, count=h * stride).reshape(h, stride)
        bgr = arr[:, : w * ch].reshape(h, w, ch)
        if flip:
            bgr = bgr[::-1]
        rgb = bgr[:, :, [2, 1, 0]].copy()

    # Nearest/bilinear resize via NumPy
    ih, iw, _ = rgb.shape
    if task == "detect":
        scale = min(img_size / iw, img_size / ih)
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        ys = np.clip((np.arange(nh) * ih / nh).astype(np.int32), 0, ih - 1)
        xs = np.clip((np.arange(nw) * iw / nw).astype(np.int32), 0, iw - 1)
        resized = rgb[ys[:, None], xs[None, :]]
        canvas = np.full((img_size, img_size, 3), 114, dtype=np.uint8)
        py = (img_size - nh) // 2
        px = (img_size - nw) // 2
        canvas[py : py + nh, px : px + nw] = resized
        return canvas
    else:
        side = min(ih, iw)
        sy = (ih - side) // 2
        sx = (iw - side) // 2
        crop = rgb[sy : sy + side, sx : sx + side]
        ys = np.clip((np.arange(img_size) * side / img_size).astype(np.int32), 0, side - 1)
        xs = np.clip((np.arange(img_size) * side / img_size).astype(np.int32), 0, side - 1)
        return crop[ys[:, None], xs[None, :]]


def _preprocess_rgb_nhwc(rgb_u8: np.ndarray, task: str) -> np.ndarray:
    """Convert uint8 RGB (H, W, 3) -> normalized FP32 NHWC (1, H, W, 3) matching official model training."""
    x = rgb_u8.astype(np.float32) / 255.0
    if task == "classify":
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x[None, ...]  # (1, H, W, 3)


def _quantize_input_bytes(x_nhwc: np.ndarray, scale: float, zp: int, dtype: str) -> bytes:
    q = np.rint(x_nhwc.astype(np.float64) / float(scale)) + float(zp)
    if dtype == "UINT8":
        return np.clip(q, 0, 255).astype(np.uint8).tobytes()
    return np.clip(q, -128, 127).astype(np.int8).tobytes()


_BOTTLENECK_CN = {
    "AXI_LATENCY_BOUND": "AXI 读延迟受限",
    "AXI_BW_BOUND": "AXI 总线带宽受限",
    "COMPUTE_BOUND": "MXU 算力受限",
    "L1_CONFLICT_BOUND": "L1 存储体冲突受限",
    "PPU_VEC_BOUND": "PPU/VEC 后处理受限",
    "SYNC_BUBBLE_BOUND": "同步等待气泡受限",
    "FRONTEND_ISSUE_BOUND": "前端发射受限",
}


def _extract_ca_telemetry(npub_bytes: bytes, spec: ModelSpec) -> Dict[str, Any]:
    """Run 4T ASIC CA Model and extract structured 5-pipe, AXI burst & bottleneck telemetry."""
    ca = CaModel.from_sku("GEN1_4T", ca_preset="asic")
    ca_res = ca.simulate_npub(npub_bytes)
    total_cycles = max(1, int(ca_res.total_cycles))
    est_ms = total_cycles / 1e6  # 1.0 GHz = 1e6 cycles/ms
    est_fps = 1000.0 / est_ms
    # 4T peak = 4096 GOP/s = 4096 ops/cycle
    est_mfu = min(99.0, (spec.approx_gops * 1e9) / (total_cycles * 4096.0) * 100.0)
    hw_gops = round((ca_res.hw_macs * 2) / 1e9, 2)

    axi = ca_res.axi
    rd_bursts = max(1, int(axi.read_bursts))
    avg_rd_bytes = axi.read_bytes / rd_bursts
    avg_rd_beats = avg_rd_bytes / 32.0  # 256-bit AXI = 32 B/beat
    peak_bw = 32.0  # GEN1_4T LPDDR5 effective peak

    pipes_list = []
    pipe_map: Dict[str, Dict[str, Any]] = {}
    for pid, pm in ca_res.pipes.items():
        row = {
            "name": pid.name,
            "busy_cycles": int(pm.busy_cycles),
            "busy_m": round(pm.busy_cycles / 1e6, 2),
            "util_pct": round(pm.utilization * 100.0, 1),
            "wait_cycles": int(pm.wait_event_stall_cycles),
            "wait_pct": round(pm.wait_event_stall_cycles / total_cycles * 100.0, 1),
            "axi_stall_cycles": int(pm.axi_stall_cycles),
            "axi_stall_pct": round(pm.axi_stall_cycles / total_cycles * 100.0, 1),
            "l1_conflict_cycles": int(pm.l1_conflict_stall_cycles),
            "issued_cmds": int(pm.issued_cmds),
        }
        pipes_list.append(row)
        pipe_map[pid.name] = row

    b_code = ca_res.bottleneck_class.name
    b_cn = _BOTTLENECK_CN.get(b_code, b_code)
    mxu_u = pipe_map["MXU"]["util_pct"]
    tma_u = pipe_map["TMA_LD"]["util_pct"]
    if b_code == "AXI_LATENCY_BOUND":
        diag = (
            f"{b_cn}：TMA_LD 占总周期 {tma_u:.1f}%（发出 {axi.read_bursts / 1e4:.1f} 万次、平均仅 "
            f"{avg_rd_bytes:.0f} B / {avg_rd_beats:.1f} beat 的短读 Burst），实测读带宽仅 "
            f"{axi.achieved_rd_bw_gbps:.1f} / {peak_bw:.0f} GB/s，MXU 实际忙拍仅 {mxu_u:.1f}% —— "
            f"整网 MFU {est_mfu:.1f}% 与此物理瓶颈严格吻合。"
        )
    else:
        diag = (
            f"{b_cn}：MXU 忙拍占比 {mxu_u:.1f}%，TMA_LD 占比 {tma_u:.1f}%，"
            f"实测总带宽 {axi.achieved_total_bw_gbps:.1f} / {peak_bw:.0f} GB/s，整网 MFU {est_mfu:.1f}%。"
        )

    return {
        "est_4t_cycles": total_cycles,
        "est_4t_cycles_m": round(total_cycles / 1e6, 2),
        "est_4t_latency_ms": round(est_ms, 2),
        "est_4t_fps": round(est_fps, 1),
        "est_4t_mfu_pct": round(est_mfu, 1),
        "ca_detail": {
            "bottleneck_class": b_code,
            "bottleneck_cn": b_cn,
            "diagnosis": diag,
            "hw_gops": hw_gops,
            "approx_gops": spec.approx_gops,
            "axi": {
                "read_mb": round(axi.read_bytes / 1e6, 1),
                "write_mb": round(axi.write_bytes / 1e6, 1),
                "read_bursts": int(axi.read_bursts),
                "write_bursts": int(axi.write_bursts),
                "avg_rd_burst_bytes": round(avg_rd_bytes, 1),
                "avg_rd_burst_beats": round(avg_rd_beats, 2),
                "avg_rd_latency_cyc": round(axi.avg_rd_burst_latency, 1),
                "achieved_rd_bw_gbps": round(axi.achieved_rd_bw_gbps, 1),
                "achieved_total_bw_gbps": round(axi.achieved_total_bw_gbps, 1),
                "peak_bw_gbps": peak_bw,
                "bw_util_pct": round(axi.axi_bw_utilization * 100.0, 1),
                "peak_rd_outstanding": int(axi.peak_rd_outstanding),
            },
            "pipes": pipes_list,
        },
    }


def _build_comparison_row(spec: ModelSpec, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    cd = meta.get("ca_detail")
    if not cd:
        return None
    pmap = {p["name"]: p for p in cd["pipes"]}
    axi = cd["axi"]
    return {
        "model_id": spec.model_id,
        "title": spec.title,
        "insn_count": meta.get("insn_count", 0),
        "npub_mb": round(meta.get("npub_bytes", 0) / (1024 * 1024), 2),
        "cycles_m": meta.get("est_4t_cycles_m", 0),
        "latency_ms": meta.get("est_4t_latency_ms", 0),
        "fps": meta.get("est_4t_fps", 0),
        "mfu_pct": meta.get("est_4t_mfu_pct", 0),
        "mxu_util_pct": pmap.get("MXU", {}).get("util_pct", 0),
        "mxu_busy_m": pmap.get("MXU", {}).get("busy_m", 0),
        "tma_ld_util_pct": pmap.get("TMA_LD", {}).get("util_pct", 0),
        "tma_ld_busy_m": pmap.get("TMA_LD", {}).get("busy_m", 0),
        "read_mb": axi["read_mb"],
        "read_bursts": axi["read_bursts"],
        "avg_rd_burst_bytes": axi["avg_rd_burst_bytes"],
        "avg_rd_burst_beats": axi["avg_rd_burst_beats"],
        "achieved_rd_bw_gbps": axi["achieved_rd_bw_gbps"],
        "peak_bw_gbps": axi["peak_bw_gbps"],
        "bottleneck_cn": cd["bottleneck_cn"],
    }


class VisionDemoEngine:
    def __init__(self) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fp32_graphs: Dict[str, Tuple[Any, Any]] = {}
        self._smoke_bin: Optional[pathlib.Path] = None

    def _get_smoke_bin(self) -> pathlib.Path:
        if self._smoke_bin is None or not self._smoke_bin.is_file():
            self._smoke_bin = build_npu_mlp_smoke_binary()
        return self._smoke_bin

    def _cache_paths(self, model_id: str) -> Tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
        return (
            CACHE_DIR / f"{model_id}.npu.onnx",
            CACHE_DIR / f"{model_id}.npub",
            CACHE_DIR / f"{model_id}.meta.json",
        )

    def _collect_comparison_rows(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for spec in MODEL_SPECS:
            _, npub_p, meta_p = self._cache_paths(spec.model_id)
            if npub_p.is_file() and meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    row = _build_comparison_row(spec, meta)
                    if row is not None:
                        rows.append(row)
                except Exception:
                    pass
        return rows

    def status_payload(self) -> Dict[str, Any]:
        models = []
        for spec in MODEL_SPECS:
            _, npub_p, meta_p = self._cache_paths(spec.model_id)
            models.append(
                {
                    "id": spec.model_id,
                    "title": spec.title,
                    "subtitle": spec.subtitle,
                    "task": spec.task,
                    "img_size": spec.img_size,
                    "compiled": npub_p.is_file() and meta_p.is_file(),
                }
            )
        samples = [s for s in SAMPLE_PHOTOS if (MODELS_DIR / s["filename"]).is_file()]
        return {"models": models, "samples": samples, "comparison_rows": self._collect_comparison_rows()}

    def _build_calib_inputs(self, spec: ModelSpec, input_name: str) -> List[Dict[str, List[float]]]:
        samples: List[Dict[str, List[float]]] = []
        for s in SAMPLE_PHOTOS:
            p = MODELS_DIR / s["filename"]
            if p.is_file():
                try:
                    rgb = _decode_image_rgb_macos(p, spec.img_size, spec.task)
                    x = _preprocess_rgb_nhwc(rgb, spec.task)
                    samples.append({input_name: x.reshape(-1).tolist()})
                except Exception:
                    pass
        if not samples:
            rng = np.random.default_rng(42)
            x = rng.uniform(0.0, 1.0, size=(1, spec.img_size, spec.img_size, 3)).astype(np.float32)
            if spec.task == "classify":
                x = (x - IMAGENET_MEAN) / IMAGENET_STD
            samples.append({input_name: x.reshape(-1).tolist()})
        return samples

    def ensure_compiled(self, model_id: str) -> Tuple[pathlib.Path, Dict[str, Any], float]:
        if model_id not in MODEL_SPEC_MAP:
            raise ValueError(f"Unknown model_id={model_id!r}")
        spec = MODEL_SPEC_MAP[model_id]
        onnx_p, npub_p, meta_p = self._cache_paths(model_id)

        with self._lock:
            if onnx_p.is_file() and npub_p.is_file() and meta_p.is_file():
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if "ca_detail" not in meta:
                    meta.update(_extract_ca_telemetry(npub_p.read_bytes(), spec))
                    tmp_meta = meta_p.with_suffix(".meta.json.tmp")
                    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
                    tmp_meta.replace(meta_p)
                return npub_p, meta, 0.0

            src_onnx = MODELS_DIR / spec.src_filename
            if not src_onnx.is_file():
                raise FileNotFoundError(f"Missing pretrained model {src_onnx}. Run apps/vision_demo/fetch_models.py first.")

            t0 = time.perf_counter()
            if spec.task == "classify":
                npu_onnx_bytes, fp16_outs = prepare_resnet18_npu_onnx(src_onnx, spec.img_size)
                in_name = "data"
                qcfg = QuantConfig(
                    weight_granularity="per_channel",
                    act_symmetric=False,
                    calib_method="percentile",
                    calib_percentile=0.9995,
                    fp16_output_nodes=fp16_outs,
                )
            else:
                npu_onnx_bytes, fp16_outs = prepare_yolov8_npu_onnx(src_onnx, spec.img_size)
                in_name = "images"
                qcfg = QuantConfig(
                    weight_granularity="per_channel",
                    act_symmetric=False,
                    calib_method="percentile",
                    calib_percentile=0.9995,
                    fp16_output_nodes=fp16_outs,
                )

            onnx_p.write_bytes(npu_onnx_bytes)
            calib_inputs = self._build_calib_inputs(spec, in_name)
            npub_bytes, art = compile_onnx_to_npub(
                npu_onnx_bytes,
                calib_inputs,
                sku_name="GEN1_4T",
                quant_cfg=qcfg,
                model_name=spec.model_id,
            )

            # Run 4T ASIC CA Model once and cache telemetry + 5-pipe/AXI breakdown
            ca_info = _extract_ca_telemetry(npub_bytes, spec)

            in_td = art.graph_ir.tensors[in_name]
            offsets = art.schedule_ir.ext_base5_output_offsets()
            out_total = max(64, int(art.schedule_ir.ext_base5_total_bytes()))
            out_list = []
            for oname in art.graph_ir.subgraphs[0].outputs:
                td = art.graph_ir.tensors[oname]
                out_list.append(
                    {
                        "name": oname,
                        "offset": int(offsets[oname]),
                        "dtype": td.dtype,
                        "shape": list(td.shape),
                        "scale": float(td.quant.scale[0]) if td.quant and td.quant.scale else 1.0,
                        "zp": int(td.quant.zero_point[0]) if td.quant and td.quant.zero_point else 0,
                    }
                )

            meta = {
                "model_id": spec.model_id,
                "task": spec.task,
                "img_size": spec.img_size,
                "input": {
                    "name": in_name,
                    "shape": list(in_td.shape),
                    "dtype": in_td.dtype,
                    "scale": float(in_td.quant.scale[0]),
                    "zp": int(in_td.quant.zero_point[0]),
                },
                "outputs": out_list,
                "out_total_bytes": out_total,
                "npub_bytes": len(npub_bytes),
                "insn_count": len(art.program.insns),
                "npu_subgraphs": len(art.graph_ir.subgraphs),
                "arena_size": int(art.arena_size),
                "cap_mask_hex": hex(int(art.npub_header.req_cap_mask)),
                **ca_info,
            }

            tmp_npub = npub_p.with_suffix(".npub.tmp")
            tmp_npub.write_bytes(npub_bytes)
            tmp_npub.replace(npub_p)
            tmp_meta = meta_p.with_suffix(".meta.json.tmp")
            tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_meta.replace(meta_p)

            compile_s = round(time.perf_counter() - t0, 2)
            return npub_p, meta, compile_s

    def _get_fp32_graph(self, model_id: str) -> Tuple[Any, Any]:
        if model_id not in self._fp32_graphs:
            onnx_p, _, _ = self._cache_paths(model_id)
            gir, store = import_onnx(str(onnx_p))
            self._fp32_graphs[model_id] = (gir, store)
        return self._fp32_graphs[model_id]

    def _run_c_runtime_pv(self, npub_p: pathlib.Path, in_bytes: bytes, out_bytes: int) -> Tuple[bytes, int]:
        """Execute `.npub` via REAL Host C Runtime (`npu_mlp_smoke`) -> `PVBackend` -> `pv_worker.py`."""
        smoke_bin = self._get_smoke_bin()
        shm_mb = max(128, min(512, (npub_p.stat().st_size + len(in_bytes) + out_bytes) // (1024 * 1024) + 96))
        dev_cfg = f"worker={PV_WORKER_PY},python={PYTHON_BIN},shm_mb={shm_mb}"

        with tempfile.TemporaryDirectory() as td:
            in_p = pathlib.Path(td) / "in.bin"
            out_p = pathlib.Path(td) / "out.bin"
            in_p.write_bytes(in_bytes)
            proc = subprocess.run(
                [
                    str(smoke_bin),
                    "--backend",
                    "pv",
                    "--dev",
                    dev_cfg,
                    "--npub",
                    str(npub_p),
                    "--input",
                    str(in_p),
                    "--output",
                    str(out_p),
                    "--out-bytes",
                    str(out_bytes),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                env=_runtime_env(),
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Host C Runtime (PVBackend) failed (rc={proc.returncode}):\n"
                    f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
                )
            m = re.search(r"cycles=(\d+)", proc.stdout)
            pv_cycles = int(m.group(1)) if m else 0
            return out_p.read_bytes(), pv_cycles

    def _unpack_outputs(self, raw_out: bytes, meta: Dict[str, Any]) -> Dict[str, np.ndarray]:
        tensors: Dict[str, np.ndarray] = {}
        for o in meta["outputs"]:
            off = int(o["offset"])
            shape = tuple(o["shape"])
            n_el = int(np.prod(shape))
            if o["dtype"] == "FP16":
                arr = np.frombuffer(raw_out, dtype="<f2", count=n_el, offset=off).astype(np.float32)
            elif o["dtype"] == "UINT8":
                q = np.frombuffer(raw_out, dtype=np.uint8, count=n_el, offset=off).astype(np.float32)
                arr = (q - float(o["zp"])) * float(o["scale"])
            else:
                q = np.frombuffer(raw_out, dtype=np.int8, count=n_el, offset=off).astype(np.float32)
                arr = (q - float(o["zp"])) * float(o["scale"])
            tensors[o["name"]] = arr.reshape(shape)
        return tensors

    def infer(
        self,
        *,
        model_id: str,
        rgb_b64: str,
        img_size: int,
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        run_fp32_ref: bool = True,
    ) -> Dict[str, Any]:
        spec = MODEL_SPEC_MAP[model_id]
        if img_size != spec.img_size:
            raise ValueError(f"Expected img_size={spec.img_size} for {model_id}, got {img_size}")

        npub_p, meta, compile_s = self.ensure_compiled(model_id)

        raw_rgb = base64.b64decode(rgb_b64)
        expected = img_size * img_size * 3
        if len(raw_rgb) != expected:
            raise ValueError(f"Expected {expected} RGB bytes, got {len(raw_rgb)}")
        rgb_u8 = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(img_size, img_size, 3)
        x_nhwc = _preprocess_rgb_nhwc(rgb_u8, spec.task)

        in_meta = meta["input"]
        in_bytes = _quantize_input_bytes(x_nhwc, in_meta["scale"], in_meta["zp"], in_meta["dtype"])

        t0 = time.perf_counter()
        raw_out, _pv_cycles = self._run_c_runtime_pv(npub_p, in_bytes, int(meta["out_total_bytes"]))
        host_infer_s = round(time.perf_counter() - t0, 2)

        npu_outs = self._unpack_outputs(raw_out, meta)

        fp32_outs: Optional[Dict[str, np.ndarray]] = None
        if run_fp32_ref:
            gir, store = self._get_fp32_graph(model_id)
            fp32_all = _eval_graph_fp64_np(gir, store, {in_meta["name"]: x_nhwc.astype(np.float64)})
            fp32_outs = {o["name"]: np.asarray(fp32_all[o["name"]], dtype=np.float32).reshape(o["shape"]) for o in meta["outputs"]}

        resp: Dict[str, Any] = {
            "model_id": model_id,
            "task": spec.task,
            "telemetry": {
                "npub_bytes": meta["npub_bytes"],
                "insn_count": meta["insn_count"],
                "npu_subgraphs": meta["npu_subgraphs"],
                "cap_mask_hex": meta["cap_mask_hex"],
                "est_4t_cycles_m": meta["est_4t_cycles_m"],
                "est_4t_latency_ms": meta["est_4t_latency_ms"],
                "est_4t_fps": meta["est_4t_fps"],
                "est_4t_mfu_pct": meta["est_4t_mfu_pct"],
                "ca_detail": meta.get("ca_detail"),
                "host_infer_s": host_infer_s,
                "compile_s": compile_s,
            },
            "comparison_rows": self._collect_comparison_rows(),
        }

        if spec.task == "classify":
            oname = meta["outputs"][0]["name"]
            npu_logits = npu_outs[oname]
            resp["npu_topk"] = softmax_top_k(npu_logits, k=5)
            if fp32_outs is not None:
                fp32_logits = fp32_outs[oname]
                resp["fp32_topk"] = softmax_top_k(fp32_logits, k=5)
                cos, sqnr = cosine_and_sqnr(fp32_logits, npu_logits)
                top1_match = resp["npu_topk"][0]["class_id"] == resp["fp32_topk"][0]["class_id"]
                resp["accuracy"] = {
                    "cosine": cos,
                    "sqnr_db": sqnr,
                    "extra": "Top-1 一致 ✓" if top1_match else "Top-1 有差异",
                }
        else:
            npu_head_list = [npu_outs[name] for name in YOLOV8_HEAD_OUTPUTS]
            resp["npu_detections"] = decode_yolov8_heads(
                npu_head_list, img_size=img_size, conf_thresh=conf_thresh, iou_thresh=iou_thresh
            )
            if fp32_outs is not None:
                fp32_head_list = [fp32_outs[name] for name in YOLOV8_HEAD_OUTPUTS]
                resp["fp32_detections"] = decode_yolov8_heads(
                    fp32_head_list, img_size=img_size, conf_thresh=conf_thresh, iou_thresh=iou_thresh
                )
                npu_cat = np.concatenate([h.reshape(-1) for h in npu_head_list])
                fp32_cat = np.concatenate([h.reshape(-1) for h in fp32_head_list])
                cos, sqnr = cosine_and_sqnr(fp32_cat, npu_cat)
                resp["accuracy"] = {
                    "cosine": cos,
                    "sqnr_db": sqnr,
                    "extra": f"检出 NPU {len(resp['npu_detections'])} vs FP32 {len(resp['fp32_detections'])}",
                }
        return resp

    def verify_real_rtl(self, *, model_id: str) -> Dict[str, Any]:
        """Extract the REAL pretrained stem layer from the active model, compile `.npub`, and run
        REAL Verilator RTL (`PHYS_K0=8` & `PHYS_K0=2`) vs `PVBackend` through `libnpu_runtime_mac.a`."""
        spec = MODEL_SPEC_MAP[model_id]
        src_onnx = MODELS_DIR / spec.src_filename
        if not src_onnx.is_file():
            raise FileNotFoundError(f"Missing {src_onnx}")

        m = decode_onnx_file(str(src_onnx))
        inits = {i.name: i for i in m.graph.initializers}
        first_conv = next(n for n in m.graph.nodes if n.op_type == "Conv")
        w_init = inits[first_conv.inputs[1]]
        oc, ic, kh, kw = w_init.dims
        b_vals = list(inits[first_conv.inputs[2]].values) if len(first_conv.inputs) > 2 and first_conv.inputs[2] in inits else [0.0] * oc
        s_attr = first_conv.attributes.get("strides")
        p_attr = first_conv.attributes.get("pads")
        strides = list(s_attr.ints) if s_attr else [2, 2]
        pads = list(p_attr.ints) if p_attr else [kh // 2, kw // 2, kh // 2, kw // 2]

        # Build a 16x16 crop stem slice with the EXACT pretrained weights (fast < 1s Verilator RTL!)
        h_in, w_in = 16, 16
        h_out = (h_in + pads[0] + pads[2] - kh) // strides[0] + 1
        w_out = (w_in + pads[1] + pads[3] - kw) // strides[1] + 1

        slice_nodes = [
            OnnxNode(
                op_type="Conv",
                name="real_stem_conv",
                inputs=["X", "W", "B"],
                outputs=["Y_conv"],
                attributes={
                    "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[kh, kw]),
                    "strides": OnnxAttribute("strides", ATTR_INTS, ints=strides),
                    "pads": OnnxAttribute("pads", ATTR_INTS, ints=pads),
                },
            ),
            OnnxNode(op_type="Sigmoid", name="stem_sig", inputs=["Y_conv"], outputs=["Y_sig"], attributes={})
            if spec.task == "detect"
            else OnnxNode(op_type="Relu", name="stem_relu", inputs=["Y_conv"], outputs=["Y"], attributes={}),
        ]
        if spec.task == "detect":
            slice_nodes.append(
                OnnxNode(op_type="Mul", name="stem_silu", inputs=["Y_conv", "Y_sig"], outputs=["Y"], attributes={})
            )

        slice_model = OnnxModel(
            ir_version=7,
            opset_version=13,
            graph=OnnxGraph(
                name=f"{model_id}_real_stem_rtl_slice",
                inputs=[OnnxValueInfo("X", ONNX_DTYPE_FLOAT, [1, ic, h_in, w_in])],
                outputs=[OnnxValueInfo("Y", ONNX_DTYPE_FLOAT, [1, oc, h_out, w_out])],
                initializers=[
                    OnnxTensor("W", [oc, ic, kh, kw], ONNX_DTYPE_FLOAT, list(w_init.values)),
                    OnnxTensor("B", [oc], ONNX_DTYPE_FLOAT, b_vals),
                ],
                nodes=slice_nodes,
            ),
        )
        slice_onnx = encode_onnx_model(slice_model)

        rng = np.random.default_rng(2026)
        x_f = rng.uniform(0.0, 1.0, size=(1, h_in, w_in, ic)).astype(np.float32)
        npub_bytes, art = compile_onnx_to_npub(
            slice_onnx,
            [{"X": x_f.reshape(-1).tolist()}],
            sku_name="GEN1_4T",
            quant_cfg=QuantConfig(calib_method="minmax", act_symmetric=False),
        )

        sx = float(art.graph_ir.tensors["X"].quant.scale[0])
        zx = int(art.graph_ir.tensors["X"].quant.zero_point[0])
        x_q_bytes = _quantize_input_bytes(x_f, sx, zx, art.graph_ir.tensors["X"].dtype)
        x_q_list = list(np.frombuffer(x_q_bytes, dtype=np.int8 if art.graph_ir.tensors["X"].dtype == "INT8" else np.uint8).astype(int))
        y_ref = eval_graph_int8(art.graph_ir, art.quant_data, {"X": x_q_list})["Y"]
        exp_bytes = bytes(int(v) & 0xFF for v in y_ref)

        exe_k8 = build_runtime_e2e_binary(phys_k0=8, axi_data_w=256)
        exe_k2 = build_runtime_e2e_binary(phys_k0=2, axi_data_w=128)

        lines = [
            f"Model       : {spec.title} (真实预训练首层 Conv {kh}×{kw}, s={strides[0]}, C={ic}->{oc}, {h_in}×{w_in}->{h_out}×{w_out})",
            f"Activation  : {'SiLU (4 KB LUT_SRAM 0-ULP)' if spec.task == 'detect' else 'ReLU (PPU Stage 4)'}",
            f".npub       : {len(npub_bytes):,} B | {len(art.program.insns)} ISA insns | CAP_MASK={hex(int(art.npub_header.req_cap_mask))}",
            "------------------------------------------------------------------------",
        ]
        summary_parts = []
        rtl_rows = []
        with tempfile.TemporaryDirectory() as td:
            npub_p = pathlib.Path(td) / "slice.npub"
            in_p = pathlib.Path(td) / "in.bin"
            exp_p = pathlib.Path(td) / "exp.bin"
            npub_p.write_bytes(npub_bytes)
            in_p.write_bytes(x_q_bytes)
            exp_p.write_bytes(exp_bytes)

            for k0, axi_w, exe in ((8, 256, exe_k8), (2, 128, exe_k2)):
                out_sim = pathlib.Path(td) / f"sim_k{k0}.bin"
                proc = subprocess.run(
                    [str(exe), str(npub_p), str(in_p), str(exp_p), str(PV_WORKER_PY), str(k0), str(out_sim)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    env=_runtime_env(),
                )
                if proc.returncode != 0:
                    raise RuntimeError(f"Verilator RTL K0={k0} failed:\n{proc.stdout}\n{proc.stderr}")
                sim_line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                cyc_m = re.search(r"sim_cycles=(\d+)", proc.stdout)
                cyc_val = int(cyc_m.group(1)) if cyc_m else 0
                cyc_str = f"{cyc_val:,} cycles" if cyc_val else "OK"
                sku_lbl = "Gen-1 4T ASIC" if k0 == 8 else "KV260 FPGA Fold"
                lines.append(f"[PASS] {sku_lbl} (K0={k0}, {axi_w}b AXI): PV == Verilator RTL 逐字节 0-ULP 一致 ({len(exp_bytes):,} B) | {cyc_str}")
                if sim_line:
                    lines.append(f"       {sim_line[-1]}")
                summary_parts.append(f"K0={k0}: {cyc_str}")
                rtl_rows.append(
                    {
                        "sku": sku_lbl,
                        "phys_k0": k0,
                        "axi_bits": axi_w,
                        "sim_cycles": cyc_val,
                        "bytes_checked": len(exp_bytes),
                        "npub_bytes": len(npub_bytes),
                        "insns": len(art.program.insns),
                        "verdict": "0-ULP 逐字节一致",
                    }
                )

        slice_desc = (
            f"仅抽取 {spec.title} 第 1 层真实预训练权重（Conv {kh}×{kw}, s={strides[0]}, C={ic}→{oc} + "
            f"{'SiLU LUT' if spec.task == 'detect' else 'ReLU'}，裁切为 {h_in}×{w_in}→{h_out}×{w_out} 小切片）"
            "在 Verilator 中跑真 Verilog RTL 验真，非整网周期。"
        )
        return {
            "pass": True,
            "slice_desc": slice_desc,
            "rows": rtl_rows,
            "summary": "首层 16×16 切片 · " + " · ".join(summary_parts) + " · 0-ULP 逐字节一致",
            "report": "\n".join(lines),
        }
