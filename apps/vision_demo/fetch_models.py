#!/usr/bin/env python3
"""Download official pretrained Vision ONNX models, class labels, and real sample photos.

All large binary assets are stored under `build/vision_demo_models/` (gitignored) so the
repository remains clean while giving users instant access to real pretrained ResNet-18
and YOLOv8n/YOLOv8s weights.
"""
from __future__ import annotations

import pathlib
import sys
import urllib.request
from typing import Dict, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "build" / "vision_demo_models"

ASSETS: Dict[str, Tuple[str, int]] = {
    "resnet18-v1-7.onnx": (
        "https://github.com/onnx/models/raw/main/validated/vision/classification/resnet/model/resnet18-v1-7.onnx",
        40_000_000,
    ),
    "yolov8n.onnx": (
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
        10_000_000,
    ),
    "yolov8s.onnx": (
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8s.onnx",
        40_000_000,
    ),
    "imagenet_classes.json": (
        "https://huggingface.co/datasets/huggingface/label-files/resolve/main/imagenet-1k-id2label.json",
        20_000,
    ),
    "bus.jpg": (
        "https://ultralytics.com/images/bus.jpg",
        50_000,
    ),
    "zidane.jpg": (
        "https://ultralytics.com/images/zidane.jpg",
        20_000,
    ),
}


def ensure_assets(only: Tuple[str, ...] = ()) -> pathlib.Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    targets = only if only else tuple(ASSETS.keys())
    for name in targets:
        url, min_bytes = ASSETS[name]
        dst = MODELS_DIR / name
        if dst.is_file() and dst.stat().st_size >= min_bytes:
            print(f"[ok] cached {dst.name} ({dst.stat().st_size:,} B)")
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        print(f"[dl] {name} <- {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Edge-AI-NPU-Demo/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        if tmp.stat().st_size < min_bytes:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded {name} smaller than expected ({min_bytes} B)")
        tmp.replace(dst)
        print(f"[ok] downloaded {dst.name} ({dst.stat().st_size:,} B)")
    return MODELS_DIR


if __name__ == "__main__":
    ensure_assets(tuple(sys.argv[1:]))
