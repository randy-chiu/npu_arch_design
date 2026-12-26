"""COCO-80 & ImageNet-1K labels, real pretrained ONNX NPU lowering, and Host CPU postprocessing."""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from sw.compiler.frontend.onnx_proto import (
    ATTR_INT,
    ATTR_INTS,
    ONNX_DTYPE_FLOAT,
    OnnxAttribute,
    OnnxNode,
    OnnxTensor,
    OnnxValueInfo,
    decode_onnx_file,
    encode_onnx_model,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "build" / "vision_demo_models"

COCO_CLASSES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

YOLOV8_HEAD_OUTPUTS: Tuple[str, ...] = (
    "/model.22/cv2.0/cv2.0.2/Conv_output_0",  # P3 reg (stride 8, 64 ch = 4*16 DFL)
    "/model.22/cv3.0/cv3.0.2/Conv_output_0",  # P3 cls (stride 8, 80 ch)
    "/model.22/cv2.1/cv2.1.2/Conv_output_0",  # P4 reg (stride 16, 64 ch)
    "/model.22/cv3.1/cv3.1.2/Conv_output_0",  # P4 cls (stride 16, 80 ch)
    "/model.22/cv2.2/cv2.2.2/Conv_output_0",  # P5 reg (stride 32, 64 ch)
    "/model.22/cv3.2/cv3.2.2/Conv_output_0",  # P5 cls (stride 32, 80 ch)
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_IMAGENET_CACHE: List[str] | None = None


def load_imagenet_labels() -> List[str]:
    global _IMAGENET_CACHE
    if _IMAGENET_CACHE is not None:
        return _IMAGENET_CACHE
    p = MODELS_DIR / "imagenet_classes.json"
    if p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8"))
        labels = [raw.get(str(i), f"class_{i}") for i in range(1000)]
    else:
        labels = [f"class_{i}" for i in range(1000)]
    _IMAGENET_CACHE = labels
    return labels


def prepare_resnet18_npu_onnx(src_path: pathlib.Path, img_size: int = 224) -> Tuple[bytes, Tuple[str, ...]]:
    """Lower official ONNX Model Zoo `resnet18-v1-7.onnx` to 100% pure-NPU single-subgraph ONNX.

    Preserves 100% exact pretrained weights & BN statistics:
      - Pins dynamic batch dim -1 -> 1.
      - Lowers `GlobalAveragePool` ([1, 512, H/32, W/32]) -> mathematically identical `DWConv(k=H/32, w=1/(k*k))`.
      - Lowers `Flatten + Gemm(512 -> 1000)` -> mathematically identical `1x1 Conv2D(512 -> 1000)` so the
        entire network stays 4D NHWC inside 1 single NPU subgraph with zero CPU fallback.
    """
    m = decode_onnx_file(str(src_path))
    for inp in m.graph.inputs:
        if inp.name == "data":
            inp.dims = [1, 3, img_size, img_size]
    gap_k = img_size // 32
    inits = {i.name: i for i in m.graph.initializers}
    new_nodes: List[OnnxNode] = []
    flat_in: str | None = None
    flat_out: str | None = None
    out_name = m.graph.outputs[0].name

    for n in m.graph.nodes:
        if n.op_type == "GlobalAveragePool":
            w_name = f"{n.name}__gap_dw_w"
            b_name = f"{n.name}__gap_dw_b"
            inits[w_name] = OnnxTensor(
                w_name,
                [512, 1, gap_k, gap_k],
                ONNX_DTYPE_FLOAT,
                [1.0 / float(gap_k * gap_k)] * (512 * gap_k * gap_k),
            )
            inits[b_name] = OnnxTensor(b_name, [512], ONNX_DTYPE_FLOAT, [0.0] * 512)
            new_nodes.append(
                OnnxNode(
                    op_type="Conv",
                    name=f"{n.name}__dwconv",
                    inputs=[n.inputs[0], w_name, b_name],
                    outputs=list(n.outputs),
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[gap_k, gap_k]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                        "group": OnnxAttribute("group", ATTR_INT, i=512),
                    },
                )
            )
        elif n.op_type == "Flatten":
            flat_in = n.inputs[0]
            flat_out = n.outputs[0]
        elif n.op_type == "Gemm" and flat_in is not None and n.inputs[0] == flat_out:
            w_init = inits[n.inputs[1]]
            w_conv = f"{n.inputs[1]}__conv1x1"
            inits[w_conv] = OnnxTensor(w_conv, [1000, 512, 1, 1], ONNX_DTYPE_FLOAT, list(w_init.values))
            new_nodes.append(
                OnnxNode(
                    op_type="Conv",
                    name=f"{n.name}__conv1x1",
                    inputs=[flat_in, w_conv, n.inputs[2]],
                    outputs=list(n.outputs),
                    attributes={
                        "kernel_shape": OnnxAttribute("kernel_shape", ATTR_INTS, ints=[1, 1]),
                        "strides": OnnxAttribute("strides", ATTR_INTS, ints=[1, 1]),
                        "pads": OnnxAttribute("pads", ATTR_INTS, ints=[0, 0, 0, 0]),
                    },
                )
            )
        else:
            new_nodes.append(n)

    used_inits = {x for n in new_nodes for x in n.inputs}
    m.graph.nodes = new_nodes
    m.graph.initializers = [v for k, v in inits.items() if k in used_inits]
    m.graph.outputs = [OnnxValueInfo(out_name, ONNX_DTYPE_FLOAT, [1, 1000, 1, 1])]
    return encode_onnx_model(m), (out_name,)


def prepare_yolov8_npu_onnx(src_path: pathlib.Path, img_size: int = 320) -> Tuple[bytes, Tuple[str, ...]]:
    """Lower official Ultralytics `yolov8n/s.onnx` to 100% pure-NPU Backbone+Neck+6-Head ONNX.

    Preserves 100% exact pretrained COCO weights:
      - Slices at the 6 Detect Head outputs (P3/P4/P5 reg 64ch + cls 80ch) so Host CPU runs DFL+NMS
        (matches frozen Phase 2A-2 Option A architecture: single NPU subgraph, 0 mid-graph CPU fallback).
      - Lowers each C2f `Conv(2C) -> SiLU -> Split(C, C)` into two mathematically identical half-width
        `Conv(C) -> SiLU` branches (exact same MAC count, zero extra DDR copy, N0=16 aligned).
    """
    m = decode_onnx_file(str(src_path))
    prod = {o: n for n in m.graph.nodes for o in n.outputs}
    keep_names = set()
    stack = list(YOLOV8_HEAD_OUTPUTS)
    while stack:
        t = stack.pop()
        if t in prod and prod[t].name not in keep_names:
            keep_names.add(prod[t].name)
            for x in prod[t].inputs:
                if x:
                    stack.append(x)

    nodes = [n for n in m.graph.nodes if n.name in keep_names]
    inits = {i.name: i for i in m.graph.initializers}
    prod_map = {o: n for n in nodes for o in n.outputs}

    new_nodes: List[OnnxNode] = []
    for n in nodes:
        if n.op_type == "Split" and len(n.outputs) == 2:
            mul_n = prod_map[n.inputs[0]]
            a, b = prod_map[mul_n.inputs[0]], prod_map[mul_n.inputs[1]]
            sig_n, conv_n = (a, b) if a.op_type == "Sigmoid" else (b, a)
            w_init = inits[conv_n.inputs[1]]
            b_init = inits[conv_n.inputs[2]]
            oc, ic, kh, kw = w_init.dims
            half = oc // 2
            per_oc = ic * kh * kw
            drop = {conv_n.name, sig_n.name, mul_n.name}
            new_nodes = [x for x in new_nodes if x.name not in drop]
            for idx, out_name in enumerate(n.outputs):
                w_name = f"{conv_n.inputs[1]}__split{idx}"
                b_name = f"{conv_n.inputs[2]}__split{idx}"
                inits[w_name] = OnnxTensor(
                    w_name,
                    [half, ic, kh, kw],
                    ONNX_DTYPE_FLOAT,
                    list(w_init.values[idx * half * per_oc : (idx + 1) * half * per_oc]),
                )
                inits[b_name] = OnnxTensor(
                    b_name,
                    [half],
                    ONNX_DTYPE_FLOAT,
                    list(b_init.values[idx * half : (idx + 1) * half]),
                )
                c_out = f"{conv_n.name}__s{idx}_conv"
                s_out = f"{conv_n.name}__s{idx}_sig"
                new_nodes.append(
                    OnnxNode(
                        op_type="Conv",
                        name=f"{conv_n.name}__s{idx}",
                        inputs=[conv_n.inputs[0], w_name, b_name],
                        outputs=[c_out],
                        attributes=dict(conv_n.attributes),
                    )
                )
                new_nodes.append(
                    OnnxNode(
                        op_type="Sigmoid",
                        name=f"{sig_n.name}__s{idx}",
                        inputs=[c_out],
                        outputs=[s_out],
                        attributes={},
                    )
                )
                new_nodes.append(
                    OnnxNode(
                        op_type="Mul",
                        name=f"{mul_n.name}__s{idx}",
                        inputs=[c_out, s_out],
                        outputs=[out_name],
                        attributes={},
                    )
                )
        else:
            new_nodes.append(n)

    used_inits = {x for n in new_nodes for x in n.inputs}
    m.graph.nodes = new_nodes
    m.graph.initializers = [v for k, v in inits.items() if k in used_inits]
    m.graph.inputs[0].dims = [1, 3, img_size, img_size]
    s3, s4, s5 = img_size // 8, img_size // 16, img_size // 32
    m.graph.outputs = [
        OnnxValueInfo(YOLOV8_HEAD_OUTPUTS[0], ONNX_DTYPE_FLOAT, [1, 64, s3, s3]),
        OnnxValueInfo(YOLOV8_HEAD_OUTPUTS[1], ONNX_DTYPE_FLOAT, [1, 80, s3, s3]),
        OnnxValueInfo(YOLOV8_HEAD_OUTPUTS[2], ONNX_DTYPE_FLOAT, [1, 64, s4, s4]),
        OnnxValueInfo(YOLOV8_HEAD_OUTPUTS[3], ONNX_DTYPE_FLOAT, [1, 80, s4, s4]),
        OnnxValueInfo(YOLOV8_HEAD_OUTPUTS[4], ONNX_DTYPE_FLOAT, [1, 64, s5, s5]),
        OnnxValueInfo(YOLOV8_HEAD_OUTPUTS[5], ONNX_DTYPE_FLOAT, [1, 80, s5, s5]),
    ]
    return encode_onnx_model(m), YOLOV8_HEAD_OUTPUTS


def softmax_top_k(logits: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
    x = np.asarray(logits, dtype=np.float64).reshape(-1)
    x = x - np.max(x)
    exp_x = np.exp(x)
    probs = exp_x / np.sum(exp_x)
    labels = load_imagenet_labels()
    top_idx = np.argsort(-probs)[:k]
    return [
        {
            "class_id": int(idx),
            "label": labels[int(idx)] if int(idx) < len(labels) else f"class_{int(idx)}",
            "prob": round(float(probs[int(idx)]), 5),
            "logit": round(float(logits.reshape(-1)[int(idx)]), 4),
        }
        for idx in top_idx
    ]


def decode_yolov8_heads(
    heads_nhwc: Sequence[np.ndarray],
    img_size: int,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    max_det: int = 50,
) -> List[Dict[str, Any]]:
    """Host CPU DFL (reg_max=16) + Anchor-Free Box Decode + Class-Aware NMS on 6 NHWC heads.

    Expects `heads_nhwc` in order: [P3_reg, P3_cls, P4_reg, P4_cls, P5_reg, P5_cls],
    each shaped (1, H, W, C) or (H, W, C).
    """
    strides = (8, 16, 32)
    bins = np.arange(16, dtype=np.float32)
    all_boxes: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_cids: List[np.ndarray] = []

    for scale_idx, stride in enumerate(strides):
        reg = np.asarray(heads_nhwc[2 * scale_idx], dtype=np.float32)
        cls = np.asarray(heads_nhwc[2 * scale_idx + 1], dtype=np.float32)
        if reg.ndim == 4:
            reg = reg[0]
        if cls.ndim == 4:
            cls = cls[0]
        h, w, _ = reg.shape
        # Sigmoid class scores
        cls_clip = np.clip(cls, -40.0, 40.0)
        probs = 1.0 / (1.0 + np.exp(-cls_clip))  # (H, W, 80)
        best_cid = np.argmax(probs, axis=-1)
        best_score = np.take_along_axis(probs, best_cid[..., None], axis=-1)[..., 0]

        ys, xs = np.where(best_score >= conf_thresh)
        if ys.size == 0:
            continue

        # DFL decode only for surviving cells (fast!)
        sel_reg = reg[ys, xs].reshape(-1, 4, 16)
        sel_reg = sel_reg - np.max(sel_reg, axis=-1, keepdims=True)
        e = np.exp(sel_reg)
        dist = np.sum((e / np.sum(e, axis=-1, keepdims=True)) * bins, axis=-1)  # (N, 4) = l,t,r,b

        cx = xs.astype(np.float32) + 0.5
        cy = ys.astype(np.float32) + 0.5
        x1 = np.clip((cx - dist[:, 0]) * stride, 0.0, float(img_size))
        y1 = np.clip((cy - dist[:, 1]) * stride, 0.0, float(img_size))
        x2 = np.clip((cx + dist[:, 2]) * stride, 0.0, float(img_size))
        y2 = np.clip((cy + dist[:, 3]) * stride, 0.0, float(img_size))

        all_boxes.append(np.stack([x1, y1, x2, y2], axis=-1))
        all_scores.append(best_score[ys, xs])
        all_cids.append(best_cid[ys, xs])

    if not all_boxes:
        return []

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    cids = np.concatenate(all_cids, axis=0)

    # Class-aware greedy NMS
    keep: List[int] = []
    for cid in np.unique(cids):
        idxs = np.where(cids == cid)[0]
        order = idxs[np.argsort(-scores[idxs])]
        while order.size > 0:
            cur = int(order[0])
            keep.append(cur)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[cur, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[cur, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[cur, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[cur, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_c = max(0.0, float((boxes[cur, 2] - boxes[cur, 0]) * (boxes[cur, 3] - boxes[cur, 1])))
            area_r = np.maximum(0.0, (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]))
            iou = inter / (area_c + area_r - inter + 1e-9)
            order = rest[iou <= iou_thresh]

    keep.sort(key=lambda idx: float(scores[idx]), reverse=True)
    keep = keep[:max_det]
    return [
        {
            "class_id": int(cids[i]),
            "label": COCO_CLASSES[int(cids[i])] if int(cids[i]) < len(COCO_CLASSES) else f"cls_{int(cids[i])}",
            "score": round(float(scores[i]), 4),
            "box": [round(float(v), 1) for v in boxes[i].tolist()],  # [x1, y1, x2, y2] in img_size coords
        }
        for i in keep
    ]


def cosine_and_sqnr(ref: np.ndarray, got: np.ndarray) -> Tuple[float, float]:
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    dot = float(np.dot(r, g))
    nr = float(np.linalg.norm(r))
    ng = float(np.linalg.norm(g))
    cos = dot / (nr * ng) if nr > 0.0 and ng > 0.0 else 0.0
    err2 = float(np.sum((r - g) ** 2))
    sig2 = float(np.sum(r ** 2))
    sqnr = 120.0 if err2 <= 1e-30 else (10.0 * math.log10(sig2 / err2) if sig2 > 0.0 else 0.0)
    return round(cos, 6), round(sqnr, 2)
