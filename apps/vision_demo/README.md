# Edge-AI NPU Phase 2A 交互式视觉体验 App（`apps/vision_demo`）

> **定位**：面向开发者与终端用户的本地可交互 NPU 视觉演示应用（对齐 `docs/project_plan.md` 与 `docs/assets/npu_project_roadmap_gantt.svg` 的 `Iter-2A` 交付目标）。上传任意真实照片或选择样例图，即可完整走通 **真实官方预训练 ONNX → `npuc` 静态编译 `.npub` → Host C Runtime (`libnpu_runtime_mac.a`) → `PVBackend`（及可选真实 Verilator RTL 0-ULP 校验）**，并直观对比 **NPU INT8/FP16 vs. CPU FP32 参考结果** 以及 **4T NPU 芯片周期/FPS/MFU/带宽透视**。

---

## 1. 架构与真实数据流（零虚假桩 · 全链路真跑）

```
浏览器前端（HTML5 Canvas + 零依赖单页 UI）
  ├─ 拖拽/上传任意 JPG/PNG/WebP 或选择样例图（bus.jpg / zidane.jpg 等）
  ├─ 浏览器原生解码 + Letterbox (YOLOv8) / Center-Crop Resize (ResNet-18) -> 原始 RGB 字节流
  └─ POST /api/infer  ──►  apps/vision_demo/server.py（Python 标准库 ThreadingHTTPServer）
                              │
                              ├─ 1. 模型准备与编译缓存（build/vision_demo_cache/*.npub）
                              │     • 官方预训练 resnet18-v1-7.onnx（ImageNet-1K, 224×224）
                              │     • 官方预训练 yolov8n.onnx / yolov8s.onnx（COCO-80, 320×320 或 640×640）
                              │     • 真实调用 sw/compiler/backend/codegen.py (compile_onnx_to_npub)
                              │       生成含 128 B Header + 双 CRC32 + 64-bit ISA 的 .npub（1 个 NPU 单子图）
                              │
                              ├─ 2. 真实 NPU 执行链路（Host C Runtime → PVBackend）
                              │     • 调用已编译的 C/C++ Runtime 桥接程序（链接 libnpu_runtime_mac.a）
                              │     • 执行 npu_load_npub -> npu_submit -> pv_worker.py (Bit-Exact PVModel)
                              │     • 输出 INT8/FP16 原始张量 + Host CPU 后处理（Top-5 Softmax / DFL+NMS）
                              │
                              ├─ 3. 并排精度对照（CPU FP32 Golden Reference）
                              │     • 同一张输入图跑 sw/compiler/midend/graph_interpreter.py FP64 参考前向
                              │     • 实时计算 Top-5 吻合度 / 检测框 IoU / Cosine / SQNR (dB)
                              │
                              ├─ 4. 4T NPU 硬件遥测（CA Model + .npub 元数据）
                              │     • .npub 体积、ISA 指令条数、NPU 子图数（100% 单子图零中途 CPU 回退）
                              │     • verif/ca_model (GEN1_4T @ 1.0 GHz) 预测周期、推理延迟 (ms)、FPS、MFU (%)
                              │
                              └─ 5. 一键真实 Verilator RTL 0-ULP 验真（POST /api/rtl_verify）
                                    • 抽取当前模型的真实首层/代表切片编译成 .npub
                                    • 经同一 Host C Runtime 分别跑 PVBackend 与 Verilator SimBackend (PHYS_K0=8/2)
                                    • 返回逐字节 0-ULP 校验结论与实测硬件时钟周期
```

---

## 2. 支持的真实预训练模型档位

| 模型档位 ID | 源模型（官方预训练权重） | 输入尺寸 | 任务与输出 | NPU 卸载结构 |
| :--- | :--- | :---: | :--- | :--- |
| **`resnet18_224`** | ONNX Model Zoo `resnet18-v1-7.onnx`（ImageNet-1K） | `224×224` | 1000 类图像分类（Top-5 概率条） | 1 个 NPU 单子图（`GAP → DWConv 7×7`, `FC → Conv 1×1 FP16`） |
| **`yolov8n_320`** | Ultralytics `yolov8n.onnx`（COCO-80） | `320×320` | 80 类目标检测（快速实时交互默认档） | 1 个 NPU 单子图（Backbone + Neck + 6 Detect Heads `FP16`，Host DFL+NMS） |
| **`yolov8n_640`** | Ultralytics `yolov8n.onnx`（COCO-80） | `640×640` | 80 类目标检测（高清全分辨率） | 同上（640×640 全尺寸，8400 锚点） |
| **`yolov8s_320`** | Ultralytics `yolov8s.onnx`（COCO-80） | `320×320` | 80 类目标检测（`YOLOv8s` 大模型快速档） | 同上（43 MB 权重） |

---

## 3. 快速启动方式

```bash
# 1. 下载官方预训练 ONNX 权重与样例图（首次运行自动缓存至 build/vision_demo_models/）
.venv/bin/python apps/vision_demo/fetch_models.py

# 2. 启动本地交互 Web App（默认 http://127.0.0.1:8765）
.venv/bin/python apps/vision_demo/server.py --port 8765
```

打开浏览器访问 `http://127.0.0.1:8765`，即可拖入任意本地图片体验真实 Edge-AI NPU 全栈推理！
