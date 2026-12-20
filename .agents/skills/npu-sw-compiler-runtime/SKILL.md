---
name: npu-sw-compiler-runtime
description: >-
  Full-lifecycle NPU kernel library, 3-stage compiler (frontend/quant, scheduler/L1, codegen/.npub),
  and Host CPU Runtime/HAL/Driver engineering rules for Edge-AI NPU (Mac Sim + KV260 Linux + ASIC).
  Activate whenever writing, optimizing, or reviewing code/docs under sw/kernels/, sw/compiler/,
  or sw/runtime/.
---

# Edge-AI NPU 算子库、编译器与 Host Runtime 工程规范（v2.0）

## 一、工作目标与适用范围（Goal & Scope）

- **适用席位与目录**：`3.1` 算子库（`sw/kernels/`）、`3.2a/b/c` 三段式编译器（`sw/compiler/`）、`3.3` Host CPU Runtime/HAL/Driver（`sw/runtime/`）。
- **最终目标**：支持视觉 CNN（YOLOv8s）/ ViT 与 3B–10B 端侧 LLM（Qwen2.5-3B/10B）在 Mac 仿真、KV260 Linux 实板与 ASIC 量产平台上实现**一键编译、高 MFU 调度、Gen-2 20T 多核并行、安全多进程 Runtime** 与 `llama.cpp` / ONNX Runtime EP / vLLM / Linux `drivers/accel/` 商用接入。

---

## 二、核心工程铁律（What & How）

### 1. `GCC/ld ↔ libc` 终局职责边界（`DEC-I2-KRN-SCHED-BOUNDARY`）
- **`3.2a` 前端（通用规范化/量化 + 30% 可插拔 Macro-Pattern）**：通用硬件 `PPU` 尾融合（吃硬件能力表）与数学重写级宏融合插件（`FlashAttn / RMSNorm / RoPE / SwiGLU`）严格分家；新网络 pattern 增量挂载不污染底座。
- **`3.2b` 全局调度器（70% 固定通用 · 6 维全局优化）**：统一求解 ① 片上 L1/L2 驻留与跨层条带级联（驱动力为片上 SRAM 相对 DDR `>16×` 带宽与 `>20×` 能耗优势）；② 上下游 Layout 协同消转置；③ 跨算子流水重叠与 Gen-2 `TP4/DP4` 切分；④ 全片非 L1 稀缺资源（`ACC / LUT_SRAM / SCALAR_RF / 4-BG`）统筹；⑤ DDR Workspace 生命周期复用；⑥ 基于契约的全局 DP 策略择优（未命中特化策略自动降级 Tier-1 保底）。
- **`3.1` 两档算子策略库（5 项白盒契约 · 禁往结构堆布尔开关）**：每个算子族注册为 `OpFamily`，对外暴露 **5 项白盒契约**（① 几何依赖与 `Online Reduction` 1-Pass/2-Pass 属性；② Layout/Dtype 与权重打包回调；③ `ACC/LUT/AGU/SRF` 资源清单；④ `query_tactics(env)` 含 L1/DDR/5 管道细分耗时报价；⑤ PPU 吸附与多核切分声明），内部提供：
  - **Tier-1 通用任意 Shape 保底策略**：100% 算对，归约算子内置 **2-Pass 切 `N` Online Reduction 永不 OOM**，天然兜底动态 Shape；
  - **Tier-2 热点 Shape 极致特化策略池**：性能优先（含 `FlashAttention-2` 等专家超级核），每策略配几何图与独立盲测。
- **`3.2c` 后端静态链接器（100% 固定通用 · 类比 `ld`）**：接收符号指令段（`KernelSegment`），统一完成物理地址重定位、跨算子事件缝合（`EVT[6..14]` 与块内 `EVT[0..5]` 正交）、跨层 Shadow CSR LICM、形式化 0 死锁/0 溢出证明与 `.npub` 封装。
- **硬件耦合隔离**：优先从 `arch/configs/` SSOT 派生参数把硬件微架构改动隔离在 `L0`（详见 `npu-arch-ppa-model` 表 2-2）；硬件引擎流水深变更时同步校准 `cost_model.py`。

### 2. 混合精度、可配置量化与无环 CPU Fallback
- `GraphIR` 全目标承载 `INT8 / UINT8 / W4A8 / FP16 / BF16 / FP32` 混合精度及域边界量化/反量化；
- 量化粒度（`--wgt-quant`）、对称性、校准算法（`minmax / percentile / mse`）与 QAT 均通过 `npuc` CLI 开放可配，**严禁未经 PM/人类拍板写死单一算法**；
- LLM/视觉防崩塌：支持 SmoothQuant/AWQ 前置变换（FP32 等价校验 `< 1e-5`）与敏感层 `FP16/BF16` 回退；`3.2a` 与 `3.2b` 共享单一 `QuantSpec` SSOT；
- 不支持算子经 Union-Find 保持无环（DAG）切分至 CPU Fallback，NPU↔CPU 边界强制标准 Row-Major 布局（严禁向 CPU 泄漏 6D 分形私有权重格式）。

### 3. 确定性调度、Multi-Entry `.npub` 与静态零死锁门禁
- 矩阵乘统一 `(M, K, N)`；`cost_model` 显式建模 `A/B-Stationary`、跨块乒乓、跨 BG 冲突规避、视觉级联与 Gen-2 `TP4/DP4` + `CSR_EXT_AXI_ATTR` + `bcast_en=1`；同输入 + SKU 产出 100% 确定性主 Payload SHA-256（`--emit-debug` 符号段仅可剥离追加于尾部）；
- **Multi-Entry `.npub` & Paged KV**：Prefill 多桶 + Decode（`seq=1`）零拷贝共享只读权重段；实行**静态上界（证明 L1 与 0 死锁）+ 动态 `S[seq_pos]`（驱动循环与 KV 追加）**双轨校验；
- **L1 `pp_xor` 与抽象状态机门禁**：双缓冲强制 `pp_xor` 为 2 的幂且 `(base_line & pp_xor) == ((base_line + line_count - 1) & pp_xor) == 0` 互不重叠；`3.2c` 打包前强制静态证明 ① 5 管道无环死锁；② 任意拍 `EVT[i] ≤ 15`；③ `HALT` 前 `EVT == 0`；④ Gen-2 多核 `BARRIER` 次数/次序对称且带写可见栅栏；⑤ `rsvd(0) == 0` 与零写 `G0`；100% 由 `npu_isa_v1.jsonc` 编码。

### 4. Host Runtime、KV260 6 项真板铁律与安全多进程演进
- **Schema 同源与三轴兼容**：`npub_format.py` 与 `npu_npub.h / npub_loader.c` 由单一 Schema 派生并过双端一致性单测，落实 `npu-arch-ppa-model` 锁定的三轴版本协商，加载器强制段偏移防整数溢出与双 CRC32C 校验；
- **KV260 ARM64 真板 6 项硬自检**：① 64B Cache Line 对齐 + `sync_for_device/cpu`（EL0 禁 `DC IVAC`，仅 `DC CVAC/CIVAC` 或内核 `udmabuf/dma-buf`）；② 写 `DOORBELL` 前及清 `IRQ_STATUS` 后强制 `dsb sy`；③ MMIO `volatile` 有序访问；④ 全路径 48-bit `uint64_t` 经 `>4GB` 单测；⑤ Fault/超时遵循“先转储 Crash Dump → 再 `CSU_SOFT_RESET` → 等 `IDLE` → 复跑正常 Job”；⑥ 无环锁序（`hw_lock / dma_lock`）；
- **安全边界与高性能热路径**：`LinuxUioBackend` 限特权 Bring-up，量产 `drivers/accel/` 走 IOMMU 独立 IOVA、`GEM BO` 白名单与 `SIGKILL` 僵尸回收 + 片上清零；Decode 热路径（`seq_pos` + `EXT_BASE_3`）耗时 `< 5 μs`；`NpuHal` 冻结 `submit_async` 与 `dmabuf` 零拷贝原语；`llama.cpp` / ORT EP / vLLM 隔离在 `sw/runtime/frameworks/` 不污染 `libnpu_runtime`。

---

## 三、工作方式与完结门禁（Workflow & Done Gate）

1. **先详设、后编码、不擅拍板**：任何算子/Pass 编码前必先更新所属 LLD 独立专节（遵循 `npu-design-doc` v2.0）；涉及算法/开关策略拿不准时停下升级 PM/人类。
2. **完结自测与门禁**：本目录单测全绿（`sw/kernels`、`sw/compiler`、`sw/runtime`）+ 同步更新详设并跑通 `scripts/render_docs_html.py` 与 `scripts/check_workflow.py --seat <seat> --base main`。
