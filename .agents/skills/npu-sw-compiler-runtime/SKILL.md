---
name: npu-sw-compiler-runtime
description: >-
  Full-lifecycle NPU kernel library, 3-stage compiler (frontend/quant, scheduler/L1, codegen/.npub),
  and Host CPU Runtime/HAL/Driver engineering rules for Edge-AI NPU (Mac Sim + KV260 Linux + ASIC).
  Activate whenever writing, optimizing, or reviewing code/docs under sw/kernels/, sw/compiler/,
  or sw/runtime/.
---

# Edge-AI NPU 全生命周期算子库、编译器与 Host Runtime 工程规范（v1.1）

本 Skill 面向 `3.1 / 3.2a / 3.2b / 3.2c / 3.3` 软件全栈团队，锚定项目**最终目标**：支持视觉 CNN（YOLOv8s）/ ViT 与 3B–10B 端侧 LLM（Qwen2.5-3B/10B）的一键编译、高 MFU 调度、Gen-2 20T 多核切分、安全多进程 Runtime 与 `llama.cpp` / ONNX Runtime EP / vLLM / Linux `drivers/accel/` 商用演进。

---

## 一、 全栈分层解耦、强类型契约与防量化崩塌红线

1. **严格单向依赖与强类型 `TileSpec` 演进**：
   - 单向流：`3.2a（前端/量化）→ GraphIR → 3.2b（调度/L1）→ ScheduleIR / TileSpec → 3.1（微核模板）→ 3.2c（同步/CSR/SSOT 编码/.npub）→ 3.3（Host Runtime/HAL）`；
   - **禁止无类型逃生舱耦合**：新增复杂算子族（Conv2D Im2Col / DWConv / FlashAttention / RoPE / RMSNorm / SwiGLU / W4A8）时，禁止塞入无类型 `TileSpec.extra`，必须冻结版本化强类型子结构并纳入 `TileSpec.validate()`；
   - **全片片上资源分区契约**：除 L1 与双 Bank `ACC` 外，显式锁死 `SCALAR_RF (S0..S255)` 分区（Runtime Control Slot / 编译器循环槽 / Kernel 暂存槽隔离）与 8-Bank `LUT_SRAM` 归属（`3.2b` 分配、`3.2c` 校验 `TMA_LOAD_2D` 写后事件同步再 `VEC_SFU` 读）。
2. **全目标混合精度、量化防崩塌与无环 CPU Fallback**：
   - `GraphIR` 全目标承载 `INT8 / UINT8 / W4A8 / FP16 / BF16 / FP32` 混合精度与域边界量化/反量化；
   - 量化粒度、对称性、校准算法（`minmax / percentile / mse`）与 QAT 均通过 `npuc` CLI 开放可配，**严禁未经 PM/人类拍板写死单一算法**；
   - **LLM/视觉防精度崩塌**：支持离群值抑制前置变换（SmoothQuant 等效权重吸收或 AWQ/GPTQ 通道缩放，并在 FP32 解释器做 `< 1e-5` 等价性校验）与**敏感层 FP16/BF16 混合精度回退**（`lm_head`/Softmax/RMSNorm/YOLOv8s Detect/DWConv），`3.2a` 与 `3.2b` `weight_packer`/`CSR_WGT_DEQUANT` 共享单一 `QuantSpec` SSOT；
   - 不支持算子经 Union-Find 保持无环（DAG）显式切分给 CPU Fallback，且 NPU↔CPU 切分边界强制为标准 Row-Major 布局（严禁向 CPU 泄漏私有分形权重布局）。

## 二、 极致调度、Multi-Entry `.npub`、多核与静态零死锁铁律

1. **解析代价模型、Multi-Entry 与动态/静态双轨校验（`3.2b / 3.2c`）**：
   - 全仓矩阵乘维度统一为 **`(M, K, N)`**；显式建模 `A/B-Stationary`、跨块乒乓、跨 BG 冲突规避、视觉层间 L1 Cascading 及 Gen-2 TP4（Head/N 切分 + L2 AllReduce）/ DP4 + `CSR_EXT_AXI_ATTR`（防流式污染 L2）+ `bcast_en=1` 权重广播；
   - 硬件引擎流水拍数升级时，强制与 `2.1` / `1.4` 同步校准 `cost_model.py`；相同输入 + SKU 参数产出 100% 确定性主 Payload SHA-256；
   - **Multi-Entry `.npub` & Paged KV-Cache**：支持 Prefill 多桶（`seq∈{32,128,512,…}`）+ Chunked Prefill + Decode（`seq=1`）**零拷贝共享单一只读权重段**；`3.2b/3.2c` 实行**静态上界（用于 L1 Arena 与零死锁/溢出静态证明）+ 动态 `S[seq_pos]`（用于 `LoopSpec`/`TMA_KV_APPEND`/Causal Mask）**双轨校验。
2. **L1 `pp_xor`、5 管道与跨核 `BARRIER` 静态零死锁门禁**：
   - 双缓冲 `L1Slice` 强制 `pp_xor` 为 2 的幂、`(base_line & pp_xor) == 0`、`((base_line + line_count - 1) & pp_xor) == 0`，展开区间互不重叠且不越界；
   - `3.2c` 打包前强制通过抽象状态机校验：① 单核 5 管道无环死锁；② 任意拍 `EVT[i] ≤ 15`；③ `HALT` 前 `EVT[0..15] == 0`；④ Gen-2 多核 `core_mask` 内全部核的 **`BARRIER` 出现次数与次序严格对称**且带写可见栅栏；⑤ `rsvd(0) == 0` 与零写 `G0: CSR_EXT_BASE` 指令；100% 由 `npu_isa_v1.jsonc` 驱动零手写魔数。

## 三、 Host Runtime、安全隔离、三轴版本兼容与全栈可观测性

1. **三轴语义化版本兼容与 Schema 同源（消除 Python/C 漂移）**：
   - 解耦 **`isa_major.minor` + `req_cap_mask`（位图包含协商）**、**`npub_format_ver`（可扩展 Section Table）** 与 **`runtime_abi_ver`（C 结构体 `struct_size` + 符号版本）**，硬保 Gen-1 `.npub` 在 Gen-2 硬件与新版 Runtime 前向运行（严禁仅凭精确 `isa_sha256` 拒载兼容资产）；
   - `npub_format.py` 与 `npu_npub.h` / `npub_loader.c` 由单一 Schema 派生并过双端一致性单测，加载器强制对段偏移/长度做防整数溢出校验 + 双 CRC32C 校验。
2. **KV260 ARM64 真板 6 项硬自检清单 & 安全多进程沙箱**：
   - ① DMA 64B Cache Line 对齐 + `sync_for_device/cpu`（EL0 禁 `DC IVAC`，仅 `DC CVAC/CIVAC` 或内核 `udmabuf/dma-buf` 同步）；② 写 `DOORBELL` 前及清 `IRQ_STATUS` 后强制 `dsb sy`；③ MMIO 统一 `volatile` 有序访问；④ 全路径 48-bit `uint64_t` 经 `>4GB` 单测防截断；⑤ 超时/Fault 遵循**“先转储 Crash Dump（`fault_pc`/算子反查/`irq_status`/CSR）→ 再 `CSU_SOFT_RESET` → 轮询 `IDLE` → 复跑正常 Job”**；⑥ 无环锁序（`hw_lock / dma_lock`）；
   - **原型 UIO vs 量产 DRM/Accel 隔离边界**：`LinuxUioBackend` 仅限特权单租户/Bring-up；量产 `drivers/accel/` 强制走 IOMMU 独立 IOVA 页表、`GEM BO` 白名单绑定 `EXT_BASE_0..7`、内核态复核零写 `G0`；跨进程切换或进程 `SIGKILL` 崩溃后强制回收僵尸 Job 并清零片上 L1/ACC/SRF 防权重/Prompt 泄漏；`NpuHal` 冻结 `submit_async`（fence）与 `import/export_dmabuf` 零拷贝原语。
3. **LLM Decode、Profiler 闭环与推理生态薄适配**：
   - Decode 热路径（`seq_pos` 更新 + `EXT_BASE_3` Paged KV 页表绑定 + 越界防护）耗时 `< 5 μs`；
   - `3.2c` 支持 `--emit-debug` 尾部追加可剥离符号段（不改变主 Payload 确定性 SHA-256），`3.3` 导出 `pipe_busy[5]` / Cache / Fallback 的 Chrome Trace JSON 回灌校准 `3.2b`；
   - `llama.cpp`（子图卸载）/ ORT EP（复用 `3.2a` `CapabilityTable`）/ vLLM（桥接 Paged KV）均为 `sw/runtime/frameworks/` 独立可选目标，严禁污染核心 `libnpu_runtime`。
