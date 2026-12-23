---
name: npu-sw-stack
description: >-
  Full-lifecycle NPU kernel library, 3-stage compiler (frontend/quant, scheduler/L1, codegen/.npub),
  and Host CPU Runtime/HAL/Driver engineering rules for Edge-AI NPU (Mac Sim + KV260 Linux + ASIC).
  Activate whenever writing, optimizing, or reviewing code/docs under sw/kernels/, sw/compiler/,
  or sw/runtime/.
---

# Edge-AI NPU 算子库、编译器与 Host Runtime 工程规范（v2.5）

## 一、工作目标与适用范围（Goal & Scope）

- **适用席位、目录与主笔所有权**：`1.3` 软件架构师（**`docs/software_design_master.md` 唯一主笔统稿人**，`3.1 / 3.2 / 3.3` 会签；**`sw/compiler/ir/` 跨阶段冻结契约 Schema 唯一所有权人**）、`3.1` 算子库（`sw/kernels/`）、`3.2a/b/c` 三段式编译器（`sw/compiler/`，日常迭代支持 `3.2b + 3.2c` 低摩擦合署；`sw/compiler/docs/3.2_compiler_overview_lld.md` 由 `3.2` 编译器团队 [`3.2b` 牵头、`3.2a/3.2c` 会签] 主笔）、`3.3` Host CPU Runtime/HAL/Driver（`sw/runtime/`）。
- **最终目标与阶段收敛边界**：
  1. 支持视觉 CNN（YOLOv8s）/ ViT 与 3B–10B 端侧 LLM（Qwen2.5-3B/10B）在 Mac 仿真、KV260 Linux 实板与 ASIC 量产平台上实现**一键编译、高 MFU 调度、Gen-2 20T 多核并行、安全多进程 Runtime**；
  2. 为**自动化算子生成与寻优**奠定解耦底座：保持编译器（`3.2`）通用稳定，将算子库（`3.1`）Tier-2 策略池（`TacticPool`）作为未来 AI Agent 自动生成并零侵入注册高性能微核的标准插槽；
  3. **`Post-G2-Board / Iter-3+` 生态扩展边界**：`llama.cpp` / ONNX Runtime EP / vLLM 框架适配、Linux 主线 `drivers/accel/` DRM 内核驱动及 Web App Demo 均归属 `Post-G2-Board / Iter-3+` 生态扩展池，在 `G2-Board` 实板闭环与 `Phase 2A-1` 硬件底座全流水化完成前冻结不动工（仅保持 `NpuHal` 与 `.npub` 接口前向预留）。

---

## 二、核心工程规范（What & How）

### 1. `GCC/ld ↔ libc` 终局职责边界与彻底解耦（`DEC-I2-KRN-SCHED-BOUNDARY`）
- **`3.2a` 前端（Layer A 能力表尾融合 + Layer B Macro-Pattern 插件）**：
  - **Layer A**：以声明式 `PpuEpilogueCapability` 能力表驱动通用硬件 PPU 尾融合，严禁硬编码 `op_type == "Linear"` 等单算子分支；
  - **Layer B**：通过 `MacroFusionRegistry` 插件接口按优先级挂载数学重写级宏融合（`FlashAttn / RMSNorm / RoPE / SwiGLU`），新增网络模式不污染底座。
- **`3.2b` 全局调度器（通用稳定底座 · 6 维全局优化）**：
  - 统一求解 ① 片上 L1/L2 驻留与**跨层条带级联**（外层 `M/N` 空间循环与跨层 L1 生命周期严格归 `3.2b` 控制）；② 上下游 Layout 协同消转置；③ 跨算子流水重叠与 Gen-2 `TP4/DP4` 切分；④ 全片稀缺资源（`ACC / LUT_SRAM / SCALAR_RF / 4-BG`）统筹；⑤ DDR Workspace 生命周期复用；⑥ 基于 3.1 报价与 CA 标定缓存的全局策略择优（未命中特化策略自动降级 Tier-1 保底）。
  - **零侵入约束**：新增任何热点算子或 Tier-2 特化微核，**严格禁止修改 `3.2b` 调度器源码**。
- **`3.1` 两档算子策略库（5 项白盒契约 + 通用 `TensorBinding`）**：
  - 每个算子族注册为 `OpFamily`（契约冻结于 `sw/compiler/ir/op_contract.py`），对外暴露 **5 项白盒契约**（① 几何依赖与 `Online Reduction` 1-Pass/2-Pass 属性；② Layout/Dtype 与**权重打包回调 `pack_weights()`** [`sw/compiler/backend/weight_packer.py` 委托调用 `3.1` 的 `pack_weights()` 完成 6D 分形重排，并统一拼装 64B 对齐的 Weight/Bias/Scale/ZP 载荷]；③ `ACC/LUT/AGU/SRF` 资源需求清单 `resources(env)`；④ `query_tactics(env)` 含 L1/DDR/5 管道细分耗时报价；⑤ PPU 吸附与多核切分声明）；
  - **单 Tile 发射粒度与 `TensorBinding` 抽象**：`emit_segment(spec)` 仅负责单 Tile 内微核发射并显式标注 `SyncAnchor`，统一通过 `TensorBinding(name, loc="DDR"|"L1", addr, already_loaded, keep_in_l1, bank_group)` 表达输入输出驻留状态，严禁使用算子专属布尔开关；
  - **公共契约防越位**：公共 `TileSpec.validate()` 仅校验通用维度与 L1 容量上限；ACC 单 Bank（16 KB）等专属硬件约束下沉至 `resources()` 与 `fits_budget()`；
  - **两档策略池**：**Tier-1** 覆盖 100% 合法形状（归约算子内置 2-Pass 切 `N` Online Reduction 防 OOM）；**Tier-2 `TacticPool`** 通过自注册装饰器挂载热点特化微核，供人工专家与未来 AI Agent 自动寻优即插即用。
- **`3.2c` 后端静态链接器（100% 固定通用 · 类比 `ld`）**：接收符号指令段（`KernelSegment` + `SyncAnchor`），统一完成物理地址重定位、跨算子事件缝合（`EVT[6..14]` 与块内 `EVT[0..5]` 正交）、跨层 Shadow CSR LICM、形式化 0 死锁/0 溢出证明与 `.npub` 封装。

### 2. 统一两级代价模型（消除三轨漂移，兼容自动生成微核）
- **Level-1 唯一共享原语耗时库（`sw/common/hw_cost_primitives.py`）**：将单条硬件原语基础耗时公式（DMA 带宽/启动延迟、MXU `M0×K0×N0` 与 `PHYS_K0` 拍数含 `D_pipe=3`、VPU/PPU 吞吐、控制与流水排空开销）下沉为唯一权威库，由 `3.1 query_tactics()`、`3.2b` 与 `verif/ca_model/` 共同消费；
- **Level-2 `ca_model` 实测周期标定缓存（`sw/kernels/tactic_cost_cache.py`）**：对结构复杂或自动生成的 Tier-2 微核，通过单命令评测 Harness（`scripts/eval_kernel.py`）调用经校准的 `ca_model` 实测周期并按 `(sku_id, tactic_id, shape_sig, binding_sig, ca_model_version)` 缓存；**调度择优时实测缓存严格优先于 Level-1 解析估算**，`ca_model_version` 变更时自动失效重标定。

### 3. 混合精度、可配置量化与无环 CPU Fallback
- `GraphIR` 全目标承载 `INT8 / UINT8 / W4A8 / FP16 / BF16 / FP32` 混合精度及域边界量化/反量化；
- 量化粒度（`--wgt-quant`）、对称性、校准算法（`minmax / percentile / mse`）与 QAT 均通过 `npuc` CLI 开放可配，严禁未经 PM/人类拍板写死单一算法；
- LLM/视觉精度保护：支持 SmoothQuant/AWQ 前置变换（FP32 等价校验 `< 1e-5`）与敏感层 `FP16/BF16` 回退；`3.2a` 与 `3.2b` 共享单一 `QuantSpec` SSOT；
- 不支持算子经 Union-Find 保持无环（DAG）切分至 CPU Fallback，NPU↔CPU 边界强制标准 Row-Major 布局（严禁向 CPU 泄漏 6D 分形私有权重格式）。

### 4. 确定性调度、Multi-Entry `.npub` 与静态零死锁校验
- 矩阵乘统一 `(M, K, N)`；同输入 + SKU 产出 100% 确定性主 Payload SHA-256（`--emit-debug` 符号段仅可剥离追加于尾部）；
- **Multi-Entry `.npub` & Paged KV**：现态为 128B Header + 64B 对齐 `CmdStream / WeightBlob / ConstBlob` 双 CRC32（`reserved[40]` 预留 Multi-Entry 扩展）；Prefill 多桶 + Decode（`seq=1`）零拷贝共享只读权重段；实行**静态上界 + 动态 `S[seq_pos]`** 双轨校验；
- **L1 `pp_xor` 与抽象状态机校验**：双缓冲强制 `pp_xor` 为 2 的幂且 `(base_line & pp_xor) == ((base_line + line_count - 1) & pp_xor) == 0` 互不重叠；`3.2c` 打包前强制静态证明 ① 5 管道无环死锁；② 任意拍 `EVT[i] ≤ 15`；③ `HALT` 前 `EVT == 0`；④ Gen-2 多核 `BARRIER` 次数/次序对称且带写可见栅栏；⑤ `rsvd(0) == 0` 与零写 `G0`；100% 由 `npu_isa_v1.jsonc` 编码。

### 5. Host Runtime、KV260 6 项真板自检与安全多进程演进
- **Schema 同源与三轴兼容**：`npub_format.py` 与 `npu_npub.h / npub_loader.c` 由单一 Schema 派生并过双端一致性单测，落实三轴版本协商，加载器强制段偏移防整数溢出与双 CRC32 校验；
- **KV260 ARM64 真板 6 项自检**：① 64B Cache Line 对齐 + `sync_for_device/cpu`（EL0 禁 `DC IVAC`，仅 `DC CVAC/CIVAC` 或内核 `udmabuf/dma-buf`）；② 写 `DOORBELL` 前及清 `IRQ_STATUS` 后强制 `dsb sy`；③ MMIO `volatile` 有序访问；④ 全路径 48-bit `uint64_t` 经 `>4GB` 单测；⑤ Fault/超时遵循“先转储 Crash Dump → 再 `CSU_SOFT_RESET` → 等 `IDLE` → 复跑正常 Job”；⑥ 无环锁序（`hw_lock / dma_lock`）；
- **安全边界与高性能热路径**：`LinuxUioBackend` 限特权 Bring-up，量产 `drivers/accel/`（`Post-G2-Board`）走 IOMMU 独立 IOVA、`GEM BO` 白名单与 `SIGKILL` 僵尸回收 + 片上清零；Decode 热路径耗时 `< 5 μs`；`NpuHal` 冻结 `submit_async` 与 `dmabuf` 零拷贝原语；框架适配隔离在 `sw/runtime/frameworks/`。

---

## 三、双工作模式纪律与完结校验（Author vs. Peer-Reviewer Modes）

本域席位无需通读 `docs/project_plan.md`，按当前会话被指派的角色严格执行以下双模式之一：
1. **模式 A · 详设与软件开发 Owner 模式（`--seat 3.x`）**：
   - 编码前先按 `npu-design-doc` v3.2 独立完成所属设计文档（`3.1` 主笔 `p1_kernels_lld.md`，`3.2b` 牵头统稿 `3.2_compiler_overview_lld.md` 与 `3.2b` 详设，`3.2a/3.2c` 主笔各自详设，`3.3` 主笔 `p1_runtime_hal_lld.md`；`sw/compiler/ir/` 契约由 `1.3` 唯一维护，严禁私改或静默代码妥协）；每个非空源码与测试文件前 35 行标注 `Design-Doc / Sections` 头注释；
   - 交付组内审核前必跑本模块白盒单测（新微核加跑 `scripts/eval_kernel.py`）、`scripts/render_docs_html.py` 与 `scripts/check_workflow.py --seat <3.x> --base <base>`；收到审核问题单后在原归属范围内返工闭环。
2. **模式 B · 第一道软件组内/直接下游盲读只读审核人模式（`--reviewer`，全新零执笔上下文会话）**：
   - **防自审硬红线**：执笔席位与同次合署共同执笔搭档（如 `3.2b+3.2c` 合署时）严禁互审或自审；若当前会话曾参与待审文件执笔，立即拒绝并上报 PM；当 `1.3` 主笔 `software_design_master.md` 或 IR 契约时，由 `3.1 / 3.2b / 3.3` 反向挑刺审核；
   - **严格只读与冷启动盲读检验**：严禁打开待审模块内部实现源码代替文档脑补，严禁修改任何文件（结束前必跑 `scripts/check_workflow.py --reviewer --base <pre_review_ref>` 验证 0 文件改动）；站在一线直接下游视角（`3.2b` 审 `3.1` 与 `3.2a`、`3.2c` 审 `3.2b`、`3.3` 审 `3.2c` `.npub` 容器）核查：① 第一性原理因果链条是否完整、文风是否平实无黑话；② 仅凭本文档与公共契约能否零猜测写出下游对接代码；③ 是否存在新旧 v1/v2 接口混写或跨篇抄表，输出带精确路径/节号的 `PASS / REVISE` 问题单。
3. **中间过程跨模块耦合对话与双向方案 PK 机制**：编码或设计中途遇上下游耦合不清发 `[INTERFACE-QUERY]`，遇跨席位职责/性能账本冲突、上游冻结契约死角或**认为 `--reviewer` 某条审核意见存在技术误判**时，严禁静默写脏代码妥协或盲从错误意见——立即附定量收益/代价论据发出 `[CONFLICT-PK]` 或 `[CONTRACT-ECO]`，由 `0.1 PM` 组织对手方与 `1.3 / 1.4` 对等答辩并按全系统净收益裁决（裁决落盘更新契约后再合入）。
