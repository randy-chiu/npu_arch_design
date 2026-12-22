# 3. 软件与编译器总设计：三层解耦架构与权威契约路由

[TOC]

Status: **L1 Software Architecture Master / 软件团队 `3.1 / 3.2a-c / 3.3` 与 `1.3` 维护**
Scope: 全目标统一承载视觉 CNN/ViT 与 3B–10B 端侧 LLM（`INT8 / UINT8 / W4A8 / FP16 / BF16 / FP32` 混合精度），在 Mac 仿真、KV260 Linux 实板与 ASIC 量产平台上实现确定性编译与零修改执行；当前 `Iter-1` 已全量实装 5 项白盒契约 v2、可配置量化 CLI、图级 Joint DP、Multi-Tile 条带级联、多消费者共享 L1 与 C11/C++17 Host Runtime。
Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [ISA v1.0 规范](../arch/specs/npu_isa_v1.md) · [2. 芯片设计](chip_design_master.md) · **3. 软件设计（本页）** · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

---

## 0. 软件栈总体架构与权威子文档路由

因芯片采用**“无核内 SU 标量微核 + 唯一片级 `Global CSU`”**架构，软件全栈按**编译期静态编排（`3.1` 算子库 + `3.2a/b/c` 三段编译器）**与**运行期薄调度（`3.3` Host CPU Runtime/HAL）**两翼彻底解耦。所有跨模块数据结构、`.npub` 二进制偏移、C API 签名与 `TC-ID` 测试总表均遵守**单一文档定义铁律（Single-Doc-Definition）**，在本页仅保留总纲与锚点路由，绝不复制第二份结构体或偏移表。

![图 0-1：Edge-AI NPU 全栈软件架构图（NPU 侧离线编译栈 + Host CPU 侧运行时调度栈）](assets/npu_software_stack_arch.svg)

**表 0-1：`3. 软件设计` L1 总纲与 L2/L3 唯一权威详设 1-to-1 路由表**

| 左侧目录编号与子文档（唯一权威定义） | 对应席位 | 源码目录 | 唯一权威承载内容 |
| :--- | :---: | :--- | :--- |
| **[3.1 NPU 算子库与自定义算子指南](../sw/kernels/docs/p1_kernels_lld.md)** *(L3)* | `3.1` *(Iter-2B 拆 `3.1a/b`)* | `sw/kernels/`, `sw/common/` | `OpFamily` 5 项白盒契约落地、Tier-1/Tier-2 `TacticPool`、`TensorBinding`、逐算子实现专节与 `UT-KRN` 总表 |
| **[3.2 编译器总览与 CLI 用户手册](../sw/compiler/docs/3.2_compiler_overview_lld.md)** *(L2)* | `3.2` / `1.3` | `sw/compiler/` | `npuc` 客户 CLI 手册、`mlp_16x64x64_res` 唯一权威量化对照、端到端串联算例与 **`TC-IR-01..10` 契约总表** |
| └ **[3.2a 前端与量化详设](../sw/compiler/docs/3.2a_frontend_quant_lld.md)** *(L3)* | `3.2a` | `sw/compiler/{frontend,midend}/` | ONNX 导入、Union-Find 无环切分、Layer A 能力表尾融合 + Layer B Macro-Pattern 插件、PTQ/QAT 与 `UT-32A` 总表 |
| └ **[3.2b 调度与 L1 规划详设](../sw/compiler/docs/3.2b_scheduler_l1_lld.md)** *(L3)* | `3.2b` | `sw/compiler/backend/` *(前段)* | 6 维全局优化、Joint DP、Multi-Tile 条带级联、多消费者共享 L1、6 要素 Tiling SVG 与 `TC-32B` 总表 |
| └ **[3.2c 代码生成与打包详设](../sw/compiler/docs/3.2c_codegen_npub_lld.md)** *(L3)* | `3.2c` | `sw/compiler/{backend,ir}/` | 类比 `ld` 静态链接器、`SyncAnchor` 缝合、CSR LICM、形式化 0 死锁证明、**唯一权威 `.npub` Schema** 与 `TC-32C` 总表 |
| **[3.3 板端 C Runtime SDK 与 HAL 详设](../sw/runtime/docs/p1_runtime_hal_lld.md)** *(L3)* | `3.3` | `sw/runtime/` | **唯一权威 8 原语 `NpuHal` 三后端**、`.npub` C 加载器、KV260 6 项硬自检、`npu_mlp_smoke` 指南与 `UT-RT` 总表 |

---

## 1. 算子库与编译器职责边界（`DEC-I2-KRN-SCHED-BOUNDARY`）

### 1.1 类比 `GCC/ld ↔ libc` 的彻底解耦
按 [DEC-I2-KRN-SCHED-BOUNDARY（算子库与编译器调度边界决议）](project_plan.md#5-活跃迭代与-open-backlog)，软件编译栈拆分为“**通用稳定的编译器底座 + 可插拔两档算子策略池**”：
- **`3.1` 算子库（类比 `libc`）**：负责单算子块内数学语义、K 维规约与块内双缓冲发射，通过两档 **`TacticPool`**（Tier-1 覆盖 100% 合法形状保底 + Tier-2 热点特化自注册槽）为未来 AI Agent 自动微核寻优提供零侵入扩展入口；
- **`3.2a` 前端与量化**：Layer A 声明式 `PpuEpilogueCapability` 驱动通用硬件尾融合 + Layer B `MacroFusionRegistry` 插件挂载数学重写级宏融合，通过 `npuc` CLI 开放可配置量化策略；
- **`3.2b` 全局调度器**：专注跨层 L1/L2 驻留、Multi-Tile 条带级联、外层空间循环、多消费者共享 L1、DDR Workspace 复用与基于 `3.1` 报价 / `TacticCostCache` 的全局 Joint DP 择优；**新增任何 Tier-2 热点微核对 `3.2b` 0 代码改动**；
- **`3.2c` 静态链接器（类比 `ld`）**：接收符号指令段 `KernelSegment` + 显式 `SyncAnchor`，统一完成跨段事件缝合（`EVT[6..14]` 与块内 `EVT[0..5]` 正交）、Shadow CSR LICM、向量时钟 0 死锁证明与 `.npub` 封装。

### 1.2 两级统一代价模型（消除三轨漂移）
- **Level-1 共享原语耗时库**：唯一维护于 `sw/common/hw_cost_primitives.py`（含 3 级 `mac_pe D_pipe=3`、DMA 启动/带宽与 PPU/VEC 拍数），由 `3.1 query_tactics()`、`3.2b` 与 `1.4 CA Model` 共同消费；
- **Level-2 `ca_model` 标定缓存**：`sw/kernels/tactic_cost_cache.py` 缓存经 `scripts/eval_kernel.py` 实测的 `ca_model` 周期，调度择优时实测缓存严格优先于 Level-1 解析估算。

### 1.3 单向冻结 IR 与 `TensorBinding` 契约路由
跨模块冻结契约统一归口于 `1.3` 维护的 `sw/compiler/ir/`（严禁放在 `sw/kernels/` 实现目录引发循环依赖）：
- **`GraphIR`**：`sw/compiler/ir/graph_ir.py`（静态计算图与全目标混合精度 `QuantSpec`），详设见 [3.2 编译器总览](../sw/compiler/docs/3.2_compiler_overview_lld.md) 与 [3.2a 详设](../sw/compiler/docs/3.2a_frontend_quant_lld.md)；
- **`ScheduleIR` / `TileSpec` / `TensorBinding` / `L1Slice`**：`sw/compiler/ir/schedule_ir.py`（以声明式 `TensorBinding(loc, already_loaded, keep_in_l1, bank_group)` 彻底取代算子专属布尔开关），详设见 [3.2b 详设](../sw/compiler/docs/3.2b_scheduler_l1_lld.md)。

### 1.4 跨模块白盒契约 v2（`OpFamily`）与复杂形态支撑
唯一权威代码真源冻结于 **`sw/compiler/ir/op_contract.py`**，完整字段原型与 3 组未来复杂形态纸面走查（4D Conv2D+Halo 条带级联、3D 2-Pass Online Softmax、Attention + `X→{Q,K,V}` 共享 L1）见 [3.1 算子库详设 §3.4](../sw/kernels/docs/p1_kernels_lld.md) 与 [3.2 编译器总览](../sw/compiler/docs/3.2_compiler_overview_lld.md)：
1. **泛化 N-D 与反向预算**：`TensorShapeSpec` 消除 2D `(M, K, N)` 锁死；`TacticBudget` 从 `3.2b` 向下传递 L1 4-BG / ACC Bank / LUT / AGU / HW Loop / Event 6 维剩余预算，`ResourceDemand.fits_budget(budget, pinned_roles=...)` 统一拦截越界；
2. **声明式角色与权重打包回调**：`OpTrait.role_specs` + `OpFamily.bind_roles()` 取代 `if uses_acc` 二分硬编码；`sw/compiler/backend/weight_packer.py` 委托调用 `3.1 OpFamily.pack_weights()` 回调完成分形重排并统一拼装 64B 对齐的 Weight/Bias/Scale/ZP 载荷；
3. **显式跨段锚点**：`OpFamily.emit_segment(spec)` 输出 `KernelSegment(ops, anchors, used_events)`，由 `SyncAnchor(kind, pipe, role, op_index, loop_depth)` 供 `3.2c` 在循环外无猜测缝合跨层同步事件。

---

## 2. 三段式离线编译器（3.2）与 `.npub` 容器路由

### 2.1 三段流水线与低摩擦合署
- **前端（`3.2a`）→ 调度（`3.2b`）→ 静态链接与打包（`3.2c`）** 单向传递 `GraphIR → ScheduleIR / KernelSegment → .npub`；日常迭代支持 `3.2b + 3.2c` 由同一编译器后端 Agent 贯通执行以降低同步开销。
- **客户 `npuc` CLI**：支持 `npuc compile / inspect / disasm`，开放 `--wgt-quant {per_channel,per_tensor}`、`--act-quant {symmetric,asymmetric}`、`--calib-method {mse,percentile,minmax}` 与 QAT `QDQ` 直通；完整命令手册与标准算例 `mlp_16x64x64_res.npub` 量化模式对照见 [3.2 编译器总览](../sw/compiler/docs/3.2_compiler_overview_lld.md)。

### 2.2 静态零死锁与形式化门禁
`3.2c` 在打包前通过 5 管道抽象解释器与向量时钟静态证明：① 无环死锁；② 任意拍 `EVT[i] ≤ 15`；③ `HALT` 退出时 `EVT[0..15] == 0`；④ `pp_xor` 无进位混叠；⑤ `rsvd(0) == 0` 与零写 `G0` 特权 CSR；全部 39 条 ISA 编码 100% 由 `arch/configs/npu_isa_v1.jsonc` 派生。

### 2.3 `.npub` 容器与冻结 IR 契约总表路由
- **`.npub` 二进制容器（唯一权威 Schema）**：冻结于 `sw/compiler/ir/npub_format.py` 与 `sw/runtime/include/npu_npub.h`（128B `NpubHeader` + 64B 对齐 `CmdStream / WeightBlob / ConstBlob` 双 CRC32，`reserved[40]` 预留 Multi-Entry 扩展），逐字节偏移表见 [3.2c 详设](../sw/compiler/docs/3.2c_codegen_npub_lld.md) 与 [3.3 Runtime 详设](../sw/runtime/docs/p1_runtime_hal_lld.md)；
- **冻结 IR 与 Contract v2 白盒测试总表（`TC-IR-01..10`）**：完整 5 要素映射表（绑定 `sw/compiler/ir/test_ir_contracts.py`）已集中维护于 [3.2 编译器总览](../sw/compiler/docs/3.2_compiler_overview_lld.md)。

---

## 3. Host CPU Runtime & HAL（3.3）与生态演进边界

1. **8 原语用户态 `NpuHal` 三后端（无 QEMU）**：Runtime 核心通过统一 8 原语 HAL 接口按运行期多态分叉至 **`PVBackend`**（行为级 IPC 黄金对拍）、**`SimBackend`**（直连 `4.1` C++17 Verilator 桥接）与 **`LinuxUioBackend`**（KV260 `/dev/uio0` + `udmabuf0` CMA + ARM64 D-Cache 刷洗），详设与板端 C SDK 指南见 [3.3 Runtime 详设](../sw/runtime/docs/p1_runtime_hal_lld.md)。
2. **三轴语义版本与 KV260 6 项真板自检**：遵循 `isa_major.minor + req_cap_mask`、`.npub` 容器版本与 C ABI 版本三轴兼容；严格落实 64B Cache 刷洗、`dsb sy` 屏障、`volatile` MMIO、48-bit `uint64_t` 寻址、Crash Dump → `CSU_SOFT_RESET` 恢复与无环锁序。
3. **`Post-G2-Board / Iter-3+` 生态扩展池（当前冻结）**：`llama.cpp` / ONNX Runtime EP / vLLM 框架薄适配层、Linux 主线 `drivers/accel/` DRM + IOMMU 内核驱动及交互 Web App Demo 均已划入 `Post-G2-Board / Iter-3+` 扩展池，仅保持 `NpuHal` 接口前向预留，待 `G2-Board` 与 `Phase 2A-1` 闭环后再启。
