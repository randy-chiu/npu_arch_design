# 1.2 芯片参数化规格与队列推导

[TOC]

> **文档定位**：本篇为架构域「维度二」核心规格推导附册，为维度一 [架构总览：4T→20T 顶层设计](architecture_rationale_4t_20t.md) 与 [微架构详设：控制、存储与计算引擎](microarchitecture_core_detail.md) 中的全部硬件参数（MXU 分形、AXI 队列、L1 容量/Bank、IBUF/ACC、流水级数）提供自顶向下第一性原理推导，并输出 `arch/configs/npu_sku_params.jsonc` 单一真源。

## 1. 参数化设计动机

在顶层架构图（Level 1）中，我们刻意隐去了具体算力、频率和容量数字，以表达可扩展的拓扑骨架；而在进入模块级 RTL 详细设计（MAS）之前，我们必须用一套**严格参数化、且由业务场景第一性原理推导出来的芯片规格体系**把所有核心参数锚定下来。

核心工程原则只有两条：
1. **参数必须自顶向下推导，绝不拍脑袋**：MXU 分形（`M0×K0×N0`）、AXI 位宽与 Outstanding 深度、L1 容量与 Bank 数、ACC 大小、内部流水级数，全部由**目标 AI 模型（视觉 CNN/ViT + 3B/10B LLM）的算力/带宽/延迟公式**联立求出，并在编码前用 **CA Model（周期精确性能模拟器）** 做敏感度寻优。
2. **单一架构、参数化实例化（Single RTL, Multi-SKU Config）**：类似 `NUM_NPU_CORES` 可配置一样，所有硬件核心规格统一沉淀在 `arch/configs/<sku>.jsonc` 中作为单一真源，一键驱动：
   - **硬件 RTL 参数化生成**（`.svh`）；
   - **NPU Compiler 自动 Tiling 求解器**（换一颗芯片规格无需重写算子代码）；
   - **PV / CA 模拟器**与 **Host CPU 驱动头文件**（`.h`）。

---

## 2. 核心参数自顶向下推导

### 2.1 MXU 矩阵分形推导

> **对应微架构设计**：[微架构详设 §3.1 MXU 矩阵引擎与 IBUF](microarchitecture_core_detail.md#31-mxu-矩阵引擎与-ibuf) · [架构总览 §3.1 芯片规格总表](architecture_rationale_4t_20t.md#31-芯片架构规格总表)

- **输入约束**：
  - 视觉 CNN/ViT 通道数与特征图通常为 16/32 的整数倍；LLM 隐藏层维度（2048–4096）与 Head Dim（64/128）均为 16/64 的整数倍；
  - 端侧 LLM Decode 阶段 `M=1`（瘦矩阵），若 `M0` 过大（如 32/64），即使做折叠也需要极其复杂的跨行规约树；
  - Gen-1 目标单核算力 ≤ 4 TOPS @ 1.0 GHz → 每拍需要 `2,048 MAC`（`2,048 × 2 Ops × 1 GHz = 4.096 TOPS`）。
- **推导结论**：
  - 取 **`M0×K0×N0 = 16×8×16`**（`M0 = 16, K0 = 8, N0 = 16`，即 `2,048 MAC/cycle`，输出累加器块 `M0×N0 = 16×16`）：
    - 对视觉和 LLM Prefill：`16×16` 输出块与常见通道数高度对齐，边缘填充浪费 <5%；
    - 对 LLM Decode `M=1`：阵列可干净折叠为 16 组并行的 `1×16` 点积（沿 K/N 维展开），保持高利用率；
    - 物理面积与布线：相比 `32×2×32`（累加器面积暴涨 4×）或 `8×32×8`（K 维单拍输入带宽爆炸），`16×8×16` 恰好处于**累加器面积、L1 读带宽与物理布线的最佳平衡点**；
    - FPGA 原型折叠：KV260 上板保持 `M0=16, N0=16` 与 L1 完整保持不变，仅通过顶层编译参数 `PHYS_K0 = 4`（或冒烟 `2`）静态综合为 `16×4×16`（2 拍硬件时分复用），实现同一份 RTL 源码与同一份 `.npub` 二进制零修改跨平台对拍。

### 2.2 AXI4 位宽与队列深度推导

> **对应微架构设计**：[微架构详设 §2.2 TMA 全双工访存与 L1 Crossbar](microarchitecture_core_detail.md#22-tma-全双工访存与-l1-crossbar) · [微架构详设 §2.3 4T→20T 集群扩展](microarchitecture_core_detail.md#23-4t20t-核外集群扩展)

片外 DDR 访问有固有延迟（端侧 LPDDR4X/5 典型约 **80–150 ns**，在 1.0 GHz 下约 **80–150 cycles**）。如果总线一次只发 1 笔请求（Outstanding = 1），无论 DDR 峰值多高，有效带宽都会塌陷到不到 10%。

由 **Little's Law（利特尔法则）**：
$$\text{In-Flight Bytes} = \text{AXI\_OUTSTANDING} \times \text{BURST\_LEN} \times \frac{\text{AXI\_WIDTH}}{8} \ge \text{Target\_BW} \times \text{DDR\_Latency}$$

- **Gen-1（4T 单核，目标吃满 25–50 GB/s）**：
  - `50 GB/s × 120 ns = 6,000 Bytes` 在途数据；
  - 选用 **128-bit（16B）双通道或 256-bit（32B）单通道 AXI4**，`Burst Length = 16~32 beat`（单笔 256–512 B），则 **`Outstanding = 16`** 时在途数据量达 `4–8 KB`，可把 DDR 有效带宽利用率推高到 **80%+**。
- **Gen-2（20T 四核 Cluster，目标吃满 100+ GB/s）**：
  - 4 个 NPU Core并发经 **Shared L2 + Broadcast NoC** 汇聚到 **128-bit LPDDR5X**，每核保持 `Outstanding = 16`，总在途请求达 64 笔，轻松打满片外带宽。

### 2.3 L1 容量与 Bank 分区推导

> **对应微架构设计**：[微架构详设 §2.1 统一多 Bank L1（256 KB）](microarchitecture_core_detail.md#21-统一多-bank-l1256-kb) · [1.1 OPT-05](algo_to_arch_optimization.md#2-架构优化决策总表)

- **并发带宽决定 Bank 数量**：
  - 理想满速流水下，同一拍 L1 最多同时服务 4 类请求：**DMA 预取写（1 路）+ MXU 读 A（1 路）+ MXU 读 B（1 路）+ PPU 写回 / Vector 读写（1–2 路）**。
  - 为让 Compiler 轻松错开 Bank 且支持 Ping-Pong 双缓冲，设计 **`8–16 个独立同构单端口 SRAM Bank`**（可按 `2–4 个 Bank Group` 物理排布降低 Crossbar 面积），单 Bank 位宽 `128–256 bit`，总聚合带宽轻松超过 `1024 bit/cycle`。
- **双缓冲驻留决定 L1 总容量**：
  - 典型 LLM/ViT 单层 Tile（如 `M=64, N=128, K=128` INT8）双缓冲（Ping+Pong）约占 64–128 KB，叠加 Vector Softmax/RMSNorm 中间缓冲与 KV 切片，**256 KB（经济型 4T）~ 512 KB（标准 4T/20T 核）** 既能保证高片上复用，又把 SRAM 面积严格控制在单核预算内。

### 2.4 IBUF、ACC 与流水级数推导

> **对应微架构设计**：[微架构详设 §3.1 MXU 与 IBUF](microarchitecture_core_detail.md#31-mxu-矩阵引擎与-ibuf) · [§3.2 双体 32 KB ACC](microarchitecture_core_detail.md#32-双体-32-kb-acc-累加器) · [§3.3 PPU](microarchitecture_core_detail.md#33-ppu-融合后处理流水线) · [§3.4 Vector ALU 与 SFU](microarchitecture_core_detail.md#34-vector-alu-与-sfu)

- **IBUF_A / IBUF_B Skew FIFO（2–4 KB）**：仅需承接 `M0/N0=16` 路的脉动错拍延迟（最长 16 拍）+ W4A8 解包弹性缓冲，无需独立大 SRAM。
- **ACC Dual-Bank Accumulator（16–32 KB）**：单个输出 Tile 若取 `32×32` INT32（4 KB）或 `64×64` INT32（16 KB），乘以 2（双 Bank 乒乓：Bank A 累加的同时 Bank B 经 PPU 排空），精确落入 **16–32 KB**。
- **内部 Pipeline 流水级数（由目标主频 1.0–1.25 GHz 反推）**：
  - **MXU MAC 单元**：2–3 级流水（INT8 乘 → K0=8 树形加 → INT32 累加）；
  - **PPU**：3 级流水（Bias Add → Scale Mul → Shift/Round/Clamp + 激活）；
  - **Reduction Tree**：2 级流水（16/32 路二叉树归约，避免单拍组合逻辑过深拖垮主频）；
  - **SFU / PWL LUT**：2 级流水（查表取斜率截距 → 线性插值 `a·x + b`）。

---

## 3. 跨 SKU 参数化规格总表

下表将所有硬件参数严格分为 **“家族冻结架构常量”** 与 **“按芯片 SKU 可配置参数”**（后续直接映射到 `arch/configs/<sku>.jsonc`）：

**表 3-1：跨芯片可配置参数规格总表（Parameterized SKU Matrix）**

| 参数类别 | 参数名（Config Key） | Gen-1 (4T 端侧单核) | Gen-2 (20T 四核 Cluster) | 衍生/轻量 SKU 示例 (1T–2T) | 可配置性说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **家族架构常量** | `ISA_WIDTH_BITS` | `64` | `64` | `64` | **全家族冻结**（二进制兼容） |
| **家族架构常量** | `HW_LOOP_DEPTH` | `4` | `4` | `4` | **全家族冻结** |
| **家族架构常量** | `EVENT_SYNC_BITS` | `16` | `16` | `16` | **全家族冻结** |
| **算力与多核** | `NUM_NPU_CORES` | **`1`** | **`4`** | `1` | **核数可配**（横向扩展主旋钮） |
| **算力与多核** | `TARGET_FREQ_GHZ` | `1.0` | `1.25` | `0.8` | 工艺/签核频点可配 |
| **算力与多核** | `MXU_M0_K0_N0` | `16 × 8 × 16` | `16 × 8 × 16` | `16 × 4 × 16` (KV260) / `8 × 8 × 8` | **MXU 分形与 `PHYS_K0` 可配**（Compiler/RTL 自动适配） |
| **向量引擎** | `VEC_SIMD_LANES` | `16` (或 `32`) | `16` (或 `32`) | `8` | 与 `M0` 对齐可配 |
| **片上存储** | `L1_SIZE_KB` | `256` ~ `512` | `512` / 核 | `128` | **L1 容量可配** |
| **片上存储** | `L1_BANKS / GROUPS` | `16 Banks (4 Groups)` | `16 Banks (4 Groups)` | `8 Banks (2 Groups)` | **Bank 拓扑可配** |
| **片上存储** | `ACC_SIZE_KB` | `16` ~ `32` (双 Bank) | `32` (双 Bank) | `8` (双 Bank) | 随 MXU Tile 尺寸联动可配 |
| **核外共享存储** | `SHARED_L2_KB` | `0`（无 L2） | `2048` ~ `4096` | `0` | 多核形态使能共享 L2 + 广播 NoC |
| **片外总线** | `AXI_DATA_WIDTH` | `128` / `256` bit | `256` bit / 核 | `128` bit | **总线位宽可配** |
| **片外总线** | `AXI_MAX_OUTSTANDING` | `16` | `16` / 核 | `8` | 由利特尔法则按 DDR 延迟配置 |
| **片外总线** | `AXI_MAX_BURST_LEN` | `16` ~ `32` beats | `16` ~ `32` beats | `16` beats | 匹配 DDR4X/5 Burst 效率 |
| **流水深度** | `PIPE_STAGES_{MAC,FIX,RED,SFU}` | `2 / 3 / 2 / 2` | `3 / 3 / 2 / 2` | `2 / 2 / 1 / 2` | 随目标主频（1.0 vs 1.25 GHz）可配 |

---

## 4. 参数落地与工程衔接

1. **顶层图保持纯净**：Level 1 芯片架构图不再硬编码任何具体数字，专注表达可扩展拓扑。
2. **规格由 CA Model 闭环验证**：后续搭建 **CA Model（周期精确性能模拟器）** 后，把上表参数作为输入，跑通 ResNet/YOLO 与 3B/10B LLM 的真实算子画像，验证 L1 Bank 冲突率、AXI 带宽利用率和 MXU MFU，微调出最优参数组合后再正式锁定进入 **MAS RTL 详设**。
