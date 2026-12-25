# 架构总览：4T→20T 端侧 NPU 顶层设计

[TOC]

Status: **Stage 1 Architecture Master / 顶层架构与微架构唯一冻结真源**
Master Navigation: [0. 项目管理](project_plan.md) · **1. 架构设计（本页）** · [2. 芯片设计](chip_design_master.md) · [3. 软件与编译器设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **上下游职责边界**：本文档作为全栈架构总入口，按人类认知链路自顶向下推演并冻结三项权威产出——**① 顶层与 4 大核内子系统微架构图**、**② 4T/20T/KV260 芯片架构规格总表（表 3-1）**、**③ 64-bit `ISA v1.0`（39 条指令）与软硬契约**——直接作为 [2. 芯片设计](chip_design_master.md) 与 [3. 软件与编译器设计](software_design_master.md) 的唯一锁定输入。全站专业术语在 HTML 中均支持悬停释义与点击跳转至 [附录：术语表](glossary.md)。

---

## 1. 目标负载与竞品权衡

### 1.1 目标负载与物理约束

端侧 AI 芯片（1–8W 功耗包络）正在同时撞上两类物理特征截然相反的负载墙：
- **视觉 CNN / ViT 与大模型 Prefill 撞“算力与片上复用墙”**：YOLOv8s、多路检测与 3B–10B LLM Prefill（上下文 512+ Token）属于计算密集型负载，瓶颈在于高 MAC 利用率（MFU）、Conv2D/DWConv 兼容以及中间特征图片上驻留（避免反复往返 DDR 耗电）。
- **大模型 Decode 撞“DDR 带宽与寻址墙”**：自回归逐 Token 生成（Batch=1, `M=1`）的算术强度跌破 `4 Ops/Byte`；3B/10B W4A8 权重体积分别达 `~1.5–1.7 GB` 与 `~5.2–5.5 GB`，后者叠加 KV-Cache 与操作系统必然突破 32-bit `4 GB` 物理寻址墙，且常规 `16×16` 矩阵阵列在 `M=1` 时利用率会降至 `1/16`。

若用传统方式为 4T（低成本端侧）和 20T（旗舰多模态端侧）分别立项设计两套架构，RTL、验证、编译器与驱动成本全部翻倍；若强行把云端大核（带标量 CPU + 5 独立专池 SRAM）直接等比缩小到 4T，控制面死硅面积税与容量碎片会拖垮整颗芯片。

**表 1-1：Gen-1（4T）与 Gen-2（20T）全目标产品负载画像与物理约束**

| 维度 | Gen-1 产品线（≤ 4 TOPS 单核） | Gen-2 产品线（~20 TOPS 四核集群） | 对顶层架构的直接物理约束 |
| :--- | :--- | :--- | :--- |
| **目标算力（INT8 / FP16）** | **4.10 TOPS** INT8 / **2.05 TFLOPS** FP16（`2,048` INT8 MAC @ `1.0 GHz`） | **20.48 TOPS** INT8 / **10.24 TFLOPS** FP16（`4×` 核 `8,192` MAC @ `1.25 GHz`） | 恰好构成 **`1×` 核 vs. `4×` 核** 整数倍横向扩展 |
| **视觉负载** | CNN（ResNet/YOLOv8s）/ 轻量 ViT（1–2 路 30–60fps） | 多路高清检测 / VLM 视觉编码器（ViT-L / SigLIP） | 需高 MFU、无额外卷积死硅的 Conv2D/DWConv 兼容 |
| **LLM 规模上限** | **≤ 3B**（Qwen2.5-3B / Llama-3.2-3B） | **≤ 10B**（7B–10B 多模态/端侧大模型） | Prefill/ViT 拼算力（TTFT），Decode 拼 DDR 带宽（TPOT） |
| **W4A8 权重体积** | `~1.5–1.7 GB`（含 Group Scale） | `~5.2–5.5 GB`（含 Group Scale） | **必须原生支持 48-bit 物理寻址**，消除 4 GB 墙 |
| **配套 DDR 有效带宽** | 64-bit LPDDR4X/5（峰值 34–44 GB/s，基准有效 **32 GB/s**） | 128-bit LPDDR5X-8000（峰值 128 GB/s，基准有效 **100 GB/s**） | 10B Decode 算力需求 `<0.5 TOPS` 却极度吃带宽 |
| **预期端到端系统性能** | YOLOv8s ~70fps；3B Prefill(512t) ~1.5s；Decode ~15–20 tok/s | 10B Prefill(512t) ~1.0s；Decode ~15–19 tok/s | 含 Host 调度与前后处理保守口径；纯 NPU 口径见表 4-1 |

**全目标先行与分阶段实施范围**：本架构一次性定义面向 `Gen-1 4T → Gen-2 20T` 的全代际规格、48-bit 寻址、全混合精度（INT4/INT8/FP16/BF16）与 39 条 `ISA v1.0`。工程落地严格分四阶段收敛：**`Iter-1`**（P1 整数闭环 + 2-Layer MLP 全栈打通 + KV260 `PHYS_K0=2` 冒烟）→ **`Iter-2A`**（底座全流水化 + 视觉 Conv2D/YOLOv8s）→ **`Iter-2B`**（W4A8 + FP16/BF16 + SFU + Qwen2.5-3B + 4T ASIC PPA 终审）→ **`Iter-3A/3B`**（KV260 `PHYS_K0=4` 终验 + 20T 四核集群 + Shared L2/NoC）。

### 1.2 业界方案对比与取舍

在拍板顶层架构之前，我们深度剖析了业界 7 类代表性 NPU 的控制面、片上存储与编程模型，并显式对照我方工程约束（单核面积锚定 `2.20–2.85 MGE`、无历史遗留 DSP 工具链包袱、精简团队高确定性迭代）：

**表 1-2：业界 7 类主流 NPU 顶层架构全景对比与我方环境适配判断**

| 竞品架构 | 算力定位 | 控制面形态（有无核内标量核） | 片上存储形态 | 指令 / 编程模型 | 与我方目标的适配判断 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1. 华为昇腾 Da Vinci**（310/910A→910B） | 云/边 20–300T+ | 有核内标量微核（SU + I-Cache + Scalar Buffer） | 910A 5 独立专池（L1/L0A/L0B/L0C/UB）；910B 拆分为 AIC + AIV | 多管道显式异步 + `SetFlag/WaitFlag` | **骨架极佳，体量过重**（4T 缩不下 SU 与 5 专池） |
| **2. Arm Ethos-U85** | 端侧 0.25–4T | 无核内标量核（离线 Command Stream） | 核内极小 SRAM（29–267 KB），重度依赖 SoC 共享 SRAM | 封闭纯整数宏算子（`CONV`/`MATMUL` + LUT） | **轻控制极佳，大 LLM 扩展受限**（缺通用向量与循环） |
| **3. 高通 Hexagon HTP**（Snapdragon 8） | 手机 20–80T | IMT 多线程 VLIW 标量 DSP + 向量/矩阵一体化 | 传统 L2 + **统一多 Bank VTCM Scratchpad**（4–8 MB） | VLIW 标量与张量指令紧耦合 | **统一 Scratchpad 极佳，DSP 工具链过重** |
| **4. Intel NPU4**（Lunar Lake） | PC 10–48T | 片上固件 MCU 总控 + 每 Tile 1× DPU + 2× 向量 DSP | 6× 同构 Tile，每 Tile 1.5 MB CMX（全片 9 MB） | 固件 MCU + 描述符 + 独立向量三套工具链 | **外置总控 + 同构多核极佳，三套工具链过重** |
| **5. Apple ANE** | 手机/PC 15–38T | 无用户可见标量核（私有静态图命令队列） | 16/32 核 + **16–32 MB 巨型片上 SRAM**（M4 约 32 MB） | 私有闭源静态图命令流 | **静态能效理念佳，天价大 SRAM 不可照搬**（12–22nm 下 32 MB ≈ 105–145 MGE） |
| **6. NVIDIA NVDLA**（开源工业参考） | 端侧 0.5–4T | 无独立标量核（Host 写 Ping-Pong 寄存器组触发） | 固定 CNN 专用缓冲 | 寄存器配置 + 硬件状态机 | **仅借配置解耦**（纯 CNN 形态过时） |
| **7. UC Berkeley Gemmini**（开源学术参考） | 0.5–8T | 紧耦合 RISC-V RoCC 协处理器 | 多 Bank Scratchpad + 双 Bank Accumulator | `config_*` + `mvin/mvout/compute` 宏指令 | **配置解耦与双 Accumulator 极佳，缺独立长图异步** |

我方与云端/手机大厂环境的三个本质差异决定了必须走融合创新路线：① **不能靠 32 MB 巨型片上 SRAM 硬砸带宽**，必须靠 `256 KB` 统一多 Bank L1 + 编译期 L1 级联压榨复用率；② **不能背负 2–3 套异构编译器（标量 LLVM + 向量 DSP + 描述符）**，必须用单一 64-bit 正交指令集 + 离线确定性编译器统一调度；③ **不能用封闭纯整数宏算子把 LLM 切碎回退 CPU**，必须在无核内标量核的前提下保留原生循环、地址生成与通用浮点 Vector/SFU 能力。

## 2. 4T→20T 总体架构

### 2.1 核心架构方案

融合上述 7 家架构精髓并彻底剥离其面积与工具链包袱，我们确立 **`1× Global CSU + 1×~4× 同构 NPU Core`** 顶层共架构：

![图 1-1：Edge-AI NPU Level 1 顶层芯片架构图（1× Global CSU + 1×~4× NPU Core）](assets/npu_core_l1_arch.svg)

**图 1-1：Edge-AI NPU Level 1 顶层芯片架构图（`1× Global CSU` + `1×~4× NPU Core`）**

![图 1-2：4 TOPS (Gen-1) → 20 TOPS (Gen-2) 核外系统演进与 TP4/DP4 数据流对比图](assets/npu_4t_20t_cluster_arch.svg)

**图 1-2：4 TOPS (Gen-1) → 20 TOPS (Gen-2) 核外系统演进与 TP4/DP4 数据流对比图**

- **唯一对外总控桥梁（`1× Global CSU`）**：无论 Gen-1 单核还是 Gen-2 四核，Host CPU 永远仅通过同一套 32-bit AXI4-Lite MMIO 与单路中断对接唯一 `Global CSU`，实现驱动与 Runtime 跨代 100% 复用。
- **可复制计算核积木（`NPU Core`）**：核内放弃独立标量 CPU，改用极轻前端（`InstBuf` + 4 级硬件循环 + `@AGU0..7` + 1 KB 标量 RF + 6-bit 分组 Shadow CSR + `16×4b` 事件计分板）驱动 **5 条显式异步执行管道（`TMA_LD` / `TMA_ST` / `MXU` / `PPU` / `VEC`）**，围绕 **统一 16-Bank `L1`（`256 KB`）+ 双体 `ACC`（`32 KB`）** 运转。主产品逻辑阵列锁定 **`M0×K0×N0 = 16×8×16`**（INT8 `2,048` MAC / FP16 `16×4×16` `1,024` MAC），KV260 上板通过 `PHYS_K0=2/4` 硬件透明时分折叠，`.npub` 二进制零修改通跑。
- **4T → 20T 核内零重构演进**：在 Gen-1 预先锁定 **48-bit 物理基址 + 多核 `BARRIER` 端口 + 标准 AXI4 + 两级软件编译** 4 项前瞻契约；演进 20T 时直接复制 4 份同构 `NPU Core`，核外补齐 **`2–4 MB Shared L2` + 权重广播/读合并 NoC + 128-bit LPDDR5X**。

### 2.2 架构文档结构与阅读导览

本域架构文档在左侧目录树中按**两个正交维度**组织，读者先通读本总览建立全局视角，再按需切入任一维度下钻：

- **维度一 · 系统与微架构设计**：
  - **[架构总览：4T→20T 顶层设计](architecture_rationale_4t_20t.md)**（本文）：聚焦目标负载、竞品权衡、总体架构、芯片规格总表、Roofline/PPA 预算与设计边界；
  - **[微架构详设：控制、存储与计算引擎](microarchitecture_core_detail.md)**：逐子系统展开 `Global CSU / Core Frontend`、统一 `L1 / TMA / 4T→20T 集群`，以及 `MXU / 双体 ACC / PPU / Vector-SFU` 的内部微架构图与带宽/容量推导。
- **维度二 · 专项规范与性能建模**（对应左侧 `1.1 ~ 1.4`）：

- **`1.1 算法负载与架构优化 (OPT)`**（承接第 1、5 章）：汇总端侧视觉 CNN 与 LLM Prefill/Decode 的算法瓶颈如何反向驱动 `OPT-01 ~ OPT-08` 跨迭代硬件/软件优化提案（如 `PPU→VEC` 旁路、KV-Cache 追加、MXFP8/DWConv 评估）及量化裁决结论。
- **`1.2 芯片参数化规格与队列推导`**（承接第 3.1、4.1–4.2 节）：给出本总览第 3–4 章所有容量与深度结论背后的完整数学推导，包括基于 Little's Law 的 AXI Outstanding 与 FIFO 深度公式、`L1 / IBUF / ACC` 字节核算，以及 `4T / 20T / KV260` 统一参数化映射表。
- **`1.3 64-bit ISA v1.0 完整规范`**（承接第 3.2 节）：将本总览 3.2 节的 39 条指令家族总览展开为软硬唯一契约，定义每条指令的逐 bit 编码、保留零位掩码、四层寄存器模型与 48-bit Shadow CSR 精确语义。
- **`1.4 周期精确性能模型 (CA Model)` 及 `Iter-1 RTL 校准实测报告`**（承接第 4.1、4.3 节）：将本总览 4.1 节的 Roofline 理论分析落到可执行的周期精确仿真器（含 `ca_model.cli` 剖析指南与 `D_pipe=3` 闭式方程），并记录每轮 `CA vs. RTL` 误差标定与性能缺口拆解。

**表 1-3：`1. 架构设计` 总览（父文档）与下属专项子文档（`1.1 ~ 1.4`）对应关系总表**

| 左侧目录编号与子文档 | 承接本总览章节 | 子文档核心展开内容 | 典型查阅场景 |
| :--- | :---: | :--- | :--- |
| **[1.1 算法负载与架构优化 (OPT)](algo_to_arch_optimization.md)** | 第一章 / 第五章 | `OPT-01 ~ OPT-08` 算法瓶颈反推优化提案与 PPA 量化裁决账本 | 查某项视觉/LLM 痛点为何演进为特定软硬件优化单 |
| **[1.2 芯片参数化规格与队列推导](chip_parameterized_spec.md)** | 第 3.1 节 / 第 4.1–4.2 节 | Little's Law 队列深度、片上缓冲容量方程与 `4T/20T/KV260` 参数化表 | 核验 `L1 / IBUF / ACC / FIFO` 与跨代参数化推导公式 |
| **[1.3 64-bit ISA v1.0 完整规范](../arch/specs/npu_isa_v1.md)** | 第三章（3.2 节） | 39 条正交指令逐 bit 编码、四层寄存器与 Shadow CSR 完整定义 | 编写或审查 RTL 译码器、编译器编码器与反汇编器 |
| **[1.4 周期精确性能模型 (CA Model)](../verif/ca_model/p1_ca_model_lld.md)**<br>└ *[Iter-1 RTL 校准实测报告](../verif/ca_model/iter1_ca_calibration_report.md)* | 第四章（4.1 / 4.3 节） | 周期精确性能建模详设、CLI 剖析指南与 `CA vs. RTL` 实测校准报告 | 做算子/整网周期预估、MFU 剖析或查 Iter-1 标定误差 |

---


## 3. 芯片规格、ISA 概览与软件栈契约

在 [微架构详设](microarchitecture_core_detail.md) 确定各核心子系统设计后，本章汇总面向芯片、软件与验证团队的芯片规格总表、`ISA v1.0` 概览与全栈软件契约。

### 3.1 芯片架构规格总表

下表将本架构在算力分形、混合精度数据类型、片上存储层次、控制原语与外部总线上的冻结决定，统一收口为覆盖 `Gen-1 4T`、`Gen-2 20T` 与 `KV260` 折叠验证态的三列规格基线。表中每一项关键参数均直接对应 `arch/configs/npu_sku_params.jsonc` 单一真源，其中 `Gen-1 4T` 经 `[CONTRACT-ECO-21C-04]` 扩容 `IBUF_A` 至 `4 KB` 后，全核片上主 SRAM 总容量锁定为 **`303 KB`**（含 `Iter-2B V_MASK` 为 `303.5 KB`）。

**表 3-1：Edge-AI NPU 芯片架构规格输出总表（芯片团队 `2.1 ~ 2.3` 唯一锁定输入）**

| 规格域 | 核心参数项 | Gen-1（4T 单核 ASIC） | Gen-2（20T 四核 ASIC） | KV260 FPGA 折叠验证态 |
| :--- | :--- | :--- | :--- | :--- |
| **顶层与算力** | 控制桥梁与核数 | `1× Global CSU` + **`1× NPU Core`** | `1× Global CSU` + **`4× NPU Core`** | `1× Global CSU` + `1× NPU Core`（同一份 RTL） |
| **顶层与算力** | 目标主频与峰值算力 | **`1.0 GHz`** · **4.10 TOPS** (INT8) / **2.05 TFLOPS** (FP16/BF16) | **`1.25 GHz`** · **20.48 TOPS** (INT8) / **10.24 TFLOPS** (FP16/BF16) | 100 MHz（Iter-1 冒烟）→ 150–200 MHz（Iter-3A） |
| **矩阵引擎（MXU）** | 逻辑 / 物理阵列分型 | **`M0×K0×N0 = 16×8×16`**（INT8 `2,048` MAC）/ **`16×4×16`**（FP16 `1,024` MAC） | 每核同左（Cluster 共 **8,192** INT8 MAC） | 逻辑不变，静态参数 **`PHYS_K0 = 2 / 4`** 时分折叠（`.npub` 零修改通用） |
| **矩阵引擎（MXU）** | 随路反量化与 Decode 折叠 | 入口随路 **W4A8 分组反量化**（`g=32/64/128`）+ **`gemv_fold_en=1`** 折叠 `M=1` | 每核同左（3 级流水适配 1.25 GHz） | 同左（全功能使能） |
| **数据类型** | 全通路 Dtype | 权重：`INT4/UINT4/INT8/FP16/BF16`；激活：`INT8/INT16/FP16/BF16`；累加：`INT32/FP32`；VEC/SFU：`FP16/BF16/FP32/INT32/INT8` | 全家族二进制兼容（预留 `dtype[3:0]` 槽位供 MXFP8/Q19 评估） | 同左 |
| **向量与后处理** | Vector / SFU 与 PPU | **Vector `16 Lanes` FP16/INT16**（`32 B/cyc`，可配 32 Lanes）；`V_MASK` + 2 级 Reduction + PWL SFU + `4 KB LUT_SRAM`；**PPU 3 级融合流水** + `ACC_RESCALE` | `16 Lanes`/核（可配 32 Lanes） | 同左（`16 Lanes`） |
| **片上存储（`303 KB`）** | 统一 `L1` / `L0` / 控制缓冲 | `L1`: **`256 KB`**（16 Banks = 4×4 BG, `32B/Line`，可配 `512 KB`）；`IBUF_A`: **`4 KB`**（`8×32×128b` 斜向宏）+ `IBUF_B`: **`2 KB`**；双体 `ACC`: **`32 KB`**（`2×16 KB`）；`InstBuf`: **`4 KB`**；`Scalar RF`: **`1 KB`**；`LUT_SRAM`: **`4 KB`**（含 `V_MASK` 共 `303.5 KB`） | 每核 `L1 512 KB`、`IBUF_A/B` 各 `4 KB` + 核外 **`2 MB Shared L2`**（可配 `4 MB`）+ 广播 NoC | **`L1 256 KB` 与 `ACC 32 KB` 完整映射 URAM/BRAM；`4 KB IBUF_A` 映 `RAM32M`（`0 BRAM36`）** |
| **控制与 ISA** | 指令集与同步原语 | **64-bit `ISA v1.0`（39 条正交原语，无核内 SU）**；4 级 HW Loop + `@AGU0..7` + Shadow CSR + 5 管道快照 FIFO + `16×4b` Scoreboard | 每核独立 1 套 + `Global CSU` 4 核 `BARRIER` 硬件汇聚 | 同左（39 条完整指令流） |
| **外部总线与时钟** | AXI4 / DDR / 寻址 / 时钟 | 双 256b AXI4（`Outstanding=16`）；64b LPDDR5-5500（有效 `32–35 GB/s`）；32b AXI4-Lite + IRQ；**48-bit 寻址**；核内单同步域 `clk_core` + AXI 异步 FIFO | 256b/核 AXI4（总 Outstanding=64）；128b LPDDR5X-8000（有效 `~100 GB/s`）；同一 AXI4-Lite + 48-bit 寻址 | ZynqMP PS HP0/HP1 128b AXI4 + HPM0 AXI-Lite + Linux UIO/CMA |
| **PPA 预算锚点** | 面积、MFU 与误差门禁 | 总逻辑 **2,535 kGE**（允许 `2.20–2.85 MGE`）；视觉/Prefill **MFU ≥ 55%**；3B Decode **≥ 15 tok/s**；`CA vs. RTL` **`< 15%`** | `4×` 核 + Shared L2/NoC；MFU ≥ 55%；10B Decode **≥ 15 tok/s** | XCK26 资源安全余量，WNS ≥ 0 |

*(完整参数化推导公式见 [芯片参数化规格指南](chip_parameterized_spec.md)，微架构跨迭代演进见 [微架构详设 §5](microarchitecture_core_detail.md#5-微架构跨迭代演进与优化轨迹)。)*

### 3.2 64-bit ISA v1.0 概览

全部 Opcode、CSR 与 SKU 参数唯一维护于 `arch/configs/npu_isa_v1.jsonc` 与 `arch/configs/npu_sku_params.jsonc`，由 `gen_ssot_headers.py` 自动派生 `.svh/.h/.py`（零手写魔数），完整逐位域编码见 [npu_isa_v1.md](../arch/specs/npu_isa_v1.md)。

**表 3-2：64-bit `ISA v1.0` 39 条正交指令家族总览**

| `CLASS` | 指令家族与数量 | 分阶段演进（P1 / P2 / P3） | 核心职责 |
| :---: | :--- | :---: | :--- |
| `0x0` | **`SYS`（5 条）**：`NOP`、`SET_EVENT`、`WAIT_EVENT`、`BARRIER`、`HALT` | P1: 4 / P3: +1 | 5 管道信号量同步、多核栅栏与任务终止 |
| `0x1` | **`LOOP`（4 条）**：`LOOP_BEGIN`、`LOOP_END`、`AGU_INIT`、`AGU_STEP` | P1: 4 | 4 级零气泡硬件循环与 `@AGU0..7` 自动步进/乒乓 |
| `0x2` | **`CFG`（3 条）**：`CFG_SETI`、`CFG_SET`、`MOVI` | P1: 2 / P2: +1 | Shadow CSR 配置与标量寄存器立即数赋值 |
| `0x4` | **`TMA_LD`（4 条）**：`TMA_LOAD_2D`、`TMA_LOAD_IM2COL`、`TMA_RESIZE`、`TMA_GATHER` | P1: 1 / P2: +2 / P3: +1 | 外部 DDR/L2 → 片上 L1 搬运与随路 Im2Col/Resize |
| `0x5` | **`TMA_ST`（5 条）**：`TMA_STORE_2D`、`TMA_KV_APPEND`、`TMA_COPY_L1`、`TMA_TRANSPOSE`、`TMA_SCATTER` | P1: 2 / P2: +2 / P3: +1 | 片上写回、KV-Cache 同步自增追加与片上变换 |
| `0x6` | **`MXU`（1 条）**：`MXU_GEMM` | P1: 1 | `16×8×16` 矩阵乘、随路 W4A8 解包与 `M=1` 折叠 GEMV |
| `0x7` | **`PPU`（2 条）**：`PPU_STORE`、`ACC_RESCALE` | P1: 1 / P2: +1 | 随路 Bias/量化/激活/残差写回与 FlashAttn 原地缩放 |
| `0x8–0x9` | **`VEC / VEC_EXT`（15 条）**：算术/比较选择/转换量化/重排 + `VEC_REDUCE`/`VEC_TOPK`/`VEC_SFU` | P1: 8 / P2: +6 / P3: +1 | RMSNorm / Online Softmax / RoPE / SwiGLU / DWConv |

### 3.3 全栈软件架构与 3 层 IR 契约

硬件刻意砍掉了核内 SU、硬件 Cache 与全乱序计分板，本质是将“运行时动态猜”转移为“编译期静态算明白”。软件架构（详设见 [3. 软件与编译器设计](software_design_master.md) 及 [编译器总体详设](../sw/compiler/docs/3.2_compiler_overview_lld.md)）严格采用 **3 层正交 IR（`GraphIR → ScheduleIR → MachineIR`）× 6 大顺序 Pass + 用户态三后端 `NpuHal`**（`PVBackend` / `SimBackend` / `LinuxUioBackend`，同一份 Runtime 在 Mac 仿真与 KV260 实板 100% 零修改通跑；Stage 1/2 坚持纯 Python + 确定性 Roofline 代价模型，不上重型 C++ MLIR/TVM 黑盒盲搜）：

![图 3-1：Edge-AI NPU 全栈软件架构图（NPU 侧离线编译栈 + Host CPU 侧运行时调度栈）](assets/npu_software_stack_arch.svg)

**图 3-1：Edge-AI NPU 全栈软件架构图（NPU 侧离线编译栈 + Host CPU 侧运行时调度栈）**

**表 3-3：编译器 6 大 Pass 全链路职责与硬件痛点承接关系**

| Pass | 名称与归属席位 | 输入 → 输出 | 核心职责 | 承接的硬件微架构减法 |
| :---: | :--- | :--- | :--- | :--- |
| **Pass 1** | **图导入与无环子图切分**（`3.2a`） | ONNX/LLM → `GraphIR` | 常量折叠、形状推导与 Union-Find 最大无环聚合（按硬件能力切分，不按 L1 切碎） | 把 Host CPU 握手压到 1–3 次（`<2.5%` 延迟开销） |
| **Pass 2** | **算子融合与量化定标**（`3.2a`） | `GraphIR` → 量化融合 `GraphIR` | `Conv/Linear+Bias+Quant+Act+Res` 融合、PTQ 校准（视觉 INT8 `<1.0%` 掉点；LLM W4A8 PPL `<0.3`） | 喂饱 `PPU_STORE` 单遍融合流水 |
| **Pass 3** | **Roofline 分块与 L1/DDR 规划**（`3.2b`） | `GraphIR` → `ScheduleIR` | Roofline 选 `(M_t, K_t, N_t)`、L1 级联零 DDR 往返与 Hillclimb 静态 Arena 生命周期规划 | 彻底替代硬件 Cache，运行时 `0 malloc` |
| **Pass 4** | **权重分形重排与循环/`@AGU` 分配**（`3.2b`） | `ScheduleIR` → 物理布局 `ScheduleIR` | 权重离线重排为 `16×8×16` 分形布局；嵌套循环映射 4 级 HW Loop + `@AGU0..7` 乒乓 | 彻底消化无核内 SU 限制 |
| **Pass 5** | **微核展开、5 管道同步与死锁门禁**（`3.2c`） | `ScheduleIR` → `MachineIR` | 调用算子库（`3.1`）展开微核；插 `SET/WAIT_EVENT` 并静态核查 `#SET==#WAIT`、令牌 `≤15`、无环死锁 | 彻底替代硬件全乱序计分板 |
| **Pass 6** | **Shadow CSR 消冗与 `.npub` 打包**（`3.2c`） | `MachineIR` → `.npub` | 消除冗余 `CFG_SETI`，按 SSOT 自动派生编码器打包 128B Header/Tables + 机器码 + 权重 | 保证软硬二进制 100% 零漂移 |

## 4. Roofline 性能模型与 PPA 预算

### 4.1 Roofline 屋顶性能模型

为了在流片与写代码前量化判断各典型网络究竟卡在“算力”还是“片外 DDR 带宽”（并对应下钻到子文档 [`1.4 CA Model`](../verif/ca_model/p1_ca_model_lld.md) 做周期精确仿真），我们建立 Roofline 屋顶性能模型：

$$P_{\text{eff}} = \min\Big(P_{\text{peak}} \times \eta_{\mu\text{arch}},\;\; I_{\text{off-chip}} \times B_{\text{eff}}\Big)$$

其中各项关键指标均由第 3.1 节硬件规格直接推导得出：
1. **硬件峰值算力 $P_{\text{peak}}$ 与有效片外带宽 $B_{\text{eff}}$**：
   - **Gen-1（4T）**：单核 `2,048` INT8 MAC × `2 Ops/MAC`（1 乘 1 加）× `1.0 GHz` = **`4.096 TOPS`**；配 64-bit LPDDR5-5500（理论 `44 GB/s`，计入刷新、Bank 冲突与调度开销按 ~73% 有效率折算）得 **$B_{\text{eff}} = 32\text{ GB/s}$**。
   - **Gen-2（20T）**：`4` 核 × `2,048` MAC × `2 Ops/MAC` × `1.25 GHz` = **`20.48 TOPS`**；配 128-bit LPDDR5X-8533（理论 `136.5 GB/s`，按 ~73% 有效率折算）得 **$B_{\text{eff}} = 100\text{ GB/s}$**。
2. **硬件峰值拐点（Ridge Point，$I_{\text{ridge, peak}} = P_{\text{peak}} / B_{\text{eff}}$）**：
   - **Gen-1（4T）**：$4,096\text{ GOps/s} \div 32\text{ GB/s} = \mathbf{128\text{ Ops/B}}$；**Gen-2（20T）**：$20,480\text{ GOps/s} \div 100\text{ GB/s} \approx \mathbf{205\text{ Ops/B}}$。
   - **物理含义**：当网络每从片外搬运 `1 B` 数据对应的计算量（片外算术强度 $I_{\text{off-chip}}$）低于拐点时，性能落在左侧斜线上（**带宽受限**）；高于拐点后进入右侧水平平台区（**算力受限**）。
3. **稳态有效天花板与有效拐点（为何图中右侧负载点落在实线下方、虚线附近）**：
   - 实线横线代表 100% 理想硬件峰值（`4.096T / 20.48T`），任何端到端整网因 Tile 边界 Padding、流水线排空/启动以及 Softmax/Norm 等非矩阵算子开销，都无法触及 100% 实线，实测稳态微架构有效率通常在 $\eta_{\mu\text{arch}} \approx 64\%$（约 `55%–68%`）。
   - 因此图中额外标出**虚线稳态有效天花板**：4T 为 $4.096 \times 64\% = \mathbf{2.62\text{ TOPS}}$（有效拐点 $2,621 \div 32 \approx \mathbf{82\text{ Ops/B}}$），20T 为 $20.48 \times 64\% = \mathbf{13.1\text{ TOPS}}$（有效拐点 $13,107 \div 100 \approx \mathbf{131\text{ Ops/B}}$）。右侧 `YOLOv8s`（4T `2.5T` / 20T `12.0T`）与 `LLM Prefill`（4T `2.5T` / 20T `12.8T`）作为真实整网有效算力落点，正位于 100% 峰值实线下方、紧贴 64% 虚线天花板附近。
4. **典型负载落点速算**：
   - **LLM Decode（`M=1`, W4A8）**：单 token 生成时每个 W4 权重（`0.5 B`）仅做 `2 Ops`（纯权重上限 `4 Ops/B`），计入 KV-Cache 读写与分组 Scale 后 $I_{\text{off-chip}} \approx 3.5\text{–}3.8\text{ Ops/B}$，远低于拐点，算力直接等于 $I \times B_{\text{eff}}$（4T：$3.7 \times 32 \approx 0.12\text{ TOPS}$；20T：$3.7 \times 100 \approx 0.37\text{ TOPS}$）。
   - **DW-CNN（MobileNetV2）**：$I \approx 30\text{–}60\text{ Ops/B}$，因 DWConv 当前由 `16-Lane Vector` 而非 `2,048 MAC` 的 MXU 执行，受阿姆达尔定律约束，落点明显低于带宽斜线（MFU `12%–20%`）。

![图 4-1：Gen-1（4T）与 Gen-2（20T）屋顶模型及典型端侧负载有效算力落点](assets/npu_roofline_4t_20t.svg)

**图 4-1：Gen-1（4T）与 Gen-2（20T）屋顶模型及典型端侧负载有效算力落点**

**表 4-1：典型端侧网络算法在 4T（32 GB/s 有效）与 20T（100 GB/s 有效）上的纯 NPU 有效算力与 MFU 评估**

| 典型网络 / 阶段 | 片外算术强度（4T 无 L2 vs 20T 含 L2） | 瓶颈属性 | Gen-1（4T）纯 NPU 有效算力 | Gen-2（20T）纯 NPU 有效算力 | 决定实测体验的硬件杠杆 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **LLM Decode (`M=1`, W4A8)** *(Ctx 512–1024, GQA, g=128)* | **~3.5–3.8 Ops/B** *(4K 降至 <3.0)* | 极度带宽受限 | **~0.12 TOPS**（~3%）；3B ≈ 18–20 tok/s | **~0.36–0.38 TOPS**（~1.9%）；10B ≈ 18–19 tok/s | **W4A8 随路解包** + `AXI Outstanding=16` |
| **轻量 DW-CNN（MobileNetV2）** | **~30–60 Ops/B** | **计算侧阿姆达尔瓶颈** | **~0.5–0.8 TOPS**（12–20%） | **~2.5–3.8 TOPS**（12–19%） | 若主打轻量 DW 须评估 MXU 对角 DW 旁路 |
| **标准视觉 CNN（YOLOv8s, 28.6G）** | **4T: ~120–160 · 20T: ~180–260** | 算力受限 | **~2.2–2.8 TOPS**（55–68%）；纯 NPU ≈ 77–95 fps | **~10.5–13.5 TOPS**（51–66%）；多路高清实时 | **L1 256–512 KB 双缓冲** + `PPU` 融合 + 20T Shared L2 |
| **LLM Prefill (`Seq=512`) / ViT** | **4T: ~280–400 · 20T: ~550–800** | 算力受限 | **~2.2–2.6 TOPS**（55–64%）；3B 512t ≈ 1.2–1.4 s | **~11.5–13.5 TOPS**（56–66%）；10B 512t ≈ 0.8–0.9 s | **20T Shared L2 广播 NoC** + 独立 Vector/SFU |

- **Roofline 决策反转边界（Flip Condition）**：若 Gen-1 因极低 BOM 被迫退回 **32-bit LPDDR4X（有效带宽仅 `~13–15 GB/s`，拐点右移至 `~280 Ops/B`）**，W4 稠密权重无损压缩率仅 `1.05×–1.15×` 无法弥补 `2×` 带宽缺口，应直接下调至 2T SKU 或转向 1.5B/2B 模型。

### 4.2 模块级 kGE 与 SRAM 预算

本节将单核 `2,535 kGE` 纯逻辑面积天花板与 `303 KB` 片上主 SRAM 预算按五大物理子系统拆解，作为芯片团队 Yosys 综合审计的量化护栏（与 [芯片总设计表 3-2](chip_design_master.md#3-gen-1-架构目标-vs-iter-1-实现偏差与-4t-ppa-摘要) 保持同口径一致）。门数统计口径为标准 2-input NAND 等效门（纯组合与时序逻辑，不含 SRAM 宏单元，按 12nm/28nm 标准单元库估算）；`Phase 2A-1` 经 `[CONTRACT-ECO-21C-04]` 将 `IBUF_A` 扩至 `4 KB` 后，纯逻辑相对 `2 KB` 仅增 `+1.88 kGE`（`+108` 控制 DFF），全片 Yosys 实测纯逻辑 **`~1,618.9 kGE`**（较 `Iter-1` 净降 `-202 kGE / -11.1%`），远低于 `2.22–2.85 MGE` 预算上限。

**表 4-2：Gen-1 4T 模块级逻辑门数（kGE）与片上 SRAM 预算拆解表**

| 模块名称 | 标称预算（kGE） | 允许区间（kGE） | SRAM 宏容量（KB） | 第一性原理门数估算依据 |
| :--- | :---: | :---: | :---: | :--- |
| **`Global CSU` + `Core Frontend`** | **160** | `140–180` | `InstBuf 4 + RF 1` | AXI4-Lite MMIO、48b Shadow CSR 快照、4 级 HW Loop、`@AGU0..7`、5 管道 FIFO、16×4b Scoreboard |
| **`TMA_LD & TMA_ST`** | **275** | `240–310` | `AXI/Im2Col FIFO` | 双 256b AXI4 Master（`Outstanding=16`）、4KB 拆包对齐、随路 Im2Col 无除法坐标机、Resize 与 L1 转置 |
| **`MXU`（`16×8×16` + W4A8）** | **1,400** | `1,250–1,550` | `IBUF_A 4 + IBUF_B 2 + ACC 32` | 2,048 INT8 MAC 阵列（~1,050 kGE）+ W4A8 反量化与 `gemv_fold`（~220 kGE）+ 双体 `ACC` 512b 仲裁与斜向转置（~130 kGE） |
| **`PPU` + `Vector/SFU`（16-lane）** | **450** | `380–520` | `LUT_SRAM 4` | `PPU` 3 级融合流水（~130 kGE）+ 16-lane `Vector ALU`（~170 kGE）+ FP32 Reduce 与 SFU 引擎（~150 kGE） |
| **`L1 Crossbar` + `soc_top`** | **250** | `210–290` | `L1 256` | 16-Bank × 5 管道 Crossbar 仲裁与反压、时钟门控、复位同步及 AXI 异步 FIFO |
| **Gen-1 4T 单核总计** | **2,535 kGE** | **2.22–2.85 MGE** | **303 KB（含 `V_MASK` 303.5 KB）** | 纯逻辑预算严格落在 `2.20–2.85 MGE` 目标带内，目标主频 **1.0 GHz** |

### 4.3 跨迭代 PPA 实测对比表

本节按迭代节点汇总从 `Iter-1` 基线到 `Iter-3B` 的五维 PPA 实测结果、与目标天花板的差距以及对应派发的微架构优化单。其中 `Phase 2A-1` 在推进全引擎流水化（`OPT-I2-01..05`）过程中识别出大内积维（`K_t > 128`）在 `2 KB IBUF_A` 下的 3-切片驱逐瓶颈，已通过 `[CONTRACT-ECO-21C-04]` 将 `IBUF_A` 扩容至 `4 KB`，完整演进脉络与复盘因果见 [微架构详设 §5 微架构跨迭代演进与优化轨迹](microarchitecture_core_detail.md#5-微架构跨迭代演进与优化轨迹) 与 [§5.3 专题复盘](microarchitecture_core_detail.md#53-专题复盘ibuf_a-从-2-kb-扩容至-4-kb-的因果分析与工程留痕)。

**表 4-3：Iter-1 ~ Iter-3 跨迭代 PPA 实测差距复盘与优化派单清单**

| 迭代节点 | 评测负载 | CA 预测 vs. RTL 误差 | 实测 PPA（面积 / MFU / 带宽 / 主频功耗） | 与目标差距（Delta） | 根因定位与下轮优化单 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`Iter-1`（P1 `G2-Sim` v1.6 实测）** | 7 微基准 + 5 `.onnx → .npub` MLP × `K0=8/2`（24 点） | **24/24 `<15%`**（均值 **`3.08%`**，最大 **`9.08%`**） | • **面积（Yosys 4T `K0=8`）**：`2,712,194` 原语 ≈ **`~1,821 kGE`**（`71.8%`，`0 $_DLATCH`）；**`20×$mem_v2 = 293 KB`**（差 `+10 KB` P2/ECO 宏）<br>• **深度（`ltp -noff`）**：`mac_pe = 37/62`、`mxu_top = 57/62`（较旧 `119` 降 `-52.1%`）；`tma_top = 248`<br>• **性能（Verilator `K0=8`）**：`mlp_64x192x192` **`21,056` 拍**，AXI 有效带宽 `5.9–7.6 GB/s`，L1 冲突 **`0.00%`** | 面积余量充裕（留 `~714 kGE`），MXU 深度已清零；性能距完整 4T 目标仍有 **`2.93×–3.85×`** 缺口 | 根因：Iter-1 四引擎为功能优先串行 FSM 且 `K_t > 128` 触发 `IBUF_A` 慢模式；已派发 **`OPT-I2-01..05`** + **`[CONTRACT-ECO-21C-04]`** + **`OPT-I2-L1-XBG`**（见 [微架构详设 §5](microarchitecture_core_detail.md#5-微架构跨迭代演进与优化轨迹) 与 [Iter-1 校准报告](../verif/ca_model/iter1_ca_calibration_report.md)） |
| **`Phase 2A-1`（全流水化 + `[CONTRACT-ECO-21C-04]` · 已实测闭环）** | `mlp_64x192x192_res` + `64×256×64` + 24 点回归 | **实测 `MAE 0.60%`**（远优于 `≤ 5%` 门禁） | • **面积与深度（Yosys 4T `K0=8` 实测）**：全片同口径 **`~1,618.9 kGE`**（较 `Iter-1` 净降 `-202 kGE / -11.1%`，`4 KB IBUF_A` 纯逻辑净降 `-141.7 kGE`、扣 Foundry RF 宏净省 `~102–112 kGE`，`0 $_DLATCH`）；`mxu_top ltp = 59 (K0=2) / 62 (K0=8)`，全片 `npu_top` 稳守 **`120`**；KV260 `IBUF_A` 原生映 `RAM32M` 耗 **`0 BRAM36`**<br>• **性能（Verilator 实测闭环）**：`mlp_64x192x192_res` 从 `2 KB` `8,021` 拍压至 **`6,346` 拍**（减 `1,675` 拍，较 `Iter-1` `21,056` 拍提速 **`3.32×`**，`KV260_K2` `13,551` 拍）；`64×256×64` 压至 **`626` 拍**（较 `Iter-1` `2,949` 拍提速 **`4.71×`**，`KV260_K2` `2,087` 拍） | 全部 `Phase 2A-1` 门禁（`< 6,500` 拍、`ltp ≤ 120`、`CA MAE ≤ 5%`）均已实测达标闭环 | 已完成 `OPT-I2-01..05` 与 `[CONTRACT-ECO-21C-04]` 实测闭环（[复盘详见 §5.3](microarchitecture_core_detail.md#53-专题复盘ibuf_a-从-2-kb-扩容至-4-kb-的因果分析与工程留痕)），进入 `Phase 2A-2` 视觉通路叠加 |
| **`Phase 2A-2`（视觉通路 + YOLOv8s）** | YOLOv8s / ResNet-18 INT8 | `目标 ≤10%（热点 ≤5%）` | `待 Phase 2A-2 实测回填` | `目标 MFU ≥55% / 冲突 <5% / mAP 掉点 <1%` | 叠加 `Im2Col / Resize / DWConv` 通路与 `OPT-I2-L1-XBG` 跨 BG 调度 |
| **`Iter-2B`（LLM + 4T PPA 闭环）** | Qwen2.5-3B（Prefill/Decode） | `目标 ≤10%（热点 ≤5%）` | `待实测回填（补齐 OpenSTA 主频与功耗）` | `目标 3B Decode ≥15 tok/s` | `含 OPT-01 PPU→VEC 旁路实测裁决与 Tier-2 TacticPool 自动寻优底座` |
| **`Iter-3A/3B`（KV260 终验 + 20T）** | 3B 实板 + 10B 4 核 TP4 | `目标 ≤10%（热点 ≤5%）` | `待实测回填（KV260 150–200 MHz WNS≥0）` | `目标 4 核线性扩展` | `Gen-2 演进输入` |

---

## 5. 设计边界、影响范围与演进路线

### 5.1 设计边界与已知局限
1. **刻意不做项（Non-Goals）**：Gen-1 不设核内通用标量 CPU、不做硬件 Cache 一致性、不设独立卷积阵列（DWConv 走 `VEC_FMA`），也不支持动态条件跳转（`BEQ/JMP`）——上述全部由离线确定性编译器与图末 Host Fallback 承担。
2. **当前已知架构与性能短板**：
   - **轻量 DW-CNN 阿姆达尔长尾**：MobileNetV2 类重度 DWConv 网络在 `16-Lane VEC_FMA` 下 MFU 仅 `12%–20%`，若后续产品明确主打此类网络须在 Gen-2 评估 MXU 对角 DW 旁路。
   - **细粒度动态路由 MoE**：当前无 SU 控制面仅适合稠密 LLM 与粗粒度静态路由；若 Gen-3 转向每层动态路由 MoE，需在 `Global CSU` 引入轻量标量路由单元或硬件 Gather/Top-K 增强。
   - **新精度与压缩雷达项**：MXFP8 / Q19、硬件权重无损压缩与 `L1 512 KB` 面积 ROI 列入架构双轨雷达（仅在 Iter Gate 经 `1.4` PPA 门禁统一评审，不打断 Gen-1 主线）。

### 5.2 硬件变更软件影响速查

为避免硬件微架构优化误伤软件栈与验证回归，本节按对编译产物与接口契约的穿透范围，将所有硬件变更划分为 `L0 / L1 / L2` 三个爆炸半径等级。以本次 `[CONTRACT-ECO-21C-04]` 将 `IBUF_A` 扩至 `4 KB` 为例，因不改变 ISA 编码与 `.npub` 容器语义，对编译器和 Runtime 代码属于 `L0` 零侵入改动，仅需同步真源参数与周期模型代价曲线（`L1` 级协同）。

**表 5-1：架构级硬件变更对全栈软件与验证的爆炸半径等级速查**

| 爆炸半径等级 | 典型架构 / 微架构变更 | 软件与验证受影响范围 | 门禁要求 |
| :--- | :--- | :--- | :--- |
| **`L0`（纯 SSOT 零代码改动）** | `PHYS_K0=2/4/8` 折叠、AXI 位宽 `256b/128b`、内部不改语义的缓冲扩缩（如 `IBUF_A 2 → 4 KB`） | **0 行编译器/Runtime/Kernel 功能代码改动**，`.npub` 二进制 100% 通用 | 同步更新 `npu_sku_params.jsonc` + `1.4 CA` |
| **`L1`（局部代价模型 / 单算子）** | 引擎流水深变化（如 `mac_pe D_pipe=3`）、`PPU/TMA` 拍数提升、L1 容量切换 `256→512 KB` | `1.4 CA` + `3.2b cost_model` + `4.1 DV` 周期基线同步；指令编码不变 | 四方联动同步（`2.1 → 1.4 → 3.2b → 4.1`） |
| **`L2`（跨全栈高爆炸半径）** | 新增/修改 ISA Opcode、改变 `PPU` 融合语义、改变 `dtype[3:0]` 数值微规范或 `.npub` ABI | `arch/configs/` + `2.1 RTL` + `3.1/3.2/3.3` + `4.1–4.4` 全栈联动 | 必须走 `G1.5 ECO` 正式评审与三轴版本校验 |

### 5.3 团队职责与演进雷达

架构团队按算法、微架构/ISA、软件契约与量化 PPA 四个正交席位划分唯一签核边界，既防止跨栈规格多头漂移，也保证后续双轨演进时每项提案都有明确的技术责任人。具体各席位的主笔范围与专项雷达入口见下表。

**表 5-2：架构团队 4 个专职席位权责归属与持续演进雷达入口**

| 席位 | 核心职责与唯一签核权 | 专项详设与持续追踪雷达 |
| :--- | :--- | :--- |
| **`1.1 AI 算法分析师`** | 目标负载画像、量化精度红线（视觉 `<1.0%`、W4A8 PPL `<0.3`）、前沿模型（MoE/VLM/语音/MXFP8）瓶颈预研 | [algo_to_arch_optimization.md](algo_to_arch_optimization.md)（`ALGO-01..04`） |
| **`1.2 芯片微架构 & ISA 架构师`** | 顶层与 4 子系统微架构、表 3-1 规格总表、39 条 `ISA v1.0` 与 `arch/configs/` 硬件 `SSOT` 唯一签核；友商芯片竞分 | [npu_isa_v1.md](../arch/specs/npu_isa_v1.md)（`COMP-HW-01..03`） |
| **`1.3 软件与编译器架构师`** | `.npub` / `GraphIR` / `ScheduleIR` / `TileSpec` / `NpuHal` / Runtime C API 唯一签核；编译与驱动生态竞分 | [3. 软件与编译器设计](software_design_master.md)（`COMP-SW-01..03`） |
| **`1.4 PPA 量化守护者`** | Roofline、模块级 `2,535 kGE / 303 KB` 预算、周期精确 **`CA Model`**（`<15%` 门禁）与跨迭代 PPA 闭环 | [CA Model LLD](../verif/ca_model/p1_ca_model_lld.md) · [Iter-1 校准报告](../verif/ca_model/iter1_ca_calibration_report.md) |

### 5.4 行业参考原始资料

本文第 1.2 节的 7 类主流 NPU 竞品剖析、第 4.1 节的 Roofline 带宽口径与量化基准均锚定厂商公开一手资料与标准协议规范，严禁凭二手转述或估算凑数。读者可按表 5-3 逐项核验各项公开微架构参数、总线协议标准与学术出处。

**表 5-3：厂商官方硬件文档、总线协议与学术参考原始来源**

| 竞品 / 领域 | 对应核验内容 | 官方 / 学术原始资料来源 |
| :--- | :--- | :--- |
| **华为昇腾 Da Vinci** | Cube/Vector/Scalar 独立单元、5 专池与 910B AIC/AIV 拆分实测 | • [Huawei Ascend C Official Guide: Hardware Implementation](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)<br>• [Parallel Scan on Ascend AI Accelerators (arXiv 2505.15112)](https://arxiv.org/html/2505.15112v1) |
| **Arm Ethos-U85** | 128–2048 MAC、无 SU Command Stream、核内极小 SRAM 与 128b AXI | • [Arm Ethos-U85 Official Product Page](https://www.arm.com/products/silicon-ip-cpu/ethos/ethos-u85)<br>• [Arm AI Model Optimizer — Supported Devices](https://developer.arm.com/dev-docs/arm-ai-model-optimizer/supported-models-devices/supported-devices/) |
| **高通 Hexagon HTP** | IMT VLIW 标量 + HVX + HMX、统一多 Bank VTCM Scratchpad | • [Qualcomm QAIRT SDK — HTP Backend](https://docs.qualcomm.com/doc/80-63442-10/topic/htp_backend.html)<br>• [Qualcomm QAIRT SDK — HTP VTCM Sharing](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_vtcm_sharing.html) |
| **Intel NPU4（Lunar Lake）** | 48 TOPS NPU4、固件 MCU 总控与 6× 同构 NCE Tile | [Intel Official Support: Overview of Lunar Lake (NPU4)](https://www.intel.com/content/www/us/en/support/articles/000099574/processors/intel-core-ultra-processors.html) |
| **Apple ANE** | 16 核 38 TOPS（M4）、静态图执行与片上驻留原则 | • [Apple ML Research: Deploying Transformers on the ANE](https://machinelearning.apple.com/research/neural-engine-transformers)<br>• [Apple Newsroom: Apple introduces M4 chip](https://www.apple.com/newsroom/2024/05/apple-introduces-m4-chip/) |
| **NVIDIA NVDLA & UC Berkeley Gemmini** | 配置解耦、脉动阵列生成器与双 Bank Accumulator | • [NVIDIA NVDLA Primer](https://nvdla.org/primer.html) · [NVDLA GitHub](https://github.com/nvdla)<br>• [UC Berkeley Gemmini GitHub (`ucb-bar/gemmini`)](https://github.com/ucb-bar/gemmini) |
| **总线协议、Roofline 与基准模型** | AXI4、LPDDR5/5X、Roofline 数学定义与 YOLOv8s/Qwen2.5/AWQ | Arm AMBA AXI `IHI 0022E`；JEDEC `JESD209-4B/5B`；Williams et al., *Roofline*, CACM 2009；AWQ (MLSys 2024) / GPTQ (ICLR 2023) |
