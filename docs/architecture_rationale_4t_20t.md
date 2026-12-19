# 顶层架构设计：架构团队 4 席 Agent 独立分析、核心结论与演进计划

[TOC]

Status: **Stage 1 Architecture Master / 架构团队总入口（按 1.1~1.4 四席 Agent 分章 · 统一四段式闭环）**
Master Navigation: [0. 项目管理](project_plan.md) · **1. 架构设计（本页）** · [2. 芯片设计](chip_design_master.md) · [3. 软件与编译器设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **阅读与写作规范**：本文档由 **架构团队 4 个专职 Agent（`1.1 ~ 1.4`）** 按席位各自独立成章。每一章均严格遵循全项目统一的 **四段式闭环结构**：**① 职责与目标 → ② 行业/竞品/理论分析（含持续追踪台账） → ③ 核心结论与当前基线（图/表/ISA/契约） → ④ 下一步工作计划**。全站专业术语在 HTML 中均支持悬停释义与点击跳转至 [附录：术语表](glossary.md)。

---

## 零、 架构团队编队与章节归属（4 个专职席位）

**表 0-1：架构团队 4 个专职席位分工与本文档章节归属总表**

| 架构团队席位 | 核心工程职责与持续演进要求 | 本文档独立归属章节 | 当前完成度 |
| :--- | :--- | :--- | :---: |
| **1.1 AI 算法分析师** | 持续跟踪行业主流及前沿 AI 算法模型，提前做理论 PPA 评估并定位软硬件瓶颈；站在客户视角主动暴露软硬件不足，提出架构/特性/规格演进建议（含目标模型拆解与 MXFP8/Q19 评估） | **[第一章](#一-11-ai-算法分析师行业主流算法洞察目标负载画像与客户视角瓶颈)** + [algo_to_arch_optimization.md](algo_to_arch_optimization.md) | 负载画像与约束已定稿；持续追踪与量化红线台账 `待填充` |
| **1.2 芯片微架构 & ISA 架构师** | 顶层微架构、4T/20T 共架构与 39 条 `ISA v1.0` 冻结（维护 `arch/configs/` 硬件 `SSOT` 与 `G1.5 ECO`）；**主动持续开展业界友商芯片竞分**，协同 `1.1` 与 `1.3` 研判友商行为与自身架构优劣势 | **[第二章](#二-12-芯片微架构--isa-架构师竞品剖析微架构取舍目标架构与-isa-结论)** + [npu_isa_v1.md](../arch/specs/npu_isa_v1.md) | 竞分/取舍/架构图/ISA 总览已定稿；SSOT 哈希与持续竞分台账 `待填充` |
| **1.3 软件与编译器架构师** | 冻结 `.npub` / Graph IR / Schedule IR / `TileSpec` / 用户态 HAL / Host Runtime C API 契约；承接 `1.1` 软件瓶颈并与 `1.2` 协同评审适配代价；**主动持续开展编译器/运行时/推理框架与驱动生态竞分** | **[第三章](#三-13-软件与编译器架构师软件栈分层核心契约与生态竞分)** + [3. 软件与编译器总设计](software_design_master.md) | 软件分层图/竞分要点/契约总览已定稿；契约冻结哈希与持续生态台账 `待填充` |
| **1.4 PPA 量化守护者** | 设定 `Iter-0` 量化 PPA 预算（面积/SRAM/主频/功耗/MFU/带宽）、维护周期精确 **`CA Model`**（含面向模型/性能评估用户的 `ca_model.cli` 离线剖析指南）、每轮复盘“实测 vs. 目标”差距并执掌 `G1.5 ECO` 提案的 PPA 门禁 | **[第四章](#四-14-ppa-量化守护者roofline-推导ppa-预算基线与迭代闭环台账)** · **详设（v1.3 完备标杆 + 用户指南）**：[CA Model LLD](../verif/ca_model/p1_ca_model_lld.md) · **实测**：[Iter-1 校准报告](../verif/ca_model/iter1_ca_calibration_report.md) | Roofline、v1.3 CA 详设与 Iter-1 24/24 `<15%` 校准已完成 |

> **双轨协作与台账纪律**：`1.1 / 1.2 / 1.3` 的持续追踪与竞分台账严格遵循 [项目管理第六章](project_plan.md#六-架构持续演进机制与未来扩展路线双轨并行不阻塞-gen-1-主线) 的双轨节奏——每轮迭代末尾（Iter Gate）由 PM 主持、`1.4 PPA 守护者` 把关门禁统一评审，严禁迭代中途插队；所有台账统一按最小必填字段 `[编号 | 外部对象/客户痛点 | 理论PPA/生态影响 | 结论 | 归属(G1.5 ECO/Gen-2/Gen-3) | 责任人与消费者]` 登记。

---

## 一、 `1.1 AI 算法分析师`：行业主流算法洞察、目标负载画像与客户视角瓶颈

### 1.1 职责与目标
- **核心目标**：站在客户真实业务落地视角，持续跟踪行业主流及前沿 AI 算法模型，提前理论预判各算法在我方 4T/20T 芯片上的 PPA 表现与软硬件瓶颈，主动暴露架构/特性/规格短板并提出演进建议。
- **权责边界**：拥有基准负载定义权、瓶颈举证权与特性提案权（硬件规格与 `SSOT` 唯一签核权归 `1.2`，软件契约唯一签核权归 `1.3`，PPA 门禁归 `1.4`）；提案进入持续演进需求池，不打断当前已冻结迭代。

### 1.2 目标负载画像与行业主流算法分析

#### （1）Gen-1（4T）与 Gen-2（20T）两代目标产品负载画像

**表 1-1：Gen-1（4T）与 Gen-2（20T）两代产品线目标负载与物理约束画像**

| 维度 | Gen-1 产品线（≤ 4 TOPS） | Gen-2 产品线（~20 TOPS） | 对架构设计的直接约束 |
| :--- | :--- | :--- | :--- |
| **目标算力（INT8）** | ≤ 4 TOPS（单核 2,048 MAC @ 1.0 GHz ≈ 4.1 TOPS） | ~20 TOPS（4× 核合计 8,192 MAC @ 1.25 GHz ≈ 20.5 TOPS，靠工艺微缩提频） | 恰好构成 **1× 核 vs. 4× 核** 的整数倍横向扩展 |
| **视觉负载** | CNN（ResNet/YOLO）/ 轻量 ViT（1–2 路 30–60fps） | 多路高清检测 / VLM 视觉编码器（ViT-L/SigLIP） | 计算密集，需高 MAC 利用率、Conv2D 兼容与中间特征图片上驻留 |
| **LLM 规模上限** | **≤ 3B**（Qwen2.5-3B / Llama-3.2-3B） | **≤ 10B**（7B–10B 多模态/端侧大模型） | **Prefill 与多模态 ViT 拼算力（TTFT）**，**Decode 拼 DDR 带宽（Tokens/s）** |
| **W4A8 权重体积** | ~1.5–1.7 GB（含 Group Scale） | ~5.2–5.5 GB（含 Group Scale） | 10B 权重 + KV-Cache + OS **必然突破 32-bit 4GB 物理寻址墙** |
| **配套 DDR 带宽** | 64-bit LPDDR4X-4266 / LPDDR5-5500（峰值 34–44 GB/s，有效 ~27–35 GB/s；4T 基准取 **32 GB/s**） | 128-bit LPDDR5X-8000（峰值 128 GB/s，有效 **~100 GB/s**） | 10B Decode 算力需求 <0.5 TOPS 却极度吃带宽；20T 算力刚需在长上下文 Prefill 与 ViT |
| **预期端到端性能（含系统开销）** | YOLOv8s ~70fps；3B Prefill(512t) ~1.5s；3B Decode ~15–20 tok/s | 10B Prefill(512t) ~1.0s；10B Decode ~15–19 tok/s | 表 1-1 为**含 Host 调度与前后处理的保守端到端系统口径**；纯 NPU 核内算力见第四章表 4-1 |

*(估算口径：表 1-1 为端到端系统级保守预算；Prefill 按 `2 × 参数量 × Token数 + Attention` 估算，Decode 默认 `Context=512–1024, GQA, W4 g=128`。)*

#### （2）行业主流与前沿 AI 算法持续追踪 & 理论 PPA 瓶颈预分析台账（`待 1.1 滚动填充`）

| 编号 | 外部算法/模型对象与客户场景 | 理论 PPA / 软硬件瓶颈预分析（MFU、带宽、L1、回退风险） | 结论（采纳/舍弃/观察） | 目标归属（G1.5 ECO / Gen-2 / Gen-3） | 责任人与下游消费者 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `ALGO-01` | 视觉检测与轻量 CNN（YOLOv8/v10/v11、MobileNetV2） | `待 1.1 填充逐层算子占比、DWConv 阿姆达尔长尾与量化敏感度` | `待评估` | `Gen-1 基线 / G1.5` | `1.1` → `1.2 / 1.3 / 1.4` |
| `ALGO-02` | 端侧 Dense LLM / VLM（Qwen/Llama/Gemma 3B–10B、ViT/SigLIP） | `待 1.1 填充 Prefill/Decode/长上下文 KV 瓶颈与 W4A8 首尾层敏感度` | `待评估` | `Gen-1 / Gen-2` | `1.1` → `1.2 / 1.3 / 1.4` |
| `ALGO-03` | 新兴模型范式（轻量 MoE、端侧语音 Whisper/SenseVoice、Mamba/线性注意力） | `待 1.1 填充动态路由/FFT/状态空间扫描在我方无 SU 架构下的瓶颈与短板` | `待评估` | `Gen-2 / Gen-3` | `1.1` → `1.2 / 1.3 / 1.4` |
| `ALGO-04` | 新数据类型预研（MXFP8 / Q19 等块浮点/高动态范围格式） | `待 1.1 填充相对 W4A8/FP16 的精度收益与带宽 ROI 定量对比` | `待评估` | `Gen-2 候选` | `1.1` → `1.2 / 1.3` |

### 1.3 核心结论与基线约束
基于上述负载画像，向全栈输出 **四项核心架构设计标尺**（供 1.2 / 1.3 / 1.4 与下游团队统一遵循）：
1. **双负载兼顾**：既要高效跑视觉 CNN/ViT，又要原生支撑 3B–10B LLM 的 `M=1` Decode、W4A8、FlashAttention、RMSNorm、RoPE 与 KV-Cache；
2. **极小面积与 4T→20T 平滑共架构**：Gen-1 4T 不能背负云端重型控制面与死硅面积税，Gen-2 20T 必须 100% 复用单核 RTL 与指令集；
3. **精简团队可控的软硬件复杂度**：硬件 RTL 状态空间必须高度确定、可综合、可上 FPGA（Kria KV260）实测，避免陷入多套标量 CPU + Cache 一致性的验证泥潭；
4. **软件编译器友好**：片上存储与调度模型必须规则透明，便于自研编译器用确定性算法压榨 MFU。
- **当前已锁定的量化精度红线**：视觉 INT8（mAP/Top-1 掉点 `< 1.0%`）；LLM W4A8（`group_size=32/64/128`，Perplexity 漂移 `< 0.3`）。

### 1.4 下一步工作计划（`1.1 AI 算法分析师`）
- **`Iter-0`（当前下一步）**：完成 `ALGO-01`、`ALGO-02` 基准网络逐层算子占比、访存统计与量化敏感度清单，联合 `1.2` 在 `arch/specs/npu_isa_v1.md` 与 `arch/configs/npu_isa_v1.jsonc` 中冻结全栈数值契约。
- **`Iter-1 ~ Iter-3`（每轮 Iter Gate 滚动）**：持续更新 `ALGO-03`（前沿模型如 VLM/MoE/语音/线性注意力）与 `ALGO-04`（MXFP8/Q19），从客户落地视角主动暴露软硬件短板并沉淀至 [algo_to_arch_optimization.md](algo_to_arch_optimization.md)。

---

## 二、 `1.2 芯片微架构 & ISA 架构师`：竞品剖析、微架构取舍、目标架构与 ISA 结论

### 2.1 职责与目标
- **核心目标**：承接 `1.1` 的负载标尺与 `1.4` 的 Roofline 约束，深度剖析业界竞品硬件机理，完成核心微架构取舍、顶层芯片架构定义与 64-bit `ISA v1.0`（39 条正交指令）冻结，维护 `arch/configs/` 下硬件 **单一真源（SSOT）**；同时**持续开展业界友商芯片竞分**，协同 `1.1` 与 `1.3` 不断研判友商新动作与自身架构优劣势。
- **权责边界**：硬件微架构、ISA 编码与硬件 `SSOT` 的唯一签核 Owner；新特性须经 `1.4` PPA 门禁与 `1.3` 软件适配成本联合评估。

### 2.2 业界 7 类主流 NPU 竞品深度剖析与持续竞分

#### （1）业界 7 类代表性架构横向总览

**表 2-1：业界 7 类代表性 NPU 架构横向对比总表**

| 竞品架构 | 算力定位 | 控制面形态（有无核内 SU） | 片上存储形态 | 指令 / 编程模型 | 与我们目标的匹配度 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1. 华为昇腾 Da Vinci**（310/910A→310P→910B） | 云/边 20–300T+ | **有核内 SU**（标量微核 + I-Cache + Scalar Buffer） | 910A/310 融合核 5 专池（L1 1M/L0A·B 64K/L0C 256K/UB 256K）；910B 拆分为 AIC（L1 512K/L0C 128K+FixPipe）与 AIV（UB 192K） | 多管道显式异步（MTE/Cube/Vec/FixPipe）+ `SetFlag/WaitFlag` | **中（骨架极佳，体量过重）** |
| **2. Arm Ethos-U85** | 端侧 0.25–4T | **无核内 SU**（强绑定 Cortex-M/A Host，离线 Command Stream） | 核内极小 SRAM（29–267 KB），主要靠多路 128b AXI 访 SoC 共享 SRAM | 封闭宏算子（`CONV`/`MATMUL`/`ELEMENTWISE` + LUT），纯整数通路 | **中（轻控制极佳，大 LLM 扩展受限）** |
| **3. 高通 Hexagon HTP**（Snapdragon 8） | 手机 20–80T | **IMT 多线程 VLIW 标量 DSP + HVX + HMX 一体化** | 除传统 L2/L2-TCM 外，配 **统一 VTCM 多 Bank Scratchpad**（4–8 MB，旗舰 8 MB） | VLIW 标量与向量/矩阵指令紧耦合 | **中低（VTCM 极佳，DSP 过重）** |
| **4. Intel NPU4**（Lunar Lake） | PC 10–48T | **片上固件 MCU（LeonNN/RISC uP）总控** + 每 Tile 内嵌 **1× DPU + 2× SHAVE DSP** | 6× NCE Tile，每 Tile **1.5 MB CMX SRAM**（全芯片 9 MB CMX、12× SHAVE） | 固件 MCU 调度 + DPU 描述符 + SHAVE 向量编程 | **中（多 Tile 极佳，三套工具链过重）** |
| **5. Apple ANE** | 手机/PC 15–38T | 无用户可见 SU（私有硬件命令队列引擎） | 主流 16 核（Ultra 32 核）+ **~16–32 MB 片上 SRAM**（M4 约 32 MB，协同 SLC） | 私有静态编译图命令流 | **参考（静态执行理念佳，闭源大 SRAM 不可照搬）** |
| **6. NVDLA**（开源工业参考） | 端侧 0.5–4T | 无独立 SU（Host 经 CSB 写 Ping-Pong 寄存器组异步触发） | 固定 CNN 专用缓冲 | 寄存器配置 + 硬件状态机 | **低（纯 CNN 过时，仅借配置解耦）** |
| **7. Gemmini**（开源学术参考） | 0.5–8T | 紧耦合 RISC-V **RoCC 协处理器**（主核逐条发宏指令，内部解耦队列异步流水） | 多 Bank Scratchpad + 双 Bank Accumulator（带随路缩放/激活） | `config_*` + `mvin/mvout/compute` 紧凑宏指令 | **中（配置解耦极佳，缺独立长图异步）** |

#### （2）逐家架构框图与模块级机理深剖

##### 1. 华为昇腾 Da Vinci（Ascend 310/910A → 310P/910B）

![图 2-1：华为昇腾 Da Vinci 模块级架构图](assets/bench_ascend_davinci.svg)

- **模块级工作机理**：每颗 AI Core 顶部配有一颗独立的 **SU（Scalar Unit）标量微核**（自带私有 I-Cache 与 Scalar Buffer），运行通用标量指令来计算循环边界、Tiling 偏移，再把粗粒度张量指令压入 **MTE1/2/3、Cube、Vector、FixPipe** 各条异步队列；队列之间通过 **Event Scoreboard（`SetFlag/WaitFlag`）** 完成 RAW/WAR 同步。存储面方面，910A/310 融合核划分 5 个独立专用池（`L1 / L0A / L0B / L0C / UB`）；310P 引入 FixPipe；910B 物理拆分为 AIC（含 FixPipe，无 UB）与 AIV（UB 192K，1 AIC : 2 AIV）。
- **优势与端侧缺陷（微例）**：5 管道显式异步 + FixPipe 随路融合 + ND→NZ 分形权重极佳；但缩小到 4T 端侧核时，核内 SU 带来独立标量工具链与多核验证负担，且 256 KB 预算硬拆 5 独立专池会导致容量碎片死锁（跑大卷积时 `UB 64K` 闲置，跑 LLM Decode 归一化时 `L0A+L0B 64K` 空转，还多了 `MTE1` 二次搬运耗电）。
- **我们的取舍**：**100% 吸收 5 管道异步 + Event Scoreboard + 随路融合后处理（落地为 `PPU`）+ NZ 分形权重；坚决舍弃核内 SU 与 5 独立大专池（仅保留双 Bank `ACC`，其余四池合一为统一多 Bank `L1`）**。

##### 2. Arm Ethos-U85（端侧微控制 NPU 标杆）

![图 2-2：Arm Ethos-U85 模块级架构图](assets/bench_arm_ethos_u85.svg)

- **模块级工作机理**：核内**完全没有标量 CPU**，由离线编译器（Vela/Regor）静态编译为 **Register Command Stream**；核内仅配极小 SRAM（29–267 KB），重度依赖多路 128-bit AXI 直访 SoC System SRAM，内置 HW Weight Decoder 随路解压与 Elementwise Chaining + 硬件 LUT。
- **为什么“封闭宏算子菜单键”面对新算子与 3B–10B LLM 会切碎回退 CPU？（Online Softmax 实例）**：Ethos-U85 类似只有固定预设键的面板，没有可自由编排的通用 Vector 状态维持与跨 Tile 迭代原语。面对 **FlashAttention 跨 Tile Online Softmax**（每块更新 `m_new` 并用 `exp(m_old - m_new)` 动态重缩放历史 `O_old` 和 `l_old`），Vela 只能把图拦腰斩断：子图 1 算 `Q×K^T` → 落盘 DDR 发中断叫醒 CPU → CPU 算完写回 DDR → 再唤醒 NPU 跑子图 2（32 层产生 64+ 次切换）。此外，纯整数通路缺 W4A8 分组浮点 Scale 随路反量化、无硬件循环导致 32 层 6.4 万 Tile 展开后 Code Size 达 **3.8–7.7 MB**、且静态展开无法适配动态 `seq_pos`。
- **我们的取舍**：**吸收无 SU 轻控制、随路权重解压与离线静态编译；坚决拒绝封闭纯整数宏算子与无循环全展开，改用 39 条正交 64-bit 原语 ISA + 4 级 HW Loop + 原生 FP16/BF16 Vector/SFU**。

##### 3. 高通 Hexagon HTP（Snapdragon 8 系列）

![图 2-3：高通 Hexagon HTP 模块级架构图](assets/bench_qualcomm_htp.svg)

- **模块级工作机理与取舍**：IMT VLIW 标量 DSP + HVX + HMX 共用一块 **4–8 MB 统一多 Bank VTCM**。VTCM 彻底终结了固定专池碎片，但 IMT VLIW 静态打包深度耦合流水线延迟，维护成本极高。**我们的取舍**：**深度吸收统一多 Bank Scratchpad（落地为统一 `L1`）；彻底舍弃 IMT VLIW DSP，改用 5 管道显式硬件信号量解耦延迟**。

##### 4. Intel NPU4（Lunar Lake PC 端侧 NPU）

![图 2-4：Intel NPU4 模块级架构图](assets/bench_intel_npu4.svg)

- **模块级工作机理与取舍**：顶层片上固件 MCU（LeonNN）单点总控 + 6× 同构 NCE Tile（每 Tile `1× DPU + 1.5 MB CMX + 2× SHAVE VLIW DSP`）。验证了外置总控 + 同构多 Tile 复制拓扑，但 DPU 描述符 + SHAVE LLVM + LeonNN 固件构成三套异构工具链。**我们的取舍**：**吸收外置单点总控 + 多核同构复制；将固件 MCU 简化为纯硬件 `1× Global CSU`，将独立 SHAVE 替换为共享同一套 64-bit ISA 的 `Vector` 管道**。

##### 5. Apple ANE（Neural Engine）

![图 2-5：Apple ANE 模块级架构图](assets/bench_apple_ane.svg)

- **模块级工作机理与取舍**：16/32 核静态图命令队列引擎 + 旗舰工艺下 **~16–32 MB 片上 SRAM**（12–22nm 下 32 MB SRAM 需约 **105–145 MGE**，比我们整颗 4T 核大 40–50 倍）且闭源黑盒易静默回退。**我们的取舍**：**吸收无 SU 静态能效哲学，以 256–512 KB 紧凑 L1 + 开放 39 条正交原语 ISA 替代闭源黑盒与天价大 SRAM**。

##### 6. 开源参考：NVDLA（工业开源）与 UC Berkeley Gemmini（学术开源）

![图 2-6：NVDLA 与 Gemmini 开源参考架构对比图](assets/bench_nvdla_gemmini.svg)

- **取舍**：吸收 NVDLA/Gemmini 的“配置-执行解耦”（升级为 6-bit 分组 48-bit Shadow CSR）与双 Bank Accumulator（落地为 `ACC 0xC000/0xC800`）；摆脱 NVDLA 逐层写寄存器与 Gemmini RoCC 绑死宿主 CPU 的束缚，升级为独立 `1× Global CSU` + 5 管道异步 + 4 级硬件循环。

#### （3）业界友商芯片持续竞分与“要 / 不要”论证台账（`待 1.2 联合 1.1/1.3 滚动填充`）

| 编号 | 友商芯片/架构新动作 | 结合 1.1 算法 PPA 与 1.3 软件代价的分析 | 结论（采纳/舍弃/观察） | 目标归属 | 责任人与消费者 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `COMP-HW-01` | 端侧 NPU 硬件无损/有损权重压缩（如 Ethos-U85 权重解压） | `待 1.2 结合 W4 信息熵与 INT8 视觉压缩率更新面积/带宽 ROI` | `待评估` | `Gen-2 候选` | `1.2` → `PM / 1.1 / 1.4` |
| `COMP-HW-02` | 新一代端侧 NPU 微缩放浮点（MXFP8/FP4）与 MXU DW 旁路 | `待 1.2 结合 1.1 收益核算 IBUF/MXU 门数(kGE)与关键路径(ps)` | `待评估` | `Gen-2 候选` | `1.2` → `PM / 1.1 / 1.3 / 1.4` |
| `COMP-HW-03` | 友商多核 Cluster L2 拓扑与稀疏/MoE 硬件路由演进 | `待 1.2 持续跟踪高通/Intel/Arm/华为新作并与我方 20T 对比优劣` | `观察` | `Gen-2 / Gen-3` | `1.2` → `PM / 1.1 / 1.3` |

---

### 2.3 核心微架构取舍与量化论证

#### 1. 核心取舍一：为什么放弃核内 Scalar Unit（SU）？（完整量化净账 + 微例对照）

**表 2-2：精简专用 SU（12–24 KB 私有 SRAM）vs. 本芯片无 SU 方案的硬件面积、功耗与验证净账**

| 评估维度 | 方案 X：精简专用 SU（RV32IM + 8–16 KB I-Cache + 4–8 KB Scalar Buffer） | 方案 Y（本芯片）：无 SU + 轻控制替代件（含快照 FIFO） | 净差值（Y 相对 X） |
| :--- | :--- | :--- | :--- |
| **控制逻辑 + RF + 管道 FIFO** | • 精简 3/5 级 RV32IM 标量核：~25–45 kGE<br>• 5 管道发射队列 / Event Scoreboard / Command FIFO：~35–60 kGE<br>**逻辑总计：~60–105 kGE** | • 4 级 HW Loop + 5 管道 Issue/Event Scoreboard：~12–18 kGE<br>• `@AGU0..7`：~11–20 kGE；Shadow CSR：~11–14 kGE<br>• `S0..S255`（1 KB Compiled RF 宏，严禁用 DFF）：~10–28 kGE<br>• **5 管道按值快照 Command FIFO**：~24–45 kGE<br>**替代件总计：~68–125 kGE** | **逻辑基本打平（略高 ~8–20 kGE）** |
| **控制面私有 SRAM（含 Tag）** | 13–26 KB（~70–145 kGE） | 流式预取 FIFO 4–8 KB（~25–46 kGE） | **净省 SRAM ~9–18 KB（~45–100 kGE）** |
| **控制面等效总面积（占 4T 核）** | **0.13–0.25 MGE**（5%–9%） | **0.09–0.17 MGE**（3.5%–6.5%） | **4T 单核净省 ~1.5%–4.5%（~40–120 kGE）** |
| **工具链与验证复杂度（核心决策项）** | 需维护独立标量 C/LLVM 工具链 + 标量/张量保序 + 4 核自治 CPU 并发验证 | **单一 64-bit 指令流 + 单一 Python 离线编译器**；全周期确定性可静态校验 | **软硬件验证与工具链维护成本净降 40%–60%** |

**表 2-3：放弃核内 SU 的系统代价、缓解手段与架构拐点阈值**

| 代价维度 | 量化影响 | 工程缓解手段 | 架构拐点阈值 |
| :--- | :--- | :--- | :--- |
| **1. 指令流体积膨胀** | Loop Peeling + 尾块剥离致指令增 **~1.3×–2.5×**（单层 ~0.5–2 KB） | 4 级硬件循环 + `@AGU` 防全展开；4–8 KB FIFO 轻松容纳 | 单层指令 `> 16 KB` 时强制维度解耦尾块 |
| **2. Host 协同握手延迟** | 单次 **1–5 μs**；全图卸载下 Decode 每 Token 仅握手 1 次（`< 0.02%`） | Union-Find 最大无环聚合防切碎 | 单子图 `> 200 μs` 时开销 `< 2.5%`；`< 30 μs` 时飙升至 `15%–30%+` |
| **3. 真动态控制流上限** | 无 `BEQ/JMP` 条件跳转 | 规则条件用 `VEC_CMP + VEC_SEL`；图末 Sampling/NMS 回退 CPU（`< 1%–2%`） | 若 Gen-3 演进为每层动态路由的细粒度 MoE，届时评估硬件 Top-K/Gather 或 `Cluster Scalar Core` |

- **关键机理澄清（无 `loop/jump` 是否会导致单算子内频繁切 CPU？）**：**不会（切换严格为 0）**。以 `Conv2D 切 4 块 Tile` 为例：Ethos-U85 靠硬件 FSM + 编译器静态展开（32 层 6.4 万 Tile 膨胀至 3.8–7.7 MB 且无法适配动态 `seq_pos`）；本芯片靠 **4 级硬件循环栈（`LOOP_BEGIN/LOOP_END`）+ `@AGU0..7` 步进/乒乓 + `S` 槽动态 `cnt` + `count==0` 硬件跳过**，单层仅 ~1–2 KB，整张 32 层 Transformer 图由 Host 注入 1 次动态标量后脱离 CPU 独立跑完。

#### 2. 其余四大核心取舍结论
- **取舍二（统一多 Bank `L1` + 双 Bank `ACC`）**：2,048 MAC 量级下，统一多 Bank `L1`（默认 `256 KB`，可配 `512 KB`，32B/Line，16 Banks）并发带宽足以直接喂饱 `MXU`（入口仅留默认各 `2 KB` `IBUF_A/B` Skew FIFO），消除昇腾式 5 专池碎片；保留双 Bank `ACC`（`0xC000/0xC800`）实现累加与 `PPU` 写回重叠。
- **取舍三（视觉 CNN 兼容：`TMA_LOAD_IM2COL` + `VEC_FMA`）**：标准 Conv2D 靠 `TMA_LOAD_IM2COL` 复用 `MXU`（额外面积仅 ~0.2%–4%），DWConv 映射 `VEC_FMA`（0% 额外面积），避免 15%–25% 独立卷积阵列死硅。
- **取舍四（LLM Decode 带宽墙：随路 W4A8 + 原生 `M=1` 折叠 GEMV）**：权重 INT4 紧凑存放并在 `MXU` 入口随路分组反量化（有效权重带宽翻倍），同时 `gemv_fold_en=1` 折叠 `M=1` 避免阵列利用率跌至 1/16。
- **取舍五（Vector 内部双子单元拆分：`Vector ALU` + `Vector Reduce/SFU`，映射 ISA `CLASS 0x8` / `0x9`）**：Vector 管道（`pipe_id = 4`）内部并非一整块大而全的算术单元，而是拆分为两个微架构特征迥异的子模块：
  - **`Vector ALU` 子单元（对应 `CLASS 0x8: VEC`）**：默认 16-lane 纯逐元素（Element-wise）SIMD 数据通路（Add/Sub/Mul/FMA/Cmp/Sel/Cast/Quant/Perm），每 lane 彼此完全独立、无跨 lane 依赖、延迟固定且控制极简；
  - **`Vector Reduce/SFU` 子单元（对应 `CLASS 0x9: VEC_EXT`）**：承载跨 lane 树形归约（`VEC_REDUCE`，含 FP32 归约加法树）、流式比较排序（`VEC_TOPK`）以及分段多项式超越函数引擎 + 8 组 `LUT_SRAM`（`VEC_SFU`，覆盖 Exp/Rsqrt/Recip/SiLU/GELU/Sigmoid/Tanh）。
  - **拆分收益**：一是让硬件前端译码器仅凭最高 4-bit `CLASS` 即可 1 拍直分“简单逐元素 ALU”与“复杂归约/SFU”，避免长延迟超越函数与跨 lane 加法树拖累普通 SIMD 路径时序；二是为两个 `CLASS` 各自保留充裕的 `OPCODE` 扩展槽位，方便 Gen-2/Gen-3 独立演进。

#### 3. 核心微架构规格的逐点第一性原理硬算账（为什么是这些精确数字？）

为避免只给结论不讲由来，下面把本架构最核心的 4 组硬件数字背后的**备选方案、字节/带宽/周期硬算账与淘汰理由**逐一摊开：

1. **为什么矩阵阵列定成 `M0×K0×N0 = 16×8×16`（2,048 MAC），而不是 `32×2×32` 或 `8×32×8`？**
   - 同样是 `2,048 MAC`，不同三维拆分对应的带宽、复用率与端侧负载适配度天差地别：
   - **淘汰 `32×2×32`**：虽然表面上 A/B 读带宽最低（`32×2 + 2×32 = 128 B/cyc`），但 `M0=32, N0=32` 在端侧常见小分辨率/小通道层（如 YOLO 浅层、语音帧）和 LLM Decode（`M=1`）时边界 Padding 浪费极其严重，且单块 `32×32` INT32 累加器就要 `4 KB`（4 倍于 `16×16`），连带撑爆 `ACC` 容量与 `PPU` 位宽。
   - **淘汰 `8×32×8`**：虽然 `K0=32` 很深，但每拍双边读入需要 `8×32 + 32×8 = 512 B/cyc`（4 倍于 `32×2×32`，2 倍于 `16×8×16`），L1 Crossbar 必须多配一倍读端口，面积和功耗直接失控。
   - **拍板 `16×8×16` 的甜点账**：① `M0=16, N0=16` 完美对齐主流 CNN 通道数（16/32/64）和 Transformer `head_dim=64/128`；② 每拍双边读带宽 `16×8 + 8×16 = 256 B/cyc`（恰好等于 8 个 32B L1 Line），L1 16-Bank 轻松喂饱；③ `K0=8` 整除 W4A8 分组大小（`g=32/64/128`），且在 LLM Decode `M=1` 时通过 `gemv_fold_en=1` 可直接折叠成 `1×128×16` 吞下全部 2,048 MAC，利用率不崩塌。

2. **为什么 L1 选默认 `256 KB` + `32B/Line`（16 Banks = 4×4 BG），而不是 `128 KB / 512 KB` 或 `64B/Line`？**
   - **为什么是 `32B/Line`（而不是 `64B/Line` 或 `16B/Line`）**：`16×8×16` 阵列每拍读 A 需 `128 B`（4 Lines）、读 B 需 `128 B`（4 Lines），双边合计 `8 Lines/cyc`；加上 `TMA_LD`（256b = 1 Line/cyc）、`TMA_ST`（1 Line/cyc）、`PPU` 与 `VEC`（2 Lines/cyc），核内峰值并发约 10–12 Lines/cyc，因此 **16 Banks × 32B/Line（峰值 512 B/cyc，仲裁后稳定 ≥128 B/cyc 即 ≥1024 b/cyc）** 刚好留足并发余量。若改 `64B/Line`，遇到窄宽度向量（如 `M=1` 隐藏层切片或 16 列 INT8 块）会产生 50% 半行带宽浪费；若改 `16B/Line`，同样 256 KB 需要 32 个更碎的 SRAM 宏，外围译码与 Crossbar 面积激增。
   - **为什么默认 `256 KB`（而不是 `128 KB` 或直接锁死 `512 KB`）**：在 `128 KB` 下，YOLOv8s 双缓冲输入/权重/输出 Tile 与 Qwen2.5-3B Prefill 的 `Q/K/V` 分块极易发生 L1 装不下被迫反复切细碎 Tile（导致 DDR 重复读取暴涨）；而 `256 KB` 刚好能稳稳装下两类代表模型的 Ping-Pong 工作集，同时把单核 SRAM 总容量控在 `~301 KB`（面积甜点）。至于升级 `512 KB` 是否在特定大视觉模型上值回 ~0.25 mm² 额外面积，保留参数化选项交由 `1.4` 在 Iter-2B 用 CA Model + Yosys 量化拍板。

3. **L0 四个小缓冲区容量的逐项字节硬算账（`IBUF_A/B` 各 `2 KB`、`ACC` 双 Bank `32 KB`、`LUT_SRAM 4 KB`、`S0..S255 1 KB`）**：
   - **`IBUF_A / IBUF_B` 为何默认各 `2 KB`**：阵列单边每拍吃 `128 B/cyc`（INT8）。当 L1 Crossbar 出现偶发 Bank Conflict（3–6 拍抖动）或入口做 W4A8 解包/脉动错拍（Skew）时，单边至少要囤 **8 拍** 才能彻底吸收抖动不让阵列饿死（$8 \times 128\text{ B} = 1\text{ KB}$，刚好装下一个 `16×64` INT8 完整微块）；再叠加 **Ping-Pong 双缓冲 × 2**，精确得出 **$2 \times 1\text{ KB} = 2\text{ KB}$**。不做到 `8 KB` 是因为 `IBUF` 为每拍 1024-bit 读出的高频宽口小存储，单位面积极贵，`2 KB` 已把抖动藏净，再大几乎不涨利用率。
   - **`ACC` 为何独立做双 Bank `32 KB`（`2 × 16 KB`），且绝不放进 L1**：
     - *为何不能放进 L1*：`16×16` 脉动阵列每拍产生 256 个 INT32/FP32 累加值，读改写流量高达 $256 \times 4\text{ B} \times 2 = \mathbf{2,048\text{ B/cyc}}$，如果走 L1 Crossbar 会瞬间把全核带宽打死，必须紧贴阵列做专用静态累加器。
     - *为何单 Bank 是 `16 KB`（装 16 块 `16×16`）而非 `1 KB`（1 块）*：1 块 `16×16` INT32/FP32 占 $16 \times 16 \times 4\text{ B} = 1\text{ KB}$。如果单 Bank 只有 `1 KB`，搬进来的 A 行和 B 列只用 1 次就丢，L1/DDR 带宽打爆；扩到 `16 KB` 即可驻留 `4×4 = 16` 块（`64×64` 大输出 Tile），让 A 与 B 各复用 **4 次**、读带宽需求直降 4 倍；同时恰好严丝合缝卡住 LLM FlashAttention-2 单 Head 输出块（`Br=32 × head_dim=128 × 4B = 16 KB`）。
     - *为何必须双 Bank（`2 × 16 KB = 32 KB`）*：1 块 `16 KB` 算完后，`PPU_STORE` 按 512-bit/拍（`64 B/cyc`）流式读出并融合后处理需要 **$16\text{ KB} / 64\text{ B} = 256$ 拍**。双 Bank 让 `PPU` 排空 Bank0 的同时 `MXU` 立刻切到 Bank1 算下一个 Tile，彻底消除 256 拍写回气泡。
   - **`LUT_SRAM = 4 KB`（8 组 × 512 B）**：每组按 64 段多项式、每段 8 Byte 系数计算正好 `512 B`；8 组刚好同时常驻 `EXP / RSQRT / RECIP / LOG / SILU / GELU / SIGMOID / TANH` 或自定义激活表，整网推理零换表开销。
   - **标量寄存器堆 `S0..S255 = 1 KB`**：256 个 32-bit 槽 = $256 \times 4\text{ B} = 1\text{ KB}$，用极小的 Compiled RF 宏即可存放动态 `seq_pos`、循环边界与 Softmax 归约标量，面积比独立 Scalar CPU 小两个数量级。

4. **为什么切出 `1× Global CSU + N× NPU Core`，而不是把控制寄存器直接塞进 Core？**
   - 若控制寄存器直接放进单核，4T 单核看着省了一个模块，但演进到 Gen-2 20T（4 核）时，Host 驱动必须同时维护 4 套 MMIO、4 路中断和软件轮询同步，多核 `BARRIER` 延迟飙升且驱动全面重写；
   - 提前在 Gen-1 抽离 `Global CSU` 后，4T 与 20T 对 Host 呈现**完全一致的单一 AXI4-Lite 控制面与单次 Doorbell**，多核 `BARRIER` 在 `Global CSU` 内以纯硬件 1–2 拍汇聚完成，驱动与 Runtime 实现 100% 跨代复用。

---

### 2.4 核心结论（三大权威产出）：微架构框图 + 4T/20T 芯片规格总表 + `ISA v1.0`

> **成果归属与下游交接**：`1.2 芯片微架构 & ISA 架构师` 在完成竞品剖析与量化取舍后，直接向芯片团队（`2.1 ~ 2.3`）交付 **三项权威锁定成果**——**① 顶层微架构框图（含 4T→20T 演进）**、**② 4T/20T/KV260 芯片架构规格总表（表 2-5）**、**③ 64-bit `ISA v1.0` 完整指令集规范与硬件 `SSOT`**。芯片团队各子模块设计一律以此三项为唯一输入。

#### （1）成果一：顶层微架构框图与 4T → 20T 共架构演进
- **唯一对外总控桥梁（`1× Global CSU`）**：无论 4T 单核还是 20T 四核，Host CPU 永远仅通过同一套 AXI-Lite MMIO 与中断接口对接唯一 `Global CSU`。
- **可复制计算核积木（`NPU Core`）**：内置极轻量前端（64b 译码 + 4 级 HW Loop + `@AGU0..7` + `S0..S255` + 6-bit 分组 Shadow CSR + 16×4b Event Scoreboard）、**5 条显式异步执行管道（`TMA_LD` / `TMA_ST` / `MXU` / `PPU` / `VEC`）** 与 **统一多 Bank `L1` + 双 Bank `ACC`**（`IBUF_A/B` 为 `L1 → MXU` 间的硬件透明错拍/解包 FIFO）。主产品矩阵规格锁定为 **`M0×K0×N0 = 16×8×16`**（单核 2,048 MAC；KV260 上板仅通过 `PHYS_K0=2/4` 硬件时分折叠，`.npub` 零修改通用）。

![图 2-7：Edge-AI NPU Level 1 顶层芯片架构图（1× Global CSU + 1×~4× NPU Core）](assets/npu_core_l1_arch.svg)

在 Gen-1 预先锁定 **48-bit DDR 基址表 + 多核 `BARRIER` 端口 + 标准 AXI4 接口 + 软件两级编译** 4 项前瞻契约的前提下，`NPU Core` 核内零重构复制 4 份，核外强制补齐 **Shared L2（2–4 MB）+ 广播 NoC + 4 核 `BARRIER` 汇聚 + 128-bit LPDDR5X**：

![图 2-8：4 TOPS (Gen-1) → 20 TOPS (Gen-2) 核外系统演进与 TP4/DP4 数据流对比图](assets/npu_4t_20t_cluster_arch.svg)

**表 2-4：4T → 20T 三种架构演进方案对比与最终选型**

| 方案 | 架构形态 | 优点 | 致命缺陷 | 结论 |
| :--- | :--- | :--- | :--- | :---: |
| **方案 A：单核硬放大** | 20T 硬放大 5× 到 10K MAC 单核 | 编程模型单核 | 时序/布线爆炸、小算子利用率雪崩 | **否决** |
| **方案 B：两套独立架构** | 4T 与 20T 分开设计 | 局部微调自由 | RTL/验证/ISA/编译器成本全翻倍 | **否决** |
| **方案 C：核内 100% 复制 + 核外 4 项升级** | 同一 `Global CSU` + 同一 `NPU Core`；20T 补齐 Shared L2 + Broadcast NoC + 128b DDR + TP4/DP4 | 核内 RTL / ISA / 驱动 / 后端 100% 复用 | Gen-1 需提前预留 48-bit 基址与 `BARRIER` | **采纳** |

**三级存储搬运的显式与隐式微架构边界契约（`DDR ↔ L1 ↔ L0`）**

为兼顾访存延迟隐藏与跨配置二进制兼容，本架构在三级存储之间采用**“DDR ↔ L1 显式搬运、L1 → L0 (`IBUF`) 硬件自动预取、L0 (`ACC`) → L1 显式后处理写回”**的不对称设计：

| 数据流路径 | 是否需要显式指令 | 归属硬件管道 | 设计逻辑与微架构边界 |
| :--- | :---: | :---: | :--- |
| **DDR / L2 ↔ L1** | **需要**（`TMA_LD` / `TMA_ST`） | `TMA_LD` / `TMA_ST` | 外部存储延迟高（百拍级），必须由软件通过双缓冲（Ping-Pong）与 `SET_EVENT/WAIT_EVENT` 显式编排预取与写回，以与计算完全重叠 |
| **L1 → L0 (`IBUF_A/B`) → 阵列** | **不需要**（硬件全自动） | `MXU` 内部预取器 | `MXU_GEMM` 操作数直接填 L1 地址，由 `MXU` 内部自动按节拍读 L1 填满 `IBUF_A/B` 乒乓缓冲；绝不把小容量 `IBUF` 与 `PHYS_K0` 折叠细节暴露进 ISA，既省前端发射带宽又保证 `.npub` 跨配置零修改兼容 |
| **L0 (`ACC`) → L1** | **需要**（`PPU_STORE` / `ACC_RESCALE`） | `PPU` | `ACC` 结果通常需跨多轮 K 维迭代持续累加（`MXU` 不知何时算完），且出站前需单遍融合 Bias、量化、激活与残差加，故必须由软件在 K 循环结束时显式触发 `PPU_STORE` 写回 L1 |

#### （2）成果二：Gen-1（4T）/ Gen-2（20T）/ KV260 芯片架构规格总表（→ 芯片设计锁定输入）

**表 2-5：Edge-AI NPU 芯片架构规格输出总表（`1.2` 结论输出 → 芯片团队 `2.1 ~ 2.3` 唯一锁定输入）**

| 规格域 | 核心参数项 | Gen-1（4T 单核 ASIC） | Gen-2（20T 四核 ASIC） | KV260 FPGA 折叠验证态 | 协同锁定席位 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **顶层与算力** | 控制桥梁与核数 | `1× Global CSU` + **`1× NPU Core`** | `1× Global CSU` + **`4× NPU Core`** | `1× Global CSU` + `1× NPU Core`（同一份 RTL） | `1.2` |
| **顶层与算力** | 目标主频与峰值算力 | **`1.0 GHz`** · **4.10 TOPS** (INT8) / **2.05 TFLOPS** (FP16/BF16) | **`1.25 GHz`** · **20.48 TOPS** (INT8) / **10.24 TFLOPS** (FP16/BF16) | 100 MHz（Iter-1 冒烟）→ 150–200 MHz（Iter-3A 收敛） | `1.1 / 1.4` |
| **矩阵引擎（MXU）** | 逻辑 / 物理阵列维度 | **`M0×K0×N0 = 16×8×16`**（2,048 INT8 / 1,024 FP16 MAC） | 每核同左（Cluster 共 **8,192** INT8 MAC） | 逻辑不变，静态参数 **`PHYS_K0 = 2 / 4`** 时分折叠（`.npub` 零修改通用） | `1.2` |
| **矩阵引擎（MXU）** | 随路反量化与 Decode 折叠 | 入口随路 **W4A8 分组反量化**（`g=32/64/128`）+ **`gemv_fold_en=1`** 折叠 `M=1` | 每核同左（3 级流水适配 1.25 GHz） | 同左（随路 W4A8 与 GEMV 折叠全功能使能） | `1.1 / 1.2` |
| **数据类型** | 全通路支持 Dtype | 权重：`INT4/UINT4/INT8/FP16/BF16`；激活：`INT8/INT16/FP16/BF16`；累加：`INT32/FP32`；VEC/SFU：`FP16/BF16/FP32/INT32/INT8` | 全家族二进制兼容（预留 `dtype[3:0]` 槽位供 Gen-2 MXFP8/Q19 评估） | 同左 | `1.1 / 1.2` |
| **向量与后处理** | Vector / SFU 与 PPU | 默认基线：**Vector `16 Lanes` FP16/INT16**（`32B/拍`，1:1 对齐 L1 单行带宽；参数化可选 `32 Lanes`）；`V_MASK` + 2 级 Reduction 树 + PWL SFU + 8 组 `LUT_SRAM`（4 KB）；**PPU 3 级融合流水**（Bias/Quant/Act/残差 + `ACC_RESCALE`） | 默认基线：`16 Lanes`/核（可配 `32 Lanes`） | 同左（`16 Lanes`） | `1.2 / 1.4` |
| **片上存储层级** | 统一多 Bank `L1` | 默认基线：**`256 KB` / 核**（8,192 Lines，`0x0000–0x1FFF`；参数化可选 `512 KB`，架构窗口上限 1.5 MB），32B/Line，**16 Banks（4 Bank Groups × 4）**，聚合带宽 ≥ 1024 b/cyc | 默认基线：**`512 KB` / 核**（4 核共 2 MB 本地 L1） | **256 KB 100% 满血不缩水**（映射 URAM/BRAM） | `1.2 / 1.4` |
| **片上存储层级** | L0 缓冲（`IBUF_A/B` & `ACC`） | 默认基线：`IBUF_A/B` 各 **`2 KB`** 硬件透明错拍/解包 FIFO（可配 `4 KB`，不占 ISA 地址空间）；**双 Bank `ACC` 32 KB**（`2×16 KB`, `0xC000/0xC800`, 512-bit 读写） | 每核同左 | **双 Bank `ACC` 100% 满血不缩水** | `1.2` |
| **片上存储层级** | 片上共享 `Shared L2` & NoC | `0 KB`（AXI4 直连 DDR） | 默认基线：**`2 MB Shared L2`**（8 Banks，可配 `4 MB`）+ **读合并/权重广播 NoC** | `0 KB`（单核验证） | `1.2 / 1.4` |
| **控制面与 ISA** | 指令集与核内控制资源 | **64-bit `ISA v1.0`（39 条正交原语，无核内 SU）**；默认 **`4 KB`** 取指 FIFO（可配 `8 KB`）+ **4 级 HW Loop** + `@AGU0..7`（`pp_xor` 乒乓）+ `S0..S255`（1 KB RF）+ 6-bit 分组 48b Shadow CSR + **5 管道按值快照 FIFO** + **16×4b Event Scoreboard** | 每核独立 1 套 + `Global CSU` 4 核 `BARRIER` 硬件汇聚 | 同左（39 条 ISA 完整指令流） | `1.2 / 1.3` |
| **外部总线与时钟** | AXI4 / DDR / 寻址 / 时钟 | 默认基线：**双 256b AXI4**（`Outstanding=16`，`Burst≥INCR16/32`）；配套 **64b LPDDR5-5500（有效 32–35 GB/s）**；32b AXI4-Lite + IRQ；**48-bit 物理寻址**；核内单同步域 `clk_core` + AXI 异步 FIFO | 256b/核 AXI4（总 Outstanding=64）；配套 **128b LPDDR5X-8000（有效 ~100 GB/s）**；同一 AXI4-Lite + 48-bit 寻址 | 接入 ZynqMP PS HP0/HP1 128b AXI4 + HPM0 AXI-Lite + Linux UIO/CMA | `1.2 / 1.4` |
| **PPA 预算锚点** | 面积、MFU 与误差门禁 | 总核目标 **~2.20–2.85 MGE**；视觉/Prefill **MFU ≥ 55%**；3B Decode **≥ 15 tok/s**；`CA Model` vs. RTL 误差 **`< 15%`** | 4× 核 + Shared L2/NoC；MFU ≥ 55%；10B Decode **≥ 15 tok/s** | KV260 XCK26 资源安全余量，WNS ≥ 0 | `1.4` |

*(注：上述 Gen-1 默认基线为芯片团队 `2.1/2.2` 的唯一 RTL 综合与验证默认配置；括号内“可配上限”由架构师 `1.1/1.2/1.4` 在 `Iter-0/2B` 结合 Yosys 面积与 CA Model 实测做 PPA 量化权衡或用于高配衍生 SKU。完整参数公式推导见 [芯片参数化规格指南](chip_parameterized_spec.md)。)*

#### （3）成果三：64-bit `ISA v1.0`（39 条正交指令）与硬件 `SSOT` 冻结结论
微架构分析的最终法律契约落盘为 **64-bit 定长正交原语 `ISA v1.0`（共 39 条指令，分 P1/P2/P3 三阶段实现）**，完整逐位域编码见 [npu_isa_v1.md](../arch/specs/npu_isa_v1.md)：
- **四层寄存器模型**：① 张量数据层（`L1 0x0000–0xBFFF` 32B/Line + 双 Bank `ACC 0xC000/0xC800` + `LUT_SRAM 0xE000–0xEEFF`）；② 通用标量层（`S0..S255` 1 KB RF 宏，`S0=ZERO, S1=CORE_ID, S2=NUM_CORES, S3=CYCLE_LO`）；③ 地址生成层（`@AGU0..7` 支持 `EXT_32b`/`L1_16b` 与单拍 `pp_xor` 乒乓）；④ 流水线配置层（6-bit 分组 48-bit Shadow CSR，发射拍按值快照入 5 管道 FIFO）。
- **8 大指令家族总览（39 条）**：

**表 2-6：64-bit `ISA v1.0` 39 条正交指令家族总览**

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

- **硬件 `SSOT` 冻结与预留**：`ISA v1.0` 与 SKU 参数唯一权威定义为 `arch/configs/npu_isa_v1.jsonc` 与 `arch/configs/npu_sku_params.jsonc`（预留 `dtype[3:0]` 槽位 `0x7 / 0xD–0xF`、`CSU_CAP_MASK` 及 Gen-2 `Shared L2 / BARRIER` 契约），由 `gen_ssot_headers.py` 自动生成 `.svh/.h/.py`。

### 2.5 下一步工作计划（`1.2 芯片微架构 & ISA 架构师`）
- **`Iter-0`（WP-01 & WP-02，当前下一步）**：终审 39 条 ISA 编码、MMIO/IRQ/48-bit 地址映射与 L1 Bank/`pp_xor` 规则；固化 `arch/configs/npu_isa_v1.jsonc`、`npu_sku_params.jsonc` 及多语言生成器 `gen_ssot_headers.py`，登记 SSOT SHA-256 哈希过 G1 闸门。
- **`Iter-1 ~ Iter-3`（双轨滚动）**：管控 `G1.5 ECO` 兼容微调台账；持续更新 `COMP-HW-*` 友商芯片竞分台账；联动 `1.1` 与 `1.3` 量化评估 MXFP8/Q19、DW 旁路及 Gen-2/Gen-3 新特性的硬件面积/时序代价。

---

## 三、 `1.3 软件与编译器架构师`：软件栈分层、核心契约与生态竞分

### 3.1 职责与目标
- **核心目标**：承接 `1.2` 的无 SU 硬件模型与 `1.1` 的算法负载需求，设计高确定性的全栈软件架构，在 `Iter-0` 冻结软件栈全部内外接口契约以解耦软件 3 大块（5 席）与测试团队并行开发；同时**主动持续开展业界编译器、运行时、推理框架与驱动生态竞分**，不断反哺软件架构演进。
- **权责边界**：软件接口契约（`.npub` / IR / `TileSpec` / `NpuHal` / Runtime C API）的唯一签核 Owner；竞分得出的软件升级提案先入演进池，仅在 Iter Gate 经 PM 排期后下发软件团队。

### 3.2 业界软件与编译器生态分析及持续竞分

#### （1）5 大主流 NPU 编译器与推理生态核心竞分结论（详析见 [软件总设计第三章](software_design_master.md#32-业界主流-npu-编译器深度竞品分析与架构取舍)）
- **Arm Ethos-U Vela / Regor**：吸收早期纯 Python 快速迭代（热点再下沉 C++）、SRAM-first Cascading 与 Hillclimb 静态 Arena；补齐其缺失的 4 级硬件循环/`@AGU` 分配与 5 管道信号量调度。
- **MLIR + IREE / Apache TVM**：吸收多层 IR 严格隔离（`GraphIR → ScheduleIR → MachineIR`）与 BYOC Union-Find 无环子图切分；**Stage 1/2 坚决不上重型 C++ MLIR/LLVM 全家桶与黑盒 `MetaSchedule` 实测盲搜**，改用确定性 Roofline 解析代价模型实现毫秒级可复现编译。
- **Intel OpenVINO NPU / Huawei CANN**：吸收 Task 级 5 管道周期模型、Prefill 分桶 + Decode `seq=1` 静态化、以及离线 Macro-Tile 分形权重重排；舍弃重型运行时图引擎与核内标量编程栈。
- **开源推理框架与 Linux 驱动生态**：Gen-1（4T 内存敏感）优先薄适配 **`llama.cpp`（GGML Backend）** 与 **ONNX Runtime EP**；Gen-2（20T 多并发）对接 **vLLM Out-of-Tree Plugin**；驱动原型期用 **用户态 UIO + CMA** 避开内核开发泥潭，量产期平滑演进至标准 Linux **`drivers/accel/`（DRM + IOMMU）**。

#### （2）业界编译器 / 运行时 / 推理框架与驱动生态持续竞分台账（`待 1.3 滚动填充`）

| 编号 | 外部生态/开源项目动态 | 对我方编译/调度/易用性的理论与工程影响 | 结论（采纳/舍弃/观察） | 目标归属 | 责任人与消费者 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `COMP-SW-01` | Arm Vela→Regor / MLIR TOSA / IREE 端侧调度演进 | `待 1.3 跟踪 Cascading 与 L1 Arena 算法进展并评估是否引入` | `待评估` | `Iter-2 / Gen-2` | `1.3` → `软件 3.2 / 1.2` |
| `COMP-SW-02` | `llama.cpp` / ONNX Runtime EP / vLLM 硬件插件接口演进 | `待 1.3 跟踪 Paged KV / DLPack / DMA-BUF 零拷贝标准变化` | `待评估` | `Iter-2B / Gen-2` | `1.3` → `软件 3.3 / 1.1` |
| `COMP-SW-03` | Linux `drivers/accel/` DRM/NPU 主线驱动框架演进 | `待 1.3 跟踪多进程隔离、IOMMU 与调度器接口以指导量产演进` | `观察` | `Gen-2 / 量产` | `1.3` → `软件 3.3 / 1.2` |

### 3.3 核心结论：全栈软件架构、编译器 6-Pass 全链路设计与冻结契约

![图 3-1：Edge-AI NPU 全栈软件架构图（NPU 侧离线编译栈 + Host CPU 侧运行时调度栈）](assets/npu_software_stack_arch.svg)

#### （1）为什么编译器要设计成“3 层 IR × 6 大 Pass”？（第一性原理推导）
我们的硬件为了在 4T 面积下压出极致能效，刻意做了三项激进减法：**砍掉了核内通用标量 CPU（SU）**、**砍掉了硬件 Cache**、**砍掉了硬件全乱序计分板**。这三项硬件减法的本质，是把“运行时动态猜”转移成了“**编译期静态算明白**”。如果把图优化、L1 分块、循环展开、事件同步和指令编码全搅在一个大脚本里写，代码会迅速腐烂成谁也改不动的意大利面条。

因此，`1.3` 把编译器严格拆分为 **3 层中间表示（`GraphIR → ScheduleIR → MachineIR`）× 6 大顺序 Pass**，每一层只解决一类正交问题，且**单向传递、可独立落盘 dump 与逐层单测**：
- **`GraphIR`（算法计算图层）**：只关心数学等价性——把哪些算子切给 NPU、哪些回退 CPU、怎么融合算子、怎么定标量化，**完全不碰硬件 L1 容量和寄存器**。
- **`ScheduleIR`（硬件调度与内存规划层）**：只关心性能和片上内存——每个算子怎么切 Tile、哪些层间数据驻留 `256 KB L1` 零 DDR 往返、哪些放 DDR Arena、每个张量在 L1 的精确 32B Line 地址是多少、4 级硬件循环和 `@AGU0..7` 怎么配。
- **`MachineIR`（物理指令与同步层）**：只关心 5 条异步管道的并发正确性与二进制编码——把 `TileSpec` 展开成真实的 64-bit 微指令序列、插入 `SET_EVENT / WAIT_EVENT`、做静态死锁校验、消掉冗余 `CFG_SETI`，最后打包成 `.npub`。

> **为什么 Stage 1/2 坚持纯 Python + 确定性 Roofline 代价模型（而非直接上 C++ MLIR/TVM 自动调优）？**
> 一是端侧 4T 编译器在架构快速收敛期需要按天迭代 Pass 逻辑，纯 Python 写图优化与调度比 C++ MLIR 快 5–10 倍，且单张 YOLOv8s/Qwen-3B 图编译耗时仍在秒级（待量产期仅需把热点 Pass 下沉 C++）；二是 TVM `MetaSchedule` 类黑盒搜索需要上千次真机实测且结果不可复现，而我们的硬件无 Cache、时序 100% 确定，用 Roofline 解析代价模型即可在毫秒级算出全局次优/最优 Tiling 且每次编译 100% 确定性复现。

#### （2）编译器 6 大 Pass 全链路工作流与 3 席（`3.2a / 3.2b / 3.2c`）精确分工

一个原始模型（ONNX / GGUF）进入编译器后，按以下 6 个 Pass 逐级降维，最终产出可直接送进 NPU 执行的 `.npub` 二进制包：

| Pass | 名称与归属席位 | 输入 → 输出 | 核心工作内容（大白话拆解） | 替硬件解决的核心痛点 |
| :---: | :--- | :--- | :--- | :--- |
| **Pass 1** | **图导入与无环子图切分**（`3.2a`） | ONNX/LLM → 分区 `GraphIR` | 解析计算图、做常量折叠与形状推导；用 **Union-Find 最大无环聚合** 把所有连续 NPU 支持的算子合并为尽可能少的 `NPU_SUBGRAPH`（**按硬件能力切分，绝不按 L1 大小切碎**），只把 NMS / Top-P 等踢给 Host CPU | 把整张模型的 Host CPU 握手次数压到 1–3 次（`< 2.5%` 延迟开销） |
| **Pass 2** | **算子融合与量化定标**（`3.2a`） | 分区 `GraphIR` → 量化融合 `GraphIR` | 识别并融合 `Conv/Linear + Bias + Quant + Act + Residual`、`QKV` 合并、FlashAttention 模式及 RoPE/SwiGLU 模板；完成 PTQ 校准（INT8 Per-Ch / W4A8 Per-Group `g=32/64/128`）并校验精度掉点红线 | 喂饱 `PPU_STORE` 单遍融合流水线，消除中间张量多余读写 |
| **Pass 3** | **Roofline 分块与 L1/DDR 内存规划**（`3.2b`） | `GraphIR` → `ScheduleIR`（含 `TileSpec`） | 用 Roofline 代价模型为每个算子选最优 `(M_t, N_t, K_t)` 与 Ping-Pong 双缓冲方案；能塞进 `256 KB L1` 的相邻算子做 **L1 驻留级联（零 DDR 往返）**，装不下的用 **Hillclimb 静态生命周期算法** 规划 DDR Activation Arena（`EXT_BASE_1`）与 L1 Bank 无冲突地址 | 彻底替代硬件 Cache，实现运行时 **0 `malloc`、0 动态内存碎片** |
| **Pass 4** | **权重离线分形重排与循环/`@AGU` 分配**（`3.2b`） | `ScheduleIR` → 物理布局 `ScheduleIR` | 把权重离线重排成 `16×8×16` 硬件直读分形布局（含 W4A8 紧凑打包与 Scale/ZP 交错）；把嵌套分块循环映射为 4 级硬件循环栈（`LOOP_BEGIN/END`）与 8 槽 `@AGU0..7` 步进/乒乓翻转配置 | 彻底消化“无核内 SU”限制，避免循环展开撑爆 `4 KB InstFIFO` |
| **Pass 5** | **微内核展开、5 管道同步与死锁静态校验**（`3.2c`） | `ScheduleIR` → 同步化 `MachineIR` | 调用算子库（`3.1`）按 `TileSpec` 展开指令模板；自动插入跨管道 `SET_EVENT / WAIT_EVENT`；运行静态门禁核查 **`#SET == #WAIT` 守恒、单事件在途令牌 `≤ 15`、无环死锁与 L1/Bank 越界** | 彻底替代硬件全乱序计分板，编译期 100% 扼杀片上死锁 |
| **Pass 6** | **Shadow CSR 冗余消除与 `.npub` 打包**（`3.2c`） | `MachineIR` → `.npub` 二进制包 | 追踪 6-bit 分组 Shadow CSR 状态，删掉值未变化的冗余 `CFG_SETI`；按 `arch/configs/npu_isa_v1.jsonc` 自动生成的编码器发射 64-bit 机器码，将指令段、重排权重、常量表与 128B Header/Manifest 打包为单文件 `.npub` | 压缩指令体积、保证软硬件二进制编码 **100% 单一真源零漂移** |

#### （3）编译器与算子库/运行时的三大解耦契约
1. **`TileSpec` 单向契约（解耦 `3.2b` 调度器与 `3.1` 算子库）**：编译器中段（`3.2b`）只负责拍板分块尺寸、L1 Ping/Pong 地址与外部基址槽，封装成不可变的 `TileSpec` 结构体；算子库（`3.1`）像“乐高微内核生成器”一样接收合法 `TileSpec`，展开出经过手工压榨到极致双缓冲利用率的微指令序列，严禁算子库反向修改内存规划。
2. **用户态 Job-Level `NpuHal` 三后端多态（解耦 `3.3` Runtime 与硬件平台，无 QEMU）**：在用户态定义干净的 Job 级硬件抽象接口（`submit_job / wait_job / alloc_dma / sync_cache / read_pmu`），编译为 **2 套产物**——Mac 仿真包（`PVBackend` 功能速测 + `SimBackend` Verilator RTL 波形联调，零 Linux 内核代码）与 KV260 真机包（`LinuxUioBackend` 真实 UIO/CMA 硬件驱动 + `PVBackend`）。同一份 Host Runtime、动态 `seq_pos` 注入与图末 Fallback 代码在 Mac 和 KV260 上 **100% 零修改通跑**，未来量产只需新增一个 `DrmAccelBackend` 即可无缝切换至 Linux 主线 `drivers/accel/`。
3. **软件契约 `SSOT` 冻结清单**：`.npub` 128B Header/Tables Schema（`sw/compiler/ir/npub_format.py`）、`GraphIR / ScheduleIR / TileSpec`（`sw/compiler/ir/`）、`NpuHal` 与 Host Runtime C API（`sw/runtime/include/npu_hal.h`，预留 Paged KV、异步流与 DLPack/DMA-BUF 零拷贝接口）。

### 3.4 下一步工作计划（`1.3 软件与编译器架构师`）
- **`Iter-0` 收口（G1 闸门前，当前立即执行）**：落地 `.npub` Schema、`GraphIR / ScheduleIR / TileSpec` 数据结构、`sw/runtime/include/npu_hal.h` 与 `SimBackend` DPI-C ABI 头文件（与 `4.1 HW DV` 联签），供软件 5 席与测试 4 席直接 import/include 开工。
- **`Iter-1 ~ Iter-3`（双轨滚动）**：承接 `1.1` 识别的前沿模型软件短板，与 `1.2` 联合评估硬件新特性的软件适配代价，每轮 Iter Gate 更新 `COMP-SW-*` 生态竞分台账并规划 `llama.cpp`/ORT/vLLM 接入设计。

---

## 四、 `1.4 PPA 量化守护者`：Roofline 推导、PPA 预算基线与迭代闭环台账

### 4.1 职责与目标
- **核心目标**：用第一性原理屋顶模型（Roofline）锚定算力与带宽配比，在 `Iter-0` 制定 4T/20T 模块级 PPA 预算基线（面积/SRAM/主频/功耗/MFU/带宽），独立维护周期精确 **`CA Model`**（与负责功能对错的 `PV Model` 解耦），并在每轮迭代末尾量化复盘“实测 vs. 目标”差距、派发优化单，同时执掌 `G1.5 ECO` 提案的 PPA 门禁。

### 4.2 屋顶模型（Roofline）与算力带宽比理论分析

由屋顶模型（Roofline Model）：

$$P_{\text{eff}} = \min\Big(P_{\text{peak}} \times \eta_{\mu\text{arch}},\;\; I_{\text{off-chip}} \times B_{\text{eff}}\Big)$$

其中 $I_{\text{off-chip}}$ 为经片上 L1/L2 复用后的片外算术强度（Ops/Byte），$B_{\text{eff}}$ 为有效 DDR 带宽（约理论峰值的 80%），$\eta_{\mu\text{arch}}$ 为稳态有效率（约 **60%–75%**）。硬件峰值拐点为 **4T: 128 Ops/B，20T: 205 Ops/B**；有效微架构拐点（按 $\eta \approx 64\%$）为 **4T: ~82 Ops/B，20T: ~131 Ops/B**：

![图 4-1：Gen-1（4T）与 Gen-2（20T）屋顶模型及典型端侧负载有效算力落点](assets/npu_roofline_4t_20t.svg)

**表 4-1：典型端侧网络算法在 4T（32 GB/s 有效）与 20T（100 GB/s 有效）上的纯 NPU 有效算力与 MFU 评估**

| 典型网络 / 阶段 | 片外算术强度（4T 无 L2 vs 20T 含 L2） | 瓶颈属性 | Gen-1（4T）纯 NPU 有效算力 | Gen-2（20T）纯 NPU 有效算力 | 决定实测体验的硬件杠杆 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **LLM Decode (`M=1`, W4A8)**<br>*(Ctx 512–1024, GQA, W4 g=128)* | **~3.5–3.8 Ops/B**<br>*(4K 降至 <3.0)* | 极度带宽受限 | **~0.12 TOPS**（~3%）<br>3B ≈ 18–20 tok/s | **~0.36–0.38 TOPS**（~1.9%）<br>10B ≈ 18–19 tok/s | **W4A8 随路解包** + `AXI Outstanding=16` (`Burst≥INCR16/32`) |
| **轻量 DW-CNN（MobileNetV2）** | **~30–60 Ops/B** | **计算侧阿姆达尔瓶颈** | **~0.5–0.8 TOPS**（12–20%） | **~2.5–3.8 TOPS**（12–19%） | 若主打轻量 DW 模型须评估增 **MXU 对角 DW 旁路** |
| **标准视觉 CNN（YOLOv8s, 28.6G）** | **4T: ~120–160 · 20T: ~180–260** | 算力受限 | **~2.2–2.8 TOPS**（55–68%）<br>纯 NPU ≈ 77–95 fps | **~10.5–13.5 TOPS**（51–66%）<br>多路高清实时 | **L1 256–512 KB 双缓冲** + `PPU` 随路融合 + 20T Shared L2 |
| **LLM Prefill (`Seq=512`) / ViT** | **4T: ~280–400 · 20T: ~550–800** | 算力受限 | **~2.2–2.6 TOPS**（55–64%）<br>3B 512t ≈ 1.2–1.4 s | **~11.5–13.5 TOPS**（56–66%）<br>10B 512t ≈ 0.8–0.9 s | **20T Shared L2 广播 NoC** + 独立 Vector/SFU |

- **决策反转边界（Flip Condition）**：若 Gen-1 因极低 BOM 被迫退回 **32-bit LPDDR4X（有效带宽仅 ~13–15 GB/s，拐点右移至 ~280 Ops/B）**，由于 W4 稠密权重无损压缩率仅 1.05×–1.15× 不足以弥补 2× 带宽缺口，应优先**下调至 2T SKU 或转向 1.5B/2B 模型**，仅对 INT8 视觉权重启用无损压缩。

### 4.3 核心结论：硬件 PPA 参数锚点与 `Iter-0` 预算基线表

**表 4-2：Gen-1（4T）与 Gen-2（20T）PPA 硬件参数锚点与模块级预算基线骨架（`待 1.4 在 Iter-0 拆解填充`）**

| 维度 / 关键参数 | Gen-1（4T 单核 @ 1.0 GHz）目标预算 | Gen-2（20T 四核 @ 1.25 GHz）目标预算 | 测量来源与验收门禁 |
| :--- | :--- | :--- | :--- |
| **配套外部 DDR 与 AXI4** | **64-bit LPDDR5-5500**（有效 ~32–35 GB/s）；双 256-bit AXI4，`Outstanding=16`，`Burst ≥ INCR16/32` | **128-bit LPDDR5X-8000**（有效 ~100 GB/s）；256-bit/核 AXI4，`Outstanding=16/核` | `CA Model` / Verilator AXI Monitor（有效利用率 ≥ 80%） |
| **逻辑面积（7 大子模块拆解）** | **2,535 kGE**（允许 `2.22–2.85 MGE`，明细见表 4-2b；`Iter-1 v1.6` 实测 `~1,821 kGE = 71.8%`） | `4×核 + Shared L2/NoC`（待 Iter-3B 综合） | Yosys 4T 满血综合（`0 $_DLATCH`） |
| **片上 SRAM 预算** | `L1 256–512 KB + ACC 32 KB + IBUF 4–8 KB + InstFIFO 4–8 KB` | `4×L1 (512 KB/核) + Shared L2 2–4 MB` | SRAM 宏模型 + KV260 BRAM/URAM 实测 |
| **目标主频与时序** | ASIC 1.0 GHz / KV260 150–200 MHz（Iter-1 冒烟 100 MHz） | ASIC 1.25 GHz | Vivado STA（WNS ≥ 0）/ ASIC 综合 |
| **核心性能与 `CA Model` 精度** | 视觉/Prefill MFU ≥ 55%；3B Decode ≥ 15 tok/s | MFU ≥ 55%；10B Decode ≥ 15 tok/s | `CA Model` vs. RTL 周期误差 **`< 15%`** |

### 4.4 下一步工作计划与跨迭代 PPA 差距复盘台账（`1.4 PPA 量化守护者`）
- **`Iter-0`（WP-04，当前下一步）**：完成表 4-2 中 7 大子模块的 kGE 逻辑面积与 SRAM 预算拆解，并搭建参数化 `CA Model` 骨架（原生支持 `PHYS_K0=2/4/8` 折算系数）。
- **`Iter-1 ~ Iter-3`（每轮末尾强制闭环）**：在每个迭代准出前填写下表，定位流水气泡/Bank 冲突根因并向芯片/软件团队派发优化单：

**表 4-2b：Gen-1 4T 模块级逻辑门数（kGE）与 SRAM 预算拆解表（`Iter-0` 冻结基线，与 [芯片总设计表 2-1](chip_design_master.md#23-核心结论soc-集成架构与-4t-yosys-asic-ppa-台账骨架) 100% 一致）**

> 门数口径为标准 2-input NAND 等效门（纯组合/时序逻辑，不含 SRAM 宏单元；按 12nm/28nm 标准单元库估算），作为芯片团队 `Iter-1 / Iter-2B` Yosys 综合的硬天花板：

| 模块名称 | 标称预算（kGE） | 允许区间（kGE） | SRAM 宏容量（KB） | 第一性原理门数估算依据 |
| :--- | :---: | :---: | :---: | :--- |
| **`Global CSU` + `Core Frontend`** | **160** | `140–180` | `InstFIFO 4 + RF 1` | AXI4-Lite MMIO、48b Shadow CSR 快照、4 级 HW Loop、`@AGU0..7`、5 管道命令 FIFO、16×4b Event Scoreboard |
| **`TMA_LD & TMA_ST`** | **275** | `240–310` | `AXI/Im2Col FIFO` | 双 256b AXI4 Master（`Outstanding=16`）、4KB 边界拆包与对齐拼接、随路 Im2Col 无除法坐标机、Resize 插值与 L1 转置 |
| **`MXU`（`16×8×16` + W4A8）** | **1,400** | `1,250–1,550` | `IBUF 2×2 + ACC 32` | 2,048 个 INT8×INT8→INT32 MAC 阵列（~1,050 kGE）+ 入口 W4A8 分组反量化与 `gemv_fold` 复用（~220 kGE）+ 双 Bank `ACC` 512b 仲裁（~130 kGE） |
| **`PPU` + `Vector/SFU`（16-lane）** | **450** | `380–520` | `LUT_SRAM 4` | `PPU` 3 级融合量化/激活/残差与 `ACC_RESCALE`（~130 kGE）+ 16-lane FP16/FP32/INT8 `Vector ALU`（~170 kGE）+ 树形 FP32 Reduce 与 SFU 多项式引擎（~150 kGE） |
| **`L1 Crossbar` + `soc_top`** | **250** | `210–290` | `L1 256` | 16-Bank × 5 管道多端口 Crossbar 仲裁与反压、时钟门控、复位同步及 AXI 异步 FIFO |
| **Gen-1 4T 单核总计** | **2,535 kGE** | **2.22–2.85 MGE** | **301 KB（精确）** | 纯逻辑预算严格落在 `2.20–2.85 MGE` 目标带内，目标主频 **1.0 GHz** |

**表 4-3：Iter-1 ~ Iter-3 跨迭代 PPA 实测差距复盘与优化派单台账（由 `1.4` 与 PM 每轮强制回填）**

| 迭代节点 | 评测负载 | CA 预测 vs. RTL 误差 | 实测 PPA（面积 / MFU / 带宽 / 主频功耗） | 与目标差距（Delta） | 根因定位与下轮优化单（Ticket） |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`Iter-1`（P1 `G2-Sim` v1.6 闭环 · 2026-12-19 实测）** | 7 微基准 + 5 真实 `.onnx → .npub` MLP × `K0=8/2`（24 点） | **24/24 `<15%`**<br>均值 **`3.08%`**<br>最大 **`9.08%`** | • **面积（Yosys 4T `K0=8`）**：`2,712,194` 同口径原语 ≈ **`~1,821 kGE`**（占预算 `71.8%`，`0 $_DLATCH`，含 3 级 `mac_pe`）；**`20×$mem_v2 = 293 KB`**（距 `301 KB` 差 `+8 KB` P2 宏）<br>• **组合深度（Yosys `ltp -noff`）**：`mac_pe = 37 (K2) / 62 (K8)`、`mxu_top = 57 (K2) / 62 (K8)`（较改造前 `119` 降 **`-52.1%`**）；`tma_top = 248` 待 Phase 2A-1 拆拍<br>• **性能（Verilator `K0=8`）**：`mlp_64x192x192` **`21,056` 拍**（零退化，`+0.11%`），AXI 有效带宽 `5.9–7.6 GB/s`，L1 冲突 **`0.00%`**<br>• **主频/功耗**：`待 Vivado STA / OpenSTA 实测` | • 面积余量充裕（留 `~714 kGE`），MXU 时序深度风险已清零<br>• 性能距 4T 满血流水目标（`5,473` 拍 / `MFU 42.10%`）仍有 **`2.93×–3.85×`** 缺口；AXI 带宽利用率 `<24%` | • 根因：Iter-1 四引擎为功能优先串行 FSM（`TMA_LD 2.13` / `TMA_ST 5` / `PPU 4–6` / `VEC 6 cyc`）且 `K_t>128` 触发 `IBUF_A` 慢模式（暴慢 `5.5×`）<br>• **已派发 Iter-2A Phase 2A-1 优化单**：**`OPT-I2-01..05`**（硬件底座全流水化 + `tma_top/l1_xbar` 逻辑深度拆拍 + `IBUF_A` 转宏）+ **`OPT-I2-06` / `OPT-I2-L1-XBG`**（详见 [Iter-1 校准报告](../verif/ca_model/iter1_ca_calibration_report.md) 与 [Yosys PPA/LTP 报告](../ppa/gen1_4t_yosys_ppa_ltp_report.md)） |
| **`Iter-2A`（底座流水化 + 视觉 YOLOv8s）** | Phase 2A-1 基准 + YOLOv8s / ResNet-18 | `目标 <15%` | `待 Phase 2A-1/2A-2 实测回填` | `目标 MFU ≥55% / 冲突 <5%` | 先落地 `OPT-I2-01..05` 再叠视觉通路 |
| **`Iter-2B`（LLM + 4T Yosys/STA PPA）** | Qwen2.5-3B（Prefill/Decode） | `目标 <15%` | `待实测回填（补齐 OpenSTA 主频与功耗）` | `目标 3B Decode ≥15 tok/s` | `含 OPT-01 PPU→VEC 旁路实测裁决` |
| **`Iter-3A/3B`（KV260 终验 + 20T）** | 3B 实板 + 10B 4 核 TP4 | `目标 <15%` | `待实测回填（KV260 150–200 MHz WNS≥0）` | `目标 4 核线性扩展` | `Gen-2 演进输入` |

---

## 五、 架构团队下游交付基线与原始资料来源附录

### 5.1 架构团队 4 席向下游三大执行团队的锁定交接清单
1. **交付 [2. 芯片与硬件总设计](chip_design_master.md)**：直接承接 **`1.2` 微架构师三大成果（[2.4 节](#24-核心结论三大权威产出微架构框图--4t20t-芯片规格总表--isa-v10)）**——① 微架构框图、② **表 2-5 芯片架构规格总表**、③ [64-bit `ISA v1.0` 完整规范](../arch/specs/npu_isa_v1.md) 与 `arch/configs/` 硬件 `SSOT`——加上 `1.4` 的模块级 PPA 预算，作为 `2.1` 七模块、`2.2` SoC/PPA 与 `2.3` FPGA 的唯一锁定输入；
2. **交付 [3. 软件与编译器总设计](software_design_master.md)**：承接 **`1.3` 冻结的全套软件契约（3.3 节）**（`.npub` / `GraphIR` / `ScheduleIR` / `TileSpec` / 用户态 `NpuHal` 三后端 / Runtime C API）；
3. **交付 [4. 全栈测试总设计](test_design_master.md)**：承接 **`1.1` 量化精度红线、`1.2` `ISA v1.0` 真源与 `1.4` `CA/PV` 解耦边界**，独立搭建 L1/L2/L3 Bit-Exact 验证闭环。

### 5.2 附录：竞品与行业参考原始资料来源

#### A. 厂商官方硬件文档与协议规范

| 竞品 / 协议规范 | 对应核验内容 | 官方原始资料来源 |
| :--- | :--- | :--- |
| **华为昇腾 Da Vinci** | Cube/Vector/Scalar 独立单元、`GM → UB → Vector → UB → GM` 数据流与 FixPipe 架构 | [Huawei Ascend C Official Guide: Basic Architecture - Hardware Implementation](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html) |
| **Arm Ethos-U85** | 128–2048 MAC 扩展、无 SU Command Stream、核内极小 SRAM 与多路 128-bit AXI | • [Arm Ethos-U85 Official Product Page](https://www.arm.com/products/silicon-ip-cpu/ethos/ethos-u85)<br>• [Arm AI Model Optimizer — Supported Devices (Ethos-U85)](https://developer.arm.com/dev-docs/arm-ai-model-optimizer/supported-models-devices/supported-devices/) |
| **高通 Hexagon HTP** | IMT VLIW 标量 + HVX + HMX、统一多 Bank VTCM Scratchpad 共享机制 | • [Qualcomm QAIRT SDK — HTP Backend](https://docs.qualcomm.com/doc/80-63442-10/topic/htp_backend.html)<br>• [Qualcomm QAIRT SDK — HTP VTCM Sharing](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_vtcm_sharing.html)<br>• [Qualcomm Hexagon SDK — Introduction to NPU](https://docs.qualcomm.com/doc/80-77512-1/topic/hexagon-dsp-sdk-introduction-to-npu.html?product=1601111740010422&latest=true) |
| **Intel NPU4（Lunar Lake）** | Core Ultra Series 2 (Lunar Lake) 48 TOPS NPU4 架构概览 | [Intel Official Support: Overview of Lunar Lake (Intel Core Ultra Series 2 / NPU4)](https://www.intel.com/content/www/us/en/support/articles/000099574/processors/intel-core-ultra-processors.html) |
| **Apple ANE** | 16 核 38 TOPS（M4）、静态图执行模型、64B 对齐与片上驻留优化原则 | • [Apple Machine Learning Research: Deploying Transformers on the ANE](https://machinelearning.apple.com/research/neural-engine-transformers)<br>• [Apple Newsroom: Apple introduces M4 chip](https://www.apple.com/newsroom/2024/05/apple-introduces-m4-chip/) |
| **NVIDIA NVDLA** | CSB 寄存器接口、Ping-Pong 双组配置与硬件可配参数 | • [NVIDIA NVDLA Official Hardware Primer](https://nvdla.org/primer.html)<br>• [NVIDIA NVDLA Official GitHub](https://github.com/nvdla) |
| **AMBA AXI4 & LPDDR5/5X 规范** | AXI4 突发/在途协议与 LPDDR4X/5/5X 峰值/有效带宽基准 | Arm AMBA AXI and ACE Protocol Specification (`IHI 0022E`)；JEDEC `JESD209-4B` (LPDDR4X) / `JESD209-5B` (LPDDR5/5X) |

#### B. 学术论文、开源架构与基准模型参考

| 领域 / 项目 | 对应核验内容 | 原始论文 / 开源仓库来源 |
| :--- | :--- | :--- |
| **Roofline 屋顶模型** | 算术强度、带宽斜坡与拐点（Ridge Point）数学定义 | S. Williams, A. Waterman, D. Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 52(4), 2009 |
| **Ascend 910B AIC/AIV 拆分实测** | 910B `1×AIC + 2×AIV` 物理拆分与经 L2/GM 交互特性 | [Parallel Scan on Ascend AI Accelerators (arXiv 2505.15112)](https://arxiv.org/html/2505.15112v1) |
| **UC Berkeley Gemmini** | 脉动阵列生成器、解耦 Access/Execute 队列与双 Bank Accumulator | [UC Berkeley Gemmini Official GitHub (`ucb-bar/gemmini`)](https://github.com/ucb-bar/gemmini) |
| **典型端侧基准模型口径** | YOLOv8s（640×640, ~28.6 GFLOPs）、MobileNetV2（~0.60 GFLOPs）、Qwen2.5-3B / Llama-3.2-3B / 7B–10B W4A8 分组量化（AWQ/GPTQ g=128） | Ultralytics YOLOv8 Model Card；Qwen2.5 / Llama-3.2 官方参数表；AWQ (MLSys 2024) / GPTQ (ICLR 2023) |
