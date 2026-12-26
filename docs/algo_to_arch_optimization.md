# 1.1 算法负载与架构优化决策索引

[TOC]

> **文档定位**：本篇为架构域「维度二」算法-架构协同决策规范与演进索引，与维度一 [架构总览：4T→20T 顶层设计](architecture_rationale_4t_20t.md) 及 [微架构详设：控制、存储与计算引擎](microarchitecture_core_detail.md) 双向互指，记录每一项微架构取舍的算法诱因、硬件代价、量化规格与决策状态。

## 1. 定位与决策机制

在端侧 NPU（Neural Processing Unit，神经网络处理器）芯片设计中，最常见的两类系统性失误是：

1. **脱离负载堆砌硬件机制**：未经量化论证便将专用旁路、特化指令或独立缓冲加入 RTL（Register-Transfer Level，寄存器传输级代码），导致面积膨胀、时序收敛恶化、验证状态空间成倍扩大，而真实业务模型利用率极低。
2. **沿用单一负载经验定型参数**：仅按传统 CNN（Convolutional Neural Network，卷积神经网络）经验制定访存与存储规格，在端侧 LLM（Large Language Model，大语言模型）自回归 Decode 阶段会直接撞上片外 DDR 带宽墙或 KV-Cache 碎片瓶颈，实测有效算力利用率远低于预期。

本文档作为芯片总设计的常设算法-架构协同规范，专门沉淀从真实端侧业务场景与 AI 算法特征自顶向下推导出的规格决策、量化微规范与微架构优化项。任何新增硬件通路、指令模式、片上缓冲或跨栈量化契约，均须通过本文件的收益与代价量化评审，并标注明确的决策状态：

- **`Adopt（已采纳）`**：端到端净收益明确且硬件与验证代价可控，正式冻结进入对应迭代的架构、ISA（Instruction Set Architecture，指令集架构）或编译器规范。
- **`Defer（暂缓，待 CA Model 验证）`**：理论上有增益但伴随显著硬件耦合代价，当前代默认不实现；须待 `CA Model`（Cycle-Accurate Model，周期精确性能模型）在真实模型上量化证伪瓶颈占比（如超过 `10%`）后再发起正式变更评审。
- **`Reject（已否决）`**：硬件代价高于系统收益，或可由离线编译器与算子库无损吸收，明确禁止合入 RTL，避免后续重复争议。

---

## 2. 架构优化决策总表

本表汇总截至 `Phase 2A-2` 冻结的全部算法-架构协同优化条目（`OPT-01` 至 `OPT-09`），每一行按“算法场景 → 核心物理瓶颈 → 软硬协同方案 → 硬件代价 → 决策状态”五列收口，为芯片与软件团队提供单一裁决依据。其中“决策状态”严格划分当前代必选实现项与暂缓验证项的边界，防止研发团队擅自引入未签核通路或遗漏关键硬件原语；例如 `OPT-09` 锁定 `Phase 2A-2` 通过既有 `VEC_SFU` 与 `LUT_SRAM` 实现 `INT8 / UINT8` 精确 `SiLU` 查表，避免为视觉激活提前拉入高面积浮点超越函数单元。

**表 2-1：算法-架构协同优化与微架构规格决策总表**

| 编号 | 业务场景 / 算法算子 | 核心瓶颈 | 架构优化 / 微架构机制 | 硬件代价 | 决策状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OPT-01** | **FlashAttention**（`MatMul + Online Softmax` 融合） | **DDR 带宽墙**（避免 $N \times N$ 写回 DDR），而非 L1 带宽 | 对比 `PPU → Vector` 硬连线旁路 vs. `PPU → L1` Ping-Pong 解耦 | 旁路引入 MXU/Vector 跨模块反压耦合与死锁验证风险 | **`Defer`**（Gen-1 默认走 `PPU → L1`） |
| **OPT-02** | **端侧 LLM Decode**（3B/10B 自回归生成） | **DDR 权重读带宽墙**（算术强度极低） | **随路 W4A8 权重解压**（TMA/`IBUF_B` 入口在线反量化为 `INT8`） | 极小（移位/查表/缩放逻辑，面积 `< 1%`） | **`Adopt`**（Gen-1/Gen-2 标配） |
| **OPT-03** | **视觉 CNN（ResNet / YOLO 等）Conv2D** | 需兼容卷积，但不能让 Transformer 时代背负专用卷积阵列面积税 | **TMA 3D/4D Stride AGU 隐式 `Im2Col`** + 自动边界填充，复用 `MXU_GEMM`；`DWConv` 交由 Vector | 极低（文献级约 `0.2%–4%` 面积） | **`Adopt`**（Gen-1/Gen-2 标配） |
| **OPT-04** | **端侧小面积多核扩展（4T → 20T）** | 每核集成通用标量微核（SU）导致控制面面积与功耗浪费 | **全片 1× `Global CSU` + 核内 4 级硬件 `LOOP`**，取消核内通用标量微核 | 面积大幅下降；代价转移给离线编译器静态展开 | **`Adopt`**（家族架构常量） |
| **OPT-05** | **多模态混合负载（CNN + ViT + LLM）** | 不同模型激活/权重/中间结果比例差异极大，固定分区 SRAM 碎片严重 | **L1 统一多 Bank 池**（编译器自由分配 + 硬件 Crossbar 仲裁兜底） | 轻量级多 Bank Crossbar 仲裁逻辑 | **`Adopt`**（Gen-1/Gen-2 标配） |
| **OPT-06** | **大矩阵 GEMM 持续吞吐** | 矩阵算完后写回 L1 期间，MXU 阵列空转等待 | **双缓冲 `INT32` `ACC` + 轻量级 `IBUF_A / IBUF_B` 缓冲** | 增加一倍 `ACC`（容量小、面积可控） | **`Adopt`**（Gen-1/Gen-2 标配） |
| **OPT-07** | **LLM 长上下文 KV-Cache 管理** | 逐 Token 追加 KV-Cache 地址碎散，频繁打断 Host CPU | 专用 **`TMA_KV_APPEND`** 原语，TMA 自动按步长追加写回 | 极小（复用 TMA 地址生成逻辑） | **`Adopt`**（ISA v1.0 纳入） |
| **OPT-08** | **跨 SKU 算力/带宽/容量匹配** | 单一硬编码规格无法同时最优适配 4T、20T 与 FPGA 平台 | **参数化规格体系**（MXU 分形、AXI Burst/Outstanding、L1 Banks、流水级数） | RTL 参数化设计约束 | **`Adopt`**（见 [参数化规格指南](chip_parameterized_spec.md)） |
| **OPT-09** | **`Phase 2A-2` 视觉 `YOLOv8s INT8` 全 NPU 零 CPU 回退** | `SiLU` 非线性激活与 `5×5 MaxPool2d` 若回退 Host CPU 会将计算图切碎 | 复用 `VEC_SFU(INT8/UINT8)` + 256-entry `LUT_SRAM` 精确查表；`MaxPool2d` 用 `TMA_LOAD_IM2COL(out_layout=1)` + `VEC_MAX` | 首次落盘 `4 KB` `$mem_v2` `LUT_SRAM`（`~15–20 kGE`，已含于 `303 KB` 主存储预算，KV260 走分布式 `~600 LUTM` 耗 `0 BRAM36`）+ `256 B` 活跃体只读缓存与 `8-lane` 选通（`~20–35 kGE`，总计 `< 2%` 核面积；默认 `8 elems/cyc`） | **`Adopt`**（`Phase 2A-2` 冻结，见 [§4](#4-phase-2a-2-视觉-cnn-映射int8-lut-量化与-roofline-冻结规格)） |

---

## 3. 重点场景与微架构取舍

### OPT-01：FlashAttention 旁路取舍

> **对应微架构设计**：[微架构详设 §3.3 PPU](microarchitecture_core_detail.md#33-ppu-融合后处理流水线) · [§3.4 Vector ALU 与 SFU](microarchitecture_core_detail.md#34-vector-alu-与-sfu)

- **触发场景**：Transformer Prefill 与长上下文推理中，核心算子是 FlashAttention（$S_{ij} = Q_i K_j^T \rightarrow \text{Online Softmax}(S_{ij}) \rightarrow P_{ij} V_j$）。由于矩阵乘紧跟 Softmax，容易产生“让 MXU 的 PPU 直接流式输出给 Vector 计算 Softmax 以省去一次 L1 读写”的直觉。
- **物理瓶颈与成因分析**：
  1. **Online Softmax 是两遍扫描（Two-Pass）算法，而非单遍流式算子**：第一遍扫描须对 $S_{ij}$ 每行求最大值 $m_{ij} = \max(S_{ij})$ 并合并历史最大值 $m_{\text{new}}$；第二遍扫描必须再次读取同一行原始 $S_{ij}$ 计算 $\exp(S_{ij} - m_{\text{new}})$ 并求行和 $l_{ij}$。若 `PPU` 不落 L1 而直连 `Vector`，Vector 内部必须额外配备大容量行缓存暂存整块 $S_{ij}$，等价于重复建造一块私有 L1；若缓存不足，Vector 多拍归约与 SFU 查表会反压阻塞 `PPU` 与 `ACC`，使 MXU 无法启动下一分块计算。
  2. **FlashAttention 的真实瓶颈在片外 DDR 而非片上 L1**：FlashAttention 的收益来自将 $N \times N$ 中间分数矩阵 $S_{ij}$ 与 $P_{ij}$ 锁定在片上 L1 中，消除回写再读出 DDR 的高昂搬运开销。以典型分块 $S_{ij} = 16 \times 64$（`FP16 / BF16` 共 `2 KB`）为例，在多 Bank 宽位宽 L1 上，`PPU` 写回 L1 仅需十几至几十拍并立即释放 `ACC` 供 MXU 计算下一块，与此同时 Vector 从异组 Bank 独立执行两遍 Softmax，两级流水完全解耦且无反压死锁风险。
  3. **可量化反转条件**：仅当面对严格单遍流式后处理（如 `GEMM + SiLU/GELU` 或 `GEMM + Residual Add`），且实测片上 L1 端口带宽在 `DMA + MXU + Vector` 并发下导致端到端性能损失超过 `10%` 时，直通旁路才具备正向 PPA（Power, Performance, Area，功耗、性能、面积）收益。
- **硬件代价评估**：引入跨模块高频握手总线与反压路径，增加指令路由模式（`FIXPIPE_TO_L1` 对比 `FIXPIPE_TO_VEC`）与事件同步复杂度，并显著扩大跨引擎流水死锁验证状态空间。
- **当前结论（`Defer`）**：Gen-1（4T）默认不建硬连线 `PPU → Vector` 直通旁路，保持 `PPU → L1` 单一解耦通道，依靠双缓冲 `ACC` 与多 Bank L1 Ping-Pong 跑通 FlashAttention；待 `CA Model` 实测确认 L1 端口争用导致整网周期损失超过 `10%` 时，再评估在 Gen-2 引入可配开关 `ENABLE_FIXPIPE_VEC_BYPASS`。

---

### OPT-02：LLM Decode 随路 W4A8

> **对应微架构设计**：[微架构详设 §3.1 MXU 矩阵引擎与 IBUF](microarchitecture_core_detail.md#31-mxu-矩阵引擎与-ibuf)

- **触发场景**：端侧 3B/10B LLM 在 Decode 阶段（`Batch = 1`），每生成一个 Token 均须将整网权重从 DDR 完整读取一遍，算术强度（Arithmetic Intensity）低于 `4 Ops/B`，完全受限于 DDR 带宽而非 MXU 算力。
- **优化设计**：权重在 DDR 与 L1 中以分组 `INT4 / UINT4`（Group-wise 量化）紧凑存储，在 `L1 → IBUF_B` 数据流入口处执行随路在线反量化（On-the-Fly Dequant），还原为 `INT8` 后送入 MXU 脉动阵列。
- **量化收益与代价**：有效 DDR 权重带宽提升 `2×`（Decode Token 生成速率近似翻倍），L1 可驻留权重分块容量翻倍；硬件仅增加轻量级移位与缩放组合逻辑，不改动 MXU MAC 阵列本体。
- **当前结论（`Adopt`）**：锁定为 Gen-1 / Gen-2 标配能力。

---

### OPT-03：TMA 隐式 Im2Col

> **对应微架构设计**：[微架构详设 §2.2 TMA 全双工访存与 L1 Crossbar](microarchitecture_core_detail.md#22-tma-全双工访存与-l1-crossbar)

- **触发场景**：端侧芯片需同时支撑海量视觉 CNN（目标检测、语义分割、ISP 增强）与中长期主力 Transformer 负载，不能为 Conv2D 长期背负在 Transformer 场景下闲置 `15%–25%` 面积的专用卷积阵列。
- **优化设计**：复用 `MXU_GEMM`，仅在 TMA（Tensor Memory Access，张量访存搬运引擎）地址生成器中增加 3D/4D 步长（Stride / Dilation）与自动边界填充，在 DDR 至 L1 搬运过程中随路完成隐式 `Im2Col`（Image-to-Column，在线卷积展开）重排；深度可分离卷积（DWConv，Depthwise Convolution）因权重复用率低，路由至 `Vector SIMD ALU` 的 `VEC_FMA` 执行。
- **量化收益与代价**：业界 22nm 实测数据显示无除法地址重排逻辑面积仅占全核约 `0.2%–4%`，免除了专用卷积阵列的面积税。
- **当前结论（`Adopt`）**：锁定为 Gen-1 / Gen-2 标配，纳入 `ISA v1.0`（`CSR_IM2COL_FMAP / KERNEL / TILE` 与 `TMA_LOAD_IM2COL`）。

---

### OPT-04：Global CSU 与去标量核

> **对应微架构设计**：[微架构详设 §1.1 Global CSU](microarchitecture_core_detail.md#11-global-csu-总控桥梁) · [§1.2 Core Frontend](microarchitecture_core_detail.md#12-core-frontend-轻控制面)

- **触发场景**：从 4T 单核向 20T 四核扩展时，若每个 `NPU Core` 内部集成完整通用标量微核（SU），控制面面积、私有 I-Cache 功耗以及多核自治控制流验证成本会在端侧急剧放大。
- **优化设计**：全片仅保留唯一 `1× Global CSU`（负责 Host MMIO、48-bit 外部基址表、多核派发与 `BARRIER` 汇聚）；每个 `NPU Core` 仅保留极轻量 `Core Frontend`（含 `4 KB InstBuf`、4 级硬件 Loop、8 槽 `@AGU`、`5×8` 快照 FIFO 与 `16×4b` 事件计分板），专注服务规则嵌套张量循环。
- **软件协同代价**：不规则控制流、动态形状计算与复杂地址偏移统一前移至离线 NPU 编译器静态展开或 Host CPU Runtime 协同处理。
- **当前结论（`Adopt`）**：锁定为全家族不可变架构常量。

---

### OPT-05 ~ OPT-08 归档索引

- **OPT-05（L1 统一多 Bank 池）**：取消固定比例拆分的专用 SRAM 分区，改为 `16 Banks / 4 Bank Groups` 统一 L1 池，由编译器静态规划并错开 Bank Group，硬件 `9×16 Multi-Bank Crossbar` 负责同拍冲突仲裁兜底（`Adopt`，见 [微架构 §2.1](microarchitecture_core_detail.md#21-统一多-bank-l1256-kb)）。
- **OPT-06（双缓冲 `ACC` + 非对称 `IBUF_A / IBUF_B`）**：`IBUF_A (4 KB)` 与 `IBUF_B (2 KB)` 承担硬件透明喂数与跨列复用缓冲；`ACC` 采用 `2 × 16 KB` 双 Bank `INT32 / FP32` 累加区实现矩阵计算与 `PPU` 写回重叠（`Adopt`，见 [微架构 §3.1–3.2](microarchitecture_core_detail.md#32-双体-32-kb-acc-累加器) 与 [§5.3](microarchitecture_core_detail.md#53-专题复盘ibuf_a-从-2-kb-扩容至-4-kb-的因果分析与工程留痕)）。
- **OPT-07（`TMA_KV_APPEND` 专用原语）**：针对 LLM Decode 逐 Token 追加 KV-Cache 的碎散写痛点，由 TMA 按步长与动态 `S[seq_pos]` 自动追加写回 DDR，减少 Host CPU 中断介入（`Adopt`，见 [微架构 §2.2](microarchitecture_core_detail.md#22-tma-全双工访存与-l1-crossbar)）。
- **OPT-08（全模块参数化规格体系）**：MXU 物理折叠度 `PHYS_K0`、AXI 位宽与 Outstanding 深度、L1 容量与流水级数全部收敛于单一机器真源 `arch/configs/npu_sku_params.jsonc`（`Adopt`，见 [1.2 芯片参数化规格](chip_parameterized_spec.md)）。
- **OPT-09（`Phase 2A-2` `INT8 / UINT8` 256-entry `LUT_SRAM` 查表与全 NPU 视觉映射）**：利用既有 `VEC_SFU(dtype=INT8/UINT8, sfu_func_id=8..15)` 与 `4 KB LUT_SRAM` 实现 `0-ULP` 精确 `SiLU` 激活，配合 `TMA_LOAD_IM2COL`、`TMA_RESIZE` 与 `VEC_MAX` 打通 `YOLOv8s INT8` Backbone + Neck 100% 在 NPU 零 CPU 回退执行（`Adopt`，完整冻结规格见 [§4](#4-phase-2a-2-视觉-cnn-映射int8-lut-量化与-roofline-冻结规格)）。

---

## 4. `Phase 2A-2` 视觉 CNN 映射、`INT8` LUT 量化与 Roofline 冻结规格

### 4.1 目标、边界与全 NPU 零回退裁决（方案 A）

本节要解决的核心问题，是在不提前引入 `Iter-2B` 浮点超越函数硬件、不新增专用池化或卷积阵列面积税的前提下，为 `Phase 2A-2`（视觉 CNN 通路与自动算子寻优底座）冻结一套上下游零歧义的算法映射、精确量化语义、精度验收门禁与 Roofline 算力拆解规格。本节输入为 [架构总览 §3.1](architecture_rationale_4t_20t.md#31-芯片架构规格总表)、[ISA v1.0 规范](../arch/specs/npu_isa_v1.md) 与 [微架构详设 §5](microarchitecture_core_detail.md#5-微架构跨迭代演进与优化轨迹)；输出直接供给 Wave 2（`1.3 / 2.2 / 4.1`）与 Wave 3（`3.1 / 3.2a-c / 2.1b-c / 4.2`）作为唯一冻结算法真源。

**明确边界与 Non-Goals**：

- **NPU 全链路零回退域**：`YOLOv8s INT8`（`640×640×3` 输入，`28.6 GOps`）的 Backbone、SPPF（Spatial Pyramid Pooling - Fast，快速空间金字塔池化）、PAN-FPN（Path Aggregation Network - Feature Pyramid Network，路径聚合特征金字塔）Neck 及 Detect Head 全部卷积主干均在 NPU 单一极大无环子图内一次执行完毕，中途 Host CPU 回退次数严格为 `0`。
- **Host CPU 后处理边界（Non-Goals）**：Detect Head 最末端的 DFL（Distribution Focal Loss，分布焦点损失）16-bin 期望加权解框、类别置信度阈值筛选与跨类别 NMS（Non-Maximum Suppression，非极大值抑制）具有动态候选框数与不规则排序特征，算力占比低于 `0.5%`，明确交由 Host CPU 在单帧推理结束后承接，不纳入 `Phase 2A-2` NPU 硬件实现范围。
- **精度范围界定**：`Phase 2A-2` 聚焦 `INT8 / UINT8` 整数视觉推理（覆盖 `YOLOv8s`、`ResNet-18` 及 `DWConv` 代表算子）；`FP16 / BF16` 浮点 `VEC_SFU` 分段多项式与 `W4A8` 大模型通路维持原计划在 `Iter-2B` 激活。

**本节结论**：`Phase 2A-2` 正式采纳方案 A，依托既有冻结 ISA 原语实现 `YOLOv8s INT8` 主干全 NPU 零 CPU 回退执行，并将非线性激活、池化、上采样与卷积量化规格在以下各节精确冻结。

---

### 4.2 `YOLOv8s INT8` 端到端全网算子映射与硬件原语对应表

本节要解决的问题，是将 `YOLOv8s` 从输入特征图到 Detect Head 输出的每一类算子精确映射至已冻结的 `ISA v1.0` 硬件原语，消除编译器前端（`3.2a`）、算子库（`3.1`）与硬件 RTL（`2.1b / 2.1c`）对算子拆解、融合边界与数据排布的歧义。

```mermaid
flowchart LR
  IN["Input 640x640x3 (INT8/UINT8)"] --> BB["Backbone: Stem + C2f (Im2Col+MXU+LUT)"]
  BB --> SPPF["SPPF: MaxPool2d 5x5 x3 (VEC_MAX)+Concat"]
  SPPF --> NECK["PAN-FPN: TMA_RESIZE + Concat + C2f"]
  NECK --> HEAD["Detect Head Conv: P3/P4/P5 (NPU End)"]
  HEAD --> HOST["Host CPU: DFL Decode + Filter + NMS"]
```

**图 4-1：`YOLOv8s INT8` 端到端全 NPU 零中途回退执行拓扑与唯一 Host CPU 后处理边界**

在算子级映射中，有三处关键算法-架构细节须在 Wave 1 显式锁定，防止下游实现产生隐性偏差：

1. **残差相加与激活顺序严格对齐 `PPU_STORE` Option A 硬件级序（`ResNet-18` vs. `YOLOv8s Bottleneck`）**：冻结硬件 `PPU_STORE` 采用不可颠倒的 **Option A 级序（`Act` 严格先于 `ResAdd`）**，因此 `PPU_STORE(res_add_en=1, act=RELU)` 仅等价于 **`ReLU(Conv) + x`**（先激活后残差）。对于 `ResNet-18` 的 **`ReLU(Conv2(x) + x)`**（先残差加后激活，反例：当 `q = -10`、`x = +3`、`zp = 0` 时真值为 `0`，而 Option A 输出 `+3`），**严禁单遍融合进 `PPU_STORE(res_add_en=1, act=RELU)`**，必须拆分为 `PPU_STORE(res_add_en=1, act=NONE) → VEC_MAX(src, zp)`（或 `VEC_SFU(LUT_ReLU)`）；同理，`YOLOv8s Bottleneck` 执行 `x + SiLU(Conv2(SiLU(Conv1(x))))`，须先经 `PPU_STORE(res_add_en=0, act=NONE)` 输出、经 `VEC_SFU(LUT)` 完成 `SiLU`，最后执行量化对齐残差相加（同 `(s, z)` 时用 `VEC_ADD(sat_en=1)`，异尺度时先经 `VEC_SFU(LUT)` 对齐或 `VEC_CAST + VEC_FMA + VEC_CAST`）。
2. **`MaxPool2d` 边界填充值严禁沿用 `Conv2D` 的 `act_zp`**：`Conv2D` 越界填充对应实数 `0.0`，须填 `pad_val = act_zp`；而 `MaxPool2d`（如 SPPF 串行 3 级 `5×5, stride=1, pad=2`）越界像素不得参与最大值竞争，必须填充量化域最小值（`INT8` 填 `-128` 即 `0x80`，`UINT8` 填 `0` 即 `0x00`），同时由于最大值运算保单调性，池化前后量化参数 `(s, z)` 严格不变，使 SPPF 的 `4` 路 `Concat(x, y1, y2, y3)` 零重缩放直接拼接。
3. **`MaxPool2d` 的通用保底与特化策略分层**：`TMA_LOAD_IM2COL(out_layout=1, pad_en=1, pad_val=q_min)` 配合 `VEC_MAX` 作为 Tier-1 通用保底策略，无需任何专用池化硬件即可覆盖任意 `(Kh, Kw, Sh, Sw)`；对于 SPPF `5×5` 池化，Tier-2 策略可进一步利用二维最大值可分离性，在片上 L1 内拆为 `1×5` 行向 `VEC_MAX` 接 `5×1` 列向 `VEC_MAX`，将单元素比较次数由 `24` 次降至 `8` 次且结果逐比特等价。

**表 4-1：`YOLOv8s INT8` 全网算子（及通用视觉 `DWConv / ResNet-18`）与冻结 ISA 硬件原语映射表**

| 网络阶段 | 算子 / 结构模块 | 量化与编译期变换 | 冻结硬件原语序列（`ISA v1.0`） | 执行位置与关键契约 |
| :--- | :--- | :--- | :--- | :--- |
| **Backbone / Neck** | **`Conv3×3 + BN + SiLU`**（含 `s=1/2`） | `Conv + BN` 离线代数折算（零运行期 BN 指令）；Per-Channel 对称权重 + 非对称激活 | `TMA_LOAD_IM2COL(out_layout=0, pad_val=act_zp)` → `MXU_GEMM` → `PPU_STORE(act=NONE)` → `VEC_SFU(INT8/UINT8, lut_bank)` | **100% NPU**；`PPU_STORE` 写回 L1 后直喂 `VEC_SFU` 查 256 B LUT |
| **Backbone / Neck / Head** | **`Conv1×1 + BN + SiLU`**（C2f 降维/升维） | `Conv + BN` 离线折算；`1×1, s=1, pad=0` 退化为纯矩阵乘 `[H·W, C_in] × [C_in, C_out]` | `TMA_LOAD_2D` → `MXU_GEMM` → `PPU_STORE(act=NONE)` → `VEC_SFU(INT8/UINT8, lut_bank)` | **100% NPU**；绕过 `Im2Col`，零空间重叠流量膨胀 |
| **Backbone / Neck** | **`C2f Split`（通道切分）** | 保持 `(s, z)` 不变，NHWC 布局按通道偏移切片 | `TMA_COPY_L1(mode_2d=1)` 或 `TMA_LOAD_2D` 跨步偏移直读 | **100% NPU**；无计算开销 |
| **Backbone / Neck** | **`Bottleneck Shortcut Add`**（`SiLU` 后残差） | 优先 `3.2a` 对齐两分支 `(s, z)`，异尺度时由 LUT/线性重缩放对齐 | 异尺度对齐后 `VEC_ADD(sat_en=1)`（或 `VEC_CAST + VEC_FMA + VEC_CAST`） | **100% NPU**；`ResNet-18` 的 `ReLU(Conv2+x)` 因 `PPU` Option A（`Act` 先于 `ResAdd`）须拆为 `PPU_STORE(res_add_en=1, act=NONE) → VEC_MAX(src, zp)`（或 `VEC_SFU(LUT_ReLU)`） |
| **SPPF** | **`MaxPool2d 5×5 × 3`**（`s=1, p=2`） | 输出 `(s, z)` 与输入恒等；边界填充量化域下界 `q_min` | Tier-1：`TMA_LOAD_IM2COL(out_layout=1, pad_val=q_min)` + `VEC_MAX`；Tier-2：L1 可分离 `1×5` + `5×1` `VEC_MAX` | **100% NPU**；零专用 Pooling 硬件 |
| **SPPF / PAN-FPN** | **`Concat`（通道拼接）** | SPPF 4 路同 `(s, z)` 零重缩放；跨尺度异 `(s, z)` 分支先过 `VEC_SFU` 仿射重缩放 LUT | `TMA_COPY_L1(mode_2d=1)`（L1 切片拼接）或跨步 `TMA_STORE_2D` 写入 Arena 连续槽 | **100% NPU**；保证下游 NHWC 通道连续 |
| **PAN-FPN Neck** | **`Upsample Nearest (2×)`**（`20→40 / 40→80`） | 最近邻插值严格保持 `(s, z)` 不变 | `TMA_RESIZE(mode=0, align_corners=0)`（配合 `CSR_RESIZE_SHAPE / CTRL` 接缝坐标） | **100% NPU**；挂在 `TMA_LD` 管道，可与 `TMA_ST` 并发 |
| **Detect Head（主干）** | **P3 / P4 / P5 Box & Cls 卷积分支** | `Conv3×3+BN+SiLU` ×2 + 末端 `Conv1×1(64 / 80)`（无 `SiLU`） | 同上 `Conv3×3/1×1`；末端 `Conv1×1` 经 `PPU_STORE(act=NONE)` 写出至 `EXT_BASE[5]` | **100% NPU**；三尺度原特征图一次性写回用户输出区 |
| **Detect Head（末段）** | **DFL 16-bin 解框 + `Sigmoid` 过滤 + `NMS`** | 反量化 P3/P4/P5 输出后在宿主端执行动态候选框筛选与排序 | Host CPU 标量/SIMD 后处理函数 | **Host CPU 承接**；唯一图末回退边界，单帧仅 1 次 NPU 握手 |
| **通用视觉扩展** | **`DWConv`（如 MobileNetV2 / 视觉扩展头）** | `DWConv + BN` 离线折算；`pad_val = act_zp`；严格遵守 `INT32` 防溢出累加 | `TMA_LOAD_IM2COL(out_layout=1, pad_val=act_zp)` → `VEC_CAST(→INT32)` → `VEC_FMA(INT32, sat_en=1)` → `VEC_CAST / VEC_SFU` | **100% NPU**；对齐 [ISA §5.28](../arch/specs/npu_isa_v1.md#528-vec_fma) `INT32` 累加防溢出契约，零专用 DWConv 硬件面积 |

**本节结论**：`YOLOv8s INT8` 全部主干卷积、`SiLU`、`MaxPool2d`、`Upsample Nearest`、`Concat` 与残差相加均被既有 `ISA v1.0` 原语完整闭合，整网编译为单一 NPU 子图，实现骨干与颈部零中途 CPU 回退。

---

### 4.3 `INT8 / UINT8` 256-entry LUT 精确量化语义与路线权衡

本节要解决的问题，是为 `VEC_SFU(dtype=INT8/UINT8, sfu_func_id=8..15)` 冻结唯一的离线 256 字节查表生成公式、硬件索引与 `0-ULP`（Zero Unit in the Last Place，零最低位误差）等价证明、与 `Iter-2B` 浮点 `LUT_SRAM` 的向前兼容内存排布，以及相对分段线性近似和提前引入浮点 SFU 的量化路线权衡。

#### 4.3.1 离线 256 字节查表生成闭式公式与 `0-ULP` 等价证明

给定任意逐元素单变量连续函数 $f: \mathbb{R} \to \mathbb{R}$（包括 `SiLU`、$\text{Swish}_\beta$、`Mish`、`GELU`、`Sigmoid`、`HardSwish` 以及 `Concat` 前的仿射重缩放 $f(x) = x$），以及经 PTQ（Post-Training Quantization，训练后量化）校准锁定的输入量化参数 $(s_{\text{in}}, z_{\text{in}})$ 与输出量化参数 $(s_{\text{out}}, z_{\text{out}})$（其中 $s_{\text{in}} > 0$、$s_{\text{out}} > 0$ 为 `FP64` 标量，$z_{\text{in}}, z_{\text{out}} \in \mathbb{Z}$），编译器前端（`3.2a`）与独立黄金参考（`4.2`）须按以下唯一四步闭式公式在 `FP64` 精度下离线生成对应 `Bank` $b \in \{0, \dots, 7\}$ 的 256 字节查找表：

1. **原始字节下标到输入量化整数的映射**（遍历全部 $idx \in \{0, 1, \dots, 255\}$）：
   $$q_{\text{in}}(idx) = \begin{cases} idx, & \text{dtype} = \text{UINT8} \text{ 或 } ( \text{dtype} = \text{INT8} \land idx \le 127 ) \\ idx - 256, & \text{dtype} = \text{INT8} \land 128 \le idx \le 255 \end{cases}$$
2. **输入反量化与实数域目标非线性求值（`FP64`）**：
   $$x(idx) = s_{\text{in}} \cdot \big(q_{\text{in}}(idx) - z_{\text{in}}\big), \qquad y(idx) = f\big(x(idx)\big)$$
3. **输出重缩放、`RNE`（Round-to-Nearest-Even，向最近偶数舍入）与饱和裁剪**：
   $$q_{\text{out}}(idx) = \text{clip}\!\left(\operatorname{RNE}\!\left(\frac{y(idx)}{s_{\text{out}}} + z_{\text{out}}\right),\; q_{\min},\; q_{\max}\right)$$
4. **8-bit 原始字节落盘与硬件直查索引**：
   $$\text{LUT}[b][idx] = \text{uint8}\big(q_{\text{out}}(idx) \ \&\ \text{0xFF}\big)$$

上述公式中各符号冻结约束如下：

- $[q_{\min}, q_{\max}]$：当 `dtype = INT8`（`0x0`）时为 $[-128, 127]$；当 `dtype = UINT8`（`0x1`）时为 $[0, 255]$（同一条 `VEC_SFU` 指令输入与输出共享同一 `dtype[3:0]`）。
- $\operatorname{RNE}(\cdot)$：严格采用 IEEE-754 向最近偶数舍入（即先在 `FP64` 下计算 $u = y(idx)/s_{\text{out}} + z_{\text{out}}$，再对 $u$ 执行偶数舍入，防止 $z_{\text{out}}$ 为奇数时因先舍后加产生半值平局漂移）。
- **硬件索引零加法器优化**：运行期硬件直接取输入通道原始 8-bit 字节 `idx = uint8(q_in)`（即二进制补码位模式原样作为 8-bit 无符号地址）查表输出 `LUT[b][idx]`，无需在 RTL 关键路径上做符号扩展或加 `128` 偏置。

**`0-ULP` 精确等价证明**：设 $Q_{\text{ref}}(q_{\text{in}})$ 为理想浮点参考链路（将 `INT8 / UINT8` 反量化至 `FP64` → 求精确 $f(x)$ → 按上述相同 `RNE` 与饱和规则量化回 8-bit）。由于 8-bit 输入定义域的基数有限且严格等于 $|\mathcal{D}_{\text{in}}| = 2^8 = 256$，上述离线表对定义域内全部 256 个离散点执行了无插值、无截断的穷举制表。因此对于任意输入 $q_{\text{in}} \in \mathcal{D}_{\text{in}}$，硬件直查结果恒满足：

$$\Big|\,\text{HW\_LUT}[b]\big[\text{uint8}(q_{\text{in}})\big] - Q_{\text{ref}}(q_{\text{in}})\,\Big| \equiv 0\text{ ULP}$$

**与 `Iter-2B` 4 KB `LUT_SRAM` 100% 向前兼容的内存映射**：依据 [ISA v1.0 §2.2](../arch/specs/npu_isa_v1.md#22-统一-16-bit-片上地址空间)，`LUT_SRAM` 物理容量锁定为 `4 KB`（地址窗 `0xE000–0xE07F`，共 `128` 个 `32 B` Line，均匀分为 `8` 个 `512 B` Bank，Bank $b$ 起始 Line 地址为 `0xE000 + b × 0x0010`）。在 `Phase 2A-2` 执行 `VEC_SFU(dtype=INT8/UINT8, sfu_func_id=8+b)` 时，每个 Bank 仅使用低 `256 B`（`8` 个连续 `32 B` Line，偏移 `+0x0000` 至 `+0x0007`）存放完整的 256-entry 字节表，高 `256 B` 闲置补零；由编译器将离线表存入 `.npub` 的 `ConstBlob`（`EXT_BASE[6]`），运行期经 `TMA_LOAD_2D` 搬入对应 Bank 后配合 `SET_EVENT / WAIT_EVENT` 同步即可。到 `Iter-2B` 激活 `FP16 / BF16` 64 段二次多项式查表（每 Bank `64 × 8 B = 512 B`）时，物理 SRAM 容量、8-Bank 地址跨距、`TMA_LOAD_2D` 加载通道与 `VEC_SFU` 指令编码完全无需改动。

#### 4.3.2 数值算例：`SiLU` 非对称输出量化 256-entry 制表与查表走查

为验证公式闭合性并直观展示 `SiLU` 非对称值域对量化范围的利用效率，取典型 `YOLOv8s` 卷积输出激活 $q_{\text{in}} \in [-128, 127]$（`INT8`，输入参数 $s_{\text{in}} = 0.05$、$z_{\text{in}} = 0$，对应实数域 $x \in [-6.40, +6.35]$）。由于 $\text{SiLU}(x) = x / (1 + e^{-x})$ 在 $x \approx -1.2785$ 处取全局最小值 $-0.278465$，而在 $x = +6.35$ 处达 $+6.338927$，值域高度非对称；若强制对称输出（$z_{\text{out}} = 0$）将浪费约 `48%` 负半轴码字。采用非对称输出参数 $s_{\text{out}} = 0.026$、$z_{\text{out}} = -117$（可表示实数范围 $[-0.286, +6.344]$），抽样 5 个代表点的逐步计算如下：

**表 4-2：`SiLU`（`INT8 → INT8`，$s_{\text{in}}=0.05, z_{\text{in}}=0 \to s_{\text{out}}=0.026, z_{\text{out}}=-117$）离线制表与硬件查表数值算例**

| 步骤与代表点 | 输入量化值 $q_{\text{in}}$ | 硬件原始下标 `idx`（Hex） | 反量化实数 $x$ | 精确 `FP64` $y = \text{SiLU}(x)$ | 舍入前坐标 $u = y / s_{\text{out}} + z_{\text{out}}$ | 输出量化值 $q_{\text{out}}$（表存字节） | 相对 `FP64` 参考误差 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 负端极值** | `-128` | `128` (`0x80`) | `-6.40` | `-0.010616` | `-117.4083` | `-117` (`0x8B`) | **`0 ULP`** |
| **2. 极小值谷底** | `-26` | `230` (`0xE6`) | `-1.30` | `-0.278415` | `-127.7083` | `-128` (`0x80`) | **`0 ULP`** |
| **3. 零点锚定** | `0` | `0` (`0x00`) | `0.00` | `0.000000` | `-117.0000` | `-117` (`0x8B`) | **`0 ULP`** |
| **4. 正半轴过渡** | `+40` | `40` (`0x28`) | `+2.00` | `+1.761594` | `-49.2464` | `-49` (`0xCF`) | **`0 ULP`** |
| **5. 正端极值** | `+127` | `127` (`0x7F`) | `+6.35` | `+6.338927` | `+126.8049` | `+127` (`0x7F`) | **`0 ULP`** |

由表 4-2 可见，该非对称 256-entry 表将 `SiLU` 输出精确铺满 `[-128, +127]` 全动态范围，在一条 `VEC_SFU` 指令内同时完成非线性求值与输出重量化，且全部 256 个输入码字均与 `FP64` 参考保持 `0-ULP` 严格等价。

#### 4.3.3 三种候选路线权衡与可量化反转条件

在确定 `Phase 2A-2` 的 `SiLU` 硬件实现前，架构团队对比了 256-entry 直接查表、整数分段线性近似（PWL，Piecewise Linear）以及提前拉入 `Iter-2B` 4 KB `FP16` 浮点 SFU 三条技术路线：

**表 4-3：`Phase 2A-2` `SiLU` 非线性激活三条硬件路线 PPA 与复用性对比**

| 评估维度 | 路线 1（采纳 · 方案 A）：`INT8/UINT8` 256-entry `LUT_SRAM` 直接查表 | 路线 2：整数分段线性近似（`PWL`） | 路线 3：提前上 `Iter-2B` 4 KB `FP16` 浮点 SFU |
| :--- | :--- | :--- | :--- |
| **数值精度** | **`0-ULP` 绝对精确**（枚举全部 256 状态，且原生融合异尺度输出重量化） | 约 `1–3 ULP` 逼近误差（`SiLU` 在 $x \in [-2, 2]$ 曲率拐点误差偏高，叠加重缩放舍入误差） | `FP16` 精度 `<= 1 ULP`，量化回 `INT8` 约 `0–1 ULP` |
| **硬件面积与逻辑深度** | 首次落盘 `4 KB` `$mem_v2` `LUT_SRAM`（`~15–20 kGE`，已含于 `303 KB` 主存储预算，KV260 走分布式 `~600 LUTM` 耗 `0 BRAM36`）+ `256 B` 活跃体只读缓存与 `8-lane` 选通（`~20–35 kGE`，总计 **`< 2%` 核面积**；免除 `16-lane` `60–80 kGE` 选通开销），1 拍查表零时序压力 | 需 16-Lane 区间比较器 + 乘加插值逻辑（约 **`15–30 kGE`**）及斜率截距表，`ltp` 明显升高 | 提前拉入 `FP16` 转换、8-Lane 霍纳多项式与规格化约 **`150 kGE`**，推高 `Phase 2A-2` 交付风险 |
| **吞吐与片上开销** | 单条 `VEC_SFU` 完成，默认 **`8 elems/cyc`**（`YOLOv8s` 约 `12M` 次 `SiLU` 仅需 `~1.5M` 拍，仍完全藏于 `MXU` `7.0M` 拍内）；单表 `256 B`（`8` 拍 AXI 预载），8 组 Bank 可同时常驻 8 层表 | 单条指令 `16 elems/cyc`，但每切换一层须重算斜率/截距且难兼容任意非单调函数 | 需 3 条指令（`VEC_CAST` 转 `FP16` → `VEC_SFU` → `VEC_QUANT`），流水吞吐多倍折损且中间 L1 占用翻倍 |
| **跨代与多算子复用性** | **100% 向前兼容 `Iter-2B` `4 KB` 浮点 `LUT_SRAM`**；同时免费支持 `Swish / Mish / GELU / Sigmoid` 及 `Concat` 仿射重缩放 | 整数 PWL 系数格式无法直接被 `Iter-2B` `FP16` 霍纳多项式引擎复用，存在一次性沉没逻辑 | 直接复用 `Iter-2B` 硬件，但对纯整数视觉 CNN 付出过高的 `INT8 ↔ FP16` 转换税 |

**可量化反转条件（Flip Conditions）**：

1. **何时必须从 256-entry 直查切换为 `FP16 / BF16` 分段多项式 SFU**：当激活位宽超过 8-bit 时（例如 `INT16` 穷举查表需要 $65{,}536 \times 2\text{ B} = 128\text{ KB/表}$，远超 `4 KB LUT_SRAM` 上限），或进入 `Iter-2B` LLM 阶段处理 `FP16 / BF16` 的 `Softmax / RMSNorm / SwiGLU` 时，必须切换至 `Iter-2B` 的 64 段多项式浮点 SFU。
2. **何时需要考虑将激活前移至 `PPU` 融合或扩大 LUT Bank**：仅当目标模型存在大量极小特征图层（单层像素数 `< 512`）导致单次 `256 B` 换表开销超过单层耗时 `5%`，且 `CA Model` 实测确认 `PPU → L1 → VEC_SFU` 额外 L1 访存导致整网周期损失超过 `10%` 时，才触发 `OPT-01` 评估或扩展 `LUT_SRAM` Bank 数。

**本节结论**：`INT8 / UINT8` 256-entry `LUT_SRAM` 直接查表在精度（`0-ULP`）、面积（总计 `< 2%` 核面积且 KV260 `0 BRAM36`）、吞吐（单指令 `8 elems/cyc`，`YOLOv8s` 约 `1.5M` 拍完全藏于 `MXU` `7.0M` 拍内）与向前兼容性四个维度上严格占优，冻结为 `Phase 2A-2` 所有 8-bit 非线性激活的唯一硬件实现路径。

---

### 4.4 `Phase 2A-2` 视觉量化公式与精度验收门禁

本节要解决的问题，是统一 `3.2a` 量化前端、`3.1` 算子库、`4.1` 黄金模型与 `4.2–4.4` 独立盲测套件在视觉 CNN 量化上的数学定义，消除 `Conv2D + BN` 折算、非对称边界填充与端到端掉点验收中的口径分歧。

#### 4.4.1 `Conv2D + BN` 离线代数折算与 `PPU_STORE` 整数重缩放契约

所有 `Conv2D + BN`（Batch Normalization，批归一化）与 `DWConv + BN` 均由 `3.2a` 在编译期完成离线代数折算，运行期严禁发射任何独立 BN 指令。对第 $c$ 个输出通道，设卷积权重为 $W_c$、卷积偏置为 $b_c$（无偏置时 $b_c = 0$），BN 参数为 $(\gamma_c, \beta_c, \mu_c, \sigma_c^2, \epsilon)$，折算后等效权重与偏置为：

$$\alpha_c = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}}, \qquad W'_c = \alpha_c \cdot W_c, \qquad b'_c = \alpha_c (b_c - \mu_c) + \beta_c$$

随后执行 **Per-Channel 对称 `INT8` 权重量化**与 **Per-Tensor 非对称 `INT8 / UINT8` 激活量化**，并将输入激活零点 $z_a$ 的乘积偏移离线并入通道有效 `INT32` 偏置 $b_{\text{eff}, c}$，保证运行期 `MXU` 阵列仅计算纯整数乘加 $\text{acc}_c = \sum_k q_{a,k} q_{w,c,k}$：

$$s_{w,c} = \frac{\max(|W'_c|)}{127}, \qquad q_{w,c} = \text{clip}\!\left(\operatorname{RNE}\!\left(\frac{W'_c}{s_{w,c}}\right),\; -127,\; 127\right)$$

$$b_{\text{eff}, c} = \operatorname{RNE}\!\left(\frac{b'_c}{s_a \cdot s_{w,c}}\right) - z_a \sum_{k=0}^{K_{\text{eff}}-1} q_{w,c,k}$$

$$q_{\text{out}, c} = \text{clip}\!\left(\operatorname{RNE}\!\left(\frac{(\text{acc}_c + b_{\text{eff}, c}) \cdot M_c}{2^{\text{shift}_c}}\right) + z_{\text{out}},\; q_{\min},\; q_{\max}\right)$$

上述公式中关键参数冻结如下：

- $q_{w,c} \in [-127, 127]$：采用对称截断区间（零点恒为 $z_{w,c} = 0$），避免 `-128` 补码取反非对称性与极端累加溢出。
- $K_{\text{eff}} = K_h \cdot K_w \cdot C_{\text{in}}$：权重求和涵盖通道内全部有效卷积核元素（含 `Im2Col` 展开维度；若 `K` 维非 `8` 对齐，尾块权重补 `0` 不影响求和值）。
- $(M_c, \text{shift}_c)$：由 `3.2a` 离线逼近实数倍率 $(s_a \cdot s_{w,c}) / s_{\text{out}} \approx M_c / 2^{\text{shift}_c}$，满足 `UINT16` 乘子 $M_c \in [1, 65535]$ 与右移位宽 $\text{shift}_c \in [0, 47]$，`PPU_STORE` 在 `INT64` 中间位宽下完成乘移与 `RNE` 舍入（零 32-bit 乘法溢出风险）。

#### 4.4.2 `TMA_LOAD_IM2COL` 非对称 `pad_val = act_zp` 边界防退化契约

在非对称激活量化（$z_a \ne 0$，典型如经 `SiLU` 非对称 LUT 输出的 $z_a = -117$）下，特征图空间边界的物理实数 `0.0` 对应量化码字 $q = z_a$ 而非 `0`。若 `TMA_LOAD_IM2COL` 硬件错误地以常量 `0` 执行空间 Zero-Padding，每个越界像素都会等价注入非零实数误差 $\Delta x = s_a (0 - z_a) = -s_a z_a$，在每个边界卷积窗口引入系统性偏置 $-z_a \sum_{k \in \text{pad}} q_{w,c,k}$。该偏置沿 `YOLOv8s` 深层网络逐级扩散至特征图内部，导致边缘目标检测 `mAP` 出现 `2%–6%` 的不可逆掉点。

因此 `Phase 2A-2` 强制锁定以下两条不可违背的边界填充契约（覆盖硬件 RTL、`PV Model` 与编译器）：

1. **卷积类填充（`Conv2D / DWConv` 的 `TMA_LOAD_IM2COL` 与 `TMA_LOAD_2D` K 尾块）**：`CSR_TMA_LD_SHAPE.pad_val[7:0]` 必须精确装载输入激活零点 `uint8(act_zp & 0xFF)`，确保所有越界像素及尾块补齐在反量化后严格等于实数 `0.0`。
2. **最大池化类填充（`MaxPool2d` 的 `TMA_LOAD_IM2COL(out_layout=1)`）**：`CSR_TMA_LD_SHAPE.pad_val[7:0]` 必须精确装载当前数据类型的数值下界（`INT8` 为 `0x80` 即 `-128`，`UINT8` 为 `0x00` 即 `0`），严禁复用 `act_zp` 以免边界零点虚假压过全负有效窗口。

#### 4.4.3 `Phase 2A-2` 分层量化与精度验收门禁表

**表 4-4：`Phase 2A-2` 视觉单算子与端到端网络精度验收门禁矩阵**

| 验证层级 | 覆盖对象与基准数据集 | 数值/精度比对口径 | 硬性验收红线（Gate） | 主责验证席位 |
| :--- | :--- | :--- | :--- | :---: |
| **L1 单算子逐比特一致** | `Conv2D`、`DWConv`、`MaxPool2d`、`Upsample Nearest`、`Concat`、`VEC_SFU(INT8/UINT8 LUT)` | `RTL` vs. `PV Model` vs. 独立 `FP64 / Fraction` 数学真值 | 全部单算子 **`0-ULP`（Bit-Exact 逐比特一致）**；`GEN1_4T` 与 `KV260_ITER1_K2` 同一 `.npub` 零重编 **`0-ULP`** | `4.1` / `4.2` |
| **L2 边界退化定向拦截** | `Conv2D (z_a ≠ 0)` 空间四边与非对齐尾块；`MaxPool2d` 全负特征窗口 | 对比 `pad_val = act_zp` / `q_min` 与 `FP64` 精确边界参考 | 四边边界像素 **`0-ULP`**，无 `-act_zp × sum(W_pad)` 边缘漂移 | `4.1` / `4.2` / `4.3` |
| **L3 端到端特征图相似度** | `ResNet-18 INT8` 末层 logits；`YOLOv8s INT8` P3 / P4 / P5 三个 Detect Head 原始输出 | NPU `INT8` 反量化输出 vs. `FP32` 参考输出余弦相似度（Cosine Similarity） | `ResNet-18` **`>= 0.995`**；`YOLOv8s` P3/P4/P5 三路均 **`>= 0.990`**（单层诊断预警线 `< 0.985`） | `3.2a` / `4.3` / `4.4` |
| **L4 任务级端到端指标** | `ResNet-18 INT8`（ImageNet-1K 评估集）；`YOLOv8s INT8`（COCO val2017 `640×640`） | 相对原版 `FP32` 基线模型的精度掉点（`Top-1` / `mAP@0.5:0.95`） | **`ResNet-18` Top-1 掉点 `< 0.5%`**；**`YOLOv8s` `mAP` 掉点 `< 1.0%`**；NPU 输出与 `PV Model` **`0-ULP`** | `4.4`（`1.1` 会签） |

**本节结论**：通过离线 `Conv+BN` 折算、Per-Channel 对称权重 + 非对称激活 `b_eff` 吸收、严格区分 `Conv`（`act_zp`）与 `MaxPool`（`q_min`）的硬件填充值，以及四层递进精度门禁，确保视觉模型在硬件 `0-ULP` 闭环的同时稳定守住 `ResNet-18 < 0.5%` 与 `YOLOv8s < 1.0%` 的端到端掉点红线。

---

### 4.5 `Phase 2A-2` 视觉 Roofline 算例拆解与 `MFU >= 55%` 达成路径

本节要解决的问题，是在 `GEN1_4T` 硬件规格下，通过 `YOLOv8s` 典型 Bottleneck `3×3 Conv2D` 与 `1×1 Conv2D` 的精确算术强度（OI，Operational Intensity）、`TMA_LOAD_IM2COL` 流量核算与微架构周期拆解，证明为何单纯依赖硬件流水化仍会跌破 `55%` MFU（Model FLOPs/Ops Utilization，模型有效算力利用率），而叠加跨 Bank Group 调度 `OPT-I2-L1-XBG` 与 `TacticPool` 分块寻优后即可稳定突破 `MFU >= 55%` 门禁。

#### 4.5.1 `GEN1_4T` Roofline 基准口径

锚定 [架构总览 §4.1](architecture_rationale_4t_20t.md#41-roofline-屋顶性能模型) 与 `arch/configs/npu_sku_params.jsonc`：

- **峰值算力 $P_{\text{peak}}$**：单核 `2,048` INT8 MAC × `2 Ops/MAC` × `1.0 GHz` = **`4.096 TOPS`**（每拍 `4,096 Ops`）。
- **片外有效带宽 $B_{\text{eff}}$**：64-bit LPDDR5 有效带宽 **`32 GB/s`**（每拍 `32 B`）。
- **硬件峰值拐点 $I_{\text{ridge, peak}}$**：$4{,}096 \div 32 = \mathbf{128.0\text{ Ops/B}}$；对应 `MFU = 55%` 目标算力（`2.253 TOPS`）的有效最低算术强度门槛为 $2{,}253 \div 32 \approx \mathbf{70.4\text{ Ops/B}}$。
- **核内关键物理地板**：单 Bank `ACC` 容量 `16 KB`（上限 `4,096` 个 `INT32` 元素，即 $M_t \times N_t \le 4{,}096$）；`IBUF_A = 4 KB`（驻留 4 个 `64 B` K-切片，覆盖 $K_t \le 256$ 零跨列驱逐）；`acc_en = 0` 微块切换地板 `16 cyc`，`acc_en = 1` 读改写地板 `35 cyc`；`VEC_SFU(INT8)` 默认吞吐 `8 elems/cyc`。

#### 4.5.2 算例 A：`YOLOv8s` P3 Bottleneck `3×3 Conv2D`（`80×80×128 → 80×80×128`, `s=1, p=1`）

**Step 1 · 算力与理论下界核算**：输入/输出特征图各为 $80 \times 80 \times 128 = 819{,}200\text{ B}$（`800 KB`），等效 GEMM 维度为 $M = 6{,}400$、$K_{\text{eff}} = 3 \times 3 \times 128 = 1{,}152$、$N = 128$，权重体积为 $1{,}152 \times 128 = 147{,}456\text{ B}$（`144 KB`），逐通道参数（Bias + Scale + ZP）计 `1,024 B`。总计算量与理想 MXU 计算拍数为：

$$\text{Ops}_{3\times 3} = 2 \times 6{,}400 \times 1{,}152 \times 128 = 1{,}887{,}436{,}800 \approx \mathbf{1.887\text{ GOps}}, \qquad T_{\text{comp, ideal}} = \frac{1{,}887{,}436{,}800}{4{,}096} = \mathbf{460{,}800\text{ cyc}}$$

**Step 2 · `TMA_LOAD_IM2COL` 真实 DDR 流量与四种调度策略对比**：硬件 `TMA_LOAD_IM2COL` 按滑窗从 DDR 随路展开输入块，对全部 `6,400` 像素执行 1 遍完整展开的读流量为 $M \times K_{\text{eff}} = 6{,}400 \times 1{,}152 = \mathbf{7{,}372{,}800\text{ B}}$（`7.03 MB`，相对 `800 KB` 原始特征图产生 `9×` 空间滑窗重叠流量）。若调度策略未能沿 `M` 维把权重常驻 L1 或受单 BG `64 KB` 上限迫使 `N` 维多遍重复展开，DDR 流量会迅速击穿 `128 Ops/B` 拐点：

**表 4-5：`YOLOv8s` `3×3 Conv2D (80×80×128 → 80×80×128)` 不同分块与片上驻留策略 Roofline 量化对比**

| 调度策略 | 分块配置 `(M_t, N_t, K_t)` 与 L1 权重驻留 | 片外总 DDR 流量（`Im2Col` + 权重 + 输出 + 参数） | 实效 `OI`（`Ops/B`） | `T_mem`（`cyc`） | 瓶颈属性与估算实效 `MFU` |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **策略 1：朴素小块无权重常驻** | `(16, 64, 128)`，`N` 分 2 遍，权重随 `400` 个 `M` 块重读 | `74.55 MB`（`14.75 + 58.98 + 0.82`） | `25.3` | `2,329,632` | 严重带宽受限；Roofline 上限仅 **`19.8%`** |
| **策略 2：单 BG `64 KB` 上限权重常驻** | `(64, 32, 256)`，`36 KB` 权重驻单 BG，`N` 分 **4 遍**展开 | `30.46 MB`（`29.49 + 0.15 + 0.82`） | `62.0` | `951,840` | 仍处带宽受限（`< 70.4`）；叠 `8.32%` 单 BG 冲突后约 **`44.7%`（不达标）** |
| **策略 3：`OPT-I2-L1-XBG` 双遍权重常驻** | `(64, 64, 256)`，`72 KB` 分块驻 `BG1+BG2`，`N` 分 **2 遍** | `15.71 MB`（`14.75 + 0.15 + 0.82`） | `120.1` | `491,040` | 紧贴拐点，Roofline 上限 `93.8%`；计微架构与冲突开销约 **`65%–70%`** |
| **策略 4（`TacticPool` Tier-2 最优）**：**跨 BG 单遍权重常驻** | **`(32, 128, 256+128)`**，`144 KB` 权重拆 5 切片（每片 `<= 32 KB`）跨 `BG1/BG2/BG3` 常驻，`N` 仅 **1 遍** | **`8.34 MB`**（`7.37 + 0.15 + 0.82`） | **`226.3`** | **`260,640`** | **深度算力受限（`T_mem` 100% 隐藏）**；计全部微架构开销后实效 **`~73.9%`（`3.03 TOPS`）** |

**Step 3 · 策略 4 微架构级真实周期拆解（零美化扣减）**：在策略 4 中，`M_t = 32, N_t = 128` 恰好填满单 Bank `ACC`（`32 × 128 × 4 B = 16 KB`，共 `200` 个 `M` 块），同时 `K_eff = 1,152` 拆为 4 段 `K_t = 256` 加 1 段尾块 `K_t = 128`，每一段均满足 $K_t \le 256$，在 `4 KB IBUF_A` 中实现零跨列驱逐，且单片权重最大仅 `256 × 128 = 32 KB <= 64 KB`（不突破单 BG 连续分配上限），L1 四组空间严丝合缝：`BG0` 放 `A` 双缓冲（`2 × 32 × 256 = 16 KB`），`BG1 (64 KB) + BG2 (64 KB) + BG3 (16 KB)` 常驻全部 `144 KB` 权重切片，`BG3` 剩余 `48 KB` 放输出双缓冲（`8 KB`）、`SiLU` 暂存（`8 KB`）与 PPU 参数（`1 KB`）。逐项计入真实硬件拍数：

1. **MXU 乘加与冷填/`ACC` 读改写地板**：每个 `M` 块含 `2 × 8 = 16` 个 `16×16` 微块。首段 `K=256`（`acc_en=0`，`32 cyc/微块`）耗 `512 + 64 = 576 cyc`（含首列 `IBUF_A` 4-切片冷填增量）；中间 3 段 `K=256`（`acc_en=1`，受 `35 cyc` 读改写地板约束）各耗 `16 × 35 + 58 = 618 cyc`；尾段 `K=128`（`acc_en=1`）耗 `16 × 35 = 560 cyc`。单 `M` 块 `MXU` 计 `2,990 cyc`，`200` 块合计 **`598,000 cyc`**。
2. **`PPU_STORE`、`VEC_SFU(SiLU)` 与 `TMA` 重叠**：单 `M` 块 `PPU_STORE` 排空 `16 KB ACC` 耗 `256 cyc`（由双体 `ACC` 100% 隐藏）；`VEC_SFU(SiLU)` 按 `8 elems/cyc` 处理 `4,096` 元素耗 `512 cyc`（在 `Pipe 4` 与下一 `M` 块的 `2,990 cyc` `MXU` 计算并发完全隐藏，仅末块暴露 `512 cyc`）；`T_mem = 260,640 cyc` 全程隐藏于 `MXU` 计算之内。
3. **L1 冲突与启动收尾扣减**：在 `OPT-I2-L1-XBG` 跨 BG 错峰调度下，L1 冲突由旧单 BG 的 `8.32%` 压至 `< 5%`（按 `3.5%` 计约 `+20,930 cyc`），叠加 Prologue / Epilogue 与 `256 B` LUT 一次性预载（约 `5,000 cyc`），总估算周期约为 **`623,930 cyc`**，对应单层实效 MFU 为 $460{,}800 \div 623{,}930 \approx \mathbf{73.9\%}$（`3.03 TOPS`）。

#### 4.5.3 算例 B：`YOLOv8s` 典型 `1×1 Conv2D`（`80×80×256 → 128` 与 `80×80×128 → 128`）

`1×1 Conv2D` 无需 `TMA_LOAD_IM2COL`，直接经 `TMA_LOAD_2D` 走纯 GEMM 通路，免除了 `9×` 空间重叠读放大，其瓶颈关键在于权重常驻与 K 维单遍无 `acc_en = 1` 读改写：

- **C2f 输出投影 `80×80×256 → 80×80×128`（`419.4 MOps`）**：$M = 6{,}400, K = 256, N = 128$，权重仅 `32 KB`（稳驻单 BG），且 $K = 256$ 恰好单遍 `acc_en = 0` 归约完毕（零 `35 cyc` ACC 读改写地板、零 `IBUF_A` 驱逐）。总 DDR 流量 `2.49 MB`（`OI = 168.4 Ops/B > 128`），$T_{\text{comp, ideal}} = 102{,}400\text{ cyc}$，$T_{\text{mem}} = 77{,}856\text{ cyc}$ 完全隐藏；计入 `IBUF_A` 冷填（`T_mxu = 115,200 cyc`）、`3.5%` 跨 BG 冲突与收尾后总周期约 `121,232 cyc`，单层实效 MFU 达 **`84.5%`**。
- **Bottleneck / 降维 `80×80×128 → 80×80×128`（`209.7 MOps`）**：$M = 6{,}400, K = 128, N = 128$，权重仅 `16 KB`（稳驻 `BG1`）。无跨层 L1 级联时 DDR 流量 `1.66 MB`（`OI = 126.7 Ops/B`，紧贴 `128` 拐点），$T_{\text{mem}} = 51{,}744\text{ cyc}$ 与 $T_{\text{comp, ideal}} = 51{,}200\text{ cyc}$ 几乎平衡，实效 MFU 约 **`83.1%`**；若 `3.2b` 启用跨层 L1 级联省去写回 DDR，则 `OI` 跃升至 **`250.7 Ops/B`**。反之，若未启用权重常驻而随 `200` 个 `M` 块重读 `16 KB` 权重，则 DDR 流量膨胀至 `4.92 MB`，MFU 骤降至 **`33.3%`**。

#### 4.5.4 整网 `YOLOv8s` 达成 `MFU >= 55%` 的汇总闭环

综合全网算子占比，占 `YOLOv8s`（`28.6 GOps`）算力 `92%` 以上的 P3/P4 `3×3` 与 `1×1` Conv2D 热点层在 **`OPT-I2-L1-XBG`（压低冲突至 `< 5%` 并解锁多 BG 权重常驻）+ `TacticPool` Tier-2（单遍 `N_t = 128` + `K_t <= 256` 贴合 `4 KB IBUF_A`）** 协同下，单层实效 MFU 处于 **`70%–85%`** 区间。如实扣减三项整网折损因素——① 首层 Stem（`C_in = 3` 补齐开销与大分辨率输入）、② 深层 P5（`20×20×512` 权重达 `2.25 MB` 无法全常驻 L1，须分块流式加载）、③ `VEC_SFU(SiLU)` / `SPPF MaxPool2d` / `TMA_RESIZE` / `Concat` 约 `8%–12%` 未完全隐藏的非矩阵尾延迟——整网 `YOLOv8s INT8` 有效算力稳定落在 **`2.38–2.79 TOPS`（整网 `MFU ≈ 58%–68%`、纯 NPU 吞吐 `~83–97 fps`）**，与 [架构总览表 4-1](architecture_rationale_4t_20t.md#41-roofline-屋顶性能模型) 相互印证并留出充足余量达成 `Phase 2A-2` 的 `MFU >= 55%` 验收门禁。

**本节结论**：`TMA_LOAD_IM2COL` 的 `9×` 空间滑窗重叠流量是视觉 CNN 跌破 `55%` MFU 的第一大隐性陷阱；必须以 `OPT-I2-L1-XBG` 跨 BG 驻留将权重常驻并压低 `N` 维展开遍数，再配合 `TacticPool` 贴合 `4 KB IBUF_A` 与 `16 KB ACC` 边界选块，方可稳定兑现整网 `MFU >= 55%`。

---

### 4.6 本章冻结结论与下游消费契约

本节将 `Phase 2A-2` Wave 1 算法-架构规格收口为五条冻结契约，供 Wave 2 与 Wave 3 各席位直接承接：

1. **全 NPU 零回退子图边界（供 `1.3 / 3.2a`）**：`YOLOv8s INT8` Backbone + SPPF + PAN-FPN Neck + Detect Head 卷积主干 100% 聚合为单一 NPU 子图，仅末端 DFL 解框、置信度筛选与 NMS 归属 Host CPU。
2. **256-entry `LUT_SRAM` 精确语义（供 `2.2 / 2.1c / 3.1 / 3.2a / 4.1 / 4.2`）**：`VEC_SFU(dtype=INT8/UINT8, sfu_func_id=8..15)` 使用原始字节下标 `idx = uint8(q_in)` 直查各 Bank 低 `256 B`，离线制表遵循 §4.3.1 `FP64 + RNE` 闭式公式，与浮点参考达 **`0-ULP`** 等价，且 100% 向前兼容 `Iter-2B` 4 KB 浮点 `LUT_SRAM`。
3. **非对称边界填充硬隔离（供 `2.1b / 3.1 / 3.2a / 4.1 / 4.2`）**：`Conv2D / DWConv` 的 `CSR_TMA_LD_SHAPE.pad_val[7:0]` 必须填 `uint8(act_zp & 0xFF)`；`MaxPool2d` 必须填数据类型最小值（`INT8: 0x80` / `UINT8: 0x00`），严禁混用。
4. **量化折算与精度门禁（供 `3.2a / 4.2 / 4.3 / 4.4`）**：`Conv2D + BN` 离线折算零运行期指令，Per-Channel 对称权重 `[-127, 127]` + 非对称激活零点并入 `b_eff`；冻结验收红线为单算子 `0-ULP`、`ResNet-18` Top-1 掉点 `< 0.5%`（余弦 `>= 0.995`）、`YOLOv8s` `mAP` 掉点 `< 1.0%`（P3/P4/P5 余弦 `>= 0.990`）。
5. **视觉 Roofline 寻优与 `MFU >= 55%` 路径（供 `1.3 / 1.4 / 3.1 / 3.2b`）**：编译器 `OPT-I2-L1-XBG` 与 `TacticPool` 须优先保障 `3×3 / 1×1 Conv2D` 权重跨 BG 常驻与 `K_t <= 256` 零 `IBUF_A` 驱逐，压低 `Im2Col` 重读遍数与 L1 冲突（`< 5%`），并通过 `CA Model` 实测闭环验证整网 `MFU >= 55%`。

---

## 5. 后续新增条目规范与模板

本节规定后续架构双轨演进（如 GQA/MQA 分组查询注意力、INT4 KV-Cache、MoE 专家路由、Speculative Decoding、ViT Window Attention 或结构化 2:4 稀疏等）向本文件追加 `OPT-XX` 提案的准入流程。凡由算法前沿追踪或 `CA Model` 实测识别出的候选优化，须先由 `1.1` 完成算术强度与掉点敏感度定量拆解，再交由 `1.2 / 1.3 / 1.4` 联席核算五维 PPA 净收益与反转条件；未经联席签核与门禁实测验证的构想仅记录为 `Defer` 或归入 `docs/arch_evolution/` 前瞻分析，严禁直接穿透改动当前代冻结契约。

新增条目时请按以下固定结构直接在本文件第 3 节追加 `OPT-XX` 小节，并同步更新第 2 节表 2-1 决策总表：

```markdown
### OPT-XX：[算法/场景名称] → [候选优化]
- **触发场景**：[具体模型、算子或端侧业务痛点]
- **物理瓶颈与成因分析**：[瓶颈定位：算力 / DDR 带宽 / L1 带宽 / 控制延迟；纯软件能否解决]
- **硬件代价评估**：[面积、时序、控制/ISA 复杂度、验证状态空间]
- **量化收益或反转条件**：[理论加速比，或需要 CA Model 证伪的量化阈值]
- **当前结论（`Adopt` / `Defer` / `Reject`）**：[明确落地版本与配置开关]
```
