# 1.1 算法负载与架构优化（OPT 台账）

[TOC]

> **文档定位**：本篇为架构域「维度二」算法-架构协同决策活账本，与维度一 [架构总览：4T→20T 顶层设计](architecture_rationale_4t_20t.md) 及 [微架构详设：控制、存储与计算引擎](microarchitecture_core_detail.md) 双向互指，记录每一项微架构取舍的算法诱因、硬件代价与决策状态。

## 1. 定位与决策机制

在 NPU 芯片设计中，最容易踩的两个坑是：
1. **拍脑袋加硬件 Trick**：听说某种旁路、特殊指令或专用缓冲“看起来很酷”就加进 RTL，结果面积涨了、时序炸了、验证状态空间翻倍，真实业务模型却几乎用不上（架构臃肿）。
2. **只看通用基准忽略核心负载**：用传统 CNN 的经验去定参数，结果跑端侧 LLM Decode 时撞上 DDR 带宽墙或 KV-Cache 碎片瓶颈，实测算力利用率惨不忍睹。

本文档作为**芯片总设计的常设演进章节**，专门记录每一个从**真实业务场景与 AI 算法特征**自顶向下分解出来的**规格决策与微架构小 Trick**。任何新硬件通路、新指令、新缓冲或参数调整，都必须经过本表的收益/代价量化评审，并明确标注决策状态：

- **`Adopt（已采纳）`**：收益显著且硬件代价可控，正式进入 Gen-1 / Gen-2 架构与 ISA v1.0。
- **`Defer（暂缓，待 CA Model 验证）`**：理论上有潜力但存在明显硬件耦合代价，**Gen-1 默认不实现**；等 CA Model（周期精确性能模拟器）跑出真实模型瓶颈数据（如瓶颈占比 >10%）后再决定是否引入。
- **`Reject（已否决）`**：硬件代价高于收益，或可由软件编译器/调度无损解决，明确不入 RTL，避免后续反复讨论。

---

## 2. 架构优化决策总表

**表 2-1：算法-架构协同优化与微架构规格决策总表**

| 编号 | 业务场景 / 算法算子 | 核心瓶颈 | 架构优化 / 微架构 Trick | 硬件代价 | 决策状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OPT-01** | **FlashAttention**（`MatMul + Online Softmax` 融合） | **DDR 带宽墙**（避免 $N\times N$ 写回 DDR），而非 L1 带宽 | 对比 `PPU → Vector` 硬连线旁路 vs. `PPU → L1` Ping-Pong 解耦 | 旁路引入 MXU/Vector 跨模块反压耦合与死锁验证风险 | **`Defer`**（Gen-1 默认走 `PPU → L1`） |
| **OPT-02** | **端侧 LLM Decode**（3B/10B 自回归生成） | **DDR 权重读带宽墙**（Arithmetic Intensity 极低） | **随路 W4A8 权重解压**（TMA/IBUF_B 入口在线反量化为 INT8） | 极小（移位/查表/缩放逻辑，面积 <1%） | **`Adopt`**（Gen-1/Gen-2 标配） |
| **OPT-03** | **视觉 CNN（ResNet / YOLO 等）Conv2D** | 需兼容卷积，但不能让 Transformer 时代背负专用卷积阵列面积税 | **TMA 3D/4D Stride AGU 隐式 `im2col`** + 自动 Zero-Pad，复用 `MAT_GEMM`；DWConv 交由 Vector | 极低（文献级约 0.2%–4% 面积） | **`Adopt`**（Gen-1/Gen-2 标配） |
| **OPT-04** | **端侧小面积多核扩展（4T → 20T）** | 每核塞一个通用标量微核（SU）导致控制面面积与功耗浪费 | **全片 1× `Global CSU` + 核内 4 级硬件 `LOOP`**，放弃核内通用标量微核 | 面积大幅下降；代价转移给 Compiler 静态展开 | **`Adopt`**（家族架构常量） |
| **OPT-05** | **多模态混合负载（CNN + ViT + LLM）** | 不同模型激活/权重/中间结果比例差异极大，固定分区 SRAM 碎片严重 | **L1 统一多 Bank 池**（Compiler 自由分配 + 硬件 Crossbar 仲裁兜底） | 轻量级多 Bank Crossbar 仲裁逻辑 | **`Adopt`**（Gen-1/Gen-2 标配） |
| **OPT-06** | **大矩阵 GEMM 持续吞吐** | 矩阵算完后写回 L1 期间，MXU 阵列空转等待 | **双缓冲 INT32 `ACC` + 轻量级 `IBUF_A/IBUF_B` Skew FIFO** | 增加一倍 ACC（容量小、面积极可控） | **`Adopt`**（Gen-1/Gen-2 标配） |
| **OPT-07** | **LLM 长上下文 KV-Cache 管理** | 逐 Token 追加 KV-Cache 地址碎散，频繁打断 Host CPU | 专用 **`TMA_KV_APPEND`** 原语，TMA 自动按步长追加写回 | 极小（复用 TMA 地址生成逻辑） | **`Adopt`**（ISA v1.0 纳入） |
| **OPT-08** | **跨 SKU 算力/带宽/容量匹配** | 单一硬编码规格无法同时最优适配 4T 与 20T 芯片 | **参数化规格体系**（MXU 分形、AXI Burst/Outstanding、L1 Banks、流水级数） | RTL 参数化设计约束 | **`Adopt`**（见 [参数化规格指南](chip_parameterized_spec.md)） |

---

## 3. 重点场景与微架构取舍

### OPT-01：FlashAttention 旁路取舍

> **对应微架构设计**：[微架构详设 §3.3 PPU](microarchitecture_core_detail.md#33-ppu-融合后处理流水线) · [§3.4 Vector ALU 与 SFU](microarchitecture_core_detail.md#34-vector-alu-与-sfu)

- **触发场景**：Transformer Prefill 与长上下文推理中，核心算子是 FlashAttention（$S_{ij} = Q_i K_j^T \rightarrow \text{Online Softmax}(S_{ij}) \rightarrow P_{ij} V_j$）。直觉上 MatMul 紧跟 Softmax，容易让人联想到“让 MXU 的 PPU 直接吐数据给 Vector 算 Softmax，省一次 L1 读写”。
- **物理瓶颈与成因分析**：
  1. **Online Softmax 是两遍扫描（Two-Pass）算法，不是单遍流式算子**：
     - **Pass 1**：对 $S_{ij}$ 的每一行求最大值 $m_{ij} = \max(S_{ij})$，并与历史最大值合并得到 $m_{\text{new}}$；
     - **Pass 2**：必须**再次读取同一行原始的 $S_{ij}$**，计算 $\exp(S_{ij} - m_{\text{new}})$ 并求行和 $l_{ij}$。
     - 如果 `PPU` 直接流式吐给 `Vector` 而不落 L1，Vector 内部必须自带足够大的行缓存来暂存整块 $S_{ij}$ 供 Pass 2 重读——这等于在 Vector 里再建一块重复的私有 L1/UB；若缓存不够，Vector 的多拍归约与 SFU 查表会直接**反压卡死 PPU 和 ACC**，导致 MXU 无法启动下一个分块计算！
  2. **FlashAttention 的真实瓶颈是片外 DDR，不是片上 L1**：
     - FlashAttention 之所以快，是因为它把 $N \times N$ 的中间分数矩阵 $S_{ij}$ 和 $P_{ij}$ **锁死在片上 SRAM（L1）里**，彻底消除了写回再读出 DDR 的巨大搬运开销。
     - 以典型分块 $S_{ij} = 16 \times 64$（FP16/BF16 = 2 KB）为例，在多 Bank 宽位宽 L1 上，PPU 写回 L1 仅需十几到几十拍，写完立刻释放 `ACC` 让 MXU 跑下一块矩阵乘；与此同时 Vector 从 L1 的另一组 Bank 独立做 Pass 1（`RED_MAX`）和 Pass 2（`SUB + EXP + RED_SUM`），两级流水完全解耦，零反压死锁风险。
  3. **什么时候 `PPU → Vector` 直通旁路才真正划算？**
     - 仅在 **严格单遍流式（1-Pass）后处理**（例如 `GEMM + SiLU/GELU`、`GEMM + Residual Add`），**且**片上 L1 端口带宽被 `DMA + MXU + Vector` 同时打满成为实测瓶颈时，旁路才能省下可观的周期数和 SRAM 动态功耗。
- **硬件代价评估**：
  - 增加跨模块高频握手总线与反压路径（Vector SFU 停顿会向上传导阻塞 MXU/ACC）；
  - 增加指令路由模式（`FIXPIPE_TO_L1` vs. `FIXPIPE_TO_VEC`）与 Event 同步复杂度；
  - 显著扩大跨引擎 pipeline 死锁的验证状态空间。
- **当前结论（`Defer`）**：
  - **Gen-1（4T）默认不建硬连线 `PPU → Vector` 直通旁路**，坚持 `PPU → L1` 单一干净解耦通道，靠 **双缓冲 ACC + L1 多 Bank Ping-Pong** 高效跑通 FlashAttention。
  - 在架构图中保留其为“可选虚线评估项”；待 **CA Model** 搭建完成后，用真实 Vision + 3B/10B LLM 模型做周期级仿真，**只有当实测 L1 端口冲突导致的整体端到端性能损失 >10% 时**，才考虑在 Gen-2 中将其作为可配置选项（`ENABLE_FIXPIPE_VEC_BYPASS`）引入。

---

### OPT-02：LLM Decode 随路 W4A8

> **对应微架构设计**：[微架构详设 §3.1 MXU 矩阵引擎与 IBUF](microarchitecture_core_detail.md#31-mxu-矩阵引擎与-ibuf)

- **触发场景**：端侧 3B/10B LLM 在 Decode 阶段（Batch=1），每生成一个 Token 都要把整个模型权重从 DDR 完整读一遍，算术强度（Arithmetic Intensity）极低，**100% 受限于 DDR 带宽而非 MXU 算力**。
- **优化设计**：权重在 DDR 和 L1 中以 **INT4（Group-wise 量化）** 紧凑存储，在 `L1 → IBUF_B` 或 `TMA → L1` 的数据流入口处做**随路在线反量化（On-the-Fly Dequant）**还原为 INT8 送入 MXU 脉动阵列。
- **量化收益与代价**：有效 DDR 权重带宽直接翻倍（Token 生成速度近似翻倍），L1 可容纳的权重分块翻倍；硬件仅增加极轻量级的移位/缩放组合逻辑，不改变 MXU MAC 阵列本体。
- **当前结论（`Adopt`）**：Gen-1 / Gen-2 强制标配。

---

### OPT-03：TMA 隐式 Im2Col

> **对应微架构设计**：[微架构详设 §2.2 TMA 全双工访存与 L1 Crossbar](microarchitecture_core_detail.md#22-tma-全双工访存与-l1-crossbar)

- **触发场景**：端侧仍需支撑海量视觉 CNN（检测、分割、ISP 增强），但中长期主力算力向 Transformer 迁移，绝不能为了 Conv2D 保留一套在 Transformer 场景下闲置的专用卷积阵列。
- **优化设计**：复用 `MAT_GEMM`，仅在 TMA 的地址生成器（AGU）中增加 **3D/4D 步长（Stride/Dilation）与边界自动补零（Auto Zero-Pad）**，在数据从 DDR 搬入 L1 时实时完成隐式 `im2col` 重排；深度可分离卷积（DWConv）因复用率低、不适合大矩阵阵列，直接路由至 `Vector SIMD ALU` 执行。
- **量化收益与代价**：业界 22nm 实测数据显示该地址重排逻辑面积仅占全核约 **0.2%–4%**，彻底免除了“卷积面积税”。
- **当前结论（`Adopt`）**：Gen-1 / Gen-2 标配，并纳入 ISA v1.0（`CFG_MTE_IM2COL_0/1` + `TMA_LOAD_IM2COL`）。

---

### OPT-04：Global CSU 与去标量核

> **对应微架构设计**：[微架构详设 §1.1 Global CSU](microarchitecture_core_detail.md#11-global-csu-总控桥梁) · [§1.2 Core Frontend](microarchitecture_core_detail.md#12-core-frontend-轻控制面)

- **触发场景**：4T 单核到 20T 四核扩展时，若每个 NPU Core内都像云端大芯片一样内置一个完整标量 CPU（SU），控制面面积、I-Cache 和功耗占比会在端侧急剧放大。
- **优化设计**：全芯片仅保留 1 份 **`Global CSU`**（负责 Host MMIO、40/48-bit 基址表、多核分发与 `CLUSTER_BARRIER`）；每个 NPU Core 内只留极轻量的 **`Core Frontend`**（含 `512×64b` 同步取指缓冲、4 级硬件 Loop、8 槽 `@AGU`、5×8 快照 FIFO 与 `16×4b` 事件计分板），专门服务矩阵/向量的规则嵌套循环（`M/N/K/Batch`）。
- **软件协同代价**：所有不规则控制流、动态 Shape 计算与复杂地址偏移全部前移至 Host CPU Runtime 或 NPU Compiler 静态展开。
- **当前结论（`Adopt`）**：锁定为家族架构常量。

---

### OPT-05 ~ OPT-08 归档索引

- **OPT-05（L1 统一多 Bank 池）**：拒绝硬件写死 L1A/L1B/L1C 容量比例，改为均匀多 Bank 池，由 Compiler 静态分配并错开 Bank，硬件 `Multi-Bank Crossbar` 负责极端同拍冲突的仲裁反压兜底（`Adopt`，见 [微架构 §2.1](microarchitecture_core_detail.md#21-统一多-bank-l1256-kb)）。
- **OPT-06（双缓冲 ACC + 轻量 IBUF_A/B）**：IBUF_A/IBUF_B 仅做脉动阵列喂数与解包缓冲；ACC 采用双 Bank INT32 累加区实现计算与 PPU 写回重叠（`Adopt`，见 [微架构 §3.1–3.2](microarchitecture_core_detail.md#32-双体-32-kb-acc-累加器)）。
- **OPT-07（`TMA_KV_APPEND` 专用原语）**：针对 LLM Decode 逐 Token 追加 KV-Cache 的痛点，由 TMA 硬件直接按步长追加写回 DDR，减少 Host CPU 中断与碎片搬运（`Adopt`，见 [微架构 §2.2](microarchitecture_core_detail.md#22-tma-全双工访存与-l1-crossbar)）。
- **OPT-08（全模块参数化规格体系）**：MXU 分形 `M0×K0×N0`、AXI 位宽/Burst/Outstanding、L1 容量与 Bank Group、内部 Pipeline 级数全部抽象为可配置参数（`Adopt`，见 [1.2 芯片参数化规格](chip_parameterized_spec.md)）。

---

## 4. 后续新增条目模板

后续每当评估新的算法特性或端侧场景（例如 **GQA/MQA 分组查询注意力、INT4 KV-Cache、MoE 专家路由、Speculative Decoding、ViT Window Attention、结构化 2:4 稀疏** 等），请按以下固定结构直接在本文件第三节追加 `OPT-XX` 条目，并同步更新第二节汇总表：

```markdown
### OPT-XX：[算法/场景名称] → [候选优化]
- **触发场景**：[具体模型、算子或端侧业务痛点]
- **物理瓶颈与成因分析**：[瓶颈定位：算力 / DDR 带宽 / L1 带宽 / 控制延迟；纯软件能否解决]
- **硬件代价评估**：[面积、时序、控制/ISA 复杂度、验证状态空间]
- **量化收益或验证门槛**：[理论加速比，或需要 CA Model 验证的门槛指标]
- **当前结论（`Adopt` / `Defer` / `Reject`）**：[明确落地版本与配置开关]
```
