# 顶层架构与微架构总设计：从物理第一性原理到 4T/20T 共架构与 `ISA v1.0`

[TOC]

Status: **Stage 1 Architecture Master / 顶层架构与微架构唯一冻结真源（严格遵循 `npu-design-doc` v2.1 自顶向下第一性原理递归四步法）**
Master Navigation: [0. 项目管理](project_plan.md) · **1. 架构设计（本页）** · [2. 芯片设计](chip_design_master.md) · [3. 软件与编译器设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **上下游职责边界**：本文档作为全栈架构总入口，按人类认知链路自顶向下推演并冻结三项权威产出——**① 顶层与 4 大核内子系统微架构图**、**② 4T/20T/KV260 芯片架构规格总表（表 5-1）**、**③ 64-bit `ISA v1.0`（39 条指令）与软硬契约**——直接作为 [2. 芯片设计](chip_design_master.md) 与 [3. 软件与编译器设计](software_design_master.md) 的唯一锁定输入。全站专业术语在 HTML 中均支持悬停释义与点击跳转至 [附录：术语表](glossary.md)。

---

## 第一章（Level 0）：端侧 4T→20T NPU 顶层使命、物理墙、业界全景与总架构

### 1.1 我们要解决什么问题？（What & Why：目标负载、物理墙与分阶段范围）

端侧 AI 芯片（1–8W 功耗包络）正在同时撞上两类物理特征截然相反的负载墙：
- **视觉 CNN / ViT 与大模型 Prefill 撞“算力与片上复用墙”**：YOLOv8s、多路检测与 3B–10B LLM Prefill（上下文 512+ Token）属于计算密集型负载，瓶颈在于高 MAC 利用率（MFU）、Conv2D/DWConv 兼容以及中间特征图片上驻留（避免反复往返 DDR 耗电）。
- **大模型 Decode 撞“DDR 带宽与寻址墙”**：自回归逐 Token 生成（Batch=1, `M=1`）的算术强度跌破 `4 Ops/Byte`；3B/10B W4A8 权重体积分别达 `~1.5–1.7 GB` 与 `~5.2–5.5 GB`，后者叠加 KV-Cache 与操作系统必然突破 32-bit `4 GB` 物理寻址墙，且常规 `16×16` 矩阵阵列在 `M=1` 时利用率会暴跌至 `1/16`。

若用传统方式为 4T（低成本端侧）和 20T（旗舰多模态端侧）分别立项设计两套架构，RTL、验证、编译器与驱动成本全部翻倍；若强行把云端大核（带标量 CPU + 5 独立专池 SRAM）直接等比缩小到 4T，控制面死硅面积税与容量碎片会拖垮整颗芯片。

**表 1-1：Gen-1（4T）与 Gen-2（20T）全目标产品负载画像与物理约束**

| 维度 | Gen-1 产品线（≤ 4 TOPS 单核） | Gen-2 产品线（~20 TOPS 四核集群） | 对顶层架构的直接物理约束 |
| :--- | :--- | :--- | :--- |
| **目标算力（INT8 / FP16）** | **4.10 TOPS** INT8 / **2.05 TFLOPS** FP16（`2,048` INT8 MAC @ `1.0 GHz`） | **20.48 TOPS** INT8 / **10.24 TFLOPS** FP16（`4×` 核 `8,192` MAC @ `1.25 GHz`） | 恰好构成 **`1×` 核 vs. `4×` 核** 整数倍横向扩展 |
| **视觉负载** | CNN（ResNet/YOLOv8s）/ 轻量 ViT（1–2 路 30–60fps） | 多路高清检测 / VLM 视觉编码器（ViT-L / SigLIP） | 需高 MFU、无额外卷积死硅的 Conv2D/DWConv 兼容 |
| **LLM 规模上限** | **≤ 3B**（Qwen2.5-3B / Llama-3.2-3B） | **≤ 10B**（7B–10B 多模态/端侧大模型） | Prefill/ViT 拼算力（TTFT），Decode 拼 DDR 带宽（TPOT） |
| **W4A8 权重体积** | `~1.5–1.7 GB`（含 Group Scale） | `~5.2–5.5 GB`（含 Group Scale） | **必须原生支持 48-bit 物理寻址**，消除 4 GB 墙 |
| **配套 DDR 有效带宽** | 64-bit LPDDR4X/5（峰值 34–44 GB/s，基准有效 **32 GB/s**） | 128-bit LPDDR5X-8000（峰值 128 GB/s，基准有效 **100 GB/s**） | 10B Decode 算力需求 `<0.5 TOPS` 却极度吃带宽 |
| **预期端到端系统性能** | YOLOv8s ~70fps；3B Prefill(512t) ~1.5s；Decode ~15–20 tok/s | 10B Prefill(512t) ~1.0s；Decode ~15–19 tok/s | 含 Host 调度与前后处理保守口径；纯 NPU 口径见表 5-4 |

**全目标先行与分阶段实施范围**：本架构一次性定义面向 `Gen-1 4T → Gen-2 20T` 的全代际规格、48-bit 寻址、全混合精度（INT4/INT8/FP16/BF16）与 39 条 `ISA v1.0`。工程落地严格分四阶段收敛：**`Iter-1`**（P1 整数闭环 + 2-Layer MLP 全栈打通 + KV260 `PHYS_K0=2` 冒烟）→ **`Iter-2A`**（底座全流水化 + 视觉 Conv2D/YOLOv8s）→ **`Iter-2B`**（W4A8 + FP16/BF16 + SFU + Qwen2.5-3B + 4T ASIC PPA 终审）→ **`Iter-3A/3B`**（KV260 `PHYS_K0=4` 终验 + 20T 四核集群 + Shared L2/NoC）。

### 1.2 业界怎么做 & 我方环境的异同？（7 类主流 NPU 全景对比）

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

### 1.3 我方总体架构方案（先图后文）

融合上述 7 家架构精髓并彻底剥离其面积与工具链包袱，我们确立 **`1× Global CSU + 1×~4× 同构 NPU Core`** 顶层共架构：

![图 1-1：Edge-AI NPU Level 1 顶层芯片架构图（1× Global CSU + 1×~4× NPU Core）](assets/npu_core_l1_arch.svg)

**图 1-1：Edge-AI NPU Level 1 顶层芯片架构图（`1× Global CSU` + `1×~4× NPU Core`）**

![图 1-2：4 TOPS (Gen-1) → 20 TOPS (Gen-2) 核外系统演进与 TP4/DP4 数据流对比图](assets/npu_4t_20t_cluster_arch.svg)

**图 1-2：4 TOPS (Gen-1) → 20 TOPS (Gen-2) 核外系统演进与 TP4/DP4 数据流对比图**

- **唯一对外总控桥梁（`1× Global CSU`）**：无论 Gen-1 单核还是 Gen-2 四核，Host CPU 永远仅通过同一套 32-bit AXI4-Lite MMIO 与单路中断对接唯一 `Global CSU`，实现驱动与 Runtime 跨代 100% 复用。
- **可复制计算核积木（`NPU Core`）**：核内放弃独立标量 CPU，改用极轻前端（`InstBuf` + 4 级硬件循环 + `@AGU0..7` + 1 KB 标量 RF + 6-bit 分组 Shadow CSR + `16×4b` 事件计分板）驱动 **5 条显式异步执行管道（`TMA_LD` / `TMA_ST` / `MXU` / `PPU` / `VEC`）**，围绕 **统一 16-Bank `L1`（`256 KB`）+ 双体 `ACC`（`32 KB`）** 运转。主产品逻辑阵列锁定 **`M0×K0×N0 = 16×8×16`**（INT8 `2,048` MAC / FP16 `16×4×16` `1,024` MAC），KV260 上板通过 `PHYS_K0=2/4` 硬件透明时分折叠，`.npub` 二进制零修改通跑。
- **4T → 20T 核内零重构演进**：在 Gen-1 预先锁定 **48-bit 物理基址 + 多核 `BARRIER` 端口 + 标准 AXI4 + 两级软件编译** 4 项前瞻契约；演进 20T 时直接复制 4 份同构 `NPU Core`，核外补齐 **`2–4 MB Shared L2` + 权重广播/读合并 NoC + 128-bit LPDDR5X**。

### 1.4 递归拆解总纲与本域子文档父子导览（1-to-1 映射）

为把上述总架构从概念落到可直接交接给芯片与软件团队的冻结规格，我们自顶向下拆解出 **4 个正交核心子问题**，分别在第二章至第五章同章就地闭环（`痛点反例 → 业界对比与取舍 → 先图后文方案与硬算账`）：
1. **子问题一（第二章 · 控制面与执行模型）**：砍掉核内标量 CPU 后，如何不把长图与动态 `seq_pos` 切碎回退 Host CPU，同时杜绝多管道并发 WAR 与死锁？→ 产出 `Global CSU + Core Frontend` 冻结微架构（`图 2-3`）。
2. **子问题二（第三章 · 片上存储层级与访存互联）**：在 `301 KB` 极紧 SRAM 预算下，如何既消灭多专池容量碎片、又为 5 管道提供无冲突并发带宽并支撑 4T→20T 扩展？→ 产出 `TMA_LD/ST + 16-Bank L1 Crossbar` 冻结微架构（`图 3-2`）。
3. **子问题三（第四章 · 计算引擎、双体 `ACC` 与融合后处理）**：阵列三维形状 `M0×K0×N0` 与各级 L0 缓冲究竟该定多少字节，才能同时吃下视觉 CNN 与 LLM Prefill/Decode？→ 产出 `MXU/ACC`（`图 4-1`）与 `PPU/Vector/SFU`（`图 4-3`）冻结微架构。
4. **子问题四（第五章 · 软硬契约与 PPA 量化闭环）**：如何把前 3 章微架构固化为唯一规格总表、39 条 `ISA v1.0`、3 层 IR 编译器契约与 Roofline/kGE/CA 量化门禁？→ 产出全栈冻结交接基线。

本总览（父文档）负责建立完整架构逻辑与核心结论；左侧目录树下的 `1.1 ~ 1.4` 是本文档各章向下的**子文档纵向展开**（先读本总览建立全局认知，再按需下钻查推导公式、逐 bit 编码或实测校准）：

**表 1-3：`1. 架构设计` 父文档（总览）与下属子文档（`1.1 ~ 1.4`）1-to-1 父子映射导览表**

| 左侧目录编号与子文档 | 承接本总览章节 | 子文档核心定位与展开深度 | 何时需要点入阅读 |
| :--- | :---: | :--- | :--- |
| **[1.1 算法负载与架构优化 (OPT)](algo_to_arch_optimization.md)** | 第一章 / 第六章 | 从客户视觉与 LLM 算法瓶颈反向驱动的跨迭代架构优化活账本（`OPT-01 ~ OPT-08` 提案与量化裁决） | 查某项算法痛点为何演进成特定硬件/软件优化单 |
| **[1.2 芯片参数化规格与队列推导](chip_parameterized_spec.md)** | 第三章 / 第四章 / 第五章 | 用 Little's Law 与带宽平衡方程推导 `L1 / IBUF / ACC / FIFO` 与 `4T/20T/KV260` 参数化公式 | 核验片上存储容量与队列深度的完整数学推导过程 |
| **[1.3 64-bit ISA v1.0 完整规范](../arch/specs/npu_isa_v1.md)** | 第五章（5.2 节） | 架构阶段最终冻结的软硬法律契约：39 条正交指令逐 bit 编码、四层寄存器与 Shadow CSR 语义 | 编写/审查 RTL 译码器、编译器编码器或汇编反汇编时 |
| **[1.4 周期精确性能模型 (CA Model)](../verif/ca_model/p1_ca_model_lld.md)**<br>└ *[Iter-1 RTL 校准实测报告](../verif/ca_model/iter1_ca_calibration_report.md)* | 第五章（5.4 节） | 独立于功能模型的周期精确性能建模详设、CLI 离线剖析指南，及每轮 `CA vs. RTL <15%` 校准实测报告 | 做算子/整网周期预估、MFU 分析或查 Iter-1 实测标定误差时 |

---

## 第二章（Level 1 · 子问题一）：控制面与执行模型——`Global CSU` 与无核内 SU 前端

控制面按“全芯片唯一对外总控 + 核内极轻发射前端”拆为两个独立子模块，下面逐一按 `痛点反例 → 业界权衡 → 先图后文落盘` 递归展开：

### 2.1 子模块一：`Global CSU`（全芯片唯一总控桥梁）

1. **痛点与反例（精确 I/O）**：输入为 Host CPU 经 32-bit AXI4-Lite 写入的 `EXT_BASE[0..7]`（48-bit 物理基址表）、动态标量与 `DOORBELL`；输出为向各核分发的指令流启动信号、多核同步汇聚响应与单路中断 `irq_out`。**反例**：若图省事把控制寄存器直接塞进每个 `NPU Core` 内部，4T 单核看似少一个外壳，但演进到 Gen-2 20T（4 核）时，Host 驱动必须同时管理 4 套 MMIO、4 路中断与软件轮询同步，多核 `BARRIER` 延迟飙升且驱动被迫全面重写。
2. **业界对比与我方权衡**：NVIDIA NVDLA 采用 Host 经 CSB 逐层写 Ping-Pong 寄存器组（长图 Host 干预过频）；Intel NPU4 在核外放一颗固件 MCU（LeonNN）总控 6 个同构 Tile（验证了“外置单点总控”的优越性，但多出一套独立 MCU 固件栈）。我们吸收 Intel NPU4 的外置单点总控拓扑，但将其极简为纯硬件状态机 `1× Global CSU`（零固件栈）。
3. **我方方案与精确落盘**：无论 4T 单核还是 20T 四核，Host CPU 永远仅对接唯一 `Global CSU`（`EXT_BASE[0..7]` 合计 `48 B`，原生 48-bit 寻址打破 10B 模型 `4 GB` 墙）；多核 `BARRIER` 在 `Global CSU` 内以纯硬件 `1–2` 拍汇聚完成，驱动与 Runtime 实现跨代 100% 复用。

### 2.2 子模块二：`Core Frontend`（无核内 SU 轻控制面与 5 管道按值快照）

1. **痛点与反例（精确 I/O）**：输入为 `InstBuf` 预取的 64-bit 指令流与 `Global CSU` 注入的动态标量（如 `seq_pos`）；输出为向 5 条异步执行管道发射的 `118b–244b` 按值快照命令与 `16×4b` 同步令牌。
   - **反例 A（纯静态展开撞上 Code Size 与动态 `seq_pos` 墙）**：若无核内循环机制，32 层 Transformer 约 6.4 万个 Tile 全部静态展开后指令体积膨胀至 **3.8–7.7 MB**，且每生成一个 Decode Token 都要重拼指令流。
   - **反例 B（每核内嵌标量 CPU 撞上 4T 面积与验证墙）**：每核塞一颗 RV32IM + 私有 I-Cache + Scalar Buffer，不仅多花 `13–26 KB` 私有控制 SRAM，更带来独立 C/LLVM 标量工具链与 4 核自治 CPU 并发保序验证泥潭。
   - **反例 C（跨管道共享 CSR 引发 WAR 冒险）**：5 条异步管道延迟各异，若前端改写全局 CSR 时前一条长延迟 `MXU` 指令尚未读走配置，会立刻发生写后读（WAR）错乱。
2. **业界流派对比与非稻草人净账**：

![图 2-1：华为昇腾 Da Vinci 模块级架构图](assets/bench_ascend_davinci.svg)

**图 2-1：华为昇腾 Da Vinci 模块级架构图（有核内 SU + 5 管道显式异步 + 事件计分板）**

![图 2-2：Arm Ethos-U85 模块级架构图](assets/bench_arm_ethos_u85.svg)

**图 2-2：Arm Ethos-U85 模块级架构图（无核内 SU 静态命令流 + 封闭宏算子）**

我们将**精简专用标量核（方案 X：RV32IM + 8–16 KB I-Cache + 4–8 KB Scalar Buffer）**与**本芯片无 SU 轻控制方案（方案 Y：含 5 管道快照 FIFO 完整面积）**做真实净账核算：

**表 2-1：精简专用标量核（方案 X）vs. 本芯片无 SU 轻控制方案（方案 Y）面积与验证净账**

| 评估维度 | 方案 X：精简专用标量核（12–24 KB 私有 SRAM） | 方案 Y（本芯片）：无 SU + 轻控制替代件（含快照 FIFO） | 净差值（Y 相对 X） |
| :--- | :--- | :--- | :--- |
| **控制逻辑 + RF + 管道 FIFO** | 精简 RV32IM（~25–45 kGE）+ 5 管道发射队列/计分板（~35–60 kGE）= **~60–105 kGE** | 4 级 HW Loop/Scoreboard（~12–18 kGE）+ `@AGU0..7`（~11–20 kGE）+ Shadow CSR（~11–14 kGE）+ `S0..S255` 1 KB RF（~10–28 kGE）+ 5 管道快照 FIFO（~24–45 kGE）= **~68–125 kGE** | 逻辑基本打平（略高 ~8–20 kGE） |
| **控制面私有 SRAM（含 Tag）** | `13–26 KB`（~70–145 kGE） | 流式预取 `InstBuf 4–8 KB`（~25–46 kGE） | **净省 SRAM ~9–18 KB（~45–100 kGE）** |
| **控制面等效总面积（占 4T 核）** | `0.13–0.25 MGE`（5%–9%） | **`0.09–0.17 MGE`（3.5%–6.5%）** | **4T 单核净省 ~1.5%–4.5%（~40–120 kGE）** |
| **工具链与验证复杂度（决定性项）** | 需维护独立标量 C/LLVM 工具链 + 标量/张量保序 + 4 核自治 CPU 并发验证 | **单一 64-bit 指令流 + 单一确定性离线编译器**，全周期可静态校验 | **软硬件验证与工具链成本净降 40%–60%** |

3. **我方方案与精确微架构落盘（先图后文）**：

![图 2-3：Global CSU 与 Core Frontend 内部微架构图](assets/uarch_frontend_csu.svg)

**图 2-3：`Global CSU` 与 `Core Frontend` 内部微架构图（控制面寄存器、前端缓存容量与 5 管道快照总线位宽）**

- **4 级硬件循环栈（`32 B`）+ `@AGU0..7`（`217 B`）+ `Scalar RF S0..S255`（`1 KB`）**：支持 `LOOP_BEGIN/LOOP_END` 零气泡嵌套、循环次数绑定动态标量（`count == 0` 硬件整段跳过）与 `@AGU` 单拍步进/`pp_xor` 乒乓翻转。32 层 Transformer 单层指令压至 `~1–2 KB`（轻松装入 `4 KB InstBuf`），Host 仅注入 1 次 `seq_pos` 即脱离 CPU 独立跑完（算子内切 CPU 严格为 `0`）。
- **6-bit 分组 48-bit Shadow CSR（`102 B`）+ 按值快照 FIFO（`5×8 = 875 B`）+ `16×4b` 计分板（`8 B`）**：前端发射拍将依赖的 Shadow CSR 与解引用 `@AGU` 地址打包为不可变快照压入管道 FIFO（彻底根绝跨管道 WAR）；5 条异步管道靠 `SET_EVENT / WAIT_EVENT`（单事件最多 15 个在途令牌）显式保序。
- **控制面代价与架构拐点（Flip Condition）**：

**表 2-2：无核内 SU 方案的系统代价、工程缓解手段与架构拐点阈值**

| 代价维度 | 量化影响 | 工程缓解手段 | 架构拐点阈值（Flip Condition） |
| :--- | :--- | :--- | :--- |
| **指令流体积膨胀** | Loop Peeling + 尾块剥离致指令增 `~1.3×–2.5×`（单层 `~0.5–2 KB`） | 4 级硬件循环 + `@AGU` 防全展开；`4 KB InstBuf` 足够容纳 | 单层指令 `> 16 KB` 时强制维度解耦尾块 |
| **Host 协同握手延迟** | 单次 `1–5 μs`；全图卸载下 Decode 每 Token 仅握手 1 次（`<0.02%`） | 编译器 Union-Find 最大无环聚合防切碎 | 单子图 `>200 μs` 开销 `<2.5%`；`<30 μs` 飙升至 `15%–30%+` |
| **真动态控制流上限** | 无 `BEQ/JMP` 条件跳转 | 规则条件用 `VEC_CMP + VEC_SEL`；图末 Sampling/NMS 回退 CPU（`<1%–2%`） | 若 Gen-3 演进为每层动态路由的细粒度 MoE，届时评估硬件 Top-K/Gather 或 Cluster Scalar Core |

---

## 第三章（Level 1 · 子问题二）：片上存储层级、全双工访存与 4T→20T 核外演进

存储与访存体系包含三个独立子模块（`统一 16-Bank L1`、`TMA_LD/ST 全双工访存与 Crossbar`、`4T→20T 核外集群扩展`），逐一递归闭环：

### 3.1 子模块一：统一多 Bank `L1`（`256 KB`, `32B/Line`, `16 Banks`）

1. **痛点与反例（精确 I/O）**：输入/输出为核内 5 条执行管道经 9 个主端口发起的并发片上张量读写（峰值并发 `10–12 Lines/cyc`）。
   - **反例 A（5 独立专池容量碎片死锁）**：在 `256 KB` 端侧预算下硬拆 5 个专用缓冲池，跑大卷积时向量池闲置、跑 LLM Decode 归一化时矩阵输入池空转，还凭空多出一次片内二次搬运功耗。
   - **反例 B（行宽选错导致带宽腰斩或面积失控）**：选 `64B/Line` 时，窄宽度向量（`M=1` 切片或 16 列 INT8 块）浪费 `50%` 半行带宽；选 `16B/Line` 时，同样 `256 KB` 碎成 32 个 SRAM 宏，外围译码与 Crossbar 面积激增。
2. **业界对比与我方权衡**：

![图 3-1：高通 Hexagon HTP 模块级架构图](assets/bench_qualcomm_htp.svg)

**图 3-1：高通 Hexagon HTP 模块级架构图（统一多 Bank VTCM Scratchpad 消灭专池碎片）**

我们放弃华为昇腾 910A 式 5 独立大专池，吸收高通 Hexagon HTP 统一多 Bank Scratchpad 理念，将激活、权重、中间特征与向量工作区合一为统一多 Bank `L1`（仅把流量高达 `2,048 B/cyc` 的累加器独立为双体 `ACC`）。
3. **我方方案与精确硬算账**：
   - **带宽算账（为什么是 `32B/Line × 16 Banks`）**：`16×8×16` 矩阵引擎每拍读左矩阵 `128 B`（4 Lines）+ 读右矩阵 `128 B`（4 Lines）= `8 Lines/cyc`；叠加 `TMA_LD`（1 Line）、`TMA_ST`（1 Line）、`PPU/VEC`（2 Lines），核内峰值并发 `10–12 Lines/cyc`。因此 **16 Banks × 32B/Line（4 个 `64 KB` Bank Group，峰值聚合带宽 `512 B/cyc`）** 刚好留足并发余量且无半行浪费。
   - **容量算账（为什么默认 `256 KB`、可配 `512 KB`）**：`128 KB` 下 YOLOv8s 双缓冲与 Qwen2.5-3B Prefill `Q/K/V` 分块装不下，被迫切细碎 Tile 致 DDR 重复读暴涨；`256 KB` 刚好稳装两类代表负载的 Ping-Pong 工作集，同时把全核 SRAM 锁在 **`301 KB`** 面积甜点（20T 单核默认配 `512 KB`）。
   - **三级存储搬运的显式与隐式边界契约**：

**表 3-1：三级存储搬运的显式与隐式微架构边界契约（`DDR ↔ L1 ↔ L0`）**

| 数据流路径 | 是否需要显式指令 | 归属硬件管道 | 设计逻辑与微架构边界 |
| :--- | :---: | :---: | :--- |
| **DDR / L2 ↔ L1** | **需要**（`TMA_LD` / `TMA_ST`） | `TMA_LD` / `TMA_ST` | 外部存储延迟高（百拍级），必须由软件通过双缓冲与 `SET_EVENT/WAIT_EVENT` 显式编排预取与写回，实现搬运与计算完全重叠 |
| **L1 → L0 (`IBUF_A/B`) → 阵列** | **不需要**（硬件全自动） | `MXU` 内部预取器 | `MXU_GEMM` 操作数直接填 L1 地址，由 `MXU` 内部自动按节拍填满 `IBUF_A/B`；绝不把小容量 `IBUF` 与 `PHYS_K0` 折叠暴露进 ISA，保证 `.npub` 跨配置通用 |
| **L0 (`ACC`) → L1** | **需要**（`PPU_STORE` / `ACC_RESCALE`） | `PPU` | `ACC` 需跨多轮 K 维迭代持续累加，且出站前需单遍融合 Bias/量化/激活/残差，故必须由软件在 K 循环结束时显式触发写回 L1 |

### 3.2 子模块二：`TMA_LD/ST` 全双工访存与 `16-Bank L1 Crossbar`

1. **痛点与反例（精确 I/O）**：片外侧为双 `256b`（KV260 `128b`）48-bit 寻址 AXI4 Master（`Outstanding=16`），核内侧对接 16-Bank L1 的 9 主端口 Crossbar。**反例**：① 单向半双工 DMA 会让权重加载与结果写回互相卡死；② 端侧特征图常出现非 32B 对齐地址或跨 AXI 4KB 页界，硬件不做拆包与字节拼接会直接挂死 ZynqMP PS 总线；③ 为视觉 Conv2D 单独做一套卷积阵列会浪费 `15%–25%` 面积死硅。
2. **业界对比与我方权衡**：吸收昇腾双通道异步搬运与 Arm 多路 AXI4 突发设计，同时舍弃独立卷积硬件引擎，将 Conv2D 滑窗展开下沉到读通路 `TMA_LOAD_IM2COL`（额外面积仅 `~0.2%–4%`）。
3. **我方方案与精确微架构落盘（先图后文）**：

![图 3-2：TMA_LD/ST 全双工访存引擎与 16-Bank L1 Crossbar 内部微架构图](assets/uarch_tma_l1xbar.svg)

**图 3-2：`TMA_LD/ST` 全双工访存引擎与 `16-Bank L1 Crossbar` 内部微架构图（AXI4 / L1 数据流位宽与 4-BG 容量分配）**

- `TMA_LD` 与 `TMA_ST` 完全独立全双工并发，各自配备 `64 B`（2 Lines）移位拼接缓冲与硬件 4KB 边界拆包器，支持 1B 非对齐地址与随路 `Im2Col / Resize / KV_APPEND`。
- `L1 Crossbar` 将 `256 KB` 分为 4 个 `64 KB` Bank Group（`BG0..BG3`），每 BG 并发供给 `1024b (4×32B Line, 128 B/cyc)`，配合编译器 Bank 分区规划，实现 `MXU` 双边满速读取、`TMA` 预取/写回与 `PPU/VEC` 零冲突并行。

### 3.3 子模块三：`4T → 20T` 核外集群扩展（`Shared L2` + 广播 NoC）

1. **痛点与反例**：从 Gen-1（4T）演进到 Gen-2（20T，10B LLM + 多路 ViT）时，若把单核硬放大 5× 到 `10,240` MAC，物理布线拥塞、时序崩塌且小算子利用率雪崩；若简单并排 4 核直连 DDR 而不加核外共享缓存，4 核在 Prefill/TP4 下会重复读取 4 遍相同激活/权重，瞬间打爆 LPDDR5X 带宽。
2. **业界对比与我方权衡**：

![图 3-3：Intel NPU4 模块级架构图](assets/bench_intel_npu4.svg)

**图 3-3：Intel NPU4 模块级架构图（外置单点总控 + 同构多 Tile 集群扩展）**

**表 3-2：4T → 20T 三种架构演进方案对比与最终选型**

| 方案 | 架构形态 | 优点 | 致命缺陷 | 结论 |
| :--- | :--- | :--- | :--- | :---: |
| **方案 A：单核硬放大** | 20T 硬放大 5× 到 10K MAC 单核 | 编程模型单核 | 时序/布线爆炸、小算子利用率雪崩 | **否决** |
| **方案 B：两套独立架构** | 4T 与 20T 分开设计 | 局部微调自由 | RTL/验证/ISA/编译器成本全翻倍 | **否决** |
| **方案 C：核内 100% 复制 + 核外 4 项升级** | 同一 `Global CSU` + 同一 `NPU Core`；20T 补齐 `Shared L2 (2–4 MB)` + 广播 NoC + 128b DDR + TP4/DP4 | 核内 RTL / ISA / 驱动 / 后端 100% 复用 | Gen-1 需提前预留 48-bit 基址与 `BARRIER` | **采纳** |

3. **我方方案落盘**：Gen-1 预先锁定 **48-bit 基址 + 多核 `BARRIER` 端口 + 标准 AXI4 + 两级软件编译** 4 项前瞻契约；Gen-2 直接复制 4 份同构 `NPU Core`，核外补齐 `2–4 MB` 8-Bank `Shared L2` + 读合并/权重广播 NoC + 128-bit LPDDR5X（有效 `~100 GB/s`），支撑 10B LLM `TP4` 与多路视觉 `DP4`（拓扑见 `图 1-2`）。

---

## 第四章（Level 1 · 子问题三）：计算引擎、双体 `ACC` 与融合后处理

本章涵盖核内四大核心计算与后处理子模块（`MXU + IBUF_A/B`、`双体 ACC`、`PPU`、`Vector ALU + Reduce/SFU`），逐一按 `痛点反例 → 业界对比与取舍 → 先图后文方案与字节硬算账` 递归展开：

### 4.1 子模块一：`MXU` 3D 分形矩阵引擎与 `IBUF_A / IBUF_B`

1. **痛点与反例（精确 I/O）**：输入为 L1 `Port M3 / M4` 每拍各送入的 `1024b (4×32B Line, 128 B/cyc)`；输出为以 `8,192b/cyc (1 KB/cyc)` 原地累加至双热寄存器 `acc_reg0/1` 的高宽口乘加结果。
   - **反例 A（阵列三维形状选错）**：同样 `2,048` INT8 MAC，若做成 **`32×2×32`**，端侧小通道 CNN 与 LLM `M=1` Decode 边界 Padding 浪费极其严重，且单块 `32×32` INT32 累加器飙升至 `4 KB`（4 倍于 `16×16`）连带撑爆 `ACC` 与 `PPU`；若做成 **`8×32×8`**，每拍双边读带宽翻倍至 `512 B/cyc`，直接打爆 L1 Crossbar。
   - **反例 B（LLM `M=1` Decode 利用率崩塌）**：无折叠机制时，`M=1` 仅点亮 `16×16` 阵列的 1 行，有效算力利用率跌至 **`6.25%`（1/16）**。
   - **反例 C（无 L0 输入缓冲遇 Bank Conflict 直接饿死阵列）**：L1 Crossbar 偶发 3–6 拍 Bank 冲突或入口做 W4A8 解包/错拍时，若 `MXU` 直连 L1 无吸收缓冲，整颗 `2,048` MAC 阵列立刻停摆出气泡。
2. **业界对比与我方权衡**：昇腾配超大私有 `L0A/L0B (64 KB)`（在 4T 核里过重且需显式 `MTE1` 二次搬运）；Arm Ethos-U85 走纯整数宏阵列（缺 W4A8 随路分组浮点 Scale 反量化）。我们采取“**紧凑硬件透明 `IBUF_A/B` + 入口随路 W4A8 解包 + 原生 `gemv_fold_en` 折叠**”三合一方案，零额外 ISA 指令且不占 ISA 地址空间。
3. **我方方案与精确硬算账（先图后文）**：

![图 4-1：MXU 3D 分形矩阵引擎与双体 32 KB ACC 内部微架构图](assets/uarch_mxu_datapath.svg)

**图 4-1：`MXU` 3D 分形矩阵引擎与双体 `32 KB ACC` 内部微架构图（L1→L0→MAC→ACC 全链路位宽与各级缓冲容量）**

- **为什么拍板 `M0×K0×N0 = 16×8×16`（INT8 `2,048` MAC）**：① `M0=16, N0=16` 完美对齐主流 CNN 通道数（16/32/64）与 Transformer `head_dim=64/128`；② 双边读带宽 `128 + 128 = 256 B/cyc`（8 Lines/cyc）与 16-Bank L1 严丝合缝；③ `K0=8` 整除 W4A8 分组大小（`g=32/64/128`），在 LLM Decode `M=1` 时开启 `gemv_fold_en=1` 直接折叠为 `1×128×16` 吃满 2,048 MAC；④ KV260 上板通过 `PHYS_K0=2/4` 透明时分折叠，`.npub` 零修改通用。
- **为什么 `IBUF_A / IBUF_B` 默认各定为 `2 KB`**：阵列单边每拍吃 `128 B/cyc`（INT8 对应 `16×8×16`，换算到 FP16/BF16 为 `16×4×16` 最小 MAC 分型结构，每拍单边字节带宽不变）。单边囤 **8 拍** 即可彻底吸收 L1 Crossbar 3–6 拍抖动与 W4A8 解包错拍（$8 \times 128\text{ B} = 1\text{ KB}$），叠加 Ping-Pong 双缓冲精确得出 **$2 \times 1\text{ KB} = 2\text{ KB}$**（不做到 `8 KB` 是因每拍 1024b 高宽口小存储单位面积极贵，`2 KB` 已把抖动藏净）。*注：Iter-1 阶段性裁剪偏差见 [芯片总设计表 1-2](chip_design_master.md#13-我方总体实现骨架与target-vs-iter-1阶段偏差台账)。*

### 4.2 子模块二：双体 `32 KB ACC` 累加器（`2 × 16 KB`）

1. **痛点与反例（精确 I/O）**：输入为 `MXU` 热寄存器 `acc_reg0/1` 后台刷入的 `512b/cyc (64 B/cyc)` INT32/FP32 累加块；输出为异 Bank 同步供给 `PPU` 的 `512b/cyc (64 B/cyc)` 累加结果。
   - **反例 A（把累加器塞进 L1）**：`16×16` 阵列每拍读改写累加流量高达 $256 \times 4\text{ B} \times 2 = \mathbf{2,048\text{ B/cyc}}$，若走 L1 Crossbar 会瞬间锁死全核。
   - **反例 B（单 Bank 只做 `1 KB`）**：1 块 `16×16` INT32 占 `1 KB`，若单 Bank 仅 `1 KB`，搬进来的 A 行与 B 列只复用 1 次就丢，L1/DDR 带宽立刻被打爆。
   - **反例 C（只做单 Bank 无双体乒乓）**：`16 KB` 算完后 `PPU` 按 `64 B/cyc` 排空需要 **$16\text{ KB} / 64\text{ B} = \mathbf{256\text{ 拍}}$**，无双 Bank 时 `MXU` 被迫干等 256 拍气泡。
2. **业界对比与我方权衡**：

![图 4-2：NVDLA 与 Gemmini 开源参考架构对比图](assets/bench_nvdla_gemmini.svg)

**图 4-2：NVDLA 与 Gemmini 开源参考架构对比图（双 Bank Accumulator 与随路后处理参考）**

吸收 UC Berkeley Gemmini 双 Bank Accumulator 与昇腾 `L0C` 独立累加器思想，在统一 `L1` 之外**唯一保留**双体专用 `ACC`（映射至 `0xC000 / 0xC800`）。
3. **我方方案与精确字节算账**（结构见 `图 4-1` 右侧）：
   - **单 Bank 为何定 `16 KB`**：驻留 `4×4 = 16` 块（`64×64` 大输出 Tile），让输入 A 与权重 B 各复用 **4 次**、L1 读带宽需求直降 `4×`；同时恰好严丝合缝卡住 LLM FlashAttention-2 单 Head 输出块（$B_r=32 \times \text{head\_dim}=128 \times 4\text{ B} = \mathbf{16\text{ KB}}$）。
   - **双 Bank 为何定 `2 × 16 KB = 32 KB`**：`PPU` 排空 `ACC_BANK0`（256 拍）的同时 `MXU` 立刻切到 `ACC_BANK1` 算下一大块，彻底消除写回气泡。

### 4.3 子模块三：`PPU` 64-bit 融合后处理流水线

1. **痛点与反例（精确 I/O）**：输入为 `ACC` 异 Bank 读出的 `512b/cyc (16×INT32/FP32)` 与 `2 KB` 参数缓冲；输出为经 Bias、量化重缩放、激活与残差加后的 `128b 半行 (16 B/cyc) + 32b WSTRB` 写回 L1 `BG2`。
   - **反例 A（非融合逐算子写回）**：若 `MXU` 算完写回 L1/DDR，再分别起指令做 Bias、Requant、ReLU、Residual Add，中间张量被反复读写 3–4 遍，带宽与功耗成倍浪费。
   - **反例 B（32-bit 定点乘缩溢出与 FlashAttention 出片重算）**：INT32 累加值乘以 32-bit 定点缩放系数若不扩展至 `INT64` 会直接溢出；若缺 `ACC_RESCALE`，FlashAttention 每块更新 `m_new` 重缩放历史输出 `O_old` 时必须把 `ACC` 倒回 L1 走 Vector 再写回。
2. **业界对比与我方权衡**：吸收华为昇腾 310P/910B 随路后处理（FixPipe）理念，紧贴 `ACC` 出口打造独立 `PPU` 管道，单遍完成所有矩阵尾融合，无需经过通用 Vector。
3. **我方方案与精确落盘（先图后文）**：

![图 4-3：PPU 64-bit 融合后处理流水线与 Vector ALU / SFU 内部微架构图](assets/uarch_ppu_vec.svg)

**图 4-3：`PPU` 64-bit 融合后处理流水线与 `Vector ALU / SFU` 内部微架构图（数据流位宽、参数缓冲与 `LUT_SRAM` 容量）**

- **3 级 64-bit 融合流水（`PPU_STORE`）**：结合 `2 KB` 256-Ch 参数缓冲（常驻 Bias / Per-Channel Scale / Zero-Point），单遍完成 `BiasAdd → INT64 Mul/Shift + RNE/RTZ 舍入 → 激活（ReLU/Clamp/LUT）→ 残差融合`，按半行 `128b + 32b WSTRB` 精确写回 L1，杜绝非对齐尾块踩脏相邻通道。
- **原地重缩放（`ACC_RESCALE`）**：支持在不把累加结果倒回 L1 的前提下，直接对 `ACC` 内历史块做 `exp(m_old - m_new)` 原地缩放，打通 FlashAttention 零回退闭环。

### 4.4 子模块四：`Vector ALU` 与 `Reduce/SFU` 双子单元

1. **痛点与反例（精确 I/O）**：输入为 L1 `Port M7`（`256b = 1×32B Line/cyc`）或 `Scalar RF`（`2×32b`）；输出经 `Port M8`（`256b + 32b exec_strb_c`）写回 L1 或写回标量槽 `S4..S255`。
   - **反例 A（封闭纯整数宏算子把 LLM 切碎回退 CPU）**：面对 FlashAttention Online Softmax、RMSNorm、RoPE 与 SwiGLU，若无通用 FP16/BF16 Vector + SFU 归约与超越函数原语，32 层 Transformer 会被拦腰斩成 64+ 次 NPU↔CPU 往返切碎执行。
   - **反例 B（单块大而全向量核拖垮时序）**：把简单逐元素加减乘和跨 Lane 浮点树形归约、多拍超越函数揉在同一个译码/执行大模块里，会导致长延迟组合路径拖累普通 SIMD 路径主频，且 Opcode 槽位迅速枯竭。
2. **业界对比与我方权衡**：拒绝 Arm Ethos-U85 的封闭纯整数宏算子，也拒绝 Intel NPU4（SHAVE）与高通（HVX）的独立 VLIW DSP 工具链——在共享同一套 64-bit ISA 的前提下，将 Vector 内部拆为 **`Vector ALU`（`CLASS 0x8`）** 与 **`Vector Reduce/SFU`（`CLASS 0x9`）** 双子单元。
3. **我方方案与精确硬算账**（结构见 `图 4-3` 下半部）：
   - **双子单元解耦**：前端仅凭高 4-bit `CLASS` 1 拍直分“无跨 Lane 依赖、定拍极简的 `Vector ALU`（Add/Sub/Mul/FMA/Cmp/Sel/Cast/Quant/Perm）”与“复杂跨 Lane `Reduce/TopK/SFU`（FP32 树形归约 + 分段多项式超越函数）”；同时 DWConv 直接映射 `VEC_FMA`（`0%` 额外硬件面积）。
   - **宽度与 `LUT_SRAM` 硬算账**：默认 **`16-Lane` FP16/INT16**（`32 B/cyc`），恰好 `1:1` 严丝合缝对齐 L1 单行 `32B/Line` 带宽（零跨行对齐开销）；**`LUT_SRAM = 4 KB`（`8 组 × 512 B`）**按每组 64 段多项式 × 8 B 系数正好 `512 B`，8 组同时常驻 `EXP / RSQRT / RECIP / LOG / SILU / GELU / SIGMOID / TANH` 或自定义表，整网推理零换表开销。

---

## 第五章（Level 1 · 子问题四）：软硬契约与量化闭环——规格总表、`ISA v1.0`、3 层 IR 软件栈与 Roofline/PPA

前 3 章推演出的全部微架构结论，在此汇总冻结为 **4 项向下游交付的刚性契约**：芯片规格总表、`ISA v1.0`、编译器 3 层 IR / 6-Pass 软件栈以及 Roofline 与模块级 PPA 预算门禁。

### 5.1 冻结交付一：Gen-1（4T）/ Gen-2（20T）/ KV260 芯片架构规格总表

**表 5-1：Edge-AI NPU 芯片架构规格输出总表（芯片团队 `2.1 ~ 2.3` 唯一锁定输入）**

| 规格域 | 核心参数项 | Gen-1（4T 单核 ASIC） | Gen-2（20T 四核 ASIC） | KV260 FPGA 折叠验证态 |
| :--- | :--- | :--- | :--- | :--- |
| **顶层与算力** | 控制桥梁与核数 | `1× Global CSU` + **`1× NPU Core`** | `1× Global CSU` + **`4× NPU Core`** | `1× Global CSU` + `1× NPU Core`（同一份 RTL） |
| **顶层与算力** | 目标主频与峰值算力 | **`1.0 GHz`** · **4.10 TOPS** (INT8) / **2.05 TFLOPS** (FP16/BF16) | **`1.25 GHz`** · **20.48 TOPS** (INT8) / **10.24 TFLOPS** (FP16/BF16) | 100 MHz（Iter-1 冒烟）→ 150–200 MHz（Iter-3A） |
| **矩阵引擎（MXU）** | 逻辑 / 物理阵列分型 | **`M0×K0×N0 = 16×8×16`**（INT8 `2,048` MAC）/ **`16×4×16`**（FP16 `1,024` MAC） | 每核同左（Cluster 共 **8,192** INT8 MAC） | 逻辑不变，静态参数 **`PHYS_K0 = 2 / 4`** 时分折叠（`.npub` 零修改通用） |
| **矩阵引擎（MXU）** | 随路反量化与 Decode 折叠 | 入口随路 **W4A8 分组反量化**（`g=32/64/128`）+ **`gemv_fold_en=1`** 折叠 `M=1` | 每核同左（3 级流水适配 1.25 GHz） | 同左（全功能使能） |
| **数据类型** | 全通路 Dtype | 权重：`INT4/UINT4/INT8/FP16/BF16`；激活：`INT8/INT16/FP16/BF16`；累加：`INT32/FP32`；VEC/SFU：`FP16/BF16/FP32/INT32/INT8` | 全家族二进制兼容（预留 `dtype[3:0]` 槽位供 MXFP8/Q19 评估） | 同左 |
| **向量与后处理** | Vector / SFU 与 PPU | **Vector `16 Lanes` FP16/INT16**（`32 B/cyc`，可配 32 Lanes）；`V_MASK` + 2 级 Reduction + PWL SFU + `4 KB LUT_SRAM`；**PPU 3 级融合流水** + `ACC_RESCALE` | `16 Lanes`/核（可配 32 Lanes） | 同左（`16 Lanes`） |
| **片上存储（`301 KB`）** | 统一 `L1` / `L0` / 控制缓冲 | `L1`: **`256 KB`**（16 Banks = 4×4 BG, `32B/Line`，可配 `512 KB`）；`IBUF_A/B`: **各 `2 KB`**；双体 `ACC`: **`32 KB`**（`2×16 KB`）；`InstBuf`: **`4 KB`**；`Scalar RF`: **`1 KB`**；`LUT_SRAM`: **`4 KB`** | 每核 `L1 512 KB` + 核外 **`2 MB Shared L2`**（可配 `4 MB`）+ 广播 NoC | **`L1 256 KB` 与 `ACC 32 KB` 100% 满血映射 URAM/BRAM** |
| **控制与 ISA** | 指令集与同步原语 | **64-bit `ISA v1.0`（39 条正交原语，无核内 SU）**；4 级 HW Loop + `@AGU0..7` + Shadow CSR + 5 管道快照 FIFO + `16×4b` Scoreboard | 每核独立 1 套 + `Global CSU` 4 核 `BARRIER` 硬件汇聚 | 同左（39 条完整指令流） |
| **外部总线与时钟** | AXI4 / DDR / 寻址 / 时钟 | 双 256b AXI4（`Outstanding=16`）；64b LPDDR5-5500（有效 `32–35 GB/s`）；32b AXI4-Lite + IRQ；**48-bit 寻址**；核内单同步域 `clk_core` + AXI 异步 FIFO | 256b/核 AXI4（总 Outstanding=64）；128b LPDDR5X-8000（有效 `~100 GB/s`）；同一 AXI4-Lite + 48-bit 寻址 | ZynqMP PS HP0/HP1 128b AXI4 + HPM0 AXI-Lite + Linux UIO/CMA |
| **PPA 预算锚点** | 面积、MFU 与误差门禁 | 总逻辑 **2,535 kGE**（允许 `2.20–2.85 MGE`）；视觉/Prefill **MFU ≥ 55%**；3B Decode **≥ 15 tok/s**；`CA vs. RTL` **`< 15%`** | `4×` 核 + Shared L2/NoC；MFU ≥ 55%；10B Decode **≥ 15 tok/s** | XCK26 资源安全余量，WNS ≥ 0 |

*(完整参数化推导公式见 [芯片参数化规格指南](chip_parameterized_spec.md)。)*

### 5.2 冻结交付二：64-bit `ISA v1.0`（39 条正交指令）与硬件 `SSOT`

全部 Opcode、CSR 与 SKU 参数唯一维护于 `arch/configs/npu_isa_v1.jsonc` 与 `arch/configs/npu_sku_params.jsonc`，由 `gen_ssot_headers.py` 自动派生 `.svh/.h/.py`（零手写魔数），完整逐位域编码见 [npu_isa_v1.md](../arch/specs/npu_isa_v1.md)。

**表 5-2：64-bit `ISA v1.0` 39 条正交指令家族总览**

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

### 5.3 冻结交付三：承接无 SU / 裸 L1 硬件的全栈软件架构与 3 层 IR 契约

硬件刻意砍掉了核内 SU、硬件 Cache 与全乱序计分板，本质是将“运行时动态猜”转移为“编译期静态算明白”。软件架构（详设见 [3. 软件与编译器设计](software_design_master.md) 及 [编译器总体详设](../sw/compiler/docs/3.2_compiler_overview_lld.md)）严格采用 **3 层正交 IR（`GraphIR → ScheduleIR → MachineIR`）× 6 大顺序 Pass + 用户态三后端 `NpuHal`**（`PVBackend` / `SimBackend` / `LinuxUioBackend`，同一份 Runtime 在 Mac 仿真与 KV260 实板 100% 零修改通跑；Stage 1/2 坚持纯 Python + 确定性 Roofline 代价模型，不上重型 C++ MLIR/TVM 黑盒盲搜）：

![图 5-1：Edge-AI NPU 全栈软件架构图（NPU 侧离线编译栈 + Host CPU 侧运行时调度栈）](assets/npu_software_stack_arch.svg)

**图 5-1：Edge-AI NPU 全栈软件架构图（NPU 侧离线编译栈 + Host CPU 侧运行时调度栈）**

**表 5-3：编译器 6 大 Pass 全链路职责与硬件痛点承接关系**

| Pass | 名称与归属席位 | 输入 → 输出 | 核心职责 | 承接的硬件微架构减法 |
| :---: | :--- | :--- | :--- | :--- |
| **Pass 1** | **图导入与无环子图切分**（`3.2a`） | ONNX/LLM → `GraphIR` | 常量折叠、形状推导与 Union-Find 最大无环聚合（按硬件能力切分，不按 L1 切碎） | 把 Host CPU 握手压到 1–3 次（`<2.5%` 延迟开销） |
| **Pass 2** | **算子融合与量化定标**（`3.2a`） | `GraphIR` → 量化融合 `GraphIR` | `Conv/Linear+Bias+Quant+Act+Res` 融合、PTQ 校准（视觉 INT8 `<1.0%` 掉点；LLM W4A8 PPL `<0.3`） | 喂饱 `PPU_STORE` 单遍融合流水 |
| **Pass 3** | **Roofline 分块与 L1/DDR 规划**（`3.2b`） | `GraphIR` → `ScheduleIR` | Roofline 选 `(M_t, K_t, N_t)`、L1 级联零 DDR 往返与 Hillclimb 静态 Arena 生命周期规划 | 彻底替代硬件 Cache，运行时 `0 malloc` |
| **Pass 4** | **权重分形重排与循环/`@AGU` 分配**（`3.2b`） | `ScheduleIR` → 物理布局 `ScheduleIR` | 权重离线重排为 `16×8×16` 分形布局；嵌套循环映射 4 级 HW Loop + `@AGU0..7` 乒乓 | 彻底消化无核内 SU 限制 |
| **Pass 5** | **微核展开、5 管道同步与死锁门禁**（`3.2c`） | `ScheduleIR` → `MachineIR` | 调用算子库（`3.1`）展开微核；插 `SET/WAIT_EVENT` 并静态核查 `#SET==#WAIT`、令牌 `≤15`、无环死锁 | 彻底替代硬件全乱序计分板 |
| **Pass 6** | **Shadow CSR 消冗与 `.npub` 打包**（`3.2c`） | `MachineIR` → `.npub` | 消除冗余 `CFG_SETI`，按 SSOT 自动派生编码器打包 128B Header/Tables + 机器码 + 权重 | 保证软硬二进制 100% 零漂移 |

### 5.4 冻结交付四：Roofline 屋顶模型、模块级 kGE 预算与跨迭代 PPA 闭环

由屋顶模型（Roofline Model）：

$$P_{\text{eff}} = \min\Big(P_{\text{peak}} \times \eta_{\mu\text{arch}},\;\; I_{\text{off-chip}} \times B_{\text{eff}}\Big)$$

硬件峰值拐点为 **4T: `128 Ops/B`，20T: `205 Ops/B`**；按稳态有效率 $\eta \approx 64\%$ 计算，有效微架构拐点为 **4T: `~82 Ops/B`，20T: `~131 Ops/B`**：

![图 5-2：Gen-1（4T）与 Gen-2（20T）屋顶模型及典型端侧负载有效算力落点](assets/npu_roofline_4t_20t.svg)

**图 5-2：Gen-1（4T）与 Gen-2（20T）屋顶模型及典型端侧负载有效算力落点**

**表 5-4：典型端侧网络算法在 4T（32 GB/s 有效）与 20T（100 GB/s 有效）上的纯 NPU 有效算力与 MFU 评估**

| 典型网络 / 阶段 | 片外算术强度（4T 无 L2 vs 20T 含 L2） | 瓶颈属性 | Gen-1（4T）纯 NPU 有效算力 | Gen-2（20T）纯 NPU 有效算力 | 决定实测体验的硬件杠杆 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **LLM Decode (`M=1`, W4A8)** *(Ctx 512–1024, GQA, g=128)* | **~3.5–3.8 Ops/B** *(4K 降至 <3.0)* | 极度带宽受限 | **~0.12 TOPS**（~3%）；3B ≈ 18–20 tok/s | **~0.36–0.38 TOPS**（~1.9%）；10B ≈ 18–19 tok/s | **W4A8 随路解包** + `AXI Outstanding=16` |
| **轻量 DW-CNN（MobileNetV2）** | **~30–60 Ops/B** | **计算侧阿姆达尔瓶颈** | **~0.5–0.8 TOPS**（12–20%） | **~2.5–3.8 TOPS**（12–19%） | 若主打轻量 DW 须评估 MXU 对角 DW 旁路 |
| **标准视觉 CNN（YOLOv8s, 28.6G）** | **4T: ~120–160 · 20T: ~180–260** | 算力受限 | **~2.2–2.8 TOPS**（55–68%）；纯 NPU ≈ 77–95 fps | **~10.5–13.5 TOPS**（51–66%）；多路高清实时 | **L1 256–512 KB 双缓冲** + `PPU` 融合 + 20T Shared L2 |
| **LLM Prefill (`Seq=512`) / ViT** | **4T: ~280–400 · 20T: ~550–800** | 算力受限 | **~2.2–2.6 TOPS**（55–64%）；3B 512t ≈ 1.2–1.4 s | **~11.5–13.5 TOPS**（56–66%）；10B 512t ≈ 0.8–0.9 s | **20T Shared L2 广播 NoC** + 独立 Vector/SFU |

- **Roofline 决策反转边界（Flip Condition）**：若 Gen-1 因极低 BOM 被迫退回 **32-bit LPDDR4X（有效带宽仅 `~13–15 GB/s`，拐点右移至 `~280 Ops/B`）**，W4 稠密权重无损压缩率仅 `1.05×–1.15×` 无法弥补 `2×` 带宽缺口，应直接下调至 2T SKU 或转向 1.5B/2B 模型。

> 门数口径为标准 2-input NAND 等效门（纯组合/时序逻辑，不含 SRAM 宏单元；按 12nm/28nm 标准单元库估算），作为芯片团队 Yosys 综合的硬天花板（与 [芯片总设计表 5-1](chip_design_master.md#52-4t-满血版-yosys-071-asic-ppa-与逻辑深度闭环实测) 100% 一致）：

**表 5-5：Gen-1 4T 模块级逻辑门数（kGE）与片上 SRAM 预算拆解表（冻结基线）**

| 模块名称 | 标称预算（kGE） | 允许区间（kGE） | SRAM 宏容量（KB） | 第一性原理门数估算依据 |
| :--- | :---: | :---: | :---: | :--- |
| **`Global CSU` + `Core Frontend`** | **160** | `140–180` | `InstBuf 4 + RF 1` | AXI4-Lite MMIO、48b Shadow CSR 快照、4 级 HW Loop、`@AGU0..7`、5 管道 FIFO、16×4b Scoreboard |
| **`TMA_LD & TMA_ST`** | **275** | `240–310` | `AXI/Im2Col FIFO` | 双 256b AXI4 Master（`Outstanding=16`）、4KB 拆包对齐、随路 Im2Col 无除法坐标机、Resize 与 L1 转置 |
| **`MXU`（`16×8×16` + W4A8）** | **1,400** | `1,250–1,550` | `IBUF 2×2 + ACC 32` | 2,048 INT8 MAC 阵列（~1,050 kGE）+ W4A8 反量化与 `gemv_fold`（~220 kGE）+ 双体 `ACC` 512b 仲裁（~130 kGE） |
| **`PPU` + `Vector/SFU`（16-lane）** | **450** | `380–520` | `LUT_SRAM 4` | `PPU` 3 级融合流水（~130 kGE）+ 16-lane `Vector ALU`（~170 kGE）+ FP32 Reduce 与 SFU 引擎（~150 kGE） |
| **`L1 Crossbar` + `soc_top`** | **250** | `210–290` | `L1 256` | 16-Bank × 5 管道 Crossbar 仲裁与反压、时钟门控、复位同步及 AXI 异步 FIFO |
| **Gen-1 4T 单核总计** | **2,535 kGE** | **2.22–2.85 MGE** | **301 KB（精确）** | 纯逻辑预算严格落在 `2.20–2.85 MGE` 目标带内，目标主频 **1.0 GHz** |

**表 5-6：Iter-1 ~ Iter-3 跨迭代 PPA 实测差距复盘与优化派单台账（`1.4 PPA 守护者` 与 PM 每轮强制回填）**

| 迭代节点 | 评测负载 | CA 预测 vs. RTL 误差 | 实测 PPA（面积 / MFU / 带宽 / 主频功耗） | 与目标差距（Delta） | 根因定位与下轮优化单 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`Iter-1`（P1 `G2-Sim` v1.6 实测）** | 7 微基准 + 5 `.onnx → .npub` MLP × `K0=8/2`（24 点） | **24/24 `<15%`**（均值 **`3.08%`**，最大 **`9.08%`**） | • **面积（Yosys 4T `K0=8`）**：`2,712,194` 原语 ≈ **`~1,821 kGE`**（`71.8%`，`0 $_DLATCH`）；**`20×$mem_v2 = 293 KB`**（差 `+8 KB` P2 宏）<br>• **深度（`ltp -noff`）**：`mac_pe = 37/62`、`mxu_top = 57/62`（较旧 `119` 降 `-52.1%`）；`tma_top = 248`<br>• **性能（Verilator `K0=8`）**：`mlp_64x192x192` **`21,056` 拍**，AXI 有效带宽 `5.9–7.6 GB/s`，L1 冲突 **`0.00%`** | 面积余量充裕（留 `~714 kGE`），MXU 深度已清零；性能距 4T 满血目标（`5,473` 拍 / MFU `42.10%`）仍有 **`2.93×–3.85×`** 缺口 | 根因：Iter-1 四引擎为功能优先串行 FSM 且 `K_t>128` 触发 `IBUF_A` 慢模式；已派发 **`OPT-I2-01..06`** + **`OPT-I2-L1-XBG`**（见 [Iter-1 校准报告](../verif/ca_model/iter1_ca_calibration_report.md)） |
| **`Iter-2A`（底座流水化 + YOLOv8s）** | Phase 2A-1 + YOLOv8s / ResNet-18 | `目标 <15%` | `待 Phase 2A-1/2A-2 实测回填` | `目标 MFU ≥55% / 冲突 <5%` | 先落地 `OPT-I2-01..05` 再叠视觉通路 |
| **`Iter-2B`（LLM + 4T PPA 闭环）** | Qwen2.5-3B（Prefill/Decode） | `目标 <15%` | `待实测回填（补齐 OpenSTA 主频与功耗）` | `目标 3B Decode ≥15 tok/s` | `含 OPT-01 PPU→VEC 旁路实测裁决` |
| **`Iter-3A/3B`（KV260 终验 + 20T）** | 3B 实板 + 10B 4 核 TP4 | `目标 <15%` | `待实测回填（KV260 150–200 MHz WNS≥0）` | `目标 4 核线性扩展` | `Gen-2 演进输入` |

---

## 第六章（Level 2）：设计边界、Known Limitations、`HW→SW` 爆炸半径与治理/来源附录

### 6.1 设计边界、显式取舍与当前已知局限（Known Limitations & Non-Goals）
1. **刻意不做项（Non-Goals）**：Gen-1 不设核内通用标量 CPU、不做硬件 Cache 一致性、不设独立卷积阵列（DWConv 走 `VEC_FMA`），也不支持动态条件跳转（`BEQ/JMP`）——上述全部由离线确定性编译器与图末 Host Fallback 承担。
2. **当前已知架构与性能短板**：
   - **轻量 DW-CNN 阿姆达尔长尾**：MobileNetV2 类重度 DWConv 网络在 `16-Lane VEC_FMA` 下 MFU 仅 `12%–20%`，若后续产品明确主打此类网络须在 Gen-2 评估 MXU 对角 DW 旁路。
   - **细粒度动态路由 MoE**：当前无 SU 控制面仅适合稠密 LLM 与粗粒度静态路由；若 Gen-3 转向每层动态路由 MoE，需在 `Global CSU` 引入轻量标量路由单元或硬件 Gather/Top-K 增强。
   - **新精度与压缩雷达项**：MXFP8 / Q19、硬件权重无损压缩与 `L1 512 KB` 面积 ROI 列入架构双轨雷达（仅在 Iter Gate 经 `1.4` PPA 门禁统一评审，不打断 Gen-1 主线）。

### 6.2 `HW→SW` 耦合与爆炸半径速查（对照 `docs/project_plan.md` 表 2-2）

**表 6-1：架构级硬件变更对全栈软件与验证的爆炸半径等级速查**

| 爆炸半径等级 | 典型架构 / 微架构变更 | 软件与验证受影响范围 | 门禁要求 |
| :---: | :--- | :--- | :--- |
| **`L0`（纯 SSOT 零代码改动）** | `PHYS_K0=2/4/8` 折叠、AXI 位宽 `256b/128b`、内部不改语义的缓冲扩缩 | **0 行编译器/Runtime/Kernel 代码改动**，`.npub` 二进制 100% 通用 | 同步更新 `npu_sku_params.jsonc` + `1.4 CA` |
| **`L1`（局部代价模型 / 单算子）** | 引擎流水深变化（如 `mac_pe D_pipe=3`）、`PPU/TMA` 拍数提升、L1 容量切换 `256→512 KB` | `1.4 CA` + `3.2b cost_model` + `4.1 DV` 周期基线同步；指令编码不变 | 四方联动同步（`2.1 → 1.4 → 3.2b → 4.1`） |
| **`L2`（跨全栈高爆炸半径）** | 新增/修改 ISA Opcode、改变 `PPU` 融合语义、改变 `dtype[3:0]` 数值微规范或 `.npub` ABI | `arch/configs/` + `2.1 RTL` + `3.1/3.2/3.3` + `4.1–4.4` 全栈联动 | 必须走 `G1.5 ECO` 正式评审与三轴版本校验 |

### 6.3 架构团队 4 席治理归属与持续演进雷达

**表 6-2：架构团队 4 个专职席位权责归属与持续演进雷达入口**

| 席位 | 核心职责与唯一签核权 | 专项详设与持续追踪雷达 |
| :--- | :--- | :--- |
| **`1.1 AI 算法分析师`** | 目标负载画像、量化精度红线（视觉 `<1.0%`、W4A8 PPL `<0.3`）、前沿模型（MoE/VLM/语音/MXFP8）瓶颈预研 | [algo_to_arch_optimization.md](algo_to_arch_optimization.md)（`ALGO-01..04`） |
| **`1.2 芯片微架构 & ISA 架构师`** | 顶层与 4 子系统微架构、表 5-1 规格总表、39 条 `ISA v1.0` 与 `arch/configs/` 硬件 `SSOT` 唯一签核；友商芯片竞分 | [npu_isa_v1.md](../arch/specs/npu_isa_v1.md)（`COMP-HW-01..03`） |
| **`1.3 软件与编译器架构师`** | `.npub` / `GraphIR` / `ScheduleIR` / `TileSpec` / `NpuHal` / Runtime C API 唯一签核；编译与驱动生态竞分 | [3. 软件与编译器设计](software_design_master.md)（`COMP-SW-01..03`） |
| **`1.4 PPA 量化守护者`** | Roofline、模块级 `2,535 kGE / 301 KB` 预算、周期精确 **`CA Model`**（`<15%` 门禁）与跨迭代 PPA 闭环 | [CA Model LLD](../verif/ca_model/p1_ca_model_lld.md) · [Iter-1 校准报告](../verif/ca_model/iter1_ca_calibration_report.md) |

### 6.4 附录：竞品与行业参考原始资料来源

**表 6-3：厂商官方硬件文档、总线协议与学术参考原始来源**

| 竞品 / 领域 | 对应核验内容 | 官方 / 学术原始资料来源 |
| :--- | :--- | :--- |
| **华为昇腾 Da Vinci** | Cube/Vector/Scalar 独立单元、5 专池与 910B AIC/AIV 拆分实测 | • [Huawei Ascend C Official Guide: Hardware Implementation](https://www.hiascend.com/en-sg/document/detail/en/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html)<br>• [Parallel Scan on Ascend AI Accelerators (arXiv 2505.15112)](https://arxiv.org/html/2505.15112v1) |
| **Arm Ethos-U85** | 128–2048 MAC、无 SU Command Stream、核内极小 SRAM 与 128b AXI | • [Arm Ethos-U85 Official Product Page](https://www.arm.com/products/silicon-ip-cpu/ethos/ethos-u85)<br>• [Arm AI Model Optimizer — Supported Devices](https://developer.arm.com/dev-docs/arm-ai-model-optimizer/supported-models-devices/supported-devices/) |
| **高通 Hexagon HTP** | IMT VLIW 标量 + HVX + HMX、统一多 Bank VTCM Scratchpad | • [Qualcomm QAIRT SDK — HTP Backend](https://docs.qualcomm.com/doc/80-63442-10/topic/htp_backend.html)<br>• [Qualcomm QAIRT SDK — HTP VTCM Sharing](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_vtcm_sharing.html) |
| **Intel NPU4（Lunar Lake）** | 48 TOPS NPU4、固件 MCU 总控与 6× 同构 NCE Tile | [Intel Official Support: Overview of Lunar Lake (NPU4)](https://www.intel.com/content/www/us/en/support/articles/000099574/processors/intel-core-ultra-processors.html) |
| **Apple ANE** | 16 核 38 TOPS（M4）、静态图执行与片上驻留原则 | • [Apple ML Research: Deploying Transformers on the ANE](https://machinelearning.apple.com/research/neural-engine-transformers)<br>• [Apple Newsroom: Apple introduces M4 chip](https://www.apple.com/newsroom/2024/05/apple-introduces-m4-chip/) |
| **NVIDIA NVDLA & UC Berkeley Gemmini** | 配置解耦、脉动阵列生成器与双 Bank Accumulator | • [NVIDIA NVDLA Primer](https://nvdla.org/primer.html) · [NVDLA GitHub](https://github.com/nvdla)<br>• [UC Berkeley Gemmini GitHub (`ucb-bar/gemmini`)](https://github.com/ucb-bar/gemmini) |
| **总线协议、Roofline 与基准模型** | AXI4、LPDDR5/5X、Roofline 数学定义与 YOLOv8s/Qwen2.5/AWQ | Arm AMBA AXI `IHI 0022E`；JEDEC `JESD209-4B/5B`；Williams et al., *Roofline*, CACM 2009；AWQ (MLSys 2024) / GPTQ (ICLR 2023) |
