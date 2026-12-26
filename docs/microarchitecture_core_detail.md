# 核心微架构详设：控制面、片上存储与计算引擎

> **文档定位**：承接 [架构总览：4T→20T 顶层设计](architecture_rationale_4t_20t.md)，逐子系统展开控制面、片上存储与计算引擎的内部微架构、数据流位宽与定量核算。本篇与左侧「维度二 · 专项规范与性能建模」各文档双向互指，参数来源与周期公式可直接跳转核验。

**表 0-1：微架构子系统与维度二专项规范双向映射**

| 本篇微架构子系统 | 算法优化决策（1.1） | 参数化推导（1.2） | ISA 编码（1.3） | 周期建模（1.4） |
| :--- | :--- | :--- | :--- | :--- |
| **1.1–1.2 控制面（CSU / Frontend）** | [OPT-04 去标量核](algo_to_arch_optimization.md#opt-04global-csu-与去标量核) | [表 3-1 家族常量](chip_parameterized_spec.md#3-跨-sku-参数化规格总表) | [§2 寄存器与控制面](../arch/specs/npu_isa_v1.md#2-寄存器架构与编程模型) | [前端与事件状态机](../verif/ca_model/p1_ca_model_lld.md) |
| **2.1–2.3 存储、TMA 与集群** | [OPT-03 Im2Col / OPT-05 L1 / OPT-07 KV](algo_to_arch_optimization.md#2-架构优化决策总表) | [§2.2 AXI / §2.3 L1 推导](chip_parameterized_spec.md#22-axi4-位宽与队列深度推导) | [§4–5 TMA 指令族](../arch/specs/npu_isa_v1.md#4-全量-39-条指令速查总表) | [L1 冲突与 AXI 建模](../verif/ca_model/p1_ca_model_lld.md) |
| **3.1–3.2 MXU、IBUF 与双体 ACC** | [OPT-02 W4A8 / OPT-06 双体 ACC](algo_to_arch_optimization.md#2-架构优化决策总表) | [§2.1 分形 / §2.4 IBUF 与 ACC](chip_parameterized_spec.md#21-mxu-矩阵分形推导) | [§4–5 MXU 指令族](../arch/specs/npu_isa_v1.md#4-全量-39-条指令速查总表) | [MXU 闭式周期方程](../verif/ca_model/p1_ca_model_lld.md) |
| **3.3–3.4 PPU 与 Vector/SFU** | [OPT-01 FlashAttention 旁路取舍](algo_to_arch_optimization.md#opt-01flashattention-旁路取舍) | [§2.4 流水级数 / 表 3-1 Lane 数](chip_parameterized_spec.md#24-ibufacc-与流水级数推导) | [§4–5 PPU/VEC 指令族](../arch/specs/npu_isa_v1.md#4-全量-39-条指令速查总表) | [PPU/VEC 周期方程](../verif/ca_model/p1_ca_model_lld.md) |

## 1. 控制面与执行模型

控制面按“全芯片唯一对外总控 + 核内极轻发射前端”拆为两个独立子模块，下文按子模块逐一展开设计：

### 1.1 Global CSU 总控桥梁

1. **痛点与反例（精确 I/O）**：输入为 Host CPU 经 32-bit AXI4-Lite 写入的 `EXT_BASE[0..7]`（48-bit 物理基址表）、动态标量与 `DOORBELL`；输出为向各核分发的指令流启动信号、多核同步汇聚响应与单路中断 `irq_out`。**反例**：若图省事把控制寄存器直接塞进每个 `NPU Core` 内部，4T 单核看似少一个外壳，但演进到 Gen-2 20T（4 核）时，Host 驱动必须同时管理 4 套 MMIO、4 路中断与软件轮询同步，多核 `BARRIER` 延迟飙升且驱动被迫全面重写。
2. **业界对比与我方权衡**：NVIDIA NVDLA 采用 Host 经 CSB 逐层写 Ping-Pong 寄存器组（长图 Host 干预过频）；Intel NPU4 在核外放一颗固件 MCU（LeonNN）总控 6 个同构 Tile（验证了“外置单点总控”的优越性，但多出一套独立 MCU 固件栈）。我们吸收 Intel NPU4 的外置单点总控拓扑，但将其极简为纯硬件状态机 `1× Global CSU`（零固件栈）。
3. **我方方案与精确落盘**：无论 4T 单核还是 20T 四核，Host CPU 永远仅对接唯一 `Global CSU`（`EXT_BASE[0..7]` 合计 `48 B`，原生 48-bit 寻址打破 10B 模型 `4 GB` 墙）；多核 `BARRIER` 在 `Global CSU` 内以纯硬件 `1–2` 拍汇聚完成，驱动与 Runtime 实现跨代 100% 复用。
   - **关联专项规范**：算法取舍见 [1.1 OPT-04](algo_to_arch_optimization.md#opt-04global-csu-与去标量核)；MMIO 寄存器定义见 [1.3 ISA §2.3](../arch/specs/npu_isa_v1.md#23-global-csu-寄存器与-mmio-控制)。

### 1.2 Core Frontend 轻控制面

1. **痛点与反例（精确 I/O）**：输入为 `InstBuf` 预取的 64-bit 指令流与 `Global CSU` 注入的动态标量（如 `seq_pos`）；输出为向 5 条异步执行管道发射的 `118b–401b` 按值快照命令（`Phase 2A-1` 基线 `118b–244b`）与 `16×4b` 同步令牌。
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

3. **我方方案与精确微架构落盘**：

![图 2-3：Global CSU 与 Core Frontend 内部微架构图](assets/uarch_frontend_csu.svg)

**图 2-3：`Global CSU` 与 `Core Frontend` 内部微架构图（控制面寄存器、前端缓存容量与 5 管道快照总线位宽）**

- **4 级硬件循环栈（`32 B`）+ `@AGU0..7`（`217 B`）+ `Scalar RF S0..S255`（`1 KB`）**：支持 `LOOP_BEGIN/LOOP_END` 零气泡嵌套、循环次数绑定动态标量（`count == 0` 硬件整段跳过）与 `@AGU` 单拍步进/`pp_xor` 乒乓翻转。32 层 Transformer 单层指令压至 `~1–2 KB`（轻松装入 `4 KB InstBuf`），Host 仅注入 1 次 `seq_pos` 即脱离 CPU 独立跑完（算子内切 CPU 严格为 `0`）。
- **6-bit 分组 48-bit Shadow CSR（`102 B`）+ 按值快照 FIFO（`5×8 = 1,095 B`，`Phase 2A-1` 基线 `875 B`）+ `16×4b` 计分板（`8 B`）**：前端发射拍将依赖的 Shadow CSR 与解引用 `@AGU` 地址打包为不可变快照压入管道 FIFO（彻底根绝跨管道 WAR）；5 条异步管道靠 `SET_EVENT / WAIT_EVENT`（单事件最多 15 个在途令牌）显式保序。
- **控制面代价与架构拐点（Flip Condition）**：

**表 2-2：无核内 SU 方案的系统代价、工程缓解手段与架构拐点阈值**

| 代价维度 | 量化影响 | 工程缓解手段 | 架构拐点阈值（Flip Condition） |
| :--- | :--- | :--- | :--- |
| **指令流体积膨胀** | Loop Peeling + 尾块剥离致指令增 `~1.3×–2.5×`（单层 `~0.5–2 KB`） | 4 级硬件循环 + `@AGU` 防全展开；`4 KB InstBuf` 足够容纳 | 单层指令 `> 16 KB` 时强制维度解耦尾块 |
| **Host 协同握手延迟** | 单次 `1–5 μs`；全图卸载下 Decode 每 Token 仅握手 1 次（`<0.02%`） | 编译器 Union-Find 最大无环聚合防切碎 | 单子图 `>200 μs` 开销 `<2.5%`；`<30 μs` 飙升至 `15%–30%+` |
| **真动态控制流上限** | 无 `BEQ/JMP` 条件跳转 | 规则条件用 `VEC_CMP + VEC_SEL`；图末 Sampling/NMS 回退 CPU（`<1%–2%`） | 若 Gen-3 演进为每层动态路由的细粒度 MoE，届时评估硬件 Top-K/Gather 或 Cluster Scalar Core |

- **关联专项规范**：家族常量 `HW_LOOP_DEPTH=4` / `EVENT_SYNC_BITS=16` 见 [1.2 表 3-1](chip_parameterized_spec.md#3-跨-sku-参数化规格总表)；Shadow CSR 映射见 [1.3 ISA §3.4](../arch/specs/npu_isa_v1.md#34-6-bit-分组核内-csr-映射表)；前端单发射离散推进模型见 [1.4 CA Model](../verif/ca_model/p1_ca_model_lld.md)。

#### 1.2.1 典型指令硬件执行走查：LOOP_BEGIN + @AGU 乒乓步进 + 5 管道非阻塞派单

![Global CSU 与 Core Frontend 执行走查：LOOP_BEGIN + @AGU 乒乓步进 + 5 管道非阻塞派单](assets/uarch_exec_frontend_loop_sync.svg)

**图 2-4：典型循环指令在 InstBuf、1-cyc Decode/@AGU、5×8 Pipe Command FIFO 与 16×4b Scoreboard 中的空间快照流与逐拍流水**

以双缓冲主循环 `CFG_SETI → AGU_INIT(@AGU0/1, pp_xor=0x0400, init_l1) → LOOP_BEGIN(lvl=0, cnt=K-2) → WAIT_EVENT / TMA_LOAD_2D(dst=@AGU0) / SET_EVENT / MXU_GEMM(src0=@AGU1) / LOOP_END(agu_update_mask)` 为例（指令位域见 [1.3 ISA §5.6–§5.10](../arch/specs/npu_isa_v1.md#56-loop_begin)），前端硬件执行路径分三层咬合推进：

- **取指、单拍译码与按值快照打包**：`InstBuf`（`4 KB = 512×64b` BRAM，经 AXI `ARID=0` 预取）以 `pc_next` 零气泡顺序供指；`CFG_SETI` 单拍改写前端 48-bit `G1..G6` Shadow CSR；执行指令到达 Issue 级当拍，`@AGU0..7` 实时计算 `eff_addr = base_acc ^ (pp_phase ? pp_xor : 0)` 并将依赖的 Shadow CSR 与解引用物理地址打包成 `118b–401b` 不可变命令包（`Phase 2A-1` 基线 `118b–244b`），以 **1.0 IPC 非阻塞** 压入 `5×8` Pipe Command FIFO（合计 `1,095 B`，`Phase 2A-1` 基线 `875 B`），从电路根源消除跨管道 WAR 冒险。
- **下沉同步与零气泡回跳**：`WAIT_EVENT(dst_pipe=0..4)` 随命令流下沉至目标管道本地 FIFO 队头再核对 `16×4b` Scoreboard（单槽上限 `15`，`SET_EVENT` 退休点 `+1`、`WAIT_EVENT` 放行拍原子 `-1`），绝不在前端阻塞无关管道派单；仅当 `WAIT_EVENT(PIPE_ISSUE=7)` 等待 `VEC_REDUCE` 写回 `S4..S255` 时才在译码级暂停取指。`LOOP_END` 在同一时钟沿完成计数递减、`start_pc` 零气泡回跳、`base_acc + signed_step` 累加及 `pp_phase` 异或翻转。
- **阶段演进对比**：`Iter-1` MVP 先跑通 5 管道基本派单与单步事件握手；`Phase 2A-1` 完整激活 1.0 IPC 非阻塞派发、48-bit 全快照 FIFO 与零气泡硬件循环回跳，使多块稳态控制开销完全藏入数据通路周期之内。

---

## 2. 片上存储、访存与集群扩展

存储与访存体系包含三个独立子模块（`统一 16-Bank L1`、`TMA_LD/ST 全双工访存与 Crossbar`、`4T→20T 核外集群扩展`），逐一递归闭环：

### 2.1 统一多 Bank L1（256 KB）

1. **痛点与反例（精确 I/O）**：输入/输出为核内 5 条执行管道经 9 个主端口发起的并发片上张量读写（峰值并发 `10–12 Lines/cyc`）。
   - **反例 A（5 独立专池容量碎片死锁）**：在 `256 KB` 端侧预算下硬拆 5 个专用缓冲池，跑大卷积时向量池闲置、跑 LLM Decode 归一化时矩阵输入池空转，还凭空多出一次片内二次搬运功耗。
   - **反例 B（行宽选错导致带宽腰斩或面积失控）**：选 `64B/Line` 时，窄宽度向量（`M=1` 切片或 16 列 INT8 块）浪费 `50%` 半行带宽；选 `16B/Line` 时，同样 `256 KB` 碎成 32 个 SRAM 宏，外围译码与 Crossbar 面积激增。
2. **业界对比与我方权衡**：

![图 3-1：高通 Hexagon HTP 模块级架构图](assets/bench_qualcomm_htp.svg)

**图 3-1：高通 Hexagon HTP 模块级架构图（统一多 Bank VTCM Scratchpad 消灭专池碎片）**

我们放弃华为昇腾 910A 式 5 独立大专池，吸收高通 Hexagon HTP 统一多 Bank Scratchpad 理念，将激活、权重、中间特征与向量工作区合一为统一多 Bank `L1`（仅把流量高达 `2,048 B/cyc` 的累加器独立为双体 `ACC`）。
3. **我方方案与精确定量核算**：
   - **带宽算账（为什么是 `32B/Line × 16 Banks`）**：`16×8×16` 矩阵引擎每拍读左矩阵 `128 B`（4 Lines）+ 读右矩阵 `128 B`（4 Lines）= `8 Lines/cyc`；叠加 `TMA_LD`（1 Line）、`TMA_ST`（1 Line）、`PPU/VEC`（2 Lines），核内峰值并发 `10–12 Lines/cyc`。因此 **16 Banks × 32B/Line（4 个 `64 KB` Bank Group，峰值聚合带宽 `512 B/cyc`）** 刚好留足并发余量且无半行浪费。
   - **容量算账（为什么默认 `256 KB`、可配 `512 KB`）**：`128 KB` 下 YOLOv8s 双缓冲与 Qwen2.5-3B Prefill `Q/K/V` 分块装不下，被迫切细碎 Tile 致 DDR 重复读大幅上升；`256 KB` 刚好稳装两类代表负载的 Ping-Pong 工作集，同时把全核片上主 SRAM 锁在 **`303 KB`**（含 `Iter-2B` `V_MASK` 为 `303.5 KB`）面积甜点（20T 单核默认配 `512 KB`）。
   - **三级存储搬运的显式与隐式边界契约**：

**表 3-1：三级存储搬运的显式与隐式微架构边界契约（`DDR ↔ L1 ↔ L0`）**

| 数据流路径 | 是否需要显式指令 | 归属硬件管道 | 设计逻辑与微架构边界 |
| :--- | :---: | :---: | :--- |
| **DDR / L2 ↔ L1** | **需要**（`TMA_LD` / `TMA_ST`） | `TMA_LD` / `TMA_ST` | 外部存储延迟高（百拍级），必须由软件通过双缓冲与 `SET_EVENT/WAIT_EVENT` 显式编排预取与写回，实现搬运与计算完全重叠 |
| **L1 → L0 (`IBUF_A/B`) → 阵列** | **不需要**（硬件全自动） | `MXU` 内部预取器 | `MXU_GEMM` 操作数直接填 L1 地址，由 `MXU` 内部自动按节拍填满 `IBUF_A/B`；绝不把小容量 `IBUF` 与 `PHYS_K0` 折叠暴露进 ISA，保证 `.npub` 跨配置通用 |
| **L0 (`ACC`) → L1** | **需要**（`PPU_STORE` / `ACC_RESCALE`） | `PPU` | `ACC` 需跨多轮 K 维迭代持续累加，且出站前需单遍融合 Bias/量化/激活/残差，故必须由软件在 K 循环结束时显式触发写回 L1 |

- **关联专项规范**：L1 容量与 Bank 分区推导见 [1.2 §2.3](chip_parameterized_spec.md#23-l1-容量与-bank-分区推导)；统一地址空间（`L1_LINE_BYTES=32`）见 [1.3 ISA §2.2](../arch/specs/npu_isa_v1.md#22-统一-16-bit-片上地址空间)；统一池取舍见 [1.1 OPT-05](algo_to_arch_optimization.md#2-架构优化决策总表)。

### 2.2 TMA 全双工访存与 L1 Crossbar

1. **痛点与反例（精确 I/O）**：片外侧为双 `256b`（KV260 `128b`）48-bit 寻址 AXI4 Master（`Outstanding=16`），核内侧对接 16-Bank L1 的 9 主端口 Crossbar。**反例**：① 单向半双工 DMA 会让权重加载与结果写回互相卡死；② 端侧特征图常出现非 32B 对齐地址或跨 AXI 4KB 页界，硬件不做拆包与字节拼接会直接挂死 ZynqMP PS 总线；③ 为视觉 Conv2D 单独做一套卷积阵列会浪费 `15%–25%` 面积死硅。
2. **业界对比与我方权衡**：吸收昇腾双通道异步搬运与 Arm 多路 AXI4 突发设计，同时舍弃独立卷积硬件引擎，将 Conv2D 滑窗展开下沉到读通路 `TMA_LOAD_IM2COL`（额外面积仅 `~0.2%–4%`）。
3. **我方方案与精确微架构落盘**：

![图 3-2：TMA_LD/ST 全双工访存引擎与 16-Bank L1 Crossbar 内部微架构图](assets/uarch_tma_l1xbar.svg)

**图 3-2：`TMA_LD/ST` 全双工访存引擎与 `16-Bank L1 Crossbar` 内部微架构图（AXI4 / L1 数据流位宽与 4-BG 容量分配）**

- `TMA_LD` 与 `TMA_ST` 完全独立全双工并发，各自配备 `64 B`（2 Lines）移位拼接缓冲与硬件 4KB 边界拆包器，支持 1B 非对齐地址与随路 `Im2Col / Resize / KV_APPEND`。
- **`Phase 2A-2` 视觉搬运与 `LUT_SRAM` 写通路边界**：为支撑端侧视觉 CNN 的卷积滑窗、空间上采样与非线性查表装载，且不新增专用卷积阵列也不破坏已收敛的 `l1_xbar` 9 端口拓扑，本阶段在 `TMA_LD` 侧增量闭合三条轻量通路：
  - **`TMA_LOAD_IM2COL`**：内置无除法 `(oh, ow)` 滚动坐标机（从 `oh_start + SRC0` 与 `ow_start` 步进，遇 `ow + 1 == out_w` 折行进位），复用 `CSR_TMA_LD_STRIDE[47:16]` 作为输入特征图相对 `EXT_BASE` 的 32-bit 偏移 `fmap_ext_off32`；越界坐标按 `pad_en = 1` 填 `pad_val`（覆盖非对称 `act_zp` 与 `MaxPool2d -128`），输出端支持 `out_layout = 0`（MXU 行主序 32 B 对齐零转置直喂）与 `out_layout = 1`（Flat 逐核抽头平铺 `[kh*kw, out_pix_cnt, ic_tile_bytes]` 直喂 `DWConv / MaxPool2d`），非法参数与 `L1 OOB` 在发起任何 AXI/L1 事务前拦截并保持零脏写（精确位域见 [1.3 ISA §5.14](../arch/specs/npu_isa_v1.md#514-tma_load_im2col)）。
  - **`TMA_RESIZE`**：挂接于 `TMA_LD`（`Pipe 0`）与 `TMA_ST` 并发执行片上 `L1 → L1` 插值。痛点在于若为读口向 `l1_xbar` 增扩第 10 主端口会放大交叉开关仲裁多路器并冲击已收敛的 `l1_xbar ltp = 79`，且单拍组合除法求步长会拉爆时序；因此锁定在 **`tma_top` 内与 `TMA_ST` 共享现有 `Port M1`（2:1 轮询仲裁，零改动 9 口拓扑）**、写口复用 `Port M0`（入口两颗 17-bit 比较器拦截 `l1_src / l1_dst` 重叠报 `IRQ_ILLEGAL_INSN`），每块入口改由**多拍迭代恢复除法器（`16–32` 拍，`m == 0` 二次幂单拍直出，严禁组合除法器）**计算 `Q16.16` 倒数步长 $\text{step\_q16} = \lceil 2^{16}/\text{scale} \rceil$ 并以 `signed [47:0]`（`Q31.16`）滚动坐标，`mode = 0 (Nearest)` 以 `32 B Line` 透明搬运覆盖 `YOLOv8s` 2× 上采样，`mode = 1 (Bilinear)` 以 `Q0.8` 权重加权并复用对称 `RNE` 右移 16 位；非法 `scale` 或越界当拍拦截零脏写（见 [1.3 ISA §5.15](../arch/specs/npu_isa_v1.md#515-tma_resize)）。
  - **`TMA_LOAD_2D → LUT_SRAM` 直写通路**：鉴于 `LUT_SRAM` 仅由 `TMA_LD` 低频预载、由 `VEC_SFU` 只读消费，若挂入 `l1_xbar` 会徒增交叉开关端口开销并与主存储访存争抢带宽，故采用独立 `256b/cyc` 旁路直写口免占 Xbar。当 `DST` 落于 `0xE000–0xE07F`（`4 KB` = `8 Banks × 16 Lines`）时直写 `LUT_SRAM`（越过 `0xE07F` 触发 `IRQ_L1_OOB`），命中活跃 Bank 时同步置位 `VEC_SFU` 256 B 暂存缓冲失效标记，软件以 `TMA_LD → SET_EVENT → WAIT_EVENT(VEC) → VEC_SFU` 保序。
- `L1 Crossbar` 将 `256 KB` 分为 4 个 `64 KB` Bank Group（`BG0..BG3`），每 BG 并发供给 `1024b (4×32B Line, 128 B/cyc)`，配合编译器 Bank 分区规划，实现 `MXU` 双边满速读取、`TMA` 预取/写回与 `PPU/VEC` 零冲突并行。
- **关联专项规范**：AXI4 位宽/Burst/`Outstanding=16` 的 Little's Law 推导见 [1.2 §2.2](chip_parameterized_spec.md#22-axi4-位宽与队列深度推导)；隐式 `Im2Col` 与 `KV_APPEND` 决策见 [1.1 OPT-03 / OPT-07](algo_to_arch_optimization.md#2-架构优化决策总表)；AXI4 4KB 拆包与 4-BG 冲突建模见 [1.4 CA Model](../verif/ca_model/p1_ca_model_lld.md)。

#### 2.2.1 典型指令硬件执行走查：TMA_LOAD_2D ‖ TMA_STORE_2D 全双工拆包与 4-BG 并发仲裁

![TMA 与 16-Bank L1 Crossbar 执行走查：TMA_LOAD_2D ‖ TMA_STORE_2D 全双工拆包与 4-BG 仲裁](assets/uarch_exec_tma_l1xbar.svg)

**图 3-3：TMA 全双工 4KB 页边界拆分、64 B 移位对齐与 WSTRB 掩码、BRESP 排空栅栏及 MXU 4-Line 原子组读并发时序**

当 `TMA_LOAD_2D`（`Pipe 0`，搬入下一块激活/权重）与 `TMA_STORE_2D`（`Pipe 1`，写回上一块输出）以及核内 `MXU` 读取同拍并发执行时（指令编码见 [1.3 ISA §5.13 / §5.17](../arch/specs/npu_isa_v1.md#513-tma_load_2d)），访存与片上互连按以下空间切分与流水机制协同：

- **全双工拆包对齐与写确认栅栏**：`TMA_LOAD_2D` 硬件地址拆包器自动在 AXI4 `4 KB` 页边界切分长突发，经 `256b` AXI4 `AR/R` 读通道（KV260 为 `128b`）流入 `64 B ld_stage_q` 双行移位拼接桶，对任意 `1 B` 非对齐外部源地址做字节重排并在行尾自动补齐 `CSR_TMA_LD_SHAPE.pad_val`（非对称量化 `act_zp`），随后经 `Port M0` 写入 `BG0/BG1`；与此同时，`TMA_STORE_2D` 经 `Port M1` 从 `BG2` 读出结果进入 `64 B st_stage_q`，按首尾有效字节生成精确 `WSTRB` 掩码发往 `AW/W` 写通道，并严格等待该命令关联的**全部 `BRESP` 排空**后才置位退休 `SET_EVENT`，根治 DDR 跨层写后读抢跑。
- **4-BG 竖条子体组读与 9×16 无阻塞并发**：`256 KB L1` 物理划分为 `4 个 BG × 4 个竖条形单口 6T SRAM Sub-Bank 0..3`（每子体宽 `32 B = 1 Line`、深 `512 rows = 16 KB`）。当 `MXU Port M3/M4` 对 `BG0/BG1` 发起 `4-Line = 1024b = 128 B/cyc` 原子组读时，4 个相邻子体同拍各吐出 1 行拼满 `128 B`，与操作异组 `BG2/BG3` 的 `TMA M0/M1`、`PPU M5/M6` 或 `VEC M7/M8` 实现 100% 零停顿物理并行。
- **阶段演进对比**：`Iter-1` MVP 采用单在途突发顺序握手（实测约 `2.13 cyc/beat`）；`Phase 2A-1 OPT-I2-01/03` 升级为 `16-Outstanding` 深流水（逼近 `1.05 cyc/beat` 线速，彻底掩盖 `ltp ≤ 120 cyc` 的 DDR 往返延迟）。

### 2.3 4T→20T 核外集群扩展

1. **痛点与反例**：从 Gen-1（4T）演进到 Gen-2（20T，10B LLM + 多路 ViT）时，若把单核硬放大 5× 到 `10,240` MAC，物理布线拥塞、时序崩塌且小算子利用率雪崩；若简单并排 4 核直连 DDR 而不加核外共享缓存，4 核在 Prefill/TP4 下会重复读取 4 遍相同激活/权重，立即超出 LPDDR5X 带宽。
2. **业界对比与我方权衡**：

![图 3-4：Intel NPU4 模块级架构图](assets/bench_intel_npu4.svg)

**图 3-4：Intel NPU4 模块级架构图（外置单点总控 + 同构多 Tile 集群扩展）**

**表 3-2：4T → 20T 三种架构演进方案对比与最终选型**

| 方案 | 架构形态 | 优点 | 致命缺陷 | 结论 |
| :--- | :--- | :--- | :--- | :---: |
| **方案 A：单核硬放大** | 20T 硬放大 5× 到 10K MAC 单核 | 编程模型单核 | 时序/布线爆炸、小算子利用率雪崩 | **否决** |
| **方案 B：两套独立架构** | 4T 与 20T 分开设计 | 局部微调自由 | RTL/验证/ISA/编译器成本全翻倍 | **否决** |
| **方案 C：核内 100% 复制 + 核外 4 项升级** | 同一 `Global CSU` + 同一 `NPU Core`；20T 补齐 `Shared L2 (2–4 MB)` + 广播 NoC + 128b DDR + TP4/DP4 | 核内 RTL / ISA / 驱动 / 后端 100% 复用 | Gen-1 需提前预留 48-bit 基址与 `BARRIER` | **采纳** |

3. **我方方案落盘**：Gen-1 预先锁定 **48-bit 基址 + 多核 `BARRIER` 端口 + 标准 AXI4 + 两级软件编译** 4 项前瞻契约；Gen-2 直接复制 4 份同构 `NPU Core`，核外补齐 `2–4 MB` 8-Bank `Shared L2` + 读合并/权重广播 NoC + 128-bit LPDDR5X（有效 `~100 GB/s`），支撑 10B LLM `TP4` 与多路视觉 `DP4`（拓扑见 [架构总览 §2.1](architecture_rationale_4t_20t.md#21-核心架构方案)）。
   - **关联专项规范**：Gen-1 (`NUM_NPU_CORES=1`) 与 Gen-2 (`NUM_NPU_CORES=4`, `SHARED_L2_KB=2048~4096`) 参数矩阵见 [1.2 表 3-1](chip_parameterized_spec.md#3-跨-sku-参数化规格总表)。

---

## 3. 计算引擎、双体 ACC 与后处理

本章涵盖核内四大核心计算与后处理子模块（`MXU + IBUF_A/B`、`双体 ACC`、`PPU`、`Vector ALU + Reduce/SFU`），下文按子模块逐一展开设计：

### 3.1 MXU 矩阵引擎与 IBUF

1. **痛点与反例（精确 I/O）**：输入为 L1 `Port M3 / M4` 每拍各送入的 `1024b (4×32B Line, 128 B/cyc)`；输出为以 `8,192b/cyc (1 KB/cyc)` 原地累加至双热寄存器 `acc_reg0/1` 的高宽口乘加结果。
   - **反例 A（阵列三维形状选错）**：同样 `2,048` INT8 MAC，若做成 **`32×2×32`**，端侧小通道 CNN 与 LLM `M=1` Decode 边界 Padding 浪费极其严重，且单块 `32×32` INT32 累加器飙升至 `4 KB`（4 倍于 `16×16`）连带撑爆 `ACC` 与 `PPU`；若做成 **`8×32×8`**，每拍双边读带宽翻倍至 `512 B/cyc`，直接超出 L1 Crossbar。
   - **反例 B（LLM `M=1` Decode 利用率崩塌）**：无折叠机制时，`M=1` 仅点亮 `16×16` 阵列的 1 行，有效算力利用率跌至 **`6.25%`（1/16）**。
   - **反例 C（无 L0 输入缓冲遇 Bank Conflict 直接饿死阵列）**：L1 Crossbar 偶发 3–6 拍 Bank 冲突或入口做 W4A8 解包/错拍时，若 `MXU` 直连 L1 无吸收缓冲，整颗 `2,048` MAC 阵列立刻停摆出气泡。
2. **业界对比与我方权衡**：昇腾配超大私有 `L0A/L0B (64 KB)`（在 4T 核里过重且需显式 `MTE1` 二次搬运）；Arm Ethos-U85 走纯整数宏阵列（缺 W4A8 随路分组浮点 Scale 反量化）。我们采取“**紧凑硬件透明 `IBUF_A/B` + 入口随路 W4A8 解包 + 原生 `gemv_fold_en` 折叠**”三合一方案，零额外 ISA 指令且不占 ISA 地址空间。
3. **我方方案与精确定量核算**：

![图 4-1：MXU 3D 分形矩阵引擎与双体 32 KB ACC 内部微架构图](assets/uarch_mxu_datapath.svg)

**图 4-1：`MXU` 3D 分形矩阵引擎与双体 `32 KB ACC` 内部微架构图（L1→L0→MAC→ACC 全链路位宽与各级缓冲容量）**

- **为什么拍板 `M0×K0×N0 = 16×8×16`（INT8 `2,048` MAC）**：① `M0=16, N0=16` 完美对齐主流 CNN 通道数（16/32/64）与 Transformer `head_dim=64/128`；② 双边读带宽 `128 + 128 = 256 B/cyc`（8 Lines/cyc）与 16-Bank L1 严丝合缝；③ `K0=8` 整除 W4A8 分组大小（`g=32/64/128`），在 LLM Decode `M=1` 时开启 `gemv_fold_en=1` 直接折叠为 `1×128×16` 吃满 2,048 MAC；④ KV260 上板通过 `PHYS_K0=2/4` 透明时分折叠，`.npub` 零修改通用。
- **为什么 `IBUF_A` 与 `IBUF_B` 采用非对称容量（`4 KB` vs. `2 KB`）**：
  - **激活缓冲 `IBUF_A = 4 KB`（`8 × 32×128b` `1R1W` 斜向交错同步宏 + `64 B` 偶行配对缓冲）**：激活 `A` 在 L1 中按行主序存放以直接承接前层 `PPU / VEC / TMA` 连续写出。当内积维 `K_t > 64 B` 时，相邻行的同一 `64 B` 切片不连续，`Port M3` 每拍仅能读取 1 行 `64 B`，填满一个 `1 KB` 切片需 `16` 拍，慢于 `GEN1_4T` 的 `8` 拍计算速度；同时 `MXU` 外层沿输出列块 `n0 → n1 → ...` 迭代，需要把同一行条的 `A` 跨列多次复用。`4 KB` 容量可一次常驻 **4 个 `64 B` K-切片（覆盖 `K_t <= 256` 零驱逐）**，让后续列块 100% 命中片上零重填（详见 [§5.3 专题复盘](#53-专题复盘ibuf_a-从-2-kb-扩容至-4-kb-的因果分析与工程留痕)）。
  - **权重缓冲 `IBUF_B = 2 KB`（`2 × 1 KB` 乒乓，Iter-2B 叠加入口随路 W4A8 解包）**：权重 `B` 由离线编译器预先重排为 `16×8×16` 6D 分形连续布局，`Port M4` 每拍全速直读 `128 B/cyc` 且流过即弃，无需跨列长期驻留或行列转置。单槽囤 8 拍（`8 × 128 B = 1 KB`）即可完全吸收 L1 Crossbar 3–6 拍抖动与 W4A8 解包错拍，双槽乒乓精确落于 `2 × 1 KB = 2 KB`。
  - **全核片上主 SRAM 汇总**：`IBUF_A (4 KB) + IBUF_B (2 KB)` 计 `6 KB`，叠加 `L1 (256 KB)`、`双体 ACC (32 KB)`、`InstBuf (4 KB)`、`LUT_SRAM (4 KB)` 与 `Scalar RF (1 KB)`，全核片上主 SRAM 总容量为 **`303 KB`**（含 `Iter-2B` 向量掩码 `0.5 KB V_MASK` 为 **`303.5 KB`**）。*注：各阶段实现态差异见 [§5 微架构跨迭代演进与优化轨迹](#5-微架构跨迭代演进与优化轨迹) 与 [芯片总设计](chip_design_master.md)。*
- **关联专项规范**：`M0×K0×N0 = 16×8×16` 与 `PHYS_K0` 折叠推导见 [1.2 §2.1](chip_parameterized_spec.md#21-mxu-矩阵分形推导)；IBUF 容量与 MAC 流水级数推导见 [1.2 §2.4](chip_parameterized_spec.md#24-ibufacc-与流水级数推导)；随路 W4A8 决策见 [1.1 OPT-02](algo_to_arch_optimization.md#opt-02llm-decode-随路-w4a8)。

### 3.2 双体 32 KB ACC 累加器

1. **痛点与反例（精确 I/O）**：输入为 `MXU` 热寄存器 `acc_reg0/1` 后台刷入的 `512b/cyc (64 B/cyc)` INT32/FP32 累加块；输出为异 Bank 同步供给 `PPU` 的 `512b/cyc (64 B/cyc)` 累加结果。
   - **反例 A（把累加器塞进 L1）**：`16×16` 阵列每拍读改写累加流量高达 $256 \times 4\text{ B} \times 2 = \mathbf{2,048\text{ B/cyc}}$，若走 L1 Crossbar 会瞬间锁死全核。
   - **反例 B（单 Bank 只做 `1 KB`）**：1 块 `16×16` INT32 占 `1 KB`，若单 Bank 仅 `1 KB`，搬进来的 A 行与 B 列只复用 1 次就丢，L1/DDR 带宽立即超载。
   - **反例 C（只做单 Bank 无双体乒乓）**：`16 KB` 算完后 `PPU` 按 `64 B/cyc` 排空需要 **$16\text{ KB} / 64\text{ B} = \mathbf{256\text{ 拍}}$**，无双 Bank 时 `MXU` 被迫干等 256 拍气泡。
2. **业界对比与我方权衡**：

![图 4-2：NVDLA 与 Gemmini 开源参考架构对比图](assets/bench_nvdla_gemmini.svg)

**图 4-2：NVDLA 与 Gemmini 开源参考架构对比图（双 Bank Accumulator 与随路后处理参考）**

吸收 UC Berkeley Gemmini 双 Bank Accumulator 与昇腾 `L0C` 独立累加器思想，在统一 `L1` 之外**唯一保留**双体专用 `ACC`（映射至 `0xC000 / 0xC800`）。
3. **我方方案与精确定量核算**（结构见 `图 4-1` 右侧）：
   - **双 `1 KB` 热寄存器（`acc_reg0/1`，对应 RTL `PREG + aux_reg`）的定位**：位于 `16×8×16` MAC 阵列与 `32 KB ACC SRAM` 之间的 **2-Slot 乒乓寄存器级暂存与原地累加缓冲**。其中 `PREG` 紧贴 `16×16` PE 内部以 `8,192b/cyc (1 KB/cyc)` 全带宽承接每拍原地累加，避免高频读改写直冲 SRAM；`aux_reg` 负责在后台将上一块已完成的 `1 KB` 微瓦片刷入 `ACC SRAM`（或提前预取历史累加值）。
   - **为何 `L1 → IBUF_A/B` 需 `128 B/cyc`，而 `acc_reg → ACC SRAM` 仅需 `64 B/cyc`**：
     - **输入与输出访问频次不对称（Output-Stationary 复用）**：输入端每拍都要消耗 `16×8 = 128 B`（A）与 `8×16 = 128 B`（B），低于 `128 B/cyc` 会立即饿死 2,048 MAC；而输出端 `16×16×INT32 = 1 KB` 部分和在整个 `K_t` 归约循环（`k_tiles = K_t / 8` 拍）期间始终驻留于 `PREG` 内以 `1 KB/cyc` 原地累加，仅在 `K_t` 结束时才向 `ACC SRAM` 刷出 1 次。
     - **16 拍后台刷写隐藏阈值（`K_t ≥ 128` 零气泡）**：按 `64 B/cyc`（`512-bit/cyc`，每拍 1 行 `16×INT32`）刷完 `1 KB` 耗时 **16 拍**。依托 `PREG + aux_reg` 双 `1 KB` 乒乓，当 `PREG` 计算下一块 `16×16` 微瓦片时，`aux_reg` 在后台同步排空上一块；只要 `K_t ≥ 128`（`k_tiles ≥ 16` 拍，主流 GEMM/Conv/Attention 均满足；KV260 `PHYS_K0=4/2` 时计算拍数进一步放大至 `2×/4×`），16 拍刷写延迟被 **100% 掩盖**，MAC 阵列零停顿。
     - **SRAM 物理宏 PPA 与 `PPU` 1:1 对齐**：`ACC SRAM` 物理组织为 `2 Bank × 256 × 512-bit`（单行 `64 B = 16×INT32`），与 `16-Lane PPU` 每拍读取 `64 B/cyc` 精确 `1:1` 对齐，免除宽口多路复用与跨行解包开销；若强行将 `acc_reg → ACC` 拉宽至 `128 B/cyc`（`1024-bit`）或 `1 KB/cyc`（`8192-bit`），将使 SRAM 端口与布线面积成倍膨胀，却对常规 `K_t ≥ 128` 算子无吞吐收益。
   - **单 Bank 为何定 `16 KB`**：驻留 `4×4 = 16` 块（`64×64` 大输出 Tile），让输入 A 与权重 B 各复用 **4 次**、L1 读带宽需求直降 `4×`；同时恰好严丝合缝卡住 LLM FlashAttention-2 单 Head 输出块（$B_r=32 \times \text{head\_dim}=128 \times 4\text{ B} = \mathbf{16\text{ KB}}$）。
   - **双 Bank 为何定 `2 × 16 KB = 32 KB`**：`PPU` 排空 `ACC_BANK0`（256 拍）的同时 `MXU` 立刻切到 `ACC_BANK1` 算下一大块，彻底消除写回气泡。
   - **关联专项规范**：双体 ACC 参数推导见 [1.2 §2.4](chip_parameterized_spec.md#24-ibufacc-与流水级数推导)；双缓冲取舍见 [1.1 OPT-06](algo_to_arch_optimization.md#2-架构优化决策总表)；`MXU` 闭式周期方程与 3 级 `mac_pe` (`D_pipe=3`) 见 [1.4 CA Model](../verif/ca_model/p1_ca_model_lld.md)。
4. **路线权衡：为何不做“单指令微块级 `MXU → PPU` 硬件流式排水”，而坚持“双体 `16 KB ACC` + 解耦双指令”**：
   既然硬件阵列按 `16×8×16` 拆分、单次热计算仅需 `1 KB`（`16×16×4 B`）累加空间，一个直观备选是让单条大 `MXU_GEMM` 每算完一个 `1 KB` 输出微块就直接流式推给 `PPU` 量化写回 L1，从而单条指令算完 `(64, 192, 192)` 等大输出块。本架构经第一性原理量化权衡后明确否决该路线，坚持 `MXU_GEMM` 与 `PPU_STORE` 解耦双指令配合双体 `16 KB ACC`：

**表 3-3：单指令微块级 `MXU → PPU` 硬件流式排水 vs. 双体 `16 KB ACC` + 解耦双指令权衡**

| 评估维度 | 备选方案：单指令微块级 `MXU → PPU` 流式直出 | 我方方案：双体 `16 KB ACC` + 解耦双指令 |
| :--- | :--- | :--- |
| **大 `K` 切块与在线重缩放** | 微块算完即量化截断，无法保留未收敛部分和，破坏在线重缩放 | 支持 `acc_en = 1` 跨块原地累加与 `ACC_RESCALE` 原地缩放 |
| **阵列抗反压与控制面** | 残差读、参数预载与 L1 抖动直传刹停阵列；单指令多维地址膨胀状态机 | `ACC` 吸收反压、双管道异步解耦，各自状态机极简可控 |
| **片外搬运与排空隐藏** | 单指令覆盖大输出块，但易受后处理停顿与参数重载拖累 | 拆块后 `A` 常驻零重搬（`1.00×` 理论下限），双体 `ACC` 隐藏排空 |
| **片上存储面积代价** | 仅保留热寄存器，省去 `32 KB ACC SRAM` | 付出 `2 × 16 KB` 专用 `ACC` 换取大模型与高吞吐通用性 |

   - **大 `K` 切块原地累加（`acc_en = 1`）与在线重缩放（`ACC_RESCALE`）**：当片上 L1 无法一次装下完整内积维（如 `K = 1536 / 4096`）时，前段 `K` 产出的是未收敛 INT32/FP32 部分和，严禁提前量化截断引入不可逆精度损失；FlashAttention-2 同样要求完整输出块驻留高精度 `ACC`，以便按 `exp(m_old - m_new)` 原地缩放。
   - **隔离 `PPU / L1` 反压与抑制控制面膨胀**：硬连线微块直推会使残差读取、逐通道参数加载或 L1 仲裁抖动直接反压停顿 `2,048 MAC` 阵列；同时单条大指令包办微块级量化写回须在硬件内维护多维偏置、缩放与残差地址，显著膨胀控制状态机与验证复杂度。
   - **软件拆块零额外片外流量 + 双体乒乓收益**：以 `Linear(64, 192, 192)` 为例，编译器拆为 4 条 `MXU_GEMM`（每块 `64×48×4 B = 12 KB ≤ 16 KB`），激活 `A` 常驻 `BG0` 仅搬 1 遍，总片外读流量精确等于理论下限 `50,688 B`（`12,288 B` 激活 + `36,864 B` 权重 + `1,536 B` 参数，`1.00×` 零重搬），双体 `ACC` 同时 100% 隐藏 `PPU` 排空延迟。
   - **量化反转条件（Flip Condition）**：若未来目标仅限无大 `K` 切块、无在线重缩放，且 `L1 ≤ 32 KB` 的极低面积纯 CNN 微型加速器（`≤ 256 MAC`），可切回微块级流式直出以省去 `32 KB ACC` 面积。

#### 3.2.1 典型指令硬件执行走查：单条 MXU_GEMM 空间切分、M3‖M4 并行预取与双热寄存器逐拍流水

![MXU 16×64×32 逐拍流水与双热寄存器切换示意图](assets/uarch_mxu_pipeline.svg)

**图 4-3：单条 MXU_GEMM（16×64×32, C0..C55 全 55 拍, `D_pipe=3`）空间切分、Port M3 ‖ Port M4 同拍并行预取、`PREG + aux_reg` 双热寄存器切换与 ACC_BANK0/1 乒乓落盘**

以单条 `MXU_GEMM`（如宏块 `C[16,64] = A[16,64] × B[64,64]`，图 4-3 截取前两列块 `16×64×32` `C0..C55` 放大逐拍细节；指令定义见 [1.3 ISA §5.22](../arch/specs/npu_isa_v1.md#522-mxu_gemm)，编译器视角全景见 [3.2 编译器总览图 3-2](../sw/compiler/docs/3.2_compiler_overview_lld.md)）为例，硬件内部自动完成从 L1 组读到双热寄存器排水的四层闭环：

- **四层硬件状态机与 `Port M3 ‖ Port M4` 同拍并行预取**：内部有限状态机按 `m_idx → n_idx → k_idx → sub_k`（外层固定行条 `m`、遍历输出列块 `n0 → n1 → ...`、内层沿 `k0..k7` 归约累加）推进。命令出队后在 **`C2` 同拍双路并发启动**：`Port M3` 从 `BG0` 连续 8 拍（`C2..C9`）发起 4-Line 组读，经 `C10..C11` Corner-Turning 转置锁存把 `A[16,64]`（`1 KB`）整块装入 `4 KB IBUF_A` 切片槽（置位 `a_loaded_q=1`，`K_t <= 256` 最多常驻 4 个切片，后续 `n1..n3` 列块 100% 片上复用零重读）；**同拍 `C2..C3`** `Port M4` 独立从 `BG1` 预取 6D 分形首两块权重 `B(k0, n0), B(k1, n0)` 入 `IBUF_B` Ping/Pong 双槽（架构上限 `2 KB`，`Iter-1` 实现态为 `2×128 B` 寄存器缓冲），两端口分跨异组 `BG0 ‖ BG1` 零仲裁阻塞。
- **三级脉动乘加流水与双热寄存器后台排水**：`256×mac_pe`（每 PE 含 8 路并行乘加树，流水深度 `D_pipe = 3`：`S1 AREG/BREG → S2 MREG → S3 CSA 树 + Z-Mux + PREG`）在 `k0..k7` 连续 8 拍原地累加 `16×16×INT32 (1 KB)`；末拍排空完成当拍，`PREG (1 KB)` 单拍原子快照移交后台 `aux_reg (1 KB)` 并清零无缝接算下一输出列块 `n1`，`aux_reg` 则以 `512b/cyc (64 B/cyc)` 连续 `16` 拍刷入 `ACC_BANK0 (0xC000)`（`acc_en=0` 切换地板 `16 cyc`；`acc_en=1` 读改写地板 `3 + 16 + 16 = 35 cyc`；当 `K_t ≥ 128` 即 `T_comp ≥ 16` 时刷写延迟 100% 被计算掩盖，跨宏块则与 `ACC_BANK1 (0xC800)` 交替乒乓）。
- **阶段演进对比**：`Iter-1` 基线用 `2 KB` 触发器实现 `IBUF_A`（`64×256×64` 耗时 `2,949` 拍）；**`Phase 2A-1` 已实测闭环**：经 `[CONTRACT-ECO-21C-04]` 定型为 `4 KB`（`8 × 32×128b` 斜向同步宏 + `64 B` 配对缓冲），纯逻辑净降 `-141.7 kGE`（扣 RF 宏净省 `~102–112 kGE`，全片 `~1,618.9 kGE` 较 `Iter-1` 降 `-202 kGE / -11.1%`）、`mxu_top ltp` 实测 `59 (K0=2) / 62 (K0=8)`、KV260 零 `BRAM36`（`RAM32M`）；实测 `64×256×64` 压至 **`626` 拍**（`4.71×`，`KV260_K2` `2,087` 拍）、`mlp_64x192x192_res` 压至 **`6,346` 拍**（`3.32×`，`KV260_K2` `13,551` 拍，见 [§5.3](#53-专题复盘ibuf_a-从-2-kb-扩容至-4-kb-的因果分析与工程留痕)）。

### 3.3 PPU 融合后处理流水线

1. **痛点与反例（精确 I/O）**：输入为 `ACC` 异 Bank 读出的 `512b/cyc (16×INT32/FP32)` 与 `2 KB` 参数缓冲；输出为经 Bias、量化重缩放、激活与残差加后的 `128b 半行 (16 B/cyc) + 32b WSTRB` 写回 L1 `BG2`。
   - **反例 A（非融合逐算子写回）**：若 `MXU` 算完写回 L1/DDR，再分别起指令做 Bias、Requant、ReLU、Residual Add，中间张量被反复读写 3–4 遍，带宽与功耗成倍浪费。
   - **反例 B（32-bit 定点乘缩溢出与 FlashAttention 出片重算）**：INT32 累加值乘以 32-bit 定点缩放系数若不扩展至 `INT64` 会直接溢出；若缺 `ACC_RESCALE`，FlashAttention 每块更新 `m_new` 重缩放历史输出 `O_old` 时必须把 `ACC` 倒回 L1 走 Vector 再写回。
2. **业界对比与我方权衡**：吸收华为昇腾 310P/910B 随路后处理（FixPipe）理念，紧贴 `ACC` 出口打造独立 `PPU` 管道，单遍完成所有矩阵尾融合，无需经过通用 Vector。
3. **我方方案与精确落盘**：

![图 4-4：PPU 64-bit 融合后处理流水线与 Vector ALU / SFU 内部微架构图](assets/uarch_ppu_vec.svg)

**图 4-4：`PPU` 64-bit 融合后处理流水线与 `Vector ALU / SFU` 内部微架构图（数据流位宽、参数缓冲与 `LUT_SRAM` 容量）**

- **3 级 64-bit 融合流水（`PPU_STORE`）**：结合 `2 KB` 256-Ch 参数缓冲（常驻 Bias / Per-Channel Scale / Zero-Point），单遍完成 `BiasAdd → INT64 Mul/Shift + RNE/RTZ 舍入 → 激活（ReLU/ReLU6/Clamp）→ 残差融合`，按半行 `128b + 32b WSTRB` 精确写回 L1，杜绝非对齐尾块踩脏相邻通道（超越函数如 `SiLU / GELU / HardSwish` 归属 `VEC_SFU` `4 KB LUT_SRAM`）。
- **`Phase 2A-2` `UINT8` 与 `FP16` 出站扩展边界**：定点出站（`scale_is_fp16 = 0`，`out_dtype ∈ {INT8, UINT8}`）复用同一定点五级流水，Stage 5 残差扩展严格且仅由 `CSR_PPU_ATTR.res_dtype` 决定（`0x0 → sext64`、`0x1 → zext64`），`UINT8 (0x1)` 饱和区间为 **`[0, 255]`**；`scale_is_fp16 = 1 → out_dtype = FP16 (0x8)` 走 `INT64` 偏置和 → 非融合 IEEE-754 `FP32` 乘加/激活/残差 → `FP16 (RNE/RTZ)` 出站直出反量化，通过 `Port M6` 以 **`32 B` 整行（`WSTRB = 32'hFFFF_FFFF`，`II = 1`）** 写回 L1（精确位域与公式见 [1.3 ISA §5.23](../arch/specs/npu_isa_v1.md#523-ppu_store)）。
- **原地重缩放（`ACC_RESCALE`）**：支持在不把累加结果倒回 L1 的前提下，直接对 `ACC` 内历史块做 `exp(m_old - m_new)` 原地缩放，打通 FlashAttention 零回退闭环。
- **关联专项规范**：为什么不建 `PPU → Vector` 硬连线旁路见 [1.1 OPT-01](algo_to_arch_optimization.md#opt-01flashattention-旁路取舍)；PPU 3 级流水线深度见 [1.2 §2.4](chip_parameterized_spec.md#24-ibufacc-与流水级数推导)。

#### 3.3.1 典型指令硬件执行走查：PPU_STORE 参数预载、64-bit 三级融合与半行 WSTRB 写回

![PPU 融合后处理执行走查：PPU_STORE 参数预载、64-bit 三级融合与半行 WSTRB 写回](assets/uarch_exec_ppu_store.svg)

**图 4-5：PPU_STORE 256-Ch 参数缓冲预载、64-bit 三级定点融合、ACC_RESCALE 原地旁路与 128b + 32b WSTRB 半行写回流水**

以紧随矩阵乘之后的单条 `PPU_STORE`（或 FlashAttention-2 在线重缩放 `ACC_RESCALE`；指令定义见 [1.3 ISA §5.23 / §5.24](../arch/specs/npu_isa_v1.md#523-ppu_store)）为例，后处理管道在不占用 `MXU` 当前计算 Bank 的前提下分两阶段流式排空：

- **Step 1 参数缓冲预载**：若启用 `bias_en=1` 或 `Per-Channel` 量化，`PPU` 先经 `Port M5` 以 `256b/cyc (32 B/cyc)` 从 `L1 BG3` 连续突发读取参数装入片上 `2 KB` 256-Ch 参数缓冲（`Bias 1 KB INT32`、`Scale 512 B UINT16`、`ZP 512 B INT16`，满载 256 通道突发预载需 `2,048 B ÷ 32 B/cyc = 64 拍`，`16×64` 算例的 64 通道仅占 `512 B = 16 Lines` 预载），后续同一通道条带的多个 `M` 行块全部片上直读零重搬。
- **Step 2 三级 64-bit 定点融合与半行原子写回**：`PPU` 每拍从异体 `ACC_BANK0` 读出 `512b (16×INT32)`（开启 `res_add_en=1` 时同步经 `Port M5` 从 `BG3` 预取 `128b` 残差半行），依次流过 **`S1`**（16 路并行 `INT64` 宽化加 `b_eff` 并乘 `scale_u16`，位宽 `< 49b` 零溢出）→ **`S2`**（有符号右移 `shift[0..47]` + `RNE/RTZ` 舍入 + `zp` + `CSR_POSTOP.act_type` 驱动的 `ReLU / ReLU6 / Clamp`）→ **`S3`**（残差相加与 `[-128, +127]` 饱和钳位），最终经 `Port M6` 以 `128b (16 B)` 数据配 `32b WSTRB` 半行字节掩码（偶列块 `0x0000_FFFF`、奇列块 `0xFFFF_0000`，非 16 对齐尾列精确关闭越界字节使能）写回 `BG2`；执行 `ACC_RESCALE` 时则旁路 L1 写口，对单口 `ACC` Bank 按 `2 cyc/row` 读改写时分复用原地回写缩放结果。
- **阶段演进对比**：`Iter-1` MVP 采用多拍串行状态机（无残差 `4 cyc/half-line`、含残差 `6 cyc/half-line`）；`Phase 2A-1 OPT-I2-02` 展开为全流水 `II = 1 cyc/half-line`，排空整块 `16 KB ACC` 稳定收敛于 `256` 拍并由双体 `ACC` 100% 隐藏。

### 3.4 Vector ALU 与 SFU

1. **痛点与反例（精确 I/O）**：输入为 L1 `Port M7`（`256b = 1×32B Line/cyc`）或 `Scalar RF`（`2×32b`）；输出经 `Port M8`（`256b + 32b exec_strb_c`）写回 L1 或写回标量槽 `S4..S255`。
   - **反例 A（封闭纯整数宏算子把 LLM 切碎回退 CPU）**：面对 FlashAttention Online Softmax、RMSNorm、RoPE 与 SwiGLU，若无通用 FP16/BF16 Vector + SFU 归约与超越函数原语，32 层 Transformer 会被拦腰斩成 64+ 次 NPU↔CPU 往返切碎执行。
   - **反例 B（单块大而全向量核拖垮时序）**：把简单逐元素加减乘和跨 Lane 浮点树形归约、多拍超越函数揉在同一个译码/执行大模块里，会导致长延迟组合路径拖累普通 SIMD 路径主频，且 Opcode 槽位迅速枯竭。
2. **业界对比与我方权衡**：拒绝 Arm Ethos-U85 的封闭纯整数宏算子，也拒绝 Intel NPU4（SHAVE）与高通（HVX）的独立 VLIW DSP 工具链——在共享同一套 64-bit ISA 的前提下，将 Vector 内部拆为 **`Vector ALU`（`CLASS 0x8`）** 与 **`Vector Reduce/SFU`（`CLASS 0x9`）** 双子单元。
3. **我方方案与精确定量核算**（结构见 `图 4-4` 下半部）：
   - **双子单元解耦**：前端仅凭高 4-bit `CLASS` 1 拍直分“无跨 Lane 依赖、定拍极简的 `Vector ALU`（Add/Sub/Mul/FMA/Cmp/Sel/Cast/Quant/Perm）”与“复杂跨 Lane `Reduce/TopK/SFU`（FP32 树形归约 + 分段多项式/直查超越函数）”；同时 DWConv 直接映射 `VEC_FMA`（`0%` 额外硬件面积）。
   - **`Phase 2A-2` 视觉向量原语与 `VEC_SFU` 256-entry LUT 微架构边界**：面向端侧视觉 CNN 的非对称 `UINT8` 残差/池化、深度可分离卷积高精度累加、混合精度桥接及非线性激活（如 `YOLOv8s SiLU`），本阶段在既有 16-Lane 向量框架内增量激活四项低面积能力，避免将主干算子切碎回退宿主 CPU：
     - **`VEC_ADD / SUB / MUL / MAX` 增开 `UINT8 (0x1)`**：服务 `MaxPool2d` 与 `ResNet-18` Option A 残差拆分，采用 16-bit 中间算术、`[0, 255]` 饱和钳位（`VEC_SUB` 下溢饱和为 `0`）、`VEC_MAX` 无符号比较及标量写回零扩展至 32-bit（见 [1.3 ISA §5.25–§5.29](../arch/specs/npu_isa_v1.md#525-vec_add)）。
     - **`VEC_FMA`（原地 `DST = SRC0 * SRC1 + DST`）**：在严格无溢出中间位宽完成融合计算（`INT8/UINT8` 宽化至 `INT32`、`INT16/INT32` 宽化至有符号 `INT64`，数学上 `INT32` 极值严格落于 `[-2^{62}, 2^{62}+2^{31}-1]` 零溢出），末级按 `sat_en` 饱和或截断；因 `3×3` `INT8` DWConv 累加极值达 `±147,456`（远超 `INT16` 上限 `32,767`），架构强制 `DWConv` 经 `VEC_CAST` 扩至 `INT32` 后再以 `VEC_FMA(INT32, sat_en=1)` 累加（详设见 [1.3 ISA §5.28](../arch/specs/npu_isa_v1.md#528-vec_fma)）。
     - **`VEC_CAST`**：为打通 8-bit 量化激活至 `DWConv INT32` 防溢出累加的扩宽通路以及 `INT ↔ FP16` 出站精度桥接，`Phase 2A-2` 锁定 `{INT8, UINT8, INT16, INT32, FP16}` 全 `5×5` 互转矩阵、IEEE-754 特殊值规范映射（`±0.0 / NaN → 0`、`±Inf → [dst_min, dst_max]`）及跨位宽自动紧凑行步长推导（详设见 [1.3 ISA §5.34](../arch/specs/npu_isa_v1.md#534-vec_cast)）。
     - **`VEC_SFU` 256-entry `INT8 / UINT8` 直查与 `LUT_SRAM` 零返工定型**：`Phase 2A-2` 一次例化全量 **`4 KB` `LUT_SRAM`（`0xE000..0xE07F`，`128×256b`，ASIC 推断 `$mem_v2` 宏约 `15–20 kGE`，全核 `36` 块 `301 KB`，`Iter-2B` 补 `2 KB IBUF_B` 达 `38` 块 `303 KB`；KV260 走 `(* ram_style = "distributed" *)` 约 `600 LUTM` 兑现 `0 BRAM36`）**，并锁定 **`8-Lane` `256 B` 活跃体暂存缓冲（8 路 `256:1` 选通 + 缓存约 `~20–35 kGE`，规避 16-lane `60–80 kGE` 选通税）**。查表消费 Bank `b` 前 8 Line（切体 8 拍冷载、同体 0 拍命中），稳态 **`8 elems/cyc`**（`YOLOv8s` ~12M 次 `SiLU` 仅 `~1.5M` 拍完全隐藏于 `MXU` `7.0M` 拍内）；`Iter-2B` 直接复用同块 `4 KB` SRAM 全 16 Lines/Bank 承接 `64×8 B` 浮点多项式，零返工（见 [1.3 ISA §5.39](../arch/specs/npu_isa_v1.md#539-vec_sfu)）。
   - **宽度与 `LUT_SRAM` 定量核算**：默认 **`16-Lane` FP16/INT16**（`32 B/cyc`），恰好 `1:1` 严丝合缝对齐 L1 单行 `32B/Line` 带宽（零跨行对齐开销）；**`LUT_SRAM = 4 KB`（`8 组 × 512 B`）** 兼承 `Phase 2A-2` 8 组 256-entry `INT8/UINT8` 直查表与 `Iter-2B` 8 组 64 段浮点二次多项式表，整网推理零换表开销。
   - **关联专项规范**：`VEC_SIMD_LANES` 与 Reduction/SFU 流水级数推导见 [1.2 §2.4 & 表 3-1](chip_parameterized_spec.md#24-ibufacc-与流水级数推导)；`CLASS 0x8/0x9` 完整指令编码见 [1.3 ISA §4](../arch/specs/npu_isa_v1.md#4-全量-39-条指令速查总表)。

#### 3.4.1 典型指令硬件执行走查：VEC_REDUCE + VEC_SFU 跨子单元协同与标量广播闭环

![Vector ALU 与 SFU 执行走查：VEC_REDUCE + VEC_SFU 跨子单元协同与标量广播闭环](assets/uarch_exec_vec_sfu.svg)

**图 4-6：Softmax 归一化子核（MAX → SUB → EXP → SUM）跨 CLASS 0x8/0x9 协同、Scalar RF S4 广播闭环与 exec_strb_c 尾掩码写回**

以单行 `1×64` FP16 Softmax 归一化微核 `VEC_REDUCE(MAX) → VEC_SUB(x - max) → VEC_SFU(EXP) → VEC_REDUCE(SUM)` 为例（指令编码见 [1.3 ISA §5.26 / §5.37 / §5.39](../arch/specs/npu_isa_v1.md#537-vec_reduce)），`Pipe 4` 内部双子单元与标量寄存器堆按如下闭环接力：

- **跨子单元协同与标量广播闭环**：`Port M7` 按 `256b = 1 Line/cyc (16×FP16)` 连续 4 拍流式读入整行数据送往 `CLASS 0x9` 树形归约单元，内部提升至 FP32 求得行最大值后以 IEEE-754 `FP32` 写回通用标量寄存器 `S4 (0xF004)`（若后续由 Issue 级动态指令读取则经 `WAIT_EVENT(PIPE_ISSUE=7)` 同步；同在 `Pipe 4` 命令队列内顺序消费则天然保序免停前端）；紧接着下一条 `CLASS 0x8` 16-Lane `Vector ALU` 指令开启 `src1_scalar=1` 读取 `S4`（按 `RNE` 转换对齐广播至 16 条 `FP16` 通道）执行 `VEC_SUB(x - S4)` 并经 `Port M8` 写回 L1 暂存行，随后同管道 `CLASS 0x9` 指令流式读回暂存行查 `4 KB LUT_SRAM`（`8×512 B`，64 段分段线性/二次多项式 PWL）完成 `VEC_SFU(EXP)` 与二次 `VEC_REDUCE(SUM)`，全程驻留片上 L1 与 `Scalar RF` 零 CPU 介入。
- **非对齐尾部掩码保护**：当 `CSR_VEC_SHAPE.vec_len` 非 `16` 整数倍时，写回通路在末拍自动生成字节级 `32b exec_strb_c` 尾掩码送往 `Port M8`，仅打开有效元素字节写使能并将无效尾道在归约树入口强制垫入单位元（`SUM` 垫 `0`、`MAX` 垫 `-inf`），严防越界污染相邻张量。
- **阶段演进对比**：`Iter-1` MVP 先提供 `4/6 cyc` 基础 INT8/INT32 逐元素运算；`Phase 2A-1 OPT-I2-05` 升级为 2 级全流水 `16 elems/cyc`，并在 `Iter-2B` 完整激活 FP16 双子单元与 `4 KB` PWL `LUT_SRAM`。

## 4. 核心微架构总体测试维度与验证风险版图

围绕控制面非阻塞快照派单、全双工 AXI4 拆包排空、16-Bank L1 组读仲裁与三大计算后处理流水线，核心微架构必须建立“设计不变量 → 架构级失效后果 → RTL 白盒断言与 QA 独立盲测”一一咬合的总体风险防线。下表给出本篇五大微架构子系统的核心验证维度与验收判据（具体模块级用例矩阵由 [芯片总设计](chip_design_master.md) 与 [测试总设计](test_design_master.md) 承接落盘）：

**表 4-1：核心微架构关键设计风险与白盒/盲测验证矩阵**

| 微架构风险域 | 潜在硬件失效模式与系统级后果 | 核心架构不变量与边界激励 | RTL 白盒自测与 SVA 断言 | 4.x 独立盲测与跨栈比对判据 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Frontend 循环、快照与计分板** | 循环嵌套回跳出气泡、`cnt==0` 误执行、跨管道改 CSR 引发 WAR 或令牌满 `15` 静默丢失 | 4 级满嵌套 + `cnt=0/1` + `@AGU pp_xor` 边界 + 连续高频改写同组 Shadow CSR + 单槽 `15/16` 令牌压测 | SVA 断言 FIFO 入队快照恒定、`LOOP_END` 零气泡跳转、满 `15` 反压置位 `EVENT_OVF` | `PVModel / RTL` 端到端比对 `CSU_IRQ_STATUS` 与多轮循环输出 `0-ULP` 一致 |
| **2. AXI4 4KB 拆包、非对齐与排空原子性** | 跨 `4 KB` 页界突发锁死 ZynqMP 总线、`1 B` 非对齐拼接错位或 `BRESP` 未齐提前发 `SET_EVENT` 致跨层读脏 | 首尾 `1..31 B` 全偏移扫描 + 跨 `4 KB` 页界长突发 + 随机反压 `RVALID/WREADY/BVALID` 抖动注入 | SVA 强制校验每次 `AR/AW` 不跨 `4 KB`、`WSTRB` 精确保护尾块哨兵、`bresp_pending==0` 方可退休 | DDR 哨兵字节 `0xAA/0xCC` 零越界污染，随机总线延迟下跨层结果恒定 |
| **3. L1 4-BG×4-SB 竖条组读与仲裁** | 同 BG 四子体未满行并发致带宽跌至 `12.5%/25%`，或多主端口同抢单 BG 饿死低优先级管道 | `MXU M3‖M4` 4-Line 组读叠加 `TMA/PPU/VEC` 同 BG 满载争用与异 BG 零冲突对照 | 监测单拍 4 子体并行片选覆盖率与轮询仲裁最大等待拍数上界 | `1.4 CA Model` 与 Verilator RTL 实测周期偏差满足校准门禁（`< 15%`） |
| **4. MXU 时分折叠与双热寄存器交接** | `PHYS_K0=2/4/8` 折叠结果不一致，或 `K_t < 128` 排水未完提前覆写 `aux_reg` 踩坏部分和 | 同一 `.npub` 跨 `PHYS_K0=8/4/2` 三配置回归 + `K_t=8` 短归约与 `K_t=256` 长归约连续微块切换 | SVA 校验 `aux_reg` 刷完 16 拍前禁止二次快照覆盖、`acc_en=0/1` 切换拍数精确等于 `16/35` | 三档 `PHYS_K0` 输出逐字节全等，且与软件 `eval_graph_int8` `0-ULP` 吻合 |
| **5. PPU 64b 舍入饱和与半行 WSTRB** | 32b 乘法中间溢出、`RNE` 半值奇偶舍入偏差，或非 16 对齐尾列写回踩脏相邻 L1 半行 | 极值累加器 `±2^31` × 最大 `scale_u16=65535` + `shift=0..47` 半值边界 + 奇偶半行尾列 `WSTRB` 检查 | 逐级比对 `S1 INT64 → S2 RNE/RTZ → S3 Sat` 中间信号与 `Port M6` 32b 字节掩码 | 全量化策略矩阵在 `eval_graph_int8 / PVModel / RTL` 三端 `0-ULP` 逐比特对齐 |
| **6. 跨时钟/复位排空与异常停机** | 软复位或非法指令异常触发时直接切断在途 AXI 事务，导致系统互联挂死 | 在途 `16-Outstanding` AXI 读写高峰期注入 `CSU_SOFT_RESET`、`IRQ_ILLEGAL_INSN` 与 `IRQ_L1_OOB` | SVA 断言异常停取指后必须等 `axi_rd/wr_outstanding==0` 方可置位完成/错误中断并释放复位 | 故障注入后二次按门铃重跑正常模型 100% 无残留状态恢复成功 |

---

## 5. 微架构跨迭代演进与优化轨迹

### 5.1 演进目标、跨代不变式与术语导引

本节要解决的问题，是将跨多轮迭代的微架构演进收口为一条因果清晰、可追溯的主线。读者无需翻阅分散的工程记录，即可在一章之内看清每一轮改动的触发原因、属于计划内主线还是预期外工程变更，以及对应的面积、时序与实测周期收益。

全周期演进由四项跨代不变式框定，并明确划定边界与标准工程术语入口：

- **输入与输出边界**：上游输入为 [架构总览 §1.1](architecture_rationale_4t_20t.md#11-目标负载与物理约束) 的负载画像与 [1.4 CA 详设 §6.2](../verif/ca_model/p1_ca_model_lld.md#62-分析) 的实测瓶颈剖析；本节输出为各阶段冻结的微架构形态、参数变更单与可量化反转条件。
- **四项跨代不变式**：① `ISA v1.0` 逻辑分形 `16×8×16` 与 `.npub` 二进制跨 `PHYS_K0` 零修改通用；② Gen-1 4T 单核纯逻辑严守不超过 2,535 kGE；③ Phase 2A-1 起全片 [ltp](glossary.md#term-ltp) 门禁不超过 120（算术内控不超过 90）；④ 大容量片上存储保持零触发器退化，KV260 不因小缓冲扩容滥用 BRAM36。
- **核心英文术语快捷索引**：本章正文与表格直接使用芯片工程标准英文术语，完整释义与算例见术语表：[burst / INCR16](glossary.md#term-burst)、[beat](glossary.md#term-beat)、[Outstanding](glossary.md#term-outstanding)、[cyc/beat](glossary.md#term-cyc-per-beat)、[ltp](glossary.md#term-ltp)、[II](glossary.md#term-ii)、[ECO](glossary.md#term-eco)、[TacticPool](glossary.md#term-tactic-pool) 与 [TacticCostCache](glossary.md#term-tactic-cost-cache)。
- **非目标（Non-Goals）**：本章不展开模块级 RTL 信号代码细节，也不收录尚未通过 PPA 评审的前瞻草案；各引擎物理实现细节请通过下文链接直达对应 L3 详设。

**本节结论**：微架构演进按“先打通功能与算术核时序，再清零外围引擎串行底座，随后按视觉、大模型与多核集群逐代扩展”推进，一切局部优化均不得破坏二进制兼容与五维 PPA 护栏。

### 5.2 全周期微架构演进路线图与分阶段总览

本节要解决的问题，是从全局视角区分哪些微架构演进属于初期顶层规划，哪些属于开发与验证实测暴露后紧急发起的预期外 [ECO](glossary.md#term-eco)，并给出每个阶段的量化代价、实测收益与扩展阅读入口。

![图 5-1：Edge-AI NPU 微架构跨迭代演进路线图（计划主线 vs. 预期外 ECO 分支）](assets/uarch_evolution_roadmap.svg)

**图 5-1：Edge-AI NPU 微架构跨迭代演进路线图（按五大子系统泳道对照计划内主线与预期外 ECO 分支）**

读图要点如下：蓝色与紫色**实线色块**代表初期规划的跨迭代演进主线，按计划从基础功能向全流水、视觉、LLM 与 20T 四核集群递进；橙色**虚线色块**代表开发综合或周期实测暴露短板后触发的预期外 ECO 分支（如 `inst_mem` BRAM 化、3 级 `mac_pe`、`BUG-RTL-01/02` 排空与 `ECO-21C-04` 扩容）；红色竖虚线标示当前已完成签核边界（Phase 2A-1 闭环：6,346c / 1,618.9 kGE / CA MAE 0.60%）。

**表 5-1：Edge-AI NPU 全周期（Iter-1 → Iter-3B）微架构演进、代价收益与详设索引总表**

| 演进阶段 | 演进性质 | 痛点根因（为什么改） | 微架构优化内容与扩展阅读 | 量化代价（面积 / SRAM / BRAM / ltp） | 量化收益（周期 / 提速 / MFU / 带宽） | 反转条件 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **`Iter-1`**<br>功能闭环基线<br>*(已完成)* | `计划内主线` | 1. 需先打通 19 条 P1 指令全栈 0-ULP 闭环<br>2. 首轮优先验证功能与接口契约，外围暂以串行 FSM 降风险 | 1. 落盘无 SU 轻前端、4 级 Loop、`@AGU` 与 16×4b 计分板<br>2. 落盘 256 KB 16-Bank L1、32 KB 双体 ACC 与串行 TMA / PPU / VEC<br>3. 详见 [本文 §2.2](#22-tma-全双工访存与-l1-crossbar) · [4T Yosys PPA 报告](../ppa/gen1_4t_yosys_ppa_ltp_report.md) | 1. 4T 实测 ~1,821 kGE（预算 71.8%），0 `$_DLATCH`<br>2. `20×$mem_v2` = 293 KB<br>3. 遗留 `npu_top ltp = 254`（`tma` 248 / `ppu` 174 / `vec` 168） | 1. 全栈 232/232 PASS，0 跨栈功能 Bug<br>2. CA 校准 24 点 MAE 3.08%<br>3. `mlp_64x192x192_res` 基线 21,056 拍 | 仅作首轮功能基线，外围串行导致距 4T 吞吐目标差 3.8×，下阶段必须流水化 |
| **`Iter-1 ECO`**<br>时序与排空止血<br>*(已完成)* | `预期外 ECO` | 1. `inst_mem` 异步读展成 32K DFF 撑爆前端面积<br>2. 单拍乘加树 ltp = 119 且异步复位阻断 DSP48E2 吸收<br>3. 软复位与多拍 `SLVERR` 留下孤儿事务锁死 AXI 总线 | 1. `inst_mem` 改单口同步 BRAM<br>2. 抽出 3 级无异步复位 `mac_pe`（`D_pipe = 3`），详见 [2.1c §3.2](../rtl/docs/2.1c_mxu_ppu_vec_lld.md#32-分析)<br>3. 补 `drain_req` 两阶段排空与 `SLVERR` 抽干，详见 [2.1b §5.2](../rtl/docs/2.1b_tma_l1xbar_lld.md#52-分析) | 1. 3 级 `mac_pe` 增少量流水寄存器，无新增 SRAM<br>2. `mxu_top ltp` 119 → 57 (`K0=2`) / 62 (`K0=8`)<br>3. 排空 FSM 逻辑占比不足 0.5% | 1. `core_frontend` 面积降 -73.1%<br>2. `mxu_top ltp` 降 -52.1% 且零吞吐退化<br>3. 根治 `BUG-RTL-01/02` AXI 死锁，通过全量故障注入 | 上述三项属于物理可实现性与总线协议底线，永久冻结不可回退 |
| **`Phase 2A-1`**<br>全引擎流水化<br>*(已完成)* | `计划内主线` | 1. 串行 TMA 仅 2.13 cyc/beat 且 `tma ltp = 248`<br>2. 串行 PPU 4–6 cyc/半行、VEC 4–6 cyc/步<br>3. `IBUF_A` 2 KB 触发器占 16K DFF 且大 `K_t` 慢 5.5× | 1. `OPT-I2-01/03`：`TMA_LD` 16-Outstanding 拆拍 + `TMA_ST` INCR16 burst 与 17b 防回绕，见 [2.1b §3.2.3](../rtl/docs/2.1b_tma_l1xbar_lld.md#323-16-笔在途读流水与逻辑深度-248-120-两级拆拍) · [2.1b §4.2.1](../rtl/docs/2.1b_tma_l1xbar_lld.md#421-16-拍流式出站耦合-aww-发射与多在途-bresp-限流)<br>2. `OPT-I2-02/05`：PPU 3 级 II = 1 + VEC 2 级 16 elems/cyc，见 [2.1c §4.2](../rtl/docs/2.1c_mxu_ppu_vec_lld.md#42-分析) · [2.1c §5.2](../rtl/docs/2.1c_mxu_ppu_vec_lld.md#52-分析)<br>3. `OPT-I2-04` 初版：`IBUF_A` 换 2 KB `8×16×128b` 斜向同步宏，见 [2.1b §6.2.3](../rtl/docs/2.1b_tma_l1xbar_lld.md#623-三级无阻塞仲裁per-bank-轮询无饥饿与-m3m4-全赢原子授权) | 1. `2 KB` 宏纯逻辑净降 -143.6 kGE（扣宏净省 ~114–124 kGE）<br>2. `tma ltp` 248 → 82、`xbar` 128 → 79<br>3. `ppu ltp` 174 → 90、`vec` 168 → 113 | 1. `TMA_LD` 逼近 1.05 cyc/beat，`TMA_ST` 提速 4.65×<br>2. PPU 排空 16 KB ACC 压至 256 拍（提速 5.71×）<br>3. `2 KB` 初版将 `64×256×64` 压至 ~1,055 拍（2.8×） | 当 `K_t > 128` 成为主流线性层时，2 KB 仅容 2 切片会触发跨列驱逐，需走 ECO 扩容 |
| **`Phase 2A-1 ECO`**<br>`ECO-21C-04` 扩容<br>*(已完成)* | `预期外 ECO` | 1. 行主序激活在 `K_t > 64 B` 下重填耗 16 cyc/slice，慢于 4T 计算 8 cyc/slice<br>2. `2 KB` 仅容 2 切片，`K_t = 192` 触发 3-切片驱逐致 `mlp` 达 8,021c，超 6,500c 门禁 | 1. 将 `IBUF_A` 8 块宏加 1-bit 地址线扩至 **4 KB**（`8×32×128b`），常驻 4 切片覆盖 `K_t <= 256` 零驱逐<br>2. `IBUF_B` 维持 2 KB 形成非对称最优定容<br>3. 完整复盘见 [本文 §5.3](#53-专题复盘ibuf_a-从-2-kb-扩容至-4-kb-的因果分析与工程留痕) · [4T Yosys PPA 报告](../ppa/gen1_4t_yosys_ppa_ltp_report.md) | 1. 较 2 KB 纯逻辑仅增 +1.88 kGE（+108 控制 DFF），较 Iter-1 纯逻辑净降 -141.7 kGE（扣 RF 宏净省 ~102–112 kGE）<br>2. 全片实测 **~1,618.9 kGE**（较 Iter-1 降 -11.1%）、**`28×$mem_v2` (297 KB)**、主 SRAM 303 KB<br>3. `mxu_top ltp` 59 (`K0=2`) / 62 (`K0=8`)、全片稳守 120<br>4. KV260 映 RAM32M 耗 **0 BRAM36** | 1. `mlp_64x192x192_res` 实测 **6,346 拍**（较 2 KB 减 1,675 拍、较 Iter-1 提速 **3.32×**，`KV260_K2` 13,551 拍）<br>2. `64×256×64` 实测 **626 拍**（提速 **4.71×**，`KV260_K2` 2,087 拍）<br>3. **CA MAE 0.60%**，全仓 243/243 PASS | 仅当未来单核 L1 扩至 >= 512 KB 且 `K_t > 256` 驱逐损失超整网周期 8% 时，再评估扩至 8 KB |
| **`Phase 2A-2`**<br>视觉通路与寻优<br>*(下一阶段)* | `计划内主线` | 1. 端侧 CNN 需支持 Conv2D 滑窗、上采样与 DWConv，但不能背负专用卷积阵列 15%–25% 面积税<br>2. 全流水态 `BG1` 同组争用损失 8.32% | 1. 激活无除法 `TMA_LOAD_IM2COL`、`TMA_RESIZE`、`TMA_COPY_L1` 与 `VEC_FMA / VEC_CAST`，见 [本文 §2.2](#22-tma-全双工访存与-l1-crossbar) · [本文 §3.4](#34-vector-alu-与-sfu)<br>2. 叠加跨 BG 乒乓 `OPT-I2-L1-XBG`<br>3. 贯通 [TacticPool](glossary.md#term-tactic-pool) / [TacticCostCache](glossary.md#term-tactic-cost-cache) 与 `eval_kernel --write-cache` | 1. 无除法 Im2Col 坐标机约占核面积 0.2%–4%<br>2. DWConv 复用 16-Lane `VEC_FMA` 零额外硬件面积<br>3. 主 SRAM 与全片 ltp 门禁不变 | 1. 免除专用卷积阵列死硅<br>2. YOLOv8s INT8 目标 mAP 掉点 < 1%、L1 冲突 < 5%<br>3. 视觉目标 MFU >= 55%（纯 NPU 77–95 fps） | 若后续主打重度 DWConv 网络（MobileNetV2 当前 MFU 12%–20%），在 Gen-2 评估 MXU 对角 DW 旁路 |
| **`Iter-2B`**<br>LLM 混合精度与 SFU<br>*(规划中)* | `计划内主线` | 1. 3B Decode `M = 1` 撞上 DDR 带宽墙，常规阵列利用率跌至 6.25%<br>2. Softmax / RMSNorm / RoPE 缺片上浮点与超越原语会被切碎回退 CPU | 1. 激活 `IBUF_B` 2×1 KB 宏、随路 W4A8 解包与 `gemv_fold`（1×128×16），见 [2.1c §3.2](../rtl/docs/2.1c_mxu_ppu_vec_lld.md#32-分析)<br>2. 补齐 FP16/BF16、`ACC_RESCALE`、`512 B V_MASK`、8-Lane SFU（4 KB `LUT_SRAM`）与 `TMA_KV_APPEND`，见 [本文 §3.3](#33-ppu-融合后处理流水线) · [本文 §3.4](#34-vector-alu-与-sfu)<br>3. 按 [1.4 CA 详设 §6.2](../verif/ca_model/p1_ca_model_lld.md#62-分析) 实测裁决 `OPT-01` PPU→VEC 旁路 | 1. W4A8 + `gemv_fold` 约 220 kGE，浮点/SFU 约 150 kGE<br>2. 补齐 `LUT_SRAM` 4 KB + `V_MASK` 0.5 KB（总计严守 <= 2,535 kGE 与 303.5 KB）<br>3. 默认不建 PPU→VEC 硬旁路以防反压死锁 | 1. Decode 权重有效带宽翻倍、`M = 1` 利用率提升 16× 至满阵列折叠态<br>2. Qwen2.5-3B Decode 目标 >= 15–20 tok/s、Prefill MFU 55%–64%、PPL 增量 < 0.3<br>3. 跑通 Qwen2.5-0.5B 闭环后解锁 Track B 前瞻寻优 | 仅当 CA 实测确认 L1 端口争用导致整网端到端周期损失 > 10% 时，在 Gen-2 引入可配 PPU→VEC 旁路 |
| **`Iter-3A / 3B`**<br>KV260 K4 与 20T 集群<br>*(规划中)* | `计划内主线` | 1. KV260 单 128b 口 @ 100 MHz（1.6 GB/s）限制实板吞吐<br>2. 10B LLM 与多路视觉超出单核 4T 算力与无共享 L2 带宽上限 | 1. `Iter-3A`：KV260 切 `PHYS_K0 = 4`、双 128b AXI4（16-Outstanding）与 150–200 MHz 时序收敛<br>2. `Iter-3B`：核内零重构复制 4× Core，核外增配 2–4 MB Shared L2、广播 NoC、128b LPDDR5X 与 `BARRIER` | 1. `Iter-3A` 保持 XCK26 资源安全余量与 `WNS >= 0`<br>2. `Iter-3B` 单核 L1 扩至 512 KB、`IBUF_A/B` 各 4 KB、VEC 32-Lane，核外增 2–4 MB Shared L2 与广播 NoC | 1. `Iter-3A` 实板峰值升至 0.41 TOPS、端口带宽升至 6.4 GB/s（4×）<br>2. `Iter-3B` 峰值 20.48 TOPS @ 1.25 GHz、有效带宽 ~100 GB/s<br>3. 10B Decode 18–19 tok/s、Prefill 0.8–0.9 s | 若未来每层细粒度动态路由 MoE 致 Host 协同开销超 10%，在 Global CSU 侧评估集群轻量路由标量核 |

#### 5.2.1 已完成阶段关键微架构演进的“一因一果”速览

除 §5.3 深度复盘的 `IBUF_A` 扩容外，前两轮已闭环阶段还完成了 7 项决定芯片 PPA 下限的核心微架构改造，按“触发性质 → 为什么改 → 破局机制与实测收益”逐一收口如下：

1. **`Iter-1` 预期外 ECO · `inst_mem` 同步 BRAM 化**：早期将 4 KB 指令缓存写成异步组合读，Yosys 将其展开为约 32K 颗触发器导致控制面面积超标；改为无复位单口同步 BRAM 后，前端面积立降 **-73.1%** 且 0 Latch。
2. **`Iter-1` 预期外 ECO · 抽出 3 级无异步复位 `mac_pe`**：初版单拍乘加树逻辑深度高达 119 级，且数据通路异步复位阻断 Vivado 吸收 DSP48E2 内部流水寄存器；拆分为 3 级均衡无复位流水（`D_pipe = 3`）后，`mxu_top ltp` 降至 **57 / 62**（-52.1%）且保持零吞吐退化（见 [2.1c §3.2](../rtl/docs/2.1c_mxu_ppu_vec_lld.md#32-分析)）。
3. **`Iter-1` 预期外 ECO · `BUG-RTL-01/02` 总线排空与错误抽干**：故障注入暴露出软复位漏封新 `AR/AW` 与多拍 `SLVERR` 提前停拉 `rready` 会锁死 AXI 互连；补齐 `drain_req` 两阶段在途排空与至 `RLAST` 丢弃抽干状态机后，彻底杜绝孤儿事务死锁（见 [2.1b §5.2](../rtl/docs/2.1b_tma_l1xbar_lld.md#52-分析)）。
4. **`Phase 2A-1` 计划主线 · `TMA_LD` 16-Outstanding 与两级拆拍（`OPT-I2-01`）**：单在途读受 DDR 往返延迟拖累仅跑 2.13 cyc/beat，且 64 B 移位与 4 KB 拆包串接使 `tma_top ltp` 达 248；升级为 16-Outstanding 深流水并两级拆拍后，实测逼近 **1.05 cyc/beat** 线速，`tma_top ltp` 压降至 **82**（见 [2.1b §3.2.3](../rtl/docs/2.1b_tma_l1xbar_lld.md#323-16-笔在途读流水与逻辑深度-248-120-两级拆拍)）。
5. **`Phase 2A-1` 计划主线 · `TMA_ST` INCR16 burst 流式写回（`OPT-I2-03`）**：逐行短突发写回在写确认往返上浪费 80% 拍数，且高位地址拼接存在 16-bit 回绕风险；改为 INCR16 长突发耦合 `AW/W` 发射、多在途 `BRESP` 限流与 17-bit 防回绕后，写回实测提速 **4.65×**（见 [2.1b §4.2.1](../rtl/docs/2.1b_tma_l1xbar_lld.md#421-16-拍流式出站耦合-aww-发射与多在途-bresp-限流)）。
6. **`Phase 2A-1` 计划主线 · `PPU` 3 级真流水（`OPT-I2-02`）**：串行状态机每半行耗 4–6 拍，排空 16 KB ACC 需上千拍无法被双体 ACC 隐藏；展开为 S1/S2/S3 三级 `valid/ready` 流水达 **II = 1** 后，排空压至 **256 拍**（提速 **5.71×**），`ppu_top ltp` 由 174 降至 **90**（见 [本文 §3.3](#33-ppu-融合后处理流水线) · [2.1c §4.2](../rtl/docs/2.1c_mxu_ppu_vec_lld.md#42-分析)）。
7. **`Phase 2A-1` 计划主线 · `VEC` 2 级全流水与 `L1 Crossbar` 瘦身（`OPT-I2-05`）**：原串行向量引擎无法支撑后续 DWConv 与 Softmax 吞吐且 `ltp = 168`；升级 2 级流水达 **16 elems/cyc** 并压缩仲裁组合链后，`vec_top ltp` 降至 **113**、`l1_xbar` 由 128 降至 **79**（见 [本文 §3.4](#34-vector-alu-与-sfu) · [2.1c §5.2](../rtl/docs/2.1c_mxu_ppu_vec_lld.md#52-分析) · [2.1b §6.2.3](../rtl/docs/2.1b_tma_l1xbar_lld.md#623-三级无阻塞仲裁per-bank-轮询无饥饿与-m3m4-全赢原子授权)）。

**本节结论**：路线图与分阶段总览完整区分了计划内主线与预期外 ECO，已完成的两轮迭代已将全核面积压至 ~1,618.9 kGE、逻辑深度稳守 120、核心端到端基准提速 3.32× 且 CA 误差收敛至 0.60%。

### 5.3 专题复盘：`IBUF_A` 从 `2 KB` 扩容至 `4 KB` 的因果分析与工程留痕

本节要解决的问题，是如实复盘 Iter-0 冻结阶段为何将 `IBUF_A` 定为 2 KB、说明该直觉在 Phase 2A-1 大内积负载下如何失效，并记录预期外变更 `CONTRACT-ECO-21C-04`（方案 B 扩容至 4 KB）的实测闭环结果，作为后续缓冲定容的工程镜鉴。

#### 5.3.1 早期设计假设与物理现实的错位

Iter-0 冻结时，我们将 `IBUF_A` 与 `IBUF_B` 对称定为各 2 KB。当时的直觉完全基于稳态带宽算账：16×8×16 阵列单边每拍消耗 128 B，单槽囤满 8 拍（1 KB）即可吸收 3–6 拍 L1 冲突，叠加双缓冲便得出 2 KB。

该直觉隐含了一个**在行主序激活上并不成立的前提**——假设端口在任意矩阵形状下都能以 128 B/cyc 在 8 拍内写满 1 KB 切片。进入 Phase 2A-1 逐拍核算后，激活 `A` 与分形权重 `B` 的内存几何差异彻底暴露：

- **行主序跨距限流（`K_t > 64 B`）**：激活 `A` 为承接前层连续写出在 L1 按行主序存放，行跨距等于 `K_t` 字节。仅当 `K_t <= 64 B` 时，`Port M3` 单拍 4-Line 组读（128 B）恰好覆盖连续 2 行、8 拍填满 16 行（1 KB）；当 `K_t > 64 B` 时相邻行同一 64 B 切片不再连续，单拍仅取 1 行 64 B，经偶行配对缓冲填满 1 个 1 KB 切片固定耗时 **16 拍**。
- **重填慢于计算引发的 3-切片驱逐（`K_t > 128 B`）**：在 `GEN1_4T`（`PHYS_K0 = 8`）上，消费 1 个 64 B 切片仅需 **8 拍**，快于 16 拍重填。只要整条 `K_t` 能常驻 `IBUF_A`，16 cyc/slice 冷填只在首列块 `n0` 付出一次，后续列块 100% 片上复用；但 2 KB 仅容 **2 个 64 B 切片（上限 `K_t = 128`）**，一旦 `K_t > 128`，外层遍历列块时第 3 个切片驱逐前序切片，导致跨列复用崩塌。

在 Phase 2A-1 锚定负载上，该疏漏造成两条硬缺口：

1. **`mlp_64x192x192_res`（`K_t = 192`，3 切片）**：2 KB（2 槽）在每列输出块上反复触发 3-切片驱逐，多出 **+1,775 拍**停顿，整网周期升至 **8,021 拍**，击穿 `< 6,500` 拍门禁。
2. **单层 `64×256×64`（`K_t = 256`，4 切片）**：受限于每切片 16 拍重填而非 8 拍计算，耗时卡在 **~1,055 拍**，距 537 拍算力理论下限仍有近 2 倍差距。

#### 5.3.2 候选方案权衡与 `CONTRACT-ECO-21C-04` 实测闭环

针对大内积 3-切片驱逐问题，架构与芯片团队对比了纯软件拆 `K` 与硬件加 1-bit 地址线两种路线，并已完成方案 B 的综合与周期闭环验证：

**表 5-2：大内积维 `IBUF_A` 切片驱逐问题的候选方案 PPA 实测对比与裁决**

| 评估维度 | 方案 A：维持 `IBUF_A = 2 KB`（编译器硬拆 `K_t <= 128`） | 方案 B（采纳 · Phase 2A-1 已实测闭环）：`IBUF_A` 扩至 4 KB（`8×32×128b`） |
| :--- | :--- | :--- |
| **硬件改动量** | 1. 无硬件改动，沿用 `8×16×128b` 同步宏 | 1. 仅给既有 8 块 `1R1W` 斜向宏加 **1-bit 地址线**（深度 16 → 32）<br>2. 新增 4 槽 TAG 控制状态机 |
| **ASIC 面积与主 SRAM** | 1. 相对 FF 基线纯逻辑净降 -143.6 kGE（扣宏净省 ~114–124 kGE）<br>2. 全核主 SRAM 301 KB | 1. 较 2 KB 纯逻辑仅增 **+1.88 kGE**（+108 控制 DFF）<br>2. 较 Iter-1 FF 基线纯逻辑净降 **-141.7 kGE**（扣 RF 宏净省 **~102–112 kGE**），全片实测 **~1,618.9 kGE**（较 Iter-1 降 -11.1%）<br>3. 全核主 SRAM 303 KB（`28×$mem_v2` = 297 KB + P2 预留 6 KB） |
| **时序（ltp）与 KV260 BRAM** | 1. `mxu_top ltp` = 57 / 62<br>2. 耗 0 BRAM36 | 1. `mxu_top ltp` 实测 **59 (`K0=2`) / 62 (`K0=8`)**（`K0=8` 零恶化，`K0=2` 距 90 留 31 级裕量，全片 `npu_top` 稳守 **120**）<br>2. 32 深原生映射 UltraScale+ **RAM32M**，耗 **0 BRAM36** |
| **软件与 ACC 代价** | 1. 编译器被迫把 `K = 192/256` 切为多次 `acc_en = 1` 读改写<br>2. 触发 35 拍/微块 ACC 读改写地板并放大指令开销 | 1. 编译器保持 `K_t <= 256` 单遍归约，零额外 `acc_en = 1` 读改写<br>2. `.npub` 与指令集零改动 |
| **实测周期闭环**<br>（`mlp` / `64×256×64`） | 1. 不拆 `K` 为 8,021 拍 / ~1,055 拍<br>2. 强拆 `K` 受 ACC 读改写拖累仍难稳定过门禁 | 1. `mlp_64x192x192_res` 实测 **6,346 拍**（较 2 KB 减 1,675 拍、较 Iter-1 提速 **3.32×**，`KV260_K2` 13,551 拍）<br>2. `64×256×64` 实测 **626 拍**（较 Iter-1 提速 **4.71×**，`KV260_K2` 2,087 拍） |

对比表明，方案 B 仅付出 +1.88 kGE 纯逻辑控制开销、零 `K0=8` 时序恶化与零 FPGA BRAM36 代价，便彻底消除 `K_t <= 256` 跨列驱逐；而 `IBUF_B` 面向离线重排的 6D 分形连续权重，维持 2 KB 即可满速运行，由此确立 **`IBUF_A = 4 KB / IBUF_B = 2 KB`** 的非对称最优配置。

**本节结论与工程启示**：① L0 小缓冲定容不能只按“稳态单拍带宽 × 冲突拍数”估算，必须联立张量内存排布（行主序 vs. 分形）、跨距重填拍数与计算拍数比值以及外层跨列复用工作集三项约束；② 本次复盘永久留痕，后续 SKU 缓冲定容须先过大 `K_t` 跨列复用节拍校核后再冻结。

### 5.4 本章结论与微架构演进约束

综合全周期路线图、已完成阶段实测闭环与 `IBUF_A` 扩容复盘，本架构确立以下五条演进约束：

1. **非对称 L0 容量定型**：Gen-1 4T 与 KV260 锁定 `IBUF_A = 4 KB`（`8×32×128b` 斜向同步宏，覆盖 `K_t <= 256` 零驱逐）与 `IBUF_B = 2 KB`，单核片上主 SRAM 为 303 KB（含 Iter-2B `V_MASK` 计 303.5 KB）。
2. **零包袱正交演进**：从 3 级 `mac_pe`、`OPT-I2-01..05` 到 `ECO-21C-04`，所有微架构演进均对 `.npub` 二进制透明，不破坏既有 ISA 编码与旧模型包兼容。
3. **量化门禁驱动变更**：任何新增微架构通路（如 `OPT-01` 旁路、对角 DW 旁路或集群标量路由）均须经周期模型证伪瓶颈占比并达到反转条件，方可通过正式 ECO 合入主线。
4. **文档先行与诚实留痕**：凡实测暴露的早期假设偏差或预期外 ECO，一律在微架构总设与真源配置中先行修正并记录完整因果，再单向驱动代码与验证闭环。
5. **Track B 前瞻寻优启动闸门**：严格遵循人类签核的双轨纪律，待 `Iter-2B` 跑通首个基础 Transformer（Qwen2.5-0.5B）并取得一手实测瓶颈数据后，再启动 `docs/arch_evolution/` 下一代前瞻寻优，杜绝脱离真实硬件数据的纸面空转。

