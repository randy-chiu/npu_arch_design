# 芯片与硬件总设计文档：芯片团队 3 类（9 席）Agent 分章设计框架

[TOC]

Status: **Stage 2 Hardware Master / 芯片团队总入口（承接架构规格总表 · 按 `2.1 ~ 2.3` 三类 9 席分章 · 统一四段式闭环）**
Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [ISA v1.0 规范（架构 1.2 产出）](../arch/specs/npu_isa_v1.md) · **2. 芯片设计（本页）** · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **阅读与写作规范**：本文档严格以 **`1.2 芯片微架构 & ISA 架构师` 的三大输出结论（① 微架构框图、② [表 2-5 4T/20T 芯片架构规格总表](architecture_rationale_4t_20t.md#24-核心结论三大权威产出微架构框图--4t20t-芯片规格总表--isa-v10)、③ [64-bit `ISA v1.0` 完整规范](../arch/specs/npu_isa_v1.md)）** 作为唯一锁定输入，按 **芯片团队 3 类（9 个专职 Agent 席位，`2.1 ~ 2.3`）** 独立成章。每个子模块 Agent 拿着这三项上游锁定目标去完成自己的模块详设、RTL 与实现，均遵循统一的 **四段式闭环（① 职责与目标 → ② 微架构/实现分析与风险 → ③ 核心结论与设计基线 → ④ 下一步工作计划）**。

---

## 零、 芯片团队编队、上游架构输入承接与章节归属（3 类 · 9 席）

**表 0-1：芯片团队 3 类（9 个专职席位）分工、代码仓目录与本文档章节归属总表**

| 芯片团队席位 | 负责硬件对象与核心职责 | 源码仓归属目录 | 本文档归属章节与独立模块详设（LLD）入口 | 当前状态 |
| :--- | :--- | :--- | :--- | :---: |
| **2.1 七模块并行 RTL**（总览 + `2.1a/2.1b/2.1c` 三并行 Worktree 组） | 独立承接 `1.2` 锁定规格与 ISA，分 3 个并行子域完成 7 大硬件子模块的 Level 2 MAS 详设、可综合 RTL 与模块自测：<br>• **总览与跨模块 Pinlist**：统一地址空间、19 条 P1 ISA 与 5 管道快照总线<br>• **`2.1a` 控制与前端组**：`Global CSU` + `Core Frontend`（无复位 `inst_mem` BRAM、4 级 Loop、`@AGU`、`16×4b` Event）<br>• **`2.1b` 访存与片上互联组**：`TMA_LD/ST`（4KB 拆包、`SLVERR` 排空）+ `L1 Crossbar`（4-BG×4-Bank 零冲突仲裁）<br>• **`2.1c` 张量与向量数据通路组**：`MXU`（3 级 `mac_pe` DSP/ASIC 流水、`PHYS_K0` 折叠、双 `ACC`）+ `PPU`（64b 五级重标定）+ `Vector ALU` | `rtl/global_csu/`、`rtl/core_frontend/`、`rtl/tma/`、`rtl/mxu/`、`rtl/ppu/`、`rtl/vector/`、`rtl/l1_xbar/` | **[第一章](#一-21-七模块并行-rtl7-席各子模块-mas-设计框架与接口契约)**<br>• **总览与 Pinlist**：[p1_mas_pinlist.md](../rtl/docs/p1_mas_pinlist.md)<br>• **`2.1a` 控制与前端**：[2.1a_frontend_csu_lld.md](../rtl/docs/2.1a_frontend_csu_lld.md)<br>• **`2.1b` TMA 与 L1 互联**：[2.1b_tma_l1xbar_lld.md](../rtl/docs/2.1b_tma_l1xbar_lld.md)<br>• **`2.1c` MXU / PPU / Vec**：[2.1c_mxu_ppu_vec_lld.md](../rtl/docs/2.1c_mxu_ppu_vec_lld.md) | Iter-1 已交付 · **v1.7 完备标杆** |
| **2.2 SoC 集成 & ASIC PPA 综合（1 席）** | `npu_top` / `npu_kv260_wrapper` 顶层集成、格雷码 AXI4 CDC 异步桥（100% `ASYNC_REG`）、**SoC 硬件 IP 客户集成指南**、Yosys 4T 满血 PPA & `ltp -noff` 深度审计 | `rtl/soc_top/`、`ppa/` | **[第二章](#二-22-soc-集成--asic-ppa-综合1-席顶层集成4t-yosys-综合与-20t-集群扩展)**<br>• **独立详设（含 IP 客户集成手册）**：[2.2_soc_integration_ppa_lld.md](../rtl/docs/2.2_soc_integration_ppa_lld.md) | Iter-1 已交付 · **v1.7 完备标杆** |
| **2.3 FPGA 物理实现与上板（1 席）** | 同一份 RTL 传入 `PHYS_K0=2/4` 折叠参数，完成 Kria KV260 Vivado 综合/布线/时序收敛（4 项硬断言）、Bitstream 打包、**KV260 硬件评估客户与 FAE 上板手册** | `fpga/kv260/` | **[第三章](#三-23-fpga-物理实现与上板1-席kv260-参数化折叠实现与实板入口)** · [5. FPGA 上板](fpga_bringup.md)<br>• **独立详设（含客户与 FAE 指南）**：[kv260_bringup_lld.md](../fpga/kv260/kv260_bringup_lld.md) | Iter-1 脚本/DTS 与 **v1.5 详设已交付**；实板 `待 G2-Board` |

### 0.1 锁定上游输入：承接 `1.2` 微架构师三大成果

芯片团队不重新定义架构，而是直接承接 **`1.2 芯片微架构 & ISA 架构师` 输出的三项权威基线**——① 顶层微架构框图、② [4T/20T/KV260 芯片架构规格总表（架构文档表 2-5）](architecture_rationale_4t_20t.md#24-核心结论三大权威产出微架构框图--4t20t-芯片规格总表--isa-v10)、③ [64-bit `ISA v1.0` 完整规范](../arch/specs/npu_isa_v1.md) 与 `arch/configs/` 硬件 `SSOT`；任何规格偏离均须走 `G1.5 ECO` 门禁。

![图 0-1：Edge-AI NPU Level 1 顶层芯片架构图（1× Global CSU + 1×~4× NPU Core）](assets/npu_core_l1_arch.svg)

**表 0-2：芯片设计核心输入参数速查（完整规格见架构文档表 5-1）**

| 硬件规格域 | Gen-1（4T 单核）锁定输入 | Gen-2（20T 四核）锁定输入 | 硬件实现强约束 |
| :--- | :--- | :--- | :--- |
| **顶层与阵列** | `1× Global CSU + 1× NPU Core`；`M0×K0×N0 = 16×8×16`（2,048 INT8 MAC @ 1.0 GHz） | `1× Global CSU + 4× NPU Core`（8,192 INT8 MAC @ 1.25 GHz） | 单核 RTL 100% 复用；支持 `PHYS_K0=2/4/8` 参数化折叠与 `gemv_fold_en=1` |
| **片上存储** | `L1`: **默认 `256 KB`**（可配 `512 KB`，32B/Line, 16 Banks = 4×4 BG, 聚合带宽 ≥1024 b/cyc）；`IBUF_A/B`: **默认各 `2 KB`**（可配 `4 KB`）；双 Bank `ACC`: `32 KB`（`0xC000/0xC800`, 512b） | 每核 `L1 512 KB` + **默认 `Shared L2 2 MB`**（可配 `4 MB`，8–16 Banks）+ 广播 NoC | 核内数据通路全部按 32B L1 Line 整倍对齐；`S0..S255`（1 KB）用 Compiled RF 宏 |
| **控制与 ISA** | 64-bit `ISA v1.0`（39 条正交原语，无核内 SU）；4 级 HW Loop、`@AGU0..7`、6-bit 分组 48b Shadow CSR、5 管道按值快照 FIFO、16×4b Event Scoreboard | 每核独立前端 + `Global CSU` 4 核 `BARRIER` 汇聚 | 全部 Opcode/CSR/位域由 `arch/configs/npu_isa_v1.jsonc` 自动生成 `.svh` |
| **总线与时钟** | **默认双 256b AXI4**（`Outstanding=16`）+ 32b AXI4-Lite + 48-bit 寻址；核内单时钟域 `clk_core` + AXI 异步 FIFO | 256b/核 AXI4（总 Outstanding=64）+ 128b LPDDR5X | 异步复位、同步释放；严禁跨时钟域无同步直连 |

---

## 一、 `2.1 七模块并行 RTL（7 席）`：各子模块 MAS 设计框架与接口契约

> **`2.1` 芯片核内微架构全套独立详细设计（Human-First LLD v1.3 完备标杆 · 点击直达）**：
> - **① `2.1` 核内全局微架构总览与跨模块 Pinlist 契约**：[rtl/docs/p1_mas_pinlist.md](../rtl/docs/p1_mas_pinlist.md)
> - **② `2.1a` 控制与前端子系统（`Global CSU` + `Core Frontend`）**：[rtl/docs/2.1a_frontend_csu_lld.md](../rtl/docs/2.1a_frontend_csu_lld.md)
> - **③ `2.1b` 访存引擎与片上互联子系统（`TMA_LD/ST` + `L1 Crossbar`）**：[rtl/docs/2.1b_tma_l1xbar_lld.md](../rtl/docs/2.1b_tma_l1xbar_lld.md)
> - **④ `2.1c` 张量与向量计算数据通路子系统（`MXU` + `PPU` + `Vector ALU`）**：[rtl/docs/2.1c_mxu_ppu_vec_lld.md](../rtl/docs/2.1c_mxu_ppu_vec_lld.md)

### 1.1 职责与目标
- **核心目标**：按“**先冻结 Level 2 MAS Pinlist 详设 → 再并进编码可综合 RTL → 与 4.1 HW DV 并行完成 L1 模块 UT**”的铁律，由 7 个专职 RTL 席位并行交付核内全部 7 大硬件子模块，确保与 `ISA v1.0`、`PV Model` 逐比特一致（Bit-Exact），且满足 `1.4` 设定的模块级面积/时序预算。
- **权责边界**：每个席位仅在自己的 `rtl/<module>/` 目录内开发；跨模块接口变更必须经 `1.2` 与 `2.2` 联合评审，严禁私自改接口位宽或握手语义。

### 1.2 微架构关键分析与并行边界风险

**表 1-1：7 大硬件子模块并行开发的核心微架构风险与防呆约束**

| 风险类别 | 涉及模块席位 | 核心微架构风险点 | 强制防呆与设计约束 |
| :--- | :--- | :--- | :--- |
| **控制面冒险与异常排空** | `Global CSU` + `Core Frontend` | 跨管道改写 Shadow CSR 引发 WAR 错乱；异常发生时 AXI 仍有在途读写直接断链挂死总线 | 发射拍强制将依赖的 Shadow CSR 与解析后 `@AGU` 地址**按值快照入 5 管道 FIFO**；异常必须先等在途 `R/BRESP` 排空再置位 IRQ |
| **非对齐尾块与 AXI 违规** | `TMA_LD/ST` | 非 16 对齐尾块 `WSTRB` 错误；单笔 AXI Burst 跨越 4KB 物理边界导致 KV260 PS 端口挂死 | 硬件强制 4KB 拆包状态机；L1 越界精确触发 `IRQ_L1_OOB`；接入 `faxi` 协议检查器零违例 |
| **阵列折叠与 W4A8 解包** | `MXU` | `PHYS_K0=2/4` 折叠时分复用导致控制状态机与满血 `PHYS_K0=8` 语义漂移；W4 极值 Scale 溢出 | `ARCH_K0=8` 逻辑节拍与 `PHYS_K0` 物理子拍严格解耦，对外接口零差异；`ACC` 双 Bank 乒乓与 `acc_en=0` 首块清零逐拍对齐 |
| **同 Bank 冲突与反压死锁** | `L1 Crossbar` + 全部 5 管道 | 5 管道并发访问同一 Bank Group 时丢数或循环依赖反压死锁 | Crossbar 固定/轮询公平仲裁 + 标准 `valid/ready` 反压（`valid` 拉高后不得撤销）；Bank 映射位与编译器 `l1_allocator.py` 100% 一致 |
| **数值精度与超越函数误差** | `PPU` + `Vector/SFU` | 定点舍入（RNE/RTZ）饱和偏差、大向量归约溢出、SFU 分段多项式 ULP 超限 | `VEC_REDUCE(SUM/SQSUM)` 内部强制 FP32 累加；SFU 严格对齐 `arch/specs/npu_isa_v1.md` 与 `arch/configs/npu_isa_v1.jsonc` 数值契约（`< 1–2 ULP`） |

### 1.3 核心结论：39 条 ISA 归属映射与 7 大子模块 MAS 骨架

#### （1）四层寄存器模型与 39 条 ISA → 7 模块归属映射

**表 1-2：39 条 `ISA v1.0` 指令家族与 7 大硬件子模块归属映射总表**

| `CLASS` | 指令家族与数量 | 阶段（P1/P2/P3） | 归属硬件子模块（对应下文 7 席 MAS 骨架） |
| :---: | :--- | :---: | :--- |
| `0x0` | **`SYS`（5 条）**：`NOP`、`SET_EVENT`、`WAIT_EVENT`、`BARRIER`、`HALT` | P1: 4 / P3: +1 | 席位 1 `Global CSU` & 席位 2 `Core Frontend` |
| `0x1` | **`LOOP`（4 条）**：`LOOP_BEGIN`、`LOOP_END`、`AGU_INIT`、`AGU_STEP` | P1: 4 | 席位 2 `Core Frontend` |
| `0x2` | **`CFG`（3 条）**：`CFG_SETI`、`CFG_SET`、`MOVI` | P1: 2 / P2: +1 | 席位 2 `Core Frontend` |
| `0x4` | **`TMA_LD`（4 条）**：`TMA_LOAD_2D`、`TMA_LOAD_IM2COL`、`TMA_RESIZE`、`TMA_GATHER` | P1: 1 / P2: +2 / P3: +1 | 席位 3 `TMA_LD & TMA_ST` |
| `0x5` | **`TMA_ST`（5 条）**：`TMA_STORE_2D`、`TMA_KV_APPEND`、`TMA_COPY_L1`、`TMA_TRANSPOSE`、`TMA_SCATTER` | P1: 2 / P2: +2 / P3: +1 | 席位 3 `TMA_LD & TMA_ST` |
| `0x6` | **`MXU`（1 条）**：`MXU_GEMM` | P1: 1 | 席位 4 `MXU` |
| `0x7` | **`PPU`（2 条）**：`PPU_STORE`、`ACC_RESCALE` | P1: 1 / P2: +1 | 席位 5 `PPU` |
| `0x8–0x9` | **`VEC / VEC_EXT`（15 条）**：算术/比较选择/转换量化/重排 + `VEC_REDUCE`/`VEC_TOPK`/`VEC_SFU` | P1: 8 / P2: +6 / P3: +1 | 席位 6 `Vector & SFU` |
| — | **片上存储与互连底座（四层寄存器 L1/ACC/LUT/S/AGU/CSR）** | P1–P3 | 席位 7 `L1 Crossbar` & 席位 2 `Core Frontend` |

#### （2）7 大硬件子模块已冻结微架构核心参数总表（内部白盒详图与逐拍流水线直达各分册 LLD）

**表 1-3：7 大硬件子模块内部缓冲/队列深度、状态机与白盒详图索引表（`Iter-1` 实测冻结基线）**

| 席位与硬件子模块 | 核心内部存储 / 队列容量与位宽 | 主控 FSM 与流水线特性 | 详细内部白盒详图与逐拍时序入口 |
| :--- | :--- | :--- | :--- |
| **席位 1 · `Global CSU`**<br>(`rtl/global_csu/`) | `EXT_BASE[0..7]`（`8×48b`）、`64b` 周期 + `5×32b` 管道忙 PMU、`WDT` 计数器、`32b` AXI4-Lite 从口 | 6 态控制与两阶段排空 FSM（`ST_IDLE/RUN/HALT/FAULT/FAULT_DRAIN/RESET_DRAIN`），排空期对外伪装 `RUN` 防页释放踩脏 | [2.1a 详设（含 `DOORBELL→HALT` 白盒图解走查 第 7 章 & 第 3 章）](../rtl/docs/2.1a_frontend_csu_lld.md) |
| **席位 2 · `Core Frontend`**<br>(`rtl/core_frontend/`) | **`InstBuf`: `512×64b` = `4 KB` 无复位 `1RW` 同步 BRAM**；4 级 Loop 栈；8 槽 `@AGU0..7`；`Scalar RF` `256×32b` (`1 KB`)；**5 条深度为 `8` 的按值快照命令 FIFO**（`LD 8×184b` / `ST 8×202b` / `MXU 8×118b` / `PPU 8×244b` / `VEC 8×127b`，共 `7,000 b`）；`16×4b` 事件计分板 | 6 态取指/重填 FSM + `pc_next` 组合前瞻预取实现 `1.0 IPC` 零气泡循环跳转；支持 `>512` 条跨窗重填与队头本地 `WAIT/SET_EVENT` 闭环 | [2.1a 详设（含 `TMA_LOAD_2D / LOOP_END` 白盒图解走查 第 7 章 & 第 4–6 章）](../rtl/docs/2.1a_frontend_csu_lld.md) |
| **席位 3 · `TMA_LD & TMA_ST`**<br>(`rtl/tma/`) | 3 颗纯组合 `axi4_4kb_splitter`；`LD` / `ST` 各配 **`512-bit (64 B)` 双行移位拼装缓冲**；`RID[3]` 静态读响应路由（Iter-1 单突发串行态；Iter-2A `OPT-I2-01 / OPT-I2-03` 扩 `Outstanding=16` 全流水） | 全双工 `IFETCH / TMA_LD / TMA_ST / TMA_COPY_L1` 四子引擎；任意 1B 非对齐起址 + 行尾 `zpad` + `WSTRB` 裁边 + `ld_discard_mode` 防 `SLVERR` 死锁 | [2.1b 详设（含 `TMA_LOAD_2D / TMA_COPY_L1` 图解走查 §1.4 & 第二~三章）](../rtl/docs/2.1b_tma_l1xbar_lld.md) |
| **席位 4 · `MXU` & `ACC`**<br>(`rtl/mxu/`) | **`IBUF_A`: `64×256b = 2 KB` 条带缓冲**；**`IBUF_B`: `2×1024b (2×128 B)` 乒乓缓冲**；**`256×mac_pe` 3 级 DSP48E2/ASIC 流水阵列**（`AREG/BREG → MREG → 平衡归约树+PREG`，无异步复位，`ltp=37/57`）；**`PREG (1 KB) + 后台 aux_reg (1 KB)`**；**`2×256×512b = 32 KB` 双 Bank 单口 `ACC` SRAM** | 6 态主控 FSM（`IDLE/CHK_BOUNDS/FILL_A/PRELOAD_ACC/COMPUTE/DRAIN_WAIT`）+ 后台 `IBUF_B` 预取与 `16` 拍 `ACC` 刷回重叠；`D_pipe=3` 稳态 `1 step/cyc` | [2.1c 详设（含 `MXU_GEMM` 图解走查 §2.5 & §6.1 具象时序算例）](../rtl/docs/2.1c_mxu_ppu_vec_lld.md) |
| **席位 5 · `PPU`**<br>(`rtl/ppu/`) | `256-Ch` 参数缓冲（`Bias 256×32b` + `Scale/ZP`）；`512-bit` `ACC` 异 Bank 专用读口；`16 B` 半行 `WSTRB` 写口 | `64-bit` 中间精度五级融合出站（`Bias → Scale/RNE/RTZ+ZP → Act → ResAdd → Sat`）；Iter-1 `4 cyc/row` 功能态 → Iter-2A 满血 `1 cyc/row` 三级全流水 | [2.1c 详设（含 `PPU_STORE` 图解走查 §4.5 & §6.2 具象流程）](../rtl/docs/2.1c_mxu_ppu_vec_lld.md) |
| **席位 6 · `Vector & SFU`**<br>(`rtl/vector/`) | `16-Lane` INT8 / `8-Lane` INT32 SIMD 数据通路（复用 `1-Lane` 32b 标量 ALU）；Iter-2B 增配 `4 KB LUT_SRAM` (`0xE000–0xEEFF`) 与 `V_MASK` | 地址窗口自动切换 `L1` SIMD 与 `S0..S255` 标量模式；支持 `row_bcast_en` 行广播与逐字节尾块 `WSTRB` 保护 | [2.1c 详设（含 `VEC_*` 图解走查 §5.5 & §6.2 尾块流程）](../rtl/docs/2.1c_mxu_ppu_vec_lld.md) |
| **席位 7 · `L1 Crossbar`**<br>(`rtl/l1_xbar/`) | **`256 KB`（`8,192×32 B`）= `4 BG × 4 Bank × 16 KB` 单口同步 SRAM**；9 主端口（`M0..M8`，聚合峰值 `512 B/cyc`） | 前置组合 `L1_OOB`（`>=0x2000`）硬封锁 + 16 路 Per-Bank 无饥饿 RR 仲裁 + `M3/M4` `4-Line (128 B)` 原子全赢授权 | [2.1b 详设（第四章）](../rtl/docs/2.1b_tma_l1xbar_lld.md) |

> **存储搬运硬件实现边界**：`DDR ↔ L1`（显式 `TMA_LD/ST`）、`L1 → IBUF_A/B → 阵列`（`MXU` 内部硬件自动预取，不暴露 ISA 指令）与 `ACC → L1`（显式 `PPU_STORE` 融合写回）的权威微架构契约定义见 [架构总设计 2.4 节](architecture_rationale_4t_20t.md#24-核心结论三大权威产出微架构框图--4t20t-芯片规格总表--isa-v10)，7 席 RTL 必须严格遵循。

### 1.4 下一步工作计划（`2.1 七模块并行 RTL`）
- **`Iter-0`**：全员评审签核 `ISA v1.0` 与 `arch/configs/` 硬件 `SSOT`。
- **`Iter-1`（MLP 闭环）**：7 席并行冻结 P1 **MAS Pinlist**（经独立红队审查）→ 并行交付 P1（~14 条指令）RTL 与自测。
- **`Iter-2A / 2B`（视觉 + LLM）**：依次补齐 P2 视觉（Im2Col/Resize/DWConv）与 LLM（W4A8/GEMV 折叠/FlashAttn/SFU/KV_APPEND）全量 35 条 RTL。

---

## 二、 `2.2 SoC 集成 & ASIC PPA 综合（1 席）`：顶层集成、4T Yosys 综合与 20T 集群扩展

> **模块独立详细设计（含 SoC 硬件 IP 客户集成指南 · Human-First LLD v1.3 完备标杆）直达**：[rtl/docs/2.2_soc_integration_ppa_lld.md](../rtl/docs/2.2_soc_integration_ppa_lld.md)

### 2.1 职责与目标
- **核心目标**：将 7 大核内子模块集成为标准 `npu_core_top` 与 `npu_soc_top`，统一 AXI4/AXI4-Lite 互联、时钟复位树与跨时钟域（CDC）异步桥；独立产出 **4T 完整规格（`16×8×16`）Yosys ASIC PPA 综合报告** 回填 `1.4` 闭环；并在 `Iter-3B` 主导 Gen-2（20T）四核集群与 `Shared L2 / Broadcast NoC` 物理集成。
- **权责边界**：`rtl/soc_top/` 与 `ppa/` 综合脚本唯一 Owner；对任何子模块的顶层接口违例、Lint 警告或面积超标拥有集成退回权。

### 2.2 顶层互联、CDC 与 ASIC PPA 综合关键风险分析
1. **跨时钟域（CDC）与异步复位风险**：核内坚持单时钟域 `clk_core`，所有外部 AXI4/AXI-Lite 接口在 `soc_top` 边界统一过标准格雷码异步 FIFO，消除核内多时钟域 STA 灾难。
2. **KV260 折叠态 vs. ASIC 满血态混淆风险**：KV260 上板采用 `PHYS_K0=2/4` 折叠网表，**绝不能拿折叠态 FPGA 资源去反推 ASIC 4T 面积**；必须由 `2.2` 独立运行 Yosys 4T 满血（`PHYS_K0=8`）综合与 Verilator 双配置（`PHYS_K0=8` 与 `PHYS_K0=2/4`）互验。
3. **20T 四核广播死锁风险**：Gen-2 权重多播广播至 4 核时，若某核 L1 反压停顿可能拖垮全局 NoC，必须在 NoC 入口为每核设置独立信用缓冲或超时解耦机制。

### 2.3 核心结论：4T 单核集成基线、20T 集群骨架与 ASIC PPA 综合台账

#### （1）4T 单核 `npu_soc_top` 集成基线（`rtl/soc_top/`）
- **顶层端口**：32-bit AXI4-Lite Slave（接 `Global CSU`）、双 256-bit（或单 512-bit）AXI4 Master（48-bit 地址、`Outstanding=16`）、1-bit `irq_out`、`clk_core / clk_axi / rst_n`。
- **双模式构建契约**：同一份 `npu_soc_top.sv` 仅通过顶层参数 `PHYS_K0 ∈ {8, 4, 2}` 分别服务 **4T 满血仿真/Yosys 综合** 与 **KV260 FPGA 折叠上板**。

#### （2）Gen-2（20T）四核集群与 `Shared L2` / 广播 NoC 骨架（`待 Iter-3B 填充`）
- 100% 复用 `npu_core_top` RTL 复制 4 份，核外新增 4 项组件：① `2–4 MB` 多 Bank `Shared L2`；② 读合并（Read Coalescing）与权重多播广播 Cluster NoC；③ `Global CSU` 4 核 `BARRIER` 硬件汇聚矩阵；④ 128-bit LPDDR5X 适配与每核独立时钟门控。

#### （3）4T 满血版 Yosys 0.71 ASIC PPA 与逻辑深度（`ltp -noff`）实测综合台账（`Iter-1 v1.6` 实测回填，完整账单见 [2.2 详设表 4-3](../rtl/docs/2.2_soc_integration_ppa_lld.md) 与 [Yosys PPA/LTP 实测报告](../ppa/gen1_4t_yosys_ppa_ltp_report.md)）

**表 2-1：4T 完整规格（`16×8×16`, `PHYS_K0=8`）Yosys 0.71 综合实测、`ltp -noff` 逻辑深度与 Lint/CDC 审计台账**

| 模块名称 | `1.4` Gen-1 全量预算（kGE） | Yosys 0.71 `Iter-1 v1.6` 同口径原语 / 折算门数 | `$mem_v2` 实测 → Gen-1 预算 | Yosys `ltp -noff` 深度 / 时序状态 | Lint / CDC / Latch 审计与余量 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Global CSU` + `Core Frontend` | **160 kGE**（140–180） | `45,716 cells` / **`~46 kGE`** | **`2` 块 (`5 KB`)** → `5 KB` | `CSU=30` · `FE=120` *(STA 待补)* | **`0 $_DLATCH / 0 Warn`**（`inst_mem` 同步宏省 `-73.1%`，余 `~114 kGE`） |
| `TMA_LD & TMA_ST` | **275 kGE**（240–310） | `365,381 cells` / **`~195 kGE`** | `0` 块 → `Line FIFO` | `TMA=248` *(Phase 2A-1 拆拍)* | **`0 $_DLATCH / 0 Warn`**（余 `~80 kGE` 供 `OPT-I2-01/03` + `Im2Col`） |
| `MXU`（`16×8×16` 3 级 `mac_pe` + W4A8） | **1,400 kGE**（1,250–1,550） | `1,783,405 cells` / **`~1,250 kGE`** | **`2` 块 (`32 KB`)** → `36 KB` | **`mac_pe=37/62` · `mxu_top=57/62`** *(较旧 119 降 -52.1%)* | **`0 $_DLATCH / 0 Warn`**（3 级 DSP/ASIC 流水 + 无异步复位；G3 行列共享可再省 `~170 kGE`） |
| `PPU` + `Vector/SFU`（16-lane） | **450 kGE**（380–520） | `356,047 cells` / **`~225 kGE`** | `0` 块 → `4 KB` (`LUT`) | `PPU=174` · `VEC=168` *(Phase 2A-1 拆拍)* | **`0 $_DLATCH / 0 Warn`**（余 `~225 kGE` 供 `OPT-I2-02/05` + `FP16/SFU`） |
| `L1 Crossbar` + `soc_top` | **250 kGE**（210–290） | `161,645 cells` / **`~105 kGE`** | **`16` 块 (`256 KB`)** → `256 KB` | `Xbar=128` *(Phase 2A-1 优化)* | **`0 $_DLATCH / 100% ASYNC_REG`**（开 `CDC=1` 约 `~123 kGE`，余 `>120 kGE`） |
| **4T 单核总计** | **2,535 kGE（2.22–2.85 MGE）** | **`2,712,194 cells` / `~1,821 kGE`（71.8%）** | **`20` 块 (`293 KB`) → `301 KB`** | **目标 1.0 GHz** *(MXU 已收敛，余项 Phase 2A-1 拆拍)* | **`0 $_DLATCH / 0 Error / 100% ASYNC_REG`；预留 `~714 kGE` 供 Iter-2A/2B** |

### 2.4 下一步工作计划（`2.2 SoC 集成 & ASIC PPA 综合`）
- **`Iter-1`**：完成 4T 单核 `npu_soc_top.sv` 顶层集成、时钟/复位树、Lint/CDC 流水线，以及 Verilator 双配置（`PHYS_K0=8` 与 `PHYS_K0=2`）冒烟综合。
- **`Iter-2B`**：交付完整 4T（`16×8×16`）Yosys ASIC PPA 综合报告（填充表 2-1），联动 `1.4` 完成 4T PPA 闭环复盘。
- **`Iter-3B`**：完成 20T 四核集群 + Shared L2 / Broadcast NoC 集成与集群级综合评估。

---

## 三、 `2.3 FPGA 物理实现与上板（1 席）`：KV260 参数化折叠实现与实板入口

### 3.1 职责与目标
- **核心目标**：基于同一份 RTL 代码仓，通过顶层编译期参数 `PHYS_K0=2/4` 在 **AMD Kria KV260（XCK26）** 上完成 Vivado 综合、布局布线、时序收敛（`WNS ≥ 0`）、Bitstream 与设备树（`.dts`）打包，配合 `3.3` 与 `4.4` 完成 `LinuxUioBackend` 实板 Bit-Exact Bring-up。
- **权责边界**：`fpga/kv260/` 唯一 Owner；严禁为过 FPGA 时序而修改架构指令语义或破坏 `.npub` 二进制兼容性。

### 3.2 KV260 资源容量与时序收敛风险分析
1. **DSP48E2 与 LUT 资源天花板**：XCK26 拥有 `1,248` 颗 DSP48E2 与 `117K` LUT；若强塞满血 2,048 MAC（`PHYS_K0=8`）必爆仓。通过 `PHYS_K0=2`（Iter-1 冒烟，512 MAC）→ `PHYS_K0=4`（Iter-3A 终验，1,024 MAC）静态折叠，同时保持 **L1（256 KB 满血）与双 Bank `ACC`（32 KB）100% 映射至 URAM/BRAM**，既保资源余量又保证 `.npub` 零修改通用。
2. **PS–PL 真实系统坑早暴露**：不在最终阶段才首次上板；锁定 **Iter-1 末尾即以 `PHYS_K0=2 @ 100 MHz` 首次 KV260 上板冒烟**，尽早扫雷 Vivado Block Design、AXI4 跨 4KB、UIO 中断与 ARM Cache 一致性。

### 3.3 核心结论：KV260 折叠基线与完整上板手册入口
- 完整的 KV260 硬件资源拆解、ZynqMP PS–PL 互联框图、Vivado 流程、`LinuxUioBackend` 协同及实测台账详见专项主文档：**[5. FPGA 仿真与上板指南（Kria KV260）](fpga_bringup.md)**。

### 3.4 下一步工作计划（`2.3 FPGA 物理实现与上板`）
- **`Iter-1 末尾`**：拉通 `PHYS_K0=2 @ 100 MHz` Vivado 综合/布线（WNS ≥ 0），交付首个 Bitstream 与 `.dts` 完成实板 MLP 冒烟。
- **`Iter-3A`**：切换 `PHYS_K0=4 @ 150–200 MHz` 完成时序收敛与资源审计，配合 `4.4` 完成视觉（YOLOv8s）+ 3B LLM 实板 Bit-Exact 终验。

---

## 四、 算法→架构优化活文档与历史归档索引

### 4.1 算法/场景分解到架构优化活文档摘要
完整评审记录持续维护于 **[algo_to_arch_optimization.md](algo_to_arch_optimization.md)**：

**表 4-1：算法/场景分解到架构优化活文档摘要（与硬件实现状态对照）**

| 编号 | 业务场景 / 算法算子 | 架构优化 / 微架构机制 | 决策状态 |
| :--- | :--- | :--- | :---: |
| **OPT-01** | FlashAttention | `PPU → Vector` 硬旁路 vs. `PPU → L1` Ping-Pong 解耦 | **`Defer`**（待 CA 实测 >10% 再开） |
| **OPT-02** | LLM Decode 带宽墙 | 随路 **W4A8** 权重在线反量化 | **`Adopt`** |
| **OPT-03** | 视觉 CNN Conv2D | **`TMA_LOAD_IM2COL`** 3D/4D Stride AGU 复用 MXU | **`Adopt`** |
| **OPT-04** | 4T→20T 面积收敛 | `1× Global CSU` + 4 级 HW Loop + `@AGU`（去核内 SU） | **`Adopt`** |
| **OPT-05** | 多模态混合访存 | **L1 统一多 Bank 池** + Crossbar 仲裁兜底 | **`Adopt`** |
| **OPT-06** | 大矩阵持续吞吐 | **双缓冲 `ACC` + 轻量 `IBUF_A/B` Skew FIFO** | **`Adopt`** |
| **OPT-07** | LLM 长上下文 KV-Cache | **`TMA_KV_APPEND`** 同步自增追加写回原语 | **`Adopt`** |
| **OPT-08** | 跨 SKU 与 FPGA 适配 | 全模块参数化规格体系（见 [参数化规格指南](chip_parameterized_spec.md)） | **`Adopt`** |

### 4.2 历史 Phase-0 / v0 原型归档说明
早期 `npu_v0` / Transformer v0 原型 RTL 与旧文档已统一只读归档至仓库根目录 **`archive/v0_legacy/`**，不再参与新主线编译与文档站渲染；芯片团队正式 `Iter-0/1` 开发一律在全新干净目录 **`rtl/`**、`ppa/` 与 `fpga/kv260/` 中展开。
