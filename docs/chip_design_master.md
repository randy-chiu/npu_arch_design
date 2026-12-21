# 芯片与硬件总设计文档：微架构冻结后的 RTL 物理实现、PPA 收敛与上板指南

[TOC]

Status: **Stage 2 Hardware Implementation Master / 芯片硬件总入口（严格遵循 `npu-design-doc` v2.1 自顶向下第一性原理递归四步法）**
Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [ISA v1.0 规范](../arch/specs/npu_isa_v1.md) · **2. 芯片设计（本页）** · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **上下游职责边界（架构 vs. 芯片设计）**：顶层与 4 大核内子系统微架构框图（[架构文档 图 1-1/1-2、图 2-3、图 3-2、图 4-1、图 4-3](architecture_rationale_4t_20t.md)）、[4T/20T/KV260 芯片架构规格总表（架构表 5-1）](architecture_rationale_4t_20t.md#51-冻结交付一gen-14t-gen-220t-kv260-芯片架构规格总表) 以及 [64-bit `ISA v1.0` 完整规范](../arch/specs/npu_isa_v1.md) 全部由架构阶段冻结并作为本文档的**唯一输入**。本文档聚焦**微架构锁定后的内部 RTL 编码实现、SRAM 宏推断、关键路径流水与折叠、跨模块握手防呆、Yosys 4T 满血 PPA/深度收敛，以及 KV260 折叠上板路径**。

---

## 第一章（Level 0）：微架构落 RTL 的四大工程墙、业界范式与总体实现骨架

### 1.1 我们要解决什么问题？（What & Why：从冻结微架构到可综合、可上板 RTL）

微架构图画得再干净，只要直接落成 SystemVerilog RTL，就会立刻撞上四堵物理与工程硬墙：
1. **SRAM 变触发器（FF）的面积爆炸墙**：`301 KB` 片上存储里任何一块大容量数组（哪怕仅 `4 KB InstBuf`）只要不小心带上异步复位或组合多口读，综合工具就会把 SRAM 拆成数万个触发器，逻辑门数瞬间爆表。
2. **高频组合逻辑深度墙**：`16×8×16` 矩阵乘归约树、AXI 4KB 拆包地址算术、16-Bank L1 Crossbar 仲裁若写成单拍 `always_comb`，ASIC 根本跑不到 `1.0 GHz`（Yosys `ltp` 逻辑深度超百级），KV260 FPGA 也无法过 `150–200 MHz` 时序收敛。
3. **同一份 RTL 跨 4T ASIC 与 KV260 FPGA 的物理折叠墙**：KV260（XCK26）全片仅有 `1,248` 颗 DSP48E2，塞不下满血 `2,048` INT8 MAC；若为 FPGA 另叉一套 RTL，软硬件验证与二进制兼容立即分裂。
4. **多管道并发握手与异常排空死锁墙**：5 条异步管道并发抢占 16-Bank L1 与双 AXI4 通道，一旦出现 `valid` 撤回、4-Line 组读部分授权或 `SLVERR` 发生时未抽干在途事务，就会在实板上挂死整条 ZynqMP PS 总线。

**全目标先行与分阶段实施范围**：本芯片设计一次性锚定 **同一份可综合 SystemVerilog 源码** 覆盖三大物理目标——① **AMD KV260 FPGA**（`PHYS_K0=2/4 @ 100–200 MHz`）；② **Gen-1 4T 单核 ASIC**（`16×8×16 @ 1.0 GHz`，`≤2,535 kGE`，`301 KB` SRAM）；③ **Gen-2 20T 四核集群 ASIC**（`4×` 同构核 + `Shared L2` + 广播 NoC `@ 1.25 GHz`）。当前处于 `Iter-1 v1.6`（P1 整数全栈打通、4T 满血 Yosys `~1,821 kGE`、`0 $_DLATCH`），后续经 `Iter-2A`（四引擎全流水化 + 深度拆拍 + 视觉）与 `Iter-2B`（W4A8 + FP16/SFU）收敛至全功能 4T 终态。

### 1.2 业界怎么做 & 我方环境的异同？（RTL 实现范式对比）

**表 1-1：业界主流 NPU RTL 实现范式对比与我方选型理由**

| 业界范式 | 代表项目 | 优点 | 与我方约束的冲突点 | 我方选型 |
| :--- | :--- | :--- | :--- | :---: |
| **高级硬件生成器（Chisel / FIRRTL）** | UC Berkeley Gemmini | 参数化生成灵活，适合学术快速探索 | 生成的 Verilog 晦涩难读，Vivado DSP48E2/BRAM 推断与时序反标排障成本高，违背人类可审查铁律 | **舍弃** |
| **重型宏预处理手写 Verilog** | NVIDIA NVDLA | 工业级可综合、PPA 高度可控 | 私有宏模板系统厚重、纯 CNN 数据通路僵硬 | **吸收其可综合纪律** |
| **标准可综合参数化 SystemVerilog + SSOT 自动派生** | **本芯片方案** | 人类与 AI 均能直接按白盒 LLD 逐行审查；一套源码经 `PHYS_K0` 与 `AXI_DATA_W` 兼顾 ASIC 与 KV260；全部 Opcode/CSR 由 `arch/configs/` 自动派生 `.svh` | 需严格遵守统一的 SRAM 推断、DSP 流水、复位与 CDC 编码红线 | **采纳** |

### 1.3 我方总体实现骨架与“Target vs. Iter-1”阶段偏差台账

全部 RTL 按 **“1 套 SSOT 头文件 + 7 大核内子模块 + 1 层 SoC/CDC 顶层封装 + 1 套 KV260 FPGA 包装”** 严格隔离目录（`rtl/global_csu/`、`rtl/core_frontend/`、`rtl/tma/`、`rtl/l1_xbar/`、`rtl/mxu/`、`rtl/ppu/`、`rtl/vector/`、`rtl/soc_top/`、`fpga/kv260/`），模块间端口与 5 管道快照结构体唯一冻结于 [核内全局 Pinlist 与跨模块握手契约](../rtl/docs/p1_mas_pinlist.md)。

为杜绝“架构锁定目标”与“当前 Iter-1 阶段性实现”口径混淆，下表显式登记全部阶段偏差与收敛排期：

**表 1-2：Gen-1 架构锁定目标（Target）vs. Iter-1 RTL 实现偏差与演进收敛台账**

| 模块与参数项 | Gen-1 架构锁定目标（[架构表 5-1](architecture_rationale_4t_20t.md#51-冻结交付一gen-14t-gen-220t-kv260-芯片架构规格总表)） | Iter-1 当前 RTL 实现态（P1 v1.6 实测） | 产生偏差的工程原因 | 收敛排期与优化单 |
| :--- | :--- | :--- | :--- | :---: |
| **`MXU · IBUF_A`** | **`2 KB`**（`2×1 KB` 乒乓同步 SRAM 宏，单半区 8 拍 = `1 KB`，跨 `K_t>128` 零停顿流式预取） | **`2 KB`**（`64×256b` FF 条带缓冲；`K_t≤128` 快模式常驻复用，`K_t>128` 退化逐行慢模式） | Iter-1 优先打通小规模 MLP 功能闭环，暂用 FF 简化控制（多占 `~90 kGE` 逻辑） | **Iter-2A Phase 2A-1** (`OPT-I2-04`) |
| **`MXU · IBUF_B`** | **`2 KB`**（`2×1 KB` 乒乓 SRAM 宏，含 W4A8 随路分组反量化与 Skew 缓冲） | **`2×128 B = 256 B`**（双 1,024b 槽乒乓寄存器，后台预取 1 砖 `8×16` INT8 权重） | Iter-1 仅实现 INT8、无 W4A8 解包，2×128 B 足以在单拍 4-Line 组读下实现算/取重叠 | **Iter-2B**（随 W4A8 同步扩至 `2 KB`） |
| **`TMA_LD / TMA_ST`** | 双 256b AXI4，`Outstanding=16` 全流水长突发（目标 `1 cyc/32B`） | 单突发串行 FSM（`TMA_LD 2.13` / `TMA_ST 5 cyc/32B`；`tma_top ltp=248`） | Iter-1 优先保证 4KB 拆包、1B 非对齐与 `SLVERR` 排空 100% 协议零违例 | **Iter-2A Phase 2A-1** (`OPT-I2-01 / 03`) |
| **`PPU`** | 3 级真流水（稳态 `1 cyc/半行 = 16 B/cyc`）+ `ACC_RESCALE` + FP16/BF16 出站 | 串行 FSM（无残差 `4` / 含残差 `6 cyc/半行`），仅 INT8 出站 | Iter-1 优先确保 64-bit 中间精度五级算术与 RNE/RTZ 位级对齐 `PV Model` | **Iter-2A Phase 2A-1** (`OPT-I2-02`) |
| **`Vector & LUT_SRAM`** | `16-Lane` 全流水 SIMD（`32 B/cyc`）+ FP16/BF16/FP32 + **`4 KB LUT_SRAM`**（`8×512 B`） | 串行 FSM（`4/6 cyc` 完成 16×INT8 或 8×INT32），`0 KB LUT_SRAM`（共 `293 / 301 KB`） | Iter-1 仅实现 P1 整数四则与标量复用，超越函数与浮点属 P2 范围 | **Iter-2A** (`OPT-I2-05`) + **Iter-2B** |

### 1.4 递归拆解总纲与本域子文档父子导览（1-to-1 映射）

围绕 1.1 节的四大物理工程墙，下文按 `痛点反例 → 业界做法与我方约束 → 先图后文精确落盘` 逐章展开四个核心子问题：
1. **第二章（存储物理映射与零锁存器编码）**：如何保证 `301 KB` 片上存储 100% 推断为 SRAM 宏（`$mem_v2` / BRAM / URAM）、杜绝 FF 爆炸与隐式锁存器？
2. **第三章（高频关键路径流水与 `PHYS_K0` 参数化折叠）**：如何用 3 级 `mac_pe` 流水与 `k_sub_base` 折叠让同一份 RTL 同时满足 ASIC `1.0 GHz` 与 KV260 `1,248` DSP 约束？
3. **第四章（跨模块握手、原子仲裁与异常排空安全）**：如何从 RTL 编码机制上根绝 5 管道 WAR、4-Line 活锁、AXI 跨 4KB 挂死与 `L1_OOB` 脏写？
4. **第五章（SoC 顶层集成、Yosys 4T PPA/LTP 闭环与 KV260 上板路径）**：如何把 7 大核内模块封装成双时钟域 `npu_top`、完成 4T 满血综合审计并平滑推向 KV260 实板与 20T 集群？

本总览（父文档）聚焦跨模块编码红线、物理实现原则与全芯片 PPA 收敛；左侧目录树下的 `2.1 ~ 2.5` 是各硬件子系统的 **Coding-Ready 独立详设（子文档）**（KV260 上板详设唯一归属顶层栏目 **[5. FPGA 上板](fpga_bringup.md)**，不在本栏重复挂载）：

**表 1-3：`2. 芯片设计` 父文档（总览）与下属子文档（`2.1 ~ 2.5`）1-to-1 父子映射导览表**

| 左侧目录编号与子文档 | 承接本总览章节 | 子文档核心定位与展开深度 |
| :--- | :---: | :--- |
| **[2.1 核内全局 Pinlist 与跨模块接口](../rtl/docs/p1_mas_pinlist.md)** | 第一章 / 第四章 | 核内统一地址空间、全模块端口位宽、`valid/ready` 握手与 5 管道按值快照结构体总表 |
| **[2.2 控制与前端详设 (CSU/FE)](../rtl/docs/2.1a_frontend_csu_lld.md)** | 第二章 / 第四章 | `Global CSU` MMIO/两阶段排空复位与 `Core Frontend`（无复位 `InstBuf`、4 级 Loop、`@AGU`、`16×4b` Event）逐拍详设 |
| **[2.3 访存与片上互联详设 (TMA/Xbar)](../rtl/docs/2.1b_tma_l1xbar_lld.md)** | 第二章 / 第四章 | `TMA_LD/ST`（4KB 拆包、`64 B` 对齐、`SLVERR` 抽干）与 `16-Bank L1 Crossbar`（4-BG 原子组读）逐拍详设 |
| **[2.4 张量与向量详设 (MXU/PPU/Vec)](../rtl/docs/2.1c_mxu_ppu_vec_lld.md)** | 第二章 / 第三章 | `MXU`（3 级 `mac_pe`、`PHYS_K0` 折叠、双体 `ACC`）、`PPU`（64b 五级重标定）与 `Vector ALU` 逐拍详设 |
| **[2.5 SoC 集成、IP 客户指南与 PPA](../rtl/docs/2.2_soc_integration_ppa_lld.md)** | 第五章 | `npu_top` 双时钟域格雷码 CDC、外部 SoC IP 客户集成指南与 Yosys 4T 满血 PPA/LTP 详账 |

---

## 第二章（Level 1 · 子问题一）：存储物理映射与零锁存器编码

### 2.1 子问题痛点与具体反例
- **反例（异步复位清零大数组导致面积暴涨 3.7×）**：在 Iter-1 早期，`Core Frontend` 中的 `InstBuf`（`512×64b = 4 KB`）若在 `always_ff @(posedge clk or negedge rst_n)` 中带 `for (i=0; i<512; i++) mem[i] <= '0;`，Yosys 与 Vivado 会立即放弃 BRAM/SRAM 推断，转而综合出 `32,768` 个离散触发器与巨型多路选择器——将 `inst_mem` 改造为无复位同步读写模板后，前端逻辑面积直接锐减 **`-73.1%`**。
- **反例（隐式锁存器与 X 态穿透）**：`always_comb` 漏写默认分支会综合出 `$_DLATCH`，破坏静态时序分析（STA）；无复位的数据通路寄存器若未被有复位的 `valid` 信号门控，复位后首拍 X 态会直接穿透至 SRAM `we` 写使能或 AXI 控制线。

### 2.2 业界做法与我方约束权衡
- **ASIC 工艺库直例化 vs. 行为级可推断宏 + Wrapper 封装**：直接写死某家 Foundry SRAM 宏会让 Verilator 仿真与 KV260 Vivado 综合全部失效；而纯行为级数组如果不立编码红线又极易退化为 FF。
- **我方折中方案**：所有大容量片上存储（`≥ 1 KB` 或 `≥ 8,192 bit`）统一采用**纯同步写 + 同步 1 拍读、无阵列复位**的可综合 SystemVerilog 模板，外加 `(* ram_style = "block" | "ultra" | "distributed" *)` 属性，并在包装层预留 `` `ifdef ASIC_MACRO `` 与 `SD/DSLP` 低功耗脚——一份代码同时通过 Yosys `$mem_v2` 审计、Vivado BRAM/URAM 推断与未来 ASIC 宏替换。

### 2.3 我方精确编码规范与 `301 KB` 存储映射台账

**表 2-1：全核 `301 KB` 片上存储物理映射规范与 Yosys `$mem_v2` / KV260 推断台账**

| 片上存储体 | 架构容量（Byte-first） | 物理组织与位宽 | 复位策略 | Yosys 目标 / Iter-1 实测 | KV260 目标介质 |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **`L1` 16-Bank Scratchpad** | **`256 KB`** *(2 Mb)* | `16 × (512 × 256b)`（4 BG × 4 Bank） | **无阵列复位** | `16×$mem_v2`（实测 `16` 块 PASS） | URAM288 / BRAM36 |
| **`ACC` Dual-Bank** | **`32 KB`** *(256 Kb)* | `2 × (256 × 512b)`（双体异 Bank） | **无阵列复位** | `2×$mem_v2`（实测 `2` 块 PASS） | BRAM36 |
| **`InstBuf` 指令预取缓存** | **`4 KB`** *(32 Kb)* | `512 × 64b`（1RW） | **无阵列复位** | `1×$mem_v2`（实测 `1` 块 PASS） | BRAM36 |
| **`Scalar RF` (`S0..S255`)** | **`1 KB`** *(8 Kb)* | `256 × 32b`（Compiled RF 宏） | **无阵列复位** | `1×$mem_v2`（实测 `1` 块 PASS） | LUTRAM / BRAM |
| **`IBUF_A / IBUF_B`** | **`2×2 KB = 4 KB`** *(32 Kb)* | `2 × (2×1 KB)` 乒乓宏 | **无阵列复位** | 目标 `4×$mem_v2`（Iter-1 暂 FF，见表 1-2） | BRAM36 / LUTRAM |
| **`LUT_SRAM`（SFU 多项式表）** | **`4 KB`** *(32 Kb)* | `8 × (64 × 64b)`（8 组 × 512 B） | **无阵列复位** | 目标 `8×$mem_v2`（Iter-2B 落地） | BRAM36 |

- **全模块零锁存器与 Lint 红线**：所有 `always_comb` 顶部强制赋默认初值；Yosys 综合必达 **`0 $_DLATCH`** 与 **`0` 条 `Replacing memory ... with list of registers`**；Verilator `--lint-only -Wall` 必达 **0 Error / 0 Warning**。

---

## 第三章（Level 1 · 子问题二）：高频关键路径流水与 `PHYS_K0` 参数化折叠

### 3.1 子问题痛点与具体反例
- **反例 A（单拍组合归约树拉爆关键路径）**：Iter-1 早期若将 `MXU` 内 `16×8×16` 乘加与归约写在同一拍组合逻辑内，Yosys `ltp -noff` 组合逻辑深度高达 **`119`**，在 ASIC 上远超 `1.0 GHz`（≤20 FO4）上限，在 KV260 上也无法打包进 DSP48E2 内部流水寄存器。
- **反例 B（为适应 KV260 修改指令分块语义）**：KV260 全片只有 `1,248` 颗 DSP48E2，无法放下 `2,048` 路 INT8 MAC。如果把 `M0/N0` 砍半，就会破坏 `.npub` 权重的 `16×8×16` 分形布局，导致同一份模型包无法在 4T 仿真与 KV260 实板间通用。

### 3.2 业界做法与我方约束权衡
- **DSP48E2 内部寄存器映射与 ASIC 流水对齐**：Xilinx DSP48E2 内部原生提供 `AREG/BREG → MREG → PREG` 三级硬流水寄存器，这与 12nm/28nm `1.0–1.25 GHz` ASIC 乘加树的最优 3 级切拍完全同构。
- **沿 `K0` 维时间折叠（而非缩 `M0/N0`）**：保持 `M0=16, N0=16` 输出块与双体 `ACC` 布局 100% 不变，仅通过顶层静态参数 `PHYS_K0 ∈ {8, 4, 2}` 把 1 个逻辑 K 拍拆成 `ARCH_K0 / PHYS_K0` 个物理子拍，对外指令载荷与 `ACC` 结果严格 Bit-Exact 一致。

### 3.3 我方精确流水设计与折叠实现（先图后文）

![图 3-1：MXU 3 级 mac_pe DSP/ASIC 流水与双体 ACC 后台刷回时序图](assets/uarch_mxu_pipeline.svg)

**图 3-1：`MXU` 3 级 `mac_pe` DSP48E2/ASIC 流水与双体 `ACC` 后台刷回时序图（`D_pipe = 3`）**

1. **独立叶子模块 `mac_pe.sv` 3 级流水**：标注 `(* use_dsp = "yes" *)`，严格切分为 `Stage 1`（操作数寄存 `AREG/BREG`）→ `Stage 2`（有符号乘法寄存 `MREG`）→ `Stage 3`（`PHYS_K0` 平衡加法树 + 累加寄存 `PREG`），数据通路不挂异步复位。改造后 Yosys `ltp -noff` 从 `119` 骤降至 **`mac_pe = 37 (K2) / 62 (K8)`、`mxu_top = 57 (K2) / 62 (K8)`**（净降 **`-52.1%`**），且端到端周期零退化（`+0.11%`）。
2. **`PHYS_K0` 参数化时分折叠**：`MXU` 内部通过 `k_sub_base = sub_k * PHYS_K0` 自动切片遍历 `ARCH_K0=8`：`K0=8`（4T ASIC，1 拍完成 2,048 MAC）、`K0=4`（KV260 Iter-3A，2 拍完成 1,024 MAC）、`K0=2`（KV260 Iter-1，4 拍完成 512 MAC）。
3. **非矩阵模块深度拆拍路线（Phase 2A-1）**：当前 `tma_top`（`ltp=248`）、`ppu_top`（`174`）、`vector_top`（`168`）与 `l1_xbar`（`128`）仍为 Iter-1 单拍组合/串行 FSM，将在 Iter-2A 通过地址递推替代组合乘法、4KB 拆包前置打拍与真 3 级流水将全部模块压至 `ltp < 100`。

---

## 第四章（Level 1 · 子问题三）：跨模块握手、原子仲裁与异常排空安全

### 4.1 子问题痛点与具体反例
- **反例 A（4-Line 组读部分授权引发活锁/错拍）**：`MXU` 经 `Port M3/M4` 每拍需要从 4 个不同 Bank 同时读出 `4×32B = 128 B`。若 Crossbar 允许先放行其中 2 个 Bank、另 2 个 Bank 下一拍再给，会直接导致左/右矩阵脉动数据错拍甚至双端互等活锁。
- **反例 B（多拍 `SLVERR` 或软复位中途拉低 `rready` 挂死 AXI 总线）**：在 ZynqMP PS 侧，只要 Master 在收到 `SLVERR` 后立刻拉低 `rready` 不收完剩余拍至 `RLAST`，或写通道未补齐 `WLAST` 就强行清零复位，整条 HP0/HP1 AXI 总线会永久锁死，只能整板断电重启。

### 4.2 业界做法与我方约束权衡
采用**全静态可验证的轻量协议防呆组合**：不在核内引入复杂的重排序/回滚重放机制（面积与验证成本不可控），而是将每一类硬件风险用确定性硬件防呆锁死在源头。

### 4.3 七大子模块并行编码防呆清单与编码详设（LLD）总索引

**表 4-1：7 大硬件子模块并行编码核心风险与强制 RTL 防呆机制**

| 风险类别 | 涉及模块 | 核心实现风险点 | 强制 RTL 防呆机制 |
| :--- | :--- | :--- | :--- |
| **控制面 WAR 与异常断链** | `Global CSU` + `Core Frontend` | 跨管道改写 Shadow CSR 引发 WAR；异常时 AXI 仍有在途读写挂死总线 | 发射拍强制将 Shadow CSR 与解引用 `@AGU` **按值快照入 5 管道 FIFO**；`FAULT_DRAIN / RESET_DRAIN` 封锁新请求并等 `axi_inflight == 0` 再报 IRQ |
| **`valid/ready` 撤回违例** | 全 7 模块 | 仲裁切换导致已拉高的 `valid` 或载荷在握手前突变 | 任何跨模块/AXI 接口拉高 `valid` 后至握手前严禁撤回或篡改（如 `tma_top` 用 `ar_hold_q` 锁存在途仲裁结果） |
| **AXI 跨 4KB 与多拍 `SLVERR`** | `TMA_LD/ST` | 单笔突发跨 4KB 页界违例；`SLVERR` 中途停收导致总线锁死 | 3 颗纯组合 `axi4_4kb_splitter` 硬拆包；`ld_discard_mode` 异常后恒拉 `rready=1` 线速抽干至 `RLAST` |
| **3 级流水与 `ACC` 刷回错位** | `MXU` | `D_pipe=3` 下首拍清零、末拍翻 `act_buf_q` 与后台 16 拍 `ACC` 刷回错 1 拍 | 严格区分发射拍与回写拍控制延迟链；`acc_en=1` 单口 `ACC` 顺序执行 16 拍写旧 + 16 拍预读新（32 拍下限） |
| **4-Line 组读活锁与 `L1_OOB`** | `L1 Crossbar` | `M3/M4` 部分授权造成错拍；非法指令越界踩脏相邻内存 | 16 路 Per-Bank 无饥饿 RR 仲裁 + `M3/M4` **4 Bank 全赢原子授权**；前置组合 `addr >= 0x2000` 硬封锁零脏写 |
| **定点溢出与尾块踩脏** | `PPU` + `Vector` | 乘缩中间值 32-bit 溢出；非 16/32B 对齐尾块踩脏相邻通道 | `PPU` 全程 `INT64` 扩展 + 精确 RNE/RTZ 舍入；`PPU` 半行 `WSTRB`（`0x0000_FFFF / 0xFFFF_0000`）与 `Vector` 逐字节 `exec_strb_c` 硬掩码 |

**表 4-2：7 大核内硬件子模块 RTL 实现与独立编码详设（LLD）总索引**

| 并行组 | 负责模块与源码目录 | 核心 RTL 实现要点 | 独立编码详设（Human-First LLD v1.7） |
| :---: | :--- | :--- | :--- |
| **总览** | 全局 Pinlist 与跨模块接口 | 统一地址映射、`valid/ready` 握手与 5 管道按值快照结构体 | [p1_mas_pinlist.md](../rtl/docs/p1_mas_pinlist.md) |
| **`2.1a`** | `Global CSU`（`rtl/global_csu/`）+ `Core Frontend`（`rtl/core_frontend/`） | AXI4-Lite MMIO、两阶段排空复位、无复位 `InstBuf` BRAM、4 级 Loop、`@AGU`、`16×4b` Event | [2.1a_frontend_csu_lld.md](../rtl/docs/2.1a_frontend_csu_lld.md) |
| **`2.1b`** | `TMA_LD/ST`（`rtl/tma/`）+ `L1 Crossbar`（`rtl/l1_xbar/`） | 双 256b/128b AXI4、4KB 拆包、`64 B` 对齐移位缓冲、`SLVERR` 抽干、4-BG 原子组读仲裁 | [2.1b_tma_l1xbar_lld.md](../rtl/docs/2.1b_tma_l1xbar_lld.md) |
| **`2.1c`** | `MXU`（`rtl/mxu/`）+ `PPU`（`rtl/ppu/`）+ `Vector`（`rtl/vector/`） | 3 级 `mac_pe` DSP/ASIC 流水、`PHYS_K0` 折叠、双体 `ACC`、64b 五级重标定、16-Lane SIMD | [2.1c_mxu_ppu_vec_lld.md](../rtl/docs/2.1c_mxu_ppu_vec_lld.md) |

---

## 第五章（Level 1 · 子问题四）：SoC 顶层集成、Yosys 4T PPA/LTP 闭环与 KV260 上板路径

### 5.1 子问题痛点与顶层集成边界
- **痛点**：核内 `clk_core`（ASIC `1.0 GHz` / KV260 `100–200 MHz`）与外部 SoC/PS AXI 总线时钟 `clk_axi` 异步；若跨时钟域手写不规范或软复位直接异步清零在途 FIFO 指针，综合网表会产生隐蔽亚稳态与总线挂死。
- **双模式顶层契约（`rtl/soc_top/npu_top.sv`）**：对外暴露 32-bit AXI4-Lite Slave、双 256b/128b AXI4 Master（48-bit 寻址、`Outstanding=16`）、1-bit `irq_out` 与双时钟域；全部 CDC 强制经 `cdc_sync_2ff` 与格雷码异步 FIFO（100% 标注 `(* ASYNC_REG = "TRUE" *)`），XDC 采用 `set_max_delay -datapath_only`（严禁 `set_false_path`）。客户 IP 集成指南见 [2.2 SoC 集成与 PPA 详设](../rtl/docs/2.2_soc_integration_ppa_lld.md)。

### 5.2 4T 满血版 Yosys 0.71 ASIC PPA 与逻辑深度闭环实测

> 完整原始数据与分项审计见 [2.2 详设表 4-3](../rtl/docs/2.2_soc_integration_ppa_lld.md) 与 [Yosys PPA/LTP 实测报告](../ppa/gen1_4t_yosys_ppa_ltp_report.md)。

**表 5-1：4T 完整规格（`16×8×16`, `PHYS_K0=8`）Yosys 0.71 综合实测、`ltp -noff` 深度与 Lint/CDC 审计台账**

| 模块名称 | `1.4` Gen-1 全量预算（kGE） | Yosys 0.71 `Iter-1 v1.6` 原语 / 折算门数 | `$mem_v2` 实测 → Gen-1 预算 | Yosys `ltp -noff` 深度 / 时序状态 | Lint / CDC / Latch 审计与余量 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Global CSU` + `Core Frontend` | **160 kGE**（140–180） | `45,716 cells` / **`~46 kGE`** | **`2` 块 (`5 KB`)** → `5 KB` | `CSU=30` · `FE=120` *(STA 待补)* | **`0 $_DLATCH / 0 Warn`**（`inst_mem` 宏省 `-73.1%`，余 `~114 kGE`） |
| `TMA_LD & TMA_ST` | **275 kGE**（240–310） | `365,381 cells` / **`~195 kGE`** | `0` 块 → `Line FIFO` | `TMA=248` *(Phase 2A-1 拆拍)* | **`0 $_DLATCH / 0 Warn`**（余 `~80 kGE` 供 `OPT-I2-01/03` + `Im2Col`） |
| `MXU`（`16×8×16` 3 级 `mac_pe` + W4A8） | **1,400 kGE**（1,250–1,550） | `1,783,405 cells` / **`~1,250 kGE`** | **`2` 块 (`32 KB`)** → `36 KB` | **`mac_pe=37/62` · `mxu_top=57/62`** *(较旧 119 降 -52.1%)* | **`0 $_DLATCH / 0 Warn`**（3 级流水 + 无异步复位；`OPT-I2-04` 再省 `~90 kGE`） |
| `PPU` + `Vector/SFU`（16-lane） | **450 kGE**（380–520） | `356,047 cells` / **`~225 kGE`** | `0` 块 → `4 KB` (`LUT`) | `PPU=174` · `VEC=168` *(Phase 2A-1 拆拍)* | **`0 $_DLATCH / 0 Warn`**（余 `~225 kGE` 供 `OPT-I2-02/05` + `FP16/SFU`） |
| `L1 Crossbar` + `soc_top` | **250 kGE**（210–290） | `161,645 cells` / **`~105 kGE`** | **`16` 块 (`256 KB`)** → `256 KB` | `Xbar=128` *(Phase 2A-1 优化)* | **`0 $_DLATCH / 100% ASYNC_REG`**（开 `CDC=1` 约 `~123 kGE`，余 `>120 kGE`） |
| **4T 单核总计** | **2,535 kGE（2.22–2.85 MGE）** | **`2,712,194 cells` / `~1,821 kGE`（71.8%）** | **`20` 块 (`293 KB`) → `301 KB`** | **目标 1.0 GHz** *(MXU 已收敛，余项 Phase 2A-1 拆拍)* | **`0 $_DLATCH / 0 Error / 100% ASYNC_REG`；预留 `~714 kGE` 供 Iter-2A/2B** |

### 5.3 KV260 FPGA 折叠上板路径与 20T 四核集群物理演进
- **KV260 折叠验证（早暴露 PS–PL 真实系统坑）**：同一份 `npu_top.sv` 传入 `PHYS_K0=2 @ 100 MHz`（Iter-1 末尾 `G2-Board` 首次冒烟，DSP `≤60%`）→ `PHYS_K0=4 @ 150–200 MHz`（Iter-3A 终验，配 DSP48E2 `PCOUT→PCIN` 级联与 Pblock）；片上 `L1 (256 KB)` 与双体 `ACC (32 KB)` **100% 满血映射 URAM/BRAM 不缩水**。完整 ZynqMP PS–PL 互联框图（含 `pl_clk0/pl_resetn0` 时钟复位与 `12V→PMIC` 供电轨）、Vivado 流程、设备树与实板手册见 **[5. FPGA 仿真与上板指南（Kria KV260）](fpga_bringup.md)** 与 [kv260_bringup_lld.md](../fpga/kv260/kv260_bringup_lld.md)。
- **Gen-2（20T）四核集群物理拼装（`Iter-3B`）**：100% 复用 `npu_core_top` 复制 4 份，核外新增 `2–4 MB Shared L2`、读合并/权重广播 Cluster NoC、4 核 `BARRIER` 硬件汇聚与跨核双向全寄存（`fwd+bwd`）Register Slice，防止单核 L1 反压拖垮全局广播网络。

---

## 第六章（Level 2）：当前已知局限、爆炸半径与芯片团队席位索引

### 6.1 当前已知实现局限与收敛排期（Known Limitations & Non-Goals）
1. **Iter-1 四引擎串行吞吐与组合深度短板（已立项 Phase 2A-1）**：当前 `TMA_LD/ST`、`PPU`、`Vector` 为功能优先串行 FSM（性能距 4T 满血流水目标差 `2.93×–3.85×`），且 `tma_top`（`ltp=248`）/`ppu_top`（`174`）/`vector_top`（`168`）尚需拆拍；`IBUF_A` 仍为 FF 阵列（`K_t>128` 退化慢模式）。上述均已落盘为 **`OPT-I2-01..05`** 优化单。
2. **尚未闭环的后端指标（Iter-2A/2B 补齐）**：OpenSTA 标准单元时序/动态功耗仿真、ASIC UPF 电源域隔离验证与 DFT 扫描链插桩尚未接入当前 Yosys 流程，将在 Iter-2B 4T 终审前补齐。
3. **非目标项（Non-Goals）**：本仓不开发独立标量核 RTL，也不为 KV260 维护分叉 RTL 分支。

### 6.2 `HW→SW` 耦合与爆炸半径速查（芯片改动自检）

**表 6-1：芯片 RTL 改动对上游架构、下游软件与验证的爆炸半径自检表**

| 典型芯片 RTL 改动 | 爆炸半径等级 | 必须联动的下游席位与回归门禁 |
| :--- | :---: | :--- |
| `inst_mem`/`IBUF_A` 从 FF 改 `$mem_v2` 宏（不改对外读延迟）、内部组合拆拍不增总拍数 | **`L0`** | 仅需 `2.2` Yosys/LTP 复核 + `4.1` L1/L2 回归，**软件 0 改动** |
| `mac_pe D_pipe=3`、`TMA/PPU/VEC` 流水化改每块周期数、`IBUF_B` 扩至 `2 KB` | **`L1`** | 强制四方同步 **`2.1 RTL` → `1.4 CA` → `3.2b cost_model` → `4.1 DV`** |
| 改动 `Global CSU` MMIO 偏移、新增 `PPU` 融合模式或改写 `L1` 地址窗口 | **`L2`** | 必须先过 `1.2/1.3` `G1.5 ECO` 签核，全栈更新 `arch/configs/` 与 `.npub` ABI |

### 6.3 芯片团队 3 类（9 席）治理归属与历史归档索引

**表 6-2：芯片团队 3 类（9 个专职席位）目录归属与交付状态总表**

| 芯片团队席位 | 源码仓归属目录 | 独立模块详设（LLD）入口 | 当前交付状态 |
| :--- | :--- | :--- | :---: |
| **`2.1` 七模块并行 RTL（`2.1a/b/c` 7 席）** | `rtl/global_csu/`、`core_frontend/`、`tma/`、`l1_xbar/`、`mxu/`、`ppu/`、`vector/` | [Pinlist](../rtl/docs/p1_mas_pinlist.md) · [2.1a](../rtl/docs/2.1a_frontend_csu_lld.md) · [2.1b](../rtl/docs/2.1b_tma_l1xbar_lld.md) · [2.1c](../rtl/docs/2.1c_mxu_ppu_vec_lld.md) | Iter-1 已交付 · **v1.7 完备标杆** |
| **`2.2` SoC 集成 & ASIC PPA（1 席）** | `rtl/soc_top/`、`ppa/` | [2.2_soc_integration_ppa_lld.md](../rtl/docs/2.2_soc_integration_ppa_lld.md) · [Yosys 报告](../ppa/gen1_4t_yosys_ppa_ltp_report.md) | Iter-1 已交付 · **v1.7 完备标杆** |
| **`2.3` FPGA 物理实现与上板（1 席）** | `fpga/kv260/` | [5. FPGA 上板](fpga_bringup.md) · [kv260_bringup_lld.md](../fpga/kv260/kv260_bringup_lld.md) | 脚本/DTS 与 **v1.5 详设已交付**；实板 `待 G2-Board` |

- **历史只读归档**：早期 `npu_v0` 原型与旧文档已统一归档至 `archive/v0_legacy/`，不参与主线构建与文档站渲染。
