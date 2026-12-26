# 2. 芯片与硬件总设计：RTL 物理实现、PPA 收敛与验证版图

[TOC]

Status: **L1 Hardware Implementation Master / 芯片架构师 `2.2` 唯一主笔，`1.2 / 2.1a-c / 2.3` 会签**
Scope: 同一份纯可综合 SystemVerilog 源码覆盖 **KV260 FPGA（`PHYS_K0=2/4 @ 100–200 MHz`）**、**Gen-1 4T 单核 ASIC（`16×8×16 @ 1.0 GHz`，`≤2,535 kGE`，`303 KB SRAM`）** 与 **Gen-2 20T 四核集群（`@ 1.25 GHz`）**。`Phase 2A-1` 已实测闭环（`~1,618.9 kGE`、`npu_top` [`ltp`](glossary.md#term-ltp) `= 120`、`28×`[`$mem_v2`](glossary.md#term-mem-v2) `= 297 KB`、`mlp = 6,346c`），当前冻结 **`Phase 2A-2`** 视觉 CNN 全通路增量预算（预期 `~1,920–2,030 kGE`、`36×$mem_v2 = 301 KB`）与 `CSU_CAP_MASK_LO[5] (CAP_IM2COL)` 激活契约。
Master Navigation: [0. 项目管理](project_plan.md) · [0.1 工程历史记录](engineering_ledger.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [ISA v1.0 规范](../arch/specs/npu_isa_v1.md) · **2. 芯片设计（本页）** · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

---

## 1. 芯片顶层物理拓扑、路线权衡与详设导航

同一套纯可综合 SystemVerilog 源码需要同时覆盖三类物理约束截然不同的目标载体：资源受限但需快速上板迭代的 AMD Kria KV260 FPGA（受 DSP48E2 与 BRAM 端口制约）、追求面积与能效比的 `Gen-1 4T` 端侧单核 ASIC（`1.0 GHz`、面积上限 `≤ 2,535 kGE`、片上存储 `303 KB`），以及面向大模型扩展的 `Gen-2 20T` 四核集群（`1.25 GHz`）。若为 FPGA 原型与 ASIC 流片分别维护两套分叉 RTL 分支，硬件算术等价性与软件驱动契约将在多轮迭代后迅速失步；反之，若直接将 `1.0 GHz` 满宽 `16×8×16`（`2,048 MAC`）阵列不加折叠地搬上入门级 FPGA，又会因交叉布线拥塞与存储端口争用导致时序无法收敛。

从第一性原理出发，算力密度、单口 SRAM 面积效率与跨平台二进制兼容三者的矛盾通过三项正交机制解耦：第一，在计算核内固定逻辑微块几何 `M0×K0×N0 = 16×8×16`，仅沿内积归约轴提供编译期折叠参数 `PHYS_K0 ∈ {8, 4, 2}`，使 `4T ASIC`（`PHYS_K0=8`）、`KV260` 终验态（`PHYS_K0=4`）与上板基线态（`PHYS_K0=2`）对同一份 `.npub` 指令包保持 `0-ULP` 逐比特等价；第二，全片共享唯一外置控制面 `Global CSU`，核内采用 `9×16 L1 Crossbar` 对接 `4` 个 Bank Group × `4` 条竖条单口 6T SRAM 子体（`SB0..SB3`），规避双口 8T SRAM 近两倍的面积开销；第三，前端采用无标量 CPU 的单发射非阻塞按值快照派单（Dispatch-by-Value）配合 `16×4b` 对称计数事件记分牌，在 5 条异步执行管道间实现细粒度流水重叠。

在冻结本方案前，芯片与架构团队对三类业界代表性端侧及开源 NPU RTL 路线进行了横向对比。下表汇总各路线在控制面组织、跨载体复用机制、物理面积代价以及结论反转阈值上的定量边界。

**表 1-1：主流端侧与开源 NPU RTL 硬件实现路线对比及量化反转条件**

| 硬件架构路线 | 业界典型代表 | 控制面与片上存储组织 | 跨载体缩放与复用机制 | 物理实现与 PPA 代价 | 路线反转条件（何时应切换至该路线） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **多引擎分散寄存器组** | NVIDIA NVDLA | 各引擎独立 CSB 配置空间，依靠 Ping-Pong 双寄存器组切换层间参数 | 依赖预编译宏裁剪位宽与缓冲，无统一内积时分折叠且产物的二进制不互通 | 多套寄存器组与独立 DMA 控制面重复占面积，细粒度长图 Host 中断过频 | 仅面向单一固定工艺节点且单款出货 `> 1,000` 万片、模型固定为粗粒度静态 CNN 时可接受 |
| **核内微控制器固件调度** | Arm Ethos-U85 | 内置专用控制微核运行命令流与块级 DMA 链，紧耦合私有 SRAM | 按 MAC 档位（`128..2048`）定制阵列规模，配套专用硬件权重解压器 | 控制微核、固件存储与解压流控带来固定面积底噪，并增加固件工具链协同验证负担 | 当目标负载中动态条件分支或非规则稀疏图占比 `> 35%`、静态硬件循环与 `@AGU` 无法收敛代码体积时 |
| **宿主核紧耦合协处理器** | UC Berkeley Gemmini | 挂载于 RISC-V RoCC 接口，直接共享宿主 CPU 虚拟地址、TLB 与标量流水线 | 基于 Chisel 参数化生成不同网格尺寸的 2D 波阵脉动阵列 | 强绑定特定 RISC-V 宿主核微架构，跨异构 SoC 总线独立交付 IP 与双时钟 CDC 隔离困难 | 当芯片定位为 RISC-V CPU 核内原生矩阵扩展指令（而非挂载在通用 AMBA AXI 总线上的独立加速 IP）时 |
| **外置单 `Global CSU` + `PHYS_K0` 折叠 + 5 管道快照** | **本设计（Edge-AI NPU）** | 唯一 `Global CSU`（AXI4-Lite）+ 核内无 SU 前端按值快照 + `4-BG×4-SB` 单口 6T L1 与独立双体 `ACC` | 单套纯可综合 SV 源码借 `PHYS_K0 ∈ {8,4,2}` 与 `AXI_DATA_W` 参数跨 FPGA/4T/20T 零重编运行 | `Phase 2A-1` 4T 实测约 **`1,618.9 kGE`**（预算 `63.9%`）、`28` 块宏 `297 KB`；`Phase 2A-2` 预期 `~1,920–2,030 kGE`、`36` 块宏 `301 KB`，控制面 `< 5%` | 若后续演进出现细粒度动态路由 MoE 导致每层 Host 同步开销 `> 10%`，再评估在集群级引入轻量调度微核 |

### 1.1 `npu_top` 七模块物理拓扑与双时钟域隔离

在单核物理实现上，`npu_top` 由七个职责正交的同步硬件子模块与一层边界集中式跨时钟域桥接壳层构成。控制面通过 32-bit `AXI4-Lite` 从接口接入 `Global CSU`，数据面通过 48-bit 物理寻址、`256-bit`（KV260 折叠态为 `128-bit`）全双工 `AXI4` 主接口连接系统互连或片外 LPDDR。

![npu_top 七模块物理拓扑与 4-BG 16-Bank L1 存储互联架构](assets/npu_core_l1_arch.svg)

**图 1-1：`npu_top` 七模块物理拓扑、五管道异步快照流与 `4-BG × 4-SB` L1 存储互联架构**

对照**图 1-1**，核内七大可综合硬件实体的物理职责与边界严格正交：
1. **`Global CSU`（`rtl/global_csu/`）**：全芯片唯一对外 MMIO 控制节点，托管 Host 独占的 `G0 (EXT_BASE[0..7])` 48-bit 物理基址表、`DOORBELL` 启动校验、7 源 `RW1C` 中断汇聚、看门狗（`WDT`）、64-bit 性能计数器（`PMU`）以及协同 `TMA` 的两阶段在途排空软复位状态机。
2. **`Core Frontend`（`rtl/core_frontend/`）**：集成 `4 KB`（`512×64b`）无复位单口同步 BRAM 指令缓冲 `inst_mem`、1.0 IPC 前瞻预取器、4 级零气泡硬件循环栈、`@AGU0..7` 步进与 `pp_xor` 异或双缓冲引擎、`G1..G6` 48-bit Shadow CSR、`S0..S255`（`1 KB`）标量寄存器堆、`5×8` 按值快照命令 FIFO（`118b–401b`，合计 `1,095 B`，`Phase 2A-1` 基线 `875 B`）以及 `16×4-bit` 对称事件记分牌。
3. **`TMA` 全双工张量访存引擎（`rtl/tma/`）**：承载 `Pipe 0 (TMA_LD / TMA_LOAD_IM2COL / TMA_RESIZE)`、`Pipe 1 (TMA_ST / TMA_COPY_L1)` 与前端 `IFETCH` 预取仲裁，内置 3 颗纯组合 `axi4_4kb_splitter` 页边界拆包器、`64 B` 双行字节对齐移位桶、行尾 `pad_val[7:0]` 填充、多拍 `SLVERR/DECERR` 丢弃抽干（`ld_discard_mode`）状态机；`Phase 2A-2` 增配无除法 `Im2Col` 坐标机、多拍迭代恢复除法器（`16–32` 拍）与 `Port M1` 内部 2:1 轮询共享（保持 `l1_xbar` 9 口零改动），并对 `0xE000..0xE07F` 暴露 `256-bit` `LUT_SRAM` 旁路直写口。
4. **`L1 Crossbar (9×16)` 与 `256 KB` 片上 L1（`rtl/l1_xbar/`）**：互连 `M0..M8` 共 9 个核内读写主端口与 `4-BG × 4-SB` 共 16 条竖条单口 6T SRAM（总聚合带宽 `512 B/cyc`），具备每子体独立 Round-Robin 仲裁、`M3/M4` `4-Line (1,024b)` 原子全赢组读授权及前置 `addr >= L1_MAX_LINES` 零脏写拦截。
5. **`MXU` 分形矩阵引擎与双体 `32 KB ACC`（`rtl/mxu/`）**：采用 `16×PHYS_K0×16` 折叠点积树与 3 级 `mac_pe` 标准同步流水（`D_pipe = 3`），经 `M3 ‖ M4` 双 `128 B/cyc` 通道并行预取 `4 KB IBUF_A`（`8 × 32×128b` 斜向同步宏）与 `IBUF_B`，通过双 `1 KB` 热寄存器（`PREG + aux_reg`）向紧耦合双体 `ACC_BANK0/1`（`2 × 16 KB`，`512-bit` 宽行）后台刷写部分和。
6. **`PPU` 融合后处理管道（`rtl/ppu/`，`Pipe 3`）**：直连异体 `ACC` 的 `512-bit/cyc` 专用读口，配合 `2 KB` 256 通道参数缓冲单遍完成 `INT64` 偏置乘加、右移 `RNE/RTZ` 舍入、`ReLU/ReLU6/Clamp` 激活与残差融合，以 `128b + 32b WSTRB` 半行掩码写回 `INT8/UINT8`；`Phase 2A-2` 增开 4–5 级 `FP16 (0x8)` 出站反量化流水（内部用 `int33_to_fp32_rne` 等价免 64b LZC，按 `32 B` 整行写回 L1）。
7. **`Vector ALU & Reduce/SFU`（`rtl/vector/`，`Pipe 4`）**：按 `CLASS 0x8`（16-Lane 逐元素、3 级 `VEC_FMA / VEC_CAST` 流水与标量广播算术）与 `CLASS 0x9`（`VEC_SFU` 与 `Iter-2B` 树形归约）双子单元解耦；`Phase 2A-2` 一次落盘 `4 KB`（`8 × 16×256b`）`$mem_v2` `LUT_SRAM` 与 `8-Lane 256 B` 活跃缓存（稳态 `8 elems/cyc`），尾部由 `32b exec_strb_c` 掩码保护非对齐张量边界。

在时钟与复位域隔离上，核内全部 7 个模块 100% 运行在单一同步时钟 `clk_core` 下，从根源消除核内跨时钟时序收敛风险；外部 `s_axil_*` 与 `m_axi_*` 运行在 `clk_axi` 总线时钟域，仅在 `npu_top` 顶层壳内通过 `ASYNC_AXI_CDC` 参数选择同频直通或例化 **10 通道格雷码双时钟异步 FIFO（`async_fifo_gray`，覆盖 AXI4-Lite 5 通道 + AXI4 Master 5 通道）** 完成无亚稳态隔离。

### 1.2 两阶段在途排空防挂死与 4T→20T 集群扩展

当运行期触发核内硬件异常（非法指令、L1 越界、事件计数溢出、AXI 从端报错）或宿主驱动下发 `CSU_SOFT_RESET` 时，若直接同步清零 `TMA` 与 AXI 接口寄存器，总线上已发出的在途 `AR/AW` 突发将沦为无人认领的孤儿事务，瞬间锁死 ZynqMP `S_AXI_HP0_FPD` 或 SoC NoC 互连。因此硬件强制执行两阶段安全排空：第一阶段进入 `ST_RESET_DRAIN` 或 `ST_FAULT_DRAIN`，由 `Global CSU` 拉高 `core_stop_fetch` 直达前端与 `TMA.drain_req_i`，当拍封锁一切新 `AR/AW` 请求并关断片上 L1 写使能，同时恒拉高 `m_axi_rready = 1` 抽干全部在途读突发至 `RLAST`、补齐已发 `AW` 对应的 `WLAST` 并等齐全部 `BRESP`，此期间 `CSU_STATUS.STATE` 对外恒报 `RUN (2'b01)` 以阻止宿主驱动提前释放 CMA 物理页导致 DMA 踩踏（Use-After-Free）；第二阶段待 `!axi_inflight_any` 成立后，方才发出单拍 `core_soft_rst_req` 归零核内流水与 `G1..G6` Shadow CSR（保留 `G0` 基址表免除驱动重配），安全转入 `IDLE` 或 `FAULT` 态拉高中断。

从 `Gen-1 4T` 单核向 `Gen-2 20T` 演进时，芯片不重做大单核，而是 100% 复用已验证的 `npu_core_top` 硬核砖块复制 4 份，核外围绕同一颗 `Global CSU` 增配 `2–4 MB` 8-Bank `Shared L2`、读合并/权重广播 NoC 与跨核双向 Register Slice，其集群物理扩展拓扑如**图 1-2** 所示。

![Gen-1 4T 单核至 Gen-2 20T 四核集群的系统扩展拓扑](assets/npu_4t_20t_cluster_arch.svg)

**图 1-2：`Gen-1 4T` 单核硬核砖块向 `Gen-2 20T` 四核共享 L2 集群的无分叉物理扩展拓扑**

### 1.3 子文档职责路由与五大模块典型指令硬件执行走查索引

上游逻辑微架构论证（[架构总览](architecture_rationale_4t_20t.md)、[核心微架构详设](microarchitecture_core_detail.md)、[芯片参数化规格](chip_parameterized_spec.md)）与 [64-bit `ISA v1.0` 规范](../arch/specs/npu_isa_v1.md) 构成芯片实现的冻结输入。芯片团队按 5 个物理执行席位（`2.1a/b/c` 核内三并行组 + `2.2` SoC/PPA + `2.3` KV260 FPGA）分层维护 L2 跨模块接口真源与 L3 编码级详设；读者若需查阅任一硬件子模块在典型 ISA 指令驱动下的空间切分流向与多端口节拍重叠时间轴，或下钻逐信号握手位宽，可直接通过下表跳转定位。

**表 1-2：芯片设计 L1→L2/L3 详设路由与五大核心子系统典型 ISA 指令硬件执行走查索引表**

| 层级 / 目标子系统 | 唯一归属文档与精准章节定位 | 主笔席位 / 源码目录 | 核心承载内容与典型指令硬件执行走查锚点 |
| :--- | :--- | :---: | :--- |
| **上游微架构执行走查** | [核心微架构详设](microarchitecture_core_detail.md)（`§1.2.1 / §2.2.1 / §3.2.1 / §3.3.1 / §3.4.1`） | `1.2`（架构冻结） | 五大模块典型指令空间数据流 + 逐拍重叠专图：`LOOP_BEGIN/@AGU`（图 2-4）、`TMA_LD‖ST + 4-BG Xbar`（图 3-3）、`MXU_GEMM M3‖M4`（图 4-3）、`PPU_STORE`（图 4-5）、`VEC_REDUCE/SFU`（图 4-6） |
| **L2 核内全局接口真源** | [2.1 核内全局 Pinlist 与跨模块接口](../rtl/docs/p1_mas_pinlist.md) | `2.2` / `rtl/common/`, `rtl/include/` | 16-bit 统一片上地址窗、64 槽 Shadow CSR、`4-BG×4-SB` 竖条 L1 译码、5 管道按值快照 `packed struct`、$T_{\text{MXU}}$（`D_pipe=3`）闭式方程与全端口 Pinlist |
| **L3 控制与前端详设** | [2.2 控制与前端详设 (CSU/FE)](../rtl/docs/2.1a_frontend_csu_lld.md) | `2.1a` / `rtl/global_csu/`, `rtl/core_frontend/` | `Global CSU` MMIO/两阶段排空复位 FSM + `Core Frontend`（`512×64b` 无复位 BRAM `inst_mem`、4 级 Loop、`@AGU0..7`、`5×8` 快照 FIFO、`16×4b` 计分板） |
| **L3 访存与互联详设** | [2.3 访存与片上互联详设 (TMA/Xbar)](../rtl/docs/2.1b_tma_l1xbar_lld.md) | `2.1b` / `rtl/tma/`, `rtl/l1_xbar/` | `TMA_LD/ST`（4KB 组合拆包、`64 B` 对齐移位、`pad_val=act_zp`、`ld_discard_mode` 错误抽干）与 `9×16 L1 Crossbar` 4-Line 原子组读仲裁 |
| **L3 张量与向量详设** | [2.4 张量与向量详设 (MXU/PPU/Vec)](../rtl/docs/2.1c_mxu_ppu_vec_lld.md) | `2.1c` / `rtl/mxu/`, `rtl/ppu/`, `rtl/vector/` | 3 级无异步复位 `mac_pe`、`PHYS_K0=8/4/2` 时分折叠、双热寄存器 + 双体 `ACC`、`PPU` 64-bit 三级融合重标定与 `Vector/SFU` 16-Lane 流水 |
| **L3 SoC 集成与 PPA** | [2.5 SoC 集成、IP 客户指南与 PPA](../rtl/docs/2.2_soc_integration_ppa_lld.md) · [Yosys 实测报告](../ppa/gen1_4t_yosys_ppa_ltp_report.md) | `2.2` / `rtl/soc_top/`, `ppa/` | `npu_top` 10 通道格雷码异步 CDC 桥、面向外部 SoC 集成者的零内部语境 IP 接入指南、4T 完整配置 Yosys 面积/宏推断/`ltp -noff` 清单 |
| **L1/L3 FPGA 原型上板** | [5. FPGA 仿真与上板指南](fpga_bringup.md) · [5.1 KV260 详设](../fpga/kv260/kv260_bringup_lld.md) | `2.3` / `fpga/kv260/` | `PHYS_K0=2/4` Vivado Block Design、XDC 跨时钟路径约束、设备树 `uio_pdrv_genirq / udmabuf` 与实板验机手册 |

---

## 2. 四大物理可实现性准则（FPGA + ASIC 通用）

前端功能仿真通过而物理综合崩溃，是端侧加速器开发中最昂贵的返工来源。为确保同一套 RTL 在 Vivado 与 ASIC 综合工具下一次收敛，全核硬件实现严格遵守以下四条物理可实现性准则：

1. **片上 `303 KB` 存储零触发器退化与竖条单口 6T 子体几何准则**：所有大容量片上数组（`≥ 1 KB`：`L1 256 KB`、`双体 ACC 32 KB`、`InstBuf 4 KB`、`Scalar RF 1 KB`、目标态 `IBUF 6 KB` [`IBUF_A 4 KB + IBUF_B 2 KB`] 与 `LUT_SRAM 4 KB`）统一采用**同步写 + 同步 1 拍注册读、无全阵列清零复位**封装模板，显式标注 `(* ram_style = ... *)` 并在独立存储包装层预留 `` `ifdef ASIC_MACRO `` 与低功耗 `SD/DSLP` 引脚；Yosys 综合必须达成 **`0 $_DLATCH`** 与 **`0` 条 `Replacing memory ... with list of registers`**（若 `256 KB` L1 退化为 DFF，面积将暴涨至 `> 16,000 kGE`，超芯片总预算 6 倍以上）。在物理拓扑上，`256 KB L1` 划分为 `4` 个 `64 KB` Bank Group（`BG0..BG3`），每个 BG 由 **4 条横窄竖长的单口 6T SRAM 子体（`SB0..SB3`，每条宽 `32 B = 256b = 1 Line` × 深 `512 rows = 16 KB`）** 并排组成，按 `line_addr[12:0] = {BG[12:11], Row[10:2], SB[1:0]}` 两级译码：既以单口 6T 宏省下真双口 8T/10T 宏 `1.9×–2.2×` 的面积开销，又配合离线 6D 分形 `2×16B` 横向拼行让 `M3/M4` 单拍无冲突并读 `4 条 SB = 128 B/cyc`。
2. **算术核 3 级无异步复位流水与 `PHYS_K0` 跨折叠 0-ULP 准则**：高扇出乘加叶子 `mac_pe.sv` 独立封装并标注 `(* use_dsp = "yes" *)`，内部切分为 `S1 (AREG/BREG) → S2 (MREG) → S3 (CSA 归约 + Z-Mux + PREG)` 共 3 级均衡同步流水（排空深度 `D_pipe = 3`，把 `mac_pe` 逻辑拓扑深度从 `73` 压降至 `37`、`mxu_top` 压降至 `57/62`）。大规模算术数据通路寄存器**严禁接入异步复位**（释放 DFF 清零端、压缩单元面积并消除高扇出复位树拥塞），改由带复位的控制 `valid` 链门控写使能阻断四态仿真 `X` 态传播；沿 `K0` 维静态折叠 `PHYS_K0 ∈ {8, 4, 2}` 时整数加法树结合律严格封闭，保障 `.npub` 跨 SKU 逐字节一致（流水时序见**图 2-1**）。
3. **跨模块按值快照、4-Line 原子组读与总线错误抽干准则**：前端在 `Issue` 拍将解引用后的 `@AGU` 地址与当条指令依赖的 48-bit Shadow CSR 复印为不可变快照压入 `5×8` 管道命令 FIFO，后端引擎执行期绝不回读前端全局 CSR，彻底根绝跨管道写后读（WAR）停顿；`L1 Crossbar` 对 `MXU M3/M4` 执行 **4 子体原子全赢（All-or-Nothing）** 组读授权（未凑齐 4 颗子体绝不半拍放行，防止激活与权重错位），并对 `addr >= 0x2000` 在入口组合封锁写使能零脏写上报 `IRQ_L1_OOB`；`TMA` 经 `axi4_4kb_splitter` 保证任意非对齐突发绝不跨越 AXI4 `4 KB` 页界，遇到多拍 `RRESP = SLVERR/DECERR` 立即转入 `ld_discard_mode` 恒拉 `rready = 1` 抽干至 `RLAST`，严防卡死系统总线。
4. **集中式格雷码 CDC 与 `G3-RTL / G3-Tapeout` 双阶实事求是签核准则**：所有跨 `clk_core ↔ clk_axi` 信号强制收敛于 `soc_top` 的 `cdc_sync_2ff` 或 `async_fifo_gray`（带 `(* ASYNC_REG = "TRUE" *)` 属性），XDC/SDC 施加精确 `set_max_delay -datapath_only` 且**严禁使用 `-quiet` 静默掩盖未匹配路径**。物理签核严格区分两阶：在开源与 FPGA 闭环内实测签核 **`G3-RTL`**（Verilator 结构覆盖率、多 Seed 四态 X-prop、互质频比 CDC、`Axi4ProtocolChecker` 零违例、Yosys `0` Latch / `28` 块（`Phase 2A-1` 实测）→ `36` 块（`Phase 2A-2` 目标态 `301 KB`）→ `38` 块（`Iter-2B` 目标态 `303 KB`）大容量存储宏推断 + `ltp -noff` 达标、KV260 Vivado `WNS >= 0` 4 项物理断言）；待接入代工厂商业 PDK 后方才签核 **`G3-Tapeout`**（商业 SRAM 宏替换、MMMC STA、UPF 低功耗、DFT 扫描链、SDF 后仿与 100% LEC），绝不在未接入 PDK 前虚报流片级时序与功耗签核。

![MXU 3 级 mac_pe 流水与双体 ACC 后台刷回时序](assets/uarch_mxu_pipeline.svg)

**图 2-1：`MXU` 3 级 `mac_pe` 算术流水、`Port M3 ‖ Port M4` 同拍并行预取与双热寄存器后台刷回 `ACC` 时序**

---

## 3. Gen-1 架构目标 vs. Iter-1 实现偏差与 4T PPA 摘要

> **演进基线说明**：本章内容已完整承接 `Iter-1` 至 `Phase 2A-1` 实测闭环基线并冻结 `Phase 2A-2` 视觉 CNN 全通路 PPA 增量预算（保留本节原中文标题以兼容跨文档锚点引用）。

### 3.1 `Phase 2A-1` 全流水化实测闭环与 `Phase 2A-2` 实现态演进矩阵

在 `Iter-1` 首轮全栈贯通之后，`Phase 2A-1` 通过 `OPT-I2-01..05` 与 `[CONTRACT-ECO-21C-04]` 已一次性清零外围串行状态机与逻辑深度债务，并完成实测闭环：**全片等效逻辑降至 `~1,618.9 kGE`（占 `2,535 kGE` 预算 `63.9%`）、`npu_top` 逻辑深度 `ltp = 120`、真同步宏 `28×$mem_v2 = 297 KB`、`mlp_64x192x192_res = 6,346c`（较 `Iter-1` 提速 `3.32×`）**。在此底座之上，`Phase 2A-2` 保持 `ISA v1.0` 39 条冻结编码零改动，增量激活 5 条视觉指令与 `PPU` `UINT8 / FP16` 出站路径；各引擎跨阶段实现态演进矩阵如下表所示。

**表 3-1：Gen-1 锁定微架构目标、`Phase 2A-1` 已实测闭环基线与 `Phase 2A-2` 视觉演进矩阵**

| 硬件子模块 | Gen-1 4T 锁定目标形态 | `Phase 2A-1` 已实测闭环基线（`~1,618.9 kGE`, `ltp = 120`, `28×$mem_v2 = 297 KB`, `mlp = 6,346c`） | `Phase 2A-2` 视觉 CNN 全通路冻结增量（及 `Iter-2B` 尾项） |
| :--- | :--- | :--- | :--- |
| **`MXU · IBUF_A / B`** | `IBUF_A` `4 KB`（`8×32×128b` `1R1W` 斜向宏）+ `IBUF_B` `2×1 KB` 乒乓同步宏（共 `6 KB`），`Iter-2B` 增配入口随路 W4A8 解包 | **已实测闭环**：`IBUF_A` 升级为 `4 KB`（`8×32×128b` 同步宏 + `64 B` 配对缓冲），纯逻辑较 `Iter-1` 降 `-141.7 kGE`、`mxu_top ltp = 59 (K0=2) / 62 (K0=8)`、`64×256×64 = 626c`、`mlp = 6,346c`；`IBUF_B` 暂为 `2×128 B` 乒乓寄存器 | `Phase 2A-2` 零改动沿用 `4 KB IBUF_A` 底座；**`Iter-2B`** 补齐 `IBUF_B` `2×1 KB` 同步宏（使全片闭环 `38` 块 `303 KB`）与 W4A8 / `FP16` 矩阵通路 |
| **`TMA_LD / TMA_ST`** | 双工 `256b` AXI4、`16-Outstanding` 深流水 + 随路 `Im2Col / Resize / KV_APPEND`，`ltp <= 120` | **已实测闭环**：`TMA_LD` 16-Outstanding 逼近 `1.05 cyc/beat`、`TMA_ST` INCR16 提速 `4.65×`，`tma_top ltp = 82`（较 `Iter-1` 降 `-66.9%`），`l1_xbar ltp = 79` | **`Phase 2A-2`（`+40–65 kGE`）**：新增 `TMA_LOAD_IM2COL` 无除法坐标机、`TMA_RESIZE`（多拍迭代恢复除法器 `16–32` 拍、`m == 0` 单拍直出、核内 `Port M1` 2:1 共享保 `l1_xbar` 9 口不变）与 `256b LUT_SRAM` 直写口；`Iter-2B` 补 `KV_APPEND / TRANSPOSE` |
| **`PPU` 融合流水线** | 3 级定点真流水（`II = 1`，256 拍排空 `16 KB ACC`）+ `UINT8 / FP16 / BF16` 出站与 `ACC_RESCALE` | **已实测闭环**：S1/S2/S3 三级全流水达 `II = 1`（排空 `16 KB ACC` 压至 `256` 拍，提速 `5.71×`），`ppu_top ltp = 90`（达标算术内控 `<= 90`），激活 `INT32 → INT8` 通路 | **`Phase 2A-2`（与 VEC 合计 `+220–290 kGE`）**：增开 `out_dtype = UINT8 (0x1)` 与 `scale_is_fp16 = 1 → FP16 (0x8)` 出站（4–5 级流水、`int33_to_fp32_rne` 免 64b LZC、32 B 整行写回 `WSTRB = 32'hFFFF_FFFF`），守 `ltp <= 120`；`Iter-2B` 补 `ACC_RESCALE` 与 `FP32/BF16` |
| **`Vector & LUT_SRAM`** | 16-Lane 流水 + `VEC_FMA / CAST / QUANT / PERM / REDUCE / SFU` + `4 KB LUT_SRAM` + `0.5 KB V_MASK` | **已实测闭环**：升级 2 级全流水达 `16 elems/cyc`，`vector_top ltp = 113`（达标全片门禁 `<= 120`），暂未例化 `4 KB LUT_SRAM` | **`Phase 2A-2`**：一次落盘 `4 KB $mem_v2 LUT_SRAM`（`8` 块宏，`~15–20 kGE`，KV260 `distributed ~600 LUTM, 0 BRAM36`）+ `8-Lane 256 B` 活跃缓存选通（`~20–35 kGE`，稳态 `8 elems/cyc`），并增 `VEC_FMA / VEC_CAST` 3 级流水守 `ltp <= 120`；`Iter-2B` 复同块 `4 KB` 宏补浮点 SFU / `V_MASK` |

### 3.2 `Phase 2A-1` 4T 完整配置 Yosys 五维 PPA 与逻辑深度（`ltp`）实测核算

基于开源综合器 Yosys 0.71 对 `Phase 2A-1` 闭环态 `GEN1_4T` 完整配置（`PHYS_K0 = 8, L1_KB = 256, AXI_DATA_W = 256, ASYNC_AXI_CDC = 0/1`）的同口径实测审计，单核纯逻辑等效门数由 `Iter-1` 的 `~1,821 kGE` 净降至 **`~1,618.9 kGE`**（`CDC = 1` 为 `~1,639.2 kGE`），仅消耗 `2,535 kGE` 预算的 **`63.9%`**。全片 **`28` 块（`297 KB`）大容量存储 100% 推断为 `$mem_v2` 宏**，全网表 `0 $_DLATCH`、`0` 条 `Replacing memory` 告警，全片展平态 `npu_top ltp -noff` 由 `254` 收敛至 **`120`**（详见 [2.5 SoC/PPA 详设](../rtl/docs/2.2_soc_integration_ppa_lld.md) 与 [Yosys 4T PPA/LTP 实测报告](../ppa/gen1_4t_yosys_ppa_ltp_report.md)）。

**表 3-2：`Phase 2A-1` 4T 完整配置（`PHYS_K0=8`）Yosys 0.71 同口径面积、`$mem_v2` 宏推断与 `ltp -noff` 实测汇总表**

| 模块分组 | `1.4` 面积预算（kGE） | `Phase 2A-1` 实测折算 | `$mem_v2` 实测 → `Phase 2A-2` → Gen-1 终态 | Yosys `ltp -noff` 实测级数与健康度 |
| :--- | :---: | :---: | :---: | :--- |
| `Global CSU` + `Core Frontend` | `160` | **`~33.0 kGE`** | `2` 块 (`5 KB`) → `2` 块 (`5 KB`) → `2` 块 (`5 KB`) | `CSU = 30 / FE = 120`（全片最长路径决定项，压线达标） |
| `TMA_LD/ST`（含 4KB 拆包器） | `275` | **`~85.5 kGE`** | `0` 块 → `0` 块 → `0` 块 | `TMA = 82`（较 `Iter-1` 降 `-66.9%`，留 `38` 级裕量给 `Phase 2A-2`） |
| `MXU`（3 级 `mac_pe` + `4 KB IBUF_A` + `ACC`） | `1,400` | **`~1,170.3 kGE`** | `10` 块 (`36 KB`) → `10` 块 (`36 KB`) → `12` 块 (`38 KB`) | **`mac_pe = 37/62 · mxu_top = 59/62`**（`4 KB IBUF_A` 升级后 `K0=8` 稳守 `62`） |
| `PPU` + `Vector ALU` | `450` | **`~264.9 kGE`** | `0` 块 → **`8` 块 (`4 KB` `LUT_SRAM`)** → `8` 块 *(含 `V_MASK` 9 块 / `4.5 KB`)* | `PPU = 90 / VEC = 113`（`PPU` 达标算术内控 `<= 90`，`VEC` 达标 `<= 120`） |
| `L1 Crossbar` + `soc_top` | `250` | **`~65.2 kGE`** *(CDC=1: `~85.5`)* | `16` 块 (`256 KB`) → `16` 块 (`256 KB`) → `16` 块 (`256 KB`) | `Xbar = 79`（降 `-38.3%`）；10 通道格雷码 CDC 100% 标记 `ASYNC_REG` |
| **4T 单核总计（`Phase 2A-1` 实测）** | **`2,535 kGE`** | **`~1,618.9 kGE` (`63.9%`)** | **`28` 块 (`297 KB`) → `36` 块 (`301 KB`) → `38` 块 (`303 KB`)** | **`0 $_DLATCH / 0 Memory-to-FF 退化 / npu_top ltp = 120`（`mlp = 6,346c`）** |

### 3.3 `Phase 2A-2` 芯片级 PPA 增量预算与 `303 KB` 主 SRAM 闭合核算

本节在 `Phase 2A-1` 实测闭环基线（`~1,618.9 kGE`, `28×$mem_v2 = 297 KB`）上逐项核算 `Phase 2A-2` 视觉 CNN 全通路的逻辑面积、`$mem_v2` 存储宏与时序深度增量，确保 Wave 3 详设与 Wave 4 编码严格受控于 `2,535 kGE` 与 `ltp <= 120` 红线。

在预算取舍上，芯片架构主动将本阶段总逻辑增量压控在 **`+295–410 kGE`** 区间：一方面延后 `Iter-2B` 的浮点分段多项式 SFU、W4A8 / `FP16` 矩阵乘扩展与 `IBUF_B 2 KB` 同步宏，为下一阶段大模型通路保留 **`500+ kGE`** 安全余量，防止提前透支单核面积上限；另一方面，`4 KB LUT_SRAM` 后端虽一次落盘以零返工兼容 `Iter-2B`，但前端活跃缓存选定 **`8-Lane 256 B`**（`~20–35 kGE`）而非 `16-Lane`（选通开销将膨胀至 `~60–80 kGE`），因 `8 elems/cyc` 已足以将 `YOLOv8s` 全网 `~12M` 次 `SiLU` 耗时（`~1.5M` 拍）完全隐藏于 `MXU` `7.0M` 拍流水之内，扩宽至 `16-Lane` 只增面积无端到端增益。

**表 3-3：`Phase 2A-2` 芯片级 PPA 增量预算与片上主 SRAM 闭合核算表（`GEN1_4T`, `PHYS_K0 = 8`）**

| 预算条目 | 归属席位 | 等效逻辑估算（kGE） | `$mem_v2` 存储宏变化 | `ltp -noff` 门禁与关键物理防线 |
| :--- | :---: | :---: | :---: | :--- |
| **`Phase 2A-1` 实测闭环基线** | 全核已签核 | **`~1,618.9 kGE`** *(CDC=1: `~1,639.2`)* | **`28` 块（`297 KB`）** | `npu_top = 120`, `0 $_DLATCH`, `mlp = 6,346c` |
| **增量 1：`TMA_LOAD_IM2COL + TMA_RESIZE`** | `2.1a / 2.1b` | **`+40–65 kGE`** | `0` 块 | 无除法坐标机 + `16–32` 拍多拍恢复除法器（`m == 0` 单拍直出，严禁组合除法）+ `Port M1` 2:1 共享；守 `tma_top ltp <= 120` |
| **增量 2：`4 KB LUT_SRAM` + `8-Lane 256 B` 活跃缓存** | `2.1c` | **`+35–55 kGE`** *(`4 KB` 宏 `~15–20` + 缓存选通 `~20–35`)* | **`+8` 块（`+4 KB`）** *(已含于 `303 KB` 预算)* | ASIC 推断 `8×$mem_v2`；KV260 走 `distributed ~600 LUTM, 0 BRAM36`；稳态 `8 elems/cyc` 规避 16-Lane 选通税 |
| **增量 3：`PPU FP16 (0x8)` 出站 + `VEC_FMA / VEC_CAST`** | `2.1c` | **`+220–290 kGE`** | `0` 块 | `PPU FP16` 拆 4–5 级流水（内部 `int33_to_fp32_rne` 免 64b LZC）；`VEC_FMA / CAST` 拆 3 级流水；守 `ppu / vector ltp <= 120` |
| **`Phase 2A-2` 预期全片总计** | **芯片全团队** | **`~1,920–2,030 kGE`** *(占 `2,535 kGE` **`75.7%–80.1%`**)* | **`36` 块（`301 KB`）** | **仍留 `~500+ kGE`（`505–615 kGE`）裕量给 `Iter-2B W4A8 / 浮点 SFU`；仅余 `Iter-2B` `IBUF_B 2` 块（`2 KB`）即闭环全片 `38` 块（`303 KB`）** |

**本节结论**：
- **逻辑面积与跨阶段余量闭合**：`Phase 2A-2` 全片预期逻辑落于 `~1,920–2,030 kGE`（预算占比 `75.7%–80.1%`），严守 `2,535 kGE` 上限并为 `Iter-2B W4A8 / 浮点 SFU` 留出 `500+ kGE` 裕量。
- **片上主 SRAM 与 KV260 资源受控**：真同步 `$mem_v2` 宏由 `28` 块（`297 KB`）升至 `36` 块（`301 KB`），KV260 上 `4 KB LUT_SRAM` 走分布式存储（`~600 LUTM, 0 BRAM36`），全片仅余 `Iter-2B` `IBUF_B 2` 块（`2 KB`）即闭环 `38` 块（`303 KB`）。
- **时序深度防线锁定**：通过多拍迭代恢复除法器（`16–32` 拍）、`VEC_FMA / VEC_CAST` 3 级流水及 `PPU FP16` 4–5 级流水（`int33_to_fp32_rne` 免 `64b LZC`），全片持续守住 `npu_top ltp <= 120` 红线。

---

## 4. 跨栈契约保障与 HW→SW 爆炸半径边界

### 4.1 支撑编译器与 Runtime `SW-ECO-01..03` 的三大硬件底层不变量

芯片 RTL 不仅实现指令集功能，还直接为上游编译器静态证明引擎与板端零信任 Runtime 提供三条不可违背的硬件电路级契约：
1. **对称无标签 `16×4b` 计数事件与管道队头保序退休（支撑 `SW-ECO-01` 全 16 槽干涉图着色）**：核内 `EVT[0..15]` 在电路上是 **16 个完全对称、无硬件保留标签的 4-bit 饱和防回绕计数信号量**（上限 `15`，满 `15` 再加立即上报 `IRQ_EVENT_OVF` 绝不回绕归零）；且支持多在途 AXI 突发的管道（如 `TMA_LD`、`TMA_ST`）严格按各自管道命令 FIFO **队头顺序**且在数据写入 L1 可见 / `BRESP` 全部收齐后才触发紧随的 `SET_EVENT`，结合核内无条件跳转跳过 `WAIT_EVENT` 的特征，从硬件电路上保证编译器可将全 16 槽自由用于全局活跃期干涉图着色而无乱序偷牌风险。
2. **`@AGU` 纯按位异或双缓冲电路对跨 BG 多比特掩码的原生透明性（支撑 `SW-ECO-02`）**：`core_frontend` 内 `@AGU0..7` 的有效片上行地址计算电路严格为纯按位异或 `eff_addr = (base_acc + offset) ^ (pp_phase ? pp_xor : 0)`，硬件**从未限制 `pp_xor` 只能是单比特 2 次幂**。只要软件分配的区间 `[a, b]`（$a = \text{base\_line}, b = a + L - 1$）满足无进位混叠充要式 `(a ^ b) < (pp_xor & -pp_xor)` 且双槽 `< L1_MAX_LINES`，硬件即可单拍零开销支持同 BG 乒乓及 **`BG1(0x0800) ↔ BG2(0x1000)`（`pp_xor = 0x1800`）等全部 6 组跨 BG 异岛零争用双缓冲**，同时原生允许 180° 异相消费者在 `AGU_INIT` 中直接以高槽 `init_l1 = base_line ^ pp_xor` 起步。
3. **非对称零点行尾填充解耦与 8 槽 48-bit 物理围栏保护（支撑 `SW-ECO-03`）**：`TMA_LOAD_2D` 开启 `zero_pad_en = 1` 时，对行尾不足 `32 B` 或越界补齐字节严格填充 `CSR_TMA_LD_SHAPE.pad_val[7:0]`（由编译器填入输入激活真实零点 `act_zp`，与 `PPU` `CSR_POSTOP` 输出侧 `relu_zp` 彻底解耦），消除尾块非对称量化偏差；同时 `Global CSU` 将 `G0 (CSR_EXT_BASE_0..7)` 锁死为 Host MMIO 独占只写（核内 `CFG_SETI` 触碰即抛 `IRQ_ILLEGAL_INSN`），配合两阶段排空期间恒报 `RUN` 状态，与 Runtime 基于 `.npub` `0x58` `ext_io_min_bytes[3]` 的派发前物理缓冲区下界核验共同闭合全 8 槽 DMA 安全围栏。
4. **`CSU_CAP_MASK_LO[5] (CAP_IM2COL)` 激活契约与双阶能力隔离**：`Phase 2A-2` 将 `Global CSU` 只读能力字 `CSU_CAP_MASK_LO` 从 `32'h0000_0001` 升级为 **`32'h0000_0021`**（`bit[0] CAP_INT8 = 1` 且 **`bit[5] CAP_IM2COL = 1`**），对外统一标识视觉 CNN 全通路已就绪（覆盖 `TMA_LOAD_IM2COL`、`TMA_RESIZE`、`VEC_FMA`、`VEC_CAST`、`VEC_SFU` 的 `INT8/UINT8` 256-entry LUT 模式以及 `PPU_STORE` `UINT8 / FP16` 出站）。`bit[1] (CAP_FP16)` 严格保持 `0` 至 `Iter-2B` 全链路 `FP16` 矩阵与浮点超越函数就绪，防止 Runtime 误判全链路浮点能力；Host 驱动加载 `.npub` 前执行 `(req_cap_mask & CSU_CAP_MASK_LO) == req_cap_mask` 硬核验，零风险拦截不兼容模型包。

### 4.2 硬件微架构变更的 HW→SW 爆炸半径守门规则

在 `Phase 2A-1` 流水拆拍及后续 `Gen-2 20T` 扩展中，任何 RTL 修改必须先对照下表核定跨栈爆炸半径：凡属 `L0` 的内部存储宏替换或保持外部拍数不变的组合拆拍，软件栈零改动；凡属 `L1` 的管道吞吐率或排空深度调整，必须同步更新共享耗时原语 `sw/common/hw_cost_primitives.py` 与 `1.4 CA Model`；凡触及 `L2` 几何、分形排布、同步原语或 MMIO 契约的改动，严禁私自改码，必须先走架构联席 ECO 重冻上下游设计文档。

**表 4-1：芯片微架构与 PPA 调整对软件/验证栈的爆炸半径分级守门表**

| 硬件 RTL 调整类型 | 爆炸半径分级 | 受影响跨栈组件与文档真源 | 准入协同要求 |
| :--- | :---: | :--- | :--- |
| **`IBUF_A` 同容量换 SRAM 宏、`PHYS_K0` 切换、内部寄存器重定时（不改外部周期公式）** | **`L0`（零软件改动）** | 仅 `rtl/` 内部与 [`npu_sku_params.jsonc`](../arch/configs/npu_sku_params.jsonc) | 模块白盒自检 + `4.1` 跨折叠 `0-ULP` 盲测回归通过即可合入 |
| **四引擎流水化拆拍或微缓冲容量升级改写单拍吞吐、驻留阈值或启动/排空常数（如 `OPT-I2-01..05`，含 `IBUF_A 4 KB` `K_t <= 256` 零驱逐阈值同步）** | **`L1`（仅代价同步）** | `sw/common/hw_cost_primitives.py`、`1.4 CA Model`、`4.1` 周期断言、`4.3` 最优性门限 | `2.1 + 1.4` 先行锁定新闭式耗时方程与驻留阈值，与 RTL 改造同批次重标定 `CA vs. RTL < 15%` |
| **改动 `16×8×16` 分形几何、`4-BG` 地址译码、`16×4b` 事件语义、`PPU` 级序或 `CSU` MMIO** | **`L2`（全栈高危红线）** | [ISA 规范](../arch/specs/npu_isa_v1.md)、[L2 Pinlist](../rtl/docs/p1_mas_pinlist.md)、`3.1 / 3.2a-c / 3.3`、`4.1–4.4` 全栈 | 非重大架构收益严禁改动；确需变更须经 `1.1–1.4 + 2.2` 联席 ECO 与独立红队复核后先行重冻文档 |

---

## 5. 芯片硬件总体测试维度与双层验证风险版图

### 5.1 芯片级六大总体硬件验证风险维度

端侧 NPU 硬件缺陷最具破坏性的形态并非单算子冒烟算错，而是在多管道并发反压、跨 `4 KB` 非对齐突发、多拍总线错误抽干、异频 CDC 亚稳态或综合器静默存储退化下引发的系统级死锁与硅片面积失控。因此在进入各模块 L3 详设与具体测试用例表之前，芯片顶层先行划定六大总体硬件验证维度及其防范的硅片级失效后果，所有模块白盒自检与独立盲测均须向这六个风险面收敛对齐。

**表 5-1：芯片硬件六大总体测试维度、防范的硅片级失效模式与验收准出判据表**

| 总体硬件验证维度 | 防范的硅片级致命失效模式 | 核心极限激励与边界构造要求 | 硬性验收与准出判据 |
| :--- | :--- | :--- | :--- |
| **1. ISA 全位域译码、特权隔离与精确异常** | 非法 `rsvd(0)` 或未启用指令被静默当 `NOP` 放过，核内误写 `G0` 篡改物理 DDR 基址，或越界写脏 L1 后才迟报中断 | 遍历未定义 `(CLASS, OPCODE)`、动静态 `rsvd(0)` 单比特翻转、`CFG_SETI` 写 `G0(0x00..07)`、写只读 `S0..S3`、越界访问 `L1 >= 0x2000` 及 `ACC > 0xC1FF/0xC9FF` | 单拍精准拉高 `IRQ_ILLEGAL_INSN` 或 `IRQ_L1_OOB`、精确锁存 `CSU_FAULT_PC`，且片上 SRAM / `G0` **零脏写污染** |
| **2. 五管道并发反压、快照隔离与 `16×4b` 计分板** | 高频改写同组 Shadow CSR 污染在途长指令（WAR），5 管道 FIFO 满反压锁死无关管道，或事件槽满 `15` 回绕归零丢令牌 | 5 管道全满（深度 8）随机反压 + 4 级满嵌套循环（含 `cnt=0` 跳过与 `@AGU` 跨 BG `pp_xor=0x1800`）+ 单槽 `15/16` 令牌极限并发压测 | 在途命令快照零篡改，`LOOP_END` 零气泡回跳，满 `16` 精准触发 `IRQ_EVENT_OVF`，正常完结 `HALT` 前全 16 槽严格归零 |
| **3. AXI4 4KB 页拆包、非对齐 `WSTRB` 与错误/复位两阶段排空** | 突发跨 `4 KB` 页界挂死 SoC 互连，尾块非对齐写踩脏相邻 DDR 字节，或多拍 `SLVERR` / 中途 `SOFT_RESET` 留下孤儿事务锁死总线 | 首尾 `1..31 B` 全字节偏移 + 跨 `4 KB` 长突发 + `Axi4ProtocolChecker` 全程挂载 + 4~16 拍读突发中途注入 `SLVERR/DECERR` 与高峰在途 `CSU_SOFT_RESET` | `0` 条 AMBA AXI4 协议违例，DDR `0xAA/0xCC` 哨兵字节零越界污染，排空期恒报 `RUN` 直至 `!axi_inflight_any` 后 100% 干净恢复可二次重跑 |
| **4. L1 `4-BG×4-SB` 原子组读与跨 `PHYS_K0` 折叠算术等价** | `M3/M4` 半赢放行导致激活权重错拍，9 主端口同抢单 BG 饿死低优先级管道，或 `PHYS_K0=8/4/2` / `PPU` 64-bit `RNE` 半值边界出现 `1-ULP` 漂移 | `M3 ‖ M4` 并发叠加 `TMA/PPU/VEC` 同 BG 满载争用；极值累加 `±2^31 × 65535` + `shift=0..47` 奇偶半值舍入；同一 `.npub` 跨 `K0=8/4/2` 三网表回归 | 轮询仲裁零饥饿，全算子与全异常序列满足 **`PV Model == RTL(K0=8) == RTL(K0=4) == RTL(K0=2)` `0-ULP` 逐字节全等** |
| **5. 四态 `X` 态传播防护与异频互质时钟 CDC 稳定性** | 无复位算术流水或未初始化 SRAM 的 `X` 态穿透至 `valid / wstrb / irq_out`，或 `ASYNC_AXI_CDC=1` 在互质频比下格雷码指针亚稳态丢包 | 开启四态仿真多随机初值 Seed X-prop 注入；在 `clk_core : clk_axi` 互质异步频比（如 `1000 : 333 MHz`、`137 : 250 MHz`）叠加双端极端满/空抖动下长跑多图 | 控制握手线、写使能与中断输出全程 **零 `X/Z` 态泄露**，异步桥零丢包、零重包、零死锁且数据逐字节一致 |
| **6. 可综合性、36 块存储宏零退化与 FPGA/ASIC 物理时序深度** | RTL 混入组合环路或隐式锁存器，大容量数组退化为十万级触发器撑爆面积，或关键路径 `ltp` 失控导致 Vivado `WNS < 0` | 对全参数矩阵（`K0=8/2/4`、`CDC=0/1`、`npu_kv260_top`）实跑 `verilator --lint-only -Wall`、Yosys 0.71 `$mem_v2 / ltp -noff` 与 Vivado 物理实现检查 | **0 Warning / 0 Error / `0 $_DLATCH` / `0` 条 `Replacing memory` 告警**（`Phase 2A-1` `28` 块 → `Phase 2A-2` `36` 块含 `4 KB LUT_SRAM`），全片门禁上限 `ltp <= 120`（算术数据通路内控 `<= 90`），KV260 `WNS >= 0, TNS = 0` |

### 5.2 芯片研发白盒自检与测试组独立盲测的双层隔离分工

为防止“写 RTL 的工程师与写验证激励的工程师共用同一份错误微架构假设”造成同源漏检，芯片验证严格执行物理目录与人员席位双隔离（完整测试架构与覆盖率门限见 [4. 测试总设计](test_design_master.md) 及 [4.1 芯片验证详设](../verif/docs/4.1_hw_dv_lld.md)）：
- **第一层（芯片席位 `2.1a-c / 2.2 / 2.3` 白盒自检与内嵌 SVA）**：各 RTL 主笔席位在编码期必须在非综合宏保护下内嵌接口 `valid/ready` 稳定性、4-Line 组读原子性、`aux_reg` 16 拍刷写互斥及排空状态机不变量断言（SVA），每次改动必跑 Verilator `-Wall` 零警告与 Yosys 存储宏/锁存器/逻辑深度审计脚本，并经 `2.2 + 1.2` 独立只读架构检视后方可提测。
- **第二层（验证团队 `4.1 / 4.2 / 4.4` 零同源独立盲测）**：`4.1` 仅依据 [ISA 规范](../arch/specs/npu_isa_v1.md) 与 [L2 Pinlist](../rtl/docs/p1_mas_pinlist.md) 独立构建零共享代码的黄金参考模型 `PV Model`、`Axi4ProtocolChecker`、7 模块定向/随机反压激励、5 套编译参数网表交叉回归及结构覆盖率（Line / Branch / Toggle / FSM）闭环；`4.2` 与 `4.4` 进一步从真实算子极值与磁盘 `.onnx → npuc → C Runtime` 全栈链路驱动 Verilator RTL 与 KV260 实板完成 `0-ULP` 终验。
