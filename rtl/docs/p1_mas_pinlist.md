# `2.1` 芯片微架构总体架构与跨模块 MAS Pinlist 总览（7 大子模块 + `npu_top` 契约真源）

[TOC]

> **文档状态**：`Phase 2A-2` v2.0 冻结总览与跨模块接口真源（承接 `Phase 2A-1` 实测闭环基线，冻结 `Phase 2A-2` 视觉 CNN 核内跨模块快照、端口共享与防炸深度契约 · `2.2` 唯一主笔）  
> **归属主设计文档**：[`docs/chip_design_master.md`](../../docs/chip_design_master.md)  
> **上游锁定硬件单一真源（SSOT）**：  
> - 指令集与寄存器编码：[`arch/configs/npu_isa_v1.jsonc`](../../arch/configs/npu_isa_v1.jsonc) → `rtl/include/npu_isa_v1.svh`（`sha256: 8c353a80f6c30c89`）· [`arch/specs/npu_isa_v1.md`](../../arch/specs/npu_isa_v1.md)  
> - SKU 几何与片上存储参数：[`arch/configs/npu_sku_params.jsonc`](../../arch/configs/npu_sku_params.jsonc) → `rtl/include/npu_sku_params.svh`（`sha256: 8fd5f61f0c09539e`）  
> - 跨模块快照结构体定义：`rtl/common/npu_p1_pkg.sv` · [术语表](../../docs/glossary.md)

---

## 芯片硬件详设分册导航

为消除多席位职责混杂与源码倾倒，芯片硬件详细设计按职责域拆分为 **“1 篇全局架构与跨模块 Pinlist 总览（本文档）+ 4 篇独立子系统编码级详设 + 1 篇 FPGA 上板详设”**。各子模块内部状态机、业界方案对比、微架构公式推导与端到端逐拍走查均在下方对应分册中独立维护。

**表 0-1：芯片与 FPGA 硬件详细设计（LLD / MAS）分册导航总表**

| 分册编号 | 归属席位 | 独立详细设计文档（点击直达） | 覆盖 RTL 模块与核心内容 |
| :---: | :---: | :--- | :--- |
| **总览（本篇）** | `2.1` + `2.2` | **[`rtl/docs/p1_mas_pinlist.md`](./p1_mas_pinlist.md)** | `NPU Core` 7 大模块全局拓扑、时钟/复位域、16-bit 统一片上地址空间、5 管道异步派单机制、`§2.1~§2.3` 冻结 ISA/CSR/L1 契约真源表与跨模块 `valid/ready` Pinlist 汇总 |
| **分册 `2.1a`** | `2.1` 席位 1 & 2 | **[`rtl/docs/2.1a_frontend_csu_lld.md`](./2.1a_frontend_csu_lld.md)** | **`Global CSU` & `Core Frontend`**：MMIO 控制面、7 源 RW1C 中断与两阶段排空软复位（`CSU→TMA drain_req` 组合封锁协议）、`512×64b` 无复位单口同步 BRAM `inst_mem`（省 `73.1%` 单元）与 1.0 IPC 预取、4 级 Loop、`@AGU0..7`、Shadow CSR 快照与 `16×4b` 事件计分板 |
| **分册 `2.1b`** | `2.1` 席位 3 & 7 | **[`rtl/docs/2.1b_tma_l1xbar_lld.md`](./2.1b_tma_l1xbar_lld.md)** | **`TMA_LD/ST` & `L1 Crossbar`**：全双工 2D DMA、48-bit 寻址、AXI4 4KB 拆包器（`axi4_4kb_splitter`）、`TMA_COPY_L1` 1D/2D 搬运、多拍 `SLVERR` 丢弃排空状态机（`ld_discard_mode` 防死锁协议）、`256 KB` 4-BG×4-Bank 单口 SRAM 零冲突证明与 9 主端口轮询 Crossbar |
| **分册 `2.1c`** | `2.1` 席位 4, 5 & 6 | **[`rtl/docs/2.1c_mxu_ppu_vec_lld.md`](./2.1c_mxu_ppu_vec_lld.md)** | **`MXU`、`PPU` & `Vector ALU`**：`M0×K0×N0 = 16×8×16` 分形矩阵引擎与 `PHYS_K0=8/4/2` 时分折叠、双热累加寄存器 + `32 KB` 双 Bank `ACC` 与 $T_{\text{MXU}}$ 闭式周期推导、`PPU` 单遍 3 级融合重量化/激活/残差流水线、16-Lane SIMD / 1-Lane 标量统一向量引擎 |
| **分册 `2.2`** | `2.2` SoC & PPA | **[`rtl/docs/2.2_soc_integration_ppa_lld.md`](./2.2_soc_integration_ppa_lld.md)** | **SoC 顶层集成、CDC 与 ASIC PPA**：面向外部 SoC 客户的硬件 IP 集成用户指南、`npu_top / npu_kv260_top` 顶层互联、格雷码双时钟异步 FIFO（`async_fifo_gray`）以及 Yosys 0.71 综合审计（`Phase 2A-1` 实测 `28` 块、`Phase 2A-2` 升至 `36` 块 [`$mem_v2`](../../docs/glossary.md#term-mem-v2) 宏推断与 `2,535 kGE / 303 KB` PPA 核算清单） |
| **配套 `2.3`** | `2.3` FPGA 上板 | **[`fpga/kv260/kv260_bringup_lld.md`](../../fpga/kv260/kv260_bringup_lld.md)** | **Kria KV260 折叠实现与板级验证**：`PHYS_K0=2/4` Vivado BD、ZynqMP `S_AXI_HP0_FPD` 挂载、设备树 `uio_pdrv_genirq / udmabuf` 与实板 Bring-up 流程 |

---

## 0. 多 SKU 参数矩阵与设计铁律

### 0.1 多 SKU 参数化构建矩阵

全仓硬件源码位于 `rtl/`，采用 **100% 纯可综合 SystemVerilog**（零内嵌 DPI-C、零仿真专用宏分支）。通过顶层 `npu_top` 编译期参数，同一套源码可直接构建面向完整 4T 配置 ASIC 仿真综合与 KV260 FPGA 上板的目标网表，且对同一份 `.npub` 二进制指令包产生 **100% 逐字节一致（0-ULP Bit-Exact）** 的 DDR 输出与状态码。

**表 0-2：`npu_top` 多 SKU 编译期参数矩阵与 SSOT 溯源对照表**

| 顶层参数名（`npu_top`） | SSOT 源键（`npu_sku_params.jsonc`） | `GEN1_4T`（完整 4T 配置 ASIC/仿真） | `KV260_ITER1_K2`（Iter-1 100 MHz 上板） | `KV260_ITER3A_K4`（Iter-3A 终验） | 对 ISA / `.npub` 可见性 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`PHYS_K0`** | `skus.<sku>.phys_k0` | **`8`**（2,048 MAC，`F_K=1`） | **`2`**（512 MAC，`F_K=4` 折叠） | **`4`**（1,024 MAC，`F_K=2` 折叠） | **完全透明**（`CSU_SKU_GEOM` 恒报逻辑 `16×8×16`） |
| **`L1_KB`** | `skus.<sku>.l1_kb` | **`256`**（8,192 Lines，16 Banks） | **`256`**（完整配置不裁切） | **`256`**（完整配置不裁切） | `CSU_SKU_GEOM[27:20] = 8'd4`（Gen-2 扩至 `512`） |
| **`AXI_DATA_W`** | `skus.<sku>.axi_data_bits` | **`256`**（`32 B/beat`） | **`128`**（`16 B/beat`，接 `HP0`） | **`128`**（`16 B/beat`） | 透明（`TMA` 64B 移位缓冲自动适配拍宽） |
| **`AXI_ADDR_W`** | `common.EXT_ADDR_BITS` | **`48`** | **`48`** | **`48`** | 全链路 48-bit 物理寻址（支持 `> 4 GB` 高位 DDR） |
| **`AXI_ID_W`** | 固定位宽 | **`4`**（`ID[3]=0:IFETCH, 1:TMA_LD`） | **`4`** | **`4`** | 透明 |
| **`AXI_OUTSTANDING`** | `skus.<sku>.axi_outstanding` | **`16`** | **`8`** | **`16`** | 透明 |
| **`VEC_LANES`** | `skus.<sku>.vec_lanes` | **`16`** | **`16`** | **`16`** | 透明 |
| **`ASYNC_AXI_CDC`** | 顶层集成开关 | **`1'b0`**（同频直通）或 **`1'b1`** | **`1'b0`**（100 MHz 同频） | **`1'b1`**（核与总线异频隔离） | 置 `1'b1` 时自动例化 10 通道格雷码异步 FIFO |
| **`WDT_TIMEOUT_CYC`** | 看门狗超时阈值 | **`268,435,456`**（$2^{28}$ 拍） | **`268,435,456`** | **`268,435,456`** | 单测可缩至 `512~1024` 拍快速实测 `WDT_TIMEOUT` |

> **矩阵维度顺序统一规范**：全仓硬件与编译器文档矩阵乘法维度严格统一为 **`(M, K, N)`**，对齐硬件原子分形阵列 **`M0×K0×N0 = 16×8×16`**（即 $A[M, K] \times B[K, N] = C[M, N]$，其中 $M$ 为输出行数、$K$ 为内积归约深度、$N$ 为输出通道列数）。软件 L1 宏块 `(M_t, K_t, N_t)` 切分为 `(m_t, k_t, n_t) = (M_t/16, K_t/8, N_t/16)` 个硬件微块交由单条 `MXU_GEMM` 流式吞吐。

### 0.2 时钟/复位域架构与四条全局 RTL 铁律

1. **单核内同步时钟域 + 边界集中式 CDC 隔离**：核内全部 7 大子模块（`global_csu`、`core_frontend`、`tma_top`、`mxu_top`、`ppu_top`、`vector_top`、`l1_xbar`）100% 运行在单一同步时钟 `clk_core` 下，彻底消除核内跨时钟域时序收敛风险。外部 `s_axil_*` 与 `m_axi_*` 运行在 `clk_axi` 域，仅在 `npu_top` 壳层通过 `ASYNC_AXI_CDC` 参数选择同频直连或经 `async_fifo_gray` 格雷码双时钟异步 FIFO 桥接；`rst_n` 异步输入经两级同步器（`ASYNC_REG = "TRUE"`）分别产生异步置位、同步释放的 `rst_core_n` 与 `rst_axi_n`。
2. **标准 AMBA `valid/ready` 握手稳定性**：全芯片所有跨模块及外部总线接口均严格遵守“主端拉高 `valid` 后，在 `valid && ready` 同拍握手成功前，严禁撤回 `valid` 或变更 `payload`；且 `valid` 绝不组合依赖 `ready`”，从根源上杜绝组合逻辑环路。
3. **无复位同步读 SRAM/BRAM 宏推断铁律**：片上全部大容量存储阵列——包括 `Phase 2A-1` 实测闭环的 **`28` 块（`297 KB`：`16 × 16 KB` L1 单口 SRAM、`2 × 16 KB` 双 Bank `ACC`、`4 KB`（`512×64b`）指令缓冲 `inst_mem`、`1 KB`（`256×32b`）标量寄存器堆 `S0..S255` 与 `8 × 512 B (32×128b)` `1R1W` 斜向交错同步宏 `IBUF_A`）**、`Phase 2A-2` 一次落盘的 **`4 KB` `LUT_SRAM`（`8 × 16×256b (512 B)` 同步宏，合计 `36` 块 `301 KB`；KV260 走分布式存储 `~600 LUTM, 0 BRAM36`）**，以及 `Iter-2B` 补齐的 `IBUF_B` `2 × 1 KB` 乒乓同步宏（全片闭环 **`38` 块 `303 KB`**，含 `Iter-2B V_MASK` 计 `39` 块 / `303.5 KB`）——一律采用**无复位写 + 同步注册读（或分布式 LUTRAM 宏）**封装，确保 Yosys 综合 `0` 条 `Replacing memory ... with list of registers` 告警、Vivado 100% 映射硬件 BRAM/URAM/LUTRAM。
4. **单一真源（SSOT）零魔数与异常双端等价契约**：全部 Opcode、Class、CSR 编号、MMIO 偏移与地址常量均由 `rtl/include/npu_isa_v1.svh` 与 `npu_sku_params.svh` 自动派生；全部 6 类硬件异常中断与两阶段排空软复位严格遵守硬件 RTL 与架构参考模型（`PV Model`）逐拍等价契约。

### 0.3 `rtl/` 目录源码物理落盘清单

核内 7 大功能子模块、顶层 `soc_top` CDC 集成壳层与自动派生的 SSOT 头文件在 `rtl/` 目录下按席位边界严格物理隔离，各目录仅包含纯可综合 SystemVerilog 实体而绝不混入测试激励或仿真专用宏。所有跨模块引用的枚举常量与按值快照 `packed struct` 统一收敛于 `rtl/include/*.svh` 与 `rtl/common/npu_p1_pkg.sv`，下表列出全部可综合源码文件的物理落盘路径与对应详设分册。

**表 0-3：`rtl/` 目录可综合源码模块清单表**

| 子系统归属 | 物理路径 | 核心硬件实体 | 对应详设分册 |
| :--- | :--- | :--- | :---: |
| **公共 SSOT 与结构体** | `rtl/include/{npu_isa_v1,npu_sku_params}.svh`、`rtl/common/npu_p1_pkg.sv` | 自动生成 SSOT 常量宏、5 管道按值快照 `packed struct` | 本总览 `§2 / §3` |
| **席位 1：`Global CSU`** | `rtl/global_csu/global_csu.sv` | AXI4-Lite Slave、MMIO、Doorbell、7 源 RW1C IRQ、WDT、PMU、排空软复位 | [`2.1a`](./2.1a_frontend_csu_lld.md) |
| **席位 2：`Core Frontend`** | `rtl/core_frontend/{core_frontend,scalar_rf_256x32}.sv` | `512×64b` 同步 BRAM `inst_mem`、64b 译码、4 级 Loop、`@AGU0..7`、Shadow CSR、5×8 快照 FIFO、`16×4b` Event SB、`S0..S255` | [`2.1a`](./2.1a_frontend_csu_lld.md) |
| **席位 3：`TMA_LD/ST`** | `rtl/tma/{tma_top,axi4_4kb_splitter}.sv` | `IFETCH` + `TMA_LOAD_2D` + `TMA_STORE_2D` + `TMA_COPY_L1`、4KB 拆包、64B 对齐移位、`SLVERR/drain` 丢弃排空 | [`2.1b`](./2.1b_tma_l1xbar_lld.md) |
| **席位 4：`MXU & ACC`** | `rtl/mxu/{mxu_top,mac_pe,acc_dual_bank_32kb}.sv` | `IBUF_A/B` 4-Line 预取、`16×PHYS_K0×16` 折叠点积树、3 级 DSP48E2/ASIC MAC 叶子核（`mac_pe`）、双热累加寄存器 + `32 KB` 双 Bank `512b` `ACC` | [`2.1c`](./2.1c_mxu_ppu_vec_lld.md) |
| **席位 5：`PPU`** | `rtl/ppu/ppu_top.sv` | 16-Lane 3 级融合流水线（`INT64 Bias → 49b 缩放 → RNE/RTZ → Act → ResAdd → INT8 Sat`） | [`2.1c`](./2.1c_mxu_ppu_vec_lld.md) |
| **席位 6：`Vector ALU`** | `rtl/vector/vector_top.sv` | 16-Lane INT8 / 8-Lane INT32 SIMD 与 `0xF000..0xF0FF` 1-Lane 标量自动退化、行广播、尾块掩码 | [`2.1c`](./2.1c_mxu_ppu_vec_lld.md) |
| **席位 7：`L1 Crossbar`** | `rtl/l1_xbar/{l1_xbar,sp_sram_512x256}.sv` | 9 主端口 × 16 单口 SRAM Bank（`4-BG × 4-Bank`）、组读原子授权、每 Bank 独立 RR 仲裁、`L1_OOB` 硬阻断 | [`2.1b`](./2.1b_tma_l1xbar_lld.md) |
| **`2.2` SoC 顶层封装** | `rtl/soc_top/{npu_top,npu_kv260_top,async_fifo_gray}.sv` | 7 模块单核集成、双路复位同步器、10 通道格雷码异步 CDC 桥、KV260 参数化顶层封装壳 | [`2.2`](./2.2_soc_integration_ppa_lld.md) |

---

## 1. 七大模块拓扑与并发机理

### 1.1 npu_top 全局互联拓扑

```mermaid
flowchart TB
    subgraph HOST_BUS["外部 SoC 接口 (clk_axi 域)"]
        AXIL["AXI4-Lite Slave\ns_axil_* (32b 控制面)"]
        AXI4["AXI4 Master\nm_axi_* (48b, 256/128b)"]
        IRQ["电平中断输出\nirq_out (Level-High)"]
    end

    subgraph NPU_CORE["单核 NPU Core 同步域 (clk_core)"]
        CSU["席位1: Global CSU\nMMIO / IRQ / 排空软复位"]
        FE["席位2: Core Frontend\n同步取指 / 译码 / 5x8 快照派单"]

        subgraph PIPES["5 条非阻塞异步执行管道"]
            TMA["席位3: TMA (Pipe 0/1)\n2D DMA / Im2Col / Resize"]
            MXU["席位4: MXU (Pipe 2)\n分形 MAC + 4KB IBUF_A + ACC"]
            PPU["席位5: PPU (Pipe 3)\n融合后处理 (INT8/UINT8/FP16)"]
            VEC["席位6: Vector (Pipe 4)\nSIMD/FMA/CAST + 4KB LUT"]
        end

        XBAR["席位7: L1 Crossbar\n9 主口 x 16 单口 SRAM (256KB)"]
    end

    AXIL <--> CSU
    CSU --> IRQ
    CSU -- "start / stop_fetch / soft_rst / EXT_BASE" --> FE
    CSU -- "drain_req / soft_rst" --> TMA
    TMA -- "inflight / fault" --> CSU
    FE -- "halt / fault / cur_pc" --> CSU

    FE <-- "ifetch 64b" --> TMA
    TMA <--> AXI4

    FE -- "cmd_ld(401b) / cmd_st(202b)" --> TMA
    FE -- "cmd_mxu(118b)" --> MXU
    FE -- "cmd_ppu(244b)" --> PPU
    FE <-- "cmd_vec(130b) & S0..S255" --> VEC

    TMA -- "lut_wr 256b (0xE000..0xE07F)" --> VEC
    MXU -- "acc_rd 512b/cyc" --> PPU

    TMA -- "M0..M2 (32B/cyc, M1 2:1共享)" --> XBAR
    MXU -- "M3/M4 (2x128B/cyc)" --> XBAR
    PPU -- "M5/M6 (32B/cyc)" --> XBAR
    VEC -- "M7/M8 (32B/cyc)" --> XBAR
```

**图 1-1：`npu_top` 七大硬件子模块全局互联与五管道异步派单拓扑图**

图中各子模块的核心职责、时钟域边界与关键通路带宽拆解如下：
- **外部 SoC 接口（`HOST_BUS`，`clk_axi` 域）**：暴露 32-bit `s_axil_*` 控制面从口（`64 KB` MMIO）、48-bit 全双工 `m_axi_*` 数据面主口（据 `npu_sku_params.jsonc`，`GEN1_4T` 为 `256-bit = 32 B/cyc @ 1.0 GHz`，单口峰值带宽 `32 GB/s`；`KV260_ITER1_K2` 为 `128-bit = 16 B/cyc @ 100 MHz`，单口峰值 `1.6 GB/s`）及 `irq_out` 高电平中断；顶层通过 `ASYNC_AXI_CDC` 参数选择同频直连或 10 通道格雷码异步 FIFO 桥接。
- **席位 1 `Global CSU`**：全片唯一控制面，托管 MMIO 寄存器、`DOORBELL` 对齐校验、7 源 RW1C 中断汇聚、看门狗（`WDT`）、64-bit 全局周期与 5 管道忙碌计数器（`PMU`），以及协同 `TMA` 的两阶段在途排空软复位（`ST_RESET_DRAIN / ST_FAULT_DRAIN`）。
- **席位 2 `Core Frontend`**：集成 `512×64b`（`4 KB`）无复位单口同步 BRAM `inst_mem` 与 `1.0 IPC` 前瞻预取器、4 级零气泡硬件循环栈、`@AGU0..7` 步进与 `pp_xor` 乒乓引擎、`48-bit` Shadow CSR、`S0..S255`（`1 KB`）标量寄存器堆、`5×8` 按值快照命令 FIFO 以及 `16×4-bit` 事件计分板（Event Scoreboard）。
- **席位 3–6 五条非阻塞异步执行管道**：`TMA` 承载 `Pipe 0 (TMA_LD)` 与 `Pipe 1 (TMA_ST / TMA_COPY_L1)`，内置 3 颗 `axi4_4kb_splitter`、`IFETCH` 共享 `AR/R` 仲裁及多拍 `SLVERR` 丢弃排空；`MXU`（`Pipe 2`）面向全代际混合精度矩阵乘（`INT8 / W4A8 / FP16 / BF16 → INT32 / FP32`，Gen-2 可选 `CAP_FP8`；Iter-1 先落地 `INT8×INT8→INT32`），集成 `IBUF_A/B` 预取、`16×PHYS_K0×16` 折叠点积归约树、双热累加器与 `32 KB` 双 Bank `512-bit` `ACC`（向 `PPU` 直供 `512 bit/cyc`）；`PPU`（`Pipe 3`）为单遍 3 级定浮点融合出站流水（`INT32/FP32 ACC → INT8/UINT8/FP16/BF16` 及 `ACC_RESCALE`；Iter-1 先落地 `INT32→INT8` 路径）；`Vector / SFU`（`Pipe 4`）面向全代际 `INT8 / UINT8 / INT16 / INT32 / FP16 / BF16 / FP32` 逐元素 SIMD、`VEC_QUANT`、`VEC_REDUCE / SFU` 与 `S4..S255` 1-Lane 标量退化算术（Iter-1 先落地 16-Lane `INT8` / 8-Lane `INT32` 与标量模式）。
- **席位 7 `L1 Crossbar`**：互连 `9` 个读写主端口（`M0..M8`）与 `4-BG × 4-Bank` 共 `16` 块 `16 KB` 单口同步 SRAM（总容量 `256 KB`，16 路并发聚合峰值带宽 `16 × 32 B = 512 B/cyc`），具备每 Bank 独立 Round-Robin 仲裁、`M3/M4` 4-Line 组读原子授权与前置 `L1_OOB` 零延迟写阻断。

### 1.2 串行指令到五管道并发机理

编译器产出的 `.npub` 指令段是一条按程序计数（`PC`）顺序排列的 64-bit 定长串行指令流，但硬件执行绝非逐条串行等待，而是通过 **“两级分块映射 + Issue 级按值快照派单 + 16×4b 计数事件同步 + 4-BG 物理隔离 L1”** 达成五管道全重叠流水：

1. **两级分块衔接（软件 L1 宏块 vs 硬件分形微块）**：编译器 `3.2b` 按 `256 KB` L1 容量将算子切分为软件宏块 `(M_t, K_t, N_t)`（例如 `(64, 64, 64)`），由硬件外层 `LOOP_BEGIN/END` 与 `@AGU0..7` 的 `pp_xor` 双缓冲驱动跨宏块迭代；在单个宏块内部，`Core Frontend` 仅发射 **1 条** `MXU_GEMM` 指令（携带快照 `m_tiles = M_t/16 = 4, k_tiles = K_t/8 = 8, n_tiles = N_t/16 = 4`），`MXU` 内部三维硬件状态机自动将其展开为 $4 \times 8 \times 4 = 128$ 个 `16×8×16` 原子分形微块连续吞吐，无需前端介入。
2. **5 管道非阻塞派单与异步抢跑时间轴**：`Core Frontend` 译出面向执行管道的指令（包括绑定了 `src_pipe / dst_pipe` 的 `SET_EVENT` 与 `WAIT_EVENT`）时，**绝不等待前一条长耗时指令执行完毕**，而是在发射当拍将解引用后的 `@AGU` 有效地址与当前依赖的 `48-bit Shadow CSR` 打包成自包含快照结构体，以 1 条/拍速度压入目标管道的深度 8 命令 FIFO（`Pipe 0: TMA_LD`、`Pipe 1: TMA_ST`、`Pipe 2: MXU`、`Pipe 3: PPU`、`Pipe 4: VEC`）。例如当 `MXU` 正在 `BG0/BG1` Ping 区计算第 $k$ 块（耗时数百拍）时，前端早已超前数条指令将第 $k+1$ 块的 `TMA_LOAD_2D` 压入 `TMA_LD` FIFO 并发预取至 Pong 区，同时 `PPU` 正在从另一 `ACC Bank` 将上一层输出融合重量化写回 `BG2`，三者在物理时间轴上 100% 并行重叠。
3. **块分区 L1 16-Bank 零冲突物理底座（PM Ruling `#15` 锁定）**：`256 KB` L1（`8,192` 行 × `32 B/Line`，`L1_ADDR_W = 13`）摒弃会导致多张量全行碰撞的低 4 位纯交织，采用 **“高两位划分 4 个 64 KB Bank Group（`BG = line_addr[12:11]`）+ 低两位组内 4 路交织（`bank_in_bg = line_addr[1:0]`）”**。编译器将激活 `A`、分形权重 `B`、输出 `Out`、辅助表/残差 `Bias/Scale/ZP/Res` 分别锚定于 `BG0..BG3` 后，多管道并发访问在物理上落入完全不相交的单口 SRAM 宏，跨管道冲突率严格为 **0%**，且单组连续 4 行恒覆盖组内 4 个独立子 Bank，单拍稳定供给 `128 B/cyc`（详见 [`2.1b` 第 6 章](./2.1b_tma_l1xbar_lld.md) 数学证明）。
4. **全代际混合精度数据通路定位与分阶段落地落点（对齐 [`docs/project_plan.md`](../../docs/project_plan.md) 表 3-2）**：
   - **全代际架构目标（`Gen-1 / Gen-2` 一次冻结编码）**：硬件原生面向混合精度计算图——`MXU` 支持 `INT8 / W4A8`（`IBUF_B` 随路分组反量化）与 `FP16 / BF16`（`→ INT32 / FP32 ACC`，Gen-2 可选 `CAP_FP8`）；`PPU` 在 `ACC → L1` 出站单遍支持定点重量化（`INT8 / UINT8`）、`INT32 → FP16` 出站直出反量化、`FP32 → FP16/BF16` 融合输出及 `ACC_RESCALE`；`Vector / SFU` 支持 `INT8 / UINT8 / INT16 / INT32 / FP16 / BF16 / FP32` 逐元素运算、`VEC_QUANT(is_dequant=0/1)` 双向片上量化/反量化、`VEC_REDUCE (FP32)` 与 `VEC_SFU` 非线性超越函数。
   - **分阶段 RTL 落地范围**：① **`Iter-1`（首轮功能基线）** 先闭环 19 条活性 P1 指令（`INT8` 定点与 `INT32` 向量通路）；② **`Phase 2A-1`（已实测闭环）** 完成四引擎全流水化与 `4 KB IBUF_A` 同步宏升级（`~1,618.9 kGE`, `npu_top ltp = 120`, `28×$mem_v2 = 297 KB`）；③ **`Phase 2A-2`（视觉 CNN 全通路，累计 24 条活性指令，置位 `CSU_CAP_MASK_LO[5] CAP_IM2COL`）** 增量激活 `TMA_LOAD_IM2COL`、`TMA_RESIZE`、`VEC_FMA`、`VEC_CAST`（`5×5` 互转）、`VEC_SFU` `INT8/UINT8` 256-entry LUT（`4 KB LUT_SRAM` 一次落盘）及 `PPU_STORE` `UINT8 (0x1) / FP16 (0x8)` 出站反量化；④ **`Iter-2B`（3B LLM）** 激活 `MXU W4A8`（消费 `CSR_WGT_DEQUANT`）与 `FP16/BF16→FP32`、`PPU FP32→FP16/BF16` + `ACC_RESCALE` 以及全量 `VEC/SFU (FP16/BF16/FP32)` 与 `VEC_QUANT`；⑤ **`Iter-3A / 3B`** 在 KV260（`PHYS_K0=4`）100% 保留上述混合精度，并在 Gen-2 20T 按需点亮 `CAP_FP8` 与 `VEC_TOPK`。
5. **五大核心子系统典型 ISA 指令硬件执行走查图双向导航**：上述五管道并发机理在各子系统内部对应的“二维空间切分流向 + 多端口/多级流水逐拍重叠时间轴”完整执行过程专图，统一载于上游 [`docs/microarchitecture_core_detail.md`](../../docs/microarchitecture_core_detail.md)（`§1.2.1` `LOOP_BEGIN + @AGU` 乒乓派单图 2-4、`§2.2.1` `TMA_LOAD_2D ‖ TMA_STORE_2D` 与 `4-BG` 仲裁图 3-3、`§3.2.1` `MXU_GEMM` `M3 ‖ M4` 并行预取与双热寄存器排水图 4-3、`§3.3.1` `PPU_STORE` 三级融合与半行 `WSTRB` 写回图 4-5、`§3.4.1` `VEC_REDUCE + VEC_SFU` 标量广播闭环图 4-6），并与 [`arch/specs/npu_isa_v1.md`](../../arch/specs/npu_isa_v1.md) 对应指令章节双向互指。

### 1.3 核心微架构选型决策留痕总表

核内七项关键微架构分叉围绕单核 `≤ 2,535 kGE` 逻辑面积预算、`301 KB` 片上 SRAM 容量上限以及 `1.0 GHz` 时序收敛红线展开定量权衡。下表汇总每一处设计分叉的锁定方案、淘汰备选路线及其量化收益依据，供各 L3 分册承接展开完整推导。

**表 1-1：核内七大关键微架构设计分叉与量化选型留痕总表**

| 关键设计分叉点 | 我方锁定方案（采纳） | 淘汰备选方案 | 量化选型依据（各分册展开完整推导） |
| :--- | :--- | :--- | :--- |
| **1. 软复位与异常停机** | `CSU` + `TMA` 两阶段同步排空（`RESET_DRAIN / FAULT_DRAIN`） | 直接同步/异步清零核与 DMA | 杜绝 AXI 在途孤儿拍锁死 SoC `HP0` 总线；排空期对外恒报 `RUN` 防驱动提前释放 CMA 内存（见 [`2.1a` 第三章](./2.1a_frontend_csu_lld.md)） |
| **2. 4 KB 指令窗口缓冲** | 无复位单口同步读 BRAM（`512×64b`）+ `pc_next` 组合预取 | 异步读寄存器阵列 / 双口 BRAM | 消除 `32,768` 个 DFF 展开，`core_frontend` Yosys 单元数直降 **`-73.1%`**，同时保持循环回跳 0 气泡与 1.0 IPC（见 [`2.1a` 第四章](./2.1a_frontend_csu_lld.md)） |
| **3. Shadow CSR 防 WAR** | Issue 级按值快照打入 5×8 管道命令 FIFO | 全局 CSR 忙位阻塞前端发射 | 仅用 `~7 Kbit` 快照队列即彻底根除跨分块改写 CSR 的写后读停顿，保障双缓冲预取与计算全重叠（见 [`2.1a` 第六章](./2.1a_frontend_csu_lld.md)） |
| **4. `S0..S255` 标量堆** | 无复位 Compiled RF / 分布式 LUTRAM 宏 + `S0..S3` 硬连线 | `256×32b` 带复位 DFF 阵列 | 节省 `8,192` 个触发器与 256:1 大多路器；标量算术直接复用 `Vector` 1-Lane 模式，省去独立 RISC-V 标量核（见 [`2.1a` 第五章](./2.1a_frontend_csu_lld.md)） |
| **5. AXI4 4KB 与尾块** | 硬件纯组合 `axi4_4kb_splitter` + 64B 移位缓冲 + 精确 `WSTRB` | 强制软件按 4KB 拆指令与行对齐 | 对编译器与零拷贝外部张量 100% 透明，线速切分不跨 4KB 突发，非对齐尾块零越界踩脏（见 [`2.1b` 第 3–4 章](./2.1b_tma_l1xbar_lld.md)） |
| **6. L1 16-Bank 映射** | 块分区 `{line_addr[12:11], line_addr[1:0]}` + 16 路单口 SRAM | 低 4 位全交织 `line_addr[3:0]` | `A/B/Out/Aux` 四分法达成 **0% 跨管道 Bank 冲突**，省去高昂双口 8T SRAM 面积翻倍开销（见 [`2.1b` 第 6 章](./2.1b_tma_l1xbar_lld.md)） |
| **7. `MXU` 执行形态** | `16×PHYS_K0×16` 点积缩减树 + 双热累加器 + `32 KB` 双 Bank `ACC` | 经典 `16×16` 2D 串行波阵脉动阵列 | 0 波阵填充/排空气泡，`PHYS_K0 ∈ {8, 4, 2}` 控制同构且整数加法严格满足 Bit-Exact（见 [`2.1c` 第 3 章](./2.1c_mxu_ppu_vec_lld.md)） |

---

## 2. 硬件 SSOT 与统一地址空间

### 2.0 16-bit 片上地址空间与越界保护

全核指令操作数 `DST / SRC0 / SRC1` 共享统一的 16-bit 片上编址空间，通过高位前缀将片上 `L1`、双体专用累加器 `ACC_BANK0/1`、集群预留窗 `L2_WIN`、非线性查找表 `LUT_SRAM`、`@AGU0..7` 硬件指针别名与 `S0..S255` 标量寄存器堆正交隔离。所有片上写请求在进入存储阵列前均执行当拍组合地址边界预检，任何落入未实现区间或超出当前 SKU 物理上限的访问均在零脏写前提下立即触发 `IRQ_L1_OOB` 或 `IRQ_ILLEGAL_INSN`。

**表 2-1：统一 16-bit 片上地址空间映射与越界保护契约表**

| 16-bit 架构地址区间 | 逻辑空间别名 | 寻址粒度 | Gen-1（`256 KB` SKU）物理有效范围 | 硬件路由与越界/非法访问保护语义 |
| :---: | :--- | :---: | :---: | :--- |
| `0x0000 – 0xBFFF` | **`L1`** | `32 B / Line` | **`0x0000 – 0x1FFF`**（8,192 Lines = 256 KB；Gen-2 为 `0x0000–0x3FFF`） | 经 `l1_xbar` 映射至 16 个单口 SRAM Bank；访问 `>= L1_MAX_LINES`（如 `0x2000`）当拍组合阻断写使能并触发 **`IRQ_L1_OOB`**（严禁静默地址回绕） |
| `0xC000 – 0xC7FF` | **`ACC_BANK0`** | `32 B / Line` | **`0xC000 – 0xC1FF`**（512 Lines = 16 KB = 16 个 `16×16` `INT32/FP32` 微块；Iter-1 落地 `INT32`，Iter-2B 增开 `FP32`） | 紧耦合于 `mxu_top` 内部（不占 `l1_xbar` 带宽），仅 `MXU` 读写、`PPU` 只读；超出 `0xC1FF` 触发 **`IRQ_L1_OOB`** |
| `0xC800 – 0xCFFF` | **`ACC_BANK1`** | `32 B / Line` | **`0xC800 – 0xC9FF`**（512 Lines = 16 KB = 16 个 `16×16` `INT32/FP32` 微块；Iter-1 落地 `INT32`，Iter-2B 增开 `FP32`） | 与 `ACC_BANK0` 构成双缓冲累加器，乒乓异或掩码恒为 **`0x0800`**（由 `addr[11]` 选 Bank）；超出 `0xC9FF` 触发 **`IRQ_L1_OOB`** |
| `0xD000 – 0xDFFF` | **`L2_WIN`** | `32 B / Line` | Gen-1 未实现 | Gen-2 四核集群 `Shared L2` 直映预留窗口；Gen-1 访问触发 **`IRQ_L1_OOB`** |
| `0xE000 – 0xEEFF` | **`LUT_SRAM`** | `32 B / Line` | **`0xE000 – 0xE07F`**（`Phase 2A-2` 一次落盘 `4 KB` = `8 Banks × 16 Lines × 32 B`） | 自定义非线性激活查找表窗口：仅 `TMA_LOAD_2D` 旁路 `l1_xbar` 经专用 `256-bit` 直写口写入、`VEC_SFU` 只读（需经 `SET_EVENT / WAIT_EVENT(VEC)` 同步）；`Phase 2A-2` `INT8/UINT8` 直查用每 Bank 前 8 Line（`256 B`），`Iter-2B` `FP16/BF16` PWL 复用全 16 Line（`512 B`）；访问 `> 0xE07F` 或非法管道访问触发 **`IRQ_L1_OOB`** |
| `0xEF00 – 0xEF07` | **`@AGU0..@AGU7`** | 硬件指针别名 | **全 8 槽物理实现** | `Core Frontend` Issue 级检测到 `addr[15:3] == 13'h1DE0` 时，单拍透明替换为 `agu_eff[addr[2:0]]` |
| `0xF000 – 0xFFFF` | **`S0..S255`** | `4 B (32-bit)` | **`0xF000 – 0xF0FF`**（256 槽 = 1 KB） | 通用标量寄存器堆；`S0=0, S1=CORE_ID(0), S2=NUM_CORES(1), S3=CYCLE_LO` 硬连线只读；写 `S0..S3` 或访问 `> 0xF0FF` 触发 **`IRQ_ILLEGAL_INSN`** |

### 2.1 Iter-1 指令集位域与保留位检查

下表严格派生自 `arch/configs/npu_isa_v1.jsonc`（`npu_isa_v1.svh`），供 RTL 译码器、`PV Model`、`CA Model` 与编译器后端共同作为逐位对齐真源。**译码器必须在单拍内对任意未实现的 `(CLASS, OPCODE)`、任意非零 `rsvd(0)` 保留位或不支持的 `dtype` 立即触发 `IRQ_ILLEGAL_INSN`（严禁静默当 `NOP` 放过）**。

**表 2-2：Iter-1 锁定指令集（19 条）精确位域与非法保留位硬校验表**

| # | 助记符 | `CLASS[63:60]` | `OPCODE[59:54]` | `FLAGS[53:48]` | `DST[47:32]` | `SRC0[31:16]` | `SRC1[15:0]` | `rsvd(0)` 与合法性硬校验条件 | 归属管道 |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | `NOP` | `4'h0` (`SYS`) | `6'h00` | `0` | `0` | `0` | `0` | `[53:0] == 54'd0` | Issue |
| 2 | `SET_EVENT` | `4'h0` | `6'h04` | `[2:0]=src_pipe(0..4)` | `event_mask[15:0]` | `0` | `0` | `[53:51]==0, [31:0]==0` 且 `src_pipe <= 4` | `src_pipe` |
| 3 | `WAIT_EVENT` | `4'h0` | `6'h05` | `[3]=consume, [2:0]=dst_pipe` | `event_mask[15:0]` | `0` | `0` | `[53:52]==0, [31:0]==0` 且 `dst_pipe` 为 `0..4` 或 `7` | `dst_pipe` |
| 4 | `HALT` | `4'h0` | `6'h3F` | `[0]=notify_host` | `comp_code[15:0]` | `0` | `0` | `[53:49]==0, [31:0]==0` | All / CSU |
| 5 | `LOOP_BEGIN` | `4'h1` (`LOOP`) | `6'h00` | `[2]=dyn_sreg, [1:0]=lvl(0..3)` | `loop_cnt` 或 `sreg_addr` | `end_pc_off[15:0]` | `0` | `[53:51]==0, [15:0]==0`；`dyn_sreg=1` 时 `DST` 须在 `[0xF000, 0xF0FF]` | Issue |
| 6 | `LOOP_END` | `4'h1` | `6'h01` | `[1:0]=lvl(0..3)` | `[7:0]=agu_upd_mask` | `0` | `0` | `[53:50]==0, [47:40]==0, [31:0]==0` | Issue |
| 7 | `AGU_INIT` | `4'h1` | `6'h02` | `[4]=rst_on_exit, [3]=mode, [2:0]=slot` | `init_hi` 或 `pp_xor` | `init_lo` 或 `init_l1` | `[5:4]=rst_lvl, [3:0]=pp_lvl_mask` | `[53]==0, [15:6]==0` | Issue |
| 8 | `AGU_STEP` | `4'h1` | `6'h03` | `[4:3]=lvl, [2:0]=slot` | `step[31:16]` | `step[15:0]` | `0` | `[53]==0, [15:0]==0` | Issue |
| 9 | `CFG_SETI` | `4'h2` (`CFG`) | `6'h00` | `[5:0]=csr_id` | `imm48[47:32]` | `imm48[31:16]` | `imm48[15:0]` | 禁写 `G0(0x00..07)`、未定义 CSR 或非法特性位（见 `§2.2`） | Issue |
| 10 | `MOVI` | `4'h2` | `6'h02` | `[0]=is_fp16_low` | `sreg_dst` (`0xF004..0xF0FF`) | `imm32[31:16]` | `imm32[15:0]` | `[53:49]==0`；`is_fp16_low=1` 时 `SRC0==0`；禁写 `S0..S3` 及 `>0xF0FF` | Issue |
| 11 | `TMA_LOAD_2D` | `4'h4` (`TMA_LD`) | `6'h00` | `[5]=zpad, [4]=bcast, [3]=use_agu, [2:0]=base_id` | `l1_dst` (`@AGU`) | `ext_off_hi` 或 `@AGU_ext` | `ext_off_lo` 或 `0` | `use_agu=1` 时 `SRC1==0` 且 `SRC0` 为 `@AGU0..7`；Iter-1 `bcast==1` 触发 `ILLEGAL_INSN` | `TMA_LD(0)` |
| 12 | `TMA_STORE_2D` | `4'h5` (`TMA_ST`) | `6'h00` | `[4]=clip, [3]=use_agu, [2:0]=base_id` | `ext_off_hi` 或 `@AGU_ext` | `ext_off_lo` 或 `0` | `l1_src` (`@AGU`) | `[53]==0`；`use_agu=1` 时 `SRC0==0` 且 `DST` 为 `@AGU0..7` | `TMA_ST(1)` |
| 13 | `TMA_COPY_L1` | `4'h5` | `6'h02` | `[0]=mode_2d` | `l1_dst` (`@AGU`) | `l1_src` (`@AGU`) | `line_cnt` 或 `src_stride` | `[53:49]==0` | `TMA_ST(1)` |
| 14 | `MXU_GEMM` | `4'h6` (`MXU`) | `6'h00` | `[5]=wgt_same, [4]=acc_en, [3:0]=act_dtype` | `acc_dst` (`@AGU`) | `l1_a` (`@AGU`) | `l1_b` (`@AGU`) | Iter-1 仅允许 `act_dtype==INT8(0)` 且有效 `wgt_dtype==INT8(0)` | `MXU(2)` |
| 15 | `PPU_STORE` | `4'h7` (`PPU`) | `6'h00` | `[5]=acc_fp32, [4]=bias_en, [3:0]=out_dtype` | `l1_dst` (`@AGU`) | `acc_src` (`@AGU`) | `l1_bias` (`@AGU`) | Iter-1 仅允许 `acc_fp32==0` 且 `out_dtype==INT8(0)` | `PPU(3)` |
| 16 | `VEC_ADD` | `4'h8` (`VEC`) | `6'h00` | `[5]=sat_en, [4]=src1_s, [3:0]=dtype` | `l1_or_sreg` (`@AGU`) | `l1_or_sreg` (`@AGU`) | `l1_or_sreg` (`@AGU`) | Iter-1 `dtype` 为 `INT8(0)` 或 `INT32(3)`；`src1_s=1` 时解引用 `SRC1` 须在 `[0xF000, 0xF0FF]` | `VEC(4)` |
| 17 | `VEC_SUB` | `4'h8` | `6'h01` | `[5]=sat_en, [4]=src1_s, [3:0]=dtype` | `l1_or_sreg` (`@AGU`) | `l1_or_sreg` (`@AGU`) | `l1_or_sreg` (`@AGU`) | 同 `VEC_ADD`；禁写 `S0..S3` 及访问 `>0xF0FF` | `VEC(4)` |
| 18 | `VEC_MUL` | `4'h8` | `6'h02` | `[5]=sat_en, [4]=src1_s, [3:0]=dtype` | `l1_or_sreg` (`@AGU`) | `l1_or_sreg` (`@AGU`) | `l1_or_sreg` (`@AGU`) | 同 `VEC_ADD`；禁写 `S0..S3` 及访问 `>0xF0FF` | `VEC(4)` |
| 19 | `VEC_MAX` | `4'h8` | `6'h04` | `[4]=src1_s, [3:0]=dtype` | `l1_or_sreg` (`@AGU`) | `l1_or_sreg` (`@AGU`) | `l1_or_sreg` (`@AGU`) | `[53]==0`；其余同 `VEC_ADD` | `VEC(4)` |

#### 2.1.1 `Phase 2A-2` 增量激活指令（+5 条，累计 24 条）与能力位契约

在保持 `ISA v1.0` 冻结 39 条指令编码不变的前提下，`Phase 2A-2`（视觉 CNN 全通路）增量激活 5 条指令并扩展 `PPU_STORE` 与 `TMA_LOAD_2D` 路径，同时将只读能力字 `CSU_CAP_MASK_LO` 从 `32'h0000_0001` 升级为 **`32'h0000_0021`**（置位 `bit[0] CAP_INT8` 与 **`bit[5] CAP_IM2COL`**；`bit[1] CAP_FP16` 维持 `0`，留待 `Iter-2B` 全链路 `FP16` 矩阵与浮点超越函数就绪后置位）。

**表 2-2b：`Phase 2A-2` 增量激活指令（+5 条）与 `PPU_STORE` / `TMA_LOAD_2D` 扩展位域硬校验表**

| # | 助记符 | `CLASS / OPCODE` | `FLAGS[53:48]` | `DST / SRC0 / SRC1` | `rsvd(0)` 与合法性硬校验条件（违者零脏写报 `IRQ_ILLEGAL_INSN` 或 `IRQ_L1_OOB`） | 归属管道 |
| :---: | :--- | :---: | :--- | :--- | :--- | :---: |
| 20 | `TMA_LOAD_IM2COL` | `4'h4 / 6'h01` | `[5]=0, [4]=out_layout, [3]=pad_en, [2:0]=base_id` | `l1_dst` / `oh_off` / `ic_tile_off`（均支持 `@AGU`） | `FLAGS[5]==0`；`CSR_IM2COL_FMAP`: `[47]==0, layout==0, dtype∈{INT8,UINT8}, in_h/w/c>0`；`CSR_IM2COL_KERNEL`: `[47:41]==0, deconv_zero_ins==0`；`CSR_IM2COL_TILE`: `out_w>0, ow_start<out_w`；`ic_tile_off+ic_tile_bytes<=in_c*B_elem`；显式 `l1_stride_lines>=S_min/S_fmin`；末行 `<= L1_MAX_LINES` | `TMA_LD(0)` |
| 21 | `TMA_RESIZE` | `4'h4 / 6'h02` | `[5]=align_corners, [4]=mode, [3:0]=dtype` | `l1_dst (@AGU)` / `l1_src (@AGU)` / `scale_sreg` | `SRC1∈[0xF000,0xF0FF]`（`{scale_h(FP16),scale_w(FP16)}` 正有限且 `step_q16<2^32`）；`in_h/w, out_h/w, c_lines>0`；`CSR_RESIZE_CTRL[11:2]==0, layout==0`；禁 `align_corners==1 && coord_mode==1`；`mode==1` 仅支持 `INT8/UINT8`；`l1_src/dst` 不越界且严禁重叠 | `TMA_LD(0)` |
| 22 | `VEC_FMA` | `4'h8 / 6'h03` | `[5]=sat_en, [4]=src1_s, [3:0]=dtype` | `l1_or_sreg (@AGU)` ×3 | `dtype∈{INT8(0), UINT8(1), INT16(2), INT32(3)}`；`INT8/UINT8` 宽化 `INT32`、`INT16/INT32` 宽化 `INT64` 零溢出融合；`src1_s=1` 时 `SRC1∈[0xF000,0xF0FF]`；禁写 `S0..S3` 及 `>0xF0FF` | `VEC(4)` |
| 23 | `VEC_CAST` | `4'h8 / 6'h09` | `[5:4]=round_mode, [3:0]=dst_dtype` | `l1_or_sreg` / `l1_or_sreg` / `{11'b0, sat_en, src_dtype}` | `SRC1[15:5]==0`；`round_mode∈{RNE(00), RTZ(01)}`；`src/dst_dtype∈{INT8,UINT8,INT16,INT32,FP16}`（`5×5` 互转）；`row_bcast_en==0`；显式 `row_stride_lines>=max(S_src,S_dst)`；标量 `FP16` 占 `S[idx][15:0]` 高 16 位补零 | `VEC(4)` |
| 24 | `VEC_SFU` | `4'h9 / 6'h08` | `[5:4]=0, [3:0]=dtype` | `l1_or_sreg` / `l1_or_sreg` / `{12'b0, sfu_func_id}` | `FLAGS[5:4]==0, SRC1[15:4]==0`；`Phase 2A-2` 仅放行 `dtype∈{INT8(0),UINT8(1)}` 且 `sfu_func_id∈[8..15]`（Custom LUT Bank `0..7`）；`row_bcast_en==0`；其余浮点类型或 `sfu_func_id<8` 报 `IRQ_ILLEGAL_INSN` | `VEC(4)` |
| 扩展 | `PPU_STORE` | `4'h7 / 6'h00` | `[5]=acc_fp32(0), [4]=bias_en, [3:0]=out_dtype` | `l1_dst` / `acc_src` / `l1_bias` | 增开 `UINT8(0x1)`（`scale_is_fp16==0`，`res_dtype∈{INT8,UINT8}`）与 `FP16(0x8)`（强绑定 `scale_is_fp16==1 && shift_amt==0`，开残差时 `res_dtype==FP16(0x8)`，32 B 整行写回 `WSTRB=32'hFFFF_FFFF`） | `PPU(3)` |
| 扩展 | `TMA_LOAD_2D` | `4'h4 / 6'h00` | 同表 2-2（`bcast==0`） | `DST∈[0xE000,0xE07F]` 路由 `LUT_SRAM` | 当目的地址落于 `0xE000..0xE07F` 时旁路 `l1_xbar` 经专用 `256b` 口直写 `4 KB LUT_SRAM`；末行越过 `0xE07F` 触发 `IRQ_L1_OOB` | `TMA_LD(0)` |

### 2.2 Shadow CSR 映射与复位初值

核内 64 槽 48-bit 配置空间按高 3 位划分为 `G0..G6` 七个功能组，其中 `G0 (0x00..0x07)` 物理驻留于 `Global CSU` 并由宿主驱动经 MMIO 独占配置，核内指令流尝试执行 `CFG_SETI` 改写 `G0` 将当拍触发 `IRQ_ILLEGAL_INSN`。`G1..G6` 作为前端 Shadow CSR 在每条管道指令发射当拍被按值复印进命令队列快照，且在每次硬复位、软复位排空完成或宿主敲响 `CSU_CORE_DOORBELL` 时自动恢复至下表锁定的复位初值。

> **Doorbell / 软复位初值一致性契约（`#23 P0-5` 全栈锁定）**：每当芯片硬复位、完成 `CSU_SOFT_RESET` 排空复位、或 Host 敲响 `CSU_CORE_DOORBELL` 启动新任务时，`G1..G6` 全部核内 Shadow CSR **自动恢复至下表所列精确复位初值**（其中 `CSR_POSTOP_0..3` 复位为默认 INT8 全范围 `[-128, +127]` 即 `48'h0000_007F_FF80`），而 `G0 (CSR_EXT_BASE_0..7)` 保持 Host MMIO 写入值不变（仅 `GLOBAL_RST` 清零）。

**表 2-3：Shadow CSR 精确位域映射、复位初值与译码校验真源表**

| `CSR_ID` | SSOT 宏名 | 写权限 | 48-bit 精确位域定义（`[47:0]`） | 硬复位 / Doorbell 初值 | `CFG_SETI` 译码拍非法位硬校验（违者立即 `IRQ_ILLEGAL_INSN`） |
| :---: | :--- | :---: | :--- | :---: | :--- |
| `6'h00..07` | `CSR_EXT_BASE_0..7` | Host MMIO RW / Core RO | `[47:0] base_addr`（8 槽 48-bit DDR 物理基址） | 保持 MMIO 值（硬复位 `48'h0`） | Core 指令流执行 `CFG_SETI` 写 `0x00..0x07` 立即触发 `IRQ_ILLEGAL_INSN` |
| `6'h08..0B` | `CSR_QUANT_0..3` | Compiler RW | `[42] scale_is_fp16`, `[41:40] gran(0:Tensor,1:Ch)`, `[39:32] shift_amt`, `[31:16] scale_u16/fp16/l1_addr`, `[15:0] zp_i16/fp16/l1_addr` | `48'h0000_0000_0000` | `[47:43] != 0` 或 `gran >= 2` 或 **`shift_amt > 8'd47`**；`Phase 2A-2` 放行 `scale_is_fp16 == 1`（须配 `shift_amt == 0` 且在 `PPU_STORE` 发射拍强校验 `out_dtype == FP16(0x8)`） |
| `6'h0C..0F` | `CSR_POSTOP_0..3` | Compiler RW | `[37] res_add_en`, `[36:35] round_mode(0:RNE,1:RTZ)`, `[34:32] act_type(0:NONE,1:RELU,2:CLAMP,3:RELU6)`, `[31:16] clamp_max_i16/fp16`, `[15:0] clamp_min_i16/fp16` | **`48'h0000_007F_FF80`** | `[47:38] != 0` 或 `round_mode >= 2` 或 `act_type >= 4` |
| `6'h10` | `CSR_EXT_AXI_ATTR` | Compiler RW | `[23:0]` 8×3b `mem_attr`（Gen-1 固定 `0:DDR`） | `48'h0000_0000_0000` | `[47:24] != 0` |
| `6'h11` | `CSR_WGT_DEQUANT` | Compiler RW | `[40] sym`, `[39:36] scale_dtype`, `[35:32] grp_log2`, `[31:16] l1_scale`, `[15:0] l1_zp` | `48'h0000_0000_0000` | `[47:41] != 0`（Iter-1/2A 架构预存槽，Iter-2B W4A8 消费） |
| `6'h18` | `CSR_TMA_LD_STRIDE` | Compiler RW | `[47:16] ext_stride_B / fmap_ext_off32`, `[15:0] l1_stride_lines` | `48'h0000_0000_0000` | 全 48-bit 合法（`TMA_LOAD_IM2COL` 复用高 32 位为 `fmap_ext_off32`） |
| `6'h19` | `CSR_TMA_LD_SHAPE` | Compiler RW | `[47:32] rows`, `[31:16] row_bytes`, `[15:0] pad_val` | `48'h0000_0000_0000` | 全 48-bit 合法 |
| `6'h1A` | `CSR_TMA_LD_ATTR` | Compiler RW | `[4] sparse_24_en`, `[3:0] ld_dtype` | `48'h0000_0000_0000` | `[47:5] != 0` 或 `sparse_24_en != 0` |
| `6'h1B` | `CSR_TMA_LD_AUX0` (`CSR_IM2COL_FMAP` / `CSR_RESIZE_SHAPE`) | Compiler RW | `IM2COL`: `[47] rsvd(0), [46] layout, [45:42] dtype, [41:28] in_h, [27:14] in_w, [13:0] in_c`；`RESIZE`: `[47:36] in_h, [35:24] in_w, [23:12] out_h, [11:0] out_w` | `48'h0000_0000_0000` | 因双指令共用 `0x1B` 且 `RESIZE` 占满 48 位，`CFG_SETI` 拍全 48-bit 放行；在具体指令发射/入口拍按各自位域硬校验保留位与非零维度 |
| `6'h1C` | `CSR_TMA_LD_AUX1` (`CSR_IM2COL_KERNEL` / `CSR_RESIZE_CTRL`) | Compiler RW | `IM2COL`: `[47:41] rsvd(0), [40] deconv_zero_ins, [39:36] dil_h_m1, [35:32] dil_w_m1, [31:28] kh_m1, [27:24] kw_m1, [23:20] sh_m1, [19:16] sw_m1, [15:0] pad_{t,b,l,r}`；`RESIZE`: `[47:36] y_off, [35:24] x_off, [23:12] c_lines, [11:2] rsvd(0), [1] coord_mode, [0] layout` | `48'h0000_0000_0000` | 因双指令共用 `0x1C` 保留位不重叠，`CFG_SETI` 拍全 48-bit 放行；在具体指令发射/入口拍严格拦截对应非零保留位与禁用模式 |
| `6'h1D` | `CSR_TMA_LD_AUX2` (`CSR_IM2COL_TILE`) | Compiler RW | `[47:37] out_w`, `[36:26] oh_start`, `[25:15] ow_start`, `[14:8] out_pix_cnt_m1`, `[7:0] ic_tile_bytes_m1` | `48'h0000_0000_0000` | `CFG_SETI` 拍全 48-bit 放行；在 `TMA_LOAD_IM2COL` 入口拍校验 `out_w > 0 && ow_start < out_w` |
| `6'h20` | `CSR_TMA_ST_STRIDE` | Compiler RW | `[47:16] ext_stride_B`, `[15:0] l1_stride_lines` | `48'h0000_0000_0000` | 全 48-bit 合法 |
| `6'h21` | `CSR_TMA_ST_SHAPE` | Compiler RW | `[47:32] rows`, `[31:16] row_bytes`, `[15:0] pad_val` | `48'h0000_0000_0000` | 全 48-bit 合法 |
| `6'h22` | `CSR_TMA_ST_ATTR` | Compiler RW | `[3:0] st_dtype` | `48'h0000_0000_0000` | `[47:4] != 0` |
| `6'h28` | `CSR_MXU_SHAPE` | Compiler RW | `[47] sparse`, `[46] gemv_fold`, `[45:42] wgt_dtype`, `[41:28] M_tiles`, `[27:14] N_tiles`, `[13:0] K_tiles` | `48'h0000_0000_0000` | Iter-1 `sparse != 0` 或 `gemv_fold != 0`（注：微块数按逻辑维度 `(M_tiles, K_tiles, N_tiles)` 解读） |
| `6'h29` | `CSR_PPU_ATTR` | Compiler RW | `[47:32] res_l1_addr`, `[31:16] dst_stride`, `[15:12] res_dtype`, `[3:2] postop_id`, `[1:0] quant_id` | `48'h0000_0000_0000` | `[11:4] != 0` |
| `6'h30` | `CSR_VEC_SHAPE` | Compiler RW | `[47] row_bcast_en`, `[46:32] rows`, `[31:16] vec_len`, `[15:0] row_stride_lines` | `48'h0000_0000_0000` | 全 48-bit 合法 |

### 2.3 片上张量排布与 L1 译码契约

1. **L1 16-Bank / 4-BG 竖条单口 6T 子体物理几何与两级地址译码**（`256 KB` 下 `L1_MAX_LINES = 8192`, `L1_ADDR_W = 13`；`512 KB` 下 `L1_ADDR_W = 14`）：
   - **物理竖条单口子体几何**：每个 Bank Group（`64 KB = 2,048 Lines`）物理上由 **4 条横窄竖长的单口 6T SRAM 子体 `SB0..SB3`** 并排构成，每条子体横宽固定为 **`32 B = 256-bit = 1 Line`**（左右半行各 `16 B`）、竖深 **`512` 行（`16 KB`）**，每拍每条单口子体仅能访问 `1` 行；
   - `bank_group[1:0] = line_addr[L1_ADDR_W-1 : L1_ADDR_W-2]`（256 KB 下为 `line_addr[12:11]`：`BG0 = 0x0000..0x07FF`，`BG1 = 0x0800..0x0FFF`，`BG2 = 0x1000..0x17FF`，`BG3 = 0x1800..0x1FFF`）；
   - `bank_in_bg[1:0] = line_addr[1:0]`（组内任意首址 `addr[1:0] == 2'b00` 的连续 4 行水平铺满 `SB0..SB3` 同一行号，支撑单拍 `4 × 32 B = 128 B/cyc` 满带宽并读，彻底消除原始 Row-Major 权重直存时的 50% 半行粒度浪费与单子体多行竖向串行碰撞）；
   - `bank_id[3:0] = {bank_group[1:0], bank_in_bg[1:0]}`（物理子体编号 `0..15`）；
   - `row_in_bank[L1_ADDR_W-5 : 0] = line_addr[L1_ADDR_W-3 : 2]`（256 KB 下为 `line_addr[10:2]`，每条子体 `512` 行 × `32 B` = `16 KB`）；
   - **`@AGU` 异或双缓冲电路契约（`SW-ECO-02`）**：前端 `@AGU` 按位异或 `eff_addr = (base_acc + d) ^ (pp_phase ? pp_xor : 0)` 不限制 `pp_xor` 为单比特，只要软件切片首末行 `a = base_line, b = base_line + L - 1` 满足充要不变式 **`(a ^ b) < (pp_xor & -pp_xor)`** 且双槽不越 `L1_MAX_LINES`，硬件即原生支持同 BG 单比特乒乓及 `BG1(0x0800) ↔ BG2(0x1000)`（`pp_xor = 0x1800`）等全部 6 组跨 BG 多比特异岛乒乓。
2. **五大片上张量在 `(M, K, N)` 坐标系下的标准字节落位规则**：
   - **激活矩阵 `A[M_t, K_t]`（`l1_a`, INT8，常驻 `BG0`）**：标准 2D 行主序，`M_t = M_tiles × 16` 行、每行有效宽 `K_t = K_tiles × 8` 字节，行步长 `a_row_stride_lines = (K_tiles * 8 + 31) >> 5` Lines（例如 `(M_t, K_t) = (16, 64)` 时每行占 `2` Lines，共 `32` Lines）；当 `TMA_LOAD_2D` 开启 `zero_pad_en = 1` 处理非对齐尾列时，`CSR_TMA_LD_SHAPE.pad_val[7:0]` 必须填入输入激活真实零点 **`act_zp`**（与 `PPU` 输出侧 `relu_zp` 解耦，`SW-ECO-03`）。
   - **分形权重矩阵 `B[K_t, N_t]`（`l1_b`, INT8，常驻 `BG1`）**：6D 分形块主序排布，按微块坐标 `(k_sub, n_sub)`（其中 $k_{\text{sub}} \in [0, K_{\text{tiles}}-1]$，$n_{\text{sub}} \in [0, N_{\text{tiles}}-1]$）线性铺放；每个 `K0×N0 = 8×16` 微块将相邻两个 `16 B` K 子行横向拼满一条 `32 B` Line、固定占 **连续 4 个 32B Line（128 B）**，微块内元素 `(k0, n0)`（$k_0 \in [0,7], n_0 \in [0,15]$）精确落在行号 `l1_b + (k_sub * N_tiles + n_sub) * 4 + (k0 >> 1)` 的第 `(k0 & 1) * 16 + n0` 字节（运行期 `MXU` 按外层输出列块 `n_sub`、内层归约 `k_sub` 以 `+4 × N_tiles` Lines 跨步零冲突取数）。
   - **累加器矩阵 `ACC[M_t, N_t]`（`0xC000 / 0xC800`, INT32）**：微块主序，第 `(m_sub, n_sub)` 个 `16×16` INT32 微块占 `32` 个 32B 逻辑行（即 `16` 个 `512-bit` 物理宽行），起始逻辑行号 `acc_base + (m_sub * N_tiles + n_sub) * 32`；微块内按 `m0 = 0..15` 行主序存放 `16 × INT32 = 64 B`。
   - **偏置与每通道参数表 `Bias / Scale / ZP`（常驻 `BG3`）**：`Bias` 为连续 `INT32[N_tiles * 16]`（占 `2 × N_tiles` Lines，每行 8 个 INT32）；开启 Per-Channel（`gran == 1`）时，`Scale`（`UINT16[N_tiles * 16]`）与 `ZP`（`INT16[N_tiles * 16]`）各占连续 `N_tiles` Lines（每行 16 个 16-bit 元素），且硬件**严禁将合法地址 `l1_zp_addr == 16'h0000` 误判为空指针跳过**。
   - **输出与残差矩阵 `Out / Res[M_t, N_t]`（`l1_dst` 常驻 `BG2`，`res_l1_addr` 常驻 `BG3`/`BG0`）**：2D 行主序，有效行步长 `eff_stride = (CSR_PPU_ATTR.dst_stride != 0) ? CSR_PPU_ATTR.dst_stride : ((N_tiles * 16 * out_elem_B + 31) >> 5)` Lines。

---

## 3. 跨模块握手信号 Pinlist 汇总

本节汇总核内 7 大硬件子模块之间及 `npu_top` 对外边界的全部冻结信号契约。所有信号均处于 `clk_core` 同步域（仅 `npu_top` 外部引脚处于 `clk_axi` 域）。

### 3.1 Global CSU 控制与状态总线

`Global CSU` 作为全核唯一的宿主控制面入口，向下向 `Core Frontend` 与 `TMA` 下发启动脉冲、指令流基址及两阶段排空封锁电平 `core_stop_fetch`，向上实时采样各管道忙碌活性、在途 AXI 事务指示与六模块异常汇聚掩码。所有控制信号均在 `clk_core` 同步时钟域内直接寄存器握手，确保软复位与异常停机在零在途竞态前提下确定性收敛。

**表 3-1：`Global CSU` 与前端及各执行管道跨模块控制状态信号表**

| 信号名 | 源模块 → 目的模块 | 位宽 | 握手 / 时序属性 | 精确硬件语义说明（详设见 [`2.1a` 第三章](./2.1a_frontend_csu_lld.md)） |
| :--- | :---: | :---: | :--- | :--- |
| `core_start_valid` / `core_start_ready` | `CSU → Frontend` | `1 / 1` | 单拍启动脉冲 | Doorbell 对齐校验通过后拉高 1 拍，触发 `Frontend` 清零 `EVT / Loop / AGU / Shadow CSR(G1..G6)` 并启动取指 |
| `core_cmd_base_addr` / `core_cmd_len_bytes` | `CSU → Frontend` | `48 / 32` | 启动后稳态保持 | 64B 对齐的 `.npub` 指令流 48-bit 物理首址与 8B 对齐的总字节长度 |
| `core_stop_fetch`（接 `TMA.drain_req_i`） | `CSU → Frontend & TMA` | `1` | 同步排空封锁电平 | 在 `ST_FAULT_DRAIN / ST_RESET_DRAIN / ST_FAULT` 及 `core_soft_rst_req` 期间恒为 `1`，同步封锁新 `AR/AW` 并触发 `TMA` 在途读丢弃排空，从微架构上根除软复位与在途 DMA 排空竞态 |
| `core_soft_rst_req` | `CSU → 全核 6 模块` | `1` | 排空后单拍脉冲 | `ST_RESET_DRAIN` 等到 `!axi_inflight_any` 当拍拉高 1 拍，同步清零全核控制状态机与 FIFO |
| `axi_inflight_any` | `TMA → CSU` | `1` | 实时在途事务指示 | `rd_outst_q != 0`、`wr_outst_q != 0`、`ar_hold_valid_q`、`aw_hold_valid_q` 或 `w_hold_valid_q` 任一为真时输出 `1` |
| `core_halt_valid / notify / comp_code` | `Frontend → CSU` | `1 / 1 / 16` | 停机排空完成电平 | 前端译出 `HALT` 且 5 管道 FIFO 全空、5 执行引擎 `pipe_idle` 全为 `1` 时拉高；`CSU` 再等 `!axi_inflight_any` 后转 `ST_HALT` |
| `agg_fault_valid / agg_fault_mask` | `6 模块按位或 → CSU` | `1 / 7` | 异常上报脉冲/电平 | 汇聚 `Frontend / TMA / MXU / PPU / VEC / L1_Xbar` 全部硬件异常位（`bit[1..6]`，含 `Phase 2A-2` 新增 `tma_illegal_insn_o / tma_l1_oob_o / vec_illegal_insn_o / vec_l1_oob_o / ppu_l1_oob_o`），触发 `CSU` 锁存 `fault_pc_q` 并进入 `ST_FAULT_DRAIN` |
| `core_cur_pc` / `core_issue_active` | `Frontend → CSU` | `30 / 1` | 实时状态与活性信号 | 当前指令字索引 `PC` 与前端活跃标志（与 `pipe_exec_busy[4:0]` 相或用于清零看门狗计数器 `wdt_cnt_q`） |
| `ext_base_flat` / `perf_cycle_lo` | `CSU → Frontend` | `384 / 32` | 寄存器直连广播 | 打包的 `8 × 48-bit` `G0 (EXT_BASE_0..7)` 基址镜像与回灌给只读标量寄存器 `S3` 的周期计数低 32 位 |
| `pipe_exec_busy[4:0]` | `TMA/MXU/PPU/VEC → CSU` | `5` | 实时忙碌电平 | 5 管道真实执行忙信号（`{VEC, PPU, MXU, TMA_ST, TMA_LD}`），驱动 `CSU_PERF_PIPE_BUSY0..4` 饱和累加（不含前端 FIFO 队头 `WAIT_EVENT` 等待时间） |

### 3.2 Core Frontend 五管道快照接口

前端内部集成 5 条深度为 8 的按值快照命令 FIFO，统一在每条快照头部嵌入 `19-bit` 事件控制头 `npu_evt_hdr_t = {is_set_evt(1b), is_wait_evt(1b), evt_consume(1b), evt_mask(16b)}`。**当 FIFO 队头为 `SET_EVENT` 或 `WAIT_EVENT` 控制项时，前端在 FIFO 队头本地结合 `pipe_idle_i[4:0]` 与 `16×4b` 计分板闭环消费，对外自动门控 `cmd_*_valid_o = 0`**，使后端 5 大执行引擎仅需处理纯粹的数据搬运与计算快照。

**表 3-2：`Core Frontend` 五管道按值快照命令流与取指/标量接口表**

| 接口通道 / 结构体名 | 方向（以 Frontend 为主视角） | 总位宽 | 精确打包字段构成（源自 `rtl/common/npu_p1_pkg.sv`） |
| :--- | :---: | :---: | :--- |
| **`ifetch_req_*` / `ifetch_rsp_*`** | `FE ↔ TMA (IFETCH)` | 请求 `48b+16b` / 响应 `64b+1b` | 请求：`valid/ready, addr[47:0], bytes[15:0]`（最大 `4096 B`）；响应：`valid/ready, data[63:0], err`（`RRESP != OKAY` 时置 `1`） |
| **Pipe 0: `npu_tma_ld_cmd_t`** | `FE → TMA_LD` (`valid/ready`) | **`401 bit`** *(自 `184b` 扩展)* | 既有 `184b`: `hdr(19b), ext_addr(48b), l1_dst(16b), ext_stride_b(32b), l1_stride_lines(16b), rows(16b), row_bytes(16b), pad_val(16b), zero_pad(1b), ld_dtype(4b)` + `Phase 2A-2` 扩展 `217b`: `opcode(6b), im2col_out_layout(1b), resize_mode(1b), resize_align_corners(1b), src0_val(16b), src1_val(16b), resize_scale_hw(32b), csr_aux0(48b), csr_aux1(48b), csr_aux2(48b)` |
| **Pipe 1: `npu_tma_st_cmd_t`** | `FE → TMA_ST` (`valid/ready`) | **`202 bit`** | `hdr(19b), opcode(6b: STORE_2D 或 COPY_L1), mode_2d(1b), ext_addr(48b), l1_src(16b), l1_dst(16b), ext_stride_b(32b), l1_stride_lines(16b), src_stride_or_cnt(16b), rows(16b), row_bytes(16b)` |
| **Pipe 2: `npu_mxu_cmd_t`** | `FE → MXU` (`valid/ready`) | **`118 bit`** | `hdr(19b), acc_dst(16b), l1_a(16b), l1_b(16b), acc_en(1b), act_dtype(4b), wgt_dtype(4b), m_tiles(14b), n_tiles(14b), k_tiles(14b)` |
| **Pipe 3: `npu_ppu_cmd_t`** | `FE → PPU` (`valid/ready`) | **`244 bit`** *(位宽零膨胀)* | `hdr(19b), l1_dst(16b), acc_src(16b), l1_bias(16b), bias_en(1b), out_dtype(4b), m_tiles(14b), n_tiles(14b), csr_ppu_attr(48b), csr_quant(48b), csr_postop(48b)`（完整承接 `UINT8/FP16` 与 `scale_is_fp16`） |
| **Pipe 4: `npu_vec_cmd_t`** | `FE → VEC` (`valid/ready`) | **`130 bit`** *(自 `127b` 扩展)* | `hdr(19b), is_vec_ext(1b), opcode(6b), dtype(4b), round_mode(2b), sat_en(1b), src1_scalar(1b), dst(16b), src0(16b), src1(16b), csr_vec_shape(48b)` |
| **`pipe_idle_i[4:0]`** | `5 执行引擎 → FE` | `5 bit` | 各执行引擎完全空闲且后台写响应/刷回排空（含 `TMA_ST` `wr_outst_q==0`、`MXU` 末块 16 拍 `ACC` 刷回完毕）时为 `1`，解锁紧随的 `SET_EVENT` 与 `HALT` |
| **`sreg_vec_*`** | `VEC ↔ FE (scalar_rf)` | `2×(8b+32b)` 读 + `(1b+8b+32b)` 写 | 暴露给 `vector_top` 的双组合旁路标量读口（`rd0/rd1`）与 1-Lane 标量同步写回口（`wr`；标量 `FP16` 占 `[15:0]` 高 16 位补零） |

#### 3.2.1 `Phase 2A-2` `npu_tma_ld_cmd_t`（`401 bit`）与 `npu_vec_cmd_t`（`130 bit`）按值快照语义

为彻底消除 `TMA_LOAD_IM2COL` 与 `TMA_RESIZE` 复用 `CSR_TMA_LD_AUX0..1` 时的跨指令 [WAR](../../docs/glossary.md#term-raw-war-waw) 冒险，以及消除 `VEC_SEL (CLASS 0x8 / 0x08)` 与 `VEC_SFU (CLASS 0x9 / 0x08)` 的操作码重号，前端在 Issue 拍严格按以下语义打包快照：

- **`npu_tma_ld_cmd_t` 的三指令映射（`opcode` 区分 `6'h00 / 6'h01 / 6'h02`）**：
  1. **`TMA_LOAD_IM2COL (6'h01)`**：前端在发射拍单拍计算特征图基址 `ext_addr = EXT_BASE[base_id] + CSR_TMA_LD_STRIDE[47:16] (fmap_ext_off32)`；将 `@AGU` 解引用后的 `l1_dst`、`oh_off`、`ic_tile_off` 分别装入 `l1_dst`、`src0_val`、`src1_val`；将 `FLAGS[4] out_layout` 与 `FLAGS[3] pad_en` 装入 `im2col_out_layout` 与 `zero_pad`；将 `CSR_TMA_LD_SHAPE[15:0]` 装入 `pad_val`、`CSR_TMA_LD_STRIDE[15:0]` 装入 `l1_stride_lines`；并按值复印 `CSR_IM2COL_FMAP / KERNEL / TILE` 至 `csr_aux0 / csr_aux1 / csr_aux2`。
  2. **`TMA_RESIZE (6'h02)`**：前端在发射拍复用既有 Issue 级标量读口（与 `LOOP_BEGIN dyn_sreg=1` 同构）从 `scalar_rf[SRC1]` 按值快照 `{scale_h(FP16)[31:16], scale_w(FP16)[15:0]}` 至 `resize_scale_hw`（前序异步 `VEC_*` 写该标量槽时须由软件经 `WAIT_EVENT(PIPE_ISSUE=7)` 保序）；将 `@AGU` 解引用后的 `l1_dst`、`l1_src` 装入 `l1_dst`、`src0_val`；将 `FLAGS[3:0] dtype`、`FLAGS[4] mode`、`FLAGS[5] align_corners` 装入 `ld_dtype`、`resize_mode`、`resize_align_corners`；并按值复印 `CSR_RESIZE_SHAPE / CTRL` 至 `csr_aux0 / csr_aux1`。
  3. **异常前检分工与 `drain_req_i` 排空语义**：前端拦截保留位非零、`RESIZE SRC1` 非标量槽、禁用 `layout/mode/dtype` 并直接上报 `fe_fault_illegal_insn_o`（不入队）；`tma_top` 在入口拍执行零维度、`ow_start >= out_w`、通道越界、非法 `scale / step_q16 >= 2^32`、以及 `L1 / LUT_SRAM` 末行越界预检，违者**零字节脏写**拉高 `tma_illegal_insn_o` 或 `tma_l1_oob_o` 回传 `Global CSU`。当 `drain_req_i == 1` 时，当拍封锁新 AXI `AR`、`Port M0` 写、`LUT_SRAM` 直写及 `Port M1` `TMA_RESIZE` 读；在途 `IM2COL` 读突发切入 `ld_discard_mode` 抽干至 `RLAST`，`TMA_RESIZE` 丢弃至多 1 拍已在途的 `Port M1` 同步读响应后即归空闲。
- **`npu_vec_cmd_t` 的三指令扩展映射（`130 bit`）**：
  1. **`VEC_FMA (is_vec_ext=0, opcode=6'h03)`**：直接沿用 `dtype / sat_en / src1_scalar / dst / src0 / src1 / csr_vec_shape`；`INT32` 内部宽化至有符号 `INT64` 完成无溢出融合乘加。
  2. **`VEC_CAST (is_vec_ext=0, opcode=6'h09)`**：`dtype` 存 `dst_dtype`、`round_mode` 存 `FLAGS[5:4]`（仅允许 `00: RNE / 01: RTZ`）、`sat_en` 存 `SRC1[4]`、`src1[3:0]` 存 `src_dtype`；前端校验保留位、支持类型集 `{INT8, UINT8, INT16, INT32, FP16}` 及 `row_bcast_en == 0`，`vector_top` 入口预检显式 `row_stride_lines >= max(S_src, S_dst)` 及双端 `L1` 边界，违者零脏写回传 `vec_illegal_insn_o / vec_l1_oob_o`。
  3. **`VEC_SFU (is_vec_ext=1, opcode=6'h08)`**：通过 `is_vec_ext = 1` 与 `VEC_SEL` 结构性隔离；`dtype` 仅允许 `INT8 (0x0) / UINT8 (0x1)`、`src1[3:0]` 存 `sfu_func_id ∈ [8..15]`；前端校验 `row_bcast_en == 0` 与合法 Bank 编号，`vector_top` 入口预检 `L1` 边界并回传 `vec_l1_oob_o`。

### 3.3 TMA_LD/ST 接口契约摘要

- **对内 L1 端口（保持 `l1_xbar` 9 口拓扑零改动）**：占用 `l1_xbar` 3 个独立主端口——`M0`（`TMA_LD / TMA_LOAD_IM2COL / TMA_RESIZE` 256b 写 + 32b `wstrb`）、`M1`（`tma_top` 内部 **`TMA_ST / TMA_COPY_L1` 与 `TMA_RESIZE` 2:1 轮询共享** 的 256b 读端口）、`M2`（`TMA_COPY_L1` 256b 写 + 32b `wstrb`）。
- **对外 AXI4 Master 端口**：全双工 5 通道独立运行——读通道（`AR/R`）由 `IFETCH (ARID=4'b0000)` 与 `TMA_LD / TMA_LOAD_IM2COL (ARID=4'b1000)` 经固定优先级注册保持仲裁共享，按 `RID[3]` 无阻塞静态分发；写通道（`AW/W/B`）由 `TMA_ST (AWID=4'b0000)` 独占，严格等齐 `wr_outst_q == 0` 后方才拉高 `pipe_idle_st_o`。

#### 3.3.1 `tma_top` 内部 `Port M1` 2:1 轮询共享与防饥饿契约

`TMA_RESIZE` 归属 `Pipe 0 (TMA_LD)` 以便与 `Pipe 1 (TMA_ST)` 的片外写回全双工并发；为保持 `l1_xbar` 既有 `9 × 16` 仲裁拓扑与 `ltp = 79` 零变动，`TMA_RESIZE` 复用 `Port M0` 写回 L1，并在 `tma_top` 内部与 `TMA_ST / TMA_COPY_L1` 通过纯同步 2:1 轮询仲裁器共享 `Port M1` 读口：

1. **防饥饿 2:1 轮询与稳定性规则**：维护 1-bit 轮询指针 `m1_rr_prio_q`（`0: 优先 TMA_ST/COPY_L1`，`1: 优先 TMA_RESIZE`）与未握手锁存标志 `m1_lock_valid_q / m1_lock_is_resize_q`。双源同时请求时按 `m1_rr_prio_q` 裁决，单源请求零等待直通；若 `m1_rd_valid && !m1_rd_ready` 被 `l1_xbar` 反压，必须锁存胜出方地址直至 `m1_rd_ready == 1` 完成握手（严守 `valid/payload` 稳定铁律）。握手成功当拍立即翻转 `m1_rr_prio_q <= ~m1_rr_prio_q`，保证双方在满载并发下最大连续等待不超过 `1` 拍，绝对零饥饿。
2. **1 拍同步读响应解复用**：`m1_rd_valid && m1_rd_ready` 握手成功当拍，锁存当拍授权归属至 1-bit 流水寄存器 `m1_rsp_is_resize_q`；下一拍 `l1_xbar` 返回 `m1_rd_rvalid / m1_rd_rdata[255:0]` 时，直接按 `m1_rsp_is_resize_q` 零组合环路精确路由回 `TMA_RESIZE` 或 `TMA_ST / TMA_COPY_L1`。
3. **非重叠与异常回传**：软件必须保证 `TMA_RESIZE` 的 `l1_src` 与 `l1_dst` 行区间严格互不重叠；`tma_top` 向 `Global CSU` 暴露 `tma_illegal_insn_o` 与 `tma_l1_oob_o`，在发出任何 `Port M1` 读或 `Port M0` 写之前完成几何与边界预检。

#### 3.3.2 `tma_top → vector_top` 专用 `256-bit` `LUT_SRAM` 直写口

虽然 `LUT_SRAM`（`0xE000..0xE07F`）编入统一 16-bit 片上地址空间以便软件复用 `TMA_LOAD_2D` 装载，但硬件主动不将其挂接为 `l1_xbar` 第 17 个从设备，而是单独拉出一条 `tma_top → vector_top` 专用 `256-bit` 直写口。原因在于 `LUT_SRAM` 严格遵循 `TMA_LOAD_2D` 单写、`VEC_SFU` 本地单读的固定访问模式（其余主端口永不访问）；旁路直写既免去了为 `l1_xbar` 扩增 17-从端地址译码与宽口读返回多路器的面积及组合级数开销（守住 `l1_xbar ltp = 79`），又使查找表装填零占用 `Port M0` 片上 L1 写带宽。当 `TMA_LOAD_2D` 目的行地址落于 `0xE000..0xE07F`（即 `addr[15:7] == 9'b1110_0000_0`）时，`tma_top` 自动保持 `m0_wr_valid = 0` 并经下表端口零等待直写 `vector_top` 内部的 `4 KB LUT_SRAM`。

**表 3-2b：`tma_top → vector_top` 专用 `256-bit` `LUT_SRAM` 直写端口 Pinlist**

| 信号名 | 方向 | 位宽 | 时序属性与硬件语义 |
| :--- | :---: | :---: | :--- |
| `lut_wr_valid` | `tma_top → vector_top` | `1` | 同步单拍写使能（零背压直写，无需 `ready`；受 `!drain_req_i` 同步门控封锁） |
| `lut_wr_addr` | `tma_top → vector_top` | `7` | `addr[6:0]`，其中 `[6:4]` 为 `lut_bank_id (0..7)`、`[3:0]` 为 `line_in_bank (0..15)`，寻址 `128 × 32 B = 4 KB` |
| `lut_wr_data` | `tma_top → vector_top` | `256` | `32 B` 完整查找表行数据（不足行尾由 `TMA_LOAD_2D` 按 `pad_val` 对齐补全后整行写入） |

> **活跃缓存一致性失效契约**：`vector_top` 持续监听 `lut_wr_valid`；一旦命中 `lut_wr_valid && (lut_wr_addr[6:4] == active_lut_bank_q)`，当拍自动清零 `active_lut_valid_q`，强制后续 `VEC_SFU` 触发 `8` 拍冷载最新表数据，杜绝旧表脏读（软件同步须遵守 `TMA_LOAD_2D → SET_EVENT(TMA_LD) → WAIT_EVENT(VEC, consume=1) → VEC_SFU`）。

### 3.4 MXU 与双体 ACC 接口摘要

- **对内接口**：占用 `l1_xbar` 两个 `1,024-bit` 4-Line 组读端口 `M3 (MXU_A)` 与 `M4 (MXU_B)`（单拍各读 `128 B`），同时向 `ppu_top` 暴露专用的双 Bank `ACC` 512-bit 同步读端口（`ppu_acc_rd_valid/ready, bank, addr[7:0], rvalid, rdata[511:0]`，单拍直供 `16 × INT32`）。
- **全栈统一 $T_{\text{MXU}}$ 无冲突闭式周期方程**（`chip-rtl`、`3.2b CostModel` 与 `1.4 CA Model` 三方 0% 公式误差锁定真源，参数直接溯源 `arch/configs/npu_sku_params.jsonc` 之 `common.K0 = 8` 与 `skus.<sku>.phys_k0 ∈ {8, 4, 2}`，代码共享原语库见 [`sw/common/hw_cost_primitives.py`](../../sw/common/hw_cost_primitives.py)）：
  令折叠步数 $F_K = K_0 / \text{PHYS\_K0} \in \{1, 2, 4\}$，输出微块总数 $N_{\text{out}} = M_{\text{tiles}} \cdot N_{\text{tiles}} \ge 1$，单微块阵列计算拍数 $T_{\text{comp}} = K_{\text{tiles}} \cdot F_K$，3 级 `mac_pe` 流水排空深度 $D_{\text{pipe}} = 3$（`MXU_PIPE_DRAIN_CYC = 3`，对应 `MREG + PREG + aux_reg`），后台单口 `512-bit` `ACC_BANK` 读写下限 $T_{\text{acc\_rw}} = \text{acc\_en} \ ? \ (32 + D_{\text{pipe}}) : 16 = \text{acc\_en} \ ? \ 35 : 16$，首块启动拍数 $T_{\text{start}} = \text{acc\_en} \ ? \ 16 : 4$，末块流水排空、16 拍 `ACC` 最终刷回与完成握手合计 $16 + D_{\text{pipe}} + 2 = 16 + 3 + 2 = 21$ 拍，则单条 `MXU_GEMM` 总周期严格满足：
  $$T_{\text{MXU}} = T_{\text{start}} + T_{\text{comp}} + (N_{\text{out}} - 1) \cdot \max\left(T_{\text{comp}},\; T_{\text{acc\_rw}}\right) + 16 + 3 + 2$$

### 3.5 PPU 接口契约摘要

- **对内接口**：上游直连 `mxu_top` 的 `512-bit` `ACC` 读端口；片上存储侧占用 `l1_xbar` 的 `M5`（256b 读端口：预取 `INT32 Bias`、Per-Channel `UINT16/FP16 Scale` 与 `INT16/FP16 ZP` 及流式预读 `INT8/UINT8/FP16 Residual`）与 `M6`（256b 写端口 + 32b `wstrb`）。
- **`Phase 2A-2` `UINT8 (0x1)` 与 `FP16 (0x8)` 出站接口契约**：`UINT8` 路径复用 3 级定点融合流水（饱和区间 `[0, 255]`，按 `res_dtype` 区分 `INT8` 符号扩展与 `UINT8` 零扩展），经 `M6` 输出 `16 B` 半行掩码（`32'h0000_FFFF / 32'hFFFF_0000`）；`scale_is_fp16 == 1 → FP16 (0x8)` 路径经 `M6` 按 **`32 B` 整行写回（`WSTRB = 32'hFFFF_FFFF`，有效行步长 `eff_stride = (dst_stride != 0) ? dst_stride : N_tiles`，稳态 `16 FP16 elems/cyc`, [`II`](../../docs/glossary.md#term-ii) = 1）**。入口越界由 `ppu_l1_oob_o` 零脏写回传 `Global CSU`。

### 3.6 Vector ALU 接口契约摘要

- **对内接口**：占用 `l1_xbar` 的 `M7`（256b 读端口）与 `M8`（256b 写端口 + 32b `wstrb` 尾块字节保护），接收 `tma_top` 专用 `256-bit` `LUT_SRAM` 直写口（`§3.3.2`），并直连 `core_frontend` 内 `scalar_rf_256x32` 的双读单写标量接口；支持 `row_stride_lines == 0` 自动推导紧凑行步长与 `row_bcast_en == 1` 打包一维列向量按行广播（`VEC_CAST` 与 `VEC_SFU` 强制要求 `row_bcast_en == 0`）。
- **`Phase 2A-2` `VEC_FMA / VEC_CAST / VEC_SFU` 端口与异常契约**：`VEC_FMA` 消费 3 源（`SRC0 / SRC1 / 原地 DST`）并在 `INT32 / INT64` 无溢出位宽融合后写回 `M8` 或标量槽；`VEC_CAST` 支持 `{INT8, UINT8, INT16, INT32, FP16}` `5×5` 互转，标量 `FP16` 写回 `sreg_vec_wr` 时固定占 `[15:0]` 且高 16 位补零；`VEC_SFU`（`dtype∈{INT8,UINT8}, sfu_func_id∈[8..15]`）通过 `4 KB` 后端 `LUT_SRAM` + `8-Lane 256 B` 活跃缓存以稳态 `8 elems/cyc` 输出（切体 `8` 拍冷载、同体 `0` 拍命中）。入口步长非法或越界经 `vec_illegal_insn_o / vec_l1_oob_o` 零脏写回传 `Global CSU`。

### 3.7 L1 Crossbar 9×16 接口汇总

`L1 Crossbar` 在核内 `9` 个读写主端口（`M0..M8`）与 `16` 条单口竖条 SRAM 子体之间提供全连通无死区交换，在协议上显式区分 `32 B` 单行字节掩码读写端口与 `M3/M4` 专用的 `1~4 Line (1,024-bit)` 原子全赢组读端口。每条单口 SRAM 子体独立维护 Round-Robin 轮询优先级并在入口同步拦截 `addr >= L1_MAX_LINES` 越界请求；`Phase 2A-2` 通过 `tma_top` 内部 `Port M1` 2:1 共享与 `LUT_SRAM` 旁路直写保持本 `9×16` 拓扑零改动，各主端口汇总如下表。

**表 3-3：`L1 Crossbar` 9 主端口 × 16 单口 SRAM 接口与带宽汇总表**

| 主端口 ID | 挂载发起方 | 读写方向与粒度 | 请求握手信号（`valid / ready` + 载荷） | 读响应信号（1 拍同步返回） | 峰值带宽 |
| :---: | :--- | :---: | :--- | :--- | :---: |
| **`M0`** | `tma_top` (`TMA_LD / IM2COL / RESIZE`) | 1-Line 字节掩码写 | `m0_wr_valid/ready, addr[15:0], data[255:0], strb[31:0]` | 写当拍完成，无读响应 | `32 B/cyc` |
| **`M1`** | `tma_top` (`TMA_ST/CP` ‖ `TMA_RESIZE` 2:1 轮询) | 1-Line 整行读 | `m1_rd_valid/ready, addr[15:0]` | `m1_rd_rvalid, rdata[255:0]` | `32 B/cyc` |
| **`M2`** | `tma_top` (`TMA_COPY_L1`) | 1-Line 字节掩码写 | `m2_wr_valid/ready, addr[15:0], data[255:0], strb[31:0]` | 写当拍完成，无读响应 | `32 B/cyc` |
| **`M3`** | `mxu_top` (`IBUF_A`) | **1~4 Line 原子组读** | `m3_rd_valid/ready, addr[15:0], cnt[2:0]` | `m3_rd_rvalid, rdata[1023:0]` | **`128 B/cyc`** |
| **`M4`** | `mxu_top` (`IBUF_B`) | **1~4 Line 原子组读** | `m4_rd_valid/ready, addr[15:0], cnt[2:0]` | `m4_rd_rvalid, rdata[1023:0]` | **`128 B/cyc`** |
| **`M5`** | `ppu_top` (参数/残差) | 1-Line 整行读 | `m5_rd_valid/ready, addr[15:0]` | `m5_rd_rvalid, rdata[255:0]` | `32 B/cyc` |
| **`M6`** | `ppu_top` (融合输出) | 1-Line 字节掩码写 | `m6_wr_valid/ready, addr[15:0], data[255:0], strb[31:0]` | 写当拍完成，无读响应 | `32 B/cyc` |
| **`M7`** | `vector_top` (源向量) | 1-Line 整行读 | `m7_rd_valid/ready, addr[15:0]` | `m7_rd_rvalid, rdata[255:0]` | `32 B/cyc` |
| **`M8`** | `vector_top` (目的向量) | 1-Line 字节掩码写 | `m8_wr_valid/ready, addr[15:0], data[255:0], strb[31:0]` | 写当拍完成，无读响应 | `32 B/cyc` |

### 3.8 npu_top 对外 SoC 端口总表

`npu_top` 对外仅暴露标准化的双时钟输入、异步低有效复位、高电平中断输出、`AXI4-Lite` 32-bit 控制面从端口以及 48-bit 物理寻址的 `AXI4` 全双工数据面主端口，不向 SoC 顶层泄漏任何核内私有握手线。当顶层参数 `ASYNC_AXI_CDC = 1` 时，外部总线信号全部驻留于 `clk_axi` 时钟域并在壳内经 10 通道格雷码异步 FIFO 与 `clk_core` 核内域彻底解耦。

**表 3-4：`npu_top` 对外 SoC 顶层端口信号与时钟域总表**

| 端口分组 | 端口名称模式 | 方向 | 位宽 | 所属时钟域 | 接口协议与挂载说明 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **时钟、复位与中断** | `clk_core`, `clk_axi`, `rst_n`, `irq_out` | `IN, IN, IN, OUT` | 各 `1` | 异步入 / `clk_axi` 出 | `rst_n` 低有效异步输入（内部双路 2-FF 同步释放）；`irq_out` 高电平有效中断（`ASYNC_AXI_CDC=1` 时自动同步至 `clk_axi`） |
| **控制面从口** | `s_axil_{aw*, w*, b*, ar*, r*}` | AXI4-Lite Slave | `16b` 地址 / `32b` 数据 | `clk_axi` | 64 KB MMIO 控制窗口（直通或经 5 个格雷码异步 FIFO 接入 `Global CSU`） |
| **数据面主口（写）** | `m_axi_{aw*, w*, b*}` | AXI4 Master Write | `48b` 地址 / `256b` 或 `128b` 数据 / `4b` ID | `clk_axi` | 全双工写通道（`TMA_STORE_2D` 独占，`INCR` 突发，`AxLEN <= 15`，硬件强制不跨 4KB） |
| **数据面主口（读）** | `m_axi_{ar*, r*}` | AXI4 Master Read | `48b` 地址 / `256b` 或 `128b` 数据 / `4b` ID | `clk_axi` | 全双工读通道（`IFETCH ID=0` 与 `TMA_LD / IM2COL ID=8` 共享，最多 `16/8` 笔在途读突发） |

### 3.9 `Phase 2A-2` 硬件防炸深度（`ltp <= 120`）与关键路径流水硬约束

`Phase 2A-1` 已将全片组合逻辑拓扑深度（[`ltp -noff`](../../docs/glossary.md#term-ltp)）收敛至 `npu_top = 120`（`tma_top = 82`、`ppu_top = 90`、`vector_top = 113`）。为防止 `Phase 2A-2` 新增的倒数步长计算、64-bit 融合乘加、多精度浮点互转与出站反量化重新顶穿 `120` 级门禁，Wave 3 各 L3 详设与 Wave 4 RTL 编码必须无条件遵守以下四条硬件物理护栏：

**表 3-5：`Phase 2A-2` 核内各执行引擎关键路径防炸深度与物理实现硬约束表**

| 归属模块 | 新增关键计算通路 | 严禁写法（导致 `ltp` 失控的反例） | 冻结物理实现约束与 `ltp` 守门红线 |
| :--- | :--- | :--- | :--- |
| **`tma_top` (`2.1b`)** | `TMA_RESIZE` 入口 `step_q16 = ceil(2^16 / scale)` 与非重叠搬运 | 严禁综合组合除法器（`/` 或 `%`，Yosys 展平超 `200+` 级） | 强制使用**多拍迭代恢复除法器（`16–32` 拍；尾数 `m == 0` 的二次幂比例走单拍移位直出）**，守住 `tma_top ltp <= 120`；同时契约锁定 `l1_src` 与 `l1_dst` 行区间严禁重叠 |
| **`vector_top` (`2.1c`)** | `VEC_FMA`（`INT32 → INT64` 融合）与 `VEC_CAST`（`5×5` 整数 ↔ `FP16`） | 严禁塞入既有 2 级算术拍内导致 32×32 乘法与规格化串接顶穿 `120` 级 | 强制拆分为 **3 级均衡 `valid/ready` 流水**（`S1` 解包/部分积与格式拆解 → `S2` 64b 累加/尾数移位规约 → `S3` `RNE/RTZ` 舍入、饱和与 `exec_strb_c` 写回），守住 `vector_top ltp <= 120` |
| **`ppu_top` (`2.1c`)** | `PPU_STORE` `scale_is_fp16 == 1 → FP16 (0x8)` 出站反量化 | 严禁在浅流水内级联多拍 `FP32` 乘加或引入 64-bit 全宽前导零计数器（LZC） | 强制拆分为 **4–5 级均衡流水** 守住 `ppu_top ltp <= 120`；因 `acc_i32 + bias_i32` 数学严格落于 33-bit 有符号区间 `[-2^32, 2^32-2]`，内部等价采用 **`int33_to_fp32_rne`（免 64b LZC，与 `int64_to_fp32_rne` 逐比特 0-ULP 等价）** |
| **`vector_top` (`2.1c`)** | `VEC_SFU` `INT8/UINT8` 256-entry LUT 与 `4 KB LUT_SRAM` | 严禁全 4 KB 退化为 DFF 或强做 `16-Lane 256:1` 选通（面积暴涨 `60–80 kGE`） | 后端 `4 KB LUT_SRAM`（`8 × 16 × 256b`）封装为 **`8` 块 `$mem_v2` 同步宏**（KV260 走 `distributed ~600 LUTM, 0 BRAM36`）；前端配 **`8-Lane 256 B` 活跃缓存与 `256:1` 选通**（切体 8 拍冷载、同体 0 拍命中、稳态 `8 elems/cyc`） |

---

## 4. 全局边界条件与异常排空语义

在真实端侧部署中，非 16/8 整除的矩阵尾块、总线跨通道随机反压、事件计数器满载以及运行中途的总线错误或宿主软复位属于常态工程输入而非偶发例外。为保证硬件 RTL 与架构黄金模型（`PV Model`）在一切合法与异常边界下保持 100% 确定性双端等价，全核七模块必须共同遵守下表锁定的边界防护与两阶段在途排空语义。

**表 4-1：全局边界条件、非对齐尾块、随机背压与异常排空语义总表**

| 边界 / 异常维度 | 典型极端触发场景 | 硬件确定性行为契约（RTL 与 `PV Model` 100% 双端一致） |
| :--- | :--- | :--- |
| **非 16/8 对齐矩阵尾块** | `(M, K, N) = (13, 48, 25)` 或 `row_bytes = 17` | `TMA_LOAD_2D` 开启 `zero_pad=1` 时行尾不足 32B 自动补 `pad_val[7:0]`（`act_zp`）；`PPU_STORE` 与 `VEC_*` 写 L1 采用精确字节 `wstrb`；`TMA_STORE_2D` 严格按 `rows=13, row_bytes=25` 生成首末拍精确 `m_axi_wstrb` 写回 DDR，零越界污染 |
| **全通路随机背压** | AXI 5 通道随机 `ready=0`、同 Bank 9 主争抢、5 管道 FIFO 满 | 所有接口死守 `valid` 稳定不撤回；单条管道 FIFO 满（`cnt == 8`）仅在前端下一条指令恰好发往该满管道时暂停 `PC`，其余未满管道与已在途引擎继续全速运行 |
| **事件计数溢出** | 某事件槽 `evt_cnt_q[i] == 15` 且同拍净增 `> 15` | 前端在 FIFO 队头拦截该 `SET_EVENT`，拒绝回绕至 `0` 并立即上报 `IRQ_EVENT_OVF` 进入 `FE_FAULT` |
| **循环边界与栈保护** | `LOOP_BEGIN` `cnt == 0`；同层重复入栈；无匹配 `LOOP_END` | `cnt == 0` 单拍跳过循环体（`PC + 1 + end_pc_off`）；重复激活或空栈弹出当拍触发 `IRQ_LOOP_STACK_ERR` |
| **多拍 AXI 总线错误** | 4~16 拍读突发连续返回 `RRESP = SLVERR/DECERR` | `TMA_LD` 锁存 `ld_err_drain_q = 1` 进入 `ld_discard_mode`：不写 L1、不涨 `ld_stage_cnt_q`、恒拉高 `m_axi_rready = 1` 抽干剩余拍直至 `RLAST` 后停机上报 `IRQ_AXI_BUS_ERR`，彻底消除多拍错误缓冲反压死锁 |
| **中途软复位与异常排空** | 多行 DMA 在途时触发异常或 Host 写 `CSU_SOFT_RESET` | `CSU` 置 `core_stop_fetch = 1` 直达 `TMA.drain_req_i` 封锁一切新 `AR/AW`，在途读丢弃至 `RLAST`、已发 `AW` 补齐 `WLAST` 等齐 `BRESP`；在 `!axi_inflight_any` 前对外恒报 `STATE = RUN(2'b01)`，排空完毕后再发 `core_soft_rst_req` 脉冲转 `IDLE/FAULT`（历史验证与缺陷追踪归档见 [`docs/engineering_ledger.md`](../../docs/engineering_ledger.md)） |

---

## 5. 可综合性、存储宏映射与跨端等价工程准出契约

任何提交合入的芯片 RTL 代码均须在全参数组合网表下同时通过静态 Lint、零锁存器综合、`28` 块（`Phase 2A-1` 实测：`297 KB`）→ `36` 块（`Phase 2A-2` 目标态：`301 KB`）→ `38` 块（`Iter-2B` 目标态：`303 KB`）大容量存储宏推断以及跨折叠度 `0-ULP` 双端等价校验。各迭代实测覆盖率、测试通过流水与历史缺陷复盘统一归档于 [`docs/engineering_ledger.md`](../../docs/engineering_ledger.md) 及 [`docs/test_design_master.md`](../../docs/test_design_master.md)，长期冻结的四维工程准出标准汇总如下表。

**表 5-1：芯片 RTL 可综合性、存储宏映射与跨端等价工程准出契约表**

| 工程质量维度 | 架构与工具约束基线 | 强制冻结硬标准 |
| :--- | :--- | :--- |
| **1. 语法、Lint 与零锁存器** | `verilator --lint-only -Wall` + `yosys`（`proc; opt`） | `K0=8/AXI=256`、`K0=2/AXI=128`、`ASYNC_AXI_CDC=1`、`npu_kv260_top` 全参数组合 **0 Warning / 0 Error / 0 Latch（`$dlatch == 0`）** |
| **2. SRAM / BRAM 宏推断约束** | `yosys` `memory_bram / $mem_v2` 综合审计 | 全芯片 **`28` 块（`Phase 2A-1` 实测：`297 KB`）→ `36` 块（`Phase 2A-2` 含 `8` 块 `4 KB LUT_SRAM`：`301 KB`）→ `38` 块（`Iter-2B` 含 `2` 块 `IBUF_B`：`303 KB`）大容量存储宏 0 条 `Replacing memory` 告警**，严禁退化为触发器阵列 |
| **3. 全量 ISA 与硬件异常双端等价** | 冻结 SSOT（`npu_isa_v1.jsonc` / `npu_sku_params.jsonc`） | 当轮全量活性 ISA 指令与 6 类硬件异常及软复位恢复均须满足 `PV Model == RTL(K0=8) == RTL(K0=2/4)` 0-ULP 逐字节一致 |
| **4. 闭式周期方程与 CA 模型对齐** | `§3.4` $T_{\text{MXU}}$ 与 `2.1b` `TMA` 闭式公式 | 全核周期行为须与 `1.4 CA Model` 精确标定对齐，保持周期误差在架构准出红线内（`< 15%`） |
