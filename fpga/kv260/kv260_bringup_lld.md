# Edge-AI NPU Iter-1 KV260 FPGA Bring-up 编码级详细设计（LLD）

Status: **Iter-1 Stage 1 LLD Freeze Candidate（`2.3 FPGA 物理实现与上板` · 遵循 Coding-Before-LLD 铁律）**
Target SKU SSOT: `KV260_ITER1_K2`（`arch/configs/npu_sku_params.jsonc` · `sha256: 8fd5f61f0c09539e`）
Companion MAS: [`rtl/docs/p1_mas_pinlist.md`](../../rtl/docs/p1_mas_pinlist.md) · Master Doc: [`docs/fpga_bringup.md`](../../docs/fpga_bringup.md)

---

## 0. 目标范围与目录交付蓝图

本详设锁定 **Iter-1（`WP-13` / `WP-17b`）AMD Kria KV260（XCK26）首次上板冒烟**的全部硬件物理实现、Vivado Block Design 拓扑、AXI 位宽与 CDC 适配、时序/存储约束（`.xdc`）、Linux 设备树叠加层（`.dtsi`/`.dtbo`）及实板冒烟验证闭环，确保同一份 RTL 源码与同一份 `.npub` 二进制在 `PHYS_K0=8`（4T 仿真）、`PHYS_K0=2`（KV260 仿真）与 KV260 实板三端 **100% Bit-Exact 一致**。

### Stage 2 落盘目录（严格限定于 `fpga/kv260/` 与 `rtl/soc_top/`）
```text
rtl/soc_top/
└── npu_kv260_top.sv            # [Stage 2] KV260 顶层封装（例化 npu_top，PHYS_K0=2, AXI_DATA_W=128）

fpga/kv260/
├── kv260_bringup_lld.md        # [Stage 1 本文件] 编码级详细设计
├── tcl/
│   ├── create_bd.tcl           # [Stage 2] ZynqMP PS + SmartConnect + npu_kv260_top 无头建图脚本
│   ├── synth_impl.tcl          # [Stage 2] Vivado 综合/布局布线/时序与资源门禁审计脚本
│   └── export_pkg.tcl          # [Stage 2] 导出 .xsa/.bit/.bit.bin + 编译 .dtbo + shell.json
├── xdc/
│   └── kv260_iter1.xdc         # [Stage 2] 100 MHz 时钟约束、CDC 预留约束与 BRAM/DSP 指导
├── dts/
│   ├── npu_kv260.dtsi          # [Stage 2] generic-uio (0xA000_0000, 64KB, SPI 89) 设备树叠加层
│   └── shell.json              # [Stage 2] Kria xmutil 应用描述清单
└── scripts/
    └── run_kv260_smoke.sh      # [Stage 2] 实板加载 overlay、校验 UIO/CMA、运行 MLP Bit-Exact 冒烟
```

---

## 1. 方案对比与选型留痕（为什么选 A 而不是 B）

### 1.1 阵列折叠系数选型：`PHYS_K0=2`（方案 A）vs `PHYS_K0=4`（方案 B）vs `PHYS_K0=8`（方案 C）

| 评估维度 | 方案 A：`PHYS_K0=2`（`16×2×16`, 512 MAC）— **采纳（Iter-1）** | 方案 B：`PHYS_K0=4`（`16×4×16`, 1,024 MAC） | 方案 C：`PHYS_K0=8`（`16×8×16`, 2,048 MAC） |
| :--- | :--- | :--- | :--- |
| **XCK26 DSP48E2（总量 1,248）** | 512 颗（**41.0%**，1 MAC/DSP 直映，零打包复杂逻辑） | 1,024 颗（**82.1%**，紧贴拥塞红线，易拖垮布局布线） | 2,048 颗（**164% 爆仓**，需 LUT 替代半数乘法器，必炸） |
| **LUT 估算（总量 117,120）** | ~32K–40K（**27%–34%**，宽松布线） | ~58K–72K（**50%–62%**，需多轮流水重定时） | >110K（**>95% 不可布线**） |
| **片上 L1/ACC 满血度** | **L1 256 KB + ACC 32 KB 100% 满血** | **100% 满血** | 无法布通 |
| **Iter-1 100 MHz 收敛耗时** | 单轮 Vivado `synth+impl` 约 12–18 min，WNS 充裕（>2 ns） | 需细粒度管线优化，与 Iter-1“快速打通 PS-PL 链路”目标冲突 | 不可实现 |
| **`.npub` 二进制兼容性** | **100% 零修改 Bit-Exact 通用**（硬件 K 折叠 4 拍） | 100% 通用（2 拍） | 基准（1 拍） |

- **淘汰理由与结论**：Iter-1 核心目标是尽早暴露 PS–PL AXI4、48-bit 地址、UIO 中断与 ARM64 Cache 一致性系统坑，而非死磕高频；**选方案 A（`PHYS_K0=2 @ 100 MHz`）** 可留出 >55% DSP 与 >65% LUT 余量快速一次过时序，Iter-3A 再切换同一 RTL 参数为 `PHYS_K0=4 @ 150–200 MHz` 完成终验。

### 1.2 时钟域架构：Iter-1 单时钟 `100 MHz` 同步直通（方案 A）vs 双异步时钟（方案 B）

| 评估维度 | 方案 A：单时钟 `pl_clk0 = 100 MHz`（`ASYNC_AXI_CDC=0`）— **采纳（Iter-1）** | 方案 B：双时钟 `clk_core=200 MHz` + `clk_axi=100 MHz`（`ASYNC_AXI_CDC=1`） |
| :--- | :--- | :--- |
| **CDC 复杂度与调试风险** | **0 条跨时钟路径**，彻底隔离首次 Bring-up 的功能/协议问题与亚稳态问题 | 引入 5 组格雷码异步 FIFO（AW/W/B/AR/R + AXI-Lite），排障维度翻倍 |
| **RTL 演进平滑性** | `npu_top` 顶层接口已固定拆分 `clk_core / clk_axi` 与 `parameter bit ASYNC_AXI_CDC`，Iter-3A 置 `1` 即可无痛启用 | 同左，但在 Iter-1 提前背负 CDC 时序收敛税 |

- **结论**：Iter-1 选 **方案 A**（`clk_core = clk_axi = pl_clk0 = 100 MHz`, `ASYNC_AXI_CDC = 0`），并在 `.xdc` 预留 `ASYNC_AXI_CDC = 1` 的标准 `set_max_delay -datapath_only` 模板供 Iter-3A 启用。

### 1.3 PS–PL 数据端口选型：`S_AXI_HP0_FPD` 非一致性口 + 显式 Cache 刷洗（方案 A）vs `S_AXI_HPC0_FPD` CCI 一致性口（方案 B）

| 评估维度 | 方案 A：`S_AXI_HP0_FPD`（128b 非一致性）+ ARM64 `DC CVAC/CIVAC` — **采纳** | 方案 B：`S_AXI_HPC0_FPD`（CCI-400 硬件侦听一致性） |
| :--- | :--- | :--- |
| **硬件/内核前置依赖** | 仅需标准 `uio_pdrv_genirq` + CMA；无需配置 PS `AxCACHE/AxPROT` 特殊覆写与内核 `dma-coherent` CCI 寄存器 | 必须精确驱动 `AxCACHE=4'b1111, AxPROT=3'b010` 且须修改 ZynqMP FSBL/PMU 使能 CCI Snoop，极易出现静默失效 |
| **与量产 ASIC 真实性** | 端侧 4T ASIC 多为非一致性 DDR 总线，显式 `sync_cache` 真实演练生产驱动语义 | 掩盖驱动漏刷 Cache Bug，回移植到无 CCI 平台时集中爆发 |
| **128b @ 100 MHz 峰值带宽** | `16 B × 100 MHz = 1.6 GB/s`（Iter-1 MLP 耗时 <1 ms，远超冒烟需求） | CCI 侦听反而增加读延迟并降低突发吞吐 |

- **结论**：选 **方案 A（`S_AXI_HP0_FPD`）**，并与 `3.3` `LinuxUioBackend` 强对齐显式 Cache Clean/Invalidate + `dsb sy`。

### 1.4 256 KB L1 存储映射：16× URAM288（方案 A）vs 64× BRAM36（方案 B）

| 评估维度 | 方案 A：16× `URAM288`（`ram_style = "ultra"`）— **采纳** | 方案 B：64× `BRAM36`（`ram_style = "block"`） |
| :--- | :--- | :--- |
| **XCK26 资源占用** | **16 / 64 URAM（25.0%）**，保留 BRAM 给 `ACC` / `IBUF` / `InstFIFO` / `LUT` | **64 / 144 BRAM36（44.4%）**，叠加 `ACC`（16）+ 其余缓冲（10）共占 62.5% BRAM |
| **端口位宽适配** | 每 Bank `512 × 256-bit` = 4 块 72b 宽或 1 块 64b 宽 ×4？**注意**：单块 `URAM288` 原生物理形态为 **`4096 × 72-bit`**（单端口 72-bit，1 个时钟只能读 72-bit，256-bit 宽需要 **4 块 URAM 并联 = 16×4 = 64 块 URAM = 100% 爆满**！） | 单块 `BRAM36` 原生支持 **`512 × 72-bit`（Simple Dual Port）**，每 Bank 256-bit 需要 `ceil(256/64) = 4` 块 BRAM36 → `16 × 4 = 64` 块 BRAM36（**44.4%**），剩余 80 块 BRAM36 完全够用！ |

> **[关键硬件量化纠偏留痕]** 经核对 AMD UltraScale+ `UG573` 原语位宽：`URAM288` 最大单口数据宽仅 `72-bit`（不支持拆深扩宽），因此 16 个 **256-bit 宽** 独立 Bank 若每 Bank 强制映射 URAM，需要 `16 × 4 = 64` 块 URAM（**占满 XCK26 100% URAM，零余量且布线拥塞**）；而若改用 **`BRAM36`（`512 × 64-bit` × 4 块/Bank）**，16 Banks 共消耗 **64 / 144 BRAM36（44.4%）**，或者 **混合映射**（4 个 Bank Group 中的 2 组用 32 URAM = 50% + 2 组用 32 BRAM36 = 22%）。
> - **最终选型（方案 B+：L1 用 64× BRAM36，或 8-Bank-URAM 折叠？不，绝不改 16-Bank 逻辑拓扑！）**：Iter-1 采用 **`ram_style = "block"` 映射 64× BRAM36（44.4%）** 保持 16 Bank × `512 × 256-bit` 100% 独立单拍访问零妥协，同时 `ACC` 32 KB（2 Banks × `256 × 512-bit`）占 **16× BRAM36（11.1%）**，外围 FIFO/LUT/RF 共占 **~8× BRAM36（5.6%）**，**总计 BRAM36 = 88 / 144（61.1%），URAM = 0 / 64（0%，全量留给未来扩展）**！

---

## 2. 精确接口定义与 XCK26 资源预算（Item 1）

### 2.1 `npu_kv260_top.sv` 参数与端口总表

`npu_kv260_top` 是挂入 Vivado Block Design 的薄封装模块（`IP-XACT` / RTL Module Reference），直接例化与仿真 100% 同源的 `npu_top`：

```systemverilog
// 参数锁定映射自 arch/configs/npu_sku_params.jsonc :: skus.KV260_ITER1_K2
localparam int unsigned KV260_PHYS_K0        = 2;    // 512 MAC (16x2x16)
localparam int unsigned KV260_L1_KB          = 256;  // 100% 满血 256 KB (8192 Lines)
localparam int unsigned KV260_AXI_DATA_W     = 128;  // 匹配 ZynqMP S_AXI_HP0_FPD 128-bit
localparam int unsigned KV260_AXI_ADDR_W     = 48;   // 对外截断/透传至 HP0 49-bit 地址槽
localparam int unsigned KV260_AXI_ID_W       = 4;    // 匹配 HP0 6-bit ID（高位补 0）
localparam int unsigned KV260_AXI_OUTST      = 8;    // 匹配 KV260_ITER1_K2.axi_outstanding
localparam bit          KV260_ASYNC_AXI_CDC  = 1'b0; // Iter-1 单时钟 100 MHz 同步直通
```

| 端口组 | 信号名 | 方向 | 位宽 | 时钟/复位域 | 协议与握手语义 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **时钟与复位** | `ap_clk` | IN | 1 | — | 来自 `zynq_ultra_ps_e.pl_clk0`（`100.0 MHz`），同时驱动 `npu_top.clk_core` 与 `npu_top.clk_axi` |
| | `ap_rst_n` | IN | 1 | `ap_clk` | 来自 `proc_sys_reset.peripheral_aresetn`（低有效，同步释放） |
| **控制面 AXI4-Lite Slave**<br>（接 `M_AXI_HPM0_FPD`） | `s_axil_awaddr` | IN | 16 | `ap_clk` | 64 KB 窗口内字节偏移（`0x0000–0xFFFF`），映射至 `Global CSU` |
| | `s_axil_awprot` | IN | 3 | `ap_clk` | 忽略保护位（全允许非安全访问，适配 Linux UIO） |
| | `s_axil_awvalid` / `s_axil_awready` | IN / OUT | 1 / 1 | `ap_clk` | 标准 AXI4-Lite 写地址握手（`valid` 拉高至握手前保持稳定） |
| | `s_axil_wdata` / `s_axil_wstrb` | IN / IN | 32 / 4 | `ap_clk` | 32-bit 写数据与字节选通 |
| | `s_axil_wvalid` / `s_axil_wready` | IN / OUT | 1 / 1 | `ap_clk` | 标准 AXI4-Lite 写数据握手 |
| | `s_axil_bresp` / `s_axil_bvalid` / `s_axil_bready` | OUT / OUT / IN | 2 / 1 / 1 | `ap_clk` | 写响应：`2'b00 (OKAY)`；写 RO 寄存器静默忽略并返回 `OKAY`（防 Linux SError） |
| | `s_axil_araddr` / `s_axil_arprot` | IN / IN | 16 / 3 | `ap_clk` | 读地址偏移 |
| | `s_axil_arvalid` / `s_axil_arready` | IN / OUT | 1 / 1 | `ap_clk` | 标准 AXI4-Lite 读地址握手 |
| | `s_axil_rdata` / `s_axil_rresp` | OUT / OUT | 32 / 2 | `ap_clk` | 未定义偏移读回 `32'h0` + `OKAY` |
| | `s_axil_rvalid` / `s_axil_rready` | OUT / IN | 1 / 1 | `ap_clk` | 标准 AXI4-Lite 读数据握手 |
| **数据面 AXI4 Master**<br>（接 `S_AXI_HP0_FPD`） | `m_axi_awid` / `m_axi_awaddr` | OUT / OUT | 4 / 48 | `ap_clk` | 48-bit 物理地址（直连 ZynqMP HP0 49-bit 槽低 48 位，最高位补 0） |
| | `m_axi_awlen` / `m_axi_awsize` / `m_axi_awburst` | OUT | 8 / 3 / 2 | `ap_clk` | `awlen <= 8'd15`（max 16 beats），`awsize = 3'd4`（16B），`awburst = 2'b01`（INCR） |
| | `m_axi_awlock` / `m_axi_awcache` / `m_axi_awprot` / `m_axi_awqos` | OUT | 1 / 4 / 3 / 4 | `ap_clk` | `awlock=0`, `awcache=4'b0011`（Normal Non-cacheable Modifiable），`awprot=3'b010`，`awqos=4'h0` |
| | `m_axi_awvalid` / `m_axi_awready` | OUT / IN | 1 / 1 | `ap_clk` | 硬件 4KB 拆包保证单笔 Burst 永不跨 4KB 边界 |
| | `m_axi_wdata` / `m_axi_wstrb` / `m_axi_wlast` | OUT | 128 / 16 / 1 | `ap_clk` | 128-bit 写数据、精确字节选通与末拍标志 |
| | `m_axi_wvalid` / `m_axi_wready` | OUT / IN | 1 / 1 | `ap_clk` | 标准 AXI4 写数据握手 |
| | `m_axi_bid` / `m_axi_bresp` / `m_axi_bvalid` / `m_axi_bready` | IN / IN / IN / OUT | 4 / 2 / 1 / 1 | `ap_clk` | 任何 `bresp != 2'b00` 锁存 `IRQ_AXI_BUS_ERR` |
| | `m_axi_arid` / `m_axi_araddr` | OUT / OUT | 4 / 48 | `ap_clk` | `arid[3]=0`（IFETCH），`arid[3]=1`（TMA_LD） |
| | `m_axi_arlen` / `m_axi_arsize` / `m_axi_arburst` | OUT | 8 / 3 / 2 | `ap_clk` | `arlen <= 8'd15`，`arsize = 3'd4`（16B），`arburst = 2'b01`（INCR） |
| | `m_axi_arlock` / `m_axi_arcache` / `m_axi_arprot` / `m_axi_arqos` | OUT | 1 / 4 / 3 / 4 | `ap_clk` | 同 AW 通道固定属性 |
| | `m_axi_arvalid` / `m_axi_arready` | OUT / IN | 1 / 1 | `ap_clk` | 硬件 4KB 拆包保护 |
| | `m_axi_rid` / `m_axi_rdata` / `m_axi_rresp` / `m_axi_rlast` | IN | 4 / 128 / 2 / 1 | `ap_clk` | 按 `rid[3]` 精确分流至 `InstFIFO` 或 `TMA_LD`；`rresp != 0` 触发 `IRQ_AXI_BUS_ERR` |
| | `m_axi_rvalid` / `m_axi_rready` | IN / OUT | 1 / 1 | `ap_clk` | 标准 AXI4 读数据握手 |
| **中断输出** | `irq_out` | OUT | 1 | `ap_clk` | 高电平有效（Level-High），直连 `zynq_ultra_ps_e.pl_ps_irq0[0]`（GIC SPI 89） |

### 2.2 Vivado Block Design（BD）PS–PL 拓扑图

```text
+-----------------------------------------------------------------------------+
|                Zynq UltraScale+ MPSoC (XCK26 · Kria KV260)                  |
|  Quad Cortex-A53 (Ubuntu 22.04 ARM64 + LinuxUioBackend + CMA/DMA-Heap)      |
|                                                                             |
|  [M_AXI_HPM0_FPD (32b)]     [S_AXI_HP0_FPD (128b)]      [pl_ps_irq0[0]]     |
|           |                           ^                        ^            |
|           v                           |                        |            |
|  +------------------+       +--------------------+             |            |
|  | AXI SmartConnect |       | AXI SmartConnect   |             |            |
|  | (AXI4 -> AXIL32) |       | (128b Pass-Through |             |            |
|  | 0xA000_0000 64KB |       |  48b Addr, Outst=8)|             |            |
|  +--------+---------+       +---------+----------+             |            |
|           | s_axil_*                  | m_axi_*                | irq_out    |
|           v                           |                        |            |
|  +----------------------------------------------------------------------+   |
|  |               npu_kv260_top (wrapper -> npu_top.sv)                  |   |
|  |  PHYS_K0=2 (16x2x16, 512 MAC) | L1=256KB (16B) | ACC=32KB (2B)       |   |
|  |  clk_core = clk_axi = pl_clk0 (100 MHz) | ASYNC_AXI_CDC = 0          |   |
|  +----------------------------------------------------------------------+   |
|           ^                                                                 |
|  [pl_clk0 (100 MHz)] -> [proc_sys_reset] -> ap_rst_n                        |
+-----------------------------------------------------------------------------+
```

### 2.3 XCK26 资源预算与安全水位核对

| 硬件子模块 | LUT（总量 117,120） | FF（总量 234,240） | DSP48E2（总量 1,248） | BRAM36（总量 144） | URAM（总量 64） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Global CSU` + `Core Frontend` | ~4,200 | ~4,800 | 0 | 2 (`InstFIFO 4KB` + `RF 1KB`) | 0 |
| `TMA_LD` + `TMA_ST` (128b AXI) | ~5,500 | ~6,200 | 0 | 4 (Read/Write 弹性 FIFO) | 0 |
| `MXU` (`PHYS_K0=2`, 512 MAC + `IBUF` + `ACC`) | ~9,500 | ~11,000 | **512** | **18** (`ACC 16` + `IBUF 2`) | 0 |
| `PPU` + `Vector` (16-lane INT8/INT32) | ~6,800 | ~5,500 | **32** (`PPU 16` + `VEC 16`) | 2 (`LUT_SRAM 4KB` 预留) | 0 |
| `L1 Crossbar` (256 KB, 16 Banks × 256b) | ~6,500 | ~4,000 | 0 | **64** (`16 × 4 BRAM36`) | 0 |
| `AXI SmartConnect` + `proc_sys_reset` | ~3,000 | ~3,500 | 0 | 0 | 0 |
| **Iter-1 KV260 合计估算** | **~35,500 (30.3%)** | **~35,000 (14.9%)** | **544 (43.6%)** | **90 (62.5%)** | **0 (0%)** |
| **安全水位门禁（`docs/fpga_bringup.md`）** | **≤ 70% (PASS)** | **≤ 70% (PASS)** | **≤ 80% (PASS)** | **≤ 75% (PASS)** | **≤ 75% (PASS)** |

---

## 3. Vivado 脚本、时序约束、设备树与冒烟流程详设（Item 2）

### 3.1 无头 Vivado Tcl 构建流程伪码（x86_64 Linux 批处理）

```tcl
# scripts/create_bd.tcl -> scripts/synth_impl.tcl -> scripts/export_pkg.tcl
# 1. 创建目标器件工程（AMD Kria K26 SOM / KV260）
create_project npu_kv260_iter1 ./build/kv260 -part xck26-sfvc784-2LV-c -force
set_property board_part xilinx.com:kv260_som:part0:1.4 [current_project]

# 2. 导入与仿真 100% 同源的 RTL 源码与 SSOT 头文件（严禁复制分叉；pkg 须置顶编译）
add_files -fileset sources_1 [list \
  ../../rtl/include/npu_isa_v1.svh \
  ../../rtl/include/npu_sku_params.svh \
  ../../rtl/include/npu_p1_pkg.sv \
  ../../rtl/global_csu/global_csu.sv \
  ../../rtl/core_frontend/scalar_rf_256x32.sv \
  ../../rtl/core_frontend/core_frontend.sv \
  ../../rtl/tma/axi4_4kb_splitter.sv \
  ../../rtl/tma/tma_top.sv \
  ../../rtl/mxu/acc_dual_bank_32kb.sv \
  ../../rtl/mxu/mxu_top.sv \
  ../../rtl/ppu/ppu_top.sv \
  ../../rtl/vector/vector_top.sv \
  ../../rtl/l1_xbar/sp_sram_512x256.sv \
  ../../rtl/l1_xbar/l1_xbar.sv \
  ../../rtl/soc_top/async_fifo_gray.sv \
  ../../rtl/soc_top/npu_top.sv \
  ./rtl/npu_kv260_top.sv ]
set_property include_dirs [list ../../rtl/include] [current_fileset]
set_property verilog_define {FPGA_VIVADO=1} [current_fileset]

# 3. 例化 Zynq UltraScale+ MPSoC 并配置 PS-PL 端口
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 ps_e
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells ps_e]
set_property -dict [list \
  CONFIG.PSU__USE__M_AXI_GP0 {1}              ;# M_AXI_HPM0_FPD -> 0xA000_0000
  CONFIG.PSU__MAXIGP0__DATA_WIDTH {32}        ;# 32b AXI4-Lite 控制面
  CONFIG.PSU__USE__S_AXI_GP2 {1}              ;# S_AXI_HP0_FPD -> DDR4
  CONFIG.PSU__SAXIGP2__DATA_WIDTH {128}       ;# 128b AXI4 数据面
  CONFIG.PSU__USE__IRQ0 {1}                   ;# pl_ps_irq0[0] -> GIC SPI 89
  CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
] [get_bd_cells ps_e]

# 4. 绑定 npu_kv260_top、SmartConnect 与精确地址段
#    - s_axil: Offset = 0xA000_0000, Range = 64K (0x0001_0000)
#    - m_axi -> HP0_DDR_LOW (0x0000_0000, 2G) + HP0_DDR_HIGH (0x0008_0000_0000, 2G)
# 5. 综合、实现与门禁断言
#    assert WNS >= 0.000 ns && TNS == 0.000 ns && WHS >= 0.000 ns && failed_nets == 0
#    assert latches == 0 && unconstrained_endpoints == 0
# 6. 打包 .bit.bin（bootgen -arch zynqmp -process_bitstream bin）与 .dtbo（dtc -@ -I dts -O dtb）
```

### 3.2 时序与物理约束文件规范（`constraints/kv260_iter1.xdc`）

```tcl
# 1. 主时钟由 ZynqMP PS IP 自动推导（pl_clk0 = 100.0 MHz, period = 10.000 ns），
#    在顶层独立综合（Out-of-Context）时兜底显式声明：
# create_clock -period 10.000 -name ap_clk [get_ports ap_clk]

# 2. 复位同步器第一级寄存器放置 ASYNC_REG 属性（防亚稳态链被拆散）
set_property ASYNC_REG TRUE [get_cells -hier -filter {NAME =~ *u_rst_sync*/sync_ff_reg*}]

# 3. 明确指导存储宏映射，严禁 256KB L1 / 32KB ACC 退化为 LUTRAM 或 DFF
set_property RAM_STYLE BLOCK [get_cells -hier -filter {NAME =~ *u_l1_xbar*/*bank_mem_reg*}]
set_property RAM_STYLE BLOCK [get_cells -hier -filter {NAME =~ *u_mxu*/*acc_mem_reg*}]
set_property USE_DSP YES     [get_cells -hier -filter {NAME =~ *u_mxu*/*mac_prod*}]

# 4. Iter-3A 启用 ASYNC_AXI_CDC=1 时的格雷码跨时钟约束预留（Iter-1 单时钟不生效）：
# set_max_delay -datapath_only -from [get_clocks clk_core] -to [get_clocks clk_axi] 5.000
# set_max_delay -datapath_only -from [get_clocks clk_axi]  -to [get_clocks clk_core] 5.000
```

### 3.3 唯一权威 Linux 设备树叠加层规范（`fpga/kv260/dts/npu_kv260.dtsi`，对齐 `3.3` `LinuxUioBackend` 与 PM `#23 P0-6`）

> **单一真源声明**：本文件为全仓唯一权威 KV260 设备树叠加层（`sw/runtime` 直接引用本文件，不另起副本），同时声明 `edge-npu@a0000000`（`generic-uio`）与 `udmabuf0`（64 MiB CMA 连续物理内存池，`sync-mode = <1>`）。

```dts
/dts-v1/;
/plugin/;

/ {
    fragment@0 {
        target-path = "/fpga-full";
        __overlay__ {
            firmware-name = "npu_kv260_iter1.bit.bin";
        };
    };

    fragment@1 {
        target-path = "/axi";
        __overlay__ {
            #address-cells = <2>;
            #size-cells = <2>;

            edge_npu0: edge-npu@a0000000 {
                compatible = "generic-uio";
                reg = <0x0 0xa0000000 0x0 0x00010000>; /* 64 KB Global CSU MMIO */
                interrupt-parent = <&gic>;
                interrupts = <0 89 4>;                 /* GIC SPI 89 (IRQ 121), Level-High */
                /* 注意：刻意不声明 dma-coherent，强制 LinuxUioBackend 走 HP0 显式 Cache Clean/Inval */
                status = "okay";
            };
        };
    };

    fragment@2 {
        target-path = "/";
        __overlay__ {
            udmabuf0 {
                compatible = "ikwzm,u-dma-buf";
                device-name = "udmabuf0";
                size = <0x04000000>;                   /* 64 MiB 连续物理 DMA 池 */
                sync-mode = <1>;                       /* Non-coherent O_SYNC + 内核 DMA Cache Sync */
                status = "okay";
            };
        };
    };
};
```

> **内核启动参数要求（`/boot/firmware/extlinux/extlinux.conf` 或 kernel cmdline）**：须包含 `uio_pdrv_genirq.of_id=generic-uio` 及 `cma=256M`（为 `udmabuf0` 64 MiB 连续物理内存池预留充裕 CMA 空间，并确保已加载 `u-dma-buf` 内核模块）。

### 3.4 KV260 实板地址映射与端到端冒烟流程伪码

```bash
# smoke/run_kv260_smoke.sh 逐步骤执行逻辑：
# Step 1: 加载 PL Bitstream + DTBO（使用官方 Kria xmutil）
sudo xmutil unloadapp || true
sudo xmutil loadapp npu_kv260_iter1

# Step 2: 校验 UIO 节点、udmabuf0 连续 DMA 节点与中断绑定
test -e /dev/uio0
test -e /dev/udmabuf0
grep -q "edge-npu" /sys/class/uio/uio0/name
# 确认 MMIO 地址 0xA000_0000、大小 0x10000，以及 udmabuf0 大小 64 MiB (0x04000000)
cat /sys/class/uio/uio0/maps/map0/addr  # 期望: 0x00000000a0000000
cat /sys/class/uio/uio0/maps/map0/size  # 期望: 0x0000000000010000
cat /sys/class/u-dma-buf/udmabuf0/size  # 期望: 67108864 (64 MiB)

# Step 3: 只读探测寄存器校验（经 npu_mlp_smoke --probe-only）
#   期望: CSU_ISA_VER == 0x01010000
#         CSU_CAP_MASK_LO == 0x00000001 (INT8)
#         CSU_SKU_GEOM == 0x10400448 (1 Core, 256KB L1, 0 L2, 16x8x16 logical)

# Step 4: 加载与仿真完全一致的 2-Layer INT8 MLP Test Bundle (.npub + input.bin + golden.bin)
./npu_mlp_smoke --backend uio --dev /dev/uio0 --bundle mlp_iter1_bundle/ --out /tmp/uio_out.bin
./npu_mlp_smoke --backend pv  --bundle mlp_iter1_bundle/ --out /tmp/pv_out.bin

# Step 5: 逐字节 Bit-Exact 对拍 + 核对中断计数增长 + 记录实测周期与 PIPE_BUSY[0..4]
cmp -s /tmp/uio_out.bin /tmp/pv_out.bin   # 0 字节差异方为 PASS
grep "edge-npu" /proc/interrupts          # 确认硬件 IRQ 真实触发 >= 1 次
```

---

## 4. 边界条件、PS–PL 系统陷阱与异常/软复位语义（Item 3）

| 风险 / 边界场景 | 硬件与系统机理 | 强制防呆与恢复契约 |
| :--- | :--- | :--- |
| **1. ZynqMP 4 GB DDR4 分段高地址（>2 GB）** | KV260 DDR4 物理地址分为低 2 GB（`0x0000_0000`–`0x7FFF_FFFF`）与高 2 GB（`0x0008_0000_0000`–`0x0008_7FFF_FFFF`，第 35 bit 为 1） | `npu_top` 与 `npu_kv260_top` 全链路维持 `48-bit` `m_axi_*addr`；Vivado Address Editor 必须同时映射 `HP0_DDR_LOW` 与 `HP0_DDR_HIGH`；若 CMA 分配落在 `0x8_0000_0000` 区间，`CSU_EXT_BASE_HI` 与 `CSU_CMD_BASE_HI` 高 16 位必须原样透传 |
| **2. AXI4 单笔 Burst 跨 4 KB 物理边界** | ZynqMP `S_AXI_HP0_FPD` 收到跨 4 KB 的 INCR Burst 会直接返回 `SLVERR` 甚至锁死 AXI 通道 | `rtl/tma/` 内置硬件 4 KB 边界拆包器（对 128b 与 256b 均适用），上板前经 `faxi` / AXI 协议检查器 0 违例放行 |
| **3. 非一致性 HP0 脏 Cache 污染** | Cortex-A53 D-Cache 为 64B Line；若写完权重/指令/输入后未 Clean 或收到 IRQ 后未 Invalidate，读取结果与 `PVBackend` 不一致 | `LinuxUioBackend` 在 Doorbell 前对输入/权重/指令执行 `NPU_CACHE_CLEAN` + `dsb sy`，在 `ALL_DONE` 后对输出执行 `NPU_CACHE_INVALIDATE`；所有 CMA 缓冲强制 64B 对齐 |
| **4. 电平触发 UIO 中断风暴与竞态** | `uio_pdrv_genirq` 收到高电平 IRQ 后会在内核自动屏蔽 GIC 中断；若用户态在重新使能 UIO IRQ（写 `1` 到 `/dev/uio0`）之前未通过 RW1C 清除 `CSU_IRQ_STATUS`，会导致立即假唤醒 | 严格时序：`read(/dev/uio0)` 唤醒 → 读 `CSU_IRQ_STATUS` 快照 → 写 `CSU_IRQ_STATUS` RW1C 清零（确保 `irq_out` 拉低）→ 再次 `write(/dev/uio0, 1)` 解除内核屏蔽 |
| **5. 任务异常/超时后软复位防 PS 挂死** | 若在 AXI 读写在途时强行拉低 PL 局部复位，ZynqMP HP0 会因缺失 `WLAST` 或未收完 `RDATA` 永久挂死，只能硬重启板子 | 写 `CSU_SOFT_RESET`（`bit[31]=1`）后，`Global CSU` 硬件强制先进入 `DRAIN_RESET` 等待所有在途 `AR/AW` 收到完整 `RLAST/BRESP`（`axi_rd_outst==0 && axi_wr_outst==0`）再复位核内逻辑；驱动轮询 `CSU_CORE_STATUS.STATE == IDLE(0)` 后重配 `CSU_IRQ_ENABLE` |

---

## 5. 上下游 SSOT 字段映射契约（Item 4）

| SSOT 真源项 | 来源文件 | KV260 Iter-1 锁定值 | 消费方对齐校验 |
| :--- | :--- | :--- | :--- |
| `KV260_ITER1_K2.phys_k0` | `arch/configs/npu_sku_params.jsonc` | `2`（逻辑 `K0=8` 不变，折叠 4×） | `rtl/mxu/`（4 拍折叠）、`verif/ca_model/`（周期折算 `K0/PHYS_K0=4`） |
| `KV260_ITER1_K2.freq_mhz` | `arch/configs/npu_sku_params.jsonc` | `100` MHz | `kv260_iter1.xdc`、`create_bd.tcl`（`PL0=100 MHz`） |
| `KV260_ITER1_K2.l1_kb` | `arch/configs/npu_sku_params.jsonc` | `256` KB（8,192 Lines，16 Banks） | `npu_kv260_top` 满血例化，`.npub` 与 4T 零修改通用 |
| `KV260_ITER1_K2.axi_data_bits / ports / outstanding` | `arch/configs/npu_sku_params.jsonc` | `128` bit / `1` port / `8` outstanding | `S_AXI_HP0_FPD`（128b）、`tma_top` 参数化宽度 |
| `CSU_ISA_VER / CAP_MASK_LO / SKU_GEOM` | `rtl/include/npu_isa_v1.svh` & `p1_mas_pinlist.md` | `0x0101_0000` / `0x0000_0001` / `0x1040_0448` | `LinuxUioBackend::query_caps()`（`CSU_SKU_GEOM` 对 `PHYS_K0` 透明） |
| MMIO Base / Size / GIC IRQ | 本文件 §3.3 & `#14` 联签 | `0xA000_0000` / `64 KB` / `SPI 89 Level-High` | `sw/runtime/hal/linux_uio_backend.c` & `dts/npu_kv260.dtsi` |

---

## 6. 门禁前置条件与上板测试用例矩阵（Item 5）

### 6.1 上板前必须全部清零的前置仿真与综合门禁（严禁跳闸）

| 门禁编号 | 检查项 | 工具与命令口径 | 通过标准 |
| :--- | :--- | :--- | :--- |
| **`GATE-FPGA-01`** | Verilator 双配置 Bit-Exact（`WP-17a`） | 纯 C++ Verilator（`PHYS_K0=8` 与 `PHYS_K0=2`）跑 2-Layer MLP | `PVBackend == SimBackend(K0=8) == SimBackend(K0=2)` 0 字节差异 |
| **`GATE-FPGA-02`** | Yosys 可综合与零 Latch 审计 | `yosys` 读取全套 `rtl/`（含 `PHYS_K0=2` 参数） | 0 Latch、0 多驱动、0 组合环、0 不可综合语法 |
| **`GATE-FPGA-03`** | AXI4 协议一致性与 `xsim` 四态冒烟（`WP-16b`） | AXI Protocol Checker + Vivado `xsim`（x86 环境） | 0 AXI 协议违例（含 4KB 拆包与反压）；BRAM/DSP 复位无 `X` 传播 |
| **`GATE-FPGA-04`** | Vivado 时序与资源水位签核 | `vivado -mode batch -source scripts/synth_impl.tcl` | `WNS >= 0.0 ns`, `TNS == 0`, `WHS >= 0.0 ns`, LUT ≤ 70%, DSP ≤ 80%, BRAM ≤ 75% |

### 6.2 KV260 实板 Bring-up 测试用例矩阵（`TC-FPGA-*`）

| 用例编号 | 测试对象与场景 | 输入激励与检查点 | 通过标准 |
| :--- | :--- | :--- | :--- |
| **`TC-FPGA-01`** | Overlay 加载与 MMIO 自发现 | `xmutil loadapp` 后通过 `/dev/uio0` 读 `0x0000–0x000C` 并回环写读 `CSU_EXT_BASE_0..7` | `ISA_VER=0x01010000`, `CAP_MASK=0x1`, `SKU_GEOM=0x10400448`，64-bit 基址读写回环 100% 精确 |
| **`TC-FPGA-02`** | 最小 `HALT` 中断与 UIO 唤醒 | 下发仅含 `NOP + HALT(notify=1, code=0x5A)` 的 16B 指令流 | `/dev/uio0` 阻塞唤醒无超时；`IRQ_STATUS.ALL_DONE=1`；`COMP_CODE=0x5A`；RW1C 清灯后无假中断 |
| **`TC-FPGA-03`** | 48-bit DMA 环回与非对齐/跨 4KB | CMA 分配跨 4KB 缓冲（含验证 >2GB 高位 DDR 地址），跑 `TMA_LOAD_2D -> TMA_STORE_2D` | 回读数据逐字节一致；ARM Cache Clean/Invalidate 正确无脏行 |
| **`TC-FPGA-04`** | 单层 INT8 GEMM + Bias + ReLU（含非 16 对齐尾块） | `M=13, K=64, N=25` 与 `M=32, K=64, N=32` 两种 Shape，同一 `.npub` | `LinuxUioBackend == PVBackend` 逐字节 Bit-Exact（0 ULP） |
| **`TC-FPGA-05`** | **Iter-1 验收主用例：2-Layer INT8 MLP + Bias + ReLU + Residual** | 完整 `.onnx` 编译产出的 `.npub` Test Bundle，连续背靠背跑 10 轮 | 10 轮均与 `PVBackend` 0 字节差异；`CSU_PERF_CYCLE` 稳定抖动 <5%；`PIPE_BUSY[0..4]` 非零合理 |
| **`TC-FPGA-06`** | 异常注入与软复位恢复 | 故意下发非法指令（`CLASS=0xF`）与 L1 越界（`0x2000`），触发 FAULT 后执行 `CSU_SOFT_RESET`，随后重跑 `TC-FPGA-05` | 精确置位 `ILLEGAL_INSN` / `L1_OOB` 且 `CUR_PC` 指向出错指令；软复位后 HP0 无挂死且后续 MLP 100% PASS |
