# 1.2 芯片参数化规格与队列推导

[TOC]

Status: **L1 Architecture Dimension-2 Spec / 架构 `1.2` 维护（与 `arch/configs/npu_sku_params.jsonc` 100% 单源对齐）**
Scope: 本篇为架构域「维度二」核心规格推导附册，为维度一 [架构总览：4T→20T 顶层设计](architecture_rationale_4t_20t.md) 与 [微架构详设：控制、存储与计算引擎](microarchitecture_core_detail.md) 中的全部硬件参数提供第一性原理推导，覆盖全仓 4 款标准 SKU（`GEN1_4T`、`GEN2_20T`、`KV260_ITER1_K2`、`KV260_ITER3A_K4`）。

---

## 1. 参数化设计动机与 SSOT 派生机制

1. **参数自顶向下由负载公式联立推导**：MXU 分形（`M0×K0×N0`）、AXI 位宽与 Outstanding 深度、L1 容量与 Bank 数、双体 ACC 容量与引擎流水级数，均由视觉 CNN/ViT 与 3B–10B LLM 的算力/带宽/延迟约束求得，并经 [1.4 CA Model](../verif/ca_model/p1_ca_model_lld.md) 闭环验证。
2. **单一架构、四款标准 SKU 参数化实例化**：所有硬件核心规格唯一维护于 [`arch/configs/npu_sku_params.jsonc`](../arch/configs/npu_sku_params.jsonc)，由 `scripts/gen_ssot_headers.py` 一键派生 RTL 头文件（`rtl/include/npu_sku_params.svh`）、Host C 头文件（`sw/runtime/include/npu_sku_params.h`）与 Python 编译器/模拟器真源（`sw/compiler/ir/npu_sku_params.py`）。

---

## 2. 核心参数自顶向下推导

### 2.1 MXU 矩阵分形推导

> **维度一微架构互指**：[微架构详设 §3.1 MXU 矩阵引擎与 IBUF](microarchitecture_core_detail.md#31-mxu-矩阵引擎与-ibuf) · [架构总览 §3.1 芯片架构规格总表](architecture_rationale_4t_20t.md#31-芯片架构规格总表)

- **目标算力约束**：Gen-1 4T 单核 @ `1.0 GHz` 需每拍 `2,048 MAC`（`2,048 × 2 Ops × 1 GHz = 4.096 TOPS`）；视觉通道与 LLM 隐层（2048–4096）均为 16/64 的整数倍，LLM Decode `M=1` 要求阵列可干净折叠为点积。
- **架构逻辑分形锁定 `M0×K0×N0 = 16×8×16`**：
  - `16×16` 输出块使常见通道填充浪费 `< 5%`，且平衡累加器面积与 L1 读带宽；
  - `MXU_GEMM`（含 `gemv_fold_en=1`）在 Decode `M=1` 时沿 K/N 折叠为 16 组并行 `1×16` 点积；
  - **FPGA 编译期物理折叠**：保持 `M0=16, N0=16` 与 `256 KB` L1 不变，仅按 SKU 传入 `PHYS_K0 = 2`（`KV260_ITER1_K2`，512 MAC，4 拍完成 1 逻辑 K 拍）或 `PHYS_K0 = 4`（`KV260_ITER3A_K4`，1,024 MAC，2 拍完成），确保同一份 RTL 与 `.npub` 零修改逐字节通用。

### 2.2 AXI4 位宽与队列深度推导

> **维度一微架构互指**：[微架构详设 §2.2 TMA 全双工访存与 L1 Crossbar](microarchitecture_core_detail.md#22-tma-全双工访存与-l1-crossbar) · [§2.3 4T→20T 核外集群扩展](microarchitecture_core_detail.md#23-4t20t-核外集群扩展)

端侧 LPDDR4X/5 典型访存延迟为 `80–150 ns`（`1.0 GHz` 下 `80–150` 拍）。由 **Little's Law**：

$$\text{In-Flight Bytes} = \text{AXI\_OUTSTANDING} \times \text{BURST\_LEN} \times \frac{\text{AXI\_WIDTH}}{8} \ge \text{Target\_BW} \times \text{DDR\_Latency}$$

- **`GEN1_4T`**：目标有效带宽 `32 GB/s`，`32 GB/s × 120 ns = 3,840 B`；配置 `2 × 256-bit (32 B)` AXI4 端口、`Outstanding = 16`、`Burst = 16`（单笔 `512 B`），在途上限 `8 KB` 可充分隐藏延迟；
- **`GEN2_20T`**：4 核经 `2,048 KB Shared L2 + Broadcast NoC` 汇聚至 `4 × 256-bit` 端口、集群 `Outstanding = 64`；
- **`KV260_ITER1_K2` / `KV260_ITER3A_K4`**：分别配置 `1 × 128-bit @ 100 MHz`（`Outstanding = 8`，端口上限 `1.6 GB/s`）与 `2 × 128-bit @ 200 MHz`（`Outstanding = 16`，端口上限 `6.4 GB/s`）。

### 2.3 L1 容量与 Bank 分区推导

> **维度一微架构互指**：[微架构详设 §2.1 统一多 Bank L1（256 KB）](microarchitecture_core_detail.md#21-统一多-bank-l1256-kb) · [1.1 OPT-05](algo_to_arch_optimization.md#2-架构优化决策总表)

- **16 Banks / 4 Bank Groups（`L1_LINE_BYTES = 32 B`）**：满速流水下同一拍需并发服务 `TMA_LD` 预取、`MXU` 读 A/B（每口 4-Line 组读）、`PPU` 写回与 `VEC` 读写；4-BG 分区使编译器静态错开 `BG0/BG1/BG2/BG3` 并用 `pp_xor` 实现零冲突双缓冲。
- **容量配置**：`GEN1_4T` 与两款 KV260 SKU 均配置完整 **`256 KB` *(2 Mb)*（8,192 Lines）**；`GEN2_20T` 扩至 **`512 KB/核` *(4 Mb/核)*（16,384 Lines）**。

### 2.4 IBUF、ACC 与流水级数推导

> **维度一微架构互指**：[微架构详设 §3.1 MXU 与 IBUF](microarchitecture_core_detail.md#31-mxu-矩阵引擎与-ibuf) · [§3.2 双体 32 KB ACC](microarchitecture_core_detail.md#32-双体-32-kb-acc-累加器) · [§3.3 PPU](microarchitecture_core_detail.md#33-ppu-融合后处理流水线) · [§3.4 Vector ALU 与 SFU](microarchitecture_core_detail.md#34-vector-alu-与-sfu)

- **双体 `ACC` 锁定 `32 KB` *(256 Kb)* = `2 × 16 KB`（`ACC_NUM_BANKS=2, ACC_BANK_KB=16`）**：物理地址槽 `0xC000 / 0xC800`，单 Bank 容纳最大 `64×64` INT32 输出块（`16 KB`），双 Bank 支持 `MXU` 累加与 `PPU` 排空完全乒乓重叠。
- **`IBUF_A / IBUF_B` 非对称定容（`[CONTRACT-ECO-21C-04]`）**：`GEN1_4T` 与两档 KV260 SKU 锁定 **`ibuf_a_kb = 4 KB`**（`8 × 32×128b` `1R1W` 斜向交错同步宏，覆盖 `K_t <= 256` 共 4 个 `64 B` 切片零驱逐跨列复用，KV260 原生映射 `RAM32M` 耗 `0 BRAM36`）与 **`ibuf_b_kb = 2 KB`**（6D 分形连续权重直读双槽乒乓，Iter-2B 含随路 W4A8 解包）；`GEN2_20T` 配置为 **`4 KB / 4 KB`**（完整因果复盘见 [微架构详设 §5.3](microarchitecture_core_detail.md#53-专题复盘ibuf_a-从-2-kb-扩容至-4-kb-的因果分析与工程留痕)）。
- **其它核内存储常量与片上主 SRAM 汇总**：`LUT_SRAM = 4 KB`（`8 Banks × 512 B`）、`Scalar RF = 1 KB`（`256 × 32b`）、`InstFIFO = 4 KB`（`GEN2_20T` 为 `8 KB`）。综上，`GEN1_4T` 单核片上主 SRAM 精确合计为 **`303 KB`**（`L1 256 + ACC 32 + IBUF_A 4 + IBUF_B 2 + InstFIFO 4 + LUT 4 + RF 1 KB`；含 `Iter-2B V_MASK` 为 **`303.5 KB`**）。
- **核心流水级数（锚定 ASIC `1.0–1.25 GHz` 与 KV260 DSP48E2 `AREG/MREG/PREG`）**：
  - **`MXU` (`mac_pe`)**：**3 级标准流水**（`D_pipe = 3`：`AREG/BREG → MREG → PREG`；权威闭式周期公式见 [核内全局 Pinlist §3.4](../rtl/docs/p1_mas_pinlist.md#34-mxu-与双体-acc-接口摘要)）；
  - **`PPU`**：**3 级流水**（Bias Add → 64b Scale Mul/Shift/Round → Clamp/Act/Residual，`PPU_PIPE_DRAIN_CYC = 3`）；
  - **`VEC` / `SFU`**：归约树 2 级流水、`SFU`（LUT 1 拍 → 霍纳多项式 2 拍 → 规格化 1 拍）。

---

## 3. 跨 SKU 参数化规格总表

本章汇总全家族冻结的不可变架构常量（表 3-1）与 4 款标准 SKU 的可配置参数矩阵（表 3-2），所有键名与取值均与 `arch/configs/npu_sku_params.jsonc` 保持 1:1 单源同步。经 `[CONTRACT-ECO-21C-04]` 升级后，`IBUF` 规格拆分为独立的 `ibuf_a_kb` 与 `ibuf_b_kb` 键（`GEN1_4T` 与两档 KV260 为 `4 KB / 2 KB`，使单核片上主 SRAM 汇总更新为 `303 KB`；`GEN2_20T` 为 `4 KB / 4 KB`），真源文件中暂留旧键 `ibuf_each_kb` 作为向后兼容别名，待性能模型与既有单测迁移完成后统一清理。

**表 3-1：全家族冻结架构常量（`common` · 唯一真源 `arch/configs/npu_sku_params.jsonc`）**

| 常量键名 | 冻结取值 | 工程含义 |
| :--- | :---: | :--- |
| `M0 / K0 / N0` | `16 / 8 / 16` | 逻辑矩阵分形（64-bit `ISA v1.0` 全家族冻结） |
| `L1_LINE_BYTES` / `L1_NUM_BANKS` / `L1_BANK_GROUPS` | `32 B` / `16` / `4` | L1 行宽、Bank 总数与 4-BG 并发分区 |
| `ACC_NUM_BANKS` / `ACC_BANK_KB` / `ACC_TOTAL_KB` | `2` / `16 KB` / **`32 KB`** *(256 Kb)* | 双体高精度累加器（固定 `2×16 KB`） |
| `LUT_SRAM_KB` / `LUT_NUM_BANKS` / `SCALAR_RF_SLOTS` | `4 KB` / `8` / `256` (`1 KB`) | SFU 查找表与核内标量寄存器堆 |
| `AGU_SLOTS` / `HW_LOOP_LEVELS` / `EVENT_SLOTS` | `8` / `4` / `16` (上限 `15`) | 硬件地址步进、循环栈深与 4-bit 事件槽 |
| `EXT_ADDR_BITS` / `EXT_BASE_SLOTS` | `48 bit` / `8` | 48-bit 物理寻址与 `CSU_EXT_BASE_0..7` |

**表 3-2：全仓 4 款标准 SKU 可配置参数矩阵（与 `arch/configs/npu_sku_params.jsonc` 逐字段一致）**

| 参数键名（`skus.*`） | `GEN1_4T` *(默认)* | `GEN2_20T` | `KV260_ITER1_K2` | `KV260_ITER3A_K4` | 说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `num_cores` | `1` | `4` | `1` | `1` | 同构 `NPU Core` 数量 |
| `phys_k0` | `8` | `8` | `2` | `4` | 编译期静态折叠物理 K0 |
| `freq_mhz` | `1000` | `1250` | `100` | `200` | 目标签核主频（MHz） |
| `macs_per_core` | `2,048` | `2,048` | `512` | `1,024` | 单核 INT8 MAC 数量 |
| 理论峰值算力（INT8） | `4.10 TOPS` | `20.48 TOPS` | `0.10 TOPS` | `0.41 TOPS` | `cores × macs × 2 × freq` |
| `l1_kb` | `256 KB` *(2 Mb)* | `512 KB/核` *(4 Mb)* | `256 KB` *(2 Mb)* | `256 KB` *(2 Mb)* | 核内统一多 Bank Scratchpad |
| `ibuf_a_kb` / `ibuf_b_kb` | **`4 KB` / `2 KB`** | **`4 KB` / `4 KB`** | **`4 KB` / `2 KB`** | **`4 KB` / `2 KB`** | 非对称激活/权重 L0 缓冲（JSONC 暂留 `ibuf_each_kb` 兼容别名） |
| `inst_fifo_kb` | `4 KB` | `8 KB` | `4 KB` | `4 KB` | 核内指令预取缓存 |
| 单核片上主 SRAM 汇总 | **`303 KB`** *(含 `V_MASK` 303.5)* | **`565 KB/核`** *(不含共享 L2)* | **`303 KB`** | **`303 KB`** | `L1 + ACC + IBUF_A + IBUF_B + InstFIFO + LUT + RF` |
| `vec_lanes` | `16` | `32` | `16` | `16` | Vector SIMD 并行通道数 |
| `shared_l2_kb` | `0` | `2,048 KB` *(16 Mb)* | `0` | `0` | 核外共享 L2 + 广播 NoC |
| `axi_data_bits` × `axi_num_ports` | `256b × 2` | `256b × 4` | `128b × 1` | `128b × 2` | 数据面 AXI4 位宽与端口数 |
| `axi_outstanding` | `16` | `64` | `8` | `16` | 片外总线最大在途事务数 |
| 端口理论峰值带宽 | `64 GB/s` *(DDR 有效 32)* | `160 GB/s` *(DDR 有效 100+)* | **`1.6 GB/s`** | **`6.4 GB/s`** | `ports × (bits/8) × freq` |

---

## 4. 工程落地衔接

- **向下游芯片与软件的唯一输入**：本表全部键名均由 `arch/configs/npu_sku_params.jsonc` 自动派生，严禁在 RTL/编译器/模拟器中硬编码 SKU 魔数；
- **周期验证闭环**：由 [1.4 CA Model](../verif/ca_model/p1_ca_model_lld.md) 消费上述 SKU 参数执行性能剖析，并与 Verilator RTL 实测 PMU 持续校准（[Iter-1 校准实测报告](../verif/ca_model/iter1_ca_calibration_report.md)）。
