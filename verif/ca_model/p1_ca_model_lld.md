# `1.4` 周期精确性能模型（`CA Model`）详细设计（LLD）

[TOC]

- **文档编号**：`CA-LLD-P1-v1.8`（对应工作包 **`WP-04`** / **`WP-18`** · MXU 3 级 `mac_pe` 流水 `D_pipe=3` + Roofline 与原语库单源对齐版）
- **责任席位**：`1.4 PPA 量化守护者`（PPA Quantitative Guardian）
- **对应源码**：[`verif/ca_model/__init__.py`](__init__.py) · [`sku_config.py`](sku_config.py) · [`decoder.py`](decoder.py) · [`l1_model.py`](l1_model.py) · [`axi_model.py`](axi_model.py) · [`engine.py`](engine.py) · [`roofline.py`](roofline.py) · [`calibration.py`](calibration.py) · [`npu_ca_model.py`](npu_ca_model.py) · [`cli.py`](cli.py) · [`test_ca_model.py`](test_ca_model.py)
- **上游冻结真源（SSOT）**：[`arch/configs/npu_isa_v1.jsonc`](../../arch/configs/npu_isa_v1.jsonc) · [`arch/configs/npu_sku_params.jsonc`](../../arch/configs/npu_sku_params.jsonc) · [`sw/common/hw_cost_primitives.py`](../../sw/common/hw_cost_primitives.py) · [`arch/specs/npu_isa_v1.md`](../../arch/specs/npu_isa_v1.md) · [`docs/architecture_rationale_4t_20t.md`](../../docs/architecture_rationale_4t_20t.md)（第四章）· [`rtl/docs/p1_mas_pinlist.md`](../../rtl/docs/p1_mas_pinlist.md) · [`rtl/docs/2.1c_mxu_ppu_vec_lld.md`](../../rtl/docs/2.1c_mxu_ppu_vec_lld.md)
- **关联实测校准报告**：[`verif/ca_model/iter1_ca_calibration_report.md`](iter1_ca_calibration_report.md)（24/24 点 `< 15%` 实测全部通过，均值 `3.08%`、最大 `9.08%`；已按 `main @ 4c31fb1` 合入 3 级 `mac_pe` 流水重构后的实机 Verilator 重新标定）
- **矩阵维度记法统一声明**：全篇矩阵乘维度顺序严格统一为 **`(M, K, N)`**（对齐硬件原子分形阵列 **`M0×K0×N0 = 16×8×16`**：$A[M, K] \times B[K, N] = C[M, N]$，其中 $M$ 为输出行数、$K$ 为内积归约深度、$N$ 为输出列数；软件 L1 驻留宏块记为 `(M_t, K_t, N_t)`，单宏块内微块网格记为 `(m_t, k_t, n_t) = (M_t/16, K_t/8, N_t/16)`）。

---

> **关联维度一文档**：Roofline 理论屋顶见 [架构总览 §4.1](../../docs/architecture_rationale_4t_20t.md#41-roofline-屋顶性能模型) · 核内数据通路与带宽规格见 [微架构详设](../../docs/microarchitecture_core_detail.md) · SKU 参数推导见 [1.2 芯片参数化规格](../../docs/chip_parameterized_spec.md)

## 1. 模块定位与核心数据结构

### 1.1 全栈定位与功能性能解耦

在端侧 AI NPU 的软硬件协同设计中，架构师、编译器开发者与外部算法团队面临两个本质正交的验证诉求：**“算得对不对”** 与 **“跑得快不快、瓶颈卡在哪条硬件通路上”**。本仓库在架构层将这两项职责彻底物理剥离：

1. **`4.1 PV Model`（Programmer's View 功能黄金真值模型，位于 `verif/pv_model/`）**：面向全代际混合精度指令集（覆盖 `INT8/UINT8/W4A8` 量化矩阵/向量算子与 `FP16/BF16/FP32` 浮点矩阵/非线性算子），只负责逐比特数值真值计算，不建模时钟拍数、FIFO 反压或 SRAM Bank 争用；
2. **`1.4 CA Model`（Cycle-Accurate Performance Model，本模块，位于 `verif/ca_model/`）**：**全目标定义**为面向 `Gen-1 (4T)` 至 `Gen-2 (20T)` 全 39 条混合精度 ISA 的跨 SKU 周期精确性能仿真与瓶颈诊断引擎——统一覆盖 `INT8 / UINT8 / W4A8` 量化路径与 `FP16 / BF16 / FP32` 浮点路径（含 `MXU` 位宽倍率 $D_{\text{type}}$、`2:4` 结构化稀疏与 `GEMV` 折叠、`PPU` 多数据类型出站、`VEC/SFU` 向量与超越函数、以及多核 `L2/NoC` 集群演进）。**严禁 `import` `verif/pv_model/` 的任何代码，不分配任何张量数值缓冲，也不执行一次乘加算术**；仅镜像影响控制流与资源时序的轻量硬件状态（`PC`、4 级硬件循环栈、8 槽 `@AGU0..7`、`S0..S255` 标量控制槽、64 槽 48-bit Shadow CSR、`16×4-bit` 事件记分牌、5 管道深度-8 命令 FIFO、4-BG×4-Bank L1 仲裁器及 AXI4 突发/在途滑动窗口），完全基于 **Python 3.14 标准库**（零第三方依赖）在毫秒级时间内输出任意 `.npub` 二进制在多款硬件 SKU 上的周期账本。

> **分阶段实施范围（Phased Delivery Scope）**：
> - **`Iter-1`（当前已落地并完成 24/24 Verilator 实机标定）**：全量实现 P1 23 条指令译码与周期模型（`p1_full`）以及 `iter1_19` 19 条 RTL 子集门控，完成 `INT8/INT32` 量化矩阵乘、融合 `PPU_STORE(INT8)`、`TMA`、`VEC` 在 `GEN1_4T (K0=8)` 与 `KV260_ITER1_K2 (K0=2)` 双配置下的 `< 15%` 实测闭环；
> - **`Iter-2A`（视觉 CNN 演进）**：激活 `UINT8` 非对称量化路径、`PPU_STORE` 出站 `FP16` 与 `VEC_EXT`（`VEC_FMA/CAST/REDUCE/SFU`）RTL 实测校准，并对齐升级后的 16-deep `TMA_LD` / 3 级真流水 `PPU` / `16-beat TMA_ST`；
> - **`Iter-2B`（端侧 LLM 演进）**：补齐 `W4A8` 权重量化（含片上解包延迟 $L_{\text{w4}}$）、`FP16/BF16` 矩阵乘（$D_{\text{type}} = 2$）、`2:4` 稀疏与 `GEMV` 折叠周期标定；
> - **`Gen-2`（20T 四核演进）**：在现有 `GEN2_20T` 单核容量/32-lane 参数化基础上扩展 4 核 `Shared L2 (2 MB) + NoC` 集群并发仲裁。

这种双线物理隔离既根绝了性能模型与功能模拟器共享译码/循环逻辑引发的“同源共错”，又令 `CA Model` 摆脱了庞大张量乘加的计算包袱——在拿到芯片流片或购买 FPGA 开发板之前，即可对编译器产出的真实 `.npub` 包做多配置性能扫参与瓶颈定位；在 RTL 就绪后，则与 Verilator / FPGA 的硬件性能监控单元（`CSU_PERF_CYCLE` 与 `CSU_PERF_PIPE_BUSY[0..4]`）逐管道对拍，守护每轮迭代 PPA 不滑坡。

```mermaid
flowchart LR
    subgraph UP_SSOT["上游冻结真源与输入"]
        SSOT["硬件 SSOT 真源<br/>ISA 与 SKU 参数表"]
        NPUB["待评估指令输入<br/>.npub 包或 64b 字节流"]
        RTL_PMU["硬件实测快照<br/>RTL / FPGA PMU 计数"]
    end

    subgraph CA_CORE["1.4 CA Model 纯标准库离散事件引擎"]
        CFG["sku_config.py<br/>SKU 规格与时序画像"]
        DEC["decoder.py<br/>零魔数 64-bit 译码器"]
        ENG["engine.py<br/>5 管道离散时间轴引擎"]
        L1M["l1_model.py<br/>4-BG x 4-Bank 仲裁"]
        AXIM["axi_model.py<br/>4KB 拆包与在途窗口"]
        CAL["calibration.py<br/>双配置与 15% 校准门禁"]
    end

    subgraph CA_OUT["下游交付产物"]
        RES["CaSimResult 报告<br/>周期 / MFU / 瓶颈归因"]
        TRC["Perfetto 时间轴<br/>5 管道并发 trace.json"]
        REP["CalibrationReport<br/>误差拆解与 PPA 工单"]
    end

    SSOT --> CFG
    NPUB --> DEC
    CFG --> ENG
    DEC --> ENG
    ENG <--> L1M
    ENG <--> AXIM
    ENG --> RES
    ENG --> TRC
    RES --> CAL
    RTL_PMU --> CAL
    CAL --> REP
```

**图 1-1：`1.4 CA Model` 纯标准库离散事件引擎与 RTL 对拍校准架构图**

图 1-1 中三层架构的模块分工与数据流向拆解如下：
- **上游冻结输入（`UP_SSOT`）**：① 从 `npu_isa_v1.py / npu_sku_params.py` 读取零魔数硬件 SSOT；② 接收编译器产出的 `.npub` 二进制包（或裸 64-bit 指令流）；③ 可选接入 Verilator RTL 或 KV260 实板的 `CSU_PERF_CYCLE / PIPE_BUSY0..4` 硬件 PMU 快照。
- **六模块离散事件仿真内核（`CA_CORE`）**：`sku_config.py` 分层装载 `SkuHardwareConfig` 与 `MicroarchTimingProfile`；`decoder.py` 执行 64-bit 译码与 `rsvd(0)` / 特性位门控；`engine.py` 维护单发射前端、5 条深度-8 命令 FIFO 与 `16×4-bit` 事件记分牌，联立 `l1_model.py`（4-BG×4-Bank 分段常速率仲裁）与 `axi_model.py`（4KB 边界 + 16-beat 拆包与 Outstanding 窗口）执行事件跳跃积分；`calibration.py` 检验跨 SKU 守恒不变量与 `< 15%` RTL 误差门禁。
- **下游三类量化交付（`CA_OUT`）**：输出结构化 `CaSimResult`（总周期、物理耗时、分管道忙碌、有效 `MFU` 与七大瓶颈分类）、Chrome/Perfetto 5 管道并发可视化 `trace.json`，以及驱动架构/编译器优化派单（`OPT-I2-01..06`）的 `CalibrationReport`。

---

### 1.2 输入输出契约与隔离边界

**表 1-1：`CA Model` 精确输入/输出接口契约与不变量总表**

| 方向 | 接口实体 | 来源 / 消费方 | 精确形态与必须满足的契约不变量 |
| :---: | :--- | :---: | :--- |
| **输入 1** | `.npub` 或原始指令流 | `3.2` 编译器 `npuc` / 微基准 | `.npub` 须通过 128B Header 与 Payload 双 CRC32 校验（调用 `npub_format.unpack_npub`）；原始指令流字节长度须为 `8` 的整数倍且以 `HALT` 收尾 |
| **输入 2** | `SkuHardwareConfig` | `npu_sku_params.py` (SSOT) | Layer-1 硬件不变量：100% 从冻结 SSOT 派生（`M0=16, K0=8, N0=16`、`phys_k0 ∈ {8, 4, 2}`、`l1_kb`、`axi_data_bits`、`axi_outstanding`、`freq_mhz`），零手抄魔数 |
| **输入 3** | `MicroarchTimingProfile` | `sku_config.py` 四套预设 | Layer-2 微架构时序画像：显式封装流水级数、FIFO 深度、AXI 读写延迟、DDR 带宽上限与 Iter-1 串行/全流水模式开关 |
| **输入 4** | `WorkloadMeta`（可选） | CLI `--effective-macs` / API | 提供未补齐的真实算法乘加数 `effective_macs`、8 槽 `ext_base_addrs` 物理对齐偏移与动态循环标量初值 `initial_sregs` |
| **输入 5** | `RtlPerfSnapshot`（可选） | `4.1/4.4` Verilator 或 KV260 | 硬件实测 PMU 快照：`total_cycles`（64-bit `CSU_PERF_CYCLE_LO/HI`）与 5 元组 `pipe_busy`（`CSU_PERF_PIPE_BUSY0..4`） |
| **输出 1** | `CaSimResult` | 算法用户 / `3.2b` / `1.4` | 含 `total_cycles`、`wall_time_us`、`pipe_busy[0..4]`、分管道 `PipeMetrics`、`L1Metrics`、`AxiMetrics`、`mfu_hw_peak / mfu_effective` 与 `BottleneckClass` |
| **输出 2** | Chrome Trace JSON | `--trace-out` / Perfetto UI | 标准 `traceEvents` JSON（`pid=0`，`tid=1..5` 对应 `TMA_LD, TMA_ST, MXU, PPU, VEC`），可视化每条指令的起止拍与同步气泡 |
| **输出 3** | `CalibrationReport` | `1.4` 准出审计 / `5.1` 红队 | 计算总周期相对误差 `abs(ca - rtl) / rtl < 0.15` 准出判定、5 管道归一化误差 `pipe_norm_errors` 及偏差根因诊断 `diagnosis_notes` |

**职责防越位红线（Explicit Non-Goals）**：
- **不替代功能验证**：不校验矩阵乘与量化的数值精度（归属 `4.1 PV Model` 与 `4.2/4.3 QA`）；但对一切违反 ISA 编码契约的非法保留位、越界 L1/ACC 地址、信号量溢出与跨管道死锁，必须 100% 抛出与硬件 `CSU_IRQ_BITS` 一一对应的异常；
- **不篡改上游指令流**：只读消费 `.npub`，不做任何指令重排或 CSR 消重；
- **严禁按负载名硬编码修正系数**：所有时序行为只能由物理微架构参数与指令流共同决定，绝不允许在代码内出现 `if model_name == "mlp_xxx"` 之类的作弊分支。

---

### 1.3 源码结构与核心数据结构

`verif/ca_model/` 下全部 11 个 Python 模块（10 个实现/门面模块 + 1 个纯标准库单元测试集）职责正交、单向依赖：

**表 1-2：`verif/ca_model/` 模块职责与核心数据结构语义总表**

| 源码文件 | 核心类 / 数据结构 | 关键字段与物理语义 | 核心不变量 |
| :--- | :--- | :--- | :--- |
| `sku_config.py` | `SkuHardwareConfig` | `sku_name, m0(16), k0(8), n0(16), phys_k0, freq_mhz, macs_per_core, l1_kb, vec_lanes, axi_data_bits, axi_num_ports, axi_outstanding` | `k0 % phys_k0 == 0`；派生属性 `k_fold_factor = k0 // phys_k0`、`l1_max_lines = l1_kb*1024//32`、`axi_beat_bytes = axi_data_bits//8` |
| `sku_config.py` | `MicroarchTimingProfile` | 前端（`pipe_fifo_depth=8`, `ifetch_cold_start_cycles`）、`MXU`（`mxu_fill/drain/pipe_drain(3)/acc_flush/acc_preload`, `mxu_serial_acc_preload`）、`PPU`、`VEC`、`TMA/AXI`、`L1` 仲裁模式 | 冻结不可变 `dataclass(frozen=True)`；`mxu_pipe_drain_cycles` 与 `ppu_pipe_stages` 默认值直接引用 `sw/common/hw_cost_primitives.py`；内置四套确定性预设 |
| `decoder.py` | `DecodedInsn` | `pc, raw_u64, mnemonic, class_id, opcode, pipe_name, flags, dst, src0, src1, imm48` | 译码表直接反向索引 `npu_isa_v1.INSTRUCTIONS`；非零 `rsvd(0)` 或越权写 `G0` 当拍抛 `CaIllegalInsnError` |
| `l1_model.py` | `L1AccessProfile` / `L1Metrics` | 单指令 `read_lines, write_lines, bank_hits[16], bank_rate[16]`；全局 `bank_access_counts[16], bg_access_counts[4], conflict_rate` | `len(bank_hits) == 16`；当管道仅在等待 AXI `BRESP`（`rem_work <= 1e-9`）时立即退出 L1 争用集合 |
| `axi_model.py` | `AxiBurst` / `AxiMetrics` | 单笔突发 `(addr, nbytes, beats)`；全局 `read/write/ifetch_bytes, boundary_4kb_splits, peak_rd/wr_outstanding, achieved_total_bw_gbps` | 每笔突发严格满足 `1 <= beats <= 16` 且 `(addr >> 12) == ((addr + nbytes - 1) >> 12)`（零跨 4KB 越界） |
| `engine.py` | `PipeMetrics` / `CaSimResult` | 每管道 `busy_cycles, wait_event_stall_cycles, l1_conflict_stall_cycles, axi_stall_cycles`；全局 `total_cycles, pipe_busy[5], mfu_hw_peak, mfu_effective, bottleneck_class` | `pipe_busy[p]` 严格对齐 RTL `CSU_PERF_PIPE_BUSY[p]`（含 L1/AXI 停顿，不含队头 `WAIT_EVENT` 阻塞拍） |
| `roofline.py` | `RooflineResult` / `compute_roofline()` | `sku_name, op_kind, shape, dtype, total_ops, total_bytes, arithmetic_intensity, compute_bound_cycles, memory_bound_cycles, roofline_cycles, bound_type` | 对齐 `docs/architecture_rationale_4t_20t.md` §4.1 有效片外带宽（4T `32 GB/s` 拐点 `128 Ops/B`、20T `100 GB/s` 拐点 `~205 Ops/B`），输出 `pct_of_roofline()` 标尺 |
| `calibration.py` | `RtlPerfSnapshot` / `CalibrationReport` | `ca_total_cycles, rtl_total_cycles, total_cycle_rel_error, passed_15pct_gate, pipe_norm_errors[5], diagnosis_notes` | `passed_15pct_gate == (total_cycle_rel_error < 0.15 and ca.phys_k0 == rtl.phys_k0)` |
| `__init__.py` / `npu_ca_model.py` / `cli.py` | `CaModel` 门面与 CLI 入口 | `from_sku()`, `simulate_npub()`, `simulate_cmd_bytes()`, `compare_dual_config()`, `calibrate_against_rtl()`, `export_chrome_trace()` | `compare_dual_config` 自动核验 `K0=8` 与 `K0=2` 间的 8 项二进制守恒与单调缩放不变量 |

**表 1-3：四大标准硬件 SKU（Layer-1 SSOT）与四套微架构时序预设（Layer-2）组合矩阵**

| 配置层级 | 名称标识 | 核心硬件 / 时序特征参数 | 典型工程用途 |
| :---: | :--- | :--- | :--- |
| **Layer-1 SKU** | **`GEN1_4T`**（默认） | 单核 `16×8×16`（`PHYS_K0=8`, `F_K=1`），`2,048 MAC @ 1000 MHz`（4 TOPS），`256 KB L1`，`2×256-bit AXI`（`Outst=16`） | Gen-1 4T 量产 ASIC 目标规格性能评估与 Verilator `K0=8` 校准 |
| **Layer-1 SKU** | **`KV260_ITER1_K2`** | 单核 `16×2×16`（`PHYS_K0=2`, `F_K=4`），`512 MAC @ 100 MHz`，`256 KB L1`，`1×128-bit AXI`（`Outst=8`，单口物理带宽上限 **`1.6 GB/s`**） | Iter-1 AMD Kria KV260 首次上板冒烟规格与 Verilator `K0=2` 双配置校准 |
| **Layer-1 SKU** | **`KV260_ITER3A_K4`** | 单核 `16×4×16`（`PHYS_K0=4`, `F_K=2`），`1,024 MAC @ 200 MHz`，`256 KB L1`，`2×128-bit AXI`（`Outst=16`，双口物理带宽上限 **`6.4 GB/s`**） | Iter-3A KV260 时序收敛终验规格（单核 0.41 TOPS 完整配置双口 HP0+HP1） |
| **Layer-1 SKU** | **`GEN2_20T`** | 4 核集群（单核 `PHYS_K0=8`, `2,048 MAC @ 1250 MHz`），每核 `512 KB L1` + `32-lane VEC` + `2 MB Shared L2` | Gen-2 20 TOPS 演进规格单核切片容量与算力上限评估 |
| **Layer-2 Preset** | **`verilator`**（默认） | `PRESET_ITER1_VERILATOR`：全流水目标（`PPU 1 cyc/row`、`16-deep Outst`）、理想低延迟虚拟 DDR（`rd=8, wr=6 cyc`），单口 AXI | 评估微架构全流水目标上线，与 `rtl_cal` 对比量化当前 RTL 待挖掘潜能 |
| **Layer-2 Preset** | **`rtl_cal`** | `PRESET_ITER1_RTL_CALIBRATED`：1:1 映射 Iter-1 RTL 真实状态机拍数（`ifetch=9`、单在途 TMA、`PPU 4/6 cyc/row`、`IBUF_A` 快慢门限） | 与 Iter-1 Verilator RTL 对拍校准及复现当前 RTL 周期行为 |
| **Layer-2 Preset** | **`asic`** | `PRESET_ASIC_GEN1_4T`：真实 64-bit LPDDR5-5500 延迟与带宽封顶（`rd=100 cyc, wr=40 cyc, eff_bw=32.0 GB/s`），双口 256b + `p1_full` 23 条指令 | 无板早期面向 4T ASIC 真实片外 DRAM 延迟/带宽墙的算法选型与 Shape 调优 |
| **Layer-2 Preset** | **`kv260`** | `PRESET_KV260_BOARD`：ZynqMP `S_AXI_HP0_FPD` DDR4 实板延迟（`rd=20 cyc` 即 200 ns @ 100 MHz, `wr=12 cyc`）；`axi_ddr_eff_bw_gbps=10.0 GB/s` 仅为 PS DDRC 宽松上限，**仿真实际吞吐由每口 `16 B/cyc` AXI 节拍率封顶**（真实物理端口带宽上限：`KV260_ITER1_K2` `1×128b @ 100 MHz` = **`1.6 GB/s`**，`KV260_ITER3A_K4` `2×128b @ 200 MHz` = **`6.4 GB/s`**） | 无板早期预估模型在 Kria KV260 开发板上的真实端到端微秒级耗时 |

---

## 2. CA Model CLI 使用指南

### 2.1 无板早期评估三步工作流

在尚未拿到流片样片或尚未采购 KV260 FPGA 开发板的早期算法设计阶段，算法工程师与系统架构师只需一台安装了 Python 3（无需 GPU、无需 Vivado 或 Verilator）的开发机，即可按以下三步完成真实模型级性能评估：

1. **第 1 步（编译生成 `.npub`）**：调用编译器 CLI `python3 -m sw.compiler.cli compile model.onnx -o model.npub --report-json compile_rpt.json`，完成算子融合、量化、两级分块与 64-bit 指令打包；
2. **第 2 步（多 SKU 周期仿真与双配置对比）**：调用 `python3 -m verif.ca_model.cli --npub model.npub --sku <SKU> --preset <PRESET>`，毫秒级获取目标硬件上的总周期、物理耗时（$\mu\text{s}$）、5 管道忙碌分布、有效 `MFU%`、L1 Bank 冲突率与瓶颈归因；
3. **第 3 步（时间轴可视化与 Shape 优化）**：附加 `--trace-out trace.json`，在浏览器打开 `https://ui.perfetto.dev` 或 `chrome://tracing` 拖入该文件，直观检视 5 条硬件管道的并发重叠度与 `WAIT_EVENT` 同步气泡，据此调整模型通道对齐度或 Tiling 形态。

---

### 2.2 CLI 命令行参数速查

以下参数表 100% 对应 [`verif/ca_model/cli.py`](cli.py) 真实实现：

**表 2-1：`python3 -m verif.ca_model.cli` 命令行选项完整参考表**

| 参数开关 | 是否必选 | 默认值 | 取值类型 / 可选集 | 精确功能语义 |
| :--- | :---: | :---: | :--- | :--- |
| **`--npub <PATH>`** | 二选一必选 | — | `.npub` 文件路径 | 输入编译器产出的标准 `.npub` 二进制包（自动校验双 CRC32 并提取 `CmdStream`） |
| **`--cmd-bin <PATH>`** | 二选一必选 | — | `.bin` 文件路径 | 输入裸 64-bit Little-Endian 机器码字节流（适用于单算子微基准或手写汇编片段评估） |
| **`--sku <NAME>`** | 可选 | `GEN1_4T` | `GEN1_4T` / `KV260_ITER1_K2` / `KV260_ITER3A_K4` / `GEN2_20T` | 选择 `arch/configs/npu_sku_params.jsonc` 中注册的目标硬件规格（在非 `--dual-config` 模式下生效） |
| **`--preset <NAME>`** | 可选 | `verilator` | `asic` / `kv260` / `rtl_cal` / `verilator` | 选择表 1-3 中的 Layer-2 微架构与片外 DDR 时序预设（无板评估真实芯片推荐 `asic`，对拍当前 Iter-1 RTL 选 `rtl_cal`，预估 KV260 实板选 `kv260`） |
| **`--dual-config`** | 可选 | `False` | 布尔标志（无参数值） | 对同一份输入同时运行 `GEN1_4T (PHYS_K0=8)` 与 `KV260_ITER1_K2 (PHYS_K0=2)`，校验 8 项跨配置守恒不变量（不通过返回退出码 `1`）并输出双端完整报告与周期缩放比 |
| **`--effective-macs <N>`** | 可选 | `None` | 正整数 | 传入模型未补齐前的真实算法乘加总数（如 $\sum M \cdot K \cdot N$），用于计算剥离尾块 Padding 虚高后的真实有效算力利用率 `mfu_effective` |
| **`--trace-out <PATH>`** | 可选 | `None` | `.json` 输出路径 | 开启指令级时间轴追踪并导出 Chrome Tracing / Perfetto 兼容 JSON 文件（单配置模式下生效） |
| **`--rtl-json <PATH>`** | 可选 | `None` | `.json` 输入路径 | 传入硬件/Verilator 实测 PMU JSON（含 `total_cycles` 与 `pipe_busy` 5 元组），追加输出 `calibration` 误差报告；若总周期误差 $\ge 15\%$ 则进程返回非零退出码 `1` |

---

### 2.3 多 SKU 评估命令与输出示例

以 Iter-1 标准 2 层残差 MLP（输入 `X[16, 64]`，两层权重 `[64, 64]`，维度 `(M, K, N) = (16, 64, 64)`，两层真实算法乘加数 $2 \times 16 \times 64 \times 64 = 131,072$）编译出的 `mlp_16x64x64_res.npub` 为例，在无板环境下对比 4T 量产目标与两档 KV260 折叠配置并导出可视化轨迹：

```bash
python3 -m verif.ca_model.cli --npub mlp_16x64x64_res.npub --sku GEN1_4T --preset asic --effective-macs 131072 --trace-out mlp_4t_trace.json
python3 -m verif.ca_model.cli --npub mlp_16x64x64_res.npub --sku KV260_ITER1_K2  --preset kv260     --effective-macs 131072
python3 -m verif.ca_model.cli --npub mlp_16x64x64_res.npub --sku KV260_ITER3A_K4 --preset verilator --effective-macs 131072
python3 -m verif.ca_model.cli --npub mlp_16x64x64_res.npub --preset rtl_cal --effective-macs 131072 --dual-config
python3 -m verif.ca_model.roofline --sku GEN1_4T --op gemm_int8 --shape 64,192,192 --dtype INT8 --measured-cycles 2534
```

标准输出返回顶层键为 `"simulation"`（附加 `--rtl-json` 时含 `"calibration"`，`--dual-config` 时含 `"GEN1_4T"`、`"KV260_ITER1_K2"` 与 `"checks"`）的结构化 JSON。下表汇总上述命令在三档硬件 SKU 上实测输出的真实 JSON 字段值：

**表 2-2：`mlp_16x64x64_res.npub`（67 条指令，`131,072` MACs）在三档 SKU 下的 CLI 真实输出对照表**

| JSON 输出路径 (`simulation.*`) | `GEN1_4T` (`--preset rtl_cal`) | `GEN1_4T` (`--preset asic`) | `KV260_ITER3A_K4` (`--preset verilator`) | `KV260_ITER1_K2` (`--preset kv260`) |
| :--- | :---: | :---: | :---: | :---: |
| `phys_k0` / `k_fold_factor` / `freq_mhz` | `8` / `1` / `1000 MHz` | `8` / `1` / `1000 MHz` | `4` / `2` / `200 MHz` | `2` / `4` / `100 MHz` |
| `total_cycles` / `wall_time_us` | **`1,698 cyc`** / `1.698 us` | **`1,627 cyc`** / `1.627 us` | **`1,012 cyc`** / `5.060 us` | **`1,166 cyc`** / `11.660 us` |
| `pipe_busy` `[LD, ST, MXU, PPU, VEC]` | `[1064, 179, 174, 706, 0]` | `[1362, 72, 162, 166, 0]` | `[809, 70, 178, 166, 0]` | `[917, 76, 306, 166, 0]` |
| `mfu_hw_peak` / `mfu_effective` | `3.77%` / `3.77%` | `3.93%` / `3.93%` | `12.65%` / `12.65%` | **`21.96%`** / **`21.96%`** |
| `l1.total_read_lines / write_lines / conflict_rate` | `608 / 416 / 0.00%` | `608 / 416 / 0.00%` | `608 / 416 / 0.00%` | `608 / 416 / 0.00%` |
| `axi.read_bytes / write_bytes` & `bottleneck_class` | `11264 / 1024` · `AXI_LATENCY_BOUND` | `11264 / 1024` · `AXI_LATENCY_BOUND` | `11264 / 1024` · `AXI_LATENCY_BOUND` | `11264 / 1024` · `AXI_LATENCY_BOUND` |

---

### 2.4 报告解读与常见排障

拿到 JSON 性能报告后，用户应按 **“先看 `bottleneck_class` 定主因 → 再对比 `mfu_hw_peak` 与 `mfu_effective` 查尾块损耗 → 最后看 `pipe_busy[0..4]` 与 `l1.conflict_rate` 定调优手段”** 的顺序诊断模型：

**表 2-3：`CA Model` 关键指标与七大瓶颈分类的解读及算法/架构调优指南**

| 报告字段 / 瓶颈枚举 | 诊断判据与物理含义 | 面向算法工程师与编译器用户的具体优化动作 |
| :--- | :--- | :--- |
| **`mfu_effective < mfu_hw_peak`** | 如非对齐模型 `mlp_13x48x48_tail`（`M=13`）：硬件补齐到 `M_t=16` 执行 `hw_macs=73,728`，但有效算力 `effective_macs=59,904`，`mfu_hw=8.45%` 跌至 `mfu_eff=6.87%`（白损 **18.75%** 阵列功） | **消除非对齐尾块**：在不影响模型精度的前提下，将推理 Batch/Token 数 $M$ 与输出通道数 $N$ 取为 **`16` 的整数倍**，内积维 $K$ 取为 **`8`（理想 `64`）的整数倍** |
| **`AXI_LATENCY_BOUND`** | `TMA_LD/ST` 忙碌占比 $\ge 45\%$，但 `axi_bw_utilization < 50%`。常见于小尺寸层（如 `16×64×64`），每次搬运数据量过小，时间主要花在 DDR 首拍往返延迟与单笔突发握手上 | **增大单次激活复用度（提高算术强度）**：增大 Batch/序列块 $M$（如从 `16` 增至 `64`~`128`）以复用同一块权重 `B`，或检查是否可通过层间融合激活片上 **L1 Cascading**（省去中间激活落 DDR） |
| **`AXI_BW_BOUND`** | `TMA_LD/ST` 忙碌占比 $\ge 45\%$ 且 `axi_bw_utilization >= 50%`，外部 DRAM 数据管道已吃满（如大矩阵 `M=1` GEMV 权重流） | **压缩访存字节**：在 Iter-2B 启用 `W4A8` 4-bit 分组权重量化将权重带宽需求砍半，或检查 `axi.boundary_4kb_splits` 是否因外部基址未 64B/4KB 对齐导致突发碎片化 |
| **`COMPUTE_BOUND`** | `MXU` 忙碌占比 $\ge 45\%$ 且居 5 管道之首（如 `mlp_64x192x192_res` 在 `KV260_ITER1_K2` 上 `MFU_eff` 达 `32.14%`），硬件处于高算力产出理想区 | 若此时 `mxu_active_efficiency` 偏低（如 `< 50%`），说明宏块内积深度 $K_t$ 过小（$k_t \cdot F_K < 16$ 或 $35$ 拍），卡在后台 `ACC_BANK` 刷写/排空预载下限；应优先保持单块 $K_t \in [64, 128]$（即 $k_t \in [8, 16]$） |
| **`PPU_VEC_BOUND`** | `PPU` 或 `VEC` 利用率 $\ge 45\%$ 且高于 `MXU/TMA`（如通道极浅但后处理/逐元素算子极密的轻量网络） | 将独立的 `Add / Relu / Clamp` 合入 `MatMul` 走 `PPU_STORE` 随路硬件融合，避免单独启动 `VEC` 管道往返读写 L1 |
| **`L1_CONFLICT_BOUND`** | `l1.total_conflict_stall_cycles / total_cycles > 10%`：多条并发管道在同一时间窗集中撞击相同的物理 L1 SRAM Bank | 检查自定义微核或地址分配器是否违背了 `BG0=A, BG1=B, BG2=Out, BG3=Aux` 块分区隔离法则，或 `pp_xor` 双缓冲掩码是否落入同一子 Bank |
| **`SYNC_BUBBLE_BOUND` / `FRONTEND_ISSUE_BOUND`** | 各管道利用率均 `< 45%`，大量时间耗在串行 `WAIT_EVENT` 空等或深度-8 Command FIFO 满反压 | 开启 `k_chunks >= 2` 的 Ping-Pong 双缓冲预取使 `TMA_LD` 与 `MXU` 重叠；搭配 `--trace-out` 在 Perfetto 中直接定位最宽的空白等待区间 |

**表 2-4：`CA Model CLI` 常见报错异常与用户现场排障表**

| 异常类名 | 对应硬件中断位 | 常见触发原因 | 排障方法 |
| :--- | :---: | :--- | :--- |
| `CaNpubFormatError` | Host 加载拦截 | 输入文件非 `.npub`（误把 `.onnx` 传给 `--npub`）、文件传输截断导致 CRC32 校验失败 | 先运行 `python3 -m sw.compiler.cli inspect <file.npub>` 确认双 CRC32 均为 `VALID` |
| `CaIllegalInsnError` | `ILLEGAL_INSN (bit 1)` | 使用 `--preset verilator/rtl_cal/kv260`（默认锁定 Iter-1 19 条 RTL 子集 `iter1_19`）评估了含 P2 扩展指令或 `FP16` 输出的指令流 | 若评估超前 P1 全集（23 条，含 `VEC_FMA/CAST/REDUCE/SFU`），切换 `--preset asic`（启用 `p1_full`） |
| `CaL1OobError` | `L1_OOB (bit 2)` | 指令流面向 `GEN2_20T`（`512 KB L1`）编译，却在 CLI 中用 `256 KB L1` 的 `--sku GEN1_4T` 评估导致行地址 `>= 8192` 越界 | 确保 `npuc compile --sku` 与 `verif.ca_model.cli --sku` 的 L1 容量档位匹配 |
| `CaEventOverflowError` / `CaDeadlockError` | `EVENT_OVF (bit 4)` / `WDT_TIMEOUT (bit 6)` | 手写 `--cmd-bin` 微基准中同一事件槽连续 `SET_EVENT` 超 15 次未消费，或 `WAIT_EVENT` 交叉互锁 | 检查 `SET_EVENT / WAIT_EVENT` 配对关系，或通过编译器 `verify_static_gates` 静态门禁先行校验 |

---

## 3. 事件驱动 5 管道周期引擎

### 3.1 建模目标与精确 I/O

> **设计要点（为什么不用逐拍模拟器，也不用静态 Roofline，而选“事件驱动分段跳跃引擎”？）**：
> 评估一条持续 `2,000` 拍的矩阵乘与一条持续 `1,665` 拍的 DMA 搬运并发运行需要多久，如果用传统逐拍模拟器（`clk++`），就像拿高速摄像机每秒拍 1,000 帧去记录一条畅通无阻的高速公路——中间 `1,664` 帧画面一模一样，纯属白白空转 Python 循环，跑一遍大模型得等上 4 个小时！反过来，如果只拿静态 Roofline 公式粗算 `总计算量 / 峰值算力`，又像只看高速限速牌却完全忽略收费站排队（`WAIT_EVENT` 同步气泡、深度-8 FIFO 满反压、16-Bank 撞车），误差动辄飙到 `30%–65%`。我方的**事件驱动离散时间轴**像精准盯住“每次车辆进出匝道的瞬间”：只要在相邻两个事件点之间，5 条管道谁在干活、谁占哪几个 Bank 都不变，就可以直接用闭式速率一步跳完上千拍，既保住动态并发精度（实测均值误差 **`3.08%`**），又把速度拉高 **`100×–1000×`**（单次 MLP 仅 `< 3 ms`）。

```mermaid
flowchart LR
    subgraph SLOW["逐拍仿真 O(总周期数)"]
        S1["clk++ 空转数千次\n每拍重扫 5 管 + 16 Bank"] --> S2["大模型耗时数小时\n易沦为第二套 Python RTL"]
    end

    subgraph FAST["我方事件驱动跳跃 O(指令数)"]
        F1["捕获活跃集变化瞬间\n发射 / 退休 / 事件唤醒"] --> F2["分段常速率一步积分\n直接跳至 t_next = min"]
        F2 --> F3["毫秒级出账 (< 3 ms)\n零离散化误差 + 满动态精度"]
    end
```

**图 3-1：传统逐拍仿真 $O(C_{\text{total}})$ vs. 我方事件驱动分段常速率跳跃引擎 $O(N_{\text{dyn\_insn}})$ 对比图**

上图直观点出两种仿真范式在复杂度与建模保真度上的差异：
- **`逐拍仿真`（`SLOW`）**：在无控制流变化的稳态区间重复做完全相同的按拍递减，速度随 `PHYS_K0` 折叠和模型深度线性恶化；
- **`我方事件驱动跳跃`（`FAST`）**：只在管道状态或并发资源集合发生变化的离散时刻触发计算，区间内以解析速率 $\rho_p$ 一次性积分跳跃，令 `KV260 (K0=2)` 与 `GEN1_4T (K0=8)` 耗时完全一致且不丢失任何动态停顿效应。

- **子问题目标**：选定 `CA Model` 的底层仿真引擎范式与参数化架构，使其在 **纯 Python 3 标准库（0 C++ 编译依赖、0 第三方包）** 约束下，既能对单算子与整网 `.npub` 实现 **`< 15%`（实测均值 `3.08%`）** 的跨 SKU 周期精度，又能保持 **毫秒级（Iter-1 MLP `< 5 ms`，千万拍视觉整网 `~1 s`）** 的极速吞吐。
- **精确 I/O**：输入硬件规格 `SkuHardwareConfig`、时序配置 `MicroarchTimingProfile` 与解码指令序列 `List[DecodedInsn]`；输出全局结束周期及逐管道忙碌/停顿细目账本。

---

### 3.2 业界周期建模流派对比

**表 3-1：业界 AI 加速器与处理器性能建模四大技术路线横向对比**

| 技术流派 | 业界代表系统 | 核心建模机理 | 突出优势 | 在我方 4T/20T NPU 场景下的真实短板 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 全系统逐拍（Tick-by-Tick）微架构仿真** | **gem5 / SST / SystemC TLM-CA** | 维护全局时钟 `clk++`，每拍依次遍历取指、译码、全部执行单元、16 个 SRAM Bank 与总线端口的握手寄存器 | 理论上可逼近 `1%–5%` 拍级精度，能复现极细微的单拍握手抖动 | **纯 Python 速度灾难 + 维护重税**：复杂度 $O(C_{\text{total}} \times 21)$；纯 Python 约 `100K ticks/s`，跑 1,000 万拍 YOLOv8s 需 `~100 s`，跑 15 亿拍 Qwen-3B 需 **`> 4 小时`**，且极易写成“第二套充满 Bug 的 Python RTL” |
| **2. 静态多面体与解析 Roofline 估算** | **Timeloop + Accelergy / MAESTRO** | 将循环嵌套视作静态稳态数据流，用 `max(计算总拍, 访存总字节 / 峰值带宽)` 闭式求和 | 亚毫秒级极速，适合早期宏观 MAC/SRAM 配比探索（我方 Iter-0 已采用其思想定型规格） | **指令级动态盲区（误差高达 `30%–65%`）**：完全看不见指令流中的 `WAIT_EVENT` 同步气泡、深度-8 Command FIFO 满反压、首尾 Prologue/Epilogue 未掩盖延迟与 16-Bank 并发地址碰撞，必败 `< 15%` 门禁 |
| **3. 神经网络黑盒代价代理模型** | **Intel OpenVINO NPU (`VPUNN`)** | 在真实硅片或 RTL 上采集数万组算子 Tile 耗时样本，训练小型 MLP 神经网络预测单 Tile 周期 | 推理速度快，能隐式拟合难以写清解析式的复杂商业硬件黑盒效应 | **冷启动鸡生蛋死锁 + 零白盒可解释性**：RTL 尚未写出或新增 `KV260_ITER3A_K4` 折叠 SKU 时无训练数据可用；当预测偏差超标时无法给出物理根因，更存在分布外 Shape 泛化失真风险 |
| **4. 领域专用多管道解析模拟器** | **Arm Ethos-U `Vela` Performance Estimator** | 针对自家白盒 DMA + MAC + Elementwise 并发管道建立块级重叠周期公式 | 速度快、零训练依赖、与编译器代价模型天然同源 | Vela 面向粗粒度宏算子命令流设计，缺乏对我方 **细粒度 64-bit 正交指令流（含 4 级硬件循环、`@AGU pp_xor`、16 槽 4-bit 任意管道交叉信号量与 16-Bank 动态仲裁）** 的通用状态机追踪能力 |

---

### 3.3 离散时间轴与两层参数解耦

综合表 3-1 的量化对比，我方确立 **“事件驱动 5 管道离散时间轴 + 分段常速率 L1 资源仲裁 + 两层（Layer-1 SSOT / Layer-2 Profile）参数化配置”** 架构，三本定量核算算清如下：

1. **速度定量核算（复杂度从 $O(C_{\text{total}})$ 降至 $O(N_{\text{dyn\_insn}})$，提速 `100×–1000×`）**：
   以 `KV260_ITER1_K2`（溯源 `npu_sku_params.jsonc`：`phys_k0 = 2` $\implies F_K = 4$，`axi_data_bits = 128` $\implies 16\text{ B/cyc}$）为例：执行一条 `(64, 256, 64)` 的 `MXU_GEMM`（微块 `(4, 32, 4)`，3 级 `mac_pe` 完整配置方程 $4 + 32\times 4 + 15\times 128 + 16 + 3 + 2 = \mathbf{2,073}$ 拍）并与一条 `16 KB` `TMA_LOAD_2D`（`1,024` 拍 128b 传输 + Iter-1 串行 `512` 行写 L1 与突发握手共 **`1,665` 拍**，对应标定锚点 `ubench_tma_ld_16KB`）并发重叠期间，核内没有任何控制流改变或新管道启停。逐拍仿真器要空转 2,073 次 Python 循环做完全重复的加法；而我方离散事件引擎直接求得下一最近完成事件时刻 $t_{\text{next}} = t_{\text{now}} + 1665$，**一步跳过 1,665 拍**，并在 $t+1665$ 改变并发集合后再一步跳完剩余 `408` 拍！因此仿真耗时只取决于**动态执行的指令条数**，与单条指令跨越几百拍还是几万拍完全解耦，`PHYS_K0=2`（周期放大 4 倍）与 `PHYS_K0=8` 的 Python 仿真耗时完全相同（单次 2-Layer MLP 实测 **`< 3 ms`**）。
2. **精度定量核算（分段常速率积分零离散化误差）**：
   只要把系统状态变化点（① 前端发射下一条指令；② 任一活跃管道完成工作量且满足 AXI 返回下界；③ `HALT` 后在途 AXI `BRESP` 全部排空）全部捕获为离散事件，那么在**任意两个相邻事件时刻 $[t_{\text{now}}, t_{\text{next}})$ 之间，5 条管道的活跃集合 $S_{\text{active}}$ 与各自的 L1 16-Bank 访问率向量严格恒定**。此时 L1 Crossbar 的有效推进速率 $\rho_p \in (0, 1]$ 在该区间内是解析常数，一步积分 $\Delta W_p = \rho_p \cdot (t_{\text{next}} - t_{\text{now}})$ 与逐拍累加在数学上等价，同时完整保留了 FIFO 满反压、`WAIT_EVENT` 队头阻塞与 Bank 冲突降速三大动态效应。
3. **跨环境与跨 SKU 零篡改迁移定量核算（Layer-1 vs Layer-2 正交分离）**：
   将冻结芯片规格（`SkuHardwareConfig`：只从 `npu_sku_params.py` 机械读取 `phys_k0, axi_data_bits, l1_kb, freq_mhz`）与微架构/外部环境时序画像（`MicroarchTimingProfile`：隔离 Verilator 零延迟虚拟内存 vs 真实 LPDDR5 100 拍延迟 vs Iter-1 单在途 FSM）分层解耦，使得切换 4 款 SKU 与 4 套环境预设时，**核心引擎 `engine.py` 0 行分支特判**。

---

### 3.4 跳跃积分机制与算例

在 `engine.py` 中，所有内部时刻采用高精度浮点时间轴 `t_now: float`（防连续分式速率 $\rho_p = 1/3$ 等截断累积舍入漂移），最终在 `HALT` 排空时刻执行 `math.ceil(t_now) + prof.halt_drain_overhead` 收口为精确整数拍。

> **离散事件跳跃小算例**：
> 设在 $t = 20.0$ 拍时，前端已完成派单并执行 `HALT`：此时 `Pipe 0 (TMA_LD)` 启动搬入 Pong 块（标称工作量 $W_0 = 400$ 拍，访问 `BG2` Banks `8..11`，AXI 最小结束时刻 $t_{\text{axi},0} = 410.0$），同时 `Pipe 2 (MXU)` 启动计算 Ping 块（标称工作量 $W_2 = 300$ 拍，访问 `BG0/BG1` Banks `0..7`）。
> - **第 1 跳（$t = 20.0 \to 320.0$）**：两管道物理 Bank 集合不交，L1 仲裁算出 $\rho_0 = 1.0, \rho_2 = 1.0$；候选完成时刻为 `Pipe 0` 的 $\max(20 + 400/1, 410) = 420.0$ 与 `Pipe 2` 的 $20 + 300/1 = 320.0$。引擎取最小值一步跳至 $t_{\text{next}} = 320.0$（$\Delta t = 300$）：`pipe_busy[0] += 300`（剩余工作量 $W_0 = 100$），`pipe_busy[2] += 300`（$W_2 = 0$，`Pipe 2` 退休）。
> - **第 2 跳（$t = 320.0 \to 420.0$）**：仅 `Pipe 0` 活跃，$\rho_0 = 1.0$，一步跳至 $t_{\text{next}} = \max(320 + 100/1, 410) = 420.0$（$\Delta t = 100$）：`pipe_busy[0] += 100`，`Pipe 0` 退休；全管道排空，加上 `halt_drain_overhead = 1` 得总周期 `421` 拍。全程仅 **2 次循环迭代** 即精确算出重叠总周期 `421` 与分管道忙碌 `(400, 0, 300, 0, 0)`！

---

## 4. 前端、循环与事件门控建模

### 4.1 建模目标与精确 I/O

> **设计要点（为什么 `CA Model` 宁可自己维护一套轻量控制状态机，也绝不直接调用 `PV Model` 录一份指令 Trace？）**：
> 要算清一条 `.npub` 指令流在芯片里跑多少拍，其实**根本不需要知道矩阵里每个数算出来是 `37` 还是 `-12`**——真正决定时间轴的，只有控制流怎么跳（4 级循环与 `@AGU` 乒乓地址）、各管道私有深度-8 FIFO 什么时候塞满反压，以及 `16` 个事件令牌什么时候放行 `WAIT_EVENT`。如果图省事让 `PV Model` 先跑完整个神经网络再录一份离线指令流喂给 `CA Model`，一方面每次测性能都得白做几千万次无用的矩阵乘加，另一方面离线平坦轨迹彻底抹掉了“前端被 `WAIT_EVENT(PIPE_ISSUE)` 动态卡住”与“FIFO 满反压”的真实时序耦合，更违背了架构模型与功能模型物理隔离的防同源共错红线。

- **子问题目标**：在不依赖 `PV Model` 的前提下，完整复刻 `Core Frontend` 的按序单发射（1 insn/cycle）、Doorbell 硬件状态清零、64 槽 48-bit Shadow CSR 按值快照、4 级零气泡硬件循环、8 槽 `@AGU0..7` 自动步进与 `pp_xor` 乒乓异或、5 管道深度-8 FIFO 满停顿以及 `16×4-bit` 计数事件记分牌的跨管道唤醒与死锁拦截。
- **精确 I/O**：输入 `List[DecodedInsn]` 与初始 `WorkloadMeta`（含 `ext_base_addrs[0..7]` 与 `initial_sregs`）；在离散时间推进中实时驱动 5 条管道 `fifo[0..4]`、`active[0..4]` 与 `evt_cnt[0..15]` 的状态演化。

---

### 4.2 业界控制流同步建模对比

**表 4-1：控制流与跨管道事件同步建模三类方案对比**

| 方案路线 | 核心做法 | 优点 | 致命缺陷或选型结论 |
| :--- | :--- | :--- | :--- |
| **路线 A：挂载功能模拟器执行回调（Trace-Driven Wrapper）** | 先跑一遍 `PV Model` 录下展开后的平坦指令 Trace，再喂给后端时序模拟器 | 省去在 `CA Model` 中写 Loop 和 `@AGU` 栈 | **违反物理隔离 + 漏测前端动态阻塞 + 极慢**：若 `PV` 译码有误则同源漏检；且平坦离线 Trace 丢失了 `WAIT_EVENT(PIPE_ISSUE=7)` 动态卡住取指的时序耦合，每次还得陪跑完整 INT8 矩阵乘 |
| **路线 B：静态平均摊销公式** | 不模拟 FIFO 队列，直接对循环次数做乘法累加 | 代码不到百行 | **无法发现死锁与 FIFO 反压**：当编译器连续发射 >8 条同管道指令撑满深度-8 FIFO，或事件令牌漏发死锁时，静态乘法完全失察 |
| **路线 C（我方选型）：独立轻量控制态镜像 + 在线 5-FIFO / 16-Event 离散状态机** | 直接在 `engine.py` 内维护 `PC / LoopStack[4] / AGU[8] / S[256] / ShadowCSR[64]` 与深度-8 按值快照 FIFO | **零张量开销、100% 物理隔离、毫秒级抓死锁与溢出** | 需严格对齐 RTL 的 Doorbell 复位初值与 Issue 拍快照语义（通过表 4-2 与单测 `TC-CA-UT-02..04` 锁死） |

---

### 4.3 三大硬件对齐契约

为保证前端时间轴与 `rtl/core_frontend/core_frontend.sv` 逐拍一致，状态机严格锚定以下三条微架构契约：

1. **Doorbell 启动复位契约**：每次仿真启动模拟一次 `CSU_DOORBELL` 触发，清零 `EVT[0..15] = 0`、`LoopStack = []`、`@AGU0..7 = 0` 及 5 条管道 `FIFO = []`；`G0`（`CSR_EXT_BASE_0..7`）装载 `WorkloadMeta.ext_base_addrs` 并跨任务保持；`G1..G6` Shadow CSR 全部清零，**唯一硬件例外是 `CSR_POSTOP_0..3 (0x0C..0x0F)` 复位为 `0x0000_007F_FF80`**（默认 `clamp_max = +127`、`clamp_min = -128`）。
2. **发射拍按值快照与 `@AGU` 透明解引用契约**：当一条执行指令在时刻 $t$ 从前端发射进入 `fifo[p]` 时，前端当拍将当前 `ShadowCSR` 复印进命令对象，并对所有操作数字段检查 `@AGU` 魔数区间（`(field >> 3) == 0x1DE0`，即 `0xEF00..0xEF07`），立即按值替换为 `eff_addr = base_acc ^ (pp_phase ? pp_xor : 0)`。后续前端执行 `CFG_SETI` 或 `LOOP_END` 步进 `@AGU`，绝不污染已在 FIFO 中排队的旧命令。
3. **PMU 忙碌拍记账对齐契约**：硬件 `CSU_PERF_PIPE_BUSY[p]` 仅在执行命令已从 `fifo[p]` 弹出成为 `active[p]` 期间累加（包含该命令遭遇的 L1 Bank 冲突降速拍与 AXI 突发等待拍），**绝不把队头停在 `WAIT_EVENT` 空等上游令牌的周期计入 `pipe_busy[p]`**（后者单独记入 `wait_event_stall_cycles` 供气泡诊断）。

---

### 4.4 五步状态机与双缓冲算例

```mermaid
stateDiagram-v2
    [*] --> ColdStart: "Doorbell 复位与 IFETCH 冷启动"
    ColdStart --> StepA_ZeroDelay: "进入当前时刻 t_now"
    StepA_ZeroDelay --> StepA_ZeroDelay: "零延迟不动点收敛 (退休/事件/派单)"
    StepA_ZeroDelay --> StepB_HaltCheck: "无更多零延迟状态跳变"
    StepB_HaltCheck --> [*]: "halted 且 5 管道与 BRESP 全排空"
    StepB_HaltCheck --> StepC_L1Arb: "仍有活跃管道或待发指令"
    StepC_L1Arb --> StepD_NextEvent: "按并发集求解 L1 速率 rho[0..4]"
    StepD_NextEvent --> DeadlockFault: "candidates 为空 -> 抛 CaDeadlockError"
    StepD_NextEvent --> StepE_Advance: "取最近事件 t_next = min(candidates)"
    StepE_Advance --> StepA_ZeroDelay: "积分 [t_now, t_next) 推进时间轴"
```

**图 4-1：五管道离散时间轴推进、分段常速率积分与死锁检测五步状态机**

图 4-1 各状态节点的精确推进规则说明如下：
- **`ColdStart`（门铃复位与取指冷启动）**：清零 `EVT[0..15]`、4 级循环栈、`@AGU0..7` 与 5 条管道 FIFO，将 `CSR_POSTOP_0..3` 复位为 `0x0000_007F_FF80`，并计算首笔 `IFETCH` 解锁 `PC = 0` 的初始时刻 `t_now`。
- **`StepA_ZeroDelay`（零延迟不动点收敛）**：在当前 `t_now` 反复扫描直至状态不再改变——① 已达完成时刻的 `active[p]` 退休；② 各管道 `fifo[p]` 队头依次弹出 `SET_EVENT (+1)`、消费满足条件的 `WAIT_EVENT (-1)` 或启动下一条执行命令；③ 若前端未被挂起且目标 FIFO 未满，按序单拍发射 1 条指令（`t_fe += 1`）。
- **`StepB_HaltCheck`（全局排空终止判定）**：当 `halted == True`、5 条管道 `active` 与 `fifo` 全空且 `t_now >= axi.all_drained_cycle`（在途 `BRESP` 收齐）时，以 `ceil(t_now) + halt_drain_overhead` 正常返回 `CaSimResult`。
- **`StepC_L1Arb` & `StepD_NextEvent`（仲裁与死锁判定）**：按当前并发活跃集求解 5 管道 L1 有效推进率 `rho[0..4]` 并收集下一最近事件候选集 `candidates`；若仍有管道被 `WAIT_EVENT` 阻塞而 `candidates` 为空，立即抛出 `CaDeadlockError`（对应硬件 `WDT_TIMEOUT`）。
- **`StepE_Advance`（分段常速率积分）**：一步跳至 `t_next = min(candidates)`，对每条活跃管道精确累加 `pipe_busy[p] += dt` 并扣减 `rem_work -= rho[p] * dt`。

单轮离散事件推进的核心骨架可精炼为以下 14 行逻辑：

```python
while True:
    # Step A: 在当前时刻 t_now 反复收敛所有零延迟转移（退休 -> SET/WAIT -> 启动 -> 前端单拍发射）
    converge_retire_events_and_frontend_issue(state, insns, sku, prof, t_now)
    # Step B: HALT 已发射、5 管道全空且 AXI 读写在途全部排空则正常收口
    if state.halted and state.all_pipes_idle() and t_now >= state.axi.all_drained_cycle - 1e-9:
        return build_result(state, math.ceil(t_now) + prof.halt_drain_overhead, sku, prof, meta)
    # Step C & D: 求解当前并发集下的 L1 推进率 rho[0..4] 与下一最近事件时刻 t_next
    rho = compute_l1_arb_rates(state.active, sku, prof)
    candidates = state.collect_next_event_times(t_now, rho)
    if not candidates:
        raise CaDeadlockError(int(t_now), state.blocked_pipes(), tuple(state.evt_cnt))
    # Step E: 在常速率区间 [t_now, t_next) 积分工作量与忙碌/冲突/AXI 停顿账本
    state.advance_interval(t_now, min(candidates), rho)
    t_now = min(candidates)
```

**表 4-2：10 条前端控制与同步指令（`ISSUE` 级）执行拍数、状态副作用与异常门控表**

| 指令助记符 | 前端发射耗时 | 硬件控制态与管道 FIFO 副作用 | 异常拦截触发条件（对应 `CSU_IRQ_BITS`） |
| :--- | :---: | :--- | :--- |
| **`NOP`** | `1 cyc` | `PC += 1`，无任何管道入队 | 低 54 位任一 `rsvd(0)` 非零 → `CaIllegalInsnError` |
| **`CFG_SETI`** | `1 cyc` | `ShadowCSR[csr_id] = imm48`；`PC += 1` | 写 `G0 (0x00..0x07)`、未定义槽或 `iter1_19` 模式下置位未实现特性（如 `scale_is_fp16=1`, `gran>=2`, `shift_amt>47`, `gemv_fold=1`, `sparse=1`）→ `CaIllegalInsnError` |
| **`MOVI`** | `1 cyc` | 写入 `S[dst & 0xFF]`（支持 32-bit 立即数或低 16 位加载） | 写只读槽 `S0..S3`、越出 `0xF000..0xF0FF` 或 `is_fp16_low=1 && src0!=0` → `CaIllegalInsnError` |
| **`AGU_INIT`** / **`AGU_STEP`** | 各 `1 cyc` | 初始化 `@AGU[0..7]` 的 `mode, base_acc, pp_xor, pp_phase=0, pp_lvl_mask, reset_on_exit` 及 4 级有符号步长 `step[0..3]` | 保留位非零 → `CaIllegalInsnError` |
| **`LOOP_BEGIN`** | `1 cyc` | 取静态 `DST` 或动态 `S[slot]` 为迭代数 `cnt`；**`cnt == 0` 时 0 额外气泡直接跳至 `PC + 1 + SRC0`**；`cnt > 0` 压入 4 级循环栈 | 嵌套深度 `> 4`、同级 `lvl` 重复激活或跳转偏移越界 → `CaLoopStackError` |
| **`LOOP_END`** | `1 cyc` | **0 气泡回跳**：`cnt > 1` 时 `cnt -= 1, PC = start_pc`，同拍对掩码选中的 AGU 执行 `base_acc += step[lvl]` 且翻转 `pp_phase ^= 1`；`cnt == 1` 退栈并按需复位 `reset_on_exit` 的 AGU | 空栈或栈顶 `lvl` 不匹配 → `CaLoopStackError` |
| **`SET_EVENT`** | `1 cyc`（满则停顿） | 作为 `SetMarker` 压入 `fifo[src_pipe]`；排至队头（前序同管道执行命令已退休）时对掩码各槽原子执行 `evt_cnt[i] += 1` | `src_pipe ∉ {0..4}` → `CaIllegalInsnError`；任一目标槽 `evt_cnt[i] == 15` 溢出 → `CaEventOverflowError` |
| **`WAIT_EVENT`** | `1 cyc`（满则停顿） | `dst_pipe ∈ {0..4}` 压入 `fifo[dst_pipe]`（队头阻塞绝不卡其他管道）；`dst_pipe == 7 (PIPE_ISSUE)` 直接挂起前端取指；满足全部 `evt_cnt[i] > 0` 时放行，若 `consume_en=1` 则原子 `-1` | `dst_pipe ∈ {5, 6}` → `CaIllegalInsnError`；循环互等无候选事件 → `CaDeadlockError` |
| **`HALT`** | `1 cyc` + 排空 | 置 `halted = True` 停止取指，锁存 `completion_code = DST`，等待 5 管道与 AXI `BRESP` 全部排空 | `FLAGS[5:1] != 0` → `CaIllegalInsnError` |

> **小算例 —— 2 轮硬件循环 + `@AGU` 乒乓异或 + 非阻塞派单时间轴**：
> 设 `t = 0` 时 `@AGU0` 已初始化为 `base_acc = 0x0000, pp_xor = 0x0400, pp_lvl_mask = 0b0001`（`pp_phase = 0`），接着执行 `LOOP_BEGIN(lvl=0, cnt=2)`（`t=0→1`），循环体内含 3 条指令：`TMA_LOAD_2D(dst=@AGU0, 耗时 50 拍)`、`SET_EVENT(src=TMA_LD, evt=0)`、`LOOP_END(lvl=0, agu_mask=1)`。
> - **第 1 轮（`pp_phase = 0`）**：`t=1` 前端解引用 `@AGU0 = 0x0000 ^ 0 = 0x0000`，将 `TMA_LOAD_2D(0x0000)` 推入 `fifo[0]` 并立即启动（预计 `t=51` 完成）；`t=2` 推入 `SET_EVENT(evt=0)` 排在 `fifo[0]` 队尾；`t=3` 执行 `LOOP_END`：`cnt` 从 `2` 减为 `1`，`PC` 零气泡回跳，**同拍 `@AGU0.pp_phase` 翻转为 `1`**！
> - **第 2 轮（`pp_phase = 1`）**：**在 `t=4` 拍（此时第 1 轮 `TMA_LOAD_2D` 才刚开始 3 拍！）**，前端早已非阻塞地发射第 2 轮 `TMA_LOAD_2D`——当拍解引用 `@AGU0 = 0x0000 ^ 0x0400 = 0x0400`（Pong 缓冲）压入 `fifo[0]` 排队；`t=5` 压入第 2 枚 `SET_EVENT(evt=0)`；`t=6` `LOOP_END` 退栈；`t=7` 发射 `HALT`。前端仅花 **8 拍** 即派完两轮全部控制流，随后事件引擎一步跳到 `t=51`（第 1 轮完成、`evt_cnt[0]=1`、第 2 轮 `0x0400` 无缝接棒）再跳到 `t=101`（第 2 轮完成、`evt_cnt[0]=2`），分毫不差！

---

## 5. L1 冲突、AXI4 与执行单元周期

### 5.1 建模目标与精确 I/O

> **设计要点（L1 冲突、AXI 拆包与小 K 块 `ACC` 卡口各自的物理真相是什么？）**：
> 1. **为什么 L1 冲突不能粗暴加个固定 `+5%` 经验惩罚？** 片上 256 KB L1 物理上是 4 组共 16 块单端口 SRAM（每块每拍只能进出 1 个人）。如果编译器把激活、权重、输出和偏置乖乖分开放进 `BG0..BG3` 四个独立院子，各管道互不打架，真实冲突就是 **`0.00%`**；反之若两个管道挤进同一块 Bank，速率就会当场腰斩成 `50%`。只有按真实 `block_bg` 地址建直方图，才能真正在仿真期帮编译器揪出地址撞车；
> 2. **为什么 AXI4 拆包必须扣除起始地址对齐偏移 `addr % beat_bytes`？** AXI 总线每笔突发最多 `16 beats` 且不能跨越 `4 KB` 物理页线。如果起始地址卡在半拍中间（如 32B 总线落在 `0x0010`），第一拍只能装一半有效数据，不扣偏移硬按 `16 × 32 = 512 B` 切块就会溢出成违法的 `17 beats`；
> 3. **为什么小 $K_t$ 宏块会撞上 `ACC_BANK` 墙导致算力骤降？** 脉动阵列算完一个 `16×16` 输出微块后，需要通过 512-bit 单端口把 1 KB 累加结果刷回 `ACC_BANK`（耗时固定 `16` 拍；若需累加旧值 `acc_en=1`，还需等 3 级 `mac_pe` 排空 `3` 拍刷完后再预载下一块 `16` 拍，单口总占 `35` 拍）。如果内积深度 $K_t$ 太浅，阵列几拍就算完了，只能干等单端口慢慢刷写和预载，所以必须写进闭式 `max(T_comp, 16/35)` 方程里才能算准小 K 块真实耗时。

```mermaid
flowchart LR
    CMD["发射态管道命令\n快照 CSR + 有效地址"] --> L1["l1_model.py\n4-BGx4-Bank 速率 rho"]
    CMD --> AXI["axi_model.py\n4KB 拆包 + Outst 堆"]
    CMD --> EQ["计算闭式方程\nMXU D_pipe=3 / PPU / VEC"]
    L1 --> ENG["engine.py 离散推进\n积分步进与停顿归因"]
    AXI --> ENG
    EQ --> ENG
```

**图 5-1：三大物理子模型（L1 仲裁 / AXI 滑动窗口 / 算术核闭式方程）耦合驱动离散引擎数据流图**

上图展示了每条进入执行态的管道命令如何经过三路物理定量解析并汇入引擎推进：
- **`l1_model.py`（片上存储争用）**：按真实 `block_bg` 地址生成 16-Bank 访问直方图，输出并发集合下的 Round-Robin 有效速率 `rho[0..4]`；
- **`axi_model.py`（片外访存边界）**：执行 4KB 页拆包与防 17-beat 偏移扣减，用最小堆滑动窗口算出该命令的 AXI 最早完成下界 `axi_min_end_cycle`；
- **`计算闭式方程`（算术微架构时序）**：结合 `PHYS_K0` 折叠因子、3 级 `mac_pe` 排空深度 $D_{\text{pipe}}=3$ 与单口 `ACC` `16/35` 拍下限给出标称工作量 `rem_work`，最终由 `engine.py` 统一积分并精确拆分 `busy / l1_conflict / axi_stall` 账本。

- **子问题目标**：对进入执行态的每条硬件管道命令，建立与 RTL 100% 同源的三大微架构定量模型：① **片上 `256/512 KB` 4-BG×4-Bank L1 周期级冲突仲裁模型**；② **双 256-bit / 单 128-bit AXI4 4KB 物理边界拆包与 Outstanding 滑动窗口带宽延迟模型**；③ **两级分块下的 `MXU`（含 `PHYS_K0` 折叠、3 级 `mac_pe` 排空深度 $D_{\text{pipe}}=3$ 与双 Bank `ACC` `16/35` 拍读写下限）、`PPU`、`VEC` 闭式执行周期方程**。
- **精确 I/O**：输入单条执行命令的快照 CSR、操作数地址、当前 `SkuHardwareConfig` 与 `MicroarchTimingProfile`；输出该命令的标称工作量 `rem_work = D_base`、16-Bank 访问速率向量 `bank_rate[0..15]`、AXI 完成下界 `axi_min_end_cycle` 及并发仲裁速率 `rho[0..4]`。

---

### 5.2 业界存储与算子建模对比

**表 5-1：片上 SRAM Bank 冲突、片外 AXI 传输与计算单元周期建模方案对比**

| 子域 | 朴素粗略方案（淘汰） | 逐拍硬件重演方案（淘汰） | 我方白盒分段解析模型（采纳） |
| :--- | :--- | :--- | :--- |
| **L1 16-Bank 冲突建模** | 固定加 `+5%` 经验冲突惩罚，完全不看实际 L1 地址（编译器把激活和权重塞进同一个 Bank 也发现不了） | 每拍模拟 5×16 Crossbar 请求与 Grant 握手（破坏离散事件跳跃，慢百倍） | **真实 `block_bg` 地址映射 + $O(1)$ 有界 2D 直方图 + 并发时间窗 Per-Bank Round-Robin 速率折算**（0% 冲突与 50% 撞车定量可辨） |
| **AXI4 突发与延迟建模** | `首拍延迟 + 总字节 / 理论带宽`（忽略 4KB 物理拆包、非对齐多拍膨胀与 `Outstanding` 深度限制） | 模拟 AXI 5 通道每拍 `VALID/READY` 信号 | **精确 4KB + 防 17-beat 突发拆包器 + 最小堆 `inflight_done`（深度 $O_{\max}=16/8$）Little's Law 滑动窗口** |
| **`MXU` 矩阵乘周期建模** | 只算 `MAC 总数 / 峰值 MAC`（漏掉 `K_t` 较小时后台单口 `ACC_BANK` `16/35` 拍刷写/排空预载卡口，小 K 块误差超 `100%`！） | 逐拍推进脉动阵列每行寄存器 | **两级分块闭式方程**：显式纳入 `PHYS_K0` 折叠因子 $F_K$、3 级 `mac_pe` 排空深度 $D_{\text{pipe}}=3$、`PREG + aux_reg` 与后台 512b `ACC_BANK` `16/35` 拍下限及 2KB `IBUF_A` 快慢门限 |

---

### 5.3 三大硬件微架构对齐点

1. **为什么必须精确建模块分区 `block_bg` 地址映射？** 硬件 `l1_xbar.sv` 采用高两位选 Bank Group（`BG = line_addr[L1_ADDR_W-1 : L1_ADDR_W-2]`，256 KB 下 `L1_ADDR_W=13`，即每组 64 KB = `2,048 Lines`）、低两位做组内 4-Bank 交织（`bank_in_bg = line_addr[1:0]`，物理 `bank_id = (BG << 2) | bank_in_bg`）。当 `3.2b` 编译器将 `A`、`B`、`Out`、`Bias/Res` 分别放入 `BG0..BG3` 时，`MXU` 读 `BG0+BG1`（`8 Lines/cyc = 256 B/cyc`）与 `PPU` 写 `BG2` / 读 `BG3` 命中的物理 Bank 集合两两不交，`CA Model` 必须精确给出 **`0.00%` 冲突**；反之若两管道并发访问同一 Bank，`CA Model` 必须如实将速率压至 $\rho_p = 0.5$。
2. **为什么 AXI4 拆包必须扣减非对齐起始偏移 `addr % beat_bytes`？** AXI4 协议规定单笔 INCR 突发不得跨越 `4 KB (0x1000)` 物理页边界，且本芯片 `tma_top.sv` 限制单笔最大 `16 beats`（`AxLEN <= 15`）。若起始物理地址非 Beat 对齐（如 `256-bit = 32B/beat` 下 `addr = 0x0010`，待传 `512 B`），首拍仅能携带 `16 B` 有效载荷；若朴素按 `chunk = 512 B` 切分，总拍数会变成 $\lceil (16 + 512)/32 \rceil = \mathbf{17\text{ beats}}$，直接违反 AXI 上限！扣除 `addr_off = addr % beat_bytes` 令 `max_burst_bytes = 16 * beat_bytes - addr_off` 后，可从数学上严格保证任意对齐度下 `1 <= beats <= 16`。
3. **为什么需要“仅等 `BRESP` 退出 L1 争用”修正？** `TMA_STORE_2D` 在把数据从 L1 读入写缓冲并发往 AXI `W` 通道后，其 L1 读工作量 `rem_work` 已归零，剩余时间仅在等待外部 DDR 返回 `BRESP`；此时 `l1_model.py` 立即将其从 L1 争用集合剔除，避免对并发运行的下一块 `MXU/PPU` 施加虚假的 Bank 冲突停顿。

---

### 5.4 数学模型、周期方程与算例

#### 1. 4-BG×4-Bank L1 冲突直方图与分段常速率仲裁方程（`l1_model.py`）

对任意执行指令，先校验其全部 2D 访问区间落在合法 `[0, l1_max_lines)`（或 `TMA_LOAD_2D` 允许的 `LUT_SRAM [0xE000, 0xE07F]`、`MXU/PPU` 的 `ACC_BANK0 [0xC000, 0xC1FF]` / `ACC_BANK1 [0xC800, 0xC9FF]`，越界立即抛 `CaL1OobError`）。利用组内每连续 4 行均匀轮询当前 `BG` 4 个子 Bank 的模周期性，在 $O(1)$ 有界步数（`rows <= 64` 精确分块、`rows > 64` 等距周期采样）内统计出该命令在 16 个物理 Bank 上的访问次数 $H_{p, b}$，除以该命令标称周期 $D_{\text{base}, p}$ 得到单位标称拍的 Bank 需求率 $r_{p, b} = H_{p, b} / D_{\text{base}, p}$。

在并发活跃管道集合 $S_{\text{active}} = \{p \mid \text{active}[p] \ne \text{None} \land \text{rem\_work}_p > 10^{-9}\}$ 下，令单 Bank 聚合需求 $R_b = \sum_{p \in S_{\text{active}}} r_{p, b}$，单 Bank Group 聚合需求 $R_g = \sum_{k=0}^{3} R_{4g+k}$。在默认的硬件 **Per-Bank Round-Robin** 公平仲裁（单端口 SRAM 容量 `1.0 access/cyc`，每 BG 端口上限 $C_{\text{bg}} = 4.0$）下，管道 $p$ 的有效推进速率为：
$$\rho_p = \min\!\left(1.0,\; \min_{b:\, r_{p,b} > 0} \frac{1.0}{R_b},\; \min_{g:\, \sum_{k=0}^3 r_{p, 4g+k} > 0} \frac{C_{\text{bg}}}{R_g}\right) \in (0, 1]$$

> **L1 自冲突算例（对应单测 `TC-CA-UT-08`）**：执行 1D `TMA_COPY_L1` 搬运 `64` Lines（标称 $D_{\text{base}} = 2 + 64 = 66$ 拍）。
> - **跨 BG 零冲突**：`src = 0x0000 (BG0, Banks 0..3)` → `dst = 0x1000 (BG2, Banks 8..11)`，每个命中 Bank 仅读 16 次或写 16 次，$R_b = 16 / 66 < 1.0 \implies \rho = 1.0$，实耗 **`66` 拍**（冲突停顿 `0` 拍）；
> - **同 Bank 自碰撞**：`src = 0x0000 (BG0)` → `dst = 0x0040 (同属 BG0, Banks 0..3)`，单管道同拍既读又写同一组单端口 Bank（在连续流水中每拍对同组 4 个子 Bank 产生读+写双倍压力，组内单口容量被读写共享压至 $\rho \approx 0.508$），总周期自动拉长至 **`130` 拍**（精确记入 `64` 拍 `l1_conflict_stall`）！

#### 2. AXI4 4KB 拆包器与双 256b/128b Outstanding 滑动窗口模型（`axi_model.py`）

2D 外部传输（`rows, row_bytes, ext_stride_B`）在连续存储（`coalesce=True` 且 `rows==1` 或 `ext_stride_B == row_bytes`）时先合并为单一连续字节跨度，随后按以下 12 行确定性规则切分为合法的 `AxiBurst` 序列：

```python
for addr, rem in spans:
    while rem > 0:
        addr_off = addr % beat_bytes
        max_burst_bytes = max_beats * beat_bytes - addr_off  # P1-6(c): 严防非对齐跨拍产生 17-beat
        to_4kb = ((addr & ~0xFFF) + 0x1000) - addr           # 距下一个 4KB 物理页边界的剩余字节
        chunk = min(rem, max_burst_bytes, to_4kb)
        if chunk == to_4kb and rem > to_4kb and to_4kb < max_burst_bytes:
            split_4kb_cnt += 1
        beats = math.ceil((addr_off + chunk) / beat_bytes)   # 恒满足 1 <= beats <= 16
        bursts.append(AxiBurst(addr=addr, nbytes=chunk, beats=beats))
        addr, rem = addr + chunk, rem - chunk
```

设通道最大在途请求深度为 $O_{\max}$（`GEN1_4T`: `16`；`KV260_ITER1_K2`: `8`；Iter-1 串行 RTL 标定态 `override=1`），外部 DDR 有效带宽上限折算为每拍字节数 $B_{\text{ddr/cyc}} = (\text{eff\_bw\_gbps} \times 1000) / f_{\text{MHz}}$（理想虚拟口为 $+\infty$）。使用最小堆 `inflight_done` 维护当前在途突发的完成时刻，对第 $k$ 笔突发依次递推：
1. **地址请求发射时刻**：若堆内未完成笔数已达 $O_{\max}$，必须等待堆顶最早完成的一笔突发腾出槽位 $t_{\text{slot}}$，故 $t_{\text{req}, k} = \max(t_{\text{start}},\, t_{\text{req}, k-1} + 1,\, t_{\text{slot}})$；
2. **数据节拍持续时间**：同时受 AXI 数据位宽（`32B` 或 `16B`/beat）与外部 DDR 带宽上限约束，$D_{\text{beat}, k} = \max(\text{beats}_k,\, \text{nbytes}_k / B_{\text{ddr/cyc}})$；
3. **完成时刻**：读通道（`TMA_LOAD_2D / IFETCH`）首拍返回为 $t_{\text{first}, k} = \max(t_{\text{req}, k} + L_{\text{axi\_rd}},\, t_{\text{r\_free}})$，末拍完成并占用数据总线至 $t_{\text{done}, k} = t_{\text{first}, k} + D_{\text{beat}, k}$（外加 `tma_l1_tail_cycles` 末行落盘拍）；写通道（`TMA_STORE_2D`）数据发完为 $t_{\text{w\_last}, k} = \max(t_{\text{req}, k},\, t_{\text{w\_free}}) + D_{\text{beat}, k}$，再经 $L_{\text{axi\_wr\_bresp}}$ 拍收到 `BRESP` 完成。当 `eff_ports == 1`（Iter-1 单口全双工）时，`IFETCH` 与 `TMA_LD` 共享同一读通道状态机，`TMA_ST` 独占写通道；当 `eff_ports == 2`（4T ASIC 双 256-bit 口）时，双口聚合峰值带宽受 `LPDDR5 32 GB/s` 令牌桶封顶。

> **`TMA_LOAD_2D` 跨 SKU 总线带宽与拍数溯源小算例（锚定 `arch/configs/npu_sku_params.jsonc`）**：
> 考察连续搬入 `4,096 B` 的 6D 分形权重块 `W1[64, 64]`（`rows=32, row_bytes=128, ext_stride_B=128`，地址 4KB 对齐）：
> - **`GEN1_4T`（`axi_data_bits = 256` $\implies B_{\text{axi}} = 32\text{ B/cyc}$，`freq_mhz = 1000` $\implies$ 单口峰值 `32 GB/s`，`axi_outstanding = 16`）**：拆分为 $4096 / (16 \times 32) = 8$ 笔 `16-beat` 突发（$8 \le O_{\max}=16$，8 笔 `AR` 请求连续流水发射无槽位停顿）。在 `verilator` 预设（$L_{\text{rd}}=8$, `tail=1`）下耗时 $8 + 8\times 16 + 1 = \mathbf{137\text{ cyc}}$；在 `asic` 预设（LPDDR5 $L_{\text{rd}}=100$, `eff_bw=32 GB/s` $\implies B_{\text{ddr/cyc}}=32\text{ B/cyc}$）下耗时 $100 + 128 + 1 = \mathbf{229\text{ cyc}}$。
> - **`KV260_ITER1_K2`（`axi_data_bits = 128` $\implies B_{\text{axi}} = 16\text{ B/cyc}$，`freq_mhz = 100` $\implies$ 单口峰值 `1.6 GB/s`，`axi_outstanding = 8`）**：拆分为 $4096 / (16 \times 16) = 16$ 笔 `16-beat` 突发。在 `kv260` 实板预设（$L_{\text{rd}}=20$, `eff_bw=10 GB/s` $\implies B_{\text{ddr/cyc}}=100\text{ B/cyc} > 16\text{ B/cyc}$）下，8 深在途窗口传输容量 $8 \times 16 = 128\text{ cyc} > L_{\text{rd}}(20)$ 完全掩盖首笔之后的往返延迟，总耗时为 $20 + 16\times 16 + 1 = \mathbf{277\text{ cyc}}$。

#### 3. 两级分块下的 `MXU` + `PPU` + `VEC` 闭式执行周期方程（统一 `(M, K, N)`）

- **`MXU_GEMM`（`Pipe 2`，含 `PHYS_K0` 折叠、3 级 `mac_pe` 流水排空 $D_{\text{pipe}}=3$ 与 512b `ACC_BANK` 端口下限）**：
  1 条 `MXU_GEMM` 指令对应 1 个软件 L1 宏块 `(M_t, K_t, N_t)`，硬件内部自动拆解为 `(m_t, k_t, n_t) = (M_t/16, K_t/8, N_t/16)` 个 `16×8×16` 原子微块（由 `CSR_MXU_SHAPE` 寄存器位段 `[41:28]=m_t`、`[13:0]=k_t`、`[27:14]=n_t` 承载）。输出微块总数 $N_{\text{out}} = m_t \cdot n_t$（`gemv_fold=1` 时 $N_{\text{out}} = n_t, k_{\text{eff}} = \lceil k_t / 16 \rceil$，标准 GEMM 下 $k_{\text{eff}} = k_t$）。
  定义物理 $K$ 维时分折叠因子 $F_K = K_0 / \text{PHYS\_K0} = 8 / \text{PHYS\_K0}$（`GEN1_4T` 为 `1`、`KV260_ITER3A_K4` 为 `2`、`KV260_ITER1_K2` 为 `4`），全目标混合精度数据类型倍率 $D_{\text{type}}$（`INT8/UINT8/W4A8` 为 `1`，`FP16/BF16` 为 `2`；`Iter-1` 先实测闭环 `INT8` 路径，`Iter-2A` 增开 `UINT8`，`Iter-2B` 补齐 `W4A8` 与 `FP16/BF16`）。3 级标准 DSP48E2/ASIC `mac_pe`（`Stage 1 AREG/BREG → Stage 2 MREG → Stage 3 PREG`）保持 **稳态吞吐 `1 step/cycle`**，单个 `16×16` 输出微块的阵列乘加耗时仍为 $T_{\text{comp}} = k_{\text{eff}} \cdot \max(F_K \cdot D_{\text{type}},\, C_{\text{l1\_feed}})$，但从末拍发射至 `PREG → aux_reg` 快照完毕启动 `ACC` 刷回新增精确排空深度 **$D_{\text{pipe}} = 3$ 拍**（`Stage 2 MREG` 1 拍 + `Stage 3 PREG` 1 拍 + `s3_done_q → aux_reg` 1 拍，对应 `MicroarchTimingProfile.mxu_pipe_drain_cycles = 3`）。
  阵列内部由 **`2×1 KB` 累加暂存双级缓冲**——即 `16×16` `mac_pe` `PREG`（`1 KB`）与独立 `aux_reg`（`1 KB`）——乒乓衔接单端口 **`512-bit (64 B/cyc)`** 的 `ACC_BANK` SRAM（刷写 `1,024 B` 固定 $T_{\text{flush}} = 1,024 / 64 = 16$ 拍，预载 $T_{\text{preload}} = 16$ 拍），上述流水排空常数 `MXU_PIPE_DRAIN_CYC = 3`、`PPU_PIPE_DRAIN_CYC = 3` 与 `VEC_LANE_WIDTH = 16` 均与 [`sw/common/hw_cost_primitives.py`](../../sw/common/hw_cost_primitives.py) 保持唯一真源同步：
  - **当 `acc_en = 0`**：借助 `last_k_can_fire` 在 `flush_row_q >= 12` 提前 `3` 拍放行下一微块末拍，**全部中间微块交接严格维持 `16` 拍（零额外每块气泡）**，全命令仅在最末尾增加 **$+D_{\text{pipe}} = +3$ 拍**；
  - **当 `acc_en = 1`**：单口 `ACC_BANK` 须等待 `D_pipe (3) + 16 = 19` 拍排空刷回完毕方可执行下一微块 `16` 拍预载，故后台单口下限由 `32` 拍升至 **`32 + D_pipe = 35` 拍**：
  $$T_{\text{acc\_rw}} = \begin{cases} 32 + D_{\text{pipe}} = 35, & \text{acc\_en} = 1 \\ 16, & \text{acc\_en} = 0 \end{cases},\qquad T_{\text{start}} = \max\!\big(L_{\text{fill}}(4) + L_{\text{w4}},\, (\text{acc\_en} ? 16 : 0)\big)$$
  由此导出与 3 级 `mac_pe` RTL 100% 对齐的全流水闭式周期方程：
  $$D_{\text{MXU\_GEMM}}(0) = T_{\text{start}}(0) + T_{\text{comp}} + (N_{\text{out}} - 1)\cdot \max\!\big(T_{\text{comp}},\, 16\big) + 16 + D_{\text{pipe}}(3) + L_{\text{drain}}(2)$$
  $$D_{\text{MXU\_GEMM}}(1) = T_{\text{start}}(1) + T_{\text{comp}} + (N_{\text{out}} - 1)\cdot \max\!\big(T_{\text{comp}},\, 35\big) + 16 + D_{\text{pipe}}(3) + L_{\text{drain}}(2)$$
  *(注：在 `rtl_cal` 预设下，① 当单行激活跨度 $a_{\text{row\_lines}} > 4$ 即 $k_t > 16$ 超出 Iter-1 2KB `IBUF_A` 快模式容量时，自动切入每 4-`k_t` 块 18 拍的慢模式重载分支；② `mxu_serial_acc_preload = True` 精确反映 Iter-1 共用 `aux_reg` 时 `MXU_PRELOAD_ACC` 串行等待 `19` 拍刷回后再读 `17` 拍的真实 FSM 行为，精准复现 `rtl/mxu/mxu_top.sv` 实测拍数。)*

- **`PPU_STORE`（`Pipe 3`，片上随路重量化与混合精度融合后处理落点）**：
  矩阵乘累加出的 32-bit 内部和（`INT32` 或 `FP32`）从不直接写出 L1，而是在 `PPU_STORE` 流式通路内一次性完成 **“读 `ACC` (`512b = 16 elems/cyc`) → 加偏置 `Bias` → 定点重缩放 `(acc64 * scale_u16) >> shift` 或浮点缩放（RNE 舍入）→ 融合激活（`ReLU/SiLU` 等）→ 加残差（`INT8/UINT8/FP16/BF16`）→ 饱和钳位 → 打包写回 `L1`（全目标支持 `INT8 / UINT8 / FP16 / BF16` 出站类型；`Iter-1` 先落地 `INT8` 写回与定点缩放，`Iter-2A` 增开 `UINT8 + FP16` 出站，`Iter-2B` 补齐 `BF16` 与 `W4A8` 分组缩放）”**。预载开销包括 `bias_en=1` 时的 $L_{\text{bias}} = 2 n_t$ 行与 `Per-Channel (gran=1)` 时的 $L_{\text{qparam}} = 2 n_t$ 行（分别读取 `l1_scale_addr` 与 `l1_zp_addr`，**绝不特判 `l1_zp_addr == 0`**，因 `0x0000` 为合法 L1 首地址）。在完整配置 3 级流水目标下（`16 elems/cyc = 16 cyc/tile`）：
  $$D_{\text{PPU\_STORE}} = L_{\text{bias}} + L_{\text{qparam}} + (m_t \cdot n_t) \times \left\lceil \frac{256}{W_{\text{ppu}}} \right\rceil + L_{\text{ppu\_pipe}}(3)$$

- **`VEC / VEC_EXT`（`Pipe 4`，8 条 P1 混合精度向量与超越函数指令）**：
  全目标面向 `16-Lane INT8/UINT8/INT16/FP16/BF16` 与 `8-Lane INT32/FP32` SIMD（`Iter-1` 先验证 `INT8/INT32` 核心 4 条与 `p1_full` 8 条周期建模，`Iter-2A/2B` 增量接入 `UINT8/FP16/BF16/FP32` 及 `SFU` 实测标定）。读取 `CSR_VEC_SHAPE(rows, vec_len, row_stride_lines, row_bcast_en)`（当 `row_stride_lines == 0` 时自动按紧凑行宽 $\lceil \text{vec\_len} \cdot \text{elem\_B} / 32 \rceil$ 推导）；若所有操作数均位于标量寄存器 `S0..S255`（`0xF000..0xF0FF`），自动退化为 2 拍（`VEC_SFU` 3 拍）1-lane 标量运算，零 L1 访存。

**表 5-2：`MXU` 3 级 `mac_pe`（$D_{\text{pipe}}=3$）经典宏块手算标定锚点与 `VEC` 8 条指令周期汇总表**

| 指令 / 宏块 `(M_t, K_t, N_t)` | 微块 `(m_t, k_t, n_t)` & 模式 | `GEN1_4T (K0=8)` 周期 | `KV260_K2 (K0=2)` 周期 | 公式分解说明 |
| :--- | :--- | :---: | :---: | :--- |
| `MXU_GEMM (16, 8, 16)` | `(1, 1, 1)`, `acc_en=0` | **`26`** | **`29`** | $4 + 1\cdot F_K + 0 + 16 + 3 + 2$（极端单拍微块 `k_t=1` 验证末块排空 $D_{\text{pipe}}=3$） |
| `MXU_GEMM (16, 64, 16)` | `(1, 8, 1)`, `acc_en=0` | **`33`** | **`57`** | $4 + 8 F_K + 0 + 16 + 3 + 2$（单微块无连续 `ACC` 竞争，全命令 `+3` 拍） |
| `MXU_GEMM (64, 64, 64)` | `(4, 8, 4)`, `acc_en=0` | **`273`** | **`537`** | `K8`: $4+8+15\times\max(8,16)+21=273$（中间块 0 额外气泡）；`K2`: $4+32+15\times 32+21=537$ |
| `MXU_GEMM (64, 64, 64)` | `(4, 8, 4)`, `acc_en=1` | **`570`** | **`594`** | $16 + 8 F_K + 15\times\max(8 F_K, 35) + 21$（单口 `ACC` 须等 `3+16=19` 拍刷完才预载，每块 `+3` 拍） |
| `MXU_GEMM (64, 256, 64)` | `(4, 32, 4)`, `acc_en=0` | **`537`** | **`2,073`** | 深 $K$ 块跨过 `ACC` 端口下限（$32 > 16$），比值达 **`3.86×`**（渐近收敛于 `4.00×`） |
| `VEC_ADD/SUB/MUL/MAX` | $W_{\text{vec}} = 16$ (INT8/FP16) 或 $8$ (INT32) | $2 + \text{rows} \cdot \lceil \text{vec\_len} / W_{\text{vec}} \rceil$ | 同左（16-lane 不随 `PHYS_K0` 折叠） | 读 `SRC0` + 读 `SRC1`（非标量时）+ 写 `DST` |
| `VEC_FMA` / `VEC_CAST` | 3 级乘加 / 跨位宽取较宽类型节拍 | `FMA`: $3 + \text{rows}\cdot B_{\text{row}}$；`CAST`: $2 + \text{rows}\cdot B_{\text{row}}(\max\text{dt})$ | 同左（16-lane 完整配置） | `FMA` 含 `DST` 读改写（单拍行同 Bank 自动计入 R/W 争用） |
| `VEC_REDUCE` / `VEC_SFU` | 归约树 2 级 / SFU 8-lane PWL 插值 | `REDUCE`: $3 + \text{rows}\cdot B_{\text{row}} + \text{acc\_to\_dst}$；`SFU`: $3 + \text{rows}\lceil \text{len}/8 \rceil$ | 同左（8-lane SFU 完整配置） | `REDUCE` 写 `S4..S255` 时强制校验 `rows == 1`；`SFU` 查 `LUT_SRAM` 零占 L1 |

#### 4. 理论 Roofline 物理上限计算器（`roofline.py`）

为给 `3.2b` 编译器调度、`3.1` Tier-2 算子寻优与 `scripts/eval_kernel.py` 提供统一的物理极限标尺，`verif/ca_model/roofline.py` 直接读取 `arch/configs/npu_sku_params.jsonc` 中的 `num_cores`、`macs_per_core`、`vec_lanes`、`axi_data_bits`、`axi_num_ports` 与 `freq_mhz`，并结合 `docs/architecture_rationale_4t_20t.md` §4.1 的有效片外 DDR 带宽封顶（`GEN1_4T`: `32 GB/s → 32 B/cyc`，拐点 **`128 Ops/B`**；`GEN2_20T`: `100 GB/s → 80 B/cyc`，拐点 **`~205 Ops/B`**；`KV260_ITER1_K2`: `16 B/cyc`，拐点 `64 Ops/B`；`KV260_ITER3A_K4`: `32 B/cyc`，拐点 `64 Ops/B`）计算任意算子/形状的理论下界：
$$T_{\text{comp}} = \frac{\text{TotalOps}}{2 \cdot N_{\text{core}} \cdot \text{MAC}_{\text{core}} / D_{\text{type}}},\qquad T_{\text{mem}} = \frac{\text{TotalBytes}}{\min(B_{\text{axi\_ports}},\, B_{\text{ddr/cyc}})},\qquad T_{\text{roofline}} = \max(T_{\text{comp}},\, T_{\text{mem}})$$
并输出实测达成率 `pct_of_roofline = min(100%, T_roofline / T_measured × 100%)`（`W4A8` 严格按激活 `1 B` + 权重 `0.5 B` 计量字节，`FP16/BF16` 按 $D_{\text{type}}=2$ 折半矩阵吞吐）。

---

## 6. RTL 标定、误差预算与走查

### 6.1 标定目标与误差门禁

> **设计要点（为什么 `CA Model` 宁可保留 `3%` 实测误差，也绝不允许查表或加经验系数凑 `0%`？）**：
> 性能模型最大的忌讳不是“差了 3%”，而是**为了报表好看在代码里塞经验修补系数（Fudge Factor）或查表硬凑 `0%`**！打个比方：如果一台体重秤为了讨好用户，对张三自动减 2 斤、对李四自动加 3 斤，测完这俩人误差看似 `0%`，但换个没见过的王五站上去立马彻底失准，更可怕的是它掩盖了硬件真正的健康问题。我们坚持**两阶段盲测标定纪律**：先只用单管道隔离微基准对照 RTL 源码状态机锁死每一个物理参数（每个数字都能指到 `.sv` 代码的某一行状态机），随后**冻结全部参数一字不改**，去盲测从未见过的真实 `.onnx` 编译整网和 `K0=8 / K0=2` 双 SKU——残留的 `3.08%` 均值误差每一分都有确切物理来源（流式取指短暂抢道、跨管道同步打拍），既保证了跨新模型、新 SKU 的泛化预测力，更通过对比 `rtl_cal` 与 `verilator` 完整配置预设直接照出了当前 Iter-1 RTL `2.91×–3.85×` 的真实提速矿脉（驱动 `OPT-I2-01..06` 优化闭环）。

- **子问题目标**：建立一套防作弊、可证伪的 `CA vs. RTL` 科学标定流程，验证 `CA Model` 在未见过的真实 `.onnx → .npub` 编译产出的多尺寸网络及跨 SKU 双配置（`PHYS_K0=8` 与 `PHYS_K0=2`）上总周期误差全部 **`< 15%`**，并利用“实测 RTL vs 完整配置目标”的差值驱动下一代硬件与编译器 PPA 优化。
- **精确 I/O**：输入 `CaSimResult` 与 Verilator `SimBackend`（或 KV260 `LinuxUioBackend`）采集的 `RtlPerfSnapshot`；输出 `CalibrationReport`（含 `< 15%` 准出结论、5 管道误差分解与优化工单）。

---

### 6.2 业界模型校准方法对比

**表 6-1：架构性能模拟器 RTL 校准三类方法学对比**

| 方法学流派 | 具体操作方式 | 表面效果与隐患 | 我方裁决 |
| :--- | :--- | :--- | :--- |
| **1. 逐用例经验系数修补法（Per-Model Fudge Factor）** | 每跑一个新模型，看差多少百分比就在公式外乘一个 `0.92` 或加固定常数凑进 `<15%` | 已知测试集误差看似 `~0%`，但**严重过拟合**；换一个尾块 Shape 或切到 `KV260_K2` 立即崩盘，且掩盖了 RTL 真正的串行状态机瓶颈 | **严令禁止（红队审计一票否决）** |
| **2. 全局黑盒线性/非线性回归法** | 用最小二乘法对几十个总周期数据反向拟合各指令拍数权重 | 当多个管道并发重叠时存在严重多重共线性，拟合出的参数可能出现违背物理常识的负延迟 | **淘汰** |
| **3. 我方两阶段第一性原理盲测标定法** | **Stage A**：仅用单管道孤立微基准对照 `.sv` 源码 FSM 状态拍数锁定一份 `rtl_cal` 预设；**Stage B**：冻结全部参数，在真实编译 `.onnx → .npub` 整网与双配置上做 **0 改参盲测** | 每一个参数都在 RTL 源码中有确切物理状态机行号对应，盲测泛化能力强，且能直接量化 RTL 当前 FSM 与全流水目标间的真实差距 | **正式采纳（Iter-1 24/24 点一次盲测全过）** |

---

### 6.3 反过拟合纪律与误差拆解

在 Iter-1 `WP-18` 3 级 `mac_pe` 同步重标定中（详见 [`iter1_ca_calibration_report.md`](iter1_ca_calibration_report.md)），我们首先通过 7 组单管道合成微基准（× 双配置 = **14 点**）将 `PRESET_ITER1_RTL_CALIBRATED` 的微架构参数与 RTL 源码逐一锁定（`ifetch_cold_start=9`、`mxu_pipe_drain_cycles=3`、`mxu_serial_acc_preload=True`、`tma_ld` 单在途串行写 L1、`tma_st` 逐行 5/7 拍、`ppu` 逐行 4/6 拍、`vec` 逐拍块 6/4 拍、`mxu` 2KB `IBUF_A` `k_t<=16` 快慢门限），其中 `MXU 16×64×16`、`PPU 64×64`、`VEC 4×64`、`TMA_LD/ST 16KB` 全部实现 **`PIPE_BUSY` 0 拍误差**（总周期误差 `-0.06% ~ -1.92%`），附加 `acc_en=1` 原地累加微基准（`16×64×64`、`64×64×64`）亦达到 **`PIPE_BUSY[2]` 0 拍误差**（总周期 `-0.09% ~ -0.50%`）。

随后**冻结全部参数零改动**，对编译器从真实 `.onnx` 编译生成的 5 组不同形态 2-Layer INT8 MLP（× `GEN1_4T` 与 `KV260_ITER1_K2` 双配置 = **10 点**）执行端到端盲测：

**表 6-2：Iter-1 全量 24 点盲测校准汇总与残留误差物理预算拆解表（3 级 `mac_pe` 流水）**

| 负载类别 / 真实 `.onnx → .npub` 模型 | `(M, K, N)` 形态特征 | `GEN1_4T (K0=8)` RTL vs CA (误差) | `KV260_K2 (K0=2)` RTL vs CA (误差) | 实测 vs CA `K2/K8` 缩放比 | 瓶颈归因变化 (`K8 → K2`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **合成微基准套件（7 组 × 2 配置 = 14 点）** | 单管道孤立 `MXU / TMA / PPU / VEC` | **14 / 14 PASS**（`-0.08% ~ +5.70%`） | **14 / 14 PASS**（`-0.06% ~ -5.07%`） | 100% 吻合闭式方程 | 单管道基准锚点 |
| **`mlp_16x64x64_res`**（Iter-1 标准对齐锚点） | `(16, 64, 64)` + Residual | `1,799` vs `1,698` (**`-5.61%`**) | `2,296` vs `2,186` (**`-4.79%`**) | `1.276×` vs `1.287×` | `AXI_LATENCY` → `AXI_LATENCY` |
| **`mlp_13x48x48_tail`**（非 16 对齐尾块锚点） | `(13, 48, 48)` 补齐尾块 | `1,145` vs `1,041` (**`-9.08%`**) | `1,337` vs `1,256` (**`-6.06%`**) | `1.168×` vs `1.207×` | `AXI_LATENCY` → `AXI_LATENCY` |
| **`mlp_13x37x53_postrelu`**（三维全奇异尾块） | `(13, 37, 53)` + 独立 `VEC` ReLU | `1,239` vs `1,131` (**`-8.72%`**) | `1,547` vs `1,433` (**`-7.37%`**) | `1.249×` vs `1.267×` | `AXI_LATENCY` → `AXI_LATENCY` |
| **`mlp_32x128x128_res`**（中等规模多微块） | `(32, 128, 128)` + Residual | `6,391` vs `6,262` (**`-2.02%`**) | `9,204` vs `9,044` (**`-1.74%`**) | `1.440×` vs `1.444×` | `AXI_LATENCY` → `AXI_LATENCY` |
| **`mlp_64x192x192_res`**（大块跨 `IBUF_A` 门限，`n_chunks=4` 复用 `A` + 跨 Tile 乒乓） | `(64, 192, 192)` 多 Tile 乒乓流水 | `21,056` vs `20,206` (**`-4.04%`**) | `29,223` vs `28,673` (**`-1.88%`**) | `1.388×` vs `1.419×` | **`COMPUTE_BOUND` → `COMPUTE_BOUND`**（`MFU_eff` `11.40%` → `32.14%`） |
| **全量 24 / 24 校准总计（强制校验 `< 15%`）** | **通过率 `100% (24/24)`** | **全局平均绝对误差 = `3.08%`** | **最大绝对误差 = `9.08%`** | 缩放比最大偏差 `3.3%` | 精确捕获 `D_pipe=3`、`A` 复用与跨 Tile 乒乓 |

**残留 `-1.74% ~ -9.08%` 误差预算的三项物理归因（为何绝不强行打补丁抹平）**：
1. **中途流式 `IFETCH` 抢占共享 AXI 读通道（贡献 `-1.5% ~ -4.0%`）**：`CA Model` 在 `t=0` 统一建模指令预取冷启动，而 RTL `core_frontend` 在指令流超过首轮预取窗口时会在运行中途发起短突发 `IFETCH`（`arid[3]=0`），与 `TMA_LD`（`arid[3]=1`）短暂交错约 40–60 拍；
2. **跨管道 `SET_EVENT → WAIT_EVENT` 硬件触发器同步拍（小模型占 `-3.0% ~ -5.0%`，大模型稀释至 `< 0.5%`）**：RTL 信号量置位到下游管道 FSM 状态跳变存在 1–2 拍寄存器打拍延迟，在总周期仅 `1,145` 拍的极小尾块网络 `mlp_13x48x48_tail` 中累计约 50 拍（占 `~4.4%`），而在 `21,056` 拍网络中自然稀释至 `< 0.3%`；
3. **`MXU` 换行重叠与非 32B 对齐 `TMA_ST` 尾拍（贡献 `< 1.5%`）**：在 `GEN1_4T (K0=8)` 上，`mlp_16x64x64_res` 与 `mlp_13x48x48_tail` 的 **全 5 条管道 `PIPE_BUSY` 均实现 0 拍误差**，`mlp_64x192x192_res` 的 `TMA_ST` 维持 `5,656` 拍 **0 拍误差**、`PPU` 仅差 `6` 拍（`< 0.08%`）；在 `KV260_K2` 上，`mlp_64x192x192_res` 的 `n_tile=48 B` 在 128-bit 总线上只需 3 beats/row 而 CA 保守按 2×32B Line 估算（`TMA_ST` `6,680` vs `7,704` 拍），但在跨 Tile 乒乓重叠下被 `MXU/PPU` 掩盖，总周期仅差 `-1.88%`。

更重要的是，通过将同一份 `.npub` 在 `rtl_cal`（当前 Iter-1 实测 `1,799 ~ 21,056` 拍）与 `verilator`（4T 全流水目标 `619 ~ 5,476` 拍）下直接对比，`1.4` 定量揭示出当前 Iter-1 保守串行 FSM 尚有 **`2.91× ~ 3.85×` 的确定性提速空间**，据此跟踪 `OPT-I2-01..06` 六张量化优化工单（升级 16-deep `TMA_LD` 流水、3 级 `PPU` 1-cyc/row 流水、16-beat `TMA_ST` 与双缓冲 `IBUF_A`）。

**面向自动化算子寻优的三项进阶校准与建模纪律（Iter-2A 起生效）**：
1. **理论 Roofline 上限计算器（`verif/ca_model/roofline.py`）**：给定目标 SKU 与任意算子/形状，自动计算 Compute-Bound 与 Memory-Bound 理论极限拍数，并对外输出 `% of Roofline` 标尺，与 `ca_model` 实测拍数联合量化当前微核距物理极限的优化空间；
2. **共享底层原语延迟库对齐（`sw/common/hw_cost_primitives.py`）**：将单条硬件原语（`MXU / TMA / PPU / VEC`）基础耗时方程下沉为软件栈唯一真源，与 `ca_model` 保持同源参数加载，彻底消除编译器估算与周期模型的三轨漂移；
3. **收紧 `CA vs. RTL` 校准回归门槛**：从 Iter-2A 起，全算子集周期误差基线由 `< 15%` 收紧至 **`≤ 10%`**，稳态热点算子（`GEMM / Conv2D / FlashAttention`）收紧至 **`≤ 5%`**；凡 RTL 流水深度或访存仲裁变更，必须在同轮重新标定并通过误差门禁，防止自动寻优过拟合到失真模型。

---

### 6.4 端到端走查实例

以下对 `mlp_16x64x64_res.npub`（67 条指令，两层维度均为 `(M, K, N) = (16, 64, 64)`，中间激活 `H[16, 64]` 命中片上 **L1 Cascading** 驻留 `BG2 @ 0x1000` 零 DDR 往返）在 `CA Model` 内部的端到端走查与真实内存数据结构快照做完整串接：

```mermaid
flowchart LR
    subgraph TILE0["Layer 1: fc1 + Bias1 + ReLU (ACC0)"]
        LD0["Pipe 0: TMA_LD<br/>搬 X, W1, Aux 入 BG0/1/3"]
        MXU0["Pipe 2: MXU_GEMM<br/>算 (16,64,64) 写 ACC0"]
        PPU0["Pipe 3: PPU_STORE<br/>融合激活驻留 H@0x1000"]
    end

    subgraph TILE1["Layer 2: fc2 + Bias2 + ResAdd (ACC1)"]
        LD1["Pipe 0: TMA_LD<br/>等 EVT 7&8 搬 W2, Aux, X"]
        MXU1["Pipe 2: MXU_GEMM<br/>等 EVT 12 直读 H x W2"]
        PPU1["Pipe 3: PPU_STORE<br/>融合残差写 Y@0x1020"]
        ST1["Pipe 1: TMA_ST<br/>写 Y 回 DDR 并收齐 BRESP"]
    end

    LD0 --> MXU0 --> PPU0
    MXU0 -. "EVT 7 (释放 BG1)" .-> LD1
    PPU0 -. "EVT 8 (释放 BG3)" .-> LD1
    PPU0 ==>|"EVT 12 (L1 Cascading)"| MXU1
    LD1 --> MXU1 --> PPU1 --> ST1
```

**图 6-1：`mlp_16x64x64_res` 双层 L1 Cascading 常驻复用与五管道事件同步拓扑**

图 6-1 中两层融合分块的片上地址复用、跨块事件同步与 DDR 字节守恒审计如下：
- **Layer 1 执行与片上原位留驻（`TILE0`）**：`LD0` 将输入 `X[16,64]`（`1,024 B`）搬入 `0x0000 (BG0)`、分形权重 `W1[64,64]`（`4,096 B`）搬入 `0x0800 (BG1)`、`Bias1 (256 B) + Scale1 (128 B) + ZP1 (128 B)` 搬入 `0x1800 (BG3)`，合计读取 `5,632 B` 并置位 `EVT 0 & EVT 4`；`MXU0` 消费 `EVT 0` 算完写入 `ACC_BANK0 (0xC000)` 后发块内 `EVT 2` 及跨块 `EVT 7`（通知 Layer 2 可安全覆写 `BG1`）；`PPU0` 双等 `EVT 2 & 4` 将融合 ReLU 后的中间激活 `H[16,64]`（`1,024 B`）直接写入 `0x1000 (BG2)`，不发 `TMA_ST`，而是发出跨块 `EVT 8`（释放 `BG3`）与跨层级联 `EVT 12`。
- **Layer 2 片上级联直读与残差写回（`TILE1`）**：`LD1` 等齐 `EVT 7 & 8` 后复用 `0x0800 / 0x1800` 装入 `W2 (4,096 B)`、`Bias2+Scale2+ZP2 (512 B)` 与残差源 `X_res (1,024 B)`（同样合计 `5,632 B`）；`MXU1` 双等 `EVT 0 & 级联 EVT 12`，**直接从 `BG2 @ 0x1000` 读取常驻片上的 `H` 与 `BG1 @ 0x0800` 的 `W2` 相乘写入 `ACC_BANK1 (0xC800)`**；`PPU1` 融合残差写出 `Y[16,64]` 至 `0x1020 (BG2)`，最后由 `ST1` 将 `1,024 B` 输出写回 `EXT_BASE_5` 并收齐 `BRESP` 后 `HALT` 退休。
- **片上驻留复用（Stationary Reuse）字节账本核验**：得益于 `H[16, 64]` 常驻 `L1 BG2` 免除一写一读共 **`2,048 B`** DDR 流量，全网外部数据读取严格等于 $5,632 + 5,632 = \mathbf{11,264\text{ B}}$，外部数据写出严格等于 **`1,024 B`**，指令预取字节严格等于 $67 \times 8 = \mathbf{536\text{ B}}$，与表 2-2 CLI 实测输出逐字节 100% 吻合。

**端到端走查各子模块真实内存数据结构实例快照**：

1. **配置加载态（`sku_config.py`）**：
   - `SkuHardwareConfig(sku_name="GEN1_4T", m0=16, k0=8, n0=16, phys_k0=8, k_fold_factor=1, freq_mhz=1000, macs_per_core=2048, l1_kb=256, l1_max_lines=8192, axi_data_bits=256, axi_beat_bytes=32, axi_outstanding=16)`；
   - 对比 `KV260_ITER1_K2`：`phys_k0=2, k_fold_factor=4, freq_mhz=100, macs_per_core=512, axi_data_bits=128, axi_beat_bytes=16, axi_outstanding=8`。
2. **指令译码态（`decoder.py` · 以 Layer 2 级联 `MXU_GEMM` 为例）**：
   - `DecodedInsn(pc=47, raw_u64=0x6020_C800_1000_0800, mnemonic="MXU_GEMM", class_id=6, opcode=0, pipe_name="MXU", flags=0x20, dst=0xC800, src0=0x1000, src1=0x0800, imm48=0)`（其中 `dst=0xC800` 指向 `ACC_BANK1`，与 Layer 1 `ACC_BANK0=0xC000` 解耦；`src0=0x1000` 直指 `BG2` 片上级联激活 `H`）。
3. **L1 16-Bank 直方图与仲裁态（`l1_model.py` · 该条 `(16, 64, 64)` `MXU_GEMM`）**：
   - 微块网格 `(m_t, k_t, n_t) = (1, 8, 4)`（$N_{\text{out}} = 4$ 个输出微块）：读取 `H@0x1000 (BG2)` 共 `16 rows × 2 lines × 4 复用 = 128 lines`（均匀落入 `Banks 8..11` 各 `32` 次），读取分形权重 `W2@0x0800 (BG1)` 共 `8 × 4 × 4 = 128 lines`（均匀落入 `Banks 4..7` 各 `32` 次）；
   - 产出实例：`L1AccessProfile(read_lines=256, write_lines=0, bank_hits=(0,0,0,0, 32,32,32,32, 32,32,32,32, 0,0,0,0))`；即使此时 `TMA_LD` 或 `PPU` 并发访问 `BG0/BG3`，任意 Bank $R_b \le 1.0 \implies \rho_{\text{MXU}} = 1.0$（**`0.00%` 冲突**）。
4. **AXI4 拆包态（`axi_model.py` · 搬入 `4,096 B` 分形权重 `W1`）**：
   - `GEN1_4T`（`32 B/beat`, `max_beats=16` → 单笔最大 `512 B`）：产出 `8` 笔 `AxiBurst(addr=0x0000..0x0E00, nbytes=512, beats=16)`，`split_4kb_cnt = 0`；
   - `KV260_ITER1_K2`（`16 B/beat`, `max_beats=16` → 单笔最大 `256 B`）：产出 `16` 笔 `AxiBurst(nbytes=256, beats=16)`，总读取字节严格守恒为 `4,096 B`。
5. **仿真结果与 RTL 校准终态（`engine.py` → `calibration.py`，`rtl_cal` 预设）**：
   - `CaSimResult(sku_name="GEN1_4T", total_cycles=1698, wall_time_us=1.698, pipe_busy=(1064, 179, 174, 706, 0), hw_macs=131072, effective_macs=131072, mfu_effective=0.0377, bottleneck_class=BottleneckClass.AXI_LATENCY_BOUND)`；
   - 对拍 3 级 `mac_pe` Verilator 实测 `RtlPerfSnapshot(sku_name="GEN1_4T", phys_k0=8, total_cycles=1799, pipe_busy=(1064, 179, 174, 706, 0))` → 产出 **`CalibrationReport(total_cycle_rel_error=0.0561, passed_15pct_gate=True, pipe_norm_errors=(0.0, 0.0, 0.0, 0.0, 0.0))`**（全 5 条执行管道 `TMA_LD / TMA_ST / MXU / PPU / VEC` 实测与预测均实现 **0 拍误差**）。

---

### 6.5 单元测试与回归门禁

每次修改 `verif/ca_model/` 或上游 SSOT 后，必须执行 `python3 -m unittest discover -s verif/ca_model -p "test_*.py" -v` 确保全部 **19 项单测（解耦门禁 + `TC-CA-UT-01..17` + Wave 2B 24 点校准门禁）** 100% 通过：

**表 6-3：`verif/ca_model/test_ca_model.py` 全量 1-to-1 验证矩阵（19 项单测：解耦门禁 + `TC-CA-UT-01..17` + Wave 2B 校准门禁）**

| 用例编号 | 对应测试函数 | 覆盖维度与核心激励 / 负面注入点 | 硬断言通过标准 |
| :--- | :--- | :--- | :--- |
| **`TC-CA-DECOUPLE`** | `test_00_strict_decoupling_from_pv_model` | AST 扫描 `verif/ca_model/*.py` 全量导入语句，核验与 `verif.pv_model` 物理隔离 | 零 `pv_model` 导入引用 |
| **`TC-CA-UT-01`** | `test_tc_ca_ut_01_ssot_loading` | 从 SSOT 加载 4 款 SKU（`GEN1_4T`、`KV260_ITER1_K2`、`KV260_ITER3A_K4`、`GEN2_20T`）及 SHA-256 | 64 位 SHA-256 合法；`k_fold_factor`、`axi_beat_bytes`、`l1_max_lines`、`macs_per_core` 等派生参数精确一致 |
| **`TC-CA-UT-02`** | `test_tc_ca_ut_02_decoder_p0_4_and_p0_5_csr_reset` | 全 23 条 P1 指令译码；注入 13 类 `iter1_19` 非法变体（非零 `rsvd(0)`、写 `G0`/`S0`、未开放 CSR 位等）；跨两轮任务验 Doorbell 复位 | 23 条合法指令 100% 译出；13 类非法变体 100% 抛 `CaIllegalInsnError`；跨任务无 CSR 残留（`CSR_POSTOP` 复位 `0x0000_007F_FF80`，空 `PPU_STORE` 1 拍退休） |
| **`TC-CA-UT-03`** | `test_tc_ca_ut_03_hw_loops_and_agu_pingpong` | `cnt=0` 零次跳过、2×3 嵌套硬件循环、`@AGU` `pp_xor=0x1000` 乒乓异或与 `reset_on_exit`；注入 `>4` 级嵌套溢出 | `MXU_GEMM` 精确退休 6 次；`BG0` 与 `BG2` 均命中访问；5 级嵌套抛 `CaLoopStackError` |
| **`TC-CA-UT-04`** | `test_tc_ca_ut_04_events_overflow_and_deadlock` | `SET_EVENT → WAIT_EVENT(PIPE_ISSUE=7)` 前端挂起；连续 16 次 `SET_EVENT` 溢出；无生产者的 `WAIT_EVENT` 死锁 | 前端事件停顿 `> 20` 拍；第 16 次 `SET` 抛 `CaEventOverflowError`；死锁立即抛 `CaDeadlockError` |
| **`TC-CA-UT-05`** | `test_tc_ca_ut_05_mxu_p1_2_closed_form_and_phys_k0_folding` | `MXU` 3 级 `mac_pe`（$D_{\text{pipe}}=3$）6 组完整配置锚点（`26/29, 33/57, 150/174, 273/537, 570/594, 537/2073`）+ `rtl_cal` 串行预载 3 组锚点（`39/63, 188/284, 716/1100`） | `GEN1_4T (K0=8)` 与 `KV260_ITER1_K2 (K0=2)` `pipe_busy[MXU]` 逐拍匹配第五章闭式方程 |
| **`TC-CA-UT-06`** | `test_tc_ca_ut_06_ppu_store_bias_perch_res` | `PPU_STORE` 4×4 INT8 无偏置、带偏置、`Per-Channel (gran=1)` 且 `l1_zp_addr=0x0000` + `res_add=1` | `pipe_busy[PPU]` 精确等于 `259 / 267 / 275` 拍；`l1_zp_addr=0` 仍正常读入，总 L1 读行 `144` 行 |
| **`TC-CA-UT-07`** | `test_tc_ca_ut_07_axi_4kb_split_unaligned_cap_and_outstanding` | 跨 `4 KB` 边界拆包；非对齐 `addr=0x0010, len=512B` 防 17-beat 上限；高延迟下 `outstanding=1 vs 8 vs 16` Little's Law 缩放 | 4KB 边界拆为 2 笔合法突发；非对齐拆为 `496B (16b) + 16B (1b)` 且恒满足 `1 <= beats <= 16`；`o1 > 3×o8 >= o16` |
| **`TC-CA-UT-08`** | `test_tc_ca_ut_08_tma_copy_l1_disjoint_vs_same_bank_conflict` | `TMA_COPY_L1` 64 Lines：跨组 `BG0 → BG2`（`0x0000 → 0x1000`）vs 同组自碰撞（`0x0000 → 0x0041`） | 跨组精确 `66` 拍且 `0` 冲突；同组触发 `>50` 拍冲突停顿且 `pipe_busy[TMA_ST] > 120` 拍 |
| **`TC-CA-UT-09`** | `test_tc_ca_ut_09_vec_all_p1_vector_and_scalar` | 8 条 P1 `VEC_*`（`INT8/INT32` 向量、自动 `row_stride_lines=0`、`row_bcast=1`、1-lane 标量模式）；注入 `VEC_REDUCE` 写 `S4` 且 `rows=2` | `VEC_ADD(INT8/INT32)` 精确 `18 / 10` 拍；标量 `2` 拍且 `0` L1 访存；`FMA+CAST+REDUCE+SFU` 合计 `63` 拍；非法归约抛 `CaIllegalInsnError` |
| **`TC-CA-UT-10`** | `test_tc_ca_ut_10_l1_cross_pipe_isolation_vs_collision` | `MXU_GEMM (BG0+BG1)` 与 `TMA_LOAD_2D` 并发：隔离写 `BG2 (0x1000)` vs 碰撞写 `BG0 (0x0400)` | `bank_of` 映射至 `0/4/8/12`；隔离模式 `0` 冲突；碰撞模式冲突停顿 `> 0` 且总周期显著增加 |
| **`TC-CA-UT-11`** | `test_tc_ca_ut_11_pingpong_double_buffering_and_chrome_trace` | 6 块 Ping-Pong 双缓冲循环重叠 `TMA_LD` 与 `MXU`，开启 `record_trace=True` 并导出 Chrome Trace JSON | `total_cycles < 0.75 * sum(pipe_busy)`；导出的 `trace.json` 含合法 `traceEvents` 列表 |
| **`TC-CA-UT-12`** | `test_tc_ca_ut_12_command_fifo_full_backpressure` | 连续发射 16 条 `MXU_GEMM` 压测深度-8 管道 FIFO 满反压 | 16 条命令全部退休且 `pipe_busy[MXU] = 16 × 33`；精确触发 `frontend_fifo_stall_cycles > 0` |
| **`TC-CA-UT-13`** | `test_tc_ca_ut_13_dual_config_invariants_and_mlp_speed` | 2-Layer MLP `.npub` 调用 `compare_dual_config`（`GEN1_4T` vs `KV260_ITER1_K2`）并计时 | 8 项跨 SKU 守恒不变量 100% 通过；`K2` 总周期 `> K8`；`0` L1 冲突；纯 stdlib 耗时 `< 50 ms` |
| **`TC-CA-UT-14`** | `test_tc_ca_ut_14_zero_size_tail_padding_and_l1_oob` | `TMA_LOAD_2D` 零尺寸（`rows=0`）；非对齐尾块 `13×20×24` 有效 `MFU`；越界地址 `0x2000 / 0xD000` | 零尺寸 1 拍安全退休且读 `0 B`；`mfu_effective < mfu_hw_peak`；越界均抛 `CaL1OobError` |
| **`TC-CA-UT-15`** | `test_tc_ca_ut_15_npub_integration_and_crc_corruption` | `.npub` 解包仿真与原始 `cmd_bytes` 仿真对拍；篡改末字节破坏 CRC32 | `.npub` 与 `cmd_bytes` 的 `total_cycles`、`pipe_busy` 逐拍一致；CRC 损坏抛 `CaNpubFormatError` |
| **`TC-CA-UT-16`** | `test_tc_ca_ut_16_rtl_calibration_15pct_gate` | 构造 `8%` 误差与 `25%` 误差两组 `RtlPerfSnapshot` 校验 `calibrate_against_rtl` | `8%` 误差 `passed_15pct_gate == True`；`25%` 误差 `passed_15pct_gate == False` |
| **`TC-PERF-CAL-01..06`** | `test_tc_perf_cal_wave2b_real_onnx_rtl_calibration` | 5 组真实 `.onnx → .npub` 编译整网 × `GEN1_4T / KV260_ITER1_K2` 对拍锁定 Verilator 3 级 `mac_pe` RTL 快照 | 全部 10 组端到端盲测通过 `< 15%` 门禁且 `l1.total_conflict_stall_cycles == 0` |
| **`TC-CA-UT-17`** | `test_tc_ca_ut_17_roofline_and_hw_cost_primitives_parity` | 核验 `hw_cost_primitives.py` 常量与 `estimate_t_mxu` 同源一致；校验 `roofline.py` 多 SKU（`GEN1_4T`、`GEN2_20T`、`W4A8`、`FP16`）理论拐点 | 常量与 `T_mxu` 0 拍偏差；`GEN1_4T (128 Ops/B)`、`GEN2_20T (204.8 Ops/B)`、`W4A8`、`FP16 (2×)` Roofline 上限精确吻合 |

---

### 6.6 设计边界与已知局限

本节显式锁定 `Iter-1` 阶段 `CA Model` 的刻意取舍与演进边界：

**表 6-4：`CA Model` 当前阶段设计边界、已知局限与跨代演进路线表**

| 局限 / 取舍项 | 当前建模边界与量化影响 | 演进计划与触发条件 |
| :--- | :--- | :--- |
| **中途流式 `IFETCH` 仲裁简化** | `IFETCH` 统一在 `t=0` 扣减冷启动与字节账本，未逐拍模拟运行中途短突发 `IFETCH` 与 `TMA_LD` 抢占共享读口（小模型引入 `-1.5% ~ -4.0%` 偏差） | `Iter-2A` 若大指令流网络（YOLOv8s）显示 `IFETCH` 争用超 `3%`，可按 `InstBuf` 水位增补分段预取事件 |
| **`KV260_K2` 非 32B 对齐 `TMA_ST` 尾拍** | `tma_st_serial_per_line` 按整 32B L1 Line 折算，导致 `n_tile = 48 B`（128b 仅 3 beats）偏保守约 `+15%` `TMA_ST` 拍数（被 `COMPUTE_BOUND` 掩盖后整网仅差 `-1.88%`） | `OPT-I2-03` 落地 16-beat 长突发流式写出后该串行分支自然退役 |
| **单核切片优先于 4 核 `L2/NoC` 争用** | 当前 `GEN2_20T` 配置已支持 `512 KB L1`、`32-lane VEC` 与 `1250 MHz` 单核切片评估，尚未模拟 4 核共享 `2 MB L2` 命中率、权重广播 NoC 与 `BARRIER` 慢核长尾 | `Gen-2` 多核设计冻结后，在 `engine.py` 外层扩展 4 核并发调度器与 `Shared L2 / LPDDR5X` 仲裁器 |
| **一阶能耗模型尚未内嵌 CLI** | 当前 CLI 聚焦周期、带宽、L1 冲突与 `MFU`；系统功耗（`pJ/MAC + pJ/B_L1 + pJ/B_DDR + 静态泄漏`）目前在 `docs/architecture_rationale_4t_20t.md` 宏观核算 | `Iter-2A` 接入 28nm/KV260 实测功耗标定系数后，于 `CaSimResult` 扩展 `energy_uj / avg_power_w` 字段 |
| **`PRESET_KV260_BOARD` 的 `10.0 GB/s` PS DDRC 宽松上限** | `sku_config.py` 中 `axi_ddr_eff_bw_gbps = 10.0 GB/s` 仅为 ZynqMP PS 端 DDR4 控制器的宽松带宽上限，并非 PL 侧物理 AXI 端口峰值；仿真实际吞吐严格受每口 `16 B/cyc`（128-bit）AXI 节拍率约束，KV260 真实物理 AXI 端口带宽上限为 `KV260_ITER1_K2`（`1×128b @ 100 MHz`）= **`1.6 GB/s`**、`KV260_ITER3A_K4`（`2×128b @ 200 MHz`）= **`6.4 GB/s`** | `WP-17b / Iter-3A` 采集 KV260 实板 PS–PL 共享 DDR4 争用带宽后，按实测系数决定是否收紧该上界 |

**表 6-5：`HW→SW` 耦合等级与 `CA Model` 联动速查表（对齐 `docs/project_plan.md` 表 2-2）**

| 硬件微架构变更类别 | 耦合等级 | `verif/ca_model/` 与共享原语库联动范围 | 必跑回归门禁 |
| :--- | :---: | :--- | :--- |
| SKU 参数调整（`phys_k0`、`freq_mhz`、`l1_kb`、`axi_data_bits`、`num_cores`） | **`L0`** | `sku_config.py` 与 `roofline.py` 自动从 `npu_sku_params.jsonc` 派生，0 行引擎逻辑改动 | `test_ca_model.py` + `roofline` 拐点断言 |
| 执行单元流水排空或访存 FSM 变更（如 `D_pipe`、`PPU` 流水、`TMA` 突发、`IBUF_A` 门限） | **`L1`** | 同步更新 `sw/common/hw_cost_primitives.py`、`sku_config.py` 预设与 `engine.py` 方程，触发 `3.1` 标定缓存失效与 `4.3` 周期门限核验 | 24 点 RTL 重标定（全局 `≤10%`、热点 `≤5%`）+ `run_all_tests.py` |
| 新增 ISA 指令、CSR 位域或异常中断位（如 `W4A8`、`2:4` 稀疏、`Gen-2` `BARRIER`） | **`L2`** | 扩展 `decoder.py` 译码/门控、`engine.py` 周期方程、`p1_ca_model_lld.md` 与 `test_ca_model.py` | 全仓回归 `run_all_tests.py` + 第二层四向跨边界审计 |
