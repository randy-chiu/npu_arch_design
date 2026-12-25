# `1.4` 周期精确性能模型（`CA Model`）详细设计（LLD）

[TOC]

- **文档层级与状态**：Wave 3 L3 模块详细设计（`CA-LLD-P1-v2.0` · 第一性原理零包袱重构定稿，对齐 Wave 1–3 全硬件/软件冻结真源、`SW-ECO-01..03`、`OPT-I2-01..06` 及 3 级 `mac_pe` `D_pipe = 3` 重标定基线）
- **唯一主笔席位**：`1.4 PPA 量化守护者`（PPA Quantitative Guardian）
- **对应源码边界**：[`verif/ca_model/__init__.py`](__init__.py) · [`sku_config.py`](sku_config.py) · [`decoder.py`](decoder.py) · [`l1_model.py`](l1_model.py) · [`axi_model.py`](axi_model.py) · [`engine.py`](engine.py) · [`roofline.py`](roofline.py) · [`calibration.py`](calibration.py) · [`npu_ca_model.py`](npu_ca_model.py) · [`cli.py`](cli.py) · [`test_ca_model.py`](test_ca_model.py) · 共享原语库 [`sw/common/hw_cost_primitives.py`](../../sw/common/hw_cost_primitives.py)
- **上游冻结真源（SSOT）**：[`arch/configs/npu_isa_v1.jsonc`](../../arch/configs/npu_isa_v1.jsonc) · [`arch/configs/npu_sku_params.jsonc`](../../arch/configs/npu_sku_params.jsonc) · [`arch/specs/npu_isa_v1.md`](../../arch/specs/npu_isa_v1.md) · [架构总览 §4](../../docs/architecture_rationale_4t_20t.md#4-roofline-性能模型与-ppa-预算) · [核心微架构详设](../../docs/microarchitecture_core_detail.md) · [参数化规格](../../docs/chip_parameterized_spec.md) · [L2 核内全局 Pinlist](../../rtl/docs/p1_mas_pinlist.md) · [2.1b 访存与 L1 详设](../../rtl/docs/2.1b_tma_l1xbar_lld.md) · [2.1c 计算通路详设](../../rtl/docs/2.1c_mxu_ppu_vec_lld.md) · [2.2 SoC 与 PPA 详设](../../rtl/docs/2.2_soc_integration_ppa_lld.md) · [5. FPGA 上板总设](../../docs/fpga_bringup.md) · [3.2 编译器总设](../../sw/compiler/docs/3.2_compiler_overview_lld.md)
- **关联实测校准报告**：[`verif/ca_model/iter1_ca_calibration_report.md`](iter1_ca_calibration_report.md)（24/24 点 `< 15%` Verilator 实测盲测全部通过：`MAE = 3.08%`、`Max = 9.08%`，`mlp2_16x64x64_res` 在 `GEN1_4T` 上全 5 管道 `PIPE_BUSY` 0 拍误差）
- **矩阵维度记法统一声明**：全篇矩阵乘法维度严格统一为 **`(M, K, N)`**（对齐硬件逻辑分形 **`M0×K0×N0 = 16×8×16`**：$A[M, K] \times B[K, N] = C[M, N]$；软件 L1 宏块记 `(M_t, K_t, N_t)`，微块网格记 `(m_t, k_t, n_t) = (\lceil M_t/16 \rceil, \lceil K_t/8 \rceil, \lceil N_t/16 \rceil)`）。

本详设从第一性原理完整定义独立周期精确离散事件仿真引擎（`CA Model`）、理论 Roofline 物理上限标尺、面向无板外部用户的零黑话离线剖析工具链以及防过拟合的 RTL PMU 校准闭环。顶部速查卡汇总本模块的冻结边界与跨栈对齐状态，供上下游席位免翻源码直接对接：

**表 0-1：`1.4 CA Model` 模块契约速查卡（L3 LLD Module Contract Quick-Ref）**

| 契约维度 | 冻结工程规格（`1.4` 唯一主笔与维护边界） | 关键约束 / 关联真源 |
| :--- | :--- | :--- |
| **物理隔离与零依赖** | **严禁 `import verif/pv_model/`**；不分配任何张量数值缓冲、不执行一次 MAC 算术；100% 纯 Python 3 标准库实现 | `TC-CA-DECOUPLE` AST 静态强锁；单次 MLP 仿真耗时 `< 3 ms` |
| **两层解耦参数体系** | Layer-1 `SkuHardwareConfig`（100% 派生自 `npu_sku_params.jsonc`，零魔数）× Layer-2 `MicroarchTimingProfile`（`verilator / rtl_cal / asic / kv260` 四预设） | 切换 4 款 SKU 与 4 套外部环境时 `engine.py` 0 行分支特判 |
| **离散事件引擎机理** | 独立轻前端（4 级 Loop、`@AGU0..7` 含 `SW-ECO-02` 跨 BG `pp_xor`、Shadow CSR 快照、5×8 FIFO、`16×4b` 记分牌含 `SW-ECO-01` 队头保序）+ 分段常速率跳跃积分 | 复杂度 $O(N_{\text{dyn\_insn}})$（相对逐拍提速 `100×–1000×`），区间内零离散化误差 |
| **三大物理子模型** | ① `4-BG×4-Bank` Per-Bank RR 仲裁（`BRESP`-only 退争用）；② AXI4 `4KB` + 扣 `f_off` 防 17-beat 拆包与 `Outst` 最小堆；③ 三引擎闭式周期方程与 `hw_cost_primitives.py` 单源对齐 | 对齐 `D_pipe=3`（`acc_en=0/1` `16/35` 拍）、`OPT-I2-04` 8 宏斜向 `IBUF_A`、`PPU` 3 级、`8-Lane SFU` |
| **校准红线与跨栈反哺** | 统一相对误差 `|CA - RTL| / RTL`：`Iter-1` 门禁 `< 15%`（实测 24/24 点 **`MAE 3.08% / Max 9.08%`**）；`Iter-2A` 收紧至单点 **`≤ 10%`** / 稳态热点 **`≤ 5%`** | 通过 `scripts/eval_kernel.py` 反哺 `3.1 TacticCostCache`，联动 `OPT-I2-01..06` 与 `2.2` PPA 台账 |
| **明确 Non-Goals** | 不替代 `4.1 PV Model` 做逐比特数值校验、不篡改上游 `.npub` 指令流、严禁按模型/形状硬编码经验拟合系数 | 凡违背 ISA 保留位、L1/ACC 越界、事件溢出或死锁，1:1 抛出硬件中断等价异常 |

---

## 1. 模块定位、物理隔离边界、架构契约与建模流派权衡

### 1.1 全栈定位、与 `PV Model` 的物理正交隔离及分阶段实施范围

在端侧 AI NPU 软硬件协同设计中，架构师、芯片工程师、编译器开发者与外部算法客户同时面临两个本质正交的工程诉求：**“数值算得对不对”** 与 **“物理跑得快不快、瓶颈卡在哪条硬件通路上”**。若将功能仿真与时序仿真强行揉进同一套代码，不仅会因每次测性能都陪跑数千万次 INT8/FP16 张量乘加而慢如蜗牛，更致命的是会在译码、循环展开与地址步进逻辑上制造“功能与性能同源共错”的盲区。因此，本仓库在顶层架构上将两套参考模型彻底物理隔离：

1. **`4.1 PV Model`（Programmer's View 功能黄金真值模型，位于 `verif/pv_model/`）**：面向全代际混合精度指令集，专职逐比特算术真值与硬件异常语义验证，完全不建模时钟拍数、命令队列反压或片上 SRAM Bank 争用；
2. **`1.4 CA Model`（Cycle-Accurate Performance Model，本模块，位于 `verif/ca_model/`）**：全目标定义为覆盖 `Gen-1 (4T)` 至 `Gen-2 (20T)` 全 39 条混合精度 ISA 的跨 SKU 周期精确离散事件性能引擎与瓶颈诊断平台——原生支持 `INT8 / UINT8 / W4A8` 量化路径与 `FP16 / BF16 / FP32` 浮点路径（含 `MXU` 位宽倍率 $D_{\text{type}}$、`2:4` 结构化稀疏与 `GEMV` 折叠、`PPU` 多类型出站、`VEC / 8-Lane SFU` 向量与超越函数，以及未来多核 `Shared L2 / NoC` 集群演进）。**本模块严禁 `import verif/pv_model/` 的任何代码，不分配任何张量数据缓冲，也不执行一次乘加算术**；仅独立镜像影响控制流与资源时序的轻量硬件状态（`PC`、4 级硬件循环栈、8 槽 `@AGU0..7`、`S0..S255` 控制槽、64 槽 48-bit Shadow CSR、`16×4-bit` 事件记分牌、5 管道深度-8 命令 FIFO、4-BG×4-Bank L1 仲裁器及 AXI4 突发/在途最小堆），依托纯 **Python 3 标准库** 在毫秒级时间内输出任意 `.npub` 镜像在多档硬件规格上的周期账本、有效算力利用率（`MFU`）、理论 Roofline 达成率与七大瓶颈分类。

![1.4 CA Model 离散事件性能引擎与 PV / RTL PMU / Roofline / TacticCostCache 全栈闭环](../../docs/assets/ca_14_arch_closed_loop.svg)

**图 1-1：`1.4 CA Model` 离散事件性能引擎与 `PV Model` / `RTL PMU` / `Roofline` / `TacticCostCache` 全栈闭环全景图**

对照 **图 1-1** 左、中、右三大物理区域，模块分工与全栈闭环流向清晰闭合如下：
- **左区（上游冻结输入与物理隔离边界）**：① 唯一机器真源 `npu_isa_v1.jsonc / npu_sku_params.jsonc` 经自动派生模块提供带 SHA-256 校验的零魔数常量；② 接收离线编译器产出的 `.npub` 双 CRC32 二进制包（或裸 64-bit 指令字节流）及可选 `WorkloadMeta`；③ 与 `3.1 / 3.2b` 共享 [`sw/common/hw_cost_primitives.py`](../../sw/common/hw_cost_primitives.py)（`MXU_PIPE_DRAIN_CYC = 3`、`PPU_PIPE_DRAIN_CYC = 3`、`AXI_STARTUP_CYC = 16`），从根源消除三轨周期公式漂移；④ 底部红框显式锁定与 `4.1 PV Model` 的零导入、零张量正交隔离红线。
- **中区（纯标准库离散事件仿真内核）**：`sku_config.py` 分层装载 Layer-1 硬件不变量与 Layer-2 时序画像；`decoder.py` 反向索引 ISA 真源执行 64-bit 零魔数译码与 `rsvd(0)` / 特性位硬门控；`engine.py` 维护轻控制前端与 5 管道离散时间轴，协同 `l1_model.py`（4-BG×4-Bank 分段常速率仲裁）、`axi_model.py`（4KB + 防 17-beat 拆包与 `Outst` 最小堆）及三引擎闭式周期方程完成一步跳跃积分；底部 `roofline.py` 与 `calibration.py` 分别提供理论物理极限标尺及跨 SKU 守恒/误差门禁。
- **右区（三类下游交付与全栈反哺闭环）**：① 向无板外部用户交付 `CaSimResult` 与 Chrome/Perfetto `trace.json`；② 与 `4.1` Verilator RTL / `4.4` KV260 实板硬件 PMU（`CSU_PERF_CYCLE / PIPE_BUSY[0..4]`）逐管道对拍标定；③ 经 `scripts/eval_kernel.py` 将实测周期回填 `3.1 TacticCostCache`（覆盖编译器解析估算驱动自动寻优），同时以“实测 RTL vs. 全流水目标”差值持续驱动 `OPT-I2-01..06` 硬件流水优化与 `2.2` 五维 PPA 核销。

> **分阶段实施范围（Phased Delivery Scope）**：
> - **`Iter-1`（当前已闭环并完成 24/24 Verilator 实测标定）**：完整实现 P1 23 条指令译码与周期建模（`p1_full`）及 `iter1_19` 19 条 RTL 子集门控，在 `GEN1_4T (PHYS_K0=8)` 与 `KV260_ITER1_K2 (PHYS_K0=2)` 双配置下完成 `INT8/INT32` 量化矩阵乘、融合 `PPU_STORE(INT8)`、`TMA` 与 `VEC` 的 `< 15%` 盲测闭环（`MAE = 3.08%`, `Max = 9.08%`）；
> - **`Phase 2A-1 / Iter-2A`（底座全流水化 + 视觉 CNN）**：同步硬件落地 `OPT-I2-01..05`（`TMA` 16-deep 读流水与 16-beat 写回、`PPU` 3 级 `1 cyc/半行` 真流水、`OPT-I2-04` 8 块斜向 `1R1W` `IBUF_A` 同步宏、`VEC` 2 级流水），激活 `UINT8`、`PPU FP16` 出站与 `VEC_FMA/CAST/REDUCE/SFU` 实测校准，并将校准红线收紧至单点 `≤ 10%` / 稳态热点 `≤ 5%`；
> - **`Iter-2B`（端侧 3B LLM）**：补齐 `W4A8` 随路解包延迟 $L_{\text{w4}}$、`FP16/BF16` 矩阵乘（$D_{\text{type}} = 2$）、`gemv_fold_en=1` 折叠与 `8-Lane SFU`（内置并行 ROM + 自定义 `LUT_SRAM`）实测校准；
> - **`Gen-2`（20T 四核集群）**：在现有 `GEN2_20T` 单核容量/32-lane 参数化基础上，外层扩展 4 核 `Shared L2 (2 MB) + 权重广播 NoC + BARRIER` 集群并发仲裁。

---

### 1.2 输入输出契约、明确非目标与源码结构总览

为了使上下游席位（`1.2/1.3` 架构、`2.1/2.2` 芯片、`3.1/3.2b` 算子与编译器、`4.1/4.4` 独立验证）在无需翻阅 `verif/ca_model/*.py` 内部实现体的前提下实现零猜测对接，本节通过三张契约表精确锁定外部输入输出边界、11 个源码模块的数据结构不变式，以及 Layer-1 硬件真源与 Layer-2 时序画像的正交组合矩阵。其中，对于易被误读的外部总线带宽上限（尤其是 KV260 实板预设中 PS DDRC 上限与 PL 侧物理 AXI 端口封顶的差异），在表 1-3 中直接作出硬口径界定。

**表 1-1：`CA Model` 精确输入/输出接口契约与必须守住的不变量**

| 方向 | 接口实体 | 来源 / 消费方 | 精确形态与必须满足的契约不变量 |
| :---: | :--- | :---: | :--- |
| **输入 1** | `.npub` 或裸指令流 | `3.2` 编译器 `npuc` / 微基准 | `.npub` 须通过 128 B Header 与 Payload 双 IEEE CRC32 校验（`npub_format.unpack_npub`）；裸指令流字节长须为 `8` 的整数倍且以 `HALT` 终止 |
| **输入 2** | `SkuHardwareConfig` | `npu_sku_params.jsonc` (SSOT) | Layer-1 硬件不变量：100% 自动派生 `M0=16, K0=8, N0=16`、`phys_k0 ∈ {8,4,2}`、`l1_kb`、`axi_data_bits`、`axi_num_ports`、`axi_outstanding`、`freq_mhz` |
| **输入 3** | `MicroarchTimingProfile` | `sku_config.py` 四预设 | Layer-2 冻结不可变时序画像：显式封装流水级数、FIFO 深度、AXI 往返延迟、DDR 带宽封顶与 `Iter-1` 串行 / `Phase 2A-1` 全流水模式开关 |
| **输入 4** | `WorkloadMeta`（可选） | CLI `--effective-macs` / API | 传入未补齐前的真实算法乘加数 `effective_macs`、8 槽 `ext_base_addrs` 物理偏移及动态循环标量初值 `initial_sregs` |
| **输入 5** | `RtlPerfSnapshot`（可选） | `4.1 / 4.4` Verilator 或 KV260 | 硬件实测 PMU 快照：`total_cycles`（64-bit `CSU_PERF_CYCLE_LO/HI`）与 5 元组 `pipe_busy`（`CSU_PERF_PIPE_BUSY0..4`） |
| **输出 1** | `CaSimResult` | 算法用户 / `3.2b` / `1.4` | 含 `total_cycles`、`wall_time_us`、`pipe_busy[0..4]`、分管道 `PipeMetrics`、`L1Metrics`、`AxiMetrics`、`mfu_hw_peak / mfu_effective` 与七大 `BottleneckClass` |
| **输出 2** | Chrome Trace JSON | `--trace-out` / Perfetto UI | 标准 `traceEvents` JSON（`pid=0`, `tid=1..5` 映射 `TMA_LD, TMA_ST, MXU, PPU, VEC`），逐指令还原 5 管道并发重叠与同步气泡 |
| **输出 3** | `CalibrationReport` | `1.4` 准出审计 / `5.1` 红队 | 计算 `total_cycle_rel_error = abs(ca - rtl) / rtl`、门禁判定 `passed_15pct_gate`、5 管道归一化误差 `pipe_norm_errors` 及根因诊断 `diagnosis_notes` |

**明确不承担的职责边界（Explicit Non-Goals）**：
- **不替代功能真值校验**：不计算也不比对张量算术精度（归属 `4.1 PV Model` 与 `4.2/4.3` QA）；但对违反 ISA 编码契约的非法保留位 `rsvd(0)`、越界片上地址、事件溢出、非法循环栈与交叉死锁，必须 100% 抛出与硬件 `CSU_IRQ_BITS` 一一对应的异常；
- **不改写上游指令流**：对输入 `.npub` 仅做只读解析，不执行任何指令调度、重排或 CSR 消重；
- **严禁按负载名硬编码修正因子**：所有周期行为必须唯一由物理微架构参数与输入指令流共同推导，绝不允许出现针对特定测试集或形状的经验修补系数（Fudge Factor）。

整个 `verif/ca_model/` 包由 10 个单向依赖的运行时模块与 1 个纯标准库单元测试集组成。每个模块只承担单一正交职责——例如 `sku_config.py` 与 `decoder.py` 严禁包含时间轴推进状态，`l1_model.py` 与 `axi_model.py` 仅做纯物理资源建模而不感知指令循环控制，确保任意子模型变更的爆炸半径严格局部化。具体模块分工与不变量见表 1-2。

**表 1-2：`verif/ca_model/` 源码模块职责与核心数据结构不变式总表**

| 源码模块 | 核心类 / 接口 | 关键字段与物理语义 | 必须守住的核心不变量 |
| :--- | :--- | :--- | :--- |
| `sku_config.py` | `SkuHardwareConfig` | `sku_name, m0(16), k0(8), n0(16), phys_k0, freq_mhz, macs_per_core, l1_kb, vec_lanes, axi_data_bits, axi_num_ports, axi_outstanding` | `k0 % phys_k0 == 0`；派生 `k_fold_factor = k0 // phys_k0`、`l1_max_lines = l1_kb*1024//32`、`axi_beat_bytes = axi_data_bits//8` |
| `sku_config.py` | `MicroarchTimingProfile` | 前端（`pipe_fifo_depth=8`, `ifetch_cold_start_cycles`）、`MXU`（`mxu_pipe_drain_cycles=3`, `mxu_serial_acc_preload`）、`PPU`、`VEC`、`TMA/AXI`、`L1` 仲裁模式 | 冻结 `dataclass(frozen=True)`；`mxu_pipe_drain_cycles` 与 `ppu_pipe_stages` 默认值直接引用 `sw/common/hw_cost_primitives.py` |
| `decoder.py` | `DecodedInsn` | `pc, raw_u64, mnemonic, class_id, opcode, pipe_name, flags, dst, src0, src1, imm48` | 译码表直接反向索引 `npu_isa_v1.INSTRUCTIONS`；非零 `rsvd(0)` 或写 `G0/S0..S3` 当拍抛 `CaIllegalInsnError` |
| `l1_model.py` | `L1AccessProfile` / `L1Metrics` | 单指令 `read_lines, write_lines, bank_hits[16], bank_rate[16]`；全局 `bank_access_counts[16], bg_access_counts[4], conflict_rate` | `len(bank_hits) == 16`；管道仅等 AXI `BRESP`（`rem_work <= 1e-9`）时立即移出 L1 争用集 |
| `axi_model.py` | `AxiBurst` / `AxiMetrics` | 单突发 `(addr, nbytes, beats)`；全局 `read/write/ifetch_bytes, boundary_4kb_splits, peak_rd/wr_outstanding, achieved_total_bw_gbps` | 每笔突发严格满足 `1 <= beats <= 16` 且 `(addr >> 12) == ((addr + nbytes - 1) >> 12)`（零跨 4 KB） |
| `engine.py` | `PipeMetrics` / `CaSimResult` | 每管道 `busy_cycles, wait_event_stall_cycles, l1_conflict_stall_cycles, axi_stall_cycles`；全局 `total_cycles, pipe_busy[5], mfu_hw_peak, mfu_effective, bottleneck_class` | `pipe_busy[p]` 严格对齐硬件 `CSU_PERF_PIPE_BUSY[p]`（含 L1/AXI 停顿，不含队头 `WAIT_EVENT` 阻塞拍） |
| `roofline.py` | `RooflineResult` / `compute_roofline()` | `sku_name, op_kind, shape, dtype, total_ops, total_bytes, arithmetic_intensity, compute_bound_cycles, memory_bound_cycles, roofline_cycles, bound_type` | 对齐 [架构总览 §4.1](../../docs/architecture_rationale_4t_20t.md#41-roofline-屋顶性能模型) 有效片外带宽，输出 `pct_of_roofline()` 标尺 |
| `calibration.py` | `RtlPerfSnapshot` / `CalibrationReport` | `ca_total_cycles, rtl_total_cycles, total_cycle_rel_error, passed_15pct_gate, pipe_norm_errors[5], diagnosis_notes` | `passed_15pct_gate == (total_cycle_rel_error < 0.15 and ca.phys_k0 == rtl.phys_k0)` |
| `__init__.py` / `npu_ca_model.py` / `cli.py` | `CaModel` 门面与 CLI 入口 | `from_sku()`, `simulate_npub()`, `simulate_cmd_bytes()`, `compare_dual_config()`, `calibrate_against_rtl()`, `export_chrome_trace()` | `compare_dual_config` 自动校验 `K0=8` vs `K0=2` 间 8 项二进制守恒与单调缩放不变量 |

将“芯片固化规格（Layer-1）”与“微架构流水阶段/片外内存环境（Layer-2）”拆为正交二维矩阵，使得用户既可以在同一块 `GEN1_4T` 芯片上对比 `rtl_cal`（当前 Iter-1 实测 RTL）与 `verilator`（Phase 2A-1 全流水目标）以量化提速空间，也可以在固定 `asic` 预设下横向评估同一份 `.npub` 在不同硬件 SKU 上的表现。表 1-3 汇总了 4 款标准 SKU 与 4 套预设的精确物理参数与带宽封顶口径。

**表 1-3：四大标准硬件 SKU（Layer-1 SSOT）与四套微架构时序预设（Layer-2）组合矩阵**

| 配置层级 | 名称标识 | 核心硬件 / 时序特征参数（溯源 `npu_sku_params.jsonc`） | 典型工程用途 |
| :---: | :--- | :--- | :--- |
| **Layer-1 SKU** | **`GEN1_4T`**（默认） | 单核 `16×8×16`（`PHYS_K0=8`, `F_K=1`），`2,048 MAC @ 1000 MHz`（`4.10 TOPS`），`256 KB L1`，`2×256-bit AXI`（`Outst=16`），有效 LPDDR5 `32 GB/s` | Gen-1 4T 量产 ASIC 目标规格评估与 Verilator `K0=8` 校准 |
| **Layer-1 SKU** | **`KV260_ITER1_K2`** | 单核 `16×2×16`（`PHYS_K0=2`, `F_K=4`），`512 MAC @ 100 MHz`（`0.10 TOPS`），`256 KB L1`，`1×128-bit AXI`（`Outst=8`，单口物理峰值 **`1.6 GB/s`**） | Iter-1 AMD Kria KV260 上板冒烟规格与 Verilator `K0=2` 双配置校准 |
| **Layer-1 SKU** | **`KV260_ITER3A_K4`** | 单核 `16×4×16`（`PHYS_K0=4`, `F_K=2`），`1,024 MAC @ 200 MHz`（`0.41 TOPS`），`256 KB L1`，`2×128-bit AXI`（`Outst=16`，双口物理峰值 **`6.4 GB/s`**） | Iter-3A KV260 双口 `HP0+HP1` 高算力终验规格评估 |
| **Layer-1 SKU** | **`GEN2_20T`** | 4 核集群（单核 `PHYS_K0=8`, `2,048 MAC @ 1250 MHz`, 全片 `20.48 TOPS`），每核 `512 KB L1` + `32-lane VEC` + `2 MB Shared L2`，有效 DDR `100 GB/s` | Gen-2 20T 演进规格单核切片容量与 Roofline 上限评估 |
| **Layer-2 Preset** | **`verilator`**（默认） | `PRESET_ITER1_VERILATOR`：全流水目标（`PPU 1 cyc/半行`、`16-deep Outst`）、低延迟虚拟 DDR（`rd=8, wr=6 cyc`），单口 AXI | 评估全流水架构目标上限，与 `rtl_cal` 对比量化硬件流水改造收益 |
| **Layer-2 Preset** | **`rtl_cal`** | `PRESET_ITER1_RTL_CALIBRATED`：1:1 映射 Iter-1 RTL 真实串行 FSM（`ifetch=9`、单在途 TMA、`PPU 4/6 cyc/半行`、`IBUF_A` 快慢门限、`mxu_serial_acc_preload=True`） | 与 Verilator RTL PMU 对拍标定并复现当前 Iter-1 硬件周期行为 |
| **Layer-2 Preset** | **`asic`** | `PRESET_ASIC_GEN1_4T`：真实 64-bit LPDDR5-5500 延迟与带宽封顶（`rd=100 cyc, wr=40 cyc, eff_bw=32.0 GB/s`），双口 256b + `p1_full` 23 条指令 | 无板早期面向 4T ASIC 真实片外延迟/带宽墙的算法选型与 Shape 调优 |
| **Layer-2 Preset** | **`kv260`** | `PRESET_KV260_BOARD`：ZynqMP `S_AXI_HP0_FPD` DDR4 实板延迟（`rd=20 cyc` 即 `200 ns @ 100 MHz`, `wr=12 cyc`）；**诚实带宽口径**：`axi_ddr_eff_bw_gbps = 10.0 GB/s` 仅为 ZynqMP PS 端 DDR4 控制器的宽松上限，仿真实际吞吐严格由每口 `16 B/cyc` 节拍率封顶（即 **`KV260_ITER1_K2 = 1.6 GB/s`**、**`KV260_ITER3A_K4 = 6.4 GB/s`**，对齐 [5. FPGA 上板总设](../../docs/fpga_bringup.md) §2.3） | 无板早期预估模型在 Kria KV260 开发板上的真实端到端微秒级耗时 |

---

### 1.3 业界周期建模四大流派集中权衡与可量化反转条件

在确定本模块的底层引擎架构之前，团队结合“纯 Python 标准库零编译依赖、单模型毫秒级吞吐、冷启动硅前可用、跨 4 款 SKU `< 15%`（`Iter-2A` 收紧至 `≤ 10%` / 热点 `≤ 5%`）误差门禁”四大硬约束，系统对比了业界 AI 加速器与处理器性能建模的四大主流技术流派（全 RTL 仿真、逐拍/TLM 微架构仿真、静态解析 Roofline 与神经网络黑盒代理）。下表集中汇总各流派的机理、优劣势及**可量化、可检验的结论反转条件**——只要未来芯片演进跨过表中的明确拐点，团队即可有理有据地切换或组合建模路线，而不在后续各章重复堆砌对比表格。

**表 1-4：业界 AI 加速器性能建模流派横向对比与可量化反转条件**

| 建模流派 | 业界代表系统 | 核心建模机理与复杂度 | 在我方 4T/20T NPU 场景下的真实收益与短板 | 可量化结论反转条件（何时切换至该路线） |
| :--- | :--- | :--- | :--- | :--- |
| **1. RTL 周期仿真** | Verilator / VCS / Xcelium | 逐比特仿真全部硬件寄存器与门级组合逻辑；$O(C_{\text{total}} \times N_{\text{gates}})$ | 精度为 `0%` 物理真值，但编译与仿真耗时高出 `10^4×–10^6×`；无法在 RTL 冻结前支持算法/架构早期探索，且不提供直观跨管道瓶颈归因 | **不可替代硅前最终签核**，仅作为本模型校准真源；当需验证单拍握手时序或四态 `X-Prop` 时必走 RTL 仿真 |
| **2. 逐拍微架构 / SystemC TLM-CA 仿真** | gem5 / SST / SystemC TLM-2.0 | 维护全局 `clk++`，每拍遍历 5 管道、16 Bank 与总线握手寄存器；$O(C_{\text{total}} \times 21)$ | 可复现单拍级微抖动（`1%–3%` 误差），但纯 Python 仅约 `100K ticks/s`：千万拍视觉整网需 `~100 s`，15 亿拍 3B LLM 需 **`> 4 小时`**，且极易演变为难维护的“第二套 Python RTL” | 当芯片引入高度随机乱序多核一致性互联（如目录式 L3 Cache / 乱序 NoC），使离散分段常速率模型在稳态热点算子上的误差**持续 `> 10%`** 且允许引入 C++/Rust 扩展时，在核外集群层局部切入周期级 TLM-CA |
| **3. 静态解析式 / 多面体 Roofline 估算** | Timeloop + Accelergy / MAESTRO | 将嵌套循环视作理想稳态数据流，以 `max(计算拍, 访存字节/峰值带宽)` 闭式求和；$O(1)$ | 亚毫秒级极速，极适合早期宏观算力/带宽配比探索（已纳入本模块 `roofline.py` 作为物理极限标尺）；但**完全看不见 `WAIT_EVENT` 同步气泡、深度-8 FIFO 反压、Prologue/Epilogue 未掩盖与 16-Bank 碰撞**，实测误差高达 **`30%–65%`** | 仅用于计算理论屋顶下界与编译器 Level-1 快速粗筛；唯有在硬件退化为无并发争用单引擎流式管线时才足以替代动态引擎 |
| **4. 神经网络黑盒代价代理模型** | Intel OpenVINO NPU (`VPUNN`) | 采集数万组真实硅片/RTL Tile 耗时训练小型 MLP 回归预测单块周期；$O(N_{\text{tiles}})$ | 推理快，能隐式拟合商业闭源硬件黑盒效应；但存在**冷启动死锁（无 RTL/新 SKU 数据无法训练）**、分布外 Shape 泛化失真与**零白盒物理可解释性**，无法反推出具体硬件优化工单 | 若未来需对无法获知微架构源码的第三方黑盒加速器或高度非线性的动态热节流/DVFS 效应做端到端预测，且已有 **`≥ 50,000` 条**实测硅片轨迹时，可在外层叠加混合代理 |
| **5. 领域专用事件驱动离散仿真器（我方选型）** | Arm Ethos-U `Vela` 思想 + **本 `CA Model`** | 独立轻控制镜像 + 5 管道离散时间轴跳跃积分 + 4-BG×4-Bank 分段常速率仲裁 + AXI4 最小堆；$O(N_{\text{dyn\_insn}})$ | **速度提升 `100×–1000×`**（MLP `< 3 ms`，`K0=2` 与 `K0=8` 同耗时），**0 外部依赖**，白盒可解释直推优化工单，实测 **24/24 点 `MAE = 3.08%`** | 契合本芯片白盒显式异步 5 管道 NPU；当未来 `Gen-2` 四核 `Shared L2` 争用成为主导瓶颈时，在单核跳跃内核外侧叠加 4 核 `L2/NoC` 离散事件仲裁层 |

---

## 2. `ca_model.cli` 无板离线性能剖析用户指南（零内部语境）

> **读者定位声明**：本章面向**尚未拿到实测开发板或流片芯片的算法工程师、模型部署工程师与外部系统评估客户**。阅读本章无需了解任何内部研发流程或源码细节，只需一台安装 Python 3（无需 GPU、无需 FPGA 工具链、无需安装第三方 Python 包）的普通电脑，即可在毫秒级时间内完成模型跨硬件规格的性能评估、算力利用率诊断与瓶颈调优。

### 2.1 无板早期评估三步工作流与 `--help` 自发现入口

在项目早期评估神经网络模型在不同算力档位 NPU 芯片或评估板上的真实运行耗时，推荐直接按照以下三步闭环操作。首次使用命令行工具时，请先运行 `--help` 查看当前版本支持的全部选项与可选配置列表：

```bash
# 自发现入口：查看周期仿真 CLI 与理论 Roofline 计算器完整帮助说明
python3 -m verif.ca_model.cli --help
python3 -m verif.ca_model.roofline --help
```

确认参数后，按以下标准三步工作流完成端到端性能剖析：
1. **第 1 步（离线编译导出 `.npub` 可执行镜像）**：调用离线编译器 `python3 -m sw.compiler.cli compile model.onnx -o model.npub --report-json compile_rpt.json`，完成算子融合、量化定标、片上内存规划与 64-bit 指令打包；
2. **第 2 步（多硬件规格离线周期仿真）**：调用 `python3 -m verif.ca_model.cli --npub model.npub --sku <SKU> --preset <PRESET>`，毫秒级输出目标芯片上的总时钟周期、微秒级物理耗时（$\mu\text{s}$）、5 条执行管道忙碌分布、有效算力利用率（`MFU`）、片上存储 Bank 冲突率与主瓶颈分类；
3. **第 3 步（时间轴可视化与模型结构调优）**：附加 `--trace-out trace.json` 导出 Chrome Tracing 兼容轨迹，在浏览器打开 `https://ui.perfetto.dev` 或 `chrome://tracing` 拖入该文件，直观查看片外搬运、矩阵计算、融合后处理与向量管道的重叠效率以及空白等待气泡，据此调整模型通道对齐度或批量大小。

---

### 2.2 命令行参数速查与默认配置原理

`verif.ca_model.cli` 将“芯片硬件规格（`--sku`）”与“运行环境及片外内存时序预设（`--preset`）”设计为两个独立开关。默认参数锁定为 `--sku GEN1_4T --preset verilator`，用于在理想低延迟内存环境下快速评估 4 TOPS 目标芯片的全流水算力上限；若希望在无板阶段贴近真实量产 LPDDR5 内存延迟与 `32 GB/s` 有效带宽做模型选型，请切换 `--preset asic`；若希望预估在 Kria KV260 评估板上的端到端微秒耗时，请搭配 `--sku KV260_ITER1_K2 --preset kv260`（或更高算力档位 `--sku KV260_ITER3A_K4 --preset kv260`）；若希望复现当前基础硬件实现状态机的真实拍数并与仿真日志对拍，请选择 `--preset rtl_cal`。表 2-1 列出了全部命令行选项的精确语义与取值边界。

**表 2-1：`python3 -m verif.ca_model.cli` 命令行参数完整参考表**

| 参数开关 | 是否必选 | 默认值 | 取值类型 / 可选集 | 精确功能语义与典型使用场景 |
| :--- | :---: | :---: | :--- | :--- |
| **`--npub <PATH>`** | 二选一必选 | — | `.npub` 文件路径 | 加载编译器生成的标准 `.npub` 二进制镜像（自动校验头部与载荷双 CRC32 并提取指令流） |
| **`--cmd-bin <PATH>`** | 二选一必选 | — | `.bin` 文件路径 | 加载裸 64-bit 小端机器码字节流（适用于单算子微基准或手写指令片段的独立时序评估） |
| **`--sku <NAME>`** | 可选 | `GEN1_4T` | `GEN1_4T` / `KV260_ITER1_K2` / `KV260_ITER3A_K4` / `GEN2_20T` | 选择目标硬件芯片规格（单配置模式下生效；含阵列折叠度、主频、片上容量与总线位宽） |
| **`--preset <NAME>`** | 可选 | `verilator` | `asic` / `kv260` / `rtl_cal` / `verilator` | 选择片外内存延迟与硬件流水预设：`asic`（真实 LPDDR5）、`kv260`（评估板 DDR4）、`rtl_cal`（实测状态机对齐）、`verilator`（全流水理想内存） |
| **`--dual-config`** | 可选 | `False` | 布尔开关（无参数值） | 对同一份输入同时在 `GEN1_4T`（完整阵列）与 `KV260_ITER1_K2`（4× 折叠阵列）上仿真，自动校验 8 项跨规格二进制守恒规则并输出双端对比与缩放比（校验失败返回退出码 `1`） |
| **`--effective-macs <N>`** | 可选 | `None` | 正整数 | 传入模型未对齐补零前的真实算法乘加总数（如 $\sum M \cdot K \cdot N$），用于计算剥离尾块补零虚高后的真实有效算力利用率 `mfu_effective` |
| **`--trace-out <PATH>`** | 可选 | `None` | `.json` 输出路径 | 开启指令级时间轴追踪并导出 Perfetto / Chrome Tracing 可视化 JSON（单配置模式下生效） |
| **`--rtl-json <PATH>`** | 可选 | `None` | `.json` 输入路径 | 传入硬件性能计数器实测 JSON（含 `total_cycles` 与 5 管道 `pipe_busy`），追加输出精度比对报告；若总周期相对误差 $\ge 15\%$ 则返回退出码 `1` |

---

### 2.3 多硬件规格评估实战与结构化输出示例

以标准两层残差全连接网络 `mlp2_16x64x64_res.npub`（输入维度 `[16, 64]`，两层权重 `[64, 64]`，默认逐通道 INT8 量化编译生成 **`66` 条指令**、总文件大小 **`9,920 B`**，两层真实算法乘加数为 $2 \times 16 \times 64 \times 64 = 131,072$）为例，无需修改或重新编译该 `.npub` 文件，即可用以下四条命令直接横评 4 TOPS 量产芯片与两档 KV260 评估板规格，并用第五条命令查询单个大矩阵算子的理论 Roofline 物理极限：

```bash
# 1) 评估 4 TOPS 量产芯片在真实 LPDDR5 延迟/带宽下的性能并导出时间轴
python3 -m verif.ca_model.cli --npub mlp2_16x64x64_res.npub --sku GEN1_4T --preset asic --effective-macs 131072 --trace-out mlp_4t_trace.json

# 2) 评估同一镜像在 KV260 入门档（单口 128-bit @ 100 MHz，端口峰值 1.6 GB/s）的实板预估耗时
python3 -m verif.ca_model.cli --npub mlp2_16x64x64_res.npub --sku KV260_ITER1_K2 --preset kv260 --effective-macs 131072

# 3) 评估同一镜像在 KV260 高算力档（双口 128-bit @ 200 MHz，端口峰值 6.4 GB/s）的全流水表现
python3 -m verif.ca_model.cli --npub mlp2_16x64x64_res.npub --sku KV260_ITER3A_K4 --preset verilator --effective-macs 131072

# 4) 双规格一致性自检（验证同一 .npub 跨阵列折叠度二进制守恒并输出缩放比）
python3 -m verif.ca_model.cli --npub mlp2_16x64x64_res.npub --preset rtl_cal --effective-macs 131072 --dual-config

# 5) 独立查询单个算子形状的理论 Roofline 屋顶下界与达成率（% of Roofline）
python3 -m verif.ca_model.roofline --sku GEN1_4T --op gemm_int8 --shape 64,192,192 --dtype INT8 --measured-cycles 2534
```

工具在标准输出返回结构化 JSON（单配置模式顶层键为 `"simulation"`，启用 `--rtl-json` 时追加 `"calibration"`，启用 `--dual-config` 时返回 `"GEN1_4T"`、`"KV260_ITER1_K2"` 与 `"checks"`）。下表汇总了上述同一份 `9,920 B` 镜像在三档硬件规格上的核心输出字段对照，清晰呈现硬件算力、总线带宽与主频差异如何转化为周期数与真实微秒耗时。

**表 2-2：`mlp2_16x64x64_res.npub`（`66` 条指令 · `9,920 B` 镜像 · `131,072` 真实 MACs）多规格输出对照表**

| JSON 输出字段 (`simulation.*`) | `GEN1_4T` (`--preset rtl_cal`) | `GEN1_4T` (`--preset asic`) | `KV260_ITER3A_K4` (`--preset verilator`) | `KV260_ITER1_K2` (`--preset kv260`) |
| :--- | :---: | :---: | :---: | :---: |
| `phys_k0` / `k_fold_factor` / `freq_mhz` | `8` / `1` / `1000 MHz` | `8` / `1` / `1000 MHz` | `4` / `2` / `200 MHz` | `2` / `4` / `100 MHz` |
| 外部总线物理端口峰值带宽 | `32 GB/s` (单口) | `32 GB/s` (LPDDR5 有效) | `6.4 GB/s` (`2×128b`) | `1.6 GB/s` (`1×128b`) |
| `total_cycles` / `wall_time_us` | **`1,698 cyc`** / `1.698 us` | **`1,627 cyc`** / `1.627 us` | **`1,012 cyc`** / `5.060 us` | **`1,166 cyc`** / `11.660 us` |
| `pipe_busy` `[LD, ST, MXU, PPU, VEC]` | `[1064, 179, 174, 706, 0]` | `[1362, 72, 162, 166, 0]` | `[809, 70, 178, 166, 0]` | `[917, 76, 306, 166, 0]` |
| `mfu_hw_peak` / `mfu_effective` | `3.77%` / `3.77%` | `3.93%` / `3.93%` | `12.65%` / `12.65%` | **`21.96%`** / **`21.96%`** |
| `l1.total_read_lines / write_lines / conflict_rate` | `608 / 416 / 0.00%` | `608 / 416 / 0.00%` | `608 / 416 / 0.00%` | `608 / 416 / 0.00%` |
| `axi.read_bytes / write_bytes / ifetch_bytes` | `11264 / 1024 / 528` | `11264 / 1024 / 528` | `11264 / 1024 / 528` | `11264 / 1024 / 528` |
| `bottleneck_class` | `AXI_LATENCY_BOUND` | `AXI_LATENCY_BOUND` | `AXI_LATENCY_BOUND` | `AXI_LATENCY_BOUND` |

*(注：离线镜像文件大小 `9,920 B` 包含文件头、指令流与两层权重/参数表；运行期外部读取流量 `11,264 B` 等于 `9,216 B` 权重与量化表加上动态输入的 `1,024 B` 激活与 `1,024 B` 残差分支，中间层激活已驻留片上存储而未落盘外存。)*

---

### 2.4 性能报告诊断、瓶颈调优与常见排障闭环

拿到 JSON 仿真报告后，建议按固定三步定位性能短板：**第一步看 `bottleneck_class` 确认主矛盾在外部访存、矩阵算力、后处理还是同步等待；第二步比较 `mfu_hw_peak` 与 `mfu_effective` 查明维度非对齐造成的尾块补零浪费；第三步查看 `pipe_busy[0..4]` 占比与 `l1.conflict_rate`（必要时结合 `--trace-out` 时间轴）落地具体调优动作**。表 2-3 给出了全部核心指标与七大瓶颈分类的物理判据和可操作优化手段。

**表 2-3：性能报告关键指标与七大瓶颈分类诊断及调优指南**

| 报告指标 / 瓶颈枚举 | 诊断判据与物理含义 | 面向算法与部署用户的具体调优动作 |
| :--- | :--- | :--- |
| **`mfu_effective < mfu_hw_peak`** | 存在非对齐尾块补零损耗。例如批量 `M = 13` 时硬件须补齐至 `16` 行执行 `73,728` 次乘加，但有效算法计算仅 `59,904` 次，白白损失 **`18.75%`** 阵列算力 | **对齐张量关键维度**：在精度允许范围内，将推理批量/序列块 $M$ 与输出通道 $N$ 调整为 **`16` 的整数倍**，内积通道 $K$ 调整为 **`8`（优选 `64`）的整数倍** |
| **`AXI_LATENCY_BOUND`** | 外部搬运管道忙碌占比 $\ge 45\%$，但外部总线带宽利用率 `< 50%`。典型见于极小尺寸网络层，每次突发数据量过小，时间主要耗在 DDR 首拍往返延迟 | **提升单次权重复用度**：增大输入批量或序列长度 $M$（如从 `16` 增至 `64–128`）以摊薄权重读取延迟，并确保编译时开启层间片上驻留避免中间激活落盘 DDR |
| **`AXI_BW_BOUND`** | 外部搬运管道忙碌占比 $\ge 45\%$ 且总线带宽利用率 $\ge 50\%$，外部内存通道已饱和（典型见于单样本自回归推理的巨量权重读取） | **压缩访存字节数**：对权重采用更低比特量化（如 4-bit 分组量化将权重流量砍半），并确认外部张量基址按 64 B / 4 KB 对齐以消除碎片突发 |
| **`COMPUTE_BOUND`** | 矩阵引擎忙碌占比 $\ge 45\%$ 且居 5 管道之首，硬件已进入高算力产出区间 | 若同时发现 `mxu_active_efficiency < 50%`，说明单块内积深度 $K_t$ 过浅，触发了累加器后台刷写下限；优先将单块 $K_t$ 保持在 `64–128` 以上 |
| **`PPU_VEC_BOUND`** | 后处理或向量管道忙碌占比 $\ge 45\%$ 且高于矩阵与搬运管道（常见于通道极浅但逐元素操作密集的轻量分支） | 尽量将独立的偏置、激活与残差加合并进前序矩阵层，走随路硬件融合通路，避免单独启动向量管道反复读写片上存储 |
| **`L1_CONFLICT_BOUND`** | `l1.total_conflict_stall_cycles / total_cycles > 10%`：多条并发管道在同一时间段密集争抢相同的片上单口存储体 | 检查自定义算子布局是否将并发读写的激活、权重、输出与参数表错放在同一个片上存储组内，调整至互不重叠的存储组 |
| **`SYNC_BUBBLE_BOUND` / `FRONTEND_ISSUE_BOUND`** | 各执行管道利用率均 `< 45%`，时间大量消耗在管道间串行同步等待或前端深度-8 队列满反压 | 为长内积循环开启双缓冲预取以隐藏搬运延迟；使用 `--trace-out` 导入 Perfetto 界面，直接定位最宽的空白同步等待区间 |

在离线评估或编写自定义裸指令流微基准时，若输入包损坏、目标规格与指令特性不匹配或存在同步错误，工具会立即中止并抛出明确异常类型。表 2-4 列出了四类最常见的报错现象与现场排障步骤。

**表 2-4：`ca_model.cli` 常见异常与用户现场排障指南**

| 异常类名 | 典型触发原因 | 现场排查与修复方法 |
| :--- | :--- | :--- |
| **`CaNpubFormatError`** | 误将 `.onnx` 等非 `.npub` 文件传给 `--npub`，或文件传输截断导致双 CRC32 校验失败 | 先执行 `python3 -m sw.compiler.cli inspect <file.npub>` 确认文件完整性与双 CRC32 均为 `VALID` |
| **`CaIllegalInsnError`** | 使用 `--preset verilator / rtl_cal / kv260`（默认开启基础 19 条指令子集校验）评估了包含扩展向量/浮点指令的镜像 | 若需评估包含扩展向量指令的全功能指令流，请切换 `--preset asic` |
| **`CaL1OobError`** | 模型针对 `512 KB` 大容量片上存储规格编译，却在评估命令中选择了仅配 `256 KB` 的硬件规格导致地址越界 | 确认离线编译时指定的 `--sku` 与性能评估 `--sku` 的片上存储容量档位保持一致 |
| **`CaEventOverflowError` / `CaDeadlockError`** | 自定义 `--cmd-bin` 微基准中同一同步事件连续触发超 15 次未消费，或跨管道等待关系形成循环互锁 | 检查同步指令配对顺序，或通过编译器的静态安全检查工具先行验证指令流无死锁 |

---

## 3. 两层参数解耦体系与事件驱动 5 管道跳跃积分引擎

> **视角切换声明**：自本章起进入内部架构与建模机理详细设计（面向 `1.1–1.4` 架构、`2.1–2.2` 芯片、`3.1–3.2` 算子与编译器及 `4.1–4.4 / 5.1` 验证与红队席位），深度拆解离散事件跳跃引擎、轻前端控制态镜像、片上/片外存储仲裁、三引擎闭式周期方程与反过拟合校准协议。

### 3.1 为什么采用“两层解耦参数 + 离散事件分段跳跃”架构

从物理计算复杂度审视，周期精确性能建模的核心矛盾在于：**硬件时钟周期数 $C_{\text{total}}$ 动辄数百万乃至十亿级，而真正改变微架构并发拓扑的离散事件数 $N_{\text{event}}$ 仅与动态指令条数 $N_{\text{dyn\_insn}}$ 同量级（典型比值 $C_{\text{total}} / N_{\text{dyn\_insn}} \approx 10^2\text{–}10^3$）**。以 `KV260_ITER1_K2`（`phys_k0 = 2`, `F_K = 4`, `16 B/cyc`）为例：当一条 `(64, 256, 64)` 的 `MXU_GEMM`（3 级 `mac_pe` 全流水方程 $4 + 32\times 4 + 15\times 128 + 16 + 3 + 2 = \mathbf{2,073}$ 拍）与一条 `16 KB` `TMA_LOAD_2D`（Iter-1 串行标定态 **`1,665` 拍**）并发重叠时，在整整 `1,665` 个连续时钟周期内，5 条管道的活跃集合、所占用的物理 L1 Bank 集合与 AXI 总线推进速率**纹丝不动**。逐拍模拟器（`clk++`）被迫空转 `1,665` 次 Python 循环做完全重复的减法；而事件驱动离散引擎直接解析求得下一最近事件时刻 $t_{\text{next}} = t_{\text{now}} + 1665$，**一步跳过 `1,665` 拍**，随后在并发集合更新后一步跳完剩余 `408` 拍！

这一架构选择同时带来两项可量化的工程红利：
1. **复杂度从 $O(C_{\text{total}})$ 坍缩至 $O(N_{\text{dyn\_insn}})$，提速 `100×–1000×`**：仿真耗时完全独立于单条指令跨越几百拍还是数万拍，因此 `KV260_ITER1_K2`（周期放大至 `4×`）与 `GEN1_4T` 的 Python 运行耗时完全一致（单次 2-Layer MLP 实测 **`< 3 ms`**，千万拍视觉整网仅需 `~1 s`）；
2. **两层参数正交解耦实现 `engine.py` 0 特判迁移**：将冻结芯片规格 `SkuHardwareConfig`（Layer-1，100% 派生自 `npu_sku_params.jsonc`）与微架构流水阶段/外部内存环境 `MicroarchTimingProfile`（Layer-2，封装 `verilator / rtl_cal / asic / kv260`）严格剥离。切换不同折叠度 `PHYS_K0 ∈ {8, 4, 2}`、总线拍宽 `256b / 128b` 或片外延迟 `8 / 20 / 100 cyc` 时，核心引擎零分支特判，杜绝模型代码因 SKU 膨胀腐化。

---

### 3.2 五步离散时间轴状态机与无离散化误差积分证明

紧接上述宏观动机，追问核心底层机理：**离散时间轴如何确保“一步跨过上千拍”的解析积分在数学上与逐拍推进 100% 等价，且绝不漏掉中途发生的 FIFO 满反压、`WAIT_EVENT` 唤醒或 L1 Bank 碰撞？** 独立机理专图 **图 3-1** 完整拆解了“① 传统两路线痛点与五步离散事件跳跃时间轴 → ② 4-BG×4-Bank 分段常速率仲裁方程 → ③ AXI4 4KB 防 17-beat 拆包与 Outstanding 最小堆”三大耦合闭环。

![5 管道事件跳跃积分引擎 + 4-BG×4-Bank 分段常速率仲裁与 AXI4 滑动窗口机理](../../docs/assets/ca_14_event_jump_l1_axi_mech.svg)

**图 3-1：5 管道事件跳跃积分引擎、`4-BG×4-Bank` L1 分段常速率仲裁与 AXI4 4KB 拆包滑动窗口机理专图**

对照 **图 3-1** 顶部板块，离散时间轴推进由严格的五步循环状态机驱动：
- **`ColdStart`（门铃冷启动）**：初始化硬件状态（见 `§4.1`），将 `t_now` 置为首轮 `IFETCH` 解锁 `PC = 0` 的冷启动时刻（`verilator` 为 `0`，`rtl_cal` 对齐 RTL 取指链固定为 `9` 拍）；
- **`Step A`（当前时刻 `t_now` 零延迟不动点收敛）**：在固定 `t_now` 上循环迭代直至状态不再变化——① 退休已达完成条件（`rem_work <= 1e-9` 且 `t_now >= axi_min_end_cycle - 1e-9`）的 `active[p]`；② 扫描 5 条命令 FIFO 队头，按序弹出 `SET_EVENT`（递增 `evt_cnt`）、消费已满足条件的 `WAIT_EVENT`（扣减 `evt_cnt`）或发射下一条执行命令成为 `active[p]`；③ 若前端未被 `WAIT_EVENT(PIPE_ISSUE=7)` 挂起、未达 `HALT` 且目标 FIFO 未满（`len(fifo[p]) < 8`），以 1 条/拍单发射推进前端（`t_fe += 1`）；
- **`Step B`（全局排空终止判定）**：若 `halted == True`、全部 5 条管道 `active` 与 `fifo` 均空且 `t_now >= axi.all_drained_cycle - 1e-9`（保证片外在途写响应 `BRESP` 全部收齐），则以 `math.ceil(t_now) + prof.halt_drain_overhead` 精确收口返回 `CaSimResult`；
- **`Step C & D`（求解分段常速率 $\rho[0..4]$ 与最近事件候选集 / 死锁判定）**：调用 `l1_model.py` 按当前并发活跃集求解有效推进率 $\rho_p \in (0, 1]$，汇总全部候选下一事件时刻：
  $$T_{\text{cand}} = \{t_{\text{fe}}\text{（若前端未阻塞）}\} \;\cup\; \Big\{\max\big(t_{\text{now}} + W_p / \rho_p,\; t_{\text{axi\_min}, p}\big) \;\Big|\; p \in S_{\text{active}}\Big\} \;\cup\; \{t_{\text{axi\_drain}}\text{（若已 HALT 且等 BRESP）}\}$$
  若 $T_{\text{cand}} = \varnothing$ 但仍有管道阻塞于 `WAIT_EVENT`，说明系统已落入无外部推动源的死锁环，当拍立即抛出 **`CaDeadlockError`**（对应硬件 `WDT_TIMEOUT`）；
- **`Step E`（分段常速率一步积分）**：令 $t_{\text{next}} = \min(T_{\text{cand}})$，$\Delta t = t_{\text{next}} - t_{\text{now}}$。**无离散化误差证明**：因为 $t_{\text{next}}$ 是全系统最早发生任何状态变更（前端发射、任一管道退休或 AXI 下界解锁）的时刻，所以在整个半开区间 $[t_{\text{now}}, t_{\text{next}})$ 内，并发活跃管道集合 $S_{\text{active}}$ 与各管道的 16-Bank 访问率向量 $r_{p, b}$ 严格为常数，因而仲裁速率 $\rho_p$ 亦严格为常数！此时一步积分 $\Delta W_p = \rho_p \cdot \Delta t$ 与逐拍推进在连续时间轴上数学全等，并同步无损拆账：
  $$\Delta\text{busy}_p = \Delta t,\qquad \Delta\text{l1\_stall}_p = \Delta t \cdot (1 - \rho_p)\text{（当 }W_p > 0\text{）},\qquad \Delta\text{axi\_stall}_p = \Delta t\text{（当 }W_p \le 0 \land t_{\text{now}} < t_{\text{axi\_min}, p}\text{）}$$

---

### 3.3 离散时间轴跨管道跳跃逐步数值演算

对照 **图 3-1** 顶部时间轴，给出一组可纸笔逐拍核对的跨管道跳跃数值算例。设在 $t = 20.0$ 拍时，前端已完成全部命令派发并执行 `HALT`：此时 `Pipe 0 (TMA_LD)` 正在向 `BG2`（Banks `8..11`）搬入 Pong 数据块（标称工作量 $W_0 = 400.0$ 拍，AXI 最早完成下界 $t_{\text{axi\_min}, 0} = 410.0$），同时 `Pipe 2 (MXU)` 正在读取 `BG0 / BG1`（Banks `0..7`）计算 Ping 数据块（标称工作量 $W_2 = 300.0$ 拍，无 AXI 依赖）：

1. **第 1 跳（$t = 20.0 \to 320.0$）**：两管道命中的物理 Bank 集合 $\{8..11\} \cap \{0..7\} = \varnothing$，L1 仲裁解得 $\rho_0 = 1.0, \rho_2 = 1.0$。候选事件集为 `Pipe 0` 的 $\max(20.0 + 400.0/1.0,\; 410.0) = 420.0$ 与 `Pipe 2` 的 $20.0 + 300.0/1.0 = 320.0$。引擎取最小值一步跳至 $t_{\text{next}} = \mathbf{320.0}$（$\Delta t = 300.0$）：`pipe_busy[0] += 300.0`（剩余 $W_0 = 100.0$），`pipe_busy[2] += 300.0`（$W_2 = 0.0$，`Pipe 2` 于 `Step A` 立即退休）；
2. **第 2 跳（$t = 320.0 \to 420.0$）**：活跃集收缩为仅含 `Pipe 0`，$\rho_0 = 1.0$。候选事件为 $\max(320.0 + 100.0/1.0,\; 410.0) = \mathbf{420.0}$（$\Delta t = 100.0$）：`pipe_busy[0] += 100.0`（$W_0 = 0.0$ 且满足 $420.0 \ge 410.0$，`Pipe 0` 退休）；
3. **收口（`Step B`）**：5 条管道与 AXI `BRESP` 全部排空，加 `halt_drain_overhead = 1` 得最终总周期 **`421` 拍**，分管道忙碌账本精确为 `(400, 0, 300, 0, 0)`。全程仅 **2 次主循环迭代** 即精确算出跨越 421 拍的并发重叠时序。

---

### 3.4 多管道前端协同与时间轴对齐边界

为保证 `CA Model` 产出的每一项计数器均能与硬件 RTL 的 PMU 寄存器（`CSU_PERF_CYCLE_LO/HI` 与 `CSU_PERF_PIPE_BUSY0..4`）逐项对齐而不引入口径偏差，引擎内部守住两条关键时间轴边界：
1. **高精度浮点时间轴防分式速率累积漂移**：当 3 条管道并发竞争同一单口 Bank 时，Round-Robin 有效推进速率为非整数 $\rho_p = 1/3$。若每跳将 `t_now` 强制取整，长指令流中数百次跳跃会累积出可观的截断误差；因此 `engine.py` 在整个推进过程保持 `t_now: float` 64-bit IEEE-754 精度，仅在最终 `HALT` 收口与单管道账本输出时执行统一舍入与 `math.ceil(t_now) + halt_drain_overhead`；
2. **`pipe_busy[p]` 严格排除队头 `WAIT_EVENT` 阻塞拍**：硬件 `rtl/global_csu/global_csu.sv` 仅在后端执行引擎实际处于工作态（`pipe_exec_busy[p] == 1`）时递增 `CSU_PERF_PIPE_BUSY[p]`，而命令 FIFO 队头停在 `WAIT_EVENT` 等待上游令牌期间后端引擎处于空闲态。`CA Model` 严格复刻该硬件语义：将执行期遭遇的 L1 Bank 冲突降速拍与 AXI 突发等待拍计入 `pipe_busy[p]`（并同步拆分记录 `l1_conflict_stall_cycles` 与 `axi_stall_cycles`），而将队头空等同步令牌的拍数独立记入 `wait_event_stall_cycles`，使 `pipe_busy[0..4]` 与 Verilator RTL PMU 实现 1:1 逐拍对拍（在 `mlp2_16x64x64_res` `GEN1_4T` 上实测全 5 管道均达成 **0 拍误差**）。

---

## 4. 独立前端状态机、硬件循环、`@AGU` 乒乓与 16 槽事件记分牌建模

### 4.1 零张量轻量控制态镜像与 Doorbell 复位契约

要精确还原一条 `.npub` 指令流在芯片上的时序行为，模型并不需要知道矩阵乘算出的具体数值，但**必须精准追踪所有影响控制流走向与资源竞争的轻量状态**。如果偷懒采用“先跑 `PV Model` 录一条平坦展开指令 Trace 再喂给时序器”的 Trace-Driven 包装法，不仅违背了与 `PV Model` 物理隔离的红线（一旦 `PV` 译码或循环有错则性能模型同源漏检），还会彻底抹掉 `WAIT_EVENT(PIPE_ISSUE=7)` 动态卡住前端取指以及深度-8 FIFO 满反压的真实耦合时序。

因此，`engine.py` 内置了一套完全独立、零张量分配的前端控制态镜像，并 1:1 锚定 `rtl/core_frontend/core_frontend.sv` 的 **Doorbell 启动复位契约**：
- 每次调用 `simulate_npub / simulate_cmd_bytes` 模拟一次 `CSU_CORE0_DOORBELL` 启动：强制清零 16 槽事件计数器 `evt_cnt[0..15] = 0`、4 级硬件循环栈 `loop_stack = []`、8 槽地址单元 `@AGU0..7 = 0` 以及 5 条深度-8 管道命令 FIFO；
- `G0` 外部物理基址表（`CSR_EXT_BASE_0..7`）装载 `WorkloadMeta.ext_base_addrs` 并只读保持（核内指令流企图写 `G0` 立即抛 `CaIllegalInsnError`）；
- `G1..G6` 全部核内 48-bit Shadow CSR 恢复硬件上电初值——**唯一非零硬件例外为 `CSR_POSTOP_0..3 (0x0C..0x0F)` 强制复位为 `0x0000_007F_FF80`**（默认 `clamp_max = +127`, `clamp_min = -128`），确保跨任务连续仿真零状态串扰（由 `TC-CA-UT-02` 强制回归守护）。

---

### 4.2 按值快照派单、`SW-ECO-02` 跨 BG `@AGU pp_xor` 与 `SW-ECO-01` 队头保序退休

前端控制态镜像与 Wave 2/3 全栈冻结的硬件/软件契约（特别是 `SW-ECO-01` 与 `SW-ECO-02`）保持精确一致：

1. **发射拍按值快照（消除跨管道 WAR 冒险）**：当单发射前端在时刻 `t_fe` 将一条执行命令推入 `fifo[p]`（深度上限 `8`，满则阻塞前端并累加 `frontend_fifo_stall_cycles`）时，当拍将当前依赖的 48-bit Shadow CSR 复印为不可变快照封入命令对象；随后前端立刻改写 Shadow CSR 或通过 `LOOP_END` 步进 `@AGU`，绝不污染已在管道队列中排队的旧命令；
2. **`@AGU0..7` 透明解引用与 `SW-ECO-02` 跨 BG 异岛乒乓**：发射拍扫描指令的 `DST / SRC0 / SRC1` 字段，凡命中魔数区间 `(field >> 3) == 0x1DE0`（`0xEF00..0xEF07`），单拍透明替换为 `eff_addr = base_acc ^ (pp_phase ? pp_xor : 0)`。按照 `SW-ECO-02` 与 [L2 核内全局 Pinlist §2.3](../../rtl/docs/p1_mas_pinlist.md#23-片上张量排布与-l1-译码契约)，硬件按位异或电路不限制 `pp_xor` 为单比特——只要切片端点 $a = \text{base\_line},\; b = \text{base\_line} + L - 1$ 满足充要不变式 **`(a ^ b) < (pp_xor & -pp_xor)`** 且双槽不越 `L1_MAX_LINES`，`CA Model` 原生支持同 BG 单比特乒乓及 **`BG1(0x0800) ↔ BG2(0x1000)`（`pp_xor = 0x1800`）、`BG1 ↔ BG3`（`OPT-I2-L1-XBG`，用于消除 [3.2b 详设 §7.3](../../sw/compiler/docs/3.2b_scheduler_l1_lld.md#73-显式边界hwsw-爆炸半径与-wave-4-代码单向同步清单) 中 `256×512×256` 轻 Aux 高 K 层 `B0/B1` 同居 `BG1` 引发的 `8.32%` Bank 争用）等全部 6 组跨 BG 异岛零争用乒乓**，且天然放行 180° 异相消费者以 `init_l1 = base_line ^ pp_xor` 起步；
3. **`SW-ECO-01` 队头保序退休与 `16×4-bit` 对称记分牌**：硬件 `EVT[0..15]` 为 16 个完全对称、无管道标签的 4-bit 饱和上限（`15`）计数信号量。`SET_EVENT(src_pipe, mask)` 压入 `fifo[src_pipe]` 队尾，**严格等待前序同管道命令（含多在途 `TMA_LD`）在队头保序退休且数据落位 L1 可见后**，方才对掩码各槽原子执行 `evt_cnt[i] += 1`（若 `evt_cnt[i] == 15` 立即抛 `CaEventOverflowError`）；`WAIT_EVENT(dst_pipe, mask, consume)` 压入 `fifo[dst_pipe]` 队头局部阻塞（绝不卡前端及其他管道；仅 `dst_pipe == 7 (PIPE_ISSUE)` 挂起前端取指），待全部掩码槽 `evt_cnt[i] > 0` 时单拍放行并按 `consume` 原子 `-1`。因为硬件无条件分支跳过 `WAIT_EVENT` 且源管道严格按队头退休序发射 `SET_EVENT`，该模型天然支撑 `3.2c` 全 16 槽干涉图动态着色。

---

### 4.3 10 条前端控制与同步指令语义与硬件异常门控

前端直接译码并消费全部 10 条 `ISSUE` 级控制与同步指令（涵盖 `SYS / LOOP / CFG` 三类），对任何非零保留位、特权越界或栈/事件违例均在译码或执行当拍抛出与硬件 `CSU_IRQ_BITS` 一一对应的异常。表 4-1 完整锁定每条前端指令的发射拍数、控制态副作用与异常拦截边界。

**表 4-1：10 条前端控制与同步指令（`ISSUE` 级）执行拍数、状态副作用与异常门控表**

| 指令助记符 | 前端发射耗时 | 硬件控制态与 5 管道 FIFO 副作用 | 异常拦截触发条件（1:1 对应 `CSU_IRQ_BITS`） |
| :--- | :---: | :--- | :--- |
| **`NOP`** | `1 cyc` | `PC += 1`，不向任何管道入队 | 低 54 位任一 `rsvd(0)` 非零 → `CaIllegalInsnError` (`bit 1`) |
| **`CFG_SETI`** | `1 cyc` | `ShadowCSR[csr_id] = imm48`；`PC += 1` | 写 `G0 (0x00..0x07)`、未定义槽或 `iter1_19` 置位未开放特性（`scale_is_fp16=1`、`gran>=2`、`shift_amt>47`、`gemv_fold=1`、`sparse=1`）→ `CaIllegalInsnError` |
| **`MOVI`** | `1 cyc` | 写标量寄存器 `S[dst & 0xFF]`（32-bit 立即数或低 16 位加载） | 写只读槽 `S0..S3`、越出 `0xF000..0xF0FF` 或 `is_fp16_low=1 && src0!=0` → `CaIllegalInsnError` |
| **`AGU_INIT`** / **`AGU_STEP`** | 各 `1 cyc` | 初始化 `@AGU[0..7]` 的 `mode, base_acc, pp_xor, pp_phase=0, pp_lvl_mask, reset_on_exit` 及 4 级有符号步长 `step[0..3]` | 保留位非零 → `CaIllegalInsnError` |
| **`LOOP_BEGIN`** | `1 cyc` | 取静态 `DST` 或动态 `S[slot]` 为迭代数 `cnt`；**`cnt == 0` 时 0 气泡直跳至 `PC + 1 + SRC0`**；`cnt > 0` 压入 4 级循环栈 | 嵌套深度 `> 4`、同级 `lvl` 重复激活或跳转偏移越界 → `CaLoopStackError` (`bit 5`) |
| **`LOOP_END`** | `1 cyc` | **0 气泡回跳**：`cnt > 1` 时 `cnt -= 1, PC = start_pc`，同拍对掩码选中 AGU 执行 `base_acc += step[lvl]` 且翻转 `pp_phase ^= 1`；`cnt == 1` 退栈并按需复位 `reset_on_exit` | 空栈或栈顶 `lvl` 不匹配 → `CaLoopStackError` (`bit 5`) |
| **`SET_EVENT`** | `1 cyc`（满则停） | 作为 `SetMarker` 压入 `fifo[src_pipe]`；队头保序退休时对掩码各槽原子 `evt_cnt[i] += 1` | `src_pipe ∉ {0..4}` → `CaIllegalInsnError`；任一槽 `evt_cnt[i] == 15` → `CaEventOverflowError` (`bit 4`) |
| **`WAIT_EVENT`** | `1 cyc`（满则停） | `dst_pipe ∈ {0..4}` 入 `fifo[dst_pipe]`（队头阻塞不卡他管）；`dst_pipe == 7` 挂起前端；全掩码 `> 0` 时放行并按 `consume` 原子 `-1` | `dst_pipe ∈ {5, 6}` → `CaIllegalInsnError`；循环互等无候选事件 → `CaDeadlockError` (`bit 6`) |
| **`HALT`** | `1 cyc` + 排空 | 置 `halted = True` 停取指，锁存 `completion_code = DST`，等齐 5 管道与 AXI `BRESP` 排空 | `FLAGS[5:1] != 0` → `CaIllegalInsnError` |

---

### 4.4 硬件循环 + `@AGU` 乒乓异或 + 非阻塞派单逐拍走查算例

为直观展示单发射前端如何在 8 拍内完成两轮长耗时搬运的非阻塞派单与零气泡乒乓翻转，考察如下最小循环片段：设 `t = 0` 时 `@AGU0` 已初始化为 `base_acc = 0x0000, pp_xor = 0x0400, pp_lvl_mask = 0b0001`（`pp_phase = 0`），紧接 `LOOP_BEGIN(lvl=0, cnt=2)`（`t=0→1`），循环体含 `TMA_LOAD_2D(dst=@AGU0, 耗时 50 拍)`、`SET_EVENT(src=TMA_LD, evt=0)`、`LOOP_END(lvl=0, agu_mask=1)`，环外紧跟 `HALT`：

- **第 1 轮（`pp_phase = 0`）**：`t = 1` 前端解引用 `@AGU0 = 0x0000 ^ 0 = 0x0000`，将 `TMA_LOAD_2D(0x0000)` 推入 `fifo[0]` 并当拍启动（预计 `t = 51` 退休）；`t = 2` 推入 `SET_EVENT(evt=0)` 排于 `fifo[0]` 队尾；`t = 3` 执行 `LOOP_END`：`cnt: 2 → 1`、`PC` 0 气泡回跳，**同拍 `@AGU0.pp_phase` 翻转为 `1`**；
- **第 2 轮（`pp_phase = 1`）**：**在 `t = 4`（此时第 1 轮搬运才刚刚跑了 3 拍！）**，前端非阻塞解引用 `@AGU0 = 0x0000 ^ 0x0400 = 0x0400`（Pong 槽）推入 `fifo[0]` 排队；`t = 5` 推入第 2 枚 `SET_EVENT(evt=0)`；`t = 6` `LOOP_END` 退栈；`t = 7` 发射 `HALT`。
- **事件引擎跳跃收口**：前端仅耗 **8 拍** 派完两轮全部指令；离散引擎先一步跳至 `t = 51`（第 1 轮退休 → `evt_cnt[0] = 1` → 第 2 轮 `0x0400` 无缝启动），再一步跳至 `t = 101`（第 2 轮退休 → `evt_cnt[0] = 2`），总周期 `102` 拍，全程精确还原硬件异步抢跑行为。

---

## 5. L1 4-BG×4-Bank 分段仲裁、AXI4 滑动窗口与三引擎闭式周期方程

### 5.1 4-BG×4-Bank L1 冲突直方图与分段常速率仲裁方程（`l1_model.py`）

片上 `256 KB`（`Gen-2` `512 KB`）统一 L1 物理组织为 `4 个 64 KB Bank Group × 每组 4 块 16 KB 单口 6T SRAM`（每行 `32 B`，总聚合带宽 `512 B/cyc`）。如果性能模型像粗糙估算那样固定加一个 `+5%` 经验冲突惩罚，就既无法在编译器正确隔离 `BG0..BG3` 时给出真实的 **`0.00%`** 零冲突，也无法在自定义算子把两个并发张量错塞进同一 Bank 时报警抓错。

为此，`l1_model.py` 严格镜像 `rtl/l1_xbar/l1_xbar.sv` 的两级零延迟地址译码（见 **图 3-1** 左下板块）：
$$\text{BG} = \text{line\_addr}[L_{\text{w}}-1 : L_{\text{w}}-2],\qquad \text{sb} = \text{line\_addr}[1:0],\qquad \text{bank\_id} = (\text{BG} \ll 2) \mid \text{sb} \in [0, 15]$$
对任意进入执行态的管道命令：
1. **前置越界硬拦截**：逐维校验 2D 读写行区间全部落于合法物理范围 `[0, l1_max_lines)`（或 `TMA_LOAD_2D` 合法目标 `LUT_SRAM [0xE000, 0xE07F]`、`MXU/PPU` 合法目标 `ACC_BANK0 [0xC000, 0xC1FF]` / `ACC_BANK1 [0xC800, 0xC9FF]`），越界立即抛 **`CaL1OobError`**；
2. **$O(1)$ 有界 16-Bank 访问率统计**：利用组内每连续 4 行均匀轮询 `SB0..SB3` 的模周期性，在有界步数（`rows <= 64` 精确累加、`rows > 64` 等距周期采样）内算出 16 个物理 Bank 访问次数 $H_{p, b}$，除以该命令标称工作量 $D_{\text{base}, p}$ 得到单位标称拍需求率 $r_{p, b} = H_{p, b} / D_{\text{base}, p}$；
3. **Per-Bank Round-Robin 分段常速率仲裁（含管内同 Bank 读写自碰撞项）与 `BRESP` 退出修正**：在当前活跃争用集合 $S_{\text{active}} = \{p \mid \text{active}[p] \ne \text{None} \land \text{rem\_work}_p > 10^{-9}\}$ 下，令跨管道单 Bank 聚合需求 $R_b = \sum_{p \in S_{\text{active}}} r_{p, b}$、单 BG 聚合需求 $R_g = \sum_{k=0}^{3} R_{4g+k}$。除跨管道争用外，对同拍既读又写片上 L1 的单管道流式指令（如 `TMA_COPY_L1` 同时驱动 `M1` 读与 `M2` 写），若仅按整条指令时间平均率 $r_{p, b} = H_{p, b} / D_{\text{base}, p}$ 计算，会因 4 个子 Bank 轮询摊薄而漏掉单口 SRAM 的**管内读写串行化自碰撞**；为此，当该指令读 Bank 集 $B_{p,\text{rd}}$ 与写 Bank 集 $B_{p,\text{wr}}$ 存在交集（$B_{p,\text{rd}} \cap B_{p,\text{wr}} \ne \varnothing$）时，计入重叠行数 $N_{\text{self\_overlap}, p}$ 对应的管内自碰撞速率折算因子 $\rho_{p,\text{self}} = D_{\text{base}, p} / (D_{\text{base}, p} + N_{\text{self\_overlap}, p})$（无交集时 $\rho_{p,\text{self}} = 1.0$）。联立硬件单口容量 `1.0 access/cyc` 与每 BG 上限 $C_{\text{bg}} = 4.0$，管道 $p$ 的有效推进速率为：
   $$\rho_p = \min\!\left(1.0,\;\; \rho_{p,\text{self}},\;\; \min_{b:\, r_{p, b} > 0} \frac{1.0}{R_b},\;\; \min_{g:\, \sum_{k=0}^3 r_{p, 4g+k} > 0} \frac{C_{\text{bg}}}{R_g}\right) \in (0, 1]$$
   **关键物理修正**：当 `TMA_STORE_2D` 已把全部数据从 L1 读入写缓冲（`rem_work <= 1e-9`）、剩余时间仅在等待片外 DDR 返回 `BRESP` 时，`S_active` 判定条件立即将其移出 L1 争用集合，彻底避免对并发启动的下一块 `MXU / PPU` 施加虚假 Bank 冲突。

> **L1 跨组零冲突 vs. 同组读写自碰撞数值算例（统一对齐 `TC-CA-UT-08`）**：执行 1D `TMA_COPY_L1` 搬运 `64` Lines（标称 $D_{\text{base}} = 2 + 64 = 66$ 拍）。
> - **跨 BG 零冲突**：`src = 0x0000 (BG0, Banks 0..3) → dst = 0x1000 (BG2, Banks 8..11)`，$B_{\text{rd}} \cap B_{\text{wr}} = \varnothing \implies \rho_{\text{self}} = 1.0$，各命中 Bank 仅读 16 次或写 16 次，$R_b = 16/66 = 0.242 < 1.0,\; R_g = 64/66 = 0.970 < 4.0 \implies \rho = \mathbf{1.0}$，实耗 **`66` 拍**（冲突停顿 `0` 拍）；
> - **同 BG 读写自碰撞**：`src = 0x0000 (BG0) → dst = 0x0041`（与 `0x0040` 同属 `BG0` Banks `0..3`，读/写 Bank 集完全重合 $B_{\text{rd}} = B_{\text{wr}} = \{0..3\}$，保守计入全部 $N_{\text{self\_overlap}} = 64$ 行单口串行化惩罚；无论子 Bank 偏置 `0` 还是 `1`，均在同一 `BG0` 读写自碰撞模型下等价触发）：虽然时间平均率 $R_b = 32/66 = 0.485 < 1.0,\; R_g = 128/66 = 1.939 < 4.0$，但管内自碰撞项给出 $\rho_{\text{self}} = 66 / (66 + 64) = 66/130 \approx \mathbf{0.508}$，故 $\rho = \mathbf{66/130}$，总周期精确拉长至 $66 / (66/130) = \mathbf{130\text{ 拍}}$，并精确拆账记入 $130 \times (1 - 66/130) = \mathbf{64\text{ 拍}}$ `l1_conflict_stall`。

---

### 5.2 AXI4 4KB 防 17-Beat 拆包与 Outstanding 最小堆窗口（`axi_model.py`）

片外 AXI4 总线建模必须精准捕捉三类会直接扭曲有效带宽的物理效应：**① 4 KB 页界与非对齐起始偏移导致的突发拆包膨胀；② 有限在途深度 $O_{\max}$ 下 Little's Law 对片外 DDR 往返延迟的掩盖上限；③ 双端口聚合带宽与外部 DDR 控制器有效带宽的真实封顶关系**（见 **图 3-1** 右下板块）。

1. **扣除前导偏移 `f_off` 的防 17-Beat 拆包定理**：对 2D 外部搬运（`rows, row_bytes, ext_stride_B`），连续跨度（`coalesce=True` 且 `rows==1` 或 `ext_stride_B == row_bytes`）先合并为单一连续区间，随后令 $B = \text{axi\_data\_bits}/8 \in \{32, 16\}$、单突发上限 $M_{\text{beats}} = 16$，逐笔迭代切分：
   $$f_{\text{off}} = \text{addr} \bmod B,\qquad \text{max\_burst\_bytes} = 16 B - f_{\text{off}},\qquad \text{to\_4kb} = \big((\text{addr} \mathbin{\&} \sim\text{0xFFF}) + \text{0x1000}\big) - \text{addr}$$
   $$\text{chunk} = \min(\text{rem},\; \text{max\_burst\_bytes},\; \text{to\_4kb}),\qquad \text{beats} = \left\lceil \frac{f_{\text{off}} + \text{chunk}}{B} \right\rceil \in [1,\; 16]$$
   **为何必须扣减 $f_{\text{off}}$？** 在 `256-bit`（$B = 32$）下，若 `addr = 0x0010`（$f_{\text{off}} = 16$）且待传 `512 B`，朴素按 `16 × 32 = 512 B` 切包将导致 $\lceil (16 + 512) / 32 \rceil = \mathbf{17\text{ beats}}$ 直接违例！扣减 $f_{\text{off}}$ 后拆为 `Burst 0: 496 B (16 beats)` + `Burst 1: 16 B (1 beat)`，在数学上 100% 锁定 `1 <= beats <= 16` 且零跨 `4 KB` 页界（对应 `TC-CA-UT-07`）。
2. **最小堆 `inflight_done` 滑动窗口与双端带宽诚实封顶**：记最大在途深度 $O_{\max}$（`GEN1_4T`: `16`、`KV260_ITER1_K2`: `8`、`KV260_ITER3A_K4`: `16`、`rtl_cal`: `1`），DDR 有效带宽折算为每拍字节数 $B_{\text{ddr/cyc}} = (\text{eff\_bw\_gbps} \times 1000) / f_{\text{MHz}}$。对第 $k$ 笔突发，用最小堆追踪最早释放槽位 $t_{\text{slot}}$：
   $$t_{\text{req}, k} = \max(t_{\text{start}},\; t_{\text{req}, k-1} + 1,\; t_{\text{slot}}),\qquad D_{\text{beat}, k} = \max\!\left(\text{beats}_k,\; \frac{\text{nbytes}_k}{B_{\text{ddr/cyc}}}\right)$$
   读通道完成于 $t_{\text{done}, k} = \max(t_{\text{req}, k} + L_{\text{rd}},\; t_{\text{r\_free}}) + D_{\text{beat}, k}$（加末行落盘 `tail`）；写通道在 $t_{\text{w\_last}, k} = \max(t_{\text{req}, k},\; t_{\text{w\_free}}) + D_{\text{beat}, k}$ 发完 `WLAST` 后再经 $L_{\text{bresp}}$ 拍收到 `BRESP` 更新 `all_drained_cycle`。
   - **KV260 诚实带宽口径**：在 `PRESET_KV260_BOARD` 中，`axi_ddr_eff_bw_gbps = 10.0 GB/s` 对应 ZynqMP PS 端 DDR4 控制器的宽松上限（`100 MHz` 下 $B_{\text{ddr/cyc}} = 100\text{ B/cyc}$），由于 $D_{\text{beat}, k}$ 取 $\max(\text{beats}_k, \text{nbytes}_k / B_{\text{ddr/cyc}})$，仿真实际吞吐**自动被 PL 侧 `128-bit = 16 B/cyc` 物理节拍率严格封顶**——即 `KV260_ITER1_K2` 单口物理上限 **`1.6 GB/s`**、`KV260_ITER3A_K4` 双口 `200 MHz` 物理上限 **`6.4 GB/s`**，绝不虚标带宽。

> **`4,096 B` 分形权重 `W1[64, 64]` 跨 SKU 搬运拍数手算核验**：
> 给定 `rows=32, row_bytes=128, ext_stride_B=128`（4 KB 对齐，连续合并为 `4,096 B`）：
> - **`GEN1_4T`（`32 B/beat`, `Outst=16`）**：拆为 $4096 / 512 = 8$ 笔 `16-beat` 突发（$8 \le 16$ 零槽位停顿）。`verilator` 预设（$L_{\text{rd}}=8, \text{tail}=1$）耗时 $8 + 128 + 1 = \mathbf{137\text{ cyc}}$；`asic` 预设（LPDDR5 $L_{\text{rd}}=100, B_{\text{ddr/cyc}}=32\text{ B/cyc}$）耗时 $100 + 128 + 1 = \mathbf{229\text{ cyc}}$；
> - **`KV260_ITER1_K2`（`16 B/beat`, `Outst=8`）**：拆为 $4096 / 256 = 16$ 笔 `16-beat` 突发。`kv260` 预设（$L_{\text{rd}}=20, B_{\text{ddr/cyc}}=100 > 16\text{ B/cyc}$）下，8 深窗口传输时长 $8 \times 16 = 128 > 20$ 完全隐藏后续往返延迟，总耗时 $20 + 256 + 1 = \mathbf{277\text{ cyc}}$。

---

### 5.3 三大执行引擎闭式周期方程与 `hw_cost_primitives.py` 同源对齐

为彻底根除芯片 RTL（`2.1c`）、编译器代价模型（`3.2b`）与周期精确模型（`1.4`）之间的三轨漂移，三大计算引擎的基础流水常数与闭式方程全部锚定 [`sw/common/hw_cost_primitives.py`](../../sw/common/hw_cost_primitives.py)（`MXU_PIPE_DRAIN_CYC = 3`、`PPU_PIPE_DRAIN_CYC = 3`、`VEC_LANE_WIDTH = 16`），并在 `rtl_cal` 预设下按第一性原理叠加 `Iter-1` RTL 串行 FSM 状态拍数，同时前瞻对齐 `Phase 2A-1 / Iter-2B` 全流水目标态：

1. **`MXU_GEMM`（`Pipe 2`：`D_pipe = 3`、`PHYS_K0` 折叠、单口 `ACC` `16 / 35` 拍下限与 `OPT-I2-04` 8 宏斜向 `IBUF_A`）**：
   单条 `MXU_GEMM` 覆盖软件宏块 `(M_t, K_t, N_t)`，硬件内部自动展开 `(m_t, k_t, n_t)` 个 `16×8×16` 原子微块（$N_{\text{out}} = m_t \cdot n_t$；`gemv_fold_en=1` 时 $N_{\text{out}} = n_t, k_{\text{eff}} = \lceil k_t / 16 \rceil$）。定义折叠步数 $F_K = K_0 / \text{PHYS\_K0} \in \{1, 2, 4\}$ 与数据类型倍率 $D_{\text{type}}$（`INT8/UINT8/W4A8 = 1`、`FP16/BF16 = 2`），单微块阵列计算拍为 $T_{\text{comp}} = k_{\text{eff}} \cdot F_K \cdot D_{\text{type}}$。3 级无异步复位 `mac_pe`（`AREG/BREG → MREG → PREG`）稳态吞吐保持 `1 step/cyc`，末拍经 **`D_pipe = 3` 拍**快照至 `aux_reg` 再以 `512-bit (64 B/cyc)` 经 `16` 拍刷入 `ACC_BANK0/1`：
   - **`acc_en = 0`**：凭硬件 `last_k_can_fire (flush_row_q >= 12)` 提前 3 拍放行下一微块末拍，中间微块切换下限恒维持 **`16` 拍**，全命令仅末块增 `+D_pipe = +3` 拍；
   - **`acc_en = 1`**：单口 `ACC_BANK` 须等 `D_pipe (3) + 16 = 19` 拍刷完旧块后方可执行下一块 `16` 拍预载，故后台单口读写地板为 **`32 + D_pipe = 35` 拍**：
   $$T_{\text{acc\_rw}} = \begin{cases} 32 + D_{\text{pipe}} = 35, & \text{acc\_en} = 1 \\ 16, & \text{acc\_en} = 0 \end{cases},\qquad T_{\text{start}} = \max\!\big(L_{\text{fill}}(4) + L_{\text{w4}},\; \text{acc\_en} ? 16 : 0\big)$$
   $$D_{\text{MXU\_GEMM}} = T_{\text{start}} + T_{\text{comp}} + (N_{\text{out}} - 1)\cdot \max\!\big(T_{\text{comp}},\; T_{\text{acc\_rw}}\big) + 16 + D_{\text{pipe}}(3) + L_{\text{drain}}(2)$$
   - **`Iter-1` 实测态 vs. `Phase 2A-1 (OPT-I2-04)` 目标态口径对齐**：① 在 `rtl_cal` 预设下，当 `a_row_lines > 4`（即 `K_tiles > 16`, `K_t > 128`）超出 Iter-1 `2 KB` FF `IBUF_A` 容量时，自动切入每 4-`k_t` 块 `18` 拍慢模式重载（复现 `64×256×64` `2,949` 拍实测悬崖）；且 `mxu_serial_acc_preload = True` 精确刻画 Iter-1 共用 `aux_reg` 时 `MXU_PRELOAD_ACC` 串行等待 `19 + 17` 拍的真实行为；② 在 `Phase 2A-1 (OPT-I2-04)` 目标态（对齐 [2.1c 详设 §2.4](../../rtl/docs/2.1c_mxu_ppu_vec_lld.md#24-白盒微架构opt-i2-04-ibuf_a-乒乓-sram-升级与完备-6-态-fsm)），`IBUF_A` 重构为 **8 块 `16×128b (256 B)` `1R1W` 斜向交错同步宏 + `64 B` 配对缓冲**（诚实净省 `~55–65 kGE`）：对 `K_t > 64` 切片重填耗时固定 `16` 拍，**在 `KV260_K4 / K2`（计算 `16 / 32` 拍）上实现 `0` 气泡全隐藏**，在 `GEN1_4T`（计算 `8` 拍 `< 16` 拍重填）上使 `64×256×64` 由 `2,949 cyc` 提速 **`~2.8×`** 收敛至 **`~1,050 cyc`**。
2. **`PPU_STORE`（`Pipe 3`：单遍 3 级真流水线与合法 `0x0000` 地址防呆）**：
   单遍完成 `ACC (512b) → Bias → 49b 缩放 / RNE → 激活 → 残差加 → 饱和写 L1`（全目标支持 `INT8 / UINT8 / FP16 / BF16` 出站；`Iter-1` 落地 `INT8`）。预载开销为 $L_{\text{bias}} = 2 n_t \cdot \mathbb{I}_{\text{bias}}$ 与 `Per-Channel (gran=1)` 的 $L_{\text{qparam}} = 2 n_t \cdot \mathbb{I}_{\text{per\_ch}}$（**绝不把合法首地址 `l1_zp_addr == 0x0000` 误判为空指针跳过**）。在 `Phase 2A-1 (OPT-I2-02)` 3 级真流水目标下（稳态 `1 cyc/半行 = 16 elems/cyc`，`PPU_PIPE_DRAIN_CYC = 3`）：
   $$D_{\text{PPU\_STORE}} = L_{\text{bias}} + L_{\text{qparam}} + (m_t \cdot n_t) \times \left\lceil \frac{256}{W_{\text{ppu}}} \right\rceil + L_{\text{ppu\_pipe}}(3)$$
   *(在 `rtl_cal` 预设下按 Iter-1 14 态串行 FSM 精确计为无残差 `4 cyc/半行`、含残差 `6 cyc/半行`、预载 `2 cyc/line`，且串行 FSM 末拍无 3 级排空、计 **`+1` 拍 `PPU_CHK_BOUNDS` 固定状态开销**，与 §6.3 的 `32 + 64×4 + 1 = 289` 拍及 `32 + 64×6 + 1 = 417` 拍严格闭合。)*
3. **`VEC / VEC_EXT` 与 `8-Lane SFU`（`Pipe 4`）**：
   全目标面向 `16-Lane INT8/UINT8/INT16/FP16/BF16` 与 `8-Lane INT32/FP32` 2 级流水 SIMD（`OPT-I2-05` 达稳态 `16 INT8 elems/cyc`；`rtl_cal` 按 Iter-1 7 态串行 FSM 计 `6 cyc/拍`，标量 `src1` 计 `4 cyc/拍`）。若 `CSR_VEC_SHAPE.row_stride_lines == 0` 自动推导紧凑行宽 $\lceil \text{vec\_len} \cdot \text{elem\_B} / 32 \rceil$；若全操作数落于标量堆 `S0..S255 (0xF000..0xF0FF)`，自动退化为 `2` 拍（`VEC_SFU` `3` 拍）1-Lane 标量算术，零 L1 访存。`VEC_SFU` 对齐 [2.1c 详设表 1-3](../../rtl/docs/2.1c_mxu_ppu_vec_lld.md#131-三大计算引擎内部存储流水寄存器与物理介质演进总账) 的 **`8-Lane` 双模式架构**（全程零占 L1 Crossbar 带宽）：① **内置 8 种常用超越函数（`EXP/RECIP/RSQRT/LOG/SILU/GELU/SIGMOID/TANH`）** 走硬化 8-Lane 并行 ROM，恒为 **`8 elems/cyc` 零冲突**；② **自定义分段查找表（`LUT_BANK0..7`）** 访问 **`4 KB`（`8` Bank × `64 × 8 B`）** 单口 `LUT_SRAM`（`0xE000..0xE07F`），支持同段广播 `8 elems/cyc`，同 Bank 异段多拍串行仲裁归属 `Iter-2B` 建模扩展。

为了给 `TC-CA-UT-05 / 09 / 17` 与上游 `3.2b` 代价校准提供可直接逐拍核对的数值基准，表 5-1 集中列出 `MXU`（全流水 `D_pipe=3`）与 `VEC` 8 条 P1 指令的闭式标定锚点。

**表 5-1：`MXU` 3 级 `mac_pe`（$D_{\text{pipe}} = 3$）经典宏块标定锚点与 `VEC / SFU` 闭式周期总表**

| 指令 / 宏块 `(M_t, K_t, N_t)` | 微块 `(m_t, k_t, n_t)` & 模式 | `GEN1_4T (K0=8)` 全流水拍数 | `KV260_K2 (K0=2)` 全流水拍数 | 物理公式分解与校验要点 |
| :--- | :--- | :---: | :---: | :--- |
| `MXU_GEMM (16, 8, 16)` | `(1, 1, 1)`, `acc_en=0` | **`26`** | **`29`** | $4 + 1\cdot F_K + 0 + 16 + 3 + 2$（单微块验证末块 $D_{\text{pipe}}=3$） |
| `MXU_GEMM (16, 64, 16)` | `(1, 8, 1)`, `acc_en=0` | **`33`** | **`57`** | $4 + 8 F_K + 0 + 21$（单微块无后台 `ACC` 竞争） |
| `MXU_GEMM (16, 64, 64)` | `(1, 8, 4)`, `acc_en=0 / 1` | **`81`** / **`150`** | **`153`** / **`174`** | `mlp2` 单层基准（`rtl_cal` 下 `IBUF_A` 填充 `+6` 拍得 `87` 拍/层，2 层共 `174` 拍） |
| `MXU_GEMM (64, 64, 64)` | `(4, 8, 4)`, `acc_en=0` | **`273`** | **`537`** | `K8`: $4+8+15\times\max(8,16)+21=273$；`K2`: $4+32+15\times 32+21=537$ |
| `MXU_GEMM (64, 64, 64)` | `(4, 8, 4)`, `acc_en=1` | **`570`** | **`594`** | $16 + 8 F_K + 15\times\max(8 F_K, 35) + 21$（单口 `ACC` `35` 拍地板） |
| `MXU_GEMM (64, 256, 64)` | `(4, 32, 4)`, `acc_en=0` | **`537`** *(OPT-I2-04: `~1,050`)* | **`2,073`** *(OPT-I2-04: 0 气泡)* | 深 $K$ 块跨过 `16` 拍地板，理想比值 `3.86×` 渐近收敛于 `4.00×` |
| `VEC_ADD/SUB/MUL/MAX` | $W_{\text{vec}} = 16$ (`INT8/FP16`) / `8` (`INT32`) | $2 + \text{rows} \cdot \lceil \text{vec\_len} / W_{\text{vec}} \rceil$ | 同左（不随 `PHYS_K0` 折叠） | 读 `SRC0` + 读 `SRC1`（非标量时）+ 写 `DST` |
| `VEC_FMA` / `VEC_CAST` | 3 级乘加 / 跨位宽取较宽类型 | `FMA`: $3 + \text{rows}\cdot B_{\text{row}}$；`CAST`: $2 + \text{rows}\cdot B_{\text{row}}(\max\text{dt})$ | 同左（16-Lane 全流水） | `FMA` 含 `DST` 读改写，同 Bank 自动触发 R/W 争用 |
| `VEC_REDUCE` / `VEC_SFU` | 2 级归约树 / **`8-Lane` SFU** | `REDUCE`: $3 + \text{rows}\cdot B_{\text{row}} + \text{acc\_to\_dst}$；`SFU`: $3 + \text{rows}\lceil \text{len}/8 \rceil$ | 同左（`8-Lane` SFU 不折叠） | `REDUCE` 写 `S4..S255` 强验 `rows == 1`；内置 ROM 恒 `8 elems/cyc`，自定义 `8×(64×8 B) LUT_SRAM` 同 Bank 异段多拍归 `Iter-2B` |

---

### 5.4 理论 Roofline 物理标尺（`roofline.py`）与 `% of Roofline` 核算

为了在算子寻优与单命令评测（`scripts/eval_kernel.py`）中清晰区分“当前实现还有多大调度空间”与“已经撞上芯片物理天花板”，`verif/ca_model/roofline.py` 直接读取 `npu_sku_params.jsonc` 并严格对齐 [架构总览 §4.1](../../docs/architecture_rationale_4t_20t.md#41-roofline-屋顶性能模型) 的有效片外带宽口径，计算任意算子/形状的理论最小拍数与屋顶达成率：
$$T_{\text{comp}} = \frac{\text{TotalOps}}{2 \cdot N_{\text{core}} \cdot \text{MAC}_{\text{core}} / D_{\text{type}}},\qquad T_{\text{mem}} = \frac{\text{TotalBytes}}{\min(B_{\text{axi\_ports}},\; B_{\text{ddr/cyc}})},\qquad T_{\text{roofline}} = \max(T_{\text{comp}},\; T_{\text{mem}})$$
$$\text{\% of Roofline} = \min\!\left(100\%,\;\; \frac{T_{\text{roofline}}}{T_{\text{measured}}} \times 100\%\right)$$
其中 `W4A8` 严格按激活 `1 B` + 权重 `0.5 B` 统计片外访存字节，`FP16 / BF16` 按 $D_{\text{type}} = 2$ 折半矩阵吞吐。四款标准 SKU 的物理拐点（Ridge Point）唯一锁定如下：
- **`GEN1_4T`**：`4.096 TOPS` / 有效 LPDDR5 `32 GB/s`（`32 B/cyc`）→ 拐点 **`128.0 Ops/B`**；
- **`GEN2_20T`**：`20.48 TOPS` / 有效 LPDDR5X `100 GB/s`（`80 B/cyc @ 1.25 GHz`）→ 拐点 **`204.8 Ops/B`**；
- **`KV260_ITER1_K2`**：`0.1024 TOPS` / 单口 `128b @ 100 MHz` `1.6 GB/s`（`16 B/cyc`）→ 拐点 **`64.0 Ops/B`**；
- **`KV260_ITER3A_K4`**：`0.4096 TOPS` / 双口 `2×128b @ 200 MHz` `6.4 GB/s`（`32 B/cyc`）→ 拐点 **`64.0 Ops/B`**。

---

## 6. RTL PMU 校准协议、端到端数值走查、验证矩阵与演进边界

### 6.1 两阶段反过拟合校准协议、误差度量与跨 SKU 8 项守恒不变量

性能模拟器最致命的工程腐化不是“存在 3% 物理残差”，而是**为了报表好看在代码里按模型名硬塞经验系数凑 `0%` 假精度**——一旦换入未见过的新形状或切换折叠度 SKU，这类过拟合模型会立刻失准，更会掩盖底层 RTL 状态机的真实性能瓶颈。为此，`calibration.py` 强制锁定**统一误差度量公式、两阶段反过拟合盲测校准协议、分级收紧门禁及 8 项跨 SKU 守恒不变量**：

1. **统一相对误差度量公式与分级演进红线**：
   $$\varepsilon_{\text{total}} = \frac{|C_{\text{CA}} - C_{\text{RTL}}|}{C_{\text{RTL}}},\qquad \varepsilon_{\text{pipe}}[p] = \frac{|B_{\text{CA}}[p] - B_{\text{RTL}}[p]|}{\max(C_{\text{RTL}},\; 1)}$$
   - **`Iter-1` 准出门禁**：`passed_15pct_gate == (ε_total < 0.15 and ca.phys_k0 == rtl.phys_k0)`（全集均值目标 `≤ 5%`）；
   - **`Iter-2A` 起收紧红线（护航自动算子寻优）**：全算子集单点绝对误差收紧至 **`≤ 10%`**，稳态热点算子（`GEMM / Conv2D / FlashAttention`）与全集均值误差收紧至 **`≤ 5%`**。每当 `2.1` 调整流水深度或访存 FSM（`L1` 耦合），必须在同轮重跑 RTL 对拍标定并通过误差门禁。
2. **两阶段反过拟合校准流程**：
   - **Stage A（物理微架构参数标定）**：仅利用 7 组单管道孤立微基准对照 `rtl/{core_frontend,tma,mxu,ppu,vector}/*.sv` 真实 FSM 状态拍数锁定 `PRESET_ITER1_RTL_CALIBRATED`，要求每一个参数都能指认到确定的硬件状态机物理含义；
   - **Stage B（零改参端到端盲测）**：冻结全部参数一字不改，直接对从未参与标定的真实 `.onnx → sw/compiler → .npub` 多形态网络在 `GEN1_4T (K0=8)` 与 `KV260_ITER1_K2 (K0=2)` 双配置上盲跑校验。
3. **跨 SKU 8 项二进制守恒与单调缩放不变量（`compare_dual_config` 自动硬校验）**：
   同一份 `.npub` 在 `GEN1_4T (PHYS_K0=8)` 与 `KV260_ITER1_K2 (PHYS_K0=2)` 间零重编运行时，必须严格同时满足 8 项物理不变量（任一失败则 CLI 返回退出码 `1`）：① 动态指令执行总数相等；② 硬件乘加总数 `hw_macs` 相等；③ 有效算法乘加数 `effective_macs` 相等；④ L1 总读行数相等；⑤ L1 总写行数相等；⑥ AXI 外部读字节相等；⑦ AXI 外部写字节相等；⑧ `K0=2` 总周期严格大于 `K0=8`（或无 `MXU` 时相等）且 `MXU` 忙碌拍满足折叠单调性。

---

### 6.2 `Iter-1` 24 点实测校准复盘与反哺 `TacticCostCache` / `OPT-I2` PPA 闭环

按照上述两阶段盲测协议，在 3 级 `mac_pe`（$D_{\text{pipe}} = 3$）重构后的 Verilator 实机 PMU 基线上完成了全量 **24 点（7 组单管道微基准 + 5 组真实编译 `.onnx → .npub` 2-Layer INT8 MLP × `K0=8 / K0=2`）** 实测校准（详表与单点日志见 [`iter1_ca_calibration_report.md`](iter1_ca_calibration_report.md)）。表 6-1 浓缩了 24 点盲测结果与双配置缩放比对照，随后通过 **图 6-1** 直观呈现 `mlp2_16x64x64_res` 跨 SKU 周期分解及大块模型 `mlp_64x192x192_res` 的 `Phase 2A-1` 流水优化收敛瀑布。

**表 6-1：`Iter-1` 全量 24 点盲测校准汇总与跨配置缩放比实测对账表（3 级 `mac_pe`, $D_{\text{pipe}} = 3$）**

| 负载类别 / 真实 `.onnx → .npub` 模型 | `(M, K, N)` 形态特征 | `GEN1_4T (K0=8)` RTL vs CA (误差) | `KV260_K2 (K0=2)` RTL vs CA (误差) | 实测 vs CA `K2/K8` 缩放比 | 主瓶颈归因 (`K8 → K2`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **合成微基准套件（7 组 × 2 配置 = 14 点）** | 单管道孤立 `MXU / TMA / PPU / VEC` | **14 / 14 PASS**（`-0.08% ~ +5.70%`） | **14 / 14 PASS**（`-0.06% ~ -5.07%`） | 100% 吻合闭式方程 | 单管道物理锚点（含 `acc_en=1` 0 拍误差） |
| **`mlp2_16x64x64_res`** *(Iter-1 对齐锚点)* | `(16, 64, 64)` + 残差 + L1 级联 | `1,799` vs `1,698` (**`-5.61%`**) | `2,296` vs `2,186` (**`-4.79%`**) | `1.276×` vs `1.287×` (`+0.9%`) | `AXI_LATENCY` → `AXI_LATENCY` |
| **`mlp_13x48x48_tail`** *(非对齐尾块锚点)* | `(13, 48, 48)` 尾块补齐 | `1,145` vs `1,041` (**`-9.08%`**) | `1,337` vs `1,256` (**`-6.06%`**) | `1.168×` vs `1.207×` (`+3.3%`) | `AXI_LATENCY` → `AXI_LATENCY` |
| **`mlp_13x37x53_postrelu`** *(三维全奇异尾块)* | `(13, 37, 53)` + 独立 `VEC` ReLU | `1,239` vs `1,131` (**`-8.72%`**) | `1,547` vs `1,433` (**`-7.37%`**) | `1.249×` vs `1.267×` (`+1.5%`) | `AXI_LATENCY` → `AXI_LATENCY` |
| **`mlp_32x128x128_res`** *(中等规模多微块)* | `(32, 128, 128)` + 残差 | `6,391` vs `6,262` (**`-2.02%`**) | `9,204` vs `9,044` (**`-1.74%`**) | `1.440×` vs `1.444×` (`+0.3%`) | `AXI_LATENCY` → `AXI_LATENCY` |
| **`mlp_64x192x192_res`** *(多 Tile 跨槽乒乓)* | `(64, 192, 192)` `A-Stat` + 跨块乒乓 | **`21,056`** vs `20,206` (**`-4.04%`**) | `29,223` vs `28,673` (**`-1.88%`**) | `1.388×` vs `1.419×` (`+2.2%`) | **`COMPUTE_BOUND`**（`MFU_eff` `11.40%→32.14%`） |
| **全量 24 / 24 校准总计（`< 15%` 门禁）** | **通过率 `100% (24/24)`** | **全局 `MAE = 3.08%`** | **最大绝对误差 `Max = 9.08%`** | 缩放比最大偏差 `3.3%` | 全部真实模型 `L1` 冲突率 **`0.00%`** |

![mlp2_16x64x64_res 跨 SKU 周期分解对比与 Phase 2A-1 流水优化收敛瀑布图](../../docs/assets/ca_14_mlp2_breakdown_waterfall.svg)

**图 6-1：`mlp2_16x64x64_res` 跨 `PHYS_K0 = 8 / 2` 周期分解对账（左）与 `mlp_64x192x192_res` `Phase 2A-1` 全流水优化收敛瀑布图（右）**

对照 **图 6-1** 右侧瀑布图，`CA Model` 在全栈 PPA 治理中承担两项不可替代的闭环反哺职责：
1. **驱动硬件 `Phase 2A-1` 流水优化（`OPT-I2-01..06`）与物理 PPA 联动**：将 `mlp_64x192x192_res` 分别运行在 `rtl_cal`（实测 `21,056` / CA `20,206` cyc）与 `verilator`（4T 全流水目标 **`5,476` cyc**, `MFU_eff = 42.07%`）下，精准照出 **`3.85×`** 的确定性提速空间（小模型 `mlp2` 同样照出 `1,799 → 619 cyc` 的 **`2.91×`** 提速空间），据此直接向 `2.1b/2.1c` 派发并量化验收 `OPT-I2-04`（8 块斜向 `1R1W` `IBUF_A` 宏省 `~55–65 kGE`、消 `K_t > 128` 悬崖）、`OPT-I2-01/03`（`TMA` 16-Outst + 16-beat 写回、`tma_top ltp 248 → ≤ 120`）与 `OPT-I2-02/05`（`PPU` 3 级 / `VEC` 2 级、算术数据通路内控 `ltp ≤ 90`），并与 `2.2` 的 **`2,535 kGE` 单核逻辑预算**（当前 `~1,821 kGE` 占 `71.8%`）、全片 **`38` 块主存储宏（`301 KB`，含 `V_MASK` 计 `39` 块 / `301.5 KB`）** 及全片 `ltp ≤ 120` 物理门禁同口径核销；
2. **反哺编译器 `TacticCostCache` 自动寻优闭环**：当 `3.1` 新增 Tier-2 热点特化微核或开展自动化算子寻优时，`scripts/eval_kernel.py` 单命令串联 `PV 0-ULP` + `CA Model` 实测周期 + `roofline.py` `% of Roofline` 标尺，并将高置信实测周期写入 `sw/kernels/tactic_cost_cache.py`；`3.2b` 调度器在 `query_tactics` 比价时以 `"ca_cache"` 严格优先覆盖 Level-1 解析估算，彻底闭环“性能模型 → 算子寻优 → 编译器调度 → 整网 MFU 提升”的正向飞轮。

---

### 6.3 权威端到端数值走查：`mlp2_16x64x64_res.npub`（`66` 条 / `9,920 B`）

为使读者在不查阅任何源码的前提下完整核验 `CA Model` 从 `.npub` 解包到 5 管道忙碌拍数与 RTL 误差归因的每一笔算术账，本节采用全仓统一权威基准 **`mlp2_16x64x64_res.npub`**（默认 `per_channel` 量化，对齐 [3.2 编译器总设 §3.3.2](../../sw/compiler/docs/3.2_compiler_overview_lld.md) 与 [3.2c 详设 §5](../../sw/compiler/docs/3.2c_codegen_npub_lld.md)）进行逐项手算走查。图 6-2 先给出两层融合分块的片上地址接力（含 `BG2 → BG0` 换道写回 `Y@0x0000`）与五管道事件同步拓扑：

```mermaid
flowchart LR
    subgraph TILE0["Layer 1: fc1 + Bias1 + ReLU (ACC0)"]
        LD0["Pipe 0: TMA_LD\n搬 X/W1/Aux1 入 BG0/1/3"]
        MXU0["Pipe 2: MXU_GEMM\n算 (16,64,64) 写 ACC0"]
        PPU0["Pipe 3: PPU_STORE\n驻留 H@0x1000 (BG2)"]
    end

    subgraph TILE1["Layer 2: fc2 + Bias2 + ResAdd (ACC1)"]
        LD1["Pipe 0: TMA_LD\n等 EVT 7&8 搬 W2/Aux2/X"]
        MXU1["Pipe 2: MXU_GEMM\n等 EVT 12 读 H x W2"]
        PPU1["Pipe 3: PPU_STORE\n换道写 Y@0x0000 (BG0)"]
        ST1["Pipe 1: TMA_ST\n写出 Y 1,024B + BRESP"]
    end

    LD0 --> MXU0 --> PPU0
    MXU0 -. "EVT 7 (释 BG1)" .-> LD1
    PPU0 -. "EVT 8 (释 BG3)" .-> LD1
    PPU0 ==>|"EVT 12 (级联 RAW)"| MXU1
    LD1 --> MXU1 --> PPU1 --> ST1
```

**图 6-2：`mlp2_16x64x64_res.npub`（`66` 条指令 · `9,920 B`）两层片上级联、`BG2 → BG0` 换道写回与 5 管道事件同步拓扑**

对照 **图 6-2** 与 **图 6-1** 左栏，从 `.npub` 离线文件到运行期五管道忙碌拍数的完整逐项数值闭环如下：

1. **离线 `.npub` 容器字节与运行期 DDR 流量分账核验**：
   - **离线 `.npub` 文件总长**：`128 B Header + 528 B CmdStream (66 条 × 8 B，PC 0000..0065) + 48 B 64B 对齐填充 + 9,216 B WeightBlob (两层各 4,096 B 分形权重 + 512 B Bias/Scale/ZP)` = **`9,920 B`**（Iter-1 兼容双 CRC32 `0x948a92c0 / 0xad8a9078`；`SW-ECO-03` 目标头 `0x4e401961 / 0xad8a9078`）；
   - **运行期片外 AXI 流量（与 `.npub` 文件体积严格区分）**：① Layer 1（`Tile 0`）搬入输入激活 `X[16,64] (1,024 B → BG0[0..32))`、`W1 (4,096 B → BG1[2048..2176))`、`Aux1 (512 B → BG3[6144..6160))`，计 `5,632 B`；② Layer 1 `PPU_STORE (PC 0027)` 将中间激活 `H[16,64] (1,024 B)` 驻留 **`BG2 @ 0x1000`**（`keep_in_l1=True`, `arena_size = 0 B`），经 `PC 0028 SET_EVENT(PPU, EVT 12) → PC 0041 WAIT_EVENT(MXU, EVT 12)` 跨层直供 Layer 2，免除一写一读共省 **`2,048 B`** DDR 流量；③ Layer 2（`Tile 1`）因触发 `BG2 → BG0` 换道将最终输出 `Y[16,64]` 写回 **`BG0 @ 0x0000`**（覆写原 `X` 槽），故从 `EXT_BASE_4` 搬入残差支路 `X_res (1,024 B → BG3[6160..6192))`，叠加 `W2 (4,096 B)` 与 `Aux2 (512 B)` 同计 `5,632 B`；④ 闭合账本：运行期外部数据读 = $9,216 + 1,024 + 1,024 = \mathbf{11,264\text{ B}}$（`352` Lines），外部数据写 = **`1,024 B`**（`Y`，由 `PC 0064 TMA_STORE_2D` 自 `BG0 @ 0x0000` 写出），指令预取 = $66 \times 8 = \mathbf{528\text{ B}}$（总外部流量 `12,816 B`，与 `1,799` 拍实测 `7.12–7.13 GB/s` 精确吻合）。
2. **关键指令译码与 L1 16-Bank 零冲突手算（以 `PC 0042` Layer 2 级联 `MXU_GEMM` 为例）**：
   - `decoder.py` 译出 `DecodedInsn(pc=42, raw_u64=0x6020_C800_1000_0800, mnemonic="MXU_GEMM", dst=0xC800 [ACC1], src0=0x1000 [BG2 H], src1=0x0800 [BG1 W2])`；
   - 微块网格 `(m_t, k_t, n_t) = (1, 8, 4)`：读 `H@0x1000 (BG2)` 共 `32 × 4 = 128` Lines（均匀落于 `Banks 8..11` 各 `32` 次），读 `W2@0x0800 (BG1)` 共 `128` Lines（均匀落于 `Banks 4..7` 各 `32` 次），合计单条 `256` 读行；全网 L1 总读行 = `256 (MXU0) + 16 (PPU0) + 256 (MXU1) + 48 (PPU1 含残差 32L) + 32 (TMA_ST1)` = **`608` Lines**，总写行 = `352 (TMA_LD) + 32 (PPU0) + 32 (PPU1)` = **`416` Lines**。因两层执行中各活跃管道始终命中两两不相交的 Bank Group，全程任意 Bank $R_b \le 1.0 \implies \rho_p = 1.0$，实测 L1 冲突率 **`0.00%`**。
3. **5 管道忙碌拍数逐项手算与双配置误差归因（`rtl_cal` 预设对拍 3 级 `mac_pe` RTL）**：
   - **`Pipe 2 (MXU)`**：每层 `(16, 64, 64)` 全流水 $T_{\text{MXU}} = 4 + 8 + 3\times\max(8,16) + 16 + 3 + 2 = 81$ 拍；在 `Iter-1` 单缓冲 `IBUF_A` 实测态下，首次冷填 `32 Lines` 需 `8` 拍 `4-Line` 组读 + `2` 拍 L1 同步读返回与状态机握手共 **`10` 拍**（较全流水预热基准 `T_start = 4` 多 **`10 - 4 = +6` 拍**），得单层 $81 + 6 = \mathbf{87}$ 拍，两层合计 $87 \times 2 = \mathbf{174\text{ 拍}}$（RTL 实测 **`174` 拍，0 拍误差**）；
   - **`Pipe 3 (PPU)`**：每层 4 微块 = `64` 半行，参数预载 `(8+4+4)×2 = 32` 拍；Layer 1 无残差（`4 cyc/半行`）耗 $32 + 64\times 4 + 1 = 289$ 拍，Layer 2 含残差（`6 cyc/半行`）耗 $32 + 64\times 6 + 1 = 417$ 拍，两层合计 $289 + 417 = \mathbf{706\text{ 拍}}$（RTL 实测 **`706` 拍，0 拍误差**）；
   - **`Pipe 1 (TMA_ST)`**：写回 `Y[16,64]` 共 `16` 行 `32` Lines，按 Iter-1 逐行 `5 cyc/line` 串行 + 行状态握手得 **`179` 拍**（RTL 实测 **`179` 拍，0 拍误差**）；
   - **`Pipe 0 (TMA_LD)`**：搬入 10 笔 2D 张量（`352` Lines = `11,264 B`）在 Iter-1 单在途串行 FSM 下精确耗 **`1,064` 拍**（RTL 实测 **`1,064` 拍，0 拍误差**）；`Pipe 4 (VEC)` 为 **`0` 拍**；
   - **跨 SKU 终态对拍与残差归因**：
     - **`GEN1_4T (PHYS_K0 = 8)`**：`CA = 1,698 cyc` vs `RTL = 1,799 cyc`（相对误差 **`-5.61%`**，`pipe_norm_errors = (0.0, 0.0, 0.0, 0.0, 0.0)`）；
     - **`KV260_ITER1_K2 (PHYS_K0 = 2)`**：`CA = 2,186 cyc` vs `RTL = 2,296 cyc`（相对误差 **`-4.79%`**，双配置缩放比 `CA 1.287×` vs `RTL 1.276×`，仅差 `+0.9%`）；
     - **残留 `-101` 拍物理来源（拒绝魔数修补）**：① `CA Model` 在 `t = 0` 一次性计提取指冷启动，而 RTL `core_frontend` 运行中途流式短突发 `IFETCH` 与 `TMA_LD` 共享读口短暂抢道约 `40–60` 拍；② 跨管道 `SET_EVENT → WAIT_EVENT` 硬件寄存器同步打拍在小模型上累计约 `40–50` 拍（随规模增大在 `mlp_32x128x128` 与 `mlp_64x192x192` 中自动稀释至 `-1.74% ~ -4.04%`）。

---

### 6.4 承接系统验证维度的边界不变量与校准故障注入

承接 [测试设计总览](../../docs/test_design_master.md) 的双层隔离验证体系，本模块在进入独立验证团队盲测前，围绕六大风险面在第一层白盒回归中构造可证伪边界不变量与负面故障注入：
1. **物理隔离不变量**：AST 静态扫描 `verif/ca_model/*.py` 全部导入节点，零容忍拦截任何对 `verif.pv_model` 的引用；
2. **SSOT 派生与硬件异常等价注入**：核验 4 款 SKU 派生参数与 64 位 SHA-256；覆盖全部 23 条 P1 指令合法译码，并对 13 类 `iter1_19` 非法变体（非零 `rsvd(0)`、写 `G0/S0`、未开放 CSR 特性位）、5 级循环嵌套溢出、连续 16 次 `SET_EVENT` 溢出、无生产者 `WAIT_EVENT` 死锁以及 L1/ACC 越界地址实施 100% 精确异常注入；
3. **存储仲裁与 AXI 边界构造**：精确构造跨 BG（`0x0000→0x1000`）vs 同 BG 自碰撞（`0x0000→0x0041`）、跨 `4 KB` 页界拆包、非对齐 `addr=0x0010, len=512 B` 防 17-beat 上限以及 `outstanding = 1 vs 8 vs 16` 的 Little's Law 单调缩放；
4. **三引擎闭式方程与单源原语同源校验**：覆盖 `MXU` $D_{\text{pipe}}=3$ 全流水 6 组锚点 + `rtl_cal` 串行预载 3 组锚点、`PPU` 合法 `l1_zp_addr = 0x0000` 非空指针回归、8 条 P1 `VEC`（向量/行广播/标量退化），并交叉断言 `sw/common/hw_cost_primitives.py` 与 `roofline.py` 四款 SKU 理论拐点 0 偏差；
5. **跨 SKU 8 项守恒与误差门禁正/反例注入**：在真实编译 MLP `.npub` 上验证 `compare_dual_config` 8 项不变量全绿且耗时 `< 50 ms`；向 `calibrate_against_rtl` 注入 `8%`（PASS）与 `25%`（FAIL）双例验证 `< 15%` 门禁开关；
6. **真实编译整网 10 点端到端 RTL 快照盲测**：锁定 5 组真实 `.onnx → .npub` 编译整网在 `K0=8 / K0=2` 下的 3 级 `mac_pe` Verilator PMU 快照，强制回归全部 `< 15%` 且 `l1.total_conflict_stall_cycles == 0`。

---

### 6.5 第一层白盒单元测试映射总表（`TC-CA-DECOUPLE` + `TC-CA-UT-01..17` + `TC-PERF-CAL-01..06`）

每次变更 `verif/ca_model/`、`sw/common/hw_cost_primitives.py` 或上游 `.jsonc` 真源后，必须运行 `python3 -m unittest discover -s verif/ca_model -p "test_*.py" -v` 确保以下全部 **19 项单测** 100% 通过。表 6-2 完整保留 `verif/ca_model/test_ca_model.py` 中全部测试函数名与 `TC-ID` 的 1:1 双向追溯关系（由 `check_workflow.py --check-tc-tables` 机械守门）。

**表 6-2：`verif/ca_model/test_ca_model.py` 全量 1:1 验证矩阵（19 项单测：解耦门禁 + `TC-CA-UT-01..17` + 校准门禁）**

| 用例编号 | 精确测试函数名 | 覆盖维度与核心激励 / 负面注入构造 | 强制校验通过标准 |
| :--- | :--- | :--- | :--- |
| **`TC-CA-DECOUPLE`** | `test_00_strict_decoupling_from_pv_model` | AST 扫描 `verif/ca_model/*.py` 全量导入语句，核验与 `verif.pv_model` 物理隔离 | 零 `pv_model` 导入引用 |
| **`TC-CA-UT-01`** | `test_tc_ca_ut_01_ssot_loading` | 从 SSOT 加载 4 款 SKU（`GEN1_4T`、`KV260_ITER1_K2`、`KV260_ITER3A_K4`、`GEN2_20T`）及 SHA-256 | 64 位 SHA-256 合法；`k_fold_factor`、`axi_beat_bytes`、`l1_max_lines`、`macs_per_core` 等派生参数精确一致 |
| **`TC-CA-UT-02`** | `test_tc_ca_ut_02_decoder_p0_4_and_p0_5_csr_reset` | 全 23 条 P1 指令译码；注入 13 类 `iter1_19` 非法变体（非零 `rsvd(0)`、写 `G0`/`S0`、未开放 CSR 位等）；跨两轮任务验 Doorbell 复位 | 23 条合法指令 100% 译出；13 类非法变体 100% 抛 `CaIllegalInsnError`；跨任务无 CSR 残留（`CSR_POSTOP` 复位 `0x0000_007F_FF80`，空 `PPU_STORE` 1 拍退休） |
| **`TC-CA-UT-03`** | `test_tc_ca_ut_03_hw_loops_and_agu_pingpong` | `cnt=0` 零次跳过、2×3 嵌套硬件循环、`@AGU` `pp_xor=0x1000` 乒乓异或与 `reset_on_exit`；注入 `>4` 级嵌套溢出 | `MXU_GEMM` 精确退休 6 次；`BG0` 与 `BG2` 均命中访问；5 级嵌套抛 `CaLoopStackError` |
| **`TC-CA-UT-04`** | `test_tc_ca_ut_04_events_overflow_and_deadlock` | `SET_EVENT → WAIT_EVENT(PIPE_ISSUE=7)` 前端挂起；连续 16 次 `SET_EVENT` 溢出；无生产者的 `WAIT_EVENT` 死锁 | 前端事件停顿 `> 20` 拍；第 16 次 `SET` 抛 `CaEventOverflowError`；死锁立即抛 `CaDeadlockError` |
| **`TC-CA-UT-05`** | `test_tc_ca_ut_05_mxu_p1_2_closed_form_and_phys_k0_folding` | `MXU` 3 级 `mac_pe`（$D_{\text{pipe}}=3$）6 组全流水锚点（`26/29, 33/57, 150/174, 273/537, 570/594, 537/2073`）+ `rtl_cal` 串行预载 3 组锚点（`39/63, 188/284, 716/1100`） | `GEN1_4T (K0=8)` 与 `KV260_ITER1_K2 (K0=2)` `pipe_busy[MXU]` 逐拍匹配第五章闭式方程 |
| **`TC-CA-UT-06`** | `test_tc_ca_ut_06_ppu_store_bias_perch_res` | `PPU_STORE` 4×4 INT8 无偏置、带偏置、`Per-Channel (gran=1)` 且 `l1_zp_addr=0x0000` + `res_add=1` | `pipe_busy[PPU]` 精确等于 `259 / 267 / 275` 拍；`l1_zp_addr=0` 正常读入，总 L1 读行 `144` 行 |
| **`TC-CA-UT-07`** | `test_tc_ca_ut_07_axi_4kb_split_unaligned_cap_and_outstanding` | 跨 `4 KB` 边界拆包；非对齐 `addr=0x0010, len=512 B` 防 17-beat 上限；高延迟下 `outstanding=1 vs 8 vs 16` Little's Law 缩放 | 4 KB 边界拆为 2 笔合法突发；非对齐拆为 `496 B (16b) + 16 B (1b)` 且恒满足 `1 <= beats <= 16`；`o1 > 3×o8 >= o16` |
| **`TC-CA-UT-08`** | `test_tc_ca_ut_08_tma_copy_l1_disjoint_vs_same_bank_conflict` | `TMA_COPY_L1` 64 Lines：跨组 `BG0 → BG2`（`0x0000 → 0x1000`）vs 同组自碰撞（`0x0000 → 0x0041`） | 跨组精确 `66` 拍且 `0` 冲突；同组触发 `>50` 拍冲突停顿且 `pipe_busy[TMA_ST] > 120` 拍 |
| **`TC-CA-UT-09`** | `test_tc_ca_ut_09_vec_all_p1_vector_and_scalar` | 8 条 P1 `VEC_*`（`INT8/INT32` 向量、自动 `row_stride_lines=0`、`row_bcast=1`、1-Lane 标量模式）；注入 `VEC_REDUCE` 写 `S4` 且 `rows=2` | `VEC_ADD(INT8/INT32)` 精确 `18 / 10` 拍；标量 `2` 拍且 `0` L1 访存；`FMA+CAST+REDUCE+SFU` 合计 `63` 拍（当前 Iter-1 16-Lane 基线态；Wave 4 对齐 `2.1c` `8-Lane SFU` 后同步更新锚点）；非法归约抛 `CaIllegalInsnError` |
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

### 6.6 设计边界、已知局限（含 KV260 带宽诚实交底）与 `HW→SW` 爆炸半径

为了防止上下游工程师或外部评估者将当前建模边界误读为无条件精确物理特性，表 6-3 透明披露了本模块五项刻意取舍与已知局限——其中特别对 `PRESET_KV260_BOARD` 的 PS DDRC `10.0 GB/s` 宽松上界与 PL 侧真实物理端口上限（`1.6 / 6.4 GB/s`）的封顶机制做了完整交底。表 6-4 进一步按 `L0 / L1 / L2` 三级爆炸半径固化了上游硬件变更向 `verif/ca_model/` 与 `sw/common/hw_cost_primitives.py` 传导的联动与同步门禁清单。

**表 6-3：`CA Model` 当前阶段设计边界、已知局限与跨代演进路线表**

| 局限 / 取舍项 | 当前建模边界与量化影响 | 演进计划与触发条件 |
| :--- | :--- | :--- |
| **中途流式 `IFETCH` 仲裁简化** | `IFETCH` 在 `t=0` 统一扣减冷启动与指令字节账本，未逐拍模拟运行中途短突发取指与 `TMA_LD` 争抢共享读口（小模型引入 `-1.5% ~ -4.0%` 偏差） | `Iter-2A` 若大指令流视觉网络显示 `IFETCH` 抢道超 `3%`，可按 `4 KB InstBuf` 水位增补分段预取事件 |
| **`KV260_K2` 非 32 B 对齐 `TMA_ST` 尾拍** | `tma_st_serial_per_line` 按整 `32 B` L1 Line 折算，使 `n_tile = 48 B`（128b 仅 3 beats）偏保守约 `+15%` 写拍（在 `mlp_64x192x192` 跨块重叠下整网仅差 `-1.88%`） | `Phase 2A-1 (OPT-I2-03)` 落地 `16-beat` 长突发流式写出后该串行分支自动退役 |
| **`PRESET_KV260_BOARD` 的 `10.0 GB/s` PS DDRC 宽松上限** | `sku_config.py` 中 `axi_ddr_eff_bw_gbps = 10.0 GB/s` 仅为 ZynqMP PS 端 DDR4 控制器的宽松上限，**并非 PL 侧物理 AXI 端口峰值**；仿真实际吞吐严格受每口 `16 B/cyc`（128-bit）AXI 节拍率约束，真实端口上限为 `KV260_ITER1_K2`（`1×128b @ 100 MHz`）= **`1.6 GB/s`**、`KV260_ITER3A_K4`（`2×128b @ 200 MHz`）= **`6.4 GB/s`** | `G2-Board / Iter-3A` 实板采集 PS–PL 共享 DDR4 争用带宽后，按实测系数决定是否进一步收紧该上界 |
| **单核切片优先于 4 核 `L2/NoC` 争用** | 当前 `GEN2_20T` 已原生支持 `512 KB L1`、`32-Lane VEC`、`1250 MHz` 单核切片评估与 Roofline 拐点，尚未建模 4 核共享 `2 MB L2` 命中率、权重广播 NoC 与 `BARRIER` 慢核长尾 | `Gen-2` 多核设计冻结后，在 `engine.py` 外层叠加 4 核并发调度与 `Shared L2 / LPDDR5X` 仲裁层 |
| **一阶能耗模型尚未内嵌 CLI** | 当前 CLI 聚焦周期、带宽、L1 冲突与 `MFU`；系统功耗（`pJ/MAC + pJ/B_L1 + pJ/B_DDR + 静态泄漏`）目前在 [架构总览 §4](../../docs/architecture_rationale_4t_20t.md) 宏观核算 | `Iter-2A/2B` 接入 12nm/28nm 工艺与 KV260 实测功耗系数后，在 `CaSimResult` 扩展 `energy_uj / avg_power_w` 字段 |

**表 6-4：`HW→SW` 爆炸半径分级与 `CA Model` / `hw_cost_primitives.py` 联动同步清单**

| 硬件微架构变更类别 | 耦合等级 | `verif/ca_model/` 与共享原语库联动范围 | 必跑回归与重标定门禁 |
| :--- | :---: | :--- | :--- |
| SKU 规格参数调整（`phys_k0`、`freq_mhz`、`l1_kb`、`axi_data_bits`、`num_cores`） | **`L0`** | `sku_config.py` 与 `roofline.py` 自动从 `npu_sku_params.jsonc` 派生，0 行引擎逻辑改动 | `test_ca_model.py` + `roofline` 拐点断言 |
| 执行单元流水排空或访存 FSM 变更（如 `D_pipe`、`OPT-I2-04` 8 宏 `IBUF_A`、`PPU` 3 级、`TMA` 16-Outst） | **`L1`** | 同步更新 `sw/common/hw_cost_primitives.py`、`sku_config.py` 预设与 `engine.py` 周期分支；失效并重刷 `3.1 TacticCostCache` | 全量 RTL 重标定（`Iter-2A` 单点 `≤ 10%`、热点 `≤ 5%`）+ `run_all_tests.py` |
| 新增 ISA 指令、CSR 位域或异常中断位（如 `W4A8`、`2:4` 稀疏、`SW-ECO-01..03`、`Gen-2 BARRIER`） | **`L2`** | 扩展 `decoder.py` 译码/门控、`engine.py` 状态机与周期方程、本详设与 `test_ca_model.py`（Wave 4 同步核验 `per_channel` `PPU` 预载 `+2 n_t`、`OPT-I2-04` 预设与 `2.1c` `8-Lane SFU` 锚点对齐） | 全仓 `run_all_tests.py` + `4.1 / 1.2` 独立只读检视 + `5.1` 跨栈红队审计 |
