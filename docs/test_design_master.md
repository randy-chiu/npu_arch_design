# 4. 全栈测试与验证总设计：四块验证版图、双轨参考模型与总导航

[TOC]

Status: **L1 Verification Master / 测试团队 `4.1 ~ 4.4` 维护**
Scope: 全仓独立盲测体系统一基于 **纯 C++17 Verilator Harness（`npu_sim_bridge.cpp`）+ 内联 8 规则 `Axi4ProtocolChecker` + Python 3 标准库 `unittest`**（零商业 EDA License、零外部协程/VPI 性能税），覆盖从单模块 RTL 到磁盘 `.onnx → npuc → C Runtime → PV == RTL [== KV260]` 全栈闭环。
Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [ISA v1.0 规范](../arch/specs/npu_isa_v1.md) · [2. 芯片设计](chip_design_master.md) · [3. 软件设计](software_design_master.md) · **4. 测试设计（本页）** · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

---

## 1. 测试体系四大核心板块划分（MECE 架构视图）

端侧 NPU 全栈验证绝不仅仅是“给芯片、算子、编译器、驱动各配一份黑盒测试”，从第一性原理出发，要让软硬件在流片/上板前无盲区闭环，测试域必须清晰划分为**四大正交板块**，与左侧文档树 1-to-1 对应：

1. **板块一 · 核心参考模型与共享验证底座（裁判与标尺）**：
   - **功能黄金模型（`PV Model`）**：独立于 RTL 按 `ISA v1.0` 建模，裁决“电路与指令流算得对不对”（当前权威章节：[4.1 详设 §2](../verif/docs/4.1_hw_dv_lld.md#2-bit-exact-pv-model-与帧协议)，`WAVE-2B` 独立成册为 `verif/pv_model/p1_pv_model_lld.md`）；
   - **周期精确性能模型（`CA Model` + `Roofline`）**：独立模拟 5 管道/L1/AXI 拍数并与 Verilator PMU 校准，裁决“跑得快不快、距物理极限差多远”（独立成册：[p1_ca_model_lld.md](../verif/ca_model/p1_ca_model_lld.md) · [Iter-1 校准报告](../verif/ca_model/iter1_ca_calibration_report.md)）；
   - **共享验证底座**：C++17 `npu_sim_bridge`、内联 8 规则 `Axi4ProtocolChecker`、独立 `FP64 / Fraction` 数学真值引擎、单命令算子评测 Harness（`scripts/eval_kernel.py`）、唯一一键全仓回归（`scripts/run_all_tests.py`）及 RTL/SW 覆盖率采集器。
2. **板块二 · 分层独立盲测 QA（`4.1 ~ 4.4`，按被测边界逐层夹击）**：
   - `4.1` 芯片硬件验证（L1 七模块 + `npu_kv260_top` UT + L2 四模板 ISG/SCB + 覆盖率）；
   - `4.2` 算子独立测试（边界/哨兵 + `FP64/Fraction` 三方对拍 + Contract v2 盲测）；
   - `4.3` 编译器独立测试（图等价 + 量化红线 + `23/23` 负面注入 + 最优性与复杂切片）；
   - `4.4` 驱动与系统 E2E（磁盘 `.onnx → npuc → C Runtime → PV == RTL [== KV260]` + 脏 Cache 毒化）。
3. **板块三 · 研发白盒自测（`1.3 / 3.1 / 3.2a–c / 3.3`）**：由各模块研发维护在各自设计文档中，毫秒级守住内部算法分支与契约边界，并在本页第 3 章集中索引防遗漏。
4. **板块四 · 非功能专项与双阶门禁（防“仿真过、上板/流片爆”）**：独立考核无复位 X 态污染、互质双时钟 CDC、AXI 极端反压、性能/MFU 非退化、安全沙箱及 `G2-Sim/G2-Board`、`G3-RTL/G3-Tapeout`、`G4` 签核红线。

![图 1-1：Edge-AI NPU 三层分层验证架构与 C++17 Verilator + Python 闭环平台](assets/npu_verification_arch.svg)

**表 1-1：`4. 测试设计` 核心参考模型与分层盲测详设 1-to-1 路由总表（与左侧目录树一致）**

| 所属分组 | 文档入口（唯一权威详设） | 责任席位 | 源码目录 | 核心承载内容 |
| :---: | :--- | :---: | :--- | :--- |
| **核心参考模型** | **[4.0a 功能黄金模型详设 (PV Model)](../verif/docs/4.1_hw_dv_lld.md#2-bit-exact-pv-model-与帧协议)** | `4.1` | `verif/pv_model/` | 独立 5 管道异步按值快照 ISA 位精确模拟器、`pv_worker.py` 零拷贝 IPC 帧协议与 `TC-PV-01..08`（`WAVE-2B` 独立成册） |
| **核心参考模型** | **[4.0b 周期精确性能模型详设 (CA Model) ↗](../verif/ca_model/p1_ca_model_lld.md)**<br>└ [Iter-1 RTL 校准实测报告 ↗](../verif/ca_model/iter1_ca_calibration_report.md) | `1.4` *(架构协同)* | `verif/ca_model/` | 独立 5 管道/L1/AXI 周期模型、4T/20T Roofline 标尺、`TC-CA-UT-01..17` 与 24 点 PMU 校准报告 |
| **分层独立盲测** | **[4.1 芯片硬件验证详设 (HW DV)](../verif/docs/4.1_hw_dv_lld.md)** | `4.1` | `verif/{ut,core_isg}/` | 7 模块 + `npu_kv260_top` L1 UT（5 网表 + X-prop + 互质 CDC）、L2 四模板 ISG + `Axi4ProtocolChecker` 与覆盖率计分卡 |
| **分层独立盲测** | **[4.2 算子独立测试详设 (Kernel QA)](../verif/docs/4.2_kernel_qa_lld.md)** | `4.2` | `verif/kernel_qa/` | 奇偶尾块 + 64B `0xDE` 哨兵、`FP64/Fraction` vs `PV` vs `RTL(K0=8/2)` 56 次 0-ULP 对拍与 `eval_kernel.py` |
| **分层独立盲测** | **[4.3 编译器独立测试详设 (Compiler QA)](../verif/docs/4.3_compiler_qa_lld.md)** | `4.3` | `verif/compiler_qa/` | 零共享 `GraphIR` 解释器、PTQ/QAT 红线、`23/23` 负面注入、6 类最优性与 3 类复杂拓扑/零侵入原型切片 |
| **分层独立盲测** | **[4.4 驱动与全栈 E2E 详设 (Sys/E2E)](../verif/docs/4.4_sys_e2e_qa_lld.md)** | `4.4` | `verif/e2e/` | 磁盘 `.onnx → npuc → .npub → libnpu_runtime(C) → PV == Sim(K0=8/2) [== KV260]`、48b DMA 与双向脏 Cache 毒化 |

---

## 2. 四方独立真值与 PV / CA 双轨验证全景

为彻底打破“RTL 与 `PV Model` 同时误解规范导致互相吻合但算错”的同源共错盲区，全栈围绕底层 Verilator 真实 RTL 建立**四方独立真值双向夹击**与 **`PV`（功能）/ `CA`（周期）双轨正交闭环**：

```mermaid
flowchart LR
    ONNX[".onnx 模型 / 算子规格"] --> COMP["3.2 编译器<br/>输出 .npub 指令流"]
    ONNX --> REF["独立 FP64 / Fraction<br/>不碰 ISA 的纯数学真值"]
    COMP --> PV["PV Model (4.0a)<br/>纯功能 ISA 位精确仿真"]
    COMP --> RTL["Verilator 真实 RTL<br/>K0=8 / K0=2 物理电路"]
    COMP --> CA["CA Model (4.0b)<br/>五管道 + L1/AXI 周期仿真"]
    REF <-->|"防同源共错: 0-ULP / Cosine"| PV
    PV <-->|"功能对拍: 0-ULP + 6/6 故障"| RTL
    CA <-->|"性能校准: PMU 周期误差 <15%"| RTL
```

**图 2-1：`PV Model`（功能）、独立 `FP64 / Fraction` 数学真值与 `CA Model`（周期）围绕 Verilator RTL 的双轨闭环**

**表 2-1：`PV Model` 与 `CA Model` 定位、仿真机理与证伪基准对照表**

| 对比维度 | `PV Model`（[4.0a 黄金模型详设](../verif/docs/4.1_hw_dv_lld.md#2-bit-exact-pv-model-与帧协议) · `4.1`） | `CA Model`（[4.0b 独立详设](../verif/ca_model/p1_ca_model_lld.md) · `1.4`） |
| :--- | :--- | :--- |
| **仿真机理** | 严格按 `ISA v1.0` 逐条执行 64-bit 指令、Shadow CSR 快照、L1/ACC/DDR 字节算术、RNE/RTZ 舍入与 6 类异常；**不建模周期** | 解码同一份 `.npub`，仿真 5 管道并发、16-Bank L1 仲裁冲突、AXI4 4KB 拆包与 3 级 `mac_pe (D_pipe=3)` 拍数；**不计算张量数值** |
| **证伪基准** | **向上**对拍不碰 ISA 的独立 `FP64 / Fraction` 数学真值；**向下**对拍真实 Verilator RTL（`K0=8/2`）与 KV260 实板 `0-ULP` | **向下**对拍真实 Verilator RTL 硬件 PMU（`CSU_PERF_CYCLE / PIPE_BUSY[0..4]`），校准门槛单用例 `≤10%` / 均值 `≤5%`（Iter-1 均值 `3.08%`） |

---

## 3. 全仓测试用例总导航（参考模型 + 独立 QA + 研发白盒）

全部 `TC-ID` 五要素规格表遵守单一归属原则维护在各自 L2/L3 详设中，由 `scripts/check_workflow.py --check-tc-tables` 1:1 双向锁定（Iter-1 全仓 `python3 scripts/run_all_tests.py` 实测 **`232 / 232 PASS`, `0 FAIL / 0 SKIP`**；完整覆盖率快照归档于 [工程历史台账](engineering_ledger.md)）：

**表 3-1：全仓参考模型、独立盲测 QA 与研发白盒测试用例总导航表（12/12 详设 1:1 双向校验）**

| 测试板块 | 模块 / 责任席位 | 测试源码目录 | 唯一权威 `TC-ID` 明细表直达 |
| :--- | :--- | :--- | :--- |
| **核心参考模型** | `4.1` Bit-Exact `PV Model` | `verif/pv_model/` | [4.0a PV Model 详设 · 表 2-3 (`TC-PV-01..08`)](../verif/docs/4.1_hw_dv_lld.md#25-pv-model-白盒测试用例表) |
| **核心参考模型** | `1.4` 周期精确 `CA Model` | `verif/ca_model/` | [4.0b CA Model 详设 · 表 6-3 (`TC-CA-UT-01..17` + 24 点校准)](../verif/ca_model/p1_ca_model_lld.md) |
| **独立盲测 QA** | `4.1` 芯片 L1 UT + L2 ISG | `verif/{ut,core_isg}/` | [4.1 HW DV 详设 · L1 (41 定向×5 网表) / L2 (80 种子+7 故障)](../verif/docs/4.1_hw_dv_lld.md) |
| **独立盲测 QA** | `4.2` 独立算子 QA | `verif/kernel_qa/` | [4.2 详设 · 表 4-5 (`TC-KRN-01..14`, 含 56 次 RTL)](../verif/docs/4.2_kernel_qa_lld.md) |
| **独立盲测 QA** | `4.3` 独立编译器 QA | `verif/compiler_qa/` | [4.3 详设 · 表 6-5 (`TC-CMP-01..46`, 23 负例+3 切片)](../verif/docs/4.3_compiler_qa_lld.md) |
| **独立盲测 QA** | `4.4` 驱动与系统 E2E QA | `verif/e2e/` | [4.4 详设 · 表 6-2 (磁盘 `.onnx` → C Runtime → RTL)](../verif/docs/4.4_sys_e2e_qa_lld.md) |
| **研发白盒自测** | `1.3` 冻结 IR 与 Contract v2 | `sw/compiler/ir/` | [3.2 编译器总览 · 表 5-3 (`TC-IR-01..10`)](../sw/compiler/docs/3.2_compiler_overview_lld.md) |
| **研发白盒自测** | `3.1` NPU 算子微核库 | `sw/kernels/` | [3.1 详设 · 表 6-3 (`UT-KRN-00..16 & NEG`)](../sw/kernels/docs/p1_kernels_lld.md) |
| **研发白盒自测** | `3.2a` 编译器前端与量化 | `sw/compiler/tests/` | [3.2a 详设 · 表 7-3 (`UT-32A-01..21`)](../sw/compiler/docs/3.2a_frontend_quant_lld.md) |
| **研发白盒自测** | `3.2b` 编译器调度与 L1 规划 | `sw/compiler/tests/` | [3.2b 详设 · 表 7-6 (`TC-32B-01..26`)](../sw/compiler/docs/3.2b_scheduler_l1_lld.md) |
| **研发白盒自测** | `3.2c` 编译器代码生成与门禁 | `sw/compiler/tests/` | [3.2c 详设 · 表 6-4a/b (向量时钟/LICM/39 ISA)](../sw/compiler/docs/3.2c_codegen_npub_lld.md) |
| **研发白盒自测** | `3.3` Host Runtime & HAL | `sw/runtime/tests/` | [3.3 详设 · 表 6-3 (`UT-RT-01..09 & CLI`, ASan+UBSan)](../sw/runtime/docs/p1_runtime_hal_lld.md) |

---

## 4. 非功能专项与全周期双阶门禁（`G1..G4`）

**表 4-1：全周期验证与签核门禁矩阵（区分开源实测 `G3-RTL` vs. 商业流片后端 `G3-Tapeout`）**

| 门禁 | 触发里程碑 | 强制量化准出条件 |
| :---: | :--- | :--- |
| **`G1`** | Iter-0 冻结 | 39 条 ISA / SSOT / 跨模块契约冻结，`5.1` 前置审验 0 P0/P1（**已闭环**） |
| **`G2-Sim`** | Iter-1 仿真闭环 | `run_all_tests.py` `0 FAIL / 0 SKIP`、19/19 ISA + 6/6 异常双端 `PV==RTL`、Verilator 三维覆盖率上墙、Yosys `0 Latch / 0 Replacing memory`、CA `<15%`（**已闭环**） |
| **`G2-Board`** | Iter-1 实板核销 | KV260 `PHYS_K0=2 @ 100 MHz` 实测 `/dev/uio0`、CMA 48-bit 与 ARM64 Cache，`LinuxUioBackend == PVBackend` 0-ULP（待购板异步核销） |
| **`G3-RTL`** | **Iter-2B 开源闭环签核** | Verilator Line `≥ 95%` / Toggle `≥ 90%` / FSM `100%`；多 Seed `--x-initial unique` 0 污染；`ASYNC_AXI_CDC=1` 互质双时钟 + 内联 `Axi4ProtocolChecker` 0 违例；Yosys `0 Latch / ltp` 达标；YOLOv8s mAP `<1%`、Qwen2.5 PPL `<0.3`；KV260 Vivado `WNS ≥ 0` 与实板 `0-ULP` |
| **`G3-Tapeout`** | **商业 ASIC 流片后端签核** | *(接入 Foundry PDK 与商业 EDA 后执行)* DC/Genus + PrimeTime MMMC STA（含 Recovery/Removal）、UPF 多电源域隔离、DFT Scan/MBIST、SDF Min/Max 真四态 GLS 与 100% RTL-to-Netlist LEC |
| **`G4`** | Iter-3A 终验 | KV260 `PHYS_K0=4 @ 150–200 MHz` `WNS ≥ 0`、双模态（视觉 + LLM）实板与仿真逐字节 `0-ULP` |

- **三级自动化回归节奏**：PR 快测（分钟级：`python3 scripts/run_all_tests.py`）→ Nightly（小时级万级 Seed ISG + X-prop + 随机 DAG Fuzz）→ Milestone（整网 C++ Verilator Harness + KV260 长稳烤机）。
