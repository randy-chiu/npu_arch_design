# 全栈测试与验证总设计文档：测试团队 4 席 Agent 分章设计

[TOC]

Status: **Stage 4 Verification Master / 测试团队总入口（按 `4.1 ~ 4.4` 四席分章 · 统一四段式闭环）**
Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [ISA v1.0 规范（架构 1.2 产出）](../arch/specs/npu_isa_v1.md) · [2. 芯片设计](chip_design_master.md) · [3. 软件设计](software_design_master.md) · **4. 测试设计（本页）** · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **阅读与写作规范**：本文档由 **测试团队 4 个专职 Agent 席位（`4.1 ~ 4.4`）** 按职责各自独立成章。每一章均遵循全项目统一的 **四段式闭环结构**：**① 职责与目标 → ② 验证分析、竞品取舍与核心风险 → ③ 核心结论与用例/门禁矩阵 → ④ 下一步工作计划**。所有专业术语在 HTML 站内均支持悬停释义与点击跳转至 [附录：术语表](glossary.md)。

---

## 零、 测试团队编队、三层验证蓝图与章节归属（4 席）

**表 0-1：测试团队 4 个专职席位分工、代码仓目录与本文档章节归属总表**

| 测试团队席位 | 核心负责对象与关键交付物 | 新仓目录 | 本文档章节与模块详设（LLD）入口 | 当前状态 |
| :--- | :--- | :--- | :--- | :---: |
| **4.1 芯片验证（HW DV）** | **独立开发 Bit-Exact `PV Model`**；7 模块隔离边界 L1 UT；L2 核级四模板全 19 条 ISA `ISG + SCB + AXI4 Checker`；6/6 硬件异常+软复位 RTL 闭环；Verilator 真实行/翻转覆盖率计分卡 | `verif/pv_model/`、`verif/ut/`、`verif/core_isg/` | **[第一章](#一-41-芯片验证hw-dv业界验证竞分6-组件选型与-l1l2-闭环平台)**<br>• **独立详设**：[4.1_hw_dv_lld.md](../verif/docs/4.1_hw_dv_lld.md)<br>• **覆盖率计分卡**：`build/coverage_report/scorecard.md` | Iter-1 全绿（Line `85.31%` / Toggle `66.42%` · **v1.3 完备标杆**） |
| **4.2 NPU 算子测试（Kernel QA）** | 单算子三维奇偶边界 Shape、非对齐尾块+64B `0xDE` 哨兵、极值压测；`PV == RTL(K0=8/2)` vs. 独立 `FP64 + Fraction` 56 组 0-ULP 交叉校验 | `verif/kernel_qa/` | **[第二章](#二-42-npu-算子测试kernel-qa单算子边界压测与独立-fp64-交叉校验)**<br>• **独立详设**：[4.2_kernel_qa_lld.md](../verif/docs/4.2_kernel_qa_lld.md) | Iter-1 `12/12`（56 组 RTL 0-ULP · **v1.3 完备标杆**） |
| **4.3 编译器测试（Compiler QA）** | 零共享 `GraphIR` 解释器等价性、可配置 PTQ/QAT 量化红线、**`23/23 (100%)` 静态门禁负面故障注入**、汇编↔反汇编↔PV 三角双射往返、**6 类大规模调度最优性/DDR 流量/L1 效率与实机 RTL 0-ULP 门禁** | `verif/compiler_qa/` | **[第三章](#三-43-编译器测试compiler-qa等价性量化红线与负面注入门禁)**<br>• **独立详设**：[4.3_compiler_qa_lld.md](../verif/docs/4.3_compiler_qa_lld.md) | Iter-1 `30/30`（23/23 负例 + 6 类调度最优性全绿 · **v1.5 完备标杆**） |
| **4.4 驱动与系统测试（Sys & E2E QA）** | **磁盘 `.onnx` → `npuc compile` CLI → `.npub` → 板级 Host CPU C Runtime (`npu_mlp_smoke` / `libnpu_runtime`) → `PVBackend == SimBackend(K0=8/2)` 真全栈 E2E**；48-bit `>4GB` DMA、双向 Cache 毒化与中途软复位 | `verif/e2e/` | **[第四章](#四-44-驱动与系统测试sys--e2e-qa用户态-hal-三端对拍与全栈端到端验收)**<br>• **独立详设**：[4.4_sys_e2e_qa_lld.md](../verif/docs/4.4_sys_e2e_qa_lld.md) | Iter-1 `WP-15b` + `WP-17a` (`12/12`) 全绿 · **v1.3 完备标杆** |
| **协同：`1.4 PPA 守护者`** | 归属架构团队，独立维护周期精确 **`CA Model`**（`verif/ca_model/`）与面向外部算法评估师的 `ca_model.cli` 离线剖析指南 | `verif/ca_model/` | [1. 架构设计 5.4 节](architecture_rationale_4t_20t.md#54-冻结交付四roofline-屋顶模型模块级-kge-预算与跨迭代-ppa-闭环) · [CA Model LLD](../verif/ca_model/p1_ca_model_lld.md) · [Iter-1 校准报告](../verif/ca_model/iter1_ca_calibration_report.md) | 24/24 `<15%` 校准完成 · **v1.3 完备标杆** |

### 0.1 全栈验证四项工程硬约束与三层闭环蓝图（L1 → L2 → L3）
1. **软件背景精简团队可控**：拒绝重型商业验证模板，复用 Python 生态与自研编译/模拟资产；
2. **零商业 EDA 仿真器 License 绑定**：95%+ 日常验证在开发机本地开源 `Verilator` 高速跑通，再进云端综合与 Kria KV260 实板；
3. **单一真源（SSOT）与 Bit-Exact 黄金对拍**：所有指令编码、CSR 与容差由 `arch/configs/npu_isa_v1.jsonc` 派生，严禁手写魔数；
4. **Dev / QA 独立并行**：QA 严格按冻结的 ISA/MAS/契约独立编写模型与用例，不照抄 RTL 或编译器源码。

![图 0-1：Edge-AI NPU 三层分层验证架构与 Python + Verilator 闭环平台](assets/npu_verification_arch.svg)

**表 0-2：Edge-AI NPU 三层分层验证体系总纲（L1 → L2 → L3）**

| 验证层级 | 被测边界（DUT / SUT） | 核心测试手段与重点猎杀 Bug | 归属席位 |
| :--- | :--- | :--- | :---: |
| **L3：全流程端到端级** | 编译器 + Host 驱动/Runtime + NPU 硬件（Verilator SoC / KV260 FPGA） | 覆盖算子级、子图级、整张 AI 计算图（YOLOv8s / 3B–10B LLM）；抓切分错、48-bit 截断、动态 `seq_pos`、Cache 脏数据与协同死锁 | `4.2 / 4.3 / 4.4` |
| **L2：核级 / 集群级** | `1× Global CSU + 1× NPU Core`（4T）与 `4× Core + Shared L2`（20T） | `ISG + PV Model + Epoch 字节级 SCB + cocotbext-axi + faxi`；轰炸 39 指令组合、5 管道并发、Event 竞争、4 级循环、L1 Bank 冲突与多核 `BARRIER` | `4.1`（协同 `1.4`） |
| **L1：内部模块级 UT** | 7 大硬件子模块独立单测（`CSU / Frontend / TMA / MXU / PPU / Vector / L1`） | 定向极端边界 + 轻量约束随机 + 随机 Valid/Ready 反压；抓尾块、舍入饱和、FIFO 满空、AXI 跨 4KB 与复位角例 | `4.1` |

---

## 一、 `4.1 芯片验证（HW DV）`：业界验证竞分、6 组件选型与 L1/L2 闭环平台

> **模块独立详细设计（Human-First LLD v1.3 完备标杆）直达**：[4.1 芯片硬件验证详设（verif/docs/4.1_hw_dv_lld.md）](../verif/docs/4.1_hw_dv_lld.md)

### 1.1 职责与目标
- **核心目标**：独立按 `ISA v1.0` 开发 Bit-Exact **`PV Model`**（黄金真值模型），搭建 L1 七模块 `cocotb` UT 与 L2 核级/集群级 `ISG + SCB` 自动化随机轰炸平台，交付 `SimBackend` DPI-C 外壳并执行 Vivado `xsim` 四态抽查，守住硬件功能与总线协议零缺陷底线。
- **权责边界**：`verif/pv_model/`、`verif/ut/`、`verif/core_isg/` 唯一 Owner；严禁参考 RTL 源码编写 `PV Model`。

### 1.2 业界 4 类验证方案竞分与 6 大子组件取舍（含 L2 微例走查）

#### （1）业界 4 类代表性芯片验证方案横向对比

**表 1-1：业界 4 类代表性芯片验证方案与开源生态横向对比**

| 验证方案 / 代表生态 | 核心语言与底座 | 核心优势 | 致命短板 / 工程税 | 匹配度 |
| :--- | :--- | :--- | :--- | :---: |
| **1. 商业大厂标准**（SV + UVM + VCS/Xcelium） | SV + UVM | 原生机器码极快、内置 SMT/SVA 与高速商业 VIP | License 昂贵；UVM 模板厚重；SV 写 W4A8/FlashAttn 参考极痛苦 | **低** |
| **2. 开源 CPU 随机指令**（`riscv-dv` / `FORCE-RISCV`） | SV/UVM 或 Python+C++ | “状态账本驱动 ISG + 行为级预演”方法学极佳 | 强绑 RISC-V 特权级/MMU/分支，与无 SU 的 5 管道张量 NPU 完全不匹配 | **仅借思想，严禁复用代码** |
| **3. 开源 NPU 标杆**（NVDLA & Gemmini） | CModel+UVM / Verilator | 独立 CModel、逐层 Tensor Dump、统一 Test Bundle 与 Verilator 回归成熟 | NVDLA 绑 VCS/UVM 且停在纯 CNN；Gemmini 绑 RoCC 缺独立 ISG | **中高（精准吸收模式）** |
| **4. 现代 Python 开源栈**（Verilator + cocotb + PyVSC） | Python (`pytest`) + C++ | 100% 开源免 License；原生直连 PyTorch/NumPy 与 PV Model | 跨 VPI 边界在千万拍整网回归偏慢（L3 必须切换纯 C++ Verilator Harness） | **极高（L1/L2 主选 + L3 C++ 补位）** |

#### （2）6 大核心验证子组件开源复用 vs. 自研取舍矩阵

**表 1-2：6 大核心验证子组件选型结论**

| 核心子组件 | 最终取舍结论 | 核心理由与工程权衡 |
| :--- | :--- | :--- |
| **1. RTL 仿真与 X 态检查** | **主选 `Verilator`（`--x-initial unique --x-assign unique`）+ 免费 Vivado `xsim` 四态抽查**（不用 Icarus） | 双随机初值对拍专杀漏复位 Bug；Vivado `xsim` 原生支持 SV-2012 真四态抽查闭环 |
| **2. 测试驱动与外壳** | **L1/L2 用 `cocotb` + `pytest`；L3 整图用纯 C++ Verilator Harness**（拒绝 `pyuvm`） | 兼顾 L1/L2 Python 敏捷开发与 L3 千万拍级整网吞吐 |
| **3. AXI4 模型与协议检查** | **复用 `cocotbext-axi` + 强制挂载 ZipCPU `faxi` AXI4 Protocol Checker** | 五通道独立随机背压（含 `W` 先于 `AW`、`B` 长延迟）+ 严拦跨 4KB / `VALID` 抖动 / `WLAST` 违规 |
| **4. ISG 随机指令生成** | **自研轻量 Python `npu_isg` + `PyVSC` 仅做单指令边界字段约束** | 确定性 Python 账本管序列拓扑与地址/同步，PyVSC 仅解单指令边界字段，避免 SMT 爆炸 |
| **5. Golden 参考模型** | **自研纯 Python `PV Model`（Bit-Exact）+ L3 独立 FP64 交叉验证** | 独立按 ISA 编写，配合 `4.2` 的 PyTorch/NumPy FP64 交叉校验打破同源共错 |
| **6. SCB 与覆盖率** | **自研 `npu_scb`（Epoch 分段 + 字节级 Shadow Memory）+ `PyVSC` / Verilator Coverage** | 按 AXI `B` 通道 + `WSTRB` 更新镜像，跨同步屏障逐字节比对（防同址 WAW 漏测与拆包崩坏） |

#### （3）L2 核级端到端微例走查（5 步闭环）
以 `TMA_LOAD_2D → MXU_GEMM(W4A8) → PPU_STORE → TMA_STORE_2D`（`M=13` 非对齐尾块、`N=32`、`K=64`、`INT8`、`stride=32B`，落盘 `416B`）为例：
1. **Step 1（ISG + PyVSC 出题 `seed=42`）**：读取 `npu_isa_v1.jsonc`，抽中 `M=13` 边界与 `-128/+127` 极值，确定性账本合法插入 `SET/WAIT_EVENT`，五通道注入 1–15 拍独立随机背压；
2. **Step 2（PV Model 预演 ~2 ms）**：验证零越界/死锁，记录每个 Epoch 结束时 `[0x8000_1000, +416B]` 的 Bit-Exact 预期字节镜像与 `ALL_DONE` 中断；
3. **Step 3（Verilator + `faxi` 运行）**：`cocotb` 写 `Global CSU` 门铃启动 DUT，`faxi` 全程监督零 AXI 协议违规；
4. **Step 4（Epoch 字节级 SCB 比对）**：Monitor 在 `B` 通道完成拍按 `WSTRB` 拼装拆包数据（如 `256B + 160B`），跨 Epoch 边界逐字节比对并查零挂起事务；
5. **Step 5（覆盖率累加或一键复现）**：全对累加 `PyVSC` + Verilator Line/Branch/Toggle 覆盖率；差 1 bit 当场报地址/Epoch/PC 并归档 `seed=42` 与 `.fst` 波形。

### 1.3 核心结论：L1 模块 UT 矩阵（`TC-HW-*`）与 L2 核级/集群级矩阵（`TC-CORE-*` / `TC-CLU-*`）

**表 1-3：L1 层 7 大硬件子模块独立 UT 测试用例矩阵（`verif/ut/`）**

| 被测硬件模块 | 用例编号前缀 | 重点覆盖的定向、边界与随机反压用例 | 通过标准 |
| :--- | :--- | :--- | :--- |
| **1. `Global CSU`** | `TC-HW-CSU-*` | AXI4-Lite MMIO 与只读自发现保护；48-bit `CSR_EXT_BASE` >4GB 拼接；多核派发/汇聚；单核退化与四核 `BARRIER` | 100% 符合 ISA 契约；异常后可软复位恢复 |
| **2. `Core Frontend`** | `TC-HW-FE-*` | 39 条全译码 + 非法/保留位非零 `IRQ_ILLEGAL_INSN`；4 级循环与 `cnt==0` 跳过；`@AGU` 乒乓；按值快照与 16×4b Event 满溢反压 | 发射/快照/跳变 100% 精确；零幽灵事件 |
| **3. `TMA_LD & TMA_ST`** | `TC-HW-TMA-*` | AXI4 非对齐、跨 4KB 拆包、乱序与背压；`Im2Col` 滑窗与 Zero-Pad；`KV_APPEND` 动态自增；全双工并发 | 与 PV **Bit-Exact 100%**；零 AXI 违规 |
| **4. `MXU`** | `TC-HW-MXU-*` | `MXU_GEMM` 多段累加与尾块；原生 `M=1` 折叠 GEMV；W4A8（`g=32/64/128`）随路反量化；双 Bank `ACC` 乒乓；`PHYS_K0=2/4/8` 一致性 | 累加结果与 PV **0 ULP 偏差** |
| **5. `PPU`** | `TC-HW-PPU-*` | `PPU_STORE` Bias/量化/舍入饱和/激活/残差融合；`ACC_RESCALE` 原地逐行与标量缩放；反压恢复 | 与 PV **Bit-Exact 一致** |
| **6. `Vector & SFU`** | `TC-HW-VEC-*` | 算术/`V_MASK` 无分支选择/`VEC_PERM`；FP32 树形 `VEC_REDUCE`；`VEC_SFU` 极值钳位与 `NaN/Inf`；Online Softmax/RMSNorm 微序列 | 落入 `npu_isa_v1.md` / `npu_isa_v1.jsonc` 数值容差 |
| **7. `L1 Crossbar`** | `TC-HW-L1-*` | 5 管道异 Bank 零停顿并发；同 Bank 冲突公平仲裁与反压零丢数；超物理容量触发 `IRQ_L1_OOB` | 零丢数/零覆写；越界异常 100% 确定 |

**表 1-4：L2 核级/集群级（含 20T Shared L2 与 PPA 性能红线）测试用例矩阵（`verif/core_isg/`）**

| 验证子域 | 用例编号前缀 | 重点测试用例设计 | 通过标准 |
| :--- | :--- | :--- | :--- |
| **L2 · 4T 单核随机与异常恢复** | `TC-CORE-ISG-*` | 5 管道随机混合流 + 五通道背压 + `faxi` + Epoch SCB；4 级循环/`@AGU`/16 槽 Event 压测；非法指令/L1 越界/AXI `SLVERR`/WDT 与**运行中途 Soft-Reset 后无缝承接下个任务** | 全 Seed Bit-Exact；零协议违规；软复位 100% 恢复 |
| **L2 · 20T 四核集群与 Shared L2** | `TC-HW-L2-*`<br>`TC-CLU-20T-*` | 4 核争抢 Shared L2、读合并与广播下**单核慢消费防死锁**；跨核一致性（`Core0 写 L2 → BARRIER → Core1 读 L2`）与 TP4/DP4 并发 | 与单核参考逐 bit 一致；零死锁与踩踏 |
| **L2/L3 · CA 对齐与 PPA 回归** | `TC-PERF-*` | 协同 `1.4`：CA 周期模型 vs. RTL 周期校准；双缓冲掩盖率、MXU MFU 与 AXI 有效带宽红线回归 | CA 误差 **`< 15%`**；隐蔽气泡跌破红线判 FAIL |

### 1.4 下一步工作计划与覆盖率退出门禁（`4.1 芯片验证`）
- **量化退出门禁**：冻结模块 **L1 行/分支覆盖率 ≥ 95%**（同步开 Toggle）、**L2 交叉覆盖（`Opcode × Dtype × Non-Aligned Tail × Backpressure`）= 100%**；上 KV260 前必过 Yosys 零 Latch、Vivado `xsim` 四态抽查与 CDC 审计。
- **迭代计划**：`Iter-0` 联签 `SimBackend` DPI-C ABI；`Iter-1` 交付 P1 `PV Model`、7 模块 L1 UT、`xsim` 冒烟与 `SimBackend`；`Iter-2A/2B` 补齐视觉/LLM 指令覆盖与万级 Seed 收敛；`Iter-3B` 验收 20T 四核集群。

---

## 二、 `4.2 NPU 算子测试（Kernel QA）`：单算子边界压测与独立 FP64 交叉校验

> **模块独立详细设计（Human-First LLD v1.3 完备标杆）直达**：[4.2 NPU 算子独立测试详设（verif/docs/4.2_kernel_qa_lld.md）](../verif/docs/4.2_kernel_qa_lld.md)

### 2.1 职责与目标
- **核心目标**：针对 `3.1` 交付的每个 Micro-Kernel 执行独立边界压测、极值数值轰炸与单算子 MFU 门禁验收，并通过 **独立 PyTorch/NumPy FP64 参考校验** 打破“`PV Model` 与 RTL 同源共错”的盲区。
- **权责边界**：`verif/kernel_qa/` 唯一 Owner；严禁复用 `3.1` 的算子代码或 `PV Model` 内部公式充当第三方真值。

### 2.2 同源共错与边界数值风险分析
1. **同源共错盲区**：如果 `1.2` 的规格书存在数学表述歧义，导致 `2.1`（RTL）和 `4.1`（`PV Model`）同时实现错，仅比对 `PV == RTL` 永远发现不了；必须引入完全独立的 PyTorch/NumPy FP64 参考（如标准 `torch.nn.functional.scaled_dot_product_attention`）做交叉验证。
2. **非对齐 Shape 与量化饱和角例**：端侧模型存在 `M=1/7/13`、`K=48/96`、全零/全负/极值 `-128/+127` 与 W4A8 极端 Scale；若只测 `64×64×64` 规整块，真实模型一跑就爆精度。

### 2.3 核心结论：单算子测试矩阵（`TC-E2E-OP-*`）与放行门禁

**表 2-1：`4.2 Kernel QA` 单算子边界与交叉验证用例矩阵（`verif/kernel_qa/`）**

| 用例编号 | 覆盖算子与测试维度 | 独立验证手段与通过标准 |
| :--- | :--- | :--- |
| **`TC-E2E-OP-01`** | Conv2D / DWConv / W4A8 Linear / FlashAttention / RMSNorm / RoPE / SwiGLU 边界 Shape（非对齐尾块、奇偶通道、极值） | `PV == Verilator RTL` 严格 **0 ULP（Bit-Exact）**；单算子 MFU 达标不退化 |
| **`TC-E2E-OP-02`** | **独立第三方 FP64 交叉校验**（含单层 Transformer Prefill + Multi-Step Decode `seq_pos=0..64`） | 与独立 PyTorch/NumPy FP64 + `fractions.Fraction` 独立量化规格校验器对比，误差严格落入 `npu_isa_v1.md` / `npu_isa_v1.jsonc` 容差内（INT8 定点严格 **0 ULP**） |

### 2.4 下一步工作计划（`4.2 NPU 算子测试`）
- **`Iter-0`**：与 `1.1 / 1.2` 联合确认 `arch/specs/npu_isa_v1.md` 与 `arch/configs/npu_isa_v1.jsonc` 数值容差红线与单算子 ULP 矩阵。
- **`Iter-1`**：已完成 MLP 4 个基础算子三维奇偶尾块与 `K0=8 / K0=2` 合计 56 组 Verilator RTL 0-ULP 签核（`12/12 PASS`）。
- **`Iter-2A / 2B / 3B`**：依次验收视觉 CNN、LLM 全家桶与 20T L2 All-Reduce 算子。

---

## 三、 `4.3 编译器测试（Compiler QA）`：等价性、量化红线与负面注入门禁

> **模块独立详细设计（Human-First LLD v1.3 完备标杆）直达**：[4.3 编译器独立测试详设（verif/docs/4.3_compiler_qa_lld.md）](../verif/docs/4.3_compiler_qa_lld.md)

### 3.1 职责与目标
- **核心目标**：为 `3.2` 编译器 3 个子 Agent 的全部 6 大 Pass 建立独立自动化回归门禁，覆盖图融合等价性、INT8/W4A8 量化掉点红线、**静态门禁负面注入测试**与 64-bit 汇编往返一致性。
- **权责边界**：`verif/compiler_qa/` 唯一 Owner；测试必须独立构造非法/极端输入轰炸编译器，而非仅跑编译器自带的几个冒烟例子。

### 3.2 编译器隐蔽错误与静态死锁漏检风险分析
1. **负面用例缺失导致硬件挂死**：如果编译器静态校验器（Pass 5/6）自己有 Bug，放过了 L1 越界、16 槽 Event 环路死锁或 `rsvd(0)` 非零位，硬件上板后会直接卡死；必须用**负面注入测试（Negative Testing）**故意构造违规 IR 验证编译器 100% 精准拦截。
2. **量化与分形打包位序错位**：W4A8 Per-Group Scale/ZP 重排一旦在 nibble 高低半字节或 `zp` 填充上错 1 位，整网 PPL 会直接崩塌；必须在编译期独立校验打包位序与量化掉点。

### 3.3 核心结论：编译器专项测试矩阵（`TC-NPUSW-*`）

**表 3-1：`4.3 Compiler QA` 编译器专项测试用例矩阵（`verif/compiler_qa/`）**

| 被测编译段 | 用例编号前缀 | 重点测试用例设计 | 通过标准 |
| :--- | :--- | :--- | :--- |
| **前端与量化（Pass 1–2）** | `TC-NPUSW-IR-*`<br>`TC-NPUSW-Q-*` | ONNX/GGUF 导入、Union-Find 无环切分（含跨 CPU 阻断与 Fork-Join）、Conv+BN/PPU 融合等价性；视觉 INT8 与 3B/10B W4A8 量化校准与位序对齐 | GraphIR 解释器余弦相似度 `> 0.9999`；视觉 Top-1/mAP 掉点 `< 1%`、LLM PPL 漂移 `< 0.3` |
| **调度与代码生成（Pass 3–6）** | `TC-NPUSW-CMP-*`<br>`TC-NPUSW-SIM-*` | **负面注入拦截**：故意注入 L1 OOM、Bank 冲突、`pp_xor` 非对齐、16 槽 Event 死锁/溢出、越权写 `RUNTIME` CSR 与 5 级 Loop；64-bit 汇编 ↔ 反汇编往返与 Fuzzing | 负面用例 100% 精准报错拦截；汇编往返逐位一致；0 未捕获崩溃 |

### 3.4 下一步工作计划（`4.3 编译器测试`）
- **`Iter-0`**：与 `1.3 / 3.2` 联合锁定量化评估脚本与负面注入用例清单。
- **`Iter-1`**：搭建汇编往返、SSOT 编码校验与静态死锁/越界负面注入回归套件。
- **`Iter-2A / 2B / 3B`**：验收 YOLOv8s、Qwen2.5-3B 全流程编译与量化门禁，以及 20T 多核切分维度守恒回归。

---

## 四、 `4.4 驱动与系统测试（Sys & E2E QA）`：用户态 HAL 三端对拍与全栈端到端验收

> **模块独立详细设计（Human-First LLD v1.3 完备标杆）直达**：[4.4 驱动与全栈端到端测试详设（verif/docs/4.4_sys_e2e_qa_lld.md）](../verif/docs/4.4_sys_e2e_qa_lld.md)

### 4.1 职责与目标
- **核心目标**：验证 Host CPU 侧 `Global CSU` 驱动与 Runtime 的系统级鲁棒性（48-bit DMA、异常与中途软复位、ARM PS–PL Cache 一致性），并用统一自包含 **Test Bundle** 执行 L3 全栈端到端三端 Bit-Exact 终验（`PVBackend == SimBackend == LinuxUioBackend`）。
- **权责边界**：`verif/e2e/` 唯一 Owner；同时统筹 PR/Nightly/Weekly 三级回归流水线与整网性能无退化签核。

### 4.2 系统级风险与 KV260 折叠核验证边界分析
1. **端到端软硬件协同方案（用户态 HAL + 3 级后端，无 QEMU）**：
   - 不引入低速厚重的 QEMU；Mac 仿真构建包通过抽象基类 `NpuHal` 同时编入 `PVBackend` 与 `SimBackend`（支持同进程内存级逐比特对拍，仿真期不跑 Linux 内核代码）；KV260 ARM64 真机包编入 `LinuxUioBackend + PVBackend`，在真机上实测 `/dev/uio0`、CMA 与 ARM Cache 刷洗。
2. **KV260 折叠核（`PHYS_K0=2/4`）与满血核（`PHYS_K0=8`）互补边界**：
   - 同一份 `.npub` 在仿真与 KV260 上零修改 Bit-Exact 通用；**但 KV260 验的是折叠网表与真实 PS–PL 系统交互，满血 `16×8×16` 网表的全量功能覆盖与 ASIC PPA 仍由 Verilator + Yosys 负责闭环，两者互补不可替代。**

### 4.3 核心结论：驱动与全栈整网测试矩阵（`TC-CPUSW-*` / `TC-E2E-GRAPH-*`）

**表 4-1：`4.4 Sys & E2E QA` 驱动、Runtime 与全栈整网测试用例矩阵（`verif/e2e/`）**

| 测试子域 | 用例编号前缀 | 重点测试用例设计 | 通过标准 |
| :--- | :--- | :--- | :--- |
| **Host 驱动（`Global CSU`）** | `TC-CPUSW-DRV-*` | MMIO 回环、SKU 自发现探测、**48-bit >4GB 高位基址映射**；IRQ/轮询切换；超时/非法指令异常注入与软复位恢复；ARM Cache Clean/Invalidate 压测 | 零内存泄漏/悬挂；异常注入 100% 恢复；零脏数据 |
| **Host Runtime 调度** | `TC-CPUSW-RT-*` | Test Bundle 加载、权重常驻 DDR、**LLM Decode 动态 `seq_pos`（`1→2048`）注入**；视觉 + LLM 多任务背靠背交替提交防上下文污染 | 多轮推理确定一致；上下文与 L1/CSR 零串扰 |
| **L3 全栈整网端到端** | `TC-E2E-GRAPH-*` | 视觉（ResNet/YOLOv8s 含 NMS）与 LLM（Qwen2.5-3B Prefill + 多步 Decode）纯 C++ Verilator Harness 回归；**`SimBackend` vs. `LinuxUioBackend`（KV260）同 Test Bundle 逐位对比** | 检测框/Token 与参考一致；三端 **Bit-Exact 100%**；MFU 无退化 |

### 4.4 下一步工作计划（`4.4 驱动与系统测试`）
- **`Iter-0`**：冻结统一 Test Bundle 封装格式（输入 + 权重 + `.npub` + 预期真值 + 元数据）。
- **`Iter-1`**：分两步签核 **`17a (PV == Sim)`** 与 **`17b (KV260 实板 UIO/CMA/Cache 100 MHz 冒烟)`**。
- **`Iter-2A / 2B / 3A / 3B`**：依次签核 YOLOv8s、Qwen2.5-3B、KV260 `PHYS_K0=4` 双模态实板终验及 20T 4 核整网验收。

---

## 五、 分级回归节奏、跨迭代签核台账与原始资料附录

### 5.1 三级自动化回归节奏
1. **PR Smoke（分钟级）**：影响半径内 L1 UT + L2 定向/少量随机 Seed + 编译器静态校验；
2. **Nightly（小时级）**：L2 万级 Seed 随机回归（含 Verilator `--x-initial unique` 双初值对拍）+ L3 算子/子图全栈回归 + `TC-PERF-*` 红线监控；
3. **Weekly Stress（长时压力）**：纯 C++ Verilator Harness 整网回归（`TC-E2E-GRAPH-*`）+ 20T 四核集群压力 + 失败 Test Bundle 自动归档。

### 5.2 测试团队分迭代验收与覆盖率签核台账（`4.1 ~ 4.4` 按迭代填充）

**表 5-1：测试团队跨迭代验收与签核台账骨架（待 `4.1 ~ 4.4` 实测回填）**

| 迭代节点 | `4.1` 芯片验证（HW DV）<br>`PV / L1-L2 覆盖率 / xsim` | `4.2` 算子测试（Kernel QA）<br>`ULP / 极值 / FP64 / MFU` | `4.3` 编译器测试（Compiler QA）<br>`量化掉点 / 负面拦截 / 往返` | `4.4` 系统测试（Sys & E2E QA）<br>`L3 三端 Bit-Exact / 异常恢复` |
| :--- | :---: | :---: | :---: | :---: |
| **`Iter-1`（MLP + `G2-Sim` 仿真闭环）** | **`PASS`**：PV `8/8`；L1 全 7 模块 + **`npu_kv260_top` 顶层壳冒烟 `8/8`**；L2 `60+20` Seeds + 6/6 异常+软复位 RTL `3/3`；**19/19 活性 ISA RTL 100%**；Verilator **Line `92.87%` / Branch `91.19%` / Toggle `69.31%`**（`core_frontend 97.59%`、`tma_top 90.14%`、`mac_pe` 三项 100%） | **`PASS`**：`8/8`（`K0=8/2` 双配置 **56 组 RTL 0-ULP** + `FP64/Fraction` 交叉校验 + 64B `0xDE` 哨兵） | **`PASS`**：`30/30`（**`23/23 (100%)` `CompilerError` 负面注入拦截** + 6 类调度最优性门禁同步 `D_pipe=3` + 三角双射往返） | **`PASS (G2-Sim)`**：`WP-15b` C++ E2E `1/1` + **`WP-17a` 磁盘 `.onnx` → `npuc` → 板级 Host C Runtime → `PV == Sim(K0=8/2)` `12/12` 0-ULP**（全仓 `scripts/run_all_tests.py` `183/183 PASS, 0 FAIL / 0 SKIP`）；`WP-17b` KV260 实板待购板后 `G2-Board` 签核 |
| **`Iter-2A`（视觉 YOLOv8s 闭环）** | `待 4.1 填充` | `待 4.2 填充` | `待 4.3 填充` | `待 4.4 填充` |
| **`Iter-2B`（Qwen2.5-3B + 4T PPA）** | `待 4.1 填充` | `待 4.2 填充` | `待 4.3 填充` | `待 4.4 填充` |
| **`Iter-3A/3B`（KV260 终验 + 20T）** | `待 4.1 填充` | `待 4.2 填充` | `待 4.3 填充` | `待 4.4 填充` |

### 5.3 附录：竞品与开源验证组件原始资料来源

**表 5-2：竞品与开源验证组件官方资料来源对照表**

| 开源组件 / 业界标杆 | 本文档对应角色与取舍结论 | 官方一手仓库 / 文档链接 |
| :--- | :--- | :--- |
| **Verilator** | L1/L2/L3 主力高速 RTL 仿真器（`--x-initial unique` 查未复位） | [verilator/verilator (GitHub)](https://github.com/verilator/verilator) |
| **cocotb** | L1/L2 Python 协程测试框架（配合 `pytest`） | [cocotb/cocotb (GitHub)](https://github.com/cocotb/cocotb) |
| **cocotbext-axi** | L2 AXI4-Lite Master + AXI4 虚拟 DDR RAM 与五通道随机背压 | [alexforencich/cocotbext-axi (GitHub)](https://github.com/alexforencich/cocotbext-axi) |
| **PyVSC** | L2 单指令边界字段约束随机求解与功能覆盖率统计 | [fvutils/pyvsc (GitHub)](https://github.com/fvutils/pyvsc) |
| **ZipCPU `wb2axip` (`faxi`)** | 外挂 AXI4 协议一致性检查器（严拦跨 4KB/握手违规） | [ZipCPU/wb2axip (GitHub)](https://github.com/ZipCPU/wb2axip) |
| **OpenHW `FORCE-RISCV` & `riscv-dv`** | 仅借鉴“状态账本 + 行为级预演”思想，不复用 RISC-V 代码 | • [openhwgroup/force-riscv](https://github.com/openhwgroup/force-riscv)<br>• [chipsalliance/riscv-dv](https://github.com/chipsalliance/riscv-dv) |
| **NVIDIA NVDLA & Gemmini** | 借鉴独立 CModel、逐层 Dump、Test Bundle 与 Verilator 回归 | • [NVDLA Primer](https://nvdla.org/primer.html)<br>• [ucb-bar/gemmini](https://github.com/ucb-bar/gemmini) |
| **Yosys / Vivado `xsim` / Kria KV260** | 综合零 Latch 审计、四态抽查与缩比核实板验证 | • [YosysHQ/yosys](https://github.com/YosysHQ/yosys)<br>• AMD Vivado ML / Kria KV260 (`UG1089`) |
| **AMBA AXI4 & 覆盖率工具** | L2 总线协议基准与 `verilator_coverage` 覆盖率统计 | Arm AMBA AXI4 Specification (`IHI 0022E`) |
