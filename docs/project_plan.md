# 项目管理：团队分工、接口变更联动与分阶段闭环计划

[TOC]

Status: **Active / Living Plan（项目管理活文档总入口 · Iter-1 `G2-Sim` v2.3 契约 v2 加固与复杂切片收口 `PASS`：232/232 用例全绿 [Runtime 9 + Verilator L1 8 + Pytest 215，0 FAIL / 0 SKIP]、全仓 124/124 受管源码/测试文件头溯源 + 10/10 详设 `TC-ID` 用例总表自动校验全绿、5 项白盒契约 v2 [`op_contract.py`] + 图级联合 DP + Multi-Tile 条带级联 + 多消费者 L1 共享 + 3 类零侵入复杂切片压测闭环、RTL Line `92.87%` / Branch `91.19%`、SW Python `90.9%–93.7%` / C++ `89.01%`、Yosys `~1,821 kGE / 293 KB / mxu_top ltp=57/90`、CA 24/24 均值 `3.08%`、`5.1` 红队前置+终审双关 `PASS`）**
Master Navigation: **0. 项目管理（本页）** · [1. 架构设计](architecture_rationale_4t_20t.md) · [2. 芯片设计](chip_design_master.md) · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **各模块详细设计（LLD / MAS）直达路径**：所有独立席位详设均按归属域就近挂接在对应头部总设文档的表 0-1 中——[1. 架构设计](architecture_rationale_4t_20t.md)（`1.4` CA 详设与校准报告）、[2. 芯片设计](chip_design_master.md)（`2.1/2.2` RTL MAS）、[3. 软件设计](software_design_master.md)（`3.1` 算子、`3.2a/3.2b/3.2c` 编译器、`3.3` Runtime/HAL）、[4. 测试设计](test_design_master.md)（`4.1–4.4` 验证详设）、[5. FPGA 上板](fpga_bringup.md)（`2.3` KV260 详设）。
>
> **PM 核心看板速达**：① **当前进度甘特图（含红旗位置与 `G2-Board` 待购板标记）** → [第三章 · 图 3-1](#三-分阶段端到端迭代计划与并行依赖iter-0--iter-3)；② **全栈测试用例统计分析、结构占比与 11 份具体用例表直达入口** → [第五章 · 5.2(5)](#5全栈测试用例统计分析结构占比覆盖短板与具体用例表直达入口)；③ **首个真实算法用户可玩 Demo App（`Iter-2A` 视觉检测 Web App / `Iter-2B` 本地对话 App）** → [表 3-5 `WP-22-APP / WP-25-APP`](#iter-2a--iter-2bg2-sim--g3底座全流水化--视觉yolov8s--llm05b-先行--3b-切片与-4t-ppa)；④ **实测 PPA 看板与 23 项问题五维根因复盘** → [表 5-6b / 表 5-7e](#53-四大问题域分类归档台账设计类--微架构与-ppa-类--重要编码-bug-类--管理与分工类)。

---

## 一、 团队编队与职责分工（含 PM 项目经理 + 4 大团队 + 独立红队）

本项目目标是交付两代共架构的端侧 AI NPU：**Gen-1（4 TOPS，单核 `M0×K0×N0 = 16×8×16`，2,048 MAC @ 1.0 GHz，覆盖视觉 CNN 与 ≤3B LLM）** 与 **Gen-2（20 TOPS，4 核集群，8,192 MAC @ 1.25 GHz，覆盖多路视觉与 ≤10B LLM）**。

整个工程按 **1 名项目经理（PM）+ 4 大业务团队 18 个物理执行席位（架构 4 + 芯片 5 + 软件 5 [Iter-2B 起 `3.1` 拆 `3.1a/3.1b` 扩至 6] + 测试 4）+ 1 名独立红队审查，合计 20 个物理执行席位（对应 18 份 `agents/` 手册）** 组织运作。各团队对本领域的设计文档、代码实现和自测闭环负责；PM 负责统筹排期、跨团队协调、验收把关与每轮迭代主动复盘自进化。

### 1.1 全栈团队编队与职责总表

**表 1-1：全栈团队分工与角色总表（当前 20 个物理执行席位 / 18 份岗位手册 · Iter-2B 起 `3.1` 拆 `3.1a/3.1b`）**

| 角色 / 所属团队 | 子角色 / 席位 | 核心职责与主要产出 | 协作要点与注意边界 |
| :--- | :--- | :--- | :--- |
| **PM（项目经理）**<br>（总协调 · 1 名） | **主调度 Agent** | • 拆分任务、排定并行节奏、推动跨团队接口对齐与验收签核<br>• **实时记录项目进展与跨团队协调过程**<br>• **每轮迭代结束组织复盘**：总结每个 Agent 做得好与不好的地方，给出可落地的改进措施并跟踪到下一轮 | 不代替专业 Agent 写细节，重点守住依赖顺序、变更联动与进度透明（详见[第五章](#五-pm-过程管理进展记录协调台账与迭代复盘)） |
| **1. 架构团队**<br>（4 个席位） | **1.1 AI 算法分析师** | 持续跟踪行业主流及前沿 AI 算法模型，提前做理论 PPA 评估并精准定位软硬件瓶颈；站在客户需求视角主动暴露我方软硬件不足，提出架构、特性与规格演进建议（含目标模型拆解及 MXFP8/Q19 等新数据类型评估） | 拥有提案权与瓶颈举证权（硬件规格/SSOT 签核权归 `1.2`，软件契约签核权归 `1.3`）；与 `1.2 / 1.3` 双向联动研判友商与短板，提案入需求池不打断当前迭代 |
| | **1.2 芯片微架构 & ISA 架构师** | 顶层微架构、39 条 64-bit `ISA v1.0`、CSR 映射与数值契约，维护 `arch/configs/` 下硬件**单一真源（SSOT）**（`npu_isa_v1.jsonc` / `npu_sku_params.jsonc`）与 `G1.5 ECO`；**主动持续开展业界友商芯片竞分**（友商做了什么、我们为何要/不要），协同 `1.1` 与 `1.3` 研判友商行为与自身架构优劣势 | 预留 Gen-2 集群（`Shared L2` / `BARRIER`）及新 dtype 编码槽位；持续竞分并输出升级提案，与 `1.3` 联合评估新特性的软硬件适配代价 |
| | **1.3 软件与编译器架构师** | 冻结 `.npub` 二进制格式、Graph IR / Schedule IR、算子 **`TileSpec`** 契约、用户态 HAL 与 Host Runtime C API（维护软件契约 SSOT）；**主动持续开展业界编译器、运行时、推理框架与驱动生态竞分**，广泛搜集行业实践并持续演进软件架构 | 解耦软件内部 3 大块与测试团队；承接 `1.1` 的算法/客户软件瓶颈并与 `1.2` 反向协同；竞分升级结论先入需求池，仅在迭代规划/复盘节点经 PM 排期下发软件团队（不打断当前迭代） |
| | **1.4 PPA 量化守护者** | 维护周期精确 **`CA Model`**；Iter-0 制定 PPA 预算基线（面积/SRAM/主频/功耗/MFU/带宽）；每轮末尾复盘“实测 vs. 目标”差距并派发优化单 | 与负责功能对错的 `PV Model` 解耦，专门守住性能、面积和功耗不滑坡 |
| **2. 芯片团队**<br>（按 5 实体并行席执行） | **2.1 核内硬件 RTL（`2.1a / 2.1b / 2.1c` 三并行子席）** | 按物理耦合度拆为 3 个实体并行 Worktree 与独立详设（取代原虚设 7 席单 Agent 合班）：<br>• **`2.1a` 控制与前端**：`Global CSU` + `Core Frontend`<br>• **`2.1b` 访存与片上互联**：`TMA_LD/ST` + `L1 Crossbar`<br>• **`2.1c` 计算数据通路**：`MXU & Dual-ACC` + `PPU` + `VPU/SFU` | 先锁定跨子组 `p1_mas_pinlist.md` 握手信号，再 3 子席独立落盘详设与 RTL，彻底消除单 Agent 包办 7 模块的长尾瓶颈 |
| | **2.2 SoC 集成 & ASIC PPA 综合** | 顶层集成 `npu_top.sv`、时钟复位与 AXI 互联、Gen-2 `Shared L2`/NoC；用 Yosys + 开源标准单元库跑 **4T 完整规格（`16×8×16`）** 面积与关键路径综合 | 专注仿真顶层和 ASIC 综合 PPA，不背 FPGA 板级时序约束 |
| | **2.3 FPGA 物理实现与上板** | 使用同一份 RTL 源码传入折叠参数 `PHYS_K0=2`（Iter-1）/ `4`（Iter-3A），在 Vivado 中完成 KV260 工程、`.xdc` 约束、布局布线与上板调试 | 专注 KV260 板级连通与时序收敛（详见下文 1.2 节） |
| **3. 软件团队**<br>（3 大块 · 5 席，Iter-2B 扩 6 席） | **3.1 算子库**<br>*(Iter-1/2A 1 席；Iter-2B 起拆 `3.1a` 矩阵/W4A8 + `3.1b` 向量/FlashAttn)* | 编写各算子微内核模板（GEMM、Conv2D、W4A8、FlashAttention、RMSNorm、RoPE、SwiGLU）、Contract v2 5 项白盒契约与 Tier-1/Tier-2 `TacticPool` | 只管单个算子块内微核与白盒报价，不做全图切分和跨算子 L1 地址分配；Iter-2B 拆双席防 6 大 LLM 算子上下文过载 |
| | **3.2 编译器（3 个子 Agent 并行）** | 按 3 段流水线拆分：<br>• **前端与量化子 Agent**：`ONNX/GGUF → Graph IR`（导入、融合、INT8/W4A8 校准、4T/20T 切分）<br>• **调度与 L1 规划子 Agent**：`Graph IR → Schedule IR`（Tiling 决策、全图 L1 Arena 静态分配、Bank 错开、`@AGU`/Event 着色、死锁静态门禁）<br>• **代码生成与打包子 Agent**：`Schedule IR + 算子模板 → .npub`（64-bit 汇编/反汇编、分形权重重排打包） | 三段之间靠冻结 IR 契约单向传递，3 个子 Agent 可并行开发与单测（详见 1.2 节） |
| | **3.3 Host CPU 侧软件（1 席）** | 覆盖运行在 CPU 上的全部软件：<br>• **驱动与 HAL**：用户态 `NpuHal`（三后端）与 KV260 UIO/CMA 设备树 `.dts`<br>• **Runtime**：`.npub` 加载、KV-Cache 池、动态 `seq_pos` 更新<br>• **未来推理框架扩展**：预留对接 `llama.cpp` / ONNX Runtime EP / vLLM 的薄适配层 | 占 Host 代码约 85–90%，通过统一 HAL 在 Mac 仿真与 KV260 真板间无缝切换 |
| **4. 测试团队**<br>（4 个席位） | **4.1 芯片验证（HW DV）** | 独立开发 Bit-Exact **`PV Model`**（功能黄金真值）；7 模块 L1 `cocotb` UT；L2 核级 `ISG + SCB + cocotbext-axi + faxi`；Vivado `xsim` 四态抽查；维护 `SimBackend` DPI-C 外壳 | 不看 RTL 内部实现写独立参考模型和黑盒边界测试，严防同源共错 |
| | **4.2 NPU 算子测试（Kernel QA）** | 单算子边界 Shape、非对齐尾块、极值压测；`PV` vs. 独立 PyTorch/NumPy FP64 精度与 ULP 校验；单算子 MFU 门禁 | 确保每个微内核模板在进入整图编译前已独立验收通过 |
| | **4.3 编译器测试（Compiler QA）** | 图融合等价性、量化掉点门禁（Top-1 <1%、PPL <0.3）、**负面注入测试**（验证静态门禁拦截 L1 越界与 Event 死锁）、汇编往返与 Fuzzing | 覆盖编译器前端/调度/代码生成全段回归 |
| | **4.4 驱动与系统测试（Sys & E2E QA）** | 48-bit DMA、异常注入与中途软复位、PS–PL Cache 一致性；用统一 Test Bundle 执行 L3 端到端 Bit-Exact 验收 | 负责每个迭代阶段的整机端到端准出签核 |
| **独立红队**<br>（1 名） | **5.1 对抗审查 Agent** | 独立于所有执行团队，在 `G0/G1/G2/G3/G4` 闸门前专挑漏洞（逻辑冲突、隐藏串行依赖、边界漏测、术语不清） | 拥有独立驳回权，P0/P1 未清零不得过闸 |

### 1.2 关键协作机制说明（就近展开）

在团队分工确定后，有 4 个容易混淆的跨团队机制在这里提前讲清楚，避免后续协作踩坑：

1. **软件团队内部：算子库与编译器怎么配合，才不会互相卡住？**
   - 通过架构团队冻结的 **`TileSpec` 契约** 实现严格单向解耦：
     - **编译器调度子 Agent（3.2 中段）** 负责“做决策”：按 Roofline 代价模型决定每层切多大块（`M_t / N_t / K_t`）、给每块分配哪个 L1 地址和 Bank Group、以及算子间的同步事件；
     - **算子库 Agent（3.1）** 负责“写模板”：接收合法的 `TileSpec` 参数，输出块内极致流水（双缓冲、`@AGU` 自动步进、5 管道并行）的参数化微内核模板与资源占用约束。**禁止反向修改 `TileSpec` 契约**。
2. **测试团队与 Host CPU 团队怎么配合做端到端仿真？（为什么不用 QEMU？）**
   - 如果用 **QEMU + Verilator** 跑完整 Linux 内核再驱动 RTL，搭建慢、调试重且仿真速度极低。我们采用 **“用户态 HAL + 3 级后端（运行时多态）”**：
     - Host Runtime 核心代码统一调用位于**用户态**的 8–10 个极薄 HAL 原语（`alloc_ddr / memcpy / mmio_rw / wait_irq / cache_sync / get_phys_addr / reset / read_perf`），在接口处按运行时参数分叉进入 3 套后端：
       - **Mac 开发机仿真构建包（1 份二进制）**：同时编入 **`PVBackend`**（调用 HW DV 开发的 `PV Model`）和 **`SimBackend`**（通过 DPI-C 调用 Verilator 编译的真实芯片 RTL），支持单进程内动态切换并逐比特对拍；**仿真期不跑 Linux 内核驱动代码**。
       - **KV260 ARM64 真机构建包（1 份二进制）**：编入 **`LinuxUioBackend`**（访问 Linux 内核自带 `uio_pdrv_genirq` 的 `/dev/uio0` + CMA 连续物理内存 + ARM Cache 刷洗）和 **`PVBackend`**。内核态极薄的 UIO/设备树层在 **Iter-1 末尾首次上 KV260 真板** 实测验证。
   - **DPI-C 交接契约**：`3.3 Host CPU 软件` 负责 HAL 接口和后端调用封装，`4.1 HW DV` 负责 `SimBackend` 底层 C++ DPI-C / AXI 桥接，双方在 Iter-0 锁死 C ABI、内存读写与中断回调约定。
3. **芯片团队：为什么 KV260 上板要折叠阵列，软件要不要跟着改？**
   - 主产品统一采用 **`M0×K0×N0 = 16×8×16`** 记法（单核 2,048 MAC）。KV260（XCK26：1,248 DSP48E2、117K LUT、2.9 MB 片上 SRAM）放不下完整 2,048 MAC，因此上板时**保持 L1（256–512 KB，16 Bank）与 `M0×N0 = 16×16` 完整规格不变**，仅通过同一份 RTL 顶层的编译期参数 `parameter PHYS_K0 = 2`（Iter-1 冒烟）或 `4`（Iter-3A 验收）静态综合出 `16×2×16` / `16×4×16` 阵列，MXU 硬件状态机自动多拍时分复用吃掉逻辑指令。这样**同一份 RTL 源码和 `.npub` 二进制文件无需修改即可在仿真和 KV260 上逐比特通用**。
   - 注意：**KV260 验证折叠网表与真实 PS–PL 系统交互，完整 `16×8×16` 规格的功能全量覆盖与 ASIC PPA 仍由 Verilator 和 Yosys 负责闭环**，两者互补。
4. **架构团队 `CA Model` 与测试团队 `PV Model` 各自管什么？**
   - **`PV Model`（HW DV 拥有）**：只管“算得对不对”（逐比特功能真值，速度快），用来给 RTL、算子库、编译器和实板对拍；
   - **`CA Model`（PPA 守护者拥有）**：管“跑得快不快、有没有气泡”（周期精确性能模型），每轮迭代与 RTL 实测对齐（要求周期误差 `<15%`），定位带宽/流水瓶颈。

---

### 1.3 多 Agent 物理隔离执行铁律（Google Antigravity New Worktree Mode · 绝对禁止 PM 一人包办）

- **PM（0.1）绝对禁止越位包办**：PM 仅负责排期、任务派发、契约对齐、门禁审核、分支合入与量化复盘，**唯一允许直接修改的文件仅限 `docs/project_plan.md`、`docs/README.md`、各域顶层总设表 0-1、`README.md`、`AGENTS.md`、`agents/` 角色手册、`docs/assets/` 统计图表与 `scripts/` 治理脚本**；严禁 PM 代写任何业务模块 LLD/MAS、RTL、算子、编译器、Runtime、PV/CA 或测试代码，严禁 PM 在同一上下文自写自审冒充 `5.1 独立红队`。
- **架构师 Stage 1 会签机制（防执行席位擅自定策略）**：`1.1 / 1.2 / 1.3` 在 Iter-0 之后绝不“休眠”——每轮 Stage 1 详设评审时，凡涉及量化/精度策略由 `1.1` 会签、硬件微架构/参数由 `1.2` 会签、对外 CLI/API/IR 契约由 `1.3` 会签（重大策略选项一律经 PM 报人类拍板）。
- **强制独立 Agent + Git Worktree 细粒度隔离**：每轮迭代必须在 **Google Antigravity（New Worktree Mode）** 下按独立职责席位拉起独立会话与分支（芯片按 `2.1a / 2.1b / 2.1c / 2.2 / 2.3`、软件按 `3.1 / 3.2a / 3.2b / 3.2c / 3.3`、测试按 `4.1 / 4.2 / 4.3 / 4.4`、建模 `1.4`、只读审查 `5.1`），严守目录边界，杜绝多席位合班写大杂烩详设。

### 1.4 全栈交付物消费者画像与“客户视角章节”强制矩阵（SDK & IP Product Matrix）

在真实商业芯片与 SDK 交付中，必须明确区分**“直接交付给外部客户/使用者的产品模块”**与**“纯内部工程子模块”**。凡外部客户会直接操作、调用或集成的模块，其设计文档**必须设立独立的《客户 / 用户使用指南》章节**（站在客户角度讲清敲什么命令、调什么 API、怎么配参数、看什么输出、如何排障）：

**表 1-2：全仓模块目标使用者画像与客户视角文档要求矩阵**

| 模块 / 交付物 | 交付形态 | 真实项目中的直接使用者 / 消费者 | 是否面向外部客户？ | 详设文档强制包含的《用户视角章节》内容 |
| :--- | :--- | :--- | :---: | :--- |
| **`3.2` NPU 离线编译器** | `npuc` CLI (`sw/compiler/cli.py`) & `.npub` | **客户算法部署工程师 / 模型优化工程师** | **是（核心客户工具）** | `npuc compile / inspect / disasm` 全参数、可选量化开关（`mse/percentile/minmax`、QAT）、`calib.json` 示例、精度掉点与报错排障表 |
| **`3.3` Host Runtime & HAL** | `libnpu_runtime` C SDK + `npu_mlp_smoke` + UIO/DRM 驱动 | **客户嵌入式 C/C++ 应用工程师 / 系统 BSP 工程师** | **是（核心板端 SDK）** | 5 步标准 C API 集成代码范式、零拷贝 DMA 绑定、`npu_mlp_smoke` 命令行验板、多线程安全约定、`NPU_ERR_*` 错误码排障表 |
| **`3.1` NPU 算子微内核库** | `MicroKernelTemplate` + `TileSpec` + `registry.py` | **高阶客户自定义算子（Custom Op）开发工程师**（类比 Ascend C / CUTLASS） | **是（高阶扩展 SDK）** | 如何基于只读 `TileSpec` 编写并注册自定义微核、双缓冲事件守恒规则、单算子 0-ULP 与 MFU 验证命令 |
| **`2.3` FPGA 原型套件** | `fpga/kv260/` Vivado `.tcl` + `.bit.bin/.dtbo` + 上板脚本 | **板卡硬件评估客户 / 系统联调与现场 FAE 工程师** | **是（硬件评估交付）** | KV260 开箱配件核对（12V/3A 电源等）、x86 Vivado Basic 出流命令、Ubuntu Overlay 加载、实板冒烟与硬件挂死排障手册 |
| **`2.2` SoC 顶层硬件 IP** | `npu_top.sv` 可综合 RTL IP 核 | **外部 SoC 芯片客户集成工程师**（IP 授权交付场景） | **是（硬件 IP 交付）** | 顶层综合参数配置表、时钟与上电/软复位排空序列、AXI4 Master / AXI4-Lite Slave / IRQ 总线挂载约束与综合检查命令 |
| **`1.4` 周期性能评估器** | `python3 -m verif.ca_model.cli` | **无板早期评估客户 / 算法选型架构师** | **是（早期评估工具）** | 无硬件条件下输入 `.npub` 切换多 SKU 评估帧率/周期、5 管道忙碌度、MFU 与 L1 冲突瓶颈报告解读 |
| **`2.1a/b/c` 核内子模块 RTL** | `rtl/{global_csu,core_frontend,tma,l1_xbar,mxu,ppu,vector}/` | 内部 `2.2` SoC 集成与 `4.1` 芯片 DV | 否（核内微架构） | 跨模块 `valid/ready` Pinlist 精确时序契约、FSM 状态机与微架构不变量 |
| **`4.1–4.4` 自动化验证套件** | `verif/` + `scripts/run_all_tests.py` | 内部芯片 DV / 软件 QA / CI 研发工程师 | 否（内部质量门禁） | 一键回归运行命令、随机种子扩展、覆盖率计分卡生成与失败波形/日志排障指南 |
- **分级决策升级链（Agent → PM → 人类）**：任何团队 Agent 在做概要方向性设计（HLD）或编码级详细设计（LLD）遇到拿不准之处，**先停下来咨询 PM**；PM 若按冻结基线仍拿不准，**必须停下来问人类（用户）拍板**，绝不擅自作主。
- **环境阻塞立即停下汇报**：若任何运行环境无法派发具备本地仓库读写权限的独立 Agent，PM **必须立刻停下来汇报用户**，绝不允许擅自退化为主 Agent 一人单干。

---

## 二、 跨团队协议与接口变更影响矩阵

团队变多后，最怕“某个团队改了一个字段或参数，下游却不知道跟着改”。下表锁定全项目 **9 类跨团队共享协议与边界**：**只要左侧协议发生变化，Owner 必须在提交前触发右侧所有团队的同步修改与验证门禁，PM 负责核对闭环。**

**表 2-1：跨团队共享协议/接口与变更同步影响矩阵**

| 共享协议 / 接口 / 参数 | 唯一真源位置（SSOT） | 唯一 Owner | 一旦变更，必须同步修改的团队 / Agent | 同步验收门禁 |
| :--- | :--- | :--- | :--- | :--- |
| **1. `ISA v1.0` 指令编码 / 位域 / `rsvd(0)` / 预留槽** | `arch/configs/npu_isa_v1.jsonc` | `1.2 芯片微架构 & ISA 架构师` | **全栈联动**：`2.1a/b/c` 译码与执行 RTL、`2.2` SoC 顶层、`3.1` 算子模板、`3.2` 编译器后端编码、`4.1` PV Model & ISG、`4.3` 汇编往返测试、`1.4` CA Model | `gen_ssot_headers.py` 一致性通过 + `PV == RTL` 回归 |
| **2. MMIO / IRQ / 48-bit DDR 地址映射** | `arch/configs/npu_isa_v1.jsonc` & `arch/specs/npu_isa_v1.md` (§2.3) | `1.2 芯片微架构 & ISA 架构师` | `2.1a Global CSU`、`2.2 SoC 集成`、`2.3 FPGA BD/.xdc`、`3.3 Host 驱动 & .dtsi`、`4.1 SimBackend`、`4.4 Sys QA` | 48-bit 高位寻址 + 中断锁存/软复位排空用例通过 |
| **3. L1 Bank 块分区映射 & `pp_xor` 对齐规则** | `arch/configs/npu_sku_params.jsonc` & `rtl/docs/p1_mas_pinlist.md` | `1.2`（与 `2.1b L1 Crossbar` 联签） | `2.1b L1 Crossbar / 2.1a Frontend`、`3.2b l1_allocator`、`1.4 CA Model`（冲突建模）、`4.3 静态越界检查` | L1 并发无冲突测试 + `CA` 冲突率偏差达标 |
| **4. 数值契约（定点 RNE/RTZ / 饱和 / W4A8 解包 / SFU 容差）** | `arch/specs/npu_isa_v1.md` (§3.3/§5) & `arch/configs/npu_isa_v1.jsonc` | `1.1 AI 算法分析师` + `1.2` | `2.1c MXU / PPU / VPU`、`3.1 算子库`、`3.2a 编译器量化`、`4.1 PV Model`、`4.2 Kernel QA`（FP64 交叉校验） | `PV == RTL` 0 ULP + 独立 FP64/`Fraction` 误差达标 |
| **5. 算子 5 项白盒契约 v2 & `TileSpec / TensorBinding`** | `sw/compiler/ir/op_contract.py` & `sw/compiler/ir/schedule_ir.py` | `1.3 软件与编译器架构师` | `3.1 NPU 算子库`、`3.2b/3.2c 编译器调度与代码生成`、`4.2 Kernel QA`、`4.3 Compiler QA` | 阶段 0 `5.1` 前置审验 + 单算子模板/复杂切片压测全绿 |
| **6. `.npub` 二进制容器格式** | `sw/compiler/ir/npub_format.py` & `sw/runtime/include/npu_npub.h` | `1.3 软件与编译器架构师` | `3.2c 编译器打包`、`3.3 Host Runtime 加载器`、`4.4 Test Bundle 加载器` | Header/Payload 双 CRC32 与 64B 对齐自动化回归 |
| **7. 用户态 `NpuHal` / Runtime C API / Sim 桥接 ABI** | `sw/runtime/include/npu_hal.h` & `sw/runtime/hal/npu_sim_bridge.h` | `1.3`（`4.1` 联签桥接 ABI） | `3.3 Host 驱动(3 后端)`、`4.1 HW DV (npu_sim_bridge)`、`4.4 Sys QA`、未来推理框架 Adapter | Mac 仿真包与 KV260 真机包双编译通过 |
| **8. FPGA 折叠参数 `PHYS_K0`（`2 / 4 / 8`）** | `rtl/include/npu_sku_params.svh`（由 SSOT 派生） | `2.3 FPGA`（`1.2` 审批） | `2.1c MXU` 时分状态机、`2.2 Verilator 双配置`、`1.4 CA Model` 周期折算系数、`5. FPGA 文档台账` | `PHYS_K0=2/4/8` 仿真结果逐比特一致 |
| **9. Gen-2 `Shared L2` 与多核 `BARRIER` 协议** | `arch/specs/npu_isa_v1.md` (§5.4 P3 `BARRIER`) & `npu_sku_params.jsonc` | `1.2 芯片微架构 & ISA 架构师` | `2.1a Global CSU`、`2.2 Cluster NoC/L2`、`3.2 TP4/DP4 切分`、`3.3 多核提交`、`4.1` 集群压力测试 | 4 核一致性 + 防慢核死锁测试通过 |
| **10. 微架构流水级数 / 启动排空拍数** | `rtl/docs/2.1*_lld.md` & `rtl/include/npu_sku_params.svh` | `2.1`（`1.2` & `1.4` 联签） | `2.1`（RTL + MAS 闭式周期公式）、`1.4 CA Model`（24 点重标定）、`3.2b cost_model.py`、`4.1 HW DV`（背靠背冒险与 MFU 非退化）、**`4.3 Compiler QA`（CA 周期门限同步）** | `python3 scripts/run_all_tests.py` 全仓 `rc=0` + `CA vs. RTL < 15%` + Yosys `ltp` 通过 |

### 受控变更流程（`G1.5 ECO`）
- **允许范围**：`Iter-0` 冻结后，**禁止静默修改已冻结的 64-bit 指令编码**。仅允许向后兼容的参数级微调（如 FIFO 深度、AXI Burst 长度、Bank 映射调整）。
- **审批与执行**：提出方提交变更影响清单（按表 2-1 列出全部受影响席位，并按**表 2-2**量化硬件→软件爆炸半径）→ **架构 / 芯片 / 软件 / 测试四方 Owner 联签** → 一次性刷新 SSOT 文件 → PM 派发同步任务并登记到[第五章协调台账](#五-pm-过程管理进展记录协调台账与迭代复盘)。若涉及破坏性 ISA 编码变更，必须升级至主架构师重新走 `G1` 评审。

### 2.2 硬件微架构 PPA 变更对软件全栈的量化耦合与爆炸半径矩阵（HW → SW Blast Radius）

在自定义 AI NPU 中，硬件与编译器/算子库存在结构性耦合（例如 `PPU` 硬件级序决定了哪些后处理可零开销融合、`L1` 4-BG 结构决定了双缓冲排布）。为防止未来基于 PPA 做微架构调整时引发不可控的软件大返工，下表按 **爆炸半径三级分类（L0 SSOT 自动吸收 / L1 局部单组件调整 / L2 跨全栈重构红线）** 量化每一类硬件变更的软件影响清单；**凡发起任何硬件 PPA 调整提案，必须先查此表附带量化软件返工成本，经收益/代价权衡后方可立项**：

**表 2-2：硬件微架构 PPA 变更对软件全栈（`3.1 / 3.2a / 3.2b / 3.2c / 3.3 / 1.4 / 4.x`）的量化耦合与爆炸半径矩阵**

| 硬件变更维度（典型 PPA 调整场景） | 耦合级别 / 爆炸半径 | 受影响软件/验证组件清单 | 量化改造成本与隔离机理 |
| :--- | :---: | :--- | :--- |
| **1. `PHYS_K0` 折叠（`8/4/2`）、`L1` 容量（`256→512 KB`）、AXI 带宽（`128→256b`）、主频** | **L0 · 零代码变动** | 仅 `arch/configs/npu_sku_params.jsonc` | **~0 人日**：全栈由 SKU SSOT 动态读取，`.npub` 对 `PHYS_K0` 零字节修改通用 |
| **2. 硬件流水级数 / 启动排空拍数（如 MXU 3 级 `mac_pe` `D_pipe=3`、TMA `Outstanding=16`）** | **L1 · 低（仅代价模型）** | `1.4 CA`、`3.2b cost_model`、`4.1` 周期断言、`4.3` CA 周期门限 | **~0.5 天**：仅改解析周期方程、CA 重标定与 `4.3` 基线同步；**0 影响功能正确性与 `3.1 / 3.2a / 3.2c / 3.3`** |
| **3. 新增正交数据类型 / 量化粒度（如 `UINT8`、`W4A8`、`FP16/BF16`）** | **L1 · 中（增量扩展）** | `3.2a` 量化、`3.2b` 权重打包、`3.1` 新增策略、`4.1/4.2` | **~2–3 天/类型**：ISA 已预留 `dtype[3:0]` 槽位，增量注册新 Tactic，不破坏既有 INT8 路径 |
| **4. 增删 `PPU` 硬件融合能力或改动级序（如增加出站 `FP16`、或改 `Act → Res` 为 `Res → Act`）** | **L1–L2 · 中高** | **`3.2a` 融合规则（强耦合）**、`3.1` PPU 发射、`4.1 PV`、`4.2/4.3` | **~1–3 天**：增能力为增量扩展；**若反转既有级序则会破坏所有已融残差图等价性（严禁轻动）** |
| **5. `LUT_SRAM` Bank 数 / `SFU` 硬件函数集增减（`exp/silu/rsqrt`）** | **L1 · 中（增量）** | `3.2b` `LUT_SRAM` 分配、`3.1` 向量/SFU 策略、`4.1 PV`、`4.2` ULP | **~1–2 天**：由 `OpContract` 资源清单隔离，仅改对应非线性算子策略与 LUT 槽表 |
| **6. `ACC` 容量/单双口形态（如 `32 KB` 双 Bank 单口 → 拆奇偶子宏降 `acc_en=1` 拍数）** | **L1 · 低中** | `3.2b` 容量上限与代价模型、`1.4 CA` | **~0.5–1 天**：若地址映射 `0xC000/0xC800` 保持兼容，则仅改容量/周期常数；若变地址则升 L2 |
| **7. `L1` Bank Group 数（`4-BG`）或 `pp_xor` 地址映射公式变更** | **L2 · 高（红线）** | `3.2b` `l1_allocator` & 冲突模型、`3.1` `BG` 布局、`1.4 CA`、`4.3` 负测 | **~3–5 天**：动摇全部双缓冲无冲突不变量与 4-BG 隔离假设，非重大 PPA 收益严禁改动 |
| **8. 原子阵列几何 `M0×K0×N0 = 16×8×16` 或 6D 分形权重排布变更** | **L2 · 极高（全栈级影响）** | **全栈重写**：`3.2b weight_packer/tiler`、`3.1` 全量算子、`1.4 CA`、`4.1 PV/ISG`、`4.2/4.3` | **~1–2 周**：牵动全仓权重打包、微块网格、所有手算基线与测试向量，**Iter-0 冻结后原则永久锁定** |
| **9. 同步原语变更（`16×4b` Event 槽位、4 级 Loop 栈、8 槽 `@AGU`、6-bit Shadow CSR 分组）** | **L2 · 高（红线）** | `3.2c` 同步/LICM/抽象解释器、`3.1` 块内事件分配、`4.1 PV/ISG`、`4.3` | **~4–7 天**：直接冲击 `EVT[0..5]` vs `EVT[6..14]` 正交分区与形式化防死锁证明引擎 |
| **10. `Global CSU` MMIO / IRQ / `EXT_BASE[0..7]` 或多核 `Shared L2 / BARRIER` 变更** | **L1–L2 · 中高** | `3.3` Host Driver/HAL、`3.2b/c`（多核 `BARRIER`）、`4.1 SimBackend`、`4.4` | **~2–5 天**：须同步维护三轴语义化版本与 `npu_hal.h` C ABI 前向兼容 |

---

## 三、 分阶段端到端迭代计划与并行依赖（Iter-0 → Iter-3）

开发不采用“先把 39 条指令全写完再联调”的大瀑布模式，而是 **先冻结全部契约，再从简单模型到复杂模型逐阶段跑通完整小系统**（MLP → 视觉 YOLOv8s → 大语言模型 Qwen2.5-3B → 20T 四核集群），每个阶段都有可运行、可测量的端到端输出和 PPA 复盘。

![图 3-1：Edge-AI NPU 四团队协同、当前里程碑红旗进度与分阶段端到端闭环甘特图（当前位于 Iter-1 G2-Sim ✓ · G2-Board 待购板异步核销）](assets/npu_project_roadmap_gantt.svg)

### 3.1 各阶段目标与准出总表

**表 3-1：分阶段端到端闭环路线、ISA 范围与 PPA 复盘节点总表**

| 迭代阶段 | 锚定验证网络 | ISA 实现范围 | 核心工程目标 | 准出闸门与 PPA 复盘 |
| :--- | :--- | :--- | :--- | :--- |
| **Iter-0**<br>（契约冻结 + 软件解耦先行） | 锁定全套基准网络与量化口径 | **39 条全量编码冻结** | 冻结 `ISA v1.0`、SSOT、地址映射/Bank 规则/数值容差、IR/`TileSpec`/`.npub`/HAL/DPI-C 契约与 **PPA 预算基线表**；**同期软件团队并行启动 ISA 位域解耦工作（`3.1` 算子详设、`3.3` Runtime/HAL 详设、`3.2` 前端/调度）** | **G1 签核**：五方契约 + 详设独立红队清零（仅 `Codegen`/RTL 译码严等 G1） |
| **Iter-1**<br>（MVP 闭环 + KV260 工程就绪） | **2-Layer INT8 MLP + Bias + ReLU + Residual** | **Iter-1 活性 P1 子集（精确 19 条）**<br>*(ISA 规范 P1 共 23 条，其余 4 条 `VEC_FMA/CAST/REDUCE/SFU` 随视觉/LLM 在 Iter-2A/2B 激活)* | 7 模块实现 19 条 P1 通路并集成单核；打通磁盘 `.onnx → npuc CLI → .npub → 板级 Host C Runtime` 全栈；**拆分为两级解耦闸门**：① **`G2-Sim`（Mac 本地 100% 闭环）**：`PV == Verilator(K0=8/2)` 0-ULP + Verilator 覆盖率上墙 + Yosys 0 Latch + CA `<15%`；② **`G2-Board`（硬件到货异步闭环）**：x86 Vivado `xsim` 四态冒烟 + KV260（`PHYS_K0=2` @ 100 MHz）实板 `WP-17b` | **`G2-Sim` 已 `PASS`**（不阻塞 Iter-2A 主线启动）；KV260 到货后独立核销 **`G2-Board`** |
| **Iter-2A**<br>（**底座全流水化 → 视觉 YOLOv8s**，*`Phase 2A-0` 已在 Iter-1 v2.3 提前闭环*） | **Phase 2A-1：`mlp_64x192x192` 全流水基线；Phase 2A-2：YOLOv8s（INT8）** | **累计 ~22 条**<br>（先优底座 19 条，再+`IM2COL`/`RESIZE`/`COPY_L1`/`VEC_FMA` + `INT32→FP16`） | **两段式硬子闸门节奏（不带串行旧债叠新功能）**：<br>① **Phase 2A-1（底座全流水化 + 面积减负）**：`1.4 + 2.1b/c + 2.2` 联合先落地 `OPT-I2-01..05`（`TMA_LD/ST` 16-Outstanding、`PPU` 3 级 `1 cyc/row`、`IBUF_A` 双缓冲 SRAM 宏省 `~90 kGE` 消 `5.5×` 悬崖、`VEC` 流水化），**Stage 1 先由 `1.4` 对拍 Pipeline 图**；同步拉升 `vector_top` / `global_csu` / `core_frontend` 覆盖率；<br>② **Phase 2A-2（视觉叠加）**：补齐 `Im2Col/Resize/DWConv` 软硬全栈与 `OPT-I2-L1-XBG` 跨 BG 乒乓 | **Phase 2A-1 硬子闸门**：`mlp_64x192x192 < 6,500` 拍、`tma_top ltp <= 120`、`CA < 15%`；<br>**Phase 2A-2 视觉准出**：Bit-Exact + mAP 掉点 `<1%` + **MFU `≥55%`** + L1 冲突 `<5%` |
| **Iter-2B**<br>（**两段式 LLM：0.5B 同构小模型先行 → 3B 切片与 4T PPA**） | **Phase 2B-1：`Qwen2.5-0.5B` 同构小模型（或 2L 微型 Qwen）；Phase 2B-2：`Qwen2.5-3B` 切片与整网 PV** | **Gen-1 全量 35 条**<br>（+W4A8、`M=1` 折叠、`ACC_RESCALE`、`VEC_PERM`、`KV_APPEND`、`V_MASK`） | **两段式降风险推进（`3.1` 拆为 `3.1a` 矩阵/W4A8 + `3.1b` 向量/FlashAttn）**：<br>① **Phase 2B-1（算术底座 + 0.5B 同构闭环）**：补齐 W4A8/FP16/BF16 RTL + 核心单算子（W4A8、RMSNorm、RoPE、SwiGLU）+ 在 **`Qwen2.5-0.5B` 同构小模型** 上分钟级打通 Verilator RTL Prefill + Multi-Step Decode 0-ULP；<br>② **Phase 2B-2（3B 放大 + G3 签核）**：补齐 FlashAttention-2、2K–8K 长上下文 KV-Cache、**完整 4T Yosys/OpenSTA PPA**、万级 Seed 覆盖率冲红线与 `Qwen2.5-3B` 真实权重验收 | **G3 签核**：`0.5B` + `3B` 切片纯 C++ Verilator 0-ULP、PV 36L PPL 掉点 `<0.3`、Line `≥95%` / Toggle `≥90%` / FSM `100%`、CA `<15%` |
| **Iter-3A**<br>（KV260 时序收敛验收） | **YOLOv8s + Qwen2.5-3B 切片** | Gen-1 全量 35 条 | KV260（`PHYS_K0=4`，`16×4×16`）完成 Vivado **150–200 MHz 时序收敛**（WNS ≥ 0、CDC 零未约束路径）；同一 Test Bundle 实板双模态验收 | **G4 签核**：双模态实板零误差验收 + Gen-1 最终 PPA 闭环报告 |
| **Iter-3B**<br>（Gen-2 20T 四核集群） | **10B LLM 切片（TP4）+ 4 路视觉（DP4）** | **激活 P3（`BARRIER` 等 4 条）** | `NPU Core` 零重构复制 4 核 + `Shared L2`（2–4 MB）+ 广播 NoC；编译器支持 TP4/DP4 切分；验证 4 核一致性与防慢核死锁 | **Gen-2 签核**：4 核线性扩展效率与 L2 广播命中率达标 |

**表 3-2：分阶段全通路数据类型（DataType）与量化 / 反量化硬件及编译器落地矩阵表**

| 迭代阶段 | `MXU`（矩阵乘阵列）输入 × 权重 → `ACC` | `PPU`（出站融合重量化 / 反量化） | `VEC / SFU`（向量与片上量化 / 反量化） | 本阶段解决的核心精度与量化/反量化场景 |
| :--- | :--- | :--- | :--- | :--- |
| **`Iter-1`（当前已实现基线）** | **`INT8 × INT8 → INT32`** | `INT32 + Bias(INT32) → Requant(scale_u16, shift) → INT8`（含 `INT8` 残差） | `INT8`、`INT32`（`VEC_ADD/SUB/MUL/MAX` + 标量） | 纯 `INT8` MLP 静态定点闭环（随路重量化融合在 `PPU_STORE`，暂未开浮点反量化通路） |
| **`Iter-2A`（视觉 YOLOv8s）** | `INT8 × INT8 → INT32`（补 Im2Col 非对称 `act_zp` 边界填充） | `INT32 → INT8 / UINT8`（补 Per-Channel / 非对称 ZP / `RELU6` / `CLAMP`）+ **`INT32 → FP16` 出站直出反量化** | `INT8 / UINT8 / INT16 / INT32 / FP16`（补 `VEC_FMA` 用于 DWConv、`VEC_CAST`） | 视觉 Per-Channel / 非对称激活 PTQ & QAT 导入；检测头/混合精度分支 `PPU_STORE(out=FP16)` 出站反量化 |
| **`Iter-2B`（3B LLM + 4T 完备）** | 新增 **① `W4A8`（`INT4/UINT4` 权重在 `IBUF_B` 随路分组反量化 × `INT8` 激活 → `INT32`）**<br>新增 **② `FP16 × FP16 → FP32` & `BF16 × BF16 → FP32`**（1,024 FP16 MAC 及 `W4A16`） | 新增 `FP32 ACC → FP16 / BF16`、`ACC_RESCALE (FP32)`、`INT32 ACC → FP16`（`scale_is_fp16=1`） | 全开 **`FP16 / BF16 / FP32 / INT16 / INT8`** + **`VEC_QUANT(is_dequant=0/1)` 双向片上量化/反量化** + `VEC_REDUCE (FP32)` + `VEC_SFU` | LLM 全闭环：`W4A8 MXU → PPU(反量化出 FP16) → VEC(FP16 RMSNorm/RoPE/SwiGLU/Softmax) → VEC_QUANT(动态量化回 INT8) → 下一层 MXU` |
| **`Iter-3A`（KV260 实板终验）** | 同 `Iter-2B`（仅 `PHYS_K0=4` 时分折叠，DataType 100% 完整配置不裁切） | 同 `Iter-2B` | 同 `Iter-2B` | 实板跑通 INT8 YOLOv8s + W4A8/FP16 Qwen2.5-3B |
| **`Iter-3B / Gen-2`（20T & 扩展）** | 同上 + 可选 `CAP_FP8`（`FP8_E4M3 / E5M2 → FP32`） | 同上 + `FP8` 出站 | 同上 + `VEC_TOPK` | 10B LLM (TP4) 与高吞吐混合精度演进 |

---

### 3.2 各阶段工作包（WBS）与无环并行依赖

#### Iter-0（G0 → G1）：全栈契约冻结 + ISA 解耦软件并行先行 — 【已完成】

**表 3-3：`Iter-0`（契约冻结 + 软件解耦并行）工作包分解表**

| WP 编号 | 负责 Agent | 核心工作内容与仓库产物 | 前置依赖 | 准出标准 |
| :--- | :--- | :--- | :---: | :--- |
| **`WP-01`** | `1.2` 芯片微架构 & ISA（`1.1` 协同） | 终审 39 条 ISA 编码、MMIO/IRQ/48-bit DDR Map、L1 Bank/`pp_xor` 规则、数值容差；**预留 `Shared L2` / `BARRIER` / MXFP8 编码与 CSR 槽位** | `G0` | 零编码冲突，48-bit 寻址完备，数值公式位精确 |
| **`WP-02`** | `1.2` 芯片微架构 & ISA | 固化 SSOT（`npu_isa_v1.jsonc` / `npu_sku_params.jsonc`）与多语言生成器 `gen_ssot_headers.py`（自动生成 `.svh/.h/.py`） | `WP-01` | 生成物一致性单测 100% 通过 |
| **`WP-03a`** | `1.3` 软件架构（`4.1` 联签） | 冻结 `.npub` Schema、Graph/Schedule IR、**`TileSpec`**、用户态 `NpuHal` / Runtime C API 与 **`SimBackend` DPI-C ABI** | `G0`（与 `WP-01` 并行） | 软件 5 席与 `4.1`/`4.4` 联审签字 |
| **`WP-03b`** | `3.1` 算子 + `3.3` Host Runtime + `3.2` 前端/调度 | **ISA 位域解耦软件并行先行**：补齐 `3.1` 算子库与 `3.3` Runtime/HAL 的 Coding-Ready 详设（含前置业界竞分与 Why-before-How）；按需提前启动 `GraphIR`/前端/L1 规划与 `NpuHal`/`.npub` 骨架（`codegen.py` 仍严等 `WP-02`） | `G0`（与 `WP-01` 并行，零返工） | 详设通过独立红队审查，接口 100% 对齐 `WP-03a` |
| **`WP-04`** | `1.4` PPA 守护者 + `1.1` 算法 | 输出《Gen-1 4T / Gen-2 20T PPA 预算基线表》并搭建 `CA Model` 骨架（含 `PHYS_K0` 参数） | `WP-01` | 独立红队审查清零 → **过 G1 闸门** |

> **直观机理解释：什么是“自动生成的 SSOT 文件（`*.svh / *.h / *.py`）”？里面到底写了什么？**
> - **源头（SSOT = 单一真源）**：全项目把 39 条指令的 `CLASS/OPCODE`、全部寄存器偏移（`CSU` MMIO 与 6-bit CSR）、数据类型枚举（`INT8/FP16/INT4`）以及芯片参数（`M0=16, K0=8, N0=16, L1=256 KB`）**只写死在两份人机可读的 JSONC 配置文件里**（`arch/configs/npu_isa_v1.jsonc` 和 `npu_sku_params.jsonc`）。
> - **为什么要“一键自动生成”三套语言文件，而不是让各团队自己手写？** 因为芯片团队用 **SystemVerilog** 写硬件、驱动与仿真团队用 **C/C++** 写 Runtime、编译器与算法测试团队用 **Python** 写工具链。如果三拨人各自看着 Word/Markdown 文档手抄“比如 `MXU_GEMM` 的 Opcode 是 `0x00`、`CSU_DOORBELL` 地址是 `0x0010`”，只要有一方抄错一个数字或后续改了一个位宽没通知到位，联调时就会出现极难排查的玄学 Bug。
> - **自动生成的 3 类文件分别是什么、给谁用？**
>   1. **`*.svh`（SystemVerilog 头文件，位于 `rtl/include/`）**：给 **芯片 RTL 工程师（`2.1 / 2.2 / 2.3`）** `\`include` 用；里面全是硬件常量（`localparam`），比如 `OP_MXU_GEMM = 6'h00`、`L1_SIZE_KB = 256`、`CSU_DOORBELL_OFF = 16'h0010`，硬件译码器和寄存器直接引用这些常量综合出电路。
>   2. **`*.h`（C/C++ 头文件，位于 `sw/runtime/include/`）**：给 **Host 驱动/Runtime（`3.3`）和 Verilator C++ 仿真验证（`4.1`）** `#include` 用；里面是完全同值的 `#define` 和 `enum`，保证驱动往 `CSU_DOORBELL` 写的偏移地址和芯片硬件接线的地址一模一样。
>   3. **`*.py`（Python 常量模块，位于 `sw/compiler/ir/`）**：给 **编译器后端（`3.2c`）、算子库（`3.1`）、功能仿真器 `PV Model`（`4.1`）和性能模型 `CA Model`（`1.4`）** `import` 用；保证编译器吐出来的 64-bit 二进制机器码、PV Model 译出来的指令、RTL 硬件跑起来的指令三方 **100% 逐比特一致**。

#### Iter-1（G1 → G2-P1）：2-Layer INT8 MLP 端到端闭环 + 首次 KV260 冒烟 — 【三阶段显式推进】

> **Iter-1 三阶段执行拆解（所有阶段先落盘计划再推进，不临时切段）**：
> - **Stage 1（Coding-Before-LLD 全模块详设冻结）**：芯片 `2.1`、算子 `3.1`、编译器 `3.2a/3.2b/3.2c`、Runtime `3.3` 与测试 `4.1–4.4` 必须先在各自目录落盘人类可直接对照编码的模块级详设（`*_lld.md` / `p1_mas_pinlist.md`），写清精确接口、算法/状态机伪码、A vs B 决策留痕与单测矩阵。
> - **Stage 2（全栈编码 + 真 ONNX 编译链 + Verilator `PV == Sim` 闭环 + `CA` 对齐）**：按 LLD 实现真实 `.onnx` → `GraphIR` → `Fusion` → `Tiling/L1` → `3.1 Kernel` → `PipeScheduler/Codegen` → `.npub` 全链、7 模块 P1 RTL（支持 `PHYS_K0=8` 与 `PHYS_K0=2`）、Verilator C++ `SimBackend` 双配置对拍、`1.4 CA Model` 周期校准、全套 QA（含负面注入）以及 KV260 `PHYS_K0=2` 工程与设备树打包。
> - **Stage 3（Yosys 语法综合审计 + 全量门禁 + Iter-1 量化复盘与分模块代码量统计）**：运行 Yosys 可综合审计、全量回归与 `scripts/count_loc.py`，填写 5.1/5.2 节复盘与分模块 LOC 表后整包向用户汇报（待用户确认实板环境后在 KV260 真机运行冒烟脚本）。
>
> **关键路径拆分说明**：`WP-15` 拆分为 `15a`（G1 后立即可并行）与 `15b`（等 `WP-12` 顶层集成后接通 Verilator `SimBackend`）；`WP-17` 拆分为 `17a`（`PV == Sim` 仿真门禁，先于上板）与 `17b`（上板后追加 `LinuxUioBackend` 验收），彻底消除“Bitstream 等实板验收”的循环依赖。

**表 3-4：`Iter-1`（MVP 闭环 + KV260 就绪）并行工作包分解表**

| 并行泳道 | WP 编号 | 负责 Agent | 核心交付物 | 精确前置依赖 |
| :--- | :--- | :--- | :--- | :--- |
| **芯片线** | **`WP-11`** | `2.1a/2.1b/2.1c` 三并行 RTL | 先冻结 `p1_mas_pinlist.md`，再三并行实现 19 条 Iter-1 活性 P1 RTL（含 `PHYS_K0` 折叠与 3 级 `mac_pe`） | `G1` 后三并行 Worktree（**已完成**） |
| **芯片线** | **`WP-12`** | `2.2` SoC 集成 | 单核 `npu_top.sv` 集成 + Verilator 构建（`PHYS_K0=8` 与 `PHYS_K0=2` 双配置）+ **时钟/复位树与 AXI 位宽转换/CDC** | 依赖 `WP-11` |
| **芯片线** | **`WP-13`** | `2.3` FPGA 上板 | KV260（`PHYS_K0=2` @ 100 MHz）Vivado BD、**Linux 镜像 + `.xsa`/`.bit.bin` 打包** + Test Bundle 加载/超时/回读脚本 | **依赖 `WP-12` + `WP-16b` (`xsim` 冒烟) + `WP-17a` (`PV==Sim`)** |
| **软件线** | **`WP-14`** | `3.1` 算子 + `3.2` 编译器 3 子 Agent | 4 个微内核模板（`GEMM/Bias/ReLU/Residual`）、静态小图编译、基础 L1 分配与 `.npub` 打包 | `G1` 后与芯片线完全并行（单向遵循 `TileSpec`） |
| **软件线** | **`WP-15a`** | `3.3` Host 驱动 & Runtime | 用户态 `NpuHal` 多态骨架、`PVBackend`、`LinuxUioBackend` 与 KV260 **`.dts` / CMA / Cache 刷洗代码** | `G1` 后与芯片线完全并行 |
| **软件线** | **`WP-15b`** | `3.3` + `4.1` HW DV | 接通 **`SimBackend`**（Verilator DPI-C 桥接 + 中断回调 + 模拟 DDR） | **依赖 `WP-12` + `WP-15a`** |
| **测试线** | **`WP-16a`** | `4.1` + `4.2` + `4.3` | G1 后立即开发 P1 **`PV Model`**、Testplan、FP64 校验脚本与编译静态门禁 | `G1` 后立即可并行 |
| **测试线** | **`WP-16b`** | `4.1` HW DV | 7 模块 P1 L1 `cocotb` UT、小规模 L2 ISG/SCB、以及 **Iter-1 `xsim` 关键模块四态冒烟**（验证 BRAM/DSP/复位语义） | **按模块依赖 `WP-11` MAS Pinlist 冻结** |
| **测试线** | **`WP-17a`** | `4.4` Sys & E2E QA | 2-Layer MLP 统一 Test Bundle 完成 **`PVBackend == SimBackend`** 仿真验收（放行上板门禁） | 依赖 `WP-14` + `WP-15b` + `WP-16b` |
| **测试线** | **`WP-17b`** | `4.4` Sys & E2E QA | KV260 实板加载 Test Bundle，完成 **`LinuxUioBackend == PVBackend`**（含 UIO/CMA/IRQ/Cache 实测） | 依赖 `WP-13` + `WP-17a` → **过 G2-P1** |
| **架构闭环** | **`WP-18`** | `1.4` PPA 守护者 | 按 `PHYS_K0=2` 与 `PHYS_K0=8` 双口径对齐 `CA Model` vs. RTL，出具 **Iter-1 差距复盘报告** | 依赖 `WP-17a` |

#### Iter-2A & Iter-2B（G2-Sim → G3）：底座全流水化 → 视觉（YOLOv8s）→ LLM（0.5B 先行 → 3B 切片与 4T PPA）

> **活文档计划动态调整说明（v2.4 PM 审计调偏）**：① 原 `Phase 2A-0`（5-API 契约与解耦底座）已在 **Iter-1 v2.3** 提前超额闭环（`op_contract.py` + 图级 DP + Multi-Tile 级联 + 3 类切片），正式核销；② `Iter-2A` 收敛为 **`Phase 2A-1`（硬件全流水化，设 `<6,500` 拍与 `tma_top ltp≤120` 硬子闸门）→ `Phase 2A-2`（YOLOv8s 视觉叠加）**；③ 原单段 `Iter-2B` 过于臃肿，正式拆为 **`Phase 2B-1`（W4A8/FP16 算术底座 + `Qwen2.5-0.5B` 同构小模型秒/分钟级 RTL 闭环，`3.1` 拆 `3.1a/3.1b`）→ `Phase 2B-2`（FlashAttention-2 + `Qwen2.5-3B` 真实权重切片/整网 PV + G3 覆盖率与 4T PPA）**。

**表 3-5：`Iter-2A / Iter-2B`（底座全流水化 → YOLOv8s → 0.5B 先行 → Qwen2.5-3B）工作包分解表**

| 子代 / 阶段 | WP 编号 | 负责 Agent | 核心交付物与依赖 | 准出指标 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 2A-0** *(已核销)* | **`WP-20`** | `1.3 / 3.1 / 3.2b / 3.2c / 4.3` | **已在 Iter-1 v2.3 提前闭环**：`op_contract.py` Contract v2 + 图级联合 DP + Multi-Tile 级联 + 多消费者 L1 共享 + 显式 `SyncAnchor` + 3 类复杂切片压测 | **已闭环（`5.1` 前置+终审双 `PASS`）** |
| **Phase 2A-1** *(底座流水化)* | **`WP-21-PIPE`** | `2.1b/c` + `2.2` + `1.4` + `4.1` | 联合攻克 **`OPT-I2-01..05`**：`TMA_LD/ST` 16-Outstanding、`PPU` 3 级 `1 cyc/row`、`MXU IBUF_A` 2×1KB 双缓冲 SRAM 宏（消 `5.5×` 悬崖并省 `~90 kGE`）、`VEC` 2 级流水；同步评估 `OpenSTA` 并拉升 `vector_top / global_csu` 覆盖率 | **硬子闸门**：`mlp_64x192x192` RTL `< 6,500` 拍、`tma_top ltp ≤ 120`、AXI `≥ 20 GB/s`、面积净降 `~90 kGE`、0 回归 |
| **Phase 2A-2** *(视觉叠加)* | **`WP-21a`** | `2.1a/b/c` 三并行 RTL | 在全流水底座上补齐 `IM2COL`、`RESIZE`、`COPY_L1`、`VEC_FMA`、`PPU INT32→FP16` 出站与 Per-Ch 非对称 ZP（累计 ~22 条） | P2 视觉指令集 RTL 冻结，Line 覆盖率 `≥92%` |
| **Phase 2A-2** | **`WP-21b`** | `3.1` + `3.2a/b/c` | 补齐真实 `Conv2D / DWConv / Resize` 微核与融合、`OPT-I2-L1-XBG` 跨 BG 乒乓、视觉 INT8 PTQ/QAT；升级 `scripts/eval_kernel.py` 支持任意外部策略/子图切片 + `--write-cache`（`OPT-EVAL-AI-LOOP`） | YOLOv8s `.npub` 生成 + 静态门禁与最优性 QA 全绿 |
| **Phase 2A-2** | **`WP-22`** | `4.1~4.4` + `1.4` PPA | 视觉 L1 UT + L2 随机回归 + L3 `SimBackend` YOLOv8s 整网 + **Iter-2A PPA 实测回填顶层总设** | Bit-Exact；mAP 掉点 `<1%`；**MFU `≥55%`**；L1 冲突 `<5%` |
| **Phase 2A-2** *(可玩应用)* | **`WP-22-APP`** | `3.3` + `4.4` | **首个真实模型用户可玩视觉检测 Web App（`apps/yolov8_demo/`）**：面向非底层用户，支持本地上传/拖拽照片或选用内置街景样例图，一键切换 **`PVModel / Verilator RTL / KV260 实板`** 后端，真实跑通 `预处理 → yolov8s.npub → libnpu_runtime C API → NPU 推理 → NMS 画框`，同屏展示 **“FP32 黄金画框 vs 自研 NPU 画框”** 与 **芯片透视仪表盘（FPS / CA 周期 / `% of Roofline` / 5 管道忙碌度 / L1 省 DDR 流量）** | 一条命令拉起本地浏览器交互演示，非专业用户直观感知“从零搭出完整 NPU 软硬件系统跑真实视觉模型” |
| **Phase 2B-1** *(0.5B LLM 底座)* | **`WP-23a`** | `2.1a/b/c` + `3.1a/3.1b` + `3.2` + `4.1~4.3` | 补齐 W4A8、`M=1` 折叠、FP16/BF16 MAC、`VEC_QUANT / REDUCE / SFU / PERM`；`3.1a`（W4A8/GEMV）与 `3.1b`（RMSNorm/RoPE/SwiGLU/Softmax）双席并行；在 **`Qwen2.5-0.5B` 同构小模型（或 2L 微型 Qwen）** 上先打通 Prefill + Decode RTL 0-ULP | `0.5B` 同构小模型 Verilator RTL Prefill + Multi-Step Decode **0-ULP 闭环**；CA 误差 `<15%` |
| **Phase 2B-2** *(3B 放大 + G3 + 对话 App)* | **`WP-23b / 24 / 25 / 25-APP`** | `2.1a/b/c` + `2.2` + `3.1a/b` + `3.2` + `3.3` + `4.1~4.4` + `1.4` + `5.1` | 补齐 `ACC_RESCALE / KV_APPEND / V_MASK` 与 FlashAttention-2、2K–8K 长上下文动态 `seq_pos`、**完整 4T Yosys + OpenSTA PPA**、万级 Seed L2 + `xsim` 四态抽查 + **`Qwen2.5-3B` 真实权重（PV 36L 整网 PPL + Verilator 3B 切片）**；同期由 `3.3 + 4.4` 交付 **`apps/llm_chat_demo/` 本地交互对话 Web App**（真实流式吐字 + `tokens/s` / KV-Cache / Roofline 实时遥测） | Line `≥95%` / Toggle `≥90%` / FSM `100%`；PPL 漂移 `<0.3`；CA `<15%`；交互对话 App 可直接试玩 → **过 G3 闸门** |

#### Iter-3A & Iter-3B（G3 → G4 / Gen-2）：KV260 量产级验收与 20T 四核集群 — 【双线并行】

**表 3-6：`Iter-3A / Iter-3B`（KV260 实板终验与 Gen-2 20T 集群）工作包分解表**

| 子代 | WP 编号 | 负责 Agent | 核心交付物与依赖 | 准出指标 |
| :--- | :--- | :--- | :--- | :--- |
| **Iter-3A** | **`WP-31`** | `2.3` FPGA + `4.4` + `1.4` | KV260（`PHYS_K0=4`，`16×4×16`）完成 Vivado **150–200 MHz 时序收敛**（依赖 `G3`）；实板双模态验收 | WNS ≥ 0、CDC 零违例、YOLOv8s + 3B 实板零误差 → **过 G4** |
| **Iter-3B** | **`WP-32`** | `2.2` + `3.2` + `3.3` + `4.1` + `1.4` | 4× `NPU Core` 零重构复制 + `Shared L2`（2–4 MB）+ 广播 NoC + 激活 P3 `BARRIER`；支持 TP4/DP4 | 10B 切片（TP4）与 4 路视觉（DP4）一致性与加速比达标 |

---

## 四、 硬依赖顺序与 Top-5 工程风险兜底

### 1. 四道不可违背的硬依赖
1. **`G1`（Iter-0 全部契约冻结）先于一切编码**：39 条 ISA、SSOT、地址映射/Bank 规则/容差与 IR/`TileSpec`/HAL 未冻结前，严禁写 RTL、编译器或验证代码。
2. **模块 MAS Pinlist 先于该模块 RTL 与 L1 `cocotb` UT**：`G1` 后 QA 可先写 `PV Model` 和 Testplan，等单模块 Pinlist 冻结后再双轨并行启动 RTL 与 UT。
3. **仿真门禁（`PV == Sim` + `xsim` 冒烟）先于 KV260 上板**：`Iter-1` 先过 `WP-16b` + `WP-17a` 再出冒烟 Bitstream；`Iter-3A` 必须先过 `G3` 全量回归再做时序收敛验收。
4. **软件 L3 先接 `PVBackend`**：软件团队在每一代均可独立对接 `PVBackend` 跑通整网编译与精度门禁，不干等 RTL 合龙。

### 2. Top-5 工程风险与预置兜底方案

**表 4-1：全栈工程 Top-5 核心风险与兜底对策**

| 风险项 | 触发阶段 | 潜在后果 | 预置兜底方案 |
| :--- | :---: | :--- | :--- |
| **1. 接口变更未同步导致静默失配** | 全周期 | 一处改字段，下游 `CA Model`、编译器或 RTL 口径漂移 | 严格执行**表 2-1 变更影响矩阵** + `G1.5 ECO` 四方联签 + SSOT 自动生成脚本 |
| **2. L2/L3 仿真被 Python/VPI 拖慢** | Iter-2A/2B | `cocotb` 逐拍跨 VPI 采样导致千万拍整网回归耗时过长 | L1/L2 中小随机用 `Verilator + cocotb`，L2 长压力与 L3 整网切换纯 C++ Verilator Harness |
| **3. KV260 资源溢出或缩比破坏软件迁移** | Iter-1 / Iter-3A | 2,048 MAC 塞不进 XCK26；乱缩 L1 或 `M0/N0` 导致算子大改 | 死守 L1 与 `M0×N0=16×16` 不变，仅用 `PHYS_K0=2/4` 硬件时分折叠；`.npub` 零修改通用 |
| **4. 实板 ARM PS–PL Cache 不一致** | Iter-1 / Iter-3A | 仿真 100% 通过，上板后 CPU 读回脏缓存数据 | 将首次 KV260 冒烟前置到 Iter-1 末尾，尽早实测 `/dev/uio0` + CMA + ARM Cache 刷洗 |
| **5. 功能全对但性能/面积不达标** | Iter-1 → Iter-3 | 隐蔽流水线气泡或 Bank 冲突导致 MFU/带宽不达标 | PPA 守护者每轮强制输出 `CA vs. RTL` 差距复盘并卡死 `TC-PERF-*` 红线门禁 |

---

## 五、 PM 过程管理：治理框架、进展台账、真实覆盖率对账与五维根因复盘

作为团队 PM（`0.1` 项目经理），本章节严格遵循专属领域 Skill **[`npu-pm-governance`（v1.0）](../.agents/skills/npu-pm-governance/SKILL.md)** 履行三大核心职责：① **锚定终极长远目标并拆解阶段性 Iter 闸门**；② **制定当期团队任务、目录/契约边界与量化工作模式（阶段 0 先冻契约并经红队前置审验）**；③ **全链路过程管理**（`a` 全环节问题记录 + **五维根因归因与改进建议**、`b` 对齐当期任务的模块级测试充分度四列强对账与反虚假测试审计、`c` 跨团队冲突识别/不掩盖与 4 类强制升级人类红线、`d` 跨团队变更联动守门、`e` 基于实测数据的动态调偏）。复盘严禁泛泛空谈或把规则/分工/门禁缺陷轻易归咎于“模型能力不够”，必须用实测数据、归因矩阵与落地改进闭环还原真相。

### 5.1 项目实时进展与跨团队协调记录表

**表 5-1：实时进展与关键协调决策台账（由 PM 持续维护）**

| 日期 / 节点 | 涉及团队 / Agent | 当前进展 / 关键协调事项 | 遗留阻塞 / 下一步动作 |
| :--- | :--- | :--- | :--- |
| **`2026-12`（G0 收口）** | PM + 架构团队 + 红队 | • 完成顶层架构、7 大竞品剖析、Roofline 推导与 `ISA v1.0` 39 条草案<br>• 完成 22 席编队、`agents/` 15 份角色手册、全新干净仓目录初始化与历史 v0 归档<br>• 统一 `M0×K0×N0 = 16×8×16` 记法与 `PHYS_K0=2/4` KV260 折叠方案 | 已闭环，转入 `Iter-0` |
| **`2026-12-17`（Iter-0 / G1 冻结）** | 架构 `1.1–1.4` + PM + 红队 | • 冻结 `arch/configs/npu_isa_v1.jsonc`（39 条 ISA）与 `npu_sku_params.jsonc`（301 KB 精确 SRAM / 2,535 kGE 预算）<br>• 落地 `scripts/gen_ssot_headers.py` 一键生成 `.svh/.h/.py` 三语头文件（`ISA=8c353a80f6c3`, `SKU=8fd5f61f0c09`）<br>• 清理 `arch/specs/transformer/` 等历史遗留文件，保持零历史包袱干净仓 | 已签核过 `G1`，转入 `Iter-1` |
| **`2026-12-17`（规则固化与 Iter-1 单干回退）** | PM + 用户 | • 将“人类可监控、Coding-Before-LLD、A vs B 决策留痕、策略不擅自作主、每轮分模块 LOC 统计、**绝对禁止 PM 一人包办 + Antigravity Worktree 物理隔离**”写入 Skill、`AGENTS.md`、`agents/README.md`、`0.1_project_manager.md`、`scripts/check_workflow.py` 与 `scripts/count_loc.py`<br>• 按用户要求，已彻底回退主 Agent 单上下文包办产出的 Iter-1 业务代码与详设，仓库恢复至 `Iter-0 / G1` 干净基线 | 已闭环，转入 `Iter-1 Stage 1` |
| **`2026-12-18`（Iter-1 Stage 1 全模块详设冻结）** | PM + 5 独立 Worktree 团队 + `5.1` 红队 | • 并行拉起 5 个独立 Git Worktree 团队（`chip-rtl`、`sw-compiler`、`sw-runtime`、`verif-qa`、`ppa-ca`）落盘 7 份编码级详设（共 5,552 行）：`rtl/docs/p1_mas_pinlist.md`、`fpga/kv260/kv260_bringup_lld.md`、`sw/kernels/docs/p1_kernels_lld.md`、`sw/compiler/docs/p1_compiler_lld.md`、`sw/runtime/docs/p1_runtime_hal_lld.md`、`verif/docs/p1_verif_lld.md`、`verif/ca_model/p1_ca_model_lld.md`<br>• PM 裁决并锁定 19 条 Iter-1 P1 指令集、`PPU_STORE` Option A 精确舍入、`BG=line_addr[12:11]` L1 映射、单真源 `npu_sim_bridge.h` / `pv_worker.py` IPC / `npu_kv260.dtsi` 与闭式 `T_mxu` 周期公式<br>• 独立只读 `5.1 红队` 首轮拦截 **6 P0 + 6 P1 + 3 P2** 跨团队漏洞，全员在各自 Worktree 修订后复审 **`PASS`**（零目录越界、零越权编码），已合入 `main` | 已闭环，转入 `Iter-1 Stage 2` |
| **`2026-12-18`（Iter-1 Stage 2 & Stage 3 闭环 · G2-P1 仿真/综合签核 `PASS`）** | PM + 5 独立 Worktree 团队 + `5.1` 红队 | • **Wave 2A（并行编码）**：5 团队独立 Worktree 共交付 110 个源码/测试文件（净增 `+23,702` 有效 LOC，冻结 SSOT 0 改动），全部合入 `main @ fd6e2f4`（0 冲突）；期间遭遇配额限流由 PM 动态调度模型无损续跑<br>• **Wave 2B（全栈联调与校准）**：**首次联调 0 跨栈业务 Bug**（仅修复 `verif/` 侧文件名与 AXI-Lite pre-posedge 采样 2 处测试桥接问题）；真 `.onnx → sw/compiler → .npub → libnpu_runtime_mac.a (strict_cache=1) → PVBackend == SimBackend(K0=8) == SimBackend(K0=2)` 0-ULP Bit-Exact，0 AXI 违例；`1.4 CA Model` 24/24 点校准 `<15%`（最大 `9.19%`、均值 `2.71%`），识别 `OPT-I2-01..06`<br>• **Stage 3（综合与红队终审）**：独立只读 `5.1 红队` 实机复跑 **103/103 用例全绿（0 失败 0 跳过）**、Verilator `--lint-only -Wall` 0 警告、Yosys 0 错误 0 Latch，出具 **`PASS`**（0 P0 / 0 P1 / 3 P2 留痕） | 已闭环并进入文档规范升级 |
| **`2026-12-18`（用户审阅反馈 · 文档总入口归档与 Human-First LLD v1.2 规则沉淀）** | 用户 + PM | • **用户指出两大根因问题**：① 各 Agent 详设文档完成后未在总入口集中整理链接，无法从总入口直达全仓文档；② Iter-1 详设将多席位（如编译器 `3.2a/b/c`、测试 `4.1–4.4`）合班挤入单篇，缺乏“① 目的与输入/输出 → ② 业界友商方案拆解 → ③ 我方深度分析/选型结论/流程图/核心数据结构与算法原理”三段式工程叙事，且充斥大段源码/头文件倾倒，无法支撑人类程序员据此开发。<br>• **规则与自动化门禁彻底沉淀**：已同步升级 `AGENTS.md`（v1.2）、`agents/README.md`、`0.1_project_manager.md`、`5.1_adversarial_reviewer.md`、[docs/README.md](README.md) 总索引、`scripts/render_docs_html.py`（全仓详设纳入 HTML 渲染 + 顶栏总入口按钮）与 `scripts/check_workflow.py`（总索引覆盖门禁 + 反代码倾倒门禁） | 已落盘，转入编译器 `3.2a/3.2b/3.2c` 独立席位打样 |
| **`2026-12-18`（v1.2 打样 · 编译器 `3.2a/3.2b/3.2c` 独立席位 Human-First 详设重构）** | `3.2a` + `3.2b` + `3.2c`（3 独立 Worktree）+ `5.1` 红队 + PM | • 按 `1 席位 = 1 独立 Agent = 1 独立详设` 在 3 个独立 Worktree 完成初版 v1.2 重构并通过独立红队首次复核；同期完成按域归档改造（各模块详设就近挂入所属顶层总设文档的顶部子导航条与左侧边栏） | 转入零基础友好升级与总体架构补齐 |
| **`2026-12-18`（编译器零基础友好 4 篇详设全套闭环 + 软硬件抽象层代码量架构图表）** | `3.2` 总览 + `3.2a/3.2b/3.2c`（4 独立 Worktree）+ `5.1` 红队 + PM | • 针对用户“零基础初学者友好 + 先讲整体再拆 3 模块 + 讲透与算子库关系 + 端到端案例串联”要求，4 个独立 Worktree 交付完整 4 篇套组：[3.2_compiler_overview_lld.md](../sw/compiler/docs/3.2_compiler_overview_lld.md)（`0.00%` 代码）、[3.2a_frontend_quant_lld.md](../sw/compiler/docs/3.2a_frontend_quant_lld.md)（`3.94%`）、[3.2b_scheduler_l1_lld.md](../sw/compiler/docs/3.2b_scheduler_l1_lld.md)（`2.91%`）、[3.2c_codegen_npub_lld.md](../sw/compiler/docs/3.2c_codegen_npub_lld.md)（`5.65%`），并正式退役旧合班稿 `p1_compiler_lld.md`<br>• 独立只读 `5.1 红队` 实跑复验 2-Layer MLP 全链数值、4 条 64-bit 机器码与双 CRC32（`0xA925CAEB`/`0x269A6466`）100% 位精确吻合，出具 **`PASS`**（0 P0 / 0 P1）<br>• 升级 `scripts/count_loc.py --arch --svg`，产出软硬件 4 大架构域 + 28 个逻辑子模块抽象代码量统计表与架构分布图 [iter1_loc_architecture_breakdown.svg](assets/iter1_loc_architecture_breakdown.svg) | 已闭环，转入验证充分度根因复盘与补强 |
| **`2026-12-18`（v1.3 验证充分度规则沉淀 + 5 路 Worktree 全栈补测 + 捕获修复 7 个真实隐藏缺陷）** | 用户 + PM + 5 独立 Worktree（`4.1 DV` / `4.2–4.4 QA` / `3.2 Dev` / `3.3 Dev` / `2.1 RTL`）+ `5.1` 红队 | • **根因沉淀（v1.3 铁律）**：将“反全绿即充分、RTL 代码覆盖率实测上墙、100% 活性 ISA 与微架构特性 RTL 命中、严禁 PV-Only 硬件异常、按模块隔离 L1 UT”写入 `AGENTS.md`（v1.3）、`agents/README.md` 与 `0.1/4.1–4.4/5.1` 角色手册<br>• **多团队并行补测实打实挖出并闭环 7 个真实隐藏缺陷**：① `4.1` 盲测捕获 **2 个 P0 RTL AXI 永久死锁 Bug**（`BUG-RTL-01`、`BUG-RTL-02`），由 `2.1 chip-rtl` 闭环修复并清零 `inst_mem` 32K FF 展开（`core_frontend` cells `-73.1%`）；② `3.2` 编译器白盒单测捕获并修复 **5 个内部缺陷**；③ `3.3` 补齐 `npu_mlp_smoke` CLI 与 `udmabuf0` `dma_lock`；④ `4.2–4.4` 达成 `23/23` 错误码、`56` 次真实 RTL 算子矩阵、`48b >4GB` 与多模型零串扰全绿 | 已闭环，转入文档内容完整性 6 条标准升级 |
| **`2026-12-18`（内容完整性 6 条标准沉淀 + 客户视角 `npuc` 可配置量化 CLI + 编译器 4 篇就地闭环重构 + HTML Mermaid/表格修复）** | 用户 + PM + 5 独立 Worktree（`compiler-quant-cli` + `3.2/3.2a/3.2b/3.2c`）+ `5.1` 红队 | • **规则与渲染器根治**：将**内容完整性 6 条标准**（客户/研发双视角、按子问题就地闭环拒绝友商表与做法割裂、具象 IR 实例、`(M,K,N)` 统一与两级分块/异步时间轴零跳步、去“初学者”说教字眼、HTML 所见即所得校验）写入 `agents/README.md` 与 `5.1` 红队清单；修复 `render_docs_html.py` 中 `:-:` 表格及 `autolink_glossary_terms` 向 `<div class="mermaid">` 误注入 `<a>` 标签导致 Mermaid 语法报错的根因，并在 `check_workflow.py` 新增自动拦截门禁<br>• **客户可配置量化与 `npuc` CLI 落地**：`sw/compiler/` 完整实现用户拍板的 `--wgt-quant {per_channel,per_tensor}`、`--act-quant {symmetric,asymmetric}`、`--calib-method {mse,percentile,minmax}`、QAT `QDQ` 预量化直通、`--report-json` 与 `npuc inspect / disasm`（`66/66` 白盒单测 + `24/24` QA 全绿，全仓 **`166/166 PASS`**）<br>• **编译器 4 篇详设按完整性标准重构并通过独立红队 `PASS`（0 P0 / 0 P1）**：新增客户使用手册、具象化全链路 IR 实例、统一 `(M,K,N)`、消除 `3.2a/b/c` 友商对比与我方算法跨章割裂、清零全部说教字眼、24 幅 Mermaid 与全部 HTML 表格 100% 正常渲染 | 已闭环，转入全仓其余模块详设 v1.3 重构与磁盘 `.onnx → 板级 C Runtime` E2E 升级 |
| **`2026-12-18`（PM 治理审视升级 + 6 大对客模块客户指南 + 全仓其余 13 篇模块详设 v1.3 重构 + 磁盘 `.onnx → 板端 Host C Runtime` E2E 闭环）** | 用户 + PM + 7 独立 Worktree（`3.1` / `3.3` / `1.4+2.3` / `2.1a+b` / `2.1c+2.2` / `4.1–4.3` / `4.4 E2E`）+ `5.1` 红队 | • **PM 体系自检与治理升级**：① 拆分 `2.1` 单席瓶颈为 **`2.1a/2.1b/2.1c` 三并行物理子席位** 并增加 `1.1–1.3` Stage 1 架构会签职责；② 增设 **表 1-2 全栈交付物消费者画像矩阵**，识别全仓 **6 大面向外部客户/集成方交付的模块**（`3.2` 编译器、`3.3` 板端 C Runtime SDK、`3.1` 自定义算子微核 SDK、`2.3` KV260 硬件评估套件、`2.2` SoC 硬件 IP 核、`1.4` 离线性能剖析器）；③ 拆分 **`G2-Sim`（本地仿真/覆盖率/Yosys 准出）** 与 **`G2-Board`（Vivado + KV260 实板准出）** 双门禁，清理表 2-1 与 `agents/` 中全部历史虚构路径（`numerical_v1.md` 等），新增一键回归入口 `scripts/run_all_tests.py` 与表 5-7 缺陷账本<br>• **真磁盘 `.onnx → npuc CLI → 板端 Host CPU C Runtime` 全栈 E2E 落地（`WP-17a`）**：落盘真实 `.onnx` 模型文件（`verif/e2e/fixtures/mlp2_16x64x64_res.onnx`、`mlp2_13x48x48_tail.onnx`），由 `npuc compile` CLI 编译产出 `.npub`，直接交由板端 Host CPU C Runtime（`npu_mlp_smoke` 与 `libnpu_runtime` C API）加载执行，实测 **`PVBackend == SimBackend(K0=8) == SimBackend(K0=2) == INT8 Golden` 0-ULP（余弦 `>= 0.99997`）**，`verif/e2e` **`12/12 PASS`**<br>• **全仓其余 13 篇模块详设 100% 升级至 v1.3 完备标杆**：重构/拆分 `1.4`、`2.1` 总览 + `2.1a/2.1b/2.1c`、`2.2`、`2.3`、`3.1`、`3.3`、`4.1/4.2/4.3/4.4`（退役合班旧稿 `p1_verif_lld.md`），全仓 **17 篇 LLD/MAS** 源码占比全部压缩至 **`0.00% ~ 6.75%`**，6 大对客模块全部配备独立客户使用手册 | 已闭环，转入 `v1.4/v1.5` 文档 Skill 升级与 `3.2b` 调度性能/最优性专项优化 |
| **`2026-12-19`（v1.4/v1.5 Skill 11 条工业级文档规范 + `3.2b` 调度三大性能升级 + 大规模分块实战案例 + `4.3` 独立最优性 QA 与 `1.4` 实机 RTL 再校准）** | 用户 + PM + 4 独立 Worktree（`opt-31-32-sched` / `v15-audit-other-docs` / `ca-14-rebaseline` / `qa-43-optimality-suite`）+ `5.1` 红队 | • **仓库级 Skill 沉淀（`.agents/skills/npu-design-doc/SKILL.md`）**：固化 Rule 0 全目标混合精度架构定义先行、居中图表编号与极简流程图、第一性原理数学前置与周期零黑盒溯源，清零全仓 17 篇 LLD 中把 Iter-1 INT8 子集误写为永久定义的问题<br>• **`3.2b` 调度与 `3.1` 算子三大性能优化落地**：① 解除 `K_t <= 256` 人为上限（放开至 `2048`）；② 新增 `A-Stationary (MN)` vs `B-Stationary (NM)`（`sw/kernels` 新增 `b_in_l1`）；③ 落地 Inter-Tile 跨块乒乓 + 按行 WAR。实测 `256×512×256` DDR 读 **`-62.4%`**、周期 **`-45.5%`（`1.84×` vs 旧版 / `7.43×` vs 朴素）**、**MFU `37.1% → 68.1%`**（距枚举最优 `+0.13%`）；`mlp_64x192x192_res` 实机 Verilator RTL 降至 **`21,032 / 29,199` 拍（`-18.8% / -19.9%`）**<br>• **`3.2b` 大规模实战 + `4.3` 最优性 QA + `1.4` 再校准**：新增 `test_schedule_optimality.py` 覆盖 6 类负载（含实机 RTL `K0=8/2` 0-ULP 与 151M-MAC 全量 `PVModel` 0-ULP，发现并建档 `OPT-I2-L1-XBG`）；`1.4 CA` 24 点均值 `2.75%`、最大 `9.19%`，全仓升级至 **`179 / 179 PASS`** | 已闭环，转入 Coding-Ready 白盒硬件详图与逐算子专章深化 |
| **`2026-12-19`（v1.5 Coding-Ready 白盒硬件详图 / `3.1` 逐算子实现专章 / Living Plan 动态调整与顶层 PPA 看板回填）** | 用户 + PM + 4 独立 Worktree（`2.1a/b` / `2.1c/2.2` / `3.1` / `3.2/3.2b`）+ `5.1` 红队 | • **根因沉淀（`SKILL.md` v1.5 新增 Rule 11–13）**：根治“读源码才挖出方案短板、详设缺内部白盒图与逐算子专章”的根因；全仓统一 `Core Frontend` 简洁命名（清零 `Core-Local Issue & Loop`），并清空 `chip_design_master.md` 历史占位<br>• **硬件白盒详图 & 算子逐指令专章落地（红队复核 `PASS` · 0 P0 / 0 P1）**：`2.1a/b/c/2.2` 补齐内部微架构白盒详图（精确标死 `InstBuf 512×64b`、5×8 快照 FIFO `LD 184b / ST 202b / MXU 118b / PPU 244b / VEC 127b`、`IBUF_A 2KB / IBUF_B 2×128B / ACC 32KB`、10 通道格雷码异步 FIFO）与逐拍 Pipeline 图；`3.1` 补齐 4 大已实现算子（`gemm_int8 / bias_add_int8 / relu_int8 / residual_add_int8`）逐指令实现专章与 9 项 `TileSpec` 耦合表；`3.2b` 补齐第 7 章搜索边界与 `Known Limitations`<br>• **活文档项目计划与顶层看板闭环**：将 Iter-1 实测 PPA（`~1,721 kGE / 293 KB / 0 Latch`、`24/24 CA 2.75%`、`2.93×–3.84×` 流水差距）回填至 [architecture_rationale_4t_20t.md](architecture_rationale_4t_20t.md) 表 4-3、[chip_design_master.md](chip_design_master.md) 表 2-1 与本文件表 5-6b；建立设计/微架构/Bug/管理四分类问题总台账（§5.3）与遗留优化总台账（§5.4）；正式将 `Iter-2A` 动态调整为 **`Phase 2A-0 拍板 → Phase 2A-1 底座全流水化 → Phase 2A-2 视觉叠加`** | 已闭环，转入物理综合流水与覆盖率加固 |
| **`2026-12-21`（v1.6–v2.2 物理可综合 3 级 `mac_pe` + 覆盖率与 KV260 顶层壳 + Iter-1 全仓 123 文件溯源与 `3.1↔3.2` 解耦）** | 用户 + PM + 14 独立 Worktree + `5.1` 红队 | • 抽出 3 级 DSP48E2/ASIC 通用 `mac_pe.sv`（`mxu_top ltp 119→57`）、补齐 `npu_kv260_top` 顶层壳冒烟与 Verilator 三维覆盖率（Line `92.87%` / Branch `91.19%`），沉淀 5 大领域 Skill 与唯一一键回归 `scripts/run_all_tests.py`<br>• 暂停 Iter-2，分 A/B/C 三阶段完成全仓源码/测试头部 `Design-Doc / Sections` 溯源与 `3.1↔3.2` 解耦；`5.1` 两层独立红队拦截并清零 `RT-P0-01`（`pipe_scheduler.py` 硬件循环外边界事件插入缺陷）后签发 `PASS` | 已闭环，转入 Contract v2 加固与 PM 治理 Skill 建制 |
| **`2026-12-22`（v2.3–v2.4 阶段 0 契约前置治理 + Contract v2 / 图级联合 DP / Multi-Tile 条带级联 / 3 类复杂切片压测 + PM 专属 Skill 建制）** | 用户 + PM + `1.3 / 3.1 / 3.2b / 3.2c / 4.1 / 4.2 / 4.3` + `5.1` 红队 | • **先修工作流再改代码**：升级 `AGENTS.md`（v2.4）+ `npu-design-doc`（v2.3）+ `npu-verif-redteam-qa`（v3.1）并新建第六大仓库级 Skill **[`npu-pm-governance`（v1.0）](../.agents/skills/npu-pm-governance/SKILL.md)**，固化“阶段 0 契约原型先于编码 + `5.1` 前置审验（当场拦下 `GEN2_20T l1_kb` P0 与 `pinned_inputs` 双重扣减 P1）+ 五维根因归因 + 测试充分度四列强对账”<br>• **5-API Contract v2 与 3 类复杂切片闭环**：归口冻结 `sw/compiler/ir/op_contract.py`，全线落地泛化 N-D、图级联合 DP、Multi-Tile 条带级联（`arena_size=0`）、`X→{Q,K,V}` 多消费者 L1 共享、声明式 `role_specs` 与显式 `SyncAnchor`；`4.3` 3 类复杂切片（含 0 改调度底座的 4D Conv+Halo / 2-Pass Softmax / 微型 Attention 原型）与全仓 10/10 详设 `TC` 总表校验、`scripts/run_sw_coverage.py`（Python + C/C++ 行覆盖率）全部闭环，`5.1` 终审 **`PASS`（`232/232` 全绿）** | **Iter-1 彻底收口，具备进入 `Iter-2A（Phase 2A-1 硬件底座全流水化 → Phase 2A-2 视觉叠加）`全部条件**（KV260 到货后异步核销 `G2-Board`） |

### 5.2 每轮迭代结束后的量化复盘标准（一图还原 + 问题剖析 + 团队对比）

每轮迭代（`Iter-0 / Iter-1 / Iter-2A / Iter-2B / Iter-3A / Iter-3B`）准出前，PM 必须完成以下 **5 项强制量化复盘交付**（含代码量统计与测试用例/覆盖率统计），缺少任何一项不得签核进入下一轮：

1. **一图还原投入分布（时间/精力可视化图）**：
   - 每轮复盘必须生成一张 **迭代投入与问题还原图**（Mermaid / SVG 堆叠条形图 + 饼图，归档至 `docs/assets/retro_iter_<N>.svg` 或内嵌 Mermaid），精确还原：**本轮每个工作包（WP）与每个团队实际投入了多少时间/精力（轮次/人时占比）**，并拆清 **“正向设计编码” vs. “联调排障” vs. “返工消耗”** 的比例，一眼看出精力花在了哪里、哪里存在隐蔽黑洞。
2. **问题总量、分类统计与典型案例解剖**：
   - 按 6 类标准问题归因统计本轮遇到的全部问题数量、占比与平均耗时：**① 协议/契约歧义、② 微架构死锁/反压、③ 数值精度/量化偏差、④ 环境与工具链故障、⑤ 跨团队接口变更漏同步、⑥ 性能/面积 PPA 退化**；
   - 必须挑出本轮 **Top-3 典型问题** 逐一举例写透：**具体现象 → 根因定位 → 损失了多少时间/精力 → 固化进哪条自动化门禁或角色手册以防复发**。
3. **团队/席位表现横向对比（领先 vs. 滞后量化对照）**：
   - 严禁一团和气，必须按 4 个硬指标对全部参与团队/席位拉通排序对比：**① 按期交付率、② 首次过审率（红队/QA 一次通过率）、③ 返工次数与阻塞耗时、④ 引入 Bug 数 vs. 主动拦截 Bug 数**；
   - 明确点出 **表现最好的 1–2 个团队/席位（提炼可复制做法）** 与 **相对滞后或返工最多的 1–2 个团队/席位（客观定性根因：是上游输入不清、自身边界漏测，还是跨团队协同失位）**。
4. **可验收的改进项与角色 Skill/Playbook 强制升级闭环**：
   - 每一条短板都必须转化为可检查的改进行动；**凡复盘识别出某团队/席位表现滞后、返工偏高或遗漏关键自检，必须把修订该团队的专属角色手册/Skill（`agents/<team>/<role>.md` 中的工作流、竞分要求、自检清单或禁止事项）作为强制改进对象之一**，同时视情补充 `check_workflow.py`/CI 静态门禁或调整下轮依赖，并在下一轮复盘开头核销生效。

#### （1）Iter-1 实际投入分布与正向/联调/返工拆解图（2026-12-18 实测）

```mermaid
xychart-beta
    title "Iter-1 各团队有效投入点分布（总计 100 点：正向开发 76% / 跨栈联调 14% / 红队返工 10%）"
    x-axis ["1.4 CA模型", "2.1-2.3 芯片RTL+FPGA", "3.1-3.2 算子+编译器", "3.3 Host驱动", "4.1-4.4 验证QA", "5.1 红队+PM"]
    y-axis "投入点（占比%）" 0 --> 35
    bar [11, 29, 21, 12, 19, 8]
```

**图 5-1：Iter-1 各团队有效投入点与正向/联调/返工拆解图**

> **投入结构解读**：全轮 **正向设计与编码占 76%**、**Wave 2B 跨栈联调与校准占 14%**、**Stage 1 红队返工占 10%**。由于 Stage 1 独立红队在写代码前就一次性拦截清零了 6 P0 + 6 P1 跨团队协议漏洞，Stage 2 Wave 2B **全栈首次合龙实现 0 业务代码返工（`rtl/`、`sw/` 零回归修改）**，将联调与返工黑洞压至极低水平。

#### （2）每轮迭代问题分类统计与典型案例剖析表

**表 5-2：迭代问题分类统计与典型案例剖析台账**

| 迭代节点 | 问题总数 | 主要问题类型与数量占比（6 类拆解） | Top-3 典型问题举例（现象 → 根因 → 耗时损失 → 防复发门禁） |
| :--- | :---: | :--- | :--- |
| **`Iter-0`（G1 冻结）** | 3 | 协议/参数口径 2（67%）、历史目录残留 1（33%） | 1. **L1/SRAM/逻辑预算多文档口径漂移** → 统一以 `npu_sku_params.jsonc` 为 SSOT（301 KB 精确 SRAM / 2,535 kGE）并纳入 `check_workflow.py`。<br>2. **仓库残留 `arch/specs/transformer/` 旧文** → 彻底清理，强化零历史包袱审查。 |
| **`Iter-1`（MLP + KV260 打包）** | **20**<br>*(Stage 1 拦 15 + Wave 2B 拦 2 + Stage 3 P2 拦 3)* | ① 协议/契约歧义 **7（35%）**<br>② 微架构死锁/反压 **4（20%）**<br>③ 数值精度/量化 **1（5%）**<br>④ 环境与工具链 **3（15%）**<br>⑤ 跨团队接口漏同步 **2（10%）**<br>⑥ PPA/资源综合 **3（15%）** | 1. **Stage 1 红队前移拦截 6 P0 + 6 P1（如 `pv_worker.py` IPC 帧号/CLI 分歧、`npu_sim_bridge.h` 签名冲突、跨 Tile L1/ACC WAR 竞态、`RESET_DRAIN` 2b 状态截断、`T_mxu` 16 拍 ACC 写回误差）** → 根因：多团队并发撰写详设时对隐含默认行为（如 `l1_zp_addr==0`、512b ACC 写回带宽）各自假设 → 耗时损失：约 10% 返工修订 LLD（避免数小时代码返工） → 防复发：保留 Stage 1 强制单真源头文件/DTS 逐字对拍 + 5-pipe 向量时钟静态门禁。<br>2. **Wave 2B `npu_sim_bridge.cpp` AXI4-Lite 握手超时 + `RTL_SV_FILES` 文件名偏差** → 根因：盲写测试桥接在 `step_one_cycle()` 上升沿**之后**才采样 `*ready`（错过单拍接受窗口）且未对齐最终 `.sv` 文件名 → 耗时损失：约 4% 联调时间 → 防复发：已反写至 `agents/qa/4.1_hw_dv_engineer.md`（强制 pre-posedge 采样与 RTL 文件清单脚本校验）。<br>3. **Stage 3 红队发现 `core_frontend.sv` `inst_mem` 异步读被 Yosys 展开为 32,768 FF + KV260 `run_kv260_smoke.sh` 缺少 `npu_mlp_smoke` 可执行目标** → 根因：RTL 虽加 `ram_style="block"` 却在异步读+复位块中写数组；Runtime 仅构建 `.a` 库未产出板端 CLI 工具 → 耗时损失：无阻塞（记入 Pre-WP-17b P2 清单） → 防复发：已反写至 `agents/chip/2.1_rtl_module_designer.md`（强制检查 Yosys `Replacing memory with list of registers` 告警为 0）与 `agents/sw/3.3_host_runtime_driver_engineer.md`（交付板端工具必须闭环到可执行产物）。 |
| **`Iter-2A`（视觉 YOLOv8s）** | `待统计` | `同上 6 类量化占比` | `待 Iter-2A 结束举例填充` |
| **`Iter-2B`（LLM 3B + 4T PPA）** | `待统计` | `同上 6 类量化占比` | `待 Iter-2B 结束举例填充` |
| **`Iter-3A/3B`（KV260 + 20T）** | `待统计` | `同上 6 类量化占比` | `待 Iter-3 结束举例填充` |

#### （3）团队/席位量化表现对比与改进闭环表

**表 5-3：分迭代团队/席位表现横向对比（领先 vs. 滞后）与改进跟踪台账**

| 迭代节点 | 表现领先团队/席位<br>（按期率 / 一次过审率 / 亮点） | 相对滞后团队/席位<br>（返工次数 / 阻塞耗时 / 短板根因） | 精力投入占比异常点<br>（正向 vs. 联调 vs. 返工） | 固化改进措施<br>（含 `agents/` Skill 修订 + CI 门禁 · 责任人 · 核销节点） |
| :--- | :---: | :---: | :---: | :--- |
| **`Iter-0`** | **`1.2` 芯片微架构 & ISA**：SSOT 双 JSONC + `gen_ssot_headers.py` 一次性通过校验 | **PM（初期）**：未在 `project_plan.md` 中清晰阐明自动生成 `.svh/.h/.py` 的用途 | 正向 88% / 返工 12% | 在 `project_plan.md` 补齐直观机理解释段；所有参数收敛到 SSOT（已核销） |
| **`Iter-1`** | **① `5.1` 独立红队**：Stage 1 精准拦截 6 P0+6 P1、Stage 3 实机复跑 103/103 用例并抓出 `inst_mem` 32K FF 展开与 KV260 CLI 缺失（拦截率 100%）。<br>**② `3.1–3.2` 算子与编译器** & **`1.4` PPA/CA**：Wave 2A/2B 零业务 Bug、自研纯 Python `.onnx` Protobuf + 5-pipe 向量时钟竞争检测；CA 24/24 点均值误差 `2.71%` 且精准产出 `OPT-I2-01..06` | **① `2.1–2.3` 芯片 RTL**（Wave 2A 耗时最长且留 1 项 P2）：未检查 Yosys `Replacing memory` 告警致 `inst_mem` 展开为 32K FF，且 Iter-1 功能态 FSM 吞吐距 4T 流水目标差 `2.92x–3.71x`。<br>**② `3.3` Host 驱动 & `4.4` 板端脚本**：Stage 1 初期未与 `4.1` 对齐 IPC/ABI（1 次 LLD 返工），且 `Makefile` 仅产 `.a` 未产 `run_kv260_smoke.sh` 所需的 `npu_mlp_smoke` 二进制 | 正向 76% / 联调 14% / 返工 10%（另受并发模型 429 限流影响，由 PM 错峰调度化解） | 1. **已修订 `agents/chip/2.1_rtl_module_designer.md`**：新增 Yosys 零 `Replacing memory with list of registers` 告警门禁 + 同步读 SRAM 宏规范（责任人：`chip-rtl`，核销：Pre-WP-17b / Iter-2A）。<br>2. **已修订 `agents/sw/3.3_host_runtime_driver_engineer.md`**：新增板端验收脚本必须链接真实可构建 CLI/SO 产物 + `udmabuf` sysfs 互斥锁门禁（责任人：`sw-runtime`，核销：Pre-WP-17b / Iter-2A）。<br>3. **已修订 `agents/qa/4.1_hw_dv_engineer.md`**：新增 Verilator AXI 握手 pre-posedge 采样铁律与跨层脚本真实调用校验（责任人：`verif-qa`，核销：Iter-2A）。<br>4. **已修订 `scripts/check_workflow.py`**：允许 `sw/*/docs/*.md` 与 `rtl/docs/*.md` 同口径通过工作流文档门禁（已核销）。 |
| **`Iter-2A`** | `待 PM 量化填充` | `待 PM 量化填充` | `待填充` | `待填充` |
| **`Iter-2B`** | `待 PM 量化填充` | `待 PM 量化填充` | `待填充` | `待填充` |
| **`Iter-3A/3B`** | `待 PM 量化填充` | `待 PM 量化填充` | `待填充` | `待填充` |

#### （4）每轮迭代各模块代码量（LOC）、编程语言与软硬件逻辑架构抽象分布（由 `python3 scripts/count_loc.py --arch --svg` 实测生成）

![图 5-2：Edge-AI NPU Iter-1（v2.3）软硬件逻辑模块有效代码量架构分布总览（总计 50,278 有效 LOC · 153 源码文件 · 60 篇设计文档共 12,773 有效文档行）](assets/iter1_loc_architecture_breakdown.svg)

> **架构视角代码结构核心解读（v2.3 契约 v2 + 3 类复杂切片收口实测）**：
> - **验证/建模代码量（`19,211 LOC`，38.2%）达到芯片 RTL+FPGA 代码量（`5,854 LOC`，11.6%）的 `3.28×`**，其中直接压测 RTL 的 `L1 UT + KV260 Top + L2 ISG` 达 **`5,611 LOC`**，`4.3 编译器 QA` 扩充至 **`3,242 LOC`**（含 3 类复杂计算图切片与零侵入外部算子原型），`4.2 Kernel QA` 达 **`2,064 LOC`**，`4.4 E2E QA` 达 **`2,323 LOC`**。
> - **软件全栈（`20,148 LOC`，40.1%）按 `1.3` 冻结契约高度解耦**：其中 `3.2 编译器`（`ir + 3.2a + 3.2b + 3.2c`）合计 `11,616 LOC`、`3.3 Host Runtime/HAL`（C11/C++17）合计 `5,030 LOC`、`3.1 算子策略库` 合计 `3,502 LOC`。
> - **硬件 RTL（`5,276 LOC`，纯 SystemVerilog）高度紧凑 + 全仓 60 篇文档（`12,773` 有效行）零代码倾倒**：全部 124 个受管源码/测试文件头部 `Design-Doc / Sections` 溯源与 10/10 详设 `TC-ID` 总表均 100% 通过自动校验。

**表 5-4a（层 2）：`Iter-1`（v2.3 实测 · `scripts/count_loc.py --arch`）软硬件四大逻辑架构域汇总**

| 逻辑架构域 | 主要编程语言 | 代码文件数 | 有效代码行 (LOC) | 代码占比 | 文档文件数 | 有效文档行 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **硬件芯片与 FPGA（RTL + Bring-up）** | `SystemVerilog / Tcl / XDC / DTSI / Shell` | 24 | 5,854 | **11.6%** | 6 | 2,639 |
| **软件全栈（算子 + 编译器 + Runtime/HAL）** | `Python 3 / C11 / C++17 / Makefile` | 60 | 20,148 | **40.1%** | 6 | 4,174 |
| **独立验证与周期建模（PV + CA + L1/L2/L3 QA）** | `Python 3 / C++17 / SystemVerilog / Shell` | 52 | 19,211 | **38.2%** | 6 | 2,330 |
| **架构 SSOT 与工程门禁脚手架（arch + scripts）** | `Python 3 / JSONC / Shell / Makefile` | 17 | 5,065 | **10.1%** | 42 | 3,630 |
| **总计** | **多语言全栈（7 类）** | **153** | **50,278** | **100.0%** | **60** | **12,773** |

**表 5-4b（层 3）：`Iter-1`（v2.3 实测 · 与图 5-2 逐行一致）软硬件各逻辑子模块编程语言与代码规模归属总表（28 个逻辑模块）**

| 归属域 | 逻辑子模块 | 主要编程语言 | 代码文件数 | 有效代码行 (LOC) | 域内占比 | 有效文档行 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `HW` | `2.1a` Core Frontend（译码 / 4 级循环 / AGU / Shadow CSR / Event） | `SystemVerilog` | 2 | 1,066 | 18.2% | 538 |
| `HW` | `2.2` SoC Top & KV260 Wrapper（集成 / AXI 互联 / CDC / PPA） | `SystemVerilog` | 3 | 867 | 14.8% | 471 |
| `HW` | `2.1b` TMA_LD/ST（2D DMA / 4KB 拆包 / L1 拷贝） | `SystemVerilog` | 2 | 852 | 14.6% | 336 |
| `HW` | `2.1c` MXU & Dual-Bank ACC（`PHYS_K0` 参数化折叠阵列 + 3 级 `mac_pe`） | `SystemVerilog` | 3 | 758 | 12.9% | 657 |
| `HW` | `2.3` FPGA KV260（Tcl / XDC / DTS / 上板脚本与客户手册） | `Tcl / XDC / DTSI / Shell` | 6 | 578 | 9.9% | 365 |
| `HW` | `2.1c` PPU（融合 Bias / Requant / Act / Residual） | `SystemVerilog` | 1 | 408 | 7.0% | 0 |
| `HW` | `2.1a` Global CSU（AXI-Lite MMIO / IRQ / PMU / 软复位） | `SystemVerilog` | 1 | 380 | 6.5% | 0 |
| `HW` | `2.1b` L1 Crossbar & 16-Bank SRAM | `SystemVerilog` | 2 | 345 | 5.9% | 0 |
| `HW` | `2.1c` Vector ALU（16-lane SIMD / 标量运算） | `SystemVerilog` | 1 | 328 | 5.6% | 0 |
| `HW` | `2.1` RTL SSOT Headers & Pinlist 总览（自动生成真源） | `SystemVerilog` | 3 | 272 | 4.6% | 272 |
| `SW` | `3.1` NPU 算子策略库与共享原语（`sw/kernels/`, `sw/common/`） | `Python 3` | 7 | 3,502 | 17.4% | 943 |
| `SW` | `3.2c` 编译器 · 代码生成与静态门禁（`SyncAnchor` / `.npub` / CLI / 单测） | `Python 3` | 10 | 3,383 | 16.8% | 1,318 |
| `SW` | `3.2a` 编译器 · 前端与量化（ONNX / QDQ / Layer A+B 融合 / 单测） | `Python 3` | 9 | 3,279 | 16.3% | 661 |
| `SW` | `3.2b` 编译器 · 调度与 L1 规划（Joint DP / 条带级联 / 共享 L1 / 单测） | `Python 3` | 6 | 3,249 | 16.1% | 657 |
| `SW` | `3.3` Host HAL 三后端（PV / Sim / UIO / CSU Helper） | `C11 / C++17 / Header` | 10 | 2,360 | 11.7% | 0 |
| `SW` | `3.2` 编译器冻结 IR 与 `op_contract.py` 契约（`sw/compiler/ir/`） | `Python 3` | 9 | 1,705 | 8.5% | 0 |
| `SW` | `3.3` Host Runtime 单测与 Mock（ASan+UBSan 全边界） | `C++17 / Python 3` | 3 | 1,644 | 8.2% | 0 |
| `SW` | `3.3` Host Runtime 核心与板端 CLI（`.npub` / CRC32 / `npu_mlp_smoke`） | `C11 / C++17 / Makefile` | 6 | 1,026 | 5.1% | 595 |
| `VERIF` | `4.1` L1 UT / KV260 Top / SimBackend 桥接 / AXI4 检查器 / 覆盖率驱动 | `C++17 / Python 3 / SV / Shell` | 8 | 4,159 | 21.6% | 0 |
| `VERIF` | `1.4` 周期精确 CA Model 与 Roofline（`verif/ca_model/`） | `Python 3` | 11 | 3,766 | 19.6% | 592 |
| `VERIF` | `4.3` 编译器 QA（融合 / 量化 / 23 负例 / 最优性 / 3 类复杂切片） | `Python 3` | 7 | 3,242 | 16.9% | 477 |
| `VERIF` | `4.4` Sys & E2E QA（磁盘 `.onnx` → `npuc` → 板级 C Runtime） | `Python 3 / C++17` | 9 | 2,323 | 12.1% | 454 |
| `VERIF` | `4.1` Bit-Exact PV Model & IPC Worker（`verif/pv_model/`） | `Python 3` | 8 | 2,205 | 11.5% | 0 |
| `VERIF` | `4.2` 独立 FP64 Kernel QA（双折叠态 56 次 RTL + Contract v2） | `Python 3` | 4 | 2,064 | 10.7% | 352 |
| `VERIF` | `4.1` L2 Core ISG & Epoch 字节级 SCB（`verif/core_isg/`） | `Python 3 / C++17` | 5 | 1,452 | 7.6% | 455 |
| `INFRA` | `0.x` 工程自动化、一键回归、覆盖率与门禁脚本（`scripts/`） | `Python 3 / Shell` | 13 | 4,681 | 92.4% | 0 |
| `INFRA` | `1.x` 硬件 SSOT 配置与 ISA 规范（`arch/`） | `JSONC` | 2 | 331 | 6.5% | 564 |
| `INFRA` | `0.x` 顶层主干设计文档、六大 Skill 与角色手册（`docs/`, `agents/`, `.agents/`） | `Markdown` | 0 | 0 | 0.0% | 2,863 |

**表 5-4c（层 1）：`Iter-1`（v2.3 实测 · `scripts/count_loc.py`）按源码目录编程语言、有效代码行（LOC）与文档行数明细**

| 目录模块 | 主要编程语言（文件分布） | 代码文件数 | 有效代码行 (LOC) | 文档文件数 | 有效文档行 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 1. Arch & SSOT (`arch/`) | `JSONC (2)` | 2 | 331 | 3 | 564 |
| 2. Chip RTL (`rtl/`) | `SystemVerilog (18)` | 18 | 5,276 | 5 | 2,274 |
| 3. FPGA Bring-up (`fpga/`) | `Tcl (3), XDC (1), DeviceTree (1), Shell (1)` | 6 | 578 | 1 | 365 |
| 4. NPU Kernels (`sw/kernels/`) | `Python 3 (7)` | 7 | 3,502 | 1 | 943 |
| 5. Compiler IR & Contract v2 (`sw/compiler/ir/`) | `Python 3 (9)` | 9 | 1,705 | 0 | 0 |
| 6. Compiler Frontend/Midend (`sw/compiler/frontend,midend/`) | `Python 3 (8)` | 8 | 2,129 | 0 | 0 |
| 7. Compiler Backend, CLI, Tests & Docs (`sw/compiler/`) | `Python 3 (17)` | 17 | 7,782 | 4 | 2,636 |
| 8. Host Runtime & HAL (`sw/runtime/`) | `C11 (6), C++17 (4), C/C++ Header (8), Makefile (1)` | 19 | 5,030 | 1 | 595 |
| 9. PV Model (`verif/pv_model/`) | `Python 3 (8)` | 8 | 2,205 | 0 | 0 |
| 10. CA Model (`verif/ca_model/`) | `Python 3 (11)` | 11 | 3,766 | 2 | 592 |
| 11. HW DV & Verilator SimBackend (`verif/ut,core_isg/`) | `Python 3 (6), C++17 (5), SystemVerilog (1), Shell (1)` | 13 | 5,611 | 0 | 0 |
| 12. Kernel/Compiler/E2E QA & Docs (`verif/kernel,compiler,e2e,docs/`) | `Python 3 (18), C++17 (2)` | 20 | 7,629 | 4 | 1,738 |
| 13. Tooling & CI (`scripts/`) | `Python 3 (12), Shell (1)` | 13 | 4,681 | 0 | 0 |
| 14. Master Docs, Six Skills & Playbooks (`docs/`, `agents/`, `.agents/`) | `Markdown (35)` | 0 | 0 | 35 | 2,863 |
| Other（`sw/common/` 共享原语 + 根目录 `AGENTS.md` / `README.md`） | `Python 3 (2), Markdown (4)` | 2 | 53 | 4 | 203 |
| **合计** | **`SystemVerilog` / `C11` / `C++17` / `Python 3` / `Tcl·XDC·DTSI` / `JSONC`** | **153** | **50,278** | **60** | **12,773** |

#### （5）全栈测试用例统计分析、结构占比、覆盖短板与具体用例表直达入口

> **文档分工与“开发白盒 vs 独立 QA”术语说明**：
> - **文档分工**：**PM 项目管理文档（本节）负责全局视角下的测试用例统计分析、维度占比、覆盖率短板诊断与反虚假测试审计**；**具体测试用例明细全部维护在各测试设计文档（`verif/docs/4.1–4.4`）与模块详设（`sw/*/docs/*_lld.md`、`verif/ca_model/p1_ca_model_lld.md`、`docs/software_design_master.md`）中**，并由 `scripts/check_workflow.py --check-tc-tables` 执行双向自动强校验（保证全仓 **11/11 详设 ↔ `215/215` Python 测试函数 + `17` C++/Verilator 套件 100% 同步**，下方表 5-5 可一键直达）。
> - **“白盒自测（Dev UT）” vs “独立 QA（盲测）”的区别**：**白盒自测**（归属 `3.1 / 3.2 / 3.3` 研发团队，位于 `sw/*/tests/`）由开发者本人编写，直攻内部辅助函数、算法边界和局部错误分支，反馈极快（毫秒级），但存在“同一作者理解偏差导致测与写一起错”的同源盲区；**独立 QA（盲测）**（归属 `4.1–4.4` 独立测试团队，位于 `verif/`）由不同席位仅凭冻结契约另起炉灶编写独立真值（如 `FP64 / Fraction` 黄金参考）并直打真实 Verilator RTL 与 Host C 驱动，不复用研发内部实现，专门防范共模失效与“自己测自己假绿”。
> - **芯片测试“顶层入口数 ≠ 底层激励数”**：表 5-5 中芯片 DV 的 `8`（L1）与 `3`（L2）为 Python 回归套件入口数，而非 11 条单测——其内部实际展开为 **29 项隔离边界 × 5 种 RTL 网表（`K0=8/4/2` + `WDT512` + 互质双时钟 CDC）+ 8 初态 X 压测 + 80 组四模板随机核级种子 + 6/6 双端异常恢复**，再叠加 `4.2 / 4.3 / 4.4` 实打 Verilator RTL 的 65+ 次全栈仿真，共同支撑全片 Line `92.87%` / Branch `91.19%` 覆盖率。

![Iter-1 全仓 232 项自动化测试用例按模块与验证角色分布统计图](assets/iter1_test_analytics.svg)

**图 5-3：Iter-1 全仓 232 项自动化测试用例按模块与验证角色分布统计图**

**表 5-5a：Iter-1 全栈测试用例按五大验证维度统计分析与覆盖短板诊断表**

| 验证维度 | 典型归属套件 | 用例项数（占比） | 核心覆盖目标与深度 | 当前短板 / 下一阶段重点补强 |
| :--- | :--- | :---: | :--- | :--- |
| **1. 正向功能与位精确数值（0-ULP）** | `4.1 PV/L1/L2`、`4.2`、`4.4`、`3.1/3.2` | **~76 项（32.8%）** | 19/19 Iter-1 ISA、FP64/`Fraction` 三方对拍、56 次双折叠态 Verilator RTL、真 `.onnx → C Runtime → RTL` 全链 | 已 100% 达标；Iter-2A 扩 `Conv2D/DWConv/Resize/FP16` 与 **YOLOv8s 交互视觉 Demo App** |
| **2. 极端边界、尾块与并发硬件压力** | `4.1 L1/ISG`、`4.2`、`3.1`、`3.2b` | **~48 项（20.7%）** | 非对齐奇偶尾块 + 64B `0xDE` 哨兵、`±128` 极值、8 初态 X-prop、`100:173` 双时钟 CDC、`npu_kv260_top` 顶层壳、`>540` 指令跨窗重填 | `vector_top` Line `83.64%`、`global_csu` Toggle `42.92%`、`core_frontend` Toggle `41.93%` 待 `Iter-2A` 拉升 |
| **3. 负面故障注入、安全门禁与异常恢复** | `4.3 neg`、`4.1 L1/ISG`、`3.3`、`4.4` | **~46 项（19.8%）** | `23/23 (100%)` 编译器错误码、`6/6` 硬件异常 + 中途软复位双端 `PV==RTL`、畸形 `.npub`、写 `G0`、双向 `strict_cache=1` 毒化 | 仿真态 100% 闭环；Linux `/dev/uio0` 真板异常注入待 KV260 到货核销 `G2-Board` |
| **4. 性能最优性、L1 效率与 CA 校准** | `1.4 CA`、`4.3 opt`、`3.2b`、`3.3` | **~32 项（13.8%）** | 24/24 点 `CA vs RTL` 均值 `3.08%`、4T/20T Roofline、6 类大规模调度最优性与 `A/B-Stationary`、Host `seq_pos` `0.11 us < 5 us` | `eval_kernel.py` 待扩充支持外部候选策略与自动回写 `TacticCostCache`（`OPT-EVAL-AI-LOOP`） |
| **5. 跨模块契约、复杂拓扑与零侵入扩展** | `1.3 IR`、`3.1/3.2b/3.2c`、`4.2`、`4.3 slices` | **~30 项（12.9%）** | Contract v2 6 维预算、切片 A（Multi-Tile 条带级联）& 切片 B1（`X→{Q,K,V}` 共享 L1）真 RTL 4 路 0-ULP、切片 C 0 改底座原型 | 切片 C 原型仅验调度与 `SyncAnchor` 协议，真实 Conv2D / 2-Pass Softmax 数值算子按计划在 `Iter-2A / 2B` 落地 |

**表 5-5：`Iter-1`（v2.4 PM 四列强对账 · 按当期目标核查文档设计数 vs 源码实跑数 vs 真实覆盖率与反虚假测试结论，点击文档链接直达具体 `TC` 表单）**

| 模块 / 归属席位 | 当期 Iter-1 目标对齐与评估 | 具体测试用例文档与设计数（点击直达） | 源码实现 / 实跑通过 | 实测覆盖率与虚假/受限测试核查结论（`5.1` 复核） |
| :--- | :--- | :---: | :---: | :--- |
| **`1.3 / 3.2` 编译器白盒**（`sw/compiler/`） | **达标（无缺失）**：ONNX 导入、可配量化、Contract v2、Joint DP、Multi-Tile 级联、`SyncAnchor` 与 39 条 ISA 编码 | [IR 表 1-5 (10)](software_design_master.md) · [3.2a 表 7-3 (21)](../sw/compiler/docs/3.2a_frontend_quant_lld.md) · [3.2b 表 7-6 (26)](../sw/compiler/docs/3.2b_scheduler_l1_lld.md) · [3.2c 表 6-4 (32)](../sw/compiler/docs/3.2c_codegen_npub_lld.md) | **89 / 89 PASS** | Line: IR **`93.67%`** / `3.2a` **`93.41%`** / `3.2b` **`92.46%`** / `3.2c` **`90.90%`**；**0 虚假测试**（均直连真实编译管线与 `PVModel` 对拍） |
| **`3.1` 算子库白盒**（`sw/kernels/`） | **达标（无缺失）**：4 个 P1 算子、Contract v2 5 契约、`TacticPool`、`TensorBinding` 与显式 `SyncAnchor` | [p1_kernels_lld.md 表 6-3 (24)](../sw/kernels/docs/p1_kernels_lld.md) | **24 / 24 PASS** | Line **`93.04%`**；**0 虚假测试**（全数经 `3.2c verify_static_gates` 与 64b 往返实校验） |
| **`3.3` Host Runtime 白盒**（`sw/runtime/`） | **仿真态达标 / 真板待核销**：`.npub` 加载、48b MMIO、RW1C+屏障、`seq_pos` 与 20 轮 ASan/UBSan | [p1_runtime_hal_lld.md 表 6-3 (9)](../sw/runtime/docs/p1_runtime_hal_lld.md) | **9 / 9 PASS** | C/C++ gcov **`89.01%`**（Mac 活跃 `88.54%`）；**受限透明标注**：Mac 单测使用 `mock_sim_bridge / mock_pv_worker` 覆盖协议，真实 Linux `/dev/uio0` + CMA 需待 KV260 `G2-Board` 实板核销 |
| **`4.1` 黄金 PV Model**（`verif/pv_model/`） | **达标（无缺失）**：19 条 Iter-1 活性 ISA 位精确行为与 6 类硬件异常 | [4.1_hw_dv_lld.md 表 2-3 (8)](../verif/docs/4.1_hw_dv_lld.md) | **8 / 8 PASS** | Line **`78.70%`**（19 条 Iter-1 指令 100% 命中，未命中行为 P2/P3 预留指令桩）；**0 虚假测试** |
| **`1.4` 周期精确 CA Model**（`verif/ca_model/`） | **达标（无缺失）**：`D_pipe=3` 24 点 RTL 校准 `<15%`、`hw_cost_primitives` 共享与 4T/20T Roofline | [p1_ca_model_lld.md 表 6-3 (19)](../verif/ca_model/p1_ca_model_lld.md) | **19 / 19 PASS** | Line **`86.67%`**；24/24 点 vs Verilator RTL 实测误差均值 `3.08%`（最大 `9.08%`）；**0 虚假测试** |
| **`4.1` 芯片 L1 七模块 + KV260 顶层壳**（`verif/ut/`） | **达标（无缺失）**：7 模块隔离边界、`npu_kv260_top` 包装壳、双时钟 CDC 与 8 初态 X-prop | [4.1_hw_dv_lld.md 表 3-3 (8 套件 / 29 定向子用例)](../verif/docs/4.1_hw_dv_lld.md) | **8 / 8 套件 PASS**<br>*(展开 29 子用例 × 5 网表 + 8 X-init)* | RTL 汇总 Line **`92.87%`** / Branch **`91.19%`** / Toggle **`69.31%`**（`mac_pe` 三项 100%，0 AXI 违例）；**0 虚假测试**（直驱 Verilator 真网表） |
| **`4.1` 芯片 L2 多模板 ISG**（`verif/core_isg/`） | **达标（无缺失）**：4 模板并发 `TMA_LD\|\|MXU`、`19/19` ISA 与 `6/6` 硬件异常双端 `PV==RTL` | [4.1_hw_dv_lld.md 表 4-3 (3 套件 / 80 随机种子 + 7 故障)](../verif/docs/4.1_hw_dv_lld.md) | **3 / 3 套件 PASS**<br>*(60 `K0=8` + 20 `K0=2` + 24 X-init + 7 故障恢复)* | 19/19 ISA RTL 100% 命中，6/6 异常 + Soft-Reset 双端实打 RTL（无 PV-Only）；**0 虚假测试** |
| **`4.2` 独立算子 QA**（`verif/kernel_qa/`） | **达标（无缺失）**：独立 FP64/`Fraction` vs `PV` vs `RTL(K0=8/2)` 56 次实测 + Contract v2 盲测 | [4.2_kernel_qa_lld.md 表 4-5 (14)](../verif/docs/4.2_kernel_qa_lld.md) | **14 / 14 PASS**<br>*(内含 56 次双折叠态真实 RTL)* | 56 次真实 Verilator `K0=8/2` 0-ULP 对拍 + 64B `0xDE` 哨兵；**0 虚假测试** |
| **`4.3` 独立编译器 QA**（`verif/compiler_qa/`） | **达标（机制已验透）**：`23/23` 负例、6 类最优性/RTL 与 **3 类复杂切片压测** | [4.3_compiler_qa_lld.md 表 6-5 (46)](../verif/docs/4.3_compiler_qa_lld.md) | **46 / 46 PASS** | **切片 A（`16,542/19,855 cyc`）与切片 B1（`3,782/4,617 cyc`）均已通过真实 Verilator RTL `K0=8/2` + Host C Runtime `strict_cache=1` 4 路 0-ULP 对拍（0 AXI 违例）**；**受限透明标注**：切片 C 外部原型（4D Conv+Halo / 2-Pass Softmax / 微型 Attention）以合法 P1 指令体验证 `3.2b/3.2c` 零侵入协议，真实 Conv/Softmax 数值按计划在 Iter-2A/2B 落地 |
| **`4.4` 驱动与系统 E2E QA**（`verif/e2e/`） | **仿真 E2E 达标 / 真板待核销**：真磁盘 `.onnx → npuc → .npub → libnpu_runtime(C) → PV == Sim(RTL)` | [4.4_sys_e2e_qa_lld.md 表 6-2 (12)](../verif/docs/4.4_sys_e2e_qa_lld.md) | **12 / 12 PASS** | 全栈 C Runtime + Verilator RTL `K0=8/2` 0-ULP + `strict_cache=1` 毒化；**受限透明标注**：KV260 上板脚本已过语法/打包校验，真机执行待 `G2-Board` 硬件到货 |
| **全仓一键回归总计** | **`python3 scripts/run_all_tests.py`**（4 门禁含双向 `--check-tc-tables` + `fpga` 静态检查 + 10 套件） | **11/11 详设 1:1 双向 `TC` 总表全绿（`215/215` Python 函数全映射）** | **`232 / 232 PASS`**<br>*(0 FAIL / 0 SKIP)* | **RTL Line `92.87%` / Branch `91.19%` · SW Python `90.9%–93.7%` / C++ `89.01%` · 切片 A/B 真 RTL 0-ULP · 0 未标注虚假测试 · `5.1` 终审 `PASS`** |

**表 5-6：`Iter-1`（v2.1 开启 `--coverage-branch` 与 `FE/TMA` 深度定向激励后）Verilator 三维实测 RTL 覆盖率计分卡（`verif/ut/run_coverage.py --seeds 60 --k2-seeds 20`）**

| 覆盖维度 / RTL 模块 | Line 命中 / 总数（%） | Branch 命中 / 总数（%） | Toggle 命中 / 总数（%） | 当前阶段评价与后续演进目标 |
| :--- | :---: | :---: | :---: | :--- |
| **Iter-1 活性 ISA 指令 RTL 命中率** | **`19 / 19 (100.0%)`** | — | — | 全部 19 条 P1 指令在 Verilator RTL 实测执行并经字节级 SCB 比对 |
| **硬件异常中断 + Soft-Reset 恢复 RTL 命中率** | **`6 / 6 (100.0%)`** | — | — | 6 类硬件异常（含 P3 `BARRIER` 陷阱）双端 `PV == RTL` 全闭环 |
| **全芯片 RTL 汇总（14 个可执行 `.sv`）** | **`677 / 729 (92.87%)`** | **`994 / 1,090 (91.19%)`** | **`51,049 / 73,654 (69.31%)`** | **首次开启真实 Branch 覆盖率（`0.0% → 91.19%`）**；Line 跨越 `92.87%`，逼近 G3 `≥95%` 红线 |
| ↳ `core_frontend.sv` / `scalar_rf_256x32.sv` | **`162/166 (97.59%)`** · `7/7 (100%)` | **`141/142 (99.30%)`** · `4/4 (100%)` | **`5,437/12,966 (41.93%)`** · `83.69%` | **重点达标（`81.47% → 97.59%`）**：补齐 `>540` 指令跨窗重填、8 槽 `EXT_BASE`/`@AGU` 及全组 CSR 激励 |
| ↳ `tma_top.sv` / `axi4_4kb_splitter.sv` | **`128/142 (90.14%)`** · `2/2 (100%)` | **`207/224 (92.41%)`** · `12/12 (100%)` | **`14,305/18,246 (78.40%)`** · `63.72%` | **重点达标（`79.53% → 90.14%`）**：补齐精确 32B 跨 4KB 拆包、0 行边界、`COPY_L1` 争抢与全路径软复位排空 |
| ↳ `mac_pe.sv` / `mxu_top.sv` / `acc_dual_bank_32kb.sv` | `27/27 (100%)` · `96/105 (91.43%)` · `5/5 (100%)` | `18/18 (100%)` · `233/246 (94.72%)` · `18/18 (100%)` | `2,560/2,560 (100%)` · `44.20%` · `83.65%` | `mac_pe` Line / Branch / Toggle **三项 100%**；`mxu_top` Branch 达 `94.72%` |
| ↳ `async_fifo_gray.sv` / `npu_top.sv` | `24/24 (100%)` · `3/3 (100%)` | `48/48 (100%)` · `6/6 (100%)` | `74.58%` · `81.42%` | 互质双时钟 CDC 压测令 `async_fifo_gray` Line/Branch 双 100% |
| ↳ `l1_xbar.sv` / `sp_sram_512x256.sv` | `31/32 (96.88%)` · `2/2 (100%)` | `51/60 (85.00%)` · `6/6 (100%)` | `90.96%` · `100.00%` | 4-Master 同 BG 争抢与越界保护全闭环 |
| ↳ `ppu_top.sv` / `global_csu.sv` / `vector_top.sv` | `93.88%` · `89.09%` · `83.64%` | `82.35%` · `80.49%` · `83.78%` | `66.02%` · `42.92%` · `87.36%` | `ppu_top` 跃升至 `93.88%`；`vector_top` 随 Iter-2A 视觉算子继续拉升 |

> *口径透明说明*：启用 Verilator `--coverage-branch` 后，Verilator 将条件分支独立归入 `Branch` 统计桶（`1,090` 监测点），不再重复计入 `Line` 桶（`729` 监测点），全芯片总代码监测点由开启前的 `1,559` 扩细至 **`1,819`**（与 `verilator_coverage --report summary` 逐点精确一致）。

**表 5-6a：`Iter-1`（v2.3）软件栈与仿真模型实测代码行覆盖率统计表（`scripts/run_sw_coverage.py`，Python PEP 669 `sys.monitoring` + C/C++ `llvm-cov gcov`）**

| 软件模块 / 归属席位 | 主要编程语言 | 被测源码文件数 | 命中可执行行 / 总可执行行 | 实测行覆盖率（%） | 覆盖率评价与未覆盖分支说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`3.1` 算子策略库与共享原语**（`sw/common,kernels/`） | `Python 3` | 6 | `1,216 / 1,307` | **`93.04%`** | 达标（`>90%`），未命中行为罕见防御性异常分支 |
| **`1.3 / 3.2` 冻结 IR 与 Contract v2**（`sw/compiler/ir/`） | `Python 3` | 7 | `710 / 758` | **`93.67%`** | 达标（`>90%`），覆盖全部 Contract v2 6 维预算与 3 组原型数据结构 |
| **`3.2a` 编译器前端与量化**（`sw/compiler/frontend,midend/`） | `Python 3` | 6 | `1,446 / 1,548` | **`93.41%`** | 达标（`>90%`），覆盖 Layer A/B 融合与 PTQ/QAT 正交路径 |
| **`3.2b` 编译器调度与 L1 规划**（`sw/compiler/backend/` 前段） | `Python 3` | 5 | `1,018 / 1,101` | **`92.46%`** | 达标（`>90%`），覆盖 Joint DP、Multi-Tile 条带级联与多消费者共享 L1 |
| **`3.2c` 编译器代码生成、门禁与 CLI**（`sw/compiler/backend/` 后段 + `cli.py`） | `Python 3` | 5 | `1,229 / 1,352` | **`90.90%`** | 达标（`>90%`），覆盖 `SyncAnchor`、交错条带与 23/23 负例 |
| **`3.3` Host Runtime & HAL**（`sw/runtime/{core,hal}/`） | `C11 / C++17` | 7 | `1,215 / 1,365` | **`89.01%`** | Mac-Host 活跃路径 **`88.54%`**（`1,128/1,274`），其余主要为 Linux `/dev/uio0` 真板分支（待 `G2-Board` KV260 实测补齐） |
| **`1.4` 周期精确 CA Model**（`verif/ca_model/`） | `Python 3` | 9 | `1,586 / 1,830` | **`86.67%`** | 覆盖全部 Iter-1 流水路径与 4T/20T Roofline，未覆盖行主要为 P2/P3 预留译码分支 |
| **`4.1` Bit-Exact PV Model**（`verif/pv_model/`） | `Python 3` | 6 | `1,053 / 1,338` | **`78.70%`** | 19 条 Iter-1 活性 ISA 100% 命中，未覆盖行主要为 P2/P3 预留指令分支与 CLI 辅助分支 |

#### （6）当前阶段（Iter-1 `G2-Sim` v1.6）实测 PPA 与全栈工程健康度总览看板

> **看板同步说明**：以下实测数据同时已回填至顶层 [1. 架构设计表 5-6](architecture_rationale_4t_20t.md#41-roofline-屋顶性能模型) 与 [2. 芯片设计表 5-1](chip_design_master.md#52-4t-yosys-ppa-与逻辑深度实测)，完整分项原始数据见 [`iter1_ca_calibration_report.md`](../verif/ca_model/iter1_ca_calibration_report.md)、[`2.2_soc_integration_ppa_lld.md`](../rtl/docs/2.2_soc_integration_ppa_lld.md) 与 [`gen1_4t_yosys_ppa_ltp_report.md`](../ppa/gen1_4t_yosys_ppa_ltp_report.md)。

**表 5-6b：`Iter-1`（v1.6）实测 PPA（Performance / Area / SRAM / Logic-Depth / Power-STA）与质量总览看板**

| 评估维度 | 目标预算 / 门禁红线 | Iter-1 v1.6 实测结果（3 级 `mac_pe` 后） | 达成度与关键缺口说明 |
| :--- | :--- | :--- | :--- |
| **逻辑面积（Area · Yosys 4T `K0=8`）** | `2,535 kGE`（`2.22–2.85 MGE`） | **`2,712,194` 同口径原语（`nomap 2,461,458`）≈ `~1,821 kGE`**（占预算 **`71.8%`**，`CDC=1 ~1,839 kGE`）；`0 $_DLATCH` / `0 Warn`；`124,866` DFF 逐位可追溯 | **健康（余量 `~714 kGE`）**；新增 `256×mac_pe` `AREG/BREG/MREG` 流水增 `+100 kGE` 仍低于 `1,400 kGE` MXU 预算（ASIC G3 行列共享可省 `~170 kGE`） |
| **片上存储宏（SRAM `$mem_v2`）** | `301 KB`（精确基线） | **`20` 块真同步 `$mem_v2` = `293 KB`**（`L1 256 + ACC 32 + InstBuf 4 + RF 1 KB`），`0` SRAM 宏退化 | **精确闭合**（剩余 `+8 KB` 为 Iter-2A/2B 激活的 `IBUF 4 KB + LUT_SRAM 4 KB`） |
| **组合逻辑深度（Yosys `ltp -noff`）** | `mac_pe ≤75` · `mxu_top ≤90` | **`mac_pe = 37 (K2) / 51 (K4) / 62 (K8)` PASS**；**`mxu_top = 57 (K2) / 62 (K8)` PASS**（较改造前 `119` 骤降 **`-52.1% / -47.9%`**）；`global_csu = 30`；`tma_top = 248` / `l1_xbar = 128` 待 Phase 2A-1 拆拍 | **MXU 核心时序风险已清零**；`tma_top` / `l1_xbar` 逻辑深度缺口已纳入 `Phase 2A-1` 流水优化单 |
| **实测性能（Perf · Verilator `K0=8/2`）** | `CA` 误差 `<15%`；完整 4T 配置目标 `MFU ≥55%` | • `CA` 24/24 点均值误差 **`3.08%`**（最大 `9.08%`，`acc_en=1` `PIPE_BUSY[2]` 0 拍误差）<br>• `mlp_64x192x192` 实机 **`21,056 / 29,223` 拍**（较改造前 `+0.11% / +0.08%` 零退化），`64×64×64` 反快 `9` 拍（`-2.61%`） | **3 级流水保持 100% 稳态吞吐**；四引擎串行底座（`OPT-I2-01..05`）仍按计划在 `Phase 2A-1` 优先攻克 |
| **主频与功耗（Freq / Power）** | ASIC `1.0 GHz` / KV260 `100–200 MHz` | **暂缺实板 STA/功耗**（已补齐 KV260 Vivado `report_utilization` DSP + `register not absorbed` + `report_cdc` + `report_power` 四项硬断言） | 已建档为 **`GAP-PPA-STA-PWR`**，随 `G2-Board`（Vivado STA）与 `Phase 2A-1`（评估 OpenSTA）闭环 |
| **验证质量与全生命周期 Skill** | 0 FAIL / 0 SKIP / 0 AXI 违例 / 124 文件头溯源 / 10 详设 `TC` 表 / 5 大 Skill v2.3 | **`232/232 PASS`**（`scripts/run_all_tests.py` `rc=0`，含 `--check-headers --check-tc-tables`）· RTL Line **`92.87%`** / Branch **`91.19%`** · SW Python **`90.9%–93.7%`** / C++ **`89.01%`** · `5.1` 阶段 0 前置 + 终审双关 **`PASS` (`0 P0 / 0 P1`)** | 满足 `G2-Sim` v2.3 全部红线；`G2-Board` 待 KV260 到货核销 |

### 5.3 四大问题域分类归档台账（设计类 / 微架构与 PPA 类 / 重要编码 Bug 类 / 管理与分工类）

为防止历史踩坑在后续迭代复发，PM 将全部已暴露的典型问题按**四大问题域**分类建档，每条必须绑定根因、防复发门禁与核销状态：

**表 5-7a：设计方案与文档完备性问题台账（`DES-*`）**

| 编号 | 发现阶段 | 问题现象与根因 | 解决措施与固化门禁 | 状态 |
| :---: | :---: | :--- | :--- | :---: |
| **`DES-01`** | Iter-1 v1.2 | **执行席位擅自拍板算法策略**：编译器前端未经 PM/人类确认自行写死 `per-tensor` 对称量化，未暴露可配置开关 | 落地 `--wgt-quant / --act-quant / --calib-method` + QAT QDQ，并将“拿不准必逐级升级人类拍板”固化进 `AGENTS.md` 铁律 3 | **已闭环** |
| **`DES-02`** | Iter-1 v1.4 | **把 Iter-1 INT8 子集误写为永久架构定义**：`3.2b` 等详设将 `GraphIR` 误称“纯净定点整数计算图”，掩盖了 FP16/BF16/W4A8 全目标 | 沉淀 `SKILL.md` **Rule 0**（全目标架构定义先行、分阶段实施显式标注），全仓 17 篇 LLD 审计清零 | **已闭环** |
| **`DES-03`** | Iter-1 v1.5 | **详设深度不足导致“读代码才挖出方案短板”**：`3.2b` 旧详设未写透 `K_t<=256` 人为上限、仅 `MN` 无 `NM`、无跨块乒乓；硬件缺白盒内部图/Pipeline 图，`3.1` 缺逐算子指令专章 | 沉淀 `SKILL.md` **Rule 11–13**；升级 `3.2b` 三大性能算法 + 第 7 章显式边界表；补齐 `2.1a/b/c/2.2` 白盒详图与 `3.1` 4 算子逐指令专章 | **已闭环** |
| **`DES-04`** | Iter-1 v1.5 | **`3.1` 算子库与 `3.2b` 调度器存在 `TileSpec` 耦合张力**：新增 `B-Stationary` 时需跨席位修改 `sw/kernels` 增补 `b_in_l1` 开关 | 已拍板 **`DEC-I2-KRN-SCHED-BOUNDARY`**（类比 `GCC/ld ↔ libc` 5 项白盒契约 + 两档策略池 + 6 维全局规划），并已在 **Iter-1 v2.2 全面重构中对现有 4 算子完成 `OpFamily` + `TensorBinding` + `TacticPool` + `hw_cost_primitives` + `TacticCostCache` 实装落地** | **已闭环（Iter-1 v2.2 落地）** |

**表 5-7b：硬件微架构与 PPA 瓶颈台账（`UARCH-*`）**

| 编号 | 归属模块 | 问题现象与物理根因 | 解决措施 / 优化单绑定 | 状态 |
| :---: | :--- | :--- | :--- | :---: |
| **`UARCH-01`** | `2.1a Core Frontend` | `inst_mem (512×64b)` 带复位且异步组合读，被 Yosys 展开为 `32,768` FF + `11,469` Mux（前端膨胀至 `131,580` cells） | 改为无复位单口同步 BRAM + `pc_next` 组合前瞻预取（单元直降 **`-73.1%`**、保 `1.0 IPC`），写入 `2.1` 手册零 `Replacing memory` 门禁 | **已闭环** (`a26e002`) |
| **`UARCH-02`** | `2.1b TMA` + `2.1c PPU/VEC` | Iter-1 四引擎采用保守串行 FSM（`TMA_LD 2.13` / `TMA_ST 5` / `PPU 4–6` / `VEC 6 cyc`），致 `mlp_64x192x192` 距完整配置目标慢 **`3.84×`**、AXI 利用率 `<24%` | 绑定 **`OPT-I2-01 / 02 / 03 / 05`**，作为 `Iter-2A Phase 2A-1` 最高优先级先优底座再叠视觉功能 | **已排入 Phase 2A-1** |
| **`UARCH-03`** | `2.1c MXU` | `IBUF_A (2 KB)` 用 `16,384` FF 实现且 `K_t>128 (K_tiles>16)` 触发慢模式逐行重载，实测 `64×256×64` 显著变慢 **`5.5×`** | 绑定 **`OPT-I2-04`**（双缓冲同步 SRAM 宏），一箭双雕消 `5.5×` 性能悬崖并省 **`~90 kGE`** 面积 | **已排入 Phase 2A-1** |
| **`UARCH-04`** | `3.2b` + `2.1b L1` | 全流水 `PRESET_ITER1_VERILATOR` 下，`256×512×256` 同 BG 乒乓（`B_slot0/1` 同处 `BG1`）引发 `8.32%` 单口 SRAM 同 BG 争用 | 绑定 **`OPT-I2-L1-XBG`**（`Aux` 轻量层将 `B_slot1` 映射至空闲 `BG3` 跨 BG 乒乓归零） | **已排入 Phase 2A-2** |
| **`UARCH-05`** | `2.1c MXU` + `2.2` + `2.3` | **单拍组合乘法归约树 + 异步复位阻断 DSP48E2 `PREG` 吸收（人类复核暴露）**：旧 `mxu_top.sv` 将 `16×PHYS_K0×16` 乘加全塞进单拍 `always_comb`（`ltp -noff = 119`）、主块挂异步复位、外部 `acc_reg0/1` 阻碍 `PREG` 吸收，且 `kv260_iter1.xdc` 用 `get_cells -quiet` 静默吞掉 0 匹配约束；另有 `npu_top.sv:234` 与 `async_fifo_gray.sv` 漏标 `ASYNC_REG` | 已沉淀 5 大全生命周期 Skill、落地 `scripts/audit_rtl_depth.py`（Yosys `ltp -noff` 门禁）与 `check_workflow.py --seat` 边界检查，并完成 6 席独立 Worktree 闭环：抽出 3 级 `mac_pe.sv`（`ltp 119→57` / `mac_pe=37`、无异步复位）、补齐 `ASYNC_REG` 与 KV260 XDC/Tcl 四项硬断言、同步 `1.4 CA` (`3.08%`) & `3.2b cost_model`，`4.1` 补跑多随机种子 X-prop 与 `100:173` 双时钟 CDC 全部 PASS（`mac_pe 100%/100%`、`async_fifo_gray 100%`） | **已闭环（v1.6）** |

**表 5-7c：全栈重要编码缺陷与防回归台账（`BUG-*`）**

| 缺陷编号 | 严重级 | 归属模块 | 发现阶段与捕获手段 | 精确根因机理与修复方案 | 修复 Commit & 永久防回归用例 |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **`BUG-RTL-01`** | **P0** | `rtl/global_csu` + `rtl/tma` | Iter-1 v1.3 `4.1` L1 `CSU-05` 盲测 | 运行中途发 `CSU_SOFT_RESET` 时，`ST_RESET_DRAIN` 未向 `tma_top` 发 `drain_req_i` 封锁新 `AR/AW`，同拍竞态漏出孤儿 `AR(rid=0x8)` 致后续任务永久挂死 `PC=0` → 新增 `drain_req_i` 先封锁新请求、排空在途后再拉高软复位 | `a26e002` · `verif/ut/ut_l1_suite.cpp` (`CSU-05` 60 seeds) |
| **`BUG-RTL-02`** | **P0** | `rtl/tma/tma_top.sv` | Iter-1 v1.3 `4.1` L1 `TMA-04b` 盲测 | 多拍连续 `AXI_SLVERR`（未映射页读错）时 `LD_R_BEAT` 仍累加 `ld_stage_cnt_q` 且不切 `LD_WR_L1`，满 64B 后永久拉低 `m_axi_rready=0` 卡死 `ST_FAULT_DRAIN` → 新增 `ld_discard_mode` 丢弃错误拍不计 `stage_cnt`、恒拉高 `rready=1` 至 `RLAST` | `a26e002` · `verif/ut/ut_l1_suite.cpp` (`TMA-04b` `K0=8/2`) |
| **`BUG-COMP-01`** | **P1** | `onnx_importer.py` | Iter-1 v1.3 `3.2` 白盒单测 | `GemmUnsupported` 回退 CPU 时漏注册输出 `TensorDesc`，致 `GraphIR.validate()` 崩溃；动态 Opset-11 `Clip` 静默吞掉非 const 上下界 → 补齐输出 Shape 注册与 `ClipDynamic` CPU 显式降级 | `5f520b3` · `test_32a_frontend_quant_whitebox.py` |
| **`BUG-COMP-02`** | **P1** | `quantizer.py` | Iter-1 v1.3 `3.2` 白盒单测 | 非对称激活量化（`act_symmetric=False`）遇纯正/纯负区间（如 `[1.0, 4.9]`）未将 `0.0` 纳入 `[lo_q, hi_q]`，致 `z` 钳位 `-128` 后上尾 25% 被截顶掉精度 → 强制零点包含区间 `[min(lo,0), max(hi,0)]` | `5f520b3` · `test_32a_frontend_quant_whitebox.py` |
| **`BUG-COMP-03`** | **P1** | `csr_optimizer.py` | Iter-1 v1.3 `3.2` 白盒单测 | Pass A LICM 未检查循环内写之前是否存在同 CSR 消费者便提前外提；Pass B 在 `cnt==0 / dyn_sreg_cnt` 可跳过循环出口未失效 `loop_kills` → 补齐 `_csr_may_be_read_by` 守卫与出口 shadow 失效 | `5f520b3` · `test_32c_codegen_gates_whitebox.py` |
| **`BUG-COMP-04`** | **P2** | `isa_spec.py` | Iter-1 v1.3 `3.2` 白盒单测 | `_FLAGS_LAYOUTS` 与 `_STATIC_RSVD_MASKS` 仅录入了 Iter-1 19 条指令，缺 20 条 P2/P3 位域 → 按 `npu_isa_v1.md` 补齐全量 39 条定义 | `5f520b3` · `test_32c_codegen_gates_whitebox.py` (39/39 往返) |
| **`BUG-COMP-05`** (`RT-P0-01`) | **P0** | `pipe_scheduler.py` (`3.2c`) | Iter-1 v2.2 `4.3` 复杂拓扑盲测 + `5.1` 红队反例 1 | `BiasAdd(M>1)` 微核用 `LOOP_BEGIN..LOOP_END` 包裹 `VEC_ADD`，`pipe_scheduler.py` 插入跨层 L1 级联 `SET_EVENT/WAIT_EVENT` 未感知硬件循环边界而落入循环体内，破坏 `end_pc_off` 并致第 1 轮迭代误放行 `TMA_LOAD_2D` 覆写 `bias`（`E_CG_LOOP_ERR` / `E_CG_DATA_RACE`）→ 新增 `_compute_outermost_loops()`，将循环内插入点统一向外对齐至最外层 `LOOP_BEGIN` 前 / `LOOP_END` 后 | `3891b5b` / `d5fedeb` · `test_32c_codegen_gates_whitebox.py` + `test_arch_rectifications.py` (`BiasAdd(16,64/512)→Relu→ResidualAdd`) |

**表 5-7d：团队分工、流程节奏与项目管理问题台账（`MGT-*`）**

| 编号 | 发现阶段 | 管理问题现象与根因 | 整改措施与计划调整 | 状态 |
| :---: | :---: | :--- | :--- | :---: |
| **`MGT-01`** | Iter-1 Stage 2 | **`2.1` 名义 7 席实为单 Agent 串行包办**：Wave 2A 芯片线耗时最长且详设合班成大杂烩 | 物理拆分为 **`2.1a / 2.1b / 2.1c`** 三并行 Worktree + 独立分册详设，消除长尾瓶颈 | **已闭环** |
| **`MGT-02`** | Iter-1 v1.3 | **“测试全绿即验证充分”幻觉**：首轮回归 100% PASS 却漏了 RTL 覆盖率、多管道并发与实打 RTL 异常，隐藏 2 个 P0 死锁 | 写入 `AGENTS.md` 铁律 5（四维验证充分度计分卡强制校验），补测当场挖出并闭环 7 个真实缺陷 | **已闭环** |
| **`MGT-03`** | Iter-1 v1.3 | **硬件单板采购与仿真主线强耦合**：未购 KV260 导致 `G2` 闸门定义不清 | 拆分为 **`G2-Sim`**（本地仿真/覆盖率/Yosys 闭环）与 **`G2-Board`**（实板异步核销）双门禁 | **已闭环** |
| **`MGT-04`** | Iter-1 v1.5 | **底层有实测数、顶层总设看板留白**：`1.4` / `2.2` 已出实测 PPA，但顶层 `architecture_rationale` 表 4-3 与 `chip_design_master` 表 2-1 仍残留 `待填充` | 已全量回填顶层 PPA 看板，并将“顶层看板同步回填 + 活文档四台账维护”写入 `0.1_project_manager.md` 第 5 节 | **已闭环** |
| **`MGT-05`** | Iter-1 v1.5 | **PPA 协同偏“事后开票”而非 Stage 1 前置对拍**：RTL 先写串行功能版，末尾才发现 `3.84×` 缺口导致下轮返工 | 正式调整 `Iter-2A` 计划为 **`Phase 2A-1 底座全流水化 → Phase 2A-2 视觉叠加`**，并强制 `1.4` 在 Stage 1 对着白盒 Pipeline 图前置签核拍数 | **已写入 Iter-2A 计划** |
| **`MGT-06`** | Iter-1 v1.6 | **“仿真绿 = 物理可综合”门禁盲区与 Skill 仅覆盖文档**：仓库仅有 1 份文档 Skill，缺覆盖全生命周期最终目标（KV260 + ASIC 流片 + Gen-2 20T + CNN/LLM）的领域工程 Skill 与 Worktree 自动越界校验 | 升级为 **5 大全生命周期领域 Skill（`.agents/skills/npu-*/SKILL.md`）**，组织 5 大团队代表围绕最终目标完成 Skill 自查补全，并在 `check_workflow.py` 落地 `--seat` 越界与冻结契约漂移门禁 | **已闭环（v1.6）** |
| **`MGT-07`** | Iter-1 v2.1 *(外部审计暴露 P0)* | **局部单测替代全仓回归导致“台账宣称 `182/182 PASS` 与实跑 `test_schedule_optimality.py` 2 FAIL”口径漂移**：v1.6 `arch14-ca-sync` (`fc5b5db`) 引入 3 级 `mac_pe (D_pipe=3)` 后仅跑了 `verif/ca_model` 局部单测、`3.2b` 仅跑 `sw/compiler/`、`4.1` 仅跑 `verif/ut+core_isg`，表 2-1 第 10 行漏列了消费 `CA` 精确周期的 `4.3 Compiler QA`，且 PM 与 `5.1 红队` 合入前均未实跑唯一全仓回归即沿用旧全绿台账；同时 `run_coverage.py` 未开 `--coverage-branch`（Branch 0.0%）、`npu_kv260_top.sv` 未入 L1 冒烟、`check_workflow.py` 漏查表编号与 `docs/*.md` | **5 项永久强制校验落地**：① 升级唯一一键全仓回归入口 **`scripts/run_all_tests.py`**（4 门禁 + Runtime C++ + Verilator L1/KV260 壳 + 全仓 `pytest sw/ verif/`，自动落盘 `build/regression_summary.txt` 签核证据，强制 `0 FAIL / 0 SKIP`）；② 写入 `AGENTS.md` / `0.1` / `5.1` / `npu-verif-redteam-qa`：**严禁未实跑 `run_all_tests.py` 即更新 `project_plan.md` 全绿台账，红队 `5.1` 必须亲跑验证 `rc=0`**；③ 表 2-1 第 10 行与 `1.4/4.3` 手册补齐 **`4.3 Compiler QA` 五方联动与改前 `git grep npu_ca_model` 反查**；④ `4.1` 开启 `--coverage-branch`（`91.19%`）、拉升 `core_frontend/tma_top` Line 至 `97.59%/90.14%` 并补齐 `npu_kv260_top` 顶层壳冒烟；⑤ `check_workflow.py` 补齐增量 `Table Caption Gate` 及 `docs/*.md` 图表扫描，`npu-design-doc` v2.1 写入 Byte 主标与板级图时钟/复位/供电轨规范 | **已闭环（v2.1）** |
| **`MGT-08`** | Iter-1 v2.2 | **设计文档迭代升级后 Iter-1 存量代码/测试与最新文档/规则存在落差**：`3.1/3.2` 仍停留在旧 `validate/emit` 耦合接口、123 个源码/测试文件缺头部 `Design-Doc/Sections` 溯源且缺面向解耦机制的复杂拓扑盲测 | 暂停 Iter-2，组织 14 个独立 Worktree 分 A/B/C 三阶段完成全仓 123/123 受管文件头部溯源、`3.1↔3.2` 5 项白盒契约 + `TensorBinding` 解耦、`3.3/1.4/RTL` 1:1 对齐、`4.2/4.3` 复杂拓扑盲测补强，并将 `--check-headers` 永久并入 `scripts/run_all_tests.py` Gate 3/4；经 `5.1` 独立红队两层对抗审查拦截并清零 `RT-P0-01` 后 `PASS` 收口 | **已闭环（v2.2）** |
| **`MGT-09`** | Iter-1 v2.3 *(人类工程协同追问暴露)* | **跨模块契约详设“只写概念、不冻精确原型”与红队“合法化已知局限”双盲区**：v2.2 虽落盘 5 项白盒契约，但文档未先冻结精确字段原型，导致源码临场将 `TacticEnv` 锁死在 2D `(M,K,N)`、`loop_agu_lower` 残留 `if uses_acc` 二分、`tiler` 仅做单块级联与贪心择优、缺反向预算下传与显式同步锚点；且因 `3.2b` 将局限写入 `Known Limitations`，旧红队仅查 `Doc↔Code` 一致而放行；同时 `3.2b/4.1/4.2/4.3` 缺统一 `TC-ID` 用例总表、PM 缺编程语言与软件覆盖率统计 | **先修流程与工具再改代码**：① 升级 `AGENTS.md` v2.4 + `npu-design-doc` v2.3 + `npu-verif-redteam-qa` v3.1 并新建 **`npu-pm-governance` v1.0**，固化 **阶段 0 架构师先冻精确契约原型 + 未来形态纸面走查 → `5.1` 前置契约审验（反“合法化已知局限”）→ 再编码**（前置审验当场在编码前拦住 `GEN2_20T l1_kb` P0 与 `pinned_inputs` 双重扣减 P1！）；② 归口冻结 `sw/compiler/ir/op_contract.py`（Contract v2），由 `3.1 / 3.2b / 3.2c` 全面落地泛化 N-D、图级联合 DP、Multi-Tile 条带级联、多消费者 L1 共享与显式 `SyncAnchor`；③ `4.3` 补齐 3 类复杂切片（含 0 改调度/链接底座的 4D Conv+Halo / 2-Pass Softmax / 微型 Attention 原型）；④ 落地 `check_workflow.py --check-tc-tables`（并入 `run_all_tests.py` Gate 3/4）与 `scripts/run_sw_coverage.py`（Python + C/C++ 覆盖率 + 编程语言 LOC 统计） | **已闭环（v2.4）** |

**表 5-7e：Iter-1 全部 23 项已归档问题（`DES` 4 + `UARCH` 5 + `BUG` 5 + `MGT` 9）五维根因归因统计与改进落盘总表（遵循 `npu-pm-governance` v1.0）**

| 五维根因分类 | 归属问题编号与数量（占比） | 核心诊断结论 | 已落地的具体改进动作（非口号） |
| :--- | :---: | :--- | :--- |
| **1. Skill / 规则缺口** | `DES-01/02/03`, `UARCH-01/05`, `MGT-02/05/06/09`<br>**9 项（39.1%）** | **最大根因（近四成）**：早期仅有文档规范，缺硬件物理可实现性、跨模块契约原型前置与红队“反合法化已知局限”规则，导致 Agent 按“局部最省事假设”推进 | 建齐 **全仓六大领域 Skill**（新增 `npu-hw-rtl-physical`、`npu-arch-ppa-model`、`npu-sw-stack`、`npu-verif-redteam-qa` v3.1、`npu-pm-governance` v1.0，升级 `npu-design-doc` v2.3） |
| **2. 自动化门禁缺失** | `MGT-04/07/08`, `BUG-COMP-01/02/04`<br>**6 项（26.1%）** | 仅靠文档口头要求防不住口径漂移（局部单测替代全仓回归、`TC` 表漏列、非对称边界漏测） | 固化唯一回归入口 **`scripts/run_all_tests.py`** + **`check_workflow.py`（`--seat / --check-headers / --check-tc-tables`）** + **`audit_rtl_depth.py`** + **`run_sw_coverage.py`** |
| **3. 团队分工与契约归属不当** | `DES-04`, `MGT-01/03`, `UARCH-04`<br>**4 项（17.4%）** | `2.1` 旧 7 模块单席包办致长尾过载；跨模块契约错放在 `3.1` 实现目录；硬件采购与仿真主线强耦合 | 物理拆分为 **`2.1a/2.1b/2.1c`**；将 5-API 契约归口 `1.3` 冻结目录 **`sw/compiler/ir/op_contract.py`**；拆分为 **`G2-Sim` / `G2-Board`** 双门禁 |
| **4. 派单粒度与上下文过载** | `UARCH-02/03`<br>**2 项（8.7%）** | Iter-1 首轮要求同时打通全栈功能，硬件模块选择串行功能版 FSM 未同步深挖流水；单轮混杂功能与深优易超上下文 | 动态调偏 Iter-2A 为 **窄聚焦两阶段**：`Phase 2A-1` 专攻硬件底座全流水化 → `Phase 2A-2` 再叠视觉算子；执行“阶段 0 → 1 → 2”分波派单 |
| **5. 真实模型推理上限（需工程绕过）** | `BUG-RTL-01/02`, `BUG-COMP-03/05`<br>**2+ 组复杂并发/循环边界（8.7%）** | 异步多管道竞态（`SOFT_RESET` 孤儿 AR、`SLVERR` 多拍丢弃、`LOOP` 内误插 `SET_EVENT`）纯靠模型脑算难以 100% 穷举不出错 | **工程绕过闭环**：不依赖模型单次心算零失误，改为 **窄任务细化 + 强确定性外部校验器**（5 管道向量时钟静态门禁 + Verilator 60-seed 随机复位 + `Axi4ProtocolChecker` + 显式 `SyncAnchor`），将问题在秒级暴露并自动锁死防回归 |

> **PM 复盘核心洞察**：实证数据表明，Iter-1 暴露的 **`91.3%`（21 / 23）** 问题与迭代漂移并非源于“模型能力无解”，而是 **Skill 规则缺口（39.1%）+ 自动化门禁缺失（26.1%）+ 分工/契约归属不当（17.4%）+ 派单粒度偏粗（8.7%）**；即便剩下 `8.7%` 接近模型并发推理极限的场景，也完全可以通过“拆细任务边界 + 挂接确定性外部验证工具”稳定绕过。因此，PM 的最高杠杆永远是**持续进化 Skill、优化团队分工边界与把口头纪律变成自动化门禁**。

### 5.4 全栈遗留问题、待拍板决策与优化项动态台账（Open Backlog & Optimization Tracker）

本表由 PM 持续动态维护，集中追踪全仓全部未闭环的**架构待决项（`DEC-*`）、性能/面积优化单（`OPT-*`）、工具链盲区（`GAP-*`）与异步硬件门禁（`G2-Board`）**：

**表 5-8：全栈遗留问题、架构决策与待优化项统一跟踪台账（动态滚动更新）**

| 编号 | 类别 / 优先级 | 归属席位 | 问题描述与量化影响 / 备选方案 | 目标闭环阶段 | 当前状态 |
| :---: | :---: | :---: | :--- | :---: | :---: |
| **`DEC-I2-KRN-SCHED-BOUNDARY`** | 架构决策 · **P0** | 用户 + `1.3 / 3.1 / 3.2b` | **Iter-1 4 算子已实装落地（v2.2）**：`3.2` 编译器（`tiler / cost_model / l1_allocator / weight_packer / loop_agu_lower`）已改为通过 `3.1` 的 **5 项白盒契约 `OpFamily` + 两档策略池 `TacticPool` + `TensorBinding` + `hw_cost_primitives.py` + `TacticCostCache`** 协同工作；同步遵循 **HW→SW 影响范围矩阵（表 2-2）** | **Iter-1 v2.2 落地 · Iter-2A 扩新算子** | **Iter-1 已落地（v2.2）** |
| **`OPT-I2-01`** | 硬件性能+时序 · **P0** | `2.1b TMA` + `1.4` | `TMA_LD` 单在途串行（`2.13 cyc/beat`）且 Yosys 实测 `tma_top ltp=248` / `l1_xbar ltp=128` → 16-deep `AXI Outstanding` + 写缓冲重叠与关键路径拆拍（目标 `1.05 cyc/beat`、`ltp≤120`，整网提速 **`1.8×–2.1×`**） | **Iter-2A `Phase 2A-1`** | **待执行** |
| **`OPT-I2-02`** | 硬件性能 · **P0** | `2.1c PPU` + `1.4` | `PPU_STORE` 逐行串行（`4–6 cyc/row`）→ 3 级真流水 **`1 cyc/row`**（PPU 耗时直降 **`4×–6×`**） | **Iter-2A `Phase 2A-1`** | **待执行** |
| **`OPT-I2-04`** | 硬件性能+面积 · **P0** | `2.1c MXU` + `2.2` | `IBUF_A (2 KB)` 用 `16,384` FF 且 `K_t>128` 掉入慢模式性能下降 `5.5×` → 改造为 2×1KB 双缓冲同步 SRAM 宏（消 `5.5×` 悬崖 + **省 `~90 kGE`** 逻辑面积） | **Iter-2A `Phase 2A-1`** | **待执行** |
| **`OPT-I2-03`** | 硬件性能 · **P1** | `2.1b TMA` + `1.4` | `TMA_ST` 逐行串行（`5 cyc/32B`，16 KB 需 `2,564` 拍）→ 16-beat 长突发流式写出 + 多在途 `BRESP`（耗时降 **`4×–5×`**） | **Iter-2A `Phase 2A-1`** | **待执行** |
| **`OPT-I2-05`** | 硬件性能 · **P1** | `2.1c VEC` + `1.4` | `Vector ALU` 逐块 6 拍串行 → 2 级流水 `16 elems/cyc`（降 **`~5×`**，为 DWConv/Softmax 铺路） | **Iter-2A `Phase 2A-1`** | **待执行** |
| **`OPT-I2-06` + `OPT-I2-L1-XBG`** | 编译器调度 · **P1** | `3.2b` + `4.3` | 配合 `OPT-I2-04` 消除 `K_t>128` 慢模式并探索 32B 对齐 `N_t`；在 `Aux` 轻量层将 `B_slot1` 映射至空闲 `BG3` 消除全流水态 `BG1` `8.32%` 同 BG 乒乓争用 | **Iter-2A `Phase 2A-2`** | **待执行** |
| **`OPT-EVAL-AI-LOOP`** | 自动寻优闭环 · **P1** | `4.2` + `1.4` + `3.1` | 升级 `scripts/eval_kernel.py` 为通用 AI 迭代寻优底座：支持任意 `--tactic-module` 候选微核与 `.onnx` 子图切片、通过时 `--write-cache` 自动写回 `TacticCostCache`、失败吐出最小复现包 + 细粒度瓶颈信号 JSON（管道忙碌/L1 BG 冲突/DDR 读倍比），并挂接 Top-1 Verilator RTL 准入闸门，支撑类 OpenAI/AlphaEvolve 迭代逼近 Roofline 理论极限 | **Iter-2A `Phase 2A-2`** | **已立项** |
| **`GAP-PPA-STA-PWR`** | 工具链盲区 · **P1** | `2.2` + `2.3` + `1.4` | 本地 Yosys 无标准单元库，当前缺真实主频 STA 与动态/静态功耗实测；拟在 `2.2` 评估引入开源 `OpenSTA` + 随 `G2-Board` 采集 Vivado 实测 STA/功耗 | **Iter-2A / 2B** | **跟踪中** |
| **`G2-Board (WP-17b)`** | 实板门禁 · **异步** | `2.3` + `3.3` + `4.4` | 购入 **Kria KV260** 后在 x86 Vivado 出流（`PHYS_K0=2 @ 100 MHz`）并实板跑通 `run_kv260_smoke.sh` 与 `LinuxUioBackend == PVBackend` | **KV260 到货后并行核销** | **待硬件采购** |
| **`P2-DOC-MINOR`** | 文档/Lint 微调 · **P2** | `1.2 / 4.2 / 2.1c` | ① `RT-P2-01`：`docs/chip_parameterized_spec.md:96` KV260 列补充 `KV260_ITER3A_K4 = 16`；② `verif/docs/4.2_kernel_qa_lld.md:293` 旁系 CA 均值引用与 `rtl/mxu/mxu_top.sv:202-203` 2 条 Verilator `-Wall UNUSEDSIGNAL`（`RT-P2-02` 已在 v2.3 彻底清零） | **Iter-2A 常规同步** | **非阻塞留痕（5.1 红队确认）** |

---

## 六、 架构持续演进机制与未来扩展路线（双轨并行，不阻塞 Gen-1 主线）

**架构师绝不能停留在当前已冻结的方案上原地踏步**，但也不能在开发途中随意推翻已冻结契约导致全线返工。本项目采用 **“双轨并行 + 迭代边界统一评审”** 机制：
- **主线轨道（稳态交付）**：严格执行 `Iter-0` 冻结的 `Gen-1` 契约，保障芯片/软件/测试四团队高速并行落地；
- **架构雷达轨道（持续演进）**：`1.1 AI 算法分析师`（行业主流/前沿算法 PPA 预分析与客户视角短板挖掘）、`1.2 芯片微架构 & ISA 架构师`（持续友商芯片竞分并与算法联动研判优劣势）、`1.3 软件与编译器架构师`（持续编译器/运行时/推理框架与驱动生态竞分）持续维护各自竞分与提案台账（见[架构设计第一~四章](architecture_rationale_4t_20t.md)）。
- **触发节奏与复盘门禁**：
  - **刷新与评审节奏**：每轮迭代末尾复盘会（Iter Gate）前刷新各自台账；行业突发重大模型或友商动向可随时异步入池，但**一律在 Iter Gate 统一评审，严禁迭代中途插队或越级向执行团队派活**；
  - **准入红线与裁决**：评审由 **PM** 主持、**`1.4 PPA 量化守护者`** 执掌面积/时序/带宽/MFU 量化门禁、芯片/软件/测试执行侧评估返工成本。仅同时满足“向后兼容已冻结契约 + 不超 PPA 预算余量 + 不延期当前里程碑 + 未过 RTL Freeze”的提案方可走 **`G1.5 ECO`** 并于下一迭代边界合入；其余架构级特性统一沉淀至 **`Gen-2 / Gen-3` 路线图**或归档关闭。
- **输出物消费矩阵与台账最小字段**：
  - `1.1` 台账 → 供 `1.2`（硬件特性预研）、`1.3`（软件栈短板补齐）、`1.4`（`CA Model` 基准负载校准）消费；
  - `1.2` 台账 → 供 PM（代际路线决策）、`1.1`（联合研判优劣势）、`1.3`（软硬件适配评估）、`1.4`（竞品 PPA 标尺校准）消费；
  - `1.3` 台账 → 供软件团队 3 大块（仅在 Iter 规划会作为下轮特性/重构输入）与 `1.2`（软硬件协同反哺）消费；
  - **台账最小必填字段**：`[编号 | 外部对象/客户痛点 | 理论PPA/生态影响 | 结论(采纳/舍弃/观察) | 归属(G1.5 ECO / Gen-2 / Gen-3) | 责任人与消费者]`。

以下明确预留的扩展方向不在 `Iter-0`~`Iter-2B` 抢占主线编码资源，但接口槽位提前锁定、归属清晰：

1. **前沿算法瓶颈与新数据类型（MXFP8 / Q19 等）**：由架构团队协同评估——**AI 算法分析师**持续追踪主流/新兴模型并从客户视角暴露软硬件短板、验证新格式精度与带宽收益，**芯片微架构 & ISA 架构师**核算硬件面积/时序代价并对标友商取舍，**软件与编译器架构师**评估量化与编译打包成本。`ISA v1.0` 已预留 `dtype[3:0]`（`0x7`、`0xD–0xF`）与 `CSU_CAP_MASK` 能力位。
2. **开源推理框架（归属 `3.3 Host CPU 侧软件`）**：
   - **Gen-1（4T 端侧单并发，内存敏感）**：优先对接 **`llama.cpp`（GGML Backend）** 与 **ONNX Runtime EP**；
   - **Gen-2（20T 边缘盒 / 多路并发）**：对接 **vLLM Out-of-Tree Hardware Plugin**；
   - Runtime C API 自 `Iter-0` 起按“Paged KV Block Table + 异步流 + DLPack / DMA-BUF 零拷贝”抽象，未来只需薄适配层。
3. **Linux 内核驱动演进（原型 UIO → 量产 DRM/Accel）**：KV260 原型期用用户态 **UIO + CMA** 降低系统复杂度；量产 ASIC 阶段平滑演进为标准 Linux **`drivers/accel/` DRM + IOMMU + `ioctl`** 框架（支持多进程隔离与动态页表）。
