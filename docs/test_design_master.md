# 4. 全栈测试与验证总设计：第一性原理防错体系、双轨参考模型与全仓导航

[TOC]

Status: **L1 Verification Master（`Phase 2A-2` Wave 2 验证维度冻结基线 · `Phase 2A-1` 实测已闭环） / 芯片验证架构师 `4.1` 唯一主笔，`4.2–4.4` 与跨栈架构师 `1.2 / 1.3 / 1.4 / 2.2` 会签**

Scope: 全仓独立盲测体系统一基于 **纯 C++17 Verilator Harness（`npu_sim_bridge.cpp`）+ 内联 8 规则 `Axi4ProtocolChecker` + Python 3 标准库 `unittest`**（零商业 EDA License、零外部 VPI 协程性能税），覆盖单模块 RTL、核级随机压力、算子/编译器盲测至真实磁盘 `.onnx → npuc → .npub → libnpu_runtime(C) → PV == RTL(K0=8/4/2) [== KV260]` 全栈闭环。

上游冻结契约：[1. 架构总览](architecture_rationale_4t_20t.md) · [1.1 算法与架构优化](algo_to_arch_optimization.md) · [核心微架构详设](microarchitecture_core_detail.md) · [ISA v1.0 规范](../arch/specs/npu_isa_v1.md) · [2. 芯片总设计](chip_design_master.md) · [P1 MAS Pinlist](../rtl/docs/p1_mas_pinlist.md) · [3. 软件总设计](software_design_master.md) · [机器配置 SSOT (`npu_isa_v1.jsonc`)](../arch/configs/npu_isa_v1.jsonc) · [`npu_sku_params.jsonc`](../arch/configs/npu_sku_params.jsonc)

Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [ISA v1.0 规范](../arch/specs/npu_isa_v1.md) · [2. 芯片设计](chip_design_master.md) · [3. 软件设计](software_design_master.md) · **4. 测试设计（本页）** · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

---

## 1. 问题定义、端侧 NPU 验证硬约束与验证平台路线权衡

### 1.1 核心验证问题、输入输出边界与四大硅片级硬约束

端侧 Edge-AI NPU 为了在 `≤ 2,535 kGE` 逻辑预算与 `303 KB` 片上 SRAM（含 `4 KB IBUF_A` 与 `4 KB LUT_SRAM`）内同时覆盖 `GEN1_4T` 单核 ASIC、`GEN2_20T` 四核集群以及 `KV260` FPGA 折叠原型，刻意移除了核内通用标量处理器（No-SU）、硬件自动 Cache、动态乱序互锁记分牌以及片上 SMMU 长度保护。这一架构减法把大量传统由硬件兜底的正确性责任前移给了离线编译器、板端 C Runtime 与片上显式状态机，同时也使全栈验证面临远比传统 CPU 或单一黑盒加速器更严苛的失效模式。

在展开具体验证架构前，先明确本测试域的**输入、输出、Non-Goals（非目标边界）**与**最小公共词汇**：

- **输入**：冻结的机器配置单源（`arch/configs/npu_isa_v1.jsonc`、`npu_sku_params.jsonc`）、上下游设计规范（ISA / MAS Pinlist / `.npub` ABI / HAL 契约）、待测 RTL 参数矩阵网表（`PHYS_K0 ∈ {8, 4, 2}`、`ASYNC_AXI_CDC ∈ {0, 1}`、`npu_kv260_top`）、待测软件栈（`3.1` 算子库、`3.2` 编译器、`3.3` C Runtime）以及真实磁盘 `.onnx` 模型与校准样本。
- **输出**：逐字节 `0-ULP` 与高精度浮点/业务指标验收报告、RTL 四维覆盖率（Line / Branch / Toggle / FSM）与 `Axi4ProtocolChecker` 零违例报告、`CA vs. RTL` 硬件 PMU 周期校准报告、可 100% 复现的失败 Seed / FST 波形、跨栈契约修订提案（`[CONTRACT-ECO]`）以及全周期 `G1..G4` 门禁签核结论。
- **明确 Non-Goals**：
  1. **严禁同源复用被测实现代码**：独立验证套件（`verif/`）绝不复用 RTL 内部逻辑、编译器调度/打包函数或 Runtime 内部解析器作为真值参考；
  2. **严禁以“单条冒烟绿灯”或“仅跑软件模拟器”替代硬件签核**：所有 6 类硬件异常与运行中途软复位排空恢复必须在 `PV Model` 与真实 Verilator RTL 上双端实测闭环；
  3. **严禁在未接入代工厂 PDK 前虚报流片级后端签核**：开源仿真与 FPGA 闭环仅签核 `G3-RTL`，商业门级后仿（SDF GLS）、MMMC STA 与 DFT/LEC 明确划归 `G3-Tapeout`。
- **最小公共术语约定**：
  - **`0-ULP`（Zero Unit in the Last Place）**：定点整数或逐比特确定性运算中，待测输出与黄金参考在每一个元素、每一个比特位上完全相等（误差严格为 `0`），用于锁定整数算术、分形排布与跨 SKU 折叠一致性；
  - **同源共错（Common-Mode Failure）**：被测实现（如 RTL 或编译器）与测试参考模型共用同一份错误规范理解或辅助代码，导致两者在错误结果上“互相吻合却双双算错”；
  - **`PV / CA` 双轨参考模型**：`PV Model`（Programmer's View，功能黄金模型）仅按 ISA 逐比特模拟数值与异常而不计周期；`CA Model`（Cycle-Accurate，周期精确模型）仅按微架构管道、L1 Bank 与 AXI 建模拍数而不算张量数值，二者正交解耦避免单模型既慢又难维护；
  - **四态 `X-Prop`（Unknown-State Propagation）**：在硬件未复位触发器或未初始化 SRAM 赋以随机非零初值（模拟硅片上电未知态 `X`）下运行仿真，专门揪出数据通路 `X` 态穿透至 `valid / wstrb / irq_out` 控制面的隐蔽缺陷。

决定本测试体系形态的**四大底层物理与架构硬约束**如下：

1. **No-SU 无动态互锁下的静态并发死锁与越界踩踏约束**：核内 5 条异步管道（`TMA_LD / TMA_ST / MXU / PPU / VEC`）仅靠 16 个对称 `4-bit` 计数事件槽（`EVT[0..15]`，单槽上限 `15`）显式同步，且片上无 SMMU 长度寄存器。一旦编译器在异构算子并发交叠时复用同一物理事件槽（引发跨管道误唤醒，`SW-ECO-01` 根治目标）、`@AGU` 乒乓掩码违背无混叠充要式 `(a ^ b) < (pp_xor & -pp_xor)` 引发片上地址翻转踩踏（`SW-ECO-02`），或 Runtime 未拦住越界外部缓冲（`SW-ECO-03`），芯片在硅片上不会优雅抛错，而是直接永久挂死或踩脏宿主机物理内存。
2. **量化定点微语义与混合精度累积误差约束**：`PPU` 融合流水在单遍内完成 `INT64` 偏置乘加、右移 `shift[0..47]`、`RNE/RTZ` 舍入、激活、残差加与饱和截断；同时非对齐尾块要求 `TMA_LOAD_2D` 将输入激活真实零点 `act_zp` 写入 `CSR_TMA_LD_SHAPE.pad_val[7:0]`（与输出 `relu_zp` 解耦）。任何 `32-bit` 中间乘法截断、半值舍入偏差或尾块补 `0` 失误，都会在大张量或深层网络中表现为静默精度崩塌；进入 `Iter-2A/2B` 后还需兼顾 `W4A8 / FP16 / BF16 / SFU` 混合精度误差上界。
3. **跨 `PHYS_K0 ∈ {8, 4, 2}` 折叠零重编等价与防同源共错约束**：同一份 `.npub` 二进制必须在 `GEN1_4T (K0=8)`、`KV260_ITER3A_K4 (K0=4)`、`KV260_ITER1_K2 (K0=2)` 硬件网表上跑出逐字节 `0-ULP` 一致结果；更关键的是，验证平台必须在 `PV Model` 之上引入完全不碰 ISA 与 RTL 的第三方数学真值（`FP64` 与 Python 精确有理数 `Fraction`），打破“RTL 与 `PV Model` 共用同一误解”的盲区。
4. **“仿真过、上板/流片爆”的物理鸿沟约束**：为压降面积与时序，`mac_pe` 数据通路不接异步复位、`301 KB` 片上 SRAM 无全清复位（两态仿真默认初值 `0` 会彻底掩盖上电 `X` 态泄露）；核内 `clk_core` 与总线 `clk_axi` 之间经 10 通道格雷码异步 FIFO 隔离（同频仿真会彻底掩盖互质频比下的亚稳态）；真实 SoC 总线存在随机反压与多拍 `SLVERR`（理想 `ready=1` 仿真会掩盖跨 `4 KB` 页界挂死、两阶段排空软复位期间提前释放 CMA 页引发 UAF，以及 ARM64 非一致性 D-Cache 脏行回读）。

### 1.2 业界验证平台路线对比与可量化反转条件

在选定全仓验证技术栈前，验证架构团队围绕端侧 NPU 长周期矩阵仿真吞吐、跨软硬件全栈联动成本、协议断言零漏检以及零商业 License 约束，横向对比了业界 4 类主流硬件与系统验证路线。

**表 1-1：主流 NPU / 芯片验证平台技术路线对比与可量化反转条件**

| 验证平台路线 | 业界典型组合 | 仿真吞吐与协议检查能力 | 与软件栈/AI 模型的协同代价 | 路线局限与瓶颈 | 可量化反转条件（何时切换至该路线） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 商业 SV UVM + 闭源仿真器** | VCS / Xcelium / Questa + 商业 AMBA VIP | 工业级约束随机、原生四态/SDF 门级后仿与商业 VIP 协议合规覆盖 | 强隔离于 SystemVerilog 生态，对接 Python 编译器 / ONNX / PyTorch 需维护重型 DPI 胶水层 | 单席商业 License 年费常达 \$100k+，CI 并发受 License 池硬卡死 | 当项目进入 **`G3-Tapeout` 商业流片后端**（需 SDF Min/Max 真四态 GLS）或升级为 **ACE/CHI 多核一致性协议** 且具备商业 EDA 预算时，保留我方 `PV/CA` 资产并切入商业仿真器与 VIP |
| **2. Verilator + `cocotb` / `PyVSC`（Python VPI 协程栈）** | Verilator + `cocotb` + `cocotbext-axi` + `faxi` | 纯开源、Python 编写激励便捷，但**每时钟拍跨越 C++↔Python VPI 边界并触发协程调度** | 与 Python 生态同语，但引入多层第三方依赖与版本漂移 | 实测逐拍 VPI 协程税高达 **`10×–50×`**；跑 `20,000+` 拍 MLP 或百万拍回归耗时从秒级暴涨至数十分钟，瘫痪 PR 回归与万级 Seed 压力 | 仅当单次验证总拍数 **`< 500` 拍**、属于低频外设寄存器交互且完全无需运行长矩阵流或整网回归时，VPI 协程税才可忽略 |
| **3. 纯 FPGA 原型 / 事务级模拟器主导** | 直接上板调试或仅测 C++/Python TLM | 运行速度接近实时（MHz 级），适合长稳跑图 | 易直接接入板端 Linux 驱动与整网模型 | 片内信号不可见、无法精准注入拍级 `SLVERR`/随机反压/互质 CDC/四态 `X-Prop`，也无法闭合 RTL 行/分支/翻转/FSM 覆盖率 | 仅作为硅前 RTL 验证闭合后的**板级系统与长稳补充靶机（`G2-Board / G4`）**，不可替代硅前 RTL 周期级仿真 |
| **4. 纯 C++17 Verilator Harness + 内联断言 + Python `unittest`** | **本设计**：`npu_sim_bridge.cpp` + 内联 8 规则 `Axi4ProtocolChecker` + Python 3 标准库 `unittest` | **C++17 原生热循环直驱 `eval()`，整笔任务仅跨 1 次 ABI/帧边界**（零逐拍 VPI 税）；内联 8 规则 AXI4 断言每拍零开销硬拦截 | 零第三方依赖；Python `unittest` 无缝编排 `ONNX / Fraction / PV / CA / npuc`，同一份 C++ 桥接库直接供 `3.3 SimBackend` 调用 | Verilator 默认二态仿真需主动叠配 `--x-initial unique` 多 Seed 与 Vivado `xsim` 四态抽查，且不直接执行带 SDF 的门级后仿 | 当单次回归累计仿真拍数突破 **`10^6` 拍量级**（端侧 NPU 常规矩阵、80 种子 ISG 与多图全栈回归）且要求分钟级 PR 闭环时，本路线具备决定性工程性价比优势 |

上述路线权衡的核心分水岭在于**长矩阵仿真拍数与跨语言边界切换频次的乘积**。在 `cocotb` 等 VPI 协程栈中，RTL 每推进 1 个时钟拍都需要穿越 C++ 与 Python 解释器边界并调度协程；以本仓单条中型残差算例 `mlp_64x192x192`（`21,056` 拍）叠加 80 种子核级随机指令流与全仓 232 项回归为例，累计仿真规模达到数百万至千万拍量级，若背负 `10×–50×` VPI 性能税，单次 PR 回归将从分钟级恶化为小时级，直接迫使研发减少随机覆盖。本方案将总线驱动、虚拟 DDR 反压模型与 8 规则 `Axi4ProtocolChecker` 全部下沉为纯 C++17 原生热循环（`npu_sim_bridge.cpp`），Python 仅在作业级边界发送配置并回收结果与 PMU 计数器，既保住零商业 EDA License 门槛，又让同一份桥接库直接服务 `3.3 SimBackend` 消除工具链分叉；唯有在未来接入代工厂 PDK 执行 `G3-Tapeout` 门级后仿（SDF GLS）或演进多核 ACE/CHI 一致性验证时，才触发向商业 UVM + VCS/Xcelium 切换的量化反转条件。

---

## 2. MECE 四大验证板块与三层分层验证平台

### 2.1 为什么必须 MECE 划分为四大正交板块

端侧 NPU 的全栈验证如果只按“给芯片、算子、编译器、驱动各写一包测试”平铺展开，很快会出现三类结构性失控：一是各团队重复实现互不兼容的简化版参考模型与总线激励，真值标准四分五裂；二是研发写模块自测时顺手替代了独立验收，同源共错直通流片；三是所有测试只盯功能正确性，漏掉无复位 X 态、互质 CDC、AXI 极端反压与 MFU 退化。

从第一性原理出发，全仓测试体系按“**统一裁判标尺、物理隔离盲测、敏捷白盒反馈、非功能物理闭环**”四个正交职责，MECE 划分为**四大核心板块**（与左侧文档树 1-to-1 对应）：

1. **板块一 · 核心参考模型与共享验证底座（全仓唯一裁判与共用标尺）**：
   - **功能黄金模型（`PV Model`）**：由 `4.1` 仅凭冻结 `ISA v1.0` 与 `MAS Pinlist` 独立构建，裁决“电路与指令流算得对不对”（独立详设见 [p1_pv_model_lld.md](../verif/pv_model/p1_pv_model_lld.md)）；
   - **周期精确性能模型（`CA Model` + `Roofline`）**：由架构席位 `1.4` 独立建模 5 管道并发、16-Bank L1 仲裁、AXI4 4KB 拆包与 3 级 `mac_pe (D_pipe=3)` 拍数并与 Verilator 硬件 PMU 校准，裁决“跑得快不快、距物理极限差多远”（独立详设见 [p1_ca_model_lld.md](../verif/ca_model/p1_ca_model_lld.md) · [Iter-1 校准报告](../verif/ca_model/iter1_ca_calibration_report.md)）；
   - **共享验证底座**：C++17 `npu_sim_bridge`（同时充当 `4.1` DV 驱动与 `3.3 SimBackend` 仿真后端，彻底避免两套仿真外壳漂移）、内联 8 规则 `Axi4ProtocolChecker`、独立 `FP64 / Fraction` 数学真值引擎、单命令算子评测 Harness（`scripts/eval_kernel.py`）、全仓唯一一键回归入口（`scripts/run_all_tests.py`）以及 Verilator 覆盖率采集器。
2. **板块二 · 分层独立盲测 QA（`4.1 ~ 4.4`，物理隔离、逐层夹击）**：
   - `4.1` 芯片硬件验证（L1 7 大核心模块 + `npu_kv260_top` 顶层 UT + L2 四模板随机 ISG/SCB + 覆盖率闭环）；
   - `4.2` 算子独立测试（非对齐奇偶尾块 + `64 B 0xDE` 哨兵 + `FP64/Fraction` vs. `PV` vs. `RTL(K0=8/2)` 交叉比对 + Contract v2 盲测 + `OPT-EVAL-AI-LOOP` 自动寻优裁判机）；
   - `4.3` 编译器独立测试（零共享 `GraphIR` 解释器 + PTQ/QAT 精度红线 + `23/23` 负面注入 + 6 类调度最优性 + 3 类复杂拓扑切片）；
   - `4.4` 驱动与全栈系统 E2E（磁盘 `.onnx → npuc → .npub → libnpu_runtime(C) → PV == Sim(K0=8/2/4) [== KV260]` + 全 8 槽 48-bit DMA 围栏 + ARM64 双向脏 Cache 毒化）。
3. **板块三 · 研发模块白盒自测（`1.3 / 2.1a-c / 2.2 / 2.3 / 3.1 / 3.2a-c / 3.3`）**：紧贴内部状态机与算法分支，负责 RTL 内嵌 SVA 断言、编译 IR 契约检查与 Runtime ASan/UBSan 回归，提供毫秒至秒级研发自检（绝不替代独立盲测签核），并在本页第 4 章集中索引防遗漏。
4. **板块四 · 非功能专项与全周期双阶门禁（闭合硅片物理鸿沟）**：独立攻坚多 Seed 四态 `X-Prop`、互质双时钟 `ASYNC_AXI_CDC=1`、AXI 极端随机反压、主机内存与 Cache 安全毒化、Yosys 存储宏/逻辑深度防退化，以及实事求是区分开源闭环与商业流片后端的 `G1 / G2-Sim / G2-Board / G3-RTL / G3-Tapeout / G4` 门禁体系。

**为什么四大板块既不能完全黑盒隔离，也不能混编共享实现源码？**
如果测试与研发完全黑盒隔离、连微架构契约与成本原语都不互通，验证团队既无法精准构造触发 `pp_xor` 内部翻转混叠、4-BG 组读争抢、`aux_reg` 16 拍刷写窗口或两阶段排空竞态的高价值激励，也无法把 `CA Model` 周期标定反哺回编译器寻优；反之，如果测试代码直接引用研发内部业务函数或照抄 RTL 逻辑，就会立刻退化为“用自己的尺子量自己”的同源共错。因此，四板块之间**仅通过冻结的公开契约单源耦合**——`npu_isa_v1.jsonc`、`npu_sku_params.jsonc`、`p1_mas_pinlist.md`、`.npub` 二进制格式、`npu_hal.h` C ABI 与只读 `TacticCostCache`——在实现代码层面保持 100% 物理隔离。

### 2.2 三层分层验证平台全景解读（对照图 2-1）

在具体落地执行上，上述板块一与板块二围绕待测芯片自顶向下组织为 **L3 全栈端到端 → L2 核级/集群级自动化闭环 → L1 内部模块级隔离 UT** 三层立体夹击平台（图 2-1）：

![Edge-AI NPU 三层分层验证架构与 C++17 Verilator + Python 闭环平台](assets/npu_verification_arch.svg)

**图 2-1：Edge-AI NPU 三层分层验证架构与纯 C++17 Verilator Harness + Python `unittest` 闭环平台**

逐层、逐框对应解读图 2-1 中每个功能实体及其跨层联动职责：

- **顶层 · `L3 全栈端到端`（软硬协同真实链路，拦截跨层协议断层）**：
  1. **`NPU 离线编译器 & 量化（npuc）`**：接收磁盘 `.onnx` 模型与校准集，完成图融合、PTQ/W4A8/INT8 量化与静态门禁（L1/ACC 越界、`pp_xor` 充要无混叠、全 16 槽干涉着色与向量时钟零死锁检查），落盘唯一冻结二进制 `.npub`；
  2. **`Host C Runtime & 8 原语 HAL`**：通过真实 C 加载器（`libnpu_runtime` / `npub_loader.h`）执行零信任双 CRC32 验签、三轴能力协商、全 8 槽 48-bit DMA 物理围栏核验、EL0 Cache 刷洗（`DC CVAC / DC CIVAC`）与异常两阶段排空软复位；
  3. **`SimBackend / KV260 实板执行`**：经 `8` 原语 `npu_hal_ops_t` 无缝路由至纯 C++17 Verilator 仿真桥接库（`K0=8/4/2` 同包通跑）或 Kria KV260 实板 `LinuxUioBackend`；
  4. **`全栈精度、0-ULP 与性能验收`**：闭合 `PV == RTL(K0=8/2/4) == KV260` 逐字节比对、第三方 `FP64/Fraction` 数值核验及整网 MFU / mAP / PPL 门禁。
- **中层 · `L2 核级 / 集群级`（核心随机压力与自动化仿真校验闭环，专攻并发交织与异常注入）**：
  1. **`单一真相源（SSOT）`**：读取 `npu_isa_v1.jsonc` 与 `npu_sku_params.jsonc`，保证出题器、参考模型与 RTL 编码枚举 100% 零手写漂移；
  2. **`Python 四模板 ISG（出题器）`**：维护轻量虚拟状态账本（L1 活跃区、16 槽事件水位、Shadow CSR 镜像），基于纯 Python 标准库 `unittest` 与固定 Seed 确定性生成 4 类随机并发指令流模板（多管道交织、4 级循环与 `@AGU` 乒乓边界、极值饱和张量、6 类硬件异常故障注入），零外部库依赖且零 VPI 协程税；
  3. **`待测硬件仿真路径：纯 C++17 Verilator Harness（npu_sim_bridge）`**：直接驱动 `Global CSU + NPU Core` 参数矩阵网表（`K0=8/4/2`、`CDC=0/1`、`X-Prop`），并在 C++ 总线侧紧耦合**虚拟 DDR + 随机反压延迟模型**与**内联 8 规则 `Axi4ProtocolChecker`**，每拍零开销拦截任意 AMBA AXI4 协议违例；
  4. **`标准答案路径：独立 PV Model（Bit-Exact 黄金模型）`**：仅依据冻结 ISA 与 Pinlist 独立实现，逐比特预演同一指令流的内存写回、Shadow CSR 快照、RNE/RTZ 算术与预期 `fault_pc / IRQ`；
  5. **`字节级记分板 SCB 与覆盖率复现闭环`**：比对 RTL 实测与 PV 真值的 DDR / L1 / IRQ / PC 逐字节结果、检查 64B `0xDE` 哨兵字节零越界污染、确认排空期 `STATE=RUN` 及二次复跑恢复正常，并聚合 Verilator `Line ≥ 95% / Branch ≥ 90% / Toggle ≥ 90% / FSM 100%` 四维结构覆盖率与 `19→35/39` 分阶段 ISA 覆盖率，任一失败即自动落盘 Seed 与 FST 波形。
- **底层 · `L1 内部模块级 UT`（精准隔离定位，把子模块边角彻底打透）**：
  对核内 **7 大可综合硬件子模块**（`1. Global CSU`、`2. Frontend`、`3. TMA_LD/ST`、`4. MXU & ACC`、`5. PPU 流水`、`6. Vector/SFU`、`7. L1 Crossbar`）及 **`8. SoC/KV260` 顶层壳层（10 通道格雷码 CDC + `npu_kv260_top`）** 实施完全隔离的定向 + 约束随机单测，在 5 套编译网表矩阵下系统覆盖 `valid/ready` 极端反压、非对齐尾块、极值饱和、四态 `X-Prop` 与互质双时钟 CDC。

### 2.3 核心参考模型与分层盲测 1-to-1 路由总表

下表将板块一（核心参考模型）与板块二（`4.1–4.4` 分层盲测）与全仓唯一权威详设文档建立 1-to-1 路由索引，与左侧文档目录树严格一致；每一份下游详设均先承接第 4 章确立的**全栈八大总体架构测试维度**，再向下落盘为具体的边界用例与故障注入矩阵。

**表 2-1：`4. 测试设计` 核心参考模型与分层盲测详设 1-to-1 路由总表**

| 所属分组 | 文档入口（唯一权威详设） | 责任席位 | 源码目录 | 核心承载内容 |
| :---: | :--- | :---: | :--- | :--- |
| **核心参考模型** | **[4.0a 功能黄金模型详设 (PV Model) ↗](../verif/pv_model/p1_pv_model_lld.md)** | `4.1` | `verif/pv_model/` | 独立 5 管道异步按值快照 ISA 位精确模拟器、`pv_worker.py` 零拷贝 IPC 帧协议与 `TC-PV-01..08` |
| **核心参考模型** | **[4.0b 周期精确性能模型详设 (CA Model) ↗](../verif/ca_model/p1_ca_model_lld.md)**<br>└ [Iter-1 RTL 校准实测报告 ↗](../verif/ca_model/iter1_ca_calibration_report.md) | `1.4` *(架构协同)* | `verif/ca_model/` | 独立 5 管道/16-Bank L1/AXI4 周期模型、4T/20T Roofline 标尺、`TC-CA-UT-01..17` 与 24 点 PMU 实测校准报告 |
| **分层独立盲测** | **[4.1 芯片硬件验证详设 (HW DV)](../verif/docs/4.1_hw_dv_lld.md)** | `4.1` | `verif/{ut,core_isg}/` | 7 模块 + `npu_kv260_top` L1 UT（5 网表 + X-Prop + 互质 CDC）、L2 四模板 ISG + 内联 8 规则 `Axi4ProtocolChecker` 与覆盖率计分卡 |
| **分层独立盲测** | **[4.2 算子独立测试详设 (Kernel QA)](../verif/docs/4.2_kernel_qa_lld.md)** | `4.2` | `verif/kernel_qa/` | 奇偶尾块 + `64 B 0xDE` 哨兵、`FP64/Fraction` vs. `PV` vs. `RTL(K0=8/2)` 56 次 `0-ULP` 交叉比对、Contract v2 盲测与 `eval_kernel.py` |
| **分层独立盲测** | **[4.3 编译器独立测试详设 (Compiler QA)](../verif/docs/4.3_compiler_qa_lld.md)** | `4.3` | `verif/compiler_qa/` | 零共享 `GraphIR` 解释器、PTQ/QAT 红线、`23/23` 负面注入、6 类调度最优性与 3 类复杂拓扑/零侵入原型切片 |
| **分层独立盲测** | **[4.4 驱动与全栈 E2E 详设 (Sys/E2E)](../verif/docs/4.4_sys_e2e_qa_lld.md)** | `4.4` | `verif/e2e/` | 磁盘 `.onnx → npuc → .npub → libnpu_runtime(C) → PV == Sim(K0=8/2) [== KV260]`、全 8 槽 48b DMA 围栏与双向脏 Cache 毒化 |

---

## 3. 防同源共错机制与 `PV / CA` 双轨参考模型闭环

### 3.1 原始痛点：为何“RTL 逐字节比对单参考模型全绿”仍会静默出错？

在图 2-1 建立宏观分层框架后，紧接着必须追问两个最容易在端侧 NPU 流片前栽跟头的底层机理问题：

1. **痛点 A · 同源共错盲区（假绿灯陷阱）**：假设 RTL 与 `PV Model` 的设计者在阅读量化规范时同时产生了一个隐蔽偏差——例如处理非对齐尾块时均默认补 `0` 而忘记填入输入零点 `act_zp`，或者把 `PPU` 的向最近偶数舍入（`RNE`）均错写成传统的四舍五入（`+half >> shift`）。此时拿指令流去跑 `PV Model` 和 `Verilator RTL`，双方输出会呈现完美的 **`0-ULP` 全绿**。然而一旦跑真实非对称量化视觉模型，边缘像素就会悄无声息地累积不可逆的偏置误差。
2. **痛点 B · 单轨功能盲区（性能悬崖漏检）**：即便功能结果 100% 正确，如果验证体系只建纯功能参考模型而不建独立的周期精确标尺，硬件外围引擎的串行状态机退化（如单在途 `TMA_LD` 实测仅 `2.13 cyc/beat`）、`IBUF_A` 在 `K_t > 128` 跌落慢路径、或编译器错配导致 `L1` 同 Bank 冲突带宽降至 `25%`，在功能回归中依然全部显示 `PASS`——直到芯片流片上板才发现有效算力比设计目标低了 `3×–4×`。

### 3.2 四方独立真值防线与 `PV / CA` 双轨闭环机理（对照图 3-1）

为了从根源上同时封死上述两类盲区，全仓围绕 Verilator 真实 RTL 电路建立 **“四方独立真值双向夹击（功能轨）+ `CA Model` 硬件 PMU 校准与寻优反哺（周期轨）”** 的正交双轨闭环（图 3-1）：

![防同源共错防线与 PV（功能）/ CA（周期）双轨正交闭环机理](assets/verif_dual_track_truth.svg)

**图 3-1：从“同源共错与单轨盲区（①）”到“四方独立真值功能轨（②）”与“`CA` 周期轨校准寻优反哺（③）”的完整闭环机理**

对照图 3-1，三区各组件与三道数值防线的协同逻辑如下：

- **① 原始痛点区（左栏）**：直观拆解两类硅片级高危盲区——同源共错导致 `RTL == 自研模型` 的假绿灯，以及纯功能仿真忽略拍数导致早期 `Iter-1` 串行性能缺口若无周期标尺便无法量化追责（该缺口现已在 `Phase 2A-1` 经周期标尺牵引清零）。
- **② 功能轨 · 四方独立真值双向夹击（中栏）**：从统一输入真源（`.onnx` 模型 / 算子规格 + 校准集）分出两条代码完全物理隔离的路线：
  - **第 1 方（独立数学真值，`4.2` 维护）**：完全不碰 `ISA v1.0` 编码、不碰 `6D` 分形打包、不碰片上地址映射，直接按未填充的逻辑张量维度，以 **`FP64` 高精度浮点**或 Python 标准库 **`fractions.Fraction` 精确无限精度有理数**计算理论数学答案；
  - **第 2 方（`3.2` 离线编译器）**：将同一模型/算子编译为唯一冻结二进制 `.npub`；
  - **第 3 方（`PV Model`，`4.0a` · `4.1` 维护）**：仅凭冻结 ISA 与 Pinlist 独立实现，经 `libnpu_runtime` / 帧协议消费 `.npub`，逐比特模拟 Shadow CSR 按值快照、定点算术与 6 类硬件异常（不计周期）；
  - **第 4 方（Verilator 真实 RTL 网表矩阵 & KV260 实板）**：同一份 `.npub` 零重编直投 `GEN1_4T (K0=8)`、`KV260 折叠态 (K0=2/4)` 与 `KV260 实板 (LinuxUioBackend)`。
  - **两层正交功能判据**：
    - **防线 ①（向上破同源共错：`数学真值 ↔ PV Model`）**：对纯整数/定点算子（如 `INT8 GEMM + PPU`），`Fraction` 精确有理数按规范公式独立求解舍入与饱和，要求与 `PV Model` 严格 **`0-ULP`**；对浮点算子（`FP16/BF16/SFU`）与整网推理，采用高精度浮点误差判据（融合等价余弦 **`Cosine > 0.9999`**、YOLOv8s mAP 掉点 **`< 1%`**、Qwen2.5-3B PPL 恶化 **`< 0.3`**）。一旦 `PV` 与 `RTL` 同时错解规范，防线 ① 立即亮红灯；
    - **防线 ②（向下锁物理电路：`PV Model ↔ RTL(K0=8/4/2) ↔ KV260`）**：全网表矩阵与实板在全部合法算子及全部 `6/6` 硬件异常下严格 **`0-ULP` 逐字节全等**（含 `fault_pc / CSU_IRQ_STATUS` 一致与输出外围 `64 B 0xDE` 哨兵字节零越界污染）。
- **③ 周期轨 · `CA Model` 校准与寻优反哺（右栏）**：
  - 同一份 `.npub` 同步投喂 **`CA Model`（`4.0b` · `1.4` 独立维护）**，不计算任何张量数值，专注仿真 5 管道并发、16-Bank L1 仲裁冲突、AXI4 4KB 拆包与 3 级 `mac_pe (D_pipe=3)` 拍数；
  - **防线 ③（锁性能：`CA Model ↔ Verilator RTL PMU`）**：将预测拍数与硬件真实 PMU（`CSU_PERF_CYCLE`、`CSU_PERF_PIPE_BUSY[0..4]`）实测值逐点周期校准，锚定校准门禁 **单用例 `≤ 10%` / 均值 `≤ 5%`**（红线上限 `< 15%`；`Iter-1` 实测 `MAE 3.08% / Max 9.08%`，**`Phase 2A-1` 全流水闭环后 24 点实测进一步收敛至 `MAE 0.60% / Max 3.73%`**）；
  - 经 **`Roofline` 物理标尺与单命令 `scripts/eval_kernel.py`** 串联“功能 `0-ULP` + `CA` 拍数 + 理论 Roofline MFU 缺口”，并把标定周期以只读 **`TacticCostCache`** 反哺 `3.1 / 3.2b` Level-2 代价寻优，形成“校验真值 → 校准周期 → 驱动优化”的工程闭环。

**表 3-1：三大独立参考模型（`FP64/Fraction`、`PV Model`、`CA Model`）定位、仿真机理与证伪基准对照表**

| 对比维度 | 独立数学真值（`FP64 / Fraction` · `4.2`） | `PV Model`（[4.0a 独立详设](../verif/pv_model/p1_pv_model_lld.md) · `4.1`） | `CA Model`（[4.0b 独立详设](../verif/ca_model/p1_ca_model_lld.md) · `1.4`） |
| :--- | :--- | :--- | :--- |
| **物理隔离原则** | 零 ISA 耦合、零 RTL 耦合、零编译器代码复用；按未填充逻辑张量直算 | 仅读冻结 ISA 与 Pinlist 独立编码，**严禁翻看或复制 `rtl/*.sv`** | 独立微架构离散事件仿真器，**不计算张量数值、不复用 RTL 逻辑** |
| **核心仿真机理** | `Fraction` 无限精度有理数算术（消除中间舍入与溢出）+ `FP64` 浮点参考 | 逐条执行 64-bit 指令、Shadow CSR 快照、L1/ACC/DDR 字节算术、RNE/RTZ 与 6 类异常；**不建模周期** | 解码同一份 `.npub`，仿真 5 管道并发、16-Bank L1 仲裁、AXI4 4KB 拆包与 `D_pipe=3` 拍数 |
| **核心证伪职责** | **向上击穿同源共错**（裁决 ISA/编译器/PV 是否共同误解数学语义） | **向下锁定电路行为**（裁决 `RTL(K0=8/4/2)` 与 KV260 实板算得对不对、故障报得准不准） | **校准真实硬件拍数与瓶颈**（裁决跑得快不快、距离 Roofline 极限差多少、反哺寻优） |
| **量化通过门槛** | 定点精确算子 **`0-ULP`**；融合等价 `Cosine > 0.9999`；视觉 mAP `<1%` / LLM PPL `<0.3` | `PV == RTL(K0=8) == RTL(K0=4) == RTL(K0=2) == KV260` **`0-ULP`** + `6/6` 故障双端一致 | 校准 RTL PMU：单用例 **`≤ 10%`** / 均值 **`≤ 5%`**（上限 `< 15%`，`Phase 2A-1` 实测均值 **`0.60%`**） |

### 3.3 逐步数值与时序推演实例（Worked Examples）

为使跨团队工程师直观理解上述双轨真值如何精准捕获硅片级隐蔽缺陷，下面给出**功能轨数值算例、周期轨跨 SKU 校准算例、以及异常排空时序轨走查算例**三组真实闭合推演。

#### 算例 1（功能轨 · `Fraction` 精确有理数击穿 `RNE` 半值、64-bit 溢出与 `act_zp` 尾块同源共错）

1. **`PPU` 64-bit `RNE` 奇偶半值边界推演**：依据 `ISA v1.0` 与 `P1 MAS Pinlist`，`PPU_STORE` 执行 $\text{out} = \text{sat}_{\text{INT8}}\big(\text{round}_{\text{RNE/RTZ}}((\text{acc}_{\text{i32}} + \text{bias}_{\text{i32}}) \cdot \text{scale}_{\text{u16}} \cdot 2^{-\text{shift}_{\text{u8}}}) + \text{zp}_{\text{i16}}\big)$。令 `shift_u8 = 15`（$2^{15} = 32,768$）、`zp_i16 = 0`：
   - **偶数半值边界**：取 `acc_i32 + bias_i32 = 256`、`scale_u16 = 8,256`。`Fraction(256 * 8256, 32768) = Fraction(2113536, 32768) = 64.5`（精确余数 `16,384 = 2^14`）。规范 `RNE`（向最近偶数舍入）必得 **`64`**；若 RTL 与有缺陷的模拟器同时错写成传统加半右移 `((prod + 16384) >> 15)`，双方会共同产出 **`65`** 并在双方直接比对中全绿通过，而独立 `Fraction` 真值会立即抓出 **`1-ULP`** 偏差；
   - **奇数半值与负半值边界**：取 `acc_i32 + bias_i32 = 256`、`scale_u16 = 8,384`，精确商为 **`65.5`**（`RNE → 66`、`RTZ → 65`）；取 `acc_i32 + bias_i32 = -256`、`scale_u16 = 8,384`，精确商为 **`-65.5`**（`RNE → -66`、`RTZ → -65`），同步拦截有符号负数算术右移的向负无穷取整错误；
   - **49-bit 中间量防溢出边界**：取极端正累加值 `acc_i32 = 2,147,483,647`（$2^{31}-1$）、`bias_i32 = 0`、`scale_u16 = 65,535`、`shift_u8 = 41`。其精确中间乘积需 **47-bit 无符号 / 48-bit 有符号**（叠满极端 `bias_i32` 后需 **49-bit 有符号**）：
     $$\text{prod} = 2{,}147{,}483{,}647 \times 65{,}535 = 140{,}735{,}340{,}806{,}145, \qquad \left\lfloor \frac{\text{prod}}{2^{41}} \right\rceil_{\text{RNE}} = \mathbf{64}$$
     在 `INT32` 下该乘积会静默截断回绕、在 `FP32`（仅 24-bit 尾数）下会丢失低位精度，而 `Fraction` 与硬件 `INT64` 通路均精确输出 `64`。
2. **非对齐尾块 `act_zp` 填充偏置推演（`SW-ECO-03`）**：考虑一次逻辑宽度为 `K = 10`（非 `K0 = 8` 整倍数，硬件自动补齐至 `K_pad = 16`，末尾产生 `6` 列填充元素）的非对称 `INT8` 矩阵乘，设输入激活零点 `act_zp = -20`（`0xEC`）、该 6 列对应权重之和为 `+18`。按仿射量化语义，填充列真实实数值必须为 `0.0`，编码为 `act_zp = -20` 时的净贡献与错误补 `0` 时的偏置误差分别为：
   $$\Delta_{\text{valid}} = (-20 - (-20)) \times 18 = \mathbf{0}, \qquad \Delta_{\text{bug}} = (0 - (-20)) \times 18 = \mathbf{+360}$$
   若硬件 `TMA_LOAD_2D` 误将尾块补 `0` 而未消费 `CSR_TMA_LD_SHAPE.pad_val = -20`，累加器就会静默多出 `+360` 的系统性偏置。独立 `Fraction` 参考模型直接按未填充逻辑维度 `K = 10` 计算，无需感知 `K_pad = 16`，可在第一时间暴露该偏差。

#### 算例 2（周期轨 · `mlp2_16x64x64_res.onnx` 同一 `.npub` 跨 `PHYS_K0=8/2` 校准与缺口量化）

取全栈基准模型 `mlp2_16x64x64_res.onnx`（默认 `per_channel` 量化，离线编译产出唯一 `.npub` 镜像总长 **`9,920 B`** = `128 B Header + 528 B CmdStream(66条) + 48 B Pad + 9,216 B WeightBlob`，双 IEEE CRC32 为 `0x948a92c0 / 0xad8a9078`），**零修改、零重编**同步投喂 `PV Model`、`CA Model` 与两套 Verilator RTL 网表（数据锚定 [Iter-1 CA 校准报告](../verif/ca_model/iter1_ca_calibration_report.md)）：

- **`GEN1_4T (PHYS_K0 = 8)`**：Verilator RTL 硬件 PMU 实测 **`1,799 cyc`**，`CA Model` 预测 **`1,698 cyc`**，相对误差 **`-5.61%`**（严格满足单用例 `≤ 10%` 门禁），DDR 输出相对 `PV Model` 与 `Fraction` 严格 **`0-ULP`**；
- **`KV260_ITER1_K2 (PHYS_K0 = 2)`**：硬件 `MXU` 状态机自动按 `4×` 时分折叠执行，RTL PMU 实测 **`2,296 cyc`**，`CA Model` 预测 **`2,186 cyc`**，相对误差 **`-4.79%`**，DDR 输出相对 `GEN1_4T` 与 `PV Model` 同样严格 **`0-ULP`**；
- **全集校准与 `Phase 2A-1` 实测闭环**：在 `Iter-1` 全部 24 个校准点（7 个微基准 + 5 个 `.onnx` MLP × `K0=8/2`）上，`CA vs. RTL` 误差达成 `24/24 < 15%`（均值 **`MAE 3.08%`**、最大 **`9.08%`**），并量化出串行外围状态机的 `2.91×–3.85×` 吞吐缺口（如 `mlp_64x192x192` 实测 `21,056 cyc`）。随后 **`Phase 2A-1` 硬件底座全流水化（`OPT-I2-01..05` + `4 KB IBUF_A`）与软件 `SW-ECO-01..03 / OPT-I2-06` 已全部实测闭环**：`mlp_64x192x192` 实测收敛至 **`6,346 cyc`**（提速 `3.32×`，击穿 `< 6,500 cyc` 门禁），24 点 `CA vs. RTL` 校准精度收窄至 **`MAE 0.60%` / `Max 3.73%`**，全仓回归达成 **`243 / 243 PASS`（`0 FAIL / 0 SKIP / 0` AXI 违例）**。

#### 算例 3（异常排空时序轨 · `TMA_LD` 在途突发期软复位 vs. 硬件异常双终态逐拍走查）

两阶段排空按触发源严格区分**宿主主动软复位（`ST_RESET_DRAIN → ST_IDLE`）**与**核内硬件异常（`ST_FAULT_DRAIN → ST_FAULT`）**两条终态路径，下面以 `4.1` DV 平台在 Verilator RTL 与 `PV Model` 双端验证为例逐拍走查：

- **主路径 · 运行高峰期宿主下发 `CSU_SOFT_RESET` 排空复位**：
  1. **`Cycle t0`（复位注入时刻）**：读通道存在 **`2` 笔**已握手的在途 AXI4 读突发（`rd_outst_q = 2`，对应 `Gen-1` 多在途目标态，或 `Iter-1` 基线 `IFETCH + TMA_LD` 合计 2 笔读在途；每笔 `4` 拍 `R` 数据，外部虚拟 DDR 随机插入 `3–7` 拍反压延迟），测试平台向 `CSU_SOFT_RESET (0x0018)` 写入 **`CORE_RST_MASK[0] = 1`**（核级软复位，区别于 `bit[31] GLOBAL_RST` 会一并清零 `G0` 基址表）并在 L1 目标区预埋 `0xDE` 哨兵字节；
  2. **`Cycle t0 + 1`（进入阶段一 `ST_RESET_DRAIN`）**：`Global CSU` 立刻拉高 `core_stop_fetch = 1`（直连 `TMA.drain_req_i`），当拍封锁一切新 `ARVALID / AWVALID` 并关断片上 `l1_we = 0`；同时 `Axi4ProtocolChecker`（`P2_VALID_STABLE`）监控确认已发出事务绝不违例撤回，且 `4.1` 断言校验 **`CSU_CORE_STATUS.STATE` 必须恒报 `RUN (2'b01)`**——若排空超时仍卡 `RUN`，Host Runtime 必须转入 **`POISONED`** 态并**严禁调用 `free_dma()` 释放 CMA 物理页**，从根源阻断在途 DMA 引发的 Use-After-Free 踩踏；
  3. **`Cycle t0 + 2 .. t0 + k`（静默抽干在途响应）**：`TMA` 保持 `m_axi_rready = 1`（若存在在途写突发则补齐 `WLAST` 并保持 `m_axi_bready = 1`），持续吞掉并丢弃全部 8 拍残余 `R` 数据直至收到第 2 个 `RLAST`，期间 L1 哨兵区域 **`0xDE` 零字节被改写**；
  4. **`Cycle t0 + k + 1`（进入阶段二归零并转入 `ST_IDLE`）**：`axi_inflight_any` 拉低为 `0` 当拍，`Global CSU` 发出单拍 `core_soft_rst_req`，同步清零核内 FIFO、事件槽、`Loop / @AGU` 与 `G1..G6` Shadow CSR（精准恢复 `CSR_POSTOP_0..3 = 48'h0000_007F_FF80`，同时**完整保留 `G0: EXT_BASE_0..7`** 免除宿主重配），`STATE` 正式切回 **`ST_IDLE (2'b00)`**，`Axi4ProtocolChecker` 同步核验 `P8_DRAIN_ON_FAULT`（`rd_outstanding == 0 && wr_outstanding == 0`）；
  5. **二次复跑闭环校验**：平台不施加全局硬件硬复位，直接再次敲响 `CSU_CORE_DOORBELL` 运行标准 MLP 推理，校验结果与 `PV Model` 达到 **`0-ULP`** 且 `Axi4ProtocolChecker` 全程 **`0` 违例**，证明核内与总线无任何残留脏状态。
- **对照分支 · 核内硬件异常排空（如 `IRQ_L1_OOB` / `IRQ_ILLEGAL_INSN`）**：
  - 异常触发当拍，`Global CSU` 立即锁存 `fault_pc` 并进入 **`ST_FAULT_DRAIN`**，同样封锁新 `AR/AW`、屏蔽 `l1_we`、恒报 `STATE = RUN (2'b01)` 且**绝不提前拉高异常中断**；
  - 待全部在途 AXI 事务抽干、`!axi_inflight_any` 成立后，状态机转入 **`ST_FAULT (2'b11)`**，**保持冻结 `fault_pc` 并正式拉高 `CSU_IRQ_STATUS` 对应异常位（不自动触发 `core_soft_rst_req`、不自动退回 `ST_IDLE`）**，同步满足 `P8_DRAIN_ON_FAULT`；宿主驱动据此安全采集 `fault_pc / CSU_IRQ_STATUS / COMP_CODE / PIPE_BUSY[0..4]` Crash Dump 现场后，再显式写入 `CSU_SOFT_RESET` 按上述主路径恢复至 `ST_IDLE`。

---

## 4. 全栈总体测试维度版图、三道防线分工与 12 份详设总导航

### 4.1 全栈八大总体架构风险维度（对照图 4-1）

在 L1 测试总设层级，绝不能直接罗列零散的单元测试函数名，而必须先站在“芯片 + 算子 + 编译器 + Runtime + FPGA 实板”系统全局高度，将跨栈架构级风险完整收敛为**八大总体测试维度**（与 [芯片总设计 §5](chip_design_master.md) 的 6 大硬件维度及 [软件总设计 §6](software_design_master.md) 的 6 大软件维度 100% 咬合对齐），再把每一维度向下分解到研发白盒、独立盲测 QA（`4.1–4.4`）与 `5.1` 独立红队三道防线（图 4-1）：

![全栈验证八大总体架构风险维度与三道质量防线版图](assets/verif_risk_dimensions.svg)

**图 4-1：Edge-AI NPU 全栈验证八大总体架构风险维度与“第一道研发白盒/交叉检视 → 第二道 `4.1–4.4` 零同源盲测 → 第三道 `5.1` 红队对抗审计”三道质量防线版图**

对照图 4-1，下表逐一明确八大风险维度所防范的硅片/系统级高危失效模式、研发白盒与独立盲测的职责分工以及量化验收判据：

**表 4-1：全栈八大总体架构测试维度、失效模式、双层分工与核心验收判据总表**

| 总体风险维度 | 防范的硅片 / 系统级高危失效模式 | 第一层：研发白盒自测分工 | 第二层：独立盲测 QA（`4.1–4.4`）分工 | 核心量化验收判据 |
| :--- | :--- | :--- | :--- | :--- |
| **维度 1 · ISA 单源译码、特权与精确异常** | `rsvd(0)` 非零或未启用指令被静默当 `NOP` 放过；核内指令误写 `G0` 篡改 DDR 基址；L1/ACC 越界先脏写后迟报中断 | `2.1a` 译码与越界 SVA、`3.2c` 编码往返自检 (`TC-IR-01`) | `4.1` 遍历全部非法 `(CLASS, OPCODE)` / `rsvd` 翻转 / 写 `G0` 与 `S0..S3` / `L1_OOB`；`4.3` 核验 `E_CG_RSVD_NONZERO / HOST_CSR_WRITE / SREG_RO` | 单拍精准触发 `IRQ_ILLEGAL_INSN / L1_OOB`、精确锁存 `fault_pc`，片上 SRAM/`G0` **零脏写**，`6/6` 异常 `PV == RTL` 双端全等 |
| **维度 2 · 16 槽并发同步与 `@AGU pp_xor` 零混叠** | 异构算子并发重叠复用同一 `EVT` 导致跨管道误唤醒或永久死锁；4-bit 计数器 `>15` 回绕丢令牌；`pp_xor` 内部进位翻转踩踏 | `2.1a` 计分板/循环 SVA、`3.2b/c` `TC-IR-03/04` 与静态向量时钟自检 | `4.1` L2 5 管道满 FIFO 反压 + 4 级循环 `cnt=0` + `15/16` 令牌极限压测；`4.3` 盲测 `SW-ECO-01` 全 16 槽干涉着色与 `SW-ECO-02` `(a^b)<(pp_xor&-pp_xor)`（含 6 组跨 BG 乒乓与异相消费者） | 满 `16` 精准触发 `IRQ_EVENT_OVF`，`HALT` 前全 16 槽严格归零（`#SET == #WAIT`），`pp_xor` 内部翻转反例 100% 拦截 |
| **维度 3 · 算术微语义、量化精度与跨 `K0` 等价** | `INT32` 乘法溢出、`RNE` 半值 `1-ULP` 漂移、非对齐尾块漏填 `act_zp` 引入 `-act_zp·ΣW` 偏置、跨 `PHYS_K0=8/4/2` 输出分叉 | `2.1c` `mac_pe/PPU` 逐级自检、`3.1/3.2a` 融合与 PTQ 单测 | `4.2` 以独立 `FP64/Fraction` 交叉比对 `PV` 与 `RTL(K0=8/2)`（含奇偶尾块与 `64 B 0xDE` 哨兵）；`4.1 / 4.4` 跑通同一 `.npub` 跨 `K0=8/4/2` 网表回归 | 定点算子 **`0-ULP`**、哨兵零污染；融合等价 `Cosine > 0.9999`；YOLOv8s mAP 掉点 **`< 1%`**、Qwen2.5 PPL 恶化 **`< 0.3`** |
| **维度 4 · AXI4 协议、两阶段排空与零信任 DMA 围栏** | 突发跨 `4 KB` 挂死 SoC 互连；多拍 `SLVERR` 或中途软复位留下孤儿事务；排空前释 CMA 引发 UAF；缺 Cache 刷洗回读脏数据 | `2.1b` 拆包/排空 SVA、`3.3` `npub_loader.h` 与 8 槽围栏单测（ASan+UBSan） | `4.1` 挂载内联 8 规则 `Axi4ProtocolChecker` + 随机反压 + 在途复位/多拍 `SLVERR` 注入；`4.4` 注入全 8 槽越界 `ext_io_min_bytes` 与双向脏 Cache 毒化 | `Axi4ProtocolChecker` **`0` 违例**；排空期 `STATE` 恒报 **`RUN(2'b01)`**；全 8 槽越界/篡改 100% 拒载；缺 `DC CVAC/CIVAC` 必检出 |
| **维度 5 · 全异常面负面故障注入与防御性拦截** | 损坏 ONNX、动态维度、含环图、越界张量或损坏 `.npub` 被静默降级或生成带病二进制流入硬件 | `3.2a/b/c` 与 `3.3` 模块级负面边界自测 | `4.3` 执行全部 **`23/23`** `CompilerError` 负面轰炸（基线 23 项，随 `SW-ECO-01..03` 同步增量扩展）；`4.4` 注入头/载荷单比特翻转、非法版本与超限缓冲；`4.1` 覆盖全 6 类硬件故障并验证复跑 | **`23/23`** `CompilerError`（及 ECO 增量项）100% 确定性报错拒出包；畸形 `.npub` 100% 拒载；硬件故障后 100% 可干净复跑 |
| **维度 6 · 覆盖率闭环、可综合性与四态 / 互质 CDC** | 无复位算术流水/SRAM 的 `X` 态穿透控制面；互质异步双时钟亚稳态丢包；大容量数组退化为触发器撑爆面积；FPGA 时序违例 | `2.2` Verilator `-Wall` + Yosys `$mem_v2/ltp` 审计；`2.3` Vivado 物理断言 | `4.1` 执行 5 网表编译矩阵、多 Seed `--x-initial unique` X-Prop、`ASYNC_AXI_CDC=1` 互质频比长跑与覆盖率闭环 | Verilator **Line `≥ 95%` / Branch `≥ 90%` / Toggle `≥ 90%` / FSM `100%`**；0 `X/Z` 泄露；Yosys **`0 $_DLATCH` / `0 Replacing memory`**；KV260 `WNS ≥ 0` |
| **维度 7 · 周期模型校准、调度最优性与 MFU 防退化** | `CA` 误差失真导致代价排序错误、Joint DP 误将小激活落盘 DDR 或硬件退化拉低有效算力 | `1.4` `TC-CA-UT-01..17` 与 24 点 PMU 标定；`3.2b` DP/Arena 单测 | `4.2` 维护 `eval_kernel.py` 单命令微核评测闭环与 `TacticCostCache` 校验；`4.3` 执行 6 类调度最优性与 DDR Arena 复用盲测 | `CA vs. RTL` 单例 **`≤ 10%`** / 均值 **`≤ 5%`**（`Phase 2A-1` 实测均值 **`0.60%`**）；4T/20T 视觉与 Prefill **MFU `≥ 55%`** |
| **维度 8 · 真磁盘全栈 E2E 闭环与实板硬件核销** | Python 内存直调仿真器绕过 C 加载器，导致结构体对齐/字节序/UIO 中断/CMA 映射断层直至上板才暴露 | `3.3` CLI 冒烟与 `2.3` KV260 设备树/脚本自检 | `4.4` 严格走通真磁盘 `.onnx → npuc → .npub → libnpu_runtime(C) → PV == Sim(K0=8/2/4) [== KV260]` 全链路无绕过终验 | C Runtime `ASan+UBSan` `0` 报错；三端 HAL 后端逐字节 **`0-ULP`**，KV260 实板 `/dev/uio0` 硬中断与 CMA 48-bit 核销通过 |

### 4.2 三道独立质量防线与无自审盲区治理机制

为确保测试体系本身也经受独立校验、不留任何“裁判无人监督”的自审盲区，全仓强制执行三道独立质量防线（对应图 4-1 底部闭环）：

1. **第一道防线 · 研发白盒自测与同域独立交叉检视（`--reviewer`）**：研发席位（`1.3 / 2.1a-c / 2.2 / 2.3 / 3.1 / 3.2a-c / 3.3`）自建模块内白盒回归；所有文档与代码均须经独立只读检视人签署放行——**验证架构师 `4.1` 自身亦严格受控，无任何自审特权**：
   - `4.1` 编写的 **`PV Model`** 必须经 **`1.2`（ISA 语义权威）+ `4.2`（算子 QA）** 联合检视；
   - `4.1` 维护的 **`npu_sim_bridge*`** 必须经 **`3.3`（Host HAL C ABI 权威）** 检视；
   - `4.1` 的 **`ut / core_isg`** 必须经 **`4.2 / 4.4`** 交叉检视；
   - `4.2 / 4.3 / 4.4` 的测试详设与盲测源码由 **`4.1`** 主持第一道只读检视。
2. **第二道防线 · 零同源独立盲测（`4.1–4.4`）与确定性门禁**：测试团队发现上游架构文档歧义、未声明边界或不可测死角时，拥有与研发同等的 **`[CONTRACT-ECO]` 发起权**，经架构联席评审重冻契约后广播刷新全栈真值；每次交付须通过 `audit_svgs.py`、`audit_doc_substance.py --strict-warnings`、`check_workflow.py --check-tc-tables` 与 `run_all_tests.py` 自动化门禁实跑 `rc=0`。
3. **第三道防线 · `5.1` 独立红队对抗审计**：全仓严格只读，执行 **Step 0 零源码盲读冷启动测试**（仅凭设计文档、SSOT 与 `--dump-text` 图面文本逐环推演空间/时序因果链），在 Wave 4 核验“图表 ↔ 设计意图 ↔ 代码实现”1:1 对齐（发现任两方不一致即发起 **`[DIAGRAM-CODE-GAP]`** 交架构师定责裁决，绝不接受“示意图简化”借口），并构造跨栈并发/异常边界反例进行实质攻击。

### 4.3 全仓 12 份详设测试用例总导航（参考模型 + 独立 QA + 研发白盒）

全部具体 `TC-ID` 五要素规格表遵守单一归属原则维护在各自 L2/L3 详设中，由 `scripts/check_workflow.py --all-llds --check-tc-tables` 实行 1:1 双向锁定（防止文档写一套、代码跑一套）。`Phase 2A-1` 阶段全仓统一回归已实测闭环 **`243 / 243 PASS`, `0 FAIL / 0 SKIP`（`0` AXI 违例，`mlp_64x192x192 = 6,346 cyc`, `CA MAE 0.60%`）**（早期 `Iter-1 G2-Sim` 基线为 `232 / 232 PASS`，完整历史覆盖率与回归快照归档于 [工程历史记录](engineering_ledger.md)）：

**表 4-2：全仓参考模型、独立盲测 QA 与研发白盒测试用例总导航表（12/12 详设 1:1 双向校验）**

| 测试板块 | 模块 / 责任席位 | 测试源码目录 | 唯一权威 `TC-ID` 明细表直达 |
| :--- | :--- | :--- | :--- |
| **核心参考模型** | `4.1` Bit-Exact `PV Model` | `verif/pv_model/` | [4.0a PV Model 详设 · 附录 B 表 B-1 (`TC-PV-01..08`)](../verif/pv_model/p1_pv_model_lld.md) |
| **核心参考模型** | `1.4` 周期精确 `CA Model` | `verif/ca_model/` | [4.0b CA Model 详设 · 附录 B 表 B-1 (`TC-CA-UT-01..17` + 24 点校准)](../verif/ca_model/p1_ca_model_lld.md) |
| **独立盲测 QA** | `4.1` 芯片 L1 UT + L2 ISG | `verif/{ut,core_isg}/` | [4.1 HW DV 详设 · L1 (41 定向×5 网表) / L2 (80 种子+7 故障)](../verif/docs/4.1_hw_dv_lld.md) |
| **独立盲测 QA** | `4.2` 独立算子 QA | `verif/kernel_qa/` | [4.2 详设 · 附录 B 表 B-1 (`TC-KRN-01..14`, 含 56 次 RTL)](../verif/docs/4.2_kernel_qa_lld.md) |
| **独立盲测 QA** | `4.3` 独立编译器 QA | `verif/compiler_qa/` | [4.3 详设 · 附录 B 表 B-1 (`TC-CMP-01..46`, 23 负例+3 切片)](../verif/docs/4.3_compiler_qa_lld.md) |
| **独立盲测 QA** | `4.4` 驱动与系统 E2E QA | `verif/e2e/` | [4.4 详设 · 表 6-1 (磁盘 `.onnx` → C Runtime → RTL)](../verif/docs/4.4_sys_e2e_qa_lld.md) |
| **研发白盒自测** | `1.3` 冻结 IR 与 Contract v2 | `sw/compiler/ir/` | [3.2 编译器总览 · 附录 B 表 B-1 (`TC-IR-01..10`)](../sw/compiler/docs/3.2_compiler_overview_lld.md) |
| **研发白盒自测** | `3.1` NPU 算子微核库 | `sw/kernels/` | [3.1 详设 · 表 6-2 (`UT-KRN-01..06` 验证不变量与负例边界)](../sw/kernels/docs/p1_kernels_lld.md) |
| **研发白盒自测** | `3.2a` 编译器前端与量化 | `sw/compiler/tests/` | [3.2a 详设 · 附录 B 表 B-1 (`UT-32A-01..21`)](../sw/compiler/docs/3.2a_frontend_quant_lld.md) |
| **研发白盒自测** | `3.2b` 编译器调度与 L1 规划 | `sw/compiler/tests/` | [3.2b 详设 · 附录 B 表 B-1 (`TC-32B-01..26`)](../sw/compiler/docs/3.2b_scheduler_l1_lld.md) |
| **研发白盒自测** | `3.2c` 编译器代码生成与门禁 | `sw/compiler/tests/` | [3.2c 详设 · 附录 B 表 B-1 / B-2 (`TC-32C-*` / `TC-CMP-*`)](../sw/compiler/docs/3.2c_codegen_npub_lld.md) |
| **研发白盒自测** | `3.3` Host Runtime & HAL | `sw/runtime/tests/` | [3.3 详设 · §8 表 8-1 / 8-2 (验证不变量与双层分工, ASan+UBSan)](../sw/runtime/docs/p1_runtime_hal_lld.md) |

*注：芯片研发席位（`2.1a-c / 2.2 / 2.3`）的硬件白盒自检（RTL 内嵌 SVA 断言、Verilator `-Wall` 零警告、Yosys 存储宏/锁存器/`ltp` 审计与 KV260 Vivado 物理断言）统一归口于 [芯片总设计 §5.2](chip_design_master.md) 及对应硬件详设分册，不重复单列 `TC-ID` 表。*

### 4.4 `Phase 2A-2` 视觉 CNN 与自动寻优双层隔离验证维度矩阵

**本节目标（What & Why）**：承接 Wave 1 已冻结的视觉架构与指令规范（[算法与架构优化 §4](algo_to_arch_optimization.md#4-phase-2a-2-视觉-cnn-映射int8-lut-量化与-roofline-冻结规格) 与 [ISA v1.0 规范 §5.14 / §5.15 / §5.23 / §5.28 / §5.34 / §5.39](../arch/specs/npu_isa_v1.md)），为 `Phase 2A-2` 新增的 5 条视觉计算/搬运指令（`TMA_LOAD_IM2COL`、`TMA_RESIZE`、`VEC_SFU` 256-entry LUT、`VEC_FMA` `INT32→INT64`、`VEC_CAST` `5×5`）、`PPU_STORE` 出站精度扩展（`UINT8 / FP16=0x8`）、`YOLOv8s INT8` 与 `ResNet-18` 全栈视觉通路以及 `OPT-EVAL-AI-LOOP` 自动算子寻优裁判机，冻结 **`4.1 / 4.2 / 4.3 / 4.4 / 1.4` 五席双层物理隔离验证维度与量化准出门禁**，作为 Wave 3 下游验证与性能详设的唯一上位输入。

本节边界明确排除以下 Non-Goals：① `YOLOv8s` Detect Head 末段的 DFL（Distribution Focal Loss，分布焦点损失）16-bin 解框、类别置信度阈值筛选与跨类别 NMS（Non-Maximum Suppression，非极大值抑制）由 Host CPU 承接，不纳入 NPU 硬件执行验证范围（仅在 `4.4` 整网 `mAP` 指标核算中作为固定参考后处理）；② `FP16 / BF16` 64 段多项式 `VEC_SFU` 与 `W4A8` 大模型通路维持在 `Iter-2B` 验证。

**分析与隔离机理（How we decide）**：视觉 CNN 通路与外部自动寻优插件的引入，在原有 MLP/GEMM 之上新增了三类典型的跨栈同源共错与接缝风险，必须通过五席正交边界彻底封堵：

1. **边界填充语义混淆风险**：`Conv2D / DWConv` 空间越界须填充输入激活零点 `pad_val = act_zp`（确保实数域等于 `0.0`），而 `MaxPool2d` 须填充量化域下界 `q_min`（`INT8: 0x80` / `UINT8: 0x00`）。若硬件与模拟器同时错解或编译器误配填充值，单凭 `PV == RTL` 会静默漏过；必须由 `4.2` 纯 Python `FP64 / Fraction` 数学真值按未填充逻辑维度直接截断。
2. **残差与激活融合顺序串位风险**：硬件 `PPU_STORE` 固定采用不可颠倒的 **Option A 级序（Stage 4 `Act` 先于 Stage 5 `ResAdd`）**，开启 `act=RELU` 与 `res_add_en=1` 时计算的是 `ReLU(Conv) + x` 而非 `ReLU(Conv + x)`。因此 **`ResNet-18` 的 `ReLU(Conv2(x) + x)` 严禁误融合进 Option A `PPU_STORE(act=RELU, res_add_en=1)`，必须拆为 `PPU_STORE(act=NONE, res_add_en=1) → VEC_MAX(src, zp)`**；而 `YOLOv8s Bottleneck` 的 `x + SiLU(Conv)` 则经 `PPU_STORE(act=NONE, res_add_en=0)` 接 `VEC_SFU(LUT)` 后再做量化对齐残差加。单算子均 `0-ULP` 但融合序写反会导致整网掉点，必须由 `4.3` 独立图解释器与负向拓扑盲测硬拦截。
3. **自动寻优裁判机投毒与缓存陈旧风险**：`OPT-EVAL-AI-LOOP` 允许动态挂载外部 `@register_tactic` 插件并通过 `--write-cache` 回写实测代价缓存。若裁判机漏检功能误差或越界踩踏，或未绑定硬件/ISA 指纹失效旧条目，带病微核将污染后续编译产物；必须由 `4.2` 裁判机准入拦截与 `4.3` 编译器 `--cost-cache` 确定性盲测双向封口。

基于上述隔离原则，表 4-3 冻结 `Phase 2A-2` 五席验证边界与核心准出门禁，随后逐席锁定 Wave 3 必须承接的细粒度测试维度（零夹缝、零同源共错）：

**表 4-3：`Phase 2A-2` 视觉 CNN 与自动寻优五席双层隔离验证维度总览表**

| 责任席位 | 核心隔离职责与唯一裁判边界 | 承接上游风险维度 | 核心量化准出门禁（Gate） |
| :---: | :--- | :--- | :--- |
| **`4.1`** *(HW DV + `PVModel`)* | 锁定 5 条视觉新指令与 `PPU_STORE` 扩展的硬件微语义、异常零脏写、端口共享并发与跨折叠等价 | 维度 1 / 2 / 3 / 4 / 6 | 跨 **`PHYS_K0 = 8 / 4 / 2`** 逐比特 **`0-ULP`**；`Axi4ProtocolChecker` **`0`** 违例；`4 KB LUT_SRAM` `$mem_v2` 零退化（KV260 `0 BRAM36`） |
| **`4.2`** *(Kernel QA + 寻优裁判机)* | 零 ISA 耦合 `FP64 / Fraction` 视觉单算子真值破同源共错；守住 `OPT-EVAL-AI-LOOP` 裁判机防投毒与指纹失效 | 维度 3 / 5 / 7 | 单算子三方校验 **`0-ULP`**、哨兵零污染；非法 / 算错 / 踩 `0xDE` 策略 **`100%`** 拒入 `--write-cache`；指纹变更自动失效旧缓存 |
| **`4.3`** *(Compiler QA)* | 独立盲测 `Conv2D + BN` 折算、`ResNet-18`（禁误融 Option A `PPU_STORE`，验 `PPU_STORE(act=NONE, res_add_en=1) + VEC_MAX`）与 `YOLOv8s` 融合序、`4D Halo` L1 与 `LUT_SRAM` 静态门禁及 `--cost-cache` 确定性 | 维度 1 / 2 / 3 / 5 / 7 | 折算与融合等价无串位；静态门禁 `100%` 拦越界与漏同步；`--cost-cache` 命中覆写且 `.npub` SHA-256 `100%` 确定 |
| **`4.4`** *(Sys / E2E QA)* | 真磁盘全栈闭环 `ResNet-18` 与 `YOLOv8s INT8`（无绕过 C Runtime 与多后端验证），严查零中途 CPU 回退与端到端掉点 | 维度 3 / 4 / 8 | `ResNet-18` Top-1 掉点 **`< 0.5%`**（余弦 `>= 0.995`）；`YOLOv8s` `100%` 主干 NPU 零中途回退、`mAP` 掉点 **`< 1.0%`**（P3–P5 余弦 `>= 0.990`） |
| **`1.4`** *(`CA Model`)* | 增量建模 5 条视觉指令与 `PPU_STORE` `FP16` 周期方程，核算热点层有效算力并同 RTL PMU 逐点校准 | 维度 7 | `YOLOv8s` 热点层与整网 **`MFU >= 55%`**；`CA vs. RTL` 单点 **`<= 10%`** / 均值 **`<= 5%`** |

五席在 Wave 3 详设与 Wave 4 盲测中必须逐条闭合的硬核验证维度如下（严禁跨席模糊推诿）：

1. **`4.1`（`PVModel` + HW DV · 硬件微语义与总线协议底线）**：
   - **`TMA_LOAD_IM2COL`（`ISA §5.14`）**：双模式 `out_layout = 0`（MXU 行主序）与 `out_layout = 1`（Flat 逐抽头平铺）、无除法 `(oh, ow)` 跨行换行边界、非对齐尾块与空间四边 `pad_val = act_zp` vs. `q_min`（`INT8: 0x80` / `UINT8: 0x00`）、突发跨 AXI4 `4 KB` 页界拆包交叉、非法参数与越界触发 `IRQ_ILLEGAL_INSN / IRQ_L1_OOB` 且片上 L1 **零脏写 OOB（Out-of-Bounds，越界访问）**；
   - **`TMA_RESIZE`（`ISA §5.15`）**：`Q16.16` 倒数步长 `Nearest` 与 `Bilinear`（`asymmetric / half_pixel / align_corners`）、非二次幂缩放（典型 `scale = 3.0 → step_q16 = 21846`）全坐标域零 `1-pixel` 漂移、非法 `scale <= 0 / NaN / Inf` 及步长溢出拦截、与 `TMA_ST` 共享 `Port M1`（2:1 轮询仲裁）高并发双向压测及越界零脏写；
   - **`VEC_SFU` 256-entry LUT（`ISA §5.39`）**：`TMA_LOAD_2D → SET_EVENT → WAIT_EVENT → LUT_SRAM` 跨管道同步装载、8 组 Bank（`sfu_func_id = 8..15`）切换与 `256 B` 活跃体只读缓存刷新（含覆写当前活跃 Bank 自动失效）、`INT8 / UINT8` 全 256 码字 `0-ULP` 及未激活功能号拦截；
   - **`VEC_FMA`（`ISA §5.28`）、`VEC_CAST`（`ISA §5.34`）与 `PPU_STORE`（`ISA §5.23`）**：覆盖 `VEC_FMA` `INT32 → INT64` 严格无溢出融合位宽（及 `INT8 / UINT8 / INT16` 饱和与截断）、`VEC_CAST` `{INT8, UINT8, INT16, INT32, FP16}` 全 `5×5` 互转与 `RNE / RTZ` 舍入拐点（含 `±65520` / `NaN → 0` / 1-Lane 标量 `FP16` 高 16 位补零）、`PPU_STORE` `UINT8 (0x1)` 饱和 `[0, 255]` 与 `FP16 (0x8)` 五步 `FP32 RNE` 出站 32 B 整行写回（`WSTRB = 32'hFFFF_FFFF`，拦截 `0x4` 为 `Q15` 误用）；
   - **跨折叠与协议统一底线**：上述全部指令与异常场景在 **`PHYS_K0 = 8 / 4 / 2`** 三档网表上统一闭合 **`0-ULP`** 逐比特一致与内联 8 规则 `Axi4ProtocolChecker` **`0`** 违例。
2. **`4.2`（独立算子盲测 + 自动寻优裁判机 `OPT-EVAL-AI-LOOP`）**：
   - **零同源数学真值**：完全基于纯 Python `FP64 / Fraction` 按未填充逻辑张量独立实现 `Conv2D`、`DWConv`、`MaxPool2d`、`Resize` 与 `256-entry LUT` 数学真值（**严禁复写 NPU ISA 编码、分形打包或硬件地址逻辑**），与 `PVModel` 及 RTL 交叉校验达成 `0-ULP`；
   - **`OPT-EVAL-AI-LOOP` 裁判机闭环盲测**：验证外部 `@register_tactic` 插件动态加载与零侵入注册、多候选策略按实测周期与 MFU 淘汰赛确定性排序、**非法参数 / 计算出错（`> 0-ULP`）/ 踩脏 `64 B 0xDE` 哨兵的策略 `100%` 拒入 `--write-cache`**，以及当 **`sku_sha256` 或 `isa_sha256`** 发生变更时自动识别并失效旧缓存。
3. **`4.3`（编译器盲测）**：
   - **前端折算与融合顺序防串位**：盲测 `Conv2D + BN` 离线代数折算精度（零运行期 BN 指令、Per-Channel 权重与非对称 `act_zp` 并入 $b_{\text{eff}, c}$）；以双架构对照图严格验证 **`ResNet-18`（`ReLU(Conv + x)`，严禁误融合进 Option A `PPU_STORE(act=RELU, res_add_en=1)`，须验 `PPU_STORE(act=NONE, res_add_en=1) + VEC_MAX(src, zp)`）**与 `YOLOv8s`（`x + SiLU(Conv)`）残差激活融合顺序互不串位；
   - **静态空间/同步门禁与缓存确定性**：验证 `4D Halo` L1 分配零重叠越界、`8` 组 `LUT_SRAM` Bank 跨层常驻与换表复用静态同步门禁（严禁缺 `WAIT_EVENT` 读脏表）、以及 `npuc compile --cost-cache` 合法命中覆写、指纹失效回退与 `.npub` 二进制 `SHA-256` `100%` 确定性。
4. **`4.4`（端到端 E2E QA）**：
   - **真磁盘双视觉模型全栈终验**：严格走通磁盘 `.onnx → npuc → .npub → libnpu_runtime(C) → PV == RTL(K0=8/4/2)` 全链路无绕过验收；
   - **指标与零回退红线**：`ResNet-18 INT8` 达成 Top-1 掉点 **`< 0.5%`**、输出余弦 **`>= 0.995`**；`YOLOv8s INT8` 验证 Backbone + SPPF + PAN-FPN + Detect Head 主干 **`100%` NPU 零中途 CPU 回退**、`mAP` 掉点 **`< 1.0%`**、P3–P5 三尺度特征图余弦 **`>= 0.990`** 且三端逐字节 `0-ULP`。
5. **`1.4`（`CA Model` 周期精确性能模型）**：
   - **新增 5 指令微架构周期建模与校准**：增量建模 `TMA_LOAD_IM2COL`（滑窗与 `4 KB` 拆包）、`TMA_RESIZE`（迭代除法器与 `M1` 共享仲裁）、`VEC_SFU`（`8` 拍换表与 `8 elems/cyc` 查表）、`VEC_FMA`、`VEC_CAST` 及 `PPU_STORE` `FP16` 整行写出拍数；
   - **视觉有效算力与精度红线**：实测校准 `YOLOv8s` 热点 `3×3 / 1×1 Conv2D` 层与整网达成 **`MFU >= 55%`**，且全部新增微基准与视觉子图满足 **`CA vs. RTL` 单点误差 `<= 10%` / 均值误差 `<= 5%`**。

**本节结论（What we commit）**：

1. 五席形成“硬件微语义与总线（`4.1`）→ 独立数学真值与寻优裁判机（`4.2`）→ 图融合、静态门禁与 `--cost-cache` 确定性（`4.3`）→ 周期模型与 `MFU >= 55%`（`1.4`）→ 真磁盘双模型全栈零回退与端到端掉点（`4.4`）”的无缝接力链条，彻底消除跨栈验证夹缝。
2. 凡涉及 `act_zp` vs. `q_min` 边界填充、非二次幂 `Resize` 或 `256-entry LUT` 的数值正确性，一律由 `4.2` 纯 Python `FP64 / Fraction` 独立裁决，阻断 `PV == RTL` 同源共错。
3. `OPT-EVAL-AI-LOOP` 外部插件寻优回路实行“功能 `0-ULP` + `0xDE` 哨兵 + `sku_sha256 / isa_sha256` 指纹”三重门禁，杜绝带病或过期策略污染编译器缓存。
4. Wave 3 各席位（`4.1 / 4.2 / 4.3 / 4.4 / 1.4`）须直接承接本节维度扩展各自详设及增量 `TC-ID` 映射表，并在 Wave 4 经 `scripts/check_workflow.py --all-llds --check-tc-tables` 强制双向锁表。

### 4.5 五条正交第一性原理失效轴：跨代际递归验证框架与全暴露面门禁

**本节目标（What & Why）**：全面告别“小尺寸合成舒适区”与“撞到一个 Bug 才补一条经验规则”的被动模式，为全栈所有交付物（硬件 RTL、`1.4 CA Model`、`4.1 PV Model`、算子库、编译器、Host Runtime 与交互交付界面）确立一套可跨代际复用的**“五条正交第一性原理失效轴”递归验证框架**。输入为任意待测模块的有限资源清单、规模变量、正交状态空间、跨模块契约边界与对外暴露档位；输出为可系统推导的常驻盲测矩阵、迭代结项全暴露面真实预训练模型冒烟门禁以及性能物理瓶颈归因闭环。本节不替代 §4.1–§4.4 的细粒度单元与随机指令测试，也不要求在每次 PR 中跑满数万张图片的全量公开数据集。

**分析与路线权衡（How we decide）**：工程实践表明，仅靠“历史 Bug 经验补丁清单”必然陷入连续打地鼠。即便补齐了 `LUT > 8` 换出或多条带 Halo 复用规则，换一个模块或放大一级规模仍会立刻撞上全新盲区——例如 `CaModel` 仿真跨越 `2^24` 拍后，双精度浮点时间戳精度（`ulp(t)`）反超固定 `eps` 触发推进死循环；编译器 `static_gate` 的 `200K` 硬编码步数上限误杀合法的 `YOLOv8n-640` 大图；以及交互交付界面只测前两档模型/分辨率、漏测后两暴露档位导致上线报错。围绕验证成本与前瞻检出率，工程上存在三条典型路线：

- **路线 A（缩尺合成 + 事后 Bug 补丁清单）**：回归只需数秒，但只能防住已经踩过的坑，跨模块（如从编译器到仿真器/前端）或跨代际（视觉 → 大模型）时盲区反复重演；
- **路线 B（每次 PR 跑满全量真实数据集）**：覆盖充分，但单次耗时达数小时，阻塞日常合入；
- **路线 C（本设计 · 五条正交失效轴递归推导 + 结项全暴露面真模型冒烟与瓶颈归因）**：对每个子模块自顶向下套用五条正交物理轴，在设计期即把高危边界抽炼为秒级至分钟级常驻盲测，同时在每个核心迭代结项前强制实跑真预训练模型全暴露档位并反查物理瓶颈。**可量化反转条件**：当仿真加速或板级 CI 集群使完整真实预训练模型全暴露档位端到端冒烟总耗时压缩至 **`<= 60 s`** 时，将该全暴露面真模型冒烟门禁从迭代结项前移为每次 PR 必跑门禁。

#### 1. 五条正交第一性原理失效轴（面向全栈工程师的平实解析）

全仓任何模块在编写验证详设或盲测代码时，都必须按以下五条正交轴逐一追问并推导测试用例（既统一收编 `Iter-2A` 实战盲区，又直接前瞻推导出 `Iter-2B` 大模型与仿真器自身压测）：

1. **轴 1 · 局部语义与协议正确性轴**：
   - **核心物理含义**：回答“单条指令、单个算子或单笔总线事务在功能与协议上算得对不对、报错准不准”。本轴直接承接 §4.1 维度 1 / 3 / 4 / 5 / 6（包括 `FP64/Fraction` 破同源共错 `0-ULP`、奇偶尾块 `act_zp / q_min`、`64 B 0xDE` 哨兵、跨 `K0` 零重编一致、`6/6` 硬件异常与两阶段排空软复位双端实测、AXI4 8 规则断言与 `X-Prop` / 互质 `CDC`），此处不重复抄写。
2. **轴 2 · 有限物理资源的三段容量拐点轴（`<0.5R / 1.0R / >1.2R`）**：
   - **通俗机理**：硬件与系统里每一项存储或槽位资源 $R$ 都有硬天花板。如果测试只停留在 `<0.5R` 的宽松区间，切片、换出与缩块分支永远不会执行。因此必须显式列出模块依赖的全部有限资源 $R$，强制打透**正常驻留态（`<0.5R`）→ 临界满载态（`1.0R`）→ 溢出/切条带/满载换出态（`>1.2R`）**三段拐点；
   - **收编 `Iter-2A` 与前瞻 `Iter-2B`**：在 `Iter-2A` 视觉中，本轴统一覆盖三类实战盲区——① **多条带 Halo DDR 复用**（`3×3` 卷积切片后 Strip 1 仍须读取 Strip 0 底部边界像素 Halo，若融合激活过早复用覆盖 Strip 0 的 DDR 槽位，Strip 1 就会读坏像素，须测 `>= 3` 条带边界 `0-ULP`）；② **`>8 LUT` 满载换出**（`LUT_SRAM` 仅 `8` 组 Bank = `2 KB`，`YOLOv8s` 含 `58` 个 `SiLU`，须构造 `> 8` 张不同查表强制触发换出与 `WAIT_EVENT` 同步检验）；③ **单 Bank Group 触顶**（L1 分为 `4 × 64 KB` = `2,048` 行/BG，`10×10×128` SPPF 与 `7×7×512` GAP 超出单 BG 上限，须验证微核自动缩块零越界）。顺着同一条轴，可直接前瞻推导出 `Iter-2B` LLM 的 **`KV-Cache` 满载换页、`InstBuf` 跨页装载与 `CMA` 缓冲池满载回收**压测。
3. **轴 3 · 规模缩放、算法复杂度与长时域数值悬崖轴（Scale & Horizon Axis）**：
   - **通俗机理**：很多缺陷在小尺度（百条指令、万拍仿真）下完全隐身，一到生产量级（`10^5–10^6` 条指令、`10^7–10^8` 拍）就会爆发。每个模块必须显式列出全部规模变量（指令数 $N_{\text{insn}}$、仿真总周期 $T_{\text{cyc}}$、计算图节点数 $V$、特征图分辨率或序列长度），并在真实生产量级上强制校验三项不变量；
   - **三项强制不变量（含 `1.4 CA / 4.1 PV` 自身压测）**：① **无 $O(N^2)$ 复杂度退化**（编译器调度、静态门禁与仿真队列保持准线性耗时）；② **无硬编码常量步数上限误杀**（杜绝类似 `static_gate` 以 `200K` 固定上限误杀合法 `YOLOv8n-640` 的缺陷，门限须与规模自适应挂钩）；③ **无长时域浮点/整型数值崩塌**（强制将 **`1.4 CA Model` 与 `4.1 PV Model` 千万拍级长时域压测**纳入本轴，拦截高周期下 `float64` 时间戳 `ulp(t)` 反超固定 `eps` 引发死循环或整型计数器高位溢出）。
4. **轴 4 · 正交状态空间笛卡尔交叉矩阵轴（反“对角线惯性”）**：
   - **通俗机理**：测试极易落入“对角线惯性”——数据在 L1 只测 L1 拷贝、数据在 DDR 只测 DDR 拷贝、前端界面只在空闲态切一次模型。但真实运行充满“非对角”混合组合与并发迁移。凡模块存在 `>= 2` 个正交状态变量，必须展开笛卡尔交叉矩阵覆盖全部合法非对角组合与状态迁移边；
   - **全栈落点**：在算子与编译器侧，交叉覆盖 `{输入在 DDR / L1} × {搬运模式 A/B/C} × {输出写 DDR / L1 级联}`（含“输入在 DDR 且 `32 B` 通道对齐 → L1 拷贝模式 → 直接级联送入 `MXU`”，且 L1 级联遍历 `PPU / VEC / TMA_ST` 全部上游写者）；在交互交付前端与 Runtime 侧，交叉覆盖 `{模型切换} × {图片或提示词切换} × {推理进行中}` 并发迁移边，杜绝状态撕裂与竞态残留。
5. **轴 5 · 跨模块集合闭合、暴露面 100% 与性能物理归因轴**：
   - **通俗机理**：单个模块各自绿灯，既不保证上下游接口严丝合缝，也不保证交付给用户的全部选项都跑得通，更不代表硬件效率健康。本轴用三道闭合守住系统终验；
   - **三道强制闭合**：① **跨模块集合闭合断言**（前端 `Partitioner ⊆` 后端 `Tiler`、编译需求 `ReqCap ⊆` 目标硬件能力 `HwCap`，零接缝崩溃）；② **真实预训练模型全暴露面 100% 实跑门禁**（每个核心迭代结项前，须以真实开源预训练权重与真实用户输入，对交付面暴露的**全部档位**——如 `Iter-2A` 视觉全部 `4` 档模型/分辨率与 `Iter-2B` LLM 全暴露档位——100% 走通 `.onnx → npuc → .npub → libnpu_runtime(C) → PV/RTL`，绝不漏测后两档）；③ **实测 MFU / 带宽物理瓶颈归因反查**（测试不止步于功能 `PASS`，而是借 `CA Model` 与硬件 PMU 把低 MFU 拆解到物理根因——例如实测定位 `TMA_LOAD_IM2COL` 百万级短读 Burst 引发的 AXI 延迟墙，把验证变成驱动下一轮架构优化的量化探针）。

#### 2. 五条正交失效轴跨代际递归推导总表

下游 `4.1–4.4` 与 `1.4` 在起草任何新模块或新代际的测试详设时，须直接按表 4-4 逐轴递归推演完整测试矩阵：

**表 4-4：五条正交失效轴跨代际递归推导总表**

| 失效轴 | 核心第一性原理追问 | `Iter-2A` 视觉落点 | `Iter-2B` LLM 前瞻推导 | 归属责任席位 |
| :--- | :--- | :--- | :--- | :---: |
| **轴 1 · 局部语义与协议** | 单算子/单指令/单事务是否 `0-ULP` 且异常精确？ | `TMA_IM2COL/RESIZE/LUT`、`act_zp/q_min`、6 异常双端实测 | `W4A8` 反量化、`FP16/BF16` 64 段 `SFU`、`Softmax/RMSNorm` | `4.1 / 4.2 / 4.3` |
| **轴 2 · 有限资源三段拐点** | 资源 $R$ 在 `<0.5R / 1.0R / >1.2R` 换出/切分是否无损？ | `>=3` 条带 Halo DDR 复用、`>8 LUT` 换出、SPPF/GAP 触顶缩块 | `KV-Cache` 满载换页、`InstBuf` 跨页装载、`CMA` 缓冲满载 | `4.1 / 4.2 / 4.3 / 4.4` |
| **轴 3 · 规模与长时域悬崖** | 生产量级下有无 $O(N^2)$、硬上限误杀或高拍精度崩塌？ | `YOLOv8n-640` 破 `200K` 步门禁、`CA/PV` 跨 `2^24` 拍压测 | 长上下文 `4K–32K` 编译耗时、Decode 千万拍 `CA/PV` 数值稳态 | `1.4 / 4.1 / 4.3` |
| **轴 4 · 正交状态笛卡尔矩阵** | 多状态变量的非对角组合与并发迁移边是否全覆盖？ | `{DDR/L1}×{Mode A/B/C}×{PPU/VEC/TMA_ST}`、前端并发切模切图 | `{Prefill/Decode}×{W4A8/FP16}×{KV命中/换页}`、流式打断恢复 | `4.2 / 4.3 / 4.4` |
| **轴 5 · 集合闭合与瓶颈归因** | 接口是否闭合、暴露面是否 100% 实跑、低 MFU 根因何在？ | `Partitioner⊆Tiler`、视觉 4 档全跑、`IM2COL` 短读延迟墙归因 | `ReqCap⊆HwCap`、Qwen2.5 全档实跑、Decode DDR 带宽墙归因 | `1.4 / 4.3 / 4.4` |

**本节结论（What we commit）**：

1. 全仓验证方法论正式从“事后 Bug 经验补丁清单”升级为“五条正交第一性原理失效轴”递归推导框架，覆盖 RTL、`1.4 CA Model`、`4.1 PV Model`、算子库、编译器、Host Runtime 与交互交付物。
2. 明确将 `1.4 CA Model` 与 `4.1 PV Model` 的生产级长时域压测（防 `float64` sub-ULP 死循环与整型溢出）及编译器自适应规模门禁纳入轴 3 常驻校验。
3. 强制锁定跨模块集合闭合（`Partitioner ⊆ Tiler`、`ReqCap ⊆ HwCap`）与迭代结项**真实预训练模型全暴露档位 100% 实跑门禁**（`Iter-2A` 视觉全 4 档、`Iter-2B` LLM 全暴露档位），并要求输出实测 MFU / 带宽物理瓶颈归因报告。
4. `4.1–4.4` 与 `1.4` 在所有新增及迭代详设中须按表 4-4 逐轴展开用例，并经 `--check-tc-tables` 强制双向锁表。

---

## 5. 非功能专项验证、全周期双阶门禁与回归节奏

### 5.1 五大非功能专项验证机理（根治“仿真过、上板/流片爆”）

常规功能测试只能验证“理想同步世界里的逻辑自洽”，要让 RTL 与软件栈真正跨越向 FPGA 实板与 ASIC 流片的物理鸿沟，必须持续运行五大非功能专项验证：

1. **多 Seed 四态未知态穿透专项（`X-Prop`）**：因 3 级 `mac_pe` 数据通路不接异步复位且 `303 KB` 片上 SRAM 无全阵列清零复位，Verilator 默认二态归零会掩盖控制面门控漏网问题。测试平台强制以多组随机初值种子（Verilator `--x-initial unique` + Vivado `xsim` 四态抽查）对寄存器和未写 SRAM 注入随机初值，确认复位释放后 `valid / wstrb / irq_out / m_axi_*` 全程零 `X/Z` 泄露、计算输出与理想初值 `0-ULP` 一致。
2. **互质异步双时钟域专项（`ASYNC_AXI_CDC = 1`）**：核内 `clk_core` 与总线 `clk_axi` 经 10 通道格雷码异步 FIFO 隔离。若仅测 `2:1` 或 `4:1` 等整数倍频比，读写指针相位会锁死在少数固定偏移上，掩盖亚稳态与满/空临界翻转缺陷。专项回归在 `4.1` L1 UT 中强制锁定**双向互质频比（`100 : 173` 与 `173 : 100`）**，并在高主频场景扩展覆盖 `1000 : 333 MHz`、`137 : 250 MHz` 叠加双端突发背压，同步要求 Vivado `report_cdc` 0 严重告警且 XDC `set_max_delay -datapath_only` 严禁使用 `-quiet` 静默掩盖。
3. **AXI4 极端反压与内联 8 规则协议压力专项**：在 `npu_sim_bridge` 虚拟 DDR 侧随机拉低 `ARREADY / RVALID / AWREADY / WREADY / BVALID`（覆盖单拍毛刺、百拍长阻塞与跨 `4 KB` 页界非对齐突发），同时每拍运行内联 8 规则 `Axi4ProtocolChecker`（与 [4.1 HW DV 详设](../verif/docs/4.1_hw_dv_lld.md) 表 2-2 逐条对齐）：
   - **地址与突发合规（`P1–P6`）**：① `P1_4KB_BOUNDARY`（不跨 `4 KB` 页界）；② `P2_VALID_STABLE`（反压下 `VALID` 与载荷零变化）；③ `P3_WLAST_EXACT`（`WLAST` 精确落于 `AWLEN + 1` 拍）；④ `P4_RESP_READY_STABLE`（无孤儿响应与超限先行 `W` 拍）；⑤ `P5_ALIGNED_SIZE`（突发字节宽不超总线宽）；⑥ `P6_ADDR48_RANGE`（`INCR` 且高 16 位地址归零）；
   - **排空归零与边界守护（`P7–P8` + SCB）**：⑦ `P7_DRAIN_ON_HALT`（`ALL_DONE` 时读写在途均归零）；⑧ `P8_DRAIN_ON_FAULT`（故障或软复位归 `IDLE` 时读写在途均归零）；同时由 SCB 与 `4.1` L1 UT 守住 `WSTRB` 首尾哨兵、`TMA_ST` 收齐 `BRESP` 再报空闲及多拍 `SLVERR` 丢弃抽干恒持 `RREADY = 1`。
4. **主机内存安全与 ARM64 双向脏 Cache 毒化专项**：C Runtime 全部回归强制开启 `-fsanitize=address,undefined`（ASan + UBSan）消灭缓冲区越界与未定义行为；在 `4.4` 专项中人为向输入与输出 DMA 缓冲区的宿主 Cache 行注入脏数据，验证发车前遗漏 `DC CVAC + dsb sy` 或回读前遗漏 `DC CIVAC + dsb sy`（严禁 EL0 执行 `DC IVAC`）必然立即触发比对报错，从而正向证明实板 Cache 一致性屏障有效。
5. **可综合性、片上存储宏零退化与 MFU 防退化专项**：每次 RTL 或编译器大改后，联动 Yosys 0.71 审计确认全网表 **`0 $_DLATCH`**、**`0` 条 `Replacing memory ... with list of registers`** 告警与 `ltp -noff ≤ 120`；其中 **`Phase 2A-1` 已实测闭环 `28` 块 `$mem_v2`（`297 KB`，含 8 块 `4 KB IBUF_A` 斜向交错同步宏）、`~1,618.9 kGE` 与 `npu_top ltp = 120`**；`Phase 2A-2` 首次落盘 `4 KB` `$mem_v2` `LUT_SRAM` 后须同步审计零退化与 KV260 `0 BRAM36`（分布式 `~600 LUTM`），并经 `scripts/eval_kernel.py` 持续守住整网 `MFU >= 55%` 防退化红线。

### 5.2 全周期双阶签核门禁矩阵（`G1..G4`）

为秉持实事求是的工程签核纪律，全周期门禁严格区分 **开源与 FPGA 实测闭环（`G2-Sim / G2-Board / G3-RTL / G4`）** 与 **商业代工厂流片后端签核（`G3-Tapeout`）**，杜绝在未接入商业 PDK 时虚报流片级时序或功耗结论：

**表 5-1：全周期验证与签核门禁矩阵（`G1..G4`）**

| 门禁 | 触发里程碑 | 强制量化准出条件 | 当前状态 |
| :---: | :--- | :--- | :---: |
| **`G1`** | Iter-0 冻结 | 39 条 ISA / `.jsonc` SSOT / 跨模块契约冻结，`5.1` 前置审验 0 P0/P1 | **已闭环** |
| **`G2-Sim`** | Iter-1 仿真闭环 | `run_all_tests.py` `0 FAIL / 0 SKIP`（`232/232`）、19/19 活性 ISA + 6/6 异常双端 `PV == RTL`、Verilator 三维覆盖率上墙、Yosys `0 $_DLATCH / 0 Replacing memory`、`CA vs. RTL < 15%`（实测均值 `3.08%`） | **已闭环** |
| **`Phase 2A-1`** | 全流水与契约闭环 | `run_all_tests.py` **`243/243 PASS`（`0 FAIL / 0 SKIP / 0` AXI 违例）**、`mlp_64x192x192 = 6,346 cyc < 6,500`、24 点 **`CA MAE 0.60% / Max 3.73%`**、4T Yosys **`~1,618.9 kGE` / `28×$mem_v2 (297 KB)` / `npu_top ltp = 120` / `0 $_DLATCH`** | **已闭环** |
| **`Phase 2A-2`** | 视觉 CNN 与寻优闭环 | 5 条视觉指令与 `PPU_STORE (UINT8 / FP16=0x8)` 跨 `PHYS_K0 = 8/4/2` `0-ULP` + `0` AXI 违例；`OPT-EVAL-AI-LOOP` 裁判机防投毒与指纹失效；`ResNet-18` Top-1 掉点 `< 0.5%`（余弦 `>= 0.995`）；`YOLOv8s INT8` 主干 `100%` NPU 零中途回退、`mAP` 掉点 `< 1.0%`（P3–P5 余弦 `>= 0.990`）；热点层 `MFU >= 55%`、`CA` 单点 `<= 10%` / 均值 `<= 5%` | **Wave 2 维度已冻结** |
| **`G2-Board`** | Iter-1 实板核销 | KV260 `PHYS_K0=2 @ 100 MHz` 实测 `/dev/uio0` 硬中断、CMA 48-bit 与 ARM64 Cache 刷洗，`LinuxUioBackend == PVBackend` 逐字节 `0-ULP` | 待购板异步核销 |
| **`G3-RTL`** | **Iter-2B 开源闭环签核** | Verilator **Line `≥ 95%` / Branch `≥ 90%` / Toggle `≥ 90%` / FSM `100%`**；多 Seed `--x-initial unique` 0 污染；`ASYNC_AXI_CDC=1` 互质双时钟 + 内联 8 规则 `Axi4ProtocolChecker` 0 违例；Yosys `0 $_DLATCH / ltp ≤ 120`；YOLOv8s mAP `< 1%`、Qwen2.5 PPL `< 0.3`；KV260 Vivado `WNS ≥ 0` 4 项物理断言与实板 `0-ULP` | 迭代演进中 |
| **`G3-Tapeout`** | **商业 ASIC 流片后端签核** | *(接入 Foundry PDK 与商业 EDA 后执行)* DC/Genus + PrimeTime MMMC STA（含 Recovery/Removal）、UPF 多电源域隔离、DFT Scan/MBIST、SDF Min/Max 真四态 GLS 与 100% RTL-to-Netlist LEC | 商业后端预留 |
| **`G4`** | Iter-3A 终验 | KV260 `PHYS_K0=4 @ 150–200 MHz` `WNS ≥ 0, TNS = 0`、视觉 + LLM 双模态实板与仿真逐字节 `0-ULP` | 规划中 |

设立“双阶门禁”的工程边界在于防止进度耦合拖垮硅前闭环与避免脱离物理前提的虚报签核。一方面，将 `Iter-1` 拆分为 `G2-Sim`（本地开源全仿真与综合闭环）与 `G2-Board`（KV260 实板 UIO/CMA/Cache 核销），使芯片与软件团队在硬件板卡尚未到货前即可在仿真阶段 100% 锁定 19 条活性 ISA、6 类硬件异常与 `CA vs. RTL` 均值 `3.08%` 精度，待实板到位后再异步核销真实中断与 ARM64 缓存一致性；另一方面，将流片级签核严格切分为 `G3-RTL` 与 `G3-Tapeout`——开源工具链（Verilator + Yosys + Vivado ML Standard）可以扎实闭环覆盖率、四态 X-Prop、互质 CDC、存储宏推断与 FPGA 时序收敛（`G3-RTL`），但标准单元工艺角签核（MMMC STA）、多电源域隔离（UPF）、可测性扫描链（DFT/MBIST）以及带真实线载延时的 SDF 门级后仿高度依赖代工厂 PDK 与商业后端工具，因此明确锁定为 `G3-Tapeout` 独立准出门禁。

### 5.3 自助回归命令入口与三级自动化回归节奏

全仓面向研发与集成者提供统一的零配置自助回归与门禁命令，无需手工拼装仿真参数：

```bash
# 1. 全仓一键功能与独立盲测回归（PR 级准入门禁）
python3 scripts/run_all_tests.py

# 2. 单命令算子微核评测闭环（PV 0-ULP + CA 周期 + Roofline MFU 剖析）
python3 scripts/eval_kernel.py --help

# 3. 设计文档、配图与 12 份详设测试用例表 1:1 双向锁表审计
python3 scripts/audit_svgs.py
python3 scripts/check_workflow.py --all-llds --check-headers --check-tc-tables
```

全周期自动化回归按算力成本与发现缺陷的响应速度划分为**三级节奏**：

1. **PR 快测（分钟级 · 每次提交强制拦截）**：执行 `python3 scripts/run_all_tests.py`、Verilator `-Wall` 零警告检查、Yosys 锁存器与存储宏快检，以及文档/配图/用例双向锁表门禁，确保主干零破损；
2. **Nightly 压力回归（小时级 · 每日夜间自动执行）**：拉满万级 Seed L2 四模板 ISG 随机压力、多 Seed `--x-initial unique` X-Prop、互质频比 `ASYNC_AXI_CDC=1` 长跑、随机合法 DAG 编译器 Fuzz 差分验证与全量覆盖率合并趋势上墙；
3. **Milestone 里程碑终验（发布与 Gate 签核前执行）**：拉通整网视觉（YOLOv8s）与大模型（Qwen2.5-0.5B/3B）C++17 Verilator Harness 全量精度/MFU 核算、Vivado 物理出流 4 项硬断言检查，以及 KV260 实板双模态 `0-ULP` 长稳烤机。
