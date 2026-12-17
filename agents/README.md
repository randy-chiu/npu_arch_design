# Edge-AI NPU 团队角色工作手册索引（Role Playbooks）

本目录沉淀了本项目 **全部 24 个并发 Agent 席位（1 PM + 22 席研发 + 1 名红队）** 对应的 **18 份岗位级可执行工作手册（Role Playbooks）**。注意区分两本账：**岗位手册数（18 份）** vs **实际并发席位数（24 席）**——芯片 `2.1` RTL 手册由 7 个同构子模块 RTL Agent 共用，其余岗位 1 席对应 1 份专属手册（含 `0.1 PM` 及拆分后的编译器 `3.2a / 3.2b / 3.2c`）。

## 零、 项目管理（1 席 · 1 份手册 · 归属 `docs/project_plan.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出 |
| :---: | :--- | :--- | :--- |
| **0.1** | 项目经理（PM · 主调度 Agent） | [0.1_project_manager.md](pm/0.1_project_manager.md) | 跨团队派工（双读强制注入）与依赖协调、五问验收门禁、每轮量化复盘（一图还原 + 问题剖析 + 团队对比）与复盘倒逼 `agents/` 手册迭代 |

## 一、 架构团队（4 席 · 4 份手册 · 归属 `docs/architecture_rationale_4t_20t.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与代码/文档目录 |
| :---: | :--- | :--- | :--- |
| **1.1** | AI 算法分析师 | [1.1_ai_algo_analyst.md](arch/1.1_ai_algo_analyst.md) | 行业主流算法持续跟踪、客户视角 PPA 瓶颈预分析、量化红线、`algo_to_arch_optimization.md` |
| **1.2** | 芯片微架构 & ISA 架构师 | [1.2_chip_uarch_isa_architect.md](arch/1.2_chip_uarch_isa_architect.md) | 4T/20T 架构、39 条 `ISA v1.0`、`arch/configs/` 硬件 `SSOT`、芯片规格输出总表、友商芯片持续竞分 |
| **1.3** | 软件与编译器架构师 | [1.3_sw_compiler_architect.md](arch/1.3_sw_compiler_architect.md) | `.npub`/IR/`TileSpec`/`NpuHal`/Runtime C API 契约冻结、编译器与推理生态持续竞分 |
| **1.4** | PPA 量化守护者 | [1.4_ppa_guardian.md](arch/1.4_ppa_guardian.md) | Roofline 推导、`Iter-0` PPA 预算、独立 `CA Model`（`verif/ca_model/`）、跨迭代差距复盘与 `G1.5 ECO` 门禁 |

## 二、 芯片团队（9 席 · 3 份手册 · 归属 `docs/chip_design_master.md` & `docs/fpga_bringup.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **2.1** | 七模块并行 RTL 工程师（**7 席共用 1 份手册**） | [2.1_rtl_module_designer.md](chip/2.1_rtl_module_designer.md) | 7 大模块 Level 2 MAS Pinlist 与可综合 RTL（`rtl/global_csu..l1_xbar/`） |
| **2.2** | SoC 集成 & ASIC PPA 综合工程师（1 席） | [2.2_soc_asic_ppa_engineer.md](chip/2.2_soc_asic_ppa_engineer.md) | `rtl/soc_top/` 集成、CDC/Lint、4T 满血 Yosys ASIC PPA 综合（`ppa/`）与 20T 集群扩展 |
| **2.3** | FPGA 物理实现与上板工程师（1 席） | [2.3_fpga_bringup_engineer.md](chip/2.3_fpga_bringup_engineer.md) | Kria KV260 `PHYS_K0=2/4` 折叠综合/时序收敛（WNS≥0）与实板 Bring-up（`fpga/kv260/`） |

## 三、 软件团队（5 席 · 5 份手册 · 归属 `docs/software_design_master.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **3.1** | NPU 算子库工程师（1 席） | [3.1_npu_kernel_engineer.md](sw/3.1_npu_kernel_engineer.md) | 基于 `TileSpec` 的高性能 Micro-Kernel 符号化模板库（`sw/kernels/`） |
| **3.2a** | 编译器前端与量化子 Agent（1 席） | [3.2a_compiler_frontend_quant.md](sw/3.2a_compiler_frontend_quant.md) | Pass 1–2：ONNX/LLM 导入、Union-Find 无环切分、融合与量化（`sw/compiler/frontend/` & `midend/`） |
| **3.2b** | 编译器调度与 L1 规划子 Agent（1 席） | [3.2b_compiler_scheduler_l1.md](sw/3.2b_compiler_scheduler_l1.md) | Pass 3–4：Roofline 代价模型、Tiling/Cascading、分形打包、L1 Arena 与 Loop/AGU（`sw/compiler/backend/` 前段） |
| **3.2c** | 编译器代码生成与打包子 Agent（1 席） | [3.2c_compiler_codegen_npub.md](sw/3.2c_compiler_codegen_npub.md) | Pass 5–6：5 管道同步/死锁校验、CSR 优化、SSOT 编码与 `.npub` 打包（`sw/compiler/backend/` 后段 & `ir/`） |
| **3.3** | Host CPU 侧软件工程师（1 席） | [3.3_host_runtime_driver_engineer.md](sw/3.3_host_runtime_driver_engineer.md) | Job-Level `NpuHal` 三后端（无 QEMU）、Runtime、推理框架薄适配与 DRM 演进（`sw/runtime/`） |

## 四、 测试团队（4 席 · 归属 `docs/test_design_master.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **4.1** | 芯片验证工程师（HW DV） | [4.1_hw_dv_engineer.md](qa/4.1_hw_dv_engineer.md) | 独立 `PV Model`（`verif/pv_model/`）、L1 7 模块 UT（`verif/ut/`）、L2 ISG+SCB（`verif/core_isg/`）、`xsim` 四态与 `SimBackend` |
| **4.2** | NPU 算子测试工程师（Kernel QA） | [4.2_kernel_qa_engineer.md](qa/4.2_kernel_qa_engineer.md) | 单算子边界压测与独立 PyTorch/NumPy FP64 交叉校验（`verif/kernel_qa/`） |
| **4.3** | 编译器测试工程师（Compiler QA） | [4.3_compiler_qa_engineer.md](qa/4.3_compiler_qa_engineer.md) | 图融合等价性、量化掉点红线、静态门禁负面注入与汇编往返（`verif/compiler_qa/`） |
| **4.4** | 驱动与系统测试工程师（Sys & E2E QA） | [4.4_sys_e2e_qa_engineer.md](qa/4.4_sys_e2e_qa_engineer.md) | 48-bit DMA/Cache/软复位测试、统一 Test Bundle 与三端 Bit-Exact 验收（`verif/e2e/`） |

## 五、 独立红队（1 名）

| 席位 | 角色名称 | 手册路径 | 核心产出 |
| :---: | :--- | :--- | :--- |
| **5.1** | 独立对抗审查 Agent（Red-Team） | [5.1_adversarial_reviewer.md](red_team/5.1_adversarial_reviewer.md) | 关键设计冻结、协议变更与迭代准出前的无偏见红队压力审查报告（`PASS / REVISE / BLOCK`） |

## 六、 全员通用设计铁律与复盘驱动迭代机制

1. **详设前置竞分与逐点第一性原理推导铁律（Why-before-How，强制适用于全部研发/设计团队）**：
   - 任何模块（架构、芯片 RTL 子模块、算子库、编译器各段、Host Runtime/HAL、验证框架）编写详细设计时，**严禁一上来只堆自己的实现方案，也严禁只做宏观竞分后直接甩出最终规格表/参数**；
   - 必须在详细设计前单列 **“业界主流方案竞分与第一性原理取舍（Why before How）”**，并且对每一个核心尺寸、容量、位宽、管道拆分与协议拍板，都要写清 **“备选方案有哪些 → 算清字节/带宽/面积/延迟硬账 → 为何淘汰其余方案、拍板当前方案”** 的完整推导链，以及未来演进的抓手在哪里。先立整体思路与硬算账，再落接口、数据结构与编码。
2. **复盘倒逼角色手册（Skill / Playbook）持续升级闭环**：
   - 每轮迭代（`Iter-0 ~ Iter-3B`）结束由 PM 主持量化复盘时，若某个团队/席位出现返工率偏高、红队一次过审率低、接口漏同步或边界漏测，**修订该席位对应的 `agents/<team>/<role>.md` 工作手册（补充必检项、禁止项或工作流步骤）是强制性的闭环改进对象之一**；
   - 改进后的手册必须在下一轮迭代开头由 PM 核销生效，确保团队工作方式随项目实战持续进化，而不是踩过的坑反复再踩。
