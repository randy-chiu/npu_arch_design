# Edge-AI NPU 团队角色工作手册索引（Role Playbooks）

本目录沉淀本项目全仓统一编制的 **20 个物理执行席位（Iter-2B 起 `3.1` 拆为 `3.1a/3.1b` 扩至 21 席：1 名 PM + 架构 4 席 + 芯片 5 席 [`2.1a/b/c, 2.2, 2.3`] + 软件 5 席 [`3.1, 3.2a/b/c, 3.3`] + 测试 4 席 [`4.1–4.4`] + 1 名独立红队 `5.1`）** 对应的 **18 份角色工作手册（Role Playbooks）**（`2.1a/b/c` 三并行子席共用 1 份 `2.1` 手册，其余各席位 1 席对应 1 份专属手册）。跨模块通用工程方法论统一收敛在 **6 大仓库级 Skill**（`.agents/skills/`：`npu-pm-governance` v2.7、`npu-design-doc` v3.9、`npu-hw-rtl-physical` v2.9、`npu-arch-ppa-model` v3.1、`npu-sw-stack` v3.2、`npu-verif-redteam-qa` v4.5），角色手册仅定义各席位权责边界与分阶段输入路由，具体架构参数统一以 L1/L2 设计文档与 `arch/configs/*.jsonc` 为准。

> **全仓四波次正向推进序与分层主笔铁律**：
> - **Wave 1–2 · L1 领域总设与 L2 子系统总设/跨模块接口统一由领域架构师唯一主笔先行定稿**（由 `scripts/check_workflow.py` `L1_L2_ARCHITECT_OWNERS` 硬拦截）：架构与 ISA 归 `1.2`，算法演进归 `1.1`（Wave 1）；芯片与核内 `p1_mas_pinlist.md` 归 `2.2`，软件总设与 `3.2_compiler_overview_lld.md` 归 `1.3`（横向对齐硬件跨模块契约），测试总设归 `4.1`，FPGA 总指南归 `2.3`（Wave 2）；
> - **Wave 3–4 · L3 单模块详细设计（零既有包袱求整网有效算力最优）与代码实现由各模块研发/验证席位主笔**，设计文档与模块代码均必经所属领域架构师与直接下游席位独立评审；
> - 日常迭代中 **`1.1 + 1.2 + 1.3` 可合署为“架构契约联席”**，**`3.2b + 3.2c` 可由同一编译器后端 Agent 贯通执行**（同次共同执笔搭档在组内审核时自动回避）。

## 零、 项目管理（1 席 · 1 份手册）

| 席位 | 角色名称 | 手册路径 | 核心产出 |
| :---: | :--- | :--- | :--- |
| **0.1** | 项目经理（PM · 主调度 Agent） | [0.1_project_manager.md](pm/0.1_project_manager.md) | 权限硬隔离与自包含派工、动静分离活看板与工程台账、三道防线调度、**交付前冷启动读者实质通读核验**、六类过程动态协调 |

## 一、 架构团队（4 席 · 4 份手册 · 日常 `1.1+1.2+1.3` 合署为“架构契约联席”）

| 席位 | 角色名称 | 手册路径 | 核心产出与代码/文档目录 |
| :---: | :--- | :--- | :--- |
| **1.1** | AI 算法分析师 | [1.1_ai_algo_analyst.md](arch/1.1_ai_algo_analyst.md) | L1 `algo_to_arch_optimization.md` 唯一主笔、主流算法 PPA 瓶颈预判与量化掉点红线 |
| **1.2** | 芯片微架构 & ISA 架构师 | [1.2_chip_uarch_isa_architect.md](arch/1.2_chip_uarch_isa_architect.md) | L1 架构/微架构/参数化规格与 L2 `npu_isa_v1.md` 唯一主笔、`arch/configs/` 硬件 SSOT、芯片 L3 架构评审 |
| **1.3** | 软件与编译器架构师 | [1.3_sw_compiler_architect.md](arch/1.3_sw_compiler_architect.md) | L1 `software_design_master.md` 与 L2 `3.2_compiler_overview_lld.md`（含 `npuc` CLI）唯一主笔、`sw/compiler/ir/` 与 `sw/runtime/include/` 契约唯一所有权、软件 L3 架构评审 |
| **1.4** | PPA 量化守护者 | [1.4_ppa_guardian.md](arch/1.4_ppa_guardian.md) | L3 `p1_ca_model_lld.md`（含 `ca_model.cli` 指南）主笔、Roofline 计算器、`hw_cost_primitives.py` 与 `CA vs. RTL` 校准 |

## 二、 芯片团队（5 席 · 3 份手册）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **2.1a/b/c** | 核内 7 模块 RTL 工程师（3 并行子席共用 1 份手册） | [2.1_rtl_module_designer.md](chip/2.1_rtl_module_designer.md) | L3 `2.1a/b/c_*_lld.md` 主笔与核内可综合 RTL（`rtl/`），反向会签 `chip_design_master.md` 与 `p1_mas_pinlist.md` |
| **2.2** | SoC 集成 & ASIC PPA 架构师 | [2.2_soc_asic_ppa_engineer.md](chip/2.2_soc_asic_ppa_engineer.md) | L1 `chip_design_master.md`、L2 `p1_mas_pinlist.md` 与 L3 `2.2_*_lld.md`（含客户 SoC IP 集成指南）唯一主笔、`rtl/soc_top/` 与 `rtl/common/`、标准单元综合与 PPA 评估报告、芯片 L3 架构评审 |
| **2.3** | FPGA 物理实现与上板工程师 | [2.3_fpga_bringup_engineer.md](chip/2.3_fpga_bringup_engineer.md) | L1 `fpga_bringup.md` 与 L3 板级上板详设（含客户/FAE 手册）唯一主笔、目标 FPGA 物理折叠综合、时序约束与实板 Bring-up（`fpga/`） |

## 三、 软件团队（5 席，Iter-2B 起扩至 6 席 · 5 份手册 · 支持 `3.2b+3.2c` 后端合署）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **3.1** | NPU 算子库工程师（Iter-2B 起拆 `3.1a/3.1b`） | [3.1_npu_kernel_engineer.md](sw/3.1_npu_kernel_engineer.md) | L3 `p1_kernels_lld.md`（含自定义算子扩展指南）主笔、白盒算子契约实现、数据重排打包、可插拔微核策略池与实测代价缓存（`sw/kernels/`） |
| **3.2a** | 编译器前端与量化子 Agent | [3.2a_compiler_frontend_quant.md](sw/3.2a_compiler_frontend_quant.md) | L3 `3.2a_frontend_quant_lld.md` 主笔、模型导入、无环异构子图切分、声明式/宏模式融合与定点量化（`sw/compiler/frontend/` & `midend/`） |
| **3.2b** | 编译器调度与 L1 规划子 Agent | [3.2b_compiler_scheduler_l1.md](sw/3.2b_compiler_scheduler_l1.md) | L3 `3.2b_scheduler_l1_lld.md` 主笔、图级跨层驻留规划、片上弹性时空存储分配与双缓冲、循环/地址生成展开与策略择优（`sw/compiler/backend/` 前段） |
| **3.2c** | 编译器代码生成与打包子 Agent | [3.2c_compiler_codegen_npub.md](sw/3.2c_compiler_codegen_npub.md) | L3 `3.2c_codegen_npub_lld.md`（唯一维护二进制容器头部逐字节布局表）主笔、跨段同步缝合、离线静态并发安全证明、配置寄存器优化、SSOT 编码与 CLI 实现（`sw/compiler/backend/` 后段） |
| **3.3** | Host CPU 侧软件工程师 | [3.3_host_runtime_driver_engineer.md](sw/3.3_host_runtime_driver_engineer.md) | L3 `p1_runtime_hal_lld.md`（含板端 C/C++ SDK 与验机指南）主笔、跨后端抽象原语实现、零信任容器加载器与嵌入式 DMA/Cache/UIO 同步（`sw/runtime/` 除 `include/`） |

## 四、 测试团队（4 席 · 4 份手册）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **4.1** | 芯片验证工程师（HW DV） | [4.1_hw_dv_engineer.md](qa/4.1_hw_dv_engineer.md) | L1 `test_design_master.md`、L3 `p1_pv_model_lld.md` 与 `4.1_hw_dv_lld.md` 主笔、独立 `PV Model`、C++17 Verilator L1 UT / L2 ISG、`npu_sim_bridge` 与覆盖率计分卡 |
| **4.2** | NPU 算子测试工程师（Kernel QA） | [4.2_kernel_qa_engineer.md](qa/4.2_kernel_qa_engineer.md) | L3 `4.2_kernel_qa_lld.md` 主笔、单命令自动评测 `scripts/eval_kernel.py` 与独立 `FP64 / Fraction` 交叉校验（`verif/kernel_qa/`） |
| **4.3** | 编译器测试工程师（Compiler QA） | [4.3_compiler_qa_engineer.md](qa/4.3_compiler_qa_engineer.md) | L3 `4.3_compiler_qa_lld.md` 主笔、图融合等价性、量化红线、全异常面负面注入、调度最优性与随机图差分盲测（`verif/compiler_qa/`） |
| **4.4** | 驱动与系统测试工程师（Sys & E2E QA） | [4.4_sys_e2e_qa_engineer.md](qa/4.4_sys_e2e_qa_engineer.md) | L3 `4.4_sys_e2e_qa_lld.md` 主笔、DMA/Cache/软复位鲁棒性、磁盘模型 → 编译器 CLI → C Runtime 多后端逐比特一致终验（`verif/e2e/`） |

## 五、 独立红队与全局架构审计（1 席 · 1 份手册）

| 席位 | 角色名称 | 手册路径 | 核心产出 |
| :---: | :--- | :--- | :--- |
| **5.1** | 独立对抗审查 Agent（Red-Team） | [5.1_adversarial_reviewer.md](red_team/5.1_adversarial_reviewer.md) | 关键闸门全仓只读审查（Step 0 零源码盲读与物理因果链推演 + 分波次单向因果核查、跨栈反例与规则反思），输出 `PASS / REVISE / BLOCK` |

> **全员通用工程约束与三道质量防线**：统一以 [AGENTS.md（v3.12）](../AGENTS.md)、[.agents/skills/npu-design-doc/SKILL.md（v3.9）](../.agents/skills/npu-design-doc/SKILL.md) 与 [.agents/skills/npu-verif-redteam-qa/SKILL.md（v4.5）](../.agents/skills/npu-verif-redteam-qa/SKILL.md) 为唯一真源（本索引不重复抄写）。
