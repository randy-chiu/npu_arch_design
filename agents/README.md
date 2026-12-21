# Edge-AI NPU 团队角色工作手册索引（Role Playbooks）

本目录沉淀本项目 **全部 24 个并发 Agent 席位（1 名 PM + 22 席研发 [含 `2.1` 七模块 7 席按 `2.1a/b/c` 三组并行] + 1 名独立红队）** 对应的 **18 份岗位级可执行工作手册（Role Playbooks）**。全生命周期跨迭代工程规则统一收敛在 **5 大仓库级 Skill**（`.agents/skills/`：`npu-design-doc` v2.2、`npu-hw-rtl-physical` v2.1、`npu-arch-ppa-model` v2.1、`npu-sw-stack` v2.1、`npu-verif-redteam-qa` v3.0），与本目录角色手册联合生效。注意区分两本账：**岗位手册数（18 份）** vs **总并发席位数（24 席）**——芯片 `2.1` 七模块 7 席（逻辑划分为 `2.1a/b/c` 三个并行交付组）共用 1 份 `2.1` 手册，其余岗位 1 席对应 1 份专属手册（含 `0.1 PM` 及拆分后的编译器 `3.2a / 3.2b / 3.2c`）。

## 零、 项目管理（1 席 · 1 份手册 · 归属 `docs/project_plan.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出 |
| :---: | :--- | :--- | :--- |
| **0.1** | 项目经理（PM · 主调度 Agent） | [0.1_project_manager.md](pm/0.1_project_manager.md) | Worktree 派工与目录隔离管控、承接设计咨询并向人类升级裁决、两层审查调度、每轮量化复盘（含分模块 LOC 统计）与手册迭代 |

## 一、 架构团队（4 席 · 4 份手册 · 归属 `docs/architecture_rationale_4t_20t.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与代码/文档目录 |
| :---: | :--- | :--- | :--- |
| **1.1** | AI 算法分析师 | [1.1_ai_algo_analyst.md](arch/1.1_ai_algo_analyst.md) | 行业主流算法持续跟踪、客户视角 PPA 瓶颈预分析、量化红线、`algo_to_arch_optimization.md` |
| **1.2** | 芯片微架构 & ISA 架构师 | [1.2_chip_uarch_isa_architect.md](arch/1.2_chip_uarch_isa_architect.md) | 4T/20T 架构、39 条 `ISA v1.0`、`arch/configs/` 硬件 `SSOT`、芯片规格输出总表、友商芯片持续竞分 |
| **1.3** | 软件与编译器架构师 | [1.3_sw_compiler_architect.md](arch/1.3_sw_compiler_architect.md) | `.npub`/IR/`TensorBinding`/`TacticPool`/`NpuHal`/Runtime C API 契约冻结、编译器与推理生态持续竞分 |
| **1.4** | PPA 量化守护者 | [1.4_ppa_guardian.md](arch/1.4_ppa_guardian.md) | 理论 Roofline 计算器、共享硬件原语耗时库、独立 `CA Model`（`verif/ca_model/`）与 RTL 校准门限、跨迭代差距复盘 |

## 二、 芯片团队（9 席 · 3 份手册 · 归属 `docs/chip_design_master.md` & `docs/fpga_bringup.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **2.1** | 七模块并行 RTL 工程师（**7 席共用 1 份手册**） | [2.1_rtl_module_designer.md](chip/2.1_rtl_module_designer.md) | 7 大模块 Level 2 MAS Pinlist 与可综合 RTL（`rtl/global_csu..l1_xbar/`） |
| **2.2** | SoC 集成 & ASIC PPA 综合工程师（1 席） | [2.2_soc_asic_ppa_engineer.md](chip/2.2_soc_asic_ppa_engineer.md) | `rtl/soc_top/` 集成、CDC/Lint、完整 4T 配置 Yosys ASIC PPA 综合（`ppa/`）与 20T 集群扩展 |
| **2.3** | FPGA 物理实现与上板工程师（1 席） | [2.3_fpga_bringup_engineer.md](chip/2.3_fpga_bringup_engineer.md) | Kria KV260 `PHYS_K0=2/4` 折叠综合/时序收敛（`WNS ≥ 0`）与实板 Bring-up（`fpga/kv260/`） |

## 三、 软件团队（5 席 · 5 份手册 · 归属 `docs/software_design_master.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **3.1** | NPU 算子库工程师（1 席） | [3.1_npu_kernel_engineer.md](sw/3.1_npu_kernel_engineer.md) | `OpFamily` 5 项白盒契约、权重打包回调、Tier-1/Tier-2 `TacticPool`、基于 `TensorBinding` 的单 Tile 微核与 `tactic_cost_cache`（`sw/kernels/`） |
| **3.2a** | 编译器前端与量化子 Agent（1 席） | [3.2a_compiler_frontend_quant.md](sw/3.2a_compiler_frontend_quant.md) | Pass 1–2：ONNX/LLM 导入、Union-Find 无环切分、Layer A 能力表尾融合 + Layer B Macro-Pattern 插件与量化（`sw/compiler/frontend/` & `midend/`） |
| **3.2b** | 编译器调度与 L1 规划子 Agent（1 席） | [3.2b_compiler_scheduler_l1.md](sw/3.2b_compiler_scheduler_l1.md) | Pass 3–4：图级 L1/L2 驻留与跨层条带级联、外层空间循环与 `@AGU` 展开、基于 3.1 报价与 CA 标定缓存的策略仲裁（`sw/compiler/backend/` 前段） |
| **3.2c** | 编译器代码生成与打包子 Agent（1 席） | [3.2c_compiler_codegen_npub.md](sw/3.2c_compiler_codegen_npub.md) | Pass 5–6：5 管道同步/死锁校验、CSR 优化、SSOT 编码与 `.npub` 打包（`sw/compiler/backend/` 后段 & `ir/`） |
| **3.3** | Host CPU 侧软件工程师（1 席） | [3.3_host_runtime_driver_engineer.md](sw/3.3_host_runtime_driver_engineer.md) | Job-Level `NpuHal` 三后端（无 QEMU）、Runtime、推理框架薄适配与 DRM 演进（`sw/runtime/`） |

## 四、 测试团队（4 席 · 归属 `docs/test_design_master.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **4.1** | 芯片验证工程师（HW DV） | [4.1_hw_dv_engineer.md](qa/4.1_hw_dv_engineer.md) | 独立 `PV Model`（`verif/pv_model/`）、L1 7 模块 UT（`verif/ut/`）、L2 ISG+SCB（`verif/core_isg/`）、`xsim` 四态与 `SimBackend` |
| **4.2** | NPU 算子测试工程师（Kernel QA） | [4.2_kernel_qa_engineer.md](qa/4.2_kernel_qa_engineer.md) | 单算子边界压测、单命令自动评测 Harness（`scripts/eval_kernel.py`）与独立 PyTorch/NumPy FP64 交叉校验（`verif/kernel_qa/`） |
| **4.3** | 编译器测试工程师（Compiler QA） | [4.3_compiler_qa_engineer.md](qa/4.3_compiler_qa_engineer.md) | 图融合等价性、量化掉点红线、静态检查负面注入、跨模块边界反例与汇编往返（`verif/compiler_qa/`） |
| **4.4** | 驱动与系统测试工程师（Sys & E2E QA） | [4.4_sys_e2e_qa_engineer.md](qa/4.4_sys_e2e_qa_engineer.md) | 48-bit DMA/Cache/软复位测试、统一 Test Bundle 与三端比特精确验收（`verif/e2e/`） |

## 五、 独立红队与全局架构审计（1 名）

| 席位 | 角色名称 | 手册路径 | 核心产出 |
| :---: | :--- | :--- | :--- |
| **5.1** | 独立对抗审查 Agent（Red-Team） | [5.1_adversarial_reviewer.md](red_team/5.1_adversarial_reviewer.md) | 执行两层独立审查（模块级 Doc ↔ Code 一致性 + 全局跨边界四向架构审计与反例验证），输出 `PASS / REVISE / BLOCK` 裁决 |

## 六、 全员通用协作纪律（细则统一收敛至 5 大 Skill）

1. **人类可监控与可理解原则**：全项目所有开发、设计与验证活动必须处于人类工程师可监控、可审查的范围内，严禁黑盒脚本、绕路捷径或私自拆分未登记阶段。
2. **先详设、后编码，精准匹配（唯一细则见 [`.agents/skills/npu-design-doc/SKILL.md`](../.agents/skills/npu-design-doc/SKILL.md) v2.2）**：
   - 顶层总设（`docs/*_master.md`）仅对齐宏观边界，凡拆分多席位的子系统（`2.1a/b/c`、`3.2a/b/c`、`4.1–4.4`）必须独立落盘详设；
   - 所有详设强制执行**自顶向下第一性原理递归四步法**、先图后文（软件详设强制配张量切分几何 SVG）、工程术语规范与反代码倾倒；代码实现必须与详设逐项一致。
3. **各域头部总设即时归档**：每轮模块详设完成后，PM 第一时间将其链接归档进所属顶层总设入口表并纳入离线 HTML 渲染（`scripts/check_workflow.py` 强制校验）。
4. **分级决策升级与禁止静默妥协（Agent → PM → 人类）**：拿不准的策略、架构边界或发现上游冻结契约冲突时，严禁在代码中私自妥协绕过，必须停下逐级上报拍板。
5. **角色物理隔离与 Worktree 并行**：PM（`0.1`）仅做治理、调度与复盘，绝不代写业务代码/LLD 或自扮红队；业务团队在独立 Worktree 并行并严守目录白名单；红队与架构审计（`5.1`）严格只读。
6. **盲测验证充分度与两层独立审查**：验证充分度计分卡、单命令自动评测 Harness 与两层独立审查唯一细则见 [`.agents/skills/npu-verif-redteam-qa/SKILL.md`](../.agents/skills/npu-verif-redteam-qa/SKILL.md) v3.0；分支合入前必过 `scripts/check_workflow.py --seat <seat> --base main`；每轮迭代结束由 PM 运行 `scripts/count_loc.py --arch --svg` 完成复盘并迭代手册。
