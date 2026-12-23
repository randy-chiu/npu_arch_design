# Edge-AI NPU 团队角色工作手册索引（Role Playbooks）

本目录沉淀本项目全仓统一编制的 **20 个物理执行席位（Iter-2B 起 `3.1` 拆为 `3.1a/3.1b` 扩至 21 席：1 名 PM + 架构 4 席 + 芯片 5 席 [`2.1a/b/c, 2.2, 2.3`] + 软件 5 席 [`3.1, 3.2a/b/c, 3.3`] + 测试 4 席 [`4.1–4.4`] + 1 名独立红队 `5.1`）** 对应的 **18 份角色工作手册（Role Playbooks）**（`2.1a/b/c` 三并行子席共用 1 份 `2.1` 手册，其余各席位 1 席对应 1 份专属手册）。全生命周期跨迭代工程规则统一收敛在 **6 大仓库级 Skill**（`.agents/skills/`：`npu-pm-governance` v1.7、`npu-design-doc` v3.2、`npu-hw-rtl-physical` v2.5、`npu-arch-ppa-model` v2.5、`npu-sw-stack` v2.5、`npu-verif-redteam-qa` v3.9），与本目录角色手册联合生效。

> **日常低摩擦合署执行机制**：保持全部席位编号与 `scripts/check_workflow.py --seat` 白名单 100% 不变；日常迭代中 **`1.1 + 1.2 + 1.3` 合署为“架构契约联席”**（仅在 SSOT/ISA/IR 契约变更或 `Iter Gate` 时唤醒），**`3.2b + 3.2c` 支持由同一编译器后端 Agent 贯通执行**以降低跨席位同步开销。

## 零、 项目管理（1 席 · 1 份手册 · 归属 `docs/project_plan.md` & `docs/engineering_ledger.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出 |
| :---: | :--- | :--- | :--- |
| **0.1** | 项目经理（PM · 主调度 Agent） | [0.1_project_manager.md](pm/0.1_project_manager.md) | Worktree 派工与目录隔离管控、动静分离活看板与工程台账、两层审查调度、五维根因复盘与规则自进化 |

## 一、 架构团队（4 席 · 4 份手册 · 日常 `1.1+1.2+1.3` 合署为“架构契约联席”）

| 席位 | 角色名称 | 手册路径 | 核心产出与代码/文档目录 |
| :---: | :--- | :--- | :--- |
| **1.1** | AI 算法分析师 | [1.1_ai_algo_analyst.md](arch/1.1_ai_algo_analyst.md) | 行业主流算法跟踪、客户视角 PPA 瓶颈预分析、量化红线、`algo_to_arch_optimization.md` |
| **1.2** | 芯片微架构 & ISA 架构师 | [1.2_chip_uarch_isa_architect.md](arch/1.2_chip_uarch_isa_architect.md) | 4T/20T 架构、39 条 `ISA v1.0`、`arch/configs/` 硬件 `SSOT`、`chip_parameterized_spec.md` 与友商竞分 |
| **1.3** | 软件与编译器架构师 | [1.3_sw_compiler_architect.md](arch/1.3_sw_compiler_architect.md) | `.npub`/IR/`op_contract.py`/`TensorBinding`/`TacticPool`/`NpuHal` 契约冻结与软件生态竞分 |
| **1.4** | PPA 量化守护者 | [1.4_ppa_guardian.md](arch/1.4_ppa_guardian.md) | 理论 Roofline 计算器、共享原语耗时库 `hw_cost_primitives.py`、独立 `CA Model`（`verif/ca_model/`）与 RTL 校准 |

## 二、 芯片团队（5 个物理执行席位 · 3 份手册 · 归属 `docs/chip_design_master.md` & `docs/fpga_bringup.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **2.1a/b/c** | 核内 7 模块 RTL 工程师（**3 并行子席共用 1 份手册**） | [2.1_rtl_module_designer.md](chip/2.1_rtl_module_designer.md) | `2.1a`（CSU/FE）、`2.1b`（TMA/L1 Xbar）、`2.1c`（MXU/PPU/Vec）详设与可综合 RTL（`rtl/`） |
| **2.2** | SoC 集成 & ASIC PPA 综合工程师（1 席） | [2.2_soc_asic_ppa_engineer.md](chip/2.2_soc_asic_ppa_engineer.md) | `rtl/soc_top/` 集成、双时钟 CDC、完整 4T 配置 Yosys ASIC PPA 综合（`ppa/`）与 20T 集群扩展 |
| **2.3** | FPGA 物理实现与上板工程师（1 席） | [2.3_fpga_bringup_engineer.md](chip/2.3_fpga_bringup_engineer.md) | Kria KV260 `PHYS_K0=2/4` 折叠综合/时序收敛（`WNS ≥ 0`）与实板 Bring-up（`fpga/kv260/`） |

## 三、 软件团队（5 席，Iter-2B 起扩至 6 席 · 5 份手册 · 支持 `3.2b+3.2c` 后端合署）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **3.1** | NPU 算子库工程师（Iter-2B 起拆 `3.1a/3.1b`） | [3.1_npu_kernel_engineer.md](sw/3.1_npu_kernel_engineer.md) | `OpFamily` 5 项白盒契约、`pack_weights()` 回调、Tier-1/Tier-2 `TacticPool`、`TensorBinding` 微核与 `tactic_cost_cache`（`sw/kernels/`） |
| **3.2a** | 编译器前端与量化子 Agent（1 席） | [3.2a_compiler_frontend_quant.md](sw/3.2a_compiler_frontend_quant.md) | Pass 1–2：ONNX 导入、Union-Find 无环切分、Layer A 能力表尾融合 + Layer B Macro-Pattern 插件与量化（`sw/compiler/frontend/` & `midend/`） |
| **3.2b** | 编译器调度与 L1 规划子 Agent（1 席） | [3.2b_compiler_scheduler_l1.md](sw/3.2b_compiler_scheduler_l1.md) | Pass 3–4：图级 L1/L2 驻留与跨层条带级联、外层空间循环与 `@AGU` 展开、基于 3.1 报价与 CA 标定缓存的策略仲裁（`sw/compiler/backend/` 前段） |
| **3.2c** | 编译器代码生成与打包子 Agent（1 席） | [3.2c_compiler_codegen_npub.md](sw/3.2c_compiler_codegen_npub.md) | Pass 5–6：基于 `SyncAnchor` 的 5 管道同步/死锁证明、CSR LICM、SSOT 编码与 `.npub` 打包（`sw/compiler/backend/` 后段 & `ir/`） |
| **3.3** | Host CPU 侧软件工程师（1 席） | [3.3_host_runtime_driver_engineer.md](sw/3.3_host_runtime_driver_engineer.md) | Job-Level 8 原语 `NpuHal` 三后端（无 QEMU）、Runtime 加载器与 KV260 UIO/CMA（`sw/runtime/`）；框架适配与 DRM 归 `Post-G2-Board` 扩展池 |

## 四、 测试团队（4 席 · 4 份手册 · 归属 `docs/test_design_master.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出与源码目录 |
| :---: | :--- | :--- | :--- |
| **4.1** | 芯片验证工程师（HW DV） | [4.1_hw_dv_engineer.md](qa/4.1_hw_dv_engineer.md) | 独立 `PV Model`（`verif/pv_model/`）、纯 C++17 Verilator L1 UT（`verif/ut/`）、L2 四模板 ISG+SCB+`Axi4ProtocolChecker`（`verif/core_isg/`）、`SimBackend` 与覆盖率计分卡 |
| **4.2** | NPU 算子测试工程师（Kernel QA） | [4.2_kernel_qa_engineer.md](qa/4.2_kernel_qa_engineer.md) | 单算子边界压测、单命令自动评测 Harness（`scripts/eval_kernel.py`）与独立 `FP64 / Fraction` 交叉校验（`verif/kernel_qa/`） |
| **4.3** | 编译器测试工程师（Compiler QA） | [4.3_compiler_qa_engineer.md](qa/4.3_compiler_qa_engineer.md) | 图融合等价性、量化红线、`23/23` 静态门禁负面注入、调度最优性与复杂切片盲测（`verif/compiler_qa/`） |
| **4.4** | 驱动与系统测试工程师（Sys & E2E QA） | [4.4_sys_e2e_qa_engineer.md](qa/4.4_sys_e2e_qa_engineer.md) | 48-bit DMA/Cache 毒化/软复位、磁盘 `.onnx → npuc → C Runtime → PV==RTL` 全栈 E2E（`verif/e2e/`） |

## 五、 独立红队与全局架构审计（1 席 · 1 份手册）

| 席位 | 角色名称 | 手册路径 | 核心产出 |
| :---: | :--- | :--- | :--- |
| **5.1** | 独立对抗审查 Agent（Red-Team） | [5.1_adversarial_reviewer.md](red_team/5.1_adversarial_reviewer.md) | 执行两层独立审查（模块级 Doc↔Code 一致性 + 全局跨边界四向审计与跨层级零重定义审查），输出 `PASS / REVISE / BLOCK` 裁决 |

## 六、 全员通用协作纪律（细则统一收敛至 6 大 Skill）

1. **人类可监控与可理解原则**：全项目所有开发、设计与验证活动必须处于人类工程师可监控、可审查的范围内，严禁黑盒脚本、绕路捷径或私自拆分未登记阶段。
2. **先详设、后编码，第一性原理高信噪比设计文档（唯一细则见 [`.agents/skills/npu-design-doc/SKILL.md`](../.agents/skills/npu-design-doc/SKILL.md) v3.2）**：取消机械行数预算，统一按“问题与输入输出/约束 → 初步思路与瓶颈（按需自然引入业界对比）→ 取舍与现行方案 → 后置跨模块边界接口与验证判据”展开，使用平实工程语言，遵守单一文档定义与 `#anchor` 引用。
3. **各域总索引即时同步**：每轮模块详设新增或拆合后，第一时间在所属顶层总设与 `docs/README.md` 更新链接并纳入离线 HTML 渲染（`scripts/check_workflow.py` 自动校验 `#anchor` 锚点有效性）。
4. **分级决策升级、禁止静默妥协与挑战坏规则吹哨权（`[RULE-FRICTION]`）**：拿不准的策略、架构边界或发现上游冻结契约冲突时，严禁在代码中私自妥协绕过，必须停下逐级上报；发现某条规则迫使机械凑表或损害第一性原理时，严禁迎合注水，以 `[RULE-FRICTION]` 上报 PM 纠偏。
5. **角色物理隔离、L1 唯一主笔与试点检验（Canary Pilot）**：5 篇 L1 顶层总设实行唯一主笔统稿 + 子席会签（架构 `1.2`、芯片 `2.2`、软件 `1.3`、测试 `4.1`、FPGA `2.3`）；PM（`0.1`）负责规则校准、目标任务分解、6 类过程动态协调与第二道集成门禁审查，绝不代写业务文档/代码、绝不预嚼提纲、绝不兼任红队；大改全局规则须先跑 1–4 篇试点样板验收后再铺开。
6. **双层验证隔离与三道质量检视防线**：研发自测与 `4.1–4.4` 独立盲测分离；所有交付依次经过**第一道团队内部专业与直接下游盲读互审 → 第二道 `0.1 PM` 集成门禁 → 第三道 `5.1` 关键闸门零源码盲读与跨栈对抗审计**（唯一细则见 [`.agents/skills/npu-verif-redteam-qa/SKILL.md`](../.agents/skills/npu-verif-redteam-qa/SKILL.md) v3.9）；合入前必过 `scripts/check_workflow.py --seat <seat> --base main` 与 `python3 scripts/run_all_tests.py`。
