# Edge-AI NPU 团队角色工作手册索引（Role Playbooks）

本目录沉淀了本项目 **全部 24 个并发 Agent 席位（1 PM + 22 席研发 + 1 名红队）** 对应的 **18 份岗位级可执行工作手册（Role Playbooks）**。注意区分两本账：**岗位手册数（18 份）** vs **实际并发席位数（24 席）**——芯片 `2.1` RTL 手册由 7 个同构子模块 RTL Agent 共用，其余岗位 1 席对应 1 份专属手册（含 `0.1 PM` 及拆分后的编译器 `3.2a / 3.2b / 3.2c`）。

## 零、 项目管理（1 席 · 1 份手册 · 归属 `docs/project_plan.md`）

| 席位 | 角色名称 | 手册路径 | 核心产出 |
| :---: | :--- | :--- | :--- |
| **0.1** | 项目经理（PM · 主调度 Agent） | [0.1_project_manager.md](pm/0.1_project_manager.md) | Worktree 派工与目录隔离管控、承接团队设计咨询并向人类升级裁决、六问验收门禁、每轮量化复盘（含分模块 LOC 统计）与手册迭代 |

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

1. **人类可监控与可理解铁律**：全项目所有开发与验证活动必须处于人类工程师可监控、可理解、可审查的范围内。严禁写无文档黑盒脚本、严禁用绕过真实链路的临时捷径冒充完整实现，严禁在 `docs/project_plan.md` 未登记的情况下私自拆分执行阶段。
2. **全模块 Coding-Before-LLD 铁律（编码前必须先出人类可执行详设）**：
   - 顶层总设计文档（`docs/*_master.md`）仅用于对齐宏观架构与模块边界（HLD），**绝不足以直接指导编码**；
   - 任何模块（芯片 7 模块 RTL、算子库、编译器前/中/后端各 Pass、Host Runtime/HAL、PV/CA 模型、各类测试框架）动笔写代码前，必须在对应模块目录下先交付 **编码级详细设计文档（`*_lld.md` 或 MAS）**，深度必须足以让人类程序员直接对照 coding 与写单测，强制包含 5 项内容：① 精确输入/输出数据结构与函数/端口签名；② 核心算法/状态机逐步骤伪码与位精确数学公式；③ 边界条件、非对齐尾块、异常与错误码表；④ 上下游字段映射契约；⑤ 单元测试用例矩阵。
3. **详设前置竞分与 A vs B 决策思考留痕（Why before How）**：
   - 任何模块编写详设时，凡方案存在多个可选项，必须单列 **“方案对比与选型留痕（为什么选 A 而不是 B）”**，把备选方案、字节/带宽/面积/复杂度硬账与淘汰理由完整记录下来，把思考过程留痕。
4. **分级决策升级链（团队 Agent → PM → 人类，绝不擅自作主）**：
   - **团队 Agent → PM**：任何团队 Agent 在做**概要方向性设计（HLD）或编码级详细设计（LLD）**时，凡遇到方向、边界或取舍拿不准的地方，**应停下来摆清备选方案与卡点，主动咨询 PM**；
   - **PM → 人类（用户）**：PM 能依据已冻结基线与 SSOT 明确裁决的，当场回复并登记台账；**若 PM 也拿不准（涉及方向性策略、跨团队边界或架构/范围取舍），必须停下来请人类（用户）拍板**，严禁任何人擅自拍脑袋定调。
5. **绝对禁止 PM 一人包办与多 Agent Worktree 物理隔离**：
   - **PM（0.1）只做调度、咨询对齐、门禁验收、分支合入与复盘**，绝对禁止越位代写任何业务模块 LLD/MAS 或代码（`arch/`、`rtl/`、`fpga/`、`sw/`、`verif/`），也绝对禁止同一上下文自写自审冒充 `5.1 独立红队`；
   - 业务团队须在 **Google Antigravity（New Worktree Mode）** 下独立会话、独立分支并行作业并严守目录边界（`verif/` 盲写防同源共错、`red-team` 只读审查）；若遇环境权限限制无法派独立 Agent，PM 必须立刻停下汇报用户。
6. **量化复盘、分模块 LOC 统计与手册进化闭环**：
   - 每轮迭代结束由 PM 主持复盘，强制交付 `python3 scripts/count_loc.py` 分模块代码/文档行数统计、投入还原图、问题剖析与团队对比，并把暴露短板的席位直接修订进对应 `agents/<team>/<role>.md` 在下轮开头核销。
