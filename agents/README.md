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
2. **Human-First 先详设后编码铁律（人类工程师读完即能开发 · 严禁代码倾倒）**：
   - 顶层总设计文档（`docs/*_master.md`）仅用于对齐宏观架构与模块边界（HLD），**绝不足以直接指导编码**；
   - **独立席位独立文档（禁止大杂烩合班）**：凡职责分工中已明确拆分为多个席位或子系统的模块（例如编译器必须拆分为 **`3.2a` 前端与量化 / `3.2b` 调度与 L1 规划 / `3.2c` 代码生成与打包** 3 份独立详设，测试拆分为 `4.1–4.4` 独立详设，芯片按核心子模块清晰分层），**严禁把多个大子系统硬塞进同一份堆满函数签名的合并文档**。
   - **强制三段式工程叙事结构**（每一份模块详设必须按此逻辑层层递进，先讲透道理再给蓝图）：
     1. **① 目的、输入与输出边界**：本模块要解决什么核心工程问题？上游精确输入是什么（形态/不变量/约束）？向下游交付什么输出？明确哪些事不属于本模块（边界防越位）。
     2. **② 业界实践与友商方案拆解**：业界一流同类系统（如 TVM Relay/TIR、MLIR/IREE、Arm Ethos-U Vela、TensorRT、昇腾 CANN、Gemmini/NVDLA、Linux DRM/accel 等）如何解决同类问题？有哪几种主流技术流派？各自在硬件适配、性能、复杂度、可维护性上的真实优缺点与适用前提是什么？（严禁只拿内部“要不要用 JSON 捷径”之类的稻草人充当方案对比！）
     3. **③ 我方深度分析、设计结论与工程蓝图**：结合本项目 4T/20T 约束，给出“为什么选 A 而不是 B”的量化结论（Why before How），并配齐人类开发必需的 4 项工程视图：
        - **架构图 / 数据流图 / 状态机流程图**（Mermaid 或 SVG，直观呈现控制流与数据流）；
   - **设计文档“内容完整性与图表表达（Content & Visual Completeness）”十条硬标准（完整细则见仓库 Skill [`.agents/skills/npu-design-doc/SKILL.md`](../.agents/skills/npu-design-doc/SKILL.md)）**：
     1. **双视角完备（外部客户/使用者视角 + 内部研发者视角）**：6 大面向外部客户/集成方交付的模块（`3.2` 编译器 `npuc`、`3.3` 板端 C SDK、`3.1` 自定义算子微核 SDK、`2.3` KV260 套件、`2.2` SoC 顶层硬件 IP、`1.4` `ca_model.cli`）必须先站在客户角度写清完整命令/API/端口参数、输入输出示例与排障指南；
     2. **按子问题同章就地闭环（严禁“友商表”与“我方算法”跨章节割裂两张皮）**：每个子问题专章内必须就地闭环“① 痛点与精确 I/O → ② 友商主流流派对比 → ③ 我方选型理由 → ④ 我方完整公式、遍历/剪枝/状态机步骤与具体小算例”；
     3. **核心数据结构具象化**：端到端走查每经过一个子模块，必须画出简明拓扑并展示输出数据结构（如 `GraphIR` / `ScheduleIR` / `TileSpec`）在该示例下的真实内存字段取值表；
     4. **软硬衔接零跳步与统一 `(M, K, N)` 记法**：全仓矩阵维度严格统一为 **`(M, K, N)`**（`A[M,K] × B[K,N] = C[M,N]`）；讲透两级分块、5 管道异步并发时间轴与量化/反量化硬件落点，**严禁出现“初学者/零基础/小白/必背”等说教字眼**；
     5. **边界、尾块与异常路径完备**：覆盖非 16/8 对齐尾块、容量溢出/CPU 回退、离群值与全部静态错误码触发条件；
     6. **图表强制编号与居中图注（v1.4 新增门禁）**：**每一幅 `mermaid` 图或 `.svg` 图正下方必须紧跟 `**图 X-Y：<图名>**` 居中图注**（由 `render_docs_html.py` 自动渲染为居中 `<figcaption>`，`check_workflow.py` 漏标即报错）；**每一张表格正上方必须紧邻 `**表 X-Y：<表名>**`**；
     7. **流程图框内极简主干、解释下沉图后正文（v1.4 新增门禁）**：流程图单个节点框内**最多 2 行文字、总字数 ≤ 48 字符**（只写核心步骤名与关键输入/产出，严禁在框内堆砌多行解释或编号列表；详细解释必须放在图注正下方用结构化列表展开）；
     8. **第一性原理数学前置 + 编译期静态已知 vs. 运行期动态未知严格辨析（v1.4 新增）**：讲衍生规则（如残差等价类锁零点）前必须先写基础量化/反量化与复合定点乘子公式，并显式区分**编译期静态常量（权重/偏置）**、**编译期离线校准集统计固化的先验标尺**与**运行期每次推理变化的未知输入（及越界硬件饱和钳位兜底机制）**；
     9. **性能/周期数字零黑盒溯源与片上复用审计（v1.4 新增）**：示例中每个周期数（如 `TMA_LD`、`MXU`、`PPU`、`TMA_ST` 拍数）必须指明 `npu_sku_params.jsonc` 总线/阵列参数并代入闭式公式算清来龙去脉，核查多块切分下片上 L1 数据常驻复用（如 `k_chunks=1` 沿 `N` 切分时左矩阵 `A` 常驻免重搬），并完整说明候选方案遍历与剪枝逻辑；
     10. **HTML 渲染所见即所得完备**：渲染出的 `.html` 必须 0 未解析表格、0 Mermaid 标签污染或语法报错、0 缺失图注、0 断链。
   - **严禁“代码倾倒”（Anti-Code-Dump P0 红线）**：设计文档的读者是**人类架构师与开发者**，不是编译器！**严禁**在设计文档中粘贴整份 `.h` 头文件样板（`#ifndef`/`#include`/宏清单）、整排 `def ...` 空壳函数签名、或超过 **20 行** 的大段可编译实现源码。文档中仅允许极少量精炼伪代码或概念片段（单块建议 ≤20 行、硬上限 ≤30 行，整篇文档非图表代码行占比须 `< 15%` / 硬门禁 `<= 25%`）。
3. **各域头部总设文档即时归档铁律**：
   - 每轮任意 Agent 的模块详设文档完成后，PM **必须第一时间**按归属域将其链接整理进对应的顶层总设文档（`1.x → docs/architecture_rationale_4t_20t.md`、`2.1/2.2 → docs/chip_design_master.md`、`2.3 → docs/fpga_bringup.md`、`3.x → docs/software_design_master.md`、`4.x → docs/test_design_master.md`），并确保 `scripts/render_docs_html.py` 将其纳入离线 HTML 渲染，让人类从原有顶栏几大头部入口进入即可直达各自模块的全部详设（`scripts/check_workflow.py` 按域强校验，漏登直接报 FAIL）。
4. **分级决策升级链（团队 Agent → PM → 人类，绝不擅自作主）**：
   - **团队 Agent → PM**：任何团队 Agent 在做**概要方向性设计（HLD）或编码级详细设计（LLD）**时，凡遇到方向、边界或取舍拿不准的地方，**应停下来摆清备选方案与卡点，主动咨询 PM**；
   - **PM → 人类（用户）**：PM 能依据已冻结基线与 SSOT 明确裁决的，当场回复并登记台账；**若 PM 也拿不准（涉及方向性策略、跨团队边界或架构/范围取舍），必须停下来请人类（用户）拍板**，严禁任何人擅自拍脑袋定调。
5. **绝对禁止 PM 一人包办与多 Agent Worktree 物理隔离**：
   - **PM（0.1）只做调度、咨询对齐、门禁验收、分支合入与复盘**，绝对禁止越位代写任何业务模块 LLD/MAS 或代码（`arch/`、`rtl/`、`fpga/`、`sw/`、`verif/`），也绝对禁止同一上下文自写自审冒充 `5.1 独立红队`；
   - 业务团队须在 **Google Antigravity（New Worktree Mode）** 下独立会话、独立分支并行作业并严守目录边界（`verif/` 盲写防同源共错、`red-team` 只读审查）；若遇环境权限限制无法派独立 Agent，PM 必须立刻停下汇报用户。
6. **量化复盘、分模块 LOC 统计与手册进化闭环**：
   - 每轮迭代结束由 PM 主持复盘，强制交付 `python3 scripts/count_loc.py --arch --svg` 三层代码/文档行数统计与架构分布图、投入还原图、问题剖析与团队对比，并把暴露短板的席位直接修订进对应 `agents/<team>/<role>.md` 在下轮开头核销。
7. **验证充分度量化门禁铁律（反“冒烟全绿即充分”与反“只测 PV 漏测 RTL” · P0 红线）**：
   - **为什么立此铁律（Iter-1 根因复盘）**：Iter-1 首轮收口虽跑绿 `103/103` 用例，但复查暴露四大验证失察——① L2 ISG 仅用单一模板且 RTL 只跑 20 seeds，对 `VEC_*`、`TMA_COPY_L1`、2–4 级嵌套循环、L1 `pp_xor` 乒乓与多管道真正并发重叠覆盖为 0%；② 4 类硬件异常注入仅测了 `PVModel` 未打到 RTL；③ L1 UT 只是顶层 5 段冒烟而非 7 模块独立边界单测；④ 未开启 Verilator 覆盖率采集导致 Line/Toggle 覆盖率处于黑盒状态。**根因在于门禁只验“通过率 = 100%”，未验“用例覆盖面是否穷尽当轮硬件/软件特性”。**
   - **强制四项充分度签核门禁（由 `4.1–4.4` 自产、`5.1 红队` 审计、`0.1 PM` 卡口，缺一直接 `BLOCK`）**：
     1. **RTL 代码覆盖率必须实测上墙**：每次芯片 DV 回归必须跑 Verilator `--coverage-line --coverage-toggle` + `verilator_coverage --annotate`，产出可读覆盖率报告（Iter-1/2A 基线实测上墙并持续拉升，G3 流片门禁强制 Line ≥ 95% / Toggle ≥ 90% / FSM 100%）；
     2. **当轮活性 ISA 与微架构特性 RTL 命中率 = 100%**：L2 ISG 必须采用多模板生成器，实测证明当轮实现的所有 ISA 指令、嵌套循环（含 `reset_on_exit` / `cnt==0`）、L1 `pp_xor` 乒乓、多管道并发重叠、非对齐尾块均真实在 **Verilator RTL** 上命中并由 SCB 逐字节比对；
     3. **硬件异常/负面注入严禁“PV-Only”**：所有硬件异常码（`ILLEGAL_INSN / L1_OOB / EVENT_OVF / LOOP_STACK_ERR / AXI_BUS_ERR / WDT_TIMEOUT`）与软复位恢复必须同时在 **PV 与 Verilator RTL** 实测命中且双端一致，仅测 PV 一律判 `P0 / BLOCK`；
     4. **各团队权责清晰**：Dev 团队（`2.x / 3.x`）负责模块级自测与断言，QA 团队（`4.1–4.4`）负责独立盲写系统/随机/负面/覆盖率回归，严禁拿顶层 Happy-Path 冒烟冒充全模块边界单测。
