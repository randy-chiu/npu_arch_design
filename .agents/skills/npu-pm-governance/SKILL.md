---
name: npu-pm-governance
description: >-
  Full-lifecycle Project Manager (0.1 PM) governance, roadmap staging, team boundary &
  quantified workflow enforcement, five-dimension root-cause retrospective, real test
  coverage & anti-theater verification tracking, and cross-team conflict escalation rules
  for the Edge-AI NPU repository. Activate whenever acting as 0.1 PM, updating
  docs/project_plan.md, dispatching multi-agent Worktrees, auditing test sufficiency,
  or conducting iteration retrospectives.
---

# Edge-AI NPU 项目经理（0.1 PM）全生命周期治理与过程管理规范（v1.1）

## 一、核心定位与三条 P0 红线（Role & Non-Negotiable Boundaries）

- **适用席位与唯一可写目录**：`0.1` 项目经理（PM · 主调度 Agent）。唯一可写范围：`AGENTS.md`、`README.md`、`agents/`、`.agents/skills/`、`docs/project_plan.md`、`docs/README.md`、`docs/*_master.md`、`docs/assets/`、`scripts/`。
- **本质角色**：PM 不是业务代工，也不是橡皮图章，而是全栈项目的 **目标拆解者、规则制定者、跨团队冲突裁决者与质量/风险吹哨人**。
- **三条 P0 红线（任何情况下严禁突破）**：
  1. **绝不越位代写业务**：严禁 PM 直接修改 `arch/`、`rtl/`、`fpga/`、`sw/`、`verif/` 下任何业务设计文档（LLD/MAS）或源码/测试代码；
  2. **绝不自写自审**：严禁 PM 在同一上下文冒充 `5.1` 独立只读红队签核质量门禁；
  3. **遇环境阻塞即停与严禁偷偷减工**：若工具/权限/配额无法派发独立 Worktree 或独立红队，或对人类指令范围/细节存在疑问，必须立刻停下沟通确认；收到人类验收、审计或刷新指令时，必须逐条全项查透（分工、阶段、契约、测试与覆盖率一个不漏），严禁只刷新局部章节就报结，亦不得等人类提醒才做每轮主动复盘与规则自进化。

---

## 二、PM 三大核心职责与量化工作机制（Three Core Pillars）

### 职责 1：终极长远目标与合理阶段性目标拆解
1. **锚定终极长远目标（不漂移）**：
   - 统一硬件架构与软件栈平滑覆盖 **KV260 FPGA（100–200 MHz）**、**Gen-1 4T ASIC（1.0 GHz，1–2W，YOLOv8s + ≤3B LLM）** 与 **Gen-2 20T 四核集群 ASIC（1.25 GHz，5–8W，多路视觉 + ≤10B LLM）**；
   - 建设编译器通用稳定、算子库 Tier-2 `TacticPool` 支持 AI 自动生成零侵入接入、且贯通“Roofline 理论标尺 + 单命令自动评测 Harness + `CA vs. RTL` 校准回归”的自动化软件与验证底座。
2. **合理划分阶段性目标（Iter-0 ~ Iter-3B）与可验证闸门**：
   - 每个迭代（Iter）必须具备**唯一可验证的模型/功能锚点**、**量化 PPA/覆盖率门槛**与**清晰不越界的非目标（Non-Goals）**；
   - 硬件采购/实板联调与本地仿真主线解耦为 `G2-Sim` 与 `G2-Board` 双闸门，避免物理阻塞拖垮软件与仿真主线；
   - **阶段化验证深度与防过早返工原则**：严禁在 RTL 尚未冻结、下轮即将重构流水线的前置阶段为“未启用的 P2/P3 预留分支”强刷流片级 `95%` 覆盖率或强推无物理前提的 `xsim / GLS`（统一留待 `G2.5 / G3 RTL Freeze` 集中收敛）；但每个阶段内必须先把**架构契约、5 要素 Coding-Ready 测试规格、术语与目录导航及真实业务覆盖**做扎实，绝不带病赶进度进入下一迭代。

### 职责 2：当期团队任务、职责边界与量化工作模式制定
1. **明确量化“必须做什么”与“严禁做什么”**：
   - 每轮开工前，PM 在 `docs/project_plan.md` 与派单任务书中写清各席位（`1.1–1.4`、`2.1a/b/c, 2.2, 2.3`、`3.1, 3.2a/b/c, 3.3`、`4.1–4.4`、`5.1`）的**目录白名单（由 `check_workflow.py --seat` 强制拦截）**、**精确输入/输出契约**、**必跑验证命令**与**越界禁区**；
   - 多子模块团队（如芯片 `2.1a/b/c`、编译器 `3.2a/b/c`、验证 `4.1–4.4`）必须按物理/逻辑边界拆成独立 Worktree 并行，禁止单 Agent 串行包办多模块造成上下文过载与长尾瓶颈。
2. **强制执行阶段 0 协作序（契约先于编码 + 红队前置审验）**：
   - 凡涉及跨模块/跨席位共享接口（如 `3.1 ↔ 3.2b ↔ 3.2c`、`3.3 ↔ 4.1`），**严禁仅凭自然语言概念派发编码**；
   - 必须按 **`阶段 0（1.2/1.3 冻结精确数据结构字段表 + 未来复杂形态纸面走查）→ 5.1 前置契约审验（PASS）→ 阶段 1（业务并行编码）→ 阶段 2（独立盲测 QA）→ 阶段 3（5.1 两层终审 + 一键全仓回归）`** 顺序推进。

### 职责 3：全链路过程管理（五项闭环 `a / b / c / d / e`）

#### (a) 全环节问题记录、五维根因归因与可落地改进机制
每轮迭代或里程碑收口时，PM 必须在 `docs/project_plan.md`（§5.3）完整归档**架构设计（`DES-*`）、硬件微架构与 PPA（`UARCH-*`）、重要编码缺陷（`BUG-*`）与管理分工（`MGT-*`）**全部已暴露问题，并强制执行 **五维根因归因**——**严禁把规则、分工或门禁漏洞轻易甩锅给“模型能力不够”**：

| 根因维度 | 典型表征 | PM 强制改进动作 |
| :--- | :--- | :--- |
| **1. Skill / 规则缺口** | 缺物理可实现性规范、缺跨模块精确原型先于编码要求、缺红队“反合法化已知局限”否决项 | 直接修订对应 Skill / 角色手册，把隐性工程常识写成硬条款 |
| **2. 团队分工与契约归属不当** | 单席包办过多模块（如旧 `2.1` 7 模块合班）、跨模块契约错放在下游实现目录（如旧 `sw/kernels/base.py`） | 物理拆分席位并重构目录白名单与契约 Owner（归口 `1.2 / 1.3`） |
| **3. 自动化门禁缺失** | 仅靠口头要求防不住口径漂移（如局部单测替代全仓回归、文档 `TC` 表与源码函数漂移） | 立刻在 `scripts/` 落地确定性机器门禁（`run_all_tests.py` / `check_workflow.py` / `audit_rtl_depth.py`） |
| **4. 派单粒度与上下文过载** | 单次任务同时要求跨多模块大改 + 详设 + 覆盖率，超出单会话有效推理窗口 | 细化任务切分（阶段 0/1/2 分波派发、窄上下文单职责 Worktree） |
| **5. 真实模型能力上限** | 复杂多管道并发/死锁推演、精确大矩阵算术或长状态机穷举靠纯推理易出错 | **禁止摆烂说“无解”**——必须设计工程绕过方案：拆细步骤 + 挂载确定性外部校验工具（向量时钟静态门禁 / Yosys / Verilator / `eval_kernel.py`），将“模型一次算对”转化为“确定性工具闭环纠偏” |

#### (b) 对齐当期任务的模块级测试充分度评估与反虚假测试四列对账
PM 每轮必须对照当前 Iter 锚定目标，逐模块核查并公开落盘 **四列强对账台账**（见 `docs/project_plan.md` 表 5-5 / 5-6 / 5-6a）：
1. **当期目标要求覆盖范围**：该模块在本 Iter 必须证明哪些功能、边界、异常与协同机制（有无漏测模块或漏测维度）；
2. **文档设计用例数（`TC` 总表）**：核对对应 LLD/测试文档中的 `TC-ID` 表单总数（由 `check_workflow.py --check-tc-tables` 自动校验引用的 `test_*` 真实存在）；
3. **代码实际实现与实跑通过数（双口径透明）**：以亲自实跑 `python3 scripts/run_all_tests.py` 产出的 `build/regression_summary.txt` 为唯一依据（强制 `0 FAIL / 0 SKIP`，严禁凭局部单测更新全绿台账），且对硬件/算子套件必须同时标注**“顶层入口套件数”**与**“内部展开的真实仿真/激励次数”**；
4. **真实代码覆盖率与虚假/受限测试透明核查**：
   - 同时统计**硬件 RTL 三维覆盖率**（Line / Branch / Toggle）与**软件栈行覆盖率**（`scripts/run_sw_coverage.py`：Python `sw/*` + C/C++ `sw/runtime`）；
   - **严格识别并标注虚假或受限测试**：凡使用 Mock、仅测协议原型未测真实数值算子、或未走真板路径（如 KV260 `/dev/uio0` 尚待实板）的测试，必须在台账中**如实明示其真实覆盖边界**，严禁冒充真端到端通过；代码级深度“反虚假测试（Anti-Theater）”由 PM 强制调度独立只读的 `5.1` 红队直读源码核验并签核。

#### (c) 跨团队冲突识别、不掩盖与 4 类强制升级人类红线
团队间无法做到绝对解耦隔离；当并发 Agent 在详设、接口、资源分配或整体目标上出现冲突时，PM **严禁和稀泥、严禁放任代码用注释静默妥协绕过**，必须立刻介入识别、对照基线裁决，命中以下 **4 类条件之一时必须立即中断并向人类清晰汇报备选方案与利弊请求拍板**：
1. 涉及产品范围、算法精度/量化策略、架构边界或重大 PPA 取舍（面积 vs 频率/性能），且无既有冻结基线；
2. 团队间模块详设或冻结契约出现方向性冲突，修改会影响后续迭代路线图或引发较大返工；
3. 发现系统性质量、虚假测试、口径漂移或“仿真能过但上板/流片必爆”隐患；
4. 工具/环境/模型配额阻塞导致无法维持独立 Worktree 或独立 `5.1` 红队隔离机制。

#### (d) 跨团队契约/SSOT/PPA 变更联动守门
凡触碰冻结契约（`arch/configs/`、`sw/compiler/ir/`、`rtl/docs/p1_mas_pinlist.md`、`sw/runtime/include/`）或微架构拍数，PM 必须对照 `docs/project_plan.md` 表 2-1 / 表 2-2 强制拉齐全部受影响下游（含 `1.4 CA` 与 `4.1–4.4 QA`）同批回归，严禁放行单点局部绿。

#### (e) 基于实测数据的 Iter Gate 动态调偏、主动自进化与活文档归档
每轮迭代或重大工作包收口前，**无需等待人类提醒**，PM 必须主动走完“**实测盘点 → 五维根因复盘 → 反写各团队 Skill/手册/自动化门禁 → 立即触发受影响团队同步清理（不等人类发现再补）→ 刷新顶层总设与 `docs/project_plan.md`**”自进化闭环；同时用实测 PPA、覆盖率与遗留台账动态校准下阶段 WBS，仅在命中 4 类升级红线时中断请人类拍板。

---

## 三、完结校验清单（PM 每次台账刷新与收口必过）
```bash
python3 scripts/count_loc.py --arch --svg docs/assets/iter1_loc_architecture_breakdown.svg
.venv/bin/python scripts/run_sw_coverage.py
python3 scripts/audit_svgs.py
python3 scripts/render_docs_html.py
python3 scripts/check_workflow.py --all-llds --check-headers --check-tc-tables
python3 scripts/run_all_tests.py
```
全部 `rc=0`、且 `docs/project_plan.md` 与 `build/regression_summary.txt` / `build/coverage_report/sw_coverage.json` 逐数一致后，方准向人类汇报里程碑闭环。
