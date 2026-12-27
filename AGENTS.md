# Edge-AI NPU 仓库级 AI Agent 统一入口与总规范（v3.13）

本文件是进入本仓库所有 AI Agent（1 名 PM、4 大业务团队 18 个物理执行席位 [架构 `1.1–1.4` 4 席 + 芯片 `2.1a/b/c, 2.2, 2.3` 5 席 + 软件 `3.1, 3.2a/b/c, 3.3` 5 席（Iter-2B 起 `3.1` 拆为 `3.1a/3.1b`）+ 测试 `4.1–4.4` 4 席]、1 名独立红队，**全仓总计 20 个物理执行席位 [Iter-2B 起扩至 21 席]、18 份角色手册、6 大仓库级 Skill**）的**唯一启动入口**；角色索引见 [agents/README.md](agents/README.md)，文档总索引见 [docs/README.md](docs/README.md)。

> **四层规则架构（防止规则碎片化与规格双头漂移）**：
> 1. **工程方法论与思维准则（`.agents/skills/*/SKILL.md`）**：仅沉淀跨模块通用的第一性原理推导准则、权责边界与可证伪质量不变量，不重复抄写具体架构参数或历史单个 Bug 补丁；
> 2. **深度校准参考（`.agents/skills/npu-design-doc/references/`）**：提供跨软件/硬件的具象正反案例校准推导颗粒度，严禁跨模块生搬套用；
> 3. **项目架构规格真源（`L1/L2 设计文档 + arch/configs/*.jsonc`）**：承载本项目全部硬件参数、ISA、接口契约与误差指标；
> 4. **确定性机械门禁（`scripts/*.py`）**：由代码硬性拦截席位权限、主笔归属、版本一致性、术语格式、图表重叠、断链与源码追溯头注释。

**项目双北极星目标**：
1. **统一架构跨平台覆盖**：同一套参数化可综合 RTL 与软件栈平滑覆盖 FPGA 原型与多代单核/多核集群 ASIC，二进制产物跨折叠度 SKU 零修改通用；
2. **解耦可扩展的自动寻优底座**：保持编译器全局调度主干通用稳定，以可插拔算子微核策略池承接人工与自动化算子寻优，贯通功能黄金模型、周期精确模型与理论 Roofline 单命令评测闭环。

## 1. 六大仓库级 Skill（各域唯一方法论真源 · 按需精准加载）

| Skill | 唯一细则真源 | 适用席位与方法论职责 |
| :--- | :--- | :--- |
| **`npu-pm-governance`（v2.7）** | [.agents/skills/npu-pm-governance/SKILL.md](.agents/skills/npu-pm-governance/SKILL.md) | **仅 `0.1 PM` 加载**：创作主权与结构化宿主落盘边界、全仓四波次正向推进 DAG、双轨并行调度（Track A/B）、分波次信息隔离派工、三道防线（含必选零语境冷读）、模型分级、图文同步、暴露面 100% 实跑验收与事件驱动即时复盘反哺 |
| **`npu-design-doc`（v3.9）** | [.agents/skills/npu-design-doc/SKILL.md](.agents/skills/npu-design-doc/SKILL.md) | **全员撰写/审查设计文档必载**：递归第一性原理因果叙事（含增量新增章节自包含铁律、禁“假三段式”）、量化反转条件、分层单责配图、算法数值实例、零内部语境用户指南与分层测试维度 |
| **`npu-arch-ppa-model`（v3.1）** | [.agents/skills/npu-arch-ppa-model/SKILL.md](.agents/skills/npu-arch-ppa-model/SKILL.md) | **`1.1–1.4` 架构席位加载**：L1/L2 总体蓝图统稿与跨栈对齐、双轨并行前瞻 PPA 寻优（Track B `docs/arch_evolution/` 纯文档设计与 ADR 因果轨迹）、`arch/configs/*.jsonc` 单一真源、五维同口径 PPA 与白盒长时域数值稳定周期模型校准 |
| **`npu-hw-rtl-physical`（v2.9）** | [.agents/skills/npu-hw-rtl-physical/SKILL.md](.agents/skills/npu-hw-rtl-physical/SKILL.md) | **`2.1a-c / 2.2 / 2.3`（及 `5.1` 审硬件时）加载**：芯片 L1/L2 先行统稿与 L3 逐拍走查、算术精度与流水复位隔离、大容量存储防退化、无死锁握手、跨时钟/复位域与两阶段在途排空 |
| **`npu-sw-stack`（v3.2）** | [.agents/skills/npu-sw-stack/SKILL.md](.agents/skills/npu-sw-stack/SKILL.md) | **`3.1 / 3.2a-c / 3.3`（及 `1.3`）加载**：跨栈硬件契约对齐、零包袱有效算力寻优与跨栈 `[CONTRACT-ECO]`、编译器与算子库零侵入解耦、两级代价寻优与交错级联组生命周期原子性、准线性编译复杂度、规模自适应静态安全证明与零信任异构 Runtime |
| **`npu-verif-redteam-qa`（v4.6）** | [.agents/skills/npu-verif-redteam-qa/SKILL.md](.agents/skills/npu-verif-redteam-qa/SKILL.md) | **`4.1–4.4` 与 `5.1` 红队加载**：双层验证物理隔离、五条正交第一性原理失效轴递归验证（语义/资源三段拐点/规模与长时域数值悬崖/正交非对角矩阵/集合闭合与暴露面 100% 及瓶颈归因）、Step 0 零源码盲读与空间/时序因果链推演、分波次单向因果核查与跨栈反例攻击 |

## 2. 按角色精准路由的极简启动顺序

1. **`0.1 PM`**：必读本文件 → `agents/pm/0.1_project_manager.md` → `npu-pm-governance`（v2.7）→ `docs/project_plan.md` 与 `docs/engineering_ledger.md`；派工前核对 `scripts/check_workflow.py` 与四波次上游定稿状态。
2. **架构、研发与验证席位（`1.1–1.4 / 2.1a–2.3 / 3.1–3.3 / 4.1–4.4`）**：无需通读 `docs/project_plan.md`；必读 **① 本文件 → ② 本席位手册 `agents/<team>/<seat>.md` → ③ 本域 `SKILL.md`（写/审文档加读 `npu-design-doc` v3.9）→ ④ 当前波次合法输入（Wave 1–3 设计期仅读上游与跨栈设计文档、`.jsonc` 真源及公开契约接口声明文件，禁读存量业务实现体源码；Wave 4 编码期读已冻结详设与公开契约）**；严守会话模式（`--seat <id>` 或 `--reviewer`）。
3. **`5.1` 独立红队（全仓只读）**：必读本文件 → `agents/red_team/5.1_adversarial_reviewer.md` → `npu-verif-redteam-qa`（v4.6）→ `npu-design-doc`（v3.9，审硬件加读 `npu-hw-rtl-physical` v2.9）。

## 3. 全局核心工程约束与自动化门禁
1. **全仓四波次正向推进与分层唯一主笔**：按 **Wave 1（算法与硬件微架构/ISA 基石）→ Wave 2（各域 L1 总设与跨模块 L2 契约总设横向对齐）→ Wave 3（L3 模块详设零包袱寻优与 `[CONTRACT-ECO]` 闭环，收口导出 `--doc-impact` 清单）→ Wave 4（单向代码实现、全席位代码检视与独立盲测）** 顺序推进；日常支持 `1.1+1.2+1.3` 架构联席与 `3.2b+3.2c` 后端贯通（同次合署搭档在组内评审时自动回避）。
2. **“设计文档为因、代码为果”与图表—设计意图—代码严格对齐**：讨论与设计期零源码反推（设计问题仅凭文档答不出即属文档缺漏，须先补文档），严禁受早期原型或旧代码束缚放弃整网有效算力优化；文档配图与规格表必须同真实设计意图及代码实现严格 1:1 对齐（分阶段裁剪须显式标注“当前实现态 vs. 目标态”，禁用“仅作示意”借口），凡发现三者对不上，必须经 `[DIAGRAM-CODE-GAP]` 提请领域架构师评审裁决哪一方有误，再指派对应团队修改图表、设计或代码。
3. **三道独立质量防线**：第一道（独立只读交叉把关 `--reviewer`，覆盖全席位设计文档与代码实现，无自审盲区）→ 第二道（`0.1 PM` 自动化门禁 + `--dump-text` 图面核对 + 可证伪冷启动核验）→ 第三道（`5.1` 红队 Step 0 盲读 + 分波次单向因果与结构化跨栈反例审计）。
4. **自动化门禁硬拦截（Wave 3 收口用 `--doc-impact` 预览影响清单，交付准入凭实跑 `rc=0`）**：
   ```bash
   python3 scripts/audit_svgs.py
   python3 scripts/audit_doc_substance.py <doc.md> --strict-warnings
   python3 scripts/check_workflow.py --doc-impact
   python3 scripts/check_workflow.py --seat <seat> --base <base_ref>
   python3 scripts/check_workflow.py --reviewer --base <pre_review_ref>
   python3 scripts/check_workflow.py --all-llds --check-headers --check-tc-tables
   python3 scripts/run_all_tests.py
   ```
