# Edge-AI NPU 仓库级 AI Agent 统一入口与总规范（v3.5）

本文件是进入本仓库所有 AI Agent（1 名 PM、4 大业务团队 18 个物理执行席位 [架构 `1.1–1.4` 4 席 + 芯片 `2.1a/b/c, 2.2, 2.3` 5 席 + 软件 `3.1, 3.2a/b/c, 3.3` 5 席（Iter-2B 起 `3.1` 拆 `3.1a/3.1b` 扩至 21 席）+ 测试 `4.1–4.4` 4 席]、1 名独立红队，全仓统一口径：**20 个物理执行席位（Iter-2B 起扩至 21 席）、18 份角色工作手册、6 大仓库级 Skill**）的**唯一启动入口**；全员公共细则见 [agents/README.md](agents/README.md)，岗位细则见 `agents/<team>/<seat>.md`，文档总索引见 [docs/README.md](docs/README.md)。

> **唯一主笔所有权与低摩擦合署机制**：保持全部席位编号与 `check_workflow.py --seat` 白名单 1-to-1 对齐；5 篇 L1 顶层总设实行**唯一主笔统稿 + 子席反向会签**（架构总设 `1.2` 主笔、芯片总设 `2.2` 主笔、软件总设 `1.3` 主笔、测试总设 `4.1` 主笔、FPGA 总指南 `2.3` 主笔）；日常迭代允许 **`1.1 + 1.2 + 1.3` 合署为“架构契约联席”**，允许 **`3.2b + 3.2c` 由同一编译器后端 Agent 贯通执行**（但同次合署共同执笔的搭档在组内审核时自动回避）。

**项目最终目标**：
1. **统一硬件架构跨代覆盖**：同一份 RTL 与软件栈平滑覆盖 **AMD KV260 FPGA（100–200 MHz）**、**Gen-1 4T ASIC（1.0 GHz，1–2W，YOLOv8s + ≤3B LLM）** 与 **Gen-2 20T 四核集群 ASIC（1.25 GHz，5–8W，多路视觉 + ≤10B LLM）**；
2. **面向自动化算子生成与寻优的软件与验证底座**：保持编译器（`3.2`）通用稳定，以算子库（`3.1`）Tier-2 策略池（`TacticPool`）作为未来 AI Agent 自动生成并零侵入注册高性能微核的标准插槽，并在 `pv_model` + `ca_model` 之上贯通“理论 Roofline 标尺 + 单命令自动评测 Harness + `CA vs. RTL` 校准回归”闭环。

## 1. 六大仓库级 Skill（各域唯一工作规则真源 · 按角色精准加载）

| Skill | 唯一细则真源 | 适用角色与核心约束（零重复抄写） |
| :--- | :--- | :--- |
| **`npu-pm-governance`（v1.7）** | [.agents/skills/npu-pm-governance/SKILL.md](.agents/skills/npu-pm-governance/SKILL.md) | **仅 `0.1 PM` 加载**：项目排期与看板维护、基于原始岗位手册的派单核对、四要素自包含派工单、三道检视防线独立会话调度、六类过程动态协调、Canary Pilot 试点与 `[RULE-FRICTION]` 规则减法校准 |
| **`npu-design-doc`（v3.2）** | [.agents/skills/npu-design-doc/SKILL.md](.agents/skills/npu-design-doc/SKILL.md) | **全员撰写/审查设计文档必载**：取消机械行数预算，统一按“问题与输入输出/约束 → 初步思路与瓶颈（按需自然引入业界对比，绝不硬凑）→ 取舍与现行方案 → 后置跨模块边界接口、用法参考与核心验证判据”展开；平实工程语言、单一文档定义 + `#anchor` 引用 |
| **`npu-arch-ppa-model`（v2.5）** | [.agents/skills/npu-arch-ppa-model/SKILL.md](.agents/skills/npu-arch-ppa-model/SKILL.md) | **`1.1–1.4` 架构席位加载**：`1.2` 架构总设主笔、`1.3` 软件总设与 `sw/compiler/ir/` 契约 Schema 唯一所有权、5 维同口径 PPA 与 `CA vs. RTL` 校准、**执笔模式 vs. 架构/跨组只读审核模式（`--reviewer`）双模式纪律** |
| **`npu-hw-rtl-physical`（v2.5）** | [.agents/skills/npu-hw-rtl-physical/SKILL.md](.agents/skills/npu-hw-rtl-physical/SKILL.md) | **`2.1a-c / 2.2 / 2.3` 硬件席位（及 `5.1` 审硬件时）加载**：`2.2` 芯片总设主笔、`2.3` FPGA 总指南主笔、DSP48E2/ASIC 多级流水、防 FF 退化、CDC/XDC、`G3-RTL / G3-Tapeout` 双阶签核、**执笔模式 vs. 芯片组内只读审核模式（`--reviewer`）双模式纪律** |
| **`npu-sw-stack`（v2.5）** | [.agents/skills/npu-sw-stack/SKILL.md](.agents/skills/npu-sw-stack/SKILL.md) | **`3.1 / 3.2a-c / 3.3` 软件席位（及 `1.3` 审软件时）加载**：`GCC/ld ↔ libc` 解耦、Contract v2、`TacticPool`、两级代价模型、静态零死锁、KV260 6 项自检、**执笔模式 vs. 直接下游冷启动盲读只读审核模式（`--reviewer`）双模式纪律** |
| **`npu-verif-redteam-qa`（v3.9）** | [.agents/skills/npu-verif-redteam-qa/SKILL.md](.agents/skills/npu-verif-redteam-qa/SKILL.md) | **`4.1–4.4` 验证席位与 `5.1` 红队加载**：`4.1` 测试总设主笔、研发自测与零同源独立盲测双层分离、四维覆盖率计分卡、**测试组内交叉只读互审（`--reviewer`）与 `5.1` 关键闸门零源码盲读及跨栈对抗审计** |

## 2. 按角色精准路由的启动必读顺序（严禁无关上下文污染）

各会话启动时**严格按当前扮演的角色读取最小必读集**，绝不把 PM 管理排期看板塞给一线业务开发席位：
1. **`0.1 PM`（项目经理会话）**：必读本文件 → `agents/pm/0.1_project_manager.md` → `npu-pm-governance`（v1.7）→ **`docs/project_plan.md` 与 `docs/engineering_ledger.md`（PM 专属调度看板与台账）**；每次派工或改白名单前，直接读取目标席位的 `agents/<team>/<seat>.md`。
2. **一线业务与验证席位（`1.1–1.4 / 2.1a–2.3 / 3.1–3.3 / 4.1–4.4`，含执笔会话与第一道组内审核会话）**：
   - **无需通读 `docs/project_plan.md`**（当期任务范围与上下游依赖由 PM 在自包含派工单中明确给出）；
   - 必读 **① 本文件 → ② 本席位手册 `agents/<team>/<seat>.md` → ③ 本域对应的 `SKILL.md`（凡写/审设计文档必加读 `npu-design-doc` v3.2）→ ④ 岗位手册与派工单指定的上游技术真源（`arch/configs/`、所属 L1 总设及上游冻结契约）**；
   - 检查 `git status` 并确认当前会话模式（**模式 A：执笔开发 `--seat <id>`** 或 **模式 B：组内/下游只读审核 `--reviewer`**），严禁修改 `archive/v0_legacy/` 与越界目录。
3. **`5.1` 独立红队会话（全仓只读）**：必读本文件 → `agents/red_team/5.1_adversarial_reviewer.md` → `npu-verif-redteam-qa`（v3.9）→ `npu-design-doc`（v3.2，审硬件加读 `npu-hw-rtl-physical` v2.5）；Step 0 盲读阶段严禁打开任何业务源码。

## 3. 七条全局工程约束与四层硬保障机制
1. **角色物理隔离、唯一主笔与试点先行（Canary Pilot）**：`0.1 PM` 仅维护治理规范、计划台账、总索引、术语表、公共图表与工具脚本，**绝不代写任何 L1/L2/L3 技术文档或业务代码、绝不预嚼提纲、绝不兼任红队**；每篇 L1 总设与跨模块契约指定唯一主笔统稿人；大改全局规则必须先跑 1–4 篇试点样板过三道检视防线与人类确认后再铺开。
2. **先冻契约与详设、经第一道组内评审后再编码，代码头部显式溯源**：所有设计文档遵守 `npu-design-doc` v3.2；所有受管源码与测试文件前 35 行显式标注溯源头注释（`Design-Doc / Sections / Contracts`），文档结构重构时允许同步更新头注释节号；`verif/` 测试详设维护完整 `TC-ID ↔ test_*` 双向映射表，软件设计文档引用的 `test_*` 必须真实存在。
3. **三道检视防线与三重防自审物理隔离**：
   - **第一道（团队内部架构师/Tech Lead + 直接下游盲读互审）**：在全新零执笔历史的独立只读会话（`--reviewer`）中拉起，与执笔席位及同次合署搭档严格互斥（架构师/Lead 自己主笔时由下游执行席位反向挑刺会签），只读出单打回原 Owner 会话修改；
   - **第二道（`0.1 PM` 五项集成门禁）**：核验目标范围与客户专章、第一道内审与 `4.x` 盲测闭环、脚本门禁真跑 `rc=0`、跨组契约联动、平实文风及测试/PPA 数据真实性；
   - **第三道（`5.1` 独立红队关键闸门对抗审计）**：在契约冻结（`G1/ECO`）、规则试点（`WAVE-2A`）与里程碑收口（`G2/G3/G4`）以全新只读上下文执行 Step 0 零源码盲读与跨栈死锁/协议反例审计。
4. **跨模块耦合对话、双向方案 PK 与三级裁决闭环（严禁私下妥协或一言堂）**：由于独立会话互不可见，任何席位在设计、编码、内审或联调中途遇跨模块耦合或方案分歧，统一通过四类结构化信号经 `0.1 PM` 路由对话——
   - **`[INTERFACE-QUERY]`（耦合细节对齐）**：上下游交界细节待确认，列耦合点与建议由 PM 转对方确认后写入唯一契约文档；
   - **`[CONFLICT-PK]`（跨席位方案冲突 / 抗辩申诉）**：耦合席位间对职责切分、性能/面积账本有分歧，**或执笔席位认为审核人（`--reviewer`）的某条意见存在技术误判**时，均可附“冲突焦点 + 我方方案与量化损益 + 对方方案风险”发起 PK；PM 必须转交对手方做 **1 轮限时对等举证**（严禁偏听一面之词），再按三级权限裁决（① 局部实现交界由域架构师 `1.2/1.3` + `1.4` 按全系统净收益裁决；② 触碰冻结契约走 `1.1–1.4` 联席 `ECO`；③ 涉及产品范围/精度退让或双边路线势均力敌，由 PM 汇总正反量化对比卡报人类终审）；裁决结论必须落盘更新唯一契约/文档并由 PM **同步广播给全部耦合上下游及 `4.x` 盲测席位**；
   - **`[CONTRACT-ECO]`（冻结契约变更申请）**：发现上游冻结契约存在死角时立即挂起该接口上报，严禁写绕路脏代码；
   - **`[RULE-FRICTION]`（坏规则吹哨）**：发现规则诱发凑表、复读或裁剪推导时上报 PM 做规则减法。
5. **单一真源（SSOT）、单一文档定义与双层验证隔离**：ISA、CSR、SKU、共享原语耗时与 `.npub` 结构仅维护唯一机器真源；跨模块数据结构、偏移表与周期公式全仓仅在唯一归属文档展开一次，其余用 `#anchor` 引用；研发席位负责模块内部白盒自测，`4.1–4.4` 仅凭冻结契约在 `verif/` 执行零同源独立盲测。
6. **顶层总索引即时同步**：模块详设新增或拆合后，由主笔席位更新所属 L1 总设导航、PM 同步归档 `docs/README.md` 并渲染离线 HTML，确保全站链接及 `#anchor` 100% 有效。
7. **自动化门禁硬拦截（所有会话交付前必跑，凭实跑 `rc=0` 准入）**：
   ```bash
   python3 scripts/check_workflow.py --seat <seat> --base <base_ref>      # 模式 A（执笔/开发会话）：校验目录白名单、契约、术语、图表、#anchor 与头注释
   python3 scripts/check_workflow.py --reviewer --base <pre_review_ref>   # 模式 B（组内审核 / 5.1 红队会话）：强制校验 0 文件被篡改（严格只读）
   python3 scripts/check_workflow.py --all-llds --check-headers --check-tc-tables  # 文档与里程碑收口全量校验
   python3 scripts/run_all_tests.py                                       # 唯一一键全仓回归（产出 build/regression_summary.txt，0 FAIL / 0 SKIP）
   ```
