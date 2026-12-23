# Edge-AI NPU 仓库级 AI Agent 统一入口与总纪律（v3.1）

本文件是进入本仓库所有 AI Agent（1 名 PM、4 大业务团队 18 个物理执行席位 [芯片 `2.1a/b/c, 2.2, 2.3` 5 席 + 架构 `1.1–1.4` 4 席 + 软件 `3.1, 3.2a/b/c, 3.3` 5 席（Iter-2B 起 `3.1` 拆 `3.1a/3.1b` 扩至 21 席）+ 测试 `4.1–4.4` 4 席]、1 名独立红队，全仓统一口径：**20 个物理执行席位（Iter-2B 起扩至 21 席）、18 份角色工作手册、6 大仓库级 Skill**）的**唯一启动入口**；全员公共细则见 [agents/README.md](agents/README.md)，岗位细则见 `agents/<team>/<seat>.md`，文档总索引见 [docs/README.md](docs/README.md)。

> **日常低摩擦合署执行机制**：保持全部席位编号与 `check_workflow.py --seat` 白名单 100% 兼容；日常迭代中允许 **`1.1 + 1.2 + 1.3` 合署为“架构契约联席”**（仅在 SSOT / ISA / 冻结 IR 契约变更或 `Iter Gate` 时唤醒），并允许 **`3.2b + 3.2c` 由同一编译器后端 Agent 贯通执行**以降低跨席位同步开销。

**项目最终目标**：
1. **统一硬件架构跨代覆盖**：同一份 RTL 与软件栈平滑覆盖 **AMD KV260 FPGA（100–200 MHz）**、**Gen-1 4T ASIC（1.0 GHz，1–2W，YOLOv8s + ≤3B LLM）** 与 **Gen-2 20T 四核集群 ASIC（1.25 GHz，5–8W，多路视觉 + ≤10B LLM）**；
2. **面向自动化算子生成与寻优的软件与验证底座**：保持编译器（`3.2`）通用稳定，以算子库（`3.1`）Tier-2 策略池（`TacticPool`）作为未来 AI Agent 自动生成并零侵入注册高性能微核的标准插槽，并在 `pv_model` + `ca_model` 之上贯通“理论 Roofline 标尺 + 单命令自动评测 Harness + `CA vs. RTL` 校准回归”闭环。

## 1. 六大仓库级 Skill（各域唯一细则真源 · 按任务域强制激活）

| Skill | 唯一细则真源 | 负责目标与核心内容（零重复抄写） |
| :--- | :--- | :--- |
| **`npu-pm-governance`（v1.3）** | [.agents/skills/npu-pm-governance/SKILL.md](.agents/skills/npu-pm-governance/SKILL.md) | `0.1 PM` 全生命周期治理：20 席与合署机制、**Canary Pilot 样板试毒门禁**、**`[RULE-FRICTION]` 反古德哈特规则双向校准**、`G3-RTL / G3-Tapeout` 双阶门禁、`project_plan` 与 `engineering_ledger` 动静分离 |
| **`npu-design-doc`（v3.1）** | [.agents/skills/npu-design-doc/SKILL.md](.agents/skills/npu-design-doc/SKILL.md) | **第一性原理人机双优设计文档**：L1(`120–260` 一页全景心智模型)/L2(`280–450`)/L3(`350–580`) 双向篇幅护栏、顶部 15 行《模块契约速查卡》、“硬约束→按需权衡→单一现行冻结规格（立新废旧）→5 要素 `TC-ID`”、`❌/✅` 防呆条与单一文档定义 |
| **`npu-hw-rtl-physical`（v2.2）** | [.agents/skills/npu-hw-rtl-physical/SKILL.md](.agents/skills/npu-hw-rtl-physical/SKILL.md) | FPGA + ASIC 通用物理可实现性：DSP48E2/ASIC 多级流水、无异步复位与 X 态隔离、SRAM 防 FF 退化、CDC/XDC、ASIC 宏/DFT、Yosys `ltp` 与 **`G3-RTL / G3-Tapeout`** 双阶签核 |
| **`npu-arch-ppa-model`（v2.2）** | [.agents/skills/npu-arch-ppa-model/SKILL.md](.agents/skills/npu-arch-ppa-model/SKILL.md) | 架构契约与 PPA 治理：SSOT、数值微规范、三轴语义版本、**HW→SW 影响范围矩阵（表 2-2）**与四方联动、5 维同口径 PPA、Roofline 标尺与 `CA vs. RTL` 校准纪律 |
| **`npu-sw-stack`（v2.2）** | [.agents/skills/npu-sw-stack/SKILL.md](.agents/skills/npu-sw-stack/SKILL.md) | 软件全栈工程：**`GCC/ld ↔ libc` 解耦、5 项白盒契约、`TacticPool`、`TensorBinding`、共享原语库 + CA 标定缓存**、混合精度、静态零死锁、KV260 6 项自检与 `Post-G2-Board` 生态边界 |
| **`npu-verif-redteam-qa`（v3.5）** | [.agents/skills/npu-verif-redteam-qa/SKILL.md](.agents/skills/npu-verif-redteam-qa/SKILL.md) | 独立盲测与两层独立审查：C++17 Verilator Harness + 内联 `Axi4ProtocolChecker` + Python `unittest`、四维覆盖率计分卡、**第一层（Step 0 零源码盲读 + Doc↔Code）+ 第二层（跨层零重定义 + 全局四向审计 + 规则健康度元审计）** |

## 2. 启动必读顺序（任何修改前必做）
1. 阅读本文件 + [全仓文档总索引](docs/README.md) + [项目管理总规划](docs/project_plan.md)（确认当前迭代、表 2-1/2-2 联动矩阵、Open Backlog 与准入检查）；
2. 阅读本席位手册 `agents/<team>/<seat>.md` 与本任务域对应的 **Skill**（凡撰写/重构/审查设计文档必读 `npu-design-doc` v3.1）；
3. 阅读上游锁定真源（`arch/configs/`、`arch/specs/npu_isa_v1.md`、归属顶层总设及目标详设顶部《模块契约速查卡》指向的契约）；
4. 检查 `git status`，严禁修改 `archive/v0_legacy/` 与他人目录。

## 3. 七条全局团队铁律
1. **角色隔离、Worktree 并行与样板试毒（Canary Pilot）**：PM（`0.1`）仅改治理/规范/总索引/L1 总设/脚本（`AGENTS.md`、`README.md`、`agents/`、`.agents/`、`docs/project_plan.md`、`docs/engineering_ledger.md`、`docs/README.md`、`docs/architecture_rationale_4t_20t.md`、`docs/microarchitecture_core_detail.md`、`docs/*_master.md`、`docs/glossary.md`、`docs/fpga_bringup.md`、`docs/chip_parameterized_spec.md`、`docs/assets/`、`scripts/`），**绝不代写业务代码/LLD 或自扮红队**；业务团队必须在独立 Worktree 并行并严守目录白名单；红队与架构审计（`5.1`）严格只读。凡大改全局文档/编码风格规则，必须先跑 1–4 篇 Canary Pilot 样板并过 `5.1` 零源码盲读与人类检阅，严禁未经试毒全仓一锅刷。
2. **先冻契约与详设、经红队盲读审验后再编码，代码头部显式溯源**：所有设计文档严格执行 `npu-design-doc` v3.1（第一性原理推导闭环 + 立新废旧单一现行接口 + 精确冻结原型）；**凡涉及跨模块/跨席位接口，必须先由架构契约联席（`1.1–1.3`）在唯一权威文档与契约中冻结精确数据结构与未来复杂形态纸面走查，经 `5.1` 前置审验（含 Step 0 零源码盲读）无返工隐患后方准编码**；所有受管源码与测试文件（`.sv/.v/.py/.c/.h/.cpp/.hpp`，空 `__init__.py` 除外）必须在文件前 35 行内显式标注设计文档溯源头注释（`Design-Doc`、`Sections`、可选 `Contracts`），且对应详设必须维护唯一 5 要素 `TC-ID ↔ 测试函数 ↔ 判据` 映射总表。
3. **分级决策升级链、禁止静默妥协与挑战坏规则吹哨权（`[RULE-FRICTION]`）**：凡涉及算法策略选型、架构边界或关键取舍拿不准，或发现上游冻结契约冲突，**严禁在代码中通过注释妥协绕过**，立即停下上报 PM（无冻结基线时由 PM 请人类拍板）；若任何席位或 `5.1` 发现某条 Skill 规则迫使机械凑表、跨篇复读或损害第一性原理清晰度，**严禁迎合凑数**，必须以 `[RULE-FRICTION]` 上报 PM 修正规则。
4. **单一真源（SSOT）与单一文档定义**：39 条 ISA、CSR、SKU 参数、基础硬件原语耗时参数与 `.npub` Schema 均仅维护唯一机器真源；跨模块数据结构/偏移表/周期公式/爆炸半径矩阵全仓仅在唯一权威文档展开，其余文档以精确 `#anchor` 超链接引用。
5. **Dev / QA 盲测并行与两层独立审查**：`4.1–4.4` 仅凭冻结契约在 `verif/` 盲测并交付四维充分度计分卡；模块/文档交付先过**第一层（Step 0 零源码盲读 + Step 1 Doc ↔ Code 一致性审查）**，契约修订、样板试毒与里程碑收口过**第二层（全局四向审计 + 跨层级零重定义审查 + 边界反例验证 + 规则健康度元审计）**。
6. **顶层总设即时归档**：每轮任意模块详设落盘后，PM 第一时间将其链接归档进所属顶层总设路由表并纳入离线 HTML 渲染，确保总设与子详设口径及 `#anchor` 100% 有效同步。
7. **完结必过一键全仓回归与工作流检查（严禁未实跑即更新全绿台账）**：
   ```bash
   python3 scripts/run_all_tests.py               # 唯一一键全仓回归入口（产出 build/regression_summary.txt，0 FAIL / 0 SKIP）
   python3 scripts/check_workflow.py --seat <seat> --base main   # 业务分支合入前检查目录越界、契约、#anchor 链接、文档规范与源码头溯源
   python3 scripts/check_workflow.py --all-llds --check-headers --check-tc-tables  # 收口与红队签核全量检查
   ```
   - 任何席位（含 PM）**严禁**仅凭局部单测全绿即更新全栈验收台账；`5.1` 独立红队签核前必须亲自实跑 `python3 scripts/run_all_tests.py` 并核验 `rc=0`。
