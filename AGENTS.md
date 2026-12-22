# Edge-AI NPU 仓库级 AI Agent 统一入口与总纪律（v2.4）

本文件是进入本仓库所有 AI Agent（1 名 PM、4 大业务团队 18 个物理执行席位 [芯片 `2.1a/b/c, 2.2, 2.3` 5 席 + 架构 `1.1–1.4` 4 席 + 软件 `3.1, 3.2a/b/c, 3.3` 5 席（Iter-2B 起 `3.1` 拆 `3.1a/3.1b`）+ 测试 `4.1–4.4` 4 席]、1 名独立红队，当前共 **20 个物理执行席位 / 18 份岗位手册**）的**唯一启动入口**；全员公共细则见 [agents/README.md](agents/README.md)，岗位细则见 `agents/<team>/<seat>.md`，文档总索引见 [docs/README.md](docs/README.md)。

**项目最终目标**：
1. **统一硬件架构跨代覆盖**：同一份 RTL 与软件栈平滑覆盖 **AMD KV260 FPGA（100–200 MHz）**、**Gen-1 4T ASIC（1.0 GHz，1–2W，YOLOv8s + ≤3B LLM）** 与 **Gen-2 20T 四核集群 ASIC（1.25 GHz，5–8W，多路视觉 + ≤10B LLM）**；
2. **面向自动化算子生成与寻优的软件与验证底座**：保持编译器（`3.2`）通用稳定，以算子库（`3.1`）Tier-2 策略池（`TacticPool`）作为未来 AI Agent 自动生成并零侵入注册高性能微核的标准插槽，并在 `pv_model` + `ca_model` 之上贯通“理论 Roofline 标尺 + 单命令自动评测 Harness + `CA vs. RTL` 校准回归”闭环。

## 1. 六大仓库级 Skill（各域唯一细则真源 · 按任务域强制激活）

| Skill | 唯一细则真源 | 负责目标与核心内容（零重复抄写） |
| :--- | :--- | :--- |
| **`npu-pm-governance`（v1.0）** | [.agents/skills/npu-pm-governance/SKILL.md](.agents/skills/npu-pm-governance/SKILL.md) | `0.1 PM` 全生命周期治理：终极与阶段目标拆解、当期任务/边界/量化规则、五维根因归因与模型上限工程绕过、测试充分度四列强对账与反虚假测试、跨团队冲突识别与 4 类升级人类红线 |
| **`npu-design-doc`（v2.4）** | [.agents/skills/npu-design-doc/SKILL.md](.agents/skills/npu-design-doc/SKILL.md) | 人类可读的 Coding-Ready 详设：自顶向下第一性原理递归结构、**跨模块契约精确数据结构先于编码 + 全目标纸面走查**、**5 要素 Coding-Ready 单表 `TC-ID` 测试规格**、先图后文、软件详设强制 6 要素张量切分几何 SVG |
| **`npu-hw-rtl-physical`（v2.1）** | [.agents/skills/npu-hw-rtl-physical/SKILL.md](.agents/skills/npu-hw-rtl-physical/SKILL.md) | FPGA + ASIC 通用物理可实现性：DSP48E2/ASIC 多级流水、无异步复位数据通路与 X 态隔离、SRAM 防 FF 退化、CDC/XDC、ASIC 宏/DFT、Yosys `ltp` 与 CA 同步 |
| **`npu-arch-ppa-model`（v2.1）** | [.agents/skills/npu-arch-ppa-model/SKILL.md](.agents/skills/npu-arch-ppa-model/SKILL.md) | 架构与契约治理：SSOT、数值微规范、三轴语义版本、**HW→SW 影响范围矩阵（表 2-2）**与四方联动、5 维同口径 PPA、Roofline 理论上限与 `CA vs. RTL` 校准纪律 |
| **`npu-sw-stack`（v2.1）** | [.agents/skills/npu-sw-stack/SKILL.md](.agents/skills/npu-sw-stack/SKILL.md) | 软件全栈工程：**`GCC/ld ↔ libc` 解耦、5 项白盒契约、Tier-1/Tier-2 `TacticPool`、`TensorBinding` 与共享原语耗时库 + CA 标定缓存**、混合精度、静态零死锁、KV260 6 项真板自检 |
| **`npu-verif-redteam-qa`（v3.2）** | [.agents/skills/npu-verif-redteam-qa/SKILL.md](.agents/skills/npu-verif-redteam-qa/SKILL.md) | 独立盲测与两层独立审查：四维量化充分度计分卡、单命令自动评测 Harness、六大非功能检查、**第一层（Doc ↔ Code 一致性 + 5 要素测试规格 + 反“合法化已知局限”）+ 第二层（全局四向审计 + 面向未来复杂形态的零侵入契约可扩展性原型压测）** |

## 2. 启动必读顺序（任何修改前必做）
1. 阅读本文件 + [全仓文档总索引](docs/README.md) + [项目管理总规划](docs/project_plan.md)（确认当前迭代、表 2-1/2-2 联动矩阵与准入检查）；
2. 阅读本席位手册 `agents/<team>/<seat>.md` 与本任务域对应的 **Skill**（凡撰写/重构/审查设计文档必读 `npu-design-doc` v2.2）；
3. 阅读上游锁定真源（`arch/configs/`、`arch/specs/npu_isa_v1.md`、归属顶层总设）；
4. 检查 `git status`，严禁修改 `archive/v0_legacy/` 与他人目录。

## 3. 七条全局团队铁律
1. **角色隔离与 Worktree 并行**：PM（`0.1`）仅改治理/规范/总索引/脚本（`AGENTS.md`、`README.md`、`agents/`、`.agents/`、`docs/project_plan.md`、`docs/README.md`、`docs/*_master.md`、`docs/assets/`、`scripts/`），**绝不代写业务代码/LLD 或自扮红队**；业务团队必须在独立 Worktree 并行并严守目录白名单；红队与架构审计（`5.1`）严格只读。遇工具权限阻塞无法派独立 Agent 时，PM 立即停下汇报用户。
2. **先冻契约与详设、经红队前置审验后再编码，代码头部显式溯源**：所有详设严格执行 `npu-design-doc` v2.3；**凡涉及跨模块/跨席位接口（如 `3.1 ↔ 3.2b ↔ 3.2c`），必须先由架构师（`1.2/1.3`）在文档与契约中冻结精确的数据结构字段表、双向参数流与未来复杂形态（4D Conv/Halo、2-Pass 归约、Attention、多消费者分支）纸面走查，并经 `5.1` 前置审验无返工隐患后，方准派发编码**；所有源码与测试代码文件（`.sv/.v/.py/.c/.h/.cpp/.hpp`，空 `__init__.py` 除外）必须在文件前 35 行内显式标注设计文档溯源头注释（`Design-Doc`、`Sections`、可选 `Contracts`），且测试设计/模块 LLD 必须维护完整的 `TC-ID ↔ 测试函数 ↔ 判据` 映射总表；编码发现文档未写清或契约不足时，必须先反向推动修订文档与契约，严禁在代码中临场发明简化签名或硬编码妥协。
3. **分级决策升级链与禁止代码静默妥协（Agent → PM → 人类）**：凡涉及算法策略选型、可配置开关范围、架构边界或关键取舍拿不准，或编码时发现上游冻结契约与本模块需求冲突，**严禁在代码中通过注释妥协绕过**；必须立即停下上报 PM，无冻结基线时由 PM 整理备选方案请人类拍板并触发契约修订。
4. **单一真源（SSOT）**：39 条 ISA、CSR、SKU 参数、基础硬件原语耗时参数与 `.npub` Schema 均仅维护唯一真源并自动派生或共享调用，严禁各层硬编码魔数或维护多套独立漂移的周期公式。
5. **Dev / QA 盲测并行与两层独立审查**：`4.1–4.4` 仅凭冻结契约在 `verif/` 盲测并交付四维充分度计分卡；每次模块设计与编码交付必须通过**第一层（模块级 Doc ↔ Code 一致性审查）**，契约修订与里程碑收口必须通过**第二层（全局跨边界四向架构审计 + 跨模块边界反例验证）**；架构雷达提案仅在 `Iter Gate` 统一评审。
6. **顶层总设即时归档**：每轮任意模块详设落盘后，PM 第一时间将其链接归档进所属顶层总设入口表并纳入离线 HTML 渲染，确保总设与子详设口径 100% 同步。
7. **完结必过一键全仓回归与工作流检查（严禁未实跑即更新 `project_plan.md` 全绿台账）**：
   ```bash
   python3 scripts/run_all_tests.py               # 唯一一键全仓回归入口（产出 build/regression_summary.txt 签核证据，0 FAIL / 0 SKIP）
   python3 scripts/check_workflow.py --seat <seat> --base main   # 业务分支合入前另跑目录越界、契约、文档规范与改动源码头溯源检查
   python3 scripts/check_workflow.py --all-llds --check-headers  # 迭代收口与红队签核加跑全仓源码/测试头部文档溯源校验
   ```
   - 任何席位（含 PM）**严禁**仅凭局部单测全绿即更新 `docs/project_plan.md` 全栈验收台账；`5.1` 独立红队签核代码或检查脚本变更前必须亲自实跑 `python3 scripts/run_all_tests.py` 并核验 `rc=0`。
