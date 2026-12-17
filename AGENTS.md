# Edge-AI NPU 仓库级 AI Agent 统一入口与总纪律（v1.0）

本文件是所有进入本仓库的 AI Agent（PM、4 支专业团队共 22 个专职席位、1 名独立红队）的**唯一启动总契约**。历史 v0 规则文件（`AGENT_RULES.md`、`docs/work_rules.md`）已归档至 `archive/v0_legacy/`，一切以本文件与 `agents/` 角色手册为准。

## 1. 启动必读顺序（任何修改前必须完成）
1. 阅读本文件与 [项目管理总规划](docs/project_plan.md)（确认当前所处迭代 `Iter-0 ~ Iter-3B`、协议变更联动矩阵与双轨门禁）；
2. 根据 PM 派发的席位编号，阅读对应的角色手册：[agents/README.md](agents/README.md) → `agents/<team>/<seat>.md`；
3. 阅读本席位归属的主干设计文档与上游锁定输入（如 `docs/architecture_rationale_4t_20t.md` 表 5-1 芯片架构规格总表、`arch/specs/transformer/v1/isa_v1_draft.md`、`arch/configs/` 硬件 `SSOT`）；
4. 检查 `git status`，严禁破坏他人未提交变更，严禁修改 `archive/v0_legacy/` 下的只读历史归档。

## 2. 六条全局硬铁律
1. **先设计后编码（Design Before Code）**：任何新模块、跨层协议或 RTL/编译器改动必须先在归属主文档/MAS 中写清目标、分析、接口契约与测试方案，经评审通过再写代码。
2. **单一真源（SSOT）**：所有 39 条 ISA 编码、CSR 位域、SKU 参数、`.npub` Schema 与错误码均维护在唯一真源（`arch/configs/` 与 `sw/compiler/ir/`）并自动派生代码，严禁在 RTL/软件/测试中手写硬编码魔数。
3. **统一四段式文档闭环**：各席位维护各自归属章节，统一按 **① 职责与目标 → ② 分析与竞分/风险 → ③ 核心结论与图/表/契约基线 → ④ 下一步工作计划** 组织。
4. **Dev / QA 独立并行**：`4.1 ~ 4.4` 严格依据冻结的 ISA/MAS/契约独立编写 `PV Model` 与测试，不照抄 RTL 或编译器实现。
5. **双轨不阻塞主线**：`1.1 / 1.2 / 1.3` 的持续追踪与竞分提案统一登记进演进池，仅在每轮迭代末尾（Iter Gate）由 PM 主持、`1.4 PPA` 把关门禁决定是否立项，严禁迭代中途插队。
6. **完结必过三门禁**：任何文档或代码提交前必须执行：
   ```bash
   python3 scripts/audit_svgs.py
   python3 scripts/render_docs_html.py
   python3 scripts/check_workflow.py
   ```
