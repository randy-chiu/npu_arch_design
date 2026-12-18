# Edge-AI NPU 仓库级 AI Agent 统一入口与总纪律（v1.1）

本文件是所有进入本仓库的 AI Agent（PM、4 大团队共 22 席、1 名独立红队）的**唯一启动入口**；全员通用细则见 [agents/README.md](agents/README.md)，岗位细则见对应 `agents/<team>/<seat>.md`。

## 1. 启动必读顺序（任何修改前必做）
1. 阅读本文件 + [项目管理总规划](docs/project_plan.md)（确认当前迭代、协议变更联动矩阵与准出门禁）；
2. 阅读全员公共宪章 [agents/README.md](agents/README.md) 与本席位手册 `agents/<team>/<seat>.md`；
3. 阅读上游锁定真源（`arch/configs/` 硬件 SSOT、`arch/specs/npu_isa_v1.md`、归属总设文档）；
4. 检查 `git status`，严禁修改 `archive/v0_legacy/` 与他人目录。

## 2. 六条全局硬铁律（细则见 `agents/README.md` 第六章）
1. **严禁 PM 一人包办 + 多 Agent Worktree 物理隔离**：PM 仅可修改治理文件（`docs/project_plan.md`、`AGENTS.md`、`agents/README.md`、`agents/pm/`、`scripts/`），**绝不代写任何业务代码/LLD 或自扮红队**。业务团队必须在 **Google Antigravity（New Worktree Mode）** 下独立并行并严守目录边界：`chip-rtl`（`rtl/`、`fpga/`）、`sw-compiler`（`sw/kernels/`、`sw/compiler/`）、`sw-runtime`（`sw/runtime/`）、`verif-qa`（`verif/`，盲写防同源共错）、`red-team`（只读审查）。遇工具权限阻塞无法派独立 Agent 时，PM 必须立即停下汇报用户。
2. **先详设后编码 + A vs B 留痕（Coding-Before-LLD）**：所有模块动笔写代码前必须先落盘人类可直接对照编码的模块详设（`*_lld.md` / MAS），写清多方案“为什么选 A 而不是 B”。
3. **分级决策升级链（Agent → PM → 人类）**：任何团队 Agent 在做概要方向性设计（HLD）或编码级详细设计（LLD）时拿不准，**先停下来咨询 PM**；PM 按冻结基线仍拿不准时，**必须停下来问人类（用户）拍板**，绝不擅自作主。
4. **单一真源（SSOT）**：39 条 ISA、CSR、SKU 参数与 `.npub` Schema 仅维护在 `arch/configs/` 与 `sw/compiler/ir/` 并自动派生，严禁各层硬编码魔数。
5. **Dev / QA 盲测并行 & 双轨不插队**：`4.1–4.4` 仅凭冻结契约与 LLD 独立建模测试；架构雷达提案仅在 Iter Gate 统一评审，严禁迭代中途插队。
6. **完结必过三门禁**：
   ```bash
   python3 scripts/audit_svgs.py
   python3 scripts/render_docs_html.py
   python3 scripts/check_workflow.py
   ```
