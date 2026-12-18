# Edge-AI NPU 仓库级 AI Agent 统一入口与总纪律（v1.3）

本文件是所有进入本仓库的 AI Agent（PM、4 大团队共 22 席、1 名独立红队）的**唯一启动入口**；全员通用细则见 [agents/README.md](agents/README.md)，岗位细则见对应 `agents/<team>/<seat>.md`，全仓文档总入口见 [docs/README.md](docs/README.md)。

## 1. 启动必读顺序（任何修改前必做）
1. 阅读本文件 + [全仓设计文档总索引](docs/README.md) + [项目管理总规划](docs/project_plan.md)（确认当前迭代、协议变更联动矩阵与准出门禁）；
2. 阅读全员公共宪章 [agents/README.md](agents/README.md) 与本席位手册 `agents/<team>/<seat>.md`；
3. 阅读上游锁定真源（`arch/configs/` 硬件 SSOT、`arch/specs/npu_isa_v1.md`、归属总设文档）；
4. 检查 `git status`，严禁修改 `archive/v0_legacy/` 与他人目录。

## 2. 七条全局硬铁律（细则见 `agents/README.md` 第六章）
1. **严禁 PM 一人包办 + 多 Agent Worktree 物理隔离**：PM 仅可修改治理文件（`docs/project_plan.md`、`docs/README.md`、`README.md`、`AGENTS.md`、`agents/`、`scripts/`），**绝不代写任何业务代码/LLD 或自扮红队**。业务团队必须在 **Google Antigravity（New Worktree Mode）** 下独立并行并严守目录边界：`chip-rtl`（`rtl/`、`fpga/`）、`sw-compiler`（`sw/kernels/`、`sw/compiler/`）、`sw-runtime`（`sw/runtime/`）、`verif-qa`（`verif/`，盲写防同源共错）、`red-team`（只读审查）。遇工具权限阻塞无法派独立 Agent 时，PM 必须立即停下汇报用户。
2. **Human-First 先详设后编码 + 三段式架构推导 + 严禁代码倾倒（Anti-Code-Dump）**：
   - **独立席位独立文档**：凡分工已拆分为多席位/多子系统的模块（如编译器 `3.2a` 前端与量化 / `3.2b` 调度与 L1 / `3.2c` 代码生成、测试 `4.1–4.4` 等），**必须按独立席位/子模块分别落盘独立详设文档**，严禁合班大杂烩。
   - **强制三段式叙事与平实专业的深透表达**：每份模块详设必须默认读者无该子域前置背景（把前因后果、直觉类比、两级分块/异步并发机理、每个阶段产出的真实 IR 数据结构实例与 1 个端到端手算走查全部讲透，读完即可据此开发），**但正式生成的设计文档标题、表头与正文中严禁对读者写“初学者/零基础/小白/必背”等说教字眼**，保持专业克制的工业级工程文档语态；矩阵乘维度顺序全仓强制统一为 **`(M, K, N)`**（对齐 `M0×K0×N0 = 16×8×16`：`A[M,K] × B[K,N] = C[M,N]`），严禁混写 `(M, N, K)`。
   - **严禁代码倾倒（Anti-Code-Dump）**：**禁止**把整段 `.h` 头文件样板（`#ifndef`/`#include`）、整排 `def ...` 函数桩清单或超过 20–30 行的可编译实现代码塞进设计文档；仅允许精炼概念片段/核心伪代码（单块 ≤20 行、整篇代码占比 <15%）。
3. **分级决策升级链（Agent → PM → 人类，严禁擅自拍板算法/策略）**：任何团队 Agent 在做概要方向性设计（HLD）或编码级详细设计（LLD）时，凡涉及**算法策略选型、用户可配置开关范围（如量化粒度 Per-Tensor/Per-Channel、对称/非对称、校准算法）、架构边界或取舍**拿不准的，**必须先停下来咨询 PM**；PM 按冻结基线仍未明确锁定的，**必须整理备选方案请人类（用户）拍板**，严禁 Agent 或 PM 自行替用户选死单一方案。
4. **单一真源（SSOT）**：39 条 ISA、CSR、SKU 参数与 `.npub` Schema 仅维护在 `arch/configs/` 与 `sw/compiler/ir/` 并自动派生，严禁各层硬编码魔数。
5. **Dev / QA 盲测并行、验证充分度硬门禁 & 双轨不插队**：
   - **独立分工**：`4.1–4.4` 仅凭冻结契约与 LLD 在 `verif/` 独立盲测；Dev 团队（`2.x/3.x`）在各自目录写模块自测并修复 QA 暴露的缺陷；PM 绝不代写测试用例。
   - **反“全绿即充分”铁律（Iter-1 深刻复盘新增）**：“测试 100% PASS”绝不等于验证充分！任何迭代准出必须同步交付 **量化验证充分度计分卡**：① **RTL 真实代码覆盖率**（Verilator `--coverage-line --coverage-toggle` 实测数据，严禁黑盒）；② **100% 当轮 ISA 指令 & 硬件特性 RTL 命中矩阵**（禁止单模板 ISG 遗漏已实现指令、嵌套循环、`pp_xor` 或多管道并发重叠）；③ **100% 硬件异常/故障必须实打 RTL**（严禁只跑 `PVModel` 冒充硬件异常闭环）；④ **按模块隔离 L1 UT**（严禁仅用顶层冒烟替代 7 模块边界单测）。缺任一项，`5.1 红队` 直接 `BLOCK`，PM 严禁签核。
   - **双轨不插队**：架构雷达提案仅在 Iter Gate 统一评审，严禁迭代中途插队。
6. **各域顶层总设文档即时归档铁律**：每轮任意 Agent 的模块级详设文档完成后，PM **必须第一时间**将其以可点击链接就近归档进**所属顶层头部总设文档**的模块入口表中——`1.x` 归档进 `docs/architecture_rationale_4t_20t.md`、`2.1/2.2` 归档进 `docs/chip_design_master.md`、`2.3` 归档进 `docs/fpga_bringup.md`、`3.1–3.3` 归档进 `docs/software_design_master.md`、`4.1–4.4` 归档进 `docs/test_design_master.md`——并同步由 `scripts/render_docs_html.py` 纳入离线 HTML 渲染（由 `scripts/check_workflow.py` 强制门禁校验），让人类从原有几大头部入口点进去即可直达各自模块全部详设。
7. **完结必过三门禁**：
   ```bash
   python3 scripts/audit_svgs.py
   python3 scripts/render_docs_html.py
   python3 scripts/check_workflow.py
   ```
