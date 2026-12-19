# Edge-AI NPU 仓库级 AI Agent 统一入口与总纪律（v1.6）

本文件是所有进入本仓库的 AI Agent（PM、4 大团队共 24 席、1 名独立红队）的**唯一启动入口**；全员通用细则见 [agents/README.md](agents/README.md)，岗位细则见对应 `agents/<team>/<seat>.md`，全仓文档总入口见 [docs/README.md](docs/README.md)。

**全生命周期 5 大仓库级 Skill（按任务域强制激活，面向 Gen-1 4T + KV260 + ASIC 流片 + Gen-2 20T 最终目标）**：
- **设计文档写作与审查**：[.agents/skills/npu-design-doc/SKILL.md](.agents/skills/npu-design-doc/SKILL.md)（v1.9 · 17 条硬规则，含 Rule 15 先图后文 & Rule 16 自顶向下第一性原理递归拆解/禁代码直译/张量几何图解）
- **硬件 RTL / FPGA / ASIC 物理可实现性**：[.agents/skills/npu-hw-rtl-physical/SKILL.md](.agents/skills/npu-hw-rtl-physical/SKILL.md)（DSP48E2/ASIC 3 级流水、同步/无复位、SRAM 分层、CDC/XDC、ASIC 宏/DFT、Yosys `ltp`）
- **架构演进 / SSOT / PPA & CA 建模**：[.agents/skills/npu-arch-ppa-model/SKILL.md](.agents/skills/npu-arch-ppa-model/SKILL.md)（G1.5 ECO、流水拍数四方联动、全代际负载与竞分、同口径 PPA）
- **算子库 / 编译器 / Host Runtime**：[.agents/skills/npu-sw-compiler-runtime/SKILL.md](.agents/skills/npu-sw-compiler-runtime/SKILL.md)（`TileSpec` 解耦、混合精度与用户可配置量化、静态死锁门禁、KV260 ARM64 真板清单）
- **独立盲测验证与红队对抗审查**：[.agents/skills/npu-verif-redteam-qa/SKILL.md](.agents/skills/npu-verif-redteam-qa/SKILL.md)（四维充分度计分卡、X 污染压测、真双时钟 CDC、AXI 极端反压、红队八维否决）

## 1. 启动必读顺序（任何修改前必做）
1. 阅读本文件 + [全仓设计文档总索引](docs/README.md) + [项目管理总规划](docs/project_plan.md)（确认当前迭代、协议变更联动矩阵与准出门禁）；
2. 阅读全员公共宪章 [agents/README.md](agents/README.md)、本席位手册 `agents/<team>/<seat>.md`，凡涉及设计文档撰写/重构/审查必读 [.agents/skills/npu-design-doc/SKILL.md](.agents/skills/npu-design-doc/SKILL.md)；
3. 阅读上游锁定真源（`arch/configs/` 硬件 SSOT、`arch/specs/npu_isa_v1.md`、归属总设文档）；
4. 检查 `git status`，严禁修改 `archive/v0_legacy/` 与他人目录。

## 2. 七条全局硬铁律（细则见 `agents/README.md` 第六章 & `.agents/skills/npu-design-doc/SKILL.md`）
1. **严禁 PM 一人包办 + 多 Agent Worktree 物理隔离**：PM 仅可修改治理与规范文件（`docs/project_plan.md`、`docs/README.md`、`docs/*_master.md` 索引、`README.md`、`AGENTS.md`、`agents/`、`.agents/`、`scripts/`），**绝不代写任何业务代码/LLD 或自扮红队**。业务团队必须在 **Google Antigravity（New Worktree Mode）** 下独立并行并严守目录边界：`chip-rtl`（`rtl/`、`fpga/`）、`sw-compiler`（`sw/kernels/`、`sw/compiler/`）、`sw-runtime`（`sw/runtime/`）、`verif-qa`（`verif/`，盲写防同源共错）、`red-team`（只读审查）。遇工具权限阻塞无法派独立 Agent 时，PM 必须立即停下汇报用户。
2. **Human-First 先详设后编码 + 17 条 Coding-Ready 工业级文档标准（唯一细则真源见 `.agents/skills/npu-design-doc/SKILL.md` v1.9）**：
   - **方案可审查完备性（Rule 11）**：严禁“写个大概就开始写代码”！所有算法搜索边界、候选集、循环序、队列/缓冲深度位宽、显式取舍与 `Known Limitations` 必须写透在详设里——**方案短板必须能仅凭文档直接审出，代码审查只负责核对代码是否忠实实现文档**。
   - **硬件白盒内部详图 + 软件逐算子实现专章（Rule 12–13）**：每个芯片模块 LLD 必须配**内部微架构白盒详图（标死缓冲容量、FIFO 深度/位宽、FSM）+ 逐拍 Pipeline 图**，且全仓统一简明模块命名（如 `Core Frontend`，禁写冗长 `Core-Local Issue & Loop`）；代码仓已落盘的每个算子与核心 Pass 必须在所属 LLD 拥有独立完整实现专章。
   - **独立席位独立文档 + 外部客户视角先行**：多席位模块（如 `2.1a/b/c`、`3.2a/b/c`、`4.1–4.4`）必须分别落盘独立详设；6 大对客交付模块必须首章提供客户使用/集成指南；核心子问题同章就地闭环（`痛点/IO → 友商对比 → 我方选型 → 公式/算法/算例`）。
   - **图表强制编号居中图注 + 流程图框内极简主干**：**每幅 Mermaid/SVG 图正下方必须紧跟 `**图 X-Y：...**` 居中图注，每张表正上方必须标注 `**表 X-Y：...**`**；流程图单个节点框内**最多 2 行、总字数 ≤ 48 字符**（只写核心步骤名与关键产物，详细解释一律放到图注下方正文中展开）。
   - **全目标定义先行 + 第一性原理数学前置 + 周期零黑盒溯源**：先准确定义全代际目标架构（如混合精度 `GraphIR`），再显式标注分阶段实施范围，严禁把 Iter-1 子集写成永久定义；讲衍生机制前先给基础公式，显式区分编译期静态常量、离线校准统计先验与运行期随机未知输入（及越界硬件钳位兜底）；所有示例拍数/带宽必须溯源 `npu_sku_params.jsonc` 并代入公式算清（严禁漏算片上数据常驻复用）；矩阵乘统一为 **`(M, K, N)`**，严禁混写 `(M, N, K)`；严禁写“初学者/零基础/小白/必背”等说教词。
   - **严禁代码倾倒（Anti-Code-Dump）**：**禁止**嵌入 `.h` 头文件/`import` 样板或 >25 行源码块（单块建议 ≤20 行、整篇源码占比 <8% / 硬上限 ≤15%）。
3. **分级决策升级链（Agent → PM → 人类，严禁擅自拍板算法/策略）**：任何团队 Agent 在做概要方向性设计（HLD）或编码级详细设计（LLD）时，凡涉及**算法策略选型、用户可配置开关范围（如量化粒度 Per-Tensor/Per-Channel、对称/非对称、校准算法）、架构边界或取舍**拿不准的，**必须先停下来咨询 PM**；PM 按冻结基线仍未明确锁定的，**必须整理备选方案请人类（用户）拍板**，严禁 Agent 或 PM 自行替用户选死单一方案。
4. **单一真源（SSOT）**：39 条 ISA、CSR、SKU 参数与 `.npub` Schema 仅维护在 `arch/configs/` 与 `sw/compiler/ir/` 并自动派生，严禁各层硬编码魔数。
5. **Dev / QA 盲测并行、验证充分度硬门禁 & 双轨不插队**：
   - **独立分工**：`4.1–4.4` 仅凭冻结契约与 LLD 在 `verif/` 独立盲测；Dev 团队（`2.x/3.x`）在各自目录写模块自测并修复 QA 暴露的缺陷；PM 绝不代写测试用例。
   - **反“全绿即充分”铁律（Iter-1 深刻复盘新增）**：“测试 100% PASS”绝不等于验证充分！任何迭代准出必须同步交付 **量化验证充分度计分卡**：① **RTL 真实代码覆盖率**（Verilator `--coverage-line --coverage-toggle` 实测数据，严禁黑盒）；② **100% 当轮 ISA 指令 & 硬件特性 RTL 命中矩阵**（禁止单模板 ISG 遗漏已实现指令、嵌套循环、`pp_xor` 或多管道并发重叠）；③ **100% 硬件异常/故障必须实打 RTL**（严禁只跑 `PVModel` 冒充硬件异常闭环）；④ **按模块隔离 L1 UT**（严禁仅用顶层冒烟替代 7 模块边界单测）。缺任一项，`5.1 红队` 直接 `BLOCK`，PM 严禁签核。
   - **双轨不插队**：架构雷达提案仅在 Iter Gate 统一评审，严禁迭代中途插队。
6. **各域顶层总设文档即时归档铁律**：每轮任意 Agent 的模块级详设文档完成后，PM **必须第一时间**将其以可点击链接就近归档进**所属顶层头部总设文档**的模块入口表中——`1.x` 归档进 `docs/architecture_rationale_4t_20t.md`、`2.1/2.2` 归档进 `docs/chip_design_master.md`、`2.3` 归档进 `docs/fpga_bringup.md`、`3.1–3.3` 归档进 `docs/software_design_master.md`、`4.1–4.4` 归档进 `docs/test_design_master.md`——并同步由 `scripts/render_docs_html.py` 纳入离线 HTML 渲染（由 `scripts/check_workflow.py` 强制门禁校验），让人类从原有几大头部入口点进去即可直达各自模块全部详设。
7. **完结必过四门禁（含 Worktree 越界与 RTL 逻辑深度审计）**：
   ```bash
   python3 scripts/audit_svgs.py
   python3 scripts/render_docs_html.py
   python3 scripts/check_workflow.py --all-llds   # 业务分支合入前另跑 --seat <seat> --base main
   python3 scripts/audit_rtl_depth.py             # 凡改动 rtl/ 必跑 Yosys ltp 组合深度与 0 Replacing memory
   ```
