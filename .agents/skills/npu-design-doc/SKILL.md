---
name: npu-design-doc
description: >-
  Authoring, ground-up refactoring, and reviewing industrial-grade hardware/software design
  documents (HLD, LLD, MAS) in the Edge-AI NPU repository. Activate whenever creating,
  refactoring, or auditing any Markdown design document under docs/, rtl/docs/, fpga/,
  sw/*/docs/, or verif/.
---

# Edge-AI NPU 工业级设计文档写作与审查规范（v3.0）

## 一、三层文档金字塔与篇幅预算（Document Pyramid & Length Budgets）

全仓设计文档按**“单一职责 + 零重复定义”**划分为严格三层，每层严守内容边界与篇幅预算：

| 层级 | 适用文档 | 目标行数 | 唯一职责范围 | 严禁出现的内容 |
| :---: | :--- | :---: | :--- | :--- |
| **L1 顶层总纲与路由层** | `architecture_rationale_4t_20t`、`microarchitecture_core_detail`、`algo_to_arch_optimization`、`chip_parameterized_spec`、`chip_design_master`、`software_design_master`、`test_design_master`、`fpga_bringup` | **`150–250 行`** | 顶层架构取舍、全局框图、模块职责与边界、指向 L2/L3 的精确锚点路由表 | 二进制字节偏移表、具体结构体定义代码块、具体 `TC-ID` 明细清单、源码 LOC 数字 |
| **L2 子系统总览层** | `rtl/docs/p1_mas_pinlist.md`、`sw/compiler/docs/3.2_compiler_overview_lld.md`（`arch/specs/npu_isa_v1.md` 按 ISA 字典实际需求） | **`250–450 行`** | 跨子模块接口/契约总表、客户端 CLI/集成速查、全子系统**唯一一份**标准端到端算例 | 与子模块 L3 重复的内部状态机/逐函数细节 |
| **L3 模块详设层（LLD）** | `2.1a/b/c`、`2.2`、`2.3`、`1.4`、`3.1`、`3.2a/b/c`、`3.3`、`4.1–4.4` | **`350–550 行`** *(Wave 2 全面收口)* | **唯一 Coding-Ready 工程规格**：精确 I/O、冻结 Schema/位域、FSM/数学公式、异常与错误码、`1:1` 绑定测试函数的 5 要素 `TC-ID` 总表、1 个模块走查算例、`Known Limitations` 与 `HW→SW` 耦合边界 | 每个子节强写友商对比表、长篇生活比喻、实现函数体代码倾倒、易腐烂 LOC/行号 |

---

## 二、核心写作铁律（High-Signal Engineering Standards）

1. **废除子章节八股模板（直奔工程规格）**：
   - 取消旧版“L3 LLD 每个核心子问题都必须写友商对比表 + 环境异同 + 长篇生活比喻”的注水要求；
   - 行业友商横向对比集中收敛在 L1 `docs/architecture_rationale_4t_20t.md` 完成；L3 模块详设开篇先用 `≤ 3 行` 声明 `Scope`（全目标架构定位 + 当前迭代激活范围），随后直奔工程规格；仅当某局部设计**反行业常规**时，用 `≤ 5 行` 简明说明原因。
2. **单一文档定义铁律（Single-Doc-Definition）**：
   - 同一跨模块数据结构（如 `NpubHeader`、`TileSpec`、`OpFamily`、`TensorBinding`、`NpuHal`、`PvIpcFrame`）、寄存器位域表或闭式周期公式（如 `T_MXU`），全仓**只允许在唯一 1 篇权威归属文档中展开完整定义**；
   - 其余文档一律通过精确 Markdown 锚点超链接引用，**严禁复制第二份表格或结构体定义**（根绝跨层“地质沉积岩式”语义漂移）。
3. **豁免冻结接口 Schema 代码块、严禁贴实现体**：
   - 允许在权威归属文档中直接展示紧凑的冻结类型签名（C `struct`、Python `@dataclass / Protocol`、CLI 命令语法、寄存器位域），**不再受机械 `< 8%` 代码行数比例卡死**；
   - **严禁倾倒函数内部实现体、循环控制源码或文件头样板**（`#ifndef` / `#include <...>` / `from __future__ import`），算法逻辑一律用自然语言步骤 + 数学公式 + 状态机/流程图表达。
4. **禁写易腐烂数字与防御性免责长括号**：
   - 严禁在设计文档正文中硬编码源码文件 `LOC` 行数、具体源码行号（如 `#L89`）以及无量化模式标注的编译指令总条数（历史 LOC 与覆盖率快照统一归档于 `docs/engineering_ledger.md`）；
   - 严禁在正文各节反复粘贴百字“（全目标统一承载 INT8/UINT8/W4A8/FP16……）”防御性免责括号，统一收口在文档头部 `Scope` 说明（`≤ 3 行`）。
5. **六大风格与术语红线**：
   - 严禁代码直译式术语墙（所有新缩写/CLI 开关首次出现给全称与物理含义）；
   - 严禁非标准自造词或夸张修辞（统一使用标准芯片与软件工程术语）；
   - 严禁写作规则元表述泄露、模板标签与冗长折行标题（`## / ###` 建议 `≤ 18` 汉字，单行适配左侧目录）；
   - 严禁说教语态（“初学者/零基础/小白/必背”）与验证流水账（具体 `BUG-*` 流水与 Commit 归档至 `docs/engineering_ledger.md`）；
   - 全仓统一矩阵乘 `(M, K, N)` 与 `M0×K0×N0` 记法、去厂商化命名（`Global CSU / TMA / MXU / PPU / VEC / IBUF_A / IBUF_B / ACC`）、**容量以 Byte 为主标（原厂 bit 放括号）**；
   - **独立客户/集成指南（仅 6 大对客模块必填）**：`3.2 npuc`、`3.3 Host C SDK`、`3.1 算子扩展 SDK`、`2.3 KV260 套件`、`2.2 SoC IP`、`1.4 ca_model` 保留真实可敲命令/API 与排障速查表（`0` 虚构开关）。

---

## 三、图表、双维度导航与术语联动规范（Visual & Navigation Gates）

1. **图表编号与白底高清 SVG**：
   - 每幅 Mermaid / SVG 图**正下方**紧跟 `**图 X-Y：<图名>**`（SVG 内部严禁硬编码 `图 X-Y：` 前缀，且存 `docs/assets/` 过 `scripts/audit_svgs.py` 0 遮挡/0 重叠/0 溢出）；
   - 每张表格**正上方**紧跟 `**表 X-Y：<表名>**`；
   - **流程图极简主干**：单节点框最多 2 行、总字数 `≤ 48` 字符；`subgraph` 限单行；Mermaid 11 `sequenceDiagram / stateDiagram` 严禁裸分号 `;` 与带引号块标题；
   - **多分类柱状图禁区**：凡横向对比类目 `≥ 6` 个（尤其含中文标签）严禁使用 `xychart-beta`，改用横向高清白底 SVG。
2. **领域图表必填要素**：
   - **软件 Tiling / 算子 LLD**：配张量切分几何 SVG，标注 ① 原张量总尺寸、② 切分轴、③ 单块尺寸（`M0×K0×N0`）、④ 切分块数、⑤ 常驻/流式搬运方向、⑥ L1 BG / ACC 映射；
   - **硬件 / 系统图**：数据流箭头标位宽/L1 Line/带宽；板级/SoC 图必含**时钟域、复位域与供电轨**；硬件模块 LLD 附内部白盒 SVG、存储推断表、FSM、Pipeline 图与 1–2 条代表性 ISA 走查。
3. **双维度架构导航与术语/编号自包含**：
   - 完整保留 `docs/architecture_rationale_4t_20t.html` 左侧双维度目录树（维度一：系统与微架构设计 / 维度二：专项规范与性能建模）及维度一 ↔ 维度二双向互指链接；
   - 新引入核心术语同步登记至 `docs/glossary.md` 与 `scripts/render_docs_html.py` 的 `GLOSSARY_TERM_ALIASES`；内部编号（`DEC-* / OPT-* / UARCH-*`）首次出现附跳转链接与简短括号释义；每次增删标题后核验 HTML 左侧目录无折行。

---

## 四、跨模块契约与 5 要素 `TC-ID` 规格（Contract-First & Coding-Ready QA）

1. **跨模块契约先于编码**：跨席位接口必须在唯一权威文档冻结精确字段表/类型签名、双向参数流及未来复杂形态（4D Conv+Halo / 2-Pass 归约 / Attention / 多消费者共享）纸面走查，并经 `5.1` 前置审验后方准编码。
2. **统一 5 要素 Coding-Ready `TC-ID` 总表（唯一归属 · 1:1 双向校验）**：
   - 测试设计文档（`verif/docs/4.x_*.md`、`verif/ca_model/p1_ca_model_lld.md`）与含白盒单测的软件详设（`sw/*/docs/*_lld.md`）维护唯一 `TC-ID` 映射总表（L1 顶层总设不放 `TC-ID` 明细，仅在 `docs/test_design_master.md` 保留总导航链接）；
   - 每条用例须含 **① `TC-ID`、② 精确测试函数名、③ 前置配置、④ 精确激励输入、⑤ 精确预期判据**，经 `scripts/check_workflow.py --check-tc-tables` 强校验。

---

## 五、完结校验与红队一票否决（Done Gate）

```bash
python3 scripts/audit_svgs.py
python3 scripts/render_docs_html.py
python3 scripts/check_workflow.py --all-llds --check-headers --check-tc-tables
```

- **红队 `5.1` 文档审查一票否决项（命中即 `BLOCK`）**：
  1. 违反 **Single-Doc-Definition**：跨文档复制过时的结构体/偏移表/周期公式导致语义冲突；
  2. 违反篇幅/层级定位（L1 塞入二进制明细或 `TC-ID` 列表；L3 堆砌实现函数体源码或注水八股）；
  3. 存在死链、术语/版本号漂移、未标量化模式的冲突算例数字、缺失 `Known Limitations` 或 `TC-ID` 与源码脱节；
  4. 自动化门禁（SVG / HTML / Mermaid / 链接有效 / 术语 / 反元表述泄露 / 维度序）任一项失败。
