---
name: npu-design-doc
description: >-
  Authoring, ground-up refactoring, and reviewing First-Principles, human-and-AI dual-optimal
  hardware/software design documents (HLD, LLD, MAS) in the Edge-AI NPU repository. Activate
  whenever creating, refactoring, or auditing any Markdown design document under docs/,
  rtl/docs/, fpga/, sw/*/docs/, or verif/.
---

# Edge-AI NPU 第一性原理设计文档写作与审查规范（v3.1 · 人机双优版）

## 一、总原则与三层认知阶梯（First-Principles & Three-Tier Pyramid）

理想的设计文档必须同时服务**人类新入职工程师**与**多智能体编码/盲测 Agent**：人类读完能**迅速建立全局心智并独立判断架构合理性**，打开任一模块能迅速抓住**“要解决的问题 → 解决的思路 → 最终的解决方案”**，且人类与 AI 都能**在不偷看现有业务源码的前提下，仅凭文档与上游 SSOT 直接写出可联调的业务代码与测试代码**。

全仓设计文档按**“单一职责 + 双向篇幅护栏（上防注水复读、下保心智模型）”**划分为三层：

| 层级 | 适用文档 | 双向篇幅护栏 | 唯一职责范围（上下限双控） | 严禁出现的内容 |
| :---: | :--- | :---: | :--- | :--- |
| **L1 顶层架构与领域总设** | `architecture_rationale_4t_20t`、`microarchitecture_core_detail`、`algo_to_arch_optimization`、`chip_parameterized_spec`、`chip_design_master`、`software_design_master`、`test_design_master`、`fpga_bringup` | **`120–260 行`** *(严禁砍成 `<100` 行空心目录)* | **建立一页纸系统心智模型**：① 1 张本域端到端全景拓扑/数据流图（展示指令或张量跑通一圈的主线）；② 子模块职责与 I/O 切分表；③ **本域全局公理与口径声明**（如软件域 `GCC/ld ↔ libc` 边界、仿射量化三类物理量边界、“默认优化终局全流水公式 + `TacticCostCache` 吸收当前串行 RTL 拍数”双轨口径）；④ 精确 `#anchor` 路由 | 二进制逐字节偏移表、单模块内部 FSM 状态明细、具体 `TC-ID` 明细清单、源码 LOC 数字 |
| **L2 子系统跨模块契约层** | `rtl/docs/p1_mas_pinlist.md`、`sw/compiler/docs/3.2_compiler_overview_lld.md`（`arch/specs/npu_isa_v1.md` 按 ISA 字典实际需求） | **`280–450 行`** | **跨模块“法律接口字典”**：跨子模块冻结 Schema/Pinlist 原型块、客户端 CLI 唯一权威手册、全子系统**唯一一份**跨阶段标准端到端算例总账 | 与 L1 重复的长篇架构总论、与 L3 重复的单模块内部控制流/状态机细节 |
| **L3 单模块详设层（LLD）** | `2.1a/b/c`、`2.2`、`2.3`、`1.4`、`3.1`、`3.2a/b/c`、`3.3`、`4.1–4.4`、`p1_pv_model` | **`350–580 行`** | **单一模块 Coding-Ready 规格**：顶部《模块契约速查卡》+ 模块内部“问题与硬约束 → 解决思路与按需权衡 → 单一现行冻结规格 → 5 要素 `TC-ID` 验证矩阵与特有边界”闭环 | 跨篇重抄 L1 总论/CLI 手册/通用爆炸半径大表、厨房/快递柜生活小故事、凑数友商陪跑表、新旧两代接口混写、函数实现体源码倾倒 |

---

## 二、L3 模块内部“第一性原理结构”与人机双优 4 项护栏

为同时防止“八股注水（凑比喻、凑陪跑表）”与“钟摆过冲（砍光推导只剩干瘪参数表，或去重后导致单席位 AI 局部视野失忆）”，每篇 L3 模块详设必须遵循以下结构与 4 项护栏：

### 1. 顶部《模块契约速查卡》（`≤ 15 行` · 护栏 ①：防单 Agent 局部视野失忆）
文档开篇紧接标题放置紧凑契约卡片（无需写百字免责声明），固定包含 4 项硬指针：
- **强制同开上游真源**：精确列出编码/审查本模块时必须同步打开的 2–4 个机器 SSOT 或 L1/L2 契约路径及 `#anchor`（如 `arch/configs/npu_isa_v1.jsonc`、`sw/compiler/ir/op_contract.py`、`rtl/docs/p1_mas_pinlist.md#34-mxu-与双体-acc-接口摘要`）；
- **归属源码与单测路径**：本席位唯一负责的 `.sv / .py / .c / .h` 及单测文件路径；
- **全局前置不变量与资源禁区**：3–5 条一句话硬红线（如矩阵维度固定 `(M, K, N)`、允许使用的 `EVT` 槽位 vs 严禁触碰的跨块槽位、零魔数导入要求、全目标定位与当前迭代激活子集）；
- **一键闭环自检命令**：1–2 条精确可执行的本地验证命令。

### 2. 核心设计章节：问题与硬约束 → 解决思路与按需权衡 → 单一现行解决方案
每个模块（及内部核心子机制）必须按第一性原理讲清因果链，**既禁止跳过“问题与思路”直奔干瘪表格，也禁止套八股模板注水**（注意：章节标题直接使用纯工程语义命名，严禁把内部规则词写入文档标题）：
1. **要解决的问题与物理/数学硬约束**：
   - 先划清精确 `Input / Output / Non-Goals`；
   - 直接摆出不可违背的**物理、数学或协议硬约束**（如 `URAM288` 焊死 `4096×72b` 无法拆深扩宽、单口 SRAM 同拍仅容 1 请求、`INT32 + INT32 Bias` 溢出界、AXI4 禁止 `RVALID` 握手前撤回或半途弃收 `RLAST`）；
   - **全面禁写生活化小故事比喻**：严禁编写餐厅前台炒菜撞盆、会计草稿纸、快递柜、体重秤等冗长比喻，用 1–2 句定量物理直觉直击本质。
2. **解决的思路与按需真实权衡（Conditional Trade-offs）**：
   - 展示如何从上述硬约束推导出解决路径；
   - **按需列表铁律**：**仅当确实存在 `≥ 2` 条严肃非稻草人工程路线分岔时**（如 `只折 K0 vs 双 INT8 打包 DSP`、`顶层集中 10 通道格雷码 CDC vs 模块分散 CDC`、`两档策略池 vs 全自动 TIR`、`FP64+Fraction vs 单轨 PV`），才列方案对比表并写明**选型量化阈值与反转条件（Flip Condition）**；对于由协议或算术唯一决定的机制（如 4KB 突发拆包、CRC32 校验、手写轻量 Protobuf 解码），直接用 `3–5 行` 算式推导收口，**严禁硬凑四列友商陪跑表**。
3. **最终的解决方案：单一现行 Coding-Ready 规格（立新必废旧 + 护栏 ②③）**：
   - **立新必废旧（Replace, Never Layer）**：正文主干、自定义开发指南与端到端走查**100% 只准描述当前唯一生效的架构与接口**（例如 `3.1` 自定义算子指南必须纯粹基于 Contract v2 `OpFamily + role_specs + TensorBinding + emit_segment/SyncAnchor`）；被取代的旧接口、旧布尔开关（如 `a_in_l1 / out_to_ddr`）与旧示例必须从正文彻底清除（若代码保留兼容回退，仅在文末 `Known Limitations` 用 `≤ 3 行` 备案）。
   - **精确冻结原型 + 确定性平局规则 + 1 组微型真值算例（护栏 ②：防 AI 脑补发散）**：
     - 跨模块/对外接口必给紧凑冻结类型签名代码块（例如 `3.3` 必须给出 `npu_hal.h` 核心 `typedef struct / enum / 函数签名` 及 `pv_worker` IPC 帧结构；编译器必给冻结 IR `@dataclass(frozen=True)`；硬件必给端口/快照位段与完备 FSM 状态转移表），**豁免机械代码占比上限，但严禁粘贴函数内部 `for/if` 实现体或 `#ifndef / #include` 样板**；
     - 凡涉及启发式搜索、代价择优或仲裁，必须写出**显式确定性平局破除元组（Tie-breaker）**与精确错误码触发条件表；
     - 每模块保留 **1 组紧凑“输入 → 中间位域十六进制 → 预期输出”真值算例**（`5–15 行`），作为人类速算锚点与 AI 编码内联自测用例。
   - **`❌ / ✅` 两行反直觉防呆条取代代码考古（护栏 ③：防大模型默认语料踩坑）**：
     - 严禁在正文写“早期版本曾写成异步读导致 131K cells…原局限已清零”等历史复盘叙事或硬编码源码行号/LOC（历史统一归档 `docs/engineering_ledger.md`）；
     - 凡易触发工程师或 LLM 默认错误惯性的反直觉硬件/数值陷阱（如 SRAM 异步读或挂复位退化为海量 FF、补码加半右移错算负奇数 `RNE`、Vivado XDC `-quiet` 吞错或格雷码误设 `set_false_path`），紧贴规格提纯为 `≤ 3 行` 的 **`❌ 禁止写法（物理后果） → ✅ 唯一合法范式`**。

### 3. 单一文档定义与机器真源优先律（护栏 ④：防多处抄表撕裂）
- **机器真源（Code SSOT）最高优先**：指令位域、CSR 编号、SKU 容量/位宽参数一律以 `arch/configs/*.jsonc` 与冻结代码契约（`op_contract.py`、`npu_hal.h`、`npu_p1_pkg.sv`、`hw_cost_primitives.py`）为最高真源；文档重在讲清划分标尺、代数公式与不变量，举例引用数字时注明 SSOT 参数键名与量化模式前提（如 `--wgt-quant per_channel`）。
- **单一文档定义（Single-Doc-Definition）**：同一跨模块结构体、`.npub` 128B 头部偏移表、闭式周期公式或 `HW→SW` 爆炸半径矩阵（唯一权威在 `docs/project_plan.md` 表 2-2），全仓**只允许在唯一 1 篇权威归属文档展开**；其余文档只准写“1 句物理结论 + 精确 `#anchor` 链接”，严禁复制第二份大表。

---

## 三、风格、图表、双维度导航与 5 要素 `TC-ID` 规范

1. **术语、维度与对客手册规范**：
   - 严禁非标准自造词/夸张修辞、说教语态（“初学者/零基础/小白/必背”）与内部规则元词泄露（严禁在技术文档正文或标题出现 Skill 名称、`Rule N`、`四步法`、`先图后文` 等元标签）；`## / ###` 标题精炼（建议 `≤ 18` 汉字，左侧目录单行不折行）；
   - 全仓统一矩阵乘 **`(M, K, N)`** 与 **`M0×K0×N0 = 16×8×16`** 记法、去厂商化命名、**容量以 Byte 为主标（原厂 bit 放括号）**；
   - **6 大对客交付模块**（`3.2 npuc`、`3.3 Host C SDK`、`3.1 算子扩展 SDK`、`2.3 KV260 套件`、`2.2 SoC IP`、`1.4 ca_model`）保留真实可敲命令/API 与排障速查表（`0` 虚构开关，且 `3.1` 扩展指南必须 100% 对齐现行 Contract v2）。
2. **图表编号、白底高清 SVG 与领域要素**：
   - 每幅 Mermaid / SVG 图**正下方**紧跟 `**图 X-Y：<图名>**`（SVG 存 `docs/assets/`，内部禁硬编码 `图 X-Y：` 前缀，必过 `scripts/audit_svgs.py`）；每张表格**正上方**紧跟 `**表 X-Y：<表名>**`；
   - Mermaid 流程图单框最多 2 行、`≤ 48` 字符，`subgraph` 单行；`sequenceDiagram / stateDiagram` 禁裸分号 `;` 与带引号块标题；横向对比类目 `≥ 6` 个禁 `xychart-beta`；
   - 软件 Tiling / 算子 LLD 必配 6 要素张量切分几何 SVG；硬件/系统图必标位宽/带宽，板级/SoC 图必标**时钟域、复位域与供电轨**；保留架构域左侧双维度目录树与 `docs/glossary.md` 术语悬停联动。
3. **统一 5 要素 Coding-Ready `TC-ID` 总表与特有边界**：
   - 测试详设（`verif/docs/4.x_*.md`、`p1_ca_model_lld.md`、`p1_pv_model_lld.md`）与含白盒单测的软件详设维护唯一 `TC-ID` 总表（含 **① `TC-ID`、② 精确测试函数名、③ 前置配置、④ 精确激励输入、⑤ 精确预期量化判据/防假阳性反例**），过 `check_workflow.py --check-tc-tables` 1:1 双向校验；
   - 文末 `Known Limitations` 仅列本模块特有的已知物理局限与演进计划，**严禁将偷工减料的契约缺陷塞进局限表洗白**。

---

## 四、规则摩擦吹哨权与完结校验（Rule Pushback & Done Gate）

- **`[RULE-FRICTION]` 吹哨义务（反机械凑数）**：若执行或审查 Agent 发现遵守某条规范会导致生硬凑表、跨篇重复或损害第一性原理清晰度，**严禁机械迎合注水**，必须在交付汇报中显式标记 `[RULE-FRICTION]` 上报 `0.1 PM` 提案修订规则。
- **完结强制自动化门禁（含 `#anchor` 锚点级断链检查）**：
  ```bash
  python3 scripts/audit_svgs.py
  python3 scripts/render_docs_html.py
  python3 scripts/check_workflow.py --all-llds --check-headers --check-tc-tables
  ```
- **红队 `5.1` 一票否决项（命中即 `BLOCK`）**：① 未通过 **`5.1` 第一步“零源码盲读冷启动测试”**（不看源码无法仅凭文档写出精确接口/结构体/测试，或存在新旧 v1/v2 接口混写）；② 违反 Single-Doc-Definition 跨篇复制重定义或残留冲突算例数；③ L1 沦为空心目录或 L3 砍光“问题→硬约束→思路”推导 / 仍堆砌厨房比喻与稻草人陪跑表；④ 任一自动化门禁（含 `#anchor` 锚点、SVG、HTML、`TC-ID`）失败。
