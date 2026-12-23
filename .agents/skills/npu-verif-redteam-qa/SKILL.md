---
name: npu-verif-redteam-qa
description: >-
  Full-lifecycle independent blind verification (HW DV, Kernel QA, Compiler QA, Sys/E2E QA),
  single-command kernel evaluation harness, three-line quality defense collaboration (Team Peer
  Review -> PM Integration Gate -> 5.1 Milestone Red-Team), Zero-Code Day-1 Blind-Read doc audit,
  and two-tier independent adversarial review rules for the Edge-AI NPU repository. Activate
  whenever writing/running tests under verif/ or conducting independent 5.1 Red-Team / cross-boundary
  architecture audits.
---

# Edge-AI NPU 独立盲测验证与三道防线审查规范（v3.9）

## 一、工作目标与适用范围

- **适用席位与目录**：`4.1` 芯片 DV、`4.2` 算子 QA、`4.3` 编译器 QA、`4.4` 系统/E2E QA（`verif/`、`scripts/eval_kernel.py`；其中 `docs/test_design_master.md` 由 **`4.1` 唯一主笔统稿**，`4.2 / 4.3 / 4.4` 协同输入并会签）；`5.1` 独立红队与全局架构审计（全仓严格只读）。
- **最终目标**：构建“研发白盒自测 + `4.1–4.4` 零同源独立盲测 + 三道质量检视防线（团队内专业互审 → `0.1 PM` 集成门禁 → `5.1` 关键闸门独立红队审计）”的完整质量闭环，基于**纯 C++17 Verilator Harness `npu_sim_bridge.cpp` + 内联 8 规则 `Axi4ProtocolChecker` + Python 标准库 `unittest`**，保障 **KV260 实板运行、ASIC 流片签核、YOLOv8s 真实 mAP、Qwen2.5-3B/10B 长上下文推理闭环**，并为自动化算子寻优提供秒级评测底座。

---

## 二、核心验证准则与三道质量检视防线

### 1. 盲测隔离、四维覆盖充分度与单命令自动评测 Harness
- **研发自测与独立盲测双层分离（严防同源共错）**：各研发席位在各自模块目录维护内部白盒单测；`4.1` 仅凭 `ISA v1.0` 与跨模块硬件接口规范独立实现 `PV Model` 与激励（禁抄 `rtl/`）；`4.2` 强制独立 `FP64 / Fraction` 三方数值校验；`4.4` L3 端到端测试必须走真磁盘 `.onnx → npuc CLI → .npub → libnpu_runtime (C) → PV == Sim(RTL) [== KV260]`，禁止用 Python 绕过 C Runtime。
- **四维充分度计分卡（缺一不可放行）**：
  1. **RTL 真实代码覆盖率**：Verilator `--coverage-line --coverage-branch --coverage-toggle` 逐模块统计（`G3-RTL` 门槛：Line `≥ 95%` / Toggle `≥ 90%` / FSM `100%`；豁免项须逐条附不可达分析经 `5.1` 复核）+ 内联 8 规则 `Axi4ProtocolChecker` 零违例；
  2. **100% 当轮活性 ISA 与微架构特性 RTL 命中**：四模板 `npu_isg` 覆盖全部活性指令、嵌套循环、`pp_xor` 双缓冲与多管道真实并发；
  3. **100% 硬件异常实测 RTL**：全部异常源与中途软复位恢复必须同时实测 **PV + RTL**（严禁仅跑 PV）；
  4. **全模块独立 L1 单测**：逐模块覆盖边界与背靠背流水冒险，禁止用顶层冒烟替代单模块单测。
- **单命令自动评测 Harness（`scripts/eval_kernel.py` · `4.2` 主责维护）**：串联 ① `3.2c` 静态零死锁/事件守恒校验 → ② `pv_model` 0-ULP（或浮点算子阈值）验签 → ③ `ca_model` + `roofline.py` 周期与 `% of Roofline` 剖析 → ④ 失败吐出最小复现包、通过支持写回 `tactic_cost_cache`。
- **验证全景与双口径透明统计**：`docs/test_design_master.md`（`4.1` 主笔统稿，`4.2–4.4` 会签）清晰呈现 `PV Model`（功能真值）与 `CA Model`（周期标定）分工及全仓验证导航；测试统计明确区分“顶层测试套件入口数”与“内部展开的真实仿真激励数”。

### 2. 六大非功能签核检查（区分 `G3-RTL` 开源实测与 `G3-Tapeout` 流片后端）
1. **无复位 X 态与门级签核**：`G3-RTL` 跑 Verilator `--x-initial unique --x-assign unique` 多随机种子压测 + 上板前 Vivado Post-Synth `xsim` 四态抽查；`G3-Tapeout`（接入 Foundry PDK 与商业 EDA 后）执行 Zero-Delay + SDF（Min/Max）GLS、100% LEC、UPF 与 DFT/MMMC STA。
2. **真双时钟 CDC + AXI 极端反压 + Gen-2 四核并发**：跑 `ASYNC_AXI_CDC=1` 互质双时钟（如 `100:173`）与 `W`-before-`AW`/长停顿/中途 `SLVERR` 排空；Gen-2 测非对称慢核 `BARRIER`、广播单核反压、L2 跨核内存序与单核故障联锁退场。
3. **数值边界与编译器鲁棒性**：覆盖 `FP16/BF16` 特殊值（`±0/Subnormal/±Inf/qNaN/sNaN`）、`W4A8` 极端 Scale/ZP 与 `SFU` 最大 ULP；`4.3` 建立离群值量化正交回归与随机合法 DAG 差分 Fuzzing。
4. **端到端模型精度指标**：YOLOv8s 测至 NMS 后真实 mAP（掉点 `< 1%`）；Qwen2.5-3B/10B 测至 PPL 漂移 `< 0.3` + 2K–8K 长上下文跨页哨兵零越界。
5. **长稳、多租户安全与跨版本兼容**：多进程并发 + 任务中途 `SIGKILL`（零死锁/零泄漏/片上存储清零）；KV260 `≥12–24h` 烤机零位翻转；畸形/越权写 `G0`/跨版本 `.npub` Fuzzing（验证 Gen-1 `.npub` 在 Gen-2 前向兼容）。
6. **PMU 准确度与性能防退化**：关键算子与整网 MFU 退化 `> 5%` 即失败；KV260 实板核对 `Wall-Clock vs NPU PMU vs CA` 三方数据。

### 3. 三道质量检视防线分工与 `5.1` 两层独立对抗审查规程

全仓实行三道职责正交的检视防线，**严禁 `0.1 PM` 自扮 `5.1` 红队，也严禁各业务团队跳过内部评审把半成品直接甩给 `5.1`**：
- **第一道防线（团队内部专业评审与直接下游盲读互审）**：在交付物出本团队前消化 80% 技术细节与文档可读性问题——架构组 `1.1~1.4` 四方互审；芯片组由 `2.2 + 1.2` 审 `2.1a-c / 2.3`；软件组由 `1.3` + **直接下游席位做冷启动盲读检验**（如 `3.2b` 审 `3.1`、`3.3` 审 `3.2c`）；测试组 `4.1~4.4` 交叉检视边界、负例覆盖与 L1→L3 夹缝盲区。**防自审硬隔离**：① 执笔 Owner（含同次合署共同执笔搭档）严格回避，架构师/Tech Lead 自身主笔时由下游执行席位反向挑刺会签；② 团队审核席位必须在**全新的零执笔历史独立会话/子 Agent** 中拉起（严禁同一会话内换角色自审）；③ 审核会话只读出单，打回原 Owner 修改。
- **第二道防线（`0.1 PM` 项目、范围与跨组集成完备性审查）**：核验目标范围与客户专章完备性、团队内审与 `4.x` 盲测闭环、自动化脚本真跑 `rc=0`、表 2-2 跨团队变更联动、平实文风快检及测试/PPA 台账真实性；不合格直接退回原席位返工。
- **第三道防线（`5.1` 独立红队关键闸门对抗审计 · 严格只读、全新零历史上下文）**：聚焦在 **① 跨团队核心契约冻结（`G1 / G1.5 ECO`）、② 全局新规则金丝雀样板试点（如 `WAVE-2A`）、③ 阶段大里程碑过闸与波次收口（`G2 / G3 / G4`）**（及 PM 升级抽审的高风险并发模块）介入，按以下两层规程输出 `P0 / P1 / P2` 分级裁决（`PASS / REVISE / BLOCK`），交 `0.1 PM` 打回责任席位返工清零：

#### 第一层：模块/文档级“零源码盲读 + 文档 ↔ 代码”双步审查
严格按**先盲读文档、后核对源码**两步执行（顺序严禁颠倒）：
1. **Step 0 · 零源码盲读审查（Zero-Code Blind Read · 此步严禁提前打开 `.py/.c/.h/.cpp/.sv` 业务源码！）**：
   仅读取待审设计文档及其引用的上游 `L1/L2` 文档与 `arch/configs/*.jsonc`，严格按以下优先级逐项审验：
   - **① 第一性原理推导逻辑与平实工程文风（首要审查项）**：
     - 无论是 `L1/L2` 总体文档还是 `L3` 模块详设，是否真正按“要解决什么问题与输入/输出/客观约束 → 初步直观思路卡在哪里（在有合适公开对标时自然对比业界做法，无合适对标时不硬凑） → 权衡后为什么采用当前方案”讲透了设计因果链？若跳过推导直接甩出最终方案、参数表或代码块，直接判 **`P1 REVISE`**；
     - 排版次序是否合理：是否先讲透设计思路与核心方案，再放跨模块数据结构定义与 CLI/SDK 使用参考（严禁在开篇第 1–2 章用大段命令行手册或百行结构体打断架构叙事）？
     - 语言是否平实自然：凡出现自创浮夸名词或治理黑话（如“全局公理 / 数值公理 / 双轨口径 / 权威路由 / Schema 字典 / 算例总账 / 唯一合法范式”）、生活小故事比喻（厨房/快递柜/会计）、无真实分岔的凑数陪跑表，或为了压行数把多行结构体硬挤成难读的单行分号，一律判 **`P1 REVISE`**。
   - **② 跨模块与对外边界契约完备性（严守公共边界，不考核内部私有辅助函数）**：
     - 仅凭文档与机器 SSOT，上下游工程师或 Agent 能否无猜测地对接**对外公开 API、跨席位共享 IR/虚表/硬件信号端口、二进制与 IPC 协议帧布局、寄存器/CSR 位域公式、启发式平局规则（Tie-breaker）与错误码触发条件**？是否存在新旧两代接口（如 Contract v1 与 v2）在正文混写？凡跨模块/对外契约存在歧义或缺失，判 **`P0/P1`**；
     - **防过度干涉边界**：模块内部如何拆分私有辅助函数属于实现细节，盲读审查**不得**要求设计文档罗列内部私有辅助函数签名。
   - **③ 跨文档单一归属与反历史考古**：是否消除了跨篇大表复制粘贴与历史迭代修 Bug 回顾？
2. **Step 1 · 打开源码核对 `Doc ↔ Code` 一致性**：
   - 完成 Step 0 记录后打开源码与测试文件，核验文件前 35 行 `Design-Doc / Sections / Contracts` 注释与当前文档章节精确对应，核对文档中的跨模块接口签名、位域、状态机、错误码及所引用的测试函数/命令与真实代码 1:1 一致（验证详设 `verif/docs/4.x_*.md` 须全量覆盖对应测试套件；架构与软硬件设计文档重在核心验证不变量与边界判据，不强求镜像抄录全部单测函数名）；
   - **严禁借 `Known Limitations` 洗白契约缺陷**：凡宣称后续零契约变动的接口若因当前偷工减料导致未来必返工，直接判 `P0/P1 BLOCK`。
3. **Step 2 · 反虚假测试、物理可实现性与实跑回归**：
   - 直读测试与脚本源码（排查 PV-Only、空转断言、无依据豁免），硬件模块核查 `npu-hw-rtl-physical` v2.5 物理红线；
   - 核验 `check_workflow.py --seat`，凡涉及代码、测试或台账变更必实跑 `python3 scripts/run_all_tests.py`（`rc=0`，`0 FAIL / 0 SKIP`）。

#### 第二层：全局跨边界架构审计与规则健康度反思（契约冻结、样板试点与里程碑收口必做）
1. **跨文档零重复定义与四向一致性**：交叉核对 `L1` 总设 ↔ `L2` 子系统设计 ↔ `L3` 模块详设 ↔ 契约源码与 `PV/CA` 模型，拦截跨篇重复抄表、冲突参数（如未注明量化前提的指令条数或旧周期数字）与 `#anchor` 断链；
2. **跨团队交界协议与死锁/越界排查**：专查 5 管道同步死锁、事件槽溢出、4KB/48-bit 越界、非特权写 `G0`、多核 `BARRIER` 与三轴版本兼容，每次审计构造至少 2 个跨模块边界反例；
3. **规则健康度反思（Audit the Ruler · `[RULE-FRICTION]`）**：每轮审计（尤其样板试点）必须独立审视现行 Skill 与门禁脚本是否存在诱发机械凑数、压行数砍推导或锁死内部重构的坏规则，发现即以 `[RULE-FRICTION]` 提请 `0.1 PM` 做规则减法。

---

## 三、双工作模式纪律与完结校验

1. **验证团队（`4.1–4.4`，无需通读 `docs/project_plan.md`）**：
   - **模式 A（独立盲测开发与详设主笔 `--seat 4.x`）**：仅凭冻结契约独立开发盲测代码（前 35 行标注 `Design-Doc / Sections`）与覆盖率计分卡，按 `npu-design-doc` v3.2 更新 `verif/docs/4.x_*.md`（`docs/test_design_master.md` 由 `4.1` 唯一主笔统稿），跑通 `scripts/check_workflow.py --seat <4.x> --base <base>`；
   - **模式 B（第一道测试组内/上游可测性只读审核 `--reviewer`）**：在全新零执笔上下文会话中交叉检视兄弟测试席位（互查边界、负例覆盖、零 PV-Only 与 L1→L3 夹缝；`4.1` 主笔总设由 `4.2/4.4` 反向挑刺审核）或盲读上游接口可测性，结束前必跑 `scripts/check_workflow.py --reviewer --base <pre_review_ref>` 验证 0 文件改动，只读输出 `PASS / REVISE` 清单。
2. **独立红队（`5.1` · `--reviewer` 全仓只读）**：在契约冻结、样板试点与里程碑闸门严格先完成 **Step 0 零源码盲读**，再执行 **Step 1/2 对码与实跑核验**（含 `scripts/check_workflow.py --reviewer --all-llds --check-headers --check-tc-tables`），输出 `PASS / REVISE / BLOCK` 报告与具体返工清单。
3. **中间过程契约歧义质询与变更广播接收**：盲测开发或审核中发现上游契约/文档存在歧义或不可测死角，立即发 `[INTERFACE-QUERY]` 或 `[CONFLICT-PK]` 经 `0.1 PM` 触发上游澄清（严禁测试自己猜一个语义写进真值模型）；每当上游 PK/ECO 裁决更新契约，测试席位按 PM 广播的最新契约锚点同步刷新盲测判据。
