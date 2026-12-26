# 项目管理活看板：团队权责、三道防线、动态协调、路线图与任务分解

[TOC]

Status: **Active Living Dashboard（`Iter-2A (Phase 2A-1 + Phase 2A-2)` 全栈闭环 · `5.1 PASS` · `337/337 pytest + 12/12 C++ Runtime + 8/8 L1 UT` 全绿 · 下一活跃阶段：`Iter-2B` `Qwen2.5-0.5B` Transformer 设计先行 Wave 1–3）**
Master Navigation: **0. 项目管理（本页）** · [0.1 工程历史台账](engineering_ledger.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [2. 芯片设计](chip_design_master.md) · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **文档受众与动静分离说明**：本页是 **`0.1 PM`（与人类决策者、`5.1` 里程碑审计）专属的项目调度指挥台账**——一线业务席位开工无需通读本页（其工作规则与双模式纪律已完整落位在各自领域 `SKILL.md` 与岗位手册中，当期任务由 PM 提取自包含派工单下发）。历次迭代完成战报、24 项五维根因复盘、分模块 LOC 与覆盖率实测快照全部归档于 **[工程历史台账（docs/engineering_ledger.md）](engineering_ledger.md)**。

---

## 1. 双北极星战略目标

1. **统一硬件架构跨代覆盖**：同一份可综合 SystemVerilog RTL 与软件栈平滑覆盖 **AMD Kria KV260 FPGA（`PHYS_K0=2/4 @ 100–200 MHz`）**、**Gen-1 4T 单核 ASIC（`16×8×16 @ 1.0 GHz`，1–2W，YOLOv8s + ≤3B LLM）** 与 **Gen-2 20T 四核集群 ASIC（`1.25 GHz`，5–8W，多路视觉 + ≤10B LLM）**，`.npub` 对 `PHYS_K0` 零修改通用。
2. **面向自动化算子生成与寻优的解耦底座**：保持编译器（`3.2`）通用稳定，将算子库（`3.1`）Tier-2 策略池（`TacticPool`）建设为未来 AI Agent 自动生成并零侵入注册高性能微核的标准插槽，并在 `PV Model + CA Model + Roofline` 之上贯通单命令评测闭环（`scripts/eval_kernel.py`）。

---

## 2. 20 席团队权责、三道质量检视防线与 PM 动态协调机制

全仓统一编制为 **20 个物理执行席位（Iter-2B 起 `3.1` 拆 `3.1a/3.1b` 扩至 21 席）、18 份角色工作手册（`agents/`）、6 大仓库级 Skill（`.agents/skills/`）**，由 `scripts/check_workflow.py --seat` 强制隔离可写边界。
- **“L1/L2 领域架构师唯一主笔 + L3 模块研发主笔 / 架构师评审”铁律**（由 `scripts/check_workflow.py` `L1_L2_ARCHITECT_OWNERS` 硬拦截）：所有 L1 领域总体设计与 L2 子系统总体设计/跨模块契约均由对应领域架构师唯一主笔统稿（架构与 ISA `1.2`、算法演进 `1.1`、芯片总设与核内 L2 `p1_mas_pinlist.md` `2.2`、软件总设与编译器 L2 `3.2_compiler_overview_lld.md` `1.3`、测试总设 `4.1`、FPGA 总指南 `2.3`），同域子席反向会签；所有 L3 单模块详设由对应模块研发/验证席位主笔，必经领域架构师与直接下游席位独立评审。
- **双层验证物理隔离**：各研发席位在所属模块内编写**白盒自测（Dev UT）**；`4.1–4.4` 测试团队绝不共写研发代码，仅凭冻结契约在 `verif/` 下独立构建参考模型与**盲测验收（Independent QA/DV）**。

### 2.1 全栈 20 席“文档编写 × 代码开发 × 验证与内审”权责对照表

为消除跨组职责模糊与越界改写，下表按席位逐一列出全栈 20 个物理执行席位的合署关系、唯一主笔或会签文档清单、源码物理归属目录以及白盒自测与组内第一道评审职责。`scripts/check_workflow.py --seat <id>` 以该表为权威边界白名单：例如软件架构师 `1.3` 唯一执掌 L1 软件总设、L2 `3.2_compiler_overview_lld.md` 与 `sw/compiler/ir/*.py` 冻结契约，而 `3.2a/b/c` 仅能在各自前中后端子目录与 L3 模块详设内落盘。

**表 2-1a：全栈 20 席文档主笔/会签、源码归属、验证测试与组内评审权责总表**

| 席位 | 角色定位（合署机制） | 负责编写的文档（含 6 大客户指南专章） | 归属源码 / 冻结真源目录 | 验证测试与第一道组内评审职责 |
| :---: | :--- | :--- | :--- | :--- |
| **`0.1`** | 项目经理（PM · 主调度） | `AGENTS.md`、`README.md`、`docs/{project_plan,engineering_ledger,README,glossary}.md`、`agents/`、`.agents/skills/` | `scripts/`（除 `eval_kernel.py`）、`docs/assets/` 公共顶层图表 | 执行第二道 PM 集成门禁与冷启动读者实质通读核验、6 类动态协调；绝不代写业务文档/代码或兼任红队 |
| **`1.1`** | AI 算法分析师（`1.1–1.3` 联席） | **唯一主笔** `docs/algo_to_arch_optimization.md`（L1）；会签架构与软件总体文档 | 无业务实现代码（维护算法拆解与混合精度微规范提案） | 核算算术强度与整网掉点红线（YOLOv8s mAP `<1%`、Qwen PPL `<0.3`）；架构四方互审量化策略 |
| **`1.2`** | 芯片微架构 & ISA 架构师（`1.1–1.3` 联席） | **唯一主笔统稿** `docs/architecture_rationale_4t_20t.md`（L1）、`docs/microarchitecture_core_detail.md`（L1）、`docs/chip_parameterized_spec.md`（L1）、`arch/specs/npu_isa_v1.md`（L2） | `arch/configs/{npu_isa_v1,npu_sku_params}.jsonc` 及派生 `rtl/include/*.svh` | 校验 39 条 ISA 位域正交性与 301 KB SRAM/队列闭合；协同 `2.2` 主持芯片组 L3 详设架构内审 |
| **`1.3`** | 软件与编译器架构师（`1.1–1.3` 联席） | **唯一主笔统稿** `docs/software_design_master.md`（L1）与 **`sw/compiler/docs/3.2_compiler_overview_lld.md`（L2 编译器总体设计，含外部用户 `npuc` CLI 指南）** | **唯一 Schema Owner**：`sw/compiler/ir/{graph_ir,schedule_ir,op_contract,machine_ir,npub_format}.py`、`sw/runtime/include/npu_hal.h` | 维护契约白盒单测 `test_ir_contracts.py`；主持软件组全部 5 篇研发 L3 详设架构与深度内审 |
| **`1.4`** | PPA 量化守护者 | `verif/ca_model/{p1_ca_model_lld,iter1_ca_calibration_report}.md`（**含外部用户 `ca_model.cli` 指南**）；会签架构总设 | `verif/ca_model/`（含 `roofline.py`）、`sw/common/hw_cost_primitives.py`、`ppa/` | 维护 `test_ca_model.py` 与 `CA vs. RTL` 周期校准回归（单点 `≤10%`/均值 `≤5%`）；执掌 PPA 门禁 |
| **`2.1a`** | 控制与前端 RTL 工程师 | 主笔 L3 `rtl/docs/2.1a_frontend_csu_lld.md`；反向会签 `chip_design_master.md` 与 `p1_mas_pinlist.md` | `rtl/global_csu/`、`rtl/core_frontend/`、`rtl/common/` | Verilator Lint 零警告 + `audit_rtl_depth.py` 0 Latch/0 FF 退化；经 `2.2+1.2` 架构评审后交 `4.1` 盲测 |
| **`2.1b`** | 访存与片上互联 RTL 工程师 | 主笔 L3 `rtl/docs/2.1b_tma_l1xbar_lld.md`；反向会签 `chip_design_master.md` 与 `p1_mas_pinlist.md` | `rtl/tma/`、`rtl/l1_xbar/`、`rtl/common/` | 同上，自检 AXI4 4KB 拆包、`SLVERR/RESET` 抽干与 4-BG 仲裁逻辑深度 |
| **`2.1c`** | 计算数据通路 RTL 工程师 | 主笔 L3 `rtl/docs/2.1c_mxu_ppu_vec_lld.md`；反向会签 `chip_design_master.md` 与 `p1_mas_pinlist.md` | `rtl/mxu/`（含 3 级 `mac_pe`）、`rtl/ppu/`、`rtl/vector/`、`rtl/common/` | 同上，自检 `PHYS_K0=8/4/2` 静态折叠逐比特一致与无异步复位算术流水吸收 |
| **`2.2`** | SoC 集成 & ASIC PPA 架构师 | **唯一主笔统稿** `docs/chip_design_master.md`（L1）与 **`rtl/docs/p1_mas_pinlist.md`（L2 核内总体接口与跨模块 Pinlist）**；主笔 L3 `rtl/docs/2.2_soc_integration_ppa_lld.md`（**含客户 SoC IP 集成指南**） | `rtl/soc_top/`（双时钟格雷码 CDC 与多核顶层）、`ppa/`（Yosys 4T 完整综合） | 协同 `1.2` 主持芯片组 `2.1a-c / 2.3` L3 详设与综合深度内审；实跑完整 4T Yosys PPA/LTP 回填 `1.4` |
| **`2.3`** | FPGA 物理实现与上板工程师 | **唯一主笔统稿** `docs/fpga_bringup.md`（L1）；主笔 L3 `fpga/kv260/kv260_bringup_lld.md`（**含客户与 FAE 上板手册**）；会签芯片总设 | `fpga/kv260/`（折叠顶层包装、Vivado Tcl/XDC、`.dtsi`、实板脚本） | XDC 零 `-quiet` 漏匹配 + Vivado 4 项物理断言；经 `2.2+1.2` 内审后协同 `3.3 / 4.4` 完成实板 0-ULP |
| **`3.1`** | NPU 算子库工程师（2B 拆 `3.1a/b`） | 主笔 L3 `sw/kernels/docs/p1_kernels_lld.md`（**含高阶客户自定义算子扩展指南**）；反向会签 `software_design_master.md` 与 `3.2_compiler_overview_lld.md` | `sw/kernels/`（Contract v2 `OpFamily`、`pack_weights()`、Tier-1/2 `TacticPool`、`tactic_cost_cache.py`） | 维护算子白盒单测 `test_p1_kernels.py` 与 `eval_kernel.py` 自检；经 `1.3` 架构评审及下游 `3.2b` 盲读后交 `4.2` |
| **`3.2a`** | 编译器前端与量化子席 | 主笔 L3 `sw/compiler/docs/3.2a_frontend_quant_lld.md`；反向会签 `1.3` 统稿的 `3.2_compiler_overview_lld.md` | `sw/compiler/frontend/`、`sw/compiler/midend/` | 维护白盒单测 `test_32a_frontend_quant_whitebox.py`；经 `1.3` 架构评审与下游 `3.2b` 盲读后交 `4.3` |
| **`3.2b`** | 编译器调度与 L1 规划子席（可与 `3.2c` 合署） | 主笔 L3 `sw/compiler/docs/3.2b_scheduler_l1_lld.md`；反向会签 `1.3` 统稿的 `3.2_compiler_overview_lld.md` | `sw/compiler/backend/` 前段（`tiler.py`、`l1_allocator.py`、`loop_agu_lower.py`、`weight_packer.py`） | 维护 `test_32b_scheduler_l1_whitebox.py`；经 `1.3` 架构评审与下游 `3.2c` 盲读后交 `4.3` |
| **`3.2c`** | 代码生成与打包子席（可与 `3.2b` 合署） | 主笔 L3 `sw/compiler/docs/3.2c_codegen_npub_lld.md`（含底层 `.npub` 128 B 偏移表与 `inspect/disasm` 字段诊断）；反向会签 `1.3` 统稿的 `3.2_compiler_overview_lld.md` | `sw/compiler/backend/` 后段（`pipe_scheduler.py`、`csr_optimizer.py`、`codegen.py`）、`isa_spec.py`、`cli.py` | 维护 `test_32c_codegen_gates_whitebox.py`、`test_p1_compiler.py`；经 `1.3` 架构评审与下游 `3.3` 盲读后交 `4.3` |
| **`3.3`** | Host CPU Runtime & HAL 工程师 | `sw/runtime/docs/p1_runtime_hal_lld.md`（**含嵌入式客户 C SDK 与 `npu_mlp_smoke` 手册**）；会签 `software_design_master.md` | `sw/runtime/`（8 原语 `NpuHal` 三后端加载器、`.npub` C 校验器、`npu_mlp_smoke`） | 维护 `sw/runtime/tests/` C/C++ 单测与 KV260 6 项自检；担任 `3.2c` `.npub` 文档下游盲读审阅人，交 `4.4` 盲测 |
| **`4.1`** | 芯片验证工程师（HW DV） | **唯一主笔统稿** `docs/test_design_master.md`；主笔 `verif/pv_model/p1_pv_model_lld.md`（2B 拆册）与 `verif/docs/4.1_hw_dv_lld.md` | `verif/pv_model/`、`verif/ut/`、`verif/core_isg/`、`sw/runtime/hal/npu_sim_bridge*` | 独立盲测 7 模块 + `npu_kv260_top` × 5 网表、X-prop、互质 CDC 与 Verilator 三维覆盖率；主持测试组互审 |
| **`4.2`** | 算子独立测试工程师（Kernel QA） | `verif/docs/4.2_kernel_qa_lld.md`；会签 `test_design_master.md` | `verif/kernel_qa/`、`scripts/eval_kernel.py`（单命令微核自动评测底座） | 独立 `FP64 + Fraction` 真值压测 `3.1` 全部微核尾块/极值/64B 哨兵与 56 组 RTL 0-ULP；参加测试组互审 |
| **`4.3`** | 编译器独立测试工程师（Compiler QA） | `verif/docs/4.3_compiler_qa_lld.md`；会签 `test_design_master.md` | `verif/compiler_qa/` | 独立盲测 `3.2a-c` 图融合等价、量化红线、`23/23` 负面注入、6 类最优性与复杂图切片 RTL 0-ULP |
| **`4.4`** | 驱动与系统测试工程师（Sys/E2E QA） | `verif/docs/4.4_sys_e2e_qa_lld.md`；会签 `test_design_master.md` | `verif/e2e/` | 独立签核 48-bit DMA/脏 Cache/异常软复位与真磁盘 `.onnx → npuc → C Runtime → PV==Sim==KV260` 终验 |
| **`5.1`** | 独立对抗审查 Agent（Red-Team） | 无（仅输出结构化 `PASS / REVISE / BLOCK` 审计报告，全仓严格只读） | 无（只读） | 执行第三道关键闸门对抗审计（契约冻结、新规则试点、大里程碑收口：零源码盲读 + 跨栈死锁反例 + 规则元审计） |

### 2.2 三道质量检视防线（分层把关，杜绝 PM 兼任红队或团队甩锅）

每次设计重构（Wave 1–3）与代码合入（Wave 4）均须依次穿过以下三道职责互补、会话物理隔离的质量防线，严禁 `0.1 PM` 越俎代庖兼任红队或一线研发直接把未经架构师内审的草稿抛给下游。第一道防线在独立 `--reviewer` 只读会话中消化 80% 架构偏离与下游对接盲区，第二道防线由 `0.1 PM` 执行确定性脚本门禁与冷启动读者 7 问通读，第三道防线由零历史上下文的 `5.1` 独立红队执行零源码盲读与跨栈反例审计。

**表 2-1b：全栈交付三道质量检视防线与职责边界表**

| 防线层级 | 检视主体 | 触发时机 | 核心检视职责与打回机制 |
| :--- | :--- | :--- | :--- |
| **第一道：领域架构师文档与代码双检视 + 直接下游盲读互审** | 各域架构师（`1.2 / 1.3 / 2.2 / 4.1`）+ 直接下游消费席位（**与执笔席位互斥，全新独立只读会话**） | 每次设计文档（Wave 1–3）与模块代码（Wave 4）提交 PM 前必做 | **在组内消化 80% 技术细节、干瘪摘要与图文码偏离问题**：L3 模块详设必经本域架构师 + 直接下游冷启动盲读（严抓 `npu-design-doc` v3.9 分层配图、**图表与设计意图/代码实现 1:1 对齐**、渐进叙事、数值算例、零包袱寻优与下游零猜测对接）；Wave 4 模块源码写完必经本域架构师只读 Code Review（芯片/FPGA 归 `2.2+1.2`，软件归 `1.3`[+`1.4`]，测试归 `4.1` 交叉检视）；L1/L2 架构师主笔文档由同域研发子席反向挑刺会签 |
| **第二道：`0.1 PM` 集成门禁与冷启动读者实质通读** | `0.1 PM` | 团队内审与 `4.x` 盲测完成后、呈交人类或过闸前 | **废除走过场“快检”，严把 6 项实质关**：① 主笔席位与四波次推进序合规，文档变更必跑 `--doc-impact` 派单同步代码与源码前 35 行头注释；② 架构师文档/代码双审、`[DIAGRAM-CODE-GAP]` 架构师裁决清零、`4.x` 盲测、`audit_svgs.py --dump-text`、`audit_doc_substance.py` 与回归测试 `rc=0`；③ 表 2-2 爆炸半径闭环；**④ PM 亲自以冷启动读者视角通读全文核验反摘要化 7 问（含全景图与底层冲突/交织原理专图分层单责配图、总体测试维度先行）**；⑤ 测试四列台账与 5 维 PPA 对账；⑥ 设计期与 Step 0 盲读包零业务源码泄漏 |
| **第三道：`5.1` 独立红队关键闸门对抗审计** | `5.1 独立红队`（全新零历史只读上下文） | 契约冻结（`G1/ECO`）、规则试点（`WAVE-2A`）、设计波次定稿（`Wave 1–3`）与代码里程碑收口（`Wave 4 / G2/G3/G4`） | 先做 Step 0 零源码盲读与硬件地址因果链推演（干瘪摘要体或图示堆砌失焦一律判 `P1 REVISE`）；封存盲读后在 Wave 1–3 禁拿旧代码反卡更优新设计，但**必须交叉核查图表与设计意图/基线代码是否存在未标注阶段差异的静默 gap（触发 `[DIAGRAM-CODE-GAP]` 交架构师定责）**；Wave 4 单向核查 `Diagram == Frozen Design == Code`、跨栈死锁反例与 `[RULE-FRICTION]` 规则元审计 |

### 2.3 跨团队中间过程对话、双向方案 PK 与三级裁决机制

由于各席位运行在物理隔离的独立会话中，上下游耦合澄清、技术方案分歧（含执笔席位对审核人 `--reviewer` 误判意见的抗辩申诉）与图文码不一致定责统一通过 5 类结构化信标经 `0.1 PM` 路由，严禁私下写脏代码妥协、用“示意图”敷衍或单方一言堂：
1. **五类对话与定责信标**：`[INTERFACE-QUERY]`（耦合细节确认）、`[CONFLICT-PK]`（跨模块方案分歧或审核抗辩，必附“冲突焦点 + 我方量化收益/代价 + 对方方案风险”）、`[CONTRACT-ECO]`（冻结契约死角变更申请，受阻点挂起防脏写）、**`[DIAGRAM-CODE-GAP]`（图表 ↔ 设计意图 ↔ 代码实现不一致定责信标：严禁盲目迁就旧代码改图或静默留白，交领域架构师裁决究竟是图错、码错还是设计意图错，并指派对应团队修改闭环）**、`[RULE-FRICTION]`（坏规则减法吹哨）。
2. **双边对等举证（限时 1–2 轮交叉 PK）**：PM 收到 `[CONFLICT-PK]` 或 `[CONTRACT-ECO]` 后严禁单方拍板，必须转交耦合对手方给出反方量化答辩（或折中方案 C），1–2 轮内收敛论据。
3. **三级裁决权限与全链路广播**：① 局部交界实现分歧（不破规格与 PPA 红线）由域架构师 `1.2/1.3` + `1.4` 按**全系统净收益**裁决；② 修改冻结契约走 `1.1–1.4` 联席 `ECO` + `5.1` 复核；③ 触及产品规格/精度退让或双边路线势均力敌时，由 PM 提炼《A vs. B 量化权衡卡》报人类总架构师拍板。裁决一旦做出，立即落盘更新唯一契约/文档（记入 `DEC-*`），并由 PM **同步广播给全部耦合上下游及 `4.x` 盲测席位**。

### 2.4 `0.1 PM` 静态分工之外的六类过程动态协调职责

在真实项目推进中，凡遇到静态席位表覆盖不到的接缝与动态变化，由 `0.1 PM` 主动统筹协调：
1. **跨团队“灰色无人区”故障二分定责（Cross-Stack Triage）**：全栈联调出现跨层精度偏差或偶发死锁时，立即组织按 `GraphIR → PV Model → Verilator RTL → Host HAL` 二分切分责任面，指定牵头席位闭环，严防跨组踢皮球；
2. **关键路径“去阻塞（Unblocking）”调度**：避免下游串行空等（如硬件流水改造初期协调 `2.1 + 1.4` 先锁定 `hw_cost_primitives.py` 新耗时公式，让软件基于 `PV Model` 并行开发；板卡未到货时拆分 `G2-Sim` 与 `G2-Board`）；
3. **全局稀缺预算的跨团队净收益仲裁**：当 `2,535 kGE` 面积、`301 KB` SRAM、`16` 个 Event 槽位或 `< 5 μs` 热路径延迟发生跨组局部最优冲突时，拉齐 `1.1–1.4 + 2.x + 3.x` 核算全系统净收益账（重大权衡整理备选方案报人类拍板）；
4. **跨栈交界共享基础设施协同**：统筹 `scripts/eval_kernel.py`、`npu_sim_bridge`、`gen_ssot_headers.py` 等多方共用工具的“协议先行 → 下游适配 → 全栈回归”升级节奏；
5. **地基技术债清偿与功能节奏控制**：将阻塞下一代地基的 P0 技术/文档债（如四引擎串行底座、文档新旧接口混写）前置清零，非主线生态冻结入池；
6. **并行期全栈基线广播与瓶颈席位弹性拆合**：实测基线刷新后主动向全栈广播拉齐口径；按负载瓶颈动态拆席（`2.1a/b/c`、`3.1a/3.1b`）或允许紧耦合相邻席位低摩擦合署（`1.1–1.3`、`3.2b+3.2c`）。

---

## 3. 跨团队契约联动与 HW→SW 爆炸半径分级

凡触碰冻结契约（`arch/configs/`、`sw/compiler/ir/`、`rtl/docs/p1_mas_pinlist.md`、`sw/runtime/include/`）或硬件 PPA 调整，必须对照下表评估全栈改造成本并经架构契约联席与 `5.1` 审验后方可立项（完整 10 项 SSOT Owner 清单见 [工程历史台账](engineering_ledger.md)）：

**表 2-2：硬件微架构 PPA 变更对软件与验证全栈的量化耦合与爆炸半径矩阵（HW → SW Blast Radius）**

| 硬件变更维度（典型 PPA 调整场景） | 耦合级别 | 受影响软件/验证组件 | 量化改造成本与隔离机理 |
| :--- | :---: | :--- | :--- |
| **1. `PHYS_K0`（`8/4/2`）、`L1` 容量、`AXI` 位宽、主频** | **`L0`（零代码）** | 仅 `arch/configs/npu_sku_params.jsonc` | `~0` 人日：全栈动态读 SKU SSOT，`.npub` 对 `PHYS_K0` 零修改通用 |
| **2. 流水级数 / 启动排空拍数（如 3 级 `mac_pe D_pipe=3`、TMA 16-Out）** | **`L1`（仅代价）** | `1.4 CA`、`sw/common/hw_cost_primitives.py`、`4.1`、`4.3` | `~0.5` 天：同步共享原语公式、CA 重标定与 `4.3` 门限；0 影响功能正确性 |
| **3. 新增数据类型 / `SFU` 函数 / 增量 `PPU` 融合能力** | **`L1`（增量）** | `3.2a` 量化/能力表、`3.1` 策略、`4.1/4.2` | `~1–3` 天：ISA 预留 `dtype[3:0]` 与声明式能力表增量注册，不破坏既有路径 |
| **4. 反转 `PPU` 既有级序、改 `4-BG / pp_xor` 或 `16×8×16` 阵列几何** | **`L2`（高危红线）** | 全栈重写（`3.1 / 3.2a-c / 1.4 / 4.1-4.3`） | `~1–2` 周：动摇分形权重与无冲突不变量，非重大收益且未经 `G1` 重审严禁改动 |
| **5. 同步原语（`16×4b` Event / 4 级 Loop / `@AGU`）或 `CSU` MMIO** | **`L2`（高危红线）** | `3.2c` 链接器、`3.1`、`3.3` HAL、`4.1/4.4` | `~3–7` 天：冲击静态 0 死锁证明引擎与 C ABI 三轴版本兼容 |

---

## 4. 迭代路线图与双阶门禁（Iter-0 → Iter-3B）

![图 4-1：Edge-AI NPU 四团队协同、当前里程碑红旗进度与分阶段端到端闭环甘特图](assets/npu_project_roadmap_gantt.svg)

> **双阶门禁与近期战线收敛**：① 硬件采购与本地仿真解耦为 **`G2-Sim`**（已完成）与 **`G2-Board`**（KV260 到货异步核销）；② 签核门禁实事求是拆分为 **`G3-RTL`**（开源工具链 100% 实测闭环）与 **`G3-Tapeout`**（接入 Foundry PDK 与商业 EDA 后端）；③ **收敛近期战线**：视觉体验 Web App（`apps/vision_demo/`）已随 `Iter-2A` 同步交付，其余外围生态工作包（Qwen 对话 Web App、`llama.cpp / ONNX Runtime EP / vLLM`、Linux `drivers/accel/` DRM）统一归入 **`Post-G2-Board / Iter-3+` 生态扩展池**。

**表 4-1：全周期迭代阶段、验证锚点与门禁定义总表（`G0..G4`）**

| 迭代阶段 | 锚定模型 / 目标 | 活性 ISA | 核心交付范围 | 门禁与量化准出标准 | 当前状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`Iter-0`** | 契约与 SSOT 冻结 | 39 条全量编码冻结 | `npu_isa_v1.jsonc` / `npu_sku_params.jsonc`、三语生成器、IR/HAL 契约 | **`G1`**：五方联签 + 5.1 清零 | **已闭环** |
| **`Iter-1`** | 2-Layer INT8 MLP + Res | 19 条活性 P1 | 全栈打通（`.onnx → npuc → C Runtime → PV == RTL(K0=8/2)`）、3 级 `mac_pe`、Contract v2 与 3 类复杂切片 | **`G2-Sim`**：232/232 全绿、Line `92.87%` / Branch `91.19%`、CA `3.08%`；**`G2-Board`**：KV260 `K0=2 @ 100 MHz` 实板 `0-ULP` | **`G2-Sim PASS`** · `G2-Board` 待购板 |
| **`Iter-2A`** | **2A-1**：`mlp_64x192x192` 全流水；**2A-2**：`ResNet-18` & `YOLOv8s INT8` + 自动寻优底座 | `24` 条活性（+`IM2COL / RESIZE / VEC_FMA / VEC_CAST / VEC_SFU(LUT)`） | **先消债再叠功能**：`Phase 2A-1` 落地 `OPT-I2-01..06` + `CONTRACT-ECO-21C-04` 并同步 `SW-ECO-01..03`；`Phase 2A-2`（Option A 全 NPU 零 CPU 回退）补齐 Vision 6 大算子族、`4 KB LUT_SRAM` 0-ULP `SiLU`、Per-Ch 非对称 PTQ/QAT、`PPU UINT8/FP16 (0x8)` 与 `OPT-EVAL-AI-LOOP` 自动寻优闭环 | **2A-1 子闸门**：`mlp_64x192x192 = 6,346 < 6,500` 拍、全片 `ltp = 120 ≤ 120`、`CA MAE = 0.60% / Max = 3.73%`；**2A-2**：`YOLOv8s` 零中途 CPU 回退 + Host DFL/NMS `IoU ≥ 0.95`、MFU `58.1%–68.1%`（门限 `≥ 55%`）、22 点 `CA MAE = 0.56% / Max = 4.08%`、4T Yosys **`~1,760.5 kGE / 36×$mem_v2 (301 KB) / 9/9 ltp ≤ 120 / 0 $_DLATCH`**、`eval_kernel --write-cache` 真 RTL 实测提速 **`~16%`** | **`Iter-2A (2A-1 + 2A-2)` 全栈闭环（`5.1 PASS` · `337/337` pytest + `12/12` C++ + `8/8` L1 UT）** |
| **`Iter-2B`** | **2B-1**：`Qwen2.5-0.5B` 同构闭环；**2B-2**：`Qwen2.5-3B` 切片 + 4T PPA | Gen-1 全量 35 条（+W4A8 / FP16 / BF16 / SFU / `KV_APPEND`） | `3.1` 拆 `3.1a/3.1b`；2B-1 先在 `0.5B` 上分钟级跑通 Prefill+Decode RTL 0-ULP；2B-2 补齐 FlashAttention-2、长上下文 KV-Cache 与 4T 全覆盖收敛 | **`G3-RTL`（开源闭环）**：Line `≥ 95%` / Toggle `≥ 90%` / FSM `100%`、多 Seed X-prop + 互质 CDC + `Axi4ProtocolChecker` 0 违例、Yosys 0 Latch、PPL `< 0.3`；**`G3-Tapeout`（流片后端）**：接入 PDK 后过 MMMC STA / UPF / DFT / SDF GLS / 100% LEC | 待启动 |
| **`Iter-3A`** | YOLOv8s + `0.5B` 主力 / `3B` 切片实板 | Gen-1 全量 35 条 | KV260 `PHYS_K0=4 @ 150–200 MHz` 时序收敛（`WNS ≥ 0`）与真实 PS–PL 双模态 0-ULP 验机 | **`G4`**：Vivado 4 项物理断言全绿 + 实板与仿真逐字节一致 | 待启动 |
| **`Iter-3B`** | 10B LLM (TP4) + 4 路视觉 (DP4) | 激活 P3（+4 条 `BARRIER` 等） | 4× 同构 `NPU Core` + Shared L2 (2–4 MB) + 广播 NoC + TP4/DP4 切分 | **Gen-2 签核**：4 核线性扩展与跨核一致性 0 死锁 | 待启动 |
| **`Post-G2-Board / Iter-3+`** | 外围生态扩展池（当前冻结） | — | Qwen 本地对话 Web App Demo、`llama.cpp / ONNX Runtime EP / vLLM` 推理框架适配层、Linux 主线 `drivers/accel/` DRM + IOMMU 内核驱动 | `Iter-2B` 与 `G2-Board` 闭环后按需立项解冻 | **冻结（待主线收口）** |

---

## 5. 活跃迭代与 Open Backlog

本节集中登记当前处于活跃推进或挂起等待的架构契约决议、硬件流水化优化单（`OPT-I2-*`）、全仓设计文档重构波次（`WAVE-2A / WAVE-2B`）以及冻结中的外围生态扩展池。每一条目均绑定唯一归属席位、可证伪量化验收门限与目标合入阶段（如 `OPT-I2-01` 要求 `tma_top` 逻辑深度由 `248` 压降至 `≤ 120`）；凡已过闸闭环的历史战报与复盘项一律迁入 `docs/engineering_ledger.md` 归档，确保主看板始终聚焦当期关键路径。

<a id="54-全栈遗留问题待拍板决策与优化项动态台账open-backlog--optimization-tracker"></a>

**表 5-1：全栈活跃优化单、待核销门禁与生态冻结池（Open Backlog）**

| 编号 | 类别 / 优先级 | 归属席位 | 核心任务与量化验收目标 | 目标阶段 | 状态 |
| :---: | :---: | :---: | :--- | :---: | :---: |
| **`DEC-I2-KRN-SCHED-BOUNDARY`** | 架构决议 · P0 | `1.3 / 3.1 / 3.2b` | 确立类比 `GCC/ld ↔ libc` 的 5 项白盒契约 v2（`op_contract.py`）与两档 `TacticPool` 解耦边界 | Iter-1 v2.3 落地 | **已闭环** |
| **`OPT-I2-01`** | 硬件性能+时序 · **P0** | `2.1b TMA` + `1.4` | `TMA_LD` 升级 16-Outstanding 流水与关键路径拆拍（实测 `16 KB` `1,089 → 519` 拍、`tma_top ltp 248 → 82`） | **`Phase 2A-1`** | **已闭环（`1e2d238`）** |
| **`OPT-I2-02`** | 硬件性能 · **P0** | `2.1c PPU` + `1.4` | `PPU_STORE` 串行 FSM 改造为 3 级真流水 `1 cyc/半行`（实测 `1,553 → 272` 拍、`ppu_top ltp 174 → 90`） | **`Phase 2A-1`** | **已闭环（`1e2d238`）** |
| **`OPT-I2-04` + `ECO-21C-04`** | 硬件性能+面积 · **P0** | `2.1c MXU` + `2.2` | `IBUF_A` 由 2 KB FF 升级为 **`8` 块 `32×128b (512 B) = 4 KB` `1R1W` 斜向交错同步宏 + `64 B` 缓冲**（4 切片覆盖 `K_t ≤ 256` 跨列零驱逐，`64×256×64` 实测 `626` 拍、`mlp_64x192x192` 实测 **`6,346` 拍 `< 6,500`**，较 Iter-1 纯逻辑降 `-141.7 kGE`、扣宏后净省 **`~102–112 kGE`**，`mxu_top ltp 59/62`、`28×$mem_v2 (297 KB)` 0 退化） | **`Phase 2A-1`** | **已闭环（`91871f0` / `df7e4b9`）** |
| **`OPT-I2-03`** | 硬件性能 · **P1** | `2.1b TMA` + `1.4` | `TMA_ST` 改造为 16-beat 长突发流式写出 + 多在途 `BRESP`（实测 `16 KB` `2,564 → 551` 拍，提速 `4.65×`） | **`Phase 2A-1`** | **已闭环（`1e2d238`）** |
| **`OPT-I2-05`** | 硬件性能 · **P1** | `2.1c VEC` + `1.4` | `Vector ALU` 改造为 2 级流水 `16 elems/cyc`（实测 `vector_top ltp 168 → 113`、`VEC_CHK_BOUNDS` 零半脏写） | **`Phase 2A-1`** | **已闭环（`1e2d238`）** |
| **`OPT-I2-06 / L1-XBG`** | 编译器调度 · **P1** | `3.2b` + `4.3` | 配合 `OPT-I2-04` 放开大 `K_t` 策略并在 `Aux` 轻量层将 `B_slot1` 映至空闲 `BG3`（实测 L1 冲突率 `8.22% → 0.09%`、MFU `68.01% → 72.86%`） | **`Wave 4 / Phase 2A-1`** | **已闭环（`6baf82d` / `c076a31`）** |
| **`OPT-EVAL-AI-LOOP`** | 自动寻优底座 · **P1** | `1.3 / 3.1 / 3.2b-c / 1.4 / 4.2–4.4` | 完整设计并落地 `TacticCostCache v1.0`（7 元键 + `sw/common/shape_key.py` + 原子写盘/防投毒）、`eval_kernel.py`（`--tactic-module` 锦标赛 + 7 枚举 / 6 条 `actionable_hints` + 条件准入闸门）与 `npuc compile --cost-cache`（真 RTL E2E 实测提速 `~16%`、0-ULP、`maxpool2d_sppf` 提速 `3.87×`） | `Phase 2A-2` | **已闭环（`5.1 PASS`）** |
| **`PHASE-2A2-DESIGN-FREEZE`** | 设计先行与全栈交付 · **P0** | 全仓 15 席 + `5.1` 红队 | 完成 `Phase 2A-2`（Vision CNN 全 NPU 零 CPU 回退 + `OPT-EVAL-AI-LOOP`）Wave 1–3 全套 23 份 L1/L2/L3 设计文档零语境第一性原理冷读（`23/23 GOOD`）与 Wave 4 全栈实现、四席只读 Code Review、独立盲测及 `5.1` 红队终审（`0 P0 / 0 P1` 获 **`PASS`**） | `Phase 2A-2` Wave 1–4 | **已闭环（`5.1 PASS`）** |
| **`GAP-PPA-STA-PWR`** | 后端指标 · **P1** | `2.2` + `2.3` + `1.4` | `G3-RTL` 阶段经 KV260 Vivado + 开源 OpenSTA 补齐主频/功耗；商业 MMMC STA/GLS 归 `G3-Tapeout` | Iter-2A / 2B | 跟踪中 |
| **`G2-Board (WP-17b)`** | 实板门禁 · **异步** | `2.3` + `3.3` + `4.4` | KV260 到货后执行 x86 Vivado 出流（`PHYS_K0=2 @ 100 MHz`）与实板 `/dev/uio0` + CMA + ARM Cache 验机 | 到货后异步核销 | 待硬件采购 |
| **`SW-ECO-01..03`** | 跨栈软件契约根治 · **P0** | `1.3` + `3.1 / 3.2a-c / 3.3` + `4.2–4.4` | 全 16 槽干涉着色与虚拟局部事件、`@AGU pp_xor` 充要不变式与 6 组跨 BG 乒乓、`128 B NpubHeader` `0x58–0x6F` `ext_io_min_bytes[3]` 全 8 槽 `O(1)` 物理围栏 + `act_zp/relu_zp` 分离 | `Wave 4` 全栈闭环 | **已闭环（`78d507d / 6baf82d / c076a31`）** |
| **`WAVE-2A-SW-PILOT`** | 文档试点重构 · **P1** | `1.3`（L1 总设 + L2 `3.2` 总览）、`3.1`（L3）、`3.3`（L3）+ `5.1` | 由软件架构师 `1.3` 按 v3.7 统稿 L1 软件总设 v4.1 与 L2 `3.2` 编译器总览（并入 `SW-ECO-01..03`，完成图 3-2 端口并发/运行期 `outer N, inner K` 视觉主次与图 3-3 物理子 Bank 长条对比图重绘），再由研发 `3.1` 与 `3.3` 先精读上游 L1/L2 总设后零包袱重构各自 L3 详设，经三道防线 + 人类首轮审阅放行扩面 | `Iter-2A` 前置/并行 | **已闭环（含人类审阅反馈图 3-2/3-3 重绘落盘）** |
| **`WAVE-2B-HW-VERIF`** | 文档全仓收口 · **P1** | `3.2a/b/c` + `1.1–1.4` + `2.1–2.3` + `4.1–4.4` + `5.1` | 全仓剩余 L1/L2 总设（`2.3 / 4.1`）与 14 篇 L3 详设（Batch B1 `3.2a/b/c`、Batch B2 `2.1a-c/2.2/2.3`、Batch B3 独立拆册 `4.0a PV Model` + `4.1–4.4` + `1.4 CA Model`）及跨栈微调，严格走完三道独立质量防线（`--reviewer` + PM 冷读 + `5.1` 红队 `100% PASS`），导出 `--doc-impact` 锁定 Wave 4 同步清单 | `Wave 1–3` 全仓冻结 | **已闭环（100% PASS · 解锁 Wave 4）** |
| **`WAVE-3R-V38-READABILITY`** | 人类可读性升级 · **P1** | `3.2b`（样板）+ 批次 1（`1.3 / 3.2a / 3.2c`）+ 批次 2（`1.4 / 2.1b / 2.1c`）+ 批次 3（`4.1 / 4.2 / 4.3`）+ `5.1` | 按人类签核的 `npu-design-doc v3.9`（递归“目标 → 分析 → 结论”、一页摘要、附录分层、零裸下划线、禁用内部口语）与 `npu-pm-governance v2.6`（模型分级 + Track A/B 双轨隔离），完成全仓全部 10 篇高/中密核心详设可读性升级与 2 张新增机理 SVG，技术结论与白盒/盲测用例表 100% 零漂移 | `Wave 4` 前置收口 | **已闭环（100% PASS）** |
| **`WAVE-4-CODE-SYNC`** | 代码单向同步 · **P0** | 全研发/验证席位（见下表 5-4 分步拆解） | 按已冻结设计文档单向落地：`Phase 2A-1` 硬件全流水化（`OPT-I2-01..05` + `ECO-21C-04` 4 KB `IBUF_A`）+ 软件跨栈契约（`SW-ECO-01..03` + `OPT-I2-06`）+ 24 点周期模型重校准与独立盲测闭环（`243/243 PASS`、`mlp_64x192x192 = 6,346 < 6,500` 拍、`CA MAE 0.60%`、`4T Yosys 1,618.9 kGE / ltp 120 / 0 Latch`） | **`Wave 4 / Phase 2A-1`** | **已闭环（`5.1` 终审代码 0 P0/P1 + 文档口径刷新）** |
| **`P2-W4-GEN2-CLEANUP`** | 红队 P2 后续跟踪 · **P2** | `2.1c / 3.2c / 3.3` | 登记 Wave 4 盲测与 `5.1` 红队非阻塞 P2 项：① `ppu_top.sv` 在 `Gen-2 L1_KB=512` 下 `eff_stride==16384` 的 `mul8x14` 14-bit 截断收口；② `static_gate.py` 与 RTL/Runtime 对 `ext_stride_b==0` 行广播跨度口径统一；③ `3.3` `npu_runtime.c` 超时单向 `POISONED` 态锁存（`W4-E2E-POISON`）；④ `vector_top.sv` `VEC_CAST` 输入输出宽度不等时的 RTL 防御性 overlap 边界对齐（`Phase 2A-2 5.1 [P2-1]`） | `Iter-2B / Iter-3B` | **已登记跟踪** |
| **`DEMO-2A-VISION-APP`** | 可玩视觉 App · **P1** | `3.3 / 4.4 / 3.1 / 3.2 / 4.1` | 落地 [apps/vision_demo/](../apps/vision_demo/README.md) 本地零依赖 Web App，直跑真实官方预训练 `ResNet-18 (224×224)` 与 `YOLOv8n / YOLOv8s (320/640)`（真图 `npuc → .npub → C Runtime → PVModel` + CPU FP32 并排对照 + 4T CA 遥测 + 一键真 Verilator RTL `K0=8/2` 0-ULP 验真） | `Iter-2A` | **已闭环（`YOLOv8n` `Cos 0.9996 / 30+ dB` 0-ULP）** |
| **`ECO-POOL-POST-G2B`** | 生态扩展池 · **冻结** | `3.3` + `4.4` | Qwen 本地对话 Web App、`llama.cpp / ONNX Runtime EP / vLLM` 适配与 Linux `drivers/accel/` DRM 驱动 | `Post-G2-Board / Iter-3+` | **冻结** |

### 5.1 各团队设计文档目标任务分解与三道防线验收规约（`WAVE-2A-SW-PILOT` → `WAVE-2B-HW-VERIF`）

本节按 [`npu-pm-governance v2.6`](../.agents/skills/npu-pm-governance/SKILL.md)（含**全仓四波次正向推进 DAG、设计期零业务源码依赖与零既有包袱整网有效算力寻优门禁**）明确各主笔席位的职责边界、目标任务与三道检视防线闭环。所有执行席位开工前须精读 [`npu-design-doc v3.9`](../.agents/skills/npu-design-doc/SKILL.md)（含**分层单责配图 [全景图直观画几何流向 → 正文追问痛点 → 独立原理专图拆解底层闭环]、复杂算法逐步数值算例、L1/L2 测试先立总体维度版图**）与本席位领域 Skill；**`0.1 PM` 仅定义目标边界、分阶段必读真源与深度验收判据，不预设任何具体章节提纲，且在设计文档期严禁投递既有业务实现源码**。

#### 一、 第一阶段试点：`WAVE-2A-SW-PILOT`（软件栈 4 篇核心文档 · L1/L2 架构师 `1.3` 主笔 + L3 研发 `3.1 / 3.3` 主笔）

> **试点依赖顺序说明**：先由软件总架构师 **`1.3`** 结合跨栈硬件设计文档（`p1_mas_pinlist.md` 等）统稿 L1 `docs/software_design_master.md`（任务 A1）与 L2 `sw/compiler/docs/3.2_compiler_overview_lld.md`（任务 A2）；定稿后再由研发席位 **`3.1`（任务 A3）** 与 **`3.3`（任务 A4）** 放下存量 MVP 包袱完成各自 L3 模块详设并接受 `1.3` 架构评审。

**表 5-2：`WAVE-2A-SW-PILOT` 软件栈试点各席位目标任务与组内互审分解表**

| 任务与主笔席位 | 目标交付文档（`--seat` 边界） | 模块职责与本篇唯一归属定义（Single-Doc Ownership） | 设计期必读设计真源（零业务实现源码）与第一道评审人 |
| :--- | :--- | :--- | :--- |
| **任务 A1**：软件总架构师（`--seat 1.3`） | `docs/software_design_master.md`（L1） | L1 软件全栈总设（`1.3` 唯一主笔）：建立 No-SU 5 管道硬件下的“重编译静态编排 + 薄 Runtime”总体架构，对比业界路线与翻转条件，展开全栈架构图各层职责、端到端主线、总体测试维度及子文档导航 | 设计真源：`architecture_rationale_4t_20t.md`、`microarchitecture_core_detail.md`、`npu_isa_v1.md`、`rtl/docs/p1_mas_pinlist.md`、`arch/configs/*.jsonc`、`sw/compiler/ir/*.py`、`sw/runtime/include/npu_hal.h`。**第一道内审**：`3.1 / 3.2b / 3.3` 反向挑刺会签 |
| **任务 A2**：软件总架构师（`--seat 1.3`） | `sw/compiler/docs/3.2_compiler_overview_lld.md`（L2） | L2 编译器总体设计与 `npuc` 用户手册（**`1.3` 唯一主笔**）：对比业界 AI 编译器路线，逐框展开 `3.2a/b/c` 与 5 个白盒契约 API 解耦原理，分层绘制端到端四阶全景图与独立 Bank 冲突/交织零冲突专图，给出逐步数值算例、冻结 IR 语义、零黑话 `npuc` 用户手册及编译器六大总体测试维度 | 设计真源：`software_design_master.md`、`rtl/docs/p1_mas_pinlist.md`、`rtl/docs/2.1{b,c}_*_lld.md`、`arch/configs/*.jsonc`、`sw/compiler/ir/*.py`。**第一道内审**：`3.1 / 3.2a / 3.2b / 3.2c` 反向挑刺会签 |
| **任务 A3**：NPU 算子微核库研发（`--seat 3.1`） | `sw/kernels/docs/p1_kernels_lld.md`（L3） | L3 算子库详设：零包袱审视各算子微核最优块内流水、Contract v2 `OpFamily` 实现（对齐 `SW-ECO-01..03`：`pong_bank_group`、`act_zp` 尾块填充、虚拟 `local_evt`）、Tier-1/Tier-2 `TacticPool`、单 Tile 分形排布与 `TensorBinding → local_evt + SyncAnchor` 数值走查、自定义微核扩展与 `eval_kernel.py` 指南 | 设计真源：`software_design_master.md`、`3.2_compiler_overview_lld.md`、`rtl/docs/p1_mas_pinlist.md`、`rtl/docs/2.1{b,c}_*_lld.md`、`p1_ca_model_lld.md`、`sw/compiler/ir/{op_contract,schedule_ir}.py`。**第一道内审**：`1.3` 架构审查 + **直接下游 `3.2b` 冷启动盲读** |
| **任务 A4**：板端 Runtime 研发（`--seat 3.3`） | `sw/runtime/docs/p1_runtime_hal_lld.md`（L3） | L3 板端 Runtime 详设：8 原语 `NpuHal` 三后端多态、`.npub` 零信任加载校验顺序与三轴版本协商、IPC / `npu_sim_bridge` 边界协议、KV260 6 项真板机制、单 Job 时序数值走查及外部客户 C SDK 与 `npu_mlp_smoke` 手册 | 设计真源：`software_design_master.md`、`3.2_compiler_overview_lld.md`、`3.2c_codegen_npub_lld.md`、`chip_design_master.md`、`rtl/docs/2.1a_frontend_csu_lld.md`、`fpga_bringup.md`、`sw/runtime/include/npu_hal.h`。**第一道内审**：`1.3` 架构审查 + 下游 `4.4` 盲读核验 |

#### 二、 第二阶段分批推广：`WAVE-2B-HW-VERIF`（待 `WAVE-2A` 人类实读确认通过后启动）

**表 5-3：`WAVE-2B-HW-VERIF` 全仓分批收口各主笔席位目标任务与内审分解表**

| 批次与主笔席位 | 目标交付文档（`--seat` 边界） | 模块职责与存量冲突核销目标 | 第一道组内评审线与专项联动要求 |
| :--- | :--- | :--- | :--- |
| **Batch B1 · 编译器三段 L3 子详设**：`3.2a`、`3.2b`、`3.2c` | `sw/compiler/docs/{3.2a_frontend_quant_lld,3.2b_scheduler_l1_lld,3.2c_codegen_npub_lld}.md` | `3.2a` 聚焦图导入、无环切分、双层融合与量化推导及中间态图走查；`3.2b` 聚焦图级 L1 驻留 DP、跨层条带级联、`pp_xor` 分配与策略择优；`3.2c` 聚焦 `SyncAnchor` 事件着色、向量时钟零死锁检查、CSR LICM、SSOT 编码与唯一归属的 `.npub` 128 B 字节偏移表 | **第一道内审**：**`1.3` 架构审查** + 直接下游盲读（`3.2b` 审 `3.2a`、`3.2c` 审 `3.2b`、**`3.3` 盲读审 `3.2c` `.npub` 规格**）；核销 `3.2c` 残留 `67` 条旧数对齐 `66` 条（`528 B`） |
| **Batch B2 · 架构、芯片 RTL 与 FPGA**：`1.2`、`1.1`、`2.2`、`2.1a/b/c`、`2.3` | `1.2` 统稿 `docs/{architecture_rationale_4t_20t,microarchitecture_core_detail,chip_parameterized_spec}.md` & `arch/specs/npu_isa_v1.md`；`1.1` 主笔 `algo_to_arch_optimization.md`；**`2.2` 统稿 L1 `docs/chip_design_master.md` + L2 `rtl/docs/p1_mas_pinlist.md`** + L3 `rtl/docs/2.2_*.md`；`2.1a/b/c` 主笔各自核内 L3 `rtl/docs/2.1{a,b,c}_*.md`；`2.3` 统稿 L1 `docs/fpga_bringup.md` + L3 `fpga/kv260/kv260_bringup_lld.md` | **`1.2` 在 `microarchitecture_core_detail.md` 中为全部五大核内模块（`CSU/Frontend`、`TMA/L1-Xbar`、`MXU/ACC`、`PPU`、`VEC/SFU`）补齐类比编译器图 3-2 的“典型 ISA 指令空间切分流向 + 端口并发/流水节拍重叠”执行过程专图并与 `npu_isa_v1.md` 双向互指**；`2.2` 完整展开 `npu_top` 7 模块拓扑、时钟复位域、跨模块反压/排空协议与 SoC IP 客户集成指南；`2.1a-c` 展开微架构关键路径、完备 FSM 与典型指令空间+逐拍时序走查；`2.3` 完善零背景客户/FAE KV260 上板手册 | **第一道内审**：架构组 `1.1–1.4` 互审；芯片组 L3 由 **`2.2 + 1.2` 架构评审**，`2.2` 主笔的 L1/L2 由 `1.2 + 2.1a-c / 2.3` 反向会签 |
| **Batch B3 · 验证体系、PV 拆册与 CA 建模**：`4.1`、`4.2`、`4.3`、`4.4`、`1.4` | `4.1` 统稿 L1 `docs/test_design_master.md` + 拆册 L3 `verif/pv_model/p1_pv_model_lld.md` + `verif/docs/4.1_hw_dv_lld.md`；`4.2/4.3/4.4` 主笔 `verif/docs/4.{2..4}_*_lld.md`；`1.4` 主笔 `verif/ca_model/p1_ca_model_lld.md` | `4.1` 物理拆出 `p1_pv_model_lld.md` 并拉通双层验证总设；`4.1–4.4` 讲透测试平台架构、激励走查、代表性正/负例“测什么+为何测”及完整 `TC-ID ↔ test_*` 表；`1.4` 展开 5 管道周期方程与外部用户 `ca_model.cli` 指南，核销 `67` 条/`11,264 B`/`1,796`/`2,287` 旧数 | **第一道内审**：`4.1–4.4` 交叉检视边界/负例与夹缝，`1.4` 与 `2.1/4.1` 互核周期口径 |

#### 三、 标准执行、三道检视与打回返工闭环（Execution & Three-Line Review Loop）

每一批次严格按以下 5 步推进，各司其职、不越位不跳步：
1. **主笔席位按四波次先读上游与跨栈总设、零包袱完成设计，定稿后再同步代码**：严格按“Wave 1–2 架构师先行统稿冻结 L1/L2 → Wave 3 各模块只读上游与跨栈设计文档及 `.jsonc` SSOT（零业务实现源码依赖！），按 `npu-design-doc v3.9` 放下既有 MVP 包袱求取整网有效算力最优（必要时提 `[CONTRACT-ECO]` 升级契约）→ Wave 4 经 `--doc-impact` 同步重构/实现业务源码与头部 `Design-Doc / Sections`”单向推进，自跑通过 `audit_svgs.py`、`audit_doc_substance.py --strict-warnings`、`render_docs_html.py`、`check_workflow.py --seat <seat>`。
2. **第一道防线 · 领域架构师文档与代码双检视 + 直接下游盲读互审（独立只读会话 `--reviewer`）**：PM 拉起全新零执笔上下文会话，由与执笔席互斥的本域架构师（`1.2 / 1.3 / 2.2 / 4.1`）及直接下游席位分别在 Wave 1–3 审设计文档、在 Wave 4 审模块代码实现，实跑 `check_workflow.py --reviewer --base <pre_review_ref>` 验证 0 文件改动；检出问题打回原 Owner 会话修改闭环后再进第二道防线。
3. **第二道防线 · `0.1 PM` 六项集成与冷启动读者 7 问实质核验**：PM 核查主笔层级与 `--doc-impact` 代码同步、架构师双审与门禁 `rc=0`、表 2-2 爆炸半径、冷启动读者 7 问通读（含全景图与底层冲突/交织专图分层清晰度、总体测试维度先行）、测试/PPA 对账与盲读包零源码隔离；不达标即退回原主笔席位返工。
4. **第三道防线 · `5.1` 独立红队关键闸门对抗审计（只读）**：唤醒全新干净上下文的 `5.1` 先执行 Step 0 零源码盲读与硬件地址因果链审计；Wave 1–3 设计重构期禁拿未重构旧代码否决更优新设计；Wave 4 代码签核期以冻结设计文档为唯一“因”单向核查 `Code == Frozen Doc` 与跨栈死锁反例。
5. **人工阶段签核**：`WAVE-2A-SW-PILOT` 全部 4 篇文档走完三道防线获 `PASS` 且全套门禁 `rc=0` 后呈交人类审阅确认体感，通过后再启动 `WAVE-2B-HW-VERIF`。

---

### 5.2 Wave 4 主线开发执行计划（`SW-ECO-01..03` + `Phase 2A-1` 硬件全流水化 `OPT-I2-01..05`）

本节将 `WAVE-4-CODE-SYNC` 与 `Phase 2A-1` 拆解为按依赖顺序推进的 **4 个并行子波次（W4-1 → W4-4）**。硬纪律：**以已冻结设计文档为唯一依据单向改码**；若综合、时序或物理实现证明已冻结设计存在阻塞，严禁私下偏离文档，必须先发起 `[DESIGN-ECO]` 更新设计文档重冻后再改码；所有源码文件头 `# Sections:` 同步按各详设附录 C 新旧节号映射表刷新。

**表 5-4：Wave 4 主线开发逐席位执行顺序、代码审查与验收分解表**

| 执行子波次 | 归属席位 | 核心编码与改造任务（严格对齐冻结详设） | 前置依赖 | 第一道代码审查（只读） | 量化验收判据 |
| :---: | :---: | :--- | :---: | :---: | :--- |
| **W4-1 · 契约与共享原语先行** | **`1.3` ‖ `1.4`** | **`1.3`** 更新冻结软件契约：`sw/compiler/ir/{op_contract,schedule_ir,npub_format}.py`（落地 `BufferDemand/L1Slice.pong_bank_group`、充要乒乓校验 `(a ^ b) < (pp_xor & -pp_xor)`、`intra_event_count <= 16`、`TacticEnv/TileSpec.act_zp`、`128 B NpubHeader` `3Q16s` `ext_io_min_bytes[3]`）与 `sw/runtime/include/npu_hal.h` 同步，刷新 `test_ir_contracts.py`；**`1.4`** 同步更新 `sw/common/hw_cost_primitives.py`（补齐 `T_PPU,tgt` `+2 n_t` 与 `II_aux` 闭式），避免 `W4-2B` 二次返工 | 批次 3 收口与人类签核 | `1.3` 归 `1.2 + 3.2b/3.3`；`1.4` 原语归 `1.2 + 4.1 (+1.3 API 会签)` | `TC-IR-01..10` 全绿，旧包兼容与新围栏校验 100% 通过，原语单测全绿 |
| **W4-2A · 硬件全流水化（与 W4-2B 并行）** | **`2.1b`** | 落地 **`OPT-I2-01` & `OPT-I2-03`**：`TMA_LD` 升级 16-Outstanding 深流水与关键路径三级拆拍（`ltp 248 → ≤ 120`，逼近 `1.05 cyc/beat`）；`TMA_ST` 升级 16-beat 长突发流式写回与多在途 `BRESP` 屏障；刷新 `rtl/{tma,l1_xbar}/*.sv` 头注释（同期 `2.1a / 2.3` 顺带刷新头注释，`2.2+1.2` 审） | 无（详设已冻结） | `2.2` + `1.2` | Verilator Lint 0 警告、`audit_rtl_depth.py` 0 Latch、`tma_top ltp ≤ 120` |
| **W4-2A · 硬件全流水化（并行）** | **`2.1c`** | 落地 **`OPT-I2-02 / 04 (+ECO-21C-04) / 05`**：`IBUF_A` 升级为 8 块 `32×128b (512 B) = 4 KB` `1R1W` 斜向交错同步宏 + `64 B` 配对缓冲（4 切片覆盖 `K_t ≤ 256` 零驱逐，净省 `~95–105 kGE`）；`PPU_STORE` 改 3 级真流水 `1 cyc/半行`；`Vector ALU` 改 2 级流水 `16 elems/cyc`；清理 `mxu_top` 2 处 `UNUSEDSIGNAL` 并刷新头注释 | 无（详设已冻结） | `2.2` + `1.2` | Yosys 0 Latch / `$mem_v2` 零退化、`64×256×64` 4T 收敛至 `~580–620 cyc`、L1 UT 三档 `PHYS_K0` 0-ULP |
| **W4-2A · 综合与 SoC 核销** | **`2.2`** | 在 `2.1b/2.1c` 合入后重跑完整 4T Yosys 综合与逻辑深度核销，同步 `soc_top` 头注释与 `ppa/` 报告 | `2.1b` + `2.1c` | `1.2`（独立审 `2.2`） | 全片 `ltp ≤ 120`（算术内控 `≤ 90`）、逻辑面积净降 `~55–65 kGE`、0 Latch |
| **W4-2B · 软件栈单向同步（与 W4-2A 并行）** | **`3.1`** | 对齐 `SW-ECO-01..03`：发射虚拟局部事件 `local_evt(0..k-1)`、`TMA_LOAD_2D` 尾块装入 `act_zp`、输出 `pong_bank_group` 供跨 BG 分配；同步 `k_chunks == 2` 静态展开与 `LOOP_BEGIN` 互斥 | `W4-1 (1.3/1.4)` | `1.3` | `test_p1_kernels.py` 全绿、虚拟事件与 `act_zp` 尾块 0-ULP |
| **W4-2B · 软件栈单向同步（并行）** | **`3.2a` / `3.2b` / `3.2c`** | `3.2a` 显式写入 `OpNode.attrs["act_zp"]` 与 `relu_zp` 分离；`3.2b` 落地跨 BG 乒乓分配（`OPT-I2-06 / L1-XBG` 消 `BG1 8.32%` 争用）、充要校验与 `act_zp` 透传；`3.2c` 独立拆出 `static_gate.py`、落地全 16 槽干涉图着色与 `ext_io_min_bytes[3]` 编码；同步 14 份源码头注释 | `W4-1 (1.3/1.4)` + `3.1` | `1.3`（涉代价原语会同 `1.4`） | 研发白盒 `UT-32A` / `TC-32B` / `TC-32C` / `test_p1_compiler.py` 全绿、`BG1` 争用归 `0%`、`.npub` SHA-256 100% 确定 |
| **W4-2B · 板端 Runtime 同步（并行）** | **`3.3`** | 升级 `.npub` C 加载器支持 `0x58–0x6F` 全 8 槽 `O(1)` 物理围栏与旧包兼容回退、统一 `Makefile BUILD_DIR` 路径并刷新头注释 | `W4-1 (1.3)` | `1.3` | `sw/runtime/tests/` 全绿、越界/回绕围栏 100% 拦截 |
| **W4-3 · 性能模型重校准** | **`1.4`** | 同步 `l1_model.py` 通用自碰撞方程 `ρ_self` 及 `verif/ca_model/*.py` 头注释；在 `2.1b/2.1c` 全流水新 RTL 上重跑 24 点周期校准与 `mlp_64x192x192` 实测验收 | `W4-2A` + `W4-2B` | `1.2` + `4.1` | **`mlp_64x192x192 < 6,500` 拍**、`CA vs RTL` 均值 `≤ 5%` / 单点 `≤ 10%`（红线 `< 15%`） |
| **W4-4 · 独立盲测与红队终验** | **`4.1` / `4.2` / `4.3` / `4.4` → `5.1`** | `4.1` 补 `0xFFFF` 17-bit 回绕向量、`pv_model` 与 `npu_sim_bridge.h` 注释同步及全流水 RTL DV 回归；`4.2` 升级 `TC-KRN-12` 充要 `pp_xor`、补 `PLAN-W4-ECO01..03`、统一 `eval_kernel.py` `0xDE` 哨兵并刷新 `verif/kernel_qa/*.py` 头注释；`4.3` 同步新 `header_crc32` 口径与 `TC-CMP-01..46 + TC-CMP-ECO-01..08` 全量回归；`4.4` 补齐 `W4-E2E-*` 全栈磁盘闭环；`5.1` 执行 Wave 4 闸门单向因果终审（`Code == Frozen Doc == Diagram`） | `W4-2A` + `W4-2B` + `W4-3` | `4.1` 审 `4.2–4.4`；`4.1` 分模块交叉审（`pv_model` 归 `1.2+4.2`、`ut/core_isg` 归 `4.2/4.4`、`npu_sim_bridge` 归 `3.3`）；`5.1` 终审 | `run_all_tests.py` 100% PASS（含全量 `TC-KRN / TC-CMP / W4-E2E`）、`Axi4ProtocolChecker` 0 违例、`G2-Sim` 零回归且通过 **`Phase 2A-1` 硬子闸门** |

> **双轨衔接点（Track B 启动闸门 · 人类签核 2026-12-26）**：**Track B（`docs/arch_evolution/` 前沿模型与下一代 PPA 寻优）** 延后至当前主线接近收口时启动——即待 **`Iter-2B` 完成首个基础 Transformer（`Qwen2.5-0.5B`）全栈 RTL + 编译器 + CA 闭环并取得一手实测瓶颈数据**后，再由架构组（`1.1 → 1.4 → 1.2+1.3 → 5.1`）正式拉起，避免地基未经过 Transformer 实战检验前纸上谈兵。
