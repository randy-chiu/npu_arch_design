# 项目管理活看板：团队权责、三道防线、动态协调、路线图与任务分解

[TOC]

Status: **Active Living Dashboard（`Iter-1 G2-Sim PASS` · 232/232 全绿 · 下一活跃阶段：`WAVE-2A` 文档试点与 `Iter-2A Phase 2A-1` 硬件底座全流水化）**
Master Navigation: **0. 项目管理（本页）** · [0.1 工程历史台账](engineering_ledger.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [2. 芯片设计](chip_design_master.md) · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **文档受众与动静分离说明**：本页是 **`0.1 PM`（与人类决策者、`5.1` 里程碑审计）专属的项目调度指挥台账**——一线业务席位开工无需通读本页（其工作规则与双模式纪律已完整落位在各自领域 `SKILL.md` 与岗位手册中，当期任务由 PM 提取自包含派工单下发）。历次迭代完成战报、24 项五维根因复盘、分模块 LOC 与覆盖率实测快照全部归档于 **[工程历史台账（docs/engineering_ledger.md）](engineering_ledger.md)**。

---

## 1. 双北极星战略目标

1. **统一硬件架构跨代覆盖**：同一份可综合 SystemVerilog RTL 与软件栈平滑覆盖 **AMD Kria KV260 FPGA（`PHYS_K0=2/4 @ 100–200 MHz`）**、**Gen-1 4T 单核 ASIC（`16×8×16 @ 1.0 GHz`，1–2W，YOLOv8s + ≤3B LLM）** 与 **Gen-2 20T 四核集群 ASIC（`1.25 GHz`，5–8W，多路视觉 + ≤10B LLM）**，`.npub` 对 `PHYS_K0` 零修改通用。
2. **面向自动化算子生成与寻优的解耦底座**：保持编译器（`3.2`）通用稳定，将算子库（`3.1`）Tier-2 策略池（`TacticPool`）建设为未来 AI Agent 自动生成并零侵入注册高性能微核的标准插槽，并在 `PV Model + CA Model + Roofline` 之上贯通单命令评测闭环（`scripts/eval_kernel.py`）。

---

## 2. 20 席团队权责、三道质量检视防线与 PM 动态协调机制

全仓统一编制为 **20 个物理执行席位（Iter-2B 起 `3.1` 拆 `3.1a/3.1b` 扩至 21 席）、18 份角色工作手册（`agents/`）、6 大仓库级 Skill（`.agents/skills/`）**，由 `scripts/check_workflow.py --seat` 强制隔离可写边界。
- **L1 顶层总设“唯一主笔统稿 + 子席会签”制**（彻底消除多子席按章拼盘导致的顶层失焦）：架构总设归 **`1.2`** 主笔、芯片总设归 **`2.2`** 主笔、软件总设归 **`1.3`** 主笔、测试总设归 **`4.1`** 主笔、FPGA 总指南归 **`2.3`** 主笔，同域其余席位提供专项输入并会签。
- **双层验证物理隔离**：各研发席位在所属模块内编写**白盒自测（Dev UT）**；`4.1–4.4` 测试团队绝不共写研发代码，仅凭冻结契约在 `verif/` 下独立构建参考模型与**盲测验收（Independent QA/DV）**。

### 2.1 全栈 20 席“文档编写 × 代码开发 × 验证与内审”权责对照表

**表 2-1a：全栈 20 席文档主笔/会签、源码归属、验证测试与组内评审权责总表**

| 席位 | 角色定位（合署机制） | 负责编写的文档（含 6 大客户指南专章） | 归属源码 / 冻结真源目录 | 验证测试与第一道组内评审职责 |
| :---: | :--- | :--- | :--- | :--- |
| **`0.1`** | 项目经理（PM · 主调度） | `AGENTS.md`、`README.md`、`docs/{project_plan,engineering_ledger,README,glossary}.md`、`agents/`、`.agents/skills/` | `scripts/`（除 `eval_kernel.py`）、`docs/assets/` 公共顶层图表 | 执行第二道 PM 集成门禁审查与 6 类过程动态协调；绝不代写业务文档/代码或兼任红队 |
| **`1.1`** | AI 算法分析师（`1.1–1.3` 联席） | 主笔 `docs/algo_to_arch_optimization.md`；会签 `architecture_rationale_4t_20t.md`（第 1 章输入）与 `microarchitecture_core_detail.md` | 无业务实现代码（维护算法拆解与混合精度微规范提案） | 核算算术强度与整网掉点红线（YOLOv8s mAP `<1%`、Qwen PPL `<0.3`）；架构四方互审量化策略 |
| **`1.2`** | 芯片微架构 & ISA 架构师（`1.1–1.3` 联席） | **唯一主笔统稿** `docs/architecture_rationale_4t_20t.md`、`docs/microarchitecture_core_detail.md`、`docs/chip_parameterized_spec.md`、`arch/specs/npu_isa_v1.md` | `arch/configs/{npu_isa_v1,npu_sku_params}.jsonc` 及派生 `rtl/include/*.svh` | 校验 39 条 ISA 位域正交性与 301 KB SRAM/队列闭合；协同 `2.2` 参加芯片组详设技术内审 |
| **`1.3`** | 软件与编译器架构师（`1.1–1.3` 联席） | **唯一主笔统稿** `docs/software_design_master.md`；会签 `architecture_rationale_4t_20t.md`（第 3 章输入） | **唯一 Schema Owner**：`sw/compiler/ir/{graph_ir,schedule_ir,op_contract,npub_format}.py`、`sw/runtime/include/{npu_hal,npu_npub}.h` | 维护契约白盒单测 `test_ir_contracts.py`；主持软件组详设第一性原理与解耦契约内审 |
| **`1.4`** | PPA 量化守护者 | `verif/ca_model/{p1_ca_model_lld,iter1_ca_calibration_report}.md`（**含客户 `ca_model.cli` 指南**）；会签架构总设第 4 章 | `verif/ca_model/`（含 `roofline.py`）、`sw/common/hw_cost_primitives.py`、`ppa/` | 维护 `test_ca_model.py` 与 `CA vs. RTL` 周期校准回归（单点 `≤10%`/均值 `≤5%`）；执掌 PPA 门禁 |
| **`2.1a`** | 控制与前端 RTL 工程师 | `rtl/docs/2.1a_frontend_csu_lld.md`；协同 `2.1b/c` 维护 `rtl/docs/p1_mas_pinlist.md`；会签 `chip_design_master.md` | `rtl/global_csu/`、`rtl/core_frontend/`、`rtl/common/` | Verilator Lint 零警告 + `audit_rtl_depth.py` 0 Latch/0 FF 退化；交 `2.2+1.2` 组内审后对接 `4.1` 盲测 |
| **`2.1b`** | 访存与片上互联 RTL 工程师 | `rtl/docs/2.1b_tma_l1xbar_lld.md`；协同维护 `rtl/docs/p1_mas_pinlist.md`；会签 `chip_design_master.md` | `rtl/tma/`、`rtl/l1_xbar/`、`rtl/common/` | 同上，自检 AXI4 4KB 拆包、`SLVERR/RESET` 抽干与 4-BG 仲裁逻辑深度 |
| **`2.1c`** | 计算数据通路 RTL 工程师 | `rtl/docs/2.1c_mxu_ppu_vec_lld.md`；协同维护 `rtl/docs/p1_mas_pinlist.md`；会签 `chip_design_master.md` | `rtl/mxu/`（含 3 级 `mac_pe`）、`rtl/ppu/`、`rtl/vector/`、`rtl/common/` | 同上，自检 `PHYS_K0=8/4/2` 静态折叠逐比特一致与无异步复位算术流水吸收 |
| **`2.2`** | SoC 集成 & ASIC PPA 工程师 | **唯一主笔统稿** `docs/chip_design_master.md`；主笔 `rtl/docs/2.2_soc_integration_ppa_lld.md`（**含客户 SoC IP 集成指南**） | `rtl/soc_top/`（双时钟格雷码 CDC 与多核顶层）、`ppa/`（Yosys 4T 完整综合） | 主持芯片组 `2.1a-c / 2.3` 顶层接口与综合深度内审；实跑完整 4T Yosys PPA/LTP 回填 `1.4` |
| **`2.3`** | FPGA 物理实现与上板工程师 | **唯一主笔统稿** `docs/fpga_bringup.md`；主笔 `fpga/kv260/kv260_bringup_lld.md`（**含客户与 FAE 上板手册**）；会签芯片总设 | `fpga/kv260/`（折叠顶层包装、Vivado Tcl/XDC、`.dtsi`、实板脚本） | XDC 零 `-quiet` 漏匹配 + Vivado 4 项物理断言；经 `2.2` 内审后协同 `3.3 / 4.4` 完成实板 0-ULP |
| **`3.1`** | NPU 算子库工程师（2B 拆 `3.1a/b`） | `sw/kernels/docs/p1_kernels_lld.md`（**含高阶客户自定义算子扩展指南**）；会签 `software_design_master.md` | `sw/kernels/`（Contract v2 `OpFamily`、`pack_weights()`、Tier-1/2 `TacticPool`、`tactic_cost_cache.py`） | 维护算子白盒单测 `test_p1_kernels.py` 与 `eval_kernel.py` 自检；经 `1.3` 及下游 `3.2b` 盲读内审后交 `4.2` |
| **`3.2a`** | 编译器前端与量化子席 | `sw/compiler/docs/3.2a_frontend_quant_lld.md`；会签 `3.2_compiler_overview_lld.md` | `sw/compiler/frontend/`、`sw/compiler/midend/` | 维护白盒单测 `test_32a_frontend_quant_whitebox.py`；经 `1.3` 与下游 `3.2b` 盲读内审后交 `4.3` |
| **`3.2b`** | 编译器调度与 L1 规划子席（可与 `3.2c` 合署） | `sw/compiler/docs/3.2b_scheduler_l1_lld.md`；**牵头主笔** `sw/compiler/docs/3.2_compiler_overview_lld.md`（**含客户 `npuc` CLI 指南**） | `sw/compiler/backend/` 前段（`tiler.py`、`l1_allocator.py`、`loop_agu_lower.py`、`weight_packer.py`） | 维护 `test_32b_scheduler_l1_whitebox.py`；担任 `3.1 / 3.2a` 下游盲读内审人，并受 `3.2c` 下游盲读检视 |
| **`3.2c`** | 代码生成与打包子席（可与 `3.2b` 合署） | `sw/compiler/docs/3.2c_codegen_npub_lld.md`（含 `npuc inspect/disasm` 指南）；会签 `3.2_compiler_overview_lld.md` | `sw/compiler/backend/` 后段（`pipe_scheduler.py`、`csr_optimizer.py`、`codegen.py`）、`isa_spec.py`、`cli.py` | 维护 `test_32c_codegen_gates_whitebox.py`、`test_p1_compiler.py`；受直接下游 `3.3` 冷启动盲读检视 |
| **`3.3`** | Host CPU Runtime & HAL 工程师 | `sw/runtime/docs/p1_runtime_hal_lld.md`（**含嵌入式客户 C SDK 与 `npu_mlp_smoke` 手册**）；会签 `software_design_master.md` | `sw/runtime/`（8 原语 `NpuHal` 三后端加载器、`.npub` C 校验器、`npu_mlp_smoke`） | 维护 `sw/runtime/tests/` C/C++ 单测与 KV260 6 项自检；担任 `3.2c` `.npub` 文档下游盲读审阅人，交 `4.4` 盲测 |
| **`4.1`** | 芯片验证工程师（HW DV） | **唯一主笔统稿** `docs/test_design_master.md`；主笔 `verif/pv_model/p1_pv_model_lld.md`（2B 拆册）与 `verif/docs/4.1_hw_dv_lld.md` | `verif/pv_model/`、`verif/ut/`、`verif/core_isg/`、`sw/runtime/hal/npu_sim_bridge*` | 独立盲测 7 模块 + `npu_kv260_top` × 5 网表、X-prop、互质 CDC 与 Verilator 三维覆盖率；主持测试组互审 |
| **`4.2`** | 算子独立测试工程师（Kernel QA） | `verif/docs/4.2_kernel_qa_lld.md`；会签 `test_design_master.md` | `verif/kernel_qa/`、`scripts/eval_kernel.py`（单命令微核自动评测底座） | 独立 `FP64 + Fraction` 真值压测 `3.1` 全部微核尾块/极值/64B 哨兵与 56 组 RTL 0-ULP；参加测试组互审 |
| **`4.3`** | 编译器独立测试工程师（Compiler QA） | `verif/docs/4.3_compiler_qa_lld.md`；会签 `test_design_master.md` | `verif/compiler_qa/` | 独立盲测 `3.2a-c` 图融合等价、量化红线、`23/23` 负面注入、6 类最优性与复杂图切片 RTL 0-ULP |
| **`4.4`** | 驱动与系统测试工程师（Sys/E2E QA） | `verif/docs/4.4_sys_e2e_qa_lld.md`；会签 `test_design_master.md` | `verif/e2e/` | 独立签核 48-bit DMA/脏 Cache/异常软复位与真磁盘 `.onnx → npuc → C Runtime → PV==Sim==KV260` 终验 |
| **`5.1`** | 独立对抗审查 Agent（Red-Team） | 无（仅输出结构化 `PASS / REVISE / BLOCK` 审计报告，全仓严格只读） | 无（只读） | 执行第三道关键闸门对抗审计（契约冻结、新规则试点、大里程碑收口：零源码盲读 + 跨栈死锁反例 + 规则元审计） |

### 2.2 三道质量检视防线（分层把关，杜绝 PM 兼任红队或团队甩锅）

**表 2-1b：全栈交付三道质量检视防线与职责边界表**

| 防线层级 | 检视主体 | 触发时机 | 核心检视职责与打回机制 |
| :--- | :--- | :--- | :--- |
| **第一道：团队内部专业与直接下游盲读互审** | 各组架构师/Tech Lead（`1.2 / 1.3 / 2.2 / 4.1`）+ 直接下游消费席位（**与执笔席位互斥，全新独立只读会话**） | 每次设计文档或代码提交 PM 前必做 | **在组内消化 80% 技术细节与可读性问题**：架构 `1.1~1.4` 四方互审；芯片 `2.2+1.2` 审 Pinlist/反压/排空/`ltp`/SRAM；软件 `1.3` + **直接下游冷启动盲读**（`3.2b` 审 `3.1/3.2a`、`3.2c` 审 `3.2b`、`3.3` 审 `3.2c`）；测试 `4.1~4.4` 互审负例与夹缝。**防自审三隔离**：① 执笔席与同次合署搭档回避，架构师/Lead 自己主笔时由下游反向挑刺；② 全新零执笔上下文会话拉起（严禁同会话换帽子自审）；③ 审核只读出单打回原 Owner 修改 |
| **第二道：`0.1 PM` 项目、范围与跨组集成审查** | `0.1 PM` | 团队内审与 `4.x` 盲测完成后、合入或过闸前 | **不做逐行代码 Debug、不替团队改方案、不冒充红队**，专把 5 项管理关：① 目标范围与客户专章完备且零冻结项蔓延；② 团队内审、`4.x` 盲测与脚本门禁实跑 `rc=0`；③ 表 2-2 跨团队爆炸半径下游闭环；④ 第一性原理脉络与平实文风快检；⑤ 测试四列台账与 5 维 PPA 真实性核对 |
| **第三道：`5.1` 独立红队关键闸门对抗审计** | `5.1 独立红队`（全新零历史只读上下文） | 契约冻结（`G1/ECO`）、规则试点（`WAVE-2A`）、里程碑收口（`G2/G3/G4`） | 切断源码上帝视角先做 Step 0 零源码盲读（先审第一性原理与文风，再审公共边界契约），后做 Step 1 `Doc↔Code`、跨栈四向审计、多管道死锁/协议反例与 `[RULE-FRICTION]` 规则元审计；检出 `P0/P1` 交 PM 打回原席位返工 |

### 2.3 跨团队中间过程对话、双向方案 PK 与三级裁决机制

由于各席位运行在物理隔离的独立会话中，上下游耦合澄清、技术方案分歧（含执笔席位对审核人 `--reviewer` 误判意见的抗辩申诉）统一通过 4 类结构化信标经 `0.1 PM` 路由，严禁私下写脏代码妥协或单方一言堂：
1. **四类对话信标**：`[INTERFACE-QUERY]`（耦合细节确认）、`[CONFLICT-PK]`（跨模块方案分歧或审核抗辩，必附“冲突焦点 + 我方量化收益/代价 + 对方方案风险”）、`[CONTRACT-ECO]`（冻结契约死角变更申请，受阻点挂起防脏写）、`[RULE-FRICTION]`（坏规则减法吹哨）。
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

> **双阶门禁与近期战线收敛**：① 硬件采购与本地仿真解耦为 **`G2-Sim`**（已完成）与 **`G2-Board`**（KV260 到货异步核销）；② 签核门禁实事求是拆分为 **`G3-RTL`**（开源工具链 100% 实测闭环）与 **`G3-Tapeout`**（接入 Foundry PDK 与商业 EDA 后端）；③ **收敛近期战线**：在 `G2-Board` 实板闭环与 `Phase 2A-1` 硬件底座全流水化（`OPT-I2-01..05`）清零前，**冻结外围生态与 Demo 工作包**（YOLOv8s/Qwen Web App、`llama.cpp / ONNX Runtime EP / vLLM`、Linux `drivers/accel/` DRM），统一归入 **`Post-G2-Board / Iter-3+` 生态扩展池**。

**表 4-1：全周期迭代阶段、验证锚点与门禁定义总表（`G0..G4`）**

| 迭代阶段 | 锚定模型 / 目标 | 活性 ISA | 核心交付范围 | 门禁与量化准出标准 | 当前状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`Iter-0`** | 契约与 SSOT 冻结 | 39 条全量编码冻结 | `npu_isa_v1.jsonc` / `npu_sku_params.jsonc`、三语生成器、IR/HAL 契约 | **`G1`**：五方联签 + 5.1 清零 | **已闭环** |
| **`Iter-1`** | 2-Layer INT8 MLP + Res | 19 条活性 P1 | 全栈打通（`.onnx → npuc → C Runtime → PV == RTL(K0=8/2)`）、3 级 `mac_pe`、Contract v2 与 3 类复杂切片 | **`G2-Sim`**：232/232 全绿、Line `92.87%` / Branch `91.19%`、CA `3.08%`；**`G2-Board`**：KV260 `K0=2 @ 100 MHz` 实板 `0-ULP` | **`G2-Sim PASS`** · `G2-Board` 待购板 |
| **`Iter-2A`** | **2A-1**：`mlp_64x192x192` 全流水；**2A-2**：YOLOv8s INT8 | ~22 条（+`IM2COL / RESIZE / COPY_L1 / VEC_FMA / INT32→FP16`） | **先消债再叠功能**：`Phase 2A-1` 落地 `OPT-I2-01..05`（全引擎流水化 + `IBUF_A` SRAM 宏省 `~90 kGE`）；`Phase 2A-2` 补齐视觉算子、Per-Ch 非对称 PTQ/QAT 与 `eval_kernel.py` 自动评测闭环 | **2A-1 硬子闸门**：`mlp_64x192x192 < 6,500` 拍、`tma_top ltp ≤ 120`、`CA < 15%`；**2A-2**：YOLOv8s mAP 掉点 `< 1%`、MFU `≥ 55%` | **下一活跃阶段** |
| **`Iter-2B`** | **2B-1**：`Qwen2.5-0.5B` 同构闭环；**2B-2**：`Qwen2.5-3B` 切片 + 4T PPA | Gen-1 全量 35 条（+W4A8 / FP16 / BF16 / SFU / `KV_APPEND`） | `3.1` 拆 `3.1a/3.1b`；2B-1 先在 `0.5B` 上分钟级跑通 Prefill+Decode RTL 0-ULP；2B-2 补齐 FlashAttention-2、长上下文 KV-Cache 与 4T 全覆盖收敛 | **`G3-RTL`（开源闭环）**：Line `≥ 95%` / Toggle `≥ 90%` / FSM `100%`、多 Seed X-prop + 互质 CDC + `Axi4ProtocolChecker` 0 违例、Yosys 0 Latch、PPL `< 0.3`；**`G3-Tapeout`（流片后端）**：接入 PDK 后过 MMMC STA / UPF / DFT / SDF GLS / 100% LEC | 待启动 |
| **`Iter-3A`** | YOLOv8s + `0.5B` 主力 / `3B` 切片实板 | Gen-1 全量 35 条 | KV260 `PHYS_K0=4 @ 150–200 MHz` 时序收敛（`WNS ≥ 0`）与真实 PS–PL 双模态 0-ULP 验机 | **`G4`**：Vivado 4 项物理断言全绿 + 实板与仿真逐字节一致 | 待启动 |
| **`Iter-3B`** | 10B LLM (TP4) + 4 路视觉 (DP4) | 激活 P3（+4 条 `BARRIER` 等） | 4× 同构 `NPU Core` + Shared L2 (2–4 MB) + 广播 NoC + TP4/DP4 切分 | **Gen-2 签核**：4 核线性扩展与跨核一致性 0 死锁 | 待启动 |
| **`Post-G2-Board / Iter-3+`** | 外围生态扩展池（当前冻结） | — | YOLOv8s / Qwen 本地 Web App Demo、`llama.cpp / ONNX Runtime EP / vLLM` 推理框架适配层、Linux 主线 `drivers/accel/` DRM + IOMMU 内核驱动 | `G2-Board` 与 `Phase 2A-1` 闭环后按需立项解冻 | **冻结（待主线收口）** |

---

## 5. 活跃迭代与 Open Backlog

<a id="54-全栈遗留问题待拍板决策与优化项动态台账open-backlog--optimization-tracker"></a>

**表 5-1：全栈活跃优化单、待核销门禁与生态冻结池（Open Backlog）**

| 编号 | 类别 / 优先级 | 归属席位 | 核心任务与量化验收目标 | 目标阶段 | 状态 |
| :---: | :---: | :---: | :--- | :---: | :---: |
| **`DEC-I2-KRN-SCHED-BOUNDARY`** | 架构决议 · P0 | `1.3 / 3.1 / 3.2b` | 确立类比 `GCC/ld ↔ libc` 的 5 项白盒契约 v2（`op_contract.py`）与两档 `TacticPool` 解耦边界 | Iter-1 v2.3 落地 | **已闭环** |
| **`OPT-I2-01`** | 硬件性能+时序 · **P0** | `2.1b TMA` + `1.4` | `TMA_LD` 升级 16-Outstanding 流水与关键路径拆拍（`2.13 → 1.05 cyc/beat`，`tma_top ltp 248 → ≤120`） | **`Phase 2A-1`** | **待执行（最高优）** |
| **`OPT-I2-02`** | 硬件性能 · **P0** | `2.1c PPU` + `1.4` | `PPU_STORE` 串行 FSM（`4–6 cyc/row`）改造为 3 级真流水 **`1 cyc/row`** | **`Phase 2A-1`** | **待执行（最高优）** |
| **`OPT-I2-04`** | 硬件性能+面积 · **P0** | `2.1c MXU` + `2.2` | `IBUF_A (2 KB)` 由 FF 改造为 `2×1 KB` 乒乓同步 SRAM 宏（消除 `K_t>128` 5.5× 性能悬崖 + 省 **`~90 kGE`**） | **`Phase 2A-1`** | **待执行（最高优）** |
| **`OPT-I2-03`** | 硬件性能 · **P1** | `2.1b TMA` + `1.4` | `TMA_ST` 改造为 16-beat 长突发流式写出 + 多在途 `BRESP`（提速 4×–5×） | **`Phase 2A-1`** | **待执行** |
| **`OPT-I2-05`** | 硬件性能 · **P1** | `2.1c VEC` + `1.4` | `Vector ALU` 改造为 2 级流水 `16 elems/cyc`（为 DWConv / Softmax 铺路） | **`Phase 2A-1`** | **待执行** |
| **`OPT-I2-06 / L1-XBG`** | 编译器调度 · **P1** | `3.2b` + `4.3` | 配合 `OPT-I2-04` 放开大 `K_t` 策略并在 `Aux` 轻量层将 `B_slot1` 映至空闲 `BG3` 消除 `8.32%` 同 BG 争用 | `Phase 2A-2` | 待执行 |
| **`OPT-EVAL-AI-LOOP`** | 自动寻优底座 · **P1** | `4.2` + `1.4` + `3.1` | 升级 `scripts/eval_kernel.py` 支持外部微核/子图切片、`--write-cache` 与瓶颈信号 JSON | `Phase 2A-2` | 已立项 |
| **`GAP-PPA-STA-PWR`** | 后端指标 · **P1** | `2.2` + `2.3` + `1.4` | `G3-RTL` 阶段经 KV260 Vivado + 开源 OpenSTA 补齐主频/功耗；商业 MMMC STA/GLS 归 `G3-Tapeout` | Iter-2A / 2B | 跟踪中 |
| **`G2-Board (WP-17b)`** | 实板门禁 · **异步** | `2.3` + `3.3` + `4.4` | KV260 到货后执行 x86 Vivado 出流（`PHYS_K0=2 @ 100 MHz`）与实板 `/dev/uio0` + CMA + ARM Cache 验机 | 到货后异步核销 | 待硬件采购 |
| **`WAVE-2A-SW-PILOT`** | 文档试点重构 · **P1** | `1.3`、`3.2b`、`3.1`、`3.3` + `5.1` | 由 4 个对应主笔席位按 `npu-design-doc v3.2` 独立完成软件栈 4 篇核心文档（`1.3` 总设 → `3.2` 编译器总览 + `3.1` 算子 + `3.3` Runtime），经软件组内审、PM 检查与 `5.1`（`v3.9`）试点审计 + 人工确认后扩面 | `Iter-2A` 前置/并行 | **待派单（规则已就绪）** |
| **`WAVE-2B-HW-VERIF`** | 文档分批收口 · **P2** | `3.2a/b/c` + `1.1–1.4` + `2.1–2.3` + `4.1–4.4` + `5.1` | 在 `WAVE-2A-SW-PILOT` 验收通过后，分 3 批（编译器子册 → 架构/芯片/FPGA → 验证/CA）按唯一主笔与三道检视防线自主收口，清零跨文档重复与残留口径冲突 | `WAVE-2A` 通过后 | 排期中（受 `WAVE-2A` 门控） |
| **`ECO-POOL-POST-G2B`** | 生态扩展池 · **冻结** | `3.3` + `4.4` | YOLOv8s / Qwen Web App、`llama.cpp / ONNX Runtime EP / vLLM` 适配与 Linux `drivers/accel/` DRM 驱动 | `Post-G2-Board / Iter-3+` | **冻结** |

### 5.1 各团队设计文档目标任务分解与三道防线验收规约（`WAVE-2A-SW-PILOT` → `WAVE-2B-HW-VERIF`）

本节按 [`npu-pm-governance v1.7`](../.agents/skills/npu-pm-governance/SKILL.md) 明确各主笔席位的职责边界、目标任务与三道检视防线闭环。所有执行席位开工前须精读 [`npu-design-doc v3.2`](../.agents/skills/npu-design-doc/SKILL.md) 与本席位领域 Skill；**`0.1 PM` 仅定义目标边界、必读真源与存量冲突清理项，不预设任何具体章节提纲或对比答案，具体论证脉络由各主笔席位从第一性原理自主分析完成**。

#### 一、 第一阶段试点：`WAVE-2A-SW-PILOT`（软件栈 4 篇核心文档 · 4 个主笔席位精准对位）

> **试点依赖顺序说明**：先由 **`1.3`（任务 A1）** 完成 L1 `docs/software_design_master.md` 锁定顶层量化与代价口径锚点，再由 **`3.2b/3.2`（任务 A2）** 完成 L2 `3.2_compiler_overview_lld.md` 锁定跨阶段 IR/契约锚点，随即并行派发 **`3.1`（任务 A3）** 与 **`3.3`（任务 A4）**。

**表 5-2：`WAVE-2A-SW-PILOT` 软件栈试点各席位目标任务与组内互审分解表**

| 任务与主笔席位 | 目标交付文档（`--seat` 边界） | 模块职责与本篇唯一归属定义（Single-Doc Ownership） | 必读真源、存量清理项与第一道组内评审人 |
| :--- | :--- | :--- | :--- |
| **任务 A1**：软件总架构师（`--seat 1.3`） | `docs/software_design_master.md`（若同步调整契约头注释节号可含 `sw/compiler/ir/*.py`、`sw/runtime/include/*.h`） | `software_design_master.md`（L1 软件总设 · `1.3` 唯一主笔统稿）：针对无核内标量微核（No-SU）、5 管道显式异步硬件，建立从 `.onnx` 编译、`.npub` 交付到板端 `NpuHal` 执行的软件栈顶层分工（`3.1 / 3.2a-c / 3.3`），并作为软件域唯一归属点界定全栈量化数值约定及两级代价评估口径（Level-1 共享原语解析估算 vs. Level-2 RTL/CA 实测标定缓存） | 真源：`docs/architecture_rationale_4t_20t.md`、`arch/specs/npu_isa_v1.md`、`sw/compiler/ir/*.py`、`sw/runtime/include/*.h`。清理：解决当前仅 `75` 行缺乏端到端设计推导的问题并清理自创治理词。**第一道内审**：`3.1 / 3.2b / 3.3` 会签 |
| **任务 A2**：编译器总览主笔（`--seat 3.2b` 或 `--seat 3.2`） | `sw/compiler/docs/3.2_compiler_overview_lld.md` | `3.2_compiler_overview_lld.md`（L2 编译器总览 · `3.2` 团队主笔）：阐述三段式编译管线（`3.2a → 3.2b → 3.2c`）职责划分与单向交接关系，单一归属展示跨阶段冻结 IR/契约边界（引用 `1.3` 冻结的 `GraphIR / ScheduleIR / op_contract / hw_cost_primitives`）、基准算例 `mlp2_16x64x64_res` 双量化模式端到端追踪（`per_channel` `66` 条/`528 B` vs. `per_tensor` `56` 条/`448 B`）及客户视角 `npuc` CLI 与量化使用参考 | 真源：`docs/software_design_master.md`、`sw/compiler/ir/*.py`、`sw/compiler/cli.py`。清理：消除与 `3.2a/b/c` 子详设的大段重复抄写。**第一道内审**：`1.3` 架构审查 + `3.2a / 3.2c` 会签 |
| **任务 A3**：NPU 算子微核库（`--seat 3.1`） | `sw/kernels/docs/p1_kernels_lld.md`（及 `sw/kernels/*.py` 前 35 行 `Sections:` 注释同步） | `p1_kernels_lld.md`（L3 算子库详设）：阐述与调度器解耦的算子微核设计、Contract v2 五项白盒契约实现、Tier-1 保底与 Tier-2 `TacticPool` 策略机制、当前已落地核心算子的数据通路与同步设计，以及面向高阶客户的自定义微核扩展与 `scripts/eval_kernel.py` 闭环评测指南 | 真源：`docs/software_design_master.md`、`3.2_compiler_overview_lld.md`、`sw/compiler/ir/op_contract.py`、`sw/kernels/*.py`。清理：**彻底消除第 2 章遗留的废弃 v1 `a_in_l1/out_to_ddr/KERNEL_REGISTRY`，100% 升级为现行 Contract v2**；清除厨房类比与重复公式/全局 Tiling SVG。**第一道内审**：`1.3` + **直接下游 `3.2b` 冷启动盲读** |
| **任务 A4**：板端 Host Runtime 与 HAL（`--seat 3.3`） | `sw/runtime/docs/p1_runtime_hal_lld.md`（及 `sw/runtime/**/*` 前 35 行 `Sections:` 注释同步） | `p1_runtime_hal_lld.md`（L3 板端 Runtime 详设）：阐述 Host CPU 侧最小运行时与 8 原语 `NpuHal` 三后端多态架构（`PVBackend / SimBackend / LinuxUioBackend`），单一归属维护 `npu_hal.h` 对外 C ABI、128B `.npub` 零信任加载校验与三轴版本协商、`pv_backend ↔ pv_worker` IPC / `npu_sim_bridge` / `udmabuf0` 边界协议、KV260 ARM64 真板 6 项同步与恢复机制，以及嵌入式客户 C SDK 与 `npu_mlp_smoke` 集成指南 | 真源：`docs/software_design_master.md`、`docs/fpga_bringup.md`、`sw/runtime/include/{npu_hal,npu_npub}.h`、`sw/runtime/{hal,core}/*`。清理：清除快递柜/会计比喻与重复抄写的 `HW→SW` 影响范围表。**第一道内审**：`1.3` + 下游系统验证 `4.4` 盲读核验 |

#### 二、 第二阶段分批推广：`WAVE-2B-HW-VERIF`（待 `WAVE-2A` 人工确认通过后启动）

**表 5-3：`WAVE-2B-HW-VERIF` 全仓分批收口各主笔席位目标任务与内审分解表**

| 批次与主笔席位 | 目标交付文档（`--seat` 边界） | 模块职责与存量冲突核销目标 | 第一道组内评审线与专项联动要求 |
| :--- | :--- | :--- | :--- |
| **Batch B1 · 编译器三段子详设**：`3.2a`、`3.2b`、`3.2c` | `sw/compiler/docs/{3.2a_frontend_quant_lld,3.2b_scheduler_l1_lld,3.2c_codegen_npub_lld}.md` | `3.2a` 聚焦 ONNX 导入、无环切分、双层融合与 PTQ/QAT；`3.2b` 聚焦图级 L1 驻留 DP、跨层条带级联、L1 `pp_xor` 分配与策略择优（单一维护全局张量切分与级联 SVG）；`3.2c` 聚焦 `SyncAnchor` 事件着色、静态零死锁证明、CSR LICM、SSOT 编码与 `.npub` 容器规格 + `npuc inspect/disasm` 指南 | **第一道内审**：`1.3` 架构审查 + 直接下游盲读（`3.2b` 审 `3.2a`、`3.2c` 审 `3.2b`、**`3.3` 盲读审 `3.2c` `.npub` 规格**）；清理重复量化/CLI/`HW→SW` 表；**核销 `3.2c` 残留 `67` 条旧数与 `test_vector_clock` 非精确缩写 → 对齐 `66` 条（`528 B`）与真实测试名** |
| **Batch B2 · 架构、芯片 RTL 与 FPGA**：`1.2`、`1.1`、`2.2`、`2.1a/b/c`、`2.3` | `1.2` 统稿 `docs/{architecture_rationale_4t_20t,microarchitecture_core_detail,chip_parameterized_spec}.md`；`1.1` 主笔 `algo_to_arch_optimization.md`；`2.2` 统稿 `docs/chip_design_master.md` + `rtl/docs/2.2_*.md`；`2.1a/b/c` 主笔 `rtl/docs/{p1_mas_pinlist,2.1a_*,2.1b_*,2.1c_*}.md`；`2.3` 统稿 `docs/fpga_bringup.md` + `fpga/kv260/kv260_bringup_lld.md` | 补齐 `chip_design_master.md`（当前 `66` 行）顶层 `npu_top` 7 模块拓扑、时钟复位域与物理设计推理；`p1_mas_pinlist.md` 单一归属核内信号契约；各硬件模块与 KV260 详设按第一性原理重构（保留 `2.2` SoC IP 客户集成指南与 `2.3` KV260 客户/FAE 手册） | **第一道内审**：架构组 `1.1–1.4` 四方互审；芯片组由 **`2.2` 顶层集成 + `1.2` 微架构师审 `2.1a-c / 2.3`**，核内子席反向会签 `chip_design_master.md`；清除事后修 Bug 考古流水账与生活比喻，对齐 3 级 `mac_pe` 与完整 4T Yosys 基线 |
| **Batch B3 · 验证体系、PV 拆册与 CA 建模**：`4.1`、`4.2`、`4.3`、`4.4`、`1.4` | `4.1` 统稿 `docs/test_design_master.md` + 拆册 `verif/pv_model/p1_pv_model_lld.md` + `verif/docs/4.1_hw_dv_lld.md`；`4.2/4.3/4.4` 主笔 `verif/docs/4.{2..4}_*_lld.md`；`1.4` 主笔 `verif/ca_model/p1_ca_model_lld.md` | `4.1` 将 `PV Model` 从 `4.1_hw_dv_lld.md` 第 2 章物理拆分为独立 `verif/pv_model/p1_pv_model_lld.md`（`4.0a`），并统稿测试总设；`4.2 / 4.3 / 4.4` 重构算子、编译器与 E2E 盲测详设（保留完整 `TC-ID ↔ test_*` 双向映射表）；`1.4` 重构 `p1_ca_model_lld.md`（保留 `ca_model.cli` 客户指南） | **第一道内审**：`4.1–4.4` 测试组交叉检视边界/负例与夹缝，`1.4` 与 `2.1/4.1` 互核周期口径；`4.1` 拆册联动更新 `verif/pv_model/*.py` 头注释，PM 同步归档 `docs/README.md` 与 `_TC_TABLE_DOCS`；清理 `4.3` 残留 v1 字段名；**核销 `p1_ca_model_lld.md` `67` 条/`11,264 B`/`1,796`/`2,287` 旧数 → 对齐 `66` 条/`9,920 B`/`1,799`/`2,296`** |

#### 三、 标准执行、三道检视与打回返工闭环（Execution & Three-Line Review Loop）

每一批次严格按以下 5 步推进，各司其职、不越位不跳步：
1. **主笔席位干净上下文自主设计实现**：对应主笔席位在 `--seat` 白名单内阅读 `npu-design-doc v3.2`、本领域 Skill、上游真源与源码，自主组织第一性原理推导与后置边界契约（若调整顶层节号同步更新归属源码前 35 行 `Sections:` 注释），自跑通过 `audit_svgs.py`、`render_docs_html.py`、`check_workflow.py --seat <seat>`。
2. **第一道防线 · 团队内部专业评审与直接下游盲读互审（独立只读会话 `--reviewer`）**：PM 拉起全新零执笔上下文会话，由与执笔席互斥的本域架构师/Tech Lead（`1.2 / 1.3 / 2.2 / 4.1`）及直接下游席位执行只读审核，实跑 `check_workflow.py --reviewer --base <pre_review_ref>` 验证 0 文件改动；检出问题打回原 Owner 会话修改闭环后再进第二道防线。
3. **第二道防线 · `0.1 PM` 五项集成完备性审查**：PM 核查范围与客户专章完备性、团队内审闭环、自动化门禁实跑 `rc=0`、跨组契约联动、平实文风快检与测试/PPA 数据真实性；不达标即退回原主笔席位返工。
4. **第三道防线 · `5.1` 独立红队关键闸门对抗审计（只读）**：在 `WAVE-2A` 试点收口及 `WAVE-2B` 波次闸门，唤醒全新干净上下文的 `5.1` 先执行 Step 0 零源码盲读、再执行 Step 1 `Doc ↔ Code` 与跨层四向审计；任何 `P0/P1` 缺陷均由 `0.1 PM` 打包打回原主笔席位返工并复审清零（若暴露坏规则按 `[RULE-FRICTION]` 做规则减法）。
5. **人工阶段签核**：`WAVE-2A-SW-PILOT` 全部 4 篇文档走完三道防线获 `PASS` 且全套门禁 `rc=0` 后呈交人类审阅确认体感，通过后再启动 `WAVE-2B-HW-VERIF`。
