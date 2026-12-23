# 项目管理活看板：团队编制、爆炸半径、路线图与 Open Backlog

[TOC]

Status: **Active Living Dashboard（`Iter-1 G2-Sim PASS` · 232/232 全绿 · 下一活跃阶段：`Iter-2A Phase 2A-1` 硬件底座全流水化）**
Master Navigation: **0. 项目管理（本页）** · [0.1 工程历史台账](engineering_ledger.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [2. 芯片设计](chip_design_master.md) · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **动静分离说明**：本页仅维护活跃战略、20 席编制与合署机制、HW→SW 爆炸半径、分阶段门禁路线图与 Open Backlog。历次迭代完成战报、23 项五维根因复盘、分模块 LOC 与覆盖率实测快照全部归档于 **[工程历史台账（docs/engineering_ledger.md）](engineering_ledger.md)**。

---

## 1. 双北极星战略目标

1. **统一硬件架构跨代覆盖**：同一份可综合 SystemVerilog RTL 与软件栈平滑覆盖 **AMD Kria KV260 FPGA（`PHYS_K0=2/4 @ 100–200 MHz`）**、**Gen-1 4T 单核 ASIC（`16×8×16 @ 1.0 GHz`，1–2W，YOLOv8s + ≤3B LLM）** 与 **Gen-2 20T 四核集群 ASIC（`1.25 GHz`，5–8W，多路视觉 + ≤10B LLM）**，`.npub` 对 `PHYS_K0` 零修改通用。
2. **面向自动化算子生成与寻优的解耦底座**：保持编译器（`3.2`）通用稳定，将算子库（`3.1`）Tier-2 策略池（`TacticPool`）建设为未来 AI Agent 自动生成并零侵入注册高性能微核的标准插槽，并在 `PV Model + CA Model + Roofline` 之上贯通单命令评测闭环（`scripts/eval_kernel.py`）。

---

## 2. 20 席团队编制与低摩擦合署机制

全仓统一编制为 **20 个物理执行席位（Iter-2B 起 `3.1` 拆 `3.1a/3.1b` 扩至 21 席）、18 份角色工作手册（`agents/`）、6 大仓库级 Skill（`.agents/skills/`）**；各席位严守 `scripts/check_workflow.py --seat` 目录白名单与独立 Git Worktree 物理隔离。

**表 2-1：全栈团队编制、合署执行机制与唯一归属路由**

| 团队域 | 席位编号（物理席数） | 日常合署与唤醒机制 | 归属文档与源码目录 |
| :--- | :---: | :--- | :--- |
| **项目管理** | `0.1`（1 席） | 常驻调度与门禁把关（绝不代写业务代码或自扮红队） | `AGENTS.md`、`docs/project_plan.md`、`docs/engineering_ledger.md`、`scripts/` |
| **架构团队** | `1.1 / 1.2 / 1.3 / 1.4`（4 席） | **日常 `1.1+1.2+1.3` 合署为“架构契约联席”**（仅 SSOT/ISA/IR 契约变更或 `Iter Gate` 唤醒）；`1.4` 持续守护 PPA/CA | `arch/`、`docs/architecture_*`、`verif/ca_model/`、`sw/common/` |
| **芯片团队** | `2.1a / 2.1b / 2.1c / 2.2 / 2.3`（5 席） | `2.1a`（CSU/FE）、`2.1b`（TMA/L1）、`2.1c`（MXU/PPU/Vec）三并行 Worktree；`2.2` SoC/PPA；`2.3` KV260 | `rtl/`、`ppa/`、`fpga/kv260/`、`docs/chip_design_master.md`、`docs/fpga_bringup.md` |
| **软件团队** | `3.1 / 3.2a / 3.2b / 3.2c / 3.3`（5 席，Iter-2B 扩 6 席） | **支持 `3.2b + 3.2c` 由同一编译器后端 Agent 低摩擦贯通执行**；Iter-2B 起 `3.1` 拆 `3.1a`（矩阵/W4A8）+ `3.1b`（向量/Attention） | `sw/kernels/`、`sw/compiler/`、`sw/runtime/`、`docs/software_design_master.md` |
| **验证团队** | `4.1 / 4.2 / 4.3 / 4.4`（4 席） | 纯盲测隔离（C++17 Verilator Harness + 内联 `Axi4ProtocolChecker` + Python `unittest`） | `verif/{pv_model,ut,core_isg,kernel_qa,compiler_qa,e2e,docs}/`、`docs/test_design_master.md` |
| **独立红队** | `5.1`（1 席） | 全仓严格只读，执行两层审查（Doc↔Code + 跨层级零重定义/四向审计） | 仅输出 `PASS / REVISE / BLOCK` 报告，不修改文件 |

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
| **`WAVE-2A-SW-PILOT`** | 文档金丝雀试点 · **P1** | `1.3 / 3.1 / 3.2b / 3.3` + `5.1` | 按 `npu-design-doc v3.1` 试点重构软件栈 4 篇核心文档（`software_design_master` + `3.2` + `3.1` + `3.3`），过 `5.1` Step 0 零代码盲读 + 人工签核后方可扩面 | `Iter-2A` 前置/并行 | **待启动（金丝雀试点）** |
| **`WAVE-2B-HW-VERIF`** | 文档全量收口 · **P2** | `3.2a/b/c` + `2.1–2.3` + `4.1–4.4 / 1.4` + `5.1` | 在 `WAVE-2A-SW-PILOT` 签核通过后，按同一标准收口编译器子册、芯片/FPGA 与验证/CA 文档，彻底清零跨文档重复与残留口径漂移 | `WAVE-2A` 通过后 | 排期中（受 `WAVE-2A` 门控） |
| **`ECO-POOL-POST-G2B`** | 生态扩展池 · **冻结** | `3.3` + `4.4` | YOLOv8s / Qwen Web App、`llama.cpp / ONNX Runtime EP / vLLM` 适配与 Linux `drivers/accel/` DRM 驱动 | `Post-G2-Board / Iter-3+` | **冻结** |

### 5.1 设计文档第一性原理重构交接规约（`WAVE-2A-SW-PILOT` → `WAVE-2B-HW-VERIF`）

本节固化跨会话、零聊天历史依赖的文档重构执行清单。任何执行 Agent 启动前必须先精读 `.agents/skills/npu-design-doc/SKILL.md`（`v3.1`）、`.agents/skills/npu-verif-redteam-qa/SKILL.md`（`v3.5`）与 `.agents/skills/npu-pm-governance/SKILL.md`（`v1.3`），严禁跳过金丝雀试点一次性批量改写全仓 14+ 篇文档：

1. **必须根除的 6 类全仓文档病灶（实测基线诊断）**：
   - **病灶 ① 空心 L1 总纲 vs. 超重 L2/L3 高墙**：`docs/software_design_master.md`（仅 `75L`，未给端到端编译→打包→运行心智模型便抛 15 个内部名词）与 `docs/chip_design_master.md`（仅 `66L`，缺 `npu_top` 7 模块顶层拓扑图）须充实至 `120–260L`；`sw/compiler/docs/3.2_compiler_overview_lld.md`（`957L`）须瘦身回 `280–450L` L2 契约总册。
   - **病灶 ② 跨文档 4×–11× 拷贝粘贴**：软件栈 5 篇共 `4,794L`，仿射量化公式+残差 `z_C=0`+三态输入重复 7 次、`DEC-I2-KRN-SCHED-BOUNDARY` 长文+SVG 重复 4 次、`npuc` CLI 手册重复 4 次、`HW→SW Blast Radius` 表重复 11 次；须严格执行 **Single-Doc-Definition**（非权威文档最多 1–2 句物理推论 + 精确 `#anchor` 链接）。
   - **病灶 ③ 生搬生活类比与稻草人 4 列竞品表**：清除 `3.1 / 3.2c / 3.3 / 2.1c / 1.4 / 4.2 / 4.4` 中的厨房/餐厅/会计/快递故事，以及为确定性工程机制（Protobuf 解码、CRC32、4KB 拆包、`.npub` 不分叉）硬凑的伪竞品表；无真实多分支权衡时用 2–4 行直述物理/协议必然性，有真实多分支时必须写明定量 **Flip Conditions**。
   - **病灶 ④ 新旧两代接口同篇精神分裂与双时序口径断层**：
     - **`sw/kernels/docs/p1_kernels_lld.md` 原地替换（Replace, Never Layer）**：第 1 章（`§1.3`）已声明 Contract v2（`OpFamily / role_specs / TensorBinding / emit_segment -> KernelSegment / SyncAnchor`），但第 2 章（`§2.1–2.4` 自定义算子开发指南）仍停留在废弃 v1（`emit(spec) -> List[KernelOp]`、`cfg.a_in_l1 / out_to_ddr`、`KERNEL_REGISTRY`），必须将第 2 章完整升级为真基于 `sw/compiler/ir/op_contract.py` Contract v2 的 step-by-step 实操指南（同步清理 `verif/docs/4.3_compiler_qa_lld.md` §4.3/§5.4 残留 `a_in_l1 / out_to_ddr` 表述）。
     - **双时序口径前置声明**：在 `docs/software_design_master.md` 用 1 个紧凑对照表一次性讲清 **4T 全流水目标代价口径**（`3.1 / 3.2b` 调度寻优靶标，如 `T_ST=48, T_PPU=75`，`mlp_16x64x64_res = 619 cyc`）与 **Iter-1 串行 RTL 实测/校准口径**（`1.4 CA / 2.1 MAS`，`mlp_16x64x64_res = 1,799 cyc`，由 `TacticCostCache` 桥接），消除跨层阅读割裂。
   - **病灶 ⑤ 缺精确冻结接口原型 vs. 事后 Bug 考古膨胀**：每篇 L3 顶部须补齐 `≤ 15L` **`Module Contract Card`**（必读上游 SSOT+`#anchor`、归属源码文件、槽位/`(M,K,N)` 红线、1–2 条验证命令）；`3.3` 须补齐 `sw/runtime/include/npu_hal.h` / `npu_npub.h` 的精确 C `typedef struct / enum / 原型` 与 `pv_backend.c ↔ pv_worker.py` 二进制 IPC 帧表，`3.2` 须收拢 `GraphIR / ScheduleIR / MachineIR` 冻结 `@dataclass` 与 `hw_cost_primitives.py` 签名；同时将 `2.1a / 2.2 / 3.1 / 3.2b` 中 30 行事后修 Bug 历史与源码行号引用压缩为 `≤ 3L` `❌ 禁止反模式（物理后果）→ ✅ 唯一合法写法`。
   - **病灶 ⑥ 残留数值漂移清零（必须在 `WAVE-2B` 一并核销）**：`mlp_16x64x64_res.npub` 默认 `--wgt-quant per_channel` 指令数为 **`66` 条（`528 B`）**，须修正 `sw/compiler/docs/3.2c_codegen_npub_lld.md`（L483 残留 `67` 条 / `9,920 B`）与 `verif/ca_model/p1_ca_model_lld.md`（表 2-2 与 §6.4 残留 `67` 条、`11,264 B` 及旧 `mac_pe` 前周期 `1,796 / 2,287` → 对齐 `iter1_ca_calibration_report.md` 权威值 `1,799 / 2,296`）。
2. **分步实施与强制门禁顺序**：
   - **Step 2（`WAVE-2A-SW-PILOT` 金丝雀试点）**：仅限重构 **4 篇软件核心样本**——① `docs/software_design_master.md`（L1，`120–260L`）、② `sw/compiler/docs/3.2_compiler_overview_lld.md`（L2，`280–450L`）、③ `sw/kernels/docs/p1_kernels_lld.md`（L3，`350–580L` + 100% Contract v2 算子指南）、④ `sw/runtime/docs/p1_runtime_hal_lld.md`（L3，`350–550L` + 精确 C ABI/IPC 帧表）。注意保留各源文件顶部 `Design-Doc / Sections` 头部所引用的顶层节号（`§1..§N`）以及全部 `TC-ID / test_*` 双向映射行！完成后跑通 `check_workflow.py --all-llds --check-headers --check-tc-tables`、`render_docs_html.py`、`run_all_tests.py --fast`，随即唤醒独立只读 **`5.1` 红队执行 Step 0 零代码 Day-1 盲读审查**，出具报告后**暂停等待人类架构师检视签核**。
   - **Step 3（`WAVE-2B-HW-VERIF` 全量推广）**：待人类签核 `WAVE-2A` 样板（并按需微调 `[RULE-FRICTION]` 规则）后，分批推进编译器子册（`3.2a / 3.2b / 3.2c`）、芯片/FPGA（`chip_design_master` + `2.1a/b/c, 2.2, 2.3`）与测试/CA（`test_design_master` + `4.1–4.4, 1.4`；其中 `4.1` 须同步完成 `verif/pv_model/p1_pv_model_lld.md` [`4.0a PV Model`] 从 `4.1_hw_dv_lld.md` 第 2 章的物理拆册，并联动更新 `verif/pv_model/*.py` 头部 `Design-Doc`、`docs/README.md`、`docs/test_design_master.md` 与 `scripts/check_workflow.py` `_TC_TABLE_DOCS`），每批均执行 `5.1` Step 0 盲读 + Step 1 对码双层审计。
