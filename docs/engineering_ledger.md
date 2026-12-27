# 0.1 工程历史台账：里程碑战报、问题复盘、LOC 与覆盖率实测档案

[TOC]

Status: **Historical Engineering Ledger（静态归档台账 · 承接 `docs/project_plan.md` 动静分离后的历史记录）**
Back to: [0. 项目管理活看板](project_plan.md) · [全仓文档总索引](README.md) · [4. 测试设计总览](test_design_master.md)

---

## 1. 历史迭代完成战报（Iter-0 → Iter-2A 闭环）

本节按时间正序记录自 `G0` 立项以来的各里程碑闭环结论、涉及席位及实测门禁指标，用于向新成员与后续迭代评审提供可追溯的演化基线。例如 `2026-12-26` 的 `Phase 2A-2` 记录同时锚定了 `36×$mem_v2 (301 KB)` 满额闭合、`CA MAE = 0.56%` 与 `337/337 pytest` 实测结果，便于与 `Iter-2B` 演进直接对比。

**表 1-1：历史里程碑完成战报与关键协调记录**

| 节点日期 | 里程碑与涉及团队 | 核心交付成果与质量签核结论 |
| :--- | :--- | :--- |
| **`2026-12` (G0)** | 架构团队 + PM + 红队 | 完成 4T/20T 顶层架构、7 大竞品剖析、Roofline 推导与 39 条 `ISA v1.0` 草案；统一 `M0×K0×N0 = 16×8×16` 与 `PHYS_K0=2/4` 折叠方案；历史 `v0` 原型只读归档至 `archive/v0_legacy/` |
| **`2026-12-17` (G1)** | `1.1–1.4` + PM + 红队 | 冻结 `arch/configs/npu_isa_v1.jsonc`（39 条 ISA）与 `npu_sku_params.jsonc`（301 KB 精确 SRAM / 2,535 kGE 预算）；落地 `scripts/gen_ssot_headers.py` 三语自动派生（`.svh / .h / .py`） |
| **`2026-12-18` (Iter-1 Stage 1–3)** | 全业务独立 Worktree + `5.1` 红队 | • 5 团队并行冻结首版编码级详设，红队前置拦下 6 P0 + 6 P1；<br>• 全栈首次合龙实现 0 跨栈业务 Bug，打通真磁盘 `.onnx → npuc → .npub → libnpu_runtime(C) → PVBackend == SimBackend(K0=8/2)` 0-ULP；<br>• 补测挖出并闭环 7 个隐藏缺陷（含 2 个 P0 RTL AXI 死锁 `BUG-RTL-01/02` 与 `inst_mem` 32K FF 展开 `-73.1%` 瘦身） |
| **`2026-12-19` (v1.4–v1.5)** | `3.1 / 3.2 / 2.1 / 1.4 / 4.3` + `5.1` | 落地 `npuc` 可配置量化 CLI（`--wgt-quant / --act-quant / --calib-method` + QAT QDQ）；`3.2b` 调度放开 `K_t` 上限 + `A/B-Stationary` + 跨块乒乓（`256×512×256` 周期 `-45.5%`、MFU `37.1% → 68.1%`）；补齐硬件白盒 SVG 与 `3.1` 逐算子专章 |
| **`2026-12-21` (v1.6–v2.2)** | 14 独立 Worktree + `5.1` | 抽出 3 级 DSP48E2/ASIC 通用 `mac_pe.sv`（`mxu_top ltp 119 → 57`，零吞吐退化）；补齐 `npu_kv260_top` 顶层壳冒烟与 Verilator `--coverage-branch`（Line `92.87%` / Branch `91.19%`）；全仓 124 受管源码/测试文件补齐头部 `Design-Doc / Sections` 溯源；固化唯一一键回归 `scripts/run_all_tests.py` |
| **`2026-12-22` (v2.3–v2.4 · Iter-1 终局收口)** | `1.3 / 3.1 / 3.2b / 3.2c / 4.1–4.3` + `5.1` | 落地 Contract v2（`sw/compiler/ir/op_contract.py`）、图级联合 DP、Multi-Tile 条带级联、`X→{Q,K,V}` 多消费者共享 L1 与显式 `SyncAnchor`；`4.3` 完成 3 类复杂切片（含切片 A/B 真 RTL 0-ULP 与 0 改调度底座原型）；全仓 **`232/232 PASS`（0 FAIL / 0 SKIP）**，11/11 详设 `TC-ID` 双向校验全绿，`5.1` 终审 **`PASS`** |
| **`2026-12-22` (v2.5 · 文档治理底座 `v3.1` 升级)** | `0.1 PM` | 完成全仓 33 篇设计文档人类开发者第一性原理盲读体检，识别 Wave 1 `v3.0` 钟摆矫枉过正与 6 类认知/编码断层（`MGT-10`）；升级 `npu-design-doc v3.1`（人机双优双侧护栏 + 4 项 AI 编码防呆）、`npu-verif-redteam-qa v3.5`（Step 0 零代码盲读 + 审计标尺）、`npu-pm-governance v1.3`（金丝雀试点门禁 + `[RULE-FRICTION]` 规则反哺），并在 `check_workflow.py` 落地全仓 `#anchor` 片段与全角色手册 Skill 版本自动化门禁 |
| **`2026-12-25` (v3.8–v3.9 · `WAVE-3R` 可读性重构 & `Wave 4 / Phase 2A-1` 全流水闭环)** | 全席位（`1.2–1.4 / 2.1b–2.3 / 3.1–3.3 / 4.1–4.4`）+ `5.1` | • 升级 `npu-design-doc v3.8`（递归“目标→分析→结论”、一页摘要、附录分层、零裸下划线、禁用内部黑话）与 `npu-pm-governance v2.4`（三档模型路由 + Track A/B 双轨制度），完成全仓 10 篇高/中密核心详设可读性升级；<br>• 完成 Wave 4 `W4-1..W4-4`：`OPT-I2-01..05` 全引擎流水化 + 人类签核 `[CONTRACT-ECO-21C-04]`（`IBUF_A` 扩至 `4 KB = 8×32×128b` 并在 `microarchitecture_core_detail.md` 新增第 5 章跨迭代演进轨迹）+ `SW-ECO-01..03` & `OPT-I2-06` 全软件栈落地；<br>• 实测闭环：**`mlp_64x192x192` 4T `21,056 → 6,346` 拍**（`3.32×`，击穿 `< 6,500` 门禁）、`64×256×64 = 626` 拍（`4.71×`）、24 点 `CA vs RTL MAE = 0.60% / Max = 3.73%`、4T Yosys **`~1,618.9 kGE`（`-202 kGE / -11.1%`）、`npu_top ltp = 120`、`28×$mem_v2 (297 KB)` 0 退化、0 Latch**、全仓 `run_all_tests.py` **`243/243 PASS`（0 FAIL / 0 SKIP / 0 AXI 违例）** |
| **`2026-12-26` (Phase 2A-2 Wave 1–4 闭环 · Vision CNN + `OPT-EVAL-AI-LOOP`)** | 全仓 15 席（`1.2–1.4 / 2.1a–2.2 / 3.1–3.3 / 4.1–4.4`）+ `5.1` 红队 | • **Wave 1–3 设计先行与零语境第一性原理冷读（`4d0f9eb`）**：升级 `npu-design-doc v3.9`（增量新增章节自包含递归铁律）与 `npu-pm-governance v2.5`（Gate-2 必选冷读），全仓 23 份 L1/L2/L3 详设冷读 **`23/23 GOOD`（0 F1–F4）** 且 `5.1` 红队 Step 0 零源码盲读获 **`PASS`**；<br>• **硬件 RTL & 4T Yosys PPA（`2.1a-c / 2.2`）**：激活 24 条 `ISA v1.0`（+`TMA_LOAD_IM2COL / TMA_RESIZE / VEC_FMA / VEC_CAST / VEC_SFU(LUT)`、`UINT8 (0x1)` 与 `PPU_STORE FP16 (0x8)`）、新增 **`4 KB $mem_v2 LUT_SRAM`（`8×16×256b`，KV260 `distributed ~600 LUTM / 0 BRAM36`）** + `8-Lane 256 B` 写监听缓存、`Port M1` 2:1 `RR` 共享（`l1_xbar ltp = 79` 零改动）、`CSU_CAP_MASK_LO = 32'h0000_0021` 与 `MOVI → VEC` 标量 WAR 互锁；4T Yosys 实测 **`2,392,115` cells ≈ `~1,760.50 kGE`（69.4% of `2,535 kGE` 预算，余量 `~774.5 kGE`）**、**`36×$mem_v2 (301 KB)` 满额闭合**、**`9/9` 模块 `ltp ≤ 120`**（`npu_top=120 / core_frontend=120 / vector_top=117 / tma_top=101 / ppu_top=100 / l1_xbar=79 / mxu_top=59/62`）、**`0 $_DLATCH` / `0 Replacing memory` / `0 Warning`**；<br>• **软件栈、CA 校准与独立盲测（`1.3–1.4 / 3.1–3.3 / 4.1–4.4`）**：落地 6 大 Vision `OpFamily`、`TacticCostCache v1.0`（`sw/common/shape_key.py` 7 元键 + 原子落盘/防投毒）、`scripts/eval_kernel.py` 3 模式自动寻优评测 CLI、`npuc compile --cost-cache / --fp16-output-nodes` 与 Runtime `CAP_IM2COL` 零脏写拦截（`NPU_ERR_CAP_MISMATCH = -3`）；22 点真 RTL CA 校准 **`MAE = 0.56% / Max = 4.08%`**（15/22 点 `+0.00%`）；`ResNet-18` Option A 与 `YOLOv8s 640×640` 单子图零中途 CPU 回退（Host DFL/NMS `IoU ≥ 0.95`、`MFU 58.1%–68.1%`）；`OPT-EVAL-AI-LOOP` 闭环真 RTL 实测提速 **`~16%`**（`maxpool2d_sppf` 提速 `3.87×`）；<br>• **三道防线签核**：四席只读 Code Review（`1.2 / 1.3 / 4.1 / 4.2`）全 `APPROVE` + `5.1` 独立红队 Gate-3 终审捕获并清零 `1 P0 + 2 P1` 后获 **`PASS`（0 P0 / 0 P1）**，全仓实跑 **`337/337 pytest + 12/12 C++ Runtime (ASan/UBSan) + 8/8 L1 UT` 全绿（0 FAIL / 0 SKIP / 0 AXI 违例）** |

---

## 2. Iter-1 实测 PPA、覆盖率与测试四列对账快照

### 2.1 Iter-1 实测 PPA 健康度快照

下表冻结了 `Iter-1` 阶段在引入 3 级 `mac_pe` 后的实测逻辑面积、片上存储宏数量、组合逻辑深度与周期模型校准精度基线，作为后续 `Iter-2A` 优化的参照锚点。其中 `Iter-1` 阶段预留的 `8 KB` SRAM 余量已在 `Phase 2A-1`（`4 KB IBUF_A`）与 `Phase 2A-2`（`4 KB LUT_SRAM`）中按预算精确填满。

**表 2-1：`Iter-1`（v1.6–v2.4）实测 PPA 与质量总览快照**

| 评估维度 | 目标预算 / 红线 | Iter-1 实测结果（3 级 `mac_pe` 后） | 达成度与收敛排期 |
| :--- | :--- | :--- | :--- |
| **逻辑面积（Yosys 4T `K0=8`）** | `2,535 kGE`（`2.22–2.85 MGE`） | `2,712,194` 原语 ≈ **`~1,821 kGE`**（71.8%，`CDC=1 ~1,839 kGE`）；`0 $_DLATCH` / `0 Warn` | 健康（余量 `~714 kGE`）；`OPT-I2-04` 将再省 `~90 kGE` |
| **片上存储宏（`$mem_v2`）** | `301 KB` | **`20` 块同步 `$mem_v2` = `293 KB`**（`L1 256 + ACC 32 + InstBuf 4 + RF 1 KB`），`0` 退化 | 闭合（余 `8 KB` 为 Iter-2A/2B `IBUF 4 KB + LUT 4 KB`） |
| **组合逻辑深度（`ltp -noff`）** | `mac_pe ≤ 75` · `mxu_top ≤ 90` | **`mac_pe = 37 (K2) / 62 (K8)`**、**`mxu_top = 57 (K2) / 62 (K8)`**（较旧 119 降 `-52.1%`）；`tma_top = 248` / `l1_xbar = 128` | MXU 已收敛；`tma_top / ppu / vec / xbar` 排入 `Phase 2A-1` |
| **实测性能与 CA 校准** | `CA < 15%`；4T 目标 MFU `≥ 55%` | `CA` 24/24 点均值误差 **`3.08%`**（最大 `9.08%`）；`mlp_64x192x192` 实机 `21,056 / 29,223` 拍 | 3 级流水零吞吐退化；四引擎串行底座排入 `Phase 2A-1` |
| **全仓回归与覆盖率** | `0 FAIL / 0 SKIP` | **`232/232 PASS`**；RTL Line **`92.87%`** / Branch **`91.19%`** / Toggle **`69.31%`**；SW Python **`90.9%–93.7%`** / C++ **`89.01%`** | `G2-Sim` 达标；`G2-Board` 待 KV260 到货核销 |

### 2.2 全栈测试用例四列强对账与分布快照

下表与配图记录 `Iter-1 (v2.4)` 终局收口时各席位文档用例总表与源码实跑结果、实测覆盖率之间的逐项对应关系，并透明标注受限于硬件采购条件的代理测试边界。例如 `3.3` Host Runtime 在 macOS 上经 mock 桥接实现 `89.01%` 覆盖率，真实 Linux `/dev/uio0` 路径留待 `G2-Board` 实板阶段核销。

![图 2-1：Iter-1 全仓 232 项自动化测试用例按模块与验证角色分布统计图](assets/iter1_test_analytics.svg)

**表 2-2：`Iter-1`（v2.4）模块级测试用例四列强对账与覆盖率快照**

| 模块 / 席位 | 文档设计 `TC` 总表 | 源码实跑通过 | 实测覆盖率与受限测试透明标注（`5.1` 复核） |
| :--- | :---: | :---: | :--- |
| **`1.3 / 3.2` 编译器白盒** | `IR(10) + 3.2a(21) + 3.2b(26) + 3.2c(32)` | **89 / 89 PASS** | Line: IR `93.67%` / 3.2a `93.41%` / 3.2b `92.46%` / 3.2c `90.90%`；0 虚假测试 |
| **`3.1` 算子库白盒** | `p1_kernels_lld (24)` | **24 / 24 PASS** | Line `93.04%`；0 虚假测试 |
| **`3.3` Host Runtime 白盒** | `p1_runtime_hal_lld (9)` | **9 / 9 PASS** | C/C++ gcov `89.01%`；Mac 单测使用 mock 桥接，真实 Linux `/dev/uio0` 待 `G2-Board` 核销 |
| **`4.1` PV + L1 + L2 HW DV** | `4.1_hw_dv_lld (19 套件)` | **19 / 19 PASS** *(展开 41 定向×5 网表 + 80 种子 + 7 故障)* | PV `78.70%`（19/19 Iter-1 ISA 100%）；RTL Line **`92.87%`** / Branch **`91.19%`** / Toggle **`69.31%`**（`core_frontend 97.59%`、`tma_top 90.14%`、`mac_pe 100%`） |
| **`1.4` 周期精确 CA Model** | `p1_ca_model_lld (19)` | **19 / 19 PASS** | Line `86.67%`；24/24 点 vs Verilator RTL 误差均值 `3.08%` |
| **`4.2` 独立算子 QA** | `4.2_kernel_qa_lld (14)` | **14 / 14 PASS** *(含 56 次 RTL 0-ULP)* | 独立 FP64/`Fraction` 三方对拍 + `K0=8/2` 56 次实测 + 64B `0xDE` 哨兵 |
| **`4.3` 独立编译器 QA** | `4.3_compiler_qa_lld (46)` | **46 / 46 PASS** | `23/23` 负例 + 6 类最优性 + 切片 A/B 真 RTL 0-ULP；切片 C 原型以 P1 指令验零侵入协议 |
| **`4.4` 驱动与系统 E2E QA** | `4.4_sys_e2e_qa_lld (12)` | **12 / 12 PASS** | 真 `.onnx → npuc → C Runtime → PV == RTL(K0=8/2)` 0-ULP；实板待 `G2-Board` |
| **合计（`run_all_tests.py`）** | **11/11 详设 1:1 同步** | **`232 / 232 PASS`** | **0 FAIL / 0 SKIP / 0 未标注虚假测试** |

---

## 3. Iter-1 源码 LOC 盘点快照（v2.3 实测）

本节通过 `scripts/count_loc.py --arch` 统计 `Iter-1 (v2.3)` 四大逻辑架构域的文件数与有效代码行占比，用于客观衡量硬件 RTL、软件栈与独立验证之间的工程投入配比。可见独立验证与周期建模占比达 `38.2%`（19,211 LOC），与软件栈 `40.1%` 相当，体现了独立盲测隔离的投入深度。

![图 3-1：Edge-AI NPU Iter-1（v2.3）软硬件逻辑模块有效代码量架构分布总览](assets/iter1_loc_architecture_breakdown.svg)

**表 3-1：`Iter-1`（v2.3 · `scripts/count_loc.py --arch`）软硬件四大逻辑架构域代码量快照**

| 逻辑架构域 | 主要编程语言 | 代码文件数 | 有效代码行 (LOC) | 占比 |
| :--- | :--- | :---: | :---: | :---: |
| **硬件芯片与 FPGA（RTL + Bring-up）** | `SystemVerilog / Tcl / XDC / DTSI / Shell` | 24 | 5,854 | **11.6%** |
| **软件全栈（算子 + 编译器 + Runtime/HAL）** | `Python 3 / C11 / C++17 / Makefile` | 60 | 20,148 | **40.1%** |
| **独立验证与周期建模（PV + CA + L1/L2/L3 QA）** | `Python 3 / C++17 / SystemVerilog / Shell` | 52 | 19,211 | **38.2%** |
| **架构 SSOT 与工程门禁脚手架（arch + scripts）** | `Python 3 / JSONC / Shell / Makefile` | 17 | 5,065 | **10.1%** |
| **总计** | **多语言全栈（7 类）** | **153** | **50,278** | **100.0%** |

---

## 4. Iter-1 24 项已归档问题与五维根因复盘档案

### 4.1 四大问题域历史归档（`DES / UARCH / BUG / MGT`）

下表将 `Iter-1` 暴露的 24 项典型工程问题按设计（`DES`）、微架构（`UARCH`）、实现缺陷（`BUG`）与项目管理（`MGT`）四大域归档，记录现象根因与永久防复发门禁。例如 `BUG-RTL-01/02` 不仅在 RTL 层补齐了 `drain_req_i` 排空与 `SLVERR` 丢弃态，还通过 `CSU-05 / TMA-04b` 固化进每次回归测试。

**表 4-1：`Iter-1` 已归档 24 项典型问题（设计 4 + 微架构 5 + 重要 Bug 5 + 管理 10）汇总**

| 类别与编号 | 关键问题现象与根因 | 解决措施与防复发门禁 | 状态 |
| :---: | :--- | :--- | :---: |
| **`DES-01..04`** | 量化算法未开放开关、将 Iter-1 子集写成永久定义、详设深度不足、3.1↔3.2 `TileSpec` 耦合张力 | 开放 `npuc` 量化 CLI、沉淀 `npu-design-doc` 规范、冻结 `op_contract.py`（`DEC-I2-KRN-SCHED-BOUNDARY`） | **已闭环** |
| **`UARCH-01 / 05`** | `inst_mem` 异步读展成 32K FF；旧 `mxu_top` 单拍组合乘法树（`ltp=119`）+ 异步复位阻断 DSP `PREG` 吸收 | `inst_mem` 改同步 BRAM（`-73.1%`）；抽出 3 级 `mac_pe.sv`（`ltp 119→57`）+ `audit_rtl_depth.py` | **已闭环** |
| **`UARCH-02 / 03 / 04`** | 四引擎串行 FSM（慢 3.84×）、`IBUF_A` FF 阵列（`K_t>128` 悬崖 5.5×）、全流水态 BG1 同组争用 `8.32%` | 建档为 `OPT-I2-01..05`（`Phase 2A-1` 最高优）与 `OPT-I2-L1-XBG`（`Phase 2A-2`） | **已排入 Iter-2A** |
| **`BUG-RTL-01 / 02`** *(P0)* | `CSU_SOFT_RESET` 漏封 `tma_top` 新 `AR/AW` 致孤儿事务死锁；多拍 `SLVERR` 未进丢弃态永久拉低 `rready` | 新增 `drain_req_i` 排空与 `ld_discard_mode` 至 `RLAST`（`a26e002` + `CSU-05 / TMA-04b` 永久防回归） | **已闭环** |
| **`BUG-COMP-01..04`** *(P1/P2)* | `onnx_importer` CPU 回退漏注册张量；非对称量化纯正区间漏包 `0.0`；`csr_optimizer` LICM/出口失效；`isa_spec` 缺 20 条 P2/P3 位域 | 全量修复（`5f520b3`）并纳入 `3.2a / 3.2c` 白盒回归 | **已闭环** |
| **`BUG-COMP-05`** *(P0)* | `pipe_scheduler.py` 跨层事件落入 `BiasAdd(M>1)` 硬件循环体内破坏 `end_pc_off`（`5.1` 红队反例 1 捕获） | 新增 `_compute_outermost_loops()` 与显式 `SyncAnchor`（`3891b5b / d5fedeb`） | **已闭环** |
| **`MGT-01..09`** | `2.1` 合班瓶颈、假绿幻觉、实板与仿真耦合、局部单测替全仓回归致口径漂移、跨模块契约缺精确原型与“合法化已知局限” | 物理拆分 `2.1a/b/c`、双门禁 `G2-Sim/G2-Board`、唯一回归 `run_all_tests.py`、阶段 0 契约前置 + 6 大领域 Skill | **已闭环** |
| **`MGT-10`** | AI 规则单侧指标异化（Goodhart's Law）与钟摆矫枉过正：早期规则强制生活类比与 3 竞品表致稻草人凑数，Wave 1 `v3.0` 反弹只压下限致 L1 空心化（`66L`）与 L3 缺问题推导/冻结签名，叠加增量补丁留存新旧两代接口（`3.1` v1/v2 同篇并存）且红队先看源码产生“后见之明盲区” | 升级 `npu-design-doc v3.1`（双侧篇幅与第一性原理链条 + 4 项 AI 编码护栏 + 原地替换禁叠层）、`npu-verif-redteam-qa v3.5`（Step 0 零代码盲读门禁 + 审计标尺）、`npu-pm-governance v1.3`（1–4 篇金丝雀试点门禁 + `[RULE-FRICTION]` 规则反哺）与 `check_workflow.py` `#anchor` 自动化门禁 | **治理底座已闭环 · `WAVE-2A/2B` 落地** |

### 4.2 五维根因归因统计（遵循 `npu-pm-governance`）

为避免问题修复停留在个案打补丁，下表将上述 24 项问题按规则缺口、门禁缺失、团队分工、派单粒度与模型推理上限五个维度做归因统计。统计显示前两类占比合计达 `66.7%`，直接驱动了仓库级六大 Skill 体系与确定性门禁脚本的建设。

**表 4-2：Iter-1 全部 24 项问题五维根因归因统计**

| 五维根因分类 | 数量（占比） | 核心诊断结论 | 固化改进措施 |
| :--- | :---: | :--- | :--- |
| **1. Skill / 规则缺口** | **10 项（41.7%）** | 最大根因：早期缺物理可实现性与契约前置，且单向禁令易引发 AI 凑表或空心化钟摆效应 | 建成 **6 大仓库级 Skill** 并迭代至 `npu-design-doc v3.1 / redteam v3.5 / pm v1.3`（人机双优 + 金丝雀试点 + 零代码盲读 + `[RULE-FRICTION]`） |
| **2. 自动化门禁缺失** | **6 项（25.0%）** | 仅靠口头约定防不住口径漂移与跨文档 `#anchor` 断链 | 固化 `run_all_tests.py`、`check_workflow.py`（`--seat/--check-headers/--check-tc-tables`/链接+`#anchor`/全角色 Skill 版本号）、`audit_rtl_depth.py` |
| **3. 团队分工与契约归属** | **4 项（16.7%）** | 早期单席过载、契约误放实现目录、实板卡仿真 | 拆分 `2.1a/b/c`、归口 `op_contract.py`、拆 `G2-Sim/G2-Board` 与低摩擦合署 |
| **4. 派单粒度与上下文过载** | **2 项（8.3%）** | 单轮混杂功能与深优或全仓 14 篇文档大爆炸改写致质量失控 | 功能与深优分期（`Phase 2A-1 → 2A-2`），文档改版强制先过 `WAVE-2A` 4 篇金丝雀试点 |
| **5. 真实模型推理上限** | **2 项（8.3%）** | 多管道并发竞态靠纯脑算难以穷举 | 窄任务 + 强确定性外部校验器（向量时钟门禁 + 60-seed 复位 + `Axi4ProtocolChecker` + `SyncAnchor`） |

---

## 6. Iter-2A 结项全景总结与五维复盘（Phase 2A-1 + Phase 2A-2 + 视觉 Demo App）

遵循 `npu-pm-governance v2.7` 每轮大迭代强制结项复盘与事件驱动即时入账机制，本节完整归档 **`Iter-2A`（`2026-12-25` 至 `2026-12-26`，从 `Phase 2A-1` 四引擎全流水化到 `Phase 2A-2` 视觉全栈与 `apps/vision_demo/` 4 款真模型可玩 App）** 的代码规模演进、全仓测试对账、PPA 变化、做得好的工程亮点、暴露的真实问题三因归类及对应 Skill/规则进化清单。

### 6.1 Iter-1 → Iter-2A 规模、PPA 与测试总量演进对比

下表通过 `scripts/count_loc.py --arch`、Yosys 4T 完整综合及 `scripts/run_all_tests.py` 实测数据，横向对比 `Iter-1` 基线与 `Iter-2A` 结项态的量化跃升。可见全仓有效代码量几乎翻倍（`50,278 → 96,516 LOC`），而通过 `4 KB IBUF_A` SRAM 化替代 FF 阵列，在新增 5 条视觉 ISA 与 `4 KB LUT_SRAM` 的前提下，4T 逻辑面积反而净降 **`-60.5 kGE`**，全仓回归测试反因向量化与算法升级由 `120s` 缩至 **`65.23s`**。

**表 6-1：`Iter-1` 与 `Iter-2A` 核心工程指标全景演进对比表**

| 工程维度 | `Iter-1` 基线（`G2-Sim`） | `Iter-2A` 结项实测（`47a4972`） | 净变化与工程解读 |
| :--- | :--- | :--- | :--- |
| **有效代码规模（`count_loc.py`）** | `153` 文件 · **`50,278 LOC`** | `176` 文件 · **`96,516 LOC`**（另含 `67` 份文档 `15,771` 行） | **`+46,238 LOC (+92.0%)`**：HW `10,434` (`10.8%`) / SW `39,021` (`40.4%`) / Verif+CA `34,489` (`35.7%`) / Arch+Infra `12,572` (`13.0%`) |
| **活性指令集与能力** | `19` 条 P1 ISA（INT8 MLP） | **`24` 条 ISA**（+`IM2COL / RESIZE / VEC_FMA / VEC_CAST / VEC_SFU(LUT)`、`UINT8`、`PPU FP16`） | 达成 `ResNet-18` 与 `YOLOv8` 单 NPU 子图零中途 CPU 回退 + `OPT-EVAL-AI-LOOP` 自动寻优闭环 |
| **4T 完整 Yosys PPA 面积** | `~1,821 kGE` · `20×$mem_v2 (293 KB)` | **`~1,760.5 kGE`**（69.4% of `2,535 kGE`）· **`36×$mem_v2 (301 KB)`** | 加视觉通路后面积反降 **`-60.5 kGE`**，`301 KB` SRAM 精确闭合，`0 $_DLATCH`，留 **`~774.5 kGE`** 给 `Iter-2B` |
| **全片逻辑深度（`ltp`）** | `tma_top=248 / ppu=174 / vec=168` | **9/9 模块全部 `≤ 120`**（`npu_top=120 / vector=117 / tma=101 / ppu=100 / xbar=79 / mxu=59/62`） | 彻底消灭长组合关键路径，支撑 `1.0 GHz` 4T ASIC 与 KV260 FPGA 时序收敛 |
| **端到端性能与 CA 校准** | `mlp_64x192x192 = 21,056` 拍；CA `MAE 3.08%` | `mlp_64x192x192 = 6,346` 拍（**`3.32×`**）；22 点 CA **`MAE 0.56% / Max 4.08%`**；单层 GEMM / `1×1` 热点 `MFU 58.1%–72.9%`；真实 CNN 整网 `MFU 5.2%–9.3%`（已定位 `I2A-14` / `ADR-001`） | 硬件全流水与 CA 高度贴合（15/22 点 `0.00%`）；真实整网 CNN 暴露 `Im2Col` 碎突发延迟墙与跨 BG 权重常驻缺口 |
| **自动化测试总量与通过率** | `232` 项测试全绿 | **`348 pytest + 12 C++ Runtime + 8 Verilator L1 UT = 368`** 项全绿（`0 FAIL / 0 SKIP`） | 测试量 **`+58.6%`**，实跑耗时 `70.01s`（pytest） |
| **真实预训练模型实战闭环** | 仅合成权重小图 | **`apps/vision_demo/` 本地 Web App 4/4 全模型实跑闭合**：`YOLOv8n-320`（`Cos 0.9994–0.9997`）、`ResNet-18-224`（Top-5 `5/5`）、`YOLOv8s-320`（`Cos 0.99943`, `4/4` 框一致）、`YOLOv8n-640`（`Cos 0.99943`, `5/5` 框一致）+ 全部 4 模型真 RTL `K0=8/2` `0-ULP` | 彻底走出“合成测试舒适区”与“只测前两档盲区”，4/4 预编译缓存可用 |

### 6.2 Iter-2A 做得好的地方（工程正向资产）

本轮迭代在人机协同治理与技术落地上沉淀了五项经实战验证的高价值做法，将在 `Iter-2B` 继续坚持与放大：
1. **“设计文档先行 + `npu-design-doc v3.9` 零语境冷读”消除跨栈返工**：在进入 Wave 4 编码前对全仓 23 篇文档完成零语境第一性原理冷读整改（`23/23 GOOD`），使 15 个并行席位写出近 4 万行跨栈代码时几乎零接口误解，硬件与软件一次合龙。
2. **三道质量防线与静态形式化门禁真正发挥拦截作用**：第一道架构师只读 Code Review 拦截了位宽、NaN 与口径偏差；第三道 `5.1` 独立红队在 337 全绿的前提下依然独立捕获 `DWConv C=64`、`1×1 asym` 与 `eval_kernel --npub` 3 项真 P0/P1；`StaticGate` 向量时钟更在真 `YOLOv8n` 编译首秒直接拦住了 `Concat → Conv1×1` RAW 竞态。
3. **三档推理模型路由（T1 / T2 / T3）兼顾深度与成本**：核心架构与红队终审锁定重推理档、PM 与首轮评审用中档、diff 定点复核与机械核查用轻量档，在零降格检视范围的前提下显著提升了迭代续航。
4. **参数化硬件 PPA 与三折叠同源纪律稳固**：同一份 `.npub` 在 `PHYS_K0=8/4/2` 三档硬件折叠上全程逐比特 `0-ULP`，`l1_xbar` 保持 9 端口 `ltp=79` 零改动，严守北极星目标。
5. **以真实预训练模型可交互 App 收口带来双倍回报**：不仅交付了可拖图实测的本地 NPU 视觉工坊，还倒逼编译与仿真链路提速 **`100×–1,415×`**，并在实战中清零了 5 个合成单测未触达的深水区真缺陷。

### 6.3 Iter-2A 暴露的典型问题三因归类与规则/Skill 进化清单

下表将 `Iter-2A`（含真模型实战 App 及交付后人类试玩逃逸问题）中暴露的 14 类典型问题按**“设计文档不足 / 纯编码失误 / 测试与验收不足”**做三因归类，并追踪每一类问题对应的 Skill 规则升级与防复发门禁。例如 `I2A-03`（跨条带级联覆写 Halo 行）、`I2A-04`（`Concat` Mode B 漏加载 DDR）以及交付后人类试玩暴露的 `I2A-11..I2A-14`（仅测前 2 档漏测后 2 档、`CA` 高周期浮点 sub-ULP 死循环、`StaticGate` 200K 硬编码上限、真实整网 `MFU 5.2%–9.3%` vs 纸面理论 `58%–68%` 落差）共同证明：既不能停留在缩尺合成用例舒适区，也不能仅拿单层热点 MFU 代替整网性能物理归因；因此我们同步将“五条正交第一性原理失效轴”与“事件驱动即时入账反哺闭环”固化进四大 Skill（`npu-pm-governance v2.7`、`npu-arch-ppa-model v3.1`、`npu-sw-stack v3.2`、`npu-verif-redteam-qa v4.6`）。

**表 6-2：`Iter-2A` 典型缺陷三因复盘与 Skill/门禁进化对照表**

| 缺陷编号与简述 | 根因归类（设计 / 编码 / 测试） | 暴露环节与教训 | 固化的 Skill 与永久防复发措施 |
| :--- | :---: | :--- | :--- |
| **`I2A-01`** 增量章节缺第一性原理背景与整体思路（如 `3.1` 第 5 章） | **设计文档** | 人类审阅直接指出；机械脚本查不出“缺少动机推导” | 升级 `npu-design-doc v3.9` 增量章节自包含铁律 + `npu-pm-governance v2.5` Gate-2 必选零语境冷读 |
| **`I2A-02`** 甘特图与 `project_plan.md` 正文表状态脱节（2A App 与进度红旗） | **PM 治理文档** | 人类对照甘特图指出；PM 仅更新了正文表未同步 SVG | 升级 `npu-pm-governance v2.6`：阶段收口强制图文同步自检 + 每轮强制五维复盘归档 |
| **`I2A-03`** `3.2b` Strip-Cascade 交错组 DDR Arena 别名覆写 Halo 行 | **设计不变式漏写 + 测试缺多 Strip** | 合成单 Strip 测试全绿，真 `YOLOv8n` 多条带 `C2f` 立即暴露 | 升级 `npu-sw-stack v3.1`（交错级联组原子生命周期 `[g_min, g_max]`）+ `3.2b` 与 `4.3` 永久多 Strip 回归 |
| **`I2A-04`** `3.1` `Concat` Mode B (`l1_copy_2d`) 漏发 DDR `TMA_LOAD_2D` | **纯编码 + 测试缺非对角组合** | 单元测只测 `L1→L1`，烟雾测 `ch=16` 走了 Mode C，漏了 `DDR + ch=32` 组合 | 升级 `npu-verif-redteam-qa v4.4`（非对角存储位置组合矩阵）+ `3.1` 与 `4.3` 4 分支 DDR 回归 |
| **`I2A-05`** `3.2c` `Concat` L1 级联 `TMA_ST → MXU` 漏发 RAW 同步 | **纯编码 + 测试缺写者管道覆盖** | 此前仅测 `PPU/VEC` 写者级联，真 `YOLOv8n` 被 `StaticGate` 现场拦住 | 纳入 `npu-verif-redteam-qa v4.4` 跨管道级联矩阵 + `3.2c` 与 `4.3` `TMA_ST → MXU` 回归 |
| **`I2A-06`** `3.1` `MaxPool2d SPPF / DWConv 7×7` 单 BG 超 `2048` 行 | **纯编码 + 测试缺真实尺度** | 合成缩尺 `4×4×32` 未触及单 BG 上限，真 `10×10×128 / 7×7×512` 触发 | 升级 `npu-verif-redteam-qa v4.4` 真实尺度压测准则 + `3.1` 动态缩块保护 |
| **`I2A-07`** `3.2c` `O(M²)` 着色 & 千 tile `WAR-LUT` 假溢出 + 纯 Python 仿真慢 | **算法复杂度 + 测试缺满载换出** | 单测 `<2K` 指令、`≤8` LUT 永不换出，真模型 `147K` 指令 / 58 LUT 才爆 | 升级 `npu-sw-stack v3.1` 准线性复杂度红线 + `npu-verif-redteam-qa v4.4` `>8` LUT 换出与编译耗时门禁 |
| **`I2A-08`** `3.2a` `Partitioner` 放行 `GAP/Split` 但 `Tiler` 拒收 + 跨解释器 1-ULP | **跨模块契约未自动化校验** | 官方 ONNX 方言与 CLI/API 双解释器比对才暴露 | 升级 `npu-sw-stack v3.1` 与 `npu-verif-redteam-qa v4.4`：`Partitioner ⊆ Tiler` 闭包断言 + 逐位等价除法/分位数 |
| **`I2A-09`** `2.1a` `MOVI→VEC` 标量 WAR & `2.1c` `ppu/vec` 初版 `ltp>120` | **纯编码** | 真 RTL 跑 `DWConv` 与 Yosys 综合门禁第一时间拦截 | 依托 `audit_rtl_depth.py --top all --strict` 与真实 RTL E2E 持续把关 |
| **`I2A-10`** `3.1` `DWConv` stride/scratch & `4.2` `eval_kernel --npub` 假绿 | **纯编码** | `5.1` 独立红队 Gate-3 终审独立捕获并清零 | 证实第三道 `5.1` 独立红队不可省略 |
| **`I2A-11`** Web Demo 暴露 4 模型但仅实测前 2 档，且切模型/切图推理中右侧残存旧结果（`da62c99`） | **PM 交付验收不足 + 前端状态测试缺失** | 人类试玩第一时间发现：PM 之前只跑了 `YOLOv8n-320 / ResNet-18`，未逐项跑完下拉框后 2 档，且初版漏了切换清理；修完后未主动入账复盘 | 升级 `npu-pm-governance v2.7`（暴露面 100% 实跑验收 + 事件驱动即时复盘入账与规则反哺闭环）+ `npu-verif-redteam-qa v4.5`（全暴露档位与 UI 状态清理门禁） |
| **`I2A-12`** `1.4` `CaModel` 固定 `_EPS=1e-9` 在 `YOLOv8s-320` 跨 $2^{24}$ 拍后触发 `float64` sub-ULP `dt=0` Zeno 死循环（`47a4972`） | **数值稳定性不变量缺失 + 缺高周期尺度回归** | 前两档模型 `< 2^{23}` 拍未触及浮点精度界，人类点 `YOLOv8s` 实测 `16.95M` 拍处永久卡死 | 升级 `npu-arch-ppa-model v3.1`（长时域仿真强制缩放容差与直接 `dt` 推进）+ `TC-CA-UT-24` 高拍数永久回归（耗时降为 `5.97s`） |
| **`I2A-13`** `3.2c` `static_gate.py` 硬编码 `max_dyn_steps=200_000` 误杀 `YOLOv8n-640`（`575,607` 条合法指令，`47a4972`） | **编码反模式（固定上限）+ 缺高分辨率尺度回归** | `320×320` 仅 `147K` 指令未触上限，切换 `640×640` 立即暴露误报 `E_CG_LOOP_ERR` | 升级 `npu-sw-stack v3.2`（静态校验看门狗上限必须按 `N_ops` 自适应缩放）+ `TC-32C-GATE-02` `210K` 长合法流与嵌套死循环双回归 |
| **`I2A-14`** 真实整网 CNN `MFU` 仅 `5.2%–9.3%`，远低于 [算法总设 §4.5](algo_to_arch_optimization.md#4-phase-2a-2-视觉-cnn-映射int8-lut-量化与-roofline-冻结规格) 纸面理论 `58%–68%` | **理论 Roofline 漏算 Burst 粒度 + 编译器整网分块未落满策略 4 + 验收仅测单层热点** | 人类对照 Web App CA 对比表追问揭出双重落差：① `1.1` 纸面按 `32 GB/s` 满长突发算 `T_mem`，忽略了 `2.1b` `TMA_LOAD_IM2COL` 发出 `109–194 万次` 仅 `1.6–2.7 beat` 碎读致实测带宽跌至 `5.7–8.9 GB/s`；② `3.1/3.2b` 整网 `Conv2D` 尚未落满跨 BG 权重常驻（`YOLOv8s-320` 读 DDR `165.4 MB`）；③ 此前 `58%–68%` 仅测了单层 GEMM/`1×1` 热点 | 升级 `npu-verif-redteam-qa v4.6`（轴 5 整网实测 MFU 与物理瓶颈归因反查）+ 登记 Track B 首要候选 [ADR-001](arch_evolution/README.md)（人类拍板路线 A：先诚实入账与公开披露，后续专项软硬协同攻关） |

---

## 7. 跨团队 SSOT 唯一真源 Owner 清单（10 项基线）

下表定义全仓 10 类跨团队共享协议与机器参数的唯一真源路径、唯一主责 Owner 及下游消费席位，用于防止跨模块规格漂移与多头维护。凡涉及表中任一真源的修改均须先经对应 Owner 与架构联席审定，例如 `ISA v1.0` 39 条编码变更统一由 `1.2` 更新 `arch/configs/npu_isa_v1.jsonc` 并通过生成器自动派生至硬件与软件头文件。

**表 5-1：全仓 10 类跨团队共享协议与 SSOT Owner 归档表**

| 编号 | 共享协议 / 接口 / 参数 | 唯一真源（SSOT） | Owner | 联动下游 |
| :---: | :--- | :--- | :---: | :--- |
| **1** | `ISA v1.0` 39 条编码与位域 | `arch/configs/npu_isa_v1.jsonc` | `1.2` | `2.1a-c / 2.2 / 3.1 / 3.2 / 4.1 / 4.3 / 1.4` |
| **2** | MMIO / IRQ / 48-bit DDR Map | `arch/configs/npu_isa_v1.jsonc` & `npu_isa_v1.md` | `1.2` | `2.1a / 2.2 / 2.3 / 3.3 / 4.1 / 4.4` |
| **3** | L1 4-BG 与 `pp_xor` 规则 | `arch/configs/npu_sku_params.jsonc` & `p1_mas_pinlist.md` | `1.2` | `2.1a-b / 3.2b / 1.4 / 4.3` |
| **4** | 定点/W4A8/SFU 数值契约 | `arch/specs/npu_isa_v1.md` & `npu_isa_v1.jsonc` | `1.1+1.2` | `2.1c / 3.1 / 3.2a / 4.1 / 4.2` |
| **5** | Contract v2 5 项白盒契约 | `sw/compiler/ir/op_contract.py` & `schedule_ir.py` | `1.3` | `3.1 / 3.2b / 3.2c / 4.2 / 4.3` |
| **6** | `.npub` 128B 双 CRC32 容器 | `sw/compiler/ir/npub_format.py` & `sw/runtime/core/npub_loader.h` | `1.3+3.3` | `3.2c / 3.3 / 4.4` |
| **7** | 8 原语 `NpuHal` & `npu_sim_bridge` ABI | `sw/runtime/include/npu_hal.h` & `npu_sim_bridge.h` | `1.3+4.1` | `3.3 / 4.1 / 4.4` |
| **8** | FPGA 折叠参数 `PHYS_K0 (2/4/8)` | `rtl/include/npu_sku_params.svh` | `2.3+1.2` | `2.1c / 2.2 / 1.4` |
| **9** | Gen-2 Shared L2 & `BARRIER` | `arch/specs/npu_isa_v1.md` & `npu_sku_params.jsonc` | `1.2` | `2.1a / 2.2 / 3.2 / 3.3 / 4.1` |
| **10** | 引擎流水深度与原语耗时公式 | `sw/common/hw_cost_primitives.py` & `p1_mas_pinlist.md` | `2.1+1.4` | `2.1 / 1.4 / 3.1 / 3.2b / 4.1 / 4.3` |
