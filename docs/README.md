# Edge-AI NPU 设计文档总索引（全仓唯一总入口 · v3.9）

本目录是人类工程师与全部 AI Agent 浏览项目文档的**唯一总入口**（早期 Phase-0 / v0 原型文档已只读归档至 [`../archive/v0_legacy/docs/`](../archive/v0_legacy/docs/)）。按 `AGENTS.md`（v3.11）与仓库级 Skill [`.agents/skills/npu-design-doc/SKILL.md`](../.agents/skills/npu-design-doc/SKILL.md)（v3.9 · 全仓四波次正向推进 + L1/L2 领域架构师唯一主笔 + L3 零包袱寻优细化与递归第一性原理质量准则），全站 5 大技术域采用 **“L1/L2 总体设计（领域架构师唯一主笔统稿 + 子席反向会签）→ L3 模块详设（研发先读本域及跨栈总设后零包袱细化 + 架构师文档与代码双检视）”** 树形结构，每份文档唯一归属，并与 `scripts/render_docs_html.py` 左侧目录树 100% 一致。

## 一、 顶层主干总览文档（L1 父文档 · 领域架构师唯一主笔统稿）

**表 1-1：全仓顶层主干总览文档（L1 父文档）主笔归属与下属子文档树索引**

| 序号 | 顶层总览（L1 父文档） | 主笔统稿与会签团队 | 核心定位与下属子文档树（左侧目录 1-to-1 对齐） |
| :---: | :--- | :--- | :--- |
| **0** | [项目管理活看板](project_plan.md) · [工程历史台账](engineering_ledger.md) | `0.1 PM` 唯一维护 | 20 席权责矩阵、三道检视防线、PM 动态协调、HW→SW 爆炸半径表、双阶门禁与各团队任务分解；历史战报/复盘/LOC/覆盖率归档于 `engineering_ledger.md` |
| **1** | [架构总览：4T→20T 顶层设计](architecture_rationale_4t_20t.md) | **`1.2` 主笔统稿**（`1.1 / 1.3 / 1.4` 会签） | **维度一（系统与微架构）**：[架构总览](architecture_rationale_4t_20t.md) + [核心微架构详设](microarchitecture_core_detail.md)；**维度二（专项规范与性能建模）**：**`1.1` 算法优化 → `1.2` 参数化规格 → `1.3` ISA v1.0 规范（L2，`1.2` 主笔）→ `1.4` CA Model（└ Iter-1 校准报告）** |
| **2** | [芯片与硬件总设计](chip_design_master.md) | **`2.2` 主笔统稿**（`1.2 / 2.1a~c / 2.3` 会签） | 硬件顶层拓扑边界、SRAM/3 级 `mac_pe`/CDC 物理约束与 4T Yosys PPA 概览；下辖 **`2.1` Pinlist（L2，`2.2` 主笔）→ `2.2` CSU/FE → `2.3` TMA/Xbar → `2.4` MXU/PPU/Vec → `2.5` SoC/PPA** |
| **3** | [软件与编译器总设计](software_design_master.md) | **`1.3` 主笔统稿**（`3.1 / 3.2a-c / 3.3` 会签） | `3.1 OpFamily/TacticPool` ↔ `3.2a/b/c 编译器` ↔ `3.3 8 原语 NpuHal` 顶层设计与跨模块契约总纲；下辖 **`3.1` 算子库 → `3.2` 编译器总览（L2，`1.3` 主笔；└ `3.2a/b/c`）→ `3.3` 板端 Runtime** |
| **4** | [全栈测试与验证总设计](test_design_master.md) | **`4.1` 主笔统稿**（`4.2 / 4.3 / 4.4 / 1.4` 会签） | 四块验证版图与双轨参考模型；下辖 **核心参考模型（`4.0a` PV Model / `4.0b` CA Model ↗）+ 分层盲测（`4.1` HW DV → `4.2` Kernel QA → `4.3` Compiler QA → `4.4` Sys/E2E）** |
| **5** | [FPGA 仿真与上板指南](fpga_bringup.md) | **`2.3` 主笔统稿**（`2.2 / 3.3 / 4.4` 会签） | Kria KV260 选型、PS–PL 互联、4 GB DDR4 CMA 与 `1.6–6.4 GB/s` 物理带宽预算、`PHYS_K0=2/4` 折叠；下辖 **`5.1` KV260 上板详设与客户/FAE 手册** |

---

## 二、 全仓模块级详细设计子文档（L2 / L3 · 按父域树形归档）

> **自动化校验说明**：下表由 `scripts/check_workflow.py` 自动校验 **100% 归档覆盖、图/表编号规范、Mermaid 11 语法、平实工程术语、`(M, K, N)` 维度一致性、相对链接/`#anchor` 有效性及测试用例溯源**。凡直接面向外部客户或集成方交付的 6 大模块均包含独立的使用指南章节。

**表 2-1：全仓模块级详细设计子文档（L2/L3）与归属台账**

| 所属父域 | 左侧目录编号与子文档（点击直达） | 对应席位 | 面向外部客户/用户专章 | 核心定位与唯一权威定义 |
| :--- | :--- | :---: | :---: | :--- |
| **1. 架构设计** | **[微架构详设：控制、存储与计算引擎](microarchitecture_core_detail.md)** | `1.2` | L1 核内微架构白盒总详设 | 控制面（CSU/Frontend）、存储互联（L1/TMA/集群）与计算引擎（MXU/双体 ACC/PPU/Vec）完整拆解 |
| **1. 架构设计** | **[1.1 算法负载与架构优化 (OPT)](algo_to_arch_optimization.md)** | `1.1` | L1 演进活账本 | `OPT-01 ~ OPT-08` 持续评审记录 |
| **1. 架构设计** | **[1.2 芯片参数化规格与队列推导](chip_parameterized_spec.md)** | `1.2` | L1 推导附册 | Little's Law 队列深度与 4 款标准 SKU（含 `KV260_ITER3A_K4`）参数公式 |
| **1. 架构设计** | **[1.3 64-bit ISA v1.0 完整规范](../arch/specs/npu_isa_v1.md)** | `1.2` | L2 软硬唯一 ISA 契约 | 39 条正交指令逐 bit 编码、P1 23 条分类 vs Iter-1 19 条激活白名单与 Shadow CSR 规范 |
| **1. 架构设计** | **[1.4 周期精确性能模型 (CA Model)](../verif/ca_model/p1_ca_model_lld.md)** | `1.4` | **含 `ca_model.cli` 离线剖析指南** | 独立周期模型、3 级 `mac_pe` `D_pipe=3` 闭式方程与 KV260 带宽约束说明 |
| **1. 架构设计** | └ [Iter-1 RTL 校准实测报告](../verif/ca_model/iter1_ca_calibration_report.md) | `1.4` | 附属实测校准报告 | **24/24 `< 15%`**（均值 `3.08%`、最大 `9.08%`）+ `OPT-I2-01..06` |
| **1. 架构设计** | **[1.5 架构前瞻寻优与演进档案 (Track B)](arch_evolution/README.md)** | `1.1–1.4` | Track B 纯文档探索与 ADR 因果轨迹 | 前沿模型雷达、五维 PPA What-If 与待签核微架构/编译器演进 ADR（隔离于 Track A 交付基线） |
| **2. 芯片设计** | **[2.1 核内全局 Pinlist 与跨模块接口](../rtl/docs/p1_mas_pinlist.md)** | **`2.2`** | L2 跨模块硬件信号契约总表 | 7 模块总体接口、统一地址空间、全局握手/排空协议与全 RTL 文件映射（`2.1a-c` 会签） |
| **2. 芯片设计** | **[2.2 控制与前端详设 (CSU/FE)](../rtl/docs/2.1a_frontend_csu_lld.md)** | `2.1a` | Host 驱动 MMIO 5 步契约 | `Global CSU` MMIO/两阶段排空复位 + `Core Frontend`（无复位 `InstBuf`、4 级 Loop、`@AGU`、`16×4b` Event） |
| **2. 芯片设计** | **[2.3 访存与片上互联详设 (TMA/Xbar)](../rtl/docs/2.1b_tma_l1xbar_lld.md)** | `2.1b` | AXI4 端口与 L1 四分区契约 | `TMA_LD/ST`（4KB 拆包、64B 对齐、`SLVERR` 抽干）与 16-Bank L1 Crossbar 4-BG 原子组读 |
| **2. 芯片设计** | **[2.4 张量与向量详设 (MXU/PPU/Vec)](../rtl/docs/2.1c_mxu_ppu_vec_lld.md)** | `2.1c` | 数据通路与定点重标定契约 | 3 级 `mac_pe`、`PHYS_K0` 折叠、双体 `ACC`、`PPU` 五级重标定与 `Vector ALU` |
| **2. 芯片设计** | **[2.5 SoC 集成、IP 客户指南与 PPA](../rtl/docs/2.2_soc_integration_ppa_lld.md)** | `2.2` | **含 SoC 硬件 IP 客户集成指南** | `npu_top` 双时钟域格雷码 CDC、`CSU_ISA_VER=0x0101_0000 (ISA v1.0)` 与 4T Yosys PPA 详账 |
| **3. 软件设计** | **[3.1 NPU 算子库与自定义算子指南](../sw/kernels/docs/p1_kernels_lld.md)** | `3.1` | **含自定义算子微核扩展注册指南** | Contract v2 `OpFamily`、Tier-1/Tier-2 `TacticPool`、`TensorBinding` 与 4 算子逐指令实现 |
| **3. 软件设计** | **[3.2 编译器总览与 CLI 用户手册](../sw/compiler/docs/3.2_compiler_overview_lld.md)** | **`1.3`** | **含 `npuc` CLI 与量化配置手册** | L2 编译器总体设计、业界竞分、5 项白盒契约解耦原理、端到端各阶段中间态走查与冻结 IR 语义（`3.2a-c` 会签） |
| **3. 软件设计** | └ [3.2a 前端与量化详设](../sw/compiler/docs/3.2a_frontend_quant_lld.md) | `3.2a` | 承接 `3.2` 量化开关映射契约 | ONNX 导入、Layer A 能力表尾融合 + Layer B Macro-Pattern 插件与 PTQ/QAT |
| **3. 软件设计** | └ [3.2b 调度与 L1 规划详设](../sw/compiler/docs/3.2b_scheduler_l1_lld.md) | `3.2b` | 承接 `3.2` L1 与分形布局契约 | 6 维全局优化、Joint DP、Multi-Tile 条带级联、多消费者共享 L1 与 6 要素 Tiling SVG |
| **3. 软件设计** | └ [3.2c 代码生成与打包详设](../sw/compiler/docs/3.2c_codegen_npub_lld.md) | `3.2c` | **含 `npuc inspect/disasm` 指南** | 类比 `ld` 静态链接器、`SyncAnchor` 缝合、形式化 0 死锁证明与唯一权威 `.npub` 容器 Schema |
| **3. 软件设计** | **[3.3 板端 C Runtime SDK 与 HAL 详设](../sw/runtime/docs/p1_runtime_hal_lld.md)** | `3.3` | **含板端 C SDK 与 `npu_mlp_smoke` 手册** | 唯一权威 8 原语 `NpuHal` / `.npub` C 加载器、三轴语义版本与 KV260 6 项真板自检 |
| **4. 测试设计** | **[4.0a 功能黄金模型详设 (PV Model)](../verif/pv_model/p1_pv_model_lld.md)** | `4.1` | `pv_worker.py` IPC 帧协议契约 | 独立 5 管道异步按值快照 ISA 位精确模拟器、`MXU/PPU` 数学契约、`6/6` 异常双终态与 `TC-PV-01..08`（独立成册，与 `1.4 CA Model` 严格对称） |
| **4. 测试设计** | **[4.1 芯片硬件验证详设 (HW DV)](../verif/docs/4.1_hw_dv_lld.md)** | `4.1` | DV 回归与覆盖率运行手册 | 纯 C++17 Verilator L1 UT / L2 四模板 ISG + 内联 `Axi4ProtocolChecker` + Verilator 三维覆盖率 |
| **4. 测试设计** | **[4.2 算子独立测试详设 (Kernel QA)](../verif/docs/4.2_kernel_qa_lld.md)** | `4.2` | 算子压测与新微核准入 SOP | `FP64 + Fraction` 双轨真值、56 组 RTL 0-ULP 与 Contract v2 盲测 |
| **4. 测试设计** | **[4.3 编译器独立测试详设 (Compiler QA)](../verif/docs/4.3_compiler_qa_lld.md)** | `4.3` | 编译器回归、最优性与错误码门禁手册 | `23/23` 负面注入、6 类调度最优性与 3 类复杂计算图切片压测 |
| **4. 测试设计** | **[4.4 驱动与全栈 E2E 详设 (Sys/E2E)](../verif/docs/4.4_sys_e2e_qa_lld.md)** | `4.4` | 全栈 E2E 与 KV260 实板验签手册 | 磁盘 `.onnx → npuc → 板级 C Runtime → PV==RTL` 全链闭环与脏 Cache 毒化 |
| **5. FPGA 上板** | **[5.1 KV260 上板详设与客户/FAE 手册](../fpga/kv260/kv260_bringup_lld.md)** | `2.3` | **含 KV260 评估客户与 FAE 手册** | 4 项 Vivado 物理断言、零 `-quiet` 漏匹配、设备树与实板 Bring-up 手册 |

---

## 三、 硬件 SSOT、术语表、6 大领域 Skill 与角色手册
- [硬件 SSOT 配置说明](../arch/configs/README.md)（`npu_isa_v1.jsonc` / `npu_sku_params.jsonc` 单一真源）
- [附录：专业术语表](glossary.md)（全站 HTML 自动悬停释义与跳转锚点）
- [仓库级 AI Agent 总规范（AGENTS.md v3.11）](../AGENTS.md)
- **6 大全生命周期领域 Skill（代码仓唯一真源）**：[PM 治理 v2.6](../.agents/skills/npu-pm-governance/SKILL.md) · [设计文档 v3.9](../.agents/skills/npu-design-doc/SKILL.md) · [硬件物理可实现性 v2.9](../.agents/skills/npu-hw-rtl-physical/SKILL.md) · [架构与 PPA v3.0](../.agents/skills/npu-arch-ppa-model/SKILL.md) · [软件全栈工程 v3.1](../.agents/skills/npu-sw-stack/SKILL.md) · [独立盲测与红队 v4.4](../.agents/skills/npu-verif-redteam-qa/SKILL.md)
- [Phase 2A 可交互视觉体验 App（apps/vision_demo/README.md）](../apps/vision_demo/README.md)（真实官方预训练 `YOLOv8n / ResNet-18` 本地 Web 体验工坊）
- [团队角色工作手册索引（agents/README.md）](../agents/README.md)（20 个物理执行席位 [Iter-2B 起 21 席] / 18 份岗位级 Playbook）
