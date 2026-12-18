# Edge-AI NPU 设计文档总索引（全仓唯一总入口 · v1.2）

本目录是人类工程师与全部 AI Agent 浏览项目文档的**唯一总入口**（早期 Phase-0 / v0 原型文档已只读归档至 [`../archive/v0_legacy/docs/`](../archive/v0_legacy/docs/)）。按 `AGENTS.md` 铁律，**每轮各 Agent 产出的所有模块级详细设计文档（LLD / MAS / 校准报告）必须由 PM 第一时间归档链接至本页**，并同步纳入 `scripts/render_docs_html.py` 离线 HTML 站点渲染。

## 一、 顶层主干设计文档（按因果阅读顺序）

| 序号 | 文档 | 维护团队（席位） | 核心定位 |
| :---: | :--- | :--- | :--- |
| **0** | [项目管理总规划](project_plan.md) | PM（`0.1` 主调度） | 22 席团队分工、协议变更联动矩阵、Iter-0~3B 路线、双轨演进、分模块 LOC 与迭代复盘台账 |
| **1** | [顶层架构设计](architecture_rationale_4t_20t.md) | 架构团队（`1.1 ~ 1.4`） | 算法负载画像、7 大竞品剖析、微架构取舍、Roofline 与 `1.2` 三大成果（框图 + 4T/20T 规格总表 + ISA） |
| **1a** | [64-bit ISA v1.0 完整规范](../arch/specs/npu_isa_v1.md) | 芯片微架构 & ISA（`1.2`） | 架构 `1.2` 核心输出：39 条正交指令逐位域编码、四层寄存器与 6-bit 分组 48-bit Shadow CSR 契约 |
| **2** | [芯片与硬件总设计](chip_design_master.md) | 芯片团队（`2.1 ~ 2.3`） | 承接架构 `1.2` 三大输出，按 7 模块 MAS 骨架、SoC/Yosys PPA 综合与 20T 集群展开 |
| **3** | [软件与编译器总设计](software_design_master.md) | 软件团队（`3.1 ~ 3.3`） | 算子库 `TileSpec`、6-Pass 编译器总览与用户态 `NpuHal` 三后端总设 |
| **4** | [全栈测试与验证总设计](test_design_master.md) | 测试团队（`4.1 ~ 4.4`） | 6 大组件选型、L1/L2/L3 用例矩阵、负面注入门禁与三端 Bit-Exact 验收 |
| **5** | [FPGA 仿真与上板指南](fpga_bringup.md) | FPGA 工程师（`2.3`） | Kria KV260 `PHYS_K0=2/4` 折叠实现、Vivado 时序收敛与实板 Bring-up 实测台账 |

---

## 二、 各团队 / 席位模块级详细设计文档（LLD / MAS / 报告总目录）

> **说明**：下表收录全仓所有由独立 Worktree Agent 交付的模块级详设与阶段报告（由 `scripts/check_workflow.py` 强制校验 100% 覆盖，漏登即报错）。标注 `待按 v1.2 重构` 的 Iter-1 初版详设存在多席位合并与代码倾倒问题，后续将按 `AGENTS.md` v1.2 **“独立席位分篇 + ①目的/IO → ②业界友商方案 → ③我方分析/流程图/数据结构/算法原理 + 严禁代码倾倒”** 标准重构或在新迭代中严格执行。

| 团队 | 席位 / 模块 | 模块级详细设计 / 报告文档（点击直达） | 迭代 | 文档状态与说明 |
| :--- | :--- | :--- | :---: | :--- |
| **1. 架构团队** | `1.4` PPA 守护者（CA Model 详设） | [verif/ca_model/p1_ca_model_lld.md](../verif/ca_model/p1_ca_model_lld.md) | Iter-1 | 已归档（`待按 v1.2 精简代码倾倒并补业界建模对比`） |
| **1. 架构团队** | `1.4` PPA 守护者（RTL 校准报告） | [verif/ca_model/iter1_ca_calibration_report.md](../verif/ca_model/iter1_ca_calibration_report.md) | Iter-1 | 实测报告（24/24 `<15%` 校准 + `OPT-I2-01..06`） |
| **2. 芯片团队** | `2.1` 七模块 RTL + `2.2` SoC 集成 | [rtl/docs/p1_mas_pinlist.md](../rtl/docs/p1_mas_pinlist.md) | Iter-1 | 已归档（`待按 v1.2 拆分核心子模块详设并补业界对标`） |
| **2. 芯片团队** | `2.3` FPGA 物理实现与上板（KV260） | [fpga/kv260/kv260_bringup_lld.md](../fpga/kv260/kv260_bringup_lld.md) | Iter-1 | 已归档（KV260 `PHYS_K0=2` 折叠与板级 Bring-up） |
| **3. 软件团队** | `3.1` NPU 算子微内核模板库 | [sw/kernels/docs/p1_kernels_lld.md](../sw/kernels/docs/p1_kernels_lld.md) | Iter-1 | 已归档（`待按 v1.2 补业界对比与去大段代码`） |
| **3. 软件团队** | **`3.2` 编译器 · 总体架构与用户指南** | **[sw/compiler/docs/3.2_compiler_overview_lld.md](../sw/compiler/docs/3.2_compiler_overview_lld.md)** | Iter-1 (v1.3 标杆) | **首选总览与客户指南（红队 `PASS` · 代码占比 `0.00%` · 含 `npuc` CLI 使用手册、量化/反量化落点、两级分块、5 管道时间轴与具象 IR 串联）** |
| **3. 软件团队** | **`3.2a` 编译器 · 前端与量化** | **[sw/compiler/docs/3.2a_frontend_quant_lld.md](../sw/compiler/docs/3.2a_frontend_quant_lld.md)** | Iter-1 (v1.3 标杆) | **v1.3 就地闭环标杆（红队 `PASS` · 代码占比 `4.86%` · 含 PTQ `mse/percentile/minmax` + QAT QDQ 直通）** |
| **3. 软件团队** | **`3.2b` 编译器 · 调度与 L1 规划** | **[sw/compiler/docs/3.2b_scheduler_l1_lld.md](../sw/compiler/docs/3.2b_scheduler_l1_lld.md)** | Iter-1 (v1.3 标杆) | **v1.3 就地闭环标杆（红队 `PASS` · 代码占比 `6.67%` · 4 专章就地闭环 + 全篇 `(M,K,N)` 统一）** |
| **3. 软件团队** | **`3.2c` 编译器 · 代码生成与打包** | **[sw/compiler/docs/3.2c_codegen_npub_lld.md](../sw/compiler/docs/3.2c_codegen_npub_lld.md)** | Iter-1 (v1.3 标杆) | **v1.3 就地闭环标杆（红队 `PASS` · 代码占比 `4.76%` · 含 5 管道向量时钟门禁与 `npuc inspect/disasm` 指南）** |
| **3. 软件团队** | `3.3` Host CPU Runtime & `NpuHal` | [sw/runtime/docs/p1_runtime_hal_lld.md](../sw/runtime/docs/p1_runtime_hal_lld.md) | Iter-1 | 已归档（`待按 v1.2 剔除大段 C 头文件倾倒`） |
| **4. 测试团队** | `4.1 ~ 4.4` 全栈验证与 QA | [verif/docs/p1_verif_lld.md](../verif/docs/p1_verif_lld.md) | Iter-1 | 已归档（**重点待重构**：应拆为 `4.1/4.2/4.3/4.4` 独立详设并去除源码倾倒） |

---

## 三、 专项支撑文档、硬件 SSOT 与角色手册
- [算法→架构优化活文档](algo_to_arch_optimization.md)（`OPT-01 ~ OPT-08` 持续评审记录）
- [芯片参数化规格指南](chip_parameterized_spec.md)（Little's Law 队列深度与 4T/20T/KV260 参数化公式）
- [硬件 SSOT 配置说明](../arch/configs/README.md)（`npu_isa_v1.jsonc` / `npu_sku_params.jsonc` 单一真源）
- [附录：专业术语表](glossary.md)（全站 HTML 自动悬停释义与跳转锚点）
- [仓库级 AI Agent 总纪律（AGENTS.md）](../AGENTS.md)
- [团队角色工作手册索引（agents/README.md）](../agents/README.md)（18 份岗位级 Playbook）
