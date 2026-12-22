# Edge-AI NPU 设计文档总索引（全仓唯一总入口 · v2.1）

本目录是人类工程师与全部 AI Agent 浏览项目文档的**唯一总入口**（早期 Phase-0 / v0 原型文档已只读归档至 [`../archive/v0_legacy/docs/`](../archive/v0_legacy/docs/)）。按 `AGENTS.md` 与仓库级 Skill [`.agents/skills/npu-design-doc/SKILL.md`](../.agents/skills/npu-design-doc/SKILL.md)（v2.1 · 自顶向下第一性原理递归四步法 + 全站父子文档 1-to-1 树形对齐）铁律，全站 5 大域严格采用 **“总览父文档（HLD）→ 因果顺排子文档（LLD/规范）”** 树形结构，每份文档唯一归属，并与 `scripts/render_docs_html.py` 左侧目录树 100% 一致。

## 一、 顶层主干总览文档（父文档 · 按因果阅读顺序）

**表 1-1：全仓顶层主干总览文档（父文档）与下属子文档树索引**

| 序号 | 顶层总览（父文档） | 维护团队 | 核心定位与下属子文档树（左侧目录 1-to-1 对齐） |
| :---: | :--- | :--- | :--- |
| **0** | [项目管理总规划](project_plan.md) | PM（`0.1`） | 24 席物理并行团队编排、协议变更联动、Iter-0~3B 双门禁（`G2-Sim/G2-Board`）、分模块 LOC、测试覆盖率计分卡与缺陷账本 |
| **1** | [架构总览：4T→20T 顶层设计](architecture_rationale_4t_20t.md) | 架构团队（`1.1 ~ 1.4`） | **维度一（系统与微架构）**：[架构总览](architecture_rationale_4t_20t.md) + [核心微架构详设](microarchitecture_core_detail.md)；**维度二（专项规范与性能建模）**：**`1.1` 算法优化 → `1.2` 参数化规格 → `1.3` ISA v1.0 规范 → `1.4` CA Model（└ Iter-1 校准报告）** |
| **2** | [芯片与硬件总设计](chip_design_master.md) | 芯片团队（`2.1a~c`、`2.2`） | 承接架构冻结输入，聚焦 SRAM 宏推断、3 级 `mac_pe` 与 `PHYS_K0` 折叠、防呆握手与 Yosys 4T PPA；下辖 **`2.1` Pinlist → `2.2` CSU/FE → `2.3` TMA/Xbar → `2.4` MXU/PPU/Vec → `2.5` SoC/PPA** |
| **3** | [软件与编译器总设计](software_design_master.md) | 软件团队（`3.1 ~ 3.3`） | 算子微核 SDK、3 层 IR / 6-Pass 编译器与板端 C Runtime 总设；下辖 **`3.1` 算子库 → `3.2` 编译器总览（└ `3.2a/b/c`）→ `3.3` 板端 Runtime** |
| **4** | [全栈测试与验证总设计](test_design_master.md) | 测试团队（`4.1 ~ 4.4`） | 6 大组件选型、L1/L2/L3 盲测矩阵与真实覆盖率计分卡；下辖 **`4.1` HW DV → `4.2` Kernel QA → `4.3` Compiler QA → `4.4` Sys/E2E** |
| **5** | [FPGA 仿真与上板指南](fpga_bringup.md) | FPGA（`2.3`） | Kria KV260 选型对比、PS–PL 互联、`PHYS_K0=2/4` 折叠与上板流程；下辖 **`5.1` KV260 上板详设与客户/FAE 手册** |

---

## 二、 全仓模块级详细设计子文档（按父域树形归档）

> **强制门禁说明**：下表由 `scripts/check_workflow.py` 每次自动校验 **100% 归档覆盖、`< 15%` 源码占比零倾倒、全图表编号图注与极简流程图、0 禁用说教字眼、0 `(M, N, K)` 维度漂移、0 HTML 未解析表格与 0 Mermaid 标签污染**。凡直接面向外部客户/集成方交付的 6 大模块均已配备独立**客户/用户使用指南专章**。

**表 2-1：全仓模块级详细设计子文档与质量实测台账**

| 所属父域 | 左侧目录编号与子文档（点击直达） | 对应席位 | 面向外部客户/用户专章 | 文档质量与实测指标 |
| :--- | :--- | :---: | :---: | :--- |
| **1. 架构设计** | **[微架构详设：控制、存储与计算引擎](microarchitecture_core_detail.md)** | `1.1 ~ 1.2` | 核内微架构白盒总详设 | 控制面（CSU/Frontend）、存储互联（L1/TMA/集群）与计算引擎（MXU/双体 ACC/PPU/Vec）完整拆解 |
| **1. 架构设计** | **[1.1 算法负载与架构优化 (OPT)](algo_to_arch_optimization.md)** | `1.1` | 内部演进活账本 | `OPT-01 ~ OPT-08` 持续评审记录 |
| **1. 架构设计** | **[1.2 芯片参数化规格与队列推导](chip_parameterized_spec.md)** | `1.2` | 内部推导附册 | Little's Law 队列深度与 `4T/20T/KV260` 参数公式 |
| **1. 架构设计** | **[1.3 64-bit ISA v1.0 完整规范](../arch/specs/npu_isa_v1.md)** | `1.2` | 软硬唯一 ISA 契约 | 39 条正交指令逐 bit 编码与 Shadow CSR 冻结规范 |
| **1. 架构设计** | **[1.4 周期精确性能模型 (CA Model)](../verif/ca_model/p1_ca_model_lld.md)** | `1.4` | **含 `ca_model.cli` 离线剖析指南** | **v1.9 完备标杆**（3 级 `mac_pe` `D_pipe=3` 闭式方程） |
| **1. 架构设计** | └ [Iter-1 RTL 校准实测报告](../verif/ca_model/iter1_ca_calibration_report.md) | `1.4` | 附属实测校准报告 | **24/24 `< 15%`**（均值 `3.08%`、最大 `9.08%`）+ `OPT-I2-01..06` |
| **2. 芯片设计** | **[2.1 核内全局 Pinlist 与跨模块接口](../rtl/docs/p1_mas_pinlist.md)** | `2.1` | 跨模块硬件信号契约总表 | **v1.9 完备标杆**（源码占比 `0.00%` · 统一地址空间 + 5 管道快照） |
| **2. 芯片设计** | **[2.2 控制与前端详设 (CSU/FE)](../rtl/docs/2.1a_frontend_csu_lld.md)** | `2.1a` | Host 驱动 MMIO 5 步契约 | **v1.9 完备标杆**（白盒 SVG + `§1.4` ISA 走查 + 同步 `inst_mem` `-73.1%`） |
| **2. 芯片设计** | **[2.3 访存与片上互联详设 (TMA/Xbar)](../rtl/docs/2.1b_tma_l1xbar_lld.md)** | `2.1b` | AXI4 端口与 L1 四分区契约 | **v1.9 完备标杆**（白盒 SVG + 4KB 拆包 + 4-BG 零冲突） |
| **2. 芯片设计** | **[2.4 张量与向量详设 (MXU/PPU/Vec)](../rtl/docs/2.1c_mxu_ppu_vec_lld.md)** | `2.1c` | 数据通路与定点重标定契约 | **v1.9 完备标杆**（3 级 `mac_pe` `ltp=37/57` + 无异步复位） |
| **2. 芯片设计** | **[2.5 SoC 集成、IP 客户指南与 PPA](../rtl/docs/2.2_soc_integration_ppa_lld.md)** | `2.2` | **含 SoC 硬件 IP 客户集成指南** | **v1.9 完备标杆**（100% `ASYNC_REG` + 4T `~1,821 kGE / 0 $_DLATCH`） |
| **3. 软件设计** | **[3.1 NPU 算子库与自定义算子指南](../sw/kernels/docs/p1_kernels_lld.md)** | `3.1` | **含自定义算子微核扩展注册指南** | **v1.9 完备标杆**（5 项白盒契约 + Tier-1/Tier-2 策略池 + 张量切分 SVG） |
| **3. 软件设计** | **[3.2 编译器总览与 CLI 用户手册](../sw/compiler/docs/3.2_compiler_overview_lld.md)** | `3.2` | **含 `npuc` CLI 与量化配置手册** | **v1.9 完备标杆**（自顶向下 + `GCC/ld ↔ libc` SVG + HW→SW 表 + `D_pipe=3`） |
| **3. 软件设计** | └ [3.2a 前端与量化详设](../sw/compiler/docs/3.2a_frontend_quant_lld.md) | `3.2a` | 承接 `3.2` 量化开关映射契约 | **v1.9 完备标杆**（通用 PPU 尾融合 vs Macro-Pattern 插件 + Known Limitations） |
| **3. 软件设计** | └ [3.2b 调度与 L1 规划详设](../sw/compiler/docs/3.2b_scheduler_l1_lld.md) | `3.2b` | 承接 `3.2` L1 与分形布局契约 | **v1.9 完备标杆**（6 维全局优化 + 张量几何 SVG + Online Reduction） |
| **3. 软件设计** | └ [3.2c 代码生成与打包详设](../sw/compiler/docs/3.2c_codegen_npub_lld.md) | `3.2c` | **含 `npuc inspect/disasm` 指南** | **v1.9 完备标杆**（类比 `ld` 静态链接器 + 0 死锁形式化证明） |
| **3. 软件设计** | **[3.3 板端 C Runtime SDK 与 HAL 详设](../sw/runtime/docs/p1_runtime_hal_lld.md)** | `3.3` | **含板端 C SDK 与 `npu_mlp_smoke` 手册** | **v1.9 完备标杆**（三轴语义化版本 + KV260 6 项硬自检 + UIO→DRM 隔离） |
| **4. 测试设计** | **[4.1 芯片硬件验证详设 (HW DV)](../verif/docs/4.1_hw_dv_lld.md)** | `4.1` | DV 回归与覆盖率运行手册 | **v2.1 完备标杆**（Line `92.87%` / Branch `91.19%` / Toggle `69.31%`、`npu_kv260_top` 冒烟） |
| **4. 测试设计** | **[4.2 算子独立测试详设 (Kernel QA)](../verif/docs/4.2_kernel_qa_lld.md)** | `4.2` | 算子压测与新微核准入 SOP | **v1.9 完备标杆**（`FP64+Fraction` 双轨真值 + Tier-1/Tier-2 双轨盲测） |
| **4. 测试设计** | **[4.3 编译器独立测试详设 (Compiler QA)](../verif/docs/4.3_compiler_qa_lld.md)** | `4.3` | 编译器回归、最优性与错误码门禁手册 | **v1.9 完备标杆**（`23/23` 负面注入 + 6 类大规模调度最优性盲测） |
| **4. 测试设计** | **[4.4 驱动与全栈 E2E 详设 (Sys/E2E)](../verif/docs/4.4_sys_e2e_qa_lld.md)** | `4.4` | 全栈 E2E 与 KV260 实板验签手册 | **v1.9 完备标杆**（磁盘 `.onnx → npuc → 板级 C Runtime → PV==RTL` 闭环） |
| **5. FPGA 上板** | **[5.1 KV260 上板详设与客户/FAE 手册](../fpga/kv260/kv260_bringup_lld.md)** | `2.3` | **含 KV260 评估客户与 FAE 手册** | **v1.9 完备标杆**（4 项 Vivado 硬断言 + 零 `-quiet` 漏匹配 + 双构建） |

---

## 三、 硬件 SSOT、术语表、6 大领域 Skill 与角色手册
- [硬件 SSOT 配置说明](../arch/configs/README.md)（`npu_isa_v1.jsonc` / `npu_sku_params.jsonc` 单一真源）
- [附录：专业术语表](glossary.md)（全站 HTML 自动悬停释义与跳转锚点）
- [仓库级 AI Agent 总纪律（AGENTS.md v2.4）](../AGENTS.md)
- **6 大全生命周期领域 Skill（代码仓唯一真源）**：[PM 治理 v1.0](../.agents/skills/npu-pm-governance/SKILL.md) · [设计文档 v2.3](../.agents/skills/npu-design-doc/SKILL.md) · [硬件物理可实现性 v2.1](../.agents/skills/npu-hw-rtl-physical/SKILL.md) · [架构与 PPA v2.1](../.agents/skills/npu-arch-ppa-model/SKILL.md) · [软件全栈工程 v2.1](../.agents/skills/npu-sw-stack/SKILL.md) · [独立盲测与红队 v3.1](../.agents/skills/npu-verif-redteam-qa/SKILL.md)
- [团队角色工作手册索引（agents/README.md）](../agents/README.md)（18 份岗位级 Playbook）
