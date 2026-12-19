# Edge-AI NPU 设计文档总索引（全仓唯一总入口 · v1.5）

本目录是人类工程师与全部 AI Agent 浏览项目文档的**唯一总入口**（早期 Phase-0 / v0 原型文档已只读归档至 [`../archive/v0_legacy/docs/`](../archive/v0_legacy/docs/)）。按 `AGENTS.md` v1.5 与仓库级 Skill [`.agents/skills/npu-design-doc/SKILL.md`](../.agents/skills/npu-design-doc/SKILL.md) 铁律，**全仓所有席位的模块级详细设计文档（LLD / MAS / 校准报告）均按独立席位分篇落盘、100% 遵循 14 项 Coding-Ready 工业级文档标准（Rule 0 全目标混合精度架构定义先行 + Rule 11 方案可审查完备性与显式局限表 + Rule 12 硬件白盒内部详图与逐拍流水线 + Rule 13 软件逐算子实现专章 + 源码占比 `< 8%` 零倾倒 + 全篇 `(M, K, N)` 统一）**，并同步归档至所属域总设入口与 `scripts/render_docs_html.py` 离线 HTML 站点。

## 一、 顶层主干设计文档（按因果阅读顺序）

| 序号 | 文档 | 维护团队（席位） | 核心定位 |
| :---: | :--- | :--- | :--- |
| **0** | [项目管理总规划](project_plan.md) | PM（`0.1` 主调度） | 24 席物理并行团队编排、交付物客户画像矩阵、协议变更联动、Iter-0~3B 双门禁（`G2-Sim/G2-Board`）、分模块 LOC、测试覆盖率计分卡与缺陷账本 |
| **1** | [顶层架构设计](architecture_rationale_4t_20t.md) | 架构团队（`1.1 ~ 1.4`） | 算法负载画像、7 大竞品剖析、微架构取舍、Roofline 与 `1.2` 三大成果（框图 + 4T/20T 规格总表 + ISA） |
| **1a** | [64-bit ISA v1.0 完整规范](../arch/specs/npu_isa_v1.md) | 芯片微架构 & ISA（`1.2`） | 架构 `1.2` 核心输出：39 条正交指令逐位域编码、四层寄存器与 6-bit 分组 48-bit Shadow CSR 契约 |
| **2** | [芯片与硬件总设计](chip_design_master.md) | 芯片团队（`2.1a~c`、`2.2`、`2.3`） | 承接架构 `1.2` 三大输出，统领核内 7 模块微架构分册、SoC IP 客户集成、Yosys 4T PPA 综合与 20T 集群扩展 |
| **3** | [软件与编译器总设计](software_design_master.md) | 软件团队（`3.1 ~ 3.3`） | 算子微内核 SDK（`TileSpec`）、6-Pass 可配置量化编译器（`npuc`）与板端用户态 C Runtime SDK（`NpuHal`）总设 |
| **4** | [全栈测试与验证总设计](test_design_master.md) | 测试团队（`4.1 ~ 4.4`） | 6 大组件选型、L1/L2/L3 盲测矩阵、Verilator 真实覆盖率计分卡、23 类负面注入与磁盘 `.onnx → 板端 C Runtime` E2E 终验 |
| **5** | [FPGA 仿真与上板指南](fpga_bringup.md) | FPGA 工程师（`2.3`） | Kria KV260 板卡选型对比、`PHYS_K0=2/4` 折叠实现、Vivado 时序收敛与实板 Bring-up 指南 |

---

## 二、 各团队 / 席位模块级详细设计文档（全仓 18 篇独立分册 · 100% v1.5 完备标杆）

> **强制门禁说明**：下表由 `scripts/check_workflow.py` 每次自动校验 **100% 归档覆盖、`< 15%` 源码占比零倾倒、全图表编号图注与极简流程图、0 禁用说教字眼、0 `(M, N, K)` 维度漂移、0 HTML 未解析表格与 0 Mermaid 标签污染**。凡直接面向外部客户/集成方交付的 6 大模块均已配备独立**客户/用户使用指南专章**。

| 团队 | 独立席位 / 子系统 | 模块级详细设计 / 报告文档（点击直达） | 面向外部客户/用户专章 | 文档质量与实测指标 |
| :--- | :--- | :--- | :---: | :--- |
| **1. 架构团队** | **`1.4` PPA 守护者 · CA Model 详设** | **[verif/ca_model/p1_ca_model_lld.md](../verif/ca_model/p1_ca_model_lld.md)** | **含 `ca_model.cli` 离线性能剖析指南** | **v1.5 完备标杆**（4 专章就地闭环 + 闭式周期方程 + 全目标精度声明） |
| **1. 架构团队** | `1.4` PPA 守护者 · RTL 校准报告 | [verif/ca_model/iter1_ca_calibration_report.md](../verif/ca_model/iter1_ca_calibration_report.md) | 内部架构签核报告 | **24/24 `< 15%`**（均值 `2.75%`、最大 `9.19%`；`mlp_64x192x192` 实测 `21,032 / 29,199` 拍）+ `OPT-I2-01..06` |
| **2. 芯片团队** | **`2.1` 芯片核内微架构总览与跨模块 Pinlist** | **[rtl/docs/p1_mas_pinlist.md](../rtl/docs/p1_mas_pinlist.md)** | 跨模块硬件信号契约总表 | **v1.5 完备标杆**（源码占比 `0.00%` · 统一地址空间 + 5 管道快照总线） |
| **2. 芯片团队** | **`2.1a` 控制与前端子系统（`CSU` + `Frontend`）** | **[rtl/docs/2.1a_frontend_csu_lld.md](../rtl/docs/2.1a_frontend_csu_lld.md)** | Host 驱动 MMIO 5 步编程契约 | **v1.5 完备标杆**（同步 `inst_mem` `-73.1%` 面积 + 排空软复位） |
| **2. 芯片团队** | **`2.1b` 访存与片上互联（`TMA` + `L1 Xbar`）** | **[rtl/docs/2.1b_tma_l1xbar_lld.md](../rtl/docs/2.1b_tma_l1xbar_lld.md)** | AXI4 端口与 L1 四分区契约 | **v1.5 完备标杆**（4KB 闭式拆包 + `SLVERR` 防锁 + 4-BG 零冲突定理） |
| **2. 芯片团队** | **`2.1c` 张量与向量通路（`MXU` + `PPU` + `Vec`）** | **[rtl/docs/2.1c_mxu_ppu_vec_lld.md](../rtl/docs/2.1c_mxu_ppu_vec_lld.md)** | 数据通路与定点重标定契约 | **v1.5 完备标杆**（`PHYS_K0` 零分叉折叠 + 64b 五级 RNE/RTZ） |
| **2. 芯片团队** | **`2.2` SoC 顶层集成、CDC 与 Yosys PPA 详设** | **[rtl/docs/2.2_soc_integration_ppa_lld.md](../rtl/docs/2.2_soc_integration_ppa_lld.md)** | **含 SoC 硬件 IP 客户集成指南** | **v1.5 完备标杆**（格雷码 CDC + Yosys 4T 0 Latch 实测账本） |
| **2. 芯片团队** | **`2.3` FPGA 物理实现与 KV260 上板详设** | **[fpga/kv260/kv260_bringup_lld.md](../fpga/kv260/kv260_bringup_lld.md)** | **含 KV260 评估客户与 FAE 手册** | **v1.5 完备标杆**（源码占比 `0.00%` · 采购配件/Vivado/DTS/`xmutil`/排障全闭环） |
| **3. 软件团队** | **`3.1` NPU 算子微内核模板库详设** | **[sw/kernels/docs/p1_kernels_lld.md](../sw/kernels/docs/p1_kernels_lld.md)** | **含自定义算子微核扩展注册指南** | **v1.5 完备标杆**（`TileSpec` 6 不变量 + `a_in_l1/b_in_l1` + 三分支事件守恒） |
| **3. 软件团队** | **`3.2` 编译器 · 总体架构与用户指南** | **[sw/compiler/docs/3.2_compiler_overview_lld.md](../sw/compiler/docs/3.2_compiler_overview_lld.md)** | **含 `npuc` CLI 与量化配置手册** | **v1.5 完备标杆**（源码占比 `0.00%` · 全目标混合精度 + 2-Layer MLP 零黑盒周期溯源） |
| **3. 软件团队** | **`3.2a` 编译器 · 前端与量化详设** | **[sw/compiler/docs/3.2a_frontend_quant_lld.md](../sw/compiler/docs/3.2a_frontend_quant_lld.md)** | 承接 `3.2` 量化开关映射契约 | **v1.5 完备标杆**（混合精度 `GraphIR` + PTQ `mse/percentile/minmax` + QAT QDQ） |
| **3. 软件团队** | **`3.2b` 编译器 · 调度与 L1 规划详设** | **[sw/compiler/docs/3.2b_scheduler_l1_lld.md](../sw/compiler/docs/3.2b_scheduler_l1_lld.md)** | 承接 `3.2` L1 与分形布局契约 | **v1.5 完备标杆**（`K_t>256` + `A/B-Stationary` + Inter-Tile 乒乓 + `256×512×256` / `128×384×1536×384` 大规模实战） |
| **3. 软件团队** | **`3.2c` 编译器 · 代码生成与 `.npub` 打包详设** | **[sw/compiler/docs/3.2c_codegen_npub_lld.md](../sw/compiler/docs/3.2c_codegen_npub_lld.md)** | **含 `npuc inspect/disasm` 指南** | **v1.5 完备标杆**（16 槽着色 + 按行 `WAR` 跟踪 + 5 管道向量时钟死锁校验） |
| **3. 软件团队** | **`3.3` Host CPU Runtime & `NpuHal` 详设** | **[sw/runtime/docs/p1_runtime_hal_lld.md](../sw/runtime/docs/p1_runtime_hal_lld.md)** | **含板端 C SDK 与 `npu_mlp_smoke` 手册** | **v1.5 完备标杆**（三后端多态 + 三层锁序 + Cache 毒化与软复位自愈） |
| **4. 测试团队** | **`4.1` 芯片硬件验证（HW DV）详设** | **[verif/docs/4.1_hw_dv_lld.md](../verif/docs/4.1_hw_dv_lld.md)** | DV 回归与覆盖率运行手册 | **v1.5 完备标杆**（盲写 PV + 4 模板全 19 ISA ISG + Line `85.31%` + `BUG-RTL-01/02`） |
| **4. 测试团队** | **`4.2` NPU 算子独立测试（Kernel QA）详设** | **[verif/docs/4.2_kernel_qa_lld.md](../verif/docs/4.2_kernel_qa_lld.md)** | 算子压测与新微核准入 SOP | **v1.5 完备标杆**（`FP64+Fraction` 双轨真值 + 56 组 RTL 0-ULP） |
| **4. 测试团队** | **`4.3` 编译器独立测试（Compiler QA）详设** | **[verif/docs/4.3_compiler_qa_lld.md](../verif/docs/4.3_compiler_qa_lld.md)** | 编译器回归、最优性与错误码门禁手册 | **v1.5 完备标杆**（`23/23` 负面注入 + 6 类大规模调度最优性/DDR/L1/实机 RTL 0-ULP 门禁） |
| **4. 测试团队** | **`4.4` 驱动与系统测试（Sys & E2E QA）详设** | **[verif/docs/4.4_sys_e2e_qa_lld.md](../verif/docs/4.4_sys_e2e_qa_lld.md)** | 全栈 E2E 与 KV260 实板验签手册 | **v1.5 完备标杆**（磁盘 `.onnx → npuc → 板级 C Runtime → PV==RTL` 闭环） |

---

## 三、 专项支撑文档、硬件 SSOT 与角色手册
- [算法→架构优化活文档](algo_to_arch_optimization.md)（`OPT-01 ~ OPT-08` 持续评审记录）
- [芯片参数化规格指南](chip_parameterized_spec.md)（Little's Law 队列深度与 4T/20T/KV260 参数化公式）
- [硬件 SSOT 配置说明](../arch/configs/README.md)（`npu_isa_v1.jsonc` / `npu_sku_params.jsonc` 单一真源）
- [附录：专业术语表](glossary.md)（全站 HTML 自动悬停释义与跳转锚点）
- [仓库级 AI Agent 总纪律（AGENTS.md v1.5）](../AGENTS.md)
- [设计文档写作与审查规范（npu-design-doc SKILL.md v1.5）](../.agents/skills/npu-design-doc/SKILL.md)
- [团队角色工作手册索引（agents/README.md）](../agents/README.md)（18 份岗位级 Playbook）
