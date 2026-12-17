# Edge-AI NPU 设计文档总索引（v1.0）

本目录仅保留 **v1.0 主线活跃设计文档与矢量图资产**；早期 Phase-0 / v0 原型文档已统一只读归档至 [`../archive/v0_legacy/docs/`](../archive/v0_legacy/docs/)。

## 主干文档因果阅读顺序

| 序号 | 文档 | 维护团队（席位） | 核心定位 |
| :---: | :--- | :--- | :--- |
| **0** | [项目管理总规划](project_plan.md) | PM（主调度 Agent） | 4 支团队 22 席分工、协议变更联动矩阵、Iter-0~3B 路线、双轨演进与迭代复盘台账 |
| **1** | [顶层架构设计](architecture_rationale_4t_20t.md) | 架构团队（`1.1 ~ 1.4`） | 算法负载画像、7 大竞品剖析、微架构取舍、Roofline 与 `1.2` 三大成果（框图 + 4T/20T 规格总表 + ISA） |
| **1a** | [64-bit ISA v1.0 完整规范](../arch/specs/transformer/v1/isa_v1_draft.md) | 芯片微架构 & ISA（`1.2`） | 架构 `1.2` 核心输出：39 条正交指令逐位域编码、四层寄存器与 6-bit 分组 48-bit Shadow CSR 契约 |
| **2** | [芯片与硬件总设计](chip_design_master.md) | 芯片团队（`2.1 ~ 2.3`） | 承接架构 `1.2` 三大输出，按 7 模块 MAS 骨架、SoC/Yosys PPA 综合与 20T 集群展开 |
| **3** | [软件与编译器总设计](software_design_master.md) | 软件团队（`3.1 ~ 3.3`） | 算子库 `TileSpec`、Coding-Ready 6-Pass 编译器详设与用户态 `NpuHal` 三后端 |
| **4** | [全栈测试与验证总设计](test_design_master.md) | 测试团队（`4.1 ~ 4.4`） | 6 大开源组件选型、L1/L2/L3 用例矩阵、负面注入门禁与三端 Bit-Exact 验收 |
| **5** | [FPGA 仿真与上板指南](fpga_bringup.md) | FPGA 工程师（`2.3`） | Kria KV260 `PHYS_K0=2/4` 折叠实现、Vivado 时序收敛与实板 Bring-up 实测台账 |

## 专项支撑文档与角色手册
- [算法→架构优化活文档](algo_to_arch_optimization.md)（`OPT-01 ~ OPT-08` 持续评审记录）
- [芯片参数化规格指南](chip_parameterized_spec.md)（Little's Law 队列深度与 4T/20T/KV260 参数化公式）
- [附录：专业术语表](glossary.md)（全站 HTML 自动悬停释义与跳转锚点）
- [团队角色工作手册索引](../agents/README.md)（15 份岗位级 Playbook）
