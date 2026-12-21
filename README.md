# Edge-AI NPU 全栈架构与芯片工程仓（Gen-1 4T → Gen-2 20T）

本仓库面向端侧多模态 AI 推理（视觉 CNN/ViT + 3B–10B W4A8 LLM），覆盖 **项目管理 → 顶层架构与 ISA v1.0 → 芯片 RTL 与 ASIC/FPGA 实现 → 算子/编译器/Host Runtime 软件栈 → L1/L2/L3 全栈验证与 PPA 闭环** 的完整自研工程体系。

> **核心硬件形态**：`1× Global CSU`（唯一片级总控桥梁）+ `1×~4× NPU Core`（无核内 SU 标量微核、5 管道显式异步、`M0×K0×N0 = 16×8×16`、统一多 Bank L1 + 双 Bank ACC、64-bit 39 条正交 `ISA v1.0`）。Gen-1（4T 单核 @ 1.0 GHz）与 Gen-2（20T 四核 @ 1.25 GHz + Shared L2/NoC）100% 复用单核 RTL 与指令集；AMD Kria KV260 上板通过顶层编译期参数 `PHYS_K0=2/4` 静态折叠实现，`.npub` 二进制零修改通用。

---

## 一、 全仓代码与文档目录设计（v1.0 干净基线）

仓库按 **4 支专业团队（22 席）+ 1 名 PM + 1 名独立红队** 的清晰物理边界划分，做到“每个席位有明确主目录、跨层契约有单一真源（SSOT）、历史原型只读归档不污染主线”：

```text
npu_arch_design/
├── AGENTS.md                      # 仓库级 AI Agent 统一入口与六条全局硬铁律
├── README.md                      # 本文件：项目总览与全仓目录导航
├── agents/                        # 15 份角色工作手册（Role Playbooks）
│   ├── README.md                  # 全员角色手册索引
│   ├── arch/                      # 1.1 算法 / 1.2 微架构&ISA / 1.3 软件架构 / 1.4 PPA 守护者
│   ├── chip/                      # 2.1 七模块 RTL / 2.2 SoC&ASIC PPA / 2.3 FPGA 上板
│   ├── sw/                        # 3.1 算子库 / 3.2 编译器(3子Agent) / 3.3 Host Runtime&驱动
│   ├── qa/                        # 4.1 HW DV / 4.2 Kernel QA / 4.3 Compiler QA / 4.4 Sys&E2E QA
│   └── red_team/                  # 5.1 独立对抗审查 Agent
├── arch/                          # 架构单一真源（SSOT）与正式规范
│   ├── configs/                   # [1.2 维护] Iter-0 冻结 npu_isa_v1.jsonc / npu_sku_params.jsonc
│   └── specs/                     # [1.2 / 1.1] ISA v1.0 完整规范（npu_isa_v1.md）与数值容差
├── docs/                          # 六大主干设计文档 + 术语表 + 矢量架构图资产
│   ├── project_plan.md            # 0. 项目管理总规划（团队分工、协议联动、迭代与复盘）
│   ├── architecture_rationale_4t_20t.md  # 1. 顶层架构设计（含表 5-1 芯片架构规格输出总表）
│   ├── chip_design_master.md      # 2. 芯片与硬件总设计（2.1~2.3 分章框架）
│   ├── software_design_master.md  # 3. 软件与编译器总设计（3.1~3.3 分章 + Coding-Ready 编译器）
│   ├── test_design_master.md      # 4. 全栈测试与验证总设计（4.1~4.4 分章与用例矩阵）
│   ├── fpga_bringup.md            # 5. FPGA 仿真与上板指南（Kria KV260）
│   ├── glossary.md                # 附录：专业术语表（HTML 全站自动悬停释义与跳转）
│   ├── algo_to_arch_optimization.md  # 算法→架构优化活文档
│   ├── chip_parameterized_spec.md # 芯片参数化规格与公式推导
│   └── assets/                    # 全站矢量 SVG 架构图（经 audit_svgs.py 自动几何审计）
├── rtl/                           # 芯片团队可综合 SystemVerilog RTL（MAS Before RTL）
│   ├── global_csu/                # [2.1 席位1] 片级总控桥梁（AXI-Lite / 48b基址 / BARRIER / IRQ）
│   ├── core_frontend/             # [2.1 席位2] 取指译码 / 4级HW Loop / @AGU / S0..255 / CSR / Event
│   ├── tma/                       # [2.1 席位3] TMA_LD & TMA_ST（含 Im2Col / KV_APPEND）
│   ├── mxu/                       # [2.1 席位4] 16×8×16 脉动阵列、随路 W4A8、GEMV 折叠与双 Bank ACC
│   ├── ppu/                       # [2.1 席位5] 融合后处理写回与 ACC_RESCALE
│   ├── vector/                    # [2.1 席位6] SIMD ALU、V_MASK、树形 Reduction 与 SFU/LUT
│   ├── l1_xbar/                   # [2.1 席位7] 统一多 Bank L1（256–512 KB）与 Crossbar 仲裁
│   └── soc_top/                   # [2.2] 4T npu_soc_top 与 20T Cluster Shared L2 / Broadcast NoC
├── sw/                            # 软件团队全栈代码（单向解耦）
│   ├── kernels/                   # [3.1] NPU Micro-Kernel 模板库（承接 TileSpec 契约）
│   ├── compiler/                  # [3.2] 离线编译器（ir/ frontend/ midend/ backend/）
│   └── runtime/                   # [3.3] Host CPU 侧（include/ hal/ core/ frameworks/）
├── verif/                         # 测试团队与 PPA 建模目录（Dev/QA 独立并行）
│   ├── pv_model/                  # [4.1] 独立 Bit-Exact PV Model 黄金真值模型
│   ├── ca_model/                  # [1.4] 周期精确 CA Model（误差 <15%）
│   ├── ut/                        # [4.1] L1 七模块独立 Verilator + cocotb UT
│   ├── core_isg/                  # [4.1] L2 核级/集群级 ISG + SCB + cocotbext-axi + faxi
│   ├── kernel_qa/                 # [4.2] 单算子边界压测与独立 PyTorch/NumPy FP64 交叉校验
│   ├── compiler_qa/               # [4.3] 图融合等价性、量化门禁与静态死锁负面注入
│   └── e2e/                       # [4.4] L3 统一 Test Bundle 与三端对拍（PV == Sim == KV260）
├── fpga/
│   └── kv260/                     # [2.3] Kria KV260 Vivado 折叠综合脚本、约束、.dts 与 Bring-up
├── ppa/                           # [1.4 / 2.2] Yosys 完整 4T 配置 ASIC 综合脚本、PPA 预算与复盘台账
├── scripts/                       # 工程自动化工具链（SVG 审计、HTML 站渲染、工作流门禁、SSOT 生成）
└── archive/
    └── v0_legacy/                 # 历史 Phase-0 / v0 原型代码与旧文档只读归档
```

---

## 二、 文档站与日常门禁快速启动

本地一键渲染带左侧目录、KaTeX 公式、Mermaid 图表与术语悬停跳转的离线 HTML 技术文档站，并运行全部质量门禁：

```bash
# 1. 审计全站 SVG 架构图几何与防重叠门禁
python3 scripts/audit_svgs.py

# 2. 渲染全站 HTML 文档（含 docs/、arch/specs/、agents/，不渲染 archive/）
python3 scripts/render_docs_html.py --open

# 3. 执行工作流门禁（校验 RTL / 架构 / 编译器 / PPA 改动是否同步更新设计与验证）
python3 scripts/check_workflow.py
```

---

## 三、 核心文档入口速查

| 入口文档 | 定位与核心内容 |
| :--- | :--- |
| **[全仓设计文档总索引（含全部 Agent 详设）](docs/README.md)** | **唯一文档总入口**：一站式直达 6 大主干文档 + 全部独立席位模块级 LLD / MAS / 校准报告 |
| [0. 项目管理总规划](docs/project_plan.md) | 22 席团队分工、协议变更联动矩阵、Iter-0~3B 分阶段闭环路线、PM 复盘与双轨架构演进机制 |
| [1. 顶层架构设计](docs/architecture_rationale_4t_20t.md) | 架构 4 席（`1.1~1.4`）独立分析与结论，含 **表 5-1 芯片架构规格输出总表（→ 芯片设计输入）** |
| [2. 芯片与硬件总设计](docs/chip_design_master.md) | 芯片 3 类 9 席（`2.1~2.3`）分章框架：7 大子模块 MAS 骨架、SoC/Yosys PPA 综合与 20T 集群 |
| [ISA v1.0 完整规范](arch/specs/npu_isa_v1.md) | 64-bit 39 条正交指令逐位域编码、四层寄存器与 6-bit 分组 Shadow CSR |
| [3. 软件与编译器总设计](docs/software_design_master.md) | 软件 3 大块 5 席（`3.1~3.3`）：算子库、Coding-Ready 6-Pass 编译器与用户态 HAL 三后端 |
| [4. 全栈测试与验证总设计](docs/test_design_master.md) | 测试 4 席（`4.1~4.4`）：6 大开源组件选型、L1/L2/L3 用例矩阵与三端 Bit-Exact 验收 |
| [5. FPGA 仿真与上板指南](docs/fpga_bringup.md) | AMD Kria KV260 `PHYS_K0=2/4` 折叠实现、Vivado 时序收敛与 `LinuxUioBackend` 上板手册 |
| [团队角色工作手册索引](agents/README.md) | 15 份岗位级可执行 Playbook（职责边界 / 必读输入 / 标准工作流 / 输出模板 / 自检清单） |
| [附录：专业术语表](docs/glossary.md) | 全栈中英文术语、缩略语（含 `SSOT`、`TOPS`、`MFU`、`W4A8`、`ISG` 等）权威释义 |
