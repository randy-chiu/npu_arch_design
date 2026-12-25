# Edge-AI NPU 全栈架构与芯片工程仓（Gen-1 4T → Gen-2 20T）

本仓库面向端侧多模态 AI 推理（视觉 CNN/ViT + 3B–10B W4A8 LLM），覆盖 **项目管理 → 顶层架构与 ISA v1.0 → 芯片 RTL 与 ASIC/FPGA 实现 → 算子/编译器/Host Runtime 软件栈 → L1/L2/L3 全栈验证与 PPA 闭环** 的完整自研工程体系。

> **核心硬件形态**：`1× Global CSU`（唯一片级总控桥梁）+ `1×~4× NPU Core`（无核内 SU 标量微核、5 管道显式异步、`M0×K0×N0 = 16×8×16`、统一多 Bank L1 + 双 Bank ACC、64-bit 39 条正交 `ISA v1.0`）。Gen-1（4T 单核 @ 1.0 GHz）与 Gen-2（20T 四核 @ 1.25 GHz + Shared L2/NoC）100% 复用单核 RTL 与指令集；AMD Kria KV260 上板通过顶层编译期参数 `PHYS_K0=2/4` 静态折叠实现，`.npub` 二进制零修改通用。

---

## 一、 全仓代码与文档目录设计

仓库按 **20 个物理执行席位（Iter-2B 起扩至 21 席：1 名 PM + 4 大业务团队 18 席 + 1 名独立红队）、18 份角色工作手册、6 大仓库级 Skill** 的清晰物理边界划分（日常支持 `1.1+1.2+1.3` 架构契约联席与 `3.2b+3.2c` 编译器后端合署）：

```text
npu_arch_design/
├── AGENTS.md                      # 仓库级 AI Agent 统一入口与七条全局工作原则（v3.7）
├── README.md                      # 本文件：项目总览与全仓目录导航
├── .agents/skills/                # 6 大仓库级全生命周期领域 Skill（唯一细则真源）
├── agents/                        # 18 份角色工作手册（Role Playbooks）
│   ├── README.md                  # 全员角色手册索引
│   ├── pm/                        # 0.1 项目经理
│   ├── arch/                      # 1.1 算法 / 1.2 微架构&ISA / 1.3 软件架构 / 1.4 PPA 守护者
│   ├── chip/                      # 2.1(a/b/c) 核内 RTL / 2.2 SoC&ASIC PPA / 2.3 FPGA 上板
│   ├── sw/                        # 3.1 算子库 / 3.2a/b/c 编译器 / 3.3 Host Runtime&驱动
│   ├── qa/                        # 4.1 HW DV / 4.2 Kernel QA / 4.3 Compiler QA / 4.4 Sys&E2E QA
│   └── red_team/                  # 5.1 独立对抗审查 Agent
├── arch/                          # 架构单一真源（SSOT）与正式规范
│   ├── configs/                   # [1.2] 冻结 npu_isa_v1.jsonc / npu_sku_params.jsonc
│   └── specs/                     # [1.2 / 1.1] ISA v1.0 完整规范（npu_isa_v1.md）
├── docs/                          # L1 顶层总纲、动态计划、历史台账、术语表与白底 SVG 资产
│   ├── README.md                  # 全仓设计文档总索引（唯一文档总入口）
│   ├── project_plan.md            # 0. 项目管理活看板（路线图、门禁、联席机制与 Open Backlog）
│   ├── engineering_ledger.md      # 0.1 工程历史战报、问题复盘、LOC 与覆盖率实测台账
│   ├── architecture_rationale_4t_20t.md  # 1. 架构总览（维度一：系统与微架构 + 维度二路由）
│   ├── microarchitecture_core_detail.md  # 1. 微架构详设（维度一：控制/存储/计算白盒）
│   ├── algo_to_arch_optimization.md      # 1.1 算法负载与架构优化（维度二）
│   ├── chip_parameterized_spec.md        # 1.2 芯片参数化规格与队列推导（维度二）
│   ├── chip_design_master.md      # 2. 芯片与硬件总设计
│   ├── software_design_master.md  # 3. 软件与编译器总设计
│   ├── test_design_master.md      # 4. 全栈测试与验证总设计
│   ├── fpga_bringup.md            # 5. FPGA 仿真与上板指南（Kria KV260）
│   ├── glossary.md                # 附录：专业术语表（HTML 全站自动悬停释义与跳转）
│   └── assets/                    # 全站白底矢量 SVG 架构图（过 audit_svgs.py 几何审计）
├── rtl/                           # 芯片团队可综合 SystemVerilog RTL（7 核内模块 + soc_top）
├── sw/                            # 软件团队全栈代码（common / kernels / compiler / runtime）
├── verif/                         # 独立盲测验证与 CA 建模（pv_model / ca_model / ut / core_isg / kernel_qa / compiler_qa / e2e）
├── fpga/kv260/                    # [2.3] Kria KV260 Vivado 折叠综合脚本、约束、.dtsi 与 Bring-up
├── ppa/                           # [1.4 / 2.2] Yosys 完整 4T 配置 ASIC 综合脚本与 PPA/LTP 报告
├── scripts/                       # 工程自动化工具链（一键全仓回归、SVG 审计、HTML 渲染、工作流门禁、SSOT 生成）
└── archive/v0_legacy/             # 历史 Phase-0 / v0 原型代码与旧文档只读归档
```

---

## 二、 文档站与一键全仓回归快速启动

本仓验证底座采用**纯 C++17 Verilator Harness（`npu_sim_bridge.cpp`）+ 内联 8 规则 `Axi4ProtocolChecker` + 零外部环境耦合的 Python `unittest`**（单文件可通过 `PYTHONPATH=. python3 <path/to/test.py>` 直跑，全仓回归自动调度 `.venv` 与 C++/RTL 套件），零商业 EDA License 依赖：

```bash
# 1. 一键全仓回归（门禁检查 + Host C/C++ Runtime 单测 + Verilator L1/KV260 + 全仓测试套件）
python3 scripts/run_all_tests.py

# 2. 审计全站白底 SVG 几何防遮挡/防重叠门禁
python3 scripts/audit_svgs.py

# 3. 渲染全站离线 HTML 文档（含双维度左侧目录、KaTeX 公式、Mermaid 图表与术语悬停跳转）
python3 scripts/render_docs_html.py --open

# 4. 全量工作流、源码头溯源、TC-ID 映射与相对链接校验
python3 scripts/check_workflow.py --all-llds --check-headers --check-tc-tables
```

---

## 三、 核心文档入口速查

| 入口文档 | 定位与核心内容 |
| :--- | :--- |
| **[全仓设计文档总索引](docs/README.md)** | **唯一文档总入口**：一站式直达全部 L1 总设、L2 总览、L3 模块详设与历史台账 |
| [0. 项目管理活看板](docs/project_plan.md) · [工程历史台账](docs/engineering_ledger.md) | 20 席编制与合署机制、HW→SW 爆炸半径表、双阶门禁与活跃迭代；历史战报/LOC/覆盖率/复盘归档 |
| [1. 顶层架构设计](docs/architecture_rationale_4t_20t.md) | 维度一（架构总览 + 微架构详设）与维度二（`1.1` 算法优化 / `1.2` 参数规格 / `1.3` ISA / `1.4` CA Model） |
| [2. 芯片与硬件总设计](docs/chip_design_master.md) | 物理可实现性规范、7 模块边界、4T Yosys PPA 与 L2/L3 子文档索引 |
| [ISA v1.0 完整规范](arch/specs/npu_isa_v1.md) | 64-bit 39 条正交指令逐位域编码、四层寄存器与 6-bit 分组 Shadow CSR |
| [3. 软件与编译器总设计](docs/software_design_master.md) | `3.1 OpFamily/TacticPool` ↔ `3.2a/b/c 编译器` ↔ `3.3 8 原语 NpuHal` 顶层设计与子文档导航 |
| [4. 全栈测试与验证总设计](docs/test_design_master.md) | 三层验证金字塔、四方独立真值体系、`G3-RTL / G3-Tapeout` 门禁与全仓测试导航 |
| [5. FPGA 仿真与上板指南](docs/fpga_bringup.md) | AMD Kria KV260 物理预算（4 GB DDR4 CMA / `1.6–6.4 GB/s` 带宽）、`PHYS_K0=2/4` 折叠与上板路由 |
| [团队角色工作手册索引](agents/README.md) | 18 份岗位级可执行 Playbook（20 席编制 · 6 大领域 Skill） |
| [附录：专业术语表](docs/glossary.md) | 全栈中英文术语、缩略语权威释义与 HTML 自动悬停锚点 |
