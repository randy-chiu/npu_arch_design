# Edge-AI NPU: Open Full-Stack Silicon, Static ONNX Compiler & Verification (`4 TOPS → 20 TOPS`)

[![Live White-Box Docs](https://img.shields.io/badge/Live_Docs-GitHub_Pages_(64_Docs_·_87_SVGs)-0284C7?logo=readthedocs&logoColor=white)](https://randy-chiu.github.io/npu_arch_design/)
[![Docs & Static Gates](https://github.com/randy-chiu/npu_arch_design/actions/workflows/pages.yml/badge.svg)](https://github.com/randy-chiu/npu_arch_design/actions/workflows/pages.yml)
[![Tests](https://img.shields.io/badge/Tests-368%2F368_PASS_(0_Skip)-16A34A)](#12-命令行编译反汇编离线全仓回归与文档站浏览)
[![4T Yosys PPA](https://img.shields.io/badge/4T_Yosys_PPA-1%2C760.5_kGE_·_301_KB_SRAM_·_0_Latch-4F46E5)](docs/chip_design_master.md)
[![Zero Commercial EDA](https://img.shields.io/badge/EDA-Zero_Commercial_(Verilator_%2B_Yosys)-0F172A)](#1-30-秒本地开玩真实照片--零商业-eda)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**简体中文** | **[English](README_EN.md)** · **[在线交互式白盒文档站 (GitHub Pages)](https://randy-chiu.github.io/npu_arch_design/)**

**从零开源的现代端侧 NPU 全栈芯片工程：原生可综合 SystemVerilog RTL · 静态零死锁 ONNX 编译器 · C11 运行时 · 真模型本地交互体验工坊**

> **一句话看亮点（`Iter-2A` 视觉全栈已闭环）**：无需购买 FPGA 开发板或商业 EDA 许可，clone 仓库后 2 条命令即可在浏览器拖入任意真实照片，走完 **4 个真实官方预训练视觉模型（`YOLOv8n-320` / `ResNet-18-224` / `YOLOv8s-320` / `YOLOv8n-640` `.onnx`）→ `npuc` 静态零死锁编译 `.npub`（单 NPU 子图、0 中途 CPU 回退）→ C11 Runtime → 0-ULP 仿真执行**，实时查看 **5 管道 CA 瓶颈分解与跨模型实测对比表**，并一键触发 **真实 Verilator RTL（`PHYS_K0=8` ASIC & `PHYS_K0=2` FPGA 双折叠）逐字节 `0-ULP` 验真**。
>
> **English Summary** — An end-to-end, zero-commercial-EDA open-source Edge-AI NPU stack (**`96,516 LOC`** across **SystemVerilog**, **Python 3**, and **C11/C++17**; **[Read English README →](README_EN.md)** · **[Browse Interactive Docs →](https://randy-chiu.github.io/npu_arch_design/)**). Compiles 4 real pretrained vision ONNX models (**`YOLOv8n-320`**, **`ResNet-18-224`**, **`YOLOv8s-320`**, **`YOLOv8n-640`**) into a single pure-NPU 64-bit ISA binary (`.npub`) with static vector-clock deadlock proof, runs bit-exact (`0-ULP`) inference via a C11 HAL Runtime (`YOLOv8n Cos = 0.9994–0.9997`, `5/5` detections matching FP32), passes **368/368** automated tests (`0 FAIL / 0 SKIP`), and synthesizes a full 4-TOPS core in Yosys at **`~1,760.5 kGE` (`301 KB` SRAM macros, `0` latches, all 9 modules `ltp ≤ 120`)** with **`0.56%`** mean Cycle-Accurate (`CA`) error vs. RTL.

![Edge-AI NPU Phase 2A 交互式视觉体验工坊：真实 YOLOv8n 检测框对照 + 4T 遥测 + Verilator RTL 0-ULP 验真](docs/assets/vision_demo_hero.png)

| 核心实测指标（`Iter-2A` 闭环基线） | 实测数据与验证状态（本地 `run_all_tests.py` 100% 可复现） |
| :--- | :--- |
| **真模型端到端实战（`apps/vision_demo/`）** | 4 个真实官方模型全量跑通：`YOLOv8n (320 / 640)` 全 152 层 `0-ULP`（`bus.jpg` `Cos 0.9994`、`5/5` 框全吻合 FP32；`zidane.jpg` `Cos 0.9997 / 31.5 dB`）、`YOLOv8s (320×320)`（`Cos 0.99943`、`4/4` 框全吻合）、`ResNet-18 (224×224)` Top-5 `5/5` 全吻合；均为 **1 个单 NPU 子图、0 中途 CPU 回退** |
| **指令集与跨档位零重编通用** | `64-bit` 定长 **39 条正交 `ISA v1.0`**（当前 `24` 条活性，含 `Im2Col / Resize / 4 KB LUT_SRAM / PPU FP16`）· 同一份 `.npub` 零修改跨 `GEN1_4T (K0=8)` 与 `KV260 FPGA (K0=2/4)` 硬件自动时分折叠（**`0-ULP` 逐字节一致**） |
| **4T 完整 Yosys ASIC 综合 PPA** | 逻辑面积 **`~1,760.5 kGE`**（占 `2,535 kGE` 预算 **69.4%**，为 2B LLM 留出 `774.5 kGE`）· **`36 × $mem_v2 = 301 KB`** 精确闭合 · **`0 $_DLATCH`** · 全片 9/9 模块逻辑深度 **`ltp ≤ 120`** |
| **端到端加速与周期模型校准** | `OPT-I2-01..06` 四引擎全流水化 + `4 KB` 斜交 SRAM `IBUF_A` 使 2 层 MLP 提速 **`3.32×`**；22 点真实 Verilator RTL 周期校准 **`MAE = 0.56% / Max = 4.08%`**（15/22 点 `0.00%`）；单层 GEMM / `1×1` 热点 4T `MFU 58.1%–72.9%`（真实整网 CNN 当前 `5.2%–9.3%`，已由 CA 精准归因于 `Im2Col` 碎读延迟墙并列为 Track B `ADR-001` 首要优化项） |
| **自动算子寻优与全仓回归门禁** | `eval_kernel.py` + `TacticCostCache` + `npuc --cost-cache` 实测真 RTL 提速 **`~16%`**（`SPPF` 提速 `3.87×`）· 全仓 **`368 / 368` 自动化测试 PASS**（`348 pytest + 12 C++ ASan/UBSan + 8 Verilator L1/KV260/CDC/X-Prop UT`，`0 FAIL / 0 SKIP`） |
| **代码规模与白盒文档资产** | **176 个源码/验证文件 · `96,516` 有效 LOC** · **64+ 篇第一性原理白盒设计文档 · 87 张几何防遮挡审计 SVG**（支持 [GitHub Pages 在线直览](https://randy-chiu.github.io/npu_arch_design/) 与本地 HTML 交互浏览） |

---

## 1. 30 秒本地开玩（真实照片 + 零商业 EDA）

只要本机有 `Python 3.10+`、`numpy`、C/C++17 编译器（Clang/GCC）和开源 `Verilator`（可选 `Yosys` 做 ASIC 综合），clone 后即可立即体验：

### 1.1 启动交互式 NPU 视觉工坊（拖入任意照片看真 NPU 检测框）

```bash
# 1. 首次运行自动拉取官方预训练 ONNX (ResNet-18 / YOLOv8n / YOLOv8s) 与样例图至本地缓存 build/vision_demo_models/
#    （大权重与样例图不进入 Git 仓库，仅首次下载一次，后续秒命中本地缓存与 .npub 编译缓存）
python3 apps/vision_demo/fetch_models.py

# 2. 启动零依赖本地 Web App（打开浏览器访问 http://127.0.0.1:8765，支持拖拽任意 JPG/PNG/WebP 照片）
python3 apps/vision_demo/server.py --port 8765
```

在页面里您可以直接拖拽本地任意照片运行 **`YOLOv8n` 目标检测** 或 **`ResNet-18` 图像分类**，左右并排核对 **NPU INT8/FP16 vs. CPU FP32** 输出，还能点击页面上的 **「一键真 Verilator RTL (K0=8/2) 0-ULP 验真」** 按钮现场跑真实 SystemVerilog 仿真。

### 1.2 命令行编译、反汇编、离线全仓回归与文档站浏览

除了浏览器端交互体验外，开发者还可以通过命令行直接调用 `npuc` 静态编译器、检查 `.npub` 二进制包结构并运行零联网全仓自动化回归。首次使用可执行 `--help` 查看全部可用参数与量化开关，下述四条命令分别覆盖编译反汇编、全仓 368 项离线验收与离线 HTML 文档站构建：

```bash
# 0. 查看编译器 CLI 完整子命令与量化参数说明
PYTHONPATH=. python3 -m sw.compiler.cli --help

# 1. 编译真实 ONNX -> 经向量时钟静态零死锁证明生成 .npub 二进制，并检验 128B Header / 反汇编 64-bit ISA
PYTHONPATH=. python3 -m sw.compiler.cli compile verif/e2e/fixtures/mlp2_16x64x64_res.onnx -o build/mlp2_gen1.npub --sku GEN1_4T
PYTHONPATH=. python3 -m sw.compiler.cli inspect build/mlp2_gen1.npub
PYTHONPATH=. python3 -m sw.compiler.cli disasm build/mlp2_gen1.npub

# 2. 一键运行全仓 368 项离线自动化回归（0 联网依赖：SVG/HTML/工作流/Yosys 深度/C++ Runtime/Verilator RTL/348 pytest）
python3 scripts/run_all_tests.py

# 3. 本地构建并打开 64 篇交互式离线架构文档站（双维目录、KaTeX 公式、87 张矢量图与术语悬停释义）
python3 scripts/render_docs_html.py --open
```

---

## 2. 项目定位与现有开源硬件加速器对比

如果想从电路级学习一颗 CPU 或简单 GPU，社区已有 `tiny-gpu` 和大量 RISC-V 核心；但到了 **现代端侧 AI NPU** 领域，现有开源项目存在明显断层：

- **教学型微型核心**（`tiny-gpu`、各类 `tiny-npu`）：代码简短易读，但普遍假设理想单块 SRAM 或顺序状态机，跳过了工业 NPU 真正棘手的**单口 6T SRAM 多子体冲突交织、5 管道无记分牌异步事件同步、静态死锁形式化证明、非对齐 AXI 4KB 拆包两阶段排空**以及 **FPGA→ASIC 跨档位 PPA 收敛**。
- **传统工业/学术大型加速器**（NVIDIA `NVDLA`、UCB `Gemmini`、Apache `TVM-VTA`）：`NVDLA` 停留在 2018–2021 固定卷积管线时代；`Gemmini` 深度绑定 `Chisel / Scala / Chipyard / Rocket-Chip` 生态，难以作为独立原生 SystemVerilog + 轻量静态编译器白盒教材直接研读和改造。

本项目尝试填补这一空白：**用原生可读可综合 SystemVerilog + Python 3 + C11/C++17，从第一性原理打通并透明记录“算法特征 → 微架构位宽与队列推导 → 64-bit ISA → 三段式静态编译器 → 可插拔算子自动寻优 → C11 运行时 → Verilator RTL 与真模型体验”的每一环。**

| 对比维度 | NVIDIA NVDLA | UCB Gemmini | 教学型 Tiny-GPU / NPU | **本项目 (Edge-AI NPU)** |
| :--- | :--- | :--- | :--- | :--- |
| **目标负载代际** | 传统 CNN 固定管线（已停更） | 矩阵/CNN 研究（依赖 RISC-V） | 极简算子或单层原型 | **真实 CNN (`YOLOv8 / ResNet-18`) + 演进中的 W4A8 LLM (`Qwen2.5`)** |
| **硬件实现语言** | Verilog + Perl 宏脚本 | Chisel / Scala（耦合 Chipyard） | 精简 Verilog / SV | **原生可读可综合 SystemVerilog**（`.jsonc` SSOT 自动派生 `.svh / .h / .py`） |
| **核内控制与并发** | Host 逐层写 Ping-Pong 寄存器 | RISC-V RoCC 紧耦合派发 | 顺序 FSM 或全局阻塞 | **`1× Global CSU` + 无核内标量 CPU**（4 级循环 + `@AGU pp_xor` + 5 管道 16 槽事件并发） |
| **编译器与安全证明** | 早期封闭 C++ 栈 | C 宏模板 / 实验性 MLIR | 简单线性分配或手写汇编 | **解耦三段式静态编译器 `npuc`**（Joint DP + **向量时钟离线零死锁证明** + 自动寻优缓存） |
| **跨硬件二进制兼容** | 换配置需重编软件 | 绑定阵列生成参数 | 单一固定尺寸 | **`.npub` 零重编跨 SKU 通用**（硬件按 `PHYS_K0=8/4/2` 自动时分折叠，`0-ULP` 一致） |
| **文档与实战透明度** | 接口手册为主，缺推导 | 论文 + 使用手册 | 入门图文 | **64+ 篇第一性原理白盒文档 + 87 张审计 SVG + 真模型可玩 Web App + 38 项真实缺陷复盘** |

![4T 到 20T 可扩展端侧 NPU 顶层架构与多核演进全景](docs/assets/npu_4t_20t_cluster_arch.svg)

---

## 3. 核心架构与技术亮点

### 3.1 去核内标量 CPU 的 5 管道异步微架构与 `301 KB` 精确存储闭环

端侧 NPU 若每核塞入一颗标量 CPU + I-Cache，在 4T→20T 扩展时会带来高昂控制面积与多核验证负担。本项目采用 **`1× Global CSU` + 核内轻量 `Core Frontend`**（`4 KB InstBuf` + 4 级零气泡 `HW_LOOP` + 8 槽 `@AGU pp_xor` + `5×8` 按值快照 FIFO + `16×4b` 事件计分板），驱动 `TMA_LD / TMA_ST / MXU / PPU / VEC` 五条全流水异步引擎并行：

- **片上 `301 KB` 全部落盘为 `36 × $mem_v2` 同步宏（0 Latch、0 FF 退化）**：`256 KB` 4-BG×4-SubBank 统一 L1 + `32 KB` 双体 ACC + `4 KB` 8-Bank 斜交 `IBUF_A`（净省 `~102 kGE`）+ `4 KB` 8-Bank `LUT_SRAM`（0-ULP `SiLU` 与任意非线性激活，带 8-Lane 写监听缓存）+ `4 KB InstBuf` + `1 KB RF`；
- **视觉 CNN 全 NPU 硬件通路**：零除法器 `TMA_LOAD_IM2COL`（支持 Conv2D / DWConv / MaxPool 与 0-AXI 越界填充）、`TMA_RESIZE`（与 `TMA_ST` 共享 `Port M1`，保持 `l1_xbar` 9 端口 `ltp=79` 零变动）、Option A 融合 `PPU`（`Stage 4 Act → Stage 5 ResAdd`、`UINT8` 与 `FP16 0x8` 直出）。

![单条 MXU_GEMM 进核执行全景：A/B 不对称切分与核内多端口并发流水](docs/assets/compiler_gemm_pipeline_slicing.svg)

### 3.2 解耦静态编译器 `npuc`、向量时钟证明与自动算子寻优底座

`sw/compiler/` 与 `sw/kernels/` 通过类比 `GCC/ld ↔ libc` 的 **5 项白盒契约（`op_contract.py`）** 彻底解耦：新增或 AI 搜索生成任何 Tier-2 高性能微核策略，对编译器全局调度主干的改动为零。

- **真整网秒级编译与形式化零死锁**：Joint DP 跨层驻留、交错级联组原子 DDR Arena 生命周期着色、`O(5M)` 五管道向量时钟 16 槽干涉图着色（真实 147K 指令 `YOLOv8n` 编译仅 **`~5–8s`**、0 Star Barrier），并由 `static_gate.py` 静态证明零死锁、零 RAW/WAR/WAW 竞态与零越界；
- **可插拔自动算子寻优闭环（`OPT-EVAL-AI-LOOP`）**：通过 `scripts/eval_kernel.py`（支持 `--tactic-module` 沙盒锦标赛与 7 类瓶颈诊断提示）实测淘汰并写入原子防投毒的 `TacticCostCache`，经 `npuc compile --cost-cache` 反馈全局调度器（真 RTL E2E 实测提速 `~16%`，`SPPF 5×5` 提速 `3.87×`）。

![编译器三段管线与两档算子策略库白盒契约解耦架构](docs/assets/compiler_kernel_arch_link.svg)

### 3.3 人类总架构师 + 20 席 AI Agent 的透明工程治理实践

除了 NPU 软硬件本身，本仓库也是一份完全开放的**复杂系统人机协同工程样本**：全仓按 **20 个物理隔离席位**（`0.1 PM` + 架构 `1.1–1.4` + 芯片 `2.1a-c/2.2/2.3` + 软件 `3.1/3.2a-c/3.3` + 独立盲测 `4.1–4.4` + 独立只读红队 `5.1`）与 **6 大领域 Skill（`.agents/skills/`）** 协同演进，严格执行：
1. **设计文档为因、代码为果**：全仓四波次正向推进，编码前先通过零语境第一性原理冷读与 `5.1` 红队 Step 0 零源码盲读；
2. **三道独立防线 + 机械门禁**：全席位只读 Code Review → PM 自动化门禁 → `5.1` 独立对抗终审；
3. **如实归档每轮复盘**：在 [工程历史复盘档案（docs/engineering_ledger.md）](docs/engineering_ledger.md) 中完整公开了 `Iter-1`（24 项）与 `Iter-2A`（14 项含真模型实战挖出的隐蔽缺陷与 MFU 归因）的根因分析、代码量演进与规则进化轨迹。

---

## 4. 演进路线图与当前完成度

下图与汇总表如实区分已闭环可本地复现的能力与后续排期，其中 `Iter-2A` 全栈（深流水 + 视觉 CNN + 自动寻优 + 交互 App）已闭环，下一阶段为 **`Iter-2B`（`Qwen2.5-0.5B → 3B` W4A8 Transformer + 本地对话 Demo App）**。

![Edge-AI NPU 四团队协同与分阶段闭环甘特图](docs/assets/npu_project_roadmap_gantt.svg)

| 迭代阶段 | 当前状态 | 已验证能力 / 下一阶段重点 |
| :--- | :---: | :--- |
| **`Iter-1` 全栈仿真基线 (`G2-Sim`)** | **已闭环 (`232/232 PASS`)** | 39 条 `ISA v1.0` SSOT 冻结；3 级 `mac_pe` RTL；真磁盘 `.onnx → npuc → C11 Runtime → PV == RTL (K0=8/2)` `0-ULP` |
| **`Iter-2A` 深流水 + 视觉 CNN + 寻优 + App** | **已闭环 (`368/368 PASS`)** | `OPT-I2-01..06` 四引擎全流水化（`3.32×` 提速）；24 条视觉 ISA + `4 KB LUT_SRAM`（`1,760.5 kGE / 301 KB / 9/9 ltp≤120 / 0 Latch`）；CA 校准 `0.56%`；**4 款真视觉模型本地 Web App + 5 管道瓶颈分析 + 一键 Verilator RTL `0-ULP`** |
| **`Iter-2B` 端侧 LLM (`Qwen2.5-0.5B → 3B`)** | **下一活跃阶段** | 激活 Gen-1 全量 35 条 ISA（随路 `W4A8`、`FP16/BF16`、多项式 `SFU`、`ACC_RESCALE` FlashAttention-2、`KV_APPEND`）+ **本地交互对话 LLM Demo App** |
| **Kria KV260 实板 (`G2-Board`) & `Gen-2 20T`** | **硬件壳已备妥 · 排期演进** | KV260 `PHYS_K0=2/4` 实体板卡上板验机；4 核同构集群 + Shared L2 (2–4 MB) + Broadcast NoC (`TP4/DP4`) |

---

## 5. 目录结构与核心白盒文档导航

所有受管源码与测试文件顶部均带有 `Design-Doc / Sections` 反向溯源头注释，点击下表即可直达对应白盒设计文档（或执行 `python3 scripts/render_docs_html.py --open` 浏览交互 HTML 文档站）。

```text
npu_arch_design/
├── apps/vision_demo/              # Phase 2A 可交互视觉 Web App（真实 YOLOv8n / ResNet-18 + 一键真 RTL 0-ULP）
├── arch/                          # 硬件与 ISA 单一真源（.jsonc）及 64-bit ISA v1.0 规范
├── rtl/                           # 原生可综合 SystemVerilog RTL（CSU / Frontend / TMA / 16-Bank L1 / MXU / PPU / VEC / LUT_SRAM）
├── sw/                            # 完整软件栈（cost primitives / kernels 算子库 / compiler 三段式 npuc / C11 Runtime & HAL）
├── verif/                         # 物理隔离独立验证（Bit-Exact PV / CA Model / Verilator L1 & ISG / Kernel, Compiler & E2E QA）
├── fpga/kv260/ & ppa/             # AMD Kria KV260 Vivado 工程脚本与 Yosys 4T ASIC 综合面积/深度报告
├── docs/                          # 64+ 篇第一性原理分层白盒文档、项目管理看板、复盘档案与 87 张审计 SVG
├── AGENTS.md · .agents/ · agents/ # 多 Agent 工程宪章、6 大领域 Skill 与 18 份岗位级角色手册
└── scripts/                       # 一键 368 项回归、微核自动评测 eval_kernel.py、SVG 审计、HTML 渲染与工作流门禁
```

| 推荐阅读路径 | 核心内容 |
| :--- | :--- |
| **[Phase 2A 视觉体验 App 说明 (`apps/vision_demo/README.md`)](apps/vision_demo/README.md)** | 真实 `YOLOv8n / ResNet-18` 全栈数据流、模型档位与本地一键启动说明 |
| **[全仓设计文档总索引 (`docs/README.md`)](docs/README.md)** | 一站式导航全部 L1 总设、L2 子系统契约与 L3 编码级详设 |
| **[顶层架构总览 (`4T → 20T`)](docs/architecture_rationale_4t_20t.md)** · **[核心微架构详设](docs/microarchitecture_core_detail.md)** | 7 大 NPU 竞品拆解、Roofline 推导、核内引擎逐拍走查与第 5 章跨迭代演进轨迹 |
| **[64-bit ISA v1.0 规范](arch/specs/npu_isa_v1.md)** · **[芯片硬件总设](docs/chip_design_master.md)** | 39 条指令逐比特编码、301 KB SRAM 闭合与 4T Yosys `1,760.5 kGE` PPA 详账 |
| **[软件与编译器总设](docs/software_design_master.md)** · **[编译器 `npuc` 总览](sw/compiler/docs/3.2_compiler_overview_lld.md)** | 5 项白盒契约解耦、A/B 切分与 L1 子体交织、自动寻优缓存与 `npuc` CLI 手册 |
| **[全栈测试总设](docs/test_design_master.md)** · **[工程复盘档案 (`Iter-1 & Iter-2A`)](docs/engineering_ledger.md)** | 五维正交第一性原理验证、96.5K LOC 统计与 38 项真实缺陷五维复盘 |
