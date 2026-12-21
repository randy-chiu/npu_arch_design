# 端侧 NPU 仿真与 FPGA 上板指南 / Edge NPU Simulation & FPGA Bring-Up Guide

[TOC]

Status: **Stage 5 FPGA Bring-Up Master / 由芯片团队「FPGA 物理实现 & 上板 Agent（`2.3`）」独立负责维护**
Companion Masters: [0. 项目管理](project_plan.md) · [2. 芯片与硬件总设计](chip_design_master.md) · [4. 全栈测试总设计](test_design_master.md)
模块级详设入口：**[2.3 KV260 物理实现与硬件评估客户/FAE 上板手册（v1.5 物理门禁完备版：fpga/kv260/kv260_bringup_lld.md）](../fpga/kv260/kv260_bringup_lld.md)**

---

## 一、 总览：先仿真评估、后买板子上板 / Executive Overview

核心工程策略：**暂不急买 FPGA 开发板，先在 Mac 本地完成 95% 功能/性能仿真与开源综合资源门控，确认 16×16 阵列与缓存规模后再定型板卡并上板联调（Simulate & Synthesize First, Buy Board & Bring-Up Later）**。

对软件工程背景的开发者来说，过早买板子容易踩两个坑：一是还没量化片上存储与 DSP 消耗就买了资源偏小的板卡（如 ZYNQ-7020 扩 16×16 必爆 DSP/BRAM）；二是陷入繁琐的裸机 DDR 控制器和在线抓波形调试。采用下述 5 阶段节奏 + Zynq UltraScale+（Ubuntu/PYNQ）路线，可以把硬件验证体验拉近到“像调用本地加速卡一样写 Python 验证”。

### 五阶段开发与验证节奏 / Five-Phase Development Roadmap

**表 1-1：端侧 NPU 五阶段仿真与 FPGA 上板开发验证节奏**

| 阶段 / Phase | 核心目标 / Objective | 关键交付物 / Deliverables | 运行环境 | 放行门禁 / Exit Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: ISA 冻结与并行开发** | 冻结 64-bit `ISA v1.0` 契约，解耦硬件与编译器/模拟器并行开发 | `npu_isa_v1.md` → `npu_isa_v1.jsonc`、Golden Simulator、模块级 RTL 设计文档 | macOS (本地) | ISA 位域、同步事件与软硬件边界签字冻结 |
| **Phase 2: 本地 95% 仿真闭环** | 在 Mac 本地覆盖 95% 以上逻辑与周期级性能 Bug | `iverilog`/`verilator` 回归、`cocotb` + `pytest`（含 AXI 随机反压） | macOS (本地) | 算子单测与端到端 Block 与 Python Golden 逐位对齐 |
| **Phase 3: 开源综合与资源门控** | 在不依赖 Vivado 的前提下预估 LUT/FF/DSP/SRAM 并裁剪宽总线 | Yosys 综合面积报告、8×8 vs 16×16 资源预算表、板卡定型 | macOS (本地) | 估算资源处于安全水位（LUT ≤ 70%，DSP：`K0=2` ≤ 60% / `K0=4` ≤ 90%，RAM ≤ 75%） |
| **Phase 4: Vivado 综合出流** | 在 x86 环境完成目标芯片综合、布局布线、时序收敛与比特流打包 | `.bit.bin`、`.dtbo`、时序（WNS ≥ 0）/资源/CDC/Methodology/Power 签核报告 | x86 Linux / 云主机 | 目标主频无 Setup/Hold 违例，`synth_impl.tcl` 4 项物理硬断言全绿 |
| **Phase 5: FPGA 上板联调** | NPU 通过 AXI4-Lite + AXI4 Master 挂到 Zynq PS（Ubuntu + PYNQ）跑真模型 | PYNQ Overlay 驱动、实板吞吐/延迟与 Golden 一致性报告 | FPGA 开发板 | 实板推理结果与 Phase 2 仿真 100% 逐字节一致 |

---

## 二、 分述：软件背景防踩坑指南与板卡选型 / Pitfall Guide & Board Selection

### 2.1 软件工程师做芯片验证的 3 个关键防踩坑策略

1. **应对 macOS 不支持 AMD Vivado**：
   - AMD Vivado 仅支持 x86_64 Linux/Windows，不支持 Apple Silicon macOS。不要在 Mac 虚拟机里硬跑卡顿的 Vivado GUI。
   - **推荐双轨法**：95% 日常 RTL/仿真/面积初估留在 Mac 原生开源工具链（`verilator` + `yosys` + `cocotb`）；到 Phase 4 出 Bitstream 时，把 Vivado 工程脚本化（`.tcl`），通过 SSH 放到 x86 主机或按小时计费的云服务器跑批处理导出 `.bit`/`.hwh`。
2. **用 Zynq PS + AXI + PYNQ 替代手写 DDR 控制器与裸机驱动**：
   - 纯 FPGA 板卡最大的隐形时间黑洞是配置 MIG DDR 控制器和写裸机加载器。
   - NPU 顶层只需暴露两个标准接口：**AXI4-Lite Slave**（接配置/状态寄存器）和 **AXI4 Master**（让异步 DMA 直接读写 PS 侧 4GB DDR4）。ARM PS 端运行官方 [Ubuntu + Kria-PYNQ](https://xilinx.github.io/kria-apps-docs/ubuntu_support.html)，直接用 Python 分配连续物理内存、下发指令流、对比 PyTorch/NumPy Golden。
3. **上板前确保“仿真即板上”**：
   - **AXI 契约仿真**：在 Cocotb 中用 `cocotbext-axi` 模拟 PS 寄存器与 DDR，主动注入随机反压（`ARREADY`/`WREADY` 随机拉低）与读延迟，并外挂 `faxi` 协议检查器防挂死 KV260 PS 端口。
   - **统一用户态 HAL（3 级后端）**：将驱动抽象为用户态 `NpuHal`（`PVBackend`、`SimBackend` 与 `LinuxUioBackend`，通过 `/dev/uio0` + CMA + ARM Cache 刷洗对接 KV260 Ubuntu），上层推理代码零修改复用。
   - **参数化 `PHYS_K0` 折叠（零源码分叉）**：KV260 上保持 **L1（256–512 KB）与 `M0×N0 = 16×16` 100% 满血**，仅通过顶层参数 `parameter PHYS_K0 = 2`（Iter-1 冒烟）或 `4`（Iter-3A 终验）将阵列静态折叠为 `16×2×16` / `16×4×16`（MXU 硬件状态机自动时分复用），确保与仿真版共用同一份 RTL 源码和 `.npub` 二进制。
   - **RTL 可综合纪律**：消除未复位 `X` 态（开启 Verilator `--x-initial unique`）；大型片上 Buffer 按同步读写 BRAM/URAM 模板编写，严禁把几十 KB 数组误综合成触发器（FF）。

### 2.2 AMD Kria KV260 板级硬件架构与 PS–PL 地址空间边界

为了直观厘清「芯片里哪些是出厂固化的 ASIC 硬核、哪些是 Vivado 综合烧录进来的自研 NPU 逻辑门、Ubuntu 驱动如何与 NPU 通信」，下图给出 KV260 从离线构建到板上运行的完整硬件边界：

![图 2-1：AMD Kria KV260 板级硬件架构：固化 ASIC (PS) + 可编程 FPGA (PL) + Vivado 部署全链路](assets/kv260_board_soc_arch.svg)

关于 **PS–PL 地址空间边界**，核心结论有三条：
1. **控制面（MMIO 寄存器）必须落在 PS 预留的 PL 地址窗内**：XCK26 芯片出厂时，PS 侧 AXI 总线桥（`M_AXI_HPM0_FPD`）在 32 位低地址区默认预留了 `0xA000_0000 – 0xAFFF_FFFF`（**256 MB**），`M_AXI_HPM1_FPD` 另外预留了 `0xB000_0000 – 0xBFFF_FFFF`（**256 MB**），且 40 位高地址空间还提供数 GB 的扩展窗。本设计的 `Global CSU` 寄存器实际不足 **1 KB**，在 Vivado Address Editor 中按 64 KB 对齐分配 `0xA000_0000 – 0xA000_FFFF`，仅占单个 256 MB 窗口的 **0.025%**。
2. **数据面（DDR 访存）完全不受 256 MB 窗口限制**：NPU 的 `TMA` 作为 AXI4 Master 反向接入 PS 侧 `S_AXI_HP0_FPD` 从口，按 `CSU_EXT_BASE_0..7` 里由软件写入的 CMA 物理地址直接读写板载全部 **4 GB DDR4**（模型权重、激活张量与 `.npub` 指令流均走此高速通路）。
3. **动态加载与驱动认领闭环**：Vivado 离线产出的 `.bit.bin`（电路配置）与 `.dtbo`（设备树覆盖层，写明基址 `0xA000_0000`、大小 `64 KB`、`compatible = "generic-uio"` 及中断号）拷贝到 KV260 后，由 Ubuntu 上执行 `sudo xmutil loadapp` 一次性完成 PL 烧录与 `/dev/uio0` 设备节点挂载。

### 2.3 FPGA 开发板容量对比与爆容风险评估 / Board Comparison & Scaling Risk

**表 2-1：主流 FPGA 开发板片上资源与 16×16 阵列 / 端侧 LLM 适配对比**

| 开发板 / Board | 器件 / Device | 逻辑单元 (LUT) | DSP Slice | 片上 BRAM / URAM（有效字节 / 原厂 Mb） | 板载 DDR | 参考价格 | 扩 16×16 阵列与端侧 LLM 评估 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **[ZYNQ-7020 / PYNQ-Z2](https://www.amd.com/en/corporate/university-program/aup-boards/pynq-z2.html)** | XC7Z020 | 85K LC (53.2K LUT) | **220** | ~0.61 MB (4.9 Mb) BRAM / **0 URAM** | 512 MB DDR3 | \$129–\$185 (¥500–1200) | **高风险（不推荐）**：16×16 阵列直接爆 DSP；无 URAM 且 512 MB DDR3 难装端侧 LLM 权重 |
| **[AMD Kria KV260](https://www.amd.com/en/products/system-on-modules/kria/k26/kv260-vision-starter-kit.html)** | Zynq US+ XCK26 | 256K LC (~117K LUT) | **1,248** | **~2.95 MB** 原始 / ~2.56 MB 可用 (144 BRAM + 64 URAM, 23.6 Mb) | **4 GB 64-bit DDR4** | **\$249 MSRP** (约 ¥1,800–2,500) | **默认性价比首选**：1,248 DSP 与 64 URAM 轻松装下 `PHYS_K0=2/4` + 满血 L1；适合跑 **Qwen2.5-1.5B INT8** 与 **3B W4A8**（需自配 12V/3A 电源） |
| **[ALINX AXU5EV-E](https://www.alinx.com/public/upload/file/AXU5EV-E_User_Manual.pdf)** | Zynq US+ XCZU5EV | 256.2K LC (117.1K LUT) | **1,248** | **~2.95 MB** (5.1 Mb BRAM + 64 URAM) | PS 4 GB + **PL 1 GB DDR4** | 国内约 ¥3,500–4,500 | **国内现货备选**：同级芯片且多 1 GB PL 独立 DDR4，KV260 缺货时可直接平替 |
| **[Digilent Genesys ZU-5EV](https://digilent.com/shop/genesys-zu-zynq-ultrascale-mpsoc-development-board/)** | Zynq US+ XCZU5EV | 256K LC (~117K LUT) | **1,248** | **~2.95 MB** (144 BRAM + 64 URAM) | **PS 端 DDR4 SO-DIMM 槽**（标配 4 GB，可换 8/16 GB） | 约 \$1,995 | **内存可扩展备选**：同级芯片 + PS 端可换内存条（免 MIG），适合跑 **3B INT8 / 7B INT4** |
| **[AMD ZCU106](https://www.amd.com/en/products/adaptive-socs-and-fpgas/evaluation-boards/zcu106.html)** | Zynq US+ XCZU7EV | 504K LC (~230K LUT) | **1,728** | **~4.75 MB** (312 BRAM + **96 URAM**, 38 Mb) | **PS 端 DDR4 SO-DIMM 槽**（标配 4 GB，可换 16/32 GB）+ PL 2 GB | \$3,234 | **高预算旗舰**：PS 端大内存可扩展 + 96 URAM，支持满血阵列或双核 Cluster 扩展（优于无 URAM 的 ZCU102） |

> **注（片上存储名词与单位换算）**：**BRAM**（Block RAM，单块 36 Kb = 4.5 KB 含 ECC / 4 KB 有效）为小颗粒固化 SRAM，适合做 FIFO、指令队列与 ACC 累加器；**URAM**（UltraRAM，单块 288 Kb = 36 KB 含 ECC / 32 KB 有效）为 UltraScale+ 大颗粒固化 SRAM，专供 L1 256 KB 大容量 Scratchpad。FPGA 原厂手册习惯以 bit（小 `b`，即 `Mb`）标注容量，换算为字节需除以 8（`23.6 Mb ÷ 8 ≈ 2.95 MB`）。

---

## 三、 本机 Mac 工具链实测巡检结果与按需安装命令 / Local Mac Toolchain Audit

巡检时间：2026-12-03（本机环境：Apple Silicon `arm64`，macOS `27.0`）。

**表 3-1：本机 Mac 仿真与综合工具链巡检状态**

| 工具 / Tool | 用途 / Purpose | 当前状态 / Status | 路径与版本 / Path & Version |
| :--- | :--- | :--- | :--- |
| `brew` | macOS 包管理器 | **已安装** | `/opt/homebrew/bin/brew` (`Homebrew 6.0.6`) |
| `python3` | 编译器/模拟器/测试脚本 | **已安装** | `/opt/homebrew/bin/python3` (`Python 3.14.6`) 及系统 `3.9.6` |
| `iverilog` / `vvp` | 轻量 Verilog 仿真（现有 `make test` 使用） | 未安装 | — |
| `verilator` | Phase 2 高速周期仿真主力 | 未安装 | — |
| `yosys` | Phase 3 开源综合与资源预估 | 未安装 | — |
| `riscv-none-elf-gcc` | 现有 SoC C 固件编译 | 未安装 | — |
| `pytest` / `cocotb` / `numpy` | Python 自动化协同仿真与 Golden 比对 | 未安装 | — |

### 后续准备启动 Phase 2/3 时的按需安装命令（尚未执行）

```bash
# 1. 安装开源 Verilog 仿真与综合工具链
brew install icarus-verilog verilator yosys

# 2. （可选）安装波形查看器
brew install --cask surfer

# 3. 在项目独立虚拟环境中安装 Python 协同仿真套件
cd /Users/qiuqiu/Developer/npu_arch_design
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip pytest cocotb cocotbext-axi numpy
```

---

## 四、 `2.3 FPGA 物理实现与上板 Agent` 四段式收口与实测验收骨架

- **① 职责与目标**：负责在不分叉 RTL 源码与 `.npub` 二进制的前提下，完成 AMD Kria KV260 的参数化综合、布局布线、时序收敛（WNS ≥ 0）、Bitstream 打包及真实 Linux PS–PL 上板 Bring-up。
- **② 物理约束与关键风险**：macOS 不支持 Vivado（须脚本化 `.tcl` 上 x86 Linux 批处理）；KV260（1,248 DSP、117K LUT）放不下完整 2,048 MAC，且最易踩 ARM PS–PL Cache 不一致与 AXI 挂死坑。
- **③ 当前结论与基线**：选定 **AMD Kria KV260** + 官方 Ubuntu/UIO/CMA；死守 **L1（256–512 KB）与 `M0×N0 = 16×16` 不变**，仅用编译期参数 `PHYS_K0 = 2`（Iter-1 冒烟）/ `4`（Iter-3A 终验）硬件时分折叠阵列；上板前强制先过 `PV == Sim` 与 `xsim` 四态冒烟。
- **④ 下一步工作计划与实测验收台账（`待 2.3 按迭代填充`）**：

**表 4-1：AMD Kria KV260 分迭代物理综合与实板验收台账骨架（待 `2.3` 填充）**

| 迭代节点 | 折叠配置（`M0×K0×N0`） | 目标主频 / WNS | 实测资源（LUT / FF / DSP / BRAM / URAM） | CDC & `xsim` 审计 | 实板 Bit-Exact 验收（`LinuxUioBackend == PV`） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Iter-1` 首次上板冒烟** | `16×2×16`（`PHYS_K0=2`） | `100 MHz` / `待填充` | `待 Vivado 报告填充` | `待填充` | `待填充（MLP + UIO/CMA/IRQ/Cache 实测）` |
| **`Iter-3A` 全功能终验** | `16×4×16`（`PHYS_K0=4`） | `150–200 MHz` / `待填充` | `待 Vivado 报告填充` | `待填充` | `待填充（YOLOv8s + Qwen2.5-3B 实板推理）` |

--- 

## 五、 总结 / Summary

- 当前阶段优先推进 `Iter-0`（冻结 64-bit ISA v1.0）与本地 Mac 仿真/Yosys 综合闭环；
- 在 **`Iter-1` 末尾** 安排首次 **AMD Kria KV260** `100 MHz`（`PHYS_K0=2`）极简上板冒烟，提前扫清 Vivado 综合、UIO/CMA/Cache 与板级通信风险；并在 **`Iter-3A`** 完成 `150–200 MHz`（`PHYS_K0=4`）双模态全栈 Bit-Exact 实板验收。
