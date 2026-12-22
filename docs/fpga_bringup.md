# 5. FPGA 仿真与上板指南（AMD Kria KV260）

[TOC]

Status: **L1 FPGA Bring-Up Master / 芯片团队 `2.3` 维护**
Scope: 全目标统一覆盖 `KV260_ITER1_K2`（`PHYS_K0=2 @ 100 MHz`，`G2-Board` 冒烟）与 `KV260_ITER3A_K4`（`PHYS_K0=4 @ 200 MHz`，`G4` 终验）；模块级完整工程脚本、Vivado Tcl/XDC 约束、设备树与客户/FAE 排障手册见 **[5.1 KV260 上板详设与客户/FAE 手册](../fpga/kv260/kv260_bringup_lld.md)**。
Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [2. 芯片设计](chip_design_master.md) · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · **5. FPGA 上板（本页）** · [附录：术语表](glossary.md)

---

## 1. 先仿真后上板总体策略与工具链分工

核心策略：**“本地开源全仿真闭环（`G2-Sim`）→ 云端/x86 Vivado 批处理出流 → KV260 实板核销（`G2-Board / G4`）”**。同一份可综合 SystemVerilog 源码零分叉覆盖 4T ASIC 与 KV260 FPGA：保持 **L1（`256 KB`）与 `M0×N0 = 16×16` 完整规格不变**，仅通过顶层静态参数 `PHYS_K0 ∈ {2, 4}` 沿 K 维时分折叠，使同一份 `.npub` 二进制在仿真与实板上逐字节 0-ULP 通用。

**表 1-1：Mac 本地仿真综合 vs. x86 Vivado 综合 vs. KV260 实板分工与门禁**

| 阶段 | 运行环境 | 真实工具链与验证底座 | 核心产物与准出门禁 |
| :--- | :--- | :--- | :--- |
| **本地仿真与综合闭环（`G2-Sim` · 已达成）** | Apple Silicon macOS / Linux | `Verilator`（纯 C++17 Harness `npu_sim_bridge.cpp` + 内联 8 规则 `Axi4ProtocolChecker`）+ `Yosys` + Python 3 标准库 `unittest` | `python3 scripts/run_all_tests.py` **232/232 PASS**、`0 $_DLATCH`、`0 Replacing memory`、`K0=8/2` 0-ULP、`npu_kv260_top` 顶层壳连线冒烟通过 |
| **Vivado 综合与比特流出流（Phase 4）** | x86_64 Linux 主机 / 云主机 | Vivado ML Standard（免费支持 `XCK26`）+ `fpga/kv260/synth_impl.tcl` + `kv260_iter1.xdc` + `xsim` 四态抽查 | `.bit.bin` + `.dtbo`；`WNS ≥ 0 / TNS = 0`；4 项硬断言全绿（DSP 匹配 `K0=2 ≥ 512 / K0=4 ≥ 1,024`、`0` `register not absorbed`、`0` BRAM/URAM 退化 FF、`report_cdc` 0 严重告警） |
| **KV260 实板核销（`G2-Board` / `G4`）** | AMD Kria KV260（Ubuntu + UIO + `udmabuf0`） | `xmutil loadapp` + 板端编译 `npu_mlp_smoke` / `libnpu_runtime`（`LinuxUioBackend`） | 实测 `/dev/uio0` 硬中断、CMA 48-bit 物理寻址与 ARM64 D-Cache 刷洗，`LinuxUioBackend == PVBackend` 逐字节 `0-ULP` |

---

## 2. KV260 板级硬件边界与物理预算（诚实交底）

### 2.1 PS–PL 互联与地址边界

![图 2-1：AMD Kria KV260 板级硬件架构：固化 ASIC (PS) + 可编程 FPGA (PL) + Vivado 部署全链路](assets/kv260_board_soc_arch.svg)

1. **控制面（MMIO）**：PS 侧 `M_AXI_HPM0_FPD` 预留 `0xA000_0000 – 0xAFFF_FFFF`（`256 MB`）；`Global CSU` 在 Vivado Address Editor 中按 `64 KB` 对齐映射于 `0xA000_0000 – 0xA000_FFFF`（实际占用 `< 1 KB`），经设备树绑定 `compatible = "generic-uio"` 暴露为 `/dev/uio0`。
2. **数据面（DDR4 DMA）**：NPU `TMA` 作为 AXI4 Master 接入 PS 侧 `S_AXI_HP0_FPD`（`KV260_ITER3A_K4` 扩展双口 `HP0 + HP1`），按 `CSU_EXT_BASE_0..7` 的 48-bit CMA 物理地址直接读写板载 `4 GB` PS DDR4。
3. **时钟、复位与供电**：`pl_clk0`（`100 MHz / 200 MHz`）与 `pl_resetn0` 由 PS FPD 供给，跨时钟域强制走带 `(* ASYNC_REG = "TRUE" *)` 的格雷码异步 FIFO 与 `set_max_delay -datapath_only`；板卡须自配 `12V / 3A` DC 电源。

### 2.2 KV260 内存与带宽真实物理上限（对比 Gen-1 ASIC）

> **诚实物理交底（避免不切实际的板级吞吐预期）**：KV260 是一块 **4 GB 共享 PS DDR4**、**100–200 MHz PL 端口**的评估与硅片验证靶机。其核心价值在于验证**真实硅片功能、Linux UIO/CMA 驱动、ARM64 Cache 一致性与时序/DSP/URAM 物理可实现性**，而非追求媲美 `32 GB/s` LPDDR5 ASIC 的高 tok/s 速度。

**表 2-1：KV260 内存（CMA / `udmabuf0`）与 AXI 物理带宽上限及模型实板预期（对齐 `arch/configs/npu_sku_params.jsonc`）**

| SKU / 平台配置 | AXI 端口与主频 | 物理端口理论峰值带宽 | 4 GB PS DDR4 分级 CMA / `udmabuf0` 预算 | 真实模型板级定位与 Decode 吞吐预期 |
| :--- | :--- | :---: | :--- | :--- |
| **`KV260_ITER1_K2`**（`PHYS_K0=2`, 512 MAC） | `1 × 128-bit (16 B)` @ `100 MHz` | **`1.6 GB/s`** | **`64–256 MiB`**（Ubuntu 桌面/无头均轻松容纳） | **`G2-Board` 冒烟主力**：MLP / 视觉 YOLOv8s 子图验证 `/dev/uio0`、CMA、ARM Cache 与 0-ULP |
| **`KV260_ITER3A_K4`**（`PHYS_K0=4`, 1,024 MAC） | `2 × 128-bit (32 B)` @ `200 MHz` | **`6.4 GB/s`** | • **主力流畅验证（`Qwen2.5-0.5B`）**：`512 MiB` CMA<br>• **3B 切片/整网（`Qwen2.5-3B W4A8` ~1.7 GB 权重）**：**必须切无头 Linux（关桌面 GUI）并配 `1.8–2.2 GiB` CMA**，严控 KV 上下文防 OOM | • `YOLOv8s` & **`Qwen2.5-0.5B`**：实板流畅双模态闭环主力<br>• **`Qwen2.5-3B W4A8` Decode**：受 `1.6–6.4 GB/s` 物理端口上限硬约束，实板预期 **`~0.8–2.5 tok/s`**（真实硅片功能/驱动核销靶机） |
| **`GEN1_4T` ASIC**（`PHYS_K0=8`, 2,048 MAC） | `2 × 256-bit` + LPDDR5 `32 GB/s` @ `1.0 GHz` | **`32 GB/s` 有效 DDR** | 端侧系统 `4–8 GB` LPDDR5 | 量产性能目标：`Qwen2.5-3B W4A8` Decode **`15–20 tok/s`** |

---

## 3. 备选 FPGA 开发板容量对比

**表 3-1：主流 Zynq UltraScale+ 开发板片上资源与本 NPU 适配评估（容量以 Byte 为主标）**

| 开发板 | 器件 | LUT / DSP48E2 | 片上 BRAM + URAM（可用 Byte / 原厂 Mb） | 板载 DDR | 参考价 | 适配结论 |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **ZYNQ-7020 / PYNQ-Z2** | XC7Z020 | 53.2K / **220** | `~0.61 MB` *(4.9 Mb)* / **0 URAM** | 512 MB DDR3 | \$129–\$185 | **不推荐**：16×16 直接爆 DSP，无 URAM |
| **AMD Kria KV260** | XCK26 | ~117K / **1,248** | **`~2.56 MB` 可用** *(144 BRAM + 64 URAM, 23.6 Mb)* | **4 GB DDR4** | **\$249** | **默认性价比首选**：装下 `K0=2/4` + 256 KB L1，主力验视觉与 `0.5B`（无头可验 `3B W4A8`） |
| **ALINX AXU5EV-E** | XCZU5EV | ~117K / **1,248** | `~2.56 MB` *(64 URAM)* | PS 4 GB + PL 1 GB | ¥3,500–4,500 | **国内现货平替**：同级芯片且多 1 GB PL DDR4 |
| **Genesys ZU-5EV / ZCU106** | XCZU5EV / 7EV | 117K–230K / **1,248–1,728** | `~2.56–4.75 MB` *(64–96 URAM)* | **SO-DIMM 可扩 8–32 GB** | \$1,995–\$3,234 | **大内存高预算备选**：免 MIG 换大内存条跑 `3B INT8 / 7B` |

---

## 4. KV260 分迭代验收台账与详设路由

**表 4-1：KV260 分迭代物理综合与实板验收台账（详细操作命令与脚本见 [5.1 KV260 上板详设](../fpga/kv260/kv260_bringup_lld.md)）**

| 迭代节点 | 折叠配置（`M0×K0×N0`） | 目标主频 / WNS | 实测资源（LUT / FF / DSP / BRAM / URAM） | CDC & `xsim` 审计 | 实板 0-ULP 验收（`LinuxUioBackend == PV`） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`G2-Board`（Iter-1 冒烟）** | `16×2×16`（`PHYS_K0=2`） | `100 MHz` / `待出流` | `待 Vivado 报告回填（DSP 预期 ≥512, ≤60%）` | `待出流` | `待 KV260 到货核销（MLP + UIO/CMA/IRQ/Cache）` |
| **`G4`（Iter-3A 终验）** | `16×4×16`（`PHYS_K0=4`） | `150–200 MHz` / `待出流` | `待 Vivado 报告回填（DSP 预期 ≥1,024）` | `待出流` | `待核销（YOLOv8s + Qwen2.5-0.5B 主力 / 3B 切片）` |

- **下游唯一权威实施文档**：[5.1 KV260 物理实现与客户/FAE 上板手册（`fpga/kv260/kv260_bringup_lld.md`）](../fpga/kv260/kv260_bringup_lld.md)（含完整 Tcl/XDC 约束、`.dtsi` 设备树、`run_kv260_smoke.sh` 与 4 项物理断言规格）。
