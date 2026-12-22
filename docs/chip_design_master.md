# 2. 芯片与硬件总设计：RTL 物理实现、PPA 收敛与详设路由

[TOC]

Status: **L1 Hardware Implementation Master / 芯片团队 `2.1a/b/c, 2.2` 维护**
Scope: 同一份可综合 SystemVerilog 源码覆盖 **KV260 FPGA（`PHYS_K0=2/4 @ 100–200 MHz`）**、**Gen-1 4T ASIC（`16×8×16 @ 1.0 GHz`，`≤2,535 kGE`）** 与 **Gen-2 20T 四核集群（`@ 1.25 GHz`）**。当前完成 `Iter-1 G2-Sim`（19 条 P1 通路、3 级 `mac_pe`、`~1,821 kGE / 0 $_DLATCH`），`Phase 2A-1` 优先清零四引擎流水化债务（`OPT-I2-01..05`）。
Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [ISA v1.0 规范](../arch/specs/npu_isa_v1.md) · **2. 芯片设计（本页）** · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

---

## 1. 硬件顶层边界与子文档路由（L1 → L2/L3）

顶层微架构框图（[架构总览](architecture_rationale_4t_20t.md) / [微架构详设](microarchitecture_core_detail.md)）、[芯片参数化规格](chip_parameterized_spec.md) 与 [64-bit `ISA v1.0` 完整规范](../arch/specs/npu_isa_v1.md) 构成芯片设计的唯一上游冻结输入。芯片团队按 **5 个物理执行席位（`2.1a/b/c` 核内三并行组 + `2.2` SoC/PPA + `2.3` KV260）** 维护清晰目录边界；全部端口位宽、FSM、寄存器与周期公式均在下方唯一权威 L2/L3 文档展开，本页不重复复制。

**表 1-1：`2. 芯片设计` L1 总纲与下属 L2/L3 详设 1-to-1 路由表**

| 左侧目录编号与子文档（唯一权威定义） | 对应席位 | 源码目录 | 核心承载内容 |
| :--- | :---: | :--- | :--- |
| **[2.1 核内全局 Pinlist 与跨模块接口](../rtl/docs/p1_mas_pinlist.md)** *(L2)* | `2.1` | `rtl/common/`, `rtl/include/` | 核内统一地址空间、全模块端口握手、5 管道快照结构体、权威 `T_MXU`（`D_pipe=3`）闭式方程 |
| **[2.2 控制与前端详设 (CSU/FE)](../rtl/docs/2.1a_frontend_csu_lld.md)** *(L3)* | `2.1a` | `rtl/global_csu/`, `rtl/core_frontend/` | `Global CSU` MMIO/两阶段排空复位 + `Core Frontend`（无复位 `InstBuf`、4 级 Loop、`@AGU`、`16×4b` Event） |
| **[2.3 访存与片上互联详设 (TMA/Xbar)](../rtl/docs/2.1b_tma_l1xbar_lld.md)** *(L3)* | `2.1b` | `rtl/tma/`, `rtl/l1_xbar/` | `TMA_LD/ST`（4KB 拆包、64B 对齐、`SLVERR` 抽干）与 16-Bank L1 Crossbar 4-BG 原子组读 |
| **[2.4 张量与向量详设 (MXU/PPU/Vec)](../rtl/docs/2.1c_mxu_ppu_vec_lld.md)** *(L3)* | `2.1c` | `rtl/mxu/`, `rtl/ppu/`, `rtl/vector/` | 3 级 `mac_pe`、`PHYS_K0` 折叠、双体 `ACC`、`PPU` 64b 五级重标定与 `Vector ALU` |
| **[2.5 SoC 集成、IP 客户指南与 PPA](../rtl/docs/2.2_soc_integration_ppa_lld.md)** *(L3)* | `2.2` | `rtl/soc_top/`, `ppa/` | `npu_top` 双时钟域格雷码 CDC、外部 SoC IP 集成指南与 Yosys 4T 完整配置 PPA/LTP 详账 |
| **[5. FPGA 仿真与上板指南](fpga_bringup.md)** / **[5.1 KV260 详设](../fpga/kv260/kv260_bringup_lld.md)** | `2.3` | `fpga/kv260/` | `PHYS_K0=2/4` Vivado 折叠综合、设备树与实板手册（唯一归属栏目 5，本栏不重复挂载） |

---

## 2. 四大物理可实现性铁律（FPGA + ASIC 通用）

1. **片上存储零 FF 退化（`301 KB` SRAM 分层推断）**：所有大容量数组（`≥ 1 KB` 或 `≥ 8,192 bit`：`L1 256 KB`、`ACC 32 KB`、`InstBuf 4 KB`、`Scalar RF 1 KB`、`IBUF 4 KB`、`LUT_SRAM 4 KB`）统一采用**同步写 + 同步 1 拍读、无阵列复位**模板，标注 `(* ram_style = ... *)` 并预留 `` `ifdef ASIC_MACRO `` 与 `SD/DSLP` 脚；Yosys 必达 **`0 $_DLATCH`** 与 **`0` 条 `Replacing memory ... with list of registers`**。
2. **算术核 3 级标准流水与 `PHYS_K0` 折叠**：独立叶子 `mac_pe.sv` 标注 `(* use_dsp = "yes" *)`，拆分为 `AREG/BREG → MREG → PREG` 3 级流水（`D_pipe = 3`），大规模数据通路寄存器禁挂异步复位（由有复位的 `valid` 门控防 X 态穿透）；沿 `K0` 维静态折叠 `PHYS_K0 ∈ {8, 4, 2}` 保持 `16×16` 输出块与 `.npub` 零修改通用。
3. **跨模块协议防呆与总线安全**：5 管道按值快照杜绝 Shadow CSR WAR；`L1 Crossbar` 对 `M3/M4` 执行 4-BG 原子全赢授权 + `addr >= 0x2000` 前置封锁零脏写；`TMA` 经 `axi4_4kb_splitter` 硬拆包并在 `SLVERR / RESET_DRAIN` 下恒拉 `rready=1` 抽干至 `RLAST`，严防挂死 ZynqMP PS 总线。
4. **CDC、ASIC 宏边界与双阶 `G3` 签核**：所有跨时钟域强制走带 `(* ASYNC_REG = "TRUE" *)` 的 `cdc_sync_2ff / async_fifo_gray` 与 `set_max_delay -datapath_only`；开源闭环过 **`G3-RTL`**（Verilator 覆盖率/X-prop/互质 CDC/`Axi4ProtocolChecker` + Yosys `ltp` + KV260 Vivado 4 项断言），接入 Foundry PDK 后过 **`G3-Tapeout`**（MMMC STA / UPF / DFT / SDF GLS / 100% LEC）。

![图 2-1：MXU 3 级 mac_pe DSP48E2/ASIC 流水与双体 ACC 后台刷回时序图](assets/uarch_mxu_pipeline.svg)

---

## 3. Gen-1 架构目标 vs. Iter-1 实现偏差与 4T PPA 摘要

**表 3-1：Gen-1 架构目标 vs. Iter-1 阶段性实现偏差与收敛排期**

| 模块 | Gen-1 锁定目标 | Iter-1 当前实现态（v1.6–v2.4） | 收敛排期与优化单 |
| :--- | :--- | :--- | :---: |
| **`MXU · IBUF_A / B`** | `2×2 KB` 乒乓同步 SRAM 宏（含 W4A8 解包） | `IBUF_A` 暂用 `2 KB` FF（`K_t>128` 退化慢模式）；`IBUF_B` 暂用 `2×128 B` 寄存器 | `Phase 2A-1` (`OPT-I2-04`, 省 `~90 kGE`) / `Iter-2B` |
| **`TMA_LD / ST`** | 双 256b AXI4，`Outstanding=16` 全流水 | 单突发串行 FSM（`TMA_LD 2.13` / `TMA_ST 5 cyc/32B`；`tma_top ltp=248`） | `Phase 2A-1` (`OPT-I2-01 / 03`) |
| **`PPU`** | 3 级真流水（`1 cyc/半行`）+ FP16/BF16 出站 | 串行 FSM（`4–6 cyc/半行`），仅 INT8 出站 | `Phase 2A-1` (`OPT-I2-02`) / `Iter-2A/2B` |
| **`Vector & LUT_SRAM`** | 16-Lane 全流水 + FP16/SFU + `4 KB LUT_SRAM` | 串行 FSM（`4–6 cyc`），`0 KB LUT_SRAM`（实测 `293 / 301 KB`） | `Phase 2A-1` (`OPT-I2-05`) / `Iter-2B` |

**表 3-2：4T 完整配置（`PHYS_K0=8`）Yosys 0.71 PPA 与 `ltp -noff` 摘要（详账见 [2.5 SoC/PPA 详设](../rtl/docs/2.2_soc_integration_ppa_lld.md) 与 [Yosys 报告](../ppa/gen1_4t_yosys_ppa_ltp_report.md)）**

| 模块分组 | 1.4 预算（kGE） | Yosys 实测折算 | `$mem_v2` 实测 → 目标 | Yosys `ltp -noff` 与健康状态 |
| :--- | :---: | :---: | :---: | :--- |
| `Global CSU` + `Core Frontend` | `160` | **`~46 kGE`** | `2` 块 (`5 KB`) → `5 KB` | `CSU=30 / FE=120`；`inst_mem` 宏省 `-73.1%` |
| `TMA_LD/ST` | `275` | **`~195 kGE`** | `0` → `Line FIFO` | `TMA=248` *(Phase 2A-1 拆拍至 `≤120`)* |
| `MXU`（3 级 `mac_pe`） | `1,400` | **`~1,250 kGE`** | `2` 块 (`32 KB`) → `36 KB` | **`mac_pe=37/62 · mxu_top=57/62`** *(降 `-52.1%`)* |
| `PPU` + `Vector` | `450` | **`~225 kGE`** | `0` → `4 KB` (`LUT`) | `PPU=174 / VEC=168` *(Phase 2A-1 流水化)* |
| `L1 Crossbar` + `soc_top` | `250` | **`~105 kGE`** | `16` 块 (`256 KB`) → `256 KB` | `Xbar=128`；`100% ASYNC_REG`（`CDC=1 ~123 kGE`） |
| **4T 单核总计** | **`2,535 kGE`** | **`~1,821 kGE` (71.8%)** | **`20` 块 (`293 KB`) → `301 KB`** | **`0 $_DLATCH / 0 Error / 余量 ~714 kGE`** |

---

## 4. 设计边界与 HW→SW 联动速查

- **已知局限与非目标**：Iter-1 串行四引擎性能缺口与 `tma/ppu/vec/xbar` 组合深度已立项为 `Phase 2A-1`（`OPT-I2-01..05`）；本仓不开发核内标量核 RTL，也不为 KV260 维护分叉 RTL 分支；`Iter-3B`（20T 集群）100% 复用 `npu_core_top` 复制 4 核 + Shared L2 + 广播 NoC + 跨核双向 Register Slice。
- **HW→SW 联动守门**：遵循 [项目管理活看板 表 2-2](project_plan.md#3-跨团队契约联动与-hwsw-爆炸半径分级)——内部 SRAM 替换/不改拍数拆拍属 **`L0`**（软件 0 改）；引擎流水拍数变动属 **`L1`**（同步 `hw_cost_primitives.py`、`1.4 CA`、`4.1 DV` 与 `4.3 QA`）；改动 MMIO/PPU 级序/`16×8×16` 几何属 **`L2`**（需架构契约联席 `G1.5 ECO` 签核）。
