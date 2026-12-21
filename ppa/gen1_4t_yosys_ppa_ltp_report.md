# Gen-1 4T NPU（`PHYS_K0 = 8`）Yosys 0.71 完整配置 PPA 综合与 `ltp` 组合逻辑深度实测报告

> **报告归属与物理基线口径**：芯片团队 `2.2` SoC 集成 & ASIC PPA 综合工程师  
> **综合工具与环境**：`Yosys 0.71+post`（macOS Apple Silicon 离线门禁）· `Verilator 5.054` 静态 Lint  
> **目标物理基线**：Gen-1 4T 单核全完整配置规格（`PHYS_K0 = 8`, `16 × 8 × 16 = 2,048` INT8 MAC, `L1_KB = 256`, `AXI_DATA_W = 256`, `1.0 GHz` 目标频点, `12nm / 28nm` CMOS 标准单元等效 NAND2 `kGE` 折算口径：`1 DFF ≈ 5.5 GE`、工艺库 `FA1D/AOI/OAI` 压缩后组合逻辑约 `0.40×–0.50×` 通用 `techmap` 原语；不含 Foundry SRAM 实体面积、时钟树 CTS 与寄生布线延迟）  
> **关联详设文档**：[`rtl/docs/2.2_soc_integration_ppa_lld.md`](../rtl/docs/2.2_soc_integration_ppa_lld.md) · [`docs/chip_design_master.md`](../docs/chip_design_master.md)

---

## 一、 核心结论摘要（3 级 `mac_pe` 流水重构前后总览）

本轮针对 `main` 最新 3 级流水叶子算术核 `rtl/mxu/mac_pe.sv`（`Stage 1 AREG/BREG → Stage 2 MREG → Stage 3 平衡归约树 + PREG`，全数据通路无异步复位、`(* use_dsp = "yes" *)`）及全片 CDC `(* ASYNC_REG = "TRUE" *)` 加固版本，完整执行了 `scripts/audit_rtl_depth.py`（展平后 `ltp -noff` 最长拓扑深度）与 `PHYS_K0 = 8` 完整配置 4T 全芯片 Yosys `techmap; opt; check; stat` 审计。

**表 1-1：Gen-1 4T（`PHYS_K0 = 8`）重构前后核心 PPA 与组合逻辑深度关键指标总览**

| 审计指标 | 改造前基线（Iter-1 非流水 MXU） | 改造后实测（原始 `memory -nomap`） | 改造后实测（同口径映射 `20 × $mem_v2`） | 变化幅度与工程定性结论 |
| :--- | :---: | :---: | :---: | :--- |
| **`mac_pe` `ltp -noff`（`K0=2 / 4 / 8`）** | *(未拆出独立叶子)* | **`37` / `51` / `62`** | **`37` / `51` / `62`** | **100% PASS**（门禁 `<= 75`；`K0=8` 完整配置仍留 `13` 级裕量） |
| **`mxu_top` `ltp -noff`（`K0=2 / 4 / 8`）** | **`119`** *(`K0=2`)* | **`57` / `57` / `62`** | **`57` / `57` / `62`** | **`-52.1%`（`K0=2`） / `-47.9%`（`K0=8`）**，100% PASS（门禁 `<= 90`） |
| **全片 `npu_top` 原语单元数（`CDC=0`）** | `3,461,181` | **`2,461,458`** | **`2,712,194`** | 同口径 **`-748,987` cells（`-21.64%`）**（平衡树 + 单 `aux_reg` + 去 `$mul` 越界检） |
| **全片 D 触发器 DFF 总数（`CDC=0`）** | `59,180` | **`98,242`** | **`124,866`** | 同口径 **`+65,686` DFF** = 精确 `+65,536`（256 PE `AREG/BREG/MREG`）+ `+150` 控制拍 |
| **真同步 SRAM 宏（`$mem_v2`）** | `20` 块（`293 KB`） | **`20` 块（`293 KB`）** *(+3 块异步读阵)* | **`20` 块（`293 KB`）** | **0 退化 / 0 `Replacing memory` 炸毁**，向 `301 KB` 预算误差为 0 |
| **终态锁存器（`$_DLATCH_*`）与 `check`** | `0 Latch / 0 Err` | **`0 Latch / 0 Err`** | **`0 Latch / 0 Err`** | `check` 报告 **`Found and reported 0 problems.`** |
| **全片等效 NAND2 门数估算（`CDC=0 / 1`）** | `~1,721 / ~1,739 kGE` | — | **`~1,821 / ~1,839 kGE`** | 占 `2,535 kGE` 预算 **`71.8% / 72.5%`**，净增 `~100 kGE` 换取 MXU 深度腰斩 |
| **顶层 CDC `ASYNC_REG` 合规度** | 部分缺失 | **`100% PASS`（9/9 同步寄存器组）** | **`100% PASS`** | `npu_top.sv` 与 `async_fifo_gray.sv` 全部同步触发器与分布 RAM 属性齐全 |

> **口径透明声明**：改造后 `mxu_top.sv` 将 `ibuf_a_lines (2 KB)`、`aux_reg (1 KB)`、`ibuf_b_buf (256 B)` 三块无复位多口异步读阵列抽离至独立无复位 `always_ff` 进程，因此 Yosys `memory -nomap` 会把它们保留为 `3` 颗抽象 `$mem_v2`（使全片原始 `$mem_v2` 显示为 `23` 块、`CDC=1` 显示为 `33` 块）。因这 `3` 块阵列为异步多口读（非单口同步 Block SRAM），本报告同步给出了 **`memory_map mxu_top`** 展开后的**同口径对比（恰好 `20` 块真同步 SRAM = `293 KB`，3 块阵列计入 `26,624` 个 `$_DFFE_PP_` 与 `219,904` 个 `$_MUX_`）**，确保前后面积与 DFF 对比完全公平、杜绝口径水分。

---

## 二、 Yosys 0.71 `ltp -noff` 全模块组合逻辑深度实测全表

复现命令：
```bash
python3 scripts/audit_rtl_depth.py --top mac_pe --phys-k0 2 --strict
python3 scripts/audit_rtl_depth.py --top mxu_top --phys-k0 2 --strict
python3 scripts/audit_rtl_depth.py --top all --phys-k0 2 --report-only
```
并补充实测了 `PHYS_K0 = 4` 与 `PHYS_K0 = 8` 完整配置态下的 `mac_pe` 及 `mxu_top` 逻辑深度。

**表 2-1：全芯片 9 大综合目标 Yosys 0.71 展平态 `ltp -noff` 组合逻辑深度实测全表**

| 综合目标模块 | `PHYS_K0` | 改造前 `ltp` | 改造后实测 `ltp` | 门禁上限 | 审计结论 | 关键路径与后续时序收敛说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`mac_pe`** | **`2`** | *(未拆出)* | **`37`** | `<= 75` | **PASS** | 3 级切片后仅剩 2 路 `16b` 归约 + `32b` 累加 |
| **`mac_pe`** | **`4`** | *(未拆出)* | **`51`** | `<= 75` | **PASS** | 2 层平衡二叉树归约 + `32b` `PREG` 累加 |
| **`mac_pe`** | **`8`** | *(未拆出)* | **`62`** | `<= 75` | **PASS** | 3 层平衡二叉树归约 + `32b` `PREG` 累加（完整 4T 配置留 `13` 级裕量） |
| **`mxu_top`** | **`2`** | **`119`** | **`57`** | `<= 90` | **PASS** | 较改造前骤降 **`-52.1%`**，远低于 `90` 红线 |
| **`mxu_top`** | **`4`** | — | **`57`** | `<= 90` | **PASS** | KV260 `200 MHz` 目标配置，无控制面长组合路径 |
| **`mxu_top`** | **`8`** | — | **`62`** | `<= 90` | **PASS** | 较 `119` 基线骤降 **`-47.9%`**；全模块最长路径精确收敛于 `u_mac_pe.acc_s3_q[31]`（62 级） |
| **`global_csu`** | `2` | — | **`30`** | `<= 90` | **PASS** | 控制与 PMU/WDT 路径极浅，裕量充裕 |
| **`core_frontend`** | `2` | — | **`120`** | `<= 120` | **PASS** | 压线通过；Iter-2A 优化组合 `pc_next` / 事件计分板更新路径 |
| **`ppu_top`** | `2` | — | **`174`** | `<= 180` | **PASS** | Iter-1 4 拍功能态；Iter-2A `OPT-I2-02` 3 级全流水将收紧至 `<= 90` |
| **`vector_top`** | `2` | — | **`168`** | `<= 180` | **PASS** | Iter-1 组合 ALU；Iter-2A `OPT-I2-05` 流水切拍将收紧至 `<= 90` |
| **`l1_xbar`** | `2` | — | **`128`** | `<= 100` | **WARN** | 16-Bank RR 仲裁 + `M3/M4` 4-Line 原子授权组合路径超红线，列入 Iter-2A 优化项 |
| **`tma_top`** | `2` | — | **`248`** | `<= 120` | **WARN** | 512-bit 跨行移位拼装器与非对齐地址组合链过长，随 Iter-2A `OPT-I2-01/03` 切拍收敛 |
| **`npu_top`（全片）** | `2` | — | **`254`** | `<= 180` | **WARN** | 全片最长路径受 `tma_top (248)` 主导（另见下文 `Latches=48` 日志误报核验） |

> **`npu_top` `audit_rtl_depth.py` `Latches=48` 核验结论（确认为 0 真锁存器）**：  
> 运行 `audit_rtl_depth.py --top all --phys-k0 2 --report-only` 时，`npu_top` 行输出 `Latches=48`。逐行核验 Yosys 完整日志证实：该 48 处命中全部来自 `proc_dff` 早期阶段的常量折叠过程信息（`Setting constant 0-bit ... on $procdff$... ($dlatch)`），随后的 `opt_expr / opt_clean` 已将其 100% 消除；在 `techmap; opt; check; stat` 终态网表中，**全片 `$_DLATCH_*` / `$dlatch` 精确为 `0`**，且 `check` 通过（`0 problems`）。后续由门禁维护者在 `audit_rtl_depth.py` 中将 Latch 校验限定于 `stat` 终态段即可消除该误报。

---

## 三、 Gen-1 完整 4T 配置（`PHYS_K0 = 8`）分模块面积、DFF 与 `$mem_v2` 详细账本

### 3.1 分模块原语单元与等效 kGE 对账表

**表 3-1：Gen-1 完整 4T 配置（`PHYS_K0 = 8, AXI_DATA_W = 256, L1_KB = 256`）Yosys 0.71 分模块实测账本与 `2,535 kGE` 预算对账**

| 预算分组 | 包含 RTL 模块实例 | 改造前原语数 (`cells`) | 改造后原始 `nomap` (`cells`) | 改造后同口径 (`20×$mem_v2`) | 改造前 → 改造后估算 (kGE) | `1.4` Gen-1 预算 (kGE) | 真同步 `$mem_v2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 控制与前端** | `global_csu` (`9,914`)<br>`core_frontend` (`35,395`)<br>`scalar_rf_256x32` (`407`) | `45,716` | **`45,716`** | **`45,716`** | `~46` → **`~46 kGE`** | `160 kGE` (`140–180`) | **`2` 块 (`5 KB`)** |
| **2. 张量搬运** | `tma_top` (`364,295`)<br>`3 × axi4_4kb_splitter` (`1,086`) | `365,381` | **`365,381`** | **`365,381`** | `~195` → **`~195 kGE`** | `275 kGE` (`240–310`) | `0` 块 |
| **3. 矩阵计算与累加** | `mxu_top` (`20,896` / 映射 `271,632`)<br>`256 × mac_pe` (`256 × 5,893 = 1,508,608`)<br>`acc_dual_bank_32kb` (`3,165`) | `2,532,392` | **`1,532,669`** | **`1,783,405`** | `~1,150` → **`~1,250 kGE`**<br>*(IBUF 转宏后 `~1,160`)* | `1,400 kGE` (`1,250–1,550`) | **`2` 块 (`32 KB`)** |
| **4. 后处理与向量** | `ppu_top` (`233,275`)<br>`vector_top` (`122,772`) | `356,047` | **`356,047`** | **`356,047`** | `~225` → **`~225 kGE`** | `450 kGE` (`380–520`) | `0` 块 |
| **5. 互连与顶层** | `l1_xbar` (`148,214`)<br>`16 × sp_sram_512x256` (`13,360`)<br>`npu_top` 本地 (`71`) | `161,645` | **`161,645`**<br>*(CDC=1: `163,233`)* | **`161,645`**<br>*(CDC=1: `163,233`)* | `~105` → **`~105 kGE`**<br>*(CDC=1: `~123 kGE`)* | `250 kGE` (`210–290`) | **`16` 块 (`256 KB`)** |
| **4T 单核总计 (`CDC=0`)** | **14 个综合模块（含 `mac_pe`）** | **`3,461,181`** | **`2,461,458`** | **`2,712,194`** | **`~1,721` → `~1,821 kGE`** | **`2,535 kGE`** | **`20` 块 (`293 KB`)** |
| **4T 单核总计 (`CDC=1`)** | 另增 `10 × async_fifo_gray` + `irq_sync_q` | — | **`2,463,046`** | **`2,713,782`** *(+10 FIFO RAM)* | **`~1,739` → `~1,839 kGE`** | **`2,535 kGE`** | **`20` 块 (`293 KB`)** *(+10 分布 RAM `10,992b`)* |

### 3.2 全芯片 D 触发器（DFF）比特级精确归因

**表 3-2：全片 DFF 比特级前后变化精确归因（`PHYS_K0 = 8, CDC = 0`）**

| DFF 类别 | 改造前 (`Iter-1`) | 改造后 (`nomap`) | 改造后（同口径展开 3 异步阵） | 精确增量与逐比特来源证明 |
| :--- | :---: | :---: | :---: | :--- |
| **带复位控制/状态 DFF**（`$_DFF_PN0_ / $_DFFE_PN0*`） | `7,940` | **`8,090`** | **`8,090`** | **`+150` FFs**：`mxu_top` 预寄存越界检查（`chk_*_q`）、地址递推与 3 级控制拍（`s1/s2/s3_*_q`） |
| **无复位数据通路 DFF**（`$_DFFE_PP_`） | `51,240` | **`90,152`** | **`116,776`** | **`+65,536` FFs**：<br>• `256 × mac_pe`：`256 × (64b AREG + 64b BREG + 128b MREG + 32b PREG) = 73,728` FFs<br>• `mxu_top` 异步工作阵：`ibuf_a_lines (16,384) + aux_reg (8,192) + ibuf_b_buf (2,048) = 26,624` FFs<br>• `ppu_top` 参数缓冲 `16,384` FFs + `core_frontend` `40` FFs<br>• 对比旧态：`PREG (8,192) + aux_reg (8,192) = 16,384` 与旧 `acc_reg0/1 (16,384)` 精确持平；净增精确等于 `256 × 256 = +65,536` 级间流水寄存器！ |
| **全芯片 DFF 总计（`CDC=0`）** | **`59,180`** | **`98,242`** | **`124,866`** | 同口径总增量精确等于 **`+65,686` FFs**（零不明状态位） |
| **开启 `ASYNC_AXI_CDC=1` 增量** | — | **`+320`** | **`+320`** *(+`10,992b` 分布 RAM)* | `10` 颗格雷码异步 FIFO 指针与 2-FF 同步器 + 2-FF `irq_sync_q` |

> **ASIC 流片 G3 阶段面积再优化建议（`2.2` 专项提示）**：当前 `256 × mac_pe` 各自保留独立的 `AREG/BREG`（`256 × 128b = 32,768` FFs），在 KV260 FPGA 上可被 DSP48E2 内部硬核 `AREG/BREG` 零成本吸收；在 28nm/12nm ASIC 综合阶段，可将 `AREG/BREG` 沿 16 行与 16 列边界共享（仅需 `16×64b + 16×64b = 2,048` FFs），在不改变 3 级流水拍数的前提下净省 **`30,720` FFs（约 `-170 kGE`）**，将全芯片 完整 4T 配置面积进一步压低至 **`~1,650 kGE`**！

---

## 四、 顶层 CDC `ASYNC_REG` 属性与静态 Lint 合规审计

**表 4-1：`rtl/soc_top/` 全部跨时钟域同步触发器与存储综合属性逐行核验表**

| 源文件与行号 | RTL 信号 / 存储阵列名 | 标注综合属性 | 物理意图与签核状态 |
| :--- | :--- | :--- | :---: |
| `rtl/soc_top/npu_top.sv:86-87` | `rst_core_sync0_q`, `rst_core_sync1_q` | `(* ASYNC_REG = "TRUE" *)` | `clk_core` 域异步断言同步释放 2-FF 复位同步器 · **PASS** |
| `rtl/soc_top/npu_top.sv:88-89` | `rst_axi_sync0_q`, `rst_axi_sync1_q` | `(* ASYNC_REG = "TRUE" *)` | `clk_axi` 域异步断言同步释放 2-FF 复位同步器 · **PASS** |
| `rtl/soc_top/npu_top.sv:234` | `irq_sync_q[1:0]` | `(* ASYNC_REG = "TRUE" *)` | `clk_core → clk_axi` 电平中断 2-FF 同步器（`CDC=1`）· **PASS** |
| `rtl/soc_top/async_fifo_gray.sv:22` | `mem[0:DEPTH-1]` | `(* ram_style = "distributed" *)` | 8/16 深异步 FIFO 分布式 LUTRAM 存储阵 · **PASS** |
| `rtl/soc_top/async_fifo_gray.sv:26-27` | `rd_gray_sync1_q`, `rd_gray_sync2_q` | `(* ASYNC_REG = "TRUE" *)` | 读格雷码指针 → 写时钟域 2-FF 同步器 · **PASS** |
| `rtl/soc_top/async_fifo_gray.sv:31-32` | `wr_gray_sync1_q`, `wr_gray_sync2_q` | `(* ASYNC_REG = "TRUE" *)` | 写格雷码指针 → 读时钟域 2-FF 同步器 · **PASS** |
| `rtl/mxu/mac_pe.sv:10, 48` | `mac_pe` 模块、`prod_s2_q` | `(* use_dsp = "yes" *)` | 强制 Vivado 映射 DSP48E2 乘法器（无异步复位）· **PASS** |

- **Verilator 5.054 `-Wall` 静态 Lint 备注**：`rtl/soc_top/` 全部 3 个文件（`npu_top.sv`、`async_fifo_gray.sv`、`npu_kv260_top.sv`）**0 Warning**；在顶层联编 `-Wall` 下仅检出 2 条来自上游 `rtl/mxu/mxu_top.sv:202-203` 的 `UNUSEDSIGNAL` 告警（`cmd_mn_prod_c[17:10]` 与 `cmd_ma_prod_c[17:16]` 高位未使用），建议由 `2.1c` 在下轮清理以恢复全片 `-Wall` 零告警状态。
