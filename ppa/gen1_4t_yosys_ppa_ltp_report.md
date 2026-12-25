# Gen-1 4T NPU（`PHYS_K0 = 8`）Yosys 0.71 完整配置 PPA 综合与 `ltp` 组合逻辑深度实测报告

> **报告归属与物理基线口径**：芯片团队 `2.2` SoC 集成 & ASIC PPA 综合工程师  
> **综合工具与环境**：`Yosys 0.71+post`（macOS Apple Silicon 离线门禁）· `Verilator 5.054` 静态 Lint  
> **自动化复现脚本**：[`ppa/run_yosys_ppa.py`](./run_yosys_ppa.py)（显式按序纳入全部 16 个 RTL 源文件，含 4 KB `IBUF_A` 同步宏 `rtl/mxu/ibuf_a_diag_8x256b.sv`，支持 `--strict` 强制门禁）· [`scripts/audit_rtl_depth.py`](../scripts/audit_rtl_depth.py)  
> **目标物理基线**：Gen-1 4T 单核完整配置（`PHYS_K0 = 8`, `16 × 8 × 16 = 2,048` INT8 MAC, `L1_KB = 256`, `AXI_DATA_W = 256`, `1.0 GHz` 目标频点, `12nm / 28nm` CMOS 标准单元等效 NAND2 `kGE` 折算口径：`1 DFF ≈ 5.5 GE`、工艺库 `FA1D/AOI/OAI` 压缩后组合逻辑按 `0.45×` 通用 `techmap` 原语折算；不含 Foundry SRAM 实体面积、时钟树 CTS 与寄生布线延迟）  
> **关联详设文档**：[`rtl/docs/2.2_soc_integration_ppa_lld.md`](../rtl/docs/2.2_soc_integration_ppa_lld.md) · [`docs/chip_design_master.md`](../docs/chip_design_master.md)

---

## 一、 核心结论摘要（Iter-2A 全核流水化与 4 KB `IBUF_A` 升级总览）

本轮针对 `2.1b`（`OPT-I2-01/03`：`tma_top` 拆拍流水化与 `l1_xbar` 仲裁剪枝）及 `2.1c`（`OPT-I2-02` `ppu_top` 3 级流水、`OPT-I2-04` + `[CONTRACT-ECO-21C-04]` `ibuf_a_diag_8x256b.sv` 升级至 **`4 KB = 8 × 32 × 128-bit`** 4-slot 斜向交错同步宏、`OPT-I2-05` `vector_top` 2 级流水）合入后的最新全片 RTL，完整执行了 `PHYS_K0 = 2` 与 `PHYS_K0 = 8` 的 `scripts/audit_rtl_depth.py --strict`（展平态 `ltp -noff`）及 `ppa/run_yosys_ppa.py --phys-k0 8 --cdc 0,1 --mode both --strict`（分层 `techmap; opt; check -assert; stat`）综合审计。

**表 1-1：Gen-1 4T（`PHYS_K0 = 8`）Iter-2A 优化及 4 KB `IBUF_A` 升级前后核心 PPA 与组合逻辑深度总览**

| 审计指标 | Iter-1 基线（`20×$mem_v2` 同口径） | Iter-2A 原始 `nomap`（4 KB `IBUF_A`） | Iter-2A 同口径（`28×$mem_v2, 297 KB`） | 变化幅度与工程定性结论 |
| :--- | :---: | :---: | :---: | :--- |
| **全片 `npu_top` `ltp -noff`（`K0=2 / 8`）** | `254` *(K0=2)* | **`120` / `120`** | **`120` / `120`** | **`-52.8%`**，**100% PASS**（达标全片门禁 `<= 120`） |
| **`mxu_top` `ltp -noff`（`K0=2 / 8`）** | `57` / `62` | **`59` / `62`** | **`59` / `62`** | **100% PASS**（门禁 `<= 90`；4 KB 升级后 `K0=8` 稳守 `62`） |
| **`tma_top` / `l1_xbar` `ltp -noff`** | `248` / `128` | **`82` / `79`** | **`82` / `79`** | **`-66.9%` / `-38.3%`**，双双远低于 `120 / 100` 门禁 |
| **`ppu_top` / `vector_top` `ltp -noff`** | `174` / `168` | **`90` / `113`** | **`90` / `113`** | **`-48.3%` / `-32.7%`**；`ppu_top` 达标算术内控 `<= 90`，`vector_top` 达标 `<= 120` |
| **全片 `npu_top` 原语单元数（`CDC=0`）** | `2,712,194` | **`2,052,469`** | **`2,200,332`** | 较 Iter-1 净降 **`-511,862` cells（`-18.87%`）**；较 2 KB 版仅增 `+2,958` cells |
| **全片 D 触发器 DFF 总数（`CDC=0`）** | `124,866` | **`90,687`** | **`124,507`** | 较 Iter-1 **`-359` FFs**；较 2 KB 版仅增 `+108` 控制 DFF（4-slot TAG 状态机） |
| **真同步 SRAM 宏（`$mem_v2`）** | `20` 块（`293 KB`） | **`28` 块（`297 KB`）** *(+8 块异步/队列)* | **`28` 块（`297 KB`）** | **0 退化 / 0 `Replacing memory`**；`ibuf_a_diag_8x256b` 精确推断为 `8 × 512 B = 4 KB` |
| **终态锁存器（`$_DLATCH_*`）与 `check`** | `0 Latch / 0 Err` | **`0 Latch / 0 Err`** | **`0 Latch / 0 Err`** | `check -assert` 与 `--strict` 报告 **`0 problems / 0 latches / 0 replacing`** |
| **全片等效 NAND2 门数估算（`CDC=0 / 1`）** | `~1,821 / ~1,839 kGE` | `~1,382 / ~1,402 kGE` | **`~1,618.9 / ~1,639.2 kGE`** | 占 `2,535 kGE` 预算 **`63.9% / 64.7%`**，较 Iter-1 净降 **`~202 kGE（-11.1%）`**（较 2 KB 版仅 `+1.88 kGE`） |
| **Verilator 5.054 `-Wall` 静态 Lint** | `2` 条 `UNUSEDSIGNAL` | **`0 Error / 0 Warning`** | **`0 Error / 0 Warning`** | `npu_top (K0=8, CDC=1)` 与 `npu_kv260_top` 全片零告警通过 |

> **口径透明声明**：在原始 `memory -nomap` 下，除 `28` 块真同步 SRAM 宏（`16 × sp_sram_512x256 (256 KB)` + `2 × acc_dual_bank_32kb (32 KB)` + `1 × inst_mem (4 KB)` + `1 × scalar_rf_256x32 (1 KB)` + `8 × ibuf_a_diag_8x256b (4 KB)`，合计 **`297 KB`**）外，Yosys 还会将 `mxu_top`（`2` 块：`aux_reg 1 KB`、`ibuf_b_buf 256 B`）、`tma_top`（`3` 块小队列）与 `ppu_top`（`3` 块参数缓冲）识别为 `8` 块抽象 `$mem_v2`（使原始 `$mem_v2` 显示为 `36` 块、`CDC=1` 显示为 `46` 块）。为确保前后面积与 DFF 对比完全公平、杜绝口径水分，`ppa/run_yosys_ppa.py --mode same-basis --strict` 对 `*mxu_top* *tma_top* *ppu_top*` 执行 `memory_map`，将上述 `8` 块异步/小队列阵列全部按真实 `DFF + MUX` 展开计价，严格锁定 **`28` 块真同步 SRAM 宏（`297 KB`）**作为同口径基准。

---

## 二、 Yosys 0.71 `ltp -noff` 全模块组合逻辑深度实测全表

本节基于 `scripts/audit_rtl_depth.py --top all --strict` 对全芯片 9 大综合目标在展平后的门级最长拓扑路径（`ltp -noff`）进行实测核验。该指标将多比特加法器与多路选择器展开为通用 1-bit 门网表以衡量单拍组合逻辑深度，全片门禁上限设为 `<= 120`（算术核心数据通路内控 `<= 90`），用于在离线阶段提前拦截单拍长组合链导致的频率退化。例如，`tma_top` 在完成 `OPT-I2-01/03` 切拍流水化后，其 512-bit 跨行移位与拆包组合链由 `248` 级大幅压降至 `82` 级（`-66.9%`），直接解除全片 `npu_top` 的主频瓶颈；`mxu_top` 在升级 4 KB `IBUF_A`（`SLICE_SLOTS = 4`）后 `K0=2` 为 `59` 级、`K0=8` 稳守 `62` 级，使 `PHYS_K0 = 2` 与 `PHYS_K0 = 8` 两种配置下的全片最长路径均精准收敛至 `120` 级。

复现命令：
```bash
python3 scripts/audit_rtl_depth.py --top all --phys-k0 2 --strict
python3 scripts/audit_rtl_depth.py --top all --phys-k0 8 --strict
```

**表 2-1：全芯片 9 大综合目标 Yosys 0.71 展平态 `ltp -noff` 组合逻辑深度实测全表**

| 综合目标模块 | `PHYS_K0 = 2` 改造前 | `PHYS_K0 = 2` 实测 | `PHYS_K0 = 8` 实测 | 门禁上限（算术内控） | 审计结论 | 关键路径与收敛说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`mac_pe`** | `37` | **`37`** | **`62`** | `<= 75` | **PASS** | 3 级均衡流水无回归，`K0=8` 留 `13` 级裕量 |
| **`mxu_top`** | `57` | **`59`** | **`62`** | `<= 90` | **PASS** | 升级 4 KB `IBUF_A` 后 `K0=2` 仅增 3 级、`K0=8` 稳守 `62`（留 `28` 级裕量） |
| **`ppu_top`** | `174` | **`90`** | **`90`** | `<= 120` (`<= 90`) | **PASS** | `OPT-I2-02` 3 级全流水压降 **`-48.3%`**，精确达标算术内控 `<= 90` |
| **`vector_top`** | `168` | **`113`** | **`113`** | `<= 120` (`<= 90`) | **PASS** | `OPT-I2-05` 2 级流水压降 **`-32.7%`**，达标全片门禁 `<= 120`（后续可继续向 `<= 90` 收紧） |
| **`core_frontend`** | `120` | **`120`** | **`120`** | `<= 120` | **PASS** | 压线通过，成为当前全片最长拓扑路径决定项 |
| **`tma_top`** | `248` | **`82`** | **`82`** | `<= 120` | **PASS** | `OPT-I2-01/03` 拆拍流水化骤降 **`-66.9%`**，解除全片最大时序瓶颈 |
| **`l1_xbar`** | `128` | **`79`** | **`79`** | `<= 100` | **PASS** | 仲裁组合路径优化骤降 **`-38.3%`**，留 `21` 级裕量 |
| **`global_csu`** | `30` | **`30`** | **`30`** | `<= 90` | **PASS** | 控制与 PMU/WDT 路径极浅，裕量充裕 |
| **`npu_top`（全片）** | `254` | **`120`** | **`120`** | **`<= 120`** | **PASS** | 全片骤降 **`-52.8%`**，`K0=2` 与 `K0=8` 全线满足 `<= 120`、0 Latch、0 SRAM 退化 |

---

## 三、 Gen-1 完整 4T 配置（`PHYS_K0 = 8`）分模块面积、DFF 与 `$mem_v2` 详细核算

### 3.1 分模块原语单元与等效 kGE 预算核销表

复现命令：
```bash
python3 ppa/run_yosys_ppa.py --phys-k0 8 --cdc 0,1 --mode both --strict
```

**表 3-1：Gen-1 完整 4T 配置（`PHYS_K0 = 8, AXI_DATA_W = 256, L1_KB = 256`）Yosys 0.71 分模块同口径实测与 `2,535 kGE` 预算核销**

| 预算分组 | 包含 RTL 模块实例 | Iter-1 同口径 (`cells`) | Iter-2A 同口径 (`cells`) | Iter-2A DFF (`rst / norst`) | Iter-1 → Iter-2A 估算 (kGE) | `1.4` Gen-1 预算 (kGE) | 真同步 `$mem_v2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 控制与前端** | `global_csu` (`9,914`)<br>`core_frontend` (`35,395`)<br>`scalar_rf_256x32` (`407`) | `45,716` | **`45,716`** | `2,458` (`2,418 / 40`) | `~46` → **`~33.0 kGE`** | `160 kGE` (`140–180`) | **`2` 块 (`5 KB`)** |
| **2. 张量搬运** | `tma_top` (`60,823`)<br>`3 × axi4_4kb_splitter` (`1,008`) | `365,381` | **`61,831`** | `11,418` (`4,226 / 7,192`) | `~195` → **`~85.5 kGE`** | `275 kGE` (`240–310`) | `0` 块 |
| **3. 矩阵计算与累加** | `mxu_top` (`126,178`)<br>`ibuf_a_diag_8x256b` (`7,222`)<br>`256 × mac_pe` (`1,508,608`)<br>`acc_dual_bank_32kb` (`3,165`) | `1,783,405` | **`1,645,173`** | `85,071` (`588 / 84,483`) | `~1,250` → **`~1,170.3 kGE`** *(纯逻辑较 Iter-1 净降 `-141.7 kGE`)* | `1,400 kGE` (`1,250–1,550`) | **`10` 块 (`36 KB`)** |
| **4. 后处理与向量** | `ppu_top` (`176,712`)<br>`vector_top` (`127,247`) | `356,047` | **`303,959`** | `25,369` (`2,079 / 23,290`) | `~225` → **`~264.9 kGE`** | `450 kGE` (`380–520`) | `0` 块 |
| **5. 互连与顶层** | `l1_xbar` (`130,222`)<br>`16 × sp_sram_512x256` (`13,360`)<br>`npu_top` 本地 (`71`) | `161,645` | **`143,653`** *(CDC=1: `145,243`)* | `191` (`191 / 0`) | `~105` → **`~65.2 kGE`** *(CDC=1: `~85.5 kGE`)* | `250 kGE` (`210–290`) | **`16` 块 (`256 KB`)** |
| **4T 单核总计 (`CDC=0`)** | **16 个综合模块（含 4 KB `ibuf_a_diag_8x256b`）** | **`2,712,194`** | **`2,200,332`** | **`124,507`** (`9,502 / 115,005`) | **`~1,821` → `~1,618.9 kGE`** | **`2,535 kGE`** | **`28` 块 (`297 KB`)** |
| **4T 单核总计 (`CDC=1`)** | 另增 `10 × async_fifo_gray` + `irq_sync_q` | `2,713,782` | **`2,201,922`** *(+10 FIFO RAM)* | **`124,827`** (`9,822 / 115,005`) | **`~1,839` → `~1,639.2 kGE`** *(含分布 RAM)* | **`2,535 kGE`** | **`28` 块 (`297 KB`)** *(+10 分布 RAM `10,992b`)* |

> **表 3-1 精确闭合与顶层胶合口径说明**：表 3-1 已过滤 Yosys 分层统计中的 `$paramod` 子模块实例摘要行，仅计入真实底层的标准逻辑原语与 `$mem_v2` 宏——5 大分组原语之和（`45,716 + 61,831 + 1,645,173 + 303,959 + 143,653`）精确等于顶层 `npu_top` 总计 **`2,200,332` cells**（差值为 `0`，`npu_top` 本地胶合逻辑 `71` cells 已计入第 5 组）；各分组等效 `kGE` 之和（`33.0 + 85.5 + 1,170.3 + 264.9 + 65.2 = 1,618.9 kGE`）亦与顶层精算完全闭合。

### 3.2 `OPT-I2-04` + `[CONTRACT-ECO-21C-04]`（4 KB `ibuf_a_diag_8x256b`）零退化与净降面积核销

`[CONTRACT-ECO-21C-04]` 在 `OPT-I2-04` 基础上将 `rtl/mxu/ibuf_a_diag_8x256b.sv` 深度由 `2 KB`（`SLICE_SLOTS = 2`, `8 × 16 × 128-bit`）加倍至 **`4 KB`（`SLICE_SLOTS = 4`, `8 × 32 × 128-bit`）**，以支持跨 `M0` 瓦片的 4-slot 复用：
1. **宏推断零退化实证**：`ibuf_a_diag_8x256b`（`SLICE_SLOTS = 4`）在 Yosys 综合中仍精确产出 **`8` 块真同步 `$mem_v2` 宏**（总容量 `4 KB`），`0 Replacing memory`；模块自身仅 `7,222` cells（较 2 KB 版仅 **`+1` cell**，含 `3` 颗无复位读列索引寄存器 `rd_c_q[2:0]` 与 `7,211` 个桶移位路由原语，约 `3.26 kGE`）。
2. **相对 2 KB 版与 Iter-1 基线的精确净变化**：
   - **相对 2 KB 版**：`mxu_top`（含 `ibuf_a_diag_8x256b`）仅从 `130,442` cells / `11,231` DFF 增至 **`133,400` cells / `11,339` DFF**（净增仅 **`+2,958` cells / `+108` 控制 DFF / `+1.88 kGE`**），以不足 `0.12%` 的全片逻辑面积代价换取 `IBUF_A` 容量翻倍与 4-slot 复用；
   - **相对 Iter-1 基线**：`mxu_top`（含 `ibuf_a_diag_8x256b`）同口径由 `271,632` cells / `27,104` DFF 降至 **`133,400` cells / `11,339` DFF**，净降 **`-138,232` cells（`-50.89%`）** 与 **`-15,765` FFs**；按同口径 `1 DFF = 5.5 GE`、`comb = 0.45 GE` 折算，纯标准单元逻辑净降 **`-141.7 kGE`**；即使额外扣除 8 块 `32×128b` Foundry 同步 RF/SRAM 宏本体面积（按 `12nm/28nm` 约 `~30–40 kGE` 计），**全项实际净省仍达 `~102–112 kGE`，依然大幅优于原 `~55–65 kGE` 预期**。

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

- **Verilator 5.054 `-Wall` 静态 Lint 实测**：在 4 KB `IBUF_A` 升级后的 `npu_top`（`-GPHYS_K0=8 -GASYNC_AXI_CDC=1`）顶层联编下保持 **0 Error / 0 Warning**。
