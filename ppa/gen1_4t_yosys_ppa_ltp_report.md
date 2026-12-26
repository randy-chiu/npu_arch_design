# Gen-1 4T NPU（`PHYS_K0 = 8`）Yosys 0.71 完整配置 PPA 综合与 `ltp` 组合逻辑深度实测报告

> **报告归属与物理基线口径**：芯片团队 `2.2` SoC 集成 & ASIC PPA 综合工程师  
> **综合工具与环境**：`Yosys 0.71+post`（macOS Apple Silicon 离线门禁）· `Verilator 5.054` 静态 Lint  
> **自动化复现脚本**：[`ppa/run_yosys_ppa.py`](./run_yosys_ppa.py)（显式按序纳入全部 17 个核级 RTL 源文件，含 4 KB `IBUF_A` 同步宏 `rtl/mxu/ibuf_a_diag_8x256b.sv` 与 4 KB `LUT_SRAM` 同步宏 `rtl/vector/lut_sram_4kb.sv`，支持 `--strict` 强制门禁）· [`scripts/audit_rtl_depth.py`](../scripts/audit_rtl_depth.py)  
> **目标物理基线**：Gen-1 4T 单核完整配置（`PHYS_K0 = 8`, `16 × 8 × 16 = 2,048` INT8 MAC, `L1_KB = 256`, `AXI_DATA_W = 256`, `1.0 GHz` 目标频点, `12nm / 28nm` CMOS 标准单元等效 NAND2 `kGE` 折算口径：`1 DFF ≈ 5.5 GE`、工艺库 `FA1D/AOI/OAI` 压缩后组合逻辑按 `0.45×` 通用 `techmap` 原语折算；不含 Foundry SRAM 实体面积、时钟树 CTS 与寄生布线延迟）  
> **关联详设文档**：[`rtl/docs/2.2_soc_integration_ppa_lld.md`](../rtl/docs/2.2_soc_integration_ppa_lld.md) · [`docs/chip_design_master.md`](../docs/chip_design_master.md)

---

## 一、 核心结论摘要（`Iter-1` → `Phase 2A-1` → `Phase 2A-2` 全核演进总览）

本轮针对 `Phase 2A-2`（视觉 CNN 全通路：24 条活性指令、`CSU_CAP_MASK_LO = 32'h0000_0021`）全核 RTL 合入成果——涵盖 `2.2`（`401b` `npu_tma_ld_cmd_t` / `130b` `npu_vec_cmd_t`、`256-bit` `LUT_SRAM` 直写互联与 5 路故障汇聚）、`2.1a`（`22×48b` Shadow CSR、5 指令译码白名单与 `sreg_rd0` 复用）、`2.1b`（零除法 `TMA_LOAD_IM2COL`、多拍恢复除法器 `TMA_RESIZE`、`Port M1` 2:1 `RR` 共享与 `LUT_SRAM` 旁路直写）及 `2.1c`（`PPU` `UINT8 / FP16 (0x8)` 5 级出站反量化、`VEC_FMA / VEC_CAST` 3 级流水、`VEC_ADD/SUB/MUL/MAX` `UINT8`、热点压降修补及 **`4 KB LUT_SRAM` `8 × 16 × 256b` 同步宏 `rtl/vector/lut_sram_4kb.sv`**）——完整执行了 `PHYS_K0 = 2` 与 `PHYS_K0 = 8` 的 `scripts/audit_rtl_depth.py --top all --strict`（展平态 `ltp -noff`）及 `ppa/run_yosys_ppa.py --phys-k0 8 --cdc 0,1 --mode both --strict`（分层 `techmap; opt; check -assert; stat`）综合审计，**全核 9/9 模块与全片 `npu_top` 100% 全绿收敛至 `<= 120`**。

**表 1-1：Gen-1 4T（`PHYS_K0 = 8`）三阶段核心 PPA 与组合逻辑深度实测演进总览**

| 审计指标 | `Iter-1` 基线<br>(`20×$mem_v2`) | `Phase 2A-1` 基线<br>(`28×$mem_v2, 297 KB`) | `Phase 2A-2` 原始 `nomap` | `Phase 2A-2` 同口径<br>(`36×$mem_v2, 301 KB`) | 变化幅度与工程定性结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **全片 `npu_top` `ltp -noff`（`K0=2 / 8`）** | `254` *(K0=2)* | `120` / `120` | **`120` / `120`** | **`120` / `120`** | **100% PASS**（全片与全部 8 个独立子模块均稳落 `<= 120`） |
| **`mxu_top` `ltp -noff`（`K0=2 / 8`）** | `57` / `62` | `59` / `62` | **`59` / `62`** | **`59` / `62`** | **100% PASS**（门禁 `<= 90`，零回归） |
| **`tma_top` / `l1_xbar` `ltp -noff`** | `248` / `128` | `82` / `79` | **`101` / `79`** | **`101` / `79`** | **100% PASS**（新增 `Im2Col + Resize` 后 `tma_top` 稳落 `<= 120`，`l1_xbar` 零改动） |
| **`ppu_top` / `vector_top` `ltp -noff`** | `174` / `168` | `90` / `113` | **`100` / `117`** | **`100` / `117`** | **100% PASS**（首轮独立热点数 `129 / 164` 已由 `2.1c` 零延迟压回 **`100 / 117`**，同步净省 `-29,489` 原语 / `-13.3 kGE`） |
| **全片 `npu_top` 原语单元数（`CDC=0`）** | `2,712,194` | `2,200,332` | **`2,244,250`** | **`2,392,115`** | 较 `Phase 2A-1` 仅增 `+191,783` cells（`+8.72%`），仍低于 `Iter-1` `-320,079` cells |
| **全片 D 触发器 DFF 总数（`CDC=0`）** | `124,866` | `124,507` | **`101,622`** | **`135,458`** | 较 `Phase 2A-1` 增 `+10,951` FFs（`rst +4,145 / norst +6,806`） |
| **真同步 SRAM 宏（`$mem_v2`）** | `20` 块（`293 KB`） | `28` 块（`297 KB`） | **`36` 块（`301 KB`）** *(+8 块异步/队列)* | **`36` 块（`301 KB`）** | **0 退化 / 0 `Replacing memory`**；`lut_sram_4kb` 精确推断为 **`8 × 512 B = 4 KB`** |
| **终态锁存器（`$_DLATCH_*`）与 `check`** | `0 Latch / 0 Err` | `0 Latch / 0 Err` | **`0 Latch / 0 Err`** | **`0 Latch / 0 Err`** | `check -assert` 与 `--strict` 报告 **`0 problems / 0 latches / 0 replacing`** |
| **全片等效 NAND2 门数估算（`CDC=0 / 1`）** | `~1,821 / ~1,839 kGE` | `~1,618.9 / ~1,639.2 kGE` | `~1,523.1 / ~1,525.4 kGE` | **`~1,760.5 / ~1,762.8 kGE`** *(CDC=1 含分布 RAM 约 `~1,780.8 kGE`)* | **远优于 `~1,920–2,030 kGE` 预算**！仅占 `2,535 kGE` 总预算 **`69.4%`（`CDC=1` 含分布 RAM `70.2%`）**，较 `Phase 2A-1` 纯逻辑净增 **`+141.6 kGE`**，为 `Iter-2B` 留出 **`~774.5 kGE`** 充裕裕量 |
| **Verilator 5.054 `-Wall` 静态 Lint** | `2` 条 `UNUSEDSIGNAL` | `0 Error / 0 Warning` | **`0 Error / 0 Warning`** | **`0 Error / 0 Warning`** | `npu_top (K0=8, CDC=0/1)` 与 `npu_kv260_top` 全片 18/19 模块零告警通过 |

> **口径透明声明**：在原始 `memory -nomap` 下，除 **`36` 块真同步 SRAM 宏**（`16 × sp_sram_512x256 (256 KB)` + `2 × acc_dual_bank_32kb (32 KB)` + `1 × inst_mem (4 KB)` + `1 × scalar_rf_256x32 (1 KB)` + `8 × ibuf_a_diag_8x256b (4 KB)` + `8 × lut_sram_4kb (4 KB)`，合计 **`301 KB`**）外，Yosys 还会将 `mxu_top`（`2` 块：`aux_reg 1 KB`、`ibuf_b_buf 256 B`）、`tma_top`（`3` 块小队列）与 `ppu_top`（`3` 块参数缓冲）识别为 `8` 块抽象 `$mem_v2`（使原始 `$mem_v2` 显示为 `44` 块、`CDC=1` 显示为 `54` 块）。为确保跨阶段面积与 DFF 对比完全同口径、`0` 水分，`ppa/run_yosys_ppa.py --mode same-basis --strict` 对 `*mxu_top* *tma_top* *ppu_top*` 执行 `memory_map`，将上述 `8` 块异步/小队列阵列全部按真实 `DFF + MUX` 展开计价，严格锁定 **`36` 块真同步 SRAM 宏（`301 KB`）**作为同口径基准。

---

## 二、 Yosys 0.71 `ltp -noff` 全模块组合逻辑深度实测全表

本节基于 `scripts/audit_rtl_depth.py --top all --strict` 对全芯片 9 大综合目标在展平后的门级最长拓扑路径（`ltp -noff`）进行实测核验。`Phase 2A-2` 全片及全部 8 个独立子模块在 `PHYS_K0 = 2` 与 `PHYS_K0 = 8` 下 **9/9 全部收敛至 `<= 120`**，无任何独立模块超标项。

复现命令：
```bash
python3 scripts/audit_rtl_depth.py --top all --phys-k0 2 --strict
python3 scripts/audit_rtl_depth.py --top all --phys-k0 8 --strict
```

**表 2-1：全芯片 9 大综合目标 Yosys 0.71 展平态 `ltp -noff` 组合逻辑深度实测全表**

| 综合目标模块 | `Iter-1` 基线 | `Phase 2A-1` 实测 | `Phase 2A-2` `K0=2` 实测 | `Phase 2A-2` `K0=8` 实测 | `Phase 2A-2` 门禁上限 | 审计结论 | 关键路径与收敛说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`mac_pe`** | `37` | `37 / 62` | **`37`** | **`62`** | `<= 75` | **PASS** | 3 级均衡流水零回归，`K0=8` 留 `13` 级裕量 |
| **`mxu_top`** | `57` | `59 / 62` | **`59`** | **`62`** | `<= 90` | **PASS** | 零回归，`K0=8` 稳守 `62`（留 `28` 级裕量） |
| **`ppu_top`** | `174` | `90` | **`100`** | **`100`** | `<= 120` | **PASS** | 新增 `UINT8 / FP16 (0x8)` 5 级反量化流水并解耦残差 `FP16→FP32` 热点与 `[P2-2]` 修补（`129 → 102 → 100`），留 `20` 级裕量 |
| **`vector_top`** | `168` | `113` | **`117`** | **`117`** | `<= 120` | **PASS** | 新增 `UINT8 / FMA / CAST / 8-Lane LUT` 并消除 Stage 3 变址串行 MUX 链（`164 → 117`），留 `3` 级裕量且净省 `-37,207` 原语 |
| **`core_frontend`** | `120` | `120` | **`120`** | **`120`** | `<= 120` | **PASS** | 新增 5 指令白名单、`22` CSR 与 `sreg_rd0` 复用后精准稳守 `120`（零回归） |
| **`tma_top`** | `248` | `82` | **`101`** | **`101`** | `<= 120` | **PASS** | 新增无除法 `Im2Col`、多拍恢复除法 `Resize` 与 `Port M1` 2:1 `RR` 后为 `101`，留 `19` 级裕量 |
| **`l1_xbar`** | `128` | `79` | **`79`** | **`79`** | `<= 100` | **PASS** | 保持 `9×16` 零改动，稳守 `79`（留 `21` 级裕量） |
| **`global_csu`** | `30` | `30` | **`30`** | **`30`** | `<= 90` | **PASS** | 零回归，裕量充裕 |
| **`npu_top`（全片）** | `254` | `120` | **`120`** | **`120`** | **`<= 120`** | **PASS** | 展平态全片最长路径位于 `u_core_frontend.win_base_q`（`core_frontend.sv:263`），`K0=2` 与 `K0=8` 全线达标 `<= 120` |

---

## 三、 Gen-1 完整 4T 配置（`PHYS_K0 = 8`）分模块面积、DFF 与 `$mem_v2` 详细核算

### 3.1 分模块原语单元与等效 kGE 预算核销表

复现命令：
```bash
python3 ppa/run_yosys_ppa.py --phys-k0 8 --cdc 0,1 --mode both --strict
```

**表 3-1：Gen-1 完整 4T 配置（`PHYS_K0 = 8, AXI_DATA_W = 256, L1_KB = 256`）Yosys 0.71 分模块同口径实测与 `2,535 kGE` 预算核销**

| 预算分组 | 包含 RTL 模块实例 | `Phase 2A-1` 同口径 (`cells`) | `Phase 2A-2` 同口径 (`cells`) | `Phase 2A-2` DFF (`rst / norst`) | `Phase 2A-1` → `Phase 2A-2` 估算 (kGE) | `1.4` Gen-1 预算 (kGE) | 真同步 `$mem_v2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 控制与前端** | `global_csu` (`9,915`)<br>`core_frontend` (`36,024`)<br>`scalar_rf_256x32` (`407`) | `45,716` | **`46,346`** | `2,515` (`2,475 / 40`) | `~33.0` → **`~33.56 kGE`** *(+0.56)* | `160 kGE` (`140–180`) | **`2` 块 (`5 KB`)** |
| **2. 张量搬运** | `tma_top` (`124,905`)<br>`3 × axi4_4kb_splitter` (`1,008`) | `61,831` | **`125,913`** | `15,464` (`5,066 / 10,398`) | `~85.5` → **`~134.75 kGE`** *(+49.25)* | `275 kGE` (`240–310`) | `0` 块 |
| **3. 矩阵计算与累加** | `mxu_top` (`126,149`)<br>`ibuf_a_diag_8x256b` (`7,222`)<br>`256 × mac_pe` (`1,508,608`)<br>`acc_dual_bank_32kb` (`3,165`) | `1,645,173` | **`1,645,144`** | `85,071` (`588 / 84,483`) | `~1,170.3` → **`~1,169.92 kGE`** *(-0.38)* | `1,400 kGE` (`1,250–1,550`) | **`10` 块 (`36 KB`)** |
| **4. 后处理、向量与查表** | `ppu_top` (`191,622`)<br>`vector_top` (`235,438`)<br>`lut_sram_4kb` (`3,993`) | `303,959` | **`431,053`** | `32,217` (`5,327 / 26,890`) | `~264.9` → **`~356.67 kGE`** *(+91.77)* | `450 kGE` (`380–520`) | **`8` 块 (`4 KB`)** |
| **5. 互连与顶层** | `l1_xbar` (`130,222`)<br>`16 × sp_sram_512x256` (`13,360`)<br>`npu_top` 本地 (`77`) | `143,653` | **`143,659`** *(CDC=1: `145,253`)* | `191` (`191 / 0`) | `~65.2` → **`~65.60 kGE`** *(CDC=1 含分布 RAM 约 `~85.9 kGE`)* | `250 kGE` (`210–290`) | **`16` 块 (`256 KB`)** |
| **4T 单核总计 (`CDC=0`)** | **17 个核级综合模块（含 `4 KB IBUF_A` + `4 KB LUT_SRAM`）** | **`2,200,332`** | **`2,392,115`** | **`135,458`** (`13,647 / 121,811`) | **`~1,618.9` → `~1,760.50 kGE`** *(净增 `+141.6 kGE`)* | **`2,535 kGE`** | **`36` 块 (`301 KB`)** |
| **4T 单核总计 (`CDC=1`)** | 另增 `10 × async_fifo_gray` + `irq_sync_q` | `2,201,922` | **`2,393,709`** *(+10 FIFO RAM)* | **`135,778`** (`13,967 / 121,811`) | **`~1,639.2` → `~1,762.83 kGE`** *(含 `10,992b` 分布 RAM 约 `~1,780.8 kGE`)* | **`2,535 kGE`** | **`36` 块 (`301 KB`)** *(+10 分布 RAM `10,992b`)* |

> **表 3-1 精确闭合与预算对账说明**：
> 1. 5 大分组原语之和（`46,346 + 125,913 + 1,645,144 + 431,053 + 143,659 = 2,392,115` cells）、DFF 之和（`2,515 + 15,464 + 85,071 + 32,217 + 191 = 135,458`）、`$mem_v2` 宏之和（`2 + 0 + 10 + 8 + 16 = 36`）及等效 `kGE` 之和（`33.56 + 134.75 + 1,169.92 + 356.67 + 65.60 = 1,760.50 kGE`）均与 Yosys 顶层 `npu_top` 统计 **`0` 误差完全闭合**；
> 2. 对标 [`docs/chip_design_master.md`](../docs/chip_design_master.md) 表 3-3 `Phase 2A-2` 预算：
>    - `TMA_LOAD_IM2COL + TMA_RESIZE`（`2.1a + 2.1b`）：实测增量 **`+49.8 kGE`**（`G1 +0.55 + G2 +49.25`），精准落入 `+40–65 kGE` 预算区间；
>    - `PPU FP16 (0x8) + VEC_FMA/CAST + 4 KB LUT_SRAM`（`2.1c`）：实测纯标准单元增量 **`+91.8 kGE`**（含 `ppu_top 195.09 kGE`、`vector_top 159.76 kGE`、`lut_sram_4kb` 包装 `1.81 kGE`），即便叠加 8 块 `512 B` `LUT_SRAM` Foundry 宏本体面积（约 `~15–20 kGE`），合计 `~107–112 kGE`，远低于原 `+255–345 kGE` 预估；
>    - **全核总计**：纯逻辑 **`~1,760.5 kGE`**（叠加 `LUT_SRAM` 宏本体后 `~1,776–1,781 kGE`），大幅优于 `~1,920–2,030 kGE` 阶段目标，占 `2,535 kGE` 总预算 **`69.4%`**，为 `Iter-2B`（`W4A8 / FP16 MXU / 浮点 SFU`）保留高达 **`~754–775 kGE`** 安全裕量。

### 3.2 `Phase 2A-2` `4 KB LUT_SRAM`（`lut_sram_4kb.sv`）零退化核销与 `4 KB IBUF_A` 基线留痕

1. **`4 KB LUT_SRAM`（`rtl/vector/lut_sram_4kb.sv`）零退化实证**：
   - `lut_sram_4kb` 在 Yosys 0.71 中精确推断为 **`8` 块无复位单口同步 `$mem_v2` 宏**（每块 `16 × 256-bit = 512 B`，总计 `4 KB`），**`0 Replacing memory`、`0 $_DLATCH`**；
   - 模块自身胶合与 8:1 读返路由仅 `3,993` cells（含 `3` 颗无复位读体号寄存器 `rd_bank_q[2:0]` 与 `3,982` 个组合原语，约 `1.81 kGE`）；KV260 上已标注 `(* ram_style = "distributed" *)` 保障 `0 BRAM36`；
   - 全芯片真同步 `$mem_v2` 宏由 `28` 块（`297 KB`）精准升至 **`36` 块（`301 KB`）**，仅余 `Iter-2B` `IBUF_B 2 × 1 KB`（`+2` 块）即闭合全芯片 `38` 块 `303 KB` 主 SRAM 终态（含 `V_MASK` 计 `39` 块 / `303.5 KB`）。
2. **`Phase 2A-1` `4 KB IBUF_A`（`OPT-I2-04 + [CONTRACT-ECO-21C-04]`）历史核销留痕**：
   - `ibuf_a_diag_8x256b.sv`（`SLICE_SLOTS = 4`, `8 × 32 × 128-bit = 4 KB`）继续保持精确 `8` 块 `$mem_v2`、`7,222` cells（`3.26 kGE`）、`0` 退化，相对 `Iter-1` 触发器阵列纯标准单元净省 `-141.7 kGE`（扣 8 宏本体净省 `~102–112 kGE`）。

---

## 四、 顶层 CDC `ASYNC_REG` / 存储属性与 Verilator 静态 Lint 合规审计

**表 4-1：`rtl/` 全部跨时钟域同步触发器、存储宏与 DSP 综合属性逐行核验表**

| 源文件与行号 | RTL 信号 / 存储阵列名 | 标注综合属性 | 物理意图与签核状态 |
| :--- | :--- | :--- | :---: |
| `rtl/soc_top/npu_top.sv:89-90` | `rst_core_sync0_q`, `rst_core_sync1_q` | `(* ASYNC_REG = "TRUE" *)` | `clk_core` 域异步断言同步释放 2-FF 复位同步器 · **PASS** |
| `rtl/soc_top/npu_top.sv:91-92` | `rst_axi_sync0_q`, `rst_axi_sync1_q` | `(* ASYNC_REG = "TRUE" *)` | `clk_axi` 域异步断言同步释放 2-FF 复位同步器 · **PASS** |
| `rtl/soc_top/npu_top.sv:237` | `irq_sync_q[1:0]` | `(* ASYNC_REG = "TRUE" *)` | `clk_core → clk_axi` 电平中断 2-FF 同步器（`CDC=1`）· **PASS** |
| `rtl/soc_top/async_fifo_gray.sv:25` | `mem[0:DEPTH-1]` | `(* ram_style = "distributed" *)` | 8/16 深异步 FIFO 分布式 LUTRAM 存储阵 · **PASS** |
| `rtl/soc_top/async_fifo_gray.sv:29-30` | `rd_gray_sync1_q`, `rd_gray_sync2_q` | `(* ASYNC_REG = "TRUE" *)` | 读格雷码指针 → 写时钟域 2-FF 同步器 · **PASS** |
| `rtl/soc_top/async_fifo_gray.sv:34-35` | `wr_gray_sync1_q`, `wr_gray_sync2_q` | `(* ASYNC_REG = "TRUE" *)` | 写格雷码指针 → 读时钟域 2-FF 同步器 · **PASS** |
| `rtl/mxu/mac_pe.sv:13, 51` | `mac_pe` 模块、`prod_s2_q` | `(* use_dsp = "yes" *)` | 强制 Vivado 映射 DSP48E2 乘法器（无异步复位）· **PASS** |
| `rtl/mxu/ibuf_a_diag_8x256b.sv:70` | `mem_bank[0:DEPTH-1]` × 8 | `(* ram_style = "distributed" *)` | `4 KB IBUF_A` KV260 `RAM32M`（`0 BRAM36`）、ASIC `8×$mem_v2` · **PASS** |
| `rtl/vector/lut_sram_4kb.sv:39` | `lut_bank_mem[0:15]` × 8 | `(* ram_style = "distributed" *)` | `4 KB LUT_SRAM` KV260 `~600 LUTM`（`0 BRAM36`）、ASIC `8×$mem_v2` · **PASS** |

- **Verilator 5.054 `-Wall` 静态 Lint 实测（`Phase 2A-2` 全核 18/19 模块）**：
  - `npu_top`（`-GPHYS_K0=8 -GASYNC_AXI_CDC=0`）：**0 Error / 0 Warning**；
  - `npu_top`（`-GPHYS_K0=8 -GASYNC_AXI_CDC=1`）：**0 Error / 0 Warning**；
  - `npu_kv260_top`（`PHYS_K0=2, AXI=128b, CDC=0`）：**0 Error / 0 Warning**。
