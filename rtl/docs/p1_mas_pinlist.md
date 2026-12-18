# Edge-AI NPU Iter-1 P1 Level-2 MAS 与冻结 Pinlist 详细设计（7 大子模块 + `npu_top`）

Status: **Iter-1 Stage 1 MAS/LLD Freeze Candidate（`2.1` 7-Module RTL + `2.2` SoC Integration · 遵循 Coding-Before-LLD 铁律）**
Locked Upstream SSOTs:
- `arch/configs/npu_isa_v1.jsonc` → `rtl/include/npu_isa_v1.svh` (`sha256: 8c353a80f6c30c89`)
- `arch/configs/npu_sku_params.jsonc` → `rtl/include/npu_sku_params.svh` (`sha256: 8fd5f61f0c09539e`)
- `arch/specs/npu_isa_v1.md` · `docs/chip_design_master.md` · `docs/chip_parameterized_spec.md` · PM Ruling `#15`
Companion Bring-up LLD: [`fpga/kv260/kv260_bringup_lld.md`](../../fpga/kv260/kv260_bringup_lld.md)

---

## 0. Iter-1 P1 架构范围、双配置参数与全局硬件铁律

### 0.1 Iter-1 P1 硬件目标与编译期双配置矩阵
本 MAS 冻结单核 `npu_top.sv` 及全部 7 大核内子模块（`global_csu`、`core_frontend`、`tma`、`mxu`、`ppu`、`vector`、`l1_xbar`）的编码级接口、微架构状态机、位精确算术公式与单测矩阵。**同一份 100% 可综合 SystemVerilog 源码**通过顶层参数无缝构建两套 Iter-1 目标配置，且对同一份 `.npub` 二进制产生 **100% 逐比特一致（Bit-Exact）** 的 DDR 输出与 `CSU_CORE_COMP_CODE`：

| 参数名（`npu_top`） | SSOT 源键（`npu_sku_params.jsonc`） | `GEN1_4T`（4T 满血仿真/Yosys） | `KV260_ITER1_K2`（KV260 100 MHz 冒烟） | 对 ISA / `.npub` 可见性 |
| :--- | :--- | :---: | :---: | :---: |
| `PHYS_K0` | `skus.<sku>.phys_k0` | **`8`**（2,048 MAC，`F=1`） | **`2`**（512 MAC，`F=4` 折叠） | **完全透明**（`CSU_SKU_GEOM` 恒报逻辑 `16×8×16`） |
| `L1_KB` | `skus.<sku>.l1_kb` | **`256`**（8,192 Lines，16 Banks） | **`256`**（100% 满血不缩水） | `CSU_SKU_GEOM[27:20] = 8'd4` |
| `AXI_DATA_W` | `skus.<sku>.axi_data_bits` | **`256`**（32 B/beat） | **`128`**（16 B/beat，接 HP0） | 透明（TMA 内部适配字节打包） |
| `AXI_ADDR_W` | `common.EXT_ADDR_BITS` | **`48`** | **`48`** | 全链路 48-bit 物理寻址 |
| `AXI_ID_W` | — | **`4`**（`ID[3]=0:IFETCH, 1:TMA_LD`） | **`4`** | 透明 |
| `AXI_OUTSTANDING` | `skus.<sku>.axi_outstanding` | **`16`** | **`8`** | 透明 |
| `AXI_NUM_PORTS` | —（Iter-1 单全双工口） | **`1`**（AR/R 并发 AW/W/B） | **`1`**（直连 HP0） | 透明（Iter-2B/3A 扩至 `2`） |
| `VEC_LANES` | `skus.<sku>.vec_lanes` | **`16`** | **`16`** | 透明 |
| `ASYNC_AXI_CDC` | — | **`1'b0`**（Verilator 同频直通） | **`1'b0`**（Iter-1 100 MHz 同频） | 置 `1'b1` 时启用格雷码异步 FIFO |

### 0.2 全局 RTL 编码与握手铁律
1. **零硬编码魔数**：所有 Opcode、Class、CSR ID、MMIO 偏移、地址区间与 SKU 常量一律 `\`include "npu_isa_v1.svh"` 与 `\`include "npu_sku_params.svh"`，严禁手写常量副本。
2. **标准 `valid/ready` 握手稳定性**：全芯片所有跨模块及外部接口均遵循 AMBA 稳定规则——主端拉高 `valid` 后，在 `valid && ready` 握手拍完成之前，**严禁撤销 `valid` 或改变 `payload`**；且 `valid` 严禁组合依赖 `ready`（彻底杜绝组合环）。
3. **100% 纯可综合 SV（无内嵌 DPI-C）**：`rtl/` 内绝不出现 DPI-C、`$fopen`、不可综合延时 `#` 或 `initial` 状态逻辑；Verilator C++ Harness（`SimBackend` / L1 / L2 / L3）直接驱动 `Vnpu_top` 顶层 AXI4-Lite / AXI4 引脚。
4. **单时钟域核内与同步释放复位**：核内全部 7 大模块运行在单一时钟 `clk_core`，复位 `rst_core_n` 经 `soc_top` 两级异步复位、同步释放同步器产生；所有控制状态机与 `valid` 触发器必须复位，大存储阵列（`L1` / `ACC` / `IBUF` / `InstFIFO` / `S0..S255`）使用标准可综合 SRAM/RF 宏模板封装。

### 0.3 Stage 2 计划落盘目录与文件清单（严格限定 `rtl/`）
```text
rtl/
├── docs/p1_mas_pinlist.md          # [Stage 1 本文件] 冻结 Level-2 MAS 与 Pinlist
├── include/
│   ├── npu_isa_v1.svh              # [已冻结 SSOT · 严禁修改]
│   ├── npu_sku_params.svh          # [已冻结 SSOT · 严禁修改]
│   └── npu_p1_pkg.sv               # [Stage 2] 跨模块内部结构体包（5 管道命令快照、L1 请求包）
├── global_csu/global_csu.sv        # [Stage 2] 席位 1：AXI4-Lite Slave、MMIO、Doorbell、IRQ、WDT、PMU、Soft-Reset
├── core_frontend/
│   ├── core_frontend.sv            # [Stage 2] 席位 2：InstFIFO、64b 译码、Loop、AGU、Shadow CSR、Event SB
│   └── scalar_rf_256x32.sv         # [Stage 2] S0..S255 1 KB RF 宏封装（S0..S3 硬连线 RO）
├── tma/
│   ├── tma_top.sv                  # [Stage 2] 席位 3：TMA_LD + TMA_ST + TMA_COPY_L1 + 4KB 拆包 + AXI4 AR/R 仲裁
│   └── axi4_4kb_splitter.sv        # [Stage 2] 通用 48-bit 地址 4KB 边界拆包与 Burst 生成器
├── mxu/
│   ├── mxu_top.sv                  # [Stage 2] 席位 4：IBUF_A/B 预取 + PHYS_K0 折叠 MAC 阵列 + 双 Bank ACC
│   └── acc_dual_bank_32kb.sv       # [Stage 2] 2x16 KB (256x512b/Bank) 双 Bank 累加器 SRAM 宏
├── ppu/ppu_top.sv                  # [Stage 2] 席位 5：3 级融合流水线（Bias/Requant/Act/Clamp/ResAdd）
├── vector/vector_top.sv            # [Stage 2] 席位 6：16-lane INT8 / 8-lane INT32 SIMD ALU + 1-lane 标量模式
├── l1_xbar/
│   ├── l1_xbar.sv                  # [Stage 2] 席位 7：16-Bank (4x4 BG) 8-Master RR Crossbar + OOB 检测
│   └── sp_sram_512x256.sv          # [Stage 2] 单 Bank 16 KB (512x256b, 32B 字节写使能) SRAM 宏模板
└── soc_top/
    ├── npu_top.sv                  # [Stage 2] 2.2 顶层单核集成 + Reset Sync + 可选 Async AXI CDC
    └── async_fifo_gray.sv          # [Stage 2] 标准格雷码异步 FIFO（ASYNC_AXI_CDC=1 时例化）
```

---

## 1. 方案对比与选型留痕（为什么选 A 而不是 B）

本节对芯片 7 大模块与顶层集成中最关键的 **6 项微架构分叉** 给出量化硬账与淘汰理由，作为红队审查与后续 `G1.5 ECO` 决策依据。

### 1.1 MXU 执行形态：Tile-Streaming 缩减树 `16×PHYS_K0×16`（方案 A）vs 经典 2D 脉动波阵（方案 B）

| 评估维度 | 方案 A：Tile-Streaming `16×PHYS_K0×16` 点积缩减树 + `IBUF_A/B`（**采纳**） | 方案 B：经典 `16×16` 2D Output-Stationary 脉动阵列（K 维串行波阵） |
| :--- | :--- | :--- |
| **折叠系数 `PHYS_K0 ∈ {8,4,2}` 实现复杂度** | 单一 `sub_k = 0..(K0/PHYS_K0 - 1)` 计数器切换 `IBUF` 片选，**0 拍波阵填充/排空气泡**，3 配置控制逻辑 100% 同构 | `PHYS_K0` 改变需重构斜向错拍深度与 `M0+N0=32` 拍排空流水，小 `K_tiles`（如 `K=64, K_tiles=8`）气泡率高达 `32/(8+32)=80%` |
| **单 Tile 周期公式（`16×8×16`）** | `F = K0/PHYS_K0` 拍（`1` 拍 @ `K0=8`，`4` 拍 @ `K0=2`），流水线仅 2 级（Mul+Tree → ACC RMW） | 每次换输出 Tile 需 16 拍填波 + 16 拍排空，单 `16×64×16` 块有效利用率不足 35% |
| **面积与时序（1.0 GHz ASIC / 100 MHz KV260）** | `PHYS_K0=8`：2,048 个 8×8 乘法器 + 256 棵 8 输入加法树（深度 3 级 CSA），2 级流水轻松收敛 1.0 GHz；`PHYS_K0=2`：512 DSP48E2（41% XCK26） | 需 `16×16×8` 级跨 PE 寄存链，额外的 Skew/Deskew FF 面积高 ~12–18% |
| **与 `ACC` 双 Bank 契合度** | `16×16` 输出同拍整块更新，直接匹配 512-bit/拍双 Bank `ACC` | 需斜向逐行写回 `ACC`，控制与地址生成复杂 3× |

- **结论**：**选方案 A**。消除小矩阵波阵排空气泡，且 `PHYS_K0=8/4/2` 严格保持 Bit-Exact 零分叉。

### 1.2 L1 16-Bank 地址映射：块分区 Bank Group `{line_addr[12:11], line_addr[1:0]}`（方案 A）vs 低 4 位全交织 `line_addr[3:0]`（方案 B）

| 评估维度 | 方案 A：块分区 BG `BG = line_addr[12:11]` + 组内交织 `bank_in_bg = line_addr[1:0]`（**采纳**） | 方案 B：纯低位交织 `bank_id = line_addr[3:0]` |
| :--- | :--- | :--- |
| **多管道并发冲突率（A / B / Out / Res 并行）** | 编译器把 `A` 放 BG0 (`0x0000`)、`B` 放 BG1 (`0x0800`)、`Out` 放 BG2 (`0x1000`)、`Res/Bias` 放 BG3 (`0x1800`)，**跨张量并发冲突严格为 0%** | 任意 `>=16` 行张量横跨全部 16 Banks，`A(0x0000)` 与 `B(0x0200)` 在第 0 拍同时抢 Bank 0..3，**并发冲突率飙升至 25%–50%** |
| **单张量流式带宽（MXU 4-Line 读）** | 任意 4 个连续 Line 命中同 BG 内 4 个不同 Bank（`bank_in_bg = 0,1,2,3`），**128 B/cyc 满速零冲突** | 同为 128 B/cyc，但极易被另一管道打断 |
| **`pp_xor` 双缓冲隔离** | 每 BG 容量 `64 KB`（2,048 Lines），任何 `<=32 KB` 缓冲（`pp_xor <= 0x0400`）Ping/Pong **完全留在同一 BG 内不串扰** | 无法按 BG 隔离双缓冲 |
| **硬件译码开销** | 0 门（纯连线 `{line_addr[L1_ADDR_W-1:L1_ADDR_W-2], line_addr[1:0]}`），100% 参数化兼容 Gen-2 512 KB | 0 门 |

- **结论**：**选方案 A**（与 `@sw-compiler` `#12` 及 PM 裁决 `#15` 100% 锁定）。

### 1.3 Shadow CSR 写后读（WAR）消除：Issue 级按值快照 FIFO（方案 A）vs 硬件计分板停顿发射（方案 B）

| 评估维度 | 方案 A：Issue 级按值快照打入 5 管道 Command FIFO（**采纳**） | 方案 B：前端维护全局 CSR 忙位，等待旧指令退休后再允许 `CFG_SETI` |
| :--- | :--- | :--- |
| **流水并发与吞吐** | 编译器可在 `MXU` 仍在执行 Tile 0 时立刻改写 `CSR_TMA_LD_*` 或 `CSR_MXU_SHAPE` 发射 Tile 1，**零前端停顿** | 每次循环切张量（如 `TMA_LD` 依次搬 X、W、Bias）都要等前一条搬运完才能改 CSR，彻底摧毁双缓冲预取重叠 |
| **硬件代价** | 5 管道 FIFO 深度 8，单条快照 ~128–192 bit，总计 `5 × 8 × ~160b ≈ 6.4 Kbit`（~35 kGE / ~1.5% 4T 核面积） | 面积略省 ~20 kGE，但系统 MFU 暴跌 >40% |

- **结论**：**选方案 A**（ISA v1.0 §3.5 强制契约）。

### 1.4 Iter-1 `npu_top` AXI4 端口拓扑：单全双工 AXI4 Master + ID 前缀复用（方案 A）vs 双 AXI4 Master 口（方案 B）

| 评估维度 | 方案 A：单全双工 AXI4 Master（`AXI_NUM_PORTS=1`，AR/R 复用 IFETCH+TMA_LD，AW/W/B 独占 TMA_ST）（**采纳**） | 方案 B：双 256-bit AXI4 Master（Port0 读、Port1 写） |
| :--- | :--- | :--- |
| **全双工并发能力** | AXI4 原生读（AR/R）与写（AW/W/B）物理通道完全独立，**`TMA_LD` 与 `TMA_ST` 100% 全双工并发**；`IFETCH` 仅占 <1% 带宽 | 等效于把单口拆成只读口+只写口，Iter-1 单核无额外带宽增益 |
| **KV260 适配与 Verilator 复杂度** | 直连 `KV260_ITER1_K2` 的单口 `S_AXI_HP0_FPD`（`axi_num_ports=1`），省去 1 套 SmartConnect（省 ~3K LUT），`SimBackend` 仅挂载 1 个 AXI Slave 模型 | 需额外桥接器把双口合并到 KV260 HP0，增加面积与验证分支 |
| **Gen-1 满血 / Iter-3A 扩展性** | `npu_top` 保留 `parameter int AXI_NUM_PORTS = 1` 槽位，Iter-2B/3A 扩双口（HP0+HP1）零架构破坏 | 提前过度设计 |

- **结论**：**选方案 A**。

### 1.5 `S0..S255` 通用标量堆：RF 宏封装 + `S0..S3` 硬连线（方案 A）vs 纯触发器数组（方案 B）

| 评估维度 | 方案 A：1 KB Compiled RF / SDP BRAM 宏封装 + `S0..S3` 组合旁路（**采纳**） | 方案 B：`256 × 32-bit` 纯 DFF 数组（8,192 FFs） |
| :--- | :--- | :--- |
| **面积（4T ASIC / KV260）** | ASIC ~10–15 kGE（Compiled RF 宏）；KV260 仅 **1 块 BRAM18 / 128 LUTRAM** | ASIC ~50–65 kGE + 巨型 256:1 读 Mux（关键路径超标）；KV260 吃掉 ~8,200 FF + 4,000 LUT |
| **合规性** | 严格遵守 `agents/chip/2.1_rtl_module_designer.md` 第 5 节硬铁律（严禁 DFF 综合 `S0..S255`） | 直接违反铁律 |

- **结论**：**选方案 A**（`rtl/core_frontend/scalar_rf_256x32.sv` 独立封装，Yosys/Vivado 映射 SDP RAM，支持单拍读写并内置 `S0=0, S1=CORE_ID, S2=NUM_CORES, S3=CYCLE_LO` 硬连线旁路）。

### 1.6 Verilator 仿真边界：纯可综合顶层引脚驱动（方案 A）vs RTL 内嵌 DPI-C（方案 B）

| 评估维度 | 方案 A：纯可综合 SV `npu_top` + C++ Testbench 驱动 AXI 引脚（**采纳**） | 方案 B：在 RTL 内部插入 `import "DPI-C"` 读写内存 |
| :--- | :--- | :--- |
| **RTL 与网表真实性** | **100% 同一份源码**直通 Verilator、Yosys 综合与 Vivado KV260，完整覆盖 AXI4 4KB 拆包、握手反压与 `WSTRB` 协议 | 绕过真实 AXI 状态机，无法用 `faxi` 协议检查器验证，且须维护 `ifdef SYNTHESIS` 宏分支 |

- **结论**：**选方案 A**（与 `@verif-qa` `#9/#13` 联签确认）。

---

## 2. 上下游 SSOT 契约总表（Item 4）

### 2.1 Iter-1 P1 锁定指令集（19 条）精确位域与非法保留位检查表

下表严格派生自 `arch/configs/npu_isa_v1.jsonc`（`rtl/include/npu_isa_v1.svh`）及 `arch/specs/npu_isa_v1.md` 第五章。**译码器必须在单拍内对任意未列出的 `(CLASS, OPCODE)`、任意 `rsvd(0)` 非零位、或 `dtype` 不在 Iter-1 支持集合内触发 `IRQ_ILLEGAL_INSN`（严禁静默 NOP）**。

| # | 助记符 | `CLASS[63:60]` | `OPCODE[59:54]` | `FLAGS[53:48]` | `DST[47:32]` | `SRC0[31:16]` | `SRC1[15:0]` | `rsvd(0)` 必零校验位 | 归属管道 |
| :-: | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| 1 | `NOP` | `4'h0` (`SYS`) | `6'h00` | `0` | `0` | `0` | `0` | `[53:0] == 0` | Issue |
| 2 | `SET_EVENT` | `4'h0` | `6'h04` | `[2:0]=src_pipe(0..4)` | `event_mask[15:0]` | `0` | `0` | `[53:51]==0, [31:0]==0`; `src_pipe<=4` | `src_pipe` |
| 3 | `WAIT_EVENT` | `4'h0` | `6'h05` | `[3]=consume, [2:0]=dst_pipe(0..4,7)` | `event_mask[15:0]` | `0` | `0` | `[53:52]==0, [31:0]==0`; `dst_pipe∈{0..4,7}` | `dst_pipe` |
| 4 | `HALT` | `4'h0` | `6'h3F` | `[0]=notify_host` | `comp_code[15:0]` | `0` | `0` | `[53:49]==0, [31:0]==0` | All/CSU |
| 5 | `LOOP_BEGIN` | `4'h1` (`LOOP`) | `6'h00` | `[2]=dyn_sreg, [1:0]=lvl(0..3)` | `loop_cnt` 或 `sreg_addr` | `end_pc_off[15:0]` | `0` | `[53:51]==0, [15:0]==0`; `dyn_sreg=1` 时 `DST∈[0xF000,0xF0FF]`（否则 `ILLEGAL_INSN`） | Issue |
| 6 | `LOOP_END` | `4'h1` | `6'h01` | `[1:0]=lvl(0..3)` | `[7:0]=agu_upd_mask` | `0` | `0` | `[53:50]==0, [47:40]==0, [31:0]==0` | Issue |
| 7 | `AGU_INIT` | `4'h1` | `6'h02` | `[4]=rst_on_exit, [3]=mode, [2:0]=slot` | `init_hi` / `pp_xor` | `init_lo` / `init_l1` | `[5:4]=rst_lvl, [3:0]=pp_lvl_mask` | `[53]==0, [15:6]==0` | Issue |
| 8 | `AGU_STEP` | `4'h1` | `6'h03` | `[4:3]=lvl, [2:0]=slot` | `step[31:16]` | `step[15:0]` | `0` | `[53]==0, [15:0]==0` | Issue |
| 9 | `CFG_SETI` | `4'h2` (`CFG`) | `6'h00` | `[5:0]=csr_id` | `{DST, SRC0, SRC1} = imm48[47:0]` | ← | ← | 禁止写 `G0(0x00..07)`、未定义 CSR 或该 CSR 非法/未支持位（见 §2.2，译码拍立即触发） | Issue |
| 10 | `MOVI` | `4'h2` | `6'h02` | `[0]=is_fp16_low` | `sreg_dst` (`0xF004..0xF0FF`) | `imm32[31:16]` | `imm32[15:0]` | `[53:49]==0`; `is_fp16_low=1` 时 `SRC0==0`; 禁写 `S0..S3` 及 `>0xF0FF` | Issue |
| 11 | `TMA_LOAD_2D` | `4'h4` (`TMA_LD`) | `6'h00` | `[5]=zpad, [4]=bcast, [3]=use_agu, [2:0]=base_id` | `l1_or_lut_dst` (`@AGU`) | `ext_off_hi` / `@AGU_ext` | `ext_off_lo` / `0` | `use_agu=1` 时 `SRC1==0`; Iter-1 `bcast_en==1` 必触发 `IRQ_ILLEGAL_INSN` | `TMA_LD(0)` |
| 12 | `TMA_STORE_2D` | `4'h5` (`TMA_ST`) | `6'h00` | `[4]=clip, [3]=use_agu, [2:0]=base_id` | `ext_off_hi` / `@AGU_ext` | `ext_off_lo` / `0` | `l1_src` (`@AGU`) | `[53]==0`; `use_agu=1` 时 `SRC0==0` | `TMA_ST(1)` |
| 13 | `TMA_COPY_L1` | `4'h5` | `6'h02` | `[0]=mode_2d` | `l1_dst` (`@AGU`) | `l1_src` (`@AGU`) | `line_cnt` / `src_stride` | `[53:49]==0` | `TMA_ST(1)` |
| 14 | `MXU_GEMM` | `4'h6` (`MXU`) | `6'h00` | `[5]=wgt_same, [4]=acc_en, [3:0]=act_dtype` | `acc_dst` (`@AGU`) | `l1_a` (`@AGU`) | `l1_b` (`@AGU`) | Iter-1 仅允许 `act_dtype==INT8(0)` 且有效 `wgt_dtype==INT8(0)` | `MXU(2)` |
| 15 | `PPU_STORE` | `4'h7` (`PPU`) | `6'h00` | `[5]=acc_fp32, [4]=bias_en, [3:0]=out_dtype` | `l1_dst` (`@AGU`) | `acc_src` (`@AGU`) | `l1_bias` (`@AGU`) | Iter-1 仅允许 `acc_fp32==0` 且 `out_dtype==INT8(0)`（非 `INT8` 触发 `IRQ_ILLEGAL_INSN`） | `PPU(3)` |
| 16 | `VEC_ADD` | `4'h8` (`VEC`) | `6'h00` | `[5]=sat_en, [4]=src1_s, [3:0]=dtype` | `l1/sreg` (`@AGU`) | `l1/sreg` (`@AGU`) | `l1/sreg` (`@AGU`) | Iter-1 `dtype∈{INT8(0), INT32(3)}`; `src1_s=1` 时解引用 `SRC1∈[0xF000,0xF0FF]` | `VEC(4)` |
| 17 | `VEC_SUB` | `4'h8` | `6'h01` | `[5]=sat_en, [4]=src1_s, [3:0]=dtype` | `l1/sreg` (`@AGU`) | `l1/sreg` (`@AGU`) | `l1/sreg` (`@AGU`) | Iter-1 `dtype∈{INT8(0), INT32(3)}`; `src1_s=1` 时解引用 `SRC1∈[0xF000,0xF0FF]` | `VEC(4)` |
| 18 | `VEC_MUL` | `4'h8` | `6'h02` | `[5]=sat_en, [4]=src1_s, [3:0]=dtype` | `l1/sreg` (`@AGU`) | `l1/sreg` (`@AGU`) | `l1/sreg` (`@AGU`) | Iter-1 `dtype∈{INT8(0), INT32(3)}`; `src1_s=1` 时解引用 `SRC1∈[0xF000,0xF0FF]` | `VEC(4)` |
| 19 | `VEC_MAX` | `4'h8` | `6'h04` | `[4]=src1_s, [3:0]=dtype` | `l1/sreg` (`@AGU`) | `l1/sreg` (`@AGU`) | `l1/sreg` (`@AGU`) | `[53]==0`; Iter-1 `dtype∈{INT8(0), INT32(3)}`; `src1_s=1` 时 `SRC1∈[0xF000,0xF0FF]` | `VEC(4)` |

### 2.2 P1 Shadow CSR 精确映射与权限表（`csr_id[5:0]`, 48-bit）

| `CSR_ID` | SSOT 宏名 | 写权限 | 48-bit 精确字段拆解（`[47:0]`） | Iter-1 复位值 | `CFG_SETI` 译码拍非法位检查（`#23 P0-4` 统一锁定） |
| :---: | :--- | :---: | :--- | :---: | :--- |
| `6'h00..07` | `CSR_EXT_BASE_0..7` | **Host MMIO 只写 / Core 只读** | `[47:0] base_addr` | `48'h0` | Core `CFG_SETI` 写即触发 `IRQ_ILLEGAL_INSN` |
| `6'h08..0B` | `CSR_QUANT_0..3` | Compiler RW | `[42] scale_is_fp16`, `[41:40] gran(0:Tensor,1:Ch)`, `[39:32] shift_amt`, `[31:16] scale_u16/l1_addr`, `[15:0] zp_i16/l1_addr` | `48'h0` | `[47:43]!=0` 或 `scale_is_fp16==1` 或 `gran>=2` 或 **`shift_amt > 8'd47`** → 译码拍立即 `IRQ_ILLEGAL_INSN` |
| `6'h0C..0F` | `CSR_POSTOP_0..3` | Compiler RW | `[37] res_add_en`, `[36:35] round_mode(0:RNE,1:RTZ)`, `[34:32] act_type(0:NONE,1:RELU,2:CLAMP,3:RELU6)`, `[31:16] clamp_max_i16`, `[15:0] clamp_min_i16` | `48'h0000_007F_FF80` (`[-128,127]`) | `[47:38]!=0` 或 `round_mode>=2` 或 `act_type>=4` → `IRQ_ILLEGAL_INSN` |
| `6'h10` | `CSR_EXT_AXI_ATTR` | Compiler RW | `[23:0]` 8×3b `mem_attr`（Gen-1 仅支持 `0:DDR`） | `48'h0` | `[47:24]!=0` → `IRQ_ILLEGAL_INSN` |
| `6'h11` | `CSR_WGT_DEQUANT` | Compiler RW | `[40] sym`, `[39:36] scale_dtype`, `[35:32] grp_log2`, `[31:16] l1_scale`, `[15:0] l1_zp` | `48'h0` | `[47:41]!=0`（Iter-1 存而不启用 W4A8） |
| `6'h18` | `CSR_TMA_LD_STRIDE` | Compiler RW | `[47:16] ext_stride_B`, `[15:0] l1_stride_lines` | `48'h0` | 全 48b 合法 |
| `6'h19` | `CSR_TMA_LD_SHAPE` | Compiler RW | `[47:32] rows`, `[31:16] row_bytes`, `[15:0] pad_val` | `48'h0` | 全 48b 合法 |
| `6'h1A` | `CSR_TMA_LD_ATTR` | Compiler RW | `[4] sparse_24_en`, `[3:0] ld_dtype` | `48'h0` | `[47:5]!=0` 或 `sparse_24_en!=0` → `IRQ_ILLEGAL_INSN` |
| `6'h20` | `CSR_TMA_ST_STRIDE` | Compiler RW | `[47:16] ext_stride_B`, `[15:0] l1_stride_lines` | `48'h0` | 全 48b 合法 |
| `6'h21` | `CSR_TMA_ST_SHAPE` | Compiler RW | `[47:32] rows`, `[31:16] row_bytes`, `[15:0] pad_val` | `48'h0` | 全 48b 合法 |
| `6'h22` | `CSR_TMA_ST_ATTR` | Compiler RW | `[3:0] st_dtype` | `48'h0` | `[47:4]!=0` → `IRQ_ILLEGAL_INSN` |
| `6'h28` | `CSR_MXU_SHAPE` | Compiler RW | `[47] sparse`, `[46] gemv_fold`, `[45:42] wgt_dtype`, `[41:28] M_tiles`, `[27:14] N_tiles`, `[13:0] K_tiles` | `48'h0` | Iter-1 `sparse!=0` 或 `gemv_fold!=0` → `IRQ_ILLEGAL_INSN` |
| `6'h29` | `CSR_PPU_ATTR` | Compiler RW | `[47:32] res_l1_addr`, `[31:16] dst_stride`, `[15:12] res_dtype`, `[3:2] postop_id`, `[1:0] quant_id` | `48'h0` | `[11:4]!=0` → `IRQ_ILLEGAL_INSN` |
| `6'h30` | `CSR_VEC_SHAPE` | Compiler RW | `[47] row_bcast_en`, `[46:32] rows`, `[31:16] vec_len`, `[15:0] row_stride_lines` | `48'h0` | 全 48b 合法 |

### 2.3 片上标准张量排布与 L1 16-Bank 映射契约（PM Ruling `#15` 锁定）

1. **L1 16-Bank / 4-BG 物理地址译码**（`L1_KB = 256` → `L1_MAX_LINES = 8192`, `L1_ADDR_W = 13`）：
   - 合法范围：`line_addr ∈ [16'h0000, 16'h1FFF]`（超出即置 `IRQ_L1_OOB`）
   - `bank_group[1:0] = line_addr[L1_ADDR_W-1 : L1_ADDR_W-2]`（256 KB 为 `line_addr[12:11]`：BG0=`0x0000..0x07FF`, BG1=`0x0800..0x0FFF`, BG2=`0x1000..0x17FF`, BG3=`0x1800..0x1FFF`）
   - `bank_in_bg[1:0] = line_addr[1:0]`（连续 4 Line 命中同 BG 的 4 个独立 Bank → 128 B/cyc）
   - `bank_id[3:0]    = {bank_group[1:0], bank_in_bg[1:0]}`
   - `row_in_bank[8:0]= line_addr[L1_ADDR_W-3 : 2]`（`line_addr[10:2]`, 512 行 × 32 B = 16 KB/Bank）
2. **标准张量 L1/ACC 布局**：
   - **`A`（`l1_a`, INT8）**：行主序 `[M_tiles * 16, K_tiles * 8]`，行步长 `a_row_stride_lines = (K_tiles * 8 + 31) >> 5`（有效字节 `[0 .. K_tiles*8 - 1]`，例：`16×64` → `2` Lines/行，共 32 Lines）。
   - **`B`（`l1_b`, INT8）**：分形块 `(k_t, n_t, k0=8, n0=16)`，每个 `8×16` 微块占连续 **4 个 32B Line（128 B）**；微块内 `k0=0..7` 每两行合占 1 Line：`line = l1_b + (k_t * N_tiles + n_t) * 4 + (k0 >> 1)`，字节偏移 `(k0 & 1) * 16 + n0`。
   - **`ACC`（`0xC000..0xC1FF` / `0xC800..0xC9FF`, INT32）**：块主序，`(m_t, n_t)` 块基址 `acc_base + (m_t * N_tiles + n_t) * 32` Lines；块内 `16×16` 行主序 INT32（每行 16×4B = 64B = 2 Lines = 512 bit）。
   - **`Bias`（`l1_bias_addr`, INT32）**：连续 `int32[N_tiles * 16]`，共 `2 * N_tiles` Lines（每 Line 8 个 INT32）。
   - **`Out`（`l1_dst`）与 `Res`（`res_l1_addr`）**：行主序 `[M_tiles * 16, N_tiles * 16]`，行步长 `eff_stride = (CSR_PPU_ATTR.dst_stride != 0) ? CSR_PPU_ATTR.dst_stride : ((N_tiles * 16 * out_elem_B + 31) >> 5)`。

---

## 3. 七大硬件子模块 + `npu_top` 详细 MAS 规格（Items 1, 2, 3）

### 3.1 席位 1：`Global CSU`（`rtl/global_csu/global_csu.sv`）

#### (1) 精确端口表（Pinlist）
| 信号名 | 方向 | 位宽 | 时钟/复位 | 协议与功能说明 |
| :--- | :---: | :---: | :---: | :--- |
| `clk_core` / `rst_core_n` | IN | 1 / 1 | `clk_core` | 主时钟与同步释放低有效复位 |
| `s_axil_*`（AW/W/B/AR/R） | IN/OUT | 16b addr / 32b data | `clk_core` | 标准 AXI4-Lite Slave（经 `soc_top` 可选 CDC 后接入） |
| `irq_out` | OUT | 1 | `clk_core` | 高电平有效中断：`|(csu_irq_status & csu_irq_enable)` |
| `core_start_valid` / `core_start_ready` | OUT / IN | 1 / 1 | `clk_core` | 门铃触发脉冲启动 `core_frontend`（自动清核内状态） |
| `core_cmd_base_addr` | OUT | `NPU_EXT_ADDR_BITS` (48) | `clk_core` | 48-bit 指令流物理起始地址（64B 对齐） |
| `core_cmd_len_bytes` | OUT | 32 | `clk_core` | 指令流总字节数（8B 整数倍） |
| `core_soft_rst_req` | OUT | 1 | `clk_core` | 经 AXI 排空后拉高 1 拍的核内同步软复位脉冲 |
| `core_halt_valid` | IN | 1 | `clk_core` | `core_frontend` 完成 `HALT` 且 5 管道与 AXI 全排空时拉高 |
| `core_halt_notify` / `core_comp_code` | IN | 1 / 16 | `clk_core` | `HALT` 指令携带的 `notify_host` 与 `completion_code[15:0]` |
| `core_fault_valid` / `core_fault_irq_mask` | IN | 1 / 7 | `clk_core` | 核内/TMA/L1 异常上报（bit[1..6] 对应 `ILLEGAL_INSN..WDT_TIMEOUT`） |
| `core_cur_pc` | IN | 30 | `clk_core` | 当前指令字 PC（`CSU_CORE_STATUS[29:0]`） |
| `axi_inflight_any` | IN | 1 | `clk_core` | `tma_top` 上报：存在任意未完成 AXI4 Read/Write 事务时为 `1` |
| `ext_base_addr_o [0:7]` | OUT | `8 × 48` | `clk_core` | 镜像至核内只读 `CSR_EXT_BASE_0..7` |
| `pipe_exec_busy_i` | IN | 5 | `clk_core` | 5 条执行管道忙标志 `[TMA_LD, TMA_ST, MXU, PPU, VEC]`（不含 `WAIT_EVENT` 停顿） |
| `perf_cycle_lo_o` | OUT | 32 | `clk_core` | 回灌至 `core_frontend` 只读标量槽 `S3 (CYCLE_LO)` |

#### (2) MMIO 寄存器映射与核心状态机伪码
全部偏移直接引用 `rtl/include/npu_isa_v1.svh` 常量：
- `CSU_ISA_VER (0x0000)` RO = `32'h0101_0000`
- `CSU_CAP_MASK_LO (0x0004)` RO = `32'h0000_0001`（`INT8=1`）；`CSU_CAP_MASK_HI (0x0008)` RO = `32'h0`
- `CSU_SKU_GEOM (0x000C)` RO = `32'h1040_0448`（`NUM_CORES=1, L1=4×64KB, L2=0, MXU={M0/4=4, N0/4=4, K0=8}`）
- `CSU_IRQ_STATUS (0x0010)` RW1C：`[0] ALL_DONE, [1] ILLEGAL_INSN, [2] L1_OOB, [3] AXI_BUS_ERR, [4] EVENT_OVF, [5] LOOP_STACK_ERR, [6] WDT_TIMEOUT`
- `CSU_IRQ_ENABLE (0x0014)` RW：复位值 `0`
- `CSU_SOFT_RESET (0x0018)` WO：`[31] GLOBAL_RST`, `[0] CORE_RST_MASK[0]`
- `CSU_CORE_HALT_MASK (0x001C)` RO：`[0]`（核 0 正常停机置 1，门铃或复位清 0）
- Core 0 窗口（`CSU_CORE0_BASE = 0x0040`）：`+0x00 CMD_BASE_LO`、`+0x04 CMD_BASE_HI[15:0]`、`+0x08 CMD_LEN`、`+0x0C DOORBELL (WO)`、`+0x10 CORE_STATUS = {state[1:0], cur_pc[29:0]}`、`+0x14 COMP_CODE[15:0]`
- `CSU_EXT_BASE0_LO/HI (0x0100..0x013C)` RW：8 组 48-bit 外部基址
- `CSU_PERF_CYCLE_LO/HI (0x0180/0x0184)` RO；`CSU_PERF_PIPE_BUSY0..4 (0x0188..0x0198)` RO

```text
// Global CSU 内部 3-bit FSM 状态枚举与 2-bit CSU_CORE_STATUS[31:30] 精确映射（#23 P0-5 锁定）：
//   ST_IDLE        (3'd0) -> CSU_CORE_STATUS[31:30] = 2'b00 (IDLE)
//   ST_RUN         (3'd1) -> CSU_CORE_STATUS[31:30] = 2'b01 (RUN)
//   ST_HALT        (3'd2) -> CSU_CORE_STATUS[31:30] = 2'b10 (HALT)
//   ST_FAULT       (3'd3) -> CSU_CORE_STATUS[31:30] = 2'b11 (FAULT)
//   ST_FAULT_DRAIN (3'd4) -> CSU_CORE_STATUS[31:30] = 2'b01 (RUN, 严禁提前报 IDLE/FAULT，待 AXI 排空后转 ST_FAULT)
//   ST_RESET_DRAIN (3'd5) -> CSU_CORE_STATUS[31:30] = 2'b01 (RUN, 严格非 IDLE，仅在 !axi_inflight_any 后转 ST_IDLE=2'b00!)

on_clock:
  // 1. 软复位最高优先级（防 AXI 挂死：先排空在途 AXI 再发核内复位）
  if (mmio_wr(CSU_SOFT_RESET) && (wdata[31] || wdata[0])):
      pending_global_rst <= wdata[31];
      core_stop_fetch    <= 1'b1;
      fsm_state          <= ST_RESET_DRAIN;

  case (fsm_state):
    ST_IDLE, ST_HALT, ST_FAULT:
      if (mmio_wr(CSU_CORE_DOORBELL) && wdata[0] == 1'b1):
          // 门铃校验：CMD_BASE 须 64B 对齐且 CMD_LEN > 0 且 8B 对齐，否则立刻报错
          if (cmd_base[5:0] != 6'b0 || cmd_len == 0 || cmd_len[2:0] != 3'b0):
              irq_status[ILLEGAL_INSN] <= 1'b1;
              fsm_state <= ST_FAULT;
          else:
              perf_cycle <= 64'd0; perf_pipe_busy[0..4] <= 32'd0;
              core_halt_mask[0] <= 1'b0; wdt_cnt <= 32'd0;
              core_start_valid <= 1'b1; // 通知 Frontend 清 EVT/Loop/AGU 与 Shadow CSR(G1..G6) 并启动取指
              fsm_state <= ST_RUN;

    ST_RUN:
      perf_cycle <= perf_cycle + 64'd1;
      for p in 0..4:
          if (pipe_exec_busy_i[p] && perf_pipe_busy[p] != 32'hFFFF_FFFF)
              perf_pipe_busy[p] <= perf_pipe_busy[p] + 32'd1;
      // 看门狗：WDT_LIMIT 参数化（默认 2^28 拍，仿真可配小）
      wdt_cnt <= (any_pipe_progress) ? 32'd0 : (wdt_cnt + 32'd1);

      if (core_fault_valid || (wdt_cnt == WDT_LIMIT)):
          latched_fault_mask <= core_fault_valid ? core_fault_irq_mask : (7'b1 << 6);
          latched_fault_pc   <= core_cur_pc;
          core_stop_fetch    <= 1'b1;
          fsm_state          <= ST_FAULT_DRAIN;
      else if (core_halt_valid && !axi_inflight_any):
          core_comp_code     <= core_comp_code_in;
          core_halt_mask[0]  <= 1'b1;
          if (core_halt_notify) irq_status[ALL_DONE] <= 1'b1;
          fsm_state          <= ST_HALT;

    ST_FAULT_DRAIN:
      // 强制等待全部在途 AXI4 burst 收到 RLAST/BRESP 后再置位异常中断！
      if (!axi_inflight_any):
          irq_status |= latched_fault_mask;
          fsm_state  <= ST_FAULT; // CSU_CORE_STATUS[31:30] = 2'b11

    ST_RESET_DRAIN:
      // 在 !axi_inflight_any 之前 CSU_CORE_STATUS[31:30] 恒输出 2'b01 (RUN)，杜绝驱动提前拆 DMA
      if (!axi_inflight_any):
          core_soft_rst_req <= 1'b1; // 1 拍脉冲清核内全部状态
          core_stop_fetch   <= 1'b0;
          core_halt_mask    <= 1'b0;
          if (pending_global_rst):
              irq_status <= 0; irq_enable <= 0; ext_base[0..7] <= 0;
              perf_cycle <= 0; perf_pipe_busy[0..4] <= 0; comp_code <= 0;
          fsm_state <= ST_IDLE; // 此时 CSU_CORE_STATUS[31:30] 转为 2'b00 (IDLE)，驱动轮询退出
```

#### (3) 边界与异常语义
- **写只读寄存器 / 读未定义偏移**：均返回 AXI-Lite `OKAY (2'b00)`，写 RO 静默忽略，读未定义返回 `32'h0`（避免 Linux `mmap` 触发内核 Bus Error）。
- **RW1C 与同拍硬件置位优先级**：若软件在同一拍向 `CSU_IRQ_STATUS[k]` 写 `1` 清除，同时硬件事件拉高 `set[k]`，规则为 `irq_status[k] <= (irq_status[k] & ~wdata[k]) | hw_set[k]`（硬件新事件不丢失）。
- **RUN 态重敲门铃**：`RUN` 态写 `DOORBELL` 被硬件静默忽略并保持运行态（单提交串行契约）。

---

### 3.2 席位 2：`Core Frontend`（`rtl/core_frontend/core_frontend.sv`）

#### (1) 精确端口表与 5 管道快照命令结构体（`npu_p1_pkg.sv`）
| 信号组 | 方向 | 位宽 | 说明 |
| :--- | :---: | :---: | :--- |
| `clk_core` / `rst_core_n` / `soft_rst_i` | IN | 1 / 1 / 1 | 时钟、硬复位、CSU 同步软复位 |
| `start_valid` / `cmd_base_addr` / `cmd_len_bytes` / `stop_fetch_i` | IN | 1 / 48 / 32 / 1 | 来自 `Global CSU` |
| `ext_base_addr_i [0:7]` / `perf_cycle_lo_i` | IN | `8×48` / 32 | 只读 `CSR_EXT_BASE_0..7` 与 `S3` |
| `halt_valid_o` / `halt_notify_o` / `comp_code_o` / `cur_pc_o` | OUT | 1 / 1 / 16 / 30 | 上报 `Global CSU` |
| `fault_valid_o` / `fault_irq_mask_o` | OUT | 1 / 7 | `ILLEGAL_INSN` / `EVENT_OVF` / `LOOP_STACK_ERR` / `L1_OOB` |
| `ifetch_req_valid/ready` / `ifetch_req_addr[47:0]` / `ifetch_req_len[15:0]` | OUT/IN | 1/1/48/16 | 向 `tma_top` AR 仲裁器发起指令流突发读 |
| `ifetch_rsp_valid/ready` / `ifetch_rsp_data[63:0]` / `ifetch_rsp_err` | IN/OUT | 1/1/64/1 | 64-bit 指令回流至 4 KB `InstFIFO`（`512×64b`） |
| `cmd_tma_ld_valid/ready` / `cmd_tma_ld_o` (`tma_ld_cmd_t`, 192b) | OUT/IN | 1/1/192 | `TMA_LD` 快照命令 FIFO 出队口（深度 8） |
| `cmd_tma_st_valid/ready` / `cmd_tma_st_o` (`tma_st_cmd_t`, 192b) | OUT/IN | 1/1/192 | `TMA_ST` 快照命令 FIFO 出队口（深度 8） |
| `cmd_mxu_valid/ready` / `cmd_mxu_o` (`mxu_cmd_t`, 128b) | OUT/IN | 1/1/128 | `MXU` 快照命令 FIFO 出队口（深度 8） |
| `cmd_ppu_valid/ready` / `cmd_ppu_o` (`ppu_cmd_t`, 224b) | OUT/IN | 1/1/224 | `PPU` 快照命令 FIFO 出队口（深度 8） |
| `cmd_vec_valid/ready` / `cmd_vec_o` (`vec_cmd_t`, 160b) | OUT/IN | 1/1/160 | `VEC` 快照命令 FIFO 出队口（深度 8） |
| `evt_set_valid_i [0:4]` / `evt_set_mask_i [0:4][15:0]` / `evt_set_ready_o [0:4]` | IN/IN/OUT | 5 / 5×16 / 5 | 5 管道退休点 `SET_EVENT` 回报（满 15 拉低 `ready` 并置 `EVENT_OVF`） |
| `pipe_idle_i [0:4]` | IN | 5 | 5 管道执行器空闲信号（供 `HALT` 排空判定） |
| `sreg_vec_wr_en_i` / `sreg_vec_wr_idx_i[7:0]` / `sreg_vec_wr_data_i[31:0]` | IN | 1 / 8 / 32 | `VEC` 管道 1-lane 标量写回 `S4..S255` |
| `sreg_vec_rd_idx0/1[7:0]` / `sreg_vec_rd_data0/1[31:0]` | IN/OUT | 2×8 / 2×32 | `VEC` 管道读取标量操作数 `S0..S255` |

> **5 管道快照命令结构体核心字段（`npu_p1_pkg.sv`，均包含 `is_set_evt`、`is_wait_evt`、`evt_mask[15:0]`、`evt_consume` 统一控制头）**：
> - `tma_ld_cmd_t`（192b）：`{ctrl_hdr, ext_addr48, l1_dst16, ext_stride32, l1_stride16, rows16, row_bytes16, pad_val16, zero_pad, ld_dtype4}`
> - `tma_st_cmd_t`（192b）：`{ctrl_hdr, opcode6(STORE_2D|COPY_L1), mode_2d, ext_addr48, l1_src16, l1_dst16, ext_stride32, l1_stride16, src_stride_or_cnt16, rows16, row_bytes16}`
> - `mxu_cmd_t`（128b）：`{ctrl_hdr, acc_dst16, l1_a16, l1_b16, acc_en, act_dtype4, wgt_dtype4, m_tiles14, n_tiles14, k_tiles14}`
> - `ppu_cmd_t`（224b）：`{ctrl_hdr, l1_dst16, acc_src16, l1_bias16, bias_en, out_dtype4, m_tiles14, n_tiles14, csr_ppu_attr48, csr_quant48, csr_postop48}`
> - `vec_cmd_t`（160b）：`{ctrl_hdr, opcode6, dtype4, sat_en, src1_scalar, dst16, src0_16, src1_16, csr_vec_shape48}`

#### (2) 核心状态机、4 级 Loop、`@AGU0..7` 与 16×4b Event Scoreboard 伪码
```text
// 1. 取指与 4 KB InstFIFO（512 x 64-bit 指令缓存，支持 0 气泡 Loop 回跳）
//    - Iter-1 程序 <= 4 KB 时整段驻留 InstFIFO（按 PC 索引直读，Loop 跳转 0 气泡、0 额外 DDR 读）
//    - 若程序 > 4 KB：环形窗口缓存，PC 命中直接 1 拍读出，未命中触发 AXI4 Burst 重填

// 2. 单拍译码 + @AGU 透明解引用（Issue 级）
function resolve_agu(addr16):
    if (addr16[15:3] == 13'h1DE0): // 0xEF00..0xEF07
        slot = addr16[2:0]
        return agu[slot].base_acc ^ (agu[slot].pp_phase ? agu[slot].pp_xor : 0)
    else:
        return addr16

// 3. 4 级硬件循环（LOOP_BEGIN / LOOP_END）与 @AGU 步进
on LOOP_BEGIN(lvl, dyn_sreg, dst, end_pc_off):
    if (loop_active[lvl]): raise LOOP_STACK_ERR
    if (dyn_sreg):
        // #23 P0-4 合法性检查：动态循环计数地址必须落入物理标量槽 [0xF000, 0xF0FF]
        if (dst < 16'hF000 || dst > 16'hF0FF): raise ILLEGAL_INSN
        cnt = sreg[dst[7:0]]
    else:
        cnt = dst
    if (cnt == 0):
        pc <= pc + 1 + end_pc_off // 0 次迭代直接跳过循环体
    else:
        loop_active[lvl]   <= 1;
        loop_start_pc[lvl] <= pc + 1;
        loop_cnt[lvl]      <= cnt;
        loop_init_cnt[lvl] <= cnt;
        // 为 reset_on_exit && reset_lvl==lvl 的 AGU 备份入口 base_acc
        for s in 0..7:
            if (agu[s].reset_on_exit && agu[s].reset_lvl == lvl)
                agu[s].saved_base <= agu[s].base_acc;
        pc <= pc + 1;

on LOOP_END(lvl, agu_upd_mask):
    if (!loop_active[lvl]): raise LOOP_STACK_ERR
    if (loop_cnt[lvl] > 1):
        loop_cnt[lvl] <= loop_cnt[lvl] - 1;
        for s in 0..7:
            if (agu_upd_mask[s]):
                agu[s].base_acc <= agu[s].base_acc + agu[s].step[lvl]; // 32b(EXT) 或 16b(L1) 有符号补码加
                if (agu[s].pp_lvl_mask[lvl]) agu[s].pp_phase <= ~agu[s].pp_phase;
        pc <= loop_start_pc[lvl]; // 0 气泡回跳，下拍直接发射 start_pc
    else:
        loop_active[lvl] <= 0;
        for s in 0..7:
            if (agu[s].reset_on_exit && agu[s].reset_lvl == lvl):
                agu[s].base_acc <= agu[s].saved_base;
                agu[s].pp_phase <= 0;
        pc <= pc + 1;

// 4. 16 x 4-bit Event Scoreboard（每管道队头下沉 WAIT，退休点上报 SET）
//    - WAIT_EVENT(dst_pipe == PIPE_ISSUE(7)): 阻塞前端 Issue 直至 (evt_cnt[i] > 0 for all i in mask)
//    - WAIT_EVENT(dst_pipe in 0..4): 作为控制命令压入目标管道 FIFO，绝不阻塞前端向其他管道发射！
//      目标管道队头见到 is_wait_evt 时等待全部 mask 对应 evt_cnt[i] > 0，同拍消耗(consume_en ? -1 : 0)并弹出。
//    - SET_EVENT(src_pipe in 0..4): 压入 src_pipe FIFO，紧跟前一条执行指令退休后拉高 evt_set_valid[p]：
//      若任意 i in mask 已达 15 且本拍无同槽 consume -1，则拉低 evt_set_ready[p] 反压阻塞并上报 EVENT_OVF！
//    - 同拍多源 SET + WAIT 冲突解决：每个事件槽 evt_cnt[i] 单拍计算净增量 (+sum(sets) - sum(consumes))，
//      若新值 > 15 则反压最高编号产生方并触发 EVENT_OVF。
```

#### (3) 边界与异常语义
- **PC 越界保护**：若 `pc * 8 >= cmd_len_bytes` 且未遇到 `HALT`，立即触发 `IRQ_ILLEGAL_INSN`。
- **任务启动自动清零**：`start_valid` 握手拍自动清零 `EVT[0..15]`、4 级 `loop_active[0..3]`、`@AGU0..7` 与 `Shadow CSR (G1..G6)` 至复位值（`G0` 保持 Host MMIO 写入值）。
- **`HALT` 排空顺序**：前端译出 `HALT` 后立即停止发射新指令，等待 **全部 5 条快照 FIFO 空 (`fifo_empty[0..4]`) 且全部 5 条执行引擎空闲 (`pipe_idle_i[0..4]`)** 后，向 `Global CSU` 拉高 `halt_valid_o`。

---

### 3.3 席位 3：`TMA_LD & TMA_ST`（`rtl/tma/tma_top.sv` + `axi4_4kb_splitter.sv`）

#### (1) 精确端口表（Pinlist）
| 信号组 | 方向 | 位宽 | 说明 |
| :--- | :---: | :---: | :--- |
| `clk_core` / `rst_core_n` / `soft_rst_i` | IN | 1 / 1 / 1 | 主时钟与复位 |
| `cmd_tma_ld_valid/ready` / `cmd_tma_ld_i` | IN/OUT | 1 / 1 / 192 | `TMA_LD` 快照命令（含 `SET/WAIT_EVENT` 控制包） |
| `cmd_tma_st_valid/ready` / `cmd_tma_st_i` | IN/OUT | 1 / 1 / 192 | `TMA_ST` 快照命令（`TMA_STORE_2D` / `TMA_COPY_L1`） |
| `ifetch_req_*` / `ifetch_rsp_*` | IN/OUT | 48b addr / 64b data | 与 `core_frontend` 指令预取对接 |
| `l1_ld_wr_*`（写 L1 端口） | OUT/IN | 16b addr / 256b data / 32b wstrb | 接 `l1_xbar` Port 0（单拍写 1 Line = 32B，支持字节写使能） |
| `l1_st_rd_*`（读 L1 端口） | OUT/IN | 16b addr / 256b data | 接 `l1_xbar` Port 1（供 `TMA_STORE_2D` 与 `TMA_COPY_L1` 读） |
| `l1_cp_wr_*`（拷贝写 L1 端口） | OUT/IN | 16b addr / 256b data / 32b wstrb | 复用 `l1_st_wr` 或独立端口写回 `TMA_COPY_L1` 目的行 |
| `m_axi_*`（AW/W/B/AR/R） | OUT/IN | `AXI_ADDR_W=48`, `AXI_DATA_W=256/128`, `AXI_ID_W=4` | 全双工 AXI4 Master（接 `soc_top`） |
| `evt_set_ld/st_*` / `pipe_busy_ld/st_o` / `pipe_idle_ld/st_o` | OUT/IN | — | 退休事件与 PMU 忙闲信号 |
| `axi_inflight_any_o` / `fault_valid_o` / `fault_irq_mask_o` | OUT | 1 / 1 / 7 | 供 `Global CSU` 排空判定与 `L1_OOB` / `AXI_BUS_ERR` 上报 |

#### (2) 核心状态机与 4 KB 边界拆包算法伪码
```text
// 1. 通用 4 KB 边界拆包器（axi4_4kb_splitter.sv，参数化 BEAT_BYTES = AXI_DATA_W / 8，MAX_BEATS = 16）
//    输入: cur_addr[47:0], rem_bytes[15:0]
//    计算单笔 AXI Burst 合法长度：
bytes_to_4kb     = 13'd4096 - {1'b0, cur_addr[11:0]};
aligned_addr     = {cur_addr[47:LOG2_BEAT_B], {LOG2_BEAT_B{1'b0}}};
first_beat_off   = cur_addr[LOG2_BEAT_B-1:0];
max_burst_bytes  = MAX_BEATS * BEAT_BYTES - first_beat_off;
chunk_bytes      = min(rem_bytes, min(bytes_to_4kb, max_burst_bytes));
num_beats        = (first_beat_off + chunk_bytes + BEAT_BYTES - 1) >> LOG2_BEAT_B;
axlen            = num_beats - 1; // 保证 0 <= axlen <= 15 且末字节地址不跨 4KB 边界

// 2. TMA_LOAD_2D 执行流（支持任意 DDR 字节对齐、任意 row_bytes 非 32B 对齐尾块、128b/256b AXI）
for r in 0 .. rows - 1:
    row_ext_addr = ext_addr48 + r * ext_stride_B;
    row_l1_base  = l1_dst16   + r * l1_stride_lines;
    // OOB 预检：写目标若在 L1 物理区间 [0, L1_MAX_LINES) 之外（且非 LUT_SRAM 0xE000..0xE07F），
    //           立即拉高 fault_irq_mask[L1_OOB] 并中止发新 AR！
    // 读回字节经 Byte-Aligner 移位拼装成完整 32B L1 Line（不足 32B 的行尾字节：
    //   zero_pad_en=1 时补 pad_val[7:0] 且全 32B wstrb=32'hFFFF_FFFF；
    //   zero_pad_en=0 时仅拉高有效字节的 wstrb，不破坏 L1 同行剩余字节）。

// 3. TMA_STORE_2D 执行流（全双工独立于 TMA_LOAD_2D）
for r in 0 .. rows - 1:
    row_ext_addr = ext_addr48 + r * ext_stride_B;
    row_l1_base  = l1_src16   + r * l1_stride_lines;
    // 从 L1 读出 ceil(row_bytes / 32) 行，经 Byte-Shifter 对齐至 row_ext_addr[LOG2_BEAT_B-1:0]，
    // 逐拍生成精确 WSTRB（首拍低位掩码 + 末拍高位掩码），经 axi4_4kb_splitter 拆分 AW/W 事务。
    // 【关键退休铁律】：必须等待该条 TMA_STORE_2D 派发的全部 AW 收到对应 BVALID/BRESP（wr_outst == 0）后，
    // 才允许退休并触发紧随的 SET_EVENT 或拉高 pipe_idle_st_o！

// 4. TMA_COPY_L1 执行流（挂载于 TMA_ST 管道；#23 P1-5 尾字节掩码锁定）
//    mode_2d==0: for i in 0..line_cnt-1:
//                  L1[l1_dst + i] <- L1[l1_src + i] (wstrb = 32'hFFFF_FFFF, 1 Line/拍流水)
//    mode_2d==1: lines_per_row = (row_bytes + 31) >> 5;
//                tail_bytes    = row_bytes[4:0]; // 0 表示整行 32B 对齐
//                for r in 0..rows-1:
//                  for c in 0..lines_per_row-1:
//                    wstrb = (c == lines_per_row-1 && tail_bytes != 0)
//                            ? ((32'h1 << tail_bytes) - 32'h1) : 32'hFFFF_FFFF;
//                    L1[l1_dst + r*l1_stride_lines + c] <-(wstrb) L1[l1_src + r*src_l1_stride_lines + c];
//                // 严禁踩脏目的行尾块之外的剩余字节！
```

#### (3) 边界与异常语义
- **`rows == 0` 或 `row_bytes == 0`**：合法空搬运，0 笔 AXI 事务，1 拍直接退休（不死锁）。
- **AXI 总线错（`RRESP != 2'b00` 或 `BRESP != 2'b00`）**：立即锁存 `fault_irq_mask[AXI_BUS_ERR]`，停止新请求发送，继续消费完剩余在途 `R`/`B` 拍直至 `axi_inflight_any_o == 0` 后由 CSU 拉高中断。
- **IFETCH 与 TMA_LD 共享 AR/R 通道**：AR 通道采用固定高优给 `IFETCH`（`ID = 4'b0000`），`TMA_LD` 使用 `ID = 4'b1xxx`（支持最多 `AXI_OUTSTANDING` 笔在途），R 通道依据 `m_axi_rid[3]` 零阻塞静态路由，彻底避免读数据饥饿或死锁。

---

### 3.4 席位 4：`MXU`（`rtl/mxu/mxu_top.sv` + `acc_dual_bank_32kb.sv`）

#### (1) 精确端口表（Pinlist）
| 信号组 | 方向 | 位宽 | 说明 |
| :--- | :---: | :---: | :--- |
| `clk_core` / `rst_core_n` / `soft_rst_i` | IN | 1 / 1 / 1 | 主时钟与复位 |
| `cmd_mxu_valid/ready` / `cmd_mxu_i` | IN/OUT | 1 / 1 / 128 | 来自 `core_frontend` `MXU` 快照命令 FIFO |
| `l1_mxu_a_req_valid/ready` / `l1_mxu_a_addr[15:0]` / `l1_mxu_a_cnt[2:0]` | OUT/IN | 1/1/16/3 | 4-Line 组读端口（单拍最多读同 BG 连续 4 Lines = 128 B） |
| `l1_mxu_a_rsp_valid` / `l1_mxu_a_rdata[1023:0]` | IN | 1 / 1024 | 1 拍延迟返回最多 4 × 32B L1 数据 |
| `l1_mxu_b_req_valid/ready` / `l1_mxu_b_addr[15:0]` / `l1_mxu_b_cnt[2:0]` | OUT/IN | 1/1/16/3 | 4-Line 组读端口（读分形权重 `B`，128 B/cyc） |
| `l1_mxu_b_rsp_valid` / `l1_mxu_b_rdata[1023:0]` | IN | 1 / 1024 | 1 拍延迟返回 1 个 `(k_t, n_t)` 完整 `8×16` 微块 |
| `ppu_acc_rd_valid/ready` / `ppu_acc_rd_bank` / `ppu_acc_rd_addr[7:0]` | IN/OUT | 1/1/1/8 | 暴露给 `ppu_top` 的双 Bank `ACC` 读端口（按 64B = 512b 行寻址） |
| `ppu_acc_rd_data[511:0]` / `ppu_acc_rd_rvalid` | OUT | 512 / 1 | 1 拍同步返回 16 × INT32 累加行 |
| `evt_set_*` / `pipe_busy_o` / `pipe_idle_o` / `fault_*` | OUT/IN | — | 退休事件、PMU 忙标志与 `L1_OOB`（ACC 越界） |

#### (2) `PHYS_K0=8/4/2` 静态折叠状态机与位精确 MAC 算术伪码
核心参数：`localparam int unsigned FOLD_STEPS = NPU_K0 / PHYS_K0;`（`PHYS_K0=8 → 1`, `PHYS_K0=4 → 2`, `PHYS_K0=2 → 4`）。

```text
// 0. 入口合法性与 ACC Bank 边界检查
//    acc_dst 必须落入 ACC_BANK0 [0xC000, 0xC1FF] 或 ACC_BANK1 [0xC800, 0xC9FF]
//    且 (acc_dst_off_lines + M_tiles * N_tiles * 32) <= 512，否则立即上报 IRQ_L1_OOB 并中止！
acc_bank_sel = acc_dst[11]; // 0xC000 -> 0, 0xC800 -> 1（与 ACC_PINGPONG_XOR=0x0800 严格对应）
a_row_stride = (K_tiles * 8 + 31) >> 5; // 32B/Line

// 1. 双层协同流水：IBUF_A/B 预取器（2x1 KB Ping-Pong） <-> MXU 折叠计算 FSM
//    A 预取：按 m_t 每次以 4-Line/拍线性预取 16 行 × min(4, rem_k_tiles) 块（32B 宽 = 4 个 K0=8 块）
//            16 行 × 1 Line = 16 Lines -> 仅需 4 拍即可填满 4 个 k_t（摊销 1.0 拍/k_t，零 Bank 冲突！）
//    B 预取：每个 (k_t, n_t) 微块为连续 4 Lines (128B)，单拍 4-Line 组读直接填满 IBUF_B（1.0 拍/块）

// 2. 折叠计算 FSM（对每个 m_t in 0..M_tiles-1, n_t in 0..N_tiles-1, k_t in 0..K_tiles-1）
for m_t in 0 .. M_tiles-1:
  for n_t in 0 .. N_tiles-1:
    // acc_tile_base_row = (acc_dst[8:0] >> 1) + (m_t * N_tiles + n_t) * 16  (每行 64B = 16 x INT32)
    for k_t in 0 .. K_tiles-1:
      for sub_k in 0 .. FOLD_STEPS-1: // PHYS_K0=8: 0..0 (1拍); PHYS_K0=2: 0..3 (4拍)
        k_base = sub_k * PHYS_K0;
        is_first_accum = (k_t == 0) && (sub_k == 0) && (acc_en == 1'b0);

        // Stage 1 (组合/寄存：16 x PHYS_K0 x 16 有符号 INT8 x INT8 -> 有符号局部和)
        for m0 in 0 .. 15:
          for n0 in 0 .. 15:
            signed int32 partial_sum[m0][n0] = 0;
            for pk in 0 .. PHYS_K0-1:
              signed int8 a_val = ibuf_a[m0][k_base + pk];
              signed int8 b_val = ibuf_b[k_base + pk][n0];
              partial_sum[m0][n0] += int32(a_val) * int32(b_val); // 严格补码无溢出

        // Stage 2 (ACC RMW 写回：由于整数加法满足交换律与结合律，
        //          4 拍 PHYS_K0=2 累加结果与 1 拍 PHYS_K0=8 结果 100% Bit-Exact 相同！)
        for m0 in 0 .. 15:
          for n0 in 0 .. 15:
            acc_old = is_first_accum ? 32'sd0 : acc_bank[acc_bank_sel][tile_row(m_t,n_t,m0)][n0];
            acc_new = acc_old + partial_sum[m0][n0]; // 标准 32-bit 补码回绕累加（与 PV 一致）
            acc_bank[acc_bank_sel][tile_row(m_t,n_t,m0)][n0] <= acc_new;
```

> **双 Bank `ACC` 物理实现与精确周期闭式公式（`#23 P1-2` 三方锁定，`chip-rtl / ppa-ca / sw-compiler` 100% 同口径）**：
> - 单块 `16×16` INT32 在 1 拍内要读写 `256 × 32b = 8,192 bit`。为兼顾 ASIC 与 KV260（16 块 BRAM36），采用 **“2 组乒乓热累加工作寄存器（`acc_tile_reg[0:1][16][16]`，共 2 KB FF）+ 单口 512-bit 后台 `ACC_BANK` SRAM（`256×512b`/Bank）”**：
>   - 当 `MXU` 在 `acc_tile_reg[ping]` 中沿 `k_t = 0 .. K_tiles-1` 单拍累加当前输出子块时，后台单口 512-bit `ACC_BANK` 并行执行：将上一子块 `acc_tile_reg[ping^1]` 刷回 `ACC_BANK`（**16 拍**），以及在 `acc_en=1` 时从 `ACC_BANK` 预载下一子块（**16 拍**，合 **32 拍**）；
>   - 首子块在启动前需 `T_start = acc_en ? 16 : 4` 拍（`max(T_fill=4, acc_en ? 16 : 0)`）；末子块在 `T_drain = 2` 拍后必须完成 **16 拍**最终刷回 `ACC_BANK` 方可退休并触发 `SET_EVENT`。
> - **无 L1 冲突精确周期闭式公式**（令 `F_K = NPU_K0 / PHYS_K0`、`N_out = M_tiles * N_tiles >= 1`、`T_comp = K_tiles * F_K`、`T_acc_rw = acc_en ? 32 : 16`、`T_start = acc_en ? 16 : 4`）：
>   $$T_{\text{MXU}} = T_{\text{start}} + T_{\text{comp}} + (N_{\text{out}} - 1) \cdot \max(T_{\text{comp}},\; T_{\text{acc\_rw}}) + 16 + 2$$
> - **典型标定锚点**（与 `verif/ca_model/p1_ca_model_lld.md` 0% 公式误差）：
>   - `16×64×16`（`N_out=1, K_t=8, acc_en=0`）：`30` 拍（`PHYS_K0=8`），`54` 拍（`PHYS_K0=2`）；
>   - `64×64×64`（`N_out=16, K_t=8, acc_en=0`）：`270` 拍（`PHYS_K0=8`），`534` 拍（`PHYS_K0=2`）；
>   - `64×64×64`（`N_out=16, K_t=8, acc_en=1`）：`522` 拍（`PHYS_K0=8`），`546` 拍（`PHYS_K0=2`）。

---

### 3.5 席位 5：`PPU`（`rtl/ppu/ppu_top.sv`）

#### (1) 精确端口表（Pinlist）
| 信号组 | 方向 | 位宽 | 说明 |
| :--- | :---: | :---: | :--- |
| `clk_core` / `rst_core_n` / `soft_rst_i` | IN | 1 / 1 / 1 | 主时钟与复位 |
| `cmd_ppu_valid/ready` / `cmd_ppu_i` | IN/OUT | 1 / 1 / 224 | `PPU_STORE` 快照命令（含 `CSR_PPU_ATTR/QUANT/POSTOP` 快照） |
| `acc_rd_valid/ready` / `acc_rd_bank` / `acc_rd_addr[7:0]` / `acc_rd_data[511:0]` | OUT/IN | 1/1/1/8/512 | 从 `mxu_top` 双 Bank `ACC` 读取 16 × INT32/拍 |
| `l1_ppu_rd_req_*` / `l1_ppu_rd_rsp_*` | OUT/IN | 16b addr / 256b data | 读 Bias (`INT32`)、Per-Ch Scale/ZP (`U16/I16`) 与 Residual (`INT8`) |
| `l1_ppu_wr_req_*` | OUT/IN | 16b addr / 256b data / 32b wstrb | 写回 L1（单拍 16B/32B 打包 + 字节写使能 `wstrb`） |
| `evt_set_*` / `pipe_busy_o` / `pipe_idle_o` / `fault_*` | OUT/IN | — | 退休事件、PMU 忙标志与 `L1_OOB` |

#### (2) 3 级融合流水线与位精确整型重量化公式（PM Ruling `#15` Point 4 逐位锁定）
```text
// 0. 参数预取阶段（在流式读 ACC 之前）：
//    - 若 bias_en == 1：读 2*N_tiles 行至本地 bias_buf[0 .. N_tiles*16 - 1] (INT32)
//    - 若 csr_quant.gran == 1 (Per-Channel)：
//        读 ceil(N_tiles*16 / 16) = N_tiles 行自 l1_scale_addr -> scale_buf[0..N-1] (UINT16)
//        读 N_tiles 行自 l1_zp_addr -> zp_buf[0..N-1] (INT16)
//        【铁律】：绝不对 l1_zp_addr == 0 做特殊跳过（0x0000 是合法 L1 地址）！
//    - 若 csr_quant.gran == 0 (Per-Tensor)：直接广播标量 scale_u16 / zp_i16

// 1. 3 级 16-lane 并行融合流水（每拍处理 1 行 m0 的 16 个通道 n0 = 0..15）：
for m_t in 0 .. M_tiles-1:
  for m0 in 0 .. 15:
    row_idx = m_t * 16 + m0;
    for n_t in 0 .. N_tiles-1:
      // [Stage 1: ACC 读出 + 64-bit Bias 加法 + 33b×16b 精确乘法]
      acc_row[0..15] = ACC_BANK[acc_bank][tile_row(m_t, n_t, m0)];
      for lane in 0 .. 15:
        ch = n_t * 16 + lane;
        int64 v0   = int64(acc_row[lane]) + (bias_en ? int64(bias_buf[ch]) : 64'sd0); // 无 INT32 溢出
        uint16 sc  = (gran == 1) ? scale_buf[ch] : csr_quant[31:16];
        int64 prod = v0 * int64({48'd0, sc}); // 精确 49-bit 有符号乘积

      // [Stage 2: 精确有符号右移舍入（RNE / RTZ）+ ZP + 激活与截断]
      //   （同步发起 res_add_en==1 时对应 row_idx, n_t 的 16B Residual L1 预读，零额外周期）
      for lane in 0 .. 15:
        ch  = n_t * 16 + lane;
        int16 zp = (gran == 1) ? zp_buf[ch] : signed'(csr_quant[15:0]);
        uint8 s  = csr_quant[39:32]; // #23 P0-4: s > 47 已在 CFG_SETI 译码拍拦截为 IRQ_ILLEGAL_INSN，此处恒满足 0 <= s <= 47
        int64 v1;
        if (s == 0):
            v1 = prod;
        else:
            bit    neg  = (prod < 0);
            uint64 mag  = neg ? uint64(-prod) : uint64(prod);
            uint64 quot = mag >> s;
            uint64 rem  = mag & ((64'd1 << s) - 64'd1);
            uint64 half = 64'd1 << (s - 1);
            bit    inc  = (round_mode == RNE) && ((rem > half) || ((rem == half) && quot[0]));
            uint64 rmag = quot + {63'd0, inc};
            v1 = neg ? -int64(rmag) : int64(rmag);

        int64 q = v1 + int64(zp);
        int64 a;
        case (act_type):
          NONE (3'd0): a = q;
          RELU (3'd1): a = (q > int64(zp)) ? q : int64(zp);
          CLAMP(3'd2),
          RELU6(3'd3): a = clamp(q, int64(clamp_min_i16), int64(clamp_max_i16));

      // [Stage 3: 可选 L1 残差加 + INT8 饱和 + L1 写回打包（#23 P0-4: Iter-1 仅支持 out_dtype == INT8）]
      for lane in 0 .. 15:
        int64 r_val = res_add_en ? int64(signed'(res_i8[lane])) : 64'sd0;
        int64 v_out = a + r_val;
        int8  out_val = clamp(v_out, -128, 127);

      // L1 写回地址计算（支持 dst_stride==0 自动推导与 16B 半行精确 wstrb）
      //   out_dtype == INT8: 16 elems = 16 B（半个 L1 Line），
      //     line_addr = l1_dst + row_idx * eff_stride + (n_t >> 1);
      //     n_t[0]==0 写低 16B (wstrb=32'h0000_FFFF)，n_t[0]==1 写高 16B (wstrb=32'hFFFF_0000)
      //     （相邻两拍可合并为 1 笔 32B 全行写，降低 50% L1 写端口压力！）
```

---

### 3.6 席位 6：`Vector`（`rtl/vector/vector_top.sv`）

#### (1) 精确端口表（Pinlist）
| 信号组 | 方向 | 位宽 | 说明 |
| :--- | :---: | :---: | :--- |
| `clk_core` / `rst_core_n` / `soft_rst_i` | IN | 1 / 1 / 1 | 主时钟与复位 |
| `cmd_vec_valid/ready` / `cmd_vec_i` | IN/OUT | 1 / 1 / 160 | `VEC_ADD/SUB/MUL/MAX` 快照命令 |
| `l1_vec_rd_req_*` / `l1_vec_rd_rsp_*` | OUT/IN | 16b addr / 256b data | 读 L1 向量操作数 `SRC0` / `SRC1` |
| `l1_vec_wr_req_*` | OUT/IN | 16b addr / 256b data / 32b wstrb | 写回 L1 向量结果 `DST`（精确 `wstrb` 保护非对齐尾块！） |
| `sreg_rd_idx0/1[7:0]` / `sreg_rd_data0/1[31:0]` | OUT/IN | 2×8 / 2×32 | 读取 `S0..S255` 标量槽 |
| `sreg_wr_en` / `sreg_wr_idx[7:0]` / `sreg_wr_data[31:0]` | OUT | 1 / 8 / 32 | 1-lane 标量模式写回 `S4..S255` |
| `evt_set_*` / `pipe_busy_o` / `pipe_idle_o` / `fault_*` | OUT/IN | — | 退休事件、PMU 忙标志与 `L1_OOB` / `ILLEGAL_INSN` |

#### (2) 2 级 16-Lane SIMD / 1-Lane 标量执行伪码
```text
// 0. 操作数合法性检查（#23 P0-4）：
//    - 若 src1_scalar == 1，解引用后的 SRC1 必须落入 [0xF000, 0xF0FF]，否则触发 IRQ_ILLEGAL_INSN！
//    - 若 DST / SRC0 / SRC1 任一 > 0xF0FF（未实现标量槽），立即触发 IRQ_ILLEGAL_INSN！

// 1. 标量退化判定：若 DST ∈ [0xF000, 0xF0FF]
//    - 写 S0..S3 (0xF000..0xF003) 立即上报 IRQ_ILLEGAL_INSN！
//    - 合法 S4..S255 时自动进入 1-Lane 标量模式（2 拍完成）：读 SRC0/SRC1（可来自 S0..S255 或 L1 首元素），
//      按 dtype(INT8/INT32) 执行 ADD/SUB/MUL/MAX 并写回 S[dst[7:0]]。

// 2. L1 向量模式（吞吐：INT8 = 16 elems/cyc = 16B/cyc；INT32 = 8 elems/cyc = 32B/cyc）
//    rows         = CSR_VEC_SHAPE[46:32];
//    vec_len      = CSR_VEC_SHAPE[31:16];
//    row_bcast_en = CSR_VEC_SHAPE[47];
//    // #23 P1-3 锁定：row_stride_lines == 0 自动推导为 ceil(vec_len * elem_B / 32)
//    eff_stride   = (CSR_VEC_SHAPE[15:0] != 16'd0)
//                   ? CSR_VEC_SHAPE[15:0]
//                   : ((vec_len * elem_B + 31) >> 5);
for r in 0 .. rows-1:
  for idx = 0; idx < vec_len; idx += LANE_STEP: // INT8: 16, INT32: 8
    valid_lanes = min(LANE_STEP, vec_len - idx);
    // SRC0: 若 SRC0 ∈ [0xF000, 0xF0FF] 则广播标量（如 S0=ZERO 实现常量填充或取反），否则读 L1[src0 + r*eff_stride + off]
    // SRC1:
    //   - 若 src1_scalar==1 或 SRC1 ∈ [0xF000, 0xF0FF]：广播标量 S[src1[7:0]]；
    //   - 否则若 row_bcast_en==1（#23 P1-4 锁定）：读取打包 1D 向量 SRC1[r]，其精确 L1 字节地址为
    //       elem_byte_addr = (src1 << 5) + r * elem_B
    //       （即 line = src1 + ((r * elem_B) >> 5), byte_off = (r * elem_B) & 31），并广播至第 r 行全部元素；
    //   - 否则：逐元素读 L1[src1 + r*eff_stride + off]
    for l in 0 .. valid_lanes-1:
      case (opcode):
        VEC_ADD: res = sat_en ? sat(a + b) : wrap(a + b);
        VEC_SUB: res = sat_en ? sat(a - b) : wrap(a - b);
        VEC_MUL: res = sat_en ? sat(a * b) : wrap(a * b);
        VEC_MAX: res = (a > b) ? a : b; // 有符号比较（INT8/INT32）
    // 写回 L1[dst + r*eff_stride + off] 时仅对 [0 .. valid_lanes*elem_B - 1] 置位 wstrb，严禁踩脏同行尾块外字节！
```

---

### 3.7 席位 7：`L1 Crossbar`（`rtl/l1_xbar/l1_xbar.sv` + `sp_sram_512x256.sv`）

#### (1) 精确端口表（8 Master Ports × 16 Banks）
| Master 端口编号 | 归属模块 | 方向与类型 | 单拍最大带宽 | 越界检查范围 |
| :---: | :--- | :--- | :---: | :--- |
| **M0** | `tma_ld` 写 | Write (1 Line + 32b `wstrb`) | 32 B/cyc | `[0x0000, 0x1FFF]`（`0xE000..0xE07F` 路由至 LUT 预留槽） |
| **M1** | `tma_st` 读 | Read (1 Line) | 32 B/cyc | `[0x0000, 0x1FFF]` |
| **M2** | `tma_copy_l1` 写 | Write (1 Line + 32b `wstrb`) | 32 B/cyc | `[0x0000, 0x1FFF]` |
| **M3** | `mxu_a` 组读 | **4-Line 组读**（连续 4 Lines 同 BG） | **128 B/cyc** | `[0x0000, 0x1FFF]` |
| **M4** | `mxu_b` 组读 | **4-Line 组读**（连续 4 Lines 同 BG） | **128 B/cyc** | `[0x0000, 0x1FFF]` |
| **M5** | `ppu` 读（Bias/Scale/Res） | Read (1 Line) | 32 B/cyc | `[0x0000, 0x1FFF]` |
| **M6** | `ppu` 写（Out） | Write (1 Line + 32b `wstrb`) | 32 B/cyc | `[0x0000, 0x1FFF]` |
| **M7** | `vec` 读/写（2 独立口 M7r/M7w） | Read 1 Line + Write 1 Line | 32+32 B/cyc | `[0x0000, 0x1FFF]` |

#### (2) Bank 译码、Round-Robin 仲裁与 1 拍读延迟反压机制
```text
// 1. 地址越界检查（组合逻辑前置拦截，严禁静默回绕！）
//    对每个请求口 m：if (req_valid[m] && req_addr[m] >= L1_MAX_LINES) -> 拉高 l1_oob_fault_o 并抑制写使能！

// 2. 16-Bank 物理映射（256 KB: L1_ADDR_W = 13）
bank_group  = addr[12:11];
bank_in_bg  = addr[1:0];
bank_id     = {bank_group, bank_in_bg}; // 0..15
row_in_bank = addr[10:2];               // 0..511 (每 Bank 512 x 256-bit = 16 KB)

// 3. Per-Bank Round-Robin 仲裁（16 个独立单端口 SRAM Bank，互不干扰）
//    - 对普通 1-Line 口：向目标 bank_id 发起 1 路请求
//    - 对 MXU_A / MXU_B 4-Line 组读口：同时向同 BG 内 4 个 bank_in_bg (0..3) 发起请求，
//      仅当本拍所需全部 Bank 均获准（all_lanes_granted）时才统一握手 ready=1，保证 1024-bit 整包原子返回！
//    - 读响应：同步 SRAM 固定 1 拍读延迟（t 拍握手 req_valid && req_ready，t+1 拍返回 rsp_valid & rdata）；
//      写请求：t 拍握手即完成写入，无响应反压。
```

---

### 3.8 `2.2` 顶层集成：`npu_top.sv`（`rtl/soc_top/npu_top.sv`）

#### (1) `npu_top` 冻结参数与对外 Pinlist（仿真 `SimBackend` 与 KV260 唯一顶层）
```systemverilog
module npu_top #(
    parameter int unsigned PHYS_K0         = NPU_GEN1_PHYS_K0,       // 8 (4T) | 4 (KV260-3A) | 2 (KV260-Iter1)
    parameter int unsigned L1_KB           = NPU_GEN1_L1_KB,         // 256 (Gen-1) | 512 (Gen-2)
    parameter int unsigned AXI_DATA_W      = NPU_GEN1_AXI_DATA_BITS, // 256 (4T) | 128 (KV260)
    parameter int unsigned AXI_ADDR_W      = NPU_EXT_ADDR_BITS,      // 48
    parameter int unsigned AXI_ID_W        = 4,
    parameter int unsigned AXI_OUTSTANDING = NPU_GEN1_AXI_OUTSTANDING, // 16 (4T) | 8 (KV260)
    parameter int unsigned VEC_LANES       = NPU_GEN1_VEC_LANES,     // 16
    parameter bit          ASYNC_AXI_CDC   = 1'b0,                   // 0: 同频直通; 1: Gray-code 异步 FIFO
    parameter int unsigned WDT_TIMEOUT_CYC = 32'd268_435_456         // 2^28 拍，单测可缩至 1024 测超时
) (
    input  logic                         clk_core,
    input  logic                         clk_axi,
    input  logic                         rst_n,      // 异步低有效输入，内部两级同步释放至 clk_core 与 clk_axi
    output logic                         irq_out,    // 高电平有效（clk_core 域；ASYNC_AXI_CDC=1 时同步至 clk_axi）

    // 32-bit AXI4-Lite Slave (Global CSU MMIO, clk_axi 域)
    input  logic [15:0]                  s_axil_awaddr,
    input  logic [2:0]                   s_axil_awprot,
    input  logic                         s_axil_awvalid,
    output logic                         s_axil_awready,
    input  logic [31:0]                  s_axil_wdata,
    input  logic [3:0]                   s_axil_wstrb,
    input  logic                         s_axil_wvalid,
    output logic                         s_axil_wready,
    output logic [1:0]                   s_axil_bresp,
    output logic                         s_axil_bvalid,
    input  logic                         s_axil_bready,
    input  logic [15:0]                  s_axil_araddr,
    input  logic [2:0]                   s_axil_arprot,
    input  logic                         s_axil_arvalid,
    output logic                         s_axil_arready,
    output logic [31:0]                  s_axil_rdata,
    output logic [1:0]                   s_axil_rresp,
    output logic                         s_axil_rvalid,
    input  logic                         s_axil_rready,

    // 48-bit AXI4 Master (Full-Duplex: AR/R = IFETCH+TMA_LD, AW/W/B = TMA_ST, clk_axi 域)
    output logic [AXI_ID_W-1:0]          m_axi_awid,
    output logic [AXI_ADDR_W-1:0]        m_axi_awaddr,
    output logic [7:0]                   m_axi_awlen,
    output logic [2:0]                   m_axi_awsize,
    output logic [1:0]                   m_axi_awburst,
    output logic                         m_axi_awlock,
    output logic [3:0]                   m_axi_awcache,
    output logic [2:0]                   m_axi_awprot,
    output logic [3:0]                   m_axi_awqos,
    output logic                         m_axi_awvalid,
    input  logic                         m_axi_awready,
    output logic [AXI_DATA_W-1:0]        m_axi_wdata,
    output logic [AXI_DATA_W/8-1:0]      m_axi_wstrb,
    output logic                         m_axi_wlast,
    output logic                         m_axi_wvalid,
    input  logic                         m_axi_wready,
    input  logic [AXI_ID_W-1:0]          m_axi_bid,
    input  logic [1:0]                   m_axi_bresp,
    input  logic                         m_axi_bvalid,
    output logic                         m_axi_bready,
    output logic [AXI_ID_W-1:0]          m_axi_arid,
    output logic [AXI_ADDR_W-1:0]        m_axi_araddr,
    output logic [7:0]                   m_axi_arlen,
    output logic [2:0]                   m_axi_arsize,
    output logic [1:0]                   m_axi_arburst,
    output logic                         m_axi_arlock,
    output logic [3:0]                   m_axi_arcache,
    output logic [2:0]                   m_axi_arprot,
    output logic [3:0]                   m_axi_arqos,
    output logic                         m_axi_arvalid,
    input  logic                         m_axi_arready,
    input  logic [AXI_ID_W-1:0]          m_axi_rid,
    input  logic [AXI_DATA_W-1:0]        m_axi_rdata,
    input  logic [1:0]                   m_axi_rresp,
    input  logic                         m_axi_rlast,
    input  logic                         m_axi_rvalid,
    output logic                         m_axi_rready
);
```

#### (2) Verilator `SimBackend` 对接契约（与 `@verif-qa` `#13` 联签）
- Verilator 编译两套静态库/对象：`-GPHYS_K0=8 -GAXI_DATA_W=256`（4T 满血）与 `-GPHYS_K0=2 -GAXI_DATA_W=128`（KV260 折叠），均使用 `--x-initial unique --x-assign unique` 专杀漏复位 Bug。
- C++ Bridge（`verif/`）在时钟边沿将 `npu_sim_mmio_write32/read32` 转换为 `s_axil_*` 事务，将 `m_axi_*` 读写拆分为连续字节跨度回调给 `SimBackend` 的 48-bit 稀疏 DDR 模型，并采样 `irq_out`。

---

## 4. 边界条件、非对齐尾块、反压与异常/复位语义总表（Item 3）

| 类别 | 具体边界场景 | 硬件确定性行为（与 PV Model 100% 一致） |
| :--- | :--- | :--- |
| **非 16 对齐尾块** | `M=13, N=25, K=48` 或 `row_bytes=17` | • `TMA_LOAD_2D`：`zero_pad_en=1` 时行尾不足 32B 填 `pad_val[7:0]`（`act_zp`），避免 MXU 读入脏数据；<br>• `PPU_STORE`：按 `M_tiles×N_tiles` 计算后写入 L1（16B 精确 `wstrb`）；<br>• `TMA_STORE_2D`：严格按 `CSR_TMA_ST_SHAPE.{rows=13, row_bytes=25}` 生成精确 AXI `WSTRB` 写回 DDR，绝不踩脏相邻输出字节。 |
| **全双工与通道反压** | AXI 五通道任意随机 `ready=0`、L1 同 Bank 冲突、管道 FIFO 满 | 全部内部与外部接口满足 `valid` 拉高至握手前不撤销、payload 不变；FIFO 满时反压 `core_frontend` 暂停发射，零丢指令、零重复执行。 |
| **事件计数极限** | 某槽 `EVT[i] == 15` 时再次 `SET_EVENT` | `core_frontend` 拉低 `evt_set_ready_o[p]` 反压源管道退休，并置位 `CSU_IRQ_STATUS.EVENT_OVF`（绝不静默丢令牌或回绕到 0）。 |
| **4 级循环边界** | `LOOP_BEGIN` 计数 `cnt==0`；重复激活同层 `lvl`；无匹配 `LOOP_END` | `cnt==0` 精确跳至 `PC + 1 + end_pc_off`；重复激活或栈空弹出立即触发 `CSU_IRQ_STATUS.LOOP_STACK_ERR`。 |
| **多异常同拍优先级** | 同时发生多个错误 | `CSU_IRQ_STATUS` 按位或锁存全部已触发错误位；`CUR_PC` 锁存首个进入 `FAULT_DRAIN` 拍的 PC；**强制等待 `axi_inflight_any == 0` 后再置位 IRQ**。 |
| **中途软复位恢复** | `RUN` 或 `FAULT` 态写 `CSU_SOFT_RESET` | `bit[31]=1 (GLOBAL_RST)`：排空在途 AXI → 复位全部核状态、`IRQ_STATUS=0`、`IRQ_ENABLE=0`、`EXT_BASE=0`、PMU 清零 → `STATE=IDLE(0)`；<br>`bit[0]=1 (CORE_RST_MASK[0])`：排空在途 AXI → 仅复位 Core 0 并置 `STATE=IDLE(0)`，保留 `IRQ_ENABLE` 与 `EXT_BASE`。 |

---

## 5. 模块级 L1 单测与 `npu_top` 集成测试用例矩阵（Item 5）

本矩阵供 `2.1/2.2` 自测与 `4.1 HW DV` 独立盲测并行对齐（纯 C++ Verilator 5.054 Harness 本地原生可执行）。

### 5.1 7 大子模块 L1 单元测试矩阵（`TC-HW-*`）

| 模块 | 用例编号 | 覆盖测试点与极端边界 | 通过标准 |
| :--- | :--- | :--- | :--- |
| **`global_csu`** | `TC-HW-CSU-01..04` | ① 只读自发现（`0x01010000 / 0x1 / 0x10400448`）与写 RO 防护；② 8 组 48-bit `EXT_BASE` >4GB 回环；③ Doorbell 对齐错误拦截、RW1C 与同拍硬件置位竞争；④ `FAULT_DRAIN` / `RESET_DRAIN` 在 `axi_inflight_any=1` 期间保持等待直至排空、`WDT_TIMEOUT` 触发 | 寄存器行为 100% 匹配 §3.1，0 丢中断，软复位后可立即接新任务 |
| **`core_frontend`** | `TC-HW-FE-01..05` | ① 19 条 P1 全译码 + 各类非法 Opcode/dtype/`rsvd(0)` 非零/越权写 `G0`/写 `S0..S3` 精确触发 `ILLEGAL_INSN`；② 4 级嵌套 Loop、`cnt==0` 跳过、0 气泡回跳与 `LOOP_STACK_ERR`；③ `@AGU0..7` 正/负 32b 步长、`pp_xor` 翻转无污染与 `reset_on_exit`；④ Shadow CSR 按值快照无 WAR；⑤ 16×4b Event 并发 SET/WAIT、`EVT==15` 反压置 `EVENT_OVF` 与 `WAIT(PIPE_ISSUE)` | 所有快照字段、PC 轨迹与事件计数与参考 100% 精确一致 |
| **`tma`** | `TC-HW-TMA-01..05` | ① `AXI_DATA_W=256` 与 `128` 下非对齐地址 + 跨 4 KB 边界拆包（`addr=0xFF8, len=64B`）；② `TMA_LOAD_2D` 非 32B 行尾 `zero_pad_en=0/1`；③ `TMA_STORE_2D` 精确 `WSTRB` + `BRESP` 延迟 20 拍才退休发 `SET_EVENT`；④ `TMA_LD` 与 `TMA_ST` 全双工随机 5 通道背压 + `SLVERR` 注入；⑤ `TMA_COPY_L1` 1D/2D 拷贝与 L1 OOB 拦截 | 0 AXI 协议违例；回读 DDR 逐字节 Bit-Exact |
| **`mxu`** | `TC-HW-MXU-01..04` | ① 单块与多块 `M_tiles×N_tiles×K_tiles`（`1×1×1`, `2×2×8`, `4×4×4`）INT8 GEMM，`acc_en=0` 清零与 `acc_en=1` 多轮累加；② 极值 `-128 × -128 = +16384` 与全负边界；③ 双 Bank `ACC` (`0xC000/0xC800`) 乒乓并发读/写与 OOB 越界；④ **`PHYS_K0=8` vs `PHYS_K0=4` vs `PHYS_K0=2` 三配置同激励对拍** | 三配置 `ACC` 逐位 **0 差异**，周期符合 CA 公式 |
| **`ppu`** | `TC-HW-PPU-01..05` | ① Per-Tensor & Per-Channel（含 `l1_zp_addr=0x0000` 合法地址测试！）重量化；② `RNE` 半值偶数舍入角例（`±1.5→±2, ±2.5→±2, ±3.5→±4`）与 `RTZ` 截断；③ `NONE/RELU(zp!=0)/CLAMP/RELU6` + `res_add_en=1` 阶段顺序与饱和 `[-128,127]`；④ `dst_stride=0` 自动推导与非零自定义步长；⑤ 极值 `INT32_MAX + INT32_MAX` 64-bit 中间不溢出 | 与独立 64-bit 数学真值 **0 ULP 逐字节一致** |
| **`vector`** | `TC-HW-VEC-01..03` | ① `VEC_ADD/SUB/MUL/MAX`（INT8 & INT32，饱和 `sat_en=1` vs 回绕 `sat_en=0`）；② 非 16 对齐 `vec_len=13, 17` 尾块 `wstrb` 不踩脏相邻字节；③ `src1_scalar`、`row_bcast_en=1` 与 1-lane 标量 `S4..S255` 读写 + `S0..S3` 只读保护 | 与参考逐字节 Bit-Exact |
| **`l1_xbar`** | `TC-HW-L1-01..03` | ① 4 管道分访 BG0/1/2/3 实现 0 周期冲突满速并发（含 MXU A/B 双 128B/cyc）；② 8 Master 同抢单 Bank 的 RR 公平性与反压零丢数；③ `line_addr=0x2000` 越界触发 `IRQ_L1_OOB` 且禁止覆写 Bank 0 | 零丢数、零覆写、越界 100% 阻断 |

### 5.2 `npu_top` 顶层集成与双配置回归矩阵（`TC-SOC-TOP-*`）

| 用例编号 | 场景与配置 | 验收标准 |
| :--- | :--- | :--- |
| **`TC-SOC-TOP-01`** | `NOP + HALT(notify=1, code=0x1234)` 极简唤醒（`PHYS_K0=8` & `2`） | `irq_out=1`, `ALL_DONE=1`, `COMP_CODE=0x1234`, `PERF_CYCLE > 0` |
| **`TC-SOC-TOP-02`** | 单层 INT8 GEMM + Bias + ReLU（`16×64 × 64×16` 及非对齐尾块 `13×64 × 64×25`） | `Sim(K0=8) == Sim(K0=2) == PV` 逐字节 Bit-Exact；`CA` 周期误差 `< 15%` |
| **`TC-SOC-TOP-03`** | **Iter-1 锚定主用例：2-Layer INT8 MLP + Bias + ReLU + Residual**（含双缓冲 `@AGU` + `LOOP_BEGIN/END` + `SET/WAIT_EVENT` + >4GB 48-bit DDR 基址 + AXI 随机背压） | `Sim(K0=8) == Sim(K0=2) == PV` 0 字节差异；`EVT[0..15]` 终态全 0；`PIPE_BUSY[0..4]` 完整记录 |
| **`TC-SOC-TOP-04`** | 运行中途 `ILLEGAL_INSN` / `L1_OOB` / AXI `SLVERR` / `CSU_SOFT_RESET` 故障注入与恢复 | 故障前排空全部在途 AXI，精确上报 `CUR_PC`；软复位后连续跑 `TC-SOC-TOP-03` 100% PASS |
| **`TC-SOC-TOP-05`** | Yosys 综合与 Lint 审计（`PHYS_K0=8` 与 `PHYS_K0=2`） | `verilator --lint-only -Wall` 0 Error；Yosys 0 Latch、0 多驱动、0 不可综合语法 |

---

## 6. Stage 2 · Wave 2A 实现落盘与自测签核记录

### 6.1 最终落盘源码清单（100% 纯可综合 SV，零修改冻结 `rtl/include/*.svh`）
- **公共打包与 SSOT 包装**：`rtl/common/npu_p1_pkg.sv`（采用 `NPU_P1_DEFS_SVH` 宏保护的头文件方式同时兼容 Verilator 5.054、Yosys 0.71 原生 SV 解析与 Vivado；零修改冻结的 `rtl/include/npu_isa_v1.svh` 与 `rtl/include/npu_sku_params.svh`）。
- **7 大核心模块**：
  1. `rtl/global_csu/global_csu.sv`
  2. `rtl/core_frontend/scalar_rf_256x32.sv`、`rtl/core_frontend/core_frontend.sv`
  3. `rtl/tma/axi4_4kb_splitter.sv`、`rtl/tma/tma_top.sv`
  4. `rtl/mxu/acc_dual_bank_32kb.sv`、`rtl/mxu/mxu_top.sv`
  5. `rtl/ppu/ppu_top.sv`
  6. `rtl/vector/vector_top.sv`
  7. `rtl/l1_xbar/sp_sram_512x256.sv`、`rtl/l1_xbar/l1_xbar.sv`
- **SoC / FPGA 顶层**：`rtl/soc_top/async_fifo_gray.sv`、`rtl/soc_top/npu_top.sv`、`rtl/soc_top/npu_kv260_top.sv`。

### 6.2 Stage 2 联调自测发现与固化修补
1. **`global_csu` 背靠背 Doorbell 1 拍门控**：`ST_RUN` 在 `core_start_valid` 脉冲有效拍内屏蔽上一任务的残留 `core_halt_valid` / `core_fault_valid` 并在 Doorbell 时清零 `comp_code_q`，消除无软复位连续提交任务的瞬态假完成。
2. **`mxu_top` 有符号 MAC 显式符号扩展与 1 拍全流水 L1 预取**：INT8 MAC 乘积改用显式符号扩展 `16b -> 32b` 累加（杜绝 SV 位宽强转零扩展陷阱），`a_fetch_tot_q` 扩宽至 7-bit 以覆盖 `K_tiles=16`（64 lines），并去除 L1 A/B 预取的不必要 2 拍气泡，使 `PHYS_K0=8` 与 `PHYS_K0=2` 的 `T_mxu` 实测周期均紧贴 `#24` CA 锚点（偏差 `< 15%`）。
3. **验证通过记录**：
   - `verilator --lint-only -Wall`：`npu_top`（`K0=8/AXI=256/CDC=0`、`K0=2/AXI=128/CDC=0`、`K0=8/AXI=256/CDC=1`）与 `npu_kv260_top` 全部 **0 Warning / 0 Error**。
   - `yosys`（`read_verilog -sv; hierarchy -check; proc; opt`）：`npu_top`、`npu_kv260_top`、`ASYNC_AXI_CDC=1` 全部 **0 Error、0 Latch (`t:$dlatch == 0`)、0 隐式线网**。
   - Verilator C++ 端到端冒烟（`--x-initial unique --x-assign unique` + 随机 AXI 5 通道背压 + AMBA AXI4 4KB/WLAST 协议检查）：`T1–T8` 全量 PASS，2-Layer INT8 MLP + Bias + ReLU + Residual 在 `PHYS_K0=8 (AXI=256)`、`PHYS_K0=2 (AXI=128)` 与 `ASYNC_AXI_CDC=1` 三端 **0 字节差异（Bit-Exact）**。
