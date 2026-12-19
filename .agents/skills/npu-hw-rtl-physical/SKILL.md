---
name: npu-hw-rtl-physical
description: >-
  Full-lifecycle hardware RTL coding, FPGA (KV260 DSP48E2/BRAM/URAM) & ASIC (1.0–1.25 GHz
  28nm/12nm tapeout) physical implementability rules for the Edge-AI NPU repository.
  Activate whenever writing, refactoring, integrating, synthesizing, or reviewing RTL under
  rtl/, fpga/, or ppa/.
---

# Edge-AI NPU 全生命周期硬件 RTL、FPGA 物理实现与 ASIC 流片规范（v1.1）

本 Skill 面向项目**最终目标**——**同一份可综合 RTL 源码同时收敛 AMD KV260 FPGA（`PHYS_K0=2/4 @ 100–200 MHz`）与 28nm/12nm 真实 ASIC 流片（Gen-1 4T `16×8×16 @ 1.0 GHz`、Gen-2 20T 四核集群 `@ 1.25 GHz`）**，覆盖 `Iter-1 → Iter-3B` 全代际演进（INT8/UINT8 → W4A8/FP16/BF16、SFU/LUT 非线性单元、4 核 Shared L2 与广播 NoC）。

---

## 一、 多精度算术核物理映射与流水铁律（DSP48E2 + ASIC 1.0–1.25 GHz 通用）

1. **算术核必须拆出独立叶子子模块并标注可移植属性**：
   - MXU MAC 阵列、PPU 缩放乘法器、Vector 乘法器与后续 W4A8/FP16/BF16 FMA 单元必须封装为独立叶子子模块（如 `mac_pe.sv`、`ppu_mul_unit.sv`），并在模块或乘积路径标注 `(* use_dsp = "yes" *)`（Vivado 强制映射 DSP48E2，Verilator / Yosys / ASIC DC 自动忽略）。
2. **INT8 乘加标准 3 级流水切片（严禁单拍组合乘法归约树）**：
   - `Stage 1`：输入操作数寄存（`A/B` 锁存，匹配 DSP48E2 `AREG/BREG`）；
   - `Stage 2`：有符号乘法并寄存乘积（匹配 DSP48E2 `MREG`）；
   - `Stage 3`：`PHYS_K0` 归约与累加器寄存（匹配 DSP48E2 `PREG` 或独立累加流水级）；
   - 严禁把大规模乘法与多路加法归约树塞入单个 `always_comb`；控制/地址计算路径严禁出现未寄存的组合乘法（如 `m_tiles * n_tiles`、`row_q * stride`），须改累加递推或前置一拍预计算寄存。
3. **W4A8 / FP16 / BF16 与 SFU/LUT 终局流水与共用规范**：
   - **W4A8**：4-bit 解包与 Group-Scale 反量化必须独立前置至 `Stage 0`（或在 `IBUF_B` 装载期完成），严禁塞入 `Stage 1` 击穿 `1.0–1.25 GHz / 200 MHz` 建立时间；
   - **FP16/BF16 FMA**：强制 4–5 级流水切片（指数对齐 → 复用尾数/DSP 乘 → 宽定点对齐累加 → 规格化舍入），ASIC 尽量复用 INT8 尾数阵列控面积，严格对齐架构 SSOT 锁定的 FTZ/NaN 语义；
   - **VEC_SFU + 8-Bank `LUT_SRAM`**：固定分拍（LUT 同步读 1 拍 → 霍纳二次多项式乘加 2 拍 → 规格化 1 拍），禁单拍多口组合读。
4. **大规模数据通路寄存器严禁挂异步复位 + X 态隔离边界**：
   - 控制 FSM、握手 `valid/ready`、Event/Loop 计数器与中断寄存器采用“异步复位、同步释放”；
   - **所有大规模数据通路流水寄存器（`mac_pe` `AREG/MREG/PREG`、乘积/累加/操作数缓存）必须使用同步复位或无复位（靠控制面 `valid/first_step` 冲刷）**；
   - **X 态隔离铁律**：所有无复位数据通路输出必须由有复位的 `valid/first_step` 门控，严禁未初始化数据直驱控制分支、SRAM `we`/地址或 AXI 控制信号。

## 二、 片上存储分层推断与反 FF 爆炸铁律（BRAM/URAM vs. LUTRAM vs. FF）

1. **大容量数组（`≥ 1 KB` 或 `≥ 8,192 bit`）默认禁综 FF**：
   - `L1`、`ACC`、`InstBuf`、`S0..S255`、`IBUF_A`、`LUT_SRAM` 等必须遵循**同步写 + 同步 1 拍读、无阵列复位**模板，并显式标注 `(* ram_style = "block" *)` / `"ultra"` / `"distributed"`；
   - Yosys 门禁必须实现 **`0` 条 `Replacing memory ... with list of registers`**；
   - **严禁在 `always_comb` 中对大容量数组做多行并发随机读**；若因极高并发口数确需 LUTRAM/FF，必须在 LLD 单列精确 FF/LUTRAM 预算并由 `2.2` 签字确认。
2. **KV260 BRAM/URAM 与 `K0=4` DSP 资源收敛**：
   - 明确 KV260 上 L1/ACC/LUT 的 BRAM36 vs URAM288 映射表，启用 URAM `OREG` 时不得破坏对外 1 拍读语义；
   - XCK26 全片共 1,248 DSP48E2：`K0=2` 控 `DSP ≤ 60%`；`K0=4`（`1,024+` MAC）优先启用 DSP48E2 `PCOUT→PCIN` 同列级联或 INT8 双打包控占比并配套 Pblock/`PhysOpt`。

## 三、 跨时钟域（CDC）、复位排空与高并发 AXI4 物理协议

1. **CDC 统一原语与 XDC 零静默漏匹配**：
   - 跨时钟域信号（`clk_core ↔ clk_axi`、复位释放、中断、多核异步边界）统一实例化 `cdc_sync_2ff` / `async_fifo_gray`，**全部同步触发器强制标注 `(* ASYNC_REG = "TRUE" *)`**，FIFO 存储体标 `(* ram_style = "distributed" *)`，禁手写裸两拍；
   - Vivado XDC **严禁 `get_cells -quiet` 后不检查匹配数**，综合 Tcl 必须显式断言 DSP / BRAM / `ASYNC_REG` 匹配数 `> 0`；
   - 双时钟（`ASYNC_AXI_CDC=1`）格雷码指针路径强制 `set_max_delay -datapath_only`（禁误写 `set_false_path`），`report_cdc` / `report_methodology` **0 Critical Warning**。
2. **软复位排空序列与安全边界**：
   - `soft_rst_i` 强制执行 `Stop-Fetch → AXI-Inflight-Drain → 核内同步清零`，严禁异步直连 AXI 桥或清空在途异步 FIFO 指针；
   - 硬件译码器强拦截非特权指令写 `G0: CSR_EXT_BASE` 立即触发 `ILLEGAL_INSN`，配合地址窗口/SoC IOMMU 守住 DMA 安全沙箱。
3. **AXI4 `Outstanding=16/64` 物理协议铁律**：
   - `IFETCH` 与 `TMA_LD` 静态分区 `ARID`，支持跨 ID 乱序返回（同 ID 保序、按信用槽回填）；
   - 严禁 `AWVALID` 依赖 `WREADY` 或 `ARVALID` 依赖 `RREADY` 引发 AXI 死锁；
   - **写完成栅栏**：`SET_EVENT` / `BARRIER` / `HALT` 前必须等待全部在途 `BVALID` 返回，严禁 `WLAST` 提前放行；`AxLOCK=0`，`AxCACHE/AxPROT` 经 CSR 可配以兼顾 KV260 CMA 与量产 IOMMU/ACE-Lite。

## 四、 面向真实 ASIC 流片、Gen-2 四核集群与硅后可观测性

1. **ASIC 物理宏、UPF 电源域与 DFT 边界**：
   - 所有片上 SRAM 统一实例化标准包装层（预留 `` `ifdef ASIC_MACRO `` 替换槽及 `SD/DSLP` Retention 脚）；时钟门控统一走 `icg_cell`（禁手写 `clk & en`）；
   - 定义 `Global CSU`（常开/轻眠域）与 `NPU Core`（可断电域）UPF 边界及跨电源域 Isolation 安全钳位（`irq_out=0`/`axi_valid=0`）；
   - 复位同步器（配 `rst_mux`）与 ICG 预留 `dft_scan_en_i / dft_test_mode_i`（功能/FPGA 默认恒接 `0`）。
2. **Gen-2 20T 四核集群（`1.25 GHz`）物理拼装与防死锁**：
   - 跨核及核↔Shared L2/CSU 通道强制采用**双向全寄存（`fwd + bwd` 均打拍，切断跨核组合 `ready` 链）Register Slice** 并预留可配 `NOC_PIPE_STAGES`；
   - `bcast_en=1` 权重广播强制 Per-Core 解耦弹性 FIFO + 信用流控（Credit-Based VC），防单核反压拖垮全集群；`BARRIER` 汇聚内置单核 `FAULT/WDT` 联锁逃生机制。
3. **硅后可观测性（DFD）与 64-bit 防撕裂 PMU**：
   - **First-Fault Freeze**：首次 Fault/WDT 原子冻结 `FAULT_PC`、模块 ID、越界地址/AXI 错码、5 管道 FSM 与 Scoreboard 快照，不被级联故障覆盖；
   - PMU 计数器统一 64-bit（或饱和标志）+ `PMU_SNAPSHOT` 原子锁存防读撕裂（覆盖 L1 冲突、AXI 反压、MXU 有效算力拍）；ASIC 顶层预留 Debug Observation Bus 钩子。

## 五、 三工具公共 SV 子集、离线 `ltp` 与流片/上板物理门禁

1. **Yosys + Verilator + Vivado 公共子集 6 条红线**：
   - 禁 unpacked array 模块端口；混合位宽/拼接算术强制显式 `$signed(...)`；禁 `int` 循环变量溢出作用域；`always_comb` 首行全量赋默认保证 `0 Latch`；慎用 `unique/priority case` 防 X 乐观；常量显式标位宽。
2. **三级物理门禁**：
   - **本地离线（Mac / CI）**：运行 `python3 scripts/audit_rtl_depth.py --top all --phys-k0 2`（含 `npu_top`、按模块设默认 `ltp` 逻辑深度红线、`0 Latch`、`0 Replacing memory`，CI 加 `--strict` 禁无工具静默跳绿）；`2.2` PPA 综合台账统一标注目标工艺与等效 NAND2 kGE 基准（Gen-1 1.0 GHz 目标 ≤ 20 FO4，Gen-2 1.25 GHz ≤ 15 FO4）；
   - **KV260 Vivado 上板**：核对 `WNS ≥ 0`、`TNS = 0`、`report_utilization` DSP 匹配（`K0=2` ≥ 512、`K0=4` ≥ 1,024）、**0 条 `DSP48E2 register not absorbed`**、BRAM/URAM 未退化 FF、`report_cdc` 0 严重告警、**Debug Build（带 ILA，≤10% BRAM）vs Release Build（冲 200 MHz）**分离，以及 `report_power` 满足 12V/3A 供电与热约束；
   - **ASIC G3 流片签核**：MMMC 多角多模 STA（含复位 Recovery/Removal）、RTL-to-Netlist **100% LEC 等价性**、带 SDF 反标的真四态 **GLS** 冒烟必过。
