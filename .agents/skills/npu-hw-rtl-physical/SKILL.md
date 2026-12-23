---
name: npu-hw-rtl-physical
description: >-
  Full-lifecycle hardware RTL coding, FPGA (KV260 DSP48E2/BRAM/URAM) & ASIC (1.0–1.25 GHz
  28nm/12nm tapeout) physical implementability rules for the Edge-AI NPU repository.
  Activate whenever writing, refactoring, integrating, synthesizing, or reviewing RTL under
  rtl/, fpga/, or ppa/.
---

# Edge-AI NPU 硬件 RTL、FPGA 物理实现与 ASIC 流片规范（v2.5）

## 一、工作目标与适用范围（Goal & Scope）

- **适用席位、目录与 L1 主笔归属**：`2.1a/b/c`（`rtl/` 核内三并行组，协同维护 `rtl/docs/p1_mas_pinlist.md`）、`2.2`（`rtl/soc_top/`、`ppa/`，**兼任 `docs/chip_design_master.md` 唯一主笔统稿人**，`1.2 / 2.1a-c / 2.3` 会签）、`2.3`（`fpga/`，**`docs/fpga_bringup.md` 唯一主笔统稿人**，`2.2 / 3.3 / 4.4` 会签）。
- **最终目标**：**同一份可综合 SystemVerilog 源码**同时收敛两套物理目标——
  1. **AMD KV260 FPGA**：`PHYS_K0=2/4 @ 100–200 MHz`（`XCK26` 全片 `1,248` DSP48E2，12V/3A 供电与热约束）；
  2. **28nm/12nm 真实 ASIC 流片**：`Gen-1 4T` 单核 `16×8×16 @ 1.0 GHz`（≤20 FO4，1–2W）平滑演进至 `Gen-2 20T` 4 核集群 + Shared L2 + 广播 NoC `@ 1.25 GHz`（≤15 FO4，5–8W）。

---

## 二、核心工程规范（What & How）

### 1. 算术核物理映射与多级流水（DSP48E2 + ASIC 通用）
- **独立叶子封装**：MXU MAC、PPU 缩放乘法、VEC 乘法与未来 W4A8/FP16/BF16 FMA 必须拆出独立叶子子模块（如 `mac_pe.sv`），并在乘积路径标注 `(* use_dsp = "yes" *)`。
- **INT8 标准 3 级流水**（禁单拍 `always_comb` 组合乘法归约树；控制/地址路径禁未寄存组合乘法，改累加递推或前置一拍寄存）：
  - `Stage 1`：输入操作数寄存（匹配 `AREG/BREG`）；
  - `Stage 2`：有符号乘法并寄存乘积（匹配 `MREG`）；
  - `Stage 3`：`PHYS_K0` 归约与累加器寄存（匹配 `PREG`）。
- **混合精度与 SFU 终局流水**：W4A8 解包与 Group-Scale 反量化前置至 `Stage 0 / IBUF_B`；FP16/BF16 FMA 强制 4–5 级流水并按 `arch/configs/` 锁死 FTZ/NaN；`VEC_SFU + 8-Bank LUT_SRAM` 固定分拍（LUT 1 拍 → 霍纳多项式 2 拍 → 规格化 1 拍）。
- **复位策略与 X 态隔离**：控制 FSM、握手 `valid/ready`、Event/Loop 与中断用“异步复位、同步释放”；**大规模数据通路流水寄存器强制用同步复位或无复位**，且所有无复位数据输出必须由有复位的 `valid/first_step` 门控，严禁未初始化 X 态直驱控制分支、SRAM `we`/地址或 AXI 控制线。

### 2. 片上存储分层推断与防 FF 退化
- **大容量数组（`≥ 1 KB` 或 `≥ 8,192 bit`）禁综 FF**：`L1 / ACC / InstBuf / S0..S255 / IBUF_A / LUT_SRAM` 遵循**同步写 + 同步 1 拍读、无阵列复位**，显式标注 `(* ram_style = "block" | "ultra" | "distributed" *)`；Yosys 必达 **`0` 条 `Replacing memory ... with list of registers`**；严禁在 `always_comb` 对大容量数组多行并发随机读（确需 LUTRAM/FF 须在 LLD 单列预算并由 `2.2` 签核）。
- **KV260 资源收敛**：明确 BRAM36 vs URAM288 映射（开 URAM `OREG` 不得破坏对外 1 拍读语义）；`K0=2` 控 `DSP ≤ 60%`，`K0=4` 优先 DSP48E2 `PCOUT→PCIN` 级联或 INT8 双打包并配套 Pblock/`PhysOpt`。

### 3. CDC、安全软复位与高并发 AXI4 物理协议
- **CDC 统一原语与 XDC 零漏匹配**：跨时钟域统一实例化 `cdc_sync_2ff` / `async_fifo_gray`，同步触发器强制 `(* ASYNC_REG = "TRUE" *)`，FIFO 存储体标 `distributed`；Vivado XDC 禁 `get_cells -quiet` 后不检查匹配数（综合 Tcl 断言 DSP/BRAM/`ASYNC_REG` 匹配数 `> 0`）；双时钟格雷码指针强制 `set_max_delay -datapath_only`（禁 `set_false_path`），`report_cdc` **0 Critical Warning**。
- **排空软复位与特权防越权**：`soft_rst_i` 强制执行 `Stop-Fetch → AXI-Inflight-Drain → 核内同步清零`（严禁异步清在途异步 FIFO 指针）；译码器强制拦截非特权写 `G0: CSR_EXT_BASE` 立即报 `ILLEGAL_INSN`。
- **AXI4 `Outstanding=16/64` 协议**：`IFETCH / TMA_LD` 静态分区 `ARID` 支持跨 ID 乱序返回；禁 `AWVALID` 依赖 `WREADY` 或 `ARVALID` 依赖 `RREADY`；`SET_EVENT / BARRIER / HALT` 前必等全部在途 `BVALID` 返回（严禁 `WLAST` 提前放行）；`AxLOCK=0`，`AxCACHE/AxPROT` 经 CSR 可配。

### 4. ASIC 流片边界、Gen-2 四核物理拼装与可观测性
- **ASIC 宏、UPF 与 DFT**：片上 SRAM 经统一包装层预留 `` `ifdef ASIC_MACRO `` 与 `SD/DSLP` 脚；时钟门控统一走 `icg_cell`（禁 `clk & en`）；明确 `Global CSU`（常开）与 `NPU Core`（可断电）UPF Isolation 钳位；复位同步器与 ICG 预留 `dft_scan_en_i / dft_test_mode_i`（功能默认接 `0`）。
- **Gen-2 20T 四核集群**：跨核及核↔L2/CSU 通道强制双向全寄存（`fwd + bwd`）Register Slice；`bcast_en=1` 权重广播配 Per-Core 弹性 FIFO + 信用流控防单核反压阻塞全集群；`BARRIER` 内置单核 `FAULT/WDT` 联锁逃生。
- **DFD 与 PMU**：实现 First-Fault Freeze（首次 Fault/WDT 原子冻结 `FAULT_PC`/模块 ID/FSM/Scoreboard）；64-bit 防撕裂 PMU（`PMU_SNAPSHOT`）并预留 Debug Observation Bus。

### 5. Yosys + Verilator + Vivado 公共 SV 子集 6 红线
- 禁 unpacked array 端口；混合位宽/拼接算术强制 `$signed(...)`；禁 `int` 循环变量溢出；`always_comb` 首行全量赋默认保 `0 Latch`；慎用 `unique/priority case` 防 X 乐观；常量显式标位宽。

---

## 三、双工作模式纪律与双阶 G3 完结校验（Author vs. Peer-Reviewer Modes）

本域席位无需通读 `docs/project_plan.md`，按当前会话被指派的角色严格执行以下双模式之一：
1. **模式 A · 详设与 RTL/FPGA 开发 Owner 模式（`--seat 2.x`）**：
   - 改 RTL/脚本前先按 `npu-design-doc` v3.2 更新归属模块详设（`2.2` 统稿 `chip_design_master.md` + `2.2` 详设，`2.1a/b/c` 维护各自详设与 `p1_mas_pinlist.md`，`2.3` 统稿 `fpga_bringup.md` + KV260 详设）；每个 `.sv/.v/.py/.sh` 受管文件前 35 行显式标注 `Design-Doc / Sections` 头注释；凡改动引擎流水拍数、仲裁或突发规则，按 `npu-arch-ppa-model` v2.5 触发 `hw_cost_primitives.py` 与 `CA Model` 联动；
   - 交付组内审核前必跑：
     ```bash
     python3 scripts/audit_rtl_depth.py --top all --phys-k0 2   # 含 npu_top、ltp 红线、0 Latch、0 Replacing memory
     python3 scripts/render_docs_html.py
     python3 scripts/check_workflow.py --seat <2.x> --base <base>
     ```
2. **模式 B · 第一道芯片组内只读审核人模式（`--reviewer`，全新零执笔上下文会话）**：
   - **防自审硬红线**：执笔席位严禁审自身产出（`2.1a/b/c` 或 `2.3` 交付由全新独立会话的 `2.2 + 1.2` 审核；`2.2` 主笔交付由全新独立会话的 `1.2 + 2.1a-c/2.3` 反向挑刺审核）；若当前会话曾参与待审文件执笔，立即拒绝并上报 PM；
   - **严格只读与冷启动核查**：严禁直接修改被审文件（结束前必跑 `scripts/check_workflow.py --reviewer --base <pre_review_ref>` 验证 0 文件改动）；重点核查第一性原理推导与平实文风、`p1_mas_pinlist.md` 端口位宽与 `valid/ready` 反压闭合、`drain_req` 软复位排空、无异步复位数据通路与 SRAM 零 FF 退化，以及 `4.1` 能否仅凭该文档零猜测编写盲测激励，输出 `PASS / REVISE` 问题单。
3. **中间过程跨模块耦合对话与双向方案 PK 机制**：设计或编码中途遇核内/板级交界信号不清发 `[INTERFACE-QUERY]`，遇跨组面积/时序/软件可调度性冲突、MAS 契约死角或**认为 `--reviewer` 某条审核意见违背硬件物理约束**时，严禁私改端口或盲从——立即附 `kGE / SRAM / ltp / 拍数` 量化账本发出 `[CONFLICT-PK]` 或 `[CONTRACT-ECO]`，由 `0.1 PM` 组织对手方与 `1.2 / 2.2 / 1.4` 对等答辩裁决并同步广播 `4.1`。
4. **双阶 `G3` 物理签核门禁（实事求是区分开源工具链 vs 商业流片 EDA）**：
   - **`G3-RTL`（开源工具链 + KV260 100% 实测闭环门禁）**：
     - Verilator Line/Branch/Toggle 覆盖率达标 + 多随机种子 `--x-initial unique --x-assign unique` 脏初态 0 污染；
     - `ASYNC_AXI_CDC=1` 互质双时钟压测 + 内联 8 规则 `Axi4ProtocolChecker` 0 违例；
     - Yosys `0 $_DLATCH / 0 Replacing memory / ltp` 达标；
     - KV260 Vivado `WNS ≥ 0`、`TNS = 0`、`report_utilization` DSP 匹配（`K0=2 ≥ 512`、`K0=4 ≥ 1,024`）、`0` 条 `DSP48E2 register not absorbed`、BRAM/URAM 未退化 FF、`report_cdc` 0 严重告警与实板 `0-ULP`（区分 Debug Build 与 Release Build）。
   - **`G3-Tapeout`（接入 Foundry PDK 与商业 EDA 后的流片后端门禁）**：
     - DC/Genus 综合 + PrimeTime MMMC STA（含 Recovery/Removal）；
     - UPF 多电源域隔离验证 + DFT Scan/MBIST 插桩签核；
     - 100% RTL-to-Netlist LEC + 带 SDF（Min/Max）反标的真四态门级仿真（GLS）。
