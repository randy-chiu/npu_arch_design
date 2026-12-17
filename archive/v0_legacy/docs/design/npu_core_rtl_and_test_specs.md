# NPU Core Sub-Module RTL & Test Design Specs / NPU 核子模块 RTL 详细设计与测试设计规范

[TOC]

Status: active canonical Level-2 module RTL & QA contract for `npu_v0` core
sub-modules (`npu_v0_uop_scheduler`, `npu_v0_data_mover`, `matmul_array`,
`accumulator_file`, and `npu_subsystem_top`).

---

## 总览 / Executive Overview

本文档遵循 `docs/work_rules.md` 第 11 条，采用**“总-分-总”**结构与**“顶层总图（见 `docs/design/npu_core.md`）+ 子模块 Level 2 内部细节图”**的分层规范，对当前已实现的 5 个核心 RTL 模块给出人类可直接手写 RTL 的详细设计规范与独立 QA 测试设计文档。

| 模块 / Module | RTL 源码 | 核心职责 / Role | 关键总线与时序特征 | 独立单测状态 |
| :--- | :--- | :--- | :--- | :--- |
| `npu_v0_uop_scheduler` | `hw/npu_core/rtl/scheduler/npu_v0_uop_scheduler.sv` | 微指令取指、译码、分派与等待统计 | 32b uop，5 状态 FSM，`valid/ready` + `start/done` | 待补 `uop_scheduler_tb.sv` |
| `npu_v0_data_mover` | `hw/npu_core/rtl/memory/npu_v0_data_mover.sv` | 外部 SRAM 与核内 Host Window 块搬运 | 128b SRAM ↔ 4×32b Host，`active_lane_mask` 尾拍屏蔽 | 待补 `data_mover_tb.sv` |
| `matmul_array` | `hw/npu_core/rtl/matrix/matmul_array.sv` | `8×8×8` Output-Stationary 矩阵乘阵列 | 1024b A × 512b B → 2048b C，`s8×s8` / `u16×s8(Q15)`，8+1 拍 | 待补 `matmul_array_tb.sv` |
| `accumulator_file` | `hw/npu_core/rtl/matrix/accumulator_file.sv` | 双 Bank `64×32b` 累加结果驻留 | 2048b 单拍读/写/清零，`clear > write` 优先级 | 待补 `accumulator_file_tb.sv` |
| `npu_subsystem_top` | `hw/npu_subsystem/rtl/npu_subsystem_top.sv` | 剥离仿真外设的纯 NPU PPA/综合顶层 | 32b `ctrl_*` MMIO + 128b `mem_*` 外部访存 | 已过 `npu-subsystem-elab` |

---

## 1. `npu_v0_uop_scheduler` (`hw/npu_core/rtl/scheduler/npu_v0_uop_scheduler.sv`)

### 1.1 模块细节目标 / Module Goal
从 `instr_mem` 的 `pc = 0` 顺序取回 32-bit 微指令：对 `UOP_LOAD/STORE` 单拍发射，对 `UOP_MATMUL` 通过 `start/done` 握手，对 Vector/Reduction/SFU 原语通过 `valid/ready` 命令/响应通道握手，并输出精确的 4 类架构级等待原因（`perf_wait_reason`），直至遇到 `UOP_HALT`。

### 1.2 Level 2 内部架构与 5 状态 FSM 图 / Internal Architecture & FSM

```mermaid
flowchart LR
    IMEM["instr_mem<br/>program_rdata[31:0]"] -->|"pc -> program_addr"| DEC["Combinational Decode<br/>opcode[31:28] | arg0[27:24] | arg1[23:20]"]
    DEC -->|"UOP_LOAD / STORE"| LOC["Local Mem Signals<br/>local_load/store_valid"]
    DEC -->|"UOP_MATMUL"| MAT["Matrix Interface<br/>matrix_start / matrix_done"]
    DEC -->|"Vector/Red/SFU"| PRIM["Primitive Valid/Ready<br/>cmd_valid/ready & rsp_valid/ready"]
    DEC --> PERF["Perf Monitor<br/>perf_active, perf_wait, perf_wait_reason[3:0]"]
```

```mermaid
stateDiagram-v2
    [*] --> SCHED_IDLE
    SCHED_IDLE --> SCHED_FETCH : start == 1 (pc <= 0)
    SCHED_FETCH --> SCHED_FETCH : LOAD / STORE (pc <= pc+1)
    SCHED_FETCH --> SCHED_WAIT_MATRIX : UOP_MATMUL (matrix_start=1, pc <= pc+1)
    SCHED_FETCH --> SCHED_WAIT_LOCAL : primitive_cmd_valid && primitive_cmd_ready (pc <= pc+1)
    SCHED_FETCH --> SCHED_DONE : UOP_HALT (pc <= pc+1)
    SCHED_WAIT_MATRIX --> SCHED_FETCH : matrix_done == 1
    SCHED_WAIT_LOCAL --> SCHED_FETCH : primitive_rsp_valid == 1
    SCHED_DONE --> SCHED_IDLE : start == 0
```

### 1.3 RTL 级端口与时序规范 / RTL-Ready Ports & Timing
- **Include**: `npu_v0_spec.svh`（定义 `RTL_HOST_PROGRAM_WORDS`、`UOP_*`、`TRACE_SCHED_WAIT_*`）。
- **端口表**：

| Port | Dir | Width | Reset / Semantics |
| :--- | :--- | :--- | :--- |
| `clk`, `rst_n` | input | 1 | 低电平异步复位（`!rst_n`） |
| `start`, `done` | in / out | 1 | `start=1` 启动；`done = (state == SCHED_DONE)`，需 `start=0` 复位回 `IDLE` |
| `program_addr` / `program_rdata` | out / in | `$clog2(128)` / 32 | 组合输出 `pc`，同拍读取 32-bit 指令 |
| `local_load_valid` / `local_store_valid` | output | 1 | `SCHED_FETCH` 且 opcode 为 `UOP_LOAD` / `UOP_STORE` |
| `local_opcode/tensor/buffer` | output | 4 each | 译码自 `opcode[31:28]`、`arg0[27:24]`、`arg1[23:20]` |
| `primitive_cmd_valid` / `ready` | out / in | 1 | `SCHED_FETCH` 且非 `LOAD/STORE/MATMUL/HALT`；`ready=0` 时阻塞并报 `PRIMITIVE_ACCEPT` 等待 |
| `primitive_cmd_opcode/row/lane` | output | 4 each | `opcode`、`arg0`、`arg1` |
| `primitive_rsp_valid` / `ready` | in / out | 1 | `rsp_ready = (state == SCHED_WAIT_LOCAL)`；`rsp_valid=0` 时报 `PRIMITIVE_RESPONSE` 等待 |
| `matrix_start` / `matrix_done` | out / in | 1 | `matrix_done=0` 时在 `SCHED_WAIT_MATRIX` 报 `MATRIX_RESPONSE` 等待 |
| `perf_active` / `perf_wait` / `perf_wait_reason` | output | 1 / 1 / 4 | `NONE(0)`, `MATRIX_RESPONSE(1)`, `PRIMITIVE_ACCEPT(2)`, `PRIMITIVE_RESPONSE(3)` |

### 1.4 独立 QA 测试设计 / QA Test Design
- **目标 Testbench**：`hw/npu_core/tb/uop_scheduler_tb.sv`。
- **必测用例**：(1) `pc=0` 直接 `UOP_HALT` 与 `start` 撤销重武装；(2) `UOP_MATMUL` 多拍延迟下 `MATRIX_RESPONSE` 计数准确性；(3) `primitive_cmd_ready=0` 持续 3 拍（`pc` 冻结且报 `PRIMITIVE_ACCEPT`）+ `primitive_rsp_valid=0` 持续 5 拍（报 `PRIMITIVE_RESPONSE`）；(4) 连续 `LOAD/STORE` 1 uop/cycle 无气泡发射。

---

## 2. `npu_v0_data_mover` (`hw/npu_core/rtl/memory/npu_v0_data_mover.sv`)

### 2.1 模块细节目标 / Module Goal
在外部 128-bit（`LANES=4`）SRAM 与核内 32-bit word 编址的 Host Window 之间执行连续 Rank-1 搬运，支持 `1..LANES` words/cycle、可配 `SETUP_CYCLES`、非对齐尾拍 lane 屏蔽及周期级 `perf_setup / perf_transfer / perf_words` 统计。

### 2.2 Level 2 内部数据通路与搬运时序图 / Datapath & Timing

```mermaid
flowchart LR
    CTRL["Control Inputs<br/>start, direction_store, words[7:0]<br/>sram_base[31:0], host_base[11:0]"] --> CNT["Setup & Index Counter<br/>setup_count | current_index[7:0]"]
    CNT --> MASK["Tail Lane Mask Gen<br/>lane < WORDS_PER_CYCLE &&<br/>current_index + lane < words"]
    MASK -->|"active_lane_mask[3:0]"| SRAM["SRAM Port (128-bit)<br/>sram_req, sram_we[3:0]<br/>addr = base + index*4"]
    MASK -->|"active_lane_mask[3:0]"| HOST["Core Host Port (4x32b)<br/>host_we[3:0]<br/>addr = base + index"]
    MASK -->|"popcount"| PERF["Perf Telemetry<br/>perf_active, setup, transfer, words[31:0]"]
```

```mermaid
sequenceDiagram
    participant CP as Command Processor
    participant DM as npu_v0_data_mover
    participant MEM as SRAM / Core Host
    CP->>DM: start=1, words=13, WORDS_PER_CYCLE=4
    Note over DM: If SETUP_CYCLES > 0: perf_setup=1, no mem writes
    DM->>MEM: Cycle 1: idx=0, mask=4'b1111 (4 words)
    DM->>MEM: Cycle 2: idx=4, mask=4'b1111 (4 words)
    DM->>MEM: Cycle 3: idx=8, mask=4'b1111 (4 words)
    DM->>MEM: Cycle 4: idx=12, mask=4'b0001 (1 tail word), complete=1
```

### 2.3 RTL 级参数与端口规范 / Parameters & Ports
- **参数**：`WORDS_PER_CYCLE`（1..`LANES`）、`SETUP_CYCLES`（>=0）、`LANES`（默认 4）；非法参数在 elaboration 阶段触发 `$error`。
- **核心公式**：
  - `sram_addr = sram_base_addr + {22'h0, current_index, 2'b00}`（字节地址，步进 `+4*WORDS_PER_CYCLE`）。
  - `host_addr = host_base_addr + {4'h0, current_index}`（32-bit word 地址，步进 `+WORDS_PER_CYCLE`）。
  - 总周期 = `SETUP_CYCLES + ceil(words / WORDS_PER_CYCLE)`（`words==0` 时 1 拍结束且无写脉冲）。

### 2.4 独立 QA 测试设计 / QA Test Design
- **目标 Testbench**：`hw/npu_core/tb/data_mover_tb.sv`。
- **必测用例**：(1) `words=0` 零写脉冲与 `perf_words==0`；(2) 非整数倍尾拍 `words=13, WORDS_PER_CYCLE=4` 校验尾拍 `mask=4'b0001` 且累计 `perf_words==13`；(3) 双向搬运（`direction_store=0/1`）字节地址与字地址步进核对；(4) `SETUP_CYCLES=2` 建立阶段屏蔽写使能验证。

---

## 3. `matmul_array` (`hw/npu_core/rtl/matrix/matmul_array.sv`)

### 3.1 模块细节目标 / Module Goal
在 `K=8` 个计算周期（+1 拍 `done` 脉冲）内完成 `8×8×8` Output-Stationary 矩阵乘，原生支持 `int8 × int8` 标准矩阵乘与 Attention `PV` 的 `uint16 (Q0.15) × int8` 混合精度（输出算术右移 `>>> 15`）。

### 3.2 Level 2 内部数据流与 8+1 拍时序图 / Datapath & Timing

```mermaid
flowchart LR
    A["a_flat[1023:0]<br/>64 elems x 16b<br/>s8: [7:0] | u16: [15:0]"] --> SLICE["K-Slice Selector<br/>k_idx = 0..7 (8 elems/cycle)"]
    B["b_flat[511:0]<br/>64 elems x 8b signed"] --> SLICE
    SLICE --> MAC["64 Parallel MAC Lanes (8x8)<br/>result[i,j] += A[i,k] * B[k,j]"]
    MAC --> OUT["Output Shifter (Comb)<br/>mixed ? (result >>> 15) : result"]
    OUT --> RES["result_flat[2047:0]<br/>64 x 32b signed"]
```

- **精确周期行为**：
  - `T0`：`start && !active` 锁存 `mixed_mode_active <= mixed_u16s8_q15`，清零 64 个 `result[0..63]`，`k_idx <= 0`，`active <= 1`。
  - `T1..T8`（共 `K=8` 拍）：`perf_active = 1`，每拍 64 路 MAC 并行累乘累加，`k_idx` 从 `0` 递增到 `7`。
  - `T8` 末（`k_idx == 7`）：`active <= 0`，`done <= 1`（在 `T9` 呈现 1 拍高脉冲，此时 `result_flat` 稳定有效）。

### 3.3 独立 QA 测试设计 / QA Test Design
- **目标 Testbench**：`hw/npu_core/tb/matmul_array_tb.sv`。
- **必测用例**：(1) `int8 × int8` 极值（`-128 × -128` 累加 8 拍 = `+131072`，无溢出）；(2) `mixed_u16s8_q15=1` 下 `0x8000 (1.0) × -128` 验证 `>>> 15` 后精确等于 `-128`；(3) 紧邻 `done` 后的背靠背（Back-to-Back）启动验证 `result` 清零无残留。

---

## 4. `accumulator_file` (`hw/npu_core/rtl/matrix/accumulator_file.sv`)

### 4.1 模块细节目标 / Module Goal
提供双 Bank（`BANKS=2`）`64×32b`（2048-bit 宽总线）片上累加存储，支持单周期清零、覆写或 `+=` K-stream 累加，并内置 5 个本地访问/驻留计数器。

### 4.2 Level 2 内部架构与优先级仲裁图 / Internal Architecture & Priority

```mermaid
flowchart LR
    DIN["write_data_flat[2047:0]"] --> ARB["Write / Clear Priority<br/>1. clear (highest)<br/>2. write_enable & acc_en (+=)<br/>3. write_enable & !acc_en (=)"]
    SEL["bank_select[0]"] --> ARB
    ARB --> BANK0["Bank 0: 64 x 32b"]
    ARB --> BANK1["Bank 1: 64 x 32b"]
    BANK0 --> MUX["Comb Read Mux (bank_select)"]
    BANK1 --> MUX
    MUX --> DOUT["read_data_flat[2047:0]"]
    ARB --> CNTS["5 Local Counters (32b)<br/>read, write, clear, residency, spill(0)"]
```

- **物理实现警示（供 Phase 3 Yosys 综合评估）**：当前 2048-bit 组合读 + 单拍 64 路 32-bit 加法器在中小规模 FPGA 上会消耗可观的 LUT/FF（约 4,096 个 FF + 64 个 32-bit 加法器），后续 L1 综合门控需评估是否改为 2–4 拍分拍读写。

### 4.3 独立 QA 测试设计 / QA Test Design
- **目标 Testbench**：`hw/npu_core/tb/accumulator_file_tb.sv`。
- **必测用例**：(1) `clear` 与 `write_enable` 同拍拉高时验证 `clear` 胜出且 `acc_residency_cycles` 归零；(2) Bank 0/1 切换隔离性；(3) `accumulate_enable=1` 带负数累加验证。

---

## 5. `npu_subsystem_top` (`hw/npu_subsystem/rtl/npu_subsystem_top.sv`)

### 5.1 模块细节目标 / Module Goal
作为纯净的 NPU PPA 与综合顶层，封装 `npu_v0_wrapper`（内含 `npu_v0_core_system`），对外只暴露 32-bit MMIO 控制口与 128-bit 外部访存口，屏蔽仿真专用 CPU/Boot ROM/大 SRAM。

### 5.2 Level 2 顶层端口互联图 / Subsystem Boundary Diagram

```mermaid
flowchart LR
    EXT_CTRL["External Host / AXI-Lite Adapter<br/>ctrl_req, ctrl_we, ctrl_addr[11:0]<br/>ctrl_wdata/rdata[31:0], ctrl_ready"] <-->|"bus_*"| WRAP["npu_v0_wrapper<br/>(CORE_HOST_LANES=4)"]
    WRAP <-->|"sram_*"| EXT_MEM["External SRAM / AXI4 Master Adapter<br/>mem_req, mem_we[3:0], mem_addr[31:0]<br/>mem_wdata/rdata[127:0], mem_ready"]
```

- **RTL 核对发现（已修正）**：经逐行核对 `hw/npu_subsystem/rtl/npu_subsystem_top.sv`，外部访存接口还包含 `input logic mem_ready`（透传至 `npu_v0_wrapper.sram_ready`），已在图中补全，后续接入真实 AXI4 DDR 控制器时可直接利用该反压信号。

---

## 总结 / Summary & Next QA Actions

- 上述 5 个模块的端口、位宽、状态机、时序拍数均已与当前 `hw/` 下真实 `.sv` 源码 100% 核对一致。
- 下一步可直接按本规范并行补齐 4 个独立的单元测试桩（`uop_scheduler_tb.sv`、`data_mover_tb.sv`、`matmul_array_tb.sv`、`accumulator_file_tb.sv`），并在 Phase 3 对 `npu_subsystem_top` 运行 Yosys 综合评估。
