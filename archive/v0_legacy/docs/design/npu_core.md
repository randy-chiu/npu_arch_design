# NPU Core Design

[TOC]

This document describes the complete `npu_v0_core_system`, including its
command processor, data mover, local storage boundary, and compute cluster.

## 1. Role

The NPU core is the autonomous execution side of the NPU IP after a CPU command
crosses the host wrapper. It owns:

- descriptor fetch/decode and load/compute/store scheduling;
- data movement between external SRAM and core-local windows/storage;
- compute-cluster launch and completion handling;
- job-scoped performance counter collection;
- matrix, vector, reduction, and SFU execution.

### NPU Core Layered Architecture / NPU 核分层架构图

> **Drawing Standard / 绘图分层规范**：参照昇腾 Da Vinci（Cube/Vector/Scalar + L1/L0/UB + MTE 分区）与 TPU/Gemmini 白皮书风格，顶层图只呈现清晰的功能分区与主流向，不堆砌寄存器地址与底层信号名；总线位宽、状态机与流水拍数下沉到各子模块详细设计文档（Level 2）。

#### Level 1: NPU Core System Overview / 顶层核架构总览

![Edge-AI NPU Core Level 1 顶层物理邻接与微架构图（单核 4 TOPS @ 1.0 GHz）](../assets/npu_core_l1_arch.svg)

#### Level 2: Module Internal Diagrams (Bus Widths & Pipelines) / 子模块内部细节索引

| Layer / Module | Internal Detail Coverage (Bus Width, FSM, Pipeline) | Canonical Doc |
| --- | --- | --- |
| **Control Front-End** (`npu_v0_uop_scheduler`) | 32b uop fetch/decode, `valid/ready` cmd/rsp handshake, 4 wait reasons | `docs/design/npu_core_rtl_and_test_specs.md` (§1) |
| **Data Movement** (`npu_v0_data_mover`) | 128b SRAM ↔ 4×32b Host lanes, setup/transfer timing, tail mask | `docs/design/npu_core_rtl_and_test_specs.md` (§2) |
| **Matrix / Cube** (`matmul_array` + `accumulator_file`) | 1024b A / 512b B → 2048b Acc, `s8×s8` & `u16×s8(Q15)`, 8+1 cycles | `docs/design/npu_core_rtl_and_test_specs.md` (§3–§4) |
| **Vector / Reduction / SFU** | 256b row R/W, 8-lane SIMD, 64b reduction, LUT SFU | `docs/design/transformer/{vector,reduction,sfu}_*_v1.md` |
| **Subsystem Boundary** (`npu_subsystem_top`) | 32b MMIO + 128b External Mem PPA top | `docs/design/npu_core_rtl_and_test_specs.md` (§5) |

Current core properties:

- the core system has an SRAM-side movement interface;
- no autonomous program fetch from SoC memory;
- no queue or multi-job context;
- no production valid/ready vector/SFU pipeline yet;
- matmul compute path has A1 output-parallel array behavior.
- Transformer attention stage bring-up uses explicit `op` modes for row
  softmax, mixed probability-value matmul, and unmasked score scale.

The data mover and command processor own all SoC memory movement today.

The command processor and uop scheduler are distinct control levels:

| Module | Responsibility |
| --- | --- |
| Command processor | descriptor fetch/decode, operator-level movement sequencing, K-chunk sequencing, compute-cluster launch, and job completion |
| Uop scheduler / dispatcher | common uop fetch/decode, local LOAD/STORE dispatch, execution-engine issue, and engine-completion wait |
| Compute cluster | execution-engine integration, core-local operand/result storage, routing/arbitration, and engine-local datapath state; no operator-specific primitive sequence |

This is a deliberate two-level scheduling contract for the current
architecture:

```text
descriptor + Command processor = external-memory movement and chunk scheduling
uop program + Uop scheduler     = core-local movement and execution scheduling
```

The current encoded `UOP_LOAD` contains only a tensor-window identifier and a
local-buffer identifier. It does not contain an external SRAM address, transfer
length, destination preload bank, or asynchronous completion token. Therefore
it cannot issue the current Data mover transaction. Those fields come from the
descriptor, so the Command processor can preload chunk 0 before launching the
uop scheduler and can prefetch chunk 1 while chunk 0 executes.

For MatMul, the current `UOP_LOAD A/B` should be read as an operand-bank bind
and dependency check. The opcode name is retained for Phase 0 binary
compatibility, but it does not copy a second full tile:

```text
selected preload/operand bank -> Matrix input binding
```

The former RTL copied each full A/B tile from a preload bank into duplicate
`spad_a/spad_b` arrays in one cycle. That copy had no modeled port width,
banking, area, or multi-cycle cost, while the selected operand bank was already
stable for the whole Matrix operation. It was therefore removed rather than
reported as a credible one-cycle local-memory transfer.

Softmax `UOP_LOAD X` remains a real local movement into `vec_buf`. A future
Matrix operand feed/register module is valid only when its storage, bandwidth,
latency, and active events are explicitly modeled.

A future ISA where a decoded load instruction directly issues the Data mover
would be a different contract. It would require address/length operands or a
descriptor-reference operand, an asynchronous load token, dependency tracking,
and explicit bank selection. Until that contract exists, reports must not
describe descriptor-directed external movement as execution of `UOP_LOAD`.

Execution engines do not fetch or decode the common uop stream. Matrix,
vector, reduction, and SFU engines retain only engine-local control such as
iteration counters, pipeline progress, accepted-operation state, and done
generation.

### Target control ownership

Attention Softmax still violates the intended boundary:
`npu_v0_compute_cluster` contains an operator-specific state machine that
selects the next Vector/Reduction/SFU primitive and waits for its completion.
Scale/Mask is the first migrated path: the common Uop Scheduler owns its eight
row-level `VSCALE_FIXED` primitives, while Compute cluster retains only
per-primitive operand routing, engine launch, and response handoff.

Target ownership is:

| Decision/control | Owner |
| --- | --- |
| descriptor and external movement sequence | Command processor |
| micro-kernel primitive order, dependency checks, issue, and completion wait | Uop scheduler / dispatcher |
| shared local-buffer selection, operand/result routing, and arbitration | Compute cluster integration logic |
| accepted-operation execution, internal pipeline counters, and result-valid generation | Matrix/Vector/Reduction/SFU engine-local control |

Therefore Softmax and Scale/Mask must become compiler-generated primitive-uop
programs executed by the common Uop scheduler. The Compute cluster must not
decode an attention-stage identity into a private primitive sequence.

This does not mean removing all state machines from Compute cluster or the
engines. Routing arbitration, response capture, and engine-internal iteration
remain local because they implement the issued primitive rather than decide
the operator-level primitive order.

Industry comparison supports this split:

- TPU-style designs expose a software/compiler scheduled instruction stream
  over matrix, vector, and memory operations while each unit retains its own
  datapath pipeline control.
- NVDLA uses a Convolution Sequence Controller to generate and issue the
  convolution sequence, while CMAC/CACC and other pipeline stages retain
  local execution/control. NVDLA also gives independently configured engines
  local controllers; it does not place an operator-specific sequence FSM
  inside the MAC datapath.

The project should follow the same principle without copying either design:
centralize scheduler-visible primitive ordering and dependencies, but keep
engine-local execution state close to the datapath.

The word `program` in the descriptor means the encoded uop stream, not tensor
data and not CPU firmware. For the current matmul path the meaningful uops are:

```text
LOAD A bind selected operand bank A
LOAD B bind selected operand bank B
MATMUL selected operand bank A/B -> accumulator
STORE accumulator -> output window
HALT
```

The current program window and instruction memory hold `128` words. Small
Matrix programs still contain 16 words including HALT padding and cost four
Data-mover cycles to load. Compiler-expanded Attention Softmax contains `113`
words and costs 29 Data-mover cycles. The v0 command processor reloads the
selected image for every descriptor job; retaining or caching an unchanged
program is a future optimization, not current behavior.

Before the uop scheduler starts, the command processor must use the Data mover
to copy both the uop program and the first A/B chunk from external SRAM into
core-local storage. The initial A/B movement is descriptor-directed external
movement; it is not caused by decoding the uop `LOAD A/B` instructions.

For K-stream matmul, external movement and local uop execution are ordered as:

```text
descriptor read
-> Data mover: uop program SRAM -> instr_mem
-> Data mover: chunk 0 A/B SRAM -> preload bank 0
-> launch chunk 0 uop program
   -> uop LOAD A/B: preload bank 0 -> scratchpads
   -> Matrix: compute chunk 0
   -> uop STORE: accumulator remains resident
|| Data mover: chunk 1 A/B SRAM -> preload bank 1
-> wait if chunk 1 prefetch is incomplete
-> launch chunk 1 uop program using preload bank 1
```

After chunk 0 A/B movement, the Command processor performs two visible control
cycles before local execution begins:

```text
DESC_START_CORE       -> pulse compute-cluster start; chunk 0 latches bank 0
DESC_CONFIG_NEXT_BANK -> select bank 1 as the Data-mover prefetch target and
                         as the compute bank for the next chunk launch
```

`DESC_CONFIG_NEXT_BANK` does not change the bank already latched by the active
chunk. This ordering prevents the chunk 1 prefetch from overwriting chunk 0.

The alternate preload bank is what makes chunk `N+1` external movement legal
while chunk `N` uses its selected bank and scratchpads. The uop scheduler does
not fetch or decode a second program for every chunk; it reruns the same
preloaded uop program against the selected A/B bank.

## 2. Core-System Command Interface

The core system does not decode CPU MMIO registers. It accepts descriptor
commands from the Host wrapper:

```text
cmd_valid && cmd_ready
  -> capture cmd_desc_addr
  -> descriptor fetch/decode
  -> movement / compute / writeback
  -> core_done pulse + completed perf snapshot
```

The command processor owns descriptor memory reads and descriptor-field
decode. The Host wrapper owns only the descriptor-address register and command
submission. This split keeps the CPU ABI outside the autonomous execution
engine while allowing the scheduler to understand operator dependencies and
memory addresses.

## 3. Scheduler And Compute-Cluster Boundary

The v0 uop scheduler is an explicit RTL module between the command processor
and compute cluster. For the legacy `op=0` path it owns:

```text
start
  -> fetch instr_mem[pc]
  -> decode LOAD / MATMUL / STORE / HALT
  -> issue one local-storage or engine command
  -> wait for engine completion when required
  -> done
```

The scheduler reports separate active and wait events. Fetch/decode/issue and
completion handling are scheduler active work. Waiting for an issued engine is
scheduler wait time. These cycles must not be attributed to Matrix engine
datapath activity.

The `op=1` attention-softmax and `op=3` scale paths execute Compiler-emitted
primitive programs through the common Uop Scheduler. The compute-cluster
integration module only routes issued primitives to engines and returns their
completion.

`npu_v0_compute_cluster` ports:

`npu_v0_compute_cluster` ports:

| Signal | Direction | Meaning |
| --- | --- | --- |
| `clk/rst_n` | input | clock/reset |
| `start` | input | one-cycle launch pulse from the command processor |
| `op[1:0]` | input | launch mode: uop program, attention softmax v1, or mixed PV matmul |
| `done` | output | asserted when program reaches done state |
| `host_we[CORE_HOST_LANES-1:0]` | input | lane write enables for host preload windows |
| `host_addr` | input | 12-bit base host window word address |
| `host_wdata[CORE_HOST_LANES*32-1:0]` | input | lane-packed host write data |
| `host_rdata[CORE_HOST_LANES*32-1:0]` | output | lane-packed host read data from output windows |

For the current checkpoint, `CORE_HOST_LANES=4`, but the wrapper still drives
only lane 0. Lane `i` maps to `host_addr + i`. This prepares the core boundary
for a wider data mover while preserving the current scalar preload behavior.

当前 checkpoint 中，`CORE_HOST_LANES=4`，但 wrapper 仍然只驱动 lane 0。lane `i`
映射到 `host_addr + i`。这为更宽的数据搬运边界做准备，同时保持当前标量 preload
行为。

Host writes are accepted only while the core is idle:

```text
host_we[lane] && state == ST_IDLE
```

This prevents the wrapper from changing inputs/program while the core is
executing.

`op` mode behavior:

| `op` | Mode | Current behavior |
| ---: | --- | --- |
| `0` | uop program | fetch and execute the preloaded Phase 0 uop stream |
| `1` | attention softmax v1 | run the integrated row-softmax primitive sequence over all eight rows of `dram_c` and write Q0.15-style words back to `dram_c` |
| `2` | mixed PV matmul | run the shared matmul path in `u16 x s8 -> int32` Q15-shifted mode |
| `3` | attention score scale/mask v1 | scale one unmasked `8x8 int32` score tile through fixed-point vector scale |

The `op=1`, `op=2`, and `op=3` paths are Transformer bring-up entry points. They reuse
the current host preload/output windows and wrapper descriptor launch path; they
are not yet a general primitive scheduler or grouped attention command list.

## 4. Internal Memories

| Storage | Width | Entries | Purpose |
| --- | ---: | ---: | --- |
| `dram_a` | unsigned/signed 16 | 64 | matmul A/probability preload window; low 8 bits are used for normal int8 matmul |
| `dram_a_bank1` | unsigned/signed 16 | 64 | alternate host preload bank for A/probability staging |
| `dram_b` | signed 8 | 64 | matmul B preload window |
| `dram_b_bank1` | signed 8 | 64 | alternate host preload bank for B staging |
| `dram_c` | signed 32 | 64 | matmul C output window |
Attention softmax v1 reuses the 64-word C window because scaled scores are
int32 and contain eight rows. It processes each C row through the shared
vector/reduction/SFU sequence and overwrites that dead score row with Q0.15
probabilities. The wrapper then stores C to the runtime probability buffer.
| `instr_mem` | 32 | 128 | encoded uop program |
| `accumulator_file` | signed 32 | 2 banks x 64 | matmul accumulator/output staging; v0 currently uses bank 0 |

Names like `dram_a` are historical. These are internal core arrays in the
current RTL, not external DRAM.

For K-streaming matmul, `matrix/accumulator_file.sv` is the resident
partial-sum storage. A/B operand banks alternate across K chunks while
accumulator bank 0 persists for the complete descriptor.

对于 K-streaming matmul，`matrix/accumulator_file.sv` 是常驻 partial-sum
storage。A/B operand bank 在 K chunk 之间交替使用，而 accumulator bank 0
在整个 descriptor 期间保持。

Each chunk commits independently; there is no final operation that combines
two operand-bank results:

```text
descriptor start -> clear accumulator bank 0
chunk 0 Matrix done -> accumulator bank 0 += chunk 0 result
chunk 1 Matrix done -> accumulator bank 0 += chunk 1 result
...
final output -> accumulator bank 0 -> C output window -> external SRAM
```

The current RTL implements each accumulator commit/add as one full-tile-wide
clocked operation over 64 int32 elements. It reruns the same uop program for
every K chunk, but the Command processor suppresses `STORE C, ACC` execution
for non-final chunks; only the final resident sum is copied into the C output
window before external writeback.

### Performance-first local-storage contract

The one-cycle operations above are now intentional architecture choices rather
than unspecified functional-model behavior. Canonical values are defined in
`arch/configs/npu_v0.jsonc` under `performance_contract`.

| Path | Declared resource | Architectural latency |
| --- | --- | ---: |
| accumulator clear | clear 64 x int32 lanes in parallel | 1 cycle |
| Matrix-result commit/add | 64 int32 write lanes and 64 int32 add lanes | 1 cycle |
| accumulator readout to C window | 2048-bit read and write paths | 1 cycle |
| Attention row read/write | eight 32-bit banks, 256-bit row paths | 1 cycle each |
| Matrix operand feed per K slice | eight A elements and eight B elements per cycle | 1 cycle per K slice |

This baseline prioritizes performance and assumes register-file or explicitly
banked-register implementations capable of the declared parallel access. The
expected costs are high storage-port count, wide routing, many add lanes,
clock load, area, and dynamic power. Mapped timing is not yet proven.

RTL must fail elaboration when its tile/row dimensions no longer match this
contract. PPA must reject a measured transaction whose duration or overlap
violates the declared contract. A future implementation may reduce width only
after changing the canonical spec and re-establishing the performance
baseline; it must not silently serialize these transactions.

性能优先基线明确承诺宽并行硬件资源，而不是假设存储具有免费无限带宽。后续若
综合结果表明面积、功耗或时序无法接受，必须先修改 spec 中的并行宽度和 latency，
再修改 RTL 并重新建立 PPA 基线。

## 5. Host Window Map

| Address range | Access | Storage |
| ---: | --- | --- |
| `0x000` - `0x03f` | write | `dram_a` |
| `0x100` - `0x13f` | write | `dram_b` |
| `0x200` - `0x23f` | read/write while idle | `dram_c`; write is used by int32 scale/mask descriptor input |
| `0x400` - `0x40f` | write | `instr_mem` |
| `0x500` | write | matmul accumulate control: bit 0 enable, bit 1 clear pulse |

The core does not validate window overflows beyond these simple address ranges.

## 6. Program Execution

For `op=0`, the uop scheduler runs:

```text
ST_IDLE
  -> ST_FETCH on start
  -> ST_MATMUL when MATMUL uop starts
  -> ST_FETCH when matmul array completes
  -> ST_DONE on HALT or unknown opcode
  -> ST_IDLE after wrapper drops start
```

In `ST_FETCH`, the scheduler reads `instr_mem[pc]`, increments `pc`, and
dispatches the uop. LOAD/STORE commands operate on compute-cluster local
storage through explicit scheduler commands. MATMUL is issued to Matrix engine
and the scheduler waits for its completion.

Supported `op=0` uops:

| Uop | Current behavior |
| --- | --- |
| `LOAD A/B` | bind the selected MatMul operand bank; no duplicate full-tile copy |
| `MATMUL` | start A1 matmul array |
| `STORE C` | copy accumulator buffer into output window |
| `HALT` | finish program |

The obsolete `op=0` whole-vector Softmax tasks and X/Y windows were removed.
Softmax primitives remain in the shared ISA because `op=1` Attention Softmax
uses them through real vector, reduction, and SFU engines.

For `op=1`, the common Uop Scheduler executes the Compiler-expanded attention
row-softmax primitive program:

```text
prepare input row
  -> REDUCE_MAX
  -> vector subtract row max
  -> vector clamp to EXP range
  -> per-lane SFU EXP
  -> REDUCE_SUM
  -> SFU RECIP
  -> vector normalization
  -> HALT
```

Row and lane operands come from the program; Compute cluster no longer
increments them or selects the next Softmax primitive. It only routes operands,
starts `vector_engine`, `reduction_engine`, or `sfu_lut`, captures the response,
and returns completion to the Scheduler. The path remains an in-order
start/done baseline without valid/ready backpressure, response queues, or
per-engine stall counters.

For `op=2`, the core uses the same matmul FSM but drives
`matmul_array.mixed_u16s8_q15=1`. This lets the A-side operand carry unsigned
Q0.15 probabilities while B remains signed int8. The array accumulates Q15
products internally and exposes `result >>> 15` as int32 output.

For `op=3`, the wrapper loads an int32 score tile into `dram_c`. The core
processes eight rows through `VEC_SCALE_FIXED` using multiplier `11585`, shift
`15`, and round-nearest-away-from-zero, then writes scaled int32 values back to
`dram_c`. Mask policy is `none`; causal/padding/tail masks are not claimed.

## 6. Matmul A1 Array

`matmul_array.sv` is parameterized by `M`, `N`, and `K`. Current config is
8x8x8.

Normal `op=0` data shape:

```text
A: M x K, signed int8
B: K x N, signed int8
C: M x N, signed int32
```

Mixed `op=2` data shape:

```text
A/P: M x K, unsigned Q0.15 in 16-bit lanes
B:   K x N, signed int8
C:   M x N, signed int32 after arithmetic shift by 15
```

For attention PV:

```text
P = softmax(scores)      unsigned Q0.15 probability
V = value matrix         signed int8
O = P * V               signed int32 output for current bring-up
```

For one output element:

```text
P_real          = P_q15 / 32768
acc_q15[i,j]    = sum_k P_q15[i,k] * V_int8[k,j]
O_int[i,j]      = acc_q15[i,j] >>> 15
```

Example:

```text
P_q15 = [24576, 8192]    // [0.75, 0.25]
V     = [20, -12]
acc_q15 = 24576 * 20 + 8192 * (-12) = 393216
O_int   = 393216 >>> 15 = 12
```

The output is an integer value in the V domain. It is not an int8 activation
until a separate output requant rule is applied.

Behavior:

- on `start`, clear 64 result accumulators;
- for each active `k_idx`, update all `M*N = 64` output accumulators in
  parallel;
- each active cycle performs 64 signed int8-by-int8 MACs into int32 results;
- after `K` slices, assert `done`;
- `npu_v0_compute_cluster` commits `result_flat` into `accumulator_file`.

The nested `for i/j` loops inside the clocked block describe many same-cycle
register updates, not software-style serial loop execution. Only `k_idx`
advances across cycles. This is why the measured matmul compute phase moved
from the old 512-cycle scalar baseline to about 10 cycles.

For a cycle-by-cycle diagram of the current 64-MAC/cycle behavior, see
`docs/design/v0_cnn/fc1_k_streaming_matmul.md`, section
`2.1 Cycle-By-Cycle Example / 逐拍计算例子`.

K-streaming matmul does not change this physical parallelism. It repeats the
same `8x8x8` array operation for multiple K chunks and changes the commit
semantics from:

```text
accumulator_file = tile_result
```

to:

```text
accumulator_file += tile_result
```

when `matmul_accumulate_enable` is set through host address `0x500`.

K-streaming matmul 不改变物理并行度。它只是对多个 K chunk 重复执行同一个
`8x8x8` array operation，并在 `matmul_accumulate_enable` 置位时把提交语义从
覆盖改为累加。

Mixed mode changes the operand width and output scaling, not the physical
parallelism: the array still updates 64 output elements per active K slice.
Until the PPA model is upgraded, mixed `16x8` multiplier area/energy is reported
as an L0 model limitation, not a real ASIC cost.

Detailed A1 explanation is in `docs/matmul_array_a1.md`.

Mixed PV verification requirements:

- Python golden for `attention_pv_q15_i8_i32`;
- matrix RTL test for direct mixed `u16s8_q15` behavior;
- CPU-to-NPU transformer workload `transformer_attention_pv_s8_d8` using
  `SOC_NPU_JOB_OP_MATMUL_U16S8_Q15`;
- PPA report labels PV provenance as measured mixed matrix path and states that
  current L0 area/energy uses generic MAC model coefficients.

## 7. Softmax Path

Only the common-Scheduler Attention `op=1` Softmax path remains. The old
Phase-0 `op=0` Softmax was removed because it duplicated the operation with
single-cycle whole-vector tasks, had no model dependency, and produced
non-representative timing. `op=0` remains the normal int8 MatMul program mode
used by MNIST/CNN.

Attention Softmax writes Q0.15-style outputs back to `dram_c`. Its primitive
engines still use start/done pulses and simplified SFU EXP/RECIP behavior.

A3 should replace this with:

- vector lane active cycles;
- reduction latency;
- exp approximation latency;
- reciprocal/div latency;
- dependency stalls between vector stages.

## 8. Current Timing Baseline

From `make perf-report` after enabling the 4-lane core host interface and
`WORDS_PER_CYCLE=4` NPU-side movement:

```text
matmul total cycles:       81
core total cycles:         18
Matrix datapath cycles:     8
softmax total cycles:      30
softmax core cycles:       11
```

Matmul job time is now dominated by wrapper/data movement rather than core
compute.

## 9. Limitations

- `instr_mem` has only 16 entries.
- Program is preloaded before launch; no instruction streaming/prefetch.
- Core cannot directly access SoC SRAM.
- Legacy uop vector/SFU operations are single-cycle tasks.
- Attention primitive engines still use start/done, not valid/ready.
- `op=1` attention softmax is a fixed `8x8` tile loop, not a general tiled or
  grouped full-attention command.
- `op=2` mixed PV has measured cycles but uses a generic modeled `16x8`
  area/energy estimate.
- SFU EXP still uses the current bring-up approximation unless the target
  257-entry LUT path is explicitly implemented and selected.
- No issue queue, hazard tracking, or pipeline backpressure.
- No scratchpad bank conflict model.
- Host writes are blocked during execution instead of using double buffering.

## 10. Next Work

Core changes should now follow the Transformer v1 evidence path:

1. Keep the A1 matrix array stable while mixed PV and attention stage reports
   remain regression-covered.
2. Review and implement the primitive valid/ready contract before adding a
   scheduler-visible vector/reduction/SFU issue path.
3. Add per-engine active/stall/op counters from reviewed event sources before
   exposing new Transformer CSRs or PPA fields.
4. Replace fixture-specific attention smoke sequencing with compiler/runtime
   generated QK -> scale/mask -> softmax -> PV stage groups.
5. Upgrade requant, mask semantics, and SFU EXP/RECIP numerical contracts
   before using measured softmax as target accuracy/PPA evidence.
6. Add scratchpad/bank visibility and conflict modeling before widening the
   core memory path or claiming overlap improvements.
