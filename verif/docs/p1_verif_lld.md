# Iter-1（P1）全栈验证与 QA 编码级详细设计文档（Verification & QA LLD）

[TOC]

Status: **Iter-1 Stage 1 — Coding-Before-LLD（`4.1 ~ 4.4` 测试团队联合详设 · 待 `5.1` 独立红队审查与 PM 签核放行 Stage 2）**
Work Packages: **`WP-15b` · `WP-16a` · `WP-16b` · `WP-17a` · `WP-17b`**
Upstream Frozen SSOTs:
- `arch/configs/npu_isa_v1.jsonc`（SHA-256: `8c353a80f6c30c89`）
- `arch/configs/npu_sku_params.jsonc`（SHA-256: `8fd5f61f0c09539e`）
- `arch/specs/npu_isa_v1.md`（Normative v1.0 Spec）
- `sw/runtime/include/npu_hal.h`、`sw/runtime/include/npu_isa_v1.h`、`sw/runtime/include/npu_sku_params.h`
- `sw/compiler/ir/npub_format.py`、`sw/compiler/ir/schedule_ir.py`、`sw/compiler/ir/machine_ir.py`、`sw/compiler/ir/graph_ir.py`
Cross-Team Contract Locks: Board `#11` / `#12` / `#13` / `#14` / `#15`（PM Iter-1 跨团队契约锁死裁决）

> **盲测与目录物理隔离铁律（P0 Rule）**：
> 1. 测试团队（`4.1 ~ 4.4`）仅允许在 `verif/` 下除 `verif/ca_model/` 以外的目录创建和修改文件；**严禁触碰 `verif/ca_model/`（归属 `1.4 ppa-ca`）、`rtl/`、`fpga/`、`sw/`、`arch/`、`docs/`、`agents/`、`scripts/` 或 `archive/`**。
> 2. **防同源共错（Blind-Test Discipline）**：`PV Model`、独立 FP64 数学真值参考及全部测试套严格仅依据冻结 SSOT（`arch/configs/`、`npu_isa_v1.md`、`npu_hal.h`、`npub_format.py`）与跨团队冻结契约（`#15`）编写，**绝不读取或复用 RTL 源码或编译器/算子内部实现代码**。

---

## 零、 范围总览、四席目录规划与跨团队锁定契约摘要

### 0.1 `verif/` 目录规划（Stage 2 代码落盘蓝图）

```text
verif/
├── docs/
│   └── p1_verif_lld.md                 # [Stage 1] 本详设文档（4.1~4.4 统一编码级真源）
├── pv_model/                           # [4.1 HW DV] Bit-Exact P1 PV Model + PVBackend IPC Worker
│   ├── __init__.py
│   ├── isa_decode.py                   # 64-bit 严格译码器 + rsvd(0) 零校验 + Iter-1 19-insn 门控
│   ├── state.py                        # PvConfig / PvMemoryModel / AguState / LoopFrame / PvCoreState
│   ├── ppu_math.py                     # Bit-Exact INT8/INT32 舍入(RNE/RTZ)、激活、残差与饱和算术
│   ├── pv_core.py                      # 5 管道异步 FIFO + Issue 快照 + 19 条 P1 指令语义 + CSU MMIO
│   ├── pv_worker.py                    # 供 3.3 PVBackend 调用的常驻 stdlib 二进制 IPC + POSIX shm Worker
│   └── test_pv_model.py                # PV Model 自测单测（python3 -m unittest）
├── ut/                                 # [4.1 HW DV] 7 大硬件子模块 L1 纯 C++ Verilator UT + xsim 冒烟
│   ├── common/
│   │   ├── npu_sim_bridge.cpp          # Verilator Vnpu_top 驱动 + 稀疏 48b AXI4 Slave（通过 -Isw/runtime/hal 引用唯一真源 npu_sim_bridge.h）
│   │   └── axi4_protocol_checker.hpp   # 内联 C++ AMBA AXI4 协议检查器（等价 ZipCPU faxi 核心规则）
│   ├── ut_global_csu.cpp               # TC-HW-CSU-*
│   ├── ut_core_frontend.cpp            # TC-HW-FE-*
│   ├── ut_tma.cpp                      # TC-HW-TMA-*
│   ├── ut_mxu.cpp                      # TC-HW-MXU-* (含 PHYS_K0=8 与 PHYS_K0=2 逐比特等价)
│   ├── ut_ppu.cpp                      # TC-HW-PPU-*
│   ├── ut_vector.cpp                   # TC-HW-VEC-*
│   ├── ut_l1_xbar.cpp                  # TC-HW-L1-*
│   ├── run_l1_ut.py                    # Python unittest 编排：编译并运行 7 套 C++ Verilator UT
│   └── xsim/                           # Vivado xsim 四态抽查（x86 Linux Vivado 批处理脚本 + SV TB）
│       ├── tb_xsim_mxu.sv
│       ├── tb_xsim_ppu.sv
│       ├── tb_xsim_npu_top.sv
│       └── run_xsim_smoke.sh
├── core_isg/                           # [4.1 HW DV] L2 核级 ISG + Epoch 字节级 SCB + PHYS_K0 双配置回归
│   ├── npu_isg.py                      # 确定性状态账本随机指令流生成器（含合法流与异常注入流）
│   ├── epoch_scb.py                    # Epoch 分段 + WSTRB 字节级 Shadow Memory 比对器
│   ├── l2_runner.cpp                   # 纯 C++ Verilator L2 驱动（导出每笔 AXI B-resp 写事件日志）
│   └── test_l2_core_isg.py             # L2 随机回归 + 双 X-initial 初值对拍 + PHYS_K0=8/2 等价回归
├── kernel_qa/                          # [4.2 Kernel QA] 独立纯 Python FP64 真值与单算子边界压测
│   ├── fp64_golden.py                  # 完全独立于 PV/RTL/3.1 的纯 Python FP64 & 精确有理数参考实现
│   ├── op_stress_vectors.py            # 对齐/非对齐尾块/极值/RNE Tie/溢出饱和测试向量工厂
│   └── test_kernel_qa.py               # TC-E2E-OP-*（PV == Sim(K0=8) == Sim(K0=2) 且 PV == FP64）
├── compiler_qa/                        # [4.3 Compiler QA] 图融合等价、INT8 精度门禁、负面注入与往返
│   ├── graph_interpreter.py            # 独立纯 Python FP64 GraphIR 解释器（用于融合等价性比对）
│   ├── test_fusion_and_quant.py        # TC-NPUSW-IR-* / TC-NPUSW-Q-*（余弦 >0.9999、Top-1 掉点 <1%）
│   ├── test_negative_gates.py          # TC-NPUSW-NEG-01..12（12 类静态门禁与 .npub 恶意注入 100% 拦截）
│   └── test_asm_roundtrip.py           # TC-NPUSW-RT-*（编解码往返 + 同输入 SHA-256 确定性）
└── e2e/                                # [4.4 Sys & E2E QA] 统一 Test Bundle、驱动鲁棒性与三端验收
    ├── bundle_schema.py                # 统一 Test Bundle 打包/校验/加载器（stdlib JSON + raw .bin）
    ├── test_drv_robustness.py          # TC-CPUSW-DRV-* / TC-CPUSW-RT-*（>4GB DMA、故障注入+软复位、隔离）
    ├── test_e2e_wp17a.py               # WP-17a：2-Layer MLP PVBackend == SimBackend(K0=8 & K0=2)
    └── kv260_wp17b_smoke.py            # WP-17b：KV260 ARM64 LinuxUioBackend == PVBackend 上板验收脚本
```

> 注：`verif/ca_model/` 归属架构团队 `1.4 ppa-ca`，不在本详设修改范围内。

### 0.2 跨团队已锁定核心契约摘要（来自 PM 裁决 `#15` 与芯片/软件联签 `#11~#14`）

为彻底消除 4 团队口径漂移，本详设严格锚定以下 6 条已冻结契约：
1. **Iter-1 P1 指令范围（19 条 RTL 实现）**：14 条核心指令（`NOP`, `SET_EVENT`, `WAIT_EVENT`, `HALT`, `LOOP_BEGIN`, `LOOP_END`, `AGU_INIT`, `AGU_STEP`, `CFG_SETI`, `MOVI`, `TMA_LOAD_2D`, `TMA_STORE_2D`, `MXU_GEMM`, `PPU_STORE`）+ `TMA_COPY_L1` + 4 条 INT8/INT32 向量指令（`VEC_ADD`, `VEC_SUB`, `VEC_MUL`, `VEC_MAX`）。`PVModel` 默认开启 `iter1_p1_profile=True` 严格同步 19 指令 + `INT8` 能力门控（其余 4 条 `P1` 向量指令 `VEC_FMA/VEC_CAST/VEC_REDUCE/VEC_SFU` 仅在 `iter1_p1_profile=False` 时开放）。
2. **CSU 硬件身份证常量**：`CSU_ISA_VER = 0x0101_0000`；`CSU_CAP_MASK_LO = 0x0000_0001`（`INT8`）；`CSU_CAP_MASK_HI = 0x0000_0000`；`CSU_SKU_GEOM = 0x1040_0448`（`NUM_CORES=1, L1_64KB=4, L2=0, MXU_CODE={M0/4=4, N0/4=4, K0=8}`，对 `PHYS_K0=2/4/8` 透明不变）。
3. **权威软件 SSOT**：`.npub` 严格遵循 `sw/compiler/ir/npub_format.py`（128B Header + `zlib.crc32` IEEE 802.3）；`NpuHal` 严格遵循 `sw/runtime/include/npu_hal.h`（8 原语同步 `submit_and_wait`）；`TMA_STORE_2D` 遵循 `npu_isa_v1.md` §5.17（`use_agu_ext=0` 时 `{DST, SRC0}=ext_off32`, `SRC1=l1_src`）。
4. **L1 / ACC 规范数据布局**：`A` 行主序 `[M_tiles*16, K_tiles*8]` INT8（行步长 `ceil(K_tiles*8/32)` Lines）；`B` 分形 `(k_t, n_t, 8, 16)` INT8（每 `8×16` 块占连续 4 Lines = 128B）；`ACC` 块主序 `(m_t*N_tiles + n_t)*32` Lines（块内 `16×16` INT32 行主序）；`Bias` 连续 `int32[N_tiles*16]`（`2*N_tiles` Lines）；`Out`/`Res` 行主序（`dst_stride==0` 时默认 `ceil(N_tiles*16*out_elem_B/32)` Lines/行）。
5. **L1 16-Bank 分块映射**：`BG[1:0] = line_addr[12:11]`（256 KB 分 4×64 KB 组：`0x0000/0x0800/0x1000/0x1800`），`bank_in_bg[1:0] = line_addr[1:0]`，`bank_id[3:0] = {BG, bank_in_bg}`，`row_in_bank[8:0] = line_addr[10:2]`，单 Bank 轮询（Round-Robin）仲裁。
6. **`PPU_STORE` 位精确流水顺序（Option A 锁死）**：`Bias(int64) -> ScaleMul(u16) -> SignedShiftRound(RNE/RTZ) + ZP(i16) -> Act/Clamp(NONE/RELU/CLAMP/RELU6) -> ResidualAdd(i8) -> FinalSat[-128,127]`；`gran=1` 时绝不对 `l1_zp_addr==0` 做特判。

---

## 一、 方案对比与选型留痕（为什么选 A 而不是 B — Why before How）

下表完整记录测试团队 4 个席位在 6 项关键工程决策上的多方案量化对比与淘汰理由：

**表 1-1：Iter-1 验证架构 6 大关键决策 A vs B 选型留痕**

| 决策项 | 归属 | 采纳方案（Option A） | 备选方案（Option B / C） | 量化硬账对比（速度 / 依赖 / 可运行性 / 盲测安全） | 淘汰理由 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **D1. L1/L2/L3 Verilator 仿真底座** | `4.1` | **纯 C++ Verilator Harness**（`verilator 5.054 + clang++` 直接驱动引脚）+ **Python 3.14 stdlib `unittest` 编排**；并在文档中预留 `cocotb` / Vivado `xsim` 适配接口 | **B**：强依赖 `cocotb + pytest + cocotbext-axi`（VPI 协程）<br>**C**：`iverilog` 仿真 | • 本地实测工具链：`verilator 5.054`、`yosys 0.71`、`clang++`、`Python 3.14.6 stdlib` **开箱即跑**；`cocotb`/`pytest`/`numpy` **未安装**<br>• 吞吐：纯 C++ Verilator 达 **200k–1M cyc/s**（比 Python VPI 快 **10–50×**），单套 L1+L2+L3 回归 `< 15 s`<br>• 协议覆盖：自研内联 C++ `Axi4ProtocolChecker`（~220 LOC）+ 随机 5 通道背压队列，等价覆盖 `faxi` + `cocotbext-axi` 全部 P1 规则 | **B** 在无外网/无三方包的本地环境直接不可运行，且 L3 整网受 VPI 拖慢；**C** 不完整支持 SV-2012 且比 Verilator 慢 20×+ |
| **D2. `PV Model` 并发执行建模** | `4.1` | **纯 Python stdlib 5 管道异步 FIFO + Issue 按值快照解释器**（`iter1_p1_profile=True` 默认开启） | **B**：纯单线程按 PC 顺序立即执行（无管道队列）<br>**C**：C++ 编写 `PV Model` | • 真实双缓冲指令流可能出现 `WAIT_EVENT(pipe_B, e)` 先于 `SET_EVENT(pipe_A, e)` 发射，或先写新 Shadow CSR 而前序管道指令尚未消费旧值<br>• 方案 A（~550 LOC Python）精准建模 5 管道 FIFO、Issue 按值快照与真实死锁检测，单次 2-Layer MLP 执行仅 **~3–8 ms**，且可直接 import `sw/compiler/ir/npu_isa_v1.py` SSOT | **B** 会在合法乱序异步指令流上误报死锁，且漏检 Shadow CSR WAR 快照语义与 15-token `EVENT_OVF`；**C** 增加双语维护成本与跨架构编译税 |
| **D3. `SimBackend` 桥接 & `PVBackend` IPC** | `4.1` / `3.3` | **`SimBackend`**：回调式连续字节跨度 `npu_sim_bridge.h`（`SimBackend` 自持 48-bit 稀疏 DDR）<br>**`PVBackend`**：常驻 `pv_worker.py` 二进制帧 IPC + POSIX 共享 `mmap` 零拷贝 | **B1**：Verilator 桥接层内部自建固定大数组 DDR（需 `ddr_write/read` 双份拷贝）<br>**B2**：C 代码嵌入 `libpython` C-API | • 方案 A1：用户态 `cpu_vaddr` 与 `dma_paddr48` 零拷贝直通，天然支持 `>= 0x0001_0000_0000ULL`（>4GB）而仅占 KB 级宿主机内存，且 `WSTRB` 在 AXI Slave 侧拆成连续字节段，屏蔽 `128b/256b` 总线位宽差异<br>• 方案 A2：彻底解耦 macOS Homebrew Python 3.14 与 KV260 Ubuntu Python ABI，常驻进程均摊延迟 `< 0.8 ms/job` | **B1** 无法零拷贝且 >4GB 寻址需重复做页表映射；**B2** 跨 macOS arm64 与 KV260 aarch64 链接 `libpython` 极易因版本 ABI 崩溃 |
| **D4. L2 Scoreboard 与协议检查机制** | `4.1` | **Epoch 分段 + AXI `B` 通道 `WSTRB` 字节级 Shadow Memory** + **内联 C++ `Axi4ProtocolChecker`** | **B**：仅在 `HALT` 后对比最终输出内存块，不挂 AXI 协议检查器 | • 方案 A 可捕获同址 WAW 中间态覆写错、非对齐尾块 `WSTRB` 越界踩脏相邻字节、跨 4KB Burst 拆分违例（防 KV260 PS 端口挂死）、`VALID` 反压抖动与挂起未响应事务 | **B** 会掩盖被后续写入覆盖的中间 Bug，且无法在仿真阶段拦截会导致 KV260 死机的 AXI 协议违例 |
| **D5. `4.2` 独立 FP64 参考实现** | `4.2` | **纯 Python `float`（IEEE-754 binary64）+ `fractions.Fraction` / 任意精度 `int` 独立数学参考**（零三方包依赖，严禁 import `verif/pv_model/` 或 `sw/kernels/`） | **B**：强依赖 `torch` / `numpy`<br>**C**：复用 `verif/pv_model/ppu_math.py` | • IEEE-754 FP64 尾数 53 bit，可精确无损表示全部 INT32 乘加中间值（$[-2^{53}, 2^{53}]$），`Fraction` 可做无舍入误差精确有理数 RNE 校验；完全独立实现彻底打破“PV 与 RTL 同源共错” | **B** 在本地无 `torch/numpy` 环境下不可运行；**C** 违反 `4.2` 盲测红线（同源共错盲区） |
| **D6. 统一 Test Bundle 容器格式** | `4.4` | **目录型自包含 Bundle**：`manifest.json`（UTF-8 元数据 + SHA-256 校验）+ `model.npub` + 原始二进制 `input_*.bin` / `expected_*.bin` / `fp64_ref_*.bin` | **B**：`.npz` / HDF5 / Protobuf 专有格式 | • 方案 A 可同时被 Python stdlib、C/C++ `SimBackend` 与 KV260 ARM64 C/Python `LinuxUioBackend` **零依赖直接 `fread`/`mmap` 消费**，人类工程师可直接 `cat manifest.json` + `hexdump` 排障 | **B** 需要三方解析库，增加 KV260 C Runtime 加载负担且不利于人类直视排障 |

---

## 二、 `4.1` HW DV：Bit-Exact P1 `PV Model` 与 `PVBackend` Worker 详设（`verif/pv_model/`）

### 2.1 架构与数据流图

```mermaid
flowchart LR
    subgraph Host["Host / Test Harness / pv_worker.py"]
        MMIO["CSU MMIO RW (0x0000..0x0198)"]
        DDR["48-bit Sparse DDR (PvMemoryModel)"]
    end

    subgraph PV["PVModel (verif/pv_model/)"]
        CSU["Global CSU State & IRQ/PMU"]
        DEC["64-bit Decoder & rsvd(0) Checker"]
        ISS["Issue Stage: Loop(4) / AGU(8) / ShadowCSR(64) / ScalarRF(256)"]
        Q0["Pipe0 FIFO: TMA_LD"]
        Q1["Pipe1 FIFO: TMA_ST"]
        Q2["Pipe2 FIFO: MXU"]
        Q3["Pipe3 FIFO: PPU"]
        Q4["Pipe4 FIFO: VEC"]
        EVT["Event Scoreboard (16x4b)"]
        MEM["On-Chip: L1(256KB) / ACC(2x16KB) / LUT(4KB)"]
    end

    MMIO --> CSU
    DDR <--> Q0
    DDR <--> Q1
    DDR --> DEC
    CSU --> DEC --> ISS
    ISS --> Q0 & Q1 & Q2 & Q3 & Q4
    Q0 & Q1 & Q2 & Q3 & Q4 <--> EVT
    Q0 & Q1 & Q2 & Q3 & Q4 <--> MEM
```

### 2.2 精确数据结构与 Python API（Item 1）

所有常量严格 `from sw.compiler.ir.npu_isa_v1 import ...` 和 `from sw.compiler.ir.npu_sku_params import ...` 动态读取，**零硬编码魔数**。

```python
# verif/pv_model/state.py
from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, Dict, List, Optional, Tuple

class CoreState(IntEnum):
    IDLE  = 0
    RUN   = 1
    HALT  = 2
    FAULT = 3

@dataclass(frozen=True)
class PvConfig:
    sku_name: str = "GEN1_4T"
    num_cores: int = 1
    l1_kb: int = 256                 # 256 KB -> 8192 lines (0x0000..0x1FFF)
    iter1_p1_profile: bool = True    # True: 严格门控 Iter-1 19 条指令 + INT8; False: 开放全部 23 条 P1
    cap_mask: int = 0x0000_0000_0000_0001  # Bit 0: INT8
    strict_rsvd_zero: bool = True    # 强制保留位非零触发 IRQ_ILLEGAL_INSN
    max_steps: int = 2_000_000       # 看门狗最大步数（防死锁无限循环，触发 WDT_TIMEOUT）

@dataclass
class AguState:
    mode: int = 0                    # 0: EXT_32B, 1: L1_16B
    base_acc: int = 0                # 无符号 32b (EXT) 或 16b (L1)
    init_saved: int = 0              # reset_on_exit 恢复初值
    pp_xor: int = 0                  # 16b (仅 L1 模式有效)
    pp_phase: int = 0                # 0 或 1
    pp_lvl_mask: int = 0             # 4b bitmask: bit[lvl]=1 时在该层 LOOP_END 翻转 pp_phase
    reset_on_exit: bool = False
    reset_lvl: int = 0               # 0..3
    steps: List[int] = field(default_factory=lambda: [0, 0, 0, 0])  # 每层有符号步长 (int32 / int16)

    def eff_addr(self) -> int:
        if self.mode == 1:
            return (self.base_acc ^ (self.pp_xor if self.pp_phase else 0)) & 0xFFFF
        return self.base_acc & 0xFFFF_FFFF

@dataclass
class LoopFrame:
    active: bool = False
    start_pc: int = 0                # 64-bit 指令字索引 (PC + 1)
    init_cnt: int = 0
    cur_cnt: int = 0

@dataclass(frozen=True)
class DecodedInsn:
    raw_u64: int
    class_id: int
    opcode: int
    flags: int
    dst: int
    src0: int
    src1: int
    imm48: int
    mnemonic: str
    pipe: str                        # "ISSUE" | "TMA_LD" | "TMA_ST" | "MXU" | "PPU" | "VEC"

@dataclass
class PipeMicroOp:
    pc: int
    insn: DecodedInsn
    resolved_dst: int                # Issue 级解析 @AGU 后的有效值
    resolved_src0: int
    resolved_src1: int
    csr_snap: Dict[int, int]         # Issue 级按值快照的目标管道 CSR (含 G0 EXT_BASE 与共享槽)

@dataclass
class PvRunResult:
    status: int                      # 0=NPU_OK, -4=NPU_ERR_HW_FAULT, -5=NPU_ERR_TIMEOUT
    total_cycles: int
    pipe_busy: Tuple[int, int, int, int, int]
    comp_code: int
    irq_status: int
    fault_pc: int
    insns_executed: int
    epoch_write_log: List[Tuple[int, int, bytes]]  # [(epoch_id, paddr48, data_bytes)] 供 L2 SCB 比对
```

**`PvMemoryModel` 48-bit 稀疏 DDR 接口**（支持直接页表与故障注入地址）：
```python
class PvMemoryModel:
    """48-bit 地址稀疏字节存储（4KB 页表），支持 >4GB 寻址与 AXI SLVERR/DECERR 故障注入。"""
    def __init__(self, fault_ranges: Optional[List[Tuple[int, int, int]]] = None) -> None: ...
    def read(self, paddr48: int, length: int) -> Tuple[int, bytes]:
        """返回 (axi_resp: 0=OKAY|2=SLVERR|3=DECERR, data)。越界 >= (1<<48) 返回 (3, b'')."""
    def write(self, paddr48: int, data: bytes) -> int:
        """返回 axi_resp: 0=OKAY|2=SLVERR|3=DECERR。"""
    def write_bytes(self, paddr48: int, data: bytes) -> None: ...
    def read_bytes(self, paddr48: int, length: int) -> bytes: ...
    def snapshot_region(self, paddr48: int, length: int) -> bytes: ...
```

**`PVModel` 顶层类公开 API**：
```python
class PVModel:
    def __init__(self, cfg: Optional[PvConfig] = None) -> None: ...
    def reset(self, global_rst: bool = True) -> None: ...
    def mmio_read32(self, offset: int) -> int: ...
    def mmio_write32(self, offset: int, val: int) -> None: ...
    def query_caps(self) -> Dict[str, int]:
        """返回 {isa_ver, cap_mask, sku_geom, num_cores, l1_kb, l2_kb}."""
    def run_job(
        self,
        ddr: PvMemoryModel,
        cmd_paddr: int,
        cmd_len_bytes: int,
        ext_bases: Sequence[int],
        max_steps: Optional[int] = None,
    ) -> PvRunResult:
        """模拟写入 CSU_EXT_BASE/CMD_BASE/CMD_LEN/DOORBELL -> 执行至 HALT 或 FAULT -> 返回 PvRunResult。"""
```

### 2.3 64-bit 精确译码器与 `rsvd(0)` 强制掩码表（Item 2a）

`decode_u64(word: int, cfg: PvConfig) -> DecodedInsn` 严格按以下顺序执行：
1. 拆分 `class_id = (word >> 60) & 0xF`, `opcode = (word >> 54) & 0x3F`, `flags = (word >> 48) & 0x3F`, `dst = (word >> 32) & 0xFFFF`, `src0 = (word >> 16) & 0xFFFF`, `src1 = word & 0xFFFF`, `imm48 = word & 0xFFFF_FFFF_FFFF`。
2. 查 `(class_id, opcode)` 表：未命中 → 抛出 `PvFault(IRQ_ILLEGAL_INSN)`。
3. 查阶段/Profile 门控：若 `cfg.iter1_p1_profile=True` 且助记符不在 **Iter-1 19 指令白名单**内 → 抛出 `PvFault(IRQ_ILLEGAL_INSN)`。
4. 查 `rsvd_zero_mask`：若 `cfg.strict_rsvd_zero` 且 `(word & rsvd_mask) != 0` → 抛出 `PvFault(IRQ_ILLEGAL_INSN)`。

**表 2-1：Iter-1 全部 19 条 P1 指令（+4 条 P1 预留）精确位域与 `rsvd(0)` 检查表**

| 助记符 | `(class, op)` | `FLAGS[5:0]` 定义 | `DST / SRC0 / SRC1` 定义 | 非零触发 `IRQ_ILLEGAL_INSN` 的保留位条件 |
| :--- | :---: | :--- | :--- | :--- |
| **`NOP`** | `(0x0, 0x00)` | 全 `rsvd(0)` | 全 `rsvd(0)` | `(word & 0x003F_FFFF_FFFF_FFFF) != 0` |
| **`SET_EVENT`** | `(0x0, 0x04)` | `[2:0] src_pipe(0..4)`, `[5:3] rsvd(0)` | `DST=event_mask`, `SRC0/1=rsvd(0)` | `flags[5:3]!=0` 或 `src_pipe>4` 或 `src0!=0` 或 `src1!=0` |
| **`WAIT_EVENT`** | `(0x0, 0x05)` | `[2:0] dst_pipe(0..4,7)`, `[3] consume_en`, `[5:4] rsvd(0)` | `DST=event_mask`, `SRC0/1=rsvd(0)` | `flags[5:4]!=0` 或 `dst_pipe in {5,6}` 或 `src0!=0` 或 `src1!=0` |
| **`HALT`** | `(0x0, 0x3F)` | `[0] notify_host`, `[5:1] rsvd(0)` | `DST=comp_code`, `SRC0/1=rsvd(0)` | `flags[5:1]!=0` 或 `src0!=0` 或 `src1!=0` |
| **`LOOP_BEGIN`** | `(0x1, 0x00)` | `[1:0] lvl`, `[2] dyn_sreg_cnt`, `[5:3] rsvd(0)` | `DST=loop_cnt/sreg`, `SRC0=end_pc_off`, `SRC1=rsvd(0)` | `flags[5:3]!=0` 或 `src1!=0` 或 (`dyn=1` 且 `DST not in [0xF000,0xF0FF]`) |
| **`LOOP_END`** | `(0x1, 0x01)` | `[1:0] lvl`, `[5:2] rsvd(0)` | `DST[7:0]=agu_upd_mask`, `DST[15:8]/SRC0/1=rsvd(0)` | `flags[5:2]!=0` 或 `dst[15:8]!=0` 或 `src0!=0` 或 `src1!=0` |
| **`AGU_INIT`** | `(0x1, 0x02)` | `[2:0] slot`, `[3] mode`, `[4] rst_on_exit`, `[5] rsvd(0)` | `EXT`: `DST=init[31:16], SRC0=init[15:0]`; `L1`: `DST=pp_xor, SRC0=init_l1`; `SRC1[3:0]=pp_lvl, [5:4]=rst_lvl, [15:6]=rsvd(0)` | `flags[5]!=0` 或 `src1[15:6]!=0` |
| **`AGU_STEP`** | `(0x1, 0x03)` | `[2:0] slot`, `[4:3] lvl`, `[5] rsvd(0)` | `DST=step[31:16]`, `SRC0=step[15:0]`, `SRC1=rsvd(0)` | `flags[5]!=0` 或 `src1!=0` |
| **`CFG_SETI`** | `(0x2, 0x00)` | `[5:0] csr_id` | `[47:0] imm48` | `csr_id in 0x00..0x07`（Host 独占）或 `csr_id` 未定义或该 CSR 保留位非零 |
| **`MOVI`** | `(0x2, 0x02)` | `[0] is_fp16_low`, `[5:1] rsvd(0)` | `DST=sreg(0xF004..0xF0FF)`, `SRC0=imm[31:16]`, `SRC1=imm[15:0]` | `flags[5:1]!=0` 或 `DST not in [0xF004,0xF0FF]` 或 (`is_fp16_low=1` 且 `src0!=0`) |
| **`TMA_LOAD_2D`** | `(0x4, 0x00)` | `[2:0] base_id`, `[3] use_agu_ext`, `[4] bcast_en`, `[5] zero_pad_en` | `DST=l1_or_lut(@AGU)`; `use_agu=1`: `SRC0=@AGU_ext, SRC1=0`; `use_agu=0`: `{SRC0,SRC1}=ext_off32` | `use_agu_ext==1` 且 (`src1!=0` 或 `src0 not in [0xEF00,0xEF07]`)；Iter-1 `bcast_en==1` 一律触发 `IRQ_ILLEGAL_INSN`（`#23 P0-4`） |
| **`TMA_STORE_2D`** | `(0x5, 0x00)` | `[2:0] base_id`, `[3] use_agu_ext`, `[4] clip_en`, `[5] rsvd(0)` | `use_agu=1`: `DST=@AGU_ext, SRC0=0`; `use_agu=0`: `{DST,SRC0}=ext_off32`; `SRC1=l1_src(@AGU)` | `flags[5]!=0` 或 (`use_agu_ext==1` 且 (`src0!=0` 或 `dst not in [0xEF00,0xEF07]`)) |
| **`TMA_COPY_L1`** | `(0x5, 0x02)` | `[0] mode_2d`, `[5:1] rsvd(0)` | `DST=l1_dst(@AGU)`, `SRC0=l1_src(@AGU)`, `SRC1=line_cnt(1D) / src_stride(2D)` | `flags[5:1]!=0` |
| **`MXU_GEMM`** | `(0x6, 0x00)` | `[3:0] act_dtype`, `[4] acc_en`, `[5] wgt_same_as_act` | `DST=acc_dst(@AGU)`, `SRC0=l1_a(@AGU)`, `SRC1=l1_b(@AGU)` | Iter-1：`act_dtype != INT8(0)` 或 (`wgt_same_as_act==0` 且 `CSR_MXU_SHAPE.wgt_dtype != INT8(0)`)（`sparse`/`gemv_fold` 已在 `CFG_SETI` 译码期拦截） |
| **`PPU_STORE`** | `(0x7, 0x00)` | `[3:0] out_dtype`, `[4] bias_en`, `[5] acc_is_fp32` | `DST=l1_dst(@AGU)`, `SRC0=acc_src(@AGU)`, `SRC1=l1_bias(@AGU)` | Iter-1 仅允许 `out_dtype == INT8(0)` 且 `acc_is_fp32 == 0` 且 (`res_add_en==0` 或 `CSR_PPU_ATTR.res_dtype == INT8(0)`)（`scale_is_fp16`/`gran>=2`/`shift_amt>47` 已在 `CFG_SETI` 译码期拦截） |
| **`VEC_ADD/SUB/MUL`** | `(0x8, 0x00..0x02)` | `[3:0] dtype`, `[4] src1_scalar`, `[5] sat_en` | `DST/SRC0/SRC1 = l1_or_sreg(@AGU)` | Iter-1：`dtype not in {INT8(0), INT32(3)}`；写 `S0..S3` 或 `>0xF0FF`；`src1_scalar==1` 且解析后 `SRC1 not in [0xF000,0xF0FF]` |
| **`VEC_MAX`** | `(0x8, 0x04)` | `[3:0] dtype`, `[4] src1_scalar`, `[5] rsvd(0)` | `DST/SRC0/SRC1 = l1_or_sreg(@AGU)` | `flags[5]!=0` 或 Iter-1 `dtype not in {INT8(0), INT32(3)}`；写 `S0..S3`；`src1_scalar==1` 且解析后 `SRC1 not in [0xF000,0xF0FF]` |
| *`VEC_FMA/CAST/REDUCE/SFU`* | `(0x8/0x9)` | 见 `npu_isa_v1.md` §5.28/34/37/39 | 见规范 | `iter1_p1_profile=True` 时一律触发 `IRQ_ILLEGAL_INSN` |

**各 P1 CSR 的译码期保留位与 Iter-1 特性门控检查表（`CFG_SETI` 译码期立即校验，与 `chip-rtl` `#23 P0-4` 逐位一致）**：
- `CSR_EXT_BASE_0..7`（`0x00..0x07`）：Core 不可写 → `CFG_SETI` 立即 `IRQ_ILLEGAL_INSN`。
- `CSR_QUANT_0..3`（`0x08..0x0B`）：`[47:43] != 0` 或（Iter-1：`[42] scale_is_fp16 == 1` 或 `[41:40] gran >= 2` 或 `[39:32] shift_amt > 47`）→ **`CFG_SETI` 当拍触发 `IRQ_ILLEGAL_INSN`**。
- `CSR_POSTOP_0..3`（`0x0C..0x0F`）：`[47:38] != 0` 或 `[36:35] round_mode >= 2` 或 `[34:32] act_type >= 4` → `CFG_SETI` 当拍触发 `IRQ_ILLEGAL_INSN`。
- `CSR_EXT_AXI_ATTR`（`0x10`）：`[47:24] != 0` → `IRQ_ILLEGAL_INSN`。
- `CSR_WGT_DEQUANT`（`0x11`）：`[47:41] != 0` → `IRQ_ILLEGAL_INSN`。
- `CSR_TMA_LD_ATTR`（`0x1A`）：`[47:5] != 0` 或 Iter-1 `[4] sparse_24_en == 1` → **`CFG_SETI` 当拍触发 `IRQ_ILLEGAL_INSN`**。
- `CSR_TMA_ST_ATTR`（`0x22`）：`[47:4] != 0` → `IRQ_ILLEGAL_INSN`。
- `CSR_MXU_SHAPE`（`0x28`）：Iter-1 `[47] sparse == 1` 或 `[46] gemv_fold == 1` → **`CFG_SETI` 当拍触发 `IRQ_ILLEGAL_INSN`**。
- `CSR_PPU_ATTR`（`0x29`）：`[11:4] != 0` → `IRQ_ILLEGAL_INSN`。
- 未定义槽位（`0x14..0x17`, `0x1E..0x1F`, `0x23..0x27`, `0x2A..0x2F`, `0x31..0x3F`）或 Iter-1 未开放的 P2/P3 槽（`0x12..0x13`, `0x1B..0x1D` 当 `iter1_p1_profile=True`）：触发 `IRQ_ILLEGAL_INSN`。

### 2.4 5 管道异步执行模型与逐条位精确伪码（Item 2b）

#### （1）主执行循环：Issue 快照 + 5 管道异步排空 + 死锁/异常检测

```python
def execute_program(core: PvCoreState, ddr: PvMemoryModel) -> PvRunResult:
    # Doorbell 自动清零（ISA §3.5 规则 1 + #23 P0-5 同步 p1_mas_pinlist.md §2.2 复位值）:
    #   1) EVT[0..15]=0, loops[0..3].active=False, agu[0..7]=0, v_mask=0
    #   2) Shadow CSR (G1..G6) 复位: CSR_POSTOP_0..3 (0x0C..0x0F) = 0x0000_007F_FF80 (clamp=[-128,+127]),
    #      其余全部 G1..G6 CSR 复位为 0x0000_0000_0000（G0 CSR_EXT_BASE_0..7 保持 Host 写入值不变）
    core.clear_per_job_state()
    core.reset_shadow_csrs_g1_g6()
    core.state = CoreState.RUN
    core.pc = 0
    core.halted_fetch = False
    pipe_q: List[deque[PipeMicroOp]] = [deque() for _ in range(5)]  # 0:LD,1:ST,2:MXU,3:PPU,4:VEC
    issue_wait_mask: int = 0
    issue_wait_consume: bool = False
    steps = 0

    while steps < core.cfg.max_steps:
        steps += 1
        made_progress = False

        # Step A: 尝试推进 5 条异步执行管道（队头就绪则原子执行）
        for pid in range(5):
            if not pipe_q[pid]:
                continue
            head = pipe_q[pid][0]
            if head.insn.mnemonic == "WAIT_EVENT":
                mask = head.insn.dst
                consume = bool((head.insn.flags >> 3) & 1)
                if all(core.evt[i] > 0 for i in range(16) if (mask >> i) & 1):
                    if consume:
                        for i in range(16):
                            if (mask >> i) & 1:
                                core.evt[i] -= 1
                    pipe_q[pid].popleft()
                    made_progress = True
                continue
            if head.insn.mnemonic == "SET_EVENT":
                mask = head.insn.dst
                for i in range(16):
                    if (mask >> i) & 1:
                        if core.evt[i] >= 15:
                            return core.raise_fault(IRQ_EVENT_OVF, head.pc)
                        core.evt[i] += 1
                pipe_q[pid].popleft()
                made_progress = True
                continue
            # 执行真实数据面指令 (TMA_LD / TMA_ST / MXU / PPU / VEC)
            err = exec_pipe_op(core, ddr, pid, head)
            if err is not None:
                return core.raise_fault(err, head.pc)
            pipe_q[pid].popleft()
            core.pipe_busy[pid] += 1
            made_progress = True

        # Step B: 若前端在 WAIT_EVENT(PIPE_ISSUE=7)，检查是否满足放行条件
        if issue_wait_mask != 0:
            if all(core.evt[i] > 0 for i in range(16) if (issue_wait_mask >> i) & 1):
                if issue_wait_consume:
                    for i in range(16):
                        if (issue_wait_mask >> i) & 1:
                            core.evt[i] -= 1
                issue_wait_mask = 0
                made_progress = True

        # Step C: 若未停取指且前端未阻塞，取指并译码发射 1 条指令
        if (not core.halted_fetch) and (issue_wait_mask == 0):
            byte_off = core.pc * 8
            if byte_off + 8 > core.cmd_len_bytes:
                return core.raise_fault(IRQ_ILLEGAL_INSN, core.pc)  # 取指越界（缺少 HALT）
            resp, raw8 = ddr.read(core.cmd_base + byte_off, 8)
            if resp != 0:
                return core.raise_fault(IRQ_AXI_BUS_ERR, core.pc)
            word = int.from_bytes(raw8, "little")
            insn = decode_u64(word, core.cfg)  # 失败抛出 PvFault(IRQ_ILLEGAL_INSN)
            made_progress = True
            # 分发执行或按值快照入队 pipe_q[pid]
            err = issue_instruction(core, insn, pipe_q, ...)
            if err is not None:
                return core.raise_fault(err, core.pc)

        # Step D: HALT 排空完成判定
        if core.halted_fetch and all(len(q) == 0 for q in pipe_q):
            core.state = CoreState.HALT
            core.core_halt_mask = 1
            if core.halt_notify_host:
                core.irq_status |= (1 << 0)  # ALL_DONE
            return core.build_ok_result()

        # Step E: 精确死锁检测（所有非空管道全卡在 WAIT_EVENT 且前端停滞）
        if not made_progress:
            return core.raise_fault(IRQ_WDT_TIMEOUT, core.pc)

    return core.raise_fault(IRQ_WDT_TIMEOUT, core.pc)
```

> **中途异常在途管道语义（`#22 P2-2`）**：一旦 Issue 级或任意执行管道触发 `raise_fault(irq_bit, fault_pc)`，前端立即停取指（`halted_fetch = True`），`pipe_q[0..4]` 中尚未退休的后续未执行微操作立即丢弃（不产生后续副效应），但对应真实硬件契约下任何已发出的在途 AXI Burst 均已完成 `R/BRESP` 排空，随后锁存 `CSU_CORE_STATUS = {FAULT(3), fault_pc}` 与 `CSU_IRQ_STATUS |= (1 << irq_bit)`，等待 Host 调用 `CSU_SOFT_RESET` 恢复至 `IDLE(0)`。

#### （2）控制类指令位精确语义（`LOOP` / `AGU` / `CFG` / `MOVI`）

- **`LOOP_BEGIN(lvl, dyn_sreg_cnt, dst, end_pc_off)`**：
  - 若 `loops[lvl].active == True` → `IRQ_LOOP_STACK_ERR`。
  - 若 `dyn_sreg_cnt == 1`：校验 `dst ∈ [0xF000, 0xF0FF]`（否则 `IRQ_ILLEGAL_INSN`），`cnt = core.read_sreg(dst) & 0xFFFF`；否则 `cnt = dst`。
  - 若 `cnt == 0`：`pc = pc + 1 + end_pc_off`（直接跳过循环体与 `LOOP_END`，不激活 `loops[lvl]`）。
  - 否则：`loops[lvl] = LoopFrame(active=True, start_pc=pc + 1, init_cnt=cnt, cur_cnt=cnt)`；**嵌套循环 `@AGU` 入口快照（`#23 P1-1`）**：对每个 `s in 0..7`，若 `agu[s].reset_on_exit and agu[s].reset_lvl == lvl`，执行 `agu[s].init_saved = agu[s].base_acc`；随后 `pc += 1`。
- **`LOOP_END(lvl, agu_update_mask)`**：
  - 若 `loops[lvl].active == False` → `IRQ_LOOP_STACK_ERR`。
  - 若 `loops[lvl].cur_cnt > 1`：
    - `loops[lvl].cur_cnt -= 1`
    - 对每个 `s in 0..7`，若 `(agu_update_mask >> s) & 1`：
      - `a = agu[s]`
      - 若 `a.mode == 0` (`EXT_32B`)：`a.base_acc = (a.base_acc + a.steps[lvl]) & 0xFFFF_FFFF`（32-bit 有符号步长）
      - 若 `a.mode == 1` (`L1_16B`)：`a.base_acc = (a.base_acc + (a.steps[lvl] & 0xFFFF)) & 0xFFFF`（取 `steps[lvl]` 低 16-bit 二进制补码步长，`#22 P2-2` 彻底解耦 `AGU_INIT`/`AGU_STEP` 顺序）
      - 若 `(a.pp_lvl_mask >> lvl) & 1`：`a.pp_phase ^= 1`
    - `pc = loops[lvl].start_pc`（0 气泡回跳）。
  - 若 `loops[lvl].cur_cnt == 1`：
    - `loops[lvl].active = False`
    - 对每个 `s in 0..7`：若 `agu[s].reset_on_exit and agu[s].reset_lvl == lvl`：`agu[s].base_acc = agu[s].init_saved; agu[s].pp_phase = 0`
    - `pc += 1`。
- **`AGU_INIT(slot, mode, reset_on_exit, dst, src0, src1)`**：
  - `pp_lvl_mask = src1 & 0xF`，`reset_lvl = (src1 >> 4) & 0x3`。
  - `mode == 0 (EXT)`：`init_val = ((dst << 16) | src0) & 0xFFFF_FFFF`，`pp_xor = 0`。
  - `mode == 1 (L1)`：`init_val = src0 & 0xFFFF`，`pp_xor = dst & 0xFFFF`。
  - 设置 `agu[slot].mode=mode, base_acc=init_val, init_saved=init_val, pp_xor=pp_xor, pp_phase=0, pp_lvl_mask=pp_lvl_mask, reset_on_exit=reset_on_exit, reset_lvl=reset_lvl`（保留已配置的 `steps`，与 `AGU_STEP` 顺序无关）。
- **`AGU_STEP(slot, lvl, dst, src0)`**：
  - 无条件存储原始 32-bit 有符号补码步长：`raw32 = (dst << 16) | src0`; `agu[slot].steps[lvl] = raw32 - (1 << 32) if (raw32 & 0x8000_0000) else raw32`；在 `LOOP_END` 时按 `agu[slot].mode` 决定取全 32b 还是低 16b 截断（`#22 P2-2`）。

#### （3）访存类指令位精确语义（`TMA_LOAD_2D` / `TMA_STORE_2D` / `TMA_COPY_L1`）

- **片上地址边界检查函数 `check_onchip_range(line_addr, line_cnt, allow_lut=False)`**：
  - 物理有效 L1 区间：`[0x0000, l1_lines - 1]`（Gen-1 256 KB 为 `[0x0000, 0x1FFF]`）。
  - 物理有效 LUT 区间（仅 `TMA_LOAD_2D` 允许）：`[0xE000, 0xE07F]`。
  - 若 `line_cnt == 0`：合法空操作（0 字节搬运）。
  - 若目标落入物理有效区间外（包括 `0x2000..0xBFFF` 未实现 L1、`0xD000..0xDFFF` Gen-1 未实现 L2 窗、`0xC000..0xCFFF` ACC 窗被 TMA 误访问）：**立即返回 `IRQ_L1_OOB`，严禁静默回绕或写脏内存**。
- **`TMA_LOAD_2D`**：
  - 读取快照：`ext_base = csr_snap[CSR_EXT_BASE_0 + base_id]`，`ext_stride_B = (csr_snap[CSR_TMA_LD_STRIDE] >> 16) & 0xFFFF_FFFF`，`l1_stride_lines = csr_snap[CSR_TMA_LD_STRIDE] & 0xFFFF`，`rows = (csr_snap[CSR_TMA_LD_SHAPE] >> 32) & 0xFFFF`，`row_bytes = (csr_snap[CSR_TMA_LD_SHAPE] >> 16) & 0xFFFF`，`pad_val = csr_snap[CSR_TMA_LD_SHAPE] & 0xFF`。
  - `ext_off32 = resolved_src0`（`use_agu_ext=1`）或 `((src0 << 16) | src1)`（`use_agu_ext=0`）；`dst_line = resolved_dst`。
  - 对 `r in range(rows)`：
    - `row_lines = ceil(row_bytes / 32)`；计算目标行首 `cur_line = dst_line + r * l1_stride_lines`，校验 `[cur_line, cur_line + row_lines - 1]` 在 L1（或 LUT）有效范围内。
    - 计算 48-bit 外部地址 `ea = ext_base + ext_off32 + r * ext_stride_B`；若 `ea + row_bytes > (1 << 48)` → `IRQ_AXI_BUS_ERR`。
    - `resp, data = ddr.read(ea, row_bytes)`；若 `resp != 0` → `IRQ_AXI_BUS_ERR`。
    - 写入 `l1[cur_line*32 : cur_line*32 + row_bytes] = data`。
    - 若 `zero_pad_en == 1` 且 `row_bytes % 32 != 0`：将本行尾部的 `[row_bytes .. row_lines*32 - 1]` 填充为 `pad_val` 字节（满足非 32B 对齐尾块自动补齐 `act_zp` 契约）。
- **`TMA_STORE_2D`（严格按 §5.17 规范编码）**：
  - `ext_off32 = resolved_dst`（`use_agu_ext=1`）或 `((dst << 16) | src0)`（`use_agu_ext=0`）；`src_line = resolved_src1`。
  - 对 `r in range(rows)`：
    - 校验 `[src_line + r * l1_stride_lines, +ceil(row_bytes/32))` 在 L1 有效范围内（`[0x0000, 0x1FFF]`），否则 `IRQ_L1_OOB`。
    - 读取 `data = l1[cur_line*32 : cur_line*32 + row_bytes]`。
    - 写 `ea = ext_base + ext_off32 + r * ext_stride_B`，调用 `resp = ddr.write(ea, data)`；若 `resp != 0` → `IRQ_AXI_BUS_ERR`。
    - 追加 `(current_epoch_id, ea, data)` 到 `epoch_write_log`。
- **`TMA_COPY_L1`**：
  - `mode_2d == 0`：`line_cnt = src1`；校验源/目 `[dst, dst+line_cnt)` 与 `[src0, src0+line_cnt)` 均在物理 L1 内；先整体读入临时 `bytes` 再写入目标（防同块重叠拷贝方向歧义）。
  - `mode_2d == 1`（`#23 P1-5` 锁定）：读 `CSR_TMA_ST_SHAPE(rows, row_bytes)`、`dst_stride = CSR_TMA_ST_STRIDE[15:0]`、`src_stride = src1`；逐行校验 L1 边界并**仅精确写入有效字节 `[0 .. row_bytes - 1]`**，每行末 Line 的尾字节 `[row_bytes .. row_lines*32 - 1]` 按硬件精确 `wstrb` 屏蔽保持原值不变。

#### （4）计算与后处理位精确公式（`MXU_GEMM` / `PPU_STORE` / `VEC_*`）

- **`MXU_GEMM`（INT8 × INT8 → INT32，规范布局锁定 `#15`）**：
  ```python
  # 快照 CSR_MXU_SHAPE:
  M_tiles = (mxu_shape >> 28) & 0x3FFF
  N_tiles = (mxu_shape >> 14) & 0x3FFF
  K_tiles =  mxu_shape        & 0x3FFF
  # 边界检查:
  # 0. 若 M_tiles == 0 或 N_tiles == 0 或 K_tiles == 0: 合法 0-write 空操作直接返回
  # 1. ACC 目标必须落在 ACC_BANK0 [0xC000..0xC1FF] 或 ACC_BANK1 [0xC800..0xC9FF]
  #    总占用 acc_lines = M_tiles * N_tiles * 32，不得跨 Bank 或超 512 lines (16 KB) -> 否则 IRQ_L1_OOB
  # 2. A 行主序: rows = M_tiles * 16, row_stride_lines = ceil(K_tiles * 8 / 32)
  #    校验 [l1_a, l1_a + rows * row_stride_lines) ⊆ [0x0000, l1_lines)
  # 3. B 分形 (k_t, n_t, k0=8, n0=16): 总占 K_tiles * N_tiles * 4 lines
  #    校验 [l1_b, l1_b + K_tiles * N_tiles * 4) ⊆ [0x0000, l1_lines)

  def s8(b: int) -> int: return b - 256 if b >= 128 else b
  def wrap_i32(x: int) -> int:
      x &= 0xFFFF_FFFF
      return x - 0x1_0000_0000 if (x & 0x8000_0000) else x

  a_row_stride_B = math.ceil((K_tiles * 8) / 32) * 32
  for m_t in range(M_tiles):
      for n_t in range(N_tiles):
          acc_tile_byte_base = acc_offset_bytes(acc_dst, m_t, n_t, N_tiles)
          # 读取或清零 16x16 INT32 累加器块
          acc_blk = [
              0 if acc_en == 0 else read_i32_le(acc_mem, acc_tile_byte_base + (m0 * 16 + n0) * 4)
              for m0 in range(16) for n0 in range(16)
          ]
          for k_t in range(K_tiles):
              b_blk_base = l1_b * 32 + (k_t * N_tiles + n_t) * 128  # 4 lines = 128B
              for m0 in range(16):
                  a_row_base = l1_a * 32 + (m_t * 16 + m0) * a_row_stride_B + k_t * 8
                  for n0 in range(16):
                      dot = 0
                      for k0 in range(8):
                          a_val = s8(l1[a_row_base + k0])
                          b_val = s8(l1[b_blk_base + k0 * 16 + n0])
                          dot += a_val * b_val
                      acc_blk[m0 * 16 + n0] = wrap_i32(acc_blk[m0 * 16 + n0] + dot)
          for idx, val in enumerate(acc_blk):
              write_i32_le(acc_mem, acc_tile_byte_base + idx * 4, val)
  ```
  > **折叠不变量**：`PHYS_K0 = 8`、`4`、`2` 仅影响 RTL 物理子拍数（`F = 8 / PHYS_K0`），加法满足结合律，上述 `dot = sum_{k0=0..7} a*b` 数学上与所有 `PHYS_K0` 100% 逐比特一致。

- **`PPU_STORE`（INT32 ACC → INT8 L1，Option A 流水顺序锁定 `#15`）**：
  ```python
  def shift_round_signed(prod: int, shift: int, round_mode: int) -> int:
      """
      位精确有符号右移舍入（0 <= shift <= 47）：
        round_mode == 0 (RNE): 向最近偶数舍入（对称幅度，ties-to-even）
        round_mode == 1 (RTZ): 向零截断
      """
      if shift == 0:
          return prod
      neg = prod < 0
      mag = -prod if neg else prod
      quot = mag >> shift
      rem  = mag & ((1 << shift) - 1)
      half = 1 << (shift - 1)
      if round_mode == 0:  # RNE
          if rem > half or (rem == half and (quot & 1) == 1):
              quot += 1
      # round_mode == 1 (RTZ): quot 保持截断值
      return -quot if neg else quot

  def ppu_elem_int8(
      acc_i32: int,
      bias_i32: int,        # bias_en==0 时为 0
      scale_u16: int,       # 0..65535
      shift_u8: int,        # 0..47（已在 CFG_SETI 译码期门控，>47 触发 IRQ_ILLEGAL_INSN）
      zp_i16: int,          # -32768..32767
      round_mode: int,      # 0=RNE, 1=RTZ
      act_type: int,        # 0=NONE, 1=RELU, 2=CLAMP, 3=RELU6
      clamp_min_i16: int,
      clamp_max_i16: int,
      res_add_en: bool,
      res_i8: int,          # -128..127 (res_add_en==False 时为 0)
  ) -> int:
      # Stage 1: Bias（int64 无中间溢出）+ Scale 乘法
      v = acc_i32 + bias_i32
      prod = v * scale_u16
      # Stage 2: 移位舍入 + ZP + 激活/截断
      q = shift_round_signed(prod, shift_u8, round_mode) + zp_i16
      if act_type == 1:          # RELU
          if q < zp_i16:
              q = zp_i16
      elif act_type in (2, 3):   # CLAMP / RELU6（固定求值顺序 min(max(q, clamp_min), clamp_max)，clamp_min>clamp_max 时确定性取 clamp_max）
          if q < clamp_min_i16:
              q = clamp_min_i16
          if q > clamp_max_i16:
              q = clamp_max_i16
      # Stage 3: 可选残差加 + 最终 INT8 饱和
      if res_add_en:
          q = q + res_i8
      if q < -128:
          q = -128
      elif q > 127:
          q = 127
      return q
  ```
  - **Per-Channel（`gran == 1`）参数读取规则**：绝不对 `l1_zp_addr == 0` 做特判（`0x0000` 是合法 L1 地址）！
    - `scale_u16[n]` 从 `l1_scale_addr * 32 + n * 2` 读取 `uint16_le`（校验 `ceil(N_tiles*16*2 / 32)` 行不越界）；
    - `zp_i16[n]` 从 `l1_zp_addr * 32 + n * 2` 读取 `int16_le`（校验不越界）；
    - 共享 `shift_u8 = CSR_QUANT[39:32]`。
  - **写回与残差行步长**：`row_stride_lines = dst_stride if dst_stride != 0 else math.ceil(N_tiles * 16 / 32)`；`res_l1_addr`（仅 `res_add_en == 1` 时读取并校验 L1 边界）采用相同 `row_stride_lines`。

- **`VEC_ADD / VEC_SUB / VEC_MUL / VEC_MAX`（Iter-1 支持 `INT8` 与 `INT32`）**：
  - 标量退化判据：若 `dst ∈ [0xF004, 0xF0FF]`（写 `S0..S3` 或 `>0xF0FF` 触发 `IRQ_ILLEGAL_INSN`），则 `rows` 与 `vec_len` 均退化为 `1`（1-lane 标量模式，操作 32-bit 有符号整数；若源操作数在 L1，读取其首元素，支撑 `docs/software_design_master.md` §3.3 的 `VEC_ADD(S_k, S0, L1_ctrl_line)`）。
  - 向量模式（`dst ∈ [0x0000, l1_lines-1]`）：遍历 `r in range(rows)`、`c in range(vec_len)`：
    - 元素字节宽 `eb = 1`（INT8）或 `4`（INT32）；有效行步长（`#23 P1-3` 锁定）`eff_stride_lines = row_stride_lines if row_stride_lines != 0 else math.ceil(vec_len * eb / 32)`，`stride_B = eff_stride_lines * 32`。
    - `a = read_elem(src0, r, c)`（若 `src0 ∈ [0xF000, 0xF0FF]` 则广播该标量，`S0=0`）。
    - `b` 读取规则：若 `src1_scalar == 1`（已在译码期校验 `src1 ∈ [0xF000, 0xF0FF]`）广播标量；若 `row_bcast_en == 1` 且 `src1` 在 L1（`#23 P1-4` 锁定），则第 `r` 行从**紧凑 1D 字节偏移 `src1 * 32 + r * eb`** 读取 `SRC1[r]` 广播给该行全部 `c`（同步校验 `[src1, src1 + ceil(rows * eb / 32))` ⊆ 物理 L1）；否则按 `(r, c)` 逐元素读。
    - 运算：
      - `VEC_ADD`: `res = a + b`；`sat_en=1` 饱和至 `[min_v, max_v]`，`sat_en=0` 按 `eb` 位宽二进制补码截断回绕。
      - `VEC_SUB`: `res = a - b`（同上饱和/回绕）。
      - `VEC_MUL`: `res = a * b`（同上饱和/回绕）。
      - `VEC_MAX`: `res = a if a >= b else b`。

### 2.5 `PVBackend` 常驻 Worker 协议规范（`verif/pv_model/pv_worker.py`，与 `@sw-runtime` 及 `#23 P0-1` 逐字节锁定）

`sw/runtime/hal/pv_backend.c` 在 `open()` 时创建单一连续 POSIX 共享 `mmap` 后备文件并通过 `fork/exec` 启动常驻 Worker：
```text
python3 verif/pv_model/pv_worker.py --shm <file_path> --shm-size <bytes> --iter1-p1
```
Worker 启动后一次性 `open(<file_path>, O_RDWR)` + `mmap(<bytes>)`，通过匿名管道（`stdin/stdout`）收发二进制定长帧（无 `MAP_SHM`/`UNMAP_SHM` 往返消息；每次 `SUBMIT_JOB` 内联携带活跃 DMA 区域表，彻底规避 macOS 31B `shm_open` 路径限制并最小化 IPC 往返）：

**表 2-2：`pv_worker.py` 帧格式与消息协议（Little-Endian，与 `p1_runtime_hal_lld.md` 逐字节一致）**

| 字段 / 消息类型 | `msg_type` (`uint32`) | Request Payload 结构 | Response Payload 结构 |
| :--- | :---: | :--- | :--- |
| **通用帧头（8B）** | `<II` | `msg_type: u32`, `payload_len: u32` | `msg_type \| 0x8000_0000: u32`, `payload_len: u32` |
| **`MSG_QUERY_CAPS`** | `0x0001` | 空（`len=0`） | `<iIQIIII`：`status(i32), isa_ver(u32), cap_mask(u64), sku_geom(u32), num_cores(u32), l1_kb(u32), l2_kb(u32)`（32B） |
| **`MSG_SUBMIT_JOB`** | `0x0002` | `88 + 24*N` B：固定头 `<IQII8QI`（`core_mask(u32), cmd_paddr(u64), cmd_len(u32), timeout_ms(u32), ext_base[8](8×u64), num_regions(u32)`）+ `N` 条 `<QQQ`（`dma_paddr(u64), size_bytes(u64), shm_offset(u64)`） | `<iQ5IIII`：`status(i32), total_cycles(u64), pipe_busy[5](5×u32), comp_code(u32), irq_status(u32), fault_pc(u32)`（44B） |
| **`MSG_SOFT_RESET`** | `0x0003` | `<I`（4B）：`0x8000_0000 = GLOBAL_RST`，`bits[3:0] = CORE_RST_MASK` | `<i`（4B）：`status(i32)` |
| **`MSG_SHUTDOWN`** | `0x0004` | 空（`len=0`） | `<i`（4B）：`status(i32)` 后正常退出码 0 |

---

## 三、 `4.1` HW DV：`SimBackend` 桥接 ABI、L1 7 模块 UT、L2 ISG+SCB 与 `xsim` 计划

### 3.1 `SimBackend` 冻结 C ABI（唯一真源 `sw/runtime/hal/npu_sim_bridge.h`，`#23 P0-2` 逐字锁定）

RTL（`rtl/`）保持 **100% 纯可综合 SystemVerilog（零 DPI-C）**；Stage 2 全仓仅保留唯一头文件 **`sw/runtime/hal/npu_sim_bridge.h`**（`verif/ut/common/npu_sim_bridge.cpp` 编译时通过 `-Isw/runtime/hal` 直接 `#include "npu_sim_bridge.h"`，杜绝双头漂移），分别编译链接 `Vnpu_top` 产出 `libnpu_sim_k8.a` 与 `libnpu_sim_k2.a`：

```c
/* sw/runtime/hal/npu_sim_bridge.h — Single Canonical ABI (3.3 SimBackend <-> 4.1 Verilator) */
#ifndef NPU_SIM_BRIDGE_H
#define NPU_SIM_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* AXI4 response codes (matching AMBA AXI4 RRESP / BRESP) */
#define NPU_SIM_AXI_OKAY    0
#define NPU_SIM_AXI_SLVERR  2
#define NPU_SIM_AXI_DECERR  3

/* Contiguous byte-span callbacks: Verilator AXI slave decomposes WSTRB before calling wr. */
typedef int  (*npu_sim_ddr_read_fn)(void *user_ctx, uint64_t paddr48, uint8_t *dst, size_t len);
typedef int  (*npu_sim_ddr_write_fn)(void *user_ctx, uint64_t paddr48, const uint8_t *src, size_t len);
/* Optional write-completion hook for L2 Epoch Scoreboard (fired on AXI B-channel handshake). */
typedef void (*npu_sim_bresp_hook_fn)(void *user_ctx, uint64_t paddr48, const uint8_t *data, size_t len);

/* Unified cfg keys: phys_k0=<8|2>,fst=<path>,seed=<u32>,max_stall=<u32>,axi_check=<0|1>
 * Runs initial 4-cycle active-low rst_n=0 reset sequence before returning. */
int      npu_sim_create(const char *cfg, void **out_h);
void     npu_sim_destroy(void *h);

/* Returns 0 on success, -1 (NPU_ERR_INVALID_ARG) on NULL handle/callback. */
int      npu_sim_register_mem_cbs(void *h, void *user_ctx,
                                  npu_sim_ddr_read_fn rd, npu_sim_ddr_write_fn wr);
int      npu_sim_register_bresp_hook(void *h, void *user_ctx, npu_sim_bresp_hook_fn hook);

/* AXI4-Lite Master helpers driving Global CSU MMIO (0=OK, -1=invalid arg, -6=AXI err) */
int      npu_sim_mmio_write32(void *h, uint32_t offset, uint32_t val);
int      npu_sim_mmio_read32(void *h, uint32_t offset, uint32_t *out_val);

/* Clock stepping & IRQ wait:
 * step_until_irq returns 0 with *out_irq=1 when irq_out==1,
 * or -5 (NPU_ERR_TIMEOUT) with *out_irq=0 when max_cycles expires. */
int      npu_sim_step_cycles(void *h, uint64_t n_cycles);
int      npu_sim_step_until_irq(void *h, uint64_t max_cycles, int *out_irq, uint64_t *out_cycles);

/* DV backpressure / fault injection & AXI4 protocol checker counter */
void     npu_sim_set_axi_profile(void *h, uint32_t seed, uint32_t max_stall_cyc, uint64_t fault_addr_or_0);
uint32_t npu_sim_get_axi_violations(void *h);

#ifdef __cplusplus
}
#endif
#endif /* NPU_SIM_BRIDGE_H */
```

**Verilator `Axi4SlaveModel` 与 `Axi4ProtocolChecker`（`axi4_protocol_checker.hpp`）核心规则**：
1. **五通道随机反压**：在 `max_stall_cyc > 0` 时，按确定性 PRNG（`xorshift64(seed)`）独立随机拉低 `ARREADY`、`AWREADY`、`WREADY`，并随机延迟 `RVALID` 与 `BVALID`（支持最多 16 笔 Outstanding 事务，且模拟 `W` 先于 `AW` 到达场景）。
2. **`WSTRB` 连续字节段拆解**：收到每拍 `WVALID && WREADY` 后，按当前 `beat_addr` 扫描 `WSTRB`（16B 或 32B），将连续为 `1` 的位段合并为 `(span_paddr48, span_data, span_len)` 缓存在写事务槽中；直到 `WLAST` 收到且 `BVALID && BREADY` 握手成功时才正式提交写回调并触发 `bresp_hook`（严格对齐 AMBA AXI4 可见性契约）。
3. **8 条硬核 AXI4 协议断言（任何一条违规立即递增 `axi_violations` 并打时间戳报错）**：
   - `P1_4KB_BOUNDARY`：任何 `AR`/`AW` Burst 的起止地址不得跨越 4 KB 物理边界（`(addr & 0xFFF) + ((len + 1) << size) <= 4096`）。
   - `P2_VALID_STABLE`：`ARVALID`/`AWVALID`/`WVALID` 拉高且对应 `READY==0` 时，下一拍必须保持 `VALID==1` 且所有控制/数据信号零变化。
   - `P3_WLAST_EXACT`：`WLAST` 必须精确出现在第 `AWLEN + 1` 拍，禁止提前或延后。
   - `P4_RESP_READY_STABLE`：`RREADY`/`BREADY` 合规握手；无未决事务时不得出现孤儿 `W` 拍超深度。
   - `P5_ALIGNED_SIZE`：`1 << ARSIZE <= AXI_DATA_W/8` 且 `1 << AWSIZE <= AXI_DATA_W/8`。
   - `P6_ADDR48_RANGE`：48-bit 地址合法且对齐规则满足突发类型（`INCR=2'b01`）。
   - `P7_DRAIN_ON_HALT`：`irq_out` 拉高且 `ALL_DONE` 置位时，读/写 Outstanding 计数必须严格为 `0`。
   - `P8_DRAIN_ON_FAULT`：任意错误中断置位或 `CSU_SOFT_RESET` 回到 `IDLE` 时，在途 AXI Burst 必须全部完成 `R/BRESP` 排空（`outstanding == 0`）。

### 3.2 L1 层 7 大硬件子模块独立 UT 详设（`verif/ut/`）

每个模块均编写独立纯 C++ Verilator Harness（统一开启 `--x-initial unique --x-assign unique --coverage-line --coverage-toggle -Wall -Wno-DECLFILENAME`），由 `verif/ut/run_l1_ut.py`（Python `unittest`）驱动编译与判定：

**表 3-1：7 大模块 L1 单元测试矩阵（`TC-HW-*`）**

| 模块 / Harness | 用例 ID | 测试场景与精确激励 | 精确通过判据 |
| :--- | :--- | :--- | :--- |
| **1. `Global CSU`**<br>`ut_global_csu.cpp` | `TC-HW-CSU-01` | AXI4-Lite 遍历读取 `0x0000..0x0198` 复位值；尝试写 RO 寄存器（`ISA_VER/CAP_MASK/SKU_GEOM`） | `ISA_VER==0x01010000`, `CAP_LO==0x1`, `SKU_GEOM==0x10400448`；RO 写无效且 `BRESP==OKAY` |
| | `TC-HW-CSU-02` | 写 8 组 48-bit `CSU_EXT_BASE_LO/HI[0..7]`（含 `0x0000_FFFF_1234_5640` 高 16 位）并回读 | 48 位无截断、互不串扰；高 16 位 `HI[31:16]` 读回 0 |
| | `TC-HW-CSU-03` | 置位各 `IRQ_STATUS` 位，切换 `IRQ_ENABLE` 掩码，验证 `irq_out = |(STATUS & ENABLE)` 与 RW1C 写 1 清零 | 屏蔽时 `STATUS` 仍锁存、`irq_out==0`；写 0 不清除、写 1 精确清对应位 |
| | `TC-HW-CSU-04` | `DOORBELL[0]=1` 启动 → 模拟 Core 上报 `HALT(comp_code=0xABCD)` | `CORE_HALT_MASK[0]==1`, `COMP_CODE==0xABCD`, `ALL_DONE==1`, `PERF_CYCLE` 冻结 |
| | `TC-HW-CSU-05` | 在途 AXI `outstanding>0` 时注入 `GLOBAL_RST (bit31)` 与 `CORE_RST_MASK[0] (bit0)` | `RESET_DRAIN` 期间 `CSU_CORE_STATUS[31:30]` 必须保持非 `IDLE`（`2'b01 RUN`），直至 `axi_outstanding==0` 才切 `2'b00 (IDLE)`；`GLOBAL_RST` 清 `IRQ_ENABLE/EXT_BASE`，`CORE_RST` 保留之（`#23 P0-5`） |
| | `TC-HW-CSU-06` | 验证 `PERF_CYCLE_LO/HI` 与 `PERF_PIPE_BUSY[0..4]`（排除 `WAIT_EVENT` 停顿，计入活动拍） | 计数与驱动脉冲拍数误差 = `0` cycles |
| **2. `Core Frontend`**<br>`ut_core_frontend.cpp` | `TC-HW-FE-01` | 遍历全部 19 条合法 P1 指令 + 未定义 Opcode + P2/P3 指令 + 每条指令逐位翻转 `rsvd(0)` 位 | 19 条全部正确路由；非法/非零保留位 100% 精准拉高 `IRQ_ILLEGAL_INSN` 与精确 `fault_pc` |
| | `TC-HW-FE-02` | `CFG_SETI` 写合法 G1–G6 CSR vs 越权写 `G0 (0x00..0x07)` vs 写未定义 CSR vs 写非零保留位 | G0/未定义/保留位 100% 触发 `IRQ_ILLEGAL_INSN` |
| | `TC-HW-FE-03` | `MOVI` 写 `S4..S255`（含 `is_fp16_low=1`）vs 尝试写只读 `S0..S3` 或 `>0xF0FF` | `S4..S255` 值精确；写 `S0..S3` 触发 `IRQ_ILLEGAL_INSN` |
| | `TC-HW-FE-04` | 4 级嵌套 `LOOP_BEGIN/END` + `cnt==0` 硬件跳过（`PC+1+end_pc_off`）+ `dyn_sreg_cnt=1` + 重复激活同层 / 孤立 `LOOP_END` | 0 气泡回跳精确；异常嵌套 100% 触发 `IRQ_LOOP_STACK_ERR` |
| | `TC-HW-FE-05` | `@AGU0..7` EXT(32b 负步长) & L1(16b 步长 + `pp_xor` 乒乓不污染 `base_acc` + `reset_on_exit`) | `eff_addr` 每轮逐拍精确等于参考公式 |
| | `TC-HW-FE-06` | Shadow CSR 按值快照防 WAR：连续发射 `CFG_SETI(A) -> TMA_LD -> CFG_SETI(B) -> TMA_LD`（加 FIFO 满反压） | 两条 `TMA_LD` 分别锁定快照 A 与 B，零串扰 |
| | `TC-HW-FE-07` | 16×4b Event Scoreboard：`SET_EVENT` 15 次正常、第 16 次满溢反压并置位 `EVENT_OVF`；`WAIT_EVENT(consume=0/1)` 与 `PIPE_ISSUE=7` | 零令牌丢失，第 16 次 100% 触发 `EVENT_OVF` |
| **3. `TMA_LD & TMA_ST`**<br>`ut_tma.cpp` | `TC-HW-TMA-01` | `TMA_LOAD_2D` / `TMA_STORE_2D` 对齐与非对齐 `row_bytes`（`1, 13, 16, 17, 31, 32, 48, 64, 128`）+ `zero_pad_en=1` | L1 与 DDR 数据与 PV 100% Bit-Exact；非对齐字节邻域零踩脏 |
| | `TC-HW-TMA-02` | 跨越 4 KB 边界（起始 `0x0FE0` 搬 `128B`、`0x0FF3` 搬 `64B`）+ `Axi4ProtocolChecker` | 硬件自动拆包，`axi_violations == 0`，数据 Bit-Exact |
| | `TC-HW-TMA-03` | 48-bit 高位地址（`0x0001_0000_0000`、`0x000A_BEEF_1040`）+ 5 通道随机背压（`max_stall=15`） | 数据 Bit-Exact，`axi_violations == 0` |
| | `TC-HW-TMA-04` | L1 越界访问（`0x1FFF` 合法 1 行、`0x1FFF` 2 行越界、`0x2000`、`0xD000`） | 100% 精确触发 `IRQ_L1_OOB`，不发非法 L1 写 |
| | `TC-HW-TMA-05` | AXI 返回 `RRESP=SLVERR` 与 `BRESP=SLVERR`（高 Outstanding=8 在途） | 排空其余在途 Burst 后触发 `IRQ_AXI_BUS_ERR` |
| | `TC-HW-TMA-06` | `TMA_COPY_L1` 1D（`line_cnt=1..64`）与 2D（异 `src_stride`/`dst_stride`、非 32B 对齐 `row_bytes=13/17/31` + 尾字节哨兵 `0xA5`）+ L1 越界 | 与 PV 100% Bit-Exact；每行末 Line 尾字节精确 `wstrb` 屏蔽，哨兵 `0xA5` 零覆写（`#23 P1-5`） |
| **4. `MXU`**<br>`ut_mxu.cpp` | `TC-HW-MXU-01` | 单位矩阵、全 0、全 `-128`、交替 `-128/+127` 单块 `16×8×16` 与多块 `M_t×N_t×K_t`（`2×2×4`） | `ACC` 全部 INT32 与 PV **0 ULP** |
| | `TC-HW-MXU-02` | `acc_en=0` 清零首块 + `acc_en=1` 多段 K 累加 + 双 Bank `ACC` 乒乓（`0xC000` / `0xC800`） | 两 Bank 独立无串扰，累加值 **0 ULP** |
| | `TC-HW-MXU-03` | **`PHYS_K0=8` vs `PHYS_K0=2` 双配置等价测试**（相同 50 组随机/极值矩阵） | `ACC` 输出 100% 逐比特一致；验证 `T_mxu(K0=2) ≈ 4×` 计算拍 |
| | `TC-HW-MXU-04` | L1 读接口随机 `ready=0` 反压（1–7 拍抖动）+ ACC 越界（`M_t*N_t > 16`） | 反压下结果 0 ULP；越界触发 `IRQ_L1_OOB` |
| **5. `PPU`**<br>`ut_ppu.cpp` | `TC-HW-PPU-01` | Per-Tensor (`gran=0`) + `bias_en=0/1` + `scale_u16` + `shift=0..31` + `zp ∈ {-128,0,+127}` | 输出 INT8 与 PV **0 ULP** |
| | `TC-HW-PPU-02` | **RNE 半途平局（Tie-to-Even）专项**：正负向 `rem == 2^(s-1)` 且 `quot` 为偶/奇的全部 4 象限 + `RTZ` 对照 | 100% 逐比特匹配 `shift_round_signed()` 公式 |
| | `TC-HW-PPU-03` | Per-Channel (`gran=1`) 含 **`l1_zp_addr = 0x0000` 边界用例**（验证不特判 0 地址） | 100% 读出 L1 `0x0000` 处非零 ZP 向量并算对 |
| | `TC-HW-PPU-04` | 4 种 `act_type`（`NONE/RELU/CLAMP/RELU6`）× `res_add_en=0/1` 阶段顺序（Act 先于 ResAdd）+ 最终饱和 `[-128,127]` | 故意构造 `act(q) + res` 跨 `0` 或超 `127/-128` 用例，精确验证 Option A 顺序 |
| | `TC-HW-PPU-05` | `dst_stride=0`（默认紧凑）vs 显式 `dst_stride=4` + L1 写口随机反压 | 行间填充区零踩脏，输出 **0 ULP** |
| **6. `Vector`**<br>`ut_vector.cpp` | `TC-HW-VEC-01` | `VEC_ADD/SUB/MUL/MAX`（INT8 & INT32）含 `sat_en=0`（回绕）vs `sat_en=1`（饱和） | 与 PV **0 ULP** |
| | `TC-HW-VEC-02` | `src1_scalar=1`、`row_bcast_en=1`、非 16 对齐 `vec_len ∈ {1, 7, 13, 17, 31}`、`rows ∈ {1, 3, 16}` | 尾元素之后字节零覆写，输出 **0 ULP** |
| | `TC-HW-VEC-03` | 1-lane 标量退化（`DST/SRC0/SRC1 ∈ S0..S255` + `SRC0=S0` 常量填充 + `VEC_ADD(S4, S0, L1_line)`） | 标量结果精确；写 `S0..S3` 拦截 |
| **7. `L1 Crossbar`**<br>`ut_l1_xbar.cpp` | `TC-HW-L1-01` | 验证映射 `BG=addr[12:11], bank_in_bg=addr[1:0]`：4 主控同拍分别访 `BG0/BG1/BG2/BG3` | **0 停顿**单拍全部完成（吞吐 = 4 Lines/cyc = 1024 b/cyc） |
| | `TC-HW-L1-02` | 5 管道同拍争抢同一 `bank_id` 连续 1,000 拍 + 严格 `valid/ready` 稳定性监控 | Round-Robin 公平仲裁（无任何端口饥饿）、零丢数、零覆写 |
| | `TC-HW-L1-03` | 边界地址 `0x1FFF` 合法读写 vs `0x2000` / `0xD000` 越界请求 | `0x1FFF` 正常；`>=0x2000` 精准触发 `IRQ_L1_OOB` |

### 3.3 L2 核级 ISG + Epoch 字节级 SCB + `PHYS_K0` 双配置回归（`verif/core_isg/`）

- **确定性状态账本生成器 `NpuIsg(seed)`**：
  - 使用 Python `random.Random(seed)`，绝不使用 SMT 黑盒避免求解爆炸。
  - 维护核内账本：`bg_alloc[0..3]`（隔离 A/B/Out/Res 所在 BG 与 `pp_xor`）、`acc_owner[0..1]`、`evt_in_flight[0..15]`（严格 ≤15 且 HALT 前补齐 `#SET==#WAIT`）、`ddr_alloc_cursor`（随机抽样 `<4GB` 与 `>4GB` 48-bit 地址）。
  - 生成 4 类程序族：
    1. `TC-CORE-ISG-01`（随机单/多层 GEMM+PPU+TMA 链，含非对齐 `M/N/K` 尾块与 `k_chunks=1/2/3/5` 双缓冲 `@AGU` 循环）；
    2. `TC-CORE-ISG-02`（5 管道并发压力：同时发射 `TMA_LD + TMA_ST + MXU + PPU + VEC` + 五通道随机 AXI 背压 `max_stall=12`）；
    3. `TC-CORE-ISG-03`（异常与中途软复位恢复：在运行第 $N$ 条指令注入非法指令/L1 越界/AXI `SLVERR`/Event 满溢/Loop 栈错/Mid-run `CSU_SOFT_RESET`，随后立即提交合法 MLP 验证 100% 恢复）；
    4. `TC-CORE-ISG-K0EQ`（**`PHYS_K0=8` vs `PHYS_K0=2` 双配置等价回归**：同一批 50 个 Seed 指令流同时跑在 `libnpu_sim_k8` 与 `libnpu_sim_k2`，强校验 DDR 镜像、`comp_code`、`irq_status` 0-bit 差异）。
- **Epoch 字节级 Scoreboard (`epoch_scb.py`)**：
  - `PVModel` 在每条 `TMA_STORE_2D` 写回完成后记录 `(epoch_id, paddr48, expected_bytes)`；
  - `l2_runner.cpp` 通过 `npu_sim_register_bresp_hook` 记录每笔 AXI `B` 通道握手写入的 `(paddr48, actual_bytes)`；
  - `EpochScoreboard` 按地址合并字节镜像并在 `HALT` / 屏障边界逐字节比对；差 1 bit 立即输出 `(seed, paddr48, expected_hex, actual_hex, fault_pc)` 并自动开启 `fst` 波形重跑保存至 `verif/core_isg/fail_seed_<N>.fst`。
- **双随机 X 初值审计（`TC-CORE-ISG-XINIT`）**：
  - 用 Verilator `--x-initial unique --x-assign unique` 编译 `Vnpu_top`，对核心 Seed 分别传入 `+verilator+rand+reset+1` 与 `+verilator+rand+reset+2` 执行，断言两者输出 DDR、PMU 与 IRQ **完全逐比特一致**（专杀漏复位触发器）。

### 3.4 Vivado `xsim` 四态冒烟与可选 `cocotb` 适配器计划

1. **Vivado `xsim` 四态冒烟（`verif/ut/xsim/`）**：
   - 因 macOS 不支持 AMD Vivado，`verif/ut/xsim/` 交付 3 份零依赖纯 SystemVerilog-2012 自检 Testbench（`tb_xsim_mxu.sv`、`tb_xsim_ppu.sv`、`tb_xsim_npu_top.sv`）+ 批处理脚本 `run_xsim_smoke.sh`（`xvlog --sv -i rtl/include ... && xelab -debug typical && xsim -runall`）。
   - 强制四态断言：`assert (!$isunknown(dut_out_valid && dut_out_data))` 与 `assert (!$isunknown(irq_out))`，重点验证上板前 SRAM/ACC 初态、复位释放首拍与 `PHYS_K0=2` 折叠状态机无 `X`/`Z` 传播。
2. **可选 `cocotb` 适配边界**：
   - 当外部 CI 或开发机安装了 `cocotb` + `cocotbext-axi` 时，只需薄封装一层 `cocotb` Testbench 直接调用同一份 `verif/pv_model/pv_core.py` 和 `verif/core_isg/npu_isg.py`，零重复造轮子。

---

## 四、 `4.2` Kernel QA：独立纯 Python FP64 真值与单算子边界压测（`verif/kernel_qa/`）

### 4.1 独立纯 Python FP64 / 精确算术参考规范（严格打破同源共错）

`verif/kernel_qa/fp64_golden.py` **禁止** import `verif/pv_model/` 或 `sw/kernels/` 的任何计算函数，仅消费数学定义（`list[list[int]]` / `float` / `fractions.Fraction`）：

```python
# verif/kernel_qa/fp64_golden.py — Independent Reference (Zero PV/RTL/Kernel Reuse)
from fractions import Fraction
from typing import List, Optional

def ref_gemm_int8_fp64(
    a_i8: List[List[int]],        # [M][K], values in [-128, 127]
    b_i8: List[List[int]],        # [K][N], values in [-128, 127]
    bias_i32: Optional[List[int]],# [N] or None
    scale_u16: List[int],         # len 1 (PerTensor) or N (PerChannel)
    shift_u8: int,                # 0..47
    zp_i16: List[int],            # len 1 or N
    round_mode: str,              # "RNE" | "RTZ"
    act_type: str,                # "NONE" | "RELU" | "CLAMP" | "RELU6"
    clamp_min: int,
    clamp_max: int,
    res_i8: Optional[List[List[int]]] = None,
) -> List[List[int]]:
    """
    独立双轨实现：
    1) 使用 Python float (IEEE-754 FP64, 53-bit 精确整数尾数) 验证 MAC 累加无精度损失；
    2) 使用 fractions.Fraction 做精确有理数 (v * scale / 2^shift) 舍入，独立校验 RNE/RTZ 位级正确性。
    """
    M, K = len(a_i8), len(a_i8[0])
    N = len(b_i8[0])
    denom = 1 << shift_u8
    out = [[0] * N for _ in range(M)]
    for m in range(M):
        for n in range(N):
            acc_f64 = 0.0
            for k in range(K):
                acc_f64 += float(a_i8[m][k]) * float(b_i8[k][n])
            acc_int = int(acc_f64)  # 在 |acc| < 2^53 内与精确整数 100% 等价
            v = acc_int + (bias_i32[n] if bias_i32 is not None else 0)
            sc = scale_u16[0] if len(scale_u16) == 1 else scale_u16[n]
            zp = zp_i16[0] if len(zp_i16) == 1 else zp_i16[n]
            frac = Fraction(v * sc, denom)
            if round_mode == "RNE":
                q = round(frac)           # Python Fraction.__round__ 原生实现数学 IEEE 754 ties-to-even!
            else:
                q = int(frac)             # Python int(Fraction) 原生向零截断 (RTZ)!
            q += zp
            if act_type == "RELU":
                q = max(q, zp)
            elif act_type in ("CLAMP", "RELU6"):
                q = min(max(q, clamp_min), clamp_max)
            if res_i8 is not None:
                q += res_i8[m][n]
            out[m][n] = min(max(q, -128), 127)
    return out
```

> **数学独立性亮点**：`PV Model` 使用纯位运算移位掩码（模拟硬件移位器与舍入逻辑），而 `4.2` 独立参考使用 Python `float(FP64)` 累加 + `fractions.Fraction` 原生有理数 `round()` / `int()`——两条完全异构的数学路径对拍，任何位运算符号位或边界 Tie Bug 都会被当场抓获！

### 4.2 单算子边界、尾块、极值与 MFU 压测矩阵（`TC-E2E-OP-*`）

**表 4-1：`4.2 Kernel QA` Iter-1 4 大算子边界压测与交叉验证矩阵**

| 用例 ID | 被测算子 | Shape / 参数覆盖范围 | 双轨通过判据 |
| :--- | :--- | :--- | :--- |
| **`TC-E2E-OP-01`** | `gemm_int8`（纯 GEMM + 融合 Bias/ReLU/Residual） | 规整块 `(16,16,8)`, `(16,16,64)`, `(32,64,128)`；`k_chunks ∈ {1, 2, 3, 5}`（验证三分支模板无事件残留） | `PV == Sim(K0=8) == Sim(K0=2) == FP64/Fraction` 严格 **0 ULP** |
| **`TC-E2E-OP-02`** | `gemm_int8` 非对齐尾块 | `M ∈ {1, 7, 13, 15, 17, 31}` × `N ∈ {1, 7, 13, 15, 17, 31}` × `K ∈ {1, 5, 7, 9, 24, 48, 96}` | 有效区域 **0 ULP**；外围 DDR 哨兵字节（`0xA5`）100% 未被踩脏 |
| **`TC-E2E-OP-03`** | `gemm_int8` 极值、溢出、饱和与 RNE Tie | 全 `0`、全 `-128`（最大正积 `16384*K`）、交替 `-128/+127`、`bias=±(2^31-1)`、正负 `RNE` 半途平局（偶/奇商）、`shift ∈ {0, 1, 8, 16, 31}`、`zp ∈ {-128, -1, 0, +127}`、Per-Channel `l1_zp_addr=0x0000` | 与独立 `Fraction` 参考 **0 ULP**；残差溢出饱和精确钳位 `[-128, 127]` |
| **`TC-E2E-OP-04`** | `bias_add_int8`（独立 `VEC_ADD`） | `rows ∈ {1, 7, 16}`, `vec_len ∈ {1, 13, 16, 31, 64}`, `sat_en ∈ {0, 1}`, 极值 `127+127` / `-128-128` | `PV == Sim == FP64` **0 ULP** |
| **`TC-E2E-OP-05`** | `relu_int8`（独立 `VEC_MAX`） | `vec_len ∈ {1, 7, 13, 32, 64}`, 阈值 `zp ∈ {-128, 0, +10}`, 全负/全正/交替 | `PV == Sim == FP64` **0 ULP** |
| **`TC-E2E-OP-06`** | `residual_add_int8`（独立 `VEC_ADD(sat_en=1)`） | 非对齐 `M×N`, 极值双正饱和 `+127` 与双负饱和 `-128` | `PV == Sim == FP64` **0 ULP** |
| **`TC-E2E-OP-07`** | 实数域 FP64 端到端量化精度交叉校验 | 实值浮点输入 `X_f64 @ W_f64 + b_f64` → 量化为 INT8 跑 `PV/Sim` → 反量化回 FP64 比对 | 余弦相似度 **`>= 0.995`**，反量化 MAE `<= 1.0 * out_scale` |
| **`TC-E2E-OP-08`** | 单算子稳态 MFU 门禁（`64×64×128` INT8 GEMM） | 读取 `SimBackend(PHYS_K0=8)` `CSU_PERF_CYCLE` 与 `PIPE_BUSY[2]`；同步采集 `PHYS_K0=2` 周期 | `PHYS_K0=8` 稳态 `MFU = (M*N*K) / (2048 * total_cycles) >= 55%`（记录实测值供 `1.4` 校准） |

---

## 五、 `4.3` Compiler QA：融合等价、量化门禁、负面注入与汇编往返（`verif/compiler_qa/`）

### 5.1 图融合等价性与 INT8 量化掉点红线（`test_fusion_and_quant.py`）

1. **`TC-NPUSW-IR-01`（真实 `.onnx` 导入与 GraphIR 规范化）**：
   - 使用独立构造的真实二进制 `.onnx` 模型（2-Layer MLP：`Gemm/MatMul -> Add(Bias) -> Relu -> Gemm/MatMul -> Add(Bias) -> Add(Residual)`，涵盖 `M=16` 与尾块 `M=13`），经 `3.2a` 前端导入后校验 `GraphIR.validate()`、张量 Shape 与拓扑无环性。
2. **`TC-NPUSW-IR-02`（图融合数学等价性）**：
   - 独立纯 Python FP64 `GraphInterpreter`（`verif/compiler_qa/graph_interpreter.py`）分别执行融合前 `GraphIR`（独立 `Linear/Add/Relu/Add` 节点）与融合后 `GraphIR`（`FusedLinear` 节点），在 32 组随机输入上断言：
     - **FP64 余弦相似度 `> 0.99999`** 且 **最大绝对误差 `< 1e-6`**。
3. **`TC-NPUSW-IR-03`（Union-Find 异构无环切分）**：
   - 构造含 `CPU` 算子的 `NPU -> CPU -> NPU` 阻断图与 `Fork-Join` 残差分支图，断言：① 不允许将跨 CPU 前后的两个 NPU 节点错误合并成环；② 纯 NPU Fork-Join 残差分支正确合并为单一无环 NPU 子图。
4. **`TC-NPUSW-Q-01`（2-Layer INT8 MLP 量化掉点红线）**：
   - 在固定随机种子的 256 样本合成线性可分分类基准集（`D_in=64, D_hid=64, D_out=16`）上：
     - 独立 FP64 基线推理统计 `Top-1_fp64`；
     - 经 `3.2a` INT8 量化编译生成 `.npub` → 跑 `PVModel` 统计 `Top-1_int8`；
     - **门禁**：`Top-1_fp64 - Top-1_int8 < 1.0%` 且 logits 平均余弦相似度 `>= 0.99`。

### 5.2 12 类静态门禁负面注入测试矩阵（`test_negative_gates.py`，必须 100% 拦截）

严禁只跑 Happy Path！`4.3` 独立构造 12 类恶意/违规 IR、Schedule、指令与 `.npub` 载荷，断言对应静态校验器/加载器 **100% 抛出预期异常（零静默放行、零未捕获崩溃）**：

**表 5-1：`TC-NPUSW-NEG-01..12` 负面注入测试矩阵**

| 用例 ID | 注入故障类型 | 精确恶意输入构造 | 被测门禁目标 | 预期拦截结果 |
| :--- | :--- | :--- | :--- | :--- |
| `TC-NPUSW-NEG-01` | **L1 物理越界（OOB）** | `L1Slice(base_line=0x1FF0, line_count=32)`（上界 `0x2010 > 8192`） | `TileSpec.validate()` & `l1_allocator` | 100% 抛 `ValueError` / 编译失败 |
| `TC-NPUSW-NEG-02` | **L1 活跃区间重叠** | `a: [0x0000, 0x0040)` 与 `b: [0x003F, 0x0080)` 同时活跃 | `TileSpec.validate()` & `l1_allocator` | 100% 抛 `ValueError`（检出 1-line 重叠） |
| `TC-NPUSW-NEG-03` | **`pp_xor` 非法对齐 / 进位串扰** | 3 种子例：① `pp_xor=0x0030`（非 2 的幂）；② `base=0x1000, pp_xor=0x1000`；③ `base=0x00F0, cnt=32, pp_xor=0x0100`（进位污染） | `TileSpec.validate()` & `l1_allocator` | 3 种子例 100% 抛 `ValueError` |
| `TC-NPUSW-NEG-04` | **ACC Bank 溢出与非法槽号** | `m_tile=64, n_tile=128`（需 32 KB > 16 KB/Bank）；`acc_bank_id=2` | `TileSpec.validate()` | 100% 抛 `ValueError` |
| `TC-NPUSW-NEG-05` | **Event 下溢（先 WAIT 后 SET）** | `EventSlotBudget`: 未 `SET(slot=0)` 先 `WAIT(slot=0)` | `EventSlotBudget` & `pipe_scheduler` | 100% 抛 `ValueError("underflow")` |
| `TC-NPUSW-NEG-06` | **Event 计数满溢（>15）** | 连续 16 次 `SET_EVENT(slot=3)` 无 `WAIT` | `EventSlotBudget` & `pipe_scheduler` | 100% 抛 `ValueError("overflow")` |
| `TC-NPUSW-NEG-07` | **Event 退出不守恒（令牌泄漏）** | `HALT` 前 `SET(slot=2)` 3 次仅 `WAIT(slot=2)` 2 次 | `EventSlotBudget.verify_balanced()` & `pipe_scheduler` | 100% 抛 `ValueError("unbalanced")` |
| `TC-NPUSW-NEG-08` | **跨管道 Event 环路死锁** | `Pipe0: WAIT(e1) -> SET(e0)` 与 `Pipe2: WAIT(e0) -> SET(e1)` 互锁 | `pipe_scheduler` 抽象状态机死锁校验 | 100% 静态检出死锁并报错 |
| `TC-NPUSW-NEG-09` | **越权写 `G0` Host-Only CSR & 非法 CSR ID** | `CFG_SETI(csr_id=0x00, imm48=...)` 与 `CFG_SETI(csr_id=0x14, ...)` | `codegen` 编码器（及 `PVModel` 双保险） | 100% 编译期报错拒绝编码 |
| `TC-NPUSW-NEG-10` | **超 4 级 Loop 嵌套** | 构造 5 级嵌套 `LOOP_BEGIN`（`lvl=4` 或同层嵌套 `lvl=0`） | `loop_agu_lower` / `codegen` | 100% 编译期报错拒绝 |
| `TC-NPUSW-NEG-11` | **非法 Opcode / P2 越权指令 / 非零 `rsvd(0)`** | ① 注入 `TMA_LOAD_IM2COL` 到 `GEN1_ITER1_P1` 目标；② `NOP` 最低位置 `1` | `codegen` 能力与 `rsvd_zero_mask` 校验 | 100% 编译期报错拒绝 |
| `TC-NPUSW-NEG-12` | **恶意/损坏 `.npub` 二进制** | 6 种子例：坏 Magic、截断 `<128B`、`cmd_size=7`、篡改 Header 1 bit、篡改 Payload 1 bit、`req_cap_mask=0x2(FP16)` | `unpack_npub()` & `npu_model_load()` | 6 种子例 100% 精准拒绝（`ValueError` / `NPU_ERR_CAP_MISMATCH`） |

### 5.3 64-bit 汇编往返与确定性编译（`test_asm_roundtrip.py`）

- **`TC-NPUSW-RT-01`（64-bit 编码 ↔ 反汇编往返）**：对全部 19 条 Iter-1 P1 指令各随机生成 100 组合法字段，断言 `encode(decode(encode(insn))) == encode(insn)` 逐比特一致，且 `decode` 结果与 `verif/pv_model/isa_decode.py` 100% 吻合。
- **`TC-NPUSW-RT-02`（编译确定性）**：对同一 2-Layer MLP `.onnx` 文件在不同子进程中连续编译 3 次，断言产出 `.npub` 文件的 `SHA-256` 哈希 **100% 相同**（零字典遍历随机性、零时间戳污染）。

---

## 六、 `4.4` Sys & E2E QA：统一 Test Bundle、驱动压测与 `WP-17a/17b` 验收（`verif/e2e/`）

### 6.1 统一自包含 Test Bundle 规范（Item 1）

同一个 Test Bundle 目录零修改喂给 **4 套执行端**：① Python `PVModel`、② C `PVBackend`、③ Verilator `SimBackend`（`PHYS_K0=8` 与 `PHYS_K0=2`）、④ KV260 ARM64 `LinuxUioBackend`。

```text
verif/e2e/bundles/<bundle_id>/
├── manifest.json             # 元数据、张量布局、SHA-256 与验收阈值
├── model.npub                # 编译器产出的标准 128B-Header .npub 文件
├── input_0.bin               # 原始 Little-Endian 输入张量字节流（绑定 EXT_BASE_4）
├── expected_output_0.bin     # 独立黄金预期输出字节流（0 ULP Bit-Exact 锚点）
└── fp64_reference_0.bin      # 独立纯 Python FP64 浮点参考输出（float64 Little-Endian）
```

**`manifest.json` 精确 Schema**：
```json
{
  "schema_version": "1.0",
  "bundle_id": "mlp2_int8_16x64x64_res",
  "model_name": "2-Layer INT8 MLP + Bias + ReLU + Residual",
  "npub_file": "model.npub",
  "npub_sha256": "<64-hex>",
  "sku_target": "GEN1_4T",
  "req_cap_mask": "0x0000000000000001",
  "inputs": [
    {
      "name": "x",
      "file": "input_0.bin",
      "sha256": "<64-hex>",
      "ext_base_slot": 4,
      "shape": [16, 64],
      "dtype": "INT8",
      "layout": "ROW_MAJOR",
      "byte_size": 1024,
      "scale": 0.03125,
      "zero_point": 0
    }
  ],
  "outputs": [
    {
      "name": "y",
      "expected_file": "expected_output_0.bin",
      "expected_sha256": "<64-hex>",
      "fp64_ref_file": "fp64_reference_0.bin",
      "ext_base_slot": 5,
      "shape": [16, 64],
      "dtype": "INT8",
      "layout": "ROW_MAJOR",
      "byte_size": 1024,
      "scale": 0.03125,
      "zero_point": 0
    }
  ],
  "acceptance": {
    "bit_exact_ulp": 0,
    "fp64_min_cosine": 0.99,
    "timeout_ms": 5000
  }
}
```

**Iter-1 标配 2 套官方 Test Bundle**：
1. **`mlp2_int8_16x64x64_res`（规整基线）**：`X[16,64]` → Layer 1 `Linear(64→64) + Bias + ReLU`（融合 `PPU_STORE`）→ Layer 2 `Linear(64→64) + Bias + Residual(+X)`（融合 `PPU_STORE(res_add_en=1)`）→ `Y[16,64]`。
2. **`mlp2_int8_13x48x48_tail`（非对齐尾块基线）**：`M=13`（非 16 对齐）、`D_in=48, D_hid=32, D_out=48`（验证尾块补零、截断写回与残差对齐）。

### 6.2 驱动与系统鲁棒性测试矩阵（`test_drv_robustness.py`）

| 用例 ID | 测试对象 | 精确测试步骤 | 通过标准 |
| :--- | :--- | :--- | :--- |
| **`TC-CPUSW-DRV-01`** | 硬件自发现与能力校验 | `npu_ctx_create` → `query_caps` → 加载合法 `.npub` 与非法 `req_cap_mask=0x2` `.npub` | `isa_ver==0x01010000`, `cap_mask==0x1`, `l1_kb==256`; 非法返回 `NPU_ERR_CAP_MISMATCH` |
| **`TC-CPUSW-DRV-02`** | **48-bit >4GB 高位 DMA 寻址** | `SimBackend` 强制将 `cmd_buf`、`EXT_BASE_0/1/4/5` 分配在 `0x0001_2345_0000ULL` 与 `0x000F_0000_0000ULL`（突破 32-bit 4GB 墙）运行 MLP | 输出与低址跑法 **0 ULP Bit-Exact**，`axi_violations == 0` |
| **`TC-CPUSW-DRV-03`** | **全异常注入 + 软复位无缝恢复** | 依次注入 5 类硬件故障（`ILLEGAL_INSN` / `L1_OOB` / `AXI_BUS_ERR` / `EVENT_OVF` / `LOOP_STACK_ERR`）+ 1 类超时死锁（`NPU_ERR_TIMEOUT`）→ 验证返回码与 `fault_pc` → 调用 `soft_reset` → 立刻跑完整 MLP | 每次均返回准确错误码与 `fault_pc`；`soft_reset` 后 100% 恢复且紧随 MLP **0 ULP** |
| **`TC-CPUSW-DRV-04`** | **中断 RW1C 单一清灯与轮询兼容** | 连续提交 20 次任务验证无丢中断、无二次误清灯导致挂起 | 20/20 次零超时，每次 `irq_status == 0x1 (ALL_DONE)` |
| **`TC-CPUSW-RT-01`** | **多任务背靠背上下文隔离** | 交替运行 `Bundle A (16×64)` → `Bundle B (13×48)` → `Bundle A`（复用同一 `npu_runtime_ctx_t`） | 两次 `Bundle A` 输出字节 SHA-256 100% 相同，零 L1/CSR/ACC 串扰 |

### 6.3 `WP-17a`（仿真门禁）与 `WP-17b`（KV260 实板冒烟）验收流程

1. **`WP-17a`（放行 KV260 Bitstream 打包前置硬门禁，`test_e2e_wp17a.py`）**：
   - 分别用 `PVBackend`、`SimBackend(PHYS_K0=8)`、`SimBackend(PHYS_K0=2)` 加载同一 `mlp2_int8_16x64x64_res` 与 `mlp2_int8_13x48x48_tail` Test Bundle：
     - 断言 `SHA256(PV) == SHA256(Sim_K8) == SHA256(Sim_K2) == manifest.expected_sha256`（**0 ULP Bit-Exact**）；
     - 断言三端与 `fp64_reference_0.bin` 余弦相似度 `>= 0.99`；
     - 断言 `Sim_K8` 与 `Sim_K2` 的 `npu_sim_get_axi_violations() == 0`；
     - 输出并归档双配置 `total_cycles` 与 `pipe_busy[0..4]` 给 `1.4 ppa-ca`（`WP-18`）做 `<15%` 周期校准。
2. **`WP-17b`（KV260 实板 `100 MHz, PHYS_K0=2` 冒烟验收计划，`kv260_wp17b_smoke.py`）**：
   - **板级硬件映射（与 `@chip-rtl` `#14` 及 `@sw-runtime` `#11` 锁定）**：`Global CSU` 位于 `M_AXI_HPM0_FPD` 基址 `0xA000_0000`（64 KB），中断接 `pl_ps_irq0[0]` = GIC SPI 89 高电平触发（`interrupts = <0 89 4>;`），DMA 走 `S_AXI_HP0_FPD`（128-bit）+ CMA 连续物理内存。
   - **5 步实板验收清单**：
     1. **设备探测**：打开 `/dev/uio0`，确认 `CSU_ISA_VER == 0x0101_0000`、`CSU_CAP_MASK_LO == 0x1`、`CSU_SKU_GEOM == 0x1040_0448`；
     2. **ARM64 PS–PL Cache 脏数据专项验证（`TC-CPUSW-DRV-CACHE`）**：在 `output_buf` 先写入全 `0xDE` 脏哨兵并读入 CPU D-Cache 使其热驻留，随后调用 `npu_session_run`（验证底层 `NPU_CACHE_CLEAN` + `dsb sy` + 完成后 `NPU_CACHE_INVALIDATE`），断言 CPU 读回不含任何残余 `0xDE` 且 100% 匹配真值；
     3. **三端 Bit-Exact 签核**：在 KV260 ARM64 上对同一 2 套 Test Bundle 同时运行 `LinuxUioBackend` 与 `PVBackend`，断言输出字节 **100% 逐比特一致（`SHA-256` 相同）**；
     4. **板级中断与软复位**：验证 GIC SPI 89 中断正常唤醒（非忙等死锁），并注入 1 次 `IRQ_ILLEGAL_INSN` → `soft_reset` → 重跑 MLP 恢复通过；
     5. **性能回填**：采集 KV260 `100 MHz` 实测 `total_cycles`、`pipe_busy[0..4]` 与墙钟延迟（ms），核对 `total_cycles(KV260)` 与 `total_cycles(Sim_K2)` 偏差 `< 15%`（允许真实 DDR4 延迟差异）。

---

## 七、 SSOT 全量字段映射与测试追溯矩阵（Item 4）

### 7.1 Iter-1 P1 指令追溯矩阵（19 条实现 + 4 条预留 + P2/P3 负面拦截）

| 指令助记符 | `(Class, Op)` | `PVModel` 处理 | L1 UT 用例 | L2 ISG 用例 | Kernel/Compiler/E2E 用例 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `NOP` | `(0x0, 0x00)` | `pv_core.py` | `TC-HW-FE-01` | `TC-CORE-ISG-01` | `TC-NPUSW-NEG-11`, `TC-NPUSW-RT-01` |
| `SET_EVENT` | `(0x0, 0x04)` | `pv_core.py` | `TC-HW-FE-07` | `TC-CORE-ISG-01/02/03` | `TC-NPUSW-NEG-05..08`, `WP-17a` |
| `WAIT_EVENT` | `(0x0, 0x05)` | `pv_core.py` | `TC-HW-FE-07` | `TC-CORE-ISG-01/02/03` | `TC-NPUSW-NEG-05..08`, `WP-17a` |
| `HALT` | `(0x0, 0x3F)` | `pv_core.py` | `TC-HW-CSU-04`, `TC-HW-FE-01` | `TC-CORE-ISG-01..03` | `TC-CPUSW-DRV-04`, `WP-17a/17b` |
| `LOOP_BEGIN` | `(0x1, 0x00)` | `pv_core.py` | `TC-HW-FE-04` | `TC-CORE-ISG-01/03` | `TC-NPUSW-NEG-10`, `TC-E2E-OP-01` |
| `LOOP_END` | `(0x1, 0x01)` | `pv_core.py` | `TC-HW-FE-04` | `TC-CORE-ISG-01/03` | `TC-NPUSW-NEG-10`, `TC-E2E-OP-01` |
| `AGU_INIT` | `(0x1, 0x02)` | `pv_core.py` | `TC-HW-FE-05` | `TC-CORE-ISG-01/02` | `TC-E2E-OP-01`, `WP-17a` |
| `AGU_STEP` | `(0x1, 0x03)` | `pv_core.py` | `TC-HW-FE-05` | `TC-CORE-ISG-01/02` | `TC-E2E-OP-01`, `WP-17a` |
| `CFG_SETI` | `(0x2, 0x00)` | `pv_core.py` | `TC-HW-FE-02/06` | `TC-CORE-ISG-01/03` | `TC-NPUSW-NEG-09`, `WP-17a` |
| `MOVI` | `(0x2, 0x02)` | `pv_core.py` | `TC-HW-FE-03` | `TC-CORE-ISG-01/03` | `TC-NPUSW-RT-01` |
| `TMA_LOAD_2D` | `(0x4, 0x00)` | `pv_core.py` | `TC-HW-TMA-01..05` | `TC-CORE-ISG-01..03` | `TC-CPUSW-DRV-02`, `WP-17a/17b` |
| `TMA_STORE_2D` | `(0x5, 0x00)` | `pv_core.py` | `TC-HW-TMA-01..05` | `TC-CORE-ISG-01..03` | `TC-CPUSW-DRV-02`, `WP-17a/17b` |
| `TMA_COPY_L1` | `(0x5, 0x02)` | `pv_core.py` | `TC-HW-TMA-06` | `TC-CORE-ISG-02` | `TC-NPUSW-RT-01` |
| `MXU_GEMM` | `(0x6, 0x00)` | `pv_core.py` | `TC-HW-MXU-01..04` | `TC-CORE-ISG-01/02/K0EQ` | `TC-E2E-OP-01..03/08`, `WP-17a/17b` |
| `PPU_STORE` | `(0x7, 0x00)` | `ppu_math.py` | `TC-HW-PPU-01..05` | `TC-CORE-ISG-01/02/K0EQ` | `TC-E2E-OP-01..03/07`, `WP-17a/17b` |
| `VEC_ADD` | `(0x8, 0x00)` | `pv_core.py` | `TC-HW-VEC-01..03` | `TC-CORE-ISG-02` | `TC-E2E-OP-04/06` |
| `VEC_SUB` | `(0x8, 0x01)` | `pv_core.py` | `TC-HW-VEC-01..03` | `TC-CORE-ISG-02` | `TC-NPUSW-RT-01` |
| `VEC_MUL` | `(0x8, 0x02)` | `pv_core.py` | `TC-HW-VEC-01..03` | `TC-CORE-ISG-02` | `TC-NPUSW-RT-01` |
| `VEC_MAX` | `(0x8, 0x04)` | `pv_core.py` | `TC-HW-VEC-01..03` | `TC-CORE-ISG-02` | `TC-E2E-OP-05` |
| *其余 20 条 (4 P1 预留 + 12 P2 + 4 P3)* | 见 `npu_isa_v1.jsonc` | `iter1_p1_profile=True` 触发 `IRQ_ILLEGAL_INSN` | `TC-HW-FE-01` | `TC-CORE-ISG-03` | `TC-NPUSW-NEG-11` |

### 7.2 P1 CSR、CSU MMIO、IRQ 位与 `npu_status_t` 追溯矩阵

| 类别 | SSOT 符号 / 位域 | 归属测试 ID |
| :--- | :--- | :--- |
| **CSU MMIO** | `CSU_ISA_VER (0x0000)` / `CAP_MASK_LO/HI (0x0004/0x0008)` / `SKU_GEOM (0x000C)` | `TC-HW-CSU-01`, `TC-CPUSW-DRV-01`, `WP-17b` |
| | `CSU_IRQ_STATUS (0x0010)` / `IRQ_ENABLE (0x0014)` / `SOFT_RESET (0x0018)` / `CORE_HALT_MASK (0x001C)` | `TC-HW-CSU-03/04/05`, `TC-CPUSW-DRV-03/04`, `WP-17b` |
| | `CSU_CORE0_* (0x0040..0x0054)` / `CSU_EXT_BASE0..7 (0x0100..0x013C)` | `TC-HW-CSU-02/04`, `TC-CPUSW-DRV-02`, `WP-17a/17b` |
| | `CSU_PERF_CYCLE_LO/HI (0x0180/0x0184)` / `PIPE_BUSY0..4 (0x0188..0x0198)` | `TC-HW-CSU-06`, `TC-E2E-OP-08`, `WP-17a/17b` |
| **P1 CSR** | `G0: CSR_EXT_BASE_0..7 (0x00..0x07)` | `TC-HW-CSU-02`, `TC-HW-FE-02` (写拦截), `TC-NPUSW-NEG-09` |
| | `G1: CSR_QUANT_0..3 (0x08..0x0B)` / `CSR_POSTOP_0..3 (0x0C..0x0F)` | `TC-HW-PPU-01..04`, `TC-E2E-OP-01..03` |
| | `G2: CSR_EXT_AXI_ATTR (0x10)` / `CSR_WGT_DEQUANT (0x11)` | `TC-HW-FE-02`, `TC-HW-TMA-01` |
| | `G3/G4: CSR_TMA_{LD,ST}_{STRIDE,SHAPE,ATTR} (0x18..0x1A, 0x20..0x22)` | `TC-HW-TMA-01..06`, `TC-HW-FE-06` |
| | `G5/G6: CSR_MXU_SHAPE (0x28)` / `CSR_PPU_ATTR (0x29)` / `CSR_VEC_SHAPE (0x30)` | `TC-HW-MXU-01..04`, `TC-HW-PPU-01..05`, `TC-HW-VEC-01..03` |
| **CSU IRQ 位** | `bit0 ALL_DONE` | `TC-HW-CSU-04`, `TC-CPUSW-DRV-04`, `WP-17a/17b` |
| | `bit1 ILLEGAL_INSN` | `TC-HW-FE-01/02/03`, `TC-CORE-ISG-03`, `TC-CPUSW-DRV-03`, `WP-17b` |
| | `bit2 L1_OOB` | `TC-HW-TMA-04`, `TC-HW-MXU-04`, `TC-HW-L1-03`, `TC-CORE-ISG-03`, `TC-CPUSW-DRV-03` |
| | `bit3 AXI_BUS_ERR` | `TC-HW-TMA-05`, `TC-CORE-ISG-03`, `TC-CPUSW-DRV-03` |
| | `bit4 EVENT_OVF` | `TC-HW-FE-07`, `TC-CORE-ISG-03`, `TC-CPUSW-DRV-03` |
| | `bit5 LOOP_STACK_ERR` | `TC-HW-FE-04`, `TC-CORE-ISG-03`, `TC-CPUSW-DRV-03` |
| | `bit6 WDT_TIMEOUT` | `TC-CORE-ISG-03`, `TC-CPUSW-DRV-03` |
| **`npu_status_t`** | `NPU_OK (0)`, `INVALID_ARG (-1)`, `NO_MEM (-2)`, `CAP_MISMATCH (-3)`, `HW_FAULT (-4)`, `TIMEOUT (-5)`, `IO (-6)` | `TC-CPUSW-DRV-01/03`, `TC-NPUSW-NEG-12`, `WP-17a/17b` |

---

## 八、 Stage 2 可运行全套验证矩阵、命令与准出门禁（Item 5）

所有本地验证命令均在 `export PATH="/opt/homebrew/bin:$PATH"` 环境下用 **Verilator 5.054 + AppleClang `clang++` + Python 3.14.6 stdlib** 零外网、零三方依赖一键跑通：

**表 8-1：Iter-1 Stage 2 可执行回归矩阵与 G2-P1 通过阈值**

| 套件 | 归属 | 运行命令 | 覆盖用例 | 耗时预算 | 强制 Pass 门禁 |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **1. `PV Model` 自测** | `4.1` | `python3 -m unittest discover -s verif/pv_model -p "test_*.py" -v` | 19 指令 + 7 IRQ + IPC Worker | `< 2 s` | 100% Pass；`rsvd(0)` 覆盖率 100% |
| **2. L1 7 模块 Verilator UT** | `4.1` | `PATH="/opt/homebrew/bin:$PATH" python3 -m unittest verif/ut/run_l1_ut.py -v` | `TC-HW-{CSU,FE,TMA,MXU,PPU,VEC,L1}-*`（39 例） | `< 25 s` | 100% Pass；`axi_violations == 0`；L1 行/分支覆盖率 ≥ 95% |
| **3. L2 核级 ISG + SCB + 双 `PHYS_K0`** | `4.1` | `PATH="/opt/homebrew/bin:$PATH" python3 -m unittest verif/core_isg/test_l2_core_isg.py -v` | `TC-CORE-ISG-01..03`, `K0EQ`, `XINIT`（≥50 Seeds） | `< 45 s` | 100% Bit-Exact；`axi_violations == 0`；双 X 初值一致；`K0=8 == K0=2` |
| **4. Kernel QA（FP64 交叉）** | `4.2` | `PATH="/opt/homebrew/bin:$PATH" python3 -m unittest verif/kernel_qa/test_kernel_qa.py -v` | `TC-E2E-OP-01..08` | `< 20 s` | `PV == Sim(K0=8) == Sim(K0=2) == FP64/Fraction` 0 ULP；`MFU >= 55%`（`K0=8`） |
| **5. Compiler QA（含负面注入）** | `4.3` | `python3 -m unittest discover -s verif/compiler_qa -p "test_*.py" -v` | `TC-NPUSW-{IR,Q,NEG,RT}-*`（含 12 类负面注入） | `< 10 s` | 融合余弦 `>0.9999`；Top-1 掉点 `<1%`；负面拦截 **12/12 = 100%**；往返 0 bit 差 |
| **6. E2E & 驱动鲁棒性（`WP-17a`）** | `4.4` | `PATH="/opt/homebrew/bin:$PATH" python3 -m unittest discover -s verif/e2e -p "test_*.py" -v` | `TC-CPUSW-DRV/RT-*`, `WP-17a`（2 套 Bundle） | `< 30 s` | >4GB DMA 通过；全异常软复位 100% 恢复；`PV == Sim(K0=8) == Sim(K0=2)` 0 ULP |
| **7. Vivado `xsim` 四态冒烟** | `4.1` | `bash verif/ut/xsim/run_xsim_smoke.sh`（x86 Vivado 主机） | `tb_xsim_{mxu,ppu,npu_top}.sv` | `< 60 s` | 零 `X/Z` 传播，复位与 BRAM 语义 100% 通过（上板前必过） |
| **8. KV260 实板冒烟（`WP-17b`）** | `4.4` | `python3 verif/e2e/kv260_wp17b_smoke.py --bundle verif/e2e/bundles/mlp2_int8_16x64x64_res` | UIO/CMA/IRQ/Cache + 双 Bundle 实板对拍 | `< 5 s` | `LinuxUioBackend == PVBackend` 0 ULP；无脏 Cache 残留；PMU 周期误差 `<15%` |
| **9. 仓库治理三门禁** | 全员 | `python3 scripts/audit_svgs.py && python3 scripts/render_docs_html.py && python3 scripts/check_workflow.py` | 文档/SVG/工作流审计 | `< 5 s` | 全部返回退出码 `0` |
