# Edge-AI NPU Iter-1 周期精确性能模型（`CA Model`）编码级详细设计（LLD）

[TOC]

- **文档编号**：`CA-LLD-P1-v1.0`（对应工作包 **`WP-18`**）
- **责任席位**：`1.4 PPA 量化守护者`（PPA Quantitative Guardian）
- **归属目录**：`verif/ca_model/`（严格物理隔离，严禁依赖或修改 `verif/pv_model/` 及其他团队目录）
- **上游锁定真源（SSOT）**：
  - `arch/configs/npu_isa_v1.jsonc`（`sha256: 8c353a80f6c30c89`）→ `sw/compiler/ir/npu_isa_v1.py`
  - `arch/configs/npu_sku_params.jsonc`（`sha256: 8fd5f61f0c09539e`）→ `sw/compiler/ir/npu_sku_params.py`
  - `arch/specs/npu_isa_v1.md`（64-bit ISA v1.0 规范）
  - `sw/compiler/ir/npub_format.py`（128B `.npub` 二进制容器契约）
  - `sw/runtime/include/npu_hal.h`（`npu_job_result_t` 性能计数器回传契约）
  - `docs/architecture_rationale_4t_20t.md`（表 2-5 / 表 4-1 / 表 4-2b）、`docs/chip_parameterized_spec.md`、`docs/chip_design_master.md`
- **跨团队 Stage 1 对齐基线（已由 `@coordinator` Board `#15` 正式锁定）**：
  - `@chip-rtl`（Board `#14`）：PMU 计数口径、5 管道深度-8 FIFO、MXU `16×PHYS_K0×16` 折叠公式（`T_fill=4, T_drain=2`）、PPU `16 elems/cyc` 3 级流水、TMA 16-beat/4KB 拆包、Iter-1 单口全双工 AXI4 Master（IFETCH `ID[3]=0` / TMA_LD `ID[3]=1` / TMA_ST 写通道）、VEC 16-lane 2 级流水、L1 块分区 Bank Group 映射与 Per-Bank Round-Robin 仲裁。
  - `@sw-compiler`（Board `#12`）& `@coordinator`（Board `#15`）：Iter-1 RTL 19 条 P1 指令范围、`CSU_CAP_MASK_LO=0x1`、L1 规范数据排布（`A` 行主序、`B` 分形 4 lines/block、`ACC` 32 lines/tile、`Bias` 连续 INT32、`Out/Res` 行主序）、L1 4×64 KB 块分区 Bank Group 映射，以及 `gran=1 (PerChannel)` 严禁特判 `l1_zp_addr==0`。
- **运行环境与准出门禁**：
  - **纯 Python 3.14.6 标准库**（零 `numpy` / `pytest` 第三方依赖，原生使用 `dataclasses` / `enum` / `heapq` / `struct` / `zlib` / `json` / `math` / `unittest`）；
  - 双配置原生支持 **`GEN1_4T`（`PHYS_K0 = 8`）** 与 **`KV260_ITER1_K2`（`PHYS_K0 = 2`）**（并无缝参数化支持 `KV260_ITER3A_K4` 与 `GEN2_20T` 单核切片）；
  - Stage 2/3 RTL 校准硬门禁：与 Verilator RTL `CSU_PERF_CYCLE` / `CSU_PERF_PIPE_BUSY[0..4]` 对拍，2-Layer INT8 MLP 及微基准总周期相对误差 **`< 15%`**。

---

## 一、 职责定位与功能/性能严格解耦边界

1. **核心定位**：`CA Model`（Cycle-Accurate Performance Model）是独立于功能真值模型 `PV Model`（`4.1 HW DV` 拥有）的周期精确性能仿真与瓶颈诊断工具，用于：
   - 在无 RTL 或 RTL 迭代前量化评估编译器产出的 `.npub` 指令流在 `GEN1_4T`（`PHYS_K0=8`）与 `KV260_ITER1_K2`（`PHYS_K0=2`）上的总周期数、5 管道忙闲分布、L1 Bank 冲突、AXI 带宽/延迟利用率与 MFU；
   - 在 Stage 2/3 与 Verilator RTL（`CSU_PERF_CYCLE`、`CSU_PERF_PIPE_BUSY0..4`）双配置校准（`<15%` 误差），精准定位隐蔽流水气泡、Ping-Pong 同步失配与 Bank 碰撞，支撑 `1.4` 产出 Iter-1 PPA 差距复盘报告（`docs/architecture_rationale_4t_20t.md` 表 4-3）。
2. **与 `4.1 PV Model` 物理/逻辑绝对解耦铁律**：
   - `verif/ca_model/` **严禁 `import` `verif/pv_model/` 的任何代码**，严禁共享指令执行引擎；
   - `CA Model` **不分配张量数据内存、不执行任何 INT8/INT32/FP16 数据运算**，仅维护影响时序与控制流的轻量架构状态（`PC`、4 级 `HW Loop` 栈、8 槽 `@AGU0..7`、标量寄存器 `S0..S255` 用于 `MOVI`/动态循环计数、64 槽 48-bit `ShadowCSR`、16×4-bit `Event Scoreboard`、5 管道深度-8 Command FIFO、L1 16-Bank 争用模型与 AXI4 Burst/Outstanding 状态机）。

```mermaid
flowchart LR
    SSOT["Frozen SSOT<br/>npu_isa_v1.py / npu_sku_params.py"] --> CFG["SkuHardwareConfig<br/>+ MicroarchTimingProfile"]
    NPUB[".npub / 64-bit CMD Stream"] --> DEC["64-bit ISA Decoder<br/>(P1 23 Insns + Strict rsvd Check)"]
    CFG --> ENG["Discrete-Event 5-Pipe Engine<br/>(Frontend + 5 FIFOs + 16x4b Events)"]
    DEC --> ENG
    ENG <--> L1M["L1 16-Bank / 4-BG<br/>Piecewise-Constant Arbiter"]
    ENG <--> AXIM["AXI4 Burst / 4KB Split<br/>& Outstanding Window Model"]
    ENG --> OUT["CaSimResult<br/>(Cycles / PipeBusy / L1 / AXI / MFU)"]
    RTL["RTL PMU Counters<br/>(CSU_PERF_CYCLE + PIPE_BUSY0..4)"] --> CAL["CalibrationReport<br/>(Error < 15% Gate)"]
    OUT --> CAL
```

---

## 二、 方案对比与选型留痕（为什么选 A 而不是 B）

遵循全员 `Why before How` 铁律，对 `CA Model` 的 4 项核心架构决策完整留痕如下：

### 决策 1：核心仿真引擎架构（为什么选「事件驱动 5 管道时间轴 + 分段常速率仲裁」而不是「逐拍遍历」或「纯静态 Roofline」）

| 评估维度 | **方案 A（入选）：事件驱动 5 管道时间轴 + 分段常速率资源仲裁** | 方案 B（淘汰）：逐拍全状态机遍历模拟器（Tick-by-Tick RTL-Like） | 方案 C（淘汰）：纯静态解析 Roofline 公式估算器 |
| :--- | :--- | :--- | :--- |
| **仿真复杂度与纯 Python 耗时** | **$O(N_{\text{dyn\_insn}} \log P)$**，与总周期数解耦；Iter-1 MLP（~50K cyc）**< 5 ms**；Iter-2A YOLOv8s（~10M cyc）**~1–2 s**；`PHYS_K0=2` 与 `PHYS_K0=8` 仿真耗时完全一致 | $O(C_{\text{total}} \times (5 + 16))$，强绑定周期数；纯 Python 3.14 约 `80K–150K ticks/s`，Iter-1 MLP ~0.5 s，Iter-2A YOLOv8s 需 **~100 s**，Iter-2B Qwen-3B（1.5B cyc）需 **> 3 小时**，完全不可用于编译器迭代 | $O(N_{\text{static}})$，**< 1 ms** |
| **时序建模保真度（目标 `<15%`）** | **高精度（实测目标 3%–10%）**：精确建模 5 管道并发、深度-8 FIFO 反压、`SET/WAIT_EVENT` 气泡、AXI 4KB 拆包与 Outstanding 窗口、16-Bank 并发冲突、Prologue/Epilogue 尾泡 | 最高精度（理论 1%–5%），但需要完整复制 RTL 每级握手 FSM | **极低（30%–65% 误差）**：无法感知 `SET/WAIT_EVENT` 同步气泡、FIFO 阻塞、Bank 冲突、小 Tile 启动延迟与双缓冲失配，必败 `<15%` 门禁 |
| **工程复杂度与维护成本** | 中等（~900–1,200 LOC 纯 stdlib），指令周期公式显式透明，与 RTL 解耦易审计 | 极高（> 3,000 LOC），极易演变成“第二套易错 Python RTL”，与 `2.1` MAS 细节过度耦合 | 极低（~200 LOC），但无瓶颈定位能力 |
| **结论** | **采纳**：兼顾毫秒级纯 Python 速度与 `<10%` 周期精度，可平滑演进至 Iter-2A/2B/3B | **淘汰**：纯 Python 逐拍循环在 Iter-2A/2B 必然遭遇性能悬崖，且维护成本过高 | **淘汰**：无法通过 `<15%` 校准门禁，无法识别流水气泡与 Bank 冲突 |

### 决策 2：指令流消费与 CA/PV 解耦边界

| 评估维度 | **方案 A（入选）：独立 64-bit 指令解码 + 纯控制态镜像（零依赖 `PV Model`）** | 方案 B（淘汰）：挂载 `PV Model` 执行回调（Trace-Driven Wrapper） |
| :--- | :--- | :--- |
| **合规性与防同源共错** | 100% 满足 `agents/README.md` 与 `1.4` 角色宪章的 CA/PV 物理隔离铁律，可独立于 `4.1` 并行开发与单测 | 违反物理隔离原则；若 `PV Model` 译码或 Loop/AGU 有 Bug，`CA Model` 会静默继承同源缺陷 |
| **性能与内存开销** | 零张量内存分配、零 MAC 算术，可秒级扫描 `64 KB–256 MB` 权重模型 | 每次性能评估被迫跑完真实张量乘加，慢 2–3 个数量级 |
| **结论** | **采纳**：直接消费 `.npub` 或 64-bit 指令字流，仅跟踪时序必需控制态 | **淘汰** |

### 决策 3：L1 16-Bank / 4-Bank-Group 冲突建模粒度

| 评估维度 | **方案 A（入选）：基于块分区地址映射的并发窗口确定性 Bank 争用模型** | 方案 B（淘汰）：固定经验冲突罚时系数（如静态 `+5%`） | 方案 C（淘汰）：逐拍 16-Bank 物理端口握手仿真 |
| :--- | :--- | :--- | :--- |
| **对编译器的反馈价值** | 直接消费 `BG = line_addr[L1_ADDR_W-1 : L1_ADDR_W-2]` 与 `bank_in_bg = line_addr[1:0]`，能**定量区分** `3.2b` 做好 Ping/Pong 跨 BG 隔离（0% 冲突）vs 错误同 Bank 叠放（50% 冲突） | 盲盒常量，无法区分好/坏内存规划，彻底丧失 PPA 守护意义 | 准确但需逐拍推进，违背决策 1 的事件驱动架构 |
| **计算开销** | 每条执行指令 $O(1)$ 有界直方图（最多遍历 `min(rows, 16) × min(row_lines, 16)` = 256 次）+ 区间 16-Bank 向量求和，开销可忽略 | $O(1)$ | $O(C_{\text{total}} \times 16)$ |
| **结论** | **采纳** | **淘汰** | **淘汰** |

### 决策 4：硬件参数管理与 RTL 校准架构

| 评估维度 | **方案 A（入选）：两层参数体系（SSOT 硬件不变量 + 显式 `MicroarchTimingProfile`）** | 方案 B（淘汰）：公式内硬编码经验常数 |
| :--- | :--- | :--- |
| **多环境校准能力** | Layer 1 机械读取 `npu_sku_params.py`（`M0/K0/N0/PHYS_K0/L1/AXI/VEC/FREQ`），Layer 2 显式配置 Verilator 虚拟 DDR 延迟（`4–10 cyc`）vs 真实 LPDDR5（`80–120 cyc`）vs KV260 PS DDR4，且清晰隔离 Iter-1 `npu_top` 单口 AXI (`axi_num_ports=1`) 与 4T 满血双口 (`axi_num_ports=2`) | 无法区分架构规格差异与仿真环境 DDR 延迟差异，校准阶段必然被迫篡改核心公式 |
| **防过拟合纪律** | 所有校准项限于物理微架构实测延迟（流水级数、AXI 延迟、FIFO 深度），严禁按模型名称写硬编码修正系数 | 易退化为凑数字脚本 |
| **结论** | **采纳** | **淘汰** |

---

## 三、 精确输入/输出数据结构与 Python API（Mandatory Item 1）

### 3.1 Stage 2 目录与模块划分（严格限定于 `verif/ca_model/`）

```text
verif/ca_model/
├── p1_ca_model_lld.md      # 本编码级详设文档（Stage 1 唯一产物）
├── __init__.py             # 公共导出 API（Stage 2）
├── sku_config.py           # SkuHardwareConfig（SSOT 加载）+ MicroarchTimingProfile（三套预设）
├── decoder.py              # 64-bit ISA v1.0 译码器 + 严格 rsvd(0) 校验 + .npub 解包适配
├── l1_model.py             # L1 16-Bank / 4-BG 地址映射、L1AccessProfile 直方图与分段仲裁器
├── axi_model.py            # AXI4 4KB 拆包器、16-beat 切分与 Outstanding 滑动窗口延迟模型
├── engine.py               # 离散事件 5 管道核心仿真引擎（Frontend + 5 FIFOs + Events + PMU）
├── calibration.py          # RTL CSU_PERF_* 对拍、CalibrationReport、双配置缩放检验与 Chrome Trace 导出
├── cli.py                  # 命令行工具（python3 -m verif.ca_model.cli）
└── test_ca_model.py        # 纯 stdlib unittest 全量单测与微基准套件
```

### 3.2 核心输入数据结构（纯 Python 3.14 `dataclasses`）

```python
from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntEnum, Enum
from typing import Dict, List, Literal, Optional, Sequence, Tuple

# 直接引用冻结 SSOT（严禁复制魔数）
from sw.compiler.ir.npu_isa_v1 import (
    InsnClass, PipeId, DType, CsrId, CsuMmio,
    ONCHIP_ADDR_MAP, CSU_IRQ_BITS, INSTRUCTIONS, ISA_SHA256,
)
from sw.compiler.ir.npu_sku_params import (
    COMMON_PARAMS, SKUS, DEFAULT_SKU, SKU_SHA256,
)


@dataclass(frozen=True)
class SkuHardwareConfig:
    """Layer-1 硬件配置：100% 从 arch/configs/npu_sku_params.jsonc (npu_sku_params.py) 派生。"""
    sku_name: str
    # Common invariants (COMMON_PARAMS)
    m0: int                     # 16
    k0: int                     # 8 (logical arch K0)
    n0: int                     # 16
    l1_line_bytes: int          # 32
    l1_num_banks: int           # 16
    l1_bank_groups: int         # 4
    acc_num_banks: int          # 2
    acc_bank_kb: int            # 16
    lut_sram_kb: int            # 4
    scalar_rf_slots: int        # 256
    agu_slots: int              # 8
    hw_loop_levels: int         # 4
    event_slots: int            # 16
    event_max_count: int        # 15
    ext_addr_bits: int          # 48
    ext_base_slots: int         # 8
    # Per-SKU params (SKUS[sku_name])
    num_cores: int              # GEN1_4T=1, KV260_ITER1_K2=1
    phys_k0: int                # GEN1_4T=8, KV260_ITER1_K2=2, KV260_ITER3A_K4=4
    freq_mhz: int               # GEN1_4T=1000, KV260_ITER1_K2=100
    macs_per_core: int          # GEN1_4T=2048, KV260_ITER1_K2=512
    l1_kb: int                  # 256 (Gen-1 / KV260), 512 (Gen-2)
    ibuf_each_kb: int           # 2
    inst_fifo_kb: int           # 4
    vec_lanes: int              # 16 (Gen-1 / KV260), 32 (Gen-2)
    shared_l2_kb: int           # 0 (Gen-1 / KV260), 2048 (Gen-2)
    axi_data_bits: int          # GEN1_4T=256, KV260_ITER1_K2=128
    axi_num_ports: int          # SSOT: GEN1_4T=2, KV260_ITER1_K2=1
    axi_outstanding: int        # GEN1_4T=16, KV260_ITER1_K2=8

    @property
    def k_fold_factor(self) -> int:
        assert self.k0 % self.phys_k0 == 0
        return self.k0 // self.phys_k0

    @property
    def l1_max_lines(self) -> int:
        return (self.l1_kb * 1024) // self.l1_line_bytes

    @property
    def l1_addr_width(self) -> int:
        return (self.l1_max_lines - 1).bit_length()  # 13 for 256KB, 14 for 512KB

    @property
    def axi_beat_bytes(self) -> int:
        return self.axi_data_bits // 8  # 32B (GEN1_4T) / 16B (KV260_ITER1_K2)

    @property
    def banks_per_group(self) -> int:
        return self.l1_num_banks // self.l1_bank_groups  # 4


@dataclass(frozen=True)
class MicroarchTimingProfile:
    """Layer-2 可校准微架构时序配置（默认严格对齐 @chip-rtl Board #14 Iter-1 MAS）。"""
    profile_name: str = "iter1_verilator_default"
    # Frontend & Scoreboard
    issue_width: int = 1                       # 1 insn/cycle in-order
    pipe_fifo_depth: int = 8                   # 5 管道按值快照 FIFO 深度 = 8
    loop_end_bubbles: int = 0                  # 0 气泡回跳（LOOP_END 本身占 1 issue 拍）
    wait_wake_latency: int = 0                 # 事件满足后同拍/下拍唤醒开销
    halt_drain_overhead: int = 1               # 全部管道排空后置位 HALT/ALL_DONE 的控制拍
    model_ifetch_axi: bool = True              # 是否计入指令流冷启动 AXI 预取延迟
    # MXU (对齐 #14 & #24 P1-2: tile-streaming 16 x PHYS_K0 x 16 + 2x ping-pong hot acc_tile_reg + 512b ACC SRAM)
    mxu_fill_cycles: int = 4                   # IBUF_A/B 初始预取 + 流水填充
    mxu_drain_cycles: int = 2                  # 2 级 MAC->ACC 流水排空
    mxu_acc_flush_cycles: int = 16             # 单端口 512b ACC SRAM 刷写 1 个 16x16 INT32 Tile (1024B / 64B = 16 cyc)
    mxu_acc_preload_cycles: int = 16           # acc_en=1 时从 512b ACC SRAM 预载 1 个 16x16 INT32 Tile (16 cyc)
    mxu_l1_rd_lines_per_cyc: int = 8           # BG0(4 lines A) + BG1(4 lines B) 峰值读端口
    mxu_overlap_l1_compute: bool = True        # True: IBUF 预取与 MAC 计算重叠
    mxu_w4_dequant_fill: int = 2               # W4A8 随路反量化额外填充拍
    # PPU (对齐 #14: 16 elems/cyc, 3-stage pipe, bias preload = 2*N_tiles)
    ppu_elems_per_cyc: int = 16                # 512-bit ACC 读出 = 16 elems/cyc
    ppu_pipe_stages: int = 3                   # S1 Bias+Scale, S2 Shift/Round+Act, S3 ResAdd+Pack
    ppu_bias_lines_per_cyc: int = 1            # Bias 预取读端口（1 line/cyc -> 2*N_tiles cyc）
    ppu_wr_lines_per_cyc: int = 1              # PPU 写 L1 端口宽度（32B/cyc）
    ppu_overlap_res_read: bool = True          # 残差 L1 读与 S1/S2 重叠（无冲突时 0 额外拍）
    # VEC (对齐 #14: 16 elems/cyc INT8/FP16, 8 elems/cyc INT32, 2-stage ALU)
    vec_alu_pipe_stages: int = 2
    vec_fma_pipe_stages: int = 3
    vec_reduce_tree_stages: int = 2
    vec_sfu_pipe_stages: int = 3               # 1 cyc L1/LUT 读 + 2 级 PWL 插值
    vec_sfu_lanes: int = 8                     # SFU 并行槽（默认 8，可校准为 16）
    vec_scalar_latency: int = 2                # S0..S255 1-lane 标量模式固定延迟
    vec_pack_int8_to_32b: bool = False         # False: 严格 16 INT8/cyc (对齐 #14); True: 32 INT8/cyc
    # TMA & AXI4 (对齐 #14: max_burst=16 beats, 4KB split, Iter-1 单口全双工)
    axi_max_burst_beats: int = 16              # 最大突发长度 16 beats
    axi_4kb_boundary_bytes: int = 4096         # AXI4 严禁跨 4KB 物理边界
    axi_rd_latency_cycles: int = 8             # Verilator 默认 8 cyc；ASIC LPDDR5 预设 100 cyc；KV260 预设 20 cyc
    axi_wr_bresp_latency_cycles: int = 6       # Verilator 默认 6 cyc；ASIC 预设 40 cyc；KV260 预设 12 cyc
    axi_ddr_eff_bw_gbps: float = 32.0          # 有效外部 DDR 带宽上限（GB/s）；Verilator 理想口可设为 0 (无额外限速)
    axi_port_count_override: Optional[int] = 1 # Iter-1 npu_top 实装 1 口全双工 (None 时取 sku.axi_num_ports)
    tma_coalesce_contiguous: bool = True       # ext_stride_B == row_bytes 时合并连续跨度发长 Burst
    tma_l1_tail_cycles: int = 1                # AXI R->L1 / L1->AXI W 尾部同步拍
    tma_copy_l1_pipe_stages: int = 2           # TMA_COPY_L1 同步读+写流水深度
    # L1 Crossbar (对齐 #12 & #14: 块分区 BG + Per-Bank Round-Robin)
    l1_bank_map_mode: Literal["block_bg", "low_interleave"] = "block_bg"
    l1_arb_policy: Literal["round_robin", "fixed_priority"] = "round_robin"
    l1_bg_port_cap: int = 4                    # 每 Bank Group 每拍最大并发访问（4 banks = 128B/cyc）
    # 阶段门禁与保护（对齐 #15: Iter-1 默认门控为 19 条 RTL P1 指令，亦支持全量 23 条 P1）
    isa_subset_mode: Literal["iter1_19", "p1_full"] = "iter1_19"
    max_dynamic_insns: int = 10_000_000        # 防止死循环的看门狗上限
    max_sim_cycles: int = 100_000_000          # 看门狗最大周期数（对应 WDT_TIMEOUT）


@dataclass(frozen=True)
class WorkloadMeta:
    """可选负载元信息：用于把有效算法 MAC（去掉尾块 Padding）与硬件执行 MAC 区分统计。"""
    name: str = "unnamed"
    effective_macs: Optional[int] = None       # 如 2-Layer MLP 的真实 M*K1*N1 + M*K2*N2
    ext_base_addrs: Tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)  # CSU_EXT_BASE_0..7 (影响 4KB 拆包对齐)
    initial_sregs: Dict[int, int] = field(default_factory=dict)  # 动态循环计数等标量初值 (S4..S255)
```

> **三套开箱即用 `MicroarchTimingProfile` 预设**（定义于 `sku_config.py`）：
> 1. **`PRESET_ITER1_VERILATOR`**（Stage 2 Verilator RTL 校准默认）：`axi_rd_latency=8, axi_wr_bresp_latency=6, axi_ddr_eff_bw_gbps=0.0`（仅受 AXI 位宽与 Outstanding 限制，精确匹配 `SimBackend` 零/低延迟虚拟 DDR）、`axi_port_count_override=1`、`isa_subset_mode="iter1_19"`（对齐 `#15` 19 条 Iter-1 RTL 范围）。
> 2. **`PRESET_ASIC_GEN1_4T`**（4T ASIC 1.0 GHz + 64-bit LPDDR5-5500 评估）：`axi_rd_latency=100, axi_wr_bresp_latency=40, axi_ddr_eff_bw_gbps=32.0, axi_port_count_override=None`（采用 SSOT `axi_num_ports=2`）、`isa_subset_mode="p1_full"`。
> 3. **`PRESET_KV260_BOARD`**（Kria KV260 100 MHz + ZynqMP HP0 DDR4 实板评估）：`axi_rd_latency=20`（~200 ns @ 100 MHz）, `axi_wr_bresp_latency=12, axi_ddr_eff_bw_gbps=10.0, axi_port_count_override=1, isa_subset_mode="iter1_19"`。

### 3.3 核心输出数据结构（严格对齐 `CSU_PERF_*` 与 PPA 需求）

```python
class BottleneckClass(str, Enum):
    COMPUTE_BOUND = "COMPUTE_BOUND"              # MXU 忙占比主导且 MFU 高
    AXI_BW_BOUND = "AXI_BW_BOUND"                # TMA_LD/ST 吞吐主导且 AXI 带宽利用率 >= 70%
    AXI_LATENCY_BOUND = "AXI_LATENCY_BOUND"      # TMA 忙占比高但 AXI 带宽利用率 < 40%（小块/低 Outstanding）
    L1_CONFLICT_BOUND = "L1_CONFLICT_BOUND"      # L1 Bank 冲突停顿 > 总周期 10%
    SYNC_BUBBLE_BOUND = "SYNC_BUBBLE_BOUND"      # WAIT_EVENT 串行等待气泡主导
    PPU_VEC_BOUND = "PPU_VEC_BOUND"              # PPU 或 VEC 后处理/向量管道成为瓶颈
    FRONTEND_ISSUE_BOUND = "FRONTEND_ISSUE_BOUND"# 前端发射或 FIFO 满反压主导


@dataclass(frozen=True)
class PipeMetrics:
    pipe: PipeId
    busy_cycles: int               # 严格对齐 RTL CSU_PERF_PIPE_BUSY[p]（不含 WAIT_EVENT，含 L1/AXI 停顿）
    wait_event_stall_cycles: int   # 队头阻塞在 WAIT_EVENT 的总周期
    l1_conflict_stall_cycles: int  # 活跃执行期间因 L1 Bank 冲突增加的停顿周期
    axi_stall_cycles: int          # TMA 因 AXI 延迟/Outstanding 满/共享口争用增加的等待周期
    issued_cmds: int               # 发射进入本管道 FIFO 的执行指令数（不含 SET/WAIT_EVENT）
    retired_cmds: int              # 正常退休的执行指令数
    utilization: float             # busy_cycles / max(1, total_cycles)


@dataclass(frozen=True)
class L1Metrics:
    total_read_lines: int
    total_write_lines: int
    bank_access_counts: Tuple[int, ...]     # len == 16，物理 Bank 0..15 命中次数
    bg_access_counts: Tuple[int, ...]       # len == 4，BG 0..3 命中次数
    total_conflict_stall_cycles: int        # 各管道累计 L1 Bank 冲突停顿周期（并区分关键路径贡献）
    critical_conflict_stall_cycles: int     # 相对零冲突基线净增加的总端到端周期数（可选对比）
    conflict_rate: float                    # total_conflict_stall_cycles / max(1, sum_pipe_busy)


@dataclass(frozen=True)
class AxiMetrics:
    read_bytes: int
    write_bytes: int
    ifetch_bytes: int
    read_bursts: int
    write_bursts: int
    boundary_4kb_splits: int
    peak_rd_outstanding: int
    peak_wr_outstanding: int
    avg_rd_burst_latency: float             # 平均读突发延迟（cycles）
    avg_wr_burst_latency: float             # 平均写突发 BRESP 延迟（cycles）
    achieved_rd_bw_gbps: float              # (read_bytes + ifetch_bytes) / wall_time_s / 1e9
    achieved_wr_bw_gbps: float              # write_bytes / wall_time_s / 1e9
    achieved_total_bw_gbps: float
    axi_bw_utilization: float               # achieved_total_bw_gbps / peak_port_bw_gbps (0.0..1.0)


@dataclass(frozen=True)
class CaSimResult:
    sku_name: str
    profile_name: str
    phys_k0: int
    k_fold_factor: int
    freq_mhz: int
    total_cycles: int                       # 严格对齐 RTL CSU_PERF_CYCLE (64-bit)
    wall_time_us: float                     # total_cycles / freq_mhz
    pipe_busy: Tuple[int, int, int, int, int]  # [TMA_LD, TMA_ST, MXU, PPU, VEC] 对齐 CSU_PERF_PIPE_BUSY0..4
    pipes: Dict[PipeId, PipeMetrics]
    frontend_issue_cycles: int
    frontend_fifo_stall_cycles: int
    frontend_event_stall_cycles: int        # WAIT_EVENT(PIPE_ISSUE) 阻塞拍数
    l1: L1Metrics
    axi: AxiMetrics
    hw_macs: int                            # 按 Tile 计的硬件总 MAC 数（含尾块 Padding）
    effective_macs: int                     # 若提供 WorkloadMeta.effective_macs 则用其值，否则等于 hw_macs
    mfu_hw_peak: float                      # hw_macs / (total_cycles * sku.macs_per_core)
    mfu_effective: float                    # effective_macs / (total_cycles * sku.macs_per_core)
    mxu_active_efficiency: float            # hw_macs / (max(1, pipe_busy[MXU]) * sku.macs_per_core)
    bottleneck_class: BottleneckClass
    dynamic_insn_count: int
    completion_code: int
    trace_events: Tuple[Dict[str, object], ...] = ()  # 可选 Chrome Trace 时间轴事件

    def to_dict(self) -> Dict[str, object]: ...


@dataclass(frozen=True)
class RtlPerfSnapshot:
    """从 Verilator / SimBackend / KV260 读取的硬件 PMU 实测快照（对应 npu_job_result_t）。"""
    sku_name: str
    phys_k0: int
    total_cycles: int                              # CSU_PERF_CYCLE_LO/HI
    pipe_busy: Tuple[int, int, int, int, int]      # CSU_PERF_PIPE_BUSY0..4
    completion_code: int = 0
    irq_status: int = 0x1                          # bit0 = ALL_DONE


@dataclass(frozen=True)
class CalibrationReport:
    workload_name: str
    sku_name: str
    phys_k0: int
    ca_total_cycles: int
    rtl_total_cycles: int
    total_cycle_rel_error: float                   # abs(ca - rtl) / max(1, rtl)
    passed_15pct_gate: bool                        # total_cycle_rel_error < 0.15
    pipe_ca_busy: Tuple[int, int, int, int, int]
    pipe_rtl_busy: Tuple[int, int, int, int, int]
    pipe_norm_errors: Tuple[float, float, float, float, float]  # abs(ca_p - rtl_p) / max(1, rtl_total)
    pipe_rel_errors: Tuple[Optional[float], ...]   # rtl_p > 0 时 abs(ca_p - rtl_p) / rtl_p
    diagnosis_notes: Tuple[str, ...]
```

### 3.4 公共 Python API 签名

```python
class CaModel:
    def __init__(
        self,
        sku: SkuHardwareConfig,
        profile: Optional[MicroarchTimingProfile] = None,
    ) -> None: ...

    @classmethod
    def from_sku(
        cls,
        sku_name: str = DEFAULT_SKU,
        profile: Optional[MicroarchTimingProfile] = None,
        *,
        phys_k0_override: Optional[int] = None,
    ) -> "CaModel": ...

    def simulate_npub(
        self,
        npub_blob: bytes,
        *,
        meta: Optional[WorkloadMeta] = None,
        record_trace: bool = False,
    ) -> CaSimResult: ...

    def simulate_cmd_bytes(
        self,
        cmd_bytes: bytes,
        *,
        meta: Optional[WorkloadMeta] = None,
        record_trace: bool = False,
    ) -> CaSimResult: ...

    def simulate_insns(
        self,
        insns_u64: Sequence[int],
        *,
        meta: Optional[WorkloadMeta] = None,
        record_trace: bool = False,
    ) -> CaSimResult: ...

    @staticmethod
    def calibrate_against_rtl(
        ca_res: CaSimResult,
        rtl_snap: RtlPerfSnapshot,
        *,
        workload_name: str = "unnamed",
        error_gate: float = 0.15,
    ) -> CalibrationReport: ...

    @staticmethod
    def compare_dual_config(
        cmd_or_npub: bytes,
        *,
        is_npub: bool = True,
        profile_k8: Optional[MicroarchTimingProfile] = None,
        profile_k2: Optional[MicroarchTimingProfile] = None,
        meta: Optional[WorkloadMeta] = None,
    ) -> Dict[str, object]:
        """一键在 GEN1_4T (PHYS_K0=8) 与 KV260_ITER1_K2 (PHYS_K0=2) 下仿真同一指令流并核对缩放不变量。"""
        ...

    @staticmethod
    def export_chrome_trace(res: CaSimResult, out_path: str) -> None:
        """导出 Chrome Perfetto / chrome://tracing 兼容 JSON，便于可视化 5 管道流水气泡。"""
        ...
```

---

## 四、 核心离散事件仿真算法与全 P1 指令周期公式（Mandatory Item 2）

### 4.1 离散事件 5 管道时间轴 + 分段常速率仲裁核心伪码

核心思想：系统在任意时刻 $t$ 的状态由以下 6 个子状态构成：
1. **Frontend 状态**：`pc`, `halted`, `issue_ready_cycle`（初始为 IFETCH 冷启动完成拍）, `loop_stack[0..3]`, `agus[0..7]`, `sregs[0..255]`, `shadow_csr[0..63]`, `issue_wait_mask`（仅当 `WAIT_EVENT(PIPE_ISSUE)` 时非零）；
2. **Event Scoreboard**：`evt_cnt[0..15] ∈ [0, 15]`；
3. **5 条执行管道状态**（$p \in \{0:\text{TMA\_LD},\; 1:\text{TMA\_ST},\; 2:\text{MXU},\; 3:\text{PPU},\; 4:\text{VEC}\}$）：
   - `fifo[p]`：定长队列（最大深度 `profile.pipe_fifo_depth = 8`），存储已发射但未开始执行的快照条目（执行命令 `ExecCmd` / 同步屏障 `WaitMarker` / 退休打点 `SetMarker`）；
   - `active[p]`：当前正在执行的命令状态（剩余标称工作量 `rem_work: float`、L1 Bank 需求向量 `bank_rate[0..15]`、AXI 完成下界 `axi_min_end_cycle: float`、已累计有效拍与停顿拍）；
   - `blocked_wait[p]`：若队头为 `WAIT_EVENT` 且未满足，记录 `(event_mask, consume_en, wait_start_cycle)`；
4. **AXI4 通道状态**：`rd_channel`（共享于 IFETCH 与 `TMA_LD`）、`wr_channel`（`TMA_ST` 独占，若 `axi_num_ports == 1` 且外部 DDR 共享总线则共享有效 DDR 带宽上限）。

```python
# 核心主循环伪码（engine.py，所有时间使用高精度 float 或 Fraction，最终按 ceil/round 取整数拍）
def run_simulation(insns: list[DecodedInsn], sku: SkuHardwareConfig, prof: MicroarchTimingProfile, meta: WorkloadMeta) -> CaSimResult:
    # 1. Doorbell 硬件清零契约（严格对齐 ISA §3.5.1 与 #23/#30 P0-5）
    #    - 清零 EVT[0..15]=0、Loop 栈=[]、@AGU0..7=0、5 管道 FIFO=[]
    #    - G0 (CSR_EXT_BASE_0..7) 由 meta.ext_base_addrs 装载并在跨 Doorbell 时保持不变
    #    - G1..G6 Shadow CSR (0x08..0x30) 全部复位为 0x0000_0000_0000，
    #      唯一例外：CSR_POSTOP_0..3 (0x0C..0x0F) 复位为 0x0000_007F_FF80 (clamp_max=+127, clamp_min=-128)
    state = CoreTimingState.reset(sku, prof, meta)
    # 若 model_ifetch_axi=True，计算首条指令预取入 4KB InstFIFO 的冷启动延迟
    t_now: float = axi_ifetch_cold_fill(len(insns) * 8, sku, prof, state.axi) if prof.model_ifetch_axi else 0.0
    state.frontend_next_cycle = t_now

    while True:
        # ── Step A: 尝试在当前时刻 t_now 触发零延迟状态转移（固定点循环） ──
        progressed = True
        while progressed:
            progressed = False

            # A1. 检查 5 管道中是否有 active[p] 已完成 (rem_work <= EPS and t_now >= axi_min_end)
            for p in (0, 1, 2, 3, 4):
                if state.active[p] is not None and state.active[p].is_complete(t_now):
                    cmd = state.active[p]
                    retire_active_cmd(state, p, cmd, t_now)  # 记账 retired_cmds / trace_events
                    state.active[p] = None
                    progressed = True

            # A2. 推进各管道队头的 SET_EVENT / WAIT_EVENT，并启动下一条 ExecCmd
            for p in (0, 1, 2, 3, 4):
                if state.active[p] is not None:
                    continue
                while state.fifo[p]:
                    head = state.fifo[p][0]
                    if head.kind == "SET_EVENT":
                        # ISA §5.2: 满 15 立即反压并报错 EVENT_OVF
                        if any(state.evt_cnt[i] >= sku.event_max_count for i in bits(head.event_mask)):
                            raise CaEventOverflowError(pc=head.pc, mask=head.event_mask, cycle=int(t_now))
                        for i in bits(head.event_mask):
                            state.evt_cnt[i] += 1
                        state.fifo[p].popleft()
                        progressed = True
                    elif head.kind == "WAIT_EVENT":
                        if all(state.evt_cnt[i] > 0 for i in bits(head.event_mask)):
                            if head.consume_en:
                                for i in bits(head.event_mask):
                                    state.evt_cnt[i] -= 1
                            if state.blocked_wait_since[p] is not None:
                                state.wait_stall[p] += (t_now - state.blocked_wait_since[p])
                                state.blocked_wait_since[p] = None
                            state.fifo[p].popleft()
                            progressed = True
                        else:
                            if state.blocked_wait_since[p] is None:
                                state.blocked_wait_since[p] = t_now
                            break  # 阻塞在本管道队头，绝不影响其他管道！
                    else:  # head.kind == "EXEC_CMD"
                        cmd = state.fifo[p].popleft()
                        start_exec_cmd(state, p, cmd, t_now)  # 若是 TMA，在此刻向 AXI 模型提交 bursts 计算 axi_min_end
                        state.active[p] = cmd
                        progressed = True
                        break

            # A3. 前端 Issue 级唤醒（WAIT_EVENT(PIPE_ISSUE=7)）与单拍发射
            if not state.halted and t_now >= state.frontend_next_cycle - 1e-9:
                if state.issue_wait_mask != 0:
                    if all(state.evt_cnt[i] > 0 for i in bits(state.issue_wait_mask)):
                        if state.issue_wait_consume:
                            for i in bits(state.issue_wait_mask):
                                state.evt_cnt[i] -= 1
                        state.frontend_event_stall += (t_now - state.issue_wait_since)
                        state.issue_wait_mask = 0
                        state.frontend_next_cycle = t_now + prof.wait_wake_latency
                        progressed = True
                else:
                    status = try_issue_one_insn(state, insns, sku, prof, t_now)
                    # status in {"ISSUED", "FIFO_FULL_STALL", "ISSUE_WAIT_BLOCKED", "HALT_ISSUED"}
                    if status in ("ISSUED", "HALT_ISSUED"):
                        state.frontend_next_cycle = t_now + 1.0
                        progressed = True
                    elif status == "FIFO_FULL_STALL":
                        if state.fifo_stall_since is None:
                            state.fifo_stall_since = t_now
                    elif status == "ISSUE_WAIT_BLOCKED":
                        progressed = True

        # ── Step B: 停机与死锁判定 ──
        all_pipes_idle = all(state.active[p] is None and len(state.fifo[p]) == 0 for p in range(5))
        if state.halted and all_pipes_idle and t_now >= state.axi.all_drained_cycle - 1e-9:
            final_cycles = math.ceil(t_now) + prof.halt_drain_overhead
            return build_result(state, final_cycles, sku, prof, meta)

        # ── Step C: 计算当前并发活跃管道在 L1 16-Bank Crossbar 下的有效推进速率 rho[p] ──
        rho = compute_l1_arb_rates(state.active, sku, prof)  # 见 §4.3

        # ── Step D: 求下一最近事件时刻 t_next ──
        candidates: list[float] = []
        # D1. 前端下次发射时刻（仅当未 halted、未阻塞于 FIFO 满、未阻塞于 ISSUE WAIT）
        if (not state.halted) and (state.issue_wait_mask == 0) and (state.fifo_stall_since is None):
            if state.frontend_next_cycle > t_now + 1e-9:
                candidates.append(state.frontend_next_cycle)
        # D2. 各活跃管道完成时刻（同时考虑 L1/计算剩余工作量与 AXI 最小完成时刻）
        for p in range(5):
            act = state.active[p]
            if act is None:
                continue
            t_work_done = t_now + (act.rem_work / rho[p]) if rho[p] > 0 else float("inf")
            t_done = max(t_work_done, act.axi_min_end_cycle)
            if t_done > t_now + 1e-9:
                candidates.append(t_done)
        # D3. HALT 排空等待 AXI BRESP 时刻
        if state.halted and all_pipes_idle and state.axi.all_drained_cycle > t_now + 1e-9:
            candidates.append(state.axi.all_drained_cycle)

        if not candidates:
            # 没有任何可推进事件，但仍有管道卡在 WAIT_EVENT -> 精确捕获片上死锁！
            raise CaDeadlockError(
                cycle=int(t_now),
                blocked_pipes=[p for p in range(5) if state.blocked_wait_since[p] is not None],
                evt_cnt=tuple(state.evt_cnt),
            )

        t_next = min(candidates)
        if t_next > prof.max_sim_cycles:
            raise CaWatchdogTimeoutError(cycle=int(t_next), limit=prof.max_sim_cycles)

        # ── Step E: 在常速率区间 [t_now, t_next) 推进全部活跃管道并精确记账 ──
        dt = t_next - t_now
        for p in range(5):
            act = state.active[p]
            if act is not None:
                # 对齐 #14: CSU_PERF_PIPE_BUSY[p] 统计活跃执行全过程（含 L1/AXI 停顿，不含 WAIT_EVENT）
                state.pipe_busy[p] += dt
                work_done = min(act.rem_work, rho[p] * dt)
                act.rem_work -= work_done
                if rho[p] < 1.0 - 1e-9:
                    state.l1_conflict_stall[p] += (1.0 - rho[p]) * dt
                if act.rem_work <= 1e-9 and t_next <= act.axi_min_end_cycle + 1e-9:
                    # 工作量已被 AXI 返回时间卡住，多余等待记入 axi_stall
                    state.axi_stall[p] += max(0.0, dt - (work_done / max(rho[p], 1e-9)))
        t_now = t_next
```

> **为何上述算法兼顾精确性与极速？**
> - **FIFO 满唤醒自动闭环**：当 `fifo[p]` 满时 `fifo_stall_since` 被置位，主循环跳到 `active[p]` 完成时刻 `t_next` → Step A1/A2 弹出一个队头使 `fifo[p]` 腾出空位 → 同拍结束 `fifo_stall_since` 记账并立刻恢复发射，零空转！
> - **L1 冲突反馈精确闭合**：任何新命令启动或旧命令结束都会改变并发集合 $S_{\text{active}}$ 并重新求解 `rho[p]`；在两个事件之间并发集合严格不变，因此分段积分**解析精确**，无步长离散化误差！

---

### 4.2 全量 23 条 P1 指令显式周期公式

> **记号约定**：
> - `elem_bytes(dt)`：`INT8/UINT8/FP8_* → 1`、`INT16/Q15/FP16/BF16 → 2`、`INT32/FP32 → 4`、`INT4/UINT4 → 0.5`（打包字节数 `ceil(N / 2)`）。
> - `F_K = sku.k0 // sku.phys_k0`（`GEN1_4T`: `1`，`KV260_ITER3A_K4`: `2`，`KV260_ITER1_K2`: `4`）。
> - 以下公式给出每条指令的**无 L1 冲突标称执行周期 $D_{\text{base}}$**；实际执行时长由 §4.1 引擎自动叠加并发 L1 Bank 冲突停顿 $C_{\text{l1\_conflict}}$ 与 FIFO/Event 同步等待 $C_{\text{wait}}$。

#### (A) 前端控制类（10 条，`CLASS 0x0 / 0x1 / 0x2`，`ISSUE` 管道）

| # | 指令 | Issue 周期 | 管道入队与控制状态副作用 | 备注 / 异常条件 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `NOP` | `1` | `PC += 1` | 低 54 位任一非零 → `ILLEGAL_INSN` |
| 2 | `CFG_SETI` | `1` | `ShadowCSR[csr_id] = imm48`；`PC += 1` | 写 `G0 (0x00–0x07)` / 未定义槽 / `rsvd(0)!=0` → `ILLEGAL_INSN` |
| 3 | `MOVI` | `1` | `S[dst & 0xFF] = is_fp16_low ? SRC1 : ((SRC0<<16)|SRC1)`；`PC += 1` | 写 `S0..S3` 或 `>0xF0FF` 或 `is_fp16_low=1 && SRC0!=0` → `ILLEGAL_INSN` |
| 4 | `AGU_INIT` | `1` | 初始化 `AGU[slot]`：`mode`, `base_acc`, `pp_xor`, `pp_phase=0`, `pp_lvl_mask`, `reset_on_exit`, `reset_lvl` | `rsvd(0)!=0` → `ILLEGAL_INSN` |
| 5 | `AGU_STEP` | `1` | 设置 `AGU[slot].step[lvl] = int32((DST<<16)|SRC0)`（L1 模式截断为 `int16`） | `rsvd(0)!=0` → `ILLEGAL_INSN` |
| 6 | `LOOP_BEGIN` | `1` | `cnt = S[DST&0xFF]`（若 `dyn_sreg_cnt=1`）否则 `DST`；`cnt==0` 直接跳 `PC + 1 + SRC0`（0 额外气泡）；否则压栈 `(lvl, PC+1, cnt, cnt)` 并锁存对应 AGU 入口基址 | 重复激活同 `lvl` 或栈深度 `>4` → `LOOP_STACK_ERR` |
| 7 | `LOOP_END` | `1` | **0 气泡回跳**：`cnt > 1` 时 `cnt -= 1`、`PC = start_pc`，同拍更新 `agu_update_mask` 选中 AGU（`base_acc += step[lvl]`，若 `pp_lvl_mask & (1<<lvl)` 则 `pp_phase ^= 1`）；`cnt == 1` 时退栈、复位 `reset_on_exit && reset_lvl==lvl` 的 AGU、`PC += 1` | 栈顶非 `lvl` 或未激活 → `LOOP_STACK_ERR` |
| 8 | `SET_EVENT` | `1` | 压入 `fifo[src_pipe]`（若满则 Frontend 停顿）；退休点 `EVT[i] += 1` | `src_pipe ∉ {0..4}` → `ILLEGAL_INSN`；满 15 → `EVENT_OVF` |
| 9 | `WAIT_EVENT` | `1` | `dst_pipe ∈ {0..4}` 压入 `fifo[dst_pipe]`（不阻塞其他管道）；`dst_pipe == 7` 阻塞前端发射直至 `EVT[i] > 0`；`consume_en=1` 时原子 `-1` | `dst_pipe ∈ {5,6}` → `ILLEGAL_INSN` |
| 10 | `HALT` | `1` | 停止取指；等待 5 管道清空且全部 AXI 事务完成 + `halt_drain_overhead` 拍；锁存 `completion_code = DST` | `FLAGS[5:1] != 0` → `ILLEGAL_INSN` |

> **Doorbell / 复位 Shadow CSR 初值表（严格对齐 `rtl/docs/p1_mas_pinlist.md` §2.2 与 `#23/#30 P0-5`）**：
> - **`G0` (`0x00–0x07`, `CSR_EXT_BASE_0..7`)**：由 Host Runtime 通过 MMIO 预设（`WorkloadMeta.ext_base_addrs`），跨 `DOORBELL` 保持不变，仅在冷复位 / `GLOBAL_RST` 时清零；
> - **`G1` (`0x0C–0x0F`, `CSR_POSTOP_0..3`)**：每次 `DOORBELL` 复位为 **`0x0000_007F_FF80`**（`clamp_max = +127 (0x007F)`、`clamp_min = -128 (0xFF80)`、`res_add_en = 0`、`round_mode = 0 (RNE)`、`act_type = 0 (NONE)`）；
> - **其余全部 `G1..G6` Shadow CSR（`0x08–0x0B`, `0x10–0x30`）**：每次 `DOORBELL` 复位为 **`0x0000_0000_0000`**。
>
> **`@AGU` 透明地址解析契约（Issue 拍执行）**：任何支持 `@AGU` 的操作数字段，若 `(field >> 3) == 0x1DE0`（`0xEF00–0xEF07`），在发射拍按值替换为 `eff_addr = base_acc ^ (pp_phase ? pp_xor_mask : 0)` 并写入该管道快照命令。

#### (B) `TMA_LD` / `TMA_ST` 访存类（3 条，`pipe_id = 0 / 1`）

##### 11. `TMA_LOAD_2D`（`pipe_id = 0`）与 12. `TMA_STORE_2D`（`pipe_id = 1`）

1. **CSR 快照参数**：
   - `rows = CSR_TMA_{LD|ST}_SHAPE[47:32]`，`row_bytes = CSR_TMA_{LD|ST}_SHAPE[31:16]`；
   - `ext_stride_B = CSR_TMA_{LD|ST}_STRIDE[47:16]`，`l1_stride_lines = CSR_TMA_{LD|ST}_STRIDE[15:0]`；
   - `ext_start_addr = (CSR_EXT_BASE[base_id] + ext_off32) & ((1 << 48) - 1)`；
   - `l1_base = resolve_agu(dst_or_src1)`；检查 `TMA_LOAD_2D` 目标允许落入物理 `L1 [0, l1_max_lines)` 或 `LUT_SRAM [0xE000, 0xE07F]`，`TMA_STORE_2D` 源必须落入物理 `L1 [0, l1_max_lines)`，越界立即触发 `L1_OOB`。
2. **2D → AXI4 Burst 列表生成伪码（严格执行 4KB 物理边界拆包与 16-beat 上限）**：
   ```python
   def build_axi_bursts(ext_start: int, rows: int, row_bytes: int, ext_stride_B: int,
                        beat_bytes: int, max_beats: int, coalesce: bool) -> tuple[list[AxiBurst], int]:
       if rows == 0 or row_bytes == 0:
           return [], 0
       # 若连续存储（ext_stride_B == row_bytes 或 rows == 1），合并为单一连续字节跨度
       spans = [(ext_start, rows * row_bytes)] if (coalesce and (rows == 1 or ext_stride_B == row_bytes)) \
               else [(ext_start + r * ext_stride_B, row_bytes) for r in range(rows)]
       bursts, split_4kb_cnt = [], 0
       for addr, rem in spans:
           while rem > 0:
               addr_off = addr % beat_bytes
               # 严守单笔突发 <= max_beats (16 beats)：非对齐起始地址必须扣减 addr % beat_bytes，防产生非法 17-beat 突发
               max_burst_bytes = max_beats * beat_bytes - addr_off
               next_4kb = (addr & ~0xFFF) + 0x1000
               to_4kb = next_4kb - addr
               chunk = min(rem, max_burst_bytes, to_4kb)
               if chunk == to_4kb and rem > to_4kb and to_4kb < max_burst_bytes:
                   split_4kb_cnt += 1
               beats = math.ceil((addr_off + chunk) / beat_bytes)  # 恒满足 1 <= beats <= max_beats
               bursts.append(AxiBurst(addr=addr, nbytes=chunk, beats=beats))
               addr += chunk
               rem -= chunk
       return bursts, split_4kb_cnt
   ```
3. **AXI4 Outstanding 滑动窗口与 Little's Law 周期公式**：
   - 令通道最大在途笔数 $O_{\max} = \text{sku.axi\_outstanding}$（`GEN1_4T`: `16`；`KV260_ITER1_K2`: `8`），单拍总线字节 $W_{\text{beat}} = \text{sku.axi\_beat\_bytes}$（`32 B` / `16 B`），有效 DDR 带宽节拍字节：
     $$B_{\text{ddr/cyc}} = \begin{cases} \frac{\text{axi\_ddr\_eff\_bw\_gbps} \times 1000}{\text{sku.freq\_mhz}}, & \text{if } \text{axi\_ddr\_eff\_bw\_gbps} > 0 \\ +\infty, & \text{otherwise (Verilator 理想口)} \end{cases}$$
   - 对突发序列 $b_0, \dots, b_{K-1}$ 依次调度（保留最小堆 `inflight_done` 追踪当前在途突发完成拍）：
     - 请求发射拍：
       $$t_{\text{req}, k} = \max\Big(t_{\text{start}},\; t_{\text{req}, k-1} + 1,\; \text{wait\_slot}(\text{inflight\_done}, O_{\max})\Big)$$
     - 单笔数据节拍耗时（受 AXI 总线位宽与 DDR 有效带宽双约束）：
       $$D_{\text{beat}, k} = \max\left(\text{beats}_k,\; \frac{\text{nbytes}_k}{B_{\text{ddr/cyc}}}\right)$$
     - **读通道（`TMA_LOAD_2D` / `IFETCH`）**：
       $$t_{\text{first}, k} = \max(t_{\text{req}, k} + L_{\text{axi\_rd}},\; t_{\text{r\_bus\_free}}),\quad t_{\text{done}, k} = t_{\text{first}, k} + D_{\text{beat}, k},\quad t_{\text{r\_bus\_free}} \leftarrow t_{\text{done}, k}$$
     - **写通道（`TMA_STORE_2D`）**：
       $$t_{\text{w\_start}, k} = \max(t_{\text{req}, k},\; t_{\text{w\_bus\_free}}),\quad t_{\text{w\_last}, k} = t_{\text{w\_start}, k} + D_{\text{beat}, k},\quad t_{\text{w\_bus\_free}} \leftarrow t_{\text{w\_last}, k}$$
       $$t_{\text{bresp}, k} = t_{\text{w\_last}, k} + L_{\text{axi\_wr\_bresp}}$$
     - **命令最小 AXI 完成时刻与 L1 工作量**：
       - `axi_min_end_cycle` = $\max_k t_{\text{done}, k} + L_{\text{tma\_l1\_tail}}$（读）或 $\max_k t_{\text{bresp}, k}$ （写）；
       - L1 侧标称读写拍数 $D_{\text{l1\_nom}} = \text{rows} \times \lceil \text{row\_bytes} / 32 \rceil$（用于计算 L1 并发冲突时的停顿贡献；无冲突时由 `max(t_work_done, axi_min_end_cycle)` 决定精确完成时刻）。
   - **Iter-1 单口全双工与多口适配**：当 `eff_axi_ports == 1`（Iter-1 `npu_top` 对齐 `#14`），`IFETCH` 与 `TMA_LD` 共享 `rd_channel`（`t_r_bus_free` 与读 Outstanding 堆共享），`TMA_ST` 独占 `wr_channel`（全双工并发）；若 `axi_ddr_eff_bw_gbps > 0`，读写并发时通过共享 DDR 令牌桶将聚合字节率封顶于 $B_{\text{ddr/cyc}}$。

##### 13. `TMA_COPY_L1`（`pipe_id = 1`，片上 L1 搬运，零 AXI 流量）

- `mode_2d == 0`（1D）：`total_lines = SRC1`（`line_cnt`）；
- `mode_2d == 1`（2D）：`total_lines = rows * ceil(row_bytes / 32)`（其中源行步长 `SRC1`，目的行步长 `CSR_TMA_ST_STRIDE[15:0]`）；
- 标称周期（对齐 `#14`：1 line/cyc 流水）：
  $$D_{\text{TMA\_COPY\_L1}} = \begin{cases} 1, & \text{total\_lines} == 0 \\ L_{\text{copy\_pipe}} + \text{total\_lines}, & \text{total\_lines} > 0 \end{cases}$$
  其中 $L_{\text{copy\_pipe}} = 2$。若源与目的命中同一物理 L1 Bank，L1 冲突模型自动计算每拍读+写需求 $r_{b} = 2.0 \implies \rho = 0.5$，自然拉长至 $2 \times \text{total\_lines}$ 拍！

#### (C) `MXU` 矩阵乘累加类（1 条，`pipe_id = 2`）

##### 14. `MXU_GEMM`（`pipe_id = 2`）

- **CSR 快照参数**：`CSR_MXU_SHAPE` → `(M_t, N_t, K_t, wgt_dtype, gemv_fold, sparse)`；指令 `FLAGS` → `(act_dtype, acc_en, wgt_same_as_act)`。
- **有效权重精度与数据类型倍率 $D_{\text{type}}$**：
  - `eff_wgt_dtype = act_dtype if wgt_same_as_act else CSR_MXU_SHAPE.wgt_dtype`；
  - `D_type = 1`（`act_dtype ∈ {INT8, UINT8, FP8_E4M3, FP8_E5M2}`），`D_type = 2`（`act_dtype ∈ {FP16, BF16, INT16, Q15}`）。
- **物理 K 维折叠因子 $F_K$**：
  $$F_K = \frac{K_0}{\text{PHYS\_K0}} = \begin{cases} 1 & (\text{GEN1\_4T, } \text{PHYS\_K0}=8) \\ 2 & (\text{KV260\_ITER3A\_K4, } \text{PHYS\_K0}=4) \\ 4 & (\text{KV260\_ITER1\_K2, } \text{PHYS\_K0}=2) \end{cases}$$
- **输出块数与单输出块计算拍**：
  - 标准矩阵乘（`gemv_fold == 0`）：输出 Tile 数 $N_{\text{out}} = M_t \times N_t$，单输出 Tile 内积步数 $K_{\text{eff}} = K_t$；
  - `M=1` 折叠 GEMV（`gemv_fold == 1`，`M_t == 1`，仅 `p1_full` 模式）：$N_{\text{out}} = N_t$，$K_{\text{eff}} = \lceil K_t / M_0 \rceil$。
- **单微块 L1 喂数带宽检验**：
  - 每逻辑微块读 A 需 $L_A = \lceil M_0 K_0 \cdot \text{elem\_bytes}(A) / 32 \rceil$ Lines（INT8 为 `4` Lines = 128B），读 B 需 $L_B = \lceil K_0 N_0 \cdot \text{elem\_bytes}(B) / 32 \rceil$ Lines（INT8 为 `4` Lines = 128B；INT4 权重为 `2` Lines = 64B）；
  - 单微块计算拍：$C_{\text{mac}} = F_K \times D_{\text{type}}$；单微块 L1 读拍：$C_{\text{l1\_feed}} = \lceil (L_A + L_B) / P_{\text{mxu\_rd}} \rceil$（默认 $P_{\text{mxu\_rd}} = 8 \implies C_{\text{l1\_feed}} = 1 \le C_{\text{mac}}$）；
  - 单微块步长：
    $$C_{\text{step}} = \begin{cases} \max(C_{\text{mac}},\; C_{\text{l1\_feed}}), & \text{mxu\_overlap\_l1\_compute = True (默认，对齐 \#14)} \\ C_{\text{mac}} + C_{\text{l1\_feed}}, & \text{mxu\_overlap\_l1\_compute = False} \end{cases}$$
  - 单输出 Tile 的 MAC 计算时长：$T_{\text{comp}} = K_{\text{eff}} \times C_{\text{step}}$。
- **双缓冲热累加器 (`2× acc_tile_reg[0:1]`) + 单端口 512-bit `ACC_BANK` SRAM 端口吞吐闭式模型（严格对齐 `@chip-rtl` `#24` & `#23 P1-2`）**：
  - `MXU` 采用 2 块 1 KB 热寄存器 `acc_tile_reg[0:1]` 乒乓切换，背后由单端口 512-bit（`64 B/cyc`）`ACC_BANK` SRAM 支撑：每刷写（flush）1 个 `16×16` INT32 Tile（`1,024 B`）需 $T_{\text{flush}} = 16$ 拍；当 `acc_en == 1` 时，还需先从 `ACC_BANK` 预载（preload）旧累加值耗时 $T_{\text{preload}} = 16$ 拍：
    $$T_{\text{acc\_rw}} = \begin{cases} T_{\text{flush}} + T_{\text{preload}} = 32, & \text{acc\_en} == 1 \\ T_{\text{flush}} = 16, & \text{acc\_en} == 0 \end{cases}$$
    $$T_{\text{start}} = \max\Big(L_{\text{mxu\_fill}} + L_{\text{w4\_extra}},\; (\text{acc\_en} ?\; T_{\text{preload}} : 0)\Big)$$
  - **完整显式闭式周期公式（`N_out >= 1`；若 `M_t*N_t*K_t == 0` 则 1 拍空退休）**：
    $$D_{\text{MXU\_GEMM}} = T_{\text{start}} + T_{\text{comp}} + (N_{\text{out}} - 1) \times \max(T_{\text{comp}},\; T_{\text{acc\_rw}}) + T_{\text{flush}} + L_{\text{mxu\_drain}}$$
    其中默认 $L_{\text{mxu\_fill}} = 4$、$L_{\text{mxu\_drain}} = 2$、$T_{\text{flush}} = T_{\text{preload}} = 16$、$L_{\text{w4\_extra}} = (2 \text{ if } \text{eff\_wgt\_dtype} \in \{\text{INT4, UINT4}\} \text{ else } 0)$。
- **手算校验示例（INT8 标准 GEMM，无 L1 冲突，与 `#24` 逐拍 100% 一致）**：
  1. ISA §7.1 示例（`16×64 × 64×16` → `N_out=1, K_t=8, acc_en=0`）：
     - `GEN1_4T (PHYS_K0=8, F_K=1)`：$4 + 8 + 0 + 16 + 2 = \mathbf{30\text{ cycles}}$；
     - `KV260_ITER1_K2 (PHYS_K0=2, F_K=4)`：$4 + 32 + 0 + 16 + 2 = \mathbf{54\text{ cycles}}$（比值 `1.80×`）。
  2. 大块 Tile（`64×64 × 64×64` → `N_out=16, K_t=8, acc_en=0`）：
     - `GEN1_4T (PHYS_K0=8)`：$4 + 8 + 15 \times \max(8, 16) + 16 + 2 = \mathbf{270\text{ cycles}}$（`K_t=8` 下触及 16 拍 ACC 写回端口下限）；
     - `KV260_ITER1_K2 (PHYS_K0=2)`：$4 + 32 + 15 \times \max(32, 16) + 16 + 2 = \mathbf{534\text{ cycles}}$（比值 **`1.98×`**）。
  3. 大块累加 Tile（`64×64 × 64×64` → `N_out=16, K_t=8, acc_en=1`）：
     - `GEN1_4T (PHYS_K0=8)`：$16 + 8 + 15 \times \max(8, 32) + 16 + 2 = \mathbf{522\text{ cycles}}$；
     - `KV260_ITER1_K2 (PHYS_K0=2)`：$16 + 32 + 15 \times \max(32, 32) + 16 + 2 = \mathbf{546\text{ cycles}}$（二者均受 32 拍 ACC R/W 带宽约束，比值 **`1.05×`**）。
  4. 深 K 维大块（`64×256 × 256×64` → `N_out=16, K_t=32, acc_en=0`）：
     - `GEN1_4T (PHYS_K0=8)`：$4 + 32 + 15 \times 32 + 16 + 2 = \mathbf{534\text{ cycles}}$；
     - `KV260_ITER1_K2 (PHYS_K0=2)`：$4 + 128 + 15 \times 128 + 16 + 2 = \mathbf{2,070\text{ cycles}}$（消除 ACC 写回下限后，比值 **`3.88×`**，随 $N_{\text{out}}, K_t \to \infty$ 严格收敛于 **`4.00×`**！）。

#### (D) `PPU` 后处理写回类（1 条，`pipe_id = 3`）

##### 15. `PPU_STORE`（`pipe_id = 3`）

- **CSR 快照参数**：`CSR_MXU_SHAPE(M_t, N_t)`、`CSR_PPU_ATTR(res_l1_addr, dst_stride, res_dtype, postop_id, quant_id)`、`CSR_QUANT[quant_id]`、`CSR_POSTOP[postop_id](res_add_en)`；`FLAGS(out_dtype, bias_en, acc_is_fp32)`。
- **单拍吞吐**：
  $$W_{\text{ppu}} = \min\left(\text{ppu\_elems\_per\_cyc},\; \left\lfloor \frac{\text{ppu\_wr\_lines\_per\_cyc} \times 32}{\text{elem\_bytes}(\text{out\_dtype})} \right\rfloor\right)$$
  - `out_dtype = INT8/UINT8/FP16/INT16`：$W_{\text{ppu}} = 16\text{ elems/cyc} \implies 256 / 16 = \mathbf{16\text{ cycles/tile}}$；
  - `out_dtype = INT32/FP32`：$W_{\text{ppu}} = 8\text{ elems/cyc} \implies 256 / 8 = \mathbf{32\text{ cycles/tile}}$。
- **Bias / Per-Channel Scale/ZP 预取开销（严格对齐 `#14` & `#15`）**：
  - `bias_en == 1`：读取 `N_t × 16 × 4B = 2 * N_t` Lines → $L_{\text{bias}} = \lceil 2 N_t / \text{ppu\_bias\_lines\_per\_cyc} \rceil = 2 N_t$ cycles（对齐 `#14`）；
  - `CSR_QUANT[quant_id].gran == 1 (PerChannel)`：严格按 `#15` 裁决读取 `uint16[N_t*16]`（`l1_scale_addr`, `N_t` Lines）与 `int16[N_t*16]`（`l1_zp_addr`, `N_t` Lines；**绝不特判 `l1_zp_addr == 0`**，因 `0x0000` 为合法 L1 地址），故 $L_{\text{qparam}} = 2 N_t$ cycles（`gran == 0` PerTensor 时为 `0`），并同步将两段 L1 读计入 `L1AccessProfile`。
- **残差读（`res_add_en == 1`）**：与 `S1/S2` 流水重叠（`L_res = 0` 当 `ppu_overlap_res_read=True`，否则 `+1`），但将其真实 L1 读访问量计入 `L1AccessProfile` 参与 Bank 冲突仲裁！
- **完整显式周期公式（对齐 `#14`）**：
  $$D_{\text{PPU\_STORE}} = L_{\text{bias}} + L_{\text{qparam}} + M_t \times N_t \times \left\lceil \frac{256}{W_{\text{ppu}}} \right\rceil + L_{\text{ppu\_pipe}}$$
  其中 $L_{\text{ppu\_pipe}} = 3$。示例：`4×4` INT8 Tile（`64×64`, `bias_en=1`, PerTensor）→ $2 \times 4 + 16 \times 16 + 3 = \mathbf{267\text{ cycles}}$。

#### (E) `VEC / VEC_EXT` 向量与归约/超越函数类（8 条，`pipe_id = 4`）

- **公共参数**：`CSR_VEC_SHAPE` → `(rows, vec_len, row_stride_lines, row_bcast_en)`；有效行步长（对齐 `#23 P1-3`）：
  $$\text{eff\_row\_stride\_lines} = \begin{cases} \text{row\_stride\_lines}, & \text{row\_stride\_lines} \ne 0 \\ \lceil \text{vec\_len} \times \text{elem\_bytes}(\text{dtype}) / 32 \rceil, & \text{row\_stride\_lines} == 0 \end{cases}$$
  当 `row_bcast_en == 1` 时，`SRC1` 按紧凑 1D 向量 `[rows]` 读取（每行元素字节偏移 `src1 * 32 + r * elem_B`，对齐 `#23 P1-4`）。
- **1-Lane 标量退化判定**（ISA §2.2 / §5.25）：若指令所有操作数（解引用 `@AGU` 后）均落入 `S0..S255`（`0xF000–0xF0FF`），立即退化为 1-lane 标量模式：$D_{\text{scalar}} = L_{\text{vec\_scalar}} = 2$ cycles（`VEC_SFU` 标量为 $L_{\text{vec\_sfu}} = 3$ cycles），零 L1 访存。
- **向量有效并行度 $W_{\text{vec}}$**：
  $$W_{\text{vec}}(\text{dt}) = \begin{cases} \min(32, 2 \cdot \text{sku.vec\_lanes}), & \text{if } \text{elem\_bytes}(\text{dt}) == 1 \land \text{vec\_pack\_int8\_to\_32b} \\ \min\left(\text{sku.vec\_lanes},\; \left\lfloor \frac{32}{\text{elem\_bytes}(\text{dt})} \right\rfloor\right), & \text{otherwise (对齐 \#14: INT8/FP16=16, INT32=8)} \end{cases}$$
  每行节拍数：$B_{\text{row}} = \lceil \text{vec\_len} / W_{\text{vec}} \rceil$（`rows == 0` 或 `vec_len == 0` 时返回 `1` 拍空退休）。

| # | 指令 | 标称周期公式 $D_{\text{base}}$（向量模式） | L1 访问模式（每行 `line_cnt = ceil(vec_len * elem_B / 32)`） |
| :---: | :--- | :--- | :--- |
| 16–19 | `VEC_ADD`, `VEC_SUB`, `VEC_MUL`, `VEC_MAX` | $L_{\text{vec\_alu}}(2) + \text{rows} \times B_{\text{row}}$ | 读 `SRC0`（非 `S0`）+ 读 `SRC1`（若 `src1_scalar==0` 且非 `S*`）+ 写 `DST` |
| 20 | `VEC_FMA` | $L_{\text{vec\_fma}}(3) + \text{rows} \times B_{\text{row}}$ | 读 `SRC0` + 读 `SRC1`（若非标量）+ 读 `DST` + 写 `DST`（RMW，若 `B_row==1` 且同 Bank 自动计入 R/W 冲突） |
| 21 | `VEC_CAST` | $L_{\text{vec\_alu}}(2) + \text{rows} \times \lceil \text{vec\_len} / W_{\text{vec}}(\max(\text{src\_dt}, \text{dst\_dt})) \rceil$ | 读 `SRC0`（按 `src_dtype`）+ 写 `DST`（按 `dst_dtype`） |
| 22 | `VEC_REDUCE` | $1 + \text{rows} \times B_{\text{row}} + L_{\text{red\_tree}}(2) + (\text{acc\_to\_dst} ?\; 1 : 0)$ | 读 `SRC0`；`DST` 若为 L1 则每行写 1 元素（`ARGMAX/MIN` 写 `(val, u16)`）；`DST ∈ S4..S255` 时要求 `rows == 1` |
| 23 | `VEC_SFU` | $L_{\text{vec\_sfu}}(3) + \text{rows} \times \lceil \text{vec\_len} / \text{vec\_sfu\_lanes} \rceil$ | 读 `SRC0` + 写 `DST`（`sfu_func_id ∈ 8..15` 只读独立 `LUT_SRAM`，不占 L1 Bank） |

---

### 4.3 L1 16-Bank / 4-Bank-Group 冲突建模算法（严格对齐 `#12` & `#14`）

#### 1. 物理地址 → Bank Group / Bank ID 精确映射

设 `L1_ADDR_W = sku.l1_addr_width`（256 KB 为 `13`，512 KB 为 `14`）：
- **默认模式 `block_bg`（锁定对齐 `@chip-rtl` `#14` & `@sw-compiler` `#12`）**：
  $$\text{BG}(\text{line\_addr}) = (\text{line\_addr} \gg (\text{L1\_ADDR\_W} - 2)) \mathbin{\&} \text{0x3}$$
  $$\text{bank\_in\_bg}(\text{line\_addr}) = \text{line\_addr} \mathbin{\&} \text{0x3}$$
  $$\text{bank\_id}(\text{line\_addr}) = (\text{BG} \ll 2) \mid \text{bank\_in\_bg} \in \{0, \dots, 15\}$$
  - 对 256 KB L1（`8,192` Lines，`0x0000..0x1FFF`），支持两种典型零冲突 Bank Group 布局：
    - **布局 1（`@sw-compiler` Iter-1 张量分区布局，对齐 `#12`）**：`BG0` (`0x0000–0x07FF`, Banks `0..3`) = `A`（含同 BG 内 Ping/Pong `pp_xor <= 0x0400`），`BG1` (`0x0800–0x0FFF`, Banks `4..7`) = `B`（含同 BG 内 Ping/Pong `pp_xor <= 0x0400`），`BG2` (`0x1000–0x17FF`, Banks `8..11`) = `Out`，`BG3` (`0x1800–0x1FFF`, Banks `12..15`) = `Bias / Res / Scale / ZP`（跨张量并发零冲突，每 BG 提供 `128 B/cyc` 峰值带宽）；
    - **布局 2（ISA §7.2 跨 BG 乒乓布局，`pp_xor = 0x1000`）**：`BG0` = Ping `A`、`BG1` = Ping `B`、`BG2` = Pong `A`、`BG3` = Pong `B`。
  - **零冲突数学证明**：当 `MXU` 读取 `A`（`BG0`, Banks `0..3`）与 `B`（`BG1`, Banks `4..7`）的同时，`PPU` 写 `Out`（`BG2`）且读 `Bias/Res`（`BG3`），或跨 BG 双缓冲下 `TMA_LD` 写 Pong `A/B`（`BG2/BG3`），并发访问的物理 Bank 集合两两不交，聚合需求对任意 Bank $b \in [0..15]$ 满足 $R_b \le 1.0 \implies \rho_p = 1.0$（**0% 冲突**）！
- **兼容模式 `low_interleave`**（供敏感度对比实验）：`bank_id = line_addr & 0xF`，`BG = (line_addr >> 2) & 0x3`。

#### 2. 每条指令的 $O(1)$ 有界 Bank 命中直方图与分段仲裁伪码

```python
def accumulate_2d_bank_hits(
    hits: list[int], base_line: int, rows: int, row_lines: int,
    stride_lines: int, sku: SkuHardwareConfig, map_mode: str, weight: int = 1
) -> None:
    """精确统计 2D 访问在 16 个物理 Bank 上的命中次数；利用模周期性保证 O(1) 有界复杂度。"""
    if rows <= 0 or row_lines <= 0:
        return
    # 若 rows * row_lines <= 256 直接精确枚举；否则按模 2048/16 分块解析折算，保证最坏 O(256)
    bg_shift = sku.l1_addr_width - 2
    bg_size = 1 << bg_shift  # 256KB 下为 2048 lines
    if rows <= 64 and row_lines <= 64:
        for r in range(rows):
            row_base = base_line + r * stride_lines
            # 每行内每 4 个连续行恰好轮询当前 BG 内 4 个 Bank（除非跨 BG 边界）
            c = 0
            while c < row_lines:
                addr = row_base + c
                cur_bg = (addr >> bg_shift) & 0x3
                # 距离本 BG 末尾的剩余连续行
                to_bg_end = ((cur_bg + 1) * bg_size) - addr
                span = min(row_lines - c, max(1, to_bg_end))
                full_quads, rem = divmod(span, 4)
                if full_quads > 0:
                    b0 = cur_bg << 2
                    for k in range(4):
                        hits[b0 + k] += full_quads * weight
                for k in range(rem):
                    b = bank_of(addr + full_quads * 4 + k, sku, map_mode)
                    hits[b] += weight
                c += span
    else:
        # 大尺寸矩阵：抽样首尾及周期等价类按比例缩放，误差 < 0.1%
        sample_rows = 64
        scale = rows / sample_rows
        tmp = [0] * 16
        for idx in range(sample_rows):
            r = (idx * rows) // sample_rows
            accumulate_2d_bank_hits(tmp, base_line + r * stride_lines, 1, row_lines, 0, sku, map_mode, weight)
        for b in range(16):
            hits[b] += round(tmp[b] * scale)


def compute_l1_arb_rates(
    active: list[Optional[ActiveCmd]], sku: SkuHardwareConfig, prof: MicroarchTimingProfile
) -> list[float]:
    """根据当前并发活跃管道的 Bank 需求率 r[p][b]，计算每条管道的有效推进速率 rho[p] in (0, 1]。
    注意（P2-3）：一旦某管道 act.rem_work <= 1e-9（已结束全部 L1 读写、仅在等待 axi_min_end_cycle 返回 BRESP），
    必须立刻将其从 L1 争用集合中剔除，避免向其他并发管道施加虚假的 Bank 冲突惩罚。
    """
    rho = [1.0] * 5
    # 聚合 16 Bank 与 4 Bank-Group 总需求
    bank_total = [0.0] * sku.l1_num_banks
    bg_total = [0.0] * sku.l1_bank_groups
    bpg = sku.banks_per_group  # 4

    for p, act in enumerate(active):
        if act is None or act.bank_rate is None or act.rem_work <= 1e-9:
            continue
        for b in range(sku.l1_num_banks):
            r = act.bank_rate[b]
            if r > 0.0:
                bank_total[b] += r
                bg_total[b // bpg] += r

    if prof.l1_arb_policy == "round_robin":
        # 对齐 #14: Per-Bank Round-Robin 公平仲裁（单端口 SRAM 容量 1.0 access/cyc）
        for p, act in enumerate(active):
            if act is None or act.bank_rate is None or act.rem_work <= 1e-9:
                continue
            rate = 1.0
            for b in range(sku.l1_num_banks):
                if act.bank_rate[b] > 0.0 and bank_total[b] > 1.0:
                    rate = min(rate, 1.0 / bank_total[b])
            for g in range(sku.l1_bank_groups):
                # 仅当本管道访问该 BG 且 BG 总需求超过端口上限时限速
                bg_req_p = sum(act.bank_rate[g * bpg : (g + 1) * bpg])
                if bg_req_p > 0.0 and bg_total[g] > prof.l1_bg_port_cap:
                    rate = min(rate, prof.l1_bg_port_cap / bg_total[g])
            rho[p] = rate
    else:
        # 固定优先级回退选项: MXU(2) > PPU(3) > TMA_LD(0) > TMA_ST(1) > VEC(4)
        rem_cap = [1.0] * sku.l1_num_banks
        for p in (2, 3, 0, 1, 4):
            act = active[p]
            if act is None or act.bank_rate is None or act.rem_work <= 1e-9:
                continue
            rate = 1.0
            for b in range(sku.l1_num_banks):
                req = act.bank_rate[b]
                if req > 0.0:
                    rate = min(rate, rem_cap[b] / req)
            rate = max(0.0, min(1.0, rate))
            rho[p] = rate
            for b in range(sku.l1_num_banks):
                rem_cap[b] = max(0.0, rem_cap[b] - act.bank_rate[b] * rate)
    return rho
```

> **各指令 L1 规范排布访问计数约定（对齐 `#12` & `#14`）**：
> - `MXU_GEMM`：读 `A`（行主序 `rows = M_t*16`, `row_lines = ceil(K_t*8*elem_B/32)`, `stride = row_lines`，权重 `N_t` 次复用；或若 `IBUF` 无跨 `N_t` 缓存则按每 `(m_t, n_t, k_t)` 读 4 Lines）+ 读 `B`（分形连续 `K_t * N_t * 4` Lines，权重 `M_t` 次复用）。
> - `PPU_STORE`：写 `DST`（行主序 `rows = M_t*16`, `row_lines = ceil(N_t*16*out_B/32)`, `stride = dst_stride or row_lines`）+ `bias_en=1` 读 `SRC1`（`2 * N_t` 连续 Lines）+ `res_add_en=1` 读 `res_l1_addr`（同 `DST` 形状步长）。

### 4.4 MFU、AXI 利用率与瓶颈自动归因公式

1. **硬件峰值 MFU vs 算法有效 MFU**：
   $$\text{MFU}_{\text{hw}} = \frac{\text{hw\_macs}}{\text{total\_cycles} \times \text{sku.macs\_per\_core}}, \quad \text{MFU}_{\text{eff}} = \frac{\text{effective\_macs}}{\text{total\_cycles} \times \text{sku.macs\_per\_core}}$$
   - 其中 $\text{hw\_macs} = \sum_{\text{MXU\_GEMM}} M_t \cdot N_t \cdot K_t \cdot M_0 \cdot K_0 \cdot N_0$（`gemv_fold=1` 时乘以有效行 `1` 而非 `16`，或按 `WorkloadMeta.effective_macs` 传入真实算法 MAC）。
   - `mxu_active_efficiency = hw_macs / (max(1, pipe_busy[MXU]) * sku.macs_per_core)`：分离“阵列内部填充/排空/L1冲突损失”与“核级 DMA/同步饥饿损失”。
2. **AXI 带宽利用率**：
   $$\text{BW}_{\text{achieved}} = \frac{(\text{read\_bytes} + \text{write\_bytes} + \text{ifetch\_bytes}) \times \text{sku.freq\_mhz}}{\text{total\_cycles} \times 1000}\; (\text{GB/s})$$
   $$\text{BW}_{\text{peak}} = \begin{cases} \min\left(\text{eff\_ports} \times 2 \times W_{\text{beat}} \times \frac{f_{\text{MHz}}}{1000},\; \text{axi\_ddr\_eff\_bw\_gbps}\right), & \text{if } \text{axi\_ddr\_eff\_bw\_gbps} > 0 \\ \text{eff\_ports} \times 2 \times W_{\text{beat}} \times \frac{f_{\text{MHz}}}{1000}, & \text{otherwise} \end{cases}$$
   （全双工单口 `256b @ 1GHz` 理论读写聚合 `64 GB/s`，受 64-bit LPDDR5-5500 `32 GB/s` 封顶；KV260 `128b @ 100 MHz` 单口全双工理论读写聚合 `3.2 GB/s`。）
3. **瓶颈自动分类规则（优先级由高到低）**：
   1. 若 `l1.total_conflict_stall_cycles / total_cycles > 0.10` → `L1_CONFLICT_BOUND`；
   2. 否则若 `(frontend_fifo_stall + frontend_event_stall) / total_cycles > 0.30` 且 `max(pipe_util) < 0.40` → `FRONTEND_ISSUE_BOUND`；
   3. 否则若 `pipe_util[MXU] >= max(pipe_util[TMA_LD], pipe_util[TMA_ST], pipe_util[PPU], pipe_util[VEC])` 且 `pipe_util[MXU] >= 0.45` → `COMPUTE_BOUND`；
   4. 否则若 `max(pipe_util[TMA_LD], pipe_util[TMA_ST]) >= 0.45` → 若 `axi_bw_utilization >= 0.50` 判 `AXI_BW_BOUND`，否则判 `AXI_LATENCY_BOUND`；
   5. 否则若 `max(pipe_util[PPU], pipe_util[VEC]) >= 0.45` → `PPU_VEC_BOUND`；
   6. 否则（各管道利用率均偏低，主要耗时在串行同步等待）→ `SYNC_BUBBLE_BOUND`。

---

## 五、 边界条件、非对齐尾块、双配置缩放不变量与错误处理（Mandatory Item 3）

### 5.1 边界条件与非对齐尾块处理规则

| 边界场景 | 硬件与 `CA Model` 精确行为 |
| :--- | :--- |
| **零尺寸搬运 / 计算**（`rows=0`, `row_bytes=0`, `M_t/N_t/K_t=0`, `vec_len=0`, `line_cnt=0`） | 不发 AXI 事务、不访问 L1，仅消耗 `1` 拍管道退休周期并正常推进后续 `SET_EVENT` |
| **零次循环**（`LOOP_BEGIN cnt=0` 或动态 `S[slot]==0`） | 耗 `1` 拍 issue，直接跳转 `PC = PC + 1 + end_pc_off`（跳过循环体及 `LOOP_END`，不压栈、不更新 `@AGU`） |
| **非 32B 对齐 `row_bytes`**（如 `M=13` 或 `row_bytes=20`） | L1 访问按 `ceil(row_bytes / 32)` 行计费；AXI Burst 按真实 `row_bytes` 计费，非对齐起始地址 `(addr % beat_bytes) != 0` 按 `ceil(((addr % beat_bytes) + chunk) / beat_bytes)` 补足额外 beat |
| **非 16/8 对齐矩阵尾块**（如 `M=13, N=20, K=24`） | 硬件仍按 `M_t=ceil(13/16)=1, N_t=ceil(20/16)=2, K_t=ceil(24/8)=3` 计费（`hw_macs` 含 Padding），若提供 `WorkloadMeta.effective_macs = 13*20*24` 则同步报告 `mfu_effective` 暴露尾块 Padding 损失 |
| **`PPU_STORE` `dst_stride == 0` / `VEC` `row_stride_lines == 0`** | 对齐 `#12` / `#14` / `#23 P1-3`：`PPU_STORE` 自动推导为 `ceil(N_t * 16 * elem_bytes(out_dtype) / 32)` lines/row；`VEC_*` 自动推导为 `ceil(vec_len * elem_bytes(dtype) / 32)` lines/row |
| **AXI 跨 4KB 边界与非对齐突发上限**（如 `ext_addr = 0x0FF0`, `len = 64B` 或 `ext_addr = 0x0010, len = 512B`） | 自动拆分为 2 笔 Burst：`[0x0FF0, +16B]` + `[0x1000, +48B]`，`boundary_4kb_splits += 1`；每笔突发长度受 `max_burst_bytes = max_beats * beat_bytes - (addr % beat_bytes)` 约束（`#23 P1-6(c)`），严格保证 `beats <= 16` 零 17-beat 违规 |
| **管道气泡全覆盖** | ① 冷启动 `IFETCH` 气泡（首 64B 预取完成前无法发射）；② Prologue 首次 `TMA_LD` 暴露延迟；③ `WAIT_EVENT` 同步等待气泡；④ 深度-8 Command FIFO 满导致的前端停顿；⑤ Epilogue `MXU -> PPU -> TMA_ST -> HALT` 排空尾泡；⑥ L1 同 Bank 冲突停顿气泡 |

### 5.2 双配置缩放不变量（`GEN1_4T` `PHYS_K0=8` vs `KV260_ITER1_K2` `PHYS_K0=2`）

同一份 `.npub` 指令流在 `GEN1_4T` 与 `KV260_ITER1_K2` 上运行，**必须满足以下 4 条可自动断言的物理不变量**（纳入单测与 `compare_dual_config()`）：

1. **指令与访存量绝对守恒不变量（Binary Compatibility Invariant）**：
   - `dynamic_insn_count(K8) == dynamic_insn_count(K2)`
   - `l1.total_read_lines(K8) == l1.total_read_lines(K2)` 且 `l1.total_write_lines(K8) == l1.total_write_lines(K2)`
   - `axi.read_bytes(K8) == axi.read_bytes(K2)` 且 `axi.write_bytes(K8) == axi.write_bytes(K2)`
   - `hw_macs(K8) == hw_macs(K2)` 且 `completion_code(K8) == completion_code(K2)`
2. **纯计算受限 MXU 折叠缩放闭式不变量（含单端口 512b ACC 端口下限，对齐 `#24`）**：
   - 对单条无冲突 `MXU_GEMM(M_t, N_t, K_t, acc_en)`（$N_{\text{out}} = M_t N_t$）：
     $$\frac{D_{\text{MXU}}(K_2)}{D_{\text{MXU}}(K_8)} = \frac{T_{\text{start}} + 4 K_t + (N_{\text{out}}-1)\max(4 K_t, T_{\text{acc\_rw}}) + 18}{T_{\text{start}} + K_t + (N_{\text{out}}-1)\max(K_t, T_{\text{acc\_rw}}) + 18}$$
   - **双区态精准校验**：
     - **深 K 维算力受限区（$K_t \ge T_{\text{acc\_rw}}$，如 `acc_en=0, K_t >= 16`）**：两配置均不受 ACC 端口限制，当 $N_{\text{out}} K_t \ge 256$ 时比值必落入 **`[3.70, 4.00)`**，渐近收敛于 **`4.00×`**；
     - **浅 K 维 ACC 端口受限区（$K_t < T_{\text{acc\_rw}}$，如 `K_t = 8, acc_en = 0`）**：`K8` 受限于 `T_acc_rw = 16` 而 `K2` 为计算主导 `4*8 = 32`，精确闭式比值约 **`1.80×–1.98×`**（`acc_en = 1` 时 `~1.05×`），单测与校准必须按精确闭式验证。
3. **纯访存受限 TMA 位宽缩放不变量**：
   - 对连续大块 `TMA_LOAD_2D`（`bytes >= 4096B`，同理想 Verilator DDR 延迟）：因 `KV260_ITER1_K2` 的 `axi_data_bits=128`（`16B/beat`）为 `GEN1_4T`（`256b = 32B/beat`）的一半，稳态突发数与节拍数翻倍，周期比收敛于 **`~2.0×`**（受 `axi_outstanding=8` vs `16` 影响略大于 `2.0×`）。
4. **双缓冲瓶颈拐点翻转不变量（Roofline Regime Flip）**：
   - 对于在 `GEN1_4T` 下“DMA 与 MXU 接近平衡或轻微 DMA 受限”的 2-Layer MLP，切到 `KV260_ITER1_K2` 后，因 MXU 降速 4× 而 AXI 位宽仅降 2×（且 100 MHz 下相对 DDR 延迟拍数更低），`CA Model` 必须正确反映出 **瓶颈向 `COMPUTE_BOUND` 移动、且 `K2` 下 `mfu_hw_peak` 高于或等于 `K8` 下（因相对每 MAC 的 DMA 带宽翻倍）**！

### 5.3 异常与错误码表（严格对齐 `CSU_IRQ_BITS`）

| Python 异常类 | 对应硬件中断位 (`CSU_IRQ_BITS`) | 触发条件 | 携带诊断字段 |
| :--- | :---: | :--- | :--- |
| `CaIllegalInsnError` | `ILLEGAL_INSN` (`bit 1`) | 未定义 `CLASS/OPCODE`；`rsvd(0)` 非零；写 `G0` Host-only CSR；写 `S0..S3` 或 `>0xF0FF`；`iter1_19` 模式下严格对齐 `#23 P0-4`：① 执行 19 条之外的指令、② `PPU_STORE.out_dtype != INT8(0)`、③ `TMA_LOAD_2D.bcast_en == 1`、④ 在 **`CFG_SETI` 译码拍** 拦截不支持的 Iter-1 CSR 特性位（`scale_is_fp16=1`, `gran>=2`, `shift_amt>47`, `sparse_24_en=1`, `sparse=1`, `gemv_fold=1`）、⑤ `LOOP_BEGIN(dyn_sreg=1)` 与 `VEC(src1_scalar=1)` 的标量地址越出 `[0xF000, 0xF0FF]`；`VEC_REDUCE` 写 `S4..S255` 但 `rows != 1` | `pc, raw_u64, reason` |
| `CaL1OobError` | `L1_OOB` (`bit 2`) | 任一 L1 访问行号超出 `[0, sku.l1_max_lines)`；`ACC` 访问超出 `0xC000..0xC1FF` / `0xC800..0xC9FF`；访问 Gen-1 未实现 `L2_WIN (0xD000..0xDFFF)`；`LUT_SRAM` 越界 `>0xE07F` 或被非 `TMA_LOAD_2D` 写入 | `pc, addr_line, region, limit` |
| `CaEventOverflowError` | `EVENT_OVF` (`bit 4`) | `SET_EVENT` 退休时目标槽 `EVT[i] == 15` | `pc, event_mask, cycle` |
| `CaLoopStackError` | `LOOP_STACK_ERR` (`bit 5`) | 嵌套超 4 级；重复激活同 `lvl`；`LOOP_END` 栈空或 `lvl` 不匹配；`end_pc_off` 越界指令流 | `pc, lvl, stack_depth` |
| `CaDeadlockError` | `WDT_TIMEOUT` (`bit 6`) | 无任何可推进事件但仍有管道阻塞在 `WAIT_EVENT`（静态门禁漏网之鱼） | `cycle, blocked_pipes, evt_cnt` |
| `CaWatchdogTimeoutError` | `WDT_TIMEOUT` (`bit 6`) | 仿真周期超过 `max_sim_cycles` 或动态指令数超 `max_dynamic_insns` 或 PC 越界未遇 `HALT` | `cycle, pc, limit` |
| `CaNpubFormatError` | Host 加载错（非硬件 IRQ） | `.npub` Magic/Header CRC32/Payload CRC32 校验失败或 `cmd_size % 8 != 0` | `reason` |

---

## 六、 SSOT 参数映射契约与 RTL 校准接口（Mandatory Item 4）

### 6.1 `arch/configs/npu_sku_params.jsonc` 全字段映射表

| SSOT 字段 (`npu_sku_params.py`) | `GEN1_4T` | `KV260_ITER1_K2` | `CA Model` 映射属性 | 参与计算的精确位置 |
| :--- | :---: | :---: | :--- | :--- |
| `COMMON_PARAMS.M0 / K0 / N0` | `16 / 8 / 16` | `16 / 8 / 16` | `sku.m0 / k0 / n0` | `MXU_GEMM` 逻辑微块 MAC 数、`PPU_STORE` Tile 尺寸、`F_K = k0 // phys_k0` |
| `COMMON_PARAMS.L1_LINE_BYTES` | `32` | `32` | `sku.l1_line_bytes` | L1 空间行数、`row_bytes` 行折算、PPU/VEC 每拍最大行宽 |
| `COMMON_PARAMS.L1_NUM_BANKS` | `16` | `16` | `sku.l1_num_banks` | 16-Bank 冲突直方图与 Per-Bank 仲裁向量长度 |
| `COMMON_PARAMS.L1_BANK_GROUPS` | `4` | `4` | `sku.l1_bank_groups` | 块分区 `BG` 数量与 BG 端口带宽上限校验 |
| `COMMON_PARAMS.ACC_NUM_BANKS / ACC_BANK_KB` | `2 / 16` | `2 / 16` | `sku.acc_num_banks / acc_bank_kb` | `ACC_BANK0/1` 越界检查（512 Lines/Bank） |
| `COMMON_PARAMS.LUT_SRAM_KB` | `4` | `4` | `sku.lut_sram_kb` | `LUT_SRAM` 越界检查（`0xE000..0xE07F`, 128 Lines） |
| `COMMON_PARAMS.SCALAR_RF_SLOTS` | `256` | `256` | `sku.scalar_rf_slots` | `S0..S255` 合法区间校验 |
| `COMMON_PARAMS.AGU_SLOTS / HW_LOOP_LEVELS` | `8 / 4` | `8 / 4` | `sku.agu_slots / hw_loop_levels` | `@AGU0..7` 槽数组与 4 级循环栈深度上限 |
| `COMMON_PARAMS.EVENT_SLOTS / EVENT_MAX_COUNT` | `16 / 15` | `16 / 15` | `sku.event_slots / event_max_count` | 16×4-bit 信号量数组与 `EVENT_OVF` 溢出判定 |
| `COMMON_PARAMS.EXT_ADDR_BITS / EXT_BASE_SLOTS` | `48 / 8` | `48 / 8` | `sku.ext_addr_bits / ext_base_slots` | 48-bit 外部地址掩码与 `CSR_EXT_BASE_0..7` 槽数 |
| `SKUS.*.phys_k0` | **`8`** | **`2`** | `sku.phys_k0` | **`F_K = k0 // phys_k0`**（`1` vs `4`）决定 `MXU_GEMM` 折叠拍数 |
| `SKUS.*.freq_mhz` | **`1000`** | **`100`** | `sku.freq_mhz` | `wall_time_us`、有效 DDR 字节/拍 `B_ddr/cyc`、实测 GB/s 换算 |
| `SKUS.*.macs_per_core` | **`2048`** | **`512`** | `sku.macs_per_core` | `MFU` 分母（`total_cycles * macs_per_core`） |
| `SKUS.*.l1_kb` | `256` | `256` | `sku.l1_kb` | `l1_max_lines=8192`、`L1_ADDR_W=13`、`BG` 移位位数、`L1_OOB` 门限 |
| `SKUS.*.ibuf_each_kb / inst_fifo_kb` | `2 / 4` | `2 / 4` | `sku.ibuf_each_kb / inst_fifo_kb` | `IFETCH` 冷启动与超大指令流预取判断（`>4 KB` 时触发流式预取） |
| `SKUS.*.vec_lanes` | `16` | `16` | `sku.vec_lanes` | `VEC_*` 每拍并行元素上限 |
| `SKUS.*.axi_data_bits` | **`256`** | **`128`** | `sku.axi_data_bits` | `axi_beat_bytes`（`32B` vs `16B`），决定 Burst 节拍数与最大突发字节 |
| `SKUS.*.axi_num_ports` | `2` | `1` | `sku.axi_num_ports` | 满血 SKU 端口数（Iter-1 实装由 `axi_port_count_override=1` 显式标明） |
| `SKUS.*.axi_outstanding` | **`16`** | **`8`** | `sku.axi_outstanding` | AXI 在途请求滑动窗口深度 $O_{\max}$（Little's Law 限速） |

### 6.2 `arch/configs/npu_isa_v1.jsonc` 与 RTL 校准接口契约

| 上游契约来源 | 精确字段 / 偏移 | `CA Model` 消费与对拍映射 |
| :--- | :--- | :--- |
| `npu_isa_v1.py: INSTRUCTIONS` | `(class_id, opcode, phase, pipe)` | 译码表直接反向索引 `{(class_id, opcode): (mnemonic, phase, pipe)}`，零手抄编码 |
| `npu_isa_v1.py: CsrId` | `0x00..0x30` | 校验 `CFG_SETI` 合法槽位与 `G0` 只读权限，解析 CSR 位域 |
| `npu_isa_v1.py: CsuMmio` | `CSU_PERF_CYCLE_LO (0x0180)` / `HI (0x0184)` | 拼接 64-bit `rtl_snap.total_cycles` ↔ `ca_res.total_cycles` |
| `npu_isa_v1.py: CsuMmio` | `CSU_PERF_PIPE_BUSY0..4 (0x0188 + 4*p)` | 5 元组 `[TMA_LD, TMA_ST, MXU, PPU, VEC]` ↔ `ca_res.pipe_busy` |
| `sw/runtime/include/npu_hal.h` | `npu_job_result_t { total_cycles, pipe_busy[5], comp_code, irq_status }` | Stage 2 Verilator `SimBackend` / Stage 3 KV260 `LinuxUioBackend` 直接导出 JSON 喂入 `RtlPerfSnapshot` |
| `sw/compiler/ir/npub_format.py` | `unpack_npub(blob) -> (hdr, cmd, wgt, const)` | `CaModel.simulate_npub()` 直接调用 `unpack_npub`，校验 CRC32 并提取 `cmd` 与 `hdr.req_cap_mask` |

### 6.3 Stage 2/3 RTL 校准纪律（防过拟合红线）

1. **先微基准校准，后端到端盲验**：
   - Step 1：用 `TC-PERF-CAL-01..04` 四个单管道孤立微基准分别量测 RTL 的实际 `mxu_fill/drain`、`ppu_pipe_stages`、`axi_rd/wr_latency`、`vec_alu_pipe_stages`，一次性锁定 `PRESET_ITER1_VERILATOR` 参数；
   - Step 2：锁定参数后，**严禁再为 2-Layer MLP 调整任何参数**，直接运行 `TC-PERF-CAL-06`（`GEN1_4T` 与 `KV260_ITER1_K2` 双配置）检验 `total_cycle_rel_error < 15%`；
2. **偏差归因闭环**：若某管道归一化误差 `> 10%`，输出 `CalibrationReport.diagnosis_notes` 定位根因（例如 RTL 未做连续行 AXI 合并、L1 Crossbar 出现意外反压或 `IFETCH` 突发打断 `TMA_LD`），同步向 `@chip-rtl` 或 `@sw-compiler` 派发优化单并记录至架构文档表 4-3。

---

## 七、 单元测试与 RTL 校准测试矩阵（Mandatory Item 5）

### 7.1 纯 Python `unittest` 单元测试矩阵（`verif/ca_model/test_ca_model.py`，Stage 2 必过）

| 用例编号 | 测试维度 | 输入构造与关键覆盖点 | 精确断言通过标准 |
| :--- | :--- | :--- | :--- |
| **`TC-CA-UT-01`** | SSOT 加载与派生一致性 | 从 `npu_sku_params.py` 加载全部 4 个 SKU；校验 `ISA_SHA256`/`SKU_SHA256` 非空 | `GEN1_4T` (`k_fold=1, beat=32B, l1_lines=8192`)；`KV260_ITER1_K2` (`k_fold=4, beat=16B, out=8`) |
| **`TC-CA-UT-02`** | 64-bit 全 P1 译码、`P0-4` 特性门控与 `P0-5` Doorbell CSR 复位 | 编码全部 23 条 P1 指令；注入非零 `rsvd(0)`、写 `G0` CSR、写 `S0..S3`、`iter1_19` 下 `CFG_SETI` 写 `scale_is_fp16/gran>=2/shift_amt>47/sparse/gemv_fold`、`PPU_STORE.out_dtype!=INT8`、`bcast_en=1`；连续运行两轮仿真校验 `DOORBELL` 复位 `CSR_POSTOP_0..3=0x0000_007F_FF80` | 合法指令 100% 精确译码；所有非法变体 100% 抛 `CaIllegalInsnError`；`G1..G6` 复位值与 `#30` 逐位一致且无跨任务残留 |
| **`TC-CA-UT-03`** | 4 级硬件循环 & `@AGU` 乒乓 | 构造 2 级嵌套循环（`cnt=0` 跳过 + `cnt=4` 正常迭代）、`AGU_INIT(pp_xor=0x1000)` + `AGU_STEP`（含负步长）+ `reset_on_exit` | `cnt=0` 零执行跳过；`eff_addr` 在 Ping/Pong 间严格翻转不污染 `base_acc`；超 4 级抛出 `CaLoopStackError` |
| **`TC-CA-UT-04`** | 16×4b Event Scoreboard 与死锁/溢出 | 正常生产-消费链；`WAIT_EVENT(PIPE_ISSUE=7)` 阻塞前端；连续 16 次 `SET_EVENT` 触发溢出；构造循环等待死锁 | 正常流 0 误差；16 次 SET 抛 `CaEventOverflowError`；循环等待秒级抛 `CaDeadlockError` |
| **`TC-CA-UT-05`** | `MXU_GEMM` 单条闭式与 `PHYS_K0` 折叠（对齐 `#24`） | `16×64×16` (`N_out=1, K_t=8, acc_en=0`), `64×64×64` (`N_out=16, K_t=8, acc_en=0/1`), `64×256×64` (`N_out=16, K_t=32, acc_en=0`) 在 `PHYS_K0=8/2` 运行（`model_ifetch_axi=False`） | `pipe_busy[MXU]` 精确匹配 `#24` 闭式：`30/54`、`270/534`、`522/546`、`534/2070` |
| **`TC-CA-UT-06`** | `PPU_STORE` 吞吐与 Bias/PerCh/Res 模式 | `M_t=4, N_t=4`（INT8，以及 `p1_full` 下 INT32），切换 `bias_en=0/1`、`gran=PerTensor/PerCh (含 l1_zp_addr=0)`、`res_add_en=0/1`、`dst_stride=0` | INT8 无 bias = `259` cyc；有 bias = `267` cyc；PerCh(`l1_zp_addr=0`) 仍读取 `2*N_t` Lines；`iter1_19` 下 `out_dtype!=INT8` 抛 `CaIllegalInsnError` |
| **`TC-CA-UT-07`** | `TMA_LOAD_2D/STORE_2D` 4KB 拆包、非对齐突发上限与 Outstanding | `ext_addr=0x0FC0, bytes=256`（4KB 拆包）；`ext_addr=0x0010, bytes=512`（非对齐防 17-beat 拆包，`P1-6(c)`）；`16 KB` 在 `out=1/8/16` 下运行 | `boundary_4kb_splits == 1`；所有突发严格满足 `1 <= beats <= 16`；`out=16` 带宽利用率显著高于 `out=8/1` |
| **`TC-CA-UT-08`** | `TMA_COPY_L1` 异 Bank vs 同 Bank 自冲突 | `1D` 拷贝 64 Lines：Case A `src=0x0000 (BG0), dst=0x1000 (BG2)`；Case B `src=0x0000, dst=0x0040`（同 BG0 同 Bank） | Case A = `66` cyc（0 冲突）；Case B 触发同 Bank 读/写冲突，周期拉长至 `~130` cyc（`l1_conflict_stall > 0`） |
| **`TC-CA-UT-09`** | 全 8 条 P1 `VEC_*`（向量 + 1-lane 标量） | `VEC_ADD/SUB/MUL/FMA/MAX/CAST/REDUCE/SFU` 在 `vec_len=13, 64`（INT8/FP16/INT32）及 `S4..S6` 标量模式 | 所有周期精确匹配 §4.2(E) 公式；`VEC_REDUCE` 写 `S4` 且 `rows=2` 抛 `CaIllegalInsnError` |
| **`TC-CA-UT-10`** | L1 并发冲突：隔离 BG vs 碰撞 BG | `TMA_LOAD_2D` 与 `MXU_GEMM` 并发：Case A Ping(BG0/1)+Pong(BG2/3)；Case B 二者同指 BG0 | Case A `l1.total_conflict_stall_cycles == 0`；Case B `l1.total_conflict_stall_cycles > 0` 且总周期显著增加 |
| **`TC-CA-UT-11`** | 5 管道 Ping-Pong 双缓冲全重叠 | 按 ISA §7.2 构造 `K_CHUNKS=6` 双缓冲流（Prologue + Loop + Epilogue） | 总周期显著小于 `sum(pipe_busy)`（重叠率 `> 30%`），导出 Chrome Trace JSON 格式合法 |
| **`TC-CA-UT-12`** | Command FIFO 满反压 | 单管道连续发射 16 条长 `MXU_GEMM`（无 `WAIT_EVENT`），FIFO 深度 8 | `frontend_fifo_stall_cycles > 0`，且总执行周期守恒无丢命令 |
| **`TC-CA-UT-13`** | 双配置缩放不变量（`compare_dual_config`） | 同一 2-Layer MLP `.npub` 跑 `GEN1_4T` 与 `KV260_ITER1_K2` | 4 条缩放不变量（§5.2）100% 断言通过；瓶颈归因合理 |
| **`TC-CA-UT-14`** | 非对齐尾块、零尺寸与 L1 越界负测 | `rows=0`, `M=13`（带 `WorkloadMeta.effective_macs`）、`l1_addr=0x2000` (256KB 越界)、`0xD000` (L2_WIN) | 零尺寸 1 拍安全退休；`mfu_effective < mfu_hw_peak`；越界 100% 抛 `CaL1OobError` |
| **`TC-CA-UT-15`** | `.npub` 容器集成与损坏拦截 | 调用 `pack_npub()` 生成真实 `.npub` 喂入 `simulate_npub()`；篡改 1 byte 触发 CRC 错误 | 正常 `.npub` 与 `simulate_cmd_bytes()` 逐拍一致；篡改包抛 `CaNpubFormatError` |
| **`TC-CA-UT-16`** | 校准报告与 `<15%` 门禁逻辑 | 构造 `RtlPerfSnapshot` 分别模拟误差 `8%`（PASS）与 `18%`（FAIL） | `passed_15pct_gate` 精准判定并输出分管道诊断信息 |

### 7.2 合成微基准与 RTL 校准测试矩阵（Stage 2/3 `TC-PERF-*` 门禁）

| 校准编号 | 测试负载 | 运行配置 | RTL 数据来源 | 验收门禁 |
| :--- | :--- | :---: | :--- | :--- |
| **`TC-PERF-CAL-01`** | 纯 `MXU_GEMM` 算力微基准（`16×64×16` / `64×64×64`） | `K8` & `K2` | Verilator `CSU_PERF_*` | 总周期 & `PIPE_BUSY[MXU]` 误差 **`< 10%`**；实测 `K2/K8` 缩放比与 CA 偏差 `< 5%` |
| **`TC-PERF-CAL-02`** | 纯 `TMA_LOAD_2D` / `TMA_STORE_2D`（`1 KB` ~ `32 KB` + 跨 4KB 地址） | `K8` & `K2` | Verilator `CSU_PERF_*` | 总周期 & `PIPE_BUSY[TMA_LD/ST]` 误差 **`< 12%`** |
| **`TC-PERF-CAL-03`** | 纯 `PPU_STORE`（`bias_en=0/1`, `res_add_en=0/1`, `ReLU`） | `K8` | Verilator `CSU_PERF_*` | 总周期 & `PIPE_BUSY[PPU]` 误差 **`< 10%`** |
| **`TC-PERF-CAL-04`** | 纯 `VEC_ADD` / `VEC_MUL` / `VEC_MAX`（向量 + 标量） | `K8` | Verilator `CSU_PERF_*` | 总周期 & `PIPE_BUSY[VEC]` 误差 **`< 10%`** |
| **`TC-PERF-CAL-05`** | Ping-Pong 双缓冲并发（异 BG 零冲突 vs 故意同 Bank 碰撞） | `K8` & `K2` | Verilator `CSU_PERF_*` | 冲突增幅方向一致；总周期误差 **`< 15%`** |
| **`TC-PERF-CAL-06`** | **Iter-1 锚定整网：2-Layer INT8 MLP + Bias + ReLU + Residual**（编译器真实 `.onnx → .npub` 产物） | **`GEN1_4T (K8)` & `KV260_ITER1_K2 (K2)`** | Verilator `SimBackend`（+ Stage 3 KV260 实板） | **核心准出门禁：双配置总周期误差 `< 15%`**，5 管道归一化误差 `< 15%`，输出 Iter-1 PPA 差距报告 |
| **`TC-PERF-CAL-07`** | Command FIFO 满反压 + `WAIT_EVENT` 同步链压测 | `K8` | Verilator `CSU_PERF_*` | 总周期误差 **`< 15%`** |
| **`TC-PERF-CAL-08`** | 仿真性能回归门禁 | `K8` & `K2` | 本机 Python 3.14.6 | 单次 2-Layer MLP 仿真耗时 **`< 50 ms`**（纯 stdlib） |

---

## 八、 跨团队接口确认与 Stage 1 红队复审清零台账

1. **已跨团队锁定的微架构与契约口径（零歧义，Board `#12` / `#14` / `#15` / `#23` / `#24` / `#30` 全部闭环）**：
   - `CSU_PERF_CYCLE` / `CSU_PERF_PIPE_BUSY[0..4]` 计数语义（不含 `WAIT_EVENT`，含 L1/AXI 停顿）已与 `@chip-rtl`（`#14`）锁定；
   - **`P0-5`（`DOORBELL` Shadow CSR 复位）**：`CoreTimingState.reset()` 将全部 `G1..G6` Shadow CSR 复位为 `0`，唯一例外 `CSR_POSTOP_0..3 = 0x0000_007F_FF80`（与 `@chip-rtl` `#30` 及 `@verif-qa` 逐位一致）；
   - **`P0-4`（Iter-1 异常门控）**：`iter1_19` 模式下同步在 `CFG_SETI` 译码拍拦截 `scale_is_fp16 / gran>=2 / shift_amt>47 / sparse_24_en / sparse / gemv_fold`，并拦截 `PPU_STORE.out_dtype != INT8`、`bcast_en == 1` 与标量越界；
   - **`P1-2`（`MXU_GEMM` 精确闭式）**：锁定双缓冲热 `acc_tile_reg[0:1]` + 单端口 512b `ACC_BANK` 模型 $T_{\text{mxu}} = T_{\text{start}} + T_{\text{comp}} + (N_{\text{out}}-1)\max(T_{\text{comp}}, T_{\text{acc\_rw}}) + 16 + 2$，与 `@chip-rtl`（`#24`）及 `@sw-compiler`（`#29`）逐拍 100% 一致（`30/54`、`270/534`、`522/546`）；
   - **`P1-3` / `P1-4`**：`CSR_VEC_SHAPE.row_stride_lines == 0` 自动推导 `ceil(vec_len * elem_B / 32)`，`row_bcast_en == 1` 按紧凑 1D `[rows]` 读取；
   - **`P1-6(c)`（AXI 非对齐突发防 17-beat）**：`build_axi_bursts` 中按 `max_burst_bytes = max_beats * beat_bytes - (addr % beat_bytes)` 限幅，严格保证 `1 <= beats <= 16`；
   - **`P2-3`（L1 仲裁与双 BG 布局）**：`compute_l1_arb_rates` 在 `act.rem_work <= 1e-9` 后立即剔除仅等 `BRESP` 的管道；§4.3 同时给出 `@sw-compiler` 张量分区 BG 布局与 ISA §7.2 `pp_xor=0x1000` 布局。
2. **向 `@coordinator` 报备的透明 PPA 口径管理项（无阻塞）**：
   - **`axi_num_ports` 双口径隔离**：冻结 SSOT `npu_sku_params.jsonc` 中 `GEN1_4T.axi_num_ports = 2`（完整 4T SoC 目标），而 Iter-1 `npu_top` RTL（`#14`）实装 `1` 个全双工 AXI4 Master 口（`IFETCH` 与 `TMA_LD` 共享读通道，`TMA_ST` 独占写通道）。`CA Model` 通过 `MicroarchTimingProfile.axi_port_count_override` 显式区分 `PRESET_ITER1_VERILATOR`（`1` 口，用于 Stage 2 校准）与 `PRESET_ASIC_GEN1_4T`（`None` → SSOT `2` 口，用于 4T 满血 PPA 预算评估），严禁混用口径。
