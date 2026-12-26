# NPU 软件全栈总体设计（Master Design）

> **文档层级**：L1 软件领域总体设计（`Phase 2A-2` Wave 2 冻结基线）  
> **上游真源**：[架构总设](architecture_rationale_4t_20t.md)、[算法与架构优化决策](algo_to_arch_optimization.md)、[ISA v1.0 规范](../arch/specs/npu_isa_v1.md)、[核心微架构详设](microarchitecture_core_detail.md)、[芯片总体设计](chip_design_master.md)、[P1 MAS 端口契约](../rtl/docs/p1_mas_pinlist.md)

**表 0-1：文档元数据与基线状态。**

| 字段 | 内容 |
|---|---|
| 文档编号 | `SW-MASTER-L1` |
| 版本 | `v4.2`（`Phase 2A-2` Wave 2 冻结稿，并入 `SW-ECO-01..03`、视觉 CNN 全通路 L2 契约与 `OPT-EVAL-AI-LOOP` 自动算子寻优底座） |
| 负责席位 | `1.3 软件与编译器架构师` |
| 适用硬件范围 | `GEN1_4T`、`GEN2_20T`、`KV260_ITER1_K2`、`KV260_ITER3A_K4` |
| 状态 | 冻结（驱动 `Phase 2A-2` Wave 3 L3 详设与 Wave 4 代码单向同步） |
| 上游契约 | [algo_to_arch_optimization.md](algo_to_arch_optimization.md)、[../arch/specs/npu_isa_v1.md](../arch/specs/npu_isa_v1.md)、[../rtl/docs/p1_mas_pinlist.md](../rtl/docs/p1_mas_pinlist.md)、[chip_design_master.md](chip_design_master.md) |
| 下属子文档 | `3.1` 算子核、`3.2/3.2a/3.2b/3.2c` 编译器与静态门禁、`3.3` Host C Runtime 与 HAL（详见表 5-2） |

## 1. 概述、硬件前提与设计边界

### 1.1 硬件执行模型与四档 SKU 软件可见边界

本软件栈面向 **No-SU（无核内通用标量处理器）** 架构的 NPU 设计。全片不设核内标量控制核、不运行板载固件，由**唯一 `1× Global CSU`（控制与调度单元）**统一承接作业描述符、MMIO 状态监控、中断汇集与两阶段排空软复位。每个 `NPU Core` 内部包含 **5 条异步执行管道**：

- **Pipe 0 `TMA_LD`**：外部 DDR/CMA 至片上 `L1 SRAM` / `LUT_SRAM` 的异步多维搬运（支持 `48-bit` 基址+偏移、尾块与空间边界硬件填充 `pad_val[7:0]`、随路卷积展开 `TMA_LOAD_IM2COL` 及片上 `TMA_RESIZE`）。
- **Pipe 1 `TMA_ST`**：片上 `L1 SRAM` 至外部 DDR/CMA 的异步写回及片上 `TMA_COPY_L1`。
- **Pipe 2 `MXU`**：分形阵列矩阵乘累加核心，经 `9×16 L1 Crossbar` 消费操作数并累加至双 `ACC`。
- **Pipe 3 `PPU`**：后处理写回管道，按硬件冻结 **Option A（Stage 4 `Act` 严格先于 Stage 5 `ResAdd`）** 单遍融合 `BiasAdd → INT64 Mul/Shift + RNE/RTZ 舍入 → 激活 → 残差加` 并写回 `L1`（`Phase 2A-2` 支持 `INT8 (0x0)`、`UINT8 (0x1)` 及 `FP16 (0x8)` 出站）。
- **Pipe 4 `VEC/SFU`**：逐元素向量运算（含 `DWConv` 用 `VEC_FMA(INT32)`、`VEC_CAST`）、256-entry `INT8/UINT8` 查表超越函数（`LUT_SRAM 4 KB`，`0-ULP`、`8 elems/cyc`）与归约操作。

上述管道间无硬件动态乱序调度器，完全依赖离线编译静态编排的 **16 个全核对称 `4-bit` 计数事件槽（`EVT[0..15]`，单槽最大在途 `MAX=15`）**、**4 级硬件循环（`HW_LOOP_LEVELS=4`）**与 **8 槽地址生成单元（`AGU_SLOTS=8`）**实现零气泡并发与防死锁同步。硬件参数唯一源自 `arch/configs/npu_sku_params.jsonc`，指令编码唯一派生自 `arch/configs/npu_isa_v1.jsonc`。

**表 1-1：全系共享硬件常量（编译期不变量）。**

| 常量 | 冻结值 | 软件可见语义 |
|---|---|---|
| 阵列逻辑基块 `M0 / K0 / N0` | `16 / 8 / 16` | 指令集与分形布局统一逻辑粒度；物理折叠仅改变拍数，不改变二进制编码 |
| 片上 `L1` 组织 | `L1_LINE_BYTES=32 B`、`L1_NUM_BANKS=16`、`L1_BANK_GROUPS=4` | 高 2 位划 4 个独立 BG，组内低 2 位 4-Bank 交织，经 `9×16 L1 Crossbar` 全连通 |
| 累加器 `ACC` | `2 × 16 KB` | 双 Bank 独立架构窗口，支撑 `MXU` 与 `PPU` 乒乓重叠 |
| 超越函数表 `LUT_SRAM` | `4 KB` | 供 `Pipe 4` 静态加载非线性分段查表系数 |
| 标量寄存器堆 `SCALAR_RF` | `256 slots (1 KB)` | 存放运行时动态标量（如 `seq_pos`、动态偏移） |
| 控制与同步硬件 | `AGU_SLOTS=8`、`HW_LOOP_LEVELS=4`、`EVENT_SLOTS=16 (MAX=15)` | 全核对称无标签计数信号量；由 `3.2c` 统一干涉图着色（见 `SW-ECO-01`） |
| 外部寻址与基址槽 | `EXT_ADDR_BITS=48`、`EXT_BASE_SLOTS=8` | 统一映射到 `EXT_BASE[0..7]` 标准 ABI，支撑零拷贝与跨设备重定位 |

**表 1-2：四档 SKU 软件可见边界（对齐 `arch/configs/npu_sku_params.jsonc`）。**

| SKU | 物理折叠 `PHYS_K0` | 核心规模与关键微架构参数 | 软件侧可见语义与差异 |
|---|---|---|---|
| `GEN1_4T` | `8`（全宽无折叠） | `1 核`、`1000 MHz`、`2048 MAC`、`256 KB L1`、`4 KB IBUF_A / 2 KB IBUF_B / 4 KB inst_fifo`、`vec_lanes=16`、`0 B Shared L2`、`2×256b AXI (Outstanding=16)` | 标杆全速周期基线；`3.2b` 默认容量门禁与代价锚点（`K_t <= 256` 零 `IBUF_A` 驱逐） |
| `GEN2_20T` | `8`（全宽无折叠） | `4 核`、`1250 MHz`、`2048 MAC/核（全片 8192 MAC）`、每核 `512 KB L1`、`4 KB IBUF_A / 4 KB IBUF_B / 8 KB inst_fifo`、`vec_lanes=32`、`2048 KB Shared L2`、`4×256b AXI (Outstanding=64)` | 经 `CSU_CAP_MASK` / `CSU_SKU_GEOM` 协商多核与 `EXT_BASE[7]` Shared L2 槽，放大 Tile 与向量并行度 |
| `KV260_ITER1_K2` | `2`（`4×` 时分折叠） | `1 核`、`100 MHz`、`512 MAC`、`256 KB L1`、`4 KB IBUF_A / 2 KB IBUF_B / 4 KB inst_fifo`、`vec_lanes=16`、`0 B Shared L2`、`1×128b AXI (Outstanding=8)` | 与 `GEN1_4T` **共享同一份 `.npub` 零重编**，仅 `MXU` 实测拍数按 `4×` 折叠比拉长 |
| `KV260_ITER3A_K4` | `4`（`2×` 时分折叠） | `1 核`、`200 MHz`、`1024 MAC`、`256 KB L1`、`4 KB IBUF_A / 2 KB IBUF_B / 4 KB inst_fifo`、`vec_lanes=16`、`0 B Shared L2`、`2×128b AXI (Outstanding=16)` | 介于 `K2` 与 `GEN1_4T` 之间的 FPGA `2×` 硬件时分折叠验证档位 |

### 1.2 输入、输出与明确 Non-Goals

- **软件栈输入**：冻结的 `ONNX` 模型、量化校准数据集、目标 `SKU Profile`（描述 `L1` 容量、`PHYS_K0`、`cap_mask`、`vec_lanes` 等）。
- **软件栈输出**：
  1. 离线静态可执行镜像 **`.npub`**（`128 B` 小端 `NpubHeader` + `64 B` 对齐 `CmdStream / WeightBlob / ConstBlob` + 双 IEEE `CRC32`）；
  2. Host C Runtime 与 `8` 原语 `npu_hal_ops_t` 接口库（含 `PVBackend`、`SimBackend`、`LinuxUioBackend` 三端后端）。
- **明确 Non-Goals（Wave 2 冻结边界）**：
  1. **不实现核内固件或动态调度器**：算子切分、Bank 映射、事件着色与 DMA 跨度证明均在离线编译期完成。
  2. **不提供板端 JIT / 图重编译**：板端 Host C Runtime 只做零信任校验、物理围栏检查、基址重定位、Cache 同步与作业提交。
  3. **不保留历史多套打包格式**：`GGUF`、`Model Bundle` 等概念已废弃，唯一冻结二进制契约为 `.npub`。
  4. **不掩蔽硬件故障**：Fault 发生时必须如实采集并暴露 `fault_pc` 与 `irq_status`，严禁跳过两阶段排空。
  5. **`Post-G2-Board` 冻结边界**：`llama.cpp` / ONNX Runtime EP / vLLM 适配层、Linux 主线 `drivers/accel/` DRM 内核驱动、多用户硬件虚拟化、抢占式多租户调度及动态路由 MoE 专用硬件加速核抽象推迟至 `Post-G2-Board` 评审。

## 2. 总体架构选型与模块拓扑

### 2.1 主流软件栈路线对比与量化反转条件

在确定本项目软件栈形态前，团队围绕 No-SU 无核内标量核与片上显式寻址存储边界，客观对比了业界 4 类典型路线。

**表 2-1：业界主流软件栈路线对比。**

| 评估维度 | 通用 GPU SIMT 动态栈 | 带核内标量核/固件的 NPU 双端栈 | 封闭宏算子一体式嵌入式栈 | 本项目：重离线静态证明 + 零固件薄 Runtime |
|---|---|---|---|---|
| 核内控制开销 | 硬件 Warp 调度器 + 驱动重 | 固件解析队列，调试链条长 | 固化宏算子状态机，扩展受限 | **No-SU 零核内控制核**，面积/功耗全让渡计算与 L1 |
| 跨栈耦合与盲测 | 驱动/编译器黑盒深耦合 | Host + Firmware + 编译器易漂移 | 算子紧耦合硬件微码 | 仅经 `.npub` + `8` 原语 HAL 解耦，**零同源独立盲测可行** |
| 动态图与变长 | 极强（动态分配 + Launch） | 较强（标量核处理分支/地址） | 弱 | 静态分桶 + `CtrlSlot(seq_pos)` 覆盖 LLM Decode |
| 同步死锁与越界 | 运行期检测或硬件异常 | 依赖固件看门狗与联调 | 硬件状态机保障 | **离线干涉图着色 + 抽象解释静态证明** |
| 工程复杂度分布 | 极高 | 高（双端工具链与 ABI） | 中（新增算子代价极高） | 集中于离线 Python 编译器，**板端 C Runtime 极简** |

**可量化的架构反转条件**：

1. **子图切碎导致的 Host 握手拐点**（依据 `microarchitecture_core_detail.md 表 2-2`）：单次 Host 协同握手约 `1~5 μs`。全图卸载、单子图 `>200 μs` 时握手占比 `<2.5%`（LLM Decode 每 Token 仅 1 次握手，占比 `<0.02%`）；**若子图被切碎至 `<30 μs`，握手占比飙升至 `15%~30%+`**，故 `3.2a` 必须执行 Union-Find 最大无环子图聚合。
2. **动态路由细粒度 MoE 拐点**：若目标负载演进为每层细粒度、无法靠静态分桶与 `VEC_CMP/SEL` 覆盖的动态路由 MoE，静态展开将引发分桶膨胀；届时触发 `[CONTRACT-ECO]`，评估引入硬件 Top-K/Gather 或簇级轻量标量核。

### 2.2 全栈分层架构（对照图 2-1）

![Edge-AI NPU 软件栈与编译器总体架构](assets/npu_software_stack_arch.svg)

**图 2-1：Edge-AI NPU 软件全栈总体架构与双层物理隔离验证体系。**

如 `图 2-1` 所示，软件全栈在空间与生命周期上严格切分为 4 个物理隔离域：

1. **离线静态编译与白盒算子层（Zone 1）**：运行于 Host 开发机，围绕“3.2 主流水线 + 3.1 白盒契约 + 1.4 两级代价评估”协作，输出唯一冻结二进制产物 `.npub`。
2. **板端 Host 零固件运行时（Zone 2）**：极简 C/C++ 实现，暴露 `6` 个公开 C API 与 `8` 原语 `npu_hal_ops_t`，执行零信任容器校验、全 8 槽 `O(1)` DMA 物理围栏与三端 Backend 分派。
3. **No-SU 硬件执行平台（Zone 3）**：`1× Global CSU` 接管 MMIO 与两阶段在途排空，`1~4× NPU Core` 执行 5 管道异步指令，统一经 `48-bit` `EXT_BASE[0..7]` 访问共享 DDR/CMA。
4. **物理隔离的周期标定与独立盲测防线（Zone 4）**：与 Zone 1/2 物理隔离、零同源实现，仅通过消费 `.npub`、Golden 向量与观测 MMIO/波形完成验证；其中 `1.4 CA Model` 产出的实测周期缓存只读反哺 Zone 1 Level-2 代价模型，`4.1–4.4` 分别执掌硬件黄金模型/RTL、算子、编译器与全栈系统终验。

### 2.3 核心模块职责与第一性原理升级（`SW-ECO-01..03`）

- **`3.2a Frontend & Quant`**：解析 `ONNX`、构建 `GraphIR`、执行 Union-Find 最大无环子图聚合与算子融合；显式分离输入激活零点 **`act_zp`**（驱动 `CSR_TMA_LD_SHAPE.pad_val[7:0]` 尾块精确填充，见 `SW-ECO-03` 子项②）与输出激活零点 **`relu_zp`**。
- **`3.1 OpKernel & Whitebox Contract`（`op_contract.py`）**：以 5 项白盒查询契约（`get_trait`、`layout_dtype + pack_weights`、`resources`、`query_tactics`、`fusion_sharding`）+ 1 个单 Tile 发射出口（`emit_segment`）及 `TacticPool` 解耦算子与调度主干。按 **`SW-ECO-01`**：微核**严禁硬编码物理 `EVT` 号**，仅声明并发局部事件数 `intra_event_count` 并在 `KernelSegment` 中发射局部虚拟事件令牌 `local_evt(0..k-1)` 与 `SyncAnchor`（`TacticBudget` 仅考核并发事件容量上限 `<= 16`）。按 **`SW-ECO-02`**：`BufferDemand` 仅申报单槽 `lines` 与双缓冲需求（支持可选异组 `pong_bank_group`），不再把 `2×` 跨度硬绑死在单 BG 内误杀 `32~64 KB` 大宏块。
- **`3.2b Scheduler & L1 Alloc`**：查询 `TacticPool` 与两级代价模型，基于 `9×16 L1 Crossbar` 全连通属性全局统筹二维时空拼箱与跨 BG 双槽拆分（单份超 `64 KB` 超大张量跨多 BG 连续铺放延后至 `Iter-2A [CONTRACT-ECO]`，详见 [3.2b 详设附录 C.2](../sw/compiler/docs/3.2b_scheduler_l1_lld.md)）；严格执行 **`SW-ECO-02` `@AGU pp_xor` 真正充要无混叠不变式**：设 `a = base_line`、`b = base_line + line_count - 1`（`line_count >= 1, pp_xor > 0`），对于 `eff_addr = (base_line + offset) ^ (pp_phase ? pp_xor : 0)`（`0 <= offset < line_count`），Ping 与 Pong 严格连续无折返且 100% 零混叠的**充要条件**为 **`(a ^ b) < (pp_xor & -pp_xor)`**（即 `pp_xor` 的最低置位比特 `lsb(pp_xor) = pp_xor & -pp_xor` 严格高于区间端点差异最高位 `msb(a ^ b)`；等价掩码式：`span_mask = (1 << (a ^ b).bit_length()) - 1`，要求 `(pp_xor & span_mask) == 0`）且双槽均 `<= L1_MAX_LINES`。该判据彻底拦截仅检端点位引发的内部翻转混叠反例（如 `a=0, line_count=5, pp_xor=2` 下 Ping `{0,1,2,3,4}` 与 Pong `{2,3,0,1,6}` 重叠 4 行），并原生解锁全部 `C(4,2)=6` 种跨 BG 乒乓配对（`256 KB L1` 档位下 `BG1(0x0800) ↔ BG2(0x1000), pp_xor=0x1800, line_count<=2048` 满足 `0x07FF < 0x0800`；`512 KB L1` 档位对应 `0x1000 ↔ 0x2000, pp_xor=0x3000`）。**规范序与异相消费者区分（对齐 `npu_isa_v1.md §5.8 & §7.2`）**：`ScheduleIR.L1Slice` 分配层强制规范序 `base_line < (base_line ^ pp_xor)`（约定 `base_line` 唯一表示低地址 Ping 槽以拦截误把 `XOR` 当加法）；但在指令层 `AGU_INIT`（如稳态循环生产者写 Ping、消费者读 Pong 异相 180° 配对），消费者 `@AGU` 允许以 `init_l1 = base_line ^ pp_xor` 起步，因 `lsb(pp_xor)` 高于块内偏移位，两侧初值均满足 `(init_l1 ^ (init_l1 + line_count - 1)) < (pp_xor & -pp_xor)`，静态门禁不得误杀。
- **`3.2c Codegen & StaticGate`**：按 **`SW-ECO-01`**，将全部块内 `local_evt(0..k-1)` 与跨段 `SyncAnchor` 依赖统一建入 5 管道偏序**干涉图（Interference Graph）**，在硬件全 16 槽 `EVT[0..15]` 池中统一着色重定位——仅当两条同步边严格串行（Happens-Before 隔离）或同属同一有序 `(src_pipe, dst_pipe)` 队列对且在途峰值 `<= 15` 时才允许复用同一物理槽，异构并发重叠边强制分配不同物理槽（杜绝后段快 `TMA_LD→VEC` 误唤醒前段慢 `MXU→PPU`）。**同队列复用的硬件保序前提（对齐 `npu_isa_v1.md §3.5 / §5.2–5.3 / §6.1`）**：核内无条件分支跳转跳过 `WAIT_EVENT`（`§6.1`），且支持多在途 AXI 的 `src_pipe`（如 `TMA_LD`）严格按管道命令 FIFO 队头退休序（数据落位可见后）发射 `SET_EVENT`（`§5.2`），绝不会因 AXI 乱序返回提前置位。若干涉图超 16 色，则自动插入显式串行屏障等待前序管道排空以复用物理槽位，最后经**向量时钟抽象解释器**静态证明 `0` 死锁、`0` 串扰、`#SET == #WAIT`。同时按 **`SW-ECO-03`**（包含两项独立子项：① `128 B NpubHeader` 启用 `ext_io_min_bytes[3]` 物理围栏，见 `§3.1 / §5.1`；② `act_zp / relu_zp` 零点分离，见上文 `3.2a` 与 `§4.1`）静态推导全部 `EXT_BASE[0..7]` 访问跨度并写入 `NpubHeader`。
- **`3.3 Host C Runtime & 8-Primitive NpuHal`**：通过 `sw/runtime/core/npub_loader.h` 执行零信任加载、全 8 槽 DMA 物理围栏 `O(1)` 校验与 `48-bit` 基址重定位，经 `npu_hal_ops_t` 分派至 `PVBackend` / `SimBackend` / `LinuxUioBackend`。

## 3. 跨栈作业全生命周期与数值走查

### 3.1 跨栈空间与时序闭环（对照图 3-1）

![跨栈作业全生命周期闭环与故障排空机理](assets/npu_fullstack_job_lifecycle.svg)

**图 3-1：跨栈推理作业全生命周期（零信任加载、8 槽 DMA 围栏、Cache 屏障）与两阶段软复位排空闭环。**

**正常闭环路径（步骤 1–8）**：

1. **离线 `.npub` 落盘**：封装 `128 B` 小端 `NpubHeader` 与 `64 B` 对齐的 `CmdStream / WeightBlob / ConstBlob`，写入 Header/Payload 双 IEEE `CRC32` 及 **`SW-ECO-03` 的 `uint64_t ext_io_min_bytes[3]`**（小端偏移 `0x58–0x6F`，占末尾 `reserved[40]` 前 `24 B`，保持前 `88 B` 偏移不变，余 `0x70–0x7F` 共 `16 B` 保留；对应 `Slot 4 input0_min_bytes`、`Slot 5 output_min_bytes`、`Slot 7 ext7_min_bytes`，其中 `GEN1` 单核 `L2=0` 下 `Slot 7` 作为多模态第二输入/扩展段按需校验）。
2. **`npu_model_load` 零信任校验**：依次执行双 `CRC32` 校验、三轴版本/能力协商（`isa_ver / cap_mask / sku_geom` 对比 `CSU_ISA_VER / CSU_CAP_MASK_LO/HI / CSU_SKU_GEOM`）、`64 B` 段对齐与边界防溢出检查。
3. **全 8 槽 `EXT_BASE[0..7]` 物理围栏与 `48-bit` 重定位**：因硬件 `TMA` 无片上 SMMU 长度边界寄存器，Runtime 在敲击门铃前对全部绑定 `npu_dma_buf_t` 执行 **`O(1)` 围栏硬校验**（非空、`48-bit` 物理范围、`64 B` 对齐、`size_bytes >= min_bytes[slot]` 且无 `48-bit` 溢出回绕，未用槽清零；旧包 `ext_io_min_bytes==0` 时由加载器回退静态指令扫描兼容）。8 槽闭环映射为：`[0]` Weights (RO, `wgt_size`)、`[1]` Arena (RW, `arena_size`)、`[2]` KV-Cache (RW, `kv_size`)、`[3]` `64 B` `npu_ctrl_slot_t` (RO, `seq_pos/max_seq_len/kv_page_tbl_paddr`)、`[4]` Input 0 (RO, `ext_io_min_bytes[0]`)、`[5]` Output (WO, `ext_io_min_bytes[1]`)、`[6]` Static Const/LUT (RO, `const_size`)、`[7]` Ext / `Gen-2 Shared L2` (`ext_io_min_bytes[2]`)。
4. **EL0 非一致性缓存清洗**：对 `CmdStream / Input / CtrlSlot` 执行 `DC CVAC` + `dsb sy`，刷脏行入 DDR。
5. **敲击 `CSU_DOORBELL`**：写核窗口 `0x0040+0x20*i` 的 `DOORBELL`；硬件自动恢复 `G1..G6` Shadow CSR 初值并清零 `EVT / Loop / AGU`，切入 `RUN(2'b01)`。
6. **5 管道异步并发执行**：按 `CmdStream` 并发执行 `Pipe 0..4`，以着色后的 `EVT[0..15]` 与双 `ACC` 同步，结果写回 DDR 的 `Out[5] / KV[2]`。
7. **`IRQ ALL_DONE` + `RW1C` 清中断**：读取 `CSU_PERF_CYCLE / PIPE_BUSY[0..4] / COMP_CODE`，写 `1` 清 `CSU_IRQ_STATUS`。
8. **EL0 缓存失效回读**：对 `Output` 执行 **`DC CIVAC + dsb sy`**（严禁 EL0 执行 `DC IVAC`），废止旧缓存行并确保屏障完成后安全读取结果。

**异常分支与两阶段排空安全闭环（`E1–E4`）**：

- **`E1` 故障触发**：`ILLEGAL_INSN / L1_OOB / AXI_BUS_ERR / EVENT_OVF / LOOP_STACK_ERR / WDT_TIMEOUT` 置位 `CSU_IRQ_STATUS`。
- **`E2` 先采现场 Crash Dump**：复位前必须只读快照 `STATUS[CUR_PC]`（`fault_pc`）、`CSU_IRQ_STATUS`、`COMP_CODE` 与 `PIPE_BUSY[0..4]`。
- **`E3` `CSU_SOFT_RESET`（WO）两阶段排空**：置 `core_stop_fetch=1` 封锁新 `AR/AW`，在途读丢弃至 `RLAST`，已发 `AW` 补齐 `WLAST` 等 `BRESP`。**安全红线：`!axi_inflight_any` 达成前 `STATUS.STATE` 恒报 `RUN(2'b01)`**，从物理层阻断驱动提前释放 CMA 物理页引发 UAF 踩踏；若排空超时则维持物理页锁并上报故障，严禁调用 `free_dma` 释放 CMA 页。
- **`E4` 归 `IDLE/FAULT` 安全复跑**：排空完成发 `core_soft_rst_req` 归 `IDLE/FAULT`，Host `RW1C` 清中断后回收 DMA 或重发作业。

### 3.2 双配置数值核账：`mlp2_16x64x64_res.onnx` 跨 SKU 零重编实测

**表 3-1：`mlp2_16x64x64_res.onnx` 离线镜像构成与跨 SKU 零重编实测对比。**

| 量化模式 / SKU | 镜像构成（`Header + Cmd + Pad + Weight`） | 总大小 / 双 CRC32 | `PHYS_K0` | RTL 实测周期 | CA 预测周期 | 相对误差（理想全流水） |
|---|---|---|---|---|---|---|
| `per_channel` / `GEN1_4T` | `128 + 528(66条) + 48 + 9,216 B` | `9,920 B` (`0x948a92c0 / 0xad8a9078`) | `8`（无折叠） | `1,799 cyc` | `1,698 cyc` | `-5.61%`（下界 `619 cyc`） |
| `per_channel` / `KV260_ITER1_K2` | 同上（**同一 `.npub` 零重编**） | `9,920 B` (`0x948a92c0 / 0xad8a9078`) | `2`（`4×` 折叠） | `2,296 cyc` | `2,186 cyc` | `-4.79%` |
| `per_tensor` / 基线参考 | `128 + 448(56条) + 0 + 8,704 B` | `9,280 B` (`0xf6a7188e / 0x833c6fb8`) | `8` / `2` 通用 | — | — | 较 `per_channel` 少 `10` 条指令与 `512 B` 通道参数 |

实测证明：物理折叠 `PHYS_K0` 对 `.npub` 二进制透明（数据来源见 [Iter-1 CA 校准报告](../verif/ca_model/iter1_ca_calibration_report.md)，误差口径为 `(CA - RTL) / RTL`）；`GEN1_4T` 与 `KV260_ITER1_K2` 复用同一份 `9,920 B` 镜像仅改变 `MXU` 时分折叠拍数，数值结果保持跨 SKU `0-ULP` 一致。

## 4. 全领域公共设计约定

### 4.1 量化参数、`act_zp` / `q_min` 精确填充与布局契约

- **量化零点分离与卷积/池化边界隔离（`SW-ECO-03` + `Phase 2A-2`）**：`TacticEnv / TileSpec` 显式区分输入激活零点 `act_zp` 与后处理输出激活零点 `relu_zp`。对 `Conv2D / DWConv` 及 `GEMM` 非整除尾块，**`TMA_LOAD_2D / TMA_LOAD_IM2COL` 必须将 `uint8(act_zp & 0xFF)` 写入 `CSR_TMA_LD_SHAPE.pad_val[7:0]`**，消除补 `0` 引入的 `-act_zp × sum(W_tail)` 系统性偏置；对 `MaxPool2d` 空间越界填充，严禁复用 `act_zp`，必须填充量化域最小值 **`q_min`**（`INT8` 为 `0x80` 即 `-128`，`UINT8` 为 `0x00` 即 `0`）。
- **边界布局与出站精度**：`NPU ↔ CPU` 交互边界（`EXT_BASE[4/5]`）强制行主序连续排布（2D 为 `Row-Major`，4D 视觉特征图为标准 `NHWC`）；权重在离线阶段预重排为硬件分形格式存入 `WeightBlob`。`PPU_STORE` 支持 `INT8 (0x0)`、`UINT8 (0x1)` 定点融合路径（`INT64` 中间量 + 显式移位与 `RNE / RTZ` 舍入）及 `FP16 (0x8)` 出站反量化直出路径（`scale_is_fp16 = 1`、`shift_amt = 0`、`32 B` 整行写回）。

### 4.2 自动算子寻优底座（`OPT-EVAL-AI-LOOP`）全栈架构与跨席位权责

**目标**：建立一条离线、确定性、零侵入的“候选微核/子图接入 → 静态安全与功能盲测准入 → [CA Model](glossary.md#term-ca-model) 与 [Roofline](glossary.md#term-roofline) 周期测绘 → 结构化瓶颈反馈 → 持久化 [TacticCostCache](glossary.md#term-tactic-cost-cache) 落盘 → 编译器确定性择优”闭环底座，同时支撑人工算子工程师调优与未来 AI Agent 自动算子搜索，且不改动 `3.2b` 通用调度主干代码。

**分析与全栈闭环拓扑**：仅依赖 Level-1 解析原语（`hw_cost_primitives.py`）难以精确刻画跨存储体冲突、非对称 `IBUF_A` 驱逐与 `Im2Col` 突发拆包开销；而直接照搬上板实测调优又会引入设备依赖、时钟抖动与“跑得快但算错/踩尾”的安全风险。因此软件全栈围绕三层组件与五大席位构建物理隔离的闭环架构（图 4-1 与表 4-1）。

```mermaid
flowchart LR
    OPT["人工 / AI Agent\n提交 @register_tactic 或 .npub"]
    EVAL["4.2 eval_kernel.py\n预算+StaticGate+PV/RTL+0xDE"]
    CA["1.4 CA Model + Roofline\n实测周期 / MFU / 瓶颈归因"]
    HINTS["反馈 JSON\nactionable_hints 旋钮建议"]
    CACHE["TacticCostCache JSON\n7 元防陈旧键 + 原子落盘"]
    COMP["3.2b npuc --cost-cache\nSHA-256 核验 + ca_cache 覆盖"]
    NPUB["确定性 .npub 产物\n同输入同缓存 SHA-256 恒等"]

    OPT --> EVAL --> CA
    CA --> HINTS --> OPT
    EVAL -- "全闸门 PASS 且 --write-cache" --> CACHE
    CACHE --> COMP --> NPUB
```

**图 4-1：`OPT-EVAL-AI-LOOP` 自动算子寻优底座全栈数据流与安全准入闭环。**

**表 4-1：`OPT-EVAL-AI-LOOP` 跨席位权责与契约分工矩阵**

| 席位 | 核心交付职责 | 锁定边界与上游/下游接口 |
| :---: | :--- | :--- |
| **`1.3`** | 冻结 `TacticCostCache v1.0` JSON Schema、`eval_kernel.py` 输出与 `actionable_hints` 契约、`--cost-cache` 确定性消费语义 | 完整 L2 接口与算例见 [3.2 编译器总设 §4.6](../sw/compiler/docs/3.2_compiler_overview_lld.md) |
| **`1.4`** | 维护 Level-1 `hw_cost_primitives.py`、周期真源 `CA Model` 与 `Roofline` 引擎（`Iter-1 WP-18` MAE `3.08%`，`Phase 2A-1` 实测收敛至 **MAE `0.60%` / Max `3.73%`**） | 向 `eval_kernel.py` 提供统一 `ca_cycles / pipe_cycles / l1_conflict / pct_of_roofline` |
| **`3.1`** | 维护 `TacticPool`（Tier-1 保底 + Tier-2 `@register_tactic` 插件）与持久化 `TacticCostCache` 磁盘加载/校验/降级器 | 校验 `type(ca_cycles) is int and ca_cycles > 0` 并向上返回 `stale_hash_count`（不刷屏 `stderr`）；写盘遇既有损坏/非法文件拒写保持原文件不变；读盘命中覆盖 Level-1，损坏优雅降级 |
| **`3.2b / 3.2c`** | `3.2b` 经 `npuc compile --cost-cache` 核验 `sku_sha256 / isa_sha256` 后择优；`3.2c` 执行静态门禁并将 `stale_hash_count` 汇总为单条 `CACHE_ENTRY_STALE_HASH` 写入 `cost_cache_summary.warnings` | 排序键严禁依赖时间戳，保障相同输入与相同缓存产出 `.npub` SHA-256 100% 恒等 |
| **`4.2`（协同 `4.1`）** | 维护单命令评测器 `scripts/eval_kernel.py`（插件淘汰赛、外部 `.npub` 评测、`--backend pv\|rtl\|both`）、`FP64 / Fraction` 真值、`0xDE` 哨兵与 `--write-cache` 强制准入闸门 | 仅当 `static_gate_pass && tail_sentinel_0xde_ok && (backend in {"pv","both"} => pv_pass) && (backend in {"rtl","both"} => rtl_pass)` 全满足且既有缓存文件未损坏时才允许写盘（损坏文件拒写且返退出码 `1`，`--npub` 模式禁写） |

**结论**：`OPT-EVAL-AI-LOOP` 将“候选探索”与“编译器主干”物理隔离，以 7 元防陈旧复合键与全闸门硬准入阻断错误或陈旧代价污染，以确定性白盒 `actionable_hints` 驱动人工与 AI Agent 闭环逼近理论 `Roofline`（完整 JSON Schema、规则表与数值算例冻结于 [3.2 编译器总设 §4.6](../sw/compiler/docs/3.2_compiler_overview_lld.md)）。

### 4.3 跨代兼容、性能目标与 `[CONTRACT-ECO]` 演进原则

在零历史包袱前提下，优化目标锁定整网端到端 `Effective TOPS`（`Phase 2A-2` 视觉 `YOLOv8s INT8` 门禁 `MFU >= 55%`）。凡涉及 `NpubHeader`、`EXT_BASE[0..7]`、MMIO 偏移、`5` 项白盒契约或 `TacticCostCache v1.0` Schema 的变更，必须经 **`[CONTRACT-ECO]`** 跨栈评审并同步更新硬件规范、编译器 IR、Runtime C 头文件与独立盲测用例；本版已冻结 `SW-ECO-01..03`、`Phase 2A-2` 视觉 CNN 契约与 `OPT-EVAL-AI-LOOP` 作为 Wave 3/4 单向同步的权威依据。

### 4.4 `Phase 2A-2` 视觉 CNN 与 256-entry LUT 跨阶段协同契约

**目标**：对齐 Wave 1 冻结的 [算法与架构优化决策 §4](algo_to_arch_optimization.md#4-phase-2a-2-视觉-cnn-映射int8-lut-量化与-roofline-冻结规格) 与 [ISA v1.0 规范](../arch/specs/npu_isa_v1.md)，锁定视觉 CNN 4D 算子表示、256-entry `LUT_SRAM` 全流程协作及融合/切分护栏，使 `YOLOv8s INT8` 骨干与颈部在单一 NPU 子图内零中途 CPU 回退执行。

**分析与四项跨席位冻结边界**：

1. **4D `NHWC` 与 `halo` 统一建模**：运行期做 `NCHW ↔ NHWC` 转置会浪费带宽与片上暂存，故 `GraphIR` 离线统一为 4D `NHWC`；卷积跨层条带重叠带由 `OpFamily` 经 `TensorShapeSpec.halo` 与 `OpTrait.cascadable_strip_axes = ("H",)` 声明，保持 `3.2b` 几何无关。非对称量化下空间补 `0` 会注入 `-act_zp × sum(W_pad)` 边缘漂移（可致 `mAP` 掉点 `2%–6%`），而 `MaxPool2d` 误填 `act_zp` 会压过全负有效窗口，故强制隔离 `Conv2D / DWConv`（`pad_val = act_zp`）与 `MaxPool2d`（`pad_val = q_min`）；因 `3×3 / 5×5` `DWConv` 累加极值分别达 `±147,456 / ±409,600`（远超 `INT16` 上限 `32,767`），强制经 `VEC_CAST(→INT32) + VEC_FMA(INT32, sat_en=1)` 防溢出；`PPU_STORE` 支持 `UINT8 (0x1)` 与 `FP16 (0x8)` 出站。
2. **256-entry `INT8 / UINT8` LUT 跨阶段接力（`3.2a → 3.1 → 3.2b → 3.2c`）**：相较提前引入约 `150 kGE` 浮点 SFU 或 `1–3 ULP` 整数近似，复用 `4 KB LUT_SRAM` 做 256-entry 直接查表仅耗 `< 2%` 核面积即达 `0-ULP`；但若各层重复搬表或缺失同步，会徒增片外流量并读出半截旧表。因此 `3.2a` 按 [算法规格 §4.3.1](algo_to_arch_optimization.md#431-离线-256-字节查表生成闭式公式与-0-ulp-等价证明) 离线生成 `256 B` 表并按内容哈希去重打包入 `ConstBlob (EXT_BASE[6])`；`3.1 / 3.2b` 统筹 `LUT_SRAM` 8 槽 Bank（`0xE000 + b*16`，用低 `256 B`）跨层常驻免重复 `TMA_LOAD_2D`；`3.2c` 静态证明 `TMA_LOAD_2D(0xE000..) → SET/WAIT_EVENT(VEC) → VEC_SFU` 无竞争，并推导 `TMA_LOAD_IM2COL` 的 `ext_io_min_bytes` 与置位 `CAP_IM2COL (bit 5)`。
3. **融合顺序硬护栏（`PPU_STORE` Option A 不可颠倒级序）**：硬件冻结 `PPU_STORE` 为 **Option A（Stage 4 `Act` 严格先于 Stage 5 `ResAdd`）**，仅适用于 `ReLU(Conv) + x`。对 **`ResNet-18`**（`ReLU(Conv2(x) + x)`），`3.2a` **严禁误融为单遍 `PPU_STORE(res_add_en=1, act=RELU)`**（否则 `q = -10, x = +3` 会错算为 `+3` 而非 `0`），必须拆分为 **`PPU_STORE(res_add_en=1, act=NONE) → VEC_MAX(src, zp)`**（或 `VEC_SFU(LUT_ReLU)`）；对 **`YOLOv8s Bottleneck`**（`x + SiLU(Conv)`），须经 `PPU_STORE(res_add_en=0, act=NONE) → VEC_SFU(LUT_SiLU) → 量化对齐残差加`。
4. **`YOLOv8s` Detect Head 切分边界**：若中途因非线性或池化切碎计算图，会引入高频 `1–5 μs` Host 握手税；而末端 DFL 16-bin 解框、阈值筛选与跨类别 NMS 具动态候选框数与不规则排序特征，且算力占比不足 `0.5%`。因此将 Backbone、SPPF、PAN-FPN Neck 及 Detect Head 全部卷积分支（P3/P4/P5 末层 `Conv1×1`）聚合为唯一无环 NPU 子图（单帧 1 次 Host 握手），仅将末端 DFL / NMS 切分至尾部 `target="CPU"` 子图承接。

**结论**：上述四项边界闭合了视觉 CNN 从 ONNX 导入到 `.npub` 封装的全链路跨席位契约，详细属性表与同步证明规则冻结于 [3.2 编译器总设 §4.5](../sw/compiler/docs/3.2_compiler_overview_lld.md)。

## 5. 冻结契约与下属子文档导航

### 5.1 8 项跨模块冻结契约与演进不变量

为杜绝前端、算子库、调度主干、板端加载器与评测寻优工具之间出现隐式共享状态或穿透假设，软件全栈按 8 个正交交界面冻结跨模块契约。下表逐项界定各契约的权威载体、切分边界的设计意图（Why）以及 `SW-ECO-01..03`、`Phase 2A-2` 视觉通路与 `OPT-EVAL-AI-LOOP` 的锁定不变量。

**表 5-1：跨模块冻结契约矩阵（含 `SW-ECO-01..03`、`Phase 2A-2` 视觉与 `OPT-EVAL-AI-LOOP` 裁决）。**

| # | 契约名称 | 权威定义载体 | 边界意图（Why）与锁定不变量（含 ECO 演进） |
|---|---|---|---|
| 1 | `GraphIR` | `sw/compiler/ir/graph_ir.py` | 隔离框架解析与硬件调度；锁定拓扑无环、4D `NHWC` 视觉属性、`YOLOv8s` vs. `ResNet-18` 融合护栏、Detect Head 末层切分与双零点语义 |
| 2 | `OpContract` | `sw/compiler/ir/op_contract.py` (`5` 项白盒契约 + `TacticPool`) | 解耦算子与 `3.2b` 调度主干；**`[SW-ECO-01]`** 禁硬编码物理 `EVT` 号；**`[SW-ECO-02]`** `BufferDemand` 支持跨 BG `pong_bank_group`；**`[SW-ECO-03]`** 分离 `act_zp / relu_zp`；**`[Phase 2A-2]`** 冻结 `TensorShapeSpec.halo`、`MaxPool2d pad_val=q_min` 与 `DWConv INT32` |
| 3 | `ScheduleIR` | `sw/compiler/ir/schedule_ir.py` | 冻结时空分配与编码间真源；**`[SW-ECO-02]`** `L1Slice` 校验充要式 `(a ^ b) < (pp_xor & -pp_xor)` 与规范序（放行异相消费者 `AGU_INIT`）；**`[Phase 2A-2]`** 纳入 `LUT_SRAM` 8-Bank 驻留槽规划与 `TileSpec.act_zp` |
| 4 | `MachineIR` & `StaticGate` | `sw/compiler/ir/machine_ir.py`、`static_gate.py` | 离线证明防死锁防越界；**`[SW-ECO-01]`** 全 16 槽干涉图着色 + 向量时钟门禁；**`[Phase 2A-2]`** 增补 `LUT_SRAM` `TMA_LD → VEC_SFU` 同步无竞争校验与 `TMA_LOAD_IM2COL` 外部跨度推导 |
| 5 | `.npub` 镜像契约 | `sw/compiler/ir/npub_format.py`、`sw/runtime/core/npub_loader.h` | 离线→板端唯一物理契约；`128 B` 小端头 + `64 B` 对齐 + 双 `CRC32`；**`[SW-ECO-03]`** `0x58–0x6F` 启用 `ext_io_min_bytes[3]`；**`[Phase 2A-2]`** 视觉指令自动置位 `CAP_IM2COL (bit 5)`，`ConstBlob` 打包去重 `256 B` LUT |
| 6 | `NpuHal` 8 原语与 6 C API | `sw/runtime/include/npu_hal.h` | 屏蔽 Backend 差异；锁定 `8` 原语最小集、`64 B` `npu_ctrl_slot_t`；`submit_and_wait` 前执行全 8 槽 `O(1)` 物理围栏校验 |
| 7 | `Global CSU` MMIO & `EXT_BASE` | `arch/specs/npu_isa_v1.md §2.3`、`p1_mas_pinlist.md §3.1` | 唯一软硬件控制面 ABI；锁定 `0x0000–0x0198`、8 槽语义（含 `Slot 6 ConstBlob/LUT`）、`RW1C` 及排空期间 `STATE` 恒报 `RUN(2'b01)` |
| 8 | `OPT-EVAL-AI-LOOP` 寻优底座 | [3.2 编译器总设 §4.6](../sw/compiler/docs/3.2_compiler_overview_lld.md)、`tactic_cost_cache.py`、`scripts/eval_kernel.py` | 解耦候选搜索与编译器主干；锁定 `TacticCostCache v1.0` 7 元防陈旧复合键、原子落盘与优雅降级、三大评测模式与 `actionable_hints` JSON、`--write-cache` 零妥协准入闸门及 `--cost-cache` 确定性 `.npub` 消费 |

### 5.2 下属 L2/L3 与跨领域文档导航

**表 5-2：下属子文档与跨领域真源导航。**

| 文档路径 | 对应层级 / 领域 | 主要覆盖范围 |
|---|---|---|
| [../sw/kernels/docs/p1_kernels_lld.md](../sw/kernels/docs/p1_kernels_lld.md) | L3（`3.1`） | 算子微核、分形排布、虚拟局部事件与 `TacticPool` 注册细节 |
| [../sw/compiler/docs/3.2_compiler_overview_lld.md](../sw/compiler/docs/3.2_compiler_overview_lld.md) | L2（`3.2`） | 编译器流水线总览、核内流水算例走查与 `npuc` CLI 参考 |
| [../sw/compiler/docs/3.2a_frontend_quant_lld.md](../sw/compiler/docs/3.2a_frontend_quant_lld.md) | L3（`3.2a`） | ONNX 解析、Union-Find 聚合、融合规则与 `act_zp` 量化定界 |
| [../sw/compiler/docs/3.2b_scheduler_l1_lld.md](../sw/compiler/docs/3.2b_scheduler_l1_lld.md) | L3（`3.2b`） | 跨 BG 拼箱、`pp_xor` 充要校验、双 ACC 乒乓与代价查询 |
| [../sw/compiler/docs/3.2c_codegen_npub_lld.md](../sw/compiler/docs/3.2c_codegen_npub_lld.md) | L3（`3.2c`） | 16 槽干涉图着色、向量时钟门禁、跨度推导与 `.npub` 偏移表 |
| [../sw/runtime/docs/p1_runtime_hal_lld.md](../sw/runtime/docs/p1_runtime_hal_lld.md) | L3（`3.3`） | Host C Runtime 会话机、零信任加载器、8 槽围栏与三端 HAL 后端 |
| [project_plan.md](project_plan.md) | 顶层规划 | 里程碑、波次排期、爆炸半径与资源门控 |
| [architecture_rationale_4t_20t.md](architecture_rationale_4t_20t.md) | 顶层论证 | `GEN1_4T` 与 `GEN2_20T` 架构权衡与算力推导 |
| [../arch/specs/npu_isa_v1.md](../arch/specs/npu_isa_v1.md) | 权威 ISA 契约 | 指令编码、MMIO 寄存器位域与同步语义 |
| [chip_design_master.md](chip_design_master.md) | 芯片领域 L1 | 物理微架构、SKU 几何与面积/功耗预算 |
| [test_design_master.md](test_design_master.md) | 验证领域 L1 | `4.1–4.4` 独立盲测体系与签核矩阵 |
| [fpga_bringup.md](fpga_bringup.md) | 硬件验证 L1 | KV260 上板流程、UIO/CMA 配置与实测步骤 |
| [glossary.md](glossary.md) | 公共术语表 | 跨领域缩写、寄存器与概念统一定义 |
| [../verif/ca_model/p1_ca_model_lld.md](../verif/ca_model/p1_ca_model_lld.md) | PPA 仿真（`1.4`） | 周期精确 `CA Model` 建模规范与 Level-2 缓存产出 |

## 6. 全栈总体测试维度与双层验证防线

### 6.1 六大总体架构风险维度与量化红线

在无核内标量 CPU、无片上 SMMU 长度保护且无硬件动态记分牌互锁的 No-SU 架构下，任何量化零点漏填、乒乓进位混叠、异管道事件复用或未排空提前释放 CMA 页，在真实硅片上都会演变为永久挂死、越界踩踏宿主机内存或静默数据损坏。全栈软件验证必须先在架构层把控以下六大风险维度与可证伪量化红线，再向各 L3 模块详设与独立验证套件逐级分解。

**表 6-1：全栈软件总体测试维度矩阵。**

| # | 总体架构风险维度 | 硅片级失效后果 | 量化红线 / 验收判据 |
|---|---|---|---|
| 1 | 图变换、融合护栏与量化语义 | 融合错位（如误把 `ResNet-18` `ReLU(Conv+x)` 融成 Option A 单遍 `PPU_STORE` 或颠倒 `YOLOv8s` `SiLU` 次序）或边界错填引入偏置 | 严守 Option A 级序护栏；`Conv2D/DWConv` 填 `act_zp`、`MaxPool2d` 填 `q_min`；`LUT_SRAM` `0-ULP`；`ResNet-18` 掉点 `< 0.5%`、`YOLOv8s` `mAP` 掉点 `< 1.0%` |
| 2 | 片上时空分配与 `pp_xor` 无混叠 | `L1/ACC/AGU` 踩踏、乒乓地址进位穿透或 Bank 冲突腰斩吞吐 | `(a ^ b) < (pp_xor & -pp_xor)` 且双槽 `<= L1_MAX_LINES`（覆盖全部 `6` 种跨 BG 配对与异相消费者 `@AGU`）；水位不越物理窗口 |
| 3 | 5 管道并发、16 槽着色与 `LUT` 同步 | 异构重叠边复用同一 `EVT` 或未同步读 `LUT_SRAM` 导致误唤醒、死锁或读脏表 | 向量时钟静态证明 `0` 死锁、`0` 串扰、`#SET==#WAIT`、峰值 `<=15`，及 `TMA_LD(0xE000..) → VEC_SFU` 强偏序隔离 |
| 4 | 零信任 `.npub` 与全 8 槽 DMA 围栏 | 畸形镜像或 `TMA_LOAD_IM2COL` 跨度漏算触发无 SMMU 保护的越界 DMA 踩踏 | 双 `CRC32`、三轴协商（含 `CAP_IM2COL`）、`64 B` 对齐与全 8 槽 `ext_io_min_bytes` 负例注入 100% 拒载 |
| 5 | Cache 内存序与两阶段排空 | 缺 `DC CVAC/CIVAC` + `dsb sy` 读脏数据；未等排空释 CMA 触发 UAF | 故障注入下 `!axi_inflight_any` 前 `STATE` 恒报 `RUN(2'b01)`，先采 `fault_pc/irq_status` 后复位 |
| 6 | 跨 SKU 零重编、CA 标定与寻优底座准入 | 折叠档位漂移、陈旧或错算策略混入缓存导致整网精度/性能回退 | 同一 `.npub` 跨 `K8/K2` **`0-ULP`**；`CA` 误差 `Phase 2A-1` MAE `0.60%`、`YOLOv8s MFU >= 55%`；`--write-cache` 拦截未过闸门候选，`--cost-cache` 维持 `.npub` SHA-256 100% 恒等 |

### 6.2 20 席编制双层验证防线分工与当前客观边界

- **第一层：研发与 PPA 侧白盒自测 / 周期锚定**
  - `1.3 软件与编译器架构师`（及软件组）：执行 `GraphIR / ScheduleIR` 单元测试、`SW-ECO-01..03` 静态门禁负例拦截、`npub_loader.h` 篡改拒载测试与 `PVBackend` 功能闭环（仅证自洽，**不替代签核**）。
  - **`1.4 PPA 量化守护者`**：维护周期真源 **`CA Model`** 与 **`hw_cost_primitives.py`**，校准 `WP-18` 误差并向 Zone 1 输出只读 Level-2 `TacticCostCache`。
- **第二层：零同源独立盲测与全栈签核（Zone 4 物理隔离）**
  - **`4.1 HW DV`**：维护独立功能黄金模型 **`PV Model`** 与 **RTL 仿真验证**，校验 `CSU_SOFT_RESET` 两阶段排空、AXI `RLAST/WLAST/BRESP` 及 `pad_val` 硬件行为。
  - **`4.2 Kernel QA`**：维护算子高精度盲测与 **`scripts/eval_kernel.py`**，独立核验各微核分形位序与非对称量化误差。
  - **`4.3 Compiler QA`**：负责编译器**负面注入与最优性盲测**（基于既有 **`23/23` `CompilerError` 异常注入锚点**，与图 2-1 1:1 咬合，并随 `SW-ECO-01..03` 同步扩展 `local_evt` 干涉着色、`pp_xor` 内部翻转反例与畸形 `.npub` / 调度吞吐盲测断言）。
  - **`4.4 Sys/E2E QA`**：负责**板端 C Runtime / 全 8 槽 DMA 围栏 / 非一致性 Cache 同步 / 软复位排空全栈终验**与跨 SKU `0-ULP` 签核。
- **当前客观物理边界**：`GEN2_20T` 多核规格参数已按表 1-2 冻结，其与 `KV260_ITER3A_K4` 的完整板级实测周期归档随对应 RTL/FPGA 交付补齐；动态路由 MoE 与抢占式多租户调度留待 `Post-G2-Board` 阶段独立评审。
