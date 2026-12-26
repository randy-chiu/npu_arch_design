# 附录：Edge-AI NPU 专业术语与缩略语表（Glossary）

[TOC]

Status: **全站统一术语规范（所有设计文档中的核心英文缩写与专业名词均自动链接至此页对应词条）**
Back to: [1. 顶层架构设计](architecture_rationale_4t_20t.md) · [2. 芯片与硬件总设计](chip_design_master.md) · [3. 软件与编译器总设计](software_design_master.md) · [4. 全栈测试总设计](test_design_master.md)

---

## 一、 顶层芯片架构与模块命名

### <a id="term-npu"></a>NPU（Neural Processing Unit，神经网络处理器）
专门面向深度学习张量与矩阵计算的领域专用加速器（DSA），核心以高密度矩阵执行单元（MXU）、向量单元（VPU）与片上软件可控缓存（SRAM）构成，追求远高于通用 CPU/GPU 的每瓦特与每平方毫米算力（TOPS/W、TOPS/mm²）。

### <a id="term-npu-core"></a>NPU Core（独立计算核积木）
本芯片架构中**可整体复制的独立计算核积木**。每个 `NPU Core` 集成极轻量控制前端（无核内通用标量微核）、5 条显式异步执行管道（`TMA_LD`/`TMA_ST`/`MXU`/`PPU`/`VEC`）与统一多 Bank `L1` + 双 Bank `ACC`。Gen-1（4T）部署 1 个 `NPU Core`，Gen-2（20T）部署 4 个完全同构的 `NPU Core`。

### <a id="term-global-csu"></a>Global CSU（Global Command Stream Unit，全局命令流控制单元）
**全芯片唯一（1×）对外总控桥梁**，绝不随 `NPU Core` 数量复制。Host CPU 永远仅通过同一套 AXI-Lite MMIO 与中断接口对接 `Global CSU`；后者负责接收 `.npub` 子图描述符、维护 48-bit DDR 基址表、向 1~4 个 `NPU Core` 分发独立指令流、硬件汇聚多核 `BARRIER` 并统一上报异常与完成中断。

### <a id="term-su"></a>SU（Scalar Unit，核内通用标量微核）
传统云端/边端 NPU（如华为昇腾 Da Vinci）在每个计算核内部集成的微型通用标量处理器（通常自带 ALU、分支跳转、I-Cache 与 Scalar Buffer），用于在核内动态计算循环地址与控制流。本芯片在 4T/20T 端侧定位下**主动舍弃核内 SU**，改用 4 级硬件循环 + `@AGU` + `S0..S255` + 静态编译替代，以节省 6%–12% 核面积并消除多核 Cache 一致性验证复杂度。

### <a id="term-tma"></a>TMA（Tensor Memory Access，异步张量搬运引擎）
负责在片外 DDR / Shared L2 与核内片上 `L1` SRAM 之间执行多维跨步（Strided）、分页（Paged KV-Cache）及在线重排（`Im2Col`）张量搬运的专用引擎。在本架构中分为独立的读管道 `TMA_LD` 与写管道 `TMA_ST`。

### <a id="term-mxu"></a>MXU（Matrix Execution Unit，矩阵执行单元）
本芯片核心高密度乘加阵列（单核 `M0×K0×N0 = 16×8×16`，即 2,048 个 INT8 MAC，1.0 GHz 下提供 4.1 TOPS 峰值算力；KV260 上板可通过 `PHYS_K0=4` 参数化折叠为 `16×4×16`），原生支持标准 GEMM、入口随路 W4A8 在线反量化以及针对 LLM `M=1` Decode 的原生折叠 GEMV（`gemv_fold_en=1`）。

### <a id="term-ppu"></a>PPU（Post-Processing Unit，融合后处理写回单元）
紧接 `ACC` 累加器出口的硬件流式后处理管道。负责在 `ACC` INT32/FP32 累加结果写回 `L1` 的随路过程中，单遍流水完成 Bias 加法、反量化/重缩放（Scale/Shift）、截断饱和（INT8/FP16）、激活函数与残差累加，避免数据多绕一次 VPU 浪费片上带宽。

### <a id="term-vpu"></a>VPU / Vector（向量计算单元）
执行非矩阵类元素级与规约类算子的 SIMD 向量管道，覆盖 RMSNorm、LayerNorm、Online Softmax、双模式 RoPE、SwiGLU、GELU、动态量化、Depthwise Conv（`VEC_FMA`）及无分支谓词选择（`VEC_CMP`/`VEC_SEL`）。

### <a id="term-sfu"></a>SFU（Special Function Unit，超越函数单元）
`Vector` 管道内用于硬件加速非线性超越函数的子单元，典型包括 `exp`（指数，Softmax 核心）、`rsqrt`（平方根倒数，RMSNorm 核心）、`sigmoid`/`silu`（SwiGLU 核心）及分段多项式/查表近似引擎。

---

## 二、 片上存储、寻址与微架构控制

### <a id="term-l1"></a>L1 / Scratchpad（统一多 Bank 片上高速暂存器）
位于每个 `NPU Core` 内部的软件显式管理片上 SRAM（单核 256–512 KB，16 Banks / 4 Bank Groups，按 32B/Line 寻址），无硬件 Cache Tag 与一致性协议。借鉴高通 VTCM 思想合并了激活、权重与向量暂存，由编译器通过静态 Arena 分配器统一规划并支持 `pp_xor` 双缓冲乒乓。

### <a id="term-ibuf"></a>IBUF_A / IBUF_B（矩阵输入缓冲）
紧贴 `MXU` 输入口的硬件透明片上局部缓冲（不占 ISA 地址空间）。在 `Gen-1 4T` 中采用非对称配置：**`IBUF_A = 4 KB`**（8 块 `32×128b` `1R1W` 斜向交错同步宏，驻留 4 个 `64 B` K-切片覆盖 `K_t <= 256` 跨列零驱逐复用）与 **`IBUF_B = 2 KB`**（`2×1 KB` 双槽乒乓同步宏，承接 6D 分形连续权重与 `Iter-2B` 入口随路 `W4A8` 解包）。

### <a id="term-acc"></a>ACC（双 Bank 矩阵累加器缓冲）
紧贴 `MXU` 阵列输出与 `PPU` 输入的专用高精度（INT32/FP32）双 Bank 累加器 SRAM（默认 `32 KB = 2×16 KB`，物理地址槽 `0xC000` / `0xC800`，512-bit 读写位宽）。双 Bank 设计允许 `MXU` 向 Bank 0 累加当前 Tile 的同时，`PPU` 并行将 Bank 1 中上一 Tile 的结果后处理写回 `L1`。

### <a id="term-agu"></a>AGU（Address Generation Unit，硬件地址生成单元）
核内轻量化硬件地址步进器（本 ISA 提供 `@AGU0..7` 共 8 组）。支持在硬件循环迭代中自动按预设步长（Stride）递增地址，并支持通过 `pp_xor` 位自动翻转实现零标量指令开销的 `L1` 双缓冲乒乓寻址。

### <a id="term-csr"></a>CSR（Control and Status Register，控制与状态寄存器）
用于配置各硬件管道参数（如张量维度、步长、量化因子、48-bit 外部基址）的专用寄存器。本 ISA 采用 **6-bit 分组 Shadow CSR**（32 个已定义 + 32 个预留，48-bit 宽），在指令发射进入 5 管道 Command FIFO 时执行**按值快照**，防止后续循环修改 CSR 破坏在途指令状态。

### <a id="term-im2col"></a>Im2Col（Image-to-Column，在线卷积展开）
将二维卷积（Conv2D）的滑动窗口采样重排为二维矩阵乘法（GEMM）的经典变换。本芯片在 `TMA_LD` 侧硬件实现 `TMA_LOAD_IM2COL`（含自动 Zero-Padding），使 CNN 算子零死硅直接复用 `MXU` 矩阵阵列，避免投入 15%–25% 面积建设专用 2D 卷积硬件。

### <a id="term-event-scoreboard"></a>Event Scoreboard（显式事件同步记分牌）
位于核内前端的硬件信号量表（本 ISA 为 16 槽 × 4-bit 饱和计数器），配合 `SET_EVENT` 与 `WAIT_EVENT` 指令实现 5 条异步管道间的精确依赖同步（如 `TMA_LD` 搬完数据触发 `MXU`，`MXU` 算完触发 `PPU`），实现计算与访存 100% 重叠。

### <a id="term-raw-war-waw"></a>RAW / WAR / WAW（数据冒险类型）
并行流水线中的三类数据依赖：**RAW**（Read-After-Write，先写后读真依赖，如 `TMA_LD` 写完 `L1` 后 `MXU` 才能读）；**WAR**（Write-After-Read，先读后写反依赖，如 `MXU` 读完 `L1` 后下一轮 `TMA_LD` 才能覆盖该双缓冲槽）；**WAW**（Write-After-Write，先写后写输出依赖，如同一 `ACC` 槽被连续写入前必须等前序消费完毕）。

### <a id="term-v-mask"></a>V_MASK（向量谓词掩码寄存器）
用于实现无分支条件执行（Predicated Execution）的向量掩码寄存器。配合 `VEC_CMP` 生成掩码、`VEC_SEL` 按掩码二选一，在无通用标量跳转（`BEQ/JMP`）的情况下即可在核内高效完成 Causal Mask、ReLU 截断、Padding 边界屏蔽等规则条件逻辑。

---

## 三、 大模型（LLM）、量化与算子术语

### <a id="term-w4a8"></a>W4A8（4-bit Weight, 8-bit Activation 混合精度量化）
端侧大模型推理的黄金量化格式：模型权重以分组 **INT4**（每 32/64/128 个权重共享一个 FP16/BF16 Scale）紧凑存储于 DDR 与 `L1`，激活值保持 **INT8**，在进入 `MXU` 阵列前由硬件随路反量化为 INT8 参与乘加。相比 INT8 权重可将 DDR 权重访存体积砍半，直接使 LLM Decode 吞吐翻倍。

### <a id="term-gemm-gemv"></a>GEMM / GEMV（通用矩阵-矩阵乘 / 矩阵-向量乘）
**GEMM**（General Matrix Multiply，`[M, K] × [K, N]`）主导 CNN 与 LLM Prefill 阶段，属于计算密集型（Compute-Bound）；**GEMV**（General Matrix-Vector Multiply，`M=1`）主导单 Batch LLM Decode 阶段，属于访存带宽密集型（Memory-Bound），需硬件支持折叠映射以避免矩阵阵列利用率跌至 1/16。

### <a id="term-ttft"></a>TTFT（Time To First Token，首字延迟）
大模型收到用户 Prompt 后生成第一个输出 Token 所需的等待时间，主要由 **Prefill 阶段**的矩阵计算算力（有效 TOPS）决定。

### <a id="term-kv-cache"></a>KV-Cache（键值缓存）
LLM 自回归 Decode 阶段为避免重复计算历史 Token 的 Key/Value 投影，将每层历史 K/V 张量缓存于 DDR 中。长上下文场景下 KV-Cache 体积迅速增长，需要支持分页（Paged）或跨步动态追加访问。

### <a id="term-gqa"></a>GQA（Grouped-Query Attention，分组查询注意力）
Qwen2.5、Llama-3 等现代主流 LLM 采用的注意力机制：多个 Query Head 共享同一组 Key/Value Head，显著降低 KV-Cache 体积与 Decode 阶段访存带宽压力。

### <a id="term-flashattention"></a>FlashAttention / Online Softmax
通过将 Q/K/V 分块驻留片上 SRAM、并在分块遍历过程中动态维护局部最大值 `m` 与指数和 `l`（Online Softmax）的融合注意力算法，避免将 `O(S²)` 大小的注意力分数矩阵写回片外 DDR，是端侧高效率长序列推理的必备融合模式。

### <a id="term-rmsnorm"></a>RMSNorm（Root Mean Square Layer Normalization）
现代 LLM（Llama/Qwen 等）取代标准 LayerNorm 的归一化算子，省去均值中心化步骤，仅计算均方根倒数（依赖 `VEC` 规约 + `SFU rsqrt`）并做逐通道缩放，访存与计算均更轻量。

### <a id="term-rope"></a>RoPE（Rotary Position Embedding，旋转位置编码）
通过按 Token 位置 `seq_pos` 对 Query/Key 向量施加二维平面旋转变换（涉及 `sin/cos` 查表与奇偶/半切分重排）来注入相对位置信息的编码方式，是现代 Transformer 的标配算子。

### <a id="term-swiglu"></a>SwiGLU（Swish-Gated Linear Unit）
现代 LLM FFN（前馈网络）的主流门控激活结构：`SwiGLU(x) = SiLU(xW_gate) ⊙ (xW_up)`，需要两个并行的 Linear 投影加 `SFU SiLU` 与逐元素乘融合。

### <a id="term-moe"></a>MoE（Mixture of Experts，混合专家模型）
每个 Token 仅动态路由激活少数子网络（Expert）的稀疏大模型架构。细粒度动态路由 MoE 存在强烈的数据依赖控制流，是评估“去 SU 架构”适用边界的重要分水岭。

---

## 四、 性能评估、PPA 与芯片规模指标

### <a id="term-tops"></a>TOPS（Tera Operations Per Second，万亿次运算/秒）
NPU 峰值算力标称单位。1 个 MAC（乘加单元）每拍执行 1 次乘法 + 1 次加法 = 2 Ops，因此 2,048 MAC @ 1.0 GHz = `2,048 × 2 × 1 GHz = 4.096 TOPS`（INT8）。

### <a id="term-mfu"></a>MFU（Model FLOPs/Ops Utilization，模型有效算力利用率）
实际端到端推理吞吐折算的有效算力与硬件理论峰值算力的比值（`实际有效 TOPS ÷ 理论峰值 TOPS`）。优秀的片上流水线重叠与编译器调度可显著提升 MFU，避免“纸面算力高、实测跑不动”。

### <a id="term-ppa"></a>PPA（Power, Performance, Area，功耗、性能、面积）
芯片架构与物理设计的铁三角核心约束指标。端侧 4T–20T 芯片的所有架构取舍（如去 SU、统一 L1、随路 W4A8）最终都必须落到可量化的 PPA 净收益上。

### <a id="term-kge-mge"></a>kGE / MGE（千门等效 / 百万门等效，Gate Equivalent）
独立于具体工艺节点尺寸的逻辑与 SRAM 面积通用衡量单位，1 GE 通常定义为当前工艺库中一个标准 2 输入与非门（NAND2）的面积。`1 MGE = 1,000 kGE`。

### <a id="term-ltp"></a>ltp / ltp -noff（Longest Topological Path，最长组合逻辑路径深度）
Yosys 综合器输出的组合逻辑级数指标（`-noff` 表示仅统计触发器之间纯组合逻辑门级数，不跨时钟沿）。用于硅前早期评估主频收敛风险：本项目 `Gen-1 4T @ 1.0 GHz` 设定全片门禁 `ltp <= 120`、核心算术数据通路内控 `<= 90`。

### <a id="term-ii"></a>II（Initiation Interval，流水线发射间隔）
衡量硬件流水线或软件循环稳态吞吐的核心指标，定义为**连续两次新任务/新元素进入流水线之间间隔的时钟周期数**。`II = 1` 表示流水线每个时钟周期都能吞吐 1 笔满宽数据（无气泡满速）；`II = 4` 表示每 4 拍才能推进 1 笔。

---

## 五、 多核互联、总线与系统架构

### <a id="term-tp-dp"></a>TP / DP（Tensor Parallelism 张量并行 / Data Parallelism 数据并行）
Gen-2（20T 四核）的两大核心并行模式：**TP4（张量并行）**用于 7B–10B LLM，把单个大矩阵的权重按列/行切分到 4 个 `NPU Core`（每核只读 1/4 权重），输入激活经 Shared L2 一次广播给 4 核，算完通过 `BARRIER` 同步汇总；**DP4（数据并行）**用于多路视觉摄像头，4 核各独立处理一路视频帧。

### <a id="term-noc"></a>NoC / Broadcast NoC（片上网络 / 广播片上网络）
连接多核 `NPU Core`、`Shared L2` 与片外 DDR 控制器的片上互联总线。Gen-2 的 **Broadcast NoC** 支持单次读请求将同一份激活数据同时广播送达 4 个 `NPU Core`，防止 TP4 模式下激活重复读取导致 4× 带宽浪费。

### <a id="term-axi"></a>AXI / AXI4 / AXI-Lite（高级可扩展接口总线）
ARM AMBA 标准片上互联协议。本芯片中 **AXI-Lite** 用于 Host CPU 访问 `Global CSU` 的低速控制面 MMIO 寄存器；**AXI4** 用于 `NPU Core` `TMA` 与 DDR/L2 之间的高带宽突发数据面传输。

### <a id="term-burst"></a>Burst / INCR16（AXI4 突发传输 / 16 拍递增突发）
AXI4 协议中主设备发出**一次**起始地址命令（`AR` 读请求或 `AW` 写请求），随后连续传输多笔地址递增数据的机制，用于摊薄地址通道握手与总线仲裁开销。`INCR16` 表示一次递增突发连续传输 16 个 `beat`（4T 256-bit 总线上单次 `INCR16` 搬运 `16 × 32 B = 512 B`）。

### <a id="term-beat"></a>Beat（AXI4 单拍数据握手传输）
一次 AXI4 `burst` 内部，在**单个时钟周期**内经数据通道（`R` 或 `W`）完成的一次满总线位宽有效握手（`VALID && READY`）。在 `Gen-1 4T` 的 256-bit 总线上 `1 beat = 32 B`，在 KV260 128-bit 总线上 `1 beat = 16 B`。

### <a id="term-outstanding"></a>Outstanding（总线在途事务深度，如 16-Outstanding）
主设备在尚未收到前序请求的返回数据（`RLAST`）或写应答（`BRESP`）之前，允许预先连续发出的最大未完成 AXI4 事务总数。提升 `Outstanding` 深度（如 `TMA_LD` 升至 `16-Outstanding`）可把外部 DDR 数十拍的往返访问延迟完全隐藏在流水线中，避免总线空等。

### <a id="term-cyc-per-beat"></a>cyc/beat（每数据节拍平均周期数）
衡量总线实际有效利用率的吞吐指标，即完成每 1 个 `beat`（满位宽单拍数据）平均消耗的时钟周期数。理想总线满速为 **`1.00 cyc/beat`**（100% 带宽利用率）；`2.13 cyc/beat` 表示超一半时间总线在空等；`~1.05 cyc/beat` 表示带宽利用率已逼近 `95%`。

### <a id="term-bresp"></a>BRESP（AXI Write Response，写响应信号）
AXI4 协议中从设备（DDR/L2 控制器）返回给主设备（`TMA_ST`）的写事务落盘确认信号。本芯片的 `BARRIER` 指令必须等待所有在途 `TMA_ST` 事务收齐 `BRESP` 后才放行，确保多核间数据全局可见。

### <a id="term-mmio"></a>MMIO（Memory-Mapped I/O，内存映射寄存器接口）
将硬件控制寄存器（如 `Global CSU` 的任务提交队列、基址表、状态寄存器）映射到 Host CPU 物理地址空间的通信机制，CPU 驱动通过普通内存读写指令即可下发 NPU 任务。

### <a id="term-barrier"></a>BARRIER（多核硬件屏障同步）
用于多核协同的全局同步原语。各 `NPU Core` 执行到 `BARRIER` 时先等本地 `TMA_ST` 收齐 `BRESP`，再向 `Global CSU` 上报到达信号，待参与本次任务的全部核到齐后由 `Global CSU` 统一释放继续执行（4T 单核下退化为本地内存栅栏）。

---

## 六、 编译器与软件栈术语

### <a id="term-isa"></a>ISA（Instruction Set Architecture，指令集架构）
连接芯片硬件微架构与软件编译器的最高法律契约。本芯片采用 64-bit 定长正交原语 ISA（v1.0 共 39 条指令），在设计早期冻结后供硬件 RTL 与软件编译器并行开发。

### <a id="term-ssot"></a>SSOT（Single Source of Truth，单一真源 / 唯一事实源）
跨团队软硬件协同的工程原则：**任何共享规格或接口定义全仓库只允许在一个权威机器可读文件中维护一次**，所有下游产物均由此自动生成或直接引用，杜绝“改了一头、忘了另一头”的接口漂移。在本项目中，硬件/ISA 侧真源为 `arch/configs/npu_isa_v1.jsonc`、`arch/configs/npu_sku_params.jsonc` 等（由脚本自动生成 RTL `.svh`、C 驱动 `.h`、编译器与验证模拟器 `.py`）；软件接口侧真源为 `TileSpec` / `.npub` Schema 定义及 `sw/runtime/include/npu_hal.h` 等权威契约文件。任何团队不得手工拷贝硬编码。

### <a id="term-tiling"></a>Tiling（分块切分）
因片上 `L1` SRAM（256–512 KB）远小于完整神经网络张量，编译器必须将大矩阵/特征图切分为适配 `L1` 容量的多个小块（Tile），并通过循环与双缓冲分批搬入计算。

### <a id="term-licm"></a>LICM（Loop-Invariant Code Motion，循环不变量外提）
经典编译器优化 Pass：将硬件循环内部值不随迭代变化的常量配置（如只读 CSR 设置）提取到循环外部执行，减少循环体指令条数与发射开销。

### <a id="term-loop-peeling"></a>Loop Peeling（循环剥离）
针对软件流水线（Prologue 预取 + Steady-State 稳态重叠 + Epilogue 排空）或非整除尾块，将循环首尾迭代单独剥离出来生成的编译技术，是在无条件跳转指令下消除循环体内分支判断的关键手段。

### <a id="term-npub"></a>.npub（NPU Binary，离线编译二进制产物）
本芯片离线编译器输出的可执行模型包格式（唯一权威 Schema 冻结于 `sw/compiler/ir/npub_format.py` 与 `sw/runtime/include/npu_npub.h`）。当前版本由 **128B 固定文件头（`NpubHeader`：`magic="NPUB"`、`isa_major/minor`、`req_cap_mask`、各段偏移与长度、`arena_size/kv_size`、`header_crc32`、`payload_crc32` 及 `reserved[40]` 供未来 Multi-Entry 扩展）** 紧接 **64B 对齐的三大载荷段（`CmdStream` 64-bit 指令流、`WeightBlob` 分形打包权重、`ConstBlob` 常量）** 构成，经 Header 与 Payload 双 CRC32 验真加载。

### <a id="term-nd-nz"></a>ND / NZ（自然格式 / 分形重排权重布局）
**ND** 为常规行主序多维张量布局；**NZ**（Fractal Z-order / Macro-Tile 分形布局）是在离线编译阶段按 `MXU` 硬件阵列的 `[K_tile, N_tile]` 消费顺序预先重排好的权重存储格式，使运行期 `TMA_LD` 可用连续大突发（Burst）零转置直接喂给矩阵阵列。

---

## 七、 竞品架构专有术语

### <a id="term-vtcm"></a>VTCM（Vector Tightly Coupled Memory，高通统一紧耦合内存）
高通 Hexagon HTP 中的统一多 Bank 片上 Scratchpad（典型 4–8 MB），由标量 DSP、HVX 向量引擎与 HMX 矩阵引擎共享，是本芯片统一 `L1` SRAM 设计的核心灵感来源。

### <a id="term-vliw"></a>VLIW（Very Long Instruction Word，超长指令字）
将多条独立标量/向量操作静态打包进一条超长指令包并同时发射的处理器架构（如高通 Hexagon DSP），硬件译码相对简单但编译器打包与调度极其复杂。

### <a id="term-imt"></a>IMT（Interleaved Multi-Threading，交错多线程）
高通 Hexagon DSP 采用的硬件多线程技术：多个硬件线程逐拍轮流发射指令，以此隐藏长流水线与访存延迟，但伴随较重的上下文寄存器堆开销。

### <a id="term-cmx"></a>CMX（Connection Matrix SRAM，Intel NPU Tile 本地内存）
Intel NPU4（Lunar Lake）中每个 NCE Tile 内部配备的 **1.5 MB** 局部高速 SRAM（6 Tile 全芯片合计 **9 MB CMX**），供该 Tile 内的 1× DPU 矩阵引擎与 2× SHAVE 向量核共享。

### <a id="term-dpu"></a>DPU（Data Processing Unit，Intel NPU 矩阵处理单元）
Intel NPU 架构中每个 NCE Tile 内的固定功能张量/矩阵计算引擎（含 MAC 阵列与 PPE 后处理引擎），通过硬件描述符驱动。

### <a id="term-shave"></a>SHAVE（Streaming Hybrid Architecture Vector Engine）
Intel NPU（源自 Movidius）每个 NCE Tile 内嵌的可编程 VLIW 向量 DSP 核（Lunar Lake 每 Tile 2× SHAVE，全芯片 12×），用于处理 DPU 无法覆盖的非线性/自定义向量算子，但需要独立于 DPU 的第二套编译工具链。

### <a id="term-leonnn"></a>LeonNN（Intel NPU 固件控制核）
Intel NPU4 中位于 NPU IP 内部、NCE Tile 阵列之外的片上固件微控制器（RISC uP，驱动沿用 LeonNN 命名），负责解析 Host 任务并调度 6 个 NCE Tile 的协同执行。

### <a id="term-rocc"></a>RoCC（Rocket Custom Coprocessor，RISC-V 协处理器接口）
UC Berkeley Rocket Chip 生态中用于将自定义加速器（如 Gemmini）紧耦合到宿主 RISC-V CPU 的标准协处理器接口，主核经 RoCC 逐条发射张量宏指令，加速器内部通过解耦队列异步流水执行。

### <a id="term-csb"></a>CSB（Configuration Space Bus，NVDLA 配置空间总线）
NVIDIA 开源加速器 NVDLA 中 Host CPU 用于写入硬件模块 Ping-Pong 配置寄存器组的轻量控制总线。

---

## 八、 验证与上板术语

### <a id="term-bit-exact"></a>Bit-Exact（逐比特一致验证）
要求软件黄金参考模型（Golden Model）、功能指令模拟器（ISS）、周期精确模拟器（CA）、硬件 RTL 仿真以及 FPGA 实测输出在每一个二进制比特位上完全一致的最高验证标准。

### <a id="term-mas"></a>MAS（Micro-Architecture Specification，微架构详细设计规范）
介于顶层 ISA 与 RTL 编码之间的模块级硬件设计蓝图，精确定义端口信号、状态机（FSM）、流水级数、FIFO 深度、背压握手与异常处理。

### <a id="term-rtl"></a>RTL（Register-Transfer Level，寄存器传输级代码）
用 Verilog/SystemVerilog 编写的可综合硬件电路描述，精确刻画每个时钟周期内寄存器间的数据传输与组合逻辑运算。

### <a id="term-dff"></a>DFF / Flip-Flop（触发器 / 同步寄存器）
数字电路中最基本的同步存储单元，**仅在时钟上升沿（类似软件的固定帧率 tick）采样一次输入并锁存到下一个时钟周期**。时序行为完全确定，是构建硬件流水线、状态机和片上寄存器的标准积木。

### <a id="term-dlatch"></a>Latch / `$_DLATCH`（锁存器 · 综合门禁红线 `0 $_DLATCH`）
与只在时钟沿采样的 DFF 不同，**Latch（锁存器）只要使能电平为高就会持续透明透传输入**。在手写 RTL 时，绝大多数 Latch 都是组合逻辑 `if / case` 分支漏写 `else` 或 `default`（类比软件中未初始化局部变量）而**意外综合出来的电路 Bug**，会导致毛刺传播、时序分析失效与芯片功能不稳定。`$_DLATCH` 是开源综合工具 Yosys 内部的锁存器原语名称，因此 **`0 $_DLATCH`（零锁存器）** 是硬件可综合签核的硬红线。

### <a id="term-mem-v2"></a>`$mem_v2`（Yosys 同步存储宏原语）
开源综合工具 Yosys 识别出“标准同步读写、无异步复位”的片上存储阵列后保留的抽象存储原语。保留为 `$mem_v2` 意味着流片时可直接映射为高密度 Foundry SRAM 宏（FPGA 上映射为 BRAM / URAM / RAM32M）；反之，若因代码写法不规范（如给大数组加异步复位或异步组合读）导致综合器将其打散成成千上万颗普通触发器（日志出现 `Replacing memory`），就叫“**SRAM 退化为 FF**”，会导致面积暴涨数倍。

### <a id="term-bram-ram32m"></a>BRAM36 / URAM / RAM32M（Xilinx FPGA 片上存储资源）
KV260（Xilinx UltraScale+ FPGA）上三种不同粒度的片上存储硬核：**`URAM`**（单块 36 KB，大容量，用来映射 256 KB L1）、**`BRAM36`**（单块 4.5 KB / 36 Kb，中容量，用来映射 32 KB ACC 等，全芯片数量有限需省着用）、**`RAM32M`**（用普通逻辑查找表 LUT 实现的 32 深度超小分布式 RAM，非常适合映射 4 KB `IBUF_A` 这种 32 深小缓冲，不消耗一颗宝贵的 BRAM36）。

### <a id="term-wns"></a>WNS（Worst Negative Slack，最差负时序裕量）
芯片/FPGA 静态时序分析（STA）的核心达标指标，定义为“目标时钟周期 − 最长组合路径实际延迟”。**`WNS >= 0`** 表示电路在目标主频（如 KV260 200 MHz）下全部路径都能按时稳定算完、时序收敛；`WNS < 0` 表示主频跑不上去（违例），必须拆拍或降频。

### <a id="term-dut"></a>DUT（Device Under Test，待测硬件设计）
在 RTL 仿真或 FPGA 验证中被测试的目标硬件电路（如单个模块、单颗 `NPU Core` 或完整的 `Global CSU + 4× NPU Core` 芯片顶层）。

### <a id="term-isg"></a>ISG（Instruction Stream Generator，统一指令与激励生成器）
面向处理器/NPU 核级验证的带约束随机出题器，按 ISA 规范与内部虚拟状态账本（L1 有效区间、Event 槽、CSR 状态）自动生成合法（或定向异常）随机指令流、极值张量数据与总线背压激励。

### <a id="term-scb"></a>SCB（Scoreboard，记分板）
芯片验证中的自动裁判与乱序销账比对器：接收 Golden 参考模型的预期结果与 Monitor 从 DUT 引脚抓取的实际输出，按 `(addr, size)` 或事务 ID 逐 bit 核对，并在仿真结束时检查是否存在漏写、多写或挂起事务。

### <a id="term-uvm"></a>UVM（Universal Verification Methodology，通用验证方法学）
*行业对比参考术语（本仓实际采用纯 C++17 Verilator Harness + Python 3 标准库 `unittest`，不引入 UVM）*。运行在 SystemVerilog 之上的行业标准硬件验证框架，统一定义了 Driver、Monitor、Scoreboard、Sequencer 等组件接口，广泛用于大厂商业 EDA 验证平台。

### <a id="term-cocotb"></a>cocotb（Coroutine-based Cosimulation Testbench）
*行业对比参考术语（本仓实际采用纯 C++17 Verilator Harness `npu_sim_bridge.cpp` + Python 标准库 `unittest`，以规避跨 VPI 性能税，不依赖 cocotb）*。开源 Python 协程硬件验证框架，常用于轻量 RTL 协同仿真。

### <a id="term-verilator"></a>Verilator
开源高速 Verilog/SystemVerilog 仿真器，将可综合 RTL 代码静态编译为高度优化的本地 C++ 程序执行，仿真速度比解释型免费仿真器快数十至上百倍。

### <a id="term-vpi"></a>VPI（Verilog Procedural Interface，仿真器 C 接口协议）
硬件仿真器与外部语言（如 cocotb 的 Python 进程）之间读写信号引脚和监听时钟沿的标准 C 语言接口。高频逐拍跨 VPI 采信号会显著拖慢仿真，因此应尽量在粗粒度事务边界（如 AXI 握手或中断）触发 Python 回调。

### <a id="term-pv-model"></a>PV Model（Programmer's View Model，行为级黄金参考模型）
脱离电路连线与时钟周期、严格按 ISA 规范用纯 Python 实现的 Bit-Exact 行为级模拟器，既用于预检 ISG 指令流合法性，又作为 SCB 核对 RTL 仿真输出的标准答案（Golden）。

### <a id="term-pyvsc"></a>PyVSC（Python Verification Stimulus and Coverage）
*行业对比参考术语（本仓实际采用纯 Python 确定性状态账本 `npu_isg.py` + `verilator_coverage` 采集真实覆盖率，不依赖 PyVSC）*。开源 Python 约束随机与功能覆盖率库。

---

## 九、 性能建模、软件契约与项目治理术语

### <a id="term-ca-model"></a>CA Model（Cycle-Accurate Model，周期精确性能模型）
由架构 `1.4` 席位维护的独立周期级性能模拟器（`verif/ca_model/`）。它按芯片微架构规范解码 `.npub` 指令流，仿真 5 条异步管道并发、L1 16-Bank 冲突仲裁、AXI4 4KB 拆包与全引擎流水拍数（**不计算真实张量数值**），并通过与底层 Verilator 真实 RTL 的硬件 PMU（`CSU_PERF_CYCLE / PIPE_BUSY[0..4]`）盲测校准（`Iter-1` 均值 `3.08%`，`Phase 2A-1` 实测均值 `0.60%` / 最大 `3.73%`），在毫秒级支撑编译器寻优、AI 自动微核搜索与 PPA 预研。

### <a id="term-roofline"></a>Roofline（屋顶性能上限模型）
衡量芯片算子性能的物理天花板模型：以芯片峰值算力（Compute-Bound，水平屋顶）与有效片外内存带宽（Memory-Bound，斜坡屋顶）的较小值定义任意算子形状的理论最短耗时 $T_{\text{roofline}} = \max(T_{\text{comp}}, T_{\text{mem}})$，并输出实测达成率 `% of Roofline`，用于判断算子当前是受算力还是受带宽限制。

### <a id="term-fp64-fraction"></a>FP64 / Fraction（独立双精度与精确有理数数学真值引擎）
独立算子/编译器测试团队（`4.2 / 4.3 / 4.4`）在不引入任何 NPU 指令集、编译器或 `PV Model` 代码的前提下，直接用 Python 原生 64-bit 双精度浮点（`float`，53-bit 精确尾数）与标准库无限精度分数（`fractions.Fraction`，用于精确验证整数重缩放 $\frac{v \cdot s}{2^{\text{shift}}}$ 的 `RNE/RTZ` 舍入）编写的纯数学参考引擎（如 `verif/kernel_qa/fp64_golden.py`），专门用来打破“PV 与 RTL 同时把硬件规范理解错”的同源共错盲区。

### <a id="term-0-ulp"></a>0-ULP（Zero Unit in the Last Place，零最低位误差）
数值比对中最高精度的量化判据，表示两个结果在最低有效位（LSB）上误差严格为 `0`（对定点 `INT8/INT32` 等价于逐比特完全一致 Bit-Exact）。

### <a id="term-op-family"></a>OpFamily / Contract v2（五项白盒算子契约 v2）
由架构 `1.3` 席位冻结于 `sw/compiler/ir/op_contract.py` 的跨模块接口契约（连接 `3.1` 算子库与 `3.2b/3.2c` 编译器），包含 5 项白盒查询接口（几何/归约属性与 `role_specs`、Layout/Dtype 与权重打包回调、N 维资源清单与 6 维 `TacticBudget` 预算校验、基于共享原语库与 CA 缓存的策略报价、PPU 融合与多核切分声明），支持未来 4D Conv+Halo、2-Pass Online Softmax 与 Attention 零侵入接入。

### <a id="term-tactic-pool"></a>TacticPool（两档算子策略池）
`3.1` 算子库对外暴露的可插拔策略注册池，分为 **Tier-1（通用任意 Shape 保底策略，确保永不报错）** 与 **Tier-2（针对热点 Shape 的极致特化策略池）**。未来 AI Agent 可通过 `@register_tactic` 零侵入向 Tier-2 注册自动生成的高性能微核，由编译器与 `TacticCostCache` 自动择优。

### <a id="term-tactic-cost-cache"></a>TacticCostCache（二级实测代价缓存）
连接白盒评测工具（`scripts/eval_kernel.py`）与编译器调度器（`3.2b`）的持久化实测周期缓存。调度器择优时优先查询 `TacticCostCache` 中经 `PVModel / CA Model` 验证通过的实测周期（二级实测代价），仅在缓存未命中时回退至解析公式（一级估算代价），形成可闭环的自动算子寻优底座。

### <a id="term-eco"></a>ECO（Engineering Change Order，工程变更单）
针对已冻结设计规格或跨栈契约发起的正式变更流程。在本项目中分为两类：**`[CONTRACT-ECO]`**（跨模块/跨栈接口或 SSOT 规格升级，如 `[CONTRACT-ECO-21C-04]` 将 `IBUF_A` 从 `2 KB` 扩至 `4 KB`）与 **`[DESIGN-ECO]`**（实现期发现物理硬边界或设计疏漏后，先修订重冻设计文档再改代码的单向回溯机制）。

### <a id="term-tensor-binding"></a>TensorBinding（统一片上张量驻留绑定）
替代早期分散布尔开关（如 `a_in_l1 / out_to_ddr`）的声明式张量位置抽象，统一描述每个算子输入/输出当前驻留在 `L1` 还是 `DDR`、是否已由上游预载（`already_loaded`）及算完是否留驻片上供下游消费（`keep_in_l1`），驱动跨层条带级联与多消费者共享 L1。

### <a id="term-sync-anchor"></a>SyncAnchor / KernelSegment（显式同步锚点与微核代码段）
`3.1` 算子库向 `3.2c` 静态链接器交付的标准代码段结构：`KernelSegment` 包含符号指令流、块内已占事件槽及显式标注的 `SyncAnchor`（写明每个 L1 缓冲读/写起止位置与循环深度 `loop_depth`），让 `3.2c` 无需反向猜代码即可在循环外安全缝合跨块同步事件。

### <a id="term-ptq-qat-qdq"></a>PTQ / QAT / QDQ（训练后量化 / 量化感知训练 / 伪量化节点）
**PTQ**（Post-Training Quantization）指模型训练完成后，离线用少量代表性校准样本（`--calib-json`）统计激活分布并定标；**QAT**（Quantization-Aware Training）指训练期即插入模拟量化节点（**QDQ**：`QuantizeLinear → DequantizeLinear`）以学习抗量化权重，编译器 `3.2a` 原生支持识别 QDQ 锁定刻度直通。

### <a id="term-dec-krn-sched"></a>DEC-I2-KRN-SCHED-BOUNDARY（算子库与编译器调度边界架构决议）
本项目记录于 [项目管理活看板 · Open Backlog](project_plan.md#5-活跃迭代与-open-backlog) 的核心架构拍板编号：正式确立 `3.1` 算子库与 `3.2` 编译器采用类比 **`GCC/ld ↔ libc`** 的解耦边界——编译器 `3.2b/3.2c` 专注通用全局调度、L1/DDR 规划与静态 0 死锁链接，算子库 `3.1` 专注通过 5 项白盒契约（`OpFamily`）与两档策略池（`TacticPool`）封装单块微核实现，已在 Iter-1 v2.2/v2.3 全量实装落地。

### <a id="term-g2-dual-gate"></a>G2-Sim / G2-Board（仿真闭环与实板核销双门禁）
为解耦本地仿真主线与开发板硬件采购周期设立的双重里程碑门禁：**`G2-Sim`** 在开发机本地用 Verilator RTL + C Runtime + 全仓自动化回归与覆盖率闭环签核；**`G2-Board`** 在 Kria KV260 实体开发板到货后并行核销真实 `/dev/uio0` 中断、CMA 内存与 ARM 硬件 Cache 一致性。
