# Golden Exemplars: Deep First-Principles Explanation vs. Shallow Skeleton Anti-Patterns

> **使用声明（校准深度，严禁生搬模板）**：本文件收录的具体案例仅用于校准“第一性原理推导深度、跨层因果闭合与分层配图颗粒度”的合格水位线。**不同硬件、编译器、运行时与验证模块面临的物理瓶颈各不相同，执笔与评审时严禁机械套用下述案例中的特定算例结构、位宽或存储分块形式，必须从本模块自身真实硬约束与上游契约出发独立推导。**

> **版式声明（v3.8）**：Pattern 1–5 的 GOOD 段只用于校准**推导深度**；其引用块为节省篇幅写成了长段，**正式文档的版式一律按 SKILL.md 第零节递归三段式与第二节第 7 条执行**（一段一论点、公式独立成块、术语首现即定义、治理元数据入附录）。

## Pattern 0: Recursive "Goal → Analysis → Conclusion" Skeleton & Human Readability

以一个假想的 DMA 搬运引擎子模块为例（仅示范组织方式，严禁照搬到具体模块）。

### BAD (Complete but Unreadable — Rejected)
> **DMA 引擎（`dma_ctrl.sv` / `ECO-07` / Wave 4 目标态）**：`desc_fifo` 深 16，`ar_issue` 按 `outstanding<=8` 发 `INCR16`，`rid` 乱序回填 `rob[0..7]`，当前 Iter-1 仍为 `outstanding=4`（见 `TC-DMA-03`），满足 $T=\lceil B/32\rceil+16$ 且 $BW_{eff}=B/(T\cdot 32)$，较旧方案提升 37.5%，彻底消除气泡！

*Why this fails*: 目标（搬什么、从哪到哪、为什么难）没讲；`outstanding`、`rob` 未定义即使用；友商方案与取舍缺失；两个公式挤在一句里不解释符号；治理编号与当前/目标态混在正文；情绪化收尾。

### GOOD (Recursive Three-Part, One Idea per Paragraph — Target Bar)
> **目标**：本节要解决“如何让片外 DDR 到片上 SRAM 的搬运吃满总线带宽”。输入是上游下发的搬运描述符（源地址、目的地址、字节数），输出是写入片上 SRAM 的数据和完成事件。本节不负责地址合法性检查（由上游保证）。硬约束是 DDR 单次访问延迟约 16 拍，而总线每拍只能传 32 B。
>
> **分析**：如果一次只发一笔请求、等数据回来再发下一笔，每笔都要白等 16 拍，小块搬运时带宽利用率不到一半。业界有两种做法：……（对比表 + 反转条件）。我们选择“允许多笔请求在途”（outstanding，即已发出但数据尚未返回的请求数）。在途数取多少，用下式估算：
> $$N_{\text{outstanding}} \ge \frac{T_{\text{latency}}}{T_{\text{burst}}}$$
> 其中 $T_{\text{latency}}$ 是 DDR 往返延迟，$T_{\text{burst}}$ 是一笔突发占用总线的拍数。代入 16 拍和 2 拍，得到至少 8 笔。（随后配时序图，逐拍走查 8 笔请求如何填满空档；遇到“乱序返回怎么办”这个子问题，再按目标 → 分析 → 结论递归展开一层。）
>
> **结论**：在途深度定为 8；乱序数据由重排缓冲按请求号归位；稳态带宽利用率在 4 KB 块上达到 94%。当前实现与目标态的差异见附录 C。

## Pattern 1: Defining Non-Obvious Mechanisms & Cross-Module Coupling (L1 / L2)

### BAD (Shallow Skeleton — Rejected)
> 编译器拆分为 `3.2a`（前端量化，输出 `GraphIR`）、`3.2b`（全局调度，输出 `ScheduleIR`）、`3.2c`（静态链接，做同步证明并输出 `.npub`）。通过 `op_contract.py` 的 5 个白盒契约与 `3.1` 算子库解耦，新增 Tier-2 策略对 `3.2b` 0 改动。详见各子文档。

*Why this fails*: Leaves "同步证明" undefined; gives 1-line slogans for 3 subsystems; never explains **why** the compiler and kernel library must couple or **why** those exact 5 APIs + 1 emission exit are necessary and sufficient.

### GOOD (First-Principles Depth — Target Bar)
> **为什么编译器与算子库既不能黑盒隔离，也不能硬编码绑死？**
> 在带硬件大 Cache 的通用处理器上，编译器只需把图节点映射为类似 `cuBLAS` 的黑盒函数调用，片上数据驻留由硬件自动管理。但本 NPU 只有 256 KB 显式软件管理的 L1 SRAM 与 `2×16 KB` 双 Bank 累加器（`ACC`）：如果 `3.1` 算子微核对编译器完全黑盒，全局调度器 `3.2b` 就不知道某个候选分块需要占多少 L1 Bank Group、是否会撑爆 16 KB `ACC`、权重按什么顺序排布，因而无法做跨层 L1 驻留；反过来，如果把分块指令序列直接写死在 `3.2b` 调度器里，每新增一种 Tier-2 微核或 `2-Pass Online Softmax` 都要改全局调度器主干。因此 `op_contract.py` 冻结了“5 项白盒查询契约 + 1 个单 Tile 发射出口 `emit_segment`”，逐一闭合“融合匹配 → 分形权重打包 → 6 维硬件预算裁剪 → 两级代价择优 → 带 `SyncAnchor` 局部指令段发射”。

## Pattern 2: Diagram-Backed Spatial/Temporal Flows & Worked Numerical Examples for Complex Algorithms

### BAD (Pure Text Summary Without Spatial/Timeline Diagram or Algorithm Math — Rejected)
> 以 `mlp_16x64x64_res` 走查：`3.2a` 完成尾融合与量化；`3.2b` 规划为 `(16, 64, 64)` 并调用 `pack_weights` 执行 6D 分形重排产出 `9,216 B`；`3.2c` 缝合 `EVT 12/7/8` 并消除 2 条 CSR，最终产出 66 条指令（528 B）、总长 9,920 B。

*Why this fails*: A cold-start reader cannot visualize how a `64×64` matrix becomes a `6D` fractal stream, why `9,216 B` equals `4,096×2 + 512×2`, how the 4 L1 Bank Groups (`BG0..BG3`) and 2 `ACC` banks hand off data without touching DDR, or how 5 asynchronous pipelines synchronize via `EVT[0..5]` vs `EVT[6..14]`. Pure prose without a spatial/timeline diagram and step-by-step arithmetic forces the reader to guess.

### GOOD (Dedicated Diagram + Step-by-Step Worked Numerical Derivation — Target Bar)
> **配专属全景图（`compiler_e2e_mlp_walkthrough.svg`）+ 逐步数值推演**：
> 1. **`3.2a` 图融合与定点乘移位参数推导**：对照图 3-2 ①，原始 4 节点折叠为 2 个 `OpNode`。以层 0 输出通道 `c` 为例，浮点等效缩放比 $M_c = (s_X \cdot s_{W1,c}) / s_{\text{relu1}}$ 被定点化为 $M_c \approx \text{scale\_u16}[c] \cdot 2^{-\text{shift\_u8}}$：当 `shift_u8 = 26` 时，各通道 `scale_u16[c]` 落在 `54292..58567`（接近 $2^{16}-1=65535$ 满量程以最大化有效尾数位宽），硬件 `PPU` 执行 `(acc_i32 + bias_i32) * scale_u16[c] >> 26` 并按 `RNE` 舍入加 `zp_i16` 后饱和截断为 `INT8`。
> 2. **`6D` 分形权重切块算法双尺度数值推演（对照图 3-2 ②）**：单层权重 `W1` 原始形状为 Row-Major `(K=64, N=64)`（`4,096 B`）。在原始 Row-Major 下，单行 `64 B` 横跨 4 个列块，`Line 0 (32 B, Sub-Bank 0)` 混装 `n_sub=0 (16 B)` 与 `n_sub=1 (16 B)`，同列块 `k=0` 与 `k=1` 被隔开 `48 B`。`pack_fractal_weight_int8` 按 `(n_mac, k_mac, k_sub, n_sub, K0=8, N0=16)` 双尺度重排：① **微观拼 Line**：抽掉其他列块后，单个 `8×16 = 128 B` 微块内每 2 个相邻 `16 B` `K` 子行头尾拼成 1 条 `32 B` Line（`Line+0..3` 恰好分布于 `Sub-Bank 0..3`），使 `MXU M4` 端口 `1 拍` 即可零冲突组读 `1024-bit` 入 `ibuf_b_buf` 并经硬连线直喂 `mac_pe`（微块内无需转置）；② **宏观排布**：因每个 `128 B (4 Lines)` 微块自身已 `4-Line` 对齐（`addr[1:0]==00`），宏块内无需沿 `K` 强拼同列块，而是按**外层 `k_sub = 0..7`、内层 `n_sub = 0..3`** 依次排布 `8 × 4 = 32` 个微块（`32 × 128 B = 4,096 B`），`MXU` 沿 `K` 推进时按 `b_k_stride = 4 × n_tiles = +16 Lines` 跨步跳读仍全程零 Bank 冲突；尾部紧跟 `per_channel` 64 通道参数表 `bias_i32[64](256 B) + scale_u16[64](128 B) + zp_i16[64](128 B) = 512 B`，两层拼接闭合为 `WeightBlob = 9,216 B`（`per_tensor` 下仅附 `256 B` `bias_i32[64]`，两层合计 `8,704 B`）。
> 3. **Joint DP 跨层驻留代价决策与 4-BG 空间布局（对照图 3-2 ③）**：中间张量 `relu1_out` 仅 `16×64 = 1,024 B`（`32 Lines`）。若落盘 DDR 再读回，需额外付出 `TMA_ST (32+16=48 cyc) + TMA_LD (32+16=48 cyc) = 96 cyc` 及约 `2 × 1,024 B × 20 pJ/B ≈ 41 nJ` 片外搬运能耗；留在 `BG2[4096..4128)` 则 DDR 流量为 `0 B`（`arena_size = 0 B`）。同时 Tile 0 用 `ACC_BANK0`、Tile 1 切 `ACC_BANK1`，避免两层在单口 ACC 上串行等待。
> 4. **5 管道向量时钟与跨段事件缝合走查（对照图 3-2 ④）**：块内 `TMA_LD -> MXU -> PPU -> TMA_ST` 用 `EVT[0,2,3,4]` 同步；跨 Tile 边界上，`3.2c` 比对两段 `SyncAnchor` 发现在 `BG2[4096..4128)` 上存在 `Tile 0 PPU 写 -> Tile 1 MXU 读` 的跨层 RAW 冒险，故在 Tile 0 `PPU_STORE` 后插入 `SET_EVENT(pipe=PPU, evt=12)`、在 Tile 1 `MXU_GEMM` 前插入 `WAIT_EVENT(pipe=MXU, evt=12)`；同理用 `EVT 7` 和 `EVT 8` 隔离 `BG1`（权重区）与 `BG3`（辅助参数区）的跨层覆写 WAR 冒险，到达 `HALT` 时向量时钟校验 `EVT[0..15] == 0`。

## Pattern 3: L1/L2 System-Level Testing Architecture Dimensions vs. Bare Unit-Test Function Lists

### BAD (Jumping Straight into Local Python Unit-Test Names in an L2 Overview — Rejected)
> 第 6 章 验证要点：表 6-1 列出 `TC-IR-01 test_isa_ssot_count` ... `TC-IR-10 test_resource_demand_fits_budget_rejects_all_overflows` 共 10 个函数。

*Why this fails*: In an L1/L2 overall architecture document, dumping 10 unit-test function names fails to answer the architectural question: **From the whole compiler architecture's perspective, what dimensions and risk surfaces must be tested to guarantee a static compiler for an interlock-free NPU is trustworthy, and how do white-box tests and independent QA divide those dimensions?**

### GOOD (Top-Down Architectural Testing Dimensions -> Dual-Layer Division -> Concrete Failure Examples)
> **先从编译器总体架构拆解 6 大必测维度（配图 6-1），再映射双层验证分工**：
> 1. **维度一：前端图变换与量化数值等价性**（融合/无环切分前后语义不变、`NPU↔CPU` Row-Major 边界、PTQ 各粒度/舍入误差受控）；
> 2. **维度二：全局调度、分块几何与片上资源边界/最优性**（6D 分形位序、`pp_xor` 乒乓零混叠、`pinned_roles` 级联记账、DDR Arena 生命周期着色零踩踏、DP 择优不退化）；
> 3. **维度三：5 管道异步并发与 16 槽硬件事件同步安全性**（RAW/WAR/WAW 必有事件偏序、4-bit 计数器 `<=15` 不回绕、`HALT` 前全归零、Shadow CSR LICM 不跨屏障误删）；
> 4. **维度四：ISA 单源编码、确定性构建与跨 SKU 零重编一致性**（39 条指令往返编解码、`rsvd==0`、禁写只读寄存器、同输入 SHA-256 100% 确定性、同一 `.npub` 在 `PHYS_K0=8/4/2` 下 0-ULP 一致）；
> 5. **维度五：全异常面负面故障注入与防御性拦截**（对损坏模型、动态维、成环图、越界、死锁等全部 23 类违规输入 100% 报预期 `CompilerError`，绝不静默产出坏包）；
> 6. **维度六：真磁盘 CLI → C Runtime → PV/RTL/实板全栈端到端闭环**（拒绝仅在 Python 内存拆包，验证双 CRC32 与 `npub_loader.h` 字节级咬合）。
>
> 在此总体版图下，编译器团队维护第一层契约与白盒回归（`test_ir_contracts.py`、`test_p1_compiler.py`、`test_32{a,b,c}_*.py`）守住编译期快速反馈；独立测试组在 [测试设计总览](../../../../docs/test_design_master.md) 与 [4.3 编译器独立测试详设](../../../../verif/docs/4.3_compiler_qa_lld.md)（及 `4.4`）维护零同源盲测，并结合具体硅片故障案例（如 `pp_xor` 进位混叠引发静默覆写、4-bit 计数器 `>15` 回绕引发永久挂死）解释每类测试的物理必要性。

## Pattern 4: Layered Single-Responsibility Diagrams & Problem-Driven Progressive Reveal (`What -> Conflict/Pain -> Mechanism/Why`)

### BAD A (Only Macro 2D Grid + False Macro Causal Claim Without Underlying Bank/Line Mechanism — Rejected)
> 在二维矩阵上画格子切成 `8×16 (128 B)` 微块（角标还漏画成 `k0..k6`），画箭头把同一列的 `128 B` 微块沿 `K` 方向拼在一起，配文仅写一句“为了消除 L1 Bank 冲突，将同一列块的 8 个 `128 B` 微块连续拼接”，通篇不解释 Bank 冲突与 Bank 交织原理。

### BAD B (Cramming Microscopic Byte Tables into the E2E Panorama Quadrant OR Dumping a Heavy Mechanism Diagram Prematurely in §1.1 Terminology — Rejected)
> 在 `§1.1` 术语表里读者还没看到任何矩阵切分场景时就先砸一张复杂的 4-BG 交织译码大图；到了 `§3.3` 四阶段端到端全景图（`图 3-2`）的 Step 2 象限里，反而不画直观的 `64×64` 矩阵 `8×4` 几何切分网格，而是塞进 3 张密密麻麻的 `Line+0..3` 微观字节表格。

*Why both fail*:
1. **BAD A violates physical causality & upstream hardware contracts**: Cutting macro boxes alone hides *what changed inside a `32 B` L1 Line* (`Line 0` originally mixed `16 B` of `n0` and `16 B` of `n1`), and falsely claims `128 B` blocks must be concatenated along `K` (whereas once a `128 B / 4-Line` micro-tile spans `Sub-Bank 0..3`, **any** `4-Line`-aligned stride `addr[1:0] == 2'b00` is already 0%-conflict, and `rtl/docs/p1_mas_pinlist.md §2.3` specifies **outer `k_sub`, inner `n_sub`** with `+4*n_tiles` Line stride).
2. **BAD B violates human visual & cognitive progression**: An E2E panorama quadrant must let the reader see **at a glance how a 2D `64×64` matrix is geometrically sliced into `8×4 = 32` blocks (`What`)**; stuffing microscopic byte tables into a panorama quadrant destroys geometric intuition, while dumping a Bank Interleaving diagram in `§1.1` gives the answer before the reader has felt the problem.

### GOOD (Two-Layer Separated Diagrams + Problem-Driven Progressive Reveal — Target Bar)
> **遵循“全景图直观展示怎么切（What）→ 正文追问冲突痛点（Pain）→ 独立原理专图拆解 Bank 冲突与交织闭环（Why & How）”**：
> 1. **`§1.1` 术语约定保持轻量**：仅用 2–3 句文字定义 `32 B Line` 与 `4-BG × 4 Sub-Bank` 最小概念，不提前堆重图；
> 2. **第一张图（端到端全景图 `图 3-2` 的 Step 2 象限 —— 直观几何“怎么切”）**：干净画出原始 `W[K=64, N=64]` 二维矩阵按 `8×4` 网格切分为 `32` 个 `(k_sub, n_sub)` 微块（完整标出 `k0..k7` 与 `n0..n3`，每块 `8×16 = 128 B = 4 Lines`），并画出按**外层 `k_sub=0..7`、内层 `n_sub=0..3`** 线性化排列为 `WeightBlob` 流，让读者一秒看懂宏观切法；
> 3. **紧接文字追问“为什么这么切”并就地引入第二张独立原理专图（`图 3-3` —— 从 Bank 冲突痛点到 Bank 交织零冲突闭环）**：
>    - **第 1 栏（痛点：半行浪费与单口 SRAM Bank 冲突）**：画出原始 `64×64` Row-Major 直接入 L1 时，`Line 0 (32 B)` 混装 `n0 (16 B)` 与 `n1 (16 B)`，同列块相邻 `K` 行相隔 `+2 Lines` 只撞偶数单口 Bank，同时解释为何不堆面积翻倍的真双口 SRAM、也不做会导致 `M3/M4` 锁步撞车的纯低 4 位 16-Bank 全交织；
>    - **第 2 栏（硬件破局：4-BG 分区 × 组内 4 路子 Bank 低位交织）**：画出 `line_addr` 高位分 4 个 `64 KB` BG 隔离跨管道并发、低 2 位 `line_addr[1:0]` 在同 BG 内 4 块 `16 KB` 单口 SRAM 间循环交织（连续 4 Lines 必落满 `Sub-Bank 0..3`，且 `9×16 Crossbar` 全连通支持大算例跨 BG 弹性拼箱）；
>    - **第 3 栏（软硬协同闭环：微块内拼满 `32 B` Line + 跨步 `0%` 冲突）**：放大单个 `8×16 = 128 B` 微块，展示每 2 个 `16 B` 子行拼满 1 条 `32 B` Line 落入 `Sub-Bank 0..3`、`M4` 端口 `1 拍` 组读 `1024-bit` 入 `IBUF_B` 经硬连线零转置喂 `mac_pe`，以及沿 `K` 按 `+16 Lines` 跨步跳读首址低 2 位恒为 `2'b00` 的零冲突闭环。

## Pattern 5: Hardware RTL / Protocol Temporal Causality (FSM In-Flight Drain + Cycle-by-Cycle Walkthrough vs. Bare Port/State Tables)

### BAD (Bare Port List + 1-Line Soft-Reset Slogan — Rejected)
> 表 4-1 列出 `soft_rst_i`、`m_axi_arvalid`、`m_axi_rvalid` 等 18 个端口。当 Host 写 `CSU_SOFT_RESET` 时，`tma_ld` 状态机跳回 `IDLE` 并清零内部 FIFO，完成软复位恢复。

*Why this fails on hardware first principles*: Abruptly jumping to `IDLE` while an AXI4 burst (`AR` accepted, `R` beats still in flight) is outstanding on the SoC interconnect violates the AXI4 protocol: orphan `RVALID` beats arrive when `RREADY` is dead or belong to the next job, permanently wedging or corrupting the SoC interconnect! A bare port/state list without temporal handshake causality hides silicon-fatal bugs.

### GOOD (Pain Point -> Two-Phase Drain FSM Diagram + Concrete Cycle-by-Cycle Timing Walkthrough — Target Bar)
> **先追问直接清零的协议死锁痛点，再配完备状态转移图与具体拍级时序走查（Cycle-by-Cycle Walkthrough）**：
> 1. **物理痛点（为何不能单拍硬复位）**：当 `TMA_LD` 已发出 `2` 笔 `AR` 突发（`inflight_rd_cnt = 2`，每笔 `4` 拍 `R` 数据）而 `MXU` 因异常触发 `soft_rst_i` 时，片外总线与 DDR 控制器无法撤回已握手的在途事务；若直接将核内状态清零并拉低 `RREADY` 或立刻启动下一任务，残余 `R` 拍会阻塞总线或污染新任务的 L1 写入。
> 2. **两阶段安全排空状态机闭环**：在 FSM 图上完整画出 `RUN ──(soft_rst_i & inflight>0)──▶ DRAIN_BUS ──(inflight==0)──▶ CLEAR_LOCAL ──▶ IDLE` 全分支：进入 `DRAIN_BUS` 后立即拉低 `arvalid / awvalid`（停止发新包）、屏蔽 L1 写使能 `l1_we = 0`，但**保持 `rready = 1, bready = 1` 持续吞掉丢弃在途响应**，每收到 `rvalid & rready & rlast`（或 `bvalid & bready`）递减 `inflight_cnt`。
> 3. **具体拍级时序走查**：给定 `Cycle 0` 触发 `soft_rst_i=1` 且 `inflight_rd_cnt=1`（剩余 2 拍 `R` 数据）→ `Cycle 1`：`arvalid` 锁死为 `0`、`drain_busy_o=1`、吞掉倒数第 2 拍 `R`（`l1_we=0`）→ `Cycle 2`：收到 `rlast=1`，`inflight_rd_cnt` 归 `0` → `Cycle 3`：进入 `CLEAR_LOCAL` 清空局部指针与错误标志，`Cycle 4` 拉高 `drain_done_o=1` 回到 `IDLE`，Host 轮询确认空闲后方可安全下发下一任务。
