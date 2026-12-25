# `4.0a` 功能黄金模型（`PV Model`）详细设计（LLD）

[TOC]

**表 0-1：模块契约速查卡（`4.0a` PV Model Module Contract Quick-Reference Card）**

| 契约维度 | 冻结规格与唯一上游真源 |
| :--- | :--- |
| **文档定位与归属席位** | **Wave 3 独立成册 L3 详设**（与 [`1.4 CA Model`](../ca_model/p1_ca_model_lld.md) 严格对称）· 责任席位 **`4.1` 芯片验证架构师**（独立盲写；经 **`1.2` ISA 权威 + `4.2` 算子 QA** 联合只读检视） |
| **覆盖源码边界** | `verif/pv_model/`（纯 Python 3 标准库实现，零第三方依赖、**严禁翻看或复用任何 `rtl/*.sv` 或编译器内部实现代码**）：`PVModel`、`PvConfig`、`AguState`、`PipeMicroOp`、`PvMemoryModel`、`ShmMappedMemoryModel`、`pv_worker.py` 与 `test_pv_model.py` |
| **上游冻结真源（SSOT）** | [`arch/configs/npu_isa_v1.jsonc`](../../arch/configs/npu_isa_v1.jsonc) · [`arch/configs/npu_sku_params.jsonc`](../../arch/configs/npu_sku_params.jsonc) · [`arch/specs/npu_isa_v1.md`](../../arch/specs/npu_isa_v1.md) · [`rtl/docs/p1_mas_pinlist.md`](../../rtl/docs/p1_mas_pinlist.md) · [`rtl/docs/2.1a_frontend_csu_lld.md`](../../rtl/docs/2.1a_frontend_csu_lld.md) · [`docs/test_design_master.md`](../../docs/test_design_master.md) |
| **核心建模粒度** | **5 管道异步按值快照位精确 ISA 功能引擎**（`TMA_LD / TMA_ST / MXU / PPU / VEC` + `16×4b` 对称事件计分板 + 4 级硬件循环 + 8 槽 `@AGU0..7` + `64×48b` Shadow CSR + `256×32b` Scalar RF）；**不建模微架构周期**（周期归 [`1.4 CA Model`](../ca_model/p1_ca_model_lld.md)） |
| **跨栈硬契约与能力门控** | `rsvd(0)` 零容忍译码 + `19 → 23 → 35 → 39` 分期能力门控；**`SW-ECO-01`** 全 16 槽对称无标签计分板；**`SW-ECO-02`** `@AGU` 纯 XOR 满足 `(a^b) < (pp_xor & -pp_xor)` 原生支持 6 组跨 BG 乒乓；**`SW-ECO-03`** 行尾 `pad_val[7:0]=act_zp` 解耦填充；`PPU` 64-bit `RNE/RTZ` 与 `l1_zp=0x0000` 合法首址；`6/6` 异常对齐 `Global CSU` 双终态模型 |
| **跨进程与全栈消费者** | ① 经 **`pv_worker.py`（POSIX `mmap` 零拷贝 + Little-Endian 定长帧 IPC）** 与 `inproc=1` 回调供 [`3.3 Host Runtime PVBackend`](../../sw/runtime/docs/p1_runtime_hal_lld.md) 调用；② 输出 `epoch_write_log` 与预期 `irq_status / fault_pc` 供 [`4.1 HW DV`](../docs/4.1_hw_dv_lld.md)、[`4.2 算子 QA`](../docs/4.2_kernel_qa_lld.md)、[`4.3 编译器 QA`](../docs/4.3_compiler_qa_lld.md) 与 [`4.4 E2E QA`](../docs/4.4_sys_e2e_qa_lld.md) 执行 `0-ULP` 对拍 |
| **矩阵维度记法统一** | 全篇矩阵乘维度严格统一为 **`(M, K, N)`**（对齐硬件原子分形 **`M0×K0×N0 = 16×8×16`**：$A[M, K] \times B[K, N] = C[M, N]$） |

**表 0-2：本篇最小核心术语导引（深层机制随各章痛点当场展开）**

| 术语 / 缩写 | 物理含义与在本模型中的工程角色 |
| :--- | :--- |
| **`PV Model`（Programmer's View）** | 程序员视角位精确功能黄金模型：仅按冻结 ISA 与片上存储契约逐比特计算数值、寄存器状态与异常码，不建模硬件时钟拍数与总线争用 |
| **发射期按值快照（Snapshot-by-Value）** | 前端在指令离开 Issue 级压入 5 条管道 FIFO 的瞬间，立即解引用 `@AGU0..7` 有效地址并深拷贝该管道依赖的 Shadow CSR 字典，阻断后续 `CFG_SETI` 引发的写后读（WAR）串扰 |
| **`0-ULP`（Zero Unit in the Last Place）** | 逐元素、逐比特完全相等（误差严格为 `0`），是锁定 `PV == RTL(K0=8/4/2) == KV260` 与定点 `Fraction` 精确有理数参考的硬判据 |
| **`epoch_write_log`** | `PVModel` 在每次 `TMA_STORE_2D` 退休落盘时按序记录的 `(epoch_id, paddr48, bytes)` 黄金写账本，供 `4.1` L2 `EpochScoreboard` 与 RTL `B` 通道逐字节销账 |
| **双终态排空模型** | 对齐 `Global CSU 2.1a` 的两类停机终态：核内故障进入 `ST_FAULT` 冻结 `fault_pc` 与中断现场供只读采集；宿主软复位进入 `ST_IDLE` 清零核内状态（`CORE_RST` 保 `G0`、`GLOBAL_RST` 全清） |

---

## 1. 模块定位、硬约束与参考模型路线权衡

### 1.1 为什么必须独立构建“零 RTL 共享 + 五管道按值快照”的位精确功能模型

在 Edge-AI NPU 全栈验证体系（[`docs/test_design_master.md`](../../docs/test_design_master.md)）中，验证架构师必须同时回答两个本质正交的问题：**“芯片与软件算得对不对（逐比特数值与精确异常）”** 与 **“跑得快不快、瓶颈卡在哪条硬件通路上（周期与带宽）”**。本仓库在顶层架构上将两套参考标尺彻底物理隔离：
- **`4.0a PV Model`（本模块，`4.1` 维护）**：只裁决功能与异常真值，完全不建模时钟拍数、L1 Bank 争用或 AXI 反压；
- **`4.0b CA Model`（[`verif/ca_model/p1_ca_model_lld.md`](../ca_model/p1_ca_model_lld.md)，`1.4` 维护）**：只裁决拍数、管道忙碌与 Roofline 差距，严禁 `import` 本模块代码，也不分配任何张量数值缓冲。

这种双轨解耦避免了单一模型“既慢又难维护”，而 `PV Model` 自身则由四项底层物理与工程硬约束唯一决定了设计形态：

1. **零 RTL 共享的盲测隔离约束（根除同源共错）**：如果功能参考模型翻看或照抄 `rtl/*.sv` 实现逻辑，一旦 RTL 对某个位域、半值舍入或越界边界理解有误，`PV` 与 `RTL` 会同时算错却在对拍中呈现出完美的 `0-ULP` 假绿。因此 `PV Model` 只能单向消费冻结规范（`npu_isa_v1.md`、`p1_mas_pinlist.md` 与 `.jsonc` SSOT），严禁复用任何 RTL 或编译器内部业务代码；在全栈验证中，`PV Model` 向下锁死 `RTL(K0=8/4/2)` 与 KV260 实板（`0-ULP`），向上接受 `4.2` 独立 `FP64 / Fraction` 数学真值的二次证伪，彻底封死同源共错。
2. **No-SU 五管道异步解耦执行与发射快照约束**：本芯片没有核内标量 CPU，也没有硬件动态记分牌，5 条异步执行管道（`TMA_LD / TMA_ST / MXU / PPU / VEC`）完全依靠 `16×4-bit` 事件令牌与前端发射拍的 Shadow CSR / `@AGU` 按值快照协同。合法双缓冲指令流经常**先向 `MXU` 发射 `WAIT_EVENT(e0)`、再向 `TMA_LD` 发射生产 `e0` 的 `SET_EVENT(e0)`**，并在前序计算尚未完成时立即执行下一条 `CFG_SETI` 改写 Shadow CSR。任何顺序单线程立即执行的模拟器都会在此类合法指令流上当场误判死锁或读到被污染的 CSR。
3. **跨 `PHYS_K0 ∈ {8, 4, 2}` 零重编等价与定点微语义约束**：同一份 `.npub` 二进制必须在 `GEN1_4T (K0=8)`、`KV260_ITER3A_K4 (K0=4)` 与 `KV260_ITER1_K2 (K0=2)` 三套物理网表上产出逐字节 `0-ULP` 一致的 DDR 输出。`PV Model` 作为与物理折叠度完全解耦的逻辑 `16×8×16` 黄金真值，必须精确守住 `INT64` 49-bit 防溢出乘积、`RNE/RTZ` 奇偶半值舍入、`act_zp` 行尾填充（`SW-ECO-03`）、`l1_zp_addr == 0x0000` 合法首址与 `6/6` 硬件异常双终态语义。
4. **跨 macOS arm64 与 KV260 Linux aarch64 的零 ABI 崩溃跨语言对接约束**：`3.3` Host C Runtime 的 `PVBackend` 需要在开发机与实板上无缝拉起 `PV Model` 执行 `.npub` 作业并共享数十 MB 的 DMA 张量内存；若让 C Runtime 直接静态链接 `libpython` 嵌入解释器，在 macOS Homebrew Python 3.14 与 KV260 Ubuntu Python 3.10 之间极易触发动态库路径冲突与 GIL/ABI 崩溃。

#### 精确输入输出边界与明确非目标（Non-Goals）

- **输入边界**：① 只读硬件 SSOT（`npu_isa_v1.jsonc` / `npu_sku_params.jsonc` 派生的 Python 常量）；② `PvConfig` 能力门控与步数上限配置；③ 48-bit 稀疏物理内存视图（`PvMemoryModel` 字典内存或 `ShmMappedMemoryModel` 共享内存映射）；④ 作业参数 `cmd_paddr`（64B 对齐）、`cmd_len_bytes`（8B 倍数）与 8 槽 `48-bit` `CSU_EXT_BASE_0..7`。
- **输出边界**：① 就地更新的 48-bit DDR 输出字节镜像；② 结构化 `PvRunResult`（含 `status`、`comp_code`、`irq_status`、`fault_pc`、`insns_executed`、`total_cycles/pipe_busy` 估算占位与 `epoch_write_log` 字节级退休写账本）；③ 面向 `3.3 PVBackend` 的 `pv_worker.py` 二进制帧响应。
- **明确 Non-Goals**：① **不承担周期精确性能建模**（`PvRunResult` 中的 `total_cycles / pipe_busy` 仅为轻量指令数统计占位，绝不用于校准硬件拍数或评估 MFU，周期真值归 [`1.4 CA Model`](../ca_model/p1_ca_model_lld.md)）；② **不模拟 AXI4 总线握手波形、4 KB 拆包或 16-Bank L1 仲裁延迟**（归 `4.1` C++17 Verilator 桥接与 `Axi4ProtocolChecker`）；③ **不取代第三方数学参考真值**（定点公式是否误解了数学定义须由 `4.2` `FP64 / Fraction` 独立交叉裁判）。

### 1.2 业界参考模型与跨语言对接流派对比（含可量化反转条件）

在冻结“纯 Python 3 标准库 SSOT 驱动 5 管道异步 FIFO + `pv_worker.py` POSIX `mmap` 零拷贝定长帧 IPC”之前，验证架构团队围绕语义保真度、迭代开发效率、跨平台 C Runtime 联调稳定性与仿真速度，横向对比了业界四类主流功能参考模型路线，并给出可量化的结论反转条件。

**表 1-1：业界主流 NPU / 处理器功能参考模型流派对比与可量化反转条件**

| 技术流派与业界代表 | 核心建模与跨语言机制 | 真实优势 | 在本芯片（No-SU 5 管道异步 + 双平台 C Runtime）下的核心瓶颈 | 可量化反转条件（何时切换至该路线） |
| :--- | :--- | :--- | :--- | :--- |
| **1. QEMU TCG 动态二进制翻译** | 将目标 ISA 翻译为宿主机机器码，在全系统虚拟机内跑内核与驱动 | 适合通用标量 CPU 与完整 OS 早期移植，吞吐高 | 极度厚重；TCG 面向顺序标量指令流，难以自然建模 5 管道异步 FIFO、发射期 Shadow CSR 快照与跨管道 `WAIT/SET` 死锁检测 | 仅当未来演进出带 MMU、中断嵌套与通用标量 OS 的片上核内标量 CPU（非当前 No-SU 架构）时考虑 |
| **2. Spike 式单线程顺序 ISS**（RISC-V 标准） | 按 `PC` 逐条取指并当场同步算完全部算术与访存副作用后再取下一条 | 代码极简、执行快，适合顺序或硬件自动互锁 CPU | **语义致命失真**：遇到合法双缓冲先发 `WAIT_EVENT(MXU, e0)` 后发 `SET_EVENT(TMA_LD, e0)` 会当场误报死锁；无法检测 `CFG_SETI` WAR 快照与 `16` 令牌 `EVENT_OVF` | **零反转条件（架构不兼容）**：只要芯片保留 5 管道显式事件异步同步，顺序 ISS 即在语义上不成立 |
| **3. SystemC TLM-2.0 / C++ DPI + 进程内 `libpython` 嵌入**（如 NVDLA CModel） | 用 C++/SystemC 写功能模型，或让 C Runtime 直接静态链接 `libpython` 同进程调用 | 单次大矩阵算术计算比纯 Python 快 `50×–200×`，零 IPC 进程切换 | SystemC 依赖重且与 Python SSOT/QA 生态割裂；C 侧嵌入 `libpython` 在 macOS Homebrew Python 3.14 与 KV260 Ubuntu Python 3.10 间极易因动态库路径与 GIL 崩溃 | 当整网大规模功能仿真（如 **Qwen2.5-3B 全 36 层长上下文 `> 10^9 MACs`**）导致纯 Python 内核单次推理耗时突破 **`> 30 s`** 拖慢 CI 回归时，**保持当前 `pv_worker` IPC 协议与 5 管道状态机架构不变**，仅将内层 `MXU/PPU/VEC` 数值热核下沉为无依赖 C/C++ 共享库加速 |
| **4. 纯 Python SSOT 5 管道异步 FIFO + `pv_worker.py` `mmap` 零拷贝帧 IPC（我方方案）** | 直接消费 `.jsonc` 派生常量；用 5 条 `deque[PipeMicroOp]` 显式还原快照与异步排空；C/Python 进程隔离，经单一 POSIX `mmap` 共享 DMA 池 + 定长帧交互 | • 100% 忠实还原异步并发、WAR 快照、双终态与死锁语义<br>• 零第三方依赖，单次 MLP 仅 `~3 ms`、IPC 均摊 `< 0.8 ms/job`<br>• macOS / KV260 零 ABI/GIL 崩溃 | 纯 Python 逐元素循环不适合十亿级 MAC 全层大模型直跑（由上栏反转条件界定 C 加速边界） | 在微基准、ISG 随机压测、中型视觉/MLP 全栈对拍（单次 `< 10^7 MACs`）与跨平台快速迭代期具备压倒性综合性价比 |

### 1.3 全景架构拓扑与核心数据结构契约

**图 1-1** 呈现了 `4.0a PV Model` 的宏观全景结构：左侧承接冻结 SSOT、门控配置与 48-bit 稀疏存储视图；中区以“顺序严格译码 + 发射期按值快照 → 5 条异步执行队列与 `16×4b` 计分板 → 统一片上存储与双终态模型”闭环执行；右侧同时服务 `4.1–4.4` 零同源记分牌对拍与 `3.3 Host Runtime PVBackend`。

![4.0a 功能黄金模型（PV Model）零同源五管道位精确全景架构图](../../docs/assets/verif_pv_arch.svg)

**图 1-1：`4.0a` 功能黄金模型（`PV Model`）零同源五管道位精确全景架构图**

对照 **图 1-1** 左、中、右三区，逐框明确每个组件的精确职责：
1. **左区（上游冻结输入边界）**：
   - **`硬件配置单源（SSOT）`**：只读导入由 `arch/configs/{npu_isa_v1, npu_sku_params}.jsonc` 派生的枚举、位域与寄存器地址，彻底消除手写魔数漂移；
   - **`PvConfig 能力与门控配置`**：通过 `strict_rsvd_zero`、`iter1_p1_profile`、能力掩码与 `max_steps` 精确控制 `19 → 23 → 35 → 39` 分期指令白名单与死锁保护上限；
   - **`48-bit 稀疏外部存储视图`**：抽象统一字节读写协议，包含面向单测/ISG 的内存字典后端 `PvMemoryModel`（支持精确注入 `SLVERR` 故障地址区间）与面向 `pv_worker.py` 的零拷贝视图 `ShmMappedMemoryModel`；
   - **`作业提交输入边界`**：接收 `64 B` 对齐的 `cmd_paddr`、`8 B` 倍数 `cmd_len_bytes` 与 8 槽 `48-bit` `CSU_EXT_BASE_0..7`，与硬件物理折叠度 `PHYS_K0` 完全解耦。
2. **中区（`PVModel` 五管道位精确内核）**：
   - **① `顺序取指、零容忍译码与发射期按值快照`**：`64b 零容忍严格译码器` 在取指拍即拦截一切非法 Opcode、非零 `rsvd(0)`、越权写 `G0 / S0..S3` 与未开放特性位；`四层架构状态镜像` 托管 MMIO、`64×48b` Shadow CSR、4 级 Loop、`8` 槽 `@AGU` 与 `256×32b` Scalar RF；`发射期按值快照打包` 在离开前端当拍将 `@AGU` 解引用地址与目标管道依赖 CSR 封装为不可变 `PipeMicroOp`；
   - **② `五条独立异步执行管道 FIFO 与 16×4-bit 对称事件计分板`**：`Pipe 0 (TMA_LD)`、`Pipe 1 (TMA_ST / COPY_L1)`、`Pipe 2 (MXU)`、`Pipe 3 (PPU)`、`Pipe 4 (VEC)` 各自维护独立 FIFO，协同 `EVT[0..15]` 计分板（上限 15、满溢报 `EVENT_OVF`）完成乱序推进与跨管道环路死锁捕获；
   - **③ `统一 16-bit 片上存储与越界护栏`**：严格模拟 `256 KB L1 (0x0000..0x1FFF)`、`32 KB Dual-Bank ACC (0xC000 / 0xC800)` 与未实现区间的零回绕边界检查，保障 `0x0000` 合法首址不被误判为空指针；
   - **④ `6/6 硬件异常与双终态排空模型`**：全量还原 `CSU_IRQ_STATUS[6:1]` 异常码，并严格区分故障保留现场的 `ST_FAULT (2'b11)` 与宿主软复位归零的 `ST_IDLE (2'b00)`。
3. **右区（输出产物与跨栈消费者）**：
   - **`PvRunResult 结构化真值`**：返回状态码、完成码、中断掩码、`fault_pc` 与按 `TMA_STORE_2D` 退休顺序记录的 `epoch_write_log`；
   - **`pv_worker.py 零拷贝服务`**：经 POSIX 单一后备文件 `mmap` + Little-Endian 定长帧协议（以及可选 `inproc=1` 进程内回调）无缝支撑 `3.3 Host Runtime PVBackend`；
   - **`全仓零同源对拍消费者`**：供 `4.1 HW DV`、`4.2 算子 QA`、`4.3 编译器 QA`、`4.4 E2E QA` 共享为唯一功能黄金裁判，与 `1.4 CA Model` 物理隔离互不引用。

**表 1-2：`PV Model` 核心数据结构字段与不变量契约表**

| 数据结构 | 所属职责 | 核心字段组成 | 冻结不变量约束 |
| :--- | :--- | :--- | :--- |
| **`PvConfig`** | 能力与门控配置 | `strict_rsvd_zero(True)`, `iter1_p1_profile(True)`, `cap_mask(u64)`, `l1_kb(256)`, `max_steps` | `iter1_p1_profile=True` 强制锁定 `19` 条活性 P1 指令与 `CAP_INT8`；非零 `rsvd(0)` 零容忍 |
| **`AguState`** | 8 槽硬件指针状态 | `mode(0=EXT_32B, 1=L1_16B)`, `base_acc`, `init_saved`, `pp_xor`, `pp_phase(0/1)`, `pp_lvl_mask(4b)`, `reset_on_exit`, `reset_lvl`, `steps[4]` | L1 模式有效地址恒为 `(base_acc ^ (pp_xor if pp_phase else 0)) & 0xFFFF`，**`pp_xor` 绝不污染 `base_acc`** |
| **`PipeMicroOp`** | 发射期不可变快照 | `pc`, `insn(DecodedInsn)`, `resolved_dst`, `resolved_src0`, `resolved_src1`, `csr_snap(dict[int, int])` | 前端 Issue 拍一次性解引用 `@AGU0..7`（`0xEF00..0xEF07`）并深拷贝目标管道所需 Shadow CSR，消除 WAR 串扰 |
| **`PvMemoryModel` / `ShmMappedMemoryModel`** | 48-bit 外部内存视图 | `read_bytes(paddr48, n)`, `write_bytes(paddr48, data)`, `fault_ranges` / `add_fault_range()`, `regions[(dma_paddr, size, shm_off)]` | 支持 `> 4 GB` 48-bit 寻址；命中 `fault_ranges`（由 `add_fault_range()` 注入）或非法未映射区时抛总线错误触发 `IRQ_AXI_BUS_ERR` |
| **`PvRunResult`** | 作业级黄金结果 | `status`, `total_cycles`, `pipe_busy[5]`, `comp_code`, `irq_status`, `fault_pc`, `insns_executed`, `epoch_write_log` | `epoch_write_log` 按 `TMA_STORE_2D` 退休顺序记录 `[(epoch_id, paddr48, bytes)]`，是 `EpochScoreboard` 唯一真值账本 |

---

## 2. 五管道异步执行、发射期按值快照与 `rsvd(0)` 零容忍译码

### 2.1 原始痛点与发射期按值快照机制（`PipeMicroOp` 与 `SW-ECO-02`）

在宏观拓扑确立之后，立刻追问最核心的微架构语义问题：**如果把 `PV Model` 写成传统的单线程顺序指令集模拟器，会在本芯片指令流上撞上哪些致命语义失真？发射期按值快照与 `@AGU` 异或分离又是如何彻底闭环这些痛点的？**

**图 2-1** 按“① 顺序 ISS 三大失真痛点 → ② Issue 拍 `PipeMicroOp` 按值快照与 `SW-ECO-02` `@AGU` 解引用 → ③ 主循环五管道异步退休与双终态收敛”三步展开完整底层因果链。

![PV Model 发射期按值快照、@AGU 异或解引用（SW-ECO-02）与 5 管道异步闭环机理](../../docs/assets/verif_pv_snapshot_async.svg)

**图 2-1：`PV Model` 发射期按值快照、`@AGU` 异或解引用（`SW-ECO-02`）与 5 管道异步执行闭环机理专图**

对照 **图 2-1**，逐环剖析四项核心机制：

1. **发射期按值快照消除 Shadow CSR WAR 污染（图 2-1 ②）**：
   前端 `CFG_SETI` 修改的是全局共享的 64 槽 `48-bit` Shadow CSR，而 `TMA_LD / TMA_ST / MXU / PPU / VEC` 均为异步延迟执行。当 `PC=11` 发射 `MXU_GEMM @AGU0` 时，前端立刻在 `issue_instruction()` 瞬间完成两件事：① 若 `DST / SRC0 / SRC1` 落入 `@AGU` 硬件别名窗 `0xEF00..0xEF07`（即 `addr[15:3] == 13'h1DE0`），单拍替换为对应 `agu[slot].eff_addr()`；② 深拷贝目标管道所依赖的 CSR 槽位（例如 `TMA_LD` 快照 `G3: 0x18..0x1A`；`MXU` 快照 `CSR_MXU_SHAPE + CSR_WGT_DEQUANT`；`PPU` 按 `CSR_PPU_ATTR` 中的 `quant_id / postop_id` 精确锁定对应 `CSR_QUANT_k` 与 `CSR_POSTOP_m`；`VEC` 快照 `CSR_VEC_SHAPE`）封装进不可变 `PipeMicroOp` 压入 `pipe_q[pid]`。即便下一拍 `PC=12` 立刻用 `CFG_SETI` 把全局 `CSR_MXU_SHAPE` 覆写为 `Tile 1`，已入队的 `Tile 0` 快照丝毫不受影响。
2. **`@AGU0..7` 寻址解引用（`EXT_32B / L1_16B`）与 `SW-ECO-02` 跨 BG 乒乓对齐**：
   硬件将线性步进累加器 `base_acc` 与输出端乒乓相位开关 `pp_phase ∈ {0, 1}` 物理隔离：
   - **外部字节偏移模式（`mode == 0`, `EXT_32B`）**：有效地址恒为 $\text{eff\_addr} = \text{base\_acc} \mathbin{\&} \text{0xFFFF\_FFFF}$（32-bit 外部相对字节偏移，**不应用 `pp_xor` 异或翻转**），与 `G0: EXT_BASE[base_id]` 48-bit 基址相加构成完整物理地址；
   - **片上行地址模式（`mode == 1`, `L1_16B`）**：有效行地址恒为 $\text{eff\_addr} = (\text{base\_acc} \oplus (\text{pp\_xor} \text{ if } \text{pp\_phase} \text{ else } 0)) \mathbin{\&} \text{0xFFFF}$；`LOOP_END` 命中 `agu_update_mask[slot]` 时，先执行线性累加 $\text{base\_acc} \leftarrow (\text{base\_acc} + \text{steps}[\text{lvl}]) \mathbin{\&} \text{0xFFFF}$，再在 `pp_lvl_mask[lvl] == 1` 时仅翻转 `pp_phase ^= 1`——因为异或发生在输出端，**`pp_xor` 绝不污染 `base_acc`**，彻底消除了奇数轮次循环退出后的相位漂移；
   - **对齐 `SW-ECO-02` 跨 BG 异岛乒乓**：该纯 XOR 硬件语义天然不要求 `pp_xor` 为单比特。只要编译器切片首末行 $a = \text{base\_line}, b = \text{base\_line} + L - 1$ 满足无混叠充要不变式 $(a \oplus b) < (\text{pp\_xor} \mathbin{\&} -\text{pp\_xor})$（且双槽均不越 `L1_MAX_LINES`），`PV Model` 与 RTL 同步支持同 BG 单比特乒乓及 `BG1 (0x0800) ↔ BG2 (0x1000)`（`pp_xor = 0x1800`）等全部 **6 组跨 BG 多比特异岛乒乓**；
   - **`AGU_STEP` 先于 `AGU_INIT`、`LOOP_BEGIN(cnt==0)` 跳过与退栈复位**：`AGU_STEP` 仅写入 `steps[lvl]` 而不清除基址，`AGU_INIT` 仅初始化 `base_acc / pp_xor / pp_lvl_mask / reset_on_exit / reset_lvl` 而不覆写既有 `steps[0..3]`；当 `LOOP_BEGIN` 解析出迭代次数 `cnt == 0`（静态立即数 `0` 或动态标量 `S[idx] == 0`）时，**不激活循环栈**而直接单拍跳转至 `PC + 1 + end_pc_off` 跳过整个循环体；当 `cnt > 0` 激活某层 `lvl` 时，凡配置了 `reset_on_exit == 1 && reset_lvl == lvl` 的 `@AGU` 槽位均在此刻快照 `init_saved = base_acc`，待该层 `LOOP_END` 计数归零退出时自动恢复 `base_acc = init_saved` 并归零 `pp_phase`，再叠加外层步长推进。
3. **Doorbell 作业级自动清零不变量（对齐 `npu_isa_v1.md §3.5` 与 `2.1a`）**：
   每次 `run_job()` 启动时，模型自动执行与硬件 `CSU_CORE_DOORBELL` 逐比特等价的发车自清零：清零 `EVT[0..15] = 0`、`loops[0..3].active = False`、`agu[0..7]` 全归零、`V_MASK = 0`、`comp_code = 0`，并将 `G1..G6` 全部 Shadow CSR 恢复为硬件默认复位值——特别注意 **`CSR_POSTOP_0..3 = 48'h0000_007F_FF80`**（即默认 `clamp_min = -128 (0xFF80), clamp_max = +127 (0x007F)`），其余 `G1..G6` 清 `0`；同时**完整保留 `G0: CSR_EXT_BASE_0..7`** 供本次作业使用。

### 2.2 主循环异步推进逻辑、事件计分板（`SW-ECO-01`）与跨管道死锁捕获

`PVModel` 的核心驱动循环不依赖全局周期计数，而是以确定性的“推进 5 条异步队列队头 + 推进前端发射”双相轮询忠实模拟硬件异步并发语义：

```python
while steps < core.cfg.max_steps:
    steps += 1; made_progress = False
    for pid in range(5):                              # 轮询 5 条异步执行队列队头
        if pipe_q[pid] and try_retire_head(core, ddr, pid, pipe_q[pid]):
            made_progress = True                      # 内部触发 L1_OOB / AXI_ERR / EVENT_OVF 即刻入 ST_FAULT
    if issue_wait_mask and events_ready(core, issue_wait_mask, issue_wait_consume):
        issue_wait_mask = 0; made_progress = True     # PIPE_ISSUE(7) 等待 S0..S255 写回解除
    if not core.halted_fetch and issue_wait_mask == 0:
        insn = fetch_and_decode_strict(core, ddr)     # 非法码/保留位非零/越权写 -> ILLEGAL_INSN
        issue_with_snapshot(core, insn, pipe_q)       # 解析 @AGU + 快照 Shadow CSR 压入对应队列
        made_progress = True
    if core.halted_fetch and all(not q for q in pipe_q):
        return core.finish_halt()                     # 5 管道全部排空后置 ALL_DONE(bit0) 与 comp_code
    if not made_progress:
        return core.raise_fault(IRQ_WDT_TIMEOUT, core.pc)  # 精确捕获跨管道事件环路死锁
```

上述循环严格守住四项同步不变量：
- **全 16 槽对称无标签计分板（`SW-ECO-01`）**：`EVT[0..15]` 全部 16 槽位物理等价、无任何硬件保留槽位；`SET_EVENT` 按源管道 `src_pipe_id (0..4)` 入队并在该管道队头真正退休时对 `event_mask` 置位槽执行 `+1`；若任一槽原值已达 **`15`**，再 `+1` 立即中止并触发 **`IRQ_EVENT_OVF (bit4)`**，绝不静默截断回绕。
- **非阻塞下沉 `WAIT_EVENT`**：面向 `dst_pipe_id ∈ {0..4}` 的 `WAIT_EVENT` 直接压入目标管道私有队列，**绝不阻塞前端继续向其他无关管道发射指令**；仅当目标管道队头见到 `event_mask` 对应全部 `EVT[i] > 0` 时放行（`consume_en == 1` 则同拍原子 `-1`）。
- **前端 `PIPE_ISSUE (7)` 同步**：当 `dst_pipe_id == 7` 时阻塞前端取指，直至 `VEC` 管道退休写回 `S4..S255` 并发出对应事件，保障动态 `LOOP_BEGIN (dyn_sreg=1)` 与未来 `CFG_SET` 零标量数据冒险。
- **环路死锁确定性判定**：只要某步迭代中 5 条管道无一队头可退休、且前端或已 `HALT` 或卡在 `PIPE_ISSUE` 阻塞（即 `not made_progress`），模型无需空转数亿拍即可当步精准判定跨管道环路死锁，上报 **`IRQ_WDT_TIMEOUT (bit6)`**（对应返回码 `NPU_ERR_TIMEOUT = -5`）并锁定当前 `fault_pc`。

### 2.3 `rsvd(0)` 零容忍严格译码与 `19 → 23 → 35 → 39` 分阶段能力门控

依据 [`arch/specs/npu_isa_v1.md`](../../arch/specs/npu_isa_v1.md) 与 [`rtl/docs/p1_mas_pinlist.md`](../../rtl/docs/p1_mas_pinlist.md) 表 2-2，硬件译码器严禁将未定义操作码或非零保留位静默当 `NOP` 放行。`PVModel` 在 `strict_rsvd_zero=True` 下对每条取出的 64-bit 指令字执行单拍零容忍硬拦截，且按 `PvConfig` 能力掩码精确匹配 `19 → 23 → 35 → 39` 分阶段演进（表 2-1）。

**表 2-1：`PVModel` 译码期硬拦截条件与 `19 → 23 → 35 → 39` 分阶段能力门控总表**

| 检查维度 | 精确拦截规则（任一命中即当拍报 `IRQ_ILLEGAL_INSN (bit1)` 并冻结 `fault_pc`） | 分阶段放开演进（`PvConfig` 门控） |
| :--- | :--- | :--- |
| **指令流边界与对齐** | `cmd_paddr[5:0] != 0`（非 64B 对齐）、`cmd_len_bytes == 0`、`cmd_len_bytes[2:0] != 0`（非 8B 倍数），或顺序取指未遇 `HALT` 跑出 `cmd_len_bytes` | 全代际永久强制 |
| **`(CLASS, OPCODE)` 与分期白名单** | 未定义编码，或超出当前阶段活性白名单（如 `Iter-1` 放行 `19` 条活性 P1 指令，硬拦截 `VEC_FMA/CAST/REDUCE/SFU` 4 条未激活 P1 指令、全部 12 条 P2 及 4 条 P3 含 `BARRIER`） | `Iter-1 (19)` → `P1 完整 (23)` → `Iter-2B / Gen-1 (35)` → `Iter-3B / Gen-2 (39)` |
| **全字段 `rsvd(0)` 保留位** | 指令字中任何规范标注 `rsvd(0)` 的位段非零（如 `NOP[53:0] != 0`、`SET/WAIT_EVENT[31:0] != 0`、`VEC_MAX[53] != 0`、`MOVI(fp16_low=1)` 时 `SRC0 != 0`、`TMA_LOAD/STORE(use_agu=1)` 时偏移字非零或源非 `@AGU0..7`） | 全代际永久强制（`strict_rsvd_zero=True`） |
| **特权域与只读标量保护** | `CFG_SETI` 试图写 `G0 (0x00..0x07)` 或未定义 `CSR_ID`；`MOVI` / `VEC_*` 试图写只读硬连线标量 `S0..S3 (0xF000..0xF003)` 或访问 `> 0xF0FF`；`VEC_* (src1_scalar=1)` 解引用后 `SRC1` 落出 `[0xF000, 0xF0FF]` | 全代际永久强制 |
| **CSR 非法位域与特性门控** | `CSR_QUANT`: `[47:43]!=0`、`shift_amt > 47`、`gran >= 2`、`scale_is_fp16 == 1` (`Iter-1`)；`CSR_POSTOP`: `[47:38]!=0`、`round_mode >= 2`、`act_type >= 4`；`CSR_MXU_SHAPE`: `sparse==1` 或 `gemv_fold==1` (`Iter-1`)；`TMA_LOAD_2D`: `bcast==1` (`Iter-1`)；`MXU / PPU / VEC` 传入未激活 `dtype`（如 `Iter-1` 拒 `UINT8 / FP16 / W4A8`） | 随 `CAP_MASK`（`FP16 / BF16 / W4A8 / MULTI_CORE / SPARSE_2_4`）按阶段解锁 |

---

## 3. 片上存储护栏与 `MXU / PPU / TMA / VEC` 位精确数学契约

### 3.1 统一 16-bit 片上存储越界护栏与零指针防呆

`PVModel` 完整镜像 [统一 16-bit 片上地址空间](../../rtl/docs/p1_mas_pinlist.md#20-16-bit-片上地址空间与越界保护)（`L1: 0x0000..0x1FFF` 计 `8,192` 行 × `32 B` = `256 KB`；`ACC_BANK0: 0xC000..0xC1FF` 计 `16 KB`；`ACC_BANK1: 0xC800..0xC9FF` 计 `16 KB`，双体乒乓恒为 `XOR 0x0800`；`L2_WIN: 0xD000..0xDFFF` 与 `Iter-1` 下的 `LUT_SRAM: 0xE000..0xEEFF` 均未实现），并固化三条与 RTL `2.1b / 2.1c` 完全一致的边界护栏：
1. **无回绕扩位越界检查（对齐 `2.1b` 17-bit 预检）**：所有指令的起始行号 `addr` 与区间跨度 `addr + span` 均在无限精度整数域（硬件等效 `17-bit` 无符号扩展）判断，杜绝 `16-bit` 截断回绕逃逸；任一访问触及 `>= L1_MAX_LINES (0x2000)`、超出 `ACC_BANK0/1` 512 行上限、或访问未实现窗口，均在写入前零脏写阻断并触发 **`IRQ_L1_OOB (bit2)`**。
2. **`0x0000` 合法首址防呆铁律**：`0x0000` 是 `L1 BG0` 第 0 行完全合法的物理地址。在 Per-Channel（`gran == 1`）模式下读取 `CSR_QUANT.l1_zp_addr` 或在 `res_add_en == 1` 时读取 `CSR_PPU_ATTR.res_l1_addr`，**严禁对 `addr == 0x0000` 做空指针特判跳过**（该边界由 `TC-PV-04` 强制锁定）。
3. **零维度空操作安全吞单**：`TMA_LOAD_2D / STORE_2D` 的 `rows == 0 || row_bytes == 0`、`TMA_COPY_L1` 的 `line_cnt == 0`、`MXU_GEMM` 的 `m_tiles/k_tiles/n_tiles` 任一为 `0`、`PPU_STORE` 的 `m_tiles/n_tiles` 任一为 `0`、`VEC_*`（L1 模式）的 `rows == 0 || vec_len == 0`，均属合法空操作，直接无副作用退休而不报错。

### 3.2 `TMA` 行尾 `act_zp` 填充（`SW-ECO-03`）与 `MXU_GEMM` 跨 `K0` 恒等算术契约

1. **`TMA_LOAD_2D` 非对齐尾块 `act_zp` 填充与部分行保留**：
   对每行 `row_bytes` 字节，设末尾不足 `32 B` 的有效尾字节数为 $T_b = \text{row\_bytes} \bmod 32$（若 $T_b \in [1, 31]$）：
   - 当 **`zero_pad_en == 1`** 时，模型将目标 L1 尾行的高位字节槽 $[T_b .. 31]$ 精确填充为 **`CSR_TMA_LD_SHAPE.pad_val[7:0]`**。依据 **`SW-ECO-03`** 跨栈契约，编译器在非对称 INT8 量化输入激活场景下将 `pad_val[7:0]` 设为**输入激活真实零点 `act_zp`**（与 `PPU` 输出侧的 `relu_zp` 彻底解耦），使填充列在去零点后的真实浮点值为 $0$，彻底消除传统补 `0` 导致的 $- \text{act\_zp} \cdot \sum W_{\text{tail}}$ 系统性偏置；
   - 当 **`zero_pad_en == 0`** 时，模型仅改写尾行的低 $T_b$ 字节，**原封不动保留右侧 $[T_b .. 31]$ 的既有 L1 字节**；
   - **`TMA_COPY_L1` 2D 尾掩码**：`mode_2d == 1` 时按 `(rows, row_bytes)` 与 `(l1_stride_lines, src_stride)` 逐行复制，仅覆盖每行有效字节，严禁覆写行尾剩余字节及行间间隙行（由 `TC-PV-06` 以 `0xA5` 哨兵锁定）。
2. **`MXU_GEMM` 6D 分形乘加与跨 `PHYS_K0 ∈ {8, 4, 2}` 位精确恒等性**：
   激活矩阵 $A[M_t, K_t]$ 按 2D 行主序存于 L1（行步长 $\lceil K_{\text{tiles}} \cdot 8 / 32 \rceil$ Lines）；权重矩阵 $B[K_t, N_t]$ 按 6D 分形布局 `(k_sub, n_sub, k0=8, n0=16)` 铺放，每个 `8×16` 微块占连续 `4` 条 L1 Line（`128 B`），元素 $(k_0, n_0)$ 精确位于行 `l1_b + (k_sub * N_tiles + n_sub) * 4 + (k0 >> 1)` 的第 `(k0 & 1) * 16 + n0` 字节。对每个输出微块 $(m_{\text{sub}}, n_{\text{sub}})$ 内的元素 $(m_0, n_0)$，模型执行二进制补码 32-bit 乘加：
   $$\text{acc}[m, n] = \text{wrap\_i32}\!\left((\text{acc}_{\text{prev}}[m, n] \text{ if } \text{acc\_en} \text{ else } 0) + \sum_{k=0}^{K_{\text{tiles}} \cdot 8 - 1} \text{int32}(A[m, k]) \cdot \text{int32}(B[k, n])\right)$$
   因为在模 $2^{32}$ 整数加法群上加法严格满足结合律与交换律，`GEN1_4T (K0=8)` 单拍累加 8 项、`KV260_K4 (K0=4)` 分 2 拍累加各 4 项与 `KV260_K2 (K0=2)` 分 4 拍累加各 2 项在数学上 **100% 逐比特恒等**——因此单一逻辑 `PV Model` 即可同时作为三套折叠度 RTL 网表的唯一 `0-ULP` 黄金真值。

### 3.3 `PPU_STORE` Option A 六级 64-bit `RNE / RTZ` 数学方程与 `VEC` SIMD/标量语义

1. **量化定点静态/动态量辨析**：仿射量化将实数复合乘子 $M_n = \frac{s_X s_{W,n}}{s_Y}$ 离散化为 $\frac{\text{scale\_u16}[n]}{2^{\text{shift}}}$。其中分形权重 $B$ 与含零点补偿的 `INT32` 偏置 $\text{bias}[n]$ 为编译期静态常量，`scale_u16 / shift / zp_i16` 为离线校准固化的先验标尺，而激活 $A$ 与残差 $\text{res\_i8}$ 为运行期未知动态输入。面对动态输入超出离线校准范围的极端大值，`PPU` 依靠首级 **`INT64` 宽化防回绕** 与末级 **`[-128, +127]` 饱和钳位** 守住数值安全底线。
2. **`PPU_STORE` Option A 不可颠倒的六级物理计算序**（`TC-PV-02 / TC-PV-03` 严格锁定）：
   - **Stage 1（`INT64` 宽化加偏置）**：$v = \text{int64}(\text{acc}_{\text{i32}}) + (\text{int64}(\text{bias}_{\text{i32}}[n]) \text{ if } \text{bias\_en} \text{ else } 0)$（`33-bit` 有符号，消除 `INT32` 加法溢出）；
   - **Stage 2（49-bit 无溢出缩放乘法）**：$p = v \cdot \text{uint64}(\text{scale\_u16}[n])$（极端情况下 $|v| \le 2^{32}, \text{scale} \le 65535$，乘积最宽需 **49-bit 有符号**，在 `INT64` 内零截断）；
   - **Stage 3（对称幅值右移舍入 `RNE / RTZ` 加零点）**：令 $s = \text{shift\_amt} \in [0, 47]$：
     - 若 $s = 0$，无损直通 $r = p$；
     - 若 $s > 0$，取符号 $\sigma = \text{sign}(p)$、绝对值 $a = |p|$、整商 $q_0 = a \gg s$、余数 $\text{rem} = a \mathbin{\&} ((1 \ll s) - 1)$ 与半值门限 $h = 1 \ll (s - 1)$：
       - **`RNE`（`round_mode == 0`，向最近偶数舍入）**：当 $(\text{rem} > h)$ 或 $(\text{rem} == h \land (q_0 \mathbin{\&} 1) == 1)$ 时 $q_{\text{mag}} = q_0 + 1$，否则 $q_{\text{mag}} = q_0$；恢复符号 $r = \sigma \cdot q_{\text{mag}}$；
       - **`RTZ`（`round_mode == 1`，向零截断）**：$r = \sigma \cdot q_0$（注意负数亦向零截断而非算术右移向 $-\infty$ 取整！）；
     - 叠加输出零点：$q = r + \text{int64}(\text{zp\_i16}[n])$；
   - **Stage 4（激活与截断 — 严格先于残差加！）**：`NONE` 保持 $u = q$；`RELU` 取 $u = \max(q, \text{zp\_i16}[n])$；`CLAMP / RELU6` 取 $u = \min(\max(q, c_{\min}), c_{\max})$；
   - **Stage 5（可选残差累加）**：若 `CSR_POSTOP.res_add_en == 1`，从 `CSR_PPU_ATTR.res_l1_addr` 读取对应 `INT8` 残差并累加 $w = u + \text{int64}(\text{res\_i8})$（注意：激活后加残差是 Option A 硬件不可颠倒契约，确保负激活经 `RELU` 归零后再叠加负残差仍保留真实负残差值）；
   - **Stage 6（末级 `INT8` 饱和写回 L1）**：$y = \min(\max(w, -128), +127)$，按有效行步长 `eff_stride = (dst_stride != 0) ? dst_stride : ceil(N_tiles * 16 * out_elem_B / 32)` 写回 L1（`INT8` 下 `out_elem_B = 1`，`Iter-2A/2B` `FP16/BF16` 出站下 `out_elem_B = 2`）。
3. **`VEC_ADD / SUB / MUL / MAX` 统一 SIMD 与 1-Lane 标量语义**：
   - 当 `DST` 解引用后落入标量区间 `[0xF004, 0xF0FF]` 时，自动退化为 **1-Lane 32-bit 标量运算** 并写回 `Scalar RF`；落入 L1 时按 `CSR_VEC_SHAPE` 的 `(rows, vec_len, row_stride_lines, row_bcast_en)` 执行 `INT8 / INT32` 逐元素运算；
   - **饱和与回绕语义（`FLAGS[5] = sat_en`）**：对 `VEC_ADD / VEC_SUB / VEC_MUL`，`sat_en == 1` 时在更高位宽算术下按有符号范围饱和钳位（`INT8` 钳位至 `[-128, +127]`，`INT32` 钳位至 `[-2^31, 2^31-1]`）；`sat_en == 0` 时执行标准二进制补码低位截断回绕（`VEC_MAX` 无饱和标志位，`FLAGS[5]` 须为 `0`）；
   - **`row_stride_lines == 0` 默认规则**：按每行有效字节紧凑步长 $\max(1, \lceil \text{vec\_len} \cdot \text{elem\_B} / 32 \rceil)$ 自动步进；
   - **`row_bcast_en == 1` 行广播规则**：从 `SRC1` 紧凑 1D 数组取第 $r$ 个标量元素广播至第 $r$ 行全部 `vec_len` 个通道；每行末尾不足 `32 B` 的右侧字节严格保持 L1 原值零覆写（`TC-PV-06` 锁定）。

---

## 4. 全 `6/6` 硬件异常、双终态模型与端到端数值/执行走查算例

### 4.1 `6/6` 硬件异常语义与 `ST_FAULT_DRAIN → ST_FAULT` vs `ST_RESET_DRAIN → ST_IDLE` 双终态对齐

为了使 Host Runtime、独立盲测套件与硬件验证在异常场景下观察到 **100% 一致的寄存器状态机语义**，`PVModel` 严格对齐 [`2.1a Global CSU`](../../rtl/docs/2.1a_frontend_csu_lld.md) 的两阶段排空双终态协议（对应 **图 2-1 ③** 右栏）：

1. **终态 A · 核内硬件异常（`ST_FAULT_DRAIN → ST_FAULT (2'b11)`）**：
   一旦取指、译码、越界校验、外部访存、事件计数、循环栈或死锁判定触发表 4-1 中任意 1 类硬件异常，`PVModel` 立即停止后续取指与未提交的片上写操作（等效硬件排空期屏蔽 `l1_we` 抽干在途 AXI），将状态机切至 **`ST_FAULT (2'b11)`**，精确置位 `CSU_IRQ_STATUS` 对应错误位并冻结首次故障字索引 `fault_pc`；**严禁在故障当拍自动清核、自动清零 `G0` 或自动退回 `ST_IDLE`**，从而让 Host Runtime 与 `4.1` DV 能够像在真实硅片上一样安全读取 `fault_pc / irq_status / comp_code` 诊断现场。
2. **终态 B · 宿主显式软复位（`ST_RESET_DRAIN → ST_IDLE (2'b00)`）**：
   当 Host 调用 **`PVModel.reset(global_rst=...)`** 或经 `pv_worker.py` 发送 `MSG_SOFT_RESET` 时，模型按双粒度精确执行与 `Global CSU` 等价的复位语义：
   - **`CORE_RST_MASK[0] = 1`（`global_rst=False`，单核热恢复）**：清空 5 条管道队列、Loop 栈、`@AGU`、`EVT[0..15]` 与 `G1..G6` Shadow CSR（恢复 `CSR_POSTOP_0..3 = 48'h0000_007F_FF80`），状态翻回 **`ST_IDLE (2'b00)`**，同时**完整保留 `G0: CSR_EXT_BASE_0..7`** 免除宿主重配；
   - **`GLOBAL_RST = bit[31] = 1`（`global_rst=True`，全片冷复位）**：除执行上述核内清零外，同步清零 `G0: CSR_EXT_BASE_0..7`、`CSU_IRQ_STATUS / ENABLE`、`comp_code` 与 PMU 计数，使模型完全回到上电初始态。

**表 4-1：`PVModel` 全 6 类硬件异常触发源、返回码与精确 `fault_pc` 对齐表**

| 异常中断位 | 掩码 | 精确触发场景（`PVModel` 与 RTL 双端 1:1 一致） | `PvRunResult.status` | `fault_pc` 冻结语义 |
| :--- | :---: | :--- | :---: | :--- |
| **`IRQ_ILLEGAL_INSN`** | `0x02` (`bit1`) | 门铃未对齐/长度为 0；非法编码或未激活 P2/P3 指令；任意 `rsvd(0)!=0`；`CFG_SETI` 写 `G0` / 未定义槽 / 非法位；写只读 `S0..S3` 或 `>0xF0FF`；未遇 `HALT` 跑出 `cmd_len` | `NPU_ERR_HW_FAULT (-4)` | 门铃错为 `0`；其余为触发非法指令字偏移 `PC` |
| **`IRQ_L1_OOB`** | `0x04` (`bit2`) | `TMA / MXU / PPU / VEC` 任一 L1 访问 `>= 0x2000`、`ACC` 越出 `[0xC000,0xC1FF] ∪ [0xC800,0xC9FF]` 或访问未实现 `L2_WIN / LUT_SRAM` | `NPU_ERR_HW_FAULT (-4)` | 触发越界微操作的发射 `PC` |
| **`IRQ_AXI_BUS_ERR`** | `0x08` (`bit3`) | `IFETCH`、`TMA_LOAD_2D` 或 `TMA_STORE_2D` 访问命中 `PvMemoryModel` 故障区间或非法未映射 `shm` 地址 | `NPU_ERR_HW_FAULT (-4)` | 触发总线错指令的 `PC` |
| **`IRQ_EVENT_OVF`** | `0x10` (`bit4`) | `SET_EVENT` 退休时对应槽位计数已为 `15`，再 `+1` 溢出 | `NPU_ERR_HW_FAULT (-4)` | 触发溢出的 `SET_EVENT` `PC` |
| **`IRQ_LOOP_STACK_ERR`** | `0x20` (`bit5`) | `LOOP_BEGIN` 激活已 `active==1` 的同层 `lvl`，或孤立 `LOOP_END` 命中 `active==0` | `NPU_ERR_HW_FAULT (-4)` | 触发违例循环指令的精确 `PC` |
| **`IRQ_WDT_TIMEOUT`** | `0x40` (`bit6`) | 5 管道全阻塞于 `WAIT_EVENT` 且前端停滞（`not made_progress`）或达 `max_steps` | `NPU_ERR_TIMEOUT (-5)` | 死锁停顿处前端 `PC` |

### 4.2 综合数值与五管道异步执行走查算例（Worked Example）

下面以一组**小规模教学闭合算例**（输入逻辑维度 $M = 16, K = 10, N = 16$，非对齐 $K = 10$ 按 `K0 = 8` 硬件补齐为 $K_{\text{pad}} = 16$ 拆为 `2` 个 $K_{\text{chunk}} = 8$ 乒乓块；在大规模真实负载下编译器会按 L1 容量扩至如 $64\times 64\times 64$ 宏块与 `4–16` 轮硬件循环，底层机理完全一致）串联演示发射期快照、跨 BG `@AGU` 乒乓、`act_zp` 尾块填充、`PPU` 64-bit `RNE` 半值/49-bit 极值/Option A 级序以及双终态异常恢复：

```mermaid
sequenceDiagram
    participant FE as "Frontend Issue (快照)"
    participant LD as "Pipe 0: TMA_LD"
    participant MX as "Pipe 2: MXU"
    participant PP as "Pipe 3/1: PPU→TMA_ST"

    FE->>LD: "PC=1 Chunk0 TMA_LOAD_2D(@AGU0=0x0010, row_bytes=8) + SET(e0)"
    FE->>MX: "PC=3 WAIT(MXU, e0) [入 MXU FIFO，零阻塞前端]"
    FE->>LD: "PC=4 覆写 CSR(row_bytes=2, pad_val=0xEC) + 翻 @AGU0=0x0210 派 Chunk1"
    LD-->>MX: "Chunk0 落 Ping 0x0010 唤醒 MXU；Chunk1 行尾 [2..31] 填 act_zp=-20"
    MX->>PP: "两块累加 INT8xINT8->INT32 写 ACC_BANK0(0xC000)，唤醒 PPU"
    PP-->>PP: "Ch0: 64.5->64(RNE)+zp(0x0000)=66 | Ch1: RELU(-66)+(-5)=-5 | Ch2: 49b->64"
    PP-->>FE: "TMA_ST 写 256B 记 epoch_write_log，64B 0xA5 哨兵完好，HALT 归零"
```

**图 4-1：双缓冲异步快照、`act_zp` 行尾填充与 `PPU` Option A 精确算术端到端走查时序图**

#### 1. 主路径：双缓冲异步快照 + `act_zp` 填充 + `PPU` 精确算术走查
- **输入配置**：`EXT_BASE[4] = 0x0001_0020_0000`（`> 4 GB` 激活输入，`act_zp = -20 = 0xEC`）、`EXT_BASE[0] = 0x0001_0010_0000`（分形权重）、`EXT_BASE[5] = 0x0001_0030_0000`（输出区，末尾追加 `64 B 0xA5` 哨兵）；Per-Channel 非零输出零点表刻意常驻 L1 首行 **`l1_zp_addr = 0x0000`**（测试合法零首址防呆）；激活写指针 `@AGU0` 错开置位 **`base_acc = 0x0010`（`BG0` 占 `0x0010..0x001F`，`16` 行，与 `0x0000` 零地址冲突）**，配置 `pp_xor = 0x0200, pp_lvl_mask = 0b0001`（Pong 翻转落入 `0x0210..0x021F`），校验 `(0x0010 ^ 0x001F) = 0x000F < (0x0200 & -0x0200) = 0x0200` 严格满足 **`SW-ECO-02`** 无混叠充要式。
- **步骤 1（异步发射期按值快照）**：
  1. `PC=0`：`CFG_SETI CSR_TMA_LD_SHAPE = (rows=16, row_bytes=8, pad_val=0x0000)` → 前端全局 CSR 更新为 Chunk 0（列 `0..7`）；
  2. `PC=1`：`TMA_LOAD_2D(zpad=0, dst=@AGU0)` → **发射拍快照**：`@AGU0` 解引用为 Ping `0x0010`，深拷贝 `CSR_TMA_LD_SHAPE(row_bytes=8)` 打包为 `PipeMicroOp` 压入 `pipe_q[TMA_LD]`；随后 `PC=2` 压入 `SET_EVENT(TMA_LD, e0)`；
  3. `PC=3`：**先发 `WAIT_EVENT(MXU, e0, consume=1)`** 压入 `pipe_q[MXU]`（**不阻塞前端！**）；
  4. `PC=4`：前端零等待将 `@AGU0` 翻至 Pong `0x0210`，立即执行 `CFG_SETI CSR_TMA_LD_SHAPE = (rows=16, row_bytes=2, pad_val=0x00EC)` 覆写全局 CSR 并派发 Chunk 1（尾块列 `8..9`，`zpad=1`）进入 `pipe_q[TMA_LD]`——此时 `pipe_q[TMA_LD]` 队头的 Chunk 0 快照仍锁存 `0x0010` 与 `row_bytes=8`，**零 WAR 污染**。
- **步骤 2（`TMA_LD` Chunk 1 行尾 `act_zp` 填充 — `SW-ECO-03` 数值校验）**：
  Chunk 0 退休装载 `16 行 × 8 B`（列 `0..7`）至 Ping `0x0010` 并置 `EVT[0] = 1`，唤醒 `MXU` 计算 Chunk 0（同时原子将 `EVT[0]` 减回 `0`）；随后 Chunk 1 退休装载最后 `2` 列（列 `8..9`，`row_bytes = 2`）至 Pong `0x0210`，因 `zpad = 1`，硬件与 `PVModel` 将该 `32 B` L1 行尾全部剩余槽 `[2..31]` 填入 **`pad_val[7:0] = -20 (0xEC)`**。`MXU` 执行 Chunk 1（`K0 = 8`）实际消费每行前 `8` 字节（有效列 `[0..1]` + 尾部 `6` 个填充列 `[2..7]`）；设该 `6` 列对应权重之和 $\sum W_{\text{tail}} = +18$，去零点后尾列净内积贡献为 $(-20 - (-20)) \times 18 = \mathbf{0}$（若误补 `0` 将静默引入 $+360$ 偏置！）。
- **步骤 3（`PPU_STORE` Option A 关键边界通道数值核算）**：
  设 `MXU_GEMM` 落入 `ACC_BANK0 (0xC000)`，随后 `PPU_STORE`（`gran=1, shift=15, l1_zp_addr=0x0000, act=RELU, res_add_en=1, round_mode=RNE`）逐通道精确运算：
  - **通道 0（偶数半值 `RNE` 边界）**：`acc + bias = 256`、`scale_u16 = 8,256` → `p = 2,113,536`；$2^{15} = 32,768$，整商 $q_0 = 64$、余数 $\text{rem} = 16,384 = h$（精确 `64.5`），因 $q_0$ 为偶数，`RNE` 严格舍入为 **`64`**；加 `zp[0] = 2`（正确读取 `0x0000` 非空跳过！）得 `66` → `RELU(66, 2) = 66` → 加 `res = 0` → 饱和输出 **`66`**；
  - **通道 1（负奇数半值 `RNE` vs `RTZ` 边界）**：`acc + bias = -256`、`scale_u16 = 8,384` → 精确商 `-65.5`；`RNE` 奇商进偶得 **`-66`**（`RTZ` 向零截断得 `-65`）；加 `zp[1] = 0` → `RELU(-66, 0) = 0` → 叠加 `res = -5`（**Option A 激活严格先于残差加**）→ 最终精确输出 **`-5`**（而非先加残差再 ReLU 错得 `0`！）；
  - **通道 2（49-bit 防溢出极限边界）**：`acc = 2,147,483,647`、`bias = 0`、`scale_u16 = 65,535`、`shift = 41` → 精确 `INT64` 乘积 **`140,735,340,806,145`**（47-bit 无符号），右移 $2^{41}$ 得 `63.999023...` → `RNE` 精确输出 **`64`**（若用 `INT32` 中间乘积会直接回绕崩溃）。
- **步骤 4（退休与账本闭环）**：`TMA_STORE_2D` 将 `16 × 16 = 256 B` 写回 `0x0001_0030_0000` 并向 `epoch_write_log` 追加 `(epoch=0, 0x0001_0030_0000, 256B)`；末尾 `64 B 0xA5` 哨兵完好无损；`HALT(comp_code=0x42)` 等 5 队列全空后返回 `status = NPU_OK, irq_status = 0x01, evt = [0]*16`。

#### 2. 边界对照：异常冻结 `ST_FAULT` 与 `CORE_RST` 恢复走查
若将上述程序中 `PC=5` 替换为越界加载 `TMA_LOAD_2D(dst=0x2000)`：① `pipe_q[TMA_LD]` 执行前 17-bit 边界检查立判 `0x2000 >= 8192`，零脏写中止并进入 **`ST_FAULT (2'b11)`**，返回 `status = NPU_ERR_HW_FAULT (-4), irq_status = 0x04 (L1_OOB), fault_pc = 5`，且 **`G0 (EXT_BASE[0..7])` 完好保留**；② 随后 Host 下发 `MSG_SOFT_RESET(0x0000_0001)`（`CORE_RST`），状态机清零核内队列/CSR 返回 **`ST_IDLE (2'b00)`** 且保留 `G0`，下一轮合法推理无需重配基址表即可直接复跑达到 `0-ULP`。

---

## 5. `pv_worker.py` POSIX `mmap` 零拷贝 IPC 帧协议与使用指南

### 5.1 进程隔离动机、`ShmMappedMemoryModel` 零拷贝池与四阶段交互时序

为了在 macOS arm64 与 KV260 Linux aarch64 双平台上彻底规避 `libpython` 动态库版本碎片与 GIL 崩溃，同时避免每次提交作业把数 MB 权重与特征图通过匿名管道反复序列化拷贝，`3.3 Host C Runtime (pv_backend.c)` 与 `verif/pv_model/pv_worker.py` 采用 **“单一后备文件 POSIX `mmap` 共享 DMA 池 + 标准输入/输出定长二进制帧协议”** 的零拷贝双进程架构（同时保留 `inproc=1` 进程内直调回调扩展模式，供单进程 C 测试提速）。

之所以选用**单一普通后备文件 `open() + mmap()`** 而非 `shm_open()`，是因为 macOS 内核对 `shm_open` 路径名存在严格的 31 字节长度硬上限，且频繁为每次 `hal_alloc_dma` 创建独立共享对象会带来大量 IPC 往返与文件描述符泄漏风险。由 `pv_backend.c` 在初始化阶段一次性开辟固定大小的虚拟 DMA 池，每次下发 `MSG_SUBMIT_JOB` 时仅在帧尾附带 `N` 条活跃区间三元组 `(dma_paddr, size_bytes, shm_offset)`，`pv_worker.py` 用 `ShmMappedMemoryModel` 原地直接读写共享内存页，将均摊跨进程通信开销压至 **`< 0.8 ms/job`**。

![pv_worker.py POSIX mmap 零拷贝定长二进制帧 IPC 协议与交互时序](../../docs/assets/verif_pv_ipc_frame.svg)

**图 5-1：`pv_worker.py` POSIX `mmap` 零拷贝定长二进制帧 IPC 协议四阶段交互时序与字节布局图**

对照 **图 5-1** 左半区，完整交互周期分为四阶段：
- **阶段 1（建池与能力自发现）**：`pv_backend.c` 创建并 `mmap` 单一后备文件，`fork/exec` 拉起常驻 `pv_worker.py`，发送 `MSG_QUERY_CAPS (0x0001)` 校验 `isa_ver = 0x0101_0000`、`cap_mask = 0x1` 与 `sku_geom = 0x1040_0448`；
- **阶段 2（DMA 零拷贝装填与区间表下发）**：C 侧直接向 `mmap` 页写入指令流、分形权重与输入激活，经管道仅发送 `88 + 24*N` 字节的轻量 `MSG_SUBMIT_JOB (0x0002)` 帧；
- **阶段 3（原地零拷贝位精确执行）**：`pv_worker.py` 构造 `ShmMappedMemoryModel` 直接映射共享视图，`PVModel` 原地读取输入并直接将输出写回 `mmap` 页，零张量拷贝税；
- **阶段 4（回包、软复位与优雅退出）**：Worker 回传 `44 B` 响应帧（含 `status / cycles / pipe_busy[5] / comp_code / irq_status / fault_pc`），C 侧零拷贝直读结果并按需执行 `MSG_SOFT_RESET (0x0003)` 或 `MSG_SHUTDOWN (0x0004)` 干净退出。

### 5.2 定长二进制帧协议字节布局表与防断不变量

下表与 [`sw/runtime/docs/p1_runtime_hal_lld.md`](../../sw/runtime/docs/p1_runtime_hal_lld.md)（`sw/runtime/hal/npu_pv_ipc.h`）逐字节锁死，全字段采用 **Little-Endian** 编码（对应 **图 5-1** 右半区）：

**表 5-1：`pv_worker.py` Little-Endian 定长二进制帧协议契约总表**

| 帧类型 / 消息名 | `msg_type` (`u32`) | Request Payload 结构（Python `struct` 格式与字节语义） | Response Payload 结构（Python `struct` 格式与字节语义） |
| :--- | :---: | :--- | :--- |
| **通用 8 B 帧头** | `<II` | `msg_type (u32)`, `payload_len (u32)` | `msg_type \| 0x8000_0000 (u32)`, `payload_len (u32)` |
| **`MSG_QUERY_CAPS`** | `0x0001` | 空载荷（`payload_len = 0`） | **`32 B`** `<iIQIIII`：`status(i32), isa_ver(u32), cap_mask(u64), sku_geom(u32), num_cores(u32), l1_kb(u32), l2_kb(u32)` |
| **`MSG_SUBMIT_JOB`** | `0x0002` | **`88 + 24*N B`**：固定头 `<IQII8QI`（`core_mask(u32), cmd_paddr(u64), cmd_len(u32), timeout_ms(u32), ext_base[8](8×u64), num_regions(u32)`）+ `N` 条 `<QQQ`（`dma_paddr(u64), size_bytes(u64), shm_offset(u64)`） | **`44 B`** `<iQ5IIII`：`status(i32), total_cycles(u64), pipe_busy[5](5×u32), comp_code(u32), irq_status(u32), fault_pc(u32)` |
| **`MSG_SOFT_RESET`** | `0x0003` | **`4 B`** `<I`：`[31] GLOBAL_RST`，`[3:0] CORE_RST_MASK` | **`4 B`** `<i`：`status(i32)`（`0 = NPU_OK`） |
| **`MSG_SHUTDOWN`** | `0x0004` | 空载荷（`payload_len = 0`） | **`4 B`** `<i`：返回 `status(i32) = 0` 后冲刷管道并以退出码 `0` 干净退出 |

> **线协议三条防断硬不变量**：① 所有响应帧头首字恒为 `req_msg_type | 0x8000_0000`；② `MSG_SUBMIT_JOB` 强制校验 `core_mask == 0x1`（Gen-1 单核）且 `payload_len == 88 + 24 * num_regions`，违者立即返回 `NPU_ERR_INVALID_ARG (-1)`；③ 当 `PVModel` 捕获任意硬件异常或死锁时，IPC 通道绝不断裂，仍正常回传 `44 B` 响应体，通过 `status = NPU_ERR_HW_FAULT (-4)` 或 `NPU_ERR_TIMEOUT (-5)` 连同精确 `irq_status` 与 `fault_pc` 交由调用方诊断恢复。

### 5.3 独立运行、联调 CLI 指南与常见故障排障

本模块完全基于 Python 3 标准库构建，无需任何第三方包或商业 EDA 工具。集成工程师可通过以下命令自发现参数、独立运行常驻 Worker 或验证全链路：

```bash
# 1. 自发现 pv_worker.py 命令行参数与默认选项
python3 verif/pv_model/pv_worker.py --help

# 2. 手动拉起常驻二进制帧 Worker（供 C Runtime PVBackend 联调）
python3 verif/pv_model/pv_worker.py --shm /tmp/npu_dma.shm --shm-size 16777216 --iter1-p1

# 3. 经 Host C Runtime CLI 端到端运行 .npub 并校验 0-ULP
./sw/runtime/build/npu_mlp_smoke --backend pv --dev "inproc=1" --npub mlp2_16x64x64_res.npub --verify

# 4. 运行 PV Model 全部 8 项独立白盒单测（TC-PV-01..08）
python3 -m unittest discover -s verif/pv_model -p "test_*.py" -v
```

**表 5-2：`PV Model` 与 `pv_worker.py` 集成联调常见故障排障表**

| 故障现象或错误码 | 高概率根因 | 定位方法与修复措施 |
| :--- | :--- | :--- |
| **`NPU_ERR_INVALID_ARG (-1)`** | `MSG_SUBMIT_JOB` 帧长不等于 `88 + 24*N`，或 `core_mask != 0x1`，或 `cmd_paddr` 未 64B 对齐 / `cmd_len` 非 8B 倍数 | 核对 C 侧 `struct` 对齐与打包字节序（必须无隐式 padding 且 Little-Endian）；检查 `cmd_paddr[5:0] == 0` |
| **`NPU_ERR_HW_FAULT (-4)` + `irq_status = 0x02`** | 指令流包含非零 `rsvd(0)` 位、在 `--iter1-p1` 下使用了未激活 P2/P3 指令、试图 `CFG_SETI` 写 `G0` 或 `shift_amt > 47` | 按返回的 `fault_pc` 反汇编该 64-bit 指令字，对照表 2-1 排查保留位与阶段能力开关 |
| **`NPU_ERR_HW_FAULT (-4)` + `irq_status = 0x04 / 0x08`** | 片上访问越出 `L1 (0x0000..0x1FFF)` 或 `ACC` 物理区间（`0x04`）；或外部 DMA 偏移落出 `num_regions` 映射区间（`0x08`） | 核对 `fault_pc` 对应指令的 `@AGU` 有效地址与 `MSG_SUBMIT_JOB` 中携带的 `(dma_paddr, size_bytes, shm_offset)` 区间范围 |
| **`NPU_ERR_TIMEOUT (-5)` + `irq_status = 0x40`** | 跨管道 `WAIT_EVENT` 令牌环路死锁或 `SET_EVENT` 缺失，导致全管道停滞且无指令可推进 | 检查循环体与 Epilogue 中 `SET_EVENT` / `WAIT_EVENT` 是否严格净零配平，确保未遗漏生产者事件 |

---

## 6. PV Model 白盒测试用例总表（`TC-PV-01..08`）与跨迭代演进

### 6.1 核心验证不变量与 `TC-PV-01..08` 白盒用例映射表

`PV Model` 自身遵循“双层校验、无自审盲区”原则：除由 `1.2`（ISA 语义）+ `4.2`（算子 QA）执行代码与详设独立只读检视、以及在 `4.1` HW DV / `4.2` Kernel QA 中持续与 `Verilator RTL` 和独立 `Fraction / FP64` 数学真值双向对拍外，`verif/pv_model/test_pv_model.py`（测试类 `TestPvModel`）维护了 **8 项**覆盖全部核心架构不变量的独立白盒自动化单测：

**表 6-1：`PV Model` 8 项白盒测试用例映射总表（`verif/pv_model/test_pv_model.py` · `TestPvModel`）**

| 用例编号 | 精确测试函数名（`TestPvModel`） | 核心验证不变量与边界构造 | 量化通过判据 |
| :--- | :--- | :--- | :--- |
| **`TC-PV-01`** | `test_csu_identity_and_mmio` | 读取 `CSU_ISA_VER / CAP_MASK_LO / CAP_MASK_HI / SKU_GEOM` 复位值；向只读 `CSU_ISA_VER` 写入 `0xDEAD_BEEF` 施写保护攻击；向 `CSU_EXT_BASE0_LO/HI` 写入 `> 4 GB` 48-bit 地址 `0x000A_BEEF_1234_5640` 并拼接回读 | 4 项身份证寄存器等于 SSOT 常量（`CAP_HI == 0`）；只读寄存器遭写入后零篡改；`(hi << 32) \| lo == 0x000A_BEEF_1234_5640` 逐比特一致 |
| **`TC-PV-02`** | `test_rne_and_rtz_halfway_ties` | 验证 `shift_round_signed()` 在 `shift=1` 下正负 4 象限半途平局 `{±1, ±3, ±5, ±7}` 的 `RNE (round_mode=0)` 舍入、`±3` 的 `RTZ (round_mode=1)` 截断及 `shift=0` 时 `-1234567` 无损直通边界 | `RNE` 精确输出 `{0, ±2, ±2, ±4}`（奇商进偶、偶商保持）；`RTZ` 精确输出 `+1 / -1`；`shift=0` 原样返回 `-1234567`（`0-ULP`） |
| **`TC-PV-03`** | `test_ppu_stage_order_act_before_resadd` | 调用 `ppu_elem_int8()` 验证 Option A 不可颠倒物理级序（激活先于残差加）：`q=-10` 经 `RELU(zp=0)` 后分别叠加 `res=-5` 与 `res=+120`；另测 `100+50` 与 `-100+(-50)` 末级 `INT8` 饱和边界 | `RELU(-10)+(-5) == -5`、`RELU(-10)+120 == 120`；正负溢出精确钳位至 `+127` 与 `-128` |
| **`TC-PV-04`** | `test_end_to_end_gemm_bias_relu_res_gt4gb` | 端到端 `16×64×16`（`M=16, K=64, N=16`）`INT8` `TMA_LOAD_2D → MXU_GEMM → PPU_STORE → TMA_STORE_2D`：4 组 `> 4 GB` 48-bit 基址、Per-Channel（`gran=1, shift=10`）且非零 `ZP` 表刻意置于 L1 首行 `0x0000`、叠加 `INT32` 偏置、`RELU` 与残差加 | `status == NPU_OK`、`comp_code == 0x42`、`irq_status == 1 << ALL_DONE`、退场 `evt == [0]*16`；`256 B` 输出与独立参考 **`0-ULP`** 全等 |
| **`TC-PV-05`** | `test_nested_loop_agu_reset_on_exit_and_step_order` | 先发 `AGU_STEP` 再发 `AGU_INIT`；构建 2 级嵌套循环（外层 `lvl=1, cnt=2, step=+4`；内层 `lvl=0, cnt=3, step=+1` 且 `reset_on_exit=1`，由内层 `LOOP_BEGIN` 快照 `init_saved`），循环体内执行 `TMA_COPY_L1(@AGU1, @AGU0)` 并写回 DDR | `status == NPU_OK`；写回 6 行首字节精确等于 `[0, 1, 2, 4, 5, 6]`，证明内层退栈准确复位基址后再按外层步长 `+4` 推进 |
| **`TC-PV-06`** | `test_tma_copy_l1_2d_tail_masking_and_vec_p1_ops` | 目的缓冲预填 `0xA5` 哨兵；执行 2D `TMA_COPY_L1`（`2 行 × 13 B` 非 32 B 对齐尾裁剪），紧接 `VEC_ADD(INT8, sat_en=1, row_bcast_en=1, rows=2, vec_len=13, row_stride_lines=0)` 验证默认行步长 `1` 与行广播 `+10 / +20` | `status == NPU_OK`；两行前 `13 B` 精确等于 `[11..23]` 与 `[53..65]`，两行尾部 `[13..31]` 共 `19 B` 保持 `0xA5` 零覆写 |
| **`TC-PV-07`** | `test_all_fault_irqs_and_doorbell_csr_reset` | 注入 9 项译码期 `ILLEGAL_INSN`（越权写 `G0`、`shift=48`、`scale_is_fp16=1`、`gemv_fold=1`、`bcast_en=1`、`PPU UINT8`、`NOP rsvd!=0`、`MOVI` 写只读 `S0`、`VEC_ADD` 标量越界）、其余 5 类异常（`L1_OOB`、`AXI_BUS_ERR`、16 连发 `SET_EVENT` `EVENT_OVF`、孤立 `LOOP_END` `LOOP_STACK_ERR`、`WAIT_EVENT` 死锁 `WDT_TIMEOUT`）及 Doorbell Shadow CSR 自动复位 | 9 项译码错误均报 `NPU_ERR_HW_FAULT`、`ILLEGAL_INSN(0x02)` 且 `fault_pc == 0`；其余 5 类精确命中对应中断位（死锁报 `NPU_ERR_TIMEOUT`）；新作业启动后 `CSR_POSTOP_0 == 0x0000_007F_FF80` 且 `CSR_MXU_SHAPE == 0` |
| **`TC-PV-08`** | `test_pv_worker_ipc_roundtrip` | 拉起 `pv_worker.py --shm <tmp> --shm-size 65536 --iter1-p1` 常驻子进程，顺序完成 `MSG_QUERY_CAPS`、`> 4 GB` 地址（`0x0001_0000_0000`）`mmap` 零拷贝 `MSG_SUBMIT_JOB`（`NOP + HALT(0x77)`）、`MSG_SOFT_RESET(0x8000_0000)` 与 `MSG_SHUTDOWN` 全协议往返 | 全部响应帧头匹配 `msg_type \| 0x8000_0000`；`QUERY_CAPS` 返回合法身份证与 `(1 core, 256 KB L1, 0 KB L2)`；`SUBMIT_JOB` 返回 `NPU_OK`、`total_cycles > 0`、`comp_code == 0x77`、`irq_status == 1`；`SHUTDOWN` 后子进程以退出码 `0` 干净退出 |

### 6.2 已知设计边界与 `Iter-2A / 2B / 3B` 演进路线

1. **当前设计边界**：① 本模型严格定位于纯功能黄金真值，不估算真实硬件周期或 L1 Bank 冲突（周期评估请使用 [`1.4 CA Model`](../ca_model/p1_ca_model_lld.md)）；② 在纯 Python 算术内核下，对 `> 10^9 MACs` 超大整网推理耗时较长，触碰表 1-1 的 `> 30 s` 反转条件时将无侵入把内层 `MXU/PPU/VEC` 矩阵算术热核替换为零依赖 C 扩展，同时 100% 保持 5 管道调度与 `pv_worker.py` 帧协议不变。
2. **跨迭代增量激活计划**：
   - **`Iter-2A`（视觉 YOLOv8s，向 `P1 完整 23 条` 及视觉 P2 扩展）**：在 `PvConfig` 增开 `CAP_IM2COL / CAP_FP16`，实现 `TMA_LOAD_IM2COL`（非对称 `act_zp` 自动边界填充）、`TMA_RESIZE`、`PPU_STORE(out_dtype=UINT8/FP16)` 出站反量化以及 `VEC_FMA / VEC_CAST (FP16)`；
   - **`Iter-2B`（3B LLM，激活 `P1 完整 23 条 → Gen-1 全量 35 条` ISA）**：增开 `CAP_W4A8 / CAP_BF16 / CAP_KV_APPEND / CAP_FP32_VEC`，补齐 `VEC_REDUCE / VEC_SFU`（含 `4 KB LUT_SRAM` 自定义查表）及全部 P2 指令（`MXU W4A8` 与 `gemv_fold=1`、`FP16/BF16→FP32`、`ACC_RESCALE`、`CFG_SET`、`TMA_KV_APPEND / TRANSPOSE`、`VEC_QUANT / PERM / CMP / SEL (V_MASK)`）；
   - **`Iter-3B`（Gen-2 20T 四核集群，激活 `全量 39 条` ISA）**：扩展 4 核 `PVCluster` 实例、`2 MB Shared L2 (0xD000..0xDFFF)` 一致性视图、`TMA_LOAD_2D.bcast` 多播及跨核 `BARRIER` 同步屏障。

> **下游验证衔接**：使用本模型产出黄金账本对真实 Verilator RTL 网表矩阵执行模块 UT、四模板随机压测、8 规则 AXI4 断言与四维覆盖率签核的完整设计，详见兄弟文档 **[`4.1` 芯片硬件验证详设（`verif/docs/4.1_hw_dv_lld.md`）](../docs/4.1_hw_dv_lld.md)**。
