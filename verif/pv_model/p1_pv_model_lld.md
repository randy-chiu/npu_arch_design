# `4.0a` 功能黄金模型（`PV Model`）详细设计（LLD）

> **文档层级**：L3 单模块详细设计（主笔席位：Seat `4.1` 芯片验证架构师；与 [`1.4 CA Model`](../ca_model/p1_ca_model_lld.md) 严格对称；经 `1.2` ISA 权威与 `4.2` 算子 QA 联合只读检视）

> **上游真源**：[全栈测试总设](../../docs/test_design_master.md) · [ISA v1.0 规范](../../arch/specs/npu_isa_v1.md) · [核内全局 Pinlist](../../rtl/docs/p1_mas_pinlist.md) · [前端与全局控制单元详设](../../rtl/docs/2.1a_frontend_csu_lld.md) · [访存与 L1 互连详设](../../rtl/docs/2.1b_tma_l1xbar_lld.md) · [计算通路详设](../../rtl/docs/2.1c_mxu_ppu_vec_lld.md) · [主机运行时与 HAL 详设](../../sw/runtime/docs/p1_runtime_hal_lld.md)

> **参数与配置真源**：[ISA 参数真源](../../arch/configs/npu_isa_v1.jsonc) · [SKU 参数真源](../../arch/configs/npu_sku_params.jsonc)

> **矩阵维度记法**：全篇矩阵乘维度严格统一为 `(M, K, N)`，对应硬件逻辑原子分形 `16 × 8 × 16`（$A[M, K] \times B[K, N] = C[M, N]$）。

---

## 一页摘要

**目标**：本模块是一套零外部依赖的位精确指令集功能黄金真值引擎（Programmer's View Model），仅依据冻结指令集规范与机器配置真源独立构建，不翻阅或复用任何 RTL 与编译器实现代码。它负责裁决任意已编译镜像或裸指令流的逐比特数值结果、片上越界行为、6 类硬件异常终态与外部内存写记录，并支持主机 C 运行时跨平台零拷贝调用。

**结论**：我们采用“纯 Python 3 标准库 + 零容忍保留位译码 + 发射期按值快照 + 5 管道异步执行队列 + `16×4-bit` 对称事件计分板 + 双终态排空模型”的核心架构，并以“单一后备文件内存映射池 + Little-Endian 定长二进制帧”实现跨进程零拷贝通信。该方案以单一逻辑真值同时覆盖 `PHYS_K0 ∈ {8, 4, 2}` 三档折叠硬件，单次两层多层感知机（MLP）耗时约 `3 ms`，均摊跨进程开销低于 `0.8 ms/job`；当前面向视觉卷积通路扩展至 `24` 条活性指令（`CSU_CAP_MASK_LO = 32'h0000_0021`，激活 `CAP_IM2COL`、`4 KB LUT_SRAM` 与 `PPU_STORE UINT8 / FP16` 出站）。

```mermaid
flowchart LR
    IN["配置真源与 48-bit 内存\n+ 作业指令流"]
    S1["1. 零容忍严格译码\n与发射期按值快照 (第 3 章)"]
    S2["2. 五管道异步 FIFO\n与 16 槽事件计分板 (第 3 章)"]
    S3["3. 片上越界护栏与\n四引擎位精确算术 (第 4 章)"]
    S4["4. 6/6 精确异常\n与双终态排空 (第 5 章)"]
    S5["5. mmap 零拷贝服务\n与全栈校验输出 (第 6 章)"]
    OUT["就地 DDR 镜像 / PvRunResult\n+ epoch_write_log + IPC 帧"]
    IN --> S1 --> S2 --> S3 --> S4 --> S5 --> OUT
```

**图 0-1：`4.0a` 功能黄金模型五阶段核心执行与服务全景图。**

**表 0-1：按读者角色的推荐阅读路径**

| 读者角色 | 推荐阅读顺序 | 重点关注内容 |
| :--- | :--- | :--- |
| 首次接触本模块的工程师 | 一页摘要 → 第 1 章 → 第 2 章 → 第 7 章 | 四重硬约束、路线权衡反转条件与顶层隔离边界 |
| 指令集架构师与硬件验证工程师 | 第 3 章 → 第 5 章 → 附录 A / B | 发射按值快照、地址异或规则、双终态与白盒用例表 |
| 算子与编译器开发者 | 第 3.2.2 节 → 第 4 章 → 附录 A | 跨折叠度恒等算术、六级后处理舍入序与尾块零点填充 |
| 主机运行时与外部集成者 | 第 6 章 → 附录 A → 附录 C | 零拷贝跨进程帧协议、命令行排障与分阶段演进差异 |

---

## 1. 目标：功能黄金模型要解决什么问题

### 1.1 核心工程问题与四重物理硬约束

在端侧神经网络处理器（NPU）的全栈验证体系（[全栈测试总设](../../docs/test_design_master.md)）中，验证架构必须回答两个相互正交的核心问题：**“芯片与指令流算得对不对（逐比特数值与精确异常）”**与**“物理跑得快不快、瓶颈卡在哪条硬件通路上（时钟周期与总线争用）”**。

本仓库在顶层将两套参考标尺物理隔离：功能黄金模型（本模块）只裁决数值与异常真值，周期精确模型（[1.4 CA Model](../ca_model/p1_ca_model_lld.md)）只裁决时钟拍数与带宽瓶颈，两者互不导入。围绕功能真值裁决这一单一职责，以下四重物理与工程硬约束唯一决定了本模块的设计形态：

1. **零硬件源码共享的盲测隔离约束**
   - 若功能模型翻看或照抄硬件描述源码，硬件对位域、舍入或边界的理解偏差会被同步带入参考模型，导致两者同时算错却在比对中呈现虚假的零误差通过。
   - 本模块只能单向消费冻结指令集规范、引脚契约与配置真源；在全栈验证中向下约束多档 RTL 与实板输出逐比特一致，向上接受独立高精度浮点与有理数数学真值的二次证伪。
2. **无标量核五管道异步解耦与发射快照约束**
   - 芯片没有核内通用标量处理器（No-SU），也不设硬件动态指令重排，五条异步执行管道完全依靠 `16×4-bit` 事件令牌与前端发射拍状态快照协同。
   - 合法双缓冲指令流常先向矩阵管道发射等待事件，再向搬运管道发射生产事件，且在前序计算未退休时立刻覆写共享影子配置寄存器（Shadow CSR）；顺序单线程立即执行模型会在此类合法流上误报死锁或读到被污染的配置。
3. **跨物理折叠度零重编等价与定点微语义约束**
   - 同一份 `.npub` 二进制必须在 `GEN1_4T`（`PHYS_K0 = 8`）、`KV260_ITER3A_K4`（`PHYS_K0 = 4`）与 `KV260_ITER1_K2`（`PHYS_K0 = 2`）三套网表上产出逐字节零误差一致的片外输出。
   - 模型作为与折叠度解耦的逻辑 `16×8×16` 黄金真值，必须精确守住 49-bit 防溢出缩放乘法、奇偶半值舍入、行尾激活零点填充、`0x0000` 合法首址防呆与 6 类硬件异常双终态语义。
4. **跨开发机与实板平台的零动态库崩溃对接约束**
   - 主机 C 运行时的功能仿真后端需要在 macOS arm64 与 KV260 Linux aarch64 双平台上无缝拉起本模型，并共享数十 MB 的张量内存池。
   - 若在 C 进程内直接静态链接 `libpython` 嵌入解释器，不同操作系统的 Python 动态库路径差异与全局解释器锁（GIL）极易诱发跨平台 ABI 崩溃。

### 1.2 输入、输出与非目标边界

表 1-1 界定了本模块精确的输入、输出边界与明确不承担的职责（Non-Goals）。完整的模块契约速查卡与公开数据结构字段全表集中收录于附录 A。

**表 1-1：`4.0a` 功能黄金模型精确输入、输出与非目标边界**

| 方向 / 边界 | 契约实体 | 来源或去向 | 关键语义与必须守住的不变量 |
| :--- | :--- | :--- | :--- |
| 输入 1 | 硬件配置真源常量 | ISA 与 SKU `.jsonc` 真源 | 派生全部操作码、64 槽配置寄存器地址与 7 位中断掩码，禁止手写魔数 |
| 输入 2 | 门控配置 `PvConfig` | 验证脚本或 CLI 入口 | 控制保留位零容忍开关、分期指令白名单、能力掩码、片上容量与死锁步数上限 |
| 输入 3 | 48-bit 稀疏外部内存视图 | `PvMemoryModel` 或 `ShmMappedMemoryModel` | 统一字节读写抽象，支持超过 4 GB 寻址，并支持精确注入总线错误地址区间 |
| 输入 4 | 作业提交参数 | 单测、随机压测或主机运行时 | 64 B 对齐的指令起始地址 `cmd_paddr`、8 B 倍数长度 `cmd_len_bytes` 与 8 槽 48-bit 基址表 |
| 输出 1 | 就地更新的外部内存镜像 | 48-bit 外部内存视图 | 按指令流语义逐字节写回张量输出，未涉及的哨兵区域严格保持原值 |
| 输出 2 | 结构化真值 `PvRunResult` | 验证平台与算子/编译器/系统测试 | 输出状态码、完成码、中断掩码、故障指针及按退休序记录的写记录表 `epoch_write_log` |
| 输出 3 | 二进制响应帧 | 主机 C 运行时 `PVBackend` | 通过 `pv_worker.py` 返回小端定长响应帧，硬件异常时不中断通道 |
| 不做什么 | 周期建模与总线波形仿真 | 归属 `1.4 CA Model` 与 `4.1` 仿真桥 | 不评估真实时钟拍数、片上存储体冲突或 AXI4 握手波形；不替代独立高精度数学参考 |

### 1.3 最小公共术语导引

在进入总体分析前，表 1-2 按“参考模型定位—片上存储与执行管道—同步与状态机机制”三个层次统一本篇高频专有术语的中文全称与一句物理含义，避免后文在未定义的情况下直接使用缩写。将这组词汇独立成表，是因为本芯片无核内标量处理器且采用五管道显式事件协同，上下游研发与验证席位必须对同一物理概念保持零歧义共识。例如，片上 `L1` 按 32 B 一行编址且每行地址由 `@AGU` 指针与 `pp_xor` 掩码解耦生成，后续各章的越界护栏与双缓冲推演均直接建立在表 1-2 界定的概念边界之上。

**表 1-2：核心术语与一句物理含义**

| 术语 / 缩写 | 中文全称 | 一句物理含义 |
| :--- | :--- | :--- |
| **`PV Model`** | 程序员视角功能黄金模型 | 按冻结指令集与片上存储契约逐比特计算数值、寄存器状态与异常码，不建模硬件时钟拍数 |
| **`CA Model`** | 周期精确性能模型 | 独立预测时钟周期、带宽与管道瓶颈的参考模型，与本模块物理隔离且互不导入 |
| **发射期按值快照** | Snapshot-by-Value | 前端在指令压入五条异步管道队列当拍，立即解析地址槽并深拷贝依赖配置，阻断写后读串扰 |
| **零误差一致（`0-ULP`）** | Zero Unit in the Last Place | 逐元素、逐比特完全相等（误差严格为 0），是锁定硬件网表与参考真值等价的硬判据 |
| **片上 L1 / 累加器（ACC）** | 统一静态片上存储 / 双体累加存储 | 256 KB 片上 L1 按 32 B 一行编址（8,192 行）；两块 16 KB 累加器存放 32-bit 矩阵乘中间和 |
| **五条异步执行管道** | `TMA_LD / TMA_ST / MXU / PPU / VEC` | 依次负责片外读、片外写与片内拷贝、矩阵乘、融合后处理、矢量与标量运算 |
| **地址生成单元（`@AGU`）** | Address Generation Unit | 8 槽硬件指针，支持循环自动步进与输出端按位异或乒乓切换，免去核内标量算址 |
| **影子配置寄存器（Shadow CSR）** | 核内分组配置寄存器 | 64 槽 48-bit 核内配置（`G0..G6`），驱动各执行管道形状、量化与后处理参数 |
| **事件计分板（`EVT[0..15]`）** | 对称无标签计数信号量 | 16 槽 4-bit 无符号计数同步表（上限 15），用于跨管道显式生产与消费同步 |
| **`epoch_write_log`** | 退休写记录表 | 每次 `TMA_STORE_2D` 退休时按序记录的 `(epoch_id, paddr48, bytes)` 黄金写记录，供记分牌逐字节核销 |
| **双终态排空模型** | 故障冻结态 vs 复位归零态 | 核内异常停在 `ST_FAULT` 保留现场供宿主采集；宿主显式软复位后退回 `ST_IDLE` 归零核内状态 |
| **物理折叠度（`PHYS_K0`）** | 矩阵阵列单拍内积并行度 | `PHYS_K0 ∈ {8, 4, 2}` 决定物理阵列宽窄，逻辑指令仍固定按 `16×8×16` 编码实现零重编通用 |
| **`LUT_SRAM`** | 片上自定义查找表静态存储 | 位于 `0xE000..0xE07F` 的 `4 KB` 存储窗（8 Bank × 16 Lines × 32 B），仅 `TMA_LOAD_2D` 写、`VEC_SFU` 读 |
| **`Q16.16`** | 32-bit 定点小数格式 | 高 16 位表示整数部分、低 16 位表示分数部分（步长单位 $2^{-16}$），用于 `TMA_RESIZE` 无漂移坐标映射 |
| **`Subnormal`** | IEEE-754 次正规浮点编码 | 指数域全零且尾数非零的渐进下溢浮点表示，用于衔接最小正规数与零值之间的平滑舍入 |
| **`CAP_IM2COL`** | 视觉通路硬件能力位 | `CSU_CAP_MASK_LO[5]` 能力标志，与 `bit 0 CAP_INT8` 共同构成 `32'h0000_0021`，标识 24 条活性视觉通路就绪 |

---

## 2. 总体分析：业界功能模拟路线权衡、物理隔离与全景架构

**本层目标**：在第 1 章四重物理与工程硬约束下，选定功能参考模型的实现范式与跨语言通信架构，划清与周期模型的隔离边界，并确立全模块三大区域的组件分工。

### 2.1 业界主流功能参考模型路线对比与可量化反转条件

面向无标量核五管道异步 NPU 与跨平台主机 C 运行时联调需求，我们横向评估了业界四类主流功能参考模型路线，对比各自的前提、优势、瓶颈以及可量化的结论反转条件（表 2-1）。

**表 2-1：业界主流功能参考模型流派对比与可量化反转条件**

| 技术流派与代表 | 核心建模与跨语言机制 | 主要优势 | 在本芯片约束下的核心瓶颈 | 可量化反转条件（何时切换） |
| :--- | :--- | :--- | :--- | :--- |
| **1. 动态二进制翻译**（QEMU TCG） | 将目标指令集实时翻译为宿主机机器码，整机模拟处理器与操作系统 | 适合通用标量 CPU 与完整操作系统早期移植，吞吐高 | 架构厚重；面向顺序标量流，难以自然刻画五管道异步队列、发射期配置快照与跨管道环路死锁 | 仅当未来芯片演进出带内存管理单元（MMU）、中断嵌套与通用操作系统的核内标量 CPU 时考虑 |
| **2. 单线程顺序模拟器**（Spike 式 ISS） | 按程序计数器逐条取指，当场算完全部算术与访存副作用再取下一条 | 代码极简、执行快，适合顺序或硬件自动互锁处理器 | **语义根本失真**：遇到合法双缓冲先发等待后发生产指令会当场误判死锁，也无法暴露配置写后读污染与 16 令牌溢出 | **零反转条件（架构不兼容）**：只要芯片维持五管道显式事件异步同步，顺序执行在语义上即不成立 |
| **3. C++/SystemC 模型或进程内嵌入 `libpython`**（NVDLA CModel 式） | 用 C++/SystemC 编写功能模型，或在 C 运行时中直接静态链接 `libpython` 同进程调用 | 大矩阵算术比纯 Python 快 `50×–200×`，零进程切换开销 | SystemC 依赖重且与 Python 配置真源生态割裂；嵌入 `libpython` 在 macOS 与 KV260 不同 Python 版本间极易触发动态库与 GIL 崩溃 | 当超大整网功能仿真（如 3B 模型 36 层超过 `10^9` 次乘加）导致纯 Python 单次推理耗时 **超过 `30 s`** 拖慢回归时，**保持当前 IPC 帧协议与五管道状态机不变**，仅将内层三引擎数值计算热核下沉为无依赖 C/C++ 共享库 |
| **4. 纯 Python 五管道异步 FIFO + `mmap` 零拷贝帧 IPC（本方案）** | 消费配置真源常量；用五条队列显式还原快照与异步排空；C 与 Python 进程隔离，共享单一内存映射池并走定长帧 | 完整还原异步并发、快照、双终态与死锁；零第三方依赖，单次 MLP 约 `3 ms`，均摊通信低于 `0.8 ms/job`；双平台零 ABI 崩溃 | 纯 Python 逐元素循环不适合十亿级乘加整网直跑（已由上栏 `30 s` 阈值界定加速边界） | 在微基准、随机指令压测、中型视觉与多层感知机全栈校验（单次低于 `10^7` 次乘加）及跨平台演进期具备最优综合性价比 |

基于表 2-1 的权衡，在单次功能回归计算量低于 `10^7` 次乘加的主力验证场景下，纯 Python 标准库异步模型与进程隔离零拷贝帧方案兼顾语义保真、开发迭代效率与双平台稳定性；未来一旦触碰 `30 s` 耗时阈值，可无侵入局部替换内层数值计算核而不触动任何对外契约。

### 2.2 为何必须与周期模型物理隔离并采用按值快照异步架构

确立实现语言与进程边界后，还须回答两个顶层结构问题：**为什么不能把功能与性能揉进同一个模型？为什么功能模型不能简化为顺序执行？**

1. **功能与周期模型物理隔离（防速度退化与同源盲区）**
   - 性能模型面向千万至十亿拍整网剖析，要求不分配张量数值缓冲、以指令条数级跳跃积分毫秒出数；功能模型必须逐比特执行乘加、舍入与片上字节存取。
   - 若将两者合体，性能分析将被逐元素算术拖慢两个数量级，且译码和循环控制逻辑若共享同一份代码会引入同源错漏；物理隔离后，两者分别独立消费冻结规范并交叉印证异常语义。
2. **发射期按值快照加五管道异步队列（还原无标量核并发真语义）**
   - 芯片指令流天然包含跨管道乱序完成与配置提前覆写：前端在发射拍就把地址指针与影子配置冻结进微操作副本，随后立刻修改全局寄存器服务下一分块。
   - 仅当功能模型同样在发射拍做按值快照并维护五条独立异步队列，才能既放行全部合法双缓冲指令流，又精准捕获事件计数溢出与跨管道环路死锁。

### 2.3 全景架构拓扑与三大区域组件职责

图 2-1 展示了 `4.0a` 功能黄金模型的宏观全景拓扑：左侧承接冻结真源与输入边界，中区以四层核心模块闭环完成五管道位精确执行，右侧输出结构化真值并服务主机运行时与全仓零同源测试消费者。

![4.0a 功能黄金模型（PV Model）零同源五管道位精确全景架构图](../../docs/assets/verif_pv_arch.svg)

**图 2-1：`4.0a` 功能黄金模型（`PV Model`）零同源五管道位精确全景架构图（图中 `SW-ECO-01`、`Iter-1` 等演进阶段注记详见附录 C）。**

对照图 2-1 左、中、右三大区域，逐框说明全部可见组件的精确职责：

1. **左区（上游冻结输入边界）**
   - **硬件配置单源（SSOT）**：只读导入由 `npu_isa_v1.jsonc` 与 `npu_sku_params.jsonc` 派生的操作码、64 槽配置寄存器、7 位中断掩码及分期指令门控表，消除手写魔数漂移。
   - **`PvConfig` 能力与门控配置**：通过保留位零容忍开关、分期配置开关、能力掩码与步数上限 `max_steps`，精确控制分阶段指令白名单与死锁保护阈值。
   - **48-bit 稀疏外部存储视图**：抽象统一字节读写契约，提供面向单测与随机压测的字典内存后端 `PvMemoryModel`（支持精确注入 `SLVERR` 故障区间）与面向跨进程服务的零拷贝视图 `ShmMappedMemoryModel`。
   - **作业提交输入边界**：接收 64 B 对齐的 `cmd_paddr`、8 B 倍数的 `cmd_len_bytes` 与 8 槽 48-bit `CSU_EXT_BASE_0..7`，与硬件物理折叠度完全解耦。
2. **中区（`PVModel` 五管道位精确内核）**
   - **① 顺序取指、零容忍译码与发射期按值快照**：64-bit 严格译码器在取指拍拦截一切非法操作码、非零保留位、越权写入与未开放特性位；四层架构状态镜像统一管理 MMIO、Shadow CSR、4 级循环栈、8 槽 `@AGU` 与 256 槽 32-bit 标量寄存器；发射拍打包器生成不可变 `PipeMicroOp`。
   - **② 五条独立异步执行管道 FIFO 与 16 槽对称事件计分板**：`Pipe 0 (TMA_LD)`、`Pipe 1 (TMA_ST / COPY_L1)`、`Pipe 2 (MXU)`、`Pipe 3 (PPU)`、`Pipe 4 (VEC)` 各持独立队列，协同 `EVT[0..15]` 计分板完成乱序退休与死锁捕获。
   - **③ 统一 16-bit 片上存储与越界护栏**：精确模拟 256 KB 片上 L1、32 KB 双体累加器与未实现窗口，以无回绕扩位校验在写入前阻断越界并保护 `0x0000` 合法首址。
   - **④ 全 6 类硬件异常与双终态排空模型**：完整对齐全局控制单元的异常中断位，严格区分冻结现场的故障终态与清零恢复的复位终态。
3. **右区（输出产物与跨栈消费者）**
   - **`PvRunResult` 结构化真值**：返回作业状态、完成码、中断掩码、故障指令指针与按退休序记录的写记录表 `epoch_write_log`。
   - **`pv_worker.py` 零拷贝服务**：基于单一后备文件内存映射池与小端定长帧协议（另支持 `inproc=1` 进程内直调回调），对接主机 C 运行时 `PVBackend`。
   - **全仓零同源校验消费者**：同时作为硬件验证（`4.1`）、算子测试（`4.2`）、编译器测试（`4.3`）与系统端到端测试（`4.4`）的唯一功能黄金裁判，并与 `1.4` 周期模型物理隔离。

### 2.4 本章结论

- 选用纯 Python 3 标准库五管道异步队列与进程隔离内存映射帧架构，以低于 `3 ms` 的单次推理速度与零动态库冲突覆盖主力验证场景，并以 `> 30 s` 明确界定未来局部 C 数值核加速的反转阈值。
- 通过与周期模型物理隔离、与 RTL 源码零共享，从根源切断功能/性能耦合退化与同源共错两条风险路径。
- 全模块划分为四个内核子模块与跨进程服务层，下文第 3 至第 6 章依次剖析五管道异步快照、四引擎位精确算术、异常双终态与零拷贝跨进程帧协议。

---

## 3. 子模块一：五管道异步执行、发射期按值快照与零容忍译码

### 3.1 目标

**本节要解决的问题**：如何在单线程主机环境中，100% 忠实还原芯片无标量核五管道异步并发语义、前端配置写后读隔离、`@AGU` 硬件地址步进与异或乒乓规则，以及译码期保留位零容忍拦截？

- **输入**：64-bit 指令字流、`PvConfig` 能力门控配置与作业初始 8 槽 48-bit 外部基址表。
- **输出**：压入五条执行队列的不可变微操作快照 `PipeMicroOp`、按退休序推进的事件计分板状态，或触发精确 `fault_pc` 的译码/事件/循环/死锁异常。
- **不做什么**：不执行张量数值乘加与舍入算术（交第 4 章），不建模时钟拍数或队列长度反压（交 `1.4 CA Model`）。

### 3.2 分析

#### 3.2.1 痛点与发射期按值快照机理

若直接按传统顺序指令集模拟器实现本芯片参考模型，会在三条基本场景上立刻失效：① 合法双缓冲先发矩阵等待事件再发搬运生产事件，顺序执行会直接卡死在第一条等待指令上误报死锁；② 前端发完当前分块计算指令后下一拍就覆写全局 Shadow CSR 与步进 `@AGU`，执行期回读会读到下一分块的污染参数；③ 顺序执行抹平了令牌积压，无法复现 16 连发生产事件触发的计数溢出。

图 3-1 按“① 顺序执行三大失真痛点 → ② 发射拍按值快照与地址异或解引用 → ③ 五管道异步退休与双终态收敛”三步展示完整闭环机理。

![PV Model 发射期按值快照、@AGU 异或解引用与 5 管道异步闭环机理](../../docs/assets/verif_pv_snapshot_async.svg)

**图 3-1：`PV Model` 发射期按值快照、`@AGU` 异或解引用与五管道异步执行闭环机理专图（图中 `SW-ECO-02` 目标态对齐及演进明细见附录 C）。**

对照图 3-1 中区，前端在发射任意异步管道指令的当拍一次性完成两项不可变冻结操作，封装为 `PipeMicroOp` 压入对应管道队列：

1. **地址生成槽即时解引用**：凡目标或源操作数落入硬件别名窗口 `0xEF00..0xEF07`（即高 13 位 `addr[15:3] == 13'h1DE0`），当拍以 `slot = addr[2:0]` 计算有效地址并固化进快照。
2. **按管道依赖深拷贝影子配置**：仅快照该执行管道所消费的 Shadow CSR 槽位字典：
   - `TMA_LD` 快照 `G3`（`0x18..0x1D`，含 `CSR_TMA_LD_STRIDE / SHAPE / ATTR` 与复用槽 `CSR_TMA_LD_AUX0..2`）及 `TMA_RESIZE` 消费的标量 `SRC1` 值 `{scale_h(FP16), scale_w(FP16)}`；
   - `MXU` 快照 `CSR_MXU_SHAPE` 与 `CSR_WGT_DEQUANT`；
   - `PPU` 依据 `CSR_PPU_ATTR` 中的 `quant_id` 与 `postop_id` 精确锁存对应 `CSR_QUANT_k` 与 `CSR_POSTOP_m`；
   - `VEC` 快照 `CSR_VEC_SHAPE`、`is_vec_ext`、`round_mode` 与标量源值。

此后即便前端在紧邻的下一条指令用 `CFG_SETI` 覆写全局配置，或通过 `LOOP_END` 推进 `@AGU`，已入队的微操作副本均不受任何写后读（WAR）串扰。

#### 3.2.2 `@AGU` 异或解引用、循环复位与作业级自动清零不变量

硬件地址生成单元 `@AGU0..7` 将线性步进累加器 `base_acc` 与输出端乒乓相位开关 `pp_phase` 物理隔离，依据模式位区分两种寻址行为：

$$\text{eff\_addr}_{\text{EXT}} = \text{base\_acc} \mathbin{\&} \text{0xFFFF\_FFFF}$$

$$\text{eff\_addr}_{\text{L1}} = \big(\text{base\_acc} \oplus (\text{pp\_phase} \cdot \text{pp\_xor})\big) \mathbin{\&} \text{0xFFFF}$$

上述两式中各符号物理含义如下：

- `base_acc`：硬件指针线性累加器，外部模式下为 32-bit 相对字节偏移，片上模式下为 16-bit 行地址；
- `pp_phase`：乒乓槽相位开关（取值 `{0, 1}`），仅在片上模式（`mode == 1`）生效，外部模式（`mode == 0`）不应用异或翻转；
- `pp_xor`：16-bit 硬件异或翻转掩码，仅作用在输出端，绝不写回或污染线性累加器 `base_acc`。

围绕该硬件指针机制，模型严格守住四项控制流与初始化不变量：

1. **跨存储体组多比特异或乒乓兼容**：当片上切片首行 $a = \text{base\_line}$、末行 $b = \text{base\_line} + L - 1$ 满足无混叠充要条件且双槽均不越出片上上限时，纯异或语义天然支持同存储体组单比特乒乓与全部 6 组跨存储体组多比特异岛乒乓（例如 `BG1 (0x0800) ↔ BG2 (0x1000)` 对应 `pp_xor = 0x1800`）：

$$(a \oplus b) < (\text{pp\_xor} \mathbin{\&} (-\text{pp\_xor}))$$

2. **循环末尾先累加再翻相**：当 `LOOP_END` 的 `agu_update_mask` 命中某槽时，先执行线性步进 `base_acc = (base_acc + steps[lvl]) & 0xFFFF`，再在 `pp_lvl_mask[lvl] == 1` 时翻转 `pp_phase ^= 1`，消除奇数轮次退出时的相位漂移。
3. **指令顺序解耦、零次跳过与退栈复位**：`AGU_STEP` 仅写 `steps[lvl]` 而不清基址，`AGU_INIT` 仅写初值与掩码而不覆写既有步长；`LOOP_BEGIN` 解析迭代数 `cnt == 0`（静态立即数 0 或动态标量 `S[idx] == 0`）时不压栈而直接跳转至 `PC + 1 + end_pc_off`；`cnt > 0` 激活 `lvl` 时，对配置了 `reset_on_exit == 1 && reset_lvl == lvl` 的槽位快照 `init_saved = base_acc`，待该层退出归零时自动恢复 `base_acc = init_saved` 并清零 `pp_phase`，再叠加外层步长。
4. **门铃发车作业级自动清零**：对齐 [ISA v1.0 规范](../../arch/specs/npu_isa_v1.md) 与 [前端与全局控制单元详设](../../rtl/docs/2.1a_frontend_csu_lld.md)，每次启动作业自动清零 `EVT[0..15]`、`loops[0..3].active`、`agu[0..7]`、`V_MASK` 与 `comp_code`，将 `G1..G6` Shadow CSR 复位为初值（含新增激活的 `CSR_TMA_LD_AUX0..2 (0x1B..0x1D)` 归 `0`）——其中 **`CSR_POSTOP_0..3` 必须复位为 `48'h0000_007F_FF80`**（默认 `clamp_min = -128`、`clamp_max = +127`），其余 `G1..G6` 清 0，同时完整保留 `G0: CSR_EXT_BASE_0..7`。

#### 3.2.3 主循环异步推进、全 16 槽对称记分板与环路死锁判定

模型主循环不依赖全局时钟计数，而是以确定性的“轮询五条异步队列队头 + 推进前端发射”双相循环忠实刻画硬件异步语义：

```python
while steps < core.cfg.max_steps:
    steps += 1; made_progress = False
    for pid in range(5):                              # 轮询 5 条异步队列队头
        if pipe_q[pid] and try_retire_head(core, ddr, pid, pipe_q[pid]):
            made_progress = True                      # 越界/总线错/事件溢出立即入 ST_FAULT
    if issue_wait_mask and events_ready(core, issue_wait_mask, issue_wait_consume):
        issue_wait_mask = 0; made_progress = True     # PIPE_ISSUE(7) 标量写回同步解除
    if not core.halted_fetch and issue_wait_mask == 0:
        insn = fetch_and_decode_strict(core, ddr)     # 译码违例立即触发 ILLEGAL_INSN
        issue_with_snapshot(core, insn, pipe_q)       # 解析 @AGU + 快照 CSR 入队
        made_progress = True
    if core.halted_fetch and all(not q for q in pipe_q):
        return core.finish_halt()                     # 5 队列全空后置 ALL_DONE 与 comp_code
    if not made_progress:
        return core.raise_fault(IRQ_WDT_TIMEOUT, core.pc)  # 当步捕获跨管道环路死锁
```

该推进循环严格守住四项同步不变量：

- **全 16 槽对称无标签记分板**：`EVT[0..15]` 全部 16 个 4-bit 槽位物理等价、无保留槽；`SET_EVENT` 随源管道 `src_pipe_id ∈ {0..4}` 入队，在队头真正退休时对掩码置位槽执行 `+1`；若原值已达 `15`，再加 1 立即中止并上报 `IRQ_EVENT_OVF`（`bit 4`），绝不静默回绕。
- **非阻塞下沉 `WAIT_EVENT`**：面向 `dst_pipe_id ∈ {0..4}` 的等待指令直接入目标管道私有队列，不阻塞前端向其他管道继续发射；仅当掩码对应全部 `EVT[i] > 0` 时放行（若 `consume_en == 1` 则同拍原子 `-1`）。
- **前端标量写回同步（`PIPE_ISSUE = 7`）**：当 `dst_pipe_id == 7` 时挂起前端取指，直至矢量管道写回 `S4..S255` 并发出对应事件，消除动态循环与动态配置的标量数据冒险。
- **环路死锁当步捕获**：一旦某步迭代中五条队列均无队头可退休，且前端已停指或阻塞在 `PIPE_ISSUE`（`not made_progress`），模型无需空转即刻判定跨管道死锁，上报 `IRQ_WDT_TIMEOUT`（`bit 6`，返回码 `NPU_ERR_TIMEOUT = -5`）并冻结当前 `fault_pc`。

#### 3.2.4 零容忍保留位译码与分阶段能力门控

硬件译码器严禁把未定义编码或非零保留位当作空操作静默放行。模型在 `strict_rsvd_zero = True` 下对每条 64-bit 指令字执行取指拍硬拦截，任一违例均当拍上报 `IRQ_ILLEGAL_INSN`（`bit 1`）并冻结故障指令字偏移 `fault_pc`：

1. **指令流对齐与边界**：`cmd_paddr` 未 64 B 对齐、`cmd_len_bytes` 为 0 或非 8 B 倍数，或未遇 `HALT` 顺序跑出指令流末端。
2. **分阶段指令白名单与能力位协同**：未定义 `(CLASS, OPCODE)` 或超出 `PvConfig` 当前激活集（随能力掩码按 `19 → 24 → 35 → 39` 四档解锁）。其中视觉通路配置激活 **`24` 条**指令（在 19 条基础上增量激活 `TMA_LOAD_IM2COL`、`TMA_RESIZE`、`VEC_FMA`、`VEC_CAST`、`VEC_SFU [INT8/UINT8 LUT 8..15]`，并扩展 `TMA_LOAD_2D → LUT_SRAM` 与 `PPU_STORE [UINT8=0x1 / FP16=0x8]`），对外身份字 **`CSU_CAP_MASK_LO = 32'h0000_0021`**（置位 `bit 0 CAP_INT8` 与 **`bit 5 CAP_IM2COL`**，`bit 1 CAP_FP16` 维持 `0` 留待全链路浮点矩阵阶段置位）。
3. **全字段 `rsvd(0)` 零容忍**：任意规范标注为 `rsvd(0)` 的位段非零即拦截，无一例外。
4. **特权域、只读标量与非法 CSR 位域**：禁止核内 `CFG_SETI` 写入 `G0 (0x00..0x07)` 或未定义槽位；禁止修改硬连线只读标量 `S0..S3` 或越出 `0xF0FF`；严查 `shift_amt > 47`、`gran >= 2`、`round_mode >= 2`、`act_type >= 4`、`CSR_TMA_LD_AUX0..2` 对应指令保留位、以及 `scale_is_fp16 == 1` 与 `PPU_STORE (FP16=0x8, shift_amt == 0)` 的双向强绑定。

全部五类译码硬拦截明细与四档演进对照全表收录于附录 A 表 A-3。

### 3.3 逐步推演：双缓冲异步快照与 `@AGU` 跨组乒乓走查

- **目的**：验证前端在“先发等待、紧邻覆写配置、异步翻转指针”的合法双缓冲序列下，如何避免假死锁与写后读污染，并校验无混叠充要式。
- **计算**：
  1. **初始配置**：置 `@AGU0` 为片上模式，`base_acc = 0x0010`（占 16 行 `0x0010..0x001F`，避开留给零点表的首行 `0x0000`），配 `pp_xor = 0x0200`、`pp_lvl_mask = 0b0001`。检验无混叠条件：
     $$(0\text{x}0010 \oplus 0\text{x}001\text{F}) = 0\text{x}000\text{F} < (0\text{x}0200 \mathbin{\&} (-0\text{x}0200)) = 0\text{x}0200$$
     两槽分别落于 Ping `0x0010..0x001F` 与 Pong `0x0210..0x021F`，完全无重叠且未越 `0x2000`。
  2. **发射序列**：`PC=0` 设 `CSR_TMA_LD_SHAPE`（`rows=16, row_bytes=8, pad_val=0x00`）；`PC=1` 发射 `TMA_LOAD_2D(zpad=0, dst=@AGU0)`，当拍快照 `resolved_dst = 0x0010` 与 `row_bytes = 8` 压入 `pipe_q[TMA_LD]`；`PC=2` 压入 `SET_EVENT(TMA_LD, e0)`；`PC=3` 发射 `WAIT_EVENT(MXU, e0, consume=1)` 直接压入 `pipe_q[MXU]`（**不阻塞前端**）。
  3. **零等待覆写与翻相**：`PC=4` 翻转 `@AGU0` 相位（有效地址变为 `0x0210`），立刻执行 `CFG_SETI` 把全局 `CSR_TMA_LD_SHAPE` 改写为尾块参数（`row_bytes=2, pad_val=0xEC`）并派发块 1 入 `pipe_q[TMA_LD]`。此时队头块 0 的不可变 `PipeMicroOp` 仍锁存 `0x0010` 与 `row_bytes=8`。
  4. **异步退休**：`pipe_q[TMA_LD]` 先退休块 0 写满 Ping `0x0010`，再退休 `SET_EVENT` 置 `EVT[0] = 1`；下轮扫描唤醒 `pipe_q[MXU]` 队头并原子将 `EVT[0]` 减回 `0`，同时 `pipe_q[TMA_LD]` 继续装载块 1 至 Pong `0x0210`。
- **结论**：发射期快照与非阻塞队列入队从根源消除了前置 `WAIT_EVENT` 假死锁与 `CFG_SETI` 写后读污染，两块地址与配置均精确隔离。

### 3.4 结论

- 发射期当拍解引用 `@AGU0..7` 并深拷贝目标管道 Shadow CSR，从结构上根除写后读串扰。
- `@AGU` 将 `pp_xor` 隔离在输出端，天然满足 `(a ^ b) < (pp_xor & -pp_xor)` 充要式，支持同组与全 6 组跨组异岛乒乓。
- 五管道轮询结合全 16 槽对称记分板与 `not made_progress` 活性判据，同时放行合法乱序流并当步捕获环路死锁。
- 译码期对非零 `rsvd(0)`、特权写与超期指令实行零容忍硬拦截，并锁定门铃发车清零（含 `CSR_POSTOP = 48'h0000_007F_FF80`）不变量。

---

## 4. 子模块二：片上存储护栏与 `TMA / MXU / PPU / VEC` 位精确数学契约

### 4.1 目标

**本节要解决的问题**：在五条异步管道队头退休执行真实访存与算术操作时，如何保证片上地址永不回绕越界，并让 `TMA`、`MXU`、`PPU`、`VEC` 四个引擎在跨物理折叠度、非对齐尾块与定点极值输入下产出唯一逐比特黄金真值？

- **输入**：已通过译码并携带发射期快照的 `PipeMicroOp`、48-bit 外部内存视图与片上 L1/ACC/标量存储镜像。
- **输出**：位精确更新的片上与片外字节镜像、`epoch_write_log` 退休记录，或零脏写拦截触发的 `IRQ_L1_OOB / IRQ_AXI_BUS_ERR`。
- **不做什么**：不模拟 L1 16-Bank 仲裁冲突拍数，也不拆分 AXI4 4 KB 物理突发波形。

### 4.2 分析

#### 4.2.1 统一 16-bit 片上存储、17-bit 无回绕越界检查与 `0x0000` 合法首址规则

模型完整镜像 [核内全局 Pinlist](../../rtl/docs/p1_mas_pinlist.md) 定义的统一 16-bit 片上地址空间：

- **片上 L1（`0x0000..0x1FFF`）**：8,192 行 × 32 B = 256 KB；
- **双体累加器（`ACC_BANK0: 0xC000..0xC1FF`、`ACC_BANK1: 0xC800..0xC9FF`）**：每体 512 行（16 KB），双体乒乓恒为 `XOR 0x0800`；
- **非线性查找表存储（`LUT_SRAM: 0xE000..0xE07F`）**：`4 KB` 物理区间（8 Bank × 16 Lines × 32 B，其中每 Bank 低 8 行即 `256 B` 服务 `INT8 / UINT8` 查表），仅允许 `TMA_LOAD_2D` 写入、`VEC_SFU` 只读；访问 `0xE080..0xEEFF` 或非法管道访问均零脏写触发 `IRQ_L1_OOB`；
- **未实现与保留窗口**：`L2_WIN (0xD000..0xDFFF)` 及 `L1` 物理上界外区间（`0x2000..0xBFFF`）均属非法访问区间。

围绕该地址空间，模型固化三条与硬件访存通路完全一致的边界护栏：

1. **17-bit 无回绕扩位越界预检**：所有指令的起始行号 `addr` 与末端上界 `addr + span` 均在无限精度整数域（等效硬件 17-bit 无符号扩展）判断，阻断 16-bit 加法截断回绕逃逸（例如 `0xFFFF + 2` 在 16-bit 下会回绕为 `0x0001`，在 17-bit 扩位下为 `0x1_0001 >= 0x2000` 被当场拦截；`TMA_LOAD_2D` 写 `LUT_SRAM` 时同理检查 `l1_dst > 0xE07F` 或 `l1_dst + L_tot > 0x0E080`）。凡越出 L1 / ACC / LUT 合法上界或落入未实现窗口，均在写入前零脏写阻断并触发 `IRQ_L1_OOB`（`bit 2`）。
2. **`0x0000` 合法首址防呆铁律**：`0x0000` 是片上 L1 第 0 行的合法物理地址。读取逐通道零点地址 `CSR_QUANT.l1_zp_addr` 或残差地址 `CSR_PPU_ATTR.res_l1_addr` 时，严禁将 `0x0000` 误判为空指针跳过。
3. **零维度空操作安全吞单**：搬运 `rows == 0 || row_bytes == 0`、片内拷贝 `line_cnt == 0`、矩阵乘 `m_tiles / k_tiles / n_tiles` 任一为 0、后处理 `m_tiles / n_tiles` 任一为 0、向量片上模式 `rows == 0 || vec_len == 0`，均按合法空操作无副作用退休。

#### 4.2.2 `TMA` 行尾激活零点填充与 `MXU_GEMM` 跨折叠度恒等算术

在非对齐张量搬运与分形矩阵乘中，两项微语义直接决定端到端逐比特精度：

1. **`TMA_LOAD_2D` 非对齐尾块填充与 `TMA_COPY_L1` 尾字节保护**
   - 对每行有效字节数 `row_bytes`，记末尾不足 32 B 的尾字节数为 $T_b = \text{row\_bytes} \bmod 32$。当 $T_b \in [1, 31]$ 时：
   - 若 `zero_pad_en == 1`，模型将目标 L1 尾行的高位字节槽 `[T_b .. 31]` 精确填充为 `CSR_TMA_LD_SHAPE.pad_val[7:0]`。在非对称 INT8 量化激活下，该字段填入输入激活真实零点 `act_zp`（与后处理输出侧的 `relu_zp` 解耦），使填充列去零点后的实数值为 0，从而避免传统补 `0` 引入的系统性偏置 $-\text{act\_zp} \cdot \sum W_{\text{tail}}$。
   - 若 `zero_pad_en == 0`，仅更新低 $T_b$ 字节，右侧 `[T_b .. 31]` 既有片上内容原样保留。
   - `TMA_COPY_L1` 在 `mode_2d == 1` 下按 `(rows, row_bytes)` 与 `(l1_stride_lines, src_stride)` 逐行拷贝，严禁覆写行尾剩余字节与行间间隙行。
2. **`MXU_GEMM` 六维分形寻址与跨 `PHYS_K0` 恒等性**
   - 激活矩阵 $A$ 按 2D 行主序存于 L1，行步长为 $\lceil K_{\text{tiles}} \cdot 8 / 32 \rceil$ 行；权重矩阵 $B$ 按六维分形 `(k_sub, n_sub, k0=8, n0=16)` 铺放，每个 `8×16` 微块占连续 4 行（128 B）。
   - 微块内元素 `(k0, n0)` 的片上行号与行内字节偏移由下式唯一确定：

$$\text{line}_B = \text{l1\_b} + (k_{\text{sub}} \cdot N_{\text{tiles}} + n_{\text{sub}}) \cdot 4 + (k_0 \gg 1), \qquad \text{byte}_B = (k_0 \mathbin{\&} 1) \cdot 16 + n_0$$

   - 对输出元素 `(m, n)`，模型在二进制补码 32-bit 整数环上执行乘加：

$$\text{acc}[m, n] = \text{wrap\_i32}\!\left(\text{acc}_{\text{init}}[m, n] + \sum_{k=0}^{K_{\text{tiles}} \cdot 8 - 1} \text{int32}(A[m, k]) \cdot \text{int32}(B[k, n])\right)$$

   - 其中 `acc_init` 在 `acc_en == 1` 时取既有累加器值，在 `acc_en == 0` 时取 `0`。因为在模 $2^{32}$ 整数加法群上加法严格满足结合律与交换律，`PHYS_K0 = 8` 单拍加 8 项、`PHYS_K0 = 4` 分 2 拍加 4 项、`PHYS_K0 = 2` 分 4 拍加 2 项在数学上逐比特完全恒等，因此单一逻辑功能模型即可作为三档网表的唯一真值。

#### 4.2.3 `PPU_STORE` 六级 64-bit 舍入融合计算序

仿射量化将实数复合乘子离散化为定点缩放因子与右移位宽：

$$M_n = \frac{s_X \cdot s_{W,n}}{s_Y} \approx \frac{\text{scale\_u16}[n]}{2^{\text{shift}}}$$

其中分形权重与偏置为编译期常量，缩放因子、移位量与零点为离线校准固化的先验标尺，而激活与残差为运行期动态输入。为防止极端动态输入引发中间溢出，后处理管道按 Option A 不可颠倒的六级顺序逐通道运算：

$$\begin{aligned}
\text{Stage 1 (INT64 加偏置):} &\quad v = \text{int64}(\text{acc}_{\text{i32}}) + \text{bias\_term}[n] \\
\text{Stage 2 (49-bit 防溢出乘法):} &\quad p = v \cdot \text{uint64}(\text{scale\_u16}[n]) \\
\text{Stage 3 (对称幅值舍入加零点):} &\quad q = \text{shift\_round}(p, s, \text{round\_mode}) + \text{int64}(\text{zp\_i16}[n]) \\
\text{Stage 4 (激活先于残差加):} &\quad u = \text{act\_op}(q, \text{zp\_i16}[n], c_{\min}, c_{\max}) \\
\text{Stage 5 (可选残差累加):} &\quad w = u + \text{res\_term} \\
\text{Stage 6 (末级 INT8 饱和):} &\quad y = \min(\max(w, -128), +127)
\end{aligned}$$

上述六级方程中各符号与子规则精确定义如下：

- `bias_term[n]`：`bias_en == 1` 时为 `int64(bias_i32[n])`，否则为 `0`；Stage 1 产生 33-bit 有符号结果 `v`，消除 `INT32` 加法溢出；
- `p`：极端情况下 $|v| \le 2^{32}$ 且 $\text{scale\_u16}[n] \le 65535$，乘积最宽 49-bit 有符号，在 `INT64` 内零截断；
- `s`：右移位宽 `shift_amt ∈ [0, 47]`；当 `s == 0` 时无损直通返回 `p`；
- `act_op`：`NONE` 保持原值，`RELU` 取 $\max(q, \text{zp\_i16}[n])$，`CLAMP / RELU6` 钳位至 `[c_min, c_max]`；
- `res_term`：当 `res_add_en == 1` 且 `scale_is_fp16 == 0` 时，不论 `out_dtype` 为 `INT8 (0x0)` 还是 `UINT8 (0x1)`，从 `CSR_PPU_ATTR.res_l1_addr` 读取残差后的位宽扩展**严格且唯一由 `CSR_PPU_ATTR.res_dtype` 决定**（`INT8 (0x0)` 执行符号扩展 `sext64`，`UINT8 (0x1)` 执行零扩展 `zext64`，其余非法类型报 `IRQ_ILLEGAL_INSN`），彻底消除 `out_dtype = INT8 + res_dtype = UINT8` 组合的 `256 ULP` 分歧；未开残差时为 `0`。激活严格先于残差加，确保负激活经 `RELU` 归零后叠加负残差仍保留真实负值。

当移位量 `s > 0` 时，Stage 3 中的 `shift_round(p, s, round_mode)` 按对称幅值分解并依据舍入模式计算输出 `r`：

$$\sigma = \text{sign}(p), \qquad a = |p|, \qquad q_0 = a \gg s, \qquad \text{rem} = a \mathbin{\&} ((1 \ll s) - 1), \qquad h = 1 \ll (s - 1)$$

$$r = \begin{cases}
\sigma \cdot (q_0 + 1), & \text{round\_mode} = 0\ (\text{RNE}) \land \big((\text{rem} > h) \lor (\text{rem} = h \land (q_0 \mathbin{\&} 1) = 1)\big) \\
\sigma \cdot q_0, & \text{round\_mode} = 0\ (\text{RNE})\text{ 其余情形，或 }\text{round\_mode} = 1\ (\text{RTZ})
\end{cases}$$

上述舍入方程中各符号含义如下：

- `σ` 与 `a`：输入 49-bit 乘积 `p` 的符号与非负绝对值，保证正负数舍入严格关于零点对称；
- `q_0` 与 `rem`：绝对值右移 `s` 位后的整商与低 `s` 位余数；
- `h`：半值平局门限 $2^{s-1}$；`RNE` 遇精确半值平局时奇商进偶、偶商保持，`RTZ` 则无论正负一律向零截断（不采用向负无穷取整的算术右移）。

写回片上 L1 时，若 `dst_stride != 0` 则按显式步长步进，否则取默认紧凑步长 $\lceil N_{\text{tiles}} \cdot 16 \cdot \text{out\_elem\_B} / 32 \rceil$（`INT8` 下单元素 1 字节，`FP16/BF16` 扩展下为 2 字节）。

#### 4.2.4 `VEC` 统一矢量与单通道标量语义

`VEC_ADD / SUB / MUL / MAX` 共用一套地址路由与尾字节保护契约：

- **标量与片上双模路由**：当 `DST` 解引用后落入 `[0xF004, 0xF0FF]` 时，自动退化为 1-Lane 32-bit 标量运算并写回标量寄存器堆（`INT8` 符号扩展、`UINT8` 零扩展至 32-bit）；落入片上 L1 时按 `CSR_VEC_SHAPE` 的 `(rows, vec_len, row_stride_lines, row_bcast_en)` 执行 `INT8 (0x0) / UINT8 (0x1) / INT32 (0x3)` 逐元素运算。
- **饱和、回绕与 `UINT8 (0x1)` 无符号算术规则**：对加、减、乘指令，`FLAGS[5] = sat_en == 1` 时在高位宽下按类型范围饱和（`INT8` 为 `[-128, +127]`、`UINT8` 为 `[0, 255]`、`INT32` 为 `[-2^31, 2^31 - 1]`），`sat_en == 0` 时按低位补码/无符号截断回绕；`VEC_MAX` 无饱和模式，`FLAGS[5]` 必须为 `0`。对 **`UINT8 (0x1)`**：
  1. **16-bit 无溢出中间算术与 `[0, 255]` 饱和**：两操作数按无符号 `[0, 255]` 零扩展至 16-bit 中间位宽计算（`ADD: [0, 510]`、`SUB: [-255, +255]`、`MUL: [0, 65025]`）；开启 `sat_en == 1` 时钳位至 `[0, 255]`，尤其 **`VEC_SUB` 负向减法下溢（`a < b`）精确饱和为 `0`**；
  2. **`VEC_MAX` 无符号比较与标量零扩展**：`VEC_MAX(UINT8)` 按无符号整数大小比较（例如 `max(0xFF = 255, 0x01 = 1) = 255`，严禁按有符号补码误判为 `1`）；1-Lane 标量模式写回 `S4..S255` 时高 24 位强制零扩展（`[31:8] = 24'h0`）。
- **默认步长、行广播与尾字节保护**：`row_stride_lines == 0` 时按 $\max(1, \lceil \text{vec\_len} \cdot \text{elem\_B} / 32 \rceil)$ 自动步进；`row_bcast_en == 1` 时将 `SRC1` 第 `r` 个元素广播至第 `r` 行全部通道；每行末尾不足 32 B 的右侧片上字节严格保持原值不覆写。

#### 4.2.5 `TMA_LOAD_IM2COL` 逐 bit 精确黄金语义

**本节要解决的问题**：如何在 `PVModel` 中零歧义建模硬件在线卷积滑窗展开（输入：发射期快照的 `CSR_IM2COL_FMAP / KERNEL / TILE`、`CSR_TMA_LD_STRIDE / SHAPE`、`oh_off`、`ic_tile_off` 与 48-bit 外部特征图；输出：片上 L1 中 `out_layout = 0/1` 对齐矩阵块或零脏写异常），确保与 [ISA v1.0 §5.14](../../arch/specs/npu_isa_v1.md#514-tma_load_im2col) 及硬件零除法器状态机逐字节一致？

若直接套用通用 `divmod(p, out_w)` 模拟展开而忽视 `oh_start + SRC0` 叠加、`fmap_ext_off32` 偏移与行尾强制填充规则，在非对齐尾块或跨行边界会与硬件产生静默偏差。`PVModel` 严格按照无除法滚动语义与两类布局公式建模：

1. **48-bit 特征图基址与无除法滚动坐标**：入口初始化 `(oh, ow) = (oh_start + SRC0, ow_start)`，像素序号 $p = 0 \dots \text{out\_pix\_cnt} - 1$ 每步仅用单比较器滚动（若 $ow + 1 = \text{out\_w}$ 则置 $ow \leftarrow 0,\; oh \leftarrow oh + 1$，否则 $ow \leftarrow ow + 1$）。对每个核抽头 $(r, s) \in [0, k_h - 1] \times [0, k_w - 1]$，输入坐标与外部字节地址唯一锁定为：

$$ih = oh \cdot s_h - p_{\text{top}} + r \cdot d_h, \qquad iw = ow \cdot s_w - p_{\text{left}} + s \cdot d_w$$

$$\text{ext\_addr}(ih, iw) = \text{EXT\_BASE}[\text{base\_id}] + \text{fmap\_ext\_off32} + (ih \cdot W_{\text{in}} + iw) \cdot (C_{\text{in}} \cdot B_{\text{elem}}) + \text{ic\_tile\_off}$$

上述两式中关键符号定义如下：

- `fmap_ext_off32`：取自 `CSR_TMA_LD_STRIDE[47:16]` 的无符号 32-bit 相对偏移，用于定位共享激活区域内任意特征图首址；
- $B_{\text{elem}}$：单元素字节数，`INT8 (0x0)` 与 `UINT8 (0x1)` 下固定为 `1`；
- `(ih, iw)` 越界判定：当 $ih < 0 \lor ih \ge H_{\text{in}} \lor iw < 0 \lor iw \ge W_{\text{in}}$ 时**不执行外部内存读**（即使对应越界地址落入总线错误区间也不误报 `IRQ_AXI_BUS_ERR`），直接填入 `ic_tile_bytes` 字节 `pad_byte`。

2. **越界与行尾填充值契约（`act_zp` vs. `q_min`）**：记 `pad_byte = CSR_TMA_LD_SHAPE.pad_val[7:0]`（当 `pad_en == 1`）或 `0x00`（当 `pad_en == 0`）。依据 [算法与架构优化 §4.4.2](../../docs/algo_to_arch_optimization.md#442-tma_load_im2col-非对称-pad_val-act_zp-边界防退化契约)，卷积类算子（`Conv2D / DWConv`）在 `pad_val[7:0]` 装载输入激活零点 `act_zp` 以保证越界反量化实数为 `0.0`，最大池化（`MaxPool2d`）则装载类型下界 `q_min`（`INT8: 0x80` / `UINT8: 0x00`）以防零点压过负特征。

3. **双布局写回公式与零脏写入口预检**：
   - **`out_layout = 0`（MXU 行主序）**：有效行宽 $K_{\text{eff}} = k_h \cdot k_w \cdot \text{ic\_tile\_bytes}$，最小步长 $S_{\min} = \lceil K_{\text{eff}} / 32 \rceil$，有效行步长 $S_{\text{line}} = (\text{l1\_stride\_lines} \neq 0) \ ? \ \text{l1\_stride\_lines} : S_{\min}$。字节偏移 $\text{off} = (r \cdot k_w + s) \cdot \text{ic\_tile\_bytes} + c$ 写入行 $\text{l1\_dst} + p \cdot S_{\text{line}} + \lfloor \text{off} / 32 \rfloor$、字节 $\text{off} \bmod 32$；每行尾字节 $[K_{\text{eff}}, 32 S_{\min} - 1]$ 强制填 `pad_byte`，总行数 $L_{\text{tot}} = (\text{out\_pix\_cnt} - 1) S_{\text{line}} + S_{\min}$。
   - **`out_layout = 1`（Flat 逐抽头平铺）**：单行最小步长 $S_{\text{fmin}} = \lceil \text{ic\_tile\_bytes} / 32 \rceil$，有效步长 $S_{\text{flat}} = (\text{l1\_stride\_lines} \neq 0) \ ? \ \text{l1\_stride\_lines} : S_{\text{fmin}}$，单抽头步长 $S_{\text{tap}} = \text{out\_pix\_cnt} \cdot S_{\text{flat}}$。按抽头 $t = r \cdot k_w + s$ 写至行 $\text{l1\_dst} + t \cdot S_{\text{tap}} + p \cdot S_{\text{flat}} + \lfloor c / 32 \rfloor$、字节 $c \bmod 32$；每行尾字节 $[\text{ic\_tile\_bytes}, 32 S_{\text{fmin}} - 1]$ 强制填 `pad_byte`，总行数 $L_{\text{tot}} = (k_h k_w \cdot \text{out\_pix\_cnt} - 1) S_{\text{flat}} + S_{\text{fmin}}$。
   - **零脏写入口预检**：在读写前校验保留位、`layout == 0`、`dtype ∈ {INT8, UINT8}`、`deconv_zero_ins == 0`、`in_h/w/c > 0`、`out_w > 0`、`ow_start < out_w`、`ic_tile_off + ic_tile_bytes <= in_c * B_elem` 及显式 `l1_stride_lines >= S_min / S_fmin`（违者报 `IRQ_ILLEGAL_INSN`）；17-bit 校验 `l1_dst + L_tot <= L1_MAX_LINES`（违者报 `IRQ_L1_OOB`）。

**本节结论**：`TMA_LOAD_IM2COL` 黄金模型以无除法坐标、越界零 AXI 读、双布局强制尾填及入口零脏写预检，1:1 锁定卷积与池化展开语义。

#### 4.2.6 `TMA_RESIZE` 精确 `Q16.16` 整数除法、定点插值与重叠/越界预检

**本节要解决的问题**：如何在 `PVModel` 中用纯整数算术精确还原 [ISA v1.0 §5.15](../../arch/specs/npu_isa_v1.md#515-tma_resize) 的 `FP16 → Q16.16` 倒数步长、`Nearest / Bilinear` 定点 `RNE` 插值，并拦截片上 `l1_src / l1_dst` 重叠与越界风险（输入：`CSR_RESIZE_SHAPE / CTRL`、快照标量 `{scale_h, scale_w}` 与片上源特征图；输出：片上缩放目标图或零脏写异常）？

若在 Python 行为模型中直接用 `float` 浮点计算 `1.0 / scale` 或双线性加权，在非二次幂比例（如 `scale = 3.0`）的边界像素及半值舍入点会出现与硬件迭代除法器不同的 `1-pixel` 或 `1-ULP` 漂移。因此 `PVModel` 严禁使用宿主浮点除法，强制采用纯整数精确闭式公式：

1. **`FP16 → Q16.16` 精确整数向上取整除法**：解析快照 16-bit `scale` 的 IEEE-754 字段 `(s, e, m)`，拦截非正（`s == 1` 或 `e == 0 && m == 0`）、`NaN / Inf`（`e == 31`）或溢出 32-bit `Q16.16`（`e == 0 && m <= 256`，即 `scale <= 2^-16`）触发 `IRQ_ILLEGAL_INSN`。在合法区间内用无限精度整数向上取整计算 32-bit 无符号 `step_q16`（与硬件迭代恢复除法器及 `m == 0` 单拍快路径逐比特恒等）：

$$\text{step\_q16}(e, m) = \begin{cases} \left\lceil \dfrac{2^{41 - e}}{1024 + m} \right\rceil, & 1 \le e \le 30 \\[6pt] \left\lceil \dfrac{2^{40}}{m} \right\rceil, & e = 0,\; 257 \le m \le 1023 \end{cases}$$

2. **`Nearest` 与 `Bilinear` 逐 bit 定点坐标与 `RNE` 舍入**：对全局输出坐标 $(y_g, x_g) = (y_{\text{off}} + y_{\text{loc}},\; x_{\text{off}} + x_{\text{loc}})$，有符号 `Q16.16` 坐标按模式计算：`asymmetric` 或 `align_corners = 1` 取 $u_y = y_g \cdot \text{step}_y$（`align_corners = 1` 且输入维为 `1` 时钳位 `0`）；`half_pixel`（`align_corners = 0, coord_mode = 1`）取 $u_y = y_g \cdot \text{step}_y + (\text{step}_y \gg 1) - 32768$（$u_x$ 同理）。
   - **`mode = 0 (Nearest)`**：算术右移 16 位并钳位 $iy_c = \text{clamp}(u_y \ggg 16,\; 0,\; H_{\text{in}} - 1)$、$ix_c = \text{clamp}(u_x \ggg 16,\; 0,\; W_{\text{in}} - 1)$，按 `32 B` 整行逐字节透明拷贝全部 `c_lines` 条行。
   - **`mode = 1 (Bilinear, INT8 / UINT8)`**：先钳位 $u'_y = \text{clamp}(u_y,\; 0,\; (H_{\text{in}} - 1) \ll 16)$、$u'_x = \text{clamp}(u_x,\; 0,\; (W_{\text{in}} - 1) \ll 16)$，取四邻域索引 $(y_0, y_1, x_0, x_1)$；低 16 位小数经无符号 `RNE` 右移 8 位得 `Q0.8` 权重 $w_y, w_x \in [0, 256]$，四权重 $w_{00} = (256 - w_y)(256 - w_x)$、$w_{01} = (256 - w_y) w_x$、$w_{10} = w_y(256 - w_x)$、$w_{11} = w_y w_x$ 之和恒为 `65536`。在 `INT32` 中精确加权求和并复用与 `PPU_STORE` 相同的对称 `RNE` 右移 16 位后钳位至 `[-128, 127]` 或 `[0, 255]`：

$$S = w_{00} p_{00} + w_{01} p_{01} + w_{10} p_{10} + w_{11} p_{11}, \qquad y_{\text{out}} = \text{clamp}\!\big(\text{shift\_round}(S,\; 16,\; \text{RNE}),\; q_{\min},\; q_{\max}\big)$$

3. **L1 `src/dst` 重叠检测与越界 OOB 预检**：入口在无限精度整数域算出 `src_lines = in_h * in_w * c_lines`、`dst_lines = out_h * out_w * c_lines`，先执行 17-bit 无回绕越界检查——任一起址 `>= L1_MAX_LINES` 或末端 `> L1_MAX_LINES` 立即零脏写上报 `IRQ_L1_OOB`；随后校验非重叠契约（与 `2.1b` `tma_top` 硬件入口两颗 17-bit 比较器 1:1 闭合：当区间 `[l1_src, l1_src + src_lines)` 与 `[l1_dst, l1_dst + dst_lines)` 存在交集即 `l1_src < l1_dst + dst_lines && l1_dst < l1_src + src_lines` 时，当拍零脏写拦截并上报 `IRQ_ILLEGAL_INSN`）。同时拦截零维度、`SRC1` 非标量槽、`CSR_RESIZE_CTRL[11:2] != 0`、`layout != 0`、`align_corners == 1 && coord_mode == 1` 及 `mode == 1` 下不支持的数据类型。

**本节结论**：`TMA_RESIZE` 黄金模型完全摆脱宿主浮点舍入误差，以纯整数 `Q16.16` 向上取整、对称 `RNE` 定点插值与入口重叠/越界零脏写预检锁定逐比特真值。

#### 4.2.7 `LUT_SRAM (0xE000..0xE07F)` 与 `VEC_SFU (INT8/UINT8, sfu_func_id=8..15)` 黄金语义

**本节要解决的问题**：如何在 `PVModel` 中建模 `TMA_LOAD_2D` 直写 `4 KB LUT_SRAM` 与 `VEC_SFU` 256-entry 零加法直查表，并校验动态重载 Bank 后新表即刻生效（输入：`TMA_LOAD_2D` 目标窗 `0xE000..0xE07F` 写流与 `VEC_SFU` 快照；输出：逐比特精确的 `INT8 / UINT8` 非线性输出或零脏写异常）？

对齐 [ISA v1.0 §5.39](../../arch/specs/npu_isa_v1.md#539-vec_sfu) 与 [算法与架构优化 §4.3](../../docs/algo_to_arch_optimization.md#43-int8-uint8-256-entry-lut-精确量化语义与路线权衡)，本节在建模前明确两项架构与功能抽象取舍：① **原始位模式直查而非 `+128` 偏置查表**：若硬件对有符号 `INT8` 补码先加 `128` 映射到 `[0..255]`，会在 8 路选通关键路径引入额外加法器，且一旦离线制表按补码位序落盘便会导致上下半表整体错位，因此硬件与模型统一以原始 8-bit 位模式零加法索引 `idx = in[i][7:0]`；② **直读 `lut_sram` 而非复刻 `256 B` 活跃缓存**：硬件为满足 `8 elems/cyc` 吞吐才例化活跃缓存并配写监听失效，但在软件严守 `SET_EVENT(TMA_LD) → WAIT_EVENT(VEC)` 全序屏障的前提下，功能模型直接读取已更新的 `lut_sram` 与硬件写监听清零后 8 拍冷载新表在数值上逐比特等价（缓存冷载拍数与写监听分支分别归 `1.4 CA Model` 与 `4.1 HW DV` 验证）。

基于上述取舍，模型锁定三项不可偏离的存储与索引语义：

1. **`4 KB LUT_SRAM`（`0xE000..0xE07F`）直写建模**：`PVModel` 在片上存储镜像中维护独立的 `128 × 32 B = 4,096 B` 数组 `lut_sram`（逻辑划为 8 Bank × 16 Lines × 32 B，其中每 Bank 低 8 行即 `256 B` 承载 `INT8 / UINT8` 查表，高 8 行保留兼容后续浮点多项式）。当 `TMA_LOAD_2D` 目的起址落于 `0xE000..0xEEFF` 时自动路由至 `lut_sram`，先做 17-bit 预检 `l1_dst <= 0xE07F && l1_dst + L_tot <= 0x0E080`（违者零脏写报 `IRQ_L1_OOB`），按行写入 `lut_sram[target_line - 0xE000]`（非 32 B 对齐行尾按 `pad_val[7:0]` 补齐整行写盘）。
2. **原始 8-bit 位模式零加法直查公式**：当 `VEC_SFU`（`CLASS=0x9, OPCODE=0x08`）以 `dtype ∈ {INT8 (0x0), UINT8 (0x1)}` 且 `sfu_func_id ∈ [8..15]` 执行时，直接以每个输入元素原始 8-bit 位模式作为无符号下标，**严禁做 `+128` 偏置加法**：

$$b = \text{sfu\_func\_id} - 8 \in [0, 7], \qquad \text{idx} = \text{in}[i][7:0] \in [0, 255]$$

$$\text{lut\_line} = \text{0xE000} + b \cdot 16 + (\text{idx} \gg 5), \qquad \text{byte\_in\_line} = \text{idx} \mathbin{\&} \text{5'h1F}$$

$$\text{out}[i] = \text{lut\_sram}[\text{lut\_line} - \text{0xE000}][\text{byte\_in\_line}]$$

对 `INT8`，补码 `0x00..0x7F`（`0..+127`）查表项 `0..127`、补码 `0x80..0xFF`（`-128..-1`）查表项 `128..255`；对 `UINT8` 直接查表项 `0..255`。片上模式保留非对齐尾行未涉及字节；1-Lane 标量模式取 `SRC0[7:0]` 查表后，`INT8` 符号扩展、`UINT8` 零扩展写回 `S4..S255`。
3. **动态重载 Bank 一致性与异常拦截**：遵循异步管道事件顺序，当 `TMA_LOAD_2D` 覆写某 Bank `b` 并退休 `SET_EVENT(TMA_LD)`、后续 `VEC` 管道经 `WAIT_EVENT(VEC, consume=1)` 放行 `VEC_SFU(sfu_func_id = 8 + b)` 时，模型直接读取 `lut_sram` 中已更新的 Bank `b` 内容（与硬件同体写监听清除 `active_lut_valid_q` 后触发 8 拍冷载新表保持逐比特等价），且覆写异体 Bank $b' \ne b$ 绝不污染 Bank `b`。非法 `sfu_func_id < 8`、未激活浮点 `dtype`、`row_bcast_en != 0` 或非零保留位均报 `IRQ_ILLEGAL_INSN`。

**本节结论**：`LUT_SRAM` 与 `VEC_SFU` 建模严格守住 `0xE000..0xE07F` 物理边界、原始位模式零加法查表与动态重载即刻生效语义，与硬件写监听机制 1:1 闭合。

#### 4.2.8 `VEC_FMA (INT32→INT64)`、`VEC_CAST (5×5 + 标量 FP16)` 与 `PPU_STORE (UINT8=0x1 / FP16=0x8)` 黄金语义

**本节要解决的问题**：如何精确定义深度可分离卷积所需的 `VEC_FMA` 无溢出累加、`VEC_CAST` `5×5` 类型互转与标量 `FP16` 零扩展，以及 `PPU_STORE` 的 `UINT8 (0x1)` 与 `FP16 (0x8)` 出站反量化（输入：各管道快照与源数据；输出：逐比特精确的片上或标量写回结果）？

对齐 [ISA v1.0 §5.23](../../arch/specs/npu_isa_v1.md#523-ppu_store)、[§5.28](../../arch/specs/npu_isa_v1.md#528-vec_fma)、[§5.34](../../arch/specs/npu_isa_v1.md#534-vec_cast) 与 [计算通路详设](../../rtl/docs/2.1c_mxu_ppu_vec_lld.md)，先明确两条决定数值建模方式的底层算术痛点与取舍：

- **为何 `VEC_FMA` 严禁先截断乘积再加（`DWConv` 爆 `INT16` 痛点）**：两个 `INT8` 元素单抽头乘积可达 `[-16256, +16384]`，`3×3`（9 抽头）深度可分离卷积理论累加极值达 `±147,456`、`5×5`（25 抽头）达 `±409,600`，均远超 `INT16` 上限 `32,767`；同理在 `INT32` 模式下，若先截断 32×32 乘积再叠加反向大偏置会造成不可逆回绕。因此必须先在严格无溢出的宽位宽完成融合乘加，仅在末级写回时按 `sat_en` 饱和或截断。
- **为何 `PPU_STORE FP16 (0x8)` 必须采用非融合 `FP32 RNE` 而非宿主 `FP64` 或单次 `FMA`**：若在功能模型中用 Python 原生 `FP64` 算完全式再转 `FP16`，或把缩放乘与零点加合并为单次融合乘加（`FMA`），在单精度中间值恰好落于半精度舍入中点时会产生**双舍入（Double Rounding）**或省去中间舍入，引发与硬件五级非融合 `FP32` 流水线 `1-ULP` 静默漂移。因此模型必须逐级还原五步非融合标准 IEEE-754 `FP32 RNE` 运算，确保跨端 `0-ULP` 等价。

**一、`VEC_FMA` 与 `VEC_CAST` 位精确契约**

1. **`VEC_FMA`（`DST[i] = SRC0[i] * SRC1[i] + DST[i]`）无溢出融合位宽**：
   - 先在无限精度整数域（等效硬件无溢出宽化位宽：`INT8 / UINT8 → INT32`、`INT16 / INT32 → INT64`）计算 $t = a \cdot b + c$，**严禁先对乘积 $a \cdot b$ 截断或饱和再加 $c$**；
   - 重点锁定 **`INT32 (0x3)` → `INT64`（`sat_en = 1`）**：对任意 $a, b, c \in [-2^{31}, 2^{31} - 1]$，精确融合值落于 $[-2^{62}, 2^{62} + 2^{31} - 1] \subset [-2^{63}, 2^{63} - 1]$ 零溢出；`sat_en = 1` 时饱和钳位至 `[-2^31, 2^31 - 1]`，`sat_en = 0` 时取低 32 位补码截断；
   - `INT8 / UINT8 / INT16` 同理仅在写回前按 `sat_en` 饱和或截断；1-Lane 标量写回 `S4..S255` 时 `UINT8` 零扩展、`INT8 / INT16` 符号扩展至 32-bit。
2. **`VEC_CAST`（`{INT8, UINT8, INT16, INT32, FP16(0x8)}` 全 `5×5` 互转与标量 `FP16` 零扩展）**：
   - **整数 ↔ 整数**：先按源类型解释为精确整数（`UINT8` 零扩展、其余符号扩展），再按 `sat_en = 1` 饱和钳位或 `sat_en = 0` 补码截断；
   - **整数 → `FP16 (0x8)`**：`INT8 / UINT8` 全值域无损；`INT16 / INT32` 按 `round_mode ∈ {RNE(00), RTZ(01)}` 舍入至 IEEE-754 `FP16`（零恒为 `+0.0 = 0x0000`）。`RNE` 拐点为 $|v| \ge 65520$（`sat_en = 1` 钳 `±65504 = 0x7BFF / 0xFBFF`，`sat_en = 0` 输 `±Inf = 0x7C00 / 0xFC00`）；`RTZ` 下任意 $|v| > 65504$ 不论 `sat_en` 均向零截断至 `±65504`；
   - **`FP16 (0x8)` → 整数**：锁定 **`±0.0 → 0`**、**`NaN → 0`**（安全零，零异常）、**`+Inf → dst_max`**、**`-Inf → dst_min`**、`Subnormal → 0`；有限值先按 `RNE / RTZ` 舍入为精确整数，再按 `sat_en` 钳位或截断；`FP16 → FP16` 逐比特透传；
   - **跨位宽步长与标量 `FP16`**：强制 `row_bcast_en == 0`；`row_stride_lines == 0` 时源与目的各自推导紧凑步长 $S_{\text{src}} = \lceil \text{vec\_len} \cdot B_{\text{src}} / 32 \rceil$ 与 $S_{\text{dst}} = \lceil \text{vec\_len} \cdot B_{\text{dst}} / 32 \rceil$；显式 `row_stride_lines != 0` 须满足 `>= max(S_src, S_dst)`；**1-Lane 标量模式下 `FP16` 占 `S[idx][15:0]` 且高 16 位强制零扩展（`[31:16] = 16'h0000`）**。

**二、`PPU_STORE`（`UINT8 = 0x1` 与 `FP16 = 0x8`）出站反量化契约**

3. **`PPU_STORE`（永久锁定 Option A 级序）**：
   - **不可颠倒级序铁律**：不论 `INT8`、`UINT8` 还是 `FP16`，**Stage 4 `Act` 永远严格先于 Stage 5 `ResAdd`**。
   - **`INT8 (0x0)` 与 `UINT8 (0x1)`（`scale_is_fp16 == 0`）统一残差扩展规则**：复用第 4.2.3 节 64-bit 六级定点通路；当 `res_add_en == 1` 时，不论 `out_dtype` 为 `INT8 (0x0)` 还是 `UINT8 (0x1)`，Stage 5 残差扩展均**严格且唯一由 `CSR_PPU_ATTR.res_dtype` 决定**（`INT8 (0x0) → sext64`、`UINT8 (0x1) → zext64`，消除 `out_dtype = INT8 + res_dtype = UINT8` 的 `256 ULP` 分歧）；Stage 6 按 `out_dtype` 分别饱和至 `[-128, +127]` 或 **`[0, 255]`**。
   - **`FP16 (0x8)`（`scale_is_fp16 == 1`；编码 `0x4` 为 `Q15` 严禁混用）**：双向强校验 `scale_is_fp16 == 1`、`out_dtype == FP16 (0x8)`、`shift_amt == 0` 及开启残差时 `res_dtype == FP16 (0x8)`（违者报 `IRQ_ILLEGAL_INSN`）。按以下五步非融合标准 IEEE-754 `FP32 RNE` 运算保证与硬件五级流水 `0-ULP` 等价：

$$v_0 = \text{sext}_{33}(\text{acc}_{i32}) + (\text{bias\_en} \ ? \ \text{sext}_{33}(\text{bias}_{i32}) : 0), \qquad f_0 = \text{int33\_to\_fp32\_rne}(v_0)$$

$$f_1 = \text{fp32\_add\_rne}\!\big(\text{fp32\_mul\_rne}(f_0,\; \text{fp16\_to\_fp32}(s_{16})),\; \text{fp16\_to\_fp32}(z_{16})\big)$$

$$f_2 = \text{act}_{\text{fp32}}(f_1), \qquad f_3 = \text{res\_add\_en} \ ? \ \text{fp32\_add\_rne}(f_2,\; \text{fp16\_to\_fp32}(\text{res}_{16})) : f_2$$

$$y_{\text{fp16}} = \text{fp32\_to\_fp16}(f_3,\; \text{round\_mode})$$

   - **`FP32 → FP16` 全部 IEEE-754 边界规则**：
     - **`int33_to_fp32_rne` 等价性**：`acc_i32 + bias_i32` 严格落于 33-bit 有符号区间 $[-2^{32}, 2^{32} - 2]$，`int33_to_fp32_rne` 与 `int64_to_fp32_rne` 逐比特 `0-ULP` 一致；
     - **`Subnormal` 渐进下溢与晋升**：当 `FP32` 无偏指数落于 `[-24, -15]` 时右移 $d = -14 - e_{\text{unbiased}} \in [1, 10]$ 位合并粘滞位按 `RNE / RTZ` 舍入；`RNE` 尾数进位至 `11'h400` 时自动晋升为最小正规数 **`0x0400`（保留原符号）**；指数 `< -24` 时 `RNE` 仅在严格大于 $2^{-25}$ 时进位至最小次正规数 `0x0001`，其余下溢为带符号零；
     - **上溢与特殊值**：`RNE (0)` 下 $|f_3| \ge 65520.0$ 输出 **`±Inf (0x7C00 / 0xFC00)`**，`RTZ (1)` 下有限 $|f_3| > 65504.0$ 截断至 **`±65504.0 (0x7BFF / 0xFBFF)`**；任意 `NaN` 规范化为 **`0x7E00`**；`±0.0` 保留符号位；
     - **32 B 整行写回**：每 16 通道占 1 条完整 32 B Line，有效行步长 `eff_stride = (dst_stride != 0) ? dst_stride : N_tiles`。

**本节结论**：`VEC_FMA`、`VEC_CAST` 与 `PPU_STORE (UINT8 / FP16=0x8)` 的全部位宽、舍入拐点、标量零扩展及 Option A 级序均以零歧义数学公式锁定，完整承接视觉与混合精度验证真值。

### 4.3 逐步数值推演：定点尾块与视觉混合精度关键边界核算

#### 4.3.1 算例一：非对齐尾块填充与 `PPU` 定点关键边界通道核算

- **目的**：在 $M = 16, K = 10, N = 16$（按 `K0 = 8` 补齐为 $K_{\text{pad}} = 16$、拆为两段 8 列）的小规模闭合算例上，逐项核验输入激活零点尾填充以及后处理 4 类高危数值边界（大规模负载下仅扩展块数与循环轮次，微观算术完全一致）。
- **计算**：
  1. **尾块激活零点填充校验**：设激活输入量化零点 `act_zp = -20`（`0xEC`）。块 1 搬运最后 2 列（`row_bytes = 2`）且 `zpad = 1`，片上尾行 `[2..31]` 全部填入 `-20`。矩阵乘消费前 8 字节（2 个有效列加 6 个填充列），设这 6 个填充列对应的权重和为 `+18`，则去零点后尾列净内积贡献为：
     $$(-20 - (-20)) \times 18 = 0$$
     若错误补 `0`，则会静默引入 `(0 - (-20)) × 18 = +360` 的系统性偏置。
  2. **通道 0（偶数半值 `RNE` 边界 + `0x0000` 合法零点地址）**：设 `gran = 1`、`shift = 15`（$2^{15} = 32,768$）、零点表置于 L1 首行 `l1_zp_addr = 0x0000` 且 `zp[0] = 2`。给定 `acc + bias = 256`、`scale_u16 = 8,256`，乘积与商如下：
     $$p = 256 \times 8{,}256 = 2{,}113{,}536, \qquad \frac{p}{32{,}768} = 64.5 \implies q_0 = 64,\ \text{rem} = 16{,}384 = h$$
     因整商 64 为偶数，`RNE` 保持 `64`；读取 `0x0000` 首行零点 `+2` 得 `66`，经 `RELU(66, 2) = 66` 并加残差 `0`，饱和输出 **`66`**。
  3. **通道 1（负奇数半值 `RNE` vs `RTZ` + 先激活后残差加）**：给定 `acc + bias = -256`、`scale_u16 = 8,384`、`zp[1] = 0`、`res = -5`。精确商为 `-65.5`：
     - `RNE` 因奇商 65 进偶得 `-66`（对照：`RTZ` 向零截断得 `-65`）；
     - Stage 4 先执行 `RELU(-66, 0) = 0`，Stage 5 再叠加残差 `-5` 得 **`-5`**（若颠倒顺序先加残差再 `RELU` 会错算为 `0`）。
  4. **通道 2（49-bit 防溢出极限）**：给定 `acc = 2,147,483,647`、`bias = 0`、`scale_u16 = 65,535`、`shift = 41`。`INT64` 精确乘积为：
     $$p = 2{,}147{,}483{,}647 \times 65{,}535 = 140{,}735{,}340{,}806{,}145 \approx 63.999023 \times 2^{41}$$
     `RNE` 精确进位输出 **`64`**（若采用 32-bit 乘法会直接回绕出错）。
- **结论**：非对齐激活零点填充将尾块偏置精确归零，后处理六级方程在 `0x0000` 首址、正负半值平局、Option A 激活序与 49-bit 极限乘积四类边界上全部逐比特闭合。

#### 4.3.2 算例二：`Phase 2A-2` 视觉指令关键边界闭合核算

- **目的**：串联 `TMA_LOAD_IM2COL` 越界零点/下界填充、`TMA_RESIZE` 非二次幂 `Q16.16` 整数除法与双线性 `RNE`、`VEC_SFU` 原始字节下标查表，以及 `PPU_STORE FP16 (0x8)` 四类 IEEE-754 极值边界，核验纯整数与非融合浮点黄金算术完全闭合。
- **计算**：
  1. **`TMA_LOAD_IM2COL` 越界填充对照**：对 `3×3×4` 特征图在 `2×2` 窗口取 `(ih, iw) = (-1, 1)` 越界抽头，`Conv2D` 配 `pad_en = 1, pad_val = 0x8B (-117, act_zp)` 写入 `4 B` `0x8B` 且不触发外部内存读；同一越界坐标用于 `MaxPool2d` 时改配 `pad_val = 0x80 (-128, INT8 q_min)`，使后续 `VEC_MAX` 池化全负窗口 `[-50, -30, -128, -128]` 精确输出 `-30` 而非被零点抬高。
  2. **`TMA_RESIZE` 非二次幂整数除法与 `Bilinear RNE`**：取 `scale = 3.0`（`FP16 = 0x4200`, `e = 16, m = 512`），精确整数上取整得 $\text{step\_q16} = \lceil 2^{25} / 1536 \rceil = \mathbf{21{,}846}$（满足 `21,846 × 3 = 65,538 ≥ 65,536`，全坐标域零 `1-pixel` 偏移）。取 `2× Bilinear + half_pixel` 邻域 `INT8 (-10, 2, 6, 14)`、权重 `(w_y, w_x) = (64, 64)`，加权和 $S = -212{,}992$，对称 `RNE >> 16`（$|S| = 3 \times 65536 + 16384$，余数小于半值 `32768`）输出 **`-3`**。
  3. **`VEC_SFU` 原始位模式零加法查表**：设 `SiLU` 非对称表驻留 Bank `0`（`0xE000..0xE007`），输入 `INT8` 元素 `-26`（补码 `0xE6`）。硬件与模型直接取无符号下标 `idx = 0xE6 = 230`，定位至行 `0xE000 + (230 >> 5) = 0xE007`、行内字节 `230 & 0x1F = 6`，直读表字节 `0x80 (-128)` 输出，零加法且 `0-ULP` 命中。
  4. **`PPU_STORE FP16 (0x8)` 四类 IEEE-754 边界**：设 `scale_is_fp16 = 1, shift_amt = 0`：① `f_3 = +65520.0`：`RNE` 上溢输出 **`0x7C00 (+Inf)`**，`RTZ` 截断输出 **`0x7BFF (+65504.0)`**；② `f_3 = 2^{-15}`（`0x3800_0000`, `e_unbiased = -15`）：右移 `1` 位得次正规数 **`0x0200`**；③ `f_3 = 2^{-14} - 2^{-25}`（最大 `Subnormal` 上沿中点）：`RNE` 进位至 `11'h400` 晋升为最小正规数 **`0x0400`**；④ `f_3 = 0x7FC1_2345 (NaN)`：规范化输出 **`0x7E00`**。
- **结论**：上述四项视觉与浮点边界在 `PVModel` 中均以纯确定性位级规则闭合，可直接作为 RTL 与第三方高精度数学参考的双端基准。

### 4.4 结论

- 片上越界检查统一采用 17-bit 无回绕整数扩展，零脏写阻断 L1 / ACC / `LUT_SRAM (0xE000..0xE07F)` 越界，并严格把 `0x0000` 视为合法首址。
- `TMA` 行尾以 `pad_val[7:0]` 区分卷积 `act_zp` 与池化 `q_min`；`TMA_LOAD_IM2COL` 锁定无除法滚动与双布局写回；`TMA_RESIZE` 锁定纯整数 `Q16.16` 除法、定点 `RNE` 与片上 `src/dst` 重叠拦截。
- `LUT_SRAM` 建模 `4 KB`（8 Bank × 16 Lines × 32 B）并支持动态重载即刻生效，`VEC_SFU` 按原始 8-bit 位模式零加法查表；`VEC_FMA` 锁定 `INT32 → INT64` 防溢出融合，`VEC_CAST` 锁定 `5×5` 互转与标量 `FP16` 高 16 位零扩展。
- `PPU` 永久固化 Option A 级序（`Stage 4 Act` 先于 `Stage 5 ResAdd`），在 64-bit `INT8 / UINT8` 定点通路之上扩展 `int33_to_fp32_rne` 与 `FP32 → FP16` 全边界出站反量化，并与 `CSU_CAP_MASK_LO = 32'h0000_0021` 精确绑定。

---

## 5. 子模块三：全 6 类硬件异常、双终态排空模型与端到端执行走查

### 5.1 目标

**本节要解决的问题**：当指令流触发非法编码、片上越界、总线故障、事件溢出、循环栈错误或死锁时，功能模型如何与真实芯片控制单元保持 1:1 一致的寄存器冻结现场与软复位恢复语义？

- **输入**：执行期任意模块抛出的 6 类硬件故障信号，以及宿主显式发起的核内软复位或全局冷复位请求。
- **输出**：进入 `ST_FAULT` 保留现场的错误结果（含精确 `status`、`irq_status`、`fault_pc`），或进入 `ST_IDLE` 干净恢复就绪的状态机镜像。
- **不做什么**：不模拟硬件物理排空期间的 AXI 在途握手拍数（由硬件仿真桥与协议断言守护）。

### 5.2 分析

#### 5.2.1 核内故障冻结终态与宿主软复位清零终态双轨对齐

为了确保主机运行时、随机压测平台与 RTL 仿真观察到完全一致的状态机行为，模型严格对齐 [前端与全局控制单元详设](../../rtl/docs/2.1a_frontend_csu_lld.md) 的两阶段排空双终态模型（对应图 3-1 右栏 Step 3）：

1. **终态 A · 核内硬件异常（`ST_FAULT_DRAIN → ST_FAULT (2'b11)`）**
   - 任一异常触发当拍，模型立即停止后续取指并阻断未提交的片上写操作（等效硬件排空期屏蔽片上写使能并抽干在途总线事务）。
   - 状态机切至 `ST_FAULT (2'b11)`，置位 `CSU_IRQ_STATUS` 对应错误位并冻结首次故障字偏移 `fault_pc`。
   - **严禁自动清核、严禁清零 `G0` 基址表、严禁自动退回 `ST_IDLE`**，确保宿主能够像在硅片上一样安全读取完整故障现场。
2. **终态 B · 宿主显式软复位（`ST_RESET_DRAIN → ST_IDLE (2'b00)`）**
   - 当调用 `PVModel.reset(global_rst=...)` 或收到跨进程 `MSG_SOFT_RESET` 帧时，按双粒度复位：
   - **单核热复位（`CORE_RST_MASK[0] = 1`，`global_rst = False`）**：清空五条队列、循环栈、`@AGU`、`EVT[0..15]`，并将 `G1..G6` Shadow CSR 恢复默认初值（`CSR_POSTOP_0..3 = 48'h0000_007F_FF80`），状态翻回 `ST_IDLE (2'b00)`，同时**完整保留 `G0: CSR_EXT_BASE_0..7`** 免去宿主重配。
   - **全片冷复位（`GLOBAL_RST = bit[31] = 1`，`global_rst = True`）**：除上述核内清零外，同步清零 `G0`、`CSU_IRQ_STATUS / ENABLE`、`comp_code` 与性能计数，完全回到上电初始态。

#### 5.2.2 全 6 类硬件异常触发源、返回码与故障指针冻结契约

表 5-1 锁定了全部 6 类硬件异常的中断位掩码、精确触发条件、作业返回码以及 `fault_pc` 冻结语义，确保功能模型与 RTL 双端 1:1 对齐。

**表 5-1：`PVModel` 全 6 类硬件异常触发源、返回码与精确 `fault_pc` 对齐表**

| 异常中断位 | 掩码 | 精确触发场景（功能模型与 RTL 双端 1:1 一致） | `PvRunResult.status` | `fault_pc` 冻结语义 |
| :--- | :---: | :--- | :---: | :--- |
| **`IRQ_ILLEGAL_INSN`** | `0x02` (`bit 1`) | 1. 门铃未对齐或长度为 0；非法编码、未激活指令或任意 `rsvd(0)!=0`<br>2. 越权写 `G0` / 未定义槽 / `S0..S3` 或 `> 0xF0FF`<br>3. `IM2COL / RESIZE` 零维度、非法 `scale`、`align_corners && half_pixel` 或 `L1 src/dst` 重叠<br>4. `VEC_CAST / SFU` 非法 `dtype / round_mode / row_bcast / sfu_func_id<8` 或 `PPU FP16` 双向绑定违例 | `NPU_ERR_HW_FAULT (-4)` | 门铃错为 `0`；其余为触发非法指令字偏移 `PC` |
| **`IRQ_L1_OOB`** | `0x04` (`bit 2`) | 1. `TMA / MXU / PPU / VEC` 任一 L1 访问 `>= 0x2000`、`ACC` 越出合法 512 行或 17-bit 高址越界（如 `0xFFFF`）<br>2. `TMA_LOAD_2D` 写 `LUT_SRAM` 越过 `0xE07F`、非允许管道访问 `LUT_SRAM` 或访问未实现 `L2_WIN` | `NPU_ERR_HW_FAULT (-4)` | 触发越界微操作的发射 `PC` |
| **`IRQ_AXI_BUS_ERR`** | `0x08` (`bit 3`) | `IFETCH`、`TMA_LOAD_2D` 或 `TMA_STORE_2D` 命中 `PvMemoryModel` 故障区间或非法未映射 `shm` 地址 | `NPU_ERR_HW_FAULT (-4)` | 触发总线错指令的 `PC` |
| **`IRQ_EVENT_OVF`** | `0x10` (`bit 4`) | `SET_EVENT` 退休时对应事件槽计数值已为 `15`，再加 1 溢出 | `NPU_ERR_HW_FAULT (-4)` | 触发溢出的 `SET_EVENT` `PC` |
| **`IRQ_LOOP_STACK_ERR`** | `0x20` (`bit 5`) | `LOOP_BEGIN` 激活已 `active == 1` 的同层 `lvl`，或孤立 `LOOP_END` 命中 `active == 0` | `NPU_ERR_HW_FAULT (-4)` | 触发违例循环指令的精确 `PC` |
| **`IRQ_WDT_TIMEOUT`** | `0x40` (`bit 6`) | 五管道全阻塞于 `WAIT_EVENT` 且前端停滞（`not made_progress`）或达 `max_steps` | `NPU_ERR_TIMEOUT (-5)` | 死锁停顿处前端 `PC` |

### 5.3 端到端走查：主路径闭合与越界故障软复位恢复对照

图 5-1 串联第 3 章异步快照与第 4 章数值边界，完整展示从前端发射到 `TMA_STORE_2D` 写回 `epoch_write_log` 并以 `HALT` 归零的端到端主路径。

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

**图 5-1：双缓冲异步快照、`act_zp` 行尾填充与 `PPU` 精确算术端到端走查时序图。**

- **目的**：对比正常退休闭环与越界故障后的双终态恢复行为（涵盖 `0x2000` 边界与 `0xFFFF` 17-bit 防回绕场景）。
- **计算**：
  1. **正常主路径闭环**：作业配置 48-bit 高址 `EXT_BASE[4] = 0x0001_0020_0000`、`EXT_BASE[0] = 0x0001_0010_0000`、`EXT_BASE[5] = 0x0001_0030_0000`（输出区末尾追加 `64 B 0xA5` 哨兵）。完成图 5-1 全部计算后，`TMA_STORE_2D` 写出 256 B 并向 `epoch_write_log` 追加 `(epoch=0, 0x0001_0030_0000, 256B)`；尾部 64 B `0xA5` 哨兵完好无损；`HALT(comp_code=0x42)` 等待五条队列全空后返回 `status = NPU_OK`、`irq_status = 0x01` 与全零 `evt = [0]*16`。
  2. **故障冻结对照（`0x2000` 边界与 `0xFFFF` 防回绕）**：若在 `PC=5` 注入越界指令 `TMA_LOAD_2D(dst=0x2000)` 或高址回绕攻击 `TMA_LOAD_2D(dst=0xFFFF, row_bytes=64)`，17-bit 扩位检查分别算出 `0x2000 >= 8192` 与 `0xFFFF + 2 = 0x1_0001 >= 8192`，均在零脏写状态下立即切入 `ST_FAULT (2'b11)`，返回 `status = NPU_ERR_HW_FAULT (-4)`、`irq_status = 0x04`、`fault_pc = 5`，同时完整保留 `G0` 基址表。
  3. **单核热复位恢复**：宿主随后发送 `MSG_SOFT_RESET(0x0000_0001)`（`CORE_RST_MASK[0] = 1`），状态机清零核内队列、事件与 `G1..G6` 配置后退回 `ST_IDLE (2'b00)`；由于 `G0` 基址表保持有效，下一轮合法作业无需重新配置外部基址即可直接复跑并达成 `0-ULP` 一致。
- **结论**：正常路径精确记录写账并归零事件，异常路径在写入前零污染冻结 `fault_pc` 并通过单核热复位无损恢复。

### 5.4 结论

- 核内故障严格停在 `ST_FAULT` 保留 `fault_pc`、`irq_status` 与 `G0`，宿主复位严格退回 `ST_IDLE` 按 `CORE_RST / GLOBAL_RST` 双粒度清零。
- 6 类硬件异常与全局控制单元中断位、返回码及 `fault_pc` 语义实现 1:1 锁定，并与 17-bit 无回绕越界检查闭合。

---

## 6. 子模块四：`pv_worker.py` 零拷贝跨进程帧协议与集成使用指南

### 6.1 目标

**本节要解决的问题**：主机 C 运行时如何在 macOS arm64 与 KV260 Linux aarch64 双平台上以低于 `1 ms` 的通信开销拉起纯 Python 功能模型并共享大张量内存，同时面向外部集成者提供零内部研发语境的命令行与排障闭环？

- **输入**：主机侧开辟的共享后备文件、标准输入小端二进制请求帧（或 `inproc=1` 进程内回调）。
- **输出**：就地更新的共享内存输出页与标准输出小端二进制响应帧。
- **不做什么**：不承担主机侧虚拟内存分配策略（归属主机运行时 `pv_backend.c`），也不引入任何第三方 RPC 框架。

### 6.2 分析

#### 6.2.1 进程隔离动机与单一后备文件内存映射池设计

在 C 与 Python 跨语言联调中，静态链接 `libpython` 会因不同平台 Python 版本与 GIL 约束引发崩溃；而直接通过匿名管道序列化数 MB 权重与特征图又会产生显著的拷贝开销。因此，主机 C 运行时（`pv_backend.c`）与常驻子进程 `pv_worker.py` 采用**单一普通后备文件 `open() + mmap()` 共享 DMA 池 + 标准输入/输出定长二进制帧**架构（同时保留 `inproc=1` 进程内直调回调模式供单进程测试加速）。

选用单一普通后备文件而非 `shm_open()` 的关键工程原因在于：macOS 内核对 `shm_open` 对象路径名施加严格的 31 字节长度上限，且若每次申请片外内存都创建独立共享对象，会带来额外系统调用与文件描述符泄漏风险。初始化阶段一次性映射固定大小内存池后，每次提交作业仅在帧尾携带 `N` 条活跃区间三元组 `(dma_paddr, size_bytes, shm_offset)`，`ShmMappedMemoryModel` 原地直接读写共享页，将均摊跨进程开销压缩至低于 `0.8 ms/job`。

![pv_worker.py POSIX mmap 零拷贝定长二进制帧 IPC 协议与交互时序](../../docs/assets/verif_pv_ipc_frame.svg)

**图 6-1：`pv_worker.py` POSIX `mmap` 零拷贝定长二进制帧 IPC 协议四阶段交互时序与字节布局图。**

#### 6.2.2 四阶段交互周期与线协议三条防断不变量

对照图 6-1 左半区，完整交互周期分为四个阶段（全字段 Little-Endian 字节布局与 `struct` 格式完整定义见附录 A 表 A-4，与 [主机运行时与 HAL 详设](../../sw/runtime/docs/p1_runtime_hal_lld.md) `npu_pv_ipc.h` 逐字节锁定）：

1. **阶段 1（建池与能力自发现）**：C 侧创建并映射单一后备文件，拉起常驻 `pv_worker.py`，发送空载荷 `MSG_QUERY_CAPS (0x0001)` 校验 32 B 响应中的 `isa_ver = 0x0101_0000`、`cap_mask = 0x0000_0021`（`Phase 2A-2` 视觉配置；`Iter-1` 兼容模式为 `0x0000_0001`）与 `sku_geom = 0x1040_0448`。
2. **阶段 2（DMA 零拷贝装填与区间表下发）**：C 侧直接向映射页写入指令流、分形权重与输入激活，经管道发送 `88 + 24 × N` 字节的 `MSG_SUBMIT_JOB (0x0002)` 请求帧。
3. **阶段 3（原地零拷贝执行）**：`pv_worker.py` 构造 `ShmMappedMemoryModel` 映射共享视图，`PVModel` 原地读取输入并将输出写回共享页，零张量拷贝。
4. **阶段 4（回包、软复位与退出）**：Worker 回传 44 B 响应帧（含 `status`、`total_cycles`、`pipe_busy[5]`、`comp_code`、`irq_status`、`fault_pc`），C 侧零拷贝直读结果，并按需发送 `MSG_SOFT_RESET (0x0003)` 或 `MSG_SHUTDOWN (0x0004)` 干净退出。

整个线协议由三条防断硬不变量守护：

- **响应首字镜像**：所有响应 8 B 帧头的首字恒为 `req_msg_type | 0x8000_0000`。
- **提交载荷硬校验**：`MSG_SUBMIT_JOB` 强制核验 `core_mask == 0x1` 且 `payload_len == 88 + 24 * num_regions`，违者直接返回 `NPU_ERR_INVALID_ARG (-1)`。
- **故障不断链不变量**：`PVModel` 捕获任意硬件异常或死锁后，IPC 通道保持连通，正常回传 44 B 响应帧，借 `status = -4` 或 `-5` 连同精确 `irq_status` 与 `fault_pc` 交由调用方诊断并软复位恢复。

### 6.3 逐步帧走查与外部集成命令行排障指南

#### 1. 逐步帧走查：`MSG_SUBMIT_JOB` 帧长与区间映射校验

- **目的**：以带 3 段内存区间（指令流、权重、输入输出缓冲）的作业为例，核验 `MSG_SUBMIT_JOB` 线协议字节长度与地址映射闭环。
- **计算**：
  1. **帧头与固定载荷**：8 B 帧头填 `msg_type = 0x0002`、载荷长度 `payload_len = 88 + 24 × 3 = 160` B；固定头含 `core_mask = 0x1`（4 B）、`cmd_paddr = 0x0001_0000_0000`（8 B）、`cmd_len = 64`（4 B）、`timeout_ms = 5000`（4 B）、`ext_base[0..7]`（64 B）与 `num_regions = 3`（4 B），合计 88 B。
  2. **区间表解析**：帧尾附带 3 条 24 B 三元组（共 72 B），例如 `(0x0001_0000_0000, 4096, 0)` 将大于 4 GB 的物理地址直接映射至后备文件偏移 `0` 起的 4 KB 页。
  3. **校验与回包**：Worker 核验 `160 == 88 + 24 × 3` 且 `core_mask == 1` 通过后原地执行，回传 8 B 响应头（`0x8000_0002`, `44`）加 44 B 响应体，整帧总计 52 B。
- **结论**：无论张量体量是几 KB 还是几十 MB，经管道传输的往返控制流量始终维持在百字节量级，实现零张量拷贝税。

#### 2. 独立运行命令行与常见故障排障

本模块仅依赖 Python 3 标准库，无需安装第三方包或商业 EDA 工具。集成工程师可通过以下命令自发现参数、独立启动常驻 Worker 或验证全链路：

```bash
# 1. 自发现 pv_worker.py 全部命令行参数与默认值
python3 verif/pv_model/pv_worker.py --help

# 2. 手动拉起常驻二进制帧 Worker（与主机 C 运行时联调）
python3 verif/pv_model/pv_worker.py --shm /tmp/npu_dma.shm --shm-size 16777216 --iter1-p1

# 3. 经主机 C 运行时端到端运行编译产物并核验 0-ULP
./sw/runtime/build/npu_mlp_smoke --backend pv --dev "inproc=1" --npub mlp2_16x64x64_res.npub --verify

# 4. 运行本模块全部 8 项独立白盒自动化单测
python3 -m unittest discover -s verif/pv_model -p "test_*.py" -v
```

遇到参数拒绝、硬件故障码或死锁超时时，可按表 6-1 快速定位根因并修复。

**表 6-1：`PV Model` 与 `pv_worker.py` 集成联调常见故障排障表**

| 故障现象或错误码 | 高概率根因 | 定位方法与修复措施 |
| :--- | :--- | :--- |
| **`NPU_ERR_INVALID_ARG (-1)`** | `MSG_SUBMIT_JOB` 帧长不等于 `88 + 24 × N`、`core_mask != 0x1`、`cmd_paddr` 未 64 B 对齐或 `cmd_len` 非 8 B 倍数 | 核对 C 侧结构体打包无隐式填充且为 Little-Endian；校验 `cmd_paddr[5:0] == 0` |
| **`NPU_ERR_HW_FAULT (-4)` + `irq_status = 0x02`** | 指令含非零保留位、在当前配置下触发未激活指令、尝试核内写 `G0` 或 `shift_amt > 47` | 按返回的 `fault_pc` 反汇编该 64-bit 指令字，对照附录 A 表 A-3 核查保留位与能力开关 |
| **`NPU_ERR_HW_FAULT (-4)` + `irq_status = 0x04 / 0x08`** | 片上访问越出 L1（`0x0000..0x1FFF`）或 ACC 区间（`0x04`）；外部地址落出 `num_regions` 映射区（`0x08`） | 核对 `fault_pc` 对应指令的 `@AGU` 有效地址与请求帧中 `(dma_paddr, size_bytes, shm_offset)` 区间 |
| **`NPU_ERR_TIMEOUT (-5)` + `irq_status = 0x40`** | 跨管道 `WAIT_EVENT` 环路死锁或缺失对应 `SET_EVENT`，全管道停滞无进展 | 核对循环体与收尾段中 `SET_EVENT` 与 `WAIT_EVENT` 是否净零配平 |

### 6.4 结论

- 进程隔离加单一后备文件 `mmap` 共享池完全规避了双平台 `libpython` 动态库与 GIL 风险，并将均摊跨进程开销控制在 `0.8 ms/job` 以内。
- 定长小端二进制帧协议通过三条防断不变量保障异常现场完整透传，不因硬件故障造成管道断裂。
- `--help` 自发现命令行与四类错误码排障表使外部集成者无需翻阅内部源码即可独立联调。

---

## 7. 验证维度与全篇结论

### 7.1 模块边界验证维度与无自审盲区治理

承接 [全栈测试总设](../../docs/test_design_master.md) 的架构级风险版图，本模块自身遵循“零自审盲区”治理纪律：除由 `1.2`（ISA 语义）与 `4.2`（算子 QA）执行详设与源码独立只读检视，并在硬件验证与算子测试中持续与 Verilator RTL 及独立 `Fraction / FP64` 数学真值双向交叉验证外，本模块第一层白盒套件聚焦五大验证维度（全部 8 项自动化单测映射表唯一维护于附录 B 表 B-1）：

1. **寄存器标识与 48-bit 寻址守恒**：核验只读身份证寄存器抗写保护及超过 4 GB 的 48-bit 基址高低拼接。
2. **定点舍入与后处理计算序**：锁定正负四象限半值平局的 `RNE / RTZ` 舍入、`shift = 0` 无损直通、Option A 激活先于残差加及 `INT8` 末级饱和。
3. **跨栈全链路与 `0x0000` 首址防呆**：验证超过 4 GB 端到端矩阵乘加偏置与残差通路，特意将非零逐通道零点表置于 L1 `0x0000` 防空指针误判。
4. **嵌套硬件循环、指针复位与非对齐尾保护**：覆盖 `AGU_STEP` 先于 `AGU_INIT`、内层退栈复位、2D 拷贝尾掩码与向量行广播 `0xA5` 哨兵保护。
5. **全 6 类硬件异常、门铃清零与跨进程往返**：覆盖全部 9 类译码违例、其余 5 类运行期异常、门铃自动复位及 `pv_worker.py` 全四类消息帧往返。

表 7-1 汇总上述五大验证维度与双层验证分工的对应关系，明确本模块第一层白盒自测与下游独立盲测各自防范的失效风险。例如，第 2 维度的定点舍入在白盒单测中覆盖四象限半值平局，同时由算子 QA 用独立高精度有理数参考执行交叉证伪。

**表 7-1：`PV Model` 五大模块边界验证维度与双层测试分工矩阵**

| 验证维度 | 防范的核心失效风险 | 本模块白盒覆盖重点（详见附录 B） | 上下游跨栈独立交叉验证 |
| :--- | :--- | :--- | :--- |
| **1. 寄存器与 48-bit 寻址** | 只读身份证遭篡改或 48-bit 地址高 16 位截断 | 只读寄存器写攻击与超过 4 GB 高低拼接回读 | 主机运行时与硬件单测 48-bit 高址核销 |
| **2. 定点舍入与计算序** | 半值舍入偏向、49-bit 乘法回绕或激活残差颠倒 | 四象限半值平局、`shift=0` 与先激活后残差 | `4.2` 独立 `FP64 / Fraction` 数学真值证伪 |
| **3. 端到端链路与 `0x0000` 防呆** | 误将 `l1_zp_addr = 0x0000` 视为空指针跳过 | `16×64×16` 全链路零点表置首行 `0x0000` | `4.1` 多折叠度 RTL 与 `4.4` 实板 `0-ULP` 校验 |
| **4. 循环指针与尾字节保护** | 指针步进顺序耦合、退栈未复位或尾行踩脏邻域 | 嵌套循环退栈复位、2D 尾裁剪与 `0xA5` 哨兵 | `4.1` 四模板随机指令压测与哨兵销账 |
| **5. 全 6 类异常与跨进程协议** | 保留位漏拦、死锁空转或异常导致 IPC 管道断裂 | 9 项译码错、5 类运行异常、门铃清零与 4 帧往返 | `4.1` RTL 双端异常软复位与 `3.3` 运行时联调 |

使用本模块产出的黄金记录表对真实 RTL 多网表矩阵执行单元隔离单测、四模板随机压测、8 规则 AXI4 断言与覆盖率签核的完整方案，详见兄弟文档 [4.1 芯片硬件验证详设](../docs/4.1_hw_dv_lld.md)。

### 7.2 全篇核心结论

1. **零同源独立隔离**：本模块仅依据冻结指令集规范与配置真源独立构建，严禁复用任何硬件或编译器实现源码，并与 `1.4 CA Model` 物理隔离，从根源切断同源共错与功能/性能耦合。
2. **五管道异步按值快照**：以发射拍 `@AGU` 解引用与 Shadow CSR 深拷贝结合五条异步队列、16 槽对称记分板及活性死锁判定，100% 忠实还原无标量核并发语义。
3. **跨折叠度位精确数学真值**：依靠 17-bit 无回绕片上护栏、`0x0000` 合法首址规则、`act_zp` 行尾填充、模 $2^{32}$ 结合律乘加与六级 64-bit `RNE / RTZ` 后处理序，以单一逻辑模型统一覆盖 `PHYS_K0 ∈ {8, 4, 2}` 三档网表。
4. **6/6 异常与双终态闭环**：全量对齐全局控制单元 6 类异常中断位与 `fault_pc` 冻结语义，严格区分故障冻结态 `ST_FAULT` 与双粒度软复位恢复态 `ST_IDLE`。
5. **跨平台零拷贝服务与演进清晰**：以单一后备文件 `mmap` 池与小端定长帧服务主机 C 运行时，均摊开销低于 `0.8 ms/job`；分阶段能力演进、性能加速反转阈值与外部同步映射全部集中登记于附录 C。

---

## 附录 A：模块契约速查卡与公开数据结构 / IPC 帧全表

### A.1 模块契约速查卡

**表 A-1：`4.0a` 功能黄金模型模块契约速查卡**

| 契约维度 | 冻结规格与唯一上游真源 |
| :--- | :--- |
| **文档定位与归属席位** | L3 独立成册详设（与 [`1.4 CA Model`](../ca_model/p1_ca_model_lld.md) 严格对称）· 责任席位 **`4.1` 芯片验证架构师**（独立盲写；经 **`1.2` ISA 权威 + `4.2` 算子 QA** 联合只读检视） |
| **覆盖源码边界** | `verif/pv_model/`（纯 Python 3 标准库实现，零第三方依赖、**严禁翻看或复用任何 `rtl/*.sv` 或编译器内部实现代码**）：`PVModel`、`PvConfig`、`AguState`、`PipeMicroOp`、`PvMemoryModel`、`ShmMappedMemoryModel`、`pv_worker.py` 与 `test_pv_model.py` |
| **上游冻结真源（SSOT）** | [`arch/configs/npu_isa_v1.jsonc`](../../arch/configs/npu_isa_v1.jsonc) · [`arch/configs/npu_sku_params.jsonc`](../../arch/configs/npu_sku_params.jsonc) · [`arch/specs/npu_isa_v1.md`](../../arch/specs/npu_isa_v1.md) · [`rtl/docs/p1_mas_pinlist.md`](../../rtl/docs/p1_mas_pinlist.md) · [`rtl/docs/2.1a_frontend_csu_lld.md`](../../rtl/docs/2.1a_frontend_csu_lld.md) · [`docs/test_design_master.md`](../../docs/test_design_master.md) |
| **核心建模粒度** | **5 管道异步按值快照位精确 ISA 功能引擎**（`TMA_LD / TMA_ST / MXU / PPU / VEC` + `16×4b` 对称事件计分板 + 4 级硬件循环 + 8 槽 `@AGU0..7` + `64×48b` Shadow CSR + `256×32b` Scalar RF）；**不建模微架构周期**（周期归 [`1.4 CA Model`](../ca_model/p1_ca_model_lld.md)） |
| **跨栈硬契约与能力门控** | 1. `rsvd(0)` 零容忍译码 + `19 → 24 → 35 → 39` 分期能力门控（`Phase 2A-2`: `CSU_CAP_MASK_LO = 32'h0000_0021`, `CAP_IM2COL`）<br>2. `SW-ECO-01` 全 16 槽对称计分板、`SW-ECO-02` `@AGU` 纯 XOR 跨 BG 乒乓、`SW-ECO-03` 行尾 `act_zp / q_min` 解耦填充<br>3. `4 KB LUT_SRAM`（`0xE000..0xE07F`）原始位模式直查、`Q16.16` 整数 `Resize` 与重叠拦截、`PPU Option A`（`INT8/UINT8/FP16=0x8`）及 `6/6` 异常双终态 |
| **跨进程与全栈消费者** | ① 经 **`pv_worker.py`（POSIX `mmap` 零拷贝 + Little-Endian 定长帧 IPC）** 与 `inproc=1` 回调供 [`3.3 Host Runtime PVBackend`](../../sw/runtime/docs/p1_runtime_hal_lld.md) 调用；② 输出 `epoch_write_log` 与预期 `irq_status / fault_pc` 供 [`4.1 HW DV`](../docs/4.1_hw_dv_lld.md)、[`4.2 算子 QA`](../docs/4.2_kernel_qa_lld.md)、[`4.3 编译器 QA`](../docs/4.3_compiler_qa_lld.md) 与 [`4.4 E2E QA`](../docs/4.4_sys_e2e_qa_lld.md) 执行 `0-ULP` 逐字节校验 |
| **矩阵维度记法统一** | 全篇矩阵乘维度严格统一为 **`(M, K, N)`**（对齐硬件原子分形 **`M0×K0×N0 = 16×8×16`**：$A[M, K] \times B[K, N] = C[M, N]$） |

### A.2 公开数据结构字段与不变量全表

表 A-2 集中定义了 `verif/pv_model/` 对外暴露与跨组件交接的五类核心数据结构，每列依次列出结构名称、职责定位、核心字段清单及必须守住的冻结不变量。集中沉淀该全表旨在确保上下游测试与主机运行时在零源码阅读条件下即可完成对接，例如外部记分牌只需消费 `PvRunResult.epoch_write_log` 即可按退休顺序逐字节核销 `TMA_STORE_2D` 落盘数据，而无需感知内部队列实现。

**表 A-2：`PV Model` 核心数据结构字段与不变量契约全表**

| 数据结构 | 所属职责 | 核心字段组成 | 冻结不变量约束 |
| :--- | :--- | :--- | :--- |
| **`PvConfig`** | 能力与门控配置 | `strict_rsvd_zero(True)`, `iter1_p1_profile(bool)`, `phase2a2_vision_profile(bool)`, `strict_resize_non_overlap(True)`, `cap_mask(u64)`, `l1_kb(256)`, `max_steps` | 1. `iter1_p1_profile=True` 锁定 `19` 条 P1 指令与 `0x1`<br>2. `phase2a2_vision_profile=True` 锁定 `24` 条视觉通路指令、`4 KB LUT_SRAM` 与 `0x21`（`CAP_INT8 \| CAP_IM2COL`）<br>3. 非零 `rsvd(0)` 零容忍 |
| **`AguState`** | 8 槽硬件指针状态 | `mode(0=EXT_32B, 1=L1_16B)`, `base_acc`, `init_saved`, `pp_xor`, `pp_phase(0/1)`, `pp_lvl_mask(4b)`, `reset_on_exit`, `reset_lvl`, `steps[4]` | L1 模式有效地址恒为 `(base_acc ^ (pp_xor if pp_phase else 0)) & 0xFFFF`，**`pp_xor` 绝不污染 `base_acc`** |
| **`PipeMicroOp`** | 发射期不可变快照 | `pc`, `insn(DecodedInsn)`, `resolved_dst`, `resolved_src0`, `resolved_src1`, `csr_snap(dict[int, int])` | 前端 Issue 拍一次性解引用 `@AGU0..7`（`0xEF00..0xEF07`）并深拷贝目标管道所需 Shadow CSR，消除 WAR 串扰 |
| **`PvMemoryModel` / `ShmMappedMemoryModel`** | 48-bit 外部内存视图 | `read_bytes(paddr48, n)`, `write_bytes(paddr48, data)`, `fault_ranges` / `add_fault_range()`, `regions[(dma_paddr, size, shm_off)]` | 支持 `> 4 GB` 48-bit 寻址；命中 `fault_ranges`（由 `add_fault_range()` 注入）或非法未映射区时抛总线错误触发 `IRQ_AXI_BUS_ERR` |
| **`PvRunResult`** | 作业级黄金结果 | `status`, `total_cycles`, `pipe_busy[5]`, `comp_code`, `irq_status`, `fault_pc`, `insns_executed`, `epoch_write_log` | `epoch_write_log` 按 `TMA_STORE_2D` 退休顺序记录 `[(epoch_id, paddr48, bytes)]`，是 `EpochScoreboard` 唯一真值记录表 |

### A.3 译码期硬拦截条件与分阶段能力门控全表

表 A-3 完整列出取指译码阶段的全部五类零容忍硬拦截维度、精确位域触发条件及随 `PvConfig` 能力掩码演进的分期解锁节奏。采用严格译码表而非静默放行，是为了确保任意非零保留位或超期指令在功能模型与 RTL 双端同步在发射拍触发 `IRQ_ILLEGAL_INSN`，例如 `Iter-1` 模式下执行 `NOP` 若低 54 位非零或尝试 `CFG_SETI` 写入 `G0` 基址槽，均在当拍冻结 `fault_pc` 中止运行。

**表 A-3：`PVModel` 译码期硬拦截条件与 `19 → 23 → 35 → 39` 分阶段能力门控总表**

| 检查维度 | 精确拦截规则（任一命中即当拍报 `IRQ_ILLEGAL_INSN (bit1)` 并冻结 `fault_pc`） | 分阶段放开演进（`PvConfig` 门控） |
| :--- | :--- | :--- |
| **指令流边界与对齐** | `cmd_paddr[5:0] != 0`（非 64 B 对齐）、`cmd_len_bytes == 0`、`cmd_len_bytes[2:0] != 0`（非 8 B 倍数），或顺序取指未遇 `HALT` 跑出 `cmd_len_bytes` | 全代际永久强制 |
| **`(CLASS, OPCODE)` 与分期白名单** | 未定义编码，或超出当前阶段活性白名单（`Iter-1`: 19 条；`Phase 2A-2`: 24 条，增量开放 `TMA_LOAD_IM2COL / TMA_RESIZE / VEC_FMA / VEC_CAST / VEC_SFU [INT8/UINT8 LUT 8..15]`，仍硬拦截未激活浮点与 P2/P3 指令） | `Iter-1 (19)` → `Phase 2A-2 (24)` → `Iter-2B / Gen-1 (35)` → `Iter-3B / Gen-2 (39)` |
| **全字段 `rsvd(0)` 保留位** | 指令字中任何规范标注 `rsvd(0)` 的位段非零（含 `IM2COL FLAGS[5]`、`VEC_CAST SRC1[15:5]`、`VEC_SFU FLAGS[5:4] / SRC1[15:4]` 及 `CSR_TMA_LD_AUX0..1` 对应保留位） | 全代际永久强制（`strict_rsvd_zero=True`） |
| **特权域与只读标量保护** | `CFG_SETI` 试图写 `G0 (0x00..0x07)` 或未定义 `CSR_ID`；`MOVI` / `VEC_*` 试图写只读硬连线标量 `S0..S3 (0xF000..0xF003)` 或访问 `> 0xF0FF`；`TMA_RESIZE SRC1` 或 `VEC_* (src1_scalar=1)` 落出 `[0xF000, 0xF0FF]` | 全代际永久强制 |
| **CSR 非法位域与特性门控** | 1. `CSR_QUANT`: `[47:43]!=0`、`shift_amt > 47`、`gran >= 2`；`Phase 2A-2` 放行 `scale_is_fp16 == 1` 但强绑定 `shift_amt == 0 && out_dtype == FP16(0x8)`（开残差时 `res_dtype == FP16(0x8)`）<br>2. `CSR_POSTOP`: `[47:38]!=0`、`round_mode >= 2`、`act_type >= 4`<br>3. `CSR_TMA_LD_AUX0..2`: `IM2COL / RESIZE` 零维度、`ow_start >= out_w`、非法 `scale`、`align_corners && half_pixel` 或 L1 `src/dst` 重叠<br>4. `VEC_CAST / SFU`: `row_bcast_en != 0`、`sfu_func_id < 8`、未激活浮点或 `row_stride_lines < max(S_src, S_dst)` | 随 `CSU_CAP_MASK_LO`（`0x1 → 0x21 → Gen-1 → Gen-2`）按阶段解锁 |

### A.4 `pv_worker.py` Little-Endian 定长二进制帧协议字节布局全表

表 A-4 按小端字节序精确定义通用 8 B 帧头及四类控制与作业消息的请求载荷、响应载荷与 Python `struct` 打包格式，与主机 C 运行时头文件 `sw/runtime/hal/npu_pv_ipc.h` 逐字节锁定。每一列严格固定字节宽与无隐式对齐边界，例如 `MSG_SUBMIT_JOB` 的请求体恒为 `88 + 24 × N` 字节、响应体恒为 `44` 字节，任何长度失配都会由协议层直接返回参数错误而不污染状态机。

**表 A-4：`pv_worker.py` Little-Endian 定长二进制帧协议契约总表（对齐 `sw/runtime/hal/npu_pv_ipc.h`）**

| 帧类型 / 消息名 | `msg_type` (`u32`) | Request Payload 结构（Python `struct` 格式与字节语义） | Response Payload 结构（Python `struct` 格式与字节语义） |
| :--- | :---: | :--- | :--- |
| **通用 8 B 帧头** | `<II` | `msg_type (u32)`, `payload_len (u32)` | `msg_type \| 0x8000_0000 (u32)`, `payload_len (u32)` |
| **`MSG_QUERY_CAPS`** | `0x0001` | 空载荷（`payload_len = 0`） | **`32 B`** `<iIQIIII`：`status(i32), isa_ver(u32), cap_mask(u64), sku_geom(u32), num_cores(u32), l1_kb(u32), l2_kb(u32)` |
| **`MSG_SUBMIT_JOB`** | `0x0002` | **`88 + 24*N B`**：固定头 `<IQII8QI`（`core_mask(u32), cmd_paddr(u64), cmd_len(u32), timeout_ms(u32), ext_base[8](8×u64), num_regions(u32)`）+ `N` 条 `<QQQ`（`dma_paddr(u64), size_bytes(u64), shm_offset(u64)`） | **`44 B`** `<iQ5IIII`：`status(i32), total_cycles(u64), pipe_busy[5](5×u32), comp_code(u32), irq_status(u32), fault_pc(u32)` |
| **`MSG_SOFT_RESET`** | `0x0003` | **`4 B`** `<I`：`[31] GLOBAL_RST`，`[3:0] CORE_RST_MASK` | **`4 B`** `<i`：`status(i32)`（`0 = NPU_OK`） |
| **`MSG_SHUTDOWN`** | `0x0004` | 空载荷（`payload_len = 0`） | **`4 B`** `<i`：返回 `status(i32) = 0` 后冲刷管道并以退出码 `0` 干净退出 |

---

## 附录 B：白盒单元测试映射总表（`TC-PV-01..08`）

下表完整保留 `verif/pv_model/test_pv_model.py`（测试类 `TestPvModel`）的全部 **8 项**白盒自动化单测映射，与 `scripts/check_workflow.py --all-llds --check-tc-tables` 门禁保持 1:1 双向锁定。

**表 B-1：`PV Model` 8 项白盒测试用例映射总表（`verif/pv_model/test_pv_model.py` · `TestPvModel`）**

| 用例编号 | 精确测试函数名（`TestPvModel`） | 核心验证不变量与边界构造 | 量化通过判据 |
| :--- | :--- | :--- | :--- |
| **`TC-PV-01`** | `test_csu_identity_and_mmio` | 读取 `CSU_ISA_VER / CAP_MASK_LO / CAP_MASK_HI / SKU_GEOM` 复位值；向只读 `CSU_ISA_VER` 写入 `0xDEAD_BEEF` 施写保护攻击；向 `CSU_EXT_BASE0_LO/HI` 写入 `> 4 GB` 48-bit 地址 `0x000A_BEEF_1234_5640` 并拼接回读 | 4 项身份证寄存器等于 SSOT 常量（`CAP_HI == 0`）；只读寄存器遭写入后零篡改；`(hi << 32) \| lo == 0x000A_BEEF_1234_5640` 逐比特一致 |
| **`TC-PV-02`** | `test_rne_and_rtz_halfway_ties` | 验证 `shift_round_signed()` 在 `shift=1` 下正负 4 象限半途平局 `{±1, ±3, ±5, ±7}` 的 `RNE (round_mode=0)` 舍入、`±3` 的 `RTZ (round_mode=1)` 截断及 `shift=0` 时 `-1234567` 无损直通边界 | `RNE` 精确输出 `{0, ±2, ±2, ±4}`（奇商进偶、偶商保持）；`RTZ` 精确输出 `+1 / -1`；`shift=0` 原样返回 `-1234567`（`0-ULP`） |
| **`TC-PV-03`** | `test_ppu_stage_order_act_before_resadd` | 调用 `ppu_elem_int8()` 验证 Option A 不可颠倒物理级序（激活先于残差加）：`q=-10` 经 `RELU(zp=0)` 后分别叠加 `res=-5` 与 `res=+120`；另测 `100+50` 与 `-100+(-50)` 末级 `INT8` 饱和边界 | `RELU(-10)+(-5) == -5`、`RELU(-10)+120 == 120`；正负溢出精确钳位至 `+127` 与 `-128` |
| **`TC-PV-04`** | `test_end_to_end_gemm_bias_relu_res_gt4gb` | 端到端 `16×64×16`（`M=16, K=64, N=16`）`INT8` `TMA_LOAD_2D → MXU_GEMM → PPU_STORE → TMA_STORE_2D`：4 组 `> 4 GB` 48-bit 基址、Per-Channel（`gran=1, shift=10`）且非零 `ZP` 表刻意置于 L1 首行 `0x0000`、叠加 `INT32` 偏置、`RELU` 与残差加 | `status == NPU_OK`、`comp_code == 0x42`、`irq_status == 1 << ALL_DONE`、退场 `evt == [0]*16`；`256 B` 输出与独立参考 **`0-ULP`** 全等 |
| **`TC-PV-05`** | `test_nested_loop_agu_reset_on_exit_and_step_order` | 先发 `AGU_STEP` 再发 `AGU_INIT`；构建 2 级嵌套循环（外层 `lvl=1, cnt=2, step=+4`；内层 `lvl=0, cnt=3, step=+1` 且 `reset_on_exit=1`，由内层 `LOOP_BEGIN` 快照 `init_saved`），循环体内执行 `TMA_COPY_L1(@AGU1, @AGU0)` 并写回 DDR | `status == NPU_OK`；写回 6 行首字节精确等于 `[0, 1, 2, 4, 5, 6]`，证明内层退栈准确复位基址后再按外层步长 `+4` 推进 |
| **`TC-PV-06`** | `test_tma_copy_l1_2d_tail_masking_and_vec_p1_ops` | 目的缓冲预填 `0xA5` 哨兵；执行 2D `TMA_COPY_L1`（`2 行 × 13 B` 非 32 B 对齐尾裁剪），紧接 `VEC_ADD(INT8, sat_en=1, row_bcast_en=1, rows=2, vec_len=13, row_stride_lines=0)` 验证默认行步长 `1` 与行广播 `+10 / +20` | `status == NPU_OK`；两行前 `13 B` 精确等于 `[11..23]` 与 `[53..65]`，两行尾部 `[13..31]` 共 `19 B` 保持 `0xA5` 零覆写 |
| **`TC-PV-07`** | `test_all_fault_irqs_and_doorbell_csr_reset` | 注入 9 项译码期 `ILLEGAL_INSN`（越权写 `G0`、`shift=48`、`scale_is_fp16=1`、`gemv_fold=1`、`bcast_en=1`、`PPU_STORE out_dtype = 0x4 (Q15)`、`NOP rsvd!=0`、`MOVI` 写只读 `S0`、`VEC_ADD` 标量越界）、其余 5 类异常（`L1_OOB`、`AXI_BUS_ERR`、16 连发 `SET_EVENT` `EVENT_OVF`、孤立 `LOOP_END` `LOOP_STACK_ERR`、`WAIT_EVENT` 死锁 `WDT_TIMEOUT`）及 Doorbell Shadow CSR 自动复位 | 9 项译码错误均报 `NPU_ERR_HW_FAULT`、`ILLEGAL_INSN(0x02)` 且 `fault_pc == 0`；其余 5 类精确命中对应中断位（死锁报 `NPU_ERR_TIMEOUT`）；新作业启动后 `CSR_POSTOP_0 == 0x0000_007F_FF80` 且 `CSR_MXU_SHAPE == 0` |
| **`TC-PV-08`** | `test_pv_worker_ipc_roundtrip` | 拉起 `pv_worker.py --shm <tmp> --shm-size 65536 --iter1-p1` 常驻子进程，顺序完成 `MSG_QUERY_CAPS`、`> 4 GB` 地址（`0x0001_0000_0000`）`mmap` 零拷贝 `MSG_SUBMIT_JOB`（`NOP + HALT(0x77)`）、`MSG_SOFT_RESET(0x8000_0000)` 与 `MSG_SHUTDOWN` 全协议往返 | 全部响应帧头匹配 `msg_type \| 0x8000_0000`；`QUERY_CAPS` 返回合法身份证与 `(1 core, 256 KB L1, 0 KB L2)`；`SUBMIT_JOB` 返回 `NPU_OK`、`total_cycles > 0`、`comp_code == 0x77`、`irq_status == 1`；`SHUTDOWN` 后子进程以退出码 `0` 干净退出 |

下表锁定 `Phase 2A-2` Wave 4 已落盘的 5 项视觉与混合精度白盒自动化单测映射（与 `verif/pv_model/test_pv_model.py` `TestPvModel` 及 `--check-tc-tables` 门禁保持 1:1 双向锁定）：

**表 B-2：`Phase 2A-2` `PVModel` 新增 5 项视觉与混合精度白盒测试用例映射表（`verif/pv_model/test_pv_model.py` · `TestPvModel`）**

| 用例编号 | 精确测试函数名（`TestPvModel`） | 关键激励构造 | 量化通过判据 |
| :--- | :--- | :--- | :--- |
| **`PV-V01`** | `test_pv_v01_tma_load_im2col_layouts_pad_and_faults` | 1. 构造 `fmap_ext_off32 != 0` 与跨 `out_w` 无除法换行<br>2. 对照 `out_layout = 0 / 1` 与 `pad_val = act_zp` vs. `q_min` | 越界抽头零 AXI 读且填充精确；两布局全字节与尾填 `0-ULP`；非法参数与 `OOB` 零脏写拦截 |
| **`PV-V02`** | `test_pv_v02_tma_resize_q16_interp_overlap_and_oob` | 1. 覆盖 `scale = 2.0 / 3.0 / (e=0, m=257)` 精确整数除法<br>2. 对比 `Nearest` 与 `Bilinear (asymmetric / half_pixel / align_corners)`<br>3. 注入 L1 `src/dst` 重叠、非法 `scale` 与 17-bit OOB | `step_q16` 逐比特等于向上取整闭式；`Bilinear RNE` `0-ULP`；重叠报 `IRQ_ILLEGAL_INSN`，越界报 `IRQ_L1_OOB` |
| **`PV-V03`** | `test_pv_v03_lut_sram_and_vec_sfu_dynamic_reload` | 1. `TMA_LOAD_2D` 写 `0xE000..0xE07F` 全 8 Bank 及越过 `0xE07F` OOB<br>2. `VEC_SFU (INT8 / UINT8, id=8..15)` 全 256 码字零加法查表<br>3. 覆写同 Bank 后重调 `VEC_SFU` 验证新表即刻生效 | 全部 256 码字与原始位模式下标 `0-ULP`；重载后即刻输出新表且不污染异 Bank；越界 `0xE080` 报 `IRQ_L1_OOB` |
| **`PV-V04`** | `test_pv_v04_vec_uint8_fma_int64_and_cast_5x5` | 1. `VEC_ADD/SUB/MUL/MAX` 覆盖 `UINT8 (0x1)` 16-bit 算术、`[0, 255]` 饱和、`VEC_SUB` 下溢饱和 `0`、`VEC_MAX(0xFF, 0x01) = 255` 及标量零扩展<br>2. `VEC_FMA` 注入 `INT32` 极值防中间溢出与 `sat_en = 1 / 0`<br>3. `VEC_CAST` 全 25 组合 + `±65520 / NaN / ±Inf / Subnormal` + 1-Lane 标量 `FP16` | `UINT8` 全算子与 `INT64` 融合无溢出 `0-ULP`；标量 `UINT8 / FP16` 高位精确零扩展；非法步长与 `row_bcast` 拦截 |
| **`PV-V05`** | `test_pv_v05_ppu_uint8_fp16_and_cap_im2col` | 1. `scale_is_fp16 == 0` 下覆盖 `out_dtype ∈ {INT8, UINT8} × res_dtype ∈ {INT8, UINT8}` 全 4 组合（含 `out_dtype = INT8 + res_dtype = UINT8`）与 Option A 级序<br>2. `FP16 (0x8)` 测 `int33_to_fp32_rne`、`Subnormal / 0x0400 / 65520 / NaN→0x7E00` 及 `0x4 (Q15)` 拒斥<br>3. 核验 `CSU_CAP_MASK_LO == 32'h0000_0021` | Stage 5 残差严格按 `res_dtype` 执行 `sext64 / zext64`（零 256 ULP 分歧）；`FP16` 全边界 `0-ULP`；`scale_is_fp16` 绑定违例与 `0x4` 均报 `IRQ_ILLEGAL_INSN`；`cap_mask == 0x21` |

---

## 附录 C：演进与当前态差异、残余局限、爆炸半径与新旧节号映射表

本附录集中收录治理编号（`SW-ECO-01..03`）、分迭代能力演进（`Iter-1` / `Wave 4` / `Iter-2A` / `Iter-2B` / `Iter-3B`）、设计边界与残余局限、硬件/ISA 变更爆炸半径、Wave 4 同步清单以及本次重排的新旧节号映射表。

### C.1 基线实现态 vs. 目标态与跨迭代演进矩阵

表 C-1 对照记录了功能黄金模型在 `Iter-1` 代码基线、`Wave 4` 单向核验目标态以及后续 `Iter-2A / 2B / 3B` 演进阶段的能力边界，用于隔离正文设计与阶段治理元数据。每一行按指令门控、事件计分板、地址生成乒乓与行尾零点填充四个维度标清当前落地状态与后续增量计划，例如 `SW-ECO-02` 的纯异或输出语义已在基线天然支持跨组乒乓，Wave 4 仅需在单测中补齐 6 组跨组与 `0xFFFF` 高址防回绕回归断言。

**表 C-1：`PV Model` 分阶段能力演进矩阵（`Iter-1` 基线 vs. `Wave 4` 目标态及后续演进）**

| 演进维度 | 当前基线实现态（`Iter-1`） | `Wave 4` 目标态（单向核验同步） | `Iter-2A / 2B / 3B` 增量演进 |
| :--- | :--- | :--- | :--- |
| **指令白名单与能力门控** | `iter1_p1_profile=True` 锁定 `19` 条活性 P1 指令与 `CAP_INT8 (0x1)`；硬拦截未激活指令 | `phase2a2_vision_profile=True` 开放 **`24` 条**活性指令与 **`CSU_CAP_MASK_LO = 32'h0000_0021`（`CAP_INT8 \| CAP_IM2COL`）**：新增 `TMA_LOAD_IM2COL`、`TMA_RESIZE`、`VEC_FMA`、`VEC_CAST`、`VEC_SFU (INT8/UINT8 LUT 8..15)`、`4 KB LUT_SRAM (0xE000..0xE07F)` 及 `PPU_STORE (UINT8=0x1 / FP16=0x8)` | `Iter-2B` 开放全 35 条 Gen-1 指令（`CAP_FP16 / W4A8 / gemv_fold=1 / BF16 / FP32 / ACC_RESCALE / CFG_SET / TMA_KV_APPEND / TRANSPOSE / VEC_REDUCE / 浮点 SFU / QUANT / PERM / CMP / SEL`）；`Iter-3B` 开放 39 条全量含 4 核 `PVCluster`、`2 MB Shared L2`、`bcast` 多播与 `BARRIER` |
| **事件记分板（`SW-ECO-01`）** | 已原生实现全 16 槽对称无标签 `EVT[0..15]` 与满 15 溢出拦截 | 保持零变更，与编译器新着色器联调校验 | `Iter-3B` 在核外层增补跨核 `BARRIER` 屏障状态 |
| **跨 BG `@AGU` 乒乓（`SW-ECO-02`）** | 硬件语义已采用纯输出端 `XOR`，天然支持单比特与多比特掩码 | 在白盒单测补充跨 BG 6 组异岛乒乓与 `0xFFFF` 17-bit 防回绕回归用例 | `Gen-2 (512 KB L1)` 按 `l1_kb` 自动缩放至 `16,384` 行 |
| **行尾激活零点（`SW-ECO-03`）** | 已支持 `CSR_TMA_LD_SHAPE.pad_val[7:0]` 尾块填充与 `zero_pad_en=0` 原值保留 | 配合编译器端 `act_zp` 分离传播完成全链路非对称 INT8 回归校验 | `Iter-2A` 扩展至 `TMA_LOAD_IM2COL` 四向边缘 `act_zp` 自动填充 |

### C.2 设计边界、残余局限与性能加速反转阈值

表 C-2 透明披露本模块当前的功能边界、已知吞吐局限以及对应的可量化应对策略，避免跨栈使用者对纯功能模型的适用范围产生隐性误解。例如，面对超过 `10^9` 次乘加的 3B 大模型全 36 层功能回归，一旦纯 Python 单次执行耗时突破 `30 s` 阈值，即可在不改动五管道状态机与 IPC 帧协议的前提下将内层数值计算核下沉为无依赖 C/C++ 共享库。

**表 C-2：`PV Model` 设计边界、残余局限与应对策略表**

| 边界 / 局限项 | 当前精确约束与影响 | 演进应对与反转条件 |
| :--- | :--- | :--- |
| **非周期模型定位** | `PvRunResult.total_cycles / pipe_busy` 仅为轻量指令数占位，不反映 L1 Bank 冲突、AXI4 拆分或微架构流水拍数 | 任何周期评估与有效算力分析一律使用物理隔离的 [`1.4 CA Model`](../ca_model/p1_ca_model_lld.md) |
| **超大整网纯 Python 吞吐上限** | 单次 `< 10^7` MAC 推理约 `3 ms`；面对 `> 10^9` MAC 的 3B LLM 全 36 层长上下文推理，纯 Python 逐元素循环耗时显著增长 | 一旦单次 CI 回归推理突破 **`> 30 s`** 反转阈值，保持 5 管道状态机与 `pv_worker.py` IPC 协议不变，仅将 `MXU / PPU / VEC` 内层数值热核替换为零依赖 C/C++ 共享库 |
| **单核优先于 4 核集群共享视图** | 当前默认单核实例（`core_mask == 0x1`），`L2_WIN (0xD000..0xDFFF)` 视为未实现越界区 | `Iter-3B` 扩展 4 核 `PVCluster`、2 MB Shared L2 一致性视图与 `BARRIER` |
| **不替代独立高精度数学参考** | 功能模型锁死 `PV == RTL == KV260` 逐比特一致，但若 ISA 理解偏差需第三方交叉证伪 | 由 `4.2` 算子 QA 独立维护 `FP64 / Fraction` 精确有理数参考完成双向证伪 |

### C.3 硬件与 ISA 变更耦合级别与爆炸半径

表 C-3 按 `L0 / L1 / L2` 三档耦合级别量化上游硬件微架构与指令集变更向 `verif/pv_model/` 传导的改动范围、估工与必跑门禁。由于功能模型与物理折叠度及微架构时序完全解耦，修改 `PHYS_K0`、主频或流水级数属于 `L0` 零代码改动，而变更后处理舍入序或 `pv_worker.py` 帧格式则属于 `L2` 跨栈高耦合变更，必须先经契约变更流程重冻再联动全仓回归。

**表 C-3：上游硬件与 ISA 变更对 `PV Model` 的耦合级别与爆炸半径表**

| 上游变更类别 | 耦合级别 | 受影响 `verif/pv_model/` 范围 | 改造成本与必跑门禁 |
| :--- | :---: | :--- | :--- |
| 物理折叠度 `PHYS_K0 ∈ {8, 4, 2}`、主频、AXI 位宽、流水深度或 `IBUF_A` 改型 | `L0 · 零改动` | 无（0 文件） | `0` 人日：功能语义与物理折叠/微架构时序完全解耦 |
| 片上 `l1_kb`（256→512 KB）或 SKU 身份证常量扩展 | `L0 · 参数派生` | 无引擎代码改动，由 `PvConfig` 与 SSOT 自动派生 | `~0.2` 天：补跑 `TC-PV-01` 与越界上界断言 |
| 新增阶段指令或新数据类型（`IM2COL`、`W4A8`、`FP16/BF16`、`SFU/LUT`） | `L1 · 增量扩展` | 译码白名单、对应管道执行函数与 `test_pv_model.py` | `1–3` 天：经 `1.2 + 4.2` 联合只读检视 + `TC-PV` 扩展 |
| 修改 `PPU` 舍入/计算序、异常中断位、`@AGU` 语义或 `pv_worker.py` 帧布局 | `L2 · 跨栈高耦合` | 核心状态机、`pv_worker.py` 与 `3.3 npu_pv_ipc.h` 联锁同步 | `2–5` 天：须先走 `[CONTRACT-ECO]` 重冻，全仓 `run_all_tests.py` + `4.1–4.4` 联动复验 |

### C.4 Wave 4 代码与单测单向同步清单

表 C-4 列出本详设重排冻结后驱动 Wave 4 代码与单元测试单向核验的具体目标文件与待同步条目，严格贯彻“设计文档为因、代码为果”的交付纪律。该清单聚焦源码文件头章节号追溯刷新与新增边界白盒断言两类工作，例如核对 `verif/pv_model/test_pv_model.py` 在保持原有 8 项单测零退化的同时补齐 `0xFFFF` 高址越界与跨组 6 对乒乓验证。

**表 C-4：Wave 4 代码与单测单向同步清单（由本详设驱动）**

| 目标文件 | 待单向同步项 | 对应章节 |
| :--- | :--- | :--- |
| `verif/pv_model/{npu_pv_model,pv_worker,test_pv_model}.py` | 1. 核验源码文件头 `# Sections:` 与新节号对齐，落实 `CSU_CAP_MASK_LO = 32'h0000_0021` 与 `phase2a2_vision_profile`<br>2. 实现 `TMA_LOAD_IM2COL`、`TMA_RESIZE`（`Q16.16` 整数除法、插值与重叠检测）、`4 KB LUT_SRAM` 与 `VEC_SFU (INT8/UINT8)`、`VEC_FMA`、`VEC_CAST` 及 `PPU_STORE (UINT8 / FP16=0x8)` 逐 bit 语义 | 第 3–6 章、附录 A / C.5 |
| `verif/pv_model/test_pv_model.py` | 1. 保持既有 `TC-PV-01..08` 全绿零退化<br>2. 增补表 B-2 规划的 `PV-V01..V05` 视觉与混合精度白盒单测，以及跨 BG 6 组 `pp_xor` 与 `0xFFFF` 高址越界断言 | 第 3.2.2 / 4.2.5–4.2.8 节、附录 B |

### C.5 新旧节号映射与外部待同步项清单

本次可读性重构按“一页摘要 → 目标 → 总体分析 → 四大子模块递归 → 总结 → 附录 A/B/C”重排了章节，并将原开篇契约速查卡与 `TC-PV-01..08` 下沉至附录 A 与附录 B。表 C-5 锁定基线 `4d77e2a` 到本稿的全部新旧节号映射，供 Wave 4 `--doc-impact` 刷新源码头注释与跨文档引用。

**表 C-5：新旧节号映射与 `--doc-impact` 外部待同步项清单（基线 `4d77e2a` → 本次重排稿）**

| 外部文件 / 位置 | 原引用（基线 `4d77e2a`） | 重排后对应新位置 | 同步状态 / 责任席位 |
| :--- | :--- | :--- | :---: |
| 本文件原 `表 0-1`（模块契约速查卡） | 文首 `表 0-1` | 附录 A **`表 A-1`** | 已迁入本稿 |
| 本文件原 `表 0-2`（术语导引） | 文首 `表 0-2` | 第 `1.3` 节 **`表 1-2`** | 已迁入本稿 |
| 本文件原 `§1.1`（定位、硬约束、I/O 与 Non-Goals） | `§1.1` | 第 `1.1–1.2` 节与第 `2.2` 节 | `4.1`（Wave 4 同步源码头） |
| 本文件原 `§1.2`（业界路线对比与反转条件） | `§1.2` / `表 1-1` | 第 `2.1` 节 / **`表 2-1`** | `4.1`（Wave 4 同步源码头） |
| 本文件原 `§1.3`（全景图与数据结构表 `表 1-2`） | `§1.3` / `图 1-1` / `表 1-2` | 第 `2.3` 节 **`图 2-1`** 与附录 A **`表 A-2`** | `4.1`（Wave 4 同步源码头） |
| 本文件原 `§2.1–§2.3`（快照、异步主循环、译码门控 `表 2-1`） | `§2.1–§2.3` / `图 2-1` / `表 2-1` | 第 `3` 章（`§3.1–§3.4`、`图 3-1`）与附录 A **`表 A-3`** | `4.1`（Wave 4 同步源码头） |
| 本文件原 `§3.1–§3.3`（片上护栏、`TMA/MXU/PPU/VEC` 契约） | `§3.1–§3.3` | 第 `4` 章（`§4.1–§4.4`） | `4.1`（Wave 4 同步源码头） |
| 本文件原 `§4.1–§4.2`（6/6 异常双终态 `表 4-1` 与端到端走查） | `§4.1–§4.2` / `表 4-1` / `图 4-1` | 第 `5` 章（`§5.1–§5.4`、`表 5-1`、`图 5-1`）及第 `3.3 / 4.3` 节 | `4.1`（Wave 4 同步源码头） |
| 本文件原 `§5.1–§5.3`（`pv_worker.py` 帧协议 `表 5-1` 与 CLI 排障 `表 5-2`） | `§5.1–§5.3` / `图 5-1` / `表 5-1 / 5-2` | 第 `6` 章（`§6.1–§6.4`、`图 6-1`、`表 6-1`）与附录 A **`表 A-4`** | `4.1`（Wave 4 同步源码头） |
| 本文件原 `§6.1–§6.2`（`TC-PV-01..08` `表 6-1` 与演进路线） | `§6.1–§6.2` / `表 6-1` | 第 `7.1` 节、附录 B **`表 B-1`** 与附录 C **`C.1–C.2`** | `4.1`（Wave 4 同步源码头） |
| `docs/test_design_master.md:243` | `表 6-1` 与 `#61-核心验证不变量与-tc-pv-0108-白盒用例映射表` | **`附录 B 表 B-1`**（文件级链接） | 已由 `4.1` 在本批次同步 |
| `verif/docs/4.1_hw_dv_lld.md:135` | `p1_pv_model_lld.md §1.3`（旧中文锚点） | **`附录 A 表 A-2`**（文件级链接） | 已由 `4.1` 在本批次同步 |
| `verif/docs/4.1_hw_dv_lld.md:531` | `p1_pv_model_lld.md §6.1`（旧中文锚点） | **`附录 B 表 B-1`**（文件级链接） | 已由 `4.1` 在本批次同步 |
