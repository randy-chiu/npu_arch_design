# NPU ISA v1.0 规范说明书 / Edge-AI NPU 64-bit ISA v1.0 Specification

[TOC]

Status: **v1.0 Freeze Candidate（`1.2` 芯片微架构架构师核心交付物 · 经独立对抗评审重构 · RTL 译码 & `npu_isa_v1.jsonc` 唯一规格真源）**
Companion Docs: [1. 架构设计](../../docs/architecture_rationale_4t_20t.md) · [2. 芯片设计](../../docs/chip_design_master.md) · [3. 软件设计](../../docs/software_design_master.md) · [4. 测试设计](../../docs/test_design_master.md) · [项目管理](../../docs/project_plan.md)

---

> **关联维度一文档**：顶层架构概览见 [架构总览 §3.2](../../docs/architecture_rationale_4t_20t.md#32-64-bit-isa-v10-概览) · 核内执行单元详设见 [微架构详设](../../docs/microarchitecture_core_detail.md) · 参数化规格见 [1.2 芯片参数化规格](../../docs/chip_parameterized_spec.md)

## 1. 架构定位与分阶段路线

### 1.1 架构定位与全局不变量

`NPU ISA v1.0` 是一套面向**端侧 AI 推理（CNN / ViT & Diffusion / 3B–10B LLM / Audio / MoE 演进）**的 **64-bit 定长指令集**，支持 **Gen-1（4T 单 NPU Core）→ Gen-2（20T 4× NPU Core + Shared L2）→ Gen-3** 的跨代二进制前向兼容。全指令集共 **39 条正交指令**（35 条 Gen-1 Core + 1 条多核屏障 + 3 条 `CAP_MASK` 可选扩展），配套 **6-bit 分组编址的 64 槽 48-bit 核内控制寄存器（已定义 32 槽 + 预留 32 槽）**，遵循以下硬件不变量：

- **统一命名与业界对齐**：片上/片外数据搬运引擎统一命名 **`TMA`**（Tensor Memory Access，张量访存搬运引擎）；全片控制前端 **`Global CSU`**（1×）；可复制计算核 **`NPU Core`**（无核内 SU 标量微核）。全部指令助记符按管道前缀对齐业界通用习惯（`TMA_*`、`MXU_GEMM`、`PPU_STORE`、`ACC_RESCALE`、`VEC_*`、`CFG_SETI/CFG_SET`、`MOVI`、`HALT`、`BARRIER`）。
- **四层寄存器与配置解耦**：张量在片上 `L1`/`ACC`，通用标量在 **`S0..S255`**，循环自动寻址在 **`@AGU0..7`**，高维几何/步长/量化参数在 **6-bit 分组 Shadow CSR**，通过 **`CFG_SETI` / `CFG_SET`** 写入并在发射拍按值快照入管道 FIFO；未来新增硬件参数仅需在预留槽位分配新 `CSR_ID`，**无需修改 ISA Opcode**。
- **硬件中断边界清晰**：一切异常/错误中断（非法指令、L1 越界、AXI 总线错、事件溢出、循环栈错、看门狗超时）及任务完成中断电平，**均由 `Global CSU` 硬件中断控制器自动拉高与屏蔽**。指令流仅通过 **`HALT`** 标记程序边界并排空流水线；硬件异常触发后必须先排空在途 AXI burst 再置位异常中断。
- **定长单拍译码**：所有指令严格 64-bit 对齐，高 10 位 `{CLASS[63:60], OPCODE[59:54]}` 位置固定；所有标注 `rsvd(0)` 的保留位必须为 `0`，译码器遇到未定义操作码、非零保留位、未定义 `CSR_ID` 或当前 SKU 未实现的 `CAP_MASK` 特性时**严禁静默 NOP**，必须触发精确异常 `IRQ_ILLEGAL_INSN`。

### 1.2 三阶段增量实现路线

| 开发阶段 | 覆盖指令数 | 核心交付里程碑 |
| :--- | :---: | :--- |
| **`P1`（Phase 1 — MVP 闭环）** | **23 条** *(Iter-1 硬件活性白名单 19 条)* | 跑通核心计算闭环（W4A8/INT8 `MXU_GEMM`、M=1 GEMV、RMSNorm、Softmax、SiLU/GELU、4 级双缓冲 `@AGU` 循环与 5 管道同步），最快打通 RTL + PV/CA 模拟器 + 编译器全链路 |
| **`P2`（Phase 2 — Gen-1 4T 完整版）** | **+12 条（累计 35 条）** | 补齐动态 `CFG_SET`、FlashAttention `ACC_RESCALE`、动态 `TMA_KV_APPEND`、双模式 RoPE、CNN 随路 `TMA_LOAD_IM2COL`、`TMA_RESIZE`、`TMA_TRANSPOSE`、动态量化与 `V_MASK` 无分支选择，100% 覆盖 Vision + 3B LLM + Audio |
| **`P3`（Phase 3 — Gen-2 20T & `CAP_MASK` 扩展）** | **+4 条（全量 39 条）** | 激活 4 核 `BARRIER` 及按需开启 `CAP_MASK` 扩展（`CSR_KV_PAGE` Paged KV、`TMA_GATHER/SCATTER`、`VEC_TOPK`、FP8、2:4 稀疏），Gen-1 二进制无需重编原生运行 |

> **口径澄清：`P1` 架构分期总集（23 条） vs. 增量硬件活性白名单**：
> - **`P1` 架构分期总集（23 条）** 指本 ISA 规范第四章总表中归属 `P1 / Core` 类别的全部 23 条基础指令。
> - **`Iter-1` 硬件活性白名单（19 条）** 指首个全栈闭环迭代（RTL + `PV/CA` + 编译器 + KV260）实际实现并由硬件译码器放行的 19 条指令（完整位域与硬校验表见 [`rtl/docs/p1_mas_pinlist.md`](../../rtl/docs/p1_mas_pinlist.md#21-iter-1-指令集位域与保留位检查) 表 2-2）。
> - **`Phase 2A-2`（方案 A，视觉 CNN 全通路，累计活性 24 条）**：严格保持 39 条冻结 `ISA v1.0` 编码不变（不新增第 40 条指令），增量激活 **5 条指令**（`TMA_LOAD_IM2COL`、`TMA_RESIZE`、`VEC_FMA`、`VEC_CAST`、`VEC_SFU` 的 `INT8 / UINT8` 256-entry 直接查表模式）及 `PPU_STORE` 的 `UINT8 (0x1)` / `FP16 (0x8)` 出站路径，并置位能力位 `CAP_IM2COL`（bit 5）；其余指令（`VEC_REDUCE`、`VEC_SFU` 浮点分段多项式模式、`ACC_RESCALE`、`TMA_KV_APPEND`、`TMA_TRANSPOSE`、`VEC_MIN/ABS/CMP/SEL/QUANT/PERM`、`CFG_SET`）仍触发 `IRQ_ILLEGAL_INSN`，按计划在 **`Iter-2B`** 增量激活。

---

## 2. 寄存器架构与编程模型

### 2.1 标量与 CSR 分层设计动机

CPU 指令处理的是 **0D 标量**，`ADD r1, r2, r3` 仅需 `3×5 = 15 bit` 操作数；而 NPU 单条指令驱动的是 **2D/3D/4D 张量搬运或矩阵乘累加**，携带的是一整套张量描述符：
- **2D 搬运**：48b DDR 基址 + 16b L1 地址 + 32b 外部步长 + 16b L1 步长 + 16b 行数 + 16b 列宽 + 16b 填充/属性 ≈ **160 bit**；
- **卷积 Im2Col**：`H/W/C` + `Kh/Kw/Sh/Sw/Dh/Dw` + 四向 Padding + 输出块尺寸 + 填充值 ≈ **200–250 bit**；
- **矩阵乘与融合写回**：A/B/ACC 地址 + `M/N/K` + 量化 `scale/zp/clamp` + 激活/残差模式 ≈ **190 bit**。

单条 64-bit 定长指令绝不可能塞下 200 bit 描述符。在无核内标量微核（No-SU）的端侧架构下，我们利用算子循环的时间局部性（层内基址、步长、卷积核、量化参数在数百次 Tile 迭代内不变），构建面向软件工程师极其直观的**四层寄存器与存储编程模型**：

| 架构层级 | 软件可见硬件实体 | 汇编逻辑名（底层地址） | 类比 CPU 概念 | 核心职责与设计动机 |
| :--- | :--- | :--- | :--- | :--- |
| **L1：张量与查表数据层** | `L1` + `ACC` + `LUT_SRAM` | `0x0000–0xCFFF` / `0xE000–0xEEFF`（32B/Line） | 超大向量/矩阵数据寄存器 + 自定义函数表 | 承载几十至几百 KB 张量 Tile、矩阵乘双 Bank 累加结果，以及给 `VEC_SFU` 查表的自定义激活函数表 |
| **L2：通用标量层** | **Scalar GPR**（`sreg`） | **`S0..S255`**（`0xF000–0xF0FF`） | **通用标量寄存器（GPR）** | **本架构的通用寄存器**。存常量、动态 `seq_len`、循环次数、`VEC_REDUCE` 标量结果与动态 `scale`；标量算术直接复用 Vector 1-lane 模式，省去独立 SU 核 |
| **L3：地址生成层** | 地址生成器（AGU） | **`@AGU0..7`**（`0xEF00–0xEF07`） | 自动步进指针寄存器 | 硬件接管循环内 `addr += stride` 与双缓冲 Ping/Pong 翻转，消除循环内指针维护指令 |
| **L4：流水线配置层** | **Pipeline CSR**（Shadow CFG） | **`CSR_*`**（6-bit 分组 `0x00–0x3F`） | 算子描述符 / 控制状态寄存器 | 存放层内低频不变的高维张量参数；前端总计仅 ~1.5 Kbit FF（<0.2% 核面积），**Issue 级按值快照入管道 FIFO**，软件按顺序写配置零 WAR 冒险 |

> **两个关键硬件边界说明（为什么软件能看到 `LUT_SRAM`，却看不到 `IBUF_A / IBUF_B`？）**
> 1. **`IBUF_A / IBUF_B` 去哪了？**：架构设计中为矩阵乘服务的 **`IBUF_A / IBUF_B`（各 2–4 KB）** 是夹在 `L1` 与 `MXU` 脉动阵列之间的**硬件透明微架构缓冲 FIFO**——硬件在执行 `MXU_GEMM` 时自动从 `L1` 读数喂进 `IBUF_A/B`，并在里面自动完成 16 拍错拍对齐和 W4→INT8 随路解包。它们**不对软件暴露地址、也不占用 ISA 16-bit 地址空间**，软件和编译器只需把输入 Tile 放进 `L1` 即可，所以张量数据层里不会列出 `IBUF_A/B`。
> 2. **`LUT_SRAM` 是干啥用的？**：它是核内专供 `VEC_SFU` 使用的 **8 组可编程自定义非线性激活查找表**（Gen-1 物理容量 `4 KB` = `8 Banks × 16 Lines × 32 B`，地址 `0xE000–0xE07F`），分阶段双模式零返工复用：① **`Phase 2A-2`（`INT8 / UINT8` 直接查表模式）** 消费每个 Bank 前 8 条 Line（`256 B`），按 8-bit 原始位模式 `0..255` 精确直查离线预编译激活表（`0-ULP` 覆盖 `SiLU / HardSwish / GELU / Sigmoid`）；② **`Iter-2B`（`FP16 / BF16` 二次多项式模式）** 消费同 Bank 全部 16 条 Line（`512 B` = `64 × 8 B` 二次多项式系数），并与 8 组硬件固化超越函数协同。软件均通过 `TMA_LOAD_2D` 预载至 `0xE000–0xE07F` 并经 `SET_EVENT / WAIT_EVENT(VEC)` 同步后由 `VEC_SFU`（`sfu_func_id = 8..15`）只读查表。
> 3. **专用谓词寄存器 `V_MASK`**：Vector 管道独立配备 1 个布尔掩码寄存器 **`V_MASK`**（类比 AVX-512 `k` 寄存器），**严格限定仅由 `VEC_CMP` 写、仅由 `VEC_SEL` 读**，其余 `VEC_*` 指令不受 `V_MASK` 影响，彻底消除隐式状态污染。

### 2.2 统一 16-bit 片上地址空间

本架构将片上 `L1`、`ACC` 双体累加器、`LUT_SRAM`、`@AGU0..7` 硬件指针别名与 `S0..S255` 通用标量寄存器统一编入同一张 16-bit 片上地址表，使所有搬运与计算指令共享一致的 `3×16b` 操作数编码并让向量单元在访问 `0xF000–0xF0FF` 时自动退化为单通道标量运算。硬件地址译码器对所有未实现区间与超出当前 SKU 物理容量的访问执行严格越界拦截（立即触发 `IRQ_L1_OOB` 或 `IRQ_ILLEGAL_INSN`，严禁静默地址回绕），各区间精确边界如下表所示：

| 地址区间 (`16-bit` 架构窗口) | 逻辑别名 | 寻址粒度 | Gen-1 (4T) 物理有效区间 | 物理映射与越界保护行为 |
| :--- | :--- | :---: | :--- | :--- |
| `0x0000 – 0xBFFF` | `L1` | **32B / Line** | 默认 **`256 KB`**（`0x0000–0x1FFF`；可配 `512 KB` 至 `0x3FFF`） | **统一多 Bank `L1`（架构窗口上限 1.5 MB）**；访问超出当前 SKU 物理容量立即触发 `IRQ_L1_OOB`（严禁静默回绕） |
| `0xC000 – 0xC7FF` | `ACC_BANK0` | **32B / Line** | `16 KB`（`0xC000–0xC1FF`） | **`ACC Bank 0`（架构窗口上限 64 KB）**；仅 `MXU` 写、`PPU` 读写；超出物理区间触发 `IRQ_L1_OOB` |
| `0xC800 – 0xCFFF` | `ACC_BANK1` | **32B / Line** | `16 KB`（`0xC800–0xC9FF`） | **`ACC Bank 1`（架构窗口上限 64 KB）**；与 Bank 0 乒乓切换恒为 `XOR 0x0800`；超出物理区间触发 `IRQ_L1_OOB` |
| `0xD000 – 0xDFFF` | `L2_WIN` | **32B / Line** | **Gen-1 未实现** | 预留给 Gen-2/3 Shared-L2 直映窗口；Gen-1 访问此区间触发 `IRQ_L1_OOB` |
| `0xE000 – 0xEEFF` | `LUT_SRAM` | **32B / Line** | `4 KB`（`0xE000–0xE07F`，8 Banks × 16 Lines = `8 × 512 B`） | **自定义激活查找表 SRAM（8 组自定义表）**：`Phase 2A-2` `INT8/UINT8` 直查用每体前 8 Line（`256 B`），`Iter-2B` `FP16/BF16` PWL 用每体全 16 Line（`512 B`）；仅 `TMA_LOAD_2D` 写、`VEC_SFU` 只读（需 `SET/WAIT_EVENT` 同步）；超出 `0xE07F` 或非法管道访问触发 `IRQ_L1_OOB` |
| `0xEF00 – 0xEF07` | **`@AGU0..@AGU7`** | **硬件别名** | 8 槽全部实现 | Issue 级检测到 `addr[15:3] == 13'h1DE0` 时，单拍透明替换为 `AGU[addr[2:0]].eff_addr` |
| `0xF000 – 0xFFFF` | **`S0..S4095`** | **4B (32-bit)** | `256` 槽（`0xF000–0xF0FF`，即 `S0..S255`） | **通用标量寄存器**；只读硬连线：`S0=ZERO`, `S1=CORE_ID`, `S2=NUM_CORES`, `S3=CYCLE_LO`；访问 `>0xF0FF` 触发 `IRQ_ILLEGAL_INSN` |

### 2.3 Global CSU 寄存器与 MMIO 控制

> Host CPU 驱动通过 AXI-Lite MMIO 读写 `Global CSU` 寄存器，完成 **① 开机识别芯片规格 → ② 填好本次推理的 DDR 指针和指令流地址 → ③ 按门铃启动计算 → ④ 等中断或查状态/看性能计数 → ⑤ 异常时软复位** 这五个动作。

| MMIO 偏移 | 寄存器名 | 读写 | 它是干啥用的（通俗说明） | 关键字段与交互时机 |
| :---: | :--- | :---: | :--- | :--- |
| **① 开机识别芯片规格（驱动初始化时只读一次）** | | | | |
| `0x0000` | `CSU_ISA_VER` | RO | **查芯片身份证**：看这块芯片支持哪一版 ISA 和硅片修订号 | `[31:24] FAMILY=0x01`, `[23:16] MAJOR=0x01`, `[15:8] MINOR=0x00`, `[7:0] SILICON_REV` |
| `0x0004` | `CSU_CAP_MASK_LO` | RO | **查硬件能力开关（低 32 位）**：告诉驱动这块片子有没有焊 W4A8、FP16、Im2Col、多核、KV 追加等能力 | `[0] INT8`, `[1] FP16`（`Iter-2B` 全链路 FP16 计算）, `[2] BF16`, `[3] FP8`, `[4] W4A8`, **`[5] IM2COL`（`Phase 2A-2` 视觉 CNN 全通路：`TMA_LOAD_IM2COL / TMA_RESIZE / VEC_FMA / VEC_CAST / VEC_SFU INT8-UINT8 LUT / PPU_STORE UINT8 & FP16` 出站）**, `[6] GATHER_SCATTER`, `[7] SPARSE_2_4`, `[8] MULTI_CORE`, `[9] SHARED_L2`, `[10] KV_APPEND`, `[11] PAGED_KV`, `[12] TOPK`, `[13] FP32_VEC` |
| `0x0008` | `CSU_CAP_MASK_HI` | RO | **查硬件能力开关（高 32 位）**：预留给未来新特性和定制扩展 | `[63:32] FUTURE_AND_VENDOR_EXT` |
| `0x000C` | `CSU_SKU_GEOM` | RO | **查片上资源有多大**：看有几个 NPU Core、L1/L2 各多大、MXU 阵列规格是什么（统一驱动据此适配 4T/20T/KV260） | `[31:28] NUM_CORES`, `[27:20] L1_64KB_UNITS`, `[19:12] L2_256KB_UNITS`, `[11:0] MXU_M0N0K0_CODE` |
| **② 中断控制与故障软复位** | | | | |
| `0x0010` | `CSU_IRQ_STATUS` | RW1C | **看芯片报了什么喜或什么错**：算完正常停机，或者遇到非法指令/L1 越界/总线错/超时都会在这里亮灯（驱动写 1 清灯） | `[0] ALL_DONE`、`[1] ILLEGAL_INSN`、`[2] L1_OOB`、`[3] AXI_BUS_ERR`、`[4] EVENT_OVF`、`[5] LOOP_STACK_ERR`、`[6] WDT_TIMEOUT`（即使屏蔽中断仍正常锁存，方便轮询） |
| `0x0014` | `CSU_IRQ_ENABLE` | RW | **中断总开关**：决定上面哪些灯亮的时候真的拉高物理中断引脚叫醒 Host CPU | 物理中断 `irq_out = |(CSU_IRQ_STATUS & CSU_IRQ_ENABLE)` |
| `0x0018` | `CSU_SOFT_RESET` | WO | **一键软复位**：某个核跑飞或任务超时后，驱动写此寄存器把全片或指定核复位回干净状态 | `[31] GLOBAL_RST`、`[3:0] CORE_RST_MASK`（硬件自动排空在途 AXI 后清零对应核状态） |
| `0x001C` | `CSU_CORE_HALT_MASK` | RO | **看哪些核已经干完活停机了**：每个 bit 对应一个 NPU Core | `[N-1:0]`；全部已派发核都跑完 `HALT` 且排空后，硬件自动点亮 `ALL_DONE` |
| **③ 给每个核派发指令流与查运行状态（第 `i` 个核基址 `0x0040 + 0x20*i`）** | | | | |
| `+0x00/+0x04` | `CSU_CMD_BASE_LO/HI[i]` | RW | **告诉第 `i` 个核去哪取指令**：填入本次推理 `.npub` 指令流在 DDR 里的 48-bit 起始物理地址 | `LO[31:0]` + `HI[15:0]` 拼成 48-bit 地址（64B 对齐）；按门铃前由 Runtime 写好 |
| `+0x08` | `CSU_CMD_LEN[i]` | RW | **告诉第 `i` 个核指令流有多长**：防止取指跑飞越界 | `[31:0]` 指令流字节长度（8B 整数倍） |
| `+0x0C` | `CSU_CORE_DOORBELL[i]` | WO | **发车门铃**：驱动往这里写 `1`，第 `i` 个核立即开始从 `CMD_BASE` 取指执行 | 写 `1` 触发硬件自动清零该核 `EVT[0..15]`、`Loop` 栈、`@AGU0..7` 与 `V_MASK` 后启动 |
| `+0x10` | `CSU_CORE_STATUS[i]` | RO | **看第 `i` 个核现在卡在哪/干到哪了**：出故障或挂死时驱动直接读这里定位出错指令 | `[31:30] STATE(0:IDLE, 1:RUN, 2:HALT, 3:FAULT)`、`[29:0] CUR_PC`（当前指令字偏移） |
| `+0x14` | `CSU_CORE_COMP_CODE[i]` | RO | **读第 `i` 个核交卷时的返回码**：由指令流末尾 `HALT` 指令带出来（多核各自独立不互相覆盖） | `[15:0] completion_code` |
| **④ 预绑定外部 DDR 基址表（映射进各核 `G0: CSR_EXT_BASE_0..7`，地址 `0x0100 + 8*k`，`k=0..7`）** | | | | |
| `+0x00/+0x04` | `CSU_EXT_BASE_LO/HI[0..7]` | RW | **填本次子图推理的 8 组 48-bit 外部基址**（硬件层面 8 槽完全等价，软件 ABI 锁定各槽确定用途，见下表）：将真实物理地址与 `.npub` 指令流解耦，让同一份编译产物每次运行都能零修改重定位 | `LO[31:0]` + `HI[15:0]` = 48-bit 外部基址；`TMA` 指令通过 3-bit `base_id` 索引并加 32-bit 相对偏移（单槽覆盖 4 GB）；**Host Runtime 独占写入，Core 指令流只读** |
| **⑤ 性能计数窗口（PMU，用于 Profiler 算耗时与瓶颈定位）** | | | | |
| `0x0180/0x0184` | `CSU_PERF_CYCLE_LO/HI` | RO | **全局秒表**：记录自最近一次按门铃以来的 64-bit 总时钟周期数 | 用于端到端延迟统计与实测 TOPS/利用率核对 |
| `0x0188+4*p` | `CSU_PERF_PIPE_BUSY[0..4]` | RO | **5 条管道忙闲账本**：分别统计 `TMA_LD / TMA_ST / MXU / PPU / VEC` 各自干活的拍数 | 直接对比计算拍数与搬运拍数，定位算子是算力受限还是带宽受限 |

**表 2-3：`CSU_EXT_BASE_LO/HI[0..7]` 全部 8 槽标准用途契约（Runtime / Compiler ABI）**

> 硬件对 8 组基址寄存器一视同仁（均按 `ext_addr = EXT_BASE[base_id] + ext_off32` 拼接）；为避免编译器、Runtime 与调试工具各自为政，v1.0 ABI 明确锁定全部 8 槽的确定用途：

| 槽位（`base_id`） | 寄存器偏移 | ABI 确定用途 | 生命周期与读写属性 | 典型存放内容 |
| :---: | :---: | :--- | :--- | :--- |
| **`0`** | `0x0100/0x0104` | **静态权重池（Weights）** | 整模型或当前子图常驻，**NPU 只读** | 模型权重、W4A8 分组 Scale/ZP、Bias |
| **`1`** | `0x0108/0x010C` | **层间激活复用池（Activation Arena）** | 子图内静态复用，**NPU 读写** | 编译器按生命周期静态分配的所有中间层 Feature Map |
| **`2`** | `0x0110/0x0114` | **KV-Cache 长期内存池** | 跨 Token 常驻，**NPU 读写** | LLM Prefill/Decode 阶段持续追加的 Key/Value Cache |
| **`3`** | `0x0118/0x011C` | **动态控制块（Runtime Control Slot）** | 每轮推理/Decode 由 Host 刷新，**64B 对齐，NPU 只读** | 动态标量（如当前 `seq_pos`、Paged KV 块表指针），确保 `.npub` 指令流只读 |
| **`4`** | `0x0120/0x0124` | **零拷贝外部输入（User Input 0）** | 每次推理绑定，**NPU 只读** | 外部输入 Tensor（如摄像头 ISP DMA-BUF、Tokenizer Embedding），免拷贝进 Arena |
| **`5`** | `0x0128/0x012C` | **零拷贝外部输出（User Output）** | 每次推理绑定，**NPU 只写** | 当前子图最终输出 Tensor（如检测框特征图、LLM Logits），免拷贝出 Arena |
| **`6`** | `0x0130/0x0134` | **静态常量表（Static Const / LUT）** | 模型常驻，**NPU 只读** | RoPE `cos/sin` 预计算表、自定义 `LUT_SRAM` 系数表、Anchor/坐标常量 |
| **`7`** | `0x0138/0x013C` | **扩展基址（Multi-Input / Gen-2 L2）** | 按需绑定，**NPU 读写** | Gen-1 多模态双输入（如 VLM 图像+文本第二输入）/ 溢出权重段；Gen-2 Shared L2 跨核共享区 |

---

## 3. 64-bit 指令编码与 CSR 映射

### 3.1 通用 64-bit 指令格栅

全指令集采用严格的 64-bit 定长对齐编码，高 10 位 `{CLASS[63:60], OPCODE[59:54]}` 在所有指令中位置固定，保证前端取指与译码单拍零气泡完成。根据操作载荷形态，64-bit 机器字仅划分为“携带 `DST/SRC0/SRC1` 三个 16-bit 片上操作数的通用执行格式”与“单拍直写完整 48-bit `IMM48` 的 `CFG_SETI` 控制寄存器立即数格式”两类正交格栅：

```text
通用执行指令格式（CLASS = 0x0, 0x1, 0x4..0x9 及 CFG_SET / MOVI）:
 63   60 59    54 53    48 47        32 31        16 15         0
+-------+--------+--------+------------+------------+------------+
| CLASS | OPCODE | FLAGS  |    DST     |    SRC0    |    SRC1    |
|  4b   |   6b   |   6b   |    16b     |    16b     |    16b     |
+-------+--------+--------+------------+------------+------------+

通用 48-bit 控制寄存器立即数写格式（CLASS = 0x2, OPCODE = 0x00: CFG_SETI）:
 63   60 59    54 53    48 47                                   0
+-------+--------+--------+--------------------------------------+
|  0x2  |  0x00  | CSR_ID |               IMM48                  |
|  4b   |   6b   |   6b   |                48b                   |
+-------+--------+--------+--------------------------------------+
```

### 3.2 CLASS 分区与 OPCODE 分段

| `CLASS[63:60]` | 助记域 | 归属执行单元 / 管道 | 说明 |
| :---: | :--- | :--- | :--- |
| `0x0` | `SYS` | Issue / Global CSU / All Pipes | 空操作、事件同步、多核屏障、程序边界停机 |
| `0x1` | `LOOP` | Core-Local Loop & 8-Slot AGU | 4 级硬件循环与 8 槽地址初值/步长/乒乓翻转配置 |
| `0x2` | `CFG` | Issue Shadow CSR & `S0..S255` | 通用 CSR 写（`CFG_SETI` / `CFG_SET`）与通用标量装载（`MOVI`） |
| `0x3` | `RESERVED` | — | 永久预留（未来标准扩展控制类） |
| `0x4` | `TMA_LD` | `pipe_id = 0` | 外部 DDR/L2 → 片上 L1/LUT 搬运、随路 Im2Col、L1 Resize（挂在 `TMA_LD` 侧与 `TMA_ST` 并发）、Gather |
| `0x5` | `TMA_ST` | `pipe_id = 1` | 片上 L1 → 外部 DDR/L2 写回、KV 追加、L1 拷贝、转置、Scatter |
| `0x6` | `MXU` | `pipe_id = 2` | 矩阵乘累加（`MXU_GEMM`：含 M=1 折叠、W4A8、FP8、2:4 稀疏） |
| `0x7` | `PPU` | `pipe_id = 3` | ACC → L1 后处理写回（`PPU_STORE`）与 ACC 原地缩放（`ACC_RESCALE`） |
| `0x8` | `VEC` | `pipe_id = 4` | 逐元素算术、比较/选择、类型转换、独立量化与通道重排（`VEC_PERM`） |
| `0x9` | `VEC_EXT` | `pipe_id = 4` | 树形归约（`VEC_REDUCE`）、流式 `VEC_TOPK`、超越函数与通用 LUT（`VEC_SFU`） |
| `0xA – 0xF` | `RESERVED` | — | 永久预留：`0xA COLLECTIVE`、`0xB SPARSE`、`0xC–0xD RSVD_STD`、`0xE VENDOR`、`0xF DEBUG/PMU` |

> **`OPCODE[59:54]` 分段规范**：`0x00–0x1F` 为 v1.0 Core 基线；`0x20–0x2F` 为 v1.x `CAP_MASK` 扩展；`0x30–0x3B` 为未来标准预留；`0x3C–0x3F` 为硅后诊断/ECO 预留。

### 3.3 全局标准枚举表

#### (1) 4-bit 数据类型 `dtype[3:0]`（`bit[3]=0` 整数/定点，`bit[3]=1` 浮点）
| 编码 | 名称 | 位宽 | 编码 | 名称 | 位宽 |
| :---: | :--- | :---: | :---: | :--- | :---: |
| `0x0` | `INT8` | 8b | `0x8` | `FP16` | 16b |
| `0x1` | `UINT8` | 8b | `0x9` | `BF16` (`EXT_BF16`) | 16b |
| `0x2` | `INT16` | 16b | `0xA` | `FP32` (`EXT_FP32_VEC`) | 32b |
| `0x3` | `INT32` | 32b | `0xB` | `FP8_E4M3` (`EXT_FP8`) | 8b |
| `0x4` | `Q15` | 16b | `0xC` | `FP8_E5M2` (`EXT_FP8`) | 8b |
| `0x5` | `INT4` (`EXT_W4A8`) | 4b | `0xD` | `RSVD_FP4`（Gen-3 预留） | 4b |
| `0x6` | `UINT4` (`EXT_W4A8`) | 4b | `0xE–0xF` | `RSVD_FP` | — |
| `0x7` | `RSVD_INT` | — | — | — | — |

#### (2) 流水线与功能子枚举
- **`pipe_id[2:0]`**：`0=TMA_LD`、`1=TMA_ST`、`2=MXU`、`3=PPU`、`4=VEC`、`5..6=Reserved`、`7=PIPE_ISSUE`（前端 Issue 级同步目标，用于动态循环或 `CFG_SET` 等待 `S0..S255` 写回）。
- **`round_mode[1:0]`**：`00=RNE`（向最近偶数舍入）、`01=RTZ`（向零截断）、`10=STOCH`（预留）、`11=INHERIT`（继承 `CSR_POSTOP`）。
- **`act_type[2:0]`**：`000=NONE`、`001=RELU`、`010=CLAMP`、`011=RELU6`、`100..111=Reserved`。
- **`cmp_op[2:0]`**：`000=EQ`、`001=NE`、`010=LT`、`011=LE`、`100=GT`、`101=GE`、`110..111=Reserved`。
- **`perm_mode[1:0]`**（`VEC_PERM`）：`00=DEINTERLEAVE`（偶/奇拆分）、`01=INTERLEAVE`（偶/奇交织）、`10=PAIR_SWAP`（相邻奇偶互换，Interleaved RoPE）、`11=GROUP_SHUFFLE`（按 `group_or_stride` 分组重排）。
- **`red_func_id[3:0]`**（`VEC_REDUCE`）：`0x0=SUM`（内部 FP32 累加）、`0x1=SQSUM`（内部 FP32 累加）、`0x2=MAX`、`0x3=MIN`、`0x4=ARGMAX`（输出 `(val, UINT16_idx)`）、`0x5=ARGMIN`、`0x6..0xF=Reserved`。
- **`sfu_func_id[3:0]`**（`VEC_SFU`）：`0x0=EXP`、`0x1=RECIP`、`0x2=RSQRT`、`0x3=LOG`、`0x4=SILU`、`0x5=GELU`、`0x6=SIGMOID`、`0x7=TANH`、`0x8..0xF=Custom LUT Bank 0..7`。

### 3.4 6-bit 分组核内 CSR 映射表

> 采用 **6-bit 分组编址**：高 3-bit **`csr_id[5:3]`** 直接标识 8 个硬件功能组（RTL 单级译码路由写使能），低 3-bit **`csr_id[2:0]`** 为组内 8 个槽位，共 64 槽（已定义 32 槽 + 预留 32 槽），**每槽统一 48-bit 宽**（`CFG_SETI` 单条 64-bit 指令原生携带完整 `IMM48`）。
> **写入权限与快照规则**：**`G0 (0x00–0x07)` 为 Host Runtime 独占写（通过 `CSU_EXT_BASE_LO/HI[0..7]` MMIO 写入，Core 指令流只读）**，若指令流中 `CFG_SETI / CFG_SET` 试图改写 `G0`、写未定义 `CSR_ID` 或非零 `rsvd(0)` 位，一律触发 `IRQ_ILLEGAL_INSN`；**`G1–G6` 由编译器通过 `CFG_SETI / CFG_SET` 写入**，执行指令发射时由硬件在 Issue 级按值快照入目标管道 FIFO。

| 分组 | `CSR_ID` | 寄存器名 | 阶段 | 功能与作用说明（谁用、干什么） | 48-bit 精确位域（`[47:0]`） |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **G0 全局基址** | `0x00–0x07` | `CSR_EXT_BASE_0..7` | P1 | **外部 DDR/L2 物理基址表**（Host 独占写、Core 只读）：映射 8 个内存段（权重/Arena/KV/控制块等，见表 2-3），供 `TMA_LD/ST` 寻址 | `[47:0] base_addr` |
| **G1 量化后处理** | `0x08–0x0B` | `CSR_QUANT_0..3` | P1 | **4 套量化参数槽**（`PPU` / `VEC_QUANT` 用）：配置量化粒度（Tensor/Channel/Group）、缩放系数 Scale、移位与零点 ZP | `[42] scale_is_fp16`；`[41:40] gran`；`[39:32] shift_amt`；`[31:16] scale/l1_addr`；`[15:0] zp/l1_addr` |
| **G1 量化后处理** | `0x0C–0x0F` | `CSR_POSTOP_0..3` | P1 | **4 套后处理开关槽**（`PPU` / `VEC_QUANT` 用）：控制是否融合残差相加、舍入方式、轻量激活（ReLU/ReLU6/Clamp）及上下限截断 | `[37] res_add_en`；`[36:35] round_mode`；`[34:32] act_type`；`[31:16] clamp_max`；`[15:0] clamp_min` |
| **G2 总线与 KV** | `0x10` | `CSR_EXT_AXI_ATTR` | P1 | **AXI 访存缓存属性**（`TMA` 用）：为 8 个 `EXT_BASE` 槽各配 3-bit 属性，指定直访 DDR 还是经 Gen-2 Shared L2 Cache | `[23:0]` 8×3b `mem_attr`（`0:DDR, 1:L2$, 2:L2S`）；`[47:24] rsvd(0)` |
| **G2 总线与 KV** | `0x11` | `CSR_WGT_DEQUANT` | P1 | **W4A8 权重随路反量化配置**（`MXU` 用）：开启 INT4/UINT4 权重时，指定对称模式、分组大小及 Scale/ZP 在 L1 的地址 | `[40] sym_mode`；`[39:36] scale_dtype`；`[35:32] grp_size_log2`；`[31:16] l1_scale_addr`；`[15:0] l1_zp_addr` |
| **G2 总线与 KV** | `0x12` | `CSR_KV_PARAM` | P2 | **LLM KV-Cache 追加参数**（`TMA_KV_APPEND` 用）：设置最大上下文长度、单 Token 字节跨距与环形覆盖开关 | `[47] ring_wrap_en`；`[46:31] max_seq_len`；`[30:0] tok_stride_B` |
| **G2 总线与 KV** | `0x13` | `CSR_KV_PAGE` | P3 | **Paged KV 分页参数**（Gen-2 扩展）：配置 L1 块页表基址、单页大小与 Head 行步长（Gen-1 不实现物理触发器） | `[35:32] log2_page_size`；`[31:16] page_tbl_l1_addr`；`[15:0] kv_head_stride_lines` |
| **G3 `TMA_LD`** | `0x18` | `CSR_TMA_LD_STRIDE` | P1 | **搬入 2D 步长 / 卷积基址偏移**（`TMA_LD` 用）：`TMA_LOAD_2D` 为 DDR 行步长与 L1 行步长；`TMA_LOAD_IM2COL` 复用高 32 位作输入特征图相对 `EXT_BASE` 的字节偏移 `fmap_ext_off32` | `[47:16] ext_stride_B / fmap_ext_off32`；`[15:0] l1_stride_lines` |
| **G3 `TMA_LD`** | `0x19` | `CSR_TMA_LD_SHAPE` | P1 | **搬入 2D 矩阵形状**（`TMA_LD` 用）：定义要搬多少行、每行有效字节数，以及越界/卷积 Padding 时自动填什么常量值 | `[47:32] rows`；`[31:16] row_bytes`；`[15:0] pad_val` |
| **G3 `TMA_LD`** | `0x1A` | `CSR_TMA_LD_ATTR` | P1 | **搬入数据格式属性**（`TMA_LD` 用）：指定搬入元素数据类型（INT4 自动解包对齐）及 2:4 结构化稀疏开关 | `[4] sparse_24_en`；`[3:0] ld_dtype`；`[47:5] rsvd(0)` |
| **G3 `TMA_LD`** | `0x1B` | `CSR_IM2COL_FMAP` | P2 | **卷积输入特征图尺寸**（`AUX0` 复用槽）：配置输入特征图布局、数据类型与 `in_h / in_w / in_c` | `[47] rsvd(0)`；`[46] layout(0:NHWC)`；`[45:42] dtype`；`[41:28] in_h`；`[27:14] in_w`；`[13:0] in_c` |
| **G3 `TMA_LD`** | `0x1B` | `CSR_RESIZE_SHAPE` | P2 | **图像缩放尺寸**（与上行共用 `AUX0`）：配置输入与本次输出块的 `in_h / in_w / out_h / out_w` | `[47:36] in_h`；`[35:24] in_w`；`[23:12] out_h`；`[11:0] out_w` |
| **G3 `TMA_LD`** | `0x1C` | `CSR_IM2COL_KERNEL` | P2 | **卷积核与步长/填充参数**（`AUX1` 复用槽）：`val-1` 编码空洞率、核尺寸与步长，叠加四边 Padding 与反卷积插零开关 | `[47:41] rsvd(0)`；`[40] deconv_zero_ins`；`[39:36] dil_h_m1`；`[35:32] dil_w_m1`；`[31:28] kh_m1`；`[27:24] kw_m1`；`[23:20] stride_h_m1`；`[19:16] stride_w_m1`；`[15:12] pad_top`；`[11:8] pad_bottom`；`[7:4] pad_left`；`[3:0] pad_right` |
| **G3 `TMA_LD`** | `0x1C` | `CSR_RESIZE_CTRL` | P2 | **缩放分块坐标与通道参数**（与上行共用 `AUX1`）：记录分块全局起点 `y_off / x_off`、每像素通道行数 `c_lines` 与坐标映射模式 | `[47:36] y_off`；`[35:24] x_off`；`[23:12] c_lines`；`[11:2] rsvd(0)`；`[1] coord_mode`；`[0] layout` |
| **G3 `TMA_LD`** | `0x1D` | `CSR_IM2COL_TILE` | P2 | **卷积输出无除法分块参数**（`AUX2` 槽）：直接给输出宽度、起始像素坐标与本块像素/通道数，免除硬件除法器 | `[47:37] out_w`；`[36:26] oh_start`；`[25:15] ow_start`；`[14:8] out_pix_cnt_m1`；`[7:0] ic_tile_bytes_m1` |
| **G4 `TMA_ST`** | `0x20` | `CSR_TMA_ST_STRIDE` | P1 | **写出 2D 行步长**（`TMA_ST` 用）：告诉硬件从 L1 读出换行跳多少 Line、写回 DDR 换行跳多少字节 | `[47:16] ext_stride_B`；`[15:0] l1_stride_lines` |
| **G4 `TMA_ST`** | `0x21` | `CSR_TMA_ST_SHAPE` | P1 | **写出 2D 矩阵形状**（`TMA_ST` 用）：定义要写出到 DDR（或片上 `TMA_COPY_L1`）的行数、行有效字节数与填充值 | `[47:32] rows`；`[31:16] row_bytes`；`[15:0] pad_val` |
| **G4 `TMA_ST`** | `0x22` | `CSR_TMA_ST_ATTR` | P1 | **写出数据类型属性**（`TMA_ST` 用）：指定写回外部内存时的元素数据类型 | `[3:0] st_dtype`；`[47:4] rsvd(0)` |
| **G5 `MXU/PPU`** | `0x28` | `CSR_MXU_SHAPE` | P1 | **矩阵乘维度与折叠开关**（`MXU` 用）：配置本次矩阵乘的 `M/N/K` 分块数、权重精度（支持 W4A8 混精）、`M=1` 折叠与稀疏开关 | `[47] sparse`；`[46] gemv_fold`；`[45:42] wgt_dtype`；`[41:28] M_tiles`；`[27:14] N_tiles`；`[13:0] K_tiles` |
| **G5 `MXU/PPU`** | `0x29` | `CSR_PPU_ATTR` | P1 | **后处理组合路由器**（`PPU` 用）：选择本次 `PPU_STORE` 用哪一套量化槽/后处理槽（0..3），并配置残差源 L1 地址与写回步长 | `[47:32] res_l1_addr`；`[31:16] dst_stride`；`[15:12] res_dtype`；`[3:2] postop_id`；`[1:0] quant_id` |
| **G6 `VEC`** | `0x30` | `CSR_VEC_SHAPE` | P1 | **向量计算形状与广播开关**（`VEC` 用）：定义向量操作的行数、每行元素长度、行跨距，以及是否启用每行广播 1 个标量 | `[47] row_bcast_en`；`[46:32] rows`；`[31:16] vec_len`；`[15:0] row_stride_lines` |
| **预留槽位** | `0x14–0x17` 等 | `RESERVED` | — | **硬件扩展预留**（共 32 槽，含 G7 `0x38–0x3F` 整组）：留给 Gen-2/Gen-3 新模块，无需修改 ISA 指令编码 | 写未定义槽或 `rsvd(0)` 非零触发 `IRQ_ILLEGAL_INSN` |

### 3.5 执行与并发硬件契约

1. **任务派发自动清零**：`Global CSU` 每次启动新命令流时，硬件自动清零核内 16×4-bit `EVT[0..15]`、4 级 Loop 栈、`V_MASK` 与 `@AGU0..7`。
2. **Issue 级 CSR 按值快照**：`CFG_SETI` / `CFG_SET` 仅更新前端 Shadow CSR；执行指令入队目标管道 Command FIFO 时，硬件按值打包快照该管道依赖的私有 CSR、选中共享槽及解析后的 `@AGU` 物理地址，彻底消除 WAR/WAW 冒险。
3. **反压计数事件信号量**：核内维护 16×4-bit `EVT[0..15]`；`SET_EVENT` 在源管道退休点执行 `+1`（满 15 反压阻塞并置位 `EVENT_OVF`）；`WAIT_EVENT` 下沉至目标管道本地 FIFO 队头等待并原子 `-1`。
4. **无 SU 循环与 `@AGU` 语义**：`LOOP_BEGIN` 若 `cnt==0` 跳至 `PC + 1 + end_pc_off`；`LOOP_END` 未归零时 0 气泡跳回 `start_pc` 并单拍更新 `agu_update_mask` 选中槽（`eff_addr = base_acc ^ (pp_phase ? pp_xor : 0)`，`pp_xor` 不污染 `base_acc`）；归零退出时对 `reset_on_exit=1 && reset_lvl==lvl` 槽位自动复位。
5. **异常排空契约**：任何核内硬件异常触发时立即停止取指，但 `Global CSU` 必须等待全部在途 AXI burst 收到 `R/BRESP` 后再置位 `CSU_IRQ_STATUS` 对应错误位。

---

## 4. 全量 39 条指令速查总表

> 本表提供 39 条指令的全局鸟瞰索引；**每条指令的完整 64-bit 逐位域定义、依赖 CSR 与 RTL 译码契约详见第五章对应小节**。

| 编号 | Class / Opcode | 助记符 | 阶段 / 层级 | 归属管道 | 一句话功能摘要 | 详情跳转 |
| :---: | :---: | :--- | :---: | :---: | :--- | :---: |
| **01** | `0x0 / 0x00` | **`NOP`** | P1 / Core | Issue | 空操作，仅推进 `PC += 1` | [5.1](#51-nop) |
| **02** | `0x0 / 0x04` | **`SET_EVENT`** | P1 / Core | 源管道 | 源管道退休时对 `event_mask` 对应事件计数器 `+1` | [5.2](#52-set_event) |
| **03** | `0x0 / 0x05` | **`WAIT_EVENT`** | P1 / Core | 目标管道 | 目标管道队头等待 `event_mask` 全部 `>0` 并可选原子 `-1` | [5.3](#53-wait_event) |
| **04** | `0x0 / 0x06` | **`BARRIER`** | P3 / Core | All / CSU | AXI `BRESP` 内存栅栏 + 多核 `core_mask` 全局汇聚屏障 | [5.4](#54-barrier) |
| **05** | `0x0 / 0x3F` | **`HALT`** | P1 / Core | All / CSU | 停止取指、排空全部 5 管道并上报本核停机与完成码 | [5.5](#55-halt) |
| **06** | `0x1 / 0x00` | **`LOOP_BEGIN`** | P1 / Core | Loop | 启动第 `lvl(0..3)` 级硬件循环（支持 `S0..S255` 动态计数） | [5.6](#56-loop_begin) |
| **07** | `0x1 / 0x01` | **`LOOP_END`** | P1 / Core | Loop | 第 `lvl` 级循环计数递减、0 气泡回跳并并行步进/翻转 `@AGU` | [5.7](#57-loop_end) |
| **08** | `0x1 / 0x02` | **`AGU_INIT`** | P1 / Core | AGU | 初始化 `@AGU[0..7]` 初值、乒乓异或掩码及退出复位层 | [5.8](#58-agu_init) |
| **09** | `0x1 / 0x03` | **`AGU_STEP`** | P1 / Core | AGU | 配置 `@AGU[0..7]` 在第 `lvl` 级循环的 32-bit 有符号步长 | [5.9](#59-agu_step) |
| **10** | `0x2 / 0x00` | **`CFG_SETI`** | P1 / Core | Issue | 向 `ShadowCSR[csr_id]` 写入 48-bit 立即数 | [5.10](#510-cfg_seti) |
| **11** | `0x2 / 0x01` | **`CFG_SET`** | P2 / Core | Issue | 从 `S0..S255` 按低 32b/高 16b 掩码动态更新 `ShadowCSR[csr_id]` | [5.11](#511-cfg_set) |
| **12** | `0x2 / 0x02` | **`MOVI`** | P1 / Core | Issue | 向通用标量寄存器 `S4..S255` 装载 32-bit 或低 16-bit 立即数 | [5.12](#512-movi) |
| **13** | `0x4 / 0x00` | **`TMA_LOAD_2D`** | P1 / Core | `TMA_LD` | 异步 2D 从 DDR/L2 搬入 L1 或 LUT SRAM（支持 W4 打包与多核广播） | [5.13](#513-tma_load_2d) |
| **14** | `0x4 / 0x01` | **`TMA_LOAD_IM2COL`** | P2 / Core | `TMA_LD` | 硬件随路卷积滑窗展开 + 自动边界补零（Conv2D/1D/Deconv/DWConv） | [5.14](#514-tma_load_im2col) |
| **15** | `0x4 / 0x02` | **`TMA_RESIZE`** | P2 / Core | `TMA_LD` | 片上 L1 2D 最近邻/双线性坐标插值（带分块接缝偏移） | [5.15](#515-tma_resize) |
| **16** | `0x4 / 0x20` | **`TMA_GATHER`** | P3 / Ext | `TMA_LD` | 按 L1 索引表从 DDR/L2 聚集读取条目至 L1（Embedding/Paged KV/MoE） | [5.16](#516-tma_gather) |
| **17** | `0x5 / 0x00` | **`TMA_STORE_2D`** | P1 / Core | `TMA_ST` | 异步 2D 将 L1 结果写回 DDR/L2（与 `TMA_LD` 全双工并发） | [5.17](#517-tma_store_2d) |
| **18** | `0x5 / 0x01` | **`TMA_KV_APPEND`** | P2 / Core | `TMA_ST` | LLM Decode 按动态 `S[seq_pos]` 追加多 Head KV（支持 Paged KV） | [5.18](#518-tma_kv_append) |
| **19** | `0x5 / 0x02` | **`TMA_COPY_L1`** | P1 / Core | `TMA_ST` | 片上 L1 Bank 间 1D/2D 拷贝、切片与拼接 | [5.19](#519-tma_copy_l1) |
| **20** | `0x5 / 0x03` | **`TMA_TRANSPOSE`** | P2 / Core | `TMA_ST` | 片上 L1 分块矩阵转置（支持 `1..256 × 1..256` 元素块） | [5.20](#520-tma_transpose) |
| **21** | `0x5 / 0x20` | **`TMA_SCATTER`** | P3 / Ext | `TMA_ST` | 按 L1 索引表将结果离散写回 DDR/L2（MoE 输出聚合） | [5.21](#521-tma_scatter) |
| **22** | `0x6 / 0x00` | **`MXU_GEMM`** | P1 / Core | `MXU` | 矩阵乘累加核心（MatMul/Conv/Linear/M=1 GEMV/W4A8/FP8/2:4 稀疏） | [5.22](#522-mxu_gemm) |
| **23** | `0x7 / 0x00` | **`PPU_STORE`** | P1 / Core | `PPU` | `ACC → L1` 融合 Bias、量化、激活/截断与残差累加写回 | [5.23](#523-ppu_store) |
| **24** | `0x7 / 0x01` | **`ACC_RESCALE`** | P2 / Core | `PPU` | `ACC → ACC` 累加器原地逐行或标量缩放（FlashAttention-2 核心） | [5.24](#524-acc_rescale) |
| **25** | `0x8 / 0x00` | **`VEC_ADD`** | P1 / Core | `VEC` | 逐元素/标量加法（`SRC0=S0` 兼做常量填充） | [5.25](#525-vec_add) |
| **26** | `0x8 / 0x01` | **`VEC_SUB`** | P1 / Core | `VEC` | 逐元素/标量减法（`SRC0=S0` 兼做取反） | [5.26](#526-vec_sub) |
| **27** | `0x8 / 0x02` | **`VEC_MUL`** | P1 / Core | `VEC` | 逐元素/标量乘法（SwiGLU、RoPE、RMSNorm 缩放） | [5.27](#527-vec_mul) |
| **28** | `0x8 / 0x03` | **`VEC_FMA`** | P1 / Core | `VEC` | 原地融合乘加 `DST = SRC0 * SRC1 + DST` | [5.28](#528-vec_fma) |
| **29** | `0x8 / 0x04` | **`VEC_MAX`** | P1 / Core | `VEC` | 逐元素/标量取最大值（ReLU、Online Softmax） | [5.29](#529-vec_max) |
| **30** | `0x8 / 0x05` | **`VEC_MIN`** | P2 / Core | `VEC` | 逐元素/标量取最小值（Clip / ReLU6） | [5.30](#530-vec_min) |
| **31** | `0x8 / 0x06` | **`VEC_ABS`** | P2 / Core | `VEC` | 逐元素/标量绝对值（动态量化 `absmax` 前置） | [5.31](#531-vec_abs) |
| **32** | `0x8 / 0x07` | **`VEC_CMP`** | P2 / Core | `VEC` | 逐元素比较并将布尔掩码写入专用谓词寄存器 `V_MASK` | [5.32](#532-vec_cmp) |
| **33** | `0x8 / 0x08` | **`VEC_SEL`** | P2 / Core | `VEC` | 读取 `V_MASK` 执行无分支选择（Where / Causal Mask / LeakyReLU） | [5.33](#533-vec_sel) |
| **34** | `0x8 / 0x09` | **`VEC_CAST`** | P1 / Core | `VEC` | 全精度数据类型显式互转（定点 ↔ 浮点 ↔ FP8） | [5.34](#534-vec_cast) |
| **35** | `0x8 / 0x0A` | **`VEC_QUANT`** | P2 / Core | `VEC` | L1 内独立量化/反量化（Per-Token 动态激活量化） | [5.35](#535-vec_quant) |
| **36** | `0x8 / 0x0B` | **`VEC_PERM`** | P2 / Core | `VEC` | 向量内奇偶拆并、成对交换与分组重排（RoPE / PixelShuffle） | [5.36](#536-vec_perm) |
| **37** | `0x9 / 0x00` | **`VEC_REDUCE`** | P1/P2 / Core | `VEC` | 树形归约（`SUM/SQSUM/MAX/MIN/ARGMAX/ARGMIN`，内部 FP32 累加） | [5.37](#537-vec_reduce) |
| **38** | `0x9 / 0x20` | **`VEC_TOPK`** | P3 / Ext | `VEC` | 硬件流式 Top-K 选择，连续输出 `(val, UINT16_idx)` 对 | [5.38](#538-vec_topk) |
| **39** | `0x9 / 0x08` | **`VEC_SFU`** | P1/P2 / Core | `VEC` | 超越函数与查表（`EXP/RECIP/RSQRT/LOG/SILU/GELU/SIGMOID/TANH/LUT`） | [5.39](#539-vec_sfu) |

---

## 5. 全量 39 条指令逐条详解

> 本章按编号逐条展开 39 条指令的 64-bit 逐位域定义、依赖 CSR 与 RTL 执行/译码契约，供直接机械生成 `arch/configs/npu_isa_v1.jsonc` 及实现 RTL 64-bit 译码器。

### 5.1 `NOP`
- **编码与归属**：`CLASS=0x0 (SYS)` | `OPCODE=0x00` | **阶段**：`P1` (Core) | **管道**：Issue | **依赖 CSR**：无
- **位域定义**：`FLAGS[53:48] = rsvd(0)`；`DST[47:32] = rsvd(0)`；`SRC0[31:16] = rsvd(0)`；`SRC1[15:0] = rsvd(0)`。
- **作用与译码契约**：空操作，不向任何执行管道发射微操作，仅推进 `PC += 1`。若任意低 54 位非零，触发 `IRQ_ILLEGAL_INSN`。

### 5.2 `SET_EVENT`
- **编码与归属**：`CLASS=0x0 (SYS)` | `OPCODE=0x04` | **阶段**：`P1` (Core) | **管道**：`FLAGS[2:0]` 指定源管道 | **依赖 CSR**：无
- **位域定义**：`FLAGS[2:0] = src_pipe_id`（`0..4`），`FLAGS[5:3] = rsvd(0)`；`DST[15:0] = event_mask`；`SRC0 = rsvd(0)`；`SRC1 = rsvd(0)`。
- **作用与译码契约**：随前序指令按序压入 `src_pipe_id` 管道 FIFO；在该源管道**真正退休（数据落位可见）**的拍上，对 `event_mask` 置位的所有事件槽执行 `EVT[i] + 1`。若某槽已达上限 `15`，硬件反压阻塞退休并置位 `CSU_IRQ_STATUS.EVENT_OVF`，严禁静默丢令牌。

### 5.3 `WAIT_EVENT`
- **编码与归属**：`CLASS=0x0 (SYS)` | `OPCODE=0x05` | **阶段**：`P1` (Core) | **管道**：`FLAGS[2:0]` 指定目标管道 | **依赖 CSR**：无
- **位域定义**：`FLAGS[2:0] = dst_pipe_id`（`0..4` 或 `7=PIPE_ISSUE`），`FLAGS[3] = consume_en`，`FLAGS[5:4] = rsvd(0)`；`DST[15:0] = event_mask`；`SRC0 = rsvd(0)`；`SRC1 = rsvd(0)`。
- **作用与译码契约**：下沉至 `dst_pipe_id` 管道本地 FIFO 队头执行（**绝不阻塞前端向其他无关管道发射**）；当 `event_mask` 对应所有 `EVT[i] > 0` 时放行，若 `consume_en=1` 则同拍原子 `-1`。`dst_pipe_id=7` 用于前端 Issue 级等待 `VEC_REDUCE` 写回 `S0..S255` 后再执行动态 `LOOP_BEGIN` 或 `CFG_SET`。

### 5.4 `BARRIER`
- **编码与归属**：`CLASS=0x0 (SYS)` | `OPCODE=0x06` | **阶段**：`P3` (Core) | **管道**：All / `Global CSU` | **依赖 CSR**：无
- **位域定义**：`FLAGS[3:0] = core_mask`，`FLAGS[4] = fence_axi_bresp`，`FLAGS[5] = fence_l2_vis`；`DST[3:0] = barrier_id`，`DST[15:4] = rsvd(0)`；`SRC0 = rsvd(0)`；`SRC1 = rsvd(0)`。
- **作用与译码契约**：多核协同与外部内存一致性栅栏。当 `fence_axi_bresp=1` 时强制等待本地 `TMA_ST` 清空且 `axi_wr_outstanding == 0`（全部 `BRESP` 返回）；`fence_l2_vis=1` 时确保 Shared-L2 写可见；随后向 `Global CSU` 报到并阻塞至 `core_mask` 内全部 NPU Core汇聚释放（Gen-1 单核退化为局部内存栅栏）。

### 5.5 `HALT`
- **编码与归属**：`CLASS=0x0 (SYS)` | `OPCODE=0x3F` | **阶段**：`P1` (Core) | **管道**：All / `Global CSU` | **依赖 CSR**：无
- **位域定义**：`FLAGS[0] = notify_host`，`FLAGS[5:1] = rsvd(0)`；`DST[15:0] = completion_code`；`SRC0 = rsvd(0)`；`SRC1 = rsvd(0)`。
- **作用与译码契约**：程序边界停机指令。前端立即停止取指，等待核内全部 5 条异步执行管道排空及在途 AXI 事务完成后，将 `completion_code` 写入本核专属 `CSU_CORE_COMP_CODE[i]` 并置位 `CSU_CORE_HALT_MASK[i]`。当所有已派发核均停机且 `notify_host=1` 时，硬件自动置位 `CSU_IRQ_STATUS.ALL_DONE`（物理中断引脚由 `CSU_IRQ_ENABLE` 门控）。

### 5.6 `LOOP_BEGIN`
- **编码与归属**：`CLASS=0x1 (LOOP)` | `OPCODE=0x00` | **阶段**：`P1` (Core) | **管道**：Core Loop | **依赖 CSR**：无
- **位域定义**：`FLAGS[1:0] = lvl`（`0..3`），`FLAGS[2] = dyn_sreg_cnt`，`FLAGS[5:3] = rsvd(0)`；`DST[15:0] = loop_cnt`（`dyn_sreg_cnt=1` 时为 `S0..S255` 地址）；`SRC0[15:0] = end_pc_off`（单位：**64-bit 指令字数**，`end_pc_off = body_len + 1`）；`SRC1 = rsvd(0)`。
- **作用与译码契约**：启动第 `lvl` 级硬件循环，锁存 `start_pc = PC + 1` 与 `init_cnt`。若运行时计数 `== 0`，直接跳过循环体跳转至 `PC + 1 + end_pc_off`（即 `LOOP_END` 后的第一条指令）。嵌套深度超限或重复激活同层触发 `LOOP_STACK_ERR`。
  > 硬件执行走查：见 [微架构详设](../../docs/microarchitecture_core_detail.md) §1.2.1（图 2-4）。

### 5.7 `LOOP_END`
- **编码与归属**：`CLASS=0x1 (LOOP)` | `OPCODE=0x01` | **阶段**：`P1` (Core) | **管道**：Core Loop / AGU | **依赖 CSR**：无
- **位域定义**：`FLAGS[1:0] = lvl`（`0..3`），`FLAGS[5:2] = rsvd(0)`；`DST[7:0] = agu_update_mask`，`DST[15:8] = rsvd(0)`；`SRC0 = rsvd(0)`；`SRC1 = rsvd(0)`。
- **作用与译码契约**：第 `lvl` 级循环计数递减。若 `cnt > 1`，则 `cnt--` 并 0 气泡回跳 `start_pc`，同拍并行更新 `agu_update_mask` 选中的 `@AGU0..7`（按该层步长累加并按 `pp_lvl_mask` 翻转 `pp_phase`）；若 `cnt == 1`，重载 `cnt = init_cnt` 退出循环，对 `reset_on_exit=1 && reset_lvl==lvl` 的 AGU 自动复位至本层入口基址。

### 5.8 `AGU_INIT`
- **编码与归属**：`CLASS=0x1 (LOOP)` | `OPCODE=0x02` | **阶段**：`P1` (Core) | **管道**：AGU | **依赖 CSR**：无
- **位域定义**：`FLAGS[2:0] = slot`（`0..7`），`FLAGS[3] = mode`（`0:EXT_32B, 1:L1_16B`），`FLAGS[4] = reset_on_exit`，`FLAGS[5] = rsvd(0)`；`DST` 在 `EXT` 模式为 `init_addr[31:16]`、`L1` 模式为 `pp_xor_mask[15:0]`；`SRC0` 在 `EXT` 模式为 `init_addr[15:0]`、`L1` 模式为 `init_l1_addr[15:0]`；`SRC1[3:0] = pp_lvl_mask`，`SRC1[5:4] = reset_lvl`，`SRC1[15:6] = rsvd(0)`。
- **作用与译码契约**：初始化 `@AGU[slot]` 累加器 `base_acc` 与 1-bit `pp_phase=0`。输出有效地址恒为 `eff_addr = base_acc ^ (pp_phase ? pp_xor_mask : 0)`，确保乒乓翻转不污染累加器。

### 5.9 `AGU_STEP`
- **编码与归属**：`CLASS=0x1 (LOOP)` | `OPCODE=0x03` | **阶段**：`P1` (Core) | **管道**：AGU | **依赖 CSR**：无
- **位域定义**：`FLAGS[2:0] = slot`（`0..7`），`FLAGS[4:3] = lvl`（`0..3`），`FLAGS[5] = rsvd(0)`；`DST[15:0] = signed_step[31:16]`；`SRC0[15:0] = signed_step[15:0]`；`SRC1 = rsvd(0)`。
- **作用与译码契约**：配置 `@AGU[slot]` 在第 `lvl` 级循环每次迭代时的 **32-bit 有符号补码**步长（`L1_16B` 模式取低 16 位有符号补码），支持正向步进与反向倒序遍历。

### 5.10 `CFG_SETI`
- **编码与归属**：`CLASS=0x2 (CFG)` | `OPCODE=0x00` | **阶段**：`P1` (Core) | **管道**：Issue | **依赖 CSR**：写入目标 `CSR_ID`
- **位域定义**：`FLAGS[5:0] = csr_id`（`0x00–0x3F`，见 3.4 节）；`{DST, SRC0, SRC1}[47:0] = imm48`。
- **作用与译码契约**：通用 48-bit 控制寄存器立即数写指令。在 Issue 级单拍将 `imm48` 写入 `ShadowCSR[csr_id]`，统一覆盖基址、几何、步长、量化、后处理与 KV 配置；汇编器支持按寄存器名提供伪指令语法糖。

### 5.11 `CFG_SET`
- **编码与归属**：`CLASS=0x2 (CFG)` | `OPCODE=0x01` | **阶段**：`P2` (Core) | **管道**：Issue | **依赖 CSR**：写入目标 `CSR_ID`
- **位域定义**：`FLAGS[0] = wr_hi16_en`，`FLAGS[1] = wr_lo32_en`，`FLAGS[5:2] = rsvd(0)`；`DST[5:0] = csr_id`，`DST[15:6] = rsvd(0)`；`SRC0[15:0] = sreg_lo32`；`SRC1[15:0] = sreg_hi16`。
- **作用与译码契约**：动态控制寄存器写指令。从通用标量寄存器 `S0..S255` 读取运行时数值，按 `wr_lo32_en` / `wr_hi16_en` 掩码局部更新 `ShadowCSR[csr_id]`（未使能段保持原值，防止误踩同寄存器内其他标志位），支撑 LLM 动态 `seq_len` 与动态量化 `scale` 更新。

### 5.12 `MOVI`
- **编码与归属**：`CLASS=0x2 (CFG)` | `OPCODE=0x02` | **阶段**：`P1` (Core) | **管道**：Issue | **依赖 CSR**：无
- **位域定义**：`FLAGS[0] = is_fp16_low`，`FLAGS[5:1] = rsvd(0)`；`DST[15:0] = sreg_dst`（`0xF004..0xF0FF`，即 `S4..S255`）；`SRC0[15:0] = imm32[31:16]`；`SRC1[15:0] = imm32[15:0]`。
- **作用与译码契约**：向可写通用标量寄存器装载 32-bit 立即数（FP32/INT32）；`is_fp16_low=1` 时将 `SRC1` 写入低 16 位并将高 16 位清零（此时 `SRC0` 必须为 `0`）。写只读槽 `S0..S3` 触发 `IRQ_ILLEGAL_INSN`。

### 5.13 `TMA_LOAD_2D`
- **编码与归属**：`CLASS=0x4 (TMA_LD)` | `OPCODE=0x00` | **阶段**：`P1` (Core) | **管道**：`TMA_LD` (`0`) | **依赖 CSR**：`CSR_EXT_BASE_0..7`、`CSR_EXT_AXI_ATTR`、`CSR_TMA_LD_STRIDE/SHAPE/ATTR`
- **位域定义**：`FLAGS[2:0] = base_id`，`FLAGS[3] = use_agu_ext`，`FLAGS[4] = bcast_en`，`FLAGS[5] = zero_pad_en`；`DST[15:0] = l1_or_lut_dst`（支持 `@AGU`）；`use_agu_ext=1` 时 `SRC0 = @AGU_ext`、`SRC1 = rsvd(0)`；`use_agu_ext=0` 时 `{SRC0, SRC1} = ext_off32`。
- **作用与译码契约**：异步 2D 从 DDR/L2 搬入片上 L1（`DST` 落入 `0xE000–0xEEFF` 自动写入 LUT SRAM；`CSR_TMA_LD_ATTR.ld_dtype` 为 `INT4/UINT4` 时自动 W4 打包加载；`bcast_en=1` 在 Gen-2 20T 下启用多核共享权重广播读）。
  > 硬件执行走查：见 [微架构详设](../../docs/microarchitecture_core_detail.md) §2.2.1（图 3-3）。

### 5.14 `TMA_LOAD_IM2COL`
- **编码与归属**：`CLASS=0x4 (TMA_LD)` | `OPCODE=0x01` | **阶段**：`P2`（`Phase 2A-2` 激活，`CAP_IM2COL`） | **管道**：`TMA_LD` (`0`) | **依赖 CSR**：`CSR_EXT_BASE_0..7`、`CSR_TMA_LD_STRIDE`（`[47:16] fmap_ext_off32`、`[15:0] l1_stride_lines`）、`CSR_TMA_LD_SHAPE(pad_val)`、`CSR_TMA_LD_AUX0..2`（`CSR_IM2COL_FMAP / KERNEL / TILE`）
- **位域定义**：`FLAGS[2:0] = base_id`，`FLAGS[3] = pad_en`，`FLAGS[4] = out_layout`（`0: MXU 行主序 32 B 对齐矩阵块, 1: Flat 逐核位置平铺`），`FLAGS[5] = rsvd(0)`；`DST[15:0] = l1_dst`（支持 `@AGU`）；`SRC0[15:0] = oh_off`（输出起始行附加偏移，支持 `@AGU` 用于外层行带硬件循环步进）；`SRC1[15:0] = ic_tile_off`（输入通道字节偏移，支持 `@AGU`）。
- **作用与设计思路**：面向视觉 CNN 的二维卷积、深度可分离卷积与池化滑窗需求，若另建专用卷积阵列会引入 15%–25% 面积开销，若离线软件展开则会使外部激活流量放大 $k_h \cdot k_w$ 倍。本指令将滑窗坐标展开与边界填充下沉至 `TMA_LD (Pipe 0)` 读通路随路执行，使特征图展开可与 `MXU` 计算及 `TMA_ST` 写回并发重叠。指令在发射拍按值快照 `CSR_IM2COL_FMAP / KERNEL / TILE` 与 `fmap_ext_off32`，先完成零脏写合法性与越界预检，再按无除法 `(oh, ow)` 滚动坐标从 DDR 读数或自动填补边界值，并按 `out_layout` 直落 L1 供 `MXU_GEMM`、`VEC_FMA` 或 `VEC_MAX` 零转置消费。

#### 5.14.1 `CSR_TMA_LD_AUX0..2` 精确位宽与取值范围
1. **`CSR_TMA_LD_AUX0` / `CSR_IM2COL_FMAP`（`0x1B`）**：`[47] rsvd(0)`；`[46] layout`（`0 = NHWC`，`Phase 2A-2` 唯一支持；`1 = NCHW` 保留）；`[45:42] dtype`（`Phase 2A-2` 支持 `INT8 (0)`、`UINT8 (1)`，每元素字节数 $B_{\text{elem}} = 1$；`Iter-2B` 增开 `FP16 (8)` / `BF16 (9)`，$B_{\text{elem}} = 2$）；`[41:28] in_h`（`1..16383`）；`[27:14] in_w`（`1..16383`）；`[13:0] in_c`（`1..16383`）。
2. **`CSR_TMA_LD_AUX1` / `CSR_IM2COL_KERNEL`（`0x1C`）**：`[47:41] rsvd(0)`；`[40] deconv_zero_ins`（`0 = 标准滑窗`，`Phase 2A-2` 暂不激活 `1`）；`[39:36] dil_h_m1`（$d_h = \text{val} + 1 \in [1, 16]$）；`[35:32] dil_w_m1`（$d_w = \text{val} + 1 \in [1, 16]$）；`[31:28] kh_m1`（$k_h = \text{val} + 1 \in [1, 16]$）；`[27:24] kw_m1`（$k_w = \text{val} + 1 \in [1, 16]$）；`[23:20] stride_h_m1`（$s_h = \text{val} + 1 \in [1, 16]$）；`[19:16] stride_w_m1`（$s_w = \text{val} + 1 \in [1, 16]$）；`[15:12] pad_top`（`0..15`）；`[11:8] pad_bottom`（`0..15`）；`[7:4] pad_left`（`0..15`）；`[3:0] pad_right`（`0..15`）。采用 `val-1` 编码使全零复位态合法对应 `1×1 / stride=1 / dil=1`，并在硬件位级结构性覆盖 $K \le 16$。
3. **`CSR_TMA_LD_AUX2` / `CSR_IM2COL_TILE`（`0x1D`）**：`[47:37] out_w`（11-bit，`1..2047`，覆盖 `≤ 1080p`）；`[36:26] oh_start`（11-bit，`0..2047`）；`[25:15] ow_start`（11-bit，`0..2047` 且须 `< out_w`）；`[14:8] out_pix_cnt_m1`（7-bit，实际 $\text{out\_pix\_cnt} = \text{val} + 1 \in [1, 128]$）；`[7:0] ic_tile_bytes_m1`（8-bit，实际 $\text{ic\_tile\_bytes} = \text{val} + 1 \in [1, 256]$，与 `4 KB IBUF_A` 零驱逐宽度匹配）。

#### 5.14.2 无除法 `(oh, ow)` 滚动坐标、源地址与越界填充规则
为消除 16-bit 硬件整数除法器，指令入口直接初始化 $(oh, ow) = (\text{oh\_start} + \text{SRC0},\; \text{ow\_start})$。随后遍历像素序号 $p = 0, 1, \dots, \text{out\_pix\_cnt} - 1$，每处理完一个像素仅用单比较器无除法滚动至下一像素：若 $ow + 1 = \text{out\_w}$ 则置 $ow \leftarrow 0,\; oh \leftarrow oh + 1$，否则 $ow \leftarrow ow + 1$。对每个卷积核抽头 $(r, s) \in [0, k_h - 1] \times [0, k_w - 1]$，有符号输入坐标与外部源字节地址由下式唯一锁定：

$$ih = oh \cdot s_h - p_{\text{top}} + r \cdot d_h, \qquad iw = ow \cdot s_w - p_{\text{left}} + s \cdot d_w$$

$$\text{ext\_addr}(ih, iw) = \text{EXT\_BASE}[\text{base\_id}] + \text{fmap\_ext\_off32} + (ih \cdot W_{\text{in}} + iw) \cdot (C_{\text{in}} \cdot B_{\text{elem}}) + \text{ic\_tile\_off}$$

其中各符号含义如下：
- `fmap_ext_off32` 取自 `CSR_TMA_LD_STRIDE[47:16]`，用于定位位于共享 Activation Arena（`base1`）内任意字节偏移处的输入特征图；
- 当 $ih < 0 \lor ih \ge H_{\text{in}} \lor iw < 0 \lor iw \ge W_{\text{in}}$ 时判定坐标越界，不发起 AXI 读事务，直接向目标写入 `ic_tile_bytes` 字节填充值：`pad_en = 1` 填 `CSR_TMA_LD_SHAPE.pad_val[7:0]`（2B 数据类型填 `pad_val[15:0]`），服务非对称量化 `act_zp` 及 `YOLOv8s SPPF MaxPool2d` 边界填 `-128 (0x80)`；`pad_en = 0` 填 `0x00`；
- 当 $0 \le ih < H_{\text{in}} \land 0 \le iw < W_{\text{in}}$ 时，从 $\text{ext\_addr}(ih, iw)$ 连续读取 `ic_tile_bytes` 字节。

#### 5.14.3 两种输出布局精确字节排布与数值算例
设 `pad_byte` 为上述行尾与越界填充字节（`pad_en = 1` 取 `pad_val[7:0]`，否则 `0x00`），两类输出布局在片上 `L1` 中的字节排布精确冻结如下：

1. **`out_layout = 0`（MXU 行主序 `M_eff × K_eff` 矩阵块，直喂 `MXU_GEMM` 零转置）**：有效行宽 $K_{\text{eff}} = k_h \cdot k_w \cdot \text{ic\_tile\_bytes}$，最小行步长 $S_{\min} = \lceil K_{\text{eff}} / 32 \rceil$，有效 L1 行步长 $S_{\text{line}} = (\text{l1\_stride\_lines} \neq 0) \ ? \ \text{l1\_stride\_lines} : S_{\min}$。对像素 $p$、核抽头 $(r, s)$ 与通道字节 $c \in [0, \text{ic\_tile\_bytes} - 1]$：
   $$\text{off} = (r \cdot k_w + s) \cdot \text{ic\_tile\_bytes} + c, \qquad \text{line} = \text{l1\_dst} + p \cdot S_{\text{line}} + \lfloor \text{off} / 32 \rfloor, \qquad \text{byte} = \text{off} \bmod 32$$
   每行尾部字节 $[K_{\text{eff}},\; 32 \cdot S_{\min} - 1]$ 强制填 `pad_byte`（保证 `MXU_GEMM` 按 `K_tiles = ceil(K_eff / 8)` 读取尾列时零未定义残留）；总写入行数 $L_{\text{tot}} = (\text{out\_pix\_cnt} - 1) \cdot S_{\text{line}} + S_{\min}$。
2. **`out_layout = 1`（Flat 逐核抽头平铺 `[kh * kw, out_pix_cnt, ic_tile_bytes]`，直喂 `DWConv VEC_FMA` 与 `MaxPool2d VEC_MAX`）**：单像素行最小步长 $S_{\text{fmin}} = \lceil \text{ic\_tile\_bytes} / 32 \rceil$，有效行步长 $S_{\text{flat}} = (\text{l1\_stride\_lines} \neq 0) \ ? \ \text{l1\_stride\_lines} : S_{\text{fmin}}$，单抽头切片步长 $S_{\text{tap}} = \text{out\_pix\_cnt} \cdot S_{\text{flat}}$。按抽头主序 $t = r \cdot k_w + s$ 连续铺放后，同一抽头的全部 `out_pix_cnt` 个像素构成连续 2D 矩阵，使 `MaxPool2d` 仅需 $k_h k_w - 1$ 条整块 `VEC_MAX` 指令、`DWConv` 沿抽头循环直喂 `VEC_FMA` 零转置：
   $$\text{line} = \text{l1\_dst} + t \cdot S_{\text{tap}} + p \cdot S_{\text{flat}} + \lfloor c / 32 \rfloor, \qquad \text{byte} = c \bmod 32$$
   每行尾部字节 $[\text{ic\_tile\_bytes},\; 32 \cdot S_{\text{fmin}} - 1]$ 强制填 `pad_byte`；总写入行数 $L_{\text{tot}} = (k_h \cdot k_w \cdot \text{out\_pix\_cnt} - 1) \cdot S_{\text{flat}} + S_{\text{fmin}}$。

**小维度数值算例**（验证无除法换行、越界填零点与两种布局精确字节落位）：
- **目的**：核验 `3×3×4` `INT8` 特征图在 `2×2` 卷积（`s=1, p_top=1, p_left=1, d=1, pad_en=1, pad_val=0xFE (-2)`）下，从 `(oh_start=0, ow_start=2)` 连续展开 `out_pix_cnt=2` 个像素（`out_w=3, ic_tile_bytes=4, ic_tile_off=0, fmap_ext_off32=0, l1_dst=0x0100, l1_stride_lines=0`）的精确坐标与 L1 字节位置。
- **计算**：
  1. 像素 `p=0` 坐标 `(0, 2)` 展开 4 个抽头 `(ih, iw)`：`t=0 (r=0,s=0) → (-1, 1)` 越界填 `0xFE`；`t=1 (0,1) → (-1, 2)` 越界填 `0xFE`；`t=2 (1,0) → (0, 1)` 读 DDR 字节 `[4..7]`；`t=3 (1,1) → (0, 2)` 读 DDR 字节 `[8..11]`。
  2. 无除法滚动：`ow + 1 = 3 == out_w`，自动换行得像素 `p=1` 坐标 `(1, 0)`，4 个抽头为 `t=0 → (0, -1)` 越界填 `0xFE`；`t=1 → (0, 0)` 读 DDR `[0..3]`；`t=2 → (1, -1)` 越界填 `0xFE`；`t=3 → (1, 0)` 读 DDR `[12..15]`。
  3. **`out_layout = 0` 落位**：$K_{\text{eff}} = 16\text{ B}$，$S_{\text{line}} = 1$；`L1[0x0100]` 存 `p=0`（字节 `0..7` 为 `0xFE`、`8..11` 为 `X[0,1,:]`、`12..15` 为 `X[0,2,:]`、`16..31` 尾填 `0xFE`）；`L1[0x0101]` 存 `p=1`（`0..3` 为 `0xFE`、`4..7` 为 `X[0,0,:]`、`8..11` 为 `0xFE`、`12..15` 为 `X[1,0,:]`、`16..31` 尾填 `0xFE`）。
  4. **`out_layout = 1` 落位**：$S_{\text{flat}} = 1$，$S_{\text{tap}} = 2$，共写 8 条 Line（`0x0100..0x0107`）：`t=0` 落 `0x0100/0x0101`（均填 `0xFE`），`t=1` 落 `0x0102`（`0xFE`）与 `0x0103`（字节 `0..3` 为 `X[0,0,:]`），`t=2` 落 `0x0104`（`X[0,1,:]`）与 `0x0105`（`0xFE`），`t=3` 落 `0x0106`（`X[0,2,:]`）与 `0x0107`（`X[1,0,:]`），每行字节 `4..31` 均尾填 `0xFE`。
- **结论**：两种布局在硬件译码、行为模拟器与独立黄金模型上均具备唯一无歧义的字节级映射。

#### 5.14.4 异常边界与零脏写契约
在发起任何外部 AXI 读或片上 L1 写之前，译码器与 `TMA_LD` 边界预检器必须完成全量合法性校验（任一违例立即报错且 **0 字节脏写**）：
- **触发 `IRQ_ILLEGAL_INSN`**：`FLAGS[5] != 0`；`CSR_IM2COL_FMAP[47] != 0` 或 `layout != 0` 或不支持的 `dtype` 或 `in_h == 0 || in_w == 0 || in_c == 0`；`CSR_IM2COL_KERNEL[47:41] != 0` 或 `deconv_zero_ins == 1`（`Phase 2A-2` 暂不支持；汇编器/编译器前端亦须拦截非法 `kh==0 / kw==0 / stride==0 / dil==0`）；`out_w == 0` 或 `ow_start >= out_w`；`ic_tile_off + ic_tile_bytes > in_c * B_elem`；显式 `l1_stride_lines != 0` 且小于最小行步长（`S_min` 或 `S_fmin`）。
- **触发 `IRQ_L1_OOB`**：`l1_dst >= L1_MAX_LINES` 或 `l1_dst + L_tot > L1_MAX_LINES`。

### 5.15 `TMA_RESIZE`
- **编码与归属**：`CLASS=0x4 (TMA_LD)` | `OPCODE=0x02` | **阶段**：`P2`（`Phase 2A-2` 激活，`CAP_IM2COL`） | **管道**：`TMA_LD` (`0`) | **依赖 CSR**：`CSR_TMA_LD_AUX0..1`（`CSR_RESIZE_SHAPE / CTRL`）
- **位域定义**：`FLAGS[3:0] = dtype`，`FLAGS[4] = mode`（`0: Nearest, 1: Bilinear`），`FLAGS[5] = align_corners`；`DST[15:0] = l1_dst`（支持 `@AGU`）；`SRC0[15:0] = l1_src`（支持 `@AGU`）；`SRC1[15:0] = scale_sreg_addr`（仅允许 `S0..S255`，编码为 `{scale_h(FP16)[31:16], scale_w(FP16)[15:0]}`，语义同 ONNX `scales = out / in`，如 `2×` 上采样为 `2.0 = 0x4000`）。
- **作用与设计思路**：面向目标检测（如 `YOLOv8s` FPN 2× 上采样）与分割解码器的片上 2D 空间缩放需求，避免因缺少缩放原语将特征图切回 Host CPU 引发额外 DDR 往返。本指令特意挂接于 `TMA_LD (Pipe 0)` 执行片上 `L1 → L1` 插值，可在不占用 `MXU / VEC` 算力的同时与 `TMA_ST` DDR 写回并行推进。指令发射拍按值快照 `CSR_RESIZE_SHAPE / CTRL` 与 `SRC1` 缩放因子，入口先通过零脏写合法性、L1 越界与源目的非重叠检查，随后一次性迭代求得 `Q16.16` 倒数步长，按 `Q31.16` 滚动坐标完成 `Nearest` 整行搬运或 `Bilinear` 定点插值落盘。

#### 5.15.1 `CSR_RESIZE_SHAPE / CTRL` 精确位宽与 `scale` 倒数定点解码
1. **`CSR_TMA_LD_AUX0` / `CSR_RESIZE_SHAPE`（`0x1B`）**：`[47:36] in_h`（`1..4095`）；`[35:24] in_w`（`1..4095`）；`[23:12] out_h`（本块输出高 `1..4095`）；`[11:0] out_w`（本块输出宽 `1..4095`）。
2. **`CSR_TMA_LD_AUX1` / `CSR_RESIZE_CTRL`（`0x1C`）**：`[47:36] y_off`（全局输出行起点 `0..4095`）；`[35:24] x_off`（全局输出列起点 `0..4095`）；`[23:12] c_lines`（每像素连续 32 B Line 数 $\lceil C \cdot B_{\text{elem}} / 32 \rceil \in [1, 4095]$）；`[11:2] rsvd(0)`；`[1] coord_mode`（`0 = asymmetric`，对齐 ONNX `Resize(nearest, asymmetric)` 及 `YOLOv8s` 2× 上采样；`1 = half_pixel`，对齐 ONNX `Resize(linear, half_pixel)`）；`[0] layout`（`0 = NHWC`，`Phase 2A-2` 唯一支持）。
3. **每块一次 `FP16 → Q16.16` 倒数步长解码**：设 `scale` 的 IEEE-754 `FP16` 字段为 `(s, e, m)`，在合法正有限范围内（$s = 0,\; e \in [0, 30]$，非零且不溢出 32-bit `Q16.16`），指令入口仅计算一次无符号 32-bit `Q16.16` 倒数步长 $\text{step\_q16} = \lceil 2^{16} / \text{scale} \rceil$：
   $$\text{step\_q16}(e, m) = \begin{cases} \left\lceil \dfrac{2^{41 - e}}{1024 + m} \right\rceil, & 1 \le e \le 30 \\[6pt] \left\lceil \dfrac{2^{40}}{m} \right\rceil, & e = 0,\; m \neq 0 \end{cases}$$
   向上取整（$\lceil \cdot \rceil$）可确保对所有二次幂比例（`2.0 → 32768`、`4.0 → 16384`、`0.5 → 131072`）严格精确，同时对非二次幂比例（如 `3.0 → 21846`）在 `0..4095` 全坐标域内不因 `1/3` 向下截断在整数倍点出现差 1 像素偏移。硬件上 `step_q16` 必须由**多拍迭代恢复除法器（`16–32` 拍，其中 `m == 0` 二次幂走单拍移位直出；严禁组合除法器以守住 `ltp <= 120` 时序红线）**实现。

#### 5.15.2 `Nearest` 与 `Bilinear` 位精确坐标映射及插值公式
对块内局部像素 $(y_{\text{loc}}, x_{\text{loc}}) \in [0, \text{out\_h}-1] \times [0, \text{out\_w}-1]$，全局坐标为 $y_g = y_{\text{off}} + y_{\text{loc}}$、$x_g = x_{\text{off}} + x_{\text{loc}}$。令 $\text{step}_y = \text{step\_q16}(\text{scale}_h)$、$\text{step}_x = \text{step\_q16}(\text{scale}_w)$，滚动源坐标 $(u_y, u_x)$ 必须以 **`signed [47:0]`（`Q31.16`）** 精度计算（防大坐标/小缩放组合如 `scale = 0.1, y_g = 3277` 下 32-bit 有符号溢出回绕翻负），按模式唯一锁定：

- **`align_corners = 0, coord_mode = 0`（`asymmetric`）**：$u_y = y_g \cdot \text{step}_y$，$u_x = x_g \cdot \text{step}_x$；
- **`align_corners = 0, coord_mode = 1`（`half_pixel`）**：$u_y = y_g \cdot \text{step}_y + (\text{step}_y \gg 1) - 32768$，$u_x = x_g \cdot \text{step}_x + (\text{step}_x \gg 1) - 32768$；
- **`align_corners = 1`（要求 `coord_mode = 0`）**：`scale_h / scale_w` 编码 $(H_{\text{out,full}} - 1) / (H_{\text{in}} - 1)$ 与 $(W_{\text{out,full}} - 1) / (W_{\text{in}} - 1)$，$u_y = y_g \cdot \text{step}_y$，$u_x = x_g \cdot \text{step}_x$（$H_{\text{in}} = 1$ 或 $W_{\text{in}} = 1$ 时对应轴钳位至 `0`）。

按 `FLAGS[4] = mode` 执行以下位精确采样（`Phase 2A-2` 必落 `mode = 0 (Nearest)` 及 `mode = 1 (Bilinear, INT8/UINT8)`，`Iter-2B` 增开 `Bilinear FP16`）：
1. **`mode = 0 (Nearest)`**：算术右移 16 位向下取整并钳位：$iy_c = \text{clamp}(u_y \ggg 16,\; 0,\; H_{\text{in}} - 1)$，$ix_c = \text{clamp}(u_x \ggg 16,\; 0,\; W_{\text{in}} - 1)$；按 32 B Line 透明逐字节拷贝全部 `c_lines` 条行（全数据类型逐比特零损失）：
   $$\text{L1}[\text{l1\_dst} + (y_{\text{loc}} \cdot W_{\text{out}} + x_{\text{loc}}) \cdot c_{\text{lines}} + l] \leftarrow \text{L1}[\text{l1\_src} + (iy_c \cdot W_{\text{in}} + ix_c) \cdot c_{\text{lines}} + l], \quad l \in [0, c_{\text{lines}}-1]$$
2. **`mode = 1 (Bilinear)`**：先钳位源坐标 $u'_y = \text{clamp}(u_y,\; 0,\; (H_{\text{in}}-1) \ll 16)$、$u'_x = \text{clamp}(u_x,\; 0,\; (W_{\text{in}}-1) \ll 16)$，取四邻域整数索引 $y_0 = u'_y \gg 16$、$y_1 = \min(y_0 + 1, H_{\text{in}} - 1)$、$x_0 = u'_x \gg 16$、$x_1 = \min(x_0 + 1, W_{\text{in}} - 1)$，并把低 16 位小数经对称 `RNE` 舍入为 `Q0.8` 权重（$w_y, w_x \in [0, 256]$，对 2× / 4× 等二次幂完全无损）：
   $$w_y = \text{round\_rne\_u16}(u'_y[15:0],\; 8), \qquad w_x = \text{round\_rne\_u16}(u'_x[15:0],\; 8)$$
   $$w_{00} = (256 - w_y)(256 - w_x),\; w_{01} = (256 - w_y) w_x,\; w_{10} = w_y (256 - w_x),\; w_{11} = w_y w_x$$
   四权重之和恒等于 $65536 = 2^{16}$。对 `INT8 / UINT8` 逐字节在 `INT32` 中无溢出加权求和，并复用与 `PPU_STORE` 完全一致的对称 `RNE` 右移 16 位舍入规则（$\text{round\_rne\_sym}(S, 16)$）钳位至目标区间（`INT8: [-128, 127]`、`UINT8: [0, 255]`）：
   $$S = w_{00} p_{00} + w_{01} p_{01} + w_{10} p_{10} + w_{11} p_{11}, \qquad y_{\text{out}} = \text{clamp}\big(\text{round\_rne\_sym}(S,\; 16),\; \text{dtype\_min},\; \text{dtype\_max}\big)$$
   **2× 上采样算例**（`scale_h = scale_w = 2.0 (0x4000)` → $\text{step}_y = \text{step}_x = 32768$）：① `Nearest + asymmetric`（`YOLOv8s`）：$y_g = 0,1,2,3$ 得 $u_y = 0, 32768, 65536, 98304 \rightarrow iy_c = 0,0,1,1$，精确 2× 复制；② `Bilinear + half_pixel`：$y_g = 0,1,2,3$ 得 $u_y = -16384, +16384, +49152, +81920$，钳位后 $y_g=1$ 得 $y_0=0, y_1=1, w_y = 64$（精确 `0.25`），$y_g=2$ 得 $w_y = 192$（精确 `0.75`）。

#### 5.15.3 异常边界、端口共享与非重叠契约
发射时 Issue 级按值快照 `SRC1` 标量与复用槽 `CSR_TMA_LD_AUX0..1` 入 `TMA_LD` FIFO（与相邻 `Im2Col` / `Resize` 零 WAR 冒险）；`TMA_RESIZE` 挂在 `TMA_LD (Pipe 0)` 上与 `TMA_ST` DDR 写回并发执行，其 L1 读口在 **`tma_top` 内与 `TMA_ST` 共享现有 `Port M1`（2:1 轮询仲裁，零改动 `l1_xbar` 9 口拓扑）**、写口复用 `Port M0`。记 `src_lines = in_h * in_w * c_lines`、`dst_lines = out_h * out_w * c_lines`，硬件入口通过两颗 17-bit 比较器（`< 0.1 kGE`）强制拦截源与目的区间重叠（与 `PVModel` 及 `4.1 DV` 100% 闭合）。所有合法性与越界校验均在写入 `l1_dst` 前完成（**零脏写**）：
- **触发 `IRQ_ILLEGAL_INSN`**：`SRC1` 未落入 `[0xF000, 0xF0FF]`；`scale_h` 或 `scale_w` 为 `<= 0`（符号位为 1 或全零）、`NaN`、`Inf` 或过小导致 $\text{step\_q16} \ge 2^{32}$（即 `scale <= 2^-16`）；`in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 || c_lines == 0`；`CSR_RESIZE_CTRL[11:2] != 0` 或 `layout != 0`；`align_corners == 1 && coord_mode == 1`；`mode == 1` 时 `Phase 2A-2` 不支持的 `dtype`（仅支持 `INT8 (0)` / `UINT8 (1)`）；**源与目的 L1 区间重叠（`l1_src < l1_dst + dst_lines && l1_dst < l1_src + src_lines`）**。
- **触发 `IRQ_L1_OOB`**：`l1_src + src_lines > L1_MAX_LINES` 或 `l1_dst + dst_lines > L1_MAX_LINES`（任一起址 `>= L1_MAX_LINES` 亦报 OOB）。

### 5.16 `TMA_GATHER`
- **编码与归属**：`CLASS=0x4 (TMA_LD)` | `OPCODE=0x20` | **阶段**：`P3` (`CAP_GATHER_SCATTER`) | **管道**：`TMA_LD` (`0`) | **依赖 CSR**：`CSR_EXT_BASE_0..7`、`CSR_TMA_LD_STRIDE/SHAPE`
- **位域定义**：`FLAGS[2:0] = base_id`，`FLAGS[4:3] = idx_dtype`（`0:I16, 1:I32`），`FLAGS[5] = rsvd(0)`；`DST[15:0] = l1_dst`（支持 `@AGU`）；`SRC0[15:0] = l1_idx_addr`；`SRC1[15:0] = @AGU_ext`。
- **作用与译码契约**：按 L1 索引表聚集读取 `CSR_TMA_LD_SHAPE.rows` 条、每条 `row_bytes` 字节至 L1（地址 `base + @AGU_ext + idx * ext_stride_B`；负索引或越界索引自动填零）。服务 Embedding、Paged KV 离散页读取与 MoE Dispatch。

### 5.17 `TMA_STORE_2D`
- **编码与归属**：`CLASS=0x5 (TMA_ST)` | `OPCODE=0x00` | **阶段**：`P1` (Core) | **管道**：`TMA_ST` (`1`) | **依赖 CSR**：`CSR_EXT_BASE_0..7`、`CSR_EXT_AXI_ATTR`、`CSR_TMA_ST_STRIDE/SHAPE/ATTR`
- **位域定义**：`FLAGS[2:0] = base_id`，`FLAGS[3] = use_agu_ext`，`FLAGS[4] = clip_en`，`FLAGS[5] = rsvd(0)`；`use_agu_ext=1` 时 `DST = @AGU_ext`、`SRC0 = rsvd(0)`；`use_agu_ext=0` 时 `{DST, SRC0} = ext_off32`；`SRC1[15:0] = l1_src`（支持 `@AGU`）。
- **作用与译码契约**：异步 2D 将 `SRC1` 指向的片上 L1 数据写回 `DST/SRC0` 指向的 DDR/L2 目的地址，与 `TMA_LD` 全双工并发。

### 5.18 `TMA_KV_APPEND`
- **编码与归属**：`CLASS=0x5 (TMA_ST)` | `OPCODE=0x01` | **阶段**：`P2` (Core) | **管道**：`TMA_ST` (`1`) | **依赖 CSR**：`CSR_EXT_BASE_0..7`、`CSR_KV_PARAM`（`paged_en=1` 时另读 `CSR_KV_PAGE`）
- **位域定义**：`FLAGS[2:0] = base_id`，`FLAGS[3] = paged_en`，`FLAGS[4] = auto_inc_pos`，`FLAGS[5] = rsvd(0)`；`DST[15:0] = sreg_seq_pos`（`S4..S255`，**Read-Modify-Write**）；`SRC0[15:0] = l1_src`（支持 `@AGU`）；`SRC1[15:8] = num_heads`，`SRC1[7:0] = head_lines`。
- **作用与译码契约**：在 Issue 级读取 `S[seq_pos]` 当前 Token 位置（若前序存在异步 `VEC_*` 写该槽，须先用 `WAIT_EVENT(PIPE_ISSUE)` 同步），按 `[Seq, Head, D]` 布局将 `num_heads * head_lines` 行 KV 写回 DDR（`paged_en=1` 时查 L1 `UINT32 block_id` 页表映射）。若 `ring_wrap_en=0` 且 `seq_pos >= max_seq_len`，须在修改 `S[seq_pos]` 前触发 `IRQ_L1_OOB`；合法时若 `auto_inc_pos=1` 则在 **Issue 级同步自增 `+1` Token**（`ring_wrap_en=1` 时按 `max_seq_len` 取模回绕），避免紧随其后的 V-Cache 写入或循环判断产生 RAW 冒险。

### 5.19 `TMA_COPY_L1`
- **编码与归属**：`CLASS=0x5 (TMA_ST)` | `OPCODE=0x02` | **阶段**：`P1` (Core) | **管道**：`TMA_ST` (`1`) | **依赖 CSR**：`mode_2d=1` 时读 `CSR_TMA_ST_SHAPE` 与 `CSR_TMA_ST_STRIDE[15:0]`
- **位域定义**：`FLAGS[0] = mode_2d`（`0:1D, 1:2D`），`FLAGS[5:1] = rsvd(0)`；`DST[15:0] = l1_dst`（支持 `@AGU`）；`SRC0[15:0] = l1_src`（支持 `@AGU`）；`mode_2d=0` 时 `SRC1 = line_cnt`，`mode_2d=1` 时 `SRC1 = src_l1_stride_lines`。
- **作用与译码契约**：片上 L1 Bank 间 1D/2D 拷贝、切片与拼接（Concat/Slice/Pad/NeoX RoPE 拆并）。`mode_2d=1` 时目的步长取自 `CSR_TMA_ST_STRIDE[15:0]`，源步长取自 `SRC1`，零跨管道耦合。

### 5.20 `TMA_TRANSPOSE`
- **编码与归属**：`CLASS=0x5 (TMA_ST)` | `OPCODE=0x03` | **阶段**：`P2` (Core) | **管道**：`TMA_ST` (`1`) | **依赖 CSR**：无
- **位域定义**：`FLAGS[1:0] = elem_bytes`（`0:1B, 1:2B, 2:4B`），`FLAGS[5:2] = rsvd(0)`；`DST[15:0] = l1_dst`（支持 `@AGU`）；`SRC0[15:0] = l1_src`（支持 `@AGU`）；`SRC1[15:8] = rows_m1`，`SRC1[7:0] = cols_m1`。
- **作用与译码契约**：片上 L1 分块矩阵转置，`val-1` 编码支持 `1..256 × 1..256` 元素块，服务 Attention $K^T$、Swin Window 重排与 ChannelShuffle。

### 5.21 `TMA_SCATTER`
- **编码与归属**：`CLASS=0x5 (TMA_ST)` | `OPCODE=0x20` | **阶段**：`P3` (`CAP_GATHER_SCATTER`) | **管道**：`TMA_ST` (`1`) | **依赖 CSR**：`CSR_EXT_BASE_0..7`、`CSR_TMA_ST_STRIDE/SHAPE`
- **位域定义**：`FLAGS[2:0] = base_id`，`FLAGS[4:3] = idx_dtype`（`0:I16, 1:I32`），`FLAGS[5] = rsvd(0)`；`DST[15:0] = @AGU_ext`；`SRC0[15:0] = l1_idx_addr`；`SRC1[15:0] = l1_src`（支持 `@AGU`）。
- **作用与译码契约**：按 L1 索引表将 `CSR_TMA_ST_SHAPE.rows` 条、每条 `row_bytes` 字节离散写回 DDR/L2（地址 `base + @AGU_ext + idx * ext_stride_B`；重复索引按程序顺序 Last-Write-Wins，越界索引丢弃）。服务 MoE Expert 输出聚合。

### 5.22 `MXU_GEMM`
- **编码与归属**：`CLASS=0x6 (MXU)` | `OPCODE=0x00` | **阶段**：`P1` (Core) | **管道**：`MXU` (`2`) | **依赖 CSR**：`CSR_MXU_SHAPE`（混精低比特时另读 `CSR_WGT_DEQUANT`）
- **位域定义**：`FLAGS[3:0] = act_dtype`，`FLAGS[4] = acc_en`，`FLAGS[5] = wgt_same_as_act`；`DST[15:0] = acc_dst`（支持 `@AGU`）；`SRC0[15:0] = l1_a`（支持 `@AGU`）；`SRC1[15:0] = l1_b`（支持 `@AGU`）。
- **作用与译码契约**：全芯片唯一核心矩阵乘累加指令，统一覆盖 Conv2D（Im2Col 后）、Linear、MatMul、Attention $QK^T/PV$、M=1 Decode GEMV（`CSR_MXU_SHAPE.gemv_fold_en=1`）、W4A8/W4A16 随路分组反量化、FP8 及 2:4 稀疏。`acc_en=0` 首块自动清零 `ACC`，`1` 原地累加；`wgt_same_as_act=0` 时权重精度取 `CSR_MXU_SHAPE.wgt_dtype`；内部累加精度由 `act_dtype[3]` 自动选 INT32 或 FP32。
  > 硬件执行走查：见 [微架构详设](../../docs/microarchitecture_core_detail.md) §3.2.1（图 4-3）。

### 5.23 `PPU_STORE`
- **编码与归属**：`CLASS=0x7 (PPU)` | `OPCODE=0x00` | **阶段**：`P1`（`Phase 2A-2` 扩展 `UINT8 / FP16` 出站） | **管道**：`PPU` (`3`) | **依赖 CSR**：`CSR_MXU_SHAPE(M_tiles, N_tiles)`、`CSR_PPU_ATTR`、`CSR_QUANT_0..3`、`CSR_POSTOP_0..3`
- **位域定义**：`FLAGS[3:0] = out_dtype`（`Phase 2A-2` 支持 `INT8 (0x0)`、`UINT8 (0x1)`、`FP16 (0x8)`，**注意 `0x4` 为 `Q15` 而非 `FP16`**），`FLAGS[4] = bias_en`，`FLAGS[5] = acc_is_fp32`（`Phase 2A-2` 固定 `0`）；`DST[15:0] = l1_dst`（支持 `@AGU`）；`SRC0[15:0] = acc_src`（支持 `@AGU`）；`SRC1[15:0] = l1_bias_addr`（`bias_en=0` 时忽略；`bias_en=1` 时数据类型固定跟随累加器：`acc_is_fp32=0` 为 `INT32`，`acc_is_fp32=1` 为 `FP32`）。
- **作用与译码契约**：Issue 级按值快照 `(M_tiles, N_tiles)` 及 `CSR_PPU_ATTR / QUANT / POSTOP`（确保双 Bank `ACC` 乒乓期间后续 `MXU_GEMM` 改写 `CSR_MXU_SHAPE` 不干扰在途写回）。残差加开关**唯一由 `CSR_POSTOP_0..3[37] (res_add_en)` 控制**（非由 `res_l1_addr == 0` 判定），且 Per-Channel 模式下 `l1_zp_addr == 0x0000` 为合法首址严禁判空跳过。
- **`Phase 2A-2` `UINT8 (0x1)` 与 `FP16 (0x8)` 位精确出站契约**：
  1. **定点出站（`scale_is_fp16 = 0`，`out_dtype ∈ {INT8 (0x0), UINT8 (0x1)}`）**：两者完全复用同一五级防溢出定点管道（`INT64 Bias → 49-bit Mul → 对称 RNE/RTZ 右移 [0..47] → +zp_i16 → 激活`）。当 `res_add_en = 1` 时，**不论 `out_dtype` 为 `INT8 (0x0)` 还是 `UINT8 (0x1)`，Stage 5 残差字节扩展均严格且仅由 `CSR_PPU_ATTR.res_dtype` 决定**（`0x0 → sext64`、`0x1 → zext64`，其余 `res_dtype` 触发 `IRQ_ILLEGAL_INSN`，消除 `out_dtype = INT8 + res_dtype = UINT8` 256 ULP 分歧）；最终饱和区间 `INT8` 为 `[-128, +127]`、`UINT8` 为 **`[0, 255]`**，按 `16 B` 半行加 `32-bit WSTRB`（偶列 `0x0000_FFFF`、奇列 `0xFFFF_0000`）写回 L1。
  2. **`scale_is_fp16 = 1 → out_dtype = FP16 (0x8)`（出站直出反量化与 32 B 整行写回）**：
     - **合法性硬校验**：`scale_is_fp16 == 1` 时，`Phase 2A-2` 强制要求 `out_dtype == FP16 (0x8)`、`CSR_QUANT.shift_amt == 0` 且开启残差时 `res_dtype == FP16 (0x8)`，违者立即触发 `IRQ_ILLEGAL_INSN`（零脏写）；反之 `scale_is_fp16 == 0` 与 `out_dtype == FP16 (0x8)` 组合亦触发 `IRQ_ILLEGAL_INSN`。`gran = 0` 时 `CSR_QUANT[31:16]` 与 `[15:0]` 直接解码为 IEEE-754 `scale_fp16` 与 `zp_fp16`；`gran = 1` 时二者分别为 L1 中 `FP16[N_tiles * 16]`（各占 `N_tiles` 条 Line）首址；`CSR_POSTOP` 中 `clamp_max / clamp_min` 同步按 `FP16` 解码。
     - **五步位精确 `FP32` 中间算术**：硬件在 `INT64` 完成无溢出偏置加后转 `FP32`，依次按非融合标准 IEEE-754 `FP32 RNE` 运算（保证 RTL、`PVModel` 与 `4.2` 黄金模型 `0-ULP` 一致）：
       $$v_0 = \text{sext}_{64}(\text{acc}_{i32}) + (\text{bias\_en} \ ? \ \text{sext}_{64}(\text{bias}_{i32}) : 0), \qquad f_0 = \text{int64\_to\_fp32\_rne}(v_0)$$
       $$f_1 = \text{fp32\_add\_rne}\big(\text{fp32\_mul\_rne}(f_0,\; \text{fp16\_to\_fp32}(s_{16})),\; \text{fp16\_to\_fp32}(z_{16})\big)$$
       $$f_2 = \text{act}_{\text{fp32}}(f_1), \qquad f_3 = \text{res\_add\_en} \ ? \ \text{fp32\_add\_rne}(f_2,\; \text{fp16\_to\_fp32}(\text{res}_{16})) : f_2$$
       $$y_{\text{fp16}} = \text{fp32\_to\_fp16}(f_3,\; \text{round\_mode})$$
       其中 `RELU` 钳位 `< +0.0` 为 `+0.0`、`CLAMP / RELU6` 钳位至 `[fp16_to_fp32(clamp_min), fp16_to_fp32(clamp_max)]`；`round_mode = RNE (0)` 按 IEEE-754 偶舍入（`|f_3| >= 65520.0` 输出 `±Inf`、`NaN` 规范化为 `0x7E00`），`round_mode = RTZ (1)` 按向零截断（有限超界截断至 `±65504.0 = 0x7BFF / 0xFBFF`）。
     - **32 B 整行写回契约**：每 16 通道输出 `16 × 2 B = 32 B` 满行，有效行步长 `eff_stride = (dst_stride != 0) ? dst_stride : N_tiles`（每微列 `n_sub` 占 1 条完整 Line），写回 `Port M6` 恒定驱动整行掩码 **`WSTRB = 32'hFFFF_FFFF`**，稳态吞吐维持 **`16 FP16 elems/cyc (II = 1)`**。
  > 硬件执行走查：见 [微架构详设](../../docs/microarchitecture_core_detail.md) §3.3.1（图 4-5）。

### 5.24 `ACC_RESCALE`
- **编码与归属**：`CLASS=0x7 (PPU)` | `OPCODE=0x01` | **阶段**：`P2` (Core) | **管道**：`PPU` (`3`) | **依赖 CSR**：`CSR_MXU_SHAPE(M_tiles, N_tiles)`
- **位域定义**：`FLAGS[0] = acc_is_fp32`，`FLAGS[5:1] = rsvd(0)`；`DST[15:0] = acc_dst`（支持 `@AGU`）；`SRC0[15:0] = acc_src`（支持 `@AGU`）；`SRC1[15:0] = alpha_addr`（支持 `@AGU`）。
- **作用与译码契约**：`ACC → ACC` 累加器原地缩放。Issue 级严格按三步解析 `SRC1`：① 若为 `@AGU0..7`（`0xEF00–0xEF07`）先解引用得到有效地址 `EA`；② `EA ∈ [0x0000, 0xBFFF]`（且在物理 L1 内）→ 按 L1 行向量 `alpha[0..M-1]` 逐行缩放（Prefill FlashAttention-2 $O \leftarrow \text{diag}(\alpha)\cdot O$）；`EA ∈ [0xF000, 0xFFFF]`（且在物理 `S0..S255` 内）→ 广播标量（Decode 阶段）；③ `EA ∈ [0xC000, 0xEEFF]` 或超出物理容量 → 触发 `IRQ_L1_OOB` / `IRQ_ILLEGAL_INSN`。

### 5.25 `VEC_ADD`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x00` | **阶段**：`P1`（`Phase 2A-2` 增开 `UINT8`） | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`（`Phase 2A-2` 支持 `INT8 (0x0)`、`UINT8 (0x1)`、`INT32 (0x3)`），`FLAGS[4] = src1_scalar`，`FLAGS[5] = sat_en`；`DST/SRC0/SRC1[15:0] = l1_or_sreg`（支持 `@AGU`）。
- **作用与译码契约**：逐元素/标量加法 `DST = SRC0 + SRC1`（`SRC0 = S0(ZERO)` 时兼做常量填充；操作数均为 `S0..S255` 时自动退化为 1-lane 标量加法）。`Phase 2A-2` `UINT8 (0x1)`（16-Lane / 16 B 半行，服务 `ResNet-18` Option A 残差拆分）按无符号 16-bit 中间算术计算（$t \in [0, 510]$ 零溢出），`sat_en = 1` 钳位至 `[0, 255]`、`sat_en = 0` 截断低 8 位；标量读取 `S[idx][7:0]` 零扩展，标量写回 `S4..S255` 零扩展至 32-bit（高 24 位清零）。

### 5.26 `VEC_SUB`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x01` | **阶段**：`P1`（`Phase 2A-2` 增开 `UINT8`） | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`（`Phase 2A-2` 支持 `INT8 (0x0)`、`UINT8 (0x1)`、`INT32 (0x3)`），`FLAGS[4] = src1_scalar`，`FLAGS[5] = sat_en`；`DST/SRC0/SRC1[15:0] = l1_or_sreg`。
- **作用与译码契约**：逐元素/标量减法 `DST = SRC0 - SRC1`（`SRC0 = S0(ZERO)` 时兼做取反；服务 Softmax $x - m$、LayerNorm $x - \mu$）。`Phase 2A-2` `UINT8 (0x1)` 按有符号 16-bit 差值计算（$\text{int16}(\text{zext}(a)) - \text{int16}(\text{zext}(b)) \in [-255, +255]$），`sat_en = 1` 时无符号下溢（$< 0$）饱和钳位为 **`0`**，`sat_en = 0` 取低 8 位模回绕；标量写回 `S4..S255` 零扩展至 32-bit（高 24 位清零）。

### 5.27 `VEC_MUL`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x02` | **阶段**：`P1`（`Phase 2A-2` 增开 `UINT8`） | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`（`Phase 2A-2` 支持 `INT8 (0x0)`、`UINT8 (0x1)`、`INT32 (0x3)`），`FLAGS[4] = src1_scalar`，`FLAGS[5] = sat_en`；`DST/SRC0/SRC1[15:0] = l1_or_sreg`。
- **作用与译码契约**：逐元素/标量乘法 `DST = SRC0 * SRC1`（服务 SwiGLU 门控乘、RoPE 旋转乘、RMSNorm 权重缩放与动态标量 `scale` 计算）。`Phase 2A-2` `UINT8 (0x1)` 按无符号 16-bit 乘积计算（$t \in [0, 65025]$ 零溢出），`sat_en = 1` 钳位至 `[0, 255]`、`sat_en = 0` 截断低 8 位；标量写回 `S4..S255` 零扩展至 32-bit（高 24 位清零）。

### 5.28 `VEC_FMA`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x03` | **阶段**：`P1`（`Phase 2A-2` 激活，`CAP_IM2COL`） | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`（`Phase 2A-2` 支持 `INT8 (0x0)`、`UINT8 (0x1)`、`INT16 (0x2)`、`INT32 (0x3)`；`Iter-2B` 增开 `FP16 / BF16`），`FLAGS[4] = src1_scalar`，`FLAGS[5] = sat_en`；`DST/SRC0/SRC1[15:0] = l1_or_sreg`（支持 `@AGU`；1-Lane 标量模式禁写 `S0..S3`）。
- **精确融合中间位宽与饱和/截断契约**：原地计算 **`DST[i] = SRC0[i] * SRC1[i] + DST[i]`**。硬件必须先在**严格无溢出中间位宽**算出精确融合值 $t = a \cdot b + c$，严禁先截断/饱和乘积 $a \cdot b$ 再加 $c$；仅在最终回写时按 `sat_en` 执行钳位或模截断：
  - **`INT8 (0x0)`（16-Lane / 16 B 半行）**：$a,b,c \in [-128, 127]$ 升至 `INT32` 计算（$t \in [-16384, +16511]$ 零溢出）；`sat_en = 1` 钳位 `[-128, +127]`，`sat_en = 0` 取低 8 位补码截断；
  - **`UINT8 (0x1)`（16-Lane / 16 B 半行）**：$a,b,c \in [0, 255]$ 零扩展至 `INT32` 计算（$t \in [0, 65280]$ 零溢出）；`sat_en = 1` 钳位 `[0, 255]`，`sat_en = 0` 取低 8 位截断；
  - **`INT16 (0x2)`（16-Lane / 32 B 整行）**：$a,b,c \in [-32768, 32767]$ 升至 `INT64` 计算；`sat_en = 1` 钳位 `[-32768, +32767]`，`sat_en = 0` 取低 16 位补码截断；
  - **`INT32 (0x3)`（8-Lane / 32 B 整行）**：$a,b,c \in [-2^{31}, 2^{31}-1]$ 升至有符号 **`INT64`** 计算——数学上极值满足 $a \cdot b + c \in [-2^{62},\; 2^{62} + 2^{31} - 1] \subset [-2^{63},\; 2^{63} - 1]$，严格保留 1-bit 高位符号裕度零溢出；`sat_en = 1` 钳位 `[-2^{31}, 2^{31}-1]`，`sat_en = 0` 取低 32 位补码截断。标量模式下 `INT8 / INT16` 写回 `S4..S255` 时符号扩展至 32-bit，`UINT8` 零扩展至 32-bit。
- **`DWConv` 累加位宽第一性原理铁律**：对 `INT8` 激活 × `INT8` 权重，单抽头乘积范围即达 `[-16256, +16384]`，`3×3`（9 抽头）理论累加极值达 **`±147,456`**，`5×5`（25 抽头）达 **`±409,600`**——若用 `INT8` 累加首拍即饱和归零，若用 `INT16`（上限 `32,767`）在 `3×3` 离群点即发生不可逆截断失真。因此 **`DWConv` 必须先经 `VEC_CAST` 将输入与权重扩至 `INT32`，再以 `VEC_FMA(dtype = INT32, sat_en = 1)` 累加**（直至 `16×16` 大核理论极值 `4.19M` 仍比 `INT32` 上限低 `512×`，与 `MXU` `INT32` 累加器 0-ULP 同口径对齐）。

### 5.29 `VEC_MAX`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x04` | **阶段**：`P1`（`Phase 2A-2` 增开 `UINT8`） | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`（`Phase 2A-2` 支持 `INT8 (0x0)`、`UINT8 (0x1)`、`INT32 (0x3)`），`FLAGS[4] = src1_scalar`，`FLAGS[5] = rsvd(0)`；`DST/SRC0/SRC1[15:0] = l1_or_sreg`。
- **作用与译码契约**：逐元素/标量取最大值 `DST = max(SRC0, SRC1)`（服务 ReLU、`MaxPool2d` 与 Online Softmax `m_new` 更新）。`Phase 2A-2` `UINT8 (0x1)`（16-Lane / 16 B 半行）严格执行**无符号 8-bit 比较**（如 `max(0xFF = 255, 0x01 = 1) = 255`，防按有符号错算为 `1`）；标量写回 `S4..S255` 零扩展至 32-bit（高 24 位清零）。

### 5.30 `VEC_MIN`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x05` | **阶段**：`P2` (Core) | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`，`FLAGS[4] = src1_scalar`，`FLAGS[5] = rsvd(0)`；`DST/SRC0/SRC1[15:0] = l1_or_sreg`。
- **作用与译码契约**：逐元素/标量取最小值 `DST = min(SRC0, SRC1)`（服务 Clip / ReLU6）。

### 5.31 `VEC_ABS`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x06` | **阶段**：`P2` (Core) | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`，`FLAGS[4] = sat_en`，`FLAGS[5] = rsvd(0)`；`DST/SRC0[15:0] = l1_or_sreg`；`SRC1 = rsvd(0)`。
- **作用与译码契约**：逐元素/标量绝对值 `DST = |SRC0|`（服务 W4A8 Per-Token 动态激活量化前置 `absmax`）。

### 5.32 `VEC_CMP`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x07` | **阶段**：`P2` (Core) | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`，`FLAGS[4] = src1_scalar`，`FLAGS[5] = rsvd(0)`；`DST[2:0] = cmp_op`（见 3.3 节），`DST[15:3] = rsvd(0)`；`SRC0/SRC1[15:0] = l1_or_sreg`。
- **作用与译码契约**：逐元素比较 `SRC0` 与 `SRC1`，将结果布尔位图写入专用寄存器 **`V_MASK`**（仅由紧随的 `VEC_SEL` 消费，不影响任何其他 `VEC_*` 指令）。

### 5.33 `VEC_SEL`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x08` | **阶段**：`P2` (Core) | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`，`FLAGS[4] = src1_scalar`，`FLAGS[5] = invert_mask`；`DST/SRC0/SRC1[15:0] = l1_or_sreg`。
- **作用与译码契约**：读取 **`V_MASK`** 执行无分支条件选择 `DST = (mask ^ invert_mask) ? SRC0 : SRC1`（服务 Where、LLM Causal Attention `-inf` Mask 与 LeakyReLU/PReLU）。

### 5.34 `VEC_CAST`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x09` | **阶段**：`P1`（`Phase 2A-2` 激活，`CAP_IM2COL`） | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dst_dtype`，`FLAGS[5:4] = round_mode`（`Phase 2A-2` 仅允许 `00 = RNE`、`01 = RTZ`；`10 / 11` 触发 `IRQ_ILLEGAL_INSN`）；`DST/SRC0[15:0] = l1_or_sreg`（支持 `@AGU`）；`SRC1[3:0] = src_dtype`，`SRC1[4] = sat_en`，`SRC1[15:5] = rsvd(0)`（非零触发 `IRQ_ILLEGAL_INSN`）。
- **`Phase 2A-2` 转换矩阵与位精确语义**：锁定 `{INT8 (0x0), UINT8 (0x1), INT16 (0x2), INT32 (0x3), FP16 (0x8)}` 全 `5×5` 互转矩阵（`BF16 / FP32 / Q15 / FP8` 随 `Iter-2B / Gen-2` 增量激活），逐元素规则零歧义如下：
  1. **整数 → 整数**：先按源类型解释为精确有符号整数 $v \in \mathbb{Z}$（`UINT8` 零扩展、其余符号扩展；同宽或扩宽恒无损）。缩窄或符号变换时，`sat_en = 1` 钳位至目标闭区间（`INT8: [-128, 127]`、`UINT8: [0, 255]`、`INT16: [-32768, 32767]`、`INT32: [-2^{31}, 2^{31}-1]`）；`sat_en = 0` 截取补码低位 `v & ((1 << dst_bits) - 1)`。
  2. **整数 → `FP16`**：`INT8 / UINT8` 在 `[-128, 255]` 内全值域 100% 精确无损；`INT16 / INT32` 按 `round_mode` 舍入至 IEEE-754 `FP16`（零恒编码 `+0.0 = 0x0000`）：
     - `round_mode = RNE (0)`：标准偶舍入，超界拐点为 $|v| \ge 65520$（`65504` 与 `65536` 精确中点）；`sat_en = 1` 钳位至最大有限值 `±65504.0 (0x7BFF / 0xFBFF)`，`sat_en = 0` 按 IEEE-754 输出 `±Inf (0x7C00 / 0xFC00)`；
     - `round_mode = RTZ (1)`：向零截断尾数，按 IEEE-754 规则任意超界有限整数 $|v| > 65504$ 无论 `sat_en` 取值均向零截断至 `±65504.0 (0x7BFF / 0xFBFF)`，不产生 `±Inf`。
  3. **`FP16` → 整数**：IEEE-754 特殊值统一锁定为 **`±0.0 → 0`**、**`NaN → 0`**（规范化安全零，零异常）、**`+Inf → dst_max`**、**`-Inf → dst_min`**。有限值 $x$ 先按 `round_mode` 舍入为精确整数 $n \in [-65504, +65504]$（`RNE` 向最近偶数，`RTZ` 向零截断小数），再按 `sat_en = 1` 钳位至 `[dst_min, dst_max]` 或 `sat_en = 0` 取低 `dst_bits` 位补码截断。
- **跨位宽行步长、标量模式与异常约束**：`CSR_VEC_SHAPE.row_bcast_en` 必须为 `0`（否则 `IRQ_ILLEGAL_INSN`）。当 `row_stride_lines == 0` 时，源与目的分别自动推导各自紧凑行步长 $S_{\text{src}} = \lceil \text{vec\_len} \cdot B_{\text{src}} / 32 \rceil$ 与 $S_{\text{dst}} = \lceil \text{vec\_len} \cdot B_{\text{dst}} / 32 \rceil$；当显式 `row_stride_lines != 0` 时双端共用该步长且须满足 `row_stride_lines >= max(S_src, S_dst)`（否则 `IRQ_ILLEGAL_INSN`）。仅当 $B_{\text{src}} == B_{\text{dst}}$ 时允许原地覆盖（`DST == SRC0`），不等宽变换要求源与目的区间互不重叠，尾块由 `exec_strb_c` 精确保护；1-Lane 标量模式下 `FP16` 占用 `S[idx][15:0]`，标量 `FP16` 写回时高 16 位补零（`[31:16] = 16'h0000`，与 `MOVI is_fp16_low = 1` 一致）。

### 5.35 `VEC_QUANT`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x0A` | **阶段**：`P2` (Core) | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`、`CSR_QUANT_0..3`、`CSR_POSTOP_0..3`
- **位域定义**：`FLAGS[3:0] = dst_dtype`，`FLAGS[4] = is_dequant`，`FLAGS[5] = rsvd(0)`；`DST[15:0] = l1_dst`；`SRC0[15:0] = l1_src`；`SRC1[1:0] = quant_cfg_id`，`SRC1[5:2] = src_dtype`，`SRC1[15:6] = rsvd(0)`。
- **作用与译码契约**：L1 内独立量化/反量化（引用 `CSR_QUANT[quant_cfg_id]` 与 `CSR_POSTOP[quant_cfg_id]`），支撑 Per-Token 动态激活量化（如 RMSNorm 输出转 INT8 喂给 W4A8 `MXU_GEMM`）。

### 5.36 `VEC_PERM`
- **编码与归属**：`CLASS=0x8 (VEC)` | `OPCODE=0x0B` | **阶段**：`P2` (Core) | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`，`FLAGS[5:4] = perm_mode`（`0:DEINTERLEAVE, 1:INTERLEAVE, 2:PAIR_SWAP, 3:GROUP_SHUFFLE`）；`DST[15:0] = l1_dst`；`SRC0[15:0] = l1_src`；`SRC1[15:0] = group_or_stride`。
- **作用与译码契约**：向量内奇偶拆并、相邻成对交换与分组重排，服务 Interleaved RoPE、2D-RoPE 与视觉 PixelShuffle。

### 5.37 `VEC_REDUCE`
- **编码与归属**：`CLASS=0x9 (VEC_EXT)` | `OPCODE=0x00` | **阶段**：`P1` *(P2 补 MIN/ARGMAX)* | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`，`FLAGS[4] = acc_to_dst`，`FLAGS[5] = rsvd(0)`；`DST[15:0] = sreg_or_l1_dst`（支持 `@AGU`）；`SRC0[15:0] = l1_src`；`SRC1[3:0] = red_func_id`（见 3.3 节），`SRC1[15:4] = rsvd(0)`。
- **作用与译码契约**：沿 `CSR_VEC_SHAPE.vec_len` 执行树形归约（`SUM/SQSUM` 内部强制 FP32 累加防溢出；`ARGMAX/ARGMIN` 连续输出 `(val, UINT16_idx)`）。`DST` 同样先解引用 `@AGU` 得 `EA`：`EA ∈ [0xF004, 0xF0FF]`（`S4..S255`）时要求 **`CSR_VEC_SHAPE.rows == 1`**（多行归约 `rows > 1` 必须写入 L1，否则触发 `IRQ_ILLEGAL_INSN`），且后续 Issue 级消费者（`LOOP_BEGIN` / `CFG_SET`）须通过 `WAIT_EVENT(PIPE_ISSUE)` 同步后再读；`acc_to_dst=1` 支持跨分块规约累加。
  > 硬件执行走查：见 [微架构详设](../../docs/microarchitecture_core_detail.md) §3.4.1（图 4-6）。

### 5.38 `VEC_TOPK`
- **编码与归属**：`CLASS=0x9 (VEC_EXT)` | `OPCODE=0x20` | **阶段**：`P3` (`CAP_TOPK`) | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`，`FLAGS[4] = largest`，`FLAGS[5] = sorted_out`；`DST[15:0] = l1_out_val_idx`；`SRC0[15:0] = l1_src`；`SRC1[7:0] = K`，`SRC1[15:8] = rsvd(0)`。
- **作用与译码契约**：硬件流式 Top-K 选择，在 `l1_out_val_idx` 中按连续 `(val, UINT16_idx)` 对输出前 `K` 组结果，服务 MoE Router 专家筛选与 LLM Top-K 采样。

### 5.39 `VEC_SFU`
- **编码与归属**：`CLASS=0x9 (VEC_EXT)` | `OPCODE=0x08` | **阶段**：`P1`（`Phase 2A-2` 激活 `INT8/UINT8` 256-entry LUT 模式，`CAP_IM2COL`；`Iter-2B` 激活 `FP16/BF16` 内置函数与二次多项式 LUT） | **管道**：`VEC` (`4`) | **依赖 CSR**：`CSR_VEC_SHAPE`
- **位域定义**：`FLAGS[3:0] = dtype`，`FLAGS[5:4] = rsvd(0)`；`DST[15:0] = l1_or_sreg`（支持 `@AGU`）；`SRC0[15:0] = l1_or_sreg`（支持 `@AGU`）；`SRC1[3:0] = sfu_func_id`（`0..7` 硬件超越函数，`8..15` Custom LUT Bank `0..7`），`SRC1[15:4] = rsvd(0)`。
- **`Phase 2A-2` `INT8 / UINT8` 256-entry 直接查表模式精确契约**：
  1. **零歧义直查公式**：严格复用既有 `VEC_SFU` 编码（零新增指令）。当 `dtype ∈ {INT8 (0x0), UINT8 (0x1)}` 且 `sfu_func_id ∈ [8..15]`（目标 Bank 编号 $b = \text{sfu\_func\_id} - 8 \in [0, 7]$）时，硬件将每个 8-bit 输入元素的原始位模式作为无符号索引 $\text{idx} = \text{uint8}(\text{in}[i]) \in [0, 255]$（`INT8` 补码 `0x00..0x7F` 对应 `0..127`、`0x80..0xFF` 对应 `128..255`；`UINT8` 直接对应 `0..255`），从 `LUT_SRAM` Bank `b` 的前 8 条 32 B Line（`0xE000 + b * 16` 至 `0xE000 + b * 16 + 7`，共 `256 B`）执行 **100% 逐比特直查**：
     $$\text{lut\_line} = \text{0xE000} + b \cdot 16 + (\text{idx} \gg 5), \qquad \text{byte\_in\_line} = \text{idx} \mathbin{\&} \text{5'h1F}$$
     $$\text{out}[i] = \text{LUT\_SRAM}[\text{lut\_line}][\text{byte\_in\_line}]$$
     输出类型与输入 `dtype` 相同（`L1` 尾块经 `exec_strb_c` 精确保护；1-Lane 标量模式下取 `SRC0[7:0]` 查表后 `INT8` 符号扩展、`UINT8` 零扩展写回 `S4..S255`）。该模式可在离线编译器预生成任意一元量化非线性表（`SiLU / HardSwish / GELU / Sigmoid / Mish`），实现 **0-ULP 精确映射**。
  2. **装载同步与异常边界**：软件须通过 `TMA_LOAD_2D` 将 `256 B` 查找表写入 `0xE000 + b * 16` 起始的 8 条连续 Line，并严格遵循 **`TMA_LOAD_2D → SET_EVENT(TMA_LD) → WAIT_EVENT(VEC, consume=1) → VEC_SFU`** 同步序列，严禁省略事件握手造成旧表脏读。在 `Phase 2A-2` 下，若 `dtype ∈ {INT8, UINT8}` 但 `sfu_func_id < 8`，或 `dtype` 落入未激活浮点类型，均立即触发 `IRQ_ILLEGAL_INSN`（零脏写）；`CSR_VEC_SHAPE.row_bcast_en != 0` 亦触发 `IRQ_ILLEGAL_INSN`。
  3. **`LUT_SRAM` 分阶段零返工物理规划（`Phase 2A-2 → Iter-2B`）**：第一性原理算账表明，若 `Phase 2A-2` 仅做 `2 KB` 裁切再于 `Iter-2B` 重做地址译码与 SRAM 宏会引入二次返工；而若直接由单口 `4 KB LUT_SRAM` 逐拍服务多通道随机索引，最坏 `1–2 elems/cyc` 吞吐会使 `YOLOv8s`（~12M `SiLU` 元素）向量耗时反超 `MXU`（~7.0M 拍）并击穿 55% MFU 目标。因此架构锁定 **“全量 `4 KB` 后端存储一次落盘 + `8-Lane` `256 B` 活跃体只读暂存缓冲”**：
     - **`4 KB` 后端 `LUT_SRAM`（`0xE000..0xE07F`，`128 × 256b = 8 Banks × 16 Lines × 32 B`）** 在 `Phase 2A-2` 一次例化到位：ASIC 推断为 `$mem_v2` 宏（约 `15–20 kGE`；`Phase 2A-2` 全核片上主存储为 **`36` 块 `301 KB`**，`Iter-2B` 补齐 `2 KB IBUF_B` 达 **`38` 块 `303 KB`**），KV260 通过 `(* ram_style = "distributed" *)` 映射分布式存储（约 `600 LUTM`，兑现 **`0 BRAM36`**）；8 组 Bank 可同时常驻多层不同量化刻度的 `SiLU` 表零重装，进入 `Iter-2B` 直接复用全部 16 Lines/Bank 承接 `64×8 B` 浮点二次多项式系数，**零地址空间与存储宏返工**；
     - **`8-Lane` `256 B` 活跃体只读暂存缓冲（8 路 `256:1` 字节选通 + `256 B` 缓存，约 `~20–35 kGE`）** 在切换 `sfu_func_id` Bank 或检测到 `TMA_LOAD_2D` 改写当前活跃 Bank 时仅耗 **8 拍** 整表拉入（同 Bank 连续调用 0 拍命中），稳态锁定 **`8 elems/cyc`**（`YOLOv8s` 全网 ~12M 次 `SiLU` 仅耗 `~1.5M` 拍，完全隐藏于 `MXU` `7.0M` 拍计算流水之内，同时规避 16-lane `60–80 kGE` 选通面积税）。
  4. **能力位协同**：`Phase 2A-2` 视觉通路统一由既有 `CSU_CAP_MASK_LO[5] (CAP_IM2COL)` 标识（含 `TMA_LOAD_IM2COL / TMA_RESIZE / VEC_FMA / VEC_CAST / VEC_SFU INT8-UINT8 LUT / PPU_STORE UINT8 & FP16` 出站），不新增指令编码亦不改动 `arch/configs/npu_isa_v1.jsonc` 冻结槽位；`CSU_CAP_MASK_LO[1] (CAP_FP16)` 保持留待 `Iter-2B` 全链路 `FP16` 矩阵与超越计算就绪后置位。

---

## 6. 业界 ISA 对标与算子溯源

### 6.1 裁剪项与 PPA 权衡说明

在端侧 `4T–20T` 严苛的面积与功耗预算下，指令集不能盲目堆砌服务器 GPU 或云端训练加速器的重型特性，而必须围绕规则张量推理负载做精准减法。下表逐项列出本架构主动裁剪的五类业界常见硬件机制、代表对标芯片以及我方替代闭环与边界回退契约：

| 业界常见设计 | 代表架构 | 舍弃理由与边界权衡 |
| :--- | :--- | :--- |
| **核内通用标量 CPU（SU）与独立标量 ALU** | 华为昇腾 Da Vinci（SU）、NVIDIA GPU | 端侧 4T 面积功耗极紧，独立标量核 + I/D-Cache 占用 80–150 KGE；AI 推理 99% 是规则 Tiling 循环，用 **256 个通用标量寄存器 `S0..S255`（复用 Vector 1-lane）+ 4 级 HW Loop + 8 槽 `@AGU`** 替代，不规则逻辑（NMS、Top-P、MoE 专家调度、Audio STFT/FFT）回退 Host CPU |
| **固定 CNN 宏算子指令（`NPU_OP_CONV` / `DWCONV`）** | Arm Ethos-U55/U65/U85、NVDLA | **什么是宏算子**：把整个神经网络算子（如整层 Conv2D、Pooling）焊死成一条大指令和一套固定硬件状态机，发一条指令硬件就自动跑完整层，软件无法干预中间步骤。**为什么不行**：现代 LLM/多模态的核心算子都是细粒度交错流水（例如 FlashAttention 要在 `QK^T`、在线求最大值、`exp`、`ACC_RESCALE` 与 `PV` 之间反复穿插；SwiGLU 要做 `gate * SiLU(up)`；RMSNorm 要做“平方→跨通道归约求和→开方倒数→逐元素乘权重”；RoPE 要把相邻奇偶通道互换再乘 `cos/sin` 旋转），焊死的 Conv/Pool 状态机完全拆不开、拼不出来，遇到这些算子或未来新架构只能打回 Host CPU 跑，导致大量 DDR 往返与延迟崩塌。**本架构做法**：拆成 `TMA + MXU + PPU + VEC` 正交微原语自由拼装；同时放弃专用 DWConv 硬通路，DWConv 用 `TMA_LOAD_IM2COL(Flat) + VEC_FMA` 表达，以少量 DWConv 峰值折中换取更低面积与全网络长期通用性 |
| **训练专用指令（反向转置、随机舍入、AllReduce）** | 昇腾 910、Google TPU v4/v5、Hopper | 聚焦端侧推理（4T–20T），砍掉训练硬件换取更高推理能效，仅在 `CLASS 0xA` 预留编码空间 |
| **硬件 Cache 一致性与通用随机 Load/Store** | GPU（`LD/ST.GLOBAL`）、CPU | 推理访存高度确定，显式多 Bank `L1` + 异步 2D `TMA` 双缓冲比通用 Cache 面积更小、带宽利用率与时序确定性更高 |
| **通用条件分支与跳转（`BEQ/BNE/JMP`）** | 昇腾 SU、GPU | 算子内条件由 `VEC_CMP + VEC_SEL` 无分支谓词执行，循环边界由 `LOOP_BEGIN(cnt==0跳过)` 保护，避免分支预测与流水线冲刷 |

### 6.2 核心 ISA 创新与设计逻辑

1. **`PPU_STORE`“单条执行指令 + CSR 配方开关”正交融合架构（避免后处理指令爆炸）**：
   - **痛点**：矩阵乘出站后通常紧跟一连串后处理（加 Bias、Per-Tensor/Per-Channel/Per-Group 量化、RNE/RTZ 舍入、ReLU/ReLU6/Clamp 激活、可选的 L1 残差相加）。如果按“每种组合开一条指令”的传统思路（如 `PPU_BIAS_RELU`、`PPU_QUANT_RES_ADD`），4 种量化 × 5 种激活 × 2 种残差 × 2 种舍入瞬间产生 **80+ 条指令**，直接撑爆 Opcode 空间且译码逻辑臃肿；反过来如果拆成多条独立指令依次读写 L1，又会平白多出 2–3 倍 L1 带宽开销与延迟。
   - **本架构解法**：把 `PPU` 设计为紧贴 `ACC` 的 **单遍 3 级可编程融合流水线**，ISA 只保留 **1 条核心写回指令 `PPU_STORE`**，具体打开哪些级、用哪套参数全部交给 `CSR_QUANT_0..3`、`CSR_POSTOP_0..3` 与 `CSR_PPU_ATTR` 这组“配方开关”。数据从 `ACC` 流出时一遍过完所有选中的后处理直接落入 L1（**零额外 L1 往返**）；而需要跨元素归约（Softmax/RMSNorm）或查表超越函数（精确 GELU/SiLU）的重型操作坚决不塞进 `PPU`，保持 `PPU` 面积小、1.0 GHz 时序轻松收敛，把复杂非线性统一解耦给 `VEC_EXT`。
2. **`ACC_RESCALE` 为什么必须单独开一条指令？（专治 FlashAttention-2 在线 Softmax 瓶颈）**：
   - **算法机理**：端侧 3B–10B LLM 的长上下文 Attention 若先把完整的 $S = QK^T$ 矩阵落盘，显存和 L1 都会直接爆掉；现代推理必须用 **FlashAttention-2 在线分块 Softmax**。逐块扫描 $K_j, V_j$ 时，每遇到新块 $j$，行最大值可能更新为 $m_{\text{new}} = \max(m_{\text{old}}, \tilde{m}_j)$，此时之前留在累加器 `ACC` 里的未归一化输出 $O_{\text{old}}$ 必须先乘以校正因子 $\alpha = \exp(m_{\text{old}} - m_{\text{new}}) \le 1$，再把当前块的 $P_j V_j$ 叠加上去：
     $$O_{\text{new}} = \text{diag}(\alpha) \cdot O_{\text{old}} + P_j V_j$$
   - **如果没有 `ACC_RESCALE` 会怎样**：$O_{\text{old}}$ 正以 FP32 精度躺在 `ACC`（32 KB）里，而 `MXU` 只支持“往 `ACC` 累加”、不支持“从 L1 把旧中间结果重新灌回 `ACC`”。没有原地缩放指令的话，软件只能先把 $O_{\text{old}}$ 从 `ACC` 刷回 L1（`PPU_STORE`）→ 用 `VEC_MUL` 乘 $\alpha$ → 在 L1 里另辟 FP32 缓冲区手动累加，不仅白白吃掉大量 L1 容量与读写带宽，还把双 Bank `ACC` 的流水优势毁于一旦。
   - **有了 `ACC_RESCALE` 的收益**：`PPU` 直接在 `ACC` 原地读出 $O_{\text{old}}$、按行乘以 L1 里的缩放因子 $\alpha_i$ 后写回同一个 `ACC` Bank（**$O$ 矩阵零 L1/DDR 往返**），紧接着下一拍 `MXU_GEMM(acc_en=1)` 直接在缩放后的 `ACC` 上继续累加 $P_j V_j$，单靠 1 条极小硬件开销的指令就打通了端侧长文本 FlashAttention-2 的全片上闭环。
3. **`@AGU0..7` 透明地址别名 + 硬件乒乓 XOR（`0xEF00–0xEF07`）**：砍掉核内 SU 后，靠 `@AGU` 自动推进外部/坐标偏移并单拍翻转 L1 Ping/Pong，避免编译器展开循环导致指令缓存爆炸。
4. **`TMA_KV_APPEND`（Issue 级同步自增 KV 追加）**：针对 LLM Decode 逐 Token 追加变长 KV，免去每步由 Host CPU 重算地址或改写指令流的延迟与功耗。
5. **`MXU_GEMM` 原生 `gemv_fold` + 随路 `W4A8` 分组反量化**：专治端侧 LLM Decode `M=1` 时的阵列利用率暴跌与 DDR 权重带宽瓶颈。
6. **`CLASS 0x8 (VEC)` 与 `CLASS 0x9 (VEC_EXT)` 双类拆分**：直接映射微架构内部 `Vector ALU`（纯逐元素 SIMD）与 `Vector Reduce/SFU`（跨 lane 归约树 + 超越函数/LUT）两大子单元，译码器 1 拍直分、隔离长延迟路径并留足两类 Opcode 演进空间。

#### 6.2.1 统一编码哲学：什么放独立 Opcode、什么放 `FLAGS`、什么放 `CSR`？

读者常问：“既然 `PPU_STORE` 用了‘1 条执行指令 + CSR 配方开关’，那为什么 `VEC_ADD / SUB / MUL` 或 `TMA_LOAD_2D / IM2COL / TRANSPOSE` 不也合成一条通用指令靠 CSR 切模式？”答案是整套 ISA 严格遵循一把统一的**三级编码标尺**：

| 编码层级 | 适用判据（何时放这里） | 典型指令实例 | 背后硬件与性能账 |
| :--- | :--- | :--- | :--- |
| **① 独立 `OPCODE`** | **逐条高频切换**、属于**扁平互斥单选**，或**操作数（`DST/SRC0/SRC1`）位域语义不同** | `VEC_ADD/SUB/MUL/FMA`；`TMA_LOAD_2D / IM2COL / RESIZE / TRANSPOSE / KV_APPEND` | ① **防发射带宽腰斩**：Softmax/RMSNorm 里每条向量指令都在换运算，Conv2D 循环里每轮交替发射 `TMA_LOAD_IM2COL`（搬特征图）与 `TMA_LOAD_2D`（搬权重），若靠 CSR 切换，每条指令前都要多插一条 `CFG_SETI`，指令数翻倍；② **决定译码语义**：`TMA_LOAD_2D` 的 `SRC0` 是 DDR 偏移、`IM2COL` 是 `(out_pix_tile, ic_off)`、`TRANSPOSE` 是片上 L1 地址、`KV_APPEND` 要读并自增 `S[seq_pos]`，译码器必须直接看 `OPCODE` 才能解析操作数；③ 6-bit `OPCODE`（64 槽）空着不用白不用，零额外开销 |
| **② 指令内 `FLAGS` 子功能号** | **同一种操作数格式**、**同属一个硬件子单元**，但有 4–16 种细分函数且常高频切换 | `VEC_REDUCE`（`SUM/SQSUM/MAX/MIN/ARGMAX/ARGMIN`）；`VEC_SFU`（`EXP/RECIP/RSQRT/LOG/SILU/GELU/SIGMOID/TANH`） | 折中甜点：既不用把 14 个数学函数铺成 14 个大 Opcode，又不用像 CSR 那样多发 `CFG_SETI`，单条 64-bit 指令零开销完成切换 |
| **③ `Shadow CSR`（配方/形状）** | **整层/整循环极低频切换（高复用）**，且属于**多维正交组合爆炸**或**宽参数超过 64-bit** | `PPU` 的 `CSR_QUANT / POSTOP / PPU_ATTR`；`TMA` 的 2D 步长与 Im2Col 核参数；`MXU` 的 `M/N/K` 维度；`VEC` 的 `CSR_VEC_SHAPE` | 在层开头写 1–3 条 `CFG_SETI`，后续几百个 Tile 循环全部免费复用（均摊开销趋近于 0），彻底消灭 80+ 组合指令爆炸并装下 120–200 bit 宽描述符 |

#### 6.2.2 ISA 底层骨架逐点推导：指令位宽、异步同步与统一地址空间

除了上述编码分层，本指令集还有 3 个最底层的骨架拍板，背后都有明确的硬件与软件权衡：

1. **为什么指令定长 `64-bit`，而不是 `32-bit`、`128-bit` 或变长指令？**
   - **淘汰 `32-bit`**：NPU 指令需要同时给出 `DST / SRC0 / SRC1` 三个片上张量地址（每个至少 16-bit），`32-bit` 连两个地址都装不下，只能被迫退化成隐式累加器或每次运算前狂写地址寄存器，指令条数暴涨 2–3 倍。
   - **淘汰 `128-bit` 与变长指令**：`128-bit` 虽然能塞进更多参数，但会让 `4 KB InstFIFO` 的有效容量直接腰斩（从 512 条掉到 256 条）、取指带宽与功耗翻倍，而且绝大多数 `VEC / MXU / EVENT` 指令根本用不完 128-bit；变长指令则需要前端加复杂的移位拼接与多拍对齐译码器，得不偿失。
   - **拍板 `64-bit` 定长**：刚好完美放下 **`4b CLASS + 6b OPCODE + 6b FLAGS + 3×16b 操作数`**（执行类），以及 **`4b CLASS + 6b OPCODE + 6b CSR_ID + 48b IMM48`**（配置类），单拍零气泡译码、取指对齐最干净。

2. **为什么同步机制选 `16×4-bit 计数事件信号量（SET_EVENT / WAIT_EVENT）`，而不是硬件全乱序自动计分板，也不是 1-bit Flag？**
   - **淘汰硬件自动乱序计分板（CPU Tomasulo 式）**：CPU 只需比较 5-bit 标量寄存器号是否冲突；而 NPU 操作的是 **2D/3D 片上 L1 张量区域**，硬件要动态判断 `TMA_LD` 正在写的 2D 矩形是否与 `MXU` 或 `VEC` 要读的区间重叠，地址区间比较电路极贵且极易出 corner-case Bug。既然 AI 算子的访存地址在编译期 100% 已知，把依赖解析交给编译器（`3.2c`）显式插事件是最省面积也最确定的方案。
   - **淘汰 1-bit Flag（二值标志位）**：在双缓冲（Ping-Pong）或多级深流水下，如果生产者比消费者快 2 轮，1-bit Flag 的第二次置位会直接覆盖第一次（丢失令牌），导致死锁或数据踩踏。
   - **拍板 `16×4-bit` 计数信号量**：只需 `16 × 4 = 64` 个触发器（面积几乎为 0），支持单事件最多累积 15 个在途令牌，满 15 自动硬件反压（置位 `EVENT_OVF` 告警不丢令牌），既天然支撑深流水生产-消费解耦，又能让编译器静态验证 `#SET == #WAIT` 守恒、彻底杜绝运行时死锁。

3. **为什么 L1 用 `32B/Line` 编址，且把 `L1 / ACC / LUT / @AGU / S0..S255` 统一放进同一张 16-bit 地址空间？**
   - **为什么按 `32B/Line`（而非按字节）编址**：如果 16-bit 操作数按字节寻址，最大只能覆盖 `64 KB`，远远装不下 `256 KB`（Gen-1）乃至 `512 KB–1.5 MB`（Gen-2）L1；若把操作数扩宽到 20–24 bit，就会直接撑爆 64-bit 定长指令。按 `32B/Line` 编址（硬件内部左移 5 位 `addr << 5` 零逻辑开销还原字节地址）既让 16-bit 轻松覆盖 **2 MB 空间**，又天然契合硬件 32B/Line Bank 粒度。
   - **为什么要把 `ACC / LUT / @AGU / S0..S255` 统一映射到同一张 16-bit 地址空间**：统一编址后，所有计算和搬运指令的操作数格式完全一致——最直接的大收益是当 `VEC_ADD / SUB / MUL / CMP` 的操作数地址落在 `S0..S255`（`0xF000–0xF0FF`）时，硬件自动退化为 **1-lane 标量运算**，直接省掉一整套独立的标量 ALU 指令集！

### 6.3 指令来源与算法网络映射

本指令集的 39 条原语均由具体端侧视觉、语音与大语言模型核心算子反向推导而来，确保没有任何一条悬空冗余指令，也没有任何一个主流 Transformer/CNN 主干算子被迫切碎回退 CPU。下表给出各指令家族与业界成熟加速器的对标关系及其承载的具体算法网络边界：

| 指令家族 | 业界对标 | 驱动它的具体算法网络与算子需求（含明确边界） |
| :--- | :--- | :--- |
| **`CFG_SETI` / `CFG_SET` / `MOVI`** | 昇腾 `set_fmatrix/set_deqscale` SPR、Arm Ethos-U `NPU_SET_*`、RISC-V CSR/MOVI | 统一配置 6-bit 分组 Shadow CSR 与通用标量寄存器 `S0..S255`，解决单条 64b 指令装不下 200b 描述符的问题 |
| **`TMA_LOAD_2D` / `TMA_STORE_2D`** | 昇腾 MTE2/3、TPU DMA、Gemmini `mvin/mvout` | 全网络（CNN/ViT/LLM）DDR/L2 ↔ L1 异步 2D 分块搬运与双缓冲掩盖访存延迟 |
| **`TMA_LOAD_IM2COL`** | 昇腾 `load_cbuf_to_ca` (Img2Col)、Gemmini | **Vision CNN & Audio**（ResNet/YOLO/UNet/Whisper）：随路滑窗与补零，覆盖 `K≤16` 的 Conv2D/1D/Deconv/DWConv（Conformer `K=31` 大核由编译器拆分为两段 `K≤16` 累加） |
| **`TMA_COPY_L1` / `TRANSPOSE` / `RESIZE`** | 昇腾 MTE1、Ethos-U Resize | **YOLO FPN / UNet Upsample**（插值）、**Attention $K^T$ / Swin**（转置）、**Concat/Slice/NeoX RoPE**（片上切片拼接） |
| **`MXU_GEMM`** | 昇腾 `mad`、TPU `MXU`、NVIDIA `MMA` | 全网络 90%+ 算力核心：Conv 展开 GEMM、ViT/LLM 的 QKV/O/FFN 投影与 Attention $QK^T / PV$ |
| **`PPU_STORE`** | 昇腾 `FixPipe`、Ethos-U Post-op | **所有量化与残差网络**：`ACC` 融合 Bias、Per-Ch/Grp 量化、ReLU/Clamp 与残差累加写回 L1 |
| **`VEC_ADD..ABS` / `CMP` / `SEL`** | 昇腾 Vector、TPU VPU、GPU Predication | **LLM & ViT & CNN**：SwiGLU、RoPE、DWConv、Residual Add、Online Softmax、Causal `-inf` Mask、Where、LeakyReLU |
| **`VEC_CAST` / `VEC_QUANT` / `VEC_PERM`** | 昇腾 `vconv`、ARM/RVV Permute | **W4A8 Per-Token 动态量化**、混合精度互转、**Interleaved/2D-RoPE / PixelShuffle** 通道重排 |
| **`VEC_REDUCE` / `VEC_SFU`** | 昇腾 `vcadd/vexp`、TPU VPU、NVIDIA SFU | **RMSNorm/LayerNorm/GroupNorm**（`SQSUM/SUM + RSQRT`）、**Softmax**（`MAX + EXP + SUM + RECIP`）、**SiLU/GELU/Sigmoid/Tanh/Log**、**Argmax** |
| **`SET_EVENT` / `WAIT_EVENT` / `BARRIER`** | 昇腾 `set_flag/wait_flag`、GPU `bar.sync` | 5 条异步流水线细粒度双缓冲同步及 Gen-2 4 核跨核内存一致屏障 |
| **`TMA_GATHER/SCATTER` / `VEC_TOPK`** *(P3 Ext)* | GPU Gather/Scatter、MoE Router | **Gen-2 演进**：Paged KV-Cache 离散页抓取、LLM Top-K 筛选与 MoE Token 分发聚合（跨专家调度交 Host CPU） |

---

## 7. 典型汇编走查与冻结契约

### 7.1 入门示例：INT8 Linear + ReLU

在进入双缓冲循环编排之前，本节先用最直观的**单块全连接层 `Y = ReLU(Quant(X × W + Bias))`**（输入 `X[16×64]`、权重 `W[64×16]`、输出 `Y[16×16]`，全 INT8）展示一段真实可执行的 21 条最小闭环指令流。通过该算例可以清晰看到前端 `CFG_SETI` 快照配置与 `TMA_LD → MXU → PPU → TMA_ST` 四条异步执行管道如何借 `EVT[0..2]` 信号量首尾咬合：

```asm
// ── 前置条件：Host Runtime 已通过 CSU MMIO 填好外部 DDR 基址 ──
// EXT_BASE_0 = 权重池 W+Bias 首地址；EXT_BASE_4 = 输入 X 首地址；EXT_BASE_5 = 输出 Y 首地址

// [阶段 1：配置参数] 把搬运形状、矩阵维度、后处理开关写入 Shadow CSR
01: CFG_SETI    CSR_TMA_LD_SHAPE,  {rows=16, row_bytes=64, pad_val=0}
02: CFG_SETI    CSR_TMA_LD_STRIDE, {ext_stride_B=64, l1_stride_lines=2}
03: CFG_SETI    CSR_MXU_SHAPE,     {M_tiles=1, N_tiles=1, K_tiles=8, wgt_dtype=INT8}
04: CFG_SETI    CSR_QUANT_0,       {gran=PerTensor, scale=0x3800, shift=8, zp=0}
05: CFG_SETI    CSR_POSTOP_0,      {res_add_en=0, round=RNE, act=RELU, clamp=[-128,127]}
06: CFG_SETI    CSR_PPU_ATTR,      {quant_id=0, postop_id=0, dst_stride=0}
07: CFG_SETI    CSR_TMA_ST_SHAPE,  {rows=16, row_bytes=16, pad_val=0}
08: CFG_SETI    CSR_TMA_ST_STRIDE, {ext_stride_B=16, l1_stride_lines=1}

// [阶段 2：搬入数据] 从 DDR 把输入 X、权重 W、偏置 Bias 搬进片上 L1，并在完成后发事件 EVT[0]
09: TMA_LOAD_2D dst=0x0000, src0=0,    src1=0, flags=base4       // DDR(X)    -> L1 0x0000
10: TMA_LOAD_2D dst=0x0040, src0=0,    src1=0, flags=base0       // DDR(W)    -> L1 0x0040
11: TMA_LOAD_2D dst=0x0080, src0=1024, src1=0, flags=base0       // DDR(Bias) -> L1 0x0080
12: SET_EVENT   src_pipe=TMA_LD, mask=(1<<0)                     // TMA_LD 搬完后给 EVT[0] +1

// [阶段 3：矩阵计算] MXU 等到 EVT[0] 后自动从 L1 预取进 IBUF 并累加到 ACC_BANK0
13: WAIT_EVENT  dst_pipe=MXU, consume=1, mask=(1<<0)             // MXU 等数据到齐，消费 EVT[0]
14: MXU_GEMM    dst=ACC_BANK0, src0=0x0000, src1=0x0040, flags=INT8|acc_en=0
15: SET_EVENT   src_pipe=MXU, mask=(1<<1)                        // MXU 算完后给 EVT[1] +1

// [阶段 4：融合后处理] PPU 等到 EVT[1] 后，从 ACC 读出，单遍完成 +Bias -> 量化 -> ReLU -> 写回 L1
16: WAIT_EVENT  dst_pipe=PPU, consume=1, mask=(1<<1)             // PPU 等矩阵乘算完
17: PPU_STORE   dst=0x00A0, src0=ACC_BANK0, src1=0x0080, flags=out_INT8|bias_en
18: SET_EVENT   src_pipe=PPU, mask=(1<<2)                        // PPU 写完 L1 后给 EVT[2] +1

// [阶段 5：写出结果并停机] TMA_ST 等到 EVT[2] 后把最终 Y 写回 DDR，随后 HALT 通知 Host CPU
19: WAIT_EVENT  dst_pipe=TMA_ST, consume=1, mask=(1<<2)          // TMA_ST 等结果进 L1
20: TMA_STORE_2D dst=0, src0=0x00A0, src1=0, flags=base5         // L1 0x00A0 -> DDR(Y)
21: HALT        code=0                                           // 排空全部管道并拉高中断
```

**表 7-1：上述 21 条指令逐条执行逻辑速查**

| 行号 | 指令 | 执行管道 | 这条指令在做什么（功能简述） |
| :---: | :--- | :---: | :--- |
| `01–02` | `CFG_SETI (TMA_LD)` | Issue | 告诉 `TMA_LD` 搬运工：接下来要搬的矩阵有 16 行、每行 64 字节，DDR 换行跳 64B，L1 换行跳 2 个 32B Line |
| `03` | `CFG_SETI (MXU)` | Issue | 告诉 `MXU` 矩阵乘引擎：这次算 `1×1` 个输出块（`16×16`），内维 `K` 有 8 个微块（`8×8=64`），权重是 INT8 |
| `04–06` | `CFG_SETI (QUANT/POSTOP/PPU)` | Issue | 给 `PPU` 设好后处理配方：用 0 号量化槽（Scale+移位）和 0 号后处理槽（开启 ReLU + INT8 截断），不开残差加 |
| `07–08` | `CFG_SETI (TMA_ST)` | Issue | 告诉 `TMA_ST` 写出工：最后写回 DDR 的结果是 16 行、每行 16 字节 |
| `09–11` | `TMA_LOAD_2D` ×3 | `TMA_LD` | 连续发出 3 个异步搬运请求，把 DDR 里的输入 `X`（`base4`）、权重 `W`（`base0+0`）和 `Bias`（`base0+1024`）搬进 L1 指定位置 |
| `12` | `SET_EVENT (EVT0)` | `TMA_LD` | 在 `TMA_LD` 队列末尾插一块“打卡牌”：等上面 3 个搬运全部落进 L1 后，把 0 号事件计数器加 1 |
| `13` | `WAIT_EVENT (EVT0)` | `MXU` | `MXU` 停在原地等 0 号事件亮灯（防止读到还没搬完的脏数据），亮灯后消耗掉计数继续往下走 |
| `14` | `MXU_GEMM` | `MXU` | 核心矩阵乘！指令只给 L1 地址，`MXU` 硬件自动把 `X` 和 `W` 预取进 `IBUF_A/B`、算完 `16×64 × 64×16`，结果先清空（`acc_en=0`）再累加进 `ACC_BANK0` |
| `15` | `SET_EVENT (EVT1)` | `MXU` | `MXU` 算完最后一块并写进 `ACC_BANK0` 后，把 1 号事件计数器加 1，通知下游 `PPU` 可以接手 |
| `16–17` | `WAIT_EVENT` + `PPU_STORE` | `PPU` | `PPU` 等到 1 号事件后，把 `ACC_BANK0` 里的 INT32 累加值流式读出，顺手加上 `L1 0x0080` 的 Bias、量化成 INT8、做完 ReLU，写到 `L1 0x00A0` |
| `18–20` | `SET/WAIT_EVENT` + `TMA_STORE_2D` | `PPU`/`TMA_ST` | 等 `PPU` 写完 L1（2 号事件），`TMA_ST` 把 `L1 0x00A0` 里的最终结果 `Y` 写回 DDR（`base5`） |
| `21` | `HALT` | All / CSU | 等上面 5 条管道彻底清空、DDR 写入全部收到 AXI `BRESP` 确认后，拉高 `irq_out` 中断通知 Host CPU“活干完了” |

> **一图看懂真实多算子子图怎么拼**：如果后面紧接着还有第二层 `Linear2`，编译器根本不会在第 20 行写回 DDR 并 `HALT`——而是把第 17 行的 `L1 0x00A0` 直接喂给下一层的 `MXU_GEMM`（放得进 L1 时零 DDR 往返），或者写到 `base1`（Activation Arena）后紧接着发起下一层的 `TMA_LOAD_2D`，整条子图上百层跑完才在最后放唯一一条 `HALT`。

### 7.2 进阶示例：W4A8 Conv2D 双缓冲循环

当单层输入通道或特征图尺寸超出单块片上缓冲预算时，编译器利用 `LOOP_BEGIN/LOOP_END` 与 `@AGU0..5` 的 `pp_xor` 硬件异或翻转构建零气泡 Ping-Pong 双缓冲流水。下面展示一段 `640×640×64` `W4A8 Conv2D` 的完整三段式汇编序列（Prologue 预热两块 → 稳态硬件循环重叠 `TMA_LOAD_IM2COL/2D` 与 `MXU_GEMM(acc_en=1)` → Epilogue 排空末块并经 `PPU_STORE + TMA_STORE_2D` 落盘）：

```asm
// 0. 外部基址绑定由 Host Runtime 在按门铃前通过 CSU MMIO（CSU_EXT_BASE_0/1/2）完成：
//    base0 = FMAP_DDR_48B, base1 = WGT_DDR_48B, base2 = OUT_DDR_48B（Core 指令流禁止写 G0）

// 1. 写入编译器归属的 Shadow CSR（G1–G6；汇编器支持伪指令别名，底层统一编码为 CFG_SETI）
CFG_SETI          CSR_TMA_LD_STRIDE, {fmap_ext_off32=0, l1_stride_lines=0}
CFG_SETI          CSR_IM2COL_FMAP,   {layout=NHWC, dtype=INT8, in_h=640, in_w=640, in_c=64}
CFG_SETI          CSR_IM2COL_KERNEL, {deconv=0, dil_hw_m1=(0,0), khw_m1=(2,2), shw_m1=(0,0), pad=(1,1,1,1)}
CFG_SETI          CSR_IM2COL_TILE,   {out_w=640, oh_start=0, ow_start=0, out_pix_cnt_m1=15, ic_tile_bytes_m1=63}
CFG_SETI          CSR_WGT_DEQUANT,   {sym=1, dtype=FP16, grp_log2=6, scale=L1_SCALE}
CFG_SETI          CSR_MXU_SHAPE,     {sparse=0, gemv_fold=0, wgt=INT4, M_tiles=1, N_tiles=4, K_tiles=8}
CFG_SETI          CSR_QUANT_0,       {scale_fp16=0, gran=PerCh, shift=16, scale=L1_OUT_SCALE, zp=L1_OUT_ZP}
CFG_SETI          CSR_POSTOP_0,      {res_add_en=0, round=RNE, act=RELU, clamp_max=127, clamp_min=-128}
CFG_SETI          CSR_PPU_ATTR,      {res_l1=0, dst_stride=0, res_dtype=INT8, postop=0, quant=0}
CFG_SETI          CSR_TMA_ST_SHAPE,  {rows=16, row_bytes=64, pad_val=0}
CFG_SETI          CSR_TMA_ST_STRIDE, {ext_stride_B=OUT_ROW_STRIDE_B, l1_stride_lines=2}
CFG_SETI          CSR_TMA_ST_ATTR,   {st_dtype=INT8}

// 配对 Ping/Pong AGU：稳态循环第 0 轮起 Load 写 Ping（Chunk 2）、MXU 算 Pong（Chunk 1）
AGU_INIT          slot=0, mode=L1,  pp_xor=0x1000, init_l1=L1_PING_A, pp_lvl=0b0001
AGU_INIT          slot=1, mode=L1,  pp_xor=0x1000, init_l1=L1_PONG_A, pp_lvl=0b0001
AGU_INIT          slot=2, mode=L1,  pp_xor=0x1000, init_l1=L1_PING_B, pp_lvl=0b0001
AGU_INIT          slot=3, mode=L1,  pp_xor=0x1000, init_l1=L1_PONG_B, pp_lvl=0b0001
AGU_INIT          slot=4, mode=EXT, init_addr=(2 * WGT_K_TILE_BYTES)
AGU_INIT          slot=5, mode=L1,  pp_xor=0,      init_l1=(2 * K_TILE_IC)
AGU_STEP          slot=4, lvl=0, signed_step=WGT_K_TILE_BYTES
AGU_STEP          slot=5, lvl=0, signed_step=K_TILE_IC

// 2. Prologue：预取 Chunk 0→Ping、并发预取 Chunk 1→Pong，并执行首块 MXU_GEMM（acc_en=0 清零 ACC）
TMA_LOAD_IM2COL   dst=L1_PING_A, oh_off=0, ic_tile_off=0, flags=base0|pad|mxu_layout
TMA_LOAD_2D       dst=L1_PING_B, src0=0, src1=0, flags=base1
SET_EVENT         src_pipe=TMA_LD, mask=(1<<0)
WAIT_EVENT        dst_pipe=MXU,   consume=1, mask=(1<<0)
TMA_LOAD_IM2COL   dst=L1_PONG_A, oh_off=0, ic_tile_off=K_TILE_IC, flags=base0|pad|mxu_layout
TMA_LOAD_2D       dst=L1_PONG_B, src0=0, src1=WGT_K_TILE_BYTES, flags=base1
SET_EVENT         src_pipe=TMA_LD, mask=(1<<0)
MXU_GEMM          dst=ACC_BANK0, src0=L1_PING_A, src1=L1_PING_B, flags=INT8|acc_en=0|mix_wgt
SET_EVENT         src_pipe=MXU,   mask=(1<<1)

// 3. 稳态硬件循环（Chunk 1 .. K_CHUNKS-2）：MXU 算当前块，同时 TMA_LD 预取下一块
LOOP_BEGIN        lvl=0, dyn=0, cnt=(K_CHUNKS-2), end_pc_off=8
  WAIT_EVENT      dst_pipe=MXU,   consume=1, mask=(1<<0)
  WAIT_EVENT      dst_pipe=TMA_LD, consume=1, mask=(1<<1)
  TMA_LOAD_IM2COL dst=@AGU0, oh_off=0, ic_tile_off=@AGU5, flags=base0|pad|mxu_layout
  TMA_LOAD_2D     dst=@AGU2, src0=@AGU4, src1=0, flags=base1|use_agu
  SET_EVENT       src_pipe=TMA_LD, mask=(1<<0)
  MXU_GEMM        dst=ACC_BANK0, src0=@AGU1, src1=@AGU3, flags=INT8|acc_en=1|mix_wgt
  SET_EVENT       src_pipe=MXU,   mask=(1<<1)
LOOP_END          lvl=0, agu_update_mask=0b0011_1111

// 4. Epilogue：排空末轮残余 EVT[1] WAR 令牌 → 末块 MXU_GEMM → PPU 后处理 → TMA_ST 写回 → HALT
WAIT_EVENT        dst_pipe=TMA_LD, consume=1, mask=(1<<1)
WAIT_EVENT        dst_pipe=MXU,   consume=1, mask=(1<<0)
MXU_GEMM          dst=ACC_BANK0, src0=@AGU1, src1=@AGU3, flags=INT8|acc_en=1|mix_wgt
SET_EVENT         src_pipe=MXU,    mask=(1<<2)
WAIT_EVENT        dst_pipe=PPU,   consume=1, mask=(1<<2)
PPU_STORE         dst=L1_OUT, src0=ACC_BANK0, src1=L1_BIAS, flags=out_INT8|bias_en
SET_EVENT         src_pipe=PPU,   mask=(1<<3)
WAIT_EVENT        dst_pipe=TMA_ST,  consume=1, mask=(1<<3)
TMA_STORE_2D      dst=OUT_OFF_HI, src0=OUT_OFF_LO, src1=L1_OUT, flags=base2
HALT              notify_host=1, code=0
```

### 7.3 冻结契约

1. **规格冻结**：本文件定义的 **39 条 64-bit 指令精确位域**、**四层寄存器编程模型与 6-bit 分组 CSR（32 定义 + 32 预留）**、全局枚举与硬件中断/并发契约，确认后将 1:1 机械生成全栈唯一机器可读真源 `arch/configs/npu_isa_v1.jsonc`。
2. **并行设计与分阶段实现**：冻结后优先以 **`P1`（23 条）** 为首批目标（同时预留 `P2/P3` 槽位），并行推进硬件 **MAS RTL 详细设计**、**端到端 NPU 编译器**与独立 **QA 测试设计**。
