# Host CPU Runtime 与 HAL 模块详设（`p1_runtime_hal_lld.md`）

**表 0-1：模块契约速查卡**

| 属性项 | 冻结契约值 / 规范引用 |
| :--- | :--- |
| **模块与席位** | `3.3 Host CPU Runtime & HAL`（Wave 3 L3 详设，零固件薄 C Runtime） |
| **上游真源** | [软件设计总纲 §4.4](../../../docs/software_design_master.md#44-phase-2a-2-视觉-cnn-与-256-entry-lut-跨阶段协同契约)、[Global CSU 2.1a](../../../rtl/docs/2.1a_frontend_csu_lld.md)、[P1 引脚清单](../../../rtl/docs/p1_mas_pinlist.md)、[NPU ISA v1](../../../arch/specs/npu_isa_v1.md)、[编译器总览 3.2](../../compiler/docs/3.2_compiler_overview_lld.md)、[.npub 详设 3.2c](../../compiler/docs/3.2c_codegen_npub_lld.md) |
| **冻结公开头** | `sw/runtime/include/npu_hal.h`（6 个公开 C API + 8 原语 `npu_hal_ops_t`） |
| **内部头文件** | `sw/runtime/core/npub_loader.h`（`128 B` 双 CRC32 + `SW-ECO-03`）、`sw/runtime/hal/npu_pv_ipc.h`、`sw/runtime/hal/npu_sim_bridge.h` |
| **控制/数据面** | `Global CSU` MMIO `0xA000_0000`（`64 KB`，`/dev/uio0`）；48-bit DMA 8 槽（`EXT_BASE[0..7]`） |
| **双构建产物** | `sw/runtime/Makefile`：`lib_mac`（`PV`+`Sim`）与 `lib_kv260 / lib_kv260_so`（`Uio`+`PV`，无 QEMU） |
| **下游验证** | [测试总纲](../../../docs/test_design_master.md)、[QA 详设 4.4](../../../verif/docs/4.4_sys_e2e_qa_lld.md)、`./sw/runtime/build/npu_mlp_smoke --help` |

本模块位于 Host CPU 侧，负责将编译器生成的静态 `.npub` 镜像安全装载至 48-bit 物理连续 DMA 空间，并通过最小正交 `npu_hal_ops_t` 原语驱动 `PVBackend`、`SimBackend` 与 `LinuxUioBackend`。本详设严格遵循 [软件设计总纲](../../../docs/software_design_master.md) 与 [Global CSU 2.1a](../../../rtl/docs/2.1a_frontend_csu_lld.md) 冻结契约，不引入运行期图编译或板载 MCU 固件，且禁止后端特定宏渗透进核心层。

---

## 1. 架构定位与多态分层

### 1.1 路线选型对比与可量化反转条件

在确定“零固件薄 C Runtime + 8 原语作业级 HAL + 无 QEMU 双产物构建”前，须与业界主流嵌入式及 NPU 运行时路线进行客观权衡。各路线在冷启动、握手开销、多租户隔离与首期复杂度上存在明确取舍。

**表 1-1：嵌入式 / NPU 运行时架构路线客观对比**

| 架构路线 | 代表方案 | 运行期编译/FW | 单次握手开销 | 多租户隔离 | 首期复杂度 | 适配结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **重型运行期图编译** | TensorRT/QNN | 强（JIT/融合） | `10~50 μs` | 依赖 KMD | 极高 | 不采用：`.npub` 已静态编译 |
| **Host + 板载 MCU 固件** | CANN/Ethos-U | 含板载 FW | 极低（批处理） | 逻辑队列级 | 高 | 不采用：首期无板载 MCU |
| **首期直上重型 KMD** | DRM + IOMMU | 无 | 中（ioctl） | 强（页表级） | 高 | 延后：多租户阶段切换 |
| **零固件薄 C + 8 原语 HAL** | UIO/CMA→DRM | 无（纯静态） | `1~5 μs` | 弱（单进程） | 极低 | **首期冻结采用** |

本方案设定两条**可量化反转条件**：其一，当子图切碎至 `< 30 μs` 时，单次 MMIO+IRQ 握手（`1~5 μs`）占比将从 `> 200 μs` 子图的 `< 2.5%`（LLM Decode `< 0.02%`）恶化至 `15%~30%+`，触发向批处理命令队列演进；其二，当部署从受控单进程嵌入式容器转为不可信多租户并发共享 NPU 时，用户态 UIO 无法提供页表级隔离，触发切换至 Linux `drivers/accel/` DRM + SMMU/IOMMU 内核驱动（依靠 8 原语与 `dmabuf_fd` 预留实现上层零重写）。

### 1.2 分层多态架构与双产物构建边界

Runtime 分为 L1 公开契约层（`npu_hal.h`）、L2 核心层（`npu_runtime.c`、`npub_loader.h`）、L3 抽象硬件层（`npu_hal_ops_t`、`csu_mmio_helper.c`）与 L4 三后端多态层。通过双产物构建剔除 QEMU 层，确保 macOS 开发机与 KV260 实板共用完全一致的状态机与零信任校验。

![Host Runtime 与 8 原语 HAL 三后端多态架构](../../../docs/assets/runtime_hal_polymorphic_arch.svg)

**图 1-1：Host C Runtime 与 8 原语 HAL 三后端多态架构（展示 `lib_mac` 与 `lib_kv260 / .so` 双产物构建及隔离边界）。**

`lib_mac` 面向研发与 CI，包含 `PVBackend`（`npu_pv_ipc.h` 管道与 `inproc=1` 零拷贝回调）及 `SimBackend`（`npu_sim_bridge.h` Verilator RTL 周期仿真）。`lib_kv260 / lib_kv260_so` 面向 `aarch64` KV260 实板，包含 `LinuxUioBackend`（`/dev/uio0` + CMA/`udmabuf0`）与板端调试用 `PVBackend`。

---

## 2. 零信任 `.npub` 加载与全 8 槽 DMA 物理围栏

### 2.1 `128 B` 头部解析、`SW-ECO-03` 与三轴协商

C 侧 `.npub` 解析头位于 **`sw/runtime/core/npub_loader.h`**（`NPUB_HEADER_SIZE = 128u`），完整逐字节偏移表唯一参照 [.npub 详设 3.2c](../../compiler/docs/3.2c_codegen_npub_lld.md)。按 **`SW-ECO-03`** 契约，原 `0x58–0x7F` `reserved[40]` 的前 `24 B`（小端偏移 **`0x58–0x6F`**）规范化为 **`uint64_t ext_io_min_bytes[3]`**（余 `0x70–0x7F` `16 B` 保留置零），依次对应 `Slot 4 input0_min_bytes`、`Slot 5 output_min_bytes` 与 `Slot 7 ext7_min_bytes`；加载 Iter-1 旧包且三项为 `0` 时，保持 `0x948a92c0` Header CRC 兼容并自动回退静态指令扫描推导最小跨度。

**表 2-1：零信任加载 4 步校验顺序与失败返回码**

| 步骤 | 核验对象与精确判据 | 安全 / 性能目的 | 失败返回码 |
| :--- | :--- | :--- | :--- |
| **Step 1：双 CRC32** | `npub_size >= 128`、`magic=="NPUB"`；**先验 `header_crc32`** 再验 `payload_crc32` | `< 1 μs` 阻断脏头，防解引用篡改偏移 | `NPU_ERR_INVALID_ARG` |
| **Step 2：三轴协商** | 对比 `CSU_ISA_VER(0x0000)`、`CAP_MASK(0x0004/08)`、`SKU_GEOM(0x000C)` | 防跨版本误解释、特性缺失与容量超限 | `NPU_ERR_CAP_MISMATCH` |
| **Step 3：段防回绕** | `offset <= npub_size && size <= npub_size - offset`；段 `64 B`、`cmd` 非零 `8 B` 对齐 | 根除 `uint64_t` 加法回绕，对齐 `doorbell_bad` | `NPU_ERR_INVALID_ARG` |
| **Step 4：8 槽围栏** | `EXT_BASE[0..7]` 查 `size_bytes`、64B 对齐、48b 无回绕；未用槽清 `0` | 无 SMMU 下 `O(1)` 阻断 `TMA` 越界踩内存 | `NPU_ERR_INVALID_ARG` |

在 Step 2 中，`CSU_ISA_VER(0x0000)` 实值 `0x0101_0000` 按 [NPU ISA v1](../../../arch/specs/npu_isa_v1.md) 定义为 **`[31:24] FAMILY=0x01, [23:16] MAJOR=0x01, [15:8] MINOR=0x00, [7:0] REV=0x00`**（即硬件实报 `hw_major=1, hw_minor=0`），协商判据为 `hdr.isa_major == hw_major && hdr.isa_minor <= hw_minor`。`CAP_MASK` 校验 `(req & ~hw) == 0`；`CSU_SKU_GEOM(0x000C)` 实值 `0x1040_0448` 对 `PHYS_K0=8/4/2` 恒报逻辑 `16×8×16`，Runtime 校验 `core_mask` 与 `L1/L2` 容量即可。

### 2.2 全 8 槽 `EXT_BASE[0..7]` `O(1)` 围栏规则与正反例

无片上 SMMU 时硬件 `TMA` 不设长度边界寄存器，每次写门铃前 Runtime 必须对全部 8 槽执行 `O(1)` 校验：启用槽满足 `64 B` 对齐、`dma_paddr < (1ULL << 48)` 且 `dma_paddr <= (1ULL << 48) - size_bytes`；未启用槽强制清 `0` 以消除残留指针。

**表 2-2：全 8 槽 `EXT_BASE[0..7]` 物理围栏与正反例**

| 槽位 | 语义 | 最小字节下限 | 数值正例（放行） | 畸形反例（拦截） |
| :--- | :--- | :--- | :--- | :--- |
| **Slot 0** | `Weights` | `hdr.wgt_size` | `0x0008_0000_0240`, `9,216 B` | `size=8,192 B`（少 `1,024 B`） |
| **Slot 1** | `Arena` | `hdr.arena_size` | 未用清 `0` | `arena_size>0` 传 `NULL` |
| **Slot 2** | `KV Cache` | `hdr.kv_size` | 未用清 `0` | `size<kv_size` 或非 `64 B` 对齐 |
| **Slot 3** | `CtrlSlot` | `64 B` | `0x0008_0000_2640`, `64 B` | `size=32 B`（小于结构体） |
| **Slot 4** | `Input0` | `ext_io_min_bytes[0]` | `0x0008_0000_2680`, `1,024 B` | `size=512 B`（低于 `1,024 B`） |
| **Slot 5** | `Output` | `ext_io_min_bytes[1]` | `0x0008_0000_2A80`, `1,024 B` | `0xFFFF_FFFF_FC00`, `1,024 B`（48b 回绕） |
| **Slot 6** | `Const / LUT` | `hdr.const_size` | 未用清 `0`（视觉 `256 B` LUT 按需绑定） | `0x0008_0000_1020`（低 6 位非零） |
| **Slot 7** | `Ext/L2` | `ext_io_min_bytes[2]` | Gen-1 `L2=0` 未用清 `0` | `size=0xFFFF_FFFF_FFFF_FFF0`（回绕） |

Gen-1 单输入模型下 `Slot 7` 的 `ext_io_min_bytes[2] == 0`，`EXT_BASE[7]` 强制写 `0`；若未来多模态双输入 `.npub` 声明 `ext_io_min_bytes[2] > 0` 而未通过扩展绑定接口提供 `Slot 7` 缓冲，`npu_session_run()` 直接返回 `NPU_ERR_INVALID_ARG` 拒执，不破坏既有 6 个 C API 的二进制兼容性。

### 2.3 `CAP_IM2COL (0x20)` 能力掩码零脏写拦截契约

**目标**：`Phase 2A-2` 视觉 CNN 全通路增量激活了 `TMA_LOAD_IM2COL`、`TMA_RESIZE`、`VEC_FMA`、`VEC_CAST`、`VEC_SFU`（`INT8/UINT8` 256-entry LUT）与 `PPU_STORE` `FP16 (0x8)` 出站，并由 [软件设计总纲 §4.4](../../../docs/software_design_master.md#44-phase-2a-2-视觉-cnn-与-256-entry-lut-跨阶段协同契约) 与 [P1 引脚清单 §2.1.1](../../../rtl/docs/p1_mas_pinlist.md#211-phase-2a-2-增量激活指令5-条累计-24-条与能力位契约) 冻结能力位 `CAP_IM2COL`（`bit 5 = 0x20`，对应硬件 `CSU_CAP_MASK_LO = 32'h0000_0021`）。本节明确当 `.npub` 请求 `CAP_IM2COL` 而底层硬件或仿真器缺失该位时，Runtime 如何在零脏写、零中断悬挂的前提下前置拦截。

**方案对比**：在异构驱动中处理特性位不匹配通常有三种时机选择，其资源消耗与故障副作用差异如下。

**表 2-3：`CAP_IM2COL` 能力不匹配拦截时机方案对比**

| 备选方案 | 拦截时机 | 主要代价与风险 | 结论 |
| :--- | :--- | :--- | :--- |
| **方案 A：交由硬件译码报错** | 敲响 `DOORBELL` 后触发 `IRQ_ILLEGAL_INSN` | 1. 已向 `EXT_BASE` / `CMD_BASE` / `DOORBELL` 写入脏状态<br>2. 触发异常中断与两阶段排空复位，污染 PMU 计数<br>3. 旧版仿真器或固件若缺对应分支可能引发挂死 | 否决 |
| **方案 B：仅在提交作业前拦截** | `npu_session_run()` 写门铃前 | 1. `npu_model_load()` 已完成 CMA 分配与权重拷贝，浪费内存<br>2. 兼容性错误延迟至首次推理才暴露 | 否决 |
| **方案 C：加载期主拦截 + 提交前兜底** | `npu_model_load()` Step 2 主校验，`submit_and_wait()` 前断言复核 | 1. 零 DMA 分配，绝不写入任何 MMIO、Doorbell 或 Ring Buffer<br>2. 立即返回 `NPU_ERR_CAP_MISMATCH (-3)`，零中断悬挂<br>3. 兼顾底层直接调 HAL 的防御性兜底 | **采纳** |

**规格结论**：

1. **能力位编码与双阶隔离**：`Phase 2A-2` 硬件与仿真器在 `CSU_CAP_MASK_LO (0x0004)` 返回 **`32'h0000_0021`**（`bit[0] CAP_INT8 = 0x01` 与 `bit[5] CAP_IM2COL = 0x20`）。`bit[1] CAP_FP16 (0x02)` 保持 `0` 直至 `Iter-2B` 全链路浮点通路就绪，避免 Runtime 误判全链路 `FP16` 矩阵与超越函数能力；视觉模型使用 `PPU_STORE` `FP16 (0x8)` 出站时由编译器置位 `CAP_IM2COL (0x20)`（组合 `req_cap_mask = 0x21`）。
2. **零脏写拦截判据**：`npu_model_load()` 在 Step 2 三轴协商阶段（早于任何 `alloc_dma`、`EXT_BASE` 编程、`DOORBELL` 或 Ring Buffer 写入）执行按位检查 `(hdr.req_cap_mask & ~hw_caps.cap_mask) != 0`。当 `.npub` 头部置位 `CAP_IM2COL`（如 `0x21`）而目标硬件/仿真器 `CSU_CAP_MASK_LO` 缺少该位（如旧版 `0x01`，缺失掩码 `0x20`）时，必须立即中止并返回 **`NPU_ERR_CAP_MISMATCH (-3)`**。
3. **洁净态与零悬挂不变量**：拦截路径严禁触碰任何控制面寄存器、Ring Buffer 或中断使能位，不触发 `IRQ_ILLEGAL_INSN` 或软复位，上下文维持 `READY` 洁净态，调用方可随即装载兼容 `0x01` 的模型继续推理。

**表 2-4：`CAP_IM2COL` 能力握手典型正反例矩阵**

| 场景 | `.npub` `req_cap_mask` | 硬件 `CSU_CAP_MASK_LO` | 缺失位 `req & ~hw` | Runtime 行为与返回码 |
| :--- | :---: | :---: | :---: | :--- |
| **旧模型跑旧/新硬件** | `0x0000_0001` | `0x0000_0001` 或 `0x0000_0021` | `0x0000_0000` | 放行加载，正常执行（`NPU_OK`） |
| **视觉 CNN 跑 `Phase 2A-2` 硬件** | `0x0000_0021` | `0x0000_0021` | `0x0000_0000` | 放行加载，正常执行（`NPU_OK`） |
| **视觉 CNN 跑旧版 `Iter-1` 硬件** | `0x0000_0021` | `0x0000_0001` | **`0x0000_0020`** | 写 Doorbell/Ring 前拦截，零脏写零中断，返 `NPU_ERR_CAP_MISMATCH` |
| **未就绪 `Iter-2B` 浮点模型** | `0x0000_0003` | `0x0000_0021` | **`0x0000_0002`** | 拦截 `CAP_FP16` 缺失，零脏写零中断，返 `NPU_ERR_CAP_MISMATCH` |

---

## 3. 公开 C ABI 与状态机并发契约

### 3.1 `npu_hal.h` 冻结类型与状态码

所有上层模块与 CLI 仅允许包含 `sw/runtime/include/npu_hal.h`（纯 C99、定宽整数与 `int32_t` 错误码）。完整 6 个公开 C API 签名见 `§7.1`，核心数据结构汇总如下。

**表 3-1：`npu_hal.h` 核心枚举、控制槽与描述体**

| 类型 / 枚举 | 精确字段或取值 | 约束与用途 |
| :--- | :--- | :--- |
| **`npu_status_t`** | `OK(0), INVALID_ARG(-1), NO_MEM(-2), CAP_MISMATCH(-3), HW_FAULT(-4), TIMEOUT(-5), IO(-6)` | 全栈统一错误码 |
| **`npu_cache_dir_t`** | `CLEAN(0), INVALIDATE(1), CLEAN_INVAL(2)` | EL0 严禁映射为 `DC IVAC` |
| **`npu_dma_buf_t`** | `void *cpu_vaddr; uint64_t dma_paddr; size_t size_bytes; int dmabuf_fd; uint64_t handle;` | `dmabuf_fd` 预留 DRM 演进 |
| **`npu_hw_caps_t`** | `uint32_t isa_ver; uint64_t cap_mask; uint32_t sku_geom, num_cores, l1_kb, l2_kb;` | 源自 `0x0000~0x000C` |
| **`npu_job_result_t`** | `uint64_t total_cycles; uint32_t pipe_busy[5]; uint32_t comp_code, irq_status, fault_pc;` | 性能计数与 Crash Dump |
| **`npu_ctrl_slot_t`** | `uint32_t seq_pos, max_seq_len; uint64_t kv_page_tbl_paddr; uint32_t reserved[12];` | `64 B`，绑定 `EXT_BASE_3` |
| **`npu_job_desc_t`** | `uint32_t core_mask; uint64_t cmd_paddr; uint32_t cmd_len_bytes; uint64_t ext_base[8]; uint32_t timeout_ms;` | 围栏校验后提交执行 |

### 3.2 会话状态机、无环双锁与 `POISONED` 隔离

`npu_runtime.c` 维护 `UNINIT → READY → RUNNING → FAULT → POISONED` 互斥状态机。故障后必须经 `CSU_SOFT_RESET` 排空确认 `STATE == IDLE(2'b00)` 且 `IRQ_STATUS` 清零，才允许从 `FAULT` 返回 `READY`。

**表 3-2：无环双锁秩序与生命周期保护**

| 机制 | 保护对象 | 强制规则 | 安全保证 |
| :--- | :--- | :--- | :--- |
| **`hw_lock`** | MMIO 窗口、门铃、IRQ、软复位 | 必须作为**外层锁**先获取；禁反序加锁 | 防止交错写寄存器与 AB-BA 死锁 |
| **`dma_lock`** | DMA 分配链表、引用计数、`dmabuf_fd` | **内层锁**；禁在回调或等待期间持有 | 防在途作业期间提前回收物理页 |
| **`POISONED`** | 排空超时后的受损上下文与缓冲 | 单向终态，拒执新作业且**禁调 `free_dma`** | 阻断孤儿 DMA 触发内核 UAF |

---

## 4. 8 原语 HAL 契约与三后端实现边界

### 4.1 `npu_hal_ops_t` 8 个最小正交原语

`npu_hal_ops_t` 收敛为 8 个正交原语，配合共用组件 `csu_mmio_helper.c` 完成寄存器编程、快照与两阶段排空。任何新增后端实现该表即可零侵入接入核心 Runtime。

**表 4-1：`npu_hal_ops_t` 8 原语签名与职责矩阵**

| 原语签名 | 核心职责与副作用 | 调用时机 |
| :--- | :--- | :--- |
| **`open(dev_path, out_ctx)`** | 解析设备路径/参数并建连后端 | `npu_ctx_create` |
| **`close(ctx)`** | 关闭连接/映射；跳过 `POISONED` 缓冲释放 | `npu_ctx_destroy` |
| **`query_caps(ctx, out_caps)`** | 读 `0x0000~0x000C` 填充 `npu_hw_caps_t` | `npu_ctx_create` |
| **`alloc_dma(ctx, size_bytes, align, out_buf)`** | 分配首尾 `64 B` 对齐 48-bit 物理连续缓冲 | `load / session` |
| **`free_dma(ctx, buf)`** | 仅非 `POISONED` 且无在途作业时归还缓冲 | `unload / destroy` |
| **`sync_cache(ctx, buf, dir)`** | 执行 EL0 Cache 维护与 `dsb sy` 屏障 | 门铃前 / 中断后 |
| **`submit_and_wait(ctx, job, out_res)`** | 写 `EXT_BASE`、敲 `DOORBELL`、等 IRQ/超时快照 | `npu_session_run` |
| **`soft_reset(ctx, core_mask)`** | 写 `0x0018` 并带超时轮询 `STATE==IDLE` | 故障恢复路径 |

### 4.2 三后端协议细节（`PVBackend` / `SimBackend` / `LinuxUioBackend`）

**1. `PVBackend`（`npu_pv_ipc.h`）**：默认经子进程管道使用小端 `<II` `8 B` 帧头 `[msg_type, payload_len]`（响应置 `NPU_PV_RSP_FLAG=0x80000000u`）；也支持 `inproc=1` 零拷贝回调 `npu_pv_set_inproc_callback()` 与 `npu_pv_mem_view_t`。

**表 4-2：`npu_pv_ipc.h` 二进制帧协议汇总**

| 消息名 (`msg_type`) | 请求载荷 | 响应载荷 | 说明 |
| :--- | :--- | :--- | :--- |
| **`QUERY_CAPS (0x1)`** | `0 B` | `32 B` (`<iIQIIII`) | 三轴协商查询 |
| **`SUBMIT_JOB (0x2)`** | `88 B` (`<IQII8QI`) + `24 B*N` (`<QQQ`) | `44 B` (`<iQ5IIII`) | 下发作业与回传 |
| **`SOFT_RESET (0x3)`** | `4 B` (`<I`) | `4 B` (`<i`) | 复位状态清理 |
| **`SHUTDOWN (0x4)`** | `0 B` | `4 B` (`<i`) | `status=0` 后优雅退出子进程 |

**2. `SimBackend`（`npu_sim_bridge.h`）**：句柄类型为 `void *h`，提供精确 **10 个 C 函数**驱动 Verilator RTL（配置键：`phys_k0=<8|2>,fst=<path>,seed=<u32>,max_stall=<u32>,axi_check=<0|1>`；枚举：`NPU_SIM_AXI_OKAY=0, SLVERR=2, DECERR=3`）。其中 `npu_sim_bresp_hook_fn` 返回 `void`，仅作为 **AXI B 通道写完成观测钩子**（供 L2 记分牌监听落盘）；**AXI `SLVERR(2)/DECERR(3)` 故障注入**必须通过 `npu_sim_set_axi_profile(h, seed, max_stall_cyc, fault_addr_or_0)` 指定故障物理地址，或由 `ddr_read_fn / ddr_write_fn` 直接返回 `NPU_SIM_AXI_SLVERR(2) / NPU_SIM_AXI_DECERR(3)` 实现。

```c
int      npu_sim_create(const char *cfg, void **out_h);
void     npu_sim_destroy(void *h);
int      npu_sim_register_mem_cbs(void *h, void *user_ctx, npu_sim_ddr_read_fn rd, npu_sim_ddr_write_fn wr);
int      npu_sim_register_bresp_hook(void *h, void *user_ctx, npu_sim_bresp_hook_fn hook);
int      npu_sim_mmio_write32(void *h, uint32_t offset, uint32_t val);
int      npu_sim_mmio_read32(void *h, uint32_t offset, uint32_t *out_val);
int      npu_sim_step_cycles(void *h, uint64_t n_cycles);
int      npu_sim_step_until_irq(void *h, uint64_t max_cycles, int *out_irq, uint64_t *out_cycles);
void     npu_sim_set_axi_profile(void *h, uint32_t seed, uint32_t max_stall_cyc, uint64_t fault_addr_or_0);
uint32_t npu_sim_get_axi_violations(void *h);
```

**3. `LinuxUioBackend`（KV260）**：控制面经 `/dev/uio0` 映射 `0xA000_0000`（`64 KB`，`M_AXI_HPM0_FPD`）；数据面经 `udmabuf0`/CMA 分配 48-bit 物理连续页（`KV260_ITER1_K2`：`1×128b@100 MHz = 1.6 GB/s`, `CMA 64–256 MiB`；`KV260_ITER3A_K4`：`2×128b@200 MHz = 6.4 GB/s`, `CMA 512 MiB` / 无头 `1.8–2.2 GiB`），详见 [KV260 上板指南](../../../docs/fpga_bringup.md)。

---

## 5. `Global CSU` MMIO 协议、Cache 屏障与两阶段排空

本节与 [Global CSU 2.1a](../../../rtl/docs/2.1a_frontend_csu_lld.md) 逐位对齐。`64-bit` 地址按 `LO/HI` 成对写入，核 `i` 窗口基偏移为 `0x0040 + 0x20*i`。

**表 5-1：`Global CSU` 全量 MMIO 寄存器映射（基址 `0xA000_0000`）**

| 偏移 | 寄存器 | 属性 | 关键位域与用途 |
| :--- | :--- | :--- | :--- |
| **`0x0000`** | `CSU_ISA_VER` | RO | `0x0101_0000`（`FAMILY=1, MAJOR=1, MINOR=0, REV=0`） |
| **`0x0004/08`** | `CSU_CAP_MASK_LO/HI` | RO | 64-bit 能力掩码（`Phase 2A-2` 为 `32'h0000_0021`：`CAP_INT8 \| CAP_IM2COL`） |
| **`0x000C`** | `CSU_SKU_GEOM` | RO | `0x1040_0448`（恒报逻辑 `16×8×16`） |
| **`0x0010`** | `CSU_IRQ_STATUS` | RW1C | `[0]ALL_DONE,[1]ILLEGAL,[2]L1_OOB,[3]AXI_ERR,[4]EV_OVF,[5]LOOP_ERR,[6]WDT` |
| **`0x0014`** | `CSU_IRQ_ENABLE` | RW | 默认 `0x7F` 使能全部 7 类中断 |
| **`0x0018`** | `CSU_SOFT_RESET` | WO | `[0]CORE_RST_MASK[0]`（保 `EXT_BASE`）；`[31]GLOBAL_RST`（全清） |
| **`0x001C`** | `CSU_CORE_HALT_MASK` | RO | 核停机/冻结状态位图（`[0]` 核 0 执行 `HALT` 且排空后置 `1`，门铃/软复位清 `0`） |
| **`0x0040+0x20*i`** | `CMD_BASE_LO/HI / LEN / DB` | RW/WO | `+0x00/+0x04` 基址、`+0x08` 长度、`+0x0C` 写 `1` 敲门铃 |
| **`0x0050/54+0x20*i`** | `STATUS / COMP_CODE` | RO | `[31:30]STATE(00=IDLE,01=RUN), [29:0]CUR_PC(fault_pc)` |
| **`0x0100+8*k`** | `CSU_EXT_BASE_LO/HI[0..7]` | RW | 全 8 槽 48-bit 物理基址（未用清 `0`） |
| **`0x0180/84`** | `CSU_PERF_CYCLE_LO/HI` | RO | 64-bit 总周期计数 |
| **`0x0188..0198`** | `CSU_PERF_PIPE_BUSY[0..4]` | RO | 5 条流水线繁忙计数 |

ARM64 EL0 下严禁执行特权指令 `DC IVAC`（触发 `SIGILL` 且在非 `64 B` 隔离时会丢弃同缓存行邻接宿主机脏变量）。`LinuxUioBackend` 在敲门铃前必做 **`DC CVAC + dsb sy`**，中断回读输出前必做 **`DC CIVAC + dsb sy`**。

### 5.1 端到端真实地址与寄存器数值走查（`mlp2_16x64x64_res.npub`）

下图汇总了零信任 8 槽围栏与 EL0 Cache 屏障、两阶段 `CSU_SOFT_RESET` 排空闭环，是本节真实地址走查与故障时序的视觉真源。

![零信任 8 槽 DMA 物理围栏与两阶段软复位排空闭环](../../../docs/assets/runtime_dma_fence_reset_drain.svg)

**图 5-1：无 SMMU / 非一致性异构 SoC 底层安全双闭环（左：双 CRC32 与全 8 槽围栏；右：EL0 Cache 屏障与两阶段排空防 UAF）。**

以 KV260（`0xA000_0000`, `1×128b HP0 @ 100 MHz`）运行 **`mlp2_16x64x64_res.npub`**（`9,920 B`：`128B Header + 528B Cmd(66条) + 48B Pad + 9,216B Wgt`；`SW-ECO-03` 目标态包 `ext_io_min_bytes={1024,1024,0}` 双 CRC 为 `0x4e401961 / 0xad8a9078`，Iter-1 历史兼容包 `reserved[40]=0` 双 CRC 为 `0x948a92c0 / 0xad8a9078`）为例，CMA 分配于 `4 GB` 以上地址验证 48-bit 寻址无截断：`Cmd=0x0008_0000_0000 [576B]`, `Wgt=0x0008_0000_0240 [9216B]`, `CtrlSlot=0x0008_0000_2640 [64B, seq_pos=0]`, `In0=0x0008_0000_2680 [1024B]`, `Out=0x0008_0000_2A80 [1024B]`。

**表 5-2：`mlp2_16x64x64_res.npub` 端到端真实 MMIO 读写账本**

| 步骤 | 寄存器（物理地址） | 32-bit 实值 | 物理效果与断言 |
| :--- | :--- | :--- | :--- |
| **1** | `IRQ_ENABLE`（`0xA000_0014`） | 写 `0x0000_007F` | 使能全部 7 类中断 |
| **2** | `EXT_BASE[0]`（`0xA000_0100/0104`） | `LO=0x0000_0240, HI=0x0000_0008` | 绑定权重段（`9,216 B`） |
| **3** | `EXT_BASE[1,2,6,7]`（`0108..0114, 0130..013C`） | 全写 `0x0000_0000` | 未用槽强制清零 |
| **4** | `EXT_BASE[3]`（`0xA000_0118/011C`） | `LO=0x0000_2640, HI=0x0000_0008` | 绑定 `64 B CtrlSlot` |
| **5** | `EXT_BASE[4]`（`0xA000_0120/0124`） | `LO=0x0000_2680, HI=0x0000_0008` | 绑定 `Input0`（`1,024 B`） |
| **6** | `EXT_BASE[5]`（`0xA000_0128/012C`） | `LO=0x0000_2A80, HI=0x0000_0008` | 绑定 `Output`（`1,024 B`） |
| **7** | `sync_cache(CLEAN)` | `DC CVAC + dsb sy` | 脏行落 DDR |
| **8** | `CMD_BASE`（`0xA000_0040/0044`） | `LO=0x0000_0000, HI=0x0000_0008` | 高于 `4 GB` 指令流基址 |
| **9** | `CMD_LEN`（`0xA000_0048`） | 写 `0x0000_0210` | `528 B`（`66×8 B`） |
| **10** | `DOORBELL`（`0xA000_004C`） | 写 `0x0000_0001` | 执行 `2,296 cyc` |
| **11** | `IRQ_STATUS`（`0xA000_0010`） | 读 `0x0000_0001` → 写 `0x0000_0001` | RW1C 确认并清 `ALL_DONE` |
| **12** | `PERF_CYCLE`（`0xA000_0180/0184`） | `LO=0x0000_08F8, HI=0x0000_0000` | `2,296 cyc`（`@100MHz=22.96 μs`） |
| **13** | `sync_cache(CLEAN_INVAL)` | `DC CIVAC + dsb sy` | 回读 `1,024 B` `0-ULP` 一致 |

### 5.2 异常注入、Crash Dump 与两阶段软复位排空时序

为与 `Global CSU 2.1a` 的真实 6 态排空状态机逐拍对齐，Runtime 将异常恢复显式拆分为**路径 A（硬件故障中断）**与**路径 B（Host `timeout_ms` 超时恢复）**两条闭环，分别对应硬件的 `ST_FAULT_DRAIN → ST_FAULT(2'b11)` 与 `ST_RESET_DRAIN → ST_IDLE(2'b00)` 转移。两条路径均以 `core_stop_fetch=1` 驱动 `TMA.drain_req_i` 排空在途 AXI `RLAST/WLAST/BRESP`，在 `!axi_inflight_any` 达成之前 `STATUS[31:30]` 对外恒报 `2'b01 (RUN)`。唯有确认排空收敛归 `IDLE(2'b00)` 后才允许清中断复跑或释放 CMA；否则必须单向置入 `POISONED` 永久隔离。

**表 5-3：两阶段软复位排空双路径时序（对齐 `2.1a` 6 态 FSM）**

| 路径与阶段 | Runtime 操作 / 硬件自动转移 | `STATUS[31:30]` 与关键寄存器 | 安全红线 |
| :--- | :--- | :--- | :--- |
| **A-0 故障触发与排空** | `PC=36 (0x24)` 触发 `L1_OOB / AXI_BUS_ERR`，硬件自动入 **`ST_FAULT_DRAIN`** 排空在途 AXI | 排空期间恒报 `RUN(2'b01)`，不提前拉高 `IRQ_STATUS` | 等待 `!axi_inflight_any` 收敛 |
| **A-1 进入故障态并快照** | 排空完成后硬件切 **`ST_FAULT(2'b11)`** 冻结 `fault_pc=0x24` 并拉高 `IRQ_STATUS=0x8`；Host 只读采集 Crash Dump | `STATE=FAULT(2'b11)`、`fault_pc=0x24`、`COMP_CODE`、`PIPE_BUSY[0..4]` | 复位前必保全故障现场 |
| **A-2 核复位排空并归位** | 写 `CSU_SOFT_RESET(0x0018)=0x1`（保 `EXT_BASE`），硬件入 **`ST_RESET_DRAIN`** 后发 `core_soft_rst_req` | `RUN(2'b01)` → `IDLE(2'b00)` | 确认 `IDLE` 后写 `IRQ_STATUS=0x8` RW1C 回 `READY` |
| **B-0 Host 超时与快照** | 无 IRQ（如事件死锁未达 `2^28` 拍 WDT 或从端挂死）触发 `timeout_ms`；先只读快照现场 | `STATE=RUN(2'b01)`、`cur_pc`、`PIPE_BUSY[0..4]` | 严禁跳过快照直接复位 |
| **B-1 强制排空或隔离** | 写 `0x0018=0x1` 驱动硬件自 `ST_RUN` 切 **`ST_RESET_DRAIN`**，带超时轮询 `STATUS[31:30]` | 收敛则归 `IDLE(2'b00)`；超时仍卡 `RUN(2'b01)` | 超时标 **`POISONED`**，**严禁调 `free_dma()`** 防 UAF |

### 5.3 `YOLOv8s INT8` Detect Head `FP16 (0x8)` 输出与 Host CPU `DFL/NMS` 交接边界

**目标**：面向 `Phase 2A-2` 目标检测网络 `YOLOv8s INT8`，明确 NPU 与 Host CPU 之间的运行时切分界线、输出同步屏障与张量视图格式，确保全网络主干在 NPU 侧无中间回退执行，并安全交接给 Host 侧完成最终解框。本节涉及术语：`SPPF`（Spatial Pyramid Pooling - Fast，快速空间金字塔池化）、`PAN-FPN`（Path Aggregation Network - Feature Pyramid Network，路径聚合特征金字塔）、`DFL`（Distribution Focal Loss，分布焦点损失 16-bin 边界框回归解码）、`NMS`（Non-Maximum Suppression，非极大值抑制）。

**方案对比**：针对 `YOLOv8s INT8` 的异构切分边界，对比三种运行时协作形态如下。

**表 5-4：`YOLOv8s INT8` 异构执行与 Detect Head 交接方案对比**

| 备选方案 | NPU / Host 切分方式 | 握手与系统代价 | 结论 |
| :--- | :--- | :--- | :--- |
| **方案 A：中间算子切碎回退 CPU** | 仅常规 `Conv2D` 跑 NPU，`SPPF` / `Upsample` / `SiLU` 切回 Host | 1. 单帧触发十余次 MMIO+IRQ 握手与反复 Cache 刷洗<br>2. 破坏片上 `L1` 驻留，难以达成整网 `MFU >= 55%` 门禁 | 否决 |
| **方案 B：全图含 `DFL/NMS` 下沉 NPU** | 强行在 No-SU NPU 内实现动态候选框排序与过滤 | 1. `DFL/NMS` 候选框数随图像动态变化，违背静态编排前提<br>2. 算力占比低于 `0.5%`，额外硬件与编译复杂度收益极低 | 否决 |
| **方案 C：全主干单一/连续 `.npub` + 末端 `DFL/NMS` 交接** | Backbone + `SPPF` + `PAN-FPN` + Detect Head `Conv2D (bbox/cls)` 全在 NPU 执行，末端交 Host | 1. 零中间 CPU 回退，单帧仅 1 次 Host-NPU 握手<br>2. 经 `PPU_STORE` 直出 `FP16 (0x8)` / `INT8` 特征图，完成 `dma_sync_for_cpu` 后交 Host 做 `DFL Softmax + Decode + NMS`<br>3. 兼顾高 `MFU` 与轻量 Runtime 边界 | **采纳** |

```mermaid
flowchart LR
    A["NPU .npub 执行\nBackbone+SPPF+PAN-FPN+Conv2D"]
    B["IRQ ALL_DONE\nRW1C 清中断并采样 PMU"]
    C["dma_sync_for_cpu\nDC CIVAC + dsb sy"]
    D["64 B 对齐输出视图\nEXT_BASE[5] FP16 (0x8)/INT8"]
    E["Host CPU 后处理\nDFL Softmax + Decode + NMS"]

    A --> B --> C --> D --> E
```

**图 5-2：`YOLOv8s INT8` 单一/连续 `.npub` 全图执行与 Host CPU `DFL/NMS` 交接闭环。**

**规格结论**：

1. **全主干 NPU 零中间回退**：`YOLOv8s INT8` 的全部 Backbone、`SPPF`、`PAN-FPN` 与 Detect Head `Conv2D (bbox/cls)`（覆盖 P3 / P4 / P5 三个特征尺度）打包为单一或连续 `.npub` 在 NPU 侧连续运行，中间零 CPU 回退；离线去重的 `256 B` `SiLU` 查表常量经 `EXT_BASE[6]`（`ConstBlob`）统一绑定，不引入额外运行时控制流。
2. **作业完成与 `dma_sync_for_cpu` 强制屏障**：Runtime 严禁在 `CSU_IRQ_STATUS.ALL_DONE` 置位并完成 `RW1C` 清中断前向应用层暴露输出缓冲；中断确认后，后端必须通过 `sync_cache(output_buf, NPU_CACHE_CLEAN_INVAL)` 执行 `dma_sync_for_cpu`（ARM64 EL0 实作 `DC CIVAC + dsb sy`，仿真与黄金模型后端对应同步内存视图），确保 DDR 中 NPU 最新写回的 Detect Head 输出对 Host CPU 一致可见。
3. **`64 B` 对齐 `FP16 (0x8)` / `INT8` 张量视图契约**：Detect Head 末端输出经 `EXT_BASE[5]` 零拷贝落盘，总缓冲基址与长度受 `ext_io_min_bytes[1]` 与 `64 B` 对齐围栏守护；P3 / P4 / P5 各分支 `bbox` 与 `cls` 张量在输出池内按标准 `NHWC` 连续排布且各自起始地址保持 `64 B` 对齐，支持 `PPU_STORE` 直出 **`FP16 (0x8)`**（`2 B/elem`，Host 可免反量化直接参与 `DFL Softmax`）或 **`INT8 (0x0)`**（`1 B/elem`，配合离线量化参数反量化）。
4. **Host CPU 后处理无锁解耦**：`npu_session_run()` 在完成 `dma_sync_for_cpu` 并释放 `hw_lock` 后，将末端 `64 B` 对齐的 `FP16 (0x8)` / `INT8` 张量只读视图交由 Host CPU 执行 `DFL Softmax + Decode + NMS`，允许 Host 后处理与下一帧 NPU 推理在时间轴上自然流水重叠。

---

## 6. 远期生态与 Linux `drivers/accel/` DRM 内核演进预留

当前首期面向受控单进程嵌入式部署，采用 `/dev/uio0` + CMA/`udmabuf0` 实现最小工程闭环。当演进至多租户共享 NPU 场景（见 `§1.1` 反转条件）时，只需新增 `DrmAccelBackend` 实现既有 8 个 `npu_hal_ops_t` 原语，即可利用 `npu_dma_buf_t.dmabuf_fd` 与内核 `drivers/accel/` + SMMU/IOMMU 对接，上层应用与 `npu_runtime.c` 无需改动。

**表 6-1：UIO/CMA 到 Linux `drivers/accel/` DRM 演进映射**

| 抽象能力 | 首期 `LinuxUioBackend` | 远期 `DrmAccelBackend` | 上层改动 |
| :--- | :--- | :--- | :--- |
| **控制面** | `/dev/uio0` `mmap` MMIO | `drm_ioctl` 提交作业 | **0 行**（仅换 `hal_ops`） |
| **数据面** | `udmabuf0` / CMA 48-bit 连续页 | `PRIME / dmabuf_fd` + IOMMU 页表 | **0 行**（字段已预留） |
| **异常隔离** | `POISONED` 进程级隔离 | 内核 DRM 上下文销毁与复位 | **0 行**（错误码兼容） |

---

## 7. 板端 C/C++ Runtime SDK 集成、Makefile 构建与 `npu_mlp_smoke` 指南

### 7.1 公开 C API 五步调用范式、零拷贝 DMA 与双产物 Makefile 构建

客户与上层服务仅需包含 `npu_hal.h` 并按“创建上下文 → 加载模型 →（可选）绑定 KV 表 → 运行会话 → 逆序销毁”五步调用，通过 `dmabuf_fd` 实现与相机/V4L2/编解码器的零拷贝衔接。冻结的 6 个公开 C API 签名如下：

```c
npu_status_t npu_ctx_create(const npu_hal_ops_t *hal_ops, const char *dev_path, npu_runtime_ctx_t **out_ctx);
void         npu_ctx_destroy(npu_runtime_ctx_t *ctx);
npu_status_t npu_model_load(npu_runtime_ctx_t *ctx, const void *npub_data, size_t npub_size, npu_model_t **out_model);
void         npu_model_unload(npu_model_t *model);
npu_status_t npu_kv_bind_table(npu_model_t *model, const npu_dma_buf_t *kv_pool, uint32_t max_seq_len);
npu_status_t npu_session_run(npu_model_t *model, const npu_dma_buf_t *input_buf, npu_dma_buf_t *output_buf,
                             uint32_t seq_pos, npu_job_result_t *out_res);
```

工程统一使用 **`sw/runtime/Makefile`** 构建，常用命令为 `make -C sw/runtime test`，支持以下目标与双产物输出。

**表 7-1：`sw/runtime/Makefile` 构建目标矩阵**

| Makefile 目标 | 平台 / 后端 | 产物说明 |
| :--- | :--- | :--- |
| **`lib_mac`** | macOS arm64 / `PV`+`Sim` | 静态库 `build/libnpu_runtime.a` |
| **`lib_kv260` / `lib_kv260_so`** | Linux aarch64 / `Uio`+`PV` | 静态库与动态库 `.so`（无 QEMU） |
| **`npu_mlp_smoke`** | macOS / KV260 | 端到端冒烟与验证 CLI |
| **`test` / `clean`** | 开发机 / CI | 执行单元与回归测试 / 清理产物 |

### 7.2 `npu_mlp_smoke` 自发现 CLI 与多后端运行参考

在执行跨后端回归或首次部署至 KV260 实板前，操作人员应先运行 `--help` 自发现当前二进制实际编入的参数清单与默认选项，避免因版本演进而依赖过期命令行示例。CLI 将运行目标正交拆分为 `--backend <pv|sim|uio>`、`--dev <str>` 与 `--npub <file>` 三组独立选项，其余辅助参数（`--worker`、`--python`、`--bundle`、`--input`、`--expected`、`--out/--output`、`--out-bytes`、`--seq-pos`）可按需组合而不必重写后端URI。在冒烟排查流程中，`--probe-only` 仅用于快速核验设备建连、寄存器三轴能力协商与权限状态，`--verify` 则进一步触发完整推理执行并完成输出数值一致性校验。

```bash
./sw/runtime/build/npu_mlp_smoke --help
```

**表 7-2：`npu_mlp_smoke` 多后端典型运行命令**

| 场景 | 命令示例 | 期望结果 |
| :--- | :--- | :--- |
| **黄金模型（零拷贝）** | `./sw/runtime/build/npu_mlp_smoke --backend pv --dev "inproc=1" --npub mlp2_16x64x64_res.npub --verify` | `NPU_OK`, `0-ULP` |
| **Verilator RTL 仿真** | `./sw/runtime/build/npu_mlp_smoke --backend sim --dev "phys_k0=2,axi_check=1,seed=42" --npub mlp2_16x64x64_res.npub --verify` | `2,296 cyc`, `axi_violations=0` |
| **KV260 实板运行** | `./npu_mlp_smoke --backend uio --dev "/dev/uio0" --npub mlp2_16x64x64_res.npub --verify` | `0-ULP`, `~22.96 μs @100MHz` |

### 7.3 多线程并发锁序规范与 `NPU_ERR_*` 排障指南

多线程调用时，`npu_runtime.c` 内部严格执行 **`hw_lock → dma_lock`** 锁序；调用方仅需保证同一 `npu_model_t` 卸载前无活跃 `npu_session_run()`。所有诊断日志写至 `stderr`（前缀 `[npu-rt][<backend>][<level>]`），热路径零日志输出。

**表 7-3：`NPU_ERR_*` 常见错误码排障对照**

| 错误码 | 常见根因 | 处置与排查入口 |
| :--- | :--- | :--- |
| `NPU_ERR_INVALID_ARG` | 双 CRC 失败、越界、`Slot 7` 缺失或非 64B 对齐 | 校验 SHA256、`SW-ECO-03` 偏移 `0x58–0x6F` 与缓冲长度 |
| `NPU_ERR_CAP_MISMATCH` | `ISA_VER` 或 `CAP_MASK` 不匹配（如 `req_cap_mask=0x21` 置位 `CAP_IM2COL` 而硬件实报 `0x01`） | 核对 `0x0000/0x0004/0x000C` 实读值（`Phase 2A-2` 应为 `32'h0000_0021`）与镜像目标 SKU |
| `NPU_ERR_HW_FAULT` | `ILLEGAL_INSN / L1_OOB / AXI_BUS_ERR` | 结合 `fault_pc` 与反汇编定位越界指令 |
| `NPU_ERR_TIMEOUT` | 排空超时进入 `POISONED` | 禁调 `free_dma()`，查 FST 或 HP0 时钟复位 |
| `NPU_ERR_IO` | `/dev/uio0` 权限或设备树缺失 | 查 `/proc/iomem`、`dmesg` 与 [KV260 详设](../../../fpga/kv260/kv260_bringup_lld.md) |

---

## 8. 模块验证不变量与双层验证分工

### 8.1 核心验证不变量与故障注入构造

Runtime 验证围绕 7 条核心不变量展开，无需修改 RTL 或业务核心代码即可通过单元测试与 `npu_sim_bridge.h` 故障注入钩子构造边界场景。

**表 8-1：Runtime 验证不变量与故障注入构造方法**

| 编号 | 验证不变量 | 构造方式 | 判定准则 |
| :--- | :--- | :--- | :--- |
| **INV-1** | 验头 CRC 前禁读篡改偏移 | 翻转 `magic / header_crc32 / wgt_offset` | `<1 μs` 返 `INVALID_ARG`，ASan 无越界 |
| **INV-2** | `uint64_t` 与 48b 零回绕 | 构造 `offset+size` 或 `paddr` 近 `2^48` | 写 `DOORBELL` 前被 Step 3/4 拦截 |
| **INV-3** | `SW-ECO-03` 全 8 槽围栏 | 逐槽传小缓冲/未对齐；旧包置 `0` | 非法槽拦截；旧包回退扫描；未用槽读 `0` |
| **INV-4** | EL0 Cache 屏障无 `SIGILL` | KV260 连跑 `1,000` 次随机输入 | `0` 次 `SIGILL`，`1,000/1,000` `0-ULP` |
| **INV-5** | 两阶段排空与 `POISONED` | `set_axi_profile(fault_addr)` 或 `ddr_read/write_fn` 返 `SLVERR/DECERR` | 拍到 `fault_pc`；排空超时后 `free_dma` 调用为 `0` |
| **INV-6** | `CAP_IM2COL (0x20)` 零脏写拦截 | 加载 `req_cap_mask=0x21` 至 `CSU_CAP_MASK_LO=0x01` 后端 | 写 Doorbell/Ring 前返 `CAP_MISMATCH`，MMIO 写计数与挂起 IRQ 均为 `0` |
| **INV-7** | Detect Head `FP16 (0x8)` 交接一致性 | 单 `.npub` 跑完检测卷积后校验 `dma_sync_for_cpu` 与 `64 B` 对齐视图 | 中断确认后完成 `DC CIVAC + dsb sy`，视图基址 `64 B` 对齐且 `0-ULP` 交付 `DFL/NMS` |

### 8.2 双层验证分工（单元/仿真层 vs 系统/实板层）

依据 [测试总纲](../../../docs/test_design_master.md) 与 [QA 详设 4.4](../../../verif/docs/4.4_sys_e2e_qa_lld.md)，模块验证按软件仿真层与板级系统层互补分工，确保无盲区与低冗余。

**表 8-2：Runtime 双层验证分工矩阵**

| 验证层 | 执行载体 | 核心覆盖范围 | 阻断条件 |
| :--- | :--- | :--- | :--- |
| **L0 / L1（单元/仿真）** | `lib_mac`（`PV`+`Sim`+ASan/UBSan） | 双 CRC、8 槽围栏、三轴协商、双锁秩序、`set_axi_profile` / `mem_cbs` 故障注入、排空与 `POISONED` | 任一 INV 失败、ASan 报错或 `axi_violations > 0` |
| **L2 / L3（系统/实板）** | `lib_kv260_so`（KV260 `/dev/uio0` + CMA） | `>4 GB` 物理寻址、EL0 `DC CVAC/CIVAC + dsb sy`、吞吐延迟基线、无头长稳 | 出现 `SIGILL`、`>0-ULP` 或板级挂死 |

上述双层验证闭环通过后，本模块控制面、数据面与故障恢复契约即可向后续模型算子与上层业务服务正式开放。
