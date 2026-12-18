# Iter-1 Host Runtime & Job-Level `NpuHal` 编码级详细设计（LLD）

[TOC]

- **文档版本**：`v1.1`（Iter-1 Stage 1 — 已清零 Red-Team `#22` / PM `#23` 全部 `P0-1 / P0-2 / P0-6` 跨团队契约收敛项）
- **归属席位**：`3.3 Host CPU 侧软件工程师`（Host Driver, Job-Level `NpuHal`, Runtime & KV260 UIO/CMA）
- **工作包覆盖**：`WP-15a`（Job-Level `NpuHal` 多态框架、`PVBackend`、`LinuxUioBackend` + KV260 CMA/Cache 协同、Host Runtime C API & `.npub` 加载器）+ `WP-15b`（与 `4.1` 联签的 `SimBackend` C++/DPI-C 桥接 ABI）
- **目录边界**：本文档仅指导 `sw/runtime/`（`hal/`、`core/`、`tests/`）的实现；KV260 唯一权威设备树 Overlay 归属 `fpga/kv260/dts/npu_kv260.dtsi`（`2.3` 维护、`3.3` 只读引用）；**严禁修改**已冻结的 G1 SSOT 头文件 `sw/runtime/include/npu_hal.h`、`sw/runtime/include/npu_isa_v1.h`、`sw/runtime/include/npu_sku_params.h`
- **上游锁定真源（G1 Frozen SSOT & PM Iter-1 联合签核）**：
  1. `sw/runtime/include/npu_hal.h`（冻结 Job-Level `npu_hal_ops_t` 与 6 个 Host Runtime C API）
  2. `sw/runtime/include/npu_isa_v1.h`（由 `arch/configs/npu_isa_v1.jsonc` 自动派生，`sha256: 8c353a80f6c30c89`）
  3. `sw/runtime/include/npu_sku_params.h`（由 `arch/configs/npu_sku_params.jsonc` 自动派生，`sha256: 8fd5f61f0c09539e`）
  4. `sw/compiler/ir/npub_format.py`（冻结 128B `.npub` Header 与 `zlib.crc32` IEEE 802.3 校验规范）
  5. `arch/specs/npu_isa_v1.md`（§2.3 `Global CSU` MMIO 寄存器规范 & 表 2-3 `EXT_BASE_0..7` ABI）
  6. 跨团队 Iter-1 联签结论：`@coordinator` #15 / #23、`@chip-rtl` #14 / #27（KV260 UIO `0xA000_0000` / SPI 89 / `npu_kv260.dtsi` / `CSU_SKU_GEOM=0x10400448` / `CSU_SOFT_RESET`）、`@sw-compiler` #12（`EXT_BASE_0..7` 绑定）、`@verif-qa` #13 / #26（权威 `sw/runtime/hal/npu_sim_bridge.h` & `pv_worker.py` IPC 协议）

---

## 一、 架构定位、方案对比与选型留痕（为什么选 A 而不是 B）

Host CPU 侧软件是无核内标量微核（No-SU）NPU 的唯一总控调度者：离线编译器（`3.2`）将静态图、Tiling、L1 布局与 5 管道同步固化为只读 `.npub`；Host Runtime（`3.3`）严格通过 **Job-Level `NpuHal`** 将 `.npub` 与外部 48-bit DDR 缓冲区绑定至 `Global CSU`，在不改写任何一条 NPU 指令的前提下，实现 **Mac 仿真构建包（`PVBackend + SimBackend` 同进程对拍）** 与 **KV260 ARM64 真机构建包（`LinuxUioBackend + PVBackend` 实板验收）** 的代码零分叉复用。

```mermaid
flowchart TD
    APP["上层调用方 (C/C++ App / 4.4 E2E Harness / 未来 GGML & ORT EP)"]
    RT["Host Runtime Core (sw/runtime/core/)\nnpu_ctx / npu_model / npu_kv_bind / npu_session_run\nnpub_loader (128B Header + CRC32 IEEE) & EXT_BASE_0..7 绑定"]
    HAL["Frozen Job-Level NpuHal vtable (sw/runtime/include/npu_hal.h)\nopen / close / query_caps / alloc_dma / free_dma / sync_cache / submit_and_wait / soft_reset"]
    HELPER["共享寄存器引擎 (hal/csu_mmio_helper.c)\nMMIO 序列化 / dsb sy / RW1C 单一清灯 / AXI 排空软复位 / PMU 采样"]
    PV["PVBackend (hal/pv_backend.c)\n持久化 Python Worker + POSIX mmap 48b DDR"]
    SIM["SimBackend (hal/sim_backend.cpp)\nextern C npu_sim_bridge.h -> 4.1 Verilator"]
    UIO["LinuxUioBackend (hal/linux_uio_backend.c)\n/dev/uio0 0xA0000000 + SPI 89 + CMA/udmabuf + DC CVAC/CIVAC"]

    APP --> RT
    RT --> HAL
    HAL --> PV
    HAL --> SIM
    HAL --> UIO
    SIM --> HELPER
    UIO --> HELPER
```

### 1.1 关键设计决策 A vs B 量化留痕（6 项核心取舍）

| 决策项 | 选中方案（A） | 淘汰备选方案（B / C） | 硬账与定量/工程淘汰理由 | 演进反转条件（Flip Condition） |
| :--- | :--- | :--- | :--- | :--- |
| **D1. HAL 抽象层级与 Iter-1 同步契约** | **Job-Level `NpuHal`（严格按冻结 `npu_hal.h` 8 槽 `submit_and_wait`）**；`SimBackend` 与 `LinuxUioBackend` 内部复用 `csu_mmio_helper.c` | **B1**：向 `core/` 暴露裸 `mmio_read32/write32`（Register-Level HAL）<br>**B2**：Iter-1 立即 G1.5 ECO 改为 `docs/software_design_master.md` 9 槽异步 `submit_job/wait_job` | • **B1 淘汰**：Linux 主线 `drivers/accel/`（DRM）严禁用户态直接 MMIO，裸寄存器接口会导致量产切 DRM 时 `core/` 100% 重写。<br>• **B2 淘汰**：Iter-1 锚定单核同步 2-Layer MLP 闭环，且 `sw/runtime/include/npu_hal.h` 为 G1 冻结契约（PM #15 锁定零 ECO）；`submit_and_wait` 将 RW1C 清灯唯一所有权封死在 HAL 内部，单核提交开销 `< 5 µs`。 | **Iter-2B / Gen-2**：当需要多核独立 `cmd_base[4]` 异步 Stream 流水或 DRM `ioctl` 时，新增 `npu_hal_ops_v2_t` 向下兼容扩展。 |
| **D2. KV260 Linux 驱动形态** | **用户态 `LinuxUioBackend`（内核自带 `uio_pdrv_genirq` `/dev/uio0` + `udmabuf` / CMA 连续物理内存 + `.dts` Overlay）** | **B**：Iter-1 从零编写内核模块（`platform_driver` + `char dev` + `dma_alloc_coherent` + 自定义 `ioctl`）或完整 DRM `drivers/accel/` | • **代码与调试税**：内核模块需维护 KV260 精确内核头文件树（交叉编译、模块签名、`dmesg` oops 排查），bring-up 周期增加 3–5×；而 `uio_pdrv_genirq` + `udmabuf` 在 KV260 Ubuntu 上开箱即用，整个 `LinuxUioBackend` < 450 LOC，用户态 `gdb` 可直接单步调试。<br>• **性能无损**：`mmap` 直映 `0xA000_0000` 64KB 寄存器页，MMIO 写入延迟 ~50 ns，`poll(/dev/uio0)` 中断唤醒 ~12 µs。 | 出现多进程并发抢占、IOMMU/SMMU 进程间 DMA 隔离或摄像头 zero-copy DMA-BUF 导入需求时，在 `npu_hal_ops_t` 下平滑切换 `LinuxAccelDrmBackend`（`core/` 零修改）。 |
| **D3. `.npub` Header 与校验算法** | **严格对齐冻结 `sw/compiler/ir/npub_format.py`**：128B Little-Endian Header（`<4sHHQQQQQQQQQII40s`）+ **CRC-32 IEEE 802.3（`zlib.crc32`，反射多项式 `0xEDB88320`）** | **B**：按 `docs/software_design_master.md` 表 2-1 实现 **CRC-32C（Castagnoli `0x82F63B78`）** + `isa_sha256_prefix` + 8B `Footer("BUPN")` | • **互操作红线**：冻结真源 `sw/compiler/ir/npub_format.py` 与 `test_ir_contracts.py` 已写死 `zlib.crc32` 与 128B 布局（PM #15 确认 Iter-1 不做 G1.5 ECO）。若 Runtime 用 CRC32C 将 100% 拒收编译器产物。<br>• **实现成本**：查表法 IEEE CRC-32 在 C 中仅 ~35 LOC，吞吐 > 800 MB/s（1 MB `.npub` 校验 < 1.3 ms）；`reserved[40]` 严格保留供 Iter-2B 扩展 `isa_sha256_prefix` / `EntryTable`。 | **Iter-2B（LLM 多入口 Prefill/Decode）**：通过 G1.5 ECO 统一升级 `npub_format.py` 与 `npub_loader.c`（利用 `reserved[40]` 引入版本标志位向后兼容）。 |
| **D4. `PVBackend` 从 C 调用 `4.1` Python `PV Model`** | **持久化 `python3` 子进程 Worker（`verif/pv_model/pv_worker.py`）+ `stdin/stdout` 极简二进制帧协议（`<II`）+ POSIX 共享 `mmap` 48-bit 内存区**；并预留可选 C 回调钩子 `npu_pv_set_exec_callback()` 供 Python `ctypes` 单测直调 | **B**：嵌入 CPython C-API（`#include <Python.h>` + 链接 `libpython3.14`）<br>**C**：在 `sw/runtime/hal/` 中用 C 重写一份独立 PV 解释器 | • **B 淘汰**：macOS Homebrew Python 3.14 与 KV260 Ubuntu ARM64 系统 Python 3.10/3.12 ABI、头文件路径与框架链接差异极大，维护双平台 `libpython` 构建极脆，且引入 GIL 线程状态复杂度。<br>• **C 淘汰**：严重违反角色边界与防同源共错铁律（`PV Model` 唯一归属 `4.1`）。<br>• **A 优势**：零第三方/链接依赖；进程常驻消除每次 ~30 ms Python 冷启动，单次 `SUBMIT_JOB` IPC 往返 `< 200 µs`；共享 `mmap` 实现大张量零拷贝。 | 若未来需要纯 C 嵌入式无 Python 环境运行功能模型，由 `4.1` 统一交付 C++ `libpv_model.a` 替换 Worker 后端，`pv_backend.c` 对外接口不变。 |
| **D5. `SimBackend` 48-bit 模拟 DDR 归属与缓存模拟** | **`SimBackend` 独占 48-bit 稀疏 DMA 分配器（基址 `0x0001_0000_0000ULL` > 4 GB），向 `4.1` 桥接注册连续字节段读写回调 `npu_sim_ddr_read_fn / write_fn`；可选 `strict_cache=1` 影子缓冲模式** | **B**：由 `4.1` Verilator 桥接独占大块平坦 DDR 数组，Runtime 通过 `npu_sim_ddr_read/write` 显式拷贝 | • **内存与功能优势**：分配器仅对活跃 DMA 段按需分配宿主机堆内存（48-bit 地址 `0x0001_0000_0000` 无需申请 4 GB 宿主机 RAM），并直接在每笔仿真中压力测试 `CSU_EXT_BASE_HI` 与 `CSU_CMD_BASE_HI` 非零高位。<br>• **Cache Bug 前置拦截**：默认模式（`strict_cache=0`）直接读写 `cpu_vaddr` 实现零拷贝高速仿真；开启 `strict_cache=1` 时为每块 DMA 维护独立 `dev_shadow` 镜像，仅在 `sync_cache(CLEAN/INVALIDATE)` 时同步，**在 Mac 仿真期即可 100% 抓出漏刷 Cache 的 Bug**（不必等到 KV260 上板踩坑）。 | 无需反转；回调签名同时兼容 128-bit（KV260）与 256-bit（4T）AXI 宽度，已与 `4.1`（#13）联签锁定。 |
| **D6. KV260 ARM64 用户态 Cache 一致性原语** | **默认基于 `udmabuf`（或 `dma-heap`）内核 DMA Sync API（`DMA_BUF_IOCTL_SYNC` / `udmabuf` `sync_for_device/cpu`），并支持 EL0 原生 ARM64 `DC CVAC`（Clean）+ `DC CIVAC`（Clean & Invalidate）+ `DSB SY` 快速路径** | **B1**：在用户态执行 `DC IVAC`（纯 Invalidate）<br>**B2**：映射为完全非缓存内存（`O_SYNC` / Device/Uncached） | • **B1 致命陷阱**：ARMv8-A 架构规定 **`DC IVAC` 仅限 EL1+ 特权态执行**，在 Linux EL0 用户态执行会直接触发 **`SIGILL`（Undefined Instruction）崩溃**！而 Linux ARM64 内核默认开启 `SCTLR_EL1.UCI=1`，允许 EL0 执行 `DC CVAC` 与 `DC CIVAC`（两者均安全合法，且 64B 对齐下 `DC CIVAC` 绝不会污染相邻对象）。<br>• **B2 淘汰**：非缓存映射下 Host CPU 拷贝权重/读取输出吞吐暴跌 > 10×（无法满足后续解码/预处理性能要求）。<br>• **A 优势**：优先经 `udmabuf`/`DMA_BUF_IOCTL_SYNC` 获内核态正式保证（支持全部缓存层级含 L2/SCU），对低延迟 64B `EXT_BASE_3` 控制槽可直走 EL0 `DC CVAC + DSB SY`（`< 100 ns`）。 | 迁至 `drivers/accel/` DRM 后，由内核 GEM 驱动在 `ioctl(SUBMIT)` 边界统一接管 `dma_sync_sg_for_device/cpu`。 |

---

## 二、 精确接口契约、内部数据结构与源码目录布局（Mandate #1）

### 2.1 `sw/runtime/` 源码目录与双产物构建矩阵

```text
sw/runtime/
├── docs/
│   └── p1_runtime_hal_lld.md          # [Stage 1 唯一产物] 本编码级详细设计文档
├── include/                           # [G1 冻结 SSOT — 严禁修改]
│   ├── npu_hal.h                      # 冻结 Job-Level HAL vtable + 6 个 Runtime C API
│   ├── npu_isa_v1.h                   # 自动派生 CSU MMIO 偏移、IRQ/CAP 位、ISA 常量
│   └── npu_sku_params.h               # 自动派生 M0/K0/N0/L1/EXT_ADDR_BITS 等硬件参数
├── hal/                               # [Stage 2 实现 — 多态 HAL 层]
│   ├── npu_hal_internal.h             # 内部公共定义：后端注册符号、48b 校验宏、csu_mmio_ops_t
│   ├── npu_sim_bridge.h               # [唯一权威 C ABI] SimBackend <-> 4.1 Verilator 桥接（verif/ 通过 -Isw/runtime/hal 引用）
│   ├── npu_pv_ipc.h                   # [3.3 & 4.1 联签 IPC] PVBackend <-> pv_worker.py 帧协议定义
│   ├── csu_mmio_helper.c              # 共享 Global CSU 寄存器驱动（submit_and_wait / soft_reset / query_caps）
│   ├── pv_backend.c                   # [Mac + KV260] 持久化 Python Worker + POSIX mmap 后端
│   ├── sim_backend.cpp                # [Mac 专用] Verilator 桥接后端（48b 稀疏分配器 + strict_cache）
│   └── linux_uio_backend.c            # [KV260 ARM64 专用] /dev/uio0 + udmabuf/CMA + ARM64 Cache 维护（配套 fpga/kv260/dts/npu_kv260.dtsi）
├── core/                              # [Stage 2 实现 — 与硬件后端 100% 解耦的 Runtime 核心]
│   ├── npu_crc32.h / npu_crc32.c      # CRC-32 IEEE 802.3 (0xEDB88320) 查表实现（对齐 zlib.crc32）
│   ├── npub_loader.h / npub_loader.c  # 128B Header 解析、CRC32、CAP/边界校验
│   └── npu_runtime.c                  # npu_ctx_create/destroy, npu_model_load/unload, npu_kv_bind_table, npu_session_run
├── tests/                             # [Stage 2 实现 — 3.3 开发者自测单测]
│   ├── test_runtime_unit.c            # CRC32 / .npub 负面校验 / Mock MMIO / RW1C / 48b 边界 / soft_reset
│   └── test_pv_sim_parity.cpp         # 同进程 PVBackend vs SimBackend(PHYS_K0=8/2) 逐比特对拍冒烟
└── Makefile                           # 双目标构建：mac_sim (PV+Sim) 与 kv260_arm64 (UIO+PV)
```

> **构建多态铁律（严禁用 `#ifdef` 割裂单进程对拍）**：
> - **Mac 仿真产物（`libnpu_runtime_mac.a`）**：同时编入 `pv_backend.c`（导出 `npu_hal_pv_ops`）与 `sim_backend.cpp`（导出 `npu_hal_sim_ops`），单进程可并发创建两个 `npu_runtime_ctx_t` 对同一 `.npub` 与输入缓冲逐比特对拍；**零 Linux 头依赖**（不编译 `linux_uio_backend.c`）。
> - **KV260 ARM64 真机产物（`libnpu_runtime_kv260.a`）**：同时编入 `linux_uio_backend.c`（导出 `npu_hal_uio_ops`）与 `pv_backend.c`（导出 `npu_hal_pv_ops`），单进程可在 KV260 Ubuntu 上直接执行 `LinuxUioBackend == PVBackend` 实板验收；**零 Verilator 依赖**。

### 2.2 冻结公开 ABI 摘要（引用 `sw/runtime/include/npu_hal.h`，只读不改）

所有后端与 Runtime 核心严格遵守以下冻结类型与函数签名：
- **状态码**：`npu_status_t` ∈ `{NPU_OK(0), NPU_ERR_INVALID_ARG(-1), NPU_ERR_NO_MEM(-2), NPU_ERR_CAP_MISMATCH(-3), NPU_ERR_HW_FAULT(-4), NPU_ERR_TIMEOUT(-5), NPU_ERR_IO(-6)}`
- **缓存方向**：`npu_cache_dir_t` ∈ `{NPU_CACHE_CLEAN(0), NPU_CACHE_INVALIDATE(1), NPU_CACHE_CLEAN_INVAL(2)}`
- **核心结构体**：`npu_dma_buf_t`、`npu_hw_caps_t`、`npu_job_result_t`、`npu_ctrl_slot_t`（严格 64B，`EXT_BASE_3`）、`npu_job_desc_t`
- **HAL 虚表（8 原语）**：`npu_hal_ops_t` = `{open, close, query_caps, alloc_dma, free_dma, sync_cache, submit_and_wait, soft_reset}`
- **Runtime C API（6 原语）**：`npu_ctx_create`、`npu_ctx_destroy`、`npu_model_load`、`npu_model_unload`、`npu_kv_bind_table`、`npu_session_run`

各后端通过只读全局单例导出 `const npu_hal_ops_t*`（声明于 `sw/runtime/hal/npu_hal_internal.h` 供测试与框架获取）：
```c
extern const npu_hal_ops_t npu_hal_pv_ops;    /* Mac + KV260 */
extern const npu_hal_ops_t npu_hal_sim_ops;   /* Mac only    */
extern const npu_hal_ops_t npu_hal_uio_ops;   /* KV260 only  */
```

### 2.3 内部数据结构精确定义（`npu_hal_ctx`、`npu_runtime_ctx`、`npu_model`）

#### （1）共享 `Global CSU` 抽象与多态 `npu_hal_ctx`

为避免 `SimBackend` 与 `LinuxUioBackend` 重复手写 `Global CSU` 寄存器序列、RW1C 清灯、PMU 采样与软复位排空逻辑，定义内部 MMIO 适配接口 `csu_mmio_ops_t`：

```c
/* sw/runtime/hal/npu_hal_internal.h */
#ifndef NPU_HAL_INTERNAL_H
#define NPU_HAL_INTERNAL_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "npu_hal.h"
#include "npu_sku_params.h"

#define NPU_DMA_MIN_ALIGN       64u
#define NPU_DMA_ADDR_LIMIT      (1ULL << NPU_EXT_ADDR_BITS) /* 0x0001_0000_0000_0000ULL */
#define NPU_SIM_DEFAULT_BASE    0x000100000000ULL           /* 4 GiB: 强制演练 >32-bit 48b 寻址 */
#define NPU_DEFAULT_TIMEOUT_MS  5000u
#define NPU_RESET_POLL_MAX_US   100000u                     /* 软复位排空等待上限 100 ms */

/* Global CSU IRQ 组合掩码（派生自 npu_isa_v1.h，零硬编码魔数） */
#define NPU_IRQ_FAULT_MASK ( \
    NPU_IRQ_BIT_ILLEGAL_INSN   | \
    NPU_IRQ_BIT_L1_OOB         | \
    NPU_IRQ_BIT_AXI_BUS_ERR    | \
    NPU_IRQ_BIT_EVENT_OVF      | \
    NPU_IRQ_BIT_LOOP_STACK_ERR | \
    NPU_IRQ_BIT_WDT_TIMEOUT )

#define NPU_IRQ_ALL_EN_MASK (NPU_IRQ_BIT_ALL_DONE | NPU_IRQ_FAULT_MASK) /* 0x7F */

/* CSU_CORE_STATUS[i] 位域（对齐 arch/specs/npu_isa_v1.md §2.3） */
#define CSU_CORE_STATE_SHIFT     30u
#define CSU_CORE_STATE_MASK      (0x3u << CSU_CORE_STATE_SHIFT)
#define CSU_CORE_STATE_IDLE      0u
#define CSU_CORE_STATE_RUN       1u
#define CSU_CORE_STATE_HALT      2u
#define CSU_CORE_STATE_FAULT     3u
#define CSU_CORE_CUR_PC_MASK     0x3FFFFFFFu

/* CSU_SOFT_RESET 位域（对齐 @chip-rtl #14） */
#define CSU_SOFT_RESET_GLOBAL    (1u << 31u)
#define CSU_SOFT_RESET_CORE_MASK 0x0000000Fu

/* CSU_SKU_GEOM 解码宏（对齐 @chip-rtl #14 / PM #15: 0x1040_0448） */
#define CSU_GEOM_NUM_CORES(g)    (((g) >> 28u) & 0xFu)
#define CSU_GEOM_L1_KB(g)        ((((g) >> 20u) & 0xFFu) * 64u)
#define CSU_GEOM_L2_KB(g)        ((((g) >> 12u) & 0xFFu) * 256u)
#define CSU_GEOM_MXU_CODE(g)     ((g) & 0xFFFu)

/* 后端向 csu_mmio_helper.c 提供的底层 MMIO/等待回调 */
typedef struct {
    npu_status_t (*mmio_read32)(void *priv, uint32_t offset, uint32_t *out_val);
    npu_status_t (*mmio_write32)(void *priv, uint32_t offset, uint32_t val);
    /* 可选：在写 DOORBELL 之前使能内核中断（如 UIO write(fd, &1, 4)） */
    npu_status_t (*arm_irq)(void *priv);
    /* 等待物理/虚拟 IRQ 拉高；超时返回 NPU_ERR_TIMEOUT，IO 错返回 NPU_ERR_IO */
    npu_status_t (*wait_irq)(void *priv, uint32_t timeout_ms);
    /* 软复位期间推进时间/让出 CPU（Sim: step_cycles; UIO: usleep(10)） */
    npu_status_t (*poll_delay)(void *priv);
    /* 写 Doorbell 前的硬件写屏障（ARM64: dsb sy; x86/Sim: seq_cst） */
    void         (*write_barrier)(void *priv);
} csu_mmio_ops_t;

typedef enum {
    NPU_BACKEND_PV   = 1,
    NPU_BACKEND_SIM  = 2,
    NPU_BACKEND_UIO  = 3
} npu_backend_kind_t;

/* 公开不透明类型 npu_hal_ctx 的公共头（所有后端上下文 struct 首成员）
 * 锁层级（严格无环，严禁逆序加锁防死锁）：
 *   npu_runtime_ctx.submit_lock  -->  npu_hal_ctx.hw_lock  -->  npu_hal_ctx.dma_lock
 * 注：SimBackend 在持有 hw_lock 执行 npu_sim_step_until_irq() 时，Verilator 会在同线程回调
 *     ddr_read_fn/ddr_write_fn；回调仅获取 dma_lock（绝不重入 hw_lock），彻底杜绝自死锁。
 */
struct npu_hal_ctx {
    npu_backend_kind_t kind;
    pthread_mutex_t    hw_lock;     /* 单核/Global CSU 寄存器与提交互斥锁 */
    pthread_mutex_t    dma_lock;    /* 保护 regions[] / blocks[] DMA 分配表（回调安全） */
    npu_hw_caps_t      cached_caps;
    bool               caps_valid;
};

/* 共享 Global CSU 助手函数（实现于 hal/csu_mmio_helper.c） */
npu_status_t csu_helper_init_device(const csu_mmio_ops_t *ops, void *priv, npu_hw_caps_t *out_caps);
npu_status_t csu_helper_query_caps(const csu_mmio_ops_t *ops, void *priv, npu_hw_caps_t *out_caps);
npu_status_t csu_helper_submit_and_wait(const csu_mmio_ops_t *ops, void *priv,
                                        const npu_hw_caps_t *caps,
                                        const npu_job_desc_t *job,
                                        npu_job_result_t *out_res);
npu_status_t csu_helper_soft_reset(const csu_mmio_ops_t *ops, void *priv, uint32_t core_mask);

#endif /* NPU_HAL_INTERNAL_H */
```

#### （2）三套后端私有上下文结构体

1. **48-bit 稀疏 DMA 段描述项（`PVBackend` 与 `SimBackend` 通用）**：
```c
#define NPU_MAX_DMA_REGIONS 256u

typedef struct {
    bool      in_use;
    uint64_t  handle;          /* 单调递增唯一句柄（>=1） */
    uint64_t  dma_paddr;       /* 48-bit 物理地址（默认从 0x0001_0000_0000ULL 分配） */
    size_t    size_bytes;      /* 向上对齐至 64B 的实际分配字节数 */
    void     *cpu_vaddr;       /* Host CPU 虚拟地址（PV: shm_base + shm_off; Sim: aligned_alloc） */
    void     *dev_shadow;      /* 仅 SimBackend strict_cache=1 时分配，模拟非一致性 DDR */
    uint64_t  shm_offset;      /* 仅 PVBackend 使用：POSIX mmap 文件内偏移 */
} npu_dma_region_t;
```

2. **`PVBackend` 上下文（`pv_hal_ctx_t`）**：
```c
typedef struct {
    struct npu_hal_ctx base;
    /* 持久化 Python Worker 进程控制（当未注册进程内回调时启用） */
    pid_t              worker_pid;
    int                to_worker_fd;    /* pipe write end -> worker stdin */
    int                from_worker_fd;  /* pipe read end  <- worker stdout */
    /* POSIX 共享 mmap 文件（跨进程零拷贝 48-bit 模拟 DDR） */
    int                shm_fd;
    char               shm_path[128];
    void              *shm_base;
    size_t             shm_capacity;    /* 默认 64 MiB，可通过 dev_path 参数配置 */
    size_t             shm_bump_off;    /* 64B 对齐偏移分配游标（配自由链表复用） */
    uint64_t           next_paddr;      /* 起始 0x0001_0000_0000ULL */
    uint64_t           next_handle;
    npu_dma_region_t   regions[NPU_MAX_DMA_REGIONS];
    /* 可选：Python ctypes 进程内直调钩子（绕过子进程 IPC，零序列化开销） */
    void              *inproc_user_ctx;
    npu_status_t     (*inproc_exec_fn)(void *user_ctx, const npu_job_desc_t *job,
                                       const npu_dma_region_t *regions, size_t region_cnt,
                                       npu_job_result_t *out_res);
} pv_hal_ctx_t;
```

3. **`SimBackend` 上下文（`sim_hal_ctx_t`）**：
```c
typedef struct {
    struct npu_hal_ctx base;
    void              *sim_handle;      /* 4.1 npu_sim_create() 返回的不透明句柄 */
    uint32_t           phys_k0;         /* 8 (GEN1_4T) 或 2 (KV260_ITER1_K2) */
    uint32_t           freq_mhz;        /* 1000 或 100，用于将 timeout_ms 换算为 max_cycles */
    bool               strict_cache;    /* 1=启用 dev_shadow 强校验 sync_cache 缺失 */
    uint64_t           next_paddr;      /* 起始 0x0001_0000_0000ULL（强制 48-bit >4GB） */
    uint64_t           next_handle;
    npu_dma_region_t   regions[NPU_MAX_DMA_REGIONS];
} sim_hal_ctx_t;
```

4. **`LinuxUioBackend` 上下文（`uio_hal_ctx_t`）**：
```c
#define NPU_UIO_MAX_ALLOCS 128u

typedef struct {
    bool      in_use;
    uint64_t  handle;
    size_t    offset;          /* 在连续 CMA/udmabuf 池内的 64B 对齐偏移 */
    size_t    size_bytes;      /* 64B 对齐长度 */
} uio_cma_block_t;

typedef struct {
    struct npu_hal_ctx base;
    int                uio_fd;          /* open("/dev/uio0", O_RDWR) */
    volatile uint32_t *mmio_base;       /* mmap(PROT_READ|PROT_WRITE, MAP_SHARED, 0x10000) */
    size_t             mmio_size;       /* 0x10000 (64 KB) */
    /* 连续物理内存池（默认 /dev/udmabuf0，支持 /dev/dma_heap/linux,cma 备选） */
    int                cma_fd;
    void              *cma_vaddr;
    uint64_t           cma_paddr;       /* 读自 /sys/class/u-dma-buf/udmabuf0/phys_addr */
    size_t             cma_total_bytes; /* 读自 /sys/class/u-dma-buf/udmabuf0/size */
    int                sync_for_dev_fd; /* /sys/class/u-dma-buf/udmabuf0/sync_for_device */
    int                sync_for_cpu_fd; /* /sys/class/u-dma-buf/udmabuf0/sync_for_cpu */
    uint32_t           dcache_line_bytes; /* 运行时从 ARM64 CTR_EL0 解析（KV260=64B） */
    bool               use_el0_dc_fastpath; /* 仅对 64B 控制槽/小缓冲可选 EL0 DC CVAC/CIVAC */
    uint64_t           next_handle;
    uio_cma_block_t    blocks[NPU_UIO_MAX_ALLOCS];
} uio_hal_ctx_t;
```

#### （3）Host Runtime 内部上下文与模型结构（`sw/runtime/core/npu_runtime.c`）

```c
/* 解析后的 128B .npub Header（严格逐字段对应 sw/compiler/ir/npub_format.py） */
typedef struct {
    uint8_t  magic[4];         /* "NPUB" */
    uint16_t isa_major;        /* 1 */
    uint16_t isa_minor;        /* 0 */
    uint64_t req_cap_mask;     /* 所需硬件能力位图 */
    uint64_t cmd_offset;       /* 128 (64B 对齐) */
    uint64_t cmd_size;         /* 8B 整数倍，> 0 */
    uint64_t wgt_offset;       /* 64B 对齐 */
    uint64_t wgt_size;
    uint64_t const_offset;     /* 64B 对齐 */
    uint64_t const_size;
    uint64_t arena_size;       /* Activation Arena 字节数 */
    uint64_t kv_size;          /* KV-Cache 需求字节数（MLP=0） */
    uint32_t header_crc32;     /* CRC-32 IEEE 802.3 */
    uint32_t payload_crc32;    /* CRC-32 IEEE 802.3 */
    uint8_t  reserved[40];     /* 保留位（Iter-1 期望全 0） */
} npub_header_t;

struct npu_runtime_ctx {
    const npu_hal_ops_t *hal_ops;
    npu_hal_ctx_t       *hal_ctx;
    npu_hw_caps_t        hw_caps;
    pthread_mutex_t      submit_lock;   /* 串行化 Gen-1 EXT_BASE_0..7 提交 */
    uint32_t             active_models; /* 调试/泄漏检查计数 */
    uint32_t             default_timeout_ms;
};

struct npu_model {
    npu_runtime_ctx_t   *ctx;
    npub_header_t        hdr;
    /* 模型常驻 DMA 缓冲区（均 64B 对齐、48-bit 物理地址） */
    npu_dma_buf_t        cmd_buf;       /* 指令流（必选） */
    npu_dma_buf_t        wgt_buf;       /* EXT_BASE_0: wgt_size > 0 时分配 */
    npu_dma_buf_t        arena_buf;     /* EXT_BASE_1: arena_size > 0 时分配 */
    npu_dma_buf_t        kv_buf;        /* EXT_BASE_2: 默认内置或外部绑定 */
    bool                 kv_is_external;/* true 表示由 npu_kv_bind_table 绑定，unload 不释放 */
    uint32_t             kv_max_seq_len;
    npu_dma_buf_t        ctrl_slot_buf; /* EXT_BASE_3: 固定 64B npu_ctrl_slot_t */
    npu_dma_buf_t        const_buf;     /* EXT_BASE_6: const_size > 0 时分配 */
    bool                 has_wgt;
    bool                 has_arena;
    bool                 has_kv;
    bool                 has_const;
};
```

### 2.4 与 `@verif-qa` 联签的唯一权威 `SimBackend` C ABI（`sw/runtime/hal/npu_sim_bridge.h`）

以下 `extern "C"` 头文件为全仓唯一权威定义（Stage 2 由 `sw/runtime/hal/npu_sim_bridge.h` 落地，`verif/ut/common/npu_sim_bridge.cpp` 通过 `-Isw/runtime/hal` 直接引用，严禁出现重复副本），已与 `4.1 HW DV`（#13 / #26）及 PM（#23 `P0-2`）逐字锁死：

```c
/* sw/runtime/hal/npu_sim_bridge.h — Single Canonical C ABI (3.3 sw-runtime & 4.1 verif-qa) */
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
 * (SimBackend consumes optional strict_cache=<0|1> locally and forwards unified keys to bridge.)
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

### 2.5 与 `@verif-qa` 联签的 `PVBackend` IPC 二进制协议（`sw/runtime/hal/npu_pv_ipc.h`，`P0-1` 锁定）

`pv_backend.c` 在 `open()` 时拉起持久化子进程 **`python3 verif/pv_model/pv_worker.py --shm <file_path> --shm-size <bytes> --iter1-p1`**（可通过环境变量 `NPU_PV_WORKER_CMD` 覆盖脚本/解释器路径，**不使用** `MAP_SHM`/`UNMAP_SHM` 消息），经 `stdin/stdout` 传输 Little-Endian 定长帧头 `<II`（`msg_type`, `payload_len`），**所有响应帧强制置位最高位 `msg_type | 0x8000_0000`**：

| `msg_type` | 方向 | Payload 精确二进制布局（Little-Endian，`struct` 格式） | 说明 |
| :---: | :---: | :--- | :--- |
| `0x0000_0001` (`PV_MSG_QUERY_CAPS`) | C → Py | 空（`payload_len = 0`） | 查询 `PV Model` 模拟硬件规格 |
| `0x8000_0001` (`PV_RSP_QUERY_CAPS`) | Py → C | `<i I Q I I I I`（`status, isa_ver, cap_mask, sku_geom, num_cores, l1_kb, l2_kb` = 32B） | 填充 `npu_hw_caps_t`（Iter-1: `0x01010000`, `0x1`, `0x10400448`, `1, 256, 0`） |
| `0x0000_0002` (`PV_MSG_SUBMIT_JOB`) | C → Py | 头部 `<I Q I I 8Q I`（`core_mask, cmd_paddr, cmd_len_bytes, timeout_ms, ext_base[0..7], num_regions` = 88B）+ `num_regions` × `<Q Q Q`（`dma_paddr48, size_bytes, shm_offset` = 24B/项；总长 `88 + 24*N` B） | Worker 直接通过 `--shm` 已 `mmap` 的共享文件零拷贝读写对应 48-bit 地址区间 |
| `0x8000_0002` (`PV_RSP_SUBMIT_JOB`) | Py → C | `<i Q 5I I I I`（`status, total_cycles, pipe_busy[0..4], comp_code, irq_status, fault_pc` = 44B） | 精确回填 `npu_job_result_t`（含非法指令/越界异常码与 `fault_pc`） |
| `0x0000_0003` (`PV_MSG_SOFT_RESET`) | C → Py | `<I`（`reset_word` = 4B：**`0x8000_0000` = `GLOBAL_RST`，`bits[3:0]` = `CORE_RST_MASK`**） | 复位 `PV Model` 核内状态（EVT/Loop/AGU/Shadow CSR/L1）；`pv_backend.c` 将调用方 `core_mask == 0 \|\| 0xFFFFFFFFu \|\| (core_mask & 0x80000000u)` 统一归一化为 `0x8000_0000u` 后发送 |
| `0x8000_0003` (`PV_RSP_SOFT_RESET`) | Py → C | `<i`（`status` = 4B） | 返回 `NPU_OK(0)` |
| `0x0000_0004` (`PV_MSG_SHUTDOWN`) | C → Py | 空（`payload_len = 0`） | 优雅退出 Worker 进程（可选返回 `0x8000_0004` `<i` 状态后 EOF），`close()` 中 `waitpid()` 回收防僵尸进程 |

- **进程内可选 C 回调钩子**（供 `4.4` Python `ctypes` 直接驱动 `libnpu_runtime` 时免起第二份 Python 进程）：
  `void npu_pv_set_inproc_callback(npu_hal_ctx_t *ctx, void *user_ctx, npu_pv_inproc_exec_fn fn);`（仅当 `ctx->kind == NPU_BACKEND_PV` 生效）。

### 2.6 与 `@chip-rtl` 联签的唯一权威 KV260 设备树 Overlay 契约（引用 `fpga/kv260/dts/npu_kv260.dtsi`，`P0-6` 锁定）

KV260 设备树 Overlay 全仓唯一真源归属 `2.3` 的 **`fpga/kv260/dts/npu_kv260.dtsi`**（`sw/runtime/` 不再单独维护重复 `.dts` 文件）。`LinuxUioBackend` 严格消费以下经 `@chip-rtl`（#27）与 PM（#23 `P0-6`）锁定的节点拓扑（`/dev/uio0` 匹配 `edge-npu@a0000000` 64 KB + GIC SPI 89；`/dev/udmabuf0` 提供 64 MiB CMA 连续物理内存）：

```dts
/* Authoritative Reference: fpga/kv260/dts/npu_kv260.dtsi (Owned by 2.3 chip-rtl, consumed by 3.3 LinuxUioBackend) */
/dts-v1/;
/plugin/;
/ {
    fragment@0 { target-path = "/fpga-full"; __overlay__ { firmware-name = "npu_kv260_iter1.bit.bin"; }; };
    fragment@1 {
        target-path = "/axi";
        __overlay__ {
            #address-cells = <2>; #size-cells = <2>;
            edge_npu0: edge-npu@a0000000 {
                compatible = "generic-uio";
                reg = <0x0 0xa0000000 0x0 0x00010000>;
                interrupt-parent = <&gic>;
                interrupts = <0 89 4>;
                status = "okay";
            };
        };
    };
    fragment@2 {
        target-path = "/";
        __overlay__ {
            udmabuf0 {
                compatible = "ikwzm,u-dma-buf";
                device-name = "udmabuf0";
                size = <0x04000000>;
                sync-mode = <1>;
                status = "okay";
            };
        };
    };
};
```

> **内核启动参数与设备发现契约（KV260 Ubuntu）**：`/etc/default/grub` 或 `bootargs` 中需包含 `uio_pdrv_genirq.of_id=generic-uio` 与 `cma=256M`；`LinuxUioBackend::open()` 打开 `dev_path`（默认 `/dev/uio0`）后校验 `/sys/class/uio/uio0/name` 包含 `edge-npu`、`/sys/class/uio/uio0/maps/map0/addr == 0xa0000000` 且 `size == 0x10000`，并打开 `/dev/udmabuf0`（校验 `size == 67108864` B；若系统未加载 `u-dma-buf.ko`，支持备选 `/dev/dma_heap/linux,cma` + `DMA_BUF_IOCTL_SYNC`）。

---

## 三、 核心算法与逐步骤伪码（Mandate #2）

### 3.1 `.npub` 校验、CRC-32 IEEE 与模型常驻加载（`npu_model_load`）

严格对齐 `sw/compiler/ir/npub_format.py`（128B Little-Endian Header + `zlib.crc32` 多项式 `0xEDB88320`）。

```text
ALGORITHM npu_crc32_ieee(data, len):
    // 标准 IEEE 802.3 反射多项式 0xEDB88320，结果 100% 逐比特等于 Python zlib.crc32(data) & 0xFFFFFFFF
    static uint32_t table[256] (once-initialized)
    crc = 0xFFFFFFFFu
    FOR i = 0 TO len - 1:
        crc = (crc >> 8) ^ table[(crc ^ data[i]) & 0xFFu]
    RETURN crc ^ 0xFFFFFFFFu

ALGORITHM npu_model_load(ctx, npub_data, npub_size, out_model):
    1. 参数基础防呆:
       IF ctx == NULL OR npub_data == NULL OR out_model == NULL OR npub_size < 128:
           RETURN NPU_ERR_INVALID_ARG
       *out_model = NULL

    2. 解析 128B Little-Endian Header（零未对齐 UBSan 访问，使用 memcpy/le_load 助手）:
       hdr.magic        = bytes[0..3]
       hdr.isa_major    = read_le16(bytes + 4)
       hdr.isa_minor    = read_le16(bytes + 6)
       hdr.req_cap_mask = read_le64(bytes + 8)
       hdr.cmd_offset   = read_le64(bytes + 16)
       hdr.cmd_size     = read_le64(bytes + 24)
       hdr.wgt_offset   = read_le64(bytes + 32)
       hdr.wgt_size     = read_le64(bytes + 40)
       hdr.const_offset = read_le64(bytes + 48)
       hdr.const_size   = read_le64(bytes + 56)
       hdr.arena_size   = read_le64(bytes + 64)
       hdr.kv_size      = read_le64(bytes + 72)
       hdr.header_crc32 = read_le32(bytes + 80)
       hdr.payload_crc32= read_le32(bytes + 84)
       hdr.reserved     = bytes[88..127]

    3. Magic 与 ISA 版本校验:
       IF memcmp(hdr.magic, "NPUB", 4) != 0:
           RETURN NPU_ERR_INVALID_ARG
       hw_major = (ctx->hw_caps.isa_ver >> 16) & 0xFFu
       IF hdr.isa_major != hw_major:
           RETURN NPU_ERR_CAP_MISMATCH

    4. Header CRC-32 与 Payload CRC-32 完整性校验:
       uint8_t hdr_copy[128]
       memcpy(hdr_copy, npub_data, 128)
       memset(hdr_copy + 80, 0, 4) // 仅清零 header_crc32 字段，保持 payload_crc32 与 reserved 不变
       IF npu_crc32_ieee(hdr_copy, 128) != hdr.header_crc32:
           RETURN NPU_ERR_INVALID_ARG
       IF npu_crc32_ieee(npub_data + 128, npub_size - 128) != hdr.payload_crc32:
           RETURN NPU_ERR_INVALID_ARG

    5. 硬件能力掩码与几何校验:
       IF (hdr.req_cap_mask & ~ctx->hw_caps.cap_mask) != 0ULL:
           RETURN NPU_ERR_CAP_MISMATCH
       IF ctx->hw_caps.num_cores == 0 OR ctx->hw_caps.l1_kb == 0:
           RETURN NPU_ERR_CAP_MISMATCH

    6. 段偏移、对齐与整数溢出安全检查:
       IF hdr.cmd_size == 0 OR (hdr.cmd_size % 8) != 0 OR hdr.cmd_size > UINT32_MAX:
           RETURN NPU_ERR_INVALID_ARG
       FOR each section (off, sz) in [(cmd_offset, cmd_size), (wgt_offset, wgt_size), (const_offset, const_size)]:
           IF (off & 63ULL) != 0ULL:                  // 所有区段起始必须 64B 对齐
               RETURN NPU_ERR_INVALID_ARG
           IF off < 128ULL OR off > npub_size OR sz > (npub_size - off): // 防 u64 回绕
               RETURN NPU_ERR_INVALID_ARG

    7. 分配常驻 64B 对齐 48-bit DMA 缓冲并清理 Cache（任何一步失败均 goto cleanup 零泄漏回滚）:
       model = calloc(1, sizeof(npu_model_t))
       model->ctx = ctx; model->hdr = hdr

       // (a) Command Stream Buffer (必选)
       CHECK(hal->alloc_dma(hal_ctx, hdr.cmd_size, 64, &model->cmd_buf))
       memcpy(model->cmd_buf.cpu_vaddr, npub_data + hdr.cmd_offset, hdr.cmd_size)
       CHECK(hal->sync_cache(hal_ctx, &model->cmd_buf, NPU_CACHE_CLEAN))

       // (b) EXT_BASE_0: Static Weights + Bias + Scale/ZP
       IF hdr.wgt_size > 0:
           CHECK(hal->alloc_dma(hal_ctx, hdr.wgt_size, 64, &model->wgt_buf))
           memcpy(model->wgt_buf.cpu_vaddr, npub_data + hdr.wgt_offset, hdr.wgt_size)
           CHECK(hal->sync_cache(hal_ctx, &model->wgt_buf, NPU_CACHE_CLEAN))
           model->has_wgt = true

       // (c) EXT_BASE_1: Activation Arena (NPU RW, 初始化清零防未定义残留)
       IF hdr.arena_size > 0:
           CHECK(hal->alloc_dma(hal_ctx, hdr.arena_size, 64, &model->arena_buf))
           memset(model->arena_buf.cpu_vaddr, 0, model->arena_buf.size_bytes)
           CHECK(hal->sync_cache(hal_ctx, &model->arena_buf, NPU_CACHE_CLEAN))
           model->has_arena = true

       // (d) EXT_BASE_2: KV-Cache Pool（若 kv_size > 0 预分配；允许后续 npu_kv_bind_table 覆盖）
       IF hdr.kv_size > 0:
           CHECK(hal->alloc_dma(hal_ctx, hdr.kv_size, 64, &model->kv_buf))
           memset(model->kv_buf.cpu_vaddr, 0, model->kv_buf.size_bytes)
           CHECK(hal->sync_cache(hal_ctx, &model->kv_buf, NPU_CACHE_CLEAN))
           model->has_kv = true; model->kv_is_external = false

       // (e) EXT_BASE_3: 64B 对齐 Runtime Control Slot (npu_ctrl_slot_t)
       CHECK(hal->alloc_dma(hal_ctx, sizeof(npu_ctrl_slot_t), 64, &model->ctrl_slot_buf))
       memset(model->ctrl_slot_buf.cpu_vaddr, 0, sizeof(npu_ctrl_slot_t))
       CHECK(hal->sync_cache(hal_ctx, &model->ctrl_slot_buf, NPU_CACHE_CLEAN))

       // (f) EXT_BASE_6: Static Const / LUT
       IF hdr.const_size > 0:
           CHECK(hal->alloc_dma(hal_ctx, hdr.const_size, 64, &model->const_buf))
           memcpy(model->const_buf.cpu_vaddr, npub_data + hdr.const_offset, hdr.const_size)
           CHECK(hal->sync_cache(hal_ctx, &model->const_buf, NPU_CACHE_CLEAN))
           model->has_const = true

    8. ctx->active_models++ ; *out_model = model ; RETURN NPU_OK

    cleanup:
       // 逆序释放已分配 DMA 缓冲，确保零资源泄漏
       free all allocated buffers in model; free(model); RETURN err_code
```

### 3.2 DMA 分配、64B 对齐与 48-bit 物理地址边界控制（`alloc_dma` / `free_dma`）

```text
ALGORITHM hal_alloc_dma_common_validate(size_bytes, align, out_buf):
    IF size_bytes == 0 OR out_buf == NULL:
        RETURN NPU_ERR_INVALID_ARG
    IF align == 0:
        eff_align = 64
    ELSE:
        IF (align & (align - 1)) != 0:   // 必须为 2 的幂
            RETURN NPU_ERR_INVALID_ARG
        eff_align = max(align, 64)       // 强制 >= 64B (ARM64/x86 D-Cache Line & AXI 对齐)
    IF size_bytes > SIZE_MAX - (eff_align - 1):
        RETURN NPU_ERR_INVALID_ARG
    alloc_size = (size_bytes + 63) & ~63 // 强制向上取整为 64B 倍数，避免 Cache 刷洗伪共享

ALGORITHM sim_alloc_dma(ctx, size_bytes, align, out_buf):
    1. 执行 hal_alloc_dma_common_validate -> (eff_align, alloc_size)
    2. 在 regions[] 中找空闲槽 slot（无空闲返回 NPU_ERR_NO_MEM）
    3. 计算 48-bit 模拟物理地址:
       paddr = align_up_u64(ctx->next_paddr, eff_align) // 起始 0x0001_0000_0000ULL (>4GB)
       IF paddr >= NPU_DMA_ADDR_LIMIT OR alloc_size > (NPU_DMA_ADDR_LIMIT - paddr):
           RETURN NPU_ERR_NO_MEM
    4. 分配 64B 对齐宿主机内存:
       posix_memalign(&cpu_va, eff_align, alloc_size); memset(cpu_va, 0, alloc_size)
       IF ctx->strict_cache:
           posix_memalign(&dev_shadow, eff_align, alloc_size)
           memset(dev_shadow, 0xA5, alloc_size) // 毒化未同步设备镜像，立即暴露漏调 sync_cache(CLEAN)!
    5. 记录 region 项，ctx->next_paddr = paddr + alloc_size + 4096 (留 4KB 保护页防越界误命中)
    6. 填充 out_buf = {cpu_va, paddr, alloc_size, dmabuf_fd=-1, handle=++ctx->next_handle}
    7. RETURN NPU_OK

ALGORITHM sim_sync_cache(ctx, buf, dir):
    // strict_cache=0 时为 no-op（零拷贝直访 cpu_vaddr）；strict_cache=1 时强制镜像同步以拦截漏刷 Cache
    IF NOT ctx->strict_cache: RETURN NPU_OK
    LOCK(ctx->base.dma_lock); r = find_region_by_handle(ctx, buf->handle)
    IF r == NULL: UNLOCK; RETURN NPU_ERR_INVALID_ARG
    IF dir == NPU_CACHE_CLEAN OR dir == NPU_CACHE_CLEAN_INVAL:
        memcpy(r->dev_shadow, r->cpu_vaddr, r->size_bytes)
    IF dir == NPU_CACHE_INVALIDATE OR dir == NPU_CACHE_CLEAN_INVAL:
        memcpy(r->cpu_vaddr, r->dev_shadow, r->size_bytes)
    UNLOCK(ctx->base.dma_lock); RETURN NPU_OK

ALGORITHM sim_ddr_read_cb / sim_ddr_write_cb(user_ctx, paddr48, data, len):
    LOCK(ctx->base.dma_lock)
    r = find_region_covering(ctx, paddr48, len) // 要求 [paddr48, paddr48+len) 完整落入单 region
    IF r == NULL: UNLOCK; RETURN NPU_SIM_AXI_DECERR(3)
    base = ctx->strict_cache ? r->dev_shadow : r->cpu_vaddr
    off  = paddr48 - r->dma_paddr
    IF read:  memcpy(data, (uint8_t*)base + off, len)
    IF write: memcpy((uint8_t*)base + off, data, len)
    UNLOCK(ctx->base.dma_lock); RETURN NPU_SIM_AXI_OKAY(0)

ALGORITHM uio_alloc_dma(ctx, size_bytes, align, out_buf):
    1. 执行 hal_alloc_dma_common_validate -> (eff_align, alloc_size)
    2. First-Fit 遍历 cma_total_bytes 内未占用区间，按 (cma_paddr + offset) % eff_align == 0 寻找连续块
    3. 断言 (cma_paddr + offset + alloc_size) <= NPU_DMA_ADDR_LIMIT
    4. 填充 out_buf = {cma_vaddr + offset, cma_paddr + offset, alloc_size, dmabuf_fd=-1, handle}
    5. RETURN NPU_OK
```

### 3.3 `Global CSU` 提交、Doorbell、IRQ 等待、单一 RW1C 清灯与异常恢复（`csu_mmio_helper.c`）

```mermaid
sequenceDiagram
    participant RT as "Host Runtime (npu_session_run)"
    participant HAL as "HAL (csu_mmio_helper)"
    participant HW as "Global CSU / RTL / KV260"

    RT->>HAL: "sync_cache(ctrl_slot + input, CLEAN)"
    RT->>HAL: "submit_and_wait(job, &res)"
    HAL->>HAL: "lock(hw_lock) & validate 48b/64B/8B"
    HAL->>HW: "Write CSU_EXT_BASE_LO/HI[0..7]"
    HAL->>HW: "Write CMD_BASE_LO/HI[0] & CMD_LEN[0]"
    HAL->>HW: "arm_irq (UIO unmask) + Write CSU_IRQ_ENABLE(0x7F)"
    HAL->>HAL: "write_barrier (ARM64 dsb sy)"
    HAL->>HW: "Write CSU_CORE_DOORBELL[0] = 1"
    HW-->>HW: "Clear EVT/Loop/AGU/PERF, Fetch & Run"
    HW-->>HAL: "Assert irq_out (ALL_DONE or FAULT)"
    HAL->>HW: "Read CSU_IRQ_STATUS, COMP_CODE, CORE_STATUS, PERF_CYCLE/PIPE_BUSY"
    HAL->>HW: "Write CSU_IRQ_STATUS = latched (Single-Owner RW1C)"
    alt "Fault or Timeout"
        HAL->>HW: "Write CSU_SOFT_RESET -> Poll IDLE -> Re-arm CSU_IRQ_ENABLE"
        HAL-->>RT: "NPU_ERR_HW_FAULT / NPU_ERR_TIMEOUT"
    else "ALL_DONE"
        HAL-->>RT: "NPU_OK + npu_job_result_t"
        RT->>HAL: "sync_cache(output, INVALIDATE)"
    end
```

```text
ALGORITHM csu_helper_submit_and_wait(ops, priv, caps, job, out_res):
    1. 严格输入校验:
       IF job == NULL OR out_res == NULL: RETURN NPU_ERR_INVALID_ARG
       memset(out_res, 0, sizeof(*out_res))
       IF job->core_mask == 0 OR (job->core_mask & ~((1u << caps->num_cores) - 1u)) != 0:
           RETURN NPU_ERR_INVALID_ARG
       IF job->cmd_len_bytes == 0 OR (job->cmd_len_bytes & 7u) != 0:
           RETURN NPU_ERR_INVALID_ARG
       IF (job->cmd_paddr & 63ULL) != 0 OR job->cmd_paddr >= NPU_DMA_ADDR_LIMIT
          OR (job->cmd_paddr + job->cmd_len_bytes) > NPU_DMA_ADDR_LIMIT:
           RETURN NPU_ERR_INVALID_ARG
       FOR k = 0 TO 7:
           IF job->ext_base[k] != 0:
               IF (job->ext_base[k] & 63ULL) != 0 OR job->ext_base[k] >= NPU_DMA_ADDR_LIMIT:
                   RETURN NPU_ERR_INVALID_ARG

    2. 写入 8 组 48-bit 外部基址表 (CSU_EXT_BASE0_LO=0x0100, STRIDE=8):
       FOR k = 0 TO 7:
           base_off = CSU_EXT_BASE0_LO + k * CSU_EXT_BASE_STRIDE
           CHECK(ops->mmio_write32(priv, base_off + 0, (uint32_t)(job->ext_base[k] & 0xFFFFFFFFULL)))
           CHECK(ops->mmio_write32(priv, base_off + 4, (uint32_t)((job->ext_base[k] >> 32) & 0xFFFFULL)))

    3. 写入 Core 0 指令流基址与字节长度 (CSU_CORE0_BASE=0x0040):
       c0 = CSU_CORE0_BASE
       CHECK(ops->mmio_write32(priv, c0 + CSU_CORE_CMD_BASE_LO_OFF, (uint32_t)(job->cmd_paddr & 0xFFFFFFFFULL)))
       CHECK(ops->mmio_write32(priv, c0 + CSU_CORE_CMD_BASE_HI_OFF, (uint32_t)((job->cmd_paddr >> 32) & 0xFFFFULL)))
       CHECK(ops->mmio_write32(priv, c0 + CSU_CORE_CMD_LEN_OFF,     job->cmd_len_bytes))

    4. 清除历史残灯 & 预使能中断（必须在写 DOORBELL 前执行，防 UIO 丢中断竞态）:
       uint32_t stale_irq = 0
       CHECK(ops->mmio_read32(priv, CSU_IRQ_STATUS, &stale_irq))
       IF stale_irq != 0:
           CHECK(ops->mmio_write32(priv, CSU_IRQ_STATUS, stale_irq))
       CHECK(ops->mmio_write32(priv, CSU_IRQ_ENABLE, NPU_IRQ_ALL_EN_MASK))
       IF ops->arm_irq != NULL:
           CHECK(ops->arm_irq(priv)) // LinuxUioBackend: write(uio_fd, &1, 4)

    5. 硬件写屏障 + 按响门铃:
       ops->write_barrier(priv)      // ARM64: dsb sy; 确保前面所有 DMA Clean 与 MMIO 全局可见
       CHECK(ops->mmio_write32(priv, c0 + CSU_CORE_DOORBELL_OFF, 1u))

    6. 阻塞等待中断（带超时保护）:
       eff_timeout = (job->timeout_ms > 0) ? job->timeout_ms : NPU_DEFAULT_TIMEOUT_MS
       wait_rc = ops->wait_irq(priv, eff_timeout)

    7. 采集现场快照（无论成功/超时/故障均完整采集，供 4.4 / 1.4 诊断）:
       uint32_t irq_st = 0, core_st = 0, comp = 0, cyc_lo = 0, cyc_hi = 0
       ops->mmio_read32(priv, CSU_IRQ_STATUS, &irq_st)
       ops->mmio_read32(priv, c0 + CSU_CORE_STATUS_OFF, &core_st)
       ops->mmio_read32(priv, c0 + CSU_CORE_COMP_CODE_OFF, &comp)
       ops->mmio_read32(priv, CSU_PERF_CYCLE_LO, &cyc_lo)
       ops->mmio_read32(priv, CSU_PERF_CYCLE_HI, &cyc_hi)
       out_res->total_cycles = ((uint64_t)cyc_hi << 32) | cyc_lo
       FOR p = 0 TO 4:
           ops->mmio_read32(priv, CSU_PERF_PIPE_BUSY0 + p * CSU_PERF_PIPE_BUSY_STRIDE, &out_res->pipe_busy[p])
       out_res->irq_status = irq_st
       out_res->comp_code  = comp & 0xFFFFu
       out_res->fault_pc   = core_st & CSU_CORE_CUR_PC_MASK

    8. 单一所有权 RW1C 清灯（仅清除本次读到的锁存位，绝不误清后续新事件）:
       IF irq_st != 0:
           ops->mmio_write32(priv, CSU_IRQ_STATUS, irq_st)

    9. 结果判定与自动异常恢复:
       IF wait_rc == NPU_ERR_TIMEOUT:
           csu_helper_soft_reset(ops, priv, job->core_mask)
           RETURN NPU_ERR_TIMEOUT
       IF wait_rc != NPU_OK:
           RETURN wait_rc
       IF (irq_st & NPU_IRQ_FAULT_MASK) != 0:
           csu_helper_soft_reset(ops, priv, job->core_mask)
           // 若仅硬件看门狗超时，映射为 NPU_ERR_TIMEOUT；其余硬件异常映射为 NPU_ERR_HW_FAULT
           IF (irq_st & NPU_IRQ_FAULT_MASK) == NPU_IRQ_BIT_WDT_TIMEOUT:
               RETURN NPU_ERR_TIMEOUT
           RETURN NPU_ERR_HW_FAULT
       IF (irq_st & NPU_IRQ_BIT_ALL_DONE) == 0:
           RETURN NPU_ERR_IO // 伪中断（Spurious IRQ）
       RETURN NPU_OK
```

### 3.4 软复位与 AXI 在途事务排空恢复算法（`csu_helper_soft_reset`）

严格遵循 `@chip-rtl` #14 规范：写 `CSU_SOFT_RESET` 后硬件自动排空在途 AXI Burst 再切回 `STATE == IDLE(0)`；`GLOBAL_RST (bit 31)` 会清零 `CSU_IRQ_ENABLE`，驱动必须自动重配 `CSU_IRQ_ENABLE = 0x7F` 以防后续任务永久静音！

```text
ALGORITHM csu_helper_soft_reset(ops, priv, core_mask):
    1. 构造复位字（与 CSU_SOFT_RESET 硬件位域及 PVBackend P0-1 协议统一）：
       IF core_mask == 0 OR core_mask == 0xFFFFFFFFu OR (core_mask & CSU_SOFT_RESET_GLOBAL) != 0:
           rst_word = CSU_SOFT_RESET_GLOBAL         // 0x8000_0000 (bit[31]=1): 全片复位（含 IRQ_ENABLE 清零）
           is_global = true
       ELSE:
           IF (core_mask & ~CSU_SOFT_RESET_CORE_MASK) != 0:
               RETURN NPU_ERR_INVALID_ARG
           rst_word = core_mask & CSU_SOFT_RESET_CORE_MASK
           is_global = false

    2. 触发软复位:
       CHECK(ops->mmio_write32(priv, CSU_SOFT_RESET, rst_word))
       ops->write_barrier(priv)

    3. 轮询等待目标核完成 AXI 排空并回到 IDLE (STATE == 0; P0-5 保证 RESET_DRAIN 对外映射为 RUN=1 而非 IDLE):
       FOR attempt = 0 TO 10000: // 最长 100 ms (UIO: 10us/次) 或 100k cycles (Sim: 10 cyc/次)
           ops->poll_delay(priv)
           all_idle = true
           FOR core = 0 TO 0: // Gen-1 单核；Gen-2 遍历 (core_mask & (1<<core))
               uint32_t st = 0
               CHECK(ops->mmio_read32(priv, CSU_CORE0_BASE + core * CSU_CORE_STRIDE + CSU_CORE_STATUS_OFF, &st))
               IF ((st & CSU_CORE_STATE_MASK) >> CSU_CORE_STATE_SHIFT) != CSU_CORE_STATE_IDLE:
                   all_idle = false
           IF all_idle:
               BREAK
       IF NOT all_idle:
           RETURN NPU_ERR_TIMEOUT // AXI 总线死锁无法排空

    4. 清残余中断并强制恢复 CSU_IRQ_ENABLE（杜绝软复位后中断永久静音）:
       uint32_t rem_irq = 0
       ops->mmio_read32(priv, CSU_IRQ_STATUS, &rem_irq)
       IF rem_irq != 0:
           ops->mmio_write32(priv, CSU_IRQ_STATUS, rem_irq)
       CHECK(ops->mmio_write32(priv, CSU_IRQ_ENABLE, NPU_IRQ_ALL_EN_MASK))
       RETURN NPU_OK
```

### 3.5 ARM64 Cache Clean / Invalidate 与 `LinuxUioBackend` 中断等待

```text
ALGORITHM arm64_query_dcache_line_bytes():
    #if defined(__aarch64__)
        uint64_t ctr_el0
        __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr_el0))
        dminline = (ctr_el0 >> 16) & 0xFu
        RETURN 4u << dminline        // Cortex-A53 (KV260): dminline=4 -> 64 bytes
    #else
        RETURN 64u
    #endif

ALGORITHM uio_sync_cache(ctx, buf, dir):
    1. 校验 buf != NULL, buf->cpu_vaddr != NULL, buf->size_bytes > 0
       校验 buf 属于 ctx CMA 区间：[cma_paddr, cma_paddr + cma_total_bytes)
       rel_off = buf->dma_paddr - ctx->cma_paddr

    2. 路径 1（默认首选 — 内核态正式 DMA 同步，覆盖 L1 + L2 + SCU）:
       IF NOT ctx->use_el0_dc_fastpath AND ctx->sync_for_dev_fd >= 0:
           // u-dma-buf sysfs: 写入 "(offset << 32) | (size << 0)" 或通过 udmabuf ioctl
           // 具体接口按 u-dma-buf 规范写 sync_offset / sync_size / sync_direction 后触发 sync_for_device(1) 或 sync_for_cpu(1)
           IF dir == NPU_CACHE_CLEAN OR dir == NPU_CACHE_CLEAN_INVAL:
               trigger_udmabuf_sync(ctx, rel_off, buf->size_bytes, TO_DEVICE)
           IF dir == NPU_CACHE_INVALIDATE OR dir == NPU_CACHE_CLEAN_INVAL:
               trigger_udmabuf_sync(ctx, rel_off, buf->size_bytes, FROM_DEVICE)
           RETURN NPU_OK

    3. 路径 2（EL0 ARM64 快速路径 — 适用于 64B EXT_BASE_3 控制槽 <100ns 刷洗或无 sysfs 同步环境）:
       #if defined(__aarch64__)
           uintptr_t start = (uintptr_t)buf->cpu_vaddr & ~(uintptr_t)(ctx->dcache_line_bytes - 1)
           uintptr_t end   = (uintptr_t)buf->cpu_vaddr + buf->size_bytes
           IF dir == NPU_CACHE_CLEAN:
               FOR addr = start; addr < end; addr += ctx->dcache_line_bytes:
                   __asm__ volatile("dc cvac, %0" :: "r"(addr) : "memory")
           ELSE: // NPU_CACHE_INVALIDATE 或 NPU_CACHE_CLEAN_INVAL — 严禁在 EL0 用 dc ivac (触发 SIGILL)!
               FOR addr = start; addr < end; addr += ctx->dcache_line_bytes:
                   __asm__ volatile("dc civac, %0" :: "r"(addr) : "memory")
           __asm__ volatile("dsb sy" ::: "memory")
       #endif
       RETURN NPU_OK

ALGORITHM uio_wait_irq(ctx, timeout_ms):
    deadline_ns = clock_gettime_monotonic_ns() + (uint64_t)timeout_ms * 1000000ULL
    LOOP:
        now_ns = clock_gettime_monotonic_ns()
        IF now_ns >= deadline_ns: RETURN NPU_ERR_TIMEOUT
        rem_ms = (int)((deadline_ns - now_ns + 999999ULL) / 1000000ULL)
        struct pollfd pfd = { .fd = ctx->uio_fd, .events = POLLIN }
        rc = poll(&pfd, 1, rem_ms)
        IF rc < 0:
            IF errno == EINTR: CONTINUE          // 信号中断安全重试，不丢失剩余超时
            RETURN NPU_ERR_IO
        IF rc == 0:
            RETURN NPU_ERR_TIMEOUT
        IF (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0:
            RETURN NPU_ERR_IO
        uint32_t irq_cnt = 0
        IF read(ctx->uio_fd, &irq_cnt, sizeof(irq_cnt)) != sizeof(irq_cnt):
            RETURN NPU_ERR_IO
        RETURN NPU_OK
```

### 3.6 `npu_session_run`（含 `< 5 µs` `seq_pos` 注入与全槽位 `EXT_BASE_0..7` 绑定）

```text
ALGORITHM npu_session_run(model, input_buf, output_buf, seq_pos, out_res):
    1. 参数与对齐校验:
       IF model == NULL OR model->ctx == NULL OR input_buf == NULL OR output_buf == NULL OR out_res == NULL:
           RETURN NPU_ERR_INVALID_ARG
       IF input_buf->dma_paddr == 0 OR (input_buf->dma_paddr & 63ULL) != 0 OR input_buf->size_bytes == 0:
           RETURN NPU_ERR_INVALID_ARG
       IF output_buf->dma_paddr == 0 OR (output_buf->dma_paddr & 63ULL) != 0 OR output_buf->size_bytes == 0:
           RETURN NPU_ERR_INVALID_ARG

    2. 加提交互斥锁（保护 Gen-1 全局 CSU_EXT_BASE[0..7] 与 ctrl_slot 并发更新）:
       pthread_mutex_lock(&model->ctx->submit_lock)

    3. 写入 64B 对齐 EXT_BASE_3 动态控制槽（Decode < 5 µs 快速路径）并刷单行 Cache:
       npu_ctrl_slot_t *slot = (npu_ctrl_slot_t *)model->ctrl_slot_buf.cpu_vaddr
       slot->seq_pos           = seq_pos
       slot->max_seq_len       = model->kv_max_seq_len
       slot->kv_page_tbl_paddr = 0ULL // Iter-1/Gen-1 连续 KV；Gen-2 Paged KV 填充页表 48b 地址
       rc = hal->sync_cache(hal_ctx, &model->ctrl_slot_buf, NPU_CACHE_CLEAN)
       IF rc != NPU_OK: goto unlock

    4. 刷洗用户输入张量 Cache（CPU -> NPU DMA）:
       rc = hal->sync_cache(hal_ctx, input_buf, NPU_CACHE_CLEAN)
       IF rc != NPU_OK: goto unlock

    5. 组装 npu_job_desc_t（严格对齐 arch/specs/npu_isa_v1.md 表 2-3 & @sw-compiler #12）:
       npu_job_desc_t job = {0}
       job.core_mask     = 0x1u
       job.cmd_paddr     = model->cmd_buf.dma_paddr
       job.cmd_len_bytes = (uint32_t)model->hdr.cmd_size
       job.ext_base[0]   = model->has_wgt   ? model->wgt_buf.dma_paddr   : 0ULL
       job.ext_base[1]   = model->has_arena ? model->arena_buf.dma_paddr : 0ULL
       job.ext_base[2]   = model->has_kv    ? model->kv_buf.dma_paddr    : 0ULL
       job.ext_base[3]   = model->ctrl_slot_buf.dma_paddr
       job.ext_base[4]   = input_buf->dma_paddr
       job.ext_base[5]   = output_buf->dma_paddr
       job.ext_base[6]   = model->has_const ? model->const_buf.dma_paddr : 0ULL
       job.ext_base[7]   = 0ULL
       job.timeout_ms    = model->ctx->default_timeout_ms

    6. 下发任务并阻塞等待完成:
       rc = hal->submit_and_wait(hal_ctx, &job, out_res)

    7. 若执行成功，失效输出张量 Cache（NPU DMA -> CPU）:
       IF rc == NPU_OK:
           rc = hal->sync_cache(hal_ctx, output_buf, NPU_CACHE_INVALIDATE)

    unlock:
       pthread_mutex_unlock(&model->ctx->submit_lock)
       RETURN rc
```

---

## 四、 边界条件、故障处理与 `npu_status_t` 错误码映射表（Mandate #3）

### 4.1 全边界与角例处置规则

| 边界 / 异常场景 | 检测位置 | 精确处理动作 | 返回码 (`npu_status_t`) |
| :--- | :--- | :--- | :--- |
| 任意公开 API 传入 `NULL` 指针（析构函数 `close/free_dma/ctx_destroy/model_unload` 除外） | 入口参数校验 | 直接拒绝，不修改任何硬件状态；析构函数对 `NULL` 安全空返回（no-op） | `NPU_ERR_INVALID_ARG` |
| `alloc_dma(size == 0)` 或 `align` 非 2 的幂 | `alloc_dma` | 直接拒绝，不消耗槽位 | `NPU_ERR_INVALID_ARG` |
| `alloc_dma(size)` 非 64B 整数倍（如 13B、100B） | `alloc_dma` | 向上圆整至 64B 整数倍（`alloc_size = align_up(size, 64)`），写入 `out_buf->size_bytes` | `NPU_OK` |
| 48-bit 物理地址越界：`dma_paddr >= (1ULL << 48)` 或 `dma_paddr + size > (1ULL << 48)` | `alloc_dma` / `submit_and_wait` | 拒绝分配或提交，严禁静默截断高位 `[63:48]` | `NPU_ERR_NO_MEM` / `NPU_ERR_INVALID_ARG` |
| 48-bit 高位演练地址（如 `0x0001_0000_0000ULL` > 4 GB） | `PVBackend` / `SimBackend` / `csu_mmio_helper` | 全链路 `uint64_t` 拆分写 `LO[31:0]` 与 `HI[15:0]`，确保高位零丢失 | `NPU_OK` |
| `.npub` 截断（`< 128B`）、坏 Magic（非 `"NPUB"`）、`header_crc32` 或 `payload_crc32` 失配 | `npub_loader.c` | 立即拒载，不分配任何 DMA 缓冲 | `NPU_ERR_INVALID_ARG` |
| `.npub` 段偏移未 64B 对齐、`off + sz` 发生 `uint64_t` 回绕、`cmd_size == 0` 或 `cmd_size % 8 != 0` | `npub_loader.c` | 立即拒载（防越界拷贝 / 崩溃） | `NPU_ERR_INVALID_ARG` |
| `.npub` 中 `wgt_size == 0` / `const_size == 0` / `arena_size == 0` / `kv_size == 0` | `npu_model_load` | 合法！跳过对应 DMA 分配，对应 `ext_base[k]` 填 `0ULL` | `NPU_OK` |
| `hdr.isa_major != hw_major` 或 `(hdr.req_cap_mask & ~hw.cap_mask) != 0` 或 `hw.num_cores == 0` | `npu_model_load` | 拒载，严禁向不支持该扩展的硬件下发指令流 | `NPU_ERR_CAP_MISMATCH` |
| `npu_model_load` 中途某段 `alloc_dma` 内存不足 | `npu_model_load` | 逆序 `free_dma` 已成功分配的所有前置段，零内存泄漏 | `NPU_ERR_NO_MEM` |
| `npu_kv_bind_table` 覆盖预分配内部 KV 或绑定新外部 KV 池 | `npu_kv_bind_table` | 校验 `kv_pool` 64B 对齐与 48b 边界；若此前持有内部 `kv_buf` 则先释放；标记 `kv_is_external=true` | `NPU_OK` / `NPU_ERR_INVALID_ARG` |
| `SimBackend` 模拟 DDR 回调收到未映射/越界 `paddr48`（或命中 `fault_addr`） | `sim_backend.cpp` 回调 | 返回 `NPU_SIM_AXI_DECERR(3)` / `SLVERR(2)`，RTL 侧排空后置位 `NPU_IRQ_BIT_AXI_BUS_ERR` | 触发 `NPU_ERR_HW_FAULT` |
| 硬件触发 `ILLEGAL_INSN (b1)` / `L1_OOB (b2)` / `AXI_BUS_ERR (b3)` / `EVENT_OVF (b4)` / `LOOP_STACK_ERR (b5)` | `csu_mmio_helper.c` | 锁存 `irq_status`/`fault_pc`/`comp_code` → 单一 RW1C 清灯 → 自动执行 `soft_reset`（等 AXI 排空 + 重配 `IRQ_ENABLE`） | `NPU_ERR_HW_FAULT` |
| 硬件看门狗 `WDT_TIMEOUT (b6)` 或 Host `poll`/`step_until_irq` 超时 | `csu_mmio_helper.c` | 锁存现场 → RW1C 清灯 → 自动执行 `soft_reset` 恢复健康状态供后续任务复用 | `NPU_ERR_TIMEOUT` |
| `poll(/dev/uio0)` 遇 `EINTR` | `linux_uio_backend.c` | 按 `CLOCK_MONOTONIC` 剩余截止时间继续等待，不误报超时/IO 错 | 继续等待 |
| `/dev/uio0` 或 `/dev/udmabuf0` 打不开、`pv_worker.py` 崩溃/管道 EOF | `linux_uio_backend.c` / `pv_backend.c` | 清理资源并向上报 IO 错误 | `NPU_ERR_IO` |

### 4.2 `npu_status_t` 全量映射速查表

| 枚举名 | 数值 | 典型触发原因 | 恢复策略 |
| :--- | :---: | :--- | :--- |
| `NPU_OK` | `0` | 操作成功且 `ALL_DONE=1, FAULT_MASK=0` | 正常继续 |
| `NPU_ERR_INVALID_ARG` | `-1` | 空指针、非法对齐、`.npub` 坏 Magic/CRC32/段越界、非法 `core_mask`/`cmd_len` | 检查调用参数或 `.npub` 文件完整性 |
| `NPU_ERR_NO_MEM` | `-2` | 宿主机堆、`shm` 池、CMA 池或 48b 地址空间耗尽 | 释放闲置缓冲或增大 `udmabuf`/`shm` 容量 |
| `NPU_ERR_CAP_MISMATCH` | `-3` | `isa_major` 不匹配、`req_cap_mask` 含硬件缺失位、或 SKU 几何不兼容 | 重新针对目标 SKU 编译 `.npub` |
| `NPU_ERR_HW_FAULT` | `-4` | 硬件拉起 `IRQ_STATUS` bits `[5:1]`（`ILLEGAL_INSN`..`LOOP_STACK_ERR`） | HAL 已自动完成 `soft_reset`，读取 `out_res->irq_status/fault_pc` 定位出错指令 |
| `NPU_ERR_TIMEOUT` | `-5` | 硬件 `WDT_TIMEOUT (bit 6)`、Host 等待超时、或 `soft_reset` AXI 排空超时 | 若仅任务超时，HAL 已完成 `soft_reset`；若排空超时则需板级硬复位 |
| `NPU_ERR_IO` | `-6` | 设备节点打开/mmap 失败、`pv_worker.py` 进程异常退出、Verilator 桥接失败、伪中断 | 关闭并重建 `npu_runtime_ctx_t` |

---

## 五、 上下游 SSOT 字段映射契约（Mandate #4）

### 5.1 `Global CSU` MMIO 寄存器映射表（对齐 `sw/runtime/include/npu_isa_v1.h` & `@chip-rtl` #14）

| SSOT 宏名（`npu_isa_v1.h`） | 偏移 | 读写 | Iter-1 复位/默认期望值 | 3.3 Driver 访问时机与语义 |
| :--- | :---: | :---: | :--- | :--- |
| `CSU_ISA_VER` | `0x0000` | RO | `0x0101_0000`（`FAM=1, MAJ=1, MIN=0, REV=0`） | `open()` 读一次缓存至 `hw_caps.isa_ver` |
| `CSU_CAP_MASK_LO` / `HI` | `0x0004` / `0x0008` | RO | `0x0000_0001`（`NPU_CAP_BIT_INT8`）/ `0x0` | `open()` 拼为 64-bit `hw_caps.cap_mask` |
| `CSU_SKU_GEOM` | `0x000C` | RO | `0x1040_0448`（`Cores=1, L1=256KB, L2=0, MXU=0x448`） | `open()` 解码 `num_cores/l1_kb/l2_kb`（对 `PHYS_K0=2/4/8` 透明不变） |
| `CSU_IRQ_STATUS` | `0x0010` | RW1C | `0x0000_0000` | `submit_and_wait` 独占读锁存 + 写读出值清灯；位 `[0]=ALL_DONE`, `[6:1]=FAULT` |
| `CSU_IRQ_ENABLE` | `0x0014` | RW | `0x0000_0000` | `open()` 与每次 `soft_reset()` 后强制写 `0x7F`（`NPU_IRQ_ALL_EN_MASK`） |
| `CSU_SOFT_RESET` | `0x0018` | WO | — | `bit[31]=GLOBAL_RST`, `bits[3:0]=CORE_RST_MASK`；写后轮询 `CORE_STATUS==IDLE` |
| `CSU_CORE_HALT_MASK` | `0x001C` | RO | `0x0000_0000` | 诊断辅助（Gen-1 bit0 反映 Core 0 Halt 状态） |
| `CSU_CORE0_BASE + 0x00/0x04` | `0x0040` / `0x0044` | RW | `0x0` | Core 0 `CMD_BASE_LO[31:0]` / `CMD_BASE_HI[15:0]`（64B 对齐 48b 地址） |
| `CSU_CORE0_BASE + 0x08` | `0x0048` | RW | `0x0` | Core 0 `CMD_LEN`（字节数，8B 整数倍） |
| `CSU_CORE0_BASE + 0x0C` | `0x004C` | WO | — | Core 0 `DOORBELL`（写 `1` 启动；写前必须 `dsb sy`） |
| `CSU_CORE0_BASE + 0x10` | `0x0050` | RO | `0x0` (`IDLE`) | Core 0 `STATUS`：`[31:30]=STATE(0:IDLE,1:RUN,2:HALT,3:FAULT)`, `[29:0]=CUR_PC` |
| `CSU_CORE0_BASE + 0x14` | `0x0054` | RO | `0x0` | Core 0 `COMP_CODE[15:0]`（取自末条 `HALT` 指令 `DST[15:0]`） |
| `CSU_EXT_BASE0_LO/HI + 8*k` | `0x0100..0x013C` | RW | `0x0` | 8 组 48-bit 外部 DDR 基址表（Host 独占写，NPU Core 只读） |
| `CSU_PERF_CYCLE_LO/HI` | `0x0180` / `0x0184` | RO | `0x0` | 64-bit 总周期计数器（门铃清零，`RUN` 期间计数，`HALT/FAULT` 冻结） |
| `CSU_PERF_PIPE_BUSY0..4` | `0x0188..0x0198` | RO | `0x0` | 5 管道活跃拍数：`[0]=TMA_LD, [1]=TMA_ST, [2]=MXU, [3]=PPU, [4]=VEC`（不含 `WAIT_EVENT` 停顿） |

### 5.2 `EXT_BASE_0..7` 跨团队绑定契约（对齐 `arch/specs/npu_isa_v1.md` 表 2-3 & `@sw-compiler` #12）

| 槽位 | MMIO 偏移 | `.npub` / Runtime 来源 | 生命周期与权限 | Iter-1 2-Layer INT8 MLP 实装内容 |
| :---: | :---: | :--- | :--- | :--- |
| **`0`** | `0x0100/0x0104` | `.npub` `wgt` 段（`model->wgt_buf`） | 模型常驻，NPU RO | Layer 1/2 64B 对齐分形 INT8 权重 + INT32 Bias + Per-Ch Scale/ZP |
| **`1`** | `0x0108/0x010C` | `.npub` `hdr.arena_size`（`model->arena_buf`） | 模型常驻，NPU RW | Layer 1 → Layer 2 激活复用池（若溢回 DDR） |
| **`2`** | `0x0110/0x0114` | `.npub` `hdr.kv_size` 或 `npu_kv_bind_table` | 跨轮常驻，NPU RW | Iter-1 MLP 未用（`0ULL`）；单元测试验证外部绑定与重绑定 |
| **`3`** | `0x0118/0x011C` | `model->ctrl_slot_buf`（固定 64B `npu_ctrl_slot_t`） | 每轮刷新，NPU RO | `seq_pos`, `max_seq_len`, `kv_page_tbl_paddr`（64B 单行 Cache Clean） |
| **`4`** | `0x0120/0x0124` | `npu_session_run` 的 `input_buf->dma_paddr` | 单次推理，NPU RO | Row-major `[M, D_in]` INT8 输入张量 |
| **`5`** | `0x0128/0x012C` | `npu_session_run` 的 `output_buf->dma_paddr` | 单次推理，NPU WO | Row-major `[M, D_out]` INT8 输出张量 |
| **`6`** | `0x0130/0x0134` | `.npub` `const` 段（`model->const_buf`） | 模型常驻，NPU RO | 静态常量/LUT 表（Iter-1 MLP 为 `0B` 时填 `0ULL`） |
| **`7`** | `0x0138/0x013C` | 预留扩展（多模态输入 / Gen-2 L2） | Iter-1 置 `0ULL` | 固定 `0ULL` |

### 5.3 `.npub` 128B Header 字节偏移契约（对齐冻结 `sw/compiler/ir/npub_format.py`）

| 字节偏移 | 大小 | 类型 (LE) | Python 字段名 | C 校验硬约束 |
| :---: | :---: | :---: | :--- | :--- |
| `0x00` | 4B | `char[4]` | `magic` | 必须严格等于 `"NPUB"`（`0x4E 0x50 0x55 0x42`） |
| `0x04` | 2B | `uint16_t` | `isa_major` | 必须等于 `hw_caps.isa_ver[23:16]`（`1`） |
| `0x06` | 2B | `uint16_t` | `isa_minor` | 记录值（Iter-1 为 `0`） |
| `0x08` | 8B | `uint64_t` | `req_cap_mask` | `(req_cap_mask & ~hw_caps.cap_mask) == 0` |
| `0x10` | 8B | `uint64_t` | `cmd_offset` | 64B 对齐，通常为 `128`（`0x80`） |
| `0x18` | 8B | `uint64_t` | `cmd_size` | `> 0`，8B 整数倍，`<= UINT32_MAX`，不越界 |
| `0x20` | 8B | `uint64_t` | `wgt_offset` | 64B 对齐，`>= 128`，不越界 |
| `0x28` | 8B | `uint64_t` | `wgt_size` | `>= 0` |
| `0x30` | 8B | `uint64_t` | `const_offset` | 64B 对齐，`>= 128`，不越界 |
| `0x38` | 8B | `uint64_t` | `const_size` | `>= 0` |
| `0x40` | 8B | `uint64_t` | `arena_size` | `>= 0` |
| `0x48` | 8B | `uint64_t` | `kv_size` | `>= 0` |
| `0x50` | 4B | `uint32_t` | `header_crc32` | IEEE CRC-32（`0xEDB88320`）覆盖 `blob[0..127]`（本字段置 0） |
| `0x54` | 4B | `uint32_t` | `payload_crc32` | IEEE CRC-32（`0xEDB88320`）覆盖 `blob[128..npub_size-1]`（含 64B 零填充） |
| `0x58` | 40B | `uint8_t[40]` | `reserved` | 全 0 保留（Iter-2B 预留） |

### 5.4 KV260 硬件物理地址与中断契约（对齐 `@chip-rtl` #14）

| 资源项 | KV260 锁定物理值 | 对应 PS 接口 | `LinuxUioBackend` 使用方式 |
| :--- | :--- | :--- | :--- |
| `Global CSU` MMIO 基址与窗口 | `0xA000_0000` / `0x10000`（64 KB） | `M_AXI_HPM0_FPD`（AXI4-Lite 32b） | `/dev/uio0` `mmap(NULL, 0x10000, PROT_READ\|PROT_WRITE, MAP_SHARED, fd, 0)` |
| NPU 硬件中断 | GIC SPI `89`（高电平敏感 `<0 89 4>`） | `pl_ps_irq0[0]` | `write(uio_fd, &1, 4)` 使能 → `poll(POLLIN)` → `read(uio_fd, &cnt, 4)` → RW1C 清灯 |
| NPU DMA 主端口 | 48-bit 寻址（128b 数据，非一致性） | `S_AXI_HP0_FPD` | 必须配对 `NPU_CACHE_CLEAN`（提交前）与 `NPU_CACHE_INVALIDATE`（完成后） |
| 连续物理内存池 | 64 MiB CMA（`/dev/udmabuf0`） | PS 4 GB DDR4 | 经 sysfs 读取 `phys_addr` / `size` 并校验 `< 2^48` 且 64B 对齐 |

---

## 六、 单元测试与跨后端一致性测试矩阵（Mandate #5）

### 6.1 模块级自测矩阵（`sw/runtime/tests/test_runtime_unit.c`，Mac 纯 C 独立可跑，不依赖 RTL）

| 用例 ID | 被测模块 | 测试场景与输入构造 | 预期结果 / 断言 |
| :--- | :--- | :--- | :--- |
| `UT-RT-01` | `npu_crc32.c` | 空串、`"123456789"`（标准向量 `0xCBF43926`）、与 Python `zlib.crc32` 生成的 `.npub` 二进制交叉比对 | 100% 逐比特一致 |
| `UT-RT-02` | `npub_loader.c` | 合法 `.npub`（含 `wgt=0`/`const=0` 及非空双场景）加载与卸载 | 返回 `NPU_OK`，所有常驻缓冲 64B 对齐，退出后零泄漏 |
| `UT-RT-03` | `npub_loader.c` | 负面注入矩阵（8 子用例）：`<128B` 截断、坏 Magic、篡改 Header 1 bit、篡改 Payload 1 bit、未 64B 对齐偏移、`off+sz` 溢出、`cmd_size=12`（非 8B 倍数）、`req_cap_mask` 含未支持位 `NPU_CAP_BIT_W4A8` | 前 7 项返回 `NPU_ERR_INVALID_ARG`，第 8 项返回 `NPU_ERR_CAP_MISMATCH`，零 DMA 泄漏 |
| `UT-RT-04` | `csu_mmio_helper.c` | Mock MMIO 后端记录全部寄存器读写序列：验证 `EXT_BASE_0..7`（含 `>4GB` 高位 `0x0001_2345_6780`）、`CMD_BASE/LEN`、`IRQ_ENABLE`、`arm_irq`、`write_barrier`、`DOORBELL` 严格保序，以及 `RW1C` 仅写回 1 次读出值 | 写入顺序、48-bit LO/HI 拆分、单一 RW1C 与 `total_cycles`/`pipe_busy[0..4]` 读回 100% 精确 |
| `UT-RT-05` | `csu_mmio_helper.c` | 故障与超时注入矩阵：分别注入 `ILLEGAL_INSN(b1)`、`L1_OOB(b2)`、`AXI_BUS_ERR(b3)`、`EVENT_OVF(b4)`、`LOOP_STACK_ERR(b5)`、`WDT_TIMEOUT(b6)` 与 Host 超时；验证 `fault_pc` 捕获、自动 `CSU_SOFT_RESET` 轮询至 `IDLE` 及 **`CSU_IRQ_ENABLE` 自动重配为 `0x7F`**，随后立刻提交正常任务 | `b1..b5 -> NPU_ERR_HW_FAULT`，`b6/Host超时 -> NPU_ERR_TIMEOUT`；后续正常任务返回 `NPU_OK` |
| `UT-RT-06` | `npu_runtime.c` | `npu_kv_bind_table` 绑定/替换外部 KV 池；`npu_session_run` 连续跑 100 步递增 `seq_pos = 0..99`，验证 `EXT_BASE_3` 64B 槽内 `seq_pos` 精确更新且单步 Host 开销 `< 5 µs`（Mock 后端测量） | `seq_pos` 全程精确；平均 Host 注入耗时 `< 5 µs` |
| `UT-RT-07` | `sim_backend.cpp` | 48-bit 分配器边界测试：`size=13B` 向上圆整 64B、非 2 的幂 align 拒收、溢出 `2^48` 拒收、**`strict_cache=1` 模式下故意省略 `sync_cache(CLEAN)` 验证设备端读到毒化字节 `0xA5`** | 精准拦截漏刷 Cache 缺陷 |

### 6.2 跨后端逐比特对拍与 KV260 上板验收矩阵（联动 `4.1` / `4.4` / `2.3`）

| 用例 ID | 参与后端 | 验证内容与测试负载 | 通过门禁 |
| :--- | :--- | :--- | :--- |
| `TC-PARITY-01` | `PVBackend` vs `SimBackend(PHYS_K0=8)` | 同进程加载 `3.2` 编译的 2-Layer INT8 MLP `.npub`（含非 16 对齐尾块、Bias+ReLU+Residual），48-bit `>4GB` 地址运行 | 输出张量 **100% 逐字节（0 ULP）一致**，`comp_code` 一致 |
| `TC-PARITY-02` | `SimBackend(PHYS_K0=8)` vs `SimBackend(PHYS_K0=2)` | 同一 `.npub` 在满血与 KV260 折叠配置下对拍（验证 `CSU_SKU_GEOM` 透明不变、`PHYS_K0=2` 周期增长但结果 0 误差） | 输出张量 **100% 逐字节一致**；`CSU_PERF_CYCLE` 反映折叠比例 |
| `TC-PARITY-03` | `PVBackend` vs `SimBackend`（负面异常对拍） | 故意注入非法 Opcode / `L1_OOB` 指令流，对比两后端 `npu_status_t`、`irq_status`、`fault_pc` 与软复位后继续跑正常 MLP 的恢复能力 | 两后端均返回 `NPU_ERR_HW_FAULT`、相同 `irq_status` 位、软复位后恢复 `NPU_OK` |
| `TC-KV260-01` | `LinuxUioBackend` vs `PVBackend`（KV260 实板） | 加载权威 `fpga/kv260/dts/npu_kv260.dtsi` 与 `PHYS_K0=2 @ 100 MHz` Bitstream，同进程运行 2-Layer MLP Test Bundle（含 CMA 分配、`DC CVAC/CIVAC` / `udmabuf` 同步、SPI 89 中断与软复位压测） | `LinuxUioBackend == PVBackend` **100% 逐字节一致**，零 AXI 挂死/Cache 脏数 |

---

## 七、 Stage 2 实施顺序与红队自检清单

1. **Stage 2 编码顺序**（待 `5.1 red-team` 过审与 `@coordinator` 放行）：
   - Step 1：`core/npu_crc32.c` + `core/npub_loader.c` + `hal/csu_mmio_helper.c` + `core/npu_runtime.c` + `tests/test_runtime_unit.c`（先过全套无依赖纯 C 单测）；
   - Step 2：`hal/pv_backend.c` 对接 `4.1` `verif/pv_model/pv_worker.py`（按 `P0-1` 锁定 `<II` + `0x8000_0000` 响应标志 + `--shm` CLI）；
   - Step 3：`hal/npu_sim_bridge.h` + `hal/sim_backend.cpp` 链接 `4.1` Verilator `libnpu_sim_bridge.a`（`PHYS_K0=8` 与 `PHYS_K0=2` 双配置，按 `P0-2` 单头文件 ABI）跑通 `TC-PARITY-01/02/03`；
   - Step 4：`hal/linux_uio_backend.c` 对接 `2.3` 权威 `fpga/kv260/dts/npu_kv260.dtsi`（按 `P0-6` 锁定 `edge-npu@a0000000` + `udmabuf0`，完成语法/交叉编译审计，待实板环境跑 `TC-KV260-01`）。
2. **Stage 1 自检核对**：
   - [x] 严守目录边界：仅新建 `sw/runtime/docs/p1_runtime_hal_lld.md`，零修改冻结头文件与其他团队目录；
   - [x] 全部 5 项 Coding-Before-LLD 必备要素 + 6 项 A vs B 量化留痕完整落地；
   - [x] Red-Team `#22` / PM `#23` 全部指派项（`P0-1`、`P0-2`、`P0-6`）已逐字清零，与 `@chip-rtl`（#27）及 `@verif-qa`（#26）100% 逐字节对齐。
