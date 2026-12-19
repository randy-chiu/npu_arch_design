# `3.3` Host CPU Runtime 与用户态 `NpuHal` 详细设计（LLD）

[TOC]

- **文档版本**：`Iter-1 v1.4 Coding-Ready 详细设计（Human-First 详尽工程版 · Seat 3.3 独立交付）`
- **归属席位**：`3.3 Host CPU 侧软件工程师`（Host Runtime、Job-Level 用户态 `NpuHal` 三后端、板端 C SDK 与 `npu_mlp_smoke` 工具）
- **对应源码与构建入口**：`sw/runtime/Makefile` · `sw/runtime/include/{npu_hal.h,npu_isa_v1.h,npu_sku_params.h}` · `sw/runtime/hal/{npu_hal_internal.h,npu_sim_bridge.h,npu_pv_ipc.h,csu_mmio_helper.c,pv_backend.c,sim_backend.cpp,linux_uio_backend.c}` · `sw/runtime/core/{npu_crc32.c,npub_loader.c,npu_runtime.c}` · `sw/runtime/tools/npu_mlp_smoke.cpp` · `sw/runtime/tests/test_runtime_unit.cpp`
- **上游冻结真源**：[硬件 SSOT 配置说明](../../../arch/configs/README.md) · [64-bit ISA v1.0 规范](../../../arch/specs/npu_isa_v1.md) · [软件与编译器总设计（第三章）](../../../docs/software_design_master.md) · [FPGA 仿真与上板指南](../../../docs/fpga_bringup.md)
- **关联模块详设**：[3.2 编译器总体架构](../../compiler/docs/3.2_compiler_overview_lld.md) · [3.2c 代码生成与 `.npub` 封装](../../compiler/docs/3.2c_codegen_npub_lld.md) · [2.3 KV260 物理实现与上板](../../../fpga/kv260/kv260_bringup_lld.md) · [全栈测试与验证总设计](../../../docs/test_design_master.md)

---

## 第一章：模块职责边界、板端 C/C++ Runtime SDK 集成与 `npu_mlp_smoke` 命令行用户指南（面向客户嵌入式应用与 BSP 工程师）

### 1.1 模块全链路定位、精确 I/O 边界与职责红线

Edge-AI NPU 主动舍弃了核内通用标量微核（No-SU），将张量分块、片上 `256 KB L1` 静态分配与 5 管道（`TMA_LD / TMA_ST / MXU / PPU / VEC`）信号量编排全部前移至离线编译器 `npuc`，固化为只读二进制模型包 `.npub`。在真实芯片与开发板交付中，**`sw/runtime/` 是客户板端 C/C++ 业务进程与 BSP 验机脚本唯一直接调用的软件层**：它向下通过用户态 **Job-Level `NpuHal`** 接管 `Global CSU` 控制状态寄存器、48-bit 连续物理内存（DMA）与 ARM PS–PL 非一致性缓存刷洗；向上交付零第三方依赖的纯 C 推理库（`libnpu_runtime_kv260.a / .so`、`libnpu_runtime_mac.a`）与独立验板工具 `npu_mlp_smoke`。

矩阵乘维度顺序与全栈硬件阵列 `M0×K0×N0 = 16×8×16`（`A[M,K] × B[K,N] = C[M,N]`）严格对齐为 **`(M, K, N)`**。当同一份 `.npub` 运行在 ASIC 满血版（`GEN1_4T, PHYS_K0=8`）或 KV260 FPGA 折叠版（`KV260_ITER1_K2, PHYS_K0=2`）时，硬件内部微拍折叠对 `.npub` 指令流与 Host Runtime **100% 透明**——Runtime 无需任何条件分支或重编译，仅在任务完成后的性能计数器 `total_cycles` 与 `pipe_busy[2]`（`MXU` 活跃拍数）上如实反映物理折叠比。

> **全代际混合精度承载与分阶段演进范围**：`.npub` 容器格式与 `sw/runtime/` 运行时天然数据类型无关，全目标统一承载 **`INT8 / UINT8 / W4A8 / FP16 / BF16 / FP32`** 混合精度模型（包含视觉检测头 `FP16` 出站、LLM `W4A8 + FP16/BF16` Prefill/Decode 共享权重多入口与 KV-Cache 绑定），通过 `128B Header` 中的 `req_cap_mask` 与硬件 `CSU_CAP_MASK` 完成加载期能力协商。分阶段落地方面：**`Iter-1`** 先闭环单核 `CAP_INT8` 同步推理、`npu_hal.h` 与三后端对拍；**`Iter-2A`** 承接视觉 `UINT8 / FP16` 出站模型；**`Iter-2B`** 扩展 `W4A8 / FP16 / BF16` LLM 多入口、`npu_kv_bind_table` 外部 KV 池与兼容超集 `npu_runtime.h` 异步流接口；**`Iter-3B`** 零重写上层 `core/` 演进至 Gen-2 四核集群与 `LinuxAccelDrmBackend`。

**表 1-1：`3.3 Host Runtime & NpuHal` 精确输入/输出契约与职责边界总表**

| 方向 | 接口对象 | 生产方 / 消费方 | 精确形态与必须满足的契约不变量 |
| :---: | :--- | :---: | :--- |
| **输入 1** | `.npub` 模型字节流 | `3.2c` `npuc compile` | 128B Little-Endian Header + 64B 对齐的 `CmdStream / WeightBlob / ConstBlob`；携带独立 `header_crc32` 与 `payload_crc32`（IEEE 802.3 多项式 `0xEDB88320`） |
| **输入 2** | 推理输入张量与 `seq_pos` | 客户 C/C++ 业务进程 | 写入 64B 对齐 DMA 缓冲 `cpu_vaddr` 的行主序张量（统一承载 `INT8 / UINT8 / FP16 / BF16 / FP32` 混合精度，Iter-1 先落地 `X[M, K]` `INT8`），以及每轮动态标量 `seq_pos`（`uint32_t`，MLP 默认 `0`，LLM Decode 逐步递增） |
| **输入 3** | 底层硬件 / 仿真设备 | `2.3` KV260 / `4.1` DV | KV260：`/dev/uio0`（`0xA000_0000` 64 KB MMIO + GIC SPI 89）与 `/dev/udmabuf0`（64 MiB CMA）；仿真：`pv_worker.py` 共享内存进程或 Verilator `npu_sim_bridge` |
| **输出 1** | 推理输出张量 | 客户 C/C++ 业务进程 | 经 HAL 自动完成 D2H `NPU_CACHE_INVALIDATE` 后的 `out_buf.cpu_vaddr`（支持 `INT8 / UINT8 / FP16 / BF16 / FP32` 全代际混合精度输出，Iter-1 先落地 `Y[M, N]` `INT8`），保证三端（`PV == Verilator == KV260`）0-ULP 逐字节一致 |
| **输出 2** | `npu_job_result_t` 账本 | 客户监控 / `1.4` / `4.4` | 64-bit `total_cycles`、5 管道繁忙拍数 `pipe_busy[0..4]`、`HALT` 完成码 `comp_code`、锁存中断字 `irq_status` 及故障定位 `fault_pc` |
| **输出 3** | 库与 CLI 交付物 | 客户应用 / BSP 工程师 | 静态/动态库 `libnpu_runtime_kv260.a/.so`、`libnpu_runtime_mac.a`，公开头文件 `npu_hal.h`（演进兼容 `npu_runtime.h`）与 CLI `npu_mlp_smoke` |

**职责越位红线（Explicit Non-Goals）**：
1. **严禁运行时改写指令或重分块**：Runtime 绝不解析计算图、绝不做 `(M, K, N)` Tiling，也绝不在运行期篡改 `.npub` 任何一条 64-bit 机器码；所有外部物理地址绑定与动态 `seq_pos` 传参仅通过 `CSU_EXT_BASE_0..7` 与 64B 控制槽完成。
2. **严禁用条件编译宏割裂单进程多后端对拍**：禁止用编译期开关把 `PVBackend`、`SimBackend`、`LinuxUioBackend` 拆成互斥的同名符号；单个二进制进程必须能同时实例化两个后端上下文做逐字节交叉比对。
3. **严禁上层越权二次清中断**：`CSU_IRQ_STATUS` 的 `RW1C`（写 1 清零）所有权唯一封死在 `NpuHal` 提交等待原语内部，上层 `core/` 与客户业务代码严禁直写 MMIO。

---

### 1.2 编译构建产物矩阵与客户工程链接指南（`make -C sw/runtime`）

`sw/runtime/Makefile` 采用纯 C11 / C++17 标准工具链构建（开启 `-Wall -Wextra -Werror -fPIC -pthread`），无需依赖第三方外部库。在头文件组织上，Iter-1 冻结契约将公开 Runtime C API 与底层 8 原语 `NpuHal` 虚表统一收敛在 `sw/runtime/include/npu_hal.h`（自动包含 SSOT 派生的 `npu_isa_v1.h`，顶层架构文档规划的异步流扩展头文件 `npu_runtime.h` 在 Iter-2B 作为兼容超集平滑演进）；选择具体后端虚表符号（`npu_hal_uio_ops / npu_hal_pv_ops / npu_hal_sim_ops`）与获取关联 `npu_hal_ctx_t`（`npu_runtime_get_hal_ctx`）通过 `sw/runtime/hal/npu_hal_internal.h` 导出。

**表 1-2：`make -C sw/runtime` 构建目标、内聚后端与客户集成链接矩阵**

| Makefile 目标 | 产出文件路径（默认 `build/sw_runtime/`） | 编入的 `NpuHal` 后端组合 | 适用平台与客户工程链接参数 |
| :--- | :--- | :--- | :--- |
| **`lib_kv260`** | `libnpu_runtime_kv260.a` | `LinuxUioBackend` + `PVBackend` | KV260 ARM64 板端静态链接：`-Isw/runtime/include -Isw/runtime/hal libnpu_runtime_kv260.a -pthread` |
| **`lib_kv260_so`** | `libnpu_runtime_kv260.so` | `LinuxUioBackend` + `PVBackend` | KV260 ARM64 动态链接 / Python `ctypes` 加载：`-Lbuild/sw_runtime -lnpu_runtime_kv260 -pthread` |
| **`lib_mac`** | `libnpu_runtime_mac.a` | `PVBackend` + `SimBackend` | Mac / Linux PC 离线开发与 Verilator RTL 联调：链入 `libnpu_runtime_mac.a` + `npu_sim_bridge.cpp` + `Vnpu_top` |
| **`npu_mlp_smoke`** | `npu_mlp_smoke` | `LinuxUioBackend` + `PVBackend` | 独立板端 Bring-up 与本地无板冒烟可执行程序（零 Verilator 依赖，Mac 与 KV260 原生通跑） |
| **`test`** | `test_runtime_unit` | 全后端（含 Mock Sim/PV） | 开发者一键自检门禁：编译并运行 `UT-RT-01..09` 白盒单测与 `npu_mlp_smoke` 命令行回归 |

客户在 KV260 Ubuntu 22.04（`aarch64-linux-gnu`，交叉编译时追加 `CC=aarch64-linux-gnu-gcc CXX=aarch64-linux-gnu-g++`）或宿主机上编译运行时库并链接自有业务程序的标准命令如下：

```bash
make -C sw/runtime lib_kv260 lib_kv260_so npu_mlp_smoke
gcc -O2 -Isw/runtime/include -Isw/runtime/hal app_main.c \
    build/sw_runtime/libnpu_runtime_kv260.a -pthread -o app_main
```

---

### 1.3 标准 5 步 C API 零拷贝推理工作流

面向板端嵌入式应用工程师，一次完整的模型加载与多帧循环推理严格遵循 **5 步确定性生命周期**，全程零多余用户态内存拷贝、零手动 Cache 汇编维护：

1. **创建设备上下文（`npu_ctx_create`）**：传入目标后端虚表（实板传 `&npu_hal_uio_ops` 与 `"/dev/uio0"`，本地无板联调传 `&npu_hal_pv_ops` 与 `""`）。内部自动完成设备打开、`/dev/udmabuf0` 64 MiB 连续物理内存池映射、读取并缓存 `Global CSU` 硬件身份证（`isa_ver / cap_mask / sku_geom`）及使能全局中断掩码 `0x7F`。
2. **加载并零信任校验 `.npub`（`npu_model_load`）**：传入磁盘读入的 `.npub` 字节流。加载器依次校验 `"NPUB"` 魔数、128B Header 与 Payload 双 CRC-32、ISA 主版本与 `CSU_CAP_MASK` 兼容性及段偏移防溢出边界；随后自动在 48-bit DMA 池中分配常驻指令段 `cmd_buf`、分形权重段 `EXT_BASE_0`、中间激活池 `EXT_BASE_1`、可选 KV 池 `EXT_BASE_2`（LLM 外部独立管理 KV 池时可调用 `npu_kv_bind_table` 零拷贝换绑）、64B 动态控制槽 `EXT_BASE_3` 及常量段 `EXT_BASE_6`，并在加载期一次性完成常驻段 `NPU_CACHE_CLEAN`。
3. **申请零拷贝 I/O DMA 缓冲（`alloc_dma`，对应 HLD `npu_dma_alloc`）**：通过 `hctx = npu_runtime_get_hal_ctx(ctx)` 调用 `ops->alloc_dma(hctx, bytes, 64, &buf)` 申请输入与输出张量缓冲。分配器保证返回的 `dma_paddr` 与 `size_bytes` 均按 64B（ARM64 D-Cache Line）向上对齐且落于 `< 2^48` 物理地址空间；摄像头 ISP 或上游预处理直接向 `in_buf.cpu_vaddr` 写入量化输入数据。
4. **提交推理并自动刷洗 Cache（`npu_session_run`）**：业务线程每帧仅需调用一次 `npu_session_run(model, &in_buf, &out_buf, seq_pos, &res)`。该函数在持锁保护下自动将 `seq_pos` 注入 `EXT_BASE_3` 并刷单行 Cache、对 `in_buf` 执行 H2D `NPU_CACHE_CLEAN`、下发 8 槽物理基址并按响 `DOORBELL` 阻塞等待硬件完成中断、采集 5 管道 PMU 周期账本，最后对 `out_buf` 自动执行 D2H `NPU_CACHE_INVALIDATE`——函数返回 `NPU_OK` 后，业务代码直接读取 `out_buf.cpu_vaddr` 即为最新真实硬件输出。
5. **逆序确定性释放资源（`free_dma` → `npu_model_unload` → `npu_ctx_destroy`）**：先释放单帧 I/O DMA 缓冲，再卸载模型常驻段，最后销毁上下文回收文件描述符与子进程，确保全生命周期零内存与句柄泄漏。

以下 14 行精炼 C 调用片段展示了板端业务进程集成上述 5 步工作流的最小闭环（省略头文件引用与错误分支打印）：

```c
npu_runtime_ctx_t *ctx = NULL; npu_model_t *model = NULL;
npu_dma_buf_t in_buf = {0}, out_buf = {0}; npu_job_result_t res = {0};
const npu_hal_ops_t *ops = &npu_hal_uio_ops;                 /* 无板联调改为 &npu_hal_pv_ops */
npu_ctx_create(ops, "/dev/uio0", &ctx);                      /* Step 1: 打开设备并读取 CSU 能力 */
npu_model_load(ctx, npub_bytes, npub_len, &model);           /* Step 2: 双 CRC32 校验与权重常驻 */
npu_hal_ctx_t *hctx = npu_runtime_get_hal_ctx(ctx);
ops->alloc_dma(hctx, in_len,  64u, &in_buf);                 /* Step 3: 申请 64B 对齐零拷贝 DMA */
ops->alloc_dma(hctx, out_len, 64u, &out_buf);
fill_quantized_input((int8_t *)in_buf.cpu_vaddr, in_len);    /* 业务直接写 cpu_vaddr，零额外拷贝 */
if (npu_session_run(model, &in_buf, &out_buf, 0u, &res) == NPU_OK) { /* Step 4: 自动刷 Cache + 推理 */
    consume_output((const int8_t *)out_buf.cpu_vaddr, out_len, res.total_cycles);
}
ops->free_dma(hctx, &out_buf); ops->free_dma(hctx, &in_buf); /* Step 5: 逆序释放全部资源 */
npu_model_unload(model); npu_ctx_destroy(ctx);
```

---

### 1.4 命令行验板工具 `./build/sw_runtime/npu_mlp_smoke` 完整参数与实操示例

为支撑算法/软件工程师在 PC 侧无板验证 `.npub` 产物，以及 FPGA/BSP 工程师在 KV260 上电后一键完成寄存器探针与端到端 Bit-Exact 验收（直接配套 `fpga/kv260/scripts/run_kv260_smoke.sh`），`sw/runtime/tools/npu_mlp_smoke.cpp` 提供了内聚 `PVBackend + LinuxUioBackend` 的多态命令行工具。该工具在分配输出 DMA 缓冲时还会自动追加 **`+64 B` 尾部哨兵区（预填 `0xDE`）**，每次推理后逐字节审计硬件 `TMA_STORE_2D` 是否发生越界写穿。

**表 1-3：`npu_mlp_smoke` 全量命令行参数规范与退出码契约**

| 参数开关 | 默认值 | 参数说明与工程用途 |
| :--- | :---: | :--- |
| `--backend <pv / uio>` | `pv` | 选择运行时多态后端：`pv` 拉起功能黄金模型子进程（无板可用）；`uio` 驱动 KV260 `/dev/uio0 + udmabuf0` |
| `--dev <cfg / path>` | 自动推导 | 后端设备或配置串：`uio` 默认为 `"/dev/uio0"`；`pv` 支持 `"worker=<py>,python=<bin>,shm_mb=<N>"` |
| `--worker <script>` | 自动探测 | 显式指定 `PVBackend` Python Worker 脚本路径（默认探测 `verif/pv_model/pv_worker.py` 或 `$NPU_PV_WORKER_SCRIPT`） |
| `--python <bin>` | 自动探测 | 显式指定 Python 解释器路径（默认探测 `/opt/homebrew/bin/python3`、`python3` 或 `$NPU_PV_PYTHON`） |
| `--probe-only` | 关闭 | 仅执行 Step 1 打开后端、打印 `Global CSU` 只读发现寄存器（`isa_ver / cap_mask / sku_geom / cores / l1_kb`）并退出 |
| `--bundle <dir>` | 空 | 指定统一自包含测试包目录（自动解析目录内 `manifest.json`、`model.npub`、`input_0.bin` 与输出字节长度） |
| `--npub <file>` | 空 | 直接指定单个 `.npub` 模型文件路径（优先级高于 `--bundle`，适合客户单模型快速联调） |
| `--input <bin>` | 空 | 直接指定原始量化输入二进制文件路径（与 `--npub` 搭配使用） |
| `--output <bin>` / `--out <bin>` | 空 | 将推理输出张量落盘至指定二进制文件（`--out` 为兼容板端脚本的等价别名） |
| `--out-bytes <N>` | 自动推导 | 显式指定输出有效字节数（未指定时依次取 `manifest.json` `byte_size`、`--expected` 文件大小或输入文件大小） |
| `--expected <bin>` | 空 | 指定参考真值二进制文件，推理完成后在进程内执行 0-ULP 逐字节 `memcmp` 比对 |
| `--verify` | 关闭 | 开启黄金真值强制比对（在 `--bundle` 模式下自动加载包内 `expected_output_0.bin` 进行 0-ULP 校验） |
| `--seq-pos <N>` | `0` | 注入 `EXT_BASE_3` 64B 动态控制槽的 `seq_pos` 标量值（验证 Decode 动态位置注入链路） |
| `-h, --help` | — | 打印帮助信息并以退出码 `0` 返回（进程退出码约定：`0` = 验收通过，`1` = 运行或比对失败，`2` = 命令行参数错误） |

**实操示例一：PC / Mac 本地无板联调（`--backend pv` 直跑单文件 `.npub` 并校验黄金真值）**

```bash
./build/sw_runtime/npu_mlp_smoke --backend pv \
  --npub verif/e2e/fixtures/mlp2_16x64x64_res.npub \
  --input /tmp/in_int8.bin --output /tmp/pv_out.bin --expected /tmp/ref_int8.bin --verify
```

- **终端标准输出**：依次打印硬件探针行 `[probe] backend=pv isa_ver=0x01010000 (v1.0) cap_mask=0x0000000000000001 sku_geom=0x10400448 cores=1 l1_kb=256 l2_kb=0`、逐字节比对通过行 `[verify] 100% BIT-EXACT match against /tmp/ref_int8.bin (1024 bytes)`，以及推理汇总行 `[ok] backend=pv cycles=612 comp=0x0000 irq=0x01 out_bytes=1024`（并自动断言输出末尾 `+64 B` 的 `0xDE` 哨兵字节零覆写）。

**实操示例二：Kria KV260 实板 Bring-up 探针与 Test Bundle 端到端硬件验机（`--backend uio`）**

```bash
./build/sw_runtime/npu_mlp_smoke --backend uio --dev /dev/uio0 --probe-only
./build/sw_runtime/npu_mlp_smoke --backend uio --dev /dev/uio0 \
  --bundle ./mlp_iter1_bundle --out /tmp/uio_out.bin --verify
```

- **终端标准输出**：首条命令非侵入式验证 AXI4-Lite 控制面打通并打印 `[probe] backend=uio isa_ver=0x01010000 ...`；第二条命令自动解析 `manifest.json` 驱动真实 FPGA（`PHYS_K0=2 @ 100 MHz`）完成 CMA 分配、Cache Clean/Invalidate 与 SPI 89 中断回收，输出 `[verify] 100% BIT-EXACT match against ./mlp_iter1_bundle/expected_output_0.bin (1024 bytes)` 与 `[ok] backend=uio cycles=1496 comp=0x0000 irq=0x01 out_bytes=1024`。

---

### 1.5 并发线程安全约定与《`NPU_ERR_*` 返回码及硬件异常恢复排障速查表》

**多线程并发安全契约（Thread-Safety Contract）**：
- **跨上下文完全并发**：不同 `npu_runtime_ctx_t` 实例之间无共享可变全局状态。宿主进程可在同一进程的不同线程内并发运行 `PVBackend` 上下文与 `SimBackend`（或 `LinuxUioBackend`）上下文。
- **同上下文提交自动串行化**：由于 Gen-1 单核硬件的 `CSU_EXT_BASE_0..7` 为全局共享寄存器，同一 `npu_runtime_ctx_t` 内部通过互斥锁 `submit_lock` 自动串行化多线程对 `npu_session_run`、`npu_kv_bind_table` 与模型加载/卸载计数器的并发调用；底层 DMA 分配、释放与 `udmabuf0` 多文件 sysfs 缓存刷洗受独立互斥锁 `dma_lock` 保护，线程安全。
- **调用方缓冲区独占期约定**：每个 `npu_model_t` 内部持有一份 `EXT_BASE_3` 控制槽缓冲；在单次 `npu_session_run` 调用返回前，调用方不得在另一 CPU 线程并发改写本次传入的 `input_buf` 或提前读取 `output_buf`，以免破坏 D-Cache Clean/Invalidate 边界一致性。

**表 1-4：《`NPU_ERR_*` 返回码与 6 类硬件异常中断自动恢复排障速查表》**

| 返回码 / 硬件 `irq_status` 位 | 数值 / 掩码 | 精确触发根因 | HAL 自动恢复动作 | 客户应用与 BSP 工程师排障指引 |
| :--- | :---: | :--- | :--- | :--- |
| **`NPU_OK`** | `0` | 推理正常退休：`ALL_DONE (bit 0) == 1` 且故障掩码 `bits[6:1] == 0` | 已自动完成 RW1C 清灯与 `out_buf` D2H `INVALIDATE` | 直接读取 `out_buf.cpu_vaddr` 与 `res.total_cycles / pipe_busy[0..4]` |
| **`NPU_ERR_INVALID_ARG`** | `-1` | 空指针、`.npub` 魔数/双 CRC32/段偏移对齐非法、DMA `size==0` 或未 64B 对齐、物理地址 `>= 2^48` | 无硬件副作用，零内存泄漏直接拦截 | 运行 `python3 -m sw.compiler.cli inspect <model.npub>` 校验模型包是否损坏；确认 I/O 缓冲由 `alloc_dma` 分配 |
| **`NPU_ERR_NO_MEM`** | `-2` | `/dev/udmabuf0` 64 MiB CMA 池、`PVBackend` 共享内存池或 256/128 块分配表耗尽 | `npu_model_load` 自动逆序回滚已分配前置段 | 卸载闲置模型/释放不再使用的 I/O `npu_dma_buf_t`；大模型场景调大设备树 `udmabuf0` `size` 或 `shm_mb=<N>` |
| **`NPU_ERR_CAP_MISMATCH`** | `-3` | `.npub` 的 `isa_major != 1`、所需 `req_cap_mask` 超出板端 `CSU_CAP_MASK`（如在 INT8 核跑 W4A8），或 `num_cores == 0` | 拒绝下发硬件，保护 NPU 免受未知指令冲击 | 执行 `npu_mlp_smoke --probe-only` 核对板端 `cap_mask`，用匹配的 `--sku GEN1_4T` 重新编译 `.npub` |
| **`NPU_ERR_HW_FAULT`**<br>`ILLEGAL_INSN (bit 1)` | `-4`<br>`0x02` | Core Frontend 译码遇到非法 `CLASS/OPCODE`、非零保留位，或指令 DMA 缓冲漏刷 Cache 读到垃圾字节 | 锁存 `fault_pc` → RW1C 清灯 → 自动 `CSU_SOFT_RESET` 排空并重配 `IRQ_ENABLE=0x7F` | 读取 `res.fault_pc` 并运行 `npuc disasm <model.npub>` 定位第 `fault_pc` 条指令；若直接调 HAL 请确认 `cmd_buf` 已 `CLEAN` |
| **`NPU_ERR_HW_FAULT`**<br>`L1_OOB (bit 2)` | `-4`<br>`0x04` | 指令访问片上 `L1` 行地址超出当前 SKU 物理上限（Gen-1 256 KB 上限 `0x1FFF`） | 同上（自动软复位排空恢复 IDLE，后续合法模型可立即续跑） | 检查离线编译器 `--sku` 容量参数与 `@AGU` 步长配置 |
| **`NPU_ERR_HW_FAULT`**<br>`AXI_BUS_ERR (bit 3)` | `-4`<br>`0x08` | `TMA` 或取指引擎在 AXI4 总线收到 `SLVERR(2)` 或 `DECERR(3)`（访问未映射 DDR 或越过 4KB 保护页） | 同上（等待在途 AXI Burst 安全排空后再复位，防 PS 侧总线挂死） | 核对 `input_buf / output_buf` 分配字节数是否小于模型实际输入输出张量尺寸 |
| **`NPU_ERR_HW_FAULT`**<br>`EVENT_OVF (bit 4)` | `-4`<br>`0x10` | 核内 16 槽 4-bit 事件记分牌某槽位累计 `SET_EVENT` 未消费计数超过 `15` | 同上（软复位清零全部 16 个事件槽计数器） | 属于非法手写汇编/绕过编译器门禁产物；正规 `npuc` 静态门禁已 100% 阻断此异常 |
| **`NPU_ERR_HW_FAULT`**<br>`LOOP_STACK_ERR (bit 5)` | `-4`<br>`0x20` | 硬件 4 级循环栈上溢（嵌套 `> 4` 层）、下溢或 `LOOP_END` 层级失配 | 同上（软复位清空硬件循环栈与 `@AGU` 状态） | 用 `npuc disasm` 检查 `LOOP_BEGIN / LOOP_END` 配对层级 |
| **`NPU_ERR_TIMEOUT`**<br>`WDT_TIMEOUT (bit 6)` 或宿主超时 | `-5`<br>`0x40` 或 `0x00` | 核内 `WAIT_EVENT` 死锁触发硬件看门狗（`0x40`），或宿主 `poll(/dev/uio0)` 超出 `timeout_ms`（默认 5000 ms） | 自动触发 `CSU_SOFT_RESET`；若 AXI 排空自身在 100 ms 内仍未回 `IDLE`，返回 `-5` | 检查 KV260 设备树 GIC SPI 89 中断绑定（`cat /proc/interrupts` 查 `edge-npu`）以及 PL 时钟/复位信号是否正常释放 |
| **`NPU_ERR_IO`** | `-6` | `/dev/uio0` 或 `/dev/udmabuf0` 缺失/权限不足、`pv_worker.py` 管道断开、或收到 `ALL_DONE=0` 伪中断 | 安全关闭已打开句柄，清理临时共享内存文件 | KV260 上运行 `fpga/kv260/scripts/run_kv260_smoke.sh` 检查 `xmutil loadapp`、`u-dma-buf` 内核模块与 `sudo` 权限 |

---

## 第二章（专章一）：用户态多态 `NpuHal` 三后端架构与未来 Linux `drivers/accel` DRM 演进

### 2.1 子问题痛点与精确 I/O：如何在无硅片期消除“软件等板子”并保证量产切 DRM 零重写？

- **工程痛点**：
  1. **硅前开发空窗期与环境割裂**：在芯片流片或 FPGA 时序收敛前，Host Runtime 若强绑定 Linux 内核驱动接口，软件团队将被迫阻塞或依赖沉重的全系统模拟器；反之，若在业务层散落平台条件编译分支，仿真测过的代码路径与实板跑的代码路径根本不是同一套二进制，极易出现“仿真全过、上板必挂”。
  2. **裸寄存器接口锁死量产演进**：原型期在单进程下用 `/dev/uio0` 直写 `Global CSU` MMIO 最敏捷，但 Linux 主线 AI 加速器标准子系统 `drivers/accel/`（基于 DRM/GEM）出于多进程安全隔离**严禁用户态直接 `mmap` 控制寄存器**。若 HAL 向上暴露 `mmio_read32 / mmio_write32`，未来切换量产内核驱动时整个 `sw/runtime/core/` 必须推倒重写。
- **子问题精确 I/O**：
  - **上层输入（来自 `sw/runtime/core/`）**：与具体传输介质无关的作业级请求——设备路径/配置串 `dev_path`、DMA 内存申请 `(size_bytes, align)`、缓存刷洗指令 `(npu_dma_buf_t, npu_cache_dir_t)`、完整作业描述符 `npu_job_desc_t`（含 `core_mask`、`cmd_paddr`、`cmd_len_bytes`、`ext_base[0..7]`、`timeout_ms`）以及软复位掩码 `core_mask`。
  - **底层输出（面向三类执行体与上层）**：驱动 Python 功能黄金模型、Verilator C++ RTL 仿真器或 KV260 物理硅片完成计算，向上统一返回硬件能力结构体 `npu_hw_caps_t`、64B 对齐的 48-bit `npu_dma_buf_t` 及包含 5 管道周期与异常现场的 `npu_job_result_t`。

### 2.2 业界与友商主流方案对比

**表 2-1：AI 芯片硅前联调与运行时驱动分层五大技术流派对比**

| 技术流派 / 代表厂商 | 核心架构划分与运行机制 | 突出工程优势 | 在 4T/20T 端侧 NPU 原型与量产双目标下的真实短板 |
| :--- | :--- | :--- | :--- |
| **1. QEMU 全系统虚拟化**<br>（传统 SoC BSP 路线） | 在 QEMU ARM64 虚拟机内跑完整 Linux 内核，再用 C 编写 NPU 虚拟外设挂接虚拟 GIC 与 DDR | 可提前演练内核态 `ko` 编译与设备树挂载 | 虚拟外设需重复实现一遍 NPU 行为模型（违反单一真源且易与 `4.1 PVModel` 漂移）；全系统启动慢、单次回归比原生进程慢 `50x–100x`，更无法同进程直连 Verilator RTL |
| **2. 重型私有内核驱动**<br>（早期定制 `char dev` + 内核调度） | 从第一天起编写数千行内核态 `platform_driver`，在内核态维护内存池、寄存器序列与任务队列 | 用户态封装极薄 | 每次微调 CSU 寄存器或排障都会引发内核 `Oops / Panic` 整板重启；强绑定特定内核头文件树，完全无法在 macOS 开发机原生编译运行 |
| **3. 华为昇腾 CANN（ACL + GE）**<br>（云边一体全栈运行时） | 用户态 AscendCL + 在线图引擎（Graph Engine）+ Runtime + 内核态驱动，提供完备 `Device/Context/Stream` | 多流异步并发与生态接口极其成熟 | 在线图引擎体积达数百 MB、初始化内存与冷启动开销大；对于无核内 SU、全静态编译的 4T 嵌入式边缘 SoC 属于严重算力与存储过载 |
| **4. 瑞芯微 RKNN 划分**<br>（用户态 `librknnrt.so` + 薄内核 `rknpu`） | 将离线 `.rknn` 解析、内存池与算子编排全部留在用户态 `.so`，内核态 `rknpu`（DRM/char）仅管 DMA 缓冲、IOMMU、门铃提交与 IRQ 回收 | 内核驱动极薄且稳定，用户态可用 `gdb` 直接调试，端侧内存占用极低 | 商业闭源生态未向芯片研发期暴露同进程“Python 黄金模型 vs RTL 周期仿真”的多态后端接口 |
| **5. Linux 主线 `drivers/accel/`**<br>（Intel NPU / Habana Gaudi DRM） | 遵循 Linux 6.2+ 标准加速器框架：基于 `DRM_IOCTL` 管理 GEM 显存对象、`dma_fence` 同步、SMMU 页表隔离与 `DMA-BUF` 零拷贝 | 多进程安全隔离、零拷贝对接 V4L2/ISP，上游主线长期维护 | 严禁用户态直访 MMIO；在 KV260 早期硬件频繁迭代阶段过早引入完整 DRM 内核栈，会拖慢 RTL–软件快速闭环效率 |

### 2.3 我方选型理由与演进边界：8 原语极薄 Job-Level `NpuHal` + 无 QEMU 双产物同进程多态

吸收 **RKNN 用户态重逻辑/薄内核提交划分** 与 **Linux `drivers/accel` 作业级隔离思想**，同时彻底摒弃 QEMU，我方确立两项核心架构决策：

1. **为什么锁定“8 原语 Job-Level `npu_hal_ops_t` 虚表”，而不是 Register-Level MMIO 虚表？**
   `npu_hal_ops_t` 仅暴露 **`open`、`close`、`query_caps`、`alloc_dma`、`free_dma`、`sync_cache`、`submit_and_wait`、`soft_reset`** 共 8 个作业级函数指针。`sw/runtime/core/` 只知道“组装 `npu_job_desc_t` 并等待 `npu_job_result_t`”，对底层究竟是写 MMIO 寄存器、发进程间管道帧还是调内核 `ioctl` 完全无感。需要操作 `Global CSU` 寄存器的两个后端（`SimBackend` 与 `LinuxUioBackend`）在 HAL **内部**共享同一份 `hal/csu_mmio_helper.c`（通过 6 函数底层回调 `csu_mmio_ops_t` 注入读写与等待动作）。这样既消除了寄存器序列重复代码，又保证未来量产新增 `LinuxAccelDrmBackend`（将 `alloc_dma` 映射为 `DRM_IOCTL_ACCEL_GEM_CREATE`，将 `submit_and_wait` 映射为 `DRM_IOCTL_ACCEL_SUBMIT + drmSyncobjWait`）时，**上层 `core/`、客户 C 应用与测试套件 0 行代码修改**。
2. **为什么采用“无 QEMU 双构建包同进程多态”？**
   每个后端导出独立只读虚表单例（`npu_hal_pv_ops`、`npu_hal_sim_ops`、`npu_hal_uio_ops`）。Mac 构建包（`libnpu_runtime_mac.a`）同时内聚 `PVBackend + SimBackend`，允许验证进程在**同一个 C++ `main()`** 里左开 `PVBackend`、右开 Verilator `SimBackend (PHYS_K0=8/2)`，喂入同一份 `.npub` 当场逐字节 `memcmp`；KV260 板端构建包（`libnpu_runtime_kv260.a/.so`）同时内聚 `LinuxUioBackend + PVBackend`，在板上同一脚本内直接完成 `FPGA 硅片输出 == PV 黄金模型输出` 的终极闭环，编译与回归速度比 QEMU 快两个数量级。

### 2.4 完整架构图、三后端通讯机制、核心数据结构与 DRM 演进映射

```mermaid
flowchart TD
    APP["上层应用与验板工具<br/>业务进程 / npu_mlp_smoke"]
    CORE["Host Runtime Core<br/>双 CRC32 加载与 8 槽重定位"]
    VTABLE["8 原语 Job-Level NpuHal<br/>npu_hal_ops_t 多态虚表"]

    PV["PVBackend 黄金模型<br/>管道 IPC + POSIX 共享内存"]
    SIM["SimBackend 周期仿真<br/>Verilator 桥 + 毒化影子内存"]
    UIO["LinuxUioBackend 实板<br/>uio0 MMIO + udmabuf0 CMA"]
    DRM["LinuxAccelDrmBackend<br/>Gen-2 DRM/GEM 量产演进"]

    CSU["csu_mmio_helper.c<br/>共享寄存器序列与排空复位"]

    APP --> CORE --> VTABLE
    VTABLE --> PV
    VTABLE --> SIM
    VTABLE --> UIO
    VTABLE -. "core/ 零修改平滑切换" .-> DRM
    SIM --> CSU
    UIO --> CSU
```

**图 2-1：Host Runtime Core 与 8 原语 Job-Level `NpuHal` 多态后端分层架构图**

图 2-1 中自顶向下的模块分工与共享机制拆解如下：
- **上层业务与运行时核心（`APP → CORE`）**：客户 C/C++ 应用、`npu_mlp_smoke` 与 `4.4` 验收套件统一调用 `sw/runtime/core/`；`core/` 层零平台条件分支，专注管理 `npu_ctx`、零信任 `.npub` 双 CRC-32 加载、`EXT_BASE_0..7` 8 槽物理重定位以及 `< 5 us` `seq_pos` 动态控制槽更新。
- **冻结 8 原语虚表防火墙（`VTABLE`）**：`npu_hal_ops_t` 仅暴露 `open / close / query_caps / alloc_dma / free_dma / sync_cache / submit_and_wait / soft_reset` 8 个作业级函数指针，彻底屏蔽底层传输介质差异。
- **四大同进程多态后端（`PV / SIM / UIO / DRM`）**：① `PVBackend` 通过 `<II` 二进制管道帧 + `> 4 GiB` POSIX 共享 `mmap` 驱动常驻 `pv_worker.py`；② `SimBackend` 通过 `npu_sim_bridge.h` 直连 `4.1` Verilator RTL，内建 `4 KB` 保护页稀疏分配器与 `strict_cache=1` 毒化影子内存；③ `LinuxUioBackend` 对接 KV260 `/dev/uio0`（`0xA000_0000`, GIC SPI 89）与 `/dev/udmabuf0` `64 MiB` CMA 池；④ `LinuxAccelDrmBackend` 为 Gen-2 量产 `/dev/accel/accel0`（DRM/GEM + SMMU IOVA + `DMA-BUF` 零拷贝 + `drm_sched` 多进程隔离）预留零重写切换槽位。
- **内部共享寄存器引擎（`CSU`）**：`SimBackend` 与 `LinuxUioBackend` 复用同一份 `hal/csu_mmio_helper.c`，统一执行 48-bit `LO/HI` 拆分、`arm_irq`、`dsb sy` 屏障、`DOORBELL` 点火、唯一所有权 `RW1C` 清灯与在途 AXI 排空软复位。

#### （1）`PVBackend` 跨进程零拷贝共享内存与 `<II` 二进制帧协议（`hal/pv_backend.c` & `hal/npu_pv_ipc.h`）

为彻底规避在 C 中直接嵌入 `libpython` 带来的 macOS Python 3.14 与 KV260 Ubuntu Python 3.10 ABI 不兼容及 GIL 线程陷阱，`PVBackend` 在 `open()` 时创建跨平台 POSIX 临时共享内存文件 `/tmp/npu_pv_shm_XXXXXX`（默认 `64 MiB`，双向 `MAP_SHARED`），并以 `fork + execlp` 拉起常驻子进程 `python3 verif/pv_model/pv_worker.py --shm <path> --shm-size <bytes> --iter1-p1`（消除每次 ~30 ms 解释器冷启动，单次 IPC 往返 `< 200 us`）。全部 DMA 缓冲在该共享内存池上采用可移植 First-Fit 子分配器 `npu_cma_pool_t` 分配，起始模拟物理基址锚定在 **`0x0001_0000_0000ULL`（4 GiB 之上）** 以常态化压测 48-bit 高位传递；同时支持 `dev_path="inproc=1"` 进程内 C 回调快速路径。父子进程间经匿名管道收发 Little-Endian `<II`（`msg_type, payload_len`）定长 8B 帧头，**所有响应帧强制置位 `0x8000_0000`**：

**表 2-2：`PVBackend` 与 `4.1 pv_worker.py` 联签二进制帧协议（Little-Endian）**

| 消息宏名 | `msg_type` | 方向 | 载荷字节数与精确字段布局（`struct` 记法） | 运行时行为与零拷贝机制 |
| :--- | :---: | :---: | :--- | :--- |
| `NPU_PV_MSG_QUERY_CAPS` | `0x0000_0001` | C → Py | `0 B`（无载荷） | `open()` 时查询模拟硬件规格并缓存至 `cached_caps` |
| `NPU_PV_RSP_QUERY_CAPS` | `0x8000_0001` | Py → C | `32 B`：`<i I Q I I I I`（`status, isa_ver, cap_mask, sku_geom, cores, l1_kb, l2_kb`） | Iter-1 返回 `0x01010000`、`cap=0x1`、`geom=0x10400448`、`1核 256KB` |
| `NPU_PV_MSG_SUBMIT_JOB` | `0x0000_0002` | C → Py | `88 + 24*N B`：固定头 `<I Q I I 8Q I`（`core_mask, cmd_paddr, cmd_len, timeout_ms, ext_base[0..7], num_regions`）+ `N` 项 `<Q Q Q`（`dma_paddr, size_bytes, shm_offset`） | Worker 根据 `(dma_paddr, size_bytes, shm_offset)` 直接在已 `mmap` 的共享内存切片上原地读写指令与张量，**零管道大块拷贝** |
| `NPU_PV_RSP_SUBMIT_JOB` | `0x8000_0002` | Py → C | `44 B`：`<i Q 5I I I I`（`status, total_cycles, pipe_busy[0..4], comp_code, irq_status, fault_pc`） | 原样填充 `npu_job_result_t`；遇到非法指令或越界精准返回 `-4` 与对应 `irq_status / fault_pc` |
| `NPU_PV_MSG_SOFT_RESET` | `0x0000_0003` | C → Py | `4 B`：`<I`（`rst_word`：`0x8000_0000` 为全局复位，低 4 位为核复位掩码） | 清空 `PVModel` 核内事件桶、循环栈、`@AGU` 与故障锁存态，响应 `0x8000_0003`（`4 B <i`） |
| `NPU_PV_MSG_SHUTDOWN` | `0x0000_0004` | C → Py | `0 B`（无载荷） | `close()` 时优雅通知 Worker 退出，排空管道并 `waitpid` 回收，零僵尸进程与 `/tmp` 残留 |

#### （2）`SimBackend` Verilator C ABI 桥接与 4KB 保护页稀疏 48-bit 内存模型（`hal/sim_backend.cpp` & `hal/npu_sim_bridge.h`）

`SimBackend` 通过全仓唯一权威 C 接口 `sw/runtime/hal/npu_sim_bridge.h`（`verif/ut/common/npu_sim_bridge.cpp` 直接通过 `-Isw/runtime/hal` 引用，严禁双份拷贝）驱动 `4.1` 编译的 Verilator `Vnpu_top` 模型（支持 `phys_k0=8` 256-bit AXI 与 `phys_k0=2` 128-bit AXI 双配置）。不同于预先 `malloc` 数 GB 平坦大数组的粗糙做法，`SimBackend` 实现了 **带 4 KB 未映射保护页（Guard Gap）的 48-bit 稀疏区域表 `regions[256]`**：每次 `alloc_dma` 从 `0x0001_0000_0000ULL` 起分配 64B 对齐物理区间，并在相邻两块缓冲之间强制留出 **`4096 B` 未映射空洞**。当 Verilator RTL 的 AXI Master 发起读写突发时，桥接层先按 `WSTRB` 拆解为连续有效字节段，同步回调 `sim_ddr_read_cb / sim_ddr_write_cb(user_ctx, paddr48, buf, len)`：若 `[paddr48, paddr48 + len)` 完整落在某活跃段内则返回 `NPU_SIM_AXI_OKAY(0)`；一旦 RTL 地址计算越界哪怕 1 个字节踏入 4 KB 保护空洞，回调立即返回 **`NPU_SIM_AXI_DECERR(3)`**（或命中故障注入地址时返回 `SLVERR(2)`），直接驱动 RTL `Global CSU` 拉起 `NPU_IRQ_BIT_AXI_BUS_ERR` 中断！

**表 2-3：`SimBackend` 与 `4.1` Verilator 唯一权威 C ABI 契约表（`sw/runtime/hal/npu_sim_bridge.h`）**

| C ABI 函数 / 回调类型 | 参数与返回值摘要 | 跨团队边界语义与关键不变量 |
| :--- | :--- | :--- |
| `npu_sim_create` / `npu_sim_destroy` | `(const char *cfg, void **out_h) -> int` | 解析统一配置串 `phys_k0=<8/2>,fst=<path>,seed=<u32>,max_stall=<u32>,axi_check=<0/1>`（`SimBackend` 本地消费 `strict_cache=<0/1>`），返回前自动完成 4 拍低有效 `rst_n=0` 硬件复位 |
| `npu_sim_register_mem_cbs` | `(void *h, void *uctx, rd_fn, wr_fn) -> int` | 注册 48-bit 连续字节段读写回调；回调返回 AMBA AXI4 标准响应码 `OKAY(0) / SLVERR(2) / DECERR(3)` |
| `npu_sim_register_bresp_hook` | `(void *h, void *uctx, bresp_fn) -> int` | 可选 AXI B 通道写落盘钩子（供 `4.1` L2 Epoch Scoreboard 观测落盘数据） |
| `npu_sim_mmio_read32 / write32` | `(void *h, uint32_t off, ...) -> int` | 驱动 Verilator 顶层 AXI4-Lite Master 读写 `Global CSU` 寄存器（`0=OK, -1=非法参数, -6=总线错误`） |
| `npu_sim_step_until_irq` / `step_cycles` | `(void *h, uint64_t max_cyc, int *irq, uint64_t *cyc) -> int` | 推进 RTL 主时钟直至 `irq_out == 1`（返回 `0, *irq=1`）或耗尽 `max_cyc`（返回 `-5 NPU_ERR_TIMEOUT`） |
| `npu_sim_set_axi_profile` / `get_axi_violations` | `(void *h, seed, max_stall, fault_addr)` / `-> uint32_t` | 动态注入 AXI 随机背压停顿、指定物理地址 `SLVERR` 故障，以及读取 SVA/协议检查器违例计数（门禁要求恒为 `0`） |

#### （3）`LinuxUioBackend`、核心内部数据结构总表与未来 `drivers/accel` DRM 演进映射

`LinuxUioBackend` 严格消费 `2.3` 维护的唯一权威设备树 Overlay `fpga/kv260/dts/npu_kv260.dtsi`（不维护任何私有重复 `.dts`）：`edge-npu@a0000000` 绑定内核通用驱动 `generic-uio`（暴露 `/dev/uio0`，映射 `M_AXI_HPM0_FPD` `0xA000_0000` 64 KB 寄存器窗与 GIC SPI 89 高电平敏感中断 `<0 89 4>`）；`udmabuf0` 绑定 `ikwzm,u-dma-buf`（暴露 `/dev/udmabuf0` 64 MiB 连续物理 CMA 池及 `/sys/class/u-dma-buf/udmabuf0/{phys_addr,size,sync_*}` 属性文件）。其内部 CMA 子分配器 `npu_cma_pool_t` 剥离了所有 Linux 专属系统头文件依赖，在 macOS 上同样 100% 参与编译并接受 `UT-RT-08` 碎片回收、对齐跨页与 OOM 边界单测。

**表 2-4：`3.3` 核心运行时与三后端内部数据结构字段语义及不变量总表**

| 数据结构 | 所在模块 | 核心成员组成 | 关键不变量与所有权规则 |
| :--- | :--- | :--- | :--- |
| **`npu_runtime_ctx_t`** | `core/npu_runtime.c` | `hal_ops, hal_ctx, hw_caps, submit_lock, active_models, default_timeout_ms(5000)` | 绑定唯一后端实例；`submit_lock` 为三层锁序根节点 |
| **`npu_model_t`** | `core/npu_runtime.c` | `ctx, hdr(128B), cmd_buf, wgt_buf, arena_buf, kv_buf, kv_is_external, ctrl_slot_buf(64B), const_buf` | `kv_is_external == true` 时 `npu_model_unload` 绝不释放外部绑定的 `kv_buf` |
| **`npu_ctrl_slot_t`** | `include/npu_hal.h` | `seq_pos(u32), max_seq_len(u32), kv_page_tbl_paddr(u64), reserved[12]` | 固定 **64 B**（单条 ARM64 Cache Line），绑定 `EXT_BASE_3` |
| **`struct npu_hal_ctx`** | `hal/npu_hal_internal.h` | `kind(PV/SIM/UIO), hw_lock, dma_lock, cached_caps, caps_valid` | 所有后端私有上下文的首成员（C 结构体单继承多态公共头） |
| **`pv_hal_ctx_t`** | `hal/pv_backend.c` | `base, worker_pid, to/from_worker_fd, shm_fd, shm_base, shm_pool, regions[256], inproc_exec_fn` | `shm_pool` 起始物理地址固定 `0x0001_0000_0000ULL`；`close()` 确保 `unlink` 共享文件 |
| **`sim_hal_ctx_t`** | `hal/sim_backend.cpp` | `base, sim_handle, phys_k0(8/2), freq_mhz(1000/100), strict_cache, next_paddr, regions[256]` | 相邻 `regions[i]` 间隔 `4096 B` 未映射保护页；`strict_cache=1` 启用 `dev_shadow` |
| **`uio_hal_ctx_t` & `npu_cma_pool_t`** | `hal/linux_uio_backend.c` | `base, uio_fd, mmio_base(64KB), cma_fd/vaddr/paddr, sync_*_fd(5个), dcache_line_bytes, blocks[128]` | `cma_paddr + cma_total_bytes <= 2^48`；5 个 `udmabuf0` sysfs 同步 fd 由 `dma_lock` 串行保护 |

**表 2-5：`NpuHal` 8 原语从当前 `LinuxUioBackend` 到量产 Linux `drivers/accel` DRM 的零重写映射表**

| `npu_hal_ops_t` 原语 | Iter-1 KV260 `LinuxUioBackend` 实现机制 | Gen-2 量产 `LinuxAccelDrmBackend`（`drivers/accel/`）演进机制 | 上层 `core/` 修改量 |
| :--- | :--- | :--- | :---: |
| `open / close` | `open("/dev/uio0")` + `mmap` 64KB MMIO + `open("/dev/udmabuf0")` + `csu_helper_init_device` | `open("/dev/accel/accel0")` + 创建进程专属 DRM VM / SMMU 页表上下文 | **0 行** |
| `query_caps` | 经 MMIO 读 `CSU_ISA_VER / CAP_MASK / SKU_GEOM` | `DRM_IOCTL_ACCEL_GET_PARAM`（内核 probe 期缓存只读硬件能力） | **0 行** |
| `alloc_dma / free_dma` | 在 64 MiB `udmabuf0` CMA 池内 First-Fit 分配 64B 对齐连续物理块（`dmabuf_fd = -1`） | `DRM_IOCTL_ACCEL_GEM_CREATE`（离散物理页经 SMMU 映射为连续 48b IOVA）或 `drmPrimeFDToHandle` 零拷贝导入 V4L2 `dmabuf_fd` | **0 行** |
| `sync_cache` | `udmabuf0` sysfs 内核态 L1+L2 DMA 同步（备选 EL0 `DC CVAC / DC CIVAC + DSB SY`） | `DMA_BUF_IOCTL_SYNC` 或由内核 `SUBMIT` `ioctl` 自动执行 `dma_sync_sgtable_for_device/cpu` | **0 行** |
| `submit_and_wait` | 用户态 `csu_helper_submit_and_wait` 写 MMIO + `poll(/dev/uio0)` + 单一 RW1C | `DRM_IOCTL_ACCEL_SUBMIT`（内核 `drm_gpu_scheduler` 仲裁多进程队列并由内核 ISR 独占清 RW1C）+ `drmSyncobjWait` | **0 行** |
| `soft_reset` | 用户态写 `CSU_SOFT_RESET` + 轮询 `IDLE` + 重配 `IRQ_ENABLE=0x7F` | 内核 `drm_sched_job_timedout` TDR 自动挂起故障上下文、复位排空并隔离违规进程 | **0 行** |

---

## 第三章（专章二）：零信任 `.npub` 容器加载器、双 CRC32 防篡改与 48-bit 8 槽物理基址重定位

### 3.1 子问题痛点与精确 I/O：如何在零信任边缘环境中防损坏越界并实现零指令改写重定位？

- **工程痛点**：
  1. **不可信存储与 OTA 传输截断风险**：板端 `.npub` 文件经网络下发或 Flash 读取时，可能出现文件截断、比特翻转或恶意构造的超大段偏移（例如 `wgt_offset = 0xFFFF_FFFF_FFFF_FF80, wgt_size = 256`）。若加载器用朴素 `offset + size > file_size` 校验，64-bit 无符号加法会直接发生整数回绕（Wrap-around）绕过检查，引发用户态 `memcpy` 段错误崩溃甚至内存越界读取。
  2. **无 MMU / 物理地址动态浮动与只读指令冲突**：在 KV260 `udmabuf0` 或多模型交替加载场景下，模型的权重池、激活池与每帧输入输出张量每次拿到的 48-bit 物理地址（如 `0x0000_7800_0000` 或 `> 4 GiB` 的 `0x000F_1234_0000`）都是运行时动态决定的；而 `.npub` 中的指令流必须在编译期完全定长固化且保持只读防篡改。
- **子问题精确 I/O**：
  - **输入**：原始内存块 `(npub_data, npub_size)` 与当前设备硬件能力 `ctx->hw_caps`（`isa_ver / cap_mask / num_cores / l1_kb`）。
  - **输出**：通过全部 6 道零信任关卡后产出 `npu_model_t` 实例（持有已完成 `NPU_CACHE_CLEAN` 的常驻 48-bit DMA 缓冲句柄），并在每次 `npu_session_run` 时生成绑定 8 槽物理基址的 `npu_job_desc_t`；任一关卡失败或中途 DMA OOM 时**精确返回对应错误码并 100% 回滚已分配缓冲**。

### 3.2 业界与友商主流方案对比

**表 3-1：NPU 可执行模型容器校验与外部地址重定位三大方案对比**

| 方案流派 | 地址绑定与校验机理 | 优势 | 核心缺陷与淘汰原因 |
| :--- | :--- | :--- | :--- |
| **1. ELF 动态重定位表**<br>（类 CPU `.so` / 部分 DSP 固件） | 加载器根据 `.rela` 重定位表在运行期直接改写指令机器码中的物理地址立即数 | 无需硬件提供额外基址寄存器 | **破坏指令只读性与端到端哈希**：多实例无法共享只读代码页；每次换绑 `input_buf` 都要重改机器码并重刷整段指令 Cache，延迟飙升 |
| **2. FlatBuffers / Vela 单校验容器**<br>（TFLite Micro / Ethos-U） | Schema 偏移表零拷贝读取，文件尾附单一校验或无强硬件校验 | 解析轻量，适合 MCU 单片机 Flash 直读 | 缺少分离的“微秒级 Header 快验 + 全载荷强校验”；若文件在数十 MB 权重末尾损坏，需读完全文件才能发现 Header 早已非法 |
| **3. TensorRT / QNN 私有序列化引擎** | 紧耦合特定驱动小版本与硬件微架构参数的黑盒二进制流 | 加载即映射内部对象 | 跨 `PHYS_K0=8`（仿真）与 `PHYS_K0=2`（FPGA）无法共享同一份二进制包；内部无透明 64B DMA 区段对齐契约 |

### 3.3 我方选型理由：128B 分级双 IEEE CRC-32 + 硬件 `EXT_BASE_0..7` 零拷贝基址重定位

我方与 `3.2c` 编译器联合锁定 `sw/compiler/ir/npub_format.py` 与 `sw/runtime/core/npub_loader.c` 的严格镜像契约：
1. **双 CRC-32（IEEE 802.3 多项式 `0xEDB88320`，100% 对齐 Python `zlib.crc32`）分级防篡改**：`header_crc32` 独立保护前 128B 清单（计算时将偏移 `0x50..0x53` 临时视作 0），加载器仅需 `< 1 us` 即可拦截坏包或头部篡改；通过后再用 `payload_crc32` 校验偏移 `128..npub_size-1` 的全部指令、分形权重与 64B 零填充区，杜绝任何单比特静默坏数进入硅片。
2. **软硬解耦的 8 槽 48-bit 硬件重定位（`G0` 归属隔离）**：编译器在指令与 `CSR` 中只编码“槽号 `0..7` + 槽内 32-bit/48-bit 相对偏移”（且编译器静态门禁严禁指令写 `G0: CSR_EXT_BASE_0..7`）；Host Runtime 独占通过 `Global CSU` 的 `CSU_EXT_BASE0_LO..CSU_EXT_BASE7_HI`（MMIO `0x0100..0x013C`）注入真实 48-bit 物理基址，硬件 `TMA` 在发起 AXI 事务时实时相加 ` CSU_EXT_BASE[slot] + rel_offset`。由此实现 **`.npub` 指令流终身只读、每帧切换 `input/output` 仅需写 4 个 32-bit 寄存器**。

### 3.4 完整零信任加载流水线、防回绕数学判据、`EXT_BASE_0..7` 重定位与手算实例

```mermaid
flowchart LR
    IN["输入字节流<br/>npub_data, npub_size"] --> G1["1. 头部安全解包<br/>size>=128 逐字节 LE 读取"]
    G1 --> G2["2. 魔数与双 CRC32<br/>Header + Payload 校验"]
    G2 --> G3["3. 硬件能力门禁<br/>ISA 版本与 cap_mask 匹配"]
    G3 --> G4["4. 防回绕边界审计<br/>64B 对齐与无溢出减法判据"]
    G4 --> G5["5. 事务型 DMA 分配<br/>48-bit 池分配与失败回滚"]
    G5 --> G6["6. 常驻段刷洗就绪<br/>NPU_CACHE_CLEAN 输出模型"]
```

**图 3-1：零信任 `.npub` 六级加载校验与事务型 48-bit DMA 分配流水线**

图 3-1 六道加载关卡的校验不变量与失败处置如下：
1. **尺寸与字节序读取（`G1`）**：先断言 `npub_size >= 128`，再用逐字节移位的 `read_le16/32/64` 解包 128B 头部，彻底根除未对齐指针强转引发的未定义行为（UB）。
2. **魔数与分级双 CRC-32（`G2`）**：核验 `magic == "NPUB"`，先以 `< 1 us` 完成前 128B `header_crc32` 快验，通过后再校验偏移 `128..npub_size-1` 的 `payload_crc32`（分配任何 DMA 前拦截一切损坏包）。
3. **硬件能力门禁（`G3`）**：核对 `isa_major == ((hw_caps.isa_ver >> 16) & 0xFF)`（Iter-1 为 `1`）且 `(req_cap_mask & ~hw_caps.cap_mask) == 0`，失配返回 `NPU_ERR_CAP_MISMATCH(-3)`。
4. **防回绕边界与对齐审计（`G4`）**：强制 `cmd_size > 0` 且为 `8 B` 整数倍；各非空段起始偏移 `off >= 128`、满足 `64 B` 对齐且通过无溢出减法不等式 `sz <= npub_size - off`。
5. **事务型 48-bit DMA 分配（`G5`）**：依次为 `cmd_buf`、`EXT_BASE_0 (wgt)`、`EXT_BASE_1 (arena)`、`EXT_BASE_2 (kv)`、`EXT_BASE_3 (64B ctrl_slot)` 与 `EXT_BASE_6 (const)` 申请 64B 对齐 `< 2^48` 物理缓冲，中途任一步 `NO_MEM` 立即 `goto fail` 逆序全额回滚。
6. **加载期常驻段刷洗（`G6`）**：对已装载字节的常驻段一次性执行 `NPU_CACHE_CLEAN` 落盘物理 DRAM，产出只读就绪的 `npu_model_t` 句柄。

#### （1）128B `.npub` Header 精确字节契约与防整数回绕数学不等式

为彻底消除 ARM32/严格对齐架构下的未对齐内存访问未定义行为（UBSan），`npub_loader.c` 一律使用逐字节移位组合的 `read_le16 / read_le32 / read_le64` 解析以下 128B 头部，并对 `cmd`、`wgt`、`const` 三段强制执行 **无溢出减法边界不等式**：

$$\text{ValidSection}(off, sz, N) \iff (off \bmod 64 = 0) \;\land\; (128 \le off \le N) \;\land\; (sz \le N - off)$$

注意上式中先断言 $off \le N$，再用减法 $sz \le N - off$ 替代加法 $off + sz \le N$，在数学与 C64 无符号算术上 **100% 根治了 `uint64_t` 加法溢出回绕漏洞**。

**表 3-2：冻结 128B `.npub` Header 字节偏移与 `npub_loader.c` 精确拦截判据**

| 字节偏移 | 宽度 | Little-Endian 字段 | 语义说明 | 加载器零信任校验判据与失败错误码 |
| :---: | :---: | :--- | :--- | :--- |
| `0x00..0x03` | 4 B | `magic[4]` | 固定文件魔数 | `memcmp(magic, "NPUB", 4) == 0`，否则 `NPU_ERR_INVALID_ARG` |
| `0x04..0x07` | 2B + 2B | `isa_major / isa_minor` | 目标 ISA 主次版本号 | `isa_major == ((hw_caps.isa_ver >> 16) & 0xFF)`（即 `1`），否则 `NPU_ERR_CAP_MISMATCH` |
| `0x08..0x0F` | 8 B | `req_cap_mask` | 模型所需硬件扩展能力位图 | `(req_cap_mask & ~hw_caps.cap_mask) == 0` 且 `cores > 0, l1_kb > 0`，否则 `NPU_ERR_CAP_MISMATCH` |
| `0x10..0x1F` | 8B + 8B | `cmd_offset / cmd_size` | 64-bit 指令流段起始偏移与字节长 | `cmd_size > 0`、`cmd_size % 8 == 0`、`cmd_size <= UINT32_MAX` 且满足 `ValidSection`，否则 `NPU_ERR_INVALID_ARG` |
| `0x20..0x2F` | 8B + 8B | `wgt_offset / wgt_size` | 6D 分形权重 + Bias + Scale/ZP 段 | `ValidSection(wgt_offset, wgt_size, npub_size)`（允许 `wgt_size == 0`），否则 `NPU_ERR_INVALID_ARG` |
| `0x30..0x3F` | 8B + 8B | `const_offset / const_size` | 静态查找表 / 常量段 | `ValidSection(const_offset, const_size, npub_size)`（允许 `const_size == 0`），否则 `NPU_ERR_INVALID_ARG` |
| `0x40..0x4F` | 8B + 8B | `arena_size / kv_size` | 运行时中间激活池与 KV-Cache 需求字节数 | `> 0` 时按 64B 向上对齐分配清零 DMA 缓冲；`== 0` 时跳过分配且对应 `ext_base` 置 `0` |
| `0x50..0x57` | 4B + 4B | `header_crc32 / payload_crc32` | 头部与载荷独立 IEEE CRC-32 | 任一失配立即返回 `NPU_ERR_INVALID_ARG`（在分配任何 DMA 之前拦截） |
| `0x58..0x7F` | 40 B | `reserved[40]` | 保留扩展区（Iter-2B 多入口预留） | 纳入 `header_crc32` 保护范围，防未授权篡改 |

#### （2）`EXT_BASE_0..7` 8 槽 ABI 绑定与 `> 4 GiB` 48-bit 高低 32-bit 拆分写入序列

所有非零物理地址（含 `cmd_paddr` 与 `ext_base[0..7]`）必须同时满足 **64B 缓存行对齐**（`(paddr & 0x3FULL) == 0`）与 **48-bit 寻址上限**（`paddr < 0x0001_0000_0000_0000ULL`）。由于 AXI4-Lite 控制面寄存器宽度为 32-bit，`csu_mmio_helper.c` 将每个 48-bit `uint64_t paddr` 严格拆分为低 32 位与高 16 位依次写入：

$$\text{REG\_LO} = \text{uint32\_t}(\text{paddr} \mathbin{\&} \text{0xFFFF\_FFFF}), \qquad \text{REG\_HI} = \text{uint32\_t}((\text{paddr} \gg 32) \mathbin{\&} \text{0x0000\_FFFF})$$

以加载 `verif/e2e/fixtures/mlp2_16x64x64_res.npub`（2 层残差 INT8 MLP：两层矩阵乘维度均为 `(M, K, N) = (16, 64, 64)`，层间中间激活 `H[16, 64]` 在片上 `L1[0x1000]` 直接常驻级联故 `arena_size = 0 B`；`cmd_size = 52 × 8 B = 416 B` 按 64B Cache Line 向上圆整分配 `(416 + 63) & ~63 = 448 B`；`wgt_size = 2 × (4,096 B 分形权重 + 256 B INT32 Bias) = 8,704 B` 恰好 `136 × 64 B` 对齐；输入 `X[16, 64] = 1,024 B`，输出 `Y[16, 64] = 1,024 B`）并分配在 `> 4 GiB` 高位物理基址 `0x000F_1234_0000` 为例，加载后 `npu_model_t` 内存实例与 `Global CSU` 重定位寄存器的精确拆分值如下：

**表 3-3：`EXT_BASE_0..7` 跨团队槽位 ABI、生命周期与 `> 4 GiB` 高位地址重定位手算实例**

| 槽位 / 寄存器组 | MMIO 偏移 (`LO / HI`) | 生命周期与 NPU 权限 | 来源数据段与示例字节大小 | 分配的 48-bit 物理地址 (`dma_paddr`) | 写入 `LO` (`32-bit`) | 写入 `HI` (`16-bit`) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| **`CORE0_CMD_BASE`** | `0x0040 / 0x0044` | 模型常驻（NPU 取指 RO） | `model->cmd_buf`（`416 B` → 分配 `448 B`） | `0x000F_1234_0000` | `0x1234_0000` | `0x0000_000F` |
| **`EXT_BASE_0`** | `0x0100 / 0x0104` | 模型常驻（NPU RO） | `model->wgt_buf`（分形权重+Bias，`8,704 B`） | `0x000F_1234_2000` | `0x1234_2000` | `0x0000_000F` |
| **`EXT_BASE_1`** | `0x0108 / 0x010C` | 模型常驻（NPU RW） | `model->arena_buf`（全 L1 级联，`0 B` 跳过分配） | `0x0000_0000_0000` | `0x0000_0000` | `0x0000_0000` |
| **`EXT_BASE_2`** | `0x0110 / 0x0114` | 会话常驻（NPU RW） | `model->kv_buf`（MLP 无 KV，`0 B` 跳过分配） | `0x0000_0000_0000` | `0x0000_0000` | `0x0000_0000` |
| **`EXT_BASE_3`** | `0x0118 / 0x011C` | 每轮刷新（NPU RO） | `model->ctrl_slot_buf`（固定 `64 B` `npu_ctrl_slot_t`） | `0x000F_1234_6000` | `0x1234_6000` | `0x0000_000F` |
| **`EXT_BASE_4`** | `0x0120 / 0x0124` | 单帧绑定（NPU RO） | 调用方 `input_buf`（`X[16,64]`，`1,024 B`） | `0x000F_1234_8000` | `0x1234_8000` | `0x0000_000F` |
| **`EXT_BASE_5`** | `0x0128 / 0x012C` | 单帧绑定（NPU WO） | 调用方 `output_buf`（`Y[16,64]`，`1,024 B` + `64 B` 哨兵） | `0x000F_1234_A000` | `0x1234_A000` | `0x0000_000F` |
| **`EXT_BASE_6`** | `0x0130 / 0x0134` | 模型常驻（NPU RO） | `model->const_buf`（本模型无 LUT，`0 B`） | `0x0000_0000_0000` | `0x0000_0000` | `0x0000_0000` |
| **`EXT_BASE_7`** | `0x0138 / 0x013C` | 预留扩展槽 | Iter-1 固定置零 | `0x0000_0000_0000` | `0x0000_0000` | `0x0000_0000` |

---

## 第四章（专章三）：ARM PS–PL 非一致性 DMA Cache 显式维护、`udmabuf` 无环锁序与 `strict_cache=1` 毒化验证机制

### 4.1 子问题痛点与精确 I/O：为什么仿真全绿的代码一上 KV260 实板就会算错或触发 `SIGILL`？

- **硬件微架构根因（Zynq UltraScale+ MPSoC PS–PL 非一致性通路）**：
  在 PC / Mac 纯软件仿真中，CPU 写入 `cpu_vaddr` 与模拟器读取内存访问的是同一块一致的宿主机虚拟页；但在 Kria KV260 真实硅片上，4 核 ARM Cortex-A53（PS 端）拥有私有的 **32 KB L1 D-Cache 与共享 1 MB L2 Write-Back Cache**，而 PL 侧 NPU 的 `TMA` 128-bit AXI4 主端口接入的是高带宽 **`S_AXI_HP0_FPD`（High-Performance Non-Coherent Port）**——该端口直接连往 DDR 内存控制器，**完全绕过 ARM APU 的 SCU（Snoop Control Unit）硬件缓存侦听器**！由此产生三类致命的实板上板陷阱：
  1. **H2D 漏刷 `CLEAN`（NPU 读到 DDR 陈旧垃圾）**：CPU 向 `in_buf.cpu_vaddr` 或 `cmd_buf.cpu_vaddr` `memcpy` 数据后，最新字节仍滞留在 ARM Dirty Cache Line 中尚未回写物理 DRAM；NPU `TMA_LOAD_2D` 直读 DRAM 拿到的全是未初始化旧值（指令流漏刷直接引发 `ILLEGAL_INSN`，输入漏刷导致推理结果完全失真）。
  2. **D2H 漏刷 `INVALIDATE`（CPU 读到滞留脏缓存或投机预取旧行）**：NPU `TMA_STORE_2D` 将正确计算结果写回物理 DRAM，但 ARM L1/L2 Cache 中仍缓存着推理前写入的哨兵值（或推理期间 ARM 硬件预取器投机加载的旧缓存行）；推理结束后 CPU 读 `out_buf.cpu_vaddr` 直接命中旧 Cache，完全看不见 NPU 刚写回 DRAM 的新结果！
  3. **Cache Line 伪共享与 ARMv8 EL0 `DC IVAC` 特权指令崩溃**：若 DMA 缓冲未按 64B Cache Line 边界对齐，与相邻C堆变量共用同一条 64B 缓存行，执行 Invalidate 会顺带抹掉相邻变量的未落盘修改；更隐蔽的是，ARMv8-A 架构手册规定纯失效指令 **`DC IVAC` 仅限 EL1 内核态执行**，若工程师在用户态（EL0）内联汇编调用 `dc ivac`，程序上板瞬间就会被 CPU 硬件捕获抛出 **`SIGILL`（Illegal Instruction）** 崩溃退出！
- **子问题精确 I/O**：
  - **输入**：DMA 缓冲区描述符 `npu_dma_buf_t`、同步方向 `npu_cache_dir_t`（`NPU_CACHE_CLEAN = 0`、`NPU_CACHE_INVALIDATE = 1`、`NPU_CACHE_CLEAN_INVAL = 2`），以及多线程并发环境下的后端上下文。
  - **输出**：在 KV260 上保证 L1+L2 Cache 与物理 DRAM 严格方向一致且多线程零竞态死锁；在 Mac Verilator `SimBackend(strict_cache=1)` 下无需真实 ARM 硬件即可 **100% 前置拦截任何漏调 H2D `CLEAN` 或 D2H `INVALIDATE` 的代码缺陷**。

### 4.2 业界与友商主流方案对比

**表 4-1：异构 SoC（ARM + NPU/FPGA）DMA 缓存一致性三大实现流派对比**

| 技术流派 | 实现机制 | 优势 | 真实性能 / 稳定性代价与我方取舍 |
| :--- | :--- | :--- | :--- |
| **1. 全程非缓存映射**<br>（`O_SYNC` / `dma_alloc_coherent` Uncached） | 将 CMA 物理内存以 `Normal Non-Cacheable` 或 `Device` 页属性映射到用户态 | 免除显式 Clean/Invalidate，不会出现脏 Cache | **淘汰**：CPU 对非缓存内存无法走突发 Cache Line 读写与 SIMD 向量化，业务侧填充输入/后处理读取输出的吞吐暴跌 **`10x–20x`**，端到端延迟反被 CPU 读写拖垮 |
| **2. 硬件一致性端口侦听**<br>（ZynqMP `S_AXI_HPC0` + CCI-400） | PL AXI 挂接 CCI-400 侦听口，靠硬件 `AxCACHE=0xB / AxPROT` 广播侦听 APU L1/L2 | 理论上硬件自动维护一致性 | **淘汰**：CCI-400 侦听带宽受限且争抢 CPU L2 Tag 端口，Overlay 信号位宽/安全域配置极易踩坑；且面向低功耗 4T ASIC 时通常采用非一致性直连 NOC |
| **3. 可缓存 CMA + 显式定向刷洗**<br>（`udmabuf` 内核 DMA Sync + EL0 `DC CVAC/CIVAC`） | 用户态以 Write-Back Cached 满速读写；仅在 H2D 提交前 `CLEAN`、D2H 完成后 `INVALIDATE` | CPU 预处理/后处理享受 100% L1/L2 Cache 满带宽；按需定向刷洗开销极小 | **我方选中**：主力走 `udmabuf0` 内核态 `dma_sync_single_for_device/cpu`（覆盖全部缓存层级）；小缓冲/控制槽兼容 EL0 `DC CVAC / DC CIVAC + DSB SY` |

### 4.3 我方选型理由与三层严格无环锁序（`submit_lock → hw_lock → dma_lock`）

为把“可缓存 CMA + 显式定向刷洗”做到工业级零隐患，我方在 `sw/runtime/hal/` 中实施了三项配套机制：

1. **强制 64B 地址与长度双向上圆整（根治伪共享，赋予 EL0 `DC CIVAC` 绝对安全性）**：
   `npu_dma_validate_alloc` 对所有后端统一强制 `eff_align = max(align, 64)` 且 `alloc_size = (size_bytes + 63) & ~63`（例如申请 `13 B` 实际独占完整 `64 B` 缓存行，运行时在 ARM64 上经 `mrs ctr_el0` 读取 `DminLine` 确认 `4 << 4 = 64 B`）。因为每块 DMA 缓冲绝不与任何其他对象共享同一条 64B Cache Line，当启用 EL0 用户态汇编路径（Linux ARM64 默认 `SCTLR_EL1.UCI = 1` 放行 EL0 `DC CVAC` 与 `DC CIVAC`）时，用合法的 **`DC CIVAC`（Clean & Invalidate by VA to PoC）** 替代非法的 `DC IVAC` 既不会触发 `SIGILL`，也绝不会因误刷相邻变量而污染内存，最后配一条 `DSB SY` 全系统数据同步屏障确保刷洗落盘后才按响门铃。
2. **`udmabuf0` 有状态多文件 sysfs 序列的并发竞态防护**：
   `ikwzm,u-dma-buf` 内核模块通过 4 个独立的 sysfs 属性文件完成一次局部区间同步：先写 `sync_offset` → 再写 `sync_size` → 写 `sync_direction`（`1=TO_DEVICE`, `2=FROM_DEVICE`）→ 最后写 `sync_for_device` 或 `sync_for_cpu` 触发内核刷洗。这是一个**有状态的 4 步非原子序列**——若两个线程并发调用 `sync_cache` 而无锁保护，线程 B 的 `sync_offset` 会覆盖线程 A 尚未触发的偏移，导致刷错物理地址！因此 `uio_sync_cache` 全程持有 `ctx->base.dma_lock` 原子包裹这 4 次 `pwrite`。
3. **三层严格无环锁层级（彻底消除多线程与仿真同步回调死锁）**：
   全运行时共存在 3 把 `pthread_mutex_t`，其获取顺序在所有代码路径上严格锁定为单向有向无环图（DAG）：

   $$\text{npu\_runtime\_ctx.submit\_lock} \;\longrightarrow\; \text{npu\_hal\_ctx.hw\_lock} \;\longrightarrow\; \text{npu\_hal\_ctx.dma\_lock}$$

   - `npu_session_run` 先持 `submit_lock`，内部调用 `sync_cache` 时短持叶节点锁 `dma_lock` 并立即释放，随后调用 `submit_and_wait` 持 `hw_lock`；
   - `PVBackend` 在 `submit_and_wait` 中持 `hw_lock` 快照活跃 DMA 表时，向下短持 `dma_lock`（符合 `hw_lock → dma_lock`）；
   - **最关键的同线程重入防死锁证明**：`SimBackend` 在持 `hw_lock` 调用 `npu_sim_step_until_irq` 推进 Verilator 时钟期间，Verilator 会在**同一宿主机线程栈内同步回调** `sim_ddr_read_cb / sim_ddr_write_cb`。由于回调**仅获取叶节点锁 `dma_lock`（绝不反向触碰 `hw_lock` 或 `submit_lock`）**，且调用 `step_until_irq` 前绝不持有 `dma_lock`，在数学上证明同线程回调与跨线程并发 `alloc_dma / sync_cache` **100% 无环零死锁**。

### 4.4 锁序与 PS–PL 数据流图及 `strict_cache=1` 双重毒化（`0xA5` / `0xCD` / `0xCE`）前置验证原理

```mermaid
flowchart LR
    subgraph LOCK_DAG["三层严格无环锁层级 (DAG)"]
        L1["1. submit_lock<br/>npu_runtime_ctx 提交锁"] --> L2["2. hw_lock<br/>npu_hal_ctx 寄存器与步进锁"] --> L3["3. dma_lock<br/>CMA / sysfs / 仿真回调锁"]
    end

    subgraph CACHE_SIM["PS-PL 缓存通路与 strict_cache 毒化镜像"]
        CPU["Host CPU 缓存视图<br/>cpu_vaddr (D2H 预填 0xCD)"]
        DRAM["NPU 设备物理视图<br/>DRAM / dev_shadow (预填 0xA5)"]
        CPU -->|"H2D: NPU_CACHE_CLEAN"| DRAM
        DRAM -->|"D2H: NPU_CACHE_INVALIDATE"| CPU
    end
```

**图 4-1：三层无环互斥锁序与 PS–PL / `strict_cache=1` 双向 DMA 缓存同步机制**

图 4-1 所示的锁序不变量与双端缓存镜像映射关系如下：
- **三层无环锁序（`LOCK_DAG`）**：全局加锁方向严格单向锁定为 `submit_lock (npu_runtime_ctx) → hw_lock (MMIO 下发与 Verilator 时钟步进) → dma_lock (CMA 池分配、udmabuf0 4 文件 sysfs 同步与 Sim DDR 读写回调)`，彻底消除多线程并发与同线程仿真重入死锁。
- **H2D 刷洗通路（`NPU_CACHE_CLEAN`）**：KV260 实板通过 `udmabuf0` `sync_for_device`（或 EL0 `dc cvac + dsb sy`）将 ARM Cortex-A53 L1/L2 Write-Back 脏行回写至物理 DDR4；`SimBackend(strict_cache=1)` 则执行 `memcpy(dev_shadow, cpu_vaddr)`，覆盖 `alloc_dma` 期预填的 `0xA5` 毒化初值。
- **D2H 失效通路（`NPU_CACHE_INVALIDATE`）**：NPU 经非一致性 `S_AXI_HP0` 写完物理 DDR4 后，KV260 实板通过 `sync_for_cpu`（或 EL0 `dc civac + dsb sy`）作废 ARM 滞留旧缓存行；`SimBackend(strict_cache=1)` 则执行 `memcpy(cpu_vaddr, dev_shadow)`，替换掉推理前预填的 `0xCD / 0xCE` 脏缓存哨兵。

为避免“直到把代码烧进 KV260 才发现某处漏写了 `sync_cache`”，`SimBackend` 设计了 **`strict_cache=1` 影子内存双向毒化捕获机制**（通过 `dev_path="phys_k0=8,strict_cache=1"` 开启，已在 `UT-RT-05` 与 `4.4` `TC-CPUSW-DRV-04` 常态化使能）：

**表 4-2：`SimBackend(strict_cache=1)` 双向毒化镜像对两类 Cache 一致性缺陷的 100% 确定性拦截原理**

| 注入的软件缺陷场景 | `cpu_vaddr`（CPU 缓存视图）状态 | `dev_shadow`（Verilator AXI 回调读写视图）状态 | Verilator RTL 仿真可观测结果（无板即刻抓获） |
| :--- | :--- | :--- | :--- |
| **缺陷 A1：指令流 `cmd_buf` 漏调 H2D `NPU_CACHE_CLEAN`** | 已 `memcpy` 合法 64-bit 指令机器码 | 仍保持 `alloc_dma` 初始化毒化字节 **`0xA5A5_A5A5_A5A5_A5A5`** | RTL 取指读到 `0xA5...`（`CLASS=0xA` 非法类），当场拉起 **`ILLEGAL_INSN (0x02)`** 并返回 `NPU_ERR_HW_FAULT(-4)` |
| **缺陷 A2：输入张量 `in_buf` 漏调 H2D `NPU_CACHE_CLEAN`** | 已写入真实量化输入（如 `0x11` 或测试集输入） | 仍保持全缓冲 **`0xA5`**（`-91` INT8）未同步毒化值 | RTL `TMA_LOAD_2D` 全程拿 `0xA5` 参与 `MXU` 计算，输出结果与 Golden 100% 失配（补上 `CLEAN` 后立刻 0-ULP 通过） |
| **缺陷 B：输出张量 `out_buf` 漏调 D2H `NPU_CACHE_INVALIDATE`** | 推理前预填脏缓存哨兵字节 **`0xCD`**（`UT-RT-05`）或 **`0xCE`**（`TC-CPUSW-DRV-04`） | RTL `TMA_STORE_2D` 已将正确的 0-ULP 推理结果写进 `dev_shadow` | 推理完成后 CPU 读取 `out_buf.cpu_vaddr`，读出的仍是 **100% 陈旧脏字节 `0xCD / 0xCE`**！调用 `INVALIDATE`（或走 `npu_session_run` 自动同步）后立即恢复 0-ULP 匹配 |

#### KV260 实板局部区间刷洗小算例（`uio_sync_cache` 双路径精确参数推导）

设 KV260 `/sys/class/u-dma-buf/udmabuf0/phys_addr` 为 `0x0000_7000_0000`（`64 MiB`），业务调用 `alloc_dma(hctx, 13, 16, &buf)` 申请尾块张量：
1. **分配阶段**：`eff_align = max(16, 64) = 64 B`，`alloc_size = (13 + 63) & ~63 = 64 B`；设 First-Fit 命中池内偏移 `rel_off = 4096`，则返回 `dma_paddr = 0x0000_7000_1000`、`size_bytes = 64`。
2. **H2D / D2H 同步阶段**：
   - **默认内核态路径**：获取 `dma_lock` → `pwrite(sync_offset_fd, "4096", 4, 0)` → `pwrite(sync_size_fd, "64", 2, 0)` → H2D 写 `sync_direction="1"` + `sync_for_device="1"`（D2H 写 `sync_direction="2"` + `sync_for_cpu="1"`）→ 释放 `dma_lock`。
   - **EL0 汇编快速路径**（`open()` 读取 `CTR_EL0` bit `[19:16] = 4` 算得 `dcache_line_bytes = 4 << 4 = 64 B`）：对区间 `[cpu_vaddr, cpu_vaddr + 64)` 按 `64 B` 步长执行 1 次 `dc cvac`（H2D）或 `dc civac`（D2H），紧跟 `dsb sy`，耗时 `< 100 ns`。

---

## 第五章（专章四）：门铃提交、中断/轮询等待、6 类硬件异常精确归因、`CSU_SOFT_RESET` 排空恢复与 `< 5 us` `seq_pos` 动态控制槽热路径

### 5.1 子问题痛点与精确 I/O：弱内存序乱序、UIO 丢中断竞态、软复位 AXI 挂死与 Decode 延迟墙

- **四大底层硬件交互痛点**：
  1. **ARM64 弱内存序与 UIO 中断使能竞态**：ARMv8 允许普通内存写与 `Device-nGnRnE` MMIO 写之间发生重排；若不加全系统屏障就写 `DOORBELL`，NPU 启动取指时前序 `EXT_BASE` 或 Cache Clean 可能尚未全局可见。同时，小尺寸算子在 100 MHz / 1 GHz NPU 上仅需几微秒即执行完毕拉高 `irq_out`——若用户态在写完 `DOORBELL` **之后**才调用 `write(uio_fd, &1, 4)` 开启 GIC 中断掩码，极易发生中断漏采死等超时！
  2. **上层双清 `RW1C` 丢中断隐患**：`CSU_IRQ_STATUS` 是写 `1` 清零寄存器；若底层等待函数与上层调度器各自读清一次，或无脑写 `0xFFFFFFFF` 清灯，会把刚到达的下一事件直接抹除。
  3. **带病软复位引发 SoC AXI 总线死锁与中断永久静音**：当 NPU 因 `ILLEGAL_INSN` 或看门狗超时停机时，`TMA` 可能仍有未收齐 `RVALID/BVALID` 的在途 AXI4 突发事务。若软复位直接硬切 AXI 接口而不等待在途事务排空（Drain），ZynqMP PS 侧 `S_AXI_HP0` 从端口将因协议违例永久锁死（触发系统级 `SError` 只能断电重启）！此外，硬件 `GLOBAL_RST (bit 31)` 会将 `CSU_IRQ_ENABLE` 复位清零为 `0x0`，若驱动复位后忘记重新写回 `0x7F`，下一笔合法推理将永远等不到中断！
  4. **LLM Decode 逐 Token 动态 `seq_pos` 延迟墙**：无核内 SU 架构下，LLM Decode 每生成一个新 Token 都要递增 `seq_pos`（用于 `KV-Cache` 追加偏移与注意力掩码边界）。若每步由 Host CPU 重编译或重刷整段指令流，单步软件开销将超过 `100 us`，严重吞噬端侧 Token/s 吞吐。
- **子问题精确 I/O**：
  - **输入**：`npu_job_desc_t`、`seq_pos` 与底层 `csu_mmio_ops_t` 6 回调适配表。
  - **输出**：精确保序的 MMIO 写入序列、`< 5 us` 的 Host `seq_pos` 更新耗时、无竞态的中断/轮询唤醒、6 类硬件异常到 `(npu_status_t, irq_status, fault_pc)` 的精确归因，以及故障后 100% 自愈可立即续跑合法 `.npub` 的健康硬件态。

### 5.2 业界与友商主流方案对比

**表 5-1：任务提交同步、硬件异常恢复与动态标量传参技术方案对比**

| 子维度 | 备选方案 A（粗糙原型常见做法） | 我方工业级方案 B（`csu_mmio_helper.c` + `npu_runtime.c`） | 定量收益与可靠性差距 |
| :--- | :--- | :--- | :--- |
| **任务完成同步** | 用户态 `while(1)` 死循环轮询 `CSU_IRQ_STATUS` | **门铃前预武装 `uio_arm_irq` + `CLOCK_MONOTONIC` 剩余截止时间 `EINTR` 安全 `poll(POLLIN)`**（仿真走 `step_until_irq`） | KV260 等待期 ARM CPU 占用率降至 **`~0%`**（唤醒延迟 `~12 us`），且被 Linux 信号打断后绝不误报超时或重置计时 |
| **硬件故障恢复** | 报错退出进程，要求用户手动重载 FPGA Bitstream 或重启开发板 | **锁存快照 → 单一 RW1C → 写 `CSU_SOFT_RESET` → 轮询 `RESET_DRAIN` 至 `IDLE` → 自动重配 `CSU_IRQ_ENABLE=0x7F`** | 进程内毫秒级无损自愈（已在 Verilator `K0=8/2` 实测全部故障后立即续跑 MLP **0-ULP 恢复成功**，0 AXI 协议违例） |
| **动态 `seq_pos` 传参** | 运行时在 Host 侧搜索替换机器码中的 `MOVI` 立即数并重刷整段 `cmd_buf` | **固定 64B `EXT_BASE_3` 控制槽（`npu_ctrl_slot_t`）单缓存行写入 + 核内 ISA 合规 3 步加载入 `S_k`** | 指令流 100% 保持只读；Host 侧每次仅刷 1 条 64B Cache Line，实测单步平均注入与提交开销 **`< 5.0 us`** |

### 5.3 我方选型理由与关键软硬件握手不变量

1. **铁打不动的门铃前 4 步序（杜绝乱序与丢中断）**：① 写满 `EXT_BASE[0..7]` 与 `CMD_BASE/LEN` → ② 防御性读清历史残余 `CSU_IRQ_STATUS`、写 `CSU_IRQ_ENABLE = 0x7F`，并**在按门铃前**调用 `arm_irq`（向 `/dev/uio0` 写 `1` 解除 GIC 屏蔽）→ ③ 执行 `write_barrier()`（ARM64 `dsb sy`，x86/Sim `seq_cst`）→ ④ 写 `CSU_CORE_DOORBELL[0] = 1`。
2. **先快照、后单一所有权 `RW1C`、最后按需软复位**：中断唤醒后，必须在软复位之前先读取 `CSU_IRQ_STATUS`、`CSU_CORE_STATUS`（提取低 30 位 `fault_pc`）、`CSU_CORE_COMP_CODE` 以及 64-bit `CSU_PERF_CYCLE` 和 5 个 `CSU_PERF_PIPE_BUSY0..4`；接着仅把**刚才读出的锁存位 `irq_st` 原值写回 `CSU_IRQ_STATUS`**（绝不盲写全 `1`），确保 `RW1C` 全局唯一所有权。
3. **软复位 `RESET_DRAIN` 握手契约（对齐 RTL `P0-5`）**：写 `CSU_SOFT_RESET = 0x8000_0000` 后，RTL 若仍有在途 AXI 事务会进入 `RESET_DRAIN` 状态，此时 `CSU_CORE_STATUS[31:30]` 对外映射为 `RUN (2'b01)` 而非 `IDLE (2'b00)`；驱动每隔 `10 us`（Sim 推进 `10 cycles`）轮询直至 `STATE == IDLE(0)`，确认在途 AXI Burst 100% 排空后，清除残余中断位并**强制重写 `CSU_IRQ_ENABLE = 0x7F`**。
4. **`< 5 us` `EXT_BASE_3` 动态控制槽软硬闭环**：`npu_ctrl_slot_t` 严格定义为 64B（`seq_pos[4B] + max_seq_len[4B] + kv_page_tbl_paddr[8B] + reserved[48B]`）。Host 更新 `slot->seq_pos` 并刷洗单条 64B Cache Line 后，NPU 核内指令流无需任何特殊后门，直接按冻结 ISA v1.0 标准 3 步读取：`TMA_LOAD_2D(EXT_BASE_3 → L1_ctrl)` → `SET/WAIT_EVENT(Pipe 0 → Pipe 4)` → `VEC_ADD(DST=S_k, SRC0=S0, SRC1=L1_ctrl, len=1)` 即可在微秒级把动态 `seq_pos` 装入标量寄存器文件 `S4..S255`。

### 5.4 完整提交恢复时序图、`Global CSU` 寄存器表与一次完整 `.npub` 推理寄存器读写手算走查

```mermaid
sequenceDiagram
    participant APP as "客户进程 / npu_session_run"
    participant HAL as "csu_mmio_helper + Backend"
    participant CSU as "Global CSU & NPU Core (RTL / KV260)"

    APP->>HAL: "1. 写 ctrl_slot.seq_pos + sync_cache(ctrl_slot & in_buf, CLEAN)"
    APP->>HAL: "2. submit_and_wait(job, &res) [持 submit_lock -> hw_lock]"
    HAL->>CSU: "3. MMIO 写 EXT_BASE0..7_LO/HI (0x0100..0x013C) & CMD_BASE/LEN (0x0040..0x0048)"
    HAL->>CSU: "4. 清残灯 + 写 CSU_IRQ_ENABLE=0x7F (0x0014) + uio_arm_irq(write 1)"
    HAL->>HAL: "5. 硬件全系统写屏障 write_barrier (ARM64: dsb sy)"
    HAL->>CSU: "6. MMIO 写 CORE0_DOORBELL = 1 (0x004C)"
    CSU-->>CSU: "门铃清零 EVT/Loop/PERF -> 异步 5 管道执行"
    CSU-->>HAL: "7. 拉高 irq_out (ALL_DONE=0x01 或 FAULT=0x02..0x40)"
    HAL->>CSU: "8. 快照 IRQ_STATUS / CORE_STATUS(fault_pc) / COMP_CODE / PERF_CYCLE / PIPE_BUSY0..4"
    HAL->>CSU: "9. 单一所有权 RW1C: 写 CSU_IRQ_STATUS = irq_st (0x0010)"
    alt "存在 FAULT 位 (bits[6:1] != 0) 或 wait_irq 超时"
        HAL->>CSU: "10a. 写 CSU_SOFT_RESET=0x80000000 -> 轮询 STATE==IDLE(排空 AXI) -> 重写 IRQ_ENABLE=0x7F"
        HAL-->>APP: "返回 NPU_ERR_HW_FAULT(-4) 或 NPU_ERR_TIMEOUT(-5) + 精确 fault_pc"
    else "正常完成 (ALL_DONE == 1)"
        HAL-->>APP: "10b. 返回 NPU_OK(0) + 完整 PMU 周期账本"
        APP->>HAL: "11. sync_cache(out_buf, INVALIDATE) [释放 submit_lock]"
    end
```

**图 5-1：`npu_session_run` 门铃提交、中断回收与故障自动软复位时序图**

图 5-1 关键握手阶段与硬件保序边界说明如下：
- **门铃前四步严格保序（步骤 1–6）**：① 更新 `EXT_BASE_3` 64B `seq_pos` 控制槽并对 `ctrl_slot / in_buf` 执行 H2D `CLEAN`；② 持 `submit_lock → hw_lock` 下发 `EXT_BASE0..7_LO/HI` 与 `CMD_BASE/LEN`；③ 清残余状态、写 `CSU_IRQ_ENABLE = 0x7F` 并提前调用 `uio_arm_irq` 解除 GIC SPI 89 屏蔽；④ 执行 `dsb sy` 全系统写屏障后写 `CORE0_DOORBELL = 1` 点火。
- **单一所有权快照与清灯（步骤 7–9）**：收到硬件 `irq_out` 后，先在软复位前一次性锁存 `IRQ_STATUS`、`CORE_STATUS (fault_pc)`、`COMP_CODE` 及 64-bit `PERF_CYCLE / PIPE_BUSY0..4`，再将原锁存值 `irq_st` 写回 `CSU_IRQ_STATUS` 完成全局唯一 `RW1C` 清灯。
- **双分支确定性收口（步骤 10a / 10b–11）**：若命中任一故障位 `bits[6:1]` 或宿主等待超时，自动写 `CSU_SOFT_RESET = 0x8000_0000`、轮询 `STATE == IDLE` 确认在途 AXI 突发排空并重配 `IRQ_ENABLE = 0x7F`；若 `ALL_DONE == 1` 正常退休，则对 `out_buf` 执行 D2H `INVALIDATE` 后向业务进程返回 `NPU_OK`。

`csu_mmio_helper.c` 中确保上述时序零竞态的核心控制骨架如下（10 行概念伪码）：

```text
write_ext_bases_and_cmd_lo_hi(ops, priv, job)          // 0x0100..0x013C & 0x0040..0x0048 (48b 拆 LO/HI)
clear_stale_irq_and_write(CSU_IRQ_ENABLE, 0x7F)        // 门铃前开启全部 7 类中断位
if (ops->arm_irq) ops->arm_irq(priv)                   // UIO: write(uio_fd, &1, 4) 预开 GIC SPI 89
ops->write_barrier(priv); mmio_w32(CORE0_DOORBELL, 1u) // ARM64 dsb sy 屏障后按响门铃点火
wait_rc = ops->wait_irq(priv, eff_timeout_ms)          // UIO: 单调时钟 EINTR 安全 poll; Sim: step_until_irq
irq_st  = snapshot_status_pc_comp_and_pmu(out_res)     // 软复位前一次性锁存 fault_pc 与 5 管道 PMU
if (irq_st != 0) mmio_w32(CSU_IRQ_STATUS, irq_st)      // 唯一所有权精确 RW1C 清灯
if (wait_rc == NPU_ERR_TIMEOUT || (irq_st & 0x7Eu) != 0u) {
    csu_helper_soft_reset(ops, priv, job->core_mask)   // 写 0x80000000 -> 等 AXI 排空回 IDLE -> 重配 0x7F
    return (wait_rc == NPU_ERR_TIMEOUT || irq_st == 0x40u) ? NPU_ERR_TIMEOUT : NPU_ERR_HW_FAULT
}
```

**表 5-2：`Global CSU` 全量 MMIO 寄存器与 `3.3` 驱动访问语义速查表（派生自 `npu_isa_v1.h`，基址 `0xA000_0000`）**

| 寄存器符号宏 | 字节偏移 | 属性 | 复位/期望值 | 位域定义与 `3.3` 驱动精确读写时机 |
| :--- | :---: | :---: | :--- | :--- |
| `CSU_ISA_VER` | `0x0000` | RO | `0x0101_0000` | `[31:24]=FAM(1), [23:16]=MAJ(1), [15:8]=MIN(0)`；`open()` 读取并校验 `.npub` `isa_major` |
| `CSU_CAP_MASK_LO / HI` | `0x0004 / 0x0008` | RO | `0x1 / 0x0` | 拼合为 64-bit `cap_mask`（Iter-1 `bit0 = INT8`）；`npu_model_load` 校验超集包含关系 |
| `CSU_SKU_GEOM` | `0x000C` | RO | `0x1040_0448` | `[31:28]=Cores(1)`, `[27:20]*64=L1_KB(256)`, `[19:12]*256=L2_KB(0)`, `[11:0]=MXU(0x448)`（跨 `PHYS_K0` 恒定） |
| `CSU_IRQ_STATUS` | `0x0010` | RW1C | `0x0000_0000` | `b0=ALL_DONE, b1=ILLEGAL_INSN, b2=L1_OOB, b3=AXI_BUS_ERR, b4=EVENT_OVF, b5=LOOP_STACK_ERR, b6=WDT_TIMEOUT` |
| `CSU_IRQ_ENABLE` | `0x0014` | RW | `0x0000_0000` | `open()`、每次门铃前及每次 `CSU_SOFT_RESET` 后强制写 `0x7F`（`NPU_IRQ_ALL_EN_MASK`） |
| `CSU_SOFT_RESET` | `0x0018` | WO | — | `bit31=GLOBAL_RST (0x8000_0000)`, `bits[3:0]=CORE_RST_MASK`；写后轮询 `CORE0_STATUS` 回 `IDLE` |
| `CSU_CORE_HALT_MASK` | `0x001C` | RO | `0x0000_0000` | 各核 `HALT` 状态掩码（诊断只读） |
| `CORE0_CMD_BASE_LO / HI` | `0x0040 / 0x0044` | RW | `0x0` | Core 0 指令流 48-bit 物理基址（必须 64B 对齐，`HI` 取 `[47:32]`） |
| `CORE0_CMD_LEN` | `0x0048` | RW | `0x0` | 指令流总字节数（`8 × 指令条数`，必须 `> 0` 且 8B 整数倍） |
| `CORE0_DOORBELL` | `0x004C` | WO | — | 写 `1` 点火启动 Core 0（写前必须完成 `arm_irq` 与 `dsb sy`） |
| `CORE0_STATUS` | `0x0050` | RO | `0x0` | `[31:30]=STATE`（`0:IDLE, 1:RUN/RESET_DRAIN, 2:HALT, 3:FAULT`），`[29:0]=CUR_PC`（指令索引，即 `fault_pc`） |
| `CORE0_COMP_CODE` | `0x0054` | RO | `0x0` | `[15:0]` 锁存末条退休 `HALT` 指令携带的 16-bit 完成状态码 |
| `CSU_EXT_BASE0..7_LO/HI` | `0x0100..0x013C` | RW | `0x0` | 8 组 × 8B（`LO` 在 `+0`，`HI` 在 `+4`）48-bit 外部 DDR 重定位基址表 |
| `CSU_PERF_CYCLE_LO / HI` | `0x0180 / 0x0184` | RO | `0x0` | 64-bit 端到端活跃总拍数（门铃自动清零，`RUN` 累加，`HALT / FAULT` 硬件冻结） |
| `CSU_PERF_PIPE_BUSY0..4` | `0x0188..0x0198` | RO | `0x0` | 5 管道净活跃执行拍数：`0=TMA_LD, 1=TMA_ST, 2=MXU, 3=PPU, 4=VEC`（不含 `WAIT_EVENT` 停顿） |

#### 端到端手算走查：一次完整 2-Layer MLP `.npub` 推理（正常完成 + 异常软复位分支）逐阶段内存实例与寄存器状态追踪

继续沿用第三章表 3-3 的真实模型实例 `mlp2_16x64x64_res.npub`（两层矩阵乘维度均为 `(M, K, N) = (16, 64, 64)`，共 52 条 64-bit 指令即 `cmd_len_bytes = 416 B = 0x1A0`，分配于 `> 4 GiB` 高位物理基址 `0x000F_1234_0000` 起），设业务线程调用 `npu_session_run(model, &in_buf, &out_buf, /*seq_pos=*/7, &res)`。按子模块流转顺序，各阶段产出的真实 C 结构体内存实例与 MMIO 序列如下：

1. **阶段 0（`npub_loader.c` → `npu_model_load` 输出内存实例）**：
   - 解析并双 CRC-32 验真后的 `npub_header_t` 实例：`{magic="NPUB", isa_major=1, isa_minor=0, req_cap_mask=0x1, cmd_offset=128, cmd_size=416, wgt_offset=576, wgt_size=8704, const_offset=9280, const_size=0, arena_size=0, kv_size=0}`；
   - 常驻分配并完成加载期 `NPU_CACHE_CLEAN` 后的 `npu_model_t` 实例：`{has_cmd=true, cmd_buf={dma_paddr=0x000F_1234_0000, size_bytes=448}, has_wgt=true, wgt_buf={dma_paddr=0x000F_1234_2000, size_bytes=8704}, has_arena=false, has_kv=false, has_ctrl_slot=true, ctrl_slot_buf={dma_paddr=0x000F_1234_6000, size_bytes=64}, has_const=false}`。
2. **阶段 A（`npu_runtime.c` Host 控制槽更新、Cache 准备与 `npu_job_desc_t` 组装，`t = 0.0 ~ 1.4 us`）**：
   - 加锁 `submit_lock`；向 `model->ctrl_slot_buf.cpu_vaddr`（物理地址 `0x000F_1234_6000`）写入 64B `npu_ctrl_slot_t` 实例：`{seq_pos=7, max_seq_len=0, kv_page_tbl_paddr=0x0, reserved={0}}`（前 16 字节十六进制为 `07 00 00 00  00 00 00 00  00 00 00 00 00 00 00 00`）；
   - 依次执行 `sync_cache(ctrl_slot_buf, NPU_CACHE_CLEAN)`（刷 1 条 64B Cache Line）与 `sync_cache(in_buf, NPU_CACHE_CLEAN)`（刷 `1,024 B = 16` 条 Cache Line）；
   - 组装下发给 `NpuHal` 的 `npu_job_desc_t` 实例：`{core_mask=0x1, cmd_paddr=0x000F_1234_0000, cmd_len_bytes=416, ext_base={0x000F_1234_2000, 0, 0, 0x000F_1234_6000, 0x000F_1234_8000, 0x000F_1234_A000, 0, 0}, timeout_ms=5000}`。
3. **阶段 B（`csu_mmio_helper.c` MMIO 序列下发与门铃点火，`t = 1.4 ~ 3.2 us`）**：
   - 加锁 `hw_lock`；向 `0x0100..0x013C` 连续写入 16 个 32-bit 字（如 `MMIO[0x0100]=0x12342000, MMIO[0x0104]=0x0000000F` ... `MMIO[0x0128]=0x1234A000, MMIO[0x012C]=0x0000000F`，未用槽 `1/2/6/7` 写 `0`）；
   - 向 Core 0 命令寄存器写入：`MMIO[0x0040] = 0x12340000`（`CMD_BASE_LO`）、`MMIO[0x0044] = 0x0000000F`（`CMD_BASE_HI`）、`MMIO[0x0048] = 0x000001A0`（`CMD_LEN = 416 B`）；
   - 读 `MMIO[0x0010]` 得 `0x0`（无残灯）→ 写 `MMIO[0x0014] = 0x0000007F`（全开 7 类中断）→ `write(uio_fd, &1, 4)` 预开 GIC SPI 89 → 执行 ARM64 **`dsb sy`** → 写 `MMIO[0x004C] = 0x00000001` 按响门铃！
4. **阶段 C1（正常完成唤醒与 `PHYS_K0=8 vs 2` `npu_job_result_t` 实测实例及 SSOT 周期/带宽溯源）**：
   - 硬件执行完第 51 号指令 `HALT(notify_host=1, code=0)` 拉高 `irq_out`，`poll(/dev/uio0)` 唤醒并 `read` 消费中断计数；
   - 溯源 `arch/configs/npu_sku_params.jsonc` 物理规格（只读几何寄存器 `CSU_SKU_GEOM = 0x1040_0448` 编码 `[31:28]=num_cores(1)`、`[27:20]=l1_kb/64(4)`、`[19:12]=l2_kb/256(0)`、`[11:8]=M0/4(4)`、`[7:4]=N0/4(4)`、`[3:0]=K0(8)`）：`GEN1_4T` 配备 `axi_data_bits = 256`（单拍 `32 B/cyc`）与 `phys_k0 = 8`（折叠比 $F_K = K_0/\text{phys\_k0} = 1$），而 `KV260_ITER1_K2` 配备 `axi_data_bits = 128`（单拍 `16 B/cyc`）与 `phys_k0 = 2`（折叠比 $F_K = 8/2 = 4$）。本模型两层 `(16, 64, 64)` 经片上 `L1[0x1000]` 级联省去中间激活 `2,048 B` DDR 往返后，总计读取 `1,024 B (X) + 8,704 B (W1,B1,W2,B2) + 1,024 B (X_res) = 10,752 B`（对应 `GEN1_4T` `336` 拍 256b 数据节拍 vs `KV260` `672` 拍 128b 节拍），写出 `1,024 B (Y)`（`32` 拍 vs `64` 拍）；
   - 驱动一次性读出快照寄存器，产出最终 `npu_job_result_t` 内存实例：
     - 在 **`SimBackend(PHYS_K0=8)`** 上：`res = {total_cycles=612, pipe_busy={152, 68, 128, 134, 0}, comp_code=0x0000, irq_status=0x01, fault_pc=51}`；
     - 在 **`SimBackend(PHYS_K0=2)` / KV260 实板** 上：`res = {total_cycles=1496, pipe_busy={152, 68, 512, 134, 0}, comp_code=0x0000, irq_status=0x01, fault_pc=51}`——其中两层共 `2 × (1×8×4) = 64` 个 `16×8×16` 微块的 `pipe_busy[2]`（`MXU` 阵列活跃拍）随 $F_K = 4$ 从 $64 \times 2 = 128$ 线性扩展至 $64 \times 8 = 512$ 拍（叠加单口 128-bit AXI 带宽折半使总周期从 `612` 增至 `1,496` 拍），而 **`out_buf` 1,024 字节输出张量与 `PHYS_K0=8` 及 `PVBackend` 100% 逐字节（0-ULP）相等**；
   - 驱动写 `MMIO[0x0010] = 0x00000001` 完成唯一 RW1C 清灯 → 释放 `hw_lock` → 执行 `sync_cache(out_buf, NPU_CACHE_INVALIDATE)`（刷 `1,024 + 64 = 1,088 B`）→ 释放 `submit_lock` 返回 `NPU_OK(0)`。
5. **阶段 C2（对照故障分支：若第 12 条指令被注入非法 Opcode）**：
   - Core Frontend 在 `PC = 12` 捕获译码错误并立即拉高 `irq_out`；
   - 驱动读出 `MMIO[0x0010] = 0x00000002`（`ILLEGAL_INSN`）、`MMIO[0x0050] = 0xC000_000C`（`STATE=FAULT(3)`），产出异常诊断实例 `res = {total_cycles=15, pipe_busy={12, 0, 0, 0, 0}, comp_code=0x0000, irq_status=0x02, fault_pc=12}`；
   - 写 `MMIO[0x0010] = 0x00000002` 清灯 → 自动调用 `csu_helper_soft_reset`：写 `MMIO[0x0018] = 0x8000_0000`（`GLOBAL_RST`）→ 轮询 `MMIO[0x0050]` 观察 `[31:30]` 由 `2'b01`（`RESET_DRAIN` 排空在途 AXI 取指突发）变为 `2'b00`（`IDLE`）→ **重写 `MMIO[0x0014] = 0x0000007F`** 恢复中断使能 → 向上层返回 `NPU_ERR_HW_FAULT(-4)`。此时客户进程无需重启，下一行代码再次调用 `npu_session_run` 跑合法 `mlp2_16x64x64_res.npub` 立即返回 `NPU_OK` 且结果 0-ULP 正确！

---

## 第六章：白盒自测与全栈三端 Bit-Exact 交叉验收矩阵

`sw/runtime/` 的代码质量由两层独立验证共同锁死：第一层是 `3.3` 目录内的纯 C/C++ 白盒单测套件 `make -C sw/runtime test`（不依赖 RTL 编译环境即可秒级跑完 9 大组边界与错误注入单测及 CLI 自检）；第二层是与 `4.1` Verilator RTL、`4.4` 端到端系统 QA 及 `2.3` KV260 实板联动的全栈交叉验收。

**表 6-1：`3.3` 模块级白盒单测矩阵（`sw/runtime/tests/test_runtime_unit.cpp` + `Makefile test`）**

| 用例编号 | 被测子模块 | 核心覆盖场景与负面边界注入 | 硬断言门禁 |
| :--- | :--- | :--- | :--- |
| **`UT-RT-01`** | `npu_crc32.c` | 空串、标准向量 `"123456789"`（`0xCBF43926`），以及与 Python `pack_npub` 真实生成 `.npub` 的双 CRC-32 交叉校验 | 100% 逐比特一致 |
| **`UT-RT-02`** | `npub_loader.c` | 空指针、`<128B` 截断、载荷截断重算 CRC、坏魔数、篡改 Header/Payload 1 bit、未 64B 对齐、`uint64` `off+sz` 溢出回绕、非 8B 指令长、`isa_major` 与 `W4A8` 能力失配 | 100% 精确返回 `INVALID_ARG(-1)` 或 `CAP_MISMATCH(-3)`，零崩溃 |
| **`UT-RT-03`** | `csu_mmio_helper.c` | `> 4 GiB` 48-bit 高位物理地址（`0x0001_2345_6780`）LO/HI 拆分、门铃前 `arm_irq + write_barrier` 保序、越过 `2^48` 拒收、单一 `RW1C` 写回审计 | 寄存器序列与位域 100% 精确 |
| **`UT-RT-04`** | `csu_mmio_helper.c` | 全 6 类硬件故障位（`b1..b6`）、宿主超时、越界 4KB 保护页 `AXI_DECERR` 注入；验证 `RESET_DRAIN -> IDLE` 轮询与 `CSU_IRQ_ENABLE=0x7F` 自动重配后立即恢复正常任务 | `b1..b5 -> -4`，`b6/超时 -> -5`；恢复任务 `NPU_OK` |
| **`UT-RT-05`** | `sim_backend.cpp` | `strict_cache=1` 全路径：漏刷 `cmd_buf` `CLEAN` 触发 `ILLEGAL_INSN`、漏刷 `in_buf` `CLEAN` 读到 `0xA5`、漏刷 `out_buf` `INVALIDATE` 滞留脏哨兵 `0xCD`、`npu_session_run` 自动同步通过 | 100% 抓获两类漏刷 Cache 缺陷 |
| **`UT-RT-06`** | `npu_runtime.c` | `npu_kv_bind_table` 外部 KV 池换绑与防误释放；连续 100 步递增 `seq_pos = 0..99` 注入 `EXT_BASE_3` 64B 槽并实测单步平均宿主延迟 | `seq_pos` 全程精确且平均耗时 **`< 5.0 us`** |
| **`UT-RT-07`** | `pv_backend.c` & 多态虚表 | 三套 `npu_hal_ops_t` 8 槽完整性；`PVBackend` 真实子进程 `<II` 管道 IPC + 共享 `mmap` 与 `SimBackend(K0=8/2)` 同进程对拍及软复位恢复 | 双端输出与故障码 100% 一致，零僵尸进程 |
| **`UT-RT-08`** | `linux_uio_backend.c` | 可移植 `npu_cma_pool_t` First-Fit 分配器（48-bit 基址对齐跳跃、空洞碎片复用、满池 `NO_MEM`、重复释放防呆）及非 Linux 宿主安全桩 | 零重叠、零越界、OOM 精确返回 `-2` |
| **`UT-RT-09`** | 全生命周期内存安全 | `npu_model_load` 中途第 `k` 段故意注入 `alloc_dma / sync_cache` 失败验证逆序全回滚；全公开 API 传入 `NULL` 与非法枚举防崩溃压测 | 0 内存/DMA 句柄泄漏，析构传 `NULL` 安全空返回 |
| **`CLI-SMOKE`** | `npu_mlp_smoke.cpp` | `Makefile test` 实跑 `--help`、`--probe-only` 与 `--backend pv --npub ... --expected ...` 含 `+64B` `0xDE` 尾部写穿哨兵校验 | 进程退出码 `0`，100% Bit-Exact |

**表 6-2：跨团队全栈端到端与实板联合验收矩阵（联动 `4.1` / `4.4` / `2.3`）**

| 联合验收项 | 执行入口脚本 / 测试程序 | 覆盖的真实软硬件链路 | 准出硬门禁 |
| :--- | :--- | :--- | :--- |
| **四方全链路磁盘 `.onnx` → C Runtime → RTL 对拍** | `verif/e2e/test_e2e_wp17a.py` & `test_wp15b_runtime_integration.py` | 磁盘 `.onnx` → `npuc compile` CLI → `.npub` → Host C `libnpu_runtime_mac.a` → 同进程驱动 `PVBackend` 与 Verilator `SimBackend(K0=8 & K0=2)` | `PV == Sim(K0=8) == Sim(K0=2) == Compiler Ref` **0-ULP 逐字节一致** |
| **48-bit `>4GB`、5 类 RTL 异常自愈、多模型零串扰与脏 Cache 负向自检** | `verif/e2e/test_drv_robustness.py`（驱动 `test_drv_robustness_sim.cpp`） | 基址直达 `0x00AB_CD00_0000`；5 类真实 RTL 故障触发 `CSU_SOFT_RESET` 后续跑 `.npub`；3 模型 6 轮无复位交替推理；`strict_cache=1` `0xA5 / 0xCE` 反向自检 | `PVBackend` 与 `SimBackend(K0=8 & K0=2)` 全部 **100% PASS，0 AXI 违例** |
| **Kria KV260 实板 UIO + CMA + Cache 一致性终极冒烟** | `fpga/kv260/scripts/run_kv260_smoke.sh`（调用 `npu_mlp_smoke`） | `xmutil loadapp` 加载 `npu_kv260.dtsi` → 校验 `/dev/uio0` (`0xA000_0000`) 与 `udmabuf0` (64 MiB) → `--probe-only` → `--backend uio` vs `--backend pv` 跑 Test Bundle | `cmp -s /tmp/uio_out.bin /tmp/pv_out.bin` **100% 逐字节相等**，`/proc/interrupts` 命中 `edge-npu` |
