# `3.3` Host CPU Runtime 与用户态 `NpuHal` 详细设计（LLD）

[TOC]

- **文档版本**：`Iter-1 v1.9 Coding-Ready 详细设计（Human-First 自顶向下人话版 · Rule 15/16 全对齐 · Seat 3.3 独立交付）`
- **归属席位**：`3.3 Host CPU 侧软件工程师`（Host Runtime、Job-Level 用户态 `NpuHal` 三后端、板端 C SDK 与 `npu_mlp_smoke` 工具）
- **对应源码与构建入口**：`sw/runtime/Makefile` · `sw/runtime/include/{npu_hal.h,npu_isa_v1.h,npu_sku_params.h}` · `sw/runtime/hal/{npu_hal_internal.h,npu_sim_bridge.h,npu_pv_ipc.h,csu_mmio_helper.c,pv_backend.c,sim_backend.cpp,linux_uio_backend.c}` · `sw/runtime/core/{npu_crc32.c,npub_loader.c,npu_runtime.c}` · `sw/runtime/tools/npu_mlp_smoke.cpp` · `sw/runtime/tests/test_runtime_unit.cpp`
- **上游冻结真源**：[硬件 SSOT 配置说明](../../../arch/configs/README.md) · [64-bit ISA v1.0 规范](../../../arch/specs/npu_isa_v1.md) · [项目管理与 HW→SW 耦合矩阵（表 2-2）](../../../docs/project_plan.md) · [软件与编译器总设计（第三章）](../../../docs/software_design_master.md) · [FPGA 仿真与上板指南](../../../docs/fpga_bringup.md)
- **关联模块详设**：[3.2 编译器总体架构](../../compiler/docs/3.2_compiler_overview_lld.md) · [3.2c 代码生成与 `.npub` 封装](../../compiler/docs/3.2c_codegen_npub_lld.md) · [2.3 KV260 物理实现与上板](../../../fpga/kv260/kv260_bringup_lld.md) · [全栈测试与验证总设计](../../../docs/test_design_master.md)

---

## 第一章：模块职责边界、板端 C/C++ Runtime SDK 集成与 `npu_mlp_smoke` 命令行用户指南（面向客户嵌入式应用与 BSP 工程师）

### 1.1 为什么要设立 Host Runtime？全链路定位与职责红线

#### （1）第一性原理直觉：芯片省掉“自带小管家”后，谁来管内存和发令？

可以把 Edge-AI NPU 芯片想象成一台**没有自己操作系统、只认纯数字指令的极速算力引擎**。为了在 `4 TOPS` 端侧芯片里把宝贵的晶体管和功耗全部花在矩阵乘加阵列（`MXU`）上，我方主动砍掉了核内通用标量微核（No-SU），并把复杂的张量分块、片上 `256 KB L1` 内存规划以及 5 条异步执行管道（`TMA_LD / TMA_ST / MXU / PPU / VEC`）的同步编排，全部提前交给离线编译器 `npuc` 固化成一份只读二进制模型包 **`.npub`**。

但当一块装着芯片的开发板真正通电跑业务时，芯片自己既打不开磁盘上的 `.npub` 文件，也不知道摄像头刚刚拍到的图片存在内存条的哪一段物理地址，更不知道大语言模型（LLM）此刻已经生成到第几个 Token（`seq_pos`）。因此必须由运行在主控 CPU 上的 **`sw/runtime/`（Host CPU Runtime 与硬件抽象层 `NpuHal`）** 充当“地面总调度员”：

1. **对上（面向客户 C/C++ 业务进程与 BSP 验机脚本）**：交付零第三方依赖的纯 C 推理库（`libnpu_runtime_kv260.a / .so`、`libnpu_runtime_mac.a`）与独立命令行验板工具 `npu_mlp_smoke`，让客户用 5 个标准函数就能安全完成模型加载、零拷贝推理与性能读取；
2. **对下（面向模拟环境与真实硅片）**：通过一层极薄的作业级硬件抽象层（**Job-Level `NpuHal`**）统一接管芯片全局控制单元（**`Global CSU`**，Memory-Mapped I/O 即 MMIO 寄存器映射）、48-bit 连续物理内存（DMA，Direct Memory Access 直接内存访问）以及 ARM 主控端与 FPGA 逻辑端（PS–PL）之间的非一致性缓存刷洗。

矩阵乘维度顺序与全栈硬件阵列 `M0×K0×N0 = 16×8×16`（`A[M,K] × B[K,N] = C[M,N]`）严格统一为 **`(M, K, N)`**。当同一份 `.npub` 运行在 ASIC 满血版（`GEN1_4T, PHYS_K0=8`）或 Kria KV260 FPGA 折叠版（`KV260_ITER1_K2, PHYS_K0=2`）时，硬件内部微拍折叠对 `.npub` 指令流与 Host Runtime **100% 透明**——Runtime 无需任何条件分支或重编译，仅在任务完成后的硬件性能计数器（PMU）`total_cycles` 与 `pipe_busy[2]`（`MXU` 活跃拍数）上如实反映物理折叠比。

> **全代际终局架构定义与分阶段演进范围（Rule 0）**：
> `.npub` 容器格式与 `sw/runtime/` 运行时天然数据类型无关，全目标统一承载 **`INT8 / UINT8 / W4A8 / FP16 / BF16 / FP32`** 混合精度模型（含视觉检测头 `FP16` 出站、LLM `W4A8 + FP16/BF16` Prefill 分桶与 Decode 共享只读权重多入口及 Paged KV-Cache 绑定），通过**三轴语义化版本兼容**（详见第三章 §3.3）硬保 Gen-1 `.npub` 在 Gen-2 硬件与新版 Runtime 前向运行。面向推理生态与可观测性，终局架构在 `NpuHal` 冻结 `submit_async`（`fence` 异步完成栅栏）与 `import/export_dmabuf` 零拷贝原语，支持导出 `pipe_busy[5]` / Cache / Fallback 的 Chrome Trace JSON 回灌校准 `3.2b` 代价模型，并在 `sw/runtime/frameworks/` 下提供 `llama.cpp`（子图卸载）、ONNX Runtime Execution Provider（ORT EP，复用 `3.2a` `CapabilityTable`）与 vLLM（桥接 Paged KV）独立可选薄适配层（严禁污染核心 `libnpu_runtime`）。
> - **分阶段落地**：**`Iter-1`（当前代码基线）** 先闭环单核 `CAP_INT8` 同步推理、`npu_hal.h` 8 原语与三后端（`PV / Sim / UIO`）对拍；**`Iter-2A`** 承接视觉 `UINT8 / FP16` 出站模型与 CPU Fallback；**`Iter-2B`** 扩展 `W4A8 / FP16 / BF16` LLM 多入口、`< 5 us` Paged KV 热路径、可剥离 `--emit-debug` 符号反查、Chrome Trace Profiler 与兼容超集 `npu_runtime.h` 异步流接口；**`Iter-3B`** 零重写上层 `core/` 演进至 Gen-2 四核集群与量产 `LinuxAccelDrmBackend`（`drivers/accel/`）。

**表 1-1：`3.3 Host Runtime & NpuHal` 精确输入/输出契约与职责边界总表**

| 方向 | 接口对象 | 生产方 / 消费方 | 精确形态与必须满足的契约不变量 |
| :---: | :--- | :---: | :--- |
| **输入 1** | `.npub` 模型字节流 | `3.2c` `npuc compile` | 128B Little-Endian Header + 64B 对齐的 `CmdStream / WeightBlob / ConstBlob`；携带独立 `header_crc32` 与 `payload_crc32`（IEEE 802.3 多项式 `0xEDB88320`） |
| **输入 2** | 推理输入张量与 `seq_pos` | 客户 C/C++ 业务进程 | 写入 64B 对齐 DMA 缓冲 `cpu_vaddr` 的行主序张量（全目标统一承载 `INT8 / UINT8 / FP16 / BF16 / FP32` 混合精度，Iter-1 先落地 `X[M, K]` `INT8`），以及每轮动态标量 `seq_pos`（`uint32_t`，MLP 默认 `0`，LLM Decode 逐步递增） |
| **输入 3** | 底层硬件 / 仿真设备 | `2.3` KV260 / `4.1` DV | KV260：`/dev/uio0`（`0xA000_0000` 64 KB MMIO + GIC SPI 89）与 `/dev/udmabuf0`（64 MiB CMA）；仿真：`pv_worker.py` 共享内存进程或 Verilator `npu_sim_bridge` |
| **输出 1** | 推理输出张量 | 客户 C/C++ 业务进程 | 经 HAL 自动完成 D2H（Device-to-Host）`NPU_CACHE_INVALIDATE` 后的 `out_buf.cpu_vaddr`（全目标承载混合精度输出，Iter-1 先落地 `Y[M, N]` `INT8`），保证三端（`PV == Verilator == KV260`）0-ULP 逐字节一致 |
| **输出 2** | `npu_job_result_t` 账本 | 客户监控 / `1.4` / `4.4` | 64-bit `total_cycles`、5 管道繁忙拍数 `pipe_busy[0..4]`、`HALT` 完成码 `comp_code`、锁存中断字 `irq_status` 及故障定位 `fault_pc` |
| **输出 3** | 库与 CLI 交付物 | 客户应用 / BSP 工程师 | 静态/动态库 `libnpu_runtime_kv260.a/.so`、`libnpu_runtime_mac.a`，公开头文件 `npu_hal.h`（演进兼容 `npu_runtime.h`）与 CLI `npu_mlp_smoke` |

**职责越位红线（Explicit Non-Goals）**：
1. **严禁运行时改写指令或重分块**：Runtime 绝不解析计算图、绝不做 `(M, K, N)` Tiling，也绝不在运行期篡改 `.npub` 任何一条 64-bit 机器码；所有外部物理地址绑定与动态 `seq_pos` 传参仅通过 `CSU_EXT_BASE_0..7` 与 64B 控制槽完成。
2. **严禁用条件编译宏割裂单进程多后端对拍**：禁止用编译期开关把 `PVBackend`、`SimBackend`、`LinuxUioBackend` 拆成互斥的同名符号；单个二进制进程必须能同时实例化两个后端上下文做逐字节交叉比对。
3. **严禁上层越权二次清中断**：`CSU_IRQ_STATUS` 的 `RW1C`（Read / Write-1-to-Clear，写 1 清零）所有权唯一封死在 `NpuHal` 提交等待原语内部，上层 `core/` 与客户业务代码严禁直写 MMIO。

---

### 1.2 编译构建产物矩阵与客户工程链接指南（`make -C sw/runtime`）

`sw/runtime/Makefile` 采用纯 C11 / C++17 标准工具链构建（开启 `-Wall -Wextra -Werror -fPIC -pthread`），无需依赖第三方外部库。在头文件组织上，Iter-1 冻结契约将公开 Runtime C API 与底层 8 原语 `NpuHal` 虚表统一收敛在 `sw/runtime/include/npu_hal.h`（自动包含单一真源 SSOT 派生的 `npu_isa_v1.h`，顶层架构文档规划的异步流扩展头文件 `npu_runtime.h` 在 Iter-2B 作为带 `struct_size` 的兼容超集平滑演进）；选择具体后端虚表符号（`npu_hal_uio_ops / npu_hal_pv_ops / npu_hal_sim_ops`）与获取关联 `npu_hal_ctx_t`（`npu_runtime_get_hal_ctx`）通过 `sw/runtime/hal/npu_hal_internal.h` 导出。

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

#### （1）先看直觉与全景图：为什么必须先“申请 DMA 缓冲”，而不能直接传普通 `malloc()` 指针？

嵌入式 C 程序员写惯了 `malloc()`，第一次接 NPU 时最容易困惑：为什么不能直接把普通内存指针丢给推理函数？根本原因在于**物理地址连续性与零拷贝**：普通 `malloc()` 拿到的是操作系统页表拼起来的“虚拟地址”，底层的物理内存条其实是零散的 4 KB 碎片，而原型期 NPU 的 DMA 硬件需要连续物理地址（详见第三章 §3.1）；如果允许业务传普通指针，Runtime 就不得不在每一帧推理前偷偷 `memcpy` 一整张输入图像、算完再 `memcpy` 一整张输出图像，白白烧掉宝贵的 DDR 带宽。因此，我方 SDK 采用**“先向 HAL 申请 64B 对齐 DMA 缓冲 → 摄像头/预处理直接往 `cpu_vaddr` 填数 → 单函数一键刷缓存并推理”**的 5 步零拷贝范式：

```mermaid
flowchart LR
    S1["1. npu_ctx_create<br/>打开设备并读硬件能力"] --> S2["2. npu_model_load<br/>双 CRC32 校验与权重常驻"]
    S2 --> S3["3. ops->alloc_dma<br/>申请 64B 对齐零拷贝 I/O"]
    S3 --> S4["4. npu_session_run<br/>自动刷缓存 + 推理循环"]
    S4 -->|"多帧复用"| S4
    S4 --> S5["5. 逆序释放资源<br/>free_dma -> unload -> destroy"]
```

**图 1-1：客户 C/C++ 业务进程接入 `libnpu_runtime` 的 5 步零拷贝生命周期流程图**

对照图 1-1 的 5 个节点，板端业务进程在每个阶段的确定性行为如下：
1. **创建设备上下文（`S1: npu_ctx_create`）**：传入目标后端虚表（实板传 `&npu_hal_uio_ops` 与 `"/dev/uio0"`，本地无板联调传 `&npu_hal_pv_ops` 与 `""`）。内部自动打开设备、映射 `/dev/udmabuf0` 64 MiB 连续物理内存池、读取并缓存 `Global CSU` 硬件身份证（`isa_ver / cap_mask / sku_geom`）以及使能全局中断掩码 `0x7F`。
2. **加载并零信任校验 `.npub`（`S2: npu_model_load`）**：传入磁盘读入的 `.npub` 字节流。加载器依次完成 `"NPUB"` 魔数、128B Header 与 Payload 双 CRC-32、三轴版本与 `CSU_CAP_MASK` 兼容性及防整数回绕边界校验；随后自动在 48-bit DMA 池中分配常驻指令段 `cmd_buf`、分形权重段 `EXT_BASE_0`、中间激活池 `EXT_BASE_1`、可选 KV 池 `EXT_BASE_2`（LLM 外部管理 KV 池时可调用 `npu_kv_bind_table` 零拷贝换绑）、64B 动态控制槽 `EXT_BASE_3` 及常量段 `EXT_BASE_6`，并在加载期一次性完成常驻段 `NPU_CACHE_CLEAN`。
3. **申请零拷贝 I/O DMA 缓冲（`S3: alloc_dma`）**：通过 `hctx = npu_runtime_get_hal_ctx(ctx)` 调用 `ops->alloc_dma(hctx, bytes, 64, &buf)` 申请输入与输出张量缓冲。分配器保证 `dma_paddr` 与 `size_bytes` 均按 64B（ARM64 D-Cache Line）向上对齐且落于 `< 2^48` 物理地址空间；摄像头 ISP 或预处理直接向 `in_buf.cpu_vaddr` 写入量化输入数据，全程零额外拷贝。
4. **多帧循环提交推理并自动刷洗 Cache（`S4: npu_session_run`）**：业务线程每帧只需调用一次 `npu_session_run(model, &in_buf, &out_buf, seq_pos, &res)`。内部在持锁保护下自动将 `seq_pos` 注入 `EXT_BASE_3` 并刷单行缓存、对 `in_buf` 执行 H2D（Host-to-Device）`NPU_CACHE_CLEAN`、下发 8 槽物理基址并按响 `DOORBELL` 阻塞等待硬件完成中断、采集 5 管道 PMU 周期账本，最后对 `out_buf` 自动执行 D2H `NPU_CACHE_INVALIDATE`——函数返回 `NPU_OK` 后，业务代码直接读取 `out_buf.cpu_vaddr` 即为最新真实硬件输出。
5. **逆序确定性释放资源（`S5: free_dma → npu_model_unload → npu_ctx_destroy`）**：先释放单帧 I/O DMA 缓冲，再卸载模型常驻段，最后销毁上下文回收文件描述符与子进程，确保全生命周期零内存与句柄泄漏。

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

板卡刚通电（Bring-up）时，现场工程师最怕“业务代码、驱动和硬件三层搅在一起分不清谁坏了”。`sw/runtime/tools/npu_mlp_smoke.cpp` 正是为此准备的独立验板瑞士军刀：它内聚 `PVBackend + LinuxUioBackend` 双后端，零 Verilator 依赖，既能让算法工程师在 Mac/PC 上无板验证 `.npub`，也能配套 `fpga/kv260/scripts/run_kv260_smoke.sh` 在 KV260 实板上一键完成寄存器探针与 0-ULP 逐字节验收。此外，工具在分配输出 DMA 缓冲时会自动在末尾多贴一条 **`+64 B` 防写穿哨兵封条（预填 `0xDE`）**——推理结束后逐字节检查封条是否完好，一旦硬件 `TMA_STORE_2D` 越界写穿 1 个字节立刻告警拦截。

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

- **终端标准输出**：依次打印硬件探针行 `[probe] backend=pv isa_ver=0x01010000 (v1.0) cap_mask=0x0000000000000001 sku_geom=0x10400448 cores=1 l1_kb=256 l2_kb=0`、逐字节比对通过行 `[verify] 100% BIT-EXACT match against /tmp/ref_int8.bin (1024 bytes)`，以及推理汇总行 `[ok] backend=pv cycles=612 comp=0x0000 irq=0x01 out_bytes=1024`（同时自动断言输出末尾 `+64 B` 的 `0xDE` 哨兵封条零覆写）。

**实操示例二：Kria KV260 实板 Bring-up 探针与 Test Bundle 端到端硬件验机（`--backend uio`）**

```bash
./build/sw_runtime/npu_mlp_smoke --backend uio --dev /dev/uio0 --probe-only
./build/sw_runtime/npu_mlp_smoke --backend uio --dev /dev/uio0 \
  --bundle ./mlp_iter1_bundle --out /tmp/uio_out.bin --verify
```

- **终端标准输出**：首条命令非侵入式验证 AXI4-Lite 控制面打通并打印 `[probe] backend=uio isa_ver=0x01010000 ...`；第二条命令自动解析 `manifest.json` 驱动真实 FPGA（`PHYS_K0=2 @ 100 MHz`）完成 CMA 分配、Cache Clean/Invalidate 与 SPI 89 中断回收，输出 `[verify] 100% BIT-EXACT match against ./mlp_iter1_bundle/expected_output_0.bin (1024 bytes)` 与 `[ok] backend=uio cycles=1496 comp=0x0000 irq=0x01 out_bytes=1024`。

---

### 1.5 并发线程安全约定与《`NPU_ERR_*` 返回码及硬件异常恢复排障速查表》

板端应用常见两个顾虑：**“多个业务线程同时往 NPU 塞任务会不会写乱硬件寄存器？”**以及**“万一加载了一个有缺陷的模型把 NPU 卡死，会不会拖垮整块开发板？”**

- **多线程并发安全契约（Thread-Safety Contract）**：
  1. **跨上下文完全并发**：不同 `npu_runtime_ctx_t` 实例之间无共享可变全局状态，宿主进程可在不同线程内并发驱动 `PVBackend` 与 `SimBackend`（或 `LinuxUioBackend`）。
  2. **同上下文自动排队**：Gen-1 单核硬件只有一组全局共享的 `CSU_EXT_BASE_0..7` 基址寄存器，因此同一 `npu_runtime_ctx_t` 内部用互斥锁 `submit_lock` 自动将多线程 `npu_session_run`、`npu_kv_bind_table` 与模型加载/卸载串行排队；底层 DMA 分配与 `udmabuf0` 缓存刷洗受独立 `dma_lock` 保护（三层严格无环锁序证明见第四章 §4.3）。
  3. **调用方缓冲区独占期**：在单次 `npu_session_run` 返回前，调用方不得在另一线程并发改写本次传入的 `input_buf` 或提前偷读 `output_buf`，以免破坏 Cache Clean/Invalidate 边界一致性。
- **硬件故障自愈兜底**：一旦硬件报出非法指令、越界或死锁超时，HAL 会严格遵循**“先转储 Crash Dump 现场 → 再排空复位 → 自动重开中断使能”**（详见第五章 §5.3），客户进程无需重启即可继续跑下一帧合法推理。

**表 1-4：《`NPU_ERR_*` 返回码与 6 类硬件异常中断自动恢复排障速查表》**

| 返回码 / 硬件 `irq_status` 位 | 数值 / 掩码 | 精确触发根因 | HAL 自动恢复动作 | 客户应用与 BSP 工程师排障指引 |
| :--- | :---: | :--- | :--- | :--- |
| **`NPU_OK`** | `0` | 推理正常退休：`ALL_DONE (bit 0) == 1` 且故障掩码 `bits[6:1] == 0` | 已自动完成 RW1C 清灯与 `out_buf` D2H `INVALIDATE` | 直接读取 `out_buf.cpu_vaddr` 与 `res.total_cycles / pipe_busy[0..4]` |
| **`NPU_ERR_INVALID_ARG`** | `-1` | 空指针、`.npub` 魔数/双 CRC32/段偏移对齐非法、DMA `size==0` 或未 64B 对齐、物理地址 `>= 2^48` | 无硬件副作用，零内存泄漏直接拦截 | 运行 `python3 -m sw.compiler.cli inspect <model.npub>` 校验模型包是否损坏；确认 I/O 缓冲由 `alloc_dma` 分配 |
| **`NPU_ERR_NO_MEM`** | `-2` | `/dev/udmabuf0` 64 MiB CMA 池、`PVBackend` 共享内存池或 256/128 块分配表耗尽 | `npu_model_load` 自动逆序回滚已分配前置段 | 卸载闲置模型/释放不再使用的 I/O `npu_dma_buf_t`；大模型场景调大设备树 `udmabuf0` `size` 或 `shm_mb=<N>` |
| **`NPU_ERR_CAP_MISMATCH`** | `-3` | `.npub` 的 `isa_major != 1`、所需 `req_cap_mask` 超出板端 `CSU_CAP_MASK`（如在 INT8 核跑 W4A8），或 `num_cores == 0` | 拒绝下发硬件，保护 NPU 免受未知指令冲击 | 执行 `npu_mlp_smoke --probe-only` 核对板端 `cap_mask`，用匹配的 `--sku GEN1_4T` 重新编译 `.npub` |
| **`NPU_ERR_HW_FAULT`**<br>`ILLEGAL_INSN (bit 1)` | `-4`<br>`0x02` | Core Frontend 译码遇到非法 `CLASS/OPCODE`、非零保留位，或指令 DMA 缓冲漏刷 Cache 读到垃圾字节 | 先转储 `fault_pc`/现场 → RW1C 清灯 → 自动 `CSU_SOFT_RESET` 排空并重配 `IRQ_ENABLE=0x7F` | 读取 `res.fault_pc` 并运行 `npuc disasm <model.npub>` 定位第 `fault_pc` 条指令；若直接调 HAL 请确认 `cmd_buf` 已 `CLEAN` |
| **`NPU_ERR_HW_FAULT`**<br>`L1_OOB (bit 2)` | `-4`<br>`0x04` | 指令访问片上 `L1` 行地址超出当前 SKU 物理上限（Gen-1 256 KB 上限 `0x1FFF`） | 同上（先转储后软复位排空回 IDLE，后续合法模型可立即续跑） | 检查离线编译器 `--sku` 容量参数与 `@AGU` 步长配置 |
| **`NPU_ERR_HW_FAULT`**<br>`AXI_BUS_ERR (bit 3)` | `-4`<br>`0x08` | `TMA` 或取指引擎在 AXI4 总线收到 `SLVERR(2)` 或 `DECERR(3)`（访问未映射 DDR 或越过 4KB 保护页） | 同上（等待在途 AXI Burst 安全排空后再复位，防 PS 侧总线挂死） | 核对 `input_buf / output_buf` 分配字节数是否小于模型实际输入输出张量尺寸 |
| **`NPU_ERR_HW_FAULT`**<br>`EVENT_OVF (bit 4)` | `-4`<br>`0x10` | 核内 16 槽 4-bit 事件记分牌某槽位累计 `SET_EVENT` 未消费计数超过 `15` | 同上（软复位清零全部 16 个事件槽计数器） | 属于非法手写汇编/绕过编译器门禁产物；正规 `npuc` 静态门禁已 100% 阻断此异常 |
| **`NPU_ERR_HW_FAULT`**<br>`LOOP_STACK_ERR (bit 5)` | `-4`<br>`0x20` | 硬件 4 级循环栈上溢（嵌套 `> 4` 层）、下溢或 `LOOP_END` 层级失配 | 同上（软复位清空硬件循环栈与 `@AGU` 状态） | 用 `npuc disasm` 检查 `LOOP_BEGIN / LOOP_END` 配对层级 |
| **`NPU_ERR_TIMEOUT`**<br>`WDT_TIMEOUT (bit 6)` 或宿主超时 | `-5`<br>`0x40` 或 `0x00` | 核内 `WAIT_EVENT` 死锁触发硬件看门狗（`0x40`），或宿主 `poll(/dev/uio0)` 超出 `timeout_ms`（默认 5000 ms） | 先转储现场再触发 `CSU_SOFT_RESET`；若 AXI 排空自身在 100 ms 内仍未回 `IDLE`，返回 `-5` | 检查 KV260 设备树 GIC SPI 89 中断绑定（`cat /proc/interrupts` 查 `edge-npu`）以及 PL 时钟/复位信号是否正常释放 |
| **`NPU_ERR_IO`** | `-6` | `/dev/uio0` 或 `/dev/udmabuf0` 缺失/权限不足、`pv_worker.py` 管道断开、或收到 `ALL_DONE=0` 伪中断 | 安全关闭已打开句柄，清理临时共享内存文件 | KV260 上运行 `fpga/kv260/scripts/run_kv260_smoke.sh` 检查 `xmutil loadapp`、`u-dma-buf` 内核模块与 `sudo` 权限 |

---

## 第二章（专章一）：用户态多态 `NpuHal` 三后端架构与 UIO → 量产 `drivers/accel/` 安全演进

### 2.1 问题定义（大白话物理痛点与精确 I/O）

芯片还没流片、甚至 FPGA 板子还没寄到实验室时，驱动和运行时团队每天面临两大现实矛盾：

1. **“软件干等板子”与“仿真和真板两张皮”的矛盾**：如果 Runtime 一上来就死绑 Linux 内核驱动接口，那么在芯片设计期，软件团队要么干等几个月，要么被迫在电脑上搭一台沉重的全系统虚拟机（QEMU）模拟整个 Linux + 虚拟芯片——跑一次测试慢 100 倍，且根本连不上芯片团队的 Verilator 周期精确仿真器；如果图省事在代码里到处写 `#ifdef SIM` / `#ifdef BOARD` 条件编译，结果就是“仿真测的代码”和“上板跑的代码”根本不是同一份逻辑，极易出现仿真全绿、一上板就崩。
2. **“原型图快写裸寄存器”与“量产内核严禁碰寄存器”的矛盾**：在单人调试的 KV260 原型板上，用 Linux 自带的通用 UIO 驱动（Userspace I/O）直接把芯片寄存器映射进用户态读写最快、最省事；但芯片进入多进程商用量产后，Linux 主线 AI 加速器标准框架 **`drivers/accel/`**（基于 DRM，Direct Rendering Manager）出于安全隔离**绝对禁止任何用户进程直接读写硬件寄存器**，所有提交和显存分配必须经内核 `ioctl` 审核。如果今天把 `mmio_read32 / mmio_write32` 暴露给了上层 Runtime，未来切量产驱动时整个上层代码都得推倒重写！

- **本专章精确 I/O 边界**：
  - **上层输入（来自 `sw/runtime/core/`）**：与具体传输介质完全无关的作业级请求——设备路径/配置串 `dev_path`、DMA 内存申请 `(size_bytes, align)`、缓存刷洗指令 `(npu_dma_buf_t, npu_cache_dir_t)`、完整作业描述符 `npu_job_desc_t`（含 `core_mask`、`cmd_paddr`、`cmd_len_bytes`、`ext_base[0..7]`、`timeout_ms`）以及软复位掩码 `core_mask`。
  - **底层输出（面向三类执行体与上层）**：驱动 Python 功能黄金模型、Verilator C++ RTL 仿真器或 KV260 物理硅片完成计算，向上统一返回硬件能力 `npu_hw_caps_t`、64B 对齐的 48-bit `npu_dma_buf_t` 及包含 5 管道周期与异常现场的 `npu_job_result_t`。

### 2.2 业界竞分与我方环境异同剖析

**表 2-1：AI 芯片硅前联调与运行时驱动分层五大技术流派对比**

| 技术流派 / 代表厂商 | 核心架构划分与运行机制 | 突出工程优势 | 在 4T/20T 端侧 NPU 原型与量产双目标下的真实短板 |
| :--- | :--- | :--- | :--- |
| **1. QEMU 全系统虚拟化**<br>（传统 SoC BSP 路线） | 在 QEMU ARM64 虚拟机内跑完整 Linux 内核，再用 C 编写 NPU 虚拟外设挂接虚拟 GIC 与 DDR | 可提前演练内核态 `ko` 编译与设备树挂载 | 虚拟外设需重复实现一遍 NPU 行为模型（违反单一真源且易与 `4.1 PVModel` 漂移）；全系统启动慢、单次回归比原生进程慢 `50x–100x`，更无法同进程直连 Verilator RTL |
| **2. 重型私有内核驱动**<br>（早期定制 `char dev` + 内核调度） | 从第一天起编写数千行内核态 `platform_driver`，在内核态维护内存池、寄存器序列与任务队列 | 用户态封装极薄 | 每次微调 CSU 寄存器或排障都会引发内核 `Oops / Panic` 整板重启；强绑定特定内核头文件树，完全无法在 macOS 开发机原生编译运行 |
| **3. 华为昇腾 CANN（ACL + GE）**<br>（云边一体全栈运行时） | 用户态 AscendCL + 在线图引擎（Graph Engine）+ Runtime + 内核态驱动，提供完备 `Device/Context/Stream` | 多流异步并发与生态接口极其成熟 | 在线图引擎体积达数百 MB、初始化内存与冷启动开销大；对于无核内 SU、全静态编译的 4T 嵌入式边缘 SoC 属于严重算力与存储过载 |
| **4. 瑞芯微 RKNN 划分**<br>（用户态 `librknnrt.so` + 薄内核 `rknpu`） | 将离线 `.rknn` 解析、内存池与算子编排全部留在用户态 `.so`，内核态 `rknpu`（DRM/char）仅管 DMA 缓冲、IOMMU、门铃提交与 IRQ 回收 | 内核驱动极薄且稳定，用户态可用 `gdb` 直接调试，端侧内存占用极低 | 商业闭源生态未向芯片研发期暴露同进程“Python 黄金模型 vs RTL 周期仿真”的多态后端接口 |
| **5. Linux 主线 `drivers/accel/`**<br>（Intel NPU / Habana Gaudi DRM） | 遵循 Linux 6.2+ 标准加速器框架：基于 `DRM_IOCTL` 管理 GEM 显存对象、`dma_fence` 同步、IOMMU/SMMU 页表隔离与 `DMA-BUF` 零拷贝 | 多进程安全隔离、零拷贝对接 V4L2/ISP，上游主线长期维护 | 严禁用户态直访 MMIO；在 KV260 早期硬件频繁迭代阶段过早引入完整 DRM 内核栈，会拖慢 RTL–软件快速闭环效率 |

- **友商与我方软硬件环境的真实异同（Context Delta）**：
  - **相似处（直接吸收）**：与瑞芯微 RKNN、Intel NPU 一样，我方面向资源受限端侧 SoC，必须坚持**“模型解析与调度留用户态、内核态只做极薄内存隔离与门铃提交”**，且量产终局对齐 Linux 主线 `drivers/accel/` 作业级隔离边界。
  - **差异处（针对性裁剪）**：① 云边大芯片拥有数百人 BSP 团队和独立 PCIe 卡槽，可承受重型在线图引擎（GE）与独立虚拟平台；而我方为无核内 SU、全离线静态编译的 4T/20T 精简团队，在线图引擎纯属负资产；② 我方必须在 macOS 宿主机上高频执行 **“同一进程内左侧跑 Python `PVModel`、右侧跑 Verilator 真实 RTL、当场逐字节对拍”**，并在 KV260 实板上复用同一份二进制跑 `UIO vs PV` 验板——这是任何闭源商业驱动或 QEMU 虚拟化都无法兼顾的独特诉求。

### 2.3 我方融合方案：8 原语极薄 Job-Level `NpuHal` + 同进程多态架构

吸收 **RKNN 的用户态轻量化边界** 与 **Linux `drivers/accel/` 的作业级隔离原则**，我方用一张清晰的分层图锁死上下游防火墙：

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

对照图 2-1，这套架构用三层渐进思路彻底解开了前文的两大矛盾：
1. **大白话直觉（只交“包裹单”，不交“仓库钥匙”）**：`sw/runtime/core/` 只管把一整次推理任务打包成一张“作业包裹单”（`npu_job_desc_t`：指令在哪、8 个基址槽放哪、超时多久），通过 `npu_hal_ops_t` 虚表递给底层；底层究竟是用管道发给 Python 模拟器、喂给 Verilator C++ 芯片模型、在 KV260 上写 UIO 寄存器，还是在量产芯片上发 Linux DRM `ioctl`，上层完全看不见也不关心。
2. **8 原语冻结防火墙（`VTABLE`）**：`npu_hal_ops_t` 仅暴露 **`open`、`close`、`query_caps`、`alloc_dma`、`free_dma`、`sync_cache`、`submit_and_wait`、`soft_reset`** 共 8 个作业级函数指针（`Iter-2B` 扩展异步 `submit_async` / `fence` 与 `import/export_dmabuf` 零拷贝原语）。需要直接写 `Global CSU` 寄存器的两个后端（`SimBackend` 与 `LinuxUioBackend`）在 HAL **内部**共享同一份 `hal/csu_mmio_helper.c`，既消除重复寄存器序列，又确保未来切入 `LinuxAccelDrmBackend` 时上层 `core/` **0 行代码修改**。
3. **无 QEMU 同进程多态**：每个后端导出独立只读虚表单例（`npu_hal_pv_ops / npu_hal_sim_ops / npu_hal_uio_ops`）。Mac 构建包（`libnpu_runtime_mac.a`）同时编入 `PV + Sim`，允许单进程内左右开弓做 `PV == RTL(K0=8/2)` 逐字节对拍；KV260 板端包同时编入 `UIO + PV`，在真板上当场完成 `FPGA 硅片 == PV 黄金真值` 验收，速度比 QEMU 快两个数量级。

---

### 2.4 递归拆解：三大现役后端的内部物理机制与精确数据结构

把图 2-1 中的三个现役后端递归拆成三个独立子问题，逐一讲清“为什么要这样设计 → 精确协议/字段”：

#### （1）子问题一：`PVBackend` 为什么用“匿名管道 + POSIX 共享内存”，而不是 C 嵌 `libpython`？

- **大白话物理痛点**：如果直接在 C 语言里链接 `libpython` 调用 `4.1` 的 Python 黄金模型（`PVModel`），会立刻踩中两个工程深坑：① macOS（Python 3.14）与 KV260 Ubuntu（Python 3.10）的 `libpython` C ABI 根本不兼容，跨平台编译极易炸裂；② Python 全局解释器锁（GIL）会和 C 多线程验证框架互相卡死。反过来，如果每次推理都新启一个 `python3` 进程并靠管道传几十 MB 权重，光解释器冷启动就要花 `~30 ms`、管道内核拷贝又慢又笨。
- **我方机制**：把 `PVModel` 做成**常驻子进程**，父子进程之间就像合用一块大黑板（`/tmp/npu_pv_shm_XXXXXX` 默认 `64 MiB` POSIX 双向 `MAP_SHARED` 共享内存），只在匿名管道里递 8 字节小纸条（Little-Endian `<II` 帧头：`msg_type, payload_len`，响应帧统一置位 `0x8000_0000`）通知“黑板上哪几段地址准备好了”，彻底消除大块内存拷贝，单次 IPC 往返 `< 200 us`。共享内存池经可移植 First-Fit 分配器 `npu_cma_pool_t` 切分，模拟物理基址刻意锚定在 **`0x0001_0000_0000ULL`（4 GiB 之上）** 以常态化压测 48-bit 高位传递；同时也支持 `dev_path="inproc=1"` 进程内 C 回调快速单测路径。

**表 2-2：`PVBackend` 与 `4.1 pv_worker.py` 联签二进制帧协议（Little-Endian）**

| 消息宏名 | `msg_type` | 方向 | 载荷字节数与精确字段布局（`struct` 记法） | 运行时行为与零拷贝机制 |
| :--- | :---: | :---: | :--- | :--- |
| `NPU_PV_MSG_QUERY_CAPS` | `0x0000_0001` | C → Py | `0 B`（无载荷） | `open()` 时查询模拟硬件规格并缓存至 `cached_caps` |
| `NPU_PV_RSP_QUERY_CAPS` | `0x8000_0001` | Py → C | `32 B`：`<i I Q I I I I`（`status, isa_ver, cap_mask, sku_geom, cores, l1_kb, l2_kb`） | Iter-1 返回 `0x01010000`、`cap=0x1`、`geom=0x10400448`、`1核 256KB` |
| `NPU_PV_MSG_SUBMIT_JOB` | `0x0000_0002` | C → Py | `88 + 24*N B`：固定头 `<I Q I I 8Q I`（`core_mask, cmd_paddr, cmd_len, timeout_ms, ext_base[0..7], num_regions`）+ `N` 项 `<Q Q Q`（`dma_paddr, size_bytes, shm_offset`） | Worker 根据 `(dma_paddr, size_bytes, shm_offset)` 直接在已 `mmap` 的共享内存切片上原地读写指令与张量，**零管道大块拷贝** |
| `NPU_PV_RSP_SUBMIT_JOB` | `0x8000_0002` | Py → C | `44 B`：`<i Q 5I I I I`（`status, total_cycles, pipe_busy[0..4], comp_code, irq_status, fault_pc`） | 原样填充 `npu_job_result_t`；遇到非法指令或越界精准返回 `-4` 与对应 `irq_status / fault_pc` |
| `NPU_PV_MSG_SOFT_RESET` | `0x0000_0003` | C → Py | `4 B`：`<I`（`rst_word`：`0x8000_0000` 为全局复位，低 4 位为核复位掩码） | 清空 `PVModel` 核内事件桶、循环栈、`@AGU` 与故障锁存态，响应 `0x8000_0003`（`4 B <i`） |
| `NPU_PV_MSG_SHUTDOWN` | `0x0000_0004` | C → Py | `0 B`（无载荷） | `close()` 时优雅通知 Worker 退出，排空管道并 `waitpid` 回收，零僵尸进程与 `/tmp` 残留 |

#### （2）子问题二：`SimBackend` 为什么要把模拟 DDR 做成“带 4 KB 保护沟的稀疏表”？

- **大白话物理痛点**：驱动 `4.1` 的 Verilator 真实 RTL 模型（支持 `phys_k0=8` 256-bit AXI 与 `phys_k0=2` 128-bit AXI）时，最粗糙的做法是直接 `malloc` 一整块几 GB 的平坦大数组当模拟 DDR——这不仅吃光笔记本内存，更致命的是**会掩盖芯片 DMA 越界 Bug**：如果硬件 `TMA` 地址多算了 1 个字节，它在大数组里只会悄悄踩坏相邻缓冲区的尾巴而不会立刻报错！
- **我方机制**：`SimBackend` 通过全仓唯一权威 C 桥接头文件 `sw/runtime/hal/npu_sim_bridge.h`（`4.1` 的 `npu_sim_bridge.cpp` 直接引用，严禁双份拷贝）连接 Verilator，并采用**带 `4096 B`（4 KB）未映射保护空洞的 48-bit 稀疏区域表 `regions[256]`**：每次 `alloc_dma` 从 `0x0001_0000_0000ULL` 起分配 64B 对齐区间，并在相邻两块缓冲之间强制挖开一条 4 KB 悬崖。只要 Verilator RTL 发出的 AXI 突发地址越界哪怕 1 个字节踏入空洞，回调 `sim_ddr_read_cb / sim_ddr_write_cb` 立刻返回 **`NPU_SIM_AXI_DECERR(3)`**（或命中故障注入地址时返回 `SLVERR(2)`），直接逼出 RTL `Global CSU` 拉起 `AXI_BUS_ERR` 中断，让越界漏洞无处遁形！

**表 2-3：`SimBackend` 与 `4.1` Verilator 唯一权威 C ABI 契约表（`sw/runtime/hal/npu_sim_bridge.h`）**

| C ABI 函数 / 回调类型 | 参数与返回值摘要 | 跨团队边界语义与关键不变量 |
| :--- | :--- | :--- |
| `npu_sim_create` / `npu_sim_destroy` | `(const char *cfg, void **out_h) -> int` | 解析统一配置串 `phys_k0=<8/2>,fst=<path>,seed=<u32>,max_stall=<u32>,axi_check=<0/1>`（`SimBackend` 本地消费 `strict_cache=<0/1>`），返回前自动完成 4 拍低有效 `rst_n=0` 硬件复位 |
| `npu_sim_register_mem_cbs` | `(void *h, void *uctx, rd_fn, wr_fn) -> int` | 注册 48-bit 连续字节段读写回调；回调返回 AMBA AXI4 标准响应码 `OKAY(0) / SLVERR(2) / DECERR(3)` |
| `npu_sim_register_bresp_hook` | `(void *h, void *uctx, bresp_fn) -> int` | 可选 AXI B 通道写落盘钩子（供 `4.1` L2 Epoch Scoreboard 观测落盘数据） |
| `npu_sim_mmio_read32 / write32` | `(void *h, uint32_t off, ...) -> int` | 驱动 Verilator 顶层 AXI4-Lite Master 读写 `Global CSU` 寄存器（`0=OK, -1=非法参数, -6=总线错误`） |
| `npu_sim_step_until_irq` / `step_cycles` | `(void *h, uint64_t max_cyc, int *irq, uint64_t *cyc) -> int` | 推进 RTL 主时钟直至 `irq_out == 1`（返回 `0, *irq=1`）或耗尽 `max_cyc`（返回 `-5 NPU_ERR_TIMEOUT`） |
| `npu_sim_set_axi_profile` / `get_axi_violations` | `(void *h, seed, max_stall, fault_addr)` / `-> uint32_t` | 动态注入 AXI 随机背压停顿、指定物理地址 `SLVERR` 故障，以及读取 SVA/协议检查器违例计数（门禁要求恒为 `0`） |

#### （3）`LinuxUioBackend` 与核心内部数据结构总表

`LinuxUioBackend` 严格消费 `2.3` 维护的唯一权威设备树 Overlay `fpga/kv260/dts/npu_kv260.dtsi`（绝不维护私有重复 `.dts`）：`edge-npu@a0000000` 绑定内核通用驱动 `generic-uio`（暴露 `/dev/uio0`，映射 `M_AXI_HPM0_FPD` `0xA000_0000` 64 KB 寄存器窗与 GIC SPI 89 高电平敏感中断 `<0 89 4>`）；`udmabuf0` 绑定 `ikwzm,u-dma-buf`（暴露 `/dev/udmabuf0` 64 MiB 连续物理 CMA 池及其 `sysfs` 属性文件）。其内部 CMA 子分配器 `npu_cma_pool_t` 剥离了 Linux 专属头文件依赖，在 macOS 上同样 100% 参与编译并接受 `UT-RT-08` 碎片回收与 OOM 边界单测。

**表 2-4：`3.3` 核心运行时与三后端内部数据结构字段语义及不变量总表**

| 数据结构 | 所在模块 | 核心成员组成 | 关键不变量与所有权规则 |
| :--- | :--- | :--- | :--- |
| **`npu_runtime_ctx_t`** | `core/npu_runtime.c` | `hal_ops, hal_ctx, hw_caps, submit_lock, active_models, default_timeout_ms(5000)` | 绑定唯一后端实例；`submit_lock` 为三层无环锁序根节点 |
| **`npu_model_t`** | `core/npu_runtime.c` | `ctx, hdr(128B), cmd_buf, wgt_buf, arena_buf, kv_buf, kv_is_external, ctrl_slot_buf(64B), const_buf` | `kv_is_external == true` 时 `npu_model_unload` 绝不释放外部绑定的 `kv_buf` |
| **`npu_ctrl_slot_t`** | `include/npu_hal.h` | `seq_pos(u32), max_seq_len(u32), kv_page_tbl_paddr(u64), reserved[12]` | 固定 **64 B**（单条 ARM64 Cache Line），绑定 `EXT_BASE_3` |
| **`struct npu_hal_ctx`** | `hal/npu_hal_internal.h` | `kind(PV/SIM/UIO), hw_lock, dma_lock, cached_caps, caps_valid` | 所有后端私有上下文的首成员（C 结构体单继承多态公共头） |
| **`pv_hal_ctx_t`** | `hal/pv_backend.c` | `base, worker_pid, to/from_worker_fd, shm_fd, shm_base, shm_pool, regions[256], inproc_exec_fn` | `shm_pool` 起始物理地址固定 `0x0001_0000_0000ULL`；`close()` 确保 `unlink` 共享文件 |
| **`sim_hal_ctx_t`** | `hal/sim_backend.cpp` | `base, sim_handle, phys_k0(8/2), freq_mhz(1000/100), strict_cache, next_paddr, regions[256]` | 相邻 `regions[i]` 间隔 `4096 B` 未映射保护页；`strict_cache=1` 启用 `dev_shadow` |
| **`uio_hal_ctx_t` & `npu_cma_pool_t`** | `hal/linux_uio_backend.c` | `base, uio_fd, mmio_base(64KB), cma_fd/vaddr/paddr, sync_*_fd(5个), dcache_line_bytes, blocks[128]` | `cma_paddr + cma_total_bytes <= 2^48`；5 个 `udmabuf0` sysfs 同步 fd 由 `dma_lock` 串行保护 |

---

### 2.5 原型 UIO（单租户）→ 量产 Linux `drivers/accel/`（DRM + IOMMU + `SIGKILL` 僵尸回收与片上清零）安全演进

#### （1）大白话物理痛点：为什么原型 UIO 绝对不能直接拿去跑商用多进程？

原型期的 `LinuxUioBackend`（`/dev/uio0` + `/dev/udmabuf0`）相当于**把整座大楼的物理总钥匙直接交给了一个特权管理员进程**——在实验室做 Bring-up 和性能摸底极其高效，但一旦产品进入多进程商用环境（例如安防摄像头识别进程与语音大模型进程同板并发，或运行不可信第三方插件），裸 UIO 会立刻暴露三大致命安全洞：

1. **无 IOMMU 隔离，任意物理内存裸奔**：用户进程可以随手往 `EXT_BASE` 填一个不属于自己的物理地址（甚至指向 Linux 内核代码段），指挥 NPU DMA 越权偷读他人隐私数据或踩爆系统内核；
2. **指令流伪造写 `G0` 越权**：虽然我方正规编译器 `3.2c` 会静态拦截写 `G0: CSR_EXT_BASE` 的指令，但恶意进程可以绕过编译器手拼一段非法机器码企图在核内改写外部基址——内核态必须在提交入口做零信任复核；
3. **进程被 `SIGKILL (kill -9)` 瞬间强杀引发“僵尸 DMA 写穿 + 片上机密残留”**：假设进程 A 正在跑 LLM 推理，突然被系统 `kill -9` 强杀，操作系统会立刻把进程 A 的物理内存归还给系统分配给别人。如果此时 NPU 还在后台继续往旧物理地址写 DMA（僵尸 Job），就会把无辜进程的内存踩得面目全非；更隐蔽的是，进程 A 的用户 Prompt 激活与私密权重仍明文残留在芯片片上的 **`256 KB L1`、`32 KB ACC` 与 `SRF` 标量寄存器**里，紧接着上场的进程 B 如果构造一条不初始化直接读出的指令，就能把进程 A 的隐私窃取一空！

#### （2）图示先行：原型单租户与量产安全多进程隔离架构对比

```mermaid
flowchart LR
    subgraph PROTO["原型单租户 (KV260 Bring-up)"]
        P1["单一特权进程<br/>直访 /dev/uio0 MMIO"] --> P2["udmabuf0 连续物理池<br/>无 IOMMU 页表隔离"]
        P2 --> P3["单核独占执行<br/>无跨进程清零机制"]
    end

    subgraph PROD["量产多进程 (Linux drivers/accel/ DRM)"]
        U1["进程 A / 进程 B<br/>DRM_IOCTL + dma_fence"] --> K1["内核提交审核与调度<br/>GEM BO 映射 + 复核零写 G0"]
        K1 --> K2["IOMMU 独立 IOVA 页表<br/>DMA-BUF 零拷贝 + 硬件隔离"]
        K2 --> K3["切进程 / SIGKILL 回收<br/>排空僵尸 Job + 清零 L1/ACC/SRF"]
    end

    PROTO -. "NpuHal 8 原语边界 · core/ 零重写切换" .-> PROD
```

**图 2-2：原型 UIO 单租户与量产 Linux `drivers/accel/`（DRM + IOMMU + `SIGKILL` 回收清零）安全演进架构图**

对照图 2-2，左侧 `PROTO` 与右侧 `PROD` 的全维度切换边界及 `SIGKILL` 崩溃恢复铁律由以下两张对照表彻底锁定：

**表 2-5：`NpuHal` 原语从原型 `LinuxUioBackend` 到量产 Linux `drivers/accel/` DRM 的零重写映射表**

| `NpuHal` 原语 / 扩展能力 | 原型单租户 `LinuxUioBackend`（KV260 Bring-up） | 量产多进程 `LinuxAccelDrmBackend`（`drivers/accel/`） | 上层 `core/` 修改量 |
| :--- | :--- | :--- | :---: |
| `open / close` | `open("/dev/uio0")` + `mmap` 64KB MMIO + `open("/dev/udmabuf0")` | `open("/dev/accel/accel0")` + 为每个进程 `drm_file` 创建独立 IOMMU/SMMU IOVA 地址空间 | **0 行** |
| `query_caps` | 经 MMIO 读 `CSU_ISA_VER / CAP_MASK / SKU_GEOM` | `DRM_IOCTL_ACCEL_GET_PARAM`（内核 probe 期只读缓存，不暴露物理 MMIO） | **0 行** |
| `alloc_dma / free_dma` & `import/export_dmabuf` | 在 64 MiB `udmabuf0` CMA 池内 First-Fit 分配物理连续块（`dmabuf_fd = -1`） | `DRM_IOCTL_ACCEL_GEM_CREATE`（离散物理页经 IOMMU 拼成连续 48-bit IOVA）；`drmPrimeFDToHandle / HandleToFD` 实现与 V4L2/ISP 零拷贝共享 | **0 行** |
| `sync_cache` | `udmabuf0` sysfs 内核态 L1+L2 DMA 同步（或 EL0 `DC CVAC/CIVAC + DSB SY`） | `DMA_BUF_IOCTL_SYNC` 或由内核 `SUBMIT` `ioctl` 自动执行 `dma_sync_sgtable_for_device/cpu` | **0 行** |
| `submit_and_wait` & `submit_async (fence)` | 用户态 `csu_mmio_helper` 写 MMIO + `poll(/dev/uio0)` + 单一 RW1C | `DRM_IOCTL_ACCEL_SUBMIT`：内核校验 **`GEM BO` 白名单**绑定 `EXT_BASE_0..7`、复核指令段**零写 `G0`**，经 `drm_gpu_scheduler` 多进程仲裁并返还 `drm_syncobj`（`dma_fence`） | **0 行** |
| `soft_reset` & 进程异常清理 | 用户态写 `CSU_SOFT_RESET` + 轮询 `IDLE` + 重配 `IRQ_ENABLE=0x7F` | 内核 `drm_sched_job_timedout` TDR 自动挂起超时上下文，结合 `drm_file` 释放钩子完成僵尸回收与片上清零 | **0 行** |

**表 2-6：量产 `drivers/accel/` 安全多租户隔离与 `SIGKILL` 僵尸回收硬契约**

| 安全威胁场景 | 量产内核态强制防线 | 精确执行顺序与硬件协同不变量 |
| :--- | :--- | :--- |
| **越权物理内存读写** | **IOMMU 独立 IOVA 页表 + `GEM BO` 白名单** | 用户态只允许传递本进程合法持有的 `BO handle` + 偏移，内核查表将其翻译为本进程 IOMMU 页表下的 48-bit IOVA 写入 `CSU_EXT_BASE_0..7`，任何未映射地址访问均被 IOMMU 当场拦截报 Fault |
| **绕过编译器伪造写 `G0`** | **内核态命令流提交入口审计（Command Validator）** | 提交 `cmd_buf` 时内核锁定其只读页表权限（防 TOCTOU 竞态篡改），并线性扫描 64-bit 指令字确认 `0` 条写 `G0 (0x00..0x07)` 特权 CSR 的 `CFG_SETI / CFG_SET` 指令 |
| **进程被 `SIGKILL` 强杀** | **僵尸 Job 强制回收与 AXI 排空** | Linux 内核在进程退出触发 `file_operations.release` 钩子时：① 立即从 `drm_sched` 撤回未发射作业；② 若该进程作业正在硬件运行，立即触发 `CSU_SOFT_RESET` 并轮询 `STATE == IDLE` **确认在途 AXI 全部排空**；③ 仅在硬件彻底停稳后才解绑 IOMMU 页表并归还物理页 |
| **跨进程切换 / 崩溃后机密残留** | **强制片上 `L1 / ACC / SRF` 全量清零（Scrubbing）** | 每次发生进程上下文切换（`next_ctx != prev_ctx`）或 `SIGKILL` 僵尸回收后，在放行下一个进程作业前，内核驱动强制下发只读硬编码清零微序列（或触发硬件全片清零控制位），彻底擦除 `256 KB L1`、`32 KB ACC` 与 `S4..S255` 标量寄存器，消除 Prompt 与权重跨租户泄漏 |

---

## 第三章（专章二）：零信任 `.npub` 加载器、三轴语义化版本兼容与 48-bit 8 槽物理基址重定位

### 3.1 问题定义（大白话物理痛点与精确 I/O）

把硬盘上的 `.npub` 模型文件安全变成硬件可执行状态，需要同时越过四道底层物理鸿沟：

1. **为什么不能直接把用户态虚拟地址写给硬件 DMA？**
   C/C++ 程序里 `malloc()` 或 `new` 返回的指针是 **虚拟地址（VA）**——CPU 的内存管理单元（MMU）悄悄把这块逻辑上连续的数组拆成了几十上百块不连续的 4 KB 物理页，散落在 DDR4 内存条的各个角落。但原型期 NPU 的 `TMA` DMA 引擎是直接插在物理内存总线上的搬运工，它不走 CPU 的 MMU 页表，只认连续的**物理地址（PA，量产期为 IOMMU 分配的连续 IOVA）**。如果把虚拟地址直接写给硬件，NPU 读写的根本不是你的数据，轻则触发总线异常，重则直接踩烂操作系统内核！而且每次从物理内存池申请到的真实地址（可能落在 `> 4 GiB` 的 48-bit 高位空间，如 `0x000F_1234_0000`）在运行前无法预知。
2. **为什么不能在加载时直接修改 `.npub` 里的机器码地址？**
   如果把物理地址直接写死或打补丁进指令机器码，指令段就变成了“脏内存”：既破坏了端到端校验和防篡改能力，又让多实例无法共享只读代码页，而且每来一帧新的输入张量都得重写指令并重刷整段指令 Cache，延迟飙升。
3. **为什么不能用“精确比对 `isa_sha256_prefix`”做板端版本兼容校验？**
   如果板端加载器死板要求 `.npub` 的 ISA JSONC 精确 SHA-256 与板子完全一致，那么未来 Gen-2 芯片只要向后兼容地新增一条 `FP8` 或多核 `BARRIER` 指令，JSONC 文件的哈希就会改变——客户在 Gen-1 上花重金验证部署的存量 `.npub` 资产将在 Gen-2 新芯片上全部被“一刀切拒载”！同样，在 `.npub` 尾部追加可剥离调试符号段，或在 C 结构体末尾扩展新字段，都不应破坏老版本二进制的兼容性。
4. **为什么不能用 `offset + size > file_size` 校验不可信 OTA 文件？**
   边缘设备通过网络 OTA 下载或从 Flash 读取的 `.npub` 可能发生截断、比特翻转，甚至遭遇恶意畸形头（例如故意填入 `wgt_offset = 0xFFFF_FFFF_FFFF_FF80`、`wgt_size = 256`）。在 64-bit 无符号整数算术下，`offset + size` 会直接溢出回绕成 `128`，轻易绕过朴素的 `offset + size > file_size` 检查并引发内存越界崩溃！

- **本专章精确 I/O 边界**：
  - **输入**：原始内存块 `(npub_data, npub_size)` 与设备硬件能力 `ctx->hw_caps`（`isa_ver / cap_mask / num_cores / l1_kb`）。
  - **输出**：通过全部零信任关卡后产出 `npu_model_t`（持有已完成加载期 `NPU_CACHE_CLEAN` 的常驻 48-bit DMA 缓冲），并在每次 `npu_session_run` 时组装绑定 8 槽物理基址的 `npu_job_desc_t`；任一关卡失败或中途 DMA 耗尽时返回精确错误码并 **100% 逆序回滚已分配缓冲**。

### 3.2 业界竞分与我方环境异同剖析

**表 3-1：NPU 可执行模型容器版本兼容与外部地址重定位三大流派对比**

| 方案流派 | 地址绑定、校验与版本兼容机理 | 突出优势 | 在我方跨代际演进下的核心缺陷与取舍 |
| :--- | :--- | :--- | :--- |
| **1. ELF 动态重定位表**<br>（类 CPU `.so` / 部分 DSP 固件） | 加载器根据 `.rela` 表在运行期直接改写机器码中的地址立即数 | 无需硬件提供基址寄存器 | **淘汰**：破坏指令段只读性与双 CRC32 完整性；每帧换绑输入输出缓冲都要重改机器码并重刷指令 Cache |
| **2. TensorRT / 精确哈希强绑引擎** | 序列化引擎紧耦合特定驱动小版本或精确硬件配置哈希指纹 | 加载即直接反序列化内部对象 | **淘汰**：精确 `isa_sha256` 强绑导致 Gen-1 资产无法在 Gen-2 新芯片前向运行，也无法在 `PHYS_K0=8` 仿真与 `PHYS_K0=2` KV260 间共享同一份二进制包 |
| **3. 硬件基址槽 + 三轴语义化容器**<br>（Arm Ethos-U `BASEP` + Vulkan/SPIR-V 能力位图思路） | 指令只编码“基址槽号 + 相对偏移”，运行时写硬件基址寄存器；版本按“主版本 + 扩展能力位图 + 可扩展段表”解耦协商 | 指令终身只读、每帧换绑仅写数个寄存器，天然支持跨代际与折叠阵列二进制通用 | **我方吸收并加强**：补齐双级 IEEE CRC-32（微秒级 Header 快验 + 全载荷防篡改）与无溢出减法边界审计 |

- **友商与我方环境异同（Context Delta）**：数据中心 GPU（如 TensorRT）通常在目标机本地重新构建 Engine，因此可以容忍引擎强绑定驱动小版本；但我方端侧 NPU 客户是在 x86 云端离线编译 `.npub`，再批量 OTA 推送到海量运行不同版本固件的 KV260 / Gen-1 4T / Gen-2 20T 设备上——**“一次编译、跨仿真/折叠板/Gen-1/Gen-2 长期前向兼容”**是我方必须从第一天写进协议的硬刚需。

---

### 3.3 三轴语义化版本兼容契约（硬保 Gen-1 → Gen-2 前向兼容，替代精确 `isa_sha256` 强绑）

为彻底根治“底层加一条新指令或容器加一个调试段就作废全量老模型”的脆弱耦合，我方采用**三轴正交解耦的语义化版本兼容体系**，并将 Python `npub_format.py` 与 C `npu_npub.h / npub_loader.c` 由单一 Schema 派生且通过双端一致性单测消除漂移。

```mermaid
flowchart LR
    NPUB["输入 .npub 模型包<br/>与板端客户二进制"] --> A1["轴 1: ISA 指令集兼容<br/>isa_major.minor + req_cap_mask"]
    NPUB --> A2["轴 2: 容器格式兼容<br/>npub_format_ver + Section Table"]
    NPUB --> A3["轴 3: Host C ABI 兼容<br/>runtime_abi_ver + struct_size"]

    A1 --> G1["位图包含协商<br/>Gen-1 .npub 在 Gen-2 直跑"]
    A2 --> G2["未知可选段安全跳过<br/>--emit-debug 不变主 SHA-256"]
    A3 --> G3["结构体按尺寸前向扩展<br/>老应用直链新版 .so 零崩溃"]
```

**图 3-1：`.npub` 与 Host Runtime 三轴语义化版本兼容协商架构图**

对照图 3-1，三条兼容轴各自独立演化、互不误伤，精确判定规则与分阶段落点如下：

**表 3-2：三轴语义化版本兼容契约（替代易作废的精确 `isa_sha256_prefix` 强绑）**

| 兼容维度 | 校验字段与版本语义 | 精确前向兼容判据（为什么 Gen-1 资产在 Gen-2 必能运行？） | 对比精确 `isa_sha256` 强绑的决定性优势 | 分阶段落地状态 |
| :--- | :--- | :--- | :--- | :--- |
| **轴 1：ISA 指令集与硬件能力轴** | `isa_major`（主版本）<br>`isa_minor`（次版本）<br>`req_cap_mask`（64-bit 能力位图） | ① `hdr.isa_major == hw_major`（仅破坏性编码重构才升主版本）；<br>② **`(hdr.req_cap_mask & ~hw_caps.cap_mask) == 0`**（硬件能力位图必须是模型所需能力的超集）。Gen-2 芯片保留 Gen-1 全部能力位并增置 `CAP_MULTICORE / CAP_FP8` 等高位，故所有 Gen-1 `.npub` 100% 原生运行 | 精确 `isa_sha256` 仅用于**工具链内部 SSOT 派生一致性自检**；严禁作为板端加载拒载条件，否则新增兼容指令立刻作废存量模型 | **`Iter-1` 已全量落地**于 `npub_loader.c` |
| **轴 2：`.npub` 容器格式轴** | `npub_format_ver`<br>可扩展 `Section Table`<br>尾部可剥离 `--emit-debug` 段 | 128B Header 末尾 `reserved[40]` 预留格式版本与可扩展段表索引；新版加载器对 `npub_format_ver == 0`（Iter-1 基础 3 段）100% 兼容解析，新增 Multi-Entry 表与尾部可剥离符号段（`--emit-debug`）时**不改变主 Payload 确定性 SHA-256**，老加载器按主载荷长度边界安全忽略尾部可选调试符号 | 彻底避免容器加一个元数据段或符号表就破坏既定文件头偏移布局与确定性哈希 | `Iter-1` 冻结 128B 基础头；`Iter-2B` 启用扩展 `Section Table` 与可剥离 Debug 段 |
| **轴 3：Host Runtime C ABI 轴** | `runtime_abi_ver`<br>C 结构体首字段 `struct_size`<br>动态库符号版本 | 扩展 C 接口（`npu_runtime.h` 配置/描述结构体）在调用入口校验 `desc->struct_size`，对老客户传入的较短结构体自动按默认值补齐末尾新增字段；配合共享库符号版本控制，确保已编译的老业务程序直接替换新版 `libnpu_runtime_kv260.so` 零崩溃 | 消除结构体重排或尾部加字段导致的 ABI 静默踩栈（Stack Corruption） | `Iter-1` 冻结 `npu_hal.h` 核心签名；`Iter-2B` 在 `npu_runtime.h` 扩展结构体全面落地 `struct_size` |

---

### 3.4 完整零信任加载流水线、防回绕数学判据、`EXT_BASE_0..7` 重定位与手算实例

**大白话直觉（8 个“快递柜编号”如何做到零指令改写）**：把 `Global CSU` 里的 `CSU_EXT_BASE_0..7` 想象成芯片门口的 8 个带电子屏的快递柜（`0` 号柜永远存权重、`1` 号柜存中间激活、`2` 号柜存 KV-Cache、`3` 号柜存动态控制槽、`4` 号柜存输入、`5` 号柜存输出、`6` 号柜存常量表）。离线编译器在指令里只写“从 **4 号柜**偏移 `+0` 字节处搬入输入张量”，根本不需要知道物理内存地址；推理启动前，Host Runtime 只需把本次分配到的真实 48-bit 物理地址刷在 8 个电子屏上，硬件 `TMA` 发 AXI 读请求时自动实时相加 `CSU_EXT_BASE[slot] + rel_offset`。这样 `.npub` 指令流终身只读，每帧切换输入/输出缓冲只需写 4 个 32-bit 寄存器！

```mermaid
flowchart LR
    IN["输入字节流<br/>npub_data, npub_size"] --> G1["1. 头部安全解包<br/>size>=128 逐字节 LE 读取"]
    G1 --> G2["2. 魔数与双 CRC32<br/>Header + Payload 校验"]
    G2 --> G3["3. 三轴能力门禁<br/>ISA 版本与 cap_mask 匹配"]
    G3 --> G4["4. 防回绕边界审计<br/>64B 对齐与无溢出减法判据"]
    G4 --> G5["5. 事务型 DMA 分配<br/>48-bit 池分配与失败回滚"]
    G5 --> G6["6. 常驻段刷洗就绪<br/>NPU_CACHE_CLEAN 输出模型"]
```

**图 3-2：零信任 `.npub` 六级加载校验与事务型 48-bit DMA 分配流水线**

对照图 3-2，六道加载关卡的精确不变量与失败回滚机制如下：
1. **尺寸与字节序读取（`G1`）**：先断言 `npub_size >= 128`，再用逐字节移位的 `read_le16/32/64` 解包 128B 头部，彻底根除未对齐指针强转引发的未定义行为（UB）。
2. **魔数与分级双 CRC-32（`G2`）**：核验 `magic == "NPUB"`，先以 `< 1 us` 完成前 128B `header_crc32` 快验（计算时将偏移 `0x50..0x53` 临时视作 0），通过后再校验偏移 `128..npub_size-1` 的 `payload_crc32`（100% 对齐 Python `zlib.crc32`，在分配任何 DMA 之前拦截一切坏包）。
3. **三轴硬件能力门禁（`G3`）**：核对 `isa_major == ((hw_caps.isa_ver >> 16) & 0xFF)`（即 `1`）且 `(req_cap_mask & ~hw_caps.cap_mask) == 0`，失配返回 `NPU_ERR_CAP_MISMATCH(-3)`。
4. **防回绕边界与对齐审计（`G4`）**：强制 `cmd_size > 0` 且为 `8 B` 整数倍；各非空段起始偏移 `off >= 128`、满足 `64 B` 对齐且通过**无溢出减法边界不等式**：

$$\text{ValidSection}(off, sz, N) \iff (off \bmod 64 = 0) \;\land\; (128 \le off \le N) \;\land\; (sz \le N - off)$$

   上式先断言 $off \le N$，再用减法 $sz \le N - off$ 替代加法 $off + sz \le N$，在数学与 C 无符号 64 位算术上 **100% 根治 `uint64_t` 加法回绕漏洞**。
5. **事务型 48-bit DMA 分配（`G5`）**：依次为 `cmd_buf`、`EXT_BASE_0 (wgt)`、`EXT_BASE_1 (arena)`、`EXT_BASE_2 (kv)`、`EXT_BASE_3 (64B ctrl_slot)` 与 `EXT_BASE_6 (const)` 申请 64B 对齐 `< 2^48` 物理缓冲，中途任一步 `NO_MEM` 立即 `goto fail` 逆序全额释放已分配前置段。
6. **加载期常驻段刷洗（`G6`）**：对已装载字节的常驻段一次性执行 `NPU_CACHE_CLEAN` 落盘物理 DRAM，产出只读就绪的 `npu_model_t` 句柄。

**表 3-3：冻结 128B `.npub` Header 字节偏移与 `npub_loader.c` 精确拦截判据**

| 字节偏移 | 宽度 | Little-Endian 字段 | 语义说明 | 加载器零信任校验判据与失败错误码 |
| :---: | :---: | :--- | :--- | :--- |
| `0x00..0x03` | 4 B | `magic[4]` | 固定文件魔数 | `memcmp(magic, "NPUB", 4) == 0`，否则 `NPU_ERR_INVALID_ARG` |
| `0x04..0x07` | 2B + 2B | `isa_major / isa_minor` | 目标 ISA 主次版本号（轴 1） | `isa_major == ((hw_caps.isa_ver >> 16) & 0xFF)`（即 `1`），否则 `NPU_ERR_CAP_MISMATCH` |
| `0x08..0x0F` | 8 B | `req_cap_mask` | 模型所需硬件扩展能力位图（轴 1） | `(req_cap_mask & ~hw_caps.cap_mask) == 0` 且 `cores > 0, l1_kb > 0`，否则 `NPU_ERR_CAP_MISMATCH` |
| `0x10..0x1F` | 8B + 8B | `cmd_offset / cmd_size` | 64-bit 指令流段起始偏移与字节长 | `cmd_size > 0`、`cmd_size % 8 == 0`、`cmd_size <= UINT32_MAX` 且满足 `ValidSection`，否则 `NPU_ERR_INVALID_ARG` |
| `0x20..0x2F` | 8B + 8B | `wgt_offset / wgt_size` | 6D 分形权重 + Bias + Scale/ZP 段 | `ValidSection(wgt_offset, wgt_size, npub_size)`（允许 `wgt_size == 0`），否则 `NPU_ERR_INVALID_ARG` |
| `0x30..0x3F` | 8B + 8B | `const_offset / const_size` | 静态查找表 / 常量段 | `ValidSection(const_offset, const_size, npub_size)`（允许 `const_size == 0`），否则 `NPU_ERR_INVALID_ARG` |
| `0x40..0x4F` | 8B + 8B | `arena_size / kv_size` | 运行时中间激活池与 KV-Cache 需求字节数 | `> 0` 时按 64B 向上对齐分配清零 DMA 缓冲；`== 0` 时跳过分配且对应 `ext_base` 置 `0` |
| `0x50..0x57` | 4B + 4B | `header_crc32 / payload_crc32` | 头部与载荷独立 IEEE CRC-32 | 任一失配立即返回 `NPU_ERR_INVALID_ARG`（在分配任何 DMA 之前拦截） |
| `0x58..0x7F` | 40 B | `reserved[40]` | 轴 2 演进预留区（`npub_format_ver` / Multi-Entry / Section Table） | 纳入 `header_crc32` 保护范围，防未授权篡改 |

#### `> 4 GiB` 48-bit 物理基址高低拆分公式与 `mlp2_16x64x64_res.npub` 手算实例

所有非零物理地址（含 `cmd_paddr` 与 `ext_base[0..7]`）必须同时满足 **64B 缓存行对齐**（`(paddr & 0x3FULL) == 0`）与 **48-bit 寻址上限**（`paddr < 0x0001_0000_0000_0000ULL`）。由于 AXI4-Lite 控制面寄存器宽度为 32-bit，`csu_mmio_helper.c` 将每个 48-bit `uint64_t paddr` 严格拆分为低 32 位与高 16 位依次写入：

$$\text{REG\_LO} = \text{uint32\_t}(\text{paddr} \mathbin{\&} \text{0xFFFF\_FFFF}), \qquad \text{REG\_HI} = \text{uint32\_t}((\text{paddr} \gg 32) \mathbin{\&} \text{0x0000\_FFFF})$$

以加载 `verif/e2e/fixtures/mlp2_16x64x64_res.npub`（2 层残差 INT8 MLP：两层矩阵乘维度均为 `(M, K, N) = (16, 64, 64)`，层间中间激活 `H[16, 64]` 在片上 `L1[0x1000]` 直接常驻级联故 `arena_size = 0 B`；`cmd_size = 52 × 8 B = 416 B` 按 64B 向上圆整分配 `(416 + 63) & ~63 = 448 B`；`wgt_size = 2 × (4,096 B 分形权重 + 256 B INT32 Bias) = 8,704 B` 恰好 `136 × 64 B` 对齐；输入 `X[16, 64] = 1,024 B`，输出 `Y[16, 64] = 1,024 B`）并分配在 `> 4 GiB` 高位物理基址 `0x000F_1234_0000` 为例，加载后 8 槽重定位精确拆分值如下：

**表 3-4：`EXT_BASE_0..7` 跨团队槽位 ABI、生命周期与 `> 4 GiB` 高位地址重定位手算实例**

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

## 第四章（专章三）：ARM PS–PL 非一致性 DMA 缓存维护、无环锁序、KV260 6 项硬自检清单与 `strict_cache=1` 毒化验证

### 4.1 问题定义（大白话物理痛点与精确 I/O）

为什么在 Mac 电脑上跑得 100% 正确的程序，一烧到 KV260 ARM64 真板上就可能算出乱码，甚至刚运行就瞬间弹出 **`SIGILL`（非法指令崩溃）**？

可以用一个最朴素的物理场景秒懂根因：**把 ARM CPU 想象成一位习惯在自己书桌草稿纸（L1/L2 Write-Back 高速缓存）上记账的会计，把 DDR4 内存条想象成大楼底层的总档案柜，而 NPU 硬件是直接去底层总档案柜搬资料干活的车间**。在 Kria KV260（Zynq UltraScale+ MPSoC）上，为了换取高带宽，PL 侧 NPU 的 128-bit AXI4 主端口接的是非一致性通道 **`S_AXI_HP0_FPD`**——它**完全绕过** ARM 处理器内部的缓存侦听器（SCU，Snoop Control Unit），直通底层 DDR 控制器！由此引爆三大实板陷阱：

1. **H2D 漏刷 `CLEAN`（会计没交草稿，车间拿了旧纸）**：CPU 把指令流和输入张量写进 `cpu_vaddr` 后，最新字节还留在 ARM 私有 L1/L2 脏缓存行里没回写 DDR4。NPU `TMA_LOAD_2D` 直读底层 DDR4 拿到的是未初始化垃圾值——指令段漏刷当场报 `ILLEGAL_INSN`，输入段漏刷直接算错结果！
2. **D2H 漏刷 `INVALIDATE`（车间交了新表，会计仍看旧草稿）**：NPU `TMA_STORE_2D` 把正确输出写回了底层 DDR4，但 ARM CPU 缓存里还留着推理前的旧哨兵值（或硬件预取器投机加载的旧行）；CPU 读 `out_buf.cpu_vaddr` 直接命中旧缓存，对真实硬件结果视而不见！
3. **缓存行伪共享与 ARMv8 用户态 `DC IVAC` 越权崩溃**：CPU 缓存按 **64 字节（Cache Line）** 为最小单位整体刷洗。如果 DMA 缓冲没按 64B 对齐，与相邻普通变量挤在同一条 64B 纸上，作废缓存会把邻居尚未落盘的修改一并抹掉！更隐蔽的是，ARMv8-A 架构规定纯作废指令 **`DC IVAC` 仅限内核态（EL1）使用**，一旦在用户态（EL0）执行内联汇编 `dc ivac`，CPU 硬件当场抛出 **`SIGILL`** 杀死进程！

- **本专章精确 I/O 边界**：
  - **输入**：DMA 缓冲区描述符 `npu_dma_buf_t`、同步方向 `npu_cache_dir_t`（`NPU_CACHE_CLEAN = 0`、`NPU_CACHE_INVALIDATE = 1`、`NPU_CACHE_CLEAN_INVAL = 2`），以及多线程并发环境下的后端上下文。
  - **输出**：在 KV260 上保证 ARM L1+L2 缓存与物理 DDR4 严格方向一致且多线程零死锁；在 Mac Verilator `SimBackend(strict_cache=1)` 下无需真板即可 **100% 前置抓获任何漏调 H2D `CLEAN` 或 D2H `INVALIDATE` 的缺陷**。

### 4.2 业界竞分与我方环境异同剖析

**表 4-1：异构 SoC（ARM + NPU/FPGA）DMA 缓存一致性三大实现流派对比**

| 技术流派 | 实现机制 | 优势 | 真实性能 / 稳定性代价与我方取舍 |
| :--- | :--- | :--- | :--- |
| **1. 全程非缓存映射**<br>（`O_SYNC` / `dma_alloc_coherent` Uncached） | 将 CMA 物理内存以 `Normal Non-Cacheable` 或 `Device` 页属性映射到用户态 | 免除显式 Clean/Invalidate，不会出现脏 Cache | **淘汰**：CPU 对非缓存内存无法走突发 Cache Line 读写与 SIMD 向量化，业务侧填充输入/后处理读取输出的吞吐暴跌 **`10x–20x`**，端到端延迟反被 CPU 拖垮 |
| **2. 硬件一致性端口侦听**<br>（ZynqMP `S_AXI_HPC0` + CCI-400） | PL AXI 挂接 CCI-400 侦听口，靠硬件 `AxCACHE=0xB / AxPROT` 广播侦听 APU L1/L2 | 理论上硬件自动维护一致性 | **淘汰**：CCI-400 侦听带宽受限且争抢 CPU L2 Tag 端口，Overlay 安全域配置极易踩坑；且面向低功耗 4T ASIC 时通常采用非一致性直连 NoC |
| **3. 可缓存 CMA + 显式定向刷洗**<br>（`udmabuf` 内核 DMA Sync + EL0 `DC CVAC/CIVAC`） | 用户态以 Write-Back Cached 满速读写；仅在 H2D 提交前 `CLEAN`、D2H 完成后 `INVALIDATE` | CPU 预处理/后处理享受 100% L1/L2 满带宽；按需定向刷洗开销极小 | **我方选中**：主力走 `udmabuf0` 内核态 `dma_sync_single_for_device/cpu`（覆盖全层级缓存）；小控制槽兼容 EL0 `DC CVAC / DC CIVAC + DSB SY` |

- **友商与我方环境异同（Context Delta）**：高端手机旗舰 SoC 常配备昂贵的系统级缓存（SLC）与全硬件 ACE/CHI 一致性互联，但在 Kria KV260 FPGA 与低成本 4T 端侧 ASIC 中，非一致性直连总线是面积与带宽的最优解；我方把“显式定向刷洗”彻底封进 `npu_session_run` 内部，既拿满 CPU 缓存带宽，又让客户业务层零心智负担。

### 4.3 我方融合方案：64B 强制独占、无环锁序与 `strict_cache=1` 双向毒化验证

#### （1）先看全景图：三层无环锁单行道 + 缓存双向刷洗镜像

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

#### （2）大白话拆解三大核心工程防线

1. **64B 强制地址+长度双圆整（根治伪共享，安全替代 `DC IVAC`）**：
   `npu_dma_validate_alloc` 对全后端统一强制 `eff_align = max(align, 64)` 且 `alloc_size = (size_bytes + 63) & ~63`（例如申请 `13 B` 也独占一整条 `64 B` 缓存行；ARM64 启动时经 `mrs ctr_el0` 验证 `DminLine` 为 `64 B`）。因为每块缓冲绝不和任何其他变量共用缓存行，用户态快路径用合法的 **`DC CIVAC`（Clean & Invalidate to PoC，PoC 即一致点）** 替代违禁的 `DC IVAC`，既不会触发 `SIGILL`，也绝不会误伤邻居变量，末了紧跟一条 `DSB SY` 屏障落盘。
2. **`udmabuf0` 四步非原子 `sysfs` 同步锁保护**：
   `ikwzm,u-dma-buf` 内核模块做局部刷洗需要依次往 4 个独立 `sysfs` 文件写参数：`sync_offset` → `sync_size` → `sync_direction`（`1=TO_DEVICE, 2=FROM_DEVICE`）→ `sync_for_device / sync_for_cpu`。如果两个线程没加锁并发调用，线程 B 的偏移会覆写线程 A 的偏移导致刷错内存！因此 `uio_sync_cache` 全程由 `dma_lock` 原子包裹这 4 次 `pwrite`。
3. **为什么锁序必须做成“单行道”（防同线程仿真回调死锁）？**
   想象你在 1 号窗口领了号码牌不撒手，工作人员办事中途又要求你去 1 号窗口重新领牌——立刻永久卡死！在 `SimBackend` 中，`submit_and_wait` 拿着 `hw_lock` 推动 Verilator 时钟，而 Verilator 会在**同一个线程栈内同步回调** `sim_ddr_read_cb / sim_ddr_write_cb`。如果回调敢去碰 `hw_lock`，同线程重入瞬间死锁！因此全运行时把 3 把 `pthread_mutex_t` 严锁为单向有向无环图（DAG）：

   $$\text{npu\_runtime\_ctx.submit\_lock} \;\longrightarrow\; \text{npu\_hal\_ctx.hw\_lock} \;\longrightarrow\; \text{npu\_hal\_ctx.dma\_lock}$$

   仿真 DDR 回调**只获取最下游叶节点锁 `dma_lock`（绝不反向触碰 `hw_lock` 或 `submit_lock`）**，且调用 `step_until_irq` 前绝不持有 `dma_lock`，从数学上证明同线程回调与多线程并发 **100% 零死锁**。

#### （3）`strict_cache=1` 毒化影子内存：把上板坑前置到 Mac 仿真期抓现行

在 Mac 上没有真实非一致性缓存，怎样提前确保每一处 `sync_cache` 都没漏写？`SimBackend` 开启 `strict_cache=1` 后，会故意把 CPU 看到的 `cpu_vaddr` 和 RTL 看到的 `dev_shadow` 拆成两份物理隔离的内存，并预先撒入毒化字节 **`0xA5` / `0xCD` / `0xCE`**——只有正确调用 `CLEAN` / `INVALIDATE` 才会同步两份内存：

**表 4-2：`SimBackend(strict_cache=1)` 双向毒化镜像对两类 Cache 缺陷的 100% 确定性拦截原理**

| 注入的软件缺陷场景 | `cpu_vaddr`（CPU 缓存视图）状态 | `dev_shadow`（Verilator AXI 回调读写视图）状态 | Verilator RTL 仿真可观测结果（无板即刻抓获） |
| :--- | :--- | :--- | :--- |
| **缺陷 A1：指令流 `cmd_buf` 漏调 H2D `NPU_CACHE_CLEAN`** | 已 `memcpy` 合法 64-bit 指令机器码 | 仍保持 `alloc_dma` 初始化毒化字节 **`0xA5A5_A5A5_A5A5_A5A5`** | RTL 取指读到 `0xA5...`（`CLASS=0xA` 非法类），当场拉起 **`ILLEGAL_INSN (0x02)`** 并返回 `NPU_ERR_HW_FAULT(-4)` |
| **缺陷 A2：输入张量 `in_buf` 漏调 H2D `NPU_CACHE_CLEAN`** | 已写入真实量化输入（如 `0x11` 或测试集输入） | 仍保持全缓冲 **`0xA5`**（`-91` INT8）未同步毒化值 | RTL `TMA_LOAD_2D` 全程拿 `0xA5` 参与 `MXU` 计算，输出结果与 Golden 100% 失配（补上 `CLEAN` 后立刻 0-ULP 通过） |
| **缺陷 B：输出张量 `out_buf` 漏调 D2H `NPU_CACHE_INVALIDATE`** | 推理前预填脏缓存哨兵字节 **`0xCD`**（`UT-RT-05`）或 **`0xCE`**（`TC-CPUSW-DRV-04`） | RTL `TMA_STORE_2D` 已将正确的 0-ULP 推理结果写进 `dev_shadow` | 推理完成后 CPU 读取 `out_buf.cpu_vaddr`，读出的仍是 **100% 陈旧脏字节 `0xCD / 0xCE`**！调用 `INVALIDATE` 后立即恢复 0-ULP 匹配 |

#### KV260 实板局部区间刷洗小算例（`uio_sync_cache` 双路径精确参数推导）

设 KV260 `/sys/class/u-dma-buf/udmabuf0/phys_addr` 为 `0x0000_7000_0000`（`64 MiB`），业务调用 `alloc_dma(hctx, 13, 16, &buf)` 申请尾块张量：
1. **分配阶段**：`eff_align = max(16, 64) = 64 B`，`alloc_size = (13 + 63) & ~63 = 64 B`；设 First-Fit 命中池内偏移 `rel_off = 4096`，则返回 `dma_paddr = 0x0000_7000_1000`、`size_bytes = 64`。
2. **H2D / D2H 同步阶段**：
   - **默认内核态路径**：获取 `dma_lock` → `pwrite(sync_offset_fd, "4096", 4, 0)` → `pwrite(sync_size_fd, "64", 2, 0)` → H2D 写 `sync_direction="1"` + `sync_for_device="1"`（D2H 写 `sync_direction="2"` + `sync_for_cpu="1"`）→ 释放 `dma_lock`。
   - **EL0 汇编快速路径**（`open()` 读取 `CTR_EL0` bit `[19:16] = 4` 算得 `dcache_line_bytes = 4 << 4 = 64 B`）：对区间 `[cpu_vaddr, cpu_vaddr + 64)` 按 `64 B` 步长执行 1 次 `dc cvac`（H2D）或 `dc civac`（D2H），紧跟 `dsb sy`，耗时 `< 100 ns`。

---

### 4.4 KV260 ARM64 真板 6 项硬自检清单（Bring-up 与发版强制门禁）

任何改动涉及 `sw/runtime/` 或 KV260 板级交付时，必须逐项对照下表完成 **6 项 ARM64 真板硬自检**（严禁仅凭 x86/macOS 编译通过即放行上板）：

**表 4-3：KV260 ARM64 真板 6 项硬自检清单（对齐 `npu-sw-compiler-runtime` v1.2）**

| 序号 | 硬自检项目 | 违反后的真实板级事故 | 本仓库强制工程实现与代码落点 | 自动化核验锚点 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **DMA 64B Cache Line 对齐 + 双向同步（EL0 禁 `DC IVAC`）** | 相邻变量被误抹（伪共享）；H2D 读垃圾指令/输入；D2H 读旧缓存；用户态调 `DC IVAC` 立刻触发 `SIGILL` 崩溃 | `npu_dma_validate_alloc` 强制 `64 B` 地址与长度双圆整；主力经内核 `udmabuf / dma-buf` 执行 `sync_for_device/cpu`，EL0 快路径仅限 `DC CVAC / DC CIVAC + DSB SY` | `UT-RT-05`、`UT-RT-08`、`TC-CPUSW-DRV-04` |
| **2** | **写 `DOORBELL` 前及清 `IRQ_STATUS` 后强制 `dsb sy`** | ARM64 弱内存序重排导致门铃抢跑在基址/缓存落盘之前；或清灯未落盘即返回导致伪中断风暴 | `linux_uio_backend.c` 实现 `write_barrier = __asm__ volatile("dsb sy" ::: "memory")`，由 `csu_mmio_helper.c` 在 `DOORBELL` 前与清灯/软复位边界强制插入 | `UT-RT-03`、KV260 `run_kv260_smoke.sh` |
| **3** | **MMIO 统一 `volatile` 有序访问** | GCC `-O2` 优化合并/重排或缓存轮询状态寄存器的读取，导致 `RESET_DRAIN` 轮询死循环或漏写门铃 | `linux_uio_backend.c` 读写 `/dev/uio0` 64 KB `Device-nGnRnE` 寄存器窗全部走 `volatile uint32_t *` 读写封装，绝不裸指针强转或 `memcpy` 访问 MMIO | `linux_uio_backend.c` 代码审计 + `-Wall -Wextra -Werror` |
| **4** | **全路径 48-bit `uint64_t` 物理地址防截断** | 物理地址落在 `> 4 GiB`（高 DDR 段）时被 `uint32_t` 截断踩坏低端内存或触发 `AXI_BUS_ERR` | 全链路采用 `uint64_t dma_paddr` 并强制 `paddr < (1ULL << 48)`，`csu_mmio_helper.c` 精确拆写 `LO[31:0] / HI[47:32]` | `UT-RT-03`（`0x0001_2345_6780`）、`test_drv_robustness.py`（`0x00AB_CD00_0000`） |
| **5** | **超时 / Fault 先转储 Crash Dump → 再 `CSU_SOFT_RESET` → 轮询 `IDLE` → 复跑正常 Job** | 先复位会毁灭 `fault_pc` 现场无法定位 Bug；不等 AXI 排空会锁死 ZynqMP HP 口；忘重写 `IRQ_ENABLE=0x7F` 会令后续任务永久静音 | `csu_mmio_helper.c` 严格执行“先快照 `fault_pc/irq_status/PMU` → 单一 RW1C → 软复位轮询 `STATE==IDLE` → 重配 `0x7F`”，详设见第五章 §5.3 | `UT-RT-04`、`test_drv_robustness.py`（5 类 RTL 异常自愈续跑） |
| **6** | **无环锁序（`submit_lock → hw_lock → dma_lock`）** | `udmabuf0` 4 文件 sysfs 并发覆盖刷错地址；多线程提交乱序；`SimBackend` 同线程 DDR 回调重入死锁 | 全仓 3 把互斥锁严格遵循单向 DAG 顺序（见图 4-1），严禁任何底层回调逆向取锁 | `UT-RT-07`、并发与同线程回调静态审计 |

---

## 第五章（专章四）：门铃提交、中断等待、Fault 先转储后复位自愈与 `< 5 us` `seq_pos` 动态控制槽热路径

### 5.1 问题定义（大白话物理痛点与精确 I/O）

把 `.npub` 加载好、缓存刷干净之后，真正把芯片“按响开工”并安全收回结果，在物理硬件上还藏着四个极易翻车的微秒级细节：

1. **为什么写完门铃（`DOORBELL`）前必须插 `dsb sy` 屏障？**
   现代 ARM64 CPU 为了追求高吞吐，内部像一条允许快车超车的立交桥（弱内存序 Weakly-Ordered Memory）：程序代码虽然按顺序先写了 16 个基址寄存器、又刷了输入数据缓存，最后才写 `CORE0_DOORBELL = 1`，但在芯片片上总线上，“普通内存刷盘”和“外设寄存器写入”走的是不同延迟的通路——如果没有全系统路障，最后这句“按门铃”完全可能超车抢先抵达 NPU！NPU 一听到门铃立刻冲出去取指，结果 DDR 里的新数据还没落盘、基址寄存器还是上一帧的旧值，瞬间引发随机算错或非法指令！**`dsb sy`（Data Synchronization Barrier - Full System）就是一条硬路障：强制 CPU 停在原地，直到前面所有的缓存刷洗、基址写入和中断使能全部彻底抵达终点，才放行最后一声门铃**。同理，清完 `IRQ_STATUS` 后加屏障可防止中断线尚未拉低就退出处理引发二次伪中断。
2. **为什么必须在按门铃前先解除中断屏蔽（`uio_arm_irq`），而不是按完门铃再去等？**
   小尺寸算子在 100 MHz–1 GHz NPU 上只需几微秒就算完并拉高硬件中断线 `irq_out`。如果软件在按完门铃**之后**才向 `/dev/uio0` 写 `1` 打开 GIC 中断掩码，硬件中断很可能早已一闪而过被丢掉，导致主控 CPU 在 `poll()` 里白白死等到 5 秒超时！
3. **为什么发生硬件 Fault / 超时后，必须“先拍案发现场（Crash Dump）再排空复位”，而不是一报错就立刻按复位键？**
   如果一检测到故障就立刻写 `CSU_SOFT_RESET`，硬件里的 `CUR_PC (fault_pc)`、`IRQ_STATUS` 和 5 管道 `PIPE_BUSY` 会被当场清零，现场灰飞烟灭，研发人员永远查不出是第几条指令、哪个算子出的错！另一方面，如果硬件内部还有在途的 AXI4 读写突发没收完回应就硬切总线，ZynqMP PS 侧的 `S_AXI_HP0` 控制器会因协议违例永久锁死（只能拔电源重启）；而且全局软复位会把 `CSU_IRQ_ENABLE` 清零成 `0x0`，驱动复位后若忘记重写回 `0x7F`，下一笔合法推理将永远收不到中断！
4. **LLM Decode 每生成一个 Token 都要改 `seq_pos`，怎样做到 `< 5 us` 极速注入？**
   无核内 SU 架构下，LLM Decode 每生成 1 个新 Token 都要递增 `seq_pos` 并绑定 Paged KV-Cache 页表。如果每一步都由 CPU 重编译或改写整段指令流再刷全段指令 Cache，软件税会高达 `> 100 us`，直接拖垮端侧 Token/s 吞吐。

- **本专章精确 I/O 边界**：
  - **输入**：`npu_job_desc_t`、`seq_pos`（含可选 Paged KV 页表基址与 `max_seq_len` 上界）以及底层 `csu_mmio_ops_t` 6 回调适配表。
  - **输出**：精确保序的 MMIO 写入序列、`< 5 us` 的 Host `seq_pos` 更新与越界防护、无竞态中断唤醒、**先转储 Crash Dump 后排空复位**的 6 类异常自愈闭环，以及 100% 恢复健康态可立即续跑合法 `.npub` 的硬件设备。

### 5.2 业界竞分与我方环境异同剖析

**表 5-1：任务提交同步、硬件异常恢复与动态标量传参技术方案对比**

| 子维度 | 备选方案 A（粗糙原型常见做法） | 我方工业级方案 B（`csu_mmio_helper.c` + `npu_runtime.c`） | 定量收益与可靠性差距 |
| :--- | :--- | :--- | :--- |
| **任务完成同步** | 用户态 `while(1)` 死循环轮询 `CSU_IRQ_STATUS` | **门铃前预武装 `uio_arm_irq` + `CLOCK_MONOTONIC` 剩余截止时间 `EINTR` 安全 `poll(POLLIN)`**（仿真走 `step_until_irq`） | KV260 等待期 ARM CPU 占用率降至 **`~0%`**（唤醒延迟 `~12 us`），且被 Linux 信号打断后绝不误报超时或重置计时 |
| **硬件故障恢复** | 报错退出进程或直接硬复位，丢弃现场甚至锁死 AXI 总线 | **先转储 Crash Dump（`fault_pc`/算子反查/`irq_status`/PMU）→ 单一 RW1C → 写 `CSU_SOFT_RESET` → 轮询 `RESET_DRAIN` 回 `IDLE` → 重配 `IRQ_ENABLE=0x7F`** | 现场 100% 留存且进程内毫秒级无损自愈（Verilator `K0=8/2` 实测全部故障后立即续跑 MLP **0-ULP 恢复成功**，0 AXI 协议违例） |
| **动态 `seq_pos` 传参** | 运行时在 Host 侧搜索替换机器码中的 `MOVI` 立即数并重刷整段 `cmd_buf` | **固定 64B `EXT_BASE_3` 控制槽（`npu_ctrl_slot_t`）单缓存行写入 + 越界防护 + 核内 ISA 合规 3 步加载入 `S_k`** | 指令流 100% 保持只读；Host 侧每次仅刷 1 条 64B Cache Line，实测单步平均注入与提交开销 **`< 5.0 us`** |

- **友商与我方环境异同（Context Delta）**：带片上嵌入式 MCU 固件的商业 NPU（如部分车载/手机大核）通常把故障转储和看门狗恢复交给片上协处理器；我方因为极致精简砍掉了片上 MCU，因此把“门铃前保序 + 故障先转储后排空复位 + `< 5 us` 控制槽注入”全部收口在 `csu_mmio_helper.c` 与 `npu_runtime.c` 中，用不到 300 行确定性 C 代码换取同等工业级可靠性。

---

### 5.3 核心握手时序图与“先转储 Crash Dump → 再排空复位”铁律

```mermaid
sequenceDiagram
    participant APP as 客户进程 / npu_session_run
    participant HAL as csu_mmio_helper + Backend
    participant CSU as Global CSU 与 NPU Core

    APP->>HAL: 1. 越界校验并写 ctrl_slot.seq_pos + sync_cache(ctrl_slot 与 in_buf, CLEAN)
    APP->>HAL: 2. submit_and_wait(job, &res) [持 submit_lock -> hw_lock]
    HAL->>CSU: 3. MMIO 写 EXT_BASE0..7_LO/HI (0x0100..0x013C) 与 CMD_BASE/LEN (0x0040..0x0048)
    HAL->>CSU: 4. 清残灯 + 写 CSU_IRQ_ENABLE=0x7F (0x0014) + uio_arm_irq(write 1)
    HAL->>HAL: 5. 硬件全系统写屏障 write_barrier (ARM64: dsb sy)
    HAL->>CSU: 6. MMIO 写 CORE0_DOORBELL = 1 (0x004C)
    CSU-->>CSU: 门铃清零 EVT/Loop/PERF -> 异步 5 管道执行
    CSU-->>HAL: 7. 拉高 irq_out (ALL_DONE=0x01 或 FAULT=0x02..0x40)
    HAL->>CSU: 8. 先转储 Crash Dump 快照 (IRQ_STATUS / CORE_STATUS fault_pc / COMP_CODE / PERF)
    HAL->>CSU: 9. 单一所有权 RW1C: 写回原值 CSU_IRQ_STATUS = irq_st + dsb sy
    alt 存在 FAULT 位 (bits[6:1] != 0) 或 wait_irq 超时
        HAL->>CSU: 10a. 再写 CSU_SOFT_RESET=0x80000000 -> 轮询 STATE==IDLE 排空 AXI -> 重配 IRQ_ENABLE=0x7F
        HAL-->>APP: 返回 NPU_ERR_HW_FAULT(-4) 或 NPU_ERR_TIMEOUT(-5) + 完整 Crash Dump (fault_pc)
    else 正常完成 (ALL_DONE == 1)
        HAL-->>APP: 10b. 返回 NPU_OK(0) + 完整 PMU 5 管道周期账本
        APP->>HAL: 11. sync_cache(out_buf, INVALIDATE) [释放 submit_lock]
    end
```

**图 5-1：`npu_session_run` 门铃提交、中断回收与“先转储 Crash Dump 后排空复位”故障自愈时序图**

对照图 5-1，提炼出**不可颠倒的四大核心握手不变量**：
1. **门铃前四步严格保序（步骤 1–6）**：写 `ctrl_slot` 与输入 `CLEAN` → 写满 `EXT_BASE[0..7]` 与 `CMD_BASE/LEN` → 清残灯、写 `CSU_IRQ_ENABLE = 0x7F` 并**在按门铃前**调用 `uio_arm_irq` 解除 GIC 屏蔽 → 执行 `dsb sy` 全系统写屏障后按响 `CORE0_DOORBELL = 1`。
2. **单一所有权 `RW1C`（步骤 9）**：仅将步骤 8 读出的锁存位 `irq_st` 原值写回 `CSU_IRQ_STATUS`（绝不盲写全 `1`），写后保序落盘，彻底杜绝双清或误抹新中断。
3. **Fault / 超时“先转储后复位”五步铁律（步骤 8 → 9 → 10a）**：绝不允许在读取故障现场前触发复位，具体采集字段与自愈验收标准见下表 5-2。
4. **`< 5 us` `EXT_BASE_3` 动态控制槽与越界防护（步骤 1）**：`npu_ctrl_slot_t` 严格占满单条 64B Cache Line（`seq_pos[4B] + max_seq_len[4B] + kv_page_tbl_paddr[8B] + reserved[48B]`）。当模型绑定了 KV-Cache（`max_seq_len > 0`）时，Host 侧入口先做越界防护断言 `seq_pos < max_seq_len` 拒绝非法越界位置；随后更新 `seq_pos`（及 Paged KV 页表物理基址）并仅刷 1 条 64B Cache Line，核内指令流按冻结 ISA v1.0 标准 3 步读取：`TMA_LOAD_2D(EXT_BASE_3 → L1_ctrl)` → `SET/WAIT_EVENT(Pipe 0 → Pipe 4)` → `VEC_ADD(DST=S_k, SRC0=S0, SRC1=L1_ctrl, len=1)` 即可把动态 `seq_pos` 装入标量寄存器 `S4..S255`。

**表 5-2：Fault / 超时“先转储 Crash Dump → 再排空复位 → 复跑正常 Job”五步铁律与现场字段表**

| 阶段顺序 | 强制动作 | 采集 / 写入的精确硬件寄存器与软件信息 | 顺序不可颠倒的物理理由 |
| :---: | :--- | :--- | :--- |
| **第 1 步** | **先冻结转储 Crash Dump** | 读取 `CSU_IRQ_STATUS`（故障位图）、`CORE0_STATUS`（`[31:30]` 核状态 + `[29:0] fault_pc`）、`CORE0_COMP_CODE`、`CSU_PERF_CYCLE_LO/HI` 与 `PIPE_BUSY[0..4]`；结合 `.npub` 可剥离 `--emit-debug` 符号段或 `npuc disasm` 将 `fault_pc` 反查至具体算子与指令 | 一旦先写软复位，片内状态机与 `CUR_PC / PERF` 会被清零，导致案发现场永久丢失 |
| **第 2 步** | **单一所有权 `RW1C` 清灯** | 仅向 `CSU_IRQ_STATUS (0x0010)` 写回第 1 步读出的原值 `irq_st` + `dsb sy` | 精确拉低本次故障挂起的中断线，避免与后续复位阶段中断混淆 |
| **第 3 步** | **发 `CSU_SOFT_RESET` 并轮询排空** | 写 `CSU_SOFT_RESET (0x0018) = 0x8000_0000` + `dsb sy`；每隔 `10 us`（Sim 推进 `10 cycles`）轮询 `CORE0_STATUS[31:30]` 由 `RESET_DRAIN (2'b01)` 回落至 **`IDLE (2'b00)`**（最多 100 ms） | 硬件复位排空协议确保在途 AXI4 突发收齐全部 `RVALID/BVALID` 后才彻底释放复位，防止 ZynqMP `S_AXI_HP0` 协议违例挂死 |
| **第 4 步** | **清残灯并强制重配 `IRQ_ENABLE`** | 读清复位期可能残留的 `CSU_IRQ_STATUS`，并**强制重写 `CSU_IRQ_ENABLE (0x0014) = 0x7F`** | 硬件 `GLOBAL_RST` 会将中断使能寄存器复位归零为 `0x0`；漏写将导致下一笔正常任务永久静音超时 |
| **第 5 步** | **返回诊断码并验证复跑正常 Job** | 向调用方返回 `NPU_ERR_HW_FAULT(-4)` 或 `NPU_ERR_TIMEOUT(-5)` 附带 `out_res` 完整现场；下一笔正常 `.npub` 提交必须无需重启进程直接返回 `NPU_OK` 且 0-ULP 正确 | 验证“故障只杀坏任务、不杀硬件和进程”的商用韧性闭环 |

`csu_mmio_helper.c` 中固化上述五步铁律与门铃保序的核心控制骨架如下（12 行概念伪码）：

```text
write_ext_bases_and_cmd_lo_hi(ops, priv, job)          // 0x0100..0x013C & 0x0040..0x0048 (48b 拆 LO/HI)
clear_stale_irq_and_write(CSU_IRQ_ENABLE, 0x7F)        // 门铃前开启全部 7 类中断位
if (ops->arm_irq) ops->arm_irq(priv)                   // UIO: write(uio_fd, &1, 4) 预开 GIC SPI 89
ops->write_barrier(priv); mmio_w32(CORE0_DOORBELL, 1u) // ARM64 dsb sy 屏障后按响门铃点火
wait_rc = ops->wait_irq(priv, eff_timeout_ms)          // UIO: 单调时钟 EINTR 安全 poll; Sim: step_until_irq
irq_st  = snapshot_crash_dump_and_pmu(out_res)         // Step 1: 软复位前先转储 fault_pc / irq_st / PMU
if (irq_st != 0) mmio_w32(CSU_IRQ_STATUS, irq_st)      // Step 2: 唯一所有权精确 RW1C 清灯
if (wait_rc == NPU_ERR_TIMEOUT || (irq_st & 0x7Eu) != 0u) {
    csu_helper_soft_reset(ops, priv, job->core_mask)   // Step 3-4: 软复位 -> 等 AXI 排空回 IDLE -> 重配 0x7F
    return (wait_rc == NPU_ERR_TIMEOUT || irq_st == 0x40u) ? NPU_ERR_TIMEOUT : NPU_ERR_HW_FAULT
}
```

---

### 5.4 `Global CSU` 全量 MMIO 寄存器语义表

**表 5-3：`Global CSU` 全量 MMIO 寄存器与 `3.3` 驱动访问语义速查表（派生自 `npu_isa_v1.h`，基址 `0xA000_0000`）**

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

---

### 5.5 端到端具象走查：一次完整 2-Layer MLP `.npub` 推理（正常完成 + 异常自愈双分支）

对照图 5-1 的 11 步时序与第三章表 3-4 的真实模型实例 `mlp2_16x64x64_res.npub`（两层矩阵乘维度均为 `(M, K, N) = (16, 64, 64)`，共 52 条 64-bit 指令即 `cmd_len_bytes = 416 B = 0x1A0`，分配于 `> 4 GiB` 高位物理基址 `0x000F_1234_0000` 起），追踪业务线程调用 `npu_session_run(model, &in_buf, &out_buf, /*seq_pos=*/7, &res)` 时各阶段的真实 C 结构体内存实例与 MMIO 寄存器序列：

1. **阶段 0（加载就绪：`npub_loader.c` → `npu_model_load` 内存实例）**：
   - 解析并双 CRC-32 验真后的 `npub_header_t` 实例：`{magic="NPUB", isa_major=1, isa_minor=0, req_cap_mask=0x1, cmd_offset=128, cmd_size=416, wgt_offset=576, wgt_size=8704, const_offset=9280, const_size=0, arena_size=0, kv_size=0}`；
   - 常驻分配并完成加载期 `NPU_CACHE_CLEAN` 后的 `npu_model_t` 实例：`{has_cmd=true, cmd_buf={dma_paddr=0x000F_1234_0000, size_bytes=448}, has_wgt=true, wgt_buf={dma_paddr=0x000F_1234_2000, size_bytes=8704}, has_arena=false, has_kv=false, has_ctrl_slot=true, ctrl_slot_buf={dma_paddr=0x000F_1234_6000, size_bytes=64}, has_const=false}`。
2. **阶段 A（对应图 5-1 步骤 1–2：`npu_runtime.c` Host 控制槽更新、Cache 准备与 `npu_job_desc_t` 组装，`t = 0.0 ~ 1.4 us`）**：
   - 加锁 `submit_lock`；向 `model->ctrl_slot_buf.cpu_vaddr`（物理地址 `0x000F_1234_6000`）写入 64B `npu_ctrl_slot_t` 实例：`{seq_pos=7, max_seq_len=0, kv_page_tbl_paddr=0x0, reserved={0}}`（前 16 字节十六进制为 `07 00 00 00  00 00 00 00  00 00 00 00 00 00 00 00`）；
   - 依次执行 `sync_cache(ctrl_slot_buf, NPU_CACHE_CLEAN)`（刷 1 条 64B Cache Line）与 `sync_cache(in_buf, NPU_CACHE_CLEAN)`（刷 `1,024 B = 16` 条 Cache Line）；
   - 组装下发给 `NpuHal` 的 `npu_job_desc_t` 实例：`{core_mask=0x1, cmd_paddr=0x000F_1234_0000, cmd_len_bytes=416, ext_base={0x000F_1234_2000, 0, 0, 0x000F_1234_6000, 0x000F_1234_8000, 0x000F_1234_A000, 0, 0}, timeout_ms=5000}`。
3. **阶段 B（对应图 5-1 步骤 3–6：`csu_mmio_helper.c` MMIO 序列下发与门铃点火，`t = 1.4 ~ 3.2 us`）**：
   - 加锁 `hw_lock`；向 `0x0100..0x013C` 连续写入 16 个 32-bit 字（如 `MMIO[0x0100]=0x12342000, MMIO[0x0104]=0x0000000F` ... `MMIO[0x0128]=0x1234A000, MMIO[0x012C]=0x0000000F`，未用槽 `1/2/6/7` 写 `0`）；
   - 向 Core 0 命令寄存器写入：`MMIO[0x0040] = 0x12340000`（`CMD_BASE_LO`）、`MMIO[0x0044] = 0x0000000F`（`CMD_BASE_HI`）、`MMIO[0x0048] = 0x000001A0`（`CMD_LEN = 416 B`）；
   - 读 `MMIO[0x0010]` 得 `0x0`（无残灯）→ 写 `MMIO[0x0014] = 0x0000007F`（全开 7 类中断）→ `write(uio_fd, &1, 4)` 预开 GIC SPI 89 → 执行 ARM64 **`dsb sy`** → 写 `MMIO[0x004C] = 0x00000001` 按响门铃。
4. **阶段 C1（对应图 5-1 步骤 7–9, 10b–11：正常完成与 `PHYS_K0=8 vs 2` 实测 SSOT 周期溯源）**：
   - 硬件执行完第 51 号指令 `HALT(notify_host=1, code=0)` 拉高 `irq_out`，`poll(/dev/uio0)` 唤醒并 `read` 消费中断计数；
   - 溯源 `arch/configs/npu_sku_params.jsonc` 物理规格（`CSU_SKU_GEOM = 0x1040_0448`）：`GEN1_4T` 配备 `axi_data_bits = 256`（`32 B/cyc`）与 `phys_k0 = 8`（折叠比 $F_K = K_0/\text{phys\_k0} = 1$），而 `KV260_ITER1_K2` 配备 `axi_data_bits = 128`（`16 B/cyc`）与 `phys_k0 = 2`（折叠比 $F_K = 8/2 = 4$）。本模型两层 `(16, 64, 64)` 经片上 `L1[0x1000]` 级联省去中间激活 `2,048 B` DDR 往返后，总计读取 `1,024 B (X) + 8,704 B (W1,B1,W2,B2) + 1,024 B (X_res) = 10,752 B`（对应 `GEN1_4T` `336` 拍 256b 数据节拍 vs `KV260` `672` 拍 128b 节拍），写出 `1,024 B (Y)`（`32` 拍 vs `64` 拍）；
   - 驱动一次性读出快照寄存器，产出最终 `npu_job_result_t` 内存实例：
     - 在 **`SimBackend(PHYS_K0=8)`** 上：`res = {total_cycles=612, pipe_busy={152, 68, 128, 134, 0}, comp_code=0x0000, irq_status=0x01, fault_pc=51}`；
     - 在 **`SimBackend(PHYS_K0=2)` / KV260 实板** 上：`res = {total_cycles=1496, pipe_busy={152, 68, 512, 134, 0}, comp_code=0x0000, irq_status=0x01, fault_pc=51}`——其中两层共 `2 × (1×8×4) = 64` 个 `16×8×16` 微块的 `pipe_busy[2]`（`MXU` 活跃拍）随 $F_K = 4$ 从 $64 \times 2 = 128$ 线性扩展至 $64 \times 8 = 512$ 拍（叠加 128-bit AXI 带宽折半使总周期从 `612` 增至 `1,496` 拍），而 **`out_buf` 1,024 字节输出张量与 `PHYS_K0=8` 及 `PVBackend` 100% 逐字节（0-ULP）相等**；
   - 驱动写 `MMIO[0x0010] = 0x00000001` 完成唯一 RW1C 清灯 → 释放 `hw_lock` → 执行 `sync_cache(out_buf, NPU_CACHE_INVALIDATE)`（刷 `1,024 + 64 = 1,088 B`）→ 释放 `submit_lock` 返回 `NPU_OK(0)`。
5. **阶段 C2（对应图 5-1 步骤 8–9, 10a：故障分支——若第 12 条指令被注入非法 Opcode）**：
   - Core Frontend 在 `PC = 12` 捕获译码错误并立即拉高 `irq_out`；
   - **先转储 Crash Dump**：驱动读出 `MMIO[0x0010] = 0x00000002`（`ILLEGAL_INSN`）、`MMIO[0x0050] = 0xC000_000C`（`STATE=FAULT(3), CUR_PC=12`），锁存诊断实例 `res = {total_cycles=15, pipe_busy={12, 0, 0, 0, 0}, comp_code=0x0000, irq_status=0x02, fault_pc=12}`（供 `npuc disasm` 反查第 12 条指令）；
   - **再清灯与排空复位**：写 `MMIO[0x0010] = 0x00000002` 清灯 → 自动调用 `csu_helper_soft_reset`：写 `MMIO[0x0018] = 0x8000_0000`（`GLOBAL_RST`）→ 轮询 `MMIO[0x0050]` 观察 `[31:30]` 由 `2'b01`（`RESET_DRAIN` 排空在途 AXI 取指突发）变为 `2'b00`（`IDLE`）→ **重写 `MMIO[0x0014] = 0x0000007F`** 恢复中断使能 → 向上层返回 `NPU_ERR_HW_FAULT(-4)`。此时客户进程无需重启，下一行代码再次提交合法 `mlp2_16x64x64_res.npub` 立即返回 `NPU_OK` 且结果 0-ULP 正确。

---

## 第六章：硬件变更对 Host Runtime 影响清单、已知局限与全栈验收矩阵

### 6.1 硬件变更对 Host Runtime 影响清单（对齐 `docs/project_plan.md` 表 2-2）

在芯片微架构持续做面积/主频/吞吐（PPA）优化的过程中，Host Runtime 坚持**“不偷窥核内微架构”**的隔离原则：90% 的芯片内部改动（数组折叠、流水级拆拍、SRAM 换宏、核内事件/循环槽）被编译器和硬件只读寄存器屏蔽在 `.npub` 与核内，对 `sw/runtime/` 属于 **L0 零代码影响**；只有触及 **`Global CSU` MMIO / 中断 / `EXT_BASE` 外部接口或 Gen-2 多核提交协议**的变更，才落入 `3.3` 的 L1–L2 联动半径：

**表 6-1：硬件微架构与 PPA 变更对 `3.3 Host Runtime & NpuHal` 的量化影响清单（映射 `project_plan.md` 表 2-2）**

| 硬件变更维度（对应 `project_plan.md` 表 2-2 序号） | 对 `3.3` 耦合级别 | `sw/runtime/` 受影响范围 | 隔离机理与同步改造成本 |
| :--- | :---: | :--- | :--- |
| **`PHYS_K0` 折叠（`8/4/2`）、`L1` 容量（`256→512 KB`）、AXI 位宽（`128→256b`）、主频**（表 2-2 #1） | **L0 · 零影响** | **0 行代码变动** | 硬件通过只读 `CSU_SKU_GEOM` 动态自报规格，`.npub` 与 Runtime 100% 透明通用，仅 PMU `total_cycles` 自动如实反映 |
| **核内算术/访存流水级数（`mac_pe` 3 级、`TMA` 16-Outstanding、`PPU` 3 级、`IBUF_A` 换宏）**（表 2-2 #2, #6） | **L0 · 零影响** | **0 行代码变动** | 纯核内微架构优化，不改变任何 `Global CSU` 控制面或外部内存语义 |
| **核内 `PPU` 级序、`LUT_SRAM / SFU`、`L1 4-BG / pp_xor`、`16×8×16` 阵列与 6D 分形、核内 Event/Loop/AGU**（表 2-2 #4, #5, #7, #8, #9） | **L0 · 零影响** | **0 行代码变动** | 全由 `3.1` 算子库与 `3.2` 编译器静态消化在 `.npub` 指令与分形权重中，Runtime 仅做透明搬运 |
| **新增正交数据类型（`UINT8 / W4A8 / FP16 / BF16 / FP8`）**（表 2-2 #3） | **L1 · 极低（仅 SSOT 位图）** | 自动派生 `npu_isa_v1.h`（逻辑 **0 修改**） | `npub_loader.c` 采用通用位图包含校验 `(req_cap_mask & ~hw_caps.cap_mask) == 0`，新增能力位零逻辑返工；I/O 字节数由业务层与 `.npub` 元数据透传 |
| **`Global CSU` MMIO 偏移/位域、IRQ 中断位、`EXT_BASE[0..7]` 槽位或 48-bit 地址宽度变更**（表 2-2 #10） | **L1–L2 · 中高（须四方联签）** | `csu_mmio_helper.c`、`npu_runtime.c`、`linux_uio_backend.c`、`.dtsi`、`npu_sim_bridge.h` | **~2–5 天**：必须走 `G1.5 ECO` 联签，同步更新 `4.1 SimBackend` 与 `4.4 Sys QA`，并严守三轴语义化版本与 C ABI `struct_size` 前向兼容 |
| **Gen-2 多核集群（`core_mask` 多核门铃、`CMD_BASE[0..3]`、`Shared L2`、`BARRIER` 故障态）**（表 2-2 #10） | **L1–L2 · 中高（演进扩展）** | `npu_hal.h / npu_runtime.h`、`csu_mmio_helper.c`、`LinuxAccelDrmBackend` | 增量扩展 `npu_job_desc_t` 多核指令基址与 `fault_pc[0..3]` 采样；对 Gen-1 单核 `core_mask=0x1` 保持 100% 二进制前向兼容 |

---

### 6.2 设计边界、显式取舍与当前已知局限（Known Limitations & Non-Goals）

为确保架构评审仅凭本文档即可一目了然核查方案边界与分阶段取舍（Rule 11），下表显式列出 `3.3` 当前已冻结实现与后续迭代计划补齐的 6 项边界：

**表 6-2：`3.3 Host Runtime & NpuHal` 分阶段设计边界与当前已知局限清单**

| 编号 | 领域 | 当前 `Iter-1` 实现边界 / 已知局限 | 显式工程取舍理由与后续闭环迭代 |
| :---: | :--- | :--- | :--- |
| **`KL-RT-01`** | **同步 vs 异步提交** | `Iter-1` `npu_hal_ops_t` 仅暴露同步阻塞 `submit_and_wait`；暂未开启 `submit_async`（`fence`）与 `import/export_dmabuf` 零拷贝句柄导入 | 先用同步最小原语闭环单核三端 Bit-Exact 与异常自愈；`Iter-2B` 在 `npu_runtime.h` 以兼容超集增量开放异步 `Stream / Fence` 与 `DMA-BUF` 导入 |
| **`KL-RT-02`** | **单租户 UIO vs 多租户安全** | `LinuxUioBackend` 仅支持特权单进程调试，不含 IOMMU 隔离、内核命令流 `G0` 复核及 `SIGKILL` 僵尸回收与片上清零 | 避免在早期 RTL 高频迭代期引入重型内核态开发税；量产期按第二章 §2.5 在 `NpuHal` 下无缝切换 `drivers/accel/` DRM 后端（上层 `core/` 0 重写） |
| **`KL-RT-03`** | **三轴版本兼容的轴 2 / 轴 3** | `Iter-1` `npub_loader.c` 已全量落地轴 1（`isa_major + req_cap_mask`）与双 CRC32；轴 2 扩展 `Section Table / Multi-Entry / --emit-debug` 与轴 3 `struct_size` 尚未激活 | `Iter-1` 仅单子图静态模型；`Iter-2B` 接入 LLM Prefill/Decode 多入口、可剥离符号反查与 `npu_runtime.h` 时同步激活（兼容 `Iter-1` 格式版本 0） |
| **`KL-RT-04`** | **CPU Fallback 与 Chrome Trace** | 当前 `sw/runtime/core/` 尚未落地 Host CPU Fallback 算子（如视觉 NMS）与 Chrome Trace JSON 导出器 | `Iter-1` 2-Layer MLP 全图 100% 落 NPU；`Iter-2A` 补齐 `cpu_fallback.c`（NMS），`Iter-2B` 补齐 `pipe_busy[5]` / Cache / Fallback Chrome Trace 回灌校准 `3.2b` |
| **`KL-RT-05`** | **推理框架生态隔离** | `llama.cpp` / ONNX Runtime EP / vLLM 薄适配层尚未编码 | 架构红线规定上述框架适配严格归属 `sw/runtime/frameworks/` 可选目标，永不反向污染核心 `libnpu_runtime` 零第三方依赖基线（`Iter-2B/3B` 按需挂载） |
| **`KL-RT-06`** | **单核 vs Gen-2 四核集群** | 当前 `csu_mmio_helper.c` 仅配置与轮询 `CORE0`（`core_mask = 0x1`） | 对齐 Gen-1 4T 单核硬件；`Iter-3B` Gen-2 20T 四核集群时按循环展开 `CORE0..3` 并保持单核 `.npub` 零修改兼容 |

---

### 6.3 白盒自测与全栈三端 Bit-Exact 交叉验收矩阵

`sw/runtime/` 的代码质量由两层独立验证共同锁死：第一层是 `3.3` 目录内的纯 C/C++ 白盒单测套件 `make -C sw/runtime test`（不依赖 RTL 编译环境即可秒级跑完 9 大组边界与错误注入单测及 CLI 自检）；第二层是与 `4.1` Verilator RTL、`4.4` 端到端系统 QA 及 `2.3` KV260 实板联动的全栈交叉验收。

**表 6-3：`3.3` 模块级白盒单测矩阵（`sw/runtime/tests/test_runtime_unit.cpp` + `Makefile test`）**

| 用例编号 | 被测子模块 | 核心覆盖场景与负面边界注入 | 硬断言门禁 |
| :--- | :--- | :--- | :--- |
| **`UT-RT-01`** | `npu_crc32.c` | 空串、标准向量 `"123456789"`（`0xCBF43926`），以及与 Python `pack_npub` 真实生成 `.npub` 的双 CRC-32 交叉校验 | 100% 逐比特一致 |
| **`UT-RT-02`** | `npub_loader.c` | 空指针、`<128B` 截断、载荷截断重算 CRC、坏魔数、篡改 Header/Payload 1 bit、未 64B 对齐、`uint64` `off+sz` 溢出回绕、非 8B 指令长、`isa_major` 与 `W4A8` 能力失配 | 100% 精确返回 `INVALID_ARG(-1)` 或 `CAP_MISMATCH(-3)`，零崩溃 |
| **`UT-RT-03`** | `csu_mmio_helper.c` | `> 4 GiB` 48-bit 高位物理地址（`0x0001_2345_6780`）LO/HI 拆分、门铃前 `arm_irq + write_barrier` 保序、越过 `2^48` 拒收、单一 `RW1C` 写回审计 | 寄存器序列与位域 100% 精确 |
| **`UT-RT-04`** | `csu_mmio_helper.c` | 全 6 类硬件故障位（`b1..b6`）、宿主超时、越界 4KB 保护页 `AXI_DECERR` 注入；验证先转储现场再 `RESET_DRAIN -> IDLE` 轮询与 `CSU_IRQ_ENABLE=0x7F` 自动重配后立即恢复正常任务 | `b1..b5 -> -4`，`b6/超时 -> -5`；恢复任务 `NPU_OK` |
| **`UT-RT-05`** | `sim_backend.cpp` | `strict_cache=1` 全路径：漏刷 `cmd_buf` `CLEAN` 触发 `ILLEGAL_INSN`、漏刷 `in_buf` `CLEAN` 读到 `0xA5`、漏刷 `out_buf` `INVALIDATE` 滞留脏哨兵 `0xCD`、`npu_session_run` 自动同步通过 | 100% 抓获两类漏刷 Cache 缺陷 |
| **`UT-RT-06`** | `npu_runtime.c` | `npu_kv_bind_table` 外部 KV 池换绑与防误释放；连续 100 步递增 `seq_pos = 0..99` 注入 `EXT_BASE_3` 64B 槽并实测单步平均宿主延迟 | `seq_pos` 全程精确且平均耗时 **`< 5.0 us`** |
| **`UT-RT-07`** | `pv_backend.c` & 多态虚表 | 三套 `npu_hal_ops_t` 8 槽完整性；`PVBackend` 真实子进程 `<II` 管道 IPC + 共享 `mmap` 与 `SimBackend(K0=8/2)` 同进程对拍及软复位恢复 | 双端输出与故障码 100% 一致，零僵尸进程 |
| **`UT-RT-08`** | `linux_uio_backend.c` | 可移植 `npu_cma_pool_t` First-Fit 分配器（48-bit 基址对齐跳跃、空洞碎片复用、满池 `NO_MEM`、重复释放防呆）及非 Linux 宿主安全桩 | 零重叠、零越界、OOM 精确返回 `-2` |
| **`UT-RT-09`** | 全生命周期内存安全 | `npu_model_load` 中途第 `k` 段故意注入 `alloc_dma / sync_cache` 失败验证逆序全回滚；全公开 API 传入 `NULL` 与非法枚举防崩溃压测 | 0 内存/DMA 句柄泄漏，析构传 `NULL` 安全空返回 |
| **`CLI-SMOKE`** | `npu_mlp_smoke.cpp` | `Makefile test` 实跑 `--help`、`--probe-only` 与 `--backend pv --npub ... --expected ...` 含 `+64B` `0xDE` 尾部写穿哨兵校验 | 进程退出码 `0`，100% Bit-Exact |

**表 6-4：跨团队全栈端到端与实板联合验收矩阵（联动 `4.1` / `4.4` / `2.3`）**

| 联合验收项 | 执行入口脚本 / 测试程序 | 覆盖的真实软硬件链路 | 准出硬门禁 |
| :--- | :--- | :--- | :--- |
| **四方全链路磁盘 `.onnx` → C Runtime → RTL 对拍** | `verif/e2e/test_e2e_wp17a.py` & `test_wp15b_runtime_integration.py` | 磁盘 `.onnx` → `npuc compile` CLI → `.npub` → Host C `libnpu_runtime_mac.a` → 同进程驱动 `PVBackend` 与 Verilator `SimBackend(K0=8 & K0=2)` | `PV == Sim(K0=8) == Sim(K0=2) == Compiler Ref` **0-ULP 逐字节一致** |
| **48-bit `>4GB`、5 类 RTL 异常自愈、多模型零串扰与脏 Cache 负向自检** | `verif/e2e/test_drv_robustness.py`（驱动 `test_drv_robustness_sim.cpp`） | 基址直达 `0x00AB_CD00_0000`；5 类真实 RTL 故障触发先转储再 `CSU_SOFT_RESET` 后续跑 `.npub`；3 模型 6 轮无复位交替推理；`strict_cache=1` `0xA5 / 0xCE` 反向自检 | `PVBackend` 与 `SimBackend(K0=8 & K0=2)` 全部 **100% PASS，0 AXI 违例** |
| **Kria KV260 实板 UIO + CMA + Cache 一致性终极冒烟** | `fpga/kv260/scripts/run_kv260_smoke.sh`（调用 `npu_mlp_smoke`） | `xmutil loadapp` 加载 `npu_kv260.dtsi` → 校验 `/dev/uio0` (`0xA000_0000`) 与 `udmabuf0` (64 MiB) → `--probe-only` → `--backend uio` vs `--backend pv` 跑 Test Bundle | `cmp -s /tmp/uio_out.bin /tmp/pv_out.bin` **100% 逐字节相等**，`/proc/interrupts` 命中 `edge-npu` |
