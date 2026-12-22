# `3.1` NPU 算子微内核模板库详细设计文档（LLD）

[TOC]

> **文档状态**：Iter-1 v2.0 冻结详设（`3.1` 独立席位 Coding-Ready LLD · 已落地 `DEC-I2-KRN-SCHED-BOUNDARY` 两档策略池 `TacticPool` + 5 项白盒契约 `OpFamily` + 统一 `TensorBinding` + `hw_cost_primitives` / `TacticCostCache` 两级代价接口 · 含 HW→SW 影响范围速查表 + 客户自定义算子指南 + 4 大算子架构图解与逐指令实现专章 + 显式边界与局限清单 · 全篇统一 `(M, K, N)` 矩阵维度记法）  
> **归属席位**：`3.1` NPU 算子库工程师（`sw/kernels/{__init__,base,registry,gemm_int8,vec_p1,tactic_cost_cache,test_p1_kernels}.py` 与共享原语耗时库 `sw/common/hw_cost_primitives.py`）  
> **上游锁定真源（SSOT）**：  
> - 硬件指令集与 SKU 物理参数：[`arch/configs/npu_isa_v1.jsonc`](../../../arch/configs/npu_isa_v1.jsonc) · [`arch/configs/npu_sku_params.jsonc`](../../../arch/configs/npu_sku_params.jsonc) · [`arch/specs/npu_isa_v1.md`](../../../arch/specs/npu_isa_v1.md) · [`arch/configs/README.md`](../../../arch/configs/README.md)  
> - 芯片微架构时序与片上布局：[`rtl/docs/p1_mas_pinlist.md`](../../../rtl/docs/p1_mas_pinlist.md)  
> - 软件总设、项目决策台账与冻结 IR 契约：[`docs/software_design_master.md`](../../../docs/software_design_master.md)（第一章）· [`docs/project_plan.md`](../../../docs/project_plan.md)（表 2-2 HW→SW 爆炸半径矩阵 & 表 5-8 `DEC-I2-KRN-SCHED-BOUNDARY`）· [`sw/compiler/ir/schedule_ir.py`](../../compiler/ir/schedule_ir.py) · [`sw/compiler/ir/npu_isa_v1.py`](../../compiler/ir/npu_isa_v1.py)  
> **上下游衔接详设**：[`3.2` 编译器总体架构](../../compiler/docs/3.2_compiler_overview_lld.md) · [`3.2a` 前端与量化](../../compiler/docs/3.2a_frontend_quant_lld.md) · [`3.2b` 调度与 L1 规划](../../compiler/docs/3.2b_scheduler_l1_lld.md)（上游全局规划与策略择优方）· [`3.2c` 代码生成与打包](../../compiler/docs/3.2c_codegen_npub_lld.md)（下游 `KernelSegment` 静态链接与 `.npub` 封装方）

---

## 1. 模块定位与终局架构边界

### 1.1 全栈定位与分阶段交付范围

在 Edge-AI NPU 离线编译与算子软件栈中，芯片为换取端侧极致算力面积比与确定性延迟，主动砍掉了核内通用标量处理器（No-SU）与硬件自动数据 Cache，仅保留 **单发射非阻塞前端（Core Frontend）+ 5 条异步执行管道（`TMA_LD / TMA_ST / MXU / PPU / VEC`）+ `256 KB`（Gen-2 `512 KB`）4-Bank-Group `L1` Scratchpad + 双 Bank `32 KB` `ACC` + `16×4-bit` 事件记分牌（`EVT[0..15]`）+ 4 级硬件循环与 8 槽地址生成单元（`@AGU0..7`）**。

**全代际目标架构定义（Full-Target `Gen-1 / Gen-2` · 已拍板 `DEC-I2-KRN-SCHED-BOUNDARY`）**：`3.1` NPU 算子库（`sw/kernels/`）是面向全系列 Edge-AI NPU（`GEN1_4T / KV260_* / GEN2_20T`）的**类比 `libc / cuBLASLt` 的两档算子策略库与自定义算子扩展层**——每个算子家族（`OpFamily`）对外暴露 **5 项白盒契约 API**，对内提供 **Tier-1 任意 Shape 保底策略（归约算子内置 2-Pass Online 永不 OOM，天然兜底动态 Shape）+ Tier-2 热点 Shape 极致特化策略池（性能优先不迁就复用，含 `FlashAttention-2` 等专家超级核）**，全目标覆盖混合精度矩阵乘（`INT8 / UINT8 / W4A8 / FP16 / BF16`）、视觉卷积与缩放（`Conv2D Im2Col / DWConv / Resize`）、大语言模型片上融合核（`M=1 GEMV-Fold / FlashAttention-2 / RMSNorm / RoPE / SwiGLU`）以及 Gen-2 四核集群片上归约（`L2 AllReduce TP4`）。

**分阶段实施范围显式标注**：当前 **`Iter-1`** 已全面落地 Contract v2 **`OpFamily / TacticPool`、5 项白盒契约 API 与统一 `TensorBinding`**，落盘 `4` 个核心 P1 模板并完成 `PV == Verilator RTL (K0=8/2)` 0-ULP 全栈闭环（仅在 `tensor_bindings` 为空时保留历史 `TileSpec.extra` 9 开关的向后兼容回退，详见 §1.3 表 1-7 与表 1-8）：

**表 1-1：`3.1` 算子微内核库全代际目标与分阶段实施范围总表**

| 迭代阶段 | 目标硬件与模型锚点 | 数据精度路径 | 本阶段落盘微核范围 |
| :---: | :--- | :--- | :--- |
| **`Iter-1`（当前已落地）** | `GEN1_4T` + `KV260_ITER1_K2`（2-Layer INT8 MLP + Bias + ReLU + Residual） | 纯 `INT8` 输入/输出 + `INT32` ACC（`PPU` INT64 定点缩放射入 `INT8`） | **`4` 个 P1 模板**：`gemm_int8`、`bias_add_int8`、`relu_int8`、`residual_add_int8`（见表 1-2 与第 4–5 章逐算子完整详设） |
| **`Iter-2A`（视觉扩展）** | `GEN1_4T` + `KV260`（YOLOv8s CNN 视觉检测） | `INT8 / UINT8` 激活 + `PPU` 出站 `FP16` | 新增 `conv2d_im2col`、`dwconv_vec`、`resize_bilinear` |
| **`Iter-2B`（LLM 扩展）** | `GEN1_4T`（3B–7B LLM Prefill & Decode） | `W4A8` 分组反量化 + `FP16 / BF16 / FP32` 向量与非线性 | 新增 `linear_w4a8_prefill`、`linear_w4a8_gemv_decode`、`flash_attn_online_softmax`、`rmsnorm`、`rope`、`swiglu` |
| **`Iter-3B`（多核集群）** | `GEN2_20T`（4× NPU Core + `512 KB L1` + Shared L2） | 全混合精度 + `BARRIER` 跨核共享窗口 | 新增 `l2_allreduce_tp4` 等集群集体通信微核 |

在全栈离线编译流水线中，各子模块按职责正交拆分为四棒单向接力，本模块 **`3.1` 算子微内核库** 承担承上启下的 **第 3 棒**：

1. **第 1 棒（`3.2a` 前端与量化）**：导入 `.onnx`、执行无环子图切分与硬件级序感知融合，完成全目标混合精度（`INT8/UINT8/W4A8 + FP16/BF16/FP32`）定型与边界量化/反量化求解（`Iter-1` 先落地 `INT8/INT32` 路径），输出与片上地址无关的 `GraphIR`；
2. **第 2 棒（`3.2b` 调度与 L1 规划）**：统筹全局跨层视野，基于 5 管道闭式 Roofline 模型切分矩阵乘 `(M, K, N)` 宏块、决策外层空间循环序（`"MN"` vs `"NM"`）与跨输出块奇偶双槽乒乓、通过 `sw/compiler/backend/weight_packer.py` 委托调用 `3.1 OpFamily.pack_weights()` 回调完成 6D 分形权重打包与 64B 对齐拼接、规划 4-BG `L1` Arena 地址与跨层 Cascading 驻留策略，向本模块签发只读的 **`TileSpec`** 派工单；
3. **第 3 棒（本模块 `3.1` 算子微内核库）**：严格只读消费单张 `TileSpec`，专注**单个宏块时空边界内部**的极致指令编排——执行 6 条出厂合法性门禁、将 L1 宏块映射至硬件 `M0×K0×N0 = 16×8×16` 原子分形微块网格、编排 `k_chunks = 1 / 2 / >=3` 三分支双缓冲与 `@AGU` 乒乓翻转、精确裁切非 `16/8` 对齐尾块，产出块内事件 100% 净零守恒的符号指令序列 **`List[KernelOp]`**；
4. **第 4 棒（`3.2c` 代码生成与打包）**：拼接全图所有 Tile 的 `List[KernelOp]`，基于行级读写记录反向注入跨 Tile / 跨层同步事件（`EVT[6..12, 14]`），消去冗余 Shadow CSR 写，运行 5 管道向量时钟静态死锁与数据竞争门禁，最后按硬件 SSOT 编码为 64-bit 机器码并封装 `.npub`。

```mermaid
flowchart LR
    subgraph UP["上游 3.2b 与硬件 SSOT"]
        TS["只读 TileSpec<br/>几何边界 / L1Slice / AGU"]
        SSOT["硬件派生 SSOT<br/>CsrId / PipeId / 地址表"]
    end

    subgraph KRN["3.1 算子微内核库 (sw/kernels/)"]
        REG["registry.py<br/>emit_kernel 路由"]
        PARSE["base.py<br/>KernelExtraConfig 解析"]
        VAL["validate() 门禁<br/>6 条数学不变量校验"]
        GEMM["gemm_int8.py<br/>三分支双缓冲 + PPU 融合"]
        VEC["vec_p1.py<br/>Bias / ReLU / ResAdd"]
        PACK["pack_csr_* 构建器<br/>48-bit CSR 符号组装"]
    end

    subgraph DOWN["下游 3.2c 后端消费"]
        KOPS["符号指令流 KernelOp<br/>块内 EVT 净零守恒"]
        CG["3.2c 代码生成<br/>跨块同步 + 64b 封装"]
    end

    TS --> REG --> PARSE --> VAL
    SSOT --> PACK
    VAL -->|"op_kind == gemm_int8"| GEMM --> PACK
    VAL -->|"op_kind in vec_p1"| VEC --> PACK
    PACK --> KOPS --> CG
```

**图 1-1：`3.1` 算子微内核库上下游单向契约与内部流水路由架构图**

图 1-1 中各子模块的数据流转与边界职责拆解如下：
- **上游冻结输入（`3.2b` + 硬件 SSOT）**：`3.2b` 签发只读 `TileSpec`（锁定宏块 `(M_t, K_t, N_t)` 几何、4-BG `L1Slice`、`acc_bank_id` 与 `@AGU` 槽位）；`sw/compiler/ir/npu_isa_v1.py` 提供由 `arch/configs/` 自动派生的 `CsrId`、`DType`、`PipeId` 与 `ONCHIP_ADDR_MAP` 零魔数枚举。
- **`3.1` 微核五步内部流水**：① `registry.py` 按 `spec.op_kind` 通过 `emit_kernel(spec)` 分派模板实例；② `base.py` 将 `spec.extra` 一次性解析为不可变 `KernelExtraConfig`；③ `MicroKernelTemplate.validate()` 执行 6 条数学不变量强制校验；④ 按算子类型进入 `gemm_int8.py`（`k_chunks = 1 / 2 / >=3` 双缓冲 + `PPU_STORE` 随路融合）或 `vec_p1.py`（`bias_add_int8 / relu_int8 / residual_add_int8`）；⑤ 调用 `pack_csr_*` 与符号构建器拼装 48-bit Shadow CSR 载荷。
- **下游单向交付（`3.2c` 代码生成）**：输出不含末尾 `HALT`、且块内私有事件槽（矩阵槽 `0..4`、向量槽 `5, 13`）100% 满足动态 `#SET == #WAIT` 净零守恒的 `List[KernelOp]`，交由 `3.2c` 注入跨块同步（`EVT[6..12, 14]`）、通过 5 管道向量时钟静态安检并编码封装为 `.npub`。

> **全篇矩阵维度记法统一约定**：为严格对齐硬件脉动点积阵列的物理几何 **`M0×K0×N0 = 16×8×16`**（计算 $C[M, N] = A[M, K] \times B[K, N]$，其中 $M$ 为输出行数、$K$ 为内积归约深度、$N$ 为输出通道列数），**本文档所有公式推导、分块元组、微块网格与走查算例一律按 `(M, K, N)` 顺序书写**——即软件 L1 宏块记为 `(M_t, K_t, N_t)`、单宏块内含硬件微块数记为 `(M_tiles, K_tiles, N_tiles)`。Python 冻结数据类 `TileSpec` 中各维度均通过具名字段（`m_tile`、`k_tile`、`n_tile`）显式读写，彻底杜绝位置参数混淆。

---

### 1.2 P1 交付矩阵与精确 I/O

面向 Iter-1 锚定网络（2-Layer INT8 MLP + Bias + ReLU + Residual）与 `4.2 Kernel QA` 单算子盲测，本模块交付 **4 个正交微内核模板**，完整覆盖融合矩阵乘主干与独立向量后处理通路：

**表 1-2：`3.1` Iter-1（P1）四大微内核模板交付矩阵**

| 序号 | 注册名 `op_kind` | 模板实现类 | 协同硬件管道 | 位精确计算语义 | 核心工程应用场景 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `gemm_int8` | `GemmInt8Kernel` | `TMA_LD` + `MXU` + `PPU` + `TMA_ST` | `INT8 × INT8 → INT32 ACC`，可选随路融合 `PPU_STORE`（`INT64 Bias → 定点缩放 RNE/RTZ + ZP → Act → ResAdd → INT8 饱和`） | MLP 全连接层（融合 Bias+ReLU 或 Bias+Residual）、纯矩阵乘基准压测 |
| **2** | `bias_add_int8` | `BiasAddInt8Kernel` | `TMA_LD` + `VEC` + `TMA_ST` | $\text{Out}[m, n] = \text{clamp}(\text{int16}(X[m, n]) + \text{int16}(\text{Bias}[n]), -128, 127)$（1D 通道偏置跨 $M$ 行广播） | 独立 Bias 算子验证、非矩阵乘后接的一维通道偏置加法 |
| **3** | `relu_int8` | `ReluInt8Kernel` | `TMA_LD` + `VEC` + `TMA_ST` | $\text{Out}[m, n] = \max(X[m, n], \text{relu\_zp})$（对称量化复用 `S0=0`，非对称加载 `S4=relu_zp`） | **Post-Residual ReLU**（如 `ReLU((H·W2 + B2) + X)`，因硬件 `PPU` 固定为 `Act→ResAdd` 需拆出独立片上级联 ReLU） |
| **4** | `residual_add_int8` | `ResidualAddInt8Kernel` | `TMA_LD` + `VEC` + `TMA_ST` | $\text{Out}[m, n] = \text{clamp}(\text{int16}(A[m, n]) + \text{int16}(R[m, n]), -128, 127)$ | 未融合双分支逐元素残差相加、`4.2` 独立饱和算术边界验收 |

**表 1-3：`sw/kernels/` 目录模块划分与四条不可违背的架构红线**

| 源码文件 | 行数规模 | 核心职责与对外导出符号 | 四条全局防越位硬红线 |
| :--- | :---: | :--- | :--- |
| [`sw/kernels/__init__.py`](../__init__.py) | ~75 行 | 聚合导出 `OpFamily`、`TacticPool`、5 项白盒契约数据类、`KernelOp`、`MicroKernelTemplate`、`emit_kernel / emit_kernel_ops` 与 `pack_csr_*` 公共契约 | **1. 单向只读消费 `TileSpec / TensorBinding`**：严禁修改 `sw/compiler/ir/*`，绝不越权做全图切分或全局 L1 Arena 分配。 |
| [`sw/kernels/base.py`](../base.py) | ~950 行 | `OpFamily` 5 项白盒契约数据类、`TacticPool` / `@register_tactic`、`KernelExtraConfig`（优先解析 `TensorBinding`）、`MicroKernelTemplate` 6 大校验门禁与 11 个 `pack_csr_*` 构建器 | **2. 零魔数符号化发射**：绝不硬编码 64-bit 指令 Opcode 或二进制位偏移，100% 引用 `sw.compiler.ir.npu_isa_v1` 派生常量。 |
| [`sw/kernels/registry.py`](../registry.py) | ~75 行 | `KERNEL_REGISTRY`、`TACTIC_POOL`、`get_kernel()`、`get_op_family()`、`query_op_tactics()`、`register_tactic()`、`emit_kernel()`、`emit_kernel_ops()` | **3. 严守 Iter-1 19 条 P1 指令集与 `G0` 禁区**：仅发射 19 条 P1 活性助记符，绝不写 Host 专属 `G0 (CSR_EXT_BASE_0..7)`。 |
| [`sw/kernels/gemm_int8.py`](../gemm_int8.py) | ~900 行 | `GemmInt8Kernel`：5 项白盒契约、6D 分形权重打包回调、Tier-1/Tier-2 策略报价、三分支双缓冲与 `PPU_STORE` 融合编排 | **4. 硬件折叠参数完全透明**：模板不感知 `PHYS_K0`，产出的指令流在 `GEN1_4T (K0=8)` 与 `KV260 (K0=2/4)` 上逐比特通用。 |
| [`sw/kernels/vec_p1.py`](../vec_p1.py) | ~680 行 | `BiasAddInt8Kernel`、`ReluInt8Kernel`、`ResidualAddInt8Kernel` 三个向量微核模板及 5 项白盒契约与两档策略报价 | *(所有向量微核专用事件槽 `5, 13`，与矩阵微核槽 `0..4` 及跨块槽 `6..12, 14` 正交隔离；不触发 ACC 16 KB 限制)* |
| [`sw/kernels/tactic_cost_cache.py`](../tactic_cost_cache.py) | ~75 行 | `CalibratedTacticCost` 与 `TacticCostCache`：按 `(sku, op_kind, tactic_id, shape_key)` 持久化 `ca_model` 实测周期并优先于解析估算 | *(Level-2 实测缓存，`ca_model` 校准周期严格覆盖 Level-1 解析耗时)* |
| [`sw/common/hw_cost_primitives.py`](../../common/hw_cost_primitives.py) | ~75 行 | 唯一共享硬件原语耗时库（`estimate_t_mxu / tma_ld / tma_st / ppu / vec` 与 `next_pow2 / pp_span`） | *(由 `3.1`、`3.2b` 与 `1.4 CA` 三方共享，消除周期公式漂移)* |
| [`sw/kernels/test_p1_kernels.py`](../test_p1_kernels.py) | ~610 行 | `UT-KRN-01..12`（含白盒契约、`TensorBinding`、`TacticPool` 与 `TacticCostCache`）及 `UT-KRN-NEG-01..06` 负面注入套件 | *(单块拼接 `halt_op()` 后直连 `3.2c` `verify_static_gates` 与 `assemble_ops` 往返校验)* |

---

### 1.3 算子与编译器边界及两档策略

在无硬件 Cache、全显式软件管理片上 Scratchpad 的 NPU 软件栈中，最根本的架构边界问题就是：**“编译器 `3.2` 与算子库 `3.1` 究竟该怎么分工，才既不会陷入无休止的跨模块开关耦合，又能在复杂算子上充分释放芯片峰值性能？”** 本节从问题定义、业界方案对比、架构方案与分阶段演进四个维度阐述已锁定的 **`DEC-I2-KRN-SCHED-BOUNDARY`** 终局边界。

#### （1）第一步 · 问题定义（What & Why）：为什么“单一万能模板”与“全自动合成”都是死胡同？

从核心物理机制概括核心矛盾：**把整个模型高效塞进只有 `256 KB` 的片上高速内存，需要同时解决“全局跨层怎么省片外 DDR 流量”与“单算子块内 5 条异步流水怎么跑零气泡”两件截然不同的事。** 如果分工划歪了，就会掉进以下两个极端陷阱之一：

1. **陷阱一：单一万能模板陷入“布尔开关耦合地狱”**  
   Iter-1 初期为了快速跑通 MVP，把单个算子（如 `gemm_int8`）写成了“单模板 + 布尔开关”形态。实践立刻暴露了代价：**每当上游 `3.2b` 调度器新增一种片上常驻复用策略（比如从“左矩阵常驻 `A-Stationary`”扩充到“权重常驻 `B-Stationary`”），就必须同时修改 `TileSpec` 契约与 `3.1` 源码，陆续长出 9 个跨模块布尔开关（`a_in_l1 / b_in_l1 / bias_in_l1 / res_in_l1 / quant_l1_loaded / out_to_ddr / ...`）**。若未来再把 `Conv2D Im2Col`、`M=1 Decode`、`W4A8`、`FlashAttention-2` 全硬塞进这套布尔开关体系，分支数量将呈指数爆炸，既拖慢跨团队协作，也让代码难读难测。
2. **陷阱二：取消算子库、强迫编译器从零合成所有异步微核**  
   反之，如果走极端把 DMA 与所有块内循环全部上收 `3.2b`、强求通用编译器像 MLIR/TVM 一样自动推导五管道异步双缓冲，面对 **`FlashAttention-2`（双 Bank `ACC` 原地 `ACC_RESCALE` + 片上在线 Softmax 归约）** 或 **`M=1` 脉动阵列折叠** 这类强依赖硬件微架构直觉的超级算子，通用编译 Pass 极难自动搜出接近理论峰值的指令流，还会凭空背上 6–12 个月的重型编译器自研税。

#### （2）第二步 · 业界竞分与我方软硬件环境异同剖析（Benchmarks & Context Delta）

先看业界头部方案怎么解这道题，再逐一对照**我方芯片与研发环境的真实差异**，就能看清哪些值得借鉴、哪些必须果断扬弃：

**表 1-4：业界四大编译器/算子库分工流派与我方软硬件环境异同剖析表**

| 业界流派与代表 | 业界核心分工范式 | 与我方环境的真实异同（Context Delta） | 我方吸收与舍弃结论 |
| :--- | :--- | :--- | :--- |
| **NVIDIA `cuBLASLt` / `CUTLASS` + `TensorRT`** | 算子库提供**多档特化策略池（Tactic Pool）**，每档策略白盒暴露资源与耗时；图编译器做全局规划与策略择优 | **异**：GPU 拥有 `50 MB` 级 L2 Cache 与硬件 Warp 调度，单核容错度高；我方 L1 仅 `256 KB`（片上 `512 B/cyc · ~1 pJ/B` vs 片外 DDR `32 B/cyc · ~20 pJ/B`，存在 **>16× 带宽 / >20× 能耗剪刀差**），**跨层 L1 驻留必须由全局编译器统筹** | **吸收**：多策略池（Tactic Pool）白盒报价 + 编译器全局 DP 择优；**舍弃**：GPU SIMT 线程层级包装 |
| **Huawei `Ascend C` / `CANN`** | 面向显式 L1/L0/UB 的多管道队列编程，强手写单算子峰值性能 | **同**：同属显式片上存储 + 异步多管道 NPU；**异**：传统单算子独占 L1 容易形成“算子孤岛”，阻碍跨层条带级联 | **吸收**：显式 5 管道 `SET/WAIT_EVENT` 信用双缓冲；**补强**：把跨层 L1 级联与非 L1 资源仲裁归口 `3.2b` |
| **Arm `Ethos-U Vela` / `CMSIS-NN`** | 全局 SRAM-first 跨层级联（Cascading）+ 确定性静态 Arena + 轻量保底微核 | **同**：均面向端侧小片上 SRAM 极致压榨片外带宽；**异**：Vela 封闭宏算子难以承载 LLM 的 `FlashAttention-2 / W4A8 / RoPE` | **吸收**：全局 L1 级联与静态确定性 Arena；**突破**：用开放的两档策略池替代封闭黑盒 |
| **`MLIR` / `TVM TensorIR`** | 纯通用编译器从高层算术自动推导分块、双缓冲与代码生成 | **异**：① 无核内标量核（No-SU）且仅有 `16×4b` 事件槽，自动合成极易踩死锁或低 MFU；② **AI 时代研发成本剧变**：过去手工写代码贵，才被迫用复杂编译器或“单一大万能模板”省人手；**在 AI 时代，为热点 Shape 独立编写并验证清爽特化策略的边际成本接近于零** | **舍弃**：重型通用异步软流水自动合成；**确立铁律**：**性能优先，绝不为强求代码复用而牺牲热点 Shape 吞吐** |

#### （3）第三步 · 我方融合终局方案：类比 `GCC/ld ↔ libc` 的两档算子策略库 + 5 项白盒契约

结合上述第一性原理与环境异同，本项目已正式拍板 **`DEC-I2-KRN-SCHED-BOUNDARY`** 终局解耦架构——整体设计直接类比经典计算机系统的 **`GCC/ld（编译器与链接器） ↔ libc / cuBLASLt（两档策略库）`**：

![图 1-2：Edge-AI NPU 编译器（3.2）与两档算子策略库（3.1）解耦终局架构（类比 GCC/ld ↔ libc）](../../../docs/assets/compiler_kernel_arch_link.svg)

**图 1-2：Edge-AI NPU 编译器（`3.2`）与两档算子策略库（`3.1`）解耦终局架构（类比 `GCC/ld ↔ libc`）**

对照 **图 1-2** 左、中、右三大板块，全栈四方的清晰职责划分一眼可读：
- **左列上（`3.2a` 前端与图优化）**：把**通用硬件 `PPU` 尾融合**（吃硬件能力表，稳定不变）与 **30% 与时俱进的数学重写级 Macro-Pattern 插件库**（如 `FlashAttn / RMSNorm / RoPE / SwiGLU`）严格分家，保证未来新模型结构可以增量挂载而不污染底座；
- **左列中（`3.2b` 整图全局规划器 · 70% 固定通用算法底座）**：专注做好单算子永远看不见的 **6 维全局优化**——① L1/L2 跨层级联（条带接力 0 落 DDR）；② 上下游 Layout 协商消转置；③ 跨算子双 ACC 重叠与 Gen-2 四核 `TP4/DP4` 并行；④ 非 L1 稀缺资源统筹（`ACC / LUT_SRAM / SCALAR_RF / 4-BG` 仲裁）；⑤ 片外 DDR Workspace Arena 生命周期复用；⑥ 全局 DP 策略择优（从 `3.1` 报价中选整图最快组合，无特化命中时自动降级 Tier-1 保底）；
- **左列下（`3.2c` 后端静态链接器与形式化验证器 · 100% 固定通用底座 · 类比 `ld`）**：接收各算子吐出的独立符号段 `KernelSegment`（类比 `.o` 目标文件），机械完成 5 步收口——① 绑定 L1/ACC/DDR 物理地址重定位；② 自动缝合跨段事件槽 `EVT[6..14]`（与算子块内 `EVT[0..5]` 正交）；③ 跨层 Shadow CSR 链接时优化；④ 形式化证明 **0 死锁 / 0 事件溢出 / 0 内存越界**；⑤ 按 SSOT 编码 64-bit 指令并加双 CRC32 封入 `.npub`；
- **右列（本模块 `3.1` 两档算子策略库 · 类比 `libc / cuBLASLt`）**：每个算子/宏算子自包含注册为一个算子家族（`OpFamily`），**严禁再往 `TileSpec` 无限堆布尔开关**，而是把所有算法细节收口在 **Tier-1 保底 + Tier-2 热点特化两档策略池** 内部，仅通过中间虚线框的 **5 项白盒契约 API** 与编译器对话。

为了直观理解为什么 `3.2b` 需要从 `3.1` 策略池中选择不同切分策略（而不是拿同一个模板硬套所有形状），先看下面这张**张量切分几何与四级存储搬运阶梯图**：

![图 1-3：矩阵乘张量切分几何（切 M / N / K 物理代价对比）与四级片上存储搬运阶梯](../../../docs/assets/compiler_tiling_geometry.svg)

**图 1-3：矩阵乘张量切分几何（切 `M / N / K` 物理代价对比）与四级片上存储搬运阶梯**

对照 **图 1-3** 的上半区（三种切分几何）与下半区（四级存储阶梯），核心物理直觉一目了然：
- **为什么必须按 Shape 形态挑策略（上半区三块对比）**：
  1. **沿 $N$ 维切列（① `A-Stationary` · 左矩阵常驻 `BG0`）**：当激活小、权重宽（$M$ 小 $N$ 大）时，把左矩阵 $A[M_t, K]$ 搬进 `BG0` 常驻，后续列块 $B_0, B_1, B_2, B_3$ 轮流换入 `BG1`、结果 $C_i$ 直接 `acc_en = 0` 写入 `ACC`，零重复搬 $A$ 且无 `ACC` 读改写惩罚；
  2. **沿 $M$ 维切行（② `B-Stationary` · 权重常驻 `BG1`）**：当 Batch 大或视觉特征图分辨率高（$M$ 大 $N$ 小）时，把昂贵的大权重 $B[K, N_t]$（及 Bias/Scale）一次搬进 `BG1/BG3` 常驻，行条带 $A_0..A_3$ 依次流过 `BG0`——例如在 `256×512×256` 上实测 DDR 读流量直降 **`-62.4%`**；
  3. **沿 $K$ 维切内积（③ 半成品累加 · 双缓冲）**：仅当整条 $K$ 维大到塞不进片上 `256 KB L1` 时才被迫切 $K$，此时必须启用 Ping/Pong 双缓冲掩盖搬运，且次块起 `acc_en = 1` 会触发单口 `ACC` 读旧+累加+写回（35 拍开销），因此铁律是**“能不切 $K$ 就不切 $K$；必须切 $K$ 时尽量放大 $K_t$”**。
- **为什么软件与硬件咬合为“两级分块”（下半区四级存储阶梯）**：片外 `LPDDR5`（`32 B/cyc, ~20 pJ/B`）到片上 `L1`（`256 KB` 4-BG、`512 B/cyc, ~1 pJ/B`）是**第 1 级软件宏块 `(M_t, K_t, N_t)`**，由 `3.2b` 规划容量与跨层级联、由 `3.1` 策略负责把数据高效搬入 4-BG；进入 `Level 3 MXU` 后硬件 FSM 自动完成**第 2 级原子微块 `16×8×16`**（3 级 `mac_pe` 流水，支持 `PHYS_K0=8/4/2` 时分折叠且 `.npub` 零修改通用），最终汇入 `Level 4` 双 Bank `ACC`（`2×16 KB`）经 `PPU_STORE` 随路量化回写 `BG2` 或 DDR。

正是为了彻底消除“单模板硬扛所有几何带来的布尔开关爆炸”，`3.1` 算子库确立了 **两档算子策略池** 与 **5 项白盒契约 API** 标准：

**表 1-5：`3.1` 两档算子策略池（Tier-1 保底 vs Tier-2 热点特化）定位与工程准入准则表**

| 策略层级 | 设计定位与覆盖范围 | 核心工程要求与代表策略 | 与 `3.2b` 协作机制 |
| :---: | :--- | :--- | :--- |
| **Tier-1**<br>**通用任意 Shape 保底策略** | **正确性兜底防线**：100% 算对任意合法、非对齐、极端大/小 Shape | • 代码极简清爽，不追求极致奇技淫巧，优先 100% 确定性与可读性<br>• **归约类算子（`Softmax / RMSNorm / LayerNorm`）强制内置 2-Pass Online 归约**（第 1 遍分块流式求全局 `max/sum/sqsum`，第 2 遍分块归一化），无论序列长 $S$ 或隐藏维 $D$ 多大**永不 OOM**<br>• **天然兜底未来动态 Shape（Dynamic Shape）** | 每个 `OpFamily` 至少提供 1 个永不失败的 Tier-1 策略；当任何 Tier-2 特化策略未命中或超出 L1 预算时，`3.2b` 自动无感降级选用 Tier-1 |
| **Tier-2**<br>**热点 Shape 特化策略池（`TacticPool`）** | **峰值性能引擎与自动寻优插槽**：面向视觉 CNN / LLM 高频热点 Shape 提升硬件 MFU，并作为未来 AI Agent 自动生成并注册高性能微核的标准插槽 | • **性能优先，支持人工专家与 AI 自动生成策略共存**：<br>&nbsp;&nbsp;- **GEMM 池**：`SingleMacro` / `A-Stat` / `B-Stat` / `M=1 Decode Fold`<br>&nbsp;&nbsp;- **Conv/DWConv 池**：`Im2Col 3×3` / `1×1 GEMM` / `Depthwise VEC_FMA`<br>&nbsp;&nbsp;- **Norm/Softmax 池**：`1-Pass 整行驻留 L1` vs `2-Pass 切 N`<br>&nbsp;&nbsp;- **专家超级核**：`FlashAttention-2`（双 `ACC` `ACC_RESCALE` 1-Pass 零落 DDR）<br>• 每个策略必须自带**6 要素张量切分几何 SVG**并过 `scripts/eval_kernel.py` 自动评测闭环 | 同一 `OpFamily` 下通过自注册机制自由新增/淘汰 Tier-2 策略，**禁止修改 `3.2b` 调度器任何代码**；通过 `query_tactics()` + `tactic_cost_cache` 参与全局择优 |

**表 1-6：`3.1` 算子库向 `3.2` 编译器暴露的 5 项白盒契约 API 总表（对应图 1-2 中间契约层）**

| 契约编号与 API 名称 | 核心白盒声明内容 | 上下游如何消费（彻底取代算子专属布尔开关） |
| :---: | :--- | :--- |
| **① `get_trait()`**<br>*(几何依赖、声明式角色与 Online 归约)* | 声明各输入/输出轴的数学依赖（逐元素 / 滑窗 / 归约）、允许安全切分的空间轴、**声明式角色表 `role_specs: Tuple[TensorRoleSpec, ...]`**（覆盖 `gemm_int8: a/b/bias/scale/zp/res/out`、`bias_add_int8: a/bias/out`、`relu_int8: a/out`、`residual_add_int8: a/res/out`）与 **`cascadable_strip_axes=("M",)`**，以及归约算子 `1-Pass / 2-Pass` 属性 | `3.2b` 通过 `OpFamily.bind_roles()` 通用绑定输入/输出语义角色，彻底消除 `if trait.uses_acc` 硬编码分发，并据此通用判定相邻两层能否做 **L1/L2 条带级联（Cascading）** |
| **② `layout_dtype()`**<br>*(排布、精度与打包回调)* | 声明支持的所有输入/输出张量排布（`ND / NHWC / FRACTAL`）与混合精度组合（`INT8 / UINT8 / W4A8 / FP16 / BF16`），并提供**算子专属离线权重打包回调**（6D 分形、W4 分组重排等） | `3.2b` 跨层统一协商上下游排布以**消除冗余转置**；新增权重格式时打包逻辑留在 `3.1` 内部自包含 |
| **③ `resources()`**<br>*(专属稀缺资源与条件校验)* | 显式申报除 L1 外占用的全部片上稀缺资源：`requires_acc` 与 `ACC` Bank 数（单 Bank 容量上限 `16 KB`，仅对实际使用 ACC 的算子校验，不误伤非 ACC 的 VEC/Reduce 算子）、`LUT_SRAM` 槽位、`@AGU` 槽数、`SCALAR_RF` 与硬件循环深度，并提供 `fits_budget(budget, pinned_roles)` 预算核验 | `3.2b` 统筹全片非 L1 稀缺资源防争抢，并将 ACC 容量约束精准限定在矩阵类算子，解除 `RMSNorm / Softmax` 等大维度向量算子的 `n_t <= 256` 误伤限制 |
| **④ `query_tactics(env, cost_cache, *, filter_by_budget=False)`**<br>*(双向约束与两级报价)* | 消费上游 `TacticEnv` 中的 **`external_tile_constraints`**（锁定 `M / K / N` 候选集供图级 DP 与多块条带级联查询）、**`budget`** 与 **`pinned_inputs`**（避免对已驻留 L1 输入双重扣减容量）；在 `TacticProposal` 中填充 `tile_axes / chunk_axes / strip_axis="M" / strip_row_stride_lines / candidate_layouts`；Level-1 调用共享原语库 `sw/common/hw_cost_primitives.py`，Level-2 优先命中 `sw/kernels/tactic_cost_cache.py` 实测周期 | 消除 `cost_model.py` / `query_tactics()` / `ca_model` 三轨漂移，支撑 `3.2b` 双向预算约束下的图级 DP 与跨层 Multi-Tile 条带级联择优 |
| **⑤ `emit_segment(spec) -> KernelSegment` / `emit_ops(spec)`**<br>*(单 Tile 发射 + 循环外显式 `SyncAnchor`)* | **严格粒度边界**：外层 `M/N` 空间循环与跨层 L1 条带级联归 `3.2b` 控制；`emit_segment(spec)` 仅发射单 Tile 内微核（含 K 维规约与块内双缓冲），统一通过 `TensorBinding` 表达输入输出驻留状态，并为每个 L1 角色产出严格位于循环外（`loop_depth == 0`、`0 <= op_index < len(ops)`）的 **`SyncAnchor`（`l1_read_start / l1_read_end / l1_write_start / l1_write_end`）** 及 `used_events`，发射前自检 `seg.validate()` | `3.2c` 链接器按 `SyncAnchor` 精准缝合跨段事件槽 `EVT[6..14]`（无需猜测循环边界或解析操作数语义），经形式化证明 0 死锁后封入 `.npub` |

**契约单一真源与重导出架构（Contract v2）**：上述 `OpTrait / TensorRoleSpec / TacticBudget / TensorShapeSpec / TacticEnv / TacticProposal / SyncAnchor / KernelSegment / TacticPool / OpFamily` 全部集中冻结于 **`sw/compiler/ir/op_contract.py`**（消除循环依赖）；`sw/kernels/base.py` 不再重复定义契约数据类，而是统一从 `sw.compiler.ir.op_contract` 导入并重导出，`MicroKernelTemplate` 直接继承自 `op_contract.OpFamily`，保持所有历史 `from sw.kernels.base import ...` 调用 100% 向后兼容。

#### （4）第四步 · 分阶段演进路线（Iter-1 Contract v2 已落地基线 → Iter-2A/2B/3B 增量扩展）与兼容回退映射表

**我们绝不推倒重来浪费 Iter-1 已 100% 通过 RTL 0-ULP 验证的 4 个微核代码**，而是按以下平滑路线完成零回归演进：

**表 1-7：`3.1` 算子库从 Iter-1 Contract v2 基线到全代际算子家族的分阶段演进路线图**

| 演进阶段 | 契约与接口形态 | `3.1` 内部实现状态 | 对上游 `3.2b` 与下游 `3.2c` 的影响 |
| :---: | :--- | :--- | :--- |
| **`Iter-1`（当前已落地）** | **`OpFamily` 5 项白盒契约 + `TacticPool` + 统一 `TensorBinding`**（保留 `extra` 开关为空 `tensor_bindings` 时的过渡回退） | 4 个 P1 算子均已实现 `get_trait / layout_dtype / pack_weights / resources / query_tactics / fusion_sharding / emit_ops / emit_segment`，并注册 Tier-1 保底与 Tier-2 策略 | `3.2b` 可直接调 `get_op_family / query_op_tactics` 择优并通过 `TensorBinding` 驱动发射；旧单测零回归 |
| **`Iter-2A Phase 2A-2`**<br>*(视觉 YOLOv8s)* | 沿用 5 项白盒契约 API（0 契约变动） | 新增 `Conv2dOpFamily`（`Im2Col 3×3 / 1×1 GEMM`）、`DwConvOpFamily`（`VEC_FMA`）、`ResizeOpFamily` 及 `UINT8 / PPU FP16` 策略 | `3.2b` **0 行调度底座代码改动**即可纳入视觉新策略并叠加跨 BG 乒乓 `OPT-I2-L1-XBG` |
| **`Iter-2B / Iter-3B`**<br>*(LLM 3B & Gen-2 20T)* | 沿用 5 项白盒契约 API（激活多核切分声明字段） | 补齐 `W4A8 Prefill / M=1 Decode Fold`、`Softmax/RMSNorm`（Tier-1 2-Pass Online 永不 OOM + Tier-2 1-Pass 驻留）、`FlashAttention-2` 专家核及 `L2 AllReduce TP4` | `3.2b` 通用支持 LLM 动态 `seq_pos` 与 Gen-2 4 核 `TP4/DP4` 切分，策略池自由演进 |

为保障开发者对照**当前 Iter-1 已落盘源码（`sw/kernels/*.py`）**精确核对，下表完整记录历史 9 项 `TileSpec.extra` 耦合开关向已落地 **`TensorBinding` / `OpFamily` Contract v2 收口的精确映射清单**（`spec.tensor_bindings` 严格优先；仅当 `tensor_bindings` 未显式覆盖某角色时回退读取旧 `extra` 开关，其中 `a_in_l1 / b_in_l1 / bias_in_l1 / res_in_l1 / quant_l1_loaded` 已统一收口为 `TensorBinding.already_loaded`，`out_to_ddr` 已统一收口为 `TensorBinding.keep_in_l1`）：

**表 1-8：历史 `3.1 ↔ 3.2b` `TileSpec` 9 项耦合开关向 Contract v2 `TensorBinding` 收口映射表**

| 序号 | 耦合开关名与路径 | 签发方 (`3.2b`) 写入时机 | 消费方 (`3.1`) 精确控制流响应 | 跨模块硬约束与校验错误码（Contract v2 归属） |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **`k_chunks`**<br>(`TileSpec.k_chunks`) | 按 $\lceil K / K_t \rceil$ 计算沿归约维 $K$ 的宏块段数 | 直接路由 `gemm_int8` 进入 **`Branch A (1)` / `Branch B (2)` / `Branch C (>=3)`** 三条流水模板 | `>= 1`；`>= 2` 强制 `pp_xor > 0`（`E_KRN_PP_REQUIRED`）；`>= 3` 强制 `>= 6` 个 `@AGU` 槽 → *收口为 `SingleMacro` vs `KSplitDoubleBuf` 策略* |
| **2** | **`a_in_l1`**<br>(`extra["a_in_l1"]`) | ① 跨层 `L1 Cascading` 消费上游驻留激活；② `"MN"` 遍历序下 `n_idx > 0` 复用 `BG0` 常驻 `A` | 置 `True` 时跳过 `LD_A`；向量核若所有源均在 L1 则一并省略 `EVT[5]` | `gemm_int8` 下 `a_in_l1=True` 强制 **`k_chunks == 1`**（`E_KRN_SHAPE_INVALID`）→ *收口为 `A-Stat` / 级联输入绑定* |
| **3** | **`b_in_l1`**<br>(`extra["b_in_l1"]`) | `"NM"` `B-stationary` 遍历序下 `m_idx > 0` 复用 `BG1` 常驻分形权重 `B` | 置 `True` 时在 `gemm_int8` 中跳过 `LD_B`（免重读分形权重） | `gemm_int8` 下 `b_in_l1=True` 强制 **`k_chunks == 1`**（`E_KRN_SHAPE_INVALID`）→ *收口为 `B-Stat` 策略* |
| **4** | **`bias_in_l1`**<br>(`extra["bias_in_l1"]`) | `"NM"` 遍历序下 `m_idx > 0` 复用 `BG3` 常驻 `Bias`（或独立 `bias_add_int8` 偏置已在 L1） | 置 `True` 时跳过 `LD_Bias`；在 `gemm_int8` 中若无其他 Aux 加载则省略 `EVT[4]` | 置 `False` 且 `bias_en=True` 时必校验 `ext_base_ids["bias"]`（`E_KRN_EXT_BASE_INVALID`）→ *收口为张量驻留位置属性* |
| **5** | **`res_in_l1`**<br>(`extra["res_in_l1"]`) | 残差分支张量已通过 L1 级联驻留在 `BG3` 时置 `True` | 置 `True` 时在 `gemm_int8`（Step 3 Aux）与 `residual_add_int8` 中跳过 `LD_Res` | 置 `False` 且开启残差时必校验 `ext_base_ids["res"]` → *收口为张量驻留位置属性* |
| **6** | **`quant_l1_loaded`**<br>(`extra["quant_l1_loaded"]`) | `"NM"` 遍历序下 `m_idx > 0` 复用 `BG3` 常驻 Per-Channel `Scale / ZP` 表 | 当 `gran == 1`（逐通道量化）且置 `True` 时跳过 2 条 `LD_Scale / LD_ZP` 搬运 | 置 `False` 且 `gran == 1` 时必校验 `ext_base_ids` 与 `l1_bufs["scale"/"zp"]` → *收口为 `B-Stat` 策略内部状态* |
| **7** | **`out_to_ddr`**<br>(`extra["out_to_ddr"]`) | 中间层命中跨层 `L1 Cascading`（输出留驻 L1 供下游直读）时置 `False`；否则 `True` | 置 `False` 时跳过末尾 `TMA_STORE_2D` 及对应输出同步槽（`gemm` 省 `EVT[3]`，`vec` 省 `EVT[13]`） | 置 `True` 时必校验 `ext_base_ids["out"]` 与 `ppu_to_st / vec_to_st` 事件槽 → *收口为输出存储域绑定* |
| **8** | **`pp_xor`**<br>(`L1Slice.pp_xor`) | `3.2b` `L1ArenaAllocator` 为 `k_chunks >= 2` 切片分配 $2 \times \text{next\_pow2}(\text{lines})$ 对齐双缓冲掩码 | `gemm_int8` 据此求 Pong 基址 `base ^ pp_xor` 并填入 `AGU_INIT` 驱动硬件单拍异或翻转 | 必为 `0` 或 2 的幂且无进位串扰（`E_KRN_L1_OOB_OR_OVERLAP`）→ *保留为 `tactic_ctx` 物理资源绑定* |
| **9** | **`agu_slots`**<br>(`TileSpec.agu_slots`) | `3.2b` `loop_agu_lower` 按算子需求签发互异 `@AGU` 槽位元组（`gemm kc>=3` 派 6 槽，`bias m>1` 派 2 槽） | `gemm_int8` 依次绑定 `s_ald..s_eb`；`bias_add_int8` 绑定 `s_x, s_y` | 槽号须在 `0..7` 且两两互异（`E_KRN_AGU_INVALID`）→ *由 `resources()` 申报、由 `tactic_ctx` 分配* |

---

### 1.4 硬件变更影响速查

在芯片迭代做 PPA（性能/功耗/面积）优化时，并不是所有硬件改动都会逼着算子库大返工。为了防止软硬联动时盲目恐慌或误踩核爆红线，下表严格对齐 [`docs/project_plan.md`](../../../docs/project_plan.md) **表 2-2**，从 **`3.1` 算子库视角** 将常见硬件变更按 **L0（零代码变动）/ L1（局部增量）/ L2（全栈红线）** 三级速查量化：

**表 1-9：硬件微架构 PPA 变更对 `3.1` 算子库的爆炸半径与隔离机理速查表**

| 硬件变更维度（典型 PPA 调整） | 耦合级别 / 爆炸半径 | 对 `3.1` 算子库的实际影响范围 | 隔离机理与 `3.1` 应对动作 |
| :--- | :---: | :--- | :--- |
| **1. `PHYS_K0` 折叠（`8/4/2`）、`L1` 容量（`256→512 KB`）、AXI 带宽（`128→256b`）、主频** | **L0 · 零代码变动** | **0 行修改**；既有算子模板与产出的 `.npub` 指令流 100% 逐比特通用 | 全部参数经 `arch/configs/npu_sku_params.jsonc` SSOT 动态注入；`validate()` 动态读取 `sku_l1_kb` |
| **2. 硬件引擎流水级数 / 启动排空拍数（如 `mac_pe` 3 级 `D_pipe=3`、TMA 16-Outstanding、PPU 3 级流水）** | **L1 · 低（仅刷新报价）** | **指令发射序列 0 改动**；仅需刷新 `query_tactics()` 中对应管道的耗时估算公式（与 `1.4 CA` / `3.2b cost_model` 同口径对齐） | `3.1` 符号指令与微架构内部流水拍数解耦，硬件提速后算子无需重编即可直接获得吞吐收益 |
| **3. 新增正交数据类型（`UINT8 / W4A8 / FP16 / BF16`）、`SFU` 函数或 `LUT_SRAM` 槽位** | **L1 · 中（增量扩展）** | 既有 `INT8` 模板 **0 破坏**；仅按两档策略池新增对应 `OpFamily` / Tier-2 策略并登记 `resources()` 资源清单 | ISA 已预留 `dtype[3:0]` 与 `sfu_func_id` 槽位；`OpContract` 将新资源需求隔离在对应算子内部 |
| **4. `ACC` 单双口内部优化（保持 `0xC000 / 0xC800` 地址映射与 `16 KB/Bank` 兼容）** | **L1 · 低（仅刷新报价）** | 指令序列 0 改动；若扩容单 Bank 容量则仅放宽 `validate()` `16 KB` 上界常数（若变更 `0xC000` 地址映射则升 L2） | 统一引用 `ONCHIP_ADDR_MAP` SSOT 常量，不硬编码地址魔数 |
| **5. `PPU` 硬件融合能力增删或级序改动（如新增出站 `FP16` vs 反转 `Act → Res` 级序）** | **L1–L2 · 中高（高警惕）** | 新增出站精度属 L1 增量；**若反转既有硬件级序（如改为 `Res → Act`）会直接破坏所有已融合算子的数学等价性，严禁轻动！** | 硬件级序须保持向后兼容，超出固定级序的拓扑（如 Post-Residual ReLU）交由 `3.1` 独立片上 `VEC` 微核级联兜底 |
| **6. `L1` `4-BG` 分区架构或 `pp_xor` 异或翻转公式变更** | **L2 · 红线** | 动摇全部双缓冲无进位串扰校验（不变量 2）及 `BG0/BG1/BG2/BG3` 零冲突供数假设，需重构 `base.py` 与多 K-Chunk 模板 | 非重大 PPA 收益严禁改动；所有双缓冲检查集中在 `base.py` 统一校验以收敛影响面 |
| **7. 原子阵列几何 `M0×K0×N0 = 16×8×16` 或 6D 分形权重排布变更** | **L2 · 极高（全栈级影响）** | **全库矩阵算子重写**：牵动 `M_tiles/K_tiles/N_tiles` 网格、`128 B = 4 Lines` 分形搬运步长、`ACC` Tile-Major 排布与全部基线测试 | **Iter-0 冻结后原则永久锁定**；KV260 上板通过 L0 参数 `PHYS_K0=2/4` 时分折叠解决资源约束，绝不改动逻辑 `16×8×16` |
| **8. 同步与控制原语变更（`16×4b` Event 槽位、4 级 Loop 栈、8 槽 `@AGU`、6-bit Shadow CSR 分组）** | **L2 · 红线** | 直接冲击 `EVT[0..5, 13]` vs `EVT[6..14]` 正交分区、6 槽 `@AGU` 乒乓配对与 `pack_csr_*` 全套位域打包器 | 严禁擅改已冻结编码与槽数；任何微调必须走 `G1.5 ECO` 四方联签并同步刷新 `npu_isa_v1.jsonc` SSOT |

---

## 2. 自定义算子微核开发指南

### 2.1 SDK 算子扩展层定位

在成熟的商业 AI 芯片软件栈中（如华为昇腾 CANN 的 **Ascend C / TBE 自定义算子框架**、NVIDIA TensorRT 引入的 **CUTLASS Custom Plugin 层**），标准编译器内置算子库覆盖主流通用算子，但自动驾驶、具身智能与专有语音视觉客户往往拥有核心专有后处理或新型融合算子（例如自定义带阈值截断的残差门控、专有查找表非线性变换）。

若迫使客户回退至 Host CPU 执行，会引发致命的 `NPU → DDR → CPU → DDR → NPU` 缓存刷洗与带宽往返延迟；若让客户直接手写裸 64-bit 十六进制机器码，则极易踩中跨管道死锁或位域错位。为此，本 SDK 将 **`sw/kernels/` 设计为面向高阶算子开发工程师的标准 Python 符号化微核扩展层**：客户只需按单块 `TileSpec` 编写块内流水逻辑，全局 L1 地址分配、跨块事件同步、向量时钟死锁安检与 64-bit 机器码生成全部由编译器自动接管。

```mermaid
flowchart LR
    S1["Step 1: 解读 TileSpec<br/>几何边界 / L1Slice / 事件槽"]
    S2["Step 2: 继承微核基类<br/>实现校验与 emit()"]
    S3["Step 3: 注册路由表<br/>挂载 KERNEL_REGISTRY"]
    S4["Step 4: 静态安全门禁<br/>事件守恒 + 64b 往返"]
    S5["Step 5: 双轨硬件签核<br/>PV 与 RTL 0-ULP 对拍"]

    S1 --> S2 --> S3 --> S4 --> S5
```

**图 2-1：客户自定义算子微核五步开发与双轨硬件签核流程**

图 2-1 各开发阶段的核心动作与准出标准如下：
- **Step 1（解读只读 `TileSpec`）**：从冻结派工单读取对齐宏块 `(m_tile, k_tile, n_tile)`、真实有效边界 `(m_valid, k_last_valid, n_valid)`、预分配片上 `L1Slice / ACC / @AGU` 与块内私有事件槽。
- **Step 2（继承 `MicroKernelTemplate`）**：实现 `_validate_specific(spec, cfg)` 拦截算子专属非法资源配置，并在 `emit(spec)` 中用符号构建器组装块内指令序列（末尾不追加 `HALT`）。
- **Step 3（注册至 `registry.py`）**：在 `KERNEL_REGISTRY` 挂载 `op_kind` 键值并在 `__init__.py` 导出，打通 `emit_kernel(spec)` 自动路由。
- **Step 4（静态事件守恒门禁）**：拼接 `halt_op()` 后调用 `3.2c` `verify_static_gates`，验证 `final_events[0..15]` 全归 `0`、在途计数 `<= 15` 且 64-bit 汇编/反汇编无损双射。
- **Step 5（双轨硬件 `0-ULP` 签核）**：接入 `4.2 Kernel QA` 验证 `PVModel == FP64/INT64 Golden == Verilator RTL (PHYS_K0=8 & PHYS_K0=2)` 逐字节 `0-ULP` 一致且尾块外 `0xA5` 哨兵零踩脏。

---

### 2.2 第一步：阅读 TileSpec 契约

当编译器 `3.2b` 调度器决定调用某个算子微核时，会向微核传入一张冻结的 `TileSpec` 实例。客户算子工程师无需关心“整张大图有多大”或“L1 绝对地址怎么分配”，只需从 `spec` 及 `cfg = KernelExtraConfig.from_tile_spec(spec)` 中读取四组预分配信息：

**表 2-1：客户算子工程师视角下的 `TileSpec` 派工卡片四维速读指南**

| 信息维度 | 读取字段路径 | 算子开发工程师使用准则与硬件语义 |
| :--- | :--- | :--- |
| **1. 几何尺寸与有效尾块边界** | 对齐宏块：`spec.m_tile, spec.k_tile, spec.n_tile`<br>真实有效区：`cfg.m_valid, cfg.n_valid, cfg.k_last_valid` | `m_tile / k_tile / n_tile` 是向上对齐到硬件粒度的片上分配尺寸；**配置 `TMA_LOAD_2D` 与 `TMA_STORE_2D` 外部搬运形状时，必须使用 `cfg.m_valid`、`cfg.n_valid` 与 `cfg.k_last_valid`**，以防越界读写 DDR。 |
| **2. 片上预分配地址空间** | `spec.l1_bufs["a" / "out" / ...]`<br>`spec.acc_bank_id`（`0` 或 `1`）<br>`spec.agu_slots`（元组 `0..7`） | • `L1` 行地址：`0x0000 .. 0x1FFF`（256 KB，每行 `32 B`），直接取 `sl.base_line`，双缓冲 Pong 基址为 `sl.base_line ^ sl.pp_xor`<br>• `ACC` 地址：`0 -> 0xC000`，`1 -> 0xC800`<br>• `@AGU` 别名操作数：调 `agu_alias(slot)` 映射至 `0xEF00 + slot`<br>• 标量寄存器：`S0 = 0xF000`（硬连线只读 `0`），通用槽 `S4..S255 = 0xF004..0xF0FF` |
| **3. 片外 DDR 基址与级联驻留标志** | `spec.ext_base_ids["a" / "b" / "out" / ...]`<br>`cfg.ext_offsets` / `cfg.ext_strides_b`<br>`cfg.a_in_l1` / `cfg.b_in_l1` / `cfg.out_to_ddr` | • `EXT_BASE` 约定：`0`=权重段、`1`=中间激活池、`4/7`=用户输入、`5`=用户输出、`6`=只读常量/LUT<br>• **驻留守则**：若 `cfg.a_in_l1 == True`（L1 级联或 `A-stationary "MN"` 复用）跳过 `LD_A`；若 `cfg.b_in_l1 == True`（`B-stationary "NM"` 权重常驻复用）跳过 `LD_B`；若 `cfg.out_to_ddr == False` 跳过末尾 `TMA_STORE_2D`。 |
| **4. 块内私有同步事件槽** | `cfg.events` 字典（槽号 `0..15`） | • 矩阵类算子默认用槽 `0..4`（`tma_to_mxu=0, mxu_to_tma=1, mxu_to_ppu=2, ppu_to_st=3, tma_to_ppu=4`）<br>• 向量类算子默认用槽 `5, 13`（`tma_to_vec=5, vec_to_st=13`）<br>• **红线**：严禁私自占用 `6..12, 14`（专供 `3.2c` 跨 Tile 调度器注入跨块同步），且块内每个槽必须满足动态 `#SET == #WAIT`！ |

---

### 2.3 第二步：实现微核校验与发射

所有微核统一继承 [`sw/kernels/base.py`](../base.py) 中的 `MicroKernelTemplate` 抽象基类。基类的 `self.validate(spec)` 已自动执行全部 6 条公共硬件安全校验（形状合法性、`ACC 16 KB` 上界、`pp_xor` 无串扰与 L1 零重叠、`EXT_BASE` 范围、事件槽互异、`@AGU` 槽互异），然后回调子类的 `_validate_specific(spec, cfg)`。开发者只需实现两个方法：

1. **`_validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None`**：检查本算子专属的必填 `l1_bufs` 键名、最小行数 `line_count`、必填 `ext_base_ids`、事件键名与自定义扩展参数范围；不合法时统一抛出带稳定错误码的 `KernelValidationError("E_KRN_...", "...")`。
2. **`emit(self, spec: TileSpec) -> List[KernelOp]`**：首行调用 `cfg = self.validate(spec)`，随后利用 `base.py` 提供的符号化构建函数（`cfg_seti`、`pack_csr_*`、`tma_load_2d_lit`、`set_event`、`wait_event`、`vec_add`、`vec_max`、`mxu_gemm`、`ppu_store`、`tma_store_2d_lit`）按序拼装 `List[KernelOp]`。**注意：`emit()` 返回列表末尾绝不追加 `HALT`**（整图唯一一条 `HALT` 由 `3.2c` 在子图收尾时统一挂载）。

以下展示一个完整的自定义向量算子 `ClampReluInt8Kernel`（读取片外输入并在片上执行非负截断写回）的精炼实现骨架：

```python
class ClampReluInt8Kernel(MicroKernelTemplate):
    op_kind = "clamp_relu_int8"

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)
        if "a" not in spec.l1_bufs or "out" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "Requires l1_bufs['a'] and ['out']")
        if spec.l1_bufs["a"].line_count < cfg.m_valid * stride:
            raise KernelValidationError("E_KRN_L1_SIZE_SHORT", "Insufficient L1 lines for 'a'")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        cfg, ops, stride = self.validate(spec), [], ceil_div(cfg.n_valid, L1_LINE_BYTES)
        ops += [cfg_seti(CsrId.CSR_VEC_SHAPE, pack_csr_vec_shape(cfg.m_valid, cfg.n_valid, stride)),
                vec_max(spec.l1_bufs["out"].base_line, spec.l1_bufs["a"].base_line, SCALAR_BASE)]
        return ops
```

---

### 2.4 第三步：注册新算子

实现模板类后，在 [`sw/kernels/registry.py`](../registry.py) 的全局单例字典 `KERNEL_REGISTRY` 中登记 `op_kind` 字符串至模板实例的映射，并在 [`sw/kernels/__init__.py`](../__init__.py) 导出类名，下游 `3.2c` 代码生成器即可通过统一入口 `emit_kernel(spec)` 自动分派：

```python
KERNEL_REGISTRY: Dict[str, MicroKernelTemplate] = {
    "gemm_int8": GemmInt8Kernel(),
    "bias_add_int8": BiasAddInt8Kernel(),
    "relu_int8": ReluInt8Kernel(),
    "residual_add_int8": ResidualAddInt8Kernel(),
}
```

登记完成后，`list_supported_kernels()` 会自动包含新算子名；当上游 `3.2b` 产出的 `TileSpec.op_kind` 匹配该名称时，整条编译流水线零侵入打通。

---

### 2.5 第四步：事件校验与 RTL 对拍

任何新编写或修改的微核在合入前，必须依次通过以下两级自动化门禁：

1. **第一级（毫秒级白盒静态门禁与机器码双射自测）**：在单测中构造覆盖对称/非对称、非 `16/8` 对齐尾块、L1 级联开关及负面非法输入的 `TileSpec`，对 `ops = emit_kernel(spec) + [halt_op()]` 调用 `3.2c` 的 **`verify_static_gates(ops, IsaSpec.load_default())`**，强制断言 `rep.passed == True`、终态 `rep.final_events[0..15]` 全为 `0`（证明 `#SET == #WAIT` 严格守恒）、在途峰值 `rep.max_in_flight_events <= 15`，并执行 `assemble_ops` 与 `disassemble_u64` 逐指令无损编解码往返校验。
2. **第二级（全链路 `PVModel == FP64 参考 == Verilator RTL` 双配置 0-ULP 对拍）**：调用 `4.2 Kernel QA` 验证套件，将微核机器码送入独立 Python `PVModel` 与真实编译的 Verilator RTL（同时覆盖完整配置 `PHYS_K0=8` 与 KV260 折叠 `PHYS_K0=2`），与独立 FP64/INT64 黄金参考逐字节比对（要求 **0-ULP 误差**，且尾块以外的 DDR 哨兵字节 `0xA5` 零污染）。

```text
# 1. 运行 3.1 算子库白盒单测（含三分支事件守恒、全融合组合、尾块裁边与 6 类负面拦截）
/opt/homebrew/bin/python3 -m unittest sw.kernels.test_p1_kernels -v

# 2. 运行 4.2 算子 QA 双轨交叉验证（PVModel == FP64 Golden == Verilator RTL K0=8 & K0=2）
/opt/homebrew/bin/python3 -m unittest verif.kernel_qa.test_kernel_qa -v
```

---

### 2.6 常见校验报错排障速查

开发或联调自定义算子遇到异常阻断时，可按异常前缀（`E_KRN_*` 出自 `3.1` `validate()`，`E_CG_*` 出自 `3.2c` `verify_static_gates()`）直接查表定位修复：

**表 2-2：自定义微核开发常见 `E_KRN_*` / `E_CG_*` 报错排障指南（全量 15 类高频故障）**

| 错误码 | 报错阶段 | 精确触发条件 | 根因剖析与开发者修复操作 |
| :--- | :---: | :--- | :--- |
| **`E_KRN_UNSUPPORTED_OP`** | `3.1` 路由 | `spec.op_kind` 未在 `KERNEL_REGISTRY` 注册，或与模板类 `self.op_kind` 不一致 | 检查 `sw/kernels/registry.py` 是否已登记该 `op_kind`，确认拼写与 `TileSpec.op_kind` 完全一致。 |
| **`E_KRN_DTYPE_UNSUPPORTED`** | `3.1` 基类 | Iter-1 P1 下 `act_dtype / wgt_dtype / out_dtype` 非 `"INT8"` | Iter-1 硬件通路锁定纯 `INT8` 输入输出；`INT4 / FP16 / BF16` 须在 Iter-2A/2B 对应 SKU 能力位开启后放行。 |
| **`E_KRN_SHAPE_INVALID`** | `3.1` 基类/子类 | 分块维度 `<= 0`、`m_valid > m_tile`、`n_valid > n_tile`、`k_last_valid > k_tile`，或 `a_in_l1=True` / `b_in_l1=True` 时 `k_chunks != 1` | 确保有效尾块尺寸落在 `[1, *_tile]` 闭区间内；当左矩阵 `A` 或右矩阵 `B` 已片上常驻复用时，整条 $K$ 维已在 L1 内，不可再切多块 `k_chunks > 1`。 |
| **`E_KRN_ACC_OOB`** | `3.1` 基类 | `acc_bank_id` 非 `0/1`，或 $\lceil M_t/16 \rceil \times \lceil N_t/16 \rceil \times 1024 > 16384$ | 单个 `ACC` Bank 物理容量上限 `16 KB`（最多 `16` 个 `16×16` INT32 微块，如 `64×64` 或 `32×128`），调小 `M_t` 或 `N_t`。 |
| **`E_KRN_L1_OOB_OR_OVERLAP`** | `3.1` 基类 | `pp_xor` 非 2 的幂、`base_line & pp_xor != 0`、区间跨越 `pp_xor` 进位位、Ping/Pong 区间重叠或超出 `sku_l1_kb` | 双缓冲基址必须按 `2 * pp_xor` 对齐且 `pp_xor >= next_pow2(line_count)`；检查所有 `L1Slice.ranges()` 是否相交。 |
| **`E_KRN_L1_SIZE_SHORT`** | `3.1` 子类 | 某 `L1Slice.line_count` 小于该张量规范布局所需的最小 32B 行数 | 按规范公式补足行数：GEMM `a` 需 `M_tiles*16*ceil(K_tiles*8/32)` 行、分形 `b` 需 `K_tiles*N_tiles*4` 行、`bias` 需 `2*N_tiles` 行。 |
| **`E_KRN_PP_REQUIRED`** | `3.1` GEMM | `gemm_int8` 在 `k_chunks >= 2` 时 `b.pp_xor == 0` 或（`not a_in_l1` 且 `a.pp_xor == 0`） | 多 K-Chunk 流水必须启用 Ping/Pong 双缓冲掩码，否则下一轮 `TMA_LOAD_2D` 会覆盖当前轮 `MXU` 输入。 |
| **`E_KRN_EXT_BASE_INVALID`** | `3.1` 基类/子类 | 缺失需要片外访存的 `ext_base_ids` 键，或基址槽号不在 `0..7` | 凡未标记 `*_in_l1=True` 的输入及 `out_to_ddr=True` 的输出，均须绑定 `0..7` 范围内的合法 `EXT_BASE` 槽号。 |
| **`E_KRN_EVENT_INVALID`** | `3.1` 基类/子类 | 缺失必需同步事件键、事件槽号不在 `0..15`，或两个逻辑事件共用了同一槽号 | 为每条跨管道同步边分配 `[0..15]` 内两两互异的事件槽号（严禁 `tma_to_mxu` 与 `mxu_to_ppu` 复用同一槽导致抢令牌）。 |
| **`E_KRN_AGU_INVALID`** | `3.1` 基类/子类 | `@AGU` 槽号不在 `0..7`、存在重复槽号，或槽数不足（GEMM `k_chunks>=3` 需 $\ge 6$ 槽，Bias 多行需 $\ge 2$ 槽） | 传入互异的 `spec.agu_slots` 元组，例如 `gemm_int8` 稳态循环传入 `(0, 1, 2, 3, 4, 5)`。 |
| **`E_KRN_CSR_RANGE_ERR`** | `3.1` 子类 | `quant_slot / postop_slot` 越出 `0..3`、`shift_amt` 越出 `0..47`、`clamp_min > clamp_max`、`postop_cfg.res_add_en != int(spec.res_add_en)` 或 Iter-1 开启 `gemv_fold_en` | 核对 `QuantCsrParams` 与 `PostOpCsrParams` 取值域，确保 `TileSpec.res_add_en` 布尔开关与 `postop_cfg.res_add_en` 一致。 |
| **`E_KRN_BUF_MISSING`** | `3.1` 子类 | 开启 `bias_en` 缺 `"bias"`、开启 `res_add_en` 缺 `"res"`，或 `gran==1` 逐通道量化缺 `"scale"` / `"zp"` | 在 `spec.l1_bufs` 中补齐对应辅助缓冲区的 `L1Slice`（建议统一放入 `BG3: 0x1800+`）。 |
| **`E_CG_EVENT_LEAK`** | `3.2c` 静态门禁 | 程序到达 `HALT` 时存在某个事件槽 `final_events[s] > 0`（`#SET > #WAIT`） | 典型原因为双缓冲 `Epilogue` 漏写 `WAIT_EVENT` 排空末轮 `WAR` 令牌，或 `out_to_ddr=False` 时误发了 `SET_EVENT(ppu_to_st)`。 |
| **`E_CG_DEADLOCK`** | `3.2c` 静态门禁 | 某管道队头 `WAIT_EVENT` 等待的令牌永远无人发射（`#WAIT > #SET` 或交叉循环等待） | 检查条件跳过加载（如 `a_in_l1=True` 未发 `TMA_LOAD_2D` 与 `SET_EVENT`）时，消费者管道是否仍无条件发射了 `WAIT_EVENT`。 |
| **`E_CG_DATA_RACE`** | `3.2c` 静态门禁 | 两条异步管道读写同一片上 `L1` 行或 `ACC` Bank，但向量时钟证明两者之间无 `SET → WAIT` 因果链 | 检查 `SET_EVENT` 的 `src_pipe_id` 与 `WAIT_EVENT` 的 `dst_pipe_id` 是否写错管道编号（如把 `PipeId.VEC=4` 误写为 `PipeId.PPU=3`）。 |

---

## 3. TileSpec 契约与六条合法性校验

### 3.1 痛点与分块决策权边界

- **核心工程痛点**：在无硬件 Cache 的显式 Scratchpad NPU 上，算子库与编译器之间存在尖锐的控制权张力——
  1. 若让**每个算子微核自己管理全片 `256 KB L1`**（各自硬编码起始地址 `0x0000`），单个算子写起来最简单，但相邻两层（如 `Layer1 → Layer2`）无法把中间激活留在片上原位交接（Vela Cascading），被迫每层落盘 DDR，片外带宽开销瞬间翻倍；
  2. 反之，若**取消算子微核库、让编译器通用 Pass 直接硬拼底层指令**，面对 `k_chunks = 1 / 2 / >=3` 边界双缓冲、6D 分形突发搬运以及后续 `FlashAttention-2` 双 `ACC` 在线缩放这类极度依赖硬件微架构直觉的流水编排，通用图编译器极难自动推导出无气泡且事件零泄漏的高 MFU 指令序列；
  3. 此外，`sw/compiler/ir/schedule_ir.py` 在 `Iter-0 G1` 闸门已跨团队（`1.3 / 3.1 / 3.2 / 4.2 / 4.3`）联签冻结，如何在**零改动冻结 `TileSpec` 类定义**的前提下，为不同算子注入强类型调度与量化配置，并在发射指令前 100% 拦截非法片上资源分配？
- **子问题精确 I/O**：
  - **输入**：上游 `3.2b` 签发的冻结 `TileSpec`（含 `L1Slice` 字典、`acc_bank_id`、`ext_base_ids`、`agu_slots` 与 `extra` 扩展字典）+ `sw/compiler/ir/npu_isa_v1.py` 硬件真源。
  - **输出**：经 6 道数学不变量校验通过的不可变配置视图 `KernelExtraConfig`（校验失败则抛精确 `KernelValidationError`），以及标准化的符号指令 IR `KernelOp` 与 11 个位精确 48-bit Shadow CSR 打包器。

---

### 3.2 业界五大算子编程与模板架构横向对比

**表 3-1：业界五大主流 GPU / NPU 算子库与编译器解耦范式横向对比**

| 业界方案 | 核心抽象与分工范式 | 突出工程优势 | 在本项目（4T/20T 无 SU 显式 5 管道 NPU）下的水土不服 | 本项目吸收与舍弃结论 |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA CUTLASS** | 分层 C++ 模板（`Device → Kernel → Threadblock → Warp → MMA`），主循环双缓冲与 Epilogue 融合彻底模板化 | 三段式流水（Prologue / Steady / Epilogue）与 Epilogue 融合槽结构极其清晰，硬件利用率逼近峰值 | 强绑定 GPU SIMT 线程束、硬件寄存器堆与 L1/L2 Cache，直接照搬到无线程束、靠 16 槽事件同步的 NPU 会引入厚重冗余抽象 | **吸收**：Prologue / Steady / Epilogue 主循环骨架与 Epilogue 融合槽；**舍弃**：SIMT 线程层级包装 |
| **Huawei Ascend C / TBE** | 面向显式片上存储（L1 / L0A / L0B / UB）的 `Pipe + TQue` 队列双缓冲模型，算子代码与硬件搬运/矩阵/向量管道显式对应 | 显式多管道队列与 `EnQue / DeQue` 信号量双缓冲直觉极强，天然契合片上多级 SRAM 架构 | 传统单算子独占式管理片上 Buffer 容易形成“算子孤岛”，阻碍编译器做跨算子全局 L1 驻留级联（Cascading） | **吸收**：5 管道显式 `SET/WAIT_EVENT` 信用双缓冲；**舍弃**：算子自管全局 L1 模式，将地址分配权上收 `3.2b` |
| **Arm CMSIS-NN / Ethos-U** | 针对端侧微控制器与嵌入式 NPU 定制的定长精调微核，零运行时动态分配开销 | 二进制体积极小、执行周期 100% 静态可预测、尾块边界处理严密 | 封闭式宏算子黑盒，难以灵活拼装 `W4A8` 分组反量化、`RoPE` 与 `FlashAttention-2` 双累加器在线缩放 | **吸收**：零运行时开销与确定性尾块裁边；**舍弃**：不可扩展的封闭宏算子黑盒 |
| **OpenAI Triton** | Block 级 Python DSL：算子作者只写单个 Tile 块内张量代数，编译器自动推导 SRAM 双缓冲与管线同步 | 对算法工程师门槛低，完美划清了“块内算子逻辑”与“块间网格调度”的边界 | 底层依赖重型 MLIR/LLVM Pass 自动推理异步流水，在仅有 16 个 4-bit 事件槽与 4 级硬件循环的端侧 NPU 上研发周期高达 6–12 个月 | **吸收**：按 Tile Block 划分“编译器管块间、算子库管块内”的职责边界；**舍弃**：重型 Block DSL 自动流水编译器 |
| **Apache TVM TensorIR (TIR)** | 计算声明与调度原语（`split / reorder / cache_read / storage_align`）分离，配合 Auto-Tuning 搜索 | 计算与分块参数解耦彻底，方便编译器探索不同 `(M_t, K_t, N_t)` 组合 | 黑盒随机搜索耗时长达数小时，且难以形式化保证 `pp_xor` 无进位串扰与 4-bit 事件计数器退场严格归零 | **吸收**：用 `TileSpec` 将“微核模板”与“分块/地址参数”彻底解耦；**舍弃**：慢速黑盒随机搜索 |

---

### 3.3 只读 TileSpec 与双轨模板选型

基于上述对比与端侧 4T/20T 芯片物理约束，我方做出三项有明确量化收益的架构决策：

1. **全局 L1 规划权归 `3.2b`、块内五管道编排权归 `3.1`，Iter-1 已落地 Contract v2 `OpFamily` 5 项白盒契约与统一 `TensorBinding`（详见 §1.3 表 1-5～1-8）**：  
   由 `3.2b` 站在全图视角分配 4-BG `L1Slice` 并决定外层 `MN/NM` 遍历序与跨层 Cascading（例如 2-Layer MLP 中间激活 `H[16, 64]` 直接驻留 `BG2: 0x1000`，使运行时片外激活池 **`arena_size = 0 B`**，省去 100% 中间层 DDR 读写往返）；`3.1` 只读消费给定的地址、分块尺寸与资源绑定，专注把单块内的 `TMA_LD / MXU / PPU / VEC / TMA_ST` 编排到零气泡。当出现性能问题时，**DDR 带宽与 L1 容量问题找 `3.2b`，单算子 MFU 与指令气泡找 `3.1`**，权责边界一目了然（`DEC-I2-KRN-SCHED-BOUNDARY` 已在 Iter-1 以类比 `GCC/ld ↔ libc` 的两档算子策略库落地，表 1-8 中的 9 项历史 `extra` 开关已收口至 `TensorBinding` 并仅保留空绑定回退，见 §1.3）。
2. **零侵入扩展冻结契约（`KernelExtraConfig.from_tile_spec`）+ 符号化 `KernelOp` 输出**：  
   不向冻结的 `sw/compiler/ir/schedule_ir.py` 塞入数十个算子特化可选字段，而是在 `sw/kernels/base.py` 将 `spec.extra` 一次性解析为不可变 `@dataclass(frozen=True)` 对象 `KernelExtraConfig`——既保持跨团队冻结 IR **0 行修改**，又在微核入口获得 100% 静态类型与值域检查。同时微核只输出符号化 `KernelOp`，交由 `3.2c` 查 `npu_isa_v1.jsonc` 编码并统一消除跨块冗余 Shadow CSR 写。
3. **“融合主干 + 独立正交向量微核”双轨并存（基于 `npu_sku_params.jsonc` 的量化周期核算）**：  
   溯源 [`arch/configs/npu_sku_params.jsonc`](../../../arch/configs/npu_sku_params.jsonc) 中 `GEN1_4T` 物理规格（`M0×K0×N0 = 16×8×16`、`phys_k0 = 8`、`vec_lanes = 16`、`L1_LINE_BYTES = 32`、单口 `ACC` `512-bit = 64 B/cyc`），以宏块 `(M_t, K_t, N_t) = (64, 64, 64)`（微块网格 `4×8×4`，$N_{\text{out}} = 16$ 个 `16×16` 输出微块共 `4,096` 元素）后接 `Bias + ReLU + Residual` 为例代入闭式周期方程：
   - **融合路径（`gemm_int8` 内建 `PPU_STORE`）**：`MXU_GEMM(acc_en=0)` 耗时（同步 3 级 `mac_pe` 流水 $D_{\text{pipe}} = 3$）$4 + 8 + 15 \times \max(8, 16) + 16 + 3 + 2 = \mathbf{273\text{ cycles}}$，紧随其后的 `PPU_STORE`（预载 `2×4 = 8` 行 `Bias` + `16×16 = 256` 拍流式出站 + `3` 拍流水排空 = **`267 cycles`**）在 `ACC → L1` 单遍出站中一次完成偏置、定点缩放、激活与残差加，**0 额外 L1 往返**；
   - **未融合拆分路径**：若拆成矩阵乘与 3 个独立 `16-lane` 向量微核串行执行，`bias_add_int8`（$64\text{ 行}\times 4\text{ 拍} + 2 = 258\text{ cycles}$）、`relu_int8`（$2 + 4096/16 = 258\text{ cycles}$）与 `residual_add_int8`（$2 + 4096/16 = 258\text{ cycles}$）将平白增加 **`3 × 258 = 774 cycles`** 的纯 `VEC` 执行周期（外加 3 次跨管道 `SET/WAIT_EVENT` 握手排空，合计多耗 **`~800 cycles/Tile`**）以及 **`9 × 4 KB = 36 KB`** 的冗余 `L1` 读写流量！与此同时，当计算图出现 `ReLU((H·W2 + B2) + X)`（激活在残差加之后，逆向于硬件 `PPU` 固化的 `Act → ResAdd` 电路级序）时，只需在片上 L1 级联追加一次独立的 `relu_int8`（`VEC_MAX`，`16×64` 块仅 $2 + 1024/16 = \mathbf{66\text{ cycles}}$，`64×64` 块仅 **`258 cycles`**，零 DDR 落盘），即可兼得硬件融合峰值性能与任意图拓扑的 100% 完备覆盖。

---

### 3.4 数据结构与 Shadow CSR 打包

#### （1）`L1Slice`、`TileSpec`、`KernelExtraConfig` 与 `KernelOp` 字段语义总表

**表 3-2：`3.1` 消费与产出的核心数据结构字段语义及不变量表**

| 数据结构 | 核心字段 | 类型与取值域 | 硬件物理映射与契约不变量 |
| :--- | :--- | :--- | :--- |
| **`L1Slice`**<br>(`schedule_ir.py`) | `base_line` | `int` (`0x0000..0x1FFF` @ 256KB) | 片上 `L1` 起始行号（`32 B/Line`）；高两位 `base_line[12:11]` 决定物理 `Bank Group 0..3` |
| | `line_count` | `int` (`> 0`) | 单缓冲区（Ping）占用的连续 `32 B` 行数 |
| | `pp_xor` | `int` (`0` 或 2 的幂) | `0` 表示单缓冲；`> 0` 时 Pong 起始行号为 `base_line ^ pp_xor`，硬件 `@AGU` 在 `LOOP_END` 单拍异或翻转 |
| | `bank_group` | `int` (`0..3`) | 归属 Bank Group（`BG0`=主输入 `A`、`BG1`=分形权重 `B`、`BG2`=输出/级联、`BG3`=偏置/缩放/残差） |
| **`TileSpec`**<br>(`schedule_ir.py`) | `op_kind` | `str` | 微核路由键（Iter-1：`gemm_int8` / `bias_add_int8` / `relu_int8` / `residual_add_int8`） |
| | `m_tile, k_tile, n_tile` | `int` (`> 0`, 元素数) | 宏块对齐几何 `(M_t, K_t, N_t)`（GEMM 向上对齐至 `16, 8, 16` 的整数倍） |
| | `k_chunks` | `int` (`>= 1`) | 沿归约维 $K$ 的迭代总块数，直接决定走 `1 / 2 / >=3` 哪条流水模板分支 |
| | `act / wgt / out_dtype` | `str` | 张量数据类型名（Iter-1 P1 固定为 `"INT8"`） |
| | `l1_bufs` | `Dict[str, L1Slice]` | 逻辑缓冲名（`"a", "b", "out", "bias", "res", "scale", "zp"`）到物理 `L1Slice` 的只读绑定 |
| | `acc_bank_id` | `int` (`0` 或 `1`) | 目标累加器 Bank：`0 -> ACC_BANK0 (0xC000)`，`1 -> ACC_BANK1 (0xC800)` |
| | `ext_base_ids` | `Dict[str, int]` (`0..7`) | 各片外张量绑定的 `CSU_EXT_BASE_0..7` 基址寄存器槽号 |
| | `quant_slot / postop_slot` | `int` (`0..3`) | 使用的前端影子寄存器槽 `CSR_QUANT_0..3` 与 `CSR_POSTOP_0..3` |
| | `bias_en / res_add_en / gemv_fold_en` | `bool` | 偏置融合开关、残差融合开关（须与 `postop_cfg.res_add_en` 一致）与 Iter-2B `M=1` 阵列折叠开关 |
| | `agu_slots` | `Tuple[int, ...]` (`0..7`) | 分配给本微核的硬件 `@AGU` 槽号元组，指令操作数编码为 `0xEF00 + slot` |
| **`KernelExtraConfig`**<br>(`sw/kernels/base.py`) | `sku_l1_kb` | `int` (`256` 或 `512`) | 当前目标 SKU 的物理 L1 总容量（换算最大行数 `l1_max_lines = sku_l1_kb * 32`） |
| | `m_valid, k_last_valid, n_valid` | `int` | 当前分块在 `(M, K, N)` 三维上的真实有效元素边界（用于尾块精确裁边与末块 K 剥离） |
| | `ext_offsets / ext_strides_b` | `Dict[str, int]` (Bytes) | 各张量在对应 `EXT_BASE` 内的 32-bit 起始字节偏移与 2D 外部行步长 |
| | `k_step_ext_a_b / k_step_ext_b_b` | `int` (Bytes) | 沿 $K$ 维每推进 1 个 K-Chunk 时，`A` 的字节步长（`K_t`）与分形 `B` 的字节步长（`K_tiles * N_tiles * 128`） |
| | `quant_cfg / postop_cfg` | `QuantCsrParams` / `PostOpCsrParams` | 强类型定点缩放参数（`gran, shift_amt, scale_or_l1, zp_or_l1`）与后处理参数（`round_mode, act_type, clamp_min/max`） |
| | `events` | `Dict[str, int]` (`0..15`) | 顶层 `EventBudget` 的字典落地形态（见表 3-3 正交事件分区） |
| | `a_in_l1 / b_in_l1 / bias_in_l1 / res_in_l1 / quant_l1_loaded / out_to_ddr` | `bool` | L1 级联与算子内驻留控制位：分别控制跳过片外 `LD_A`、`LD_B`（`B-stationary` 权重常驻）、`LD_Bias`、`LD_Res`、`LD_Scale/ZP` 或末尾 `TMA_STORE_2D` |
| | `act_zp / relu_zp / k_loop_lvl / vec_loop_lvl` | `int` | TMA 补零填充值 `act_zp`、独立 ReLU 零点阈值 `relu_zp`（`-128..127`）及硬件循环嵌套层号（`0..3`） |
| **`KernelOp`**<br>(`sw/kernels/base.py`) | `mnemonic, flags, dst, src0, src1, imm48, csr_id, comment` | 符号指令不可变对象 | `3.1 -> 3.2c` 符号指令载体：普通指令填 `flags` 与三个 16-bit 操作数 `dst/src0/src1`；`CFG_SETI` 填 `csr_id` 与 48-bit `imm48` |
| **`KernelSegment / SyncAnchor`**<br>(`op_contract.py` · `base.py` 重导出) | `ops`, `anchors`, `used_events`; `kind, pipe, role, op_index, loop_depth` | 不可变段对象 + 循环外同步锚点 | `emit_segment(spec)` 产出载体；所有 `SyncAnchor` 强制 `loop_depth == 0` 且 `0 <= op_index < len(ops)`，经 `seg.validate()` 自检后交付 `3.2c` 跨段事件缝合 |

#### （2）16 槽硬件事件记分牌（`EventBudget`）全栈正交分区契约

顶层软件总设（`docs/software_design_master.md` §1.3）定义的 `EventBudget` 在实现层映射为 `KernelExtraConfig.events` 字典，并与下游 `3.2c` `pipe_scheduler.py` 严格按 **“单槽唯一生产者管道 → 唯一消费者管道”** 原则将 `EVT[0..15]` 划分为三块互不侵犯的正交辖区：

**表 3-3：`EVT[0..15]` 16×4-bit 事件槽全栈正交分区与 `EventBudget` 映射表**

| 槽位区间 | `events` 逻辑键名 | 固定生产者 → 消费者管道 | 拥有者与同步职责说明 |
| :---: | :--- | :---: | :--- |
| **`EVT[0]`** | `"tma_to_mxu"` | `Pipe 0 (TMA_LD) → Pipe 2 (MXU)` | **`3.1` `gemm_int8` 块内 RAW**：通知 `MXU` 当前 K-Chunk 的 `A` 与分形 `B` 已搬入 L1 |
| **`EVT[1]`** | `"mxu_to_tma"` | `Pipe 2 (MXU) → Pipe 0 (TMA_LD)` | **`3.1` `gemm_int8` 块内 WAR**（仅 `k_chunks >= 3`）：通知 `TMA_LD` 旧 Ping/Pong 块已读完可覆写 |
| **`EVT[2]`** | `"mxu_to_ppu"` | `Pipe 2 (MXU) → Pipe 3 (PPU)` | **`3.1` `gemm_int8` 块内 RAW**：通知 `PPU` 全部分块乘加已在 `ACC_BANK` 汇总完毕 |
| **`EVT[3]`** | `"ppu_to_st"` | `Pipe 3 (PPU) → Pipe 1 (TMA_ST)` | **`3.1` `gemm_int8` 块内 RAW**（仅 `out_to_ddr=True`）：通知 `TMA_ST` 量化结果已落盘 `l1_bufs["out"]` |
| **`EVT[4]`** | `"tma_to_ppu"` | `Pipe 0 (TMA_LD) → Pipe 3 (PPU)` | **`3.1` `gemm_int8` 辅助张量 RAW**：独立同步 `Bias / Scale / ZP / Res` 加载，绝不污染 `EVT[0]` K 循环令牌 |
| **`EVT[5]`** | `"tma_to_vec"` | `Pipe 0 (TMA_LD) → Pipe 4 (VEC)` | **`3.1` `vec_p1` 块内 RAW**：专供向量微核同步输入加载（与 `EVT[0]`/`EVT[4]` 隔离消费者管道） |
| **`EVT[13]`** | `"vec_to_st"` | `Pipe 4 (VEC) → Pipe 1 (TMA_ST)` | **`3.1` `vec_p1` 块内 RAW**：专供向量微核同步 `TMA_STORE_2D` 写回（与 `EVT[3]` 隔离生产者管道） |
| **`EVT[6..12, 14]`** | *(跨块保留禁区)* | 跨 Tile WAR (`6..11`) / 跨层 Cascading RAW (`12, 14`) | **`3.2c` `pipe_scheduler` 独占**：自动注入跨 Tile 缓冲区防覆写与跨层 `PPU→MXU(12)` / `PPU→VEC(14)` 级联同步 |
| **`EVT[15]`** | *(架构预留槽)* | Iter-2B 动态控制流 / 集群同步预留 | Iter-1 保持恒 `0`，不分配 |

#### （3）11 个 48-bit Shadow CSR 载荷逐位精确打包公式

`sw/kernels/base.py` 中的 `pack_csr_*` 纯函数严格遵循 [`arch/specs/npu_isa_v1.md`](../../../arch/specs/npu_isa_v1.md) §3.4 位域规范（下表中各不相交位段相加等价于按位或组装，所有未列出的保留高位强制置 `0`）：

**表 3-4：`pack_csr_*` 48-bit Shadow CSR 逐位精确组装公式表**

| `CsrId` 枚举名 | 十六进制编号 | 48-bit 载荷位域精确组装公式（不相交掩码位段合成） |
| :--- | :---: | :--- |
| `CSR_QUANT_0..3` | `0x08..0x0B` | `((scale_is_fp16 & 1) << 42) + ((gran & 3) << 40) + ((shift_amt & 0xFF) << 32) + ((scale_or_l1 & 0xFFFF) << 16) + (zp_or_l1 & 0xFFFF)` |
| `CSR_POSTOP_0..3` | `0x0C..0x0F` | `((res_add_en & 1) << 37) + ((round_mode & 3) << 35) + ((act_type & 7) << 32) + ((clamp_max & 0xFFFF) << 16) + (clamp_min & 0xFFFF)` |
| `CSR_TMA_LD_STRIDE` | `0x18` | `((ext_stride_b & 0xFFFF_FFFF) << 16) + (l1_stride_lines & 0xFFFF)` |
| `CSR_TMA_LD_SHAPE` | `0x19` | `((rows & 0xFFFF) << 32) + ((row_bytes & 0xFFFF) << 16) + (pad_val & 0xFFFF)` |
| `CSR_TMA_LD_ATTR` | `0x1A` | `((sparse_24_en & 1) << 4) + (ld_dtype & 0xF)` |
| `CSR_TMA_ST_STRIDE` | `0x20` | `((ext_stride_b & 0xFFFF_FFFF) << 16) + (l1_stride_lines & 0xFFFF)` |
| `CSR_TMA_ST_SHAPE` | `0x21` | `((rows & 0xFFFF) << 32) + ((row_bytes & 0xFFFF) << 16) + (pad_val & 0xFFFF)` |
| `CSR_TMA_ST_ATTR` | `0x22` | `(st_dtype & 0xF)` |
| `CSR_MXU_SHAPE` | `0x28` | `((sparse & 1) << 47) + ((gemv_fold & 1) << 46) + ((wgt_dtype & 0xF) << 42) + ((M_tiles & 0x3FFF) << 28) + ((N_tiles & 0x3FFF) << 14) + (K_tiles & 0x3FFF)` |
| `CSR_PPU_ATTR` | `0x29` | `((res_l1_addr & 0xFFFF) << 32) + ((dst_stride & 0xFFFF) << 16) + ((res_dtype & 0xF) << 12) + ((postop_id & 3) << 2) + (quant_id & 3)` |
| `CSR_VEC_SHAPE` | `0x30` | `((row_bcast_en & 1) << 47) + ((rows & 0x7FFF) << 32) + ((vec_len & 0xFFFF) << 16) + (row_stride_lines & 0xFFFF)` |

#### （4）5 项白盒契约（`OpFamily`）、`TacticPool` 与 `TensorBinding` 核心数据原型

为让下游 `3.2b` 全局调度器在不感知算子内部实现细节的前提下完成策略择优与统一驻留绑定，`sw/compiler/ir/op_contract.py` 冻结了 Contract v2 的 5 项白盒契约数据结构与 `OpFamily / TacticPool` 接口原型（`sw/kernels/base.py` 与 `sw/kernels/registry.py` 统一重导出）：

```python
@dataclass(frozen=True)
class OpTrait:
    op_kind: str
    axis_dependencies: Dict[str, str]
    splittable_axes: Tuple[str, ...]
    reduction_axes: Tuple[str, ...] = ()
    online_reduction_mode: str = "none"
    uses_acc: bool = False
    supported_ranks: Tuple[int, ...] = (2,)
    cascadable_in: bool = True
    cascadable_out: bool = True
    role_specs: Tuple[TensorRoleSpec, ...] = ()
    cascadable_strip_axes: Tuple[str, ...] = ()

@dataclass(frozen=True)
class LayoutDtypeSpec:
    input_layouts: Dict[str, str]
    output_layout: str
    supported_dtypes: Tuple[Tuple[str, str, str], ...]
    weight_pack_format: str = "NONE"
    has_weight_packer: bool = False
```

```python
@dataclass(frozen=True)
class ResourceDemand:
    l1_buffers: Dict[str, BufferDemand]
    l1_total_lines: int
    l1_bg_lines: Tuple[int, int, int, int]
    uses_acc: bool
    acc_banks: int
    acc_bytes: int
    lut_bytes: int
    agu_slots: int
    srf_regs: int
    event_slots: Tuple[int, ...]
    hw_loop_levels: int

@dataclass(frozen=True)
class FusionShardingSpec:
    ppu_fusable_epilogues: Tuple[str, ...]
    ppu_epilogue_order: Tuple[str, ...]
    supported_sharding_modes: Tuple[str, ...]
    requires_cross_core_reduce: bool = False
```

```python
@dataclass(frozen=True)
class TacticProposal:
    op_kind: str
    tactic_id: str
    tier: int
    m_tile: int; k_tile: int; n_tile: int
    m_chunks: int; k_chunks: int; n_chunks: int
    loop_order: str
    inter_tile_pp: bool
    resources: ResourceDemand
    expected_bindings: Tuple[TensorBinding, ...]
    pipe_cycles: PipeCycleBreakdown
    ddr_read_bytes: int
    est_mfu: float
    notes: str = ""
    tile_axes: Dict[str, int] = field(default_factory=dict)
    chunk_axes: Dict[str, int] = field(default_factory=dict)
    strip_axis: Optional[str] = None
    strip_row_stride_lines: int = 0
    candidate_layouts: Dict[str, str] = field(default_factory=dict)
    supported_consumer_modes: Tuple[str, ...] = ("ddr", "single_l1", "strip_l1")
```

```python
class OpFamily(ABC):
    def get_trait(self, op_attrs: Optional[Dict[str, Any]] = None) -> OpTrait: ...
    def layout_dtype(self) -> LayoutDtypeSpec: ...
    def pack_weights(self, w_q: Sequence[int], *, k_total: int, n_total: int,
                     k_tile: int, n_tile: int, k_chunks: int, n_chunks: int) -> bytes: ...
    def resources(self, m_tile: int, k_tile: int, n_tile: int, *, k_chunks: int = 1,
                  bias_en: bool = False, res_add_en: bool = False,
                  per_channel: bool = False, double_buf: bool = False) -> ResourceDemand: ...
    def resources_for_axes(self, tile_axes: Dict[str, int], chunk_axes: Dict[str, int],
                           env: TacticEnv) -> ResourceDemand: ...
    def bind_roles(self, node_inputs: Sequence[str], node_outputs: Sequence[str],
                   node_attrs: Optional[Dict[str, Any]] = None) -> Dict[str, str]: ...
    def query_tactics(self, env: TacticEnv, cost_cache: Optional[CostCacheProtocol] = None,
                      *, filter_by_budget: bool = False) -> List[TacticProposal]: ...
    def fusion_sharding(self) -> FusionShardingSpec: ...
    def emit_ops(self, spec: TileSpec) -> List[Any]: ...
    def emit_segment(self, spec: TileSpec) -> KernelSegment: ...
```

**表 3-5：5 项白盒契约、`TacticPool`、统一 `TensorBinding` 与两级代价模型协同映射表**

| 组件与入口 | 所在模块 | 核心语义与运行期裁决规则 |
| :--- | :--- | :--- |
| **`OpFamily` 5 项白盒契约**<br>(`get_op_family(op_kind)`) | `sw/compiler/ir/op_contract.py`<br>`sw/kernels/base.py`<br>`sw/kernels/registry.py` | 全部 4 个 Iter-1 算子均继承 `MicroKernelTemplate(OpFamily)`：`gemm_int8` 声明 `uses_acc=True`、6D 分形 `pack_weights()` 回调（`sw/kernels/gemm_int8.py::pack_fractal_weight_int8` 单源实现，由 `3.2b` `sw/compiler/backend/weight_packer.py` 委托调用并封装 64B 对齐）与 PPU 尾融合；3 个 VEC 算子声明 `uses_acc=False`（`acc_bytes=0`），解除大维度 VEC 的 ACC `16 KB` 误拦截。 |
| **`TacticPool` 两档策略池**<br>(`@register_tactic` / `query_op_tactics`) | `sw/kernels/base.py`<br>`sw/kernels/gemm_int8.py`<br>`sw/kernels/vec_p1.py` | Tier-1 覆盖 100% 合法形状保底（`tier1_fallback` / `tier1_vec_row_strip`）；Tier-2 挂载特化策略（`tier2_single_macro` / `tier2_a_stationary_mn` / `tier2_b_stationary_nm` / `tier2_ksplit_doublebuf` / `tier2_vec_l1_cascade`），支持零侵入装饰器扩展。 |
| **统一 `TensorBinding` 解析**<br>(`KernelExtraConfig.from_tile_spec`) | `sw/compiler/ir/schedule_ir.py`<br>`sw/kernels/base.py` | 优先解析 `spec.tensor_bindings`：输入 `a/b/bias/res/scale/zp` 由 `already_loaded` 决定是否跳过 `TMA_LOAD_2D`，输出 `out` 由 `keep_in_l1` 决定是否跳过 `TMA_STORE_2D`；仅当某张量不在 `tensor_bindings` 中时回退读取旧 `extra` 开关。 |
| **两级代价估算**<br>(`hw_cost_primitives` + `TacticCostCache`) | `sw/common/hw_cost_primitives.py`<br>`sw/kernels/tactic_cost_cache.py` | Level-1 调用共享原语库计算 5 管道解析周期（`cost_source="analytical"`）；Level-2 查询 `TacticCostCache`，命中 `(sku, op_kind, tactic_id, shape_key)` 时以 `ca_model` 实测周期严格覆盖解析估算（`cost_source="ca_cache"`）。 |

---

### 3.5 六条数学不变量与算例

> **核心机制：为什么每次发射指令前都要过这 6 道安检门？**  
> 本芯片没有操作系统虚拟内存保护，也没有硬件自动 Cache 兜底——一旦传入的片上地址算错 1 行或双缓冲掩码撞车，芯片就会静默踩烂隔壁张量甚至永久卡死。其中最容易让读者发懵的是第 2 条 **`pp_xor`（乒乓异或掩码）**：为了省掉加法器进位延迟，硬件 `@AGU` 切 Ping/Pong 缓冲区不用“加/减偏移量”，而是像**拨动开关一样，只把地址的某一个二进制位在 `0` 和 `1` 之间单拍翻转（`addr ^ pp_xor`）**。因此缓冲区起点和终点都绝不能碰到这个“开关位”——否则一拨开关，Pong 区间就会折叠回 Ping 自己的肚子里发生自相残杀！

微核每次调用 `emit(spec)` 前，必须先通过以下 6 条数学不变量校验，将一切硬件越界、地址混叠或信号量溢出隐患消灭在指令发射之前：

1. **不变量 1（双 `ACC` Bank `16 KB` 物理容量上限）**：  
   $$b_{\text{acc}} \in \{0, 1\}, \qquad \text{Bytes}_{\text{acc}} = \left\lceil \frac{M_t}{16} \right\rceil \times \left\lceil \frac{N_t}{16} \right\rceil \times (16 \times 16 \times 4\text{ B}) \le 16,384\text{ B} \iff M_{\text{tiles}} \cdot N_{\text{tiles}} \le 16$$
   - *具体小算例*：宏块 `(M_t, K_t, N_t) = (64, 64, 64)` 时，$M_{\text{tiles}}=4, N_{\text{tiles}}=4$，需 $16 \times 1,024 = 16,384\text{ B}$，恰好满载放行；若传入 `(64, 32, 128)`，则 $4 \times 8 \times 1,024 = 32,768\text{ B} > 16\text{ KB}$，当场以 `E_KRN_ACC_OOB` 拒绝（Iter-2B `flash_attn_online_softmax` 额外校验另一独立 Bank `acc_o_bank_id != acc_bank_id` 的 `d_head` 输出块同样 $\le 16\text{ KB}$）。
2. **不变量 2（`pp_xor` 无进位串扰与 Ping/Pong 全区间展开零重叠）**：  
   对任意启用双缓冲（`pp_xor > 0`）的 `L1Slice(base, cnt, pp_xor)`，硬件 `@AGU` 通过按位异或 `addr ^ pp_xor` 切换 Ping/Pong，而非算术加减。为保证异或翻转后整个连续区间 `[base, base + cnt - 1]` 整体平移且绝不发生位进位折叠自交，强制要求：
   $$(\text{pp\_xor} \ \& \ (\text{pp\_xor} - 1)) = 0, \qquad (\text{base} \ \& \ \text{pp\_xor}) = 0, \qquad ((\text{base} + \text{cnt} - 1) \ \& \ \text{pp\_xor}) = 0$$
   随后将全部 `l1_bufs` 展开为物理区间集合 $\mathcal{I} = \bigcup \{[\text{base}, \text{base}+\text{cnt}),\, [\text{base}\oplus\text{pp\_xor}, (\text{base}\oplus\text{pp\_xor})+\text{cnt})\}$，按起点排序后校验相邻区间 `prev_hi <= cur_lo`、上界 `hi <= (sku_l1_kb * 1024) // 32` 且各 `cnt` 不低于张量规范最小行数。
   - *正反小算例*：`base = 0x0800, cnt = 96, pp_xor = 0x0080 (128)` $\to$ `0x0800 & 0x0080 == 0` 且 `(0x0800 + 95) & 0x0080 = 0x085F & 0x0080 == 0`，展开为不相交的 Ping `[0x0800, 0x0860)` 与 Pong `[0x0880, 0x08E0)`，合法通过；反之若误设 `base = 0x0040, cnt = 64, pp_xor = 0x0040`（违反 `base & pp_xor == 0`）或 `base = 0x0000, cnt = 96, pp_xor = 0x0040`（末端 `95 & 64 = 64 != 0`，导致 Ping `[0, 96)` 与 Pong `[64, 160)` 在 `[64, 96)` 严重自重叠），立刻以 `E_KRN_L1_OOB_OR_OVERLAP` 拦截！
3. **不变量 3（事件槽域 `[0..15]`、两两互异与 4-bit 计数器防溢出）**：  
   所有激活的事件槽 $e_i \in [0, 15]$ 且 $i \ne j \implies e_i \ne e_j$（杜绝多条同步边共用同一计数器引发的虚假唤醒）；双缓冲流水设计限制任意时刻单个事件槽在途未消费令牌峰值 $\max(\text{in\_flight}) \le 2 \ll 15$，从根源上免疫 4-bit 硬件信号量上溢异常（`EVENT_OVF`）。
4. **不变量 4（`@AGU` 槽位、外部基址与 CSR / 数据对齐约束）**：  
   `agu_slots` 取值于 `[0..7]` 且两两互异、数量满足微核最低需求（`gemm_int8` 在 `k_chunks >= 3` 时 $\ge 6$ 槽；`bias_add_int8` 在 `m_valid > 1` 时 $\ge 2$ 槽）；`ext_base_ids` 均在 `[0..7]`；`quant_slot, postop_slot ∈ [0..3]`，`shift_amt ∈ [0..47]`，`clamp_min <= clamp_max`，`postop_cfg.res_add_en == int(spec.res_add_en)`，且 Iter-1 禁止置位 P2 专属 `gemv_fold_en`。
5. **不变量 5（有效尾块边界包含关系）**：  
   强制 $1 \le m_{\text{valid}} \le M_t$、$1 \le n_{\text{valid}} \le N_t$、$1 \le k_{\text{last\_valid}} \le K_t$，确保尾块裁边窗口非空且严格被片上对齐宏块包裹。
6. **不变量 6（退场事件净零守恒）**：  
   微核生成的局部指令流在展开所有硬件循环迭代后，对任意块内事件槽 $e \in \{0..5, 13\}$ 恒满足动态发射总次数等于消费等待总次数：
   $$\sum_{\text{dynamic trace}} \mathbf{1}[\text{SET\_EVENT}(e)] - \sum_{\text{dynamic trace}} \mathbf{1}[\text{WAIT\_EVENT}(e, \text{consume}=1)] = 0$$
   保证微核退场移交控制权时，所有块内事件槽余量严格清零（$\text{EVT}[e] = 0$）。

---

## 4. gemm_int8 全分支微核详设

### 4.1 物理直觉、片上布局图解与专属合法性校验

> **设计要点：先懂三件事，再看指令表与公式**
> 1. **数据怎么切（“大仓库 → 四隔间灶台 → 固定铁锅”两级分块）**：把片外 DDR 当成“大仓库”，片上 `256 KB L1` 当成“带 4 个独立隔间（`BG0..BG3`）的灶台”，`MXU` 是一口每次固定炒 `16×8×16` 一小份菜的“铁锅”（见 **图 1-3** 与 **图 4-1**）。模型矩阵往往高达上千维，既不能一次塞进灶台，也不能让软件按 `16×8×16` 一口口手发指令（那样指令碎成渣）。所以软件只做第 1 级切分——按灶台容量切成宏块 `(M_t, K_t, N_t)`，把左矩阵 `A` 放 `BG0`、把已离线重排成 6D 分形砖的权重 `B` 放 `BG1`；然后每个 K-Chunk 只发 **1 条 `MXU_GEMM`**，硬件自动在内部切出第 2 级 `16×8×16` 微块连续扫完整个宏块！
> 2. **为什么双缓冲不互相踩（两副案板 + 两张通行证）**：当内积维 $K$ 大到灶台一次装不下（切为 `k_chunks` 段）时，搬菜工（`TMA_LD`）和厨师（`MXU`）共享 Ping/Pong 两副案板，靠两张硬件通行证交接——**`EVT[0] (RAW)`** 表示“菜洗好了，厨师可以下锅”，**`EVT[1] (WAR)`** 表示“这副案板上的菜已下锅，搬菜工可以放下一批菜”。当 `k_chunks = 1`（只用 Ping）或 `k_chunks = 2`（Chunk 0 用 Ping、Chunk 1 用 Pong）时，两副案板根本不会覆写，**0 次 `WAR`、0 条硬件循环**；只有 `k_chunks >= 3`（Chunk 2 要覆写 Ping）时才启动 `LOOP + @AGU` 双缓冲循环，且收尾阶段搬菜工必须把最后一张多余的 `WAR` 通行证撕掉（`WAIT EVT[1]`），绝不留给下一层引发计数器泄漏！
> 3. **怎么保护非对齐尾块（三道门防线）**：真实张量宽高（如 `M=13, K=67, N=25`）常不是 `16` 或 `8` 的倍数。**进门（`TMA_LD`）** 只按真实有效行数 `m_valid` 与有效字节宽读 DDR，多出来的片上对齐空位硬件自动填激活零点 `act_zp`（而权重打包早已把对应补齐列填成 `0`，乘积恒为 `0` 绝不污染内积）；**循环尾（K-Tail）** 若 $K$ 最后一块不够满宽 `K_t`，直接把它剥离出稳态 `@AGU` 循环单独按精确宽度 `k_last_valid` 搬运，杜绝越界读未分配 DDR；**出门（`TMA_ST`）** 按 `(m_valid, n_valid)` 驱动 AXI 字节掩码 `WSTRB` 像遮蔽胶带一样只写真实字节，绝不踩脏相邻业务内存。

```mermaid
flowchart LR
    subgraph L1_MEM["片上 256 KB L1 四分区无冲突布局"]
        A_BUF["BG0: 激活 A (Ping/Pong)<br/>2D 行主序 INT8"]
        B_BUF["BG1: 权重 B (Ping/Pong)<br/>6D 分形 128 B/微块"]
        AUX_BUF["BG3: 辅助参数区<br/>Bias / Scale,ZP / Res"]
        OUT_BUF["BG2: 输出与级联区<br/>Out INT8 行主序"]
    end

    subgraph EXEC["MXU - ACC - PPU 硬件流式融合通路"]
        MXU_HW["MXU_GEMM 脉动阵列<br/>16x8x16 微块流式吞吐"]
        ACC_HW["ACC_BANK0/1 (16 KB)<br/>Tile-Major INT32 累加"]
        PPU_HW["PPU_STORE 融合出站<br/>偏置 + 定点缩放 + 激活 + 残差"]
    end

    A_BUF -->|"128 B/cyc"| MXU_HW
    B_BUF -->|"128 B/cyc"| MXU_HW
    MXU_HW --> ACC_HW --> PPU_HW
    AUX_BUF --> PPU_HW
    PPU_HW --> OUT_BUF
```

**图 4-1：4-BG 无冲突 `L1` 分区与 `MXU → ACC → PPU` 硬件流式融合数据通路**

对照 **图 4-1** 与 **图 1-3**，下面展开 `GemmInt8Kernel` 的精确片上排布、`PPU_STORE` 五级算术公式与出厂校验门禁：

- **两级分块软硬协同映射与 `PPU_STORE` 位精确融合数据通路**：  
  `GemmInt8Kernel` 通过 `CSR_MXU_SHAPE` 将软件 L1 宏块 `(M_t, K_t, N_t)` 无缝桥接至硬件 `16×8×16` 微块流式状态机：
  1. **片上规范数据排布（4-BG 物理隔离零冲突供数）**：记微块网格数 $M_{\text{tiles}} = \lceil M_t / 16 \rceil$、$K_{\text{tiles}} = \lceil K_t / 8 \rceil$、$N_{\text{tiles}} = \lceil N_t / 16 \rceil$。
     - **左矩阵激活 `A`（驻 `BG0`）**：保持自然 2D 行主序 `[M_tiles * 16, K_tiles * 8]` INT8，L1 行步长 $\text{a\_l1\_stride} = \lceil (K_{\text{tiles}} \times 8) / 32 \rceil$ Lines；
     - **右矩阵权重 `B`（驻 `BG1`）**：由 `3.2b` `sw/compiler/backend/weight_packer.py` 委托调用 `3.1 GemmInt8Kernel.pack_weights()`（`pack_fractal_weight_int8`）离线重排为微块分形序 `(k_t, n_t, k0=8, n0=16)` INT8（`0 <= k_t < K_tiles`, `0 <= n_t < N_tiles`）。每个 `8×16` 分形砖占 `128 B = 4` 个连续 32B Line，整个 `(K_t, N_t)` 权重块在 DDR `EXT_BASE_0` 中严格物理连续，单条 `TMA_LOAD_2D` 以 `rows = K_tiles * N_tiles, row_bytes = 128, ext_stride_b = 128, l1_stride_lines = 4` 全速长突发搬入；`MXU` 每拍同时从 `BG0` 与 `BG1` 各取 `128 B/cyc`（4 条 32B Line），物理 Bank 集合正交、零仲裁停顿；
     - **累加器 `ACC`（`0xC000` 或 `0xC800`）**：Tile-Major 排布，微块 `(m_t, n_t)` 位于 `acc_base + (m_t * N_tiles + n_t) * 32`，块内为 `16×16` 行主序 INT32（`32` Lines = `1,024 B`，单 Bank 上限 `16 KB`）。
  2. **单指令驱动微块流与跨 SKU 折叠透明性**：微核将 `(M_tiles, K_tiles, N_tiles)` 写入 `CSR_MXU_SHAPE` 后，**每个 K-Chunk 仅发射 1 条 `MXU_GEMM`**（首块 `acc_en=0` 清零覆写，后续块 `acc_en=1` 原地累加）。硬件 `MXU` 状态机自动遍历全部 $M_{\text{tiles}} \times K_{\text{tiles}} \times N_{\text{tiles}}$ 个 `16×8×16` 微块；在 KV260 `PHYS_K0=2` 折叠网表上，硬件自动把每个微块拆为 $8/2 = 4$ 拍时分复用完成，微核指令一字不改。
  3. **`PPU_STORE` 五级位精确算术流水（锁定 Option A）**：当全部 `k_chunks` 累加完成后，单条 `PPU_STORE` 从 `ACC` 流式读出 INT32，并发从 `BG3` 读取 `INT32 Bias`、可选逐通道（`gran == 1`）`Scale/ZP` 与残差 `Res`，在 64-bit 中间位宽下一次性完成（其中权重 $W$、偏置 $B$ 为**编译期静态常量**，`scale / zp` 为**离线校准统计先验**，而输入激活 $X$ 为**运行期随机动态输入**，由第 ⑤ 级硬件饱和钳位做越界防翻转兜底）：
     - **① INT64 偏置累加（防 INT32 回绕）**：$v = \text{int64}(\text{ACC}[m, n]) + (\text{bias\_en} \;?\; \text{int64}(\text{Bias}[n]) : 0)$；
     - **② 定点乘缩与精确舍入**：令 $p = v \cdot \text{uint64}(\text{scale}[n])$，右移位数 $s = \text{shift\_amt} \in [0, 47]$。当 $s > 0$ 时对幅值 $|p|$ 提取商 $q_0 = |p| \gg s$、余数 $r = |p| \bmod 2^s$ 与半位阈值 $h = 2^{s-1}$：若 `RNE (0)`（向最近偶数舍入）且 $(r > h \lor (r = h \land (q_0 \bmod 2 = 1)))$ 则 $q_1 = q_0 + 1$，若 `RTZ (1)`（向零截断）则 $q_1 = q_0$；恢复正负号后叠加零点 $q = \pm \text{int64}(q_1) + \text{int64}(\text{zp}[n])$；
     - **③ 激活截断**：`NONE(0)` 取 $a = q$；`RELU(1)` 取 $a = \max(q, \text{int64}(\text{zp}[n]))$；`CLAMP(2)/RELU6(3)` 取 $a = \min(\max(q, \text{clamp\_min}), \text{clamp\_max})$；
     - **④ 可选残差融合**：$y_{\text{pre}} = a + (\text{res\_add\_en} \;?\; \text{int64}(\text{Res}[m, n]) : 0)$；
     - **⑤ 终态 INT8 饱和**：$\text{Out}[m, n] = \text{int8}(\min(\max(y_{\text{pre}}, -128), 127))$，写入 `BG2` 输出/级联区（步长 $\text{out\_l1\_stride} = \lceil (N_{\text{tiles}} \times 16) / 32 \rceil$）。

**表 4-1：`GemmInt8Kernel._validate_specific` 专属校验门禁与 `l1_bufs` 最小行数规范表**

| 校验类别 | 精确数学条件 / 必填项 | 失败抛错码 | 工程原因 |
| :--- | :--- | :---: | :--- |
| **驻留与折叠守卫** | ① `a_in_l1` 或 `b_in_l1` 为 `True` $\implies k_{\text{chunks}} = 1$；② `gemv_fold_en == False` | `E_KRN_SHAPE_INVALID`<br>`E_KRN_CSR_RANGE_ERR` | 驻留复用要求整条 $K$ 已在 L1；`gemv_fold_en` 属 Iter-2B，Iter-1 拦截防硬件非法指令异常 |
| **量化/后处理 CSR 域** | `quant_slot, postop_slot ∈ 0..3`、`scale_is_fp16 == 0`、`gran ∈ {0,1}`、`shift_amt ∈ 0..47`、`postop_cfg.res_add_en == int(spec.res_add_en)`、`round_mode ∈ {0,1}`、`act_type ∈ 0..3`、`clamp_min <= clamp_max`、`k_loop_lvl ∈ 0..3` | `E_KRN_CSR_RANGE_ERR` | 严格匹配 Iter-1 PPU 硬件定点位宽与融合开关一致性 |
| **必填 L1 缓冲与最小行数** | `a`: $\ge M_{\text{tiles}}\cdot 16 \cdot a_{\text{stride}}$；`b`: $\ge K_{\text{tiles}}\cdot N_{\text{tiles}}\cdot 4$；`out`: $\ge M_{\text{tiles}}\cdot 16 \cdot \text{out}_{\text{stride}}$；`bias`（`bias_en`）: $\ge 2 N_{\text{tiles}}$；`res`（`res_add_en`）: $\ge \text{min\_out}$；`scale/zp`（`gran==1`）: 各 $\ge N_{\text{tiles}}$ | `E_KRN_BUF_MISSING`<br>`E_KRN_L1_SIZE_SHORT` | 保证每条 `TMA_LOAD_2D` / `MXU_GEMM` / `PPU_STORE` 绝不越出已分配 `L1Slice` |
| **多块双缓冲掩码** | 若 `k_chunks >= 2`：`b.pp_xor > 0` 且（`not a_in_l1` 时）`a.pp_xor > 0` | `E_KRN_PP_REQUIRED` | 防止 Chunk $i+1$ 搬入覆写 Chunk $i$ 正在被 `MXU` 读取的缓冲区 |
| **外存基址 / 事件 / `@AGU`** | 所有需外存搬入/写出的张量须具备 `ext_base_ids[key]`；必填事件 `tma_to_mxu`, `mxu_to_ppu`，外加 `k_chunks>=3` 需 `mxu_to_tma` 与 `len(agu_slots)>=6`、`out_to_ddr` 需 `ppu_to_st`、存在任意 Aux 外存加载需 `tma_to_ppu` | `E_KRN_EXT_BASE_INVALID`<br>`E_KRN_EVENT_INVALID`<br>`E_KRN_AGU_INVALID` | 在发射首条指令前 100% 锁定所有硬件槽位资源 |

---

### 4.2 业界 K 维循环编排对比

**表 4-2：四种 K 维归约主循环流水编排方案优劣对比**

| 候选方案 | 循环与缓冲组织机制 | 稳态每块周期（`k_chunks >= 2`） | `k_chunks = 64` 时指令条数与体积 | 核心缺陷与硬件适配瓶颈 |
| :--- | :--- | :---: | :---: | :--- |
| **方案 1：单缓冲统一循环** | 不开 `pp_xor`，`LOOP(cnt = k_chunks)` 内串行 `Load → WAIT → GEMM → WAIT` | $T_{\text{tma\_ld}} + T_{\text{mxu}}$（无重叠） | ~24 条（`192 B`） | 搬运与计算完全串行，阵列一半时间空等 DMA，MFU 暴跌 `30%–45%` |
| **方案 2：编译器全展开双缓冲** | 不用硬件 `LOOP_BEGIN/END` 与 `@AGU`，在 Python 侧把 `k_chunks` 轮全部平铺展开 | $\max(T_{\text{tma\_ld}}, T_{\text{mxu}})$ | **~460 条（`3.68 KB`）** | 大 $K$ 层单 Tile 即逼近 `4 KB InstFIFO`（512 条指令容量上限），多 Tile 拼接引发严重取指停顿 |
| **方案 3：单模板带谓词统一双缓冲** | GPU SIMT 常见做法：所有 `k_chunks >= 1` 强行进同一 Prologue/Loop/Epilogue，靠谓词屏蔽首尾空拍 | $\max(T_{\text{tma\_ld}}, T_{\text{mxu}})$ | ~55 条（`440 B`） | 本芯片无通用指令级谓词执行（No-SU），`k_chunks=1` 时 Prologue 预取第 2 块会越界，且无法消掉多余的 `WAR` 令牌 |
| **方案 4（我方采纳）：`k_chunks = 1 / 2 / >=3` 三分支特化 + 硬件 `LOOP/@AGU` + K 尾块剥离** | `1` 块走无 `WAR` 直通；`2` 块走无循环 Ping/Pong 展开；`>=3` 块走 Prologue + `LOOP(steady_cnt)` + 可选 K 尾块剥离 + Epilogue 排空 | **$\max(T_{\text{tma\_ld}}, T_{\text{mxu}})$（零气泡满重叠）** | **恒定 ~64 条（`512 B`，$O(1)$ 不随 $K$ 膨胀）** | 仅模板编写时需维护 3 条清晰分支，换来指令体积 $O(1)$、零气泡重叠与 100% 事件净零守恒 |

我方三项核心微架构决策依据如下：
1. **显式拆分 `k_chunks == 1 / 2 / >=3` 三分支**：`k_chunks == 1` 无覆写反依赖，0 次 `WAR`、0 条 `@AGU/LOOP`；`k_chunks == 2` 时 Chunk 0 落 Ping、Chunk 1 落 Pong，物理地址天然隔离，同样无需 `WAR` 与 `@AGU/LOOP` 即可满重叠；仅从 `k_chunks >= 3` 起（Chunk 2 覆写 Chunk 0 所在 Ping）才真正激活 `EVT[1] (WAR)` 与 6 槽 `@AGU0..5` 硬件循环。
2. **非对齐 K 尾块剥离公式（`has_k_tail = (k_last_valid < K_t)`）**：稳态循环固定按满宽 `row_bytes = K_t` 搬运 `A`；若末块有效宽度 `k_last_valid < K_t` 留在循环内会越界读片外 DDR。因此令：
   $$\text{steady\_cnt} = \begin{cases} k_{\text{chunks}} - 3, & \text{if } k_{\text{last\_valid}} < K_t \\ k_{\text{chunks}} - 2, & \text{if } k_{\text{last\_valid}} = K_t \end{cases}$$
   当 `steady_cnt == 0`（如 `k_chunks == 3` 且含 K 尾块）时**完全跳过 `@AGU` 初始化与 `LOOP_BEGIN/END`**，直接在 Prologue 后接 1 步精确 `row_bytes = k_last_valid` 的字面量剥离加载（配 `zero_pad_en=1, pad_val=act_zp`），且 Epilogue 末块 `MXU_GEMM` 始终采用按 `(k_chunks - 1) % 2` 静态算死的确定性字面量地址 `last_a / last_b`，彻底免疫循环次数变化带来的 `@AGU` 相位漂移。
3. **两项微架构防踩坑守则**：① 硬件 `AGU_INIT` 不保证清零前一个 Tile 残留在同一槽位的 `step_reg[lvl]`，因此 4 个 L1 乒乓槽初始化后必须显式发射 4 条 `AGU_STEP(slot, lvl, 0)`；② `Bias / Scale / ZP / Res` 辅助加载安排在 `Drain WAR` 之后、与末块 `MXU` 在 `Pipe 0` 与 `Pipe 2` 上异步并发，经独立 `EVT[4]` 在 `PPU` 入口与 `EVT[2]` 原子汇合。

---

### 4.3 逐分支指令发射与控制流

`GemmInt8Kernel.emit(spec)` 严格按 **Step 1（公共静态 CSR 初始化）→ Step 2（三分支 `Branch A / B / C`）→ Step 3–5（辅助张量异步加载 + `PPU_STORE` + 条件 `TMA_STORE_2D`）** 发射符号指令流。下述 6 张表构成 100% 逐指令 Coding-Ready 规格，开发者无需猜测任何隐含分支或操作数：

#### （1）Step 1：公共静态 CSR 初始化与可复用字面量搬运宏 `emit_load_ab_literal`

**表 4-3：Step 1 静态 CSR 初始化序列（全部三分支共享）与 `emit_load_ab_literal(dst_a, dst_b, off_a, off_b, k_valid_b)` 宏定义**

| 序号 / 宏名 | 发射条件 | 符号指令与精确操作数 / CSR 载荷 | 所属管道与微架构作用 |
| :--- | :--- | :--- | :--- |
| **`S1-01`** | 无条件 | `CFG_SETI(CSR_TMA_LD_ATTR, pack(ld_dtype=INT8, sparse_24_en=0))` | Issue Shadow：锁定主循环输入搬运精度为 `INT8` |
| **`S1-02`** | 无条件 | `CFG_SETI(CSR_MXU_SHAPE, pack(M_tiles, N_tiles, K_tiles, INT8, gemv_fold=0, sparse=0))` | Issue Shadow：锁定单条 `MXU_GEMM` 硬件微块遍历网格 |
| **`S1-03`** | 无条件 | `CFG_SETI(CSR_QUANT_0 + spec.quant_slot, pack_csr_quant(cfg.quant_cfg))` | Issue Shadow：写入定点乘缩 `gran / shift_amt / scale_or_l1 / zp_or_l1` |
| **`S1-04`** | 无条件 | `CFG_SETI(CSR_POSTOP_0 + spec.postop_slot, pack_csr_postop(cfg.postop_cfg))` | Issue Shadow：写入 `res_add_en / round_mode / act_type / clamp_min..max` |
| **`S1-05`** | 无条件 | `CFG_SETI(CSR_PPU_ATTR, pack(res_l1, out_l1_stride, INT8, postop_slot, quant_slot))` | Issue Shadow：`res_l1 = l1_bufs["res"].base_line if res_add_en else 0` |
| **宏 `LD_A` 子段**<br>*(宏内第 1 段)* | **`if not cfg.a_in_l1`** | ① `CFG_SETI(CSR_TMA_LD_SHAPE, rows=m_valid, row_bytes=k_valid_b, pad_val=act_zp & 0xFF)`<br>② `CFG_SETI(CSR_TMA_LD_STRIDE, ext_stride=ext_stride_a, l1_stride=a_l1_stride)`<br>③ `TMA_LOAD_2D(base=ext["a"], dst=dst_a, ext_off32=off_a, use_agu_ext=0, zero_pad_en=1)` | `Pipe 0 (TMA_LD)`：`ext_stride_a` 默认 `k_tile * k_chunks`；越界列硬件自动填 `act_zp` |
| **宏 `LD_B` 子段**<br>*(宏内第 2 段)* | **`if not cfg.b_in_l1`** | ① `CFG_SETI(CSR_TMA_LD_SHAPE, rows=K_tiles*N_tiles, row_bytes=128, pad_val=0)`<br>② `CFG_SETI(CSR_TMA_LD_STRIDE, ext_stride=128, l1_stride=4)`<br>③ `TMA_LOAD_2D(base=ext["b"], dst=dst_b, ext_off32=off_b, use_agu_ext=0, zero_pad_en=0)` | `Pipe 0 (TMA_LD)`：整块连续长突发搬运 6D 分形权重砖（每砖 `128 B = 4 Lines`） |

#### （2）Step 2 · Branch A（`spec.k_chunks == 1`）：单块直通与 `a_in_l1 / b_in_l1` 条件跳过

**表 4-4：`Branch A (k_chunks == 1)` 精确指令发射顺序表与 `EVT[0]` 守卫语义**

| 顺序步 | 条件守卫 | 发射符号指令与精确参数 | 管道与 `EVT[0] / EVT[2]` 计数变化 |
| :---: | :--- | :--- | :--- |
| **`A-01`** | `if not cfg.a_in_l1` | 展开宏 **`LD_A`**`(dst_a=a_ping, off_a=ext_off_a0, k_valid_b=cfg.k_last_valid)` | `Pipe 0`：L1 级联或 `"MN"` `A-stationary` 内块置 `a_in_l1=True` 时**跳过全部 3 条** |
| **`A-02`** | `if not cfg.b_in_l1` | 展开宏 **`LD_B`**`(dst_b=b_ping, off_b=ext_off_b0)` | `Pipe 0`：`"NM"` `B-stationary` 内块置 `b_in_l1=True` 时**跳过全部 3 条** |
| **`A-03`** | 当前实现无条件<br>*(见下方守卫注)* | `SET_EVENT(src_pipe=Pipe 0: TMA_LD, mask=1 << e_raw)` | `Pipe 0` 退休置位：`EVT[0]: 0 → 1` |
| **`A-04`** | 同上 | `WAIT_EVENT(dst_pipe=Pipe 2: MXU, mask=1 << e_raw, consume=1)` | `Pipe 2` 队头消费：`EVT[0]: 1 → 0` |
| **`A-05`** | 无条件 | `MXU_GEMM(dst=acc_addr, src0=a_ping, src1=b_ping, act_dtype=INT8, acc_en=0, wgt_same_as_act=1)` | `Pipe 2`：`acc_en=0` 清零覆写目标 `ACC_BANK`（0 次 `WAR`、0 条 `@AGU/LOOP`） |
| **`A-06`** | 无条件 | `SET_EVENT(src_pipe=Pipe 2: MXU, mask=1 << e_m2p)` | `Pipe 2` 退休置位：`EVT[2]: 0 → 1`（交棒 Step 3–5 `PPU_STORE`） |

> **`Branch A` 中 `EVT[0]` 同步与条件省略守卫精确说明**：在 `3.2b` 签发的所有合法 GEMM 调度中，单块至少需从片外加载 `A` 或 `B` 之一（`"MN"` 复 `A` 搬 `B`，`"NM"` 复 `B` 搬 `A`，L1 级联复 `A` 搬 `B`，绝不出现 `a_in_l1=True` 且 `b_in_l1=True` 同现）；`sw/kernels/gemm_int8.py`（L280–281）因此在 `A-03/A-04` 固定成对发射 `SET/WAIT EVT[0]`——即使自定义测试同时置 `a_in_l1=b_in_l1=True`，该成对屏障也严格保持 `#SET == #WAIT` 净零守恒、绝不死锁。若未来引入“双输入全驻留 L1 零 DMA”极小片上子图，可在 `A-03/A-04` 外包裹条件守卫 **`if not (cfg.a_in_l1 and cfg.b_in_l1)`**（同步在 `_validate_specific` 放宽 `tma_to_mxu` 必填校验），即可省去该 2 条空屏障指令（已列入 §6.3 表 6-4 已知微优化项）。

#### （3）Step 2 · Branch B（`spec.k_chunks == 2`）：无 `WAR` 双块 Ping/Pong 精确发射顺序

`validate()` 已保证 `k_chunks >= 2` 时 `a_in_l1 == False`、`b_in_l1 == False` 且 `a.pp_xor > 0, b.pp_xor > 0`。记 `a_pong = a_ping ^ a.pp_xor`、`b_pong = b_ping ^ b.pp_xor`：

**表 4-5：`Branch B (k_chunks == 2)` 无 `WAR` 双块 Ping/Pong 精确指令发射顺序表**

| 顺序步 | 发射符号指令与精确参数 | 管道与 `EVT[0] / EVT[2]` 计数变化 | 关键设计意图 |
| :---: | :--- | :--- | :--- |
| **`B-01`** | 展开宏 `emit_load_ab_literal(a_ping, b_ping, ext_off_a0, ext_off_b0, k_valid_b=spec.k_tile)` | `Pipe 0`：搬 Chunk 0 满宽 `k_tile` 入 Ping | 满块加载，无需尾块裁切 |
| **`B-02`** | `SET_EVENT(Pipe 0: TMA_LD, 1 << e_raw)` | `EVT[0]: 0 → 1` (`RAW C0`) | 放行 `MXU` 启动 `C0` |
| **`B-03`** | 展开宏 `emit_load_ab_literal(a_pong, b_pong, ext_off_a0 + k_step_ext_a_b, ext_off_b0 + k_step_ext_b_b, k_valid_b=cfg.k_last_valid)` | `Pipe 0`：搬 Chunk 1 精确尾宽 `k_last_valid` 入 Pong | Pong 与 Ping 物理隔离，**免等 `WAR`**，同时天然支持非对齐 K 尾块 |
| **`B-04`** | `SET_EVENT(Pipe 0: TMA_LD, 1 << e_raw)` | `EVT[0]: 1 → 2` (`RAW C1`，在途峰值 `= 2`) | 与 `MXU C0` 异步重叠推进 |
| **`B-05`** | `WAIT_EVENT(Pipe 2: MXU, 1 << e_raw, consume=1)` | `EVT[0]: 2 → 1` | 确认 Ping 槽 `C0` 就绪 |
| **`B-06`** | `MXU_GEMM(acc_addr, a_ping, b_ping, INT8, acc_en=0, wgt_same_as_act=1)` | `Pipe 2`：`acc_en=0` 初始化累加器 | 与 `B-03` 搬运 `C1` 并行 |
| **`B-07`** | `WAIT_EVENT(Pipe 2: MXU, 1 << e_raw, consume=1)` | `EVT[0]: 1 → 0` | 确认 Pong 槽 `C1` 就绪 |
| **`B-08`** | `MXU_GEMM(acc_addr, a_pong, b_pong, INT8, acc_en=1, wgt_same_as_act=1)` | `Pipe 2`：`acc_en=1` 累加 `C1` 进同一 `ACC_BANK` | `EVT[0]` 彻底归 `0` |
| **`B-09`** | `SET_EVENT(Pipe 2: MXU, 1 << e_m2p)` | `EVT[2]: 0 → 1` | 交棒 Step 3–5 `PPU_STORE` |

#### （4）Step 2 · Branch C（`spec.k_chunks >= 3`）：五阶段硬件循环、K 尾块剥离与 Epilogue 排空

预先解包 6 个互异 `@AGU` 槽位 `(s_ald, s_amx, s_bld, s_bmx, s_ea, s_eb) = spec.agu_slots[:6]`，取 `lvl = cfg.k_loop_lvl`、`has_k_tail = (cfg.k_last_valid < spec.k_tile)`、`steady_cnt = (k_chunks - 3) if has_k_tail else (k_chunks - 2)`：

**表 4-6：`Branch C (k_chunks >= 3)` 完整五阶段控制流与精确指令发射顺序表**

| 阶段 | 发射守卫 | 精确指令发射序列（按代码行序 1:1 展开） | `EVT[0] (RAW)` / `EVT[1] (WAR)` 与相位说明 |
| :--- | :--- | :--- | :--- |
| **`C0. @AGU` 初始化** | **`if steady_cnt > 0`** | ① `AGU_INIT(s_ald, L1, a_ping, a.pp_xor, 1<<lvl)`；`AGU_INIT(s_amx, L1, a_pong, a.pp_xor, 1<<lvl)`<br>② `AGU_INIT(s_bld, L1, b_ping, b.pp_xor, 1<<lvl)`；`AGU_INIT(s_bmx, L1, b_pong, b.pp_xor, 1<<lvl)`<br>③ `AGU_INIT(s_ea, EXT, off_a0 + 2*step_a)`；`AGU_INIT(s_eb, EXT, off_b0 + 2*step_b)`<br>④ 4 条显式 `AGU_STEP(s_ald/s_amx/s_bld/s_bmx, lvl, 0)` + 2 条 `AGU_STEP(s_ea/s_eb, lvl, step_a / step_b)` | 共 12 条配置指令；`agu_mask = (1<<s_ald) + ... + (1<<s_eb)`；`steady_cnt==0` 时整段跳过 |
| **`C1. Prologue`** | 无条件 | ① 宏 `emit_load_ab_literal(a_ping, b_ping, off_a0, off_b0, k_tile)` + `SET_EVENT(TMA_LD, e_raw)`<br>② 宏 `emit_load_ab_literal(a_pong, b_pong, off_a0+step_a, off_b0+step_b, k_tile)` + `SET_EVENT(TMA_LD, e_raw)`<br>③ `WAIT_EVENT(MXU, e_raw)` + `MXU_GEMM(acc_addr, a_ping, b_ping, acc_en=0)` + `SET_EVENT(MXU, e_war)` | 预填 `C0→Ping, C1→Pong`，启动首块 `MXU C0`；离开时 **`RAW=1, WAR=1`** |
| **`C2. Steady Loop`** | **`if steady_cnt > 0`** | **`LOOP_BEGIN(lvl, count=steady_cnt, end_pc_off=len(body_ops)+1)`**（默认 `11+1 = 12`）：<br>1) `WAIT_EVENT(TMA_LD, e_war, consume=1)`<br>2–4) *(若 `not a_in_l1`)* `CSR_TMA_LD_SHAPE(m_valid, k_tile, act_zp)` + `STRIDE(ext_stride_a, a_l1_stride)` + `TMA_LOAD_2D_AGU(ext["a"], @s_ald, @s_ea, zero_pad_en=1)`<br>5–7) `CSR_TMA_LD_SHAPE(K_tiles*N_tiles, 128, 0)` + `STRIDE(128, 4)` + `TMA_LOAD_2D_AGU(ext["b"], @s_bld, @s_eb, zero_pad_en=0)`<br>8) `SET_EVENT(TMA_LD, e_raw)`<br>9) `WAIT_EVENT(MXU, e_raw, consume=1)`<br>10) `MXU_GEMM(acc_addr, @s_amx, @s_bmx, acc_en=1)`<br>11) `SET_EVENT(MXU, e_war)`<br>**`LOOP_END(lvl, agu_update_mask=agu_mask)`** | 每轮净变化 `ΔRAW = +1-1 = 0, ΔWAR = -1+1 = 0`；`LOOP_END` 单拍同步翻转 4 个 L1 槽并步进 2 个 EXT 槽；循环退出恒保持 **`RAW=1, WAR=1`** |
| **`C3. K-Tail Peel`** | **`if has_k_tail`**<br>(`k_last_valid < k_tile`) | 令 `last_idx = k_chunks - 1`；按奇偶静态求字面量：`ld_a/b_tail = ping if (last_idx%2==0) else pong`、`mx_a/b_prev = ping if ((last_idx-1)%2==0) else pong`：<br>① `WAIT_EVENT(TMA_LD, e_war)` → 宏 `emit_load_ab_literal(ld_a_tail, ld_b_tail, off_a0 + last_idx*step_a, off_b0 + last_idx*step_b, k_valid_b=cfg.k_last_valid)` → `SET_EVENT(TMA_LD, e_raw)`<br>② `WAIT_EVENT(MXU, e_raw)` → `MXU_GEMM(acc_addr, mx_a_prev, mx_b_prev, acc_en=1)` → `SET_EVENT(MXU, e_war)` | 末块激活按精确 `row_bytes = k_last_valid` 加载防 DDR 越界读；同样保持 **`RAW=1, WAR=1`** |
| **`C4. Epilogue`** | 无条件 | 令 `last_a/last_b = ping if ((k_chunks - 1) % 2 == 0) else pong`：<br>① **`WAIT_EVENT(Pipe 0: TMA_LD, 1 << e_war, consume=1)`** *(排空末枚残余 `WAR`!)*<br>② `WAIT_EVENT(Pipe 2: MXU, 1 << e_raw, consume=1)`<br>③ `MXU_GEMM(acc_addr, last_a, last_b, INT8, acc_en=1, wgt_same_as_act=1)`<br>④ `SET_EVENT(Pipe 2: MXU, 1 << e_m2p)` | **`WAR: 1→0`、`RAW: 1→0`、`EVT[2]: 0→1`**；确定性奇偶字面量免疫 `@AGU` 退出相位漂移 |

**表 4-7：`k_chunks >= 3` 稳态双缓冲 6 槽 `@AGU0..5`（别名 `0xEF00..0xEF05`）配置与乒乓相位对齐表**

| `@AGU` 槽位与角色 | 模式 `mode` | 初始值 `init` | `pp_xor` 掩码 | `AGU_STEP[lvl]` | 第 1 轮稳态（`i=2`）实际寻址 | `LOOP_END` 翻转后（`i=3`）实际寻址 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **`slot 0` (`s_ald`, `0xEF00`)** | `1 (L1)` | `a_ping` | `a.pp_xor` | `0`（显式清零） | **`a_ping`**（覆写已算完的 `C0` 槽装 `C2`） | **`a_pong`**（覆写已算完的 `C1` 槽装 `C3`） |
| **`slot 1` (`s_amx`, `0xEF01`)** | `1 (L1)` | **`a_pong`** | `a.pp_xor` | `0`（显式清零） | **`a_pong`**（读取已就绪的 `C1` 计算） | **`a_ping`**（读取刚搬完的 `C2` 计算） |
| **`slot 2` (`s_bld`, `0xEF02`)** | `1 (L1)` | `b_ping` | `b.pp_xor` | `0`（显式清零） | **`b_ping`**（装入分形权重块 `C2`） | **`b_pong`**（装入分形权重块 `C3`） |
| **`slot 3` (`s_bmx`, `0xEF03`)** | `1 (L1)` | **`b_pong`** | `b.pp_xor` | `0`（显式清零） | **`b_pong`**（读取分形权重块 `C1`） | **`b_ping`**（读取刚搬完的 `C2`） |
| **`slot 4` (`s_ea`, `0xEF04`)** | `0 (EXT)` | `off_a + 2 * step_a` | `0` | `+k_step_ext_a_b` | `off_a + 2 * K_t`（Chunk 2 激活偏移） | `off_a + 3 * K_t`（Chunk 3 激活偏移） |
| **`slot 5` (`s_eb`, `0xEF05`)** | `0 (EXT)` | `off_b + 2 * step_b` | `0` | `+k_step_ext_b_b` | `off_b + 2 * step_b`（Chunk 2 权重偏移） | `off_b + 3 * step_b`（Chunk 3 权重偏移） |

#### （5）Step 3–5：辅助张量异步并发加载、`PPU_STORE` 与条件 `TMA_STORE_2D`

**表 4-8：Step 3–5 通用后处理尾段（`Aux` 异步并发 + `PPU_STORE` + 条件 `TMA_STORE_2D`）精确发射表**

| 阶段与条件守卫 | 发射符号指令与精确参数 | 管道并发与事件状态变化 |
| :--- | :--- | :--- |
| **Step 3a: `Bias` 搬入**<br>`spec.bias_en and not cfg.bias_in_l1` | `CSR_TMA_LD_ATTR(INT32)` + `SHAPE(rows=N_tiles, row_bytes=64, pad=0)` + `STRIDE(64, 2)` + `TMA_LOAD_2D_LIT(ext["bias"], l1["bias"].base, off_bias, zero_pad_en=0)`；置 `aux_loaded = True` | `Pipe 0` 与末块 `MXU` 并行；每个输出微块 `16 × 4B = 64 B = 2 Lines` |
| **Step 3b: Per-Ch `Scale/ZP`**<br>`gran == 1 and not cfg.quant_l1_loaded` | `CSR_TMA_LD_ATTR(INT16)` + `SHAPE(rows=N_tiles, row_bytes=32, pad=0)` + `STRIDE(32, 1)` + 连续 2 条 `TMA_LOAD_2D_LIT`（分别装 `l1["scale"]` 与 `l1["zp"]`，共享 CSR）；置 `aux_loaded = True` | `Pipe 0`：每通道 `UINT16 Scale` 与 `INT16 ZP` 各占 `16 × 2B = 32 B = 1 Line / N_tile` |
| **Step 3c: `Residual` 搬入**<br>`spec.res_add_en and not cfg.res_in_l1` | `CSR_TMA_LD_ATTR(INT8)` + `SHAPE(rows=m_valid, row_bytes=n_valid, pad=0)` + `STRIDE(ext_strides_b.get("res", n_valid), out_l1_stride)` + `TMA_LOAD_2D_LIT(ext["res"], l1["res"].base, off_res, zero_pad_en=1)`；置 `aux_loaded = True` | `Pipe 0`：按 `(m_valid, n_valid)` 精确截断搬入残差块至 `BG3` |
| **Step 3d: `PPU` 入口汇合** | • 若 `aux_loaded == True`：`SET_EVENT(Pipe 0: TMA_LD, 1 << e_aux)` + `WAIT_EVENT(Pipe 3: PPU, (1<<e_m2p) + (1<<e_aux), consume=1)`<br>• 若 `aux_loaded == False`：**仅发** `WAIT_EVENT(Pipe 3: PPU, 1 << e_m2p, consume=1)`（**完全省略 `EVT[4]`**） | 双槽同步时 `PPU` 单指令原子消费 `EVT[2]` 与 `EVT[4]`，双双归 `0` |
| **Step 4: `PPU_STORE`**<br>*(无条件)* | `PPU_STORE(dst=l1["out"].base, acc_src=acc_addr, bias_l1=(l1["bias"].base if bias_en else 0), out_dtype=INT8, bias_en=int(spec.bias_en), acc_is_fp32=0)` | `Pipe 3 (PPU)`：五级算术流式出站至 `BG2` |
| **Step 5: 条件 `TMA_STORE_2D`**<br>`if cfg.out_to_ddr` | `SET_EVENT(Pipe 3: PPU, 1 << e_p2s)` → `WAIT_EVENT(Pipe 1: TMA_ST, 1 << e_p2s, consume=1)` → `CSR_TMA_ST_ATTR(INT8)` + `SHAPE(m_valid, n_valid, 0)` + `STRIDE(ext_strides_b.get("out", n_valid), out_l1_stride)` + `TMA_STORE_2D_LIT(ext["out"], off_out, l1["out"].base, clip_en=0)` | `EVT[3]: 0 → 1 → 0`；当 `out_to_ddr == False`（L1 级联）时**整段跳过，0 次 `EVT[3]`** |

---

### 4.4 并发时序、事件归零与周期公式

```mermaid
sequenceDiagram
    participant LD as "Pipe 0: TMA_LD"
    participant MXU as "Pipe 2: MXU"
    participant PPU as "Pipe 3: PPU"
    participant ST as "Pipe 1: TMA_ST"

    Note over LD,MXU: Prologue (预取 C0->Ping, C1->Pong · 启动 C0 计算)
    LD->>LD: "Load A0, B0 -> Ping"
    LD-->>MXU: "SET EVT[0] (+1 RAW, 计=1)"
    LD->>LD: "Load A1, B1 -> Pong"
    LD-->>MXU: "SET EVT[0] (+1 RAW, 计=2)"
    MXU->>MXU: "WAIT EVT[0] (-1, 计=1) + MXU_GEMM C0 (Ping, acc_en=0)"
    MXU-->>LD: "SET EVT[1] (+1 WAR, 计=1)"

    Note over LD,MXU: "Steady LOOP (cnt = steady_cnt, @AGU 自动翻转 Ping/Pong)"
    loop i = 2 .. k_chunks - 1
        LD->>LD: "WAIT EVT[1] (-1 WAR) + Load Ai, Bi -> @AGU_ld"
        LD-->>MXU: "SET EVT[0] (+1 RAW)"
        MXU->>MXU: "WAIT EVT[0] (-1 RAW) + MXU_GEMM C(i-1) (@AGU_mxu, acc_en=1)"
        MXU-->>LD: "SET EVT[1] (+1 WAR)"
    end

    Note over LD,ST: "Epilogue (排空残余 WAR + 末块 MXU 与 Aux 并发 + PPU + Store)"
    LD->>LD: "WAIT EVT[1] (-1 WAR, 计=0) [排空末枚残余 WAR]"
    LD->>LD: "Load Bias / Scale / ZP / Res -> BG3 (与末块 MXU 并行)"
    LD-->>PPU: "SET EVT[4] (+1 Aux, 计=1)"
    MXU->>MXU: "WAIT EVT[0] (-1 RAW, 计=0) + MXU_GEMM C_last (acc_en=1)"
    MXU-->>PPU: "SET EVT[2] (+1 M2P, 计=1)"
    PPU->>PPU: "WAIT EVT[2]+EVT[4] (双槽清 0) + PPU_STORE -> BG2"
    PPU-->>ST: "SET EVT[3] (+1 P2S, 计=1)"
    ST->>ST: "WAIT EVT[3] (-1, 计=0) + TMA_STORE_2D -> DDR (EVT 全归 0)"
```

**图 4-2：`gemm_int8`（`k_chunks >= 3`）五管道 Ping/Pong 双缓冲与 `EVT[0..4]` 并发握手时序图**

图 4-2 三段式双缓冲流水的时间轴重叠与事件守恒要点如下：
- **Prologue（预热填满双缓冲）**：`TMA_LD` 连续预取 `C0 → Ping` 与 `C1 → Pong`（累计置位 2 枚 `EVT[0]` RAW 令牌），`MXU` 消费第 1 枚 `EVT[0]` 启动 `C0 (acc_en=0)` 并在完成时发出第 1 枚 `EVT[1]` WAR 覆写许可。
- **Steady `LOOP`（零气泡重叠主循环）**：`LOOP_END` 单拍同步翻转 4 个 L1 乒乓 `@AGU` 槽与步进 2 个外部偏移 `@AGU` 槽；每轮 `TMA_LD` 先消费 1 枚 `EVT[1]` 搬新块入旧缓冲，同时 `MXU` 消费 1 枚 `EVT[0]` 计算另一缓冲并补发 1 枚 `EVT[1]`，单轮耗时严格收敛于 $\max(T_{\text{tma\_ld}}, T_{\text{mxu}})$。
- **Epilogue（残余信用排空与尾段并发）**：`TMA_LD` 首条指令以 `WAIT_EVENT(EVT[1])` 排空末轮 `MXU` 产出的最后 1 枚残余 WAR 令牌，随即异步加载 `Bias / Scale / ZP / Res` 入 `BG3`（置 `EVT[4]`），与 `MXU` 末块计算（置 `EVT[2]`）双车道并行；`PPU` 原子双等 `EVT[2]+EVT[4]` 流式出站，最后经 `EVT[3]` 交 `TMA_ST` 写回 DDR，退场时 `EVT[0..4]` 全归 `0`。

为严格证明事件净零守恒，下表对 **`k_chunks = 3`（无 K 尾块，含 Bias 加载与 DDR 写出）** 逐阶段追踪全部 5 个块内 `EVT` 4-bit 硬件计数器的精确数值演变：

**表 4-9：`gemm_int8`（`k_chunks = 3`）逐阶段 `EVT[0..4]` 4-bit 计数器动态追踪与退场全 `0` 证明表**

| 执行阶段与关键指令动作 | `EVT[0]` `tma_to_mxu` (RAW) | `EVT[1]` `mxu_to_tma` (WAR) | `EVT[2]` `mxu_to_ppu` | `EVT[4]` `tma_to_ppu` (Aux) | `EVT[3]` `ppu_to_st` | 阶段片上状态与守恒校验说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0. Tile 入口初态** | `0` | `0` | `0` | `0` | `0` | 前置状态干净 |
| **1. Prologue-A**：`Load C0 → Ping` + `SET(EVT 0)` | **`1`** (`+1`) | `0` | `0` | `0` | `0` | Ping 装满 `C0` |
| **2. Prologue-B**：`Load C1 → Pong` + `SET(EVT 0)` | **`2`** (`+1`) | `0` | `0` | `0` | `0` | Pong 装满 `C1`（在途峰值 `= 2 <= 15`） |
| **3. Prologue-C**：`WAIT(EVT 0)` + `MXU C0 (Ping, acc=0)` + `SET(EVT 1)` | **`1`** (`-1`) | **`1`** (`+1`) | `0` | `0` | `0` | `C0` 写完 `ACC`；释放 Ping 覆写许可 `WAR=1` |
| **4. Steady Loop (`i=2`, 共 1 轮)**：<br>`WAIT(EVT 1)` + `Load C2 → @AGU_ld(Ping)` + `SET(EVT 0)`；<br>`WAIT(EVT 0)` + `MXU C1 (@AGU_mxu=Pong, acc=1)` + `SET(EVT 1)` | **`1`** (`+1 - 1`) | **`1`** (`-1 + 1`) | `0` | `0` | `0` | **稳态不变量**：每轮净增减均为 `0`，出循环时恒剩 `RAW=1`（待算 `C2`）与 `WAR=1`（`C1` 算完产出的许可） |
| **5. Epilogue-Drain**：`WAIT_EVENT(TMA_LD, EVT 1, consume=1)` | `1` | **`0`** (`-1`) | `0` | `0` | `0` | **核心防泄漏步**：排空最后 1 枚残余 `WAR` 信用！ |
| **6. Epilogue-Final & Aux**：<br>`TMA_LD`: `Load Bias → BG3` + `SET(EVT 4)`；<br>`MXU`: `WAIT(EVT 0)` + `MXU C2 (Ping, acc=1)` + `SET(EVT 2)` | **`0`** (`-1`) | `0` | **`1`** (`+1`) | **`1`** (`+1`) | `0` | `RAW` 彻底归零；`MXU` 末块计算与 `TMA_LD` 加载 `Bias` 双管道并行推进 |
| **7. PPU 融合出站**：`WAIT(EVT 2 & EVT 4)` + `PPU_STORE → BG2` + `SET(EVT 3)` | `0` | `0` | **`0`** (`-1`) | **`0`** (`-1`) | **`1`** (`+1`) | 单条双掩码 `WAIT` 原子消费 `EVT[2]` 与 `EVT[4]` |
| **8. DDR 写回退场**：`WAIT(EVT 3)` + `TMA_STORE_2D → EXT_BASE_5` | **`0`** | **`0`** | **`0`** | **`0`** | **`0`** (`-1`) | **退场终态：5 个事件槽 `100%` 归零（`#SET == #WAIT`）** |

**`gemm_int8` 单宏块闭式周期公式（溯源 [`arch/configs/npu_sku_params.jsonc`](../../../arch/configs/npu_sku_params.jsonc) 与 `3.2b` `cost_model.py`）**：  
取当前 SKU 的 `phys_k0`（折叠倍率 $F_K = K_0 / \text{phys\_k0}$，`GEN1_4T` 为 $1$，`KV260_ITER1_K2` 为 $4$）与总线每拍字节数 $B_{\text{axi}} = \text{axi\_data\_bits} / 8$（`GEN1_4T` 为 `32 B/cyc`，`KV260` 为 `16 B/cyc`），单块各管道周期为：
- `MXU` 单块周期（同步 3 级 `mac_pe` 流水 $D_{\text{pipe}} = 3$）：$T_{\text{MXU}}(\text{acc}) = T_{\text{start}}(\text{acc}) + K_{\text{tiles}} F_K + (M_{\text{tiles}} N_{\text{tiles}} - 1)\max(K_{\text{tiles}} F_K, T_{\text{acc\_rw}}(\text{acc})) + 16 + 3 + 2$，其中 `acc=0` 时 $(T_{\text{start}}, T_{\text{acc\_rw}}) = (4, 16)$，`acc=1` 时因单口 `ACC` 须串行 `3 + 16 + 16` 拍排空与读改写，$(T_{\text{start}}, T_{\text{acc\_rw}}) = (16, 35)$；
- `PPU` 单块周期：$T_{\text{PPU}} = \mathbf{1}[\text{bias\_en}]\cdot 2 N_{\text{tiles}} + 16 M_{\text{tiles}} N_{\text{tiles}} + 3$；
- `TMA_LD / TMA_ST` 单块周期：$T_{\text{LD}}(B) = \lceil B / B_{\text{axi}} \rceil + 16$（按实际未跳过之 `A / B` 字节数求和，单块独立复用下 $B_A = 0$ 或 $B_B = 0$），$T_{\text{ST}} = \mathbf{1}[\text{out\_to\_ddr}](\lceil m_{\text{valid}} n_{\text{valid}} / B_{\text{axi}} \rceil + 16)$；
- **单宏块端到端估算周期**（不含跨输出块奇偶乒乓重叠）：
  $$T_{\text{gemm\_tile}} = \begin{cases} T_{\text{LD}} + \max(T_{\text{MXU}}(0), T_{\text{aux}}) + T_{\text{PPU}} + T_{\text{ST}}, & k_{\text{chunks}} = 1 \\ T_{\text{LD}} + \max(T_{\text{LD}}, T_{\text{MXU}}(0)) + (k_{\text{chunks}}-2)\max(T_{\text{LD}}, T_{\text{MXU}}(1)) + \max(T_{\text{MXU}}(1), T_{\text{aux}}) + T_{\text{PPU}} + T_{\text{ST}}, & k_{\text{chunks}} \ge 2 \end{cases}$$

---

## 5. 独立向量微核与尾块保护

### 5.1 向量微核总览与公共校验

> **设计要点：3 个向量算子为什么比 `gemm_int8` 简单得多，却各有暗坑？**  
> 1. **数据怎么切 & 为什么不用双缓冲也不互相踩**：和矩阵乘要沿 $K$ 维反复累加不同，偏置加（`bias_add_int8`）、激活（`relu_int8`）与残差加（`residual_add_int8`）都是“逐元素一趟算完就走”的轻量运算——不需要切 $K$ 维、不需要 Ping/Pong 双缓冲，只需把当前分块 `[m_valid, n_valid]` 按每行 `32 B` 对齐放进 L1（输入在 `BG0`、输出在 `BG2`、偏置/残差在 `BG3`），按 **“搬完举 `EVT[5]` → 向量算完举 `EVT[13]` → 写出落盘”** 三步单向接力即可。输入输出分处不同 Bank Group，且在途事件峰值恒 $\le 1$，从物理上彻底免疫读写互相踩踏；若上下游已通过 L1 级联驻留片上，连搬运与事件都一并省掉！
> 2. **怎么保护非对齐尾块**：只要宽高 `m_valid / n_valid` 不是 `16` 或 `32` 的倍数，片上仍按 `32 B` 行步长对齐满速算，出站由 `TMA_STORE_2D` 用硬件 `WSTRB` 字节遮蔽掩码按精确 `(m_valid, n_valid)` 截断落盘（详见 §5.6 **图 5-4**），绝不踩脏相邻内存。

- **独立向量微核的三大微架构陷阱**：
  1. **一维偏置广播方向陷阱（`row_bcast_en` 语义易混点）**：神经网络全连接层的 1D 偏置 `Bias[N]` 需要按**列对齐、跨 $M$ 行**重复叠加到 `X[M, N]`（即 `[1, N] → [M, N]`）；然而硬件 `CSR_VEC_SHAPE` 中的 `row_bcast_en = 1` 位在 ISA 规范中定义为**“每行从 `SRC1` 取 1 个标量广播至整行 $N$ 列”**（即 `[M, 1] → [M, N]`，专为 `RMSNorm / Softmax` 逐行乘缩放因子设计）！一旦误开 `row_bcast_en = 1` 算 1D Bias，硬件会把 `Bias[m]` 错误加到第 $m$ 行的所有列上，酿成隐蔽的数值灾难。
  2. **非对称量化 ReLU 负零点截断陷阱**：在开启非对称激活量化（`act_symmetric=False, out_zp != 0`）的模型中，浮点 `0.0` 映射到的整数零点 `relu_zp` 可能为负数或正数（如 `relu_zp = -12`），此时量化域 ReLU 绝不是跟 `0` 取最大值，而是 $\max(X[m, n], \text{relu\_zp})$；同时在占多数的对称量化（`relu_zp == 0`）下又不应浪费额外的标量装载指令。
  3. **非 `16/8` 对齐尾块踩脏相邻 DDR 陷阱**：真实业务输入的 Batch 维或序列长 $M$（如 `M = 1, 7, 13`）及通道维 $N$（如 `N = 19, 25, 33`）经常不是 `16` 或 `32 B` Line 的整数倍。片上 L1 运算按 `32 B` Line 步长对齐读写，若写回片外 DDR 时也按对齐后的宽度写出，就会直接覆写踩烂输出张量后面紧邻的其他业务内存或下一行起始列！
- **三算子共享基础校验 `_check_vec_common(spec, cfg)` 与片上行步长公式**：  
  所有 3 个向量微核共享固定专用事件槽 **`EVT[5] (tma_to_vec)`** 与 **`EVT[13] (vec_to_st)`**（与矩阵槽 `0..4` 及跨块槽 `6..12, 14` 正交），统一定义每行 L1 行跨距：
  $$\text{row\_stride} = \left\lceil \frac{n_{\text{valid}}}{32} \right\rceil \text{ Lines} \qquad (L1\_LINE\_BYTES = 32\text{ B})$$
  并统一校验：① `l1_bufs["a"]` 与 `l1_bufs["out"]` 均存在（缺抛 `E_KRN_BUF_MISSING`）且 `line_count >= m_valid * row_stride`（不足抛 `E_KRN_L1_SIZE_SHORT`）；② 若 `not cfg.a_in_l1` 则必含 `ext_base_ids["a"]`；③ 若 `cfg.out_to_ddr` 则必含 `ext_base_ids["out"]` 且 `cfg.events` 必含 `"vec_to_st"`。

---

### 5.2 业界广播与尾块方案对比

**表 5-1：业界端侧 NPU 处理 `[1, N] → [M, N]` 广播与非对齐尾块的三种技术流派对比**

| 技术维度 | 流派 A：Host CPU 预补齐 + 满块写回后裁剪 | 流派 B：片上 `DMA/COPY` 物理复制展开（`[1, N] → [M, N]`） | 流派 C（我方采纳）：硬件零开销 `LOOP + @AGU` 固定源复用 + `TMA` 2D 字节级 `WSTRB` 原地裁边 |
| :--- | :--- | :--- | :--- |
| **1D Bias 广播实现** | Host 侧事先把 `[1, N]` 复制成 `[M, N]` 大张量再传 DDR | 先发 `M` 次 `TMA_COPY_L1` 在 L1 拼出 `[M, N]` 临时块，再发单条多行 `VEC_ADD` | `Bias` 仅占 `1` 行 L1（`row_stride` Lines）；`m_valid > 1` 时用 0 气泡 `LOOP` + 2 个 `@AGU` 逐行步进 `X/Out`，固定 `src1 = l1_bias` |
| **非对齐尾块防踩脏** | Host 分配超大 Padding DDR 缓冲，NPU 算完后 CPU 再 `memcpy` 抠出有效区 | 在 L1 额外做掩码清零，仍要求外部 DDR 行步长按 32B/64B 强制对齐 | 片上保持 `32 B` Line 自然对齐满速运算；出入站由 `TMA_LOAD_2D / TMA_STORE_2D` 按 `(m_valid, n_valid)` 驱动 AXI `WSTRB` 字节掩码精确落盘 |
| **L1 / DDR 额外开销** | **极高**（破坏零拷贝，每次推理多 `2×` CPU `memcpy`） | **高**（偏置 L1 占用膨胀 $M$ 倍，且多耗 $M$ 次 L1 拷贝周期） | **`0 B` 额外 L1 膨胀，`0` 次 Host CPU 内存拷贝，任意字节步长 DDR 原生零拷贝直通** |

---

### 5.3 bias_add_int8 微核详设

> **设计要点（怎么切、为什么绝不开 `row_bcast_en`、怎么保护尾块）**：  
> - **数据怎么切**：把输入矩阵 $X$ 的有效块 `[m_valid, n_valid]` 搬进 `BG0`，而一维偏置向量 `Bias[n_valid]` **只在 `BG3` 存唯一 1 行**，绝不在片上傻傻复制 $M$ 份浪费宝贵 L1 空间。
> - **为什么绝不开 `row_bcast_en=1` & 怎么不互相踩**：硬件 `row_bcast_en=1` 是**横向广播**（拿 1 个数复制给整行所有列，像给每个样本乘一个缩放系数）；而加偏置需要的是**纵向复用**（把同一条 `[1, N]` 偏置逐行加到第 `0, 1, …, m_valid-1` 行）。因此当 `m_valid == 1` 时直接一条 `VEC_ADD` 搞定；当 `m_valid > 1` 时用零气泡硬件 `LOOP` + 2 个 `@AGU` 指针每次把 `X` 和 `Out` 往下挪 1 行，同时把偏置源地址 `src1` 钉死在 `BG3` 唯一那 1 行。全过程靠 `EVT[5]`（搬完再算）和 `EVT[13]`（算完再写）单向接力，0 覆写冒险。
> - **非对齐尾块保护**：入站按 `(m_valid, n_valid)` 截断读并补零，片上按 `row_stride = ceil(n_valid/32)` 行对齐满速计算，出站由 `TMA_STORE_2D` 按精确 `(m_valid, n_valid)` 驱动 `WSTRB` 写出，不踩脏隔壁字节。

```mermaid
flowchart LR
    LD_X["条件搬入 X [m, n]<br/>a_in_l1=True 则跳过"]
    LD_B["条件搬入 Bias [1, n]<br/>仅占 1 行 L1 零膨胀"]
    SYNC1["汇合同步 EVT[5]<br/>双常驻则 0 同步"]
    BR1["m_valid == 1 直通<br/>单条 VEC_ADD 零循环"]
    BR2["m_valid > 1 硬件循环<br/>@AGU 步进 X/Out 钉死 Bias"]
    ST["条件写出 EVT[13]<br/>WSTRB 裁边落盘"]

    LD_X --> SYNC1
    LD_B --> SYNC1
    SYNC1 --> BR1 --> ST
    SYNC1 --> BR2 --> ST
```

**图 5-1：`bias_add_int8` 单行偏置固定复用与双分支（单行直通 vs `@AGU` 行循环）执行流程**

#### （1）位精确数学公式与 `row_bcast_en = 0` 陷阱剖析
对任意二维有效激活张量 $X \in \mathbb{Z}_{[-128,127]}^{m_{\text{valid}} \times n_{\text{valid}}}$（运行期动态输入）与一维通道偏置向量 $\text{Bias} \in \mathbb{Z}_{[-128,127]}^{n_{\text{valid}}}$（编译期静态常量，已由 `3.2a` 量化至与 $X$ 相同刻度 $s_X$），算子在硬件 `VEC_ADD(sat_en=1)` 内先升位至有符号 `INT16` 求和再执行饱和钳位（兜底运行期极端激活防回绕）：
$$\text{Out}[m, n] = \text{clamp}\!\left(\text{int16}(X[m, n]) + \text{int16}(\text{Bias}[n]),\; -128,\; 127\right), \quad 0 \le m < m_{\text{valid}},\; 0 \le n < n_{\text{valid}}$$
- **`row_bcast_en = 0` 强制铁律**：硬件 `CSR_VEC_SHAPE[47]`（`row_bcast_en = 1`）执行的是**行内标量广播**（`[M, 1] → [M, N]`，第 $m$ 行所有列共享 `SRC1[m, 0]`），而非通道偏置所需的**跨行向量广播**（`[1, N] → [M, N]`）。因此本算子**严禁置位 `row_bcast_en = 1`**，必须锁定 `rows = 1, row_bcast_en = 0`，并在 `m_valid > 1` 时用零气泡硬件循环 + 2 槽 `@AGU` 逐行步进 `X` 与 `Out`、同时把 `src1` 钉死在唯一 1 行 `bias_base`。

#### （2）片上 `l1_bufs` 布局、最小行数公式与专属校验规则
- **L1 最小行数公式**（$\text{row\_stride} = \lceil n_{\text{valid}} / 32 \rceil$）：
  - `l1_bufs["a"]`（推荐 `BG0`）与 `l1_bufs["out"]`（推荐 `BG2`）：各需 $\ge m_{\text{valid}} \times \text{row\_stride}$ Lines（每行首地址按 `32 B` 对齐）；
  - `l1_bufs["bias"]`（推荐 `BG3`）：仅需 **$\ge \text{row\_stride}$ Lines**（恒占 1 行，彻底杜绝 $M$ 倍 L1 膨胀！）。
- **专属校验（`_validate_specific`）**：在 `_check_vec_common` 之外额外校验：① `"bias" in spec.l1_bufs` 且 `line_count >= row_stride`；② `not cfg.bias_in_l1 => "bias" in spec.ext_base_ids`；③ `(not cfg.a_in_l1 or not cfg.bias_in_l1) => "tma_to_vec" in cfg.events`；④ **`cfg.m_valid > 1 => len(spec.agu_slots) >= 2`**（`E_KRN_AGU_INVALID`）；⑤ `0 <= cfg.vec_loop_lvl <= 3`（`E_KRN_CSR_RANGE_ERR`）。

#### （3）完整双分支指令发射模板表（`m_valid == 1` 直通 vs `m_valid > 1` `@AGU` 行循环）

**表 5-2：`BiasAddInt8Kernel.emit` 完整双分支指令发射顺序表（含条件 `LD / ST` 与 `EVT[5] / EVT[13]`）**

| 阶段与条件守卫 | 发射符号指令与精确参数 | 所属管道与 `EVT[5] / EVT[13]` 状态 |
| :--- | :--- | :--- |
| **Stage 1a: 条件 `LD_A`**<br>`if not cfg.a_in_l1` | `CSR_TMA_LD_ATTR(INT8)` + `SHAPE(m_valid, n_valid, 0)` + `STRIDE(ext_strides_b.get("a", n_valid), row_stride)` + `TMA_LOAD_2D_LIT(ext["a"], l1["a"].base, off_a, zero_pad_en=1)`；置 `loaded = True` | `Pipe 0 (TMA_LD)`：若上游级联已将 `X` 留驻 L1，整段跳过 |
| **Stage 1b: 条件 `LD_Bias`**<br>`if not cfg.bias_in_l1` | `CSR_TMA_LD_ATTR(INT8)` + `SHAPE(rows=1, row_bytes=n_valid, pad=0)` + `STRIDE(n_valid, row_stride)` + `TMA_LOAD_2D_LIT(ext["bias"], l1["bias"].base, off_bias, zero_pad_en=1)`；置 `loaded = True` | `Pipe 0 (TMA_LD)`：仅搬 1 行 `n_valid` 字节至 `BG3` |
| **Stage 1c: 汇合同步**<br>`if loaded` | `SET_EVENT(Pipe 0: TMA_LD, 1 << EVT[5])` + `WAIT_EVENT(Pipe 4: VEC, 1 << EVT[5], consume=1)` | `EVT[5]: 0 → 1 → 0`；若 `a_in_l1 & bias_in_l1` 同为 `True` 则**完全省略 `EVT[5]`** |
| **Stage 2a: 向量形状**<br>*(无条件)* | `CFG_SETI(CSR_VEC_SHAPE, pack(rows=1, vec_len=n_valid, row_stride_lines=row_stride, row_bcast_en=0))` | Issue Shadow：锁定单行有效宽度 `n_valid` 且 **`row_bcast_en=0`** |
| **Stage 2b-1: 分支 1**<br>**`if cfg.m_valid == 1`** | `VEC_ADD(dst=l1["out"].base, src0=l1["a"].base, src1=l1["bias"].base, dtype=INT8, src1_scalar=0, sat_en=1)` | `Pipe 4 (VEC)`：单行直通，**0 条 `@AGU`、0 条 `LOOP`** |
| **Stage 2b-2: 分支 2**<br>**`else (m_valid > 1)`** | 取 `s_x, s_y = spec.agu_slots[0], spec.agu_slots[1]`、`lvl = cfg.vec_loop_lvl`：<br>① `AGU_INIT(s_x, mode=1 [L1], init=l1["a"].base, pp_xor=0)`<br>② `AGU_INIT(s_y, mode=1 [L1], init=l1["out"].base, pp_xor=0)`<br>③ `AGU_STEP(s_x, lvl, +row_stride)`；`AGU_STEP(s_y, lvl, +row_stride)`<br>④ `LOOP_BEGIN(lvl, count=m_valid, end_pc_off=2)`<br>⑤ `VEC_ADD(dst=@s_y, src0=@s_x, src1=l1["bias"].base, dtype=INT8, src1_scalar=0, sat_en=1)`<br>⑥ `LOOP_END(lvl, agu_update_mask=(1<<s_x) + (1<<s_y))` | `Core Frontend` + `Pipe 4 (VEC)`：每轮 0 气泡回跳，同步将 `X / Out` 推进 `+row_stride` Lines，`src1` 恒指唯一的 1D `bias_base` |
| **Stage 3: 条件 `ST_Out`**<br>`if cfg.out_to_ddr` | `SET_EVENT(Pipe 4: VEC, 1 << EVT[13])` → `WAIT_EVENT(Pipe 1: TMA_ST, 1 << EVT[13], consume=1)` → `CSR_TMA_ST_ATTR(INT8)` + `SHAPE(m_valid, n_valid, 0)` + `STRIDE(ext_strides_b.get("out", n_valid), row_stride)` + `TMA_STORE_2D_LIT(ext["out"], off_out, l1["out"].base)` | `EVT[13]: 0 → 1 → 0`；按 `(m_valid, n_valid)` 驱动 AXI `WSTRB` 精确落盘 |

#### （4）退场归零证明、尾块裁边与闭式周期公式
- **事件净零守恒**：`EVT[5]` 仅在 `loaded == True` 时成对发 1 消费 1；`EVT[13]` 仅在 `out_to_ddr == True` 时成对发 1 消费 1，均不在循环体内发射，退场恒归 `0` 且在途峰值 $\le 1$。
- **闭式周期公式（锚定 `npu_sku_params.jsonc`：`vec_lanes = 16` [`GEN1_4T / KV260`] / `32` [`GEN2_20T`]，$B_{\text{axi}} = \text{axi\_data\_bits}/8$）**：
  $$T_{\text{VEC}}^{\text{bias}} = m_{\text{valid}} \cdot \left\lceil \frac{n_{\text{valid}}}{\text{vec\_lanes}} \right\rceil + 2, \qquad T_{\text{LD}}^{\text{bias}} = \mathbf{1}[\neg a_{\text{in\_l1}}]\!\left(\left\lceil\frac{m_{\text{valid}} n_{\text{valid}}}{B_{\text{axi}}}\right\rceil + 16\right) + \mathbf{1}[\neg \text{bias}_{\text{in\_l1}}]\!\left(\left\lceil\frac{n_{\text{valid}}}{B_{\text{axi}}}\right\rceil + 16\right)$$
  $$T_{\text{ST}}^{\text{bias}} = \mathbf{1}[\text{out\_to\_ddr}]\!\left(\left\lceil\frac{m_{\text{valid}} n_{\text{valid}}}{B_{\text{axi}}}\right\rceil + 16\right), \qquad T_{\text{total}}^{\text{bias}} = T_{\text{LD}}^{\text{bias}} + T_{\text{VEC}}^{\text{bias}} + T_{\text{ST}}^{\text{bias}}$$
- **非对齐尾块算例（`UT-KRN-05`：`(m_valid=13, n_valid=25)`，`GEN1_4T` $B_{\text{axi}}=32, \text{vec\_lanes}=16$，全 DDR 出入）**：$\text{row\_stride} = \lceil 25/32 \rceil = 1$ Line；$T_{\text{LD\_X}} = \lceil 325/32 \rceil + 16 = 27$ 拍，$T_{\text{LD\_Bias}} = \lceil 25/32 \rceil + 16 = 17$ 拍，$T_{\text{VEC}} = 13 \times \lceil 25/16 \rceil + 2 = 28$ 拍，$T_{\text{ST}} = 27$ 拍（合计 `99 cycles`），`TMA_STORE_2D` 精确写出 $13 \times 25 = 325\text{ B}$，尾块外 `0xA5` 哨兵零踩脏。

---

### 5.4 relu_int8 微核详设

> **设计要点（怎么切、为什么不能盲目和 `0` 比、片上级联为何 0 搬运）**：  
> - **数据怎么切与零搬运级联**：硬件 `VEC_MAX` 自带二维多行扫屏能力——无需 `@AGU` 也不用写循环，一条指令就能直接扫完整个 `[m_valid, n_valid]` 分块！特别当计算图里出现 **Post-Residual ReLU**（例如 `ReLU((H·W2 + B2) + X)`，因为硬件 `PPU` 固化级序是“先激活再加残差”，只好拆出一个紧邻的独立 ReLU）时，上游结果早已留在片上 L1（`a_in_l1=True`），本算子直接跳过全部搬运与 `EVT[5]`，仅凭 `2` 条指令、0 字节 DDR 流量原地算完。
> - **为什么非对称量化下不是和 `0` 截断**：在浮点世界 ReLU 把负数全砍成 `0.0`，但进入非对称 INT8 量化后，浮点 `0.0` 对应的整数刻度偏移到了 `relu_zp`（比如 `-12`），所以必须跟 `relu_zp` 取最大值！为了不浪费指令，当 `relu_zp == 0`（对称量化）时直接复用硬件永久为 0 的只读寄存器 `S0 (0xF000)`，**0 条装载指令**；仅当 `relu_zp != 0` 时发 1 条 `MOVI` 把补码零点装进 `S4`。
> - **不互相踩与尾块保护**：输入放 `BG0`、输出放 `BG2`，搬运/计算/写回经 `EVT[5]`、`EVT[13]` 单向顺序放行；写回 DDR 时严格按 `(m_valid, n_valid)` 触发 `WSTRB` 字节裁边。

```mermaid
flowchart LR
    LD_A["条件搬入 X [m, n]<br/>级联态 a_in_l1 跳过"]
    ZP0["relu_zp == 0 对称<br/>直连硬连线 S0 零指令"]
    ZPN["relu_zp != 0 非对称<br/>MOVI S4 装入补码零点"]
    VMAX["单条多行 VEC_MAX<br/>硬件自动扫全 m_valid 行"]
    ST["条件写出 EVT[13]<br/>WSTRB 按有效宽高截断"]

    LD_A --> ZP0 --> VMAX --> ST
    LD_A --> ZPN --> VMAX
```

**图 5-2：`relu_int8` 对称 `S0` 零开销复用、非对称 `S4` 截断与 L1 级联直通流程**

#### （1）第一性原理数学公式：对称 vs 非对称量化零点截断
由仿射量化定义 $q = \text{clip}(\text{round}(r / s) + z,\, -128,\, 127)$ 与反量化 $\hat{r} = s(q - z)$（$s > 0$）：浮点域非负截断 $\hat{r} \ge 0 \iff q - z \ge 0 \iff q \ge z$。因此量化域 ReLU 的位精确整数语义恒为：
$$\text{Out}[m, n] = \max\!\left(X[m, n],\; \text{relu\_zp}\right), \qquad \text{relu\_zp} \in [-128, 127]$$
其中 `relu_zp` 为**离线校准阶段由 `3.2a` 统计并固化的零点先验常量**，输入 $X[m, n]$ 为**运行期随机动态输入**。对称量化下 `relu_zp == 0`；非对称量化下 `relu_zp` 可为负值或正值（如 `-12`）。

#### （2）片上布局与专属校验规则
- **L1 最小行数**：`l1_bufs["a"]` 与 `l1_bufs["out"]` 各需 $\ge m_{\text{valid}} \times \text{row\_stride}$ Lines（`row_stride = ceil(n_valid / 32)`）；无需额外辅助缓冲、无需 `@AGU` 与 `LOOP` 槽位。
- **专属校验（`_validate_specific`）**：调用 `_check_vec_common` 后校验：① `not cfg.a_in_l1 => "tma_to_vec" in cfg.events`；② `-128 <= cfg.relu_zp <= 127`（越界抛 `E_KRN_CSR_RANGE_ERR`）。

#### （3）完整双路径指令发射模板表（对称 `S0` 零开销复用 vs 非对称 `MOVI S4`）

**表 5-3：`ReluInt8Kernel.emit` 完整双路径指令发射顺序表（含条件 `LD / ST` 与 `EVT[5] / EVT[13]`）**

| 阶段与条件守卫 | 发射符号指令与精确参数 | 所属管道与微架构零开销机理 |
| :--- | :--- | :--- |
| **Stage 1: 条件 `LD_A` + `EVT[5]`**<br>`if not cfg.a_in_l1` | `CSR_TMA_LD_ATTR(INT8)` + `SHAPE(m_valid, n_valid, 0)` + `STRIDE(ext_strides_b.get("a", n_valid), row_stride)` + `TMA_LOAD_2D_LIT(ext["a"], l1["a"].base, off_a, zero_pad_en=1)` + `SET_EVENT(Pipe 0: TMA_LD, 1 << EVT[5])` + `WAIT_EVENT(Pipe 4: VEC, 1 << EVT[5], consume=1)` | `EVT[5]: 0 → 1 → 0`；当 `a_in_l1 == True`（如 **Post-Residual ReLU** 级联态）时**整段 6 条指令全省略** |
| **Stage 2a-1: 对称快速路径**<br>**`if cfg.relu_zp == 0`** | *(0 条指令)*：直接绑定 **`sreg_zp = SCALAR_BASE (S0 = 0xF000)`** | 硬连线只读零寄存器 `S0`，**0 条标量装载开销** |
| **Stage 2a-2: 非对称路径**<br>**`else (relu_zp != 0)`** | `MOVI(dst=SCALAR_BASE + 4 [S4 = 0xF004], imm32=cfg.relu_zp & 0xFFFF_FFFF, is_fp16_low=0)`；绑定 **`sreg_zp = 0xF004`** | Issue 级单拍装入 32-bit 补码有符号零点（如 `-12 → 0xFFFF_FFF4`），`VEC_MAX(INT8)` 取低 8 位比较 |
| **Stage 2b: 单条多行 `VEC_MAX`**<br>*(无条件)* | ① `CFG_SETI(CSR_VEC_SHAPE, pack(rows=m_valid, vec_len=n_valid, row_stride_lines=row_stride, row_bcast_en=0))`<br>② `VEC_MAX(dst=l1["out"].base, src0=l1["a"].base, src1=sreg_zp, dtype=INT8, src1_scalar=1)` | `Pipe 4 (VEC)`：单条多行向量指令由硬件状态机一次扫完全部 `m_valid` 行 |
| **Stage 3: 条件 `ST_Out`**<br>`if cfg.out_to_ddr` | `SET_EVENT(Pipe 4: VEC, 1 << EVT[13])` → `WAIT_EVENT(Pipe 1: TMA_ST, 1 << EVT[13], consume=1)` → `CSR_TMA_ST_ATTR(INT8)` + `SHAPE(m_valid, n_valid, 0)` + `STRIDE(ext_strides_b.get("out", n_valid), row_stride)` + `TMA_STORE_2D_LIT(ext["out"], off_out, l1["out"].base)` | `EVT[13]: 0 → 1 → 0`；片上级联态 `out_to_ddr=False` 时整段跳过 |

#### （4）退场归零证明与闭式周期公式
- **闭式周期公式（溯源 `npu_sku_params.jsonc`）**：
  $$T_{\text{VEC}}^{\text{relu}} = m_{\text{valid}} \cdot \left\lceil \frac{n_{\text{valid}}}{\text{vec\_lanes}} \right\rceil + 2, \qquad T_{\text{total}}^{\text{relu}} = \mathbf{1}[\neg a_{\text{in\_l1}}]\!\left(\left\lceil\frac{m_{\text{valid}} n_{\text{valid}}}{B_{\text{axi}}}\right\rceil + 16\right) + T_{\text{VEC}}^{\text{relu}} + \mathbf{1}[\text{out\_to\_ddr}]\!\left(\left\lceil\frac{m_{\text{valid}} n_{\text{valid}}}{B_{\text{axi}}}\right\rceil + 16\right)$$
- **双场景量化算例（`GEN1_4T`: $B_{\text{axi}}=32, \text{vec\_lanes}=16$）**：
  - **纯片上级联 Post-Residual ReLU**（`16×64`, `a_in_l1=True, out_to_ddr=False, relu_zp=0`）：仅发射 **`2` 条指令**（`CSR_VEC_SHAPE` + `VEC_MAX`），`0` 字节 DDR 访存，总耗时 $16 \times (64/16) + 2 = \mathbf{66\text{ cycles}}$；
  - **非对称 DDR 尾块（`UT-KRN-06`）**（`13×33`, `relu_zp=-12`, 全 DDR 出入）：$\text{row\_stride} = \lceil 33/32 \rceil = 2$ Lines，发 `1` 条 `MOVI S4=0xFFFF_FFF4`；$T_{\text{LD}} = T_{\text{ST}} = \lceil 429/32 \rceil + 16 = 30$ 拍，$T_{\text{VEC}} = 13 \times \lceil 33/16 \rceil + 2 = 41$ 拍，总计 `101 cycles`，退场 `EVT[5]=EVT[13]=0`。

---

### 5.5 residual_add_int8 微核详设

> **设计要点（怎么切、为什么两路输入只要 1 张通行证、怎么防溢出与踩尾块）**：  
> - **数据怎么切**：把主干分支 `A[m_valid, n_valid]` 放进 `BG0`、把残差跳跃分支 `Res[m_valid, n_valid]` 放进 `BG3`，输出落盘 `BG2`。三块互不冲突，一条多行 `VEC_ADD` 扫完整个二维块，无需 `@AGU` 或循环。
> - **为什么两路输入只要 1 张 `EVT[5]` 通行证且绝不互相踩**：因为 `LD_A` 和 `LD_Res` 是按先后顺序排进**同一条 `Pipe 0 (TMA_LD)` 先进先出队列**的，硬件保证前面那条搬完才会退休后面那条——所以只需要在两条加载后面发**唯一 1 次 `SET_EVENT(EVT[5])`**，就能 100% 确保两路数据同时安全躺好在 L1 里再放行 `VEC` 计算（若两路都早已驻留片上，连这张通行证也一并省去）。
> - **为什么必须升位 `INT16` 饱和 & 怎么保护尾块**：运行期两路随机激活相加可能超过 `INT8` 上限 `+127`（比如 `100 + 50 = 150`），硬件 `sat_en = 1` 先升位到 `INT16` 求和再饱和钉死在 `[-128, +127]`，彻底杜绝回绕变成负数 `-106`；写出 DDR 时按 `(m_valid, n_valid)` 触发 `WSTRB` 精确落盘，不污染相邻字节。

```mermaid
flowchart LR
    LD_A["条件搬入 A [m, n]<br/>入队 Pipe 0 FIFO"]
    LD_R["条件搬入 Res [m, n]<br/>顺次入队同 Pipe 0"]
    SYNC1["唯一 1 对 EVT[5]<br/>双常驻则 0 同步"]
    VADD["单条多行 VEC_ADD<br/>INT16 求和防溢出饱和"]
    ST["条件写出 EVT[13]<br/>WSTRB 精确落盘"]

    LD_A --> SYNC1
    LD_R --> SYNC1
    SYNC1 --> VADD --> ST
```

**图 5-3：`residual_add_int8` 双源顺序入队、单次 `EVT[5]` 汇合与 `INT16` 饱和加法流程**

#### （1）位精确 INT16 中间饱和加法公式与量化等价类前提
当两路定点激活 $A[m, n]$ 与 $R[m, n]$ 经 `3.2a` 等价类标尺对齐（$s_A = s_R = s_{\text{out}},\; z_A = z_R = z_{\text{out}} = 0$）后，硬件 `VEC_ADD(sat_en=1)` 在 `16-lane` 向量单元内部先符号扩展至 `INT16` 求和，再饱和钳位回 `INT8`（为运行期随机动态输入叠加越界提供硬钳位兜底，杜绝 `+100 + +50 = +150` 回绕成 `-106`）：
$$\text{Out}[m, n] = \text{clamp}\!\left(\text{int16}(A[m, n]) + \text{int16}(R[m, n]),\; -128,\; 127\right), \quad 0 \le m < m_{\text{valid}},\; 0 \le n < n_{\text{valid}}$$

#### （2）片上布局与专属校验规则
- **L1 最小行数**：`l1_bufs["a"]`、`l1_bufs["res"]`（推荐 `BG3`）与 `l1_bufs["out"]` 各需 $\ge m_{\text{valid}} \times \text{row\_stride}$ Lines（`row_stride = ceil(n_valid / 32)`）；无需 `@AGU` 与 `LOOP` 槽位。
- **专属校验（`_validate_specific`）**：调用 `_check_vec_common` 后校验：① `"res" in spec.l1_bufs` 且 `line_count >= m_valid * row_stride`；② `not cfg.res_in_l1 => "res" in spec.ext_base_ids`；③ `(not cfg.a_in_l1 or not cfg.res_in_l1) => "tma_to_vec" in cfg.events`。

#### （3）完整指令发射模板表（双源 `a_in_l1 / res_in_l1` 四组合 + 单次汇合 `EVT[5]`）

因为 `LD_A` 与 `LD_Res` 顺序入队同一 **`Pipe 0 (TMA_LD)`** FIFO 并严格按 FIFO 顺序退休，所以无论加载 1 路还是 2 路输入，均只需在全部条件加载之后发射 **唯一 1 对 `SET/WAIT_EVENT(EVT[5])`** 即可完成双路汇合，把 `EVT[5]` 峰值压在 $\le 1$：

**表 5-4：`ResidualAddInt8Kernel.emit` 双源四组合条件加载与完整指令发射顺序表**

| 阶段与条件守卫 | 发射符号指令与精确参数 | 双源 `(a_in_l1, res_in_l1)` 四组合响应说明 |
| :--- | :--- | :--- |
| **Stage 1a: 条件 `LD_A`**<br>`if not cfg.a_in_l1` | `CSR_TMA_LD_ATTR(INT8)` + `SHAPE(m_valid, n_valid, 0)` + `STRIDE(ext_strides_b.get("a", n_valid), row_stride)` + `TMA_LOAD_2D_LIT(ext["a"], l1["a"].base, off_a, zero_pad_en=1)`；置 `loaded = True` | • `(F, F)`：发 `LD_A` + `LD_Res` + **1 对** `EVT[5]`<br>• `(T, F)`：跳过 `LD_A`，仅发 `LD_Res` + 1 对 `EVT[5]` |
| **Stage 1b: 条件 `LD_Res`**<br>`if not cfg.res_in_l1` | `CSR_TMA_LD_ATTR(INT8)` + `SHAPE(m_valid, n_valid, 0)` + `STRIDE(ext_strides_b.get("res", n_valid), row_stride)` + `TMA_LOAD_2D_LIT(ext["res"], l1["res"].base, off_res, zero_pad_en=1)`；置 `loaded = True` | • `(F, T)`：仅发 `LD_A`，跳过 `LD_Res` + 1 对 `EVT[5]`<br>• `(T, T)`：双源皆驻 L1，**0 次 `TMA_LD`、0 对 `EVT[5]`** |
| **Stage 1c: 单次汇合**<br>`if loaded` | `SET_EVENT(Pipe 0: TMA_LD, 1 << EVT[5])` + `WAIT_EVENT(Pipe 4: VEC, 1 << EVT[5], consume=1)` | `Pipe 0` 按序退休保证两路加载均已落入 L1，`EVT[5]: 0 → 1 → 0` |
| **Stage 2: 多行饱和加**<br>*(无条件)* | ① `CFG_SETI(CSR_VEC_SHAPE, pack(rows=m_valid, vec_len=n_valid, row_stride_lines=row_stride, row_bcast_en=0))`<br>② `VEC_ADD(dst=l1["out"].base, src0=l1["a"].base, src1=l1["res"].base, dtype=INT8, src1_scalar=0, sat_en=1)` | `Pipe 4 (VEC)`：单条多行指令完成全部 `m_valid × n_valid` 饱和加法 |
| **Stage 3: 条件 `ST_Out`**<br>`if cfg.out_to_ddr` | `SET_EVENT(Pipe 4: VEC, 1 << EVT[13])` → `WAIT_EVENT(Pipe 1: TMA_ST, 1 << EVT[13], consume=1)` → `CSR_TMA_ST_ATTR(INT8)` + `SHAPE(m_valid, n_valid, 0)` + `STRIDE(ext_strides_b.get("out", n_valid), row_stride)` + `TMA_STORE_2D_LIT(ext["out"], off_out, l1["out"].base)` | `EVT[13]: 0 → 1 → 0`；片上级联输出时整段省略 |

#### （4）退场归零证明与闭式周期公式
- **闭式周期公式（溯源 `npu_sku_params.jsonc`）**：
  $$T_{\text{VEC}}^{\text{res}} = m_{\text{valid}} \cdot \left\lceil \frac{n_{\text{valid}}}{\text{vec\_lanes}} \right\rceil + 2, \qquad T_{\text{LD}}^{\text{res}} = \left(\mathbf{1}[\neg a_{\text{in\_l1}}] + \mathbf{1}[\neg \text{res}_{\text{in\_l1}}]\right)\!\left(\left\lceil\frac{m_{\text{valid}} n_{\text{valid}}}{B_{\text{axi}}}\right\rceil + 16\right)$$
  $$T_{\text{ST}}^{\text{res}} = \mathbf{1}[\text{out\_to\_ddr}]\!\left(\left\lceil\frac{m_{\text{valid}} n_{\text{valid}}}{B_{\text{axi}}}\right\rceil + 16\right), \qquad T_{\text{total}}^{\text{res}} = T_{\text{LD}}^{\text{res}} + T_{\text{VEC}}^{\text{res}} + T_{\text{ST}}^{\text{res}}$$
- **非对齐尾块算例（`UT-KRN-07`：`(m_valid=7, n_valid=19)`，`GEN1_4T` $B_{\text{axi}}=32, \text{vec\_lanes}=16$，双 DDR 输入 + DDR 输出）**：$\text{row\_stride} = 1$ Line，有效载荷 $7 \times 19 = 133\text{ B}$；$T_{\text{LD\_A}} = T_{\text{LD\_Res}} = \lceil 133/32 \rceil + 16 = 21$ 拍（合计 `42` 拍），$T_{\text{VEC}} = 7 \times \lceil 19/16 \rceil + 2 = 16$ 拍，$T_{\text{ST}} = 21$ 拍（合计 `79 cycles`），退场 `EVT[5]=EVT[13]=0`。

---

### 5.6 非对齐尾块与 WSTRB 防踩脏

无论是 `gemm_int8` 还是 3 个独立向量微核，面对任意非对齐维度 `(M, K, N)` 均遵循统一的**“入站精确截断并补 `act_zp`、片上对齐满速吞吐、出站字节级 `WSTRB` 裁边”**三段式硬件保护协议：

```mermaid
flowchart LR
    DDR_IN["外部 DDR 输入 A (13x67)<br/>紧凑行主序 (行距 67 B)"]
    TMA_IN["TMA_LOAD_2D 入站保护<br/>截断读 + 自动填 act_zp"]
    L1_PAD["片上 L1 对齐块 (16x72)<br/>权重补 0 保证内积零污染"]
    TMA_OUT["TMA_STORE_2D 出站裁边<br/>13x25 驱动 AXI4 WSTRB"]
    DDR_OUT["外部 DDR 输出 (13x25)<br/>精确落盘 325 B 零越界"]

    DDR_IN --> TMA_IN --> L1_PAD --> TMA_OUT --> DDR_OUT
```

**图 5-4：非 `16/8` 对齐尾块入站补零、片上对齐运算与出站 `WSTRB` 字节级裁边流程**

图 5-4 以非对齐矩阵乘输入 `A[M=13, K=67]`、输出 `Out[M=13, N=25]` 为例，展示三段式边界保护闭环：
- **入站精确截断与 `act_zp` 填充**：`TMA_LOAD_2D` 配置 `rows = m_valid (13)`、末块 `row_bytes = k_last_valid`，开启 `zero_pad_en = 1, pad_val = act_zp`，仅从紧凑行主序 DDR（`ext_stride_b = 67 B`）读取真实存在的有效字节，绝不越界读未分配页。
- **片上对齐满速吞吐与内积零污染**：片上 `L1` 维持对齐宏块 `[16, 72]` 以匹配 `16×8×16` 脉动阵列；由于 `3.2b` 离线打包分形权重 `B` 时已将 $k \ge 67$ 的填充列置 `0`（对称权重 $w=0$），片上补齐区的无效乘积恒为 $a_{\text{pad}} \times 0 = 0$，累加器数值 `0` 偏差。
- **出站字节级 `WSTRB` 裁边**：`TMA_STORE_2D` 配置 `rows = m_valid (13), row_bytes = n_valid (25), ext_stride_b = 25`，驱动 AXI4 写通道 `WSTRB` 字节掩码仅向外部 DDR 精确落盘 $13 \times 25 = 325\text{ B}$，第 `326` 字节起的 `0xA5` 哨兵区完好无损。

**表 5-5：全场景非对齐尾块与极值边界软硬件联合防护矩阵**

| 边界挑战场景 | 典型测试维度 `(M, K, N)` | `3.1` 微核指令参数配置 | 硬件微架构联动机制与防越界数学保证 |
| :--- | :--- | :--- | :--- |
| **`M` 维非 16 对齐** | `(1, 64, 64)`、`(7, 32, 32)`、`(13, 64, 48)` | `CSR_TMA_LD_SHAPE.rows = m_valid`；`CSR_TMA_ST_SHAPE.rows = m_valid` | `TMA_LD` 仅发起 `m_valid` 行 AXI 读请求；`MXU/PPU` 虽在片上算满 16 行，但 `TMA_ST` 写完第 `m_valid - 1` 行即停，绝不触碰 DDR 后续行。 |
| **`K` 维非 8 或非 `K_t` 对齐** | `(16, 5, 16)`、`(13, 67, 25)`、`(17, 131, 33)` | 末个 K-Chunk 剥离出稳态循环，单独设 `row_bytes = k_last_valid` 且 `zero_pad_en = 1, pad_val = act_zp` | `TMA_LD` 每行仅从 DDR 读 `k_last_valid` 字节，将 L1 行内剩余列填为 `act_zp`；同时 `3.2b` 离线打包分形权重 `B` 时已将 $k \ge K$ 填 `0`（对称权重 $w=0$），多余列乘积恒为 $a_{\text{pad}} \times 0 = 0$，累加值 0 偏差！ |
| **`N` 维非 16 / 非 32B 对齐** | `(16, 64, 1)`、`(13, 32, 25)`、`(7, 16, 33)` | `CSR_TMA_ST_SHAPE.row_bytes = n_valid`，`CSR_TMA_ST_STRIDE.ext_stride_b = N` | `TMA_ST` 在每行最后一个 AXI Beat 自动将超出 `n_valid` 的字节通道 `WSTRB` 置 `0`，支持任意非对齐 `ext_stride_b` 紧凑落盘，相邻通道 0 踩脏。 |
| **INT8 乘加与偏置极值风暴** | $A=-128, B=-128$，$K=2048$，$\text{Bias}=\pm 2^{30}$ | `PPU_STORE` 锁定 INT64 偏置与乘法位宽；独立 `VEC_ADD` 强制置 `sat_en = 1` | 单点最大累加值 $(-128)(-128)\times 2048 = +3.35\times 10^7 \ll 2^{31}-1$（INT32 `ACC` 零溢出）；`PPU` 64-bit 中间运算杜绝 `+Bias` 溢出，终态严格钳位至 `[-128, 127]`。 |

---

## 6. 端到端走查、验收与演进

### 6.1 TileSpec 到 KernelOp 走查

为与编译器全套详设（[`3.2_compiler_overview_lld.md`](../../compiler/docs/3.2_compiler_overview_lld.md) 第四章、[`3.2b`](../../compiler/docs/3.2b_scheduler_l1_lld.md)、[`3.2c`](../../compiler/docs/3.2c_codegen_npub_lld.md)）无缝咬合，以下先完整走查 **实例一：2-Layer INT8 MLP 首层融合分块 `tiles[0]`（`fc1+relu1`，宏块 `(M_t, K_t, N_t) = (16, 64, 64)`，`k_chunks = 1` 直通 + L1 Cascading 留驻片上）** 的精确输入输出，再对照展示 **实例二：非对齐三块双缓冲 `gemm_int8`（逻辑维度 `(M=13, K=192, N=48)` → 宏块 `(16, 64, 48)`，`k_chunks = 3`）** 的硬件循环与尾块裁边地标指令。

#### （1）实例一输入：`3.2b` 签发给 `3.1` 的只读 `TileSpec` 真实字段取值表（MLP `tiles[0]`）

**表 6-1：MLP 首层 `fc1+relu1` 输入 `TileSpec` 与解析后 `KernelExtraConfig` 完整字段实例表**

| 字段层级与名称 | 实例精确取值 | 微核 `validate()` 与 `emit()` 解读结果 |
| :--- | :--- | :--- |
| `op_kind` / 数据类型 | `"gemm_int8"` / `act="INT8", wgt="INT8", out="INT8"` | 路由至 `GemmInt8Kernel`，`DType.INT8 = 0` |
| 宏块几何 `(m_tile, k_tile, n_tile)` & `k_chunks` | `(16, 64, 64)`，`k_chunks = 1` | 微块网格 `(M_tiles, K_tiles, N_tiles) = (1, 8, 4)`（共 `32` 个 `16×8×16` 分形微块）；走 `k_chunks == 1` 无循环直通分支 |
| 有效边界 `(m_valid, k_last_valid, n_valid)` | `(16, 64, 64)`，`sku_l1_kb = 256` | 整块对齐，`l1_max_lines = 8192` |
| `acc_bank_id` | `0`（映射 `ACC_BANK0 = 0xC000`） | 占用 $1 \times 4 \times 1024 = 4,096\text{ B} \le 16,384\text{ B}$ |
| `l1_bufs["a"]` / `["b"]` | `a`: `L1Slice(0x0000, 32, pp_xor=0, bg=0)`<br>`b`: `L1Slice(0x0800, 128, pp_xor=0, bg=1)` | `a_l1_stride = 64/32 = 2`（`16*2 = 32` 行）；分形 `b` 共 `8*4*4 = 128` 行；`BG0` 与 `BG1` 物理隔离零冲突 |
| `l1_bufs["out"]` / `["bias"]` | `out`: `L1Slice(0x1000, 32, pp_xor=0, bg=2)`<br>`bias`: `L1Slice(0x1800, 8, pp_xor=0, bg=3)` | `out_l1_stride = 64/32 = 2`（`16*2 = 32` 行）；INT32 `bias` 占 `2*4 = 8` 行 |
| `ext_base_ids` & `ext_offsets` & `ext_strides_b` | `a`: `base=4, off=0, stride=64`<br>`b`: `base=0, off=0`；`bias`: `base=0, off=4096 (0x1000)` | 从用户输入 `EXT_BASE_4+0` 读 `X`，从权重包 `EXT_BASE_0+0` 读 32 块分形 `W1`，从 `EXT_BASE_0+0x1000` 读 `B1` |
| `bias_en / res_add_en / a_in_l1 / out_to_ddr` | `bias_en=True, res_add_en=False, a_in_l1=False, out_to_ddr=False` | 融合 Bias + ReLU；**`out_to_ddr=False` 触发 L1 Cascading**：结果 `H` 留在 `0x1000`，省略 `EVT[3]` 与 `TMA_STORE_2D` |
| `quant_slot=0` (`quant_cfg`) | `gran=0, scale_or_l1=35411 (0x8A53), shift_amt=22 (0x16), zp=0` | `pack_csr_quant` $\to$ **`0x0016_8A53_0000`** |
| `postop_slot=0` (`postop_cfg`) | `res_add_en=0, round_mode=0(RNE), act_type=1(RELU), max=127, min=-128` | `pack_csr_postop` $\to$ **`0x0001_007F_FF80`** |

#### （2）实例一输出：`emit_kernel(tiles[0])` 产出的全量 `22` 条 `KernelOp` 符号指令实例表

**表 6-2：`GemmInt8Kernel.emit(tiles[0])` 输出的全部 22 条 `KernelOp` 内存对象逐条走查表**

| 序号 | `mnemonic` | `flags` 字典键值 | `dst` | `src0` | `src1` | `imm48`（48-bit 十六进制） | 软硬件协同微操作精确解读 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`00`** | `CFG_SETI` | `{"csr_id": 26}` (`0x1A`) | `0x0000` | `0x0000` | `0x0000` | `0x0000_0000_0000` | 写 `CSR_TMA_LD_ATTR`：`ld_dtype = INT8(0)` |
| **`01`** | `CFG_SETI` | `{"csr_id": 40}` (`0x28`) | `0x0000` | `0x0000` | `0x0000` | **`0x0000_1001_0008`** | 写 `CSR_MXU_SHAPE`：装入微块网格 `(M_tiles=1, K_tiles=8, N_tiles=4)`（位域 `(1<<28)+(4<<14)+8`） |
| **`02`** | `CFG_SETI` | `{"csr_id": 8}` (`0x08`) | `0x0000` | `0x0000` | `0x0000` | **`0x0016_8A53_0000`** | 写 `CSR_QUANT_0`：Per-Tensor `shift=22 (0x16), scale=35411 (0x8A53), zp=0` |
| **`03`** | `CFG_SETI` | `{"csr_id": 12}` (`0x0C`) | `0x0000` | `0x0000` | `0x0000` | **`0x0001_007F_FF80`** | 写 `CSR_POSTOP_0`：`RNE(0), act=RELU(1), clamp=[127(0x007F), -128(0xFF80)]` |
| **`04`** | `CFG_SETI` | `{"csr_id": 41}` (`0x29`) | `0x0000` | `0x0000` | `0x0000` | `0x0000_0002_0000` | 写 `CSR_PPU_ATTR`：`dst_stride = 2 Lines`，绑定 `postop_id=0, quant_id=0` |
| **`05`** | `CFG_SETI` | `{"csr_id": 25}` (`0x19`) | `0x0000` | `0x0000` | `0x0000` | `0x0010_0040_0000` | 写 `CSR_TMA_LD_SHAPE`：激活 `A` 搬运 `rows=16 (0x10), row_bytes=64 (0x40), pad=0` |
| **`06`** | `CFG_SETI` | `{"csr_id": 24}` (`0x18`) | `0x0000` | `0x0000` | `0x0000` | `0x0000_0040_0002` | 写 `CSR_TMA_LD_STRIDE`：`ext_stride=64 B, l1_stride=2 Lines` |
| **`07`** | `TMA_LOAD_2D` | `{"base_id": 4, "use_agu_ext": 0, "bcast_en": 0, "zero_pad_en": 1}` | `0x0000` | `0x0000` | `0x0000` | `0x0000_0000_0000` | 入队 `Pipe 0`：从 `EXT_BASE_4 + 0` 搬 `X[16,64]` 入 `BG0: 0x0000` |
| **`08`** | `CFG_SETI` | `{"csr_id": 25}` (`0x19`) | `0x0000` | `0x0000` | `0x0000` | `0x0020_0080_0000` | 写 `CSR_TMA_LD_SHAPE`：分形权重 `B` 搬运 `rows=32 (0x20), row_bytes=128 (0x80)` |
| **`09`** | `CFG_SETI` | `{"csr_id": 24}` (`0x18`) | `0x0000` | `0x0000` | `0x0000` | `0x0000_0080_0004` | 写 `CSR_TMA_LD_STRIDE`：连续分形块 `ext_stride=128 B, l1_stride=4 Lines` |
| **`10`** | `TMA_LOAD_2D` | `{"base_id": 0, "use_agu_ext": 0, "bcast_en": 0, "zero_pad_en": 0}` | `0x0800` | `0x0000` | `0x0000` | `0x0000_0000_0000` | 入队 `Pipe 0`：从 `EXT_BASE_0 + 0` 长突发搬 4 KB `W1` 入 `BG1: 0x0800` |
| **`11`** | `SET_EVENT` | `{"src_pipe_id": 0}` | `0x0001` | `0x0000` | `0x0000` | `0x0000_0000_0000` | `TMA_LD` 搬完 `X, W1` 退休时置位 `EVT[0] (+1)` |
| **`12`** | `WAIT_EVENT` | `{"dst_pipe_id": 2, "consume_en": 1}` | `0x0001` | `0x0000` | `0x0000` | `0x0000_0000_0000` | `MXU` 队头等待并消费 `EVT[0] (-1)` |
| **`13`** | `MXU_GEMM` | `{"act_dtype": 0, "acc_en": 0, "wgt_same_as_act": 1}` | **`0xC000`** | `0x0000` | `0x0800` | `0x0000_0000_0000` | 单指令流式计算 32 个 `16×8×16` 微块：`L1[0x0000] × L1[0x0800] → ACC_BANK0` |
| **`14`** | `SET_EVENT` | `{"src_pipe_id": 2}` | `0x0004` | `0x0000` | `0x0000` | `0x0000_0000_0000` | `MXU` 算完置位 `EVT[2] (+1, mask=1<<2)` |
| **`15`** | `CFG_SETI` | `{"csr_id": 26}` (`0x1A`) | `0x0000` | `0x0000` | `0x0000` | `0x0000_0000_0003` | 切 `CSR_TMA_LD_ATTR`：`ld_dtype = INT32(3)` 准备搬 `Bias` |
| **`16`** | `CFG_SETI` | `{"csr_id": 25}` (`0x19`) | `0x0000` | `0x0000` | `0x0000` | `0x0004_0040_0000` | `Bias` 形状：`rows=N_tiles=4, row_bytes=64 B`（共 `256 B`） |
| **`17`** | `CFG_SETI` | `{"csr_id": 24}` (`0x18`) | `0x0000` | `0x0000` | `0x0000` | `0x0000_0040_0002` | `Bias` 步长：`ext_stride=64 B, l1_stride=2 Lines` |
| **`18`** | `TMA_LOAD_2D` | `{"base_id": 0, "use_agu_ext": 0, "bcast_en": 0, "zero_pad_en": 0}` | `0x1800` | `0x0000` | `0x1000` | `0x0000_0000_0000` | 与 `MXU[13]` 并行：从 `EXT_BASE_0 + 4096 (0x1000)` 搬 `B1` 入 `BG3: 0x1800` |
| **`19`** | `SET_EVENT` | `{"src_pipe_id": 0}` | `0x0010` | `0x0000` | `0x0000` | `0x0000_0000_0000` | `Bias` 到位后置独立辅助槽 `EVT[4] (+1, mask=1<<4)` |
| **`20`** | `WAIT_EVENT` | `{"dst_pipe_id": 3, "consume_en": 1}` | **`0x0014`** | `0x0000` | `0x0000` | `0x0000_0000_0000` | `PPU` 原子等待并同时消费 `EVT[2] + EVT[4]`（`0x0014 = (1<<2)+(1<<4)`） |
| **`21`** | `PPU_STORE` | `{"out_dtype": 0, "bias_en": 1, "acc_is_fp32": 0}` | **`0x1000`** | `0xC000` | `0x1800` | `0x0000_0000_0000` | `ACC0 + B1` 重缩放 + `ReLU` 写出 `H` 驻留 `BG2: 0x1000`（退场全部 `EVT == 0`！） |

**实例一周期/带宽溯源与片上驻留复用审计（锚定 [`arch/configs/npu_sku_params.jsonc`](../../../arch/configs/npu_sku_params.jsonc)）**：
- **总线节拍与传输耗时溯源**：`GEN1_4T` 的 `axi_data_bits = 256`（即 $B_{\text{axi}} = 32\text{ B/cyc}$，`@ 1000 MHz` 单口峰值 `32 GB/s`），`KV260_ITER1_K2` 的 `axi_data_bits = 128`（即 $B_{\text{axi}} = 16\text{ B/cyc}$，`@ 100 MHz` 单口峰值 `1.6 GB/s`）。因此在实例一中，`op[07]` 搬入激活 `X`（$16 \times 64 = 1,024\text{ B}$）对应 `GEN1_4T` $1024/32 = 32$ 拍数据突发（`KV260` $1024/16 = 64$ 拍）；`op[10]` 搬入分形权重 `W1`（$32 \times 128 = 4,096\text{ B}$）对应 `GEN1_4T` $4096/32 = 128$ 拍（`KV260` $256$ 拍）；`op[18]` 搬入 `B1`（$4 \times 64 = 256\text{ B}$）仅需 `8 / 16` 拍，且在 `Pipe 0` 上与 `op[13]` `MXU_GEMM` 完全异步重叠。
- **`MXU` 与 `PPU` 闭式拍数代入**：实例一微块网格 `(m_t, k_t, n_t) = (1, 8, 4)`（$N_{\text{out}} = 4$，`acc_en = 0`），代入同步 3 级 `mac_pe` 流水（$D_{\text{pipe}} = 3$）的全流水闭式公式 $T_{\text{MXU}} = 4 + 8 F_K + (4 - 1)\times\max(8 F_K, 16) + 16 + 3 + 2$：在 `GEN1_4T`（`phys_k0=8`, $F_K=1$）下为 $4 + 8 + 3\times 16 + 16 + 3 + 2 = \mathbf{81\text{ cycles}}$；在 `KV260_ITER1_K2`（`phys_k0=2`, $F_K=4$）下为 $4 + 32 + 3\times 32 + 16 + 3 + 2 = \mathbf{153\text{ cycles}}$（与 `3.2` 总览 §4.4 及 `3.2b` 表 2-3 口径 100% 一致）。`op[21]` `PPU_STORE` 耗时 $2\times 4\text{ (Bias 预载)} + 4\times 16\text{ (流式出站)} + 3 = \mathbf{75\text{ cycles}}$（完整配置 3 级流水目标；Iter-1 串行 RTL 标定态为逐行 4 拍）。
- **片上数据常驻复用（Stationary Reuse & Cascading）兑现**：① `tiles[0]` 因 `out_to_ddr = False` 省略 `TMA_STORE_2D`，输出 `H[16, 64] = 1,024 B` 原地常驻 `BG2: 0x1000`，下一层 `tiles[1]` 设 `a_in_l1 = True` 直接跳过 `TMA_LOAD_2D(A)` 从 `0x1000` 直读，一进一出省去 **`2,048 B`** DDR 流量；② 同理，当大层沿列维 $N$ 切为多个宏块（`n_chunks > 1, k_chunks = 1`）时，首块加载 `A[M_t, K]` 入 `BG0` 后，后续 `n_chunk = 1 .. n_chunks-1` 均由 `3.2b` 置 `a_in_l1 = True`，本模板自动免除左矩阵 `A` 的重复 DDR 搬运，仅流式更换 `BG1` 中的权重列块 `B`。

#### （3）实例二地标对照：非对齐三块双缓冲（`M=13, K=192, N=48` → 宏块 `(16, 64, 48)`，`k_chunks = 3`）

当输入维度变为非对齐且需跨 3 个 K-Chunk 累加（`m_valid=13, n_valid=48, k_last_valid=64`，`a.pp_xor=0x0020`, `b.pp_xor=0x0080`, `out_to_ddr=True`）时，`GemmInt8Kernel.emit` 共生成 **`64` 条 `KernelOp`**（通过 `verify_static_gates` 测得 `max_loop_depth=1`、`max_in_flight_events={0..4: 1}`、终态 `final_events` 16 槽全 `0`），其区别于单块直通的四大关键地标指令如下：

- **`op[05..16]`（6 槽 `@AGU0..5` 初始化与清零）**：`AGU_INIT` 将 `slot 0/1` 设为 `0x0000 / 0x0020 (xor=0x0020)`、`slot 2/3` 设为 `0x0800 / 0x0880 (xor=0x0080)`、`slot 4/5` 设为 Chunk 2 外部字节偏移 `0x0080 (128B)` 与 `0x1800 (6144B)`，紧接 4 条 `AGU_STEP(slot=0..3, lvl=0, step=0)` 与 2 条外部步进 `AGU_STEP(slot=4, step=64B)`、`AGU_STEP(slot=5, step=3072B)`；
- **`op[34..46]`（11 条循环体的零气泡硬件循环）**：`op[34] LOOP_BEGIN(lvl=0, dst=1, src0=12)`（`end_pc_off = 11 + 1 = 12`）包裹稳态迭代——`op[38] TMA_LOAD_2D(dst=0xEF00[@AGU0], src0=0xEF04[@AGU4])` 与 `op[44] MXU_GEMM(dst=0xC000, src0=0xEF01[@AGU1], src1=0xEF03[@AGU3], acc_en=1)` 并行重叠，末尾 `op[46] LOOP_END(lvl=0, dst=0x003F)` 单拍同步更新全部 6 个 `@AGU` 槽；
- **`op[47..49]`（Epilogue 排空残余 WAR 与确定性末块累加）**：`op[47] WAIT_EVENT(dst_pipe=0, dst=0x0002)` 精准消费掉 `EVT[1]` 残余的最后 1 枚 WAR 信用，`op[49] MXU_GEMM(dst=0xC000, src0=0x0000, src1=0x0800, acc_en=1)` 以确定性字面量读回 Ping 槽完成 Chunk 2 终局累加；
- **`op[61..63]`（非 16 对齐尾块 `M=13` 精确 `WSTRB` 写回）**：`op[61] CFG_SETI(CSR_TMA_ST_SHAPE, imm48=0x000D_0030_0000)` 严格下发 `rows = 13 (0x000D), row_bytes = 48 (0x0030)`，驱动 `TMA_STORE_2D` 仅向 DDR 写出 `13 × 48 = 624 B` 有效负载。

---

### 6.2 单元测试与 Kernel QA 验收

本模块白盒单测（[`sw/kernels/test_p1_kernels.py`](../test_p1_kernels.py)，共 24 项测试方法，`0.02s` 全绿）与独立盲测团队 `4.2 Kernel QA`（[`verif/kernel_qa/test_kernel_qa.py`](../../../verif/kernel_qa/test_kernel_qa.py)，含 56 组真实 Verilator RTL `PHYS_K0=8` 与 `PHYS_K0=2` 回归）构成完整双重验证闭环：

**表 6-3：`3.1` 算子微内核白盒单测、负面注入与跨平台 RTL 验收计分卡**

| 用例编号 | 验证层级与测试函数名 | 覆盖配置与压力边界（统一 `(M, K, N)` 记法） | 硬性准出断言与当前实测状态 |
| :--- | :--- | :--- | :--- |
| **`UT-KRN-00`** | `test_supported_registry` | 注册表路由键完整性校验 | 断言支持集合严格等于 `{gemm_int8, bias_add_int8, relu_int8, residual_add_int8}`（**PASS**） |
| **`UT-KRN-01`** | `test_ut_krn_01_gemm_three_branches_event_conservation` | `k_chunks ∈ {1, 2, 3, 4, 8}`，宏块 `(16, 64, 16)` | `verify_static_gates` `passed=True`、`final_events` 全 `0`、`max_in_flight <= 2`、64b 编解码往返无损（**PASS**） |
| **`UT-KRN-02`** | `test_ut_krn_02_gemm_all_fusion_combos` | `bias ∈ {F,T}` × `act ∈ {NONE,RELU,CLAMP}` × `res ∈ {F,T}` × `gran ∈ {0,1}` × `round ∈ {RNE,RTZ}` | 全部 48 种 CSR 位域组合静态门禁与 L1/ACC 边界校验 100% 通过（**PASS**） |
| **`UT-KRN-03`** | `test_ut_krn_03_gemm_unaligned_tail_tiles` | 有效 `(M, K, N) ∈ {(1,1,1), (7,5,13), (13,67,25), (17,131,33)}`（覆盖 `k_chunks=3, steady_cnt=0`） | 末块 K 精确剥离，`TMA` 读写形状严格截断至 `(m_valid, k_last_valid, n_valid)`，事件全 `0`（**PASS**） |
| **`UT-KRN-04`** | `test_ut_krn_04_gemm_l1_cascading` | `a_in_l1=True, out_to_ddr=False, k_chunks=1` | 断言 `TMA_STORE_2D` 条数 `== 0`、`TMA_LOAD_2D` 条数 `== 1`（仅搬权重 `B`），无悬空事件（**PASS**） |
| **`UT-KRN-04b`** | `test_ut_krn_04b_gemm_b_in_l1_stationary_reuse` | `b_in_l1=True, bias_in_l1=True, a_in_l1=False, k_chunks=1` | 断言 `TMA_LOAD_2D` 仅 `1` 条且目标为 `l1_bufs["a"]`，免 `ext_base_ids["b"/"bias"]`，静态门禁与往返编解码全绿（**PASS**） |
| **`UT-KRN-05`** | `test_ut_krn_05_bias_add_single_and_multi_row` | `(M=1, N=16)` 免循环分支；`(M=13, N=25)` `LOOP + 2×@AGU` 逐行步进分支 | `M=1` 断言 `LOOP_BEGIN == 0`；`M=13` 断言 `LOOP_BEGIN == 1` 且固定 `src1=l1_bias` 静态门禁全绿（**PASS**） |
| **`UT-KRN-06`** | `test_ut_krn_06_relu_sym_and_asym` | `(M=13, N=33)`，`relu_zp = 0` vs `relu_zp = -12` | `zp=0` 断言 `MOVI == 0`（复用 `0xF000`）；`zp=-12` 断言 `MOVI == 1`（写 `0xF004`）（**PASS**） |
| **`UT-KRN-07`** | `test_ut_krn_07_residual_add` | `(M=7, N=19)` 双输入 `EXT_BASE_4 + EXT_BASE_1 → EXT_BASE_5` | `VEC_ADD(sat_en=1)` 静态门禁、事件守恒与反汇编往返通过（**PASS**） |
| **`UT-KRN-08`** | `test_ut_krn_08_five_whitebox_contracts_all_four_ops` | `gemm_int8 / bias_add_int8 / relu_int8 / residual_add_int8` 逐一验证 5 项契约与 `pack_weights()` | `gemm_int8.pack_weights()` 与 `sw/compiler/backend/weight_packer.py` 委托入口逐字节一致；VEC 声明 `uses_acc=False, acc_bytes=0`（**PASS**） |
| **`UT-KRN-09`** | `test_ut_krn_09_tensor_binding_driven_emission_zero_bool_switches` | `extra` 中剔除全部 `*_in_l1 / out_to_ddr`，纯由 `tensor_bindings` 驱动 `gemm_int8` 与 `relu_int8` | 精确按 `already_loaded / keep_in_l1` 跳过搬运与写回，`verify_static_gates` 全绿（**PASS**） |
| **`UT-KRN-10`** | `test_ut_krn_10_tactic_pool_zero_intrusion_decorator` | `@register_tactic("relu_int8", "tier2_ut_custom_fast", tier=2)` 动态注册并卸载 | 新策略即时进入 `query_op_tactics()` 择优排序并可无副作用卸载（**PASS**） |
| **`UT-KRN-11`** | `test_ut_krn_11_tactic_cost_cache_overrides_analytical` | `(64, 192, 192)` `gemm_int8` 注入 `CalibratedTacticCost(ca_cycles=123)` | `cost_source == "ca_cache"` 覆盖解析周期并改变最优策略排序（**PASS**） |
| **`UT-KRN-12`** | `test_ut_krn_12_large_dim_non_acc_vec_no_acc_16kb_error` | `relu_int8` `(16, 1024)` 校验 `resources()`、`query_tactics()` 与 `emit_ops()` | `acc_bytes == 0`、`n_tile == 1024`、`n_chunks == 1` 且静态门禁全绿（**PASS**） |
| **`UT-KRN-13`** | `test_ut_krn_13_contract_v2_reexport_and_role_specs_bind_roles` | `op_contract` 同源重导出 + 4 算子 `role_specs / cascadable_strip_axes / bind_roles()` | 确认 `base.py` 零重复定义且 4 算子完整支持声明式角色绑定（含 `bias_en=False` 残差位序）（**PASS**） |
| **`UT-KRN-14`** | `test_ut_krn_14_external_tile_constraints_and_proposal_v2_fields` | `gemm_int8` 与 3 个 VEC 算子注入 `external_tile_constraints={"M": 16}` / `{"N": 32}` | 强制锁定目标轴分块尺寸，正确填充 `tile_axes / chunk_axes / strip_axis / strip_row_stride_lines / candidate_layouts`（**PASS**） |
| **`UT-KRN-15`** | `test_ut_krn_15_filter_by_budget_and_pinned_inputs_exclusion` | 紧凑 `TacticBudget`（含 `BG0=0`）下对比 `pinned_inputs` 开关与 `filter_by_budget=True` | 未固定时准确滤除超预算策略；`pinned_inputs` 排除双重扣减后通过预算并支持 Tier-1 缩块兜底（**PASS**） |
| **`UT-KRN-16`** | `test_ut_krn_16_emit_segment_explicit_out_of_loop_sync_anchors` | 全 4 算子（含 `gemm k_chunks=1/2/3/5` K-tail、级联、`bias_add` 多行循环）调用 `emit_kernel_segment()` | 所有 `SyncAnchor` 均过 `seg.validate()`、严格满足 `loop_depth == 0` 且指令索引位于所有循环体外（**PASS**） |
| **`UT-KRN-NEG-01`** | `test_neg_01_acc_oob` | `gemm_int8` `(64, 32, 128)` 触发 ACC 32 KB 超限 | 精确抛出 `E_KRN_ACC_OOB`（**PASS**） |
| **`UT-KRN-NEG-02`** | `test_neg_02_pp_xor_aliasing` | `L1Slice(0x0040, 64, pp_xor=0x0040)` 触发异或进位混叠 | 精确抛出 `E_KRN_L1_OOB_OR_OVERLAP`（**PASS**） |
| **`UT-KRN-NEG-03`** | `test_neg_03_event_duplicate_and_oob` | 重复事件槽与槽号 `16` 越界注入 | 精确抛出 `E_KRN_EVENT_INVALID`（**PASS**） |
| **`UT-KRN-NEG-04`** | `test_neg_04_agu_short_and_dup` | `k_chunks=4` 下 `@AGU` 槽不足 6 个或含重复槽号 | 精确抛出 `E_KRN_AGU_INVALID`（**PASS**） |
| **`UT-KRN-NEG-05`** | `test_neg_05_res_add_mismatch` | `TileSpec.res_add_en=True` 与 `postop_cfg.res_add_en=0` 失配 | 精确抛出 `E_KRN_CSR_RANGE_ERR`（**PASS**） |
| **`UT-KRN-NEG-06`** | `test_neg_06_per_ch_missing_zp_and_casc_kchunks` | 缺 `zp` 缓冲、`a_in_l1/b_in_l1` 配 `k_chunks=2`、缺 `ext_base_ids["b"]` | 精确抛出 `E_KRN_BUF_MISSING` / `E_KRN_SHAPE_INVALID` / `E_KRN_EXT_BASE_INVALID`（**PASS**） |
| **`QA-KRN-RTL`** | `4.2` 双配置 Verilator RTL 盲测 | 4 大算子 × 极值饱和/尾块/Per-Channel/非对称 ZP（共 **56 组真实 RTL 仿真**） | **`PVModel == Independent FP64 == Verilator(PHYS_K0=8) == Verilator(PHYS_K0=2)` 0-ULP 逐字节一致**，尾块外 `0xA5` 哨兵 0 污染（**PASS**） |

---

### 6.3 设计边界与已知局限

为确保架构审查员无需阅读一行 Python 源码即可直接把关本模块的全部方案边界、显式非目标与潜在优化短板，下表汇总 `3.1` 在 Iter-1 阶段的 **7 项显式取舍与已知局限**：

**表 6-4：`3.1` 算子微内核库设计边界、显式取舍与当前已知局限（Known Limitations & Non-Goals）**

| 编号 | 类别 | 具体边界 / 已知局限描述 | 当前静态门禁 / 运行兜底机制 | 规划归属与演进动作 |
| :---: | :---: | :--- | :--- | :--- |
| **`LIM-31-01`** | **片上驻留边界** | **`a_in_l1` 与 `b_in_l1` 严格限定仅支持 `k_chunks == 1`**：当归约深度 $K$ 超过单 BG 容量被切为 `k_chunks >= 2` 时，整条 $K$ 无法常驻片上，不可开启 `A-stationary` 或 `B-stationary` 复用 | `GemmInt8Kernel._validate_specific` 直接以 **`E_KRN_SHAPE_INVALID`** 硬拦截 | 物理容量决定（非缺陷）；大 $K$ 走块内 `pp_xor` 双缓冲，配合 `3.2b` 放开 $K_t$ 上限尽量维持 `k_chunks == 1` |
| **`LIM-31-02`** | **迭代非目标** | **`gemv_fold_en`（`M=1` 脉动折叠）在 Iter-1 显式禁用**：Iter-1 P1 RTL 与 `gemm_int8` 仅实现标准 `16×8×16` 映射，`M=1` 场景下存在 `15/16` 行算力闲置 | `GemmInt8Kernel._validate_specific` 遇到 `gemv_fold_en=True` 立刻抛 **`E_KRN_CSR_RANGE_ERR`**（防下发至 P1 RTL 触发 `IRQ_ILLEGAL_INSN`） | **Iter-2B** 落地 `linear_w4a8_gemv_decode` 正式开启 `gemv_fold=1` |
| **`LIM-31-03`** | **算子与精度范围** | **Iter-1 仅落地 4 个纯 `INT8` 算子模板**（`gemm_int8` / `bias_add_int8` / `relu_int8` / `residual_add_int8`），且 `scale_is_fp16 == 0`、`gran ∈ {0, 1}`、`round_mode ∈ {0, 1}`；视觉卷积、LLM 低比特与非线性算子均属本阶段 Non-Goals | `MicroKernelTemplate.validate` 对非 `"INT8"` 抛 **`E_KRN_DTYPE_UNSUPPORTED`**，未注册算子抛 **`E_KRN_UNSUPPORTED_OP`** | **Iter-2A** 扩展 `conv2d_im2col / dwconv_vec / resize_bilinear`；**Iter-2B** 扩展 `W4A8 / flash_attn / rmsnorm / rope / swiglu`；**Iter-3B** 扩展 `l2_allreduce_tp4` |
| **`LIM-31-04`** | **跨模块兼容过渡** | **`OpFamily` 5 项白盒契约、`TacticPool` 与统一 `TensorBinding` 已在 `3.1` 全面落地**，但 `KernelExtraConfig` 仍保留对旧 `extra` 布尔开关（表 1-8）的空 `tensor_bindings` 回退路径以兼容既有测试 | `spec.tensor_bindings` 严格优先于旧 `extra` 开关；新策略统一经 `@register_tactic` 注册 | 待 `3.2b` 调度器全面切换至 `TensorBinding` + `query_op_tactics()` 后逐步废弃旧 `extra` 回退分支 |
| **`LIM-31-05`** | **微优化短板** | **`gemm_int8` Branch A (`k_chunks == 1`) 无条件成对发射 `EVT[0]`**：即使自定义测试同时置 `a_in_l1=True` 且 `b_in_l1=True`（0 次 `TMA_LOAD_2D`），仍会发射成对 `SET/WAIT EVT[0]` 空屏障（多占 `2` 条指令） | `3.2b` 所有合法调度恒加载 `A` 或 `B` 至少其一（不触发空屏障）；即使双 `True` 也保持 `#SET == #WAIT` 净零守恒、0 死锁 | 可选小重构：增加 `if not (cfg.a_in_l1 and cfg.b_in_l1)` 条件守卫（若启用需同步调整 `_validate_specific` 中 `tma_to_mxu` 必填规则） |
| **`LIM-31-06`** | **同 BG 争用与循环层级** | ① 块内 `k_chunks >= 2` 双缓冲按 `L1Slice.pp_xor` 在同一 BG 内翻转（全流水硬件下 `TMA_LD` 与 `MXU` 同 BG 访问存在 `~8.32%` 单口子 Bank 争用）；② 默认使用 `k_loop_lvl = 0` / `vec_loop_lvl = 0`，未利用 `lvl 1..3` 外层硬件循环压缩多输出块指令体积 | `RTL_CALIBRATED` 串行态争用 `0%`；静态展开外层 `M×N` 块支持跨块奇偶双槽差异化地址与零气泡重叠 | ① 跨 BG 乒乓交由 **`OPT-I2-L1-XBG`** 在 Iter-2A 随全流水 RTL 一并落地；② 大模型多块指令体积压缩在 Iter-2 评估 |
| **`LIM-31-07`** | **块内局部 CSR 冗余** | 为保证单个 `TileSpec` 独立白盒可测，`3.1` 每次 `emit()` 均完整发射所需 `CFG_SETI`（如 `CSR_TMA_LD_ATTR`、`CSR_MXU_SHAPE`、`CSR_QUANT_*`），刻意不做跨 Tile 冗余消除 | 下游 **`3.2c` `csr_dedup` Pass** 在全图拼接后统一消除冗余 Shadow CSR 写，不增加最终 `.npub` 体积与运行拍数 | 刻意保留的架构分层取舍（确保 `3.1` 单块无隐含前置状态依赖） |

---

### 6.4 跨迭代微核演进蓝图

得益于已拍板的 **5 项白盒契约 API 与两档算子策略池（Tier-1 任意 Shape 保底含 2-Pass Online 归约 + Tier-2 热点 Shape 极致特化）**，后续视觉大模型与 3B–10B LLM 新算子无需改动 `3.2b` 调度底座一行代码，仅需按 `OpFamily` 契约注册对应策略并附带几何图与独立 0-ULP 盲测即可平滑接入：

```mermaid
flowchart LR
    subgraph FA2["Iter-2B FlashAttention-2 双 ACC 块内闭环"]
        Q_L1["L1 常驻 Q_tile<br/>免重复 DDR 搬运"]
        KV_PP["L1 双缓冲 K_j / V_j<br/>Ping/Pong 流式预取"]
        S_ACC["MXU 算注意力得分<br/>Q * K_j^T 写 ACC_BANK0"]
        S_L1["PPU 出站至 L1_S<br/>叠加因果掩码"]
        ONLINE["VEC 在线 Softmax<br/>求行缩放 alpha 与量化 P_j"]
        RESCALE["ACC_BANK1 在线累加<br/>ACC_RESCALE + P_j * V_j"]
        NORM["末轮出站归一化<br/>乘 1/l 后 TMA_ST 写回"]
    end

    Q_L1 --> S_ACC
    KV_PP --> S_ACC --> S_L1 --> ONLINE --> RESCALE --> NORM
```

**图 6-1：Iter-2B `FlashAttention-2` 双 Bank `ACC` 在线 Softmax 块内零落盘闭环流程**

图 6-1 中双累加器协同消除 $O(S^2)$ 注意力矩阵片外访存的五步执行机理如下：
1. **分块注意力得分计算（`S_ACC`）**：`Q_tile` 常驻 `L1`，双缓冲流式灌入 `K_j / V_j`，由 `MXU_GEMM(Q * K_j^T)` 每次以 `acc_en = 0` 覆写 `ACC_BANK0 (0xC000)`。
2. **掩码出站（`S_L1`）**：经 `PPU_STORE` 将当前块得分写至片上 `L1_S` 缓冲并叠加因果掩码（Causal Mask $-\infty$）。
3. **在线统计量更新与重标定（`ONLINE`）**：`VEC_REDUCE(MAX/SUM, FP32)` 与 `VEC_SFU(EXP)` 更新运行期行最大值 $m_{\text{new}}$、行修正因子 $\alpha = \exp(m_{\text{old}} - m_{\text{new}})$ 与局部概率 $P_j$，再经 `VEC_QUANT` 落入 `L1_P`。
4. **双 Bank 原地缩放累加（`RESCALE`）**：首块 `j == 0` 跳过 `ACC_RESCALE`，直接以 `MXU_GEMM(acc_en=0)` 初始化 `ACC_BANK1 (0xC800)`（防未初始化 SRAM 引发 `0 * NaN` 污染）；后续块 `j > 0` 先用 `ACC_RESCALE(0xC800, alpha)` 原地缩放历史未归一化输出 $\tilde{O}$，再以 `MXU_GEMM(P_j * V_j -> 0xC800, acc_en=1)` 累加当前块贡献。
5. **终局归一化出站（`NORM`）**：全部 KV 块遍历完毕后，由 `PPU_STORE(0xC800 -> L1_O)` 导出至 `L1`，配合 `VEC_SFU(RECIP 1/l)` 与 `VEC_MUL(row_bcast_en=1)` 完成逐行归一化并经 `TMA_STORE_2D` 一次性写回 DDR。

**表 6-5：`3.1` 算子微内核库后续迭代演进路线与核心微架构机制表**

| 目标迭代 | 新增微核 `op_kind` | 启用新 ISA 原语 | 核心块内流水设计与硬件性能抓手 |
| :---: | :--- | :--- | :--- |
| **`Iter-2A`**<br>（视觉 YOLOv8s） | `conv2d_im2col`<br>`dwconv_vec`<br>`resize_bilinear` | `TMA_LOAD_IM2COL`<br>`VEC_FMA`<br>`TMA_RESIZE` | • **标准卷积 `Im2Col`**：由 `TMA_LOAD_IM2COL(out_layout=0)` 在 DMA 入站通路随路完成滑窗展开与非对称 `pad_val = act_zp` 填充，主循环 **100% 复用 `gemm_int8` 三分支双缓冲骨架**<br>• **深度可分离卷积 `DWConv`**：规避 `MXU` 仅 `1/16` 通道利用率陷阱，切换 `out_layout=1 (Flat)` + `VEC_FMA` 逐通道乘加<br>• **双线性插值 `Resize`**：挂入 `TMA_LD` 管道按全局坐标分块无接缝缩放，与前层 `TMA_ST` 全双工重叠 |
| **`Iter-2B`**<br>（LLM 权重压缩） | `linear_w4a8_prefill` | `MXU_GEMM (W4A8)`<br>`CSR_WGT_DEQUANT` | • **`W4A8` 随路分组反量化**：`validate()` 强校验 `k_tile % 2 == 0`，将每组（`group_size = 64 / 128`）的 Scale/ZP 随 4-bit 分形权重同步双缓冲预取入 `l1_bufs["scale"]`，由 `MXU` 入口 `IBUF_B` 硬件实时解包为 INT8 喂满 2,048 MAC/cyc |
| **`Iter-2B`**<br>（LLM 单字解码） | `linear_w4a8_gemv_decode` | `CSR_MXU_SHAPE`<br>(`gemv_fold = 1`) | • **`M=1` `gemv_fold` 脉动折叠**：Decode 阶段 `m_tile == 1` 时若按常规 GEMM 运行会浪费 `15/16` 阵列算力；开启 `gemv_fold_en = True` 后，单行激活向量常驻 L1 免双缓冲，权重分块 Ping/Pong 流式灌入，硬件将 `16×8×16` 阵列沿行向折叠对同一激活向量并行归约，目标 DDR 权重带宽利用率 **$\ge 80\%$** |
| **`Iter-2B`**<br>（LLM 在线注意力与归一化） | `flash_attn_online_softmax`<br>`rmsnorm` / `rope` / `swiglu` | `ACC_RESCALE`<br>`VEC_REDUCE`<br>`VEC_SFU / QUANT`<br>`VEC_PERM` | • **`FlashAttention-2` 双 Bank `ACC` 零落盘流水**（见上图）：`ACC_BANK0 (0xC000)` 算分块注意力得分 $S_j = Q K_j^T$，`ACC_BANK1 (0xC800)` 常驻累加未归一化输出 $\tilde{O}$；**首块 `j == 0` 强制跳过 `ACC_RESCALE` 直接以 `acc_en=0` 初始化 `ACC_BANK1`（根除未初始化 SRAM `0 * NaN` 污染）**，`j > 0` 用 `ACC_RESCALE` 按行因子 $\alpha = \exp(m_{\text{old}} - m_{\text{new}})$ 原地修正 `ACC_BANK1` 后累加 $P_j V_j$，末轮经 `PPU_STORE` 落 L1 后用 `VEC_MUL(row_bcast_en=1)` 乘 $1/l$ 归一化，**$O(S^2)$ 注意力矩阵全程 0 字节落 DDR** |
| **`Iter-3B`**<br>（Gen-2 20T 四核集群） | `l2_allreduce_tp4` | `BARRIER`<br>`L2_WIN (0xD000+)` | • **四核张量并行（TP4）片上归约**：4 核各自算完 `1/4` 列切分或局部 `K` 归约后，写入共享 `2–4 MB Shared L2` 窗口（`0xD000..0xDFFF`），经硬件 `BARRIER` 确认全核 AXI `BRESP` 落盘后由 `VEC_ADD` 完成跨核无 DDR 汇总 |
