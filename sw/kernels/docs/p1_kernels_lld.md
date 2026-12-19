# `3.1` NPU 算子微内核模板库详细设计文档（LLD）

[TOC]

> **文档状态**：Iter-1 v1.4 冻结详设（`3.1` 独立席位 Human-First LLD · 含客户高阶算子开发指南 + 四大核心子问题就地完整闭环 · 全篇统一 `(M, K, N)` 矩阵维度记法）  
> **归属席位**：`3.1` NPU 算子库工程师（`sw/kernels/{__init__,base,registry,gemm_int8,vec_p1,test_p1_kernels}.py`）  
> **上游锁定真源（SSOT）**：  
> - 硬件指令集与 SKU 物理参数：[`arch/configs/npu_isa_v1.jsonc`](../../../arch/configs/npu_isa_v1.jsonc) · [`arch/configs/npu_sku_params.jsonc`](../../../arch/configs/npu_sku_params.jsonc) · [`arch/specs/npu_isa_v1.md`](../../../arch/specs/npu_isa_v1.md) · [`arch/configs/README.md`](../../../arch/configs/README.md)  
> - 芯片微架构时序与片上布局：[`rtl/docs/p1_mas_pinlist.md`](../../../rtl/docs/p1_mas_pinlist.md)  
> - 软件总设与冻结 IR 契约：[`docs/software_design_master.md`](../../../docs/software_design_master.md)（第一章）· [`sw/compiler/ir/schedule_ir.py`](../../compiler/ir/schedule_ir.py) · [`sw/compiler/ir/npu_isa_v1.py`](../../compiler/ir/npu_isa_v1.py)  
> **上下游衔接详设**：[`3.2` 编译器总体架构](../../compiler/docs/3.2_compiler_overview_lld.md) · [`3.2a` 前端与量化](../../compiler/docs/3.2a_frontend_quant_lld.md) · [`3.2b` 调度与 L1 规划](../../compiler/docs/3.2b_scheduler_l1_lld.md)（上游 `TileSpec` 签发方）· [`3.2c` 代码生成与打包](../../compiler/docs/3.2c_codegen_npub_lld.md)（下游 `List[KernelOp]` 消费与 `.npub` 封装方）

---

## 第一章：模块职责定位、软硬协同边界与微核架构总览

### 1.1 全栈四棒接力定位与无核内标量 CPU（No-SU）下的微核使命

在 Edge-AI NPU 离线编译与算子软件栈中，芯片为换取端侧极致算力面积比与确定性延迟，主动砍掉了核内通用标量处理器（No-SU）与硬件自动数据 Cache，仅保留 **单发射非阻塞前端（Core Frontend）+ 5 条异步执行管道（`TMA_LD / TMA_ST / MXU / PPU / VEC`）+ `256 KB` 4-Bank-Group `L1` Scratchpad + 双 Bank `32 KB` `ACC` + `16×4-bit` 事件记分牌（`EVT[0..15]`）+ 4 级硬件循环与 8 槽地址生成单元（`@AGU0..7`）**。

为驾驭这套全显式硬件，编译与算子栈按职责正交拆分为四棒单向流水线，其中 **`3.1` NPU 算子微内核库（`sw/kernels/`）** 承担承上启下的 **第 3 棒——单宏块（Single Macro-Tile）五管道微核流水编排**：

1. **第 1 棒（`3.2a` 前端与量化）**：导入 `.onnx`、执行无环子图切分与硬件级序感知融合，完成全目标混合精度（`INT8/UINT8/W4A8 + FP16/BF16/FP32`）定型与边界量化/反量化求解（`Iter-1` 先落地 `INT8/INT32` 路径），输出与片上地址无关的 `GraphIR`；
2. **第 2 棒（`3.2b` 调度与 L1 规划）**：统筹全局跨层视野，基于 5 管道闭式 Roofline 模型切分矩阵乘 `(M, K, N)` 宏块、离线完成 6D 分形权重重排、规划 4-BG `L1` Arena 地址与跨层 Cascading 驻留策略，向本模块签发只读的 **`TileSpec`** 派工单；
3. **第 3 棒（本模块 `3.1` 算子微内核库）**：严格只读消费单张 `TileSpec`，专注**单个宏块时空边界内部**的极致指令编排——执行 6 条出厂合法性门禁、将 L1 宏块映射至硬件 `M0×K0×N0 = 16×8×16` 原子分形微块网格、编排 `k_chunks = 1 / 2 / >=3` 三分支双缓冲与 `@AGU` 乒乓翻转、精确裁切非 `16/8` 对齐尾块，产出块内事件 100% 净零守恒的符号指令序列 **`List[KernelOp]`**；
4. **第 4 棒（`3.2c` 代码生成与打包）**：拼接全图所有 Tile 的 `List[KernelOp]`，反向注入跨 Tile / 跨层同步事件（`EVT[6..12, 14]`），消去冗余 Shadow CSR 写，运行 5 管道向量时钟静态死锁与数据竞争门禁，最后按硬件 SSOT 编码为 64-bit 机器码并封装 `.npub`。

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
- **`3.1` 微核五步内部流水**：① `registry.py` 按 `spec.op_kind` 通过 `emit_kernel(spec)` 分派模板实例；② `base.py` 将 `spec.extra` 一次性解析为不可变 `KernelExtraConfig`；③ `MicroKernelTemplate.validate()` 执行 6 条数学不变量硬门禁；④ 按算子类型进入 `gemm_int8.py`（`k_chunks = 1 / 2 / >=3` 双缓冲 + `PPU_STORE` 随路融合）或 `vec_p1.py`（`bias_add_int8 / relu_int8 / residual_add_int8`）；⑤ 调用 `pack_csr_*` 与符号构建器拼装 48-bit Shadow CSR 载荷。
- **下游单向交付（`3.2c` 代码生成）**：输出不含末尾 `HALT`、且块内私有事件槽（矩阵槽 `0..4`、向量槽 `5, 13`）100% 满足动态 `#SET == #WAIT` 净零守恒的 `List[KernelOp]`，交由 `3.2c` 注入跨块同步（`EVT[6..12, 14]`）、通过 5 管道向量时钟静态安检并编码封装为 `.npub`。

> **全篇矩阵维度记法统一约定**：为严格对齐硬件脉动点积阵列的物理几何 **`M0×K0×N0 = 16×8×16`**（计算 $C[M, N] = A[M, K] \times B[K, N]$，其中 $M$ 为输出行数、$K$ 为内积归约深度、$N$ 为输出通道列数），**本文档所有公式推导、分块元组、微块网格与走查算例一律按 `(M, K, N)` 顺序书写**——即软件 L1 宏块记为 `(M_t, K_t, N_t)`、单宏块内含硬件微块数记为 `(M_tiles, K_tiles, N_tiles)`。Python 冻结数据类 `TileSpec` 中各维度均通过具名字段（`m_tile`、`k_tile`、`n_tile`）显式读写，彻底杜绝位置参数混淆。

---

### 1.2 Iter-1（P1）交付矩阵、精确 I/O 边界与四条防越位铁律

面向 Iter-1 锚定网络（2-Layer INT8 MLP + Bias + ReLU + Residual）与 `4.2 Kernel QA` 单算子盲测，本模块交付 **4 个正交微内核模板**，完整覆盖融合矩阵乘主干与独立向量后处理通路：

**表 1-1：`3.1` Iter-1（P1）四大微内核模板交付矩阵**

| 序号 | 注册名 `op_kind` | 模板实现类 | 协同硬件管道 | 位精确计算语义 | 核心工程应用场景 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `gemm_int8` | `GemmInt8Kernel` | `TMA_LD` + `MXU` + `PPU` + `TMA_ST` | `INT8 × INT8 → INT32 ACC`，可选随路融合 `PPU_STORE`（`INT64 Bias → 定点缩放 RNE/RTZ + ZP → Act → ResAdd → INT8 饱和`） | MLP 全连接层（融合 Bias+ReLU 或 Bias+Residual）、纯矩阵乘基准压测 |
| **2** | `bias_add_int8` | `BiasAddInt8Kernel` | `TMA_LD` + `VEC` + `TMA_ST` | $\text{Out}[m, n] = \text{clamp}(\text{int16}(X[m, n]) + \text{int16}(\text{Bias}[n]), -128, 127)$（1D 通道偏置跨 $M$ 行广播） | 独立 Bias 算子验证、非矩阵乘后接的一维通道偏置加法 |
| **3** | `relu_int8` | `ReluInt8Kernel` | `TMA_LD` + `VEC` + `TMA_ST` | $\text{Out}[m, n] = \max(X[m, n], \text{relu\_zp})$（对称量化复用 `S0=0`，非对称加载 `S4=relu_zp`） | **Post-Residual ReLU**（如 `ReLU((H·W2 + B2) + X)`，因硬件 `PPU` 固定为 `Act→ResAdd` 需拆出独立片上级联 ReLU） |
| **4** | `residual_add_int8` | `ResidualAddInt8Kernel` | `TMA_LD` + `VEC` + `TMA_ST` | $\text{Out}[m, n] = \text{clamp}(\text{int16}(A[m, n]) + \text{int16}(R[m, n]), -128, 127)$ | 未融合双分支逐元素残差相加、`4.2` 独立饱和算术边界验收 |

**表 1-2：`sw/kernels/` 目录模块划分与四条不可违背的架构红线**

| 源码文件 | 行数规模 | 核心职责与对外导出符号 | 四条全局防越位硬红线 |
| :--- | :---: | :--- | :--- |
| [`sw/kernels/__init__.py`](../__init__.py) | ~47 行 | 聚合导出 `KernelOp`、`MicroKernelTemplate`、`emit_kernel` 与 `pack_csr_*` 公共契约 | **1. 单向只读消费 `TileSpec`**：严禁修改 `sw/compiler/ir/*`，绝不越权做全图切分或全局 L1 Arena 分配。 |
| [`sw/kernels/base.py`](../base.py) | ~610 行 | `KernelOp`、`KernelValidationError`、`KernelExtraConfig`、`MicroKernelTemplate` 6 大校验门禁、11 个 `pack_csr_*` 纯函数与指令构建器 | **2. 零魔数符号化发射**：绝不硬编码 64-bit 指令 Opcode 或二进制位偏移，100% 引用 `sw.compiler.ir.npu_isa_v1` 派生常量。 |
| [`sw/kernels/registry.py`](../registry.py) | ~34 行 | `KERNEL_REGISTRY` 单例注册表、`get_kernel()`、`emit_kernel()`、`list_supported_kernels()` | **3. 严守 Iter-1 19 条 P1 指令集与 `G0` 禁区**：仅发射 19 条 P1 活性助记符，绝不写 Host 专属 `G0 (CSR_EXT_BASE_0..7)`。 |
| [`sw/kernels/gemm_int8.py`](../gemm_int8.py) | ~504 行 | `GemmInt8Kernel`：三分支双缓冲、`@AGU` 乒乓配对、K 尾块剥离与 `PPU_STORE` 融合编排 | **4. 硬件折叠参数完全透明**：模板不感知 `PHYS_K0`，产出的指令流在 `GEN1_4T (K0=8)` 与 `KV260 (K0=2/4)` 上逐比特通用。 |
| [`sw/kernels/vec_p1.py`](../vec_p1.py) | ~314 行 | `BiasAddInt8Kernel`、`ReluInt8Kernel`、`ResidualAddInt8Kernel` 三个向量微核模板 | *(所有向量微核专用事件槽 `5, 13`，与矩阵微核槽 `0..4` 及跨块槽 `6..12, 14` 正交隔离)* |
| [`sw/kernels/test_p1_kernels.py`](../test_p1_kernels.py) | ~334 行 | `UT-KRN-01..07` 功能/守恒单测与 `UT-KRN-NEG-01..06` 负面注入单测套件 | *(单块拼接 `halt_op()` 后直连 `3.2c` `verify_static_gates` 与 `assemble_ops` 往返校验)* |

---

## 第二章：自定义算子微核开发与注册指南（面向客户高阶算子开发工程师）

### 2.1 商业 NPU SDK 算子扩展层定位（对标华为 Ascend C 与 NVIDIA CUTLASS）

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

### 2.2 第一步：如何阅读一张只读 `TileSpec` 派工卡片

当编译器 `3.2b` 调度器决定调用某个算子微核时，会向微核传入一张冻结的 `TileSpec` 实例。客户算子工程师无需关心“整张大图有多大”或“L1 绝对地址怎么分配”，只需从 `spec` 及 `cfg = KernelExtraConfig.from_tile_spec(spec)` 中读取四组预分配信息：

**表 2-1：客户算子工程师视角下的 `TileSpec` 派工卡片四维速读指南**

| 信息维度 | 读取字段路径 | 算子开发工程师使用准则与硬件语义 |
| :--- | :--- | :--- |
| **1. 几何尺寸与有效尾块边界** | 对齐宏块：`spec.m_tile, spec.k_tile, spec.n_tile`<br>真实有效区：`cfg.m_valid, cfg.n_valid, cfg.k_last_valid` | `m_tile / k_tile / n_tile` 是向上对齐到硬件粒度的片上分配尺寸；**配置 `TMA_LOAD_2D` 与 `TMA_STORE_2D` 外部搬运形状时，必须使用 `cfg.m_valid`、`cfg.n_valid` 与 `cfg.k_last_valid`**，以防越界读写 DDR。 |
| **2. 片上预分配地址空间** | `spec.l1_bufs["a" / "out" / ...]`<br>`spec.acc_bank_id`（`0` 或 `1`）<br>`spec.agu_slots`（元组 `0..7`） | • `L1` 行地址：`0x0000 .. 0x1FFF`（256 KB，每行 `32 B`），直接取 `sl.base_line`，双缓冲 Pong 基址为 `sl.base_line ^ sl.pp_xor`<br>• `ACC` 地址：`0 -> 0xC000`，`1 -> 0xC800`<br>• `@AGU` 别名操作数：调 `agu_alias(slot)` 映射至 `0xEF00 + slot`<br>• 标量寄存器：`S0 = 0xF000`（硬连线只读 `0`），通用槽 `S4..S255 = 0xF004..0xF0FF` |
| **3. 片外 DDR 基址与级联驻留标志** | `spec.ext_base_ids["a" / "b" / "out" / ...]`<br>`cfg.ext_offsets` / `cfg.ext_strides_b`<br>`cfg.a_in_l1` / `cfg.b_in_l1` / `cfg.out_to_ddr` | • `EXT_BASE` 约定：`0`=权重段、`1`=中间激活池、`4/7`=用户输入、`5`=用户输出、`6`=只读常量/LUT<br>• **驻留守则**：若 `cfg.a_in_l1 == True`（L1 级联或 `A-stationary "MN"` 复用）跳过 `LD_A`；若 `cfg.b_in_l1 == True`（`B-stationary "NM"` 权重常驻复用）跳过 `LD_B`；若 `cfg.out_to_ddr == False` 跳过末尾 `TMA_STORE_2D`。 |
| **4. 块内私有同步事件槽** | `cfg.events` 字典（槽号 `0..15`） | • 矩阵类算子默认用槽 `0..4`（`tma_to_mxu=0, mxu_to_tma=1, mxu_to_ppu=2, ppu_to_st=3, tma_to_ppu=4`）<br>• 向量类算子默认用槽 `5, 13`（`tma_to_vec=5, vec_to_st=13`）<br>• **红线**：严禁私自占用 `6..12, 14`（专供 `3.2c` 跨 Tile 调度器注入跨块同步），且块内每个槽必须满足动态 `#SET == #WAIT`！ |

---

### 2.3 第二步：继承 `MicroKernelTemplate` 实现校验与指令发射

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

### 2.4 第三步：在 `sw/kernels/registry.py` 注册新算子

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

### 2.5 第四步：单算子事件守恒验证与 `PV == Verilator RTL` 0-ULP 对拍命令

任何新编写或修改的微核在合入前，必须依次通过以下两级自动化门禁：

1. **第一级（毫秒级白盒静态门禁与机器码双射自测）**：在单测中构造覆盖对称/非对称、非 `16/8` 对齐尾块、L1 级联开关及负面非法输入的 `TileSpec`，对 `ops = emit_kernel(spec) + [halt_op()]` 调用 `3.2c` 的 **`verify_static_gates(ops, IsaSpec.load_default())`**，强制断言 `rep.passed == True`、终态 `rep.final_events[0..15]` 全为 `0`（证明 `#SET == #WAIT` 严格守恒）、在途峰值 `rep.max_in_flight_events <= 15`，并执行 `assemble_ops` 与 `disassemble_u64` 逐指令无损编解码往返校验。
2. **第二级（全链路 `PVModel == FP64 参考 == Verilator RTL` 双配置 0-ULP 对拍）**：调用 `4.2 Kernel QA` 验证套件，将微核机器码送入独立 Python `PVModel` 与真实编译的 Verilator RTL（同时覆盖满血 `PHYS_K0=8` 与 KV260 折叠 `PHYS_K0=2`），与独立 FP64/INT64 黄金参考逐字节比对（要求 **0-ULP 误差**，且尾块以外的 DDR 哨兵字节 `0xA5` 零污染）。

```text
# 1. 运行 3.1 算子库白盒单测（含三分支事件守恒、全融合组合、尾块裁边与 6 类负面拦截）
/opt/homebrew/bin/python3 -m unittest sw.kernels.test_p1_kernels -v

# 2. 运行 4.2 算子 QA 双轨交叉验证（PVModel == FP64 Golden == Verilator RTL K0=8 & K0=2）
/opt/homebrew/bin/python3 -m unittest verif.kernel_qa.test_kernel_qa -v
```

---

### 2.6 常见 `TileSpec` 校验报错与静态安全门禁排障速查表

开发或联调自定义算子遇到异常阻断时，可按异常前缀（`E_KRN_*` 出自 `3.1` `validate()`，`E_CG_*` 出自 `3.2c` `verify_static_gates()`）直接查表定位修复：

**表 2-2：自定义微核开发常见 `E_KRN_*` / `E_CG_*` 报错排障指南（全量 15 类高频故障）**

| 错误码 | 报错阶段 | 精确触发条件 | 根因剖析与开发者修复操作 |
| :--- | :---: | :--- | :--- |
| **`E_KRN_UNSUPPORTED_OP`** | `3.1` 路由 | `spec.op_kind` 未在 `KERNEL_REGISTRY` 注册，或与模板类 `self.op_kind` 不一致 | 检查 `sw/kernels/registry.py` 是否已登记该 `op_kind`，确认拼写与 `TileSpec.op_kind` 完全一致。 |
| **`E_KRN_DTYPE_UNSUPPORTED`** | `3.1` 基类 | Iter-1 P1 下 `act_dtype / wgt_dtype / out_dtype` 非 `"INT8"` | Iter-1 硬件通路锁定纯 `INT8` 输入输出；`INT4 / FP16 / BF16` 须在 Iter-2A/2B 对应 SKU 能力位开启后放行。 |
| **`E_KRN_SHAPE_INVALID`** | `3.1` 基类/子类 | 分块维度 `<= 0`、`m_valid > m_tile`、`n_valid > n_tile`、`k_last_valid > k_tile`，或 `a_in_l1=True` / `b_in_l1=True` 时 `k_chunks != 1` | 确保有效尾块尺寸落在 `[1, *_tile]` 闭区间内；当左矩阵 `A` 或右矩阵 `B` 已片上常驻复用时，整条 $K$ 维已在 L1 内，不可再切多块 `k_chunks > 1`。 |
| **`E_KRN_ACC_OOB`** | `3.1` 基类 | `acc_bank_id` 非 `0/1`，或 $\lceil M_t/16 \rceil \times \lceil N_t/16 \rceil \times 1024 > 16384$ | 单个 `ACC` Bank 物理容量硬顶 `16 KB`（最多 `16` 个 `16×16` INT32 微块，如 `64×64` 或 `32×128`），调小 `M_t` 或 `N_t`。 |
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

## 第三章（专章一）：`TileSpec` 单向解耦契约与 6 条出厂合法性硬门禁（`base.py`）

### 3.1 子问题痛点与精确 I/O：谁该拥有片上内存与分块决策权？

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

### 3.3 我方选型硬账：为什么锁定“只读 `TileSpec` + 强类型 `KernelExtraConfig` + 双轨符号模板”？

基于上述对比与端侧 4T/20T 芯片物理约束，我方做出三项有明确量化收益的架构决策：

1. **全局 L1 规划权归 `3.2b`、块内五管道编排权归 `3.1`，以只读 `TileSpec` 为唯一单向契约**：  
   由 `3.2b` 站在全图视角分配 4-BG `L1Slice` 并决定跨层 Cascading（例如 2-Layer MLP 中间激活 `H[16, 64]` 直接驻留 `BG2: 0x1000`，使运行时片外激活池 **`arena_size = 0 B`**，省去 100% 中间层 DDR 读写往返）；`3.1` 只读消费 `TileSpec` 给定的地址与分块尺寸，专注把单块内的 `TMA_LD / MXU / PPU / VEC / TMA_ST` 编排到零气泡。当出现性能问题时，**DDR 带宽与 L1 容量问题找 `3.2b`，单算子 MFU 与指令气泡找 `3.1`**，权责边界一目了然。
2. **零侵入扩展冻结契约（`KernelExtraConfig.from_tile_spec`）+ 符号化 `KernelOp` 输出**：  
   不向冻结的 `sw/compiler/ir/schedule_ir.py` 塞入数十个算子特化可选字段，而是在 `sw/kernels/base.py` 将 `spec.extra` 一次性解析为不可变 `@dataclass(frozen=True)` 对象 `KernelExtraConfig`——既保持跨团队冻结 IR **0 行修改**，又在微核入口获得 100% 静态类型与值域检查。同时微核只输出符号化 `KernelOp`，交由 `3.2c` 查 `npu_isa_v1.jsonc` 编码并统一消除跨块冗余 Shadow CSR 写。
3. **“融合主干 + 独立正交向量微核”双轨并存（基于 `npu_sku_params.jsonc` 的量化周期硬账）**：  
   溯源 [`arch/configs/npu_sku_params.jsonc`](../../../arch/configs/npu_sku_params.jsonc) 中 `GEN1_4T` 物理规格（`M0×K0×N0 = 16×8×16`、`phys_k0 = 8`、`vec_lanes = 16`、`L1_LINE_BYTES = 32`、单口 `ACC` `512-bit = 64 B/cyc`），以宏块 `(M_t, K_t, N_t) = (64, 64, 64)`（微块网格 `4×8×4`，$N_{\text{out}} = 16$ 个 `16×16` 输出微块共 `4,096` 元素）后接 `Bias + ReLU + Residual` 为例代入闭式周期方程：
   - **融合路径（`gemm_int8` 内建 `PPU_STORE`）**：`MXU_GEMM(acc_en=0)` 耗时 $4 + 8 + 15 \times \max(8, 16) + 16 + 2 = \mathbf{270\text{ cycles}}$，紧随其后的 `PPU_STORE`（预载 `2×4 = 8` 行 `Bias` + `16×16 = 256` 拍流式出站 + `3` 拍流水排空 = **`267 cycles`**）在 `ACC → L1` 单遍出站中一次完成偏置、定点缩放、激活与残差加，**0 额外 L1 往返**；
   - **未融合拆分路径**：若拆成矩阵乘与 3 个独立 `16-lane` 向量微核串行执行，`bias_add_int8`（$64\text{ 行}\times 4\text{ 拍} + 2 = 258\text{ cycles}$）、`relu_int8`（$2 + 4096/16 = 258\text{ cycles}$）与 `residual_add_int8`（$2 + 4096/16 = 258\text{ cycles}$）将平白增加 **`3 × 258 = 774 cycles`** 的纯 `VEC` 执行周期（外加 3 次跨管道 `SET/WAIT_EVENT` 握手排空，合计多耗 **`~800 cycles/Tile`**）以及 **`9 × 4 KB = 36 KB`** 的冗余 `L1` 读写流量！与此同时，当计算图出现 `ReLU((H·W2 + B2) + X)`（激活在残差加之后，逆向于硬件 `PPU` 固化的 `Act → ResAdd` 电路级序）时，只需在片上 L1 级联追加一次独立的 `relu_int8`（`VEC_MAX`，`16×64` 块仅 $2 + 1024/16 = \mathbf{66\text{ cycles}}$，`64×64` 块仅 **`258 cycles`**，零 DDR 落盘），即可兼得硬件融合峰值性能与任意图拓扑的 100% 完备覆盖。

---

### 3.4 核心契约数据结构语义与 48-bit Shadow CSR 逐位打包表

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
| **`KernelOp`**<br>(`sw/kernels/base.py`) | `mnemonic, flags, dst, src0, src1, imm48, csr_id, comment` | 符号指令不可变对象 | `3.1 -> 3.2c` 唯一交付载体：普通指令填 `flags` 与三个 16-bit 操作数 `dst/src0/src1`；`CFG_SETI` 填 `csr_id` 与 48-bit `imm48` |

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

---

### 3.5 `validate(spec)` 六条出厂数学不变量与正反小算例推导

微核每次调用 `emit(spec)` 前，必须先通过以下 6 条数学不变量校验，将一切硬件越界、地址混叠或信号量溢出隐患消灭在指令发射之前：

1. **不变量 1（双 `ACC` Bank `16 KB` 物理容量硬顶）**：  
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

## 第四章（专章二）：`gemm_int8` 三分支（`k_chunks = 1 / 2 / >=3`）零气泡双缓冲流水与两级分块映射（`gemm_int8.py`）

### 4.1 子问题痛点与“L1 宏块 ↔ `16×8×16` 原子分形微块”两级映射机理

- **核心工程痛点**：
  1. **粒度失配痛点**：硬件 `MXU` 的物理原子计算粒度是 `M0×K0×N0 = 16×8×16`（单微块仅算 `8` 步内积），而实际模型层的 `(M, K, N)` 高达数百至数千。若软件直接按 `(16, 8, 16)` 发指令，一个 `(16, 64, 64)` 小块就会碎裂成 `32` 条 `MXU_GEMM` 指令并触发 `28` 次慢速后台 `ACC` 读写累加；反之，当内积维 $K$ 很大（如 $K = 2048$）时，整条 $K$ 又放不进 `256 KB L1`，必须沿 $K$ 切成 `k_chunks` 段边搬边算。
  2. **双缓冲残余信用与越界读痛点**：在无分支预测与无通用标量 CPU 的硬件循环（`LOOP_BEGIN / LOOP_END`）上实现 Ping/Pong 双缓冲时，若不区分 `k_chunks = 1`、`2` 与 `>= 3`，统一套用同一套循环模板会导致 `k_chunks = 1` 或 `2` 时产生 `LOOP(cnt <= 0)` 非法/空转指令以及**无人消费的残余 `WAR` 事件令牌**；此外，当 $K$ 不是 $K_t$ 的整数倍（`k_last_valid < K_t`）时，若让稳态 `@AGU` 循环盲目按满块 `row_bytes = K_t` 预取最后一块，会越界读取片外 DDR 未分配地址！

- **两级分块软硬协同映射与 `PPU_STORE` 位精确融合数据通路**：  
  `GemmInt8Kernel` 通过 `CSR_MXU_SHAPE` 将软件 L1 宏块 `(M_t, K_t, N_t)` 无缝桥接至硬件 `16×8×16` 微块流式状态机：
  1. **片上规范数据排布**：记微块网格数 $M_{\text{tiles}} = \lceil M_t / 16 \rceil$、$K_{\text{tiles}} = \lceil K_t / 8 \rceil$、$N_{\text{tiles}} = \lceil N_t / 16 \rceil$。
     - **左矩阵激活 `A`（驻 `BG0`）**：保持自然 2D 行主序 `[M_tiles * 16, K_tiles * 8]` INT8，L1 行步长 $\text{a\_l1\_stride} = \lceil (K_{\text{tiles}} \times 8) / 32 \rceil$ Lines；
     - **右矩阵权重 `B`（驻 `BG1`）**：由 `3.2b` 离线重排为微块分形序 `(k_t, n_t, k0=8, n0=16)` INT8（`0 <= k_t < K_tiles`, `0 <= n_t < N_tiles`）。每个 `8×16` 分形砖占 `128 B = 4` 个连续 32B Line，整个 `(K_t, N_t)` 权重块在 DDR `EXT_BASE_0` 中严格物理连续，单条 `TMA_LOAD_2D` 以 `rows = K_tiles * N_tiles, row_bytes = 128, ext_stride_b = 128, l1_stride_lines = 4` 全速长突发搬入；
     - **累加器 `ACC`（`0xC000` 或 `0xC800`）**：Tile-Major 排布，微块 `(m_t, n_t)` 位于 `acc_base + (m_t * N_tiles + n_t) * 32`，块内为 `16×16` 行主序 INT32（`32` Lines = `1,024 B`）。
  2. **单指令驱动微块流与跨 SKU 折叠透明性**：微核将 `(M_tiles, K_tiles, N_tiles)` 写入 `CSR_MXU_SHAPE` 后，**每个 K-Chunk 仅发射 1 条 `MXU_GEMM`**（首块 `acc_en=0` 清零覆写，后续块 `acc_en=1` 原地累加）。硬件 `MXU` 状态机自动遍历全部 $M_{\text{tiles}} \times K_{\text{tiles}} \times N_{\text{tiles}}$ 个 `16×8×16` 微块，同时从 `BG0` 读 `A`、从 `BG1` 读 `B`（零 Bank Group 冲突）。在 KV260 `PHYS_K0=2` 折叠网表上，硬件自动把每个 `16×8×16` 微块拆为 $8/2 = 4$ 拍时分复用完成，微核指令一字不改。
  3. **`PPU_STORE` 五级位精确算术流水（锁定 Option A）**：当全部 `k_chunks` 累加完成后，单条 `PPU_STORE` 从 `ACC` 流式读出 INT32，在 64-bit 中间位宽下依次执行：
     - **① INT64 偏置累加（防 INT32 回绕）**：$v = \text{int64}(\text{ACC}[m, n]) + (\text{bias\_en} \;?\; \text{int64}(\text{Bias}[n]) : 0)$；
     - **② 定点乘缩与精确舍入**：令 $p = v \cdot \text{uint64}(\text{scale}[n])$，右移位数 $s = \text{shift\_amt} \in [0, 47]$。当 $s > 0$ 时对幅值 $|p|$ 提取商 $q_0 = |p| \gg s$、余数 $r = |p| \bmod 2^s$ 与半位阈值 $h = 2^{s-1}$：若 `RNE (0)` 且 $(r > h \lor (r = h \land (q_0 \bmod 2 = 1)))$ 则 $q_1 = q_0 + 1$，若 `RTZ (1)` 则 $q_1 = q_0$；恢复正负号后叠加零点 $q = \pm \text{int64}(q_1) + \text{int64}(\text{zp}[n])$；
     - **③ 激活截断**：`NONE(0)` 取 $a = q$；`RELU(1)` 取 $a = \max(q, \text{int64}(\text{zp}[n]))$；`CLAMP(2)/RELU6(3)` 取 $a = \min(\max(q, \text{clamp\_min}), \text{clamp\_max})$；
     - **④ 可选残差融合**：$y_{\text{pre}} = a + (\text{res\_add\_en} \;?\; \text{int64}(\text{Res}[m, n]) : 0)$；
     - **⑤ 终态 INT8 饱和**：$\text{Out}[m, n] = \text{int8}(\min(\max(y_{\text{pre}}, -128), 127))$，写入 `BG2` 输出行（步长 $\text{out\_l1\_stride} = \lceil (N_{\text{tiles}} \times 16) / 32 \rceil$）。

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

图 4-1 中片上存储分区与硬件流式执行通路的协同细节如下：
- **4-BG 物理隔离零冲突供数**：左矩阵激活 `A` 驻留 `BG0`（行主序 `[M_tiles*16, K_tiles*8]`），右矩阵 6D 分形权重 `B` 驻留 `BG1`（共 `K_tiles*N_tiles` 个连续 `128 B` 分形微块），`MXU` 每拍同时从 `BG0` 与 `BG1` 各取 `128 B/cyc`（4 条 32B Line），物理 Bank 集合完全正交、零仲裁停顿。
- **单指令微块遍历与 `ACC` 累加**：单条 `MXU_GEMM` 按 `CSR_MXU_SHAPE` 自动流式吞吐 $M_{\text{tiles}} \times K_{\text{tiles}} \times N_{\text{tiles}}$ 个 `16×8×16` 原子微块，在 `ACC_BANK0 (0xC000)` 或 `ACC_BANK1 (0xC800)`（单 Bank 上限 `16 KB`）内以 Tile-Major 排布完成 INT32 累加。
- **`PPU_STORE` 五级算术随路出站**：单条 `PPU_STORE` 从 `ACC` 流式读出 INT32，并发从 `BG3` 读取 `INT32 Bias`、可选逐通道 `Scale/ZP` 与残差 `Res`，在 64-bit 中间位宽下一次性完成 `INT64 Bias 累加 → RNE/RTZ 定点乘缩 + ZP → Act/Clamp → +Res → INT8 饱和钳位`，结果直接落盘 `BG2` 输出/级联区。

---

### 4.2 业界矩阵微核 K 维主循环编排方案横向对比

**表 4-1：四种 K 维归约主循环流水编排方案优劣对比**

| 候选方案 | 循环与缓冲组织机制 | 稳态每块周期（`k_chunks >= 2`） | `k_chunks = 64` 时指令条数与体积 | 核心缺陷与硬件适配瓶颈 |
| :--- | :--- | :---: | :---: | :--- |
| **方案 1：单缓冲统一循环** | 不开 `pp_xor`，`LOOP(cnt = k_chunks)` 内串行 `Load → WAIT → GEMM → WAIT` | $T_{\text{tma\_ld}} + T_{\text{mxu}}$（无重叠） | ~24 条（`192 B`） | 搬运与计算完全串行，阵列一半时间空等 DMA，MFU 暴跌 `30%–45%` |
| **方案 2：编译器全展开双缓冲** | 不用硬件 `LOOP_BEGIN/END` 与 `@AGU`，在 Python 侧把 `k_chunks` 轮全部平铺展开 | $\max(T_{\text{tma\_ld}}, T_{\text{mxu}})$ | **~460 条（`3.68 KB`）** | 大 $K$ 层单 Tile 即逼近 `4 KB InstFIFO`（512 条指令硬顶），多 Tile 拼接引发严重取指停顿 |
| **方案 3：单模板带谓词统一双缓冲** | GPU SIMT 常见做法：所有 `k_chunks >= 1` 强行进同一 Prologue/Loop/Epilogue，靠谓词屏蔽首尾空拍 | $\max(T_{\text{tma\_ld}}, T_{\text{mxu}})$ | ~55 条（`440 B`） | 本芯片无通用指令级谓词执行（No-SU），`k_chunks=1` 时 Prologue 预取第 2 块会越界，且无法消掉多余的 `WAR` 令牌 |
| **方案 4（我方采纳）：`k_chunks = 1 / 2 / >=3` 三分支特化 + 硬件 `LOOP/@AGU` + K 尾块剥离** | `1` 块走无 `WAR` 直通；`2` 块走无循环 Ping/Pong 展开；`>=3` 块走 Prologue + `LOOP(k-2)` + 可选 K 尾块剥离 + Epilogue 排空 | **$\max(T_{\text{tma\_ld}}, T_{\text{mxu}})$（零气泡满重叠）** | **恒定 ~64 条（`512 B`，$O(1)$ 不随 $K$ 膨胀）** | 仅模板编写时需维护 3 条清晰分支，换来指令体积 $O(1)$、零气泡重叠与 100% 事件净零守恒 |

---

### 4.3 我方选型硬账：三分支拆分必要性、K 尾块剥离与 `@AGU` 显式清零证明

1. **为什么必须显式拆分为 `k_chunks == 1`、`k_chunks == 2`、`k_chunks >= 3` 三分支？**
   - **`k_chunks == 1`（单块直通）**：整条 $K$ 一次搬入 Ping 缓冲区即可算完，根本不存在“后续块覆写 Ping 缓冲区”的 WAR 关系。直通分支只用 `EVT[0] (RAW)`，**0 次 `EVT[1] (WAR)`、0 条 `@AGU/LOOP` 指令**，指令最精简（仅 ~22–28 条）。
   - **`k_chunks == 2`（双块无循环展开）**：Chunk 0 搬入 Ping、Chunk 1 搬入 Pong，两块物理地址本身完全隔离（`a_ping` vs `a_pong`），`TMA_LD` 连续发完两块搬运即可，**同样完全不需要 `EVT[1] (WAR)` 握手与 `@AGU/LOOP` 初始化开销**！`MXU` 依次消费两枚 `EVT[0]` 完成 `C0 (acc_en=0)` 与 `C1 (acc_en=1)`，流水重叠度 100% 且零控制开销。
   - **`k_chunks >= 3`（三段式硬件循环流水）**：从 Chunk 2 开始，`TMA_LD` 必须覆写 Chunk 0 用过的 Ping 缓冲区，此时才真正产生 `MXU → TMA_LD` 的 WAR 反依赖！通过 **Prologue**（搬 `C0→Ping`、`C1→Pong`，启动 `MXU C0` 并在完成时发第 1 枚 `WAR`）$\to$ **Steady `LOOP`**（每轮先消费 1 枚 `WAR` 搬新块入 `@AGU_ld`，同时 `MXU` 算上一块 `@AGU_mxu` 并补发 1 枚新 `WAR`）$\to$ **Epilogue**（先用 `WAIT_EVENT(TMA_LD, e_war)` **排空末轮 `MXU` 留下的最后 1 枚残余 `WAR` 令牌**，再消费最后 1 枚 `RAW` 算末块），确保任意 $K$ 深度下退场时 `EVT[0]` 与 `EVT[1]` 双双归零！
2. **为什么当 `k_last_valid < K_t`（存在非对齐 K 尾块）时必须剥离末块加载？**  
   在稳态 `LOOP` 内部，`CSR_TMA_LD_SHAPE` 固定按满块宽度 `row_bytes = K_t` 搬运激活 `A`。若最后一块有效宽度 `k_last_valid < K_t` 仍留在循环内执行，`TMA_LD` 会多读每行末尾 `K_t - k_last_valid` 个未定义外部字节（在页边界处可能触发 AXI 总线异常）。因此我方令：
   $$\text{steady\_cnt} = \begin{cases} k_{\text{chunks}} - 3, & \text{if } k_{\text{last\_valid}} < K_t \\ k_{\text{chunks}} - 2, & \text{if } k_{\text{last\_valid}} = K_t \end{cases}$$
   当 `steady_cnt == 0`（即 `k_chunks == 3` 且含 K 尾块）时**自动跳过 `@AGU` 初始化与 `LOOP_BEGIN/END`**，直接在 Prologue 后接 1 步精确 `row_bytes = k_last_valid` 的字面量尾块加载（配 `zero_pad_en = 1, pad_val = act_zp` 自动填零），且 **Epilogue 的末块 `MXU_GEMM` 始终使用确定性字面量地址 `last_a / last_b`（按 `(k_chunks - 1) % 2` 奇偶奇相直接求得）**，彻底免疫循环次数变化带来的 `@AGU` 退出相位漂移！
3. **两项微架构级防踩坑细节**：
   - **L1 乒乓 `@AGU` 槽显式写 `AGU_STEP(..., step=0)`**：硬件 `AGU_INIT` 仅重置基址与 `pp_xor`，不保证自动清零前一个 Tile 残留在同一槽位上的 `step_reg[lvl]`；因此微核在初始化 4 个 L1 乒乓槽（`s_ald, s_amx, s_bld, s_bmx`）后显式发射 4 条 `AGU_STEP(slot, lvl, 0)`，确保 `LOOP_END` 仅触发纯异或翻转而不叠加陈旧线性步长。
   - **辅助张量加载与末块 `MXU` 异步重叠（专用 `EVT[4] tma_to_ppu`）**：`Bias`、逐通道 `Scale/ZP` 与 `Residual` 的搬运安排在 Epilogue 的 `Drain WAR` 之后发射，在 `TMA_LD` 车道上与 `MXU` 车道的最后一块矩阵乘并行执行，并用独立事件槽 `EVT[4]` 与 `EVT[2]` 在 `PPU` 入口汇合（`WAIT_EVENT(PPU, (1<<2) | (1<<4))`）。

---

### 4.4 五管道双缓冲并发时序、`@AGU` 相位表与 `k_chunks = 3` 逐阶段 `EVT` 追踪证明

```mermaid
sequenceDiagram
    participant LD as "Pipe 0: TMA_LD"
    participant MXU as "Pipe 2: MXU"
    participant PPU as "Pipe 3: PPU"
    participant ST as "Pipe 1: TMA_ST"

    Note over LD,MXU: "Prologue (预取 C0->Ping, C1->Pong; 启动 C0 计算)"
    LD->>LD: "Load A0, B0 -> Ping"
    LD-->>MXU: "SET EVT[0] (+1 RAW, 计=1)"
    LD->>LD: "Load A1, B1 -> Pong"
    LD-->>MXU: "SET EVT[0] (+1 RAW, 计=2)"
    MXU->>MXU: "WAIT EVT[0] (-1, 计=1) + MXU_GEMM C0 (Ping, acc_en=0)"
    MXU-->>LD: "SET EVT[1] (+1 WAR, 计=1)"

    Note over LD,MXU: "Steady LOOP (cnt = k_chunks - 2, @AGU 自动翻转 Ping/Pong)"
    loop "i = 2 .. k_chunks - 1"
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

**表 4-2：`k_chunks >= 3` 稳态双缓冲 6 槽 `@AGU0..5`（别名 `0xEF00..0xEF05`）配置与乒乓相位对齐表**

| `@AGU` 槽位与角色 | 模式 `mode` | 初始值 `init` | `pp_xor` 掩码 | `AGU_STEP[lvl]` | 第 1 轮稳态（`i=2`）实际寻址 | `LOOP_END` 翻转后（`i=3`）实际寻址 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **`slot 0` (`s_ald`, `0xEF00`)** | `1 (L1)` | `a_ping` | `a.pp_xor` | `0`（显式清零） | **`a_ping`**（覆写已算完的 `C0` 槽装 `C2`） | **`a_pong`**（覆写已算完的 `C1` 槽装 `C3`） |
| **`slot 1` (`s_amx`, `0xEF01`)** | `1 (L1)` | **`a_pong`** | `a.pp_xor` | `0`（显式清零） | **`a_pong`**（读取已就绪的 `C1` 计算） | **`a_ping`**（读取刚搬完的 `C2` 计算） |
| **`slot 2` (`s_bld`, `0xEF02`)** | `1 (L1)` | `b_ping` | `b.pp_xor` | `0`（显式清零） | **`b_ping`**（装入分形权重块 `C2`） | **`b_pong`**（装入分形权重块 `C3`） |
| **`slot 3` (`s_bmx`, `0xEF03`)** | `1 (L1)` | **`b_pong`** | `b.pp_xor` | `0`（显式清零） | **`b_pong`**（读取分形权重块 `C1`） | **`a/b` 同步切回 `b_ping`（读 `C2`）** |
| **`slot 4` (`s_ea`, `0xEF04`)** | `0 (EXT)` | `off_a + 2 * step_a` | `0` | `+k_step_ext_a_b` | `off_a + 2 * K_t`（Chunk 2 激活偏移） | `off_a + 3 * K_t`（Chunk 3 激活偏移） |
| **`slot 5` (`s_eb`, `0xEF05`)** | `0 (EXT)` | `off_b + 2 * step_b` | `0` | `+k_step_ext_b_b` | `off_b + 2 * step_b`（Chunk 2 权重偏移） | `off_b + 3 * step_b`（Chunk 3 权重偏移） |

下面给出 `GemmInt8Kernel.emit` 中三分支分派与 K 尾块剥离的 15 行核心控制流伪代码：

```python
if spec.k_chunks == 1:
    emit_load_ab(a_ping, b_ping, off_a0, off_b0, cfg.k_last_valid)
    emit_raw_sync_and_mxu(a_ping, b_ping, acc_en=0)
elif spec.k_chunks == 2:
    emit_load_ab(a_ping, b_ping, off_a0, off_b0, spec.k_tile)      # C0 -> Ping + SET RAW
    emit_load_ab(a_pong, b_pong, off_a1, off_b1, cfg.k_last_valid) # C1 -> Pong + SET RAW
    emit_mxu_pair_consume_raw(a_ping, b_ping, a_pong, b_pong)      # C0(acc=0) -> C1(acc=1)
else:  # spec.k_chunks >= 3
    has_k_tail = cfg.k_last_valid < spec.k_tile
    steady_cnt = (spec.k_chunks - 3) if has_k_tail else (spec.k_chunks - 2)
    emit_prologue_and_optional_steady_loop(steady_cnt)             # C0/C1 预取 + LOOP(@AGU)
    if has_k_tail:
        emit_peeled_k_tail_chunk(last_idx=spec.k_chunks - 1, k_bytes=cfg.k_last_valid)
    emit_epilogue_drain_war_and_final_mxu(last_a, last_b)          # WAIT WAR + 末块 MXU
emit_aux_loads_ppu_store_and_optional_ddr_store()                  # Aux + PPU + TMA_ST
```

为严格证明事件净零守恒，下表对 **`k_chunks = 3`（无 K 尾块，含 Bias 加载与 DDR 写出）** 逐阶段追踪全部 5 个块内 `EVT` 4-bit 硬件计数器的精确数值演变：

**表 4-3：`gemm_int8`（`k_chunks = 3`）逐阶段 `EVT[0..4]` 4-bit 计数器动态追踪与退场全 `0` 证明表**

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

---

## 第五章（专章三）：独立向量微核（`bias_add_int8 / relu_int8 / residual_add_int8`）、行广播与非 16 对齐尾块保护（`vec_p1.py`）

### 5.1 子问题痛点与精确 I/O：三大微架构与语义边界陷阱

- **核心工程痛点**：
  1. **一维偏置广播方向陷阱（`row_bcast_en` 语义易混点）**：神经网络全连接层的 1D 偏置 `Bias[N]` 需要按**列对齐、跨 $M$ 行**重复叠加到 `X[M, N]`（即 `[1, N] → [M, N]`）；然而硬件 `CSR_VEC_SHAPE` 中的 `row_bcast_en = 1` 位在 ISA 规范中定义为**“每行从 `SRC1` 取 1 个标量广播至整行 $N$ 列”**（即 `[M, 1] → [M, N]`，专为 `RMSNorm / Softmax` 逐行乘缩放因子设计）！一旦误开 `row_bcast_en = 1` 算 1D Bias，硬件会把 `Bias[m]` 错误加到第 $m$ 行的所有列上，酿成隐蔽的数值灾难。
  2. **非对称量化 ReLU 负零点截断陷阱**：在开启非对称激活量化（`act_symmetric=False, out_zp != 0`）的模型中，浮点 `0.0` 映射到的整数零点 `relu_zp` 可能为负数或正数（如 `relu_zp = -12`），此时量化域 ReLU 绝不是跟 `0` 取最大值，而是 $\max(X[m, n], \text{relu\_zp})$；同时在占多数的对称量化（`relu_zp == 0`）下又不应浪费额外的标量装载指令。
  3. **非 `16/8` 对齐尾块踩脏相邻 DDR 陷阱**：真实业务输入的 Batch 维或序列长 $M$（如 `M = 1, 7, 13`）及通道维 $N$（如 `N = 19, 25, 33`）经常不是 `16` 或 `32 B` Line 的整数倍。片上 L1 运算按 `32 B` Line 步长对齐读写，若写回片外 DDR 时也按对齐后的宽度写出，就会直接覆写踩烂输出张量后面紧邻的其他业务内存或下一行起始列！
- **子问题精确 I/O**：
  - **输入**：`op_kind ∈ {"bias_add_int8", "relu_int8", "residual_add_int8"}` 的只读 `TileSpec`（携带 `m_valid, n_valid, relu_zp` 及专用事件槽 `tma_to_vec=5, vec_to_st=13`）。
  - **输出**：零额外 L1 拷贝、精确按 `m_valid × n_valid` 字节裁边的符号指令列表 `List[KernelOp]`。

---

### 5.2 业界端侧 NPU 一维广播与非对齐尾块处理方案对比

**表 5-1：业界端侧 NPU 处理 `[1, N] → [M, N]` 广播与非对齐尾块的三种技术流派对比**

| 技术维度 | 流派 A：Host CPU 预补齐 + 满块写回后裁剪 | 流派 B：片上 `DMA/COPY` 物理复制展开（`[1, N] → [M, N]`） | 流派 C（我方采纳）：硬件零开销 `LOOP + @AGU` 固定源复用 + `TMA` 2D 字节级 `WSTRB` 原地裁边 |
| :--- | :--- | :--- | :--- |
| **1D Bias 广播实现** | Host 侧事先把 `[1, N]` 复制成 `[M, N]` 大张量再传 DDR | 先发 `M` 次 `TMA_COPY_L1` 在 L1 拼出 `[M, N]` 临时块，再发单条多行 `VEC_ADD` | `Bias` 仅占 `1` 行 L1（`row_stride` Lines）；`m_valid > 1` 时用 0 气泡 `LOOP` + 2 个 `@AGU` 逐行步进 `X/Out`，固定 `src1 = l1_bias` |
| **非对齐尾块防踩脏** | Host 分配超大 Padding DDR 缓冲，NPU 算完后 CPU 再 `memcpy` 抠出有效区 | 在 L1 额外做掩码清零，仍要求外部 DDR 行步长按 32B/64B 强制对齐 | 片上保持 `32 B` Line 自然对齐满速运算；出入站由 `TMA_LOAD_2D / TMA_STORE_2D` 按 `(m_valid, n_valid)` 驱动 AXI `WSTRB` 字节掩码精确落盘 |
| **L1 / DDR 额外开销** | **极高**（破坏零拷贝，每次推理多 `2×` CPU `memcpy`） | **高**（偏置 L1 占用膨胀 $M$ 倍，且多耗 $M$ 次 L1 拷贝周期） | **`0 B` 额外 L1 膨胀，`0` 次 Host CPU 内存拷贝，任意字节步长 DDR 原生零拷贝直通** |

---

### 5.3 我方选型硬账与三大独立向量微核精确实现机理

三个向量微核统一按 `row_stride = ceil_div(cfg.n_valid, 32)` 计算每行占用的 `32 B` L1 行数（即每行在 L1 内起始地址恒对齐 `32 B` Line 边界），并共享“按需条件搬入（`not *_in_l1` 时才发 `TMA_LOAD_2D` 与 `EVT[5]`）+ 按需条件写出（`out_to_ddr` 时才发 `EVT[13]` 与 `TMA_STORE_2D`）”的级联友好外壳：

1. **`BiasAddInt8Kernel`（`bias_add_int8`：两分支零拷贝 `[1, N] → [M, N]` 行广播）**：
   - 将 `CSR_VEC_SHAPE` 设为单行配置：`rows = 1, vec_len = cfg.n_valid, row_stride_lines = row_stride, row_bcast_en = 0`；
   - **当 `cfg.m_valid == 1`（如单样本 MLP 或 LLM Decode）**：跳过全部 `@AGU` 与 `LOOP` 指令，直接发射 **1 条** `VEC_ADD(dst=out_base, src0=a_base, src1=bias_base, dtype=INT8, src1_scalar=0, sat_en=1)`，零循环管理开销；
   - **当 `cfg.m_valid > 1`**：启用 `spec.agu_slots[0..1]`（记为 `s_x, s_y`），以 `AGU_INIT` 分别绑定 `a_base` 与 `out_base`，`AGU_STEP` 均设为 `+row_stride` Lines；随后发射单指令循环体 `LOOP_BEGIN(lvl, cnt=m_valid, end_pc_off=2)` $\to$ `VEC_ADD(dst=0xEF00+s_y, src0=0xEF00+s_x, src1=bias_base, sat_en=1)` $\to$ `LOOP_END(lvl, mask=(1<<s_x)|(1<<s_y))`。每轮 `LOOP_END` 在前端 0 气泡回跳并同步将 `X` 与 `Out` 指针推进下一行，而 `src1` 始终钉死在唯一的 1D `bias_base` 上，L1 偏置内存占用恒为 1 行！
2. **`ReluInt8Kernel`（`relu_int8`：`S0` 硬连线零寄存器复用与非对称 `S4` 阈值动态切换）**：
   - **对称快速路径（`cfg.relu_zp == 0`）**：直接引用标量寄存器堆首槽只读硬连线零寄存器 **`S0 = SCALAR_BASE = 0xF000`**，**0 条标量初始化指令**；
   - **非对称通用路径（`cfg.relu_zp != 0`，取值 `[-128, 127]`）**：发射 1 条 `MOVI(dst=0xF004 [S4], imm32=cfg.relu_zp & 0xFFFF_FFFF, is_fp16_low=0)` 将有符号零点装载入 `S4`；
   - 随后配置 `CSR_VEC_SHAPE(rows=cfg.m_valid, vec_len=cfg.n_valid, row_stride_lines=row_stride, row_bcast_en=0)`，仅靠 **1 条多行向量指令** `VEC_MAX(dst=out_base, src0=a_base, src1=sreg_zp, dtype=INT8, src1_scalar=1)` 由 VPU 硬件引擎一次遍历全部 `m_valid` 行。
3. **`ResidualAddInt8Kernel`（`residual_add_int8`：双张量 INT16 中间饱和加法）**：
   - 按需加载 `A` 与 `Res`（若两者任一发生片外搬运则汇合发射 1 次 `SET_EVENT(TMA_LD, 1<<5)` 与 `WAIT_EVENT(VEC, 1<<5)`；若双双驻留 L1 则零同步等待直通）；
   - 配置多行 `CSR_VEC_SHAPE(rows=cfg.m_valid, vec_len=cfg.n_valid, row_stride_lines=row_stride)` 后，单条 `VEC_ADD(dst=out_base, src0=a_base, src1=res_base, dtype=INT8, src1_scalar=0, sat_en=1)` 在硬件内部先升位至有符号 INT16 相加再饱和钳位回 `[-128, 127]`，彻底杜绝 `+100 + +50` 回绕成负数的溢出事故。

---

### 5.4 全算子非 `16/8` 对齐尾块裁边协议与 AXI4 `WSTRB` 防踩脏闭环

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

**图 5-1：非 `16/8` 对齐尾块入站补零、片上对齐运算与出站 `WSTRB` 字节级裁边流程**

图 5-1 以非对齐矩阵乘输入 `A[M=13, K=67]`、输出 `Out[M=13, N=25]` 为例，展示三段式边界保护闭环：
- **入站精确截断与 `act_zp` 填充**：`TMA_LOAD_2D` 配置 `rows = m_valid (13)`、末块 `row_bytes = k_last_valid`，开启 `zero_pad_en = 1, pad_val = act_zp`，仅从紧凑行主序 DDR（`ext_stride_b = 67 B`）读取真实存在的有效字节，绝不越界读未分配页。
- **片上对齐满速吞吐与内积零污染**：片上 `L1` 维持对齐宏块 `[16, 72]` 以匹配 `16×8×16` 脉动阵列；由于 `3.2b` 离线打包分形权重 `B` 时已将 $k \ge 67$ 的填充列置 `0`（对称权重 $w=0$），片上补齐区的无效乘积恒为 $a_{\text{pad}} \times 0 = 0$，累加器数值 `0` 偏差。
- **出站字节级 `WSTRB` 裁边**：`TMA_STORE_2D` 配置 `rows = m_valid (13), row_bytes = n_valid (25), ext_stride_b = 25`，驱动 AXI4 写通道 `WSTRB` 字节掩码仅向外部 DDR 精确落盘 $13 \times 25 = 325\text{ B}$，第 `326` 字节起的 `0xA5` 哨兵区完好无损。

**表 5-2：全场景非对齐尾块与极值边界软硬件联合防护矩阵**

| 边界挑战场景 | 典型测试维度 `(M, K, N)` | `3.1` 微核指令参数配置 | 硬件微架构联动机制与防越界数学保证 |
| :--- | :--- | :--- | :--- |
| **`M` 维非 16 对齐** | `(1, 64, 64)`、`(7, 32, 32)`、`(13, 64, 48)` | `CSR_TMA_LD_SHAPE.rows = m_valid`；`CSR_TMA_ST_SHAPE.rows = m_valid` | `TMA_LD` 仅发起 `m_valid` 行 AXI 读请求；`MXU/PPU` 虽在片上算满 16 行，但 `TMA_ST` 写完第 `m_valid - 1` 行即停，绝不触碰 DDR 后续行。 |
| **`K` 维非 8 或非 `K_t` 对齐** | `(16, 5, 16)`、`(13, 67, 25)`、`(17, 131, 33)` | 末个 K-Chunk 剥离出稳态循环，单独设 `row_bytes = k_last_valid` 且 `zero_pad_en = 1, pad_val = act_zp` | `TMA_LD` 每行仅从 DDR 读 `k_last_valid` 字节，将 L1 行内剩余列填为 `act_zp`；同时 `3.2b` 离线打包分形权重 `B` 时已将 $k \ge K$ 填 `0`（对称权重 $w=0$），多余列乘积恒为 $a_{\text{pad}} \times 0 = 0$，累加值 0 偏差！ |
| **`N` 维非 16 / 非 32B 对齐** | `(16, 64, 1)`、`(13, 32, 25)`、`(7, 16, 33)` | `CSR_TMA_ST_SHAPE.row_bytes = n_valid`，`CSR_TMA_ST_STRIDE.ext_stride_b = N` | `TMA_ST` 在每行最后一个 AXI Beat 自动将超出 `n_valid` 的字节通道 `WSTRB` 置 `0`，支持任意非对齐 `ext_stride_b` 紧凑落盘，相邻通道 0 踩脏。 |
| **INT8 乘加与偏置极值风暴** | $A=-128, B=-128$，$K=2048$，$\text{Bias}=\pm 2^{30}$ | `PPU_STORE` 锁定 INT64 偏置与乘法位宽；独立 `VEC_ADD` 强制置 `sat_en = 1` | 单点最大累加值 $(-128)(-128)\times 2048 = +3.35\times 10^7 \ll 2^{31}-1$（INT32 `ACC` 零溢出）；`PPU` 64-bit 中间运算杜绝 `+Bias` 溢出，终态严格钳位至 `[-128, 127]`。 |

---

## 第六章（专章四）：端到端具象走查、验收矩阵与 Iter-2A/2B 演进蓝图

### 6.1 端到端具象走查：从输入 `TileSpec` 内存实例到输出 `List[KernelOp]` 逐条指令实例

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
- **`MXU` 与 `PPU` 闭式拍数代入**：实例一微块网格 `(m_t, k_t, n_t) = (1, 8, 4)`（$N_{\text{out}} = 4$，`acc_en = 0`），代入满血流水闭式公式 $D_{\text{MXU}} = 4 + 8 F_K + (4 - 1)\times\max(8 F_K, 16) + 16 + 2$：在 `GEN1_4T`（`phys_k0=8`, $F_K=1$）下为 $4 + 8 + 3\times 16 + 18 = \mathbf{78\text{ cycles}}$；在 `KV260_ITER1_K2`（`phys_k0=2`, $F_K=4$）下为 $4 + 32 + 3\times 32 + 18 = \mathbf{150\text{ cycles}}$。`op[21]` `PPU_STORE` 耗时 $2\times 4\text{ (Bias 预载)} + 4\times 16\text{ (流式出站)} + 3 = \mathbf{75\text{ cycles}}$（满血 3 级流水目标；Iter-1 串行 RTL 标定态为逐行 4 拍）。
- **片上数据常驻复用（Stationary Reuse & Cascading）兑现**：① `tiles[0]` 因 `out_to_ddr = False` 省略 `TMA_STORE_2D`，输出 `H[16, 64] = 1,024 B` 原地常驻 `BG2: 0x1000`，下一层 `tiles[1]` 设 `a_in_l1 = True` 直接跳过 `TMA_LOAD_2D(A)` 从 `0x1000` 直读，一进一出省去 **`2,048 B`** DDR 流量；② 同理，当大层沿列维 $N$ 切为多个宏块（`n_chunks > 1, k_chunks = 1`）时，首块加载 `A[M_t, K]` 入 `BG0` 后，后续 `n_chunk = 1 .. n_chunks-1` 均由 `3.2b` 置 `a_in_l1 = True`，本模板自动免除左矩阵 `A` 的重复 DDR 搬运，仅流式更换 `BG1` 中的权重列块 `B`。

#### （3）实例二地标对照：非对齐三块双缓冲（`M=13, K=192, N=48` → 宏块 `(16, 64, 48)`，`k_chunks = 3`）

当输入维度变为非对齐且需跨 3 个 K-Chunk 累加（`m_valid=13, n_valid=48, k_last_valid=64`，`a.pp_xor=0x0020`, `b.pp_xor=0x0080`, `out_to_ddr=True`）时，`GemmInt8Kernel.emit` 共生成 **`64` 条 `KernelOp`**（通过 `verify_static_gates` 测得 `max_loop_depth=1`、`max_in_flight_events={0..4: 1}`、终态 `final_events` 16 槽全 `0`），其区别于单块直通的四大关键地标指令如下：

- **`op[05..16]`（6 槽 `@AGU0..5` 初始化与清零）**：`AGU_INIT` 将 `slot 0/1` 设为 `0x0000 / 0x0020 (xor=0x0020)`、`slot 2/3` 设为 `0x0800 / 0x0880 (xor=0x0080)`、`slot 4/5` 设为 Chunk 2 外部字节偏移 `0x0080 (128B)` 与 `0x1800 (6144B)`，紧接 4 条 `AGU_STEP(slot=0..3, lvl=0, step=0)` 与 2 条外部步进 `AGU_STEP(slot=4, step=64B)`、`AGU_STEP(slot=5, step=3072B)`；
- **`op[34..46]`（11 条循环体的零气泡硬件循环）**：`op[34] LOOP_BEGIN(lvl=0, dst=1, src0=12)`（`end_pc_off = 11 + 1 = 12`）包裹稳态迭代——`op[38] TMA_LOAD_2D(dst=0xEF00[@AGU0], src0=0xEF04[@AGU4])` 与 `op[44] MXU_GEMM(dst=0xC000, src0=0xEF01[@AGU1], src1=0xEF03[@AGU3], acc_en=1)` 并行重叠，末尾 `op[46] LOOP_END(lvl=0, dst=0x003F)` 单拍同步更新全部 6 个 `@AGU` 槽；
- **`op[47..49]`（Epilogue 排空残余 WAR 与确定性末块累加）**：`op[47] WAIT_EVENT(dst_pipe=0, dst=0x0002)` 精准消费掉 `EVT[1]` 残余的最后 1 枚 WAR 信用，`op[49] MXU_GEMM(dst=0xC000, src0=0x0000, src1=0x0800, acc_en=1)` 以确定性字面量读回 Ping 槽完成 Chunk 2 终局累加；
- **`op[61..63]`（非 16 对齐尾块 `M=13` 精确 `WSTRB` 写回）**：`op[61] CFG_SETI(CSR_TMA_ST_SHAPE, imm48=0x000D_0030_0000)` 严格下发 `rows = 13 (0x000D), row_bytes = 48 (0x0030)`，驱动 `TMA_STORE_2D` 仅向 DDR 写出 `13 × 48 = 624 B` 有效负载。

---

### 6.2 单元测试、负面注入与 `4.2 Kernel QA` 实测验收矩阵

本模块白盒单测（[`sw/kernels/test_p1_kernels.py`](../test_p1_kernels.py)，14 项测试方法，`0.02s` 全绿）与独立盲测团队 `4.2 Kernel QA`（[`verif/kernel_qa/test_kernel_qa.py`](../../../verif/kernel_qa/test_kernel_qa.py)，含 56 组真实 Verilator RTL `PHYS_K0=8` 与 `PHYS_K0=2` 回归）构成完整双重验证闭环：

**表 6-3：`3.1` 算子微内核白盒单测、负面注入与跨平台 RTL 验收计分卡**

| 用例编号 | 验证层级与测项名称 | 覆盖配置与压力边界（统一 `(M, K, N)` 记法） | 硬性准出断言与当前实测状态 |
| :--- | :--- | :--- | :--- |
| **`UT-KRN-01`** | `gemm_int8` 三分支事件守恒与双射 | `k_chunks ∈ {1, 2, 3, 4, 8}`，宏块 `(16, 64, 16)` | `verify_static_gates` `passed=True`、`final_events` 全 `0`、`max_in_flight <= 2`、64b 编解码往返无损（**PASS**） |
| **`UT-KRN-02`** | `gemm_int8` 48 种融合正交组合 | `bias ∈ {F,T}` × `act ∈ {NONE,RELU,CLAMP}` × `res ∈ {F,T}` × `gran ∈ {0,1}` × `round ∈ {RNE,RTZ}` | 全部 48 种 CSR 位域组合静态门禁与 L1/ACC 边界校验 100% 通过（**PASS**） |
| **`UT-KRN-03`** | `gemm_int8` 非对齐尾块与 K 剥离 | 有效 `(M, K, N) ∈ {(1,1,1), (7,5,13), (13,67,25), (17,131,33)}`（覆盖 `k_chunks=3, steady_cnt=0`） | 末块 K 精确剥离，`TMA` 读写形状严格截断至 `(m_valid, k_last_valid, n_valid)`，事件全 `0`（**PASS**） |
| **`UT-KRN-04`** | `gemm_int8` L1 Cascading 驻留 | `a_in_l1=True, out_to_ddr=False, k_chunks=1` | 断言 `TMA_STORE_2D` 条数 `== 0`、`TMA_LOAD_2D` 条数 `== 1`（仅搬权重 `B`），无悬空事件（**PASS**） |
| **`UT-KRN-05`** | `bias_add_int8` 单行直通与多行广播 | `(M=1, N=16)` 免循环分支；`(M=13, N=25)` `LOOP + 2×@AGU` 逐行步进分支 | `M=1` 断言 `LOOP_BEGIN == 0`；`M=13` 断言 `LOOP_BEGIN == 1` 且固定 `src1=l1_bias` 静态门禁全绿（**PASS**） |
| **`UT-KRN-06`** | `relu_int8` 对称 `S0` 与非对称 `S4` | `(M=13, N=33)`，`relu_zp = 0` vs `relu_zp = -12` | `zp=0` 断言 `MOVI == 0`（复用 `0xF000`）；`zp=-12` 断言 `MOVI == 1`（写 `0xF004`）（**PASS**） |
| **`UT-KRN-07`** | `residual_add_int8` 非对齐饱和加 | `(M=7, N=19)` 双输入 `EXT_BASE_4 + EXT_BASE_1 → EXT_BASE_5` | `VEC_ADD(sat_en=1)` 静态门禁、事件守恒与反汇编往返通过（**PASS**） |
| **`UT-KRN-NEG-01..06`** | 6 大类负面非法 `TileSpec` 注入 | `ACC` 32KB 超限、`pp_xor` 混叠、事件槽重复/越界、`@AGU` 槽不足/重复、`res_add_en` 失配、缺 `zp` 缓冲 | 100% 精确抛出对应错误码 `E_KRN_ACC_OOB` / `L1_OOB_OR_OVERLAP` / `EVENT_INVALID` / `AGU_INVALID` / `CSR_RANGE_ERR` / `BUF_MISSING`（**PASS**） |
| **`QA-KRN-RTL`** | `4.2` 双配置 Verilator RTL 盲测 | 4 大算子 × 极值饱和/尾块/Per-Channel/非对称 ZP（共 **56 组真实 RTL 仿真**） | **`PVModel == Independent FP64 == Verilator(PHYS_K0=8) == Verilator(PHYS_K0=2)` 0-ULP 逐字节一致**，尾块外 `0xA5` 哨兵 0 污染（**PASS**） |

---

### 6.3 Iter-2A / Iter-2B / Iter-3B 算子微核演进蓝图

得益于 `TileSpec` 单向契约与 `MicroKernelTemplate` 基类的正交解耦，后续视觉大模型与 3B–10B LLM 新算子无需改动现有契约框架，仅需按第二章标准流程扩展新模板类并注册至 `KERNEL_REGISTRY`：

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

**表 6-4：`3.1` 算子微内核库后续迭代演进路线与核心微架构机制表**

| 目标迭代 | 新增微核 `op_kind` | 启用新 ISA 原语 | 核心块内流水设计与硬件性能抓手 |
| :---: | :--- | :--- | :--- |
| **`Iter-2A`**<br>（视觉 YOLOv8s） | `conv2d_im2col`<br>`dwconv_vec`<br>`resize_bilinear` | `TMA_LOAD_IM2COL`<br>`VEC_FMA`<br>`TMA_RESIZE` | • **标准卷积 `Im2Col`**：由 `TMA_LOAD_IM2COL(out_layout=0)` 在 DMA 入站通路随路完成滑窗展开与非对称 `pad_val = act_zp` 填充，主循环 **100% 复用 `gemm_int8` 三分支双缓冲骨架**<br>• **深度可分离卷积 `DWConv`**：规避 `MXU` 仅 `1/16` 通道利用率陷阱，切换 `out_layout=1 (Flat)` + `VEC_FMA` 逐通道乘加<br>• **双线性插值 `Resize`**：挂入 `TMA_LD` 管道按全局坐标分块无接缝缩放，与前层 `TMA_ST` 全双工重叠 |
| **`Iter-2B`**<br>（LLM 权重压缩） | `linear_w4a8_prefill` | `MXU_GEMM (W4A8)`<br>`CSR_WGT_DEQUANT` | • **`W4A8` 随路分组反量化**：`validate()` 强校验 `k_tile % 2 == 0`，将每组（`group_size = 64 / 128`）的 Scale/ZP 随 4-bit 分形权重同步双缓冲预取入 `l1_bufs["scale"]`，由 `MXU` 入口 `IBUF_B` 硬件实时解包为 INT8 喂满 2,048 MAC/cyc |
| **`Iter-2B`**<br>（LLM 单字解码） | `linear_w4a8_gemv_decode` | `CSR_MXU_SHAPE`<br>(`gemv_fold = 1`) | • **`M=1` `gemv_fold` 脉动折叠**：Decode 阶段 `m_tile == 1` 时若按常规 GEMM 运行会浪费 `15/16` 阵列算力；开启 `gemv_fold_en = True` 后，单行激活向量常驻 L1 免双缓冲，权重分块 Ping/Pong 流式灌入，硬件将 `16×8×16` 阵列沿行向折叠对同一激活向量并行归约，目标 DDR 权重带宽利用率 **$\ge 80\%$** |
| **`Iter-2B`**<br>（LLM 在线注意力与归一化） | `flash_attn_online_softmax`<br>`rmsnorm` / `rope` / `swiglu` | `ACC_RESCALE`<br>`VEC_REDUCE`<br>`VEC_SFU / QUANT`<br>`VEC_PERM` | • **`FlashAttention-2` 双 Bank `ACC` 零落盘流水**（见上图）：`ACC_BANK0 (0xC000)` 算分块注意力得分 $S_j = Q K_j^T$，`ACC_BANK1 (0xC800)` 常驻累加未归一化输出 $\tilde{O}$；**首块 `j == 0` 强制跳过 `ACC_RESCALE` 直接以 `acc_en=0` 初始化 `ACC_BANK1`（根除未初始化 SRAM `0 * NaN` 污染）**，`j > 0` 用 `ACC_RESCALE` 按行因子 $\alpha = \exp(m_{\text{old}} - m_{\text{new}})$ 原地修正 `ACC_BANK1` 后累加 $P_j V_j$，末轮经 `PPU_STORE` 落 L1 后用 `VEC_MUL(row_bcast_en=1)` 乘 $1/l$ 归一化，**$O(S^2)$ 注意力矩阵全程 0 字节落 DDR** |
| **`Iter-3B`**<br>（Gen-2 20T 四核集群） | `l2_allreduce_tp4` | `BARRIER`<br>`L2_WIN (0xD000+)` | • **四核张量并行（TP4）片上归约**：4 核各自算完 `1/4` 列切分或局部 `K` 归约后，写入共享 `2–4 MB Shared L2` 窗口（`0xD000..0xDFFF`），经硬件 `BARRIER` 确认全核 AXI `BRESP` 落盘后由 `VEC_ADD` 完成跨核无 DDR 汇总 |
