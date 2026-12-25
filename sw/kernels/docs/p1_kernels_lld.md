# P1 算子微核库详细设计说明书 (`p1_kernels_lld.md`)

**文档状态**：Wave 3 L3 详设 v2（对齐 Wave 2 L1 `v4.1`、`SW-ECO-01..03` 及冻结 `op_contract.py`） | **责任席位**：`3.1 NPU 算子库工程师` | **关联真源**：[software_design_master.md](../../../docs/software_design_master.md)、[3.2_compiler_overview_lld.md](../../compiler/docs/3.2_compiler_overview_lld.md)、[npu_isa_v1.md](../../../arch/specs/npu_isa_v1.md)、[p1_mas_pinlist.md](../../../rtl/docs/p1_mas_pinlist.md)

**表 0-1：模块契约速查卡**

| 契约维度 | 冻结基线与规格 | 关键约束 / 关联真源 |
| :--- | :--- | :--- |
| 模块归属文件 | `sw/kernels/`（`__init__.py`, `base.py`, `gemm_int8.py`, `vec_p1.py`, `registry.py`, `tactic_cost_cache.py`, `test_p1_kernels.py`） | 仅维护算子语义、策略提议与单 Tile 发射，不感知全局图拓扑 |
| 逻辑阵列与片上资源 | `M0=16, K0=8, N0=16`；`L1_LINE_BYTES=32 B`；`ACC=2×16 KB (512 L/Bank)`；`LUT_SRAM=4 KB`；`SRF=256`；`AGU=8`；`HW_LOOP=4` | 对齐 [npu_isa_v1.md](../../../arch/specs/npu_isa_v1.md) 与 [p1_mas_pinlist.md](../../../rtl/docs/p1_mas_pinlist.md) |
| 虚拟事件 (`SW-ECO-01`) | `local_evt(0..k-1)` + 4 类 `SyncAnchor`；`intra_event_count <= 16` | 禁硬编码物理 `EVT[0..5]`；全 16 槽交 `3.2c` 着色 |
| 乒乓不变式 (`SW-ECO-02`) | `BufferDemand.pong_bank_group` 异组拆分；`(a ^ b) < (pp_xor & -pp_xor)` | `L1Slice` 规范序；Peel 后 `LOOP_BEGIN` 前 `@AGU` 生产者 `PING` / 消费者 `PONG` 180° 异相（无 Peel 时异相） |
| 尾块零点 (`SW-ECO-03`) | `act_zp` 与 `relu_zp` 分离；`CSR_TMA_LD_SHAPE.pad_val[7:0] = act_zp & 0xFF` | 消除 `-act_zp × sum(W_tail)` 系统性偏置 |
| 两级代价与缓存 | Level-1 `hw_cost_primitives.py` + Level-2 `tactic_cost_cache.py` | 命中 `"ca_cache"` 强制覆盖解析值（MAE `3.08%` / Max `9.08%`） |
| 错误码与 P1 算子 | 12 个 `KernelValidationError`；`gemm_int8`, `bias_add_int8`, `relu_int8`, `residual_add_int8` | 统一经 `registry.py` 暴露与校验 |

---

## 1. 设计动机、路线权衡与系统边界

算子微核库（`3.1`）处于“上接全局调度器 `3.2b`、下接物理汇编与事件着色器 `3.2c`”的契约枢纽。Contract v2 通过五项白盒查询、两档策略池与虚拟同步令牌，替代早期将切块经验与物理 `EVT` 死锁在黑盒模板中的耦合写法，使多 SKU 移植、并发交叠与客户算子扩展互不侵入。

### 1.1 耦合路线对比与可量化反转条件

在边缘端多核 NPU 软件栈中，算子库接口需要在图级统一调度与热点微核峰值性能之间做出可量化权衡。下表横向对比三类架构范式在硬件耦合度、事件安全性、调优上限上的差异，并明确触发选型反转的量化条件。

**表 1-1：主流算子库架构对比与可量化反转条件**

| 架构范式 | 核心特征 | 跨 SKU 移植成本与事件安全性 | 热点 MFU 与融合能力 | 可量化反转条件 |
| :--- | :--- | :--- | :--- | :--- |
| 纯黑盒手写模板 | 固定 kernel 列表，内置物理地址与固定 `EVT` | 成本极高；并发段易因硬编码信号量误唤醒 | 单算子高，难做跨算子 L1 级联 | 仅当单一固定 SKU 且融合收益 `< 5%` 时占优 |
| 纯自动多面体搜索 | 全自动调度生成，无手工策略注入通道 | 移植成本低；统一后端管理同步安全 | 中小/尾块形状常滞后手写微核 15%~30% | 当算子规模 `> 200` 且具备离线自动调优集群时占优 |
| **Contract v2 白盒契约（本方案）** | 5 项白盒查询 + Tier-1 保底 + `@register_tactic` Tier-2 热点 + 虚拟事件 | 成本低；`3.2c` 全 16 槽干涉图统一着色 | 高；CA 缓存校准（MAE `3.08%`）+ L1 级联 | 若 L1 `>= 4 MB` 且硬件记分牌替代无标签 `EVT`，可弱化着色层 |

在当前四档共用 `EVT[0..15]` 对称无标签计数信号量、单核 L1 受限于 `256 KB ~ 512 KB` 的硬件条件下，Contract v2 具有最优工程性价比。

### 1.2 Contract v2 正交职责边界

Contract v2 将“算子语义与单 Tile 发射”（`3.1`）、“全局切块与驻留决策”（`3.2b`）以及“物理事件着色与指令编码”（`3.2c`）划分为正交三层。如下图所示，各层仅通过冻结契约结构体通信，不得越界读写另一层私有状态。

![Contract v2 白盒解耦与策略寻优架构](../../../docs/assets/kernel_contract_v2_decoupling.svg)

**图 1-1：Contract v2 白盒解耦与策略寻优架构（`docs/assets/kernel_contract_v2_decoupling.svg`）**

左侧 `3.2b 全局调度器` 构建含 `act_zp/relu_zp` 与 `TacticBudget` 的 `TacticEnv`，调用 `3.1` 白盒查询并决定跨算子 L1 驻留，最终构造含 `tensor_bindings` 的 `TileSpec` 移交发射。中间 `3.1 OpFamily` 汇集 `TACTIC_POOL`（Tier-1 通用保底与 `@register_tactic` Tier-2 热点）及两级代价体系结果，由 `emit_segment(spec)` 产出仅含 `local_evt(0..k-1)` 与 4 类 `SyncAnchor` 的 `KernelSegment`。右侧 `3.2c 干涉图事件着色器` 在 5 管道偏序干涉图上对全 16 个对称 `EVT[0..15]` 统一着色并输出物理 `.npub` 指令流（存量 Iter-1 代码 `used_events ⊆ EVT[0..5]` 与 `avail_event_slots=(0..5,13)` 将在 Wave 4 单向升级）。

---

## 2. Contract v2 五项白盒契约与两级代价对接

本节逐字冻结 `sw/compiler/ir/op_contract.py` 与 `sw/kernels/registry.py` 的公共接口签名，并固化四档 SKU 硬件约束及两级代价原语。

### 2.1 OpFamily 五项白盒契约与 `registry.py` 入口

所有注册到 `sw/kernels/registry.py` 的 `OpFamily` 必须严格实现下表签名，严禁自创方法别名。表中涉及 `SW-ECO-01..03` 的新增字段（`act_zp=0`、`BufferDemand.pong_bank_group: Optional[int] = None`、`ResourceDemand.intra_event_count <= 16`）已在 Wave 2 冻结，待 Wave 4 单向同步落盘至 `op_contract.py`。

**表 2-1：`OpFamily` 冻结公开契约签名清单**

| 契约分类 | 逐字精确方法签名 | 核心语义与 Wave 4 增量注记 |
| :--- | :--- | :--- |
| 算子特征 | `get_trait(self, op_attrs=None) -> OpTrait` | 声明轴依赖、可切分/归约轴、`online_reduction_mode`、`role_specs`、`cascadable_in/out` |
| 布局与打包 | `layout_dtype(self) -> LayoutDtypeSpec` 及 `pack_weights(self, w_q, *, k_total, n_total, k_tile, n_tile, k_chunks, n_chunks) -> bytes` | 声明支持布局/位宽并执行 6D 分形权重打包 |
| 资源建模 | `resources(self, m_tile, k_tile, n_tile, *, k_chunks=1, bias_en=False, res_add_en=False, per_channel=False, double_buf=False, m_valid=None, n_valid=None, act_zp=0, relu_zp=0) -> ResourceDemand`；通用 N-D：`resources_for_axes(self, tile_axes, chunk_axes, env) -> ResourceDemand` | 含 Wave 4 待同步增量：`act_zp=0`、`BufferDemand.pong_bank_group: Optional[int] = None`、`intra_event_count <= 16` |
| 策略提议 | `query_tactics(self, env: TacticEnv, cost_cache=None, *, filter_by_budget=False) -> List[TacticProposal]` | 汇集 Tier-1 保底与 Tier-2 热点策略并绑定代价 |
| 融合与切核 | `fusion_sharding(self) -> FusionShardingSpec` | 声明 `PPU` 可融合尾声、顺序与多核切分模式 |
| 绑定与发射 | `bind_roles(self, node_inputs, node_outputs, node_attrs=None) -> Dict[str, str]`；`emit_ops(self, spec: TileSpec) -> List[Any]`；`emit_segment(self, spec: TileSpec) -> KernelSegment` | 入参 `spec: TileSpec` 内含 `tensor_bindings: Tuple[TensorBinding, ...]` |

全局注册表 `sw/kernels/registry.py` 暴露统一入口：`get_op_family(op_kind)`、`query_op_tactics(op_kind, env, cost_cache=None, filter_by_budget=False)`、`emit_kernel_ops(spec)`、`emit_kernel_segment(spec)` 以及装饰器 `@register_tactic(op_kind, tactic_id, *, tier=2)`（将策略注入全局 `TACTIC_POOL`）。

### 2.2 硬件微架构硬约束与两级代价原语 (`hw_cost_primitives.py` & `TacticCostCache`)

不同 SKU 的物理折叠因子 `F_K = 8 // PHYS_K0` 与片上容量差异通过 `TacticEnv.budget` 动态传入，微核不得写死单 SKU 常量。下表汇总四档 SKU 参数及共享硬件真源硬约束。

**表 2-2：四档 SKU 参数与硬件微架构硬约束**

| SKU / 约束项 | 关键参数 / 硬件真源定义 | 微核强制约束 |
| :--- | :--- | :--- |
| `GEN1_4T` / `GEN2_20T` | `GEN1`: 1核 `PHYS_K0=8` (`F_K=1`), 256KB L1 (4×2048L/BG), `vec_lanes=16`；`GEN2`: 4核 `F_K=1`, 512KB L1 (4×4096L/BG), `vec_lanes=32`, 2MB L2 | 共享 `M0×K0×N0=16×8×16`, `L1_LINE=32B`, `ACC_BANK0/1` 各 `512L=16KB` (`m_tiles*n_tiles <= 16`) |
| `KV260_ITER1_K2` / `ITER3A_K4` | `K2`: `PHYS_K0=2` (`F_K=4`), `1×128b AXI`；`K4`: `PHYS_K0=4` (`F_K=2`), `2×128b AXI`；均 256KB L1 | 通过 `TacticBudget` 动态推导 `T_comp = k_tiles * F_K` |
| 6D 分形 `B[K_t, N_t]` | 外层 `k_sub`、内层 `n_sub`，微块 `8×16=128B=4L` | `(k0,n0)` 位于 `line_off=(k_sub*N_t+n_sub)*4+(k0>>1)`，字节偏移 `(k0&1)*16+n0`，跨步 `+4*N_t` 低2位 `2'b00` |
| `PPU_STORE` 与 Per-Channel | 指令 Flags 仅 `out_dtype[3:0], bias_en[4], acc_is_fp32[5]`；`Bias=2*N_t L`, `Scale/ZP=N_t L` | 残差加使能唯一由 `CSR_POSTOP_0..3[37] (res_add_en)` 控；`l1_zp_addr=0x0000` 合法 |
| 尾块填充与标量装入 | `CSR_TMA_LD_SHAPE.pad_val[7:0]` 位于位段 `[15:0]`；`TMA_LOAD_2D` 仅写 `L1/LUT_SRAM(0xE000-0xE07F)` | `zero_pad=1` 须装入 `act_zp & 0xFF`；标量入 `S4..S255` 必经 `VEC_ADD/VEC_REDUCE` + `SET_EVENT(VEC)+WAIT_EVENT(dst_pipe=7 [PIPE_ISSUE])` |

代价体系分两级：Level-1 `sw/common/hw_cost_primitives.py` 提供解析原语（`TILE_CTRL_OVERHEAD_CYC=32, MXU_PIPE_DRAIN_CYC=3, AXI_STARTUP_CYC=16, PPU_PIPE_DRAIN_CYC=3, VEC_LANE_WIDTH=16`），其中 `T_MXU = T_start + T_comp + (m_tiles*n_tiles - 1)*max(T_comp, T_acc_rw) + 16 + 3 + 2`（`acc_en=0 -> T_start=4, T_acc_rw=16`；`acc_en=1 -> T_start=16, T_acc_rw=35`），`T_PPU = (2*n_tiles if bias_en else 0) + (2*n_tiles if per_channel else 0) + m_tiles*n_tiles*16 + 3`，`T_VEC = passes * ceil(num_elements / vec_lanes) + 4`。Level-2 `sw/kernels/tactic_cost_cache.py` 定义 `CalibratedTacticCost(sku_name, op_kind, tactic_id, shape_key, ca_cycles, est_mfu, pct_of_roofline, bottleneck)` 及 `make_key / put / get / resolve_cycles`，命中 `"ca_cache"` 时强制覆盖 `"analytical"`（WP-18 24 点 MAE `3.08%` / Max `9.08%`）。

---

## 3. 单 Tile 发射契约、SW-ECO-01..03 根治机制与错误码

本节规定单 Tile 发射数据结构、`SW-ECO-01..03` 第一性原理根治机制以及前置校验异常码体系。

### 3.1 `TensorBinding`、`TileSpec` 与 `KernelSegment` / `SyncAnchor`

`3.2b` 通过 `TileSpec` 向 `3.1` 传入完整执行上下文，包含切块尺寸、驻留绑定 `tensor_bindings: Tuple[TensorBinding, ...]`（其中 `TensorBinding(name, loc["DDR"|"L1"], addr, already_loaded, keep_in_l1, bank_group)`）、`L1Slice(base_line, line_count, pp_xor=0, bank_group=0)` 以及分离的 `act_zp / relu_zp`。`emit_segment(spec)` 返回 `KernelSegment(ops, anchors=(), intra_event_count=0)`，其中 4 类 `SyncAnchor(kind["l1_read_start"|"l1_read_end"|"l1_write_start"|"l1_write_end"], pipe["TMA_LD"|"TMA_ST"|"MXU"|"PPU"|"VEC"|"CTRL"], role, op_index, loop_depth=0)` 向 `3.2c` 显式暴露 L1 生命周期边界。

### 3.2 局部虚拟事件 `local_evt` (`SW-ECO-01`) 与跨 BG 无混叠乒乓 (`SW-ECO-02`)

硬件 `EVT[0..15]` 是 16 个对称无标签 `4-bit` 计数信号量（`MAX=15`）。若微核硬编码物理 `EVT[0..5]`，在后段快 `TMA_LD→VEC` 与前段慢 `MXU→PPU` 并发交叠时必然发生跨管道误唤醒并引发静默数据损坏。因此废除旧版静态分区（`EVT[0..5]` / `EVT[6..14]` / `EVT[15]` 永久保留），改由微核发射局部虚拟事件 `local_evt(0..k-1)`（要求 `intra_event_count <= 16` 且 `#SET == #WAIT`）与 `SyncAnchor`，交 `3.2c` 在 5 管道偏序干涉图上统一着色（跨段同有序 `(src_pipe, dst_pipe)` 队列复用前提为核内无分支跳过 `WAIT_EVENT` 且按队头退休序发 `SET_EVENT`）。

针对旧 `make_resource_demand` 将双缓冲 `2×` 跨度硬塞入同一 BG 导致 `32~48 KB` 大宏块被误判 `> 64 KB (2048 L)` 误杀的问题，`SW-ECO-02` 在 `BufferDemand` 中引入可选 `pong_bank_group`：当 `pong_bank_group != bank_group` 时，Ping 与 Pong 各记入各自 BG 单槽 `lines`。同时 `@AGU pp_xor` 无混叠充要条件为：设 `a = base_line, b = base_line + line_count - 1`（`line_count >= 1, pp_xor > 0`），须满足 **`(a ^ b) < (pp_xor & -pp_xor)`** 且双槽均 `<= L1_MAX_LINES`。

### 3.3 前置校验流水线与 12 个 `KernelValidationError` 错误码

在 `query_tactics()` 过滤及 `emit_segment(spec)` 返回前，校验层按“形状/类型 → L1/ACC 界限 → `(a ^ b) < (pp_xor & -pp_xor)` 乒乓无混叠 → `intra_event_count <= 16` 与 `#SET == #WAIT`”顺序拦截非法配置。下表保留存量 12 个标准错误码并对齐 `SW-ECO-01..03` 语义。

**表 3-1：`KernelValidationError` 标准错误码全集**

| 错误码 | 触发条件与精准定义 | 修复建议 |
| :--- | :--- | :--- |
| `E_KRN_ACC_OOB` | `m_tiles * n_tiles > 16` 或累加 Bank 越界 | 缩小 `m_tile/n_tile` 或分块累加 |
| `E_KRN_AGU_INVALID` | `AGU_SLOTS > 8` 或步进/异相初值非法 | 核对 8 槽预算与 `AGU_INIT` |
| `E_KRN_BUF_MISSING` | 非 `optional` 角色未在 `tensor_bindings` 提供 | 补齐缺失角色绑定 |
| `E_KRN_CSR_RANGE_ERR` | `CSR` 字段（`pad_val[7:0]` 等）位宽越界 | 执行 `& 0xFF` 并检查位段 |
| `E_KRN_DTYPE_UNSUPPORTED` | `dtype` 不在 `layout_dtype().supported_dtypes` 内 | 插入量化/反量化算子 |
| `E_KRN_EVENT_INVALID` | `intra_event_count > 16`、非法编号或 `#SET != #WAIT` | 精简令牌并补齐排空 `WAIT` |
| `E_KRN_EXT_BASE_INVALID` | DDR 基址未满足 AXI 对齐或越界 | 对齐外部缓冲区基址 |
| `E_KRN_L1_OOB_OR_OVERLAP` | L1 越界、重叠，或违背 `(a ^ b) < (pp_xor & -pp_xor)` | 重选幂次边界或切异组 BG |
| `E_KRN_L1_SIZE_SHORT` | `L1Slice.line_count` 小于当前块最小需求 | 扩大分配行数或缩减切块 |
| `E_KRN_PP_REQUIRED` | 启用双缓冲/乒乓但未提供合法 `pp_xor / pong_bank_group` | 补齐乒乓翻转参数 |
| `E_KRN_SHAPE_INVALID` | 维度 `<= 0` 或秩不匹配 | 过滤空张量或补充变形 |
| `E_KRN_UNSUPPORTED_OP` | `op_kind` 未在 `registry.py` 注册 | 注册对应 `OpFamily` |

---

## 4. P1 已落地四大算子微架构流水与逐步数值算例

本节说明 P1 已落地的四大算子规格，并通过机理专图与两个逐步数值算例验证分形落位、尾块零点填充与 180° 异相乒乓。

### 4.1 P1 四大已落地 `OpFamily` 规格

P1 四大算子已实现于 `sw/kernels/gemm_int8.py` 与 `sw/kernels/vec_p1.py`，均支持白盒查询与 `SyncAnchor` 发射。下表汇总各算子的流水管道、融合能力与事件需求。

**表 4-1：P1 四大已落地 `OpFamily` 规格**

| `op_kind` / 类名 | 所属文件 | 管线与 `ACC` | `PPU` 融合与 `CSR` | 虚拟事件需求 |
| :--- | :--- | :--- | :--- | :--- |
| `gemm_int8` / `GemmInt8Kernel` | `gemm_int8.py` | `TMA_LD→MXU→PPU→TMA_ST`（用 `ACC`） | 融合 `Bias/Requant/ReLU/ResidualAdd`（`CSR_POSTOP_0..3[37]`） | 2~4 个 `local_evt` |
| `bias_add_int8` / `BiasAddInt8Kernel` | `vec_p1.py` | `TMA_LD→VEC→TMA_ST`（不用 `ACC`） | 优先融合至 `gemm_int8` 尾声；独立走 `VEC_ADD` | 2 个 `local_evt` |
| `relu_int8` / `ReluInt8Kernel` | `vec_p1.py` | `TMA_LD→VEC→TMA_ST`（不用 `ACC`） | 独立按 `relu_zp` 有符号饱和截断 | 2 个 `local_evt` |
| `residual_add_int8` / `ResidualAddInt8Kernel` | `vec_p1.py` | `TMA_LD→VEC→TMA_ST`（不用 `ACC`） | 独立双输入 `VEC_ADD` | 2~3 个 `local_evt` |

### 4.2 `gemm_int8` 核心机理专图与两个逐步数值算例

下图完整串联单 BG 容量误杀、尾块补 0 偏置、硬编码 `EVT` 串扰三大痛点及其对应的第一性原理破局与 `k_chunks=3` 五管道并发时间轴。

![GEMM 分形切块、跨 BG 180° 异相乒乓与虚拟事件时间轴](../../../docs/assets/kernel_gemm_pingpong_timeline.svg)

**图 4-1：GEMM 分形切块、跨 BG 180° 异相乒乓与虚拟事件时间轴（`docs/assets/kernel_gemm_pingpong_timeline.svg`）**

**算例 1（单块 L1 级联）**：`(M=16, K=64, N=64)`、`k_chunks=1`（`m_tiles=1, k_tiles=8, n_tiles=4`）运行于 `GEN1_4T`（`F_K=1`）。`A`（2D Row-Major）占 `16 × ceil(64/32) = 32 L`，驻留 `BG0 0x0000`；`B`（6D 分形）占 `8 × 4 × 4 = 128 L`（跨步 `+4×4=16 L`，低 2 位 `2'b00`），载入 `BG1 0x0800`；`ACC` 占 `1×4=4 <= 16` 槽。权重元素 `(k=19, n=37)` 对应 `k_sub=2, k0=3, n_sub=2, n0=5`，得 `line_off=(2×4+2)×4+(3>>1)=41`（绝对行 `0x0829`）、`byte_off=(3&1)×16+5=21`。首块 `acc_en=0` 下 `T_MXU = 4 + 8 + (4-1)×max(8,16) + 16 + 3 + 2 = 81 cycles`；因 `A` 绑定 `already_loaded=True`，微核仅发 `SyncAnchor("l1_read_start"/"l1_read_end", "MXU", "act")`。

**算例 2（多 K 块 + 非整除尾块）**：`(M=13, K=192, N=25)`、`k_tile=64, k_chunks=3`（`m_tiles=1, k_tiles=8, n_tiles=2`）、`act_zp=-12`。`SW-ECO-03` 将 `(-12 & 0xFF)=0xF4` 写入 `CSR_TMA_LD_SHAPE.pad_val[7:0]` 消除 `-act_zp × sum(W_tail)` 偏置。`SW-ECO-02` 将 `B`（单槽 `8×2×4=64 L=0x40`）跨组分配于 `BG1 0x0800 ↔ BG3 0x1800`（`pp_xor=0x1000`），`a=0x0800, b=0x083F`，`(a^b)=63 < (0x1000 & -0x1000)=4096`；`A`（单槽 `32 L`）分配于 `BG0 0x0000 ↔ BG2 0x1000`（`31 < 4096`）。因硬件 `AGU_INIT` 强制清 `pp_phase=0` 且仅 `LOOP_END` 在 `cnt > 1` 回跳时翻转 `pp_phase`（`cnt==1` 退出时若 `rst_on_exit=1` 仍会清零），`L1Slice` 保持规范序 `L1_PING=0x0800, L1_PONG=0x1800` 并按如下拍级序列发射：**Prologue** 显式将 `chunk 0` 载入 `L1_PING`（`SET raw#1`）；**Peel Iter 0（`acc_en=0`，无 `LOOP_END`）** 显式向 `L1_PONG` 预取 `chunk 1`（`SET raw#2`；硬件 `EVT` 为 `4-bit` 计数信号量 `MAX=15`，连续两次 `SET` 仅计至 `2`，绝不触发 `EVENT_OVF`），同时 `WAIT raw#1` 后显式从 `L1_PING` 执行 `MXU_MAC(acc_en=0)`（`49 cycles`）并发 `SET war#1`；**在 Peel 之后、`LOOP_BEGIN(cnt=k_chunks-2)` 之前**执行 180° 异相 `AGU_INIT`——`@AGU_prod` 设 `init_l1=L1_PING`（首轮 `pp_phase=0` 写已腾空的 `PING` 载 `chunk 2`）、`@AGU_cons` 设 `init_l1=L1_PONG`（首轮 `pp_phase=0` 读已就绪的 `PONG` 累加 `chunk 1`，`80 cycles`），若 `k_chunks >= 4` 则每轮 `LOOP_END (cnt > 1)` 回跳同拍翻转 `pp_phase` 实现 `PING ↔ PONG` 交替；**Epilogue** 退出循环后不依赖清零的 `pp_phase`，按奇偶确定性选取 `last_slot = L1_PING if (k_chunks % 2 == 1) else L1_PONG`（`k_chunks=3` 时读 `L1_PING` 累加 `chunk 2`，`80 cycles`）并 `WAIT war#2` 排空，严格满足 **`#SET(raw)=3 == #WAIT(raw)=3`**、**`#SET(war)=2 == #WAIT(war)=2`**。

```python
seg.emit(CSR_SET(TMA_LD_SHAPE_PAD_VAL, env.act_zp & 0xFF))  # SW-ECO-03
seg.emit(TMA_LOAD_2D(dst=L1_PING, chunk=0, zero_pad=tail_pad)); seg.emit(SET_EVENT(local_evt_raw, src="TMA_LD"))  # raw#1
seg.emit(TMA_LOAD_2D(dst=L1_PONG, chunk=1)); seg.emit(SET_EVENT(local_evt_raw))  # raw#2 (EVT 计数<=2 无 OVF)
seg.emit(WAIT_EVENT(local_evt_raw)); seg.emit(MXU_MAC(src=L1_PING, acc_en=0))
seg.emit(SET_EVENT(local_evt_war, src="MXU"))  # war#1
seg.emit(AGU_INIT(role="prod", init_l1=L1_PING, pp_xor=pp_xor))  # 首轮 c2→PING
seg.emit(AGU_INIT(role="cons", init_l1=L1_PONG, pp_xor=pp_xor))  # 首轮 c1←PONG
seg.emit(LOOP_BEGIN(cnt=k_chunks - 2))
seg.emit(WAIT_EVENT(local_evt_war)); seg.emit(TMA_LOAD_2D(agu="prod")); seg.emit(SET_EVENT(local_evt_raw))
seg.emit(WAIT_EVENT(local_evt_raw)); seg.emit(MXU_MAC(agu="cons", acc_en=1)); seg.emit(SET_EVENT(local_evt_war))
seg.emit(LOOP_END())  # 仅 cnt>1 回跳翻转 pp_phase
last_slot = L1_PING if (k_chunks % 2 == 1) else L1_PONG  # Epilogue 末块与 WAIT war 排空
```

### 4.3 向量算子流水与 Iter-2A/2B Tier-2 扩展边界

`bias_add_int8`、`relu_int8` 与 `residual_add_int8` 均采用 `L1` 行对齐流式向量执行，开启 `cascadable_in=True, cascadable_out=True` 时可原地复用上游 `PPU` 输出跳过 DDR 往返。面向 Iter-2A/2B 的三类扩展算子设计边界为：`Conv2D` 使用 `TensorShapeSpec.halo` 声明滑动窗重叠并复用 `pad_val=act_zp & 0xFF`；`RMSNorm` 跨行归约写 `S4..S255` 必经 `VEC_REDUCE(rows=1, DST=S_k)` 后跟 `SET_EVENT(VEC)+WAIT_EVENT(dst_pipe=7 [PIPE_ISSUE])`；`Online Softmax / FlashAttention-2` 通过 `online_reduction_mode` 与 `ACC_RESCALE` 交替更新双 `ACC` Bank。

---

## 5. 高阶客户自定义算子扩展指南（零调度主干侵入）

Contract v2 的解耦目标之一，是支持客户或内部团队在不修改 `3.2b` 全局调度器与 `3.2c` 着色器源码的前提下接入新算子或热点调优策略。

### 5.1 新增自定义 `OpFamily` 五步清单

接入全新算子需依次完成：① 定义继承 `OpFamily` 的实现类并准确声明 `get_trait` 与 `fusion_sharding`；② 实现 `layout_dtype`（及带权重算子的 `pack_weights`）；③ 实现精确申报单槽 `lines` 与可选 `pong_bank_group` 的 `resources / resources_for_axes`；④ 实现返回 Tier-1 保底策略的 `query_tactics`；⑤ 实现仅含 `local_evt` 与 `SyncAnchor` 的 `bind_roles / emit_ops / emit_segment(spec)` 并注册至 `sw/kernels/registry.py`。

### 5.2 零侵入注册 Tier-2 策略 (`@register_tactic`)

外部扩展模块可通过 `@register_tactic` 装饰器将面向热点形状的定制策略函数直接注入全局 `TACTIC_POOL`，无需修改 `OpFamily` 主类或 `3.2b` 调度主干源码。调度期调用 `query_tactics` 时会自动汇集 Tier-1 保底与 Tier-2 热点候选，并结合 `TacticCostCache.resolve_cycles` 对实测缓存与解析周期统一排序择优。下方示例展示了如何复用算子自身的 `resources()` 估算资源需求，并在返回前显式调用 `fits_budget(env.budget)` 完成合法性自检与超限剪枝。

```python
@register_tactic("gemm_int8", "hot_128x256x128_xbg", tier=2)
def tactic_hot_gemm(env: TacticEnv, cost_cache=None) -> List[TacticProposal]:
    res = get_op_family("gemm_int8").resources(64, 64, 64, k_chunks=4, double_buf=True, act_zp=env.act_zp)
    if not res.fits_budget(env.budget): return []
    cycles = PipeCycleBreakdown(0, 0, 0, 0, 0, 0, cost_source="analytical")
    return [TacticProposal(
        op_kind="gemm_int8", tactic_id="hot_128x256x128_xbg", tier=2,
        m_tile=64, k_tile=64, n_tile=64, m_chunks=2, k_chunks=4, n_chunks=2,
        loop_order="MN", inter_tile_pp=False, resources=res, expected_bindings=(),
        pipe_cycles=cycles, ddr_read_bytes=128 * 256 + 256 * 128, est_mfu=0.0)]
```

### 5.3 公共 `TileSpec` 校验与算子下沉约束分工

跨算子通用边界（如 `L1` 总容量、`(a ^ b) < (pp_xor & -pp_xor)`、虚拟事件守恒与 `AGU <= 8`）由公共校验器与 `3.2c` 统一把关，避免重复实现。算子私有硬约束（如 `gemm_int8` 的 `m_tiles * n_tiles <= 16`、`Conv2D` 的 `halo` 步幅对齐、`RMSNorm` 的 `PIPE_ISSUE` 标量同步）则下沉至各自 `OpFamily.resources()` 与 `emit_segment(spec)` 前置检查。

---

## 6. `scripts/eval_kernel.py` 闭环评测指南与模块验证矩阵

算子库通过 `scripts/eval_kernel.py` 接入周期精确仿真模型与黄金参考，实现单算子一致性核验与性能评估。

### 6.1 `scripts/eval_kernel.py` CLI 用户指南

执行评测前应优先通过 `--help` 自发现当前可用参数定义，随后传入 `.npub` 制品与目标 SKU 参数运行仿真评测。注：`OPT-EVAL-AI-LOOP` 规划的 `--write-cache` 与 JSON 瓶颈自动回写属于 `Phase 2A-2` 扩展能力。

```bash
python3 scripts/eval_kernel.py --help
python3 scripts/eval_kernel.py --npub build/gemm.npub --op gemm_int8 \
  --shape 128,256,128 --sku GEN1_4T --preset verilator
```

**表 6-1：`scripts/eval_kernel.py` 核心参数表**

| 参数 | 说明 | 典型取值 |
| :--- | :--- | :--- |
| `--npub <path>` | 待评测的物理 `.npub` 指令制品路径 | `build/gemm.npub` |
| `--op` | 已注册的 `OpFamily` 名称 | `gemm_int8` / `relu_int8` |
| `--shape` | 逗号分隔的算子维度（`M,K,N` 顺序） | `128,256,128` |
| `--sku` | 目标硬件配置名 | `GEN1_4T` / `GEN2_20T` |
| `--preset` | 仿真运行预设模式 | `verilator` |

### 6.2 `sw/kernels/test_p1_kernels.py` 验证不变量与负例边界矩阵

`sw/kernels/test_p1_kernels.py` 聚焦验证算子库核心不变量与 12 类负例异常拦截，逐函数映射明细由验证文档 [4.2_kernel_qa_lld.md](../../../verif/docs/4.2_kernel_qa_lld.md) 统一维护。下表列出 Wave 4 必须保持全绿的核心不变量类别。

**表 6-2：验证不变量与负例边界矩阵**

| 编号 | 验证类别与输入特征 | 核心断言 |
| :--- | :--- | :--- |
| `UT-KRN-01` | 6D 分形打包与寻址（`(16,64,64)`） | `(k=19,n=37)` 落位 `line_off=41, byte_off=21`；`T_MXU=81` |
| `UT-KRN-02` | 非整除尾块与 `act_zp`（`(13,192,25), act_zp=-12`） | `CSR_TMA_LD_SHAPE.pad_val == 0xF4`；与参考输出一致 |
| `UT-KRN-03` | 跨 BG 异相乒乓（`BG1 0x0800 ↔ BG3 0x1800`） | 单 BG 记账各 `64 L`；`#SET==#WAIT`（`raw=3, war=2`） |
| `UT-KRN-04` | 负例：违背 `(a ^ b) < (pp_xor & -pp_xor)` | 抛出 `E_KRN_L1_OOB_OR_OVERLAP` |
| `UT-KRN-05` | 负例：`intra_event_count > 16` 或事件未配平 | 抛出 `E_KRN_EVENT_INVALID` |
| `UT-KRN-06` | `TacticCostCache` 命中与回退双路径 | 命中返回 `"ca_cache"` 覆盖解析值；未命中回退 `"analytical"` |

---

## 7. 跨栈关联文档与 Wave 4 代码单向同步清单

本详设严格对齐上游冻结真源：[software_design_master.md](../../../docs/software_design_master.md)、[3.2_compiler_overview_lld.md](../../compiler/docs/3.2_compiler_overview_lld.md)、[3.2b_scheduler_l1_lld.md](../../compiler/docs/3.2b_scheduler_l1_lld.md)、[3.2c_codegen_npub_lld.md](../../compiler/docs/3.2c_codegen_npub_lld.md)、[p1_ca_model_lld.md](../../../verif/ca_model/p1_ca_model_lld.md)、[iter1_ca_calibration_report.md](../../../verif/ca_model/iter1_ca_calibration_report.md) 及 [4.2_kernel_qa_lld.md](../../../verif/docs/4.2_kernel_qa_lld.md)。下表固化 Wave 4 代码单向同步任务清单。

**表 7-1：Wave 4 代码单向同步清单**

| 目标文件 | 待单向同步项 | 对应契约 / 风险 |
| :--- | :--- | :--- |
| `op_contract.py` | 新增 `act_zp=0`、`BufferDemand.pong_bank_group: Optional[int] = None`、`ResourceDemand.intra_event_count <= 16` | `SW-ECO-01..03` |
| `schedule_ir.py` | 对齐 `KernelSegment.intra_event_count` 与 4 类 `SyncAnchor`；保留兼容读取 | `SW-ECO-01` |
| `gemm_int8.py` | 移除硬编码 `EVT[0..5]`，落地 180° 异相 `AGU_INIT`、`pad_val=act_zp & 0xFF`、`k_chunks=1/2` 分支 | `SW-ECO-01..03` |
| `vec_p1.py` | 迁移至 `local_evt(0..k-1)` + `SyncAnchor` 并校验无分支跨越未排空事件 | `SW-ECO-01` |
| `test_p1_kernels.py` | 补齐 `UT-KRN-01..06` 与跨 BG `(a ^ b) < (pp_xor & -pp_xor)` 负例断言 | 闭环验证门禁 |
