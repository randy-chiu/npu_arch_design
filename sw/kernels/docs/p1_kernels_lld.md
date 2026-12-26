# `3.1` NPU 算子微核库详细设计说明书 (`p1_kernels_lld.md`)

> **文档层级**：L3 单模块详细设计（唯一主笔：`3.1 NPU 算子库工程师`；内审：`1.3 架构 + 3.2b 下游冷启动盲读`）

> **上游冻结真源**：[L1 软件全栈总设](../../../docs/software_design_master.md) · [L2 编译器子系统总设](../../compiler/docs/3.2_compiler_overview_lld.md) · [算法与架构优化决策 §4](../../../docs/algo_to_arch_optimization.md#4-phase-2a-2-视觉-cnn-映射int8-lut-量化与-roofline-冻结规格) · [核心微架构详设](../../../docs/microarchitecture_core_detail.md) · [ISA v1.0 规范](../../../arch/specs/npu_isa_v1.md) · [P1 MAS 引脚契约](../../../rtl/docs/p1_mas_pinlist.md)

> **关联真源与下游**：[ISA 参数真源](../../../arch/configs/npu_isa_v1.jsonc) · [SKU 参数真源](../../../arch/configs/npu_sku_params.jsonc) · [`op_contract.py`](../../compiler/ir/op_contract.py) · [`schedule_ir.py`](../../compiler/ir/schedule_ir.py) · [1.4 CA Model 详设](../../../verif/ca_model/p1_ca_model_lld.md) · [4.2 算子独立测试详设](../../../verif/docs/4.2_kernel_qa_lld.md)

---

## 一页摘要

**目标**：算子微核库（`sw/kernels/`）承接离线编译器全局调度器（`3.2b`）下发的单块执行上下文，负责全部已注册算子族（`OpFamily`）的硬件数据重排、六维片上资源报价、局部微核指令发射、两档策略池管理与持久化实测代价缓存，在不修改编译器调度主干的前提下最大化整网有效算力利用率（`MFU`）。

**结论**：在 P1 四大基础算子族基础上，本详设完整冻结两大核心能力：其一，面向 `ResNet-18` 与 `YOLOv8s INT8` 零中途 CPU 回退的 **6 大视觉 CNN 算子族**（`conv2d_int8`、`dwconv_int8`、`maxpool2d_int8`、`resize_int8`、`silu_lut_int8`、`concat_int8`），通过 `TMA_LOAD_IM2COL` 跨 BG 权重常驻（`OPT-I2-L1-XBG`）与 `K_t <= 256` 贴合 `4 KB IBUF_A` 达成 `YOLOv8s` 整网 `MFU >= 55%`（目标 `58%–68%`），并严格锁定 `PPU_STORE` Option A 融合护栏、`DWConv` 强制 `INT32` 累加、`MaxPool2d` `q_min` 填充与 `LUT_SRAM` 8-Bank 复用；其二，面向人工与 AI 寻优的 **自动算子寻优底座**（`TacticRegistry` 隔离加载与单次失败回滚、全仓共享 `canonical_shape_key` 归一化、`TacticCostCache v1.0` 7 元复合主键原子写盘与防投毒加载）。

```mermaid
flowchart LR
    SCH["3.2b 全局调度器\nTacticEnv + 6维 TacticBudget"]
    REG["3.1 TacticRegistry\nTier-1保底 + Tier-2隔离插件"]
    OPS["10大 OpFamily 微核库\nP1 4族 + Vision CNN 6族"]
    CACHE["TacticCostCache v1.0\n7元键 + 原子落盘 + 防投毒"]
    CG["3.2c 链接与着色器\nlocal_evt + SyncAnchor"]
    EVAL["4.2 eval_kernel.py\nPV/RTL + 0xDE + CA标定"]
    SCH <--> REG
    REG <--> OPS
    CACHE --> REG
    EVAL -- "全闸门PASS写入" --> CACHE
    OPS --> CG
```

**图 0-1：`3.1` 算子微核库、10 大 `OpFamily`、隔离策略池与 `TacticCostCache v1.0` 协作全景图。**

**表 0-1：按读者角色的推荐阅读路径**

| 读者角色 | 推荐阅读顺序 | 重点关注内容 |
| :--- | :--- | :--- |
| 首次接触本模块的研发工程师 | 一页摘要 → 第 1 章 → 第 2 章 → 第 7 章 | 耦合路线权衡、Contract v2 五查一发边界与全栈不变量 |
| 算子微核与编译器对接工程师 | 第 3 章 → 第 4 章 → 附录 A、B | 视觉 6 大算子族微核流水、Roofline 推导与 Wave 4 清单 |
| 寻优插件作者与外部评估用户 | 第 5 章 → 第 6.1 节 | `@register_tactic` 隔离协议、`canonical_shape_key`、缓存防投毒与 CLI |
| 验证工程师与架构评审专家 | 第 4.4–4.9 节 → 第 5.4 节 → 第 6.2 节 → 附录 C | 负例边界、`UT-KRN-01..16` 矩阵与当前态演进差异 |

---

## 1. 目标、路线权衡与系统边界

### 1.1 核心工程问题、输入输出与物理硬约束

**本节要解决的问题**：界定算子微核库在无核内标量处理器（No-SU）与显式多 Bank 片上存储架构下的精确职责边界，明确输入输出、非目标边界与不可违背的物理硬约束。

- **输入**：来自 `3.2b` 调度器的算子查询环境 `TacticEnv`（含目标 SKU 参数、4D/2D `TensorShapeSpec`、6 维剩余预算 `TacticBudget`、已驻留输入 `pinned_inputs` 与双零点 `act_zp / relu_zp`）、单块执行上下文 `TileSpec`（含统一 `tensor_bindings` 与 `L1Slice`），以及可选只读 `TacticCostCache` JSON 文件。
- **输出**：满足预算的有序候选列表 `List[TacticProposal]`、硬件分形重排权重字节流、单块符号指令段 `KernelSegment`（仅含局部虚拟事件 `local_evt(0..k-1)` 与 4 类 `SyncAnchor`），以及全仓复用的归一化 `shape_key` 与防投毒代价缓存读写接口。
- **明确 Non-Goals**：
  1. **不感知全局图拓扑与跨算子内存装箱**：层间 L1 驻留决策、DDR Arena 区间着色与双 ACC 跨算子编排归属 `3.2b`。
  2. **不硬编码物理事件槽与 64-bit 机器码位域**：物理 `EVT[0..15]` 干涉图着色、跨层 LICM 与 `.npub` 打包归属 `3.2c`。
  3. **不承担模型导出、量化校准或动态后处理**：`Conv+BN` 折算、PTQ 校准与 `YOLOv8s` 末端 DFL/NMS 分别归属 `3.2a` 与 Host CPU。
- **物理硬约束**：单核 `L1` 基准容量 `256 KB`（4 个 `64 KB` 存储体组 `BG0..BG3`，每行 `32 B`）、双体 `ACC` 各 `16 KB`（`512 L/Bank`）、激活缓冲 `IBUF_A = 4 KB`（覆盖 `K_t <= 256` 零驱逐）、权重缓冲 `IBUF_B = 2 KB`、查找表 `LUT_SRAM = 4 KB`（8 Banks × `512 B`，视觉直查用各体低 `256 B`）、`8` 槽 `@AGU`、`4` 级硬件循环与 `16` 槽对称 `4-bit` 事件信号量（单槽上限 `15`）。

### 1.2 耦合路线对比与可量化反转条件

在端侧多核 NPU 软件栈中，算子库接口需要在图级统一调度与热点微核峰值算力之间做出可量化权衡。表 1-1 横向对比三类架构范式在跨 SKU 移植成本、事件安全与调优上限上的差异，并给出可量化反转条件。

**表 1-1：主流算子库架构对比与可量化反转条件**

| 架构范式 | 核心特征 | 跨 SKU 移植与事件安全性 | 热点 MFU 与融合能力 | 可量化反转条件 |
| :--- | :--- | :--- | :--- | :--- |
| 纯黑盒手写模板 | 固定微核列表，内置物理地址与固定 `EVT` | 1. 跨 SKU 移植成本高<br>2. 并发段易因硬编码信号量误唤醒 | 单算子高，难做跨层 L1 级联与 `halo` 复用 | 仅当单一固定 SKU 且跨层融合收益 `< 5%` 时占优 |
| 纯自动多面体搜索 | 全自动调度生成，无手工策略注入通道 | 1. 移植成本低<br>2. 统一后端管理同步安全 | 尾块、非对称 `Im2Col` 与可分离池化常滞后手写微核 `15%–30%` | 当算子规模 `> 200` 且具备离线自动调优集群时占优 |
| **Contract v2 白盒契约（本方案）** | 5 项白盒查询 + Tier-1 保底 + `@register_tactic` Tier-2 隔离插件 + 虚拟事件 | 1. 零源码侵入扩算子<br>2. `3.2c` 全 16 槽干涉图统一着色 | 高；`CA` 缓存覆盖（全流水 MAE `0.60%`）+ 跨 BG 权重常驻 | 若单核 L1 `>= 4 MB` 且硬件动态记分牌替代无标签 `EVT`，可弱化着色层 |

在当前四档 SKU 共用 16 槽无标签计数信号量、单核 L1 位于 `256 KB–512 KB` 区间的物理边界下，Contract v2 白盒契约具备最优工程性价比。

### 1.3 Contract v2 正交职责边界

Contract v2 将“算子语义与单 Tile 发射”（`3.1`）、“全局切块与驻留决策”（`3.2b`）以及“物理事件着色与指令编码”（`3.2c`）划分为正交三层。图 1-1 展示了三层之间仅经冻结契约结构体通信的解耦拓扑。

![Contract v2 白盒解耦与策略寻优架构](../../../docs/assets/kernel_contract_v2_decoupling.svg)

**图 1-1：Contract v2 白盒解耦与策略寻优架构（`docs/assets/kernel_contract_v2_decoupling.svg`；图中治理与阶段差异见附录 C）。**

左侧 `3.2b` 全局调度器构造含 `act_zp / relu_zp`、`TacticBudget` 与 `TensorShapeSpec.halo` 的 `TacticEnv`，调用 `3.1` 白盒查询并决策跨层 L1 驻留与 `LUT_SRAM` Bank 槽位，输出含 `tensor_bindings` 的 `TileSpec`。中间 `3.1` `OpFamily` 汇集 `TacticRegistry`（Tier-1 通用保底与 Tier-2 隔离插件）及两级代价结果，由 `emit_segment(spec)` 产出仅含 `local_evt(0..k-1)` 与 4 类 `SyncAnchor` 的 `KernelSegment`。右侧 `3.2c` 在 5 管道偏序干涉图上对全 16 个对称 `EVT[0..15]` 统一着色并封装 `.npub`。

### 1.4 本章结论

- 算子库严格聚焦单块语义、分形打包、六维资源报价、局部发射与寻优底座，不越界承担图级内存规划与物理事件着色。
- Contract v2 以“5 项白盒查询 + 1 个发射出口”解耦编译器调度主干与微核实现，确保新增 6 大视觉算子族与外部 AI 寻优插件对 `3.2b` 调度器零代码侵入。

---

## 2. Contract v2 五项白盒契约与硬件两级代价对接

**本层目标**：逐字冻结 `OpFamily` 公开契约签名与 `registry.py` 入口，对齐四档 SKU 硬件微架构硬约束及共享两级代价原语。

### 2.1 `OpFamily` 五项白盒契约与 `registry.py` 入口

**本节要解决的问题**：为全部 10 大算子族（P1 4 族 + 视觉 CNN 6 族）锁定无歧义的方法签名与注册入口（输入：`TacticEnv / TileSpec`；输出：标准白盒契约对象与 `KernelSegment`）。

所有注册到 `sw/kernels/registry.py` 的 `OpFamily` 必须严格实现表 2-1 签名（契约真源见 [`op_contract.py`](../../compiler/ir/op_contract.py) 与 [3.2 总设 §2.3](../../compiler/docs/3.2_compiler_overview_lld.md#23-编译器与算子库白盒解耦与两级代价体系)），严禁自创别名绕过契约校验。

**表 2-1：`OpFamily` 冻结公开契约签名清单**

| 契约分类 | 逐字精确方法签名 | 核心语义与视觉 4D / LUT 约束 |
| :--- | :--- | :--- |
| 算子特征 | `get_trait(self, op_attrs=None) -> OpTrait` | 声明轴依赖、可切分/归约轴、`online_reduction_mode`、`role_specs`、`cascadable_in/out` 与 `cascadable_strip_axes`（4D 视觉条带级联沿 `"H"`） |
| 布局与打包 | `layout_dtype(self) -> LayoutDtypeSpec` 及 `pack_weights(self, w_q, *, k_total, n_total, k_tile, n_tile, k_chunks, n_chunks) -> bytes` | 声明 `NHWC / ND / FRACTAL_6D` 支持布局与位宽；卷积权重按 `(r, s, c)` 抽头主序展开至 `[K_eff, OC]` 后执行 `6D` 分形打包 |
| 资源建模 | `resources(self, m_tile, k_tile, n_tile, *, k_chunks=1, bias_en=False, res_add_en=False, per_channel=False, double_buf=False, m_valid=None, n_valid=None, act_zp=0, relu_zp=0) -> ResourceDemand`；通用 N-D：`resources_for_axes(self, tile_axes, chunk_axes, env) -> ResourceDemand` | 1. 4D 算子经 `resources_for_axes` 申报 `H / W / OC / IC` 切块及 `halo` 额外输入行<br>2. `BufferDemand.pong_bank_group` 支持异组双槽分摊<br>3. `lut_bytes = 256` 申报 `LUT_SRAM` 单 Bank 占用，`intra_event_count <= 16` |
| 策略提议 | `query_tactics(self, env: TacticEnv, cost_cache=None, *, filter_by_budget=False) -> List[TacticProposal]` | 汇集 Tier-1 保底与 Tier-2 热点候选；经 `TacticCostCache` 覆盖解析周期并按确定性键排序 |
| 融合与切核 | `fusion_sharding(self) -> FusionShardingSpec` | 声明 `PPU` 可吸收尾声、Option A 顺序（`Act` 先于 `ResAdd`）及多核切分模式 |
| 绑定与发射 | `bind_roles(self, node_inputs, node_outputs, node_attrs=None) -> Dict[str, str]`；`emit_ops(self, spec: TileSpec) -> List[Any]`；`emit_segment(self, spec: TileSpec) -> KernelSegment` | 入参 `spec: TileSpec` 携带 `tensor_bindings`、`act_zp` 及视觉扩展子键；产出仅含 `local_evt` 与 `SyncAnchor` |

全局注册表 `sw/kernels/registry.py` 暴露统一入口：`get_op_family(op_kind)`（内置规范名与短别名解析，例如 `"conv2d" -> "conv2d_int8"`、`"dwconv" -> "dwconv_int8"`、`"maxpool2d" -> "maxpool2d_int8"`、`"resize" -> "resize_int8"`、`"vec_sfu_lut" / "lut_act_int8" -> "silu_lut_int8"`、`"concat" -> "concat_int8"`）、`query_op_tactics(...)`、`emit_kernel_ops(spec)`、`emit_kernel_segment(spec)`，以及 `TacticRegistry` 隔离会话与 `@register_tactic(op_kind, tactic_id, *, tier=2)`（详见 [§5.2](#52-tier-2-外部策略插件注册协议tacticregistry-隔离加载与回滚)）。

**本节结论**：统一签名与别名归一化打通了 2D 矩阵、4D `NHWC` 视觉与 256-entry `LUT` 算子对同一套白盒契约的零侵入接入。

### 2.2 四档 SKU 硬件微架构硬约束与两级代价原语

**本节要解决的问题**：冻结四档 SKU 对微核可见的硬件容量、端口吞吐与编码红线，并统一 Level-1 解析原语与 Level-2 实测缓存的周期计算口径（输入：`TacticEnv.sku_params`；输出：无硬件失配的 `PipeCycleBreakdown`）。

不同 SKU 的物理折叠因子 $F_K = 8 / \text{PHYS\_K0}$、L1 容量与向量通道宽均经 `TacticEnv.budget` 与 `sku_params` 动态传入，微核严禁硬编码单 SKU 常量。表 2-2 汇总硬件真源硬约束（完整位域核对见 [ISA v1.0 §5](../../../arch/specs/npu_isa_v1.md#5-全量-39-条指令逐条详解) 与 [P1 MAS Pinlist §2.1–2.3](../../../rtl/docs/p1_mas_pinlist.md#23-片上张量排布与-l1-译码契约)）。

**表 2-2：四档 SKU 参数与关键硬件微架构硬约束**

| SKU / 约束项 | 硬件真源定义 | 微核必须守住的硬约束 |
| :--- | :--- | :--- |
| `GEN1_4T` / `GEN2_20T` | 1. `GEN1`：1 核 `PHYS_K0=8`（`F_K=1`）、`256 KB L1`（`4×2048 L/BG`）、`4 KB IBUF_A`、`vec_lanes=16`<br>2. `GEN2`：4 核 `F_K=1`、`512 KB L1`（`4×4096 L/BG`）、`vec_lanes=32`、`2 MB L2` | 1. 共享 `M0×K0×N0 = 16×8×16`、`L1_LINE = 32 B`<br>2. `ACC_BANK0/1` 各 `512 L = 16 KB`（`m_t * n_t <= 16`）<br>3. `K_t <= 256` 贴合 `4 KB IBUF_A` 零跨列驱逐 |
| `KV260_ITER1_K2` / `ITER3A_K4` | 1. `K2`：`PHYS_K0=2`（`F_K=4`）、`1×128b AXI`、`256 KB L1`<br>2. `K4`：`PHYS_K0=4`（`F_K=2`）、`2×128b AXI`、`256 KB L1` | 二进制编码完全透明；Level-1 周期动态按 $T_{\text{comp}} = k_t \cdot F_K$ 推导 |
| `6D` 分形权重 `B[K_t, N_t]` | 外层 `k_sub`、内层 `n_sub`，微块 `8×16 = 128 B = 4 L` | 1. 元素 `(k0, n0)` 位于 `line_off = (k_sub*N_t + n_sub)*4 + (k0 >> 1)`、字节 `(k0 & 1)*16 + n0`<br>2. 跨步 `+4*N_t` 低 2 位恒为 `2'b00`，单拍 `128 B/cyc` 满读 |
| `PPU_STORE` 出站与级序 | 1. 硬件冻结 Option A：**Stage 4 `Act` 严格先于 Stage 5 `ResAdd`**<br>2. 出站支持 `INT8 (0x0)`、`UINT8 (0x1)` 与 **`FP16 (0x8)`**（`0x4` 为 `Q15`） | 1. 残差加唯一由 `CSR_POSTOP[37] (res_add_en)` 控制；`l1_zp_addr = 0x0000` 合法<br>2. `FP16 (0x8)` 强绑定 `scale_is_fp16=1 && shift_amt=0`，`32 B` 整行写回 `WSTRB=32'hFFFF_FFFF` |
| `Im2Col`、`Resize` 与 `LUT_SRAM` | 1. `TMA_LOAD_IM2COL` 复用 `CSR_TMA_LD_STRIDE[47:16]` 为 `fmap_ext_off32`，`out_pix_cnt <= 128`、`ic_tile_bytes <= 256`<br>2. `TMA_RESIZE` 挂 `TMA_LD` 与 `TMA_ST` 共享 `Port M1`<br>3. `LUT_SRAM` `0xE000–0xE07F`（8 Banks × 16 Lines，低 8 Lines 为 `256 B`） | 1. 卷积/尾块填 `pad_val = act_zp & 0xFF`；`MaxPool2d` 强制填 `q_min`（`0x80` / `0x00`）<br>2. `TMA_RESIZE` 的 `l1_src` 与 `l1_dst` 严禁重叠，`align_corners=1` 与 `half_pixel` 互斥<br>3. `VEC_SFU(8..15)` 读前必经 `TMA_LD -> VEC` 事件同步，稳态 `8 elems/cyc` |
| `VEC_FMA` / `VEC_CAST` 吞吐 | 1. `VEC_FMA` 支持 `INT8/UINT8/INT16/INT32`，`INT32` 在 `INT64` 中零溢出融合<br>2. `VEC_CAST` 支持 `{INT8, UINT8, INT16, INT32, FP16}` `5×5` 互转 | 1. `Port M7` 单 `32 B/cyc` 读口：`INT8` 双目 `16 elems/cyc`，`INT32` 三源 `VEC_FMA` 封顶 `II = 3`（`8/3 elems/cyc`）<br>2. `VEC_CAST` 不等宽变换禁止原地覆盖，`row_bcast_en` 必须为 `0` |

两级代价体系遵循严格分层优先级：

- **Level-1 解析原语（`sw/common/hw_cost_primitives.py`）**：与硬件 3 级 `mac_pe`（`MXU_PIPE_DRAIN_CYC = 3`）、`PPU` 3 级流水（`PPU_PIPE_DRAIN_CYC = 3`）、`AXI_STARTUP_CYC = 16`、`TILE_CTRL_OVERHEAD_CYC = 32` 与 `VEC_LANE_WIDTH = 16` 严格同源，核心闭式周期方程为：

$$T_{\text{MXU}} = T_{\text{start}} + T_{\text{comp}} + (m_t n_t - 1)\cdot\max(T_{\text{comp}},\, T_{\text{acc\_rw}}) + 16 + 3 + 2$$

$$T_{\text{PPU}} = 2 n_t \cdot \mathbb{I}_{\text{bias}} + 2 n_t \cdot \mathbb{I}_{\text{per\_ch}} + 16 m_t n_t + 3, \qquad T_{\text{SFU}} = 8 \cdot \mathbb{I}_{\text{bank\_switch}} + \left\lceil \frac{N_{\text{elem}}}{8} \right\rceil + 3$$

其中各符号物理含义如下：
- $T_{\text{start}}$ 为启动拍数，`acc_en = 0` 取 `4`、`acc_en = 1` 取 `16`；
- $T_{\text{comp}} = k_t \cdot F_K$ 为单个 `16×16` 输出微块的乘加拍数；
- $T_{\text{acc\_rw}}$ 为单口累加器读写地板，`acc_en = 0` 取 `16`、`acc_en = 1` 取 `35`；
- $m_t, n_t$ 分别为宏块在 `M`、`N` 维上的 `16` 粒度微块数；
- $\mathbb{I}_{\text{bias}}, \mathbb{I}_{\text{per\_ch}}, \mathbb{I}_{\text{bank\_switch}} \in \{0, 1\}$ 分别为偏置、逐通道参数预载与 `LUT_SRAM` 活跃体切换指示符；
- $N_{\text{elem}}$ 为待查表总元素数，`VEC_SFU` 稳态每拍处理 `8` 元素。
- **Level-2 持久化实测缓存（`sw/kernels/tactic_cost_cache.py`）**：由 [1.4 CA Model](../../../verif/ca_model/p1_ca_model_lld.md)（全流水 4 KB 实测 24 点 MAE `0.60%` / Max `3.73%`）经 `eval_kernel.py --write-cache` 准入落盘；命中 `"ca_cache"` 时强制覆盖 `"analytical"` 估算（详见 [§5.4](#54-tacticcostcache-v10-持久化存储原子写盘与防投毒加载器-l3-详设)）。

### 2.3 本章结论

- 全部 10 大算子族共享统一的 5 项白盒契约与注册表别名解析机制。
- 微核资源报价与周期公式与四档 SKU 真源、硬件 `4 KB IBUF_A`、`16 KB ACC`、单读口 `Port M7` 天花板及 `8 elems/cyc` `LUT_SRAM` 吞吐完全闭合。

---

## 3. 单 Tile 发射契约、核心不变量与错误码体系

**本层目标**：固化 `TileSpec / KernelSegment` 传递契约、三大底层不变量（虚拟事件、跨 BG 无混叠乒乓、双零点/边界填充隔离）与前置校验异常体系。

### 3.1 `TensorBinding`、`TileSpec` 与 `KernelSegment` / `SyncAnchor`

**本节要解决的问题**：明确 `3.2b -> 3.1 -> 3.2c` 在单块发射交界处的数据结构语义，杜绝旧版分散布尔开关与隐式同步猜测（输入：`TileSpec`；输出：`KernelSegment`）。

`3.2b` 通过 `TileSpec` 传入切块维度、统一驻留真源 `tensor_bindings: Tuple[TensorBinding, ...]`（含 `name / loc["DDR"|"L1"] / addr / already_loaded / keep_in_l1 / bank_group`）、`L1Slice(base_line, line_count, pp_xor, bank_group, pong_bank_group)`、顶层输入激活零点 `act_zp` 及视觉扩展子键（`im2col_cfg / resize_cfg / lut_const_id / lut_bank_id / lut_already_loaded / pad_val_override`，详见 [3.2 附录 A 表 A-2](../../compiler/docs/3.2_compiler_overview_lld.md#附录-a跨阶段冻结契约类名与-tilespecextra-子键全表)）。`emit_segment(spec)` 返回 `KernelSegment(ops, anchors, intra_event_count)`，其中 4 类 `SyncAnchor(kind, pipe, role, op_index, loop_depth)` 显式标注 L1 与 `LUT_SRAM` 读写起止边界，供 `3.2c` 精确缝合跨段事件。

### 3.2 虚拟事件 `local_evt`、跨 BG 无混叠乒乓与边界填充隔离

**本节要解决的问题**：以可静态证伪的数学不变量根治硬编码信号量串扰、双缓冲进位混叠与边界填零精度漂移（输入：单块缓冲布局与同步边；输出：静态校验不变量）。

1. **虚拟局部事件 `local_evt(0..k-1)`**：硬件 `EVT[0..15]` 为 16 个对称无标签 `4-bit` 计数信号量（单槽上限 `15`）。若微核硬编码物理槽号，并发交叠的不同管道对（如 `TMA_LD->VEC` 与 `MXU->PPU`）必然互相误唤醒。因此所有 `3.1` 微核严禁引用物理 `EVT` 号，只发射局部虚拟令牌 `local_evt(0..k-1)`，满足 `intra_event_count <= 16` 且块内严格 `#SET == #WAIT`，交由 `3.2c` 全 16 槽干涉图统一着色。
2. **跨 BG 双槽分摊与 `@AGU pp_xor` 充要无混叠定理**：`BufferDemand.pong_bank_group` 允许将 Ping 与 Pong 槽分摊至不同 BG（单 BG 仅计单槽行数），解除旧版同 BG `2×` 封顶对 `32–64 KB` 宏块的误杀。设起始行 $a = \text{base\_line}$、末行 $b = a + L - 1$（$L \ge 1, p = \text{pp\_xor} > 0$），硬件异或寻址连续无折返且零混叠的充要条件为：

$$(a \oplus b) < (p \mathbin{\&} (-p)), \qquad \max(a,\, a \oplus p) + L \le L_{\max}$$

其中：
- $a, b$ 分别为单槽起止行号，$L$ 为单槽行数 `line_count`；
- $p \mathbin{\&} (-p)$ 为掩码 `pp_xor` 的最低置位比特；
- $L_{\max}$ 为目标 SKU 的 L1 总行数上限（`256 KB` 档为 `8,192`）。

该判据拦截端点合法但内部重叠的反例（如 `a=0, L=5, p=2` 使 Ping `{0..4}` 与 Pong `{2,3,0,1,6}` 重叠 4 行），原生解锁全部 6 种跨 BG 配对（如 `BG1 0x0800 <-> BG2 0x1000, pp_xor=0x1800`）。分配层 `L1Slice` 强制规范序 `a < (a ^ p)`，指令层稳态消费者 `@AGU` 允许 180° 异相以 `a ^ p` 起步。

3. **边界与尾块填充双轨隔离**：`Conv2D / DWConv / GEMM` 尾块与空间越界代表实数 `0.0`，硬件填充 `CSR_TMA_LD_SHAPE.pad_val[7:0]` 必须写入 `act_zp & 0xFF`（消除 `-act_zp * sum(W_pad)` 偏置）；`MaxPool2d` 越界严禁复用 `act_zp`，必须通过 `pad_val_override` 写入量化域下界 `q_min`（`INT8: 0x80` / `UINT8: 0x00`）。

### 3.3 前置校验流水线与 12 个 `KernelValidationError` 错误码

在 `query_tactics()` 过滤及 `emit_segment(spec)` 返回前，公共校验器与算子私有校验按“算子注册与形状/精度 → L1/ACC/LUT 界限与非重叠 → `pp_xor` 充要式与跨 BG 一致性 → `intra_event_count <= 16` 与 `#SET == #WAIT`”四步拦截非法输入，避免带病指令进入下游 `3.2c` 链接器或逃逸至硬件触发不可恢复故障。表 3-1 按“稳定机器错误码 → 精准触发边界 → 可执行修复建议”三列冻结全部 12 个标准 `KernelValidationError` 错误码，使研发、调度器与独立测试盲测套件共享统一异常契约。例如，当 `conv2d_int8` 传入 `out_pix_cnt = 129`（超出硬件 `CSR_IM2COL_TILE` 7-bit 上限 `128`）时，微核入口立即抛出 `E_KRN_CSR_RANGE_ERR`，无需等待静态门禁或硬件仿真阶段才暴露越界。

**表 3-1：`KernelValidationError` 12 个标准错误码全集**

| 错误码 | 触发条件与精准定义（含视觉 6 族增量校验） | 修复建议 |
| :--- | :--- | :--- |
| `E_KRN_ACC_OOB` | `m_tiles * n_tiles > 16` 或累加 Bank 越界 | 缩小 `m_tile / n_tile` 或分块累加 |
| `E_KRN_AGU_INVALID` | `AGU_SLOTS > 8`、步进非法或 `k_chunks=2` 误启硬件循环 | 核对 8 槽预算与 `k_chunks` 分流规则 |
| `E_KRN_BUF_MISSING` | 非 `optional` 角色未在 `tensor_bindings` 提供，或缺失 `lut_const_id` | 补齐缺失角色绑定或 LUT 常量标识 |
| `E_KRN_CSR_RANGE_ERR` | `CSR` 字段越界（`pad_val`、`out_pix_cnt > 128`、`ic_tile_bytes > 256`、`scale <= 0` 或 `align_corners && half_pixel`） | 裁剪单块尺寸并检查位段与互斥约束 |
| `E_KRN_DTYPE_UNSUPPORTED` | `dtype` 不在 `supported_dtypes` 内，或 `FP16` 误用 `0x4` / `scale_is_fp16=0` | 改用合法数据类型并核对 `FP16=0x8` |
| `E_KRN_EVENT_INVALID` | `intra_event_count > 16`、非法事件号、`#SET != #WAIT` 或缺 `TMA_LD->VEC` LUT 同步 | 精简局部令牌并补齐跨管线同步配对 |
| `E_KRN_EXT_BASE_INVALID` | DDR 基址未满足 AXI 对齐、`base_id` 越界或 `fmap_ext_off32` 负值 | 对齐外部基址与偏移 |
| `E_KRN_L1_OOB_OR_OVERLAP` | L1 / `LUT_SRAM (>0xE07F)` 越界、`pp_xor` 混叠、`TMA_RESIZE` `src/dst` 重叠或 `VEC_CAST` 不等宽原地覆写 | 重选非重叠槽位或切异组 BG |
| `E_KRN_L1_SIZE_SHORT` | `L1Slice.line_count` 小于当前块含 `halo` 的最小需求 | 扩大分配行数或缩减空间切块 |
| `E_KRN_PP_REQUIRED` | 启用双缓冲但未提供合法 `pp_xor / pong_bank_group` | 补齐乒乓翻转掩码与异组编号 |
| `E_KRN_SHAPE_INVALID` | 维度 `<= 0`、秩不匹配、`ow_start >= out_w` 或 `DWConv groups != C` | 过滤非法张量或修正核属性 |
| `E_KRN_UNSUPPORTED_OP` | `op_kind`（含别名解析后）未在 `registry.py` 注册 | 注册对应 `OpFamily` |

### 3.4 本章结论

- 统一 `TensorBinding`、`SyncAnchor` 与三大静态不变量把并发安全、无混叠双缓冲和双轨边界填充收口为可自动断言的硬规则。
- 12 个稳定 `KernelValidationError` 覆盖全部 P1 与视觉 6 族非法边界，确保畸形配置在微核发射出口即被拦截。

---

## 4. P1 基础算子与 `Phase 2A-2` 视觉 CNN 6 大算子族 L3 微核详设

**本层目标**：在保持 P1 四大算子族规格连续性的同时，从第一性原理完成 6 大视觉 CNN 算子族的 L3 微核详细设计、量化 MFU 论证与逐步数值算例走查，实现 `ResNet-18` 与 `YOLOv8s INT8` 全 NPU 零中途 CPU 回退。

### 4.1 P1 四大基础 `OpFamily` 规格

P1 四大基础算子族实现于 `sw/kernels/gemm_int8.py` 与 `sw/kernels/vec_p1.py`，均实现 5 项白盒契约、`local_evt` 虚拟事件与 `SyncAnchor` 发射（表 4-1）。

**表 4-1：P1 四大基础 `OpFamily` 规格**

| `op_kind` / 类名 | 所属文件 | 管线与 `ACC` | `PPU` 融合与 `CSR` 约束 | 虚拟事件数 |
| :--- | :--- | :--- | :--- | :---: |
| `gemm_int8` / `GemmInt8Kernel` | `gemm_int8.py` | `TMA_LD->MXU->PPU->TMA_ST`（用 `ACC`） | 融合 `Bias/Requant/Act/ResAdd`（Option A，`CSR_POSTOP[37]` 控残差） | 2–4 个 |
| `bias_add_int8` / `BiasAddInt8Kernel` | `vec_p1.py` | `TMA_LD->VEC->TMA_ST`（不用 `ACC`） | 优先由 `gemm_int8` `PPU` 吸收；独立走 `VEC_ADD` | 2 个 |
| `relu_int8` / `ReluInt8Kernel` | `vec_p1.py` | `TMA_LD->VEC->TMA_ST`（不用 `ACC`） | 独立按 `relu_zp` 执行 `VEC_MAX` 有符号截断 | 2 个 |
| `residual_add_int8` / `ResidualAddInt8Kernel` | `vec_p1.py` | `TMA_LD->VEC->TMA_ST`（不用 `ACC`） | 独立双输入 `VEC_ADD(sat_en=1)` | 2–3 个 |

### 4.2 `gemm_int8` 核心机理专图、`k_chunks` 分流与两个逐步数值算例

**本节要解决的问题**：讲透 `gemm_int8` 的 6D 分形落位、跨 BG 180° 异相乒乓及 `k_chunks ∈ {1, 2, >=3}` 互斥发射边界（输入：`(M, K, N)` 宏块与 `act_zp`；输出：零竞争指令流与 `SyncAnchor`）。

图 4-1 串联了单 BG 误杀、尾块补零偏置、硬编码 `EVT` 串扰三大痛点及其破局机制与 `k_chunks = 3` 五管道并发时间轴。

![GEMM 分形切块、跨 BG 180° 异相乒乓与虚拟事件时间轴](../../../docs/assets/kernel_gemm_pingpong_timeline.svg)

**图 4-1：GEMM 分形切块、跨 BG 180° 异相乒乓与虚拟事件时间轴（`docs/assets/kernel_gemm_pingpong_timeline.svg`）。**

**`k_chunks` 三分支严格互斥发射规则**（对齐 [3.2 总设 §4.2](../../compiler/docs/3.2_compiler_overview_lld.md#42-调度绑定异或乒乓与控制流下沉契约schedule_irpy) 待联合核对边界）：
1. **`k_chunks == 1`**：单块直通，关闭 `pp_xor`，不发射 `AGU_INIT / LOOP_BEGIN / LOOP_END`。
2. **`k_chunks == 2`（免 `@AGU` 静态 2 步展开，与硬件循环严格互斥）**：开启 `pp_xor` 双槽乒乓，显式展开 `chunk 0 -> L1_PING (acc_en=0)` 与 `chunk 1 -> L1_PONG (acc_en=1)`，**严禁发射 `LOOP_BEGIN(cnt=0)` 或 `@AGU` 配置指令**，免除 8–10 条循环配置指令税。
3. **`k_chunks >= 3`**：按“Prologue 预取 `chunk 0` → Peel Iter 0（预取 `chunk 1` + `MXU acc_en=0`）→ 180° 异相 `AGU_INIT` → `LOOP_BEGIN(cnt = k_chunks - 2)`（保证 `cnt >= 1`）→ Epilogue 奇偶选槽收口”发射。

**算例 1（单块 L1 级联）**：
- **目的**：验证 6D 分形坐标落位、`T_MXU` 闭式拍数与 `already_loaded=True` 跳过搬入行为。
- **计算**：`(M=16, K=64, N=64)`、`k_chunks=1`（`m_t=1, k_t=8, n_t=4`）运行于 `GEN1_4T`（`F_K=1`）。`A`（行主序）占 `16 × 2 = 32 L` 驻 `BG0 0x0000`；`B`（6D 分形）占 `8 × 4 × 4 = 128 L`（跨步 `+16 L`，低 2 位 `2'b00`）载入 `BG1 0x0800`；`ACC` 占 `1 × 4 = 4 <= 16` 槽。权重 `(k=19, n=37)` 对应 `k_sub=2, k0=3, n_sub=2, n0=5`，得 `line_off = (2×4 + 2)×4 + (3 >> 1) = 41`（绝对行 `0x0829`）、`byte_off = (3 & 1)×16 + 5 = 21`。首块 `acc_en=0` 得 `T_MXU = 4 + 8 + 3×max(8, 16) + 16 + 3 + 2 = 81 cyc`。
- **结论**：因 `A` 已驻留（`already_loaded=True`），微核零 `TMA_LOAD_2D` 搬入 `A`，仅导出 `SyncAnchor("l1_read_start"/"l1_read_end", "MXU", "act")`。

**算例 2（多 K 块 + 非整除尾块 `act_zp` 填充）**：
- **目的**：验证 `act_zp` 尾块填充、跨 BG `pp_xor` 充要式与 180° 异相 `@AGU` 事件守恒。
- **计算**：`(M=13, K=192, N=25)`、`k_tile=64, k_chunks=3`（`m_t=1, k_t=8, n_t=2`）、`act_zp = -12`。
  1. 写 `CSR_TMA_LD_SHAPE.pad_val[7:0] = (-12 & 0xFF) = 0xF4`，消除 `-act_zp * sum(W_tail)` 偏置。
  2. `B`（单槽 `64 L = 0x40`）跨组分配于 `BG1 0x0800 <-> BG3 0x1800`（`pp_xor = 0x1000`），得 `a = 0x0800, b = 0x083F`，满足 `(a ^ b) = 63 < (0x1000 & -0x1000) = 4096`；`A`（单槽 `32 L`）分跨 `BG0 0x0000 <-> BG2 0x1000`（`31 < 4096`）。
  3. 发射序列：Prologue 载 `chunk 0 -> PING`（`SET raw#1`）；Peel 预取 `chunk 1 -> PONG`（`SET raw#2`，计数 `<= 2` 绝不溢出）并 `WAIT raw#1` 后执行 `MXU(PING, acc_en=0)`（`49 cyc`，`SET war#1`）；Peel 后、`LOOP_BEGIN(cnt=1)` 前执行 180° 异相 `AGU_INIT`（`@AGU_prod = PING` 载 `chunk 2`，`@AGU_cons = PONG` 算 `chunk 1` 耗 `80 cyc`）；退出循环后按奇偶选取 `last_slot = PING`（`k_chunks % 2 == 1`）累加 `chunk 2`（`80 cyc`）并 `WAIT war#2` 排空。
- **结论**：全程严格满足 `#SET(raw) = 3 == #WAIT(raw) = 3` 与 `#SET(war) = 2 == #WAIT(war) = 2`，零信号量残留。

**本节结论**：`k_chunks = 2` 静态展开与 `k_chunks >= 3` 异相循环严格互斥，杜绝 `cnt = 0` 空循环指令风险。

### 4.3 P1 向量算子流水与视觉 CNN 6 大算子族全景总览

**本节要解决的问题**：梳理 `ResNet-18` 与 `YOLOv8s INT8` 的算子构成，并从硬件算术密度与数据复用率出发，讲清为何将视觉 CNN 划分为 6 大算子族并正交分派至 5 条异步执行管道（输入：视觉计算图算子集合；输出：6 族 `OpFamily` 到 5 管道的职责划分表）。

P1 向量算子（`bias_add_int8 / relu_int8 / residual_add_int8`）均以 32 B 行对齐流式执行，开启 `cascadable_in / cascadable_out` 时原地消费上游 `PPU` 输出跳过 DDR 往返。

进入端侧视觉 CNN（`ResNet-18` 与 `YOLOv8s INT8`）后，全网算子按计算复用特征天然分为四类：其一，占 `YOLOv8s` 算力 `92%+` 的密集 `3×3 / 1×1` 卷积具备极高权重与输入复用率，通过 `TMA_LOAD_IM2COL` 随路展开直喂 `2,048 MAC` `MXU` 与 `PPU`，零专用卷积阵列面积税（`0.2%–4%` vs. `15%–25%`）；其二，`DWConv`（`groups == C`）与 `MaxPool2d` 缺乏跨通道乘加复用，硬塞入 `MXU` 会空置 `15/16` 列，故统一由 `TMA_LOAD_IM2COL(out_layout=1)` 平铺后交 `VEC` 管道执行；其三，`YOLOv8s` 约 `12M` 次 `SiLU` 非线性激活由 `4 KB LUT_SRAM + VEC_SFU` 以 `0-ULP`、`8 elems/cyc` 承接，免除提前引入 `~150 kGE` 浮点超越硬件；其四，`Resize` 与 `Concat` 属纯地址重排与数据搬运，分别落入 `Pipe 0 (TMA_RESIZE)` 与 `Pipe 1 (TMA_COPY_L1 / 零拷贝逻辑视图)`，绝不挤占 `MXU / VEC` 计算周期。

据此，本详设新增注册 **6 大视觉 CNN `OpFamily`**，全部映射至 `Phase 2A-2` 24 条活性原语（`CSU_CAP_MASK_LO = 0x21`，`CAP_INT8 | CAP_IM2COL`），如图 4-2 与表 4-2 所示。

```mermaid
flowchart LR
    CONV["conv2d_int8\nIm2Col(0)+MXU+PPU"]
    DW["dwconv_int8\nIm2Col(1)+CAST+FMA32"]
    POOL["maxpool2d_int8\nIm2Col(1,q_min)+VMAX"]
    RES["resize_int8\nTMA_RESIZE Q16.16"]
    LUT["silu_lut_int8\nLUT_SRAM+VEC_SFU(8..15)"]
    CAT["concat_int8\nTMA_COPY_L1/跨步视图"]
    P0["Pipe 0: TMA_LD"]
    P1["Pipe 1: TMA_ST"]
    P2["Pipe 2: MXU"]
    P3["Pipe 3: PPU"]
    P4["Pipe 4: VEC/SFU"]
    CONV --> P0 & P2 & P3
    DW --> P0 & P4
    POOL --> P0 & P4
    RES --> P0
    LUT --> P0 & P4
    CAT --> P1
```

**图 4-2：视觉 CNN 6 大算子族（`OpFamily`）到核内 5 条异步执行管道的硬件映射全景图。**

**表 4-2：视觉 CNN 6 大 `OpFamily` 核心契约与硬件原语总览（全字段契约卡见附录 A 表 A-2）**

| 规范 `op_kind`（短别名） | 目标负载与核心痛点 | 冻结执行管道与核心原语 | 边界填充与关键不变量 |
| :--- | :--- | :--- | :--- |
| **`conv2d_int8`**（`conv2d`） | `YOLOv8s` / `ResNet-18` 92%+ 算力主体；`Im2Col` `9×` 流量膨胀 | `TMA_LOAD_IM2COL(out_layout=0)` → `MXU_GEMM` → `PPU_STORE(0x0/0x1/0x8)`（`1×1,s=1,p=0` 降级 `TMA_LOAD_2D`） | 1. `pad_val = act_zp & 0xFF`<br>2. `kh*kw*ic_tile_bytes <= 256` 贴合 `4 KB IBUF_A`<br>3. 严守 Option A 残差拆分 |
| **`dwconv_int8`**（`dwconv`） | MobileNet / 视觉头深度卷积；`3×3` 累加达 `±147,456` 爆 `INT16` | `TMA_LOAD_IM2COL(out_layout=1)` → `VEC_CAST(→INT32)` → `VEC_FMA(INT32, sat_en=1)` → 偏置/转换输出 | 1. `pad_val = act_zp & 0xFF`<br>2. 强制 `INT32`（硬件 `INT64` 融合）累加<br>3. `uses_acc = False` |
| **`maxpool2d_int8`**（`maxpool2d`） | `YOLOv8s` SPPF 3 级 `5×5` 池化；误填 `act_zp` 踩坏全负窗 | Tier-1：`TMA_LOAD_IM2COL(out_layout=1)` + `VEC_MAX` 归约树；Tier-2（`5×5`）：L1 可分离 `1×5` + `5×1` `VEC_MAX` | 1. 强制 **`pad_val = q_min`**（`0x80` / `0x00`）<br>2. 输出 `(s, z)` 与输入恒等，SPPF 零重缩放 |
| **`resize_int8`**（`resize`） | `YOLOv8s` PAN-FPN 2× Nearest 上采样；同区原地覆盖损坏源数据 | `MOVI(scale_sreg)` + `TMA_RESIZE(mode=0 Nearest / 1 Bilinear Q16.16)`（挂 `Pipe 0` 与 `TMA_ST` 并发） | 1. `l1_src` 与 `l1_dst` 严格非重叠（跨 BG）<br>2. 禁 `align_corners=1 && half_pixel` |
| **`silu_lut_int8`**（`vec_sfu_lut`） | `YOLOv8s` ~12M 次 `SiLU` 与异尺度重缩放；浮点 SFU 面积过高 | `TMA_LOAD_2D(0xE000+b*16, base6)` → `TMA_LD->VEC` 同步 → `VEC_SFU(INT8/UINT8, 8+b)` | 1. 256-entry `0-ULP` 直查，`8 elems/cyc`<br>2. 8-Bank 跨层常驻，`lut_already_loaded` 零重装 |
| **`concat_int8`**（`concat`） | SPPF 4 路与 PAN-FPN 跨尺度通道拼接；避免冗余搬运与计算 | 零拷贝逻辑视图（上游跨步写 DDR） / `TMA_COPY_L1(mode_2d=1)` / 跨步 `TMA_LOAD_2D + TMA_STORE_2D` | 1. 严格零计算，`axis = 3 (NHWC)`<br>2. 异尺度分支由前端预插 `silu_lut_int8` 对齐 |

**本节结论**：按复用密度与数据形态将视觉 6 族正交分配至 5 条管道，在零专用卷积/池化死硅的前提下打通了 `ResNet-18` 与 `YOLOv8s` 全图 NPU 零中途 CPU 回退。

### 4.4 `conv2d_int8`：隐式 `Im2Col`、跨 BG 权重常驻与 `YOLOv8s` `MFU >= 55%` 详设

#### 4.4.1 目标、硬件通路与 `1×1` 降级边界

**本节要解决的问题**：在不消耗专用 2D 卷积硬件面积的前提下，设计兼顾任意 `4D NHWC` 卷积保底与 `YOLOv8s` 热点层 `MFU >= 55%` 的 `conv2d_int8` 微核（输入：4D `NHWC` 特征图、`6D` 分形权重、双零点与可选偏置/残差；输出：4D `NHWC` `INT8 / UINT8 / FP16` 特征图与 `SyncAnchor`）。

- **`1×1, s=1, p=0, d=1` 零膨胀快路径**：当核尺寸 `1×1` 且无步幅空洞填充时，`Conv2D` 数学上严格退化为 `[H*W, C_in] × [C_in, C_out]` 矩阵乘。微核直接改发 `TMA_LOAD_2D` 绕过 `TMA_LOAD_IM2COL`，免除滑窗地址生成与空间重叠流量放大。
- **通用 `Conv2D` 随路 `Im2Col` 主路径**：
  1. `CFG_SETI` 配置 `CSR_TMA_LD_STRIDE[47:16] = fmap_ext_off32`、`CSR_TMA_LD_SHAPE.pad_val[7:0] = act_zp & 0xFF`、`CSR_IM2COL_FMAP (0x1B)`、`CSR_IM2COL_KERNEL (0x1C)`（`val-1` 编码）与 `CSR_IM2COL_TILE (0x1D)`（`out_w, oh_start, ow_start, out_pix_cnt_m1 <= 127, ic_tile_bytes_m1 <= 255`）。
  2. `TMA_LOAD_IM2COL(base_id, pad_en=1, out_layout=0, dst=@AGU_a, src0=@AGU_oh, src1=@AGU_ic)` 无除法滚动展开 `out_pix_cnt` 个输出像素，直接输出 32 B 行对齐的 `[M_t, K_slice]` 矩阵块供 `MXU_GEMM` 零转置消费（注：`out_layout = 0` 服务 `conv2d_int8`，`out_layout = 1` 服务 `dwconv_int8` 与 `maxpool2d_int8`）。
  3. `MXU_GEMM(acc_en=0/1)` 累加至双体 `ACC`，再经 `PPU_STORE(out_dtype ∈ {INT8=0x0, UINT8=0x1, FP16=0x8})` 融合写回 `L1`。当 `out_dtype = FP16 (0x8)` 时，前置校验强锁 `CSR_QUANT.scale_is_fp16 = 1 && shift_amt = 0`、`eff_stride = N_tiles` 行（`32 B` 整行写回 `WSTRB = 32'hFFFF_FFFF`）。

#### 4.4.2 3×3 权重常驻（`OPT-I2-L1-XBG`）、大空间 `halo` 分块与 `YOLOv8s` `MFU >= 55%` 量化论证

为什么朴素 `Im2Col` 分块会在 `YOLOv8s` 上跌破 `55%` MFU？以 `YOLOv8s` P3 Bottleneck `3×3 Conv2D`（`80×80×128 -> 80×80×128, s=1, p=1`，等效 $M = 6{,}400, K_{\text{eff}} = 1{,}152, N = 128$，权重 `144 KB`，`1.887 GOps`，`GEN1_4T` 理想 $T_{\text{comp, ideal}} = 460{,}800\text{ cyc}$，拐点 $I_{\text{ridge}} = 128\text{ Ops/B}$、`55%` MFU 最低门槛 `70.4 Ops/B`）为例：`TMA_LOAD_IM2COL` 单遍展开全部 `6,400` 像素即产生 `7.03 MB` DDR 读流量（原始 `800 KB` 特征图的 `9×` 空间滑窗重叠）。一旦单 BG `64 KB` 限制迫使 `N` 维拆成 4 遍重读，DDR 流量立刻暴增至 `30.46 MB`（`OI = 62.0 < 70.4`），MFU 跌至 `44.7%`。

**破局机制（图 4-3 + 表 4-3）**：Tier-2 策略 `conv2d_xbg_32x128x256` 联立四项物理边界——① 取 `M_t = 32, N_t = 128` 恰好填满单体 `16 KB ACC`（`32 × 128 × 4 B = 16 KB`），`N` 维 **仅 1 遍**；② 利用 `OPT-I2-L1-XBG` 将 `144 KB` 权重按 `K` 切片拆为多份 `<= 32 KB` 分片，跨 `BG1 (64 KB) + BG2 (64 KB) + BG3 (16 KB)` 全量常驻 L1（`200` 个 `M` 块零重读权重）；③ 每一 `K` 切片严格满足 $K_{\text{slice}} = k_h \cdot k_w \cdot \text{ic\_tile\_bytes} \le 256$（贴合 `4 KB IBUF_A` 零跨列驱逐，见下文 `ic_tile_bytes` 整除规则）；④ `BG0` 放输入 `A` 双缓冲，`BG3` 剩余 `48 KB` 放输出双缓冲（`8 KB`）、`SiLU` 暂存（`8 KB`）与逐通道参数（`1 KB`），四组并行错峰将 L1 冲突压至 `< 5%`。

```mermaid
flowchart TB
    subgraph L1["256 KB L1 跨 BG 权重常驻排布 (OPT-I2-L1-XBG)"]
      BG0["BG0: Im2Col A 双缓冲 16 KB\n0x0000 <-> 0x0200"]
      BG1["BG1: 6D 权重切片 0..1\n常驻 64 KB (零重读)"]
      BG2["BG2: 6D 权重切片 2..3\n常驻 64 KB (N 维单遍)"]
      BG3["BG3: 尾权重16K+输出8K\nSiLU 8K+参数 1K"]
    end
    BG0 --> MXU["MXU 16x8x16 + 4 KB IBUF_A\nK_slice<=256 零驱逐"]
    BG1 & BG2 & BG3 --> MXU
    MXU --> ACC["双体 ACC 2x16 KB\nM_t=32 x N_t=128 满载"]
    ACC --> PPU["PPU_STORE -> BG3 输出"]
```

**图 4-3：`conv2d_int8` 在 `YOLOv8s` P3 `3×3` 热点层上的 `OPT-I2-L1-XBG` 跨 BG 权重常驻与无冲突空间排布机理图。**

**表 4-3：`YOLOv8s` P3 `3×3 Conv2D (80×80×128 -> 80×80×128)` 四种调度策略量化对比（对齐 [算法规格 §4](../../../docs/algo_to_arch_optimization.md#4-phase-2a-2-视觉-cnn-映射int8-lut-量化与-roofline-冻结规格)）**

| 调度策略 | 分块与 L1 权重驻留方式 | 片外总 DDR 流量 | 实效 `OI`（`Ops/B`） | `T_mem`（`cyc`） | 估算实效 `MFU` 与门禁判定 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 策略 1：无权重常驻 | `(16, 64, 128)`，`N` 2 遍，权重随 `400` 块重读 | `74.55 MB` | `25.3` | `2,329,632` | 带宽受限，上限 **`19.8%`**（不达标） |
| 策略 2：单 BG `64 KB` 常驻 | `(64, 32, 256)`，`36 KB` 驻单 BG，`N` **4 遍** | `30.46 MB` | `62.0` | `951,840` | 叠 `8.32%` 单 BG 冲突约 **`44.7%`**（不达标） |
| 策略 3：双遍跨 BG 常驻 | `(64, 64, 256)`，`72 KB` 驻 `BG1+BG2`，`N` **2 遍** | `15.71 MB` | `120.1` | `491,040` | 贴近拐点，实效约 **`65%–70%`**（达标） |
| **策略 4：Tier-2 单遍跨 BG 常驻** | **`(32, 128, K_slice<=256)`**，`144 KB` 跨 `BG1/2/3` 常驻，`N` **1 遍** | **`8.34 MB`** | **`226.3`** | **`260,640`** | `T_mem` 100% 隐藏，实效 **`73.9%` (`3.03 TOPS`)**（优胜） |

**微架构 L3 实现细化：`TMA_LOAD_IM2COL` 通道切片整除规则与 `halo` 空间分块**：
1. **`ic_tile_bytes` 与 `4 KB IBUF_A` 对齐公式**：因单条 `TMA_LOAD_IM2COL` 总是同步展开全部 `kh * kw` 个抽头，单次展开行宽为 $K_{\text{slice}} = k_h \cdot k_w \cdot \text{ic\_tile\_bytes}$。为同时满足 `IBUF_A` 零驱逐（$K_{\text{slice}} \le 256$）与零 `K0 = 8` 内部填零浪费（$\text{ic\_tile\_bytes} \bmod 8 = 0$，当 $C_{\text{in}} \ge 8$），微核按闭式规则选取通道切片宽：
   $$\text{ic\_tile\_bytes} \le \left\lfloor \frac{256}{8 \cdot k_h \cdot k_w} \right\rfloor \times 8$$
   对 `3×3`（`9` 抽头），上限为 `24 B`（`K_slice = 216 B = 27 K_tiles`，`C_in = 128` 拆为 `5×24 + 1×8` 共 `6` 切片，全段 `<= 256` 且零内部通道填零；若追求零尾块剥离的均匀循环，亦可选 `ic_tile_bytes = 16 B`，得 `8` 个均匀切片 `K_slice = 144 B = 18 K_tiles`，单片权重 `18 KB` 合计精确 `144 KB`）。上述 `5–6` 切片实测周期紧贴宏模型理论值 `623,930 cyc`（`598,000 cyc MXU` + `20,930 cyc` `3.5%` 冲突 + `5,000 cyc` 首尾与 LUT 预载，单层 **`MFU = 73.9%`**）。
2. **大空间特征图 `halo` 条带分块（跨层片上级联）**：当大分辨率特征图（如 `640×640` Stem 或 `160×160` P2）无法整帧留驻 L1 时，`conv2d_int8` 通过 `TensorShapeSpec.halo = {"H": (r_t, r_b)}`（其中单层 `3×3, d=1` 对应 `(1, 1)`）与 `OpTrait.cascadable_strip_axes = ("H",)` 声明空间重叠带。外层按输出行带步进（`SRC0 = oh_off` 绑 `@AGU` 自动步进），由 `3.2b` 为相邻条带保留底行 halo 或由 `TMA_LOAD_IM2COL` 直接从 DDR 特征图窗口按无除法坐标 `(oh_start + oh_off, ow_start)` 读取，零软件拼图拷贝。
3. **整网 `YOLOv8s` 达成 `MFU >= 55%` 闭环**：占算力 `92%+` 的 P3/P4 `3×3`（`73.9%`）与 `1×1`（`80×80×256->128` 达 **`84.5%`**、`80×80×128->128` 达 **`83.1%`**）热点层经跨 BG 权重常驻后稳居 `70%–85%`；如实扣减首层 Stem（`C_in = 3` 补齐）、P5 `20×20×512`（`2.25 MB` 权重流式分块加载）及 `SiLU / SPPF / Resize / Concat` 约 `8%–12%` 未完全隐藏的非矩阵尾延迟，整网 `YOLOv8s INT8` 有效算力稳落 **`2.38–2.79 TOPS`（整网 `MFU = 58%–68%`）**，稳定高于 `55%` 门禁。

#### 4.4.3 残差融合顺序硬护栏：`ResNet-18` Option A 拆分 vs. `YOLOv8s` 残差

硬件 `PPU_STORE` 冻结为 **Option A（Stage 4 `Act` 严格先于 Stage 5 `ResAdd`）**，仅在数学等价于 `Act(Conv) + x` 时才可单遍融合。两类典型视觉残差块的微核发射差异必须严格隔离：

- **`ResNet-18`（先残差加后 ReLU：`ReLU(Conv2(x) + x)`）**：**严禁**发射单遍 `PPU_STORE(res_add_en=1, act=RELU)`。数值反例：设卷积后处理值 `q = -10`、残差 `x = +3`、零点 `zp = 0`，正确数学结果为 `ReLU(-10 + 3) = 0`，而 Option A 单遍会错算为 `ReLU(-10) + 3 = +3`（误差 `3 ULP`）。微核层必须拆分为两步：
  1. `PPU_STORE(res_add_en=1, act=NONE)` 将 `Conv2(x) + x` 写回 L1 `BG2`；
  2. `SET_EVENT(PPU, local_evt_p) -> WAIT_EVENT(VEC, local_evt_p) -> VEC_MAX(dst=l1_out, src0=l1_out, src1=S_relu_zp, dtype=INT8/UINT8)` 原地完成 ReLU 截断（或经 `VEC_SFU(LUT_ReLU)` 同步重缩放）。
- **`YOLOv8s Bottleneck`（先 `SiLU` 后残差加：`x + SiLU(Conv2(SiLU(Conv1(x))))`）**：`SiLU` 位于残差加之前且由 `VEC_SFU(LUT)` 执行，因此 `Conv2` 必须发射 `PPU_STORE(res_add_en=0, act=NONE)` 写回 L1 → `silu_lut_int8`（`VEC_SFU` 查 256-entry `SiLU` 表）→ 量化对齐残差加（同 `(s, z)` 走 `VEC_ADD(sat_en=1)`，异尺度先过仿射重缩放 LUT）。

**本节结论**：`conv2d_int8` 以 `OPT-I2-L1-XBG` 跨 BG 权重常驻和 `kh*kw*ic_tile_bytes <= 256` 通道切片锁定 `YOLOv8s` 整网 `MFU = 58%–68%`，并以显式两步拆分守住 `ResNet-18` 与 `YOLOv8s` 残差数值精确性。

---

### 4.5 `dwconv_int8`：强制 `INT32` 累加防溢出微核与指令模板

#### 4.5.1 目标与强制 `INT32` 累加的第一性原理

**本节要解决的问题**：为深度可分离卷积（`groups == C_in == C_out`）设计无专用硬件、零累加溢出的 `VEC` 管道微核（输入：4D `NHWC` 输入、`[kh*kw, C]` 权重与 `INT32` 有效偏置；输出：4D `NHWC` 输出特征图）。

- **为何严禁 `INT8` 或 `INT16` 累加**：对 `INT8` 激活与权重，单抽头乘积范围即达 `[-16,256, +16,384]`；`3×3`（9 抽头）理论累加极值达 **`±147,456`**，`5×5`（25 抽头）达 **`±409,600`**，均远超 `INT16` 有符号上限 `32,767`。若强用 `INT16` 累加，在离群通道将产生不可逆截断失真。
- **硬件防溢出保障**：依据 [ISA §5.28](../../../arch/specs/npu_isa_v1.md#528-vec_fma)，`VEC_FMA(dtype=INT32, sat_en=1)` 在有符号 **`INT64`** 中间位宽计算 `a * b + c`（数学极值 `[-2^62, 2^62 + 2^31 - 1]` 严格不溢出），最终饱和回写 `INT32`，直至 `16×16` 大核仍保留 `512×` 裕度。

#### 4.5.2 3×3 DWConv L1 切片排布、指令模板与逐步数值算例

由于 `vector_top` 的 `row_bcast_en = 1` 仅支持“一维列向量逐行广播”（而非一维行向量跨行广播，见 [2.1c 详设 表 5-2](../../../rtl/docs/2.1c_mxu_ppu_vec_lld.md)），为避免在 L1 中把权重复制 `out_pix_cnt` 份浪费片上容量，微核采用**“外层遍历抽头 `t = 0..kh*kw-1` + 单指令整块 `VEC_CAST(→INT32)` + 内层 `@AGU` 像素循环单行 `VEC_FMA(rows=1, vec_len=C_t)`”**两级硬件循环模板（仅占 `4` 槽 `@AGU <= 8`、`2` 级 `HW_LOOP <= 4`），如图 4-4 所示。

```mermaid
flowchart LR
    DDR["DDR NHWC 输入\nTMA_LOAD_IM2COL(out_layout=1)"] --> BG0["BG0: Im2Col Flat\n[9, out_pix, C_t] INT8"]
    W["DDR 权重(预扩INT32)\n+ 偏置 b_eff INT32"] --> BG1["BG1: w_i32 [9, C_t]\n+ bias_i32 [C_t]"]
    BG0 -- "VEC_CAST(INT8->INT32)\n整块 rows=out_pix" --> BG3["BG3: x_i32 暂存\n[out_pix, C_t] INT32"]
    BG1 & BG3 -- "内层像素循环\nVEC_FMA(INT32,sat=1)" --> BG2["BG2: acc_i32 原地累加\n[out_pix, C_t] INT32"]
    BG2 -- "VEC_CAST / VEC_SFU\n(Iter-2B接VEC_QUANT)" --> OUT["L1 输出 / TMA_STORE_2D"]
```

**图 4-4：`dwconv_int8` 3×3 微核四 BG 隔离 L1 切片与 `VEC_CAST -> VEC_FMA(INT32)` 块内流水闭环图。**

**3×3 DWConv 逐步数值算例与指令模板**：
- **目的**：验证 `H=16, W=16, C=32, k=3×3, s=1, p=1`、`act_zp = -5`、`out_pix_cnt = 16, ic_tile_bytes = 32` 单块的 L1 空间账本、跨 BG 零自碰撞排布与发射序列。
- **计算**：
  1. **L1 切片账本（总计 `312 L = 9.75 KB`）**：`BG0` 存 `Im2Col Flat` 展开 `[9, 16, 32]` 占 `9 × 16 × 1 = 144 L`（`4.5 KB`）；`BG1` 存离线预扩为 `INT32` 的权重 `w_i32[9, 32]`（`9 × 4 = 36 L`）与 `bias_i32[32]`（`4 L`）；`BG2` 存 `acc_i32[16, 32]`（`16 × 4 = 64 L`）；`BG3` 存单抽头宽化暂存 `x_i32[16, 32]`（`64 L`，严格异组于 `BG0` 以满足 `VEC_CAST` 不等宽禁止原地覆盖约束）。
  2. **核心发射模板**：
     ```python
     seg.emit(CFG_SETI(CSR_TMA_LD_SHAPE, pad_val=act_zp & 0xFF))  # pad_val = 0xFB (-5)
     seg.emit(TMA_LOAD_IM2COL(out_layout=1, pad_en=1, dst=BG0_IM2COL, src0=oh_off, src1=ic_off))
     seg.emit(TMA_LOAD_2D(dst=BG1_W_I32_AND_BIAS))  # 载入 w_i32[9,32] + bias_i32[32]
     seg.emit(SET_EVENT(local_evt_ld, src="TMA_LD")); seg.emit(WAIT_EVENT(local_evt_ld, dst="VEC"))
     # 初始化 acc_i32[0..15] = bias_i32 (LOOP_BEGIN lvl=0 cnt=16 + VEC_ADD(acc_p, S0, BG1_BIAS))
     seg.emit(AGU_INIT(0, L1, BG0_IM2COL)); seg.emit(AGU_STEP(0, lvl=0, step=16))  # tap 步进 +16L
     seg.emit(AGU_INIT(1, L1, BG1_W_I32));  seg.emit(AGU_STEP(1, lvl=0, step=4))   # w 步进 +4L
     seg.emit(AGU_INIT(2, L1, BG3_X_I32, reset_on_exit=1, reset_lvl=1)); seg.emit(AGU_STEP(2, lvl=1, step=4))
     seg.emit(AGU_INIT(3, L1, BG2_ACC_I32, reset_on_exit=1, reset_lvl=1)); seg.emit(AGU_STEP(3, lvl=1, step=4))
     seg.emit(LOOP_BEGIN(lvl=0, cnt=9))  # 9 抽头外层循环
     seg.emit(CFG_SETI(CSR_VEC_SHAPE, rows=16, vec_len=32, row_stride=0, row_bcast=0))
     seg.emit(VEC_CAST(dst=BG3_X_I32, src0="@AGU0", src_dtype="INT8", dst_dtype="INT32", sat_en=1))
     seg.emit(CFG_SETI(CSR_VEC_SHAPE, rows=1, vec_len=32, row_stride=0, row_bcast=0))
     seg.emit(LOOP_BEGIN(lvl=1, cnt=16))  # 16 像素内层循环 (零权重复制)
     seg.emit(VEC_FMA(dst="@AGU3", src0="@AGU2", src1="@AGU1", dtype="INT32", sat_en=1))
     seg.emit(LOOP_END(lvl=1, agu_mask=(1<<2)|(1<<3)))
     seg.emit(LOOP_END(lvl=0, agu_mask=(1<<0)|(1<<1)))
     # 尾声出站: INT32 直出，或 VEC_CAST(INT32->INT8/UINT8/FP16, RNE, sat_en=1) [+ VEC_SFU(LUT)]
     ```
  3. **吞吐与尾量化口径透明边界**：单 `32-ch` 像素行含 `4` 组 `8-Lane INT32`，受 `Port M7` 单读口三源 `II = 3` 限制，每拍 `VEC_FMA` 需 `4 × 3 = 12 cyc`，`9 × 16 = 144` 次累加耗 `1,728 cyc`，加 `9 × 16 = 144 cyc` `VEC_CAST` 与搬运，全程零溢出。需诚实说明 `Phase 2A-2` 尚未激活 `VEC_QUANT`（计划 `Iter-2B` 激活），`PPU_STORE` 亦仅读取 `ACC` 不直接读取 L1：因此 `Phase 2A-2` 下 `dwconv_int8` 支持 `INT32` 累加直出、`VEC_CAST(INT32 -> INT8/UINT8/FP16, RNE, sat_en=1)` 饱和转换及后续 `VEC_SFU(LUT)` 激活/仿射映射；通用 Per-Channel `INT64` 乘移重缩放尾声在 `Iter-2B` 由 `VEC_QUANT(INT32 -> INT8/UINT8)` 单指令无缝接管（登记于附录 C）。
- **结论**：四 BG 分区、强制 `INT32`（`INT64` 融合）累加与嵌套 `@AGU` 循环兼顾了零溢出、低 L1 占用（`9.75 KB`）与零专用硬件面积。

---

### 4.6 `maxpool2d_int8`：`pad_val = q_min`、`VEC_MAX` 归约树与 SPPF `5×5` 特化

**本节要解决的问题**：在不增设专用池化硬件的前提下，提供覆盖任意窗口的 Tier-1 通用池化微核与面向 `YOLOv8s` SPPF 3 级 `5×5` 池化的 Tier-2 高速可分离微核（输入：4D `NHWC` `INT8 / UINT8`；输出：同 `(s, z)` 4D `NHWC`）。

- **硬性边界填充隔离（含全负窗口反例）**：`MaxPool2d` 空间越界像素不得参与最大值竞争，必须经 `TileSpec.extra["pad_val_override"]` 强制将 `CSR_TMA_LD_SHAPE.pad_val[7:0]` 设为量化域最小值 **`q_min`**（`INT8: 0x80` 即 `-128`；`UINT8: 0x00` 即 `0`），严禁复用 `act_zp`。反例：设左上角有效像素均为负值 `[-50, -40, -30, -20]` 且 `act_zp = -10`，若误填 `act_zp`，边界窗口最大值会被错误抬高为 `-10` 而非真实值 `-20`。因 `max` 严格保单调性，输出量化参数 `(s_out, z_out) == (s_in, z_in)`，使 `YOLOv8s` SPPF 4 路 `Concat(x, y1, y2, y3)` 实现零重缩放直拼。
- **Tier-1 通用保底微核（任意 `Kh, Kw, Sh, Sw`）**：
  1. 发射 `TMA_LOAD_IM2COL(out_layout=1, pad_en=1, pad_val=q_min)` 将 `T = kh * kw` 个抽头平铺为 `[T, out_pix_cnt, ic_tile_bytes]` 存入 `BG0`。
  2. 在 `VEC` 管道以 `BG2` 为归约目的区，执行 **`T - 1` 次整块 `VEC_MAX(dtype=INT8/UINT8, rows=out_pix_cnt, vec_len=ic_tile_bytes)`** 平衡二叉树归约（`3×3` 仅需 `8` 条指令，`5×5` 需 `24` 条指令；`INT8` 双目稳态 `16 elems/cyc`）。
- **Tier-2 `YOLOv8s` SPPF `5×5` 可分离特化微核（`maxpool2d_sppf_5x5_sep`）**：
  - **目的与计算**：针对 `YOLOv8s` SPPF `20×20×256` 串行 3 级 `5×5, s=1, p=2` 池化，Tier-1 展开 25 抽头需搬运 `25 × 100 KB = 2.5 MB` 并执行 `24` 次比较/元素。利用二维最大值可分离恒等式：
    $$\max_{r, s \in [-2, 2]} X[h+r,\, w+s] \equiv \max_{r \in [-2, 2]} \Big(\max_{s \in [-2, 2]} X[h+r,\, w+s]\Big)$$
    微核按输出行条带 `H_t = 4`（含上下 `halo = (2, 2)` 共 `8` 输入行、`8 × 20 × 8 L = 1,280 L = 40 KB` 装入 `BG0`，左右各预留 `2` 像素 `q_min` 边槽）一次载入 L1：先在 `BG0 -> BG2` 执行 `1×5` 水平 `VEC_MAX`（4 次比较/元素），再在 `BG2 -> BG3` 执行 `5×1` 垂直 `VEC_MAX`（4 次比较/元素）。
  - **结论**：比较次数由 `24` 降至 **`8`（提速 `3.0×`）**，单级 `20×20×256` 仅耗约 `8 × 102,400 / 16 ≈ 51,200 cyc`，片外流量下降 `25×`，且与二维 `5×5` 严格 **`0-ULP` 逐比特等价**。

---

### 4.7 `resize_int8`：`TMA_RESIZE` `Q16.16` 插值与非重叠硬约束

**本节要解决的问题**：依托 `TMA_RESIZE` 实现 `YOLOv8s` PAN-FPN 2× 最近邻上采样及通用双线性插值，并防范分块接缝坐标错位与片上原地踩踏（输入：L1 4D `NHWC` 特征图与 `{scale_h, scale_w}` `FP16` 标量；输出：非重叠 L1 4D `NHWC` 上采样特征图）。

**痛点与路线取舍**：`YOLOv8s` PAN-FPN 包含两级 `2×` 上采样（`20->40`、`40->80`）。若将其回退 Host CPU，会把单一计算图拦腰切碎并引入多次 `NPU <-> CPU` 握手与 DDR 落盘开销；若在 `VEC` 管道用软件循环模拟二维坐标采样，无核内标量寻址下会产生大量碎散指令并挤占 `Pipe 4`。采用挂接于 `Pipe 0 (TMA_LD)` 的 `TMA_RESIZE`（与 `TMA_ST` 共享 `Port M1` 读口、零新增交叉开关端口），既可在 L1 内以 `32 B/cyc` 连续完成 `Nearest / Bilinear Q16.16` 采样，又能与 `TMA_ST` 写回并发重叠。

- **关键硬件约束与前置拦截**：
  1. **`l1_src` 与 `l1_dst` 严格非重叠**：`TMA_RESIZE` 挂在 `Pipe 0 TMA_LD`（与 `TMA_ST` 并发并共享 `Port M1` 读口），硬件不保证原地缩放语义。微核强制要求 `[l1_src, l1_src + in_h*in_w*c_lines)` 与 `[l1_dst, l1_dst + out_h*out_w*c_lines)` 零交集（默认推荐 `l1_src ∈ BG0`、`l1_dst ∈ BG2` 消除同 BG 自冲突），违者抛出 `E_KRN_L1_OOB_OR_OVERLAP`。
  2. **参数合法性与迭代除法器**：通过 `MOVI` 将 `{scale_h(FP16)[31:16], scale_w(FP16)[15:0]}` 装入 `S4..S255`（如 `2×` 为 `0x4000_4000`，二次幂尾数 `m == 0` 走硬件单拍移位直出；非二次幂走 `16–32` 拍迭代恢复除法器求 $\text{step\_q16} = \lceil 2^{16}/\text{scale} \rceil$）。严禁 `align_corners == 1 && coord_mode == 1 (half_pixel)`，违者拦截 `E_KRN_CSR_RANGE_ERR`。
- **分块接缝坐标易错点与 `YOLOv8s` 2× Nearest 逐步数值算例**：
  - **目的**：核验 `YOLOv8s` PAN-FPN `20×20×256 -> 40×40×256`（`Nearest + asymmetric`，`scale = 2.0`）超 `256 KB L1` 时的行带分块与 `y_off` 语义。
  - **计算**：单像素占 `c_lines = ceil(256 / 32) = 8 L`，整幅输出达 `40 × 40 × 8 = 12,800 L = 400 KB > 256 KB`，须沿 `H` 拆为 `10` 个条带（每带输入 `in_h = 2` 行、`320 L = 10 KB` 入 `BG0`；输出 `out_h = 4` 行、`1,280 L = 40 KB` 入 `BG2`，与 `BG3` 乒乓衔接 `TMA_STORE_2D` 并发写回）。依据 [ISA §5.15.2](../../../arch/specs/npu_isa_v1.md#5152-nearest-与-bilinear-位精确坐标映射及插值公式)，`iy_c = clamp((y_off + y_loc) * step_y >>> 16, 0, in_h - 1)` 直接索引 `l1_src` 局部行号——当条带 `k` 已由 `TMA_LOAD_2D` 从 DDR 偏移 `2k` 行载入局部 `2` 行至 `l1_src` 时，整数 `2×` 缩放必须设 **`y_off = 0`**（使 `y_loc = 0,1,2,3 -> iy_c = 0,0,1,1`）；若误设 `y_off = 4k`（`k >= 1`），`iy_c >= 2` 将全部钳位至局部末行 `1` 造成整带错行。对 `Bilinear + half_pixel` 非整数分块，则按 `iy_base = floor((y_g_start * step_y + step_y/2 - 32768) / 65536)` 载入局部源行并配置等价局部起始偏置保证接缝 `0-ULP` 精确。
  - **结论**：单条带搬入 `10 KB` + 片上 `TMA_RESIZE`（`1,280 L` 按 `32 B/cyc` 约 `1,280 cyc`）与 `TMA_ST` 并发隐藏，全层 `10` 带总耗时不足 `15,000 cyc`。

**本节结论**：`resize_int8` 以 `TMA_RESIZE` 替代 CPU 回退与 `VEC` 模拟，通过跨 BG 严格非重叠校验、互斥参数拦截与条带局部 `y_off` 规则实现 `YOLOv8s` PAN-FPN 零接缝上采样。

---

### 4.8 `silu_lut_int8`：256-entry `LUT_SRAM` 预加载、同步与 8-Bank 常驻复用

**本节要解决的问题**：以 `VEC_SFU(dtype=INT8/UINT8, sfu_func_id=8..15)` 与 `4 KB LUT_SRAM`（`0xE000..0xE07F`）闭合 `YOLOv8s` 全部 `SiLU` 及任意 8-bit 一元非线性/仿射重缩放算子，同时通过跨层 Bank 常驻复用消除重复换表开销（输入：L1 4D/2D `INT8 / UINT8` 与 `lut_const_id / lut_bank_id / lut_already_loaded`；输出：同位宽 `0-ULP` 激活结果）。

**痛点与路线取舍**：`YOLOv8s` 全网包含约 `12M` 次 `SiLU` 计算且输出值域高度非对称（`[-0.278, +6.34]`）。备选路线中，整数分段线性近似（PWL）在曲率拐点存在 `1–3 ULP` 误差，需 `15–30 kGE` 难以被后续浮点多项式复用的专用插值逻辑；提前引入 `FP16` 浮点 SFU 则额外增加约 `150 kGE` 面积与 `INT8 <-> FP16` 转换税。相比之下，8-bit 输入仅有 $2^8 = 256$ 种离散取值，256-entry 直接查表天然实现 **`0-ULP`** 精确求值并融合非对称重量化，硬件总开销 `< 2%` 核面积（KV260 `0 BRAM36`），且 `4 KB LUT_SRAM` 可 100% 向前复用于 `Iter-2B` 浮点多项式。

图 4-5 展示了 `LUT_SRAM` 首次预加载（Cache Miss）与跨层 Bank 常驻复用（Cache Hit）两条路径的跨管线事件同步闭环。

```mermaid
sequenceDiagram
    participant TMA as Pipe 0 TMA_LD
    participant LUT as LUT_SRAM (8 Banks)
    participant VEC as Pipe 4 VEC_SFU
    Note over TMA,VEC: 路径 A: Bank b 未命中 (lut_already_loaded=False)
    TMA->>LUT: TMA_LOAD_2D(base6 -> 0xE000+b*16, 8 Lines=256B)
    TMA-->>VEC: SET_EVENT(local_evt_lut) -> WAIT_EVENT(consume=1)
    LUT->>VEC: 活跃体缓冲 8 cyc 冷载 -> VEC_SFU(8+b) 8 elems/cyc
    Note over TMA,VEC: 路径 B: 同 Bank 常驻命中 (lut_already_loaded=True)
    LUT->>VEC: 跳过 TMA_LOAD_2D 与事件, 0 cyc 切换直出 8 elems/cyc
```

**图 4-5：`silu_lut_int8` `LUT_SRAM` 预加载 `TMA_LD -> VEC` 跨管线同步与跨层常驻复用时序图。**

- **物理地址与 `0-ULP` 直查映射**：`LUT_SRAM` 物理分为 8 组 `512 B` Bank（`b ∈ [0..7]`，起址 `0xE000 + b * 16`），`Phase 2A-2` 使用每 Bank 前 8 条 32 B Line（`256 B`）存放由 `3.2a` 按 `FP64 + RNE` 离线制表并打包至 `ConstBlob (EXT_BASE[6])` 的精确 256-entry 字节表。运行期 `VEC_SFU(sfu_func_id = 8 + b)` 直接用输入原始字节 `idx = uint8(in[i])` 查 `LUT_SRAM[0xE000 + b*16 + (idx >> 5)][idx & 0x1F]`，数学上相对理想浮点反量化 → 精确 $f(x)$ → `RNE` 重缩放严格达到 **`0-ULP`**，且同时覆盖 `SiLU / HardSwish / GELU / Sigmoid / Mish / AffineRequant`。
- **同步与常驻复用规则**：
  1. `lut_already_loaded == False` 时，微核发射 `TMA_LOAD_2D(base_id=6, dst=0xE000 + b*16, rows=8, row_bytes=32)` 旁路 `l1_xbar` 直写 `LUT_SRAM`，紧跟 **`SET_EVENT(TMA_LD, local_evt_lut) -> WAIT_EVENT(VEC, consume=1, local_evt_lut)`**，并导出 `SyncAnchor` 供 `3.2c` 静态证明零脏读；硬件检测到 `TMA_LD` 写中当前活跃 Bank 时自动刷新 256 B 暂存缓冲（8 拍）。
  2. `lut_already_loaded == True` 时跳过 `TMA_LOAD_2D` 与同步事件：同 Bank 连续消费（如单层 200 个 `M` 块或跨层同刻度共享）**`0` 拍切换开销**，跨 Bank 切换仅耗 `8` 拍内部暂存拉取；稳态吞吐恒为 **`8 elems/cyc`**。
  3. 仅单消费者且无跨分支引用时允许原地覆盖（`l1_out == l1_in`）；若存在如 `C2f` 残差旁路的多消费者，则写入异组 `l1_out` 保留原值。
- **逐步数值算例**：`YOLOv8s` P3 `80×80×128` `SiLU` 按 `M_t = 32` 拆 `200` 块（每块 `4,096` 元素）：首块从 `EXT_BASE[6]` 搬入 `256 B`（`8 beats`）+ `8 cyc` 活跃缓冲载入 + `4,096 / 8 = 512 cyc` 查表；后 `199` 块均命中 `lut_already_loaded = True` 且无切体开销，各耗 `512 cyc` 完全藏入 `MXU` `2,990 cyc` 后台，整网 ~12M 次 `SiLU` 仅耗 `~1.5M cyc`（远低于 `MXU` `~7.0M cyc`）。

**本节结论**：`silu_lut_int8` 以 256-entry `0-ULP` 直查替代整数 PWL 与早置浮点 SFU，通过 `TMA_LD -> VEC` 显式事件同步与 8-Bank 常驻复用将全网 `SiLU` 耗时隐藏于 `MXU` 后台。

---

### 4.9 `concat_int8`：零计算 L1/DDR 通道拼接与零拷贝逻辑视图

**本节要解决的问题**：在不消耗任何 `MXU / VEC` 算术周期的前提下，闭合 `YOLOv8s` SPPF 4 路与 PAN-FPN 2 路 `NHWC` 通道轴（`axis = 3`）拼接（输入：$K$ 路同 `(H, W)` 且同 `(s, z)` 的 4D `NHWC` 张量；输出：通道连续的 `[1, H, W, sum(C_i)]`）。

**痛点与路线取舍**：若采用朴素内存拷贝将各分支从 DDR 读入 L1 再写回新 DDR 缓冲，在 `YOLOv8s` SPPF（4 路 `20×20×256 -> 1024`）与 PAN-FPN（`80×80` 跨尺度特征图）上会平白翻倍外部 DDR 流量却零有效算力。当各分支均写往 DDR 且无冲突消费者时，最理想方案是零拷贝逻辑视图（上游直接跨步落盘，消耗 `0` 条微核指令）；但当分支驻留片上 L1、存在多消费者需要独立步长、或单分支通道宽非 32 B 对齐时，则无法零拷贝，必须按驻留位置与对齐度回退至片上 `TMA_COPY_L1` 或 DDR 跨步搬运。

按输入驻留位置与通道字节对齐度，`concat_int8` 自动选择三级零计算模式（表 4-4）：

**表 4-4：`concat_int8` 三级零计算通道拼接模式与适用边界**

| 模式 | 触发条件 | 发射指令与带宽开销 | 典型负载 |
| :--- | :--- | :--- | :--- |
| **模式 A：零拷贝逻辑视图** | 各上游分支输出均需落盘 DDR 且无其他原地冲突 | **0 条微核指令**：`3.2b` 为各上游 `TMA_STORE_2D` 直接配置公共 `ext_stride_B = C_total` 与通道偏移 `ext_off_i = dst_base + sum_{j<i} C_j` | PAN-FPN 大特征图跨尺度拼接（`80×80`） |
| **模式 B：片上 `TMA_COPY_L1` 2D 拼接** | 输入分支驻留 L1 且各分支通道宽满足 `C_i % 32 == 0`（Line 对齐） | `TMA_COPY_L1(mode_2d=1)`（`Pipe 1 TMA_ST`）：`CSR_TMA_ST_SHAPE(rows=H_t*W_t, row_bytes=C_i)`、`dst_l1_stride = C_total / 32`、`SRC1 = C_i / 32` | `YOLOv8s` SPPF 4 路同 `(s, z)` 拼接（每路 `C_i = 256 = 8 L`） |
| **模式 C：DDR 跨步搬运保底** | `C_i % 32 != 0`（无法行对齐 `TMA_COPY_L1`）或输入已溢出 DDR | `TMA_LOAD_2D` 读入单分支行条 + 跨步 `TMA_STORE_2D(ext_stride_B = C_total)`，利用硬件 `1 B` `WSTRB` 移位精准落盘 | 非 32 对齐自定义小通道模型拼接 |

当跨尺度分支量化刻度 `(s_i, z_i)` 不一致时（如 PAN-FPN `Upsample` 与 Backbone 旁路），`3.2a` 先在失配分支前端插入 `silu_lut_int8`（`func_id="affine_requant"`，`f(x) = x`）将全部输入对齐至统一 `(s_out, z_out)`，保证 `concat_int8` 自身始终保持严格零计算。

**本节结论**：`concat_int8` 通过“零拷贝视图优先、32 B 对齐 L1 拷贝次之、DDR 跨步搬运保底”三级分流消除了无谓带宽损耗，同时将异尺度重缩放完全前置解耦。

### 4.10 本章结论

- P1 4 族与视觉 CNN 6 族共同构成 10 大标准 `OpFamily`，在 `Phase 2A-2` 24 条活性指令集内实现 `ResNet-18` 与 `YOLOv8s INT8` 主干 100% 零中途 CPU 回退。
- 六大视觉算子分别闭合了跨 BG 权重常驻（`YOLOv8s MFU = 58%–68%`）、Option A 残差拆分、`DWConv` `INT32` 零溢出累加、`MaxPool2d q_min` 与 `5×5` 可分离 `3×` 加速、`TMA_RESIZE` 非重叠与条带 `y_off` 接缝、`LUT_SRAM` 8-Bank 同步常驻及零计算 `Concat`。

---

## 5. 自动算子寻优底座（`OPT-EVAL-AI-LOOP`）与高阶自定义算子扩展指南

**本层目标**：先从第一性原理讲清“为何必须建设离线自动算子寻优底座、它与编译器全局调度的精确边界在哪里、全栈五方如何串联成闭环”，再逐项展开 `3.1` 承担的三大核心基础设施（隔离插件容器、统一形状键、防投毒持久化缓存）及自定义算子接入指南，全程保持 `3.2b / 3.2c` 调度主干零代码侵入。

### 5.1 问题背景、寻优边界与整体思路

**本节要解决的问题**：回答“仅有解析代价公式为何不够用、寻优底座管什么不管什么、业界主流路线为何不直接照搬，以及全栈五方如何分工协同”（输入：新模型算子形状与硬件微架构约束；输出：清晰的跨席位寻优边界、路线选型与三大基建职责拆解）。

#### 5.1.1 背景与痛点：为何不能只靠解析公式与人工启发式

在 `16-Bank L1`、`4 KB IBUF_A`、`16-Outstanding AXI4` 与双体 `ACC` 并行交叠的硬件上，单算子真实耗时受多种非线性微架构效应耦合支配。以 `YOLOv8s` P3 `3×3 Conv2D`（`80×80×128 -> 80×80×128`）为例，单 BG 保底策略 `(64, 32, 256)` 实测耗时 `1,030,800 cyc`（`MFU = 44.7%`），而跨 BG 优胜策略 `(32, 128, K_slice<=256)` 仅需 `623,930 cyc`（`MFU = 73.9%`）——两者单层即相差约 **`40.7 万` 拍与 `29.2` 个百分点 MFU**。

仅凭 Level-1 闭式解析公式（`hw_cost_primitives.py`）和人工静态规则，无法在海量新模型、非对齐形状与跨端口争用下准确预测 L1 冲突率（`8.32%` vs. `< 5%`）、`IBUF_A` 跨列驱逐（`K_t > 256`）及 `Im2Col` 4 KB 突发拆包延迟。随着视觉与大模型算子形态扩张，必须引入一条基于周期精确仿真与安全门禁的自动化寻优闭环，将实测优胜分块沉淀进持久化缓存反哺编译器。

#### 5.1.2 寻优边界：单算子内微核寻优 vs. 跨层全局调度

明确寻优底座管什么、不管什么是防止搜索空间爆炸与死锁的前提：

1. **底座负责范围（单算子内微核策略寻优）**：聚焦单个 `OpFamily`（含前端已融合的复合算子，如 `Conv2D + Bias + Requant + Act/ResAdd`）内部的分块尺寸、循环次序、跨 BG 双缓冲排布与局部微核模板寻优。
2. **明确非目标边界（跨层全局调度留在 `3.2b` 确定性图级 DP）**：不将整网多算子间的跨层 L1 驻留、条带级联、`DDR Arena` 区间着色与 `LUT_SRAM` 8-Bank 替换塞入黑盒搜索。在无硬件记分牌的 16 槽显式同步芯片上，跨层黑盒搜索既会触发组合爆炸，又会产生大量死锁与 L1 越界无效样本。
3. **两者解耦协同方式**：`3.2b` 通过 `TacticEnv` 向 `3.1` 下传当前 6 维剩余 `TacticBudget`、已驻留输入 `pinned_inputs` 与外层约束，拉取经实测缓存校准的 `Top-K = 16` 单算子 Pareto 候选，再由图级 Joint DP 在亚毫秒内确定性求取整网全局最优。
4. **未来多算子融合子图平滑复用**：后续面向 `FlashAttention-2` 等宏融合子图时，只需由前端将其归约为单一融合 `OpFamily`（或经 `eval_kernel.py --npub` 评估切片），即可零改动复用同一套插件隔离、规范键与实测缓存底座。

#### 5.1.3 业界路线对比与可量化取舍

面向硅前开发与显式同步端侧 NPU，团队对比了业界两类主流自动调优框架与我方路线：

- **TVM AutoTVM / Ansor**：依赖实体开发板 RPC 实测墙钟耗时并结合遗传黑盒搜索，单模型常需数小时且无法在硅前运行，在显式 16 槽事件硬件上极易生成死锁或越界样本。
- **Triton Autotune（`@triton.autotune`）**：在运行期于真实 GPU 上遍历配置网格测墙钟并缓存，受温控与频点抖动影响，且不适配离线交叉编译与板端零固件约束。
- **本项目选型（白盒 `PV + CA + Roofline` 离线闭环）**：在开发机硅前零真机运行，以 `StaticGate + PV/RTL + 0xDE` 零妥协安全闸门拦截错算与踩尾，以 `CA Model`（全流水校准 MAE `0.60%`）毫秒级测绘确定性整数周期，并输出白盒 `actionable_hints` 定向指向 `IBUF_A / ACC / L1 BG` 硬件旋钮，数轮内收敛并落盘比特确定性缓存。
- **可量化反转条件**：当新增引擎导致 `CA` 相对 RTL 校准 `MAE > 5%` 或引发 Top-2 排序反转时，切入 `--backend both` 先校准 `CA`；当未来单算子候选空间超过 `10^4` 时，外挂贝叶斯或 AI 搜索代理直接复用既有 JSON/CLI 契约，无需改动底座接口。

#### 5.1.4 整体闭环思路与五方分工

图 5-1 从顶层视角展示了人工/AI 寻优器、算子库（`3.1`）、单命令评测器（`4.2`）、周期标尺（`1.4`）与离线编译器（`3.2b / 3.2c`）五方如何解耦协作。

```mermaid
flowchart LR
    OPT["外部人/AI 寻优器\n生成 @register_tactic"]
    K31["3.1 三大基建\n隔离池+统一键+缓存v1.0"]
    E42["4.2 eval_kernel.py\nStaticGate+PV/RTL+0xDE"]
    C14["1.4 CA + Roofline\n实测周期+actionable_hints"]
    B32["3.2b/3.2c 编译器\n指纹校验+确定性.npub"]
    OPT --> K31 --> E42 --> C14
    C14 -- "白盒瓶颈提示" --> OPT
    E42 -- "全闸门PASS原子写盘" --> K31
    K31 -- "ca_cache 覆盖估算" --> B32
```

**图 5-1：`OPT-EVAL-AI-LOOP` 自动算子寻优底座五方协同宏观闭环与 `3.1` 三大基建落位图。**

之所以本篇（`3.1`）精准聚焦接下来三节的三大基建，是因为它们共同守住了闭环中三个不可绕过的薄弱点：① 若无 **`§5.2 TacticRegistry` 隔离容器**，外部探索插件会污染进程内置默认池或半途报错留下脏注册；② 若无 **`§5.3 canonical_shape_key` 统一键**，`3.1 / 1.4 / 4.2` 各自拼接字符串会引发静默 Cache Miss 或跨精度碰撞；③ 若无 **`§5.4 TacticCostCache v1.0` 防投毒缓存**，损坏文件、陈旧真源指纹或 `bool` 投毒会破坏编译确定性甚至覆写销毁历史合法记录。

**本节结论**：寻优底座锁定“单算子内白盒闭环寻优 + `3.2b` 确定性图级 DP”正交分工，通过硅前零真机、安全硬闸门与 `3.1` 三大基建为人工与 AI 寻优提供安全可复现的基础设施。

### 5.2 Tier-2 外部策略插件注册协议：`TacticRegistry` 隔离加载与回滚

**本节要解决的问题**：如何让 `scripts/eval_kernel.py --tactic-module <py_path>`（兼容别名 `--tactic-file <py_path>`）安全动态导入外部手写或 AI 生成的 `@register_tactic` 策略插件，同时完全阻断全局内置策略池污染、同名覆盖冲突与导入中途报错导致的脏残留？（输入：外部 `.py` 插件路径；输出：隔离作用域内可见的新增策略列表，或无副作用的确定性报错回滚。）

**路线分析与取舍**：针对外部 Python 插件加载，存在三类方案：① 直接对进程全局 `TACTIC_POOL` 执行 `importlib`——会引发未过门禁插件泄露、误覆盖 `gemm_t1_fallback` 等内置保底策略，以及插件半途抛 `SyntaxError / NameError` 留存半注册脏态；② 为每个候选单独拉起独立子进程——虽天然隔离，但单次解释器冷启动增加数百毫秒开销，在批量淘汰赛中显著拖慢寻优吞吐；③ **进程内 `TacticRegistry` 快照隔离 + 单文件原子回滚（本方案）**——亚毫秒级零启动税，兼顾绝对纯净与异常回滚。

**冻结 L3 协议设计（图 5-2 左半部）**：`sw/kernels/registry.py` 在 `TACTIC_POOL` 之上封装 `TacticRegistry`（向后兼容全局 `@register_tactic(op_kind, tactic_id, *, tier=2)` 装饰器），锁定四条刚性不变量：

1. **来源打标与冲突硬拒绝**：每条注册项记录元数据 `TacticEntry(op_kind, tactic_id, tier, fn, source)`（内置策略标注 `"builtin"`，外部插件标注 `"external:<abspath>"`）。注册任意 `(op_kind, tactic_id)` 若已存在（无论与内置冲突或同批次两个外部插件重名），立即抛出 `TacticPluginError("E_TACTIC_CONFLICT", ...)`（继承 `ValueError`），**严禁静默覆盖**。
2. **`isolated_session()` 快照与退出清场**：`with TACTIC_REGISTRY.isolated_session() as sess:` 在入口深拷贝当前 `_entries` 字典并切换线程/上下文活动注册表；外部策略仅在 `sess` 作用域内对 `query_op_tactics()` 可见；无论正常退出或抛出异常，`__exit__` 无条件恢复入口快照，**保证内置默认策略池 100% 零污染**。
3. **单次加载原子回滚（`sess.load_module(py_path)`）**：加载单个外部插件前先对当前 `sess` 拍一次子快照，再以独立模块名（`f"_ext_tactic_{sha256(path)[:12]}"`）经 `importlib.util.spec_from_file_location` 执行模块体；若导入期间触发 `SyntaxError`、`ImportError`、`TacticPluginError` 或任意运行期异常，立即将 `sess` 回滚至该文件加载前子快照并重新抛出含文件路径与失败阶段的异常，确保“要么该文件声明的策略全部生效，要么 0 条残留”。
4. **零注册静默告警拦截**：若某外部插件导入成功但未调用 `@register_tactic` 注册任何策略，返回 `E_TACTIC_EMPTY_MODULE` 诊断告警，帮助寻优器快速定位拼写或装饰器遗漏。

```python
@register_tactic("conv2d_int8", "conv2d_xbg_32x128x256", tier=2)
def tactic_yolo_p3_xbg(env: TacticEnv, cost_cache=None) -> List[TacticProposal]:
    res = get_op_family("conv2d_int8").resources_for_axes(
        {"H": 4, "W": 8, "OC": 128, "IC": 24}, {"H": 20, "W": 10, "OC": 1, "IC": 6}, env
    )
    if not res.fits_budget(env.budget, pinned_roles=tuple(env.pinned_inputs.keys())):
        return []
    # 返回完整 TacticProposal，供 TacticPool 合并 TacticCostCache 实测周期并排序
    ...
```

**本节结论**：`TacticRegistry` 以亚毫秒级会话快照、同名冲突硬拒与单文件异常回滚机制，在不引入子进程启动开销的前提下守住了默认策略池的纯净性。

### 5.3 全仓统一 `shape_key` 归一化函数规范（`canonical_shape_key`）

**本节要解决的问题**：若 `3.1` 算子库、`1.4` CA 模型与 `4.2` `eval_kernel.py` 各自拼接 `shape_key` 字符串（例如一边写 `"1x80x80x128_k3_s1_p1"`、另一边写 `"80x80x128_3x3"` 或漏记非对称 padding / `FP16` 输出位宽），将导致缓存永久未命中或跨精度错误命中投毒（输入：`op_kind` 与规范参数字典 `params`；输出：全仓唯一确定性 ASCII 字符串）。

**路线分析与取舍**：编码格式存在两项关键取舍：① **可读规范 ASCII 串 vs. 不透明参数哈希（如 `sha256(json)`）**——不透明哈希虽短但不可读，在命令行 `--shape`、日志诊断与缓存 JSON 审阅中必须另建反查字典；规范 ASCII 串按固定字段顺序、全小写无空格生成，兼具唯一性与人工/AI 直接可读性。② **默认 `INT8` 省略 `_dt=` 后缀 vs. 强制全量打印精度后缀**——视觉主干 95%+ 算子为纯 `INT8`，默认省略后缀可保持紧凑并与 [3.2 总设 §4.6.3](../../compiler/docs/3.2_compiler_overview_lld.md#463-闭环数据流全景与四大核心子契约冻结) 基准样例零差异对齐，仅当任一操作数为 `UINT8 / FP16` 等非默认精度时强制附加 `_dt=...` 杜绝跨精度碰撞。

**单一真源落位**：冻结于纯标准库模块 **`sw/common/shape_key.py`**（由 `sw/kernels/`、`sw/compiler/`、`verif/ca_model/` 与 `scripts/eval_kernel.py` 统一导入调用，零循环依赖），公开函数签名如下：

```python
def canonical_op_kind(op_kind: str) -> str: ...
def canonical_shape_key(op_kind: str, params: Mapping[str, Any]) -> str: ...
```

表 5-1 冻结全部核心算子族的规范文法与代表算例（短码映射：`INT8->i8, UINT8->u8, INT16->i16, INT32->i32, FP16->f16, BF16->bf16`）。

**表 5-1：全仓统一 `canonical_shape_key(op_kind, params)` 规范文法与正反例表**

| 算子族 `op_kind`（含别名） | 规范化字符串文法（全小写 ASCII，无空格） | 标准输出算例 | 强制防误碰撞校验 |
| :--- | :--- | :--- | :--- |
| `gemm_int8` | `{M}x{K}x{N}[_dt={a}_{w}_{o}]` | `64x192x192`；`FP16` 出站：`64x192x192_dt=i8_i8_f16` | `M, K, N` 必为正 `int`（禁 `bool`） |
| `conv2d_int8`（`conv2d`） | `{N}x{H}x{W}x{C}_k{KH}x{KW}_oc{OC}_s{SH}[x{SW}]_p{PT}[x{PB}x{PL}x{PR}][_d{DH}[x{DW}]][_dt={a}_{w}_{o}]` | 对称默认：`1x80x80x128_k3x3_oc128_s1_p1`<br>非对称/空洞：`1x80x80x128_k3x3_oc128_s1x2_p1x0x1x0_d2` | 仅当 `SH==SW` 简写 `s{SH}`；仅四边全等简写 `p{PT}`；仅 `DH==DW==1` 省略 `_d` |
| `dwconv_int8`（`dwconv`） | `{N}x{H}x{W}x{C}_k{KH}x{KW}_s{SH}[x{SW}]_p{PT}[x{PB}x{PL}x{PR}][_d{DH}[x{DW}]][_dt={a}_{w}_{o}]` | `1x80x80x128_k3x3_s1_p1` | 强制 `groups == C`（省略冗余 `oc`） |
| `maxpool2d_int8`（`maxpool2d`） | `{N}x{H}x{W}x{C}_k{KH}x{KW}_s{SH}[x{SW}]_p{PT}[x{PB}x{PL}x{PR}][_dt={a}]` | `1x20x20x256_k5x5_s1_p2`；`UINT8`：`..._dt=u8` | 严禁丢失 `pads` 或 `strides` 维度差异 |
| `resize_int8`（`resize`） | `{N}x{IH}x{IW}x{C}_to_{OH}x{OW}_{mode}_{coord_mode}[_ac1][_dt={a}]` | `1x20x20x256_to_40x40_nearest_asymmetric` | `align_corners=1` 必显式附加 `_ac1` |
| `silu_lut_int8`（`vec_sfu_lut`） | `{N}x{H}x{W}x{C}_{func_id}[_dt={a}]`（2D 写作 `{M}x{C}_{func_id}`） | `1x80x80x128_silu`；`UINT8`：`1x80x80x128_silu_dt=u8` | `func_id` 统一小写枚举 |
| `concat_int8`（`concat`） | `{N}x{H}x{W}_c{C0}+{C1}+..._ax{axis}[_dt={a}]` | `1x20x20_c256+256+256+256_ax3` | 按输入顺序保留通道列表（顺序不同不可折叠） |
| `bias_add_int8 / relu_int8 / residual_add_int8` | `{M}x{N}[_dt={a}]`（4D 写作 `{N}x{H}x{W}x{C}[_dt={a}]`） | `64x192` | 拒绝非正维度与 `bool` 参数 |

**反例验证**：若 `conv2d_int8` 的 `pads = (1, 0, 1, 0)`（非对称填充）被错误简写为 `p1`，会与对称 `pads = (1, 1, 1, 1)` 碰撞；本规范强制四边不全等时展开全 4 项 `p1x0x1x0`，且拒绝 `isinstance(v, bool)` 防止 Python 中 `True == 1` 悄悄混入尺寸。

**本节结论**：`sw/common/shape_key.py` 以可读规范文法、默认 `INT8` 精简与非默认 `_dt=` 强制后缀，为全仓多模块锁定唯一无歧义的形状标识真源。

### 5.4 `TacticCostCache v1.0` 持久化存储、原子写盘与防投毒加载器 L3 详设

**本节要解决的问题**：为 `sw/kernels/tactic_cost_cache.py` 冻结生产级持久化读写、版本与真源指纹防陈旧、进程崩溃安全原子落盘以及严格防投毒降级机制（输入：磁盘 JSON 路径、当前 `sku / isa` 配置真源与待写入标定项；输出：可信实测周期或安全回落告警）。

**路线分析与取舍**：持久化方案围绕两项关键取舍收敛：① **规范文本 JSON + 原子替换 vs. SQLite / Python `pickle`**——`pickle` 存在任意代码执行风险且跨版本二进制不稳定；SQLite 产生二进制锁文件，不便于 Git diff 审阅与人工/AI 排查。纯标准库排序 JSON 既可读可审，又可借同目录 `.tmp + fsync + os.replace` 实现 POSIX 崩溃原子替换。② **读盘宽容降级 vs. 写盘严格拒写的非对称安全策略**——读盘位于编译主路径，遇损坏缓存应告警并回落 Level-1 启发式以保障编译不中断；写盘则修改持久化磁盘资产，若对损坏或含投毒条目的既有文件静默清空重写，会永久销毁历史合法标定记录并掩盖上游故障，故写盘必须抛错拒写并保原文件逐字节不变。

#### 5.4.1 7 元复合主键（严格对齐 `3.2 §4.6` 与表 A-3）与版本/精度防陈旧闭环

对齐 [3.2 编译器总设 §4.6.3 与表 A-3](../../compiler/docs/3.2_compiler_overview_lld.md#附录-a跨阶段冻结契约类名与-tilespecextra-子键全表)，持久化缓存顶层锁定 `schema_version = "1.0"` 与 `entries: dict[str, CacheEntry]`，单条记录唯一由 **7 元复合主键** 索引：

$$\text{CacheKey}_7 = \big(\text{sku\_name},\; \text{sku\_sha256},\; \text{isa\_sha256},\; \text{ca\_preset},\; \text{op\_kind},\; \text{shape\_key},\; \text{tactic\_id}\big)$$

- **真源指纹与精度防碰撞设计**：
  1. `sku_sha256` 与 `isa_sha256` 分别对 `arch/configs/npu_sku_params.jsonc` 和 `arch/configs/npu_isa_v1.jsonc` 剥离注释后按 `json.dumps(obj, sort_keys=True, separators=(",", ":"))` 计算 64 位小写十六进制 `SHA-256`——较手动维护 `isa_version` 字符串更强，任何有效位域或容量微调均即时失效旧缓存，纯注释变更不误杀。
  2. 磁盘 `entries` 字典键为 `"{sku_name}|{sku_sha256[:16]}|{isa_sha256[:16]}|{ca_preset}|{op_kind}|{shape_key}|{tactic_id}"`，同时在 `entry["key"]` 内完整存留 64 位全长 `sku_sha256` 与 `isa_sha256`，查询与校验均执行 **64 位全等比对**，杜绝 16 字符截断碰撞。
  3. 结合 [§5.3](#53-全仓统一-shape_key-归一化函数规范canonical_shape_key)，`dtype_sig` 已确定性编入 `shape_key`（非 `INT8` 强制附加 `_dt=...`），且顶层校验 `schema_version == "1.0"`，在不偏离 `3.2 表 A-3` 7 元冻结契约的前提下实现 `schema_version + isa/sku 指纹 + sku_name + ca_preset + op_kind + shape_key(含 dtype_sig) + tactic_id` 全维度零冲突隔离。
  4. **入口 `op_kind` 强制归一化**：`TacticCostCache.get()` 与 `upsert_and_save_atomic()`（含内部 `put()`）入口必须强制调用 `canonical_op_kind(op_kind)` 将算子名统一规范化后再拼接/索引主键，从机制上杜绝短名（如 `"conv2d"`）与规范名（如 `"conv2d_int8"`）混用导致 Cache Miss。

#### 5.4.2 原子合并写盘与严格防投毒读盘状态流

图 5-2 完整呈现了外部插件隔离加载、原子合并写盘与读盘防投毒降级的端到端控制流。

```mermaid
flowchart TB
    subgraph REG["TacticRegistry 隔离插件加载 (§5.2)"]
      R1["拍快照 -> 加载外部 .py"] --> R2{"同名冲突或导入异常?"}
      R2 -- "是" --> R3["原子回滚快照 + 抛错"]
      R2 -- "否" --> R4["仅会话内可见, 退出清场"]
    end
    subgraph WR["TacticCostCache 原子合并写盘 (§5.4)"]
      W1["不存在则新建; 损坏/投毒抛错拒写"] --> W2["合并合法旧项 + 同目录.tmp/fsync"]
      W2 --> W3["os.replace 原子替换目标文件"]
    end
    subgraph RD["TacticCostCache 防投毒加载器 (§5.4)"]
      D1["读 JSON + 核 schema_version=1.0"] --> D2{"损坏或版本错?"}
      D2 -- "是" --> D3["确定性告警 -> 空缓存回落启发式"]
      D2 -- "否" --> D4["逐条验 type(ca_cycles) is int > 0\n+ 0xDE + 键体一致"]
      D4 --> D5["核 sku/isa 指纹与 preset\n失配记 stale_hash_count 回落"]
    end
```

**图 5-2：`TacticRegistry` 隔离加载与 `TacticCostCache v1.0` 原子合并写盘、防投毒加载状态流图。**

1. **原子合并写盘协议（`upsert_and_save_atomic(path, entry)`）**：
   - **存在性校验与防破坏拒写**：仅在目标缓存文件**不存在**时新建；若目标文件已存在，必须先严格校验原文件结构与全量既有条目——若原文件已损坏、版本非法（`schema_version != "1.0"`）或含强类型投毒条目，**禁止以空表覆写原文件**，必须抛出确定性校验异常拒写并保持原文件逐字节不变（供 `eval_kernel.py` 捕获并返回退出码 `1`，对齐 [4.2 算子独立测试详设](../../../verif/docs/4.2_kernel_qa_lld.md) `TC-TUNE-07`）；仅在原文件合法时按 7 元主键合并更新目标项并**完整保留其他 SKU / 预设 / 算子的合法历史记录**。
   - **同目录临时文件 + `fsync` + `os.replace`**：在 `os.path.dirname(os.path.abspath(path))` 同目录下创建唯一临时文件（`.<basename>.tmp.<pid>.<rand>`），按 `json.dumps(..., indent=2, sort_keys=True) + "\n"` 写完完整内容，依次执行 `f.flush()`、`os.fsync(f.fileno())`、`f.close()`，最后调用 POSIX 原子的 `os.replace(tmp_path, path)`。若任意步骤异常，`try/finally` 清理临时文件，保证磁盘目标文件绝不出现半截截断 JSON。
2. **严格读盘防投毒与降级协议（`load(path)` 与 `get(...)`）**：
   - **容器级损坏优雅降级**：文件不存在、权限不可读、JSON 语法损坏、顶层非 `dict`、`schema_version != "1.0"` 或 `entries` 非 `dict` 时，发射确定性告警（写入 `stderr` 并记录于 `load_warnings`）并返回空缓存，自动回落 Level-1 解析启发式，**绝不中断编译**。
   - **条目级防投毒强类型校验（单条非法仅跳过并告警，不牵连同文件合法兄弟条目）**：
     - **`type(ca_cycles) is int and ca_cycles > 0`**：严格使用 `type(x) is int` 而非 `isinstance(x, int)`，精准拦截 Python 中 `True`（`isinstance(True, int) == True`）、`False`、`float`（`623930.0`）、`0`、负数或字符串投毒；
     - `est_mfu` 为有限数值（非 `bool`）且落在 `[0.0, 1.0]`，`pct_of_roofline` 为有限非负数值（非 `bool`）；
     - `bottleneck_class` 属于 7 枚举白名单（`COMPUTE_BOUND | AXI_BW_BOUND | AXI_LATENCY_BOUND | L1_CONFLICT_BOUND | PPU_VEC_BOUND | FRONTEND_ISSUE_BOUND | SYNC_BUBBLE_BOUND`）；
     - `tail_sentinel_0xde_ok is True` 且 `verified_backends` 为非空非空串列表；
     - `entry["key"]` 完整包含 7 个非空字符串、`sku_sha256 / isa_sha256` 为合法 64 位小写十六进制，且重拼接索引串与外层字典键严格一致。
   - **环境失配静默降级与 `stale_hash_count` 统计回传**：加载与查询路径遇到 `sku_name`、`sku_sha256`、`isa_sha256` 或 `ca_preset` 与当前编译/硬件环境失配的条目时，**不在 `stderr` 逐条刷屏**，而是视为未命中平滑回落 Level-1 启发式，同时累加记录并向上返回 **`stale_hash_count`**，供 `3.2c` 据此向 `cost_cache_summary.warnings` 汇总写入 1 条 **`CACHE_ENTRY_STALE_HASH`** 结构化告警，兼顾多 SKU 共享缓存与过期可观测性。
   - **比特确定性不变量**：`timestamp_utc` 与 `source_plugin` 仅作溯源展示，严禁参与 `TacticPool.query()` 排序键，保障相同模型与相同缓存产出的 `.npub` SHA-256 跨机器跨时间 100% 恒等。

#### 5.4.3 防投毒与失配回落逐步走查算例

**目的**：验证包含 4 条异构记录（1 条合法、1 条 `bool` 投毒、1 条 `isa_sha256` 过期、1 条其他 `ca_preset`）的缓存文件在 `GEN1_4T + asic` 环境下加载与查询的确定性行为。

- **输入与逐步演算**：
  1. **条目 A（合法匹配）**：`sku=GEN1_4T, ca_preset=asic, op=conv2d_int8, shape=1x80x80x128_k3x3_oc128_s1_p1, tactic=conv2d_xbg_32x128x256, ca_cycles=623930, tail_sentinel_0xde_ok=True` → 全部校验通过，查询命中返回 `623,930 cyc`（`cost_source = "ca_cache"`）。
  2. **条目 B（`bool` 投毒）**：`ca_cycles = true` → `type(True) is int` 为 `False`，加载器拒绝该条目、记 1 条确定性告警，不影响条目 A。
  3. **条目 C（`isa_sha256` 变更过期）**：全部字段合法，但 `isa_sha256` 为旧版指纹 → 加载器不在 `stderr` 逐条刷屏，查询当前新版指纹时未命中回落 Level-1，同时累计 **`stale_hash_count`** 供 `3.2c` 汇总输出 1 条 `CACHE_ENTRY_STALE_HASH` 告警。
  4. **条目 D（另一预设 `kv260`）与写盘防破坏边界**：查询 `ca_preset = asic` 时未命中且记入 `stale_hash_count`；对不含投毒条目 B 的合法文件执行 `upsert_and_save_atomic` 更新条目 A 时，条目 D 经同目录 `.tmp + fsync + os.replace` 原样保留；若对含投毒条目 B 的原文件执行 `upsert_and_save_atomic`，则抛出确定性校验异常拒写并保持磁盘原文件逐字节不变。
- **结论**：防投毒校验、环境失配汇总回传与原子合并写盘三项机制协同闭环，兼顾安全性、多 SKU 共存与构建确定性。

**本节结论**：`TacticCostCache v1.0` 以排序 JSON 原子落盘、读宽写严的非对称安全策略、入口 `canonical_op_kind` 归一化及 `stale_hash_count` 统计回传，构成生产级持久化实测代价真源。

<a id="51-新增自定义-opfamily-五步清单与校验分工"></a>

### 5.5 新增自定义 `OpFamily` 五步清单与校验分工

**本节要解决的问题**：指导外部开发者或算子工程师在不修改编译器调度主干的前提下接入全新算子族（输入：新算子数学定义与硬件映射；输出：可被 `3.2b / 3.2c` 自动消费的注册 `OpFamily`）。

1. 继承 `OpFamily` 并实现 `get_trait()`（含 4D `halo` 与 `cascadable_strip_axes`）与 `fusion_sharding()`；
2. 实现 `layout_dtype()`（及带权重算子的 `pack_weights()`）；
3. 实现 `resources()` / `resources_for_axes()`，准确申报单槽 `lines`、可选 `pong_bank_group`、`lut_bytes` 与 `intra_event_count <= 16`；
4. 实现返回 Tier-1 保底策略的 `query_tactics()`（自动并入 `TacticRegistry` Tier-2 候选与 `TacticCostCache`）；
5. 实现仅含 `local_evt(0..k-1)` 与 `SyncAnchor` 的 `bind_roles / emit_ops / emit_segment(spec)` 并注册至 `sw/kernels/registry.py`。

跨算子通用边界（L1 总容量、`(a ^ b) < (pp_xor & -pp_xor)`、事件守恒与 `AGU <= 8`）由公共校验器与 `3.2c` 统一守门；算子私有约束（如 `conv2d_int8` 的 `kh*kw*ic_tile_bytes <= 256`、`resize_int8` 非重叠与 `align_corners` 互斥）下沉至各 `OpFamily` 前置校验。

**本节结论**：按五步清单与“公共守门 + 私有下沉”分层校验分工，新算子可零侵入接入全局调度、事件着色与自动寻优闭环。

### 5.6 本章结论

- `§5.1` 确立了“单算子内白盒寻优 + `3.2b` 确定性图级 DP”的正交分工与五方协同闭环，避免显式 16 槽硬件上的跨层黑盒搜索死锁。
- `TacticRegistry` 以来源标记、冲突硬拒、隔离会话与单次导入回滚守住了内置默认策略池的纯净性。
- `sw/common/shape_key.py` 冻结全仓唯一的 `canonical_shape_key` 规范（表 5-1）并将非默认 `dtype_sig` 无歧义编码进 `shape_key`。
- `TacticCostCache v1.0` 严格对齐 `3.2 §4.6` 7 元复合主键，通过同目录 `.tmp / fsync / os.replace` 防破坏原子合并、`type(ca_cycles) is int and ca_cycles > 0` 强校验与 `stale_hash_count` 统计回传阻断缓存损坏与投毒。

---

## 6. `scripts/eval_kernel.py` 闭环评测指南与模块白盒验证矩阵

**本层目标**：面向外部调优用户提供零内部语境的 `eval_kernel.py` 命令行指南，并为 `sw/kernels/test_p1_kernels.py` 冻结覆盖全部 P1 与视觉 6 族、寻优底座的第一层白盒验证矩阵。

### 6.1 `scripts/eval_kernel.py` 外部用户指南

首次运行请先执行 `--help` 查阅完整子命令与参数说明。评测工具支持外部策略插件淘汰赛、外部 `.npub` 直接评测与实测缓存落盘三种正交用法：

```bash
python3 scripts/eval_kernel.py --help

# 模式 1: 隔离加载外部策略插件淘汰赛，经双后端终验并原子写入持久化缓存
python3 scripts/eval_kernel.py \
  --op conv2d_int8 --shape 1x80x80x128_k3x3_oc128_s1_p1 \
  --tactic-module opt_plugins/yolo_conv_tactics.py --tactic-id all \
  --sku GEN1_4T --ca-preset asic --backend both \
  --write-cache build/yolo_cost_cache.json --json-out build/eval_report.json

# 模式 2: 直接评测外部预编译 .npub（严禁与 --write-cache 联用）
python3 scripts/eval_kernel.py \
  --npub build/conv_tile.npub --op conv2d_int8 \
  --shape 1x80x80x128_k3x3_oc128_s1_p1 --sku GEN1_4T --backend pv
```

**表 6-1：`scripts/eval_kernel.py` 核心参数与准入闸门参考**

| 参数 | 说明 | 典型取值与硬约束 |
| :--- | :--- | :--- |
| `--op` | 目标算子族名（支持规范名与短别名） | `gemm_int8` / `conv2d_int8` / `dwconv_int8` / `maxpool2d_int8` / `resize_int8` / `silu_lut_int8` / `concat_int8` |
| `--shape` | 遵循 `canonical_shape_key` 的规范形状描述 | `64x192x192` / `1x80x80x128_k3x3_oc128_s1_p1` |
| `--tactic-module`（别名 `--tactic-file`） | 外部 `@register_tactic` 插件文件路径（隔离会话加载，退出自动清场） | `opt_plugins/yolo_conv_tactics.py` |
| `--tactic-id` | 指定单一策略名或 `all` 执行全量淘汰赛 | `all` / `conv2d_xbg_32x128x256` |
| `--npub` | 直接评测外部 `.npub` 制品（与 `--write-cache` 互斥，联用直接报错） | `build/conv_tile.npub` |
| `--sku` / `--ca-preset` | 目标芯片规格档与周期仿真预设 | `GEN1_4T` / `KV260_ITER1_K2`；`asic` / `verilator` / `kv260` / `rtl_cal` |
| `--backend` | 数值验证后端 | `pv`（毫秒级快速搜索）/ `rtl`（双折叠 Verilator）/ `both`（三端 0-ULP 终验） |
| `--write-cache` | 仅当 `static_gate_pass && tail_sentinel_0xde_ok` 及所选后端 `0-ULP` 全通过时原子写入 | `build/yolo_cost_cache.json`（失败候选 100% 拒写） |

### 6.2 `sw/kernels/test_p1_kernels.py` 验证不变量与负例边界矩阵

`sw/kernels/test_p1_kernels.py` 承担第一层研发白盒自测，重点守护 10 大 `OpFamily` 核心不变量、12 类异常拦截与自动寻优底座防投毒逻辑；第二层零同源独立盲测与 `FP64 / Fraction` 全量比对归属 [4.2 算子独立测试详设](../../../verif/docs/4.2_kernel_qa_lld.md)。表 6-2 冻结全部 16 项白盒核心验证不变量（保留既有 `UT-KRN-01..06` 并增量扩展 `UT-KRN-07..16`）。

**表 6-2：验证不变量与负例边界矩阵（`UT-KRN-01..16`）**

| 编号 | 验证类别与输入特征 | 核心断言 |
| :--- | :--- | :--- |
| `UT-KRN-01` | 6D 分形打包与寻址（`(16, 64, 64)`） | `(k=19, n=37)` 落位 `line_off=41, byte_off=21`；`T_MXU = 81` |
| `UT-KRN-02` | 非整除尾块与 `act_zp`（`(13, 192, 25), act_zp=-12`） | `CSR_TMA_LD_SHAPE.pad_val == 0xF4`；`k_chunks=2` 静态展开零 `LOOP_BEGIN` |
| `UT-KRN-03` | 跨 BG 异相乒乓（`BG1 0x0800 <-> BG3 0x1800`） | 单 BG 记账各 `64 L`；`#SET == #WAIT`（`raw=3, war=2`） |
| `UT-KRN-04` | 负例：违背 `(a ^ b) < (pp_xor & -pp_xor)` | 抛出 `E_KRN_L1_OOB_OR_OVERLAP` |
| `UT-KRN-05` | 负例：`intra_event_count > 16` 或事件未配平 | 抛出 `E_KRN_EVENT_INVALID` |
| `UT-KRN-06` | `TacticCostCache` 命中与回退双路径 | 命中返回 `"ca_cache"` 覆盖解析值；未命中回退 `"analytical"` |
| `UT-KRN-07` | `conv2d_int8` `Im2Col`、`1×1` 降级与 `FP16 (0x8)` 出站 | `pad_val == act_zp & 0xFF`、`kh*kw*ic_tile_bytes <= 256`、`1×1,s=1,p=0` 走 `TMA_LOAD_2D`；`FP16` 强校验 `0x8` 与 `scale_is_fp16=1, shift=0` |
| `UT-KRN-08` | `conv2d_int8` 残差顺序负例（`ResNet-18` vs. `YOLOv8s`） | `ResNet-18` `ReLU(Conv+x)` 强制拆 `PPU(res=1,act=NONE)->VEC_MAX`；`YOLOv8s` 先 `SiLU` 后残差加 |
| `UT-KRN-09` | `dwconv_int8` 强制 `INT32` 累加与 3×3 指令模板 | 发射 `TMA_LOAD_IM2COL(out_layout=1)` + `VEC_CAST(→INT32)` + `VEC_FMA(INT32, sat_en=1)`；禁止 `INT8/INT16` 累加与不等宽原地覆盖 |
| `UT-KRN-10` | `maxpool2d_int8` `q_min` 隔离与 SPPF `5×5` 可分离 | `INT8` 填 `0x80`、`UINT8` 填 `0x00`（全负窗不受 `act_zp` 污染）；Tier-2 `5×5` 仅 `8` 次比较且与 Tier-1 `0-ULP` 等价 |
| `UT-KRN-11` | `resize_int8` 非重叠、`align_corners` 互斥与条带 `y_off` | `l1_src / l1_dst` 重叠抛 `E_KRN_L1_OOB_OR_OVERLAP`、`align_corners && half_pixel` 抛 `E_KRN_CSR_RANGE_ERR`；2× Nearest 条带 `y_off=0` |
| `UT-KRN-12` | `silu_lut_int8` `LUT_SRAM` 同步与 8-Bank 常驻复用 | `lut_already_loaded=False` 必发 `TMA_LOAD_2D(0xE000+b*16) -> TMA_LD->VEC` 同步；`True` 零 `TMA_LOAD_2D` 重装 |
| `UT-KRN-13` | `concat_int8` 三模式选择与零计算不变量 | 确认零 `MXU/VEC` 指令；SPPF `C_i=256` 走 `TMA_COPY_L1(mode_2d=1)`，非 32 对齐回落跨步 `TMA_ST` |
| `UT-KRN-14` | `TacticRegistry` 隔离会话、同名冲突与导入失败回滚 | 同名注册抛 `E_TACTIC_CONFLICT`；导入中途异常 0 残留；退出 `isolated_session` 后内置池与入口完全一致 |
| `UT-KRN-15` | `canonical_shape_key` 全算子族确定性与防碰撞 | 校验 10 族输出、非对称 `p1x0x1x0` 展开、非默认 `_dt=...` 后缀及 `bool`/非正维度拒收 |
| `UT-KRN-16` | `TacticCostCache v1.0` 原子合并写盘与防投毒加载 | 验证 `.tmp + fsync + os.replace` 保留兄弟条目、损坏/投毒既有文件写盘抛错拒写保原文件不变；拦截 `ca_cycles=True/0/-1/1.5`、`tail_sentinel=False`、损坏 JSON 告警回落与失配回传 `stale_hash_count` |

### 6.3 本章结论

- 外部用户可仅凭 `--help` 与表 6-1 独立完成外部策略淘汰赛、外部 `.npub` 评估与缓存落盘。
- `UT-KRN-01..16` 在第一层白盒侧完整守护 P1、视觉 6 族与寻优底座的全部关键不变量和负例边界。

---

## 7. 结论：最终冻结方案与核心不变量

1. **统一白盒算子底座**：10 大算子族（P1 4 族 + 视觉 CNN 6 族）统一实现 Contract v2 五项白盒契约、`local_evt` 虚拟事件、`SyncAnchor` 与跨 BG 充要无混叠乒乓，对 `3.2b` 调度主干保持零代码侵入。
2. **视觉全 NPU 零回退与 `MFU >= 55%` 路径**：`conv2d_int8` 凭 `OPT-I2-L1-XBG` 跨 BG 权重常驻、`kh*kw*ic_tile_bytes <= 256` 贴合 `4 KB IBUF_A` 及 `1×1` 降级达成 `YOLOv8s` 整网 `MFU = 58%–68%`；`ResNet-18` 与 `YOLOv8s` 残差严格遵守 `PPU_STORE` Option A 拆分约束。
3. **视觉全精度与硬件安全护栏**：`dwconv_int8` 强制 `INT32`（`INT64` 融合）防溢出；`maxpool2d_int8` 锁定 `pad_val = q_min` 与 SPPF `5×5` 可分离 `3×` 加速；`resize_int8` 强制 `l1_src / l1_dst` 非重叠；`silu_lut_int8` 闭合 `LUT_SRAM` `0-ULP` 直查、跨管线同步与 8-Bank 常驻复用；`concat_int8` 保持严格零计算。
4. **安全可复现自动算子寻优底座**：`TacticRegistry` 隔离会话保障外部插件零污染内置池与单次失败原子回滚；全仓共享 `canonical_shape_key` 消除跨模块键漂移并隔离多精度 `dtype_sig`；`TacticCostCache v1.0` 以 7 元复合主键、同目录临时文件/`fsync`/`os.replace` 原子合并与 `type(ca_cycles) is int and ca_cycles > 0` 防投毒校验闭环驱动确定性编译。

---

## 附录 A：模块契约速查卡与视觉 6 族契约明细表

**表 A-1：`3.1` 算子微核库模块契约速查卡（原表 0-1 下沉归档）**

| 契约维度 | 冻结基线与规格 | 关键约束 / 关联真源 |
| :--- | :--- | :--- |
| 模块归属文件 | `sw/common/shape_key.py` + `sw/kernels/`（`__init__.py`, `base.py`, `gemm_int8.py`, `vec_p1.py`, `conv2d_int8.py`, `dwconv_int8.py`, `maxpool2d_int8.py`, `resize_int8.py`, `silu_lut_int8.py`, `concat_int8.py`, `registry.py`, `tactic_cost_cache.py`, `test_p1_kernels.py`） | 仅维护算子语义、策略提议、单块发射与缓存，不感知全局图拓扑 |
| 逻辑阵列与片上资源 | `M0=16, K0=8, N0=16`；`L1_LINE_BYTES=32 B`；`IBUF_A=4 KB / IBUF_B=2 KB`；`ACC=2×16 KB`；`LUT_SRAM=4 KB (0xE000..0xE07F)`；`SRF=256`；`AGU=8`；`HW_LOOP=4`；`EVT=16 (MAX=15)` | 对齐 [ISA v1.0](../../../arch/specs/npu_isa_v1.md) 与 [P1 MAS Pinlist](../../../rtl/docs/p1_mas_pinlist.md) |
| 虚拟事件与乒乓 | `local_evt(0..k-1)` + 4 类 `SyncAnchor`；`intra_event_count <= 16`；`BufferDemand.pong_bank_group` 异组拆分；`(a ^ b) < (pp_xor & -pp_xor)` | 禁硬编码物理 `EVT`；分配层规范序 `a < (a ^ p)`，指令层允许 180° 异相消费者 |
| 填充隔离与融合顺序 | 卷积/尾块 `pad_val = act_zp & 0xFF`；`MaxPool2d` `pad_val = q_min (0x80/0x00)`；`PPU_STORE` Option A（`Act` 先于 `ResAdd`） | 消除边界偏置与全负窗污染；`ResNet-18` `ReLU(Conv+x)` 必拆两步 |
| 寻优底座与缓存 | `TacticRegistry` 隔离会话 + `canonical_shape_key` + `TacticCostCache v1.0`（7 元主键、原子写盘、防投毒） | 命中 `"ca_cache"` 覆盖解析值（全流水 MAE `0.60%`）；失配静默回落、损坏告警回落 |
| 错误码与 10 大算子族 | 12 个 `KernelValidationError` + `TacticPluginError`；P1 4 族 + Vision CNN 6 族 | 统一经 `registry.py` 暴露、别名归一与前置校验 |

**表 A-2：视觉 CNN 6 大 `OpFamily` 公开契约细节对照表**

| `op_kind` | `supported_ranks` / `layout` | `uses_acc` / `lut_bytes` | `cascadable_strip_axes` / `halo` | 核心 `role_specs`（默认 `l1_bg`） | 关键私有前置校验 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `conv2d_int8` | `(4,)` / `NHWC`, 权重 `FRACTAL_6D` | `True` / `0` | `("H",)` / `{"H": (r_t, r_b)}` | `a(0)`, `b(1,wgt)`, `bias(3,opt)`, `res(3,opt)`, `out(2)` | `kh*kw*ic_tile_bytes <= 256`、`out_pix_cnt <= 128`、`FP16=0x8` 强绑 `scale_is_fp16=1, shift=0` |
| `dwconv_int8` | `(4,)` / `NHWC` | `False` / `0` | `("H",)` / `{"H": (r_t, r_b)}` | `a(0)`, `b(1,wgt)`, `bias(1,opt)`, `x_i32(3,scratch)`, `acc_i32(2,scratch)`, `out(2)` | `groups == C_in == C_out`、强制 `INT32` 累加、`VEC_CAST` 源目非重叠 |
| `maxpool2d_int8` | `(4,)` / `NHWC` | `False` / `0` | `("H",)` / `{"H": (p_t, p_b)}` | `a(0)`, `im2col(0/1,scratch)`, `out(2)` | `pad_val_override == q_min`（禁 `act_zp`）、输入输出 `(s, z)` 一致 |
| `resize_int8` | `(4,)` / `NHWC` | `False` / `0` | `("H",)` / `{}` | `a(0)`, `out(2)` | `l1_src` 与 `l1_dst` 严格不重叠、`scale > 0` 有限、禁 `align_corners && half_pixel` |
| `silu_lut_int8` | `(2, 4)` / `ND`, `NHWC` | `False` / `256` | `("H",)` / `{}` | `a(0/2)`, `out(2)`（支持单消费者原地） | `lut_bank_id ∈ [0..7]`、`0xE000+b*16+8 <= 0xE080`、未驻留必发 `TMA_LD->VEC` 同步 |
| `concat_int8` | `(4,)` / `NHWC` | `False` / `0` | `("H",)` / `{}` | `in_0..in_k(0/1)`, `out(2)` | `axis == 3`、同 `(H, W)`、所有分支同 `(s, z)`、零算术指令 |

---

## 附录 B：Wave 4 代码单向同步清单与跨栈关联真源

本详设严格对齐上游冻结真源：[software_design_master.md](../../../docs/software_design_master.md)、[3.2_compiler_overview_lld.md](../../compiler/docs/3.2_compiler_overview_lld.md)、[3.2a_frontend_quant_lld.md](../../compiler/docs/3.2a_frontend_quant_lld.md)、[3.2b_scheduler_l1_lld.md](../../compiler/docs/3.2b_scheduler_l1_lld.md)、[3.2c_codegen_npub_lld.md](../../compiler/docs/3.2c_codegen_npub_lld.md)、[p1_ca_model_lld.md](../../../verif/ca_model/p1_ca_model_lld.md)、[iter1_ca_calibration_report.md](../../../verif/ca_model/iter1_ca_calibration_report.md) 及 [4.2_kernel_qa_lld.md](../../../verif/docs/4.2_kernel_qa_lld.md)。表 B-1 固化 Wave 4 单向代码实现与同步清单。

**表 B-1：Wave 4 代码单向同步与新增实现清单**

| 目标文件 | 待单向同步 / 新增实现项 | 对应契约 / 责任席位 |
| :--- | :--- | :---: |
| `sw/common/shape_key.py` | 新增全仓唯一 `canonical_op_kind` 与 `canonical_shape_key(op_kind, params)`（覆盖 10 族与 `_dt=` 精度后缀） | `3.1` 实现、`1.4 / 4.2` 共享导入 |
| `sw/kernels/registry.py` | 补齐 6 大视觉算子注册与短别名归一；实现 `TacticRegistry` 来源标记、冲突报错、`isolated_session()` 与单次加载回滚 | `3.1` |
| `sw/kernels/tactic_cost_cache.py` | 升级 `TacticCostCache v1.0`：7 元复合主键、真源 `SHA-256`、`upsert_and_save_atomic`（同目录 `.tmp + fsync + os.replace`）与防投毒强校验 | `3.1`（对齐 `3.2 §4.6` & 表 A-3） |
| `sw/kernels/gemm_int8.py` | 保持 `SW-ECO-01..03` 对齐，确保 `k_chunks == 2` 静态展开与 `k_chunks >= 3` 硬件循环严格互斥 | `3.1` |
| `sw/kernels/conv2d_int8.py` | 新增 `Conv2dInt8Kernel`：`Im2Col(0)`、`1×1` 降级、跨 BG 权重常驻 Tier-2、`PPU(0x0/0x1/0x8)`、`halo` 与 Option A 拆分校验 | `3.1` |
| `sw/kernels/dwconv_int8.py` | 新增 `DwConvInt8Kernel`：`Im2Col(1)` + `VEC_CAST(→INT32)` + 嵌套 `@AGU` `VEC_FMA(INT32, sat_en=1)` | `3.1` |
| `sw/kernels/maxpool2d_int8.py` | 新增 `MaxPool2dInt8Kernel`：`pad_val = q_min`、Tier-1 归约树与 Tier-2 SPPF `5×5` 可分离 `VEC_MAX` | `3.1` |
| `sw/kernels/resize_int8.py` | 新增 `ResizeInt8Kernel`：`TMA_RESIZE`（Nearest/Bilinear）、非重叠拦截、`align_corners` 互斥与条带 `y_off` 规则 | `3.1` |
| `sw/kernels/silu_lut_int8.py` | 新增 `SiluLutInt8Kernel`：`LUT_SRAM(0xE000+b*16)` 预加载、`TMA_LD->VEC` 同步与 `lut_already_loaded` 8-Bank 复用 | `3.1` |
| `sw/kernels/concat_int8.py` | 新增 `ConcatInt8Kernel`：零拷贝逻辑视图、`TMA_COPY_L1(mode_2d=1)` 与非对齐跨步 `TMA_ST` 保底 | `3.1` |
| `sw/kernels/test_p1_kernels.py` | 补齐 `UT-KRN-01..16` 全量正负例白盒断言 | `3.1` |

---

## 附录 C：演进治理差异与新旧节号映射表

### C.1 当前实现态 vs. Wave 4 目标态差异与演进边界

为避免正文夹杂阶段性差异导致设计目标与存量基线混淆，本节集中记录算子微核库当前实现态与 Wave 4 目标态之间的增量演进边界。表 C-1 按演进条目、当前代码基线、Wave 4 交付目标与 `Iter-2B+` 后续边界四列收口，供上下游研发与评审席位快速核对范围。例如，`dwconv_int8` 在 `Phase 2A-2` 仅依赖已激活的 `VEC_CAST` 与 `VEC_FMA(INT32)` 完成零溢出累加和 `INT32 / VEC_CAST / VEC_SFU(LUT)` 输出，而通用逐通道 `INT64` 乘移重缩放尾声则明确界定由 `Iter-2B` 的 `VEC_QUANT` 承接，防止跨迭代误用未激活操作码。

**表 C-1：演进治理编号、当前实现态基线与 `Phase 2A-2` / `Iter-2B` 目标态差异表**

| 演进条目 / 编号 | 当前实现态（Iter-1 / Phase 2A-1 基线） | `Phase 2A-2` Wave 4 目标态 | 后续演进边界（`Iter-2B+`） |
| :--- | :--- | :--- | :--- |
| **`SW-ECO-01..03`** | 存量 P1 代码正同步切换 `local_evt`、`pong_bank_group` 与顶层 `act_zp` | 全 10 族全面采用 `local_evt`、跨 BG `(a ^ b) < (pp_xor & -pp_xor)` 与双零点分离 | 长期冻结基线 |
| **视觉 CNN 6 大算子族** | 仅落地 P1 4 族（`gemm_int8 / bias_add / relu / residual_add`） | 新增 `conv2d_int8 / dwconv_int8 / maxpool2d_int8 / resize_int8 / silu_lut_int8 / concat_int8`，支撑 `ResNet-18` 与 `YOLOv8s INT8` 零中途 CPU 回退 | `Iter-2B` 扩展 `W4A8 / FP16` 矩阵与 `FlashAttention / RMSNorm / RoPE` |
| **`DWConv` 尾声重标定** | 尚无 `dwconv_int8` 实现 | 激活 `VEC_CAST(→INT32) + VEC_FMA(INT32, sat_en=1)`，支持 `INT32` 直出与 `VEC_CAST / VEC_SFU(LUT)` 输出 | `Iter-2B` 激活 `VEC_QUANT(INT32 → INT8/UINT8)` 承接通用 Per-Channel `INT64` 乘移重缩放 |
| **`OPT-EVAL-AI-LOOP`** | 仅有内存态 `TacticCostCache` 原型与基础单算子评测脚本 | 冻结 `TacticRegistry` 隔离加载与回滚、全仓 `canonical_shape_key`、`TacticCostCache v1.0` 7 元复合主键原子写盘与防投毒加载 | 外部 AI 搜索代理可零接口破坏直接挂载 |
| **`k_chunks == 2` 免 `@AGU`** | 已在 `3.2 §4.2` 登记待与 `3.1` 联合核对 | 本详设 `§4.2` 冻结 `k_chunks == 2` 静态展开与 `k_chunks >= 3` 硬件循环严格互斥 | 已闭环，Wave 4 编码加单测锁定 |

### C.2 新旧节号映射表（供 Wave 4 `--doc-impact` 同步刷新）

当详细设计文档扩展新章节并下沉参考表至附录时，源码文件头 `# Sections:` 及跨文档节号引用可能出现漂移。表 C-2 按原节号、重构后新节号与外部引用影响三列建立精确映射，供 Wave 4 编码同步期配合 `check_workflow.py --doc-impact` 一并核对刷新。其中被 `3.2b` 引用的 `§2.1 / §2.2`、被 `3.2c` 引用的 `§4.2` 及被测试总设引用的 `表 6-2` 均保持原位零漂移，新增视觉 6 族与寻优底座按顺延节号无破坏扩充。

**表 C-2：`sw/kernels/docs/p1_kernels_lld.md` 新旧节号映射清单**

| 原节号（v2 基线） | 新节号（`Phase 2A-2` Wave 3） | 变化说明与跨文档引用影响 |
| :--- | :--- | :--- |
| 开篇 `表 0-1`（契约速查卡） | **一页摘要（图 0-1、表 0-1）+ 附录 A（表 A-1）** | 将模块契约速查卡下沉归档至附录 A，文首增设一页摘要与全景导航 |
| `§1 / §1.1 / §1.2` | `§1 / §1.1–§1.4` | 新增 `§1.1` 目标与硬约束，原 `§1.1/§1.2` 顺延为 `§1.2/§1.3`，增 `§1.4` 结论 |
| `§2 / §2.1 / §2.2` | `§2 / §2.1 / §2.2 / §2.3` | **原 `§2.1 / §2.2` 锚点零漂移**（`3.2b` 详设引用持续有效） |
| `§3 / §3.1 / §3.2 / §3.3` | `§3 / §3.1 / §3.2 / §3.3 / §3.4` | **原 `§3.1–§3.3` 锚点零漂移**（`op_contract.py` 引用持续有效） |
| `§4 / §4.1 / §4.2 / §4.3` | `§4 / §4.1–§4.10` | **原 `§4.1 / §4.2 / §4.3` 锚点零漂移**（`3.2c` 引用 `§4.2` 持续有效）；新增 `§4.4–§4.9` 视觉 6 大算子族详设 |
| `§5 / §5.1 / §5.2 / §5.3` | `§5 / §5.1–§5.6` | **原 `§5.2` 与 `表 5-1` 锚点零漂移**；新增 `§5.1` 背景边界与五方闭环，原 `§5.1/§5.3` 合并移至 `§5.5`（保留兼容锚点），新增 `§5.3 canonical_shape_key` 与 `§5.4 TacticCostCache v1.0` |
| `§6 / §6.1 / §6.2`（`表 6-2`） | `§6 / §6.1 / §6.2 / §6.3`（`表 6-2` `UT-KRN-01..16`） | **原 `§6.1 / §6.2` 与 `表 6-2` 零漂移**（`test_design_master.md` 引用持续有效），用例扩至 `UT-KRN-16` |
| `§7`（Wave 4 同步清单） | **`§7` 全文结论 + 附录 B（表 B-1）+ 附录 C** | 原 `§7` 同步清单下沉附录 B，正文 `§7` 改为全文结论收口 |
