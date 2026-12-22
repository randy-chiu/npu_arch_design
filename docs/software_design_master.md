# 软件与编译器总设计文档：软件团队 3 大块（5 席）Agent 分章设计

[TOC]

Status: **Stage 3 Software Master / 软件团队总入口（按 `3.1 ~ 3.3` 三大块 5 席分章 · 全员 Coding-Ready 详设 + 前置业界竞分 · 统一四段式闭环）**
Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [ISA v1.0 规范（架构 1.2 产出）](../arch/specs/npu_isa_v1.md) · [2. 芯片设计](chip_design_master.md) · **3. 软件设计（本页）** · [4. 测试设计](test_design_master.md) · [5. FPGA 上板](fpga_bringup.md) · [附录：术语表](glossary.md)

> **阅读与写作规范**：本文档承接架构团队 **`1.3 软件与编译器架构师`** 冻结的全套软件接口契约（`.npub` / Graph IR / Schedule IR / `TileSpec` / 用户态 `NpuHal` / Host Runtime C API），并按 **软件团队 3 大块（5 个专职 Agent 席位：`3.1`、`3.2` 三子 Agent、`3.3`）** 独立成章。每一章均遵循全项目统一的 **四段式闭环结构**：**① 职责与目标 → ② 设计分析与竞分/风险 → ③ 核心结论与代码/契约基线 → ④ 下一步工作计划**。

---

## 0. 软件栈总览与团队分工

**表 0-1：软件团队 3 大块（5 个专职席位）分工、源码仓目录与本文档章节归属总表**

| 所属板块 | 软件团队席位 | 核心负责模块与交付边界 | 新仓源码目录 | 本文档章节与独立模块详设（LLD）入口 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **3.1 NPU 算子库**（1 席） | **NPU 算子库 Agent** | 基于 **5 项白盒契约 API + 两档策略池**（Tier-1 任意 Shape 保底含 2-Pass Online 归约 + Tier-2 热点 Shape 极致特化策略池），交付高性能微核与**客户自定义算子指南** | `sw/kernels/` | **[第一章](#一-31-npu-算子库1-席micro-kernel-模板库与-tilespec-落地设计)**<br>**独立详设：[p1_kernels_lld.md](../sw/kernels/docs/p1_kernels_lld.md)** | Iter-1 已交付 · **v1.9 完备标杆** |
| **3.2 编译器**（总体总览 + 3 子 Agent 并行） | **`3.2` 编译器总体架构与用户指南** | 客户 CLI 使用手册（`npuc compile/inspect/disasm`，`--wgt-quant` 可配置量化）、类比 `GCC/ld ↔ libc` 终局架构、HW→SW 影响范围速查、张量切分几何 SVG 与 2-Layer MLP 走查 | `sw/compiler/` | **[第二章](#二-32-编译器3-子-agent-并行架构6-pass-离线编排与-npub-生成)**<br>**首选总体架构：[3.2_compiler_overview_lld.md](../sw/compiler/docs/3.2_compiler_overview_lld.md)** | Iter-1 已交付 · **v2.2 收口** |
| | **`3.2a` 前端与量化子 Agent** | 通用导入/无环 CPU Fallback/硬件 `PPU` 尾融合 + **30% 可插拔 Macro-Pattern 融合库** + 可配置混合精度量化 | `sw/compiler/frontend/` & `sw/compiler/midend/` | **[第二章 · 2.4.1 节](#241-前端与量化子-agentpass-12图解析llm-静态化融合与量化)**<br>**独立详设：[3.2a_frontend_quant_lld.md](../sw/compiler/docs/3.2a_frontend_quant_lld.md)** | Iter-1 已交付 · **v1.9 完备标杆** |
| | **`3.2b` 调度与 L1 规划子 Agent** | **70% 固定通用全局规划底座（6 维优化）**：L1/L2 条带级联、Layout 消转置、跨算子/多核并行、LUT/ACC/4-BG 统筹、DDR Arena 复用、全局 DP 策略择优 | `sw/compiler/backend/`（前段） | **[第二章 · 2.4.2 节](#242-调度与-l1-规划子-agentpass-34tiling分形打包l1-arena-与循环agu)**<br>**独立详设：[3.2b_scheduler_l1_lld.md](../sw/compiler/docs/3.2b_scheduler_l1_lld.md)** | Iter-1 已交付 · **v1.9 完备标杆** |
| | **`3.2c` 代码生成与打包子 Agent** | **100% 固定通用后端静态链接器（类比 `ld`）**：物理地址重定位、跨段事件缝合、CSR LICM、形式化 0 死锁证明与 `.npub` 打包 | `sw/compiler/backend/`（后段）& `sw/compiler/ir/` | **[第二章 · 2.4.3 节](#243-代码生成与打包子-agentpass-565-管道同步csr-优化与-ssot-编码)**<br>**独立详设：[3.2c_codegen_npub_lld.md](../sw/compiler/docs/3.2c_codegen_npub_lld.md)** | Iter-1 已交付 · **v1.9 完备标杆** |
| **3.3 Host CPU 侧软件**（1 席） | **Host 驱动、Runtime 与推理框架扩展 Agent** | Job-Level 用户态 `NpuHal`（三后端 + 未来 DRM 演进）、`.npub` 三轴版本兼容加载器、**板端 C/C++ SDK 客户指南**、KV260 6 项硬自检与 `seq_pos` 热路径 | `sw/runtime/` | **[第三章](#三-33-host-cpu-侧软件1-席用户态-halruntime-调度与推理框架演进)**<br>**独立详设：[p1_runtime_hal_lld.md](../sw/runtime/docs/p1_runtime_hal_lld.md)** | Iter-1 已交付 · **v1.9 完备标杆** |

### 0.1 两翼分工总览

因为芯片采用**“无核内 SU 标量微核 + 唯一硬件 `Global CSU`”**架构，软件系统天然划分为两大清晰边界：**NPU 侧离线编译与算子栈（`3.1 + 3.2`）** 负责在编译期把所有 Tiling、L1 布局、循环与 5 管道同步算明白并封装为 `.npub`；**Host CPU 侧驱动与运行时栈（`3.3`）** 负责把 `.npub` 按需喂给 `Global CSU` 并接管动态控制流（`seq_pos`、Tokenizer、Top-P、NMS）。

![图 0-1：Edge-AI NPU 全栈软件架构图（NPU 侧离线编译栈 + Host CPU 侧运行时调度栈）](assets/npu_software_stack_arch.svg)

---

## 1. NPU 算子库（3.1）

> **模块独立详细设计（LLD）与已落地逐算子实现直达**：[3.1 NPU 算子微内核详设（sw/kernels/docs/p1_kernels_lld.md）](../sw/kernels/docs/p1_kernels_lld.md)  
> - **已落地 4 大算子完整实现专节**：`gemm_int8`（第四章：`k_chunks=1/2/≥3` + K 尾块剥离 + `a_in_l1/b_in_l1` + `PPU_STORE` 融合）、`bias_add_int8` / `relu_int8` / `residual_add_int8`（第五章逐算子独立模板与事件流）。  
> - **架构边界已实装（[DEC-I2-KRN-SCHED-BOUNDARY（算子库与编译器解耦架构决议）](project_plan.md#54-全栈遗留问题待拍板决策与优化项动态台账open-backlog--optimization-tracker) · v2.2）**：确立并已在 Iter-1 4 算子实装 **类比 `GCC/ld ↔ libc` 融合架构**——`3.2` 编译器聚焦 **70% 固定通用 6 维全局优化 + 30% 前端 Macro-Pattern 插件 + 静态链接与 0 死锁证明**，`3.1` 算子库提供 **5 项白盒契约 `OpFamily` API + 两档策略池 `TacticPool` + `TensorBinding` + `hw_cost_primitives.py` + `TacticCostCache`**；同时全面遵循 [`docs/project_plan.md`](project_plan.md) **表 2-2（HW→SW 量化耦合与影响范围矩阵）** 管控硬件变更影响。

### 1.1 职责与目标
- **核心目标**：按 [DEC-I2-KRN-SCHED-BOUNDARY（算子库与编译器边界决议）](project_plan.md#54-全栈遗留问题待拍板决策与优化项动态台账open-backlog--optimization-tracker) 确立的 **5 项白盒契约 + 两档策略池（Tier-1 任意 Shape 保底 + Tier-2 热点特化 `TacticPool`）**，为视觉 CNN/ViT 与 3B–10B LLM 核心算子提供参数化、符号化的单 Tile 微核模板，实现 5 条异步管道并发、L1 Ping/Pong 双缓冲与双 Bank `ACC` 高效重叠；同时将 Tier-2 `TacticPool` 建设为未来 AI Agent 自动生成并零侵入注册高性能微核的标准插槽。
- **权责边界**：`sw/kernels/` 唯一 Owner；对外暴露 5 项白盒契约（几何/归约属性、Layout/Dtype 与**权重打包回调**、专属资源清单 `resources(env)`、基于共享原语库与 `ca_model` 标定缓存的 `query_tactics(env)` 报价、PPU 吸附与多核切分声明）及单 Tile 级 `emit_ops(tactic_ctx)`；**外层 `M/N` 空间循环、整图 Tiling、跨层 L1 条带级联与全局 L1 Arena 分配严格归 `3.2b`**，64-bit 机器码编码归 `3.2c`。

### 1.2 业界算子库对比与取舍

在动手写任何算子模板前，先厘清业界 5 种主流 NPU/GPU 算子库范式，明确 **为什么我们选“编译器全局 Tiling + 算子库参数化符号模板”**，以及后续性能优化的抓手在哪里。

**表 1-1：业界 5 大主流方案分层竞分与本项目取舍（明确区分“算子模板库”与“编译器接口参考”）**

| 分层归属 | 对标方案 | 核心范式与优势 | 在本项目（4T/20T 无 SU 端侧 NPU）下的痛点 | 本项目吸收与舍弃结论 |
| :---: | :--- | :--- | :--- | :--- |
| **算子库直接对标** | **NVIDIA CUTLASS** | 分层 C++ 模板（`Device → Kernel → Threadblock → Warp`），主循环双缓冲与 Epilogue 融合彻底模板化 | 面向有 SIMT 线程束与硬件指令缓存的 GPU；照搬到显式 5 管道信号量 NPU 会引入冗余抽象 | **吸收**：三段式主循环模板（Prologue / Steady / Epilogue）与 Epilogue 融合槽；**舍弃**：GPU 线程层级抽象 |
| **算子库直接对标** | **Huawei Ascend C / TBE** | 面向显式片上存储（L1/L0/UB）的 `Pipe + TQue` 双缓冲编程模型，算子与硬件流水线一一对应 | 单算子自管全片 L1 易形成“孤岛”，难以做跨层 Cascading（Conv1→Conv2 中间张量留 L1） | **吸收**：显式 5 管道队列与 `SET/WAIT_EVENT` 信用双缓冲；**舍弃**：算子独占 L1 模式，改由编译器做全局 Arena |
| **算子库直接对标** | **Arm CMSIS-NN / Ethos-U** | 端侧手工精调定长微核，体积极小、确定性强、零运行时开销 | 封闭宏算子难以灵活组合 FlashAttention-2 在线缩放、RoPE 与 W4A8 动态量化 | **吸收**：零运行时开销与确定性尾块处理；**舍弃**：封闭宏算子黑盒 |
| **编译器边界参考** | **OpenAI Triton** | Block 级 DSL：开发者只写单块算法，编译器负责全局调度与 SRAM 软流水 | 强依赖 LLVM/MLIR 与 SIMT 寄存器分配，Stage 1/2 自建 DSL 研发税过高（6–12 个月） | **吸收**：按 Tile Block 划清“算子写块内、编译器管全局”的边界；**舍弃**：初期自造 Block DSL |
| **编译器边界参考** | **Apache TVM TensorIR** | 把计算定义与调度参数（`split/reorder/cache_read`）解耦 | 小时级黑盒搜索难以精确约束 4 级硬件循环 + `@AGU` + 16 槽事件着色 | **吸收**：用 `TileSpec` 将“模板结构”与“Tile 参数”彻底解耦；**舍弃**：黑盒随机搜索 |

#### 为什么必须这么设计？（3 条第一性原理）
1. **为什么拆成“编译器管全局调度（`3.2b`）+ 算子库提供 5 项白盒契约与两档 `TacticPool`（`3.1`）”？**
   - **如果让算子库自己管全局 L1**：相邻算子（如 `RMSNorm → Linear` 或 `Conv → Conv`）无法把中间张量留在 L1 里做跨层条带级联，片外 DDR 带宽立刻翻倍。
   - **如果让编译器硬拼裸指令或塞满算子专属布尔开关**：像 FlashAttention-2 在线 Softmax（双 Bank `ACC` 原地 `ACC_RESCALE` + `VEC_REDUCE`）与自动生成微核这类强硬件特征的流水编排，无法靠通用 Pass 自动推导，且布尔开关会随算子增长线性膨胀。
   - **最优解**：彻底解耦——`3.2b` 保持通用稳定，专注跨层 L1 驻留、外层空间循环与全局策略择优；`3.1` 通过 `OpFamily` 5 项白盒契约上报资源、权重打包回调与 5 管道耗时报价（共享原语库粗筛 + `ca_model` 实测缓存优先），并在单 Tile `emit_ops(tactic_ctx)` 中统一消费通用 `TensorBinding(loc, already_loaded, keep_in_l1)`。新增任意 Tier-2 热点策略对 `3.2b` 实现 **0 代码改动**。
2. **为什么算子库输出符号化 `ScheduleOp`，而不是直接拼 64-bit 机器码？**
   - 这样算子库在 **ISA 位域未最终冻结前（Iter-0）就能零返工开工**，且同一套微核模板天然同时兼容 `Gen-1 4T (PHYS_K0=8)`、`KV260 (PHYS_K0=2/4)` 与 `Gen-2 20T`，只需读取不同 SKU 参数。
3. **核心微架构风险与防线**：
   - **双缓冲残余信用风险**：末块（Epilogue）漏排空 1 次 `EVT[war]` 会导致下个子图死锁或触发 `EVENT_OVF`——所有模板必须保证 `K_chunks == 1`、`K_chunks == 2`、`K_chunks >= 3` 三分支退出时 `EVT` 净变化量严格为 `0`。
   - **非 16 对齐尾块风险**：`M=13`、`C=3`、`N=25` 等必须通过 `tail_m / tail_n / tail_k` 参数化处理（`TMA` 行字节截断 + `pad_val = act_zp` 自动补零），严禁越界踩脏相邻 L1 Bank。
   - **Decode `M=1` 阵列利用率陷阱**：当 `m_tile == 1` 时必须自动开启 `gemv_fold_en = True`，把 `16×8×16` 脉动阵列折叠为向量-矩阵高吞吐模式，目标 DDR 权重带宽利用率 ≥ 80%。

### 1.3 TileSpec 契约与算子数据流

#### （1）源码仓目录结构（`sw/kernels/`）

```text
sw/kernels/
├── tile_spec.py          # 冻结单向契约：TileSpec / BufferSlice / EventBudget / QuantBinding
├── base.py               # MicroKernelTemplate 抽象基类、合法性断言与三分支双缓冲脚手架
├── registry.py           # 算子名 → 模板工厂注册表（供 3.2 编译器调度后段查询）
├── gemm_w4a8.py          # [Iter-1/2B] gemm_int8 / linear_w4a8_prefill / linear_w4a8_gemv_decode
├── conv_vision.py        # [Iter-2A] conv2d_im2col / dwconv_vec / resize_bilinear
├── attention.py          # [Iter-2B] flash_attn_online_softmax（双 Bank ACC 原地缩放）
├── elementwise_norm.py   # [Iter-2B] rmsnorm / rope / swiglu / custom_lut_act
└── collective_l2.py      # [Iter-3B] l2_allreduce_tp4（20T 四核跨核归约）
```

#### （2）冻结单向契约：`TileSpec` 与 `MicroKernelTemplate` 接口（`sw/kernels/tile_spec.py`）

```python
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

@dataclass(frozen=True)
class L1Slice:
    base_line: int            # 32B Line 地址（[0x0000, 0xBFFF]，由 3.2 l1_allocator 分配）
    line_count: int           # 单块占用 32B Line 数
    pp_xor: int = 0           # 双缓冲乒乓异或掩码（0 表示单缓冲；>0 须为 2 的幂且对齐）
    bank_group: int = 0       # 目标 L1 Bank Group（0..3），防 MXU A/B 同拍 Bank 冲突

@dataclass(frozen=True)
class EventBudget:
    # 全链路显式跨管道事件槽（取值 0..15 且两两互异，按算子按需分配，未用置 None，杜绝事件别名竞争）
    tma_to_mxu: Optional[int] = None   # RAW: TMA_LD → MXU
    mxu_to_tma: Optional[int] = None   # WAR: MXU → TMA_LD（双缓冲覆写保护）
    mxu_to_ppu: Optional[int] = None   # RAW: MXU → PPU
    ppu_to_st: Optional[int] = None    # RAW: PPU → TMA_ST
    tma_to_vec: Optional[int] = None   # RAW: TMA_LD → VEC（含 LUT_SRAM 预加载与标量控制槽同步）
    ppu_to_vec: Optional[int] = None   # RAW: PPU → VEC（FlashAttention S_j / L1_O 落盘）
    vec_to_mxu: Optional[int] = None   # RAW: VEC → MXU（FlashAttention 量化后 P_j / alpha 就绪）
    mxu_to_vec: Optional[int] = None   # WAR: MXU → VEC（P_j 消费完毕可覆写）
    vec_to_ppu: Optional[int] = None   # WAR: VEC → PPU（S_j 消费完毕可覆写）
    vec_to_st: Optional[int] = None    # RAW: VEC → TMA_ST（RMSNorm/FlashAttn 输出写回 DDR）

@dataclass(frozen=True)
class TileSpec:
    op_kind: Literal[
        "gemm_int8", "linear_w4a8_prefill", "linear_w4a8_gemv_decode",
        "conv2d_im2col", "dwconv_vec", "resize_bilinear",
        "flash_attn_online_softmax", "rmsnorm", "rope", "swiglu", "l2_allreduce_tp4"
    ]
    # 1. 逻辑分块、硬件尾块与 SKU 物理边界（单位：元素 / KB）
    m_tile: int               # 当前分块有效 M（尾块可 < 16）
    n_tile: int               # 当前分块有效 N（尾块可 < 16）
    k_tile: int               # 单次 K-Chunk 有效 K（W4 须为偶数对齐，gemv_fold 须对齐 K0）
    k_chunks: int             # K 维迭代总块数（决定走 K=1 / K=2 / K>=3 三分支）
    sku_l1_kb: int            # 当前 SKU 物理 L1 容量（Gen-1: 256 或 512，严禁硬编码 0xBFFF）
    act_dtype: str            # "INT8" | "FP16" | "BF16"
    wgt_dtype: str            # "INT8" | "INT4" | "FP16"
    out_dtype: str            # "INT8" | "FP16"
    # 2. 片上资源绑定（只读消费 3.2 分配结果，算子库严禁擅自修改）
    l1_bufs: Dict[str, L1Slice]     # 键名约定："a", "b", "scale", "bias", "res", "out", "scratch"
    acc_bank_id: int                # 主累加器 Bank：0 -> 0xC000 (16 KB), 1 -> 0xC800 (16 KB)
    acc_o_bank_id: Optional[int] = None  # FlashAttention 专用双 Bank：O 累加器 Bank（与 acc_bank_id 互异）
    ext_base_ids: Dict[str, int] = field(default_factory=dict)  # 外部基址槽号 0..7
    # 3. 融合后处理与特化开关
    quant_slot: int = 0             # CSR_QUANT_0..3 槽号
    postop_slot: int = 0            # CSR_POSTOP_0..3 槽号
    bias_en: bool = False
    res_add_en: bool = False        # 必须与 CSR_POSTOP[postop_slot].res_add_en 一致
    gemv_fold_en: bool = False      # m_tile == 1 时自动置 True
    # 4. 硬件事件与 AGU 预算（由 3.2 pipe_scheduler / loop_agu_lower 分配）
    events: EventBudget = field(default_factory=lambda: EventBudget(tma_to_mxu=0, mxu_to_tma=1, mxu_to_ppu=2, ppu_to_st=3))
    agu_slots: Dict[str, int] = field(default_factory=dict)  # 分配给本算子的 @AGU 槽号（0..7，两两互异）
    # 5. 算子专属扩展参数（Im2Col 参数、FlashAttn d_head、KV seq_pos 槽号、custom_lut_bank/lut_ext_base_id）
    extra: Dict[str, object] = field(default_factory=dict)
```

- **统一模板基类契约与强制校验铁律（`sw/kernels/base.py`）**：
  - `validate(spec: TileSpec) -> None` 发射前强制通过 6 条硬校验：
    1. **ACC 双 Bank 容量校验**：`acc_bank_id ∈ {0, 1}` 且 `ceil(m_tile/16)*ceil(n_tile/16)*1024B <= 16 KB`；若为 `flash_attn_online_softmax`，强制 `acc_o_bank_id ∈ {0, 1} - {acc_bank_id}` 且同步校验 `ACC_BANK1`（`ceil(m_tile/16)*ceil(d_head/16)*1024B <= 16 KB`）。
    2. **`pp_xor` 严格无串扰 + 展开全区间不重叠校验**：若 `pp_xor > 0`，强制 `pp_xor & (pp_xor - 1) == 0`、`(base_line & pp_xor) == 0` **且** `((base_line + line_count - 1) & pp_xor) == 0`（证明无进位串扰、Ping/Pong 严格不相交）；随后将所有 `L1Slice` 展开为物理区间集合（Ping `[base, base+cnt)` + 若有 `pp_xor` 则追加 Pong `[base^pp_xor, (base^pp_xor)+cnt)`），统一执行两两不重叠校验及物理上界校验（`< sku_l1_kb * 1024 // 32`）。
    3. **事件槽范围、互异性与 4-bit 防溢出校验**：`EventBudget` 中所有非 `None` 槽位均在 `[0..15]` 且两两互异；在途并发深度固定 ≤ 2（Ping/Pong），严防 4-bit 计数器（上限 15）溢出。
    4. **AGU 与数据对齐校验**：`agu_slots` 值域 `⊆ [0..7]` 且互异；`wgt_dtype == "INT4"` 时强制 `k_tile % 2 == 0`；`m_tile == 1` 且 `op_kind == "linear_w4a8_gemv_decode"` 时强制 `gemv_fold_en == True` 且 `k_tile` 对齐 `K0`；`custom_lut_act` 须提供合法 `extra["lut_bank"] ∈ [0..7]` 与 `extra["lut_ext_base_id"] ∈ [0..7]`。
    5. **尾块裁边契约**：当 `m_tile % 16 != 0` 或 `n_tile % 16 != 0` 时，模板向 `PPU_STORE` 与 `TMA_STORE_2D` 传递有效行宽/行字节数，硬件按有效边界截断写回，严禁踩脏相邻输出张量。
    6. **事件守恒与退场校验**：`emit(spec)` 单测强制静态断言模板内每个事件槽 `#SET == #WAIT`，且 `k_chunks` 任意取值下末尾均完成对最后一次 `TMA_ST` / `VEC` 的终态同步，确保整图进入 `HALT` 时 `EVT[0..15] == 0`。

#### （3）5 大核心算子块内数据流、三分支边界与精度契约详设

1. **`gemm_int8` / `linear_w4a8_prefill`（`gemm_w4a8.py`）**：
   - **三分支 `k_chunks` 模板（全分支保证 `#SET == #WAIT`）**：
     - `k_chunks == 1`：直通无循环（`TMA_LD(Ping) → SET/WAIT[tma_to_mxu] → MXU(acc=0) → SET/WAIT[mxu_to_ppu] → PPU_STORE → SET/WAIT[ppu_to_st] → TMA_ST`），零 `mxu_to_tma` WAR 事件；
     - `k_chunks == 2`：展开 2 步 Ping/Pong（Chunk 0→Ping 与 Chunk 1→Pong 并发预取，免 `LOOP_BEGIN/END`，同样零残余 `mxu_to_tma` 信用）；
     - `k_chunks >= 3`：标准 **Prologue（预取 Chunk 0/1 + 算 Chunk 0 产 1 枚 WAR 信用）→ 稳态 `LOOP(cnt = k_chunks - 2)`（每轮各消 1 枚/产 1 枚 RAW 与 WAR，配对 `@AGU` 翻转 Ping/Pong）→ Epilogue（先 `WAIT_EVENT(TMA_LD, mxu_to_tma)` 排空末轮残余 WAR 信用，再消费末枚 RAW 算末块 → `PPU_STORE` → `TMA_ST`）**。
   - **W4A8 分组反量化**：自动下发 `CSR_WGT_DEQUANT`（`group_size=64` 或 `128`，Scale/ZP 随 Weight Tile 同步预取入 `l1_bufs["scale"]`），`IBUF_B` 在微架构层透明完成 W4→INT8 解包。
   - **Worked Example（`gemm_int8, k_chunks=3` 事件计数逐段追踪，验证退场全 0）**：

**表 1-2：`gemm_int8`（`k_chunks=3`）三阶段事件计数守恒追踪**

| 阶段 | `tma_to_mxu (RAW)` 净变化 | `mxu_to_tma (WAR)` 净变化 | `mxu_to_ppu` 净变化 | `ppu_to_st` 净变化 |
| :--- | :---: | :---: | :---: | :---: |
| **Prologue**（Load C0/C1 + MXU C0） | `+2 - 1 = +1` | `+1` | `0` | `0` |
| **Steady Loop**（1 轮：Load C2 + MXU C1） | `+1 - 1 = 0`（累计 `+1`） | `-1 + 1 = 0`（累计 `+1`） | `0` | `0` |
| **Epilogue**（排空 WAR + MXU C2 + PPU + ST） | `-1 = 0` | `-1 = 0` | `+1 - 1 = 0` | `+1 - 1 = 0` |
| **退场净余量（`HALT` 硬约束）** | **`0`** | **`0`** | **`0`** | **`0`** |

2. **`linear_w4a8_gemv_decode`（`gemm_w4a8.py`）**：
   - 针对 `M=1` 权重带宽受限场景：激活向量常驻 `L1`（体积仅 `K` 字节，无需双缓冲），权重按 `N_tile × K_tile` 在 `L1` 做 Ping/Pong 双缓冲；设置 `CSR_MXU_SHAPE.gemv_fold_en = 1`，让单拍读取的 `16×8×16` 权重直接对同一行激活做全阵列并行归约，消除 15/16 算力浪费。
3. **`conv2d_im2col` / `dwconv_vec` / `resize_bilinear`（`conv_vision.py`）**：
   - **标准 Conv2D**：用 `TMA_LOAD_IM2COL(out_layout=0: MXU 分形排布)` 在搬运通路随路展开滑窗并按 `CSR_TMA_LD_SHAPE.pad_val = act_zp` 自动补零，后续主循环 100% 复用 `gemm_int8` 三分支双缓冲骨架。
   - **DWConv**：不走 `MXU`（利用率仅 1/16），改由 `TMA_LOAD_IM2COL(out_layout=1: Flat 平铺)` + `VEC_FMA` 逐通道累加完成，兼顾面积与吞吐。
   - **Resize**：走 `TMA_RESIZE`（挂在 `TMA_LD` 管道），按 `RESIZE_CTRL(y_off, x_off)` 全局坐标分块避免接缝错位，并与前一层 `TMA_ST` 全双工并发。
4. **`flash_attn_online_softmax`（`attention.py`）**：
   - 以 `Q_tile` 常驻 `L1`，占用双累加器（`ACC_BANK0` 存打分 `S_j`，`ACC_BANK1` 常驻输出 `O`），外循环遍历 `KV_tile`（每次加载 `K_j / V_j` 入 `L1` 双缓冲）：
     ① `MXU_GEMM(Q · K_j^T, acc_en=0)` 写入 `ACC_BANK0` →
     ② `PPU_STORE(ACC_BANK0 → L1_S)` + `SET/WAIT[ppu_to_vec]`（Causal Mask 由 `VEC_CMP + VEC_SEL` 无分支填 `-inf`）→
     ③ `VEC` 管道内按序执行 `VEC_REDUCE(MAX)` 求新行最大值 `m_new`、`VEC_SFU(EXP)` 算逐行修正因子 `alpha_l1[0..M-1] = exp(m_old - m_new)` 与 `P_j`、`VEC_REDUCE(SUM)` 更新分母 `l_new`（**归约内部强制 FP32 累加防溢出**），并经 `VEC_QUANT` 将 `P_j` 量化回 `MXU` 输入精度写回 `L1_P`，随后 `SET/WAIT[vec_to_mxu]`（及 `vec_to_ppu` 释放 `L1_S`）→
     ④ **首轮分枝保护**：**`j == 0` 时跳过 `ACC_RESCALE`，直接 `MXU_GEMM(P_0 · V_0 → ACC_BANK1, acc_en=0)` 清零初始化（彻底杜绝未初始化 `ACC_BANK1` 产生 `0 * NaN` 污染）**；**`j > 0` 时**先执行 **`ACC_RESCALE(ACC_BANK1, alpha_l1_addr)`**（Prefill 按 L1 行向量逐行缩放，Decode `M=1` 走标量广播），再 `MXU_GEMM(P_j · V_j → ACC_BANK1, acc_en=1)` 原地累加 →
     ⑤ **合规出 ACC 归一化写回**：末轮先执行 `PPU_STORE(ACC_BANK1 → L1_O)` + `SET/WAIT[ppu_to_vec]`（`VEC` 不直读 `ACC`），再由 `VEC_SFU(RECIP)` 算 `1/l_i` 与 `VEC_MUL(L1_O, inv_l, row_bcast_en=1)` 归一化，最后 `SET/WAIT[vec_to_st]` → `TMA_STORE_2D` 写回 DDR，**全程大中间矩阵 $S/P$ 零落 DDR**。
5. **`rmsnorm` / `rope` / `swiglu` / `custom_lut_act`（`elementwise_norm.py`）**：
   - **RMSNorm（统一 L1 行向量路径，零 `PIPE_ISSUE` 停顿且原生支持 `m_tile >= 1`）**：`VEC_REDUCE(SQSUM, FP32)` 写入 L1 临时行向量 `l1_bufs["scratch"]`（长度 `m_tile` FP32 元素）→ 在 `VEC` 管道内按序直接执行 `VEC_MUL(1/D)` → `VEC_ADD(eps)` → `VEC_SFU(RSQRT)`（全在 `VEC` 内部保序执行，无标量 RAW 冒险）→ `VEC_MUL(row_bcast_en=1)` 乘输入与权重 `gamma`（仅当某算子确需把标量交给前端 `LOOP_BEGIN / CFG_SET` 控制流时，才落入 `S4..S255` 并显式插 `WAIT_EVENT(PIPE_ISSUE)`）。
   - **RoPE**：Interleaved 模式走 `VEC_PERM(PAIR_SWAP)` + `VEC_MUL/FMA`；NeoX 模式当 `x[0:D/2]` 与 `x[D/2:D]` 在 L1 连续排布时，直接用基址偏移 `L1_x` 与 `L1_x + D/2` 喂给 `VEC_MUL/FMA`（零拷贝开销；仅非连续排布时调用 `TMA_COPY_L1` 重排）。
   - **自定义激活扩展**：若 `extra["lut_bank"]` 非空，模板前置 `TMA_LOAD_2D` 从 `extra["lut_ext_base_id"]` 预加载查找表至 `LUT_SRAM (0xE000–0xE07F)` + `SET/WAIT[tma_to_vec]`，再调 `VEC_SFU(sfu_func_id = 8 + lut_bank)`。

**表 1-2：`3.1 NPU 算子库` 核心 Micro-Kernel 覆盖矩阵与分迭代门禁（`实测列待 Iter-1/2/3 填充`）**

| 算子家族 | 核心 Micro-Kernel 模板 | 核心调用管道原语 | 交付阶段 | 单算子目标 MFU / 精度门禁 | 实测状态 |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **基础矩阵与激活** | `gemm_int8` / `bias_relu` / `res_add` | `TMA_LOAD_2D` + `MXU_GEMM` + `PPU_STORE` | `Iter-1` | 0 ULP vs. PV；稳态 MFU ≥ 55% | `待 Iter-1 填充` |
| **视觉 CNN** | `conv2d_im2col` / `dwconv_vec` / `resize_bilinear` | `TMA_LOAD_IM2COL` / `VEC_FMA` / `TMA_RESIZE` | `Iter-2A` | 0 ULP vs. PV；YOLOv8s 主干 ≥ 55% | `待 Iter-2A 填充` |
| **LLM 线性与量化** | `linear_w4a8_prefill` / `linear_w4a8_gemv_decode` | `MXU_GEMM(W4A8, gemv_fold)` + `PPU_STORE` | `Iter-2B` | 0 ULP vs. PV；Decode 带宽利用率 ≥ 80% | `待 Iter-2B 填充` |
| **LLM 注意力与非线性** | `flash_attn_online_softmax` / `rmsnorm` / `rope` / `swiglu` | `ACC_RESCALE` + `VEC_REDUCE` + `VEC_SFU` + `VEC_PERM` + `TMA_KV_APPEND` | `Iter-2B` | 符合 `npu_isa_v1.md` / `npu_isa_v1.jsonc` 数值容差 | `待 Iter-2B 填充` |
| **20T 集群通信** | `l2_allreduce_tp4` | `TMA_STORE/LOAD(L2)` + `BARRIER` + `VEC_ADD` | `Iter-3B` | 4 核与单核参考 Bit-Exact 一致 | `待 Iter-3B 填充` |

### 1.4 跨模块白盒契约 v2 与复杂形态走查

为消除早期 2D `(M, K, N)` 维度锁死、单向资源上报漏查非 L1 稀缺资源、角色绑定二分硬编码及后端反猜同步点等机制短板，架构席位 `1.3` 在 `sw/compiler/ir/op_contract.py` 冻结 **5 项白盒契约 v2**（`sw/kernels/base.py` 保留向后兼容重导出），由 `3.1 / 3.2b / 3.2c` 共同遵循：

```mermaid
flowchart LR
    B["3.2b 调度器<br/>下传 TacticEnv + TacticBudget"] --> K["3.1 算子库 OpFamily<br/>查询策略与资源报价"]
    K --> P["TacticProposal + Demand<br/>fits_budget() 全维校验"]
    P --> L["3.2b 规划器<br/>bind_roles() + L1/Loop 下沉"]
    L --> E["3.1 emit_segment()<br/>KernelSegment + SyncAnchor"]
    E --> C["3.2c 静态链接器<br/>按锚点精确缝合跨段事件"]
```

**图 1-1：跨模块白盒契约 v2 双向参数流与跨段同步闭环**

#### （1）Contract v2 精确数据结构字段与双向参数流

**表 1-3：跨模块白盒契约 v2 核心数据结构字段与双向流定义（`sw/compiler/ir/op_contract.py`）**

| 数据结构 | 参数流向 | 核心字段与精确类型原型 | 架构职责与硬约束 |
| :--- | :---: | :--- | :--- |
| **`TensorShapeSpec`** | `3.2b → 3.1` | `name: str`, `dims: Tuple[Tuple[str, int], ...]`, `dtype: str = "INT8"`, `layout: str = "ND"`, `halo: Dict[str, Tuple[int, int]]` | 泛化 N 维张量表达（支持 2D/3D/4D 与滑窗 Halo 边界），消除 2D `(M, K, N)` 锁死 |
| **`TacticBudget`** | `3.2b → 3.1` | `avail_l1_bg_lines: Tuple[int, int, int, int]`, `avail_acc_banks: int = 2`, `avail_lut_bytes: int = 4096`, `avail_agu_slots: int = 8`, `avail_hw_loop_levels: int = 4`, `avail_event_slots: Tuple[int, ...] = (0,1,2,3,4,5,13)` | 下传当前剩余片上预算（`from_sku_params` 按 `l1_kb`/`L1_KB` 与 `COMMON_PARAMS["L1_BANK_GROUPS"]` 派生）；配合 `ResourceDemand.fits_budget(budget, pinned_roles=...)` / `budget_violations(...)` 排除已常驻 `pinned_roles`（防与已扣减的 `avail_l1_bg_lines` 双重扣减），并统一拦截 L1 分 BG/总量、ACC Bank 与 `acc_bytes`（`uses_acc=True` 时 `≤ avail_acc_banks × ACC_BANK_KB × 1024`）、LUT、AGU、循环深度与 Event 越界 |
| **`TacticEnv`** | `3.2b → 3.1` | `sku_name`, `sku_params`, `tensor_shapes: Dict[str, TensorShapeSpec]`, `op_attrs: Dict[str, Any]`, `budget: TacticBudget`, `external_tile_constraints: Dict[str, int]`, `pinned_inputs: Dict[str, L1Slice]`, `consumer_count_out: int = 1`（保留 `m/k/n_total` 兼容） | 双向调度上下文：既下传剩余预算与上游已驻留 `L1Slice`，又通知多消费者扇出数 `consumer_count_out` |
| **`TacticProposal`** | `3.1 → 3.2b` | `tile_axes: Dict[str, int]`, `chunk_axes: Dict[str, int]`, `strip_axis: Optional[str]`, `strip_row_stride_lines: int`, `candidate_layouts: Dict[str, str]`, `supported_consumer_modes: Tuple[str, ...] = ("ddr","single_l1","strip_l1")`（保留 `m/k/n_tile`、`resources`、`pipe_cycles` 兼容） | 泛化分块报价、条带级联步长与多消费者模式声明，支撑跨层 Multi-Tile 条带级联与 Layout 协同 |
| **`TensorRoleSpec`** | `3.1 → 3.2b` | `role: str`, `direction: "in"|"out"|"scratch"`, `input_index: Optional[int]`, `is_weight: bool = False`, `optional: bool = False`, `l1_bg: int = 0` | 挂载于 `OpTrait.role_specs`，配合 `OpFamily.bind_roles()` 彻底替代 `if trait.uses_acc` 二分硬编码 |
| **`OpTrait` & `OpFamily`** | `3.1 ↔ 3.2b` | `OpTrait` 新增 `role_specs`、`cascadable_strip_axes: Tuple[str, ...]`；`OpFamily` 新增 `bind_roles(...)`、`resources_for_axes(tile_axes, chunk_axes, env)`、`emit_segment(spec)` | 100% 向后兼容 2D 算子（默认回落旧 `resources()`），同时支持任意多输入/N 维算子零侵入注册 |
| **`SyncAnchor`** | `3.1 → 3.2c` | `kind: "l1_read_start"|"l1_read_end"|"l1_write_start"|"l1_write_end"`, `pipe: str`, `role: str`, `op_index: int`, `loop_depth: int = 0` | 显式标注单段指令对 L1 缓冲的读/写起止锚点与循环嵌套层数，消除 `3.2c` 反向猜测复杂循环体 |
| **`KernelSegment`** | `3.1 → 3.2c` | `ops: Tuple[Any, ...]`, `anchors: Tuple[SyncAnchor, ...]`, `used_events: Tuple[int, ...]` | 携带符号指令流、同步锚点与块内已占事件槽，供 `3.2c` 静态链接器无冲突分配 `EVT[6..14]` |

#### （2）全目标复杂算子纸面实例化走查（验证零修改契约签名）

以下 3 组代表性未来复杂形态均基于 `GEN1_4T`（`L1 = 256 KB = 8,192 Lines`，4-BG 每组 `2,048 Lines`，双 Bank `ACC = 32 KB`，`LUT = 4 KB`，`AGU = 8`，`HW Loop = 4`）完成契约字段级实例化，验证无需改动任何契约签名即可完整表达：

**表 1-4：3 组未来复杂算子的 Contract v2 纸面实例化走查表**

| 走查维度 | ① `4D Conv2D(1,64,64,64)+Halo(1,1) → Conv2D` 条带级联 | ② `3D 2-Pass Online Softmax(1,2048,4096)` 切归约轴 | ③ `Q×K^T → Softmax → ×V` Attention + `X → {Q,K,V}` 共享 L1 |
| :--- | :--- | :--- | :--- |
| **`TensorShapeSpec`** | `x: (("N",1),("H",64),("W",64),("C_in",64))` `INT8/NHWC`, `halo={"H":(1,1),"W":(1,1)}`; `w: (3,3,64,64)` | `x: (("B",1),("S",2048),("D",4096))` `FP16/ND`（整行 `8 KB`，全张量 `16 MB >> 256 KB L1`） | 上游 `X: (("M",64),("K",128))` `INT8`；Attention `q/k/v: (("B",1),("H",4),("S",64),("D",64))` `FP16/BHSD` |
| **`OpTrait` 与 `role_specs`** | `supported_ranks=(4,)`, `uses_acc=True`, `cascadable_strip_axes=("H",)`; `role_specs`: `x(in,0,BG0)`, `w(in,1,wgt,BG1)`, `bias(in,2,opt,BG2)`, `out(out,0,BG2)` | `online_reduction_mode="2-pass"`, `reduction_axes=("D",)`, `uses_acc=False`, `supported_ranks=(2,3)`; `role_specs`: `x(in,0,BG0)`, `scratch_ml(scratch,BG2)`, `out(out,0,BG2)` | `uses_acc=True`, `online_reduction_mode="1-pass"`, `cascadable_strip_axes=("S_q",)`; `role_specs`: `q(in,0,BG0)`, `k(in,1,BG1)`, `v(in,2,BG3)`, `mask(in,3,opt,BG2)`, `scratch_s(scratch,BG2)`, `out(out,0,BG2)` |
| **`TacticEnv` & `TacticBudget`** | `Conv2` 接收 `external_tile_constraints={"H":8}`, `pinned_inputs={"x": L1Slice(0x0000,1280,BG0)}`, `avail_l1_bg_lines=(768,2048,2048,2048)` | `avail_l1_bg_lines=(2048,2048,2048,2048)`, `avail_lut_bytes=4096`, `avail_event_slots=(5,13)` | `X` 投影接收 `consumer_count_out=3`，`X` 常驻 BG0 (`256 Lines`) 后向 `Q/K/V` 传递 `pinned_inputs` 与扣减后的 `avail_l1_bg_lines=(1792,2048,2048,2048)`；Attention 需 `avail_acc_banks=2` |
| **`TacticProposal` 分块与级联** | `tile_axes={"H":8,"W":64,"C_in":64,"C_out":64}`, `chunk_axes={"H":8,"W":1,"C_in":1,"C_out":1}`, `strip_axis="H"`, `strip_row_stride_lines=128`, `supported_consumer_modes=("ddr","strip_l1")` | `tile_axes={"B":1,"S":16,"D":512}`, `chunk_axes={"B":1,"S":128,"D":8}`, `loop_order="S_D_2PASS"`, `supported_consumer_modes=("ddr","strip_l1")` | `X` 投影输出 `keep_in_l1=True` 省去 `2×` 重复 DDR 读；Attention `tile_axes={"S_q":16,"S_kv":64,"D":64}`, `chunk_axes={"S_q":4,"S_kv":1}` |
| **`ResourceDemand` & `fits_budget()`** | `x=1,280L(40 KB)`（含 Halo `8+2` 行，已常驻 BG0）、`w=1,152L(36 KB)`、`out=1,024L(32 KB)`，合计 `108 KB ≤ 256 KB`；`fits_budget(budget, pinned_roles=("x",))` 排除已常驻 `x` 后仅校验新增 `w(1,152L@BG1)` 与 `out(1,024L@BG2)`（不与 `avail_bg0=768` 双重扣减），`acc_banks=1(16 KB)`、`agu=5`、`loop=2` → **PASS** | `x_pp=1,024L(32 KB)`、`scratch_ml=4L(128 B)`、`out=512L(16 KB)`；`uses_acc=False (acc_bytes=0)` 不受 `16 KB` ACC 限制；`lut=1,024 B`、`agu=4`、`loop=2` → **PASS** | `q/k_pp/v_pp/out` 分置 4-BG；`acc_banks=2(32 KB: Bank0=S_j, Bank1=O)`、`lut=1,024 B`、`agu=6`、`loop=2`；若 `avail_acc_banks=1` 则 `fits_budget()` 自动拒绝防冲突 → **PASS** |
| **`KernelSegment` & `SyncAnchor`** | `Conv1` 标 `l1_write_end(PPU,"out",depth=1)`，`Conv2` 标 `l1_read_start(TMA_LD,"x",depth=1)` 与 `l1_read_end(MXU,"x",depth=1)`；`3.2c` 用 `EVT[6..7]` 精确缝合条带 RAW/WAR | 标 `l1_read_start/end(VEC,"x",depth=1)` 与 `l1_write_end(VEC,"out",depth=1)`，`used_events=(5,13)`，`3.2c` 零猜测识别 2-Pass 循环边界 | `Q/K/V` 投影共享 `X` 读锚点（3 消费者均结束后释放 `X`）；Attention 在 `loop_depth=1`（KV 循环）标 `q/k/v/out` 锚点，`3.2c` 准确在循环外插跨段事件 |

**表 1-5：冻结 IR 与 Contract v2 白盒契约测试用例总表（TC-IR-01..10 · 5 要素 Coding-Ready 规格）**

| TC-ID | 测试函数（`sw/compiler/ir/test_ir_contracts.py`） | 前置配置（SKU / 契约对象） | 精确激励输入与边界构造 | 精确预期判据 |
| :---: | :--- | :--- | :--- | :--- |
| **TC-IR-01** | `test_isa_ssot_count` | 从 `arch/configs/npu_isa_v1.jsonc` 加载 `INSTRUCTIONS` 真源 | 读取指令表长度与 `"MXU_GEMM"` 表项的 `(InsnClass, opcode)` | `len(INSTRUCTIONS) == 39` 且 `INSTRUCTIONS["MXU_GEMM"][0] == InsnClass.MXU` |
| **TC-IR-02** | `test_graph_ir_roundtrip` | 构造空图上下文，目标子图 `target="NPU"` | `GraphIR(model_name="mlp_2layer")`：张量 `x(16,64) INT8`、`w(64,16) INT8 is_const=True`、`y(16,16) INT8`，单节点 `Linear(fc0)` 经 `to_json() → from_json()` 往返 | `g.validate()` 零异常；反序列化后 `g2.model_name == "mlp_2layer"` 且 `g2.tensors["x"].shape == (16, 64)` |
| **TC-IR-03** | `test_tilespec_validation_and_pp_xor_guard` | `op_kind="gemm_int8"`、`acc_bank_id=0`、默认 `256 KB` L1 | ① 合法：`m/n/k=(16,64,64), k_chunks=4`，`a@0x0000(32L, pp_xor=0x1000)`、`b@0x0100(128L, pp_xor=0x1000)`、`out@0x0400(32L)`；② 越界/混叠反例：`a@0x1000(32L, pp_xor=0x1000)`（`base & pp_xor != 0`） | ① `good.validate()` 零异常；② `bad_xor.validate()` 必抛 `ValueError` |
| **TC-IR-04** | `test_event_conservation_and_overflow` | 新建 `EventSlotBudget()` 空白计数账本 | ① 配对用例：`record_set(1<<0)` 后 `record_wait(1<<0, consume=True)`；② 泄漏反例：`record_set(1<<1)` 无对应消费 | ① `eb.verify_balanced()` 通过；② `eb2.verify_balanced()` 必抛 `ValueError` |
| **TC-IR-05** | `test_npub_pack_unpack_crc` | 单条 `HALT(InsnClass.SYS, 0x3F)` 的 `MachineProgram("sg0")` | ① `pack_npub(cmd, wgt_bytes=b"\x01\x02\x03\x04", arena_size=4096)` 打包并 `unpack_npub`；② 反例：末字节 `^= 0xFF` 篡改 `payload_crc32` | ① 还原 `hdr.isa_major == 1`、`cmd/wgt` 逐字节全等、`const == b""`；② 篡改包 `unpack_npub` 必抛 `ValueError` |
| **TC-IR-06** | `test_2d_gemm_contract_v2_and_backward_compat` | `_DummyGemmFamily`、`GEN1_4T (256 KB)` 与 `GEN2_20T (512 KB)` 双 SKU | ① `TacticEnv` 仅填 `tensor_shapes={"a":(64,128), "b":(128,64)}` + `consumer_count_out=3`；② 测试 `TacticBudget.from_sku_params(GEN2_20T)` 与 `{"L1_KB": 512}`；③ `bind_roles` 测 2 输入与 4 输入、`resources_for_axes({"M":32,"K":64,"N":32})` 与 `TacticProposal` 自动同步 | ① 自动推导 `(m,k,n)=(64,128,64)`、`shape_key="64x128x64"`、`GEN1_4T` 4-BG 各 `2048L`；② `GEN2_20T` 4-BG 各 `4096L`（合计 `16384L`）；③ 可选 `bias/res` 自动适配、`fits_budget` 通过且 `prop.tile_axes/chunk_axes` 精确同步 |
| **TC-IR-07** | `test_4d_conv2d_halo_strip_cascading` | `GEN1_4T`，剩余预算 `avail_l1_bg_lines=(768, 2048, 2048, 2048)`，`pinned_inputs={"x": L1Slice(0x0000, 1280L, BG0)}` | 构造 4D `x(1,64,64,64) NHWC halo={"H":(1,1),"W":(1,1)}` 与 `w(3,3,64,64)`、`external_tile_constraints={"H":8}`；`ResourceDemand` 含 `x=1280L@BG0, w=1152L@BG1, out=1024L@BG2, acc=16384B`；分别测试无 `pinned_roles`、传 `pinned_roles=("x",)` 及 `TacticPool.query(..., filter_by_budget=True)` | ① 未传 `pinned_roles` 时 `fits_budget` 为 `False` 且违例含 `"l1_bg0"`；② 传 `pinned_roles=("x",)` 时 `fits_budget == True`、`violations == ()`；③ `TacticPool.query` 自动排除 `env.pinned_inputs` 保留 `"conv_strip_h8"`，`strip_axis == "H"` 且 `strip_row_stride_lines == 128` |
| **TC-IR-08** | `test_3d_2pass_online_softmax_and_sync_anchors` | `GEN1_4T`，3D `logits(1, 2048, 4096) FP16`，`uses_acc=False, online_reduction_mode="2-pass"` | ① `d_tile=512` 资源：`x=512L(PP)@BG0, scratch_ml=4L@BG2, out=512L@BG2, lut=1024B, agu=4, loop=2`；② 合法 `KernelSegment`（6 条指令 + 4 个 `SyncAnchor` + `used_events=(5,13)`）；③ 6 类反例：`invalid_kind`、`INVALID_PIPE`、空 `ops`、`op_index=1/5` 越界、`used_events=(16,)` | ① `dem.fits_budget(env.budget) == True`；② `seg.validate()` 通过且 `anchors_for_role("out","l1_write_end")` 长度为 `1`，`pipe="CTRL"` 放行；③ 全部 6 类非法构造均抛 `ValueError` |
| **TC-IR-09** | `test_attention_multi_role_and_shared_l1_multi_consumer` | `_DummyAttentionFamily`（4 必填+1 可选角色：`q/k/v/mask/out`）与 `GEN1_4T` | ① 正例：`bind_roles(["q_t","k_t","v_t","causal_mask"], ["attn_out"])`；② 反例：缺必填 `"v"` 仅传 `["q_t","k_t"]`；③ 多消费者：`TacticEnv(64,128,128, consumer_count_out=3)` | ① 精确返回 5 角色字典；② 缺必填输入抛 `ValueError`；③ `env_x.consumer_count_out == 3` 透传不丢 |
| **TC-IR-10** | `test_resource_demand_fits_budget_rejects_all_overflows` | 紧预算 `base_budget`: `4-BG=(1024×4)`, `acc_banks=1`, `lut=2048B`, `agu=6`, `loop=2`, `events=(0..5,13)` | 依次构造 1 组基线正例 + **7 类独立单维超限反例**：① `BG0` 双缓冲 `600L→pp_span 2048 > 1024`；② `acc_banks=2 > 1`；③ `acc_bytes=20480 > 16384`；④ `lut=4096 > 2048`；⑤ `agu=7 > 6`；⑥ `loop=3 > 2`；⑦ 越权占保留槽 `events=(6,)`；并测 `TacticPool.query(filter_by_budget=True)` | 正例通过；7 类超限反例 `fits_budget` 均返回 `False` 且 `budget_violations` 命中对应维度标签；`TacticPool.query` 自动剔除不可行提案仅留合法项 |

### 1.5 演进计划
- **`Iter-0`（当前）**：已通过红队专项审查并完成 P0/P1 修复；与 `1.3`、`3.2` 联合签核冻结 `sw/kernels/tile_spec.py` 与 `base.py`。
- **`Iter-1`**：交付 `gemm_int8`（含 `K=1/2/≥3` 与非 16 对齐尾块）及 Bias/ReLU/Residual 融合模板，通过 `4.2 Kernel QA` FP64 交叉验证与边界压测。
- **`Iter-2A / 2B / 3B`**：依次补齐视觉、LLM 全家桶与 20T L2 All-Reduce 模板并填报表 1-2 实测 MFU。

---

## 2. 编译器架构（3.2）

> **编译器全套独立详细设计（建议按顺序阅读 · 点击直达）**：
> - **① `3.2` 编译器总体架构、用户使用指南与串联示例（首选入口）**：[sw/compiler/docs/3.2_compiler_overview_lld.md](../sw/compiler/docs/3.2_compiler_overview_lld.md)（含 `npuc` 客户命令行手册、量化/反量化全通路落点、两级分块与 5 车道异步时间轴及具象 IR 数据结构串联）
> - **② `3.2a` 前端与量化**：[sw/compiler/docs/3.2a_frontend_quant_lld.md](../sw/compiler/docs/3.2a_frontend_quant_lld.md)
> - **③ `3.2b` 调度与 L1 规划**：[sw/compiler/docs/3.2b_scheduler_l1_lld.md](../sw/compiler/docs/3.2b_scheduler_l1_lld.md)
> - **④ `3.2c` 代码生成与打包**：[sw/compiler/docs/3.2c_codegen_npub_lld.md](../sw/compiler/docs/3.2c_codegen_npub_lld.md)

### 2.1 三段解耦边界
- **核心目标**：保持编译器底座通用稳定，以确定性离线算法接管无 SU 硬件省下的动态控制复杂度，输出 100% 静态可校验、零死锁、高 MFU 的 `.npub` 可执行包；同时支撑 `3.1` Tier-2 `TacticPool` 零侵入扩展与自动化算子评测闭环。
- **3 个子 Agent 单向解耦边界（严禁循环依赖）**：
  1. **前端与量化子 Agent（Pass 1–2）**：负责 `sw/compiler/frontend/` & `midend/`，通过 Layer A 声明式能力表驱动通用 PPU 尾融合 + Layer B `MacroFusionRegistry` 插件挂载宏融合，输出量化后的静态 **`GraphIR`**；
  2. **调度与 L1 规划子 Agent（Pass 3–4）**：负责 `sw/compiler/backend/` 前段（`tiler / l1_allocator / loop_agu_lower` 及全局策略择优），消费 `3.1` 的 5 项白盒契约（权重打包回调、共享原语库报价与 `ca_model` 实测缓存）完成全局 L1/L2 驻留、外层空间循环与跨层条带级联，构造通用 `TacticContext(TensorBinding)` 下发 `3.1`（不再在 `3.2b` 私有硬编码 `weight_packer` 与独立 GEMM `cost_model`）；
  3. **代码生成与打包子 Agent（Pass 5–6）**：负责 `sw/compiler/backend/` 后段（`pipe_scheduler / csr_optimizer / codegen`）与 `sw/compiler/ir/`，接收 `3.1` 符号段 `KernelSegment`，完成跨段事件缝合、CSR LICM、16 槽静态死锁校验与 **`.npub`** 封装。

### 2.2 业界编译器对比与取舍

#### （1）决定编译器形态的 6 个芯片物理硬约束
1. **无核内标量 CPU（No SU）**：仅含 `S0..S255`、4 级硬件循环与 `@AGU0..7`，循环边界、非对齐尾块与 Ping/Pong 必须在静态期编排为无分支确定性指令流；
2. **显式 5 管道异步执行**：`TMA_LD(0)`/`TMA_ST(1)`/`MXU(2)`/`PPU(3)`/`VEC(4)` 全靠编译器插 16×4-bit `SET_EVENT/WAIT_EVENT` 保证 RAW/WAR/WAW；
3. **显式多 Bank `L1` + 双 Bank `ACC`**：无硬件 Cache，编译器全权负责静态生命周期、32B Line 对齐、`pp_xor` 双缓冲与 Bank 冲突规避；
4. **6-bit 分组 48b Shadow CSR + 按值快照**：可顺序改写无 WAR 冒险，但需做 LICM 与差分消冗余并保护循环回边一致性；
5. **分层所有权清晰**：Tiling/L1/5 管道编排 100% 归编译器；Host Runtime 仅做薄绑定与提交；`Global CSU` 永不解析图；
6. **机器真源零漂移**：全部 39 条编码、位域、CSR 与保留位 100% 由 `arch/configs/npu_isa_v1.jsonc` 驱动，严禁硬编码。

#### （2）业界 5 大主流 NPU 编译器深度竞分与取舍
- **Arm Ethos-U Vela / Regor**：*吸收* 早期纯 Python 轻量主骨架（热点再按需下沉 C++）、SRAM-first Cascading、Hillclimb 静态 Arena 与自定义算子回退；*舍弃* 其粗粒度封闭宏算子限制，自己补齐 4 级 HW Loop/`@AGU` 与 5 管道信号量调度。
- **MLIR + IREE**：*吸收* `GraphIR → ScheduleIR → MachineIR` 多层 IR 严格隔离（Stage 3 可选配 TOSA/Linalg 前端桥）；*舍弃* Stage 1/2 直接上重型 C++ LLVM/MLIR 全家桶，避免 5–10× TableGen 适配税。
- **Apache TVM（Relax / TensorIR / BYOC）**：*吸收* BYOC 能力表 + Union-Find 最大无环子图切分与 Pattern 宏算子融合；*舍弃* `MetaSchedule` 小时级黑盒盲搜，改用透明微架构的毫秒级 Roofline 解析代价模型。
- **Intel OpenVINO NPU（VPUNN）**：*吸收* Task 级 5 管道重叠周期建模与 Prefill 分桶 + Decode `seq=1` 静态化；*舍弃* 神经网络版 VPUNN NN。
- **Huawei CANN & NVDLA/Gemmini**：*吸收* 5 管道信号量双缓冲（Prologue/Steady/Epilogue）、离线 Macro-Tile 分形权重重排与 ONNX Runtime EP 集成范式；*舍弃* CANN 重型运行时图引擎（GE）与核内标量编程栈。

### 2.3 三层 IR 与 .npub 容器

#### （1）编译器代码仓目录结构（`sw/compiler/`）

```text
sw/compiler/
├── cli.py                     # CLI 入口: npuc compile model.onnx --sku gen1_4t -o model.npub
├── isa_spec.py                # 读取 arch/configs/npu_isa_v1.jsonc（唯一硬件真源加载器 + CSR 所有权表）
├── ir/                        # [1.3 冻结契约 · 3.2c 同步消费]
│   ├── graph_ir.py            # TensorDesc, OpNode, Subgraph, GraphIR
│   ├── schedule_ir.py         # L1Slice, TensorBinding, TileSpec, BufferAlloc, LoopSpec, AguSpec, ScheduleIR
│   ├── op_contract.py         # Contract v2: TensorShapeSpec, TacticBudget, TacticEnv, TacticProposal, TensorRoleSpec, SyncAnchor, KernelSegment, OpFamily, TacticPool
│   └── npub_format.py         # .npub 128B Header / EntryTable / IoTensorDesc / SegmentTable 与 CRC32C
├── frontend/                  # [3.2 前端与量化子 Agent]
│   ├── onnx_importer.py       # ONNX 解析、Shape Inference、常量折叠、算子规范化
│   ├── llm_importer.py        # W4A8 Safetensors / GGUF + config.json 导入与 Prefill/Decode 静态化
│   └── partitioner.py         # CapabilityTable 校验 + Union-Find 无环最大连通 NPU 子图切分
├── midend/                    # [3.2 前端与量化子 Agent]
│   ├── graph_fusion.py        # Conv+BN 折叠、PPU 融合、FlashAttn/RMSNorm/SwiGLU/RoPE 宏识别
│   └── quantizer.py           # INT8 / W4A8 Per-Group 量化校准与 Scale/ZP 生成
└── backend/
    ├── cost_model.py          # [3.2b · Phase 2 收敛] 调用 sw/common/hw_cost_primitives.py 共享原语库与 3.1 tactic_cost_cache（消除三轨漂移）
    ├── tiler.py               # [3.2b 调度与 L1 规划子 Agent] 全局策略择优 + 跨层 L1 Cascading（VEC 分块仅受 L1 上限约束）
    ├── weight_packer.py       # [Iter-1 遗留 · Phase 2 迁入 3.1 权重打包回调] Macro-Tile 分形重排与 W4/Scale/ZP 打包
    ├── l1_allocator.py        # [3.2b 调度与 L1 规划子 Agent] L1/ACC 32B-Line + pp_xor + Bank 冲突 Arena
    ├── loop_agu_lower.py      # [3.2b 调度与 L1 规划子 Agent] 外层 M/N 空间循环、4 级硬件循环、@AGU0..7 分配与 TensorBinding 绑定
    ├── pipe_scheduler.py      # [3.2 代码生成与打包子 Agent] 5 管道 RAW/WAR/WAW、16 槽着色与静态死锁校验
    ├── csr_optimizer.py       # [3.2 代码生成与打包子 Agent] 两遍 LICM + Shadow CSR 差分消冗余
    └── codegen.py             # [3.2 代码生成与打包子 Agent] jsonc 驱动的 64-bit 编码/反汇编与合法性校验
```

> **依赖铁律**：严格单向依赖 `frontend → midend → backend(前段) → backend(后段) → ir`，所有模块只向下读取 `isa_spec.py` 与 `ir/`，测试归属 `verif/compiler_qa/`。

#### （2）核心数据结构（`ir/graph_ir.py` & `ir/schedule_ir.py`）

```python
@dataclass
class TensorDesc:
    name: str
    shape: tuple[int, ...]         # 静态化后的确切维度，如 (1, 64, 640, 640) 或 (1, 1, 3072)
    dtype: str                     # "INT8"|"UINT8"|"INT4"|"UINT4"|"FP16"|"FP32"
    layout: str                    # "NHWC" | "NC1HWC0" | "ND" | "FRACTAL_W4"
    is_weight: bool = False
    quant_gran: str = "PER_TENSOR" # "PER_TENSOR" | "PER_CHANNEL" | "PER_GROUP"
    group_size: int = 0            # W4A8 时为 32/64/128
    scale_data: bytes | None = None
    zp_data: bytes | None = None
    ddr_base_slot: int = 0         # 0=WeightBlob, 1=Workspace, 2=KV, 3..7=IO
    ddr_offset_bytes: int = 0      # 64B 对齐字节偏移
    scale_ddr_offset_bytes: int = 0
    zp_ddr_offset_bytes: int = 0

@dataclass
class OpNode:
    op_id: int
    op_type: str                   # "CONV2D"|"MATMUL"|"FLASH_ATTN"|"RMSNORM"|"NMS"...
    inputs: list[str]
    outputs: list[str]
    attrs: dict[str, Any]
    target: str = "NPU"            # "NPU" | "CPU_FALLBACK"
    fused_postop: dict | None = None

@dataclass
class L1BufferAlloc:
    buf_id: str
    mem_space: Literal["L1", "ACC"] # L1: 0x0000..0xBFFF, ACC: 0xC000(Bank0)/0xC800(Bank1)
    base_line: int                 # 统一 32B-Line 16-bit 地址（与 AGU_INIT L1_16b 同单位）
    size_lines: int
    bank_group: int
    is_ping_pong: bool = False
    pp_xor_lines: int = 0          # L1 为 next_pow2(size_lines)，ACC 恒为 0x0800
    live_start_op: int = 0
    live_end_op: int = 0

@dataclass
class AguBinding:
    slot: int                      # 0..7 (@AGU0..@AGU7)
    mode: int                      # 0: EXT_32b, 1: L1_16b
    init_addr: int
    pp_xor_mask: int
    pp_lvl_mask: int
    reset_on_exit: bool
    reset_lvl: int
    steps_per_lvl: dict[int, int]

@dataclass
class PipeOp:
    seq_id: int
    pipe_id: int                   # 0:TMA_LD, 1:TMA_ST, 2:MXU, 3:PPU, 4:VEC, 7:ISSUE
    mnemonic: str                  # 对应 ISA v1.0 39 条助记符
    flags: dict[str, int]
    dst: int
    src0: int
    src1: int
    req_csrs: dict[int, int]       # {csr_id(0..63): val48}
    read_bufs: list[str]
    write_bufs: list[str]

@dataclass
class AguOp:
    op: Literal["AGU_INIT", "AGU_STEP"]
    binding: AguBinding
    lvl: int = 0

@dataclass
class EventOp:
    op: Literal["SET_EVENT", "WAIT_EVENT"]
    pipe_id: int
    event_mask: int
    consume_en: bool = True

@dataclass
class CsrWriteOp:
    csr_id: int
    imm48: int

@dataclass
class LoopRegion:
    lvl: int                       # 0..3
    trip_count: int
    dyn_sreg_cnt: bool
    agu_update_mask: int
    body: list["SchedNode"]

SchedNode = PipeOp | AguOp | EventOp | CsrWriteOp | LoopRegion
```

#### （3）`.npub` 统一二进制容器字节布局（`ir/npub_format.py`）

全部字段 Little-Endian、所有区段 64B 对齐、所有文件偏移统一 `uint64`（原生支撑 >4 GB 的 10B 模型）：

**表 2-1：`.npub` 统一二进制容器字节布局**

| 段名 | 偏移 / 大小 | 精确字节布局（Struct） | 用途与运行时校验 |
| :--- | :--- | :--- | :--- |
| **`NpubHeader`** | `0x0000` / **128 B** | `magic[4B]="NPUB"` \| `ver_major[2B]` \| `ver_minor[2B]` \| `isa_sha256_prefix[8B]` \| `sku_geom[4B]` \| `cap_mask_lo[4B]` \| `cap_mask_hi[4B]` \| `crc32_flags[4B]` \| `workspace_bytes[8B]` \| `base_slot_map[8×4B]`（`0:Weight, 1:Workspace, 2:KV, 3..7:IO`）\| `entry_off[8B]` \| `entry_cnt[4B]` \| `seg_cnt[4B]` \| `io_desc_off[8B]` \| `io_desc_cnt[4B]` \| `rsvd[4B]` \| `cpu_meta_off[8B]` \| `cpu_meta_size[8B]` \| `weight_off[8B]` \| `weight_size[8B]` \| `cmd_off[8B]` \| `cmd_size[8B]` | Runtime 加载前校验 `CSU_ISA_VER`、`CSU_CAP_MASK` 与 `isa_sha256_prefix`；按 `workspace_bytes` 分配 DDR Arena |
| **`EntryTable`** | `entry_off` / `48B × E` | `name[32B]`（`"prefill_128"` / `"decode"`）\| `seq_bucket[4B]` \| `seg_start[4B]` \| `seg_cnt[4B]` \| `rsvd[4B]` | LLM 多档 Prefill 分桶 + Decode 共享唯一 `WeightBlob` |
| **`IoTensorDesc`** | `io_desc_off` / `64B × T` | `name_hash[8B]` \| `shape[4×4B]` \| `dtype[2B]` \| `layout[2B]` \| `base_slot[1B]` \| `is_output[1B]` \| `rsvd[2B]` \| `ddr_offset[8B]` \| `byte_size[8B]` \| `scale_f32[4B]` \| `zp_i32[4B]` \| `pad[8B]` | 描述模型及子图边界 Tensor 的 DDR 偏移、形状与量化参数 |
| **`SegmentTable`** | 紧随其后 / `40B × N` | `seg_type[4B]`（`0:NPU, 1:CPU_FALLBACK`）\| `core_id[4B]` \| `sync_group_id[4B]` \| `cmd_insn_cnt[4B]` \| `cmd_byte_off[8B]` \| `io_desc_start[4B]` \| `io_desc_num[4B]` \| `cpu_op_meta_off[8B]` | 20T 4 核模式下各核独立 `cmd_byte_off` 并以相同 `sync_group_id` 协同派发 |
| **`CpuOpMetaBlob`** | `cpu_meta_off` / 64B 对齐 | 序列化回退算子属性，供 Host Runtime 执行 NMS/Top-P/STFT | 存在 `CPU_FALLBACK` 段时非空 |
| **`WeightBlob`** | `weight_off` / 64B 对齐 | 64B 对齐的 `W_fractal` + `Scale_table` + `ZP_table` + `Bias` + `Custom LUT` | 一次加载常驻 DDR，经 `CSR_EXT_BASE_0` 映射 |
| **`CmdStreamBlob`** | `cmd_off` / 64B 对齐 | 64-bit 定长指令数组（每段末尾必为 `HALT`） | 直接喂给 `Global CSU` |
| **`Footer`** | 末尾 / **8 B** | `crc32c[4B]`（默认校验除 GB 级 WeightBlob 外全部区段；`crc32_flags[0]=1` 覆盖全文件）\| `eof_magic[4B]="BUPN"` | 完整性校验 |

---

### 2.4 六大 Pass 算法与端到端走查

#### 2.4.1 前端与量化子 Agent（Pass 1–2）：图解析、LLM 静态化、融合与量化

- **Pass 1：无环异构子图切分（`frontend/partitioner.py`）**：采用 **Union-Find + 经 CPU 路径可达性检测**，既杜绝 `NPU → CPU → NPU` 环路死锁，又完整保留 `Q/K/V`、`SwiGLU` 等 Fork-Join 结构：

```python
def partition_graph_acyclic(graph: GraphIR, cap_table: CapabilityTable) -> list[Subgraph]:
    topo = graph.topo_sort()
    for node in topo:
        node.target = "NPU" if cap_table.is_supported(node) else "CPU_FALLBACK"
    uf = UnionFind([n.op_id for n in topo])
    reach_via_cpu = compute_cpu_mediated_reachability(graph, topo)
    for u in topo:
        if u.target != "NPU":
            continue
        for v in graph.successors(u):
            if v.target != "NPU":
                continue
            cu, cv = uf.find(u.op_id), uf.find(v.op_id)
            if cu != cv and not has_cpu_path_between_components(cu, cv, uf, reach_via_cpu):
                uf.union(cu, cv)
                update_component_reachability(cu, cv, uf, reach_via_cpu)
    return build_ordered_subgraphs(graph, uf)
```

- **LLM 静态化变换**：生成多入口 `EntryTable`（共享 `WeightBlob`）——Prefill 分桶（`S ∈ {64, 128, 256, 512}`）与 Decode 稳态图（`M=1`, `gemv_fold_en=1`, `TMA_KV_APPEND(auto_inc_pos=1)`）。
- **Pass 2：图级融合与量化校准（`midend/graph_fusion.py` & `quantizer.py`）**：
  - Conv + BN 离线数学折叠：$W' = W \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}},\; b' = \beta + (b - \mu)\cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}$；
  - `[BiasAdd?] → [Quant/Requant?] → [ReLU|ReLU6|Clamp?] → [ResidualAdd?]` 折叠进 `fused_postop`，后端映射为单条 `PPU_STORE`。

#### 2.4.2 调度与 L1 规划子 Agent（Pass 3–4）：全局策略择优、L1 Arena 与外层循环/AGU

- **Pass 3：统一两级代价评估 + 3.1 权重打包回调 + L1/ACC 静态 Arena**：
  - **两级代价评估（消除三轨漂移）**：Level-1 由 `3.1 query_tactics(env)` 调用唯一共享原语耗时库 `sw/common/hw_cost_primitives.py` 完成 5 管道解析粗筛；Level-2 对 Tier-2 热点策略优先读取 `sw/kernels/tactic_cost_cache.py` 中经 RTL 校准的 `ca_model` 实测周期（实测缓存优先于解析估算）；
  - **容量约束与公共契约防越位**：全局满足 `L1 ≤ L1_MAX_LINES`；双 Bank `ACC` 总容量为 **`32 KB`（单 Bank 容量上限 `16 KB`）**，该约束仅下沉至实际使用 ACC 的算子 `resources()` 校验，**严禁对不使用 ACC 的 VEC/Reduce 算子（如大维度 `RMSNorm / Softmax`）施加 16 KB 上限截断**；
  - 选定分块与策略后，通过 `3.1` 的 `layout_dtype()` **权重打包回调**按 `(N_macro, K_macro, K_t//K0, N_t//N0, K0, N0)` 完成离线分形打包（Iter-1 既有 `weight_packer.py` 将在 Iter-2A 平滑迁入 `3.1` 回调），保证单次 `TMA_LOAD_2D` 连续长 Burst，非对称 Padding 填 `zp`：

```python
def pack_w4_fractal_macro(
    w_int4: np.ndarray, scale: np.ndarray, zp: np.ndarray | None,
    K0: int, N0: int, group_size: int, K_t: int, N_t: int, isa_spec: IsaSpec
) -> tuple[bytes, bytes, bytes]:
    K, N = w_int4.shape
    K_pad = align_up(K, math.lcm(K0, group_size, K_t))
    N_pad = align_up(N, math.lcm(N0, N_t))
    pad_val = int(zp[0, 0]) if (zp is not None and not isa_spec.w4_is_symmetric) else 0
    w_pad = np.pad(w_int4, ((0, K_pad - K), (0, N_pad - N)), constant_values=pad_val)
    n_mac, k_mac = N_pad // N_t, K_pad // K_t
    w_frac = w_pad.reshape(k_mac, K_t // K0, K0, n_mac, N_t // N0, N0).transpose(3, 0, 1, 4, 2, 5)
    flat = encode_w4_nibbles(w_frac, isa_spec.w4_encoding, isa_spec.w4_pack_axis)
    packed_w = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8).tobytes()
    packed_s = align64_bytes(reorder_group_params(scale, K_pad, N_pad, group_size, K_t, N_t))
    packed_z = align64_bytes(reorder_group_params(zp, K_pad, N_pad, group_size, K_t, N_t)) if zp is not None else b""
    return align64_bytes(packed_w), packed_s, packed_z
```

  - `l1_allocator.py` 强制 `pp_xor_lines = next_pow2(size_lines)` 且 `base_line` 对齐 `2 * pp_xor_lines`（ACC 固定 `0xC000 / 0xC800`）：

```python
def alloc_l1_arena(buffers: list[L1BufferAlloc], l1_cap_lines: int, num_bank_groups: int) -> None:
    ordered = sorted(buffers, key=lambda b: (b.is_ping_pong, b.size_lines), reverse=True)
    for buf in ordered:
        if buf.mem_space == "ACC":
            buf.base_line, buf.pp_xor_lines = 0xC000, (0x0800 if buf.is_ping_pong else 0)
            continue
        if buf.is_ping_pong:
            buf.pp_xor_lines = next_pow2(buf.size_lines)
            total_span = align = 2 * buf.pp_xor_lines
        else:
            total_span, align = buf.size_lines, 1
        overlapping = [o for o in ordered if o.assigned and o.mem_space == "L1" and intervals_overlap(buf, o)]
        used_banks = {o.bank_group for o in overlapping if concurrent_rw_conflict(buf, o)}
        addr = find_lowest_fit(overlapping, total_span, align, preferred_avoid_banks=used_banks, num_bank_groups=num_bank_groups)
        assert addr + total_span <= l1_cap_lines, f"L1 OOM: {addr + total_span} > {l1_cap_lines}"
        buf.base_line, buf.bank_group, buf.assigned = addr, (addr // LINES_PER_BANK_GROUP) % num_bank_groups, True
```

- **Pass 4：4 级硬件循环、`@AGU0..7` 区间分配与无分支尾块剥离（`backend/loop_agu_lower.py`）**：
  - 内层 K-loop 热路径优先常驻 `@AGU0..6`（外层流分时重装 `@AGU7`；若超 8 槽自动 2× 奇偶体展开固化 L1 地址释放 4 槽）；
  - Loop Peeling：`Q==1` 直通、`Q==2` 全展开、`Q≥3` 拆为 Prologue(`acc_en=0`) + Steady Loop(`cnt=Q-2, acc_en=1`) + Epilogue(末块不发 `SET(war)` 并排空残余 `WAIT(war)`)；`R>0` 仅对最内层 `K` 与最外层 `M` 线性解耦剥离（严禁 3D 笛卡尔积膨胀）。

#### 2.4.3 代码生成与打包子 Agent（Pass 5–6）：5 管道同步、CSR 优化与 SSOT 编码

- **Pass 5（`pipe_scheduler.py` & `csr_optimizer.py`）**：
  - 跨管道自动插入 RAW/WAR/WAW，按生命周期冲突图贪心着色至 `eid ∈ [0..15]`；
  - **抽象解释器静态死锁校验**：模拟 5 管道 FIFO 与 `evt[0..15]=0`，校验 `evt < 15`（防溢出）、无全阻塞环路、且 `HALT` 时强制 `all(v == 0 for v in evt)`；
  - **两遍 Shadow CSR 优化**：隔离 `RUNTIME` 专属 CSR（如 `G0: CSR_EXT_BASE_*`）；Pass 5a 将循环不变量外提至 `LOOP_BEGIN` 前，Pass 5b 仅对 `KILL` 集（如共享的 `G3: CSR_TMA_LD_*`）在循环入口标 `UNKNOWN` 做差分消除。
- **Pass 6（`backend/codegen.py`）**：100% 由 `arch/configs/npu_isa_v1.jsonc` 驱动编码、反汇编、`CAP_MASK` 校验与 `rsvd_zero_mask` 零校验：

```python
def encode_instruction(op: PipeOp, isa_spec: IsaSpec) -> int:
    desc = isa_spec.get_insn(op.mnemonic)
    assert isa_spec.sku_supports_cap(desc.req_cap), f"SKU 缺少扩展能力 {desc.req_cap}"
    word = (desc.class_id << 60) | (desc.opcode << 54)
    if op.mnemonic == "CFG_SETI":
        csr_id = op.flags["csr_id"]
        assert isa_spec.is_valid_csr(csr_id) and isa_spec.csr_owner(csr_id) == "COMPILER"
        word |= ((csr_id & 0x3F) << 48) | (op.imm48 & 0xFFFF_FFFF_FFFF)
    else:
        flags_val = pack_bitfields(desc.flags_layout, op.flags)
        word |= ((flags_val & 0x3F) << 48) | ((op.dst & 0xFFFF) << 32) | ((op.src0 & 0xFFFF) << 16) | (op.src1 & 0xFFFF)
    assert (word & desc.rsvd_zero_mask) == 0, f"指令 {op.mnemonic} 保留位非零!"
    return word
```

#### 2.4.4 端到端实例走查：一个 W4A8 Linear 层如何走完 6 层 Pass
以 `X[128, 3072] INT8 × W[3072, 3072] INT4 + Res[128, 3072] FP16 → Y[128, 3072] FP16`（Gen-1 4T `L1=256KB=8192 Lines`, `M0×K0×N0=16×8×16`）为例：
1. **Pass 1–2（前端子 Agent）**：Union-Find 聚合为单 `NPU_SUBGRAPH`，注册 `Entry("prefill_128")`，将 `Add(Res)` 折叠至 `PPU_STORE(res_add_en=1)`。
2. **Pass 3–4（调度子 Agent）**：求解 `(M_t=64, N_t=64, K_t=128)`；`weight_packer` 输出连续 W4（4.5 MiB）+ FP16 Group-64 Scale（288 KiB）= **`5,013,504 B`**；L1 全量分配 `A_pp(0x0000, BG0)`、`B_pp(0x0200, BG1)`、`Scale_pp(0x0300)`、`Out_pp(0x0400, BG2)`、`Res_pp(0x0600, BG3)`（峰值 **56.5 KB / 256 KB**），`ACC` 固定 `0xC000/0xC800`；`M=2` 命中 `Q==2` 直接展开，`N=48` 映射 `lvl=1`，`K=24` 拆 Prologue + `LOOP(cnt=22)` + Epilogue（WAR 排空）。
3. **Pass 5–6（代码生成子 Agent）**：分配 `EVT[0..4]`，LICM 外提 `MXU/WGT/PPU` CSR、循环内按 `X/W/Scale` 差分切换 `G3`，输出约 **85–95 条 64-bit 指令（~720 B）**，经静态状态机校验 `EVT[0..15]==0` 后封装为 `.npub`。

### 2.5 交付路线与验证契约

**表 2-2：编译器三阶段交付路线与五级闭环验证契约**

| 演进阶段 | 对应芯片阶段 | 三子 Agent 交付清单 | 里程碑验收模型 |
| :--- | :---: | :--- | :--- |
| **Stage 1（纯 Python 类 Vela）** | **P1（23 指令）** | `isa_spec`、`ir/*`、`onnx_importer`、模板 Tiler、基础 `l1_allocator`/`loop_agu_lower`/`pipe_scheduler`/`codegen` + 静态校验器 | MLP / ResNet-18 单层 + 单层 W4A8 Block（PV/CA/RTL 100% Bit-Exact） |
| **Stage 2（Cascading + 自动调度）** | **P2（35 指令）** | `llm_importer`、`partitioner`、`graph_fusion`、`cost_model` + Vela Cascading + Hillclimb Arena、`csr_optimizer` | 完整 YOLOv8s / ResNet-50 / Qwen2.5-3B（Prefill+Decode） |
| **Stage 3（多核 + 生态接入）** | **P3（39 指令 / 20T）** | `multicore_sharding`（DP4/TP4 + `BARRIER`）、ONNX Runtime EP、可选 MLIR TOSA/Linalg 前端桥 | 10B W4A8 LLM 4 核并行推理 |

- **下一步工作计划**：`Iter-0` 联审冻结 `GraphIR / ScheduleIR / .npub`；`Iter-1` 跑通静态小图 MLP 编译并过 `4.3` 静态死锁负面门禁；`Iter-2A/2B` 并行接 `PVBackend` 交付 YOLOv8s 与 Qwen2.5-3B 编译链路；`Iter-3B` 补齐 20T 多核切分。

---

## 3. Host CPU 运行时（3.3）

> **模块独立详细设计（LLD）直达**：[3.3 Host Runtime & Job-Level NpuHal 详设（sw/runtime/docs/p1_runtime_hal_lld.md）](../sw/runtime/docs/p1_runtime_hal_lld.md)

### 3.1 职责与目标
- **核心目标**：作为无核内 SU 芯片的“总控大脑”，交付极薄用户态 `NpuHal`（三后端多态，无 QEMU）、`.npub` Runtime 调度器、动态控制流 Fallback，以及面向主流开源推理框架的薄适配接口，确保 **同一套 Host Runtime 零修改在 Mac 仿真（PV / Verilator）与 KV260 ARM64 真板无缝通跑**。
- **权责边界**：`sw/runtime/` 唯一 Owner；独占写入 `Global CSU` MMIO（含 `CSU_EXT_BASE_0..7` 重定位表），**永不介入离线 Tiling/L1 规划，也永不在运行时改写 `.npub` 指令流语义**。

### 3.2 业界驱动运行时对比与取舍

在冻结 `npu_hal.h` 与 `npu_runtime.h` 前，先横向对标业界 5 大主流 NPU 驱动与运行时架构，明确我们的取舍逻辑与演进抓手。

**表 3-1：业界 5 大主流方案三层架构竞分与本项目取舍（内核/HAL 层 → Thin Runtime 层 → 上层框架 Adapter 层）**

| 架构层次 | 对标方案 | 核心范式与优势 | 在本项目（4T/20T 端侧推理 + KV260 原型）下的痛点 | 本项目吸收与舍弃结论 |
| :---: | :--- | :--- | :--- | :--- |
| **内核 / HAL 层** | **Arm Ethos-U Driver** | 极薄命令流提交通道 + 基址重定位表 + CMA 连续内存，零图编译负担 | 偏单进程场景，缺少多进程隔离与异步 Stream 抽象 | **吸收**：极薄 `Global CSU` 提交通道 + `EXT_BASE` 重定位；**补强**：采用 Job-Level HAL 抽象并预留 Stream/Paged KV |
| **内核 / HAL 层** | **Linux `drivers/accel/`（Intel NPU / Habana DRM）** | Linux 主线标准加速器框架：DRM GEM 显存、IOMMU 动态页表、DMA-BUF 零拷贝与多进程隔离 | KV260 原型期直接写内核 DRM 开发周期长，且无法在 Mac 上直接联调 | **分阶段无缝演进**：对外暴露 **Job-Level `NpuHal`**（不向上暴露裸 `mmio_rw`）；原型期底层走 UIO+CMA，量产期无缝切 DRM `ioctl`，**`executor.c` 零重写** |
| **Thin Runtime 层** | **Huawei CANN（ACL + GE）** | 清晰的 Device/Context/Stream 抽象 + 在线图引擎 GE | GE 图引擎体积重（数百 MB、秒级冷启动），端侧 4T 嵌入式 Linux 不可接受 | **吸收**：异步 Stream/Context 概念；**舍弃**：在线图引擎 GE，所有图优化 100% 离线收口在 `3.2` 编译器 |
| **Thin Runtime 层** | **Qualcomm QNN / HTP** | 统一静态上下文容器（Context Binary）+ 异构 CPU Fallback 协同 | 私有封闭协议，依赖 Hexagon DSP 微核承载部分动态调度 | **吸收**：`.npub` 单文件容器 + 异构子图/Fallback 交替派发；**舍弃**：核内微核动态调度，改由 Host CPU `<5 μs` 注入动态参数 |
| **框架 Adapter 层** | **`llama.cpp` GGML & ONNX Runtime EP** | 端侧 LLM/视觉生态事实标准，直接复用 Tokenizer、Sampler 与评测基准 | 上层框架演进极快，与 Runtime 内核紧耦合会导致维护失控 | **吸收**：作为外挂薄适配层放在 `sw/runtime/frameworks/`，下层严格调用稳定纯 C `npu_runtime.h` |

#### 为什么必须这么设计？（4 条第一性原理 + 演进反转边界）
1. **为什么对外暴露“Job-Level `NpuHal`”，而不是让上层直写 `mmio_read32/write32`？**
   - Linux `drivers/accel/`（DRM）严禁用户态直接读写硬件寄存器，所有提交/等待/复位必须经内核 `ioctl`。如果 `executor.c` 直接调用裸 `mmio_rw`，量产切 DRM 时整个 Runtime 必须推倒重写。把 `NpuHal` 定义在 **Job-Level（`submit_job / wait_job / reset`）**，`PVBackend`、`SimBackend` 与 `LinuxUioBackend` 内部共享一份 `csu_mmio_helper.c` 操作寄存器；未来量产接入 `LinuxAccelBackend`（DRM `ioctl`）时，上层 Runtime 和测试集 **零修改**。
2. **为什么用 Mac 原生 `PVBackend / SimBackend` 替代 QEMU？**
   - 端侧芯片开发最大的进度黑洞是“软件等硅片/等板子”。三后端多态让 Mac 直接跑秒级 `PVBackend` 与周期级 Verilator `SimBackend`，上 KV260 仅切换 `LinuxUioBackend`，真正做到“仿真过即真板过”。
3. **为什么 Runtime 绝不改写 `.npub` 指令流，而是靠 `CSU_EXT_BASE` + 64B 对齐 `EXT_BASE_3` 注入动态参数？**
   - `.npub` 只读映射可多实例共享并支持 CRC32C 校验；外部物理地址由 `CSU_EXT_BASE_LO/HI[0..7]` 硬件重定位；LLM Decode 每步递增的 `seq_pos` 写入 **64B 对齐的 `EXT_BASE_3` 控制槽**（匹配 ARM64/x86 64B D-Cache Line，杜绝伪共享），再由核内指令流按 ISA 合规 3 步加载进 `S4..S255`。
4. **演进反转边界（Flip Conditions）与运行时红线**：
   - **UIO → DRM 反转阈值**：单进程原型验证用 UIO+CMA；一旦出现多进程并发推理、虚拟地址安全隔离或零拷贝摄像头 DMA-BUF 诉求，立即在 `NpuHal` 之下切换 `drivers/accel/` DRM；
   - **全局 `EXT_BASE` → Per-Core `EXT_BASE`/MMU 反转阈值**：Gen-1 单核由提交互斥锁串行独占 `CSU_EXT_BASE[0..7]`；Gen-2 4 核同模型共享 `EXT_BASE[0..7]`（切模型前须全局 Drain）；若 Gen-3 需多模型异构并发抢占，硬件将 `CSU_EXT_BASE` 升级为 Per-Core 寄存器。
   - **三大运行时红线**：① 全链路 `uint64_t` 物理地址并断言 `dma_addr < (1ULL << 48)` 且 64B 对齐；② ARM64 非一致性 HP 口强制闭环 `CACHE_CLEAN / INVAL` 与 Doorbell 前 `dsb sy` 屏障；③ `CSU_IRQ_STATUS` 的 RW1C 清灯 **独占归属 `NpuHal` 底层（`wait_job` / ISR）**，严禁上层二次清灯引发丢中断竞态。

### 3.3 NpuHal ABI 与 Runtime C API

#### （1）源码仓目录结构（`sw/runtime/`）

```text
sw/runtime/
├── include/
│   ├── npu_hal.h               # [冻结 ABI] Job-Level 用户态 HAL C 原语（无缝兼容 UIO 与 DRM）
│   ├── npu_runtime.h           # [冻结 API] 对外纯 C Runtime API（全生命周期 + Stream/Paged KV/DMA-BUF）
│   └── npu_csu_regs.h          # 由 arch/configs/npu_isa_v1.jsonc 自动生成的 CSU MMIO 宏（严禁硬编码魔数）
├── hal/
│   ├── csu_mmio_helper.c       # 内部公共寄存器助手：封装 CSU_EXT_BASE / CMD / DOORBELL / dsb sy / Soft Reset
│   ├── pv_backend.c            # Mac & ARM64 通用：调用 4.1 独立 PV Model（秒级功能黄金对拍）
│   ├── sim_backend.cpp         # Mac 专用：Verilator DPI-C 桥接 + 模拟 DDR + 虚拟中断回调
│   └── linux_uio_backend.c     # KV260 ARM64 专用：/dev/uio0 mmap + CMA 连续内存 + ARM64 Cache 刷洗
├── core/
│   ├── npub_loader.c           # .npub 128B Header / CRC32C / CAP_MASK / SKU_GEOM 校验与段解析
│   ├── ddr_arena.c             # 48-bit 物理地址静态 Arena（EXT_BASE_0..3 分配与权重常驻）
│   ├── executor.c              # 异步 submit_async / stream_sync 编排、Decode <5us seq_pos 注入、多核调度
│   └── cpu_fallback.c          # Host CPU Fallback 算子（NMS / Top-P / Softmax 尾项 / 杂项）
└── frameworks/                 # [Iter-2B/3] 薄适配层（严禁反向污染 core/）
    ├── ggml_npu_backend.cpp    # llama.cpp GGML Backend 适配骨架
    └── ort_npu_ep.cpp          # ONNX Runtime Execution Provider 适配骨架
```

#### （2）Job-Level `NpuHal` 冻结 C ABI（`sw/runtime/include/npu_hal.h`）

```c
#pragma once
#include <stdint.h>
#include <stddef.h>

typedef enum { NPU_OK = 0, NPU_ERR_ARG = -1, NPU_ERR_OOM = -2, NPU_ERR_TIMEOUT = -3, NPU_ERR_HW_FAULT = -4, NPU_ERR_CAP = -5, NPU_ERR_GEOM = -6 } NpuStatus;
typedef enum { NPU_CACHE_CLEAN_TO_DEV = 0, NPU_CACHE_INVAL_FROM_DEV = 1 } NpuCacheDir;

typedef struct {
    void*    cpu_va;            // Host CPU 可访虚拟地址
    uint64_t dma_addr;          // 严格 64-bit（承载 48-bit DMA 物理地址：< 1ULL<<48 且 64B 对齐）
    size_t   size_bytes;        // 强制向上取整至 64B（ARM64/x86 D-Cache Line 整数倍）
    int      dmabuf_fd;         // 预留：原型期为 -1，量产 DRM 期承载 DMA-BUF 零拷贝句柄
} NpuDmaBuf;

typedef struct {
    uint32_t isa_ver;           // 读自 CSU_ISA_VER (0x0000)
    uint64_t cap_mask;          // 拼自 CSU_CAP_MASK_LO/HI (0x0004/0x0008)
    uint32_t sku_geom;          // 读自 CSU_SKU_GEOM (0x000C)：核数/L1/L2/MXU 规格（KV260 PHYS_K0 对 ISA 透明）
} NpuHwCaps;

typedef struct {
    uint64_t ext_bases[8];      // 8 组 48-bit 外部基址（映射到 CSU_EXT_BASE_LO/HI[0..7]）
    uint32_t core_mask;         // 激活核掩码（Gen-1 = 0x1；Gen-2 20T = sync_group 掩码）
    uint64_t cmd_base[4];       // 每核指令流 48-bit DMA 起始地址（64B 对齐）
    uint32_t cmd_len_bytes[4];  // 每核指令流长度（单位：Bytes，必须为 8B 整数倍）
} NpuJobDesc;

typedef struct {
    uint32_t irq_status;        // 由 HAL/ISR 锁存并已完成 RW1C 清灯的快照（上层禁止二次清灯）
    uint16_t comp_code[4];      // CSU_CORE_COMP_CODE[i]
    uint32_t fault_pc[4];       // 仅异常时有效：CSU_CORE_STATUS[i].CUR_PC
    uint64_t total_cycles;      // CSU_PERF_CYCLE_LO/HI (0x0180/0x0184)
    uint32_t pipe_busy[5];      // CSU_PERF_PIPE_BUSY[0..4] (0x0188..0x0198): TMA_LD/ST/MXU/PPU/VEC
} NpuJobResult;

typedef struct NpuHalOps {
    NpuStatus (*open)(void** ctx, const char* dev_path);                          // 1. 打开后端并初始化 IRQ
    void      (*close)(void* ctx);                                                // 2. 关闭释放
    NpuStatus (*query_caps)(void* ctx, NpuHwCaps* out_caps);                      // 3. 读 CSU 硬件身份证
    NpuStatus (*alloc_ddr)(void* ctx, size_t bytes, size_t align, NpuDmaBuf* b);  // 4. 分配 64B 对齐连续 DDR
    void      (*free_ddr)(void* ctx, NpuDmaBuf* b);                               // 5. 释放 DDR
    NpuStatus (*cache_sync)(void* ctx, const NpuDmaBuf* b, NpuCacheDir dir);      // 6. ARM PS-PL Cache 刷洗
    NpuStatus (*submit_job)(void* ctx, const NpuJobDesc* job, uint64_t* job_id);  // 7. 异步提交（含 dsb sy + Doorbell）
    NpuStatus (*wait_job)(void* ctx, uint64_t job_id, uint32_t timeout_ms, NpuJobResult* res); // 8. 等待/单一清灯/读 PERF
    NpuStatus (*reset)(void* ctx);                                                // 9. 软复位 + 等 AXI 排空 + 重配 IRQ
} NpuHalOps;
```

#### （3）`Global CSU` 异步提交、缓存一致性与异常恢复状态机（严格对齐 `ISA v1.0 2.3 节`）

1. **初始化（`hal.open`）**：打开设备 → 读 `CSU_ISA_VER / CAP_MASK_LO_HI / SKU_GEOM` 缓存至 `NpuHwCaps` → 写 `CSU_IRQ_ENABLE = CSU_IRQ_ALL_EN_MASK`（一律使用 `npu_csu_regs.h` 自动生成宏，严禁硬编码魔数）。
2. **模型加载与静态分配（`npu_model_load`）**：
   - 校验 `.npub` 128B Header：`magic == "NPUB"`、`isa_major == 1`、CRC32C 校验、`(header.req_cap_mask & ~hw.cap_mask) == 0`（不满足返回 `NPU_ERR_CAP`）以及 `CSU_SKU_GEOM` 几何校验（`header.req_l1_kb <= hw.l1_kb` 且 `header.req_cores <= hw.num_cores`，不满足返回 `NPU_ERR_GEOM`；KV260 `PHYS_K0=2/4` 对 `.npub` 与 Runtime 完全透明，仅反映在实测 `total_cycles`）；
   - 分配 64B 对齐的 4 个常驻/复用段：**`EXT_BASE_0`（只读权重）**、**`EXT_BASE_1`（Activation 静态 Arena）**、**`EXT_BASE_2`（LLM KV-Cache 池）**、**`EXT_BASE_3`（64B 对齐动态控制槽，存 `seq_pos` 等运行时标量）**以及各段指令流 `cmd_buf`（64B 对齐）；
   - **加载期刷 Cache**：对写入完毕的 **`EXT_BASE_0`（权重）** 与 **`cmd_buf`（指令流）** 立即执行 `hal.cache_sync(..., NPU_CACHE_CLEAN_TO_DEV)`，杜绝 KV260 非一致性 HP 口取到脏指令/脏权重。
3. **异步提交路径（`npu_session_run` → `hal.submit_job`，零阻塞返回 `job_id`）**：
   - 获取提交互斥锁（Gen-1 独占 `CSU_EXT_BASE[0..7]`；Gen-2 同模型 4 核共享，切模型前先 Drain）；
   - **注动态参数（Decode `<5 μs` 路径）**：Host 将最新 `seq_pos`（`uint32_t`）写入 `EXT_BASE_3` 的 64B 独立槽并执行单 64B Cache Line `NPU_CACHE_CLEAN_TO_DEV`；核内指令流严格按 ISA v1.0 合法 3 步加载入标量寄存器：**`TMA_LOAD_2D(EXT_BASE_3 → L1_ctrl_line)` → `SET/WAIT_EVENT(TMA_LD → VEC)` → `VEC_ADD(DST=S_k, SRC0=S0, SRC1=L1_ctrl_line, vec_len=1, rows=1)` → `WAIT_EVENT(PIPE_ISSUE)`**；
   - 对输入 Tensor 执行 `NPU_CACHE_CLEAN_TO_DEV` → `csu_mmio_helper` 写入 `CSU_EXT_BASE_LO/HI[0..7]`、`CSU_CMD_BASE_LO/HI[i]`、`CSU_CMD_LEN[i]`（单位 Bytes）→ **执行 ARM64 `dsb sy` 写屏障** → 写 `CSU_CORE_DOORBELL[i] = 1` 立即返回 `job_id`。
4. **同步等待、单一清灯与异常恢复（`npu_stream_sync` → `hal.wait_job` / `hal.reset`）**：
   - `hal.wait_job` 等待中断或超时，在底层/ISR 内**一次性锁存 `CSU_IRQ_STATUS` 并完成 RW1C 清灯**（上层 `executor.c` 严禁二次写 `CSU_IRQ_STATUS`），同时采集 `CSU_CORE_COMP_CODE[i]` 与 `CSU_PERF_CYCLE / PIPE_BUSY[0..4]`；
   - **正常分支**（`(res.irq_status & CSU_IRQ_ALL_DONE_BIT) && !(res.irq_status & CSU_IRQ_FAULT_MASK)`）：对输出 Tensor 执行 `NPU_CACHE_INVAL_FROM_DEV`，释放提交锁并返回 `NPU_OK`；
   - **异常/超时分支**：先读 `CSU_CORE_STATUS[i]` 记录出错 `fault_pc[i]` → 调用 `hal.reset()`（写 `CSU_SOFT_RESET = CSU_SOFT_RESET_GLOBAL_BIT` → **轮询 `CSU_CORE_STATUS` 直至全部核进入 `IDLE` 且在途 AXI DMA 排空**，防 ZynqMP AXI SError → **自动重配 `CSU_IRQ_ENABLE = CSU_IRQ_ALL_EN_MASK`** 防止后续任务永久静音）→ 释放锁并返回 `NPU_ERR_HW_FAULT` / `NPU_ERR_TIMEOUT`。

#### （4）对外纯 C Runtime 全生命周期 API 与推理框架演进契约（`sw/runtime/include/npu_runtime.h`）

**表 3-2：`NpuRuntime` 全生命周期 C API 与三大主流推理框架薄适配映射表**

| Runtime C API 原语（成对管理） | 核心职责 | `llama.cpp` (GGML) 映射 | ONNX Runtime EP 映射 | vLLM Plugin (Gen-2) 映射 |
| :--- | :--- | :--- | :--- | :--- |
| `npu_ctx_create / npu_ctx_destroy` | 创建/销毁设备上下文，自动识别 4T/20T/KV260 | `ggml_backend_npu_init / free` | `NpuExecutionProvider` 构造/析构 | Worker Device Init |
| `npu_buf_alloc / npu_buf_free` | 分配/释放 64B 对齐 DDR 缓冲（支持 DMA-BUF 导入） | `ggml_backend_buffer_type` | `IAllocator` | KV/Weight Block Pool |
| `npu_model_load / npu_model_unload` | 校验 `.npub`、常驻 `EXT_BASE_0` 与 `cmd_buf` | 加载离线 `.npub` 权重包 | `Compile()` 产出子图 `.npub` | Model Loader |
| `npu_session_create / npu_session_destroy` | 绑定激活 Arena、KV-Cache（连续或 Paged Block Table）与 `EXT_BASE_3` | 创建 Graph Context | `Initialize()` | ModelRunner Context |
| `npu_stream_create / npu_stream_destroy` | 创建/销毁异步执行流（Gen-1 串行队列，Gen-2/DRM 真异步） | Backend Stream | Execution Stream | Async Worker Stream |
| `npu_session_run(sess, entry, io, seq_pos, stream)` | **异步提交**混合子图与 CPU Fallback（调用 `hal.submit_job`） | `ggml_backend_graph_compute()` | `Compute()` 回调 | `execute_model()` |
| `npu_stream_sync(stream, perf_out)` | **同步等待**完成、`CACHE_INVAL` 并返回 PMU 5 管道账本 | 同步输出 logits 给 Sampler | 同步输出 Tensor | Async Step Sync |

### 3.4 演进计划
- **`Iter-0`（当前）**：已通过红队专项审查并完成全部 P0/P1 修复；与 `1.3`、`4.1` 联审冻结 `sw/runtime/include/npu_hal.h`、`npu_runtime.h` 与 `SimBackend` DPI-C ABI。
- **`Iter-1`**：交付 Job-Level `NpuHal`、`csu_mmio_helper.c`、`PVBackend`、`LinuxUioBackend`（含 KV260 `.dts`/CMA/64B Cache 刷洗/`dsb sy`）及 `.npub` 加载器；与 `4.1` 联调打通 `SimBackend` 并配合 `2.3`/`4.4` 完成 KV260 首次实板冒烟。
- **`Iter-2A / 2B / 3`**：补齐视觉 NMS Fallback、LLM `<5 μs` 动态 `seq_pos` 注入、`llama.cpp`/ORT EP 薄适配，并在量产期平滑接入 `drivers/accel/`（DRM + IOMMU）后端。

---

## 4. 源码目录与验证契约索引

- **源码仓归属**：`sw/common/hw_cost_primitives.py`（共享硬件原语耗时真源）· `sw/kernels/`（3.1）· `sw/compiler/`（3.2）· `sw/runtime/`（3.3）· `arch/configs/`（SSOT 真源）
- **自动化算子评测闭环（支撑未来 AI 自动微核寻优）**：通过 `scripts/eval_kernel.py` 单命令串联 **`3.2c` 静态死锁/事件守恒校验 → `pv_model` 数值对拍（0-ULP 或 Cosine/KL 阈值）→ `ca_model` + `verif/ca_model/roofline.py`（周期/MFU/瓶颈分类/`% of Roofline`）**，输出确定性 JSON 报告并支持回填 Tier-2 `tactic_cost_cache`。
- **五级数值闭环与专项测试**：`ONNX Runtime Golden → GraphIR 解释器 → PV Model (0 ULP) → CA Model（RTL 校准单用例 ≤10%、均值 ≤5%）→ Verilator RTL / KV260 (Bit-Exact)`，完整用例矩阵见 **[4. 全栈测试与验证总设计文档](test_design_master.md)**（`TC-NPUSW-*`、`TC-CPUSW-*`、`TC-E2E-*`）。
- **历史原型说明**：早期 Phase-0 / v0 工具与固件脚本已只读归档至 **`archive/v0_legacy/sw/`**。
