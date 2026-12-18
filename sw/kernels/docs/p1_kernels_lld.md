# `3.1 NPU 算子库` Iter-1（P1）编码级详细设计文档（LLD）

Status: **Iter-1 Stage 1 — Coding-Before-LLD（待 `5.1` 独立红队审查与 PM 签核）**  
Owner: **`3.1` NPU 算子库工程师（`sw/kernels/`）**  
Upstream SSOTs: `arch/configs/npu_isa_v1.jsonc` (`ISA=8c353a80f6c3`), `arch/configs/npu_sku_params.jsonc` (`SKU=8fd5f61f0c09`), `arch/specs/npu_isa_v1.md`, `sw/compiler/ir/schedule_ir.py` (`TileSpec` 冻结契约), `sw/compiler/ir/npu_isa_v1.py`, `docs/software_design_master.md`（第一章）  
Cross-Team Lock Reference: Swarm Board `#14`（`chip-rtl` MAS 时序/布局对齐）& `#15`（PM Iter-1 跨团队契约锁定裁决）

---

## 一、 职责边界、设计目标与方案对比留痕（Why before How）

### 1.1 Iter-1 交付目标与严格边界

本模块（`sw/kernels/`）在 Iter-1 面向 **2-Layer INT8 MLP + Bias + ReLU + Residual** 及单算子独立验证（`4.2 Kernel QA`），交付 **4 个独立可调用、严格消费冻结 `TileSpec` 的 P1 Micro-Kernel 参数化模板**：

| 序号 | 模板 `op_kind` | 对应模板类（`sw/kernels/`） | 核心计算语义与管道组合 | Iter-1 应用场景 |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `gemm_int8` | `GemmInt8Kernel` | 矩阵乘累加 `MXU_GEMM` + 可选融合 `PPU_STORE`（`Bias / Requant / Act(NONE/RELU/CLAMP) / ResAdd`）+ 三分支 `k_chunks` 双缓冲 + `@AGU` 步进 | MLP Layer1（融合 Bias+ReLU）、Layer2（融合 Bias+Residual）、纯 GEMM 单算子 |
| **2** | `bias_add_int8` | `BiasAddInt8Kernel` | 独立行广播 INT8 Bias 加法（`LOOP` + `@AGU` + `VEC_ADD(sat_en=1)`，支持 INT8 饱和） | `4.2` 独立 Bias 算子验收、非融合残差前/后 Bias 路径 |
| **3** | `relu_int8` | `ReluInt8Kernel` | 独立量化 ReLU：`max(X[m, n], out_zp)`（`VEC_MAX(src1_scalar=1)`，`zp==0` 复用只读 `S0=ZERO`，`zp!=0` 走 `MOVI(S4, zp)`） | Post-Residual ReLU（当 ONNX 图出现 `ReLU(Linear2 + Res)`，受锁定 PPU 顺序 `Act→ResAdd` 约束需拆出独立 ReLU）、`4.2` 单算子验收 |
| **4** | `residual_add_int8` | `ResidualAddInt8Kernel` | 独立逐元素饱和 INT8 残差加：`clamp(A[m, n] + B[m, n], -128, 127)`（`VEC_ADD(sat_en=1)`） | `4.2` 独立 Residual 算子验收、未融合双分支 Add 节点 |

**四条不可违背的硬边界**：
1. **单向消费冻结 `TileSpec`**：所有模板严格只读消费 `sw/compiler/ir/schedule_ir.py` 中的 `TileSpec` 与 `L1Slice`，**严禁修改 `sw/compiler/ir/*`**，不做整图切分、不做全局 L1 Arena 分配。
2. **零魔数与符号化输出**：模板绝不硬编码 64-bit 指令位域、Opcode 或 CSR 编号，统一引用 `sw/compiler/ir/npu_isa_v1.py`（`CsrId` / `DType` / `PipeId` / `ENUMS` / `ONCHIP_ADDR_MAP`），输出符号化 `KernelOp` 序列交由 `3.2c` 后端完成 CSR 优化、静态死锁/越界门禁与 SSOT 64-bit 编码。
3. **仅使用 Iter-1 锁定的 19 条 P1 指令集**：`NOP, SET_EVENT, WAIT_EVENT, HALT, LOOP_BEGIN, LOOP_END, AGU_INIT, AGU_STEP, CFG_SETI, MOVI, TMA_LOAD_2D, TMA_STORE_2D, TMA_COPY_L1, MXU_GEMM, PPU_STORE, VEC_ADD, VEC_SUB, VEC_MUL, VEC_MAX`；绝不发射写 `G0 (CSR_EXT_BASE_0..7)` 指令。
4. **硬件透明性**：同一模板生成的指令流在 `GEN1_4T (PHYS_K0=8)` 与 `KV260_ITER1_K2 (PHYS_K0=2)` 上 100% 逐比特通用，模板代码不感知 `PHYS_K0`。

---

### 1.2 方案对比与选型留痕（为什么选 A 而不是 B）

#### 决策 K-1：`TileSpec` 扩展参数传递方式（兼容冻结 `schedule_ir.py`）
| 维度 | **方案 A（采纳）：保持 `TileSpec` 零修改，通过强校验 `TileSpec.extra` 字典传递调度元数据** | **方案 B（淘汰）：修改 `sw/compiler/ir/schedule_ir.py` 新增 `events/strides/quant_cfg` 字段** |
| :--- | :--- | :--- |
| **G1 冻结契约合规性** | **100% 合规**（零改动 `sw/compiler/ir/*`，`test_ir_contracts.py` 与多团队并行零冲突） | 违反 P0 冻结目录边界，需触发 `G1.5 ECO` 四方联签并打断 `3.2/4.2/4.3` |
| **类型与校验安全性** | 在 `sw/kernels/base.py` 定义强类型冻结 dataclass `KernelExtraConfig.from_tile_spec(spec)`，缺失/越界字段立即抛带错误码的 `KernelValidationError` | 编译期字段平铺，但不同算子（GEMM vs ReLU vs FlashAttn）字段差异大，反而导致大量 `Optional` 空字段 |
| **淘汰理由** | 方案 A 零侵入冻结契约，且通过 `KernelExtraConfig` 解析器获得等价的强类型与静态校验保障。 | 破坏 G1 冻结契约且造成多算子共享 dataclass 膨胀。 |

#### 决策 K-2：Bias / ReLU / Residual 的算子组织方式（融合 vs 独立模板）
| 维度 | **方案 A（采纳）：双轨提供——`gemm_int8` 内建 `PPU_STORE` 融合能力 + 同步交付 3 个独立 `VEC` 模板（`bias_add_int8` / `relu_int8` / `residual_add_int8`）** | **方案 B（淘汰）：仅写 1 个大融合 `gemm_int8`（无独立 Bias/ReLU/Res 模板）** | **方案 C（淘汰）：禁止 PPU 融合，全部拆成 4 个独立算子串行执行** |
| :--- | :--- | :--- | :--- |
| **L1 带宽与延迟（`64×64` INT8）** | 融合路径 **0 额外 L1 往返**（`PPU_STORE` 单遍完成 Bias+Requant+ReLU+ResAdd，`~275 cyc`）；遇 Post-Residual ReLU 时仅追加 1 次 `VEC_MAX`（`~258 cyc`） | 无法支持 Post-Residual ReLU（`ReLU(Lin2 + Res)`，因硬件 PPU 锁定顺序为 `Act→ResAdd`），也无法被 `4.2 Kernel QA` 独立单测 Bias/ReLU/Residual | 每层多 3 遍 L1 读写 + 3 次同步气泡，额外消耗 **~800 cyc / Tile**（性能暴跌 2.5×）且浪费 PPU 融合硬件 |
| **验证完备性** | 同时覆盖 `4.2` 单算子边界压测与 `4.4` 整网高性能闭环，直接验证 `VEC_ADD/VEC_MAX` RTL 通路 | 漏测 `VEC` 管道在 Iter-1 算子层的端到端调用 | 无法验证 `PPU_STORE` 的 `bias_en`/`act_type`/`res_add_en` 融合通路 |
| **结论** | **选方案 A**：高性能融合路径与独立正交微核兼得。 | 淘汰。 | 淘汰。 |

#### 决策 K-3：`gemm_int8` K 维双缓冲循环展开策略（三分支 vs 统一循环）
| 维度 | **方案 A（采纳）：按 `k_chunks` 三分支特化（`k_chunks == 1` 直通、`k_chunks == 2` 展开双块、`k_chunks >= 3` Prologue + `LOOP(cnt = k_chunks - 2)` + Epilogue）** | **方案 B（淘汰）：全部用单缓冲 `LOOP(cnt = k_chunks)`** | **方案 C（淘汰）：完全 Python 展开（不使用 `LOOP_BEGIN/END` 与 `@AGU`）** |
| :--- | :--- | :--- | :--- |
| **指令体积（`K_chunks = 64`）** | 恒定 **~32 条指令（256 B）**，远低于 `4 KB InstFIFO`（512 条上限） | 恒定 ~22 条指令 | 膨胀至 **~450 条指令（3.6 KB）**，大 `K` 层直接撑爆 `4 KB InstFIFO` 引发取指停顿 |
| **MFU 与访存掩盖** | `k_chunks >= 2` 时 `TMA_LD` 与 `MXU` 完全 Ping/Pong 重叠，稳态周期 `max(T_tma, T_mxu)`，MFU ≥ 55% | 无双缓冲重叠，周期退化为 `T_tma + T_mxu`，MFU 暴跌 30–45% | 同 A 重叠，但指令缓存压力不可接受 |
| **事件守恒安全性** | 三分支显式保证 `k_chunks=1/2` 零 WAR 残余信用、`k_chunks>=3` Epilogue 精准消费最后 1 枚 WAR，任意 `k_chunks >= 1` 退出时 `EVT[0..15] == 0` | 简单但牺牲性能 | 展开大循环易超出 4-bit 事件槽或 I-Cache |
| **结论** | **选方案 A**：指令数 $O(1)$、双缓冲满流水、事件 100% 守恒。 | 淘汰。 | 淘汰。 |

#### 决策 K-4：独立 `bias_add_int8` 的 1D Bias 行广播实现方式
| 维度 | **方案 A（采纳）：`m_valid == 1` 单条 `VEC_ADD(rows=1)`；`m_valid > 1` 用 `LOOP(lvl=0, cnt=m_valid)` + `@AGU` 步进 `X`/`Y`、固定 `SRC1 = l1_bias`** | **方案 B（淘汰）：依赖 `CSR_VEC_SHAPE.row_bcast_en=1` 单条多行 `VEC_ADD`** |
| :--- | :--- | :--- |
| **ISA 语义准确性** | **100% 精确**：`npu_isa_v1.md` §3.4 定义 `row_bcast_en=1` 是“每行广播 1 个标量”（用于 `[M, 1]` 乘 `[M, N]`，如 RMSNorm/Softmax 归一化），而非 `[1, N]` 广播到 `[M, N]`！方案 A 逐行固定 `SRC1=l1_bias` 并步进 `@AGU_x/@AGU_y`，语义零歧义且 0 额外 L1 拷贝 | **语义错误**：`row_bcast_en=1` 会把 `Bias[m]` 广播到整行 `m`，而非把 `Bias[n]` 加到列 `n`！ |
| **周期开销** | `LOOP_END` 为 0 气泡回跳，每行仅多 1 拍 `LOOP_END`（对 `M=16, N=64` 仅 +16 拍），L1 空间零膨胀 | 语义不可用；若改用 `TMA_COPY_L1` 展开 `[1, N]→[M, N]` 则多耗 `M` 倍 L1 空间与搬运拍数 |
| **结论** | **选方案 A**：严格匹配 ISA 硬件语义且零额外 L1 占用。 | 淘汰。 |

---

## 二、 精确 I/O 数据结构与 Python 模块/函数签名（Mandatory Item 1）

### 2.1 目录与模块规划（`sw/kernels/`）

```text
sw/kernels/
├── __init__.py          # 导出 KernelOp, KernelValidationError, KernelExtraConfig, MicroKernelTemplate, KERNEL_REGISTRY
├── docs/
│   └── p1_kernels_lld.md # 本详设文档
├── base.py              # KernelOp, KernelValidationError(错误码), KernelExtraConfig, MicroKernelTemplate 抽象基类与公共校验/CSR 打包助手
├── registry.py          # op_kind -> MicroKernelTemplate 单例注册表与统一入口 emit_kernel(spec)
├── gemm_int8.py         # GemmInt8Kernel (op_kind="gemm_int8", 纯 GEMM 与融合 Bias/ReLU/Residual)
└── vec_p1.py            # BiasAddInt8Kernel ("bias_add_int8"), ReluInt8Kernel ("relu_int8"), ResidualAddInt8Kernel ("residual_add_int8")
```

### 2.2 核心数据结构与函数签名（`sw/kernels/base.py`）

```python
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from sw.compiler.ir.schedule_ir import L1Slice, TileSpec
from sw.compiler.ir.npu_isa_v1 import CsrId, DType, ENUMS, ONCHIP_ADDR_MAP, PipeId

# ── 1. 算子库符号化指令 IR（由 3.1 发射，3.2c 消费，绝不硬编码 Opcode/位域）──
@dataclass(frozen=True)
class KernelOp:
    mnemonic: str                         # 必须属于 Iter-1 19 条 P1 助记符之一
    flags: Dict[str, int] = field(default_factory=dict)  # 语义化标志字段，由 3.2c codegen 按 SSOT 打包进 6-bit FLAGS
    dst: int = 0                          # 16-bit 目标操作数（L1/ACC/SREG/@AGU/ext_off_hi/event_mask/loop_cnt）
    src0: int = 0                         # 16-bit 源操作数 0
    src1: int = 0                         # 16-bit 源操作数 1
    imm48: int = 0                        # 仅 CFG_SETI 使用（48-bit CSR 载荷）
    csr_id: Optional[int] = None          # 仅 CFG_SETI 使用（CsrId 整数值，禁止 G0: 0x00..0x07）
    comment: str = ""                     # 人类可读汇编注释（反汇编与调试追踪用）

# ── 2. 错误码异常类 ──
class KernelValidationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code                  # e.g., "E_KRN_ACC_OOB", "E_KRN_PP_XOR_ALIAS"
        super().__init__(f"[{code}] {message}")

# ── 3. TileSpec.extra 强类型解析视图（不修改冻结 TileSpec）──
@dataclass(frozen=True)
class QuantCsrParams:
    scale_is_fp16: int = 0                # Iter-1 固定 0（INT8 定点量化）
    gran: int = 0                         # 0=PerTensor, 1=PerChannel
    shift_amt: int = 0                    # uint8, 0..47
    scale_or_l1: int = 1                  # gran=0: uint16 multiplier; gran=1: L1 line addr of uint16[N_tiles*16]
    zp_or_l1: int = 0                     # gran=0: signed int16 (-32768..32767); gran=1: L1 line addr of int16[N_tiles*16]

@dataclass(frozen=True)
class PostOpCsrParams:
    res_add_en: int = 0                   # 0/1，必须与 TileSpec.res_add_en 一致
    round_mode: int = 0                   # 0=RNE, 1=RTZ
    act_type: int = 0                     # 0=NONE, 1=RELU, 2=CLAMP, 3=RELU6
    clamp_max: int = 127                  # signed int16
    clamp_min: int = -128                 # signed int16

@dataclass(frozen=True)
class KernelExtraConfig:
    sku_l1_kb: int                        # 256 (Gen-1/KV260) 或 512 (Gen-2)
    m_valid: int                          # 当前 M 块有效行数 (1 <= m_valid <= m_tile)
    n_valid: int                          # 当前 N 块有效列数 (1 <= n_valid <= n_tile)
    k_last_valid: int                     # 末个 K-chunk 有效 K 维元素数 (1 <= k_last_valid <= k_tile)
    ext_offsets: Dict[str, int]           # 各张量在对应 EXT_BASE 内的起始字节偏移 (uint32)
    ext_strides_b: Dict[str, int]         # 外部 DDR 2D 行步长字节数 {"a": ..., "res": ..., "out": ...}
    k_step_ext_a_b: int                   # K 迭代步进 A 的 DDR 字节步长（通常 = k_tile）
    k_step_ext_b_b: int                   # K 迭代步进分形 B 的 DDR 字节步长（= K_tiles * N_tiles * 128）
    quant_cfg: QuantCsrParams             # 写入 CSR_QUANT[spec.quant_slot]
    postop_cfg: PostOpCsrParams           # 写入 CSR_POSTOP[spec.postop_slot]
    events: Dict[str, int]                # 分配给本算子的互异事件槽号（0..15）
    act_zp: int = 0                       # TMA_LOAD_2D pad_val（INT8，-128..127）
    out_to_ddr: bool = True               # True: 末尾发射 TMA_STORE_2D；False: 结果留驻 L1（Cascading）
    a_in_l1: bool = False                 # True: A 已在 L1 就绪（跳过首块 TMA_LOAD_2D A）
    res_in_l1: bool = False               # True: Res 已在 L1 就绪（跳过 TMA_LOAD_2D Res）
    bias_in_l1: bool = False              # True: Bias 已在 L1 就绪（跳过 TMA_LOAD_2D Bias）
    quant_l1_loaded: bool = False         # True: Per-Channel Scale/ZP 已在 L1 就绪
    relu_zp: int = 0                      # relu_int8 专用：ReLU 下界阈值（INT8，通常=out_zp）
    vec_loop_lvl: int = 0                 # bias_add_int8 专用：使用的硬件循环层号 (0..3)
    k_loop_lvl: int = 0                   # gemm_int8 专用：K 稳态双缓冲使用的硬件循环层号 (0..3)

    @classmethod
    def from_tile_spec(cls, spec: TileSpec) -> "KernelExtraConfig": ...

# ── 4. 统一微核模板基类 ──
class MicroKernelTemplate(ABC):
    op_kind: str

    def validate(self, spec: TileSpec) -> KernelExtraConfig:
        """执行全套公共校验 + 子类专有校验，返回解析后的 KernelExtraConfig。"""
        ...

    @abstractmethod
    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None: ...

    @abstractmethod
    def emit(self, spec: TileSpec) -> List[KernelOp]:
        """先调用 validate(spec)，再输出确定性、事件守恒的 KernelOp 指令序列（不含 HALT）。"""
        ...

# ── 5. 公共 CSR 48-bit 载荷打包纯函数（100% 对齐 arch/specs/npu_isa_v1.md §3.4）──
def pack_csr_quant(q: QuantCsrParams) -> int: ...
def pack_csr_postop(p: PostOpCsrParams) -> int: ...
def pack_csr_tma_stride(ext_stride_b: int, l1_stride_lines: int) -> int: ...
def pack_csr_tma_shape(rows: int, row_bytes: int, pad_val: int) -> int: ...
def pack_csr_tma_ld_attr(ld_dtype: int, sparse_24_en: int = 0) -> int: ...
def pack_csr_tma_st_attr(st_dtype: int) -> int: ...
def pack_csr_mxu_shape(m_tiles: int, n_tiles: int, k_tiles: int, wgt_dtype: int,
                       gemv_fold: int = 0, sparse: int = 0) -> int: ...
def pack_csr_ppu_attr(res_l1_addr: int, dst_stride: int, res_dtype: int,
                      postop_id: int, quant_id: int) -> int: ...
def pack_csr_vec_shape(rows: int, vec_len: int, row_stride_lines: int, row_bcast_en: int = 0) -> int: ...

# ── 6. 注册表入口（sw/kernels/registry.py）──
def get_kernel(op_kind: str) -> MicroKernelTemplate: ...
def emit_kernel(spec: TileSpec) -> List[KernelOp]: ...
def list_supported_kernels() -> Tuple[str, ...]: ...
```

---

## 三、 核心算法、位精确公式与微核指令流伪码（Mandatory Item 2）

### 3.1 跨团队锁定的位精确数据布局与数学契约（对齐 `#14` & `#15`）

#### （1）片上 L1 / ACC 规范内存布局（32B/Line 编址）
设 `M_tiles = ceil(m_tile / 16)`，`N_tiles = ceil(n_tile / 16)`，`K_tiles = ceil(k_tile / 8)`：
1. **激活矩阵 `A`（`l1_bufs["a"]`）**：行主序 `[M_tiles * 16, K_tiles * 8]` INT8，行步长固定为：
   $$\text{a\_l1\_stride\_lines} = \left\lceil \frac{K_{\text{tiles}} \times 8}{32} \right\rceil$$
   每行有效字节 `[0 .. K_tiles*8 - 1]`，单块总行数 `lines_a = M_tiles * 16 * a_l1_stride_lines`。
2. **分形权重矩阵 `B`（`l1_bufs["b"]`）**：微块分形布局 `(k_t, n_t, k0=8, n0=16)` INT8，其中 `0 <= k_t < K_tiles`、`0 <= n_t < N_tiles`。每个 `8×16` 微块占 `128 B = 4` 个连续 32B Line，块内行主序（`k0` 外维、`n0` 内维）。单个 `(K_tile, N_tile)` 块占用 `lines_b = K_tiles * N_tiles * 4` 行，在 DDR（`EXT_BASE_0`）中完全连续，单条 `TMA_LOAD_2D` 以 `rows = K_tiles * N_tiles, row_bytes = 128, ext_stride_B = 128, l1_stride_lines = 4` 整块长 Burst 搬入。
3. **累加器 `ACC`（`0xC000` / `0xC800`）**：Tile-Major 布局，子块 `(m_t, n_t)` 起始 Line 地址为 `acc_base + (m_t * N_tiles + n_t) * 32`；子块内为 `16×16` 行主序 INT32（`1024 B = 32` Lines）。单 Bank 上限 `16 KB = 512 Lines`，因此硬约束 `M_tiles * N_tiles <= 16`。
4. **偏置 `Bias`（`l1_bufs["bias"]`）**：连续 `int32[N_tiles * 16]`，共 `2 * N_tiles` Lines（每 16 通道 64B = 2 Lines）。`TMA_LOAD_2D` 以 `rows = 1, row_bytes = N_tiles * 64, ext_stride_B = N_tiles * 64, l1_stride_lines = 2 * N_tiles` 搬入（通道数 > 1024 时自动拆为 `rows = N_tiles, row_bytes = 64, ext_stride_B = 64, l1_stride_lines = 2`）。
5. **逐通道量化表（`gran == 1` 时）**：`l1_bufs["scale"]` 存连续 `uint16[N_tiles * 16]`（`N_tiles` Lines），`l1_bufs["zp"]` 存连续 `int16[N_tiles * 16]`（`N_tiles` Lines）。**严禁用 `0x0000` 作为空哨兵**（`0x0000` 是合法 L1 地址）。
6. **输出 `Out`（`l1_bufs["out"]`）与残差 `Res`（`l1_bufs["res"]`）**：行主序 `[M_tiles * 16, N_tiles * 16]` INT8，行步长为：
   $$\text{out\_l1\_stride\_lines} = \left\lceil \frac{N_{\text{tiles}} \times 16}{32} \right\rceil$$
   当 `CSR_PPU_ATTR.dst_stride == 0` 时硬件默认取上式；显式写入 `out_l1_stride_lines` 保证与 `TMA_STORE_2D`、`TMA_LOAD_2D(res)` 100% 同口径。

#### （2）位精确算术公式（`MXU_GEMM` + `PPU_STORE` Option A 锁定）
- **`MXU_GEMM`**：对 `0 <= m < M_tiles*16, 0 <= n < N_tiles*16`，计算（`acc_en=0` 清零，`acc_en=1` 原地累加）：
  $$\text{ACC}[m, n] \leftarrow (\text{acc\_en} \cdot \text{ACC}[m, n]) + \sum_{k=0}^{K_{\text{tiles}}\cdot 8 - 1} \text{int32}(A[m, k]) \times \text{int32}(B_{\text{frac}}[k, n])$$
- **`PPU_STORE`（锁定阶段顺序：`Bias → Requant(+zp) → Act/Clamp → ResAdd → INT8 Sat`）**：
  1. **Bias 加法（防 INT32 过早回绕）**：$v = \text{int64}(\text{ACC}[m, n]) + (\text{bias\_en} \;?\; \text{int64}(\text{Bias}[n]) : 0)$
  2. **定点缩放与舍入（`scale_is_fp16 == 0`）**：取 $M = \text{uint64}(\text{scale}[n] \in [0, 65535])$，$s = \text{shift\_amt} \in [0, 47]$，$p = v \cdot M$：
     - 若 $s == 0$：$\text{quot} = p$；
     - 若 $s > 0$：令 $\text{neg} = (p < 0)$，$\text{mag} = |p|$，$q_0 = \text{mag} \gg s$，$r = \text{mag} \ \& \ ((1 \ll s) - 1)$，$h = 1 \ll (s - 1)$；
       - `RNE (0)`：$q_1 = q_0 + 1$ 当且仅当 $(r > h) \lor (r == h \land (q_0 \ \& \ 1) == 1)$，否则 $q_1 = q_0$；
       - `RTZ (1)`：$q_1 = q_0$；
       - 还原符号：$\text{quot} = -\text{int64}(q_1)$ 若 $\text{neg}$ 否则 $\text{int64}(q_1)$。
     - 叠加零点：$q = \text{quot} + \text{int64}(\text{zp}[n])$（$\text{zp}[n] \in [-32768, 32767]$）。
  3. **轻量激活与截断**：
     - `NONE (0)`：$a = q$
     - `RELU (1)`：$a = \max(q, \text{int64}(\text{zp}[n]))$
     - `CLAMP (2)` / `RELU6 (3)`：$a = \min(\max(q, \text{clamp\_min}), \text{clamp\_max})$
  4. **可选残差累加**：$y_{\text{pre}} = a + (\text{res\_add\_en} \;?\; \text{int64}(\text{Res}[m, n]) : 0)$
  5. **终态 INT8 饱和写回**：$\text{Out}[m, n] = \text{int8}(\min(\max(y_{\text{pre}}, -128), 127))$。

---

### 3.2 模板 1：`GemmInt8Kernel`（`sw/kernels/gemm_int8.py`）逐步骤伪码

#### （1）资源与事件约定
- 必填 `l1_bufs`：`a`, `b`, `out`；可选：`bias`（`bias_en=True` 必填）、`res`（`res_add_en=True` 必填）、`scale` & `zp`（`quant_cfg.gran == 1` 必填）。
- 当 `k_chunks >= 2` 时，要求 `l1_bufs["a"].pp_xor > 0`（除非 `a_in_l1=True`）且 `l1_bufs["b"].pp_xor > 0`。
- 事件槽（`cfg.events`，全部互异且默认占用单 Tile 槽区 `0..5`，预留 `6..12` 给 `3.2c` `pipe_scheduler.py` 执行跨 Tile / 跨层 `A/B/Aux/Out/ACC` WAR/RAW 同步）：
  - `e_tma2mxu`（默认槽 `0`，RAW: `TMA_LD → MXU`）
  - `e_mxu2tma`（默认槽 `1`，WAR: `MXU → TMA_LD`，仅 `k_chunks >= 3` 使用）
  - `e_mxu2ppu`（默认槽 `2`，RAW: `MXU → PPU`）
  - `e_ppu2st`（默认槽 `3`，RAW: `PPU → TMA_ST`，仅 `out_to_ddr=True` 使用）
  - `e_aux2ppu`（默认槽 `4`，RAW: `TMA_LD → PPU`，当需要加载 `bias`/`res`/`scale`/`zp` 时使用；独立事件槽彻底解耦 `MXU` K-loop 与 `PPU` 辅助张量加载，避免 `e_tma2mxu` 令牌语义混淆！）
- `@AGU` 槽（仅 `k_chunks >= 3` 需要，共 6 槽，取自 `spec.agu_slots[0..5]`）：
  - `agu_a_ld`（L1 Ping/Pong，初值 `a.base_line`，`pp_xor=a.pp_xor`，`pp_lvl_mask = 1 << lvl`）
  - `agu_a_mxu`（L1 Ping/Pong，初值 `a.base_line ^ a.pp_xor`——从 Pong 起步算 Chunk 1，`pp_xor=a.pp_xor`，`pp_lvl_mask = 1 << lvl`）
  - `agu_b_ld`（L1 Ping/Pong，初值 `b.base_line`，`pp_xor=b.pp_xor`，`pp_lvl_mask = 1 << lvl`）
  - `agu_b_mxu`（L1 Ping/Pong，初值 `b.base_line ^ b.pp_xor`，`pp_xor=b.pp_xor`，`pp_lvl_mask = 1 << lvl`）
  - `agu_ext_a`（EXT 32-bit，初值 `ext_offsets["a"] + 2 * k_step_ext_a_b`，`step[lvl] = k_step_ext_a_b`）
  - `agu_ext_b`（EXT 32-bit，初值 `ext_offsets["b"] + 2 * k_step_ext_b_b`，`step[lvl] = k_step_ext_b_b`）
  - **关键尾块修正（`k_last_valid < k_tile`）**：若末个 K-chunk 存在 K 维非对齐尾块（`k_last_valid < k_tile`），稳态 `LOOP` 仅运行到倒数第 2 块（`cnt = k_chunks - 3` 当 `k_chunks >= 4`），最后 1 块 `A` 搬运在 Epilogue 前单独以 `row_bytes = k_last_valid` 发射，彻底避免越界读 DDR `A`！

#### （2）5-Pipe 稳态双缓冲时序图（`k_chunks >= 3`）

```mermaid
sequenceDiagram
    participant TMA_LD as "TMA_LD (Pipe 0)"
    participant MXU as "MXU (Pipe 2)"
    participant PPU as "PPU (Pipe 3)"
    participant TMA_ST as "TMA_ST (Pipe 1)"

    Note over TMA_LD,MXU: Prologue (Chunk 0 -> Ping, Chunk 1 -> Pong)
    TMA_LD->>TMA_LD: "Load A0, B0 -> Ping"
    TMA_LD-->>MXU: "SET e_tma2mxu (+1)"
    TMA_LD->>TMA_LD: "Load A1, B1 -> Pong"
    TMA_LD-->>MXU: "SET e_tma2mxu (+1)"
    MXU->>MXU: "WAIT e_tma2mxu (-1) & GEMM C0 (acc=0)"
    MXU-->>TMA_LD: "SET e_mxu2tma (+1 WAR)"

    Note over TMA_LD,MXU: Steady LOOP (cnt = k_chunks - 2)
    loop "i = 2 .. k_chunks - 1"
        TMA_LD->>TMA_LD: "WAIT e_mxu2tma (-1) & Load Ai, Bi -> @AGU_ld"
        TMA_LD-->>MXU: "SET e_tma2mxu (+1)"
        MXU->>MXU: "WAIT e_tma2mxu (-1) & GEMM C(i-1) (@AGU_mxu, acc=1)"
        MXU-->>TMA_LD: "SET e_mxu2tma (+1 WAR)"
    end

    Note over TMA_LD,TMA_ST: Epilogue (Drain WAR + Final GEMM + PPU + Store)
    TMA_LD->>TMA_LD: "WAIT e_mxu2tma (-1) [Drain residual WAR!]"
    TMA_LD->>TMA_LD: "Load Bias / Res / Scale / ZP (if needed)"
    TMA_LD-->>PPU: "SET e_aux2ppu (+1)"
    MXU->>MXU: "WAIT e_tma2mxu (-1) & GEMM C_last (acc=1)"
    MXU-->>PPU: "SET e_mxu2ppu (+1)"
    PPU->>PPU: "WAIT e_mxu2ppu & e_aux2ppu -> PPU_STORE -> L1_out"
    PPU-->>TMA_ST: "SET e_ppu2st (+1)"
    TMA_ST->>TMA_ST: "WAIT e_ppu2st (-1) & TMA_STORE_2D -> DDR"
```

#### （3）`GemmInt8Kernel.emit(spec)` 完整步骤伪码

```python
def emit(self, spec: TileSpec) -> List[KernelOp]:
    cfg = self.validate(spec)
    ops: List[KernelOp] = []
    M_tiles = ceil_div(spec.m_tile, 16)
    N_tiles = ceil_div(spec.n_tile, 16)
    K_tiles = ceil_div(spec.k_tile, 8)
    a_l1_stride = ceil_div(K_tiles * 8, 32)
    out_l1_stride = ceil_div(N_tiles * 16, 32)
    acc_addr = ONCHIP_ADDR_MAP["ACC_BANK0_BASE"] if spec.acc_bank_id == 0 else ONCHIP_ADDR_MAP["ACC_BANK1_BASE"]

    # Step 1: 配置静态 CSR（MXU / QUANT / POSTOP / PPU / TMA_LD_ATTR / TMA_ST）
    ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8)))
    ops.append(cfg_seti(CsrId.CSR_MXU_SHAPE, pack_csr_mxu_shape(M_tiles, N_tiles, K_tiles, DType.INT8, int(spec.gemv_fold_en))))
    ops.append(cfg_seti(CsrId.CSR_QUANT_0 + spec.quant_slot, pack_csr_quant(cfg.quant_cfg)))
    ops.append(cfg_seti(CsrId.CSR_POSTOP_0 + spec.postop_slot, pack_csr_postop(cfg.postop_cfg)))
    res_l1 = spec.l1_bufs["res"].base_line if spec.res_add_en else 0
    ops.append(cfg_seti(CsrId.CSR_PPU_ATTR, pack_csr_ppu_attr(
        res_l1_addr=res_l1, dst_stride=out_l1_stride, res_dtype=DType.INT8,
        postop_id=spec.postop_slot, quant_id=spec.quant_slot)))

    # 辅助加载函数：加载单个 K-chunk 的 A (行主序) 和 B (分形)
    def emit_load_ab_literal(dst_a, dst_b, ext_off_a, ext_off_b, k_valid_bytes):
        if not cfg.a_in_l1:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, k_valid_bytes, cfg.act_zp & 0xFF)))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(cfg.ext_strides_b["a"], a_l1_stride)))
            ops.append(tma_load_2d_lit(spec.ext_base_ids["a"], dst_a, ext_off_a, zero_pad_en=1))
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(K_tiles * N_tiles, 128, 0)))
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4)))
        ops.append(tma_load_2d_lit(spec.ext_base_ids["b"], dst_b, ext_off_b, zero_pad_en=0))

    # Step 2: 三分支 K 维主循环（保证所有分支退场后事件计数严格归 0）
    a_ping = spec.l1_bufs["a"].base_line
    b_ping = spec.l1_bufs["b"].base_line
    e_raw = cfg.events["tma_to_mxu"]
    e_war = cfg.events.get("mxu_to_tma", -1)
    e_m2p = cfg.events["mxu_to_ppu"]

    if spec.k_chunks == 1:
        emit_load_ab_literal(a_ping, b_ping, cfg.ext_offsets["a"], cfg.ext_offsets["b"], cfg.k_last_valid)
        ops.append(set_event(PipeId.TMA_LD, 1 << e_raw))
        ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1))
        ops.append(mxu_gemm(acc_addr, a_ping, b_ping, act_dtype=DType.INT8, acc_en=0, wgt_same_as_act=1))
        ops.append(set_event(PipeId.MXU, 1 << e_m2p))

    elif spec.k_chunks == 2:
        a_pong = a_ping ^ spec.l1_bufs["a"].pp_xor
        b_pong = b_ping ^ spec.l1_bufs["b"].pp_xor
        # Chunk 0 -> Ping
        emit_load_ab_literal(a_ping, b_ping, cfg.ext_offsets["a"], cfg.ext_offsets["b"], spec.k_tile)
        ops.append(set_event(PipeId.TMA_LD, 1 << e_raw))
        # Chunk 1 -> Pong (与 MXU C0 并发，无需 WAR 事件)
        emit_load_ab_literal(a_pong, b_pong,
                             cfg.ext_offsets["a"] + cfg.k_step_ext_a_b,
                             cfg.ext_offsets["b"] + cfg.k_step_ext_b_b,
                             cfg.k_last_valid)
        ops.append(set_event(PipeId.TMA_LD, 1 << e_raw))
        # MXU C0 (acc=0) -> MXU C1 (acc=1)
        ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1))
        ops.append(mxu_gemm(acc_addr, a_ping, b_ping, act_dtype=DType.INT8, acc_en=0, wgt_same_as_act=1))
        ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1))
        ops.append(mxu_gemm(acc_addr, a_pong, b_pong, act_dtype=DType.INT8, acc_en=1, wgt_same_as_act=1))
        ops.append(set_event(PipeId.MXU, 1 << e_m2p))

    else:  # spec.k_chunks >= 3
        a_pong = a_ping ^ spec.l1_bufs["a"].pp_xor
        b_pong = b_ping ^ spec.l1_bufs["b"].pp_xor
        lvl = cfg.k_loop_lvl
        s_ald, s_amx, s_bld, s_bmx, s_ea, s_eb = spec.agu_slots[:6]
        has_k_tail = (cfg.k_last_valid < spec.k_tile)
        # 若末块有 K 尾块，把末块加载移出稳态循环，稳态仅跑 full chunks
        steady_cnt = (spec.k_chunks - 3) if has_k_tail else (spec.k_chunks - 2)

        # 初始化 6 个 @AGU 槽
        ops.append(agu_init_l1(s_ald, init_l1=a_ping, pp_xor=spec.l1_bufs["a"].pp_xor, pp_lvl_mask=1 << lvl))
        ops.append(agu_init_l1(s_amx, init_l1=a_pong, pp_xor=spec.l1_bufs["a"].pp_xor, pp_lvl_mask=1 << lvl))
        ops.append(agu_init_l1(s_bld, init_l1=b_ping, pp_xor=spec.l1_bufs["b"].pp_xor, pp_lvl_mask=1 << lvl))
        ops.append(agu_init_l1(s_bmx, init_l1=b_pong, pp_xor=spec.l1_bufs["b"].pp_xor, pp_lvl_mask=1 << lvl))
        ops.append(agu_init_ext(s_ea, init_ext=cfg.ext_offsets["a"] + 2 * cfg.k_step_ext_a_b))
        ops.append(agu_init_ext(s_eb, init_ext=cfg.ext_offsets["b"] + 2 * cfg.k_step_ext_b_b))
        ops.append(agu_step(s_ea, lvl, cfg.k_step_ext_a_b))
        ops.append(agu_step(s_eb, lvl, cfg.k_step_ext_b_b))
        agu_mask = (1 << s_ald) | (1 << s_amx) | (1 << s_bld) | (1 << s_bmx) | (1 << s_ea) | (1 << s_eb)

        # Prologue: Load C0 -> Ping, Load C1 -> Pong, MXU C0 (acc=0) + SET WAR
        emit_load_ab_literal(a_ping, b_ping, cfg.ext_offsets["a"], cfg.ext_offsets["b"], spec.k_tile)
        ops.append(set_event(PipeId.TMA_LD, 1 << e_raw))
        emit_load_ab_literal(a_pong, b_pong,
                             cfg.ext_offsets["a"] + cfg.k_step_ext_a_b,
                             cfg.ext_offsets["b"] + cfg.k_step_ext_b_b,
                             spec.k_tile)
        ops.append(set_event(PipeId.TMA_LD, 1 << e_raw))
        ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1))
        ops.append(mxu_gemm(acc_addr, a_ping, b_ping, act_dtype=DType.INT8, acc_en=0, wgt_same_as_act=1))
        ops.append(set_event(PipeId.MXU, 1 << e_war))  # WAR +1

        # Steady Loop (cnt = steady_cnt; 若 k_chunks==3 且 has_k_tail 则 steady_cnt==0 直接跳过)
        if steady_cnt > 0:
            body_ops = []
            body_ops.append(wait_event(PipeId.TMA_LD, 1 << e_war, consume=1))
            if not cfg.a_in_l1:
                body_ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, spec.k_tile, cfg.act_zp & 0xFF)))
                body_ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(cfg.ext_strides_b["a"], a_l1_stride)))
                body_ops.append(tma_load_2d_agu(spec.ext_base_ids["a"], agu_alias(s_ald), agu_alias(s_ea), zero_pad_en=1))
            body_ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(K_tiles * N_tiles, 128, 0)))
            body_ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4)))
            body_ops.append(tma_load_2d_agu(spec.ext_base_ids["b"], agu_alias(s_bld), agu_alias(s_eb), zero_pad_en=0))
            body_ops.append(set_event(PipeId.TMA_LD, 1 << e_raw))
            body_ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1))
            body_ops.append(mxu_gemm(acc_addr, agu_alias(s_amx), agu_alias(s_bmx), act_dtype=DType.INT8, acc_en=1, wgt_same_as_act=1))
            body_ops.append(set_event(PipeId.MXU, 1 << e_war))
            # end_pc_off = len(body_ops) + 1（严格对齐 npu_isa_v1.md §5.6）
            ops.append(loop_begin(lvl, steady_cnt, end_pc_off=len(body_ops) + 1))
            ops.extend(body_ops)
            ops.append(loop_end(lvl, agu_update_mask=agu_mask))

        # 若末块存在 K 尾块：额外执行 1 步尾块加载 + 倒数第 2 块 MXU（用精确 k_last_valid，无越界读！）
        if has_k_tail:
            last_idx = spec.k_chunks - 1
            # 此时 last_idx 落入的 ping/pong 相位为 last_idx % 2；前一块 (last_idx-1) 相位为 (last_idx-1) % 2
            ld_a_tail = a_ping if (last_idx % 2 == 0) else a_pong
            ld_b_tail = b_ping if (last_idx % 2 == 0) else b_pong
            mx_a_prev = a_ping if ((last_idx - 1) % 2 == 0) else a_pong
            mx_b_prev = b_ping if ((last_idx - 1) % 2 == 0) else b_pong
            ops.append(wait_event(PipeId.TMA_LD, 1 << e_war, consume=1))
            emit_load_ab_literal(ld_a_tail, ld_b_tail,
                                 cfg.ext_offsets["a"] + last_idx * cfg.k_step_ext_a_b,
                                 cfg.ext_offsets["b"] + last_idx * cfg.k_step_ext_b_b,
                                 cfg.k_last_valid)
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1))
            ops.append(mxu_gemm(acc_addr, mx_a_prev, mx_b_prev, act_dtype=DType.INT8, acc_en=1, wgt_same_as_act=1))
            ops.append(set_event(PipeId.MXU, 1 << e_war))

        # Epilogue: 排空残余 1 枚 WAR 令牌 + 消费末枚 RAW 执行末块 MXU
        last_a = a_ping if ((spec.k_chunks - 1) % 2 == 0) else a_pong
        last_b = b_ping if ((spec.k_chunks - 1) % 2 == 0) else b_pong
        ops.append(wait_event(PipeId.TMA_LD, 1 << e_war, consume=1))
        ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1))
        ops.append(mxu_gemm(acc_addr, last_a, last_b, act_dtype=DType.INT8, acc_en=1, wgt_same_as_act=1))
        ops.append(set_event(PipeId.MXU, 1 << e_m2p))

    # Step 3: 加载 PPU 辅助张量（Bias / Per-Ch Scale & ZP / Residual），与末块 MXU 并发！
    aux_loaded = False
    if spec.bias_en and not cfg.bias_in_l1:
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT32)))
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(N_tiles, 64, 0)))
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(64, 2)))
        ops.append(tma_load_2d_lit(spec.ext_base_ids["bias"], spec.l1_bufs["bias"].base_line, cfg.ext_offsets["bias"], zero_pad_en=0))
        aux_loaded = True
    if cfg.quant_cfg.gran == 1 and not cfg.quant_l1_loaded:
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT16)))
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(N_tiles, 32, 0)))
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1)))
        ops.append(tma_load_2d_lit(spec.ext_base_ids["scale"], spec.l1_bufs["scale"].base_line, cfg.ext_offsets["scale"], zero_pad_en=0))
        ops.append(tma_load_2d_lit(spec.ext_base_ids["zp"], spec.l1_bufs["zp"].base_line, cfg.ext_offsets["zp"], zero_pad_en=0))
        aux_loaded = True
    if spec.res_add_en and not cfg.res_in_l1:
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8)))
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0)))
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(cfg.ext_strides_b["res"], out_l1_stride)))
        ops.append(tma_load_2d_lit(spec.ext_base_ids["res"], spec.l1_bufs["res"].base_line, cfg.ext_offsets["res"], zero_pad_en=1))
        aux_loaded = True

    if aux_loaded:
        e_aux = cfg.events["tma_to_ppu"]
        ops.append(set_event(PipeId.TMA_LD, 1 << e_aux))
        ops.append(wait_event(PipeId.PPU, (1 << e_m2p) | (1 << e_aux), consume=1))
    else:
        ops.append(wait_event(PipeId.PPU, 1 << e_m2p, consume=1))

    # Step 4: PPU_STORE 融合写回 L1
    bias_l1 = spec.l1_bufs["bias"].base_line if spec.bias_en else 0
    ops.append(ppu_store(dst=spec.l1_bufs["out"].base_line, src0=acc_addr, src1=bias_l1,
                         out_dtype=DType.INT8, bias_en=int(spec.bias_en), acc_is_fp32=0))

    # Step 5: 可选写出到 DDR（若 out_to_ddr=False 则留驻 L1，由 3.2c 插入跨层事件）
    if cfg.out_to_ddr:
        e_p2s = cfg.events["ppu_to_st"]
        ops.append(set_event(PipeId.PPU, 1 << e_p2s))
        ops.append(wait_event(PipeId.TMA_ST, 1 << e_p2s, consume=1))
        ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8)))
        ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0)))
        ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(cfg.ext_strides_b["out"], out_l1_stride)))
        ops.append(tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets["out"], spec.l1_bufs["out"].base_line))

    return ops
```

> **数学验证（`k_chunks >= 3` Epilogue 末块相位正确性）**：
> - 注意上文 `Epilogue` 直接使用确定性字面量 `last_a` / `last_b`（而非 `@AGU`），完全免疫 `steady_cnt == 0` 或 `has_k_tail == True` 引起的循环退出后 `@AGU` 相位差异！
> - 同时校验事件净增量：`Prologue`：`e_raw` `+2-1=+1`，`e_war` `+1`；每轮稳态（含可选 `has_k_tail` 步）：`e_raw` `+1-1=0`，`e_war` `-1+1=0`；`Epilogue`：`e_war` `-1=0`，`e_raw` `-1=0`，`e_m2p` `+1-1=0`，`e_aux` `+1-1=0`，`e_p2s` `+1-1=0`。**任意 `k_chunks >= 1`、任意 `has_k_tail ∈ {False, True}` 退场后所有事件槽严格为 0！**

---

### 3.3 模板 2–4：独立 P1 向量微核（`sw/kernels/vec_p1.py`）

三者共享 `row_stride_lines = ceil_div(cfg.n_valid, 32)`（对齐 L1 32B-Line 粒度），使用互异事件 `e_tma2vec = cfg.events["tma_to_vec"]` 与 `e_vec2st = cfg.events["vec_to_st"]`：

#### （1）`BiasAddInt8Kernel`（`op_kind = "bias_add_int8"`）
- **数学语义**：$\text{Out}[m, n] = \text{clamp}(\text{int16}(X[m, n]) + \text{int16}(\text{Bias}[n]), -128, 127)$，`0 <= m < m_valid, 0 <= n < n_valid`。
- **L1 缓冲区**：`l1_bufs["a"]`（输入 $X$，`m_valid * row_stride` lines）、`l1_bufs["bias"]`（1D INT8 Bias，`row_stride` lines）、`l1_bufs["out"]`（输出 $Y$，`m_valid * row_stride` lines，可与 `a` 同址原地写回或异址）。
- **步骤伪码**：
  1. 若 `not cfg.a_in_l1`：`TMA_LOAD_2D` 搬入 $X$（`rows=m_valid, row_bytes=n_valid, ext_stride=ext_strides_b["a"], l1_stride=row_stride`）。
  2. 若 `not cfg.bias_in_l1`：`TMA_LOAD_2D` 搬入 1D `Bias`（`rows=1, row_bytes=n_valid, ext_stride=n_valid, l1_stride=row_stride`）。
  3. 若发生了任意搬入：`SET_EVENT(TMA_LD, 1<<e_tma2vec)` → `WAIT_EVENT(VEC, 1<<e_tma2vec, consume=1)`。
  4. `CFG_SETI(CSR_VEC_SHAPE, rows=1, vec_len=n_valid, row_stride_lines=row_stride, row_bcast_en=0)`。
  5. 若 `m_valid == 1`：发射单条 `VEC_ADD(dst=out_base, src0=a_base, src1=bias_base, dtype=INT8, src1_scalar=0, sat_en=1)`。
  6. 若 `m_valid > 1`：初始化 2 个 L1 `@AGU`（`s_x, s_y = spec.agu_slots[:2]`，步长均设为 `row_stride`），发射 `LOOP_BEGIN(lvl, cnt=m_valid, end_pc_off=2)` → `VEC_ADD(dst=@AGU_y, src0=@AGU_x, src1=bias_base, dtype=INT8, src1_scalar=0, sat_en=1)` → `LOOP_END(lvl, agu_update_mask=(1<<s_x)|(1<<s_y))`。
  7. 若 `cfg.out_to_ddr`：`SET_EVENT(VEC, 1<<e_vec2st)` → `WAIT_EVENT(TMA_ST, 1<<e_vec2st, consume=1)` → `TMA_STORE_2D` 写回 `m_valid × n_valid` 字节至 DDR。

#### （2）`ReluInt8Kernel`（`op_kind = "relu_int8"`）
- **数学语义**：$\text{Out}[m, n] = \max(X[m, n], \text{int8}(\text{relu\_zp}))$（对称 INT8 时 `relu_zp = 0`）。
- **步骤伪码**：
  1. 若 `not cfg.a_in_l1`：`TMA_LOAD_2D` 搬入 $X$（`rows=m_valid, row_bytes=n_valid`）→ `SET_EVENT(TMA_LD, e_tma2vec)` → `WAIT_EVENT(VEC, e_tma2vec, consume=1)`。
  2. 标量零点槽选择：若 `cfg.relu_zp == 0`，直接复用只读硬连线 `S0 = 0xF000`（零额外指令）；若 `cfg.relu_zp != 0`，发射 `MOVI(dst=0xF004 (S4), imm32=cfg.relu_zp & 0xFFFF_FFFF, is_fp16_low=0)`。
  3. `CFG_SETI(CSR_VEC_SHAPE, rows=m_valid, vec_len=n_valid, row_stride_lines=row_stride, row_bcast_en=0)`。
  4. 单条向量指令：`VEC_MAX(dst=out_base, src0=a_base, src1=sreg_zp, dtype=INT8, src1_scalar=1)`（硬件内部单指令遍历全部 `m_valid` 行，零循环开销）。
  5. 若 `cfg.out_to_ddr`：`SET_EVENT(VEC, e_vec2st)` → `WAIT_EVENT(TMA_ST, e_vec2st, consume=1)` → `TMA_STORE_2D` 写回 DDR。

#### （3）`ResidualAddInt8Kernel`（`op_kind = "residual_add_int8"`）
- **数学语义**：$\text{Out}[m, n] = \text{clamp}(\text{int16}(A[m, n]) + \text{int16}(R[m, n]), -128, 127)$。
- **步骤伪码**：
  1. 若 `not cfg.a_in_l1`：`TMA_LOAD_2D` 搬入 $A$；若 `not cfg.res_in_l1`：`TMA_LOAD_2D` 搬入 $R$（两张量同形状 `m_valid × n_valid`，同 `l1_stride = row_stride`）。
  2. 若发生了任意搬入：`SET_EVENT(TMA_LD, e_tma2vec)` → `WAIT_EVENT(VEC, e_tma2vec, consume=1)`。
  3. `CFG_SETI(CSR_VEC_SHAPE, rows=m_valid, vec_len=n_valid, row_stride_lines=row_stride, row_bcast_en=0)`。
  4. 单条向量指令：`VEC_ADD(dst=out_base, src0=a_base, src1=res_base, dtype=INT8, src1_scalar=0, sat_en=1)`。
  5. 若 `cfg.out_to_ddr`：`SET_EVENT(VEC, e_vec2st)` → `WAIT_EVENT(TMA_ST, e_vec2st, consume=1)` → `TMA_STORE_2D` 写回 DDR。

---

## 四、 边界条件、非对齐尾块与错误码拦截表（Mandatory Item 3）

### 4.1 非对齐 Shape 边界处理规则（`M/N/K` 非 `16/16/8` 整数倍）

| 边界场景 | 示例 Shape | 硬件与模板联合保障机制 | 踩脏/越界防线 |
| :--- | :--- | :--- | :--- |
| **`M` 非 16 对齐** | `M = 1, 7, 13, 17, 31` | `m_tile = align_up(m_valid, 16)`，`M_tiles = m_tile // 16`；`TMA_LOAD_2D(A/Res)` 与 `TMA_STORE_2D(Out)` 严格传 `rows = m_valid` | `TMA_STORE_2D` 仅写 `m_valid` 行，DDR 中第 `m_valid` 行之后零写入 |
| **`N` 非 16 对齐** | `N = 1, 5, 13, 19, 33` | `n_tile = align_up(n_valid, 16)`，`N_tiles = n_tile // 16`；权重 `B` 与 `Bias` 在 `3.2b` 离线按 `N_pad = N_tiles*16` 补 `0`；`TMA_STORE_2D` 严格传 `row_bytes = n_valid` | `PPU_STORE` 写 L1 按 `N_tiles*16` 对齐，`TMA_STORE_2D` 按 `n_valid` 字节精确截断，绝不踩脏相邻通道 |
| **`K` 非 8 对齐** | `K = 1, 3, 7, 13, 67` | `k_tile = align_up(k_chunk, 8)`；末块 `k_last_valid < k_tile` 自动剥离稳态循环并传 `row_bytes = k_last_valid` + `zero_pad_en = 1, pad_val = act_zp`；同时权重 `B` 离线在 `k >= K` 位置填 `0`，双重保证零污染 | 既不越界读 DDR `A`，又保证填充列乘权重贡献严格为 `0` |
| **极值 INT8 饱和** | `A=-128, B=-128`, `Bias=±2^30`, `Res=±127` | `ACC` 32-bit + `PPU` 64-bit 中间加 Bias 与缩放，终态饱和到 `[-128, 127]`；独立 `VEC_ADD` 强制 `sat_en=1` | 杜绝 INT8/INT32 静默回绕 |
| **`k_chunks = 1, 2, 3, 4`** | 单块 / 双块 / 最小稳态 / 含 K 尾块 | `k_chunks=3, has_k_tail=True` 时 `steady_cnt=0` 自动跳过 `LOOP_BEGIN/END`，直接衔接 `tail` 步与 `Epilogue`，不产生 `LOOP(cnt=0)` 冗余指令 | 全部 4 种分支经单测断言 `EVT[0..15] == 0` |

### 4.2 `validate(spec)` 静态拒绝错误码表

| 错误码 | 触发条件 | 涉及字段 |
| :--- | :--- | :--- |
| `E_KRN_UNSUPPORTED_OP` | `spec.op_kind` 不在 `{"gemm_int8", "bias_add_int8", "relu_int8", "residual_add_int8"}` | `spec.op_kind` |
| `E_KRN_DTYPE_UNSUPPORTED` | Iter-1 P1 下 `act_dtype / wgt_dtype / out_dtype != "INT8"` | `spec.*_dtype` |
| `E_KRN_SHAPE_INVALID` | `m_tile/n_tile/k_tile/k_chunks <= 0`，或 `m_valid > m_tile` / `n_valid > n_tile` / `k_last_valid > k_tile` / `<= 0`，或 `a_in_l1=True` 时 `k_chunks != 1` | `m_tile, n_tile, k_tile, extra` |
| `E_KRN_ACC_OOB` | `acc_bank_id not in (0, 1)` 或 `ceil(m_tile/16) * ceil(n_tile/16) * 1024 > 16384` | `acc_bank_id, m_tile, n_tile` |
| `E_KRN_L1_OOB_OR_OVERLAP` | 冻结 `TileSpec.validate(l1_max_lines)` 失败（L1 超容量、Ping/Pong 区间重叠、`pp_xor` 非 2 的幂或进位串扰） | `l1_bufs, sku_l1_kb` |
| `E_KRN_L1_SIZE_SHORT` | 某 `L1Slice.line_count` 小于该张量规范布局所需最小行数（如 `a.line_count < M_tiles*16*a_l1_stride` 或 `b.line_count < K_tiles*N_tiles*4`） | `l1_bufs` |
| `E_KRN_PP_REQUIRED` | `gemm_int8` 且 `k_chunks >= 2` 时 `b.pp_xor == 0` 或（`not a_in_l1` 且 `a.pp_xor == 0`） | `l1_bufs["a"], l1_bufs["b"]` |
| `E_KRN_EXT_BASE_INVALID` | 缺失必需 `ext_base_ids` 或槽号不在 `0..7` | `ext_base_ids` |
| `E_KRN_EVENT_INVALID` | 缺失必需事件槽、槽号不在 `0..15` 或槽号重复（别名竞争） | `extra["events"]` |
| `E_KRN_AGU_INVALID` | 槽位数量不足（`gemm_int8` `k_chunks>=3` 需 ≥6 槽；`bias_add_int8` `m_valid>1` 需 ≥2 槽）、槽号不在 `0..7` 或重复 | `spec.agu_slots` |
| `E_KRN_CSR_RANGE_ERR` | `quant_slot / postop_slot not in 0..3`、`shift_amt not in 0..47`、`scale_is_fp16 != 0`、`postop_cfg.res_add_en != int(spec.res_add_en)`、`clamp_min > clamp_max` | `quant_slot, postop_slot, extra` |
| `E_KRN_BUF_MISSING` | `bias_en=True` 缺 `l1_bufs["bias"]`、`res_add_en=True` 缺 `l1_bufs["res"]`、`gran==1` 缺 `l1_bufs["scale"]`/`"zp"` | `l1_bufs` |

---

## 五、 上下游 SSOT 字段映射契约（Mandatory Item 4）

### 5.1 CSR 位域打包映射表（精确至单 Bit，严格对齐 `npu_isa_v1.md` §3.4）

| `CsrId` (`npu_isa_v1.py`) | 编号 | 48-bit 精确打包公式（所有未列高位强制为 `0`） |
| :--- | :---: | :--- |
| `CSR_QUANT_0..3` | `0x08..0x0B` | `((scale_is_fp16 & 1) << 42) \| ((gran & 0x3) << 40) \| ((shift_amt & 0xFF) << 32) \| ((scale_or_l1 & 0xFFFF) << 16) \| (zp_or_l1 & 0xFFFF)` |
| `CSR_POSTOP_0..3` | `0x0C..0x0F` | `((res_add_en & 1) << 37) \| ((round_mode & 0x3) << 35) \| ((act_type & 0x7) << 32) \| ((clamp_max & 0xFFFF) << 16) \| (clamp_min & 0xFFFF)` |
| `CSR_TMA_LD_STRIDE` | `0x18` | `((ext_stride_B & 0xFFFF_FFFF) << 16) \| (l1_stride_lines & 0xFFFF)` |
| `CSR_TMA_LD_SHAPE` | `0x19` | `((rows & 0xFFFF) << 32) \| ((row_bytes & 0xFFFF) << 16) \| (pad_val & 0xFFFF)` |
| `CSR_TMA_LD_ATTR` | `0x1A` | `((sparse_24_en & 1) << 4) \| (ld_dtype & 0xF)` |
| `CSR_TMA_ST_STRIDE` | `0x20` | `((ext_stride_B & 0xFFFF_FFFF) << 16) \| (l1_stride_lines & 0xFFFF)` |
| `CSR_TMA_ST_SHAPE` | `0x21` | `((rows & 0xFFFF) << 32) \| ((row_bytes & 0xFFFF) << 16) \| (pad_val & 0xFFFF)` |
| `CSR_TMA_ST_ATTR` | `0x22` | `(st_dtype & 0xF)` |
| `CSR_MXU_SHAPE` | `0x28` | `((sparse & 1) << 47) \| ((gemv_fold & 1) << 46) \| ((wgt_dtype & 0xF) << 42) \| ((M_tiles & 0x3FFF) << 28) \| ((N_tiles & 0x3FFF) << 14) \| (K_tiles & 0x3FFF)` |
| `CSR_PPU_ATTR` | `0x29` | `((res_l1_addr & 0xFFFF) << 32) \| ((dst_stride & 0xFFFF) << 16) \| ((res_dtype & 0xF) << 12) \| ((postop_id & 0x3) << 2) \| (quant_id & 0x3)` |
| `CSR_VEC_SHAPE` | `0x30` | `((row_bcast_en & 1) << 47) \| ((rows & 0x7FFF) << 32) \| ((vec_len & 0xFFFF) << 16) \| (row_stride_lines & 0xFFFF)` |

### 5.2 指令操作数与标志位映射表（`KernelOp` → `3.2c` `codegen.py`）

| 指令助记符 | `flags` 字典键（对应 6-bit `FLAGS`） | `dst` / `src0` / `src1` 精确语义 |
| :--- | :--- | :--- |
| `SET_EVENT` | `{"src_pipe_id": 0..4}` | `dst = event_mask`, `src0 = 0`, `src1 = 0` |
| `WAIT_EVENT` | `{"dst_pipe_id": 0..4\|7, "consume_en": 0\|1}` | `dst = event_mask`, `src0 = 0`, `src1 = 0` |
| `LOOP_BEGIN` | `{"lvl": 0..3, "dyn_sreg_cnt": 0}` | `dst = loop_cnt`, `src0 = end_pc_off (= body_len + 1)`, `src1 = 0` |
| `LOOP_END` | `{"lvl": 0..3}` | `dst = agu_update_mask[7:0]`, `src0 = 0`, `src1 = 0` |
| `AGU_INIT` | `{"slot": 0..7, "mode": 0(EXT)\|1(L1), "reset_on_exit": 0\|1}` | `EXT`: `dst=init[31:16], src0=init[15:0], src1=0`; `L1`: `dst=pp_xor, src0=init_l1, src1=(reset_lvl<<4)\|pp_lvl_mask` |
| `AGU_STEP` | `{"slot": 0..7, "lvl": 0..3}` | `dst = step32[31:16]`, `src0 = step32[15:0]`, `src1 = 0` |
| `CFG_SETI` | `{"csr_id": 0x08..0x30}` | 48-bit `imm48` 载荷（`csr_id` 写入 `FLAGS[5:0]`） |
| `MOVI` | `{"is_fp16_low": 0}` | `dst = 0xF004..0xF0FF (S4..S255)`, `src0 = imm32[31:16]`, `src1 = imm32[15:0]` |
| `TMA_LOAD_2D` | `{"base_id": 0..7, "use_agu_ext": 0\|1, "bcast_en": 0, "zero_pad_en": 0\|1}` | `dst = l1_dst/@AGU`; `use_agu_ext=0`: `src0=off[31:16], src1=off[15:0]`; `use_agu_ext=1`: `src0=@AGU_ext, src1=0` |
| `TMA_STORE_2D` | `{"base_id": 0..7, "use_agu_ext": 0\|1, "clip_en": 0}` | `use_agu_ext=0`: `dst=off[31:16], src0=off[15:0]`; `use_agu_ext=1`: `dst=@AGU_ext, src0=0`; `src1 = l1_src/@AGU`（严格对齐 §5.17） |
| `MXU_GEMM` | `{"act_dtype": 0, "acc_en": 0\|1, "wgt_same_as_act": 1}` | `dst = ACC_BANK0(0xC000)\|ACC_BANK1(0xC800)`, `src0 = l1_a/@AGU`, `src1 = l1_b/@AGU` |
| `PPU_STORE` | `{"out_dtype": 0, "bias_en": 0\|1, "acc_is_fp32": 0}` | `dst = l1_out`, `src0 = ACC_BANK0\|1`, `src1 = l1_bias` (`bias_en=0` 时置 `0`) |
| `VEC_ADD` | `{"dtype": 0, "src1_scalar": 0\|1, "sat_en": 1}` | `dst = l1_out/@AGU`, `src0 = l1_a/@AGU`, `src1 = l1_b/sreg` |
| `VEC_MAX` | `{"dtype": 0, "src1_scalar": 1}` | `dst = l1_out`, `src0 = l1_a`, `src1 = S0(0xF000)/S4(0xF004)` |

### 5.3 `EXT_BASE_0..7` 绑定约定（对齐 `#15`）
- `EXT_BASE_0`：`.npub` `wgt` 段（分形权重 `B`、INT32 `Bias`、Per-Channel `uint16 Scale` / `int16 ZP`）
- `EXT_BASE_1`：DDR 激活复用池（中间层 `H` 与非驻留 L1 的残差源）
- `EXT_BASE_4`：用户零拷贝输入 `X`（行主序 `[M, D_in]` INT8，`ext_stride_B = D_in`）
- `EXT_BASE_5`：用户零拷贝输出 `Y`（行主序 `[M, D_out]` INT8，`ext_stride_B = D_out`）

---

## 六、 单元测试与负面注入测试矩阵（Mandatory Item 5）

Stage 2 实现后，全部算子单测位于独立单元测试套件中（由纯 Python 3.14 stdlib `unittest` 驱动，并与 `3.2c` 静态校验器 + `4.1` `PV Model` 闭环对拍）：

| 用例编号 | 测项分类 | 输入配置与边界条件 | 预期行为与通过标准 |
| :--- | :--- | :--- | :--- |
| **`UT-KRN-01`** | `gemm_int8` 三分支事件守恒 | `k_chunks ∈ {1, 2, 3, 4, 8}`, `M=16, N=16, K_t=64`, 纯 GEMM（无 Bias/Act/Res） | `emit()` 产出合法 `KernelOp`；`3.2c` 抽象状态机验证 `EVT[0..15]==0`、最大在途令牌 `<= 2`、`rsvd(0)==0` |
| **`UT-KRN-02`** | `gemm_int8` 全融合组合 | `(bias_en ∈ {F,T}) × (act ∈ {NONE, RELU, CLAMP}) × (res_add_en ∈ {F,T}) × (gran ∈ {PerTensor, PerChannel}) × (round ∈ {RNE, RTZ})` | 生成 CSR 位域与 §5.1 逐比特一致；与独立 INT64 Python 参考公式 0 ULP |
| **`UT-KRN-03`** | `gemm_int8` 非对齐尾块 | `(M, N, K) ∈ {(1,1,1), (7,13,5), (13,25,67), (17,33,131)}`（覆盖 `k_chunks=1/2/3/4` 且 `has_k_tail=True`） | `TMA_LOAD_2D` / `TMA_STORE_2D` 行数与行字节严格截断为 `m_valid/n_valid/k_last_valid`；无 DDR 越界读/写 |
| **`UT-KRN-04`** | `gemm_int8` L1 级联模式 | `a_in_l1=True, out_to_ddr=False`（Layer1→Layer2 L1 常驻） | 跳过 `TMA_LOAD_2D(A)` 与 `TMA_STORE_2D(Out)`，仍保持 `EVT==0` |
| **`UT-KRN-05`** | `bias_add_int8` 单行与多行 | `M=1, N=16`（无循环直通）；`M=13, N=25`（`LOOP` + 2 `@AGU` 步进、固定 `SRC1=bias`） | `M=1` 不发 `LOOP_BEGIN/END`；`M=13` 精确循环 13 次且饱和值 `[-128, 127]` 0 ULP |
| **`UT-KRN-06`** | `relu_int8` 对称与非对称 | `relu_zp=0`（复用 `S0=0xF000`，不发 `MOVI`）；`relu_zp=-12`（发 `MOVI(S4, -12)`） | `VEC_MAX(src1_scalar=1)` 正确；`M=13, N=33` 非对齐 0 ULP |
| **`UT-KRN-07`** | `residual_add_int8` 饱和与极值 | `A=100, R=50 -> 127`; `A=-100, R=-50 -> -128`; `M=7, N=19` | `VEC_ADD(sat_en=1)` 0 ULP，无回绕 |
| **`UT-KRN-NEG-01`** | 负面注入：`ACC` 容量超限 | `m_tile=64, n_tile=128`（需 32 KB > 16 KB/Bank） | `validate()` 精准抛出 `KernelValidationError("E_KRN_ACC_OOB")` |
| **`UT-KRN-NEG-02`** | 负面注入：`pp_xor` 进位串扰与 L1 重叠 | `L1Slice(0x0040, 64, pp_xor=0x0040)` 或 `A` 与 `B` Pong 区间相交 | 精准抛出 `KernelValidationError("E_KRN_L1_OOB_OR_OVERLAP")` |
| **`UT-KRN-NEG-03`** | 负面注入：事件槽重复 / 越界 | `events={"tma_to_mxu": 0, "mxu_to_ppu": 0}` 或 `slot=16` | 精准抛出 `KernelValidationError("E_KRN_EVENT_INVALID")` |
| **`UT-KRN-NEG-04`** | 负面注入：`AGU` 槽不足或冲突 | `k_chunks=4` 仅给 4 个 `agu_slots` 或含重复槽 `(0, 1, 2, 2, 4, 5)` | 精准抛出 `KernelValidationError("E_KRN_AGU_INVALID")` |
| **`UT-KRN-NEG-05`** | 负面注入：`res_add_en` 与 `postop_cfg` 失配 | `TileSpec.res_add_en=True` 但 `postop_cfg.res_add_en=0` | 精准抛出 `KernelValidationError("E_KRN_CSR_RANGE_ERR")` |
| **`UT-KRN-NEG-06`** | 负面注入：Per-Channel 缺失 `zp` 缓冲区 | `quant_cfg.gran=1` 且 `l1_bufs` 未提供 `"zp"` | 精准抛出 `KernelValidationError("E_KRN_BUF_MISSING")` |
