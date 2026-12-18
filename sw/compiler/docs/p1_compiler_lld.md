# `3.2 编译器三段（3.2a / 3.2b / 3.2c）` Iter-1（P1）编码级详细设计文档（LLD）

Status: **Iter-1 Stage 1 — Coding-Before-LLD（待 `5.1` 独立红队审查与 PM 签核）**  
Owners: **`3.2a` 前端与量化 + `3.2b` 调度与 L1 规划 + `3.2c` 代码生成与打包（`sw/compiler/`，不含冻结 `sw/compiler/ir/`）**  
Upstream SSOTs: `arch/configs/npu_isa_v1.jsonc` (`ISA=8c353a80f6c3`), `arch/configs/npu_sku_params.jsonc` (`SKU=8fd5f61f0c09`), `arch/specs/npu_isa_v1.md`, `sw/compiler/ir/{graph_ir,schedule_ir,machine_ir,npub_format,npu_isa_v1,npu_sku_params}.py`, `sw/kernels/docs/p1_kernels_lld.md`, `docs/software_design_master.md`（第二章）  
Cross-Team Lock Reference: Swarm Board `#14`（`chip-rtl` MAS 布局与时序）& `#15`（PM Iter-1 跨团队契约锁定裁决）

---

## 一、 总体流水线、单向依赖边界与方案对比留痕（Why before How）

### 1.1 Iter-1 端到端编译管线与模块边界

Iter-1 目标：将真实标准二进制 **`.onnx`（2-Layer INT8 MLP + Bias + ReLU + Residual，含任意非对齐 Shape 与单算子图）** 经由全静态确定性编译链，输出 100% 通过静态死锁/越界门禁、可在 `PVBackend` / Verilator `SimBackend` (`PHYS_K0=8` 与 `PHYS_K0=2`) / KV260 `LinuxUioBackend` 上逐比特通用的 **`.npub`** 可执行二进制容器。

```mermaid
flowchart LR
    ONNX["Real .onnx Binary (Protobuf)"] --> FE["3.2a Frontend (onnx_proto / onnx_importer / partitioner)"]
    FE --> MID["3.2a Midend (graph_fusion / quantizer)"]
    MID --> GIR["Frozen GraphIR (sw/compiler/ir/graph_ir.py)"]
    GIR --> SCH["3.2b Scheduler (cost_model / tiler / weight_packer / l1_allocator / loop_agu_lower)"]
    SCH --> SIR["Frozen ScheduleIR + TileSpec (sw/compiler/ir/schedule_ir.py)"]
    SIR --> KRN["3.1 Micro-Kernel Templates (sw/kernels/)"]
    KRN --> CG["3.2c Backend (csr_optimizer / pipe_scheduler+Gate / codegen)"]
    CG --> NPUB["Frozen .npub Container (sw/compiler/ir/npub_format.py)"]
```

**严守四条红线**：
1. **单向依赖红线**：`frontend → midend → backend(3.2b) → kernels(3.1) → backend(3.2c)`，全部模块仅只读消费 `sw/compiler/ir/*` 与 `arch/configs/*.jsonc`；**严禁修改 `sw/compiler/ir/*`**。
2. **零外部 pip 依赖（纯 Python 3.14 stdlib）**：运行环境仅有 Python 3.14.6 标准库（无 `onnx`/`numpy`/`torch`/`pytest`），全链 100% 纯 Python stdlib 实现且零伪造 JSON 捷径。
3. **100% 确定性编译**：同一 `.onnx` + 校准集 + SKU 参数必须逐字节产出完全相同的 `.npub`（含相同指令流、权重包与 CRC32）。
4. **严格执行 `#15` 锁定契约**：Iter-1 仅发射 19 条 P1 合法指令、`req_cap_mask = 0x1`（INT8）、冻结 `npub_format.py`（128B Header + IEEE 802.3 `zlib.crc32`）、锁定 `PPU_STORE` 阶段顺序（`Bias → Requant(+zp) → Act/Clamp → ResAdd → INT8 Sat`）与块分区 L1 Bank Group（`BG = line_addr[12:11]`）。

---

### 1.2 方案对比与选型留痕（为什么选 A 而不是 B）

#### 决策 C-1：真实 `.onnx` 文件解析与测试夹具生成方案（零外部依赖环境下）
| 维度 | **方案 A（采纳）：自研纯 Python Protobuf Wire-Format 编解码器（`onnx_proto.py`，~260 LOC）直接解析/生成标准 `.onnx` 二进制文件** | **方案 B（淘汰）：改用自定义 JSON 描述文件绕过 `.onnx`** | **方案 C（淘汰）：要求用户手动 `pip install onnx protobuf numpy`** |
| :--- | :--- | :--- | :--- |
| **真实链路合规性** | **100% 真 `.onnx`**：严格遵循 Google Protobuf 线格式规范（Varint / Fixed32 / Fixed64 / Length-Delimited）与官方 `onnx.proto3` 字段编号，可直接读取 PyTorch/TensorFlow 导出的标准 `.onnx`，其生成的 `.onnx` 亦可被标准 ONNX Runtime / Netron 直接打开 | **违反铁律**：属于绕过真实链路的假捷径，无法验证真实 Protobuf Tensor `raw_data`/`float_data`/`int32_data` 解析 | 违反当前 Mac 沙盒离线 stdlib-only 运行约束，导致本地 CI/回归无法开箱即跑 |
| **工程维护成本** | 仅需支持 ONNX 推理所需的 8 个核心 Message（`ModelProto`, `GraphProto`, `NodeProto`, `TensorProto`, `AttributeProto`, `ValueInfoProto`, `TypeProto`, `TensorShapeProto`），代码极小、零二进制兼容风险、100% 人类可读 | 短期省几十行，但后续接 YOLOv8s/Qwen2.5 真实 ONNX 必须推倒重写 | 环境脆弱（Python 3.14 尚缺部分 C 扩展预编译 wheel） |
| **结论** | **选方案 A**：真 `.onnx` 零妥协 + 零外部依赖 + 极简可审计。 | 淘汰。 | 淘汰。 |

#### 决策 C-2：融合顺序与 Post-Residual ReLU 处理策略（对齐 `#15` PPU Option A）
| 维度 | **方案 A（采纳）：严格按硬件 `Act → ResAdd` 顺序融合；若 ONNX 为 `ReLU(Linear2 + Bias2 + Res)`，将 `Linear2+Bias2+Res` 融合为 `PPU_STORE(act=NONE, res=1)` 并保留独立 `Relu` 节点走 `relu_int8 (VEC_MAX)`** | **方案 B（淘汰）：强行将 Post-Residual `ReLU` 塞进 `PPU_STORE(act=RELU, res=1)`** |
| :--- | :--- | :--- |
| **数值正确性** | **0 ULP 等价**：严格区分 `ReLU(Lin2+b2) + Res`（可单 `PPU_STORE` 融合）与 `ReLU(Lin2+b2 + Res)`（`PPU_STORE(res=1)` + `VEC_MAX`） | **严重数学错**：硬件执行 `ReLU(Lin2+b2) + Res`，当 `Res < 0` 或 `Lin2+b2 < 0 < Lin2+b2+Res` 时结果完全错误 |
| **测试覆盖** | 自然覆盖 `PPU_STORE` 融合与 `VEC_MAX` 独立微核双通路，且两层间若留驻 L1 零 DDR 往返 | 掩盖数值 bug |
| **结论** | **选方案 A**。 | 淘汰。 |

#### 决策 C-3：INT8 量化定标策略与非零 `act_zp` 处理
| 维度 | **方案 A（采纳）：权重对称量化（`w_zp=0`, `[-127, 127]`，支持 Per-Tensor 与 Per-Channel 沿 `N`）；激活默认对称（`a_zp=0`）并原生支持非对称 `a_zp`（离线折叠进 INT32 Bias：`b_eff[n] = b_q[n] - a_zp * sum_k(w_q[k, n])`）** | **方案 B（淘汰）：权重与激活双非对称量化** | **方案 C（淘汰）：仅支持 Per-Tensor 静态硬编码 Scale** |
| :--- | :--- | :--- | :--- |
| **硬件适配度** | **100% 匹配 `MXU_GEMM` 硬件**：`MXU_GEMM` 为纯 `int8 × int8 → int32` 无硬件 ZP 减法；权重 `w_zp=0` 令交叉项 `-w_zp * sum(a_q)` 恒为 0，仅剩常数项 `-a_zp * sum_k(w_q)` 可 100% 离线折叠入 Bias，**零运行时开销** | 需运行时动态求激活行和 `sum_k(a_q)` 再乘 `w_zp`，引入大量 `VEC_REDUCE` 额外开销 | 通道间方差大的 MLP/CNN 权重掉点严重，无法支持 Per-Channel 校准验收 |
| **结论** | **选方案 A**：兼顾精度与硬件零额外算力损耗。 | 淘汰。 | 淘汰。 |

#### 决策 C-4：Tiling 求解与 L1 Arena 分配策略
| 维度 | **方案 A（采纳）：确定性 5 管道 Roofline 解析代价模型枚举 + 块分区 Bank-Group Arena（`BG0=A, BG1=B, BG2=Out, BG3=Res/Bias/Scale/ZP`）** | **方案 B（淘汰）：随机/进化搜索 Tiler + 线性 First-Fit 忽略 Bank Group** |
| :--- | :--- | :--- |
| **确定性与速度** | 毫秒级（`< 2 ms`）穷举合法 `(M_t, N_t, K_t)` 候选集，**100% 确定性**；按块分区 `BG = line_addr[12:11]` 物理隔离并发读写端口，理论 L1 Bank 冲突率 **0%** | 随机搜索违反确定性铁律；线性 First-Fit 易把 `A` 和 `B` 塞进同一 64 KB Bank Group，导致 `MXU` 每拍 128B+128B 同组冲突停顿 50% |
| **`pp_xor` 安全** | 单 BG 64 KB（2048 Lines）内按 `align = 2 * next_pow2(size_lines)` 分配，保证 Ping/Pong 同驻目标 BG 且绝无进位串扰 | 易跨 BG 或触碰 `pp_xor` 对齐失败 |
| **结论** | **选方案 A**。 | 淘汰。 |

#### 决策 C-5：Pass 5 静态事件/死锁校验门禁设计
| 维度 | **方案 A（采纳）：双层校验——先静态流敏感 5-Pipe FIFO 抽象解释器（精确模拟循环展开、每拍 `in_flight <= 15`、环路死锁检测、`HALT` 归零、L1/ACC/AGU 越界）+ 复用冻结 `EventSlotBudget`** | **方案 B（淘汰）：仅做静态线性扫描统计全局 `#SET == #WAIT`** |
| :--- | :--- | :--- |
| **死锁漏检风险** | **零漏检**：能精准拦截“先 `WAIT` 后 `SET`”、“双管道交叉等待死锁（Pipe A 等 Pipe B，Pipe B 等 Pipe A）”、“循环体内 `in_flight` 超过 15 触发 `EVENT_OVF`”、“`@AGU` 步进末轮 L1 越界” | **严重漏检**：交叉死锁与“先 `WAIT` 后 `SET`”全局总数相等但芯片实跑必挂死！ |
| **结论** | **选方案 A**。 | 淘汰。 |

---

## 二、 目录规划、精确 I/O 数据结构与函数签名（Mandatory Item 1）

### 2.1 目录结构（严禁改动 `sw/compiler/ir/*`）

```text
sw/compiler/
├── docs/
│   └── p1_compiler_lld.md          # 本详设文档
├── isa_spec.py                     # [3.2c] JSONC 动态真源加载器（npu_isa_v1.jsonc + npu_sku_params.jsonc + 位域/rsvd_zero_mask）
├── cli.py                          # [3.2c] CLI 入口：python3 -m sw.compiler.cli compile model.onnx --sku GEN1_4T -o out.npub
├── ir/                             # [FROZEN G1 SSOT — 绝对只读，严禁修改]
├── frontend/                       # [3.2a]
│   ├── __init__.py
│   ├── onnx_proto.py               # 纯 Python Protobuf 线格式编解码器 + ONNX Schema (Model/Graph/Node/Tensor/Attr)
│   ├── onnx_importer.py            # .onnx 导入、Shape Inference、常量折叠、算子规范化 -> GraphIR + WeightStore
│   └── partitioner.py              # CapabilityTable 校验 + Union-Find 无环最大 NPU 子图切分
├── midend/                         # [3.2a]
│   ├── __init__.py
│   ├── graph_fusion.py             # Gemm/MatMul+Add->Linear，Linear+Bias+Act+Res 融合（严格遵守 Act->ResAdd）
│   ├── quantizer.py                # 静态 INT8 校准（Per-Tensor/Per-Channel）、残差 Scale 统一、(scale_u16, shift_u8) 求解
│   └── graph_interpreter.py        # 纯 Python FP64 / Bit-Exact INT8 GraphIR 解释器（用于校准激活收集与融合等价性校验）
└── backend/
    ├── __init__.py
    ├── cost_model.py               # [3.2b] 5 管道 Roofline 解析周期模型（对齐 #14 精确公式）
    ├── tiler.py                    # [3.2b] (M_t, N_t, K_t) 求解、M/N 外块拆分与 L1 Cascading 判定
    ├── weight_packer.py            # [3.2b] 分形权重 (N_mac,K_mac,K_t/8,N_t/16,8,16) + Bias + Per-Ch Scale/ZP 打包 -> wgt_bytes
    ├── l1_allocator.py             # [3.2b] 256KB L1 块分区 Bank-Group Arena + pp_xor 分配 + DDR EXT_BASE_1 Arena 分配
    ├── loop_agu_lower.py           # [3.2b] Tile 展开、@AGU0..7 / HW Loop 分配 -> 冻结 ScheduleIR
    ├── csr_optimizer.py            # [3.2c] 两遍 Shadow CSR LICM + 循环入口 Kill-Set 差分消除 + G0 禁写校验
    ├── pipe_scheduler.py           # [3.2c] 跨 Tile 事件连接 + 5-Pipe 抽象状态机静态死锁/溢出/L1-OOB/Loop 门禁
    └── codegen.py                  # [3.2c] SSOT 64-bit 编码/反汇编、rsvd(0) 零校验、CAP_MASK 推导、pack_npub()
```

### 2.2 核心 I/O 数据结构与函数签名

#### （1）通用异常与权重数据载体（跨 `3.2a → 3.2b → 3.2c` 传递）
注意：冻结的 `GraphIR.tensors[name]`（`TensorDesc`）只保存元信息（`shape, dtype, layout, is_const, quant`），不存二进制张量数值。因此编译管线在内存中并行携带强类型 `CompileContext` / `TensorDataStore`（纯 Python `Dict[str, List[float] | List[int] | bytes]`），不修改 `GraphIR` 定义：

```python
class CompilerError(ValueError):
    def __init__(self, code: str, stage: str, message: str) -> None:
        self.code = code        # 如 E_FE_PROTO_CORRUPT, E_SCH_L1_OOM, E_CG_EVT_DEADLOCK
        self.stage = stage      # "frontend" | "midend" | "scheduler" | "codegen"
        super().__init__(f"[{code}@{stage}] {message}")

@dataclass
class TensorDataStore:
    """保存常量的精确数值（FP32/FP64 原始浮点权重、量化后 INT8 权重、INT32 偏置、Per-Ch uint16 scale / int16 zp）。"""
    float_tensors: Dict[str, List[float]] = field(default_factory=dict)
    int_tensors: Dict[str, List[int]] = field(default_factory=dict)
    raw_bytes: Dict[str, bytes] = field(default_factory=dict)
```

#### （2）`3.2a` 前端与量化签名
```python
# sw/compiler/frontend/onnx_proto.py
def decode_onnx_bytes(blob: bytes) -> OnnxModel: ...
def decode_onnx_file(path: str) -> OnnxModel: ...
def encode_onnx_model(model: OnnxModel) -> bytes: ...  # 用于生成标准合法 .onnx 二进制测试夹具
def build_mlp_2layer_onnx(
    m: int, d_in: int, d_hid: int, d_out: int,
    w1: List[float], b1: List[float], w2: List[float], b2: List[float],
    *, residual: bool = True, post_res_relu: bool = False, trans_b: bool = True,
) -> bytes: ...

# sw/compiler/frontend/onnx_importer.py
def import_onnx(onnx_bytes_or_path: Union[bytes, str], model_name: Optional[str] = None) -> Tuple[GraphIR, TensorDataStore]: ...

# sw/compiler/frontend/partitioner.py
class CapabilityTable:
    def __init__(self, isa_spec: IsaSpec, sku_name: str = "GEN1_4T") -> None: ...
    def is_supported(self, node: OpNode, tensors: Dict[str, TensorDesc]) -> bool: ...
def partition_graph_acyclic(graph: GraphIR, cap_table: CapabilityTable) -> GraphIR: ...

# sw/compiler/midend/graph_fusion.py
def fuse_graph(graph: GraphIR, data: TensorDataStore) -> Tuple[GraphIR, TensorDataStore]: ...

# sw/compiler/midend/quantizer.py
@dataclass(frozen=True)
class QuantConfig:
    weight_granularity: str = "per_channel"   # "per_tensor" | "per_channel"
    act_symmetric: bool = True                # True: a_zp=0; False: asymmetric + bias folding
    round_mode: str = "RNE"                   # "RNE" | "RTZ"
    calib_percentile: float = 1.0             # 1.0 = MinMax; <1.0 = percentile clipping

def quantize_graph(
    graph: GraphIR,
    data: TensorDataStore,
    calib_inputs: List[Dict[str, List[float]]],
    cfg: QuantConfig = QuantConfig(),
) -> Tuple[GraphIR, TensorDataStore]: ...

def derive_fixed_point_scale(real_multiplier: float, max_shift: int = 47) -> Tuple[int, int]:
    """返回 (scale_u16, shift_u8)，满足 scale_u16 / 2^shift_u8 ≈ real_multiplier。"""
    ...
```

#### （3）`3.2b` 调度与 L1 规划签名
```python
# sw/compiler/backend/cost_model.py
@dataclass(frozen=True)
class TileCost:
    t_tma_ld: int
    t_mxu: int
    t_ppu: int
    t_tma_st: int
    total_cycles: int
    l1_peak_lines: int
    est_mfu: float

def estimate_gemm_tile_cost(
    m_total: int, n_total: int, k_total: int,
    m_t: int, n_t: int, k_t: int, sku: Dict[str, Any],
    bias_en: bool = False, res_add_en: bool = False,
) -> TileCost: ...

# sw/compiler/backend/tiler.py
@dataclass(frozen=True)
class TilePlan:
    node_name: str
    op_kind: str
    m_total: int; n_total: int; k_total: int
    m_tile: int; n_tile: int; k_tile: int
    m_chunks: int; n_chunks: int; k_chunks: int
    cascade_in_l1: bool = False
    cascade_out_l1: bool = False

def plan_tiling(subgraph: Subgraph, tensors: Dict[str, TensorDesc], sku: Dict[str, Any]) -> List[TilePlan]: ...

# sw/compiler/backend/weight_packer.py
@dataclass(frozen=True)
class PackedWeightLayout:
    wgt_bytes: bytes                               # 64B 对齐，放入 .npub wgt 段 (EXT_BASE_0)
    const_bytes: bytes                             # 64B 对齐，放入 .npub const 段 (EXT_BASE_6)
    offsets: Dict[str, int]                        # tensor_name -> EXT_BASE_0 内字节偏移
    k_step_bytes: Dict[str, int]                   # weight_name -> 单个 (K_t, N_t) 分形块字节数
    n_macro_step_bytes: Dict[str, int]             # weight_name -> 单个 N_macro 完整 K 维字节数

def pack_weights_for_subgraph(
    subgraph: Subgraph, plans: List[TilePlan], tensors: Dict[str, TensorDesc], data: TensorDataStore,
) -> PackedWeightLayout: ...

# sw/compiler/backend/l1_allocator.py
class L1ArenaAllocator:
    def __init__(self, l1_kb: int = 256, num_bank_groups: int = 4) -> None: ...
    def alloc_slice(self, line_count: int, preferred_bg: int, is_ping_pong: bool = False) -> L1Slice: ...
    def pin_slice(self, tensor_name: str, sl: L1Slice) -> None: ...
    def unpin_slice(self, tensor_name: str) -> None: ...
    def reset_unpinned(self) -> None: ...  # 仅释放非 pinned 临时缓冲，保护跨层活级联张量
    def reset(self) -> None: ...

def allocate_ddr_arena(
    subgraph: Subgraph, tensors: Dict[str, TensorDesc], plans: List[TilePlan]
) -> Tuple[List[BufferAlloc], int]:  # (ddr_allocs, arena_size_64b_aligned)
    ...

# sw/compiler/backend/loop_agu_lower.py
def lower_to_schedule_ir(
    subgraph: Subgraph, tensors: Dict[str, TensorDesc], data: TensorDataStore,
    sku_name: str = "GEN1_4T",
) -> Tuple[ScheduleIR, PackedWeightLayout]: ...
```

#### （4）`3.2c` 代码生成、静态门禁与 `.npub` 打包签名
```python
# sw/compiler/isa_spec.py
class IsaSpec:
    @classmethod
    def load_default(cls) -> "IsaSpec": ...        # 动态读取 arch/configs/npu_isa_v1.jsonc & npu_sku_params.jsonc
    def get_insn(self, mnemonic: str) -> InsnDesc: ...
    def is_iter1_p1_allowed(self, mnemonic: str) -> bool: ...
    def csr_is_host_only(self, csr_id: int) -> bool: ...
    def pack_flags(self, mnemonic: str, flags_dict: Dict[str, int]) -> int: ...
    def unpack_flags(self, mnemonic: str, flags_u6: int) -> Dict[str, int]: ...
    def rsvd_zero_mask(self, mnemonic: str) -> int: ...

# sw/compiler/backend/csr_optimizer.py
def optimize_csrs(ops: List[KernelOp], isa: IsaSpec) -> List[KernelOp]: ...

# sw/compiler/backend/pipe_scheduler.py
@dataclass(frozen=True)
class GateReport:
    passed: bool
    total_insns: int
    max_in_flight_events: Dict[int, int]
    final_events: Dict[int, int]
    max_l1_line_used: int
    max_loop_depth: int

def verify_static_gates(
    ops: List[KernelOp], isa: IsaSpec, sku_name: str = "GEN1_4T", iter1_p1_only: bool = True,
) -> GateReport: ...

# sw/compiler/backend/codegen.py
def assemble_ops(ops: List[KernelOp], isa: IsaSpec, subgraph_id: str = "sg0") -> MachineProgram: ...
def disassemble_u64(word: int, isa: IsaSpec) -> KernelOp: ...
def compile_onnx_to_npub(
    onnx_bytes_or_path: Union[bytes, str],
    calib_inputs: List[Dict[str, List[float]]],
    *,
    sku_name: str = "GEN1_4T",
    quant_cfg: QuantConfig = QuantConfig(),
) -> Tuple[bytes, CompileArtifacts]: ...
```

---

## 三、 三大子段核心算法与位精确公式（Mandatory Item 2）

### 3.1 `3.2a` 前端与量化详细算法

#### （1）纯 Python Protobuf Wire-Format 解析器（`onnx_proto.py`）
严格实现 Protobuf 线格式解码（小端序），支持全部 4 种有效 wire type：
- `wt=0 (Varint)`：逐字节读取低 7 位拼接，遇到 `b < 0x80` 结束（最大 10 字节，溢出抛 `E_FE_PROTO_CORRUPT`）；
- `wt=1 (64-bit)`：`struct.unpack("<Q", ...)` / `"<d"`；
- `wt=2 (Length-Delimited)`：先读 Varint 长度 `L`，再切片 `L` 字节（越界抛 `E_FE_PROTO_CORRUPT`）；
- `wt=5 (32-bit)`：`struct.unpack("<I", ...)` / `"<f"`；
- 未知/废弃 wire type（`3, 4, 6, 7`）立即报错拒绝。

锁定官方 `onnx.proto3` 字段编号映射（确保 100% 兼容 PyTorch `torch.onnx.export` 与 ONNX Runtime）：

| Message | 字段名 → `(field_number, wire_type)` |
| :--- | :--- |
| **`ModelProto`** | `ir_version(1,0)`, `producer_name(2,2)`, `opset_import(8,2)`, `graph(7,2)` |
| **`GraphProto`** | `node(1,2 repeated)`, `name(2,2)`, `initializer(5,2 repeated)`, `input(11,2 repeated)`, `output(12,2 repeated)` |
| **`NodeProto`** | `input(1,2 repeated)`, `output(2,2 repeated)`, `name(3,2)`, `op_type(4,2)`, `attribute(5,2 repeated)` |
| **`TensorProto`** | `dims(1,0/2 packed int64)`, `data_type(2,0: 1=FLOAT, 3=INT8, 6=INT32, 7=INT64)`, `float_data(4,5/2 packed)`, `int32_data(5,0/2 packed)`, `int64_data(7,0/2 packed)`, `name(8,2)`, `raw_data(9,2 bytes)` |
| **`AttributeProto`** | `name(1,2)`, `f(2,5 float)`, `i(3,0 int64)`, `s(4,2 bytes)`, `t(5,2 TensorProto)`, `floats(7,5/2)`, `ints(8,0/2)`, `type(20,0)` |
| **`ValueInfoProto`** | `name(1,2)`, `type(2,2 TypeProto)` → `tensor_type(1,2)` → `elem_type(1,0)` + `shape(2,2)` → `dim(1,2 repeated)` → `dim_value(1,0)` |

- **Tensor 数据解析优先级**：若 `raw_data` 非空，按 `data_type` 用 `struct.unpack(f"<{numel}f/b/i/q", raw_data)` 解包；否则读取对应类型字段（`float_data` / `int32_data` / `int64_data`），兼容 packed 与 unpacked 两种 Protobuf 编码。

#### （2）ONNX 规范化与无环切分（`onnx_importer.py` & `partitioner.py`）
1. **算子规范化**：
   - `Gemm(A, B, C, alpha=1.0, beta=1.0, transA=0, transB=0|1)`：
     - 校验 `alpha == 1.0`, `beta == 1.0`, `transA == 0`（否则标为 CPU Fallback 或报不支持）；
     - 若 `transB == 1` 且 `B` 为常量权重 `[N, K]`，离线转置为标准 `[K, N]` 并更新 `TensorDesc` 与 `TensorDataStore`；
     - 规范化为 `Linear(inputs=(A, B_kn, C) or (A, B_kn))`。
   - `MatMul(A, B)`：规范化为 `Linear(inputs=(A, B))`（`B` 须为常量 2D 权重 `[K, N]`）。
   - `Add(X, Y)`：若任一输入为 1D 常量（或 shape `(1, N)`）且另一输入为 2D `(M, N)`，标为 `BiasAdd`；若两输入均为 2D 非常量 `(M, N)`，标为 `ResidualAdd`。
   - `Relu(X)`：规范化为 `Relu`。
   - `Clip(X, min, max)`：常量折叠 `min/max` 为属性 `clamp_min/clamp_max`。
2. **静态 Shape 推导**：沿拓扑序推导每个张量精确静态维度，任何未知动态维度（`dim <= 0`）立即抛出 `E_FE_DYNAMIC_SHAPE`。
3. **Union-Find 无环切分（`partitioner.py`）**：完全按 `docs/software_design_master.md` §2.4.1 算法，计算经 CPU 节点中介的可达矩阵 `reach_via_cpu`，仅当合并两个 NPU 连通分量不会形成 `NPU → CPU → NPU` 环路时合并，最后按拓扑序输出 `GraphIR.subgraphs` 并执行 `graph.validate()` + Kahn 拓扑排序断言无环。

#### （3）图融合算法（`graph_fusion.py`，严格对齐 `#15` PPU Option A）
沿每个 `NPU` 子图的拓扑序单遍贪心模式匹配（所有被吸收中间张量必须满足 `consumer_count == 1` 且非子图输出）：
1. **Pattern F1（`Linear + BiasAdd → Linear(bias)`）**：
   - `Linear(X, W)`（尚无 bias）→ `BiasAdd(out, B)` → 合并为 `Linear(X, W, B)`，attrs `bias_en=True`。
2. **Pattern F2（`Linear + Act → Linear(fused_act)`）**：
   - `Linear(...)`（尚无 `res_add_en` 且 `act_type == "NONE"`）→ `Relu` / `Clip` → 吸收进 `Linear.attrs["act_type"] = "RELU" | "CLAMP"`（含 `clamp_min/clamp_max`）。
3. **Pattern F3（`Linear + ResidualAdd → Linear(fused_res)`）**：
   - `Linear(...)`（尚无 `res_add_en`）→ `ResidualAdd(lin_out, res_tensor)`，且 **`res_tensor` 拓扑序早于 `Linear`（防形成环路）** → 吸收进 `Linear(inputs=(..., res_tensor), attrs={res_add_en=True})`。
4. **安全护栏（Post-Residual ReLU 绝不误融）**：
   - 若 `Linear` 已经置位 `res_add_en=True`，紧随其后的 `Relu` **禁止**被 Pattern F2 吸收（因为锁定硬件 PPU 顺序是 `Act → ResAdd`，不是 `ResAdd → Act`！）。该 `Relu` 保留为独立 `OpNode(op_type="Relu")`，在 `3.2b/3.1` 下沉为 `relu_int8 (VEC_MAX)`，保证 **0 ULP 数值等价**！

#### （4）静态 INT8 量化校准与位精确 `(scale_u16, shift_u8)` 推导（`quantizer.py`）
1. **FP64 校准前向**：用 `graph_interpreter.py` 在 `calib_inputs` 上逐层跑纯 Python `float`（IEEE 754 FP64）前向，记录每个激活张量 `t` 的 `(min_val, max_val)`。
2. **激活量化参数**：
   - 若 `cfg.act_symmetric=True`（默认）：$a_{\max} = \max(|v_{\min}|, |v_{\max}|, 10^{-8})$，$s_a = a_{\max} / 127.0$，$z_a = 0$。
   - 若 `cfg.act_symmetric=False`：$s_a = \max(v_{\max} - v_{\min}, 10^{-8}) / 255.0$，$z_a = \text{clamp}(\text{round}(-v_{\min} / s_a) - 128, -128, 127)$。
3. **残差支路 Scale 统一与强制对称零点（`P1-6a` 关键精度保障）**：
   - 凡某节点的两个输入通过 `ResidualAdd`（含融合 `res_add_en=True`）直接相加，因为硬件 `PPU_STORE` 在 INT8 域直接执行原始整数相加 `r = a + int64(res_i8)`（不减去 `z_C`），若 `z_C != 0` 会导致 `x1_q + x2_q` 重复叠加一次 `z_C`（引入 `s_C * z_C` 系统偏置）！
   - 因此，使用并查集将所有直接/间接参与残差相加的张量归入同一量化等价类 $C$，**无论全局 `cfg.act_symmetric` 为何值，均强制该等价类采用对称零点 $z_C = 0$**，并取全局对称量程：
     $$s_C = \frac{\max_{t \in C}\left(\max(|v_{\min}(t)|, |v_{\max}(t)|, 10^{-8})\right)}{127.0},\quad z_C = 0$$
   - 将等价类 $C$ 内全部张量统一绑定为 $(s_C, 0)$，保证 `quant(Linear2) + X_q` 在 INT8 域严格无缩放失配、无零点双计偏置！
4. **权重对称量化（`w_zp = 0`，`[-127, 127]`）**：
   - `per_tensor`：$s_w = \max(|W|, 10^{-8}) / 127.0$，$W_q[k, n] = \text{clamp}(\text{round\_rne}(W[k, n] / s_w), -127, 127)$。
   - `per_channel`（沿输出通道 $n \in [0..N-1]$）：$s_w[n] = \max_k(|W[k, n]|, 10^{-8}) / 127.0$，$W_q[k, n] = \text{clamp}(\text{round\_rne}(W[k, n] / s_w[n]), -127, 127)$。
5. **INT32 Bias 量化与非零 `a_zp` 离线折叠**：
   $$b_{\text{eff}}[n] = \text{clamp\_i32}\!\left(\text{round\_rne}\!\left(\frac{b_f[n]}{s_a \cdot s_w[n]}\right)\right) - a_{\text{zp}} \cdot \sum_{k=0}^{K-1} W_q[k, n]$$
6. **位精确 `(scale_u16, shift_u8)` 定点求解（`derive_fixed_point_scale`）**：
   - 目标实数缩放倍数：$M_{\text{real}}[n] = \frac{s_a \cdot s_w[n]}{s_y} > 0$。
   - **Per-Tensor（`gran=0`）**：寻找最大整数 $s \in [0, 47]$ 使得 $m = \text{round\_rne}(M_{\text{real}} \cdot 2^s) \le 65535$（优先使 $m \in [32768, 65535]$，相对量化误差 $< 2^{-16} \approx 1.5 \times 10^{-5}$！）；若 $M_{\text{real}} \ge 65535$ 则报错 `E_MID_QUANT_OVERFLOW`。
   - **Per-Channel（`gran=1`，所有通道共享 8-bit `shift_amt`）**：取 $M_{\max} = \max_n M_{\text{real}}[n]$，按 $M_{\max}$ 求公共 $s \in [0, 47]$ 使 $\text{round\_rne}(M_{\max} \cdot 2^s) \le 65535$，随后对每个通道算 $m[n] = \min(65535, \max(0, \text{round\_rne}(M_{\text{real}}[n] \cdot 2^s)))$，并写入 `uint16[N_pad]`（填充通道写 `0`）与 `int16[N_pad]`（填 `out_zp`）。

---

### 3.2 `3.2b` 调度、分形打包与 L1 Arena 详细算法

#### （1）5 管道 Roofline 解析代价模型（`cost_model.py`，100% 对齐 `#14`）
从 `SKUS[sku_name]` 读取 `phys_k0`、`l1_kb`、`axi_data_bits`，对任意候选 `(M_t, N_t, K_t)`（满足 `M_t = 16*mt`, `N_t = 16*nt`, `K_t = 8*kt`）：
- 硬容量约束：
  1. `ACC`: `mt * nt <= 16`（单 Bank `16 KB` 上限）
  2. `L1`：若 `k_chunks >= 2`，需双缓冲 `A` 与 `B`；按块分区 4×64 KB 校验每组不超过 `2048` Lines（`pp_span(lines) = 2 * next_pow2(lines)`）：
     - `BG0`: `pp_span(16*mt * ceil(8*kt/32)) <= 2048`
     - `BG1`: `pp_span(kt * nt * 4) <= 2048`
     - `BG2`: `16*mt * ceil(16*nt/32) <= 2048`
     - `BG3`: `(2*nt if bias) + (2*nt if per_ch) + (16*mt * ceil(16*nt/32) if res) <= 2048`
- 周期公式（`P1-2` 100% 同步 `#14` & `#24` `chip-rtl` 闭式公式，含 2× 热 `acc_tile_reg` 乒乓 + 单口 512b `ACC` SRAM 16 拍写回/预加载下限）：
  - `axi_bytes_per_cyc = axi_data_bits // 8`（4T: `32`, KV260: `16`）
  - `F_K = 8 // phys_k0`（`1` for 4T, `2` for K4, `4` for KV260 K2），`N_out = mt * nt`，`T_comp = kt * F_K`
  - `T_mxu(acc_en) = (16 if acc_en else 4) + T_comp + (N_out - 1) * max(T_comp, 32 if acc_en else 16) + 16 + 2`
    - 首块（`acc_en=0`）：`T_mxu_first = T_mxu(0)`（例：`16×64×16` `K0=8` → `30 cyc`、`K0=2` → `54 cyc`；`64×64×64` `K0=8` → `270 cyc`、`K0=2` → `534 cyc`）
    - 累加块（`acc_en=1`）：`T_mxu_acc = T_mxu(1)`（例：`64×64×64` `K0=8` → `522 cyc`、`K0=2` → `546 cyc`）
  - `T_tma_ld_chunk = ceil((16*mt * 8*kt + kt * nt * 128) / axi_bytes_per_cyc) + 16`（含 AXI 启动延迟估算）
  - `T_ppu = (2 * nt if bias_en else 0) + mt * nt * 16 + 3`
  - `T_tma_st = ceil(16*mt * 16*nt / axi_bytes_per_cyc) + 16`
  - 单输出 Tile 总周期：
    - `k_chunks == 1`: `T_tile = T_tma_ld_chunk + T_mxu_first + T_ppu + T_tma_st`
    - `k_chunks >= 2`: `T_tile = T_tma_ld_chunk + max(T_tma_ld_chunk, T_mxu_first) + (k_chunks - 2) * max(T_tma_ld_chunk, T_mxu_acc) + T_mxu_acc + T_ppu + T_tma_st`
  - 总周期：`T_total = ceil(M / M_t) * ceil(N / N_t) * T_tile`；选最小 `T_total`（平局取最大 `M_t * N_t`、其次最大 `K_t`，保证 100% 确定性！）。

#### （2）分形权重与辅助表离线打包（`weight_packer.py`）
严格位于 `tiler.py` 之后执行，且 `tiler.py` 在输出 `TilePlan` 前**强制钳位三轴分块尺寸**：
- `m_tile = min(candidate_m_tile, align_up(M, 16))`，`m_chunks = ceil_div(M, m_tile)`
- `n_tile = min(candidate_n_tile, align_up(N, 16))`，`n_chunks = ceil_div(N, n_tile)`
- `k_tile = min(candidate_k_tile, align_up(K, 8))`，`k_chunks = ceil_div(K, k_tile)`（杜绝 `K < K_t` 时的越界索引与无效零块搬运！）

对每个 `Linear` 节点权重 `W_q[K, N]`（INT8）：
1. 计算对齐维度（与钳位后的 `TilePlan` 100% 恒等）：
   - `K_pad = k_chunks * k_tile`（恒有 `K_pad >= K` 且 `k_tile % 8 == 0`，当 `K <= k_tile` 时 `k_chunks == 1` 且 `K_pad == k_tile == align_up(K, 8)`）
   - `N_pad = n_chunks * n_tile`（恒有 `N_pad >= N` 且 `n_tile % 16 == 0`）
2. 零填充（因为权重对称 `w_zp = 0`）：`W_pad[k, n] = W_q[k, n]` 若 `k < K and n < N` 否则 `0`。
3. 6 维分形重排（严格对齐 `#15` 布局 `(n_mac, k_mac, k_sub, n_sub, k0=8, n0=16)`）：
   ```python
   buf = bytearray()
   for n_mac in range(n_chunks):
       n_base = n_mac * N_t
       for k_mac in range(k_chunks):
           k_base = k_mac * K_t
           for k_sub in range(K_t // 8):
               for n_sub in range(N_t // 16):
                   for k0 in range(8):
                       for n0 in range(16):
                           val = W_pad[k_base + k_sub * 8 + k0][n_base + n_sub * 16 + n0]
                           buf.append(val & 0xFF)
   ```
   - 单个 `(k_mac, n_mac)` 分形块大小恒为 `k_step_bytes = (K_t // 8) * (N_t // 16) * 128` 字节；相邻 `k_mac` 在 DDR 内严格连续！
   - 起始偏移按 **64B 对齐**写入 `wgt_blob`。
4. **Bias 与 Per-Channel Scale/ZP 打包**：
   - `Bias`：按 `N_pad` 补 0，打包为小端 `<i`（INT32），64B 对齐写入 `wgt_blob`；第 `n_mac` 块偏移为 `bias_base + n_mac * N_t * 4`。
   - `Scale`（`gran==1`）：按 `N_pad` 补 0，打包为小端 `<H`（UINT16），64B 对齐写入 `wgt_blob`；第 `n_mac` 块偏移为 `scale_base + n_mac * N_t * 2`。
   - `ZP`（`gran==1`）：按 `N_pad` 补 `out_zp`，打包为小端 `<h`（INT16），64B 对齐写入 `wgt_blob`；第 `n_mac` 块偏移为 `zp_base + n_mac * N_t * 2`。

#### （3）L1 256 KB 块分区 Bank-Group 静态分配器（`l1_allocator.py`）
对齐 `#14` & `#15` 硬件 Crossbar 映射：
- Gen-1 256 KB = `8192` Lines（`0x0000..0x1FFF`），划分为 4 个 64 KB（`2048` Lines）Bank Group：
  - `BG0`: `[0x0000, 0x0800)` → 首选分配 **`a`**（`MXU` 激活输入）
  - `BG1`: `[0x0800, 0x1000)` → 首选分配 **`b`**（`MXU` 分形权重）
  - `BG2`: `[0x1000, 0x1800)` → 首选分配 **`out`**（`PPU` / `VEC` 输出）
  - `BG3`: `[0x1800, 0x2000)` → 首选分配 **`res` / `bias` / `scale` / `zp`**（`PPU` 辅助张量）
- **跨层活张量固定机制（`pin_slice` / `unpin_slice` / `reset_unpinned`，消除级联覆盖）**：
  - `L1ArenaAllocator` 维护 `pinned: Dict[str, L1Slice]`（记录跨层常驻 L1 的级联输出张量，如 Layer 1 输出 `H`）与临时分配列表 `ephemeral: List[L1Slice]`；
  - 层间切换时调用 `reset_unpinned()`（仅释放上一层临时 `A/B/Bias/Scale/ZP`，**绝不清除 `pinned` 区间**）；
  - 当 Layer `L` 的输出 `H` 在 `BG2` 被 `pin_slice("H", out_slice)` 后，Layer `L+1` 直接以 `H`（位于 `BG2`）作为 `l1_bufs["a"]`（`a_in_l1=True`），并自动将 Layer `L+1` 的新输出 `out` 首选 `BG` 切换为已释放的 **`BG0`**（形成 `A=BG2, B=BG1, Out=BG0, Aux=BG3` 零冲突、零重叠分配）；Layer `L+1` 消费完毕后 `unpin_slice("H")`。
- `alloc_slice(line_count, preferred_bg, is_ping_pong)` 算法：
  1. 若 `is_ping_pong=True`：`pp_xor = 1 << (line_count - 1).bit_length()`（`next_pow2(line_count)`，至少 `1`），`span = align = 2 * pp_xor`；否则 `pp_xor = 0`, `span = line_count`, `align = 1`。
  2. 收集目标 BG 内所有已占用区间（包括 `pinned` 与 `ephemeral` 展开后的 Ping+Pong 区间），按 `align` 对齐寻找最低不重叠空洞 `addr`；若该 BG 无足够空洞则按轮转顺序尝试其他空闲 BG，且强制检查 `addr + span <= bg_end`（确保 Ping/Pong 不跨 BG 且绝不越出 SKU 物理 L1 容量，否则抛 `E_SCH_L1_OOM`）。
  3. 验证全部 4 条不变量：`pp_xor == 0` 或 `(pp_xor & (pp_xor - 1)) == 0 and (addr & pp_xor) == 0 and ((addr + line_count - 1) & pp_xor) == 0`，且所有展开区间与 `pinned` 两两严格不相交。

#### （4）DDR 激活复用池与跨层 L1 级联（`l1_allocator.py` & `loop_agu_lower.py`）
- **外部基址绑定（严格遵守 `#15`）**：
  - 子图输入（如 `X`）绑定 `EXT_BASE_4`，偏移 `0`；
  - 子图输出（如 `Y`）绑定 `EXT_BASE_5`，偏移 `0`；
  - 权重/Bias/Scale/ZP 绑定 `EXT_BASE_0`，偏移取自 `PackedWeightLayout.offsets`；
  - 中间激活张量（如 Layer1 输出 `H`）：
    - **Cascading 快速路径**：当 `H` 仅 1 个消费者、且上下游均为单输出块（`m_chunks == 1 and n_chunks == 1`）、且 `H` 行步长与下游 `A` 行步长匹配并能在 L1 常驻不冲突时，置位 `out_to_ddr=False` / `a_in_l1=True`，**零 DDR 往返**！
    - **通用 DDR Arena 路径**：按区间图着色（First-Fit 64B 对齐）分配到 `EXT_BASE_1`，计算总大小 `arena_size = align64(peak_bytes)` 写入 `.npub` Header。
- **Tile 展开与 `ScheduleIR` 生成**：
  - 按 `(m_idx in 0..m_chunks-1, n_idx in 0..n_chunks-1)` 生成每个输出块的 `TileSpec`（精确计算 `m_valid = min(m_tile, M - m_idx*m_tile)`、`n_valid = min(n_tile, N - n_idx*n_tile)`、`k_last_valid = K - (k_chunks-1)*k_tile` 及 DDR 起始偏移），并在相邻输出块间交替翻转 `acc_bank_id = (tile_idx & 1)`（预留双 Bank ACC 重叠能力）。
  - 所有生成的 `TileSpec` 立即执行 `spec.validate(l1_max_lines)`，确保 `3.2b → 3.1` 契约 100% 合法。

---

### 3.3 `3.2c` 后端优化、静态门禁、SSOT 编码与 `.npub` 打包详细算法

#### （1）SSOT 动态加载器（`isa_spec.py`）
- 剥离 `arch/configs/npu_isa_v1.jsonc` 与 `npu_sku_params.jsonc` 中的 `//` 行注释与 `/* */` 块注释并 `json.loads()`，并与 `sw/compiler/ir/npu_isa_v1.py` 的 `ISA_SHA256` / `SKU_SHA256` 校验一致性（防漂移）。
- 内置全部 19 条 Iter-1 P1 指令（及全量 39 条）的精确位域表 `(flags_layout, rsvd_zero_mask)`，使得 `codegen.py` 与 `disassemble_u64()` **零魔数、100% 双向无损往返**：

| 指令 | 64-bit `rsvd_zero_mask`（这些位必须为 `0`，否则编码/反汇编立即拦截 `E_CG_RSVD_NONZERO`） |
| :--- | :--- |
| `NOP` | `0x003F_FFFF_FFFF_FFFF`（低 54 位全 0） |
| `SET_EVENT` | `0x0038_0000_FFFF_FFFF`（`FLAGS[5:3]=0`, `SRC0=0`, `SRC1=0`） |
| `WAIT_EVENT` | `0x0030_0000_FFFF_FFFF`（`FLAGS[5:4]=0`, `SRC0=0`, `SRC1=0`） |
| `HALT` | `0x003E_0000_FFFF_FFFF`（`FLAGS[5:1]=0`, `SRC0=0`, `SRC1=0`） |
| `LOOP_BEGIN` | `0x0038_0000_0000_FFFF`（`FLAGS[5:3]=0`, `SRC1=0`） |
| `LOOP_END` | `0x003C_FF00_FFFF_FFFF`（`FLAGS[5:2]=0`, `DST[15:8]=0`, `SRC0=0`, `SRC1=0`） |
| `AGU_INIT` | `0x0020_0000_0000_FFC0`（`FLAGS[5]=0`, `SRC1[15:6]=0`） |
| `AGU_STEP` | `0x0020_0000_0000_FFFF`（`FLAGS[5]=0`, `SRC1=0`） |
| `CFG_SETI` | `0x0000_0000_0000_0000`（另按目标 `csr_id` 校验 CSR 专属高位 `rsvd(0)`，如 `CSR_QUANT[47:43]=0`、`CSR_POSTOP[47:38]=0`、`CSR_PPU_ATTR[11:4]=0`、`CSR_TMA_LD_ATTR[47:5]=0`、`CSR_TMA_ST_ATTR[47:4]=0`！） |
| `MOVI` | `0x003E_0000_0000_0000`（`FLAGS[5:1]=0`；当 `is_fp16_low=1` 时追加 `SRC0=0`） |
| `TMA_LOAD_2D` | `0x0000_0000_0000_0000`（当 `use_agu_ext=1` 时追加 `SRC1=0`） |
| `TMA_STORE_2D` | `0x0020_0000_0000_0000`（`FLAGS[5]=0`；当 `use_agu_ext=1` 时追加 `SRC0=0`） |
| `TMA_COPY_L1` | `0x003E_0000_0000_0000`（`FLAGS[5:1]=0`） |
| `MXU_GEMM` | `0x0000_0000_0000_0000` |
| `PPU_STORE` | `0x0000_0000_0000_0000` |
| `VEC_ADD/SUB/MUL` | `0x0000_0000_0000_0000` |
| `VEC_MAX` | `0x0020_0000_0000_0000`（`FLAGS[5]=0`） |

#### （2）两遍 Shadow CSR 优化与 `G0` 保护（`csr_optimizer.py`）
1. **硬门禁**：遇到任何 `CFG_SETI` 写入 `csr_id in 0x00..0x07`（`host_only=True`）或未定义 `csr_id`，立即抛 `E_CG_HOST_CSR_WRITE`。
2. **Pass A（循环不变外提 LICM）**：扫描每对 `LOOP_BEGIN .. LOOP_END`，若某 `csr_id` 在循环体内只被写入 1 次且具相同常量 `imm48`（如 `CSR_MXU_SHAPE`），将其外提到 `LOOP_BEGIN` 之前，同时自动重算 `LOOP_BEGIN.src0 (end_pc_off = new_body_len + 1)`。
3. **Pass B（Kill-Set 感知的冗余消除）**：维护 `shadow: Dict[int, Optional[int]]`；进入任何 `LOOP_BEGIN` 时，对循环体 `KILL` 集合内的所有 `csr_id` 置为 `None (UNKNOWN)`（防止循环回边误删首条配置）；仅当 `shadow.get(csr_id) == op.imm48` 时删除冗余 `CFG_SETI` 并同步修正外层 `end_pc_off`。

#### （3）跨 Tile / 跨层事件插桩（`P0-3` 全量 WAR/RAW 闭环）与 5-Pipe 抽象状态机静态校验门禁（`pipe_scheduler.py`）

**16 槽事件分区表（静态正交，零别名竞争，所有槽在 `HALT` 前严格归 0）**：

| 事件槽号 | 符号名 | 作用域 | 源管道 → 目标管道 | 保护对象与语义 |
| :---: | :--- | :---: | :---: | :--- |
| **`0..4`** | `tma_to_mxu(0)` / `mxu_to_tma(1)` / `mxu_to_ppu(2)` / `ppu_to_st(3)` / `tma_to_ppu(4)`（或 VEC `tma_to_vec(0)` / `vec_to_st(3)`） | 单 Tile 内 | 见 `p1_kernels_lld.md` | 单 Tile 内 RAW/WAR，每块退场严格归 `0` |
| **`5`** | `e_intra_rsvd` | 单 Tile 内 | 预留 | 供未来单 Tile 扩展 |
| **`6`** | **`e_st2ppu`** | 跨 Tile WAR | `TMA_ST(1) → PPU(3)/VEC(4)` | Tile `t` 写回 `L1_out` 完毕后，Tile `t+1` 方可覆写同区间 `L1_out` |
| **`7`** | **`e_mxu2ld_tile`** | 跨 Tile WAR | `MXU(2) → TMA_LD(0)` | Tile `t` 末块 `MXU_GEMM` 消费完 `L1_a`/`L1_b` 后，Tile `t+1` 方可覆写同区间 `BG0/BG1` |
| **`8`** | **`e_ppu2ld_aux`** | 跨 Tile WAR | `PPU(3) → TMA_LD(0)` | Tile `t` `PPU_STORE` 消费完 `L1_bias/res/scale/zp` 后，Tile `t+1` 方可覆写同区间 `BG3` |
| **`9`** | **`e_ppu2mxu_acc0`** | 跨 Tile WAR | `PPU(3) → MXU(2)` | 上次使用 `ACC_BANK0 (0xC000)` 的 `PPU_STORE` 排空完毕后，后续复用 `ACC_BANK0` 的 Tile 方可启动首条 `MXU_GEMM` |
| **`10`** | **`e_ppu2mxu_acc1`** | 跨 Tile WAR | `PPU(3) → MXU(2)` | 同上，专用于 `ACC_BANK1 (0xC800)`（彻底杜绝 `T_ppu > T_mxu` 时 Tile `t+2` 踩踏 Tile `t` 的 `ACC`！） |
| **`11`** | **`e_st2ld_ddr`** | 跨层 RAW | `TMA_ST(1) → TMA_LD(0)` | Layer `L` 末块 `TMA_STORE_2D` 落盘 `EXT_BASE_1`（`BRESP` 返回）后，Layer `L+1` 方可读回中间激活 `H` |
| **`12`** | **`e_casc_l1`** | 跨层 RAW | `PPU(3)/VEC(4) → MXU(2)/VEC(4)` | Layer `L` L1 级联写完 `H` 后，Layer `L+1` 方可消费 `H` |
| **`13..15`** | `e_p2_rsvd` | 预留 | P2/P3 | FlashAttention / 20T 多核预留 |

**跨 Tile / 跨层事件自动插桩算法（`schedule_tiles(tile_op_lists, tiles)`）**：
维护每个 `acc_bank_id ∈ {0, 1}` 的 `last_acc_ppu_tile[b]`、最近一次在 `TMA_ST/MXU/PPU` 上读写的 L1 区间集合 `last_reads[pipe]` / `last_writes[pipe]`，遍历每个 Tile `t`（`0..T-1`）：
1. **WAR-1（`L1_out` 复用，`e_st2ppu=6`）**：若 Tile `t` 的 `PPU_STORE`（或 `VEC_*`）写区间与前序某 Tile `t_prev` 的 `TMA_STORE_2D` 读区间相交，则在 `t_prev` 的 `TMA_STORE_2D` 后补 `SET_EVENT(TMA_ST, 1<<6)`、在 `t` 的 `PPU_STORE`/`VEC_*` 前插 `WAIT_EVENT(PPU/VEC, 1<<6, consume=1)`。
2. **WAR-2（`L1_a / L1_b` 复用，`e_mxu2ld_tile=7`）**：若 Tile `t` 的首条 `TMA_LOAD_2D`（`a`/`b`）写区间与 `t_prev` 的末条 `MXU_GEMM`（或 `VEC_*`）读区间相交，则在 `t_prev` 末条 `MXU_GEMM`（或 `VEC_*`）后补 `SET_EVENT(MXU/VEC, 1<<7)`、在 `t` 首条覆写 `a`/`b` 的 `TMA_LOAD_2D` 前插 `WAIT_EVENT(TMA_LD, 1<<7, consume=1)`。
3. **WAR-3（`L1_bias/res/scale/zp` 复用，`e_ppu2ld_aux=8`）**：若 Tile `t` 的辅助 `TMA_LOAD_2D` 写区间与 `t_prev` 的 `PPU_STORE` 读区间（`bias/res/scale/zp`）相交，则在 `t_prev` 的 `PPU_STORE` 后补 `SET_EVENT(PPU, 1<<8)`、在 `t` 首个加载该区间的 `TMA_LOAD_2D` 前插 `WAIT_EVENT(TMA_LD, 1<<8, consume=1)`。
4. **WAR-4（`ACC_BANK0/1` 复用，`e_ppu2mxu_acc0=9` / `e_ppu2mxu_acc1=10`）**：设 `b = tiles[t].acc_bank_id`；若 `last_acc_ppu_tile[b]` 非空（无论相邻 `t-1` 还是双 Bank 交替的 `t-2`），在 `last_acc_ppu_tile[b]` 的 `PPU_STORE` 后补 `SET_EVENT(PPU, 1<<(9+b))`、在 Tile `t` 首条 `MXU_GEMM` 前插 `WAIT_EVENT(MXU, 1<<(9+b), consume=1)`；随后更新 `last_acc_ppu_tile[b] = t`。
5. **RAW-1 / RAW-2（跨层 `EXT_BASE_1` DDR `e_st2ld_ddr=11` 与 L1 级联 `e_casc_l1=12`）**：在 Layer `L` 末次 `TMA_STORE_2D` / `PPU_STORE` 后插 `SET_EVENT`，在 Layer `L+1` 首个消费者前插对应 `WAIT_EVENT(..., consume=1)`。
6. **精确 1:1 配对保证**：仅当后续确实存在对应的冲突 Tile/Layer 时才反向向 `t_prev` 注入 `SET_EVENT` 与向 `t` 注入 `WAIT_EVENT`，因此末块不会发射无消费者的悬空 `SET_EVENT`，天然 100% 满足 `#SET == #WAIT`！

完成拼接并追加终态 `HALT(notify_host=1, code=0)` 后，在 `codegen.py` 打包 `.npub` 前强制执行 **5-Pipe 抽象状态机 + Vector-Clock 数据冒险门禁**，任何一项失败立即拒绝生成 `.npub`：

```python
def verify_static_gates(ops: List[KernelOp], isa: IsaSpec, sku_name: str, iter1_p1_only: bool) -> GateReport:
    # 1. 结构检查：末条必为 HALT；所有指令在 Iter-1 19 条允许集内；无 G0 CSR 写；rsvd(0) 全 0；
    #    LOOP_BEGIN/END 配对、嵌套深度 <= 4、同层不重复激活、end_pc_off == (end_idx - begin_idx)。
    # 2. 展开执行流（维护真实 pc、4 级 HW loop 栈与 8 槽 @AGU 精确仿真器）将每条指令按 Issue 顺序推入
    #    5 条独立管道队列 pipe_q[0..4]（TMA_LD/TMA_ST/MXU/PPU/VEC），同时解析每条指令的物理读写集合
    #    (read_l1_lines, write_l1_lines, read_acc_bank, write_acc_bank) 并执行越界检查：
    #    - L1 地址 ∈ [0, l1_max_lines) 且 [base, base + access_lines) <= l1_max_lines -> 否则抛 E_CG_L1_OOB
    #    - ACC 地址 ∈ [0xC000, 0xC200) ∪ [0xC800, 0xCA00) -> 否则抛 E_CG_ACC_OOB
    #    - SREG 写目标 ∈ [0xF004, 0xF0FF] (禁止写只读 S0..S3) -> 否则抛 E_CG_SREG_RO
    # 3. 5-Pipe 离散事件排空仿真 + Vector-Clock Happens-Before RAW/WAR/WAW 冒险检测：
    #    evt = [0] * 16; token_vc_q = [deque() for _ in range(16)]; budget = EventSlotBudget(max_tokens=15)
    #    vc = [[0]*5 for _ in range(5)]     # 每条管道 5 维向量时钟；每退休 1 条操作 vc[p][p] += 1
    #    last_wr_vc, last_rd_vc = {}, {}    # key = ("L1", line) 或 ("ACC", bank_id) -> {pipe: vc_snapshot}
    #    while any(pipe_q[p] for p in range(5)):
    #        progressed = False
    #        for p in range(5):
    #            if not pipe_q[p]: continue
    #            head = pipe_q[p][0]
    #            if head.mnemonic == "WAIT_EVENT":
    #                mask = head.dst
    #                if all(evt[s] > 0 for s in range(16) if (mask >> s) & 1):
    #                    for s in range(16):
    #                        if (mask >> s) & 1:
    #                            tok_vc = token_vc_q[s][0]
    #                            for q in range(5): vc[p][q] = max(vc[p][q], tok_vc[q])
    #                            if head.flags.get("consume_en", 1):
    #                                token_vc_q[s].popleft(); evt[s] -= 1
    #                    if head.flags.get("consume_en", 1): budget.record_wait(mask, consume=True)
    #                    pipe_q[p].popleft(); progressed = True
    #            elif head.mnemonic == "SET_EVENT":
    #                mask = head.dst; vc[p][p] += 1
    #                for s in range(16):
    #                    if (mask >> s) & 1:
    #                        evt[s] += 1
    #                        if evt[s] > 15: raise CompilerError("E_CG_EVT_OVF", ...)
    #                        token_vc_q[s].append(list(vc[p]))
    #                budget.record_set(mask); pipe_q[p].popleft(); progressed = True
    #            else:
    #                vc[p][p] += 1
    #                # 校验每条读资源无跨管道未同步 RAW；每条写资源无跨管道未同步 WAR / WAW！
    #                # 若存在 op_pipe != p 且 prev_vc[op_pipe] > vc[p][op_pipe] -> 立即抛 E_CG_DATA_RACE！
    #                check_and_update_vc_hazards(p, vc[p], head.reads, head.writes, last_rd_vc, last_wr_vc)
    #                pipe_q[p].popleft(); progressed = True
    #        if not progressed:
    #            raise CompilerError("E_CG_EVT_DEADLOCK", "codegen", f"All non-empty pipes blocked: evt={evt}")
    # 4. 终态守恒断言：budget.verify_balanced() 且 all(v == 0 for v in evt) -> 否则抛 E_CG_EVT_UNBALANCED
```

> **为什么此抽象解释器能 100% 抓出死锁？**
> - 每个 `WAIT_EVENT` 仅阻塞其所属 `dst_pipe_id` 队列队头，而 `SET_EVENT` 必须排在源管道全部前序操作之后退休，精确等价于 RTL 5 管道 FIFO 语义。
> - 若发生 `WAIT` 早于 `SET`、双管道环路互等（`P0` 等 `P2` 且 `P2` 等 `P0`）、或漏配对 `SET`，循环必然停滞（`progressed == False`），当场以 `E_CG_EVT_DEADLOCK` 精准定位被堵管道与等待掩码！

#### （4）64-bit 编码、反汇编与 `.npub` 封装（`codegen.py`）
- 编码：对每条 `KernelOp` 经 `IsaSpec` 打包为冻结 `MachineInsn`，调用 `insn.encode_u64()`，校验 `(word & isa.rsvd_zero_mask(mnemonic)) == 0`，拼接小端 8B 序列 `cmd_bytes = prog.to_bytes()`。
- `req_cap_mask` 推导：扫描全部指令与数据类型（Iter-1 纯 INT8 固定 `1 << CSU_CAP_BITS["INT8"] = 0x1`）。
- `.npub` 封装：直接调用冻结 `sw/compiler/ir/npub_format.py` 的 `pack_npub(cmd_bytes, wgt_bytes, const_bytes, isa_major=1, isa_minor=0, req_cap_mask=req_cap_mask, arena_size=arena_size, kv_size=0)`，并在返回前自检 `unpack_npub(blob)` 确认双 CRC32（Header + Payload）与 64B 段对齐 100% 合法。

---

## 四、 边界条件、非对齐处理与静态错误码总表（Mandatory Item 3）

| 阶段 | 错误码 | 触发场景与拒绝规则 |
| :--- | :--- | :--- |
| **`3.2a` 前端** | `E_FE_PROTO_CORRUPT` | `.onnx` 字节截断、非法 wire type、Varint 超 10 字节、空图无节点 |
| **`3.2a` 前端** | `E_FE_UNSUPPORTED_OP` | 含当前未实现或不支持参数（如 `Gemm alpha!=1` / `transA!=0`）；若允许 CPU Fallback 则由 `partitioner` 标记 `CPU`，Iter-1 纯 NPU 模式默认报错 |
| **`3.2a` 前端** | `E_FE_DYNAMIC_SHAPE` | 输入/中间张量含动态未知维度（`dim <= 0`） |
| **`3.2a` 前端** | `E_FE_CYCLE_GRAPH` | 导入图或分区后子图存在环路（拓扑排序失败） |
| **`3.2a` 中端** | `E_MID_CALIB_EMPTY` | `calib_inputs` 为空或缺少模型输入张量、长度与 Shape 不匹配 |
| **`3.2a` 中端** | `E_MID_QUANT_OVERFLOW` | 定点缩放倍数超出 `uint16 / 2^shift` 可表范围或出现 `NaN/Inf` |
| **`3.2b` 调度** | `E_SCH_L1_OOM` | 任意候选 Tile 的 Ping/Pong L1 需求超过 `SKUS[sku]["l1_kb"]`（256 KB = 8192 Lines） |
| **`3.2b` 调度** | `E_SCH_ACC_OOB` | `ceil(M_t/16) * ceil(N_t/16) > 16`（超单 Bank 16 KB） |
| **`3.2b` 调度** | `E_SCH_PP_XOR_ALIGN` | 分配的 `L1Slice` 违反 `pp_xor` 2 的幂 / 无进位串扰约束 |
| **`3.2b` 调度** | `E_SCH_AGU_EXHAUSTED` | 单层所需 `@AGU` 超过 8 槽硬件上限 |
| **`3.2c` 后端** | `E_CG_OPCODE_DISALLOWED` | 发射不在 Iter-1 19 条 P1 集内的指令或未知助记符 |
| **`3.2c` 后端** | `E_CG_HOST_CSR_WRITE` | `CFG_SETI` 试图写入 Host 独占 `G0 (0x00..0x07)` 或未定义 CSR 槽 |
| **`3.2c` 后端** | `E_CG_RSVD_NONZERO` | 编码后 64-bit 指令或 CSR 载荷的 `rsvd(0)` 保留位非零 |
| **`3.2c` 后端** | `E_CG_LOOP_ERR` | 循环嵌套深度 > 4、未配对 `LOOP_BEGIN/END`、同层重入或 `end_pc_off` 错配 |
| **`3.2c` 后端** | `E_CG_L1_OOB` / `E_CG_ACC_OOB` / `E_CG_SREG_RO` | 指令（含 `@AGU` 步进后每轮 Ping/Pong 展开地址）访问越界 L1/ACC 或写只读 `S0..S3` |
| **`3.2c` 后端** | `E_CG_EVT_OVF` | 任意模拟拍某事件槽 `in_flight > 15` |
| **`3.2c` 后端** | `E_CG_EVT_DEADLOCK` | 5 管道队列全部阻塞在 `WAIT_EVENT`（先 Wait 后 Set 或跨管道环路死锁） |
| **`3.2c` 后端** | `E_CG_EVT_UNBALANCED` | 到达 `HALT` 时存在 `EVT[i] != 0`（`#SET != #WAIT`） |
| **`3.2c` 后端** | `E_CG_DATA_RACE` | 5-Pipe Vector-Clock 检测到跨管道未同步 L1 行或 `ACC_BANK0/1` 的 RAW / WAR / WAW 数据冒险（如跨 Tile 复用 `A/B/Bias/Res/ACC` 漏插 WAR 事件） |
| **`3.2c` 后端** | `E_CG_MISSING_HALT` | 指令流末尾不是 `HALT` 或程序为空 |

---

## 五、 上下游 SSOT 字段映射契约（Mandatory Item 4）

### 5.1 `.npub` 128B Header 与 `EXT_BASE_0..7` 精确绑定（对齐冻结 `npub_format.py` & `#15`）

| `.npub` / Runtime 实体 | `npub_format.py` 字段 | `EXT_BASE` 槽 | 精确内容与对齐约束 |
| :--- | :--- | :---: | :--- |
| **Header 魔数与版本** | `magic="NPUB"`, `isa_major=1`, `isa_minor=0` | — | 对齐 `CSU_ISA_VER = 0x0101_0000` |
| **硬件能力掩码** | `req_cap_mask = 0x1` (`1 << CSU_CAP_BITS["INT8"]`) | — | 对齐 `CSU_CAP_MASK_LO = 0x0000_0001` |
| **指令流段 (`cmd`)** | `cmd_offset=128`, `cmd_size=8*N` | `CSU_CMD_BASE` | 64B 尾部填充，末条必为 `HALT(notify_host=1, code=0)` |
| **静态权重段 (`wgt`)** | `wgt_offset=align64(128+cmd_size)`, `wgt_size` | **`EXT_BASE_0`** | 64B 对齐的各层分形 `W` + INT32 `Bias` + Per-Ch `uint16 Scale` + `int16 ZP` |
| **静态常量段 (`const`)** | `const_offset=align64(wgt_offset+wgt_size)`, `const_size` | **`EXT_BASE_6`** | Iter-1 默认 `0 B`（保留供常量表/LUT） |
| **DDR 激活池** | `arena_size`（64B 对齐） | **`EXT_BASE_1`** | 中间层激活张量（未 L1 Cascading 时使用） |
| **KV-Cache 池** | `kv_size = 0` | **`EXT_BASE_2`** | Iter-1 MLP 不使用 |
| **动态控制块** | Runtime 分配 64B `npu_ctrl_slot_t` | **`EXT_BASE_3`** | Iter-1 MLP 不读写 |
| **用户零拷贝输入** | `npu_session_run(..., input_buf, ...)` | **`EXT_BASE_4`** | 行主序 `[M, D_in]` INT8，`ext_stride_B = D_in` |
| **用户零拷贝输出** | `npu_session_run(..., output_buf, ...)` | **`EXT_BASE_5`** | 行主序 `[M, D_out]` INT8，`ext_stride_B = D_out` |
| **完整性校验** | `header_crc32`, `payload_crc32` | — | 标准 IEEE 802.3 `zlib.crc32 & 0xFFFFFFFF` |

### 5.2 L1 256 KB Bank-Group 地址分区映射（对齐 `#14` & `#15`）

| Bank Group (`line_addr[12:11]`) | 32B-Line 区间 | 字节区间 | 包含 Bank (`bank_id = {BG, line[1:0]}`) | `l1_allocator` 首选绑定张量 |
| :---: | :---: | :---: | :---: | :--- |
| **`BG0 (2'b00)`** | `0x0000 – 0x07FF` | `0 – 64 KB` | Banks `0..3`（128 B/cyc） | 激活 `A`（含 Ping/Pong） |
| **`BG1 (2'b01)`** | `0x0800 – 0x0FFF` | `64 – 128 KB` | Banks `4..7`（128 B/cyc） | 分形权重 `B`（含 Ping/Pong） |
| **`BG2 (2'b10)`** | `0x1000 – 0x17FF` | `128 – 192 KB` | Banks `8..11`（128 B/cyc） | 输出 `Out`（`PPU`/`VEC` 写、`TMA_ST` 读） |
| **`BG3 (2'b11)`** | `0x1800 – 0x1FFF` | `192 – 256 KB` | Banks `12..15`（128 B/cyc） | `Bias` / `Scale` / `ZP` / 残差 `Res` |

---

## 六、 单元测试与负面注入测试矩阵（Mandatory Item 5）

全部单测使用纯 Python 3.14 stdlib `unittest`，覆盖 `3.2a / 3.2b / 3.2c` 正向与负面注入，并配合 `4.1 PV Model` 与 `4.3 Compiler QA` 形成端到端回归：

| 用例编号 | 所属子段 | 测试场景与输入 | 通过标准 |
| :--- | :---: | :--- | :--- |
| **`UT-FE-01`** | `3.2a` | `encode_onnx_model()` → `decode_onnx_bytes()` 往返测试（覆盖 `raw_data`、`float_data`、`int64` dims、`transB=1` `Gemm`、`MatMul+Add+Relu+Add`） | 字节级还原所有节点、属性与权重数值，误差 `0.0` |
| **`UT-FE-02`** | `3.2a` | Union-Find 无环切分：Fork-Join 纯 NPU 图 + `NPU → CPU → NPU` 阻断图 | Fork-Join 合并为 1 个 NPU 子图；跨 CPU 路径拆分为 2 个 NPU + 1 个 CPU 子图，拓扑无环 |
| **`UT-MID-01`** | `3.2a` | 融合等价性（含 Pre-Res ReLU 与 Post-Res ReLU 两种 2-Layer MLP）：`GraphIR` 融合前 vs 融合后 FP64 解释器 | 融合前后 FP64 输出最大绝对误差 `< 1e-6`；Post-Res ReLU 正确拆分为独立 `Relu` 节点不误融 |
| **`UT-MID-02`** | `3.2a` | INT8 量化精度（Per-Tensor & Per-Channel + 非零 `act_zp` 偏置折叠 + 残差 Scale 统一；含 `act_symmetric=False` 下残差等价类强制 `z_C == 0` 回归） | `GraphIR` INT8 解释器 vs FP64 余弦相似度 `> 0.995`；`derive_fixed_point_scale` 相对误差 `< 2e-4`；残差等价类全部 `zero_point == (0,)` |
| **`UT-SCH-01`** | `3.2b` | 多尺寸 Tiling 与分形打包（`16×64×16`、`64×128×64`、小 `K` 如 `13×5×25` 触发 `k_tile` 钳位、非对齐 `13×67×25`、`1×7×3`、`128×256×128` 触发 M/N 多块与 K 双缓冲、双层 L1 Cascading `pin_slice` 保护） | 全部 `TileSpec.validate()` 通过；`BG0/1/2/3` 隔离无冲突；小 `K` 无越界；级联层 `BG2` 活张量不被 `BG0` 新输出覆盖；分形解包逐元素相等 |
| **`UT-SCH-02`** | `3.2b` | 确定性校验：连续 2 次编译同一 `.onnx` | 产出的 `.npub` SHA-256 完全一致 |
| **`UT-CG-01`** | `3.2c` | 19 条 Iter-1 P1 指令全覆盖编码 ↔ 反汇编往返（`assemble_ops` → `encode_u64` → `disassemble_u64`） | 19 条指令全部逐比特无损往返，`rsvd(0)` 恒为 `0` |
| **`UT-CG-02`** | `3.2c` | `csr_optimizer` 两遍 LICM + Kill-Set 保护验证 | 循环不变量外提且 `end_pc_off` 精确同步；循环内被改写 CSR 不被误删 |
| **`UT-CMP-NEG-01`** | `3.2c` | 负面注入：Event 交叉死锁（`TMA_LD` 等 `EVT1`、`MXU` 等 `EVT0`）与先 `WAIT` 后 `SET` | 静态门禁 100% 拦截，报 `E_CG_EVT_DEADLOCK` |
| **`UT-CMP-NEG-02`** | `3.2c` | 负面注入：16 次连续 `SET_EVENT`（超 4-bit 上限 15）与 `HALT` 前残余未消费事件 | 精准拦截 `E_CG_EVT_OVF` 与 `E_CG_EVT_UNBALANCED` |
| **`UT-CMP-NEG-03`** | `3.2c` | 负面注入：L1 越界（`0x2000` 超 256 KB）、`@AGU` 末轮步进越界、`ACC` 越界（`0xC200`） | 精准拦截 `E_CG_L1_OOB` / `E_CG_ACC_OOB` |
| **`UT-CMP-NEG-04`** | `3.2c` | 负面注入：写 Host 独占 `CSR_EXT_BASE_0`、写只读 `S0`、非零 `rsvd(0)`、5 级嵌套循环、发射 P2 指令 `TMA_LOAD_IM2COL` | 分别精准拦截 `E_CG_HOST_CSR_WRITE`、`E_CG_SREG_RO`、`E_CG_RSVD_NONZERO`、`E_CG_LOOP_ERR`、`E_CG_OPCODE_DISALLOWED` |
| **`UT-CMP-NEG-05`** | `3.2a/b` | 负面注入：损坏 `.onnx` 字节流、动态 `dim=-1`、`M_t=64, N_t=128` 触发 `ACC` OOB、强制小 L1 触发 `E_SCH_L1_OOM` | 分别精准拦截 `E_FE_PROTO_CORRUPT`、`E_FE_DYNAMIC_SHAPE`、`E_SCH_ACC_OOB`、`E_SCH_L1_OOM` |
| **`UT-CMP-NEG-06`** | `3.2c` | 负面注入（`P0-3`）：故意移除多 Tile 间 `e_mxu2ld_tile`（`A/B` 复用）、`e_ppu2ld_aux`（`Bias/Res` 复用）或 `e_ppu2mxu_acc0`（`ACC_BANK0` 复用）WAR 事件 | `verify_static_gates()` Vector-Clock 100% 精准拦截并报 `E_CG_DATA_RACE` |
| **`UT-CMP-E2E-01`** | 全链 | 真实 2-Layer INT8 MLP + Bias + ReLU + Residual `.onnx`（规整 `32×64→128→64` + 非对齐 `13×37→53→37` + Post-Res ReLU）编译为 `.npub` | `.npub` `unpack_npub()` CRC32 全绿；`PV Model` 与 `GraphIR` INT8 参考 **0 ULP Bit-Exact**；Verilator `PHYS_K0=8` 与 `PHYS_K0=2` 零修改三端逐比特一致 |
