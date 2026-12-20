---
name: npu-arch-ppa-model
description: >-
  Full-lifecycle NPU architecture, ISA SSOT governance, competitive analysis, Roofline PPA
  budgeting, and Cycle-Accurate (CA) modeling rules for Edge-AI NPU (Gen-1 4T -> Gen-2 20T).
  Activate whenever working on arch/, docs/architecture_rationale_4t_20t.md,
  docs/algo_to_arch_optimization.md, verif/ca_model/, or ppa/.
---

# Edge-AI NPU 全生命周期架构演进、SSOT 治理与 PPA/CA 建模规范（v1.1）

本 Skill 面向 `1.1–1.4` 架构团队，锚定项目**最终目标**：从 **Gen-1（4 TOPS 单核 @ 1.0 GHz，1–2W，视觉 YOLOv8s + ≤3B LLM）** 平滑演进至 **Gen-2（20 TOPS 4 核集群 + Shared L2 + 广播 NoC @ 1.25 GHz，5–8W，多路视觉 + ≤10B LLM）** 及前沿格式（MXFP8/Q19），确保契约唯一、跨代兼容、PPA 含功耗全维守门。

---

## 一、 单一真源（SSOT）、数值微规范与跨代兼容性治理

1. **软硬件契约唯一真源与“架构可见 vs. 微架构透明”分层**：
   - 硬件 SSOT 唯一维护在 `arch/configs/npu_isa_v1.jsonc` & `npu_sku_params.jsonc`；软件契约 SSOT 唯一冻结在 `sw/compiler/ir/` & `sw/runtime/include/`；
   - 严格区分**微架构透明参数**（如 `PHYS_K0 = 2 / 4 / 8`、内部流水级数，同一 `.npub` 零修改通用）与**架构可见 ABI**（如 `L1` 容量、`num_cores`、`CAP_MASK` 扩展位）。
2. **数值精度与算术语义 SSOT（`1.1 + 1.2` 联合锁死）**：
   - 在进入 `Iter-2A/2B` 混合精度前，必须在 `arch/configs/` 与 `npu_isa_v1.md` 唯一锁定：① **FP16/BF16** Subnormal（FTZ/DAZ vs IEEE-754）、NaN 规范化、Inf 传播与归约树结合律次序；② **W4A8** Per-Group（`g=32/64/128`）解包位序、Scale 格式及未来 MXFP8 块指数；③ **SFU** 8 固定函数最大 ULP 容差与模型端到端掉点红线（YOLOv8s mAP50-95、Qwen2.5-3B/10B PPL 与 4K 长上下文漂移）。
3. **跨代二进制兼容性与三轴语义化版本**：
   - 禁止仅凭精确 `isa_sha256` 强绑导致 `G1.5 ECO` 或 `Gen-2` 让客户存量 `.npub` 作废！确立 **`isa_major.minor` + `req_cap_mask` 位图包含协商**、`.npub` `schema_ver` 与 C ABI `struct_size/abi_ver` 扩展槽，硬保 **Gen-1 `.npub` 在 Gen-2 硬件与新版 Runtime 上原生前向兼容**；明确能力不匹配时的确定性裁决（拒载报错或 CPU Fallback）。
4. **微架构流水拍数变更四方联动、HW→SW 爆炸半径量化评估 & Stage 1 架构师前置会签**：
   - 任何引擎流水级数/排空拍数调整必须按 `docs/project_plan.md` 表 2-1 第 10 项触发 **`2.1` → `1.4 CA` → `3.2b cost_model` → `4.1 DV`** 四方同步；
   - **HW→SW 爆炸半径必附门禁**：任何基于 PPA 发起的硬件微架构变更提案（`G1.5 ECO` 或 `OPT-*`），必须对照 `docs/project_plan.md` 表 2-2 显式标注耦合等级（`L0 SSOT 自动吸收 / L1 局部单组件 / L2 跨全栈高爆炸半径`）及受影响的软件模块与人日代价，避免硬件微小省面积引发全栈软件大返工；
   - 每轮 Stage 1 详设评审必须由 `1.1/1.2/1.3/1.4` 前置会签（含 `1.4` 对着白盒 Pipeline 图签核拍数与面积预算），严禁迭代末尾事后返工。

## 二、 终局负载全谱覆盖、Gen-2 多核一致性与系统信任域契约

1. **四大终局负载与双相 SLA（禁只盯 Iter-1 MLP）**：
   - 持续拆解：**① 视觉 CNN（YOLOv8s：Conv/DWConv/Concat/NMS 真实 mAP）**；**② ViT/多模态（MHA/LayerNorm/GELU）**；**③ 端侧 Dense LLM（Qwen2.5-3B/10B：Prefill TTFT 变长分桶 + Decode TPOT `512→8K` KV 带宽漂移）**；**④ Gen-2 多并发集群（TP4 权重广播与 DP4 多路混跑）**。
2. **Gen-2 20T 多核内存一致性、多并发隔离与 `BARRIER` 故障逃生**：
   - 锁定 `CSR_EXT_AXI_ATTR`（DDR/L2$/L2S）、`L2_WIN` 与 `BARRIER(fence_axi_bresp, fence_l2_vis)` 内存可见性语义及 Host–NPU Cache 一致性边界；
   - 规定单核 `FAULT/WDT` 时 `Global CSU` 强制解除其余等待在 `BARRIER` 上核心的联锁逃生协议（防单点故障拖死整颗 20T 集群）；
   - 提前规划 Gen-2 多核/多流上下文隔离（`EXT_BASE` 按核/Context 独立化、Paged KV 块表生命周期、跨进程片上 L1/ACC/SRF 清零契约）。
3. **系统级非功能边界（安全/DFD/PMU）与严谨竞分**：
   - 架构规格显式下传：特权 vs 用户 CSR 分界（禁非特权写 `G0`）、48-bit DMA 越界防护边界（硬件窗口 vs IOMMU/SMMU）、First-Fault Freeze 寄存器、以及覆盖 5 管道/L1 冲突/AXI 反压/L2 Miss/BARRIER 等待的细粒度 PMU 架构事件；
   - 所有友商竞分（`ALGO-* / COMP-HW-* / COMP-SW-*`）须溯源一手资料并给出 kGE/SRAM/验证税净账，严格走双轨不插队（仅在 `Iter Gate` 评审入 `G1.5 ECO / Gen-2 / Gen-3`）。

## 三、 五维 PPA 量化守护（含功耗/能效与端到端拆账）与 `CA Model` 标定

1. **五维同口径 PPA 门禁（严禁缺“Power”与混口径）**：
   - 每轮核销 **5 维 PPA**：**① 面积**（Yosys 4T 满血 kGE + SRAM 宏 KB，禁拿折叠态充满血）；**② 性能**（实机 RTL 周期、MFU、DDR 有效带宽）；**③ 时序深度**（Yosys `ltp` + Vivado/OpenSTA 主频）；**④ 功耗与系统能效**（一阶能耗模型 `pJ/MAC + pJ/B_L1/L2 + pJ/B_DDR + 静态泄漏` → `W / TOPS/W / mJ/token`，对齐 Gen-1 1–2W、Gen-2 5–8W 及 KV260 12V/3A 热约束）；**⑤ 验证充分度**；
   - 端到端系统延时/吞吐评估强制四项拆账：`T_total = T_npu + T_ddr + T_host_fallback + T_submit_irq_sync`，禁止拿纯 NPU 峰值算力替代端到端性能，每轮同步回填 `architecture_rationale_4t_20t.md`（表 4-3）与 `chip_design_master.md`（表 2-1）。
2. **`CA Model` 物理第一性原理与多核扩展**：
   - 由 `npu_sku_params.jsonc` 与真实硬件流水方程驱动（含 `PHYS_K0=2/4/8`、4-BG 冲突、AXI 握手延迟，并面向 Gen-2 扩展 Shared L2 命中、广播 NoC、4 核争抢 LPDDR5X 与 `BARRIER` 慢核长尾气泡），强制 **`CA vs. RTL` 逐点误差 `< 15%`**（均值 `< 5%`），严禁查表过拟合。
