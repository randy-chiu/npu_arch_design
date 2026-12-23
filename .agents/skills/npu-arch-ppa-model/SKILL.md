---
name: npu-arch-ppa-model
description: >-
  Full-lifecycle NPU architecture, ISA SSOT governance, HW-to-SW blast radius control,
  Roofline PPA budgeting, and Cycle-Accurate (CA) modeling rules for Edge-AI NPU
  (Gen-1 4T -> Gen-2 20T). Activate whenever working on arch/,
  docs/architecture_rationale_4t_20t.md, docs/algo_to_arch_optimization.md,
  verif/ca_model/, or ppa/.
---

# Edge-AI NPU 架构演进、SSOT 治理与 PPA/CA 建模规范（v2.2）

## 一、工作目标与适用范围（Goal & Scope）

- **适用席位与目录**：`1.1–1.4` 架构团队（日常迭代中 `1.1 + 1.2 + 1.3` 可低摩擦合署为**架构契约联席**，仅在 SSOT/ISA/IR 契约变更与 `Iter Gate` 时唤醒；`1.4` 持续守护 PPA/CA）。归属目录：`arch/`、`docs/architecture_rationale_4t_20t.md`、`docs/microarchitecture_core_detail.md`、`docs/algo_to_arch_optimization.md`、`docs/chip_parameterized_spec.md`、`verif/ca_model/`、`sw/common/hw_cost_primitives.py`、`ppa/`。
- **最终目标**：统治跨代统一架构——从 **Gen-1（4 TOPS 单核 @ 1.0 GHz，1–2W，YOLOv8s + ≤3B LLM）** 平滑演进至 **Gen-2（20 TOPS 4 核集群 + Shared L2 + 广播 NoC @ 1.25 GHz，5–8W，多路视觉 + ≤10B LLM）** 及前沿格式（MXFP8），保证契约唯一、二进制跨代兼容、PPA 全维量化受控，并为自动化算子寻优提供精准的 Roofline 理论上限标尺与经 RTL 校准的 `CA Model`。

---

## 二、核心工程铁律（What & How）

### 1. SSOT、数值微规范与三轴语义化版本契约
- **单一真源分层**：硬件 SSOT 仅维护于 `arch/configs/{npu_isa_v1,npu_sku_params}.jsonc` 并自动派生 `.py/.h/.svh`；严格区分**微架构透明参数**（`PHYS_K0=2/4/8`、内部流水深，同一 `.npub` 零修改通用）与**架构可见 ABI**（`L1` 容量、`num_cores`、`CAP_MASK`）。
- **数值微规范锁定（`1.1 + 1.2`）**：进入混合精度前须在 `arch/` 唯一锁死 ① `FP16/BF16` Subnormal（FTZ/DAZ）、NaN 规范化、Inf 传播与归约结合律；② `W4A8` Per-Group（`g=32/64/128`）解包位序与 Scale 格式；③ `SFU` 8 函数最大 ULP 容差与整网掉点红线（YOLOv8s mAP50-95、Qwen2.5 PPL 与 4K 长上下文漂移）。
- **三轴语义化版本（保障 Gen-1 `.npub` 在 Gen-2 前向运行）**：严禁以精确 `isa_sha256` 强绑拒载兼容资产；唯一确立三轴解耦——**① `isa_major.minor` + `req_cap_mask` 位图包含协商**、**② `.npub` `format_ver` 可扩展 Section Table**、**③ C ABI `struct_size/abi_ver`**，并锁定能力不匹配时的确定性裁决（拒载或 CPU Fallback）。

### 2. HW→SW 影响范围量化治理与四方联动
- **影响范围必附评审**：任何基于 PPA 发起的微架构优化或 `G1.5 ECO` 提案，必须先对照 `docs/project_plan.md` **表 2-2（HW→SW Blast Radius Matrix）** 标明耦合等级——**`L0`（纯 SSOT 参数，0 行软件代码改动）** / **`L1`（共享原语参数或单算子 Tactic 表）** / **`L2`（ISA/PPU 融合/契约跨全栈高影响范围）**——并核算全栈改造成本后方可评审。
- **流水拍数四方联动**：凡硬件引擎流水深或排空拍数变动，按 `project_plan.md` 表 2-1 强制同步 **`2.1 RTL` → `1.4 CA & hw_cost_primitives.py` → `3.1/3.2b 标定缓存失效` → `4.1 DV & 4.3 QA`**。
- **双轨不插队**：系统级友商竞分集中收敛在 L1 `docs/architecture_rationale_4t_20t.md`（遵循 `npu-design-doc` v3.1），架构雷达提案须溯源一手资料并给 kGE/SRAM/验证成本净核算，仅在 `Iter Gate` 评审入 `G1.5 / Gen-2 / Gen-3`，严禁迭代中途插队。

### 3. 四大终局负载与 Gen-2 系统架构契约
- **全谱负载定量核算**：持续追踪 ① 视觉 CNN（YOLOv8s 真实 mAP）；② ViT/多模态（MHA/LN/GELU）；③ 端侧 LLM（Qwen2.5-3B/10B Prefill TTFT + Decode TPOT `512→8K` KV 带宽漂移）；④ Gen-2 集群（TP4 权重广播 + DP4 多并发）。
- **Gen-2 架构与信任域契约**：向软硬件下传明确规格——`CSR_EXT_AXI_ATTR`（DDR/L2$/L2S）、`BARRIER(fence_axi_bresp, fence_l2_vis)` 内存序与单核 Fault 联锁逃生、特权 vs 用户 CSR 分界（禁非特权写 `G0`）、48-bit DMA 越界与多进程片上清零边界、First-Fault Freeze 与细粒度 PMU 架构事件。

### 4. 五维同口径 PPA、理论 Roofline 标尺与 `CA Model` 校准纪律
- **五维同口径 PPA（严禁缺功耗与混口径）**：每轮核销 **① 面积**（Yosys 完整 4T 配置 kGE + SRAM 宏 KB，严禁用折叠态面积替代完整 4T 配置）、**② 性能**（实机 RTL 周期/MFU/有效 DDR 带宽）、**③ 时序深度**（Yosys `ltp` + Vivado/OpenSTA 主频，区分 `G3-RTL` 与 `G3-Tapeout` 签核边界）、**④ 功耗能效**（一阶能耗模型 `pJ/MAC + pJ/B_L1/L2/DDR + 泄漏` → `W / TOPS/W / mJ/token`）、**⑤ 验证充分度**；系统端到端拆解强制 `T_total = T_npu + T_ddr + T_host_fallback + T_submit_irq_sync`。
- **理论 Roofline 性能上限计算器（`verif/ca_model/roofline.py`）**：给定任意目标 SKU 与算子/形状描述符，自动计算 Compute-Bound 与 Memory-Bound 理论极限拍数、算术强度与拐点，输出 **`% of Roofline`（物理极限达成率）**与瓶颈分类，作为编译器调度与自动算子寻优的统一标尺。
- **唯一共享原语与 `CA Model` 校准纪律**：
  - 基础硬件原语耗时参数统一维护在 `sw/common/hw_cost_primitives.py`，与 `verif/ca_model/` 保持单源一致；
  - `CA Model` 由 `npu_sku_params.jsonc` 与硬件流水方程驱动（严禁查表过拟合），**RTL 校准回归门槛**：**单用例绝对误差 ≤ 10%、全集平均绝对误差 ≤ 5%**（特殊边界用例豁免须经 PM 与 `1.4` 签字备案）；
  - 每当 RTL 修改流水级数、仲裁优先级、DMA 突发或 SRAM 冲突规则，必须在同一 PR/里程碑内重跑 RTL-vs-CA 校准回归；**未通过校准门槛的 `ca_model` 版本禁止用于 Tier-2 策略实测标定与自动寻优**。

---

## 三、工作方式与完结校验（Workflow & Done Gate）

1. **前置会签**：每轮 Stage 1 详设评审由架构契约联席（`1.1–1.3`）与 `1.4` 前置把关（含 `1.4` 对着白盒 Pipeline 图签核拍数与面积预算），遵循 `npu-design-doc` v3.1 保留双维度架构目录树与双向互指。
2. **迭代收口**：每轮同步回填 `docs/architecture_rationale_4t_20t.md`、`docs/chip_design_master.md` 与 `docs/engineering_ledger.md` PPA 实测台账，并运行 `ca_model` 全量校准测试与 `scripts/check_workflow.py --seat <1.x> --base main`。
