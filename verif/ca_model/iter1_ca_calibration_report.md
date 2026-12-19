# Edge-AI NPU Iter-1 `CA Model` vs. Verilator RTL 周期校准与 PPA 差距复盘报告（`WP-18`）

- **文档编号**：`CA-CAL-ITER1-v1.1`（工作包 **`WP-18`** · `3.2b` 方案 1 调度优化后 Verilator 实机重标定版）
- **责任席位**：`1.4 PPA 量化守护者`（PPA Quantitative Guardian）
- **校准基线**：
  - 仓库合并基线：`main @ 0510a96`（已合入 `3.2b` 方案 1 调度优化：`K_t > 256` 解禁、`A/B-stationary` 复用、跨 Tile `B/Out/Aux` 乒乓重叠，以及全仓 v1.5 混合精度 Rule-0 审计）
  - 被测 RTL：`rtl/soc_top/npu_top.sv` + 7 大核内模块（Verilator 5.054，`--x-initial unique --x-assign unique`，`0` AXI 协议违规，`PV == Sim(K0=8) == Sim(K0=2)` 0-ULP Bit-Exact）
  - 被测编译器产物：`sw/compiler` 真实 `.onnx` Protobuf → 量化融合 → L1 块分区分配 → `.npub`（`sw/compiler/ir/npub_format.py`）
  - 独立 `CA Model`：`verif/ca_model/npu_ca_model.py`（纯 Python 3.14.6 stdlib，与 `verif/pv_model/` 零依赖）
  - 双配置对比口径：**`GEN1_4T`（`PHYS_K0 = 8`, `AXI_DATA_W = 256`, `2,048 MAC/cyc` @ 1.0 GHz）** vs. **`KV260_ITER1_K2`（`PHYS_K0 = 2`, `AXI_DATA_W = 128`, `512 MAC/cyc` @ 100 MHz）**

---

## 一、 职责与校准目标

1. **核心准出门禁**：验证独立 `CA Model` 在 `GEN1_4T (PHYS_K0=8)` 与 `KV260_ITER1_K2 (PHYS_K0=2)` 双配置下，对 **合成微基准** 与 **编译器真实 `.onnx → .npub` 2-Layer INT8 MLP（含对齐与非对齐尾块、Residual、Post-ReLU）** 的预测总周期相对 Verilator RTL `CSU_PERF_CYCLE` 误差严格 **`< 15%`**，且逐管道忙闲分布对齐 `CSU_PERF_PIPE_BUSY[0..4]`。
2. **反过拟合校准纪律（严格执行 `p1_ca_model_lld.md` §6.3）**：
   - **Step 1（第一性原理微架构参数标定）**：仅依据 7 个单管道合成微基准与 `rtl/{core_frontend,mxu,ppu,tma,vector}/*.sv` 的真实有限状态机（FSM）拍数特征，锁定一层 `PRESET_ITER1_RTL_CALIBRATED` 配置（严禁按模型/形状硬编码魔数修正项）；
   - **Step 2（端到端盲测验证）**：锁定参数后零改动，直接对 5 个真实 `.onnx → sw/compiler → .npub` 2-Layer INT8 MLP（含 `@verif-qa` Board `#46` 全部 5 组 0-ULP 实测负载）双配置盲跑校验。
3. **PPA 守护闭环**：对比 `Iter-1 实测 RTL` vs. `4T 满血流水目标（PRESET_ITER1_VERILATOR / PRESET_ASIC_GEN1_4T）`，量化定位 Iter-1 性能缺口并向芯片/软件团队派发 Iter-2A/2B 优化单。

---

## 二、 校准参数标定与全量 24 点实测对照数据

### 2.1 Layer-2 校准参数（`PRESET_ITER1_RTL_CALIBRATED` 物理溯源）

所有校准项均 1:1 映射至 Iter-1 RTL 源码中的确定性状态机周期，绝无任何经验拼凑项：

**表 2-1：`PRESET_ITER1_RTL_CALIBRATED` Layer-2 微架构校准参数与 RTL 物理溯源**

| 参数 (`MicroarchTimingProfile`) | 4T 满血流水目标 (`PRESET_ITER1_VERILATOR`) | Iter-1 RTL 标定值 (`PRESET_ITER1_RTL_CALIBRATED`) | RTL 源码物理溯源 |
| :--- | :---: | :---: | :--- |
| `ifetch_cold_start_cycles` | `0` | **`9`** | `global_csu → core_frontend → tma IFETCH (IF_AR/R/EMIT) → InstFIFO → Decode → PipeFIFO` 冷启动固定拍数 |
| `axi_outstanding_override` / `tma_ld_l1_wr_serial` | `None (16/8)` / `False` | **`1`** / **`True`** | `rtl/tma/tma_top.sv`：`LD_ROW_CHK(1) → LD_AR(2) → LD_R_BEAT(1/beat) → LD_WR_L1(1/line)` 单在途串行状态机 |
| `tma_st_serial_per_line` | `False` | **`True`** | `rtl/tma/tma_top.sv`：按 32B Line 串行执行 `ST_RD_L1(2) → AW(1) → W(2/beat) → BRESP(1)`（K8 `5 cyc/line`、K2 `7 cyc/line`） |
| `ppu_cycles_per_row` / `ppu_res_extra_cycles_per_row` | `1` / `0` | **`4`** / **`2`** | `rtl/ppu/ppu_top.sv`：逐行串行 `ACC_REQ → ACC_RSP → S1 → WR_L1`（4 拍/行），开启残差加增 `RES_REQ → RES_RSP`（+2 拍/行），Bias/Scale/ZP 预载 `2 cyc/line` |
| `vec_cycles_per_beat` / `vec_scalar_src1_cycles_per_beat` | `1` / `1` | **`6`** / **`4`** | `rtl/vector/vector_top.sv`：逐 16-elem 块串行 `RD0_REQ/RSP → RD1_REQ/RSP → EXEC → WR_L1`（6 拍，标量 `src1` 4 拍） |
| `mxu_ibuf_a_fast_max_stride` / `mxu_fast_a_refill_per_mt` | `0` / `False` | **`4`** / **`True`** | `rtl/mxu/mxu_top.sv`：2 KB `ibuf_a_lines` 快/慢模式门限（`a_row_lines <= 4` 即 `K_tiles <= 16` 走 4 lines/cyc 快模式；`> 4` 走 1 line/cyc 慢模式，每 4-`k_t` 块 18 拍） |

### 2.2 合成微基准标定对照表（`TC-PERF-CAL-01..04`，14 / 14 全部 PASS）

**表 2-2：14 组单管道合成微基准 Verilator RTL vs. CA Model 校准对照表**

| 微基准负载 | SKU (`PHYS_K0`) | RTL `CSU_PERF_CYCLE` | CA `total_cycles` | 总周期误差 | 门禁 (`<15%`) | RTL `PIPE_BUSY[0..4]` `(LD,ST,MXU,PPU,VEC)` | CA `PIPE_BUSY[0..4]` `(LD,ST,MXU,PPU,VEC)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ubench_mxu_16x64x16` | `GEN1_4T (8)` | `48` | `48` | **`+0.00%`** | **PASS** | `(0, 0, 36, 0, 0)` | `(0, 0, 36, 0, 0)` |
| `ubench_mxu_16x64x16` | `KV260_K2 (2)` | `73` | `73` | **`+0.00%`** | **PASS** | `(0, 0, 60, 0, 0)` | `(0, 0, 60, 0, 0)` |
| `ubench_mxu_64x64x64` | `GEN1_4T (8)` | `306` | `312` | **`+1.96%`** | **PASS** | `(0, 0, 294, 0, 0)` | `(0, 0, 300, 0, 0)` |
| `ubench_mxu_64x64x64` | `KV260_K2 (2)` | `607` | `577` | **`-4.94%`** | **PASS** | `(0, 0, 594, 0, 0)` | `(0, 0, 564, 0, 0)` |
| `ubench_mxu_64x256x64` *(slow A)* | `GEN1_4T (8)` | `2,958` | `2,850` | **`-3.65%`** | **PASS** | `(0, 0, 2946, 0, 0)` | `(0, 0, 2838, 0, 0)` |
| `ubench_mxu_64x256x64` *(slow A)* | `KV260_K2 (2)` | `4,495` | `4,387` | **`-2.40%`** | **PASS** | `(0, 0, 4482, 0, 0)` | `(0, 0, 4374, 0, 0)` |
| `ubench_tma_ld_16KB` | `GEN1_4T (8)` | `1,103` | `1,102` | **`-0.09%`** | **PASS** | `(1089, 0, 0, 0, 0)` | `(1089, 0, 0, 0, 0)` |
| `ubench_tma_ld_16KB` | `KV260_K2 (2)` | `1,680` | `1,679` | **`-0.06%`** | **PASS** | `(1665, 0, 0, 0, 0)` | `(1665, 0, 0, 0, 0)` |
| `ubench_tma_st_16KB` | `GEN1_4T (8)` | `2,578` | `2,577` | **`-0.04%`** | **PASS** | `(0, 2564, 0, 0, 0)` | `(0, 2564, 0, 0, 0)` |
| `ubench_tma_st_16KB` | `KV260_K2 (2)` | `3,603` | `3,602` | **`-0.03%`** | **PASS** | `(0, 3588, 0, 0, 0)` | `(0, 3588, 0, 0, 0)` |
| `ubench_ppu_64x64_bias` | `GEN1_4T (8)` | `1,053` | `1,053` | **`+0.00%`** | **PASS** | `(0, 0, 0, 1041, 0)` | `(0, 0, 0, 1041, 0)` |
| `ubench_ppu_64x64_bias` | `KV260_K2 (2)` | `1,054` | `1,054` | **`+0.00%`** | **PASS** | `(0, 0, 0, 1041, 0)` | `(0, 0, 0, 1041, 0)` |
| `ubench_vec_add_4x64` | `GEN1_4T (8)` | `108` | `108` | **`+0.00%`** | **PASS** | `(0, 0, 0, 0, 96)` | `(0, 0, 0, 0, 96)` |
| `ubench_vec_add_4x64` | `KV260_K2 (2)` | `109` | `109` | **`+0.00%`** | **PASS** | `(0, 0, 0, 0, 96)` | `(0, 0, 0, 0, 96)` |

### 2.3 真实 `.onnx → sw/compiler → .npub` 2-Layer INT8 MLP 端到端盲测校准表（`TC-PERF-CAL-06`，10 / 10 全部 PASS）

*(**RTL 基线重标定说明**：本表 RTL 周期与 `PIPE_BUSY` 为 `main @ 0510a96` 合入 `3.2b` 方案 1 调度优化（`K_t > 256` 解禁、`A/B-stationary` 复用、跨 Tile `B/Out/Aux` 乒乓重叠）之后，**经由真实 `libnpu_runtime_mac.a` + Verilator `Vnpu_top`（`PHYS_K0=8/256b` 与 `PHYS_K0=2/128b`，`strict_cache=1`、`max_stall=0`、`axi_check=1`）读回硬件 PMU `CSU_PERF_CYCLE` 与 `CSU_PERF_PIPE_BUSY0..4` 逐点实测采集**（负载由 `test_ca_model.py` 同源确定性权重经当前编译器重新编译，严禁手填数字；CA 校准参数 `PRESET_ITER1_RTL_CALIBRATED` 保持冻结零改动）；5 组模型全部满足 0-ULP Bit-Exact：`PV == Sim(K0=8) == Sim(K0=2) == eval_graph_int8` 且 `axi_violations == 0`。其中 `mlp_64x192x192_res` 由前序 `(64, 64, 192)` `n_chunks = 3` 单槽串行升级为 `(64, 48, 192)` `n_chunks = 4` `A-stationary` + **跨 Tile 双槽乒乓重叠**（交替使用 `ACC Bank 0/1` 及 `BG1 B / BG2 Out / BG3 Aux` Ping-Pong 槽位），RTL 总周期由 `25,897 / 36,450` 拍进一步骤降至 **`21,032 / 29,199` 拍（再降 `-18.8% / -19.9%`；较 Wave 2A 原始 `29,771 / 41,863` 累计降 `-29.4% / -30.3%`）**，CA 同步精准追踪至 **`20,185 / 28,649` 拍（误差 `-4.03% / -1.88%`）**；其余 4 组单 Tile 负载编译产物与 RTL 实测周期逐拍不变。)*

**表 2-3：10 组真实编译 `.onnx → .npub` 2-Layer INT8 MLP 双配置盲测校准表**

| 真实编译 `.onnx → .npub` 负载 | SKU (`PHYS_K0`) | RTL `CSU_PERF_CYCLE` | CA `total_cycles` | 总周期误差 | 门禁 (`<15%`) | RTL `PIPE_BUSY[0..4]` | CA `PIPE_BUSY[0..4]` | `MFU_eff` | L1 冲突率 | 瓶颈归因 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mlp_16x64x64_res`** *(Iter-1 锚定对齐)* | `GEN1_4T (8)` | `1,803` | `1,695` | **`-5.99%`** | **PASS** | `(1068, 179, 174, 706, 0)` | `(1064, 179, 168, 706, 0)` | `3.78%` | `0.00%` | `AXI_LATENCY_BOUND` |
| **`mlp_16x64x64_res`** *(Iter-1 锚定对齐)* | `KV260_K2 (2)` | `2,297` | `2,183` | **`-4.96%`** | **PASS** | `(1420, 243, 324, 706, 0)` | `(1430, 243, 312, 706, 0)` | `11.73%` | `0.00%` | `AXI_LATENCY_BOUND` |
| **`mlp_13x48x48_tail`** *(Iter-1 锚定尾块)* | `GEN1_4T (8)` | `1,143` | `1,038` | **`-9.19%`** | **PASS** | `(531, 146, 113, 458, 0)` | `(531, 146, 110, 458, 0)` | `1.88%` | `0.00%` | `AXI_LATENCY_BOUND` |
| **`mlp_13x48x48_tail`** *(Iter-1 锚定尾块)* | `KV260_K2 (2)` | `1,334` | `1,253` | **`-6.07%`** | **PASS** | `(673, 172, 154, 458, 0)` | `(687, 198, 148, 458, 0)` | `6.23%` | `0.00%` | `AXI_LATENCY_BOUND` |
| `mlp_13x37x53_postrelu` *(奇异尾块+PostReLU)* | `GEN1_4T (8)` | `1,238` | `1,125` | **`-9.13%`** | **PASS** | `(643, 162, 152, 506, 0)` | `(643, 146, 147, 506, 0)` | `2.29%` | `0.00%` | `AXI_LATENCY_BOUND` |
| `mlp_13x37x53_postrelu` *(奇异尾块+PostReLU)* | `KV260_K2 (2)` | `1,541` | `1,427` | **`-7.40%`** | **PASS** | `(842, 206, 222, 506, 0)` | `(854, 198, 212, 506, 0)` | `7.21%` | `0.00%` | `AXI_LATENCY_BOUND` |
| `mlp_32x128x128_res` *(中等规模)* | `GEN1_4T (8)` | `6,404` | `6,259` | **`-2.26%`** | **PASS** | `(3808, 675, 676, 2690, 0)` | `(3792, 675, 616, 2690, 0)` | `8.18%` | `0.00%` | `AXI_LATENCY_BOUND` |
| `mlp_32x128x128_res` *(中等规模)* | `KV260_K2 (2)` | `9,214` | `9,038` | **`-1.91%`** | **PASS** | `(5152, 931, 2212, 2690, 0)` | `(5149, 931, 2152, 2690, 0)` | `22.66%` | `0.00%` | `AXI_LATENCY_BOUND` |
| `mlp_64x192x192_res` *(大块多 Tile 乒乓)* | `GEN1_4T (8)` | `21,032` | `20,185` | **`-4.03%`** | **PASS** | `(10501, 5656, 13408, 7884, 0)` | `(10518, 5656, 12848, 7880, 0)` | `11.41%` | `0.00%` | **`COMPUTE_BOUND`** |
| `mlp_64x192x192_res` *(大块多 Tile 乒乓)* | `KV260_K2 (2)` | `29,199` | `28,649` | **`-1.88%`** | **PASS** | `(13942, 6680, 20208, 7881, 0)` | `(14008, 7704, 19760, 7880, 0)` | `32.17%` | `0.00%` | **`COMPUTE_BOUND`** |

---

## 三、 核心结论：精度闭环、双配置缩放与 PPA 差距剖析

1. **全量校准 100% 达标（24 / 24 PASS）**：
   - 全 24 个校验点（7 合成微基准 + 5 真实编译 `.onnx → .npub` 2-Layer MLP × `K0=8 / K0=2`）**100% 通过 `< 15%` 误差门禁**；
   - **最大绝对误差 = `9.19%`**（小尾块 `mlp_13x48x48_tail`），**全 24 点平均绝对误差 = `2.75%`**（14 个合成微基准绝对误差之和 `13.17` 加 10 个真实 MLP 点之和 `52.82`，除以 `24` 得 `2.7498%`），中等及大块真实 MLP 误差全部收敛至 **`1.88%–4.03%`**；
   - 在 `GEN1_4T (K0=8)` 上，`TMA_ST`（含 `mlp_64x192x192_res` 的 `5,656` 拍）与 `PPU`（差异 `0–4` 拍，`< 0.05%`）高度逐拍吻合；`mlp_64x192x192_res` 在 `K2` 上 `TMA_ST` 出现 `6,680` vs `7,704` 拍微差源于 `n_tile = 48 B` 在 128-bit 总线上为 3 beats/row 而 CA `tma_st_serial_per_line` 按整 2×32B Line 保守估算（因 `COMPUTE_BOUND` 且与 `MXU/PPU` 并发掩盖，对总周期仅影响 `-1.88%`）；其余 `-1.9% ~ -9.2%` 负偏差源于 RTL `core_frontend` 中途流式 IFETCH 抢占共享 AXI 读通道与事件唤醒 1–2 拍寄存器同步延迟（完全属于良性可控范围，严禁过拟合打补丁）。
2. **双配置缩放不变量（`KV260_ITER1_K2` vs. `GEN1_4T`）高度精确**：

**表 3-1：`KV260_ITER1_K2` 相对 `GEN1_4T` 的双配置周期缩放比实测对照表**

| 真实编译负载 | RTL 实测 `K2/K8` | CA 预测 `K2/K8` | 缩放比偏差 | 关键物理现象 |
| :--- | :---: | :---: | :---: | :--- |
| `mlp_16x64x64_res` | `1.274×` | `1.288×` | `+1.1%` | 同一 `.npub` 零修改运行；指令数/L1行数/AXI字节/MAC数 100% 守恒 |
| `mlp_13x48x48_tail` | `1.167×` | `1.207×` | `+3.4%` | 非对齐尾块 `PPU`（458 拍）占比高，缓冲了 K-折叠增幅 |
| `mlp_13x37x53_postrelu` | `1.245×` | `1.268×` | `+1.9%` | 含独立 Post-ReLU 算子 |
| `mlp_32x128x128_res` | `1.439×` | `1.444×` | **`+0.4%`** | 大规模 Tile 缩放比近乎精确 |
| `mlp_64x192x192_res` | `1.388×` | `1.419×` | **`+2.2%`** | **A-stationary + 跨 Tile 双槽乒乓使 `K8/K2` 均进入高效 `COMPUTE_BOUND`**：`TMA_LD ‖ MXU ‖ PPU ‖ TMA_ST` 跨块重叠将总周期再压 ~20%，CA `MFU_eff` 跃升至 `11.41% (K8) / 32.17% (K2)` |

3. **L1 块分区零冲突验证**：
   - 经 `@sw-compiler` 块分区 Bank-Group 分配器（`BG0=A, BG1=B, BG2=Out, BG3=Aux`）编译出的 5 个真实 `.npub` 负载（含启用跨 Tile 乒乓的 `mlp_64x192x192_res`），在 `CA Model` 16-Bank 冲突模型下 **全部实现 `0.00%` L1 Bank 冲突率**（远优于 Iter-2A `<5%` 视觉红线）。
4. **Iter-1 实测 RTL vs. 4T 满血流水目标 PPA 差距定量拆解（`GEN1_4T`, `PHYS_K0=8`）**：

**表 3-2：Iter-1 实测 RTL 与 4T 满血流水目标 / LPDDR5-5500 的 PPA 差距拆解表（`GEN1_4T`）**

| 真实编译负载 | Iter-1 实测 RTL (`K8`) | 4T 满血流水目标 (`PRESET_ITER1_VERILATOR`) | 潜在加速比 | Iter-1 `MFU_eff` → 目标 `MFU_eff` | Iter-1 实测 AXI 有效带宽 | 4T LPDDR5-5500 (`100 cyc` 延迟) 预估 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mlp_16x64x64_res` | `1,803 cyc` | `616 cyc` | **`2.93×`** | `3.55% → 10.39%` | `7.57 GB/s` | `1,627 cyc` |
| `mlp_13x48x48_tail` | `1,143 cyc` | `362 cyc` | **`3.16×`** | `1.71% → 5.39%` | `5.90 GB/s` | `1,399 cyc` |
| `mlp_32x128x128_res` | `6,404 cyc` | `2,178 cyc` | **`2.94×`** | `8.00% → 23.51%` | `7.61 GB/s` | `2,923 cyc` |
| `mlp_64x192x192_res` | `21,032 cyc` | `5,473 cyc` | **`3.84×`** | `10.95% → 42.10%` | `6.96 GB/s` | `9,422 cyc` |

> **关键发现**：Iter-1 RTL 圆满达成“功能 0-ULP Bit-Exact + 0 Latch + 0 AXI 违规 + 首次 KV260 冒烟”MVP 目标；在合入 `3.2b` 方案 1 调度优化后，`mlp_64x192x192_res` 在 4T 满血流水目标下的 `MFU_eff` 已跃升至 **`42.10%`**。但当前 4 大执行引擎采用保守串行 FSM，导致实际性能距离 4T 满血流水目标尚有 **`2.9×–3.8×` 提升空间**，且实测 AXI 有效带宽仅 `5.9–7.6 GB/s`（相对 4T 单口峰值 `32 GB/s` 利用率 `< 24%`）。在进入 Iter-2A（YOLOv8s，目标 `MFU ≥ 55%`）前必须按下列优先级逐项消解！

---

## 四、 面向 Iter-2A / Iter-2B 的量化优化派单（PPA Guardian Tickets）

**表 4-1：面向 Iter-2A / Iter-2B 的 PPA 量化优化派单清单**

| 优化单编号 | 责任席位 | 根因定位（Iter-1 实测证据） | 量化优化目标与预期收益 | 目标迭代 |
| :--- | :---: | :--- | :--- | :---: |
| **`OPT-I2-01`** | `2.1 TMA` | `TMA_LD` 为单在途突发（`outstanding=1`）且 `LD_WR_L1` 与 `LD_R_BEAT` 串行（实测 `2.13 cyc/beat`），`mlp_32x128x128` 耗时 `3,792 cyc`（占总周期 59%） | 启用 16-deep `AXI Outstanding` 流水发射 + 64B 写缓冲与 `R` 通道完全重叠（目标 `1.05 cyc/beat`），预计单算子提速 **`~1.8×–2.1×`** | **Iter-2A（P0）** |
| **`OPT-I2-02`** | `2.1 PPU` | `PPU_STORE` 为逐行 4–6 拍串行 FSM（无残差 `4 cyc/row`、含残差 `6 cyc/row`），`mlp_32x128x128` 耗时 `2,690 cyc`（占总周期 42%） | 落地 3 级真流水线（`ACC_RD ‖ RES_RD ‖ S1/S2 ‖ L1_WR` = **`1 cyc/row`**），预计 PPU 耗时直降 **`4×–6×`** | **Iter-2A（P0）** |
| **`OPT-I2-03`** | `2.1 TMA` | `TMA_ST` 按 32B Line 逐行串行 `L1_RD → AW → W → BRESP`（K8 `5 cyc/line`、K2 `7 cyc/line`），`16 KB` 写出耗时 `2,564 cyc` | 改为 16-beat 长突发流式写出 + 多在途 `BRESP` 隐藏（目标 `1.1 cyc/beat`），写回耗时直降 **`4×–5×`** | **Iter-2A（P1）** |
| **`OPT-I2-04`** | `2.1 MXU` | `K_tiles > 16`（`a_row_lines > 4`）触发 `ibuf_a` 慢模式（1 line/cyc 反复重载），`64×256×64` 耗时暴涨至 `2,946 cyc`（相对 534 cyc 慢 `5.5×`） | 升级 `IBUF_A` 双缓冲流式预取，消除 `K_tiles > 16` 性能悬崖（支撑 YOLOv8s `C=256/512` 与 Qwen-3B `D=2048` 达标 `MFU ≥ 55%`） | **Iter-2A / 2B（P0）** |
| **`OPT-I2-05`** | `2.1 VEC` | `VEC_*` 逐块 6 拍串行 FSM（`RD0/RD1/EXEC/WR` 未流水），未来 Softmax/RMSNorm/DWConv 易成阿姆达尔瓶颈 | 升级 2 级流水 SIMD（`16 elems/cyc` 稳态吞吐），耗时直降 **`~5×`** | **Iter-2A（P1）** |
| **`OPT-I2-06`** | `3.2b 编译器` | 方案 1 已交付 `A/B-stationary` 与跨 Tile 乒乓（使 `mlp_64x192x192_res` 再降 ~20%）；但当前 `K_t=192`（`24 K_tiles > 16`）仍触发 Iter-1 硬件 `ibuf_a` 慢模式，且 `n_tile=48` 非 32B 对齐微增写回拍数 | 配合 `OPT-I2-04`（或 Iter-1 过渡期感知 `k_t <= 16` 门限），并探索 32B 对齐 `N_t` 与 `k_chunks >= 2` 块内乒乓进一步冲刺 `MFU ≥ 55%` | **Iter-2A（P1）** |
