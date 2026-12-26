# 5. FPGA 仿真与上板总设计（AMD Kria KV260）

[TOC]

Status: **L1 FPGA Bring-Up Master / 芯片团队 `2.3` 唯一主笔，`2.2 / 1.2 / 3.3 / 4.4` 会签**
Scope: 全目标统一覆盖 **`KV260_ITER1_K2`**（`PHYS_K0=2 @ 100 MHz`，`G2-Board` 实板冒烟）与 **`KV260_ITER3A_K4`**（`PHYS_K0=4 @ 150–200 MHz`，`G4` 双模态终验），并同步冻结 **`Phase 2A-2`** 视觉引擎扩展对 `XCK26` 的分布式 RAM 映射约束（`4 KB LUT_SRAM` 强制 `~600 LUTM, 0 BRAM36`）、增量资源与 `WNS` 时序预算及 `CSU_CAP_MASK_LO = 32'h0000_0021` 板级冒烟校验项。本 L1 总设聚焦**跨平台同源折叠机理、三阶段路线权衡、KV260 物理边界与诚实带宽预算、选板对比及 FPGA 域总体签核风险版图**；具体 Vivado Tcl/XDC 约束脚本、设备树 `.dtsi` 源码、自动化冒烟脚本与客户/FAE 逐步操作手册由下游 L3 **[5.1 KV260 物理实现与客户/FAE 上板详设](../fpga/kv260/kv260_bringup_lld.md)** 唯一承载，本篇严禁跨层重复抄写。
Master Navigation: [0. 项目管理](project_plan.md) · [1. 架构设计](architecture_rationale_4t_20t.md) · [2. 芯片设计](chip_design_master.md) · [3. 软件设计](software_design_master.md) · [4. 测试设计](test_design_master.md) · **5. FPGA 上板（本页）** · [附录：术语表](glossary.md)

---

## 1. FPGA 原型定位、同源折叠机理与三阶段推进路线

### 1.1 为什么必须用真实 FPGA 补齐仿真盲区（边界与 Non-Goals）

在端侧 NPU 研发中，软件功能黄金模型（`PV Model`）与 Verilator 周期仿真固然能以高吞吐验证 64-bit ISA 算术与五管道并发，但在没有真实硅片与嵌入式 Linux 内核参与的仿真环境里，仍有四类系统级物理风险无法被彻底证伪：
1. **非一致性异构 DMA 缓存污染**：真实 ARM Cortex-A53 具备 `64 B` Cache Line 的 L1/L2 D-Cache，若主机驱动在敲击门铃前后遗漏显式刷缓存或误用特权指令，仿真 100% 全绿的模型在实板上会静默读出旧缓存脏数据或触发用户态 `SIGILL`；
2. **48-bit 高物理地址跨段寻址**：Zynq UltraScale+ MPSoC 将板载 `4 GB` DDR4 物理拆分为低 `2 GB` 与突破 32-bit 上限的高 `2 GB`（`0x0008_0000_0000` 起），任何总线桥或地址截断缺陷都会在真实 Linux CMA 分配落入高段时暴露；
3. **真实硬件电平中断与排空竞态**：GICv2 高电平敏感中断（Level-High）的屏蔽/唤醒/RW1C 清灯次序，以及故障软复位时 `HP0` 在途突发能否安全抽干而不锁死整颗 SoC 互连；
4. **真实综合原语映射、跨时钟域与热功耗收敛**：`mac_pe` 是否 100% 吸收进硬核 `DSP48E2`、`256 KB L1 + 32 KB ACC` 是否 100% 落入块存储原语而零触发器退化，以及在真实布线延迟下的 `WNS ≥ 0` 时序与功耗热预算。

- **本域输入与输出契约**：唯一上游硬件输入为 [架构参数化规格](chip_parameterized_spec.md)（[`arch/configs/npu_sku_params.jsonc`](../arch/configs/npu_sku_params.jsonc)）、[2. 芯片设计](chip_design_master.md) 与 [L2 核内全局 Pinlist](../rtl/docs/p1_mas_pinlist.md) 锁定的同源 `rtl/` 源码，软件输入为 [3. 软件设计](software_design_master.md) 与 [3.3 Runtime/HAL 详设](../sw/runtime/docs/p1_runtime_hal_lld.md) 冻结的 `.npub` 镜像与 `LinuxUioBackend`；本域输出面向 AMD Kria KV260 的零分叉物理实现包（`.bit.bin / .dtbo / shell.json`）、Vivado 物理签核证据及与 `PV / Verilator` 逐字节 `0-ULP` 比对的实板验收结论。
- **明确不承担的边界（Non-Goals）**：
  1. **不追求媲美量产 ASIC 的绝对吞吐**：KV260 仅有 `1.6–6.4 GB/s` PL 端口峰值带宽与 `4 GB` 共享 DDR4，其核心使命是真实硅片功能、物理可实现性与驱动/Cache 闭环验证，而非在单块评估板上替代 `32 GB/s` LPDDR5 的 `Gen-1 4T` 量产芯片；
  2. **绝不维护分叉 RTL 或重编 `.npub`**：严禁为迁就 FPGA 时序或资源私改核内 RTL 接口、裁切 `M0×N0 = 16×16` 或 `256 KB` L1 容量，导致同一份 `.npub` 无法跨 `GEN1_4T` 与 `KV260` 零修改运行；
  3. **首期不自研树外内核态驱动（`.ko`）**：板端采用主线 `uio_pdrv_genirq` + `u-dma-buf` CMA 池锤炼纯 C `NpuHal` 8 原语，多租户 IOMMU / Linux `drivers/accel/` DRM 内核驱动留待量产芯片阶段无痛切换。

**表 1-1：本篇核心物理与上板最小术语表（首次引入机制将于正文当场展开）**

| 术语 / 缩写 | 物理含义与在本系统中的工程职责 |
| :--- | :--- |
| **`PS` / `PL`** | Zynq UltraScale+ 单颗芯片内的出厂固化 ARM 处理器系统（Processing System，运行 Ubuntu 与硬核 DDR4 控制器）与可编程逻辑门阵列（Programmable Logic，烧录 `.bit.bin` 后承载自研 NPU） |
| **`PHYS_K0`** | 编译期静态折叠参数（`∈ {8, 4, 2}`），仅折叠 `MXU` 内积归约物理并行度而不改变逻辑微块 `16×8×16` 与 `.npub` 编码 |
| **`CMA` / `udmabuf0`** | Linux 连续物理内存分配器（Contiguous Memory Allocator）及用户态连续物理内存池，为无片上 SMMU 的 `TMA` 提供 48-bit 连续 DMA 地址 |
| **`UIO` (`/dev/uio0`)** | Linux 通用用户态 I/O 驱动框架，将 PL 侧 `64 KB` MMIO 控制窗口与 GIC 硬件中断安全暴露给用户态 `LinuxUioBackend` |
| **非一致性 DMA** | 绕过 ARM CCI-400 硬件缓存侦听直连 DDR4 控制器的高速总线通路（如 `S_AXI_HP0_FPD`），依赖驱动在门铃前后显式维护 CPU D-Cache |
| **`WNS` / `TNS`** | 静态时序分析最差建立时间裕量（Worst Negative Slack）与总负裕量（Total Negative Slack），硬件签核硬要求 `WNS ≥ 0 ns, TNS = 0 ns` |
| **`LUTM`** | AMD UltraScale+ 可配置为分布式随机存储器（Distributed RAM，如 `RAM32M16`）的存储型查找表资源，用于映射浅深度宽位宽小缓冲以节省 `BRAM36` |

---

### 1.2 业界 FPGA 原型缩比路线权衡与量化反转条件

`Gen-1 4T` 单核满宽阵列为 `M0×K0×N0 = 16×8×16`（`2,048` INT8 MAC）配 `256 KB` 16-Bank L1 与 `32 KB` 双体 `ACC`，而入门级 AMD Kria KV260（`XCK26`）全片仅有 **`1,248` 颗 `DSP48E2`** 与 `117.1K` 6-LUT。面对“芯片满宽算力超出评估板 DSP 上限 `64%`”的硬约束，业界存在四类典型应对路线，其工程代价与结论反转边界如下表所示。

**表 1-2：大容量端侧 NPU 在 FPGA 原型上的四类缩比路线对比与量化反转条件**

| 缩比路线 | 实现方式与软硬件影响 | 资源占用与采购成本 | 核心隐患与结论反转条件（何时切换至该路线） |
| :--- | :--- | :--- | :--- |
| **路线 A：缩小空间输出维 `M0×N0` 与砍半 `L1`** | 改为 `8×8×8` + `64 KB L1` 硬塞进小 FPGA | LUT / DSP / BRAM 均减半；板卡 `< \$300` | **软硬彻底分叉（淘汰）**：6D 分形权重、32 行 `ACC` 步长与 `4-BG` 译码全部失效，需维护双套编译器与 `.npub`，失去流片保真度；仅当项目放弃软硬同源验证、仅做局部电路教学演示时才可考虑 |
| **路线 B：1 颗 `DSP48E2` 双 INT8 打包（SIMD Packing）** | 用 UltraScale+ `27×18` 乘法器拼凑双路 INT8 MAC 硬塞 `2,048` MAC | 勉强塞入 `1,024+` DSP（`>85%`），额外增加纠偏与解包 LUT | **污染 ASIC 纯净 RTL（首期淘汰）**：需重写 `MXU` 算术核引入符号位串扰风险，且无法平滑兼容后续 `FP16/BF16` 混合精度通路；仅在 `PHYS_K0=4` 实板布局拥塞突破 `90%` DSP 红线时作为可选编译开关评估 |
| **路线 C：采购企业级超大型原型机（VU19P / HAPS）** | 全尺寸不折叠直接综合 `2,048` MAC 甚至 4 核 `20T` 集群 | 单台设备 **`\$30,000 – \$150,000+`** 且无内置硬核 ARM PS | **性价比与桌面敏捷性反转**：若项目进入 `Gen-2 20T` 四核集群流片前夕，需要单板原尺寸验证 `4×Core + 2 MB Shared L2 + 广播 NoC` 真实多核拥塞且原型预算 `> \$30,000`，则应从 KV260 切换至企业级大型 FPGA 原型平台 |
| **路线 D（我方选型）：锁死 `M0×N0=16×16` 与 `256 KB L1` 完整配置，仅折内积维 `PHYS_K0 ∈ {2, 4}`** | 顶层单参数静态折叠内积归约深度，核内 `mxu_top` 状态机自动按 `F_K = 8 / PHYS_K0` 拍完成同一逻辑微块 | **`\$249` KV260**：`K0=2` 占 **43.6% DSP / 30.3% LUT / 62.5% BRAM**；`K0=4` 占 **85.9% DSP / 47.1% LUT** | **零 RTL 分叉 + `.npub` 100% 零重编 `0-ULP` 通用**：若后续单块 `XCK26` 在 `Iter-3A` 叠加全量混合精度后 LUT 实测突破 `70%` 或无法满足 `≥ 150 MHz` 时序收敛，则触发切换至 `XCZU7EV`（ZCU106）或启用显式 DSP 双打包 |

---

### 1.3 同一套 RTL 的 `PHYS_K0` 折叠与 XCK26 原语映射机理

为什么只折叠内积维 `PHYS_K0` 就能实现 `4T ASIC` 与 `KV260 FPGA` 共用同一份可综合 RTL 且 `.npub` 二进制零修改？同时，为什么 `256 KB` 16-Bank L1 在 `XCK26` 上应当精确落入 `BRAM36` 而非直觉中容量更大的 `URAM288`？**图 1-1** 按“原始痛点 → 核心破局机制 → XCK26 物理原语闭环”三步拆解了这两条底层物理约束。

![同源 RTL 的 PHYS_K0 时分折叠与 XCK26 物理原语映射闭环](assets/fpga_phys_k0_folding_mapping.svg)

**图 1-1：同源 RTL 的 `PHYS_K0` K 维时分折叠机理、3 级 `mac_pe` DSP 吸收与 XCK26 物理原语精确映射闭环**

对照 **图 1-1** 左、中、右三栏，核心物理因果链如下：
1. **左栏（直接照搬 4T ASIC 的三堵物理墙）**：
   - **DSP 溢出墙**：满宽 `16×8×16` 需要 `2,048` 颗乘加器，直接达到 `XCK26` 全部 `1,248` 颗硬核 `DSP48E2` 的 **`164%`**，溢出的 `800+` 颗乘加器被迫退化为软 LUT 乘法器，引爆全片 `>95%` LUT 拥塞死锁；
   - **二进制分叉墙**：若靠裁切输出面 `M0×N0` 或砍半 `L1` 腾空间，会直接破坏 `16×8×16` 6D 分形权重布局、32 行 `ACC` 步长与 `4-BG` 译码位宽，导致 FPGA 与 ASIC 彻底分叉；
   - **`URAM288` 拆深陷阱**：`256 KB` L1 物理组织为 `16` 个完全独立的单端口 Bank（每 Bank 宽 `256-bit = 32 B`、深 `512` 行 = `16 KB`）。查阅 AMD UltraScale+ `UG573` 硬件手册，每块 `URAM288`（`288 Kb`）固定为 **`4096 × 72-bit` 不可拆深扩宽**；拼 1 个 `256-bit` 宽的独立 Bank 须并联 $\lceil 256 / 72 \rceil = 4$ 块 `URAM288`（浪费 `7/8` 深度），16 个 Bank 会吃光全片 **`64 / 64 (100%)` URAM288**，造成跨列长走线恶化 `L1 Crossbar` 时序且零扩展余量。
2. **中栏（仅沿 K 维时分折叠 `PHYS_K0` 与 3 级无异步复位 `mac_pe` 吸收）**：
   - **数学结合律保证 `0-ULP` 透明**：硬件只读几何寄存器 `CSU_SKU_GEOM` 恒报逻辑规格 `0x1040_0448`（`16×8×16`、`256 KB` L1），对外契约 100% 冻结。在矩阵乘 $C[M_0, N_0] \mathrel{+}= \sum_{k=0}^{7} A[M_0, k] \times B[k, N_0]$ 中，由于整数加法严格满足结合律，`mxu_top` 在 `PHYS_K0 = 8` 时 `1` 拍并行归约 `k=0..7`；在 `PHYS_K0 = 4`（`F_K = 2`）或 `PHYS_K0 = 2`（`F_K = 4`）时，仅将同一逻辑微块自动拆为 `2` 拍或 `4` 拍依次累加进双 `1 KB` 热寄存器（`PREG + aux_reg`），写回 `32 KB` 双体 `ACC` 的 32-bit 整数和逐比特恒等。
   - **3 级无异步复位 `mac_pe` 根治 DSP 寄存器未吸收**：`mac_pe` 作为独立叶子核将乘加拆为 `S1 (AREG/BREG) → S2 (MREG) → S3 (CSA + PREG)` 三级均衡同步流水（`D_pipe = 3`，Yosys `ltp` 从 `73` 压至 `37`），且数据通路**严禁挂接异步复位**（改由带复位的控制 `valid` 链门控写使能阻断四态 `X` 态），使 Vivado 将三级流水寄存器 100% 吸收进 `DSP48E2` 硬核内部，达成零 `register not absorbed` 告警。
3. **右栏（`BRAM36` 零浪费映射与分级安全水位闭环）**：
   - 单块 `BRAM36`（`RAMB36E2`，`36 Kb`）原生支持 Simple Dual-Port **`512 × 72-bit`** 模式：拼 1 个 `512 × 256-bit` L1 Bank 恰好严丝合缝消耗 `4` 块 `BRAM36`（零深度浪费），`16` 个 Bank 仅占 **`64 / 144 BRAM36 (44.4%)`**；叠加 `32 KB` 双体 `ACC`（`16 BRAM36`）与 `InstFIFO / IBUF / ScalarRF / PPU-LUT / AXI FIFO`（`10 BRAM36`），`Iter-1` 单口配置合计 **`90 / 144 BRAM36 (62.5% ≤ 75%)`**（`Iter-3A` 启用双口 AXI 后扩至 **`92 / 144 BRAM36 (63.9%)`**，与表 4-3 闭合），并将全部 **`64 块 URAM288 (0%)`** 完整留空用于未来 `Shared L2` 扩展。
   - 算力资源按折叠档位实施分级门禁：`KV260_ITER1_K2` 占 `544 / 1,248 DSP (43.6% ≤ 60%)` 与 `~30.3% LUT`；`KV260_ITER3A_K4` 占 `1,072 / 1,248 DSP (85.9% ≤ 90%，配合 PCOUT→PCIN 级联)` 与 `~47.1% LUT`，全片 LUT 远低于 `70%` 拥塞红线。

> **跨 SKU 折叠与零重编数值核账（参数溯源 `arch/configs/npu_sku_params.jsonc` 与 `p1_mas_pinlist.md §3.4`）**：
> 1. **单条 `MXU_GEMM (M_t=64, K_t=64, N_t=64)` 折叠拍数推演**：对应 `(m_t, k_t, n_t) = (4, 8, 4)` 共 $N_{\text{out}} = 16$ 个输出微块（`acc_en=0`）。代入无冲突闭式周期方程（首块预热 $T_{\text{start}}=4$，折叠比 $F_K = 8 / \text{PHYS\_K0}$，单块计算 $T_{\text{comp}} = 8 F_K$，后台 `512-bit ACC` 刷写下限 `16` 拍，末块刷回排空 $16 + D_{\text{pipe}}(3) + 2 = 21$ 拍）：
>    - **`GEN1_4T (PHYS_K0=8, F_K=1)`**：$T_{\text{comp}} = 8$ 拍（受后台 16 拍 `ACC` 刷写主导），总计 $4 + 8 + 15 \times \max(8, 16) + 21 = \mathbf{273\text{ cyc}}$；
>    - **`KV260_ITER3A_K4 (PHYS_K0=4, F_K=2)`**：$T_{\text{comp}} = 16$ 拍（恰好追平 16 拍 `ACC` 刷写窗口），总计 $4 + 16 + 15 \times \max(16, 16) + 21 = \mathbf{281\text{ cyc}}$——**DSP 砍半但该算子总拍数仅增 `2.9%`**；
>    - **`KV260_ITER1_K2 (PHYS_K0=2, F_K=4)`**：$T_{\text{comp}} = 32$ 拍，总计 $4 + 32 + 15 \times \max(32, 16) + 21 = \mathbf{537\text{ cyc}}$，三者输出逐比特 `0-ULP` 全等。
> 2. **整网镜像 `mlp2_16x64x64_res.npub` 零重编逐字节比对实测**：同一份 `9,920 B` 离线镜像（`per_channel`：`128 B Header + 528 B Cmd[66条] + 48 B Pad + 9,216 B Weight`，双 CRC32 `0x948a92c0 / 0xad8a9078`）不改一字节直接送入仿真与折叠配置：`GEN1_4T (PHYS_K0=8)` 实测 **`1,799 cyc`**，`KV260_ITER1_K2 (PHYS_K0=2)` 实测 **`2,296 cyc`**（`@ 100 MHz = 22.96 μs`），与独立黄金模型 `PVBackend` 保持 **`0-ULP` 零字节差异**。

---

### 1.4 三阶段推进策略（仿真 → 综合 → 上板）权衡与反转条件

直接拿未经全覆盖仿真与综合审计的 RTL 进 Vivado 跑 20–40 分钟布局布线、甚至在首次上板时一步到位冲刺 `PHYS_K0=4 @ 200 MHz` 异频双时钟，会将“RTL 算术 Bug、AXI 4KB 越界、UIO/Cache 驱动失配、CDC 亚稳态、高密度布线拥塞”五类问题耦合在同一块黑盒板卡上，排障周期动辄数周。反之，若上板停留在 `100 MHz` 单时钟冒烟不再演进，则无法提前暴露高频下 `16-Bank L1 Crossbar` 与 `PPU` 的真实布线关键路径。

因此，本域确立 **“本地开源秒级仿真闭环（`G2-Sim`）→ x86 Vivado 批处理两阶段收敛出流 → KV260 实板递进核销（`G2-Board → G4`）”** 的正交解耦路线：
- **阶段正交解耦**：`Iter-1` 锁定 `KV260_ITER1_K2`（`PHYS_K0=2 @ 100 MHz` 单时钟、`ASYNC_AXI_CDC=0`、单口 `HP0`），以 `>55%` DSP 余量与 `10.0 ns` 宽松周期一次过时序，专项攻克 PS–PL 控制面、48-bit 分段 DDR4、EL0 Cache 同步与 GIC 中断全链路；待 `Gen-1` 全量 35 条 ISA 在 `Iter-2B` 冻结后，`Iter-3A` 切换 `KV260_ITER3A_K4`（`PHYS_K0=4 @ 150–200 MHz`、`ASYNC_AXI_CDC=1`、双口 `HP0 + HP1`），专项攻克高密度 DSP 布局、异步双时钟 CDC 与高频时序收敛。
- **可量化路线反转条件**：① 若团队后续配备 `≥ 32` 核专属 x86 Vivado 夜间构建机且单轮迭代增量综合压缩至 `< 8 min`，可将 `xsim` 四态抽查前移至每晚 CI 同步跑通；② 若 `Iter-3A` 启用 `KV260_ITER3A_K4` 后在 `Performance_ExplorePostRoutePhysOpt` 下仍无法在 `150 MHz` 达成 `WNS ≥ 0`（或 DSP 拥塞超 `90%`），则立即触发预案：开启 `PCOUT→PCIN` 区域 Pblock 约束或切换为 `KV260_DSP_DUAL_PACK` / 升迁 `XCZU7EV`。

**表 1-3：本地仿真闭环 vs. x86 Vivado 批处理综合 vs. KV260 实板核销分工与准出门禁**

| 工程阶段 | 运行宿主机环境 | 核心工具链与验证底座 | 关键交付产物与硬性准出门禁 |
| :--- | :--- | :--- | :--- |
| **阶段 1：本地仿真与综合闭环（`G2-Sim` · 已达成）** | Apple Silicon macOS / Linux | `Verilator`（纯 C++17 `npu_sim_bridge` + 内联 8 规则 `Axi4ProtocolChecker`）+ `Yosys 0.71` + `Python unittest` | `run_all_tests.py` **232/232 PASS**、`0 $_DLATCH`、`0` 条 `Replacing memory` 告警、`K0=8/2` 跨配置 `0-ULP`、`npu_kv260_top` 顶层连线与 `ltp` 深度审计通过 |
| **阶段 2：Vivado 批处理综合与出流（`GATE-FPGA-04`）** | x86_64 Linux 主机 / 云主机 | Vivado ML Standard（免费原生支持 `XCK26`）无头批处理 + `xsim` 四态抽查（Release / Debug ILA 双构建隔离） | `.bit.bin` + `.dtbo` + `shell.json`；`WNS ≥ 0 / TNS = 0 / WHS ≥ 0`；4 项物理硬断言全绿（XDC 零漏匹配、DSP 达标且 `0` 未吸收、L1/ACC 零 FF 退化、`report_cdc/methodology` 0 严重告警、功耗 `≤ 15.0 W / Tj ≤ 85.0 °C`） |
| **阶段 3：KV260 实板核销（`G2-Board` / `G4`）** | AMD Kria KV260（Ubuntu 22.04 + UIO + `udmabuf0`） | `xmutil loadapp` 动态 Overlay + 板端纯 C `libnpu_runtime_kv260`（`LinuxUioBackend`）+ `npu_mlp_smoke` | 实测 `/dev/uio0` 电平中断、48-bit 高段 CMA 寻址、EL0 Cache 毒化清洗与两阶段排空软复位，达 **`LinuxUioBackend == PVBackend` 逐字节 `0-ULP`** |

---

### 1.5 `Phase 2A-2` 视觉引擎 KV260 映射约束与增量资源/时序预算

在 `Phase 2A-1` 实测闭环底座（`GEN1_4T` Yosys 实测 `~1,618.9 kGE`、`28×$mem_v2 = 297 KB`、`npu_top ltp = 120`）之上，`Phase 2A-2` 增量激活视觉 CNN 全通路（`TMA_LOAD_IM2COL`、`TMA_RESIZE`、`VEC_FMA`、`VEC_CAST`、`VEC_SFU` 与 `PPU FP16 (0x8)` 出站，对齐 [2. 芯片设计 §3.3](chip_design_master.md) 与 [L2 Pinlist §3.9](../rtl/docs/p1_mas_pinlist.md)）。为避免浅深度宽位宽查找表吞噬 `XCK26` 有限的块存储配额或新算术通路击穿高频时序，本节冻结两项 KV260 物理映射硬约束与分模块资源/时序预算。

1. **`4 KB LUT_SRAM`（`8 × 16×256b`）KV260 强制分布式 RAM 约束**：
   - `Phase 2A-2` 一次落盘的 `4 KB LUT_SRAM`（地址窗口 `0xE000–0xE07F`）由 `8` 个独立 Bank 组成，单 Bank 物理规格为 **`16 行 × 256-bit`**（`512 B`），在 ASIC 侧推断为 `8` 块 `$mem_v2` 同步宏。但在 `XCK26` 上，单块 `BRAM36`（`RAMB36E2`）原生深度为 `512` 行（`512 × 72-bit`），若放任 Vivado 将浅深度 `16 × 256-bit` 数组综合为块存储，单 Bank 拼 `256-bit` 宽将消耗 `4` 块 `BRAM36`（深度利用率仅 `3.125%`），8 个 Bank 会白白吃掉 **`8` 块乃至 `32` 块 `BRAM36`**，直接威胁 `144 BRAM36` 总配额与跨列布线时序。
   - **强制物理约束**：在 KV260 实现中**严禁将 `4 KB LUT_SRAM` 综合为 `8` 块或更多 `BRAM36`**。必须在 `LUT_SRAM` 存储封装层显式添加 **`(* ram_style = "distributed" *)`**（并在 XDC 约束与综合后断言中复核 `RAM_STYLE = DISTRIBUTED`），将其强制映射至 UltraScale+ 分布式存储 **`~600 LUTM, 0 BRAM36`**，确保 `Phase 2A-2` 全核 `BRAM36` 保持**严格零增量**（维持 `Iter-1` `90 / 144` 与 `Iter-3A` `92 / 144` 水位不变，同时全片 `64` 块 `URAM288` 仍保持 `0%` 留空）。
2. **`Phase 2A-2` 视觉引擎增量资源与 `WNS` 时序预算评估**：
   - **增量资源核算**：对应 `GEN1_4T` 芯片级增量预算（`+295–410 kGE`，全片预期 `~1,920–2,030 kGE`），下表逐模块给出 `XCK26` 上的 `LUT / LUTM / DSP48E2 / BRAM36` 预估增量与全片水位汇总。全项视觉扩展总计新增约 **`+12.6K–18.8K LUT`**（含 `~600 LUTM`）、**`+0–32 DSP48E2`**（取决于 `PPU FP16 (0x8)` 与 `VEC_FMA` 乘加器是否与既有定点乘加核复用）与 **`0 BRAM36 / 0 URAM288`**。
   - **`WNS` 时序余量与收敛策略**：由于 `TMA_LOAD_IM2COL` 采用零除法器步进坐标机、`TMA_RESIZE` 采用 `16–32` 拍多周期迭代恢复除法器（`m == 0` 单拍直出）且通过 `tma_top` 内部 `Port M1` 2:1 RR 复用实现 `l1_xbar` 零新增端口、`VEC_FMA / VEC_CAST` 拆为 3 级均衡流水、`PPU FP16 (0x8)` 拆为 5 级均衡流水并采用 `int33_to_fp32_rne` 免除 64-bit 前导零计数器，全核组合深度严守 `ltp <= 120`。在 **`KV260_ITER1_K2`（`100 MHz`, `T = 10.0 ns`）** 下全片 `LUT` 仅占 `41.1%–46.4%`，预期保持 **`WNS ≥ +1.5 ~ +2.5 ns`** 宽裕余量；在 **`KV260_ITER3A_K4`（`150–200 MHz`, `T = 5.0–6.67 ns`）** 下全片 `LUT` 升至 `57.9%–63.2%`、`DSP48E2` 升至 `85.9%–88.5%`，关键路径聚焦于 `PPU FP16 (0x8)` 5 级流水、`VEC_SFU` `8-Lane 256:1` 选通及 `DSP48E2` 跨列布线，预期 `150 MHz` 可达 **`WNS ≥ +0.3 ~ +0.8 ns`**，`200 MHz` 需配合 `Performance_ExplorePostRoutePhysOpt` 与区域 `Pblock` 约束收敛 `WNS ≥ 0.000 ns`（若实测超 `70% LUT` 或 `WNS < 0`，则按 §1.2 与 §3 量化反转条件降频至 `150 MHz` 或升迁 `XCZU7EV`）。

**表 1-4：`Phase 2A-2` 视觉引擎增量模块在 KV260（`XCK26`）上的预估资源、原语映射与时序余量预算表**

| `Phase 2A-2` 视觉增量模块 | 关键微架构与物理映射约束 | 预估 LUT / LUTM 增量 | 预估 `DSP48E2` / `BRAM36` 增量 | 时序深度防线与 `WNS` 评估 |
| :--- | :--- | :---: | :---: | :--- |
| **`TMA_LOAD_IM2COL`** | 1. 零除法器步进坐标机与自动 `pad_val` 填充<br>2. 复用既有 `TMA_LD` AXI 读通道与 `Port M0` 写口 | `+1.2K–1.8K LUT`<br>`0 LUTM` | `0 DSP`<br>**`0 BRAM36`** | 无组合除法器，守住 `tma_top ltp <= 120`，不构成关键路径 |
| **`TMA_RESIZE`** | 1. `16–32` 拍多周期迭代恢复除法器（`m == 0` 单拍直出）<br>2. `tma_top` 内部 `Port M1` 2:1 RR 复用，零新增 `l1_xbar` 端口 | `+0.8K–1.4K LUT`<br>`0 LUTM` | `0 DSP`<br>**`0 BRAM36`** | 消除组合 `/` 与 `l1_xbar` 扩容拥塞，保 `l1_xbar ltp = 79` 不变 |
| **`4 KB LUT_SRAM` + `VEC_SFU` 活跃缓存** | 1. `8 × 16×256b` 强制 `(* ram_style = "distributed" *)`，严禁综合为 `≥ 8` 块 `BRAM36`<br>2. 前端 `8-Lane 256 B` 活跃缓存（切体 8 拍冷载，稳态 `8 elems/cyc`） | `+1.6K–2.6K LUT`<br>**`~600 LUTM`** | `0 DSP`<br>**`0 BRAM36`** | 规避 16-Lane `256:1` 选通拥塞，高频下对 `8-Lane` 选通树施局部布局约束 |
| **`VEC_FMA / VEC_CAST`** | 1. 3 级均衡 `valid/ready` 流水（`S1` 解包/部分积 → `S2` 64b 累加/规约 → `S3` 舍入写回）<br>2. 覆盖 `{INT8, UINT8, INT16, INT32, FP16}` `5×5` 互转 | `+4.5K–6.5K LUT`<br>`0 LUTM` | `+0–16 DSP`<br>**`0 BRAM36`** | 3 级拆拍守住 `vector_top ltp <= 120`，优先复用既有 `VEC_MUL` DSP |
| **`PPU FP16 (0x8)` 出站流水** | 1. 5 级均衡流水，内部 `int33_to_fp32_rne` 免除 64-bit LZC<br>2. 经 `M6` 按 `32 B` 整行 `WSTRB = 32'hFFFF_FFFF` 写回（`II = 1`） | `+4.5K–6.5K LUT`<br>`0 LUTM` | `+0–16 DSP`<br>**`0 BRAM36`** | 5 级拆拍守住 `ppu_top ltp <= 120`，优先复用既有 `PPU` 定点缩放 DSP |
| **`Phase 2A-2` 视觉增量小计** | **全核 `BRAM36` 与 `URAM288` 严格零增量** | **`+12.6K–18.8K LUT`**<br>**`~600 LUTM`** | **`+0–32 DSP`**<br>**`0 BRAM36 / 0 URAM`** | 对应 `GEN1_4T` `+295–410 kGE` 增量预算，全核 `ltp <= 120` |
| **叠加后全片水位（`K0=2` / `K0=4`）** | 1. `KV260_ITER1_K2` (`100 MHz`)<br>2. `KV260_ITER3A_K4` (`150–200 MHz`) | 1. `48.1K–54.3K (41.1%–46.4%)`<br>2. `67.8K–74.0K (57.9%–63.2%)` | 1. `544–576 DSP (43.6%–46.2%) / 90 BRAM36`<br>2. `1,072–1,104 DSP (85.9%–88.5%) / 92 BRAM36` | 1. `100 MHz` 预期 `WNS ≥ +1.5 ~ +2.5 ns`<br>2. `150 MHz` 预期 `WNS ≥ +0.3 ~ +0.8 ns`，`200 MHz` 靠 `PostRoutePhysOpt + Pblock` 收敛 `≥ 0` |

---

## 2. KV260 板级硬件边界、四大实板痛点与诚实物理预算

### 2.1 PS–PL 宏观硬件架构与逐框解读

**图 2-1** 给出了 AMD Kria KV260 开发板的完整板级物理视图，清晰划定了离线构建端、板载外设/供电、芯片内固化 ASIC 硬核（PS）与烧录后承载自研 NPU 的可编程逻辑（PL）四重边界。

![AMD Kria KV260 板级硬件架构：固化 ASIC (PS) + 可编程 FPGA (PL) + Vivado 部署全链路](assets/kv260_board_soc_arch.svg)

**图 2-1：AMD Kria KV260 板级硬件架构：固化 ASIC（PS）+ 可编程 FPGA（PL）+ Vivado 部署全链路**

为确保上下游软件与验证团队零猜测对齐硬件边界，以下按图面区域逐框拆解 **图 2-1** 的全部可见组件：
1. **顶部离线构建带（步骤 `1 → 4`）**：同一份 `rtl/*.sv` 源码（`PHYS_K0 = 2` 或 `4`）进入 x86 Linux Vivado 批处理流（步骤 1），经 Block Design 例化 ZynqMP PS 硬核并分配 `0xA000_0000` MMIO 窗口与 `HPM0 / HP0 / pl_ps_irq0` 连线（步骤 2），完成综合与布局布线达成 `WNS ≥ 0`（步骤 3），最终打包为 `.bit.bin + .dtbo + shell.json` 经 SCP 传至 KV260 并由 `xmutil` 动态加载（步骤 4）。
2. **左侧板载外设与供电轨（3 框）**：
   - **microSD / 千兆网口**：存放 Certified Ubuntu 22.04 LTS 镜像、Overlay 固件包与 `.npub` 模型文件，提供 SSH/SCP 远程测试入口；
   - **板载 `4 GB` 64-bit DDR4**：SOM 核心板独立物理颗粒，由 Ubuntu 操作系统内核空间与连续物理内存池（CMA / `udmabuf0`）共享，存放模型权重、输入输出激活与 `.npub` 指令流；
   - **`12V` 供电 → PMIC & 调试**：板卡开箱**不含**电源，必须自备 **`12V DC / 3A`（≥ 36 W、`5.5mm × 2.5mm` 内正外负）** 电源适配器，经板载 PMIC 独立分轨给 PS、PL 与 DDR4 供电（同时插紧 SOM 散热风扇排线），并经板载 Micro-USB（FTDI）提供 UART 控制台与 JTAG 调试。
3. **芯片左半 `PS` 固化 ASIC 硬核（不可改电路，3 大模块）**：
   - **Quad-core ARM Cortex-A53（Ubuntu Linux）**：用户态运行推理进程与 `LinuxUioBackend`（调用 `xmutil` 与 `mmap(/dev/uio0)`），内核态由 `uio_pdrv_genirq`、`u-dma-buf` CMA 与 Cache 同步框架解析 `.dtbo` 认领 `0xA000_0000` 与中断；
   - **硬核 DDR4 控制器 & GIC 中断控制器**：DDR4 控制器直连 `4 GB` 物理颗粒；GICv2 接收 PL 完成/错误中断 `SPI 89` 并唤醒阻塞在 `/dev/uio0` 上的用户线程；
   - **固化 PS–PL AXI 桥（硬件写死地址译码）**：`M_AXI_HPM0_FPD` 预留 `256 MB`（`0xA000_0000 – 0xAFFF_FFFF`）、`HPM1` 预留 `256 MB`（`0xB000_0000 – 0xBFFF_FFFF`），而 `S_AXI_HP0_FPD`（Iter-3A 扩展 `HP0 + HP1`）作为 PL DMA 从口直通全部 `4 GB` DDR4（不受 `HPM0` `256 MB` 窗口限制）。
4. **PS ↔ PL 四组跨边界物理通道**：
   - **控制面 `AXI4-Lite MMIO`（PS → PL）**：`Global CSU` 在 `HPM0` 内按 `64 KB` 对齐锚定于 `0xA000_0000 – 0xA000_FFFF`（实际占用 `< 1 KB`）；
   - **时钟与复位 `pl_clk0 / rstn`（PS → PL）**：Iter-1 单时钟 `100 MHz` 同源直通，Iter-3A 启用 `pl_clk1 = 150–200 MHz` 驱动 `clk_core` 并开启格雷码异步桥；
   - **中断线 `pl_ps_irq0`（PL → PS）**：`irq_out` 高电平有效直连 GIC `SPI 89`；
   - **数据面 `AXI4 Master DMA`（PL ↔ PS）**：`TMA` 按 `CSU_EXT_BASE_0..7` 48-bit 物理地址经 `S_AXI_HP0_FPD` 双向高速读写 `4 GB` DDR4。
5. **芯片右半 `PL` 可编程逻辑门（烧录 `.bit.bin` 后即自研 NPU，6 模块 + 资源条）**：
   - 物理资源条标注 `XCK26` 全片原始资源总量（`117K LUT · 1,248 DSP48E2 · 144 BRAM36 + 64 URAM288`，含奇偶校验位原始容量 `23.6 Mb ≈ 2.95 MB`，纯数据可用容量 `~2.56 MB`）；
   - PL 内部 `Global CSU`（承接 `DOORBELL / CSU_EXT_BASE_0..7 / CMD_BASE/LEN`）、`Core Frontend`、`PPU / Vector (VEC)`（`Iter-1` 基线 `INT8/32` 融合量化，`Iter-3A` 扩展 `+BF16·RMSNorm`）、`MXU`（`16×PHYS_K0×16` 折叠映射 `512 / 1,024` 颗硬核 `DSP48E2`）、`L1 + ACC`（100% 映射 `BRAM36`，`URAM288` 留空给未来 `Shared L2` 扩展）与 `TMA DMA`（`Iter-1` 单口 `HP0`，`Iter-3A` 扩展 `+HP1` 双口）与核内 `npu_top` 及 §1.3 原语映射 1:1 对齐。

---

### 2.2 直接上板的四大物理痛点与破局闭环

看懂 **图 2-1** 的宏观连线后，必须进一步追问：**如果直接按宏观框图连线并烧录上板，究竟会在哪些底层硬件与系统协议边界上瞬间踩雷？** 工程实践中最隐蔽的四类硅片级失效——跨时钟 CDC 亚稳态与在途排空锁死、ZynqMP `4 GB` DDR4 地址断层与 `4 KB` 页界违规、ARM64 非一致性 D-Cache 脏数据与 EL0 `SIGILL`、以及 GIC 高电平中断风暴与供电跌落——其痛点成因与软硬协同破局机制由独立专图 **图 2-2** 完整闭环。

![KV260 实板四大硅片级物理痛点与 PS–PL 控制面 / 数据面 / Cache / CDC 破局闭环](assets/fpga_ps_pl_coherence_cdc_closure.svg)

**图 2-2：KV260 实板四大硅片级物理痛点与跨时钟 CDC、48-bit 分段 DDR4、ARM64 D-Cache 及 GIC 电平中断破局闭环**

对照 **图 2-2** 四个象限，逐一明确 L1 级架构硬约束（对应 Tcl/XDC/DTSI 落地代码详见 L3 详设）：
1. **闭环 1 · 跨时钟域 CDC 隔离与两阶段在途排空**：
   - `Iter-1` 置 `ASYNC_AXI_CDC = 0`（`100 MHz` 单时钟零 CDC 路径）；`Iter-3A` 置 `ASYNC_AXI_CDC = 1`，经 `npu_top` 边界集中式 **10 通道格雷码异步 FIFO（`async_fifo_gray`）**与带 `ASYNC_REG = TRUE` 的 2-FF 同步器彻底隔离 `clk_core (150–200 MHz)` 与 `clk_axi (100/150 MHz)`，物理约束强制施加精确 `set_max_delay -datapath_only` 与 `set_bus_skew`，**严禁使用 `set_false_path` 掩盖时序偏差，严禁使用裸 `-quiet` 静默忽略未匹配路径**；
   - 异常或超时恢复严禁粗暴拔复位，必须执行两阶段排空且严格区分双终态：阶段 1 拉高 `core_stop_fetch` 封锁新 `AR/AW` 并关断 L1 写使能，持续抽干所有在途 `RLAST / WLAST / BRESP`，在 `!axi_inflight_any` 达成前 `CSU_CORE_STATUS[31:30]` 对外恒报 `RUN (2'b01)`，物理阻断驱动提前释放 CMA 引发 UAF 并防 `HP0` 锁死；阶段 2 排空归零后按触发源严格分流——① 硬件异常/WDT 触发的 **`ST_FAULT_DRAIN`** 抽干后转 **`ST_FAULT (2'b11)`**，冻结 `fault_pc` 并拉高异常中断（**不自动核复位、不回 `IDLE`**），供 Host 只读采集 Crash Dump；② Host 写 `CSU_SOFT_RESET` 触发的 **`ST_RESET_DRAIN`** 抽干后发出 `core_soft_rst_req` 归零核内状态，方才翻回 **`ST_IDLE (2'b00)`**（若 Host 轮询排空超时仍卡 `RUN`，Runtime 单向进入 **`POISONED`** 终态且严禁调用 `free_dma()`，完全对齐 [2.1a 详设](../rtl/docs/2.1a_frontend_csu_lld.md) 与 [3.3 详设 §5.2](../sw/runtime/docs/p1_runtime_hal_lld.md)）。
2. **闭环 2 · ZynqMP 4 GB DDR4 物理地址断层与 AXI4 4 KB 硬拆包**：
   - 依据 ZynqMP TRM（`UG1085`），板载 `4 GB` DDR4 物理上并不连续：`0x8000_0000 – 0xFFFF_FFFF` 被外设与 `HPM0` 占据，低 `2 GB` 位于 `0x0000_0000_0000 – 0x0000_7FFF_FFFF`（`HP0_DDR_LOW`），高 `2 GB` 位于 **`0x0008_0000_0000 – 0x0008_7FFF_FFFF`**（`HP0_DDR_HIGH`，`bit[35] = 1` 跨越 32-bit `4 GB` 界限）。Linux 64-bit CMA 随时可能落入高 `2 GB` 区间，因此 `TMA` 与 `HP0` 互连全链路强制保留 **48-bit 物理寻址零截断**并双段全映射；
   - `TMA` 内置纯组合 `axi4_4kb_splitter`，在任何非对齐 2D 访存触碰 `0x1000` 页界前自动拆包（最大 `16 beats = 256 B @ 128b`），配合 `64 B` 双行移位桶、精确 `WSTRB` 与多拍 `SLVERR` 丢弃抽干（`ld_discard_mode`），根绝 `HP0` 协议违例挂死。
3. **闭环 3 · 非一致性 `HP0` 端口与 ARM64 EL0 D-Cache 显式同步**：
   - 数据面有意选用绕过 CCI-400 硬件侦听的 `S_AXI_HP0_FPD`（而非依赖 FSBL 魔改且易静默失效的 `HPC0`），以 100% 真实锤炼量产非一致性 SoC 驱动。设备树**严禁私自添加 `dma-coherent`**，且 `udmabuf0` 锁定 `sync-mode = 1`；
   - 所有 DMA 缓冲切片首尾严格按 Cortex-A53 **`64 B` Cache Line 对齐隔离**；驱动在敲击 `CSU_DOORBELL` 前执行 **`DC CVAC + dsb sy`** 将脏输入/指令推入 DDR4，收到 `ALL_DONE` 中断后读输出前执行 **`DC CIVAC + dsb sy`** 作废旧缓存行（用户态 EL0 严禁调用特权指令 `DC IVAC`，否则立即触发 `SIGILL` 且在非对齐场景下丢弃邻接宿主机脏变量）。
4. **闭环 4 · GIC `SPI 89` 高电平中断四步清灯序与电源热红线**：
   - `irq_out` 为 Level-High 电平触发，内核 `uio_pdrv_genirq` 响应后自动在 GIC 层屏蔽 `SPI 89` 并唤醒 `read(/dev/uio0)`。用户态必须严格遵守四步序：`门铃前 write(/dev/uio0, 1) 武装 → 敲门铃并阻塞 read → 唤醒后先读 IRQ_STATUS 并立刻写 1 (RW1C) 清零 + MMIO 回读屏障确认 irq_out 跌回 0 → 下次发单前再重新 write(/dev/uio0, 1)`，彻底杜绝电平未撤就重开中断引发的虚假中断风暴；
   - 硬件热功耗与供电硬红线：外部必须供给 `12V / 3A`（`5.5×2.5mm` 内正外负），Vivado 实现后 `report_power` 硬断言片上总功耗 **`≤ 15.0 W`**、商业级器件结温 **`Tj ≤ 85.0 °C`**，防止加载比特流或满载推理时动态电流突增触发板卡欠压重启。

---

### 2.3 4 GB PS DDR4 CMA 与 `1.6 / 6.4 GB/s` 物理带宽的诚实物理预算

> **诚实物理交底（建立正确板级吞吐预期）**：AMD Kria KV260 是一块 **`4 GB` 共享 PS DDR4**、**`100–200 MHz` PL 端口**的硅片验证与原型靶机。按照 Roofline 第一性原理，LLM Decode（`Batch=1, M=1, W4A8`）每生成 1 个 Token 必须完整扫一遍模型权重（`Qwen2.5-3B W4A8` 约 **`1.5–1.7 GB`**，外加 KV-Cache 读写），算术强度仅 `~3.5–3.8 Ops/B`，性能 100% 锁死在片外带宽上：
> - **`KV260_ITER1_K2`**：`1 × 128-bit (16 B) @ 100 MHz` 理论端口峰值仅 **`1.6 GB/s`**（计入 AXI 协议与 DDRC 有效率 `~70–75%` 约 `1.1–1.2 GB/s`），核心定位是 `G2-Board` 冒烟（MLP 与视觉 YOLOv8s 子图），而非大模型吞吐；
> - **`KV260_ITER3A_K4`**：`2 × 128-bit (32 B) @ 200 MHz` 理论端口峰值 **`6.4 GB/s`**（有效约 `4.2–4.8 GB/s`），除以 `~1.7 GB/token` 物理天花板仅在 **`~0.8–2.5 tok/s`**（覆盖 `100–200 MHz` 与单/双口实测带），且 `4 GB` 共享内存下运行 3B 权重**必须关闭 Ubuntu 桌面 GUI 切无头模式并预留 `1.8–2.2 GiB` CMA**，严控 KV 上下文防内核 OOM；
> - **`GEN1_4T` 量产 ASIC**：配 64-bit LPDDR5（基准有效 **`32 GB/s`**，`5×–20×` 于 KV260 PL 端口），方才支撑 `Qwen2.5-3B W4A8` Decode **`15–20 tok/s`** 的量产体验目标。

**表 2-1：KV260 内存（CMA / `udmabuf0`）与 AXI 物理端口带宽上限及模型实板定位（100% 对齐 `arch/configs/npu_sku_params.jsonc`）**

| SKU / 平台配置 | AXI 端口与主频 | 物理端口理论峰值带宽 | 4 GB PS DDR4 分级 CMA / `udmabuf0` 预算 | 真实模型板级定位与 Decode 吞吐预期 |
| :--- | :--- | :---: | :--- | :--- |
| **`KV260_ITER1_K2`**（`PHYS_K0=2`, `512 MAC`, `0.10 TOPS`） | `1 × 128-bit (16 B)` @ `100 MHz`（`Outst=8`） | **`1.6 GB/s`** | **`64–256 MiB`**（Ubuntu 桌面/无头均轻松容纳，默认 `udmabuf0 = 64 MiB`） | **`G2-Board` 冒烟主力**：2-Layer MLP / 视觉 YOLOv8s 子图验证 `/dev/uio0`、48-bit CMA、EL0 Cache 与 `0-ULP` |
| **`KV260_ITER3A_K4`**（`PHYS_K0=4`, `1,024 MAC`, `0.41 TOPS`） | `2 × 128-bit (32 B)` @ `200 MHz`（`Outst=16`） | **`6.4 GB/s`** | • **主力流畅验证（`YOLOv8s / Qwen2.5-0.5B`）**：**`512 MiB`** CMA<br>• **3B 切片/整网（`Qwen2.5-3B W4A8` ~1.7 GB 权重）**：**必须切无头 Linux（关桌面 GUI）并配 `1.8–2.2 GiB` CMA**，严控 KV 上下文防 OOM | • **`YOLOv8s` & `Qwen2.5-0.5B`**：实板流畅双模态闭环主力<br>• **`Qwen2.5-3B W4A8` Decode**：受 `1.6–6.4 GB/s` 物理端口上限硬约束，实板预期 **`~0.8–2.5 tok/s`**（真实硅片功能/驱动核销靶机） |
| **`GEN1_4T` ASIC**（`PHYS_K0=8`, `2,048 MAC`, `4.10 TOPS`） | `2 × 256-bit (64 B)` @ `1.0 GHz` + LPDDR5（`Outst=16`） | 端口 `64 GB/s` / **有效 DDR `32 GB/s`** | 端侧系统独立 `4–8 GB` LPDDR5 | 量产性能目标：YOLOv8s `~70 fps`；`Qwen2.5-3B W4A8` Decode **`15–20 tok/s`** |

---

## 3. 主流 Zynq UltraScale+ 开发板容量对比与选型边界

在选定 AMD Kria KV260 作为默认评估靶机前，团队按本 NPU 刚性物理门槛（**`≥ 544` 颗 DSP48E2 容纳 `K0=2`、`≥ 90` 块 BRAM36 容纳完整 `256 KB` L1 + `32 KB` ACC、具备硬核 ARM64 PS 运行 `LinuxUioBackend`、`≥ 4 GB` DDR4 容纳视觉与 LLM 权重**）对主流开发板进行了横向容量核算。下表片上存储容量严格以 **Byte 为主标**（同时注明不含奇偶校验位的纯数据可用容量与原厂 bit 口径，便于与芯片设计 `KB / MB` 预算直接对账）。

**表 3-1：主流 Zynq / Zynq UltraScale+ 开发板片上资源与本 NPU 适配评估（容量以 Byte 为主标，原厂 bit 放括号）**

| 开发板 | 器件型号 | LUT / DSP48E2 | 片上 BRAM + URAM（可用纯数据 Byte / 原厂含校验 bit） | 板载 DDR 容量 | 参考价 | 适配结论与定位 |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **ZYNQ-7020 / PYNQ-Z2** | `XC7Z020` | `53.2K` / **`220`** | **`560 KB (~0.55 MB)` 可用** *(140×BRAM36；含校验 4.9 Mb ≈ 0.61 MB)* / **0 URAM** | `512 MB` DDR3 | `\$129–\$185` | **淘汰**：`16×2×16` 需 `512+` DSP 直接爆表，且 32-bit ARMv7 无 48-bit DDR 高段验证能力 |
| **AMD Kria KV260** | **`XCK26`** | `~117.1K` / **`1,248`** | **`~2.56 MB` 可用** *(144×BRAM36 [576 KB] + 64×URAM288 [2.00 MB]；含校验 23.6 Mb ≈ 2.95 MB)* | **`4 GB` 64-bit DDR4** | **`\$249`** | **默认性价比首选**：免费版 Vivado 支持，轻松装下 `K0=2/4` + 完整 `256 KB` L1，主力验视觉与 `0.5B`（无头可验 `3B W4A8`） |
| **ALINX AXU5EV-E** | `XCZU5EV` | `~117.1K` / **`1,248`** | **`~2.56 MB` 可用** *(144×BRAM36 + 64×URAM288；含校验 23.6 Mb ≈ 2.95 MB)* | PS `4 GB` + **PL `1 GB`** | `¥3,500–4,500` | **国内现货平替**：同级硅片参数与 KV260 100% 兼容，额外提供 `1 GB` PL 侧 DDR4 便于独立高带宽 DMA 压测 |
| **Genesys ZU-5EV / ZCU106** | `XCZU5EV` / `XCZU7EV` | `117K–230K` / **`1,248–1,728`** | **`~2.56–4.22 MB` 可用** *(144–312×BRAM36 + 64–96×URAM288；含校验 23.6–38.0 Mb ≈ 2.95–4.75 MB)* | **SO-DIMM 可扩 `8–32 GB`** | `\$1,995–\$3,234` | **大内存/高余量备选**：免 MIG 直接换装大内存条跑 `3B INT8 / 7B W4A8`，且 `7EV` 的 `1,728` DSP 使 `K0=4` 水位降至 `62%` |

**选板结论的量化反转边界**：
1. **保持 KV260（`\$249`）的条件**：验证焦点为单核 `PHYS_K0=2/4`、视觉 CNN/ViT、`Qwen2.5-0.5B` 及无头 `Qwen2.5-3B W4A8`（`≤ 2.2 GiB` CMA），且预算要求极致敏捷；
2. **向 `ZCU106 (XCZU7EV)` 反转的条件**：一旦满足以下任一条——① 实板模型扩展至 **`3B INT8`（~3.2 GB 权重）或 `7B W4A8`（~4.2 GB 权重）** 突破 `4 GB` 共享 DDR4 上限；② `Iter-3A` 叠加全量 `FP16/BF16 + W4A8 + SFU` 后在 `XCK26` 上实测 `LUT > 70%` 或 `DSP > 90%` 难以收敛 `≥ 150 MHz`——即应切换至 `XCZU7EV`（`230K LUT / 1,728 DSP` + 可扩展 SO-DIMM）。

---

## 4. FPGA 领域总体测试维度、物理签核门禁与验收记录表

### 4.1 FPGA 域六大架构级总体测试维度与失败模式

FPGA 原型验证的目标并非重复运行软件仿真已覆盖的局部算子单测，而是在真实可编程硅片、ARM64 Linux 内核与物理内存控制器共同参与的异构边界上，系统性地证伪“仿真全绿、上板崩溃”的结构性失效。因此，在将具体实板用例矩阵与脚本细节下沉至 L3 详设之前，L1 总体设计必须先从芯片与板卡全局架构出发确立**六大总体测试维度（验证维度）**：既涵盖跨 `PHYS_K0` 折叠的算术等价与二进制通用性，也覆盖 `DSP48E2 / BRAM36 / LUTM` 原语吸收、跨时钟 CDC/时序/功耗热安全、48-bit 分段 DDR4 与两阶段排空总线防挂死、ARM64 EL0 非一致性 Cache 与 GIC 电平中断防风暴，以及长稳回归与 `CA Model` 实板周期校准。

每一项总体测试维度都直接锚定至少一类真实的板级/硅片级严重后果——例如 `mac_pe` 误挂异步复位导致 `DSP48E2` 寄存器未吸收、直接击穿 `100–200 MHz` 主频；`4 KB LUT_SRAM` 未挂分布式约束误耗 `≥ 8` 块 `BRAM36` 挤压配额；异常软复位未等在途 `HP0` 突发排空即清零核内状态，令整块 KV260 总线锁死必须拔电冷重启；或在用户态 EL0 误调特权 `DC IVAC` 引发 `SIGILL` 崩溃与脏缓存污染。下表逐维给出防范的架构级失效模式、核心边界激励构造方向与硬性准出判据。

**表 4-1：FPGA 领域六大总体测试维度（验证维度）、失效模式及核心验收判据**

| 总体测试维度 | 防范的硅片/板级严重失效模式 | 核心极限激励与审计构造要求 | 硬性验收与准出判据 |
| :--- | :--- | :--- | :--- |
| **1. 跨 `PHYS_K0` 折叠算术等价、能力字与二进制零重编** | 1. 折叠状态机漏拍、多拍累加截断偏差或 `CSU_SKU_GEOM` 暴露物理折叠导致 `.npub` 跨 SKU 漂移<br>2. `CSU_CAP_MASK_LO` 误报 `CAP_FP16` 导致 Runtime 放行不兼容模型 | 1. 同一份 `.npub`（含非对齐尾块、双层残差、`Phase 2A-2` `Im2Col / Resize / LUT_SRAM → VEC_SFU / PPU FP16 (0x8)`）在 `PV`、`RTL(K0=8)`、`RTL(K0=4/2)` 与 KV260 实板四端交叉比对<br>2. 板端 `--probe-only` 与负向能力字核验 | 1. 全算子与整网输出 **`0-ULP` 逐字节完全一致**，`CSU_SKU_GEOM` 恒报逻辑 `16×8×16`<br>2. `Phase 2A-2` 实板冒烟断言 **`CSU_CAP_MASK_LO == 32'h0000_0021`**（`CAP_INT8 = 1`, `CAP_IM2COL = 1`, `CAP_FP16 = 0`），放行视觉 `.npub` 并拒收 `CAP_FP16` 包 |
| **2. 硬件原语精确吸收、防 FF 退化与 `LUT_SRAM` 分布式约束** | 1. `mac_pe` 误挂异步复位触发 `DSP48E2 register not absorbed` 拖垮主频<br>2. `L1 / ACC` 退化为巨量 FF，或 `4 KB LUT_SRAM` 误综合为 `≥ 8` 块 `BRAM36` 挤爆配额 | 1. Yosys 综合审计 + Vivado 综合后快失败扫描 `runme.log` 与分级资源网表（`u_l1_xbar / u_acc_sram / u_mxu / u_vector`）<br>2. 专项核验 `LUT_SRAM` 的 `(* ram_style = "distributed" *)` 映射结果 | 1. `0 $_DLATCH`、`0` 条 `Replacing memory`、`0` 条 `DSP48E2 register not absorbed`<br>2. `L1` 映射 `≥ 64 BRAM36`（`FF ≤ 4,096`）、`ACC ≥ 16 BRAM36`；**`4 KB LUT_SRAM` 严格映射为 `~600 LUTM, 0 BRAM36`**（全核 `BRAM36` 零增量）；DSP 满足分级红线（`K0=2 ≤ 60%`, `K0=4 ≤ 90%`） |
| **3. 静态时序、CDC/RDC 零漏约束与供电热安全** | XDC 裸 `-quiet` 吞掉路径失配、误用 `set_false_path` 掩盖格雷码偏斜、`X` 态穿透控制线，或满载功耗超轨欠压重启 | 四态 `xsim` 复位释放抽查 + 双时钟互质频比仿真 + Vivado `report_timing / report_cdc / report_methodology / report_power`（Release 无 ILA 签核） | **`WNS ≥ 0.000 ns, TNS = 0, WHS ≥ 0, FAILED_NETS = 0`**；XDC 关键约束匹配数 `> 0` 且 100% 挂 `ASYNC_REG`；`CDC / Methodology` **`0` Critical Warning**；片上功耗 `≤ 15.0 W` 且 `Tj ≤ 85.0 °C` |
| **4. 48-bit 分段 DDR4、AXI4 4KB 拆包与两阶段排空** | CMA 落入 `0x0008_0000_0000` 高段被截断、跨 `0x1000` 页界引发 `HP0 SLVERR`，或故障软复位留下孤儿事务锁死总线/触发 UAF | 在 `HP0_DDR_HIGH` 构造紧贴 `0x0FC0` 跨 4KB 搬运；在途读写高峰期注入 `ILLEGAL_INSN / L1_OOB / SLVERR` 后执行 `CSU_SOFT_RESET` 再立刻重跑合法模型 | `Axi4ProtocolChecker` **0 违例**；排空完成前 `STATE` 恒报 `RUN(2'b01)`；软复位后 **`HP0` 零挂死无需重启板卡**，二次推理 `0-ULP` 恢复 |
| **5. ARM64 EL0 非一致性 Cache 与 GIC 电平中断防风暴** | 遗漏 `DC CVAC / CIVAC + dsb sy` 读脏缓存、误调 `DC IVAC` 崩出 `SIGILL`，或先重武装 `/dev/uio0` 再 RW1C 清灯引发中断风暴 | 在目标输出区预填毒化哨兵并驻留 CPU D-Cache 跑连续推理；核验 `/proc/interrupts` 中 `edge-npu` 递增精确等于作业次数 | 连续 1,000 次随机输入 `0` 次 `SIGILL`、`100%` 穿透毒化 `0-ULP`；单次作业严格仅触发 `1` 次 GIC `SPI 89` 中断，无虚假风暴 |
| **6. 实板长稳回归、PMU 真实采集与 CA 模型误差闭环** | 跨轮运行残留 L1/ACC/CSR 脏状态，或实板 DDR4 真实延迟导致性能偏离周期模型过多 | 连续背靠背运行真实 `.onnx → npuc → .npub` 多轮推理并读取实板 `CSU_PERF_CYCLE / PIPE_BUSY[0..4]` 回灌校准 | 多轮输出 `0-ULP` 零状态串扰；实板 `CSU_PERF_CYCLE` 抖动 `< 5%`，与 `1.4 CA Model (kv260)` 偏差满足 **`< 15%`** 门禁 |

---

### 4.2 `G2-Sim → Vivado 4 项物理断言 → G2-Board → G4` 门禁递进与双层验证分工

上述六大总体测试维度并非堆在实板阶段一次性兜底，而是按验证成本从秒级仿真向实板硅片逐层递进拦截。同时，为杜绝“写约束与包装的工程师用同源假设自审自测”，全链路严格划分 **`2.3` 物理实现白盒自检** 与 **`4.1 / 4.4` 零同源独立盲测** 双层防线，未集齐前序门禁签核严禁导出 `.bit.bin` 上板盲调。

**表 4-2：FPGA 全链路四阶段签核门禁递进与跨席位双层验证分工矩阵**

| 递进门禁层级 | 关联项目总门禁 | 覆盖总体测试维度（对应表 4-1） | `2.3` 物理实现自检 vs. `4.1 / 4.4` 独立盲测分工 | 下游 L3 细则路由 |
| :--- | :---: | :---: | :--- | :--- |
| **前置仿真与综合门禁（`GATE-FPGA-01..03`）** | **`G2-Sim`**（已达成） | 维度 1 / 2 / 3(四态) / 4(协议) | `2.2 + 2.3` 跑 Yosys `0 Latch / 0 Replacing memory / ltp` 审计；**`4.1` 独立盲测**执行 `Axi4ProtocolChecker`、互质 CDC 与 `xsim` 四态抽查；**`4.4` 独立盲测**完成 `K0=8/2` vs `PV` 全栈 `0-ULP` | [4.1 HW DV 详设](../verif/docs/4.1_hw_dv_lld.md) · [4.4 Sys/E2E 详设](../verif/docs/4.4_sys_e2e_qa_lld.md) |
| **Vivado 4 项物理硬断言（`GATE-FPGA-04`）** | **`G2-Board / G3-RTL / G4` 出流前置** | 维度 2 / 3（全量物理签核） | **`2.3` 唯一执行** x86 Vivado 无头批处理，综合后与实现后自动执行 4 项硬断言（① XDC 零漏匹配与 `ASYNC_REG` ② 分级 DSP/LUT/BRAM 水位 ③ `0` DSP 未吸收与 L1/ACC 防 FF 退化 ④ 时序 `WNS≥0` + CDC/Methodology 0 严重告警 + 功耗 `≤15W / Tj≤85°C`）；`2.2 + 1.2` 独立审阅 7 份签核报告 | [5.1 KV260 详设 §6.4](../fpga/kv260/kv260_bringup_lld.md) |
| **Iter-1 实板冒烟闭环** | **`G2-Board`** | 维度 1 / 4 / 5 / 6 | `2.3` 完成 `xmutil` Overlay 挂载、MMIO 探测与最小中断点亮；**`4.4` 协同 `3.3`** 独立执行 `HP0_DDR_HIGH` 跨 4KB 搬运、脏 Cache 毒化、多轮 MLP 连续推理与故障软复位热恢复实板盲测（完整 6 项实板用例表见 L3 详设） | [5.1 KV260 详设 §2 & §6.4](../fpga/kv260/kv260_bringup_lld.md) |
| **Iter-3A 高算力双模态终验** | **`G4`** | 全部 6 大总体测试维度 | `2.3` 收敛 `PHYS_K0=4 @ 150–200 MHz` + 双口 `HP0/HP1` + `ASYNC_AXI_CDC=1` Release 比特流；**`4.4` 独立验收** `YOLOv8s` + `Qwen2.5-0.5B` 主力闭环（及无头 `3B W4A8` 切片）逐字节 `0-ULP` 与 `1.4 CA` PMU 实板校准 | [4. 测试总设计](test_design_master.md) · [5.1 KV260 详设 §6.3](../fpga/kv260/kv260_bringup_lld.md) |

---

### 4.3 KV260 分迭代验收记录表与下游 L3 详设路由

为了将“本地仿真已实测达标项”与“须待 x86 Vivado 及物理 KV260 板卡实跑回填项”彻底边界化，防止离线估算混充物理签核证据，下表集中维护 KV260 各核心迭代的诚实验收记录。当前阶段 `G2-Sim` 与 `Phase 2A-1` 本地仿真、Yosys 综合与跨折叠 `0-ULP` 门禁均已实跑闭环；`G2-Board`（`PHYS_K0=2 @ 100 MHz`）、`Phase 2A-2` 视觉扩展与 `G4`（`PHYS_K0=4 @ 150–200 MHz`）的真实 `WNS`、资源占比、`CDC / Power` 报告及实板推理结果均如实保留为待回填状态，待 x86 Vivado 出流与实板验收完成后以实测报告逐项记录。

同时，遵循 L1 顶层策略与 L3 工程实施严格分离的文档架构，本篇仅冻结跨平台折叠机理、物理边界、总体测试维度与门禁主干；需要执行具体 Vivado Tcl/XDC 批处理、部署 `.dtsi` 设备树、查看开箱供电物料清单或排查板端异常的工程师，以及需要查阅核内 RTL、CDC 异步桥、Host C Runtime 或独立盲测明细的跨栈席位，均通过表 4-4 精准跳转至对应归属文档。

**表 4-3：KV260 分迭代物理综合与实板验收记录表（详细实施命令、约束与排障见 [5.1 KV260 上板详设](../fpga/kv260/kv260_bringup_lld.md)）**

| 迭代节点 | 折叠配置（`M0×K0×N0`） | 目标主频 / `WNS` | 实测 / 预算资源（`LUT / LUTM / DSP / BRAM36 / URAM`） | CDC / `xsim` / 功耗审计 | 实板 `0-ULP` 与能力字验收（`LinuxUioBackend == PV`） |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`G2-Sim` & `Phase 2A-1`（本地前置 · 已闭环）** | `16×2×16`（`PHYS_K0=2`）& `16×8×16` | 周期仿真已闭环（`ltp = 120`） | Yosys 4T 实测 `~1,618.9 kGE / 0 $_DLATCH / 28×$mem_v2 (297 KB)`；`npu_kv260_top` 顶层连线通过 | `Axi4ProtocolChecker` 0 违例；`run_all_tests.py` 全绿 | Verilator `K0=8/2 == PV` `0-ULP`（`mlp2` `1,799 / 2,296 cyc`，`CSU_CAP_MASK_LO = 32'h0000_0001`） |
| **`G2-Board`（Iter-1 冒烟）** | `16×2×16`（`PHYS_K0=2`，`CDC=0`） | `100 MHz` / `待 x86 出流` | `待 Vivado 回填（基线 ~35.5K LUT / 544 DSP [43.6%] / 90 BRAM36 / 0 URAM）` | `待出流（GATE-FPGA-04 4 项断言 + xsim）` | `待 KV260 到货核销（实板 6 项冒烟：MLP + UIO/CMA/IRQ/Cache）` |
| **`Phase 2A-2`（视觉 CNN 扩展）** | `16×2×16`（`K0=2`）& `16×4×16`（`K0=4`） | `100 MHz`（`WNS ≥ +1.5 ns` 预估）/ `150–200 MHz` | 1. `K0=2` 预算：`48.1K–54.3K LUT / ~600 LUTM / 544–576 DSP / 90 BRAM36 / 0 URAM`<br>2. `K0=4` 预算：`67.8K–74.0K LUT / ~600 LUTM / 1,072–1,104 DSP / 92 BRAM36 / 0 URAM` | `待出流（专项断言 4 KB LUT_SRAM = ~600 LUTM, 0 BRAM36，零 BRAM36 增量）` | `待核销（--probe-only 断言 CSU_CAP_MASK_LO == 32'h0000_0021，Im2Col / Resize / VEC_SFU / PPU FP16 (0x8) 0-ULP）` |
| **`G4`（Iter-3A 终验）** | `16×4×16`（`PHYS_K0=4`，`CDC=1`） | `150–200 MHz` / `待 x86 出流` | `待 Vivado 回填（含视觉扩展 ~67.8K–74.0K LUT / ~600 LUTM / 1,072–1,104 DSP / 92 BRAM36 / 0 URAM）` | `待出流（双时钟 CDC 0 严重告警 + ≤15W / Tj≤85°C）` | `待核销（YOLOv8s + Qwen2.5-0.5B 主力 / 无头 3B W4A8 切片）` |

**表 4-4：FPGA 域 L1 → L3 实施详设与跨栈关联文档路由总表**

| 查阅目标 | 归属文档 | 归属席位 | 核心承载内容 |
| :--- | :--- | :---: | :--- |
| **KV260 完整工程脚本、约束与开箱排障** | **[5.1 KV260 物理实现与客户/FAE 上板详设](../fpga/kv260/kv260_bringup_lld.md)** | `2.3` | 硬件开箱 BOM、Vivado Tcl/XDC 约束实现、`npu_kv260.dtsi` 设备树、`run_kv260_smoke.sh`、`GATE-FPGA-04` 四项断言细则与五类实板排障 |
| **单核 RTL 总设与四引擎物理准则** | **[2. 芯片与硬件总设计](chip_design_master.md)** | `2.2` | `npu_top` 七模块拓扑、无异步复位 `mac_pe`、`28→36` 块存储宏与 `4T` Yosys PPA/LTP 实测账本 |
| **顶层 CDC 异步桥与外部 SoC IP 集成** | **[2.5 SoC 集成、CDC 与 PPA 详设](../rtl/docs/2.2_soc_integration_ppa_lld.md)** | `2.2` | `npu_top / npu_kv260_top` 端口契约、10 通道 `async_fifo_gray`、两阶段排空复位时序与客户 IP 入库自检 |
| **板端 C Runtime、`LinuxUioBackend` 与围栏** | **[3.3 Host Runtime 与 HAL 详设](../sw/runtime/docs/p1_runtime_hal_lld.md)** | `3.3` | `lib_kv260` 双产物构建、全 8 槽 DMA 物理围栏、EL0 `DC CVAC / CIVAC + dsb sy` 与 `npu_mlp_smoke` CLI 参考 |
| **全栈独立盲测与 `G2..G4` 签核红线** | **[4. 测试设计总纲](test_design_master.md)** | `4.1–4.4` | `PV / CA` 双轨参考模型、四方独立真值夹击、`G2-Sim / G2-Board / G3-RTL / G3-Tapeout / G4` 全周期门禁 |
