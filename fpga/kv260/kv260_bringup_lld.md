# `2.3` AMD Kria KV260 FPGA 物理实现与实板 Bring-up 详细设计（LLD）

[TOC]

**表 0-1：模块契约速查卡**

| 属性项 | 冻结契约值 / 规范引用 |
| :--- | :--- |
| **模块与主笔席位** | `2.3 FPGA 物理实现与上板工程师`（Wave 3 L3 详设；评审归属 `2.2 + 1.2` 独立只读检视） |
| **上游冻结真源（SSOT）** | [5. FPGA 总设计](../../docs/fpga_bringup.md) · [`arch/configs/npu_sku_params.jsonc`](../../arch/configs/npu_sku_params.jsonc) · [`arch/configs/npu_isa_v1.jsonc`](../../arch/configs/npu_isa_v1.jsonc) · [2. 芯片总设计](../../docs/chip_design_master.md) · [L2 核内全局 Pinlist](../../rtl/docs/p1_mas_pinlist.md) · [2.5 SoC 集成与 CDC 详设](../../rtl/docs/2.2_soc_integration_ppa_lld.md) · [3.3 Runtime/HAL 详设](../../sw/runtime/docs/p1_runtime_hal_lld.md) |
| **目标靶机与双档 SKU** | **AMD Kria KV260**（`XCK26-SFVC784-2LV-C`）：**`KV260_ITER1_K2`**（`PHYS_K0=2 @ 100 MHz`, `1×128b HP0`, `1.6 GB/s`, `CDC=0`, `90 BRAM36 / 0 URAM`）与 **`KV260_ITER3A_K4`**（`PHYS_K0=4 @ 150–200 MHz`, `2×128b HP0+HP1`, `6.4 GB/s`, `CDC=1`, `92 BRAM36 / 0 URAM`） |
| **归属工程交付文件（`2.3` 自身 7 项）** | [`fpga/kv260/tcl/create_bd.tcl`](tcl/create_bd.tcl) · [`tcl/synth_impl.tcl`](tcl/synth_impl.tcl) · [`tcl/export_pkg.tcl`](tcl/export_pkg.tcl) · [`xdc/kv260_iter1.xdc`](xdc/kv260_iter1.xdc) · [`dts/npu_kv260.dtsi`](dts/npu_kv260.dtsi) · [`dts/shell.json`](dts/shell.json) · [`scripts/run_kv260_smoke.sh`](scripts/run_kv260_smoke.sh) |
| **上游对接契约文件（`2.2` 维护）** | [`rtl/soc_top/npu_kv260_top.sv`](../../rtl/soc_top/npu_kv260_top.sv)（源码归属 `2.2` `rtl/soc_top/` 维护，`2.3` 协同定义引脚并直接引用） |
| **控制面与数据面契约** | `Global CSU` MMIO 锚定 `0xA000_0000`（`64 KB`, `/dev/uio0`, `generic-uio`）；GIC `SPI 89` Level-High (`<0 89 4>`)；48-bit 分段 DDR4（`LOW 2G` + `HIGH 2G @ 0x0008_0000_0000`）；`udmabuf0` `sync-mode=<1>`（禁 `dma-coherent`） |
| **下游验收与权威基线** | [4. 测试总设计](../../docs/test_design_master.md) · [4.4 Sys/E2E 详设](../../verif/docs/4.4_sys_e2e_qa_lld.md) · `mlp2_16x64x64_res.npub`（`9,920 B`, `SW-ECO-03` 目标包双 CRC32 **`0x4e401961 / 0xad8a9078`**，兼容 `0x58–0x6F==0` 旧包头 CRC32 `0x948a92c0`；`KV260_ITER1_K2` 实测 **`2,296 cyc @ 100 MHz = 22.96 μs`**, `0-ULP`） |
| **矩阵维度统一记法** | 全篇矩阵乘严格统一为 **`(M, K, N)`**（对齐逻辑原子微块 `M0×K0×N0 = 16×8×16`：$A[M,K] \times B[K,N] = C[M,N]$；KV260 锁死输出面 `16×16` 与 `256 KB` L1，仅沿内积归约轴通过 `PHYS_K0 ∈ {2, 4}` 时分折叠） |

---

## 1. 模块定位、L1 承接边界与交付契约

### 1.1 核心工程问题、L1→L3 分层边界与最小术语约定

在 [5. FPGA 仿真与上板总设计](../../docs/fpga_bringup.md)（L1）已冻结跨平台同源折叠策略、三阶段推进路线、KV260 物理边界、选板反转条件及六大总体测试维度的基础上，本 L3 详设承接**物理实现、约束签核、Linux 设备树装配与现场上板交付**的唯一落地职责。

- **本 L3 详设解决的核心工程问题**：如何在**不改一行核内 RTL 源码、不重编一份 `.npub` 模型镜像**的前提下，把同一套参数化 SystemVerilog 源码无损映射为 `XCK26` 上的硬核 `DSP48E2` 与 `RAMB36E2` 物理网表，经由无头 Vivado 批处理流与零漏匹配 XDC 约束达成时序/CDC/热功耗签核，并经 Kria `xmutil` 动态设备树 Overlay、`/dev/uio0` 电平中断与 `/dev/udmabuf0` 非一致性 48-bit CMA 内存池，在真实 ARM64 Linux 板卡上跑出与 `PV Model` 及 Verilator 逐字节 `0-ULP` 一致的结果。
- **输入与输出契约**：
  - **上游输入**：`2.1/2.2` 冻结的纯可综合 `rtl/` 源码（前置 `G2-Sim` 仿真与 Yosys 审计全绿）、`arch/configs/npu_sku_params.jsonc` 双档 KV260 参数、`3.2` 离线编译产出的标准 `.npub` 镜像，以及 `3.3` 编译的板端纯 C/C++ `libnpu_runtime_kv260.a` 与 `npu_mlp_smoke` 工具；
  - **本模块输出**：`fpga/kv260/` 下 7 个受控工程文件——Vivado 无头批处理与断言脚本（`create_bd.tcl / synth_impl.tcl / export_pkg.tcl`）、物理与 CDC 约束（`kv260_iter1.xdc`）、唯一权威设备树（`npu_kv260.dtsi` + `shell.json`）、自动化验板脚本（`run_kv260_smoke.sh`），连同 7 份 Vivado 物理签核报告及可直接部署的 Kria 四件套固件包（`.bit.bin / .dtbo / .xsa / shell.json`）；顶层薄封装 `rtl/soc_top/npu_kv260_top.sv` 作为上游对接契约文件由 `2.2` 维护、`2.3` 协同定义引脚并直接引用。
- **明确 Non-Goals（非目标边界）**：
  1. **不重复抄写 L1 选板对比与宏观架构论述**：宏观 PS–PL 拓扑（`kv260_board_soc_arch.svg`）、折叠动机全景（`fpga_phys_k0_folding_mapping.svg`）与选板容量对比表由 L1 [5. FPGA 总设计](../../docs/fpga_bringup.md) 唯一维护，本篇聚焦其下的物理原语定量核算、Tcl/XDC/DTSI 实施机理与拍级/步骤级走查；
  2. **严禁分叉 RTL 或介入用户态 Runtime 业务**：`fpga/` 下不复制、不修改任何核内 `rtl/` 计算模块；`LinuxUioBackend` 与 8 原语 HAL 源码归属 `3.3`，双方通过固化物理契约（`0xA000_0000`、`SPI 89`、`udmabuf0`）精准对接；
  3. **不维护树外内核态驱动（`.ko`）**：板端复用主线 `uio_pdrv_genirq` 与 `u-dma-buf`，避免 Ubuntu 内核升级导致的符号断编与内核态崩溃风险。
- **最小公共术语约定（首次引入机制将在对应章节当场展开）**：
  - **`Overlay`（`.bit.bin + .dtbo + shell.json`）**：AMD Kria 平台由 `xmutil` 在 Linux 运行期热加载的 PL 比特流与 Live Device Tree 片段组合包；
  - **`RW1C`（Write-1-to-Clear）**：中断状态寄存器清除机制，向对应置位比特写入 `1` 清除挂起中断，写 `0` 无效；
  - **`ASYNC_REG`**：Vivado 物理布局属性，强制将跨时钟域同步链的相邻触发器紧贴放置在同一个 Slice 内，压缩走线延迟并最大化亚稳态恢复窗口（MTBF）；
  - **`PCOUT → PCIN`**：AMD UltraScale+ `DSP48E2` 专用同列硬连线级联总线，在不消耗通用布线通道的前提下实现多颗 DSP 高频累加级联。

```mermaid
flowchart LR
    subgraph SRC_SSOT["单一真源 (零分叉共享)"]
        RTL["全套可综合 RTL\nrtl/* -> npu_top.sv"]
        NPUB["同一份模型二进制\nmodel.npub (npuc 编译)"]
    end

    subgraph SIM_PATH["开发机仿真支路 (G2-Sim)"]
        VERI["Verilator SimBackend\nPHYS_K0=8 与 PHYS_K0=2"]
        PV["PVBackend 黄金真值\n0-ULP 参考基准"]
    end

    subgraph FPGA_PATH["2.3 KV260 物理实现与实板支路"]
        VIV["x86 Vivado 无头批处理\n建图 -> 综合实现 -> 导出打包"]
        PKG["Kria 动态固件包\n.bit.bin / .dtbo / shell.json"]
        KV["KV260 Ubuntu 22.04 实板\nxmutil 加载 + UIO 推理验签"]
    end

    RTL --> VERI
    RTL -->|"npu_kv260_top (K0=2/4)"| VIV
    VIV -->|"GATE-FPGA-04"| PKG
    PKG -->|"/lib/firmware/xilinx/"| KV
    NPUB --> PV
    NPUB --> VERI
    NPUB --> KV
    PV <==>|"0 字节差异"| KV
    VERI <==>|"0-ULP 对拍"| KV
```

**图 1-1：同源 RTL 与同一 `.npub` 二进制在 `PV`、Verilator 与 KV260 实板的三端 Bit-Exact 闭环图**

对照 **图 1-1**，三端验证闭环的职责划分如下：
- **单一真源（`SRC_SSOT`）**：核内 `rtl/` 源码与离线编译器 `npuc` 输出的 `model.npub` 在仿真与 FPGA 间 100% 零分叉共享；
- **开发机仿真支路（`SIM_PATH`）**：在进入长达数十分钟的 FPGA 综合布线前，先通过 Verilator 同时编译 `PHYS_K0=8` 与 `PHYS_K0=2` 网表与黄金真值 `PVBackend` 跑通 `0-ULP` 门禁，将算术与协议错误拦截在秒级；
- **KV260 物理实现与实板支路（`FPGA_PATH`）**：经薄封装 `npu_kv260_top.sv` 驱动 Vivado 无头批处理（`create_bd.tcl → synth_impl.tcl [GATE-FPGA-04] → export_pkg.tcl`）生成四件套固件包，由板端 `xmutil loadapp` 激活 `/dev/uio0` 与 `/dev/udmabuf0`，运行 `npu_mlp_smoke --backend uio` 与黄金真值执行 `cmp -s` 零字节差异核销。

---

### 1.2 交付文件蓝图与跨席位 I/O 边界

为了保证从 Vivado 批处理出流到板端动态 Overlay 加载的每一步都可审计、可 100% 复现且严守席位目录边界，`2.3` 席位自身落盘交付物严格收口为 `fpga/kv260/` 下的 **7 个受控文件**（3 份批处理 Tcl + 1 份物理约束 XDC + 2 份设备树/应用清单 + 1 份板端验机脚本）；顶层薄封装 `rtl/soc_top/npu_kv260_top.sv` 源码归属 `2.2` 席位 `rtl/soc_top/` 维护，作为上游对接契约文件由 `2.3` 协同定义引脚并在建图脚本中直接引用。每一类文件只承担单一职责（例如 `create_bd.tcl` 只管硬件互联与 Release/Debug 构建隔离，绝不混入板端运行逻辑；`npu_kv260.dtsi` 作为全仓唯一设备树真源，统一锁死地址、中断与 CMA 同步策略），并通过固化硬件接口与 `2.1/2.2`、`3.3`、`4.1/4.4` 达成零猜测对接。

**表 1-1：`2.3` 席位 7 项落盘交付文件与上游顶层对接契约清单**

| 真实仓库路径 | 归属与类别 | 核心工程职责与上下游契约 |
| :--- | :---: | :--- |
| [`fpga/kv260/tcl/create_bd.tcl`](tcl/create_bd.tcl) | `2.3` 交付 · 建图脚本 | 创建 `xck26-sfvc784-2LV-c` 工程，导入同源 `rtl/`（含 3 级无异步复位 `mac_pe.sv` 叶子核），构建 `zynq_ultra_ps_e` + 双 `smartconnect` + `proc_sys_reset` + `npu_kv260_top` 拓扑，并支持 `release` / `debug`（`system_ila`）双构建隔离 |
| [`fpga/kv260/tcl/synth_impl.tcl`](tcl/synth_impl.tcl) | `2.3` 交付 · 综合签核 | 执行 `synth_1`（综合后快失败断言 ①②③）→ `impl_1 → write_bitstream`，生成 7 份物理签核报告（时序/资源/分级资源/CDC/Methodology/Power/DRC），自动熔断校验 `GATE-FPGA-04` 全部 4 项物理红线 |
| [`fpga/kv260/tcl/export_pkg.tcl`](tcl/export_pkg.tcl) | `2.3` 交付 · 固件打包 | 导出 `.xsa`，调用 `bootgen -arch zynqmp -process_bitstream bin` 生成字节序对齐的 `.bit.bin`，调用 `dtc -@` 编译带符号表的 `.dtbo`，连同 `shell.json` 归集至 `fpga/kv260/build/pkg/npu_kv260_iter1/`（Debug 构建导出时显式打印警示防误用于签核） |
| [`fpga/kv260/xdc/kv260_iter1.xdc`](xdc/kv260_iter1.xdc) | `2.3` 交付 · 物理约束 | **严禁裸 `-quiet` 吞错**：精准约束 `rst_*_sync / irq_sync_q / async_fifo_gray` 的 `ASYNC_REG TRUE`、L1 `bank_mem` / ACC `acc_mem` 的 `RAM_STYLE BLOCK`、3 级 `mac_pe` 的 `USE_DSP YES`，以及双时钟 `set_max_delay -datapath_only` + `set_bus_skew` 模板（当前注释预留，Iter-3A 激活；严禁 `set_false_path`） |
| [`fpga/kv260/dts/npu_kv260.dtsi`](dts/npu_kv260.dtsi) | `2.3` 交付 · 唯一设备树 | 全仓唯一 KV260 Device Tree Overlay 真源：同时声明 `/fpga-full` 固件加载、`edge-npu@a0000000`（`generic-uio`, `64 KB`, `SPI 89` Level-High, **禁 `dma-coherent`**）与 `udmabuf0`（`64 MiB` CMA 默认，`sync-mode=<1>`） |
| [`fpga/kv260/dts/shell.json`](dts/shell.json) | `2.3` 交付 · `xmutil` 清单 | Kria `XRT_FLAT` 单槽位动态应用描述文件，供 `sudo xmutil loadapp npu_kv260_iter1` 识别并接管 PL 槽位 |
| [`fpga/kv260/scripts/run_kv260_smoke.sh`](scripts/run_kv260_smoke.sh) | `2.3` 交付 · 验机脚本 | 板端五步自动化冒烟闭环：加载 Overlay → 核验 `/dev/uio0` & `udmabuf0` sysfs → `--probe-only` 探测硬件 ID → 双后端输出 `/tmp/{uio,pv}_out.bin` → `cmp -s` 零字节差异校验与 `/proc/interrupts` 审计 |
| [`rtl/soc_top/npu_kv260_top.sv`](../../rtl/soc_top/npu_kv260_top.sv) | **上游对接契约**<br>*(`2.2` 维护 · `2.3` 引用)* | 源码归属 `2.2` `rtl/soc_top/` 维护，`2.3` 协同定义引脚并直接引用；零胶合逻辑例化 `npu_top`（当前态锁定 `PHYS_K0=2, L1_KB=256, AXI_DATA_W=128, AXI_ADDR_W=48, AXI_ID_W=4, AXI_OUTSTANDING=8, ASYNC_AXI_CDC=0`），向 Vivado BD 暴露标准 `ap_clk / ap_rst_n / s_axil_* / m_axi_* / irq_out` 端口 |

**表 1-2：跨席位 I/O 契约边界与严禁越位纪律表**

| 边界维度 | 锁定契约与防越位纪律 |
| :--- | :--- |
| **上游硬件准入前提** | 必须先取得 `2.1/2.2` 合龙的同源 `rtl/` 与 `4.1/4.4` 签核的前三道仿真门禁（`GATE-FPGA-01..03`：双折叠 `0-ULP`、Yosys `0 Latch / 0 Replacing memory`、8 规则 `Axi4ProtocolChecker` + `xsim` 四态冒烟），严禁带病综合上板 |
| **跨平台零分叉铁律** | **严禁**为迁就 KV260 时序或面积在 `fpga/` 下复制魔改任何核内 `rtl/` 模块，也**严禁**裁剪 `M0×N0 = 16×16` 或 `256 KB` L1 破坏 `.npub` 跨 SKU 通用性 |
| **与 `3.3 Runtime` 边界** | 纯 C/C++ HAL（`LinuxUioBackend`）与 `npu_mlp_smoke` 源码归属 `3.3`；`2.3` 唯一维护硬件地址/中断绑定与 `dts/npu_kv260.dtsi` 契约，双方通过 `0xA000_0000 (64 KB)`、`SPI 89 Level-High`、`udmabuf0 (sync-mode=1)` 与两阶段排空终态协议严格对齐 |

---

## 2. 外部客户与 FAE KV260 开箱上板及五类故障排障手册

> **读者定位说明**：本章面向首次拿到 AMD Kria KV260 开发板与本交付包的外部客户硬件团队、现场应用工程师（FAE）及板级评估人员，不假设任何内部研发背景，提供从开箱物料核对、免费版 Vivado 出流打包、板端系统装配到五类现场故障一键定位与恢复的完整闭环指南。

### 2.1 开箱硬件 BOM 与供电散热核对清单

AMD 官方标准盒装 Kria KV260 Starter Kit（`SK-KV260-G`）**出厂不包含电源适配器、MicroSD 卡及 USB 线缆**。首次上电前，请按 **表 2-1** 逐项检查供电规格与散热连接，避免因供电不足导致加载 FPGA 比特流瞬间触发整板掉电重启。

**表 2-1：AMD Kria KV260 实板评估开箱硬件 BOM 与核验清单**

| 序号 | 物料名称 | 精确型号与电气规格要求 | 现场防踩坑核验要点 |
| :---: | :--- | :--- | :--- |
| **1** | **核心评估开发板** | **AMD Kria KV260 Vision AI Starter Kit**（官方订购号：**`SK-KV260-G`**） | 内含 K26 SOM（`XCK26-SFVC784-2LV-C`）与 `4 GB` 64-bit DDR4；上电前务必确认散热器 **3-pin 风扇排线已插紧于载板 `J11` 风扇座**，严禁无风扇长时间满载推理 |
| **2** | **直流电源适配器（必自备）** | **`12V DC / 3A`（≥ 36 W），DC 圆口 `5.5mm × 2.5mm`，极性：内正外负（Center-Positive）** | **头号高频踩坑项**：严禁混用常见的 `5.5×2.1mm` 细针插头（极易虚接打火）或 `12V/1A–1.5A` 路由器弱电电源（加载加速固件瞬间动态电流突增会导致欠压复位） |
| **3** | **启动 MicroSD 卡** | **`32 GB` 或 `64 GB` MicroSDHC/SDXC（UHS-I U3 / A1 级及以上）** + 读卡器 | 用 BalenaEtcher 烧录 AMD 官方 **Certified Ubuntu 22.04 LTS for Kria KV260** 镜像；首次启动若提示 QSPI Boot Firmware 版本过旧，按官方指引执行 `sudo xmutil bootfw_update` 后重启 |
| **4** | **UART / JTAG 调试线** | **Micro-USB 数据线**（接入载板 **`J4`** Micro-USB 接口连接 PC） | 必须选用带 D+/D- 数据芯线的线缆（拒绝纯充电线）；PC 识别出 FTDI 多路串口后，打开第 2 路串口（**`115200 8N1`，无流控**）即可访问 U-Boot 与 Linux 控制台 |
| **5** | **千兆以太网线** | **Cat5e / Cat6 RJ45 网线**（接入载板千兆网口并连入 DHCP 局域网） | 串口登录后执行 `ip a` 获取板端 IP，随后在宿主机通过 `ssh ubuntu@<kv260-ip>` 与 `scp` 传输固件包和模型（初始账号密码均为 `ubuntu`，首次登录强制改密） |

---

### 2.2 免费版 Vivado 一键构建固件包与构建模式选择

KV260 搭载的 `XCK26` 器件原生包含在 **AMD Vivado ML Standard Edition（原 WebPACK 免费授权版，无需商业 License）** 支持列表中。安装 Vivado 2022.2 ~ 2024.2 时勾选 `SoCs → Kria SOMs and Starter Kits`，并在 x86_64 Ubuntu 工作站或云主机安装 `device-tree-compiler`（`sudo apt install device-tree-compiler` 提供 `dtc` 命令）。

在仓库根目录执行以下无头批处理命令，即可自动完成系统建图、综合布局布线、物理时序/功耗校验以及板端四件套固件打包：

```bash
# 1. 标准发布构建（当前默认配置：512 MAC @ 100 MHz 单时钟单口，无在线逻辑分析仪开销，用于基准评估与最终签核）
vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/create_bd.tcl
vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/synth_impl.tcl
vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/export_pkg.tcl

# 2. 硬件波形调试构建（可选：仅用于 JTAG 在线抓 AXI 总线与中断波形，不用于性能签核）
KV260_BUILD_MODE=debug vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/create_bd.tcl
KV260_BUILD_MODE=debug vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/synth_impl.tcl
```

- **当前支持配置与后续高算力演进说明**：当前发布构建脚本默认仅激活单时钟单口标准配置（`512 MAC @ 100 MHz`），在 `XCK26` 上预留超过一半的 DSP 与 LUT 余量，确保十余分钟内一次达成时序收敛并快速打通板端软件全链路；`1,024 MAC @ 150–200 MHz` 双总线口异步双时钟构建参数（预留演进参数 `KV260_PHYS_K0=4 KV260_ASYNC_CDC=1`）属于后续高算力演进配置，需待配套双口顶层封装、建图脚本与异步约束模板正式启用后方可执行——当前发布包中切勿直接传入上述环境变量，以免触发构建一致性门限拦截。
- **预期输出产物**：三条命令均返回退出码 `0` 后，完整硬件检查报告保存在 `fpga/kv260/build/reports/`（含 `timing_summary.rpt`、`utilization.rpt`、`utilization_hier.rpt`、`cdc.rpt`、`methodology.rpt`、`power.rpt`、`drc.rpt`）；可直接部署到开发板的默认标准发布固件包位于 `fpga/kv260/build/pkg/npu_kv260_iter1/`（默认标准发布包代号），内含：
  - `npu_kv260_iter1.bit.bin`（已转换字节序的 PL 配置二进制）
  - `npu_kv260_iter1.dtbo`（带符号表的动态设备树 Overlay）
  - `npu_kv260_iter1.xsa`（硬件平台归档文件）
  - `shell.json`（Kria `xmutil` 应用描述清单）

---

### 2.3 板端环境装配、Overlay 动态加载与端到端冒烟验机

#### 1. 板端内核启动参数与连续物理内存（CMA）分级配置
硬件加速引擎通过标准 Linux UIO 框架暴露控制寄存器，并通过连续物理内存池（CMA / `u-dma-buf`）与板载 DDR4 交换模型权重和激活数据。上电登录后先核验 `/proc/cmdline`：

```bash
cat /proc/cmdline
grep -i cma /proc/meminfo
```

确保内核启动参数包含 `uio_pdrv_genirq.of_id=generic-uio` 以及与评估负载匹配的连续内存预留大小（可在 `/etc/default/flash-kernel` 或 `/boot/firmware/` 启动配置中追加并重启生效）：
- **标准冒烟与轻量视觉模型（默认推荐）**：`cma=256M`（默认设备树映射 `64 MiB` 连续池，兼容桌面或命令行模式）；
- **主力视觉检测与中小语言模型（如 YOLOv8s / 0.5B 参数级模型）**：`cma=512M`；
- **3B 量化语言模型整网或切片评估（约 `1.5–1.7 GB` 权重）**：受板载 `4 GB` 共享内存物理上限约束，**必须先关闭 Ubuntu 图形桌面切换至无头命令行模式**（`sudo systemctl set-default multi-user.target`），再配置 `cma=2048M`（`1.8–2.2 GiB` 区间），并限制最大上下文长度防内存耗尽。

同时确认已加载 `u-dma-buf` 内核模块（`sudo modprobe u-dma-buf`），并在开发板仓库根目录执行 **`make -C sw/runtime lib_kv260 npu_mlp_smoke`** 编译零外部依赖的板端 C/C++ 运行时静态库 `libnpu_runtime_kv260.a` 与命令行验机工具 **`./sw/runtime/build/npu_mlp_smoke`**。

#### 2. 安装固件包、自发现 CLI 帮助并运行全自动验机
将宿主机生成的默认发布固件目录 `npu_kv260_iter1` 与标准演示测试模型包（如 `./mlp_demo_bundle`，内含 `manifest.json`、`.npub` 模型二进制、`input_0.bin` 与参考输出 `expected_0.bin`）通过 `scp -r` 复制至开发板后，依次执行：

```bash
# 1) 安装固件包至 Kria 标准目录并先查看命令行工具自发现帮助
sudo cp -r npu_kv260_iter1 /lib/firmware/xilinx/
./sw/runtime/build/npu_mlp_smoke --help

# 2) 运行五步全自动实板验机脚本（自动完成卸载旧应用 -> 加载新固件 -> 节点核验 -> 硬件探测 -> 逐字节比对）
SMOKE_BIN=./sw/runtime/build/npu_mlp_smoke bash fpga/kv260/scripts/run_kv260_smoke.sh ./mlp_demo_bundle

# 3) 也可分步手动执行硬件探测与单模型端到端校验
sudo xmutil unloadapp
sudo xmutil loadapp npu_kv260_iter1
./sw/runtime/build/npu_mlp_smoke --backend uio --dev /dev/uio0 --probe-only
./sw/runtime/build/npu_mlp_smoke --backend uio --dev /dev/uio0 --bundle ./mlp_demo_bundle --verify
./sw/runtime/build/npu_mlp_smoke --backend uio --dev /dev/uio0 --npub model.npub --input in.bin --output out.bin --expected ref.bin
```

**典型预期正常输出摘要**（其中第 4 步由 `run_kv260_smoke.sh` 先分别调用 `--backend uio` 硬件后端与 `--backend pv` 软件参考后端将两份二进制输出落盘至 `/tmp/uio_out.bin` 与 `/tmp/pv_out.bin`，再由第 5 步执行 `cmp -s /tmp/uio_out.bin /tmp/pv_out.bin` 完成逐字节零差异裁决并核对 `/proc/interrupts` 硬件中断计数增量）：
```text
[1/5] Loading KV260 Overlay: npu_kv260_iter1 ... OK (fpga0: operating)
[2/5] Checking /dev/uio0 (edge-npu) & /dev/udmabuf0 (67108864 bytes) ... OK
[3/5] Probing NPU MMIO @ 0xA0000000: ISA_VER=0x01010000 CAP_MASK=0x1 SKU_GEOM=0x10400448 ... OK
[4/5] Running --backend uio (-> /tmp/uio_out.bin) & --backend pv (-> /tmp/pv_out.bin) ... total_cycles=2296 (22.96 us @ 100 MHz)
[5/5] Byte-exact compare (cmp -s /tmp/uio_out.bin /tmp/pv_out.bin) & /proc/interrupts edge-npu delta == 1 ...
PASS: KV260 Smoke Bring-up 100% Bit-Exact!
```

**表 2-2：`./sw/runtime/build/npu_mlp_smoke` 板端验机 CLI 参数速查表**

| 参数选项 | 示例取值 | 功能与使用场景说明（运行 `--help` 可随时核验最新全量参数） |
| :--- | :--- | :--- |
| **`--help`** | 无附加值 | 自发现当前可执行文件实际编入的全部后端选项、默认值与用法示例 |
| **`--backend <pv\|uio>`** | `uio` 或 `pv` | 选择执行后端：`uio` 调用 KV260 板载 FPGA 硬件加速核；`pv` 调用纯软件功能参考模型用于板端本地自对拍 |
| **`--dev <path>`** | `/dev/uio0` | 指定控制面 UIO 字符设备节点路径（默认 `/dev/uio0`） |
| **`--probe-only`** | 无附加值 | 仅建立寄存器映射并读取只读硬件识别寄存器（`ISA_VER = 0x0101_0000`、`CAP_MASK`、`SKU_GEOM = 0x1040_0448`）后退出，用于一秒确认固件是否正常上电 |
| **`--bundle <dir>`** | `./mlp_demo_bundle` | 加载自包含演示测试包目录（自动解析 `manifest.json` 内的模型、输入与参考输出规格） |
| **`--verify`** | 无附加值 | 在推理结束后自动将硬件输出与参考输出做逐字节零误差比对（任一字节不符立即返回非 0 退出码） |
| **`--npub / --input / --output / --expected`** | 文件路径 | 独立指定单个编译后模型 `.npub`、输入张量 `.bin`、输出保存路径（别名 `--out`）及可选参考输出 `.bin` |
| **`--seq-pos <N>`** | `0`（默认） | 向动态控制槽写入序列位置标量（面向自回归语言模型逐 Token 推理评估） |

---

### 2.4 五类典型现场故障排障闭环（现象 → 根因 → 一键定位 → 根治恢复）

在真实开发板开箱带板过程中，绝大多数现场卡顿并非加速核本身算术错误，而是集中在“外部供电欠压、Linux 内核驱动未认领设备树节点、CMA 连续内存碎片化、非一致性 CPU 缓存未同步以及构建约束失配”五类系统级物理边界。排查时应坚持先硬件供电与内核日志（`dmesg`）、再字符设备节点（`/dev/uio0` 与 `/dev/udmabuf0`）、最后寄存器探测（`--probe-only`）的分层定位顺序，避免在未确认供电与节点健康的前提下盲目反复重烧固件。下表按这五类高频现场现象逐一给出物理根因、一键诊断命令与根治恢复步骤。

**表 2-3：KV260 现场开箱与评估五类典型故障排障闭环手册**

| 故障类别与典型现象 | 物理与系统根因 | 一键定位诊断命令 | 根治与安全恢复步骤 |
| :--- | :--- | :--- | :--- |
| **1. `xmutil loadapp` 失败、报 FPGA Manager 超时，或执行加载瞬间板卡黑屏重启** | ① 电源适配器电流不足（`< 3A`）或错用 `5.5×2.1mm` 插头，PL 加载瞬间动态电流尖峰拉低 `12V` 供电轨；② `.bit` 未经 `bootgen -process_bitstream bin` 转换字节序；③ 前一应用仍占用单槽位未卸载 | `sudo xmutil listapps && dmesg \| grep -iE 'fpga\|xilinx\|undervolt' \| tail -n 20` | ① 更换达标 **`12V/3A 5.5×2.5mm` 内正外负**电源并检查 `J11` 风扇；② 执行 `sudo xmutil unloadapp` 释放槽位；③ 重新运行 `export_pkg.tcl` 确认加载的是 `.bit.bin` 后再 `loadapp`，直至 `dmesg` 显示 `fpga0: operating` |
| **2. `/dev/uio0` 设备节点缺失，或运行 `npu_mlp_smoke` 报 `Permission denied` / `UIO open failed`** | ① 内核未配置 `uio_pdrv_genirq.of_id=generic-uio`，导致设备树节点未被通用 UIO 驱动认领；② 普通用户缺少 `/dev/uio0` 与 `/dev/udmabuf0` 访问权限 | `ls -l /dev/uio* && cat /sys/class/uio/uio0/name 2>&1 && grep -o 'of_id=[^ ]*' /proc/cmdline` | ① 临时恢复：`sudo modprobe uio_pdrv_genirq of_id=generic-uio`（永久修复需写入内核启动参数并重启）；② 确认 `sysfs name` 返回 `edge-npu`；③ 使用 `sudo` 运行或添加 `/etc/udev/rules.d/99-edge-npu.rules` 授予组内 `0660` 权限 |
| **3. `/dev/udmabuf0` 不存在，或初始化报 `64 MiB CMA allocation failed`** | ① 未加载 `u-dma-buf` 内核模块；② Linux 启动预留的 CMA 连续内存过小，或被图形桌面/显示帧缓冲碎片化占满 | `ls -l /dev/udmabuf* ; grep -iE 'CmaTotal\|CmaFree' /proc/meminfo ; lsmod \| grep u_dma_buf` | ① 执行 `sudo modprobe u-dma-buf`；② 核验 `CmaFree ≥ 80,000 kB`（不足则在启动参数设置 `cma=256M` 或 `512M` 并重启）；③ 大模型评估请先执行 `sudo systemctl set-default multi-user.target` 关闭桌面 GUI 释放连续大块内存 |
| **4. 推理正常完成且收到中断，但输出与参考结果出现随机字节差异，或进程报 `SIGILL`** | ① 修改设备树时错误添加了 `dma-coherent` 属性，骗过驱动跳过了显式 CPU 缓存刷洗，而物理高速内存口为非硬件一致性通路；② 自定义调用方输入输出缓冲未按 `64 B`（ARMv8 缓存行）对齐，或在用户态误调特权缓存作废指令 | `cat /sys/class/u-dma-buf/udmabuf0/sync_mode && cat /sys/class/u-dma-buf/udmabuf0/phys_addr && grep -i edge-npu /proc/interrupts` | ① 还原官方原版 `dts/npu_kv260.dtsi`（确保**无 `dma-coherent`** 且 `sync_mode == 1`）；② 确保全部 DMA 缓冲区首尾按 `64 B` 整数倍对齐；③ 重新加载 Overlay 后使用官方 `libnpu_runtime_kv260.a`（严格执行用户态安全缓存同步指令）复测 |
| **5. Vivado 批处理构建报错退出（约束 0 匹配、DSP 未吸收告警、资源/时序/功耗超限）** | ① 自定义改动了硬件模块层级名导致约束文件漏匹配；② 算术核意外引入异步复位触发 `DSP48E2 register not absorbed` 或片上存储退化为巨量触发器；③ 误在带在线逻辑分析仪的 Debug 模式下做时序/功耗签核 | `grep -iE 'ERROR\|Assertion\|not absorbed\|WNS\|Total On-Chip Power' fpga/kv260/build/reports/*.rpt` | ① 根据终端失败编号直查 `build/reports/{utilization_hier,timing_summary,cdc,methodology,power}.rpt`；② 确认 `u_l1_xbar` 映射 `≥ 64` 块 `RAMB36E2`、`u_acc_sram` 映射 `≥ 16` 块 `RAMB36E2`、`0` 条 DSP 未吸收告警；③ 切回默认无 ILA 的标准发布模式重跑批处理 |

---

## 3. PHYS_K0 物理折叠、XCK26 原语精确映射与双档资源账本

### 3.1 子问题硬件矛盾与 L1 折叠架构承接

L1 [5. FPGA 总设计 §1.3](../../docs/fpga_bringup.md)（配合 `fpga_phys_k0_folding_mapping.svg`）已从架构层确立了“锁死 `M0×N0 = 16×16` 与 `256 KB` L1 不动，仅沿内积归约轴静态折叠 `PHYS_K0 ∈ {2, 4}`”的跨平台零分叉原则。在 L3 物理实现层面，我们需要把这一架构原则向下落地为**精确到 AMD UltraScale+ 硬核原语（`DSP48E2`、`RAMB36E2`、`URAM288`）的定量资源账本与综合吸收约束**。

- **硬物理约束矛盾**：`GEN1_4T` 满宽阵列包含 `16×8×16 = 2,048` 颗 INT8 MAC，远超 `XCK26` 全片 `1,248` 颗 `DSP48E2` 上限（`164%` 溢出）；同时 `256 KB` 16-Bank L1 与 `32 KB` 双体 `ACC` 必须在保持 `16 × 32 B/cyc` 并发端口能力的前提下避开 `URAM288` 深度浪费陷阱与触发器展开灾难。
- **物理签核目标**：保证同一份 `rtl/` 源码与同一份 `.npub` 二进制在 `XCK26` 分级安全红线（`LUT ≤ 70%`、`BRAM/URAM ≤ 75%`；DSP 分级门限 `PHYS_K0=2` 时 `512 ≤ DSP ≤ 60%`，`PHYS_K0=4` 时 `1,024 ≤ DSP ≤ 90%`）内一次达成 `0` 未吸收 DSP 寄存器、`0` 存储退化与 `WNS ≥ 0 ns`。

---

### 3.2 物理映射路线权衡与可量化反转条件

在具体原语映射与高算力档位收敛上，存在多条工程实现路线。**表 3-1** 列出 L3 级物理映射选型权衡及可量化触发反转边界。

**表 3-1：XCK26 物理原语映射与高密度 DSP 收敛路线对比及量化反转条件**

| 映射决策维度 | 备选方案（淘汰 / 预案） | 我方主选方案（`kv260_iter1.xdc` 实装） | 可量化结论反转条件（何时触发切换） |
| :--- | :--- | :--- | :--- |
| **16-Bank `256 KB` L1 原语选型** | 映射至 `URAM288`（`64 × URAM288 = 100%` 满载，单块 `4096×72b` 浪费 `7/8` 深度且跨列布线恶化 `l1_xbar` 时序） | 映射至 **`RAMB36E2`（`512×72b` SDP 模式）**：单 Bank 严丝合缝 `4×BRAM36`，16 Bank 仅占 **`64/144 (44.4%)`**，保留 `64/64 URAM288 (0%)` | 当后续演进至 `512 KB` L1（每 Bank `1024×256b`，需 `128×BRAM36` 逼近上限）或引入 `2 MB Shared L2`（天然匹配 `4096` 深度）时，翻转启用 `URAM288` 承载 `Shared L2` |
| **`PHYS_K0=4` (`1,024` MAC) DSP 映射** | 方案 B：启用 `KV260_DSP_DUAL_PACK=1`（1 颗 `DSP48E2` 拼双路 INT8 MAC，DSP 压至 `≤ 65%` 但引入预加纠偏 LUT 且无法原生覆盖 FP16/BF16） | **1 MAC / `DSP48E2` 纯净同源映射**（`1,072/1,248 = 85.9% ≤ 90%`）+ 独立 3 级 `mac_pe` + `PCOUT→PCIN` 同列级联 + `Performance_ExplorePostRoutePhysOpt` | 若 `Iter-3A` 叠加全量 `FP16/BF16/W4A8` 后在 `XCK26` 实测 `DSP > 90%` 或 `LUT > 70%` 导致 `150 MHz` 下 `WNS < 0`，则先启用区域 Pblock 约束；仍不收敛则按需开启 `KV260_DSP_DUAL_PACK=1`（纯 INT8 场景）或升迁至 `XCZU7EV`（`1,728 DSP`） |
| **算术核流水寄存器复位范式** | 数据通路全挂异步复位 `rst_n`（简单直观，但在 UltraScale+ 上直接违背 `DSP48E2` 同步清零结构，触发 `register not absorbed` 告警把 `AREG/MREG/PREG` 挤出硬核至外部 FF） | **`mac_pe.sv` 三级无异步复位流水**（`S1 AREG/BREG → S2 MREG → S3 CSA+PREG`）+ 带异步复位的控制 `valid` 链门控写使能 | 仅在目标工艺库的硬核乘法器提供原生异步清零且四态仿真明确要求单拍清零数据面时才反转；UltraScale+ 与标准 ASIC 均严禁数据通路挂异步复位 |

---

### 3.3 三级无异步复位 `mac_pe` DSP 吸收与 `UG573` BRAM36 定量推导

要让 Vivado 综合器零偏差落地 L1 架构意图，必须打透两笔底层硅片账：

1. **第一笔账 · 3 级无异步复位 `mac_pe` 如何根治 `DSP48E2 register not absorbed`**：
   AMD UltraScale+ `DSP48E2` 硬核内部输入寄存器（`A1/A2`、`B1/B2`）、乘法器后寄存器（`MREG`）和累加器输出寄存器（`PREG`）在物理硅片上**仅支持同步复位（`RSTA/RSTB/RSTM/RSTP`），完全不支持异步复位引脚**。如果 RTL 在 `mac_pe` 数据通路的 `always_ff` 敏感列表中混入 `negedge rst_n`，Vivado 综合器被迫把这些寄存器推到 `DSP48E2` 外部的普通 CLB 触发器中，不仅在 `synth_1/runme.log` 中刷屏 `DSP48E2 register not absorbed`，还会让“外部 FF → DSP 硬核内部无流水乘法树 → 外部 FF”单拍跨越整条乘法关键路径，彻底击穿 `150–200 MHz` 时序。
   为此，`rtl/mxu/mac_pe.sv` 拆为独立叶子核并标注 `(* use_dsp = "yes" *)`，内部按 **`S1 (AREG/BREG 输入寄存) → S2 (MREG 乘法寄存) → S3 (CSA 归约 + Z-Mux + PREG 输出寄存)`** 切分为 3 级均衡无异步复位同步流水（排空深度 $D_{\text{pipe}} = 3$，同步将 Yosys `ltp` 逻辑拓扑深度从 `73` 压至 `37`）；复位安全由带异步复位的控制面 `valid` 链门控累加写使能来保障，在 `xsim` 四态仿真下彻底阻断上电 `X` 态泄露，同时达成 `0` 条未吸收告警。在 `PHYS_K0 = 4` 高密度模式下，同列多颗 `DSP48E2` 通过 `PCOUT → PCIN` 专用硅片硬连线级联，避免 `48-bit` 累加中间和走通用可编程布线矩阵造成拥塞。

2. **第二笔账 · `UG573` 块存储原语逐块定量核算（`90 / 92 BRAM36` vs. `0 URAM288`）**：
   - **`256 KB` 16-Bank L1 Scratchpad（`u_l1_xbar`）**：核内 L1 由 `16` 个独立单端口 Bank 组成，单 Bank 物理规格为 `512 行 × 256-bit`（`16 KB`）。依据 AMD `UG573` 规范，单块 `RAMB36E2`（`36 Kb`）在 Simple Dual-Port（SDP）模式下原生支持 **`512 × 72-bit`**（`64-bit` 数据 + `8-bit` 校验位全可用作普通数据位宽）：
     $$\text{单 Bank 消耗} = \left\lceil \frac{256\text{ bit}}{72\text{ bit}} \right\rceil = \mathbf{4\text{ 块 RAMB36E2}}\quad(\text{深度 } 512/512 = 100\%\text{ 零浪费})$$
     $$16\text{ Bank 合计} = 16 \times 4 = \mathbf{64 / 144\text{ BRAM36}}\ (44.4\%)$$
     反观 `URAM288`（固定 `4096 × 72-bit` 不可拆深），每 Bank 同样需并联 `4` 块且浪费 `3584 / 4096 = 87.5%` 深度，16 Bank 直接吃光全片 **`64 / 64 (100%)` URAM288**，严重恶化跨列布线时序。
   - **`32 KB` 双体累加器 `ACC_BANK0/1`（`u_acc_sram`）**：每 Bank 宽 `512-bit`（支持 `PPU` 单拍直读 `16 × INT32`）、深 `256` 宽行（`16 KB`）。单块 `RAMB36E2` 按 `512 × 72-bit` 配置，拼 `512-bit` 宽需 $\lceil 512 / 72 \rceil = \mathbf{8\text{ 块}}$，双体合计 $2 \times 8 = \mathbf{16\text{ BRAM36}}$。
   - **辅助缓冲与总线弹性队列**：`InstFIFO` (`4 KB = 512×64b` → `1` 块) + `ScalarRF` (`1 KB` → `1` 块) + `IBUF_A/B` (`2×2 KB` 乒乓 → `2` 块预算) + `PPU/VEC LUT` (`4 KB` → `2` 块) + `TMA` AXI 读写弹性队列（`Iter-1` 单口 `HP0` 占 `4` 块，`Iter-3A` 双口 `HP0 + HP1` 扩至 `6` 块）。注：`Phase 2A-1` 后 `IBUF_A (2 KB)` 升级为 `8×(16×128b) 1R1W` 斜向宏并天然落入 `XCK26` 分布式 `LUTRAM (RAM32M16)`（消耗 **`0 BRAM36`**），使得上述 `90/92 BRAM36` 预算在实际布线中具备更高的安全裕量。
   - **全片闭合总账**：`Iter-1` 合计 $64 + 16 + (2 + 2 + 2 + 4) = \mathbf{90 / 144\text{ BRAM36 (62.5\% \le 75\%)}}$；`Iter-3A` 合计 $\mathbf{92 / 144\text{ BRAM36 (63.9\% \le 75\%)}}$；全片 **`64 块 URAM288 (0%)`** 完整留空用于未来片上 `Shared L2` 扩展，100% 闭合 L1 [5. FPGA 总设计 表 4-3](../../docs/fpga_bringup.md)。

---

### 3.4 双档 SKU XCK26 资源账本与跨折叠周期数值推演

**表 3-2：XCK26（KV260）分模块资源预算账本与 `Iter-1 / Iter-3A / GEN1_4T` 规格对照表**

| 硬件子模块 / 规格指标 | `KV260_ITER1_K2` (`PHYS_K0=2` 冒烟) | `KV260_ITER3A_K4` (`PHYS_K0=4` 终验) | `GEN1_4T` (`PHYS_K0=8` ASIC 基准) | XCK26 资源安全水位门禁 |
| :--- | :---: | :---: | :---: | :---: |
| **逻辑微块 / 物理阵列 `(M0×K0×N0)`** | 逻辑 `16×8×16` / 物理 **`16×2×16` (`512` MAC)** | 逻辑 `16×8×16` / 物理 **`16×4×16` (`1,024` MAC)** | 逻辑/物理 **`16×8×16` (`2,048` MAC)** | `.npub` 100% 零重编 `0-ULP` |
| **目标主频 / AXI4 数据口** | **`100 MHz`** / `1×128b HP0` (`Outst=8`, `1.6 GB/s`) | **`150–200 MHz`** / `2×128b HP0+HP1` (`Outst=16`, `6.4 GB/s`) | **`1.0 GHz`** / `2×256b` (`Outst=16`, 有效 `32 GB/s`) | `WNS ≥ 0.000 ns, TNS = 0` |
| **`Global CSU + Core Frontend`** | `~4,200 LUT` / `0 DSP` / `2 BRAM36` | `~4,500 LUT` / `0 DSP` / `2 BRAM36` | `~46 kGE` + `InstFIFO/RF` (`5 KB`) | 含 `4 KB InstFIFO` + `1 KB RF` |
| **`TMA_LD + TMA_ST`（含 4KB 拆包）** | `~5,500 LUT` / `0 DSP` / `4 BRAM36` | `~8,200 LUT` / `0 DSP` / `6 BRAM36` | `~195 kGE` + Line FIFO | Iter-3A 升级双通道 `Outst=16` |
| **`MXU`（3 级 `mac_pe` + `IBUF` + `ACC`）** | `~9,500 LUT` / **`512 DSP`** / **`18 BRAM36`** | `~18,500 LUT` / **`1,024 DSP`** *(双打包 512)* / **`18 BRAM36`** | `~1,250 kGE` + `32 KB ACC` 宏 | `0` 未吸收告警；`ACC` 恒 `16 BRAM36`（FF ≤ 4,096） |
| **`PPU + Vector`（16-Lane 完整配置）** | `~6,800 LUT` / **`32 DSP`** / `2 BRAM36` | `~11,500 LUT` / **`48 DSP`** / `2 BRAM36` | `~225 kGE` + `4 KB LUT_SRAM` | `PPU/VEC` 并行度不折叠 |
| **`L1 Crossbar`（`256 KB`, 16 Banks）** | `~6,500 LUT` / `0 DSP` / **`64 BRAM36`** | `~7,500 LUT` / `0 DSP` / **`64 BRAM36`** | `16 × 16 KB` 单口 6T SRAM 宏 | `16×4 = 64 BRAM36`（FF ≤ 4,096） |
| **`AXI SmartConnect + Reset IP`** | `~3,000 LUT` / `0 DSP` / `0 BRAM36` | `~5,000 LUT` / `0 DSP` / `0 BRAM36` | SoC NoC / Interconnect | 硬核 PS 不占用 PL LUT |
| **XCK26 全片合计占比** *(总量: `117.1K` LUT / `1,248` DSP / `144` BRAM36 / `64` URAM288)* | **`~35.5K LUT (30.3%)`**<br>**`544 DSP (43.6%)`**<br>**`90 BRAM36 (62.5%)`** / **`0 URAM`** | **`~55.2K LUT (47.1%)`**<br>**`1,072 DSP (85.9%, PCOUT级联)`**<br>**`92 BRAM36 (63.9%)`** / **`0 URAM`** | Yosys 4T 实测 `~1,821 kGE`<br>(`20` 块 `$mem_v2` / `293→301 KB`) | **LUT ≤ 70% · BRAM/URAM ≤ 75%**<br>**DSP：`K0=2 ≤ 60%` / `K0=4 ≤ 90%`** |

> **跨 SKU 折叠与零重编数值推演（参数溯源 [`arch/configs/npu_sku_params.jsonc`](../../arch/configs/npu_sku_params.jsonc) 与 [`rtl/docs/p1_mas_pinlist.md §3.4`](../../rtl/docs/p1_mas_pinlist.md)）**：
> 1. **单条 `MXU_GEMM (M_t=64, K_t=64, N_t=64)` 折叠拍数推演**：软件仅发射 **1 条** 64-bit 指令（微块网格 `(m_t, k_t, n_t) = (4, 8, 4)`，输出微块数 $N_{\text{out}} = 16$，`acc_en = 0`）。代入无冲突闭式方程（首块预热 $T_{\text{start}} = 4$，折叠比 $F_K = 8 / \text{PHYS\_K0}$，单块计算 $T_{\text{comp}} = 8 F_K$，后台单口 `512b ACC` 刷写下限 `16` 拍，末块排空刷回 $16 + D_{\text{pipe}}(3) + 2 = 21$ 拍）：
>    - **`GEN1_4T (PHYS_K0=8, F_K=1)`**：$T_{\text{comp}} = 8$ 拍（受后台 16 拍 `ACC` 刷写主导），总拍数 $= 4 + 8 + 15 \times \max(8, 16) + 21 = \mathbf{273\text{ cyc}}$；
>    - **`KV260_ITER3A_K4 (PHYS_K0=4, F_K=2)`**：$T_{\text{comp}} = 16$ 拍（恰好追平 16 拍 `ACC` 刷写窗口），总拍数 $= 4 + 16 + 15 \times \max(16, 16) + 21 = \mathbf{281\text{ cyc}}$——**DSP 砍半但该算子总拍数仅增 `2.9%`**；
>    - **`KV260_ITER1_K2 (PHYS_K0=2, F_K=4)`**：$T_{\text{comp}} = 32$ 拍，总拍数 $= 4 + 32 + 15 \times \max(32, 16) + 21 = \mathbf{537\text{ cyc}}$，三者写回 `ACC` 的 `INT32` 累加和逐比特 `0-ULP` 全等。
> 2. **整网镜像 `mlp2_16x64x64_res.npub` 零重编对拍实测**：同一份 `9,920 B` 离线镜像（`SW-ECO-03` 目标包双 CRC32 **`0x4e401961 / 0xad8a9078`**，兼容 `0x58–0x6F == 0` Iter-1 旧包头 CRC32 `0x948a92c0`）直投折叠网表：`GEN1_4T (PHYS_K0=8)` 实测 **`1,799 cyc`**，`KV260_ITER1_K2 (PHYS_K0=2)` 实测 **`2,296 cyc`**（`@ 100 MHz = 22.96 μs`），与黄金模型 `PVBackend` 严格 **`0-ULP`**。

---

## 4. ZynqMP PS–PL 互联、Vivado 建图架构与两阶段排空闭环

### 4.1 互联目标、精确 I/O 与 Vivado 批处理建图架构

- **子问题目标**：通过纯脚本化、可 100% 复现的 Vivado Block Design（`create_bd.tcl`），将薄封装 `npu_kv260_top.sv` 稳定桥接至 Zynq UltraScale+ MPSoC 硬核 PS（`zynq_ultra_ps_e`），在满足 ARM64 总线安全协议（零 `SLVERR` 挂死、零 `SError` 内核 Panic、48-bit 分段 DDR4 全寻址）的同时，实现 **Release 签核构建与 Debug ILA 抓波构建的彻底物理隔离**。
- **精确 I/O**：输入 PS 侧 `pl_clk0/1`、`pl_resetn0`、`M_AXI_HPM0_FPD`（32-bit 主口）以及 `npu_kv260_top` 侧 `m_axi_*`（48-bit/128-bit）与 `irq_out`；输出冻结的 `kv260_npu_bd` 网表、双段 DDR4 地址映射表及供 `synth_impl.tcl` 消费的工程数据库。
- **Release vs. Debug ILA 构建隔离架构（`create_bd.tcl` + `export_pkg.tcl`）**：
  - **为何必须强隔离**：在 Vivado 实板调试中，直接把 `system_ila` 写死在常规 BD 里会带来两重污染——其一，`system_ila` 捕获 `128-bit AXI4 + 32-bit AXIL + IRQ` 会占用可观的 `BRAM36` 与高扇出布线资源，导致实测 `WNS`、资源占比与 `report_power` 失真；其二，若开发人员忘记拔除 ILA 就打包发布，会把调试探针带入正式签核比特流。
  - **我方隔离机制**：`create_bd.tcl` 严格依据环境变量 `KV260_BUILD_MODE`（默认 `release`）分支——① **`release` 模式**：零 ILA 纯净网表，专供 `GATE-FPGA-04` 时序、CDC、方法学与功耗最终签核；② **`debug` 模式**：在 `smc_dma` 与 `smc_ctrl` 总线及 `irq_out` 上插入 `1024-deep` `system_ila` 探针供 JTAG 在线抓波，`synth_impl.tcl` 强制断言 **ILA 占用 `BRAM36 ≤ 10%`（`≤ 14.4` 块）** 防止挤占 NPU 存储，且 `export_pkg.tcl` 若检测到导出 Debug 构建将打印醒目警示阻止误充签核包。

---

### 4.2 ZynqMP 总线端口与时钟域方案权衡及量化反转条件

Zynq UltraScale+ MPSoC 的硬核 PS 对 PL 暴露了多组属性迥异的 AXI 互联桥（如带 CCI-400 硬件侦听的 `HPC0/ACP` vs. 直通 DDR 控制器的 `HP0/HP1`；128-bit 宽控制主口 vs. 32-bit 精简控制主口），同时支持单源同频与异步双时钟两种时钟拓扑。端口与时钟选型直接决定板级带宽上限、Linux 驱动与量产 ASIC 芯片的保真度以及首轮上板排障复杂度；因此我们在锁定 `create_bd.tcl` 实现方案前，先对三大核心集成决策做了横向对比，并明确给出触发路线切换的量化反转边界。

**表 4-1：Zynq UltraScale+ MPSoC PS–PL 数据端口、控制桥与时钟域集成方案权衡表**

| 设计决策维度 | 备选方案 B（淘汰） | 我方入选方案 A（`create_bd.tcl` 实装） | 量化选型理由与结论反转条件 |
| :--- | :--- | :--- | :--- |
| **PS–PL DMA 数据从口** | `S_AXI_HPC0_FPD` / `S_AXI_ACP`（经 CCI-400 硬件侦听一致性口） | **`S_AXI_HP0_FPD`（Iter-1 单口 128b, `1.6 GB/s`）→ `+ S_AXI_HP1_FPD`（Iter-3A 双口 2×128b, `6.4 GB/s`）** 非一致性直通 DDRC 口 | ① `HPC0` 依赖魔改 FSBL/ATF 寄存器开启 Snoop 且强绑 `AxCACHE=4'b1111`，在默认 Ubuntu 镜像上极易静默失效；② 走 `HP0/HP1` + 显式 Cache 维护 **100% 真实锤炼量产无 CCI SoC 驱动**。<br>**反转条件**：仅当客户目标量产 SoC 已固化全硬件 CCI/CMN 一致性互连且要求评估 Snoop 延迟收益时，才切换至 `HPC0` |
| **PS–PL MMIO 控制主口** | `M_AXI_HPM0_FPD` 维持 128-bit 宽并在 RTL 内手写窄突发解包 | PS 侧配置 **`M_AXI_HPM0_FPD = 32-bit`** + `smc_ctrl`（`AXI SmartConnect`）自动转 **32-bit `AXI4-Lite`**（`0xA000_0000`, `64 KB`） | 与 `Global CSU` 32-bit 寄存器面 1:1 天然对齐，消除核内突发拆包面积，对写 RO 或未定义偏移恒返 `OKAY (2'b00)` 根绝 ARM64 异步 `SError`。<br>**反转条件**：仅当控制面需引入 `64-bit` 原子门铃批量写入且 `AXI-Lite` 延迟占比 `> 10%` 时评估扩宽 |
| **核频与总线频 CDC 隔离** | 首轮即强开异步双时钟，或把 RTL 写死为单时钟无法冲频 | `npu_top` 原生双时钟引脚 + 编译期开关 **`ASYNC_AXI_CDC`**（Iter-1 置 `0` 单时钟 `100 MHz` 直通；Iter-3A 置 `1` 启用 10 通道 `async_fifo_gray`） | Iter-1 **0 跨时钟路径**，彻底剥离亚稳态与驱动排障耦合；Iter-3A 零改口切换双时钟独立冲刺 `150–200 MHz`。<br>**反转条件**：若 `Iter-3A` 在 `150 MHz` 同步同频（`clk_core = clk_axi = 150 MHz`）下已满足性能且 `HP0+HP1` 达成 `WNS ≥ 0`，可选择关闭 `CDC` 省下 `~1.34 KB` 异步 FIFO |

---

### 4.3 三重硅片级防挂死机制与两阶段双终态排空拍级走查

L1 [5. FPGA 总设计 §2.2](../../docs/fpga_bringup.md)（配合 `fpga_ps_pl_coherence_cdc_closure.svg`）指出 KV260 实板最易踩中的三类硬件总线深坑。以下给出 L3 级落地电路契约与完整拍级排空走查：

1. **ZynqMP `UG1085` 4 GB DDR4 物理地址断层全映射（高 2 GB `bit[35]=1` 陷阱）**：
   ZynqMP 将板载 `4 GB` DDR4 物理拆分为两段——低 `2 GB` 位于 `0x0000_0000_0000 .. 0x0000_7FFF_FFFF`（`HP0_DDR_LOW`），高 `2 GB` 位于 **`0x0008_0000_0000 .. 0x0008_7FFF_FFFF`**（`HP0_DDR_HIGH`，`bit[35] = 1` 跨越 32-bit `4 GB` 界限），中间 `0x8000_0000 .. 0xFFFF_FFFF` 为外设与 `HPM0` 保留空洞。Linux 64-bit CMA 池随时会落入高 `2 GB` 区间，因此 `npu_kv260_top` 全链路锁定 **48-bit `m_axi_awaddr / araddr`** 零截断，`create_bd.tcl` 在地址分配阶段将 `HP0_DDR_LOW (2G @ 0x0)` 与 `HP0_DDR_HIGH (2G @ 0x0008_0000_0000)` 双段同步授权给 `/npu_kv260_0/m_axi`。
2. **纯组合 `axi4_4kb_splitter` 页界硬拆包与多拍 `SLVERR` 吸干**：
   `S_AXI_HP0_FPD` 严禁单笔 INCR 突发跨越 `4 KB (0x1000)` 页界。`TMA` 内部三颗纯组合拆包器保证任何紧贴 `0x0FC0` 的非对齐 2D 读写请求均自动切分为 `axlen ≤ 15`（`≤ 16 beats = 256 B @ 128b`）且永不跨页；写侧配合 `64 B` 双行移位桶与字节精确 `WSTRB` 零污染写回；读侧一旦在多拍突发中途遭遇 `RRESP = SLVERR / DECERR`，立刻置入 `ld_discard_mode` 恒拉 `m_axi_rready = 1` 抽干剩余拍直至 `RLAST`，防止 `HP0` 读通道永久挂死。
3. **两阶段在途排空与双终态隔离（`ST_FAULT_DRAIN → ST_FAULT` vs. `ST_RESET_DRAIN → ST_IDLE`）拍级走查**：
   对照 [2.1a 控制与前端详设](../../rtl/docs/2.1a_frontend_csu_lld.md) 与 [3.3 Runtime/HAL 详设 §5.2](../../sw/runtime/docs/p1_runtime_hal_lld.md)，实板异常或超时严禁直接硬复位 PL（否则 `HP0` 悬空等待 `WLAST/RLAST` 锁死整颗 SoC 只能拔电冷重启），硬件必须按触发源走严密的两阶段排空双终态机：
   - **路径 A（核内硬件异常 / WDT 触发 —— 排空后锁定故障现场，不自动回 `IDLE`）**：
     - **`Cycle t0`**：在途存在 `1` 笔 `TMA_LD` 读突发（剩余 `2` 拍 `R`）与 `1` 笔 `TMA_ST` 写突发（等待 `BRESP`），前端译出越界指令（如 `PC = 0x24` 触发 `IRQ_L1_OOB`）；
     - **`Cycle t0 + 1`（进入阶段 1 `ST_FAULT_DRAIN`）**：`Global CSU` 锁存 `fault_pc = 0x24`，立刻拉高 `core_stop_fetch = 1`（直驱 `TMA.drain_req_i`）封锁新 `AR/AW` 并屏蔽片上 `l1_we = 0`；**此时 `CSU_CORE_STATUS[31:30]` 恒报 `RUN (2'b01)`，且绝不提前拉高 `irq_out`**；
     - **`Cycle t0 + 2 .. t0 + k`（抽干在途事务）**：`TMA` 恒拉 `rready = 1, bready = 1`，静默吞掉剩余 `2` 拍 `R` 直至 `RLAST` 并收齐 `BRESP`，`axi_inflight_any` 跌回 `0`；
     - **`Cycle t0 + k + 1`（进入终态 `ST_FAULT (2'b11)`）**：硬件翻入 **`ST_FAULT (2'b11)`**，保持冻结 `fault_pc = 0x24` 并正式拉高 `CSU_IRQ_STATUS` 与 `irq_out`（**不发 `core_soft_rst_req`、不回 `ST_IDLE`**），Host 收到 `SPI 89` 后安全只读采集 `fault_pc / IRQ_STATUS / COMP_CODE / PIPE_BUSY[0..4]` Crash Dump。
   - **路径 B（Host 写 `CSU_SOFT_RESET` 恢复 —— 排空后核复位归零回 `ST_IDLE`）**：
     - **`Cycle t1`**：Host 采集完现场（或运行期触发 `timeout_ms` 超时快照）后，向 `CSU_SOFT_RESET (0x0018)` 写入 **`0x0000_0001`（`CORE_RST_MASK[0]=1`，保留 `G0: EXT_BASE[0..7]` 免重配；写 `0x8000_0001` `GLOBAL_RST` 则全清）**；
     - **`Cycle t1 + 1 .. t1 + m`（进入阶段 1 `ST_RESET_DRAIN`）**：若尚有在途事务，继续保持 `core_stop_fetch = 1` 与 `STATE = RUN (2'b01)` 直至 `!axi_inflight_any`；
     - **`Cycle t1 + m + 1`（进入阶段 2 并转入终态 `ST_IDLE (2'b00)`）**：`Global CSU` 发出单拍 `core_soft_rst_req` 归零核内 5 管道 FIFO、事件槽、`Loop/@AGU` 与 `G1..G6` Shadow CSR（精准恢复 `CSR_POSTOP_0..3 = 48'h0000_007F_FF80`），`CSU_CORE_STATUS[31:30]` 翻转回 **`ST_IDLE (2'b00)`**；Host 轮询确认 `IDLE` 并写 `IRQ_STATUS` RW1C 清灯后，即可无冷重启直接重跑合法模型；
     - **超时防 UAF 终极红线**：若总线上从端永久卡死导致 Host 轮询 `CSU_CORE_STATUS[31:30]` 超时仍停留在 `RUN (2'b01)`，`LinuxUioBackend` 单向转入 **`POISONED`** 终态，拒绝一切新作业且**严禁调用 `free_dma()` 归还 CMA 物理页**，从根源阻断孤儿写突发踩踏内核内存（Use-After-Free）。

---

### 4.4 Block Design 拓扑与 `npu_kv260_top.sv` 电气端口契约

```mermaid
flowchart TB
    subgraph ZYNQ_PS["ZynqMP 硬核 PS (Cortex-A53)"]
        HPM0["M_AXI_HPM0_FPD\n32-bit MMIO 主口"]
        HP0["S_AXI_HP0_FPD (128b)\n当前态直连 4GB DDR4"]
        HP1["S_AXI_HP1_FPD (128b)\nIter-3A 目标态第二口"]
        GIC["GICv2 中断控制器\npl_ps_irq0[0] (SPI 89)"]
        PLCLK["PS 时钟与复位源\npl_clk0 (+Iter-3A pl_clk1)"]
    end

    subgraph PL_FABRIC["XCK26 PL 可编程逻辑 (kv260_npu_bd)"]
        RST["proc_sys_reset:5.0\n同步释放 ap_rst_n"]
        SMC_C["smc_ctrl 控制互连桥\nAXI4-Lite @ 0xA000_0000"]
        SMC_D["smc_dma 数据互连桥\n当前态 128b / 48b"]
        SMC_D1["smc_dma1 / 256b 拆路桥\nIter-3A 目标态扩展"]
        TOP["npu_kv260_top 封装核\n当前单口单钟 / 目标双口双钟"]
    end

    PLCLK --> RST
    PLCLK -->|"pl_clk0 (Iter-3A +pl_clk1)"| TOP
    RST -->|"ap_rst_n"| TOP
    HPM0 --> SMC_C -->|"s_axil_* (16b/32b)"| TOP
    TOP -->|"m_axi_* (Iter-1 当前态)"| SMC_D --> HP0
    TOP -. "Iter-3A 双口扩展" .-> SMC_D1 -.-> HP1
    TOP -->|"irq_out (Level-High)"| GIC
```

**图 4-1：KV260 Vivado Block Design（`kv260_npu_bd`）PS–PL 总线、时钟复位与中断挂载拓扑图（显式区分 Iter-1 当前实现态实线 vs. Iter-3A 目标态虚线扩展）**

对照 **图 4-1**，BD 内各互联实体职责及 **Iter-1 当前实现态 vs. Iter-3A 目标态扩展** 边界 1:1 如下：
- **ZynqMP 硬核 PS（`ZYNQ_PS`）**：Quad Cortex-A53 运行 Ubuntu 22.04 LTS；`M_AXI_HPM0_FPD` 锁定 `32-bit`；**Iter-1 当前实现态**启用单时钟 `pl_clk0 = 100 MHz` 与单数据口 `S_AXI_HP0_FPD`（`128-bit = 16 B/cyc`, `1.6 GB/s`，全映射 `LOW 2G @ 0x0` + `HIGH 2G @ 0x0008_0000_0000`）；**Iter-3A 目标态扩展**同步激活 `pl_clk1 = 150–200 MHz`（独立驱动 `clk_core`）与第二从口 `S_AXI_HP1_FPD` 达成 `2×128b = 6.4 GB/s`。
- **复位与互联桥（`RST / SMC_C / SMC_D / SMC_D1`）**：`proc_sys_reset:5.0` 将 `pl_resetn0` 转为同步释放低有效 `ap_rst_n`；`smc_ctrl` 将 `HPM0` 转为 32-bit `AXI4-Lite` 锚定 `0xA000_0000`（`64 KB`）；**`smc_dma`** 承载当前态单路 `128b / 48b` 透传（`Outst = 8`）；**Iter-3A 目标态**增配 **`smc_dma1`**（双独立 `SmartConnect` 或 `256b` 拆路互连桥）规范桥接 `HP1`（严禁 RTL 主口绕过互连桥直连 PS 从口），并将总在途扩至 `Outst = 16`。
- **`npu_kv260_top` 薄封装核（`TOP`）**：零逻辑薄壳例化同源 `npu_top.sv`（`L1 = 256 KB [64×BRAM36]`、`ACC = 32 KB [16×BRAM36]`、`PHYS_K0 = 2/4 [512/1,024 DSP]`）；当前态仅暴露单时钟 `ap_clk` 与单主口 `m_axi_*`（`ASYNC_AXI_CDC = 0`），目标态在顶层扩展双时钟引脚 `ap_clk_core / ap_clk_axi`（`ASYNC_AXI_CDC = 1`）与双主口/拆路接口，读通道内 `ARID[3]=0 (IFETCH)` 与 `ARID[3]=1 (TMA_LD)` 共享复用，`irq_out` 高电平直连 GIC `SPI 89`。

**表 4-2：`rtl/soc_top/npu_kv260_top.sv` 锁定参数、四大端口组契约与 Iter-1 当前态 vs. Iter-3A 目标态边界**

| 接口分组 / 参数 | 信号名与位宽 | 锁定值 / 方向 | 硬件握手协议与阶段演进边界（当前态 vs. 目标态） |
| :--- | :--- | :---: | :--- |
| **编译期算力参数** | `PHYS_K0 / L1_KB / VEC_LANES` | `2 / 256 / 16` | **Iter-1 当前态**锁定 `KV260_ITER1_K2`；**Iter-3A 目标态**切换 `PHYS_K0=4, AXI_OUTSTANDING=16, ASYNC_AXI_CDC=1` |
| **编译期总线参数** | `AXI_DATA_W / ADDR_W / ID_W / OUTST` | `128 / 48 / 4 / 8` | 4-bit ID 高位静态路由：`arid[3]=1'b0` 为 `IFETCH`，`arid[3]=1'b1` 为 `TMA_LD`，`rid[3]` 零阻塞分流 |
| **时钟与同步复位** | 当前态：`ap_clk / ap_rst_n`<br>目标态：`ap_clk_core / ap_clk_axi` | `IN` (`1b` 各自) | **Iter-1 当前实现态**：单 `ap_clk` 同时接 `clk_core` 与 `clk_axi`（`CDC=0`）；**Iter-3A 目标态扩展**：顶层拆为独立双时钟引脚 `ap_clk_core (pl_clk1)` / `ap_clk_axi (pl_clk0)` 并开启 10 通道格雷码异步桥；`ap_rst_n` 经双域 2-FF (`ASYNC_REG=TRUE`) 同步释放 |
| **32b AXI4-Lite 从口** | `s_axil_{aw,w,b,ar,r}*` (`addr[15:0], data[31:0]`) | Slave (`IN/OUT`) | `64 KB` 寄存器窗口（`0x0000..0xFFFF`）；兼容任意 `awprot/arprot` 支持用户态 UIO；写 RO 或未定义偏移静默返 `2'b00 (OKAY)` |
| **AXI4 数据主口** | 当前态：单 `m_axi_*` (`48b/128b`)<br>目标态：双 `128b` 或 `256b` 拆路 | Master (`OUT/IN`) | **Iter-1 当前实现态**：单 `128b` 主口经 **`smc_dma`** 接 `HP0`（`axsize=3'd4, INCR, axlen ≤ 15, axcache=4'b0011`）；**Iter-3A 目标态扩展**：扩为双主口经双 `SmartConnect`（**`smc_dma + smc_dma1`**）或 `256b` 拆路互连桥双通 `HP0 + HP1`；非 `OKAY` 触发 `ld_discard_mode` 抽干并报 `IRQ_AXI_BUS_ERR` |
| **电平中断输出线** | `irq_out (1b)` | `OUT` | `irq_out = \|(csu_irq_status & csu_irq_enable)`，Level-High 高电平有效，直连 `pl_ps_irq0[0]`（GIC `SPI 89`） |

---

## 5. Linux 设备树、UIO 电平中断、分级 CMA 映射与实板端到端走查

### 5.1 驱动装配目标、精确 I/O 与端到端部署时序全景

- **子问题目标**：在 KV260 官方 Certified Ubuntu 22.04 LTS 上，以零树外私有内核驱动（`.ko`）、支持 `xmutil` 动态热加载的架构，向纯 C/C++ `LinuxUioBackend` 安全暴露 **`64 KB` MMIO 控制窗口、GIC `SPI 89` 硬件阻塞中断、分级 48-bit CMA 连续物理内存池及显式 EL0 ARM64 D-Cache 同步能力**。
- **精确 I/O**：输入 [`dts/npu_kv260.dtsi`](dts/npu_kv260.dtsi) 与 [`dts/shell.json`](dts/shell.json)；经 `dtc -@` 编译与 `xmutil loadapp` 注入内核 Live Device Tree 后，向 `3.3` 运行时与 `run_kv260_smoke.sh` 稳定输出 `/dev/uio0`、`/dev/udmabuf0` 与 `/sys/class/` 元数据。

为了直观打通“静态设备树装配 → 动态 Overlay 加载 → 单次实板作业（8 槽围栏 + EL0 Cache 维护 + GIC 四步防风暴） → `run_kv260_smoke.sh` 五步自动化验机 → 双终态异常排空恢复”的完整因果链，**图 5-1** 按三层阶段独立画透了实板软硬件协同闭环。

![KV260 实板 Linux Overlay 装配、UIO 四步防风暴与非一致性 CMA 推理排障闭环](../../docs/assets/fpga_23_linux_deploy_runtime_flow.svg)

**图 5-1：KV260 实板 Linux Overlay 装配、`/dev/uio0` 四步防风暴、非一致性 CMA Cache 屏障与双终态排空恢复闭环**

对照 **图 5-1** 六个编号区域（`①..⑥`），端到端实板闭环的逐框机理如下：
- **① 设备树唯一真源（`npu_kv260.dtsi`）**：三大 `fragment` 分别承载 `/fpga-full` PL 比特流烧写、`edge-npu@a0000000`（`generic-uio`, `64 KB`, `interrupts = <0 89 4>`）以及 `udmabuf0`（`64 MiB` 默认 CMA, `sync-mode = <1>`），且因物理总线走非一致性 `HP0`，**严禁声明 `dma-coherent`**；
- **② Kria `xmutil` 动态生命周期**：在内核 cmdline 携带 `uio_pdrv_genirq.of_id=generic-uio` 与分级 `cma` 预留的前提下，按 `unloadapp → loadapp npu_kv260_iter1` 顺序完成旧槽位释放、`fpga_manager` 烧录（`operating`）与 Live DT 探针绑定；
- **③ 用户态节点与 48-bit 高 DDR4 切片**：`/dev/uio0` 以 `Device-nGnRnE` 属性映射 `0xA000_0000`；`/dev/udmabuf0` 分配连续物理池（示例落入高 `2 GB` `0x0008_1000_0000`），全部切片（`Cmd / Wgt / Ctrl / In0 / Out`）首尾严格按 Cortex-A53 **`64 B` Cache Line** 隔离，未用槽清 `0`；
- **④ 单次作业五步时序闭环（`Step 1 → Step 5`）**：从双 CRC32 与全 8 槽围栏核验、门铃前 `DC CVAC + dsb sy`、武装 `uio0` 后敲门铃阻塞休眠、PL 高速折叠执行并等齐 `BRESP` 拉高 `SPI 89`、唤醒后先读 `IRQ_STATUS` 并 RW1C 清零+回读屏障确认 `irq_out == 0`，到读输出前 `DC CIVAC + dsb sy` 与 `0-ULP` 对拍，步步严丝合缝；
- **⑤ `run_kv260_smoke.sh` 五步自动化验机**：将 Overlay 加载、节点与属性审计、`--probe-only` 硬件自发现、`uio` vs `pv` 同包执行、`cmp -s` 零字节裁决及 `/proc/interrupts` 计数核对收口为单命令闭环；
- **⑥ 异常双终态排空与 `POISONED` 防 UAF**：清晰固化硬件异常入 `ST_FAULT_DRAIN → ST_FAULT(2'b11)` 采现场、软件写 `CSU_SOFT_RESET` 入 `ST_RESET_DRAIN → ST_IDLE(2'b00)` 热恢复，以及排空超时单向入 `POISONED` 禁调 `free_dma()` 的安全边界。

---

### 5.2 ZynqMP Linux 加速器驱动路线对比与量化反转条件

在嵌入式 ARM64 Linux 平台上打通用户态推理程序与 FPGA 加速核，既要提供安全稳定的 MMIO 控制通道、硬件电平中断唤醒与大块 48-bit 物理连续内存分配，又必须兼顾 Ubuntu 内核滚动升级的维护成本以及与未来量产芯片驱动的平滑演进。若首期仓促引入重型 Python 栈或私写树外内核模块，极易与量产纯 C/C++ 运行时契约脱节或引发内核态崩溃；因此本节对比了业界四类常见 Linux 驱动落地路线，并结合吞吐延迟与多租户隔离需求给出精确的量化反转门槛。

**表 5-1：ZynqMP Linux 加速器驱动与连续物理内存管理四类方案权衡及量化反转条件**

| 方案流派 | 工作机制 | 核心局限与我方选型结论 | 可量化结论反转条件（何时切换） |
| :--- | :--- | :--- | :--- |
| **1. PYNQ + XRT Python 栈** | 经重型 Python `Overlay` 与 XRT 守护进程托管比特流与内存 | **淘汰作为主链路**：无法直接验收面向嵌入式量产的零依赖纯 C/C++ `libnpu_runtime_kv260.a` | 仅在高校教学或纯 Python 快速原型演示、不考核量产 C Runtime ABI 时采用 |
| **2. 自研树外内核驱动（`.ko`）** | 手写 `platform_driver`、`dma_alloc_coherent` 与内核顶半部 ISR | **首期不采用**：Ubuntu 内核升级易致 `.ko` 签名失效/断编，内核态指针错误直接触发整板 Kernel Panic | 当产品从单进程评估转向**不可信多租户并发共享 NPU**，需要 SMMU/IOMMU 页表隔离与内核作业调度时，通过实现 `NpuHal` 8 原语无缝切入 Linux 主线 **`drivers/accel/` DRM 内核驱动** |
| **3. 裸 `mmap(/dev/mem)` + 轮询** | root 强映射物理地址、无中断、死循环轮询状态寄存器 | **严令禁止**：破坏内核页表保护、CPU 100% 空转无法验证 GIC 中断、且丧失标准 Cache 同步抽象 | 任何 Linux 工程环境均不反转（仅限无 OS 裸机 Bootloader 早期硬件通电测试） |
| **4（我方主选）：`xmutil` Overlay + `generic-uio` + `u-dma-buf` CMA** | 复用主线 `uio_pdrv_genirq`（MMIO + 阻塞 IRQ）与 `u-dma-buf`（48b CMA + `sync-mode=1`），核心逻辑留在纯 C `LinuxUioBackend` | **冻结采纳**：零内核崩机风险、真实锤炼非一致性 Cache 与 GIC 电平中断，且上层 8 原语 ABI 零改动兼容远期 DRM | ① 出现多租户隔离诉求 → 切换 `drivers/accel/` DRM；② 子图粒度切碎至 **`< 30 μs`** 使单次 `1–5 μs` UIO 中断握手税占比升至 **`> 15%`** → 演进为批处理命令队列 |

---

### 5.3 设备树物理契约、分级 CMA 带宽核算与 GIC 四步防风暴机理

1. **为什么 `npu_kv260.dtsi` 严禁声明 `dma-coherent`，且 ARM64 用户态 EL0 必须用 `DC CVAC / DC CIVAC + dsb sy`？**
   由于数据面直连绕过 ARM CCI-400 的非一致性 `S_AXI_HP0_FPD` 端口，CPU 写往普通 Cacheable 映射的 `.npub` 指令与输入激活会滞留在 Cortex-A53 L1/L2 D-Cache 脏行中；同理，NPU `TMA_STORE_2D` 写回 DDR4 的结果若撞上 CPU 残留旧缓存行，CPU 读回将拿到过期脏数据。因此 `npu_kv260.dtsi` **刻意不加 `dma-coherent`** 并为 `udmabuf0` 锁定 **`sync-mode = <1>`**。同时，ARMv8 架构规定 `DC IVAC`（纯作废不写回）属于 **EL1 特权指令**——在用户态 EL0 调用会立刻触发 **`SIGILL` 非法指令崩溃**，且若缓冲区未严格按 `64 B` Cache Line 隔离还会直接丢弃同缓存行内邻接宿主机变量的脏写。因此 `LinuxUioBackend` 强制全部 DMA 切片首尾 `64 B` 对齐，敲门铃前执行 **`DC CVAC + dsb sy`**（Clean 推脏入 DDR4），收到 `ALL_DONE` 中断后读输出前执行 **`DC CIVAC + dsb sy`**（Clean & Invalidate 安全作废旧行）。
2. **分级 CMA 预算与诚实端口带宽物理上限（对齐 L1 `docs/fpga_bringup.md §2.3`）**：
   - **`KV260_ITER1_K2`（`1×128b @ 100 MHz`）**：理论端口峰值 **`1.6 GB/s`**（有效 `~1.1–1.2 GB/s`），默认 `udmabuf0 = 64 MiB`（`cma=256M`），专项承接 2-Layer MLP 与视觉子图冒烟；
   - **`KV260_ITER3A_K4`（`2×128b @ 200 MHz`）**：理论端口峰值 **`6.4 GB/s`**（有效 `~4.2–4.8 GB/s`），主力视觉 `YOLOv8s` 与 `Qwen2.5-0.5B` 配 **`512 MiB` CMA**；评估 `Qwen2.5-3B W4A8`（约 `1.5–1.7 GB` 权重）时**必须切无头模式关闭 Ubuntu GUI 并配置 `1.8–2.2 GiB` CMA**，受片外带宽物理天花板制约，实板 Decode 诚实吞吐预期为 **`~0.8–2.5 tok/s`**。
3. **为什么 GIC `SPI 89` 高电平中断（Level-High）必须严守“四步清灯重武装序”？**
   `irq_out` 为组合高电平有效信号（设备树声明 `interrupts = <0 89 4>`，其中 `4` 表示 `IRQ_TYPE_LEVEL_HIGH`）。当 `HALT` 或异常拉高 `irq_out` 时，内核 `uio_pdrv_genirq` 硬中断服务程序会立即调用 `disable_irq_nosync(irq)` 在 GIC 层屏蔽 `SPI 89`（防止高电平持续触发死循环锁死 CPU）并唤醒用户态 `read(/dev/uio0)`。用户态驱动**必须严守四步顺序**：
   - **第 1 步**：敲门铃前，调用 `write(/dev/uio0, &one, 4)` 解除 GIC 屏蔽武装中断；
   - **第 2 步**：写 `CSU_DOORBELL = 1` 并阻塞在 `poll / read(/dev/uio0, &cnt, 4)`；
   - **第 3 步（防风暴生死线）**：唤醒后先读 `status = MMIO[CSU_IRQ_STATUS]` 保存中断原因，紧接着**立刻写 `MMIO[CSU_IRQ_STATUS] = status`（RW1C 清零）并执行一次 MMIO 回读屏障确认物理 `irq_out` 已跌回低电平 `0`**；
   - **第 4 步**：直到下一次发单前（已确认 `irq_out == 0`），才再次调用 `write(/dev/uio0, &one, 4)` 重开 GIC 中断。若在第 3 步清灯前就重武装 `/dev/uio0`，尚未撤除的高电平会在微秒内引爆虚假二次中断风暴。

---

### 5.4 `npu_kv260.dtsi` 关键契约片段与 `mlp2_16x64x64_res.npub` 实板数值走查

[`fpga/kv260/dts/npu_kv260.dtsi`](dts/npu_kv260.dtsi) 与 [`dts/shell.json`](dts/shell.json)（`XRT_FLAT` 单槽应用清单）构成全仓唯一设备树真源（`fragment@0` 指向 `/fpga-full` 加载 `npu_kv260_iter1.bit.bin`），其中控制面 UIO 与数据面 CMA 的冻结契约片段如下：

```dts
edge_npu0: edge-npu@a0000000 {
    compatible = "generic-uio";  reg = <0x0 0xa0000000 0x0 0x00010000>;
    interrupt-parent = <&gic>;   interrupts = <0 89 4>; /* GIC SPI 89, Level-High; 严禁加 dma-coherent */
};
udmabuf0 {
    compatible = "ikwzm,u-dma-buf";  device-name = "udmabuf0";
    size = <0x04000000>;             sync-mode = <1>;   /* 默认 64 MiB CMA, 强制显式 Cache 维护 */
};
```

**端到端实板内存切片与 MMIO 寄存器权威数值走查（`mlp2_16x64x64_res.npub`，对齐 L1 与 `3.3 §5.1`）**：

设板端加载 Overlay 后，通过 `cat /sys/class/u-dma-buf/udmabuf0/phys_addr` 读得内核在 **ZynqMP 高 `2 GB` DDR4 区间** 分配的连续物理池首址为 **`0x0008_1000_0000`**（验证 `bit[35]=1` 48-bit 寻址零截断）。待运行镜像为默认 `--wgt-quant per_channel` 编译的权威基准包 **`mlp2_16x64x64_res.npub`**（总长 **`9,920 B`** = `128 B Header + 528 B CmdStream[66条] + 48 B Pad + 9,216 B WeightBlob`，`SW-ECO-03` 偏移 `0x58–0x6F` 声明 `ext_io_min_bytes = {1024, 1024, 0}`，双 IEEE CRC32 为 **`0x4e401961 / 0xad8a9078`**；若加载 `0x58–0x6F == 0` 的 Iter-1 旧包，则头 CRC32 为兼容值 `0x948a92c0`、载荷 CRC32 同为 `0xad8a9078`，Runtime 自动回退静态指令扫描推导最小跨度，`arena_size = 0 B`）。经全 8 槽 `64 B` 对齐切片与围栏核验后，真实物理地址、MMIO 读写值与实测周期如下表闭合：

**表 5-2：实板单次推理 `udmabuf0` 物理切片与 `Global CSU` MMIO（基址 `0xA000_0000`）权威数值快照表**

| 物理切片 / 寄存器符号 | 偏移 / 64B 对齐物理地址 | 写入或读回的 32-bit 精确十六进制值 | 硬件消费方与验证意义 |
| :--- | :---: | :---: | :--- |
| **`CSU_ISA_VER` / `CSU_SKU_GEOM`** | `MMIO + 0x0000` / `+ 0x000C` | 只读探测：`0x0101_0000`（`ISA v1.0`） / **`0x1040_0448`** | 三轴协商：确认 `1 Core, 256 KB L1`，逻辑 `16×8×16` 对 `PHYS_K0=2` 透明 |
| **`CSU_IRQ_ENABLE`** | `MMIO + 0x0014` | 写 `0x0000_007F` | 使能全部 7 源硬件中断，并先 `write(/dev/uio0, 1)` 武装 `SPI 89` |
| **`CmdStream` 指令区** | `DMA + 0x0000` → `0x0008_1000_0000` | `CMD_BASE_LO = 0x1000_0000`<br>`CMD_BASE_HI = 0x0000_0008`<br>`CMD_LEN     = 0x0000_0210` (`528 B`) | 高 16 位 `0x0008` 原样打上 `m_axi_araddr[47:32]` 命中 `HP0_DDR_HIGH`（偏移 `0x0040..0x0048`；`66×8 B` 对齐 `576 B` 至 `+0x0240`） |
| **`EXT_BASE_0`（静态权重包）** | `DMA + 0x0240` → `0x0008_1000_0240` | `LO = 0x1000_0240`, `HI = 0x0000_0008` | 存放 `9,216 B` 6D 分形 `W1/W2/Bias/Scale/ZP`（占 `0x0240..0x263F`） |
| **`EXT_BASE_3`（动态控制槽）** | `DMA + 0x2640` → `0x0008_1000_2640` | `LO = 0x1000_2640`, `HI = 0x0000_0008` | 绑定 `64 B` `npu_ctrl_slot_t`（`seq_pos = 0`，占 `0x2640..0x267F`） |
| **`EXT_BASE_4`（用户输入 `X`）** | `DMA + 0x2680` → `0x0008_1000_2680` | `LO = 0x1000_2680`, `HI = 0x0000_0008` | 存放 `1,024 B` 输入（匹配 `ext_io_min_bytes[0]=1024`），敲门铃前执行 `DC CVAC + dsb sy` |
| **`EXT_BASE_5`（模型输出 `Y`）** | `DMA + 0x2A80` → `0x0008_1000_2A80` | `LO = 0x1000_2A80`, `HI = 0x0000_0008` | 存放 `1,024 B` 输出（匹配 `ext_io_min_bytes[1]=1024`），中断后先 `DC CIVAC + dsb sy` 再对拍 |
| **`EXT_BASE_1, 2, 6, 7`** | `MMIO + 0x0108..0114, 0130..013C` | 全部强制写 **`0x0000_0000`** | 未用槽清零，防止残留物理指针引发无 SMMU 越界访存 |
| **`CSU_DOORBELL`** | `MMIO + 0x004C` | 写 `0x0000_0001` | 触发 Core 0 启动执行并阻塞 `read(/dev/uio0)` |
| **`CSU_IRQ_STATUS` / `PERF_CYCLE`** | `MMIO + 0x0010` / `+ 0x0180` | 唤醒读 `0x0000_0001 (ALL_DONE)` → 写 `0x1` RW1C + 回读确认 `0`；`PERF_CYCLE_LO = 0x0000_08F8` | 权威实测 **`2,296 cyc`（`@ 100 MHz = 22.96 μs`）**，与 L1 `docs/fpga_bringup.md §1.3`、`3.3 §5.1` 及 `CA Model (2,186 cyc, -4.79%)` 100% 对齐 |

---

## 6. Vivado XDC 约束体系、`GATE-FPGA-04` 物理断言与实板验收矩阵

### 6.1 时序收敛目标、L1 测试维度承接与 Vivado 批处理物理签核流

- **承接 L1 总体测试维度**：L1 [5. FPGA 总设计 §4.1](../../docs/fpga_bringup.md) 确立了 FPGA 域六大总体测试维度（① 跨 `PHYS_K0` 折叠等价、② 硬件原语吸收与防退化、③ 时序/CDC 零漏约束与供电热安全、④ 48-bit 分段 DDR4 与两阶段排空、⑤ ARM64 EL0 非一致性 Cache 与 GIC 电平中断防风暴、⑥ 长稳回归与 `CA Model` 实板校准）。本章在 L3 层将其固化为 **XDC 零漏约束机理 → `GATE-FPGA-01..04` 前置拦截（重点拆解 `GATE-FPGA-04` 四项物理硬断言）→ `TC-FPGA-01..06` 实板边界不变量矩阵**。
- **精确 I/O**：输入通过 `G2-Sim` 与 `GATE-FPGA-01..03` 的同源 `rtl/`、`create_bd.tcl` 与 `kv260_iter1.xdc`；输出 `WNS ≥ 0.000 ns, TNS = 0, WHS ≥ 0, FAILED_NETS = 0, LATCHES = 0`、零 CDC/Methodology 严重告警、功耗 `≤ 15.0 W / Tj ≤ 85.0 °C` 的 7 份签核报告及实板全绿记录。

**图 6-1** 完整拆解了 Vivado 无头批处理实现流如何从第一性原理拦截“裸 `-quiet` 吞错、格雷码误用 `set_false_path`、DSP 未吸收/L1 退化为 FF、Debug ILA 污染签核与二态仿真盲区”五大物理陷阱。

![Vivado 无头批处理物理实现流、XDC 零漏约束与 GATE-FPGA-04 四项硬断言闭环](../../docs/assets/fpga_23_vivado_flow_gate04.svg)

**图 6-1：Vivado 无头批处理物理实现流、XDC 零漏约束与 `GATE-FPGA-04` 四项物理硬断言闭环图**

对照 **图 6-1** 顶部三张痛点卡与底部四阶段流水线（`① → ④`）：
- **痛点前置曝光**：明确揭示 XDC 静默 0 匹配、格雷码多比特偏斜超 1 拍、无同步吸收 `DSP48E2` / `200 万+` L1 触发器爆炸、Debug ILA 扭曲签核数据以及二态仿真漏检 `X` 态五类高危隐患；
- **阶段 ①（`create_bd.tcl`）**：构建 `xck26-sfvc784-2LV-c` BD，按 `KV260_BUILD_MODE` 严格隔离 Release（签核）与 Debug（`system_ila ≤ 10% BRAM`），加载零裸 `-quiet` 的 `kv260_iter1.xdc`；
- **阶段 ②（`synth_1` 综合后快失败）**：在耗时 20–40 分钟的布局布线**之前**立即执行断言 ①（匹配数 `> 0` 且 `ASYNC_REG=TRUE`）、断言 ② 综合段（分级 DSP/LUT/BRAM 水位）与断言 ③（扫描 `runme.log` 零 `DSP48E2 register not absorbed` 且 L1/ACC `FF ≤ 4,096`），发现结构退化秒级熔断；
- **阶段 ③（`impl_1` 实现签核）**：按 `Iter-1 / Iter-3A` 执行对应布线优化策略，输出 7 份权威报告并硬断言 `WNS ≥ 0 / TNS = 0 / WHS ≥ 0 / FAILED_NETS = 0 / LATCHES = 0`、`report_cdc & methodology = 0 Critical Warning` 及 `Total Power ≤ 15.0 W / Tj ≤ 85.0 °C`；
- **阶段 ④（`xsim` 四态抽查与 `export_pkg.tcl` 打包）**：由 Vivado `xsim` 补齐 Verilator 二态仿真对无复位算术链与未初始化 BRAM 上电 `X` 态的验证盲区，再经 `bootgen` 与 `dtc -@` 导出四件套固件包。

---

### 6.2 两阶段时序演进路线对比与可量化反转条件

将大型参数化 NPU 搬上中小规模 FPGA 评估板时，系统软件联调风险（UIO 权限、48-bit DDR4 映射、EL0 Cache 刷洗、GIC 电平清灯）与高密度物理收敛风险（`>85%` DSP 拥塞、`200 MHz` 异步 CDC 偏斜与关键路径违例）具有完全不同的失效表征。若把两类风险混在首次带板阶段一起消化，单次 Vivado 30 分钟长编译环会把联调周期拉长数倍；反之若永远停留在低频冒烟，又会丢失对量产 ASIC 关键路径的物理预警。因此必须通过两阶段正交演进解耦风险，并在下表明确路线反转条件。

**表 6-1：FPGA 原型带板时序与容量演进策略对比及量化反转条件**

| 演进策略 | 具体做法 | 工程后果与选型结论 | 可量化结论反转条件 |
| :--- | :--- | :--- | :--- |
| **策略 A：首轮一步到位硬冲最高频与最大阵列** | 首次进 Vivado 即塞满 `85%+` DSP（`K0=4 @ 200 MHz`）并开异步双时钟 | **严禁采用**：实板失败时驱动 Cache、48-bit 寻址、CDC 漏约束与高密度布线违例五重耦合，排障周期倍增 | 仅当项目已复用成熟的第三方验证板级外壳（驱动与 DMA 100% 免调）时考虑 |
| **策略 B：全程停留在 `100 MHz` 小阵列** | 跑通 `K0=2 @ 100 MHz` 冒烟即止步 | **不采用**：`10.0 ns` 周期过于宽松，无法提前暴露高频下 `16-Bank L1 Crossbar` 与 `PPU` 真实布线瓶颈 | 仅当项目不规划 `Iter-3A` 实板大模型评估且无 ASIC 关键路径预警诉求时止步 |
| **策略 C（我方主选）：两阶段正交解耦收敛** | **`Iter-1`（`K0=2 @ 100 MHz`, `CDC=0`, 单口 `HP0`）** 专项攻克软硬系统全链路 → **`Iter-3A`（`K0=4 @ 150–200 MHz`, `CDC=1`, 双口 `HP0+HP1`）** 专项攻克高密度 DSP 与异步高频收敛 | **冻结采纳**：系统联调风险与高频物理收敛风险完全正交解耦 | 若 `Iter-3A` 在 `Performance_ExplorePostRoutePhysOpt` 下仍无法于 `150 MHz` 收敛 `WNS ≥ 0`（或 DSP `> 90%`），触发加装 Pblock / `KV260_DSP_DUAL_PACK=1` 或切换 `XCZU7EV` |

---

### 6.3 XDC 约束设计第一性原理与两阶段关键路径收敛

在 Vivado 物理实现中，**错误的 XDC 约束比没有约束更危险**——它会让静态时序分析报告呈现虚假的 `WNS ≥ 0` 全绿，却在实板上随机触发亚稳态数据损坏。`fpga/kv260/xdc/kv260_iter1.xdc` 从第一性原理出发锁定四条约束铁律：

1. **铁律一 · 严禁对关键约束使用裸 `-quiet` 静默吞错**：
   许多工程脚本习惯在 `get_cells -quiet *rst_sync*` 上顺手加 `-quiet` 以避免 Vivado 报错。一旦上游 RTL 重构了例化层级名（例如把 `u_sync` 改为 `u_rst_sync`），`get_cells` 返回空列表却被 `-quiet` 静默吞掉，导致同步触发器彻底失去 `ASYNC_REG` 与 CDC 延迟约束而工具全程无报错！本仓 XDC 严禁裸 `-quiet` 掩盖零匹配，并由 `synth_impl.tcl` 断言 ① 在综合后主动统计 `mac_pe`、`bank_mem`、`acc_mem`、`rst_*_sync`、`irq_sync_q` 与 `async_fifo_gray` 的真实匹配数量，**任一为 `0` 立即 `error` 熔断**。
2. **铁律二 · 格雷码跨时钟指针强制 `set_max_delay -datapath_only` + `set_bus_skew`，严禁 `set_false_path`（数值推演）**：
   格雷码异步 FIFO（`async_fifo_gray`）单比特翻转安全性的隐藏物理前提是：**多比特格雷码总线从源时钟寄存器到目标 2-FF 同步器第一级触发器的最大布线延迟差（Bus Skew），必须严格小于 `1` 个源时钟周期 $T_{\text{src}}$**！若对其误用 `set_false_path`，布局布线器会彻底放弃优化这组走线——设 `clk_core = 200 MHz`（$T_{\text{core}} = 5.0\text{ ns}$），若写指针 `wr_gray_q[0]` 走线耗时 `1.2 ns` 而 `wr_gray_q[2]` 绕远路耗时 `7.8 ns`（偏斜 `6.6 ns > 5.0 ns`），当连续两拍写操作依次翻转 `bit[0]` 与 `bit[2]` 时，目标时钟域的同一采样沿会同时看到**“最新拍的 `bit[0]` 与两拍前的旧 `bit[2]`”**，彻底击穿格雷码单比特跳变不变量，采出幽灵指针导致 FIFO 空满崩溃！
   因此，在 `Iter-3A`（`clk_core = 200 MHz` / `T = 5.0 ns`, `clk_axi = 100–150 MHz`）开启 `ASYNC_AXI_CDC = 1` 时，XDC 对每组格雷码跨域路径精确施加：
   - **`set_max_delay -datapath_only 5.000`**（限制纯数据通路绝对延迟 `≤ min(T_core, T_axi) = 5.0 ns`，不计源/目的时钟偏斜）；
   - **`set_bus_skew 4.500`**（硬性钳制同组格雷码各比特间最大延迟差 `≤ 4.5 ns < 5.0 ns`，预留 `0.5 ns` 裕量确保永不跨拍错位）；
   - 同步器两级触发器全量标注 **`ASYNC_REG = TRUE`**，确保布局器将其紧锁在同一 Slice 内，同时防止优化器将其拆散或复制。
3. **铁律三 · 原语精确锚定与防退化**：
   - `mac_pe` 独立叶子核匹配 `USE_DSP = YES`（替代对展开数组无效的通配符 `*mac_prod*`）；
   - `*u_l1_xbar*/*bank_mem*` 与 `*u_mxu*/*acc_mem*` 显式锚定 `RAM_STYLE = BLOCK`，配合综合后层级原语断言，杜绝 256 KB L1 或 32 KB ACC 静默退化为数百万触发器。
4. **铁律四 · `xsim` 四态（`0/1/X/Z`）复位释放抽查**：
   由于 `mac_pe` 数据通路无异步复位且 `BRAM36` 上电内容未清零，二态仿真器（Verilator 默认初值 `0`）无法暴露上电未知态 `X` 沿组合逻辑串扰控制握手线的隐患。因此在出流前通过 Vivado `xsim` 执行四态抽查，严格核验 `ap_rst_n` 释放及首次推理期间 `m_axi_arvalid / awvalid / wvalid / wstrb`、`l1_we` 与 `irq_out` 全程 **`0` 个 `X / Z` 态泄露**。

**表 6-2：Iter-1（`KV260_ITER1_K2`）与 Iter-3A（`KV260_ITER3A_K4`）物理实现及关键路径收敛对照表**

| 收敛维度 | Iter-1 首次上板冒烟（`KV260_ITER1_K2`） | Iter-3A 量产级实板终验（`KV260_ITER3A_K4`） | `.xdc` / RTL 物理落地机制 |
| :--- | :--- | :--- | :--- |
| **时钟与 CDC 拓扑** | 单时钟 `pl_clk0 = 100 MHz`（`10.0 ns`），`ASYNC_AXI_CDC = 0`，仅复位同步链受控 | 双独立时钟：`clk_axi = 100/150 MHz`（`HP0+HP1`），`clk_core = 150–200 MHz`（`6.67–5.0 ns`），`ASYNC_AXI_CDC = 1` | `kv260_iter1.xdc` 零裸 `-quiet` 约束 `rst_*_sync / irq_sync_q / async_fifo_gray` 为 `ASYNC_REG TRUE`；双时钟格雷码指针强制 `set_max_delay -datapath_only 5.000` + `set_bus_skew 4.500`（禁 `set_false_path`） |
| **256 KB L1 & ACC 存储推断** | `RAM_STYLE BLOCK` 映射 `64×RAMB36E2`（L1）+ `16×RAMB36E2`（ACC），`10 ns` 裕量充裕 | 关键路径位于 `16-Bank BRAM 输出 → 16:1 256-bit 读交换矩阵 → MXU IBUF` | XDC 锚定 `*u_l1_xbar*/*bank_mem*` 与 `*u_mxu*/*acc_mem*`，综合后断言 L1 `≥ 64 BRAM36 (FF ≤ 4,096)`、ACC `≥ 16 BRAM36 (FF ≤ 4,096)` |
| **`MXU` 3 级 `mac_pe` 与 DSP48E2** | `USE_DSP YES` 映射 `512` 颗 MXU DSP + `32` 颗辅助 DSP（`544/1,248 = 43.6% ≤ 60%`） | `1,024` 颗 MXU DSP + `48` 颗辅助 DSP（`1,072/1,248 = 85.9% ≤ 90%`），配合 `PCOUT→PCIN` 同列级联与 Pblock/`PhysOpt`（或双打包 `≤ 65%`） | XDC 精准匹配 3 级叶子核 `mac_pe`；无异步复位数据通路确保 **`0` 条 `DSP48E2 register not absorbed`** |
| **Release vs Debug ILA 隔离** | 默认 `KV260_BUILD_MODE=release`（`0` ILA）；在线抓波切 `debug` 插入 `1024-deep system_ila` | 同样严格隔离：Debug 仅用于板端排障，Release 纯净无 ILA 专攻 `150–200 MHz` 时序与功耗签核 | `create_bd.tcl` 分支构建，`synth_impl.tcl` 硬断言 Debug 下 **ILA BRAM ≤ 10%（≤ 14.4 块）**，`export_pkg.tcl` 导出 Debug 包打印警示 |
| **Vivado 策略与供电热签核** | `Vivado Synthesis Defaults` + `Performance_Explore`；实估功耗 `~4–6 W` | `Flow_PerfOptimized_high` + **`Performance_ExplorePostRoutePhysOpt`**（高扇出复制与重定时） | `report_power` 硬断言片上总功耗 **`≤ 15.0 W`**（满足 `12V/3A = 36 W` 与 K26 SOM `25 W` 轨）且商业级结温 **`Tj ≤ 85.0 °C`** |

---

### 6.4 四道前置准入门禁、`GATE-FPGA-04` 四项硬断言与 `TC-FPGA-01..06` 实板验收矩阵

未集齐以下四道递进式自动化门禁签核（**表 6-3**），严禁导出 `.bit.bin` 上板盲调。其中 `GATE-FPGA-04` 由 `synth_impl.tcl` 在综合后与实现后自动执行四项物理硬断言（**表 6-4**），任一指标不达标立即以 `error` 非零退出码熔断构建。

**表 6-3：KV260 上板前四道不可跳闸自动化准入门禁（`GATE-FPGA-01..04`）**

| 门禁编号 | 责任与联动席位 | 执行工具与检查口径 | 一票否决红线标准 |
| :--- | :---: | :--- | :--- |
| **`GATE-FPGA-01`** | `4.4` + `2.2` | 板级 Host C Runtime 链接 Verilator `Vnpu_top`（分别编译 `PHYS_K0=8` 与 `PHYS_K0=2`）对拍 `PVBackend` | 同一份 `.npub` 三方输出 **0 字节差异（`0-ULP`）**，`mlp2` 实测 `1,799 / 2,296 cyc` |
| **`GATE-FPGA-02`** | `2.2` + `2.3` | `yosys` + `scripts/audit_rtl_depth.py --top all --phys-k0 2` 综合结构与组合深度审计 | **`0 $_DLATCH`**、**`0` 条 `Replacing memory`**、`0` 组合环，关键模块 `ltp` 达标 |
| **`GATE-FPGA-03`** | `4.1 HW DV` | 随机反压下跑内联 8 规则 `Axi4ProtocolChecker`（`AMBA IHI 0022E`）+ x86 Vivado `xsim` 四态（`0/1/X/Z`）抽查 | **`0` AXI4 协议违例**（无跨 4KB、无超 16-beat、无 `VALID` 撤回）；复位释放后 `0` `X/Z` 态泄露至控制握手线 |
| **`GATE-FPGA-04`** | `2.3 FPGA`（`2.2+1.2` 复核） | `vivado -mode batch -source fpga/kv260/tcl/synth_impl.tcl` 内建 4 项物理硬断言（表 6-4）与 7 份报告签核 | **`WNS ≥ 0, TNS = 0, WHS ≥ 0, FAILED_NETS = 0, LATCHES = 0`**，表 6-4 全部 4 项物理断言 100% PASS |

**表 6-4：`fpga/kv260/tcl/synth_impl.tcl` 综合后与实现后四项物理硬断言细则与精确判据（任一违例立即 `error` 熔断）**

| 断言编号 | 执行时机 | Tcl 核查对象与实算逻辑 | 硬性通过判据（违例即熔断退出） |
| :---: | :---: | :--- | :--- |
| **断言 ①** | **综合后**（快失败） | 查询综合网表对象列表，统计 `mac_pe / DSP48E2`、L1 `bank_mem`、ACC `acc_mem`、`rst_*_sync`（及 `KV260_ASYNC_CDC=1` 时的 `irq_sync_q` 与 `async_fifo_gray` 同步 FF）实际命中数，并逐个读回 `ASYNC_REG` 属性 | 所有关键约束命中数 **`> 0`**（`rst_sync ≥ 2`，`CDC=1` 时 `irq_sync_q ≥ 2`），且同步链触发器 100% 实挂 **`ASYNC_REG == TRUE`**，彻底根除裸 `-quiet` 漏匹配 |
| **断言 ②** | **综合后 + 实现后** | 解析 `report_utilization` 与原语网表计数，按 `KV260_PHYS_K0` 与 `KV260_DSP_DUAL_PACK` 分级核算 DSP48E2 规模、全片 LUT/BRAM/URAM 占比及 Debug 模式 ILA 开销 | • **`K0=2`**：`MXU DSP ≥ 512` 且全片 DSP **`≤ 60%`**<br>• **`K0=4`**：`MXU DSP ≥ 1,024` 且全片 DSP **`≤ 90%`**（`DUAL_PACK=1` 时 `≥ 512` 且 `≤ 65%`）<br>• **全片公共红线**：`LUT ≤ 70%`, `BRAM36 ≤ 75%`, `URAM288 ≤ 75%`<br>• **Debug 构建**：`ILA BRAM36 ≤ 10%`（`≤ 14.4` 块） |
| **断言 ③** | **综合后**（快失败） | 正则扫描 `synth_1/runme.log` 捕获未吸收寄存器告警，并按模块层级统计 `u_l1_xbar` 与 `u_acc_sram` 内的 `RAMB36E2 / URAM288 / FD*` 触发器实数 | 日志中 **`0` 条 `DSP48E2 register not absorbed`**（含同类 `not absorbed into DSP`）；`u_l1_xbar` 映射 **`≥ 64 BRAM36 (0 URAM)`** 且 **`FF ≤ 4,096`**；`u_acc_sram` 映射 **`≥ 16 BRAM36 (0 URAM)`** 且 **`FF ≤ 4,096`** |
| **断言 ④** | **实现后**（最终签核） | 解析 `timing_summary.rpt`、`cdc.rpt`、`methodology.rpt`、`power.rpt` 与 `drc.rpt`，提取最差时序裕量、未布通网络数、锁存器数、严重告警数及功耗结温 | **`WNS ≥ 0.000 ns, TNS = 0.000 ns, WHS ≥ 0.000 ns, FAILED_NETS = 0, LATCHES = 0`**；`report_cdc` **`0` Critical Warning**；`report_methodology` **`0` Critical Warning**；`report_power` **`Total On-Chip Power ≤ 15.0 W`** 且 **`Tj ≤ 85.0 °C`** |

四道前置门禁全部签核并产出 Release 固件包后，由 `2.3` 协同 `3.3 / 4.4` 在物理 KV260 开发板上按 **表 6-5** 由浅入深完成 6 项实板边界验收（全量系统盲测矩阵由 [4.4 Sys/E2E 详设](../../verif/docs/4.4_sys_e2e_qa_lld.md) 统一维护）。

**表 6-5：KV260 实板 Bring-up 递进式验收边界矩阵（`TC-FPGA-01..06`）**

| 用例编号 | 承接 L1 维度与验收场景 | 实板输入激励与探测动作 | 硬性通过判据 |
| :--- | :--- | :--- | :--- |
| **`TC-FPGA-01`** | Overlay 加载与 MMIO 自发现 | `sudo xmutil loadapp npu_kv260_iter1` 后运行 `npu_mlp_smoke --backend uio --probe-only`，并回环写读 8 槽 48-bit `CSU_EXT_BASE` | `/dev/uio0 (edge-npu)` 与 `/dev/udmabuf0 (64 MiB, sync_mode=1)` 存在；`ISA_VER = 0x0101_0000`、`CAP_MASK = 0x1`、`SKU_GEOM = 0x1040_0448`，8 槽寄存器读写 100% 精确 |
| **`TC-FPGA-02`** | 维度 5 · 最小 `HALT` 中断与四步防风暴闭环 | 下发仅含 `NOP + HALT(notify=1, code=0x5A)` 的 `16 B` 最小指令流，监控 `/proc/interrupts` | `/dev/uio0` 阻塞 `read` 毫秒级唤醒；`IRQ_STATUS.ALL_DONE = 1`、`COMP_CODE = 0x5A`；RW1C 清灯 + 回读确认 `0` 后，`/proc/interrupts` 中 `edge-npu` 增量严格为 `1`，零中断风暴 |
| **`TC-FPGA-03`** | 维度 4 / 5 · 48-bit 高段跨 `4 KB` DMA 与脏 Cache 毒化 | 在 `udmabuf0` 高 `2 GB` 区间（`0x0008_xxxx_xxxx`）构造起始地址紧贴 `0x0FC0` 跨 `4 KB` 的 `TMA_LOAD_2D → TMA_STORE_2D` 搬运，并在输出区预填毒化哨兵驻留 CPU D-Cache | `HP0` 零 `AXI_BUS_ERR`；EL0 `DC CVAC / DC CIVAC + dsb sy` 后 `0` 次 `SIGILL`、100% 穿透毒化哨兵，回读数据与源缓冲逐字节一致 |
| **`TC-FPGA-04`** | 维度 1 · 单算子尾块 GEMM + Bias + ReLU | 下发对齐 `(32, 64, 32)` 与非 16 对齐尾块 `(13, 64, 25)` 单层 `.npub`（含非零 `act_zp` 行尾填充） | `LinuxUioBackend == PVBackend` 严格 **`0-ULP`** 逐字节一致 |
| **`TC-FPGA-05`** | 维度 1 / 6 · 主验收：真实 `.onnx → .npub` 多轮连续推理与 PMU 校准 | 运行 `run_kv260_smoke.sh` 加载标准 `mlp2_16x64x64_res.npub`（`9,920 B`，`Iter-3A` 扩至 `YOLOv8s + Qwen2.5-0.5B / 3B` 切片），背靠背连续执行 `10` 轮 | `10` 轮输出与 `PVBackend` **100% `0-ULP`**，无跨轮 L1/ACC/CSR 脏态串扰；实测 `CSU_PERF_CYCLE` 锚定 **`2,296 cyc`（`@ 100 MHz = 22.96 μs`）** 抖动 `< 5%`，与 `1.4 CA Model (kv260)` 偏差 `< 15%` |
| **`TC-FPGA-06`** | 维度 4 · 硬件异常注入、双终态排空与 `CSU_SOFT_RESET` 热恢复 | 注入非法指令（`CLASS=0xF`）与 `L1_OOB`（`0x2000`）触发 `ST_FAULT_DRAIN → ST_FAULT (2'b11)` → 只读采 Crash Dump → 写 `CSU_SOFT_RESET=0x1` 触发 `ST_RESET_DRAIN → ST_IDLE (2'b00)` → 立即重跑 `TC-FPGA-05` | 精确锁存 `fault_pc` 与异常位（故障态不自动回 `IDLE`）；软复位排空期间 `STATE` 恒报 `RUN (2'b01)`，**`HP0` 零挂死无需重启板卡**，归 `IDLE` 后重跑合法 MLP 100% `0-ULP` 恢复（同步在超时注入下验证 `POISONED` 禁调 `free_dma()`） |

---

### 6.5 设计边界、已知局限与实测台账回填约定

任何工程原型平台都存在客观的物理资源上限与阶段性边界，隐瞒这些边界会在后续实板大模型评估或跨团队交付时引发预期错配。本节集中披露 `2.3` KV260 物理实现方案在单/双端口分期演进、高密度 `PHYS_K0=4` 布线余量、单租户 UIO 与 `4 GB` 共享内存约束、以及离线开发机无 x86 Vivado 实测数据四个维度上的显式取舍，并明确对应实测报告回填 L1 验收台账的唯一口径。

**表 6-6：`2.3` KV260 物理实现显式取舍、已知局限与演进路径清单**

| 维度 | 当前阶段显式取舍 / 已知局限 | 工程依据与后续演进路径 |
| :--- | :--- | :--- |
| **1. `Iter-1` 当前实现态 vs. `Iter-3A` 目标态扩展** | **Iter-1 当前实现态**：`npu_kv260_top` 仅暴露单时钟 `ap_clk` 与单 `128b m_axi_*` 经 **`smc_dma`** 接 `HP0`（`KV260_ITER1_K2`, `100 MHz`, `1.6 GB/s`, `ASYNC_AXI_CDC=0`） | 先将 PS–PL 驱动、48-bit 分段 DDR4、EL0 Cache 刷洗与 GIC 中断闭环从高频 CDC 拥塞中正交解耦；**Iter-3A 目标态扩展**：顶层扩为双时钟 `ap_clk_core (pl_clk1=150–200 MHz)` / `ap_clk_axi (pl_clk0)` + `ASYNC_AXI_CDC=1`，数据面扩为双 `128b` 主口经双 `SmartConnect`（**`smc_dma + smc_dma1`**）或 `256b` 拆路互连桥双通 `HP0+HP1 (6.4 GB/s)`，并激活 `.xdc` 异步格雷码约束模板 |
| **2. `PHYS_K0=4` 高 DSP 占比余量** | `PHYS_K0=4` 在常规 1 MAC/DSP 映射下占 `1,072 / 1,248 (85.9%)` 颗 `DSP48E2`，布线拥塞显著高于 `K0=2 (43.6%)` | 通过分级门限（`K0=2 ≤ 60%` vs `K0=4 ≤ 90%`）取代一刀切水位；`Iter-3A` 冲频结合 `PCOUT→PCIN` 同列级联、Pblock 区域约束与 `PostRoutePhysOpt`，极端拥塞时按需切换 `KV260_DSP_DUAL_PACK=1` 或升迁 `XCZU7EV` |
| **3. UIO 单租户与 `4 GB` 共享内存上限** | `generic-uio + u-dma-buf` 仅适用于特权单进程评估，无多进程 IOMMU 隔离；`4 GB` PS DDR4 运行 `3B W4A8` 须无头切 `1.8–2.2 GiB` CMA | 首期零树外 `.ko` 维护风险并快速锤炼纯 C `NpuHal` 8 原语；量产多租户隔离由 `3.3` 无缝切换 Linux `drivers/accel/` DRM + IOMMU；更大权重（`3B INT8 / 7B W4A8`）切换至 SO-DIMM 可扩内存的 `ZCU106` |
| **4. 离线开发机无 Vivado 实测局限** | Apple Silicon macOS 开发机无法原生运行 x86 Vivado，本地仅通过 `Verilator + Yosys + audit_rtl_depth.py` 闭合 `G2-Sim` 与 `GATE-FPGA-01..02` | 真实 `WNS / utilization / cdc / methodology / power` 实测数据及 `TC-FPGA-01..06` 板卡日志须在 x86 Linux Vivado 宿主机出流并完成实板核销后，统一回填至 [5. FPGA 总设计 表 4-3](../../docs/fpga_bringup.md) 诚实验收台账 |
