# `2.3` AMD Kria KV260 FPGA 物理实现与实板 Bring-up 详细设计（LLD）

[TOC]

- **文档编号**：`FPGA-LLD-KV260-v1.5`（对应工作包 **`WP-13` / `WP-17b`** 首次上板冒烟 → **`WP-31`** Iter-3A 时序收敛终验 · 对齐 `npu-design-doc` v1.6 & `npu-hw-rtl-physical` v1.1 物理签核门禁）
- **责任席位**：`2.3 FPGA 物理实现与上板工程师`（FPGA Bring-up Engineer）
- **归属交付文件**：[`rtl/soc_top/npu_kv260_top.sv`](../../rtl/soc_top/npu_kv260_top.sv) · [`fpga/kv260/tcl/create_bd.tcl`](tcl/create_bd.tcl) · [`tcl/synth_impl.tcl`](tcl/synth_impl.tcl) · [`tcl/export_pkg.tcl`](tcl/export_pkg.tcl) · [`xdc/kv260_iter1.xdc`](xdc/kv260_iter1.xdc) · [`dts/npu_kv260.dtsi`](dts/npu_kv260.dtsi) · [`dts/shell.json`](dts/shell.json) · [`scripts/run_kv260_smoke.sh`](scripts/run_kv260_smoke.sh)
- **上游锁定真源（SSOT）**：[`arch/configs/npu_sku_params.jsonc`](../../arch/configs/npu_sku_params.jsonc)（`KV260_ITER1_K2` & `KV260_ITER3A_K4`）· [`rtl/docs/p1_mas_pinlist.md`](../../rtl/docs/p1_mas_pinlist.md) · [`docs/fpga_bringup.md`](../../docs/fpga_bringup.md) · [`docs/chip_design_master.md`](../../docs/chip_design_master.md)（第三章）
- **矩阵维度记法统一声明**：全篇矩阵乘维度顺序严格统一为 **`(M, K, N)`**（对齐硬件原子分形阵列 **`M0×K0×N0 = 16×8×16`**：$A[M, K] \times B[K, N] = C[M, N]$；KV260 折叠态保持输出面 $M_0 \times N_0 = 16 \times 16$ 满血不变，仅在内积归约深度 $K_0 = 8$ 上通过编译期参数 `PHYS_K0 ∈ {2, 4}` 做硬件时分折叠）。

---

## 第一章：模块定位、零分叉交付边界与精确 I/O 契约

### 1.1 模块全栈定位与“同 RTL 源码 + 同 `.npub` 二进制”三端闭环

纯软件仿真（`PV Model` 与 Verilator 双态仿真）虽能以极高吞吐覆盖算术逻辑与指令流水，却无法触及真实 SoC 硅片运行时的四大系统级物理边界：
1. **ARM PS–PL 非一致性 DMA 缓存污染**：Cortex-A53 拥有 64B Line 的 L1/L2 D-Cache，若驱动在 Doorbell 前后漏做显式 Cache Clean/Invalidate，仿真 100% 全绿的模型在实板上会静默读回旧缓存脏数据；
2. **48-bit 物理高地址跨段映射**：Zynq UltraScale+ MPSoC 将 4 GB 板载 DDR4 拆分为低 2 GB（`0x0000_0000..0x7FFF_FFFF`）与高 2 GB（**`0x0008_0000_0000..0x0008_7FFF_FFFF`**，超越 32-bit 4 GB 界限），任何中间层截断高 16 位地址都会导致实板 DMA 踩空；
3. **Linux 内核中断屏蔽与电平清灯竞态**：真实 GICv2 `SPI 89` 高电平触发中断与用户态 `/dev/uio0` 唤醒/RW1C 清零之间存在严格的先后时序，顺序倒置即引发中断风暴；
4. **物理存储宏推断与四态复位收敛**：256 KB L1 与 32 KB ACC 在真实综合器中能否 100% 映射进片上 `BRAM36` 而不退化为分布式触发器，以及上电初始态是否存在未复位锁存器（Latch）或跨时钟违例。

为此，`2.3` 席位承担 **从可综合 RTL 到真实 ARM64 Linux 边缘加速板卡** 的物理落地桥梁：在**不修改一行核心 RTL 业务源码、不重编一份 `.npub` 模型二进制**的前提下，仅通过顶层薄封装 `npu_kv260_top.sv` 绑定 `KV260_ITER1_K2`（`PHYS_K0=2 @ 100 MHz`）或 `KV260_ITER3A_K4`（`PHYS_K0=4 @ 150–200 MHz`）参数，在 **AMD Kria KV260（XCK26）** 上打通 Vivado 批处理出流、动态设备树 Overlay 加载、`LinuxUioBackend` 推理与三端（`PV == Verilator == KV260`）0-ULP Bit-Exact 验收。

```mermaid
flowchart LR
    subgraph SRC_SSOT["单一真源 (零分叉共享)"]
        RTL["全套可综合 RTL\nrtl/* -> npu_top.sv"]
        NPUB["同一份模型二进制\nmodel.npub (npuc 编译)"]
    end

    subgraph SIM_PATH["开发机仿真支路"]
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

图中三端验证闭环的工程流转关系如下：
- **单一真源（`SRC_SSOT`）**：`rtl/global_csu..soc_top/npu_top.sv` 核心 RTL 代码与编译器 `npuc` 输出的 `model.npub` 在仿真和 FPGA 上 100% 共享，零平台定制分支。
- **开发机仿真支路（`SIM_PATH`）**：`Verilator SimBackend` 同时编译验证 `PHYS_K0=8`（4T 满血）与 `PHYS_K0=2`（KV260 折叠态），与纯 Python `PVBackend` 黄金真值完成前置 `0-ULP` 门禁比对。
- **KV260 物理实现与实板支路（`FPGA_PATH`）**：经薄封装 `npu_kv260_top.sv` 进入 x86 Vivado 无头批处理（`tcl/create_bd.tcl → synth_impl.tcl [GATE-FPGA-04 WNS>=0] → export_pkg.tcl`），生成 `.bit.bin + .dtbo + shell.json` 部署至板端 `/lib/firmware/xilinx/`；板端通过 `xmutil loadapp` 激活 `/dev/uio0` 与 `/dev/udmabuf0`，运行 `npu_mlp_smoke --backend uio` 并用 `cmp -s` 校验与 `PV / Verilator` 输出 0 字节差异。

---

### 1.2 真实仓库交付文件蓝图与职责边界

**表 1-1：`2.3` 席位全套落盘文件清单、真实路径与工程职责表**

| 真实仓库路径 | 产物类别 | 核心工程职责与上下游契约 |
| :--- | :---: | :--- |
| [`rtl/soc_top/npu_kv260_top.sv`](../../rtl/soc_top/npu_kv260_top.sv) | RTL 顶层薄封装 | 例化 `npu_top`（锁定 `PHYS_K0=2, L1_KB=256, AXI_DATA_W=128, AXI_ADDR_W=48, AXI_OUTSTANDING=8`），向 Vivado BD 暴露标准 `ap_clk/ap_rst_n/s_axil_*/m_axi_*/irq_out` 端口 |
| [`fpga/kv260/tcl/create_bd.tcl`](tcl/create_bd.tcl) | Vivado 建图脚本 | 创建 `xck26-sfvc784-2LV-c` 工程，导入 `rtl/` 单真源（含 3 级 `mac_pe.sv` 叶子核），构建 `zynq_ultra_ps_e` + 双 `smartconnect` + `proc_sys_reset` + `npu_kv260_top` 拓扑并支持 `release` / `debug`（带 `system_ila`）双构建隔离 |
| [`fpga/kv260/tcl/synth_impl.tcl`](tcl/synth_impl.tcl) | 综合实现与硬门禁 | 运行 `synth_1`（综合后快失败 3 项硬断言）→ `impl_1 → write_bitstream`，生成 7 份签核报告（时序/资源/分级资源/CDC/Methodology/Power/DRC），自动断言 `GATE-FPGA-04` 全部 4 项物理红线 |
| [`fpga/kv260/tcl/export_pkg.tcl`](tcl/export_pkg.tcl) | 固件打包脚本 | 导出 `.xsa`，调用 `bootgen -arch zynqmp -process_bitstream bin` 生成 `.bit.bin`，调用 `dtc -@` 编译 `.dtbo`，连同 `shell.json` 归集至 `fpga/kv260/build/pkg/npu_kv260_iter1/`（Debug 构建导出时显式告警防混用） |
| [`fpga/kv260/xdc/kv260_iter1.xdc`](xdc/kv260_iter1.xdc) | 物理与时序约束 | **零裸 `-quiet` 漏匹配约束**：覆盖 `rst_*_sync / irq_sync_q / async_fifo_gray` 的 `ASYNC_REG TRUE`、L1 `bank_mem` / ACC `acc_mem` 的 `RAM_STYLE BLOCK`、3 级 `mac_pe` 的 `USE_DSP YES`，以及 Iter-3A 双时钟 `set_max_delay -datapath_only` + `set_bus_skew` 模板（严禁 `set_false_path`） |
| [`fpga/kv260/dts/npu_kv260.dtsi`](dts/npu_kv260.dtsi) | 唯一权威设备树 | 全仓唯一 KV260 Device Tree Overlay 真源：同时挂载 PL 固件、`edge-npu@a0000000`（`generic-uio`, 64 KB, `SPI 89` Level-High）与 `udmabuf0`（64 MiB CMA，`sync-mode=1`） |
| [`fpga/kv260/dts/shell.json`](dts/shell.json) | `xmutil` 清单 | Kria `XRT_FLAT` 单槽位动态应用描述文件，供 `sudo xmutil loadapp npu_kv260_iter1` 识别加载 |
| [`fpga/kv260/scripts/run_kv260_smoke.sh`](scripts/run_kv260_smoke.sh) | 实板验机脚本 | 板端五步自动化冒烟：加载 Overlay → 核验 `/dev/uio0` & `udmabuf0` sysfs 属性 → 探测 CSU ID → 运行 `npu_mlp_smoke`（`uio` vs `pv`）→ `cmp -s` 逐字节对拍与 `/proc/interrupts` 审计 |

**表 1-2：跨团队 I/O 边界与严禁越位红线**

| 边界维度 | 锁定契约与防越位纪律 |
| :--- | :--- |
| **上游输入前提** | 必须先拿到 `2.1/2.2` 合龙的 `rtl/` 以及 `4.1/4.4` 签核通过的前三道仿真门禁（Verilator 双配置 `0-ULP`、Yosys `0 Latch`、`faxi + xsim` 四态冒烟），严禁带病综合上板 |
| **零分叉硬铁律** | **严禁**为迁就 FPGA 时序或面积在 `fpga/` 下复制修改任何 `rtl/` 子模块，也**严禁**改动 64-bit ISA 位域、L1 `256 KB` 容量或 `16×16` 输出块几何导致 `.npub` 二进制失配 |
| **驱动职责边界** | 用户态 C/C++ HAL（`LinuxUioBackend`）与 `npu_mlp_smoke.cpp` 归属 `3.3 Host Runtime`；`2.3` 唯一维护底层硬件地址/中断绑定与 `dts/npu_kv260.dtsi` 设备树契约，双方通过固定地址 `0xA000_0000`、`SPI 89` 与 `udmabuf0` 对齐 |

---

## 第二章：AMD Kria KV260 硬件准备、比特流生成与实板验机用户手册（面向硬件评估客户与 FAE 工程师）

本章面向拿到本仓库准备开展 FPGA 实板评估的客户硬件团队、FAE 现场应用工程师与系统测试人员，提供从采购开箱、免费版 Vivado 一键出流到板端 `xmutil` 加载与 Bit-Exact 验机的完整操作规程。

### 2.1 采购与开箱硬件核对清单（必读防踩坑）

AMD 官方发售的 KV260 基础盒装（Starter Kit）**默认不包含电源适配器、MicroSD 卡与 USB 数据线**。开箱上电前请严格按下表逐项核对：

**表 2-1：AMD Kria KV260 实板评估硬件 BOM 与开箱核对清单**

| 序号 | 硬件物料名称 | 精确规格型号与电气指标要求 | 现场防踩坑核验要点 |
| :---: | :--- | :--- | :--- |
| **1** | **核心评估开发板** | **AMD Kria KV260 Vision AI Starter Kit**（官方订购号：**`SK-KV260-G`**） | 板载 K26 SOM（`XCK26-SFVC784-2LV-C`）与 4 GB 64-bit DDR4；确认 SOM 散热器风扇 3-pin 电源排线已插紧在载板 `J11` 风扇座上 |
| **2** | **直流电源适配器（必配自备！）** | **`12V DC / 3A`（36W 及以上），DC 圆口尺寸 `5.5mm × 2.5mm`，极性：内正外负（Center-Positive）** | **头号高频踩坑项**：严禁混用常见的 `5.5×2.1mm` 插头（插不紧或接触不良）或 `12V/1A` 路由器弱电电源（加载 PL 比特流瞬间动态电流突增会导致欠压重启） |
| **3** | **启动 MicroSD 卡** | **`32 GB` 或 `64 GB` MicroSDHC/SDXC（UHS-I U3 / A1 级及以上）** + 读卡器 | 使用 BalenaEtcher 烧录 AMD 官方 **Certified Ubuntu 22.04 LTS for Kria KV260** 镜像；首次启动若板载 QSPI Boot FW 过旧，需按官方提示执行 `sudo xmutil bootfw_update` |
| **4** | **UART / JTAG 调试线** | **Micro-USB 数据线**（接入载板 **`J4`** Micro-USB 接口，连接 PC USB 口） | 必须使用具备 D+/D- 数据芯线的线缆（拒绝纯充电线）；插入后主机识别出 FTDI 多串口，打开第 2 路串口（**`115200 8N1`，无流控**）即可查看 U-Boot 与 Linux 控制台 |
| **5** | **千兆以太网线** | **Cat5e / Cat6 RJ45 网线**（接入载板千兆网口，连接支持 DHCP 的局域网路由器或交换机） | 串口登录后用 `ip a` 查看板端 IP，通过主机 `ssh ubuntu@<kv260-ip>` 远程操作与 `scp` 传输固件/测试包（Ubuntu 默认初始账号/密码均为 `ubuntu`，首次登录按提示修改） |

---

### 2.2 在 x86 Vivado Basic / ML Standard（免费授权）主机上一键生成固件包

XCK26（Kria K26 SOM）属于 **AMD Vivado Basic / ML Standard Edition（原 WebPACK 免费授权版，零 License 采购费用）** 原生支持的免费器件（安装 Vivado 2022.2 ~ 2024.2 时勾选 `SoCs -> Kria SOMs and Starter Kits` 即可，同时确认系统装有 `device-tree-compiler` 即 `dtc` 工具）。由于 Vivado 不支持 macOS，推荐在 x86_64 Ubuntu 工作站或云主机上克隆本仓，在仓库根目录依次执行以下三条无头批处理命令（分别完成建图、综合实现与 `GATE-FPGA-04` 时序签核、以及 `.xsa/.bit.bin/.dtbo` 打包）：

```bash
# Release Build（默认，零 ILA 开销，用于时序收敛与最终签核）
vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/create_bd.tcl
vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/synth_impl.tcl
vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/export_pkg.tcl

# Debug Build（可选，仅在线抓 AXI4/AXIL/IRQ 波形时开启，强制 ILA BRAM <= 10%）
KV260_BUILD_MODE=debug vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/create_bd.tcl
KV260_BUILD_MODE=debug vivado -mode batch -nojournal -nolog -source fpga/kv260/tcl/synth_impl.tcl
```

三条 Release 命令全部返回 `0` 后，完整物理签核报告位于 `fpga/kv260/build/reports/{timing_summary,utilization,utilization_hier,cdc,methodology,power,drc}.rpt`，可直接上板部署的四件套固件包完整生成在 `fpga/kv260/build/pkg/npu_kv260_iter1/` 目录下（内含 `npu_kv260_iter1.bit.bin`、`npu_kv260_iter1.dtbo`、`npu_kv260_iter1.xsa` 与 `shell.json`）。Iter-3A 切换高算力折叠态时，传入 `KV260_PHYS_K0=4 KV260_ASYNC_CDC=1` 即可自动切换至 `PHYS_K0=4` DSP 门限与双时钟 `ASYNC_REG` 校验。

---

### 2.3 板端加载 Overlay、核验内核节点与运行 `run_kv260_smoke.sh` / `npu_mlp_smoke`

#### 1. 板端一次性环境准备（UIO 与 64 MiB CMA 连续内存模块）
在 KV260 Ubuntu 22.04 终端中，确认内核启动参数已使能通用 UIO 匹配与 256 MiB CMA 预留（检查 `/proc/cmdline` 含 `uio_pdrv_genirq.of_id=generic-uio cma=256M`，若未配置可在 `/etc/default/flash-kernel` 或 `/boot/firmware/` 启动配置中追加并重启，且已安装加载 `u-dma-buf` 内核模块 `sudo modprobe u-dma-buf`）。随后在板端仓库根目录执行 `make -C sw/runtime`，编译产出零 Verilator 依赖的纯 C/C++ 静态库 `libnpu_runtime_kv260.a` 与实板验机工具 `./build/sw_runtime/npu_mlp_smoke`。

#### 2. 传输 Overlay 固件包并执行全自动五步实板冒烟
将 x86 主机导出的 `fpga/kv260/build/pkg/npu_kv260_iter1` 目录与测试 Bundle（含 `manifest.json`、`model.npub`、`input_0.bin`、`expected_0.bin`）通过 `scp -r` 传至 KV260，安装至 `/lib/firmware/xilinx/` 后即可一键运行官方验板脚本 [`fpga/kv260/scripts/run_kv260_smoke.sh`](scripts/run_kv260_smoke.sh)（自动串联 `xmutil loadapp → 核验 uio0/udmabuf0 → --probe-only → UIO vs PV 逐字节对拍`）或直接调用 `./build/sw_runtime/npu_mlp_smoke`：

```bash
sudo cp -r npu_kv260_iter1 /lib/firmware/xilinx/
SMOKE_BIN=./build/sw_runtime/npu_mlp_smoke bash fpga/kv260/scripts/run_kv260_smoke.sh ./mlp_iter1_bundle
./build/sw_runtime/npu_mlp_smoke --backend uio --dev /dev/uio0 --probe-only
./build/sw_runtime/npu_mlp_smoke --backend uio --dev /dev/uio0 --bundle ./mlp_iter1_bundle --verify
./build/sw_runtime/npu_mlp_smoke --backend uio --dev /dev/uio0 --npub model.npub --input in.bin --output out.bin --expected ref.bin
```

当终端打印 `PASS: KV260 Iter-1 Smoke Bring-up 100% Bit-Exact!` 且 `/proc/interrupts` 中 `edge-npu` 硬件中断计数真实递增时，标志着 PS–PL AXI-Lite 控制面、128-bit HP0 数据面、64 MiB CMA 连续物理内存、ARM64 Cache Clean/Invalidate 与 GIC SPI 89 中断全链路 100% 验收通过。

**表 2-2：`./build/sw_runtime/npu_mlp_smoke` 实板验机 CLI 核心参数速查表**

| 参数选项 | 示例取值 | 功能说明（100% 对齐 `sw/runtime/tools/npu_mlp_smoke.cpp`） |
| :--- | :--- | :--- |
| **`--backend <pv\|uio>`** | `uio` 或 `pv` | 选择运行后端：`uio` 走真实 KV260 PL 硬件（`LinuxUioBackend`）；`pv` 走板端 Python 黄金真值子进程（`PVBackend`）用于本地自对拍 |
| **`--dev <path>`** | `/dev/uio0` | 指定 UIO 字符设备节点路径（默认 `/dev/uio0`） |
| **`--probe-only`** | 无附加值 | 仅映射 MMIO 读取 `CSU_ISA_VER (0x01010000)`、`CSU_CAP_MASK_LO`（Iter-1 报 `0x1` `CAP_INT8`，Iter-3A 随全量 35 ISA 点亮 `W4A8 / FP16 / BF16` 等混合精度特性位）与 `CSU_SKU_GEOM (0x10400448)` 打印后退出，用于快速确认 PL 是否点亮 |
| **`--bundle <dir>`** | `./mlp_iter1_bundle` | 加载统一自包含 Test Bundle 目录（自动解析 `manifest.json` 内的 `.npub`、输入与期望输出字节数） |
| **`--verify`** | 无附加值 | 在 `--bundle` 模式下，推理完成后自动与包内 `expected_output` 做逐字节 0-ULP 校验（不一致返回非 0） |
| **`--npub / --input / --output / --expected`** | 文件路径 | 不依赖 Bundle 目录，直接传入单个 `.npub` 模型文件、原始输入 `.bin`、输出保存路径（别名 `--out`）及可选黄金参考 `.bin` |
| **`--seq-pos <N>`** | `0`（默认） | 写入 `EXT_BASE_3` 动态控制槽的序列位置标量（供后续 LLM Decode 多步迭代测试使用） |

---

### 2.4 实板常见故障现象、物理根因与现场排障速查表

**表 2-3：KV260 实板 Bring-up 五大典型故障排障指南**

| 故障现象 | 物理与系统根因 | 现场核查命令与根治步骤 |
| :--- | :--- | :--- |
| **1. `xmutil loadapp` 失败、报 FPGA Manager 写超时或加载瞬间板卡重启（PL 未正常供电）** | ① 使用了 `< 3A` 弱电电源或 `5.5×2.1mm` 松动插头导致 PL 上电瞬间 12V 跌落；② `.bit` 未经 `bootgen -process_bitstream bin` 转换为字节序对齐的 `.bit.bin`；③ 旧应用未卸载锁住槽位 | ① 更换达标 **12V/3A `5.5×2.5mm` 内正外负电源**；② 执行 `sudo xmutil listapps` 与 `sudo xmutil unloadapp`，查看 `dmesg \| tail -n 30` 确认 `fpga_manager fpga0: writing npu_kv260_iter1.bit.bin` 状态为 `operating` |
| **2. `/dev/uio0` 节点不存在，或运行 `npu_mlp_smoke` 报 `Permission denied` / `UIO open failed`** | ① 内核 `uio_pdrv_genirq` 未配置 `of_id=generic-uio`，导致设备树 `compatible = "generic-uio"` 无人认领；② 普通用户无 `/dev/uio0` 与 `/dev/udmabuf0` 读写权限 | ① 执行 `sudo modprobe uio_pdrv_genirq of_id=generic-uio`（或写入内核 cmdline）；② 核验 `cat /sys/class/uio/uio0/name` 为 `edge-npu`；③ 用 `sudo` 运行或配置 `/etc/udev/rules.d/99-edge-npu.rules` 赋予 `0660` 权限 |
| **3. `/dev/udmabuf0` 缺失，或报 `64 MiB CMA allocation failed`（`DMA_SIZE != 67108864`）** | ① 未加载 `u-dma-buf` 内核模块；② Linux 启动预留的 CMA 连续物理内存池过小或被桌面/显示服务碎片化占满 | ① 检查 `grep -i cma /proc/meminfo` 确认 `CmaFree >= 80000 kB`；② 在内核启动参数设置 `cma=256M` 并重启（无头评估可关闭图形桌面 `sudo systemctl set-default multi-user.target` 释放大块连续内存） |
| **4. 推理不报错且收到中断，但输出与 `PVBackend` 比对存在随机字节差异（Cache 脏数据）** | ① 私自在设备树节点上加了 `dma-coherent` 骗过驱动跳过了显式刷缓存，而物理总线接的是非一致性 `S_AXI_HP0_FPD`；② 用户缓冲未按 Cortex-A53 `64B` Cache Line 对齐导致相邻变量写回污染 D2H 缓冲 | ① 确保严格使用本仓 [`dts/npu_kv260.dtsi`](dts/npu_kv260.dtsi)（**严禁声明 `dma-coherent`**，且 `udmabuf0` 保持 `sync-mode = <1>`）；② 确保所有通过 `NpuHal` 分配的输入/输出 DMA 偏移均为 `64B` 整数倍，并在 Doorbell 前 Clean、IRQ 后 Invalidate |
| **5. Vivado `synth_impl.tcl` 在 `GATE-FPGA-04` 报断言失败（XDC 0 匹配、DSP 未吸收寄存器、FF 爆炸、时序/功耗/CDC 超标）** | ① 改动 RTL 模块层级导致 `.xdc` 漏匹配（已禁止裸 `-quiet` 吞错）；② `mac_pe.sv` 误挂异步复位触发 `DSP48E2 register not absorbed` 或退化为软 LUT 乘法；③ 破坏 SRAM 模板致 256 KB L1 / 32 KB ACC 退化为巨量 FF；④ `report_cdc` / `report_methodology` 存在 Critical Warning 或功耗超 15 W / $T_j > 85^\circ\text{C}$ | ① 按终端失败的 Assertion 编号直查 `build/reports/{synth_utilization,utilization_hier,timing_summary,cdc,methodology,power}.rpt` 与 `synth_1/runme.log`；② 核验 `u_l1_xbar` 占用 `64×RAMB36E2`（FF ≤ 4,096）、`u_acc_sram` 占用 `16×RAMB36E2`、`u_mxu` 占用 `512`（`K0=2`）或 `1,024`（`K0=4`）颗 `DSP48E2` 且 **0 条 `register not absorbed`**；③ Release 签核务必切回 `KV260_BUILD_MODE=release`（剥离 ILA） |

---

## 第三章（专章一）：`PHYS_K0=2/4` 零分叉折叠架构与 XCK26 资源账本

### 3.1 子问题目标、硬件矛盾与精确 I/O

- **子问题硬件矛盾**：Gen-1 4T 单核标准阵列几何为 **`M0×K0×N0 = 16×8×16`**（全代际混合精度承载 `2,048` 个 `INT8/W4A8` MAC 与 Iter-2B `1,024` 个 `FP16/BF16` MAC，Iter-1 先落地 `INT8` 路径），配套 `256 KB` 16-Bank L1 Scratchpad 与 `32 KB` 双 Bank `ACC`（承载 `INT32` 与 Iter-2B `FP32` 累加；Iter-3A KV260 `PHYS_K0=4` 仅折内积维，全量混合精度 DataType 100% 满血不裁切）。然而目标入门级评估板 **AMD Kria KV260（XCK26）** 全片总共仅有 **`1,248` 颗 `DSP48E2`**、`117,120` 个 6-LUT、`144` 块 `BRAM36` 与 `64` 块 `URAM288`——若直接原样综合 `2,048` 个 MAC，单 `MXU` 就需要 `164%` 的 DSP（溢出部分被迫用数万 LUT 拼软乘法器，直接导致全片 >95% LUT 拥塞死锁）。
- **精确 I/O**：输入与 ASIC/Verilator 100% 同一套 `rtl/` 代码与同一份 `.npub` 二进制；通过顶层编译期参数与存储/DSP 原语映射约束，输出在 XCK26 分级安全水位（`LUT <= 70%, BRAM/URAM <= 75%`；DSP 按折叠态分级：`PHYS_K0=2` 时 **`512 <= DSP <= 60%`**，`PHYS_K0=4` 时 **`1,024 <= DSP <= 90%`** 配合 `PCOUT→PCIN` 级联与 Pblock/`PhysOpt`）内一次收敛的硬件网表。

---

### 3.2 业界与友商 FPGA 原型缩比流派深度对比

**表 3-1：大容量 AI 芯片在中小规模 FPGA 上原型验证的四种技术流派对比**

| 缩比技术流派 | 具体硬件与软件改动方式 | 资源与成本表现 | 致命工程缺陷或选型结论 |
| :--- | :--- | :--- | :--- |
| **流派 1：缩小空间输出维 `M0×N0` 并砍半 `L1` SRAM（如改为 `8×8×8` + `64 KB L1`）** | 把脉动阵列长宽与片上缓存同比例砍小以塞进小 FPGA | LUT/DSP/BRAM 均大幅下降 | **软硬件彻底分叉灾难**：6D 分形权重排布粒度（`16×8×16`）、`ACC` 每微块 32 行步长、编译器 `3.2b` L1 Bank Group 基址（`0x0800 / 0x1000 / 0x1800`）与 `.npub` 二进制全部失效，沦为“在板上验证了另一颗芯片” |
| **流派 2：1 DSP 双 INT8 打包（SIMD MAC Packing）硬塞 2,048 MAC** | 利用 UltraScale+ `DSP48E2` 27×18 乘法器拼凑双路 INT8 乘加（约需 1,024+ DSP + 大量预加/解包纠偏 LUT） | 勉强塞进 1,248 DSP（占比 >85%） | **重写 `MXU` 算术 RTL + 布线极度拥塞**：破坏了 ASIC 标准单元综合的纯净 RTL，引入符号扩展串扰 Bug 风险，且无法平滑支撑后续 FP16/BF16 模式 |
| **流派 3：采购超大型企业级原型机（AMD VU19P / Synopsys HAPS）** | 全尺寸不折叠直接放进数百万 LUT 的超大 FPGA | 1:1 容纳多核集群 | **单台成本 `$30,000 ~ $150,000+`** 且无内置硬核 ARM Cortex-A53 PS，与 `$249` 敏捷桌面级全栈软硬协同定位背道而驰 |
| **流派 4（我方选型）：死守 `M0×N0=16×16` 与 `256 KB L1 / 32 KB ACC` 100% 满血，仅在内积维 $K_0$ 做 `PHYS_K0=2/4` 硬件时分折叠** | 仅通过顶层 `parameter PHYS_K0 = 2`（Iter-1）或 `4`（Iter-3A）将单拍内积树从 8 缩为 2 或 4，`mxu_top` 状态机自动分 4 拍或 2 拍流式吃掉同一 `K0=8` 逻辑微块 | `PHYS_K0=2` 仅占 **43.6% DSP (≤60%)、30.3% LUT、62.5% BRAM**；`PHYS_K0=4` 约占 **85.9% DSP (≤90% 级联门限)、47.1% LUT** | **零 RTL 分叉 + 100% `.npub` 逐比特通用**：片上地址空间、16-Bank 拓扑、分形权重与 `ACC` 几何一字不改，软件完全无感知！ |

---

### 3.3 我方选型硬账：为什么“只折 $K_0$”且“L1 映射 64×BRAM36 而非 64×URAM288”？

这里必须算清两笔决定上板成败的底层硬件硬账：

1. **第一笔账（为什么折 $K_0$ 对 `.npub` 完全透明，而缩 $M_0, N_0$ 或 `L1` 会破坏二进制兼容？）**：
   在矩阵乘 $C[M_0, N_0] \mathrel{+}= \sum_{k=0}^{K_0-1} A[M_0, k] \times B[k, N_0]$ 中，对外可见的架构契约——包括 L1 行宽 `32 B`、激活每微块 `4 Lines (16×8 B)`、分形权重每微块 `4 Lines (8×16 B)`、累加器每微块 `32 Lines (16×16×4 B)` 以及只读硬件几何寄存器 `CSU_SKU_GEOM = 0x1040_0448`（汇报逻辑 `16×8×16` 与 `256 KB L1`）——全部只依赖逻辑块尺寸 $(16, 8, 16)$。由于整数加法严格满足结合律，硬件 `mxu_top.sv` 内部将 $k \in [0..7]$ 在 **1 拍内用深度 8 加法树一次求完**（`PHYS_K0=8`），还是拆成 **$F_K = 8 / \text{PHYS\_K0}$ 个连续时钟拍**（`PHYS_K0=2` 时分 4 拍：`k=0..1 → 2..3 → 4..5 → 6..7`）依次累加进同一组热寄存器 `acc_tile_reg[0:1]`，最终写入 `ACC_BANK` 的 32-bit 整数和在数学上 **100% 逐比特恒等**！因此编译器产出的同一份 `.npub` 在 `PHYS_K0=8 / 4 / 2` 上零修改直通运行。
2. **第二笔账（UltraScale+ `UG573` 存储原语位宽硬账：为什么 256 KB 16-Bank L1 选用 `64×BRAM36` 而非 `URAM288`？）**：
   核内 256 KB L1 的物理组织是 **16 个完全独立的单端口 SRAM Bank，每个 Bank 规格为 `512 深度 × 256-bit 宽`（16 KB）**，以支撑 `l1_xbar` 单拍并发读写多个 Bank（每 Bank 单拍吐出 1 条 32B Line = `256-bit`）。查阅 AMD UltraScale+ Memory Resources 规范（`UG573`）：
   - 单块 **`URAM288`（288 Kb = 36 KB）** 的物理端口固定为 **`4096 × 72-bit`**，**不支持拆深扩宽**！若要用 `URAM288` 拼出 1 个 `256-bit` 宽的独立 Bank，必须拿 $\lceil 256 / 72 \rceil = 4$ 块 `URAM288` 并联（浪费 7/8 深度）；16 个独立 Bank 将消耗 $16 \times 4 = \mathbf{64\text{ 块 URAM288}}$——直接吃光 XCK26 全片 `64 / 64 (100%)` URAM，导致跨列长走线严重恶化 `l1_xbar` 时序！
   - 反观单块 **`BRAM36`（`RAMB36E2`，36 Kb = 4.5 KB）**，原生支持 Simple Dual-Port **`512 × 72-bit`** 模式！拼出 1 个 `512 × 256-bit` Bank 恰好严丝合缝消耗 $4$ 块 `BRAM36`（零深度浪费），16 个 Bank 共占 **`64 / 144 BRAM36 (44.4%)`**；加上双 Bank 32 KB `ACC`（2 × `256 × 512-bit` = **`16 BRAM36`**）及 `InstFIFO / IBUF / ScalarRF / LUT_SRAM / AXI FIFO`（合计 **`10 BRAM36`**），全片总计消耗 **`90 / 144 BRAM36 (62.5% <= 75% 门禁)`**，同时将 **`64 块 URAM (0% 占用)`** 100% 留空给未来 Iter-3B 片上 `Shared L2` 缓冲扩展！

---

### 3.4 三档 SKU 硬件对照、XCK26 分模块资源账本与折叠算例

**表 3-2：XCK26（KV260）分模块资源预算账本与 Iter-1 / Iter-3A / ASIC 规格对照表**

| 硬件子模块 / 规格指标 | `KV260_ITER1_K2` (`PHYS_K0=2` 冒烟) | `KV260_ITER3A_K4` (`PHYS_K0=4` 终验) | `GEN1_4T` (`PHYS_K0=8` ASIC 基准) | XCK26 资源安全水位门禁 |
| :--- | :---: | :---: | :---: | :---: |
| **逻辑微块 / 物理阵列 `(M0×K0×N0)`** | 逻辑 `16×8×16` / 物理 **`16×2×16` (512 MAC)** | 逻辑 `16×8×16` / 物理 **`16×4×16` (1,024 MAC)** | 逻辑/物理 **`16×8×16` (2,048 MAC)** | `.npub` 100% 二进制兼容 |
| **目标主频 / AXI4 数据口** | **`100 MHz`** / `1×128b HP0` (`Outst=8`) | **`150–200 MHz`** / `2×128b HP0+HP1` (`Outst=16`) | **`1.0 GHz`** / `2×256b` (`Outst=16`) | `WNS >= 0.000 ns, TNS == 0` |
| **`Global CSU + Core Frontend`** | `~4,200 LUT` / `0 DSP` / `2 BRAM36` | `~4,500 LUT` / `0 DSP` / `2 BRAM36` | 标准单元 + `InstFIFO/RF` SRAM | 含 4KB `InstFIFO` + 1KB `RF` |
| **`TMA_LD + TMA_ST` (含 4KB 拆包)** | `~5,500 LUT` / `0 DSP` / `4 BRAM36` | `~8,200 LUT` / `0 DSP` / `6 BRAM36` | 标准单元 + 读写弹性 FIFO | Iter-3A 升级 16-deep 双通道 |
| **`MXU` (阵列 + `IBUF` + 32KB `ACC`)** | `~9,500 LUT` / **`512 DSP`** / **`18 BRAM36`** | `~18,500 LUT` / **`1,024 DSP`** *(或双打包 512)* / **`18 BRAM36`** | 2,048 MAC + `32 KB ACC` 宏 | `mac_pe` 3 级流水 · `ACC` 恒占 `16 BRAM36` |
| **`PPU + Vector` (16-lane 满血)** | `~6,800 LUT` / **`32 DSP`** / `2 BRAM36` | `~11,500 LUT` / **`48 DSP`** / `2 BRAM36` | 16-lane PPU + 16-lane VEC/SFU | `VEC/PPU` 并行度不折叠 |
| **`L1 Crossbar` (256 KB, 16 Banks)** | `~6,500 LUT` / `0 DSP` / **`64 BRAM36`** | `~7,500 LUT` / `0 DSP` / **`64 BRAM36`** | 16 × `512×256b` 单口 SRAM 宏 | `16 × 4 = 64 BRAM36` 满血（FF ≤ 4,096） |
| **`AXI SmartConnect + Reset IP`** | `~3,000 LUT` / `0 DSP` / `0 BRAM36` | `~5,000 LUT` / `0 DSP` / `0 BRAM36` | SoC NoC / Interconnect | ZynqMP 硬核 PS 不占 PL LUT |
| **XCK26 全片合计占比** *(总量: 117.1K LUT / 1,248 DSP / 144 BRAM / 64 URAM)* | **`~35.5K LUT (30.3%)`**<br>**`544 DSP (43.6%)`**<br>**`90 BRAM36 (62.5%)`** / `0 URAM` | **`~55.2K LUT (47.1%)`**<br>**`1,072 DSP (85.9%, PCOUT级联)`**<br>**`92 BRAM36 (63.9%)`** / `0 URAM` | Yosys 4T 满血面积基线<br>(`~2.54 MGE` + `301 KB SRAM`) | **LUT ≤ 70% · BRAM/URAM ≤ 75%**<br>**DSP：`K0=2` ≤ 60% / `K0=4` ≤ 90%** |

> **小算例 —— 同一条 `(M_t, K_t, N_t) = (64, 64, 64)` `MXU_GEMM` 指令在三档 `PHYS_K0` 下的硬件折叠行为（参数溯源 `arch/configs/npu_sku_params.jsonc`）**：
> 依据 `common.{M0=16, K0=8, N0=16}`，编译器对 `64×64 × 64×64` 矩阵乘仅发射 **1 条** 64-bit 指令 `MXU_GEMM`（微块网格 `(m_t, k_t, n_t) = (4, 8, 4)`，输出微块数 $N_{\text{out}} = 4 \times 4 = 16$，`acc_en = 0`）。代入全栈锁定的无冲突闭式周期方程 $T_{\text{MXU}}(0) = T_{\text{start}}(0) + T_{\text{comp}} + (N_{\text{out}}-1)\max(T_{\text{comp}}, 16) + 16 + 2$（其中首块 `IBUF_A` 预热 $T_{\text{start}}(0)=4$，折叠因子 $F_K = 8/\text{PHYS\_K0}$，$T_{\text{comp}} = K_{\text{tiles}} \cdot F_K = 8 F_K$，后台单口 `512b ACC` 刷写窗口为 `16` 拍，末块刷回与握手为 `16+2=18` 拍）：
> - **`GEN1_4T (phys_k0=8, F_K=1)`**：单输出微块计算 $T_{\text{comp}} = 8 \times 1 = 8$ 拍（受后台 16 拍 `ACC` 刷写下限主导），总耗时 $4 + 8 + 15 \times \max(8, 16) + 18 = \mathbf{270\text{ cycles}}$；
> - **`KV260_ITER3A_K4 (phys_k0=4, F_K=2)`**：`mxu_top` 状态机将每个微块拆为 2 拍累加，$T_{\text{comp}} = 8 \times 2 = 16$ 拍（恰好追平 16 拍 `ACC` 刷写窗口！），总耗时 $4 + 16 + 15 \times \max(16, 16) + 18 = \mathbf{278\text{ cycles}}$——**DSP 砍半但该算子周期仅增加 `3.0%`**！
> - **`KV260_ITER1_K2 (phys_k0=2, F_K=4)`**：每个微块分 4 拍累加，$T_{\text{comp}} = 8 \times 4 = 32$ 拍，总耗时 $4 + 32 + 15 \times \max(32, 16) + 18 = \mathbf{534\text{ cycles}}$，写回 `ACC` 的 `16×16` 矩阵与前两者 **0-ULP 逐比特一致**。

---

## 第四章（专章二）：ZynqMP PS–PL AXI 互联（HP0/HP1 128b + HPM0 AXI-Lite）与跨时钟域 CDC 集成

### 4.1 子问题目标与精确 I/O

- **子问题目标**：将参数化核顶层 `npu_top.sv` 桥接至 Zynq UltraScale+ MPSoC（`zynq_ultra_ps_e` 硬核 PS），在满足 ARM64 总线安全规范（零 `SLVERR` 挂死、零 `SError` 内核崩溃、完整 48-bit 分段 DDR4 寻址）的前提下，打通控制寄存器通道、高吞吐 DMA 数据通道、GIC 中断线与可配置跨时钟域（CDC）隔离层。
- **精确 I/O**：输入 PS 提供的 `pl_clk0/1`、`pl_resetn0`、`M_AXI_HPM0_FPD` 主端口输出，以及 `npu_kv260_top` 发起的 `m_axi_*` 48-bit 读写突发与 `irq_out`；输出 Vivado Block Design 完整网表及地址空间表。

---

### 4.2 业界 ZynqMP PS–PL 总线接口与 CDC 架构对比

**表 4-1：Zynq UltraScale+ MPSoC PS–PL 数据端口与时钟域集成方案对比**

| 设计决策维度 | 备选方案 B（淘汰） | 我方入选方案 A（`create_bd.tcl` 实装） | 入选核心量化理由 |
| :--- | :--- | :--- | :--- |
| **PS–PL DMA 数据从端口** | **`S_AXI_HPC0_FPD` / `S_AXI_ACP`**（经 CCI-400 硬件缓存侦听一致性口） | **`S_AXI_HP0_FPD`（Iter-1 单口 128b）→ `+ S_AXI_HP1_FPD`（Iter-3A 双口 2×128b）** 非一致性直通 DDRC 口 | ① `HPC0` 要求修改 ZynqMP FSBL/ATF 底层寄存器开启 Snoop 且强绑 `AxCACHE=4'b1111`，Linux 默认镜像极易静默失效；② 量产 4T 端侧 SoC 多为无 CCI 的非一致性 NOC，走 `HP0/HP1` + 显式 Cache 刷洗 **100% 真实锤炼量产驱动**；③ 据 `npu_sku_params.jsonc`，Iter-1 单口 `16 B/cyc × 100 MHz = 1.6 GB/s`，Iter-3A 双口 `2 × 16 B/cyc × 200 MHz = 6.4 GB/s` 峰值带宽 |
| **PS–PL MMIO 控制主端口** | `M_AXI_HPM0_FPD` 保持 128-bit 宽并在 RTL 内手写窄传输解包 | PS 配置 **`M_AXI_HPM0_FPD = 32-bit`** + `AXI SmartConnect` 自动转 **32-bit `AXI4-Lite`**（`0xA000_0000`, 64 KB） | 省去核内冗余突发转换逻辑，与 `Global CSU` 32-bit 寄存器面天然 1:1 对齐；对非法写只读槽统一返回 `OKAY` 彻底杜绝 ARM64 异步 `SError` Panic |
| **核频与总线频 CDC 隔离** | Iter-1 首轮即强上异步双时钟，或把 RTL 写死为单时钟无法演进 | `npu_top` 原生双时钟引脚 `clk_core / clk_axi` + 编译期开关 **`ASYNC_AXI_CDC`**（Iter-1 置 `0` 同源 100 MHz 直通；Iter-3A 置 `1` 启用 `async_fifo_gray.sv`） | Iter-1 **0 跨时钟路径**，彻底排除首次上板时的亚稳态干扰；Iter-3A 无需改端口即可让 `clk_core` 独立冲刺 `150–200 MHz` |

---

### 4.3 我方选型硬账：ZynqMP 4 GB 分段 DDR4 高地址陷阱与总线防挂死三保险

在 KV260 上做 48-bit DMA 互联，有三个硬件工程师极易踩中的硅片级深坑，本设计在 RTL 与 BD 层施加了三重硬保险：

1. **ZynqMP 4 GB DDR4 物理地址断层（`0x0008_0000_0000` 高 2 GB 陷阱）**：
   查阅 Zynq UltraScale+ TRM（`UG1085` 系统地址映射表），板载 4 GB DDR4 **并非连续排在 `0x0..0xFFFF_FFFF`**！其中 `0x8000_0000..0xFFFF_FFFF` 被 PCIe、OCM 与外设 MMIO 占据，因此低 2 GB 位于 `0x0000_0000_0000 .. 0x0000_7FFF_FFFF`（`HP0_DDR_LOW`），而**另外 2 GB 位于 36-bit 高地址区间 `0x0008_0000_0000 .. 0x0008_7FFF_FFFF`（`HP0_DDR_HIGH`，第 35 位为 `1`）**！Linux 64-bit 内核的 CMA / `udmabuf0` 完全可能分在高 2 GB 区间。为此：`npu_kv260_top` 全通路保持 **48-bit `m_axi_awaddr/araddr`** 零截断，`create_bd.tcl` 第 126–132 行显式将 `HP0_DDR_LOW (2G @ 0x0)` 与 `HP0_DDR_HIGH (2G @ 0x0008_0000_0000)` 双段全部映射进 `/npu_kv260_0/m_axi` 寻址空间。
2. **硬件 4KB 物理边界自动拆包器（防 `HP0 SLVERR` 锁死）**：
   ZynqMP `S_AXI_HP0_FPD` 严格检查 AXI4 突发跨 4KB 边界违规；一旦单笔 INCR Burst 跨过 `0x1000` 边界，PS 侧不仅返回 `SLVERR`，在部分未对齐节拍下甚至会挂死 HP0 通道。`rtl/tma/axi4_4kb_splitter.sv` 在硬件底层保证任意起始偏移的 2D 请求均被切分为 `awlen/arlen <= 15`（最大 16 beats = 256B @ 128b）且绝不跨 4KB 页。
3. **带在途事务排空的软复位状态机（`DRAIN_RESET`，防冷重启板卡）**：
   若某次推理触发 `ILLEGAL_INSN` 或超时，Host 写 `CSU_SOFT_RESET (bit[31]=1)` 恢复硬件时，倘若 `TMA` 正有一笔发出一半的 `AW` 尚未发完 `WLAST`、或已发 `AR` 尚未收完 `RLAST`，此时粗暴复位 PL 会令 PS `HP0` 永远卡在等待 `WLAST/RREADY` 状态，整块开发板只能拔电源冷重启！我方 `global_csu.sv` 在收到软复位后强制先拉起阻塞标志停止发新请求，进入 **`DRAIN_RESET` 等待所有在途 `axi_rd_outst == 0 && axi_wr_outst == 0`（补齐 `WLAST`、排空 `RLAST/BRESP`）后**，才复位核内 5 管道并回到 `IDLE(0)`。

---

### 4.4 Vivado Block Design 拓扑图与 `npu_kv260_top.sv` 端口协议表

```mermaid
flowchart TB
    subgraph ZYNQ_PS["ZynqMP 硬核 PS (Cortex-A53)"]
        HPM0["M_AXI_HPM0_FPD\n32-bit MMIO 主口"]
        HP0["S_AXI_HP0_FPD (128b)\n直连 4GB 分段 DDR4"]
        HP1["S_AXI_HP1_FPD (128b)\nIter-3A 第二路扩展口"]
        GIC["GICv2 中断控制器\npl_ps_irq0[0] (SPI 89)"]
        PLCLK["PS 时钟与复位源\npl_clk0/1 + pl_resetn0"]
    end

    subgraph PL_FABRIC["XCK26 PL 可编程逻辑 (kv260_npu_bd)"]
        RST["proc_sys_reset:5.0\n同步释放 ap_rst_n"]
        SMC_C["smc_ctrl 控制互连桥\nAXI4-Lite @ 0xA000_0000"]
        SMC_D["smc_dma 数据互连桥\n128b 数据 / 48b 地址"]
        TOP["npu_kv260_top 封装核\nPHYS_K0=2/4 · 256KB L1"]
    end

    PLCLK --> RST
    PLCLK --> TOP
    RST -->|"ap_rst_n"| TOP
    HPM0 --> SMC_C -->|"s_axil_* (16b/32b)"| TOP
    TOP -->|"m_axi_* (48b/128b)"| SMC_D --> HP0
    TOP -. "Iter-3A Port 1" .-> HP1
    TOP -->|"irq_out (Level-High)"| GIC
```

**图 4-1：KV260 Vivado Block Design（`kv260_npu_bd`）PS–PL 总线、时钟复位与中断挂载拓扑图**

图中 PS–PL 各互联组件的地址映射、时钟配置与存储绑定细则如下：
- **ZynqMP 硬核 PS（`ZYNQ_PS`）**：Quad Cortex-A53 运行 Ubuntu 22.04 LTS；`M_AXI_HPM0_FPD` 配置为 32-bit 控制主口；`S_AXI_HP0_FPD`（128-bit = `16 B/cyc`）映射板载 4 GB DDR4 双物理地址段（`LOW 2G @ 0x0000_0000_0000` + `HIGH 2G @ 0x0008_0000_0000`），Iter-3A 叠加 `S_AXI_HP1_FPD` 升级为双通道；`pl_clk0` 输出 `100 MHz`（Iter-3A 启用 `pl_clk1 = 150–200 MHz` 独立驱动 `clk_core`）。
- **PL 互连桥与复位同步（`RST / SMC_C / SMC_D`）**：`proc_sys_reset:5.0` 将 `pl_resetn0` 转换为同步释放 `ap_rst_n`；`smc_ctrl` 将 `HPM0` 协议转换为 32-bit `AXI4-Lite` 并锚定于 `0xA000_0000`（`64 KB`）；`smc_dma` 透传 48-bit 字节地址、128-bit 数据与 `Outstanding = 8`（Iter-3A 扩至 `16`）。
- **`npu_kv260_top` 封装核（`TOP`）**：零逻辑薄壳例化 `npu_top.sv`（`L1 = 256 KB` 映射 `64×BRAM36`、`ACC = 32 KB` 映射 `16×BRAM36`、`PHYS_K0 = 2/4` 映射 `512/1,024` 颗 `DSP48E2`、`ASYNC_AXI_CDC = 0/1`）；读通道以 `arid[3]=0 (IFETCH)` 与 `arid[3]=1 (TMA_LD)` 共享复用，`irq_out` 高电平直连 `pl_ps_irq0[0]`（GIC `SPI 89` / Linux `IRQ 121`）。

**表 4-2：`rtl/soc_top/npu_kv260_top.sv` 锁定参数与四大端口组电气协议契约**

| 接口分组 / 参数 | 信号名与位宽 | 锁定值 / 方向 | 硬件握手与边界协议规范 |
| :--- | :--- | :---: | :--- |
| **编译期例化参数** | `PHYS_K0 / L1_KB / VEC_LANES` | `2 / 256 / 16` | Iter-1 锁定 `KV260_ITER1_K2`；Iter-3A 仅切换 `PHYS_K0=4, AXI_OUTSTANDING=16, ASYNC_AXI_CDC=1` |
| **编译期总线参数** | `AXI_DATA_W / ADDR_W / ID_W / OUTST` | `128 / 48 / 4 / 8` | 4-bit ID 高位区分读源：`arid[3]=1'b0` 为前端 `IFETCH`，`arid[3]=1'b1` 为 `TMA_LD`，`rid[3]` 精确分流回包 |
| **时钟与同步复位** | `ap_clk (1b)`、`ap_rst_n (1b)` | `IN` | Iter-1 单时钟同时接入 `clk_core` 与 `clk_axi`；`ap_rst_n` 低有效异步断言、同步释放，内部二级同步链打 `ASYNC_REG` |
| **32b AXI4-Lite 从口** | `s_axil_{aw,w,b,ar,r}*` (`addr[15:0], data[31:0]`) | Slave (`IN/OUT`) | 64 KB 寄存器窗（`0x0000..0xFFFF`）；忽略 `awprot/arprot` 允许用户态 UIO 访问；写 RO 或未定义地址静默返回 `2'b00 (OKAY)` |
| **128b AXI4 主口** | `m_axi_{aw,w,b,ar,r}*` (`addr[47:0], data[127:0]`) | Master (`OUT/IN`) | `axsize=3'd4 (16B)`, `axburst=2'b01 (INCR)`, `axlen<=8'd15`, `axcache=4'b0011 (Normal Non-cacheable Bufferable)`；收到非 `OKAY` 响应立即置位 `IRQ_AXI_BUS_ERR` |
| **中断输出线** | `irq_out (1b)` | `OUT` | `irq_out = \|(csu_irq_status & csu_irq_enable)`，高电平有效（Level-High），直连 `pl_ps_irq0[0]`（GIC SPI 89） |

---

## 第五章（专章三）：Linux 设备树 Overlay、UIO 中断与连续物理内存映射契约

### 5.1 子问题目标与精确 I/O

- **子问题目标**：在 KV260 官方 Ubuntu 22.04 LTS 系统上，建立一套零自定义重型内核态代码、支持热插拔重加载（`xmutil`）、且能向纯 C/C++ 用户态 `LinuxUioBackend` 安全提供 **MMIO 寄存器映射、硬件中断阻塞睡眠、64 MiB 连续物理内存池与显式 ARM64 Cache 维护** 的设备树与系统契约。
- **精确 I/O**：输入 [`fpga/kv260/dts/npu_kv260.dtsi`](dts/npu_kv260.dtsi) 与 [`dts/shell.json`](dts/shell.json)；经 `dtc -@` 编译与 `xmutil loadapp` 注入 Linux Live Device Tree 后，向 `3.3` 运行时稳定暴露 `/dev/uio0`、`/dev/udmabuf0` 及对应 `/sys/class/` 元数据节点。

---

### 5.2 业界 FPGA Linux 驱动与 DMA 内存方案对比

**表 5-1：ZynqMP Linux 加速器驱动与物理连续内存管理四类架构对比**

| 方案流派 | 代表生态 | 工作机制 | 局限性与我方选型结论 |
| :--- | :--- | :--- | :--- |
| **1. PYNQ + XRT 全套 Python 运行时栈** | AMD 官方 Kria-PYNQ | 通过 Python `Overlay("x.bit")` 与 `pynq.allocate` 管理比特流和缓冲 | **淘汰作为主链路**：强绑定庞大 Python/XRT 守护进程，无法直接验收面向嵌入式量产交付的纯 C/C++ 静态库 `libnpu_runtime_kv260.a` |
| **2. 自研树外内核字符设备驱动（`npu_drv.ko`）** | 传统私有 BSP 驱动 | 在内核态手写 `platform_driver`、`dma_alloc_coherent`、`ioctl` 与顶半部 ISR | **Iter-1/3A 暂不采用**：Ubuntu 内核每次 `apt upgrade` 都会导致 `.ko` 版本签名失效或 API 断编，且内核态一处指针错误即导致整板 Kernel Panic |
| **3. 裸 `mmap(/dev/mem)` + 死循环轮询** | 极简裸机式脚本 | root 权限强映射物理内存地址，无中断、手动切 `mem=` 启动保留段 | **严令禁止**：破坏 Linux 内存保护（易踩坏内核页表）、CPU 100% 空转轮询无中断验证，且无法调用标准内核 DMA Cache 同步接口 |
| **4（我方选型）：Kria `xmutil` 动态 Overlay + 主线 `generic-uio` + `u-dma-buf` CMA 池** | 工业界轻量用户态驱动主流实践（平滑演进至 Linux `drivers/accel`） | 内核态仅复用稳定的 `uio_pdrv_genirq`（暴露 `/dev/uio0` MMIO + 阻塞 `read` 等 IRQ）与 `u-dma-buf`（暴露 `/dev/udmabuf0` 64 MiB CMA + sysfs 物理地址与 Cache Sync），95% 逻辑留在用户态 `LinuxUioBackend` | **采纳**：零自定义内核崩溃风险、原生验证真实 GIC 硬件中断与非一致性 Cache 刷洗，且上层 `NpuHal` 8 原语接口无需改一行即可在未来量产芯片上切换至 `drivers/accel` DRM 后端 |

---

### 5.3 我方选型硬账：非一致性 Cache 显式同步与 Level-High UIO 中断防风暴契约

1. **为什么在 `npu_kv260.dtsi` 中刻意不写 `dma-coherent`？**
   由于数据面走的是绕过 CCI-400 的 `S_AXI_HP0_FPD`，当 Cortex-A53 CPU 向普通 Write-Back 映射的内存写入 `.npub` 指令流或输入激活时，最新数据往往仍停留在 CPU L1/L2 D-Cache 脏行中，DDR4 里仍是旧垃圾值；反之，当 NPU `TMA_STORE_2D` 把推理结果写进 DDR4 后，若该物理段在 CPU Cache 中留有预取旧行，CPU 读回时将直接命中脏 Cache！因此设备树**刻意省略 `dma-coherent`**，并为 `udmabuf0` 锁定 **`sync-mode = <1>`**：驱动在 H2D 写入完成后触发 **Cache Clean + `dsb sy` 内存屏障**（将脏行推入 DDR4），在收到完成中断后 D2H 读取前触发 **Cache Invalidate**（作废旧缓存行强迫从 DDR4 重取），所有 DMA 分配按 `64 B`（ARMv8 Cache Line 大小）严格对齐。
2. **为什么高电平中断（Level-High）必须严格遵守“四步清灯重武装序”？**
   `npu_kv260_top` 的 `irq_out` 是按位或组合出的 **Level-High（GIC 属性 `4`）** 信号。当任务完成拉高 `irq_out` 时，Linux 内核 `uio_pdrv_genirq` 的硬中断处理函数会立即调用 `disable_irq_nosync(irq)` 在 GIC 层屏蔽 SPI 89（否则高电平不撤除会让 CPU 永远卡在硬中断里），随后唤醒阻塞在 `read(/dev/uio0, &cnt, 4)` 的用户态线程。此时用户态线程**必须严格按以下顺序操作**：
   - **第 1 步**：在发起 Doorbell **之前**，先执行 `write(/dev/uio0, &one, 4)` 解除 GIC 屏蔽（武装中断）；
   - **第 2 步**：写 `CSU_DOORBELL = 1` 启动推理，立即调用 `poll/read(/dev/uio0)` 睡眠等待；
   - **第 3 步（唤醒后关键顺序！）**：先读 `status = MMIO[CSU_IRQ_STATUS]` 保存中断原因，紧接着**立刻写 `MMIO[CSU_IRQ_STATUS] = status`（RW1C 写 1 清零）并执行一次 MMIO 回读屏障，确保物理 `irq_out` 引脚已彻底跌回低电平 `0`**；
   - **第 4 步**：直到下一次任务准备发 Doorbell 前（或确认 `irq_out == 0` 后），才再次 `write(/dev/uio0, &one, 4)` 开中断。若在第 3 步 RW1C 清零之前提前写了 `/dev/uio0` 开中断，GIC 会因 `irq_out` 仍为高电平立刻触发虚假二次中断！

---

### 5.4 设备树三段式契约、中断/Cache 交互时序图与实板内存/寄存器实例走查

[`fpga/kv260/dts/npu_kv260.dtsi`](dts/npu_kv260.dtsi) 与 [`dts/shell.json`](dts/shell.json) 构成全仓唯一权威的板端动态加载契约（`fragment@0` 绑定 `/fpga-full` 写入 `npu_kv260_iter1.bit.bin`，`shell.json` 声明 `XRT_FLAT` 单槽应用），其中 `fragment@1 (/axi)` 与 `fragment@2 (/)` 的核心硬件属性如下：

```dts
edge_npu0: edge-npu@a0000000 {
    compatible = "generic-uio";  reg = <0x0 0xa0000000 0x0 0x00010000>;
    interrupt-parent = <&gic>;   interrupts = <0 89 4>; /* SPI 89, Level-High */
};
udmabuf0 {
    compatible = "ikwzm,u-dma-buf";  device-name = "udmabuf0";
    size = <0x04000000>;             sync-mode = <1>;   /* 64 MiB CMA, 显式刷缓存 */
};
```

```mermaid
sequenceDiagram
    participant APP as "LinuxUioBackend (npu_mlp_smoke)"
    participant KRN as "KV260 Linux 内核 (uio0 & udmabuf0)"
    participant CSU as "PL: Global CSU & NPU (0xA000_0000)"
    participant DDR as "板载 4GB DDR4 (S_AXI_HP0_FPD 128b)"

    APP->>KRN: "1. udmabuf0 分配 64B 对齐块, 拷入 Cmd/Wgt/Input 后触发 Cache CLEAN + dsb sy"
    KRN->>DDR: "脏 D-Cache 行刷入物理 DDR4"
    APP->>KRN: "2. write(/dev/uio0, 1) 武装 GIC SPI 89"
    APP->>CSU: "3. MMIO 写 EXT_BASE_0..7, CMD_BASE/LEN(0x40..0x48), IRQ_EN(0x14)=0x7F, DOORBELL(0x4C)=1"
    APP->>KRN: "4. read(/dev/uio0) 零 CPU 占用睡眠等待"
    CSU->>DDR: "IFETCH & TMA_LD 128b 突发读 -> MXU(K0=2)/PPU -> TMA_ST 写回输出"
    CSU->>KRN: "5. HALT 排空 BRESP -> 拉高 irq_out (SPI 89 Level-High)"
    KRN->>APP: "disable_irq_nosync(SPI 89) 并唤醒 read(/dev/uio0)"
    APP->>CSU: "6. 读 CSU_IRQ_STATUS(0x0010)=0x01 -> 写 1 清零拉低 irq_out, 读 COMP_CODE 与 PMU"
    APP->>KRN: "7. 对输出区间触发 Cache INVALIDATE 作废旧缓存行"
    APP->>DDR: "8. 零污染读回 INT8 输出张量 -> 与 PVBackend 0-ULP 一致!"
```

**图 5-1：KV260 用户态 `LinuxUioBackend`、内核 `uio/udmabuf` 与 PL 硬件单次推理及 Cache 维护时序图**

**端到端实板内存布局与 MMIO 寄存器装填具象实例走查（`mlp_16x64x64_res.npub`）**：

设板端加载 Overlay 后，通过 `cat /sys/class/u-dma-buf/udmabuf0/phys_addr` 读得内核在 **高 2 GB DDR4 段** 分配的连续物理池首址为 **`0x0008_1000_0000`**（完美检验 >4GB 48-bit 寻址！），运行 `mlp_16x64x64_res.npub`（67 条指令 = `536 B`，6D 分形权重段 `wgt_size = 9,216 B`，`arena_size = 0 B`，输入 `X[16, 64] = 1,024 B`，输出 `Y[16, 64] = 1,024 B`）时，内存切片与 MMIO 寄存器真实数值如下：

**表 5-2：实板单次推理 `udmabuf0` 物理切片与 `Global CSU` MMIO（基址 `0xA000_0000`）快照表**

| 物理切片 / 寄存器符号 | 偏移 / 64B 对齐物理地址 | 写入或读回的 32-bit 精确十六进制值 | 硬件消费方与验证意义 |
| :--- | :---: | :---: | :--- |
| **`CSU_ISA_VER` / `CSU_SKU_GEOM`** | `MMIO + 0x0000` / `+ 0x000C` | 只读探测：`0x0101_0000` / **`0x1040_0448`** | 确认 PL 比特流就绪（1 Core, 256KB L1, 逻辑 `16×8×16` 对 `PHYS_K0=2` 透明） |
| **`CmdStream` 指令区** | `DMA + 0x0000` → `0x0008_1000_0000` | `CSU_CMD_BASE_LO = 0x1000_0000`<br>`CSU_CMD_BASE_HI = 0x0000_0008`<br>`CSU_CMD_LEN     = 0x0000_0218` (`536 B`) | 高 16 位 `0x0008` 原样打上 `m_axi_araddr[47:32]` 命中 `HP0_DDR_HIGH`（偏移 `0x0040..0x0048`） |
| **`EXT_BASE_0`（静态权重包）** | `DMA + 0x0240` → `0x0008_1000_0240` | `EXT_BASE0_LO = 0x1000_0240`, `HI = 0x0008` | `536 B` 向上 64B 对齐至 `0x0240`；存放 `9,216 B` 分形 `W1/W2/Bias/Scale/ZP` |
| **`EXT_BASE_4`（用户输入 `X`）** | `DMA + 0x2640` → `0x0008_1000_2640` | `EXT_BASE4_LO = 0x1000_2640`, `HI = 0x0008` | 存放 `1,024 B` 量化输入，Doorbell（`0x004C`）前完成 `64B × 16 Lines` Cache Clean |
| **`EXT_BASE_5`（模型输出 `Y`）** | `DMA + 0x2A40` → `0x0008_1000_2A40` | `EXT_BASE5_LO = 0x1000_2A40`, `HI = 0x0008` | `ALL_DONE` 中断后先 Invalidate `1,024 B` 再拷贝比对 `pv_out.bin` |
| **`CSU_IRQ_STATUS` / `PERF_CYCLE`** | `MMIO + 0x0010` / `+ 0x0180` | 唤醒读 `0x0000_0001 (ALL_DONE)` → 写 `0x1` RW1C；`KV260_ITER1_K2` 实测 `2,297 cyc`（`22.97 us @ 100 MHz`） | 溯源 `KV260_ITER1_K2`（`phys_k0=2, 128b=16 B/cyc`）RTL 实测 `PIPE_BUSY = (1420, 243, 324, 706, 0)`，回传 `RtlPerfSnapshot` 供 `1.4 CA Model` 校准 |

---

## 第六章（专章四）：分阶段时序收敛策略（Iter-1 `100 MHz` 冒烟 → Iter-3A `150–200 MHz` `PHYS_K0=4` 收敛）与上板前四道准入门禁

### 6.1 子问题目标与精确 I/O

- **子问题目标**：制定从早期系统连通冒烟到高算力高频终验的分阶段物理实现与时序收敛工程路线，并用四道硬性自动化前置门禁锁死上板资格，杜绝在 Vivado 每次 20 分钟的长编译环里调试基础 RTL 逻辑或 AXI 协议错误。
- **精确 I/O**：输入通过全部前置仿真/综合审计的 `rtl/` 与 `.xdc` 约束；输出 `WNS >= 0.000 ns, TNS == 0.000 ns, WHS >= 0.000 ns, LATCHES == 0` 的签核报告及实板 `TC-FPGA-01..06` 全绿验收记录。

---

### 6.2 业界 FPGA 原型时序演进策略对比

**表 6-1：FPGA 原型带板时序与容量推进策略对比**

| 演进策略 | 具体做法 | 工程后果与我方结论 |
| :--- | :--- | :--- |
| **策略 A：首轮一步到位硬冲最高频与最大阵列（`PHYS_K0=4 @ 200 MHz` 双时钟）** | 在 Iter-1 首次进 Vivado 时就塞满 80%+ DSP 并开启异步双时钟 | **严禁采用**：一旦实板不通或数据错，根本分不清是 UIO/Cache 驱动问题、48-bit 地址映射问题、跨时钟 CDC 漏约束还是高扇出布线违例，联调效率极低 |
| **策略 B：全程停留在 `100 MHz` 小阵列不做高频收敛** | 只跑通冒烟即止步 | 无法暴露 `l1_xbar` 16-Bank 读选择网络与 `PPU` 乘法重缩放在高频下的真实关键路径，失去对 ASIC 综合关键路径的预警价值 |
| **策略 C（我方选型）：两阶段正交解耦收敛（Iter-1 `PHYS_K0=2 @ 100 MHz` 单时钟探路 → Iter-3A `PHYS_K0=4 @ 150–200 MHz` 双时钟终验）** | Iter-1 留出 >55% DSP 与 >65% LUT 余量及 10.0 ns 宽松周期，单轮 15 分钟一次过时序专攻 PS–PL 软硬全链路；待 G3 全量 35 条 ISA 冻结后，在 Iter-3A 切换 `PHYS_K0=4` 与 `ASYNC_AXI_CDC=1` 专项攻克 150–200 MHz 物理收敛 | **采纳**：系统集成风险与物理高频收敛风险彻底正交解耦 |

---

### 6.3 两阶段物理约束（`.xdc`）与关键路径收敛技术手段

**表 6-2：Iter-1（`KV260_ITER1_K2`）与 Iter-3A（`KV260_ITER3A_K4`）物理实现及关键路径收敛对照表**

| 收敛维度 | Iter-1 首次上板冒烟 (`KV260_ITER1_K2`) | Iter-3A 量产级实板终验 (`KV260_ITER3A_K4`) | `.xdc` / RTL 物理落地机制 |
| :--- | :--- | :--- | :--- |
| **时钟与 CDC 拓扑** | 单时钟 `pl_clk0 = 100 MHz`（`10.0 ns`），`ASYNC_AXI_CDC = 0`，仅复位同步链受控 | 双独立时钟：`clk_axi = 100/150 MHz`（HP0+HP1），`clk_core = 150–200 MHz`（`6.67–5.0 ns`），`ASYNC_AXI_CDC = 1` | `kv260_iter1.xdc` **零裸 `-quiet`** 约束 `rst_*_sync / irq_sync_q / async_fifo_gray` 为 `ASYNC_REG TRUE`；双时钟格雷码指针强制 `set_max_delay -datapath_only 5.000` + `set_bus_skew 4.500`（**严禁误用 `set_false_path`**） |
| **256 KB L1 & ACC 存储推断** | `RAM_STYLE BLOCK` 映射 `64×RAMB36E2`（L1）+ `16×RAMB36E2`（ACC），10 ns 周期裕量充裕 | 关键路径位于 `16-Bank BRAM 输出 → 16:1 256-bit 读交换矩阵 → MXU IBUF` | XDC 锁定 `*u_l1_xbar*/*bank_mem*` 与 `*u_mxu*/*acc_mem*`（配合 RTL `(* ram_style = "block" *)`），综合后断言 L1/ACC 未退化为巨量 FF（FF ≤ 4,096） |
| **`MXU` 3 级 `mac_pe` 与 DSP48E2** | `USE_DSP YES` 映射 `512` 颗 MXU DSP + `32` 颗 PPU/VEC DSP（`544 / 1,248 = 43.6% <= 60%`） | `1,024` 颗 MXU DSP + `~48` 颗辅助 DSP（`~85.9% <= 90%`），配合 `PCOUT→PCIN` 同列级联与 Pblock/`PhysOpt`（或显式双打包压至 `≤ 65%`） | XDC 匹配独立 3 级叶子模块 `mac_pe`（替代无效 `*mac_prod*`，RTL 同步标注 `(* use_dsp = "yes" *)`）；数据通路无异步复位确保 **`0` 条 `DSP48E2 register not absorbed`** |
| **Debug ILA vs Release 双构建** | 默认 `KV260_BUILD_MODE=release`（0 ILA）；实板抓波形时切 `KV260_BUILD_MODE=debug` 插入 1024-deep `system_ila` | 同样严格分离：Debug 仅用于板端排障，Release 纯净无 ILA 专攻 `150–200 MHz` 物理收敛与 PPA 签核 | `create_bd.tcl` 隔离构建，`synth_impl.tcl` 对 Debug 构建强制断言 **ILA BRAM ≤ 10%（≤ 14.4 块 BRAM36）**，`export_pkg.tcl` 导出 Debug 包时打印警示 |
| **Vivado 策略与功耗/热签核** | `Vivado Synthesis Defaults` + `Performance_Explore`；实估片上总功耗 `~4–6 W` | `Flow_PerfOptimized_high` + **`Performance_ExplorePostRoutePhysOpt`**；执行高扇出复制与重定时 | `report_power` 硬断言片上总功耗 **`<= 15.0 W`**（满足 KV260 12V/3A = 36 W 适配器与 K26 SOM 25 W 轨）且结温 **`Tj <= 85.0 °C`**（`-2LV-c` 商业级上限） |

---

### 6.4 上板前四道硬准入门禁（`GATE-FPGA-01..04`）与实板验收用例矩阵（`TC-FPGA-01..06`）

按 [`docs/project_plan.md`](../../docs/project_plan.md) 第四章硬依赖铁律，**未集齐以下四道前置仿真与综合门禁签核，严禁导出 `.bit.bin` 上板盲调**：

```mermaid
flowchart LR
    G1["GATE-FPGA-01: 双配置仿真\nK0=8 / K0=2 / PV 0-ULP"]
    G2["GATE-FPGA-02: Yosys 审计\n0 Latch / 0 Replacing mem"]
    G3["GATE-FPGA-03: 协议与四态\nfaxi 0 违例 + xsim 无 X 态"]
    G4["GATE-FPGA-04: 物理实现签核\n时序 / DSP / XDC / 功耗门禁"]
    BRD["准许部署 KV260 实板\n执行 TC-FPGA-01..06 验收"]

    G1 --> G2 --> G3 --> G4 --> BRD
```

**图 6-1：KV260 比特流导出上板前四道自动化准入门禁（`GATE-FPGA-01..04`）串行签核流程图**

四道门禁按执行成本从秒级仿真向分钟级布局布线逐层递进拦截：`GATE-FPGA-01` 先用秒级 Verilator 双配置仿真排除 `PHYS_K0=2` 折叠算术缺陷；`GATE-FPGA-02` 用 Yosys + `audit_rtl_depth.py` 拦截隐式 Latch、超标组合深度与伪 SRAM 触发器展开；`GATE-FPGA-03` 在随机背压下以 `faxi` 协议断言与 Vivado `xsim` 四态仿真消灭 AXI4 边界违例与 BRAM/DSP 未初始化 `X` 态传染；最后由 `GATE-FPGA-04` 在 `synth_impl.tcl` 中分两阶段快失败拦网——综合后即刻核验 XDC 零漏匹配、DSP 规模与日志零 `register not absorbed` 及防 FF 爆炸，实现后完成时序（`WNS >= 0, TNS == 0, WHS >= 0`）、CDC/Methodology 零 Critical Warning 与功耗/热预算签核，四关全通后方可导出 `.bit.bin` 部署实板。

**表 6-3：上板前四道不可跳闸自动化准入门禁（`GATE-FPGA-01..04`）**

| 门禁编号 | 责任与联动席位 | 执行工具与检查口径 | 一票否决红线标准 |
| :--- | :---: | :--- | :--- |
| **`GATE-FPGA-01`** | `4.4` + `2.2` (`WP-17a`) | 板级 Host C Runtime 链接 Verilator `Vnpu_top`（分别编译 `PHYS_K0=8` 与 `PHYS_K0=2`）对拍 `PVBackend` | 三方推理输出 **0 字节差异（0-ULP）**，证明 `PHYS_K0=2` 折叠逻辑无功能缺陷 |
| **`GATE-FPGA-02`** | `2.2` + `2.3` | `yosys` + `scripts/audit_rtl_depth.py --top all --phys-k0 2` 综合结构与组合深度审计 | **`0` Inferred Latch**、**`0` 条 `Replacing memory`**、`0` 组合逻辑环，关键模块 `ltp` 深度达标 |
| **`GATE-FPGA-03`** | `4.1 HW DV` (`WP-16b`) | 随机反压下跑 AXI4 协议断言（`faxi` / AXI Checker）+ x86 Vivado `xsim` 四态（`0/1/X/Z`）冒烟 | **0 AXI4 协议违例**（无跨 4KB、无超 16-beat、无 `VALID` 撤回）；复位释放后无未知 `X` 态传染挂死状态机 |
| **`GATE-FPGA-04`** | `2.3 FPGA` (`WP-13`) | `vivado -mode batch -source fpga/kv260/tcl/synth_impl.tcl` 内建综合后与实现后 4 项硬断言（详见表 6-4） | **`WNS >= 0, TNS == 0, WHS >= 0, FAILED_NETS == 0, LATCHES == 0`**，且表 6-4 全部 4 项物理断言 100% PASS |

**表 6-4：`fpga/kv260/tcl/synth_impl.tcl` 综合后与实现后四项物理硬断言细则（任一不满足即 `error` 退出）**

| 断言编号 | 执行时机 | 核查对象与 Tcl 检查机制 | 硬性通过判据（违例立即熔断） |
| :---: | :---: | :--- | :--- |
| **断言 ①** | **综合后**（快失败） | 统计 `mac_pe / DSP48E2`、L1 `bank_mem`、ACC `acc_mem`、`rst_*_sync`（及 `ASYNC_AXI_CDC=1` 时的 `irq_sync_q` 与 `async_fifo_gray` 格雷码同步 FF）实际匹配数 | 所有关键约束匹配数 **`> 0`**（`rst_sync >= 2`、`irq_sync_q >= 2`），且所有同步 FF 均实际挂有 `ASYNC_REG == TRUE`，彻底根除 `-quiet` 静默漏匹配 |
| **断言 ②** | **综合后 + 实现后** | 结合 `report_utilization` 与网表原语统计，按 `KV260_PHYS_K0` 分级校验 DSP48E2 规模及全片 LUT/BRAM/URAM 水位 | **`K0=2`：`MXU DSP >= 512` 且总 DSP ≤ 60%**；**`K0=4`：`MXU DSP >= 1,024` 且总 DSP ≤ 90%**（`KV260_DSP_DUAL_PACK=1` 时 `>= 512` 且 ≤ 65%）；全片 `LUT <= 70%`, `BRAM <= 75%`, `URAM <= 75%`；Debug 构建 `ILA BRAM <= 10%` |
| **断言 ③** | **综合后**（快失败） | 扫描 `synth_1/runme.log` 捕获未吸收寄存器告警，并分模块核查 `u_l1_xbar` 与 `u_acc_sram` 的 BRAM/URAM/FF 原语数 | 日志中 **`0` 条 `DSP48E2 register not absorbed`**（及同类 `not absorbed into DSP` 告警）；L1 映射 `>= 64 BRAM36`（或 `>= 16 URAM`）且 `FF <= 4,096`，ACC 映射 `>= 16 BRAM36`（或 `>= 2 URAM`）且 `FF <= 4,096` |
| **断言 ④** | **实现后**（最终签核） | 自动生成并解析 `cdc.rpt`、`methodology.rpt` 与 `power.rpt`（叠加 `WNS/TNS/WHS/THS` 与 `FAILED_NETS/LATCHES` 门禁） | `report_cdc` **`0` Critical Warning**；`report_methodology` **`0` Critical Warning**；`report_power` 满足 KV260 12V/3A 热供电预算（**`Total On-Chip Power <= 15.0 W`** 且 **`Tj <= 85.0 °C`**） |

**表 6-5：KV260 实板 Bring-up 递进式验收测试矩阵（`TC-FPGA-01..06`，支撑 `WP-17b` 与 `WP-31`）**

| 用例编号 | 验收层级与场景 | 实板输入激励与探测动作 | 硬性通过判据 |
| :--- | :--- | :--- | :--- |
| **`TC-FPGA-01`** | Overlay 加载与 MMIO 自发现 | `sudo xmutil loadapp npu_kv260_iter1` 后运行 `npu_mlp_smoke --backend uio --probe-only`，并回环写读 8 槽 48-bit `CSU_EXT_BASE` | `/dev/uio0` & `/dev/udmabuf0 (64 MiB)` 存在；`ISA_VER=0x01010000`, `CAP_MASK=0x1`, `SKU_GEOM=0x10400448`，寄存器读写 100% 精确 |
| **`TC-FPGA-02`** | 最小 `HALT` 中断与 RW1C 闭环 | 下发仅含 `NOP + HALT(notify=1, code=0x5A)` 的 16B 最小指令流 | `/dev/uio0` 阻塞 `read` 毫秒级正常唤醒；`IRQ_STATUS.ALL_DONE=1`、`COMP_CODE=0x5A`；RW1C 清灯后无虚假二次中断风暴 |
| **`TC-FPGA-03`** | 48-bit 跨 4KB / >2GB DMA 环回 | 在 `udmabuf0` 构造起始地址紧贴 `0x0FC0` 跨 4KB 边界（及落在 `0x8_0000_0000` 高 2GB 段）的 `TMA_LOAD_2D → TMA_STORE_2D` 搬运 | HP0 零 `AXI_BUS_ERR`；开启 `strict_cache` 毒化预填下，Clean/Invalidate 后回读数据与源缓冲 100% 逐字节吻合 |
| **`TC-FPGA-04`** | 单算子尾块 GEMM + Bias + ReLU | 下发对齐 `(32, 64, 32)` 与非 16 对齐尾块 `(13, 64, 25)` 单层 `.npub` | `LinuxUioBackend == PVBackend` 0 字节差异（0-ULP） |
| **`TC-FPGA-05`** | **主验收用例：真实 `.onnx → .npub` 多轮连续推理** | 运行 `run_kv260_smoke.sh` 加载标准 2-Layer INT8 MLP Bundle（Iter-3A 扩至 YOLOv8s + Qwen2.5-3B 切片），连续背靠背执行 10 轮 | 10 轮输出与 `PVBackend` **100% 0 字节差异**；无跨轮 L1/ACC/CSR 状态串扰；`CSU_PERF_CYCLE` 抖动 `< 5%` 且与 `CA Model (kv260)` 误差 `< 15%` |
| **`TC-FPGA-06`** | 硬件异常注入与 `CSU_SOFT_RESET` 热恢复 | 故意下发非法指令（`CLASS=0xF`）与 L1 越界地址（`0x2000`）触发错误中断 → 执行 `CSU_SOFT_RESET` 排空复位 → 立即重跑 `TC-FPGA-05` | 精确捕获 `ILLEGAL_INSN / L1_OOB` 与出错 `CUR_PC`；软复位期间 **ZynqMP HP0 零挂死**（无需重启板卡），紧接重跑的合法 MLP 100% Bit-Exact 通过 |

---

### 6.5 设计边界、显式取舍与当前已知局限（Known Limitations & Non-Goals）

为确保方案短板与演进边界在进入实板综合前即完全透明，下表显式列出 `2.3` KV260 物理实现方案的当前非目标与已知物理边界：

**表 6-6：`2.3` KV260 物理实现显式取舍、设计边界与已知局限清单**

| 维度 | 当前阶段显式取舍 / 已知局限 | 工程依据与后续演进路径 |
| :--- | :--- | :--- |
| **1. `Iter-1` 单时钟与单口 HP0** | `create_bd.tcl` 当前默认实例化 `KV260_ITER1_K2`（`PHYS_K0=2, 100 MHz, 1×128b HP0, ASYNC_AXI_CDC=0`），暂未在 BD 中激活第二路 `HP1` 与 `pl_clk1` | 优先将 PS–PL 驱动、48-bit 分段 DDR4、Cache 刷洗与中断闭环从高频 CDC 拥塞中正交解耦；`Iter-3A (WP-31)` 启用 `HP0+HP1` + `pl_clk1 = 150–200 MHz` + 解注释 `.xdc` 第 4 节 `set_max_delay -datapath_only` |
| **2. `K0=4` 高 DSP 占比收敛余量** | `PHYS_K0=4` 在常规 1 MAC/DSP 映射下消耗 `1,072 / 1,248 (85.9%)` 颗 DSP48E2，布局布线拥塞显著高于 `K0=2 (43.6%)` | 通过分级门限（`K0=2 ≤ 60%` vs `K0=4 ≤ 90%`）消除与旧 `≤ 80%` 的纸面冲突；Iter-3A 实板冲 200 MHz 时结合 DSP48E2 `PCOUT→PCIN` 同列级联、Pblock 区域约束与 `PostRoutePhysOpt`（或按需开启 `KV260_DSP_DUAL_PACK=1`） |
| **3. UIO 单租户与实板免内核态驱动** | `npu_kv260.dtsi` 采用 `generic-uio + u-dma-buf`（64 MiB CMA），仅适用于特权单进程评估与 Bring-up，不提供多进程 IOMMU 隔离 | 零树外 `.ko` 维护风险，快速锤炼纯 C `NpuHal` 8 原语；量产多进程隔离与 DMA 安全沙箱由 `3.3` 在量产 SoC 上平滑切换至 Linux `drivers/accel/`（DRM + IOMMU）后端 |
| **4. 离线主机无 Vivado 实测局限** | Apple Silicon macOS 开发机无法原生运行 x86 Vivado，本地仅能通过 `yosys / audit_rtl_depth.py` 与 `tclsh` 语法/模拟门禁预检 | 真实 `WNS / report_utilization / report_cdc / report_power` 实测数据须在 x86 Linux Vivado 宿主机跑通三条批处理脚本后回填 [`docs/fpga_bringup.md`](../../docs/fpga_bringup.md) 表 4-1 实测台账 |
