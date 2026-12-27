# Edge-AI NPU: Open Full-Stack Silicon, Static ONNX Compiler & Verification (`4 TOPS → 20 TOPS`)

[![Live White-Box Docs](https://img.shields.io/badge/Live_Docs-GitHub_Pages_(64_Docs_·_87_SVGs)-0284C7?logo=readthedocs&logoColor=white)](https://randy-chiu.github.io/npu_arch_design/)
[![Docs & Static Gates](https://github.com/randy-chiu/npu_arch_design/actions/workflows/pages.yml/badge.svg)](https://github.com/randy-chiu/npu_arch_design/actions/workflows/pages.yml)
[![Tests](https://img.shields.io/badge/Tests-368%2F368_PASS_(0_Skip)-16A34A)](#12-cli-compile-disassemble-offline-368-test-regression--interactive-docs)
[![4T Yosys PPA](https://img.shields.io/badge/4T_Yosys_PPA-1%2C760.5_kGE_·_301_KB_SRAM_·_0_Latch-4F46E5)](docs/chip_design_master.md)
[![Zero Commercial EDA](https://img.shields.io/badge/EDA-Zero_Commercial_(Verilator_%2B_Yosys)-0F172A)](#1-try-it-in-30-seconds-real-photos-zero-commercial-eda)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**[简体中文](README.md)** | **English** · **[Interactive White-Box Docs Site (GitHub Pages)](https://randy-chiu.github.io/npu_arch_design/)**

**An open-source, zero-commercial-EDA Edge-AI NPU stack from scratch: synthesizable SystemVerilog RTL, deadlock-verified static ONNX compiler, C11 HAL runtime, and a live interactive Vision Demo App running 4 real pretrained `YOLOv8` & `ResNet-18` models.**

> **What Works Today (`Iter-2A` Closed)** — No FPGA board or commercial EDA license required. With 2 commands after cloning, drag any real photo into your browser to execute **4 official pretrained vision ONNX models (`YOLOv8n-320` / `ResNet-18-224` / `YOLOv8s-320` / `YOLOv8n-640`) → `npuc` static compiler (`.npub`, 1 single pure-NPU subgraph, 0 mid-graph CPU fallback) → C11 Runtime → Bit-Exact `0-ULP` execution**, inspect the **5-pipe CA bottleneck breakdown & live cross-model comparison table**, and run **1-click real Verilator RTL (`PHYS_K0=8` ASIC & `PHYS_K0=2` FPGA folding) byte-exact `0-ULP` verification**.

![Edge-AI NPU Phase 2A Interactive Vision Demo: Real YOLOv8n Side-by-Side Detections + 4T Telemetry + Verilator RTL 0-ULP Pass](docs/assets/vision_demo_hero.png)

| Verified Metric (`Iter-2A` Closed Baseline) | Measured Result (100% Locally Reproducible via `run_all_tests.py`) |
| :--- | :--- |
| **Real Pretrained Vision Models (`apps/vision_demo/`)** | All 4 official models verified end-to-end: **`YOLOv8n (320 / 640)`** 152-layer `0-ULP` (`bus.jpg` `Cos 0.9994`, `5/5` detections matching FP32; `zidane.jpg` `Cos 0.9997 / 31.5 dB`), **`YOLOv8s (320×320)`** (`Cos 0.99943`, `4/4` detections), **`ResNet-18 (224×224)`** `5/5` Top-5 match — all **1 single NPU subgraph, 0 mid-graph CPU fallback** |
| **ISA & Zero-Recompile Portability** | Fixed-width `64-bit`, **39-op orthogonal `ISA v1.0`** (`24` active ops incl. `Im2Col`, `Resize`, `4 KB LUT_SRAM`, `PPU FP16`) · Same `.npub` executes **`0-ULP` bit-exact** across `GEN1_4T (K0=8)` and `KV260 FPGA (K0=2/4)` via hardware FSM time-folding |
| **Full 4T Yosys ASIC Synthesis PPA** | Core logic area **`~1,760.5 kGE`** (**69.4%** of `2,535 kGE` budget, leaving `~774.5 kGE` for `Iter-2B` LLM) · **`36 × $mem_v2 = 301 KB`** exact macro closure · **`0 $_DLATCH`** · All 9/9 RTL modules **`ltp ≤ 120`** |
| **Pipeline Speedup & Cycle Calibration** | Full 4-engine pipelining (`OPT-I2-01..06`) + `4 KB` diagonal SRAM `IBUF_A` (`3.32×` MLP speedup) · 22-point real Verilator RTL `CA` calibration **`MAE = 0.56% / Max = 4.08%`** (15/22 points `0.00%`) · Single-layer GEMM / `1×1` hotspot 4T `MFU 58.1%–72.9%` (real whole-network CNN currently `5.2%–9.3%` due to `Im2Col` short-burst AXI latency wall, tracked as Track B `ADR-001`) |
| **Auto-Tuning & Full Regression Gate** | `eval_kernel.py` + `TacticCostCache` + `npuc --cost-cache` achieves **`~16%` real RTL E2E speedup** (`3.87×` on `SPPF 5×5`) · **`368 / 368` automated tests PASS** (`348 pytest + 12 C++ ASan/UBSan + 8 Verilator L1/KV260/CDC/X-Prop UT`, `0 FAIL / 0 SKIP`) |
| **Codebase & White-Box Documentation** | **176 source/verif files · `96,516` effective LOC** · **64+ first-principles architecture docs · 87 geometry-audited SVGs** (browsable live on [GitHub Pages](https://randy-chiu.github.io/npu_arch_design/) or locally) |

---

## 1. Try It in 30 Seconds (Real Photos, Zero Commercial EDA)

With `Python 3.10+`, `numpy`, a C11/C++17 compiler (Clang/GCC), and open-source `Verilator` (plus optional `Yosys` for synthesis), you can run the live interactive demo and full regression suite on macOS or Linux:

### 1.1 Launch the Interactive NPU Vision Demo Web App

```bash
# 1. Fetch official pretrained ONNX weights (ResNet-18 / YOLOv8n / YOLOv8s) & sample photos into gitignored cache build/vision_demo_models/
#    (Large binaries stay out of Git history; downloaded once and cached locally alongside compiled .npub files)
python3 apps/vision_demo/fetch_models.py

# 2. Start the zero-dependency local Web App -> open http://127.0.0.1:8765 and drag any JPG/PNG/WebP photo!
python3 apps/vision_demo/server.py --port 8765
```

Upload any real photo to compare **NPU INT8/FP16** vs. **CPU FP32 Golden** side-by-side, inspect `.npub` ISA counts and 4T `CA` FPS/latency telemetry, and click **Verilator RTL (`K0=8/2`) 0-ULP Verify** to run real SystemVerilog simulation live from the browser.

### 1.2 CLI Compile, Disassemble, Offline 368-Test Regression & Interactive Docs

Beyond the browser Web App, developers can invoke the `npuc` static compiler directly from the terminal, inspect `.npub` binary fences/ISA streams, and run the complete zero-network regression suite locally. Run `--help` first to discover all compiler flags and quantization options; the commands below walk through compilation, full 368-test verification, and offline HTML documentation rendering:

```bash
# 0. Discover all npuc CLI subcommands and quantization flags
PYTHONPATH=. python3 -m sw.compiler.cli --help

# 1. Compile an ONNX model with static vector-clock deadlock proof -> inspect 128B NpubHeader & disassemble 64-bit ISA
PYTHONPATH=. python3 -m sw.compiler.cli compile verif/e2e/fixtures/mlp2_16x64x64_res.onnx -o build/mlp2_gen1.npub --sku GEN1_4T
PYTHONPATH=. python3 -m sw.compiler.cli inspect build/mlp2_gen1.npub
PYTHONPATH=. python3 -m sw.compiler.cli disasm build/mlp2_gen1.npub

# 2. Run all 368 offline regression tests (zero network required: SVG/HTML/Workflow/Yosys Depth/C++ Runtime/Verilator RTL/348 pytest)
python3 scripts/run_all_tests.py

# 3. Build and open the 64-doc interactive HTML architecture site (dual-axis TOC, KaTeX math, 87 SVGs, hover glossary)
python3 scripts/render_docs_html.py --open
```

---

## 2. Motivation & Comparison with Existing Open-Source Accelerators

Engineers studying CPUs or minimal GPUs at the RTL level have great references like `tiny-gpu` and RISC-V cores. For **modern edge AI NPUs**, however, open-source options split into two extremes:

- **Minimalist educational cores** (`tiny-gpu`, toy `tiny-npu` demos): concise Verilog, but typically built on ideal single-block SRAMs or sequential FSMs—omitting single-port 6T SRAM multi-subbank conflict interleaving, scoreboardless 5-pipe async event sync, static deadlock verification, unaligned AXI 4KB burst splitting/draining, and FPGA-to-ASIC PPA closure.
- **Legacy or framework-coupled accelerators** (NVIDIA `NVDLA`, UCB `Gemmini`, Apache `TVM-VTA`): `NVDLA` stopped evolving in the 2018–2021 fixed CNN era, while `Gemmini` is tightly coupled to `Chisel / Scala / Chipyard / Rocket-Chip`.

This project bridges that gap with **readable synthesizable SystemVerilog, Python 3, and C11/C++17**, documenting every microarchitectural trade-off, bitfield, compiler pass, and real-world bug post-mortem from first principles.

| Dimension | NVIDIA NVDLA | UCB Gemmini | Educational Tiny-GPU / NPU | **This Repo (Edge-AI NPU)** |
| :--- | :--- | :--- | :--- | :--- |
| **Target Workloads** | Fixed CNN pipeline (archived) | Matrix/CNN on RISC-V SoCs | Small toy kernels | **Real CNNs (`YOLOv8 / ResNet-18`) + upcoming W4A8 LLMs (`Qwen2.5`)** |
| **Hardware Language** | Verilog + Perl macro scripts | Chisel / Scala (Chipyard) | Minimalist Verilog / SV | **Readable synthesizable SystemVerilog** (`.jsonc` SSOT generates `.svh / .h / .py`) |
| **Control & Concurrency** | Host ping-pong register writes | Tightly coupled RISC-V RoCC | Sequential FSM / global stall | **`1× Global CSU` + No per-core scalar CPU** (4-level `HW_LOOP` + `@AGU pp_xor` + 5 async pipes) |
| **Compiler & Safety** | Legacy C++ stack | C macro templates / MLIR | Linear allocator / hand asm | **Decoupled 3-stage `npuc`** (Joint DP + **Vector-Clock zero-deadlock proof** + auto-tuning cache) |
| **Binary Portability** | Recompile per config | Tied to array parameters | Fixed single size | **Zero-recompile `.npub`** across ASIC (`K0=8`) and FPGA (`K0=2/4`) via hardware folding (`0-ULP`) |
| **Transparency & Demo** | Integration manual only | Papers + user docs | Introductory tutorials | **64+ first-principles docs + 87 audited SVGs + Live Vision Web App + 38 root-cause post-mortems** |

![4T to 20T Scalable Edge-AI NPU Cluster Architecture](docs/assets/npu_4t_20t_cluster_arch.svg)

---

## 3. Core Architecture & Engineering Highlights

### 3.1 Scalar-CPU-Free 5-Pipe Microarchitecture & Exact `301 KB` SRAM Closure

To scale cleanly from 4 TOPS to 20 TOPS without paying per-core scalar CPU/I-Cache area and verification costs, the design pairs **`1× Global CSU`** with a lightweight **`Core Frontend`** (`4 KB InstBuf`, 4-level zero-bubble `HW_LOOP`, 8-slot `@AGU pp_xor`, `5×8` value-snapshot FIFOs, and a `16×4b` event scoreboard) driving `TMA_LD`, `TMA_ST`, `MXU`, `PPU`, and `VEC` asynchronously:

- **Exact `301 KB` On-Chip Memory Mapped to `36 × $mem_v2` Macros (`0` Latches, `0` FF Degradation)**: `256 KB` 4-BG×4-SubBank L1 + `32 KB` Dual-Bank ACC + `4 KB` 8-Bank diagonal SRAM `IBUF_A` (saving `~102 kGE`) + `4 KB` 8-Bank `LUT_SRAM` (`0-ULP` `SiLU` & arbitrary unary ops with 8-lane write-snoop cache) + `4 KB InstBuf` + `1 KB RF`;
- **Zero-Mid-CPU Vision CNN Datapath**: Divider-free `TMA_LOAD_IM2COL` (with zero-AXI out-of-bounds padding), `TMA_RESIZE` sharing `Port M1` with `TMA_ST` (keeping 9-port `l1_xbar` untouched at `ltp=79`), and Option A fused `PPU` (`Act → ResAdd`, `UINT8` & native `FP16 0x8`).

![Single MXU_GEMM In-Core Execution: Asymmetric A/B Slicing & Concurrent Pipeline](docs/assets/compiler_gemm_pipeline_slicing.svg)

### 3.2 Decoupled Static Compiler `npuc`, Vector-Clock Verification & Auto-Tuning

`sw/compiler/` and `sw/kernels/` are decoupled via 5 white-box contracts (`op_contract.py`, analogous to `GCC/ld ↔ libc`), allowing new Tier-2 micro-kernel tactics or AI-generated kernels to plug in with **zero lines of change in the global scheduler**:

- **Sub-10s Full-Network Compilation & Formal Deadlock Proof**: Joint DP L1 residency, strip-cascade group-atomic DDR Arena coloring, `O(5M)` 5-pipe vector-clock 16-slot interference-graph coloring (compiling 147K-instruction `YOLOv8n` in `~5–8s` with `0` Star Barriers), and `static_gate.py` proving zero deadlocks, zero RAW/WAR/WAW races, and zero OOB accesses;
- **Closed-Loop Kernel Auto-Tuning (`OPT-EVAL-AI-LOOP`)**: `scripts/eval_kernel.py` benchmarks candidate micro-kernels in sandboxed tournaments with 7 bottleneck diagnostics, persists verified winners into an atomic, tamper-resistant `TacticCostCache`, and feeds `npuc compile --cost-cache` (`~16%` real RTL E2E speedup; `3.87×` on `SPPF 5×5`).

![Decoupled 3-Stage Compiler & Two-Tier Kernel Tactic Pool Architecture](docs/assets/compiler_kernel_arch_link.svg)

### 3.3 Human Chief Architect + 20-Seat AI Agent Engineering Discipline

Beyond the silicon and compiler stack, this repo documents an auditable workflow for building a **96.5K LOC** hardware/software system with **20 isolated agent seats, 6 first-principles domain skills (`.agents/skills/`), strict Doc-First (`Design → Code`) wave gates, Step-0 zero-code Red-Team blind reviews, and deterministic Python gates**. All 38 real silicon deadlocks, synthesis regressions, compiler corner cases, and real-model bugs caught across `Iter-1` and `Iter-2A` are openly archived in [docs/engineering_ledger.md](docs/engineering_ledger.md).

---

## 4. Roadmap & Verified Progress

The Gantt chart and milestone table below separate locally reproducible verified capabilities from upcoming phases. With `Iter-2A` closed (full pipelining + Vision CNNs + auto-tuning + playable Web App), the next active milestone is **`Iter-2B` (`Qwen2.5-0.5B → 3B` W4A8 Transformer + Interactive Local LLM Chat Demo)**.

![Edge-AI NPU Multi-Team Roadmap & Milestone Progress Gantt Chart](docs/assets/npu_project_roadmap_gantt.svg)

| Milestone | Status | Verified Baseline / Next Focus |
| :--- | :---: | :--- |
| **`Iter-1` Full-Stack Sim Baseline (`G2-Sim`)** | **Closed (`232/232 PASS`)** | 39-op `ISA v1.0` SSOT; 3-stage `mac_pe` RTL; disk `.onnx → npuc → C11 Runtime → PV == RTL (K0=8/2)` `0-ULP` |
| **`Iter-2A` Pipelining + Vision CNN + Auto-Tune + App** | **Closed (`368/368 PASS`)** | Full 4-engine pipelining (`3.32×` speedup); 24 active ISA + `4 KB LUT_SRAM` (`1,760.5 kGE / 301 KB / 9/9 ltp≤120 / 0 Latch`); `0.56%` `CA` error; **4 real vision models live Web App + 5-pipe bottleneck analysis + 1-click Verilator RTL `0-ULP`** |
| **`Iter-2B` Edge LLM (`Qwen2.5-0.5B → 3B`)** | **Next Active Phase** | Activate all 35 Gen-1 ISA ops (on-the-fly `W4A8`, `FP16/BF16`, PWL `SFU`, FlashAttention-2 `ACC_RESCALE`, `KV_APPEND`) + **local interactive LLM Chat Demo App** |
| **Kria KV260 Board (`G2-Board`) & `Gen-2 20T`** | **Wrapper Ready · Scheduled** | Physical KV260 (`PHYS_K0=2/4`) board bring-up; 4-core cluster + Shared L2 (2–4 MB) + Broadcast NoC (`TP4/DP4`) |

---

## 5. Repository Layout & Documentation Map

Every governed source and test file includes top-of-file `Design-Doc / Sections` traceability headers linking back to our white-box architecture documents (browsable interactively via `python3 scripts/render_docs_html.py --open` or GitHub Pages).

```text
npu_arch_design/
├── apps/vision_demo/              # Phase 2A Interactive Vision Web App (real YOLOv8n / ResNet-18 + 1-click RTL 0-ULP)
├── arch/                          # Hardware/ISA Single Source of Truth (.jsonc) & 64-bit ISA v1.0 spec
├── rtl/                           # Synthesizable SystemVerilog RTL (CSU, Frontend, TMA, 16-Bank L1, MXU, PPU, VEC, LUT_SRAM)
├── sw/                            # Full software stack: cost primitives, kernel tactics, 3-stage npuc, C11 HAL runtime
├── verif/                         # Physically isolated verification: PV/CA models, Verilator UT/ISG, Kernel/Compiler/E2E QA
├── fpga/kv260/ & ppa/             # AMD Kria KV260 Vivado scripts & Yosys 4T ASIC synthesis PPA/depth reports
├── docs/                          # 64+ first-principles white-box docs, project plan, engineering ledger & 87 audited SVGs
├── AGENTS.md · .agents/ · agents/ # Multi-agent charter, 6 domain skills & 18 role playbooks
└── scripts/                       # 368-test regression runner, eval_kernel.py, SVG auditor, HTML renderer & workflow gates
```

| Recommended Entry Document | Core Scope |
| :--- | :--- |
| **[Phase 2A Vision Demo App (`apps/vision_demo/README.md`)](apps/vision_demo/README.md)** | Real pretrained `YOLOv8n / ResNet-18` dataflow, model presets & 2-command launch guide |
| **[Master Design Documentation Index (`docs/README.md`)](docs/README.md)** | Complete directory of all L1 master specs, L2 subsystem overviews, and L3 module LLDs |
| **[4T → 20T Architecture Rationale](docs/architecture_rationale_4t_20t.md)** · **[Core Microarchitecture Detail](docs/microarchitecture_core_detail.md)** | Teardown of 7 commercial/open NPUs, Roofline sizing, cycle-by-cycle walkthroughs & Ch. 5 evolution history |
| **[64-bit ISA v1.0 Specification](arch/specs/npu_isa_v1.md)** · **[Chip Hardware Master](docs/chip_design_master.md)** | Bitfield encodings for all 39 ops, exact `301 KB` SRAM closure & `1,760.5 kGE` Yosys PPA breakdown |
| **[Software Stack Master](docs/software_design_master.md)** · **[Static Compiler `npuc` Overview](sw/compiler/docs/3.2_compiler_overview_lld.md)** | 5 white-box kernel contracts, asymmetric A/B slicing, auto-tuning cache & `npuc` CLI reference |
| **[Verification Master](docs/test_design_master.md)** · **[Engineering Post-Mortem Ledger](docs/engineering_ledger.md)** | 5-axis first-principles verification, `96.5K LOC` breakdown & 38 root-cause post-mortems (`Iter-1` + `Iter-2A`) |
