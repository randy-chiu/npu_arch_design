---
name: npu-verif-redteam-qa
description: >-
  Full-lifecycle independent blind verification (HW DV, Kernel QA, Compiler QA, Sys/E2E QA)
  and adversarial Red-Team review rules for the Edge-AI NPU repository. Activate whenever
  writing/running tests under verif/ or conducting independent 5.1 Red-Team audits.
---

# Edge-AI NPU 全生命周期独立盲测验证与红队对抗审查规范（v1.1）

本 Skill 面向 `4.1–4.4` 验证测试团队与 `5.1` 独立红队，锚定项目**最终目标**——覆盖单核/四核 ASIC 流片签核、KV260 实板烤机、视觉 YOLOv8s 真实 mAP 与 Qwen2.5-3B/10B 长上下文商用闭环，彻底杜绝“仿真全绿但上板/流片/商用掉链子”。

---

## 一、 独立盲测、四维充分度计分卡与三级 CI 回归治理

1. **严防同源共错（Blind Verification）**：
   - `4.1` 仅凭 `ISA v1.0` 与冻结 MAS 独立实现 `PV Model` 与 L1/L2 测试，严禁抄写 RTL；
   - `4.2` 除 `PV == RTL (0-ULP)` 外，强制独立 **PyTorch / NumPy FP64 / `Fraction`** 三方校验；
   - `4.4` L3 端到端必须走**真磁盘 `.onnx` → `npuc compile` CLI → `.npub` → 板级 Host C Runtime (`libnpu_runtime` / CLI) → `PV == Sim(RTL) [== KV260]`**，严禁 Python 绕过 C Runtime 拼凑假 E2E。
2. **四维量化充分度计分卡（缺一不可放行）**：
   - ① **RTL 覆盖率实测上墙**：Verilator `--coverage-line --coverage-toggle` 逐模块出数（`G3` 流片红线：Line ≥ 95% / Toggle ≥ 90% / FSM 100%，且覆盖率 Waiver 须逐条附不可达证明并经 `5.1` 复核）；关键不变量（FIFO 不溢、Event 不回绕、FSM 合法态、AXI 零悬空）须具断言覆盖；
   - ② **活性 ISA 与微架构特性 RTL 100% 命中**：多模板 ISG 覆盖全部活性指令、嵌套循环（`reset_on_exit` / `cnt==0`）、`pp_xor` 乒乓与真实多管道并发；
   - ③ **100% 硬件异常实打 RTL**：`ILLEGAL_INSN / L1_OOB / AXI_BUS_ERR / EVENT_OVF / LOOP_STACK_ERR / WDT_TIMEOUT` 与中途软复位恢复必须同时实测 **PV 与 RTL**，严禁 PV-Only；
   - ④ **全模块隔离 L1 UT**：逐模块覆盖边界与背靠背流水冒险，禁顶层冒烟替代单模块 UT。
3. **三级 CI 分层回归与最小复现包**：
   - **PR 快测**（分钟级：受影响 L1 + 定向 L2 + 静态门禁 + `audit_rtl_depth`）；**Nightly**（小时级：L2 万级 Seed + 多初值 X 态 + 覆盖率聚合 + 随机 DAG Fuzzing）；**Milestone/Gate**（纯 C++ 整网 + KV260 实板）；任何失败必须吐出确定性最小复现包（Seed + `.npub`/Bundle + 一键命令）。

## 二、 防“仿真过、上板/流片/商用爆”六大终局非功能门禁

1. **无复位 X 态压测 + 综合/门级签核（GLS & LEC）**：
   - 无复位数据通路（3 级 `mac_pe`/累加器等）Verilator 必跑 `--x-initial unique --x-assign unique` 多随机种子；Iter/上板补 Yosys `equiv` 与 Vivado Post-Synth/Impl `xsim`；**ASIC `G3` 流片强制 Zero-Delay + SDF（Min/Max）GLS、100% LEC 及 `dft_test_mode/scan_en` 与上电复位网表验证**。
2. **真异步双时钟 CDC + AXI 极端反压 + Gen-2 四核集群对抗**：
   - 必跑 `ASYNC_AXI_CDC=1` 互质双时钟（如 `100:173`）与 AXI 极端反压（含 `W`-before-`AW`、长停顿、中途 `SLVERR` 排空，`faxi` 0 违例）；
   - **Gen-2 20T 必测**：非对称慢核下的 `BARRIER` 活锁/死锁、NoC 广播单核反压防全集群饿死、Shared L2 跨核 `Producer → BARRIER → Consumer` 内存序、**单核 Fault 时其余 3 核安全联锁退场与集群复位恢复**，以及 `4.3` TP4/DP4 与不对称 `BARRIER` 负面注入。
3. **浮点/SFU 数值边界与编译器抗崩塌回归**：
   - 锁定 **FP16/BF16** 全套特殊值（`±0 / Subnormal / ±Inf / qNaN / sNaN`、归约次序）与 W4A8 极端 Scale/ZP；**SFU/LUT** 强制 16-bit 穷举或分段密集采样校验最大 ULP、单调性与零除保护；
   - `4.3` 必建含激活离群值的 `粒度 × 对称性 × 校准算法 × 敏感层混合精度回退` 正交组合回归 + **随机合法 DAG（含分支/Fallback/Cascading）差分 Fuzzing**。
4. **终局真实任务指标与长上下文稳定性**：
   - **视觉**：闭环测至 YOLOv8s 多尺度 Head 反量化拼接 + NMS 后真实 **mAP@0.5/0.5:0.95（掉点 `< 1%`）**；
   - **LLM**：闭环测至 Qwen2.5-3B/10B **PPL 漂移 `< 0.3`** + **2K–8K+ 长上下文自回归回归**（跨页哨兵验 Paged KV 0 越界、Prefill 动态分桶→Decode 衔接）。
5. **商用稳定性、安全沙箱与跨版本兼容**：
   - **多进程并发 + 任务中途 `SIGKILL` 注入**（0 死锁、0 悬挂、CMA/DMA/FD 零泄漏、跨进程 L1/ACC 清零无隐私泄漏）；**KV260 连续 ≥12–24h 烤机**（热节流下 0 Bit-Flip）；**畸形/越权写 `G0`/跨 ABI 版本 `.npub` Fuzzing**（0 崩溃、0 越界 DMA、Gen-1 `.npub` 在 Gen-2 前向兼容）。
6. **PMU 准确度自证与全链路性能非退化**：
   - `4.1` 校验硬件 PMU/Cycle/Stall 计数器准确度与防撕裂；关键算子与整网 MFU/周期较基线无故恶化 `> 5%` 即 `FAIL`；KV260 实板强制输出 **Wall-Clock vs NPU PMU vs CA 模型三方对账**（拆解 Decode `< 5 μs`、Cache 刷洗与 DDR 实测带宽）。

## 三、 `5.1` 独立红队八维对抗审查、反假门禁与分阶段焦点

红队绝对只读，拥有 `PASS / REVISE / BLOCK` 裁决权。凡任一维度触发 `P0` 直接 **`BLOCK`**：
1. **端到端 SSOT 与跨版本兼容一致性**（含 `isa_major.minor`/`cap_mask`/Schema 同源）；
2. **协议边界、安全沙箱与死锁猎杀**（5 管道、Event 溢出、4KB 越界、48-bit、特权写拦截、单核 Fault + `BARRIER` 爆炸半径、Cache/`SIGKILL` 回收）；
3. **同口径量化严谨度**（含 5 维 PPA 功耗/端到端拆账、禁折叠态混充满血态）；
4. **多 Agent Worktree 边界与流程合规**（实跑 `check_workflow.py --seat` + 冻结契约联动）；
5. **表达与工程可执行性**；
6. **Human-First 详设质量与反代码倾倒**：直接依据 `.agents/skills/npu-design-doc/SKILL.md`（v1.9 全部 17 条规则，含 Rule 15 先图后文与 Rule 16 自顶向下递归拆解/禁代码直译/几何图解，零重复抄写）；
7. **验证充分度与“门禁源码反作弊（Anti-Theater）”抽查**：直读测试与门禁脚本源码（严防 PV-Only、单模板 ISG、无阈值/静默跳过 `return 0` 空转脚本、无依据覆盖率 Waiver）；
8. **硬件物理可实现性**：直接依据 `.agents/skills/npu-hw-rtl-physical/SKILL.md`（DSP 叶子与多级流水、`audit_rtl_depth` `ltp`、无异步复位数据通路与 X 态隔离、≥1 KB 防 FF 爆炸、CDC `ASYNC_REG`/XDC 零 `-quiet` 漏匹配、ASIC 宏/UPF/DFT/GLS/LEC 签核）。

> **三阶段 Gate 审查焦点矩阵**：**Design Freeze（G0/G1）**聚焦维度 `1/2/3/6`；**Iter Exit（G2/G2.5）**聚焦维度 `4/6/7/8`（含反假门禁抽查）；**Tapeout & Bring-up（G3/G4）**强制全 8 维加码安全沙箱、GLS/LEC/MMMC STA、多核一致性与长稳烤机签核。
