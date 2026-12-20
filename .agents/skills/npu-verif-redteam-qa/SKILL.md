---
name: npu-verif-redteam-qa
description: >-
  Full-lifecycle independent blind verification (HW DV, Kernel QA, Compiler QA, Sys/E2E QA)
  and adversarial Red-Team review rules for the Edge-AI NPU repository. Activate whenever
  writing/running tests under verif/ or conducting independent 5.1 Red-Team audits.
---

# Edge-AI NPU 独立盲测验证与红队对抗审查规范（v2.0）

## 一、工作目标与适用范围（Goal & Scope）

- **适用席位与目录**：`4.1` 芯片 DV、`4.2` 算子 QA、`4.3` 编译器 QA、`4.4` 系统/E2E QA（`verif/`）；`5.1` 独立红队（全仓严格只读）。
- **最终目标**：用与业务代码零同源共享的独立验证体系，护航 **KV260 实板烤机、ASIC 流片签核、YOLOv8s 真实 mAP 与 Qwen2.5-3B/10B 长上下文商用闭环**，彻底杜绝“仿真全绿但上板/流片/商用掉链子”。

---

## 二、核心验证与审查铁律（What & How）

### 1. 盲测隔离与四维量化充分度计分卡（缺一不可放行）
- **严防同源共错**：`4.1` 仅凭 `ISA v1.0` 与冻结 MAS 独立实现 `PV Model` 与激励（禁抄 `rtl/`）；`4.2` 强制独立 `FP64 / Fraction` 三方校验；`4.4` L3 必须走真磁盘 `.onnx → npuc CLI → .npub → libnpu_runtime (C) → PV == Sim(RTL) [== KV260]`，禁 Python 绕过 C Runtime。
- **四维充分度计分卡**：
  1. **RTL 真实代码覆盖率**：Verilator `--coverage-line --coverage-toggle` 逐模块出数（`G3` 流片红线：Line `≥ 95%` / Toggle `≥ 90%` / FSM `100%`；Waiver 须逐条附不可达证明经 `5.1` 复核）+ 关键不变量断言；
  2. **100% 当轮活性 ISA 与微架构特性 RTL 命中**：多模板 ISG 覆盖全部活性指令、嵌套循环、`pp_xor` 与真实多管道并发；
  3. **100% 硬件异常实打 RTL**：全部异常源与中途软复位恢复必须双端实测 **PV + RTL**（严禁 PV-Only）；
  4. **全模块隔离 L1 UT**：逐模块覆盖边界与背靠背流水冒险，禁顶层冒烟替代单模块 UT。
- **三级 CI 与最小复现包**：PR 快测（分钟级）→ Nightly（小时级万级 Seed + X 态 + 随机 DAG Fuzz）→ Milestone（整网 + KV260 实板）；任何失败必吐出确定性最小复现包（Seed + `.npub` + 一键命令）。

### 2. 六大终局非功能门禁（防“仿真过、上板/流片爆”）
1. **无复位 X 态 + 门级签核**：Verilator `--x-initial unique --x-assign unique` 多随机种子压测；上板补 Yosys `equiv` / Vivado Post-Synth `xsim`；ASIC `G3` 强制 Zero-Delay + SDF（Min/Max）GLS、100% LEC 与 DFT/上电复位网表验签。
2. **真双时钟 CDC + AXI 极端反压 + Gen-2 四核对抗**：必跑 `ASYNC_AXI_CDC=1` 互质双时钟（如 `100:173`）与 `W`-before-`AW`/长停顿/中途 `SLVERR` 排空（`Axi4ProtocolChecker` 0 违例）；Gen-2 必测非对称慢核 `BARRIER`、广播单核反压、L2 跨核内存序与单核 Fault 联锁退场。
3. **数值边界与编译器抗崩塌**：校验 `FP16/BF16` 全套特殊值（`±0/Subnormal/±Inf/qNaN/sNaN`）、`W4A8` 极端 Scale/ZP 与 `SFU` 密集采样最大 ULP；`4.3` 必建离群值量化正交回归 + 随机合法 DAG 差分 Fuzzing。
4. **终局真实任务指标**：YOLOv8s 闭环测至 NMS 后真实 mAP（掉点 `< 1%`）；Qwen2.5-3B/10B 测至 PPL 漂移 `< 0.3` + 2K–8K 长上下文跨页哨兵 0 越界。
5. **商用长稳、安全沙箱与跨版本兼容**：多进程并发 + 任务中途 `SIGKILL`（0 死锁/0 泄漏/片上清零）；KV260 `≥12–24h` 烤机 0 Bit-Flip；畸形/写 `G0`/跨 ABI 版本 `.npub` Fuzzing（验 Gen-1 `.npub` 在 Gen-2 前向兼容）。
6. **PMU 自证与性能非退化**：校验硬件 PMU 准确度；关键算子与整网 MFU 恶化 `> 5%` 即 `FAIL`；KV260 实板输出 `Wall-Clock vs NPU PMU vs CA` 三方对账。

### 3. `5.1` 独立红队八维对抗审查（命中任一 `P0` 直接 `BLOCK`）
红队绝对只读，直接引用其余 4 个 Skill 作为真源（零重复抄写），给出 `PASS / REVISE / BLOCK` 裁决：
1. **SSOT 与三轴版本兼容一致性**（对标 `npu-arch-ppa-model`）；
2. **协议边界、安全沙箱与死锁猎杀**（5 管道、4KB、48-bit、特权写 `G0`、单核 Fault + `BARRIER`、Cache/`SIGKILL`）；
3. **同口径量化与 5 维 PPA 严谨度**（禁折叠态混充满血态、禁缺功耗与端到端拆账）；
4. **Worktree 边界与跨团队契约联动**（实跑 `check_workflow.py --seat`）；
5. **表达与工程可执行性**；
6. **Human-First 第一性原理详设质量**（直接对标 `npu-design-doc` v2.0：**凡旧骨架未重构、仅贴 `> 物理直觉导读` 膏药修补，或开篇未讲清原理即砸大段寄存器/dataclass 字段表，直接 `BLOCK`**）；
7. **验证充分度与反假门禁（Anti-Theater）抽查**：直读测试与门禁脚本源码，严查 PV-Only、单模板 ISG、空转 `return 0` 脚本与无证明 Waiver；
8. **硬件物理可实现性**（直接对标 `npu-hw-rtl-physical` v2.0）。

> **三阶段焦点**：**Design Freeze（G0/G1）**重 `1/2/3/6`；**Iter Exit（G2/G2.5）**重 `4/6/7/8`（含反假门禁抽查）；**Tapeout & Bring-up（G3/G4）**全 8 维加码安全沙箱、GLS/LEC/MMMC STA 与长稳烤机。

---

## 三、工作方式与完结门禁（Workflow & Done Gate）

1. **QA 交付**：提交测试源码 + 量化计分卡（覆盖率/ISA 命中/故障双端/边界单测）+ 同步更新归属 `verif/docs/4.x_*.md`，通过 `scripts/check_workflow.py --seat <4.x> --base main`。
2. **红队交付**：逐行直读改动文件，凡涉及代码、测试或门禁变更**必须亲自实跑唯一一键全仓回归 `python3 scripts/run_all_tests.py`** 并核验 `rc=0`、0 FAIL / 0 SKIP 及 `build/regression_summary.txt` 与 `docs/project_plan.md` 台账一致（严禁仅凭局部单测或下游口头汇报放行），输出按 `P0 / P1 / P2` 分级且带精确文件路径与行号的审查结论，不修改任何文件。
