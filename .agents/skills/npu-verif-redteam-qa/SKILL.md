---
name: npu-verif-redteam-qa
description: >-
  Full-lifecycle independent blind verification (HW DV, Kernel QA, Compiler QA, Sys/E2E QA),
  single-command kernel evaluation harness, and two-tier independent adversarial review rules
  for the Edge-AI NPU repository. Activate whenever writing/running tests under verif/ or
  conducting independent 5.1 Red-Team / cross-boundary architecture audits.
---

# Edge-AI NPU 独立盲测验证与两层独立审查规范（v3.3）

## 一、工作目标与适用范围（Goal & Scope）

- **适用席位与目录**：`4.1` 芯片 DV、`4.2` 算子 QA、`4.3` 编译器 QA、`4.4` 系统/E2E QA（`verif/`、`scripts/eval_kernel.py`）；`5.1` 独立红队与全局架构审计（全仓严格只读）。
- **最终目标**：以与业务代码零同源共享的独立验证体系及两层独立审查机制，护航 **KV260 实板烤机、ASIC 流片签核、YOLOv8s 真实 mAP、Qwen2.5-3B/10B 长上下文商用闭环**，并为未来自动化算子生成提供确定性、秒级反馈的评测闭环。

---

## 二、核心验证与审查铁律（What & How）

### 1. 盲测隔离、四维量化充分度计分卡与单命令自动评测 Harness
- **严防同源共错**：`4.1` 仅凭 `ISA v1.0` 与冻结 MAS 独立实现 `PV Model` 与激励（禁抄 `rtl/`）；`4.2` 强制独立 `FP64 / Fraction` 三方校验；`4.4` L3 必须走真磁盘 `.onnx → npuc CLI → .npub → libnpu_runtime (C) → PV == Sim(RTL) [== KV260]`，禁 Python 绕过 C Runtime。
- **四维充分度计分卡（缺一不可放行）**：
  1. **RTL 真实代码覆盖率**：Verilator `--coverage-line --coverage-toggle` 逐模块出数（`G3` 流片红线：Line `≥ 95%` / Toggle `≥ 90%` / FSM `100%`；Waiver 须逐条附不可达证明经 `5.1` 复核）+ 关键不变量断言；
  2. **100% 当轮活性 ISA 与微架构特性 RTL 命中**：多模板 ISG 覆盖全部活性指令、嵌套循环、`pp_xor` 与真实多管道并发；
  3. **100% 硬件异常实打 RTL**：全部异常源与中途软复位恢复必须双端实测 **PV + RTL**（严禁 PV-Only）；
  4. **全模块隔离 L1 UT**：逐模块覆盖边界与背靠背流水冒险，禁顶层冒烟替代单模块 UT。
- **单命令自动评测 Harness（`scripts/eval_kernel.py`）**：面向人工调优与未来 AI Agent 自动算子寻优，提供确定性、秒级反馈的统一评测入口，一键串联四阶段并输出结构化 JSON：
  1. **3.2c 静态校验**：指令合法性、事件配对守恒与双缓冲静态死锁检测；
  2. **`pv_model` 数值对拍**：定点算子要求 0-ULP 比特精确，浮点/非线性算子按算子级阈值校验最大绝对误差、Cosine 相似度或 KL 散度；
  3. **`ca_model` + `roofline.py` 性能剖析**：输出周期数、各管道利用率、MFU、瓶颈分类与 `% of Roofline`（调用前核验 `ca_model` 已过 RTL 校准门槛）；
  4. **最小复现包与缓存写回**：失败时自动吐出确定性最小复现包（Seed + `.npub` + 复现命令），通过时支持写入 `tactic_cost_cache`。
- **双轨模型全景与双口径透明统计**：
  - `docs/test_design_master.md` 必须显式呈现 **`PV Model`（功能位精确：向上对拍独立 `FP64 / Fraction` 数学真值防同源共错，向下对拍真实 Verilator RTL）** 与 **`CA Model`（周期精确：独立 ISA 译码 + 5 管道/L1/AXI 周期仿真，向下对拍真实 Verilator RTL 硬件 PMU 校准）** 的双轨全景与分工，并维护涵盖“独立盲测 QA + 模块开发白盒”的全仓测试用例跳转总表；
  - 任何测试统计表与统计图必须显式区分**“自动化入口套件数”**与**“内部展开的真实仿真/激励次数”**（如 L1 8 套件展开 41 项定向×5 网表、L2 3 套件展开 80 随机种子+7 故障），避免只报顶层入口数误导读者判断测试规模。
- **三级 CI**：PR 快测（分钟级）→ Nightly（小时级万级 Seed + X 态 + 随机 DAG Fuzz）→ Milestone（整网 + KV260 实板）。

### 2. 六大终局非功能检查（防“仿真过、上板/流片失败”）
1. **无复位 X 态 + 门级签核**：Verilator `--x-initial unique --x-assign unique` 多随机种子压测；上板补 Yosys `equiv` / Vivado Post-Synth `xsim`；ASIC `G3` 强制 Zero-Delay + SDF（Min/Max）GLS、100% LEC 与 DFT/上电复位网表验签。
2. **真双时钟 CDC + AXI 极端反压 + Gen-2 四核对抗**：必跑 `ASYNC_AXI_CDC=1` 互质双时钟（如 `100:173`）与 `W`-before-`AW`/长停顿/中途 `SLVERR` 排空（`Axi4ProtocolChecker` 0 违例）；Gen-2 必测非对称慢核 `BARRIER`、广播单核反压、L2 跨核内存序与单核 Fault 联锁退场。
3. **数值边界与编译器抗崩塌**：校验 `FP16/BF16` 全套特殊值（`±0/Subnormal/±Inf/qNaN/sNaN`）、`W4A8` 极端 Scale/ZP 与 `SFU` 密集采样最大 ULP；`4.3` 必建离群值量化正交回归 + 随机合法 DAG 差分 Fuzzing。
4. **终局真实任务指标**：YOLOv8s 闭环测至 NMS 后真实 mAP（掉点 `< 1%`）；Qwen2.5-3B/10B 测至 PPL 漂移 `< 0.3` + 2K–8K 长上下文跨页哨兵 0 越界。
5. **商用长稳、安全沙箱与跨版本兼容**：多进程并发 + 任务中途 `SIGKILL`（0 死锁/0 泄漏/片上清零）；KV260 `≥12–24h` 烤机 0 Bit-Flip；畸形/写 `G0`/跨 ABI 版本 `.npub` Fuzzing（验 Gen-1 `.npub` 在 Gen-2 前向兼容）。
6. **PMU 自证与性能非退化**：校验硬件 PMU 准确度；关键算子与整网 MFU 恶化 `> 5%` 即 `FAIL`；KV260 实板输出 `Wall-Clock vs NPU PMU vs CA` 三方对账。

### 3. 两层独立审查机制（命中任一 `P0` 直接 `BLOCK`）
审查主体严格只读，直接引用其余 4 个 Skill 作为真源（零重复抄写），输出带精确文件路径与行号的 `PASS / REVISE / BLOCK` 裁决：

#### 第一层：模块级“文档 ↔ 代码”一致性审查（每次模块详设与编码交付必做）
由独立于编码/作者上下文的审查 Agent 逐项核对模块详设 LLD 与对应源码/单元测试：
1. **文档质量、详实度与反“合法化已知局限”审查**：对标 `npu-design-doc` v2.5，拦截局部补丁式改写、开篇堆砌字段表、缺失 6 要素张量切分几何 SVG、跨模块 API 只写概念不写精确字段原型、缺失统一单表 `TC-ID` 测试用例总表、**缺少“前置配置 / 精确激励输入 / 精确预期判据”5 要素的一句话事后摘要式用例表**，以及正文出现未收录术语表/未给跳转链接的裸内部编号（如裸 `DEC-* / OPT-*`）；**严禁仅因“文档诚实把短板写进了 `Known Limitations`，代码也确实没实现”即判定 `PASS`**——凡文档宣称“后续迭代 0 契约变动 / 调度底座 0 改动”的跨模块接口，红队必须审查其当前简化签名或局限是否会在下一代复杂算子到来时迫使契约返工，命中即直接判定 `P0/P1 BLOCK`；
2. **基于文件头溯源标签的 `Doc ↔ Code` 1-to-1 精准匹配**：强制核验每个改动源码与测试文件前 30 行的 `Design-Doc / Sections / Contracts` 头注释（配合 `check_workflow.py --check-headers`），**按头注释指向的文档与章节逐条比对**数据结构、接口签名、边界约束、状态机/算法分支与测试用例，重点拦截**“文档未写清而代码私自做妥协或加临时截断”**以及**“详设已升级但源码/测试或同模块旧章节未同步”**；
3. **反虚假门禁（Anti-Theater）与硬件物理性**：直读测试与校验脚本源码（严查 PV-Only、空转 `return 0`、无证明 Waiver），硬件模块同步核查 `npu-hw-rtl-physical` v2.1 全项物理红线；
4. **Worktree 边界与实跑回归**：核验 `check_workflow.py --seat`，凡涉及代码/测试/台账变更必亲自实跑 `python3 scripts/run_all_tests.py`（`rc=0`，`0 FAIL / 0 SKIP`）。

#### 第二层：全局跨边界架构审计（契约修订、冻结 IR 变更与里程碑收口必做）
由不隶属任何业务子模块的全局审计 Agent 执行**四向交叉核对**与**强制边界反例验证**：
1. **四向一致性核对**：同步核对 **总设（Master）↔ 各子模块详设（Sub-LLDs）↔ 冻结 IR/契约源码 ↔ PV/CA 验证模型**，拦截硬件参数笔误（如容量上限错标）、职责边界漂移（如 `3.1` 与 `3.2b` 契约口径冲突）及代价模型多轨漂移；
2. **协议边界、安全沙箱与死锁猎杀**：专查跨团队交界盲区、5 管道同步死锁、Event 溢出、4KB/48-bit 越界、非特权写 `G0`、多核 `BARRIER` 联锁退场与三轴版本兼容；
3. **同口径量化与 5 维 PPA 严谨度**：核查是否存在折叠态混充完整 4T 配置、缺功耗拆解或 `CA vs. RTL` 超出校准门槛（10%/5%）；
4. **强制构造跨模块边界反例与契约可扩展性原型压测**：每次审计必须构造并验证至少 2 个跨模块边界反例；**凡新增或升级跨模块契约接口（如 `3.1 ↔ 3.2`），必检验至少 1 个面向未来复杂形态的零侵入原型压测**（如 4D Conv2D+Halo、2-Pass Online 归约、多消费者分叉共享 L1 或多 Tile 条带级联），实证“不改调度器/链接器核心代码即可接入复杂算子”，并核验文档 `TC` 用例总表与实际测试函数一致。

> **三阶段焦点**：**Design Freeze（G0/G1）**重第一层文档质量 + 第二层四向一致与边界反例；**Iter Exit（G2/G2.5）**重第一层 Doc↔Code 匹配/反虚假门禁 + 第二层 PPA 与跨边界回归；**Tapeout & Bring-up（G3/G4）**全项加码安全沙箱、GLS/LEC/MMMC STA 与长稳烤机。

---

## 三、工作方式与完结校验（Workflow & Done Gate）

1. **QA 交付**：提交测试源码（**每个非空测试/模型文件前 30 行同样必须标注 `Design-Doc / Sections`**，指向归属 `verif/docs/4.x_*.md` 测试设计章节与被测契约）+ 量化计分卡（覆盖率/ISA 命中/故障双端/边界单测）+ 同步更新归属 `verif/docs/4.x_*.md`，通过 `scripts/check_workflow.py --seat <4.x> --base main`。
2. **红队与架构审计交付**：按源码/测试文件头部 `Design-Doc / Sections` 标签逐行直读改动文件并与所引章节 1-to-1 核对；凡涉及代码、测试或台账变更**必须亲自实跑 `python3 scripts/run_all_tests.py`** 与 `scripts/check_workflow.py --all-llds --check-headers` 并核验 `build/regression_summary.txt` 与 `docs/project_plan.md` 逐数一致，输出按 `P0 / P1 / P2` 分级的结构化审计报告，不修改任何文件。
