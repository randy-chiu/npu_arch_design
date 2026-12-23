---
name: npu-verif-redteam-qa
description: >-
  Full-lifecycle independent blind verification (HW DV, Kernel QA, Compiler QA, Sys/E2E QA),
  single-command kernel evaluation harness, Zero-Code Day-1 Blind-Read doc audit, and two-tier
  independent adversarial review rules for the Edge-AI NPU repository. Activate whenever
  writing/running tests under verif/ or conducting independent 5.1 Red-Team / cross-boundary
  architecture audits.
---

# Edge-AI NPU 独立盲测验证与两层独立审查规范（v3.5）

## 一、工作目标与适用范围（Goal & Scope）

- **适用席位与目录**：`4.1` 芯片 DV、`4.2` 算子 QA、`4.3` 编译器 QA、`4.4` 系统/E2E QA（`verif/`、`scripts/eval_kernel.py`）；`5.1` 独立红队与全局架构审计（全仓严格只读）。
- **最终目标**：以与业务代码零同源共享的独立验证体系（**纯 C++17 Verilator Harness `npu_sim_bridge.cpp` + 内联 8 规则 `Axi4ProtocolChecker` + Python 标准库 `unittest` 编排**，不引入高 VPI 开销的第三方协程框架）及带**“零源码盲读冷启动测试 + 规则健康度元审计”**的两层独立审查机制，护航 **KV260 实板烤机、ASIC 流片签核、YOLOv8s 真实 mAP、Qwen2.5-3B/10B 长上下文商用闭环**，并为自动化算子生成提供确定性、秒级反馈的评测闭环。

---

## 二、核心验证与审查铁律（What & How）

### 1. 盲测隔离、四维量化充分度计分卡与单命令自动评测 Harness
- **严防同源共错**：`4.1` 仅凭 `ISA v1.0` 与冻结 MAS 独立实现 `PV Model` 与激励（禁抄 `rtl/`）；`4.2` 强制独立 `FP64 / Fraction` 三方校验；`4.4` L3 必须走真磁盘 `.onnx → npuc CLI → .npub → libnpu_runtime (C) → PV == Sim(RTL) [== KV260]`，禁 Python 绕过 C Runtime。
- **四维充分度计分卡（缺一不可放行）**：
  1. **RTL 真实代码覆盖率**：Verilator `--coverage-line --coverage-branch --coverage-toggle` 逐模块出数（`G3-RTL` 红线：Line `≥ 95%` / Toggle `≥ 90%` / FSM `100%`；Waiver 须逐条附不可达证明经 `5.1` 复核）+ 内联 8 规则 `Axi4ProtocolChecker` 断言；
  2. **100% 当轮活性 ISA 与微架构特性 RTL 命中**：四模板 `npu_isg` 覆盖全部活性指令、嵌套循环、`pp_xor` 与真实多管道并发；
  3. **100% 硬件异常实打 RTL**：全部异常源与中途软复位恢复必须双端实测 **PV + RTL**（严禁 PV-Only）；
  4. **全模块隔离 L1 UT**：逐模块覆盖边界与背靠背流水冒险，禁顶层冒烟替代单模块 UT。
- **单命令自动评测 Harness（`scripts/eval_kernel.py`）**：面向人工调优与未来 AI Agent 自动算子寻优，提供确定性、秒级反馈的统一评测入口，一键串联四阶段并输出结构化 JSON：
  1. **3.2c 静态校验**：指令合法性、事件配对守恒与双缓冲静态死锁检测；
  2. **`pv_model` 数值对拍**：定点算子要求 0-ULP 比特精确，浮点/非线性算子按算子级阈值校验最大绝对误差、Cosine 相似度或 KL 散度；
  3. **`ca_model` + `roofline.py` 性能剖析**：输出周期数、各管道利用率、MFU、瓶颈分类与 `% of Roofline`（调用前核验 `ca_model` 已过 RTL 校准门槛）；
  4. **最小复现包与缓存写回**：失败时自动吐出确定性最小复现包（Seed + `.npub` + 复现命令），通过时支持写入 `tactic_cost_cache`。
- **双轨模型全景与双口径透明统计**：
  - `docs/test_design_master.md` 显式呈现 **`PV Model`（向上对拍独立 `FP64 / Fraction` 防同源共错，向下对拍真实 Verilator RTL）** 与 **`CA Model`（独立周期仿真，向下对拍真实 Verilator RTL PMU 校准）** 的双轨全景，并维护全仓测试用例跳转总导航；
  - 测试统计表/图显式区分**“自动化入口套件数”**与**“内部展开的真实仿真/激励次数”**。
- **三级 CI**：PR 快测（分钟级）→ Nightly（小时级万级 Seed + X 态 + 随机 DAG Fuzz）→ Milestone（整网 + KV260 实板）。

### 2. 六大终局非功能检查（区分 `G3-RTL` 开源实测 vs `G3-Tapeout` 流片后端）
1. **无复位 X 态与门级签核**：`G3-RTL` 必跑 Verilator `--x-initial unique --x-assign unique` 多随机种子压测 + 上板前 Vivado Post-Synth `xsim` 四态抽查；`G3-Tapeout`（接入 Foundry PDK 与商业 EDA 后）强制 Zero-Delay + SDF（Min/Max）GLS、100% LEC、UPF 与 DFT/MMMC STA 签核。
2. **真双时钟 CDC + AXI 极端反压 + Gen-2 四核对抗**：必跑 `ASYNC_AXI_CDC=1` 互质双时钟（如 `100:173`）与 `W`-before-`AW`/长停顿/中途 `SLVERR` 排空（内联 8 规则 `Axi4ProtocolChecker` 0 违例）；Gen-2 必测非对称慢核 `BARRIER`、广播单核反压、L2 跨核内存序与单核 Fault 联锁退场。
3. **数值边界与编译器抗崩塌**：校验 `FP16/BF16` 全套特殊值（`±0/Subnormal/±Inf/qNaN/sNaN`）、`W4A8` 极端 Scale/ZP 与 `SFU` 密集采样最大 ULP；`4.3` 必建离群值量化正交回归 + 随机合法 DAG 差分 Fuzzing。
4. **终局真实任务指标**：YOLOv8s 闭环测至 NMS 后真实 mAP（掉点 `< 1%`）；Qwen2.5-3B/10B 测至 PPL 漂移 `< 0.3` + 2K–8K 长上下文跨页哨兵 0 越界。
5. **商用长稳、安全沙箱与跨版本兼容**：多进程并发 + 任务中途 `SIGKILL`（0 死锁/0 泄漏/片上清零）；KV260 `≥12–24h` 烤机 0 Bit-Flip；畸形/写 `G0`/跨 ABI 版本 `.npub` Fuzzing（验 Gen-1 `.npub` 在 Gen-2 前向兼容）。
6. **PMU 自证与性能非退化**：校验硬件 PMU 准确度；关键算子与整网 MFU 恶化 `> 5%` 即 `FAIL`；KV260 实板输出 `Wall-Clock vs NPU PMU vs CA` 三方对账。

### 3. 两层独立审查机制（切断“源码上帝视角” + 允许挑战坏规则 · 命中任一 `P0` 直接 `BLOCK`）
审查主体严格只读，直接引用其余 5 个 Skill 作为真源（零重复抄写），输出带精确文件路径与行号的 `PASS / REVISE / BLOCK` 裁决：

#### 第一层：模块级“零源码盲读 + 文档 ↔ 代码”双步审查（每次模块详设与编码交付必做）
由独立于编码/作者上下文的审查 Agent 严格按**先盲读文档、后对账源码**两步执行（顺序严禁颠倒，彻底根除“因上下文已打开源码而漏检文档缺头文件原型或新旧接口混写”的上帝视角盲区）：
1. **Step 0 · 零源码盲读冷启动测试（Zero-Code Day-1 Blind Read · 严禁先开 `.py/.c/.h/.cpp/.sv` 业务源码！）**：
   - 仅允许读取待审设计文档及其顶部《模块契约速查卡》显式指向的 L1/L2 契约与 `arch/configs/*.jsonc`，以第一天入职开发者身份逐条审验并记录盲读结论：
     - **① 可直接编码性**：不偷看任何业务源码，能否仅凭文档写出完整的接口头文件/冻结类骨架（如 `npu_hal.h` C `typedef struct`/函数原型、IR `@dataclass`、RTL 端口与完备 FSM）、确定性平局破除公式（Tie-breaker）、错误码触发条件及 1 个单元测试？凡需靠猜补齐字段名、返回码或字节偏移处，直接立为 `P0/P1`；
     - **② 第一性原理与单一现行范式**：每个模块是否清晰闭环了“要解决的问题与物理/数学硬约束 → 解决思路与真实权衡 → 单一现行解决方案”？是否存在新旧两代接口精神分裂（如前章讲 Contract v2、后章开发指南仍教旧 v1 开关）、生硬生活小故事比喻、无真实分岔的稻草人友商陪跑表，或把推导砍光只剩干瘪参数表？
     - **③ 高信噪比与防呆完备度**：是否越界重抄了 L1/L2 总论或通用爆炸半径大表？关键反直觉硬件/数值陷阱是否提纯为 `❌/✅` 防呆条而非冗长历史考古？
2. **Step 1 · 打开源码核对 `Doc ↔ Code` 1-to-1 精准匹配与反“合法化已知局限”**：
   - 完成 Step 0 盲读记录后，打开改动源码与测试文件，核验前 35 行 `Design-Doc / Sections / Contracts` 头注释（配合 `check_workflow.py --check-headers`），按所引章节逐条比对数据结构、接口签名、边界约束、`TC-ID` 总表与实现；
   - **严禁仅因“文档把短板写进了 `Known Limitations` 且代码也没实现”即放水判 `PASS`**——凡宣称后续 0 契约变动的接口若因当前简化导致未来必返工，直接判 `P0/P1 BLOCK`；
3. **Step 2 · 反虚假门禁（Anti-Theater）、物理可实现性与实跑回归**：
   - 直读测试与校验脚本源码（严查 PV-Only、空转 `return 0`、无证明 Waiver），硬件模块同步核查 `npu-hw-rtl-physical` v2.2 全项物理红线；
   - 核验 `check_workflow.py --seat`，凡涉及代码/测试/台账变更必亲自实跑 `python3 scripts/run_all_tests.py`（`rc=0`，`0 FAIL / 0 SKIP`）。

#### 第二层：全局跨边界架构审计、跨层零重定义与“规则健康度元审计”（契约修订、样板试毒与里程碑收口必做）
由不隶属任何业务子模块的全局审计 Agent 执行**四向交叉核对**、**跨层级文档零重定义审查**、**强制边界反例验证**与**规则元反思**：
1. **跨层级文档零重定义与语义一致性必审项（Single-Doc-Definition）**：核对 L1 总设、L2 契约、L3 LLD、术语表与 18 份角色手册，严厉拦截跨层复制旧结构体/旧 `.npub` 表/旧周期公式、残留淘汰工具（`cocotb/faxi/PyVSC/pytest`）、冲突版本号、跨文件 `#anchor` 断链或未标量化模式的冲突算例数（如 `66 vs 67` 条指令打架）；
2. **四向一致性核对**：同步核对 **总设（Master）↔ 子模块详设（Sub-LLDs）↔ 冻结 IR/契约源码 ↔ PV/CA 验证模型**；
3. **协议边界、安全沙箱与死锁猎杀**：专查跨团队交界盲区、5 管道同步死锁、Event 溢出、4KB/48-bit 越界、非特权写 `G0`、多核 `BARRIER` 联锁退场与三轴版本兼容；
4. **同口径量化与边界反例压测**：核查完整 4T 配置 PPA 与 `CA vs. RTL` 校准门槛（10%/5%）；每次审计构造并验证至少 2 个跨模块边界反例，涉及跨模块契约升级必核验零侵入复杂形态原型压测与 `TC` 总表对齐；
5. **规则健康度元审计（Audit the Ruler · `[RULE-FRICTION]` 吹哨职责）**：红队不是盲目执行僵化模板的“格式警察”——每轮审计（尤其 Canary Pilot 样板审验）必须独立回答：**“当前 Skill 规则是否存在诱发机械凑数（八股化）或矫枉过正（钟摆过冲）的副作用？”** 发现坏规则必须以 `[RULE-FRICTION]` 向 `0.1 PM` 提案做规则减法或边界修正。

> **三阶段焦点**：**Design Freeze / Doc Pilot（G0/G1/Canary）**重第一层 Step 0 零源码盲读 + 第二层四向一致、边界反例与规则元审计；**Iter Exit（G2-Sim/G2-Board）**重第一层 Doc↔Code 匹配/反虚假门禁 + 第二层 PPA 与跨层级零冲突；**Sign-off（G3-RTL/G3-Tapeout/G4）**分阶加码覆盖率/CDC/实板烤机及流片后端 GLS/LEC/MMMC STA。

---

## 三、工作方式与完结校验（Workflow & Done Gate）

1. **QA 交付**：提交测试源码（**每个非空测试/模型文件前 35 行必须标注 `Design-Doc / Sections`**，指向归属 `verif/docs/4.x_*.md` 章节与被测契约）+ 量化计分卡 + 同步更新归属 `verif/docs/4.x_*.md`（遵循 `npu-design-doc` v3.1），通过 `scripts/check_workflow.py --seat <4.x> --base main`。
2. **红队与架构审计交付**：严格先执行 **Step 0 零源码盲读**，再按文件头 `Design-Doc / Sections` 标签逐行直读改动源码/测试并与所引章节 1-to-1 核对；凡涉及代码、测试或台账变更**必须亲自实跑 `python3 scripts/run_all_tests.py`** 与 `scripts/check_workflow.py --all-llds --check-headers --check-tc-tables` 并核验 `build/regression_summary.txt` 与台账逐数一致，输出按 `P0 / P1 / P2` 分级（附可选 `[RULE-FRICTION]` 规则纠偏建议）的结构化审计报告，不修改任何文件。
