---
name: npu-design-doc
description: >-
  Authoring and reviewing industrial-grade hardware/software design documents (HLD, LLD, MAS)
  in the Edge-AI NPU repository. Activate this skill whenever creating, refactoring, or auditing
  any Markdown design document under docs/, rtl/docs/, fpga/, sw/*/docs/, or verif/.
---

# Edge-AI NPU 工业级设计文档写作与审查规范（v1.4）

本 Skill 沉淀自项目多轮人类架构师走查复盘，是全仓撰写与审查 `HLD / LLD / MAS` 设计文档的强制执行标准，并与 `scripts/render_docs_html.py` 及 `scripts/check_workflow.py` 自动化静态门禁严格绑定。

---

## 一、 十条核心完备性与表达铁律

### 1. 图表强制编号与标准位置规范（Figure & Table Numbering）
- **所有插图（含全部 `mermaid` 图与 `.svg` 图）必须在图正下方紧跟居中图注**：
  - 标准 Markdown 写法（紧跟在 ```` ``` ```` 闭合行之后，中间最多空 1 行）：
    ```markdown
    ```mermaid
    flowchart LR
        A["输入 .onnx"] --> B["3.2a 前端量化"] --> C["GraphIR"]
    ```

    **图 3-1：前端与量化单向转换流程**
    ```
  - `scripts/render_docs_html.py` 会自动将其封装为 `<figure class="mermaid-fig">...<figcaption class="fig-caption">图 3-1：...</figcaption></figure>` 居中显示；**漏写 `图 X-Y：...` 图注将直接触发 `scripts/check_workflow.py` 门禁报错**。
- **所有表格必须在表正上方紧邻表号与表名**：
  - 标准写法：`**表 3-1：<表名>**`（编号按 `章号-表序号` 递增，严禁无标题裸表）。

### 2. 流程图“框内极简主干 + 图后文字拆解”铁律（Crisp Flowchart Rule）
- **根因警示**：严禁把原本属于正文的段落、多条编号步骤或参数解释硬塞进流程图方框内（曾导致单框上百字、主次彻底淹没）。
- **框内三限硬门禁（由 `scripts/check_workflow.py` 自动扫描拦截）**：
  1. **行数上限**：单个流程图节点框内**最多 2 行文字**（最多包含 `1` 个 `\n` 或 `<br/>`：第 1 行写**阶段/模块名称**，第 2 行写**核心输入产出或关键动作短语**）；`subgraph` 标题限制单行；
  2. **字数上限**：单个节点框总字符数 **$\le 48$ 字符**（单行建议 $\le 24$ 字符）；
  3. **内容禁令**：框内严禁出现 `1. ... 2. ... 3. ...` 多步清单、长括号解释句或完整代码表达式。
- **图后结构化叙述**：所有解释性内容（为什么这样流转、各步具体做了什么变换、字节数与公式细节）必须放在 **`**图 X-Y：...**` 图注正下方**，以与图中节点名称一一对应的要点列表展开（**“图看拓扑骨架，文看机理血肉”**）。

### 3. 第一性原理数学前置 + “编译期静态已知 vs. 运行期动态未知”严格辨析
- **禁止跳步抛术语**：讲解任何量化、重标定、分形地址或仲裁算法前，**必须先写出最基础的数学定义式与物理直觉**。
  - 例如讲“残差等价类零点锁定”前，必须先给出仿射量化/反量化公式 $q = \text{clip}(\text{round}(r/s)+z)$ 与 $\hat{r} = s(q-z)$、矩阵乘定点复合乘子 $M = \frac{s_X s_W}{s_Y} \approx \frac{\text{scale\_u16}}{2^{\text{shift}}}$，再推导为何两个整数在硬件中直接相加 `a_q + X_q` 要求二者刻度尺完全一致（$s_A = s_X = s_Y$）且零点偏移为 $0$（$z_X = z_Y = 0$，否则单位不等且零点被重复相加）。
- **严格区分编译期已知常量、离线校准统计先验与运行期随机未知输入**：
  - 必须向读者讲明：**离线编译器绝不可能预测实际推理时的随机输入值**！
  - 涉及数值范围/动态分布时，必须显式区分三类量：① **编译期精确已知的静态常量**（如 `.onnx` 固化的权重 $W$、偏置 $B$）；② **编译期基于代表性校准集（`calib.json` 32～128 批业务样本）统计估计并固化的先验标尺**（静态 PTQ 的激活 $s_X, s_H, s_Y$）；③ **运行期每次推理变化的真实动态输入**——并交代当运行期输入超出校准统计范围时的**硬件饱和钳位兜底机制**（如 `[-128, +127]` Saturation Clip 防溢出翻转）或动态在线量化方案。

### 4. 性能/周期数字零黑盒溯源 + 片上数据驻留复用审计 + 搜索空间全透明
- **严禁天降魔数拍数**：端到端走查或方案对比中出现的**每一个周期数/带宽数**（如 `TMA_LD = 80 拍`、`MXU = 30 拍`、`PPU = 21 拍`、`TMA_ST = 24 拍`），都必须：
  1. 指明其引用的 **`arch/configs/npu_sku_params.jsonc` 具体硬件参数**（如 `GEN1_4T` 的 `axi_data_bits = 256` $\implies B_{\text{axi}} = 32\text{ B/cyc}$、`freq_mhz = 1000` $\implies$ 单口峰值 `32 GB/s`、`phys_k0 = 8`）；
  2. 写出闭式周期公式并把当前张量字节数与启动延迟（如 `+16` 拍 AXI 突发握手延迟）**逐项代入算出来龙去脉**。
- **强制审计分块循环中的片上数据驻留复用（Stationary Reuse）**：
  - 分析多块切分（如固定行条带沿 `N` 维切 4 块且 `k_chunks = 1`）的访存代价时，必须核查**不随内层循环变化的输入块（如左矩阵 `A[M_t, K]`）是否已常驻 L1 免除重复 DDR 搬运**，严禁不加思考地把包含 `A+B` 的首块搬运耗时直接乘以块数 `4 × T_tile`（且编译器实现与代价模型必须同步兑现该片上复用）。
- **搜索/遍历与剪枝逻辑全透明**：凡涉及 `tiler` / `cost_model` / `allocator` 择优，必须写清**候选空间如何生成、经过哪几道硬件硬约束剪枝、代价函数如何打分、平局如何确定性裁决**。

### 5. 外部客户/使用者视角专章先行（Customer-First Guide）
- 凡消费者包含外部客户或下游集成工程师的 6 大模块（`3.2` 编译器 `npuc`、`3.3` 板端 C Runtime SDK、`3.1` 自定义算子微核 SDK、`2.3` KV260 上板套件、`2.2` SoC 顶层硬件 IP、`1.4` `ca_model.cli` 性能剖析器），**必须在首章（或第二章）提供独立的客户使用/集成手册**（真实命令/API/端口参数、输入文件格式、真实输出解读与排障速查表，0 虚构开关）。

### 6. 核心子问题同章就地完整闭环（Locally Closed-Loop Subproblems）
- 每个核心子问题专章必须在**同一章内**依次闭环：**① 子问题物理痛点与精确 I/O → ② 业界主流友商流派对比表 → ③ 我方选型量化理由（Why） → ④ 我方完整工程做法（公式/算法/状态机/不变量 + 小算例）**。严禁把“友商对比”和“我方具体做法”拆在前后不同章节。

### 7. 核心数据结构具象化（Concrete Memory Instances）
- 端到端串联示例中，每经过一个子模块，不仅要画简明拓扑图，还必须给出该模块产出的**真实内存对象实例表**（如 `GraphIR`、`ScheduleIR`、`TileSpec`、64-bit `MachineInsn` 在该示例下的真实字段取值）。

### 8. 软硬衔接零跳步与全仓统一 `(M, K, N)` 维度记法
- 全仓矩阵乘维度顺序强制统一为 **`(M, K, N)`**（$A[M, K] \times B[K, N] = C[M, N]$，对齐硬件 `M0×K0×N0 = 16×8×16`），严禁混写 `(M, N, K)`；必须讲清软件 L1 宏块 `(M_t, K_t, N_t)` 与硬件 `16×8×16` 微块的两级衔接，以及串行指令进入非阻塞前端 5 管道 FIFO 后的异步并发时间轴。

### 9. 严禁代码倾倒与严禁说教语态（Anti-Code-Dump & Professional Tone）
- 单块代码/伪代码 **$\le 20$ 行**（硬门禁 $\le 25$ 行），整篇源码块占比 **`< 8%`**（硬门禁 $\le 15\%$），**0 处** `#ifndef / #include / from __future__` 样板倾倒。
- 默认读者无该子域前置背景把原理讲透，但**正式文档中严禁出现 `"初学者" / "零基础" / "小白" / "必背"` 等说教字眼**。

### 10. 离线 HTML 所见即所得三门禁必过
- 每次修改设计文档后，必须依次运行并通过：
  ```bash
  /opt/homebrew/bin/python3 scripts/audit_svgs.py
  /opt/homebrew/bin/python3 scripts/render_docs_html.py
  /opt/homebrew/bin/python3 scripts/check_workflow.py
  ```
  确认 0 未解析表格、0 Mermaid 标签污染、0 缺失图注、0 臃肿流程图方框、0 断链。
