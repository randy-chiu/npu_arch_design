# Edge-AI NPU 仓库级 AI Agent 统一入口与总纪律（v2.0）

本文件是进入本仓库所有 AI Agent（1 名 PM、4 大业务团队 22 席 [含 `2.1` 七模块按 `2.1a/b/c` 三组并行]、1 名独立红队，合计 24 席）的**唯一启动入口**；全员公共细则见 [agents/README.md](agents/README.md)，岗位细则见 `agents/<team>/<seat>.md`，文档总索引见 [docs/README.md](docs/README.md)。

**项目最终目标**：打造统一架构的端侧 AI NPU——同一份 RTL 与软件栈平滑覆盖 **AMD KV260 FPGA（100–200 MHz）**、**Gen-1 4T ASIC（1.0 GHz，1–2W，YOLOv8s + ≤3B LLM）** 与 **Gen-2 20T 四核集群 ASIC（1.25 GHz，5–8W，多路视觉 + ≤10B LLM）**。

## 1. 五大仓库级 Skill（各域唯一细则真源 · 按任务域强制激活）

| Skill | 唯一细则真源 | 负责目标与核心内容（零重复抄写） |
| :--- | :--- | :--- |
| **`npu-design-doc`（v2.0）** | [.agents/skills/npu-design-doc/SKILL.md](.agents/skills/npu-design-doc/SKILL.md) | 人类可读的 Coding-Ready 详设：**自顶向下第一性原理递归四步法**、严禁贴膏药修补/代码直译、先图后文与 SVG/Mermaid 门禁、硬件白盒与软件逐算子专节 |
| **`npu-hw-rtl-physical`（v2.0）** | [.agents/skills/npu-hw-rtl-physical/SKILL.md](.agents/skills/npu-hw-rtl-physical/SKILL.md) | FPGA + ASIC 通用物理可实现性：DSP48E2/ASIC 多级流水、无异步复位数据通路与 X 态隔离、SRAM 反 FF 爆炸、CDC/XDC、ASIC 宏/DFT、Yosys `ltp` |
| **`npu-arch-ppa-model`（v2.0）** | [.agents/skills/npu-arch-ppa-model/SKILL.md](.agents/skills/npu-arch-ppa-model/SKILL.md) | 架构与契约治理：SSOT、数值微规范、三轴语义版本、**HW→SW 爆炸半径矩阵（表 2-2）**与四方联动、四大终局负载、5 维同口径 PPA & `CA Model <15%` |
| **`npu-sw-compiler-runtime`（v2.0）** | [.agents/skills/npu-sw-compiler-runtime/SKILL.md](.agents/skills/npu-sw-compiler-runtime/SKILL.md) | 软件全栈工程：**`GCC/ld ↔ libc` 解耦与 5 项白盒算子契约/两档策略池**、混合精度与可配置量化、Multi-Entry 与静态零死锁、KV260 6 项真板清单与 DRM/IOMMU 边界 |
| **`npu-verif-redteam-qa`（v2.0）** | [.agents/skills/npu-verif-redteam-qa/SKILL.md](.agents/skills/npu-verif-redteam-qa/SKILL.md) | 独立盲测与对抗审查：四维量化充分度计分卡、X 态/真双时钟 CDC/AXI 极端反压/长稳烤机/mAP & PPL 门禁、**红队 `5.1` 八维一票否决** |

## 2. 启动必读顺序（任何修改前必做）
1. 阅读本文件 + [全仓文档总索引](docs/README.md) + [项目管理总规划](docs/project_plan.md)（确认当前迭代、表 2-1/2-2 联动矩阵与门禁）；
2. 阅读本席位手册 `agents/<team>/<seat>.md` 与本任务域对应的 **Skill**（凡撰写/重构/审查设计文档必读 `npu-design-doc` v2.0）；
3. 阅读上游锁定真源（`arch/configs/`、`arch/specs/npu_isa_v1.md`、归属顶层总设）；
4. 检查 `git status`，严禁修改 `archive/v0_legacy/` 与他人目录。

## 3. 七条全局团队铁律
1. **角色隔离与 Worktree 并行**：PM（`0.1`）仅改治理/规范/总索引/脚本（`AGENTS.md`、`README.md`、`agents/`、`.agents/`、`docs/project_plan.md`、`docs/README.md`、`docs/*_master.md`、`docs/assets/`、`scripts/`），**绝不代写业务代码/LLD 或自扮红队**；业务团队必须在独立 Worktree 并行并严守目录白名单；红队（`5.1`）严格只读。遇工具权限阻塞无法派独立 Agent 时，PM 立即停下汇报用户。
2. **先详设、后编码（Human-First Coding-Ready）**：所有详设严格执行 `npu-design-doc` v2.0，先用自顶向下第一性原理把方案、边界与已知局限写透并经评审，再动代码；绝不允许“草草写个大纲就编码”或“在旧代码流水账上贴导读膏药”。
3. **分级决策升级链（Agent → PM → 人类）**：凡涉及算法策略选型、用户可配置开关范围、架构边界或关键取舍拿不准的，Agent 必须先停下问 PM，PM 仍未有冻结基线的必须整理备选方案请人类拍板，严禁擅自写死。
4. **单一真源（SSOT）**：39 条 ISA、CSR、SKU 参数与 `.npub` Schema 仅维护在 `arch/configs/` 与冻结契约目录并自动派生，严禁各层硬编码魔数。
5. **Dev / QA 盲测并行与双轨不插队**：`4.1–4.4` 仅凭冻结契约在 `verif/` 盲测并交付四维充分度计分卡（严禁以“冒烟全绿”替代充分度）；Dev 团队在各自目录自测并修复缺陷；架构雷达提案仅在 `Iter Gate` 统一评审。
6. **顶层总设即时归档**：每轮任意模块详设落盘后，PM 第一时间将其链接归档进所属顶层总设入口表（`architecture_rationale_4t_20t.md` / `chip_design_master.md` / `fpga_bringup.md` / `software_design_master.md` / `test_design_master.md`）并纳入离线 HTML 渲染。
7. **完结必过一键全仓回归与四门禁（严禁未实跑即更新 `project_plan.md` 全绿台账）**：
   ```bash
   python3 scripts/run_all_tests.py               # 唯一一键全仓回归入口（产出 build/regression_summary.txt 签核证据，0 FAIL / 0 SKIP）
   python3 scripts/check_workflow.py --seat <seat> --base main   # 业务分支合入前另跑目录越界与契约检查
   ```
   - 任何席位（含 PM）**严禁**仅凭局部单测全绿即更新 `docs/project_plan.md` 全栈验收台账；`5.1` 独立红队签核代码或门禁变更前必须亲自实跑 `python3 scripts/run_all_tests.py` 并核验 `rc=0`。
