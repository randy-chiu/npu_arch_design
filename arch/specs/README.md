# `arch/specs/` — 架构规范文档目录

本目录存放当前 Edge-AI NPU 项目的正式架构规范（早期 v0 历史文档已全部归档至 `archive/v0_legacy/`）：

| 规范文件 | 状态 | 责任席位 | 说明 |
| :--- | :---: | :---: | :--- |
| [npu_isa_v1.md](npu_isa_v1.md) | **G1 冻结** | `1.2` | 64-bit 39 条正交原语 `ISA v1.0` 完整规范、四层寄存器、6-bit 分组 CSR 与汇编图解 |
| `numerical_v1.md` | 预留（Iter-1 补齐） | `1.1 / 1.2` | W4A8 解包、舍入/饱和与 SFU LUT 精度容差规范 |
| `cluster_spec.md` | 预留（Gen-2 20T） | `1.2` | 4 核 `Shared L2` 与硬件 `BARRIER` 集群协议 |
