# `arch/configs/` — 硬件单一真源（SSOT）冻结配置目录

本目录存放全项目唯一的机器可读硬件配置真源（**`Iter-0` G1 闸门已冻结**）。严禁手工修改由脚本派生的三语言头文件，任何 `G1.5 ECO` 变更均须更新本目录 JSONC 后重新执行生成器。

## 1. 冻结真源与 SHA-256 哈希清单

| 真源文件 | 唯一 Owner | 覆盖范围 | 冻结 SHA-256 |
| :--- | :---: | :--- | :--- |
| `arch/configs/npu_isa_v1.jsonc` | `1.2` | 39 条 64-bit 指令、32 槽+预留 6-bit CSR、Global CSU MMIO `0x0000..0x0198`、全量枚举与 16-bit 统一片上地址空间 | `8c353a80f6c30c89ff53974710ad3943b8170d0e67466220f875bdd66bc85220` |
| `arch/configs/npu_sku_params.jsonc` | `1.2` | Gen-1 4T 默认基线（`16×8×16`, `L1 256 KB`, `Vector 16-lane`, `IBUF_A 4 KB / IBUF_B 2 KB` [ECO-21C-04，暂留 `ibuf_each_kb` 兼容别名], `ACC 2×16 KB`, `LUT 4 KB`, 主 SRAM `303 KB`）、Gen-2 20T（`IBUF_A/B` 各 `4 KB`）与 KV260（`PHYS_K0=2/4`） | `f03e9f1ecfda47068136b49224c296115ead5f634e0a0549a93bf521da4287e1`（原 G1 哈希 `8fd5f61f0c09539e087eaef2b5a76bbe43269e55a6fd6b9f98c66e6dee18a0ad`） |

## 2. 一键生成与漂移检查命令

```bash
# 重新生成全部 6 份三语言派生头文件（.svh / .h / .py）
python3 scripts/gen_ssot_headers.py

# CI / 本地漂移校验（任意派生文件与 JSONC 不一致即返回非零退出码）
python3 scripts/gen_ssot_headers.py --check
```

## 3. 自动生成的 6 份派生头文件清单

- **SystemVerilog（给芯片 RTL `2.1/2.2/2.3`）**：`rtl/include/npu_isa_v1.svh`、`rtl/include/npu_sku_params.svh`
- **C/C++（给 Host Runtime `3.3` & HW DV `4.1`）**：`sw/runtime/include/npu_isa_v1.h`、`sw/runtime/include/npu_sku_params.h`
- **Python（给编译器 `3.2`、算子库 `3.1`、`PV/CA Model`）**：`sw/compiler/ir/npu_isa_v1.py`、`sw/compiler/ir/npu_sku_params.py`
