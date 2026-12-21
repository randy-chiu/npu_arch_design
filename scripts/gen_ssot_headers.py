#!/usr/bin/env python3
"""Generate and verify SystemVerilog (.svh), C/C++ (.h), and Python (.py) headers
from the Single Source of Truth JSONC configs under arch/configs/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import Any, Dict

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ISA_JSONC = REPO_ROOT / "arch/configs/npu_isa_v1.jsonc"
SKU_JSONC = REPO_ROOT / "arch/configs/npu_sku_params.jsonc"


def strip_jsonc(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    lines = [re.sub(r"//.*$", "", ln) for ln in text.splitlines()]
    return "\n".join(lines)


def load_jsonc(path: pathlib.Path) -> Dict[str, Any]:
    return json.loads(strip_jsonc(path.read_text(encoding="utf-8")))


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gen_isa_svh(isa: Dict[str, Any], digest: str) -> str:
    v = isa["isa_version"]
    out = [
        "// AUTO-GENERATED FILE — DO NOT EDIT MANUALLY.",
        f"// Source: arch/configs/npu_isa_v1.jsonc (sha256: {digest[:16]})",
        "// Design-Doc: arch/specs/npu_isa_v1.md",
        "// Sections: §2.2, §2.3, §3.1, §3.2, §3.3, §3.4, §4",
        "// Contracts: arch/configs/npu_isa_v1.jsonc",
        "`ifndef NPU_ISA_V1_SVH",
        "`define NPU_ISA_V1_SVH",
        "",
        f"localparam int unsigned NPU_ISA_FAMILY   = {v['family']};",
        f"localparam int unsigned NPU_ISA_MAJOR    = {v['major']};",
        f"localparam int unsigned NPU_ISA_MINOR    = {v['minor']};",
        f"localparam int unsigned NPU_ISA_INSN_W   = {v['insn_bits']};",
        f"localparam int unsigned NPU_ISA_NUM_OPS  = {len(isa['instructions'])};",
        "",
        "// Instruction Classes (CLASS[63:60])",
    ]
    for name, val in isa["classes"].items():
        out.append(f"localparam logic [3:0] NPU_CLASS_{name:<12} = 4'h{val:X};")
    out += ["", "// Pipe IDs (pipe_id[2:0])"]
    for name, val in isa["pipes"].items():
        out.append(f"localparam logic [2:0] NPU_PIPE_{name:<10} = 3'd{val};")
    out += ["", "// Data Types (dtype[3:0])"]
    for name, val in isa["dtypes"].items():
        out.append(f"localparam logic [3:0] NPU_DTYPE_{name:<10} = 4'h{val:X};")
    out += ["", "// On-Chip Unified 16-bit Address Map"]
    for name, val in isa["onchip_addr_map"].items():
        out.append(f"localparam logic [15:0] NPU_ADDR_{name:<20} = 16'h{val:04X};")
    out += ["", "// Global CSU MMIO Offsets"]
    for name, val in isa["csu_mmio"].items():
        out.append(f"localparam logic [15:0] {name:<28} = 16'h{val:04X};")
    out += ["", "// 6-bit Grouped CSR IDs"]
    for csr in isa["csrs"]:
        out.append(f"localparam logic [5:0] {csr['name']:<24} = 6'h{csr['id']:02X};")
    for alias, cid in isa["csr_aliases"].items():
        out.append(f"localparam logic [5:0] {alias:<24} = 6'h{cid:02X};")
    out += ["", "// 39 Instruction Opcodes (OPCODE[59:54])"]
    for insn in isa["instructions"]:
        out.append(
            f"localparam logic [5:0] NPU_OP_{insn['mnemonic']:<18} = 6'h{insn['opcode']:02X}; "
            f"// class=4'h{insn['class_id']:X} phase={insn['phase']}"
        )
    out += ["", "`endif // NPU_ISA_V1_SVH", ""]
    return "\n".join(out)


def gen_sku_svh(sku: Dict[str, Any], digest: str) -> str:
    c = sku["common"]
    g1 = sku["skus"]["GEN1_4T"]
    out = [
        "// AUTO-GENERATED FILE — DO NOT EDIT MANUALLY.",
        f"// Source: arch/configs/npu_sku_params.jsonc (sha256: {digest[:16]})",
        "// Design-Doc: docs/chip_parameterized_spec.md",
        "// Sections: §2.1, §2.2, §2.3, §2.4, §3",
        "// Contracts: arch/configs/npu_sku_params.jsonc",
        "`ifndef NPU_SKU_PARAMS_SVH",
        "`define NPU_SKU_PARAMS_SVH",
        "",
        "// Common Architecture Invariants",
    ]
    for k, v in c.items():
        out.append(f"localparam int unsigned NPU_{k:<20} = {v};")
    out += ["", "// Gen-1 4T Default Locked Baseline"]
    for k, v in g1.items():
        out.append(f"localparam int unsigned NPU_GEN1_{k.upper():<18} = {v};")
    out += ["", "`endif // NPU_SKU_PARAMS_SVH", ""]
    return "\n".join(out)


def gen_isa_h(isa: Dict[str, Any], digest: str) -> str:
    v = isa["isa_version"]
    out = [
        "/* AUTO-GENERATED FILE — DO NOT EDIT MANUALLY. */",
        f"/* Source: arch/configs/npu_isa_v1.jsonc (sha256: {digest[:16]}) */",
        "/* Design-Doc: arch/specs/npu_isa_v1.md */",
        "/* Sections: §2.2, §2.3, §3.1, §3.2, §3.3, §3.4, §4 */",
        "/* Contracts: arch/configs/npu_isa_v1.jsonc */",
        "#ifndef NPU_ISA_V1_H",
        "#define NPU_ISA_V1_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define NPU_ISA_FAMILY    {v['family']}u",
        f"#define NPU_ISA_MAJOR     {v['major']}u",
        f"#define NPU_ISA_MINOR     {v['minor']}u",
        f"#define NPU_ISA_INSN_BITS {v['insn_bits']}u",
        f"#define NPU_ISA_NUM_OPS   {len(isa['instructions'])}u",
        "",
        "/* Instruction Classes */",
    ]
    for name, val in isa["classes"].items():
        out.append(f"#define NPU_CLASS_{name:<12} 0x{val:X}u")
    out += ["", "/* Pipe IDs */"]
    for name, val in isa["pipes"].items():
        out.append(f"#define NPU_PIPE_{name:<10} {val}u")
    out += ["", "/* Data Types */"]
    for name, val in isa["dtypes"].items():
        out.append(f"#define NPU_DTYPE_{name:<10} 0x{val:X}u")
    out += ["", "/* Unified 16-bit On-Chip Address Map */"]
    for name, val in isa["onchip_addr_map"].items():
        out.append(f"#define NPU_ADDR_{name:<20} 0x{val:04X}u")
    out += ["", "/* Global CSU MMIO Offsets */"]
    for name, val in isa["csu_mmio"].items():
        out.append(f"#define {name:<28} 0x{val:04X}u")
    out += ["", "/* CSU IRQ Bits */"]
    for name, val in isa["csu_irq_bits"].items():
        out.append(f"#define NPU_IRQ_BIT_{name:<16} (1u << {val}u)")
    out += ["", "/* CSU CAP Bits */"]
    for name, val in isa["csu_cap_bits"].items():
        out.append(f"#define NPU_CAP_BIT_{name:<16} (1ULL << {val}u)")
    out += ["", "/* 6-bit Grouped CSR IDs */"]
    for csr in isa["csrs"]:
        out.append(f"#define {csr['name']:<24} 0x{csr['id']:02X}u")
    for alias, cid in isa["csr_aliases"].items():
        out.append(f"#define {alias:<24} 0x{cid:02X}u")
    out += ["", "/* 39 Instruction Opcodes */"]
    for insn in isa["instructions"]:
        out.append(f"#define NPU_OP_{insn['mnemonic']:<18} 0x{insn['opcode']:02X}u")
    out += ["", "#endif /* NPU_ISA_V1_H */", ""]
    return "\n".join(out)


def gen_sku_h(sku: Dict[str, Any], digest: str) -> str:
    c = sku["common"]
    g1 = sku["skus"]["GEN1_4T"]
    out = [
        "/* AUTO-GENERATED FILE — DO NOT EDIT MANUALLY. */",
        f"/* Source: arch/configs/npu_sku_params.jsonc (sha256: {digest[:16]}) */",
        "/* Design-Doc: docs/chip_parameterized_spec.md */",
        "/* Sections: §2.1, §2.2, §2.3, §2.4, §3 */",
        "/* Contracts: arch/configs/npu_sku_params.jsonc */",
        "#ifndef NPU_SKU_PARAMS_H",
        "#define NPU_SKU_PARAMS_H",
        "",
    ]
    for k, v in c.items():
        out.append(f"#define NPU_{k:<20} {v}u")
    out.append("")
    for k, v in g1.items():
        out.append(f"#define NPU_GEN1_{k.upper():<18} {v}u")
    out += ["", "#endif /* NPU_SKU_PARAMS_H */", ""]
    return "\n".join(out)


def gen_isa_py(isa: Dict[str, Any], digest: str) -> str:
    out = [
        '"""AUTO-GENERATED FILE — DO NOT EDIT MANUALLY.',
        f"Source: arch/configs/npu_isa_v1.jsonc (sha256: {digest[:16]})",
        "Design-Doc: arch/specs/npu_isa_v1.md",
        "Sections: §2.2, §2.3, §3.1, §3.2, §3.3, §3.4, §4",
        "Contracts: arch/configs/npu_isa_v1.jsonc",
        '"""',
        "from enum import IntEnum",
        "from typing import Dict, Tuple",
        "",
        f"ISA_VERSION = {isa['isa_version']!r}",
        f"ISA_SHA256 = {digest!r}",
        "",
        "class InsnClass(IntEnum):",
    ]
    for name, val in isa["classes"].items():
        out.append(f"    {name} = 0x{val:X}")
    out += ["", "class PipeId(IntEnum):"]
    for name, val in isa["pipes"].items():
        out.append(f"    {name} = {val}")
    out += ["", "class DType(IntEnum):"]
    for name, val in isa["dtypes"].items():
        out.append(f"    {name} = 0x{val:X}")
    out += ["", "class CsrId(IntEnum):"]
    for csr in isa["csrs"]:
        out.append(f"    {csr['name']} = 0x{csr['id']:02X}")
    for alias, cid in isa["csr_aliases"].items():
        out.append(f"    {alias} = 0x{cid:02X}")
    out += ["", "class CsuMmio(IntEnum):"]
    for name, val in isa["csu_mmio"].items():
        out.append(f"    {name} = 0x{val:04X}")
    out += [
        "",
        f"ONCHIP_ADDR_MAP: Dict[str, int] = {isa['onchip_addr_map']!r}",
        f"CSU_IRQ_BITS: Dict[str, int] = {isa['csu_irq_bits']!r}",
        f"CSU_CAP_BITS: Dict[str, int] = {isa['csu_cap_bits']!r}",
        f"ENUMS: Dict[str, Dict[str, int]] = {isa['enums']!r}",
        "",
        "# mnemonic -> (class_id, opcode, phase, pipe)",
        "INSTRUCTIONS: Dict[str, Tuple[int, int, str, str]] = {",
    ]
    for insn in isa["instructions"]:
        out.append(
            f"    {insn['mnemonic']!r}: ({insn['class_id']}, 0x{insn['opcode']:02X}, "
            f"{insn['phase']!r}, {insn['pipe']!r}),"
        )
    out += ["}", ""]
    return "\n".join(out)


def gen_sku_py(sku: Dict[str, Any], digest: str) -> str:
    out = [
        '"""AUTO-GENERATED FILE — DO NOT EDIT MANUALLY.',
        f"Source: arch/configs/npu_sku_params.jsonc (sha256: {digest[:16]})",
        "Design-Doc: docs/chip_parameterized_spec.md",
        "Sections: §2.1, §2.2, §2.3, §2.4, §3",
        "Contracts: arch/configs/npu_sku_params.jsonc",
        '"""',
        f"SKU_SHA256 = {digest!r}",
        f"DEFAULT_SKU = {sku['default_sku']!r}",
        f"COMMON_PARAMS = {sku['common']!r}",
        f"SKUS = {sku['skus']!r}",
        "",
    ]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate or verify SSOT headers.")
    ap.add_argument("--check", action="store_true", help="Verify files match generated output.")
    args = ap.parse_args()

    isa = load_jsonc(ISA_JSONC)
    sku = load_jsonc(SKU_JSONC)
    isa_sha = sha256_file(ISA_JSONC)
    sku_sha = sha256_file(SKU_JSONC)

    assert len(isa["instructions"]) == 39, f"Expected 39 instructions, got {len(isa['instructions'])}"

    targets = {
        REPO_ROOT / "rtl/include/npu_isa_v1.svh": gen_isa_svh(isa, isa_sha),
        REPO_ROOT / "rtl/include/npu_sku_params.svh": gen_sku_svh(sku, sku_sha),
        REPO_ROOT / "sw/runtime/include/npu_isa_v1.h": gen_isa_h(isa, isa_sha),
        REPO_ROOT / "sw/runtime/include/npu_sku_params.h": gen_sku_h(sku, sku_sha),
        REPO_ROOT / "sw/compiler/ir/npu_isa_v1.py": gen_isa_py(isa, isa_sha),
        REPO_ROOT / "sw/compiler/ir/npu_sku_params.py": gen_sku_py(sku, sku_sha),
    }

    mismatches = []
    for path, content in targets.items():
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                mismatches.append(str(path.relative_to(REPO_ROOT)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")

    if args.check:
        if mismatches:
            print("FAIL SSOT drift detected:", ", ".join(mismatches), file=sys.stderr)
            return 1
        print(f"PASS SSOT check: 6 headers match (ISA={isa_sha[:12]}, SKU={sku_sha[:12]})")
        return 0

    print(f"Generated 6 SSOT headers (ISA={isa_sha[:16]}, SKU={sku_sha[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
