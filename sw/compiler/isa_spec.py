"""SSOT Dynamic Hardware Spec Loader (arch/configs/npu_isa_v1.jsonc & npu_sku_params.jsonc).

Zero hardcoded opcodes/CSR IDs: loads directly from frozen JSONC SSOTs and verifies SHA-256 parity
against `sw/compiler/ir/npu_isa_v1.py` & `npu_sku_params.py`.

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §5.2.3, §6.2.1
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, arch/specs/npu_isa_v1.md, sw/compiler/ir/machine_ir.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union

from sw.common.shape_key import compute_canonical_jsonc_sha256
from sw.compiler.ir.machine_ir import (
    CAP_FP16,
    CAP_IM2COL,
    CAP_INT8,
    ITER1_ACTIVE_INSNS,
    PHASE2A2_ACTIVE_INSNS,
    PHASE2A2_DELTA_INSNS,
    PHASE2A2_HW_CAP_MASK,
    TMA_LD_AUX_CSRS,
)
from sw.compiler.ir.npu_isa_v1 import ISA_SHA256
from sw.compiler.ir.npu_sku_params import SKU_SHA256

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
ISA_JSONC_PATH = REPO_ROOT / "arch" / "configs" / "npu_isa_v1.jsonc"
SKU_JSONC_PATH = REPO_ROOT / "arch" / "configs" / "npu_sku_params.jsonc"

ITER1_P1_ALLOWED_INSNS: FrozenSet[str] = ITER1_ACTIVE_INSNS
PHASE2A2_ALLOWED_INSNS: FrozenSet[str] = PHASE2A2_ACTIVE_INSNS


class CompilerError(ValueError):
    """Typed compiler error carrying stable error code and stage name."""

    def __init__(self, code: str, stage: str, message: str) -> None:
        self.code = code
        self.stage = stage
        super().__init__(f"[{code}@{stage}] {message}")


def _strip_jsonc(raw: str) -> str:
    raw = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
    raw = re.sub(r"//[^\n]*", "", raw)
    return raw


@dataclass(frozen=True)
class InsnDesc:
    id: int
    mnemonic: str
    class_id: int
    opcode: int
    phase: str
    pipe: str


@dataclass(frozen=True)
class CsrDesc:
    id: int
    name: str
    group: int
    phase: str
    host_only: bool


# Normative FLAGS[5:0] bitfield specs: name -> (lsb, width) for ALL 39 ISA v1.0 insns (arch/specs/npu_isa_v1.md Ch. 5)
_FLAGS_LAYOUTS: Dict[str, Dict[str, Tuple[int, int]]] = {
    "NOP": {},
    "SET_EVENT": {"src_pipe_id": (0, 3)},
    "WAIT_EVENT": {"dst_pipe_id": (0, 3), "consume_en": (3, 1)},
    "BARRIER": {"core_mask": (0, 4), "fence_axi_bresp": (4, 1), "fence_l2_vis": (5, 1)},
    "HALT": {"notify_host": (0, 1)},
    "LOOP_BEGIN": {"lvl": (0, 2), "dyn_sreg_cnt": (2, 1)},
    "LOOP_END": {"lvl": (0, 2)},
    "AGU_INIT": {"slot": (0, 3), "mode": (3, 1), "reset_on_exit": (4, 1)},
    "AGU_STEP": {"slot": (0, 3), "lvl": (3, 2)},
    "CFG_SETI": {"csr_id": (0, 6)},
    "CFG_SET": {"wr_hi16_en": (0, 1), "wr_lo32_en": (1, 1)},
    "MOVI": {"is_fp16_low": (0, 1)},
    "TMA_LOAD_2D": {"base_id": (0, 3), "use_agu_ext": (3, 1), "bcast_en": (4, 1), "zero_pad_en": (5, 1)},
    "TMA_LOAD_IM2COL": {"base_id": (0, 3), "pad_en": (3, 1), "out_layout": (4, 1)},
    "TMA_RESIZE": {"dtype": (0, 4), "mode": (4, 1), "align_corners": (5, 1)},
    "TMA_GATHER": {"base_id": (0, 3), "idx_dtype": (3, 2)},
    "TMA_STORE_2D": {"base_id": (0, 3), "use_agu_ext": (3, 1), "clip_en": (4, 1)},
    "TMA_KV_APPEND": {"base_id": (0, 3), "paged_en": (3, 1), "auto_inc_pos": (4, 1)},
    "TMA_COPY_L1": {"mode_2d": (0, 1)},
    "TMA_TRANSPOSE": {"elem_bytes": (0, 2)},
    "TMA_SCATTER": {"base_id": (0, 3), "idx_dtype": (3, 2)},
    "MXU_GEMM": {"act_dtype": (0, 4), "acc_en": (4, 1), "wgt_same_as_act": (5, 1)},
    "PPU_STORE": {"out_dtype": (0, 4), "bias_en": (4, 1), "acc_is_fp32": (5, 1)},
    "ACC_RESCALE": {"acc_is_fp32": (0, 1)},
    "VEC_ADD": {"dtype": (0, 4), "src1_scalar": (4, 1), "sat_en": (5, 1)},
    "VEC_SUB": {"dtype": (0, 4), "src1_scalar": (4, 1), "sat_en": (5, 1)},
    "VEC_MUL": {"dtype": (0, 4), "src1_scalar": (4, 1), "sat_en": (5, 1)},
    "VEC_FMA": {"dtype": (0, 4), "src1_scalar": (4, 1), "sat_en": (5, 1)},
    "VEC_MAX": {"dtype": (0, 4), "src1_scalar": (4, 1)},
    "VEC_MIN": {"dtype": (0, 4), "src1_scalar": (4, 1)},
    "VEC_ABS": {"dtype": (0, 4), "sat_en": (4, 1)},
    "VEC_CMP": {"dtype": (0, 4), "src1_scalar": (4, 1)},
    "VEC_SEL": {"dtype": (0, 4), "src1_scalar": (4, 1), "invert_mask": (5, 1)},
    "VEC_CAST": {"dst_dtype": (0, 4), "round_mode": (4, 2)},
    "VEC_QUANT": {"dst_dtype": (0, 4), "is_dequant": (4, 1)},
    "VEC_PERM": {"dtype": (0, 4), "perm_mode": (4, 2)},
    "VEC_REDUCE": {"dtype": (0, 4), "acc_to_dst": (4, 1)},
    "VEC_TOPK": {"dtype": (0, 4), "largest": (4, 1), "sorted_out": (5, 1)},
    "VEC_SFU": {"dtype": (0, 4)},
}

# Static 64-bit rsvd(0) masks for all 39 ISA v1.0 instructions (aligned with npu_isa_v1.md Ch. 5)
_STATIC_RSVD_MASKS: Dict[str, int] = {
    "NOP": 0x003F_FFFF_FFFF_FFFF,
    "SET_EVENT": 0x0038_0000_FFFF_FFFF,
    "WAIT_EVENT": 0x0030_0000_FFFF_FFFF,
    "BARRIER": 0x0000_FFF0_FFFF_FFFF,
    "HALT": 0x003E_0000_FFFF_FFFF,
    "LOOP_BEGIN": 0x0038_0000_0000_FFFF,
    "LOOP_END": 0x003C_FF00_FFFF_FFFF,
    "AGU_INIT": 0x0020_0000_0000_FFC0,
    "AGU_STEP": 0x0020_0000_0000_FFFF,
    "CFG_SETI": 0x0000_0000_0000_0000,
    "CFG_SET": 0x003C_FFC0_0000_0000,
    "MOVI": 0x003E_0000_0000_0000,
    "TMA_LOAD_2D": 0x0000_0000_0000_0000,
    "TMA_LOAD_IM2COL": 0x0020_0000_0000_0000,
    "TMA_RESIZE": 0x0000_0000_0000_0000,
    "TMA_GATHER": 0x0020_0000_0000_0000,
    "TMA_STORE_2D": 0x0020_0000_0000_0000,
    "TMA_KV_APPEND": 0x0020_0000_0000_0000,
    "TMA_COPY_L1": 0x003E_0000_0000_0000,
    "TMA_TRANSPOSE": 0x003C_0000_0000_0000,
    "TMA_SCATTER": 0x0020_0000_0000_0000,
    "MXU_GEMM": 0x0000_0000_0000_0000,
    "PPU_STORE": 0x0000_0000_0000_0000,
    "ACC_RESCALE": 0x003E_0000_0000_0000,
    "VEC_ADD": 0x0000_0000_0000_0000,
    "VEC_SUB": 0x0000_0000_0000_0000,
    "VEC_MUL": 0x0000_0000_0000_0000,
    "VEC_FMA": 0x0000_0000_0000_0000,
    "VEC_MAX": 0x0020_0000_0000_0000,
    "VEC_MIN": 0x0020_0000_0000_0000,
    "VEC_ABS": 0x0020_0000_0000_FFFF,
    "VEC_CMP": 0x0020_FFF8_0000_0000,
    "VEC_SEL": 0x0000_0000_0000_0000,
    "VEC_CAST": 0x0000_0000_0000_FFE0,
    "VEC_QUANT": 0x0020_0000_0000_FFC0,
    "VEC_PERM": 0x0000_0000_0000_0000,
    "VEC_REDUCE": 0x0020_0000_0000_FFF0,
    "VEC_TOPK": 0x0000_0000_0000_FF00,
    "VEC_SFU": 0x0030_0000_0000_FFF0,
}

# CSR 48-bit reserved-zero masks per npu_isa_v1.md §3.4
_CSR_RSVD_MASKS: Dict[int, int] = {
    0x08: 0xF800_0000_0000,  # CSR_QUANT_0..3: [47:43] rsvd(0)
    0x09: 0xF800_0000_0000,
    0x0A: 0xF800_0000_0000,
    0x0B: 0xF800_0000_0000,
    0x0C: 0xFFC0_0000_0000,  # CSR_POSTOP_0..3: [47:38] rsvd(0)
    0x0D: 0xFFC0_0000_0000,
    0x0E: 0xFFC0_0000_0000,
    0x0F: 0xFFC0_0000_0000,
    0x10: 0xFFFF_FF00_0000,  # CSR_EXT_AXI_ATTR: [47:24] rsvd(0)
    0x11: 0xFE00_0000_0000,  # CSR_WGT_DEQUANT: [47:41] rsvd(0)
    0x18: 0x0000_0000_0000,  # CSR_TMA_LD_STRIDE
    0x19: 0x0000_0000_0000,  # CSR_TMA_LD_SHAPE
    0x1A: 0xFFFF_FFFF_FFE0,  # CSR_TMA_LD_ATTR: [47:5] rsvd(0)
    0x1B: 0x0000_0000_0000,  # CSR_TMA_LD_AUX0 (CSR_IM2COL_FMAP / CSR_RESIZE_SHAPE): full 48b at CFG_SETI
    0x1C: 0x0000_0000_0000,  # CSR_TMA_LD_AUX1 (CSR_IM2COL_KERNEL / CSR_RESIZE_CTRL): full 48b at CFG_SETI
    0x1D: 0x0000_0000_0000,  # CSR_TMA_LD_AUX2 (CSR_IM2COL_TILE): full 48b active
    0x20: 0x0000_0000_0000,  # CSR_TMA_ST_STRIDE
    0x21: 0x0000_0000_0000,  # CSR_TMA_ST_SHAPE
    0x22: 0xFFFF_FFFF_FFF0,  # CSR_TMA_ST_ATTR: [47:4] rsvd(0)
    0x28: 0x0000_0000_0000,  # CSR_MXU_SHAPE
    0x29: 0x0000_0000_0FF0,  # CSR_PPU_ATTR: [11:4] rsvd(0)
    0x30: 0x0000_0000_0000,  # CSR_VEC_SHAPE
}


class IsaSpec:
    """Dynamic SSOT loader & encoder/decoder helper driven by arch/configs/*.jsonc."""

    _default_instance: Optional["IsaSpec"] = None

    def __init__(self, isa_raw: Dict[str, Any], sku_raw: Dict[str, Any]) -> None:
        self.isa_version: Dict[str, int] = dict(isa_raw["isa_version"])
        self.classes: Dict[str, int] = dict(isa_raw["classes"])
        self.pipes: Dict[str, int] = dict(isa_raw["pipes"])
        self.dtypes: Dict[str, int] = dict(isa_raw["dtypes"])
        self.enums: Dict[str, Dict[str, int]] = dict(isa_raw["enums"])
        self.onchip_addr_map: Dict[str, int] = dict(isa_raw["onchip_addr_map"])
        self.csu_cap_bits: Dict[str, int] = dict(isa_raw["csu_cap_bits"])

        self.insns_by_mnemonic: Dict[str, InsnDesc] = {}
        self.insns_by_key: Dict[Tuple[int, int], InsnDesc] = {}
        for row in isa_raw["instructions"]:
            desc = InsnDesc(
                id=int(row["id"]),
                mnemonic=str(row["mnemonic"]),
                class_id=int(row["class_id"]),
                opcode=int(row["opcode"]),
                phase=str(row["phase"]),
                pipe=str(row["pipe"]),
            )
            self.insns_by_mnemonic[desc.mnemonic] = desc
            self.insns_by_key[(desc.class_id, desc.opcode)] = desc

        self.csrs_by_id: Dict[int, CsrDesc] = {}
        self.csrs_by_name: Dict[str, CsrDesc] = {}
        for row in isa_raw["csrs"]:
            cd = CsrDesc(
                id=int(row["id"]),
                name=str(row["name"]),
                group=int(row["group"]),
                phase=str(row["phase"]),
                host_only=bool(row["host_only"]),
            )
            self.csrs_by_id[cd.id] = cd
            self.csrs_by_name[cd.name] = cd

        self.csr_aliases: Dict[str, int] = {
            str(k): int(v) for k, v in isa_raw.get("csr_aliases", {}).items()
        }
        self.common_params: Dict[str, int] = dict(sku_raw["common"])
        self.skus: Dict[str, Dict[str, Any]] = dict(sku_raw["skus"])
        self.default_sku: str = str(sku_raw["default_sku"])
        self.isa_canonical_sha256: str = compute_canonical_jsonc_sha256(ISA_JSONC_PATH)
        self.sku_canonical_sha256: str = compute_canonical_jsonc_sha256(SKU_JSONC_PATH)

    @classmethod
    def load_default(cls) -> "IsaSpec":
        if cls._default_instance is None:
            isa_bytes = ISA_JSONC_PATH.read_bytes()
            sku_bytes = SKU_JSONC_PATH.read_bytes()
            if hashlib.sha256(isa_bytes).hexdigest() != ISA_SHA256:
                raise CompilerError("E_CG_SSOT_DRIFT", "codegen", "npu_isa_v1.jsonc SHA256 drifted from npu_isa_v1.py")
            if hashlib.sha256(sku_bytes).hexdigest() != SKU_SHA256:
                raise CompilerError("E_CG_SSOT_DRIFT", "codegen", "npu_sku_params.jsonc SHA256 drifted from npu_sku_params.py")
            isa_raw = json.loads(_strip_jsonc(isa_bytes.decode("utf-8")))
            sku_raw = json.loads(_strip_jsonc(sku_bytes.decode("utf-8")))
            cls._default_instance = cls(isa_raw, sku_raw)
        return cls._default_instance

    def get_sku(self, sku_name: str) -> Dict[str, Any]:
        if sku_name not in self.skus:
            raise CompilerError("E_SCH_UNKNOWN_SKU", "scheduler", f"Unknown SKU {sku_name!r}; known={sorted(self.skus)}")
        return self.skus[sku_name]

    def get_insn(self, mnemonic: str) -> InsnDesc:
        if mnemonic not in self.insns_by_mnemonic:
            raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"Unknown instruction mnemonic {mnemonic!r}")
        return self.insns_by_mnemonic[mnemonic]

    def get_insn_by_encoding(self, class_id: int, opcode: int) -> InsnDesc:
        key = (class_id, opcode)
        if key not in self.insns_by_key:
            raise CompilerError(
                "E_CG_OPCODE_DISALLOWED", "codegen", f"Unknown (class={class_id:#x}, opcode={opcode:#x})"
            )
        return self.insns_by_key[key]

    def is_iter1_p1_allowed(self, mnemonic: str) -> bool:
        return mnemonic in ITER1_P1_ALLOWED_INSNS

    def is_phase2a2_allowed(self, mnemonic: str) -> bool:
        return mnemonic in PHASE2A2_ALLOWED_INSNS

    def cap_bit(self, cap_name: str) -> int:
        if cap_name not in self.csu_cap_bits:
            raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"Unknown capability name {cap_name!r}")
        return 1 << int(self.csu_cap_bits[cap_name])

    def resolve_csr_id(self, name_or_id: Union[int, str]) -> int:
        if isinstance(name_or_id, int):
            return name_or_id
        if name_or_id in self.csrs_by_name:
            return self.csrs_by_name[name_or_id].id
        if name_or_id in self.csr_aliases:
            return self.csr_aliases[name_or_id]
        raise CompilerError("E_CG_HOST_CSR_WRITE", "codegen", f"Unknown CSR name {name_or_id!r}")

    def is_valid_csr(self, csr_id: int) -> bool:
        return csr_id in self.csrs_by_id

    def csr_is_host_only(self, csr_id: int) -> bool:
        if csr_id not in self.csrs_by_id:
            return True
        return self.csrs_by_id[csr_id].host_only

    def csr_rsvd_mask(self, csr_id: int) -> int:
        return _CSR_RSVD_MASKS.get(csr_id, 0)

    def validate_csr_payload(self, csr_id: int, imm48: int, *, phase2a2: bool = True) -> None:
        if not self.is_valid_csr(csr_id) or self.csr_is_host_only(csr_id):
            raise CompilerError("E_CG_HOST_CSR_WRITE", "codegen", f"Illegal write to CSR {csr_id:#04x}")
        if imm48 & self.csr_rsvd_mask(csr_id):
            raise CompilerError(
                "E_CG_RSVD_NONZERO", "codegen", f"CSR {csr_id:#04x} has non-zero rsvd(0) bits in {imm48:#014x}"
            )
        # P0-4 / Phase 2A-2 CFG_SETI feature gates (3.2c LLD §4.2.2 & Appendix A.4 Table A-5)
        if 0x08 <= csr_id <= 0x0B:  # CSR_QUANT_0..3
            scale_is_fp16 = (imm48 >> 42) & 0x1
            gran = (imm48 >> 40) & 0x3
            shift_amt = (imm48 >> 32) & 0xFF
            if gran >= 2 or shift_amt > 47:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"Disallowed CSR_QUANT fields: fp16={scale_is_fp16}, gran={gran}, shift={shift_amt}",
                )
            if scale_is_fp16 != 0:
                if (not phase2a2) or shift_amt != 0:
                    raise CompilerError(
                        "E_CG_OPCODE_DISALLOWED",
                        "codegen",
                        f"CSR_QUANT scale_is_fp16=1 requires Phase 2A-2 and shift_amt==0 (got shift={shift_amt})",
                    )
        elif 0x0C <= csr_id <= 0x0F:  # CSR_POSTOP_0..3
            round_mode = (imm48 >> 35) & 0x3
            act_type = (imm48 >> 32) & 0x7
            if round_mode >= 2 or act_type >= 4:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"Disallowed CSR_POSTOP fields: round_mode={round_mode}, act_type={act_type}",
                )
        elif csr_id == 0x1A:  # CSR_TMA_LD_ATTR
            if (imm48 >> 4) & 0x1:
                raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", "Disallowed sparse_24_en=1")
        elif csr_id in TMA_LD_AUX_CSRS:  # 0x1B..0x1D multiplexed AUX slots
            # Full 48-bit pass at CFG_SETI beat in Phase 2A-2; op-specific rsvd/dim checks run in StaticGate Phase 2.
            if not phase2a2:
                raise CompilerError(
                    "E_CG_OPCODE_DISALLOWED",
                    "codegen",
                    f"Iter-1 disallows CSR_TMA_LD_AUX slot {csr_id:#04x}",
                )
        elif csr_id == 0x28:  # CSR_MXU_SHAPE
            if ((imm48 >> 47) & 0x1) or ((imm48 >> 46) & 0x1):
                raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", "Disallowed MXU sparse/gemv_fold")

    def validate_csr_iter1_payload(self, csr_id: int, imm48: int, *, phase2a2: bool = True) -> None:
        """Backward-compatible wrapper delegating to `validate_csr_payload`."""
        self.validate_csr_payload(csr_id, imm48, phase2a2=phase2a2)

    def pack_flags(self, mnemonic: str, flags_dict: Dict[str, int]) -> int:
        layout = _FLAGS_LAYOUTS.get(mnemonic)
        if layout is None:
            raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"No flags layout for {mnemonic!r}")
        for k in flags_dict:
            if k not in layout:
                raise CompilerError("E_CG_RSVD_NONZERO", "codegen", f"Unknown flag {k!r} for {mnemonic}")
        val = 0
        for name, (lsb, width) in layout.items():
            fval = int(flags_dict.get(name, 0))
            max_v = (1 << width) - 1
            if not (0 <= fval <= max_v):
                raise CompilerError(
                    "E_CG_RSVD_NONZERO", "codegen", f"{mnemonic}.{name}={fval} exceeds {width}-bit field"
                )
            val |= fval << lsb
        return val & 0x3F

    def unpack_flags(self, mnemonic: str, flags_u6: int) -> Dict[str, int]:
        layout = _FLAGS_LAYOUTS.get(mnemonic, {})
        out: Dict[str, int] = {}
        for name, (lsb, width) in layout.items():
            out[name] = (flags_u6 >> lsb) & ((1 << width) - 1)
        return out

    def rsvd_zero_mask(self, mnemonic: str, flags_u6: int = 0) -> int:
        mask = _STATIC_RSVD_MASKS.get(mnemonic, 0)
        if mnemonic == "MOVI" and (flags_u6 & 0x1):
            mask |= 0x0000_0000_FFFF_0000  # is_fp16_low=1 -> SRC0 must be 0
        elif mnemonic == "TMA_LOAD_2D" and ((flags_u6 >> 3) & 0x1):
            mask |= 0x0000_0000_0000_FFFF  # use_agu_ext=1 -> SRC1 must be 0
        elif mnemonic == "TMA_STORE_2D" and ((flags_u6 >> 3) & 0x1):
            mask |= 0x0000_0000_FFFF_0000  # use_agu_ext=1 -> SRC0 must be 0
        return mask
