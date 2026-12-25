"""Public entry-point module for Bit-Exact P1 PV Model (verif/pv_model/npu_pv_model.py).

Design-Doc: verif/pv_model/p1_pv_model_lld.md, arch/specs/npu_isa_v1.md
Sections: §1.1, §1.2, §2.3, 附录 A
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
"""
from __future__ import annotations

from .isa_decode import ITER1_P1_MNEMONICS, decode_u64
from .ppu_math import ppu_elem_int8, shift_round_signed
from .pv_core import PVModel
from .state import (
    AXI_RESP_DECERR,
    AXI_RESP_OKAY,
    AXI_RESP_SLVERR,
    CSU_CAP_MASK_HI_VAL,
    CSU_CAP_MASK_LO_VAL,
    CSU_ISA_VER_VAL,
    CSU_SKU_GEOM_VAL,
    CoreState,
    NPU_ERR_CAP_MISMATCH,
    NPU_ERR_HW_FAULT,
    NPU_ERR_INVALID_ARG,
    NPU_ERR_IO,
    NPU_ERR_NO_MEM,
    NPU_ERR_TIMEOUT,
    NPU_OK,
    PvConfig,
    PvCoreState,
    PvFault,
    PvMemoryModel,
    PvRunResult,
    ShmMappedMemoryModel,
)

__all__ = [
    "AXI_RESP_DECERR",
    "AXI_RESP_OKAY",
    "AXI_RESP_SLVERR",
    "CSU_CAP_MASK_HI_VAL",
    "CSU_CAP_MASK_LO_VAL",
    "CSU_ISA_VER_VAL",
    "CSU_SKU_GEOM_VAL",
    "CoreState",
    "ITER1_P1_MNEMONICS",
    "NPU_ERR_CAP_MISMATCH",
    "NPU_ERR_HW_FAULT",
    "NPU_ERR_INVALID_ARG",
    "NPU_ERR_IO",
    "NPU_ERR_NO_MEM",
    "NPU_ERR_TIMEOUT",
    "NPU_OK",
    "PVModel",
    "PvConfig",
    "PvCoreState",
    "PvFault",
    "PvMemoryModel",
    "PvRunResult",
    "ShmMappedMemoryModel",
    "decode_u64",
    "ppu_elem_int8",
    "shift_round_signed",
]
