"""AUTO-GENERATED FILE — DO NOT EDIT MANUALLY.
Source: arch/configs/npu_isa_v1.jsonc (sha256: 8c353a80f6c30c89)
Design-Doc: arch/specs/npu_isa_v1.md
Sections: §2.2, §2.3, §3.1, §3.2, §3.3, §3.4, §4
Contracts: arch/configs/npu_isa_v1.jsonc
"""
from enum import IntEnum
from typing import Dict, Tuple

ISA_VERSION = {'family': 1, 'major': 1, 'minor': 0, 'silicon_rev': 0, 'insn_bits': 64, 'num_instructions': 39}
ISA_SHA256 = '8c353a80f6c30c89ff53974710ad3943b8170d0e67466220f875bdd66bc85220'

class InsnClass(IntEnum):
    SYS = 0x0
    LOOP = 0x1
    CFG = 0x2
    RESERVED_3 = 0x3
    TMA_LD = 0x4
    TMA_ST = 0x5
    MXU = 0x6
    PPU = 0x7
    VEC = 0x8
    VEC_EXT = 0x9

class PipeId(IntEnum):
    TMA_LD = 0
    TMA_ST = 1
    MXU = 2
    PPU = 3
    VEC = 4
    ISSUE = 7

class DType(IntEnum):
    INT8 = 0x0
    UINT8 = 0x1
    INT16 = 0x2
    INT32 = 0x3
    Q15 = 0x4
    INT4 = 0x5
    UINT4 = 0x6
    FP16 = 0x8
    BF16 = 0x9
    FP32 = 0xA
    FP8_E4M3 = 0xB
    FP8_E5M2 = 0xC

class CsrId(IntEnum):
    CSR_EXT_BASE_0 = 0x00
    CSR_EXT_BASE_1 = 0x01
    CSR_EXT_BASE_2 = 0x02
    CSR_EXT_BASE_3 = 0x03
    CSR_EXT_BASE_4 = 0x04
    CSR_EXT_BASE_5 = 0x05
    CSR_EXT_BASE_6 = 0x06
    CSR_EXT_BASE_7 = 0x07
    CSR_QUANT_0 = 0x08
    CSR_QUANT_1 = 0x09
    CSR_QUANT_2 = 0x0A
    CSR_QUANT_3 = 0x0B
    CSR_POSTOP_0 = 0x0C
    CSR_POSTOP_1 = 0x0D
    CSR_POSTOP_2 = 0x0E
    CSR_POSTOP_3 = 0x0F
    CSR_EXT_AXI_ATTR = 0x10
    CSR_WGT_DEQUANT = 0x11
    CSR_KV_PARAM = 0x12
    CSR_KV_PAGE = 0x13
    CSR_TMA_LD_STRIDE = 0x18
    CSR_TMA_LD_SHAPE = 0x19
    CSR_TMA_LD_ATTR = 0x1A
    CSR_TMA_LD_AUX0 = 0x1B
    CSR_TMA_LD_AUX1 = 0x1C
    CSR_TMA_LD_AUX2 = 0x1D
    CSR_TMA_ST_STRIDE = 0x20
    CSR_TMA_ST_SHAPE = 0x21
    CSR_TMA_ST_ATTR = 0x22
    CSR_MXU_SHAPE = 0x28
    CSR_PPU_ATTR = 0x29
    CSR_VEC_SHAPE = 0x30
    CSR_IM2COL_FMAP = 0x1B
    CSR_RESIZE_SHAPE = 0x1B
    CSR_IM2COL_KERNEL = 0x1C
    CSR_RESIZE_CTRL = 0x1C
    CSR_IM2COL_TILE = 0x1D

class CsuMmio(IntEnum):
    CSU_ISA_VER = 0x0000
    CSU_CAP_MASK_LO = 0x0004
    CSU_CAP_MASK_HI = 0x0008
    CSU_SKU_GEOM = 0x000C
    CSU_IRQ_STATUS = 0x0010
    CSU_IRQ_ENABLE = 0x0014
    CSU_SOFT_RESET = 0x0018
    CSU_CORE_HALT_MASK = 0x001C
    CSU_CORE_STRIDE = 0x0020
    CSU_CORE0_BASE = 0x0040
    CSU_CORE_CMD_BASE_LO_OFF = 0x0000
    CSU_CORE_CMD_BASE_HI_OFF = 0x0004
    CSU_CORE_CMD_LEN_OFF = 0x0008
    CSU_CORE_DOORBELL_OFF = 0x000C
    CSU_CORE_STATUS_OFF = 0x0010
    CSU_CORE_COMP_CODE_OFF = 0x0014
    CSU_EXT_BASE0_LO = 0x0100
    CSU_EXT_BASE0_HI = 0x0104
    CSU_EXT_BASE_STRIDE = 0x0008
    CSU_PERF_CYCLE_LO = 0x0180
    CSU_PERF_CYCLE_HI = 0x0184
    CSU_PERF_PIPE_BUSY0 = 0x0188
    CSU_PERF_PIPE_BUSY_STRIDE = 0x0004

ONCHIP_ADDR_MAP: Dict[str, int] = {'L1_BASE': 0, 'L1_GEN1_256KB_END': 8191, 'L1_GEN2_512KB_END': 16383, 'L1_ARCH_MAX_END': 49151, 'ACC_BANK0_BASE': 49152, 'ACC_BANK0_END': 49663, 'ACC_BANK1_BASE': 51200, 'ACC_BANK1_END': 51711, 'ACC_PINGPONG_XOR': 2048, 'L2_WIN_BASE': 53248, 'L2_WIN_END': 57343, 'LUT_SRAM_BASE': 57344, 'LUT_SRAM_END': 57471, 'AGU_ALIAS_BASE': 61184, 'AGU_ALIAS_END': 61191, 'SCALAR_BASE': 61440, 'SCALAR_END': 61695}
CSU_IRQ_BITS: Dict[str, int] = {'ALL_DONE': 0, 'ILLEGAL_INSN': 1, 'L1_OOB': 2, 'AXI_BUS_ERR': 3, 'EVENT_OVF': 4, 'LOOP_STACK_ERR': 5, 'WDT_TIMEOUT': 6}
CSU_CAP_BITS: Dict[str, int] = {'INT8': 0, 'FP16': 1, 'BF16': 2, 'FP8': 3, 'W4A8': 4, 'IM2COL': 5, 'GATHER_SCATTER': 6, 'SPARSE_2_4': 7, 'MULTI_CORE': 8, 'SHARED_L2': 9, 'KV_APPEND': 10, 'PAGED_KV': 11, 'TOPK': 12, 'FP32_VEC': 13}
ENUMS: Dict[str, Dict[str, int]] = {'round_mode': {'RNE': 0, 'RTZ': 1, 'STOCH': 2, 'INHERIT': 3}, 'act_type': {'NONE': 0, 'RELU': 1, 'CLAMP': 2, 'RELU6': 3}, 'cmp_op': {'EQ': 0, 'NE': 1, 'LT': 2, 'LE': 3, 'GT': 4, 'GE': 5}, 'perm_mode': {'DEINTERLEAVE': 0, 'INTERLEAVE': 1, 'PAIR_SWAP': 2, 'GROUP_SHUFFLE': 3}, 'red_func_id': {'SUM': 0, 'SQSUM': 1, 'MAX': 2, 'MIN': 3, 'ARGMAX': 4, 'ARGMIN': 5}, 'sfu_func_id': {'EXP': 0, 'RECIP': 1, 'RSQRT': 2, 'LOG': 3, 'SILU': 4, 'GELU': 5, 'SIGMOID': 6, 'TANH': 7, 'LUT_BANK0': 8, 'LUT_BANK1': 9, 'LUT_BANK2': 10, 'LUT_BANK3': 11, 'LUT_BANK4': 12, 'LUT_BANK5': 13, 'LUT_BANK6': 14, 'LUT_BANK7': 15}}

# mnemonic -> (class_id, opcode, phase, pipe)
INSTRUCTIONS: Dict[str, Tuple[int, int, str, str]] = {
    'NOP': (0, 0x00, 'P1', 'ISSUE'),
    'SET_EVENT': (0, 0x04, 'P1', 'ISSUE'),
    'WAIT_EVENT': (0, 0x05, 'P1', 'ISSUE'),
    'BARRIER': (0, 0x06, 'P3', 'ISSUE'),
    'HALT': (0, 0x3F, 'P1', 'ISSUE'),
    'LOOP_BEGIN': (1, 0x00, 'P1', 'ISSUE'),
    'LOOP_END': (1, 0x01, 'P1', 'ISSUE'),
    'AGU_INIT': (1, 0x02, 'P1', 'ISSUE'),
    'AGU_STEP': (1, 0x03, 'P1', 'ISSUE'),
    'CFG_SETI': (2, 0x00, 'P1', 'ISSUE'),
    'CFG_SET': (2, 0x01, 'P2', 'ISSUE'),
    'MOVI': (2, 0x02, 'P1', 'ISSUE'),
    'TMA_LOAD_2D': (4, 0x00, 'P1', 'TMA_LD'),
    'TMA_LOAD_IM2COL': (4, 0x01, 'P2', 'TMA_LD'),
    'TMA_RESIZE': (4, 0x02, 'P2', 'TMA_LD'),
    'TMA_GATHER': (4, 0x20, 'P3', 'TMA_LD'),
    'TMA_STORE_2D': (5, 0x00, 'P1', 'TMA_ST'),
    'TMA_KV_APPEND': (5, 0x01, 'P2', 'TMA_ST'),
    'TMA_COPY_L1': (5, 0x02, 'P1', 'TMA_ST'),
    'TMA_TRANSPOSE': (5, 0x03, 'P2', 'TMA_ST'),
    'TMA_SCATTER': (5, 0x20, 'P3', 'TMA_ST'),
    'MXU_GEMM': (6, 0x00, 'P1', 'MXU'),
    'PPU_STORE': (7, 0x00, 'P1', 'PPU'),
    'ACC_RESCALE': (7, 0x01, 'P2', 'PPU'),
    'VEC_ADD': (8, 0x00, 'P1', 'VEC'),
    'VEC_SUB': (8, 0x01, 'P1', 'VEC'),
    'VEC_MUL': (8, 0x02, 'P1', 'VEC'),
    'VEC_FMA': (8, 0x03, 'P1', 'VEC'),
    'VEC_MAX': (8, 0x04, 'P1', 'VEC'),
    'VEC_MIN': (8, 0x05, 'P2', 'VEC'),
    'VEC_ABS': (8, 0x06, 'P2', 'VEC'),
    'VEC_CMP': (8, 0x07, 'P2', 'VEC'),
    'VEC_SEL': (8, 0x08, 'P2', 'VEC'),
    'VEC_CAST': (8, 0x09, 'P1', 'VEC'),
    'VEC_QUANT': (8, 0x0A, 'P2', 'VEC'),
    'VEC_PERM': (8, 0x0B, 'P2', 'VEC'),
    'VEC_REDUCE': (9, 0x00, 'P1', 'VEC'),
    'VEC_TOPK': (9, 0x20, 'P3', 'VEC'),
    'VEC_SFU': (9, 0x08, 'P1', 'VEC'),
}
