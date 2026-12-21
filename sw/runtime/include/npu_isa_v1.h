/* AUTO-GENERATED FILE — DO NOT EDIT MANUALLY. */
/* Source: arch/configs/npu_isa_v1.jsonc (sha256: 8c353a80f6c30c89) */
/* Design-Doc: arch/specs/npu_isa_v1.md */
/* Sections: §2.2, §2.3, §3.1, §3.2, §3.3, §3.4, §4 */
/* Contracts: arch/configs/npu_isa_v1.jsonc */
#ifndef NPU_ISA_V1_H
#define NPU_ISA_V1_H

#include <stdint.h>

#define NPU_ISA_FAMILY    1u
#define NPU_ISA_MAJOR     1u
#define NPU_ISA_MINOR     0u
#define NPU_ISA_INSN_BITS 64u
#define NPU_ISA_NUM_OPS   39u

/* Instruction Classes */
#define NPU_CLASS_SYS          0x0u
#define NPU_CLASS_LOOP         0x1u
#define NPU_CLASS_CFG          0x2u
#define NPU_CLASS_RESERVED_3   0x3u
#define NPU_CLASS_TMA_LD       0x4u
#define NPU_CLASS_TMA_ST       0x5u
#define NPU_CLASS_MXU          0x6u
#define NPU_CLASS_PPU          0x7u
#define NPU_CLASS_VEC          0x8u
#define NPU_CLASS_VEC_EXT      0x9u

/* Pipe IDs */
#define NPU_PIPE_TMA_LD     0u
#define NPU_PIPE_TMA_ST     1u
#define NPU_PIPE_MXU        2u
#define NPU_PIPE_PPU        3u
#define NPU_PIPE_VEC        4u
#define NPU_PIPE_ISSUE      7u

/* Data Types */
#define NPU_DTYPE_INT8       0x0u
#define NPU_DTYPE_UINT8      0x1u
#define NPU_DTYPE_INT16      0x2u
#define NPU_DTYPE_INT32      0x3u
#define NPU_DTYPE_Q15        0x4u
#define NPU_DTYPE_INT4       0x5u
#define NPU_DTYPE_UINT4      0x6u
#define NPU_DTYPE_FP16       0x8u
#define NPU_DTYPE_BF16       0x9u
#define NPU_DTYPE_FP32       0xAu
#define NPU_DTYPE_FP8_E4M3   0xBu
#define NPU_DTYPE_FP8_E5M2   0xCu

/* Unified 16-bit On-Chip Address Map */
#define NPU_ADDR_L1_BASE              0x0000u
#define NPU_ADDR_L1_GEN1_256KB_END    0x1FFFu
#define NPU_ADDR_L1_GEN2_512KB_END    0x3FFFu
#define NPU_ADDR_L1_ARCH_MAX_END      0xBFFFu
#define NPU_ADDR_ACC_BANK0_BASE       0xC000u
#define NPU_ADDR_ACC_BANK0_END        0xC1FFu
#define NPU_ADDR_ACC_BANK1_BASE       0xC800u
#define NPU_ADDR_ACC_BANK1_END        0xC9FFu
#define NPU_ADDR_ACC_PINGPONG_XOR     0x0800u
#define NPU_ADDR_L2_WIN_BASE          0xD000u
#define NPU_ADDR_L2_WIN_END           0xDFFFu
#define NPU_ADDR_LUT_SRAM_BASE        0xE000u
#define NPU_ADDR_LUT_SRAM_END         0xE07Fu
#define NPU_ADDR_AGU_ALIAS_BASE       0xEF00u
#define NPU_ADDR_AGU_ALIAS_END        0xEF07u
#define NPU_ADDR_SCALAR_BASE          0xF000u
#define NPU_ADDR_SCALAR_END           0xF0FFu

/* Global CSU MMIO Offsets */
#define CSU_ISA_VER                  0x0000u
#define CSU_CAP_MASK_LO              0x0004u
#define CSU_CAP_MASK_HI              0x0008u
#define CSU_SKU_GEOM                 0x000Cu
#define CSU_IRQ_STATUS               0x0010u
#define CSU_IRQ_ENABLE               0x0014u
#define CSU_SOFT_RESET               0x0018u
#define CSU_CORE_HALT_MASK           0x001Cu
#define CSU_CORE_STRIDE              0x0020u
#define CSU_CORE0_BASE               0x0040u
#define CSU_CORE_CMD_BASE_LO_OFF     0x0000u
#define CSU_CORE_CMD_BASE_HI_OFF     0x0004u
#define CSU_CORE_CMD_LEN_OFF         0x0008u
#define CSU_CORE_DOORBELL_OFF        0x000Cu
#define CSU_CORE_STATUS_OFF          0x0010u
#define CSU_CORE_COMP_CODE_OFF       0x0014u
#define CSU_EXT_BASE0_LO             0x0100u
#define CSU_EXT_BASE0_HI             0x0104u
#define CSU_EXT_BASE_STRIDE          0x0008u
#define CSU_PERF_CYCLE_LO            0x0180u
#define CSU_PERF_CYCLE_HI            0x0184u
#define CSU_PERF_PIPE_BUSY0          0x0188u
#define CSU_PERF_PIPE_BUSY_STRIDE    0x0004u

/* CSU IRQ Bits */
#define NPU_IRQ_BIT_ALL_DONE         (1u << 0u)
#define NPU_IRQ_BIT_ILLEGAL_INSN     (1u << 1u)
#define NPU_IRQ_BIT_L1_OOB           (1u << 2u)
#define NPU_IRQ_BIT_AXI_BUS_ERR      (1u << 3u)
#define NPU_IRQ_BIT_EVENT_OVF        (1u << 4u)
#define NPU_IRQ_BIT_LOOP_STACK_ERR   (1u << 5u)
#define NPU_IRQ_BIT_WDT_TIMEOUT      (1u << 6u)

/* CSU CAP Bits */
#define NPU_CAP_BIT_INT8             (1ULL << 0u)
#define NPU_CAP_BIT_FP16             (1ULL << 1u)
#define NPU_CAP_BIT_BF16             (1ULL << 2u)
#define NPU_CAP_BIT_FP8              (1ULL << 3u)
#define NPU_CAP_BIT_W4A8             (1ULL << 4u)
#define NPU_CAP_BIT_IM2COL           (1ULL << 5u)
#define NPU_CAP_BIT_GATHER_SCATTER   (1ULL << 6u)
#define NPU_CAP_BIT_SPARSE_2_4       (1ULL << 7u)
#define NPU_CAP_BIT_MULTI_CORE       (1ULL << 8u)
#define NPU_CAP_BIT_SHARED_L2        (1ULL << 9u)
#define NPU_CAP_BIT_KV_APPEND        (1ULL << 10u)
#define NPU_CAP_BIT_PAGED_KV         (1ULL << 11u)
#define NPU_CAP_BIT_TOPK             (1ULL << 12u)
#define NPU_CAP_BIT_FP32_VEC         (1ULL << 13u)

/* 6-bit Grouped CSR IDs */
#define CSR_EXT_BASE_0           0x00u
#define CSR_EXT_BASE_1           0x01u
#define CSR_EXT_BASE_2           0x02u
#define CSR_EXT_BASE_3           0x03u
#define CSR_EXT_BASE_4           0x04u
#define CSR_EXT_BASE_5           0x05u
#define CSR_EXT_BASE_6           0x06u
#define CSR_EXT_BASE_7           0x07u
#define CSR_QUANT_0              0x08u
#define CSR_QUANT_1              0x09u
#define CSR_QUANT_2              0x0Au
#define CSR_QUANT_3              0x0Bu
#define CSR_POSTOP_0             0x0Cu
#define CSR_POSTOP_1             0x0Du
#define CSR_POSTOP_2             0x0Eu
#define CSR_POSTOP_3             0x0Fu
#define CSR_EXT_AXI_ATTR         0x10u
#define CSR_WGT_DEQUANT          0x11u
#define CSR_KV_PARAM             0x12u
#define CSR_KV_PAGE              0x13u
#define CSR_TMA_LD_STRIDE        0x18u
#define CSR_TMA_LD_SHAPE         0x19u
#define CSR_TMA_LD_ATTR          0x1Au
#define CSR_TMA_LD_AUX0          0x1Bu
#define CSR_TMA_LD_AUX1          0x1Cu
#define CSR_TMA_LD_AUX2          0x1Du
#define CSR_TMA_ST_STRIDE        0x20u
#define CSR_TMA_ST_SHAPE         0x21u
#define CSR_TMA_ST_ATTR          0x22u
#define CSR_MXU_SHAPE            0x28u
#define CSR_PPU_ATTR             0x29u
#define CSR_VEC_SHAPE            0x30u
#define CSR_IM2COL_FMAP          0x1Bu
#define CSR_RESIZE_SHAPE         0x1Bu
#define CSR_IM2COL_KERNEL        0x1Cu
#define CSR_RESIZE_CTRL          0x1Cu
#define CSR_IM2COL_TILE          0x1Du

/* 39 Instruction Opcodes */
#define NPU_OP_NOP                0x00u
#define NPU_OP_SET_EVENT          0x04u
#define NPU_OP_WAIT_EVENT         0x05u
#define NPU_OP_BARRIER            0x06u
#define NPU_OP_HALT               0x3Fu
#define NPU_OP_LOOP_BEGIN         0x00u
#define NPU_OP_LOOP_END           0x01u
#define NPU_OP_AGU_INIT           0x02u
#define NPU_OP_AGU_STEP           0x03u
#define NPU_OP_CFG_SETI           0x00u
#define NPU_OP_CFG_SET            0x01u
#define NPU_OP_MOVI               0x02u
#define NPU_OP_TMA_LOAD_2D        0x00u
#define NPU_OP_TMA_LOAD_IM2COL    0x01u
#define NPU_OP_TMA_RESIZE         0x02u
#define NPU_OP_TMA_GATHER         0x20u
#define NPU_OP_TMA_STORE_2D       0x00u
#define NPU_OP_TMA_KV_APPEND      0x01u
#define NPU_OP_TMA_COPY_L1        0x02u
#define NPU_OP_TMA_TRANSPOSE      0x03u
#define NPU_OP_TMA_SCATTER        0x20u
#define NPU_OP_MXU_GEMM           0x00u
#define NPU_OP_PPU_STORE          0x00u
#define NPU_OP_ACC_RESCALE        0x01u
#define NPU_OP_VEC_ADD            0x00u
#define NPU_OP_VEC_SUB            0x01u
#define NPU_OP_VEC_MUL            0x02u
#define NPU_OP_VEC_FMA            0x03u
#define NPU_OP_VEC_MAX            0x04u
#define NPU_OP_VEC_MIN            0x05u
#define NPU_OP_VEC_ABS            0x06u
#define NPU_OP_VEC_CMP            0x07u
#define NPU_OP_VEC_SEL            0x08u
#define NPU_OP_VEC_CAST           0x09u
#define NPU_OP_VEC_QUANT          0x0Au
#define NPU_OP_VEC_PERM           0x0Bu
#define NPU_OP_VEC_REDUCE         0x00u
#define NPU_OP_VEC_TOPK           0x20u
#define NPU_OP_VEC_SFU            0x08u

#endif /* NPU_ISA_V1_H */
