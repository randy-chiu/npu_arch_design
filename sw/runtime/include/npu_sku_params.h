/* AUTO-GENERATED FILE — DO NOT EDIT MANUALLY. */
/* Source: arch/configs/npu_sku_params.jsonc (sha256: f03e9f1ecfda4706) */
/* Design-Doc: docs/chip_parameterized_spec.md */
/* Sections: §2.1, §2.2, §2.3, §2.4, §3 */
/* Contracts: arch/configs/npu_sku_params.jsonc */
#ifndef NPU_SKU_PARAMS_H
#define NPU_SKU_PARAMS_H

#define NPU_M0                   16u
#define NPU_K0                   8u
#define NPU_N0                   16u
#define NPU_L1_LINE_BYTES        32u
#define NPU_L1_NUM_BANKS         16u
#define NPU_L1_BANK_GROUPS       4u
#define NPU_ACC_NUM_BANKS        2u
#define NPU_ACC_BANK_KB          16u
#define NPU_ACC_TOTAL_KB         32u
#define NPU_LUT_SRAM_KB          4u
#define NPU_LUT_NUM_BANKS        8u
#define NPU_SCALAR_RF_SLOTS      256u
#define NPU_SCALAR_RF_KB         1u
#define NPU_AGU_SLOTS            8u
#define NPU_HW_LOOP_LEVELS       4u
#define NPU_EVENT_SLOTS          16u
#define NPU_EVENT_MAX_COUNT      15u
#define NPU_EXT_ADDR_BITS        48u
#define NPU_EXT_BASE_SLOTS       8u

#define NPU_GEN1_NUM_CORES          1u
#define NPU_GEN1_PHYS_K0            8u
#define NPU_GEN1_FREQ_MHZ           1000u
#define NPU_GEN1_MACS_PER_CORE      2048u
#define NPU_GEN1_L1_KB              256u
#define NPU_GEN1_IBUF_A_KB          4u
#define NPU_GEN1_IBUF_B_KB          2u
#define NPU_GEN1_IBUF_EACH_KB       2u
#define NPU_GEN1_INST_FIFO_KB       4u
#define NPU_GEN1_VEC_LANES          16u
#define NPU_GEN1_SHARED_L2_KB       0u
#define NPU_GEN1_AXI_DATA_BITS      256u
#define NPU_GEN1_AXI_NUM_PORTS      2u
#define NPU_GEN1_AXI_OUTSTANDING    16u

#endif /* NPU_SKU_PARAMS_H */
