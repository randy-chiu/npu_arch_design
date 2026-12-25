// AUTO-GENERATED FILE — DO NOT EDIT MANUALLY.
// Source: arch/configs/npu_sku_params.jsonc (sha256: f03e9f1ecfda4706)
// Design-Doc: docs/chip_parameterized_spec.md
// Sections: §2.1, §2.2, §2.3, §2.4, §3
// Contracts: arch/configs/npu_sku_params.jsonc
`ifndef NPU_SKU_PARAMS_SVH
`define NPU_SKU_PARAMS_SVH

// Common Architecture Invariants
localparam int unsigned NPU_M0                   = 16;
localparam int unsigned NPU_K0                   = 8;
localparam int unsigned NPU_N0                   = 16;
localparam int unsigned NPU_L1_LINE_BYTES        = 32;
localparam int unsigned NPU_L1_NUM_BANKS         = 16;
localparam int unsigned NPU_L1_BANK_GROUPS       = 4;
localparam int unsigned NPU_ACC_NUM_BANKS        = 2;
localparam int unsigned NPU_ACC_BANK_KB          = 16;
localparam int unsigned NPU_ACC_TOTAL_KB         = 32;
localparam int unsigned NPU_LUT_SRAM_KB          = 4;
localparam int unsigned NPU_LUT_NUM_BANKS        = 8;
localparam int unsigned NPU_SCALAR_RF_SLOTS      = 256;
localparam int unsigned NPU_SCALAR_RF_KB         = 1;
localparam int unsigned NPU_AGU_SLOTS            = 8;
localparam int unsigned NPU_HW_LOOP_LEVELS       = 4;
localparam int unsigned NPU_EVENT_SLOTS          = 16;
localparam int unsigned NPU_EVENT_MAX_COUNT      = 15;
localparam int unsigned NPU_EXT_ADDR_BITS        = 48;
localparam int unsigned NPU_EXT_BASE_SLOTS       = 8;

// Gen-1 4T Default Locked Baseline
localparam int unsigned NPU_GEN1_NUM_CORES          = 1;
localparam int unsigned NPU_GEN1_PHYS_K0            = 8;
localparam int unsigned NPU_GEN1_FREQ_MHZ           = 1000;
localparam int unsigned NPU_GEN1_MACS_PER_CORE      = 2048;
localparam int unsigned NPU_GEN1_L1_KB              = 256;
localparam int unsigned NPU_GEN1_IBUF_A_KB          = 4;
localparam int unsigned NPU_GEN1_IBUF_B_KB          = 2;
localparam int unsigned NPU_GEN1_IBUF_EACH_KB       = 2;
localparam int unsigned NPU_GEN1_INST_FIFO_KB       = 4;
localparam int unsigned NPU_GEN1_VEC_LANES          = 16;
localparam int unsigned NPU_GEN1_SHARED_L2_KB       = 0;
localparam int unsigned NPU_GEN1_AXI_DATA_BITS      = 256;
localparam int unsigned NPU_GEN1_AXI_NUM_PORTS      = 2;
localparam int unsigned NPU_GEN1_AXI_OUTSTANDING    = 16;

`endif // NPU_SKU_PARAMS_SVH
