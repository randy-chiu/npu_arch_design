"""AUTO-GENERATED FILE — DO NOT EDIT MANUALLY.
Source: arch/configs/npu_sku_params.jsonc (sha256: f03e9f1ecfda4706)
Design-Doc: docs/chip_parameterized_spec.md
Sections: §2.1, §2.2, §2.3, §2.4, §3
Contracts: arch/configs/npu_sku_params.jsonc
"""
SKU_SHA256 = 'f03e9f1ecfda47068136b49224c296115ead5f634e0a0549a93bf521da4287e1'
DEFAULT_SKU = 'GEN1_4T'
COMMON_PARAMS = {'M0': 16, 'K0': 8, 'N0': 16, 'L1_LINE_BYTES': 32, 'L1_NUM_BANKS': 16, 'L1_BANK_GROUPS': 4, 'ACC_NUM_BANKS': 2, 'ACC_BANK_KB': 16, 'ACC_TOTAL_KB': 32, 'LUT_SRAM_KB': 4, 'LUT_NUM_BANKS': 8, 'SCALAR_RF_SLOTS': 256, 'SCALAR_RF_KB': 1, 'AGU_SLOTS': 8, 'HW_LOOP_LEVELS': 4, 'EVENT_SLOTS': 16, 'EVENT_MAX_COUNT': 15, 'EXT_ADDR_BITS': 48, 'EXT_BASE_SLOTS': 8}
SKUS = {'GEN1_4T': {'num_cores': 1, 'phys_k0': 8, 'freq_mhz': 1000, 'macs_per_core': 2048, 'l1_kb': 256, 'ibuf_a_kb': 4, 'ibuf_b_kb': 2, 'ibuf_each_kb': 2, 'inst_fifo_kb': 4, 'vec_lanes': 16, 'shared_l2_kb': 0, 'axi_data_bits': 256, 'axi_num_ports': 2, 'axi_outstanding': 16}, 'GEN2_20T': {'num_cores': 4, 'phys_k0': 8, 'freq_mhz': 1250, 'macs_per_core': 2048, 'l1_kb': 512, 'ibuf_a_kb': 4, 'ibuf_b_kb': 4, 'ibuf_each_kb': 4, 'inst_fifo_kb': 8, 'vec_lanes': 32, 'shared_l2_kb': 2048, 'axi_data_bits': 256, 'axi_num_ports': 4, 'axi_outstanding': 64}, 'KV260_ITER1_K2': {'num_cores': 1, 'phys_k0': 2, 'freq_mhz': 100, 'macs_per_core': 512, 'l1_kb': 256, 'ibuf_a_kb': 4, 'ibuf_b_kb': 2, 'ibuf_each_kb': 2, 'inst_fifo_kb': 4, 'vec_lanes': 16, 'shared_l2_kb': 0, 'axi_data_bits': 128, 'axi_num_ports': 1, 'axi_outstanding': 8}, 'KV260_ITER3A_K4': {'num_cores': 1, 'phys_k0': 4, 'freq_mhz': 200, 'macs_per_core': 1024, 'l1_kb': 256, 'ibuf_a_kb': 4, 'ibuf_b_kb': 2, 'ibuf_each_kb': 2, 'inst_fifo_kb': 4, 'vec_lanes': 16, 'shared_l2_kb': 0, 'axi_data_bits': 128, 'axi_num_ports': 2, 'axi_outstanding': 16}}
