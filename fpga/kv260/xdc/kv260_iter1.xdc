# ==============================================================================
# Edge-AI NPU Iter-1 — KV260 (XCK26) Timing & Physical Constraints
# Target SKU SSOT: KV260_ITER1_K2 (100.0 MHz Single Clock, ASYNC_AXI_CDC=0)
# ==============================================================================

# 1. Primary 100 MHz clock (auto-derived from ZynqMP pl_clk0 in full BD;
#    uncomment for Out-of-Context standalone synthesis of npu_kv260_top)
# create_clock -period 10.000 -name ap_clk [get_ports ap_clk]

# 2. Reset Synchronizer ASYNC_REG placement (prevent metastability chain splitting)
set_property ASYNC_REG TRUE [get_cells -quiet -hier -filter {NAME =~ *rst_core_sync* || NAME =~ *rst_axi_sync*}]
set_property ASYNC_REG TRUE [get_cells -quiet -hier -filter {NAME =~ *u_cdc_*/*sync*}]

# 3. Explicit Memory & DSP Mapping Directives (64x BRAM36 L1 + 16x BRAM36 ACC + 512x DSP48E2)
set_property RAM_STYLE BLOCK [get_cells -quiet -hier -filter {NAME =~ *u_l1_xbar*/*mem_reg*}]
set_property RAM_STYLE BLOCK [get_cells -quiet -hier -filter {NAME =~ *u_mxu*/*acc_mem*}]
set_property USE_DSP YES     [get_cells -quiet -hier -filter {NAME =~ *u_mxu*/*mac_prod*}]

# 4. Iter-3A Dual-Clock CDC Template (ASYNC_AXI_CDC=1; inactive in Iter-1 single-clock mode)
# set_max_delay -datapath_only -from [get_clocks clk_core] -to [get_clocks clk_axi] 5.000
# set_max_delay -datapath_only -from [get_clocks clk_axi]  -to [get_clocks clk_core] 5.000
