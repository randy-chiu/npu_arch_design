# ==============================================================================
# Edge-AI NPU — AMD Kria KV260 (XCK26) Timing & Physical Constraints
# Target SKUs (SSOT: arch/configs/npu_sku_params.jsonc):
#   - Iter-1  (default) : KV260_ITER1_K2  (PHYS_K0=2, 100 MHz Single Clock, ASYNC_AXI_CDC=0)
#   - Iter-3A (template): KV260_ITER3A_K4 (PHYS_K0=4, 150-200 MHz Dual Clock, ASYNC_AXI_CDC=1)
#
# ZERO SILENT -quiet POLICY (npu-hw-rtl-physical Skill §3.1):
#   Bare `get_cells -quiet` is strictly FORBIDDEN in XDC because a 0-match typo
#   silently disables physical placement/DSP/BRAM/CDC directives without error.
#   Every active directive below omits `-quiet`, AND `fpga/kv260/tcl/synth_impl.tcl`
#   explicitly asserts non-zero cell match counts after synthesis (Assertion #1).
# ==============================================================================

# 1. Primary 100 MHz clock (auto-derived from ZynqMP pl_clk0 in full BD;
#    uncomment ONLY for Out-of-Context standalone synthesis of npu_kv260_top)
# create_clock -period 10.000 -name ap_clk [get_ports ap_clk]

# 2. Reset & CDC Synchronizer ASYNC_REG Placement
#    RTL already carries (* ASYNC_REG = "TRUE" *) on:
#      - rtl/soc_top/npu_top.sv        : rst_core_sync0/1_q, rst_axi_sync0/1_q, irq_sync_q[1:0]
#      - rtl/soc_top/async_fifo_gray.sv: rd_gray_sync1/2_q, wr_gray_sync1/2_q
#    Single combined rule (no `-quiet`): matches reset sync FFs in Iter-1
#    (ASYNC_AXI_CDC=0) and additionally covers irq_sync_q + all 10 async_fifo_gray
#    Gray-code synchronizers when ASYNC_AXI_CDC=1. Per-group match counts are
#    independently asserted in `fpga/kv260/tcl/synth_impl.tcl` (Assertion #1).
set_property ASYNC_REG TRUE [get_cells -hier -filter {IS_SEQUENTIAL && (NAME =~ *rst_core_sync* || NAME =~ *rst_axi_sync* || NAME =~ *irq_sync_q* || NAME =~ *u_cdc_*/*rd_gray_sync* || NAME =~ *u_cdc_*/*wr_gray_sync*)}]

# 3. Explicit On-Chip SRAM & 3-Stage MAC PE DSP48E2 Mapping Directives
#    - L1 Scratchpad (256 KB = 16 x 512x256b = 64x RAMB36E2):
#      RTL `rtl/l1_xbar/sp_sram_512x256.sv` carries (* ram_style = "block" *) on `bank_mem`.
#    - Dual-Bank ACC (32 KB = 2 x 256x512b = 16x RAMB36E2):
#      RTL `rtl/mxu/acc_dual_bank_32kb.sv` carries (* ram_style = "block" *) on `acc_mem_b0/b1`.
#    - MXU 3-Stage MAC PE Array (PHYS_K0=2 -> 512x DSP48E2, PHYS_K0=4 -> 1024x DSP48E2):
#      Replaces obsolete non-matching `*u_mxu*/*mac_prod*` pattern.
#      RTL 3-stage leaf module `rtl/mxu/mac_pe.sv` (`mac_pe`: AREG/BREG -> MREG -> PREG)
#      already carries (* use_dsp = "yes" *); this XDC rule locks both pre-map `mac_pe`
#      instances and post-synth `DSP48E2` cells under `u_mxu` without `-quiet`.
set_property RAM_STYLE BLOCK [get_cells -hier -filter {NAME =~ *u_l1_xbar*/*bank_mem*}]
set_property RAM_STYLE BLOCK [get_cells -hier -filter {NAME =~ *u_mxu*/*acc_mem*}]
set_property USE_DSP   YES   [get_cells -hier -filter {NAME =~ *u_mxu* && (REF_NAME =~ mac_pe* || ORIG_REF_NAME =~ mac_pe* || NAME =~ *mac_pe* || PRIMITIVE_TYPE =~ ARITHMETIC.DSP.*)}]

# 4. Iter-3A Dual-Clock CDC Template (ACTIVE ONLY when ASYNC_AXI_CDC=1)
#    --------------------------------------------------------------------------
#    CRITICAL WARNING: NEVER use `set_false_path` or `set_clock_groups -asynchronous`
#    on `async_fifo_gray` Gray-code pointer crossings!
#    `set_false_path` removes the datapath delay/skew bound and allows multi-bit
#    Gray-code bits to arrive across different destination clock edges, silently
#    corrupting FIFO full/empty pointers on silicon.
#    ALWAYS use `set_max_delay -datapath_only` (bounded by <= min(T_clk_core, T_clk_axi),
#    e.g. 5.000 ns for 200 MHz clk_core / 100-150 MHz clk_axi) plus `set_bus_skew`.
#    --------------------------------------------------------------------------
#    Note: `rtl/soc_top/async_fifo_gray.sv` carries (* ram_style = "distributed" *)
#    on `mem` and (* ASYNC_REG = "TRUE" *) on `rd_gray_sync1/2_q` & `wr_gray_sync1/2_q`.
#
#    Uncomment the block below when building Iter-3A dual-clock (ASYNC_AXI_CDC=1):
# set_property RAM_STYLE DISTRIBUTED [get_cells -hier -filter {NAME =~ *u_cdc_*/*mem*}]
# set_max_delay -datapath_only -from [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ *u_cdc_*/*wr_gray_q*}] \
#                              -to   [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ *u_cdc_*/*wr_gray_sync1_q*}] 5.000
# set_max_delay -datapath_only -from [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ *u_cdc_*/*rd_gray_q*}] \
#                              -to   [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ *u_cdc_*/*rd_gray_sync1_q*}] 5.000
# set_bus_skew                 -from [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ *u_cdc_*/*wr_gray_q*}] \
#                              -to   [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ *u_cdc_*/*wr_gray_sync1_q*}] 4.500
# set_bus_skew                 -from [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ *u_cdc_*/*rd_gray_q*}] \
#                              -to   [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ *u_cdc_*/*rd_gray_sync1_q*}] 4.500
# set_max_delay -datapath_only -from [get_clocks clk_core] \
#                              -to   [get_cells -hier -filter {IS_SEQUENTIAL && NAME =~ *irq_sync_q_reg[0]*}] 5.000
# set_max_delay -datapath_only -from [get_clocks clk_core] -to [get_clocks clk_axi] 5.000
# set_max_delay -datapath_only -from [get_clocks clk_axi]  -to [get_clocks clk_core] 5.000
