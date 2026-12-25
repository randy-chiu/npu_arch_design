# ==============================================================================
# Edge-AI NPU — AMD Kria KV260 (XCK26) Headless Vivado Block Design
# Target SKU SSOT:
#   - Iter-1  (default): KV260_ITER1_K2  (PHYS_K0=2, 256KB L1, 128b HP0 @ 100 MHz, ASYNC_AXI_CDC=0)
#   - Iter-3A (opt)    : KV260_ITER3A_K4 (PHYS_K0=4, 256KB L1, 2x128b HP0+HP1 @ 150-200 MHz, ASYNC_AXI_CDC=1)
# Build Modes (env KV260_BUILD_MODE):
#   - release (default): Zero ILA overhead, clean timing closure (100/200 MHz)
#   - debug            : Inserts system_ila (1024-deep, BRAM <= 10% of XCK26) on AXI4/AXIL/IRQ
# Usage:
#   vivado -mode batch -source fpga/kv260/tcl/create_bd.tcl
#   KV260_BUILD_MODE=debug vivado -mode batch -source fpga/kv260/tcl/create_bd.tcl
# ==============================================================================

set script_dir [file dirname [file normalize [info script]]]
set kv260_dir  [file normalize [file join $script_dir ..]]
set repo_root  [file normalize [file join $kv260_dir ../..]]
set proj_name  "npu_kv260_iter1"
set build_dir  [file join $kv260_dir build]
set rtl_dir    [file join $repo_root rtl]

set build_mode "release"
if {[info exists ::env(KV260_BUILD_MODE)] && $::env(KV260_BUILD_MODE) ne ""} {
  set build_mode [string tolower $::env(KV260_BUILD_MODE)]
}
if {$build_mode ne "release" && $build_mode ne "debug"} {
  error "FATAL: Invalid KV260_BUILD_MODE='$build_mode' (expected 'release' or 'debug')."
}

puts "INFO: Creating KV260 Vivado project '$proj_name' (BUILD_MODE=$build_mode)"
file mkdir $build_dir

# 1. Create Vivado project targeting Kria K26 SOM (XCK26)
create_project $proj_name [file join $build_dir $proj_name] -part xck26-sfvc784-2LV-c -force
if {[llength [get_board_parts -quiet *kv260*]] > 0} {
  set_property board_part [lindex [get_board_parts -quiet *kv260*] 0] [current_project]
}

# 2. Import 100% single-source RTL (shared with Verilator / Yosys / ASIC)
set rtl_files [list \
  [file join $rtl_dir include npu_isa_v1.svh] \
  [file join $rtl_dir include npu_sku_params.svh] \
  [file join $rtl_dir common npu_p1_pkg.sv] \
  [file join $rtl_dir global_csu global_csu.sv] \
  [file join $rtl_dir l1_xbar sp_sram_512x256.sv] \
  [file join $rtl_dir l1_xbar l1_xbar.sv] \
  [file join $rtl_dir core_frontend scalar_rf_256x32.sv] \
  [file join $rtl_dir core_frontend core_frontend.sv] \
  [file join $rtl_dir tma axi4_4kb_splitter.sv] \
  [file join $rtl_dir tma tma_top.sv] \
  [file join $rtl_dir mxu acc_dual_bank_32kb.sv] \
  [file join $rtl_dir mxu ibuf_a_diag_8x256b.sv] \
]

# Include 3-stage DSP48E2 leaf module rtl/mxu/mac_pe.sv (AREG/BREG -> MREG -> PREG)
set mac_pe_sv [file join $rtl_dir mxu mac_pe.sv]
if {[file exists $mac_pe_sv]} {
  lappend rtl_files $mac_pe_sv
  puts "INFO: Imported 3-stage DSP48E2 leaf module: $mac_pe_sv"
} else {
  puts "WARN: $mac_pe_sv not found; proceeding with existing mxu_top.sv hierarchy."
}

lappend rtl_files \
  [file join $rtl_dir mxu mxu_top.sv] \
  [file join $rtl_dir ppu ppu_top.sv] \
  [file join $rtl_dir vector vector_top.sv] \
  [file join $rtl_dir soc_top async_fifo_gray.sv] \
  [file join $rtl_dir soc_top npu_top.sv] \
  [file join $rtl_dir soc_top npu_kv260_top.sv]

add_files -fileset sources_1 $rtl_files
set_property include_dirs [list \
  [file join $rtl_dir include] \
  [file join $rtl_dir common] \
] [current_fileset]
set_property verilog_define {FPGA_VIVADO=1} [current_fileset]

# Import timing & physical constraints (zero bare `-quiet` policy)
add_files -fileset constrs_1 [file join $kv260_dir xdc kv260_iter1.xdc]

update_compile_order -fileset sources_1

# 3. Create Block Design: ZynqMP PS + SmartConnects + npu_kv260_top
create_bd_design "kv260_npu_bd"

# 3a. Zynq UltraScale+ MPSoC (100 MHz PL0, HPM0 32b AXIL, HP0 128b AXI4, IRQ0[0]=SPI 89)
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 ps_e
if {[get_property board_part [current_project]] ne ""} {
  apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} [get_bd_cells ps_e]
}
set_property -dict [list \
  CONFIG.PSU__USE__M_AXI_GP0 {1} \
  CONFIG.PSU__MAXIGP0__DATA_WIDTH {32} \
  CONFIG.PSU__USE__M_AXI_GP1 {0} \
  CONFIG.PSU__USE__M_AXI_GP2 {0} \
  CONFIG.PSU__USE__S_AXI_GP2 {1} \
  CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
  CONFIG.PSU__USE__IRQ0 {1} \
  CONFIG.PSU__FPGA_PL0_ENABLE {1} \
  CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
] [get_bd_cells ps_e]

# 3b. Processor System Reset (100 MHz single synchronous domain for Iter-1)
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps_100m

# 3c. Control-plane AXI SmartConnect (HPM0 AXI4 -> 32b AXI4-Lite @ 0xA000_0000 64KB)
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_ctrl
set_property -dict [list \
  CONFIG.NUM_SI {1} \
  CONFIG.NUM_MI {1} \
] [get_bd_cells smc_ctrl]

# 3d. Data-plane AXI SmartConnect (npu m_axi 128b/48b -> HP0_FPD, outstanding=8)
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_dma
set_property -dict [list \
  CONFIG.NUM_SI {1} \
  CONFIG.NUM_MI {1} \
] [get_bd_cells smc_dma]

# 3e. NPU KV260 RTL Module Reference (PHYS_K0=2, AXI_DATA_W=128, ASYNC_AXI_CDC=0)
create_bd_cell -type module -reference npu_kv260_top npu_kv260_0

# 4. Wire Clocks, Resets, AXI Interfaces, and IRQ
connect_bd_net [get_bd_pins ps_e/pl_clk0] \
  [get_bd_pins ps_e/maxihpm0_fpd_aclk] \
  [get_bd_pins ps_e/saxihp0_fpd_aclk] \
  [get_bd_pins rst_ps_100m/slowest_sync_clk] \
  [get_bd_pins smc_ctrl/aclk] \
  [get_bd_pins smc_dma/aclk] \
  [get_bd_pins npu_kv260_0/ap_clk]

connect_bd_net [get_bd_pins ps_e/pl_resetn0] [get_bd_pins rst_ps_100m/ext_reset_in]
connect_bd_net [get_bd_pins rst_ps_100m/peripheral_aresetn] \
  [get_bd_pins smc_ctrl/aresetn] \
  [get_bd_pins smc_dma/aresetn] \
  [get_bd_pins npu_kv260_0/ap_rst_n]

# Control plane: PS HPM0_FPD -> smc_ctrl -> npu_kv260_0/s_axil
connect_bd_intf_net [get_bd_intf_pins ps_e/M_AXI_HPM0_FPD] [get_bd_intf_pins smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M00_AXI]    [get_bd_intf_pins npu_kv260_0/s_axil]

# Data plane: npu_kv260_0/m_axi -> smc_dma -> PS S_AXI_HP0_FPD
connect_bd_intf_net [get_bd_intf_pins npu_kv260_0/m_axi] [get_bd_intf_pins smc_dma/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_dma/M00_AXI]   [get_bd_intf_pins ps_e/S_AXI_HP0_FPD]

# Interrupt: npu_kv260_0/irq_out -> GIC SPI 89 (pl_ps_irq0[0])
connect_bd_net [get_bd_pins npu_kv260_0/irq_out] [get_bd_pins ps_e/pl_ps_irq0]

# 4b. Optional Debug Build Instrumentation (strictly separated from Release Build;
#     ILA sample depth capped at 1024 to enforce ILA BRAM <= 10% of XCK26 144 BRAM36)
if {$build_mode eq "debug"} {
  puts "INFO: Inserting Debug Build system_ila (depth=1024, BRAM budget <= 10%)"
  create_bd_cell -type ip -vlnv xilinx.com:ip:system_ila:1.1 u_system_ila
  set_property -dict [list \
    CONFIG.C_MON_TYPE {MIX} \
    CONFIG.C_NUM_MONITOR_SLOTS {2} \
    CONFIG.C_NUM_OF_PROBES {1} \
    CONFIG.C_DATA_DEPTH {1024} \
    CONFIG.C_SLOT_0_INTF_TYPE {xilinx.com:interface:aximm_rtl:1.0} \
    CONFIG.C_SLOT_1_INTF_TYPE {xilinx.com:interface:aximm_rtl:1.0} \
  ] [get_bd_cells u_system_ila]
  connect_bd_net [get_bd_pins ps_e/pl_clk0] [get_bd_pins u_system_ila/clk]
  connect_bd_net [get_bd_pins rst_ps_100m/peripheral_aresetn] [get_bd_pins u_system_ila/resetn]
  connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M00_AXI] [get_bd_intf_pins u_system_ila/SLOT_0_AXI]
  connect_bd_intf_net [get_bd_intf_pins npu_kv260_0/m_axi] [get_bd_intf_pins u_system_ila/SLOT_1_AXI]
  connect_bd_net [get_bd_pins npu_kv260_0/irq_out] [get_bd_pins u_system_ila/probe0]
}

# 5. Address Map Assignment (MMIO 0xA000_0000 64KB + DDR LOW 2GB + DDR HIGH 2GB)
assign_bd_address -target_address_space /ps_e/Data \
  [get_bd_addr_segs npu_kv260_0/s_axil/reg0] -offset 0xA0000000 -range 64K

assign_bd_address -target_address_space /npu_kv260_0/m_axi \
  [get_bd_addr_segs ps_e/SAXIGP2/HP0_DDR_LOW] -offset 0x00000000 -range 2G

if {[llength [get_bd_addr_segs -quiet ps_e/SAXIGP2/HP0_DDR_HIGH]] > 0} {
  assign_bd_address -target_address_space /npu_kv260_0/m_axi \
    [get_bd_addr_segs ps_e/SAXIGP2/HP0_DDR_HIGH] -offset 0x000800000000 -range 2G
}

validate_bd_design
save_bd_design

# 6. Generate HDL Wrapper and set as top
set bd_file [get_files kv260_npu_bd.bd]
make_wrapper -files $bd_file -top
add_files -norecurse [file join $build_dir $proj_name ${proj_name}.gen sources_1 bd kv260_npu_bd hdl kv260_npu_bd_wrapper.v]
set_property top kv260_npu_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1

puts "INFO: KV260 Block Design created and validated successfully (BUILD_MODE=$build_mode)."
