# ==============================================================================
# Edge-AI NPU Iter-1 — Export KV260 xmutil Package (.bit.bin + .dtbo + shell.json)
# Usage: vivado -mode batch -source fpga/kv260/tcl/export_pkg.tcl
# ==============================================================================

set script_dir [file dirname [file normalize [info script]]]
set kv260_dir  [file normalize [file join $script_dir ..]]
set proj_name  "npu_kv260_iter1"
set proj_xpr   [file join $kv260_dir build $proj_name ${proj_name}.xpr]
set pkg_dir    [file join $kv260_dir build pkg $proj_name]

if {[info exists ::env(KV260_BUILD_MODE)] && [string tolower $::env(KV260_BUILD_MODE)] eq "debug"} {
  puts "WARN: Exporting DEBUG build (with system_ila). Do NOT use for Release timing/PPA signoff."
}

file mkdir $pkg_dir
open_project $proj_xpr

set bit_file [file join $kv260_dir build $proj_name ${proj_name}.runs impl_1 kv260_npu_bd_wrapper.bit]
if {![file exists $bit_file]} {
  error "FATAL: Bitstream not found at $bit_file. Run synth_impl.tcl first."
}

# 1. Export XSA hardware platform
write_hw_platform -fixed -include_bit -force \
  -file [file join $pkg_dir ${proj_name}.xsa]

# 2. Generate .bit.bin via bootgen (ZynqMP FPGA Manager format)
set bif_file [file join $pkg_dir ${proj_name}.bif]
set fp [open $bif_file w]
puts $fp "all:"
puts $fp "{"
puts $fp "  \[destination_device = pl\] $bit_file"
puts $fp "}"
close $fp

if {[catch {exec bootgen -arch zynqmp -image $bif_file -w -process_bitstream bin} err]} {
  puts "WARN: bootgen failed or unavailable ($err). Copy .bit and run bootgen on target/host."
} else {
  set gen_bin "${bit_file}.bin"
  if {[file exists $gen_bin]} {
    file copy -force $gen_bin [file join $pkg_dir ${proj_name}.bit.bin]
  }
}

# 3. Compile Device Tree Overlay (.dtsi -> .dtbo)
set dtsi_file [file join $kv260_dir dts npu_kv260.dtsi]
set dtbo_file [file join $pkg_dir ${proj_name}.dtbo]
if {[catch {exec dtc -@ -O dtb -o $dtbo_file $dtsi_file} err]} {
  puts "WARN: dtc failed or unavailable ($err). Compile $dtsi_file manually with dtc -@."
}

# 4. Copy Kria xmutil manifest
file copy -force [file join $kv260_dir dts shell.json] [file join $pkg_dir shell.json]

puts "INFO: Exported KV260 package directory: $pkg_dir"
puts "      Deploy to KV260: sudo cp -r $pkg_dir /lib/firmware/xilinx/"
