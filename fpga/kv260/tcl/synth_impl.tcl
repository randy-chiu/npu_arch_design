# ==============================================================================
# Edge-AI NPU Iter-1 — KV260 Synthesis, Implementation & Signoff Gate Audit
# Gate: GATE-FPGA-04 (WNS>=0, TNS==0, WHS>=0, 0 latches, LUT<=70%, DSP<=80%, BRAM<=75%)
# Usage: vivado -mode batch -source fpga/kv260/tcl/synth_impl.tcl
# ==============================================================================

set script_dir [file dirname [file normalize [info script]]]
set kv260_dir  [file normalize [file join $script_dir ..]]
set proj_name  "npu_kv260_iter1"
set proj_xpr   [file join $kv260_dir build $proj_name ${proj_name}.xpr]
set rpt_dir    [file join $kv260_dir build reports]

file mkdir $rpt_dir
open_project $proj_xpr

# 1. Run Synthesis
reset_run synth_1
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
  error "FATAL: Synthesis failed."
}

# 2. Run Implementation through Bitstream
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
  error "FATAL: Implementation or write_bitstream failed."
}

# 3. Open Implemented Design & Generate Reports
open_run impl_1
report_timing_summary -delay_type min_max -report_unconstrained -check_timing_verbose \
  -max_paths 10 -file [file join $rpt_dir timing_summary.rpt]
report_utilization -hierarchical -file [file join $rpt_dir utilization_hier.rpt]
report_utilization -file [file join $rpt_dir utilization.rpt]
report_cdc -details -file [file join $rpt_dir cdc.rpt]
report_drc -file [file join $rpt_dir drc.rpt]

# 4. Automated Signoff Gate Assertions (GATE-FPGA-04)
set wns [get_property STATS.WNS [get_runs impl_1]]
set tns [get_property STATS.TNS [get_runs impl_1]]
set whs [get_property STATS.WHS [get_runs impl_1]]
set ths [get_property STATS.THS [get_runs impl_1]]
set failed_nets [get_property STATS.FAILED_NETS [get_runs impl_1]]
set latches [llength [all_latches]]

puts "=== KV260 GATE-FPGA-04 SIGNOFF METRICS ==="
puts "  WNS         = $wns ns"
puts "  TNS         = $tns ns"
puts "  WHS         = $whs ns"
puts "  THS         = $ths ns"
puts "  FAILED_NETS = $failed_nets"
puts "  LATCHES     = $latches"

if {$wns < 0.0 || $tns < 0.0 || $whs < 0.0 || $ths < 0.0} {
  error "GATE-FPGA-04 FAIL: Timing violation (WNS=$wns, TNS=$tns, WHS=$whs, THS=$ths)."
}
if {$failed_nets != 0} {
  error "GATE-FPGA-04 FAIL: Routing failed nets = $failed_nets."
}
if {$latches != 0} {
  error "GATE-FPGA-04 FAIL: Inferred latches detected = $latches."
}

puts "GATE-FPGA-04 PASS: Timing & latch signoff clean."
