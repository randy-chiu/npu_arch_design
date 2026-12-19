# ==============================================================================
# Edge-AI NPU — KV260 Synthesis, Implementation & Hard Physical Signoff Gate
# Gate: GATE-FPGA-04 (Post-Synth Fail-Fast Assertions #1-#3 + Post-Impl Signoff #4)
#   1) Zero silent XDC 0-match: DSP / L1 BRAM / ACC BRAM / ASYNC_REG match count > 0
#   2) DSP48E2 utilization matches PHYS_K0:
#        - PHYS_K0=2 (Iter-1) : MXU DSP >= 512,  Total DSP <= 60.0% (of 1,248)
#        - PHYS_K0=4 (Iter-3A): MXU DSP >= 1024, Total DSP <= 90.0% (PCOUT->PCIN / Pblock)
#          (or >= 512 & <= 65.0% when KV260_DSP_DUAL_PACK=1)
#   3) Synthesis log has 0 `DSP48E2 register not absorbed` warnings, and L1 (256KB)
#      / ACC (32KB) infer BRAM/URAM without degrading into flip-flop explosion
#   4) Timing (WNS>=0, TNS==0, WHS>=0, THS==0), 0 failed nets, 0 latches,
#      LUT<=70%, BRAM<=75%, URAM<=75% (Debug ILA BRAM<=10%),
#      report_cdc 0 Critical Warning, report_methodology 0 Critical Warning,
#      report_power within KV260 12V/3A thermal/power budget (<=15.0 W, Tj<=85.0 C)
#
# Usage:
#   vivado -mode batch -source fpga/kv260/tcl/synth_impl.tcl
#   KV260_PHYS_K0=4 KV260_ASYNC_CDC=1 vivado -mode batch -source fpga/kv260/tcl/synth_impl.tcl
# ==============================================================================

set script_dir [file dirname [file normalize [info script]]]
set kv260_dir  [file normalize [file join $script_dir ..]]
set proj_name  "npu_kv260_iter1"
set proj_xpr   [file join $kv260_dir build $proj_name ${proj_name}.xpr]
set rpt_dir    [file join $kv260_dir build reports]

# ------------------------------------------------------------------------------
# Configuration (env overrides with Iter-1 Release defaults)
# ------------------------------------------------------------------------------
set phys_k0 2
if {[info exists ::env(KV260_PHYS_K0)] && $::env(KV260_PHYS_K0) ne ""} {
  set phys_k0 [expr {int($::env(KV260_PHYS_K0))}]
}
if {$phys_k0 != 2 && $phys_k0 != 4} {
  error "FATAL: Unsupported KV260_PHYS_K0=$phys_k0 (supported on XCK26: 2 or 4)."
}

set build_mode "release"
if {[info exists ::env(KV260_BUILD_MODE)] && $::env(KV260_BUILD_MODE) ne ""} {
  set build_mode [string tolower $::env(KV260_BUILD_MODE)]
}
if {$build_mode ne "release" && $build_mode ne "debug"} {
  error "FATAL: Invalid KV260_BUILD_MODE='$build_mode' (expected 'release' or 'debug')."
}

set async_cdc 0
if {[info exists ::env(KV260_ASYNC_CDC)] && $::env(KV260_ASYNC_CDC) ne ""} {
  set async_cdc [expr {int($::env(KV260_ASYNC_CDC))}]
}

set dsp_dual_pack 0
if {[info exists ::env(KV260_DSP_DUAL_PACK)] && $::env(KV260_DSP_DUAL_PACK) ne ""} {
  set dsp_dual_pack [expr {int($::env(KV260_DSP_DUAL_PACK))}]
}

# KV260 12V/3A (36W adapter, K26 SOM 25W rail, -2LV-c commercial Tj_max=85C)
set max_power_w 15.0
if {[info exists ::env(KV260_MAX_POWER_W)] && $::env(KV260_MAX_POWER_W) ne ""} {
  set max_power_w [expr {double($::env(KV260_MAX_POWER_W))}]
}
set max_tj_c 85.0
if {[info exists ::env(KV260_MAX_TJ_C)] && $::env(KV260_MAX_TJ_C) ne ""} {
  set max_tj_c [expr {double($::env(KV260_MAX_TJ_C))}]
}

# XCK26-SFVC784-2LV-C physical resource capacities (AMD DS987)
set XCK26_TOTAL_LUT    117120.0
set XCK26_TOTAL_DSP    1248.0
set XCK26_TOTAL_BRAM36 144.0
set XCK26_TOTAL_URAM   64.0

# ------------------------------------------------------------------------------
# Helper Procedures for Hard Assertions
# ------------------------------------------------------------------------------
proc count_cells {filter_expr} {
  return [llength [get_cells -quiet -hier -filter $filter_expr]]
}

proc check_xdc_constraint_matches {async_cdc_cfg} {
  puts "=== GATE-FPGA-04 ASSERTION #1: XDC CONSTRAINT NON-ZERO MATCH AUDIT ==="

  set dsp_match      [count_cells {NAME =~ *u_mxu* && (REF_NAME =~ mac_pe* || ORIG_REF_NAME =~ mac_pe* || NAME =~ *mac_pe* || PRIMITIVE_TYPE =~ ARITHMETIC.DSP.*)}]
  set l1_mem_match   [count_cells {NAME =~ *u_l1_xbar*/*bank_mem*}]
  set acc_mem_match  [count_cells {NAME =~ *u_mxu*/*acc_mem*}]
  set rst_sync_all   [count_cells {IS_SEQUENTIAL && (NAME =~ *rst_core_sync* || NAME =~ *rst_axi_sync*)}]
  set rst_sync_async [count_cells {IS_SEQUENTIAL && ASYNC_REG == TRUE && (NAME =~ *rst_core_sync* || NAME =~ *rst_axi_sync*)}]

  puts "  MXU DSP/mac_pe matched cells : $dsp_match"
  puts "  L1 bank_mem matched cells    : $l1_mem_match"
  puts "  ACC acc_mem matched cells    : $acc_mem_match"
  puts "  Reset sync FFs (total/ASYNC) : $rst_sync_all / $rst_sync_async"

  if {$dsp_match <= 0} {
    error "GATE-FPGA-04 FAIL (Assertion #1): 0 cells matched MXU mac_pe / DSP48E2 constraint! Check XDC & mac_pe hierarchy."
  }
  if {$l1_mem_match <= 0} {
    error "GATE-FPGA-04 FAIL (Assertion #1): 0 cells matched L1 SRAM (*u_l1_xbar*/*bank_mem*) constraint!"
  }
  if {$acc_mem_match <= 0} {
    error "GATE-FPGA-04 FAIL (Assertion #1): 0 cells matched ACC SRAM (*u_mxu*/*acc_mem*) constraint!"
  }
  if {$rst_sync_all < 2 || $rst_sync_async < $rst_sync_all} {
    error "GATE-FPGA-04 FAIL (Assertion #1): Reset synchronizer ASYNC_REG mismatch (total=$rst_sync_all, ASYNC_REG=$rst_sync_async)."
  }

  # Auto-detect async CDC generation OR enforce when KV260_ASYNC_CDC=1
  set cdc_inst_cnt [count_cells {NAME =~ *u_cdc_*}]
  if {$async_cdc_cfg == 1 || $cdc_inst_cnt > 0} {
    set irq_async  [count_cells {IS_SEQUENTIAL && ASYNC_REG == TRUE && NAME =~ *irq_sync_q*}]
    set fifo_async [count_cells {IS_SEQUENTIAL && ASYNC_REG == TRUE && NAME =~ *u_cdc_* && (NAME =~ *rd_gray_sync* || NAME =~ *wr_gray_sync*)}]
    puts "  CDC irq_sync_q ASYNC_REG FFs : $irq_async"
    puts "  CDC gray_sync  ASYNC_REG FFs : $fifo_async"
    if {$irq_async < 2} {
      error "GATE-FPGA-04 FAIL (Assertion #1): Dual-clock mode requires >= 2 ASYNC_REG FFs on irq_sync_q (got $irq_async)."
    }
    if {$fifo_async <= 0} {
      error "GATE-FPGA-04 FAIL (Assertion #1): Dual-clock mode requires > 0 ASYNC_REG FFs in async_fifo_gray (got $fifo_async)."
    }
  } else {
    puts "  CDC mode                     : Single-clock bypass (ASYNC_AXI_CDC=0)"
  }
  puts "PASS (Assertion #1): All key XDC DSP/BRAM/ASYNC_REG constraints matched non-zero objects."
}

proc check_utilization_and_sram {stage phys_k0 build_mode dsp_dual_pack} {
  global XCK26_TOTAL_LUT XCK26_TOTAL_DSP XCK26_TOTAL_BRAM36 XCK26_TOTAL_URAM

  puts "=== GATE-FPGA-04 ASSERTION #2 & #3b ($stage): UTILIZATION, DSP SCALE & ANTI-FF-EXPLOSION ==="

  set total_lut    [count_cells {PRIMITIVE_SUBGROUP == LUT}]
  set total_dsp    [count_cells {PRIMITIVE_TYPE =~ ARITHMETIC.DSP.*}]
  set mxu_dsp      [count_cells {NAME =~ *u_mxu* && PRIMITIVE_TYPE =~ ARITHMETIC.DSP.*}]
  set total_bram36 [count_cells {REF_NAME == RAMB36E2}]
  set total_bram18 [count_cells {REF_NAME == RAMB18E2}]
  set total_uram   [count_cells {REF_NAME == URAM288 || REF_NAME == URAM288_BASE}]
  set total_bram_eq [expr {$total_bram36 + ($total_bram18 / 2.0)}]

  set lut_pct  [expr {100.0 * $total_lut     / $XCK26_TOTAL_LUT}]
  set dsp_pct  [expr {100.0 * $total_dsp     / $XCK26_TOTAL_DSP}]
  set bram_pct [expr {100.0 * $total_bram_eq / $XCK26_TOTAL_BRAM36}]
  set uram_pct [expr {100.0 * $total_uram    / $XCK26_TOTAL_URAM}]

  # Differentiated DSP48E2 thresholds by PHYS_K0 (resolves K0=4 vs legacy 80% conflict)
  if {$phys_k0 == 2} {
    set min_mxu_dsp   512
    set min_total_dsp 512
    set max_dsp_pct   60.0
  } elseif {$dsp_dual_pack == 1} {
    set min_mxu_dsp   512
    set min_total_dsp 512
    set max_dsp_pct   65.0
  } else {
    set min_mxu_dsp   1024
    set min_total_dsp 1024
    set max_dsp_pct   90.0
  }

  puts [format "  LUT       : %d / %.0f (%.1f%%, limit <= 70.0%%)" $total_lut $XCK26_TOTAL_LUT $lut_pct]
  puts [format "  DSP48E2   : total=%d, mxu=%d / %.0f (%.1f%%, PHYS_K0=%d gate: >= %d & <= %.1f%%)" \
        $total_dsp $mxu_dsp $XCK26_TOTAL_DSP $dsp_pct $phys_k0 $min_total_dsp $max_dsp_pct]
  puts [format "  BRAM36 eq : %.1f (36Kb=%d, 18Kb=%d) / %.0f (%.1f%%, limit <= 75.0%%)" \
        $total_bram_eq $total_bram36 $total_bram18 $XCK26_TOTAL_BRAM36 $bram_pct]
  puts [format "  URAM288   : %d / %.0f (%.1f%%, limit <= 75.0%%)" $total_uram $XCK26_TOTAL_URAM $uram_pct]

  if {$mxu_dsp < $min_mxu_dsp || $total_dsp < $min_total_dsp} {
    error "GATE-FPGA-04 FAIL (Assertion #2/$stage): DSP48E2 under-mapped for PHYS_K0=$phys_k0 (mxu_dsp=$mxu_dsp, total_dsp=$total_dsp, required >= $min_total_dsp). Possible soft-LUT multiplier fallback!"
  }
  if {$dsp_pct > $max_dsp_pct} {
    error [format "GATE-FPGA-04 FAIL (Assertion #2/%s): DSP48E2 utilization %.1f%% exceeds PHYS_K0=%d ceiling %.1f%%." \
           $stage $dsp_pct $phys_k0 $max_dsp_pct]
  }
  if {$lut_pct > 70.0} {
    error [format "GATE-FPGA-04 FAIL (Assertion #2/%s): LUT utilization %.1f%% exceeds 70.0%% ceiling." $stage $lut_pct]
  }
  if {$bram_pct > 75.0} {
    error [format "GATE-FPGA-04 FAIL (Assertion #2/%s): BRAM36 utilization %.1f%% exceeds 75.0%% ceiling." $stage $bram_pct]
  }
  if {$uram_pct > 75.0} {
    error [format "GATE-FPGA-04 FAIL (Assertion #2/%s): URAM288 utilization %.1f%% exceeds 75.0%% ceiling." $stage $uram_pct]
  }

  # Anti-FF-Explosion check for L1 (256KB = 64 BRAM36) & ACC (32KB = 16 BRAM36)
  set l1_bram36 [count_cells {NAME =~ *u_l1_xbar* && REF_NAME == RAMB36E2}]
  set l1_bram18 [count_cells {NAME =~ *u_l1_xbar* && REF_NAME == RAMB18E2}]
  set l1_uram   [count_cells {NAME =~ *u_l1_xbar* && (REF_NAME == URAM288 || REF_NAME == URAM288_BASE)}]
  set l1_ff     [count_cells {NAME =~ *u_l1_xbar* && PRIMITIVE_SUBGROUP == FLOP}]
  set l1_bram_eq [expr {$l1_bram36 + ($l1_bram18 / 2.0)}]

  set acc_bram36 [count_cells {NAME =~ *u_mxu*/*u_acc_sram* && REF_NAME == RAMB36E2}]
  set acc_bram18 [count_cells {NAME =~ *u_mxu*/*u_acc_sram* && REF_NAME == RAMB18E2}]
  set acc_uram   [count_cells {NAME =~ *u_mxu*/*u_acc_sram* && (REF_NAME == URAM288 || REF_NAME == URAM288_BASE)}]
  set acc_ff     [count_cells {NAME =~ *u_mxu*/*u_acc_sram* && PRIMITIVE_SUBGROUP == FLOP}]
  set acc_bram_eq [expr {$acc_bram36 + ($acc_bram18 / 2.0)}]

  puts [format "  L1  SRAM  : BRAM36_eq=%.1f, URAM=%d, FF=%d (gate: >=64 BRAM or >=16 URAM, FF<=4096)" \
        $l1_bram_eq $l1_uram $l1_ff]
  puts [format "  ACC SRAM  : BRAM36_eq=%.1f, URAM=%d, FF=%d (gate: >=16 BRAM or >=2 URAM, FF<=4096)" \
        $acc_bram_eq $acc_uram $acc_ff]

  if {($l1_bram_eq < 64.0 && $l1_uram < 16) || $l1_ff > 4096} {
    error "GATE-FPGA-04 FAIL (Assertion #3/$stage): L1 256KB SRAM failed BRAM/URAM inference or exploded to FFs (BRAM36_eq=$l1_bram_eq, URAM=$l1_uram, FF=$l1_ff)."
  }
  if {($acc_bram_eq < 16.0 && $acc_uram < 2) || $acc_ff > 4096} {
    error "GATE-FPGA-04 FAIL (Assertion #3/$stage): ACC 32KB SRAM failed BRAM/URAM inference or exploded to FFs (BRAM36_eq=$acc_bram_eq, URAM=$acc_uram, FF=$acc_ff)."
  }

  # Debug build ILA BRAM budget cap (<= 10.0% of XCK26 144 BRAM36)
  if {$build_mode eq "debug"} {
    set ila_b36 [count_cells {NAME =~ *system_ila* && REF_NAME == RAMB36E2}]
    set ila_b18 [count_cells {NAME =~ *system_ila* && REF_NAME == RAMB18E2}]
    set ila_bram_eq [expr {$ila_b36 + ($ila_b18 / 2.0)}]
    set ila_pct [expr {100.0 * $ila_bram_eq / $XCK26_TOTAL_BRAM36}]
    puts [format "  Debug ILA : BRAM36_eq=%.1f (%.1f%%, limit <= 10.0%%)" $ila_bram_eq $ila_pct]
    if {$ila_pct > 10.0} {
      error [format "GATE-FPGA-04 FAIL (Debug ILA/%s): ILA BRAM usage %.1f%% exceeds 10.0%% cap." $stage $ila_pct]
    }
  }
  puts "PASS (Assertion #2 & #3b/$stage): DSP scaling, resource ceilings & SRAM inference clean."
}

proc check_synth_dsp_register_absorption {synth_log_path} {
  puts "=== GATE-FPGA-04 ASSERTION #3a: SYNTHESIS LOG DSP48E2 REGISTER ABSORPTION AUDIT ==="
  if {![file exists $synth_log_path]} {
    error "GATE-FPGA-04 FAIL (Assertion #3): Synthesis log not found at $synth_log_path."
  }
  set fp [open $synth_log_path r]
  set bad_lines [list]
  while {[gets $fp line] >= 0} {
    if {[regexp -nocase {(dsp48[e0-9]*.*register.*not absorbed|register.*not absorbed.*dsp48|not absorbed into dsp|cannot be absorbed into dsp|dsp48.*not absorbed)} $line]} {
      lappend bad_lines $line
    }
  }
  close $fp

  set bad_cnt [llength $bad_lines]
  puts "  DSP48E2 register-not-absorbed warnings : $bad_cnt (limit == 0)"
  if {$bad_cnt > 0} {
    set preview_idx 0
    foreach bl $bad_lines {
      puts "    OFFENDING LOG: $bl"
      incr preview_idx
      if {$preview_idx >= 10} { break }
    }
    error "GATE-FPGA-04 FAIL (Assertion #3): Found $bad_cnt 'DSP48E2 register not absorbed' warnings in $synth_log_path! Check mac_pe.sv sync/no-reset pipeline registers."
  }
  puts "PASS (Assertion #3a): 0 'DSP48E2 register not absorbed' warnings in synthesis log."
}

proc check_cdc_methodology_power {cdc_rpt meth_rpt pwr_rpt max_power_w max_tj_c} {
  puts "=== GATE-FPGA-04 ASSERTION #4: CDC, METHODOLOGY & POWER/THERMAL SIGNOFF ==="

  # 4a. report_cdc: 0 Critical Warning / Critical rule violations
  if {![file exists $cdc_rpt]} {
    error "GATE-FPGA-04 FAIL (Assertion #4): CDC report missing at $cdc_rpt."
  }
  set cdc_crit_lines [list]
  set fp [open $cdc_rpt r]
  while {[gets $fp line] >= 0} {
    if {[regexp -nocase {^\|\s*CDC-[0-9]+\s*\|\s*Critical(?:\s|\|)} $line] ||
        [regexp -nocase {CRITICAL WARNING:} $line]} {
      lappend cdc_crit_lines $line
    }
  }
  close $fp
  set cdc_crit_cnt [llength $cdc_crit_lines]
  puts "  report_cdc Critical Warnings         : $cdc_crit_cnt (limit == 0)"
  if {$cdc_crit_cnt > 0} {
    foreach cl [lrange $cdc_crit_lines 0 9] { puts "    CDC CRITICAL: $cl" }
    error "GATE-FPGA-04 FAIL (Assertion #4): report_cdc reported $cdc_crit_cnt Critical Warning(s) in $cdc_rpt."
  }

  # 4b. report_methodology: 0 Critical Warning rules
  if {![file exists $meth_rpt]} {
    error "GATE-FPGA-04 FAIL (Assertion #4): Methodology report missing at $meth_rpt."
  }
  set meth_crit_lines [list]
  set fp [open $meth_rpt r]
  while {[gets $fp line] >= 0} {
    if {[regexp -nocase {^\|\s*[A-Z0-9_-]+\s*\|\s*Critical Warning(?:\s|\|)} $line] ||
        [regexp -nocase {CRITICAL WARNING:} $line]} {
      lappend meth_crit_lines $line
    }
  }
  close $fp
  set meth_crit_cnt [llength $meth_crit_lines]
  puts "  report_methodology Critical Warnings : $meth_crit_cnt (limit == 0)"
  if {$meth_crit_cnt > 0} {
    foreach ml [lrange $meth_crit_lines 0 9] { puts "    METH CRITICAL: $ml" }
    error "GATE-FPGA-04 FAIL (Assertion #4): report_methodology reported $meth_crit_cnt Critical Warning(s) in $meth_rpt."
  }

  # 4c. report_power: KV260 12V/3A (36W adapter / K26 SOM 25W rail / -2LV-c Tj<=85C)
  if {![file exists $pwr_rpt]} {
    error "GATE-FPGA-04 FAIL (Assertion #4): Power report missing at $pwr_rpt."
  }
  set total_pwr -1.0
  set junc_temp -1.0
  set fp [open $pwr_rpt r]
  while {[gets $fp line] >= 0} {
    if {[regexp {\|\s*Total On-Chip Power \(W\)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|} $line -> val]} {
      set total_pwr [expr {double($val)}]
    }
    if {[regexp {\|\s*Junction Temperature \(C\)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|} $line -> val]} {
      set junc_temp [expr {double($val)}]
    }
  }
  close $fp

  if {$total_pwr < 0.0 || $junc_temp < 0.0} {
    error "GATE-FPGA-04 FAIL (Assertion #4): Could not parse Total On-Chip Power / Junction Temperature from $pwr_rpt."
  }
  puts [format "  Total On-Chip Power                  : %.3f W (limit <= %.1f W for KV260 12V/3A)" $total_pwr $max_power_w]
  puts [format "  Junction Temperature (Tj)            : %.1f C (limit <= %.1f C for XCK26 -2LV-c)" $junc_temp $max_tj_c]

  if {$total_pwr > $max_power_w} {
    error [format "GATE-FPGA-04 FAIL (Assertion #4): On-chip power %.3f W exceeds KV260 thermal/power budget %.1f W." $total_pwr $max_power_w]
  }
  if {$junc_temp > $max_tj_c} {
    error [format "GATE-FPGA-04 FAIL (Assertion #4): Junction temperature %.1f C exceeds XCK26 commercial limit %.1f C." $junc_temp $max_tj_c]
  }
  puts "PASS (Assertion #4): CDC, Methodology & KV260 Power/Thermal signoff clean."
}

# ==============================================================================
# Main Flow: Synthesis -> Post-Synth Hard Gates -> Implementation -> Signoff
# ==============================================================================
file mkdir $rpt_dir
open_project $proj_xpr

# 1. Run Synthesis
reset_run synth_1
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
  error "FATAL: Synthesis failed."
}

# 1b. Post-Synthesis Fail-Fast Hard Gate Audit (Assertions #1, #2, #3)
open_run synth_1
report_utilization -file [file join $rpt_dir synth_utilization.rpt]
report_utilization -hierarchical -file [file join $rpt_dir synth_utilization_hier.rpt]

set synth_latches [llength [all_latches]]
if {$synth_latches != 0} {
  error "GATE-FPGA-04 FAIL (Post-Synth): Inferred latches detected = $synth_latches."
}

check_xdc_constraint_matches $async_cdc
check_utilization_and_sram "SYNTH" $phys_k0 $build_mode $dsp_dual_pack
set synth_log [file join $kv260_dir build $proj_name ${proj_name}.runs synth_1 runme.log]
check_synth_dsp_register_absorption $synth_log
close_design

# 2. Run Implementation through Bitstream
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
  error "FATAL: Implementation or write_bitstream failed."
}

# 3. Open Implemented Design & Generate Full Signoff Reports
open_run impl_1
set timing_rpt [file join $rpt_dir timing_summary.rpt]
set util_rpt   [file join $rpt_dir utilization.rpt]
set util_hier  [file join $rpt_dir utilization_hier.rpt]
set cdc_rpt    [file join $rpt_dir cdc.rpt]
set meth_rpt   [file join $rpt_dir methodology.rpt]
set pwr_rpt    [file join $rpt_dir power.rpt]
set drc_rpt    [file join $rpt_dir drc.rpt]

report_timing_summary -delay_type min_max -report_unconstrained -check_timing_verbose \
  -max_paths 10 -file $timing_rpt
report_utilization -hierarchical -file $util_hier
report_utilization -file $util_rpt
report_cdc -details -file $cdc_rpt
report_methodology -file $meth_rpt
report_power -file $pwr_rpt
report_drc -file $drc_rpt

# 4. Post-Implementation Timing, Routing, Latch, Utilization & Assertion #4 Signoff
set wns [get_property STATS.WNS [get_runs impl_1]]
set tns [get_property STATS.TNS [get_runs impl_1]]
set whs [get_property STATS.WHS [get_runs impl_1]]
set ths [get_property STATS.THS [get_runs impl_1]]
set failed_nets [get_property STATS.FAILED_NETS [get_runs impl_1]]
set latches [llength [all_latches]]

puts "=== KV260 GATE-FPGA-04 POST-IMPL SIGNOFF METRICS ==="
puts "  BUILD_MODE  = $build_mode (PHYS_K0=$phys_k0, ASYNC_AXI_CDC=$async_cdc)"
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

check_utilization_and_sram "IMPL" $phys_k0 $build_mode $dsp_dual_pack
check_cdc_methodology_power $cdc_rpt $meth_rpt $pwr_rpt $max_power_w $max_tj_c

puts "GATE-FPGA-04 PASS: Timing, DSP/BRAM utilization, XDC match, CDC, Methodology & Power signoff 100% clean."
