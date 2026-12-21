// Scalar Register File S0..S255 (1 KB, 256 x 32-bit, Compiled RF / LUTRAM Macro Wrapper)
// Hardwired RO slots: S0=0, S1=CORE_ID(0), S2=NUM_CORES(1), S3=CYCLE_LO
// Design-Doc: rtl/docs/2.1a_frontend_csu_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.3, §2.0, §3.2, §4.3, §5.4
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
module scalar_rf_256x32 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] perf_cycle_lo_i,

    // Write Port 0 (Frontend MOVI)
    input  logic        wr0_en,
    input  logic [7:0]  wr0_idx,
    input  logic [31:0] wr0_data,

    // Write Port 1 (VEC 1-lane scalar writeback)
    input  logic        wr1_en,
    input  logic [7:0]  wr1_idx,
    input  logic [31:0] wr1_data,

    // Read Port 0 (Frontend LOOP_BEGIN dyn_sreg)
    input  logic [7:0]  rd0_idx,
    output logic [31:0] rd0_data,

    // Read Port 1 & 2 (VEC scalar operands SRC0 / SRC1)
    input  logic [7:0]  rd1_idx,
    output logic [31:0] rd1_data,
    input  logic [7:0]  rd2_idx,
    output logic [31:0] rd2_data
);

  (* ram_style = "distributed" *)
  logic [31:0] rf_mem [0:255];

  // Reset-free RF array (avoid 8192-FF expansion on FPGA/ASIC); S0..S3 hardwired read-only
  logic _unused_rst;
  assign _unused_rst = rst_n;

  always_ff @(posedge clk) begin
    if (wr0_en && (wr0_idx >= 8'd4)) begin
      rf_mem[wr0_idx] <= wr0_data;
    end
    if (wr1_en && (wr1_idx >= 8'd4)) begin
      rf_mem[wr1_idx] <= wr1_data;
    end
  end

  function automatic logic [31:0] read_slot(
      input logic [7:0]  idx,
      input logic [31:0] cyc_lo,
      input logic [31:0] mem_val
  );
    case (idx)
      8'd0:    read_slot = 32'd0;      // S0 = ZERO
      8'd1:    read_slot = 32'd0;      // S1 = CORE_ID (Gen-1 = 0)
      8'd2:    read_slot = 32'd1;      // S2 = NUM_CORES (Gen-1 = 1)
      8'd3:    read_slot = cyc_lo;     // S3 = CYCLE_LO
      default: read_slot = mem_val;
    endcase
  endfunction

  assign rd0_data = read_slot(rd0_idx, perf_cycle_lo_i, rf_mem[rd0_idx]);
  assign rd1_data = read_slot(rd1_idx, perf_cycle_lo_i, rf_mem[rd1_idx]);
  assign rd2_data = read_slot(rd2_idx, perf_cycle_lo_i, rf_mem[rd2_idx]);

endmodule
