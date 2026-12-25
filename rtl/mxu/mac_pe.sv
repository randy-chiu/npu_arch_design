// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §3.2.1, §3.2.2, §7.2.2, 附录 A
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Leaf Arithmetic Kernel: 3-Stage Pipelined Signed INT8 MAC PE (DSP48E2 + ASIC 1.0-1.25 GHz)
// Stage 1 (AREG/BREG): Latch PHYS_K0 signed INT8 operand pairs (a_vec_i, b_vec_i)
// Stage 2 (MREG):      Signed INT8 x INT8 -> INT16 product registers (* use_dsp = "yes" *)
// Stage 3 (PREG):      Balanced PHYS_K0 reduction tree + 32-bit accumulator register (acc_s3_q)
// Reset Policy:        NO asynchronous reset on datapath registers; initialized via s3_clear_i /
//                      s3_load_i and gated by reset-controlled valid signals from mxu_top FSM.
`ifndef NPU_MAC_PE_SV
`define NPU_MAC_PE_SV

(* use_dsp = "yes" *)
module mac_pe #(
    parameter int unsigned PHYS_K0 = 8
) (
    input  logic                   clk,
    // Stage 1: Operand inputs (maps to DSP48E2 AREG / BREG)
    input  logic                   s1_en_i,
    input  logic [PHYS_K0*8-1:0]   a_vec_i,
    input  logic [PHYS_K0*8-1:0]   b_vec_i,
    // Stage 2: Multiply enable (maps to DSP48E2 MREG CEM)
    input  logic                   s2_en_i,
    // Stage 3: Accumulate / clear / preload control (maps to DSP48E2 Z-mux + PREG)
    input  logic                   s3_valid_i,
    input  logic                   s3_clear_i,
    input  logic                   s3_load_i,
    input  logic signed [31:0]     s3_preload_i,
    // Registered Stage 3 output (directly from PREG; no pre-PREG combinational tap)
    output logic signed [31:0]     acc_o
);

  // ===========================================================================
  // Stage 1: Operand Input Registers (AREG / BREG, no async reset)
  // ===========================================================================
  logic signed [7:0] a_s1_q [0:PHYS_K0-1];
  logic signed [7:0] b_s1_q [0:PHYS_K0-1];

  always_ff @(posedge clk) begin
    if (s1_en_i) begin
      for (int pk = 0; pk < PHYS_K0; pk = pk + 1) begin
        a_s1_q[pk] <= $signed(a_vec_i[pk*8 +: 8]);
        b_s1_q[pk] <= $signed(b_vec_i[pk*8 +: 8]);
      end
    end
  end

  // ===========================================================================
  // Stage 2: Signed INT8 x INT8 Product Registers (MREG, no async reset)
  // ===========================================================================
  (* use_dsp = "yes" *) logic signed [15:0] prod_s2_q [0:PHYS_K0-1];

  always_ff @(posedge clk) begin
    if (s2_en_i) begin
      for (int pk = 0; pk < PHYS_K0; pk = pk + 1) begin
        prod_s2_q[pk] <= $signed(a_s1_q[pk]) * $signed(b_s1_q[pk]);
      end
    end
  end

  // ===========================================================================
  // Stage 3: Balanced PHYS_K0 Reduction Tree + 32-bit Accumulator Register (PREG)
  // ===========================================================================
  logic signed [19:0] psum_s2;

  generate
    if (PHYS_K0 == 2) begin : gen_red_k2
      assign psum_s2 = $signed({{4{prod_s2_q[0][15]}}, prod_s2_q[0]}) +
                       $signed({{4{prod_s2_q[1][15]}}, prod_s2_q[1]});
    end else if (PHYS_K0 == 4) begin : gen_red_k4
      logic signed [17:0] l1_0, l1_1;
      assign l1_0    = $signed({{2{prod_s2_q[0][15]}}, prod_s2_q[0]}) +
                       $signed({{2{prod_s2_q[1][15]}}, prod_s2_q[1]});
      assign l1_1    = $signed({{2{prod_s2_q[2][15]}}, prod_s2_q[2]}) +
                       $signed({{2{prod_s2_q[3][15]}}, prod_s2_q[3]});
      assign psum_s2 = $signed({{2{l1_0[17]}}, l1_0}) +
                       $signed({{2{l1_1[17]}}, l1_1});
    end else if (PHYS_K0 == 8) begin : gen_red_k8
      logic signed [17:0] l1_0, l1_1, l1_2, l1_3;
      logic signed [18:0] l2_0, l2_1;
      assign l1_0    = $signed({{2{prod_s2_q[0][15]}}, prod_s2_q[0]}) +
                       $signed({{2{prod_s2_q[1][15]}}, prod_s2_q[1]});
      assign l1_1    = $signed({{2{prod_s2_q[2][15]}}, prod_s2_q[2]}) +
                       $signed({{2{prod_s2_q[3][15]}}, prod_s2_q[3]});
      assign l1_2    = $signed({{2{prod_s2_q[4][15]}}, prod_s2_q[4]}) +
                       $signed({{2{prod_s2_q[5][15]}}, prod_s2_q[5]});
      assign l1_3    = $signed({{2{prod_s2_q[6][15]}}, prod_s2_q[6]}) +
                       $signed({{2{prod_s2_q[7][15]}}, prod_s2_q[7]});
      assign l2_0    = $signed({{1{l1_0[17]}}, l1_0}) +
                       $signed({{1{l1_1[17]}}, l1_1});
      assign l2_1    = $signed({{1{l1_2[17]}}, l1_2}) +
                       $signed({{1{l1_3[17]}}, l1_3});
      assign psum_s2 = $signed({{1{l2_0[18]}}, l2_0}) +
                       $signed({{1{l2_1[18]}}, l2_1});
    end else begin : gen_red_generic
      always_comb begin
        psum_s2 = 20'sd0;
        for (int pk = 0; pk < PHYS_K0; pk = pk + 1) begin
          psum_s2 = psum_s2 + $signed({{4{prod_s2_q[pk][15]}}, prod_s2_q[pk]});
        end
      end
    end
  endgenerate

  logic signed [31:0] acc_base_s3;
  logic signed [31:0] acc_s3_q;

  always_comb begin
    if (s3_clear_i) begin
      acc_base_s3 = 32'sd0;
    end else if (s3_load_i) begin
      acc_base_s3 = s3_preload_i;
    end else begin
      acc_base_s3 = acc_s3_q;
    end
  end

  always_ff @(posedge clk) begin
    if (s3_valid_i) begin
      acc_s3_q <= acc_base_s3 + $signed({{12{psum_s2[19]}}, psum_s2});
    end
  end

  assign acc_o = acc_s3_q;

endmodule
`endif
