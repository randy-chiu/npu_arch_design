// Design-Doc: rtl/docs/2.1b_tma_l1xbar_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.2, §2.4, §3.3
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Parameterized AXI4 4KB Boundary Splitter (supports 48-bit addresses & 128b/256b data width)
// Guarantees: 0 <= axlen <= (MAX_BEATS-1) and burst NEVER crosses a 4096-byte boundary.
module axi4_4kb_splitter #(
    parameter int unsigned AXI_DATA_W = 256,
    parameter int unsigned AXI_ADDR_W = 48,
    parameter int unsigned MAX_BEATS  = 16
) (
    input  logic [AXI_ADDR_W-1:0] cur_addr_i,
    input  logic [15:0]           rem_bytes_i,

    output logic [AXI_ADDR_W-1:0] aligned_addr_o,
    output logic [7:0]            axlen_o,
    output logic [15:0]           chunk_bytes_o,
    output logic [4:0]            first_beat_off_o
);

  localparam int unsigned BEAT_BYTES  = AXI_DATA_W / 8;         // 32 (256b) or 16 (128b)
  localparam int unsigned LOG2_BEAT_B = $clog2(BEAT_BYTES);     // 5 (256b) or 4 (128b)

  logic [15:0] bytes_to_4kb;
  logic [15:0] max_burst_bytes;
  logic [15:0] min_lim;
  logic [15:0] span_bytes;
  logic [15:0] num_beats;
  logic [4:0]  f_off;

  always_comb begin
    f_off           = 5'd0;
    f_off[LOG2_BEAT_B-1:0] = cur_addr_i[LOG2_BEAT_B-1:0];
    first_beat_off_o = f_off;

    aligned_addr_o  = {cur_addr_i[AXI_ADDR_W-1:LOG2_BEAT_B], {LOG2_BEAT_B{1'b0}}};
    bytes_to_4kb    = 16'd4096 - {4'd0, cur_addr_i[11:0]};
    max_burst_bytes = 16'(MAX_BEATS * BEAT_BYTES) - {11'd0, f_off};

    min_lim         = (bytes_to_4kb < max_burst_bytes) ? bytes_to_4kb : max_burst_bytes;
    chunk_bytes_o   = (rem_bytes_i < min_lim) ? rem_bytes_i : min_lim;

    span_bytes      = {11'd0, f_off} + chunk_bytes_o + 16'(BEAT_BYTES - 1);
    num_beats       = span_bytes >> LOG2_BEAT_B;
    axlen_o         = (num_beats > 16'd0) ? (num_beats[7:0] - 8'd1) : 8'd0;
  end

endmodule
