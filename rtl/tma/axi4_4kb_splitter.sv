// Design-Doc: rtl/docs/2.1b_tma_l1xbar_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §3.2.1, §3.3, §4.4, 附录 A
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

  logic [12:0] bytes_to_4kb;
  logic [12:0] max_burst_bytes;
  logic [10:0] chunk_narrow;
  logic [10:0] span_m1;
  logic [4:0]  f_off;
  logic        lt_4kb_max, lt_rem_4kb, lt_rem_max;

  always_comb begin
    f_off                  = 5'd0;
    f_off[LOG2_BEAT_B-1:0] = cur_addr_i[LOG2_BEAT_B-1:0];
    first_beat_off_o       = f_off;

    aligned_addr_o  = {cur_addr_i[AXI_ADDR_W-1:LOG2_BEAT_B], {LOG2_BEAT_B{1'b0}}};
    bytes_to_4kb    = 13'd4096 - {1'b0, cur_addr_i[11:0]};
    max_burst_bytes = 13'(MAX_BEATS * BEAT_BYTES) - {8'd0, f_off};

    // Parallel 3-way min(rem_bytes_i, bytes_to_4kb, max_burst_bytes)
    lt_4kb_max = (bytes_to_4kb < max_burst_bytes);
    lt_rem_4kb = (rem_bytes_i  < {3'd0, bytes_to_4kb});
    lt_rem_max = (rem_bytes_i  < {3'd0, max_burst_bytes});

    if (lt_rem_4kb && lt_rem_max) begin
      chunk_narrow = rem_bytes_i[10:0];
    end else if (lt_4kb_max) begin
      chunk_narrow = bytes_to_4kb[10:0];
    end else begin
      chunk_narrow = max_burst_bytes[10:0];
    end
    chunk_bytes_o = {5'd0, chunk_narrow};

    // axlen = ceil((f_off + chunk) / B) - 1 = floor((f_off + chunk - 1) / B)
    span_m1 = {6'd0, f_off} + chunk_narrow - 11'd1;
    axlen_o = (chunk_narrow != 11'd0) ? 8'(span_m1 >> LOG2_BEAT_B) : 8'd0;
  end

endmodule
