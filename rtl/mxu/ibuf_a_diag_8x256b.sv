// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §3.2.3, §7.2.2, 附录 A, 附录 C
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// OPT-I2-04 + CONTRACT-ECO-21C-04: 4 KB IBUF_A Diagonal-Interleaved 8 x (32 x 128-bit) 1R1W Sync SRAM Macro
// Bijection: sb = (g + c) mod 8, addr = {slot[1:0], c[2:0]}, where:
//   - slot in [0, SLICE_SLOTS-1]: 1 KB K-slice slot (16 rows x 64 B = 8 k_tiles; default 4 slots = 4 KB)
//   - g in [0, 7]:                row-pair index covering row 2g (low 64b) & row 2g+1 (high 64b)
//   - c in [0, 7]:                8 B column chunk (k_tile offset within 64 B slice)
// Enables 0-conflict corner-turning: 1-cycle row-pair write (128 B) & 1-cycle col-chunk read (128 B)
// simultaneously on distinct K-slice slots, inferred cleanly as 8 x $mem_v2 (KV260 RAM32M, 0 BRAM36, 0 FF explosion).
`ifndef NPU_IBUF_A_DIAG_8X256B_SV
`define NPU_IBUF_A_DIAG_8X256B_SV

module ibuf_a_diag_8x256b #(
    parameter int unsigned SLICE_SLOTS = 4
) (
    input  logic                           clk,

    // Row-Pair Write Port (128 B = row 2g [511:0] & row 2g+1 [511:0])
    input  logic                           wr_en_i,
    input  logic [$clog2(SLICE_SLOTS)-1:0] wr_slot_i,
    input  logic [2:0]                     wr_g_i,
    input  logic [511:0]                   wr_row_even_i,
    input  logic [511:0]                   wr_row_odd_i,

    // Column-Chunk Synchronous Read Port (16 rows x 8 B = 1024b, 1-cycle sync latency)
    input  logic                           rd_en_i,
    input  logic [$clog2(SLICE_SLOTS)-1:0] rd_slot_i,
    input  logic [2:0]                     rd_c_i,
    output logic [1023:0]                  rd_col_data_o
);

  localparam int unsigned SLOT_BITS = $clog2(SLICE_SLOTS);
  localparam int unsigned DEPTH     = SLICE_SLOTS * 8;
  localparam int unsigned ADDR_BITS = SLOT_BITS + 3;

  // Pack incoming row-pair into 8 column words of 128-bit: {row_odd[c], row_even[c]}
  logic [7:0][127:0] wr_word_c;
  always_comb begin
    for (int c = 0; c < 8; c = c + 1) begin
      wr_word_c[c] = {wr_row_odd_i[c*64 +: 64], wr_row_even_i[c*64 +: 64]};
    end
  end

  // Register read column index alongside synchronous SRAM read (no async reset; gated by MXU FSM)
  logic [2:0] rd_c_q;
  always_ff @(posedge clk) begin
    if (rd_en_i) begin
      rd_c_q <= rd_c_i;
    end
  end

  // 8 independent DEPTH x 128-bit (default 32 x 128-bit = 512 B) 1R1W synchronous sub-bank macros
  logic [7:0][127:0] sb_rdata_q;

  genvar g_sb;
  generate
    for (g_sb = 0; g_sb < 8; g_sb = g_sb + 1) begin : gen_sb
      logic [2:0]           wr_c_sb;
      logic [ADDR_BITS-1:0] wr_addr_sb;
      logic [127:0]         wr_data_sb;
      logic [ADDR_BITS-1:0] rd_addr_sb;

      // Inverse bijection: sb = (g + c) mod 8  =>  c = (sb - g) mod 8
      assign wr_c_sb    = 3'(g_sb) - wr_g_i;
      assign wr_addr_sb = {wr_slot_i, wr_c_sb};
      assign wr_data_sb = wr_word_c[wr_c_sb];
      assign rd_addr_sb = {rd_slot_i, rd_c_i};

      (* ram_style = "distributed" *)
      logic [127:0] sb_mem [0:DEPTH-1];
      logic [127:0] rdata_q;

      always_ff @(posedge clk) begin
        if (wr_en_i) begin
          sb_mem[wr_addr_sb] <= wr_data_sb;
        end
        if (rd_en_i) begin
          rdata_q <= sb_mem[rd_addr_sb];
        end
      end

      assign sb_rdata_q[g_sb] = rdata_q;
    end
  endgenerate

  // Barrel right-shift by rd_c_q: pair g resides in sub-bank sb = (g + rd_c_q) mod 8
  logic [2:0]   rd_sb_idx;
  logic [127:0] rd_pair_word;
  always_comb begin
    rd_sb_idx    = 3'd0;
    rd_pair_word = 128'd0;
    for (int g = 0; g < 8; g = g + 1) begin
      rd_sb_idx                         = 3'(g) + rd_c_q;
      rd_pair_word                      = sb_rdata_q[rd_sb_idx];
      rd_col_data_o[(2*g)*64 +: 64]     = rd_pair_word[63:0];
      rd_col_data_o[(2*g + 1)*64 +: 64] = rd_pair_word[127:64];
    end
  end

endmodule
`endif
