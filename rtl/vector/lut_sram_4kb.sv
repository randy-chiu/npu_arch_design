// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §2.4, §5.2.3, §5.2.4, §7.2.2, 附录 A
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Phase 2A-2 4 KB LUT_SRAM Macro Wrapper: 8 Independent Reset-Free Single-Port 16 x 256-bit (512 B)
// Synchronous SRAM Macros (Total 128 x 256b = 4 KB, Banks 0..7 mapped to sfu_func_id 8..15).
//   - Yosys ASIC Synthesis: infers exactly 8 x $mem_v2 (0 Replacing memory, 0 $_DLATCH)
//   - Vivado KV260 FPGA: (* ram_style = "distributed" *) maps ~600 LUTM, 0 BRAM36
//   - Dedicated TMA_LD direct-write port (wr_valid/addr/data) + Vector cold-load read port (1-cyc latency)
`ifndef NPU_LUT_SRAM_4KB_SV
`define NPU_LUT_SRAM_4KB_SV

module lut_sram_4kb (
    input  logic         clk,

    // Direct-Write Port from tma_top (0xE000..0xE07F, zero backpressure)
    input  logic         wr_valid_i,
    input  logic [6:0]   wr_addr_i,   // [6:4]: bank 0..7, [3:0]: line 0..15
    input  logic [255:0] wr_data_i,

    // Cold-Load Synchronous Read Port from vector_top (1-cycle read latency)
    input  logic         rd_en_i,
    input  logic [2:0]   rd_bank_i,
    input  logic [3:0]   rd_line_i,
    output logic [255:0] rd_data_o
);

  logic [2:0]        rd_bank_q;
  logic [7:0][255:0] bank_rdata_q;

  always_ff @(posedge clk) begin
    if (rd_en_i) begin
      rd_bank_q <= rd_bank_i;
    end
  end

  genvar g_b;
  generate
    for (g_b = 0; g_b < 8; g_b = g_b + 1) begin : gen_lut_bank
      (* ram_style = "distributed" *)
      logic [255:0] bank_mem [0:15];
      logic [255:0] rdata_q;
      logic         b_we;
      logic         b_re;
      logic [3:0]   b_addr;

      assign b_we   = wr_valid_i && (wr_addr_i[6:4] == 3'(g_b));
      assign b_re   = rd_en_i    && (rd_bank_i == 3'(g_b));
      assign b_addr = b_we ? wr_addr_i[3:0] : rd_line_i;

      always_ff @(posedge clk) begin
        if (b_we) begin
          bank_mem[b_addr] <= wr_data_i;
        end else if (b_re) begin
          rdata_q <= bank_mem[b_addr];
        end
      end

      assign bank_rdata_q[g_b] = rdata_q;
    end
  endgenerate

  assign rd_data_o = bank_rdata_q[rd_bank_q];

endmodule
`endif
