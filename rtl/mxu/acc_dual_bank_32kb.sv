// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.3, §1.3.1, §3.1, §3.3, §3.4
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Dual-Bank 32 KB Accumulator SRAM Macro (2 Banks x 16 KB = 2 x 256 x 512-bit)
// Bank 0: 0xC000..0xC1FF, Bank 1: 0xC800..0xC9FF (64B/cyc = 16 x INT32 per row)
// Concurrent zero-stall access when MXU and PPU access opposite banks (ping-pong)
module acc_dual_bank_32kb (
    input  logic         clk,
    input  logic         rst_n,

    // MXU Port (Read/Write 512-bit row)
    input  logic         mxu_en,
    input  logic         mxu_we,
    input  logic         mxu_bank,
    input  logic [7:0]   mxu_addr,
    input  logic [511:0] mxu_wdata,
    output logic         mxu_rvalid,
    output logic [511:0] mxu_rdata,

    // PPU Port (Read-Only 512-bit row)
    input  logic         ppu_rd_valid,
    output logic         ppu_rd_ready,
    input  logic         ppu_rd_bank,
    input  logic [7:0]   ppu_rd_addr,
    output logic         ppu_rd_rvalid,
    output logic [511:0] ppu_rd_data
);

  (* ram_style = "block" *)
  logic [511:0] acc_mem_b0 [0:255];
  (* ram_style = "block" *)
  logic [511:0] acc_mem_b1 [0:255];

  logic b0_en, b0_we;
  logic [7:0] b0_addr;
  logic b1_en, b1_we;
  logic [7:0] b1_addr;

  logic ppu_b0_grant, ppu_b1_grant;
  assign ppu_b0_grant = ppu_rd_valid && (ppu_rd_bank == 1'b0) && !(mxu_en && (mxu_bank == 1'b0));
  assign ppu_b1_grant = ppu_rd_valid && (ppu_rd_bank == 1'b1) && !(mxu_en && (mxu_bank == 1'b1));
  assign ppu_rd_ready = ppu_b0_grant || ppu_b1_grant;

  always_comb begin
    b0_en   = 1'b0;
    b0_we   = 1'b0;
    b0_addr = 8'd0;
    if (mxu_en && (mxu_bank == 1'b0)) begin
      b0_en   = 1'b1;
      b0_we   = mxu_we;
      b0_addr = mxu_addr;
    end else if (ppu_b0_grant) begin
      b0_en   = 1'b1;
      b0_we   = 1'b0;
      b0_addr = ppu_rd_addr;
    end

    b1_en   = 1'b0;
    b1_we   = 1'b0;
    b1_addr = 8'd0;
    if (mxu_en && (mxu_bank == 1'b1)) begin
      b1_en   = 1'b1;
      b1_we   = mxu_we;
      b1_addr = mxu_addr;
    end else if (ppu_b1_grant) begin
      b1_en   = 1'b1;
      b1_we   = 1'b0;
      b1_addr = ppu_rd_addr;
    end
  end

  logic [511:0] b0_rdata_q, b1_rdata_q;
  always_ff @(posedge clk) begin
    if (b0_en) begin
      if (b0_we) acc_mem_b0[b0_addr] <= mxu_wdata;
      else       b0_rdata_q          <= acc_mem_b0[b0_addr];
    end
    if (b1_en) begin
      if (b1_we) acc_mem_b1[b1_addr] <= mxu_wdata;
      else       b1_rdata_q          <= acc_mem_b1[b1_addr];
    end
  end

  logic mxu_rvalid_q, mxu_rbank_q;
  logic ppu_rvalid_q, ppu_rbank_q;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      mxu_rvalid_q <= 1'b0;
      mxu_rbank_q  <= 1'b0;
      ppu_rvalid_q <= 1'b0;
      ppu_rbank_q  <= 1'b0;
    end else begin
      mxu_rvalid_q <= mxu_en && !mxu_we;
      mxu_rbank_q  <= mxu_bank;
      ppu_rvalid_q <= ppu_rd_ready;
      ppu_rbank_q  <= ppu_rd_bank;
    end
  end

  assign mxu_rvalid    = mxu_rvalid_q;
  assign mxu_rdata     = mxu_rbank_q ? b1_rdata_q : b0_rdata_q;
  assign ppu_rd_rvalid = ppu_rvalid_q;
  assign ppu_rd_data   = ppu_rbank_q ? b1_rdata_q : b0_rdata_q;

endmodule
