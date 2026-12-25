// Design-Doc: rtl/docs/2.1b_tma_l1xbar_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §0.2, §2.3, §6.2.2, 附录 A
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Single-Port Synchronous SRAM Macro Template for 1 L1 Bank (512 x 256-bit = 16 KB, 32-bit byte write enable)
// Synthesizes cleanly to BRAM36 (4 x 512x64b) in Vivado & memory macro in Yosys
module sp_sram_512x256 #(
    parameter int unsigned DEPTH  = 512,
    parameter int unsigned ADDR_W = $clog2(DEPTH)
) (
    input  logic              clk,
    input  logic              en,
    input  logic              we,
    input  logic [31:0]       wstrb,
    input  logic [ADDR_W-1:0] addr,
    input  logic [255:0]      wdata,
    output logic [255:0]      rdata
);

  (* ram_style = "block" *)
  logic [255:0] bank_mem [0:DEPTH-1];

  always_ff @(posedge clk) begin
    if (en) begin
      if (we) begin
        for (int b = 0; b < 32; b = b + 1) begin
          if (wstrb[b]) begin
            bank_mem[addr][b*8 +: 8] <= wdata[b*8 +: 8];
          end
        end
      end else begin
        rdata <= bank_mem[addr];
      end
    end
  end

endmodule
