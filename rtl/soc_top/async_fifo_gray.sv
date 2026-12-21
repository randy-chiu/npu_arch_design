// Design-Doc: rtl/docs/2.2_soc_integration_ppa_lld.md
// Sections: §3.1, §3.3, §3.4
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Standard 2-Clock Gray-Code Asynchronous FIFO (depth = 2^ADDR_W, default 8 entries)
// Used by npu_top when ASYNC_AXI_CDC = 1'b1 to isolate clk_core <-> clk_axi boundaries
module async_fifo_gray #(
    parameter int unsigned DATA_W = 32,
    parameter int unsigned ADDR_W = 3
) (
    input  logic              wr_clk,
    input  logic              wr_rst_n,
    input  logic              wr_valid,
    output logic              wr_ready,
    input  logic [DATA_W-1:0] wr_data,

    input  logic              rd_clk,
    input  logic              rd_rst_n,
    output logic              rd_valid,
    input  logic              rd_ready,
    output logic [DATA_W-1:0] rd_data
);

  localparam int unsigned DEPTH = 1 << ADDR_W;

  (* ram_style = "distributed" *) logic [DATA_W-1:0] mem [0:DEPTH-1];

  logic [ADDR_W:0] wr_bin_q, wr_gray_q;
  logic [ADDR_W:0] wr_bin_next, wr_gray_next;
  (* ASYNC_REG = "TRUE" *) logic [ADDR_W:0] rd_gray_sync1_q;
  (* ASYNC_REG = "TRUE" *) logic [ADDR_W:0] rd_gray_sync2_q;

  logic [ADDR_W:0] rd_bin_q, rd_gray_q;
  logic [ADDR_W:0] rd_bin_next, rd_gray_next;
  (* ASYNC_REG = "TRUE" *) logic [ADDR_W:0] wr_gray_sync1_q;
  (* ASYNC_REG = "TRUE" *) logic [ADDR_W:0] wr_gray_sync2_q;

  logic wr_fire, rd_fire;
  logic wr_full, rd_empty;

  assign wr_full  = (wr_gray_q == {~rd_gray_sync2_q[ADDR_W:ADDR_W-1], rd_gray_sync2_q[ADDR_W-2:0]});
  assign wr_ready = !wr_full;
  assign wr_fire  = wr_valid && wr_ready;

  assign wr_bin_next  = wr_bin_q + {{ADDR_W{1'b0}}, wr_fire};
  assign wr_gray_next = (wr_bin_next >> 1) ^ wr_bin_next;

  always_ff @(posedge wr_clk or negedge wr_rst_n) begin
    if (!wr_rst_n) begin
      wr_bin_q        <= '0;
      wr_gray_q       <= '0;
      rd_gray_sync1_q <= '0;
      rd_gray_sync2_q <= '0;
    end else begin
      wr_bin_q        <= wr_bin_next;
      wr_gray_q       <= wr_gray_next;
      rd_gray_sync1_q <= rd_gray_q;
      rd_gray_sync2_q <= rd_gray_sync1_q;
    end
  end

  always_ff @(posedge wr_clk) begin
    if (wr_fire) begin
      mem[wr_bin_q[ADDR_W-1:0]] <= wr_data;
    end
  end

  assign rd_empty = (rd_gray_q == wr_gray_sync2_q);
  assign rd_valid = !rd_empty;
  assign rd_fire  = rd_valid && rd_ready;
  assign rd_data  = mem[rd_bin_q[ADDR_W-1:0]];

  assign rd_bin_next  = rd_bin_q + {{ADDR_W{1'b0}}, rd_fire};
  assign rd_gray_next = (rd_bin_next >> 1) ^ rd_bin_next;

  always_ff @(posedge rd_clk or negedge rd_rst_n) begin
    if (!rd_rst_n) begin
      rd_bin_q        <= '0;
      rd_gray_q       <= '0;
      wr_gray_sync1_q <= '0;
      wr_gray_sync2_q <= '0;
    end else begin
      rd_bin_q        <= rd_bin_next;
      rd_gray_q       <= rd_gray_next;
      wr_gray_sync1_q <= wr_gray_q;
      wr_gray_sync2_q <= wr_gray_sync1_q;
    end
  end

endmodule
