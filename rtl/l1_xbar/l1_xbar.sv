// Design-Doc: rtl/docs/2.1b_tma_l1xbar_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.3, §2.3, §3.7, §4.3, §4.4, §5
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 7: L1 Crossbar (256 KB = 16 Banks x 16 KB, Block-Partitioned 4 Bank Groups x 4 Banks)
// Mapping (PM #15): BG = line_addr[L1_ADDR_W-1 : L1_ADDR_W-2] ([12:11] for 256KB),
//                   bank_in_bg = line_addr[1:0], bank_id = {BG, bank_in_bg}, row = line_addr[10:2]
// Supports 9 Master Ports (M0..M8) with Per-Bank Round-Robin Arbitration & Strict OOB Protection
`include "npu_p1_pkg.sv"

module l1_xbar #(
    parameter int unsigned L1_KB = NPU_GEN1_L1_KB
) (
    input  logic          clk_core,
    input  logic          rst_core_n,

    // M0: TMA_LD Write (1 Line + 32B wstrb)
    input  logic          m0_wr_valid,
    output logic          m0_wr_ready,
    input  logic [15:0]   m0_wr_addr,
    input  logic [255:0]  m0_wr_data,
    input  logic [31:0]   m0_wr_strb,

    // M1: TMA_ST Read (1 Line)
    input  logic          m1_rd_valid,
    output logic          m1_rd_ready,
    input  logic [15:0]   m1_rd_addr,
    output logic          m1_rd_rvalid,
    output logic [255:0]  m1_rd_rdata,

    // M2: TMA_COPY_L1 Write (1 Line + 32B wstrb)
    input  logic          m2_wr_valid,
    output logic          m2_wr_ready,
    input  logic [15:0]   m2_wr_addr,
    input  logic [255:0]  m2_wr_data,
    input  logic [31:0]   m2_wr_strb,

    // M3: MXU_A 4-Line Group Read (up to 4 contiguous lines, 128B/cyc)
    input  logic          m3_rd_valid,
    output logic          m3_rd_ready,
    input  logic [15:0]   m3_rd_addr,
    input  logic [2:0]    m3_rd_cnt,    // 1..4 lines
    output logic          m3_rd_rvalid,
    output logic [1023:0] m3_rd_rdata,

    // M4: MXU_B 4-Line Group Read (up to 4 contiguous lines, 128B/cyc)
    input  logic          m4_rd_valid,
    output logic          m4_rd_ready,
    input  logic [15:0]   m4_rd_addr,
    input  logic [2:0]    m4_rd_cnt,    // 1..4 lines
    output logic          m4_rd_rvalid,
    output logic [1023:0] m4_rd_rdata,

    // M5: PPU Read (Bias / Scale / ZP / Residual, 1 Line)
    input  logic          m5_rd_valid,
    output logic          m5_rd_ready,
    input  logic [15:0]   m5_rd_addr,
    output logic          m5_rd_rvalid,
    output logic [255:0]  m5_rd_rdata,

    // M6: PPU Write (Out, 1 Line + 32B wstrb)
    input  logic          m6_wr_valid,
    output logic          m6_wr_ready,
    input  logic [15:0]   m6_wr_addr,
    input  logic [255:0]  m6_wr_data,
    input  logic [31:0]   m6_wr_strb,

    // M7: VEC Read (1 Line)
    input  logic          m7_rd_valid,
    output logic          m7_rd_ready,
    input  logic [15:0]   m7_rd_addr,
    output logic          m7_rd_rvalid,
    output logic [255:0]  m7_rd_rdata,

    // M8: VEC Write (1 Line + 32B wstrb)
    input  logic          m8_wr_valid,
    output logic          m8_wr_ready,
    input  logic [15:0]   m8_wr_addr,
    input  logic [255:0]  m8_wr_data,
    input  logic [31:0]   m8_wr_strb,

    // Strict L1 Out-of-Bounds Fault Pulse
    output logic          l1_oob_fault_o
);

  localparam int unsigned L1_MAX_LINES = (L1_KB * 1024) / NPU_L1_LINE_BYTES; // 8192 for 256KB
  localparam int unsigned L1_ADDR_W    = $clog2(L1_MAX_LINES);               // 13 for 256KB
  localparam int unsigned BANK_DEPTH   = L1_MAX_LINES / 16;                  // 512 for 256KB
  localparam int unsigned BANK_ROW_W   = $clog2(BANK_DEPTH);                 // 9 for 256KB

  // Helper: map 16-bit line_addr -> 4-bit bank_id = {BG, bank_in_bg}
  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic [3:0] addr_to_bank(input logic [15:0] a);
    addr_to_bank = {a[L1_ADDR_W-1 : L1_ADDR_W-2], a[1:0]};
  endfunction

  function automatic logic [BANK_ROW_W-1:0] addr_to_row(input logic [15:0] a);
    addr_to_row = a[L1_ADDR_W-3 : 2];
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  // OOB Detection (strict: any line >= L1_MAX_LINES triggers fault and suppresses SRAM write)
  logic [8:0] port_oob;
  always_comb begin
    port_oob = 9'd0;
    if (m0_wr_valid && ({16'd0, m0_wr_addr} >= L1_MAX_LINES)) port_oob[0] = 1'b1;
    if (m1_rd_valid && ({16'd0, m1_rd_addr} >= L1_MAX_LINES)) port_oob[1] = 1'b1;
    if (m2_wr_valid && ({16'd0, m2_wr_addr} >= L1_MAX_LINES)) port_oob[2] = 1'b1;
    if (m3_rd_valid && (({16'd0, m3_rd_addr} + {29'd0, m3_rd_cnt}) > L1_MAX_LINES)) port_oob[3] = 1'b1;
    if (m4_rd_valid && (({16'd0, m4_rd_addr} + {29'd0, m4_rd_cnt}) > L1_MAX_LINES)) port_oob[4] = 1'b1;
    if (m5_rd_valid && ({16'd0, m5_rd_addr} >= L1_MAX_LINES)) port_oob[5] = 1'b1;
    if (m6_wr_valid && ({16'd0, m6_wr_addr} >= L1_MAX_LINES)) port_oob[6] = 1'b1;
    if (m7_rd_valid && ({16'd0, m7_rd_addr} >= L1_MAX_LINES)) port_oob[7] = 1'b1;
    if (m8_wr_valid && ({16'd0, m8_wr_addr} >= L1_MAX_LINES)) port_oob[8] = 1'b1;
  end
  assign l1_oob_fault_o = |port_oob;

  // Per-Bank Request Matrix (16 banks x 9 masters)
  // Note for M3/M4 4-line group reads: each active lane i (0..cnt-1) requests bank(addr + i).
  // M3/M4 only grants atomically when ALL requested lanes win their respective banks!
  logic [8:0]            bank_req [0:15];
  logic [3:0]            rr_ptr_q [0:15];
  logic [3:0]            bank_win [0:15];
  logic                  bank_any_win [0:15];

  logic [15:0]           m3_lane_addr [0:3];
  logic [3:0]            m3_lane_bank [0:3];
  logic [3:0]            m3_lane_en;
  logic [15:0]           m4_lane_addr [0:3];
  logic [3:0]            m4_lane_bank [0:3];
  logic [3:0]            m4_lane_en;

  always_comb begin
    for (int l = 0; l < 4; l = l + 1) begin
      m3_lane_addr[l] = m3_rd_addr + 16'(l);
      m3_lane_bank[l] = addr_to_bank(m3_lane_addr[l]);
      m3_lane_en[l]   = m3_rd_valid && !port_oob[3] && (l < m3_rd_cnt);

      m4_lane_addr[l] = m4_rd_addr + 16'(l);
      m4_lane_bank[l] = addr_to_bank(m4_lane_addr[l]);
      m4_lane_en[l]   = m4_rd_valid && !port_oob[4] && (l < m4_rd_cnt);
    end

    for (int b = 0; b < 16; b = b + 1) begin
      bank_req[b] = 9'd0;
      if (m0_wr_valid && !port_oob[0] && addr_to_bank(m0_wr_addr) == 4'(b)) bank_req[b][0] = 1'b1;
      if (m1_rd_valid && !port_oob[1] && addr_to_bank(m1_rd_addr) == 4'(b)) bank_req[b][1] = 1'b1;
      if (m2_wr_valid && !port_oob[2] && addr_to_bank(m2_wr_addr) == 4'(b)) bank_req[b][2] = 1'b1;
      for (int l = 0; l < 4; l = l + 1) begin
        if (m3_lane_en[l] && m3_lane_bank[l] == 4'(b)) bank_req[b][3] = 1'b1;
        if (m4_lane_en[l] && m4_lane_bank[l] == 4'(b)) bank_req[b][4] = 1'b1;
      end
      if (m5_rd_valid && !port_oob[5] && addr_to_bank(m5_rd_addr) == 4'(b)) bank_req[b][5] = 1'b1;
      if (m6_wr_valid && !port_oob[6] && addr_to_bank(m6_wr_addr) == 4'(b)) bank_req[b][6] = 1'b1;
      if (m7_rd_valid && !port_oob[7] && addr_to_bank(m7_rd_addr) == 4'(b)) bank_req[b][7] = 1'b1;
      if (m8_wr_valid && !port_oob[8] && addr_to_bank(m8_wr_addr) == 4'(b)) bank_req[b][8] = 1'b1;
    end
  end

  // Per-Bank Round-Robin Winner Selection (pure combinational)
  logic [3:0] rr_idx_tmp;
  always_comb begin
    rr_idx_tmp = 4'd0;
    for (int b = 0; b < 16; b = b + 1) begin
      bank_win[b]     = 4'd0;
      bank_any_win[b] = 1'b0;
      for (int k = 0; k < 9; k = k + 1) begin
        rr_idx_tmp = (({1'b0, rr_ptr_q[b]} + 5'(k)) >= 5'd9)
                     ? (rr_ptr_q[b] + 4'(k) - 4'd9)
                     : (rr_ptr_q[b] + 4'(k));
        if (!bank_any_win[b] && bank_req[b][rr_idx_tmp]) begin
          bank_win[b]     = rr_idx_tmp;
          bank_any_win[b] = 1'b1;
        end
      end
    end
  end

  // Check atomic grant for M3 and M4 (all active lanes must win their bank)
  logic m3_all_won, m4_all_won;
  always_comb begin
    m3_all_won = m3_rd_valid && !port_oob[3] && (m3_rd_cnt != 3'd0);
    m4_all_won = m4_rd_valid && !port_oob[4] && (m4_rd_cnt != 3'd0);
    for (int l = 0; l < 4; l = l + 1) begin
      if (m3_lane_en[l] && !(bank_any_win[m3_lane_bank[l]] && bank_win[m3_lane_bank[l]] == 4'd3)) begin
        m3_all_won = 1'b0;
      end
      if (m4_lane_en[l] && !(bank_any_win[m4_lane_bank[l]] && bank_win[m4_lane_bank[l]] == 4'd4)) begin
        m4_all_won = 1'b0;
      end
    end
  end

  // Master Ready Outputs
  assign m0_wr_ready = m0_wr_valid && !port_oob[0] &&
                       bank_any_win[addr_to_bank(m0_wr_addr)] && (bank_win[addr_to_bank(m0_wr_addr)] == 4'd0);
  assign m1_rd_ready = m1_rd_valid && !port_oob[1] &&
                       bank_any_win[addr_to_bank(m1_rd_addr)] && (bank_win[addr_to_bank(m1_rd_addr)] == 4'd1);
  assign m2_wr_ready = m2_wr_valid && !port_oob[2] &&
                       bank_any_win[addr_to_bank(m2_wr_addr)] && (bank_win[addr_to_bank(m2_wr_addr)] == 4'd2);
  assign m3_rd_ready = m3_all_won;
  assign m4_rd_ready = m4_all_won;
  assign m5_rd_ready = m5_rd_valid && !port_oob[5] &&
                       bank_any_win[addr_to_bank(m5_rd_addr)] && (bank_win[addr_to_bank(m5_rd_addr)] == 4'd5);
  assign m6_wr_ready = m6_wr_valid && !port_oob[6] &&
                       bank_any_win[addr_to_bank(m6_wr_addr)] && (bank_win[addr_to_bank(m6_wr_addr)] == 4'd6);
  assign m7_rd_ready = m7_rd_valid && !port_oob[7] &&
                       bank_any_win[addr_to_bank(m7_rd_addr)] && (bank_win[addr_to_bank(m7_rd_addr)] == 4'd7);
  assign m8_wr_ready = m8_wr_valid && !port_oob[8] &&
                       bank_any_win[addr_to_bank(m8_wr_addr)] && (bank_win[addr_to_bank(m8_wr_addr)] == 4'd8);

  // SRAM Bank Control Mux & Instances
  logic                  bank_en    [0:15];
  logic                  bank_we    [0:15];
  logic [31:0]           bank_wstrb [0:15];
  logic [BANK_ROW_W-1:0] bank_row   [0:15];
  logic [255:0]          bank_wdata [0:15];
  logic [255:0]          bank_rdata [0:15];

  always_comb begin
    for (int b = 0; b < 16; b = b + 1) begin
      bank_en[b]    = 1'b0;
      bank_we[b]    = 1'b0;
      bank_wstrb[b] = 32'd0;
      bank_row[b]   = '0;
      bank_wdata[b] = 256'd0;
      if (bank_any_win[b]) begin
        case (bank_win[b])
          4'd0: begin
            bank_en[b]    = 1'b1;
            bank_we[b]    = 1'b1;
            bank_wstrb[b] = m0_wr_strb;
            bank_row[b]   = addr_to_row(m0_wr_addr);
            bank_wdata[b] = m0_wr_data;
          end
          4'd1: begin
            bank_en[b]  = 1'b1;
            bank_row[b] = addr_to_row(m1_rd_addr);
          end
          4'd2: begin
            bank_en[b]    = 1'b1;
            bank_we[b]    = 1'b1;
            bank_wstrb[b] = m2_wr_strb;
            bank_row[b]   = addr_to_row(m2_wr_addr);
            bank_wdata[b] = m2_wr_data;
          end
          4'd3: begin
            if (m3_all_won) begin
              bank_en[b] = 1'b1;
              for (int l = 0; l < 4; l = l + 1) begin
                if (m3_lane_en[l] && m3_lane_bank[l] == 4'(b)) begin
                  bank_row[b] = addr_to_row(m3_lane_addr[l]);
                end
              end
            end
          end
          4'd4: begin
            if (m4_all_won) begin
              bank_en[b] = 1'b1;
              for (int l = 0; l < 4; l = l + 1) begin
                if (m4_lane_en[l] && m4_lane_bank[l] == 4'(b)) begin
                  bank_row[b] = addr_to_row(m4_lane_addr[l]);
                end
              end
            end
          end
          4'd5: begin
            bank_en[b]  = 1'b1;
            bank_row[b] = addr_to_row(m5_rd_addr);
          end
          4'd6: begin
            bank_en[b]    = 1'b1;
            bank_we[b]    = 1'b1;
            bank_wstrb[b] = m6_wr_strb;
            bank_row[b]   = addr_to_row(m6_wr_addr);
            bank_wdata[b] = m6_wr_data;
          end
          4'd7: begin
            bank_en[b]  = 1'b1;
            bank_row[b] = addr_to_row(m7_rd_addr);
          end
          4'd8: begin
            bank_en[b]    = 1'b1;
            bank_we[b]    = 1'b1;
            bank_wstrb[b] = m8_wr_strb;
            bank_row[b]   = addr_to_row(m8_wr_addr);
            bank_wdata[b] = m8_wr_data;
          end
          default: begin end
        endcase
      end
    end
  end

  genvar g_b;
  generate
    for (g_b = 0; g_b < 16; g_b = g_b + 1) begin : gen_l1_bank
      sp_sram_512x256 #(
          .DEPTH (BANK_DEPTH)
      ) u_bank (
          .clk   (clk_core),
          .en    (bank_en[g_b]),
          .we    (bank_we[g_b]),
          .wstrb (bank_wstrb[g_b]),
          .addr  (bank_row[g_b]),
          .wdata (bank_wdata[g_b]),
          .rdata (bank_rdata[g_b])
      );
    end
  endgenerate

  // 1-Cycle Synchronous Read Response Tracking & RR Pointer Update
  logic       m1_rvalid_q, m3_rvalid_q, m4_rvalid_q, m5_rvalid_q, m7_rvalid_q;
  logic [3:0] m1_rbank_q, m5_rbank_q, m7_rbank_q;
  logic [3:0] m3_rbank_q [0:3];
  logic [3:0] m4_rbank_q [0:3];

  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      for (int b = 0; b < 16; b = b + 1) begin
        rr_ptr_q[b] <= 4'd0;
      end
      m1_rvalid_q <= 1'b0;
      m3_rvalid_q <= 1'b0;
      m4_rvalid_q <= 1'b0;
      m5_rvalid_q <= 1'b0;
      m7_rvalid_q <= 1'b0;
      m1_rbank_q  <= 4'd0;
      m5_rbank_q  <= 4'd0;
      m7_rbank_q  <= 4'd0;
      for (int l = 0; l < 4; l = l + 1) begin
        m3_rbank_q[l] <= 4'd0;
        m4_rbank_q[l] <= 4'd0;
      end
    end else begin
      for (int b = 0; b < 16; b = b + 1) begin
        if (bank_en[b]) begin
          rr_ptr_q[b] <= (bank_win[b] == 4'd8) ? 4'd0 : (bank_win[b] + 4'd1);
        end
      end

      m1_rvalid_q <= m1_rd_ready;
      m1_rbank_q  <= addr_to_bank(m1_rd_addr);

      m3_rvalid_q <= m3_rd_ready;
      for (int l = 0; l < 4; l = l + 1) begin
        m3_rbank_q[l] <= m3_lane_bank[l];
      end

      m4_rvalid_q <= m4_rd_ready;
      for (int l = 0; l < 4; l = l + 1) begin
        m4_rbank_q[l] <= m4_lane_bank[l];
      end

      m5_rvalid_q <= m5_rd_ready;
      m5_rbank_q  <= addr_to_bank(m5_rd_addr);

      m7_rvalid_q <= m7_rd_ready;
      m7_rbank_q  <= addr_to_bank(m7_rd_addr);
    end
  end

  assign m1_rd_rvalid = m1_rvalid_q;
  assign m1_rd_rdata  = bank_rdata[m1_rbank_q];

  assign m3_rd_rvalid         = m3_rvalid_q;
  assign m3_rd_rdata[255:0]   = bank_rdata[m3_rbank_q[0]];
  assign m3_rd_rdata[511:256] = bank_rdata[m3_rbank_q[1]];
  assign m3_rd_rdata[767:512] = bank_rdata[m3_rbank_q[2]];
  assign m3_rd_rdata[1023:768]= bank_rdata[m3_rbank_q[3]];

  assign m4_rd_rvalid         = m4_rvalid_q;
  assign m4_rd_rdata[255:0]   = bank_rdata[m4_rbank_q[0]];
  assign m4_rd_rdata[511:256] = bank_rdata[m4_rbank_q[1]];
  assign m4_rd_rdata[767:512] = bank_rdata[m4_rbank_q[2]];
  assign m4_rd_rdata[1023:768]= bank_rdata[m4_rbank_q[3]];

  assign m5_rd_rvalid = m5_rvalid_q;
  assign m5_rd_rdata  = bank_rdata[m5_rbank_q];

  assign m7_rd_rvalid = m7_rvalid_q;
  assign m7_rd_rdata  = bank_rdata[m7_rbank_q];

endmodule
