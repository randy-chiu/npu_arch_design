// Design-Doc: rtl/docs/2.1b_tma_l1xbar_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §2.2, §2.3, §6.2, §6.3, §7.2, 附录 A
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 2.1b: L1 Crossbar (256 KB = 16 Banks x 16 KB, Block-Partitioned 4 Bank Groups x 4 Banks)
// Mapping (PM #15): BG = line_addr[L1_ADDR_W-1 : L1_ADDR_W-2] ([12:11] for 256KB),
//                   bank_in_bg = line_addr[1:0], bank_id = {BG, bank_in_bg}, row = line_addr[10:2]
// Supports 9 Master Ports (M0..M8) with Parallel Per-Bank Round-Robin Arbitration & 17-bit OOB Protection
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

  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic [3:0] addr_to_bank(input logic [15:0] a);
    addr_to_bank = {a[L1_ADDR_W-1 : L1_ADDR_W-2], a[1:0]};
  endfunction

  function automatic logic [BANK_ROW_W-1:0] addr_to_row(input logic [15:0] a);
    addr_to_row = a[L1_ADDR_W-3 : 2];
  endfunction

  // Exact 17-bit OOB check for power-of-2 L1_MAX_LINES:
  // (a >= L1_MAX_LINES) || (c == 0) || (c > 4) || (({1'b0, a} + {14'd0, c}) > 17'(L1_MAX_LINES))
  function automatic logic grp_addr_oob(input logic [15:0] a, input logic [2:0] c);
    logic [3:0] sum_tail;
    sum_tail     = {2'd0, a[1:0]} + {1'd0, c};
    grp_addr_oob = (|a[15:L1_ADDR_W]) || (c == 3'd0) || (c > 3'd4) ||
                   ((&a[L1_ADDR_W-1:2]) && (sum_tail > 4'd4));
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  // Balanced O(log N) lowest-set-bit one-hot priority encoder (depth = 4 gates)
  function automatic logic [8:0] prio_oh9(input logic [8:0] r);
    logic [7:0] s1, s2, s4;
    logic [8:0] p;
    s1       = r[7:0] | {r[6:0], 1'b0};
    s2       = s1     | {s1[5:0], 2'b00};
    s4       = s2     | {s2[3:0], 4'b0000};
    p        = {s4, 1'b0};
    prio_oh9 = r & ~p;
  endfunction

  // Compute next round-robin thermometer mask from one-hot winner g (depth = 4 gates)
  function automatic logic [8:0] next_rr_mask(input logic [8:0] g);
    logic [7:0] s1, s2, s4;
    if (g[8]) begin
      next_rr_mask = 9'b1_1111_1111;
    end else begin
      s1           = g[7:0] | {g[6:0], 1'b0};
      s2           = s1     | {s1[5:0], 2'b00};
      s4           = s2     | {s2[3:0], 4'b0000};
      next_rr_mask = {s4, 1'b0};
    end
  endfunction

  // ---------------------------------------------------------------------------
  // Stage 1: Zero-Cycle 17-bit Pre-Arbitration OOB Hard Gate
  // ---------------------------------------------------------------------------
  logic [8:0] port_oob;
  always_comb begin
    port_oob    = 9'd0;
    port_oob[0] = m0_wr_valid && (|m0_wr_addr[15:L1_ADDR_W]);
    port_oob[1] = m1_rd_valid && (|m1_rd_addr[15:L1_ADDR_W]);
    port_oob[2] = m2_wr_valid && (|m2_wr_addr[15:L1_ADDR_W]);
    port_oob[3] = m3_rd_valid && grp_addr_oob(m3_rd_addr, m3_rd_cnt);
    port_oob[4] = m4_rd_valid && grp_addr_oob(m4_rd_addr, m4_rd_cnt);
    port_oob[5] = m5_rd_valid && (|m5_rd_addr[15:L1_ADDR_W]);
    port_oob[6] = m6_wr_valid && (|m6_wr_addr[15:L1_ADDR_W]);
    port_oob[7] = m7_rd_valid && (|m7_rd_addr[15:L1_ADDR_W]);
    port_oob[8] = m8_wr_valid && (|m8_wr_addr[15:L1_ADDR_W]);
  end
  assign l1_oob_fault_o = |port_oob;

  // Decode M0..M8 bank IDs & M3/M4 4-lane addresses
  logic [3:0] m0_bank, m1_bank, m2_bank, m5_bank, m6_bank, m7_bank, m8_bank;
  assign m0_bank = addr_to_bank(m0_wr_addr);
  assign m1_bank = addr_to_bank(m1_rd_addr);
  assign m2_bank = addr_to_bank(m2_wr_addr);
  assign m5_bank = addr_to_bank(m5_rd_addr);
  assign m6_bank = addr_to_bank(m6_wr_addr);
  assign m7_bank = addr_to_bank(m7_rd_addr);
  assign m8_bank = addr_to_bank(m8_wr_addr);

  logic [L1_ADDR_W-1:0]  m3_lane_addr [0:3];
  logic [3:0]            m3_lane_bank [0:3];
  logic [BANK_ROW_W-1:0] m3_lane_row  [0:3];
  logic [3:0]            m3_lane_en;

  logic [L1_ADDR_W-1:0]  m4_lane_addr [0:3];
  logic [3:0]            m4_lane_bank [0:3];
  logic [BANK_ROW_W-1:0] m4_lane_row  [0:3];
  logic [3:0]            m4_lane_en;

  logic [15:0]           m3_bank_req;
  logic [15:0]           m4_bank_req;
  logic [BANK_ROW_W-1:0] m3_bank_row [0:15];
  logic [BANK_ROW_W-1:0] m4_bank_row [0:15];

  logic [8:0]            bank_req [0:15];

  always_comb begin
    for (int l = 0; l < 4; l = l + 1) begin
      m3_lane_addr[l] = m3_rd_addr[L1_ADDR_W-1:0] + L1_ADDR_W'(l);
      m3_lane_bank[l] = {m3_lane_addr[l][L1_ADDR_W-1 : L1_ADDR_W-2], m3_lane_addr[l][1:0]};
      m3_lane_row[l]  = m3_lane_addr[l][L1_ADDR_W-3 : 2];
      m3_lane_en[l]   = m3_rd_valid && !port_oob[3] && (3'(l) < m3_rd_cnt);

      m4_lane_addr[l] = m4_rd_addr[L1_ADDR_W-1:0] + L1_ADDR_W'(l);
      m4_lane_bank[l] = {m4_lane_addr[l][L1_ADDR_W-1 : L1_ADDR_W-2], m4_lane_addr[l][1:0]};
      m4_lane_row[l]  = m4_lane_addr[l][L1_ADDR_W-3 : 2];
      m4_lane_en[l]   = m4_rd_valid && !port_oob[4] && (3'(l) < m4_rd_cnt);
    end

    for (int b = 0; b < 16; b = b + 1) begin
      m3_bank_req[b] = 1'b0;
      m4_bank_req[b] = 1'b0;
      m3_bank_row[b] = '0;
      m4_bank_row[b] = '0;
      for (int l = 0; l < 4; l = l + 1) begin
        if (m3_lane_en[l] && (m3_lane_bank[l] == 4'(b))) begin
          m3_bank_req[b] = 1'b1;
          m3_bank_row[b] = m3_lane_row[l];
        end
        if (m4_lane_en[l] && (m4_lane_bank[l] == 4'(b))) begin
          m4_bank_req[b] = 1'b1;
          m4_bank_row[b] = m4_lane_row[l];
        end
      end

      bank_req[b]    = 9'd0;
      bank_req[b][0] = m0_wr_valid && !port_oob[0] && (m0_bank == 4'(b));
      bank_req[b][1] = m1_rd_valid && !port_oob[1] && (m1_bank == 4'(b));
      bank_req[b][2] = m2_wr_valid && !port_oob[2] && (m2_bank == 4'(b));
      bank_req[b][3] = m3_bank_req[b];
      bank_req[b][4] = m4_bank_req[b];
      bank_req[b][5] = m5_rd_valid && !port_oob[5] && (m5_bank == 4'(b));
      bank_req[b][6] = m6_wr_valid && !port_oob[6] && (m6_bank == 4'(b));
      bank_req[b][7] = m7_rd_valid && !port_oob[7] && (m7_bank == 4'(b));
      bank_req[b][8] = m8_wr_valid && !port_oob[8] && (m8_bank == 4'(b));
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 2: Parallel Per-Bank Round-Robin Arbiter & M3/M4 Atomic All-Win Grant
  // ---------------------------------------------------------------------------
  logic [8:0] rr_mask_q   [0:15];
  logic [8:0] bank_gnt_oh [0:15];
  logic [8:0] req_masked  [0:15];
  logic [8:0] gnt_masked  [0:15];
  logic [8:0] gnt_raw     [0:15];

  logic [15:0] m0_gnt_v, m1_gnt_v, m2_gnt_v, m3_gnt_v, m4_gnt_v;
  logic [15:0] m5_gnt_v, m6_gnt_v, m7_gnt_v, m8_gnt_v;

  always_comb begin
    for (int b = 0; b < 16; b = b + 1) begin
      req_masked[b]  = bank_req[b] & rr_mask_q[b];
      gnt_masked[b]  = prio_oh9(req_masked[b]);
      gnt_raw[b]     = prio_oh9(bank_req[b]);
      bank_gnt_oh[b] = (|req_masked[b]) ? gnt_masked[b] : gnt_raw[b];

      m0_gnt_v[b]    = bank_gnt_oh[b][0];
      m1_gnt_v[b]    = bank_gnt_oh[b][1];
      m2_gnt_v[b]    = bank_gnt_oh[b][2];
      m3_gnt_v[b]    = bank_gnt_oh[b][3];
      m4_gnt_v[b]    = bank_gnt_oh[b][4];
      m5_gnt_v[b]    = bank_gnt_oh[b][5];
      m6_gnt_v[b]    = bank_gnt_oh[b][6];
      m7_gnt_v[b]    = bank_gnt_oh[b][7];
      m8_gnt_v[b]    = bank_gnt_oh[b][8];
    end
  end

  // Atomic All-Win reduction for M3 & M4 (zero 16:1 muxes!)
  logic m3_all_won, m4_all_won;
  assign m3_all_won = m3_rd_valid && !port_oob[3] && (&((~m3_bank_req) | m3_gnt_v));
  assign m4_all_won = m4_rd_valid && !port_oob[4] && (&((~m4_bank_req) | m4_gnt_v));

  // Master Ready Outputs (zero 16:1 muxes; at most 1 bank granted per single-line port)
  assign m0_wr_ready = |m0_gnt_v;
  assign m1_rd_ready = |m1_gnt_v;
  assign m2_wr_ready = |m2_gnt_v;
  assign m3_rd_ready = m3_all_won;
  assign m4_rd_ready = m4_all_won;
  assign m5_rd_ready = |m5_gnt_v;
  assign m6_wr_ready = |m6_gnt_v;
  assign m7_rd_ready = |m7_gnt_v;
  assign m8_wr_ready = |m8_gnt_v;

  // SRAM Bank Control Mux (Direct One-Hot OR-Mux for Minimal Logic Depth)
  logic                  bank_en    [0:15];
  logic                  bank_we    [0:15];
  logic [31:0]           bank_wstrb [0:15];
  logic [BANK_ROW_W-1:0] bank_row   [0:15];
  logic [255:0]          bank_wdata [0:15];
  logic [255:0]          bank_rdata [0:15];
  logic [8:0]            bank_eff_g [0:15];

  logic [BANK_ROW_W-1:0] m0_row, m1_row, m2_row, m5_row, m6_row, m7_row, m8_row;
  assign m0_row = addr_to_row(m0_wr_addr);
  assign m1_row = addr_to_row(m1_rd_addr);
  assign m2_row = addr_to_row(m2_wr_addr);
  assign m5_row = addr_to_row(m5_rd_addr);
  assign m6_row = addr_to_row(m6_wr_addr);
  assign m7_row = addr_to_row(m7_rd_addr);
  assign m8_row = addr_to_row(m8_wr_addr);

  always_comb begin
    for (int b = 0; b < 16; b = b + 1) begin
      bank_eff_g[b]    = bank_gnt_oh[b];
      bank_eff_g[b][3] = bank_gnt_oh[b][3] && m3_all_won;
      bank_eff_g[b][4] = bank_gnt_oh[b][4] && m4_all_won;

      bank_en[b]    = |bank_eff_g[b];
      bank_we[b]    = bank_eff_g[b][0] | bank_eff_g[b][2] | bank_eff_g[b][6] | bank_eff_g[b][8];
      bank_wstrb[b] = ({32{bank_eff_g[b][0]}} & m0_wr_strb) |
                      ({32{bank_eff_g[b][2]}} & m2_wr_strb) |
                      ({32{bank_eff_g[b][6]}} & m6_wr_strb) |
                      ({32{bank_eff_g[b][8]}} & m8_wr_strb);
      bank_wdata[b] = ({256{bank_eff_g[b][0]}} & m0_wr_data) |
                      ({256{bank_eff_g[b][2]}} & m2_wr_data) |
                      ({256{bank_eff_g[b][6]}} & m6_wr_data) |
                      ({256{bank_eff_g[b][8]}} & m8_wr_data);
      bank_row[b]   = ({BANK_ROW_W{bank_eff_g[b][0]}} & m0_row) |
                      ({BANK_ROW_W{bank_eff_g[b][1]}} & m1_row) |
                      ({BANK_ROW_W{bank_eff_g[b][2]}} & m2_row) |
                      ({BANK_ROW_W{bank_eff_g[b][3]}} & m3_bank_row[b]) |
                      ({BANK_ROW_W{bank_eff_g[b][4]}} & m4_bank_row[b]) |
                      ({BANK_ROW_W{bank_eff_g[b][5]}} & m5_row) |
                      ({BANK_ROW_W{bank_eff_g[b][6]}} & m6_row) |
                      ({BANK_ROW_W{bank_eff_g[b][7]}} & m7_row) |
                      ({BANK_ROW_W{bank_eff_g[b][8]}} & m8_row);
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

  // ---------------------------------------------------------------------------
  // Stage 3: 1-Cycle Synchronous Read Response Tracking & RR Mask Update
  // ---------------------------------------------------------------------------
  logic       m1_rvalid_q, m3_rvalid_q, m4_rvalid_q, m5_rvalid_q, m7_rvalid_q;
  logic [3:0] m1_rbank_q, m5_rbank_q, m7_rbank_q;
  logic [3:0] m3_rbank_q [0:3];
  logic [3:0] m4_rbank_q [0:3];

  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      for (int b = 0; b < 16; b = b + 1) begin
        rr_mask_q[b] <= 9'b1_1111_1111;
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
          rr_mask_q[b] <= next_rr_mask(bank_gnt_oh[b]);
        end
      end

      m1_rvalid_q <= m1_rd_ready;
      m1_rbank_q  <= m1_bank;

      m3_rvalid_q <= m3_rd_ready;
      for (int l = 0; l < 4; l = l + 1) begin
        m3_rbank_q[l] <= m3_lane_bank[l];
      end

      m4_rvalid_q <= m4_rd_ready;
      for (int l = 0; l < 4; l = l + 1) begin
        m4_rbank_q[l] <= m4_lane_bank[l];
      end

      m5_rvalid_q <= m5_rd_ready;
      m5_rbank_q  <= m5_bank;

      m7_rvalid_q <= m7_rd_ready;
      m7_rbank_q  <= m7_bank;
    end
  end

  assign m1_rd_rvalid = m1_rvalid_q;
  assign m1_rd_rdata  = bank_rdata[m1_rbank_q];

  assign m3_rd_rvalid          = m3_rvalid_q;
  assign m3_rd_rdata[255:0]    = bank_rdata[m3_rbank_q[0]];
  assign m3_rd_rdata[511:256]  = bank_rdata[m3_rbank_q[1]];
  assign m3_rd_rdata[767:512]  = bank_rdata[m3_rbank_q[2]];
  assign m3_rd_rdata[1023:768] = bank_rdata[m3_rbank_q[3]];

  assign m4_rd_rvalid          = m4_rvalid_q;
  assign m4_rd_rdata[255:0]    = bank_rdata[m4_rbank_q[0]];
  assign m4_rd_rdata[511:256]  = bank_rdata[m4_rbank_q[1]];
  assign m4_rd_rdata[767:512]  = bank_rdata[m4_rbank_q[2]];
  assign m4_rd_rdata[1023:768] = bank_rdata[m4_rbank_q[3]];

  assign m5_rd_rvalid = m5_rvalid_q;
  assign m5_rd_rdata  = bank_rdata[m5_rbank_q];

  assign m7_rd_rvalid = m7_rvalid_q;
  assign m7_rd_rdata  = bank_rdata[m7_rbank_q];

endmodule
