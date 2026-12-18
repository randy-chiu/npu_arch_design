// Seat 4: MXU (Tile-Streaming 16 x PHYS_K0 x 16 INT8 MAC Reduction Tree + 2KB IBUF_A/B +
//         2x Ping-Pong Hot Accumulator Registers + Dual-Bank 32KB ACC SRAM)
// Supports compile-time PHYS_K0 in {8, 4, 2} with 100% Bit-Exact Identical ACC Output!
// Strictly aligned with rtl/docs/p1_mas_pinlist.md §3.4 & PM Ruling #23 (P1-2)
`include "npu_p1_pkg.sv"

module mxu_top #(
    parameter int unsigned PHYS_K0 = NPU_GEN1_PHYS_K0, // 8 (4T) | 4 (KV260-3A) | 2 (KV260-Iter1)
    parameter int unsigned L1_KB   = NPU_GEN1_L1_KB
) (
    input  logic          clk_core,
    input  logic          rst_core_n,
    input  logic          soft_rst_i,

    // MXU Snapshot Command Interface
    input  logic          cmd_valid_i,
    output logic          cmd_ready_o,
    input  npu_mxu_cmd_t  cmd_i,

    // L1 Crossbar 4-Line Group Read Port M3 (Activation A)
    output logic          l1_a_rd_valid_o,
    input  logic          l1_a_rd_ready_i,
    output logic [15:0]   l1_a_rd_addr_o,
    output logic [2:0]    l1_a_rd_cnt_o,
    input  logic          l1_a_rd_rvalid_i,
    input  logic [1023:0] l1_a_rd_rdata_i,

    // L1 Crossbar 4-Line Group Read Port M4 (Fractal Weight B)
    output logic          l1_b_rd_valid_o,
    input  logic          l1_b_rd_ready_i,
    output logic [15:0]   l1_b_rd_addr_o,
    output logic [2:0]    l1_b_rd_cnt_o,
    input  logic          l1_b_rd_rvalid_i,
    input  logic [1023:0] l1_b_rd_rdata_i,

    // Dual-Bank ACC Read Port (Exposed to PPU)
    input  logic          ppu_acc_rd_valid_i,
    output logic          ppu_acc_rd_ready_o,
    input  logic          ppu_acc_rd_bank_i,
    input  logic [7:0]    ppu_acc_rd_addr_i,
    output logic          ppu_acc_rd_rvalid_o,
    output logic [511:0]  ppu_acc_rd_data_o,

    // Status & Fault Reporting
    output logic          pipe_busy_o,
    output logic          pipe_idle_o,
    output logic          fault_valid_o,
    output logic [6:0]    fault_irq_mask_o
);

  localparam int unsigned FOLD_STEPS   = NPU_K0 / PHYS_K0; // 1 (K0=8), 2 (K0=4), 4 (K0=2)
  localparam int unsigned L1_MAX_LINES = (L1_KB * 1024) / NPU_L1_LINE_BYTES;

  logic _unused_ok;
  assign _unused_ok = &{1'b0, cmd_i.hdr, cmd_i.act_dtype, cmd_i.wgt_dtype,
                        cmd_q.hdr, cmd_q.act_dtype, cmd_q.wgt_dtype, cur_tile_idx[15:4]};

  // Dual-Bank 32KB ACC SRAM Instance
  logic         acc_mxu_en;
  logic         acc_mxu_we;
  logic         acc_mxu_bank;
  logic [7:0]   acc_mxu_addr;
  logic [511:0] acc_mxu_wdata;
  logic         acc_mxu_rvalid;
  logic [511:0] acc_mxu_rdata;

  acc_dual_bank_32kb u_acc_sram (
      .clk           (clk_core),
      .rst_n         (rst_core_n),
      .mxu_en        (acc_mxu_en),
      .mxu_we        (acc_mxu_we),
      .mxu_bank      (acc_mxu_bank),
      .mxu_addr      (acc_mxu_addr),
      .mxu_wdata     (acc_mxu_wdata),
      .mxu_rvalid    (acc_mxu_rvalid),
      .mxu_rdata     (acc_mxu_rdata),
      .ppu_rd_valid  (ppu_acc_rd_valid_i),
      .ppu_rd_ready  (ppu_acc_rd_ready_o),
      .ppu_rd_bank   (ppu_acc_rd_bank_i),
      .ppu_rd_addr   (ppu_acc_rd_addr_i),
      .ppu_rd_rvalid (ppu_acc_rd_rvalid_o),
      .ppu_rd_data   (ppu_acc_rd_data_o)
  );

  // ===========================================================================
  // 2 x Ping-Pong Hot Tile Accumulator Registers (2 x 16 x 16 x 32-bit = 2 KB FF)
  // ===========================================================================
  logic signed [31:0] acc_reg0 [0:15][0:15];
  logic signed [31:0] acc_reg1 [0:15][0:15];

  // IBUF_A: 2 KB strip cache (64 x 32B lines; holds up to 16 rows x 128B = 16 k_tiles)
  //         For stride > 4 lines/row, holds 16 rows x 32B (4 k_tiles) per k_blk.
  logic [255:0] ibuf_a_lines [0:63];
  // IBUF_B: 2 x 128B Ping-Pong micro-tile buffer (holds 2 x [8x16] fractal blocks)
  logic [1023:0] ibuf_b_buf  [0:1];
  logic          ibuf_b_vld_q [0:1];

  // ===========================================================================
  // Command & Loop State
  // ===========================================================================
  typedef enum logic [2:0] {
    MXU_IDLE        = 3'd0,
    MXU_CHK_BOUNDS  = 3'd1,
    MXU_FILL_A      = 3'd2,
    MXU_PRELOAD_ACC = 3'd3,
    MXU_COMPUTE     = 3'd4,
    MXU_DRAIN_WAIT  = 3'd5
  } mxu_state_e;

  mxu_state_e   state_q;
  npu_mxu_cmd_t cmd_q;
  logic         acc_bank_q;
  logic [7:0]   acc_base_row_q;
  logic [15:0]  a_row_stride_q;
  logic         a_fast_mode_q;   // 1 when a_row_stride <= 4 (entire 16 x K strip fits in 2KB IBUF_A)

  logic [13:0]  m_idx_q;
  logic [13:0]  n_idx_q;
  logic [13:0]  k_idx_q;
  logic [2:0]   sub_k_q;
  logic         act_buf_q;       // 0 or 1: active hot acc_reg for current (m_t, n_t) tile

  // A Prefetch State
  logic         a_loaded_q;      // 1 when current (m_t, k_blk) is resident in ibuf_a_lines
  logic [13:0]  a_loaded_kblk_q; // k_t >> 2 currently cached (for slow mode)
  logic [6:0]   a_fetch_idx_q;   // line index 0..64 being fetched
  logic [6:0]   a_fetch_tot_q;   // total lines to fetch (16..64)
  logic         a_req_inflight_q;
  logic [5:0]   a_rsp_idx_q;
  logic [2:0]   a_rsp_cnt_q;

  // B Prefetch State (streams 4-line fractal (k_t, n_t) micro-tiles ahead of compute)
  logic [13:0]  b_pref_k_q;
  logic         b_pref_slot_q;
  logic         b_pref_inflight_q;
  logic         b_pref_rsp_slot_q;
  logic         b_comp_slot_q;

  // Background ACC Flush State (writes completed hot acc_reg -> ACC_BANK in 16 cycles)
  logic         flush_busy_q;
  logic         flush_buf_q;
  logic [7:0]   flush_tile_row_q;
  logic [3:0]   flush_row_q;

  // Preload ACC State (reads 16 rows from ACC_BANK -> hot acc_reg when acc_en == 1)
  logic [4:0]   pre_req_row_q;
  logic [4:0]   pre_rsp_row_q;

  logic         fault_oob_q;

  // Derived Tile Row & Bounds Check
  logic         acc_in_b0, acc_in_b1;
  logic [15:0]  acc_off_lines;
  logic [31:0]  acc_need_lines;
  logic [31:0]  a_need_lines;
  logic [31:0]  b_need_lines;
  logic         bounds_oob;

  assign acc_in_b0      = (cmd_q.acc_dst >= NPU_ADDR_ACC_BANK0_BASE) && (cmd_q.acc_dst <= NPU_ADDR_ACC_BANK0_END);
  assign acc_in_b1      = (cmd_q.acc_dst >= NPU_ADDR_ACC_BANK1_BASE) && (cmd_q.acc_dst <= NPU_ADDR_ACC_BANK1_END);
  assign acc_off_lines  = cmd_q.acc_dst[11] ? (cmd_q.acc_dst - NPU_ADDR_ACC_BANK1_BASE)
                                            : (cmd_q.acc_dst - NPU_ADDR_ACC_BANK0_BASE);
  assign acc_need_lines = {18'd0, cmd_q.m_tiles} * {18'd0, cmd_q.n_tiles} * 32'd32;
  assign a_need_lines   = {18'd0, cmd_q.m_tiles} * 32'd16 * {16'd0, a_row_stride_q};
  assign b_need_lines   = {18'd0, cmd_q.k_tiles} * {18'd0, cmd_q.n_tiles} * 32'd4;

  assign bounds_oob     = !(acc_in_b0 || acc_in_b1) ||
                          (({16'd0, acc_off_lines} + acc_need_lines) > 32'd512) ||
                          (({16'd0, cmd_q.l1_a} + a_need_lines) > L1_MAX_LINES) ||
                          (({16'd0, cmd_q.l1_b} + b_need_lines) > L1_MAX_LINES);

  // Current output tile ACC base row (16 rows per tile)
  logic [7:0] cur_tile_acc_row;
  logic [15:0] cur_tile_idx;
  assign cur_tile_idx     = ({2'd0, m_idx_q} * {2'd0, cmd_q.n_tiles}) + {2'd0, n_idx_q};
  assign cur_tile_acc_row = acc_base_row_q + {cur_tile_idx[3:0], 4'd0};

  // ===========================================================================
  // L1 A & B Read Port Driving
  // ===========================================================================
  logic [15:0] a_req_addr_c;
  logic [2:0]  a_req_cnt_c;
  logic [6:0]  rem_a_c;
  always_comb begin
    rem_a_c = a_fetch_tot_q - a_fetch_idx_q;
    if (a_fast_mode_q) begin
      a_req_cnt_c  = (rem_a_c >= 7'd4) ? 3'd4 : rem_a_c[2:0];
      a_req_addr_c = cmd_q.l1_a + ({2'd0, m_idx_q} * 16'd16 * a_row_stride_q) + {9'd0, a_fetch_idx_q};
    end else begin
      a_req_cnt_c  = 3'd1;
      a_req_addr_c = cmd_q.l1_a + (({2'd0, m_idx_q} * 16'd16 + {9'd0, a_fetch_idx_q}) * a_row_stride_q)
                     + {4'd0, k_idx_q[13:2]};
    end
  end

  assign l1_a_rd_valid_o = (state_q == MXU_FILL_A) && (a_fetch_idx_q < a_fetch_tot_q);
  assign l1_a_rd_addr_o  = a_req_addr_c;
  assign l1_a_rd_cnt_o   = a_req_cnt_c;

  // B Prefetch runs in parallel during MXU_COMPUTE (and starts in MXU_FILL_A / MXU_PRELOAD_ACC for k=0!)
  // Fully pipelined 1-cycle L1 read: can issue to opposite slot while previous slot is in flight
  logic b_slot_free;
  assign b_slot_free     = (!ibuf_b_vld_q[b_pref_slot_q] ||
                            (comp_fire && comp_is_last_subk && !comp_is_last_k && (b_comp_slot_q == b_pref_slot_q))) &&
                           !(b_pref_inflight_q && (b_pref_rsp_slot_q == b_pref_slot_q));
  logic b_can_pref;
  assign b_can_pref      = ((state_q == MXU_COMPUTE) || (state_q == MXU_FILL_A) || (state_q == MXU_PRELOAD_ACC)) &&
                           (b_pref_k_q < cmd_q.k_tiles) &&
                           b_slot_free;
  assign l1_b_rd_valid_o = b_can_pref;
  assign l1_b_rd_addr_o  = cmd_q.l1_b + (({2'd0, b_pref_k_q} * {2'd0, cmd_q.n_tiles} + {2'd0, n_idx_q}) * 16'd4);
  assign l1_b_rd_cnt_o   = 3'd4;

  // ===========================================================================
  // ACC SRAM Port Control (Flush has priority when busy; Preload uses ACC when !flush_busy)
  // ===========================================================================
  logic [511:0] flush_row_vec;
  always_comb begin
    for (int n0 = 0; n0 < 16; n0 = n0 + 1) begin
      flush_row_vec[n0*32 +: 32] = flush_buf_q ? acc_reg1[flush_row_q][n0] : acc_reg0[flush_row_q][n0];
    end
  end

  always_comb begin
    acc_mxu_en    = 1'b0;
    acc_mxu_we    = 1'b0;
    acc_mxu_bank  = acc_bank_q;
    acc_mxu_addr  = 8'd0;
    acc_mxu_wdata = flush_row_vec;

    if (flush_busy_q) begin
      acc_mxu_en   = 1'b1;
      acc_mxu_we   = 1'b1;
      acc_mxu_addr = flush_tile_row_q + {4'd0, flush_row_q};
    end else if ((state_q == MXU_PRELOAD_ACC) && (pre_req_row_q < 5'd16)) begin
      acc_mxu_en   = 1'b1;
      acc_mxu_we   = 1'b0;
      acc_mxu_addr = cur_tile_acc_row + {4'd0, pre_req_row_q[3:0]};
    end
  end

  // ===========================================================================
  // 16 x PHYS_K0 x 16 Signed INT8 MAC Reduction Tree (Combinational Stage)
  // ===========================================================================
  logic signed [7:0]  mac_a [0:15][0:PHYS_K0-1];
  logic signed [7:0]  mac_b [0:PHYS_K0-1][0:15];
  logic signed [31:0] mac_psum [0:15][0:15];

  logic [2:0] k_sub_base;
  assign k_sub_base = 3'(sub_k_q * 3'(PHYS_K0));

  logic [5:0]         mac_a_lidx;
  logic [4:0]         mac_a_boff;
  logic [2:0]         mac_k0_idx;
  logic signed [15:0] mac_prod_tmp;
  logic signed [31:0] mac_acc_tmp;

  always_comb begin
    mac_a_lidx   = 6'd0;
    mac_a_boff   = 5'd0;
    mac_k0_idx   = 3'd0;
    mac_prod_tmp = 16'sd0;
    mac_acc_tmp  = 32'sd0;

    // Extract A[m0][k_sub_base + pk] from ibuf_a_lines
    for (int m0 = 0; m0 < 16; m0 = m0 + 1) begin
      if (a_fast_mode_q) begin
        mac_a_lidx = 6'(m0) * a_row_stride_q[5:0] + {4'd0, k_idx_q[3:2]};
      end else begin
        mac_a_lidx = 6'(m0);
      end
      mac_a_boff = {k_idx_q[1:0], 3'b000};
      for (int pk = 0; pk < PHYS_K0; pk = pk + 1) begin
        mac_a[m0][pk] = $signed(ibuf_a_lines[mac_a_lidx][(mac_a_boff + 5'(k_sub_base) + 5'(pk))*8 +: 8]);
      end
    end

    // Extract B[k_sub_base + pk][n0] from ibuf_b_buf[b_comp_slot_q]
    for (int pk = 0; pk < PHYS_K0; pk = pk + 1) begin
      mac_k0_idx = k_sub_base + 3'(pk);
      for (int n0 = 0; n0 < 16; n0 = n0 + 1) begin
        mac_b[pk][n0] = $signed(ibuf_b_buf[b_comp_slot_q][({mac_k0_idx, 4'(n0)})*8 +: 8]);
      end
    end

    // 16 x PHYS_K0 x 16 Signed INT8 Multiply-Accumulate Reduction Tree
    for (int m0 = 0; m0 < 16; m0 = m0 + 1) begin
      for (int n0 = 0; n0 < 16; n0 = n0 + 1) begin
        mac_acc_tmp = 32'sd0;
        for (int pk = 0; pk < PHYS_K0; pk = pk + 1) begin
          mac_prod_tmp = $signed({{8{mac_a[m0][pk][7]}}, mac_a[m0][pk]}) *
                         $signed({{8{mac_b[pk][n0][7]}}, mac_b[pk][n0]});
          mac_acc_tmp  = mac_acc_tmp + $signed({{16{mac_prod_tmp[15]}}, mac_prod_tmp});
        end
        mac_psum[m0][n0] = mac_acc_tmp;
      end
    end
  end

  // Compute Step Fire Condition
  logic a_ready_for_k;
  assign a_ready_for_k = a_loaded_q && (a_fast_mode_q || (a_loaded_kblk_q == {2'd0, k_idx_q[13:2]}));

  logic comp_fire;
  assign comp_fire = (state_q == MXU_COMPUTE) && a_ready_for_k && ibuf_b_vld_q[b_comp_slot_q];

  logic comp_is_last_subk, comp_is_last_k, comp_is_first_step;
  assign comp_is_last_subk  = (sub_k_q == 3'(FOLD_STEPS - 1));
  assign comp_is_last_k     = comp_is_last_subk && ((k_idx_q + 14'd1) >= cmd_q.k_tiles);
  assign comp_is_first_step = (k_idx_q == 14'd0) && (sub_k_q == 3'd0) && !cmd_q.acc_en;

  // Next Tile Coordinates
  logic        tile_is_last_n, tile_is_last_m;
  logic [13:0] next_m_idx, next_n_idx;
  assign tile_is_last_n = ((n_idx_q + 14'd1) >= cmd_q.n_tiles);
  assign tile_is_last_m = ((m_idx_q + 14'd1) >= cmd_q.m_tiles);
  assign next_n_idx     = tile_is_last_n ? 14'd0 : (n_idx_q + 14'd1);
  assign next_m_idx     = tile_is_last_n ? (m_idx_q + 14'd1) : m_idx_q;

  assign cmd_ready_o      = (state_q == MXU_IDLE);
  assign pipe_busy_o      = (state_q != MXU_IDLE);
  assign pipe_idle_o      = (state_q == MXU_IDLE) && !flush_busy_q;
  assign fault_valid_o    = fault_oob_q;
  assign fault_irq_mask_o = fault_oob_q ? (7'd1 << IRQ_BIT_L1_OOB) : 7'd0;

  // ===========================================================================
  // Main Sequential FSM
  // ===========================================================================
  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      state_q           <= MXU_IDLE;
      cmd_q             <= '0;
      acc_bank_q        <= 1'b0;
      acc_base_row_q    <= 8'd0;
      a_row_stride_q    <= 16'd0;
      a_fast_mode_q     <= 1'b0;
      m_idx_q           <= 14'd0;
      n_idx_q           <= 14'd0;
      k_idx_q           <= 14'd0;
      sub_k_q           <= 3'd0;
      act_buf_q         <= 1'b0;
      a_loaded_q        <= 1'b0;
      a_loaded_kblk_q   <= 14'd0;
      a_fetch_idx_q     <= 7'd0;
      a_fetch_tot_q     <= 7'd0;
      a_req_inflight_q  <= 1'b0;
      a_rsp_idx_q       <= 6'd0;
      a_rsp_cnt_q       <= 3'd0;
      b_pref_k_q        <= 14'd0;
      b_pref_slot_q     <= 1'b0;
      b_pref_inflight_q <= 1'b0;
      b_pref_rsp_slot_q <= 1'b0;
      b_comp_slot_q     <= 1'b0;
      ibuf_b_vld_q[0]   <= 1'b0;
      ibuf_b_vld_q[1]   <= 1'b0;
      flush_busy_q      <= 1'b0;
      flush_buf_q       <= 1'b0;
      flush_tile_row_q  <= 8'd0;
      flush_row_q       <= 4'd0;
      pre_req_row_q     <= 5'd0;
      pre_rsp_row_q     <= 5'd0;
      fault_oob_q       <= 1'b0;
    end else if (soft_rst_i) begin
      state_q           <= MXU_IDLE;
      a_loaded_q        <= 1'b0;
      a_req_inflight_q  <= 1'b0;
      b_pref_inflight_q <= 1'b0;
      ibuf_b_vld_q[0]   <= 1'b0;
      ibuf_b_vld_q[1]   <= 1'b0;
      flush_busy_q      <= 1'b0;
      fault_oob_q       <= 1'b0;
    end else begin
      fault_oob_q <= 1'b0;

      // -----------------------------------------------------------------------
      // Background ACC Flush Progress (16 cycles per tile)
      // -----------------------------------------------------------------------
      if (flush_busy_q) begin
        if (flush_row_q == 4'd15) begin
          flush_busy_q <= 1'b0;
          flush_row_q  <= 4'd0;
        end else begin
          flush_row_q  <= flush_row_q + 4'd1;
        end
      end

      // -----------------------------------------------------------------------
      // L1 A & B Prefetch Handshake & Response Capture (1-cycle pipelined SRAM)
      // -----------------------------------------------------------------------
      a_req_inflight_q <= (l1_a_rd_valid_o && l1_a_rd_ready_i);
      if (l1_a_rd_valid_o && l1_a_rd_ready_i) begin
        a_rsp_idx_q      <= a_fetch_idx_q[5:0];
        a_rsp_cnt_q      <= a_req_cnt_c;
        a_fetch_idx_q    <= a_fetch_idx_q + {4'd0, a_req_cnt_c};
      end
      if (l1_a_rd_rvalid_i) begin
        for (int l = 0; l < 4; l = l + 1) begin
          if (3'(l) < a_rsp_cnt_q) begin
            ibuf_a_lines[a_rsp_idx_q + 6'(l)] <= l1_a_rd_rdata_i[l*256 +: 256];
          end
        end
      end

      b_pref_inflight_q <= (l1_b_rd_valid_o && l1_b_rd_ready_i);
      if (l1_b_rd_valid_o && l1_b_rd_ready_i) begin
        b_pref_rsp_slot_q <= b_pref_slot_q;
        b_pref_slot_q     <= ~b_pref_slot_q;
        b_pref_k_q        <= b_pref_k_q + 14'd1;
      end
      if (l1_b_rd_rvalid_i) begin
        ibuf_b_buf[b_pref_rsp_slot_q]  <= l1_b_rd_rdata_i;
        ibuf_b_vld_q[b_pref_rsp_slot_q]<= 1'b1;
      end

      // -----------------------------------------------------------------------
      // Main MXU Control FSM
      // -----------------------------------------------------------------------
      case (state_q)
        MXU_IDLE: begin
          if (cmd_valid_i && cmd_ready_o) begin
            cmd_q          <= cmd_i;
            acc_bank_q     <= cmd_i.acc_dst[11];
            acc_base_row_q <= cmd_i.acc_dst[8:1];
            a_row_stride_q <= ({2'd0, cmd_i.k_tiles} * 16'd8 + 16'd31) >> 5;
            a_fast_mode_q  <= ((({2'd0, cmd_i.k_tiles} * 16'd8 + 16'd31) >> 5) <= 16'd4);
            m_idx_q        <= 14'd0;
            n_idx_q        <= 14'd0;
            k_idx_q        <= 14'd0;
            sub_k_q        <= 3'd0;
            act_buf_q      <= 1'b0;
            a_loaded_q     <= 1'b0;
            ibuf_b_vld_q[0]<= 1'b0;
            ibuf_b_vld_q[1]<= 1'b0;
            b_pref_k_q     <= 14'd0;
            b_pref_slot_q  <= 1'b0;
            b_comp_slot_q  <= 1'b0;
            if (cmd_i.m_tiles == 14'd0 || cmd_i.n_tiles == 14'd0 || cmd_i.k_tiles == 14'd0) begin
              state_q <= MXU_IDLE;
            end else begin
              state_q <= MXU_CHK_BOUNDS;
            end
          end
        end

        MXU_CHK_BOUNDS: begin
          if (bounds_oob) begin
            fault_oob_q <= 1'b1;
            state_q     <= MXU_IDLE;
          end else begin
            a_fetch_idx_q <= 7'd0;
            a_fetch_tot_q <= a_fast_mode_q ? {a_row_stride_q[2:0], 4'd0} : 7'd16;
            state_q       <= MXU_FILL_A;
          end
        end

        MXU_FILL_A: begin
          if (!a_req_inflight_q && !l1_a_rd_rvalid_i && (a_fetch_idx_q >= a_fetch_tot_q)) begin
            a_loaded_q      <= 1'b1;
            a_loaded_kblk_q <= {2'd0, k_idx_q[13:2]};
            if (cmd_q.acc_en && (k_idx_q == 14'd0)) begin
              pre_req_row_q <= 5'd0;
              pre_rsp_row_q <= 5'd0;
              state_q       <= MXU_PRELOAD_ACC;
            end else begin
              state_q <= MXU_COMPUTE;
            end
          end
        end

        MXU_PRELOAD_ACC: begin
          if (!flush_busy_q && (pre_req_row_q < 5'd16)) begin
            pre_req_row_q <= pre_req_row_q + 5'd1;
          end
          if (acc_mxu_rvalid) begin
            for (int n0 = 0; n0 < 16; n0 = n0 + 1) begin
              if (act_buf_q == 1'b0) begin
                acc_reg0[pre_rsp_row_q[3:0]][n0] <= $signed(acc_mxu_rdata[n0*32 +: 32]);
              end else begin
                acc_reg1[pre_rsp_row_q[3:0]][n0] <= $signed(acc_mxu_rdata[n0*32 +: 32]);
              end
            end
            pre_rsp_row_q <= pre_rsp_row_q + 5'd1;
            if (pre_rsp_row_q == 5'd15) begin
              state_q <= MXU_COMPUTE;
            end
          end
        end

        MXU_COMPUTE: begin
          // Slow-mode A block reload when k_idx crosses a 4-k_tile boundary
          if (!a_ready_for_k) begin
            a_fetch_idx_q <= 7'd0;
            a_fetch_tot_q <= 7'd16;
            state_q       <= MXU_FILL_A;
          end else if (comp_fire) begin
            // Cannot launch final step & swap into next hot buffer if previous flush is still busy!
            if (comp_is_last_k && flush_busy_q) begin
              // Stall 1 cycle until flush finishes so ping-pong hot reg is free
            end else begin
              // Accumulate partial sums into active hot tile register
              for (int m0 = 0; m0 < 16; m0 = m0 + 1) begin
                for (int n0 = 0; n0 < 16; n0 = n0 + 1) begin
                  if (act_buf_q == 1'b0) begin
                    acc_reg0[m0][n0] <= (comp_is_first_step ? 32'sd0 : acc_reg0[m0][n0]) + mac_psum[m0][n0];
                  end else begin
                    acc_reg1[m0][n0] <= (comp_is_first_step ? 32'sd0 : acc_reg1[m0][n0]) + mac_psum[m0][n0];
                  end
                end
              end

              if (!comp_is_last_subk) begin
                sub_k_q <= sub_k_q + 3'd1;
              end else begin
                sub_k_q                     <= 3'd0;
                ibuf_b_vld_q[b_comp_slot_q] <= 1'b0;
                b_comp_slot_q               <= ~b_comp_slot_q;

                if (!comp_is_last_k) begin
                  k_idx_q <= k_idx_q + 14'd1;
                end else begin
                  // Finished current (m_t, n_t) tile -> launch 16-cycle background flush!
                  flush_busy_q     <= 1'b1;
                  flush_buf_q      <= act_buf_q;
                  flush_tile_row_q <= cur_tile_acc_row;
                  flush_row_q      <= 4'd0;
                  act_buf_q        <= ~act_buf_q;

                  if (tile_is_last_n && tile_is_last_m) begin
                    state_q <= MXU_DRAIN_WAIT;
                  end else begin
                    m_idx_q         <= next_m_idx;
                    n_idx_q         <= next_n_idx;
                    k_idx_q         <= 14'd0;
                    b_pref_k_q      <= 14'd0;
                    b_pref_slot_q   <= 1'b0;
                    b_comp_slot_q   <= 1'b0;
                    ibuf_b_vld_q[0] <= 1'b0;
                    ibuf_b_vld_q[1] <= 1'b0;

                    if (tile_is_last_n || !a_fast_mode_q) begin
                      // New m_t (or slow mode): need to load A strip
                      a_loaded_q    <= 1'b0;
                      a_fetch_idx_q <= 7'd0;
                      a_fetch_tot_q <= a_fast_mode_q ? {a_row_stride_q[2:0], 4'd0} : 7'd16;
                      state_q       <= MXU_FILL_A;
                    end else if (cmd_q.acc_en) begin
                      pre_req_row_q <= 5'd0;
                      pre_rsp_row_q <= 5'd0;
                      state_q       <= MXU_PRELOAD_ACC;
                    end
                  end
                end
              end
            end
          end
        end

        MXU_DRAIN_WAIT: begin
          // Wait until final 16-cycle ACC flush + any in-flight B prefetch complete
          if (!flush_busy_q && !b_pref_inflight_q) begin
            state_q <= MXU_IDLE;
          end
        end

        default: state_q <= MXU_IDLE;
      endcase
    end
  end

endmodule
