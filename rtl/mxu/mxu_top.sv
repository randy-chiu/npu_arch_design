// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §3.1, §3.2.1, §3.2.2, §3.2.3, §3.2.4, §3.3, §7.2.2, 附录 A, 附录 C
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 4: MXU (3-Stage Pipelined 16 x PHYS_K0 x 16 Signed INT8 mac_pe Array +
//         OPT-I2-04/ECO-21C-04 4KB Diagonal-Interleaved 8x(32x128b) 1R1W IBUF_A (4 Slots) + 64B Pairing Buffer +
//         Continuous 2x128B Ping-Pong IBUF_B + 1KB PREG/1KB Aux Flush/Preload + Dual-Bank 32KB ACC)
// Supports compile-time PHYS_K0 in {8, 4, 2} with 100% Bit-Exact Identical ACC Output!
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
  localparam int unsigned SLICE_SLOTS  = 4;                // 4 x 1 KB K-slice slots = 4 KB IBUF_A

  // Bounded 5-bit x 13-bit shift-and-add helper for MXU_IDLE pre-registered bounds check
  // (Eliminates wide combinational $mul cells in control/bounds path)
  function automatic logic [17:0] mul5x13(input logic [4:0] a5, input logic [12:0] b13);
    logic [17:0] p0, p1, p2, p3, p4;
    logic [17:0] s0, s1;
    p0      = a5[0] ? {5'd0, b13}       : 18'd0;
    p1      = a5[1] ? {4'd0, b13, 1'd0} : 18'd0;
    p2      = a5[2] ? {3'd0, b13, 2'd0} : 18'd0;
    p3      = a5[3] ? {2'd0, b13, 3'd0} : 18'd0;
    p4      = a5[4] ? {1'd0, b13, 4'd0} : 18'd0;
    s0      = p0 + p1;
    s1      = p2 + p3;
    mul5x13 = (s0 + s1) + p4;
  endfunction

  logic _unused_ok;
  assign _unused_ok = &{1'b0, cmd_i.hdr, cmd_i.act_dtype, cmd_i.wgt_dtype,
                        cmd_q.hdr, cmd_q.act_dtype, cmd_q.wgt_dtype,
                        cmd_mn_prod_c[17:10], cmd_ma_prod_c[17:16],
                        cmd_num_slices_c[15:11], next_m_idx[13:4],
                        m_idx_q[13:4], a_m_stride_q[3:0]};

  // ===========================================================================
  // Dual-Bank 32KB ACC SRAM Instance
  // ===========================================================================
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
  // OPT-I2-04 + CONTRACT-ECO-21C-04: 4 KB IBUF_A Diagonal-Interleaved 8 x (32 x 128b) 1R1W Macro
  // 4 K-Slice Slots (1 KB each) + 64 B Even-Row Pairing Buffer
  // ===========================================================================
  logic          ibuf_a_wr_en;
  logic [1:0]    ibuf_a_wr_slot;
  logic [2:0]    ibuf_a_wr_g;
  logic [511:0]  ibuf_a_wr_even;
  logic [511:0]  ibuf_a_wr_odd;
  logic          ibuf_a_rd_en;
  logic [1:0]    ibuf_a_rd_slot;
  logic [2:0]    ibuf_a_rd_c;
  logic [1023:0] ibuf_a_rd_col;

  ibuf_a_diag_8x256b #(
      .SLICE_SLOTS   (SLICE_SLOTS)
  ) u_ibuf_a_diag (
      .clk           (clk_core),
      .wr_en_i       (ibuf_a_wr_en),
      .wr_slot_i     (ibuf_a_wr_slot),
      .wr_g_i        (ibuf_a_wr_g),
      .wr_row_even_i (ibuf_a_wr_even),
      .wr_row_odd_i  (ibuf_a_wr_odd),
      .rd_en_i       (ibuf_a_rd_en),
      .rd_slot_i     (ibuf_a_rd_slot),
      .rd_c_i        (ibuf_a_rd_c),
      .rd_col_data_o (ibuf_a_rd_col)
  );

  // ===========================================================================
  // Bulk Datapath Storage Registers (NO async reset; gated by reset-controlled FSM)
  //   - aux_reg:        16x16x32b (1 KB) background ACC flush / ACC preload buffer
  //   - row_even_buf_q: 512b (64 B) even-row pairing buffer for K_t > 64 refill
  //   - ibuf_b_buf:     2x1024b (256 B) continuous ping-pong fractal weight buffer
  // ===========================================================================
  logic signed [31:0] aux_reg        [0:15][0:15];
  logic [511:0]       row_even_buf_q;
  logic [1023:0]      ibuf_b_buf     [0:1];
  logic               ibuf_b_vld_q   [0:1];

  // ===========================================================================
  // Command, Loop & Precomputed Address Recurrence State (Async-Reset Control)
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
  logic [15:0]  a_row_stride_q;
  logic [10:0]  num_slices_q;    // ceil(k_tiles / 8) = number of 64B K-slices

  // Pre-registered bounds-check products (latched on MXU_IDLE -> MXU_CHK_BOUNDS)
  logic         chk_dim_oob_q;
  logic [9:0]   chk_mn_q;
  logic [15:0]  chk_ma_q;
  logic [17:0]  chk_kn_q;

  // Tile Loop Counters & Running Recurrence Addresses (zero combinational multipliers)
  logic [13:0]  m_idx_q;
  logic [13:0]  n_idx_q;
  logic [13:0]  k_idx_q;
  logic [13:0]  m_last_q;
  logic [13:0]  n_last_q;
  logic [13:0]  k_last_q;
  logic [2:0]   sub_k_q;
  logic [7:0]   cur_tile_acc_row_q;
  logic [15:0]  a_m_base_q;
  logic [15:0]  a_m_next_base_q;
  logic [15:0]  a_cur_s_addr_q;
  logic [15:0]  a_m_stride_q;

  // OPT-I2-04/ECO-21C-04: 4-Slot IBUF_A Tag Table & Background Refill Engine
  //   - num_slices <= 4 (K_t <= 256): full row-band residency across n_tiles (0 eviction)
  //   - num_slices >= 5 (K_t > 256):  4-slot streaming circular ping-pong refill
  logic [SLICE_SLOTS-1:0]       a_slot_vld_q;
  logic [SLICE_SLOTS-1:0][3:0]  a_slot_m_q;
  logic [SLICE_SLOTS-1:0][10:0] a_slot_s_q;
  logic         a_rd_vld_q;        // 1 when u_ibuf_a_diag.rd_col_data_o holds current (m, k)

  logic         a_fill_busy_q;
  logic [1:0]   a_fill_slot_q;
  logic [3:0]   a_fill_m_q;
  logic [10:0]  a_fill_s_q;
  logic         a_fill_pair_mode_q; // 1 when a_row_stride_q <= 2 (8 reqs/slice), 0 for >=3 (16 reqs)
  logic [2:0]   a_fill_cnt_q;       // M3 cnt (1, 2, or 4)
  logic [4:0]   a_fill_step_q;      // request counter 0..8 (pair) or 0..16 (row)
  logic [4:0]   a_fill_tot_q;       // 8 or 16
  logic [15:0]  a_fill_addr_q;
  logic         a_req_inflight_q;
  logic [1:0]   a_rsp_slot_q;
  logic [3:0]   a_rsp_m_q;
  logic [10:0]  a_rsp_s_q;
  logic         a_rsp_pair_mode_q;
  logic [2:0]   a_rsp_cnt_q;
  logic [3:0]   a_rsp_step_q;
  logic         a_rsp_last_q;

  // Continuous B Prefetch State (streams across k, n, m without cold-start bubble)
  logic [13:0]  b_pref_m_q;
  logic [13:0]  b_pref_n_q;
  logic [13:0]  b_pref_k_q;
  logic         b_pref_done_q;
  logic [15:0]  b_pref_n_base_q;
  logic [15:0]  b_k_stride_q;
  logic [15:0]  b_pref_addr_q;
  logic         b_pref_slot_q;
  logic         b_pref_inflight_q;
  logic         b_pref_rsp_slot_q;
  logic         b_comp_slot_q;

  // 3-Stage MAC Pipeline Control Registers (reset-controlled; gate unreset mac_pe datapath)
  logic         s1_valid_q;
  logic         s1_clear_q;
  logic         s1_load_q;
  logic         s1_last_k_q;
  logic [7:0]   s1_tile_row_q;

  logic         s2_valid_q;
  logic         s2_clear_q;
  logic         s2_load_q;
  logic         s2_last_k_q;
  logic [7:0]   s2_tile_row_q;

  logic         s3_done_q;
  logic [7:0]   s3_tile_row_q;

  // Background ACC Flush State (writes completed aux_reg -> ACC_BANK in 16 cycles)
  logic         flush_busy_q;
  logic [7:0]   flush_tile_row_q;
  logic [3:0]   flush_row_q;

  // Preload ACC State (reads 16 rows from ACC_BANK -> aux_reg when acc_en == 1)
  logic [4:0]   pre_req_row_q;
  logic [4:0]   pre_rsp_row_q;

  logic         fault_oob_q;

  // ===========================================================================
  // Pre-Registered Bounds Check Evaluation (MXU_CHK_BOUNDS: zero $mul cells)
  // ===========================================================================
  logic [15:0]  cmd_a_stride_c;
  logic [15:0]  cmd_num_slices_c;
  logic         cmd_dim_oob_c;
  logic [17:0]  cmd_mn_prod_c;
  logic [17:0]  cmd_ma_prod_c;
  logic [17:0]  cmd_kn_prod_c;

  assign cmd_a_stride_c   = ({2'd0, cmd_i.k_tiles} + 16'd3) >> 2;
  assign cmd_num_slices_c = ({2'd0, cmd_i.k_tiles} + 16'd7) >> 3;
  assign cmd_dim_oob_c    = (cmd_i.m_tiles > 14'd16) ||
                            (cmd_i.n_tiles > 14'd16) ||
                            (cmd_a_stride_c > 16'(L1_MAX_LINES >> 4)) ||
                            ({2'd0, cmd_i.k_tiles} > 16'(L1_MAX_LINES >> 2));
  assign cmd_mn_prod_c    = mul5x13(cmd_i.m_tiles[4:0], {8'd0, cmd_i.n_tiles[4:0]});
  assign cmd_ma_prod_c    = mul5x13(cmd_i.m_tiles[4:0], {1'd0, cmd_a_stride_c[11:0]});
  assign cmd_kn_prod_c    = mul5x13(cmd_i.n_tiles[4:0], cmd_i.k_tiles[12:0]);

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
  assign acc_need_lines = {17'd0, chk_mn_q, 5'd0};
  assign a_need_lines   = {12'd0, chk_ma_q, 4'd0};
  assign b_need_lines   = {12'd0, chk_kn_q, 2'd0};

  assign bounds_oob     = chk_dim_oob_q ||
                          !(acc_in_b0 || acc_in_b1) ||
                          (({16'd0, acc_off_lines} + acc_need_lines) > 32'd512) ||
                          (({16'd0, cmd_q.l1_a} + a_need_lines) > L1_MAX_LINES) ||
                          (({16'd0, cmd_q.l1_b} + b_need_lines) > L1_MAX_LINES);

  // ===========================================================================
  // IBUF_A 4-Slot Residency Lookup & Compute Step Fire Control
  // ===========================================================================
  logic [10:0] cur_s_c;
  logic [3:0]  cur_a_hit_vec;
  logic        cur_a_hit;
  logic [1:0]  cur_a_slot;
  assign cur_s_c = k_idx_q[13:3];
  always_comb begin
    for (int i = 0; i < SLICE_SLOTS; i = i + 1) begin
      cur_a_hit_vec[i] = a_slot_vld_q[i] &&
                         (a_slot_m_q[i] == m_idx_q[3:0]) &&
                         (a_slot_s_q[i] == cur_s_c);
    end
    cur_a_hit = |cur_a_hit_vec;
    if (cur_a_hit_vec[0])      cur_a_slot = 2'd0;
    else if (cur_a_hit_vec[1]) cur_a_slot = 2'd1;
    else if (cur_a_hit_vec[2]) cur_a_slot = 2'd2;
    else                       cur_a_slot = 2'd3;
  end

  logic pipe_flushing_or_pending;
  assign pipe_flushing_or_pending = flush_busy_q || s1_last_k_q || s2_last_k_q || s3_done_q;

  logic comp_is_last_subk, comp_is_last_k, comp_is_first_step, comp_is_first_acc;
  assign comp_is_last_subk  = (sub_k_q == 3'(FOLD_STEPS - 1));
  assign comp_is_last_k     = comp_is_last_subk && (k_idx_q == k_last_q);
  assign comp_is_first_step = (k_idx_q == 14'd0) && (sub_k_q == 3'd0) && !cmd_q.acc_en;
  assign comp_is_first_acc  = (k_idx_q == 14'd0) && (sub_k_q == 3'd0) &&  cmd_q.acc_en;

  // Ensure previous tile's aux_reg flush completes on or before this tile's s3_done_q (+3 cycles)
  logic last_k_can_fire;
  assign last_k_can_fire = (!s1_last_k_q && !s2_last_k_q && !s3_done_q) &&
                           (!flush_busy_q || (flush_row_q >= 4'd12));

  logic comp_fire;
  assign comp_fire = (state_q == MXU_COMPUTE) && a_rd_vld_q && ibuf_b_vld_q[b_comp_slot_q] &&
                     !(comp_is_last_k && !last_k_can_fire);

  // Next Tile Coordinates
  logic        tile_is_last_n, tile_is_last_m;
  logic [13:0] next_m_idx, next_n_idx;
  assign tile_is_last_n = (n_idx_q == n_last_q);
  assign tile_is_last_m = (m_idx_q == m_last_q);
  assign next_n_idx     = tile_is_last_n ? 14'd0 : (n_idx_q + 14'd1);
  assign next_m_idx     = tile_is_last_n ? (m_idx_q + 14'd1) : m_idx_q;

  // ===========================================================================
  // IBUF_A 1-Cycle Sync Read Lookahead (0 bubbles on k_idx & tile transitions)
  // ===========================================================================
  logic        want_next_a_rd;
  logic [3:0]  next_a_rd_m;
  logic [13:0] next_a_rd_k;
  logic [10:0] next_a_rd_s;
  logic [3:0]  next_a_hit_vec;
  logic        next_a_hit;
  logic [1:0]  next_a_slot;

  always_comb begin
    want_next_a_rd = 1'b0;
    next_a_rd_m    = m_idx_q[3:0];
    next_a_rd_k    = 14'd0;
    if (!comp_is_last_k) begin
      want_next_a_rd = 1'b1;
      next_a_rd_m    = m_idx_q[3:0];
      next_a_rd_k    = k_idx_q + 14'd1;
    end else if (!(tile_is_last_m && tile_is_last_n) && !cmd_q.acc_en) begin
      want_next_a_rd = 1'b1;
      next_a_rd_m    = next_m_idx[3:0];
      next_a_rd_k    = 14'd0;
    end
  end
  assign next_a_rd_s = next_a_rd_k[13:3];
  always_comb begin
    for (int i = 0; i < SLICE_SLOTS; i = i + 1) begin
      next_a_hit_vec[i] = a_slot_vld_q[i] &&
                          (a_slot_m_q[i] == next_a_rd_m) &&
                          (a_slot_s_q[i] == next_a_rd_s);
    end
    next_a_hit = |next_a_hit_vec;
    if (next_a_hit_vec[0])      next_a_slot = 2'd0;
    else if (next_a_hit_vec[1]) next_a_slot = 2'd1;
    else if (next_a_hit_vec[2]) next_a_slot = 2'd2;
    else                        next_a_slot = 2'd3;
  end

  always_comb begin
    ibuf_a_rd_en   = 1'b0;
    ibuf_a_rd_slot = 2'd0;
    ibuf_a_rd_c    = 3'd0;
    if (comp_fire && comp_is_last_subk) begin
      if (want_next_a_rd && next_a_hit) begin
        ibuf_a_rd_en   = 1'b1;
        ibuf_a_rd_slot = next_a_slot;
        ibuf_a_rd_c    = next_a_rd_k[2:0];
      end
    end else if (!a_rd_vld_q &&
                 ((state_q == MXU_COMPUTE) || (state_q == MXU_PRELOAD_ACC) || (state_q == MXU_FILL_A)) &&
                 cur_a_hit) begin
      ibuf_a_rd_en   = 1'b1;
      ibuf_a_rd_slot = cur_a_slot;
      ibuf_a_rd_c    = k_idx_q[2:0];
    end
  end

  // ===========================================================================
  // IBUF_A 4-Slot Background Prefetch, Residency Protection & Victim Allocator
  //   - Regime A (num_slices_q <= 4): keep all slices of current m resident across n_tiles;
  //     during n_tiles-1 (tile_is_last_n) or when free slots exist, prefetch m+1 slices.
  //   - Regime B (num_slices_q >= 5): 4-slot sliding-window streaming ping-pong without
  //     evicting cur_s or lookahead +1/+2/+3 slices.
  // ===========================================================================
  logic        a_req_fire, a_fill_last_req;
  assign a_req_fire      = l1_a_rd_valid_o && l1_a_rd_ready_i;
  assign a_fill_last_req = a_req_fire && ((a_fill_step_q + 5'd1) == a_fill_tot_q);

  logic        regime_fit4;
  logic [3:0]  cur_m4, nxt_m4;
  logic [10:0] s_p1, s_p2, s_p3;
  logic        s_p1_lt, s_p2_lt, s_p3_lt;
  logic        cur_slice_done_rd;

  assign regime_fit4       = (num_slices_q <= 11'd4);
  assign cur_m4            = m_idx_q[3:0];
  assign nxt_m4            = m_idx_q[3:0] + 4'd1;
  assign s_p1              = cur_s_c + 11'd1;
  assign s_p2              = cur_s_c + 11'd2;
  assign s_p3              = cur_s_c + 11'd3;
  assign s_p1_lt           = (s_p1 < num_slices_q);
  assign s_p2_lt           = (s_p2 < num_slices_q);
  assign s_p3_lt           = (s_p3 < num_slices_q);
  // For K_t > 64 (!pair_mode), once c=7 of cur_s_c is being read on k=6 (or already latched on k=7),
  // cur_s_c will never be read from sb_mem again; newly launched fill won't write sb_mem until +2 cyc.
  assign cur_slice_done_rd = (a_row_stride_q > 16'd2) &&
                             (((k_idx_q[2:0] == 3'd7) && a_rd_vld_q) ||
                              ((k_idx_q[2:0] == 3'd6) && comp_fire && comp_is_last_subk &&
                               !comp_is_last_k && cur_a_hit));

  // Precompute constant-offset candidate addresses & M3 read counts in parallel with tag lookup
  logic [15:0] addr_cur_s0, addr_cur_s1, addr_cur_s2, addr_cur_s3;
  logic [15:0] addr_m0, addr_m1, addr_m2;
  logic [15:0] addr_nm0, addr_nm1, addr_nm2;
  logic [2:0]  cnt_base_c, cnt_s0_c, cnt_s1_c, cnt_s2_c, cnt_s3_c, cnt_c0_c, cnt_c1_c, cnt_c2_c;

  assign addr_cur_s0 = a_cur_s_addr_q;
  assign addr_cur_s1 = a_cur_s_addr_q + 16'd2;
  assign addr_cur_s2 = a_cur_s_addr_q + 16'd4;
  assign addr_cur_s3 = a_cur_s_addr_q + 16'd6;
  assign addr_m0     = a_m_base_q;
  assign addr_m1     = a_m_base_q + 16'd2;
  assign addr_m2     = a_m_base_q + 16'd4;
  assign addr_nm0    = a_m_next_base_q;
  assign addr_nm1    = a_m_next_base_q + 16'd2;
  assign addr_nm2    = a_m_next_base_q + 16'd4;

  assign cnt_base_c  = (a_row_stride_q == 16'd1) ? 3'd2 : 3'd4;
  assign cnt_s0_c    = (a_row_stride_q <= 16'd2) ? cnt_base_c :
                       (({4'd0, cur_s_c, 1'b1} < a_row_stride_q) ? 3'd2 : 3'd1);
  assign cnt_s1_c    = (a_row_stride_q <= 16'd2) ? cnt_base_c :
                       (({4'd0, s_p1,    1'b1} < a_row_stride_q) ? 3'd2 : 3'd1);
  assign cnt_s2_c    = (a_row_stride_q <= 16'd2) ? cnt_base_c :
                       (({4'd0, s_p2,    1'b1} < a_row_stride_q) ? 3'd2 : 3'd1);
  assign cnt_s3_c    = (a_row_stride_q <= 16'd2) ? cnt_base_c :
                       (({4'd0, s_p3,    1'b1} < a_row_stride_q) ? 3'd2 : 3'd1);
  assign cnt_c0_c    = (a_row_stride_q <= 16'd2) ? cnt_base_c : 3'd2;
  assign cnt_c1_c    = (a_row_stride_q <= 16'd2) ? cnt_base_c :
                       ((a_row_stride_q > 16'd3) ? 3'd2 : 3'd1);
  assign cnt_c2_c    = (a_row_stride_q <= 16'd2) ? cnt_base_c :
                       ((a_row_stride_q > 16'd5) ? 3'd2 : 3'd1);

  logic [6:0]       cand_vld;
  logic [6:0][3:0]  cand_m;
  logic [6:0][10:0] cand_s;
  logic [6:0][15:0] cand_addr;
  logic [6:0][2:0]  cand_cnt;
  logic [6:0]       cand_pres;
  logic [6:0]       cand_miss;

  logic [3:0]  slot_busy_wr;
  logic [3:0]  slot_keep;
  logic [3:0]  slot_evictable;
  logic [3:0]  free_inv_c;
  logic [3:0]  evict_oh_inv_c;
  logic [3:0]  evict_oh_val_c;
  logic [3:0]  evict_oh_c;
  logic        evict_vld;
  logic [1:0]  evict_slot;
  logic        defensive_a_fill;
  logic [3:0]  rsp_set_oh_c;
  logic [3:0]  launch_clr_oh_c;

  logic        ga_vld, gb_vld;
  logic [3:0]  ga_m, gb_m;
  logic [10:0] ga_s, gb_s;
  logic [15:0] ga_addr, gb_addr;
  logic [2:0]  ga_cnt, gb_cnt;

  logic        pf_a_cand_vld;
  logic [3:0]  pf_a_cand_m;
  logic [10:0] pf_a_cand_s;
  logic [15:0] pf_a_cand_addr;
  logic [2:0]  pf_a_cnt_c;
  logic        pf_a_chain_launch;
  logic        pf_a_launch;

  always_comb begin
    cand_vld  = 7'd0;
    for (int c = 0; c < 7; c = c + 1) begin
      cand_m[c]    = cur_m4;
      cand_s[c]    = 11'd0;
      cand_addr[c] = addr_m0;
      cand_cnt[c]  = cnt_c0_c;
    end

    // Candidate 0: current slice itself (only if not latched and not already done reading)
    cand_vld[0]  = !a_rd_vld_q && !cur_slice_done_rd;
    cand_m[0]    = cur_m4;
    cand_s[0]    = cur_s_c;
    cand_addr[0] = addr_cur_s0;
    cand_cnt[0]  = cnt_s0_c;

    if (regime_fit4) begin
      // Regime A (num_slices_q <= 4): fill remaining slices of m, then prefetch m+1 slices
      if (s_p1_lt) begin
        cand_vld[1]  = 1'b1;
        cand_m[1]    = cur_m4;
        cand_s[1]    = s_p1;
        cand_addr[1] = addr_cur_s1;
        cand_cnt[1]  = cnt_s1_c;
      end
      if (s_p2_lt) begin
        cand_vld[2]  = 1'b1;
        cand_m[2]    = cur_m4;
        cand_s[2]    = s_p2;
        cand_addr[2] = addr_cur_s2;
        cand_cnt[2]  = cnt_s2_c;
      end
      if (s_p3_lt) begin
        cand_vld[3]  = 1'b1;
        cand_m[3]    = cur_m4;
        cand_s[3]    = s_p3;
        cand_addr[3] = addr_cur_s3;
        cand_cnt[3]  = cnt_s3_c;
      end
      if (!tile_is_last_m) begin
        cand_vld[4]  = 1'b1;
        cand_m[4]    = nxt_m4;
        cand_s[4]    = 11'd0;
        cand_addr[4] = addr_nm0;
        cand_cnt[4]  = cnt_c0_c;
        if (11'd1 < num_slices_q) begin
          cand_vld[5]  = 1'b1;
          cand_m[5]    = nxt_m4;
          cand_s[5]    = 11'd1;
          cand_addr[5] = addr_nm1;
          cand_cnt[5]  = cnt_c1_c;
        end
        if (11'd2 < num_slices_q) begin
          cand_vld[6]  = 1'b1;
          cand_m[6]    = nxt_m4;
          cand_s[6]    = 11'd2;
          cand_addr[6] = addr_nm2;
          cand_cnt[6]  = cnt_c2_c;
        end
      end
    end else begin
      // Regime B (num_slices_q >= 5): 3-slice streaming lookahead across n_tiles and m_tiles
      // Lookahead +1
      if (s_p1_lt) begin
        cand_vld[1]  = 1'b1;
        cand_m[1]    = cur_m4;
        cand_s[1]    = s_p1;
        cand_addr[1] = addr_cur_s1;
        cand_cnt[1]  = cnt_s1_c;
      end else if (!tile_is_last_n) begin
        cand_vld[1]  = 1'b1;
        cand_m[1]    = cur_m4;
        cand_s[1]    = 11'd0;
        cand_addr[1] = addr_m0;
        cand_cnt[1]  = cnt_c0_c;
      end else if (!tile_is_last_m) begin
        cand_vld[1]  = 1'b1;
        cand_m[1]    = nxt_m4;
        cand_s[1]    = 11'd0;
        cand_addr[1] = addr_nm0;
        cand_cnt[1]  = cnt_c0_c;
      end

      // Lookahead +2
      if (s_p2_lt) begin
        cand_vld[2]  = 1'b1;
        cand_m[2]    = cur_m4;
        cand_s[2]    = s_p2;
        cand_addr[2] = addr_cur_s2;
        cand_cnt[2]  = cnt_s2_c;
      end else if (s_p1_lt) begin
        if (!tile_is_last_n) begin
          cand_vld[2]  = 1'b1;
          cand_m[2]    = cur_m4;
          cand_s[2]    = 11'd0;
          cand_addr[2] = addr_m0;
          cand_cnt[2]  = cnt_c0_c;
        end else if (!tile_is_last_m) begin
          cand_vld[2]  = 1'b1;
          cand_m[2]    = nxt_m4;
          cand_s[2]    = 11'd0;
          cand_addr[2] = addr_nm0;
          cand_cnt[2]  = cnt_c0_c;
        end
      end else begin
        if (!tile_is_last_n) begin
          cand_vld[2]  = 1'b1;
          cand_m[2]    = cur_m4;
          cand_s[2]    = 11'd1;
          cand_addr[2] = addr_m1;
          cand_cnt[2]  = cnt_c1_c;
        end else if (!tile_is_last_m) begin
          cand_vld[2]  = 1'b1;
          cand_m[2]    = nxt_m4;
          cand_s[2]    = 11'd1;
          cand_addr[2] = addr_nm1;
          cand_cnt[2]  = cnt_c1_c;
        end
      end

      // Lookahead +3
      if (s_p3_lt) begin
        cand_vld[3]  = 1'b1;
        cand_m[3]    = cur_m4;
        cand_s[3]    = s_p3;
        cand_addr[3] = addr_cur_s3;
        cand_cnt[3]  = cnt_s3_c;
      end else if (s_p2_lt) begin
        if (!tile_is_last_n) begin
          cand_vld[3]  = 1'b1;
          cand_m[3]    = cur_m4;
          cand_s[3]    = 11'd0;
          cand_addr[3] = addr_m0;
          cand_cnt[3]  = cnt_c0_c;
        end else if (!tile_is_last_m) begin
          cand_vld[3]  = 1'b1;
          cand_m[3]    = nxt_m4;
          cand_s[3]    = 11'd0;
          cand_addr[3] = addr_nm0;
          cand_cnt[3]  = cnt_c0_c;
        end
      end else if (s_p1_lt) begin
        if (!tile_is_last_n) begin
          cand_vld[3]  = 1'b1;
          cand_m[3]    = cur_m4;
          cand_s[3]    = 11'd1;
          cand_addr[3] = addr_m1;
          cand_cnt[3]  = cnt_c1_c;
        end else if (!tile_is_last_m) begin
          cand_vld[3]  = 1'b1;
          cand_m[3]    = nxt_m4;
          cand_s[3]    = 11'd1;
          cand_addr[3] = addr_nm1;
          cand_cnt[3]  = cnt_c1_c;
        end
      end else begin
        if (!tile_is_last_n) begin
          cand_vld[3]  = 1'b1;
          cand_m[3]    = cur_m4;
          cand_s[3]    = 11'd2;
          cand_addr[3] = addr_m2;
          cand_cnt[3]  = cnt_c2_c;
        end else if (!tile_is_last_m) begin
          cand_vld[3]  = 1'b1;
          cand_m[3]    = nxt_m4;
          cand_s[3]    = 11'd2;
          cand_addr[3] = addr_nm2;
          cand_cnt[3]  = cnt_c2_c;
        end
      end
    end

    // Check whether each candidate is already resident or currently being filled
    for (int c = 0; c < 7; c = c + 1) begin
      cand_pres[c] =
          (a_slot_vld_q[0] && (a_slot_m_q[0] == cand_m[c]) && (a_slot_s_q[0] == cand_s[c])) ||
          (a_slot_vld_q[1] && (a_slot_m_q[1] == cand_m[c]) && (a_slot_s_q[1] == cand_s[c])) ||
          (a_slot_vld_q[2] && (a_slot_m_q[2] == cand_m[c]) && (a_slot_s_q[2] == cand_s[c])) ||
          (a_slot_vld_q[3] && (a_slot_m_q[3] == cand_m[c]) && (a_slot_s_q[3] == cand_s[c])) ||
          (a_fill_busy_q   && (a_fill_m_q    == cand_m[c]) && (a_fill_s_q    == cand_s[c])) ||
          (a_req_inflight_q && (a_rsp_m_q    == cand_m[c]) && (a_rsp_s_q     == cand_s[c]));
    end
    cand_miss = cand_vld & ~cand_pres;

    // Balanced 2-level priority tree (Group A: 0..3, Group B: 4..6) with precomputed addr/cnt
    ga_vld  = |cand_miss[3:0];
    if (cand_miss[0]) begin
      ga_m = cand_m[0]; ga_s = cand_s[0]; ga_addr = cand_addr[0]; ga_cnt = cand_cnt[0];
    end else if (cand_miss[1]) begin
      ga_m = cand_m[1]; ga_s = cand_s[1]; ga_addr = cand_addr[1]; ga_cnt = cand_cnt[1];
    end else if (cand_miss[2]) begin
      ga_m = cand_m[2]; ga_s = cand_s[2]; ga_addr = cand_addr[2]; ga_cnt = cand_cnt[2];
    end else begin
      ga_m = cand_m[3]; ga_s = cand_s[3]; ga_addr = cand_addr[3]; ga_cnt = cand_cnt[3];
    end

    gb_vld  = |cand_miss[6:4];
    if (cand_miss[4]) begin
      gb_m = cand_m[4]; gb_s = cand_s[4]; gb_addr = cand_addr[4]; gb_cnt = cand_cnt[4];
    end else if (cand_miss[5]) begin
      gb_m = cand_m[5]; gb_s = cand_s[5]; gb_addr = cand_addr[5]; gb_cnt = cand_cnt[5];
    end else begin
      gb_m = cand_m[6]; gb_s = cand_s[6]; gb_addr = cand_addr[6]; gb_cnt = cand_cnt[6];
    end

    pf_a_cand_vld  = ga_vld || gb_vld;
    pf_a_cand_m    = ga_vld ? ga_m    : gb_m;
    pf_a_cand_s    = ga_vld ? ga_s    : gb_s;
    pf_a_cand_addr = ga_vld ? ga_addr : gb_addr;
    pf_a_cnt_c     = ga_vld ? ga_cnt  : gb_cnt;

    // Determine per-slot protection and pick victim slot (prefer invalid free slot first)
    for (int i = 0; i < SLICE_SLOTS; i = i + 1) begin
      slot_busy_wr[i] = (a_fill_busy_q && (a_fill_slot_q == 2'(i))) ||
                        (a_req_inflight_q && (a_rsp_slot_q == 2'(i)));
      if (!a_slot_vld_q[i]) begin
        slot_keep[i] = 1'b0;
      end else if (regime_fit4) begin
        if (a_slot_m_q[i] == cur_m4) begin
          if (!tile_is_last_n) begin
            slot_keep[i] = 1'b1;
          end else begin
            slot_keep[i] = (a_slot_s_q[i] > cur_s_c) ||
                           ((a_slot_s_q[i] == cur_s_c) && !cur_slice_done_rd);
          end
        end else if (!tile_is_last_m && (a_slot_m_q[i] == nxt_m4)) begin
          slot_keep[i] = 1'b1;
        end else begin
          slot_keep[i] = 1'b0;
        end
      end else begin
        slot_keep[i] = ((a_slot_m_q[i] == cur_m4) && (a_slot_s_q[i] == cur_s_c)) ||
                       (cand_vld[1] && (a_slot_m_q[i] == cand_m[1]) && (a_slot_s_q[i] == cand_s[1])) ||
                       (cand_vld[2] && (a_slot_m_q[i] == cand_m[2]) && (a_slot_s_q[i] == cand_s[2])) ||
                       (cand_vld[3] && (a_slot_m_q[i] == cand_m[3]) && (a_slot_s_q[i] == cand_s[3]));
      end
      slot_evictable[i] = !slot_busy_wr[i] && !slot_keep[i];
    end

    evict_vld      = |slot_evictable;
    free_inv_c     = slot_evictable & ~a_slot_vld_q;
    evict_oh_inv_c = { free_inv_c[3] & ~(|free_inv_c[2:0]),
                       free_inv_c[2] & ~(|free_inv_c[1:0]),
                       free_inv_c[1] & ~free_inv_c[0],
                       free_inv_c[0] };
    evict_oh_val_c = { slot_evictable[3] & ~(|slot_evictable[2:0]),
                       slot_evictable[2] & ~(|slot_evictable[1:0]),
                       slot_evictable[1] & ~slot_evictable[0],
                       slot_evictable[0] };
    evict_oh_c     = (|free_inv_c) ? evict_oh_inv_c : evict_oh_val_c;
    evict_slot     = { evict_oh_c[3] | evict_oh_c[2], evict_oh_c[3] | evict_oh_c[1] };

    // Zero-idle chaining: on the last M3 req of any slice, immediately chain the next missing
    // slice into a free/evictable slot (guaranteed != a_fill_slot_q via slot_busy_wr).
    pf_a_chain_launch = a_fill_last_req &&
                        ((state_q == MXU_FILL_A) || (state_q == MXU_PRELOAD_ACC) || (state_q == MXU_COMPUTE)) &&
                        !(comp_fire && comp_is_last_k && tile_is_last_m && tile_is_last_n) &&
                        pf_a_cand_vld && evict_vld;

    pf_a_launch       = !a_fill_busy_q && !a_req_inflight_q &&
                        ((state_q == MXU_COMPUTE) || (state_q == MXU_PRELOAD_ACC)) &&
                        (cur_a_hit || a_rd_vld_q) &&
                        !(comp_fire && comp_is_last_k) &&
                        pf_a_cand_vld && evict_vld;

    defensive_a_fill  = (state_q == MXU_COMPUTE) && !a_rd_vld_q && !cur_a_hit &&
                        !a_fill_busy_q && !a_req_inflight_q;
    rsp_set_oh_c      = (l1_a_rd_rvalid_i && a_req_inflight_q && a_rsp_last_q)
                        ? { (a_rsp_slot_q == 2'd3), (a_rsp_slot_q == 2'd2),
                            (a_rsp_slot_q == 2'd1), (a_rsp_slot_q == 2'd0) }
                        : 4'b0000;
    launch_clr_oh_c   = (pf_a_chain_launch || pf_a_launch) ? evict_oh_c :
                        defensive_a_fill ? (evict_vld ? evict_oh_c : 4'b0001) : 4'b0000;
  end

  // Drive IBUF_A Write Port from M3 Response (decoupled via a_rsp_*_q for 0-bubble slice chaining)
  always_comb begin
    ibuf_a_wr_en   = 1'b0;
    ibuf_a_wr_slot = a_rsp_slot_q;
    ibuf_a_wr_g    = 3'd0;
    ibuf_a_wr_even = 512'd0;
    ibuf_a_wr_odd  = 512'd0;

    if (l1_a_rd_rvalid_i && a_req_inflight_q) begin
      if (a_rsp_pair_mode_q) begin
        ibuf_a_wr_en = 1'b1;
        ibuf_a_wr_g  = a_rsp_step_q[2:0];
        if (a_row_stride_q == 16'd1) begin
          ibuf_a_wr_even = {256'd0, l1_a_rd_rdata_i[255:0]};
          ibuf_a_wr_odd  = {256'd0, l1_a_rd_rdata_i[511:256]};
        end else begin
          ibuf_a_wr_even = l1_a_rd_rdata_i[511:0];
          ibuf_a_wr_odd  = l1_a_rd_rdata_i[1023:512];
        end
      end else if (a_rsp_step_q[0] == 1'b1) begin
        // Odd row arrived -> combine with 64B row_even_buf_q and write 128B row-pair g
        ibuf_a_wr_en   = 1'b1;
        ibuf_a_wr_g    = a_rsp_step_q[3:1];
        ibuf_a_wr_even = row_even_buf_q;
        ibuf_a_wr_odd  = (a_rsp_cnt_q == 3'd2) ? l1_a_rd_rdata_i[511:0]
                                               : {256'd0, l1_a_rd_rdata_i[255:0]};
      end
    end
  end

  // ===========================================================================
  // L1 A (Port M3) & B (Port M4) Read Port Driving (Registered Recurrence, Zero $mul)
  // ===========================================================================
  assign l1_a_rd_valid_o = a_fill_busy_q && (a_fill_step_q < a_fill_tot_q);
  assign l1_a_rd_addr_o  = a_fill_addr_q;
  assign l1_a_rd_cnt_o   = a_fill_cnt_q;

  logic b_slot_free;
  assign b_slot_free     = (!ibuf_b_vld_q[b_pref_slot_q] ||
                            (comp_fire && comp_is_last_subk && (b_comp_slot_q == b_pref_slot_q))) &&
                           !(b_pref_inflight_q && (b_pref_rsp_slot_q == b_pref_slot_q));
  logic b_can_pref;
  assign b_can_pref      = ((state_q == MXU_COMPUTE) || (state_q == MXU_FILL_A) || (state_q == MXU_PRELOAD_ACC)) &&
                           !b_pref_done_q &&
                           b_slot_free;
  assign l1_b_rd_valid_o = b_can_pref;
  assign l1_b_rd_addr_o  = b_pref_addr_q;
  assign l1_b_rd_cnt_o   = 3'd4;

  // ===========================================================================
  // ACC SRAM Port Control (Flush has priority; Preload waits until !pipe_flushing_or_pending)
  // ===========================================================================
  logic [511:0] flush_row_vec;
  always_comb begin
    for (int n0 = 0; n0 < 16; n0 = n0 + 1) begin
      flush_row_vec[n0*32 +: 32] = aux_reg[flush_row_q][n0];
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
    end else if ((state_q == MXU_PRELOAD_ACC) && !pipe_flushing_or_pending && (pre_req_row_q < 5'd16)) begin
      acc_mxu_en   = 1'b1;
      acc_mxu_we   = 1'b0;
      acc_mxu_addr = cur_tile_acc_row_q + {4'd0, pre_req_row_q[3:0]};
    end
  end

  // ===========================================================================
  // Operand Slice Extraction -> 16 x 16 Grid of 3-Stage Pipelined mac_pe Leaves
  // ===========================================================================
  logic [2:0] k_sub_base;
  generate
    if (PHYS_K0 == 8) begin : gen_ksub_8
      assign k_sub_base = 3'd0;
    end else if (PHYS_K0 == 4) begin : gen_ksub_4
      assign k_sub_base = {sub_k_q[0], 2'b00};
    end else if (PHYS_K0 == 2) begin : gen_ksub_2
      assign k_sub_base = {sub_k_q[1:0], 1'b0};
    end else begin : gen_ksub_gen
      assign k_sub_base = sub_k_q;
    end
  endgenerate

  logic [PHYS_K0*8-1:0] mac_a_vec [0:15];
  logic [PHYS_K0*8-1:0] mac_b_vec [0:15];
  logic signed [31:0]   mac_acc_out [0:15][0:15];

  logic [2:0] mac_k0_idx;

  always_comb begin
    mac_k0_idx = 3'd0;

    // Extract packed A[m0][k_sub_base + 0..PHYS_K0-1] directly from 1024-bit sync IBUF_A output
    for (int m0 = 0; m0 < 16; m0 = m0 + 1) begin
      for (int pk = 0; pk < PHYS_K0; pk = pk + 1) begin
        mac_k0_idx = k_sub_base + 3'(pk);
        mac_a_vec[m0][pk*8 +: 8] = ibuf_a_rd_col[(m0*64) + (mac_k0_idx*8) +: 8];
      end
    end

    // Extract packed B[k_sub_base + 0..PHYS_K0-1][n0] from ibuf_b_buf[b_comp_slot_q]
    for (int n0 = 0; n0 < 16; n0 = n0 + 1) begin
      for (int pk = 0; pk < PHYS_K0; pk = pk + 1) begin
        mac_k0_idx = k_sub_base + 3'(pk);
        mac_b_vec[n0][pk*8 +: 8] = ibuf_b_buf[b_comp_slot_q][({mac_k0_idx, 4'(n0)})*8 +: 8];
      end
    end
  end

  genvar gm, gn;
  generate
    for (gm = 0; gm < 16; gm = gm + 1) begin : gen_pe_m
      for (gn = 0; gn < 16; gn = gn + 1) begin : gen_pe_n
        mac_pe #(
            .PHYS_K0 (PHYS_K0)
        ) u_mac_pe (
            .clk          (clk_core),
            .s1_en_i      (comp_fire),
            .a_vec_i      (mac_a_vec[gm]),
            .b_vec_i      (mac_b_vec[gn]),
            .s2_en_i      (s1_valid_q),
            .s3_valid_i   (s2_valid_q),
            .s3_clear_i   (s2_clear_q),
            .s3_load_i    (s2_load_q),
            .s3_preload_i (aux_reg[gm][gn]),
            .acc_o        (mac_acc_out[gm][gn])
        );
      end
    end
  endgenerate

  // ===========================================================================
  // Status & Fault Outputs
  // ===========================================================================
  assign cmd_ready_o      = (state_q == MXU_IDLE);
  assign pipe_busy_o      = (state_q != MXU_IDLE);
  assign pipe_idle_o      = (state_q == MXU_IDLE) && !pipe_flushing_or_pending;
  assign fault_valid_o    = fault_oob_q;
  assign fault_irq_mask_o = fault_oob_q ? (7'd1 << IRQ_BIT_L1_OOB) : 7'd0;

  // ===========================================================================
  // Bulk Datapath Sequential Block (NO async reset — clean FF/DSP/SRAM inference)
  // ===========================================================================
  always_ff @(posedge clk_core) begin
    // Capture even row into 64B row_even_buf_q when K_t > 64 (row-pairing refill)
    if (l1_a_rd_rvalid_i && a_req_inflight_q && !a_rsp_pair_mode_q && (a_rsp_step_q[0] == 1'b0)) begin
      row_even_buf_q <= (a_rsp_cnt_q == 3'd2) ? l1_a_rd_rdata_i[511:0]
                                              : {256'd0, l1_a_rd_rdata_i[255:0]};
    end

    if (l1_b_rd_rvalid_i) begin
      ibuf_b_buf[b_pref_rsp_slot_q] <= l1_b_rd_rdata_i;
    end

    // Snapshot completed tile PREG -> aux_reg for 16-cycle background flush,
    // or preload 16 rows from ACC_BANK -> aux_reg (strictly mutually exclusive).
    if (s3_done_q) begin
      for (int m0 = 0; m0 < 16; m0 = m0 + 1) begin
        for (int n0 = 0; n0 < 16; n0 = n0 + 1) begin
          aux_reg[m0][n0] <= mac_acc_out[m0][n0];
        end
      end
    end else if ((state_q == MXU_PRELOAD_ACC) && acc_mxu_rvalid) begin
      for (int n0 = 0; n0 < 16; n0 = n0 + 1) begin
        aux_reg[pre_rsp_row_q[3:0]][n0] <= $signed(acc_mxu_rdata[n0*32 +: 32]);
      end
    end
  end

  // ===========================================================================
  // Main Control FSM & Pipeline Control Registers (Async-Assert, Sync-Deassert)
  // ===========================================================================
  logic [15:0] a_fill_step_inc_c;
  assign a_fill_step_inc_c = (a_row_stride_q == 16'd1) ? 16'd2 :
                             (a_row_stride_q == 16'd2) ? 16'd4 : a_row_stride_q;

  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      state_q            <= MXU_IDLE;
      cmd_q              <= '0;
      acc_bank_q         <= 1'b0;
      a_row_stride_q     <= 16'd0;
      num_slices_q       <= 11'd0;
      chk_dim_oob_q      <= 1'b0;
      chk_mn_q           <= 10'd0;
      chk_ma_q           <= 16'd0;
      chk_kn_q           <= 18'd0;
      m_idx_q            <= 14'd0;
      n_idx_q            <= 14'd0;
      k_idx_q            <= 14'd0;
      m_last_q           <= 14'd0;
      n_last_q           <= 14'd0;
      k_last_q           <= 14'd0;
      sub_k_q            <= 3'd0;
      cur_tile_acc_row_q <= 8'd0;
      a_m_base_q         <= 16'd0;
      a_m_next_base_q    <= 16'd0;
      a_cur_s_addr_q     <= 16'd0;
      a_m_stride_q       <= 16'd0;
      a_slot_vld_q       <= '0;
      a_slot_m_q         <= '0;
      a_slot_s_q         <= '0;
      a_rd_vld_q         <= 1'b0;
      a_fill_busy_q      <= 1'b0;
      a_fill_slot_q      <= 2'd0;
      a_fill_m_q         <= 4'd0;
      a_fill_s_q         <= 11'd0;
      a_fill_pair_mode_q <= 1'b0;
      a_fill_cnt_q       <= 3'd1;
      a_fill_step_q      <= 5'd0;
      a_fill_tot_q       <= 5'd8;
      a_fill_addr_q      <= 16'd0;
      a_req_inflight_q   <= 1'b0;
      a_rsp_slot_q       <= 2'd0;
      a_rsp_m_q          <= 4'd0;
      a_rsp_s_q          <= 11'd0;
      a_rsp_pair_mode_q  <= 1'b0;
      a_rsp_cnt_q        <= 3'd1;
      a_rsp_step_q       <= 4'd0;
      a_rsp_last_q       <= 1'b0;
      b_pref_m_q         <= 14'd0;
      b_pref_n_q         <= 14'd0;
      b_pref_k_q         <= 14'd0;
      b_pref_done_q      <= 1'b0;
      b_pref_n_base_q    <= 16'd0;
      b_k_stride_q       <= 16'd0;
      b_pref_addr_q      <= 16'd0;
      b_pref_slot_q      <= 1'b0;
      b_pref_inflight_q  <= 1'b0;
      b_pref_rsp_slot_q  <= 1'b0;
      b_comp_slot_q      <= 1'b0;
      ibuf_b_vld_q[0]    <= 1'b0;
      ibuf_b_vld_q[1]    <= 1'b0;
      s1_valid_q         <= 1'b0;
      s1_clear_q         <= 1'b0;
      s1_load_q          <= 1'b0;
      s1_last_k_q        <= 1'b0;
      s1_tile_row_q      <= 8'd0;
      s2_valid_q         <= 1'b0;
      s2_clear_q         <= 1'b0;
      s2_load_q          <= 1'b0;
      s2_last_k_q        <= 1'b0;
      s2_tile_row_q      <= 8'd0;
      s3_done_q          <= 1'b0;
      s3_tile_row_q      <= 8'd0;
      flush_busy_q       <= 1'b0;
      flush_tile_row_q   <= 8'd0;
      flush_row_q        <= 4'd0;
      pre_req_row_q      <= 5'd0;
      pre_rsp_row_q      <= 5'd0;
      fault_oob_q        <= 1'b0;
    end else if (soft_rst_i) begin
      state_q            <= MXU_IDLE;
      a_slot_vld_q       <= '0;
      a_rd_vld_q         <= 1'b0;
      a_fill_busy_q      <= 1'b0;
      a_req_inflight_q   <= 1'b0;
      b_pref_done_q      <= 1'b1;
      b_pref_inflight_q  <= 1'b0;
      ibuf_b_vld_q[0]    <= 1'b0;
      ibuf_b_vld_q[1]    <= 1'b0;
      s1_valid_q         <= 1'b0;
      s1_clear_q         <= 1'b0;
      s1_load_q          <= 1'b0;
      s1_last_k_q        <= 1'b0;
      s2_valid_q         <= 1'b0;
      s2_clear_q         <= 1'b0;
      s2_load_q          <= 1'b0;
      s2_last_k_q        <= 1'b0;
      s3_done_q          <= 1'b0;
      flush_busy_q       <= 1'b0;
      fault_oob_q        <= 1'b0;
    end else begin
      fault_oob_q <= 1'b0;

      // -----------------------------------------------------------------------
      // 3-Stage MAC Pipeline Control Advance (S0 -> S1 -> S2 -> S3)
      // -----------------------------------------------------------------------
      s1_valid_q    <= comp_fire;
      s1_clear_q    <= comp_fire && comp_is_first_step;
      s1_load_q     <= comp_fire && comp_is_first_acc;
      s1_last_k_q   <= comp_fire && comp_is_last_k;
      if (comp_fire && comp_is_last_k) begin
        s1_tile_row_q <= cur_tile_acc_row_q;
      end

      s2_valid_q    <= s1_valid_q;
      s2_clear_q    <= s1_clear_q;
      s2_load_q     <= s1_load_q;
      s2_last_k_q   <= s1_last_k_q;
      s2_tile_row_q <= s1_tile_row_q;

      s3_done_q     <= s2_valid_q && s2_last_k_q;
      s3_tile_row_q <= s2_tile_row_q;

      // -----------------------------------------------------------------------
      // Background ACC Flush Launch (on s3_done_q) & Progress (16 cycles/tile)
      // -----------------------------------------------------------------------
      if (s3_done_q) begin
        flush_busy_q     <= 1'b1;
        flush_tile_row_q <= s3_tile_row_q;
        flush_row_q      <= 4'd0;
      end else if (flush_busy_q) begin
        if (flush_row_q == 4'd15) begin
          flush_busy_q <= 1'b0;
          flush_row_q  <= 4'd0;
        end else begin
          flush_row_q  <= flush_row_q + 4'd1;
        end
      end

      // -----------------------------------------------------------------------
      // IBUF_A Sync Read Valid Tracking
      // -----------------------------------------------------------------------
      if (comp_fire && comp_is_last_subk) begin
        a_rd_vld_q <= (want_next_a_rd && next_a_hit);
      end else if (ibuf_a_rd_en) begin
        a_rd_vld_q <= 1'b1;
      end

      // -----------------------------------------------------------------------
      // L1 A (Port M3) Background Refill Engine (Decoupled Req/Rsp, 0-Bubble Chaining)
      // -----------------------------------------------------------------------
      a_req_inflight_q <= a_req_fire;
      if (a_req_fire) begin
        a_rsp_slot_q      <= a_fill_slot_q;
        a_rsp_m_q         <= a_fill_m_q;
        a_rsp_s_q         <= a_fill_s_q;
        a_rsp_pair_mode_q <= a_fill_pair_mode_q;
        a_rsp_cnt_q       <= a_fill_cnt_q;
        a_rsp_step_q      <= a_fill_step_q[3:0];
        a_rsp_last_q      <= ((a_fill_step_q + 5'd1) == a_fill_tot_q);
      end

      a_slot_vld_q <= (a_slot_vld_q | rsp_set_oh_c) & ~launch_clr_oh_c;
      if (l1_a_rd_rvalid_i && a_req_inflight_q && a_rsp_last_q) begin
        case (a_rsp_slot_q)
          2'd0: begin
            a_slot_m_q[0] <= a_rsp_m_q;
            a_slot_s_q[0] <= a_rsp_s_q;
          end
          2'd1: begin
            a_slot_m_q[1] <= a_rsp_m_q;
            a_slot_s_q[1] <= a_rsp_s_q;
          end
          2'd2: begin
            a_slot_m_q[2] <= a_rsp_m_q;
            a_slot_s_q[2] <= a_rsp_s_q;
          end
          default: begin
            a_slot_m_q[3] <= a_rsp_m_q;
            a_slot_s_q[3] <= a_rsp_s_q;
          end
        endcase
      end

      if (pf_a_chain_launch) begin
        a_fill_busy_q      <= 1'b1;
        a_fill_slot_q      <= evict_slot;
        a_fill_m_q         <= pf_a_cand_m;
        a_fill_s_q         <= pf_a_cand_s;
        a_fill_pair_mode_q <= (a_row_stride_q <= 16'd2);
        a_fill_cnt_q       <= pf_a_cnt_c;
        a_fill_step_q      <= 5'd0;
        a_fill_tot_q       <= (a_row_stride_q <= 16'd2) ? 5'd8 : 5'd16;
        a_fill_addr_q      <= pf_a_cand_addr;
      end else if (a_fill_last_req) begin
        a_fill_busy_q <= 1'b0;
        a_fill_step_q <= a_fill_step_q + 5'd1;
      end else if (a_req_fire) begin
        a_fill_step_q <= a_fill_step_q + 5'd1;
        a_fill_addr_q <= a_fill_addr_q + a_fill_step_inc_c;
      end else if (pf_a_launch) begin
        a_fill_busy_q      <= 1'b1;
        a_fill_slot_q      <= evict_slot;
        a_fill_m_q         <= pf_a_cand_m;
        a_fill_s_q         <= pf_a_cand_s;
        a_fill_pair_mode_q <= (a_row_stride_q <= 16'd2);
        a_fill_cnt_q       <= pf_a_cnt_c;
        a_fill_step_q      <= 5'd0;
        a_fill_tot_q       <= (a_row_stride_q <= 16'd2) ? 5'd8 : 5'd16;
        a_fill_addr_q      <= pf_a_cand_addr;
      end

      // -----------------------------------------------------------------------
      // L1 B (Port M4) Continuous Stream Prefetch (zero tile-boundary cold-start)
      // -----------------------------------------------------------------------
      b_pref_inflight_q <= (l1_b_rd_valid_o && l1_b_rd_ready_i);
      if (l1_b_rd_valid_o && l1_b_rd_ready_i) begin
        b_pref_rsp_slot_q <= b_pref_slot_q;
        b_pref_slot_q     <= ~b_pref_slot_q;
        if ((b_pref_k_q + 14'd1) < cmd_q.k_tiles) begin
          b_pref_k_q    <= b_pref_k_q + 14'd1;
          b_pref_addr_q <= b_pref_addr_q + b_k_stride_q;
        end else begin
          b_pref_k_q <= 14'd0;
          if ((b_pref_n_q + 14'd1) < cmd_q.n_tiles) begin
            b_pref_n_q      <= b_pref_n_q + 14'd1;
            b_pref_n_base_q <= b_pref_n_base_q + 16'd4;
            b_pref_addr_q   <= b_pref_n_base_q + 16'd4;
          end else if ((b_pref_m_q + 14'd1) < cmd_q.m_tiles) begin
            b_pref_m_q      <= b_pref_m_q + 14'd1;
            b_pref_n_q      <= 14'd0;
            b_pref_n_base_q <= cmd_q.l1_b;
            b_pref_addr_q   <= cmd_q.l1_b;
          end else begin
            b_pref_done_q <= 1'b1;
          end
        end
      end
      if (l1_b_rd_rvalid_i) begin
        ibuf_b_vld_q[b_pref_rsp_slot_q] <= 1'b1;
      end

      // -----------------------------------------------------------------------
      // Main MXU 6-State Control FSM
      // -----------------------------------------------------------------------
      case (state_q)
        MXU_IDLE: begin
          a_rd_vld_q <= 1'b0;
          if (cmd_valid_i && cmd_ready_o) begin
            cmd_q              <= cmd_i;
            acc_bank_q         <= cmd_i.acc_dst[11];
            a_row_stride_q     <= cmd_a_stride_c;
            num_slices_q       <= cmd_num_slices_c[10:0];
            chk_dim_oob_q      <= cmd_dim_oob_c;
            chk_mn_q           <= cmd_mn_prod_c[9:0];
            chk_ma_q           <= cmd_ma_prod_c[15:0];
            chk_kn_q           <= cmd_kn_prod_c;
            m_idx_q            <= 14'd0;
            n_idx_q            <= 14'd0;
            k_idx_q            <= 14'd0;
            m_last_q           <= cmd_i.m_tiles - 14'd1;
            n_last_q           <= cmd_i.n_tiles - 14'd1;
            k_last_q           <= cmd_i.k_tiles - 14'd1;
            sub_k_q            <= 3'd0;
            cur_tile_acc_row_q <= cmd_i.acc_dst[8:1];
            a_m_base_q         <= cmd_i.l1_a;
            a_cur_s_addr_q     <= cmd_i.l1_a;
            a_m_stride_q       <= {cmd_a_stride_c[11:0], 4'd0};
            a_slot_vld_q       <= '0;
            a_fill_busy_q      <= 1'b0;
            b_pref_m_q         <= 14'd0;
            b_pref_n_q         <= 14'd0;
            b_pref_k_q         <= 14'd0;
            b_pref_done_q      <= 1'b0;
            b_pref_n_base_q    <= cmd_i.l1_b;
            b_k_stride_q       <= {cmd_i.n_tiles, 2'b00};
            b_pref_addr_q      <= cmd_i.l1_b;
            b_pref_slot_q      <= 1'b0;
            b_comp_slot_q      <= 1'b0;
            ibuf_b_vld_q[0]    <= 1'b0;
            ibuf_b_vld_q[1]    <= 1'b0;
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
            // Launch initial fill of (m=0, slice=0) into Slot 0
            a_m_next_base_q    <= a_m_base_q + a_m_stride_q;
            a_fill_busy_q      <= 1'b1;
            a_fill_slot_q      <= 2'd0;
            a_fill_m_q         <= 4'd0;
            a_fill_s_q         <= 11'd0;
            a_fill_pair_mode_q <= (a_row_stride_q <= 16'd2);
            a_fill_cnt_q       <= (a_row_stride_q == 16'd1) ? 3'd2 :
                                  (a_row_stride_q == 16'd2) ? 3'd4 :
                                  ((16'd1 < a_row_stride_q) ? 3'd2 : 3'd1);
            a_fill_step_q      <= 5'd0;
            a_fill_tot_q       <= (a_row_stride_q <= 16'd2) ? 5'd8 : 5'd16;
            a_fill_addr_q      <= a_m_base_q;
            state_q            <= MXU_FILL_A;
          end
        end

        MXU_FILL_A: begin
          // Wait until target (m_idx_q, cur_s_c) becomes resident in IBUF_A
          if (cur_a_hit) begin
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
          if (!pipe_flushing_or_pending && (pre_req_row_q < 5'd16)) begin
            pre_req_row_q <= pre_req_row_q + 5'd1;
          end
          if (acc_mxu_rvalid) begin
            pre_rsp_row_q <= pre_rsp_row_q + 5'd1;
            if (pre_rsp_row_q == 5'd15) begin
              state_q <= MXU_COMPUTE;
            end
          end
        end

        MXU_COMPUTE: begin
          if (defensive_a_fill) begin
            // Defensive on-demand fill if current slice is not resident and no background fill active
            a_fill_busy_q      <= 1'b1;
            a_fill_slot_q      <= evict_vld ? evict_slot : 2'd0;
            a_fill_m_q         <= m_idx_q[3:0];
            a_fill_s_q         <= cur_s_c;
            a_fill_pair_mode_q <= (a_row_stride_q <= 16'd2);
            a_fill_cnt_q       <= cnt_s0_c;
            a_fill_step_q      <= 5'd0;
            a_fill_tot_q       <= (a_row_stride_q <= 16'd2) ? 5'd8 : 5'd16;
            a_fill_addr_q      <= a_cur_s_addr_q;
            state_q            <= MXU_FILL_A;
          end else if (comp_fire) begin
            if (!comp_is_last_subk) begin
              sub_k_q <= sub_k_q + 3'd1;
            end else begin
              sub_k_q                     <= 3'd0;
              ibuf_b_vld_q[b_comp_slot_q] <= 1'b0;
              b_comp_slot_q               <= ~b_comp_slot_q;

              if (!comp_is_last_k) begin
                k_idx_q <= k_idx_q + 14'd1;
                if (k_idx_q[2:0] == 3'd7) begin
                  a_cur_s_addr_q <= a_cur_s_addr_q + 16'd2;
                end
              end else begin
                // Final beat of current (m_t, n_t) tile launched into Stage 1!
                if (tile_is_last_n && tile_is_last_m) begin
                  state_q <= MXU_DRAIN_WAIT;
                end else begin
                  m_idx_q            <= next_m_idx;
                  n_idx_q            <= next_n_idx;
                  k_idx_q            <= 14'd0;
                  cur_tile_acc_row_q <= cur_tile_acc_row_q + 8'd16;
                  if (tile_is_last_n) begin
                    a_m_base_q      <= a_m_next_base_q;
                    a_m_next_base_q <= a_m_next_base_q + a_m_stride_q;
                    a_cur_s_addr_q  <= a_m_next_base_q;
                  end else begin
                    a_cur_s_addr_q  <= a_m_base_q;
                  end
                  if (cmd_q.acc_en) begin
                    pre_req_row_q <= 5'd0;
                    pre_rsp_row_q <= 5'd0;
                    state_q       <= MXU_PRELOAD_ACC;
                  end
                end
              end
            end
          end
        end

        MXU_DRAIN_WAIT: begin
          a_rd_vld_q <= 1'b0;
          // Wait until 3-stage mac_pe drain + final 16-cycle ACC flush + in-flight A/B prefetches complete
          if (!pipe_flushing_or_pending && !b_pref_inflight_q && !a_req_inflight_q && !a_fill_busy_q) begin
            state_q <= MXU_IDLE;
          end
        end

        default: state_q <= MXU_IDLE;
      endcase
    end
  end

endmodule
