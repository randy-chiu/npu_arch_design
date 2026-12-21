// Design-Doc: rtl/docs/2.1b_tma_l1xbar_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.1, §1.3, §2.4, §3.3, §3.4, §4.5, §5
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 3: TMA_LD + TMA_ST + TMA_COPY_L1 + IFETCH AXI4 Master Arbiter
// Full-duplex concurrent Read (IFETCH + TMA_LD) and Write (TMA_ST) with 4KB splitter & exact WSTRB
// Strictly aligned with rtl/docs/p1_mas_pinlist.md §3.3 & PM Ruling #23 (P1-5)
`include "npu_p1_pkg.sv"

module tma_top #(
    parameter int unsigned L1_KB           = NPU_GEN1_L1_KB,
    parameter int unsigned AXI_DATA_W      = NPU_GEN1_AXI_DATA_BITS,
    parameter int unsigned AXI_ADDR_W      = NPU_EXT_ADDR_BITS,
    parameter int unsigned AXI_ID_W        = 4,
    parameter int unsigned AXI_OUTSTANDING = NPU_GEN1_AXI_OUTSTANDING
) (
    input  logic                    clk_core,
    input  logic                    rst_core_n,
    input  logic                    soft_rst_i,
    input  logic                    drain_req_i,

    // TMA_LD Command Interface
    input  logic                    cmd_ld_valid_i,
    output logic                    cmd_ld_ready_o,
    input  npu_tma_ld_cmd_t         cmd_ld_i,

    // TMA_ST Command Interface (TMA_STORE_2D | TMA_COPY_L1)
    input  logic                    cmd_st_valid_i,
    output logic                    cmd_st_ready_o,
    input  npu_tma_st_cmd_t         cmd_st_i,

    // IFETCH Read Request / Response (from Core Frontend)
    input  logic                    ifetch_req_valid_i,
    output logic                    ifetch_req_ready_o,
    input  logic [AXI_ADDR_W-1:0]   ifetch_req_addr_i,
    input  logic [15:0]             ifetch_req_bytes_i,
    output logic                    ifetch_rsp_valid_o,
    input  logic                    ifetch_rsp_ready_i,
    output logic [63:0]             ifetch_rsp_data_o,
    output logic                    ifetch_rsp_err_o,

    // L1 Crossbar Ports (M0: TMA_LD Write, M1: TMA_ST Read, M2: TMA_COPY_L1 Write)
    output logic                    l1_ld_wr_valid_o,
    input  logic                    l1_ld_wr_ready_i,
    output logic [15:0]             l1_ld_wr_addr_o,
    output logic [255:0]            l1_ld_wr_data_o,
    output logic [31:0]             l1_ld_wr_strb_o,

    output logic                    l1_st_rd_valid_o,
    input  logic                    l1_st_rd_ready_i,
    output logic [15:0]             l1_st_rd_addr_o,
    input  logic                    l1_st_rd_rvalid_i,
    input  logic [255:0]            l1_st_rd_rdata_i,

    output logic                    l1_cp_wr_valid_o,
    input  logic                    l1_cp_wr_ready_i,
    output logic [15:0]             l1_cp_wr_addr_o,
    output logic [255:0]            l1_cp_wr_data_o,
    output logic [31:0]             l1_cp_wr_strb_o,

    // AXI4 Master Interface
    output logic [AXI_ID_W-1:0]     m_axi_awid,
    output logic [AXI_ADDR_W-1:0]   m_axi_awaddr,
    output logic [7:0]              m_axi_awlen,
    output logic [2:0]              m_axi_awsize,
    output logic [1:0]              m_axi_awburst,
    output logic                    m_axi_awlock,
    output logic [3:0]              m_axi_awcache,
    output logic [2:0]              m_axi_awprot,
    output logic [3:0]              m_axi_awqos,
    output logic                    m_axi_awvalid,
    input  logic                    m_axi_awready,
    output logic [AXI_DATA_W-1:0]   m_axi_wdata,
    output logic [AXI_DATA_W/8-1:0] m_axi_wstrb,
    output logic                    m_axi_wlast,
    output logic                    m_axi_wvalid,
    input  logic                    m_axi_wready,
    input  logic [AXI_ID_W-1:0]     m_axi_bid,
    input  logic [1:0]              m_axi_bresp,
    input  logic                    m_axi_bvalid,
    output logic                    m_axi_bready,
    output logic [AXI_ID_W-1:0]     m_axi_arid,
    output logic [AXI_ADDR_W-1:0]   m_axi_araddr,
    output logic [7:0]              m_axi_arlen,
    output logic [2:0]              m_axi_arsize,
    output logic [1:0]              m_axi_arburst,
    output logic                    m_axi_arlock,
    output logic [3:0]              m_axi_arcache,
    output logic [2:0]              m_axi_arprot,
    output logic [3:0]              m_axi_arqos,
    output logic                    m_axi_arvalid,
    input  logic                    m_axi_arready,
    input  logic [AXI_ID_W-1:0]     m_axi_rid,
    input  logic [AXI_DATA_W-1:0]   m_axi_rdata,
    input  logic [1:0]              m_axi_rresp,
    input  logic                    m_axi_rlast,
    input  logic                    m_axi_rvalid,
    output logic                    m_axi_rready,

    // Status & Fault Reporting
    output logic                    pipe_busy_ld_o,
    output logic                    pipe_idle_ld_o,
    output logic                    pipe_busy_st_o,
    output logic                    pipe_idle_st_o,
    output logic                    axi_inflight_any_o,
    output logic                    fault_valid_o,
    output logic [6:0]              fault_irq_mask_o
);

  localparam int unsigned BEAT_BYTES   = AXI_DATA_W / 8;         // 32 or 16
  localparam int unsigned LOG2_BEAT_B  = $clog2(BEAT_BYTES);     // 5 or 4
  localparam int unsigned L1_MAX_LINES = (L1_KB * 1024) / NPU_L1_LINE_BYTES;
  localparam int unsigned WORDS64_PER_BEAT = BEAT_BYTES / 8;     // 4 (256b) or 2 (128b)

  logic _unused_ok;
  assign _unused_ok = &{1'b0, AXI_OUTSTANDING, m_axi_bid, if_split_foff[2:0],
                        cmd_ld_i.hdr, cmd_ld_i.ld_dtype, cmd_ld_i.pad_val[15:8],
                        ld_cmd_q.hdr, ld_cmd_q.ld_dtype, ld_cmd_q.pad_val[15:8],
                        cmd_st_i.hdr, st_cmd_q.hdr, st_cmd_q.opcode};

  // Fixed AXI4 Attributes (INCR, Normal Non-cacheable Modifiable, Non-Secure Data)
  assign m_axi_awsize  = 3'(LOG2_BEAT_B);
  assign m_axi_awburst = 2'b01;
  assign m_axi_awlock  = 1'b0;
  assign m_axi_awcache = 4'b0011;
  assign m_axi_awprot  = 3'b010;
  assign m_axi_awqos   = 4'h0;

  assign m_axi_arsize  = 3'(LOG2_BEAT_B);
  assign m_axi_arburst = 2'b01;
  assign m_axi_arlock  = 1'b0;
  assign m_axi_arcache = 4'b0011;
  assign m_axi_arprot  = 3'b010;
  assign m_axi_arqos   = 4'h0;

  // ===========================================================================
  // 1. IFETCH Engine (AXI AR ID = 4'b0000, bursts aligned 64-bit instructions)
  // ===========================================================================
  typedef enum logic [1:0] {
    IF_IDLE = 2'd0,
    IF_AR   = 2'd1,
    IF_R    = 2'd2,
    IF_EMIT = 2'd3
  } if_state_e;

  if_state_e          if_state_q;
  logic [AXI_ADDR_W-1:0] if_addr_q;
  logic [15:0]        if_rem_bytes_q;
  logic [15:0]        if_chunk_bytes_q;
  logic [AXI_DATA_W-1:0] if_beat_q;
  logic [2:0]         if_word_idx_q;
  logic [2:0]         if_word_cnt_q;
  logic               if_beat_last_q;
  logic               if_err_q;

  logic [AXI_ADDR_W-1:0] if_split_addr;
  logic [7:0]            if_split_len;
  logic [15:0]           if_split_chunk;
  logic [4:0]            if_split_foff;

  axi4_4kb_splitter #(
      .AXI_DATA_W (AXI_DATA_W),
      .AXI_ADDR_W (AXI_ADDR_W),
      .MAX_BEATS  (16)
  ) u_if_splitter (
      .cur_addr_i       (if_addr_q),
      .rem_bytes_i      (if_rem_bytes_q),
      .aligned_addr_o   (if_split_addr),
      .axlen_o          (if_split_len),
      .chunk_bytes_o    (if_split_chunk),
      .first_beat_off_o (if_split_foff)
  );

  assign ifetch_req_ready_o = (if_state_q == IF_IDLE) && !drain_req_i;
  assign ifetch_rsp_valid_o = (if_state_q == IF_EMIT);
  assign ifetch_rsp_data_o  = if_beat_q[if_word_idx_q[1:0]*64 +: 64];
  assign ifetch_rsp_err_o   = if_err_q;

  // ===========================================================================
  // 2. TMA_LD Engine (AXI AR ID = 4'b1000, arbitrary alignment + 4KB split + L1 OOB)
  // ===========================================================================
  typedef enum logic [2:0] {
    LD_IDLE    = 3'd0,
    LD_ROW_CHK = 3'd1,
    LD_AR      = 3'd2,
    LD_R_BEAT  = 3'd3,
    LD_WR_L1   = 3'd4
  } ld_state_e;

  ld_state_e             ld_state_q;
  npu_tma_ld_cmd_t       ld_cmd_q;
  logic [15:0]           ld_row_q;
  logic [AXI_ADDR_W-1:0] ld_cur_addr_q;
  logic [15:0]           ld_row_rem_q;
  logic [15:0]           ld_l1_line_q;
  logic [4:0]            ld_first_off_q;
  logic                  ld_first_beat_q;
  logic [15:0]           ld_burst_rem_q;

  // 64-byte staging FIFO for beat-to-32B-L1-line assembly
  logic [511:0]          ld_stage_q;
  logic [6:0]            ld_stage_cnt_q; // 0..64 valid bytes
  logic                  ld_row_r_done_q;
  logic                  ld_err_drain_q;
  logic                  ld_fault_oob_q;
  logic                  ld_fault_axi_q;

  logic [AXI_ADDR_W-1:0] ld_split_addr;
  logic [7:0]            ld_split_len;
  logic [15:0]           ld_split_chunk;
  logic [4:0]            ld_split_foff;

  axi4_4kb_splitter #(
      .AXI_DATA_W (AXI_DATA_W),
      .AXI_ADDR_W (AXI_ADDR_W),
      .MAX_BEATS  (16)
  ) u_ld_splitter (
      .cur_addr_i       (ld_cur_addr_q),
      .rem_bytes_i      (ld_row_rem_q),
      .aligned_addr_o   (ld_split_addr),
      .axlen_o          (ld_split_len),
      .chunk_bytes_o    (ld_split_chunk),
      .first_beat_off_o (ld_split_foff)
  );

  // ===========================================================================
  // 3. Shared AXI4 AR / R Channel Arbiter (IFETCH ID[3]=0 priority > TMA_LD ID[3]=1)
  // ===========================================================================
  logic ar_if_req, ar_ld_req;
  logic ar_hold_valid_q;
  logic [AXI_ID_W-1:0]   ar_hold_id_q;
  logic [AXI_ADDR_W-1:0] ar_hold_addr_q;
  logic [7:0]            ar_hold_len_q;
  logic [4:0]            rd_outst_q;

  assign ar_if_req = (if_state_q == IF_AR) && !drain_req_i;
  assign ar_ld_req = (ld_state_q == LD_AR) && !drain_req_i;

  // Registered AR channel guarantees AXI4 VALID/payload stability
  assign m_axi_arvalid = ar_hold_valid_q;
  assign m_axi_arid    = ar_hold_id_q;
  assign m_axi_araddr  = ar_hold_addr_q;
  assign m_axi_arlen   = ar_hold_len_q;

  logic ar_if_grant, ar_ld_grant;
  assign ar_if_grant = !ar_hold_valid_q && ar_if_req;
  assign ar_ld_grant = !ar_hold_valid_q && !ar_if_req && ar_ld_req;

  logic r_is_if, r_is_ld;
  assign r_is_if = (m_axi_rid[AXI_ID_W-1] == 1'b0);
  assign r_is_ld = (m_axi_rid[AXI_ID_W-1] == 1'b1);

  logic if_r_accept, ld_r_accept, ld_discard_mode;
  assign ld_discard_mode = ld_err_drain_q || drain_req_i;
  assign if_r_accept = (if_state_q == IF_R);
  assign ld_r_accept = (ld_state_q == LD_R_BEAT) &&
                       (ld_discard_mode || (ld_stage_cnt_q <= 7'(64 - BEAT_BYTES)));
  assign m_axi_rready = (r_is_if && if_r_accept) || (r_is_ld && ld_r_accept);

  // L1 Write output from TMA_LD staging buffer
  logic [255:0] ld_l1_wdata_comb;
  logic [31:0]  ld_l1_wstrb_comb;
  always_comb begin
    ld_l1_wdata_comb = ld_stage_q[255:0];
    ld_l1_wstrb_comb = 32'hFFFF_FFFF;
    if (ld_stage_cnt_q < 7'd32) begin
      for (int b = 0; b < 32; b = b + 1) begin
        if (7'(b) >= ld_stage_cnt_q) begin
          if (ld_cmd_q.zero_pad) begin
            ld_l1_wdata_comb[b*8 +: 8] = ld_cmd_q.pad_val[7:0];
            ld_l1_wstrb_comb[b]        = 1'b1;
          end else begin
            ld_l1_wstrb_comb[b]        = 1'b0;
          end
        end
      end
    end
  end

  assign l1_ld_wr_valid_o = (ld_state_q == LD_WR_L1);
  assign l1_ld_wr_addr_o  = ld_l1_line_q;
  assign l1_ld_wr_data_o  = ld_l1_wdata_comb;
  assign l1_ld_wr_strb_o  = ld_l1_wstrb_comb;

  assign cmd_ld_ready_o = (ld_state_q == LD_IDLE) && !drain_req_i;
  assign pipe_busy_ld_o = (ld_state_q != LD_IDLE);
  assign pipe_idle_ld_o = (ld_state_q == LD_IDLE);

  // ===========================================================================
  // 4. TMA_ST & TMA_COPY_L1 Engine (Full-Duplex AW/W/B + Exact WSTRB + BRESP Wait)
  // ===========================================================================
  typedef enum logic [3:0] {
    ST_IDLE       = 4'd0,
    ST_ROW_CHK    = 4'd1,
    ST_RD_L1_REQ  = 4'd2,
    ST_RD_L1_RSP  = 4'd3,
    ST_AW_ISSUE   = 4'd4,
    ST_W_BEAT     = 4'd5,
    ST_WAIT_BRESP = 4'd6,
    ST_CP_RD_REQ  = 4'd7,
    ST_CP_RD_RSP  = 4'd8,
    ST_CP_WR_REQ  = 4'd9
  } st_state_e;

  st_state_e             st_state_q;
  npu_tma_st_cmd_t       st_cmd_q;
  logic [15:0]           st_row_q;
  logic [15:0]           st_col_q;
  logic [15:0]           st_lines_per_row_q;
  logic [AXI_ADDR_W-1:0] st_cur_addr_q;
  logic [15:0]           st_row_rem_q;
  logic [15:0]           st_l1_line_q;
  logic [511:0]          st_stage_q;
  logic [6:0]            st_stage_cnt_q; // 0..64 valid bytes buffered from L1
  logic [15:0]           st_row_l1_rem_q;
  logic [7:0]            st_beats_rem_q;
  logic [4:0]            st_beat_off_q;
  logic [15:0]           st_burst_rem_q;
  logic [4:0]            wr_outst_q;
  logic                  st_fault_oob_q;
  logic                  st_fault_axi_q;

  logic                  aw_hold_valid_q;
  logic [AXI_ADDR_W-1:0] aw_hold_addr_q;
  logic [7:0]            aw_hold_len_q;

  logic                  w_hold_valid_q;
  logic [AXI_DATA_W-1:0] w_hold_data_q;
  logic [BEAT_BYTES-1:0] w_hold_strb_q;
  logic                  w_hold_last_q;

  logic [255:0]          cp_data_q;

  logic [AXI_ADDR_W-1:0] st_split_addr;
  logic [7:0]            st_split_len;
  logic [15:0]           st_split_chunk;
  logic [4:0]            st_split_foff;

  axi4_4kb_splitter #(
      .AXI_DATA_W (AXI_DATA_W),
      .AXI_ADDR_W (AXI_ADDR_W),
      .MAX_BEATS  (16)
  ) u_st_splitter (
      .cur_addr_i       (st_cur_addr_q),
      .rem_bytes_i      (st_row_rem_q),
      .aligned_addr_o   (st_split_addr),
      .axlen_o          (st_split_len),
      .chunk_bytes_o    (st_split_chunk),
      .first_beat_off_o (st_split_foff)
  );

  assign m_axi_awid    = 4'd0;
  assign m_axi_awvalid = aw_hold_valid_q;
  assign m_axi_awaddr  = aw_hold_addr_q;
  assign m_axi_awlen   = aw_hold_len_q;

  assign m_axi_wvalid  = w_hold_valid_q;
  assign m_axi_wdata   = w_hold_data_q;
  assign m_axi_wstrb   = w_hold_strb_q;
  assign m_axi_wlast   = w_hold_last_q;
  assign m_axi_bready  = 1'b1;

  assign l1_st_rd_valid_o = (st_state_q == ST_RD_L1_REQ) || (st_state_q == ST_CP_RD_REQ);
  assign l1_st_rd_addr_o  = st_l1_line_q;

  // #23 P1-5: TMA_COPY_L1(mode_2d=1) exact tail-byte wstrb mask on last line of each row
  logic [31:0] cp_wstrb_comb;
  logic [4:0]  cp_tail_bytes;
  assign cp_tail_bytes = st_cmd_q.row_bytes[4:0];
  always_comb begin
    cp_wstrb_comb = 32'hFFFF_FFFF;
    if (st_cmd_q.mode_2d && (st_col_q == (st_lines_per_row_q - 16'd1)) && (cp_tail_bytes != 5'd0)) begin
      cp_wstrb_comb = (32'h1 << cp_tail_bytes) - 32'h1;
    end
  end

  assign l1_cp_wr_valid_o = (st_state_q == ST_CP_WR_REQ);
  assign l1_cp_wr_addr_o  = st_cmd_q.mode_2d
                            ? (st_cmd_q.l1_dst + st_row_q * st_cmd_q.l1_stride_lines + st_col_q)
                            : (st_cmd_q.l1_dst + st_col_q);
  assign l1_cp_wr_data_o  = cp_data_q;
  assign l1_cp_wr_strb_o  = cp_wstrb_comb;

  assign cmd_st_ready_o = (st_state_q == ST_IDLE) && !drain_req_i;
  assign pipe_busy_st_o = (st_state_q != ST_IDLE);
  assign pipe_idle_st_o = (st_state_q == ST_IDLE) && (wr_outst_q == 5'd0);

  assign axi_inflight_any_o = (rd_outst_q != 5'd0) || (wr_outst_q != 5'd0) ||
                              ar_hold_valid_q || aw_hold_valid_q || w_hold_valid_q;

  assign fault_valid_o    = ld_fault_oob_q || ld_fault_axi_q || st_fault_oob_q || st_fault_axi_q;
  assign fault_irq_mask_o = ({7{ld_fault_oob_q || st_fault_oob_q}} & (7'd1 << IRQ_BIT_L1_OOB)) |
                            ({7{ld_fault_axi_q || st_fault_axi_q}} & (7'd1 << IRQ_BIT_AXI_BUS_ERR));

  // Helper combinational values for beat byte extraction in LD_R_BEAT and ST_W_BEAT
  logic [6:0]            ld_valid_in_beat;
  logic [511:0]          ld_stage_next;
  logic [6:0]            ld_stage_cnt_next;
  logic [4:0]            ld_beat_start;
  logic [6:0]            ld_beat_avail;

  always_comb begin
    ld_beat_start    = ld_first_beat_q ? ld_first_off_q : 5'd0;
    ld_beat_avail    = 7'(BEAT_BYTES) - {2'd0, ld_beat_start};
    ld_valid_in_beat = ({9'd0, ld_beat_avail} < ld_burst_rem_q) ? ld_beat_avail : ld_burst_rem_q[6:0];
    ld_stage_next    = ld_stage_q;
    for (int b = 0; b < BEAT_BYTES; b = b + 1) begin
      if (7'(b) < ld_valid_in_beat) begin
        ld_stage_next[(ld_stage_cnt_q + 7'(b))*8 +: 8] = m_axi_rdata[(({2'd0, ld_beat_start} + 7'(b))*8) +: 8];
      end
    end
    ld_stage_cnt_next = ld_stage_cnt_q + ld_valid_in_beat;
  end

  logic [6:0]            st_beat_cap;
  logic [6:0]            st_beat_take;
  logic [AXI_DATA_W-1:0] st_wdata_next;
  logic [BEAT_BYTES-1:0] st_wstrb_next;

  logic [LOG2_BEAT_B-1:0] st_byte_idx;
  always_comb begin
    st_beat_cap   = 7'(BEAT_BYTES) - {2'd0, st_beat_off_q};
    st_beat_take  = ({9'd0, st_beat_cap} < st_burst_rem_q) ? st_beat_cap : st_burst_rem_q[6:0];
    st_wdata_next = '0;
    st_wstrb_next = '0;
    st_byte_idx   = '0;
    for (int b = 0; b < BEAT_BYTES; b = b + 1) begin
      if (7'(b) < st_beat_take) begin
        st_byte_idx = st_beat_off_q[LOG2_BEAT_B-1:0] + LOG2_BEAT_B'(b);
        st_wdata_next[st_byte_idx*8 +: 8] = st_stage_q[b*8 +: 8];
        st_wstrb_next[st_byte_idx]        = 1'b1;
      end
    end
  end

  // Combinational helpers for FSM branches (avoid local declarations inside always_ff for Yosys)
  logic [15:0] if_words_avail, if_words_rem;
  assign if_words_avail = 16'(WORDS64_PER_BEAT) - {13'd0, if_word_idx_q};
  assign if_words_rem   = if_chunk_bytes_q >> 3;

  logic [15:0] ld_row_lines_c;
  logic [31:0] ld_row_l1_start_c;
  assign ld_row_lines_c    = (ld_cmd_q.row_bytes + 16'd31) >> 5;
  assign ld_row_l1_start_c = {16'd0, ld_cmd_q.l1_dst} + ({16'd0, ld_row_q} * {16'd0, ld_cmd_q.l1_stride_lines});

  logic [15:0] st_row_lines_c;
  logic [31:0] st_row_l1_start_c;
  assign st_row_lines_c    = (st_cmd_q.row_bytes + 16'd31) >> 5;
  assign st_row_l1_start_c = {16'd0, st_cmd_q.l1_src} + ({16'd0, st_row_q} * {16'd0, st_cmd_q.l1_stride_lines});

  logic [6:0]  st_take_l1_c;
  assign st_take_l1_c = (st_row_l1_rem_q < 16'd32) ? st_row_l1_rem_q[6:0] : 7'd32;

  // Main Sequential Block
  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      if_state_q        <= IF_IDLE;
      if_addr_q         <= '0;
      if_rem_bytes_q    <= 16'd0;
      if_chunk_bytes_q  <= 16'd0;
      if_beat_q         <= '0;
      if_word_idx_q     <= 3'd0;
      if_word_cnt_q     <= 3'd0;
      if_beat_last_q    <= 1'b0;
      if_err_q          <= 1'b0;

      ld_state_q        <= LD_IDLE;
      ld_cmd_q          <= '0;
      ld_row_q          <= 16'd0;
      ld_cur_addr_q     <= '0;
      ld_row_rem_q      <= 16'd0;
      ld_l1_line_q      <= 16'd0;
      ld_first_off_q    <= 5'd0;
      ld_first_beat_q   <= 1'b0;
      ld_burst_rem_q    <= 16'd0;
      ld_stage_q        <= 512'd0;
      ld_stage_cnt_q    <= 7'd0;
      ld_row_r_done_q   <= 1'b0;
      ld_err_drain_q    <= 1'b0;
      ld_fault_oob_q    <= 1'b0;
      ld_fault_axi_q    <= 1'b0;

      ar_hold_valid_q   <= 1'b0;
      ar_hold_id_q      <= '0;
      ar_hold_addr_q    <= '0;
      ar_hold_len_q     <= 8'd0;
      rd_outst_q        <= 5'd0;

      st_state_q        <= ST_IDLE;
      st_cmd_q          <= '0;
      st_row_q          <= 16'd0;
      st_col_q          <= 16'd0;
      st_lines_per_row_q<= 16'd0;
      st_cur_addr_q     <= '0;
      st_row_rem_q      <= 16'd0;
      st_l1_line_q      <= 16'd0;
      st_stage_q        <= 512'd0;
      st_stage_cnt_q    <= 7'd0;
      st_row_l1_rem_q   <= 16'd0;
      st_beats_rem_q    <= 8'd0;
      st_beat_off_q     <= 5'd0;
      st_burst_rem_q    <= 16'd0;
      wr_outst_q        <= 5'd0;
      st_fault_oob_q    <= 1'b0;
      st_fault_axi_q    <= 1'b0;

      aw_hold_valid_q   <= 1'b0;
      aw_hold_addr_q    <= '0;
      aw_hold_len_q     <= 8'd0;
      w_hold_valid_q    <= 1'b0;
      w_hold_data_q     <= '0;
      w_hold_strb_q     <= '0;
      w_hold_last_q     <= 1'b0;
      cp_data_q         <= 256'd0;
    end else if (soft_rst_i) begin
      if_state_q        <= IF_IDLE;
      if_err_q          <= 1'b0;
      ld_state_q        <= LD_IDLE;
      ld_err_drain_q    <= 1'b0;
      ld_stage_cnt_q    <= 7'd0;
      st_state_q        <= ST_IDLE;
      ld_fault_oob_q    <= 1'b0;
      ld_fault_axi_q    <= 1'b0;
      st_fault_oob_q    <= 1'b0;
      st_fault_axi_q    <= 1'b0;
      ar_hold_valid_q   <= 1'b0;
      aw_hold_valid_q   <= 1'b0;
      w_hold_valid_q    <= 1'b0;
      rd_outst_q        <= 5'd0;
      wr_outst_q        <= 5'd0;
    end else begin
      ld_fault_oob_q <= 1'b0;
      ld_fault_axi_q <= 1'b0;
      st_fault_oob_q <= 1'b0;
      st_fault_axi_q <= 1'b0;

      // AR Channel Holding Register & Read Outstanding Counter
      if (ar_hold_valid_q && m_axi_arready) begin
        ar_hold_valid_q <= 1'b0;
      end else if (ar_if_grant) begin
        ar_hold_valid_q <= 1'b1;
        ar_hold_id_q    <= 4'b0000;
        ar_hold_addr_q  <= if_split_addr;
        ar_hold_len_q   <= if_split_len;
      end else if (ar_ld_grant) begin
        ar_hold_valid_q <= 1'b1;
        ar_hold_id_q    <= 4'b1000;
        ar_hold_addr_q  <= ld_split_addr;
        ar_hold_len_q   <= ld_split_len;
      end

      rd_outst_q <= rd_outst_q
                    + {4'd0, (m_axi_arvalid && m_axi_arready)}
                    - {4'd0, (m_axi_rvalid && m_axi_rready && m_axi_rlast)};

      // AW / W / B Outstanding Tracking
      if (aw_hold_valid_q && m_axi_awready) begin
        aw_hold_valid_q <= 1'b0;
      end
      if (w_hold_valid_q && m_axi_wready) begin
        w_hold_valid_q <= 1'b0;
      end
      if (m_axi_bvalid && m_axi_bready) begin
        if (m_axi_bresp != 2'b00) begin
          st_fault_axi_q <= 1'b1;
        end
      end
      wr_outst_q <= wr_outst_q
                    + {4'd0, (m_axi_awvalid && m_axi_awready)}
                    - {4'd0, (m_axi_bvalid && m_axi_bready)};

      // -----------------------------------------------------------------------
      // IFETCH FSM
      // -----------------------------------------------------------------------
      case (if_state_q)
        IF_IDLE: begin
          if (ifetch_req_valid_i && ifetch_req_ready_o) begin
            if (ifetch_req_bytes_i == 16'd0) begin
              if_state_q <= IF_IDLE;
            end else begin
              if_addr_q      <= ifetch_req_addr_i;
              if_rem_bytes_q <= ifetch_req_bytes_i;
              if_err_q       <= 1'b0;
              if_state_q     <= IF_AR;
            end
          end
        end

        IF_AR: begin
          if (drain_req_i) begin
            if_err_q   <= 1'b0;
            if_state_q <= IF_IDLE;
          end else if (ar_if_grant) begin
            if_chunk_bytes_q <= if_split_chunk;
            if_word_idx_q    <= {1'b0, if_split_foff[4:3]};
            if_err_q         <= 1'b0;
            if_state_q       <= IF_R;
          end
        end

        IF_R: begin
          if (m_axi_rvalid && m_axi_rready && r_is_if) begin
            if (drain_req_i || if_err_q) begin
              if (m_axi_rlast) begin
                if_err_q   <= 1'b0;
                if_state_q <= IF_IDLE;
              end
            end else begin
              if_beat_q      <= m_axi_rdata;
              if_beat_last_q <= m_axi_rlast;
              if_err_q       <= (m_axi_rresp != 2'b00);
              if_word_cnt_q  <= (if_words_rem < if_words_avail) ? if_words_rem[2:0] : if_words_avail[2:0];
              if_state_q     <= IF_EMIT;
            end
          end
        end

        IF_EMIT: begin
          if (drain_req_i) begin
            if (if_beat_last_q) begin
              if_err_q   <= 1'b0;
              if_state_q <= IF_IDLE;
            end else begin
              if_state_q <= IF_R;
            end
          end else if (ifetch_rsp_valid_o && ifetch_rsp_ready_i) begin
            if (if_err_q) begin
              if (if_beat_last_q) begin
                if_err_q   <= 1'b0;
                if_state_q <= IF_IDLE;
              end else begin
                if_state_q <= IF_R;
              end
            end else if (if_word_cnt_q > 3'd1) begin
              if_word_idx_q    <= if_word_idx_q + 3'd1;
              if_word_cnt_q    <= if_word_cnt_q - 3'd1;
              if_chunk_bytes_q <= if_chunk_bytes_q - 16'd8;
              if_rem_bytes_q   <= if_rem_bytes_q - 16'd8;
              if_addr_q        <= if_addr_q + 48'd8;
            end else begin
              if_word_idx_q    <= 3'd0;
              if_chunk_bytes_q <= if_chunk_bytes_q - 16'd8;
              if_rem_bytes_q   <= if_rem_bytes_q - 16'd8;
              if_addr_q        <= if_addr_q + 48'd8;
              if (if_rem_bytes_q <= 16'd8) begin
                if_state_q <= IF_IDLE;
              end else if (if_beat_last_q) begin
                if_state_q <= IF_AR;
              end else begin
                if_state_q <= IF_R;
              end
            end
          end
        end

        default: if_state_q <= IF_IDLE;
      endcase

      // -----------------------------------------------------------------------
      // TMA_LD FSM
      // -----------------------------------------------------------------------
      case (ld_state_q)
        LD_IDLE: begin
          if (cmd_ld_valid_i && cmd_ld_ready_o) begin
            ld_cmd_q       <= cmd_ld_i;
            ld_row_q       <= 16'd0;
            ld_err_drain_q <= 1'b0;
            if (cmd_ld_i.rows == 16'd0 || cmd_ld_i.row_bytes == 16'd0) begin
              ld_state_q <= LD_IDLE;
            end else begin
              ld_state_q <= LD_ROW_CHK;
            end
          end
        end

        LD_ROW_CHK: begin
          if (drain_req_i) begin
            ld_err_drain_q <= 1'b0;
            ld_state_q     <= LD_IDLE;
          end else if ((ld_row_l1_start_c + {16'd0, ld_row_lines_c}) > L1_MAX_LINES) begin
            ld_fault_oob_q <= 1'b1;
            ld_state_q     <= LD_IDLE;
          end else begin
            ld_cur_addr_q   <= ld_cmd_q.ext_addr + ({32'd0, ld_row_q} * {16'd0, ld_cmd_q.ext_stride_b});
            ld_row_rem_q    <= ld_cmd_q.row_bytes;
            ld_l1_line_q    <= ld_row_l1_start_c[15:0];
            ld_stage_cnt_q  <= 7'd0;
            ld_row_r_done_q <= 1'b0;
            ld_err_drain_q  <= 1'b0;
            ld_state_q      <= LD_AR;
          end
        end

        LD_AR: begin
          if (drain_req_i) begin
            ld_err_drain_q <= 1'b0;
            ld_state_q     <= LD_IDLE;
          end else if (ar_ld_grant) begin
            ld_first_off_q  <= ld_split_foff;
            ld_first_beat_q <= 1'b1;
            ld_burst_rem_q  <= ld_split_chunk;
            ld_cur_addr_q   <= ld_cur_addr_q + {32'd0, ld_split_chunk};
            ld_row_rem_q    <= ld_row_rem_q - ld_split_chunk;
            ld_err_drain_q  <= 1'b0;
            ld_state_q      <= LD_R_BEAT;
          end
        end

        LD_R_BEAT: begin
          if (m_axi_rvalid && m_axi_rready && r_is_ld) begin
            ld_first_beat_q <= 1'b0;
            if (ld_discard_mode || (m_axi_rresp != 2'b00)) begin
              if (m_axi_rresp != 2'b00) begin
                ld_fault_axi_q <= 1'b1;
              end
              ld_stage_cnt_q <= 7'd0;
              if (m_axi_rlast) begin
                ld_err_drain_q <= 1'b0;
                ld_state_q     <= LD_IDLE;
              end else begin
                ld_err_drain_q <= 1'b1;
              end
            end else begin
              ld_stage_q     <= ld_stage_next;
              ld_stage_cnt_q <= ld_stage_cnt_next;
              ld_burst_rem_q <= ld_burst_rem_q - {9'd0, ld_valid_in_beat};
              if (m_axi_rlast) begin
                if (ld_row_rem_q == 16'd0) begin
                  ld_row_r_done_q <= 1'b1;
                  ld_state_q      <= LD_WR_L1;
                end else if (ld_stage_cnt_next >= 7'd32) begin
                  ld_state_q      <= LD_WR_L1;
                end else begin
                  ld_state_q      <= LD_AR;
                end
              end else if (ld_stage_cnt_next >= 7'd32) begin
                ld_state_q <= LD_WR_L1;
              end
            end
          end
        end

        LD_WR_L1: begin
          if (l1_ld_wr_valid_o && l1_ld_wr_ready_i) begin
            ld_l1_line_q <= ld_l1_line_q + 16'd1;
            if (drain_req_i) begin
              ld_stage_cnt_q <= 7'd0;
              if (ld_burst_rem_q != 16'd0) begin
                ld_err_drain_q <= 1'b1;
                ld_state_q     <= LD_R_BEAT;
              end else begin
                ld_err_drain_q <= 1'b0;
                ld_state_q     <= LD_IDLE;
              end
            end else if (ld_stage_cnt_q > 7'd32) begin
              ld_stage_q     <= {256'd0, ld_stage_q[511:256]};
              ld_stage_cnt_q <= ld_stage_cnt_q - 7'd32;
              // Stay in LD_WR_L1 if another full line or end-of-row tail remains
              if (!ld_row_r_done_q && ((ld_stage_cnt_q - 7'd32) < 7'd32)) begin
                if (ld_burst_rem_q != 16'd0) ld_state_q <= LD_R_BEAT;
                else                         ld_state_q <= LD_AR;
              end
            end else begin
              ld_stage_cnt_q <= 7'd0;
              if (ld_row_r_done_q) begin
                if ((ld_row_q + 16'd1) >= ld_cmd_q.rows) begin
                  ld_state_q <= LD_IDLE;
                end else begin
                  ld_row_q   <= ld_row_q + 16'd1;
                  ld_state_q <= LD_ROW_CHK;
                end
              end else if (ld_burst_rem_q != 16'd0) begin
                ld_state_q <= LD_R_BEAT;
              end else begin
                ld_state_q <= LD_AR;
              end
            end
          end
        end

        default: ld_state_q <= LD_IDLE;
      endcase

      // -----------------------------------------------------------------------
      // TMA_ST & TMA_COPY_L1 FSM
      // -----------------------------------------------------------------------
      case (st_state_q)
        ST_IDLE: begin
          if (cmd_st_valid_i && cmd_st_ready_o) begin
            st_cmd_q <= cmd_st_i;
            st_row_q <= 16'd0;
            st_col_q <= 16'd0;
            if (cmd_st_i.opcode == NPU_OP_TMA_COPY_L1) begin
              if (cmd_st_i.mode_2d) begin
                if (cmd_st_i.rows == 16'd0 || cmd_st_i.row_bytes == 16'd0) begin
                  st_state_q <= ST_IDLE;
                end else begin
                  st_lines_per_row_q <= (cmd_st_i.row_bytes + 16'd31) >> 5;
                  st_l1_line_q       <= cmd_st_i.l1_src;
                  st_state_q         <= ST_CP_RD_REQ;
                end
              end else begin
                if (cmd_st_i.src_stride_or_cnt == 16'd0) begin
                  st_state_q <= ST_IDLE;
                end else begin
                  st_lines_per_row_q <= cmd_st_i.src_stride_or_cnt;
                  st_l1_line_q       <= cmd_st_i.l1_src;
                  st_state_q         <= ST_CP_RD_REQ;
                end
              end
            end else begin
              if (cmd_st_i.rows == 16'd0 || cmd_st_i.row_bytes == 16'd0) begin
                st_state_q <= ST_IDLE;
              end else begin
                st_state_q <= ST_ROW_CHK;
              end
            end
          end
        end

        ST_ROW_CHK: begin
          if (drain_req_i || st_fault_axi_q) begin
            st_state_q <= ST_WAIT_BRESP;
          end else if ((st_row_l1_start_c + {16'd0, st_row_lines_c}) > L1_MAX_LINES) begin
            st_fault_oob_q <= 1'b1;
            st_state_q     <= ST_WAIT_BRESP;
          end else begin
            st_cur_addr_q   <= st_cmd_q.ext_addr + ({32'd0, st_row_q} * {16'd0, st_cmd_q.ext_stride_b});
            st_row_rem_q    <= st_cmd_q.row_bytes;
            st_row_l1_rem_q <= st_cmd_q.row_bytes;
            st_l1_line_q    <= st_row_l1_start_c[15:0];
            st_stage_cnt_q  <= 7'd0;
            st_state_q      <= ST_AW_ISSUE;
          end
        end

        ST_AW_ISSUE: begin
          if (drain_req_i || st_fault_axi_q) begin
            st_state_q <= ST_WAIT_BRESP;
          end else if (!aw_hold_valid_q) begin
            aw_hold_valid_q <= 1'b1;
            aw_hold_addr_q  <= st_split_addr;
            aw_hold_len_q   <= st_split_len;
            st_beats_rem_q  <= st_split_len + 8'd1;
            st_beat_off_q   <= st_split_foff;
            st_burst_rem_q  <= st_split_chunk;
            st_cur_addr_q   <= st_cur_addr_q + {32'd0, st_split_chunk};
            st_row_rem_q    <= st_row_rem_q - st_split_chunk;
            st_state_q      <= ST_W_BEAT;
          end
        end

        ST_W_BEAT: begin
          if (!w_hold_valid_q) begin
            if (st_stage_cnt_q < st_beat_take) begin
              // Need more bytes from L1 before launching this AXI W beat
              st_state_q <= ST_RD_L1_REQ;
            end else begin
              w_hold_valid_q <= 1'b1;
              w_hold_data_q  <= st_wdata_next;
              w_hold_strb_q  <= st_wstrb_next;
              w_hold_last_q  <= (st_beats_rem_q == 8'd1);

              // Shift consumed bytes out of staging buffer
              st_stage_q     <= st_stage_q >> ({st_beat_take, 3'b000});
              st_stage_cnt_q <= st_stage_cnt_q - st_beat_take;
              st_beat_off_q  <= 5'd0;
              st_burst_rem_q <= st_burst_rem_q - {9'd0, st_beat_take};
              st_beats_rem_q <= st_beats_rem_q - 8'd1;

              if (st_beats_rem_q == 8'd1) begin
                if (drain_req_i || st_fault_axi_q) begin
                  st_state_q <= ST_WAIT_BRESP;
                end else if (st_row_rem_q != 16'd0) begin
                  st_state_q <= ST_AW_ISSUE;
                end else if ((st_row_q + 16'd1) < st_cmd_q.rows) begin
                  st_row_q   <= st_row_q + 16'd1;
                  st_state_q <= ST_ROW_CHK;
                end else begin
                  st_state_q <= ST_WAIT_BRESP;
                end
              end
            end
          end
        end

        ST_RD_L1_REQ: begin
          if (l1_st_rd_valid_o && l1_st_rd_ready_i) begin
            st_l1_line_q <= st_l1_line_q + 16'd1;
            st_state_q   <= ST_RD_L1_RSP;
          end
        end

        ST_RD_L1_RSP: begin
          if (l1_st_rd_rvalid_i) begin
            for (int b = 0; b < 32; b = b + 1) begin
              if (7'(b) < st_take_l1_c) begin
                st_stage_q[(st_stage_cnt_q + 7'(b))*8 +: 8] <= l1_st_rd_rdata_i[b*8 +: 8];
              end
            end
            st_stage_cnt_q  <= st_stage_cnt_q + st_take_l1_c;
            st_row_l1_rem_q <= st_row_l1_rem_q - {9'd0, st_take_l1_c};
            st_state_q      <= ST_W_BEAT;
          end
        end

        ST_WAIT_BRESP: begin
          if (!aw_hold_valid_q && !w_hold_valid_q && (wr_outst_q == 5'd0)) begin
            st_state_q <= ST_IDLE;
          end
        end

        ST_CP_RD_REQ: begin
          if ({16'd0, st_l1_line_q} >= L1_MAX_LINES || {16'd0, l1_cp_wr_addr_o} >= L1_MAX_LINES) begin
            st_fault_oob_q <= 1'b1;
            st_state_q     <= ST_IDLE;
          end else if (l1_st_rd_valid_o && l1_st_rd_ready_i) begin
            st_state_q <= ST_CP_RD_RSP;
          end
        end

        ST_CP_RD_RSP: begin
          if (l1_st_rd_rvalid_i) begin
            cp_data_q  <= l1_st_rd_rdata_i;
            st_state_q <= ST_CP_WR_REQ;
          end
        end

        ST_CP_WR_REQ: begin
          if (l1_cp_wr_valid_o && l1_cp_wr_ready_i) begin
            if (drain_req_i) begin
              st_state_q <= ST_IDLE;
            end else if ((st_col_q + 16'd1) < st_lines_per_row_q) begin
              st_col_q     <= st_col_q + 16'd1;
              st_l1_line_q <= st_l1_line_q + 16'd1;
              st_state_q   <= ST_CP_RD_REQ;
            end else if (st_cmd_q.mode_2d && ((st_row_q + 16'd1) < st_cmd_q.rows)) begin
              st_row_q     <= st_row_q + 16'd1;
              st_col_q     <= 16'd0;
              st_l1_line_q <= st_cmd_q.l1_src + (st_row_q + 16'd1) * st_cmd_q.src_stride_or_cnt;
              st_state_q   <= ST_CP_RD_REQ;
            end else begin
              st_state_q <= ST_IDLE;
            end
          end
        end

        default: st_state_q <= ST_IDLE;
      endcase
    end
  end

endmodule
