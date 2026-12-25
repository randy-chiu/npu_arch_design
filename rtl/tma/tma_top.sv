// Design-Doc: rtl/docs/2.1b_tma_l1xbar_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.1, §2.3, §3.2, §3.3, §4.2, §4.3, §5.2, §5.3, §7.2, 附录 A
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 2.1b: TMA_LD + TMA_ST + TMA_COPY_L1 + IFETCH AXI4 Master Engine (OPT-I2-01 + OPT-I2-03)
// Full-duplex concurrent Read (IFETCH + 16-Outst 3-stage TMA_LD) and Write (16-beat streaming TMA_ST
// with M1 prefetch FIFO, 2-stage split barrel shifter & multi-outstanding BRESP retirement barrier).
// Strictly aligned with rtl/docs/2.1b_tma_l1xbar_lld.md & rtl/docs/p1_mas_pinlist.md §3.3.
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

  localparam int unsigned BEAT_BYTES       = AXI_DATA_W / 8;         // 32 or 16
  localparam int unsigned LOG2_BEAT_B      = $clog2(BEAT_BYTES);     // 5 or 4
  localparam int unsigned L1_MAX_LINES     = (L1_KB * 1024) / NPU_L1_LINE_BYTES;
  localparam int unsigned WORDS64_PER_BEAT = BEAT_BYTES / 8;         // 4 (256b) or 2 (128b)

  // Parameterized outstanding queue depth (supports KV260=8 and GEN1_4T=16)
  localparam int unsigned OUTST_CAP        = (AXI_OUTSTANDING >= 16) ? 16 : 8;
  localparam int unsigned META_AW          = $clog2(OUTST_CAP);      // 4 or 3
  localparam int unsigned META_DEPTH       = 1 << META_AW;           // 16 or 8
  localparam int unsigned META_W           = 33;                     // {l1_base[15:0], row_end, row_start, chunk[9:0], foff[4:0]}
  localparam int unsigned RFIFO_W          = AXI_DATA_W + 29;        // {rdata, l1_base[15:0], rend, rstart, vbytes[5:0], bstart[4:0]}
  localparam int unsigned PFIFO_W          = 263;                    // {rdata[255:0], vbytes[5:0], rstart}
  localparam int unsigned ST_S1_W          = AXI_DATA_W + 56;        // 312 (256b) or 184 (128b): BEAT_BYTES + 7 bytes

  logic _unused_ok;
  assign _unused_ok = &{1'b0, m_axi_bid, m_axi_rid[AXI_ID_W-2:0], if_split_foff[2:0],
                        ld_split_chunk[15:10], st_split_chunk[15:10],
                        cmd_ld_i.hdr, cmd_ld_i.ld_dtype, cmd_ld_i.pad_val[15:8],
                        ld_cmd_q.hdr, ld_cmd_q.ld_dtype, ld_cmd_q.pad_val[15:8],
                        cmd_st_i.hdr, st_cmd_q.hdr, st_cmd_q.opcode, st_cmd_q.l1_dst,
                        st_ring_end_ptr[4:0]};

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
  // 1. IFETCH Engine (AXI AR ID = 4'b0000, fixed priority > TMA_LD, Outst <= 1)
  // ===========================================================================
  typedef enum logic [1:0] {
    IF_IDLE = 2'd0,
    IF_AR   = 2'd1,
    IF_R    = 2'd2,
    IF_EMIT = 2'd3
  } if_state_e;

  if_state_e             if_state_q;
  logic [AXI_ADDR_W-1:0] if_addr_q;
  logic [15:0]           if_rem_bytes_q;
  logic [15:0]           if_chunk_bytes_q;
  logic [AXI_DATA_W-1:0] if_beat_q;
  logic [2:0]            if_word_idx_q;
  logic [2:0]            if_word_cnt_q;
  logic                  if_beat_last_q;
  logic                  if_err_q;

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

  logic [15:0] if_words_avail, if_words_rem;
  assign if_words_avail = 16'(WORDS64_PER_BEAT) - {13'd0, if_word_idx_q};
  assign if_words_rem   = if_chunk_bytes_q >> 3;

  // ===========================================================================
  // 2. TMA_LD 16-Outstanding 3-Stage Pipelined Engine (OPT-I2-01)
  //    Stage 0: 17-bit OOB Pre-Check + 4KB Splitter + Outst AR Pre-Issuer
  //    R Ingress: Ordered Meta FIFO (16-slot) + 16x256b Decoupling R-FIFO
  //    Stage 1: Coarse 8B Cyclic Barrel Rotate (8:1 mux)
  //    Stage 2: Fine 0-7B Barrel Rotate + Residual Merge + pad_val/wstrb -> M0
  // ===========================================================================
  typedef enum logic [1:0] {
    LD0_IDLE      = 2'd0,
    LD0_ROW_CHK   = 2'd1,
    LD0_ISSUE     = 2'd2,
    LD0_WAIT_DONE = 2'd3
  } ld0_state_e;

  ld0_state_e            ld0_state_q;
  npu_tma_ld_cmd_t       ld_cmd_q;
  logic [15:0]           ld_row_q;
  logic [16:0]           ld_oob_lim_q;
  logic [AXI_ADDR_W-1:0] ld_cur_addr_q;
  logic [AXI_ADDR_W-1:0] ld_next_row_ext_q;
  logic [15:0]           ld_row_l1_base_q;
  logic [16:0]           ld_next_row_l1_q;
  logic [15:0]           ld_row_rem_q;
  logic                  ld_row_first_burst_q;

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

  // Split Read Outstanding Counters: N_rd = N_if + N_ld
  logic                  ar_hold_valid_q;
  logic [AXI_ID_W-1:0]   ar_hold_id_q;
  logic [AXI_ADDR_W-1:0] ar_hold_addr_q;
  logic [7:0]            ar_hold_len_q;
  logic [1:0]            if_outst_q;
  logic [4:0]            ld_outst_q;

  // Ordered Meta FIFO signals (depth = OUTST_CAP: 16 or 8)
  logic                  ld_meta_push, ld_meta_pop;
  logic [META_W-1:0]     ld_meta_din, ld_meta_dout;
  logic [META_AW:0]      ld_meta_cnt_q;
  logic                  ld_meta_full;

  // R Decoupling Data FIFO signals (depth = 16)
  logic                  ld_rfifo_push, ld_rfifo_pop, ld_rfifo_flush;
  logic [RFIFO_W-1:0]    ld_rfifo_din, ld_rfifo_dout;
  logic [4:0]            ld_rfifo_cnt_q;
  logic                  ld_rfifo_full, ld_rfifo_empty;

  // Shared AR Arbiter (IFETCH > TMA_LD, registered holding register)
  logic ar_if_req, ar_ld_req, ar_can_load, ar_if_grant, ar_ld_grant;
  assign ar_if_req   = (if_state_q == IF_AR) && !drain_req_i && (if_outst_q == 2'd0);
  assign ar_ld_req   = (ld0_state_q == LD0_ISSUE) && !drain_req_i && !ld_err_drain_q && !ld_meta_full;
  assign ar_can_load = (!ar_hold_valid_q || m_axi_arready) && !drain_req_i;
  assign ar_if_grant = ar_can_load && ar_if_req;
  assign ar_ld_grant = ar_can_load && !ar_if_req && ar_ld_req;

  assign m_axi_arvalid = ar_hold_valid_q;
  assign m_axi_arid    = ar_hold_id_q;
  assign m_axi_araddr  = ar_hold_addr_q;
  assign m_axi_arlen   = ar_hold_len_q;

  // Shared R Static Demux by RID[3]
  logic r_is_if, r_is_ld;
  assign r_is_if = (m_axi_rid[AXI_ID_W-1] == 1'b0);
  assign r_is_ld = (m_axi_rid[AXI_ID_W-1] == 1'b1);

  logic ld_discard_mode, if_r_accept, ld_r_accept;
  assign ld_discard_mode = ld_err_drain_q || drain_req_i;
  assign if_r_accept     = (if_state_q == IF_R);
  assign ld_r_accept     = ld_discard_mode || (!ld_rfifo_full && (ld_meta_cnt_q != '0));
  assign m_axi_rready    = (r_is_if && if_r_accept) || (r_is_ld && ld_r_accept);

  // Meta FIFO pack/unpack
  logic ld_burst_is_row_end;
  assign ld_burst_is_row_end = (ld_split_chunk == ld_row_rem_q);
  assign ld_meta_push = ar_ld_grant;
  assign ld_meta_din  = {ld_row_l1_base_q[15:0], ld_burst_is_row_end, ld_row_first_burst_q,
                         ld_split_chunk[9:0], ld_split_foff};
  assign ld_meta_pop  = m_axi_rvalid && m_axi_rready && r_is_ld && m_axi_rlast && (ld_meta_cnt_q != '0);
  assign ld_meta_full = (ld_meta_cnt_q == (META_AW+1)'(OUTST_CAP));

  generate
    if (1) begin : gen_ld_meta
      logic [META_W-1:0] fifo_mem [0:META_DEPTH-1];
      logic [META_AW-1:0] wptr_q, rptr_q;

      always_ff @(posedge clk_core) begin
        if (ld_meta_push) begin
          fifo_mem[wptr_q] <= ld_meta_din;
        end
      end

      always_ff @(posedge clk_core or negedge rst_core_n) begin
        if (!rst_core_n) begin
          wptr_q        <= '0;
          rptr_q        <= '0;
          ld_meta_cnt_q <= '0;
        end else if (soft_rst_i) begin
          wptr_q        <= '0;
          rptr_q        <= '0;
          ld_meta_cnt_q <= '0;
        end else begin
          if (ld_meta_push) wptr_q <= wptr_q + META_AW'(1);
          if (ld_meta_pop)  rptr_q <= rptr_q + META_AW'(1);
          ld_meta_cnt_q <= ld_meta_cnt_q + (META_AW+1)'(ld_meta_push) - (META_AW+1)'(ld_meta_pop);
        end
      end

      assign ld_meta_dout = fifo_mem[rptr_q];
    end
  endgenerate

  // Unpack Meta FIFO Head for R Ingress Beat Extraction
  logic [4:0]  meta_h_foff;
  logic [9:0]  meta_h_chunk;
  logic        meta_h_rstart;
  logic        meta_h_rend;
  logic [15:0] meta_h_l1_base;
  assign {meta_h_l1_base, meta_h_rend, meta_h_rstart, meta_h_chunk, meta_h_foff} = ld_meta_dout;

  logic        ld_r_in_burst_q;
  logic [9:0]  ld_r_burst_rem_q;
  logic        ld_r_hs, ld_r_err_hit;
  logic [4:0]  ld_r_bstart;
  logic [5:0]  ld_r_bavail, ld_r_vbytes;
  logic [9:0]  ld_r_rem_cur;
  logic        ld_r_is_rstart, ld_r_is_rend;
  logic [META_AW:0] ld_meta_cnt_after;

  assign ld_r_hs         = m_axi_rvalid && m_axi_rready && r_is_ld;
  assign ld_r_err_hit    = ld_r_hs && (m_axi_rresp != 2'b00);
  assign ld_r_bstart     = ld_r_in_burst_q ? 5'd0 : meta_h_foff;
  assign ld_r_bavail     = 6'(BEAT_BYTES) - {1'b0, ld_r_bstart};
  assign ld_r_rem_cur    = ld_r_in_burst_q ? ld_r_burst_rem_q : meta_h_chunk;
  assign ld_r_vbytes     = ({4'd0, ld_r_bavail} < ld_r_rem_cur) ? ld_r_bavail : ld_r_rem_cur[5:0];
  assign ld_r_is_rstart  = !ld_r_in_burst_q && meta_h_rstart;
  assign ld_r_is_rend    = m_axi_rlast && meta_h_rend;
  assign ld_meta_cnt_after = ld_meta_cnt_q + (META_AW+1)'(ld_meta_push) - (META_AW+1)'(ld_meta_pop);

  assign ld_rfifo_flush = soft_rst_i || ld_discard_mode || ld_r_err_hit;
  assign ld_rfifo_push  = ld_r_hs && !ld_discard_mode && (m_axi_rresp == 2'b00) && (ld_meta_cnt_q != '0);
  assign ld_rfifo_din   = {m_axi_rdata, meta_h_l1_base, ld_r_is_rend, ld_r_is_rstart, ld_r_vbytes, ld_r_bstart};
  assign ld_rfifo_full  = (ld_rfifo_cnt_q == 5'd16);
  assign ld_rfifo_empty = (ld_rfifo_cnt_q == 5'd0);

  generate
    if (1) begin : gen_ld_rfifo
      logic [RFIFO_W-1:0] fifo_mem [0:15];
      logic [3:0] wptr_q, rptr_q;

      always_ff @(posedge clk_core) begin
        if (ld_rfifo_push) begin
          fifo_mem[wptr_q] <= ld_rfifo_din;
        end
      end

      always_ff @(posedge clk_core or negedge rst_core_n) begin
        if (!rst_core_n) begin
          wptr_q         <= 4'd0;
          rptr_q         <= 4'd0;
          ld_rfifo_cnt_q <= 5'd0;
        end else if (ld_rfifo_flush) begin
          wptr_q         <= 4'd0;
          rptr_q         <= 4'd0;
          ld_rfifo_cnt_q <= 5'd0;
        end else begin
          if (ld_rfifo_push) wptr_q <= wptr_q + 4'd1;
          if (ld_rfifo_pop)  rptr_q <= rptr_q + 4'd1;
          ld_rfifo_cnt_q <= ld_rfifo_cnt_q + {4'd0, ld_rfifo_push} - {4'd0, ld_rfifo_pop};
        end
      end

      assign ld_rfifo_dout = fifo_mem[rptr_q];
    end
  endgenerate

  // ---------------------------------------------------------------------------
  // TMA_LD Stage 1: Unpack R-FIFO + Coarse 8B Cyclic Left-Rotate (8:1 Mux)
  // ---------------------------------------------------------------------------
  logic [AXI_DATA_W-1:0] rf_rdata;
  logic [15:0]           rf_l1_base;
  logic                  rf_rend, rf_rstart;
  logic [5:0]            rf_vbytes;
  logic [4:0]            rf_bstart;
  assign {rf_rdata, rf_l1_base, rf_rend, rf_rstart, rf_vbytes, rf_bstart} = ld_rfifo_dout;

  logic [4:0]   ld_s1_res_cnt_q;
  logic         ld_s1_valid_q;
  logic [511:0] ld_s1_data_q;
  logic [2:0]   ld_s1_fine_sh_q;
  logic [5:0]   ld_s1_sum_b_q;
  logic         ld_s1_rstart_q;
  logic         ld_s1_rend_q;
  logic [15:0]  ld_s1_l1_base_q;

  // Stage 2 state declarations (needed for backpressure)
  logic [255:0] ld_res_q;
  logic         ld_res_tail_q;
  logic [4:0]   ld_res_tail_cnt_q;
  logic [15:0]  ld_s2_l1_addr_q;

  logic         ld_s2_out_valid_q;
  logic [15:0]  ld_s2_out_addr_q;
  logic [255:0] ld_s2_out_data_q;
  logic [31:0]  ld_s2_out_strb_q;

  logic ld_s2_out_can_push, ld_s2_consume_s1, ld_s1_ready;
  assign ld_s2_out_can_push = !ld_s2_out_valid_q || l1_ld_wr_ready_i;
  assign ld_s2_consume_s1   = ld_s1_valid_q && !ld_res_tail_q && ld_s2_out_can_push;
  assign ld_s1_ready        = !ld_s1_valid_q || ld_s2_consume_s1;
  assign ld_rfifo_pop       = !ld_rfifo_empty && ld_s1_ready && !ld_rfifo_flush;

  logic [4:0]   ld_s1_cur_res;
  logic [5:0]   ld_s1_sum_b;
  logic [5:0]   ld_s1_sh;
  logic [255:0] ld_s1_d_ext;
  logic [511:0] ld_s1_x0;
  logic [511:0] ld_s1_coarse;
  logic [5:0]   ld_s1_end_b;

  always_comb begin
    ld_s1_cur_res = rf_rstart ? 5'd0 : ld_s1_res_cnt_q;
    ld_s1_sum_b   = {1'b0, ld_s1_cur_res} + rf_vbytes;
    ld_s1_sh      = {1'b0, ld_s1_cur_res} - {1'b0, rf_bstart};
    ld_s1_end_b   = {1'b0, rf_bstart} + rf_vbytes;

    ld_s1_d_ext = 256'd0;
    for (int b = 0; b < BEAT_BYTES; b = b + 1) begin
      if ((6'(b) >= {1'b0, rf_bstart}) && (6'(b) < ld_s1_end_b)) begin
        ld_s1_d_ext[b*8 +: 8] = rf_rdata[b*8 +: 8];
      end
    end
    ld_s1_x0 = {256'd0, ld_s1_d_ext};

    case (ld_s1_sh[5:3])
      3'd0: ld_s1_coarse = ld_s1_x0;
      3'd1: ld_s1_coarse = {ld_s1_x0[447:0], ld_s1_x0[511:448]};
      3'd2: ld_s1_coarse = {ld_s1_x0[383:0], ld_s1_x0[511:384]};
      3'd3: ld_s1_coarse = {ld_s1_x0[319:0], ld_s1_x0[511:320]};
      3'd4: ld_s1_coarse = {ld_s1_x0[255:0], ld_s1_x0[511:256]};
      3'd5: ld_s1_coarse = {ld_s1_x0[191:0], ld_s1_x0[511:192]};
      3'd6: ld_s1_coarse = {ld_s1_x0[127:0], ld_s1_x0[511:128]};
      3'd7: ld_s1_coarse = {ld_s1_x0[63:0],  ld_s1_x0[511:64]};
    endcase
  end

  // ---------------------------------------------------------------------------
  // TMA_LD Stage 2: Fine 0-7B Cyclic Left-Rotate + Residual Merge + Pad/WSTRB
  // ---------------------------------------------------------------------------
  logic [511:0] ld_s2_fine;
  logic [255:0] ld_s2_res_cur;
  logic [511:0] ld_s2_comb;
  logic [255:0] ld_s2_tail_src;
  logic [4:0]   ld_s2_tail_cnt;
  logic [255:0] ld_s2_tail_data;
  logic [31:0]  ld_s2_tail_strb;
  logic [15:0]  ld_s2_cur_addr;

  always_comb begin
    case (ld_s1_fine_sh_q)
      3'd0: ld_s2_fine = ld_s1_data_q;
      3'd1: ld_s2_fine = {ld_s1_data_q[503:0], ld_s1_data_q[511:504]};
      3'd2: ld_s2_fine = {ld_s1_data_q[495:0], ld_s1_data_q[511:496]};
      3'd3: ld_s2_fine = {ld_s1_data_q[487:0], ld_s1_data_q[511:488]};
      3'd4: ld_s2_fine = {ld_s1_data_q[479:0], ld_s1_data_q[511:480]};
      3'd5: ld_s2_fine = {ld_s1_data_q[471:0], ld_s1_data_q[511:472]};
      3'd6: ld_s2_fine = {ld_s1_data_q[463:0], ld_s1_data_q[511:464]};
      3'd7: ld_s2_fine = {ld_s1_data_q[455:0], ld_s1_data_q[511:456]};
    endcase

    ld_s2_res_cur      = ld_s1_rstart_q ? 256'd0 : ld_res_q;
    ld_s2_comb[255:0]  = ld_s2_res_cur | ld_s2_fine[255:0];
    ld_s2_comb[511:256]= ld_s2_fine[511:256];
    ld_s2_cur_addr     = ld_s1_rstart_q ? ld_s1_l1_base_q : ld_s2_l1_addr_q;

    // Shared tail formatter for both ld_res_tail_q flush and (sum_b < 32 && rend)
    ld_s2_tail_src  = ld_res_tail_q ? ld_res_q : ld_s2_comb[255:0];
    ld_s2_tail_cnt  = ld_res_tail_q ? ld_res_tail_cnt_q : ld_s1_sum_b_q[4:0];
    ld_s2_tail_data = ld_s2_tail_src;
    ld_s2_tail_strb = 32'hFFFF_FFFF;
    for (int b = 0; b < 32; b = b + 1) begin
      if (5'(b) >= ld_s2_tail_cnt) begin
        if (ld_cmd_q.zero_pad) begin
          ld_s2_tail_data[b*8 +: 8] = ld_cmd_q.pad_val[7:0];
          ld_s2_tail_strb[b]        = 1'b1;
        end else begin
          ld_s2_tail_strb[b]        = 1'b0;
        end
      end
    end
  end

  // Registered M0 L1 Write Output (zero combinational gate on drain suppresses dirty writes)
  assign l1_ld_wr_valid_o = ld_s2_out_valid_q && !ld_discard_mode;
  assign l1_ld_wr_addr_o  = ld_s2_out_addr_q;
  assign l1_ld_wr_data_o  = ld_s2_out_data_q;
  assign l1_ld_wr_strb_o  = ld_s2_out_strb_q;

  logic ld_pipe_active;
  assign ld_pipe_active = (ld0_state_q != LD0_IDLE) || (ld_meta_cnt_q != '0) ||
                          !ld_rfifo_empty || ld_s1_valid_q || ld_res_tail_q ||
                          ld_s2_out_valid_q || ld_err_drain_q;
  assign cmd_ld_ready_o = !ld_pipe_active && !drain_req_i;
  assign pipe_busy_ld_o = ld_pipe_active;
  assign pipe_idle_ld_o = !ld_pipe_active;

  // ===========================================================================
  // 3. TMA_ST Streaming Writeback (OPT-I2-03) & TMA_COPY_L1 (Pipe 1)
  //    Unit A: M1 Proactive L1 Prefetcher + 8x256b (256B) Prefetch FIFO
  //    Unit B: 64B (2x32B) Ring Window + Coarse 8B Right-Rotate (Stage 1)
  //    Unit C: Fine 0-7B Right-Shift + Exact WSTRB (Stage 2) + 2-Slot W FIFO
  //            + Coupled AW/W Launch + Multi-Outstanding BRESP Retirement Barrier
  // ===========================================================================
  typedef enum logic [2:0] {
    STM_IDLE      = 3'd0,
    STM_ST_CHK    = 3'd1,
    STM_ST_RUN    = 3'd2,
    STM_CP_RD_REQ = 3'd3,
    STM_CP_RD_RSP = 3'd4,
    STM_CP_WR_REQ = 3'd5
  } st_mode_e;

  st_mode_e              st_mode_q;
  npu_tma_st_cmd_t       st_cmd_q;
  logic [15:0]           st_row_lines_q;
  logic [16:0]           st_oob_lim_q;
  logic                  st_err_latched_q;
  logic                  st_fault_oob_q;
  logic                  st_fault_axi_q;

  // Unit A: M1 Proactive Prefetcher & 8x256b Prefetch FIFO
  logic                  st_pf_active_q;
  logic [15:0]           st_pf_row_q;
  logic [15:0]           st_pf_col_q;
  logic [16:0]           st_pf_next_row_l1_q;
  logic [15:0]           st_pf_l1_addr_q;
  logic [15:0]           st_pf_row_rem_b_q;

  logic                  m1_rd_inflight_q;
  logic [5:0]            m1_rd_vbytes_q;
  logic                  m1_rd_rstart_q;

  logic                  st_pfifo_push, st_pfifo_pop, st_pfifo_flush;
  logic [PFIFO_W-1:0]    st_pfifo_din, st_pfifo_dout;
  logic [3:0]            st_pfifo_cnt_q;
  logic                  st_pfifo_empty, st_pfifo_can_req;

  // TMA_COPY_L1 running registers (zero multipliers, 17-bit OOB)
  logic [15:0]           cp_row_q;
  logic [15:0]           cp_col_q;
  logic [15:0]           cp_lines_per_row_q;
  logic [16:0]           cp_src_row_base_q;
  logic [16:0]           cp_dst_row_base_q;
  logic [16:0]           cp_src_addr_q;
  logic [16:0]           cp_dst_addr_q;
  logic [255:0]          cp_data_q;
  logic                  cp_oob_c;

  assign cp_oob_c = (cp_src_addr_q >= 17'(L1_MAX_LINES)) || (cp_dst_addr_q >= 17'(L1_MAX_LINES));

  assign st_pfifo_can_req = (st_pfifo_cnt_q + {3'd0, m1_rd_inflight_q}) < 4'd8;
  assign st_pfifo_empty   = (st_pfifo_cnt_q == 4'd0);
  assign st_pfifo_flush   = soft_rst_i || (st_mode_q == STM_IDLE);
  assign st_pfifo_push    = (st_mode_q == STM_ST_RUN) && m1_rd_inflight_q && l1_st_rd_rvalid_i &&
                            !drain_req_i && !st_err_latched_q;
  assign st_pfifo_din     = {l1_st_rd_rdata_i, m1_rd_vbytes_q, m1_rd_rstart_q};

  logic st_m1_req_valid;
  assign st_m1_req_valid  = (st_mode_q == STM_ST_RUN) && st_pf_active_q && st_pfifo_can_req &&
                            !drain_req_i && !st_err_latched_q;
  assign l1_st_rd_valid_o = st_m1_req_valid ||
                            ((st_mode_q == STM_CP_RD_REQ) && !cp_oob_c && !drain_req_i);
  assign l1_st_rd_addr_o  = (st_mode_q == STM_CP_RD_REQ) ? cp_src_addr_q[15:0] : st_pf_l1_addr_q;

  generate
    if (1) begin : gen_st_pfifo
      logic [PFIFO_W-1:0] fifo_mem [0:7];
      logic [2:0] wptr_q, rptr_q;

      always_ff @(posedge clk_core) begin
        if (st_pfifo_push) begin
          fifo_mem[wptr_q] <= st_pfifo_din;
        end
      end

      always_ff @(posedge clk_core or negedge rst_core_n) begin
        if (!rst_core_n) begin
          wptr_q         <= 3'd0;
          rptr_q         <= 3'd0;
          st_pfifo_cnt_q <= 4'd0;
        end else if (st_pfifo_flush) begin
          wptr_q         <= 3'd0;
          rptr_q         <= 3'd0;
          st_pfifo_cnt_q <= 4'd0;
        end else begin
          if (st_pfifo_push) wptr_q <= wptr_q + 3'd1;
          if (st_pfifo_pop)  rptr_q <= rptr_q + 3'd1;
          st_pfifo_cnt_q <= st_pfifo_cnt_q + {3'd0, st_pfifo_push} - {3'd0, st_pfifo_pop};
        end
      end

      assign st_pfifo_dout = fifo_mem[rptr_q];
    end
  endgenerate

  logic [255:0] pf_dout_data;
  logic [5:0]   pf_dout_vbytes;
  logic         pf_dout_rstart;
  assign {pf_dout_data, pf_dout_vbytes, pf_dout_rstart} = st_pfifo_dout;

  // Unit B: 64B (2x32B) Ring Window & Burst TX Controller
  logic [511:0]          st_ring_q;
  logic [6:0]            st_ring_occ_q;    // 0..64 valid bytes of current row
  logic [5:0]            st_ring_rd_ptr_q; // 0..63 byte read offset
  logic                  st_ring_wr_half_q;// 0: [255:0], 1: [511:256]

  logic                  st_tx_active_q;
  logic                  st_tx_in_burst_q;
  logic [15:0]           st_tx_row_q;
  logic [AXI_ADDR_W-1:0] st_tx_cur_addr_q;
  logic [AXI_ADDR_W-1:0] st_tx_next_row_ext_q;
  logic [15:0]           st_tx_row_rem_q;
  logic [7:0]            st_tx_beats_rem_q;
  logic [15:0]           st_tx_burst_rem_q;

  logic [AXI_ADDR_W-1:0] st_split_addr;
  logic [7:0]            st_split_len;
  logic [15:0]           st_split_chunk;
  logic [4:0]            st_split_foff;

  axi4_4kb_splitter #(
      .AXI_DATA_W (AXI_DATA_W),
      .AXI_ADDR_W (AXI_ADDR_W),
      .MAX_BEATS  (16)
  ) u_st_splitter (
      .cur_addr_i       (st_tx_cur_addr_q),
      .rem_bytes_i      (st_tx_row_rem_q),
      .aligned_addr_o   (st_split_addr),
      .axlen_o          (st_split_len),
      .chunk_bytes_o    (st_split_chunk),
      .first_beat_off_o (st_split_foff)
  );

  // AW Holding Register & Multi-Outstanding Write Counter
  logic                  aw_hold_valid_q;
  logic [AXI_ADDR_W-1:0] aw_hold_addr_q;
  logic [7:0]            aw_hold_len_q;
  logic [4:0]            wr_outst_q;

  // Stage 1 -> Stage 2 Pipeline Register (Coarse 8B Right-Rotated Slice)
  logic                 st_s1_valid_q;
  logic [ST_S1_W-1:0]   st_s1_data_q;
  logic [2:0]           st_s1_fine_rsh_q;
  logic [4:0]           st_s1_beat_off_q;
  logic [5:0]           st_s1_beat_take_q;
  logic                 st_s1_wlast_q;
  logic                 st_s1_dummy_q;

  // 2-Entry Ping-Pong W Output FIFO (100% 1 beat/cyc, registered AXI W stability)
  localparam int unsigned W_SLOT_W = AXI_DATA_W + BEAT_BYTES + 1;
  logic [W_SLOT_W-1:0] w_slot0_q, w_slot1_q;
  logic                w_rptr_q, w_wptr_q;
  logic [1:0]          w_cnt_q;
  logic                w_out_empty, w_out_can_push, w_out_push, w_out_pop;
  logic [W_SLOT_W-1:0] w_out_head, w_out_din;

  assign w_out_empty    = (w_cnt_q == 2'd0);
  assign w_out_can_push = (w_cnt_q < 2'd2);
  assign w_out_head     = w_rptr_q ? w_slot1_q : w_slot0_q;
  assign m_axi_wvalid   = !w_out_empty;
  assign {m_axi_wdata, m_axi_wstrb, m_axi_wlast} = w_out_head;
  assign w_out_pop      = m_axi_wvalid && m_axi_wready;

  assign m_axi_awid     = 4'd0;
  assign m_axi_awvalid  = aw_hold_valid_q;
  assign m_axi_awaddr   = aw_hold_addr_q;
  assign m_axi_awlen    = aw_hold_len_q;
  assign m_axi_bready   = 1'b1;

  // Stage 1 -> Stage 2 Handshake & Fine 0-7B Shifter + WSTRB
  logic st_s1_can_accept;
  assign st_s1_can_accept = !st_s1_valid_q || w_out_can_push;
  assign w_out_push       = st_s1_valid_q && w_out_can_push;

  logic [AXI_DATA_W-1:0] st_s2_raw;
  logic [AXI_DATA_W-1:0] st_s2_wdata;
  logic [BEAT_BYTES-1:0] st_s2_wstrb;
  logic [5:0]            st_s2_end_b;
  logic                  st_s2_suppress;

  always_comb begin
    case (st_s1_fine_rsh_q)
      3'd0: st_s2_raw = st_s1_data_q[0  +: AXI_DATA_W];
      3'd1: st_s2_raw = st_s1_data_q[8  +: AXI_DATA_W];
      3'd2: st_s2_raw = st_s1_data_q[16 +: AXI_DATA_W];
      3'd3: st_s2_raw = st_s1_data_q[24 +: AXI_DATA_W];
      3'd4: st_s2_raw = st_s1_data_q[32 +: AXI_DATA_W];
      3'd5: st_s2_raw = st_s1_data_q[40 +: AXI_DATA_W];
      3'd6: st_s2_raw = st_s1_data_q[48 +: AXI_DATA_W];
      3'd7: st_s2_raw = st_s1_data_q[56 +: AXI_DATA_W];
    endcase

    st_s2_end_b    = {1'b0, st_s1_beat_off_q} + st_s1_beat_take_q;
    st_s2_suppress = st_s1_dummy_q || drain_req_i || st_err_latched_q;
    st_s2_wdata    = '0;
    st_s2_wstrb    = '0;
    for (int b = 0; b < BEAT_BYTES; b = b + 1) begin
      if (!st_s2_suppress && (6'(b) >= {1'b0, st_s1_beat_off_q}) && (6'(b) < st_s2_end_b)) begin
        st_s2_wstrb[b]        = 1'b1;
        st_s2_wdata[b*8 +: 8] = st_s2_raw[b*8 +: 8];
      end
    end
  end
  assign w_out_din = {st_s2_wdata, st_s2_wstrb, st_s1_wlast_q};

  // TX Beat Calculation & Coarse 8B Cyclic Right-Rotate (Stage 1 Input)
  logic        st_tx_abort;
  logic [5:0]  st_tx_b0_cap, st_tx_b0_take, st_tx_bn_take;
  logic [4:0]  st_tx_beat_off;
  logic [5:0]  st_tx_beat_take;
  logic        st_aw_slot_free;
  logic [4:0]  st_wr_outst_after;
  logic        st_tx_can_launch_b0, st_tx_can_launch_bn, st_tx_fire, st_tx_fire_dummy;
  logic        st_tx_is_wlast, st_tx_row_fin;
  logic [5:0]  st_tx_rsh;
  logic [ST_S1_W-1:0] st_s1_coarse_slice;

  // Note: BEAT_BYTES divides 4096, so min(BEAT_BYTES - f_off, chunk) == min(BEAT_BYTES - f_off, row_rem)
  // This decouples beat0 take & ring refill completely from axi4_4kb_splitter!
  assign st_tx_abort       = drain_req_i || st_err_latched_q;
  assign st_tx_b0_cap      = 6'(BEAT_BYTES) - {1'b0, st_split_foff};
  assign st_tx_b0_take     = ({10'd0, st_tx_b0_cap} < st_tx_row_rem_q) ? st_tx_b0_cap : st_tx_row_rem_q[5:0];
  assign st_tx_bn_take     = (st_tx_burst_rem_q < 16'(BEAT_BYTES)) ? st_tx_burst_rem_q[5:0] : 6'(BEAT_BYTES);

  assign st_aw_slot_free   = !aw_hold_valid_q || m_axi_awready;
  assign st_wr_outst_after = wr_outst_q + {4'd0, (aw_hold_valid_q && m_axi_awready)}
                                        - {4'd0, (m_axi_bvalid && m_axi_bready)};

  assign st_tx_can_launch_b0 = (st_mode_q == STM_ST_RUN) && st_tx_active_q && !st_tx_in_burst_q &&
                               !st_tx_abort && st_aw_slot_free &&
                               (st_wr_outst_after < 5'(OUTST_CAP)) &&
                               st_s1_can_accept && (st_ring_occ_q >= {1'b0, st_tx_b0_take});

  assign st_tx_can_launch_bn = (st_mode_q == STM_ST_RUN) && st_tx_active_q && st_tx_in_burst_q &&
                               st_s1_can_accept &&
                               (st_tx_abort || (st_ring_occ_q >= {1'b0, st_tx_bn_take}));

  assign st_tx_fire        = st_tx_can_launch_b0 || st_tx_can_launch_bn;
  assign st_tx_fire_dummy  = st_tx_can_launch_bn && st_tx_abort;
  assign st_tx_beat_off    = st_tx_in_burst_q ? 5'd0 : st_split_foff;
  assign st_tx_beat_take   = st_tx_in_burst_q ? st_tx_bn_take : st_tx_b0_take;
  assign st_tx_is_wlast    = st_tx_in_burst_q ? (st_tx_beats_rem_q == 8'd1)
                                              : (st_split_chunk <= {10'd0, st_tx_b0_cap});
  assign st_tx_row_fin     = st_tx_fire && !st_tx_fire_dummy &&
                             (st_tx_in_burst_q ? ((st_tx_beats_rem_q == 8'd1) && (st_tx_row_rem_q == 16'd0))
                                               : (st_tx_row_rem_q <= {10'd0, st_tx_b0_cap}));

  assign st_tx_rsh = st_ring_rd_ptr_q - {1'b0, st_tx_beat_off};

  logic [448+ST_S1_W-1:0] st_ring_dup;
  assign st_ring_dup = {st_ring_q[ST_S1_W-64-1:0], st_ring_q};

  always_comb begin
    case (st_tx_rsh[5:3])
      3'd0: st_s1_coarse_slice = st_ring_dup[0   +: ST_S1_W];
      3'd1: st_s1_coarse_slice = st_ring_dup[64  +: ST_S1_W];
      3'd2: st_s1_coarse_slice = st_ring_dup[128 +: ST_S1_W];
      3'd3: st_s1_coarse_slice = st_ring_dup[192 +: ST_S1_W];
      3'd4: st_s1_coarse_slice = st_ring_dup[256 +: ST_S1_W];
      3'd5: st_s1_coarse_slice = st_ring_dup[320 +: ST_S1_W];
      3'd6: st_s1_coarse_slice = st_ring_dup[384 +: ST_S1_W];
      3'd7: st_s1_coarse_slice = st_ring_dup[448 +: ST_S1_W];
    endcase
  end

  // Ring Window Occupancy & Zero-Shifter Slot Refill Decision from st_pfifo
  logic        st_ring_consume;
  logic [6:0]  st_ring_occ_after;
  logic [5:0]  st_ring_rd_after;
  logic [5:0]  st_ring_end_ptr;
  logic        st_ring_half_free;

  assign st_ring_consume   = st_tx_fire && !st_tx_fire_dummy;
  assign st_ring_occ_after = st_ring_consume ? (st_ring_occ_q - {1'b0, st_tx_beat_take}) : st_ring_occ_q;
  assign st_ring_rd_after  = st_tx_row_fin ? 6'd0
                                           : (st_ring_consume ? (st_ring_rd_ptr_q + st_tx_beat_take) : st_ring_rd_ptr_q);
  assign st_ring_end_ptr   = st_ring_rd_after + st_ring_occ_after[5:0] - 6'd1;
  assign st_ring_half_free = (st_ring_occ_after == 7'd0) ||
                             ((st_ring_occ_after <= 7'd32) &&
                              (st_ring_rd_after[5] != st_ring_wr_half_q) &&
                              (st_ring_end_ptr[5]  != st_ring_wr_half_q));

  assign st_pfifo_pop = (st_mode_q == STM_ST_RUN) && !st_pfifo_empty && !st_tx_abort &&
                        (pf_dout_rstart ? (st_ring_occ_after == 7'd0) : st_ring_half_free);

  // TMA_COPY_L1 2D tail wstrb mask
  logic [31:0] cp_wstrb_comb;
  logic [4:0]  cp_tail_bytes;
  assign cp_tail_bytes = st_cmd_q.row_bytes[4:0];
  always_comb begin
    cp_wstrb_comb = 32'hFFFF_FFFF;
    if (st_cmd_q.mode_2d && (cp_col_q == (cp_lines_per_row_q - 16'd1)) && (cp_tail_bytes != 5'd0)) begin
      cp_wstrb_comb = (32'h1 << cp_tail_bytes) - 32'h1;
    end
  end

  assign l1_cp_wr_valid_o = (st_mode_q == STM_CP_WR_REQ) && !drain_req_i;
  assign l1_cp_wr_addr_o  = cp_dst_addr_q[15:0];
  assign l1_cp_wr_data_o  = cp_data_q;
  assign l1_cp_wr_strb_o  = cp_wstrb_comb;

  // Pipe 1 Status & Global In-Flight / Fault Aggregation
  logic st_pipe_active;
  assign st_pipe_active = (st_mode_q != STM_IDLE) || st_pf_active_q || m1_rd_inflight_q ||
                          st_tx_active_q || st_tx_in_burst_q || st_s1_valid_q ||
                          !w_out_empty || aw_hold_valid_q || (wr_outst_q != 5'd0);

  assign cmd_st_ready_o = !st_pipe_active && !drain_req_i;
  assign pipe_busy_st_o = st_pipe_active;
  assign pipe_idle_st_o = !st_pipe_active;

  assign axi_inflight_any_o = (if_outst_q != 2'd0) || (ld_outst_q != 5'd0) || (wr_outst_q != 5'd0) ||
                              ar_hold_valid_q || aw_hold_valid_q || !w_out_empty;

  assign fault_valid_o    = ld_fault_oob_q || ld_fault_axi_q || st_fault_oob_q || st_fault_axi_q;
  assign fault_irq_mask_o = ({7{ld_fault_oob_q || st_fault_oob_q}} & (7'd1 << IRQ_BIT_L1_OOB)) |
                            ({7{ld_fault_axi_q || st_fault_axi_q}} & (7'd1 << IRQ_BIT_AXI_BUS_ERR));

  // Helper combinational values for OOB checks (zero multipliers)
  logic [15:0] ld_init_lines_c, st_init_lines_c;
  logic [16:0] ld_oob_lim_c, st_oob_lim_c;
  logic        ld_row0_oob_c, st_row0_oob_c;

  assign ld_init_lines_c = 16'(({1'b0, ld_cmd_q.row_bytes} + 17'd31) >> 5);
  assign ld_oob_lim_c    = 17'(L1_MAX_LINES) - {1'b0, ld_init_lines_c};
  assign ld_row0_oob_c   = ({1'b0, ld_init_lines_c} > 17'(L1_MAX_LINES)) ||
                           ({1'b0, ld_cmd_q.l1_dst} > ld_oob_lim_c);

  assign st_init_lines_c = 16'(({1'b0, st_cmd_q.row_bytes} + 17'd31) >> 5);
  assign st_oob_lim_c    = 17'(L1_MAX_LINES) - {1'b0, st_init_lines_c};
  assign st_row0_oob_c   = ({1'b0, st_init_lines_c} > 17'(L1_MAX_LINES)) ||
                           ({1'b0, st_cmd_q.l1_src} > st_oob_lim_c);

  logic [5:0] st_pf_take_b_c;
  assign st_pf_take_b_c = (st_pf_row_rem_b_q < 16'd32) ? st_pf_row_rem_b_q[5:0] : 6'd32;

  // ===========================================================================
  // 4. Main Sequential Logic (Control FSMs + Pipeline Registers)
  // ===========================================================================
  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      // IFETCH
      if_state_q           <= IF_IDLE;
      if_addr_q            <= '0;
      if_rem_bytes_q       <= 16'd0;
      if_chunk_bytes_q     <= 16'd0;
      if_beat_q            <= '0;
      if_word_idx_q        <= 3'd0;
      if_word_cnt_q        <= 3'd0;
      if_beat_last_q       <= 1'b0;
      if_err_q             <= 1'b0;

      // AR & Split Read Outstanding
      ar_hold_valid_q      <= 1'b0;
      ar_hold_id_q         <= '0;
      ar_hold_addr_q       <= '0;
      ar_hold_len_q        <= 8'd0;
      if_outst_q           <= 2'd0;
      ld_outst_q           <= 5'd0;

      // TMA_LD
      ld0_state_q          <= LD0_IDLE;
      ld_cmd_q             <= '0;
      ld_row_q             <= 16'd0;
      ld_oob_lim_q         <= 17'd0;
      ld_cur_addr_q        <= '0;
      ld_next_row_ext_q    <= '0;
      ld_row_l1_base_q     <= 16'd0;
      ld_next_row_l1_q     <= 17'd0;
      ld_row_rem_q         <= 16'd0;
      ld_row_first_burst_q <= 1'b0;
      ld_err_drain_q       <= 1'b0;
      ld_fault_oob_q       <= 1'b0;
      ld_fault_axi_q       <= 1'b0;
      ld_r_in_burst_q      <= 1'b0;
      ld_r_burst_rem_q     <= 10'd0;

      ld_s1_res_cnt_q      <= 5'd0;
      ld_s1_valid_q        <= 1'b0;
      ld_s1_data_q         <= 512'd0;
      ld_s1_fine_sh_q      <= 3'd0;
      ld_s1_sum_b_q        <= 6'd0;
      ld_s1_rstart_q       <= 1'b0;
      ld_s1_rend_q         <= 1'b0;
      ld_s1_l1_base_q      <= 16'd0;

      ld_res_q             <= 256'd0;
      ld_res_tail_q        <= 1'b0;
      ld_res_tail_cnt_q    <= 5'd0;
      ld_s2_l1_addr_q      <= 16'd0;
      ld_s2_out_valid_q    <= 1'b0;
      ld_s2_out_addr_q     <= 16'd0;
      ld_s2_out_data_q     <= 256'd0;
      ld_s2_out_strb_q     <= 32'd0;

      // TMA_ST & TMA_COPY_L1
      st_mode_q            <= STM_IDLE;
      st_cmd_q             <= '0;
      st_row_lines_q       <= 16'd0;
      st_oob_lim_q         <= 17'd0;
      st_err_latched_q     <= 1'b0;
      st_fault_oob_q       <= 1'b0;
      st_fault_axi_q       <= 1'b0;

      st_pf_active_q       <= 1'b0;
      st_pf_row_q          <= 16'd0;
      st_pf_col_q          <= 16'd0;
      st_pf_next_row_l1_q  <= 17'd0;
      st_pf_l1_addr_q      <= 16'd0;
      st_pf_row_rem_b_q    <= 16'd0;
      m1_rd_inflight_q     <= 1'b0;
      m1_rd_vbytes_q       <= 6'd0;
      m1_rd_rstart_q       <= 1'b0;

      st_ring_q            <= 512'd0;
      st_ring_occ_q        <= 7'd0;
      st_ring_rd_ptr_q     <= 6'd0;
      st_ring_wr_half_q    <= 1'b0;

      st_tx_active_q       <= 1'b0;
      st_tx_in_burst_q     <= 1'b0;
      st_tx_row_q          <= 16'd0;
      st_tx_cur_addr_q     <= '0;
      st_tx_next_row_ext_q <= '0;
      st_tx_row_rem_q      <= 16'd0;
      st_tx_beats_rem_q    <= 8'd0;
      st_tx_burst_rem_q    <= 16'd0;

      aw_hold_valid_q      <= 1'b0;
      aw_hold_addr_q       <= '0;
      aw_hold_len_q        <= 8'd0;
      wr_outst_q           <= 5'd0;

      st_s1_valid_q        <= 1'b0;
      st_s1_data_q         <= '0;
      st_s1_fine_rsh_q     <= 3'd0;
      st_s1_beat_off_q     <= 5'd0;
      st_s1_beat_take_q    <= 6'd0;
      st_s1_wlast_q        <= 1'b0;
      st_s1_dummy_q        <= 1'b0;

      w_slot0_q            <= '0;
      w_slot1_q            <= '0;
      w_rptr_q             <= 1'b0;
      w_wptr_q             <= 1'b0;
      w_cnt_q              <= 2'd0;

      cp_row_q             <= 16'd0;
      cp_col_q             <= 16'd0;
      cp_lines_per_row_q   <= 16'd0;
      cp_src_row_base_q    <= 17'd0;
      cp_dst_row_base_q    <= 17'd0;
      cp_src_addr_q        <= 17'd0;
      cp_dst_addr_q        <= 17'd0;
      cp_data_q            <= 256'd0;
    end else if (soft_rst_i) begin
      if_state_q           <= IF_IDLE;
      if_err_q             <= 1'b0;
      ar_hold_valid_q      <= 1'b0;
      if_outst_q           <= 2'd0;
      ld_outst_q           <= 5'd0;

      ld0_state_q          <= LD0_IDLE;
      ld_err_drain_q       <= 1'b0;
      ld_fault_oob_q       <= 1'b0;
      ld_fault_axi_q       <= 1'b0;
      ld_r_in_burst_q      <= 1'b0;
      ld_s1_res_cnt_q      <= 5'd0;
      ld_s1_valid_q        <= 1'b0;
      ld_res_q             <= 256'd0;
      ld_res_tail_q        <= 1'b0;
      ld_s2_out_valid_q    <= 1'b0;

      st_mode_q            <= STM_IDLE;
      st_err_latched_q     <= 1'b0;
      st_fault_oob_q       <= 1'b0;
      st_fault_axi_q       <= 1'b0;
      st_pf_active_q       <= 1'b0;
      m1_rd_inflight_q     <= 1'b0;
      st_ring_occ_q        <= 7'd0;
      st_ring_rd_ptr_q     <= 6'd0;
      st_ring_wr_half_q    <= 1'b0;
      st_tx_active_q       <= 1'b0;
      st_tx_in_burst_q     <= 1'b0;
      aw_hold_valid_q      <= 1'b0;
      wr_outst_q           <= 5'd0;
      st_s1_valid_q        <= 1'b0;
      w_rptr_q             <= 1'b0;
      w_wptr_q             <= 1'b0;
      w_cnt_q              <= 2'd0;
    end else begin
      // Single-cycle fault pulses
      ld_fault_oob_q <= 1'b0;
      ld_fault_axi_q <= 1'b0;
      st_fault_oob_q <= 1'b0;
      st_fault_axi_q <= 1'b0;

      // -----------------------------------------------------------------------
      // AR Holding Register & Split Read Outstanding Counters (N_if, N_ld)
      // -----------------------------------------------------------------------
      if (ar_if_grant) begin
        ar_hold_valid_q <= 1'b1;
        ar_hold_id_q    <= 4'b0000;
        ar_hold_addr_q  <= if_split_addr;
        ar_hold_len_q   <= if_split_len;
      end else if (ar_ld_grant) begin
        ar_hold_valid_q <= 1'b1;
        ar_hold_id_q    <= 4'b1000;
        ar_hold_addr_q  <= ld_split_addr;
        ar_hold_len_q   <= ld_split_len;
      end else if (ar_hold_valid_q && m_axi_arready) begin
        ar_hold_valid_q <= 1'b0;
      end

      if_outst_q <= if_outst_q
                    + {1'b0, (m_axi_arvalid && m_axi_arready && !m_axi_arid[AXI_ID_W-1])}
                    - {1'b0, (m_axi_rvalid && m_axi_rready && m_axi_rlast && r_is_if)};

      ld_outst_q <= ld_outst_q
                    + {4'd0, (m_axi_arvalid && m_axi_arready && m_axi_arid[AXI_ID_W-1])}
                    - {4'd0, (m_axi_rvalid && m_axi_rready && m_axi_rlast && r_is_ld)};

      // -----------------------------------------------------------------------
      // AW Holding Register, W 2-Slot Ping-Pong FIFO & BRESP Outstanding
      // -----------------------------------------------------------------------
      if (st_tx_can_launch_b0) begin
        aw_hold_valid_q <= 1'b1;
        aw_hold_addr_q  <= st_split_addr;
        aw_hold_len_q   <= st_split_len;
      end else if (aw_hold_valid_q && m_axi_awready) begin
        aw_hold_valid_q <= 1'b0;
      end

      if (w_out_push) begin
        if (w_wptr_q) w_slot1_q <= w_out_din;
        else          w_slot0_q <= w_out_din;
        w_wptr_q <= ~w_wptr_q;
      end
      if (w_out_pop) begin
        w_rptr_q <= ~w_rptr_q;
      end
      w_cnt_q <= w_cnt_q + {1'b0, w_out_push} - {1'b0, w_out_pop};

      if (m_axi_bvalid && m_axi_bready) begin
        if (m_axi_bresp != 2'b00) begin
          st_fault_axi_q   <= 1'b1;
          st_err_latched_q <= 1'b1;
        end
      end
      wr_outst_q <= st_wr_outst_after;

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
      // TMA_LD Stage 0: Command OOB Pre-Check & 16-Outst AR Pre-Issuer
      // -----------------------------------------------------------------------
      case (ld0_state_q)
        LD0_IDLE: begin
          if (cmd_ld_valid_i && cmd_ld_ready_o) begin
            ld_cmd_q <= cmd_ld_i;
            ld_row_q <= 16'd0;
            if (cmd_ld_i.rows == 16'd0 || cmd_ld_i.row_bytes == 16'd0) begin
              ld0_state_q <= LD0_IDLE;
            end else begin
              ld0_state_q <= LD0_ROW_CHK;
            end
          end
        end

        LD0_ROW_CHK: begin
          if (drain_req_i || ld_err_drain_q) begin
            ld0_state_q <= LD0_IDLE;
          end else if (ld_row0_oob_c) begin
            ld_fault_oob_q <= 1'b1;
            ld0_state_q    <= LD0_IDLE;
          end else begin
            ld_oob_lim_q         <= ld_oob_lim_c;
            ld_cur_addr_q        <= ld_cmd_q.ext_addr;
            ld_next_row_ext_q    <= ld_cmd_q.ext_addr + {16'd0, ld_cmd_q.ext_stride_b};
            ld_row_l1_base_q     <= ld_cmd_q.l1_dst;
            ld_next_row_l1_q     <= {1'b0, ld_cmd_q.l1_dst} + {1'b0, ld_cmd_q.l1_stride_lines};
            ld_row_rem_q         <= ld_cmd_q.row_bytes;
            ld_row_first_burst_q <= 1'b1;
            ld0_state_q          <= LD0_ISSUE;
          end
        end

        LD0_ISSUE: begin
          if (drain_req_i || ld_err_drain_q || ld_r_err_hit) begin
            ld0_state_q <= LD0_WAIT_DONE;
          end else if (ar_ld_grant) begin
            if (ld_burst_is_row_end) begin
              if ((ld_row_q + 16'd1) >= ld_cmd_q.rows) begin
                ld0_state_q <= LD0_WAIT_DONE;
              end else if (ld_next_row_l1_q > ld_oob_lim_q) begin
                ld_fault_oob_q <= 1'b1;
                ld0_state_q    <= LD0_WAIT_DONE;
              end else begin
                ld_row_q             <= ld_row_q + 16'd1;
                ld_cur_addr_q        <= ld_next_row_ext_q;
                ld_next_row_ext_q    <= ld_next_row_ext_q + {16'd0, ld_cmd_q.ext_stride_b};
                ld_row_l1_base_q     <= ld_next_row_l1_q[15:0];
                ld_next_row_l1_q     <= ld_next_row_l1_q + {1'b0, ld_cmd_q.l1_stride_lines};
                ld_row_rem_q         <= ld_cmd_q.row_bytes;
                ld_row_first_burst_q <= 1'b1;
              end
            end else begin
              ld_cur_addr_q        <= ld_cur_addr_q + AXI_ADDR_W'(ld_split_chunk[9:0]);
              ld_row_rem_q         <= ld_row_rem_q - ld_split_chunk;
              ld_row_first_burst_q <= 1'b0;
            end
          end
        end

        LD0_WAIT_DONE: begin
          if ((ld_meta_cnt_q == '0) && ld_rfifo_empty && !ld_s1_valid_q &&
              !ld_res_tail_q && !ld_s2_out_valid_q && !ld_err_drain_q) begin
            ld0_state_q <= LD0_IDLE;
          end
        end

        default: ld0_state_q <= LD0_IDLE;
      endcase

      // -----------------------------------------------------------------------
      // TMA_LD R Ingress & Multi-Beat SLVERR / Drain Discard Tracker
      // -----------------------------------------------------------------------
      if (ld_r_hs) begin
        ld_r_in_burst_q <= !m_axi_rlast;
        if (ld_discard_mode || (m_axi_rresp != 2'b00)) begin
          if (m_axi_rresp != 2'b00) begin
            ld_fault_axi_q <= 1'b1;
          end
          ld_err_drain_q <= (ld_meta_cnt_after != '0);
        end else begin
          ld_r_burst_rem_q <= ld_r_rem_cur - {4'd0, ld_r_vbytes};
        end
      end else if (ld_err_drain_q && (ld_meta_cnt_after == '0)) begin
        ld_err_drain_q <= 1'b0;
      end

      // -----------------------------------------------------------------------
      // TMA_LD Stage 1 (Coarse 8B Shift) & Stage 2 (Fine 0-7B + L1 Write M0)
      // -----------------------------------------------------------------------
      if (ld_rfifo_flush) begin
        ld_s1_valid_q     <= 1'b0;
        ld_s1_res_cnt_q   <= 5'd0;
        ld_res_q          <= 256'd0;
        ld_res_tail_q     <= 1'b0;
        ld_s2_out_valid_q <= 1'b0;
      end else begin
        // Stage 1 advance
        if (ld_s1_ready) begin
          if (!ld_rfifo_empty) begin
            ld_s1_valid_q   <= 1'b1;
            ld_s1_data_q    <= ld_s1_coarse;
            ld_s1_fine_sh_q <= ld_s1_sh[2:0];
            ld_s1_sum_b_q   <= ld_s1_sum_b;
            ld_s1_rstart_q  <= rf_rstart;
            ld_s1_rend_q    <= rf_rend;
            ld_s1_l1_base_q <= rf_l1_base;
            if (rf_rend) begin
              ld_s1_res_cnt_q <= 5'd0;
            end else begin
              ld_s1_res_cnt_q <= ld_s1_sum_b[4:0];
            end
          end else begin
            ld_s1_valid_q <= 1'b0;
          end
        end

        // Stage 2 advance & Registered M0 Output
        if (ld_s2_out_can_push) begin
          if (ld_res_tail_q) begin
            // Flush final <32B tail line from previous (sum_b > 32 && rend) beat
            ld_s2_out_valid_q <= 1'b1;
            ld_s2_out_addr_q  <= ld_s2_l1_addr_q;
            ld_s2_out_data_q  <= ld_s2_tail_data;
            ld_s2_out_strb_q  <= ld_s2_tail_strb;
            ld_res_tail_q     <= 1'b0;
            ld_res_q          <= 256'd0;
          end else if (ld_s1_valid_q) begin
            if (ld_s1_sum_b_q < 6'd32) begin
              if (ld_s1_rend_q) begin
                ld_s2_out_valid_q <= 1'b1;
                ld_s2_out_addr_q  <= ld_s2_cur_addr;
                ld_s2_out_data_q  <= ld_s2_tail_data;
                ld_s2_out_strb_q  <= ld_s2_tail_strb;
                ld_res_q          <= 256'd0;
                ld_s2_l1_addr_q   <= ld_s2_cur_addr + 16'd1;
              end else begin
                ld_s2_out_valid_q <= 1'b0;
                ld_res_q          <= ld_s2_comb[255:0];
                ld_s2_l1_addr_q   <= ld_s2_cur_addr;
              end
            end else if (ld_s1_sum_b_q == 6'd32) begin
              ld_s2_out_valid_q <= 1'b1;
              ld_s2_out_addr_q  <= ld_s2_cur_addr;
              ld_s2_out_data_q  <= ld_s2_comb[255:0];
              ld_s2_out_strb_q  <= 32'hFFFF_FFFF;
              ld_res_q          <= 256'd0;
              ld_s2_l1_addr_q   <= ld_s2_cur_addr + 16'd1;
            end else begin
              // sum_b > 32: emit full 32B line and save high residual bytes
              ld_s2_out_valid_q <= 1'b1;
              ld_s2_out_addr_q  <= ld_s2_cur_addr;
              ld_s2_out_data_q  <= ld_s2_comb[255:0];
              ld_s2_out_strb_q  <= 32'hFFFF_FFFF;
              ld_res_q          <= ld_s2_comb[511:256];
              ld_s2_l1_addr_q   <= ld_s2_cur_addr + 16'd1;
              if (ld_s1_rend_q) begin
                ld_res_tail_q     <= 1'b1;
                ld_res_tail_cnt_q <= ld_s1_sum_b_q[4:0];
              end
            end
          end else begin
            ld_s2_out_valid_q <= 1'b0;
          end
        end
      end

      // -----------------------------------------------------------------------
      // Pipe 1: TMA_STORE_2D (Streaming OPT-I2-03) & TMA_COPY_L1
      // -----------------------------------------------------------------------
      case (st_mode_q)
        STM_IDLE: begin
          st_err_latched_q <= 1'b0;
          st_pf_active_q   <= 1'b0;
          m1_rd_inflight_q <= 1'b0;
          st_tx_active_q   <= 1'b0;
          st_tx_in_burst_q <= 1'b0;
          st_ring_occ_q    <= 7'd0;
          st_ring_rd_ptr_q <= 6'd0;
          st_ring_wr_half_q<= 1'b0;
          if (cmd_st_valid_i && cmd_st_ready_o) begin
            st_cmd_q <= cmd_st_i;
            if (cmd_st_i.opcode == NPU_OP_TMA_COPY_L1) begin
              cp_row_q          <= 16'd0;
              cp_col_q          <= 16'd0;
              cp_src_row_base_q <= {1'b0, cmd_st_i.l1_src};
              cp_dst_row_base_q <= {1'b0, cmd_st_i.l1_dst};
              cp_src_addr_q     <= {1'b0, cmd_st_i.l1_src};
              cp_dst_addr_q     <= {1'b0, cmd_st_i.l1_dst};
              if (cmd_st_i.mode_2d) begin
                if (cmd_st_i.rows == 16'd0 || cmd_st_i.row_bytes == 16'd0) begin
                  st_mode_q <= STM_IDLE;
                end else begin
                  cp_lines_per_row_q <= 16'(({1'b0, cmd_st_i.row_bytes} + 17'd31) >> 5);
                  st_mode_q          <= STM_CP_RD_REQ;
                end
              end else begin
                if (cmd_st_i.src_stride_or_cnt == 16'd0) begin
                  st_mode_q <= STM_IDLE;
                end else begin
                  cp_lines_per_row_q <= cmd_st_i.src_stride_or_cnt;
                  st_mode_q          <= STM_CP_RD_REQ;
                end
              end
            end else begin
              if (cmd_st_i.rows == 16'd0 || cmd_st_i.row_bytes == 16'd0) begin
                st_mode_q <= STM_IDLE;
              end else begin
                st_mode_q <= STM_ST_CHK;
              end
            end
          end
        end

        STM_ST_CHK: begin
          if (drain_req_i || st_err_latched_q) begin
            st_mode_q <= STM_IDLE;
          end else if (st_row0_oob_c) begin
            st_fault_oob_q <= 1'b1;
            st_mode_q      <= STM_IDLE;
          end else begin
            st_row_lines_q       <= st_init_lines_c;
            st_oob_lim_q         <= st_oob_lim_c;

            st_pf_active_q       <= 1'b1;
            st_pf_row_q          <= 16'd0;
            st_pf_col_q          <= 16'd0;
            st_pf_next_row_l1_q  <= {1'b0, st_cmd_q.l1_src} + {1'b0, st_cmd_q.l1_stride_lines};
            st_pf_l1_addr_q      <= st_cmd_q.l1_src;
            st_pf_row_rem_b_q    <= st_cmd_q.row_bytes;
            m1_rd_inflight_q     <= 1'b0;

            st_tx_active_q       <= 1'b1;
            st_tx_in_burst_q     <= 1'b0;
            st_tx_row_q          <= 16'd0;
            st_tx_cur_addr_q     <= st_cmd_q.ext_addr;
            st_tx_next_row_ext_q <= st_cmd_q.ext_addr + {16'd0, st_cmd_q.ext_stride_b};
            st_tx_row_rem_q      <= st_cmd_q.row_bytes;

            st_ring_occ_q        <= 7'd0;
            st_ring_rd_ptr_q     <= 6'd0;
            st_ring_wr_half_q    <= 1'b0;
            st_mode_q            <= STM_ST_RUN;
          end
        end

        STM_ST_RUN: begin
          // ---- Unit A: M1 Proactive L1 Prefetcher ----
          if (st_m1_req_valid && l1_st_rd_ready_i) begin
            m1_rd_inflight_q <= 1'b1;
            m1_rd_vbytes_q   <= st_pf_take_b_c;
            m1_rd_rstart_q   <= (st_pf_col_q == 16'd0);

            if ((st_pf_col_q + 16'd1) < st_row_lines_q) begin
              st_pf_col_q       <= st_pf_col_q + 16'd1;
              st_pf_l1_addr_q   <= st_pf_l1_addr_q + 16'd1;
              st_pf_row_rem_b_q <= st_pf_row_rem_b_q - {10'd0, st_pf_take_b_c};
            end else if ((st_pf_row_q + 16'd1) < st_cmd_q.rows) begin
              if (st_pf_next_row_l1_q > st_oob_lim_q) begin
                st_fault_oob_q   <= 1'b1;
                st_err_latched_q <= 1'b1;
                st_pf_active_q   <= 1'b0;
              end else begin
                st_pf_row_q         <= st_pf_row_q + 16'd1;
                st_pf_col_q         <= 16'd0;
                st_pf_next_row_l1_q <= st_pf_next_row_l1_q + {1'b0, st_cmd_q.l1_stride_lines};
                st_pf_l1_addr_q     <= st_pf_next_row_l1_q[15:0];
                st_pf_row_rem_b_q   <= st_cmd_q.row_bytes;
              end
            end else begin
              st_pf_active_q <= 1'b0;
            end
          end else begin
            m1_rd_inflight_q <= 1'b0;
            if (st_tx_abort) begin
              st_pf_active_q <= 1'b0;
            end
          end

          // ---- Unit B: 64B Ring Window Update (Consume + Zero-Shifter Refill) ----
          if (st_tx_abort && !st_tx_in_burst_q) begin
            st_ring_occ_q     <= 7'd0;
            st_ring_rd_ptr_q  <= 6'd0;
            st_ring_wr_half_q <= 1'b0;
          end else if (st_pfifo_pop) begin
            if (pf_dout_rstart) begin
              st_ring_q[255:0]  <= pf_dout_data;
              st_ring_rd_ptr_q  <= 6'd0;
              st_ring_wr_half_q <= 1'b1;
              st_ring_occ_q     <= {1'b0, pf_dout_vbytes};
            end else begin
              if (st_ring_wr_half_q) st_ring_q[511:256] <= pf_dout_data;
              else                   st_ring_q[255:0]   <= pf_dout_data;
              st_ring_rd_ptr_q  <= st_ring_rd_after;
              st_ring_wr_half_q <= ~st_ring_wr_half_q;
              st_ring_occ_q     <= st_ring_occ_after + {1'b0, pf_dout_vbytes};
            end
          end else if (st_ring_consume) begin
            st_ring_rd_ptr_q <= st_ring_rd_after;
            st_ring_occ_q    <= st_ring_occ_after;
            if (st_tx_row_fin) begin
              st_ring_wr_half_q <= 1'b0;
            end
          end

          // ---- Unit B/C: Burst TX Controller & Stage 1 Coarse Shift Reg ----
          if (st_tx_active_q && !st_tx_in_burst_q && st_tx_abort) begin
            st_tx_active_q <= 1'b0;
          end

          if (st_s1_can_accept) begin
            if (st_tx_fire) begin
              st_s1_valid_q     <= 1'b1;
              st_s1_data_q      <= st_s1_coarse_slice;
              st_s1_fine_rsh_q  <= st_tx_rsh[2:0];
              st_s1_beat_off_q  <= st_tx_beat_off;
              st_s1_beat_take_q <= st_tx_beat_take;
              st_s1_wlast_q     <= st_tx_is_wlast;
              st_s1_dummy_q     <= st_tx_fire_dummy;

              if (!st_tx_in_burst_q) begin
                // Launched Beat 0 + AW
                if (st_split_len != 8'd0) begin
                  st_tx_in_burst_q  <= 1'b1;
                  st_tx_beats_rem_q <= st_split_len;
                  st_tx_burst_rem_q <= st_split_chunk - {10'd0, st_tx_b0_take};
                  st_tx_cur_addr_q  <= st_tx_cur_addr_q + AXI_ADDR_W'(st_split_chunk[9:0]);
                  st_tx_row_rem_q   <= st_tx_row_rem_q - st_split_chunk;
                end else begin
                  st_tx_in_burst_q <= 1'b0;
                  if (st_split_chunk < st_tx_row_rem_q) begin
                    st_tx_cur_addr_q <= st_tx_cur_addr_q + AXI_ADDR_W'(st_split_chunk[9:0]);
                    st_tx_row_rem_q  <= st_tx_row_rem_q - st_split_chunk;
                  end else if ((st_tx_row_q + 16'd1) < st_cmd_q.rows) begin
                    st_tx_row_q          <= st_tx_row_q + 16'd1;
                    st_tx_cur_addr_q     <= st_tx_next_row_ext_q;
                    st_tx_next_row_ext_q <= st_tx_next_row_ext_q + {16'd0, st_cmd_q.ext_stride_b};
                    st_tx_row_rem_q      <= st_cmd_q.row_bytes;
                  end else begin
                    st_tx_active_q <= 1'b0;
                  end
                end
              end else begin
                // Launched Beat N (1..len)
                st_tx_beats_rem_q <= st_tx_beats_rem_q - 8'd1;
                st_tx_burst_rem_q <= st_tx_burst_rem_q - {10'd0, st_tx_bn_take};
                if (st_tx_beats_rem_q == 8'd1) begin
                  st_tx_in_burst_q <= 1'b0;
                  if (st_tx_fire_dummy) begin
                    st_tx_active_q <= 1'b0;
                  end else if (st_tx_row_rem_q != 16'd0) begin
                    // Continue next burst in same row
                  end else if ((st_tx_row_q + 16'd1) < st_cmd_q.rows) begin
                    st_tx_row_q          <= st_tx_row_q + 16'd1;
                    st_tx_cur_addr_q     <= st_tx_next_row_ext_q;
                    st_tx_next_row_ext_q <= st_tx_next_row_ext_q + {16'd0, st_cmd_q.ext_stride_b};
                    st_tx_row_rem_q      <= st_cmd_q.row_bytes;
                  end else begin
                    st_tx_active_q <= 1'b0;
                  end
                end
              end
            end else begin
              st_s1_valid_q <= 1'b0;
            end
          end

          // ---- BRESP Retirement Barrier: return to STM_IDLE only when 100% drained ----
          if (!st_tx_active_q && !st_tx_in_burst_q && !st_s1_valid_q &&
              w_out_empty && !aw_hold_valid_q && (wr_outst_q == 5'd0) &&
              !st_pf_active_q && !m1_rd_inflight_q) begin
            st_mode_q        <= STM_IDLE;
            st_err_latched_q <= 1'b0;
          end
        end

        // ---------------------------------------------------------------------
        // TMA_COPY_L1 (1D & 2D On-Chip Copy, Zero External AXI Traffic)
        // ---------------------------------------------------------------------
        STM_CP_RD_REQ: begin
          if (drain_req_i) begin
            st_mode_q <= STM_IDLE;
          end else if (cp_oob_c) begin
            st_fault_oob_q <= 1'b1;
            st_mode_q      <= STM_IDLE;
          end else if (l1_st_rd_valid_o && l1_st_rd_ready_i) begin
            st_mode_q <= STM_CP_RD_RSP;
          end
        end

        STM_CP_RD_RSP: begin
          if (drain_req_i) begin
            st_mode_q <= STM_IDLE;
          end else if (l1_st_rd_rvalid_i) begin
            cp_data_q <= l1_st_rd_rdata_i;
            st_mode_q <= STM_CP_WR_REQ;
          end
        end

        STM_CP_WR_REQ: begin
          if (drain_req_i) begin
            st_mode_q <= STM_IDLE;
          end else if (l1_cp_wr_valid_o && l1_cp_wr_ready_i) begin
            if ((cp_col_q + 16'd1) < cp_lines_per_row_q) begin
              cp_col_q      <= cp_col_q + 16'd1;
              cp_src_addr_q <= cp_src_addr_q + 17'd1;
              cp_dst_addr_q <= cp_dst_addr_q + 17'd1;
              st_mode_q     <= STM_CP_RD_REQ;
            end else if (st_cmd_q.mode_2d && ((cp_row_q + 16'd1) < st_cmd_q.rows)) begin
              cp_row_q          <= cp_row_q + 16'd1;
              cp_col_q          <= 16'd0;
              cp_src_row_base_q <= cp_src_row_base_q + {1'b0, st_cmd_q.src_stride_or_cnt};
              cp_dst_row_base_q <= cp_dst_row_base_q + {1'b0, st_cmd_q.l1_stride_lines};
              cp_src_addr_q     <= cp_src_row_base_q + {1'b0, st_cmd_q.src_stride_or_cnt};
              cp_dst_addr_q     <= cp_dst_row_base_q + {1'b0, st_cmd_q.l1_stride_lines};
              st_mode_q         <= STM_CP_RD_REQ;
            end else begin
              st_mode_q <= STM_IDLE;
            end
          end
        end

        default: st_mode_q <= STM_IDLE;
      endcase
    end
  end

endmodule
