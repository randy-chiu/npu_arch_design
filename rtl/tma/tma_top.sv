// Design-Doc: rtl/docs/2.1b_tma_l1xbar_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.1, §2.3, §3.2, §3.2.4, §3.2.5, §3.2.6, §3.3, §4.2, §4.3, §5.2, §5.2.3, §5.3, §7.2, §8.1, 附录 A, 附录 C
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 2.1b: TMA_LD (2D / LUT_SRAM / IM2COL / RESIZE) + TMA_ST + TMA_COPY_L1 + IFETCH AXI4 Master Engine
// Full-duplex concurrent Read (IFETCH + 16-Outst 3-stage TMA_LD/IM2COL/LUT_SRAM + M1 2:1 RR TMA_RESIZE)
// and Write (16-beat streaming TMA_ST with M1 prefetch FIFO, 2-stage split barrel shifter & multi-outstanding BRESP).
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

    // TMA_LD Command Interface (TMA_LOAD_2D | TMA_LOAD_IM2COL | TMA_RESIZE)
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

    // L1 Crossbar Ports (M0: TMA_LD/IM2COL/RESIZE Write, M1: 2:1 RR ST/COPY/RESIZE Read, M2: COPY_L1 Write)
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

    // Dedicated 256-bit LUT_SRAM Direct-Write Port (0xE000..0xE07F, zero backpressure)
    output logic                         lut_wr_valid,
    output logic [NPU_LUT_WR_ADDR_W-1:0] lut_wr_addr,
    output logic [NPU_LUT_WR_DATA_W-1:0] lut_wr_data,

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
    output logic                    tma_illegal_insn_o,
    output logic                    tma_l1_oob_o,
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
  // Meta FIFO Entry: {is_pad_chunk(1b), l1_base[15:0], row_end(1b), row_start(1b), chunk[9:0], foff[4:0]} = 34b
  localparam int unsigned META_W           = 34;
  localparam int unsigned RFIFO_W          = AXI_DATA_W + 29;        // {rdata, l1_base[15:0], rend, rstart, vbytes[5:0], bstart[4:0]}
  localparam int unsigned PFIFO_W          = 263;                    // {rdata[255:0], vbytes[5:0], rstart}
  localparam int unsigned ST_S1_W          = AXI_DATA_W + 56;        // 312 (256b) or 184 (128b): BEAT_BYTES + 7 bytes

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
  // 2. Pipe 0 (TMA_LD): TMA_LOAD_2D (L1 & LUT_SRAM) + TMA_LOAD_IM2COL + TMA_RESIZE
  // ===========================================================================
  typedef enum logic [4:0] {
    LD0_IDLE          = 5'd0,
    LD0_ROW_CHK       = 5'd1,
    LD0_ISSUE         = 5'd2,
    LD0_WAIT_DONE     = 5'd3,
    LD0_IM2_CHK0      = 5'd4,
    LD0_IM2_CHK1      = 5'd5,
    LD0_IM2_CHK2      = 5'd6,
    LD0_IM2_CHK3      = 5'd7,
    LD0_IM2_RUN       = 5'd8,
    LD0_RSZ_CHK0      = 5'd9,
    LD0_RSZ_CHK1      = 5'd10,
    LD0_RSZ_CHK2      = 5'd11,
    LD0_RSZ_CHK3      = 5'd12,
    LD0_RSZ_DIV_INIT  = 5'd13,
    LD0_RSZ_DIV_RUN   = 5'd14,
    LD0_RSZ_DIV_CEIL  = 5'd15,
    LD0_RSZ_INIT0     = 5'd16,
    LD0_RSZ_INIT1     = 5'd17,
    LD0_RSZ_INIT2     = 5'd18,
    LD0_RSZ_INIT3     = 5'd19,
    LD0_RSZ_PIX_PREP0 = 5'd20,
    LD0_RSZ_PIX_PREP1 = 5'd21,
    LD0_RSZ_NEAR_RUN  = 5'd22,
    LD0_RSZ_BI_RUN    = 5'd23,
    LD0_RSZ_DRAIN     = 5'd24
  } ld0_state_e;

  ld0_state_e            ld0_state_q;
  npu_tma_ld_cmd_t       ld_cmd_q;
  logic                  ld_is_lut_q;
  logic [15:0]           ld_eff_l1_stride_q;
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
  logic                  ld_fault_illegal_q;

  // ---------------------------------------------------------------------------
  // 2A. TMA_LOAD_IM2COL Unpacked Fields & Zero-Divider Coordinate / Addr Pipeline
  // ---------------------------------------------------------------------------
  logic        im2_fmap_rsvd, im2_fmap_layout;
  logic [3:0]  im2_fmap_dtype;
  logic [13:0] im2_in_h, im2_in_w, im2_in_c;
  assign im2_fmap_rsvd   = ld_cmd_q.csr_aux0[47];
  assign im2_fmap_layout = ld_cmd_q.csr_aux0[46];
  assign im2_fmap_dtype  = ld_cmd_q.csr_aux0[45:42];
  assign im2_in_h        = ld_cmd_q.csr_aux0[41:28];
  assign im2_in_w        = ld_cmd_q.csr_aux0[27:14];
  assign im2_in_c        = ld_cmd_q.csr_aux0[13:0];

  logic [6:0]  im2_kern_rsvd;
  logic        im2_deconv_ins;
  logic [3:0]  im2_dh_m1, im2_dw_m1, im2_kh_m1, im2_kw_m1, im2_sh_m1, im2_sw_m1;
  logic [3:0]  im2_pad_top, im2_pad_bot, im2_pad_left, im2_pad_right;
  assign im2_kern_rsvd   = ld_cmd_q.csr_aux1[47:41];
  assign im2_deconv_ins  = ld_cmd_q.csr_aux1[40];
  assign im2_dh_m1       = ld_cmd_q.csr_aux1[39:36];
  assign im2_dw_m1       = ld_cmd_q.csr_aux1[35:32];
  assign im2_kh_m1       = ld_cmd_q.csr_aux1[31:28];
  assign im2_kw_m1       = ld_cmd_q.csr_aux1[27:24];
  assign im2_sh_m1       = ld_cmd_q.csr_aux1[23:20];
  assign im2_sw_m1       = ld_cmd_q.csr_aux1[19:16];
  assign im2_pad_top     = ld_cmd_q.csr_aux1[15:12];
  assign im2_pad_bot     = ld_cmd_q.csr_aux1[11:8];
  assign im2_pad_left    = ld_cmd_q.csr_aux1[7:4];
  assign im2_pad_right   = ld_cmd_q.csr_aux1[3:0];

  logic [10:0] im2_out_w, im2_oh_start, im2_ow_start;
  logic [6:0]  im2_out_pix_m1;
  logic [7:0]  im2_ic_bytes_m1;
  assign im2_out_w       = ld_cmd_q.csr_aux2[47:37];
  assign im2_oh_start    = ld_cmd_q.csr_aux2[36:26];
  assign im2_ow_start    = ld_cmd_q.csr_aux2[25:15];
  assign im2_out_pix_m1  = ld_cmd_q.csr_aux2[14:8];
  assign im2_ic_bytes_m1 = ld_cmd_q.csr_aux2[7:0];

  logic [4:0] im2_dh, im2_dw, im2_kh, im2_kw, im2_sh, im2_sw;
  logic [7:0] im2_out_pix_cnt;
  logic [8:0] im2_ic_tile_bytes;
  assign im2_dh            = {1'b0, im2_dh_m1} + 5'd1;
  assign im2_dw            = {1'b0, im2_dw_m1} + 5'd1;
  assign im2_kh            = {1'b0, im2_kh_m1} + 5'd1;
  assign im2_kw            = {1'b0, im2_kw_m1} + 5'd1;
  assign im2_sh            = {1'b0, im2_sh_m1} + 5'd1;
  assign im2_sw            = {1'b0, im2_sw_m1} + 5'd1;
  assign im2_out_pix_cnt   = {1'b0, im2_out_pix_m1} + 8'd1;
  assign im2_ic_tile_bytes = {1'b0, im2_ic_bytes_m1} + 9'd1;

  // IM2COL Pre-check & Setup Registers
  logic [8:0]            im2_k_taps_q;
  logic [16:0]           im2_oh_init_q;
  logic [AXI_ADDR_W-1:0] im2_base_ic_q;
  logic signed [23:0]    im2_ih_row_init_q;
  logic signed [23:0]    im2_iw_col_init_q;
  logic [15:0]           im2_eff_stride_q;
  logic [15:0]           im2_min_stride_q;
  logic [15:0]           im2_num_rows_m1_q;
  logic [27:0]           im2_tot_lines_q;
  logic                  im2_mul_ovf_q;

  // IM2COL Zero-Divider Rolling FSM Registers
  logic                  im2_gen_active_q;
  logic [6:0]            im2_pix_q;
  logic [3:0]            im2_r_q, im2_s_q;
  logic [7:0]            im2_r_off_q, im2_s_off_q;
  logic [10:0]           im2_ow_q;
  logic signed [23:0]    im2_ih_row_q, im2_iw_col_q;
  logic [15:0]           im2_cur_l1_base_q;

  // IM2COL 2-Stage Address Synthesis Pipeline (S0a -> S0b -> Issue, strict in-order for pad & valid)
  logic                  im2_s0a_valid_q;
  logic                  im2_s0a_is_pad_q;
  logic [27:0]           im2_s0a_pix_idx_q;
  logic                  im2_s0a_rstart_q;
  logic                  im2_s0a_rend_q;
  logic [15:0]           im2_s0a_l1_base_q;

  logic                  im2_s0b_valid_q;
  logic                  im2_s0b_is_pad_q;
  logic [27:0]           im2_s0b_prod_lo_q;
  logic [27:0]           im2_s0b_prod_hi_q;
  logic                  im2_s0b_rstart_q;
  logic                  im2_s0b_rend_q;
  logic [15:0]           im2_s0b_l1_base_q;

  logic                  im2_iss_valid_q;
  logic                  im2_iss_is_pad_q;
  logic [AXI_ADDR_W-1:0] im2_iss_addr_q;
  logic [15:0]           im2_iss_rem_q;
  logic                  im2_iss_rstart_q;
  logic                  im2_iss_rend_q;
  logic [15:0]           im2_iss_l1_base_q;

  // Forward declarations for RESIZE unpacked fields (used by shared setup multipliers)
  logic [11:0] rsz_in_h, rsz_in_w, rsz_out_h, rsz_out_w;
  logic [11:0] rsz_y_off, rsz_x_off, rsz_c_lines;
  logic [9:0]  rsz_ctrl_rsvd;
  logic        rsz_coord_mode, rsz_layout;
  logic [15:0] rsz_scale_h, rsz_scale_w;
  logic [23:0] rsz_src_pix_q, rsz_dst_pix_q, rsz_in_row_stride_q;
  logic [31:0] rsz_step_y_q, rsz_step_x_q;
  logic [11:0] rsz_y0_q, rsz_x0_q;
  logic [15:0] ld_init_lines_c, ld_lut_eff_stride_c;

  // ---------------------------------------------------------------------------
  // Shared Dual 16x16->32 Unsigned Setup/Address Multipliers (eliminates 14+ redundant multipliers)
  // ---------------------------------------------------------------------------
  logic [15:0] mul0_a, mul0_b, mul1_a, mul1_b;
  logic [31:0] mul0_p, mul1_p;

  always_comb begin
    mul0_a = 16'd0; mul0_b = 16'd0;
    mul1_a = 16'd0; mul1_b = 16'd0;
    case (ld0_state_q)
      LD0_ROW_CHK: begin
        mul0_a = {8'd0, ld_cmd_q.rows[7:0] - 8'd1};
        mul0_b = {8'd0, ld_lut_eff_stride_c[7:0]};
      end
      LD0_IM2_CHK0: begin
        mul0_a = {11'd0, im2_kh};
        mul0_b = {11'd0, im2_kw};
        mul1_a = {5'd0, im2_ow_start};
        mul1_b = {11'd0, im2_sw};
      end
      LD0_IM2_CHK1: begin
        mul0_a = {7'd0, im2_k_taps_q};
        mul0_b = {7'd0, im2_ic_tile_bytes};
        mul1_a = {7'd0, im2_k_taps_q};
        mul1_b = {8'd0, im2_out_pix_cnt};
      end
      LD0_IM2_CHK2: begin
        mul0_a = {2'd0, im2_num_rows_m1_q[13:0]};
        mul0_b = {2'd0, im2_eff_stride_q[13:0]};
        mul1_a = im2_oh_init_q[15:0];
        mul1_b = {11'd0, im2_sh};
      end
      LD0_IM2_RUN: begin
        // Active streaming 14x14 multiply for Stage-0b (hi & lo partial products)
        mul0_a = {2'd0, im2_s0a_pix_idx_q[13:0]};
        mul0_b = {2'd0, im2_in_c};
        mul1_a = {2'd0, im2_s0a_pix_idx_q[27:14]};
        mul1_b = {2'd0, im2_in_c};
      end
      LD0_RSZ_CHK0: begin
        mul0_a = {4'd0, rsz_in_h};
        mul0_b = {4'd0, rsz_in_w};
        mul1_a = {4'd0, rsz_out_h};
        mul1_b = {4'd0, rsz_out_w};
      end
      LD0_RSZ_CHK1: begin
        mul0_a = {4'd0, rsz_in_w};
        mul0_b = {4'd0, rsz_c_lines};
      end
      LD0_RSZ_CHK2: begin
        mul0_a = {1'b0, rsz_src_pix_q[14:0]};
        mul0_b = {4'd0, rsz_c_lines};
        mul1_a = {1'b0, rsz_dst_pix_q[14:0]};
        mul1_b = {4'd0, rsz_c_lines};
      end
      LD0_RSZ_INIT0: begin
        mul0_a = {4'd0, rsz_y_off};
        mul0_b = rsz_step_y_q[15:0];
        mul1_a = {4'd0, rsz_y_off};
        mul1_b = rsz_step_y_q[31:16];
      end
      LD0_RSZ_INIT1: begin
        mul0_a = {4'd0, rsz_x_off};
        mul0_b = rsz_step_x_q[15:0];
        mul1_a = {4'd0, rsz_x_off};
        mul1_b = rsz_step_x_q[31:16];
      end
      LD0_RSZ_PIX_PREP1: begin
        mul0_a = {4'd0, rsz_y0_q};
        mul0_b = {1'b0, rsz_in_row_stride_q[14:0]};
        mul1_a = {4'd0, rsz_x0_q};
        mul1_b = {4'd0, rsz_c_lines};
      end
      default: ;
    endcase
  end

  assign mul0_p = 32'(mul0_a) * 32'(mul0_b);
  assign mul1_p = 32'(mul1_a) * 32'(mul1_b);

  // IM2COL combinational legality & coordinate helpers
  logic im2_chk0_illegal_c;
  assign im2_chk0_illegal_c = im2_fmap_rsvd || im2_fmap_layout ||
                              ((im2_fmap_dtype != NPU_DTYPE_INT8) && (im2_fmap_dtype != NPU_DTYPE_UINT8)) ||
                              (im2_in_h == 14'd0) || (im2_in_w == 14'd0) || (im2_in_c == 14'd0) ||
                              (im2_kern_rsvd != 7'd0) || im2_deconv_ins ||
                              (im2_out_w == 11'd0) || (im2_ow_start >= im2_out_w) ||
                              (({1'b0, ld_cmd_q.src1_val} + {8'd0, im2_ic_tile_bytes}) > {3'd0, im2_in_c});

  logic [16:0] im2_k_eff_c;
  logic [11:0] im2_s_min_c;
  logic [3:0]  im2_s_fmin_c;
  logic [15:0] im2_min_stride_c;
  logic [15:0] im2_eff_stride_c;
  logic        im2_chk1_illegal_c;
  logic [15:0] im2_taps_x_pix_c;

  assign im2_k_eff_c        = mul0_p[16:0];
  assign im2_s_min_c        = 12'((im2_k_eff_c + 17'd31) >> 5);
  assign im2_s_fmin_c       = 4'(({1'b0, im2_ic_tile_bytes} + 10'd31) >> 5);
  assign im2_min_stride_c   = ld_cmd_q.im2col_out_layout ? {12'd0, im2_s_fmin_c} : {4'd0, im2_s_min_c};
  assign im2_chk1_illegal_c = (ld_cmd_q.l1_stride_lines != 16'd0) && (ld_cmd_q.l1_stride_lines < im2_min_stride_c);
  assign im2_eff_stride_c   = (ld_cmd_q.l1_stride_lines != 16'd0) ? ld_cmd_q.l1_stride_lines : im2_min_stride_c;
  assign im2_taps_x_pix_c   = mul1_p[15:0];

  logic        im2_chk2_mul_ovf_c;
  logic        im2_chk3_oob_c;
  assign im2_chk2_mul_ovf_c = (im2_num_rows_m1_q > 16'(L1_MAX_LINES)) ||
                              ((im2_num_rows_m1_q != 16'd0) && (im2_eff_stride_q > 16'(L1_MAX_LINES)));
  assign im2_chk3_oob_c     = im2_mul_ovf_q || (ld_cmd_q.l1_dst >= 16'(L1_MAX_LINES)) ||
                              (({12'd0, ld_cmd_q.l1_dst} + im2_tot_lines_q) > 28'(L1_MAX_LINES));

  // IM2COL current coordinate evaluation (zero dividers; dedicated 14x14 for Stage-0a)
  logic signed [23:0] im2_cur_ih_c, im2_cur_iw_c;
  logic               im2_cur_is_pad_c;
  logic [27:0]        im2_cur_pix_idx_c;
  logic               im2_cur_rstart_c, im2_cur_rend_c;
  logic [27:0]        im2_ih_x_inw_c;

  assign im2_cur_ih_c      = im2_ih_row_q + signed'({16'd0, im2_r_off_q});
  assign im2_cur_iw_c      = im2_iw_col_q + signed'({16'd0, im2_s_off_q});
  assign im2_cur_is_pad_c  = (im2_cur_ih_c < 24'sd0) || (im2_cur_ih_c >= signed'({10'd0, im2_in_h})) ||
                             (im2_cur_iw_c < 24'sd0) || (im2_cur_iw_c >= signed'({10'd0, im2_in_w}));
  assign im2_ih_x_inw_c    = {14'd0, im2_cur_ih_c[13:0]} * {14'd0, im2_in_w};
  assign im2_cur_pix_idx_c = im2_ih_x_inw_c + {14'd0, im2_cur_iw_c[13:0]};
  assign im2_cur_rstart_c  = ld_cmd_q.im2col_out_layout ? 1'b1 : ((im2_r_q == 4'd0) && (im2_s_q == 4'd0));
  assign im2_cur_rend_c    = ld_cmd_q.im2col_out_layout ? 1'b1 : ((im2_r_q == im2_kh_m1) && (im2_s_q == im2_kw_m1));

  // Shared 1st 4KB Splitter (muxed between TMA_LOAD_2D and TMA_LOAD_IM2COL)
  logic [AXI_ADDR_W-1:0] ld_split_in_addr;
  logic [15:0]           ld_split_in_rem;
  logic [AXI_ADDR_W-1:0] ld_split_addr;
  logic [7:0]            ld_split_len;
  logic [15:0]           ld_split_chunk;
  logic [4:0]            ld_split_foff;

  assign ld_split_in_addr = (ld0_state_q == LD0_IM2_RUN) ? im2_iss_addr_q : ld_cur_addr_q;
  assign ld_split_in_rem  = (ld0_state_q == LD0_IM2_RUN) ? im2_iss_rem_q  : ld_row_rem_q;

  axi4_4kb_splitter #(
      .AXI_DATA_W (AXI_DATA_W),
      .AXI_ADDR_W (AXI_ADDR_W),
      .MAX_BEATS  (16)
  ) u_ld_splitter (
      .cur_addr_i       (ld_split_in_addr),
      .rem_bytes_i      (ld_split_in_rem),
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
  logic                  ld_meta_push, ld_meta_pop, ld_meta_flush;
  logic [META_W-1:0]     ld_meta_din, ld_meta_dout;
  logic [META_AW:0]      ld_meta_cnt_q;
  logic                  ld_meta_full;

  // R Decoupling Data FIFO signals (depth = 16)
  logic                  ld_rfifo_push, ld_rfifo_pop, ld_rfifo_flush;
  logic [RFIFO_W-1:0]    ld_rfifo_din, ld_rfifo_dout;
  logic [4:0]            ld_rfifo_cnt_q;
  logic                  ld_rfifo_full, ld_rfifo_empty;

  // Forward declarations for R-ingress error/discard gating
  logic r_is_if, r_is_ld;
  logic ld_discard_mode, if_r_accept, ld_r_accept;
  logic ld_r_hs, ld_r_err_hit;
  logic ld_pad_push;

  // IM2COL Issue Stage Handshake
  logic im2_iss_pad_fire, im2_iss_axi_req, im2_iss_tap_done;
  logic im2_iss_ready, im2_s0b_ready, im2_s0a_ready;

  assign im2_iss_pad_fire = (ld0_state_q == LD0_IM2_RUN) && im2_iss_valid_q && im2_iss_is_pad_q &&
                            !ld_meta_full && !drain_req_i && !ld_err_drain_q && !ld_r_err_hit;
  assign im2_iss_axi_req  = (ld0_state_q == LD0_IM2_RUN) && im2_iss_valid_q && !im2_iss_is_pad_q;

  // Shared AR Arbiter (IFETCH > TMA_LD / IM2COL, registered holding register)
  logic ar_if_req, ar_ld_req, ar_can_load, ar_if_grant, ar_ld_grant;
  assign ar_if_req   = (if_state_q == IF_AR) && !drain_req_i && (if_outst_q == 2'd0);
  assign ar_ld_req   = ((ld0_state_q == LD0_ISSUE) || im2_iss_axi_req) &&
                       !drain_req_i && !ld_err_drain_q && !ld_r_err_hit && !ld_meta_full;
  assign ar_can_load = (!ar_hold_valid_q || m_axi_arready) && !drain_req_i;
  assign ar_if_grant = ar_can_load && ar_if_req;
  assign ar_ld_grant = ar_can_load && !ar_if_req && ar_ld_req;

  assign im2_iss_tap_done = im2_iss_pad_fire ||
                            (ar_ld_grant && (ld0_state_q == LD0_IM2_RUN) && (ld_split_chunk == im2_iss_rem_q));
  assign im2_iss_ready    = !im2_iss_valid_q || im2_iss_tap_done;
  assign im2_s0b_ready    = !im2_s0b_valid_q || im2_iss_ready;
  assign im2_s0a_ready    = !im2_s0a_valid_q || im2_s0b_ready;

  assign m_axi_arvalid = ar_hold_valid_q;
  assign m_axi_arid    = ar_hold_id_q;
  assign m_axi_araddr  = ar_hold_addr_q;
  assign m_axi_arlen   = ar_hold_len_q;

  // Shared R Static Demux by RID[3]
  logic        meta_h_is_pad;
  logic [4:0]  meta_h_foff;
  logic [9:0]  meta_h_chunk;
  logic        meta_h_rstart;
  logic        meta_h_rend;
  logic [15:0] meta_h_l1_base;
  assign {meta_h_is_pad, meta_h_l1_base, meta_h_rend, meta_h_rstart, meta_h_chunk, meta_h_foff} = ld_meta_dout;

  assign r_is_if         = (m_axi_rid[AXI_ID_W-1] == 1'b0);
  assign r_is_ld         = (m_axi_rid[AXI_ID_W-1] == 1'b1);
  assign ld_discard_mode = ld_err_drain_q || drain_req_i;
  assign if_r_accept     = (if_state_q == IF_R);
  assign ld_r_accept     = ld_discard_mode || (!ld_rfifo_full && (ld_meta_cnt_q != '0) && !meta_h_is_pad);
  assign m_axi_rready    = (r_is_if && if_r_accept) || (r_is_ld && ld_r_accept);

  // Meta FIFO pack/unpack (mutually exclusive: ar_ld_grant vs im2_iss_pad_fire)
  logic ld_burst_is_row_end;
  logic im2_burst_is_row_end;
  assign ld_burst_is_row_end  = (ld_split_chunk == ld_row_rem_q);
  assign im2_burst_is_row_end = im2_iss_rend_q && (ld_split_chunk == im2_iss_rem_q);

  assign ld_meta_push = ar_ld_grant || im2_iss_pad_fire;
  always_comb begin
    if (im2_iss_pad_fire) begin
      ld_meta_din = {1'b1, im2_iss_l1_base_q, im2_iss_rend_q, im2_iss_rstart_q,
                     {1'b0, im2_ic_tile_bytes}, 5'd0};
    end else if (ld0_state_q == LD0_IM2_RUN) begin
      ld_meta_din = {1'b0, im2_iss_l1_base_q, im2_burst_is_row_end, im2_iss_rstart_q,
                     ld_split_chunk[9:0], ld_split_foff};
    end else begin
      ld_meta_din = {1'b0, ld_row_l1_base_q[15:0], ld_burst_is_row_end, ld_row_first_burst_q,
                     ld_split_chunk[9:0], ld_split_foff};
    end
  end

  logic        ld_r_in_burst_q;
  logic [9:0]  ld_r_burst_rem_q;
  logic [4:0]  ld_r_bstart;
  logic [5:0]  ld_r_bavail, ld_r_vbytes;
  logic [9:0]  ld_r_rem_cur;
  logic        ld_r_is_rstart, ld_r_is_rend;
  logic [5:0]  ld_pad_vbytes;
  logic        ld_pad_last, ld_pad_is_rstart, ld_pad_is_rend;
  logic [7:0]  ld_im2_pad_byte;
  logic [4:0]  ld_outst_after;
  logic        ar_hold_next_is_ld;

  assign ld_r_hs          = m_axi_rvalid && m_axi_rready && r_is_ld;
  assign ld_r_err_hit     = ld_r_hs && (m_axi_rresp != 2'b00);
  assign ld_r_bstart      = ld_r_in_burst_q ? 5'd0 : meta_h_foff;
  assign ld_r_bavail      = 6'(BEAT_BYTES) - {1'b0, ld_r_bstart};
  assign ld_r_rem_cur     = ld_r_in_burst_q ? ld_r_burst_rem_q : meta_h_chunk;
  assign ld_r_vbytes      = ({4'd0, ld_r_bavail} < ld_r_rem_cur) ? ld_r_bavail : ld_r_rem_cur[5:0];
  assign ld_r_is_rstart   = !ld_r_in_burst_q && meta_h_rstart;
  assign ld_r_is_rend     = m_axi_rlast && meta_h_rend;

  // Synthetic Pad Beat Extraction (when ld_meta_fifo head has is_pad_chunk == 1)
  assign ld_pad_push      = !ld_discard_mode && !ld_rfifo_full && (ld_meta_cnt_q != '0) && meta_h_is_pad;
  assign ld_pad_last      = (ld_r_rem_cur <= 10'(BEAT_BYTES));
  assign ld_pad_vbytes    = ld_pad_last ? ld_r_rem_cur[5:0] : 6'(BEAT_BYTES);
  assign ld_pad_is_rstart = !ld_r_in_burst_q && meta_h_rstart;
  assign ld_pad_is_rend   = ld_pad_last && meta_h_rend;
  assign ld_im2_pad_byte  = ld_cmd_q.zero_pad ? ld_cmd_q.pad_val[7:0] : 8'h00;

  assign ld_outst_after = ld_outst_q
                          + {4'd0, (m_axi_arvalid && m_axi_arready && m_axi_arid[AXI_ID_W-1])}
                          - {4'd0, (m_axi_rvalid && m_axi_rready && m_axi_rlast && r_is_ld)};
  assign ar_hold_next_is_ld = ar_ld_grant ||
                              (!ar_if_grant && ar_hold_valid_q && !m_axi_arready && ar_hold_id_q[AXI_ID_W-1]);

  assign ld_meta_flush = soft_rst_i || ld_discard_mode || ld_r_err_hit;
  assign ld_meta_pop   = ((ld_r_hs && m_axi_rlast && !ld_discard_mode && !meta_h_is_pad && (ld_meta_cnt_q != '0)) ||
                          (ld_pad_push && ld_pad_last)) && !ld_meta_flush;
  assign ld_meta_full  = (ld_meta_cnt_q == (META_AW+1)'(OUTST_CAP));

  generate
    if (1) begin : gen_ld_meta
      logic [META_W-1:0] fifo_mem [0:META_DEPTH-1];
      logic [META_AW-1:0] wptr_q, rptr_q;

      always_ff @(posedge clk_core) begin
        if (ld_meta_push && !ld_meta_flush) begin
          fifo_mem[wptr_q] <= ld_meta_din;
        end
      end

      always_ff @(posedge clk_core or negedge rst_core_n) begin
        if (!rst_core_n) begin
          wptr_q        <= '0;
          rptr_q        <= '0;
          ld_meta_cnt_q <= '0;
        end else if (ld_meta_flush) begin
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

  assign ld_rfifo_flush = soft_rst_i || ld_discard_mode || ld_r_err_hit;
  assign ld_rfifo_push  = (!ld_discard_mode && (ld_meta_cnt_q != '0)) &&
                          ((ld_r_hs && !meta_h_is_pad && (m_axi_rresp == 2'b00)) || ld_pad_push);
  assign ld_rfifo_din   = ld_pad_push
                          ? {{BEAT_BYTES{ld_im2_pad_byte}}, meta_h_l1_base, ld_pad_is_rend, ld_pad_is_rstart, ld_pad_vbytes, 5'd0}
                          : {m_axi_rdata, meta_h_l1_base, ld_r_is_rend, ld_r_is_rstart, ld_r_vbytes, ld_r_bstart};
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

  // Stage 2 state declarations (also shared M0 output stage & Bilinear 192b accum buffer)
  logic [255:0] ld_res_q;
  logic         ld_res_tail_q;
  logic [4:0]   ld_res_tail_cnt_q;
  logic [15:0]  ld_s2_l1_addr_q;

  logic         ld_s2_out_valid_q;
  logic [15:0]  ld_s2_out_addr_q;
  logic [255:0] ld_s2_out_data_q;
  logic [31:0]  ld_s2_out_strb_q;

  logic ld_s2_out_can_push, ld_s2_consume_s1, ld_s1_ready;
  assign ld_s2_out_can_push = !ld_s2_out_valid_q || (ld_is_lut_q ? 1'b1 : l1_ld_wr_ready_i);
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
  logic [7:0]   ld_s2_pad_byte;
  logic         ld_s2_force_pad;

  assign ld_s2_pad_byte  = (ld_cmd_q.opcode == NPU_OP_TMA_LOAD_IM2COL)
                           ? (ld_cmd_q.zero_pad ? ld_cmd_q.pad_val[7:0] : 8'h00)
                           : ld_cmd_q.pad_val[7:0];
  assign ld_s2_force_pad = ld_cmd_q.zero_pad || ld_is_lut_q ||
                           (ld_cmd_q.opcode == NPU_OP_TMA_LOAD_IM2COL);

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

    ld_s2_res_cur       = ld_s1_rstart_q ? 256'd0 : ld_res_q;
    ld_s2_comb[255:0]   = ld_s2_res_cur | ld_s2_fine[255:0];
    ld_s2_comb[511:256] = ld_s2_fine[511:256];
    ld_s2_cur_addr      = ld_s1_rstart_q ? ld_s1_l1_base_q : ld_s2_l1_addr_q;

    ld_s2_tail_src  = ld_res_tail_q ? ld_res_q : ld_s2_comb[255:0];
    ld_s2_tail_cnt  = ld_res_tail_q ? ld_res_tail_cnt_q : ld_s1_sum_b_q[4:0];
    ld_s2_tail_data = ld_s2_tail_src;
    ld_s2_tail_strb = 32'hFFFF_FFFF;
    for (int b = 0; b < 32; b = b + 1) begin
      if (5'(b) >= ld_s2_tail_cnt) begin
        if (ld_s2_force_pad) begin
          ld_s2_tail_data[b*8 +: 8] = ld_s2_pad_byte;
          ld_s2_tail_strb[b]        = 1'b1;
        end else begin
          ld_s2_tail_strb[b]        = 1'b0;
        end
      end
    end
  end

  // Registered M0 L1 Write Output & Dedicated LUT_SRAM Direct-Write Bypass
  assign l1_ld_wr_valid_o = ld_s2_out_valid_q && !ld_is_lut_q && !ld_discard_mode;
  assign l1_ld_wr_addr_o  = ld_s2_out_addr_q;
  assign l1_ld_wr_data_o  = ld_s2_out_data_q;
  assign l1_ld_wr_strb_o  = ld_s2_out_strb_q;

  assign lut_wr_valid     = ld_s2_out_valid_q && ld_is_lut_q && !ld_discard_mode;
  assign lut_wr_addr      = ld_s2_out_addr_q[NPU_LUT_WR_ADDR_W-1:0];
  assign lut_wr_data      = ld_s2_out_data_q;

  // ===========================================================================
  // 2B. TMA_RESIZE Microarchitecture (Restoring Divider + Nearest + Factored 8-Lane Bilinear)
  // ===========================================================================
  assign rsz_in_h       = ld_cmd_q.csr_aux0[47:36];
  assign rsz_in_w       = ld_cmd_q.csr_aux0[35:24];
  assign rsz_out_h      = ld_cmd_q.csr_aux0[23:12];
  assign rsz_out_w      = ld_cmd_q.csr_aux0[11:0];
  assign rsz_y_off      = ld_cmd_q.csr_aux1[47:36];
  assign rsz_x_off      = ld_cmd_q.csr_aux1[35:24];
  assign rsz_c_lines    = ld_cmd_q.csr_aux1[23:12];
  assign rsz_ctrl_rsvd  = ld_cmd_q.csr_aux1[11:2];
  assign rsz_coord_mode = ld_cmd_q.csr_aux1[1];
  assign rsz_layout     = ld_cmd_q.csr_aux1[0];
  assign rsz_scale_h    = ld_cmd_q.resize_scale_hw[31:16];
  assign rsz_scale_w    = ld_cmd_q.resize_scale_hw[15:0];

  logic [11:0] rsz_in_h_m1, rsz_in_w_m1, rsz_out_h_m1, rsz_out_w_m1, rsz_c_lines_m1;
  assign rsz_in_h_m1    = rsz_in_h - 12'd1;
  assign rsz_in_w_m1    = rsz_in_w - 12'd1;
  assign rsz_out_h_m1   = rsz_out_h - 12'd1;
  assign rsz_out_w_m1   = rsz_out_w - 12'd1;
  assign rsz_c_lines_m1 = rsz_c_lines - 12'd1;

  // FP16 scale validation (reject <=0, NaN, Inf, or e==0 && m<=256 -> step_q16 >= 2^32)
  logic rsz_sh_bad_c, rsz_sw_bad_c, rsz_chk0_illegal_c;
  assign rsz_sh_bad_c = rsz_scale_h[15] || (rsz_scale_h[14:10] == 5'd31) ||
                        ((rsz_scale_h[14:10] == 5'd0) && (rsz_scale_h[9:0] <= 10'd256));
  assign rsz_sw_bad_c = rsz_scale_w[15] || (rsz_scale_w[14:10] == 5'd31) ||
                        ((rsz_scale_w[14:10] == 5'd0) && (rsz_scale_w[9:0] <= 10'd256));
  assign rsz_chk0_illegal_c = (rsz_in_h == 12'd0) || (rsz_in_w == 12'd0) ||
                              (rsz_out_h == 12'd0) || (rsz_out_w == 12'd0) || (rsz_c_lines == 12'd0) ||
                              (rsz_ctrl_rsvd != 10'd0) || (rsz_layout != 1'b0) ||
                              (ld_cmd_q.resize_align_corners && rsz_coord_mode) ||
                              (ld_cmd_q.resize_mode && (ld_cmd_q.ld_dtype != NPU_DTYPE_INT8) &&
                               (ld_cmd_q.ld_dtype != NPU_DTYPE_UINT8)) ||
                              rsz_sh_bad_c || rsz_sw_bad_c;

  // OOB & non-overlap pre-check registers (using shared mul0/mul1)
  logic [16:0] rsz_src_lines_q, rsz_dst_lines_q;
  logic        rsz_src_ovf_q, rsz_dst_ovf_q;

  logic        rsz_src_pix_ovf_c, rsz_dst_pix_ovf_c;
  assign rsz_src_pix_ovf_c = (rsz_src_pix_q > 24'(L1_MAX_LINES));
  assign rsz_dst_pix_ovf_c = (rsz_dst_pix_q > 24'(L1_MAX_LINES));

  logic [17:0] rsz_src_end_c, rsz_dst_end_c;
  logic        rsz_oob_c, rsz_overlap_c;
  assign rsz_src_end_c = {2'b0, ld_cmd_q.src0_val} + {1'b0, rsz_src_lines_q};
  assign rsz_dst_end_c = {2'b0, ld_cmd_q.l1_dst}   + {1'b0, rsz_dst_lines_q};
  assign rsz_oob_c     = rsz_src_ovf_q || rsz_dst_ovf_q ||
                         (ld_cmd_q.src0_val >= 16'(L1_MAX_LINES)) ||
                         (ld_cmd_q.l1_dst   >= 16'(L1_MAX_LINES)) ||
                         (rsz_src_end_c > 18'(L1_MAX_LINES)) ||
                         (rsz_dst_end_c > 18'(L1_MAX_LINES));
  assign rsz_overlap_c = ({1'b0, ld_cmd_q.src0_val} < rsz_dst_end_c[16:0]) &&
                         ({1'b0, ld_cmd_q.l1_dst}   < rsz_src_end_c[16:0]);

  // Multi-Cycle Restoring Divider (single 12-bit subtractor; m==0 1-cycle fast path)
  logic        rsz_div_axis_q;   // 0: scale_h -> step_y, 1: scale_w -> step_x
  logic [10:0] rsz_div_d_q;
  logic [11:0] rsz_div_rem_q;
  logic [31:0] rsz_div_quot_q;
  logic [5:0]  rsz_div_cnt_q;

  logic [4:0]  rsz_div_e_c;
  logic [9:0]  rsz_div_m_c;
  logic [12:0] rsz_div_diff_c;
  assign rsz_div_e_c    = rsz_div_axis_q ? rsz_scale_w[14:10] : rsz_scale_h[14:10];
  assign rsz_div_m_c    = rsz_div_axis_q ? rsz_scale_w[9:0]   : rsz_scale_h[9:0];
  assign rsz_div_diff_c = {1'b0, rsz_div_rem_q[10:0], 1'b0} - {2'b0, rsz_div_d_q};

  // Rolling 48-bit Q31.16 Coordinate Registers (signed [47:0])
  logic [27:0]        rsz_p_lo_q, rsz_p_hi_q;
  logic signed [47:0] rsz_y_bias_q, rsz_x_bias_q;
  logic signed [47:0] rsz_uy_q, rsz_ux_q, rsz_ux_init_q;
  logic [11:0]        rsz_y_loc_q, rsz_x_loc_q;
  logic [15:0]        rsz_dst_addr_q;

  // Per-Pixel Neighbor Coords, Q0.8 Weights & L1 Addresses
  logic [8:0]         rsz_wy_q, rsz_wx_q;
  logic               rsz_same_y_q, rsz_same_x_q;
  logic [15:0]        rsz_addr00_q, rsz_addr01_q, rsz_addr10_q, rsz_addr11_q;

  // Combinational Pixel Prep 0 (Clamp Q31.16 & Q0.8 RNE weights)
  logic signed [47:0] rsz_max_uy_c, rsz_max_ux_c;
  logic [27:0]        rsz_uy_cl_c, rsz_ux_cl_c;
  logic [11:0]        rsz_y0_c, rsz_y1_c, rsz_x0_c, rsz_x1_c;
  logic [8:0]         rsz_wy_c, rsz_wx_c;
  logic               rsz_wy_inc_c, rsz_wx_inc_c;

  always_comb begin
    rsz_max_uy_c = signed'({20'd0, rsz_in_h_m1, 16'd0});
    rsz_max_ux_c = signed'({20'd0, rsz_in_w_m1, 16'd0});

    if (rsz_uy_q < 48'sd0)              rsz_uy_cl_c = 28'd0;
    else if (rsz_uy_q > rsz_max_uy_c)   rsz_uy_cl_c = {rsz_in_h_m1, 16'd0};
    else                                rsz_uy_cl_c = rsz_uy_q[27:0];

    if (rsz_ux_q < 48'sd0)              rsz_ux_cl_c = 28'd0;
    else if (rsz_ux_q > rsz_max_ux_c)   rsz_ux_cl_c = {rsz_in_w_m1, 16'd0};
    else                                rsz_ux_cl_c = rsz_ux_q[27:0];

    rsz_y0_c = rsz_uy_cl_c[27:16];
    rsz_y1_c = (rsz_y0_c == rsz_in_h_m1) ? rsz_y0_c : (rsz_y0_c + 12'd1);
    rsz_x0_c = rsz_ux_cl_c[27:16];
    rsz_x1_c = (rsz_x0_c == rsz_in_w_m1) ? rsz_x0_c : (rsz_x0_c + 12'd1);

    rsz_wy_inc_c = (rsz_uy_cl_c[7:0] > 8'h80) || ((rsz_uy_cl_c[7:0] == 8'h80) && rsz_uy_cl_c[8]);
    rsz_wx_inc_c = (rsz_ux_cl_c[7:0] > 8'h80) || ((rsz_ux_cl_c[7:0] == 8'h80) && rsz_ux_cl_c[8]);
    rsz_wy_c     = {1'b0, rsz_uy_cl_c[15:8]} + {8'd0, rsz_wy_inc_c};
    rsz_wx_c     = {1'b0, rsz_ux_cl_c[15:8]} + {8'd0, rsz_wx_inc_c};
  end

  // Combinational Pixel Prep 1 (L1 corner addresses via shared mul0/mul1)
  logic [15:0] rsz_row0_base_c, rsz_row1_base_c, rsz_col0_off_c, rsz_col1_off_c;
  assign rsz_row0_base_c = ld_cmd_q.src0_val + mul0_p[15:0];
  assign rsz_row1_base_c = rsz_same_y_q ? rsz_row0_base_c : (rsz_row0_base_c + rsz_in_row_stride_q[15:0]);
  assign rsz_col0_off_c  = mul1_p[15:0];
  assign rsz_col1_off_c  = rsz_same_x_q ? rsz_col0_off_c  : (rsz_col0_off_c + {4'd0, rsz_c_lines});

  // Nearest Mode Streaming (reuses rsz_rd_p00_q & rsz_rd_p01_q as 2 data-only skid slots -> II=1)
  logic [11:0]  rsz_near_rd_rem_q;
  logic [11:0]  rsz_near_wr_rem_q;
  logic [15:0]  rsz_near_src_addr_q;
  logic         rsz_skid0_valid_q, rsz_skid1_valid_q;
  logic         rsz_m1_inflight_q;
  logic [1:0]   rsz_m1_inflight_corner_q;

  // Bilinear Mode Overlapped M1 4-Corner Reader + Factored 8-Lane 3-Stage SIMD Engine
  // Algebraic identity (100% bit-exact):
  //   A = 256*p00 + wx*(p01 - p00),  B = 256*p10 + wx*(p11 - p10)
  //   S = 256*A   + wy*(B   - A)   === w00*p00 + w01*p01 + w10*p10 + w11*p11
  logic         rsz_rd_active_q;
  logic         rsz_rd_buf_full_q;
  logic         rsz_rd_req_done_q;
  logic [11:0]  rsz_rd_l_q;
  logic [1:0]   rsz_rd_corner_q;
  logic [255:0] rsz_rd_p00_q, rsz_rd_p01_q, rsz_rd_p10_q, rsz_rd_p11_q;

  logic         rsz_bi_busy_q;
  logic [1:0]   rsz_bi_chunk_q;
  logic [255:0] rsz_bi_p00_q, rsz_bi_p01_q, rsz_bi_p10_q, rsz_bi_p11_q;

  // Packed pipeline vectors (ZERO Yosys Replacing memory warnings!)
  logic               rsz_bi_s1a_valid_q;
  logic [1:0]         rsz_bi_s1a_chunk_q;
  logic [8*18-1:0]    rsz_bi_s1a_a_q;
  logic [8*18-1:0]    rsz_bi_s1a_b_q;

  logic               rsz_bi_s1b_valid_q;
  logic [1:0]         rsz_bi_s1b_chunk_q;
  logic [8*27-1:0]    rsz_bi_s1b_sum_q;

  // Factored 8-Lane Bilinear Comb: Stage B1a (horiz), Stage B1b (vert), Stage B2 (sym RNE >> 16)
  logic [8*18-1:0]    rsz_bi_s1a_a_c;
  logic [8*18-1:0]    rsz_bi_s1a_b_c;
  logic [8*27-1:0]    rsz_bi_s1b_sum_c;
  logic [63:0]        rsz_bi_s2_bytes_c;

  always_comb begin
    for (int k = 0; k < 8; k = k + 1) begin
      logic [7:0]         b00, b01, b10, b11;
      logic signed [8:0]  p00_s, p01_s, p10_s, p11_s;
      logic signed [9:0]  dx0, dx1, wx_s, wy_s;
      logic signed [17:0] px0, px1, a_s18, b_s18;
      logic signed [17:0] a_reg, b_reg, dy;
      logic signed [26:0] py, s_s27;
      logic signed [26:0] s_val;
      logic               s_neg;
      logic [26:0]        abs_s;
      logic [10:0]        q_mag, q_rnd;
      logic [15:0]        rem16;
      logic               rnd_inc;
      logic signed [11:0] val_s;
      logic [7:0]         out_b;

      // Stage B1a: Horizontal lerp (2x 10b*10b per lane; range [-65280,+65280] fits signed [17:0])
      b00 = rsz_bi_p00_q[(rsz_bi_chunk_q * 64) + (k * 8) +: 8];
      b01 = rsz_bi_p01_q[(rsz_bi_chunk_q * 64) + (k * 8) +: 8];
      b10 = rsz_bi_p10_q[(rsz_bi_chunk_q * 64) + (k * 8) +: 8];
      b11 = rsz_bi_p11_q[(rsz_bi_chunk_q * 64) + (k * 8) +: 8];

      if (ld_cmd_q.ld_dtype == NPU_DTYPE_UINT8) begin
        p00_s = signed'({1'b0, b00});
        p01_s = signed'({1'b0, b01});
        p10_s = signed'({1'b0, b10});
        p11_s = signed'({1'b0, b11});
      end else begin
        p00_s = signed'({b00[7], b00});
        p01_s = signed'({b01[7], b01});
        p10_s = signed'({b10[7], b10});
        p11_s = signed'({b11[7], b11});
      end

      dx0   = signed'({p01_s[8], p01_s}) - signed'({p00_s[8], p00_s});
      dx1   = signed'({p11_s[8], p11_s}) - signed'({p10_s[8], p10_s});
      wx_s  = signed'({1'b0, rsz_wx_q});
      px0   = signed'({{8{dx0[9]}}, dx0}) * signed'({{8{wx_s[9]}}, wx_s});
      px1   = signed'({{8{dx1[9]}}, dx1}) * signed'({{8{wx_s[9]}}, wx_s});
      a_s18 = signed'({p00_s[8], p00_s, 8'd0}) + px0;
      b_s18 = signed'({p10_s[8], p10_s, 8'd0}) + px1;
      rsz_bi_s1a_a_c[k*18 +: 18] = a_s18;
      rsz_bi_s1a_b_c[k*18 +: 18] = b_s18;

      // Stage B1b: Vertical lerp (1x 18b*10b per lane; range [-16.7M,+16.7M] fits signed [26:0])
      a_reg = signed'(rsz_bi_s1a_a_q[k*18 +: 18]);
      b_reg = signed'(rsz_bi_s1a_b_q[k*18 +: 18]);
      dy    = b_reg - a_reg;
      wy_s  = signed'({1'b0, rsz_wy_q});
      py    = signed'({{9{dy[17]}}, dy}) * signed'({{17{wy_s[9]}}, wy_s});
      s_s27 = signed'({a_reg[17], a_reg, 8'd0}) + py;
      rsz_bi_s1b_sum_c[k*27 +: 27] = s_s27;

      // Stage B2: Symmetric RNE >> 16 + saturate INT8 / UINT8
      s_val   = signed'(rsz_bi_s1b_sum_q[k*27 +: 27]);
      s_neg   = s_val[26];
      abs_s   = s_neg ? unsigned'(-s_val) : unsigned'(s_val);
      q_mag   = abs_s[26:16];
      rem16   = abs_s[15:0];
      rnd_inc = (rem16 > 16'h8000) || ((rem16 == 16'h8000) && q_mag[0]);
      q_rnd   = q_mag + {10'd0, rnd_inc};
      val_s   = s_neg ? -signed'({1'b0, q_rnd}) : signed'({1'b0, q_rnd});

      if (ld_cmd_q.ld_dtype == NPU_DTYPE_UINT8) begin
        if (val_s < 12'sd0)         out_b = 8'd0;
        else if (val_s > 12'sd255)  out_b = 8'd255;
        else                        out_b = val_s[7:0];
      end else begin
        if (val_s < -12'sd128)      out_b = 8'h80;
        else if (val_s > 12'sd127)  out_b = 8'h7F;
        else                        out_b = val_s[7:0];
      end
      rsz_bi_s2_bytes_c[k*8 +: 8] = out_b;
    end
  end

  logic rsz_bi_s1b_ready, rsz_bi_s1a_ready, rsz_bi_handoff;
  assign rsz_bi_s1b_ready = !rsz_bi_s1b_valid_q || (rsz_bi_s1b_chunk_q != 2'd3) || ld_s2_out_can_push;
  assign rsz_bi_s1a_ready = !rsz_bi_s1a_valid_q || rsz_bi_s1b_ready;
  assign rsz_bi_handoff   = rsz_rd_buf_full_q &&
                            (!rsz_bi_busy_q || (rsz_bi_s1a_ready && (rsz_bi_chunk_q == 2'd3)));

  // Resize Port M1 Request Generation
  logic        rsz_near_can_rd;
  logic        rsz_m1_req_valid;
  logic [15:0] rsz_m1_req_addr;
  logic [15:0] rsz_bi_corner_base_c;

  assign rsz_near_can_rd = !rsz_skid1_valid_q && !(rsz_skid0_valid_q && rsz_m1_inflight_q);
  always_comb begin
    case (rsz_rd_corner_q)
      2'd0: rsz_bi_corner_base_c = rsz_addr00_q;
      2'd1: rsz_bi_corner_base_c = rsz_addr01_q;
      2'd2: rsz_bi_corner_base_c = rsz_addr10_q;
      2'd3: rsz_bi_corner_base_c = rsz_addr11_q;
    endcase

    if (ld0_state_q == LD0_RSZ_NEAR_RUN) begin
      rsz_m1_req_valid = (rsz_near_rd_rem_q != 12'd0) && rsz_near_can_rd && !drain_req_i;
      rsz_m1_req_addr  = rsz_near_src_addr_q;
    end else if (ld0_state_q == LD0_RSZ_BI_RUN) begin
      rsz_m1_req_valid = rsz_rd_active_q && !rsz_rd_buf_full_q && !rsz_rd_req_done_q && !drain_req_i;
      rsz_m1_req_addr  = rsz_bi_corner_base_c + {4'd0, rsz_rd_l_q};
    end else begin
      rsz_m1_req_valid = 1'b0;
      rsz_m1_req_addr  = 16'd0;
    end
  end

  logic rsz_mode_active_c;
  assign rsz_mode_active_c = (ld0_state_q >= LD0_RSZ_CHK0) && (ld0_state_q <= LD0_RSZ_DRAIN);

  // ===========================================================================
  // 3. TMA_ST Streaming Writeback (OPT-I2-03) & TMA_COPY_L1 (Pipe 1)
  //    + Internal 2:1 RR Port M1 Shared Arbiter (TMA_ST/COPY_L1 vs TMA_RESIZE)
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

  logic st_m1_req_valid;
  logic m1_c0_req_valid;
  logic [15:0] m1_c0_req_addr;

  assign st_m1_req_valid = (st_mode_q == STM_ST_RUN) && st_pf_active_q && st_pfifo_can_req &&
                           !drain_req_i && !st_err_latched_q;
  assign m1_c0_req_valid = st_m1_req_valid ||
                           ((st_mode_q == STM_CP_RD_REQ) && !cp_oob_c && !drain_req_i);
  assign m1_c0_req_addr  = (st_mode_q == STM_CP_RD_REQ) ? cp_src_addr_q[15:0] : st_pf_l1_addr_q;

  // ---------------------------------------------------------------------------
  // Internal 2:1 Round-Robin Port M1 Arbiter (Client 0: ST/COPY_L1, Client 1: RESIZE)
  // Strict AMBA stability under backpressure & drain_req_i (§3.2.6, §3.3.1, §5.2.3)
  // ---------------------------------------------------------------------------
  logic        m1_rr_prio_q;
  logic        m1_lock_valid_q;
  logic        m1_lock_is_resize_q;
  logic [15:0] m1_lock_addr_q;
  logic        m1_rsp_valid_q;
  logic        m1_rsp_is_resize_q;
  logic        m1_rsp_discard_q;

  logic        m1_out_valid;
  logic        m1_sel_is_resize;
  logic [15:0] m1_out_addr;
  logic        m1_hs;
  logic        m1_c0_grant, m1_c1_grant;
  logic        m1_rd_rvalid_c0, m1_rd_rvalid_c1;

  always_comb begin
    if (m1_lock_valid_q) begin
      m1_out_valid     = 1'b1;
      m1_sel_is_resize = m1_lock_is_resize_q;
      m1_out_addr      = m1_lock_addr_q;
    end else if (drain_req_i) begin
      m1_out_valid     = 1'b0;
      m1_sel_is_resize = 1'b0;
      m1_out_addr      = 16'd0;
    end else if (m1_c0_req_valid && rsz_m1_req_valid) begin
      m1_out_valid     = 1'b1;
      m1_sel_is_resize = m1_rr_prio_q;
      m1_out_addr      = m1_rr_prio_q ? rsz_m1_req_addr : m1_c0_req_addr;
    end else if (rsz_m1_req_valid) begin
      m1_out_valid     = 1'b1;
      m1_sel_is_resize = 1'b1;
      m1_out_addr      = rsz_m1_req_addr;
    end else if (m1_c0_req_valid) begin
      m1_out_valid     = 1'b1;
      m1_sel_is_resize = 1'b0;
      m1_out_addr      = m1_c0_req_addr;
    end else begin
      m1_out_valid     = 1'b0;
      m1_sel_is_resize = 1'b0;
      m1_out_addr      = 16'd0;
    end
  end

  assign l1_st_rd_valid_o = m1_out_valid;
  assign l1_st_rd_addr_o  = m1_out_addr;
  assign m1_hs            = l1_st_rd_valid_o && l1_st_rd_ready_i;
  assign m1_c0_grant      = m1_hs && !m1_sel_is_resize && !drain_req_i;
  assign m1_c1_grant      = m1_hs &&  m1_sel_is_resize && !drain_req_i;

  assign m1_rd_rvalid_c0  = l1_st_rd_rvalid_i && m1_rsp_valid_q && !m1_rsp_is_resize_q && !m1_rsp_discard_q && !drain_req_i;
  assign m1_rd_rvalid_c1  = l1_st_rd_rvalid_i && m1_rsp_valid_q &&  m1_rsp_is_resize_q && !m1_rsp_discard_q && !drain_req_i;

  assign st_pfifo_push    = (st_mode_q == STM_ST_RUN) && m1_rd_inflight_q && m1_rd_rvalid_c0 && !st_err_latched_q;
  assign st_pfifo_din     = {l1_st_rd_rdata_i, m1_rd_vbytes_q, m1_rd_rstart_q};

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
  logic [6:0]            st_ring_occ_q;
  logic [5:0]            st_ring_rd_ptr_q;
  logic                  st_ring_wr_half_q;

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

  // Pipe 0 / Pipe 1 Status & Global In-Flight / Fault Aggregation
  logic ld_pipe_active;
  assign ld_pipe_active = (ld0_state_q != LD0_IDLE) || (ld_outst_q != 5'd0) ||
                          (ar_hold_valid_q && ar_hold_id_q[AXI_ID_W-1]) ||
                          (ld_meta_cnt_q != '0) || !ld_rfifo_empty ||
                          ld_s1_valid_q || ld_res_tail_q || ld_s2_out_valid_q ||
                          ld_err_drain_q ||
                          (m1_lock_valid_q && m1_lock_is_resize_q) ||
                          (m1_rsp_valid_q && m1_rsp_is_resize_q);
  assign cmd_ld_ready_o = !ld_pipe_active && !drain_req_i;
  assign pipe_busy_ld_o = ld_pipe_active;
  assign pipe_idle_ld_o = !ld_pipe_active;

  logic st_pipe_active;
  assign st_pipe_active = (st_mode_q != STM_IDLE) || st_pf_active_q || m1_rd_inflight_q ||
                          st_tx_active_q || st_tx_in_burst_q || st_s1_valid_q ||
                          !w_out_empty || aw_hold_valid_q || (wr_outst_q != 5'd0) ||
                          (m1_lock_valid_q && !m1_lock_is_resize_q) ||
                          (m1_rsp_valid_q && !m1_rsp_is_resize_q);
  assign cmd_st_ready_o = !st_pipe_active && !drain_req_i;
  assign pipe_busy_st_o = st_pipe_active;
  assign pipe_idle_st_o = !st_pipe_active;

  assign axi_inflight_any_o = (if_outst_q != 2'd0) || (ld_outst_q != 5'd0) || (wr_outst_q != 5'd0) ||
                              ar_hold_valid_q || aw_hold_valid_q || !w_out_empty;

  assign tma_illegal_insn_o = ld_fault_illegal_q;
  assign tma_l1_oob_o       = ld_fault_oob_q || st_fault_oob_q;
  assign fault_valid_o      = ld_fault_oob_q || ld_fault_axi_q || ld_fault_illegal_q ||
                              st_fault_oob_q || st_fault_axi_q;
  assign fault_irq_mask_o   = ({7{ld_fault_illegal_q}}               & (7'd1 << IRQ_BIT_ILLEGAL_INSN)) |
                              ({7{ld_fault_oob_q || st_fault_oob_q}} & (7'd1 << IRQ_BIT_L1_OOB)) |
                              ({7{ld_fault_axi_q || st_fault_axi_q}} & (7'd1 << IRQ_BIT_AXI_BUS_ERR));

  // Helper combinational values for TMA_LOAD_2D (L1 & LUT_SRAM) and TMA_STORE_2D OOB checks
  logic [15:0] st_init_lines_c;
  logic [16:0] ld_oob_lim_c, st_oob_lim_c;
  logic        ld_row0_oob_c, st_row0_oob_c;
  logic [15:0] ld_lut_end_line_c;
  logic        ld_lut_oob_c;

  assign ld_init_lines_c     = 16'(({1'b0, ld_cmd_q.row_bytes} + 17'd31) >> 5);
  assign ld_oob_lim_c        = 17'(L1_MAX_LINES) - {1'b0, ld_init_lines_c};
  assign ld_row0_oob_c       = ({1'b0, ld_init_lines_c} > 17'(L1_MAX_LINES)) ||
                               ({1'b0, ld_cmd_q.l1_dst} > ld_oob_lim_c);

  assign ld_lut_eff_stride_c = (ld_cmd_q.l1_stride_lines != 16'd0) ? ld_cmd_q.l1_stride_lines : ld_init_lines_c;
  assign ld_lut_end_line_c   = {9'd0, ld_cmd_q.l1_dst[6:0]} + mul0_p[15:0] + {8'd0, ld_init_lines_c[7:0]};
  assign ld_lut_oob_c        = (ld_cmd_q.l1_dst > NPU_ADDR_LUT_SRAM_END) ||
                               (ld_cmd_q.rows > 16'(NPU_LUT_SRAM_LINES)) ||
                               (ld_init_lines_c > 16'(NPU_LUT_SRAM_LINES)) ||
                               ((ld_cmd_q.rows > 16'd1) && (ld_lut_eff_stride_c > 16'(NPU_LUT_SRAM_LINES))) ||
                               (ld_lut_end_line_c > 16'(NPU_LUT_SRAM_LINES));

  assign st_init_lines_c = 16'(({1'b0, st_cmd_q.row_bytes} + 17'd31) >> 5);
  assign st_oob_lim_c    = 17'(L1_MAX_LINES) - {1'b0, st_init_lines_c};
  assign st_row0_oob_c   = ({1'b0, st_init_lines_c} > 17'(L1_MAX_LINES)) ||
                           ({1'b0, st_cmd_q.l1_src} > st_oob_lim_c);

  logic [5:0] st_pf_take_b_c;
  assign st_pf_take_b_c = (st_pf_row_rem_b_q < 16'd32) ? st_pf_row_rem_b_q[5:0] : 6'd32;

  logic _unused_ok;
  assign _unused_ok = &{1'b0, m_axi_bid, m_axi_rid[AXI_ID_W-2:0], if_split_foff[2:0],
                        ld_split_chunk[15:10], st_split_chunk[15:10],
                        cmd_ld_i.hdr, cmd_ld_i.pad_val[15:8],
                        ld_cmd_q.hdr, ld_cmd_q.pad_val[15:8],
                        mul0_p[31:28], mul1_p[31:28],
                        im2_pad_bot, im2_pad_right, im2_cur_ih_c[23:14], im2_cur_iw_c[23:14],
                        rsz_in_row_stride_q[23:16], rsz_src_pix_q[23:15], rsz_dst_pix_q[23:15],
                        rsz_src_end_c[17], rsz_dst_end_c[17], rsz_div_rem_q[11], rsz_div_diff_c[11:0],
                        cmd_st_i.hdr, st_cmd_q.hdr, st_cmd_q.opcode, st_cmd_q.l1_dst,
                        st_ring_end_ptr[4:0]};

  // ===========================================================================
  // 4. Non-Reset Datapath Pipeline Registers (0 X-leak to control lines)
  // ===========================================================================
  always_ff @(posedge clk_core) begin
    // IM2COL datapath
    if (ld0_state_q == LD0_IM2_CHK0) begin
      im2_k_taps_q      <= mul0_p[8:0];
      im2_oh_init_q     <= {6'd0, im2_oh_start} + {1'b0, ld_cmd_q.src0_val};
      im2_base_ic_q     <= ld_cmd_q.ext_addr + {32'd0, ld_cmd_q.src1_val};
      im2_iw_col_init_q <= signed'({8'd0, mul1_p[15:0]}) - signed'({20'd0, im2_pad_left});
    end
    if (ld0_state_q == LD0_IM2_CHK1) begin
      im2_eff_stride_q  <= im2_eff_stride_c;
      im2_min_stride_q  <= im2_min_stride_c;
      im2_num_rows_m1_q <= ld_cmd_q.im2col_out_layout
                           ? (im2_taps_x_pix_c - 16'd1)
                           : {9'd0, im2_out_pix_m1};
    end
    if (ld0_state_q == LD0_IM2_CHK2) begin
      im2_tot_lines_q   <= mul0_p[27:0] + {12'd0, im2_min_stride_q};
      im2_mul_ovf_q     <= im2_chk2_mul_ovf_c;
      im2_ih_row_init_q <= signed'({3'd0, mul1_p[20:0]}) +
                           signed'({3'd0, (im2_oh_init_q[16] ? im2_sh : 5'd0), 16'd0}) -
                           signed'({20'd0, im2_pad_top});
    end

    if (ld0_state_q == LD0_IM2_RUN) begin
      if (im2_s0a_ready && im2_gen_active_q) begin
        im2_s0a_is_pad_q  <= im2_cur_is_pad_c;
        im2_s0a_pix_idx_q <= im2_cur_pix_idx_c;
        im2_s0a_rstart_q  <= im2_cur_rstart_c;
        im2_s0a_rend_q    <= im2_cur_rend_c;
        im2_s0a_l1_base_q <= im2_cur_l1_base_q;
      end
      if (im2_s0b_ready && im2_s0a_valid_q) begin
        im2_s0b_is_pad_q  <= im2_s0a_is_pad_q;
        im2_s0b_prod_lo_q <= mul0_p[27:0];
        im2_s0b_prod_hi_q <= mul1_p[27:0];
        im2_s0b_rstart_q  <= im2_s0a_rstart_q;
        im2_s0b_rend_q    <= im2_s0a_rend_q;
        im2_s0b_l1_base_q <= im2_s0a_l1_base_q;
      end
      if (im2_iss_ready && im2_s0b_valid_q) begin
        im2_iss_is_pad_q  <= im2_s0b_is_pad_q;
        im2_iss_addr_q    <= im2_base_ic_q + {6'd0, im2_s0b_prod_hi_q, 14'd0} + {20'd0, im2_s0b_prod_lo_q};
        im2_iss_rem_q     <= {7'd0, im2_ic_tile_bytes};
        im2_iss_rstart_q  <= im2_s0b_rstart_q;
        im2_iss_rend_q    <= im2_s0b_rend_q;
        im2_iss_l1_base_q <= im2_s0b_l1_base_q;
      end else if (ar_ld_grant && (ld_split_chunk != im2_iss_rem_q)) begin
        im2_iss_addr_q    <= im2_iss_addr_q + AXI_ADDR_W'(ld_split_chunk[9:0]);
        im2_iss_rem_q     <= im2_iss_rem_q - ld_split_chunk;
        im2_iss_rstart_q  <= 1'b0;
      end
    end

    // RESIZE setup datapath (using shared mul0 / mul1)
    if (ld0_state_q == LD0_RSZ_CHK0) begin
      rsz_src_pix_q <= mul0_p[23:0];
      rsz_dst_pix_q <= mul1_p[23:0];
    end
    if (ld0_state_q == LD0_RSZ_CHK1) begin
      rsz_in_row_stride_q <= mul0_p[23:0];
    end
    if (ld0_state_q == LD0_RSZ_CHK2) begin
      rsz_src_lines_q <= mul0_p[16:0];
      rsz_dst_lines_q <= mul1_p[16:0];
      rsz_src_ovf_q   <= rsz_src_pix_ovf_c || (mul0_p[26:0] > 27'(L1_MAX_LINES));
      rsz_dst_ovf_q   <= rsz_dst_pix_ovf_c || (mul1_p[26:0] > 27'(L1_MAX_LINES));
    end
    if (ld0_state_q == LD0_RSZ_INIT0) begin
      rsz_p_lo_q   <= mul0_p[27:0];
      rsz_p_hi_q   <= mul1_p[27:0];
      rsz_y_bias_q <= (!ld_cmd_q.resize_align_corners && rsz_coord_mode)
                      ? (signed'({17'd0, rsz_step_y_q[31:1]}) - 48'sd32768) : 48'sd0;
      rsz_x_bias_q <= (!ld_cmd_q.resize_align_corners && rsz_coord_mode)
                      ? (signed'({17'd0, rsz_step_x_q[31:1]}) - 48'sd32768) : 48'sd0;
    end
    if (ld0_state_q == LD0_RSZ_INIT1) begin
      rsz_p_lo_q <= mul0_p[27:0];
      rsz_p_hi_q <= mul1_p[27:0];
    end
    if (ld0_state_q == LD0_RSZ_PIX_PREP0) begin
      rsz_y0_q     <= rsz_y0_c;
      rsz_x0_q     <= rsz_x0_c;
      rsz_wy_q     <= rsz_wy_c;
      rsz_wx_q     <= rsz_wx_c;
      rsz_same_y_q <= (rsz_y1_c == rsz_y0_c);
      rsz_same_x_q <= (rsz_x1_c == rsz_x0_c);
    end
    if (ld0_state_q == LD0_RSZ_PIX_PREP1) begin
      rsz_addr00_q <= rsz_row0_base_c + rsz_col0_off_c;
      rsz_addr01_q <= rsz_row0_base_c + rsz_col1_off_c;
      rsz_addr10_q <= rsz_row1_base_c + rsz_col0_off_c;
      rsz_addr11_q <= rsz_row1_base_c + rsz_col1_off_c;
    end

    // Nearest skid data registers (shared with rsz_rd_p00_q / rsz_rd_p01_q)
    if (ld0_state_q == LD0_RSZ_NEAR_RUN) begin
      if (ld_s2_out_can_push) begin
        if (rsz_skid0_valid_q) begin
          if (rsz_skid1_valid_q) begin
            rsz_rd_p00_q <= rsz_rd_p01_q;
            if (m1_rd_rvalid_c1) rsz_rd_p01_q <= l1_st_rd_rdata_i;
          end else if (m1_rd_rvalid_c1) begin
            rsz_rd_p00_q <= l1_st_rd_rdata_i;
          end
        end
      end else if (m1_rd_rvalid_c1) begin
        if (!rsz_skid0_valid_q) rsz_rd_p00_q <= l1_st_rd_rdata_i;
        else                    rsz_rd_p01_q <= l1_st_rd_rdata_i;
      end
    end

    // Bilinear corner fetch & Factored 8-Lane 3-Stage SIMD datapath registers
    if (ld0_state_q == LD0_RSZ_BI_RUN) begin
      if (m1_rd_rvalid_c1 && rsz_m1_inflight_q) begin
        case (rsz_m1_inflight_corner_q)
          2'd0: begin
            rsz_rd_p00_q <= l1_st_rd_rdata_i;
            if (rsz_same_x_q) rsz_rd_p01_q <= l1_st_rd_rdata_i;
            if (rsz_same_y_q) rsz_rd_p10_q <= l1_st_rd_rdata_i;
            if (rsz_same_x_q && rsz_same_y_q) rsz_rd_p11_q <= l1_st_rd_rdata_i;
          end
          2'd1: begin
            rsz_rd_p01_q <= l1_st_rd_rdata_i;
            if (rsz_same_y_q) rsz_rd_p11_q <= l1_st_rd_rdata_i;
          end
          2'd2: begin
            rsz_rd_p10_q <= l1_st_rd_rdata_i;
            if (rsz_same_x_q) rsz_rd_p11_q <= l1_st_rd_rdata_i;
          end
          2'd3: begin
            rsz_rd_p11_q <= l1_st_rd_rdata_i;
          end
        endcase
      end

      if (rsz_bi_handoff) begin
        rsz_bi_p00_q <= rsz_rd_p00_q;
        rsz_bi_p01_q <= rsz_rd_p01_q;
        rsz_bi_p10_q <= rsz_rd_p10_q;
        rsz_bi_p11_q <= rsz_rd_p11_q;
      end

      if (rsz_bi_busy_q && rsz_bi_s1a_ready) begin
        rsz_bi_s1a_a_q <= rsz_bi_s1a_a_c;
        rsz_bi_s1a_b_q <= rsz_bi_s1a_b_c;
      end

      if (rsz_bi_s1a_valid_q && rsz_bi_s1b_ready) begin
        rsz_bi_s1b_sum_q <= rsz_bi_s1b_sum_c;
      end
    end
  end

  // ===========================================================================
  // 5. Main Sequential Control Logic (FSMs + Control/Handshake Registers)
  // ===========================================================================
  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      // IFETCH
      if_state_q               <= IF_IDLE;
      if_addr_q                <= '0;
      if_rem_bytes_q           <= 16'd0;
      if_chunk_bytes_q         <= 16'd0;
      if_beat_q                <= '0;
      if_word_idx_q            <= 3'd0;
      if_word_cnt_q            <= 3'd0;
      if_beat_last_q           <= 1'b0;
      if_err_q                 <= 1'b0;

      // AR & Split Read Outstanding
      ar_hold_valid_q          <= 1'b0;
      ar_hold_id_q             <= '0;
      ar_hold_addr_q           <= '0;
      ar_hold_len_q            <= 8'd0;
      if_outst_q               <= 2'd0;
      ld_outst_q               <= 5'd0;

      // Pipe 0 (TMA_LD / LUT_SRAM / IM2COL / RESIZE)
      ld0_state_q              <= LD0_IDLE;
      ld_cmd_q                 <= '0;
      ld_is_lut_q              <= 1'b0;
      ld_eff_l1_stride_q       <= 16'd0;
      ld_row_q                 <= 16'd0;
      ld_oob_lim_q             <= 17'd0;
      ld_cur_addr_q            <= '0;
      ld_next_row_ext_q        <= '0;
      ld_row_l1_base_q         <= 16'd0;
      ld_next_row_l1_q         <= 17'd0;
      ld_row_rem_q             <= 16'd0;
      ld_row_first_burst_q     <= 1'b0;
      ld_err_drain_q           <= 1'b0;
      ld_fault_oob_q           <= 1'b0;
      ld_fault_axi_q           <= 1'b0;
      ld_fault_illegal_q       <= 1'b0;
      ld_r_in_burst_q          <= 1'b0;
      ld_r_burst_rem_q         <= 10'd0;

      im2_gen_active_q         <= 1'b0;
      im2_pix_q                <= 7'd0;
      im2_r_q                  <= 4'd0;
      im2_s_q                  <= 4'd0;
      im2_r_off_q              <= 8'd0;
      im2_s_off_q              <= 8'd0;
      im2_ow_q                 <= 11'd0;
      im2_ih_row_q             <= 24'sd0;
      im2_iw_col_q             <= 24'sd0;
      im2_cur_l1_base_q        <= 16'd0;
      im2_s0a_valid_q          <= 1'b0;
      im2_s0b_valid_q          <= 1'b0;
      im2_iss_valid_q          <= 1'b0;

      rsz_div_axis_q           <= 1'b0;
      rsz_div_d_q              <= 11'd0;
      rsz_div_rem_q            <= 12'd0;
      rsz_div_quot_q           <= 32'd0;
      rsz_div_cnt_q            <= 6'd0;
      rsz_step_y_q             <= 32'd0;
      rsz_step_x_q             <= 32'd0;
      rsz_uy_q                 <= 48'sd0;
      rsz_ux_q                 <= 48'sd0;
      rsz_ux_init_q            <= 48'sd0;
      rsz_y_loc_q              <= 12'd0;
      rsz_x_loc_q              <= 12'd0;
      rsz_dst_addr_q           <= 16'd0;
      rsz_near_rd_rem_q        <= 12'd0;
      rsz_near_wr_rem_q        <= 12'd0;
      rsz_near_src_addr_q      <= 16'd0;
      rsz_skid0_valid_q        <= 1'b0;
      rsz_skid1_valid_q        <= 1'b0;
      rsz_m1_inflight_q        <= 1'b0;
      rsz_m1_inflight_corner_q <= 2'd0;
      rsz_rd_active_q          <= 1'b0;
      rsz_rd_buf_full_q        <= 1'b0;
      rsz_rd_req_done_q        <= 1'b0;
      rsz_rd_l_q               <= 12'd0;
      rsz_rd_corner_q          <= 2'd0;
      rsz_bi_busy_q            <= 1'b0;
      rsz_bi_chunk_q           <= 2'd0;
      rsz_bi_s1a_valid_q       <= 1'b0;
      rsz_bi_s1a_chunk_q       <= 2'd0;
      rsz_bi_s1b_valid_q       <= 1'b0;
      rsz_bi_s1b_chunk_q       <= 2'd0;

      ld_s1_res_cnt_q          <= 5'd0;
      ld_s1_valid_q            <= 1'b0;
      ld_s1_data_q             <= 512'd0;
      ld_s1_fine_sh_q          <= 3'd0;
      ld_s1_sum_b_q            <= 6'd0;
      ld_s1_rstart_q           <= 1'b0;
      ld_s1_rend_q             <= 1'b0;
      ld_s1_l1_base_q          <= 16'd0;

      ld_res_q                 <= 256'd0;
      ld_res_tail_q            <= 1'b0;
      ld_res_tail_cnt_q        <= 5'd0;
      ld_s2_l1_addr_q          <= 16'd0;
      ld_s2_out_valid_q        <= 1'b0;
      ld_s2_out_addr_q         <= 16'd0;
      ld_s2_out_data_q         <= 256'd0;
      ld_s2_out_strb_q         <= 32'd0;

      // Port M1 2:1 RR Arbiter
      m1_rr_prio_q             <= 1'b0;
      m1_lock_valid_q          <= 1'b0;
      m1_lock_is_resize_q      <= 1'b0;
      m1_lock_addr_q           <= 16'd0;
      m1_rsp_valid_q           <= 1'b0;
      m1_rsp_is_resize_q       <= 1'b0;
      m1_rsp_discard_q         <= 1'b0;

      // TMA_ST & TMA_COPY_L1
      st_mode_q                <= STM_IDLE;
      st_cmd_q                 <= '0;
      st_row_lines_q           <= 16'd0;
      st_oob_lim_q             <= 17'd0;
      st_err_latched_q         <= 1'b0;
      st_fault_oob_q           <= 1'b0;
      st_fault_axi_q           <= 1'b0;

      st_pf_active_q           <= 1'b0;
      st_pf_row_q              <= 16'd0;
      st_pf_col_q              <= 16'd0;
      st_pf_next_row_l1_q      <= 17'd0;
      st_pf_l1_addr_q          <= 16'd0;
      st_pf_row_rem_b_q        <= 16'd0;
      m1_rd_inflight_q         <= 1'b0;
      m1_rd_vbytes_q           <= 6'd0;
      m1_rd_rstart_q           <= 1'b0;

      st_ring_q                <= 512'd0;
      st_ring_occ_q            <= 7'd0;
      st_ring_rd_ptr_q         <= 6'd0;
      st_ring_wr_half_q        <= 1'b0;

      st_tx_active_q           <= 1'b0;
      st_tx_in_burst_q         <= 1'b0;
      st_tx_row_q              <= 16'd0;
      st_tx_cur_addr_q         <= '0;
      st_tx_next_row_ext_q     <= '0;
      st_tx_row_rem_q          <= 16'd0;
      st_tx_beats_rem_q        <= 8'd0;
      st_tx_burst_rem_q        <= 16'd0;

      aw_hold_valid_q          <= 1'b0;
      aw_hold_addr_q           <= '0;
      aw_hold_len_q            <= 8'd0;
      wr_outst_q               <= 5'd0;

      st_s1_valid_q            <= 1'b0;
      st_s1_data_q             <= '0;
      st_s1_fine_rsh_q         <= 3'd0;
      st_s1_beat_off_q         <= 5'd0;
      st_s1_beat_take_q        <= 6'd0;
      st_s1_wlast_q            <= 1'b0;
      st_s1_dummy_q            <= 1'b0;

      w_slot0_q                <= '0;
      w_slot1_q                <= '0;
      w_rptr_q                 <= 1'b0;
      w_wptr_q                 <= 1'b0;
      w_cnt_q                  <= 2'd0;

      cp_row_q                 <= 16'd0;
      cp_col_q                 <= 16'd0;
      cp_lines_per_row_q       <= 16'd0;
      cp_src_row_base_q        <= 17'd0;
      cp_dst_row_base_q        <= 17'd0;
      cp_src_addr_q            <= 17'd0;
      cp_dst_addr_q            <= 17'd0;
      cp_data_q                <= 256'd0;
    end else if (soft_rst_i) begin
      if_state_q               <= IF_IDLE;
      if_err_q                 <= 1'b0;
      ar_hold_valid_q          <= 1'b0;
      if_outst_q               <= 2'd0;
      ld_outst_q               <= 5'd0;

      ld0_state_q              <= LD0_IDLE;
      ld_is_lut_q              <= 1'b0;
      ld_err_drain_q           <= 1'b0;
      ld_fault_oob_q           <= 1'b0;
      ld_fault_axi_q           <= 1'b0;
      ld_fault_illegal_q       <= 1'b0;
      ld_r_in_burst_q          <= 1'b0;
      im2_gen_active_q         <= 1'b0;
      im2_s0a_valid_q          <= 1'b0;
      im2_s0b_valid_q          <= 1'b0;
      im2_iss_valid_q          <= 1'b0;
      rsz_skid0_valid_q        <= 1'b0;
      rsz_skid1_valid_q        <= 1'b0;
      rsz_m1_inflight_q        <= 1'b0;
      rsz_rd_active_q          <= 1'b0;
      rsz_rd_buf_full_q        <= 1'b0;
      rsz_rd_req_done_q        <= 1'b0;
      rsz_bi_busy_q            <= 1'b0;
      rsz_bi_s1a_valid_q       <= 1'b0;
      rsz_bi_s1b_valid_q       <= 1'b0;
      ld_s1_res_cnt_q          <= 5'd0;
      ld_s1_valid_q            <= 1'b0;
      ld_res_q                 <= 256'd0;
      ld_res_tail_q            <= 1'b0;
      ld_s2_out_valid_q        <= 1'b0;

      m1_rr_prio_q             <= 1'b0;
      m1_lock_valid_q          <= 1'b0;
      m1_rsp_valid_q           <= 1'b0;
      m1_rsp_discard_q         <= 1'b0;

      st_mode_q                <= STM_IDLE;
      st_err_latched_q         <= 1'b0;
      st_fault_oob_q           <= 1'b0;
      st_fault_axi_q           <= 1'b0;
      st_pf_active_q           <= 1'b0;
      m1_rd_inflight_q         <= 1'b0;
      st_ring_occ_q            <= 7'd0;
      st_ring_rd_ptr_q         <= 6'd0;
      st_ring_wr_half_q        <= 1'b0;
      st_tx_active_q           <= 1'b0;
      st_tx_in_burst_q         <= 1'b0;
      aw_hold_valid_q          <= 1'b0;
      wr_outst_q               <= 5'd0;
      st_s1_valid_q            <= 1'b0;
      w_rptr_q                 <= 1'b0;
      w_wptr_q                 <= 1'b0;
      w_cnt_q                  <= 2'd0;
    end else begin
      // Single-cycle fault pulses
      ld_fault_oob_q     <= 1'b0;
      ld_fault_axi_q     <= 1'b0;
      ld_fault_illegal_q <= 1'b0;
      st_fault_oob_q     <= 1'b0;
      st_fault_axi_q     <= 1'b0;

      // -----------------------------------------------------------------------
      // Port M1 2:1 RR Arbiter Lock, Priority Flip & 1-Cycle Response Demux
      // -----------------------------------------------------------------------
      if (l1_st_rd_valid_o && !l1_st_rd_ready_i) begin
        if (!m1_lock_valid_q) begin
          m1_lock_valid_q     <= 1'b1;
          m1_lock_is_resize_q <= m1_sel_is_resize;
          m1_lock_addr_q      <= m1_out_addr;
        end
        m1_rsp_valid_q   <= 1'b0;
        m1_rsp_discard_q <= 1'b0;
      end else if (m1_hs) begin
        m1_lock_valid_q    <= 1'b0;
        m1_rr_prio_q       <= ~m1_sel_is_resize;
        m1_rsp_valid_q     <= 1'b1;
        m1_rsp_is_resize_q <= m1_sel_is_resize;
        m1_rsp_discard_q   <= drain_req_i || (!m1_sel_is_resize && st_err_latched_q);
      end else begin
        m1_rsp_valid_q   <= 1'b0;
        m1_rsp_discard_q <= 1'b0;
      end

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

      ld_outst_q <= ld_outst_after;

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
      // Pipe 0 Main Control FSM (TMA_LOAD_2D / LUT_SRAM / IM2COL / RESIZE)
      // -----------------------------------------------------------------------
      case (ld0_state_q)
        LD0_IDLE: begin
          ld_is_lut_q <= 1'b0;
          if (cmd_ld_valid_i && cmd_ld_ready_o) begin
            ld_cmd_q <= cmd_ld_i;
            ld_row_q <= 16'd0;
            if (cmd_ld_i.opcode == NPU_OP_TMA_LOAD_2D) begin
              if (cmd_ld_i.rows == 16'd0 || cmd_ld_i.row_bytes == 16'd0) begin
                ld0_state_q <= LD0_IDLE;
              end else begin
                ld_is_lut_q <= (cmd_ld_i.l1_dst[15:12] == 4'hE) && (cmd_ld_i.l1_dst[11:8] != 4'hF);
                ld0_state_q <= LD0_ROW_CHK;
              end
            end else if (cmd_ld_i.opcode == NPU_OP_TMA_LOAD_IM2COL) begin
              ld_is_lut_q <= 1'b0;
              ld0_state_q <= LD0_IM2_CHK0;
            end else if (cmd_ld_i.opcode == NPU_OP_TMA_RESIZE) begin
              ld_is_lut_q <= 1'b0;
              ld0_state_q <= LD0_RSZ_CHK0;
            end else begin
              ld_fault_illegal_q <= 1'b1;
              ld0_state_q        <= LD0_IDLE;
            end
          end
        end

        // --- TMA_LOAD_2D (L1 & LUT_SRAM) ---
        LD0_ROW_CHK: begin
          if (drain_req_i || ld_err_drain_q) begin
            ld0_state_q <= LD0_IDLE;
          end else if (ld_is_lut_q ? ld_lut_oob_c : ld_row0_oob_c) begin
            ld_fault_oob_q <= 1'b1;
            ld0_state_q    <= LD0_IDLE;
          end else begin
            ld_eff_l1_stride_q   <= ld_is_lut_q ? ld_lut_eff_stride_c : ld_cmd_q.l1_stride_lines;
            ld_oob_lim_q         <= ld_is_lut_q ? (17'h0E080 - {1'b0, ld_init_lines_c}) : ld_oob_lim_c;
            ld_cur_addr_q        <= ld_cmd_q.ext_addr;
            ld_next_row_ext_q    <= ld_cmd_q.ext_addr + {16'd0, ld_cmd_q.ext_stride_b};
            ld_row_l1_base_q     <= ld_cmd_q.l1_dst;
            ld_next_row_l1_q     <= {1'b0, ld_cmd_q.l1_dst} +
                                    {1'b0, (ld_is_lut_q ? ld_lut_eff_stride_c : ld_cmd_q.l1_stride_lines)};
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
                ld_next_row_l1_q     <= ld_next_row_l1_q + {1'b0, ld_eff_l1_stride_q};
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

        // --- TMA_LOAD_IM2COL (Zero-Divider Coordinate FSM + 2-Stage Address Pipe) ---
        LD0_IM2_CHK0: begin
          if (drain_req_i || ld_err_drain_q) begin
            ld0_state_q <= LD0_IDLE;
          end else if (im2_chk0_illegal_c) begin
            ld_fault_illegal_q <= 1'b1;
            ld0_state_q        <= LD0_IDLE;
          end else begin
            ld0_state_q <= LD0_IM2_CHK1;
          end
        end

        LD0_IM2_CHK1: begin
          if (drain_req_i || ld_err_drain_q) begin
            ld0_state_q <= LD0_IDLE;
          end else if (im2_chk1_illegal_c) begin
            ld_fault_illegal_q <= 1'b1;
            ld0_state_q        <= LD0_IDLE;
          end else begin
            ld0_state_q <= LD0_IM2_CHK2;
          end
        end

        LD0_IM2_CHK2: begin
          if (drain_req_i || ld_err_drain_q) ld0_state_q <= LD0_IDLE;
          else                               ld0_state_q <= LD0_IM2_CHK3;
        end

        LD0_IM2_CHK3: begin
          if (drain_req_i || ld_err_drain_q) begin
            ld0_state_q <= LD0_IDLE;
          end else if (im2_chk3_oob_c) begin
            ld_fault_oob_q <= 1'b1;
            ld0_state_q    <= LD0_IDLE;
          end else begin
            im2_gen_active_q  <= 1'b1;
            im2_pix_q         <= 7'd0;
            im2_r_q           <= 4'd0;
            im2_s_q           <= 4'd0;
            im2_r_off_q       <= 8'd0;
            im2_s_off_q       <= 8'd0;
            im2_ow_q          <= im2_ow_start;
            im2_ih_row_q      <= im2_ih_row_init_q;
            im2_iw_col_q      <= im2_iw_col_init_q;
            im2_cur_l1_base_q <= ld_cmd_q.l1_dst;
            im2_s0a_valid_q   <= 1'b0;
            im2_s0b_valid_q   <= 1'b0;
            im2_iss_valid_q   <= 1'b0;
            ld0_state_q       <= LD0_IM2_RUN;
          end
        end

        LD0_IM2_RUN: begin
          if (drain_req_i || ld_err_drain_q || ld_r_err_hit) begin
            im2_gen_active_q <= 1'b0;
            im2_s0a_valid_q  <= 1'b0;
            im2_s0b_valid_q  <= 1'b0;
            im2_iss_valid_q  <= 1'b0;
            ld0_state_q      <= LD0_WAIT_DONE;
          end else begin
            // Stage 0a valid & rolling coordinate advance
            if (im2_s0a_ready) begin
              im2_s0a_valid_q <= im2_gen_active_q;
              if (im2_gen_active_q) begin
                if (!ld_cmd_q.im2col_out_layout) begin
                  if (im2_s_q < im2_kw_m1) begin
                    im2_s_q     <= im2_s_q + 4'd1;
                    im2_s_off_q <= im2_s_off_q + {3'd0, im2_dw};
                  end else begin
                    im2_s_q     <= 4'd0;
                    im2_s_off_q <= 8'd0;
                    if (im2_r_q < im2_kh_m1) begin
                      im2_r_q     <= im2_r_q + 4'd1;
                      im2_r_off_q <= im2_r_off_q + {3'd0, im2_dh};
                    end else begin
                      im2_r_q           <= 4'd0;
                      im2_r_off_q       <= 8'd0;
                      im2_cur_l1_base_q <= im2_cur_l1_base_q + im2_eff_stride_q;
                      if (im2_pix_q < im2_out_pix_m1) begin
                        im2_pix_q <= im2_pix_q + 7'd1;
                        if (({1'b0, im2_ow_q} + 12'd1) == {1'b0, im2_out_w}) begin
                          im2_ow_q     <= 11'd0;
                          im2_iw_col_q <= -signed'({20'd0, im2_pad_left});
                          im2_ih_row_q <= im2_ih_row_q + signed'({19'd0, im2_sh});
                        end else begin
                          im2_ow_q     <= im2_ow_q + 11'd1;
                          im2_iw_col_q <= im2_iw_col_q + signed'({19'd0, im2_sw});
                        end
                      end else begin
                        im2_gen_active_q <= 1'b0;
                      end
                    end
                  end
                end else begin
                  im2_cur_l1_base_q <= im2_cur_l1_base_q + im2_eff_stride_q;
                  if (im2_pix_q < im2_out_pix_m1) begin
                    im2_pix_q <= im2_pix_q + 7'd1;
                    if (({1'b0, im2_ow_q} + 12'd1) == {1'b0, im2_out_w}) begin
                      im2_ow_q     <= 11'd0;
                      im2_iw_col_q <= -signed'({20'd0, im2_pad_left});
                      im2_ih_row_q <= im2_ih_row_q + signed'({19'd0, im2_sh});
                    end else begin
                      im2_ow_q     <= im2_ow_q + 11'd1;
                      im2_iw_col_q <= im2_iw_col_q + signed'({19'd0, im2_sw});
                    end
                  end else begin
                    im2_pix_q    <= 7'd0;
                    im2_ow_q     <= im2_ow_start;
                    im2_ih_row_q <= im2_ih_row_init_q;
                    im2_iw_col_q <= im2_iw_col_init_q;
                    if (im2_s_q < im2_kw_m1) begin
                      im2_s_q     <= im2_s_q + 4'd1;
                      im2_s_off_q <= im2_s_off_q + {3'd0, im2_dw};
                    end else begin
                      im2_s_q     <= 4'd0;
                      im2_s_off_q <= 8'd0;
                      if (im2_r_q < im2_kh_m1) begin
                        im2_r_q     <= im2_r_q + 4'd1;
                        im2_r_off_q <= im2_r_off_q + {3'd0, im2_dh};
                      end else begin
                        im2_gen_active_q <= 1'b0;
                      end
                    end
                  end
                end
              end
            end

            if (im2_s0b_ready) begin
              im2_s0b_valid_q <= im2_s0a_valid_q;
            end
            if (im2_iss_ready) begin
              im2_iss_valid_q <= im2_s0b_valid_q;
            end

            if (!im2_gen_active_q && !im2_s0a_valid_q && !im2_s0b_valid_q && !im2_iss_valid_q) begin
              ld0_state_q <= LD0_WAIT_DONE;
            end
          end
        end

        // Four-condition drain barrier (for TMA_LOAD_2D, LUT_SRAM, and TMA_LOAD_IM2COL)
        LD0_WAIT_DONE: begin
          if ((ld_outst_q == 5'd0) && !(ar_hold_valid_q && ar_hold_id_q[AXI_ID_W-1]) &&
              (ld_meta_cnt_q == '0) && ld_rfifo_empty && !ld_s1_valid_q &&
              !ld_res_tail_q && !ld_s2_out_valid_q && !ld_err_drain_q) begin
            ld_is_lut_q <= 1'b0;
            ld0_state_q <= LD0_IDLE;
          end
        end

        // --- TMA_RESIZE: Entry Legality, 17-bit OOB & Non-Overlap Pre-Check ---
        LD0_RSZ_CHK0: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else if (rsz_chk0_illegal_c) begin
            ld_fault_illegal_q <= 1'b1;
            ld0_state_q        <= LD0_IDLE;
          end else begin
            ld0_state_q <= LD0_RSZ_CHK1;
          end
        end

        LD0_RSZ_CHK1: begin
          if (drain_req_i) ld0_state_q <= LD0_RSZ_DRAIN;
          else             ld0_state_q <= LD0_RSZ_CHK2;
        end

        LD0_RSZ_CHK2: begin
          if (drain_req_i) ld0_state_q <= LD0_RSZ_DRAIN;
          else             ld0_state_q <= LD0_RSZ_CHK3;
        end

        LD0_RSZ_CHK3: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else if (rsz_oob_c) begin
            ld_fault_oob_q <= 1'b1;
            ld0_state_q    <= LD0_IDLE;
          end else if (rsz_overlap_c) begin
            ld_fault_illegal_q <= 1'b1;
            ld0_state_q        <= LD0_IDLE;
          end else begin
            rsz_div_axis_q <= 1'b0;
            ld0_state_q    <= LD0_RSZ_DIV_INIT;
          end
        end

        // --- TMA_RESIZE: Multi-Cycle Restoring Divider (m==0 1-cycle fast path) ---
        LD0_RSZ_DIV_INIT: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else if ((rsz_div_e_c != 5'd0) && (rsz_div_m_c == 10'd0)) begin
            if (!rsz_div_axis_q) begin
              rsz_step_y_q <= 32'd1 << (5'd31 - rsz_div_e_c);
              if (rsz_scale_h == rsz_scale_w) begin
                rsz_step_x_q <= 32'd1 << (5'd31 - rsz_div_e_c);
                ld0_state_q  <= LD0_RSZ_INIT0;
              end else begin
                rsz_div_axis_q <= 1'b1;
                ld0_state_q    <= LD0_RSZ_DIV_INIT;
              end
            end else begin
              rsz_step_x_q <= 32'd1 << (5'd31 - rsz_div_e_c);
              ld0_state_q  <= LD0_RSZ_INIT0;
            end
          end else begin
            rsz_div_quot_q <= 32'd0;
            if (rsz_div_e_c == 5'd0) begin
              rsz_div_d_q   <= {1'b0, rsz_div_m_c};
              rsz_div_rem_q <= 12'd256;
              rsz_div_cnt_q <= 6'd32;
            end else begin
              rsz_div_d_q   <= {1'b1, rsz_div_m_c};
              rsz_div_rem_q <= 12'd1024;
              rsz_div_cnt_q <= 6'd31 - {1'b0, rsz_div_e_c};
            end
            ld0_state_q <= LD0_RSZ_DIV_RUN;
          end
        end

        LD0_RSZ_DIV_RUN: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else begin
            if (!rsz_div_diff_c[12]) begin
              rsz_div_rem_q  <= rsz_div_diff_c[11:0];
              rsz_div_quot_q <= {rsz_div_quot_q[30:0], 1'b1};
            end else begin
              rsz_div_rem_q  <= {rsz_div_rem_q[10:0], 1'b0};
              rsz_div_quot_q <= {rsz_div_quot_q[30:0], 1'b0};
            end
            if (rsz_div_cnt_q == 6'd1) begin
              ld0_state_q <= LD0_RSZ_DIV_CEIL;
            end else begin
              rsz_div_cnt_q <= rsz_div_cnt_q - 6'd1;
            end
          end
        end

        LD0_RSZ_DIV_CEIL: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else begin
            if (!rsz_div_axis_q) begin
              rsz_step_y_q <= (rsz_div_rem_q != 12'd0) ? (rsz_div_quot_q + 32'd1) : rsz_div_quot_q;
              if (rsz_scale_h == rsz_scale_w) begin
                rsz_step_x_q <= (rsz_div_rem_q != 12'd0) ? (rsz_div_quot_q + 32'd1) : rsz_div_quot_q;
                ld0_state_q  <= LD0_RSZ_INIT0;
              end else begin
                rsz_div_axis_q <= 1'b1;
                ld0_state_q    <= LD0_RSZ_DIV_INIT;
              end
            end else begin
              rsz_step_x_q <= (rsz_div_rem_q != 12'd0) ? (rsz_div_quot_q + 32'd1) : rsz_div_quot_q;
              ld0_state_q  <= LD0_RSZ_INIT0;
            end
          end
        end

        // --- TMA_RESIZE: 48-bit Q31.16 Initial Coordinate Setup (shared mul0/mul1) ---
        LD0_RSZ_INIT0: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else begin
            if (ld_cmd_q.resize_align_corners && (rsz_in_h == 12'd1)) rsz_step_y_q <= 32'd0;
            if (ld_cmd_q.resize_align_corners && (rsz_in_w == 12'd1)) rsz_step_x_q <= 32'd0;
            ld0_state_q <= LD0_RSZ_INIT1;
          end
        end

        LD0_RSZ_INIT1: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else begin
            rsz_uy_q    <= signed'({4'd0, rsz_p_hi_q, 16'd0}) + signed'({20'd0, rsz_p_lo_q});
            ld0_state_q <= LD0_RSZ_INIT2;
          end
        end

        LD0_RSZ_INIT2: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else begin
            rsz_ux_init_q <= signed'({4'd0, rsz_p_hi_q, 16'd0}) + signed'({20'd0, rsz_p_lo_q});
            ld0_state_q   <= LD0_RSZ_INIT3;
          end
        end

        LD0_RSZ_INIT3: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else begin
            rsz_uy_q       <= (ld_cmd_q.resize_align_corners && (rsz_in_h == 12'd1))
                              ? 48'sd0 : (rsz_uy_q + rsz_y_bias_q);
            rsz_ux_init_q  <= (ld_cmd_q.resize_align_corners && (rsz_in_w == 12'd1))
                              ? 48'sd0 : (rsz_ux_init_q + rsz_x_bias_q);
            rsz_ux_q       <= (ld_cmd_q.resize_align_corners && (rsz_in_w == 12'd1))
                              ? 48'sd0 : (rsz_ux_init_q + rsz_x_bias_q);
            rsz_y_loc_q    <= 12'd0;
            rsz_x_loc_q    <= 12'd0;
            rsz_dst_addr_q <= ld_cmd_q.l1_dst;
            ld0_state_q    <= LD0_RSZ_PIX_PREP0;
          end
        end

        // --- TMA_RESIZE: Per-Pixel Neighbor & Weight Setup ---
        LD0_RSZ_PIX_PREP0: begin
          if (drain_req_i) ld0_state_q <= LD0_RSZ_DRAIN;
          else             ld0_state_q <= LD0_RSZ_PIX_PREP1;
        end

        LD0_RSZ_PIX_PREP1: begin
          if (drain_req_i) begin
            ld0_state_q <= LD0_RSZ_DRAIN;
          end else if (!ld_cmd_q.resize_mode) begin
            rsz_near_rd_rem_q   <= rsz_c_lines;
            rsz_near_wr_rem_q   <= rsz_c_lines;
            rsz_near_src_addr_q <= rsz_row0_base_c + rsz_col0_off_c;
            rsz_skid0_valid_q   <= 1'b0;
            rsz_skid1_valid_q   <= 1'b0;
            rsz_m1_inflight_q   <= 1'b0;
            ld0_state_q         <= LD0_RSZ_NEAR_RUN;
          end else begin
            rsz_rd_active_q    <= 1'b1;
            rsz_rd_buf_full_q  <= 1'b0;
            rsz_rd_req_done_q  <= 1'b0;
            rsz_rd_l_q         <= 12'd0;
            rsz_rd_corner_q    <= 2'd0;
            rsz_m1_inflight_q  <= 1'b0;
            rsz_bi_busy_q      <= 1'b0;
            rsz_bi_chunk_q     <= 2'd0;
            rsz_bi_s1a_valid_q <= 1'b0;
            rsz_bi_s1b_valid_q <= 1'b0;
            ld0_state_q        <= LD0_RSZ_BI_RUN;
          end
        end

        // --- TMA_RESIZE: Nearest Streaming (32B line transparent copy, II=1) ---
        LD0_RSZ_NEAR_RUN: begin
          if (drain_req_i) begin
            rsz_skid0_valid_q <= 1'b0;
            rsz_skid1_valid_q <= 1'b0;
            rsz_m1_inflight_q <= 1'b0;
            ld0_state_q       <= LD0_RSZ_DRAIN;
          end else begin
            if (m1_c1_grant) begin
              rsz_near_rd_rem_q   <= rsz_near_rd_rem_q - 12'd1;
              rsz_near_src_addr_q <= rsz_near_src_addr_q + 16'd1;
              rsz_m1_inflight_q   <= 1'b1;
            end else begin
              rsz_m1_inflight_q   <= 1'b0;
            end

            if (ld_s2_out_can_push) begin
              if (rsz_skid0_valid_q) begin
                rsz_dst_addr_q    <= rsz_dst_addr_q + 16'd1;
                rsz_near_wr_rem_q <= rsz_near_wr_rem_q - 12'd1;
                if (rsz_skid1_valid_q) begin
                  rsz_skid0_valid_q <= 1'b1;
                  rsz_skid1_valid_q <= m1_rd_rvalid_c1;
                end else begin
                  rsz_skid0_valid_q <= m1_rd_rvalid_c1;
                  rsz_skid1_valid_q <= 1'b0;
                end
              end else if (m1_rd_rvalid_c1) begin
                rsz_dst_addr_q    <= rsz_dst_addr_q + 16'd1;
                rsz_near_wr_rem_q <= rsz_near_wr_rem_q - 12'd1;
                rsz_skid0_valid_q <= 1'b0;
                rsz_skid1_valid_q <= 1'b0;
              end
            end else if (m1_rd_rvalid_c1) begin
              if (!rsz_skid0_valid_q) rsz_skid0_valid_q <= 1'b1;
              else                    rsz_skid1_valid_q <= 1'b1;
            end

            if ((rsz_near_rd_rem_q == 12'd0) && !rsz_m1_inflight_q &&
                !rsz_skid0_valid_q && !rsz_skid1_valid_q && (rsz_near_wr_rem_q == 12'd0)) begin
              if ((rsz_x_loc_q == rsz_out_w_m1) && (rsz_y_loc_q == rsz_out_h_m1)) begin
                ld0_state_q <= LD0_RSZ_DRAIN;
              end else begin
                if (rsz_x_loc_q == rsz_out_w_m1) begin
                  rsz_x_loc_q <= 12'd0;
                  rsz_y_loc_q <= rsz_y_loc_q + 12'd1;
                  rsz_ux_q    <= rsz_ux_init_q;
                  rsz_uy_q    <= rsz_uy_q + signed'({16'd0, rsz_step_y_q});
                end else begin
                  rsz_x_loc_q <= rsz_x_loc_q + 12'd1;
                  rsz_ux_q    <= rsz_ux_q + signed'({16'd0, rsz_step_x_q});
                end
                ld0_state_q <= LD0_RSZ_PIX_PREP0;
              end
            end
          end
        end

        // --- TMA_RESIZE: Bilinear Overlapped 4-Corner Fetch + Factored 8-Lane 3-Stage SIMD ---
        LD0_RSZ_BI_RUN: begin
          if (drain_req_i) begin
            rsz_rd_active_q    <= 1'b0;
            rsz_rd_buf_full_q  <= 1'b0;
            rsz_rd_req_done_q  <= 1'b0;
            rsz_m1_inflight_q  <= 1'b0;
            rsz_bi_busy_q      <= 1'b0;
            rsz_bi_s1a_valid_q <= 1'b0;
            rsz_bi_s1b_valid_q <= 1'b0;
            ld0_state_q        <= LD0_RSZ_DRAIN;
          end else begin
            // 1. M1 4-Corner Fetcher
            if (m1_c1_grant) begin
              rsz_m1_inflight_q        <= 1'b1;
              rsz_m1_inflight_corner_q <= rsz_rd_corner_q;
              case (rsz_rd_corner_q)
                2'd0: begin
                  if (!rsz_same_x_q)      rsz_rd_corner_q   <= 2'd1;
                  else if (!rsz_same_y_q) rsz_rd_corner_q   <= 2'd2;
                  else                    rsz_rd_req_done_q <= 1'b1;
                end
                2'd1: begin
                  if (!rsz_same_y_q)      rsz_rd_corner_q   <= 2'd2;
                  else                    rsz_rd_req_done_q <= 1'b1;
                end
                2'd2: begin
                  if (!rsz_same_x_q)      rsz_rd_corner_q   <= 2'd3;
                  else                    rsz_rd_req_done_q <= 1'b1;
                end
                2'd3: begin
                  rsz_rd_req_done_q <= 1'b1;
                end
              endcase
            end else begin
              rsz_m1_inflight_q <= 1'b0;
            end

            if (rsz_rd_req_done_q && rsz_m1_inflight_q && m1_rd_rvalid_c1) begin
              rsz_rd_buf_full_q <= 1'b1;
            end

            if (rsz_bi_handoff) begin
              rsz_rd_buf_full_q <= 1'b0;
              rsz_rd_req_done_q <= 1'b0;
              rsz_rd_corner_q   <= 2'd0;
              if (rsz_rd_l_q == rsz_c_lines_m1) begin
                rsz_rd_active_q <= 1'b0;
              end else begin
                rsz_rd_l_q <= rsz_rd_l_q + 12'd1;
              end
            end

            // 2. Stage B1a Launch Control
            if (rsz_bi_busy_q) begin
              if (rsz_bi_s1a_ready) begin
                rsz_bi_s1a_valid_q <= 1'b1;
                rsz_bi_s1a_chunk_q <= rsz_bi_chunk_q;
                if (rsz_bi_chunk_q == 2'd3) begin
                  if (rsz_rd_buf_full_q) begin
                    rsz_bi_busy_q  <= 1'b1;
                    rsz_bi_chunk_q <= 2'd0;
                  end else begin
                    rsz_bi_busy_q  <= 1'b0;
                  end
                end else begin
                  rsz_bi_chunk_q <= rsz_bi_chunk_q + 2'd1;
                end
              end
            end else begin
              if (rsz_bi_s1a_ready) begin
                rsz_bi_s1a_valid_q <= 1'b0;
              end
              if (rsz_rd_buf_full_q) begin
                rsz_bi_busy_q  <= 1'b1;
                rsz_bi_chunk_q <= 2'd0;
              end
            end

            // 3. Stage B1b Advance Control
            if (rsz_bi_s1b_ready) begin
              rsz_bi_s1b_valid_q <= rsz_bi_s1a_valid_q;
              rsz_bi_s1b_chunk_q <= rsz_bi_s1a_chunk_q;
            end

            // 4. Stage B2 Chunk 3 completes a 32B line -> advance dst_addr
            if (rsz_bi_s1b_valid_q && (rsz_bi_s1b_chunk_q == 2'd3) && ld_s2_out_can_push) begin
              rsz_dst_addr_q <= rsz_dst_addr_q + 16'd1;
            end

            // 5. Pixel completion check
            if (!rsz_rd_active_q && !rsz_rd_buf_full_q && !rsz_m1_inflight_q &&
                !rsz_bi_busy_q && !rsz_bi_s1a_valid_q && !rsz_bi_s1b_valid_q) begin
              if ((rsz_x_loc_q == rsz_out_w_m1) && (rsz_y_loc_q == rsz_out_h_m1)) begin
                ld0_state_q <= LD0_RSZ_DRAIN;
              end else begin
                if (rsz_x_loc_q == rsz_out_w_m1) begin
                  rsz_x_loc_q <= 12'd0;
                  rsz_y_loc_q <= rsz_y_loc_q + 12'd1;
                  rsz_ux_q    <= rsz_ux_init_q;
                  rsz_uy_q    <= rsz_uy_q + signed'({16'd0, rsz_step_y_q});
                end else begin
                  rsz_x_loc_q <= rsz_x_loc_q + 12'd1;
                  rsz_ux_q    <= rsz_ux_q + signed'({16'd0, rsz_step_x_q});
                end
                ld0_state_q <= LD0_RSZ_PIX_PREP0;
              end
            end
          end
        end

        // --- TMA_RESIZE: Final M0 & Locked/Inflight M1 Drain ---
        LD0_RSZ_DRAIN: begin
          if (!ld_s2_out_valid_q &&
              !(m1_lock_valid_q && m1_lock_is_resize_q) &&
              !(m1_rsp_valid_q && m1_rsp_is_resize_q)) begin
            ld0_state_q <= LD0_IDLE;
          end
        end

        default: ld0_state_q <= LD0_IDLE;
      endcase

      // -----------------------------------------------------------------------
      // TMA_LD R Ingress, Synthetic Pad Stream & Multi-Beat SLVERR / Drain Tracker
      // -----------------------------------------------------------------------
      if (ld_r_hs) begin
        ld_r_in_burst_q <= !m_axi_rlast && !ld_discard_mode && (m_axi_rresp == 2'b00);
        if (ld_discard_mode || (m_axi_rresp != 2'b00)) begin
          if (m_axi_rresp != 2'b00) begin
            ld_fault_axi_q <= 1'b1;
          end
          ld_err_drain_q <= (ld_outst_after != 5'd0) || ar_hold_next_is_ld;
        end else begin
          ld_r_burst_rem_q <= ld_r_rem_cur - {4'd0, ld_r_vbytes};
        end
      end else if (ld_pad_push) begin
        ld_r_in_burst_q  <= !ld_pad_last;
        ld_r_burst_rem_q <= ld_r_rem_cur - {4'd0, ld_pad_vbytes};
      end else if (ld_discard_mode) begin
        ld_r_in_burst_q <= 1'b0;
        if (ld_err_drain_q && (ld_outst_after == 5'd0) && !ar_hold_next_is_ld) begin
          ld_err_drain_q <= 1'b0;
        end
      end

      // -----------------------------------------------------------------------
      // TMA_LD Stage 1 & Stage 2 (plus Shared Registered M0 Output for TMA_RESIZE)
      // -----------------------------------------------------------------------
      if (ld_rfifo_flush) begin
        ld_s1_valid_q     <= 1'b0;
        ld_s1_res_cnt_q   <= 5'd0;
        ld_res_q          <= 256'd0;
        ld_res_tail_q     <= 1'b0;
        ld_s2_out_valid_q <= 1'b0;
      end else if (rsz_mode_active_c) begin
        // Reuse ld_res_q[191:0] as Bilinear 3-chunk 24B accumulation register
        if ((ld0_state_q == LD0_RSZ_BI_RUN) && rsz_bi_s1b_valid_q && rsz_bi_s1b_ready) begin
          case (rsz_bi_s1b_chunk_q)
            2'd0: ld_res_q[63:0]    <= rsz_bi_s2_bytes_c;
            2'd1: ld_res_q[127:64]  <= rsz_bi_s2_bytes_c;
            2'd2: ld_res_q[191:128] <= rsz_bi_s2_bytes_c;
            default: ;
          endcase
        end

        // TMA_RESIZE drives the shared M0 registered output stage
        if (ld_s2_out_can_push) begin
          if ((ld0_state_q == LD0_RSZ_NEAR_RUN) && (rsz_skid0_valid_q || m1_rd_rvalid_c1)) begin
            ld_s2_out_valid_q <= 1'b1;
            ld_s2_out_addr_q  <= rsz_dst_addr_q;
            ld_s2_out_data_q  <= rsz_skid0_valid_q ? rsz_rd_p00_q : l1_st_rd_rdata_i;
            ld_s2_out_strb_q  <= 32'hFFFF_FFFF;
          end else if ((ld0_state_q == LD0_RSZ_BI_RUN) && rsz_bi_s1b_valid_q && (rsz_bi_s1b_chunk_q == 2'd3)) begin
            ld_s2_out_valid_q <= 1'b1;
            ld_s2_out_addr_q  <= rsz_dst_addr_q;
            ld_s2_out_data_q  <= {rsz_bi_s2_bytes_c, ld_res_q[191:0]};
            ld_s2_out_strb_q  <= 32'hFFFF_FFFF;
          end else begin
            ld_s2_out_valid_q <= 1'b0;
          end
        end
      end else begin
        // Stage 1 advance (TMA_LOAD_2D / LUT_SRAM / TMA_LOAD_IM2COL)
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

        // Stage 2 advance & Registered M0 / LUT_SRAM Output
        if (ld_s2_out_can_push) begin
          if (ld_res_tail_q) begin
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
          st_err_latched_q  <= 1'b0;
          st_pf_active_q    <= 1'b0;
          m1_rd_inflight_q  <= 1'b0;
          st_tx_active_q    <= 1'b0;
          st_tx_in_burst_q  <= 1'b0;
          st_ring_occ_q     <= 7'd0;
          st_ring_rd_ptr_q  <= 6'd0;
          st_ring_wr_half_q <= 1'b0;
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
          // ---- Unit A: M1 Proactive L1 Prefetcher (via 2:1 RR Port M1) ----
          if (m1_c0_grant && !st_err_latched_q && st_pf_active_q) begin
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
              !st_pf_active_q && !m1_rd_inflight_q &&
              !(m1_lock_valid_q && !m1_lock_is_resize_q) &&
              !(m1_rsp_valid_q && !m1_rsp_is_resize_q)) begin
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
          end else if (m1_c0_grant) begin
            st_mode_q <= STM_CP_RD_RSP;
          end
        end

        STM_CP_RD_RSP: begin
          if (drain_req_i) begin
            st_mode_q <= STM_IDLE;
          end else if (m1_rd_rvalid_c0) begin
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
