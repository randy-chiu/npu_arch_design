// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §3.5, §4.1, §4.2.1, §4.2.2, §4.2.3, §4.3, §4.4, §7.2.2, 附录 A
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 5: PPU (OPT-I2-02 True 3-Stage Fused Post-Processing Pipeline, II = 1 cyc/half-line)
// Exact Option A Stage Order (PM Ruling #15 & #23 P0-4):
//   Fetch (ACC || M5 Residual) + Bias/Abs Capture ->
//   S1: 33u x 16u -> 49u Magnitude Scale Multiply ->
//   S2: Symmetric RNE/RTZ Right Shift (0..47) + Single-Adder Signed Restore + 18b Clamp ->
//   S3: + ZP (i16) -> Act/Clamp (NONE|RELU|CLAMP|RELU6) -> + Residual (i8) -> INT8 Sat -> M6
// Back-to-back 1 cyc/line parameter preload; legal 0x0000 ZP/Res address strictly read; ltp <= 120.
`include "npu_p1_pkg.sv"

module ppu_top #(
    parameter int unsigned L1_KB = NPU_GEN1_L1_KB
) (
    input  logic         clk_core,
    input  logic         rst_core_n,
    input  logic         soft_rst_i,

    // PPU Snapshot Command Interface
    input  logic         cmd_valid_i,
    output logic         cmd_ready_o,
    input  npu_ppu_cmd_t cmd_i,

    // Dual-Bank ACC Read Interface (from MXU)
    output logic         acc_rd_valid_o,
    input  logic         acc_rd_ready_i,
    output logic         acc_rd_bank_o,
    output logic [7:0]   acc_rd_addr_o,
    input  logic         acc_rd_rvalid_i,
    input  logic [511:0] acc_rd_data_i,

    // L1 Crossbar Read Port M5 (Bias, Per-Ch Scale/ZP, Residual)
    output logic         l1_rd_valid_o,
    input  logic         l1_rd_ready_i,
    output logic [15:0]  l1_rd_addr_o,
    input  logic         l1_rd_rvalid_i,
    input  logic [255:0] l1_rd_rdata_i,

    // L1 Crossbar Write Port M6 (INT8 Output, 16B half-line wstrb)
    output logic         l1_wr_valid_o,
    input  logic         l1_wr_ready_i,
    output logic [15:0]  l1_wr_addr_o,
    output logic [255:0] l1_wr_data_o,
    output logic [31:0]  l1_wr_strb_o,

    // Status & Fault Reporting
    output logic         pipe_busy_o,
    output logic         pipe_idle_o,
    output logic         fault_valid_o,
    output logic [6:0]   fault_irq_mask_o
);

  localparam int unsigned L1_MAX_LINES = (L1_KB * 1024) / NPU_L1_LINE_BYTES;
  localparam int unsigned MAX_CH       = 256;

  // Bounded 5-bit x 5-bit and 8-bit x 14-bit shift-and-add helpers (zero wide $mul in bounds check)
  function automatic logic [9:0] mul5x5(input logic [4:0] a5, input logic [4:0] b5);
    logic [9:0] p0, p1, p2, p3, p4;
    p0     = a5[0] ? {5'd0, b5}       : 10'd0;
    p1     = a5[1] ? {4'd0, b5, 1'd0} : 10'd0;
    p2     = a5[2] ? {3'd0, b5, 2'd0} : 10'd0;
    p3     = a5[3] ? {2'd0, b5, 3'd0} : 10'd0;
    p4     = a5[4] ? {1'd0, b5, 4'd0} : 10'd0;
    mul5x5 = (p0 + p1) + (p2 + p3) + p4;
  endfunction

  function automatic logic [21:0] mul8x14(input logic [7:0] a8, input logic [13:0] b14);
    logic [21:0] s0, s1, s2, s3;
    s0      = (a8[0] ? {8'd0, b14}       : 22'd0) + (a8[1] ? {7'd0, b14, 1'd0} : 22'd0);
    s1      = (a8[2] ? {6'd0, b14, 2'd0} : 22'd0) + (a8[3] ? {5'd0, b14, 3'd0} : 22'd0);
    s2      = (a8[4] ? {4'd0, b14, 4'd0} : 22'd0) + (a8[5] ? {3'd0, b14, 5'd0} : 22'd0);
    s3      = (a8[6] ? {2'd0, b14, 6'd0} : 22'd0) + (a8[7] ? {1'd0, b14, 7'd0} : 22'd0);
    mul8x14 = (s0 + s1) + (s2 + s3);
  endfunction

  logic _unused_ok;
  assign _unused_ok = &{1'b0, cmd_i.hdr, cmd_i.out_dtype,
                        cmd_i.csr_ppu_attr[15:0], cmd_i.csr_quant[47:42], cmd_i.csr_postop[47:38],
                        cmd_q.hdr, cmd_q.out_dtype, cmd_q.csr_ppu_attr[31:0],
                        cmd_q.csr_quant[47:42], cmd_q.csr_postop[47:38],
                        shift_amt[7:6], cmd_m_rows_m1_c[8]};

  // ===========================================================================
  // Main Control FSM States (4 states: IDLE -> CHK_BOUNDS -> PRELOAD_PARAM -> PIPE_RUN)
  // ===========================================================================
  typedef enum logic [1:0] {
    PPU_IDLE          = 2'd0,
    PPU_CHK_BOUNDS    = 2'd1,
    PPU_PRELOAD_PARAM = 2'd2,
    PPU_PIPE_RUN      = 2'd3
  } ppu_state_e;

  ppu_state_e   state_q;
  npu_ppu_cmd_t cmd_q;

  // Unpacked CSR Fields from Snapshotted Command
  logic [15:0]        res_l1_addr;
  logic [15:0]        eff_stride_q;
  logic [1:0]         quant_gran;
  logic [7:0]         shift_amt;
  logic [15:0]        scale_field;
  logic [15:0]        zp_field;
  logic               res_add_en;
  logic [1:0]         round_mode;
  logic [2:0]         act_type;
  logic signed [15:0] clamp_max_i16;
  logic signed [15:0] clamp_min_i16;

  assign res_l1_addr   = cmd_q.csr_ppu_attr[47:32];
  assign quant_gran    = cmd_q.csr_quant[41:40];
  assign shift_amt     = cmd_q.csr_quant[39:32];
  assign scale_field   = cmd_q.csr_quant[31:16];
  assign zp_field      = cmd_q.csr_quant[15:0];
  assign res_add_en    = cmd_q.csr_postop[37];
  assign round_mode    = cmd_q.csr_postop[36:35];
  assign act_type      = cmd_q.csr_postop[34:32];
  assign clamp_max_i16 = $signed(cmd_q.csr_postop[31:16]);
  assign clamp_min_i16 = $signed(cmd_q.csr_postop[15:0]);

  // ===========================================================================
  // Local 2 KB Parameter Buffers (NO async reset — gated by FSM preload phase)
  // ===========================================================================
  logic signed [31:0] bias_buf  [0:MAX_CH-1];
  logic [15:0]        scale_buf [0:MAX_CH-1];
  logic signed [15:0] zp_buf    [0:MAX_CH-1];

  // ===========================================================================
  // Pre-Registered Bounds-Check Registers (zero wide $mul in CHK_BOUNDS)
  // ===========================================================================
  logic        chk_dim_oob_q;
  logic [9:0]  chk_mn_q;
  logic [21:0] chk_dst_rows_q;
  logic        acc_bank_q;
  logic [7:0]  acc_base_row_q;
  logic        fault_oob_q;

  logic [15:0] cmd_def_stride_c;
  logic [15:0] cmd_eff_stride_c;
  logic [8:0]  cmd_m_rows_m1_c;
  logic        cmd_dim_oob_c;

  assign cmd_def_stride_c = ({2'd0, cmd_i.n_tiles} + 16'd1) >> 1;
  assign cmd_eff_stride_c = (cmd_i.csr_ppu_attr[31:16] != 16'd0)
                            ? cmd_i.csr_ppu_attr[31:16] : cmd_def_stride_c;
  assign cmd_m_rows_m1_c  = {cmd_i.m_tiles[4:0], 4'd0} - 9'd1;
  assign cmd_dim_oob_c    = (cmd_i.m_tiles > 14'd16) ||
                            (cmd_i.n_tiles > 14'd16) ||
                            ({16'd0, cmd_eff_stride_c} > L1_MAX_LINES);

  logic        acc_in_b0, acc_in_b1;
  logic [15:0] acc_off_lines;
  logic [31:0] acc_need_lines;
  logic [31:0] dst_need_lines;
  logic [31:0] bias_need_lines;
  logic [31:0] ch_need_lines;
  logic        bounds_oob;

  assign acc_in_b0       = (cmd_q.acc_src >= NPU_ADDR_ACC_BANK0_BASE) && (cmd_q.acc_src <= NPU_ADDR_ACC_BANK0_END);
  assign acc_in_b1       = (cmd_q.acc_src >= NPU_ADDR_ACC_BANK1_BASE) && (cmd_q.acc_src <= NPU_ADDR_ACC_BANK1_END);
  assign acc_off_lines   = cmd_q.acc_src[11] ? (cmd_q.acc_src - NPU_ADDR_ACC_BANK1_BASE)
                                             : (cmd_q.acc_src - NPU_ADDR_ACC_BANK0_BASE);
  assign acc_need_lines  = {17'd0, chk_mn_q, 5'd0};
  assign dst_need_lines  = {10'd0, chk_dst_rows_q} + {17'd0, ({1'b0, cmd_q.n_tiles} + 15'd1) >> 1};
  assign bias_need_lines = {17'd0, cmd_q.n_tiles, 1'b0};
  assign ch_need_lines   = {18'd0, cmd_q.n_tiles};

  assign bounds_oob = chk_dim_oob_q ||
                      !(acc_in_b0 || acc_in_b1) ||
                      (({16'd0, acc_off_lines} + acc_need_lines) > 32'd512) ||
                      (({16'd0, cmd_q.l1_dst} + dst_need_lines) > L1_MAX_LINES) ||
                      (cmd_q.bias_en && (({16'd0, cmd_q.l1_bias} + bias_need_lines) > L1_MAX_LINES)) ||
                      (res_add_en && (({16'd0, res_l1_addr} + dst_need_lines) > L1_MAX_LINES)) ||
                      ((quant_gran == 2'd1) && (({16'd0, scale_field} + ch_need_lines) > L1_MAX_LINES)) ||
                      ((quant_gran == 2'd1) && (({16'd0, zp_field} + ch_need_lines) > L1_MAX_LINES));

  // ===========================================================================
  // Back-to-Back 1 cyc/Line Parameter Preload Control (Bias -> Scale -> ZP)
  // ===========================================================================
  logic [1:0]  pre_phase_q;     // 0:BIAS, 1:SCALE, 2:ZP, 3:DONE_REQ
  logic [5:0]  pre_req_cnt_q;
  logic [15:0] pre_addr_q;
  logic        pre_inflight_q;
  logic [1:0]  pre_rsp_phase_q;
  logic [4:0]  pre_rsp_idx_q;

  logic [5:0]  pre_phase_tot_c;
  always_comb begin
    case (pre_phase_q)
      2'd0:    pre_phase_tot_c = {cmd_q.n_tiles[4:0], 1'b0}; // 2 * n_tiles (up to 32)
      2'd1,
      2'd2:    pre_phase_tot_c = {1'b0, cmd_q.n_tiles[4:0]}; // n_tiles (up to 16)
      default: pre_phase_tot_c = 6'd0;
    endcase
  end

  // ===========================================================================
  // Stage 0 Fetch & Skid Buffers (Packed Vectors -> Zero Replacing-Memory Alerts)
  //   - acc_buf (depth 4): stores Bias-added {neg[15:0], abs[15:0][32:0], dst[15:0], nidx[3:0]}
  //   - res_buf (depth 4): stores aligned 128-bit residual half-lines for S3
  // ===========================================================================
  logic [13:0] f_m_idx_q;
  logic [3:0]  f_m0_idx_q;
  logic [13:0] f_n_idx_q;
  logic [3:0]  f_m_tile_base_q;
  logic [15:0] f_row_dst_q;
  logic [15:0] f_row_res_q;
  logic        f_done_q;
  logic        f_acc_sent_q;
  logic        f_res_sent_q;

  // In-flight metadata (1-cycle sync read latency on ACC and M5)
  logic [15:0] acc_rsp_dst_q;
  logic [3:0]  acc_rsp_nidx_q;
  logic        res_rsp_half_q;

  // 4-entry ACC skid FIFO (packed storage, NO async reset)
  logic [3:0][15:0]        acc_fifo_neg_q;
  logic [3:0][15:0][32:0]  acc_fifo_abs_q;
  logic [3:0][15:0]        acc_fifo_dst_q;
  logic [3:0][3:0]         acc_fifo_nidx_q;
  logic [1:0]              acc_wr_ptr_q;
  logic [1:0]              acc_rd_ptr_q;
  logic [2:0]              acc_used_cnt_q; // in-flight + resident (max 4)
  logic [2:0]              acc_fifo_cnt_q; // resident ready for S1 (max 4)

  // 8-entry Residual skid FIFO (depth 8 covers 4-cycle M5->acc_fifo->S1->S2->S3 skew with 0 bubbles)
  logic [7:0][127:0]       res_fifo_data_q;
  logic [2:0]              res_wr_ptr_q;
  logic [2:0]              res_rd_ptr_q;
  logic [3:0]              res_used_cnt_q; // in-flight + resident (max 8)
  logic [3:0]              res_fifo_cnt_q; // resident ready for S3 (max 8)

  // Fetch Running Addresses (zero combinational multipliers)
  logic [15:0] f_cur_dst_line;
  logic [15:0] f_cur_res_line;
  logic [3:0]  f_cur_tile_idx;
  logic [7:0]  f_cur_acc_addr;

  assign f_cur_dst_line = f_row_dst_q + {3'd0, f_n_idx_q[13:1]};
  assign f_cur_res_line = f_row_res_q + {3'd0, f_n_idx_q[13:1]};
  assign f_cur_tile_idx = f_m_tile_base_q + f_n_idx_q[3:0];
  assign f_cur_acc_addr = acc_base_row_q + {f_cur_tile_idx, f_m0_idx_q};

  // Purely registered valid generation (strict AMBA valid stability; no ready->valid comb path)
  logic f_run_active;
  assign f_run_active   = (state_q == PPU_PIPE_RUN) && !f_done_q;

  assign acc_rd_valid_o = f_run_active && !f_acc_sent_q && (acc_used_cnt_q < 3'd4);
  assign acc_rd_bank_o  = acc_bank_q;
  assign acc_rd_addr_o  = f_cur_acc_addr;

  always_comb begin
    l1_rd_valid_o = 1'b0;
    l1_rd_addr_o  = 16'd0;
    if ((state_q == PPU_PRELOAD_PARAM) && (pre_phase_q != 2'd3)) begin
      l1_rd_valid_o = 1'b1;
      l1_rd_addr_o  = pre_addr_q;
    end else if (f_run_active && res_add_en && !f_res_sent_q && (res_used_cnt_q < 4'd8)) begin
      l1_rd_valid_o = 1'b1;
      l1_rd_addr_o  = f_cur_res_line;
    end
  end

  logic acc_req_fire, res_req_fire, pre_req_fire;
  assign acc_req_fire = acc_rd_valid_o && acc_rd_ready_i;
  assign res_req_fire = (state_q == PPU_PIPE_RUN) && l1_rd_valid_o && l1_rd_ready_i;
  assign pre_req_fire = (state_q == PPU_PRELOAD_PARAM) && l1_rd_valid_o && l1_rd_ready_i;

  logic f_beat_complete;
  assign f_beat_complete = f_run_active &&
                           (f_acc_sent_q || acc_req_fire) &&
                           (!res_add_en || f_res_sent_q || res_req_fire);

  // ===========================================================================
  // Stage 0 Response Capture: Parallel Bias Add & Sign-Magnitude Extract (ltp ~35)
  //   v0 = sext33(a32) + sext33(bias)
  //   |v0| computed via parallel two's complement (~a33 + ~b33 + 2) for 1/2 depth
  // ===========================================================================
  logic [15:0]        cap_neg_c;
  logic [15:0][32:0]  cap_abs_c;

  logic [7:0]         cap_ch_idx;
  logic signed [31:0] cap_a32;
  logic signed [32:0] cap_a33, cap_b33, cap_v0_pos;
  logic [32:0]        cap_v0_neg;

  always_comb begin
    cap_ch_idx = 8'd0;
    cap_a32    = 32'sd0;
    cap_a33    = 33'sd0;
    cap_b33    = 33'sd0;
    cap_v0_pos = 33'sd0;
    cap_v0_neg = 33'd0;
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      cap_ch_idx      = {acc_rsp_nidx_q, 4'(lane)};
      cap_a32         = $signed(acc_rd_data_i[lane*32 +: 32]);
      cap_a33         = {{1{cap_a32[31]}}, cap_a32};
      cap_b33         = cmd_q.bias_en ? {{1{bias_buf[cap_ch_idx][31]}}, bias_buf[cap_ch_idx]} : 33'sd0;
      cap_v0_pos      = cap_a33 + cap_b33;
      cap_v0_neg      = (~cap_a33) + (~cap_b33) + 33'd2;
      cap_neg_c[lane] = cap_v0_pos[32];
      cap_abs_c[lane] = cap_v0_pos[32] ? cap_v0_neg : cap_v0_pos;
    end
  end

  // ===========================================================================
  // 3-Stage True Pipeline Registers & Valid/Ready Flow Control (S1 -> S2 -> S3 -> M6)
  // ===========================================================================
  // Stage 1 outputs: 49-bit unsigned magnitude product + sign
  logic               s1_vld_q;
  logic [15:0]        s1_neg_q;
  logic [15:0][48:0]  s1_mag_q;
  logic [15:0]        s1_dst_q;
  logic [3:0]         s1_nidx_q;

  // Stage 2 outputs: symmetric RNE/RTZ shifted & sign-restored, clamped to 18-bit signed
  logic               s2_vld_q;
  logic [15:0][17:0]  s2_v1_q;
  logic [15:0]        s2_dst_q;
  logic [3:0]         s2_nidx_q;

  // Stage 3 outputs: ZP + Act/Clamp + Residual + INT8 Saturation -> M6 write port
  logic               s3_vld_q;
  logic [127:0]       s3_out_q;
  logic [15:0]        s3_dst_q;
  logic               s3_nidx0_q;

  logic m6_fire;
  logic s3_out_ready, s3_has_res, s3_fire;
  logic s2_ready, s2_fire;
  logic s1_ready, s1_fire;

  assign m6_fire      = l1_wr_valid_o && l1_wr_ready_i;
  assign s3_out_ready = !s3_vld_q || m6_fire;
  assign s3_has_res   = !res_add_en || (res_fifo_cnt_q != 4'd0);
  assign s3_fire      = s2_vld_q && s3_has_res && s3_out_ready;

  assign s2_ready     = !s2_vld_q || (s3_has_res && s3_out_ready);
  assign s2_fire      = s1_vld_q && s2_ready;

  assign s1_ready     = !s1_vld_q || s2_ready;
  assign s1_fire      = (acc_fifo_cnt_q != 3'd0) && s1_ready;

  // ===========================================================================
  // Stage 1 Combinational: 33u x 16u -> 49u Unsigned Scale Multiply (ltp ~60)
  // ===========================================================================
  logic [15:0][48:0] s1_mag_next;
  logic [7:0]        s1_ch_idx;
  logic [15:0]       s1_sc16;
  logic [32:0]       s1_abs33;

  always_comb begin
    s1_ch_idx = 8'd0;
    s1_sc16   = 16'd0;
    s1_abs33  = 33'd0;
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      s1_ch_idx         = {acc_fifo_nidx_q[acc_rd_ptr_q], 4'(lane)};
      s1_sc16           = (quant_gran == 2'd1) ? scale_buf[s1_ch_idx] : scale_field;
      s1_abs33          = acc_fifo_abs_q[acc_rd_ptr_q][lane];
      s1_mag_next[lane] = {16'd0, s1_abs33} * {33'd0, s1_sc16};
    end
  end

  // ===========================================================================
  // Stage 2 Combinational: Symmetric RNE/RTZ Right Shift (0..47) + Single-Adder Sign Restore
  //   Bit-exact for all P in (-2^48, +2^48), clamped to 18-bit signed [-131072, +131071]
  //   (Guaranteed invariant for any 16-bit ZP/Clamp & 8-bit Residual -> INT8 Sat)
  // ===========================================================================
  logic [15:0][17:0]  s2_v1_next;
  logic [5:0]         s2_sh_r, s2_sh_l;
  logic [48:0]        s2_mag, s2_quot;
  logic [47:0]        s2_shl;
  logic               s2_neg, s2_rbit, s2_sticky, s2_inc;
  logic [49:0]        s2_q50_op;
  logic signed [49:0] s2_v1_50;

  assign s2_sh_r = shift_amt[5:0];
  assign s2_sh_l = 6'd48 - shift_amt[5:0];

  always_comb begin
    s2_mag    = 49'd0;
    s2_quot   = 49'd0;
    s2_shl    = 48'd0;
    s2_neg    = 1'b0;
    s2_rbit   = 1'b0;
    s2_sticky = 1'b0;
    s2_inc    = 1'b0;
    s2_q50_op = 50'd0;
    s2_v1_50  = 50'sd0;

    for (int lane = 0; lane < 16; lane = lane + 1) begin
      s2_mag = s1_mag_q[lane];
      s2_neg = s1_neg_q[lane];

      if (s2_sh_r == 6'd0) begin
        s2_quot = s2_mag;
        s2_inc  = 1'b0;
      end else begin
        s2_quot   = s2_mag >> s2_sh_r;
        s2_shl    = s2_mag[47:0] << s2_sh_l;
        s2_rbit   = s2_shl[47];
        s2_sticky = |s2_shl[46:0];
        s2_inc    = (round_mode == 2'd0) && s2_rbit && (s2_sticky || s2_quot[0]);
      end

      // Single 50-bit adder: +(quot + inc) when !neg, -(quot + inc) = (~quot + !inc) when neg
      s2_q50_op = s2_neg ? ~{1'b0, s2_quot} : {1'b0, s2_quot};
      s2_v1_50  = $signed(s2_q50_op) + $signed({49'd0, (s2_neg ? !s2_inc : s2_inc)});

      if (!s2_v1_50[49] && (|s2_v1_50[48:17])) begin
        s2_v1_next[lane] = 18'h1_FFFF; // +131071
      end else if (s2_v1_50[49] && !(&s2_v1_50[48:17])) begin
        s2_v1_next[lane] = 18'h2_0000; // -131072
      end else begin
        s2_v1_next[lane] = s2_v1_50[17:0];
      end
    end
  end

  // ===========================================================================
  // Stage 3 Combinational: 19-bit + ZP -> Act/Clamp -> + Residual -> INT8 Sat (ltp ~55)
  // ===========================================================================
  logic [127:0]       s3_out_next;
  logic [7:0]         s3_ch_idx;
  logic signed [15:0] s3_zp16;
  logic signed [7:0]  s3_r8;
  logic signed [18:0] s3_v1_19, s3_zp19, s3_cmin19, s3_cmax19, s3_r19;
  logic signed [18:0] s3_q, s3_a, s3_vout;

  assign s3_cmin19 = {{3{clamp_min_i16[15]}}, clamp_min_i16};
  assign s3_cmax19 = {{3{clamp_max_i16[15]}}, clamp_max_i16};

  always_comb begin
    s3_ch_idx = 8'd0;
    s3_zp16   = 16'sd0;
    s3_r8     = 8'sd0;
    s3_v1_19  = 19'sd0;
    s3_zp19   = 19'sd0;
    s3_r19    = 19'sd0;
    s3_q      = 19'sd0;
    s3_a      = 19'sd0;
    s3_vout   = 19'sd0;

    for (int lane = 0; lane < 16; lane = lane + 1) begin
      s3_ch_idx = {s2_nidx_q, 4'(lane)};
      s3_zp16   = (quant_gran == 2'd1) ? zp_buf[s3_ch_idx] : $signed(zp_field);
      s3_r8     = $signed(res_fifo_data_q[res_rd_ptr_q][lane*8 +: 8]);
      s3_v1_19  = {{1{s2_v1_q[lane][17]}}, s2_v1_q[lane]};
      s3_zp19   = {{3{s3_zp16[15]}}, s3_zp16};
      s3_r19    = {{11{s3_r8[7]}}, s3_r8};

      s3_q = s3_v1_19 + s3_zp19;

      case (act_type)
        3'd0:    s3_a = s3_q;
        3'd1:    s3_a = (s3_q > s3_zp19) ? s3_q : s3_zp19;
        3'd2,
        3'd3: begin
          if (s3_q < s3_cmin19)      s3_a = s3_cmin19;
          else if (s3_q > s3_cmax19) s3_a = s3_cmax19;
          else                       s3_a = s3_q;
        end
        default: s3_a = s3_q;
      endcase

      s3_vout = res_add_en ? (s3_a + s3_r19) : s3_a;

      if (s3_vout < -19'sd128)     s3_out_next[lane*8 +: 8] = -8'sd128;
      else if (s3_vout > 19'sd127) s3_out_next[lane*8 +: 8] = 8'sd127;
      else                         s3_out_next[lane*8 +: 8] = s3_vout[7:0];
    end
  end

  // ===========================================================================
  // L1 Write Port M6 & Status Outputs
  // ===========================================================================
  assign l1_wr_valid_o    = s3_vld_q;
  assign l1_wr_addr_o     = s3_dst_q;
  assign l1_wr_data_o     = s3_nidx0_q ? {s3_out_q, 128'd0} : {128'd0, s3_out_q};
  assign l1_wr_strb_o     = s3_nidx0_q ? 32'hFFFF_0000      : 32'h0000_FFFF;

  assign cmd_ready_o      = (state_q == PPU_IDLE);
  assign pipe_busy_o      = (state_q != PPU_IDLE);
  assign pipe_idle_o      = (state_q == PPU_IDLE);
  assign fault_valid_o    = fault_oob_q;
  assign fault_irq_mask_o = fault_oob_q ? (7'd1 << IRQ_BIT_L1_OOB) : 7'd0;

  // ===========================================================================
  // Bulk Datapath Sequential Block (NO async reset — clean FF/SRAM inference)
  // ===========================================================================
  always_ff @(posedge clk_core) begin
    // Parameter preload capture (Bias / Per-Ch Scale / Per-Ch ZP)
    if ((state_q == PPU_PRELOAD_PARAM) && l1_rd_rvalid_i) begin
      case (pre_rsp_phase_q)
        2'd0: begin
          for (int i = 0; i < 8; i = i + 1) begin
            bias_buf[{pre_rsp_idx_q, 3'(i)}] <= $signed(l1_rd_rdata_i[i*32 +: 32]);
          end
        end
        2'd1: begin
          for (int i = 0; i < 16; i = i + 1) begin
            scale_buf[{pre_rsp_idx_q[3:0], 4'(i)}] <= l1_rd_rdata_i[i*16 +: 16];
          end
        end
        2'd2: begin
          for (int i = 0; i < 16; i = i + 1) begin
            zp_buf[{pre_rsp_idx_q[3:0], 4'(i)}] <= $signed(l1_rd_rdata_i[i*16 +: 16]);
          end
        end
        default: begin end
      endcase
    end

    // ACC response capture into 4-entry skid FIFO
    if ((state_q == PPU_PIPE_RUN) && acc_rd_rvalid_i) begin
      acc_fifo_neg_q[acc_wr_ptr_q]  <= cap_neg_c;
      acc_fifo_abs_q[acc_wr_ptr_q]  <= cap_abs_c;
      acc_fifo_dst_q[acc_wr_ptr_q]  <= acc_rsp_dst_q;
      acc_fifo_nidx_q[acc_wr_ptr_q] <= acc_rsp_nidx_q;
    end

    // Residual response capture into 4-entry skid FIFO
    if ((state_q == PPU_PIPE_RUN) && l1_rd_rvalid_i) begin
      res_fifo_data_q[res_wr_ptr_q] <= res_rsp_half_q ? l1_rd_rdata_i[255:128]
                                                      : l1_rd_rdata_i[127:0];
    end

    // Stage 1 -> Stage 2 -> Stage 3 datapath payload registers
    if (s1_fire) begin
      s1_neg_q  <= acc_fifo_neg_q[acc_rd_ptr_q];
      s1_mag_q  <= s1_mag_next;
      s1_dst_q  <= acc_fifo_dst_q[acc_rd_ptr_q];
      s1_nidx_q <= acc_fifo_nidx_q[acc_rd_ptr_q];
    end
    if (s2_fire) begin
      s2_v1_q   <= s2_v1_next;
      s2_dst_q  <= s1_dst_q;
      s2_nidx_q <= s1_nidx_q;
    end
    if (s3_fire) begin
      s3_out_q   <= s3_out_next;
      s3_dst_q   <= s2_dst_q;
      s3_nidx0_q <= s2_nidx_q[0];
    end
  end

  // ===========================================================================
  // Main Control FSM & Valid/Credit Registers (Async-Assert, Sync-Deassert)
  // ===========================================================================
  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      state_q         <= PPU_IDLE;
      cmd_q           <= '0;
      eff_stride_q    <= 16'd0;
      chk_dim_oob_q   <= 1'b0;
      chk_mn_q        <= 10'd0;
      chk_dst_rows_q  <= 22'd0;
      acc_bank_q      <= 1'b0;
      acc_base_row_q  <= 8'd0;
      fault_oob_q     <= 1'b0;
      pre_phase_q     <= 2'd0;
      pre_req_cnt_q   <= 6'd0;
      pre_addr_q      <= 16'd0;
      pre_inflight_q  <= 1'b0;
      pre_rsp_phase_q <= 2'd0;
      pre_rsp_idx_q   <= 5'd0;
      f_m_idx_q       <= 14'd0;
      f_m0_idx_q      <= 4'd0;
      f_n_idx_q       <= 14'd0;
      f_m_tile_base_q <= 4'd0;
      f_row_dst_q     <= 16'd0;
      f_row_res_q     <= 16'd0;
      f_done_q        <= 1'b0;
      f_acc_sent_q    <= 1'b0;
      f_res_sent_q    <= 1'b0;
      acc_rsp_dst_q   <= 16'd0;
      acc_rsp_nidx_q  <= 4'd0;
      res_rsp_half_q  <= 1'b0;
      acc_wr_ptr_q    <= 2'd0;
      acc_rd_ptr_q    <= 2'd0;
      acc_used_cnt_q  <= 3'd0;
      acc_fifo_cnt_q  <= 3'd0;
      res_wr_ptr_q    <= 3'd0;
      res_rd_ptr_q    <= 3'd0;
      res_used_cnt_q  <= 4'd0;
      res_fifo_cnt_q  <= 4'd0;
      s1_vld_q        <= 1'b0;
      s2_vld_q        <= 1'b0;
      s3_vld_q        <= 1'b0;
    end else if (soft_rst_i) begin
      state_q         <= PPU_IDLE;
      fault_oob_q     <= 1'b0;
      pre_inflight_q  <= 1'b0;
      f_done_q        <= 1'b0;
      f_acc_sent_q    <= 1'b0;
      f_res_sent_q    <= 1'b0;
      acc_wr_ptr_q    <= 2'd0;
      acc_rd_ptr_q    <= 2'd0;
      acc_used_cnt_q  <= 3'd0;
      acc_fifo_cnt_q  <= 3'd0;
      res_wr_ptr_q    <= 3'd0;
      res_rd_ptr_q    <= 3'd0;
      res_used_cnt_q  <= 4'd0;
      res_fifo_cnt_q  <= 4'd0;
      s1_vld_q        <= 1'b0;
      s2_vld_q        <= 1'b0;
      s3_vld_q        <= 1'b0;
    end else begin
      fault_oob_q <= 1'b0;

      case (state_q)
        PPU_IDLE: begin
          if (cmd_valid_i && cmd_ready_o) begin
            cmd_q           <= cmd_i;
            acc_bank_q      <= cmd_i.acc_src[11];
            acc_base_row_q  <= cmd_i.acc_src[8:1];
            eff_stride_q    <= cmd_eff_stride_c;
            chk_dim_oob_q   <= cmd_dim_oob_c;
            chk_mn_q        <= mul5x5(cmd_i.m_tiles[4:0], cmd_i.n_tiles[4:0]);
            chk_dst_rows_q  <= mul8x14(cmd_m_rows_m1_c[7:0], cmd_eff_stride_c[13:0]);
            f_m_idx_q       <= 14'd0;
            f_m0_idx_q      <= 4'd0;
            f_n_idx_q       <= 14'd0;
            f_m_tile_base_q <= 4'd0;
            f_row_dst_q     <= cmd_i.l1_dst;
            f_row_res_q     <= cmd_i.csr_ppu_attr[47:32];
            f_done_q        <= 1'b0;
            f_acc_sent_q    <= 1'b0;
            f_res_sent_q    <= 1'b0;
            acc_wr_ptr_q    <= 2'd0;
            acc_rd_ptr_q    <= 2'd0;
            acc_used_cnt_q  <= 3'd0;
            acc_fifo_cnt_q  <= 3'd0;
            res_wr_ptr_q    <= 3'd0;
            res_rd_ptr_q    <= 3'd0;
            res_used_cnt_q  <= 4'd0;
            res_fifo_cnt_q  <= 4'd0;
            s1_vld_q        <= 1'b0;
            s2_vld_q        <= 1'b0;
            s3_vld_q        <= 1'b0;
            if (cmd_i.m_tiles == 14'd0 || cmd_i.n_tiles == 14'd0) begin
              state_q <= PPU_IDLE;
            end else begin
              state_q <= PPU_CHK_BOUNDS;
            end
          end
        end

        PPU_CHK_BOUNDS: begin
          if (bounds_oob) begin
            fault_oob_q <= 1'b1;
            state_q     <= PPU_IDLE;
          end else if (cmd_q.bias_en) begin
            pre_phase_q    <= 2'd0;
            pre_req_cnt_q  <= 6'd0;
            pre_addr_q     <= cmd_q.l1_bias;
            pre_inflight_q <= 1'b0;
            state_q        <= PPU_PRELOAD_PARAM;
          end else if (quant_gran == 2'd1) begin
            pre_phase_q    <= 2'd1;
            pre_req_cnt_q  <= 6'd0;
            pre_addr_q     <= scale_field;
            pre_inflight_q <= 1'b0;
            state_q        <= PPU_PRELOAD_PARAM;
          end else begin
            state_q <= PPU_PIPE_RUN;
          end
        end

        PPU_PRELOAD_PARAM: begin
          pre_inflight_q <= pre_req_fire;
          if (pre_req_fire) begin
            pre_rsp_phase_q <= pre_phase_q;
            pre_rsp_idx_q   <= pre_req_cnt_q[4:0];
            if ((pre_req_cnt_q + 6'd1) >= pre_phase_tot_c) begin
              pre_req_cnt_q <= 6'd0;
              if (pre_phase_q == 2'd0) begin
                if (quant_gran == 2'd1) begin
                  pre_phase_q <= 2'd1;
                  pre_addr_q  <= scale_field;
                end else begin
                  pre_phase_q <= 2'd3;
                end
              end else if (pre_phase_q == 2'd1) begin
                // Legal 0x0000 ZP address must ALWAYS be read when quant_gran == 1
                pre_phase_q <= 2'd2;
                pre_addr_q  <= zp_field;
              end else begin
                pre_phase_q <= 2'd3;
              end
            end else begin
              pre_req_cnt_q <= pre_req_cnt_q + 6'd1;
              pre_addr_q    <= pre_addr_q + 16'd1;
            end
          end else if ((pre_phase_q == 2'd3) && !pre_inflight_q) begin
            state_q <= PPU_PIPE_RUN;
          end
        end

        PPU_PIPE_RUN: begin
          // Capture 1-cycle sync read metadata on request acceptance
          if (acc_req_fire) begin
            acc_rsp_dst_q  <= f_cur_dst_line;
            acc_rsp_nidx_q <= f_n_idx_q[3:0];
          end
          if (res_req_fire) begin
            res_rsp_half_q <= f_n_idx_q[0];
          end

          // Advance fetch coordinates when both ACC (and optional Res) are issued for this beat
          if (f_beat_complete) begin
            f_acc_sent_q <= 1'b0;
            f_res_sent_q <= 1'b0;
            if ((f_n_idx_q + 14'd1) < cmd_q.n_tiles) begin
              f_n_idx_q <= f_n_idx_q + 14'd1;
            end else begin
              f_n_idx_q   <= 14'd0;
              f_row_dst_q <= f_row_dst_q + eff_stride_q;
              f_row_res_q <= f_row_res_q + eff_stride_q;
              if (f_m0_idx_q < 4'd15) begin
                f_m0_idx_q <= f_m0_idx_q + 4'd1;
              end else begin
                f_m0_idx_q      <= 4'd0;
                f_m_tile_base_q <= f_m_tile_base_q + cmd_q.n_tiles[3:0];
                if ((f_m_idx_q + 14'd1) < cmd_q.m_tiles) begin
                  f_m_idx_q <= f_m_idx_q + 14'd1;
                end else begin
                  f_done_q <= 1'b1;
                end
              end
            end
          end else begin
            if (acc_req_fire) f_acc_sent_q <= 1'b1;
            if (res_req_fire) f_res_sent_q <= 1'b1;
          end

          // ACC & Residual FIFO pointers and credits
          if (acc_rd_rvalid_i) acc_wr_ptr_q <= acc_wr_ptr_q + 2'd1;
          if (s1_fire)         acc_rd_ptr_q <= acc_rd_ptr_q + 2'd1;
          acc_used_cnt_q <= acc_used_cnt_q + {2'd0, acc_req_fire}    - {2'd0, s1_fire};
          acc_fifo_cnt_q <= acc_fifo_cnt_q + {2'd0, acc_rd_rvalid_i} - {2'd0, s1_fire};

          if (l1_rd_rvalid_i)            res_wr_ptr_q <= res_wr_ptr_q + 3'd1;
          if (s3_fire && res_add_en)     res_rd_ptr_q <= res_rd_ptr_q + 3'd1;
          res_used_cnt_q <= res_used_cnt_q + {3'd0, res_req_fire}   - {3'd0, (s3_fire && res_add_en)};
          res_fifo_cnt_q <= res_fifo_cnt_q + {3'd0, l1_rd_rvalid_i} - {3'd0, (s3_fire && res_add_en)};

          // 3-Stage pipeline valid chain advance
          if (s1_fire)       s1_vld_q <= 1'b1;
          else if (s2_ready) s1_vld_q <= 1'b0;

          if (s2_fire)                          s2_vld_q <= 1'b1;
          else if (s3_has_res && s3_out_ready)  s2_vld_q <= 1'b0;

          if (s3_fire)      s3_vld_q <= 1'b1;
          else if (m6_fire) s3_vld_q <= 1'b0;

          // Complete when all beats fetched, drained through S1/S2/S3, and last M6 write accepted
          if (f_done_q && (acc_used_cnt_q == 3'd0) && (!res_add_en || (res_used_cnt_q == 4'd0)) &&
              !s1_vld_q && !s2_vld_q && (!s3_vld_q || m6_fire)) begin
            state_q <= PPU_IDLE;
          end
        end

        default: state_q <= PPU_IDLE;
      endcase
    end
  end

endmodule
