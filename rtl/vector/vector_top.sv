// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §3.6, §5.1, §5.2.1, §5.2.2, §5.2.3, §5.3, §5.4, §7.2.2, 附录 A
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 6: Vector Engine (OPT-I2-05 2-Stage True Pipeline, 16 INT8 elems/cyc over Single Port M7)
//   - Unified 16-bit addressing: 2D L1 SIMD / Scalar Broadcast / Packed 1D Row Broadcast / 1-Lane Scalar
//   - E1: 16-Lane INT8 (8x8->16) or 8-Lane INT32 split-16x32 partial multiply / add / sub / max
//   - E2: INT32 upper 48b recombine + O(1) OR/AND saturation + exact tail WSTRB -> M8 / S4..S255
// P1 Opcodes: VEC_ADD, VEC_SUB, VEC_MUL, VEC_MAX; ltp <= 120.
`include "npu_p1_pkg.sv"

module vector_top #(
    parameter int unsigned L1_KB     = NPU_GEN1_L1_KB,
    parameter int unsigned VEC_LANES = NPU_GEN1_VEC_LANES
) (
    input  logic         clk_core,
    input  logic         rst_core_n,
    input  logic         soft_rst_i,

    // VEC Snapshot Command Interface
    input  logic         cmd_valid_i,
    output logic         cmd_ready_o,
    input  npu_vec_cmd_t cmd_i,

    // L1 Crossbar Read Port M7 & Write Port M8
    output logic         l1_rd_valid_o,
    input  logic         l1_rd_ready_i,
    output logic [15:0]  l1_rd_addr_o,
    input  logic         l1_rd_rvalid_i,
    input  logic [255:0] l1_rd_rdata_i,

    output logic         l1_wr_valid_o,
    input  logic         l1_wr_ready_i,
    output logic [15:0]  l1_wr_addr_o,
    output logic [255:0] l1_wr_data_o,
    output logic [31:0]  l1_wr_strb_o,

    // Scalar RF Interface (S0..S255)
    output logic [7:0]   sreg_rd0_idx_o,
    input  logic [31:0]  sreg_rd0_data_i,
    output logic [7:0]   sreg_rd1_idx_o,
    input  logic [31:0]  sreg_rd1_data_i,
    output logic         sreg_wr_en_o,
    output logic [7:0]   sreg_wr_idx_o,
    output logic [31:0]  sreg_wr_data_o,

    // Status & Fault Reporting
    output logic         pipe_busy_o,
    output logic         pipe_idle_o,
    output logic         fault_valid_o,
    output logic [6:0]   fault_irq_mask_o
);

  localparam int unsigned L1_MAX_LINES = (L1_KB * 1024) / NPU_L1_LINE_BYTES;

  logic _unused_ok;
  assign _unused_ok = &{1'b0, VEC_LANES, cmd_i.hdr, cmd_q.hdr, cmd_q.csr_vec_shape[15:0],
                        cmd_elem_bytes_round[4:0], cmd_def_stride[17:16],
                        chk_vlen_m1[2:0], chk_last_row[2:0]};

  typedef enum logic [1:0] {
    VEC_IDLE       = 2'd0,
    VEC_CHK_BOUNDS = 2'd1,
    VEC_RUN        = 2'd2
  } vec_state_e;

  vec_state_e   state_q;
  npu_vec_cmd_t cmd_q;

  logic        is_i32;
  logic        dst_is_sreg, src0_is_sreg, src1_is_sreg;
  logic        row_bcast_en;
  logic [14:0] shape_rows;
  logic [15:0] shape_vlen;
  logic [15:0] eff_stride_q;

  assign is_i32       = (cmd_q.dtype == NPU_DTYPE_INT32);
  assign dst_is_sreg  = (cmd_q.dst  >= NPU_ADDR_SCALAR_BASE) && (cmd_q.dst  <= NPU_ADDR_SCALAR_END);
  assign src0_is_sreg = (cmd_q.src0 >= NPU_ADDR_SCALAR_BASE) && (cmd_q.src0 <= NPU_ADDR_SCALAR_END);
  assign src1_is_sreg = cmd_q.src1_scalar ||
                        ((cmd_q.src1 >= NPU_ADDR_SCALAR_BASE) && (cmd_q.src1 <= NPU_ADDR_SCALAR_END));

  assign row_bcast_en = cmd_q.csr_vec_shape[47];
  assign shape_rows   = cmd_q.csr_vec_shape[46:32];
  assign shape_vlen   = cmd_q.csr_vec_shape[31:16];

  // ===========================================================================
  // Stage 0 Fetch & 4-Entry Line-Group Queue (Packed Storage -> 0 Replacing Memory)
  //   - INT8: 1 line-group = 32 elems (2 beats of 16 elems) -> single M7 alternates src0/src1 -> 16/c
  //   - INT32: 1 line-group = 8 elems (1 beat of 8 elems)
  //   - Row-Broadcast: caches current 32B src1 bcast line (serves 32 INT8 rows or 8 INT32 rows!)
  // ===========================================================================
  logic [14:0] f_row_q;
  logic [15:0] f_elem_q;          // element offset within row (steps by 32 for INT8, 8 for INT32)
  logic [15:0] f_line_q;          // line offset within row (0, 1, 2, ...)
  logic [16:0] f_row_base_src0_q; // 17-bit unsigned recurrence base (prevents 16-bit wrap-around)
  logic [16:0] f_row_base_src1_q;
  logic [16:0] f_row_base_dst_q;
  logic        f_sub_q;           // 0: issue rd0 (if needed), 1: issue rd1
  logic        f_done_q;

  // Row-broadcast 1-line cache
  logic [255:0] bcast_line_q;
  logic [15:0]  bcast_addr_q;
  logic         bcast_vld_q;
  logic         bcast_pend_q;

  // M7 1-cycle sync read response tracking
  logic         m7_inflight_q;
  logic [1:0]   m7_rsp_slot_q;
  logic         m7_rsp_is_op1_q;
  logic         m7_rsp_is_bcast_q;

  // 4-entry Line-Group Queue (packed registers; bulk payloads have NO async reset)
  logic [3:0][255:0] lg_op0_q;
  logic [3:0][255:0] lg_op1_q;
  logic [3:0][15:0]  lg_dst_q;
  logic [3:0][4:0]   lg_bcast_byte_q;
  logic [3:0][5:0]   lg_rem_q;       // elements in this line-group: 1..32 (INT8) or 1..8 (INT32)
  logic [3:0]        lg_op0_vld_q;
  logic [3:0]        lg_op1_vld_q;
  logic [1:0]        lg_wr_ptr_q;
  logic [1:0]        lg_rd_ptr_q;
  logic [2:0]        lg_alloc_cnt_q; // 0..4 allocated slots

  // Pre-issue Whole-Tensor Bounds Check (VEC_CHK_BOUNDS: 1 cycle, 100% zero partial dirty writes)
  logic [14:0] chk_last_row;
  logic [15:0] chk_vlen_m1;
  logic [15:0] chk_last_line;
  logic [15:0] chk_last_bcast_off;
  logic [31:0] chk_row_span;
  logic [31:0] chk_total_off;
  logic [31:0] chk_src0_max;
  logic [31:0] chk_src1_max;
  logic [31:0] chk_dst_max;
  logic        chk_bounds_oob;

  assign chk_last_row       = (shape_rows != 15'd0) ? (shape_rows - 15'd1) : 15'd0;
  assign chk_vlen_m1        = (shape_vlen != 16'd0) ? (shape_vlen - 16'd1) : 16'd0;
  assign chk_last_line      = is_i32 ? {3'd0, chk_vlen_m1[15:3]} : {5'd0, chk_vlen_m1[15:5]};
  assign chk_last_bcast_off = is_i32 ? {4'd0, chk_last_row[14:3]} : {6'd0, chk_last_row[14:5]};
  assign chk_row_span       = {17'd0, chk_last_row} * {16'd0, eff_stride_q};
  assign chk_total_off      = dst_is_sreg ? 32'd0 : (chk_row_span + {16'd0, chk_last_line});
  assign chk_src0_max       = {16'd0, cmd_q.src0} + chk_total_off;
  assign chk_src1_max       = {16'd0, cmd_q.src1} +
                              (dst_is_sreg ? 32'd0
                                           : (row_bcast_en ? {16'd0, chk_last_bcast_off}
                                                           : chk_total_off));
  assign chk_dst_max        = {16'd0, cmd_q.dst} + chk_total_off;
  assign chk_bounds_oob     = (!src0_is_sreg && (chk_src0_max >= L1_MAX_LINES)) ||
                              (!src1_is_sreg && (chk_src1_max >= L1_MAX_LINES)) ||
                              (!dst_is_sreg  && (chk_dst_max  >= L1_MAX_LINES));

  // Fetch Addresses (17-bit unsigned addition, zero multipliers, zero 16-bit wrap-around)
  logic [15:0] f_bcast_line_off;
  logic [4:0]  f_bcast_byte_off;
  logic [16:0] f_src0_addr, f_src1_addr, f_dst_addr;
  logic [15:0] f_rem_row;
  logic [5:0]  f_lg_step;
  logic [5:0]  f_lg_rem;

  assign f_bcast_line_off = is_i32 ? {4'd0, f_row_q[14:3]} : {6'd0, f_row_q[14:5]};
  assign f_bcast_byte_off = is_i32 ? {f_row_q[2:0], 2'b00} : f_row_q[4:0];
  assign f_src0_addr      = f_row_base_src0_q + {1'b0, f_line_q};
  assign f_src1_addr      = row_bcast_en ? ({1'b0, cmd_q.src1} + {1'b0, f_bcast_line_off})
                                         : (f_row_base_src1_q + {1'b0, f_line_q});
  assign f_dst_addr       = f_row_base_dst_q + {1'b0, f_line_q};

  assign f_lg_step        = is_i32 ? 6'd8 : 6'd32;
  assign f_rem_row        = (shape_vlen > f_elem_q) ? (shape_vlen - f_elem_q) : 16'd0;
  assign f_lg_rem         = dst_is_sreg ? 6'd1 :
                            ((f_rem_row >= {10'd0, f_lg_step}) ? f_lg_step : f_rem_row[5:0]);

  // Defense-in-depth 17-bit OOB Detection BEFORE any L1 read or write is issued for this line-group
  logic f_oob;
  assign f_oob = (!src0_is_sreg && (f_src0_addr >= 17'(L1_MAX_LINES))) ||
                 (!src1_is_sreg && (f_src1_addr >= 17'(L1_MAX_LINES))) ||
                 (!dst_is_sreg  && (f_dst_addr  >= 17'(L1_MAX_LINES)));

  logic f_bcast_hit, f_bcast_wait;
  logic f_need_rd0, f_need_rd1;
  logic f_can_step;
  assign f_bcast_hit  = row_bcast_en && !src1_is_sreg && bcast_vld_q && ({1'b0, bcast_addr_q} == f_src1_addr);
  assign f_bcast_wait = row_bcast_en && !src1_is_sreg && bcast_pend_q && ({1'b0, bcast_addr_q} == f_src1_addr);
  assign f_need_rd0   = !src0_is_sreg;
  assign f_need_rd1   = !src1_is_sreg && !f_bcast_hit;
  assign f_can_step   = (state_q == VEC_RUN) && !f_done_q && !f_oob && (lg_alloc_cnt_q < 3'd4);

  // Purely registered M7 request generation (strict AMBA valid stability)
  logic f_issue_rd0, f_issue_rd1, f_alloc_now;
  always_comb begin
    f_issue_rd0 = 1'b0;
    f_issue_rd1 = 1'b0;
    f_alloc_now = 1'b0;
    if (f_can_step) begin
      if (f_need_rd0 && (f_sub_q == 1'b0)) begin
        f_issue_rd0 = 1'b1;
      end else if (f_need_rd1) begin
        if (!f_bcast_wait) begin
          f_issue_rd1 = 1'b1;
        end
      end else begin
        // Neither rd0 nor rd1 needed (both scalar, or rd0 already done & rd1 bcast hit)
        f_alloc_now = 1'b1;
      end
    end
  end

  assign l1_rd_valid_o = f_issue_rd0 || f_issue_rd1;
  assign l1_rd_addr_o  = f_issue_rd0 ? f_src0_addr[15:0] : f_src1_addr[15:0];

  logic m7_fire;
  assign m7_fire = l1_rd_valid_o && l1_rd_ready_i;

  // Slot completes allocation when:
  //   - f_alloc_now (0 reads needed), OR
  //   - rd0 accepted and !f_need_rd1 (and not waiting on bcast), OR
  //   - rd1 accepted
  logic f_slot_alloc;
  assign f_slot_alloc = f_alloc_now ||
                        (f_issue_rd0 && m7_fire && !f_need_rd1 && !f_bcast_wait) ||
                        (f_issue_rd1 && m7_fire);

  // ===========================================================================
  // 2-Stage Execution Pipeline (E1: Compute / Split-Mul -> E2: Sat / Pack -> M8 / Sreg)
  // ===========================================================================
  // Scalar RF Read Connections
  assign sreg_rd0_idx_o = cmd_q.src0[7:0];
  assign sreg_rd1_idx_o = cmd_q.src1[7:0];

  // E1 pop state (tracks half 0 / half 1 within a 32-element INT8 line-group)
  logic e1_half_q;

  logic lg_head_ready;
  assign lg_head_ready = (state_q == VEC_RUN) && (lg_alloc_cnt_q != 3'd0) &&
                         lg_op0_vld_q[lg_rd_ptr_q] && lg_op1_vld_q[lg_rd_ptr_q];

  // E1 -> E2 pipeline registers
  logic               e1_vld_q;
  logic [15:0]        e1_dst_q;
  logic               e1_beat_half_q;
  logic [4:0]         e1_vlanes_q;
  logic [15:0][15:0]  e1_i8_q;     // 16 x signed 16-bit raw INT8 results
  logic [7:0][48:0]   e1_i32_p0_q; // 8 x signed 49-bit (ADD/SUB/MAX in [32:0], MUL a_lo*b in [48:0])
  logic [7:0][47:0]   e1_i32_p1_q; // 8 x signed 48-bit (MUL a_hi*b)

  // E2 -> M8 output registers
  logic               e2_vld_q;
  logic [15:0]        e2_dst_q;
  logic [255:0]       e2_line_q;
  logic [31:0]        e2_strb_q;

  // Scalar writeback registers
  logic               sreg_wr_en_q;
  logic [31:0]        res_scalar_q;
  logic               fault_oob_q;

  logic m8_fire;
  logic e2_ready, e2_fire;
  logic e1_ready, e1_fire;
  logic e1_pop_slot;

  assign m8_fire     = l1_wr_valid_o && l1_wr_ready_i;
  assign e2_ready    = dst_is_sreg || !e2_vld_q || m8_fire;
  assign e2_fire     = e1_vld_q && e2_ready;
  assign e1_ready    = !e1_vld_q || e2_ready;
  assign e1_fire     = lg_head_ready && e1_ready;

  logic e1_has_second_half;
  assign e1_has_second_half = !dst_is_sreg && !is_i32 && (lg_rem_q[lg_rd_ptr_q] > 6'd16);
  assign e1_pop_slot        = e1_fire && (!e1_has_second_half || e1_half_q);

  logic [4:0] e1_cur_vlanes;
  always_comb begin
    if (dst_is_sreg) begin
      e1_cur_vlanes = 5'd1;
    end else if (is_i32) begin
      e1_cur_vlanes = lg_rem_q[lg_rd_ptr_q][4:0];
    end else if (!e1_half_q) begin
      e1_cur_vlanes = (lg_rem_q[lg_rd_ptr_q] >= 6'd16) ? 5'd16 : lg_rem_q[lg_rd_ptr_q][4:0];
    end else begin
      e1_cur_vlanes = lg_rem_q[lg_rd_ptr_q][4:0] - 5'd16;
    end
  end

  // ===========================================================================
  // E1 Combinational Datapath (16-Lane INT8 raw 16b | 8-Lane INT32 split-mul / add / sub / max)
  // ===========================================================================
  logic [15:0][15:0]  e1_i8_next;
  logic [7:0][48:0]   e1_i32_p0_next;
  logic [7:0][47:0]   e1_i32_p1_next;

  logic [255:0]       cur_op0, cur_op1;
  logic [4:0]         cur_bcast_b;
  logic [4:0]         v_bpos;
  logic signed [7:0]  v_a8, v_b8;
  logic signed [15:0] v_r16;
  logic signed [31:0] v_a32, v_b32;
  logic signed [32:0] v_r33;
  logic signed [48:0] v_p0;
  logic signed [47:0] v_p1;

  assign cur_op0     = lg_op0_q[lg_rd_ptr_q];
  assign cur_op1     = lg_op1_q[lg_rd_ptr_q];
  assign cur_bcast_b = lg_bcast_byte_q[lg_rd_ptr_q];

  always_comb begin
    e1_i8_next     = '0;
    e1_i32_p0_next = '0;
    e1_i32_p1_next = '0;
    v_bpos         = 5'd0;
    v_a8           = 8'sd0;
    v_b8           = 8'sd0;
    v_r16          = 16'sd0;
    v_a32          = 32'sd0;
    v_b32          = 32'sd0;
    v_r33          = 33'sd0;
    v_p0           = 49'sd0;
    v_p1           = 48'sd0;

    if (!is_i32) begin
      for (int l = 0; l < 16; l = l + 1) begin
        v_bpos = {e1_half_q, 4'(l)};
        v_a8   = src0_is_sreg ? $signed(sreg_rd0_data_i[7:0])
                              : $signed(cur_op0[v_bpos*8 +: 8]);
        if (src1_is_sreg)      v_b8 = $signed(sreg_rd1_data_i[7:0]);
        else if (row_bcast_en) v_b8 = $signed(cur_op1[cur_bcast_b*8 +: 8]);
        else                   v_b8 = $signed(cur_op1[v_bpos*8 +: 8]);

        case (cmd_q.opcode)
          NPU_OP_VEC_ADD: v_r16 = {{8{v_a8[7]}}, v_a8} + {{8{v_b8[7]}}, v_b8};
          NPU_OP_VEC_SUB: v_r16 = {{8{v_a8[7]}}, v_a8} - {{8{v_b8[7]}}, v_b8};
          NPU_OP_VEC_MUL: v_r16 = {{8{v_a8[7]}}, v_a8} * {{8{v_b8[7]}}, v_b8};
          NPU_OP_VEC_MAX: v_r16 = (v_a8 > v_b8) ? {{8{v_a8[7]}}, v_a8} : {{8{v_b8[7]}}, v_b8};
          default:        v_r16 = 16'sd0;
        endcase
        e1_i8_next[l] = v_r16;
      end
    end else begin
      for (int l = 0; l < 8; l = l + 1) begin
        v_a32 = src0_is_sreg ? $signed(sreg_rd0_data_i)
                             : $signed(cur_op0[l*32 +: 32]);
        if (src1_is_sreg)      v_b32 = $signed(sreg_rd1_data_i);
        else if (row_bcast_en) v_b32 = $signed(cur_op1[cur_bcast_b*8 +: 32]);
        else                   v_b32 = $signed(cur_op1[l*32 +: 32]);

        if (cmd_q.opcode == NPU_OP_VEC_MUL) begin
          // Split 32s x 32s into 17s(u16) x 32s and 16s x 32s -> keeps E1 ltp ~60!
          v_p0              = $signed({32'd0, v_a32[15:0]}) * $signed({{17{v_b32[31]}}, v_b32});
          v_p1              = $signed({{32{v_a32[31]}}, v_a32[31:16]}) * $signed({{16{v_b32[31]}}, v_b32});
          e1_i32_p0_next[l] = v_p0;
          e1_i32_p1_next[l] = v_p1;
        end else begin
          case (cmd_q.opcode)
            NPU_OP_VEC_ADD: v_r33 = {{1{v_a32[31]}}, v_a32} + {{1{v_b32[31]}}, v_b32};
            NPU_OP_VEC_SUB: v_r33 = {{1{v_a32[31]}}, v_a32} - {{1{v_b32[31]}}, v_b32};
            NPU_OP_VEC_MAX: v_r33 = (v_a32 > v_b32) ? {{1{v_a32[31]}}, v_a32} : {{1{v_b32[31]}}, v_b32};
            default:        v_r33 = 33'sd0;
          endcase
          e1_i32_p0_next[l] = {{16{v_r33[32]}}, v_r33};
          e1_i32_p1_next[l] = 48'sd0;
        end
      end
    end
  end

  // ===========================================================================
  // E2 Combinational Datapath: Upper-48b Recombine + O(1) Saturation + Exact Tail WSTRB
  // ===========================================================================
  logic [255:0]       e2_line_next;
  logic [31:0]        e2_strb_next;
  logic [31:0]        e2_scalar_next;

  logic signed [15:0] s_t16;
  logic signed [7:0]  s_r8;
  logic [4:0]         s_bpos;
  logic signed [48:0] s_p0;
  logic signed [47:0] s_p1, s_hi48;
  logic [63:0]        s_t64;
  logic [31:0]        s_r32;

  always_comb begin
    e2_line_next   = 256'd0;
    e2_strb_next   = 32'd0;
    e2_scalar_next = 32'd0;
    s_t16          = 16'sd0;
    s_r8           = 8'sd0;
    s_bpos         = 5'd0;
    s_p0           = 49'sd0;
    s_p1           = 48'sd0;
    s_hi48         = 48'sd0;
    s_t64          = 64'd0;
    s_r32          = 32'd0;

    if (!is_i32) begin
      for (int l = 0; l < 16; l = l + 1) begin
        s_t16 = $signed(e1_i8_q[l]);
        if (cmd_q.sat_en && (cmd_q.opcode != NPU_OP_VEC_MAX)) begin
          if (!s_t16[15] && (|s_t16[14:7]))       s_r8 = 8'sd127;
          else if (s_t16[15] && !(&s_t16[14:7]))  s_r8 = -8'sd128;
          else                                    s_r8 = s_t16[7:0];
        end else begin
          s_r8 = s_t16[7:0];
        end

        if (l == 0) begin
          e2_scalar_next = {{24{s_r8[7]}}, s_r8};
        end
        s_bpos = {e1_beat_half_q, 4'(l)};
        if (5'(l) < e1_vlanes_q) begin
          e2_line_next[s_bpos*8 +: 8] = s_r8;
          e2_strb_next[s_bpos]        = 1'b1;
        end
      end
    end else begin
      for (int l = 0; l < 8; l = l + 1) begin
        s_p0 = $signed(e1_i32_p0_q[l]);
        s_p1 = $signed(e1_i32_p1_q[l]);
        if (cmd_q.opcode == NPU_OP_VEC_MUL) begin
          s_hi48 = {{15{s_p0[48]}}, s_p0[48:16]} + s_p1;
          s_t64  = {s_hi48, s_p0[15:0]};
        end else begin
          s_t64  = {{15{s_p0[48]}}, s_p0};
        end

        if (cmd_q.sat_en && (cmd_q.opcode != NPU_OP_VEC_MAX)) begin
          if (!s_t64[63] && (|s_t64[62:31]))      s_r32 = 32'h7FFF_FFFF;
          else if (s_t64[63] && !(&s_t64[62:31])) s_r32 = 32'h8000_0000;
          else                                    s_r32 = s_t64[31:0];
        end else begin
          s_r32 = s_t64[31:0];
        end

        if (l == 0) begin
          e2_scalar_next = s_r32;
        end
        if (5'(l) < e1_vlanes_q) begin
          e2_line_next[l*32 +: 32] = s_r32;
          e2_strb_next[l*4 +: 4]   = 4'hF;
        end
      end
    end
  end

  // ===========================================================================
  // Outputs (M8 Write, Scalar Writeback, Status & Fault)
  // ===========================================================================
  assign l1_wr_valid_o    = e2_vld_q && ({16'd0, e2_dst_q} < L1_MAX_LINES);
  assign l1_wr_addr_o     = e2_dst_q;
  assign l1_wr_data_o     = e2_line_q;
  assign l1_wr_strb_o     = e2_strb_q;

  assign sreg_wr_en_o     = sreg_wr_en_q;
  assign sreg_wr_idx_o    = cmd_q.dst[7:0];
  assign sreg_wr_data_o   = res_scalar_q;

  assign cmd_ready_o      = (state_q == VEC_IDLE);
  assign pipe_busy_o      = (state_q != VEC_IDLE);
  assign pipe_idle_o      = (state_q == VEC_IDLE);
  assign fault_valid_o    = fault_oob_q;
  assign fault_irq_mask_o = fault_oob_q ? (7'd1 << IRQ_BIT_L1_OOB) : 7'd0;

  // #23 P1-3: Default row_stride_lines when 0 -> ceil(vec_len * elem_B / 32)
  // Widened to 18-bit (with 19-bit rounding sum) to prevent INT32 vlen >= 16384 truncation
  // and INT8 vlen >= 65505 / INT32 vlen == 65535 wrap-around to 0.
  logic [17:0] cmd_elem_bytes_x_vlen;
  logic [18:0] cmd_elem_bytes_round;
  logic [17:0] cmd_def_stride;
  assign cmd_elem_bytes_x_vlen = (cmd_i.dtype == NPU_DTYPE_INT32)
                                 ? {cmd_i.csr_vec_shape[31:16], 2'b00}
                                 : {2'd0, cmd_i.csr_vec_shape[31:16]};
  assign cmd_elem_bytes_round  = {1'b0, cmd_elem_bytes_x_vlen} + 19'd31;
  assign cmd_def_stride        = {4'd0, cmd_elem_bytes_round[18:5]};

  // ===========================================================================
  // Bulk Datapath Sequential Block (NO async reset — clean FF inference)
  // ===========================================================================
  always_ff @(posedge clk_core) begin
    // M7 read response capture
    if ((state_q == VEC_RUN) && l1_rd_rvalid_i) begin
      if (m7_rsp_is_op1_q) begin
        lg_op1_q[m7_rsp_slot_q] <= l1_rd_rdata_i;
        if (m7_rsp_is_bcast_q) begin
          bcast_line_q <= l1_rd_rdata_i;
        end
      end else begin
        lg_op0_q[m7_rsp_slot_q] <= l1_rd_rdata_i;
      end
    end

    // Slot allocation metadata & cached broadcast copy
    if (f_slot_alloc) begin
      lg_dst_q[lg_wr_ptr_q]        <= f_dst_addr[15:0];
      lg_bcast_byte_q[lg_wr_ptr_q] <= f_bcast_byte_off;
      lg_rem_q[lg_wr_ptr_q]        <= f_lg_rem;
      if (f_bcast_hit) begin
        lg_op1_q[lg_wr_ptr_q] <= bcast_line_q;
      end
    end

    // Stage E1 payload registers
    if (e1_fire) begin
      e1_dst_q       <= lg_dst_q[lg_rd_ptr_q];
      e1_beat_half_q <= e1_half_q;
      e1_vlanes_q    <= e1_cur_vlanes;
      e1_i8_q        <= e1_i8_next;
      e1_i32_p0_q    <= e1_i32_p0_next;
      e1_i32_p1_q    <= e1_i32_p1_next;
    end

    // Stage E2 payload registers
    if (e2_fire) begin
      if (dst_is_sreg) begin
        res_scalar_q <= e2_scalar_next;
      end else begin
        e2_dst_q  <= e1_dst_q;
        e2_line_q <= e2_line_next;
        e2_strb_q <= e2_strb_next;
      end
    end
  end

  // ===========================================================================
  // Main Control FSM & Valid/Credit Registers (Async-Assert, Sync-Deassert)
  // ===========================================================================
  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      state_q           <= VEC_IDLE;
      cmd_q             <= '0;
      eff_stride_q      <= 16'd0;
      f_row_q           <= 15'd0;
      f_elem_q          <= 16'd0;
      f_line_q          <= 16'd0;
      f_row_base_src0_q <= 17'd0;
      f_row_base_src1_q <= 17'd0;
      f_row_base_dst_q  <= 17'd0;
      f_sub_q           <= 1'b0;
      f_done_q          <= 1'b0;
      bcast_addr_q      <= 16'd0;
      bcast_vld_q       <= 1'b0;
      bcast_pend_q      <= 1'b0;
      m7_inflight_q     <= 1'b0;
      m7_rsp_slot_q     <= 2'd0;
      m7_rsp_is_op1_q   <= 1'b0;
      m7_rsp_is_bcast_q <= 1'b0;
      lg_op0_vld_q      <= 4'd0;
      lg_op1_vld_q      <= 4'd0;
      lg_wr_ptr_q       <= 2'd0;
      lg_rd_ptr_q       <= 2'd0;
      lg_alloc_cnt_q    <= 3'd0;
      e1_half_q         <= 1'b0;
      e1_vld_q          <= 1'b0;
      e2_vld_q          <= 1'b0;
      sreg_wr_en_q      <= 1'b0;
      fault_oob_q       <= 1'b0;
    end else if (soft_rst_i) begin
      state_q           <= VEC_IDLE;
      f_sub_q           <= 1'b0;
      f_done_q          <= 1'b0;
      bcast_vld_q       <= 1'b0;
      bcast_pend_q      <= 1'b0;
      m7_inflight_q     <= 1'b0;
      lg_op0_vld_q      <= 4'd0;
      lg_op1_vld_q      <= 4'd0;
      lg_wr_ptr_q       <= 2'd0;
      lg_rd_ptr_q       <= 2'd0;
      lg_alloc_cnt_q    <= 3'd0;
      e1_half_q         <= 1'b0;
      e1_vld_q          <= 1'b0;
      e2_vld_q          <= 1'b0;
      sreg_wr_en_q      <= 1'b0;
      fault_oob_q       <= 1'b0;
    end else begin
      sreg_wr_en_q <= 1'b0;
      fault_oob_q  <= 1'b0;

      case (state_q)
        VEC_IDLE: begin
          if (cmd_valid_i && cmd_ready_o) begin
            cmd_q             <= cmd_i;
            eff_stride_q      <= (cmd_i.csr_vec_shape[15:0] != 16'd0)
                                 ? cmd_i.csr_vec_shape[15:0]
                                 : cmd_def_stride[15:0];
            f_row_q           <= 15'd0;
            f_elem_q          <= 16'd0;
            f_line_q          <= 16'd0;
            f_row_base_src0_q <= {1'b0, cmd_i.src0};
            f_row_base_src1_q <= {1'b0, cmd_i.src1};
            f_row_base_dst_q  <= {1'b0, cmd_i.dst};
            f_sub_q           <= 1'b0;
            f_done_q          <= 1'b0;
            bcast_vld_q       <= 1'b0;
            bcast_pend_q      <= 1'b0;
            m7_inflight_q     <= 1'b0;
            lg_op0_vld_q      <= 4'd0;
            lg_op1_vld_q      <= 4'd0;
            lg_wr_ptr_q       <= 2'd0;
            lg_rd_ptr_q       <= 2'd0;
            lg_alloc_cnt_q    <= 3'd0;
            e1_half_q         <= 1'b0;
            e1_vld_q          <= 1'b0;
            e2_vld_q          <= 1'b0;

            if ((cmd_i.dst >= NPU_ADDR_SCALAR_BASE) && (cmd_i.dst <= NPU_ADDR_SCALAR_END)) begin
              state_q <= VEC_CHK_BOUNDS;
            end else if ((cmd_i.csr_vec_shape[46:32] == 15'd0) ||
                         (cmd_i.csr_vec_shape[31:16] == 16'd0)) begin
              state_q <= VEC_IDLE;
            end else begin
              state_q <= VEC_CHK_BOUNDS;
            end
          end
        end

        VEC_CHK_BOUNDS: begin
          if (chk_bounds_oob) begin
            fault_oob_q <= 1'b1;
            state_q     <= VEC_IDLE;
          end else begin
            state_q     <= VEC_RUN;
          end
        end

        VEC_RUN: begin
          if (!f_done_q && f_oob) begin
            // Defense-in-depth pre-issue OOB trap: never revoke an already-valid M8 write
            e1_vld_q       <= 1'b0;
            lg_alloc_cnt_q <= 3'd0;
            lg_op0_vld_q   <= 4'd0;
            lg_op1_vld_q   <= 4'd0;
            if (!e2_vld_q || m8_fire) begin
              fault_oob_q <= 1'b1;
              e2_vld_q    <= 1'b0;
              state_q     <= VEC_IDLE;
            end
          end else begin
            // -----------------------------------------------------------------
            // M7 Read Request & 1-Cycle Sync Response Tracking
            // -----------------------------------------------------------------
            m7_inflight_q <= m7_fire;
            if (m7_fire) begin
              m7_rsp_slot_q     <= lg_wr_ptr_q;
              m7_rsp_is_op1_q   <= f_issue_rd1;
              m7_rsp_is_bcast_q <= f_issue_rd1 && row_bcast_en;
              if (f_issue_rd1 && row_bcast_en) begin
                bcast_addr_q <= f_src1_addr[15:0];
                bcast_vld_q  <= 1'b0;
                bcast_pend_q <= 1'b1;
              end
            end
            if (l1_rd_rvalid_i) begin
              if (m7_rsp_is_op1_q) begin
                lg_op1_vld_q[m7_rsp_slot_q] <= 1'b1;
                if (m7_rsp_is_bcast_q) begin
                  bcast_vld_q  <= 1'b1;
                  bcast_pend_q <= 1'b0;
                end
              end else begin
                lg_op0_vld_q[m7_rsp_slot_q] <= 1'b1;
              end
            end

            // -----------------------------------------------------------------
            // Fetch Sub-State & Line-Group Queue Allocation
            // -----------------------------------------------------------------
            if (f_issue_rd0 && m7_fire && (f_need_rd1 || f_bcast_wait)) begin
              f_sub_q <= 1'b1;
            end else if (f_slot_alloc) begin
              f_sub_q     <= 1'b0;
              lg_wr_ptr_q <= lg_wr_ptr_q + 2'd1;
              if (!f_need_rd0) lg_op0_vld_q[lg_wr_ptr_q] <= 1'b1;
              if (!f_need_rd1) lg_op1_vld_q[lg_wr_ptr_q] <= 1'b1;

              if (dst_is_sreg) begin
                f_done_q <= 1'b1;
              end else if ((f_elem_q + {10'd0, f_lg_step}) < shape_vlen) begin
                f_elem_q <= f_elem_q + {10'd0, f_lg_step};
                f_line_q <= f_line_q + 16'd1;
              end else if ((f_row_q + 15'd1) < shape_rows) begin
                f_row_q           <= f_row_q + 15'd1;
                f_elem_q          <= 16'd0;
                f_line_q          <= 16'd0;
                f_row_base_src0_q <= f_row_base_src0_q + {1'b0, eff_stride_q};
                f_row_base_src1_q <= f_row_base_src1_q + {1'b0, eff_stride_q};
                f_row_base_dst_q  <= f_row_base_dst_q  + {1'b0, eff_stride_q};
              end else begin
                f_done_q <= 1'b1;
              end
            end

            // -----------------------------------------------------------------
            // Line-Group Queue Pop & 2-Stage Pipeline Advance (E1 -> E2 -> M8/Sreg)
            // -----------------------------------------------------------------
            if (e1_pop_slot) begin
              lg_op0_vld_q[lg_rd_ptr_q] <= 1'b0;
              lg_op1_vld_q[lg_rd_ptr_q] <= 1'b0;
              lg_rd_ptr_q               <= lg_rd_ptr_q + 2'd1;
              e1_half_q                 <= 1'b0;
            end else if (e1_fire && e1_has_second_half) begin
              e1_half_q <= 1'b1;
            end

            lg_alloc_cnt_q <= lg_alloc_cnt_q + {2'd0, f_slot_alloc} - {2'd0, e1_pop_slot};

            if (e1_fire)       e1_vld_q <= 1'b1;
            else if (e2_ready) e1_vld_q <= 1'b0;

            if (e2_fire) begin
              if (dst_is_sreg) begin
                sreg_wr_en_q <= 1'b1;
                e2_vld_q     <= 1'b0;
              end else begin
                e2_vld_q     <= 1'b1;
              end
            end else if (m8_fire) begin
              e2_vld_q <= 1'b0;
            end

            // Complete when all line-groups fetched, drained, and final writeback done
            if (dst_is_sreg) begin
              if (e2_fire) begin
                state_q <= VEC_IDLE;
              end
            end else if (f_done_q && !m7_inflight_q && (lg_alloc_cnt_q == 3'd0) &&
                         !e1_vld_q && (!e2_vld_q || m8_fire)) begin
              state_q <= VEC_IDLE;
            end
          end
        end

        default: state_q <= VEC_IDLE;
      endcase
    end
  end

endmodule
