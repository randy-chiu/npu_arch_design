// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §2.4, §3.6, §5.1, §5.2.1, §5.2.2, §5.2.3, §5.2.4, §5.2.5, §5.3, §5.4, §7.2.2, 附录 A
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 6: Vector & SFU Engine (Phase 2A-2 3-Stage Balanced Pipeline, ltp <= 120, 0 $_DLATCH)
//   - Unified 16-bit addressing: 2D L1 SIMD / Scalar Broadcast / 1D Row Broadcast / 1-Lane Scalar
//   - VEC_ADD / SUB / MUL / MAX: INT8(0x0), UINT8(0x1: u16 arith, [0,255] sat, SUB underflow=0,
//     unsigned MAX, scalar zext32), INT32(0x3)
//   - VEC_FMA (DST = SRC0*SRC1 + DST): INT8/UINT8(->INT32), INT16/INT32(->INT64 zero-overflow CSA)
//   - VEC_CAST: full 5x5 matrix {INT8, UINT8, INT16, INT32, FP16(0x8)}, RNE/RTZ, sat_en,
//     cross-width row strides, scalar FP16 in S[idx][15:0] with [31:16]=0
//   - VEC_SFU (is_vec_ext=1, op=6'h08): INT8/UINT8 256-entry LUT via 4 KB LUT_SRAM (8x$mem_v2) +
//     8-Lane 256B active cache (0-cyc hit / 8-cyc cold-load / live lut_wr_valid snoop invalidate /
//     zero-adder raw 8-bit index)
//   - Entrance illegal/stride check -> vec_illegal_insn_o; 17-bit L1 OOB pre-check -> vec_l1_oob_o.
`include "npu_p1_pkg.sv"

module vector_top #(
    parameter int unsigned L1_KB     = NPU_GEN1_L1_KB,
    parameter int unsigned VEC_LANES = NPU_GEN1_VEC_LANES
) (
    input  logic         clk_core,
    input  logic         rst_core_n,
    input  logic         soft_rst_i,

    // VEC Snapshot Command Interface (130b npu_vec_cmd_t)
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

    // Dedicated 256-bit LUT_SRAM Direct-Write Port (from tma_top, 0xE000..0xE07F)
    input  logic         lut_wr_valid,
    input  logic [NPU_LUT_WR_ADDR_W-1:0] lut_wr_addr,
    input  logic [NPU_LUT_WR_DATA_W-1:0] lut_wr_data,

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
    output logic         vec_illegal_insn_o,
    output logic         vec_l1_oob_o,
    output logic         fault_valid_o,
    output logic [6:0]   fault_irq_mask_o
);

  localparam int unsigned L1_MAX_LINES = (L1_KB * 1024) / NPU_L1_LINE_BYTES;

  // ===========================================================================
  // Pure Combinational Helpers
  // ===========================================================================
  function automatic logic [2:0] dtype_bytes(input logic [3:0] dt);
    case (dt)
      NPU_DTYPE_INT8,
      NPU_DTYPE_UINT8: dtype_bytes = 3'd1;
      NPU_DTYPE_INT16,
      NPU_DTYPE_FP16:  dtype_bytes = 3'd2;
      NPU_DTYPE_INT32: dtype_bytes = 3'd4;
      default:         dtype_bytes = 3'd1;
    endcase
  endfunction

  function automatic logic [15:0] calc_min_stride(input logic [15:0] vlen, input logic [2:0] b_elem);
    logic [17:0] total_b;
    case (b_elem)
      3'd4:    total_b = {vlen, 2'b00};
      3'd2:    total_b = {1'b0, vlen, 1'b0};
      default: total_b = {2'b00, vlen};
    endcase
    calc_min_stride = 16'(({1'b0, total_b} + 19'd31) >> 5);
  endfunction

  function automatic logic is_cast_dtype_ok(input logic [3:0] dt);
    is_cast_dtype_ok = (dt == NPU_DTYPE_INT8)  || (dt == NPU_DTYPE_UINT8) ||
                       (dt == NPU_DTYPE_INT16) || (dt == NPU_DTYPE_INT32) ||
                       (dt == NPU_DTYPE_FP16);
  endfunction

  // Balanced CLZ for 32-bit unsigned (returns 0..31 when non-zero)
  function automatic logic [4:0] clz32(input logic [31:0] x);
    logic [15:0] v16;
    logic [7:0]  v8;
    logic [3:0]  v4;
    logic [4:0]  c;
    c[4] = (x[31:16] == 16'd0);
    v16  = c[4] ? x[15:0] : x[31:16];
    c[3] = (v16[15:8] == 8'd0);
    v8   = c[3] ? v16[7:0] : v16[15:8];
    c[2] = (v8[7:4] == 4'd0);
    v4   = c[2] ? v8[3:0] : v8[7:4];
    c[1] = (v4[3:2] == 2'd0);
    c[0] = c[1] ? (!v4[1] && v4[0]) : !v4[3];
    clz32 = c;
  endfunction

  // ===========================================================================
  // Main Control FSM States (4 states: IDLE -> CHK_BOUNDS -> LUT_LOAD -> RUN)
  // ===========================================================================
  typedef enum logic [1:0] {
    VEC_IDLE       = 2'd0,
    VEC_CHK_BOUNDS = 2'd1,
    VEC_LUT_LOAD   = 2'd2,
    VEC_RUN        = 2'd3
  } vec_state_e;

  vec_state_e   state_q;
  npu_vec_cmd_t cmd_q;

  // Decoded Operation Classification
  logic        is_alu4, is_fma, is_cast, is_sfu;
  logic        is_u8, is_i16, is_i32;
  logic [3:0]  cast_src_dt, cast_dst_dt;
  logic [2:0]  src_b_elem, dst_b_elem;
  logic [2:0]  sfu_bank;
  logic        dst_is_sreg, src0_is_sreg, src1_is_sreg;
  logic        row_bcast_en;
  logic [14:0] shape_rows;
  logic [15:0] shape_vlen;
  logic [15:0] shape_stride;
  logic [15:0] src0_stride_q;
  logic [15:0] dst_stride_q;

  assign is_alu4      = !cmd_q.is_vec_ext &&
                        ((cmd_q.opcode == NPU_OP_VEC_ADD) || (cmd_q.opcode == NPU_OP_VEC_SUB) ||
                         (cmd_q.opcode == NPU_OP_VEC_MUL) || (cmd_q.opcode == NPU_OP_VEC_MAX));
  assign is_fma       = !cmd_q.is_vec_ext && (cmd_q.opcode == NPU_OP_VEC_FMA);
  assign is_cast      = !cmd_q.is_vec_ext && (cmd_q.opcode == NPU_OP_VEC_CAST);
  assign is_sfu       =  cmd_q.is_vec_ext && (cmd_q.opcode == NPU_OP_VEC_SFU);

  assign is_u8        = (cmd_q.dtype == NPU_DTYPE_UINT8);
  assign is_i16       = (cmd_q.dtype == NPU_DTYPE_INT16);
  assign is_i32       = (cmd_q.dtype == NPU_DTYPE_INT32);

  assign cast_src_dt  = cmd_q.src1[3:0];
  assign cast_dst_dt  = cmd_q.dtype;
  assign src_b_elem   = is_cast ? dtype_bytes(cast_src_dt) : dtype_bytes(cmd_q.dtype);
  assign dst_b_elem   = dtype_bytes(cmd_q.dtype);
  assign sfu_bank     = cmd_q.src1[2:0];

  assign dst_is_sreg  = (cmd_q.dst  >= NPU_ADDR_SCALAR_BASE) && (cmd_q.dst  <= NPU_ADDR_SCALAR_END);
  assign src0_is_sreg = (cmd_q.src0 >= NPU_ADDR_SCALAR_BASE) && (cmd_q.src0 <= NPU_ADDR_SCALAR_END);
  assign src1_is_sreg = (is_cast || is_sfu) ? 1'b1 :
                        (cmd_q.src1_scalar ||
                         ((cmd_q.src1 >= NPU_ADDR_SCALAR_BASE) && (cmd_q.src1 <= NPU_ADDR_SCALAR_END)));

  assign row_bcast_en = cmd_q.csr_vec_shape[47];
  assign shape_rows   = cmd_q.csr_vec_shape[46:32];
  assign shape_vlen   = cmd_q.csr_vec_shape[31:16];
  assign shape_stride = cmd_q.csr_vec_shape[15:0];

  logic _unused_ok;
  assign _unused_ok = &{1'b0, VEC_LANES, cmd_i.hdr, cmd_q.hdr,
                        chk_vlen_m1[2:0], chk_last_row[2:0],
                        e1_dst_elem_k[2:0], f_src0_addr[16], f_dst_addr[16],
                        m_csa_c[47]};

  // ===========================================================================
  // 4 KB LUT_SRAM (8 x 16x256b $mem_v2) + 8-Lane 256 B Active Cache + Write-Snoop
  // ===========================================================================
  logic         lut_rd_en_c;
  logic [3:0]   lut_rd_line_c;
  logic [255:0] lut_rd_data_w;

  lut_sram_4kb u_lut_sram_4kb (
      .clk        (clk_core),
      .wr_valid_i (lut_wr_valid),
      .wr_addr_i  (lut_wr_addr),
      .wr_data_i  (lut_wr_data),
      .rd_en_i    (lut_rd_en_c),
      .rd_bank_i  (sfu_bank),
      .rd_line_i  (lut_rd_line_c),
      .rd_data_o  (lut_rd_data_w)
  );

  // 256 B active LUT cache (NO async reset — strictly gated by active_lut_valid_q)
  logic [255:0][7:0] active_lut_cache_q;
  logic              active_lut_valid_q;
  logic [2:0]        active_lut_bank_q;

  // 8-cycle cold-load control registers
  logic [3:0] lut_load_req_q; // 0..8 (issues reads 0..7)
  logic       lut_load_rsp_vld_q;
  logic [2:0] lut_load_rsp_idx_q;

  logic lut_snoop_hit_active;
  logic lut_snoop_hit_target;
  assign lut_snoop_hit_active = lut_wr_valid && (lut_wr_addr[6:4] == active_lut_bank_q);
  assign lut_snoop_hit_target = lut_wr_valid && (lut_wr_addr[6:4] == sfu_bank);

  assign lut_rd_en_c   = (state_q == VEC_LUT_LOAD) && !lut_load_req_q[3] && !lut_snoop_hit_target;
  assign lut_rd_line_c = {1'b0, lut_load_req_q[2:0]};

  // ===========================================================================
  // Pre-Registered Split Bounds-Check Multipliers (8x16 + 7x16 -> ltp <= 55!)
  // ===========================================================================
  logic        cmd_i_is_cast;
  logic [2:0]  cmd_i_src_b, cmd_i_dst_b;
  logic [15:0] cmd_i_min_s_src, cmd_i_min_s_dst;
  logic [15:0] cmd_i_eff_s_src, cmd_i_eff_s_dst;
  logic [14:0] cmd_i_last_row;

  assign cmd_i_is_cast   = !cmd_i.is_vec_ext && (cmd_i.opcode == NPU_OP_VEC_CAST);
  assign cmd_i_src_b     = cmd_i_is_cast ? dtype_bytes(cmd_i.src1[3:0]) : dtype_bytes(cmd_i.dtype);
  assign cmd_i_dst_b     = dtype_bytes(cmd_i.dtype);
  assign cmd_i_min_s_src = calc_min_stride(cmd_i.csr_vec_shape[31:16], cmd_i_src_b);
  assign cmd_i_min_s_dst = calc_min_stride(cmd_i.csr_vec_shape[31:16], cmd_i_dst_b);
  assign cmd_i_eff_s_src = (cmd_i.csr_vec_shape[15:0] != 16'd0) ? cmd_i.csr_vec_shape[15:0] : cmd_i_min_s_src;
  assign cmd_i_eff_s_dst = (cmd_i.csr_vec_shape[15:0] != 16'd0) ? cmd_i.csr_vec_shape[15:0] : cmd_i_min_s_dst;
  assign cmd_i_last_row  = (cmd_i.csr_vec_shape[46:32] != 15'd0) ? (cmd_i.csr_vec_shape[46:32] - 15'd1) : 15'd0;

  logic [23:0] chk_src_lo_q, chk_dst_lo_q;
  logic [22:0] chk_src_hi_q, chk_dst_hi_q;
  logic [15:0] chk_min_s_src_q, chk_min_s_dst_q;

  // Illegal Instruction & Bounds Check Combinational Logic (evaluated in VEC_CHK_BOUNDS)
  logic        cmd_empty_2d;
  logic        cmd_illegal_c;
  logic [14:0] chk_last_row;
  logic [15:0] chk_vlen_m1;
  logic [15:0] chk_src0_last_line, chk_dst_last_line, chk_last_bcast_off;
  logic [31:0] chk_src_span, chk_dst_span;
  logic [31:0] chk_src0_max, chk_src1_max, chk_dst_max;
  logic        chk_bounds_oob;

  assign cmd_empty_2d = !dst_is_sreg && ((shape_rows == 15'd0) || (shape_vlen == 16'd0));

  always_comb begin
    cmd_illegal_c = 1'b0;

    // Address range checks (S0..S3 RO dst, or > 0xF0FF)
    if ((cmd_q.dst >= NPU_ADDR_SCALAR_BASE && cmd_q.dst < (NPU_ADDR_SCALAR_BASE + 16'd4)) ||
        (cmd_q.dst > NPU_ADDR_SCALAR_END) ||
        (cmd_q.src0 > NPU_ADDR_SCALAR_END)) begin
      cmd_illegal_c = 1'b1;
    end

    if (is_alu4) begin
      if (!(cmd_q.dtype == NPU_DTYPE_INT8 || cmd_q.dtype == NPU_DTYPE_UINT8 ||
            cmd_q.dtype == NPU_DTYPE_INT32) ||
          ((cmd_q.opcode == NPU_OP_VEC_MAX) && cmd_q.sat_en) ||
          (cmd_q.src1 > NPU_ADDR_SCALAR_END) ||
          (cmd_q.src1_scalar && (cmd_q.src1 < NPU_ADDR_SCALAR_BASE || cmd_q.src1 > NPU_ADDR_SCALAR_END))) begin
        cmd_illegal_c = 1'b1;
      end
    end else if (is_fma) begin
      if (!(cmd_q.dtype == NPU_DTYPE_INT8  || cmd_q.dtype == NPU_DTYPE_UINT8 ||
            cmd_q.dtype == NPU_DTYPE_INT16 || cmd_q.dtype == NPU_DTYPE_INT32) ||
          (cmd_q.src1 > NPU_ADDR_SCALAR_END) ||
          (cmd_q.src1_scalar && (cmd_q.src1 < NPU_ADDR_SCALAR_BASE || cmd_q.src1 > NPU_ADDR_SCALAR_END))) begin
        cmd_illegal_c = 1'b1;
      end
    end else if (is_cast) begin
      if (!is_cast_dtype_ok(cast_dst_dt) || !is_cast_dtype_ok(cast_src_dt) ||
          (cmd_q.src1[15:5] != 11'd0) ||
          (cmd_q.round_mode[1] != 1'b0) ||
          row_bcast_en ||
          (!dst_is_sreg && !cmd_empty_2d && (shape_stride != 16'd0) &&
           ((shape_stride < chk_min_s_src_q) || (shape_stride < chk_min_s_dst_q)))) begin
        cmd_illegal_c = 1'b1;
      end
    end else if (is_sfu) begin
      if (!(cmd_q.dtype == NPU_DTYPE_INT8 || cmd_q.dtype == NPU_DTYPE_UINT8) ||
          (cmd_q.src1[15:4] != 12'd0) ||
          (cmd_q.src1[3:0] < NPU_SFU_LUT_FUNC_BASE) ||
          row_bcast_en) begin
        cmd_illegal_c = 1'b1;
      end
    end else begin
      cmd_illegal_c = 1'b1;
    end
  end

  assign chk_last_row       = (shape_rows != 15'd0) ? (shape_rows - 15'd1) : 15'd0;
  assign chk_vlen_m1        = (shape_vlen != 16'd0) ? (shape_vlen - 16'd1) : 16'd0;
  assign chk_src0_last_line = (src_b_elem == 3'd4) ? {3'd0, chk_vlen_m1[15:3]} :
                              (src_b_elem == 3'd2) ? {4'd0, chk_vlen_m1[15:4]} :
                                                     {5'd0, chk_vlen_m1[15:5]};
  assign chk_dst_last_line  = (dst_b_elem == 3'd4) ? {3'd0, chk_vlen_m1[15:3]} :
                              (dst_b_elem == 3'd2) ? {4'd0, chk_vlen_m1[15:4]} :
                                                     {5'd0, chk_vlen_m1[15:5]};
  assign chk_last_bcast_off = (src_b_elem == 3'd4) ? {4'd0, chk_last_row[14:3]} :
                              (src_b_elem == 3'd2) ? {5'd0, chk_last_row[14:4]} :
                                                     {6'd0, chk_last_row[14:5]};

  assign chk_src_span = {8'd0, chk_src_lo_q} + {1'b0, chk_src_hi_q, 8'd0};
  assign chk_dst_span = {8'd0, chk_dst_lo_q} + {1'b0, chk_dst_hi_q, 8'd0};

  assign chk_src0_max = {16'd0, cmd_q.src0} +
                        (dst_is_sreg ? 32'd0 : (chk_src_span + {16'd0, chk_src0_last_line}));
  assign chk_src1_max = {16'd0, cmd_q.src1} +
                        (dst_is_sreg ? 32'd0
                                     : (row_bcast_en ? {16'd0, chk_last_bcast_off}
                                                     : (chk_src_span + {16'd0, chk_src0_last_line})));
  assign chk_dst_max  = {16'd0, cmd_q.dst} +
                        (dst_is_sreg ? 32'd0 : (chk_dst_span + {16'd0, chk_dst_last_line}));

  assign chk_bounds_oob = (!src0_is_sreg && (chk_src0_max >= L1_MAX_LINES)) ||
                          (!src1_is_sreg && (chk_src1_max >= L1_MAX_LINES)) ||
                          (!dst_is_sreg  && (chk_dst_max  >= L1_MAX_LINES));

  // ===========================================================================
  // Stage 0 Fetch & 4-Entry Line-Group Queue (Packed Storage -> 0 Replacing Memory)
  // ===========================================================================
  logic [14:0] f_row_q;
  logic [15:0] f_elem_q;          // starting element offset within row
  logic [15:0] f_line_q;          // source line offset within row (0, 1, 2, ...)
  logic [16:0] f_row_base_src0_q; // 17-bit unsigned recurrence base
  logic [16:0] f_row_base_src1_q;
  logic [16:0] f_row_base_dst_q;
  logic [1:0]  f_sub_q;           // 0: rd0, 1: rd1, 2: rd2 (FMA dst_old)
  logic        f_done_q;

  // Row-broadcast 1-line cache
  logic [255:0] bcast_line_q;
  logic [15:0]  bcast_addr_q;
  logic         bcast_vld_q;
  logic         bcast_pend_q;

  // M7 1-cycle sync read response tracking
  logic         m7_inflight_q;
  logic [1:0]   m7_rsp_slot_q;
  logic [1:0]   m7_rsp_op_q;      // 0: op0(src0), 1: op1(src1), 2: op2(dst_old)
  logic         m7_rsp_is_bcast_q;

  // 4-entry Line-Group Queue (packed registers; bulk payloads have NO async reset)
  logic [3:0][255:0] lg_op0_q;
  logic [3:0][255:0] lg_op1_q;
  logic [3:0][255:0] lg_op2_q;       // VEC_FMA dst_old
  logic [3:0][15:0]  lg_dst_row_q;   // dst row base (CAST) or dst line (ALU4/FMA/SFU)
  logic [3:0][15:0]  lg_elem_q;      // starting element offset within row (for CAST)
  logic [3:0][4:0]   lg_bcast_byte_q;
  logic [3:0][5:0]   lg_rem_q;       // elements in this line-group: 1..32 / 1..16 / 1..8
  logic [3:0]        lg_op0_vld_q;
  logic [3:0]        lg_op1_vld_q;
  logic [3:0]        lg_op2_vld_q;
  logic [1:0]        lg_wr_ptr_q;
  logic [1:0]        lg_rd_ptr_q;
  logic [2:0]        lg_alloc_cnt_q; // 0..4 allocated slots

  // Latched scalar DST value for 1-Lane scalar VEC_FMA (captured during VEC_CHK_BOUNDS)
  logic [31:0]       sreg_dst_val_q;

  // Fetch Addresses (17-bit unsigned addition, zero multipliers)
  logic [15:0] f_bcast_line_off;
  logic [4:0]  f_bcast_byte_off;
  logic [16:0] f_src0_addr, f_src1_addr, f_dst_addr;
  logic [15:0] f_rem_row;
  logic [5:0]  f_lg_step;
  logic [5:0]  f_lg_rem;

  assign f_bcast_line_off = (src_b_elem == 3'd4) ? {4'd0, f_row_q[14:3]} :
                            (src_b_elem == 3'd2) ? {5'd0, f_row_q[14:4]} :
                                                   {6'd0, f_row_q[14:5]};
  assign f_bcast_byte_off = (src_b_elem == 3'd4) ? {f_row_q[2:0], 2'b00} :
                            (src_b_elem == 3'd2) ? {f_row_q[3:0], 1'b0}  :
                                                   f_row_q[4:0];
  assign f_src0_addr      = f_row_base_src0_q + {1'b0, f_line_q};
  assign f_src1_addr      = row_bcast_en ? ({1'b0, cmd_q.src1} + {1'b0, f_bcast_line_off})
                                         : (f_row_base_src1_q + {1'b0, f_line_q});
  assign f_dst_addr       = f_row_base_dst_q + {1'b0, f_line_q};

  assign f_lg_step        = (src_b_elem == 3'd4) ? 6'd8 :
                            (src_b_elem == 3'd2) ? 6'd16 : 6'd32;
  assign f_rem_row        = (shape_vlen > f_elem_q) ? (shape_vlen - f_elem_q) : 16'd0;
  assign f_lg_rem         = dst_is_sreg ? 6'd1 :
                            ((f_rem_row >= {10'd0, f_lg_step}) ? f_lg_step : f_rem_row[5:0]);

  logic f_bcast_hit, f_bcast_wait;
  logic f_need_rd0, f_need_rd1, f_need_rd2;
  logic f_can_step;

  assign f_bcast_hit  = row_bcast_en && !src1_is_sreg && bcast_vld_q && ({1'b0, bcast_addr_q} == f_src1_addr);
  assign f_bcast_wait = row_bcast_en && !src1_is_sreg && bcast_pend_q && ({1'b0, bcast_addr_q} == f_src1_addr);
  assign f_need_rd0   = !src0_is_sreg;
  assign f_need_rd1   = !src1_is_sreg && !f_bcast_hit;
  assign f_need_rd2   = is_fma && !dst_is_sreg;
  assign f_can_step   = (state_q == VEC_RUN) && !f_done_q && (lg_alloc_cnt_q < 3'd4);

  logic f_issue_rd0, f_issue_rd1, f_issue_rd2, f_alloc_now;
  always_comb begin
    f_issue_rd0 = 1'b0;
    f_issue_rd1 = 1'b0;
    f_issue_rd2 = 1'b0;
    f_alloc_now = 1'b0;
    if (f_can_step) begin
      case (f_sub_q)
        2'd0: begin
          if (f_need_rd0) begin
            f_issue_rd0 = 1'b1;
          end else if (f_need_rd1) begin
            if (!f_bcast_wait) f_issue_rd1 = 1'b1;
          end else if (f_need_rd2) begin
            f_issue_rd2 = 1'b1;
          end else begin
            f_alloc_now = 1'b1;
          end
        end
        2'd1: begin
          if (f_need_rd1) begin
            if (!f_bcast_wait) f_issue_rd1 = 1'b1;
          end else if (f_need_rd2) begin
            f_issue_rd2 = 1'b1;
          end else begin
            f_alloc_now = 1'b1;
          end
        end
        2'd2: begin
          if (f_need_rd2) f_issue_rd2 = 1'b1;
          else            f_alloc_now = 1'b1;
        end
        default: begin end
      endcase
    end
  end

  assign l1_rd_valid_o = f_issue_rd0 || f_issue_rd1 || f_issue_rd2;
  assign l1_rd_addr_o  = f_issue_rd0 ? f_src0_addr[15:0] :
                         f_issue_rd1 ? f_src1_addr[15:0] :
                                       f_dst_addr[15:0];

  logic m7_fire;
  assign m7_fire = l1_rd_valid_o && l1_rd_ready_i;

  logic f_slot_alloc;
  assign f_slot_alloc = f_alloc_now ||
                        (f_issue_rd0 && m7_fire && !f_need_rd1 && !f_bcast_wait && !f_need_rd2) ||
                        (f_issue_rd1 && m7_fire && !f_need_rd2) ||
                        (f_issue_rd2 && m7_fire);

  // ===========================================================================
  // Scalar RF Read Connections (0-cycle comb read; VEC_CHK_BOUNDS reads dst for scalar FMA)
  // ===========================================================================
  assign sreg_rd0_idx_o = (state_q == VEC_CHK_BOUNDS) ? cmd_q.dst[7:0] : cmd_q.src0[7:0];
  assign sreg_rd1_idx_o = cmd_q.src1[7:0];

  // ===========================================================================
  // 3-Stage Balanced Execution Pipeline (E1 -> E2 -> E3 -> M8 / Sreg)
  // ===========================================================================
  logic [1:0] e1_beat_q; // sub-beat within line-group (0..1 for 16-lane 8b, 0..3 for 8-lane CAST/SFU)

  logic lg_head_ready;
  assign lg_head_ready = (state_q == VEC_RUN) && (lg_alloc_cnt_q != 3'd0) &&
                         lg_op0_vld_q[lg_rd_ptr_q] &&
                         lg_op1_vld_q[lg_rd_ptr_q] &&
                         lg_op2_vld_q[lg_rd_ptr_q];

  // E1 -> E2 Pipeline Registers (NO async reset on bulk datapath payloads)
  logic               e1_vld_q;
  logic [15:0]        e1_dst_q;
  logic [1:0]         e1_dst_slot_q;  // 8B quarter-line slot inside dst line (0..3; bit[1]=half)
  logic [4:0]         e1_vlanes_q;
  logic [15:0][17:0]  e1_i8_p_q;      // 16 x signed 18b (INT8/UINT8 ADD/SUB/MUL/MAX or FMA a*b)
  logic [15:0][8:0]   e1_i8_c_q;      // 16 x signed 9b (INT8/UINT8 FMA dst_old)
  logic [15:0][31:0]  e1_i16_p_q;     // 16 x signed 32b (INT16 FMA a*b)
  logic [15:0][15:0]  e1_i16_c_q;     // 16 x signed 16b (INT16 FMA dst_old)
  logic [7:0][48:0]   e1_i32_p0_q;    // 8 x signed 49b (INT32 ADD/SUB/MAX or MUL/FMA a_lo*b)
  logic [7:0][47:0]   e1_i32_p1_q;    // 8 x signed 48b (INT32 MUL/FMA a_hi*b)
  logic [7:0][31:0]   e1_i32_c_q;     // 8 x signed 32b (INT32 FMA dst_old)
  logic [7:0][31:0]   e1_cast_val_q;  // 8 x 32b (Int val / abs32 for Int->FP16 / FP16 in [15:0])
  logic [7:0][4:0]    e1_cast_lzc_q;  // 8 x 5b CLZ for Int->FP16
  logic [7:0]         e1_cast_sgn_q;  // 8 x 1b sign for Int->FP16
  logic [7:0][7:0]    e1_sfu_q;       // 8 x 8b LUT output

  // E2 -> E3 Pipeline Registers
  logic               e2_vld_q;
  logic [15:0]        e2_dst_q;
  logic [1:0]         e2_dst_slot_q;
  logic [4:0]         e2_vlanes_q;
  logic [15:0][18:0]  e2_i8_q;        // 16 x signed 19b exact sum
  logic [15:0][32:0]  e2_i16_q;       // 16 x signed 33b exact sum
  logic [7:0][63:0]   e2_i32_q;       // 8 x signed 64b exact sum
  logic [7:0][31:0]   e2_cast_q;      // 8 x 32b (rounded Int or FP16 in [15:0])
  logic [7:0]         e2_cast_inf_q;  // 8 x 1b FP16->Int infinity flag
  logic [7:0]         e2_cast_isgn_q; // 8 x 1b FP16->Int infinity sign
  logic [7:0][7:0]    e2_sfu_q;       // 8 x 8b LUT output

  // E3 -> M8 / Sreg Output Registers
  logic               e3_vld_q;
  logic [15:0]        e3_dst_q;
  logic [255:0]       e3_line_q;
  logic [31:0]        e3_strb_q;
  logic               sreg_wr_en_q;
  logic [31:0]        res_scalar_q;
  logic               fault_oob_q;
  logic               fault_illegal_q;

  // Flow Control
  logic m8_fire;
  logic e3_ready, e3_fire;
  logic e2_ready, e2_fire;
  logic e1_ready, e1_fire;
  logic e1_pop_slot;

  assign m8_fire  = l1_wr_valid_o && l1_wr_ready_i;
  assign e3_ready = dst_is_sreg || !e3_vld_q || m8_fire;
  assign e3_fire  = e2_vld_q && e3_ready;
  assign e2_ready = !e2_vld_q || e3_ready;
  assign e2_fire  = e1_vld_q && e2_ready;
  assign e1_ready = !e1_vld_q || e2_ready;
  assign e1_fire  = lg_head_ready && e1_ready;

  // Beat stepping & destination address calculation at E1
  logic [5:0]  e1_head_rem;
  logic        e1_is_8lane_beat;
  logic [5:0]  e1_beat_off_elems;
  logic [5:0]  e1_rem_after_off;
  logic [4:0]  e1_cur_vlanes;
  logic        e1_last_beat;
  logic [15:0] e1_dst_elem_k;
  logic [15:0] e1_cur_dst_line;
  logic [1:0]  e1_cur_dst_slot;

  assign e1_head_rem      = lg_rem_q[lg_rd_ptr_q];
  assign e1_is_8lane_beat = is_cast || is_sfu;

  always_comb begin
    if (dst_is_sreg) begin
      e1_beat_off_elems = 6'd0;
      e1_rem_after_off  = 6'd1;
      e1_cur_vlanes     = 5'd1;
      e1_last_beat      = 1'b1;
    end else if (e1_is_8lane_beat) begin
      e1_beat_off_elems = {1'b0, e1_beat_q, 3'b000}; // 0, 8, 16, 24
      e1_rem_after_off  = e1_head_rem - e1_beat_off_elems;
      e1_cur_vlanes     = (e1_rem_after_off >= 6'd8) ? 5'd8 : e1_rem_after_off[4:0];
      e1_last_beat      = ((e1_beat_off_elems + 6'd8) >= e1_head_rem);
    end else if (is_i32 || is_i16) begin
      e1_beat_off_elems = 6'd0;
      e1_rem_after_off  = e1_head_rem;
      e1_cur_vlanes     = e1_head_rem[4:0];
      e1_last_beat      = 1'b1;
    end else begin
      // 16-lane INT8/UINT8 (up to 2 beats of 16)
      e1_beat_off_elems = e1_beat_q[0] ? 6'd16 : 6'd0;
      e1_rem_after_off  = e1_head_rem - e1_beat_off_elems;
      e1_cur_vlanes     = (e1_rem_after_off >= 6'd16) ? 5'd16 : e1_rem_after_off[4:0];
      e1_last_beat      = e1_beat_q[0] || (e1_head_rem <= 6'd16);
    end
  end

  assign e1_pop_slot = e1_fire && e1_last_beat;

  assign e1_dst_elem_k = lg_elem_q[lg_rd_ptr_q] + {11'd0, e1_beat_q, 3'b000};
  always_comb begin
    if (is_cast) begin
      if (dst_b_elem == 3'd4) begin
        e1_cur_dst_line = lg_dst_row_q[lg_rd_ptr_q] + {3'd0, e1_dst_elem_k[15:3]};
        e1_cur_dst_slot = 2'd0;
      end else if (dst_b_elem == 3'd2) begin
        e1_cur_dst_line = lg_dst_row_q[lg_rd_ptr_q] + {4'd0, e1_dst_elem_k[15:4]};
        e1_cur_dst_slot = {e1_dst_elem_k[3], 1'b0};
      end else begin
        e1_cur_dst_line = lg_dst_row_q[lg_rd_ptr_q] + {5'd0, e1_dst_elem_k[15:5]};
        e1_cur_dst_slot = e1_dst_elem_k[4:3];
      end
    end else if (is_sfu) begin
      e1_cur_dst_line = lg_dst_row_q[lg_rd_ptr_q];
      e1_cur_dst_slot = e1_beat_q;
    end else if (is_i32 || is_i16) begin
      e1_cur_dst_line = lg_dst_row_q[lg_rd_ptr_q];
      e1_cur_dst_slot = 2'd0;
    end else begin
      e1_cur_dst_line = lg_dst_row_q[lg_rd_ptr_q];
      e1_cur_dst_slot = {e1_beat_q[0], 1'b0};
    end
  end

  // ===========================================================================
  // Stage E1 Combinational Datapath (Unpack / Split-Mul / LUT Lookup / Cast CLZ)
  // ===========================================================================
  logic [15:0][17:0]  e1_i8_p_next;
  logic [15:0][8:0]   e1_i8_c_next;
  logic [15:0][31:0]  e1_i16_p_next;
  logic [15:0][15:0]  e1_i16_c_next;
  logic [7:0][48:0]   e1_i32_p0_next;
  logic [7:0][47:0]   e1_i32_p1_next;
  logic [7:0][31:0]   e1_i32_c_next;
  logic [7:0][31:0]   e1_cast_val_next;
  logic [7:0][4:0]    e1_cast_lzc_next;
  logic [7:0]         e1_cast_sgn_next;
  logic [7:0][7:0]    e1_sfu_next;

  logic [255:0]       cur_op0, cur_op1, cur_op2;
  logic [4:0]         cur_bcast_b;
  logic [127:0]       cur_op0_h16, cur_op1_h16, cur_op2_h16;
  logic [63:0]        cur_op0_q8;

  assign cur_op0     = lg_op0_q[lg_rd_ptr_q];
  assign cur_op1     = lg_op1_q[lg_rd_ptr_q];
  assign cur_op2     = lg_op2_q[lg_rd_ptr_q];
  assign cur_bcast_b = lg_bcast_byte_q[lg_rd_ptr_q];
  assign cur_op0_h16 = e1_beat_q[0] ? cur_op0[255:128] : cur_op0[127:0];
  assign cur_op1_h16 = e1_beat_q[0] ? cur_op1[255:128] : cur_op1[127:0];
  assign cur_op2_h16 = e1_beat_q[0] ? cur_op2[255:128] : cur_op2[127:0];
  always_comb begin
    case (e1_beat_q)
      2'd0:    cur_op0_q8 = cur_op0[63:0];
      2'd1:    cur_op0_q8 = cur_op0[127:64];
      2'd2:    cur_op0_q8 = cur_op0[191:128];
      default: cur_op0_q8 = cur_op0[255:192];
    endcase
  end

  // Temporaries for E1 combinational loop
  logic [7:0]         v_a8u, v_b8u, v_c8u, v_lut_idx;
  logic signed [8:0]  v_a9, v_b9, v_c9;
  logic signed [17:0] v_r18;
  logic signed [15:0] v_a16, v_b16, v_c16;
  logic signed [31:0] v_a32, v_b32, v_c32;
  logic signed [32:0] v_r33;
  logic signed [48:0] v_p0;
  logic signed [47:0] v_p1;
  logic [31:0]        c_raw32, c_abs32;
  logic [15:0]        c_raw16;
  logic [7:0]         c_raw8;

  always_comb begin
    e1_i8_p_next     = '0;
    e1_i8_c_next     = '0;
    e1_i16_p_next    = '0;
    e1_i16_c_next    = '0;
    e1_i32_p0_next   = '0;
    e1_i32_p1_next   = '0;
    e1_i32_c_next    = '0;
    e1_cast_val_next = '0;
    e1_cast_lzc_next = '0;
    e1_cast_sgn_next = '0;
    e1_sfu_next      = '0;

    v_a8u     = 8'd0;
    v_b8u     = 8'd0;
    v_c8u     = 8'd0;
    v_lut_idx = 8'd0;
    v_a9      = 9'sd0;
    v_b9      = 9'sd0;
    v_c9      = 9'sd0;
    v_r18     = 18'sd0;
    v_a16     = 16'sd0;
    v_b16     = 16'sd0;
    v_c16     = 16'sd0;
    v_a32     = 32'sd0;
    v_b32     = 32'sd0;
    v_c32     = 32'sd0;
    v_r33     = 33'sd0;
    v_p0      = 49'sd0;
    v_p1      = 48'sd0;
    c_raw32   = 32'd0;
    c_abs32   = 32'd0;
    c_raw16   = 16'd0;
    c_raw8    = 8'd0;

    if (is_sfu) begin
      // 8-Lane zero-adder raw 8-bit index into 256B active LUT cache (static slice)
      for (int l = 0; l < 8; l = l + 1) begin
        v_lut_idx      = src0_is_sreg ? sreg_rd0_data_i[7:0] : cur_op0_q8[l*8 +: 8];
        e1_sfu_next[l] = active_lut_cache_q[v_lut_idx];
      end
    end else if (is_cast) begin
      // 8-Lane VEC_CAST Stage 1: unpack source dtype (static slice) + sign/abs/CLZ for Int->FP16
      for (int l = 0; l < 8; l = l + 1) begin
        case (cast_src_dt)
          NPU_DTYPE_INT8: begin
            c_raw8  = src0_is_sreg ? sreg_rd0_data_i[7:0] : cur_op0_q8[l*8 +: 8];
            c_raw32 = {{24{c_raw8[7]}}, c_raw8};
          end
          NPU_DTYPE_UINT8: begin
            c_raw8  = src0_is_sreg ? sreg_rd0_data_i[7:0] : cur_op0_q8[l*8 +: 8];
            c_raw32 = {24'd0, c_raw8};
          end
          NPU_DTYPE_INT16: begin
            c_raw16 = src0_is_sreg ? sreg_rd0_data_i[15:0] : cur_op0_h16[l*16 +: 16];
            c_raw32 = {{16{c_raw16[15]}}, c_raw16};
          end
          NPU_DTYPE_FP16: begin
            c_raw16 = src0_is_sreg ? sreg_rd0_data_i[15:0] : cur_op0_h16[l*16 +: 16];
            c_raw32 = {16'd0, c_raw16};
          end
          default: begin // NPU_DTYPE_INT32
            c_raw32 = src0_is_sreg ? sreg_rd0_data_i : cur_op0[l*32 +: 32];
          end
        endcase

        if ((cast_src_dt != NPU_DTYPE_FP16) && (cast_dst_dt == NPU_DTYPE_FP16)) begin
          e1_cast_sgn_next[l] = c_raw32[31];
          c_abs32             = c_raw32[31] ? (~c_raw32 + 32'd1) : c_raw32;
          e1_cast_val_next[l] = c_abs32;
          e1_cast_lzc_next[l] = clz32(c_abs32);
        end else begin
          e1_cast_sgn_next[l] = 1'b0;
          e1_cast_val_next[l] = c_raw32;
          e1_cast_lzc_next[l] = 5'd0;
        end
      end
    end else if (is_i16) begin
      // 16-Lane INT16 VEC_FMA Stage 1: 16s x 16s -> 32s + pass c16
      for (int l = 0; l < 16; l = l + 1) begin
        v_a16 = src0_is_sreg ? $signed(sreg_rd0_data_i[15:0]) : $signed(cur_op0[l*16 +: 16]);
        if (src1_is_sreg)      v_b16 = $signed(sreg_rd1_data_i[15:0]);
        else if (row_bcast_en) v_b16 = $signed(cur_op1[cur_bcast_b*8 +: 16]);
        else                   v_b16 = $signed(cur_op1[l*16 +: 16]);
        v_c16 = dst_is_sreg  ? $signed(sreg_dst_val_q[15:0]) : $signed(cur_op2[l*16 +: 16]);

        e1_i16_p_next[l] = $signed({{16{v_a16[15]}}, v_a16}) * $signed({{16{v_b16[15]}}, v_b16});
        e1_i16_c_next[l] = v_c16;
      end
    end else if (is_i32) begin
      // 8-Lane INT32 ALU/FMA Stage 1: split 17s x 32s and 16s x 32s partial products
      for (int l = 0; l < 8; l = l + 1) begin
        v_a32 = src0_is_sreg ? $signed(sreg_rd0_data_i) : $signed(cur_op0[l*32 +: 32]);
        if (src1_is_sreg)      v_b32 = $signed(sreg_rd1_data_i);
        else if (row_bcast_en) v_b32 = $signed(cur_op1[cur_bcast_b*8 +: 32]);
        else                   v_b32 = $signed(cur_op1[l*32 +: 32]);
        v_c32 = dst_is_sreg  ? $signed(sreg_dst_val_q) : $signed(cur_op2[l*32 +: 32]);

        e1_i32_c_next[l] = v_c32;
        if ((cmd_q.opcode == NPU_OP_VEC_MUL) || is_fma) begin
          v_p0              = $signed({33'd0, v_a32[15:0]}) * $signed({{17{v_b32[31]}}, v_b32});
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
    end else begin
      // 16-Lane INT8 / UINT8 ALU & FMA Stage 1 (static half-line slice)
      for (int l = 0; l < 16; l = l + 1) begin
        v_a8u  = src0_is_sreg ? sreg_rd0_data_i[7:0] : cur_op0_h16[l*8 +: 8];
        if (src1_is_sreg)      v_b8u = sreg_rd1_data_i[7:0];
        else if (row_bcast_en) v_b8u = cur_op1[cur_bcast_b*8 +: 8];
        else                   v_b8u = cur_op1_h16[l*8 +: 8];
        v_c8u  = dst_is_sreg  ? sreg_dst_val_q[7:0] : cur_op2_h16[l*8 +: 8];

        v_a9 = is_u8 ? $signed({1'b0, v_a8u}) : $signed({v_a8u[7], v_a8u});
        v_b9 = is_u8 ? $signed({1'b0, v_b8u}) : $signed({v_b8u[7], v_b8u});
        v_c9 = is_u8 ? $signed({1'b0, v_c8u}) : $signed({v_c8u[7], v_c8u});

        case (cmd_q.opcode)
          NPU_OP_VEC_ADD: v_r18 = {{9{v_a9[8]}}, v_a9} + {{9{v_b9[8]}}, v_b9};
          NPU_OP_VEC_SUB: v_r18 = {{9{v_a9[8]}}, v_a9} - {{9{v_b9[8]}}, v_b9};
          NPU_OP_VEC_MUL,
          NPU_OP_VEC_FMA: v_r18 = {{9{v_a9[8]}}, v_a9} * {{9{v_b9[8]}}, v_b9};
          NPU_OP_VEC_MAX: v_r18 = (v_a9 > v_b9) ? {{9{v_a9[8]}}, v_a9} : {{9{v_b9[8]}}, v_b9};
          default:        v_r18 = 18'sd0;
        endcase
        e1_i8_p_next[l] = v_r18;
        e1_i8_c_next[l] = v_c9;
      end
    end
  end

  // ===========================================================================
  // Stage E2 Combinational Datapath: Wide Recombine & FMA CSA Add / CAST Shift+Round
  // ===========================================================================
  logic [15:0][18:0]  e2_i8_next;
  logic [15:0][32:0]  e2_i16_next;
  logic [7:0][63:0]   e2_i32_next;
  logic [7:0][31:0]   e2_cast_next;
  logic [7:0]         e2_cast_inf_next;
  logic [7:0]         e2_cast_isgn_next;

  // Temporaries for E2
  logic signed [48:0] m_p0;
  logic signed [47:0] m_p1;
  logic [31:0]        m_c32;
  logic [16:0]        m_lo17;
  logic [47:0]        m_p0_hi, m_c_hi, m_csa_s, m_csa_c, m_hi48;

  // CAST Stage 2 temporaries
  logic               c_is_rtz;
  logic [31:0]        c_abs_in;
  logic [30:0]        c_norm_lo;
  logic [4:0]         c_lzc, c_msb;
  logic [9:0]         c_m10;
  logic               c_g, c_st, c_inc;
  logic [5:0]         c_exp_raw;
  logic [15:0]        c_em_sum, c_h16;
  logic               c_hs, c_h_nan, c_h_inf, c_h_zero;
  logic [4:0]         c_he;
  logic [9:0]         c_hm;
  logic [3:0]         c_rsh, c_lsh;
  logic [10:0]        c_sig11, c_sig11_l;
  logic [15:0]        c_imag, c_mfin;

  assign c_is_rtz = (cmd_q.round_mode == NPU_RMODE_RTZ);

  always_comb begin
    e2_i8_next        = '0;
    e2_i16_next       = '0;
    e2_i32_next       = '0;
    e2_cast_next      = '0;
    e2_cast_inf_next  = '0;
    e2_cast_isgn_next = '0;

    m_p0     = 49'sd0; m_p1 = 48'sd0; m_c32 = 32'd0; m_lo17 = 17'd0;
    m_p0_hi  = 48'd0;  m_c_hi = 48'd0; m_csa_s = 48'd0; m_csa_c = 48'd0; m_hi48 = 48'd0;
    c_abs_in = 32'd0;  c_norm_lo = 31'd0; c_lzc = 5'd0; c_msb = 5'd0;
    c_m10    = 10'd0;  c_g = 1'b0; c_st = 1'b0; c_inc = 1'b0;
    c_exp_raw = 6'd0;  c_em_sum = 16'd0; c_h16 = 16'd0;
    c_hs     = 1'b0;   c_h_nan = 1'b0; c_h_inf = 1'b0; c_h_zero = 1'b0;
    c_he     = 5'd0;   c_hm = 10'd0; c_rsh = 4'd0; c_lsh = 4'd0;
    c_sig11  = 11'd0;  c_sig11_l = 11'd0; c_imag = 16'd0; c_mfin = 16'd0;

    if (is_cast) begin
      for (int l = 0; l < 8; l = l + 1) begin
        if ((cast_src_dt != NPU_DTYPE_FP16) && (cast_dst_dt == NPU_DTYPE_FP16)) begin
          // Int -> FP16 (shift + RNE/RTZ round + overflow handling)
          c_abs_in = e1_cast_val_q[l];
          c_lzc    = e1_cast_lzc_q[l];
          if (c_abs_in == 32'd0) begin
            e2_cast_next[l] = 32'h0000_0000;
          end else begin
            c_msb     = 5'd31 - c_lzc;
            c_norm_lo = 31'(c_abs_in << c_lzc);
            c_m10     = c_norm_lo[30:21];
            c_g       = c_norm_lo[20];
            c_st      = |c_norm_lo[19:0];
            c_inc     = (!c_is_rtz) && c_g && (c_st || c_m10[0]);
            c_exp_raw = {1'b0, c_msb} + 6'd15;
            c_em_sum  = {c_exp_raw, c_m10} + {15'd0, c_inc};
            if (c_em_sum[15:10] >= 6'd31) begin
              // RNE |v|>=65520: sat=1 -> +-65504, sat=0 -> +-Inf; RTZ always +-65504
              if (c_is_rtz || cmd_q.sat_en) begin
                e2_cast_next[l] = {16'd0, e1_cast_sgn_q[l], 5'h1E, 10'h3FF};
              end else begin
                e2_cast_next[l] = {16'd0, e1_cast_sgn_q[l], 5'h1F, 10'd0};
              end
            end else begin
              e2_cast_next[l] = {16'd0, e1_cast_sgn_q[l], c_em_sum[14:0]};
            end
          end
        end else if ((cast_src_dt == NPU_DTYPE_FP16) && (cast_dst_dt != NPU_DTYPE_FP16)) begin
          // FP16 -> Int (exact RNE/RTZ integer in [-65504, +65504]; NaN->0; +-Inf flagged)
          c_h16    = e1_cast_val_q[l][15:0];
          c_hs     = c_h16[15];
          c_he     = c_h16[14:10];
          c_hm     = c_h16[9:0];
          c_h_nan  = (c_he == 5'h1F) && (c_hm != 10'd0);
          c_h_inf  = (c_he == 5'h1F) && (c_hm == 10'd0);
          c_h_zero = (c_he == 5'h00); // includes FP16 subnormals (< 2^-14 -> always rounds to 0)

          e2_cast_inf_next[l]  = c_h_inf;
          e2_cast_isgn_next[l] = c_hs;

          if (c_h_nan || c_h_inf || c_h_zero || (c_he < 5'd14)) begin
            e2_cast_next[l] = 32'd0;
          end else if (c_he == 5'd14) begin
            // |x| in [0.5, 1.0): RNE 0.5 ties to even 0; >0.5 rounds to 1; RTZ -> 0
            c_inc           = (!c_is_rtz) && (c_hm != 10'd0);
            c_mfin          = {15'd0, c_inc};
            e2_cast_next[l] = c_hs ? (~{16'd0, c_mfin} + 32'd1) : {16'd0, c_mfin};
          end else if (c_he >= 5'd25) begin
            // Exact integer (unbiased exp >= 10)
            c_mfin          = {5'd0, 1'b1, c_hm} << (c_he - 5'd25);
            e2_cast_next[l] = c_hs ? (~{16'd0, c_mfin} + 32'd1) : {16'd0, c_mfin};
          end else begin
            // c_he in [15..24]: fractional bits present
            c_rsh           = 4'(5'd25 - c_he); // 1..10
            c_lsh           = 4'd11 - c_rsh;    // 1..10
            c_sig11         = {1'b1, c_hm};
            c_imag          = {5'd0, (c_sig11 >> c_rsh)};
            c_sig11_l       = c_sig11 << c_lsh;
            c_g             = c_sig11_l[10];
            c_st            = |c_sig11_l[9:0];
            c_inc           = (!c_is_rtz) && c_g && (c_st || c_imag[0]);
            c_mfin          = c_imag + {15'd0, c_inc};
            e2_cast_next[l] = c_hs ? (~{16'd0, c_mfin} + 32'd1) : {16'd0, c_mfin};
          end
        end else begin
          // Int -> Int or FP16 -> FP16 passthrough
          e2_cast_next[l] = e1_cast_val_q[l];
        end
      end
    end else if (is_i16) begin
      for (int l = 0; l < 16; l = l + 1) begin
        e2_i16_next[l] = $signed({{1{e1_i16_p_q[l][31]}}, e1_i16_p_q[l]}) +
                         $signed({{17{e1_i16_c_q[l][15]}}, e1_i16_c_q[l]});
      end
    end else if (is_i32) begin
      for (int l = 0; l < 8; l = l + 1) begin
        m_p0  = $signed(e1_i32_p0_q[l]);
        m_p1  = $signed(e1_i32_p1_q[l]);
        m_c32 = e1_i32_c_q[l];
        if ((cmd_q.opcode == NPU_OP_VEC_MUL) || is_fma) begin
          // 3:2 CSA + single 48b adder: exact INT64 (a*b + c) with 1-bit sign headroom & low ltp!
          m_lo17  = {1'b0, m_p0[15:0]} + {1'b0, (is_fma ? m_c32[15:0] : 16'd0)};
          m_p0_hi = {{15{m_p0[48]}}, m_p0[48:16]};
          m_c_hi  = is_fma ? {{32{m_c32[31]}}, m_c32[31:16]} : 48'd0;
          m_csa_s = m_p0_hi ^ m_p1 ^ m_c_hi;
          m_csa_c = (m_p0_hi & m_p1) | (m_p0_hi & m_c_hi) | (m_p1 & m_c_hi);
          m_hi48  = m_csa_s + {m_csa_c[46:0], m_lo17[16]};
          e2_i32_next[l] = {m_hi48, m_lo17[15:0]};
        end else begin
          e2_i32_next[l] = {{15{m_p0[48]}}, m_p0};
        end
      end
    end else if (!is_sfu) begin
      // INT8 / UINT8 Stage 2: add c9 for FMA, passthrough for ALU4
      for (int l = 0; l < 16; l = l + 1) begin
        e2_i8_next[l] = $signed({{1{e1_i8_p_q[l][17]}}, e1_i8_p_q[l]}) +
                        (is_fma ? $signed({{10{e1_i8_c_q[l][8]}}, e1_i8_c_q[l]}) : 19'sd0);
      end
    end
  end

  // ===========================================================================
  // Stage E3 Combinational Datapath: Saturation / Clamp / Parallel Fixed-Slot Pack / WSTRB
  //   All sub-line placements use static lane indices + single parallel 2:1 / 4:1 slot mux
  //   (eliminates 16-stage variable-index serial MUX chain -> cuts vector_top ltp by ~70 levels!)
  // ===========================================================================
  logic [255:0]       e3_line_next;
  logic [31:0]        e3_strb_next;
  logic [31:0]        e3_scalar_next;

  logic signed [18:0] s_t19;
  logic [7:0]         s_r8;
  logic signed [32:0] s_t33;
  logic [15:0]        s_r16;
  logic [63:0]        s_t64;
  logic [31:0]        s_r32;
  logic signed [31:0] c_s32;
  logic [7:0]         c_o8;
  logic [15:0]        c_o16;
  logic [31:0]        c_o32;
  logic [63:0]        p_q8_data;
  logic [7:0]         p_q8_strb;
  logic [127:0]       p_h16_data;
  logic [15:0]        p_h16_strb;

  always_comb begin
    e3_line_next   = 256'd0;
    e3_strb_next   = 32'd0;
    e3_scalar_next = 32'd0;
    s_t19          = 19'sd0;
    s_r8           = 8'd0;
    s_t33          = 33'sd0;
    s_r16          = 16'd0;
    s_t64          = 64'd0;
    s_r32          = 32'd0;
    c_s32          = 32'sd0;
    c_o8           = 8'd0;
    c_o16          = 16'd0;
    c_o32          = 32'd0;
    p_q8_data      = 64'd0;
    p_q8_strb      = 8'd0;
    p_h16_data     = 128'd0;
    p_h16_strb     = 16'd0;

    if (is_sfu) begin
      for (int l = 0; l < 8; l = l + 1) begin
        s_r8 = e2_sfu_q[l];
        if (l == 0) begin
          e3_scalar_next = is_u8 ? {24'd0, s_r8} : {{24{s_r8[7]}}, s_r8};
        end
        if (5'(l) < e2_vlanes_q) begin
          p_q8_data[l*8 +: 8] = s_r8;
          p_q8_strb[l]        = 1'b1;
        end
      end
      case (e2_dst_slot_q)
        2'd0: begin e3_line_next = {192'd0, p_q8_data};        e3_strb_next = {24'd0, p_q8_strb};       end
        2'd1: begin e3_line_next = {128'd0, p_q8_data, 64'd0}; e3_strb_next = {16'd0, p_q8_strb, 8'd0}; end
        2'd2: begin e3_line_next = {64'd0, p_q8_data, 128'd0}; e3_strb_next = {8'd0, p_q8_strb, 16'd0}; end
        default: begin e3_line_next = {p_q8_data, 192'd0};     e3_strb_next = {p_q8_strb, 24'd0};       end
      endcase
    end else if (is_cast) begin
      case (cast_dst_dt)
        NPU_DTYPE_INT8: begin
          for (int l = 0; l < 8; l = l + 1) begin
            c_s32 = $signed(e2_cast_q[l]);
            if (e2_cast_inf_q[l])      c_o8 = e2_cast_isgn_q[l] ? 8'h80 : 8'h7F;
            else if (cmd_q.sat_en) begin
              if (c_s32 < -32'sd128)     c_o8 = 8'h80;
              else if (c_s32 > 32'sd127) c_o8 = 8'h7F;
              else                       c_o8 = c_s32[7:0];
            end else                     c_o8 = c_s32[7:0];
            if (l == 0) e3_scalar_next = {{24{c_o8[7]}}, c_o8};
            if (5'(l) < e2_vlanes_q) begin
              p_q8_data[l*8 +: 8] = c_o8;
              p_q8_strb[l]        = 1'b1;
            end
          end
          case (e2_dst_slot_q)
            2'd0: begin e3_line_next = {192'd0, p_q8_data};        e3_strb_next = {24'd0, p_q8_strb};       end
            2'd1: begin e3_line_next = {128'd0, p_q8_data, 64'd0}; e3_strb_next = {16'd0, p_q8_strb, 8'd0}; end
            2'd2: begin e3_line_next = {64'd0, p_q8_data, 128'd0}; e3_strb_next = {8'd0, p_q8_strb, 16'd0}; end
            default: begin e3_line_next = {p_q8_data, 192'd0};     e3_strb_next = {p_q8_strb, 24'd0};       end
          endcase
        end

        NPU_DTYPE_UINT8: begin
          for (int l = 0; l < 8; l = l + 1) begin
            c_s32 = $signed(e2_cast_q[l]);
            if (e2_cast_inf_q[l])      c_o8 = e2_cast_isgn_q[l] ? 8'h00 : 8'hFF;
            else if (cmd_q.sat_en) begin
              if (c_s32 < 32'sd0)        c_o8 = 8'h00;
              else if (c_s32 > 32'sd255) c_o8 = 8'hFF;
              else                       c_o8 = c_s32[7:0];
            end else                     c_o8 = c_s32[7:0];
            if (l == 0) e3_scalar_next = {24'd0, c_o8};
            if (5'(l) < e2_vlanes_q) begin
              p_q8_data[l*8 +: 8] = c_o8;
              p_q8_strb[l]        = 1'b1;
            end
          end
          case (e2_dst_slot_q)
            2'd0: begin e3_line_next = {192'd0, p_q8_data};        e3_strb_next = {24'd0, p_q8_strb};       end
            2'd1: begin e3_line_next = {128'd0, p_q8_data, 64'd0}; e3_strb_next = {16'd0, p_q8_strb, 8'd0}; end
            2'd2: begin e3_line_next = {64'd0, p_q8_data, 128'd0}; e3_strb_next = {8'd0, p_q8_strb, 16'd0}; end
            default: begin e3_line_next = {p_q8_data, 192'd0};     e3_strb_next = {p_q8_strb, 24'd0};       end
          endcase
        end

        NPU_DTYPE_INT16: begin
          for (int l = 0; l < 8; l = l + 1) begin
            c_s32 = $signed(e2_cast_q[l]);
            if (e2_cast_inf_q[l])      c_o16 = e2_cast_isgn_q[l] ? 16'h8000 : 16'h7FFF;
            else if (cmd_q.sat_en) begin
              if (c_s32 < -32'sd32768)     c_o16 = 16'h8000;
              else if (c_s32 > 32'sd32767) c_o16 = 16'h7FFF;
              else                         c_o16 = c_s32[15:0];
            end else                       c_o16 = c_s32[15:0];
            if (l == 0) e3_scalar_next = {{16{c_o16[15]}}, c_o16};
            if (5'(l) < e2_vlanes_q) begin
              p_h16_data[l*16 +: 16] = c_o16;
              p_h16_strb[l*2 +: 2]   = 2'b11;
            end
          end
          e3_line_next = e2_dst_slot_q[1] ? {p_h16_data, 128'd0} : {128'd0, p_h16_data};
          e3_strb_next = e2_dst_slot_q[1] ? {p_h16_strb, 16'd0}  : {16'd0, p_h16_strb};
        end

        NPU_DTYPE_FP16: begin
          for (int l = 0; l < 8; l = l + 1) begin
            c_o16 = e2_cast_q[l][15:0];
            // Scalar FP16 strictly occupies S[idx][15:0] with [31:16] = 16'h0000
            if (l == 0) e3_scalar_next = {16'h0000, c_o16};
            if (5'(l) < e2_vlanes_q) begin
              p_h16_data[l*16 +: 16] = c_o16;
              p_h16_strb[l*2 +: 2]   = 2'b11;
            end
          end
          e3_line_next = e2_dst_slot_q[1] ? {p_h16_data, 128'd0} : {128'd0, p_h16_data};
          e3_strb_next = e2_dst_slot_q[1] ? {p_h16_strb, 16'd0}  : {16'd0, p_h16_strb};
        end

        default: begin // NPU_DTYPE_INT32
          for (int l = 0; l < 8; l = l + 1) begin
            if (e2_cast_inf_q[l]) c_o32 = e2_cast_isgn_q[l] ? 32'h8000_0000 : 32'h7FFF_FFFF;
            else                  c_o32 = e2_cast_q[l];
            if (l == 0) e3_scalar_next = c_o32;
            if (5'(l) < e2_vlanes_q) begin
              e3_line_next[l*32 +: 32] = c_o32;
              e3_strb_next[l*4 +: 4]   = 4'hF;
            end
          end
        end
      endcase
    end else if (is_i16) begin
      // 16-Lane INT16 VEC_FMA Stage 3
      for (int l = 0; l < 16; l = l + 1) begin
        s_t33 = $signed(e2_i16_q[l]);
        if (cmd_q.sat_en) begin
          if (!s_t33[32] && (|s_t33[31:15]))      s_r16 = 16'h7FFF;
          else if (s_t33[32] && !(&s_t33[31:15])) s_r16 = 16'h8000;
          else                                    s_r16 = s_t33[15:0];
        end else begin
          s_r16 = s_t33[15:0];
        end
        if (l == 0) e3_scalar_next = {{16{s_r16[15]}}, s_r16};
        if (5'(l) < e2_vlanes_q) begin
          e3_line_next[l*16 +: 16] = s_r16;
          e3_strb_next[l*2 +: 2]   = 2'b11;
        end
      end
    end else if (is_i32) begin
      // 8-Lane INT32 ALU/FMA Stage 3
      for (int l = 0; l < 8; l = l + 1) begin
        s_t64 = e2_i32_q[l];
        if (cmd_q.sat_en && (cmd_q.opcode != NPU_OP_VEC_MAX)) begin
          if (!s_t64[63] && (|s_t64[62:31]))      s_r32 = 32'h7FFF_FFFF;
          else if (s_t64[63] && !(&s_t64[62:31])) s_r32 = 32'h8000_0000;
          else                                    s_r32 = s_t64[31:0];
        end else begin
          s_r32 = s_t64[31:0];
        end
        if (l == 0) e3_scalar_next = s_r32;
        if (5'(l) < e2_vlanes_q) begin
          e3_line_next[l*32 +: 32] = s_r32;
          e3_strb_next[l*4 +: 4]   = 4'hF;
        end
      end
    end else begin
      // 16-Lane INT8 / UINT8 ALU/FMA Stage 3 (static half-line pack + single 2:1 mux)
      for (int l = 0; l < 16; l = l + 1) begin
        s_t19 = $signed(e2_i8_q[l]);
        if (cmd_q.sat_en && (cmd_q.opcode != NPU_OP_VEC_MAX)) begin
          if (is_u8) begin
            if (s_t19 < 19'sd0)        s_r8 = 8'h00;
            else if (s_t19 > 19'sd255) s_r8 = 8'hFF;
            else                       s_r8 = s_t19[7:0];
          end else begin
            if (s_t19 < -19'sd128)     s_r8 = 8'h80;
            else if (s_t19 > 19'sd127) s_r8 = 8'h7F;
            else                       s_r8 = s_t19[7:0];
          end
        end else begin
          s_r8 = s_t19[7:0];
        end
        if (l == 0) begin
          e3_scalar_next = is_u8 ? {24'd0, s_r8} : {{24{s_r8[7]}}, s_r8};
        end
        if (5'(l) < e2_vlanes_q) begin
          p_h16_data[l*8 +: 8] = s_r8;
          p_h16_strb[l]        = 1'b1;
        end
      end
      e3_line_next = e2_dst_slot_q[1] ? {p_h16_data, 128'd0} : {128'd0, p_h16_data};
      e3_strb_next = e2_dst_slot_q[1] ? {p_h16_strb, 16'd0}  : {16'd0, p_h16_strb};
    end
  end

  // ===========================================================================
  // Outputs (M8 Write, Scalar Writeback, Status & Fault)
  // ===========================================================================
  assign l1_wr_valid_o      = e3_vld_q && ({16'd0, e3_dst_q} < L1_MAX_LINES);
  assign l1_wr_addr_o       = e3_dst_q;
  assign l1_wr_data_o       = e3_line_q;
  assign l1_wr_strb_o       = e3_strb_q;

  assign sreg_wr_en_o       = sreg_wr_en_q;
  assign sreg_wr_idx_o      = cmd_q.dst[7:0];
  assign sreg_wr_data_o     = res_scalar_q;

  assign cmd_ready_o        = (state_q == VEC_IDLE) && !sreg_wr_en_q;
  assign pipe_busy_o        = (state_q != VEC_IDLE) || sreg_wr_en_q;
  assign pipe_idle_o        = (state_q == VEC_IDLE) && !sreg_wr_en_q;
  assign vec_illegal_insn_o = fault_illegal_q;
  assign vec_l1_oob_o       = fault_oob_q;
  assign fault_valid_o      = fault_oob_q || fault_illegal_q;
  assign fault_irq_mask_o   = (fault_oob_q     ? (7'd1 << IRQ_BIT_L1_OOB)       : 7'd0) |
                              (fault_illegal_q ? (7'd1 << IRQ_BIT_ILLEGAL_INSN) : 7'd0);

  // ===========================================================================
  // Bulk Datapath Sequential Block (NO async reset — clean FF/SRAM inference)
  // ===========================================================================
  always_ff @(posedge clk_core) begin
    // Capture scalar DST operand during VEC_CHK_BOUNDS for 1-Lane scalar VEC_FMA
    if (state_q == VEC_CHK_BOUNDS) begin
      sreg_dst_val_q <= sreg_rd0_data_i;
    end

    // Active 256 B LUT cache cold-load fill (32 B / cycle over 8 cycles C1..C8)
    if ((state_q == VEC_LUT_LOAD) && lut_load_rsp_vld_q) begin
      for (int b = 0; b < 32; b = b + 1) begin
        active_lut_cache_q[{lut_load_rsp_idx_q, 5'(b)}] <= lut_rd_data_w[b*8 +: 8];
      end
    end

    // M7 read response capture
    if ((state_q == VEC_RUN) && l1_rd_rvalid_i) begin
      case (m7_rsp_op_q)
        2'd0: lg_op0_q[m7_rsp_slot_q] <= l1_rd_rdata_i;
        2'd1: begin
          lg_op1_q[m7_rsp_slot_q] <= l1_rd_rdata_i;
          if (m7_rsp_is_bcast_q) begin
            bcast_line_q <= l1_rd_rdata_i;
          end
        end
        2'd2: lg_op2_q[m7_rsp_slot_q] <= l1_rd_rdata_i;
        default: begin end
      endcase
    end

    // Slot allocation metadata & cached broadcast copy
    if (f_slot_alloc) begin
      lg_dst_row_q[lg_wr_ptr_q]    <= is_cast ? f_row_base_dst_q[15:0] : f_dst_addr[15:0];
      lg_elem_q[lg_wr_ptr_q]       <= f_elem_q;
      lg_bcast_byte_q[lg_wr_ptr_q] <= f_bcast_byte_off;
      lg_rem_q[lg_wr_ptr_q]        <= f_lg_rem;
      if (f_bcast_hit) begin
        lg_op1_q[lg_wr_ptr_q] <= bcast_line_q;
      end
    end

    // Stage E1 payload registers
    if (e1_fire) begin
      e1_dst_q      <= e1_cur_dst_line;
      e1_dst_slot_q <= e1_cur_dst_slot;
      e1_vlanes_q   <= e1_cur_vlanes;
      e1_i8_p_q     <= e1_i8_p_next;
      e1_i8_c_q     <= e1_i8_c_next;
      e1_i16_p_q    <= e1_i16_p_next;
      e1_i16_c_q    <= e1_i16_c_next;
      e1_i32_p0_q   <= e1_i32_p0_next;
      e1_i32_p1_q   <= e1_i32_p1_next;
      e1_i32_c_q    <= e1_i32_c_next;
      e1_cast_val_q <= e1_cast_val_next;
      e1_cast_lzc_q <= e1_cast_lzc_next;
      e1_cast_sgn_q <= e1_cast_sgn_next;
      e1_sfu_q      <= e1_sfu_next;
    end

    // Stage E2 payload registers
    if (e2_fire) begin
      e2_dst_q       <= e1_dst_q;
      e2_dst_slot_q  <= e1_dst_slot_q;
      e2_vlanes_q    <= e1_vlanes_q;
      e2_i8_q        <= e2_i8_next;
      e2_i16_q       <= e2_i16_next;
      e2_i32_q       <= e2_i32_next;
      e2_cast_q      <= e2_cast_next;
      e2_cast_inf_q  <= e2_cast_inf_next;
      e2_cast_isgn_q <= e2_cast_isgn_next;
      e2_sfu_q       <= e1_sfu_q;
    end

    // Stage E3 payload registers
    if (e3_fire) begin
      if (dst_is_sreg) begin
        res_scalar_q <= e3_scalar_next;
      end else begin
        e3_dst_q  <= e2_dst_q;
        e3_line_q <= e3_line_next;
        e3_strb_q <= e3_strb_next;
      end
    end
  end

  // ===========================================================================
  // Main Control FSM, LUT Coherence Snoop & Valid/Credit Registers
  // ===========================================================================
  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      state_q            <= VEC_IDLE;
      cmd_q              <= '0;
      src0_stride_q      <= 16'd0;
      dst_stride_q       <= 16'd0;
      chk_src_lo_q       <= 24'd0;
      chk_src_hi_q       <= 23'd0;
      chk_dst_lo_q       <= 24'd0;
      chk_dst_hi_q       <= 23'd0;
      chk_min_s_src_q    <= 16'd0;
      chk_min_s_dst_q    <= 16'd0;
      active_lut_valid_q <= 1'b0;
      active_lut_bank_q  <= 3'd0;
      lut_load_req_q     <= 4'd0;
      lut_load_rsp_vld_q <= 1'b0;
      lut_load_rsp_idx_q <= 3'd0;
      f_row_q            <= 15'd0;
      f_elem_q           <= 16'd0;
      f_line_q           <= 16'd0;
      f_row_base_src0_q  <= 17'd0;
      f_row_base_src1_q  <= 17'd0;
      f_row_base_dst_q   <= 17'd0;
      f_sub_q            <= 2'd0;
      f_done_q           <= 1'b0;
      bcast_addr_q       <= 16'd0;
      bcast_vld_q        <= 1'b0;
      bcast_pend_q       <= 1'b0;
      m7_inflight_q      <= 1'b0;
      m7_rsp_slot_q      <= 2'd0;
      m7_rsp_op_q        <= 2'd0;
      m7_rsp_is_bcast_q  <= 1'b0;
      lg_op0_vld_q       <= 4'd0;
      lg_op1_vld_q       <= 4'd0;
      lg_op2_vld_q       <= 4'd0;
      lg_wr_ptr_q        <= 2'd0;
      lg_rd_ptr_q        <= 2'd0;
      lg_alloc_cnt_q     <= 3'd0;
      e1_beat_q          <= 2'd0;
      e1_vld_q           <= 1'b0;
      e2_vld_q           <= 1'b0;
      e3_vld_q           <= 1'b0;
      sreg_wr_en_q       <= 1'b0;
      fault_oob_q        <= 1'b0;
      fault_illegal_q    <= 1'b0;
    end else if (soft_rst_i) begin
      state_q            <= VEC_IDLE;
      active_lut_valid_q <= 1'b0;
      lut_load_req_q     <= 4'd0;
      lut_load_rsp_vld_q <= 1'b0;
      f_sub_q            <= 2'd0;
      f_done_q           <= 1'b0;
      bcast_vld_q        <= 1'b0;
      bcast_pend_q       <= 1'b0;
      m7_inflight_q      <= 1'b0;
      lg_op0_vld_q       <= 4'd0;
      lg_op1_vld_q       <= 4'd0;
      lg_op2_vld_q       <= 4'd0;
      lg_wr_ptr_q        <= 2'd0;
      lg_rd_ptr_q        <= 2'd0;
      lg_alloc_cnt_q     <= 3'd0;
      e1_beat_q          <= 2'd0;
      e1_vld_q           <= 1'b0;
      e2_vld_q           <= 1'b0;
      e3_vld_q           <= 1'b0;
      sreg_wr_en_q       <= 1'b0;
      fault_oob_q        <= 1'b0;
      fault_illegal_q    <= 1'b0;
    end else begin
      sreg_wr_en_q    <= 1'b0;
      fault_oob_q     <= 1'b0;
      fault_illegal_q <= 1'b0;

      // Continuous LUT_SRAM Write-Snoop Coherence (same-bank write invalidates active cache)
      if (lut_snoop_hit_active) begin
        active_lut_valid_q <= 1'b0;
      end

      case (state_q)
        VEC_IDLE: begin
          if (cmd_valid_i && cmd_ready_o) begin
            cmd_q             <= cmd_i;
            src0_stride_q     <= cmd_i_eff_s_src;
            dst_stride_q      <= cmd_i_eff_s_dst;
            chk_min_s_src_q   <= cmd_i_min_s_src;
            chk_min_s_dst_q   <= cmd_i_min_s_dst;
            chk_src_lo_q      <= {16'd0, cmd_i_last_row[7:0]} * {8'd0, cmd_i_eff_s_src};
            chk_src_hi_q      <= {16'd0, cmd_i_last_row[14:8]} * {7'd0, cmd_i_eff_s_src};
            chk_dst_lo_q      <= {16'd0, cmd_i_last_row[7:0]} * {8'd0, cmd_i_eff_s_dst};
            chk_dst_hi_q      <= {16'd0, cmd_i_last_row[14:8]} * {7'd0, cmd_i_eff_s_dst};
            f_row_q           <= 15'd0;
            f_elem_q          <= 16'd0;
            f_line_q          <= 16'd0;
            f_row_base_src0_q <= {1'b0, cmd_i.src0};
            f_row_base_src1_q <= {1'b0, cmd_i.src1};
            f_row_base_dst_q  <= {1'b0, cmd_i.dst};
            f_sub_q           <= 2'd0;
            f_done_q          <= 1'b0;
            bcast_vld_q       <= 1'b0;
            bcast_pend_q      <= 1'b0;
            m7_inflight_q     <= 1'b0;
            lg_op0_vld_q      <= 4'd0;
            lg_op1_vld_q      <= 4'd0;
            lg_op2_vld_q      <= 4'd0;
            lg_wr_ptr_q       <= 2'd0;
            lg_rd_ptr_q       <= 2'd0;
            lg_alloc_cnt_q    <= 3'd0;
            e1_beat_q         <= 2'd0;
            e1_vld_q          <= 1'b0;
            e2_vld_q          <= 1'b0;
            e3_vld_q          <= 1'b0;
            state_q           <= VEC_CHK_BOUNDS;
          end
        end

        VEC_CHK_BOUNDS: begin
          if (cmd_illegal_c) begin
            fault_illegal_q <= 1'b1;
            state_q         <= VEC_IDLE;
          end else if (cmd_empty_2d) begin
            state_q         <= VEC_IDLE;
          end else if (chk_bounds_oob) begin
            fault_oob_q     <= 1'b1;
            state_q         <= VEC_IDLE;
          end else if (is_sfu) begin
            if (active_lut_valid_q && (active_lut_bank_q == sfu_bank) && !lut_snoop_hit_target) begin
              // Same-bank cache hit: 0-cycle cold-load overhead!
              state_q <= VEC_RUN;
            end else begin
              // Cache miss / bank switch / invalidated: start 8-cycle cold load (C0..C7 -> C1..C8)
              lut_load_req_q     <= 4'd0;
              lut_load_rsp_vld_q <= 1'b0;
              lut_load_rsp_idx_q <= 3'd0;
              state_q            <= VEC_LUT_LOAD;
            end
          end else begin
            state_q <= VEC_RUN;
          end
        end

        VEC_LUT_LOAD: begin
          if (lut_snoop_hit_target) begin
            // Target bank was updated during cold-load: restart cleanly to guarantee coherence
            lut_load_req_q     <= 4'd0;
            lut_load_rsp_vld_q <= 1'b0;
            active_lut_valid_q <= 1'b0;
          end else begin
            lut_load_rsp_vld_q <= !lut_load_req_q[3];
            if (!lut_load_req_q[3]) begin
              lut_load_rsp_idx_q <= lut_load_req_q[2:0];
              lut_load_req_q     <= lut_load_req_q + 4'd1;
            end
            if (lut_load_rsp_vld_q && (lut_load_rsp_idx_q == 3'd7)) begin
              active_lut_valid_q <= 1'b1;
              active_lut_bank_q  <= sfu_bank;
              state_q            <= VEC_RUN;
            end
          end
        end

        VEC_RUN: begin
          // M7 Read Request & 1-Cycle Sync Response Tracking
          m7_inflight_q <= m7_fire;
          if (m7_fire) begin
            m7_rsp_slot_q     <= lg_wr_ptr_q;
            m7_rsp_op_q       <= f_issue_rd0 ? 2'd0 : (f_issue_rd1 ? 2'd1 : 2'd2);
            m7_rsp_is_bcast_q <= f_issue_rd1 && row_bcast_en;
            if (f_issue_rd1 && row_bcast_en) begin
              bcast_addr_q <= f_src1_addr[15:0];
              bcast_vld_q  <= 1'b0;
              bcast_pend_q <= 1'b1;
            end
          end
          if (l1_rd_rvalid_i) begin
            case (m7_rsp_op_q)
              2'd0: lg_op0_vld_q[m7_rsp_slot_q] <= 1'b1;
              2'd1: begin
                lg_op1_vld_q[m7_rsp_slot_q] <= 1'b1;
                if (m7_rsp_is_bcast_q) begin
                  bcast_vld_q  <= 1'b1;
                  bcast_pend_q <= 1'b0;
                end
              end
              2'd2: lg_op2_vld_q[m7_rsp_slot_q] <= 1'b1;
              default: begin end
            endcase
          end

          // Fetch Sub-State & Line-Group Queue Allocation
          if (f_issue_rd0 && m7_fire && (f_need_rd1 || f_bcast_wait)) begin
            f_sub_q <= 2'd1;
          end else if (f_issue_rd0 && m7_fire && f_need_rd2) begin
            f_sub_q <= 2'd2;
          end else if (f_issue_rd1 && m7_fire && f_need_rd2) begin
            f_sub_q <= 2'd2;
          end else if (f_slot_alloc) begin
            f_sub_q     <= 2'd0;
            lg_wr_ptr_q <= lg_wr_ptr_q + 2'd1;
            if (!f_need_rd0) lg_op0_vld_q[lg_wr_ptr_q] <= 1'b1;
            if (!f_need_rd1) lg_op1_vld_q[lg_wr_ptr_q] <= 1'b1;
            if (!f_need_rd2) lg_op2_vld_q[lg_wr_ptr_q] <= 1'b1;

            if (dst_is_sreg) begin
              f_done_q <= 1'b1;
            end else if ((f_elem_q + {10'd0, f_lg_step}) < shape_vlen) begin
              f_elem_q <= f_elem_q + {10'd0, f_lg_step};
              f_line_q <= f_line_q + 16'd1;
            end else if ((f_row_q + 15'd1) < shape_rows) begin
              f_row_q           <= f_row_q + 15'd1;
              f_elem_q          <= 16'd0;
              f_line_q          <= 16'd0;
              f_row_base_src0_q <= f_row_base_src0_q + {1'b0, src0_stride_q};
              f_row_base_src1_q <= f_row_base_src1_q + {1'b0, src0_stride_q};
              f_row_base_dst_q  <= f_row_base_dst_q  + {1'b0, dst_stride_q};
            end else begin
              f_done_q <= 1'b1;
            end
          end

          // Line-Group Queue Pop & 3-Stage Pipeline Advance (E1 -> E2 -> E3 -> M8/Sreg)
          if (e1_pop_slot) begin
            lg_op0_vld_q[lg_rd_ptr_q] <= 1'b0;
            lg_op1_vld_q[lg_rd_ptr_q] <= 1'b0;
            lg_op2_vld_q[lg_rd_ptr_q] <= 1'b0;
            lg_rd_ptr_q               <= lg_rd_ptr_q + 2'd1;
            e1_beat_q                 <= 2'd0;
          end else if (e1_fire) begin
            e1_beat_q <= e1_beat_q + 2'd1;
          end

          lg_alloc_cnt_q <= lg_alloc_cnt_q + {2'd0, f_slot_alloc} - {2'd0, e1_pop_slot};

          if (e1_fire)       e1_vld_q <= 1'b1;
          else if (e2_ready) e1_vld_q <= 1'b0;

          if (e2_fire)       e2_vld_q <= 1'b1;
          else if (e3_ready) e2_vld_q <= 1'b0;

          if (e3_fire) begin
            if (dst_is_sreg) begin
              sreg_wr_en_q <= 1'b1;
              e3_vld_q     <= 1'b0;
            end else begin
              e3_vld_q     <= 1'b1;
            end
          end else if (m8_fire) begin
            e3_vld_q <= 1'b0;
          end

          // Complete when all line-groups fetched, drained, and final writeback done
          if (dst_is_sreg) begin
            if (e3_fire) begin
              state_q <= VEC_IDLE;
            end
          end else if (f_done_q && !m7_inflight_q && (lg_alloc_cnt_q == 3'd0) &&
                       !e1_vld_q && !e2_vld_q && (!e3_vld_q || m8_fire)) begin
            state_q <= VEC_IDLE;
          end
        end

        default: state_q <= VEC_IDLE;
      endcase
    end
  end

endmodule
