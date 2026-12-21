// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.3, §1.3.1, §3.6, §5.3, §5.4, §5.5
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 6: Vector Engine (16-Lane INT8 / 8-Lane INT32 SIMD ALU + 1-Lane Scalar S4..S255 Mode)
// P1 Opcodes: VEC_ADD, VEC_SUB, VEC_MUL, VEC_MAX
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
  assign _unused_ok = &{1'b0, VEC_LANES, cmd_i.hdr, cmd_q.hdr, cmd_q.csr_vec_shape[15:0]};

  typedef enum logic [3:0] {
    VEC_IDLE     = 4'd0,
    VEC_RD0_REQ  = 4'd1,
    VEC_RD0_RSP  = 4'd2,
    VEC_RD1_REQ  = 4'd3,
    VEC_RD1_RSP  = 4'd4,
    VEC_EXEC     = 4'd5,
    VEC_WR_L1    = 4'd6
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

  logic [14:0] row_q;
  logic [15:0] elem_q;        // element offset within row (steps by 16 for INT8, 8 for INT32)
  logic [255:0] op0_line_q;
  logic [255:0] op1_line_q;
  logic [255:0] res_line_q;
  logic [31:0]  res_strb_q;
  logic [31:0]  res_scalar_q;
  logic         sreg_wr_en_q;
  logic         fault_oob_q;

  // Element count per step & current line/byte offsets
  logic [4:0]  lane_step;
  logic [4:0]  valid_lanes;
  logic [15:0] rem_elems;
  logic [15:0] line_off_in_row;
  logic        half_sel_i8;   // 0: bytes 0..15, 1: bytes 16..31 of 32B L1 line

  assign lane_step       = is_i32 ? 5'd8 : 5'd16;
  assign rem_elems       = (shape_vlen > elem_q) ? (shape_vlen - elem_q) : 16'd0;
  assign valid_lanes     = (rem_elems >= {11'd0, lane_step}) ? lane_step : rem_elems[4:0];
  assign line_off_in_row = is_i32 ? {3'd0, elem_q[15:3]} : {5'd0, elem_q[15:5]};
  assign half_sel_i8     = !is_i32 && elem_q[4];

  // #23 P1-4: row_bcast_en==1 reads packed 1D SRC1[r] at byte offset (src1 << 5) + r * elem_B
  logic [15:0] bcast_line_off;
  logic [4:0]  bcast_byte_off;
  assign bcast_line_off = is_i32 ? {4'd0, row_q[14:3]} : {6'd0, row_q[14:5]};
  assign bcast_byte_off = is_i32 ? {row_q[2:0], 2'b00} : row_q[4:0];

  logic [15:0] src0_l1_addr, src1_l1_addr, dst_l1_addr;
  assign src0_l1_addr = cmd_q.src0 + ({1'd0, row_q} * eff_stride_q) + line_off_in_row;
  assign src1_l1_addr = row_bcast_en
                        ? (cmd_q.src1 + bcast_line_off)
                        : (cmd_q.src1 + ({1'd0, row_q} * eff_stride_q) + line_off_in_row);
  assign dst_l1_addr  = cmd_q.dst  + ({1'd0, row_q} * eff_stride_q) + line_off_in_row;

  // Scalar RF Read Connections
  assign sreg_rd0_idx_o = cmd_q.src0[7:0];
  assign sreg_rd1_idx_o = cmd_q.src1[7:0];
  assign sreg_wr_en_o   = sreg_wr_en_q;
  assign sreg_wr_idx_o  = cmd_q.dst[7:0];
  assign sreg_wr_data_o = res_scalar_q;

  // L1 Read/Write Connections
  assign l1_rd_valid_o = ((state_q == VEC_RD0_REQ) && ({16'd0, src0_l1_addr} < L1_MAX_LINES)) ||
                         ((state_q == VEC_RD1_REQ) && ({16'd0, src1_l1_addr} < L1_MAX_LINES));
  assign l1_rd_addr_o  = (state_q == VEC_RD0_REQ) ? src0_l1_addr : src1_l1_addr;

  assign l1_wr_valid_o = (state_q == VEC_WR_L1) && ({16'd0, dst_l1_addr} < L1_MAX_LINES);
  assign l1_wr_addr_o  = dst_l1_addr;
  assign l1_wr_data_o  = res_line_q;
  assign l1_wr_strb_o  = res_strb_q;

  // ===========================================================================
  // Bit-Exact INT8 & INT32 ALU Helpers
  // ===========================================================================
  function automatic logic signed [7:0] alu_i8(
      input logic [5:0]        op,
      input logic              sat,
      input logic signed [7:0] a,
      input logic signed [7:0] b
  );
    logic signed [15:0] tmp;
    case (op)
      NPU_OP_VEC_ADD: tmp = {{8{a[7]}}, a} + {{8{b[7]}}, b};
      NPU_OP_VEC_SUB: tmp = {{8{a[7]}}, a} - {{8{b[7]}}, b};
      NPU_OP_VEC_MUL: tmp = {{8{a[7]}}, a} * {{8{b[7]}}, b};
      NPU_OP_VEC_MAX: tmp = (a > b) ? {{8{a[7]}}, a} : {{8{b[7]}}, b};
      default:        tmp = 16'sd0;
    endcase
    if (sat && (op != NPU_OP_VEC_MAX)) begin
      if (tmp > 16'sd127)       alu_i8 = 8'sd127;
      else if (tmp < -16'sd128) alu_i8 = -8'sd128;
      else                      alu_i8 = tmp[7:0];
    end else begin
      alu_i8 = tmp[7:0];
    end
  endfunction

  function automatic logic signed [31:0] alu_i32(
      input logic [5:0]         op,
      input logic               sat,
      input logic signed [31:0] a,
      input logic signed [31:0] b
  );
    logic signed [63:0] tmp;
    case (op)
      NPU_OP_VEC_ADD: tmp = {{32{a[31]}}, a} + {{32{b[31]}}, b};
      NPU_OP_VEC_SUB: tmp = {{32{a[31]}}, a} - {{32{b[31]}}, b};
      NPU_OP_VEC_MUL: tmp = {{32{a[31]}}, a} * {{32{b[31]}}, b};
      NPU_OP_VEC_MAX: tmp = (a > b) ? {{32{a[31]}}, a} : {{32{b[31]}}, b};
      default:        tmp = 64'sd0;
    endcase
    if (sat && (op != NPU_OP_VEC_MAX)) begin
      if (tmp > 64'sd2147483647)       alu_i32 = 32'sd2147483647;
      else if (tmp < -64'sd2147483648) alu_i32 = -32'sd2147483648;
      else                             alu_i32 = tmp[31:0];
    end else begin
      alu_i32 = tmp[31:0];
    end
  endfunction

  // Combinational SIMD / Scalar Compute (module-scope temporaries for Yosys SV compatibility)
  logic [255:0]       exec_line_c;
  logic [31:0]        exec_strb_c;
  logic [31:0]        exec_scalar_c;
  logic signed [31:0] v_sa, v_sb, v_vr;
  logic signed [7:0]  v_sa8, v_sb8, v_sr8;
  logic [4:0]         v_bpos;

  always_comb begin
    exec_line_c   = 256'd0;
    exec_strb_c   = 32'd0;
    exec_scalar_c = 32'd0;
    v_sa          = 32'sd0;
    v_sb          = 32'sd0;
    v_vr          = 32'sd0;
    v_sa8         = 8'sd0;
    v_sb8         = 8'sd0;
    v_sr8         = 8'sd0;
    v_bpos        = 5'd0;

    if (dst_is_sreg) begin
      if (is_i32) begin
        v_sa          = src0_is_sreg ? $signed(sreg_rd0_data_i) : $signed(op0_line_q[31:0]);
        v_sb          = src1_is_sreg ? $signed(sreg_rd1_data_i) : $signed(op1_line_q[31:0]);
        exec_scalar_c = alu_i32(cmd_q.opcode, cmd_q.sat_en, v_sa, v_sb);
      end else begin
        v_sa8         = src0_is_sreg ? $signed(sreg_rd0_data_i[7:0]) : $signed(op0_line_q[7:0]);
        v_sb8         = src1_is_sreg ? $signed(sreg_rd1_data_i[7:0]) : $signed(op1_line_q[7:0]);
        v_sr8         = alu_i8(cmd_q.opcode, cmd_q.sat_en, v_sa8, v_sb8);
        exec_scalar_c = {{24{v_sr8[7]}}, v_sr8};
      end
    end else if (is_i32) begin
      for (int l = 0; l < 8; l = l + 1) begin
        v_sa = src0_is_sreg ? $signed(sreg_rd0_data_i) : $signed(op0_line_q[l*32 +: 32]);
        if (src1_is_sreg)      v_sb = $signed(sreg_rd1_data_i);
        else if (row_bcast_en) v_sb = $signed(op1_line_q[bcast_byte_off*8 +: 32]);
        else                   v_sb = $signed(op1_line_q[l*32 +: 32]);
        v_vr = alu_i32(cmd_q.opcode, cmd_q.sat_en, v_sa, v_sb);
        if (5'(l) < valid_lanes) begin
          exec_line_c[l*32 +: 32] = v_vr;
          exec_strb_c[l*4 +: 4]   = 4'hF;
        end
      end
    end else begin
      for (int l = 0; l < 16; l = l + 1) begin
        v_bpos = {half_sel_i8, 4'(l)};
        v_sa8  = src0_is_sreg ? $signed(sreg_rd0_data_i[7:0]) : $signed(op0_line_q[v_bpos*8 +: 8]);
        if (src1_is_sreg)      v_sb8 = $signed(sreg_rd1_data_i[7:0]);
        else if (row_bcast_en) v_sb8 = $signed(op1_line_q[bcast_byte_off*8 +: 8]);
        else                   v_sb8 = $signed(op1_line_q[v_bpos*8 +: 8]);
        v_sr8  = alu_i8(cmd_q.opcode, cmd_q.sat_en, v_sa8, v_sb8);
        if (5'(l) < valid_lanes) begin
          exec_line_c[v_bpos*8 +: 8] = v_sr8;
          exec_strb_c[v_bpos]        = 1'b1;
        end
      end
    end
  end

  // #23 P1-3: Default row_stride_lines when 0 -> ceil(vec_len * elem_B / 32)
  logic [15:0] cmd_elem_bytes_x_vlen;
  logic [15:0] cmd_def_stride;
  assign cmd_elem_bytes_x_vlen = (cmd_i.dtype == NPU_DTYPE_INT32)
                                 ? {cmd_i.csr_vec_shape[29:16], 2'b00}
                                 : cmd_i.csr_vec_shape[31:16];
  assign cmd_def_stride = (cmd_elem_bytes_x_vlen + 16'd31) >> 5;

  assign cmd_ready_o      = (state_q == VEC_IDLE);
  assign pipe_busy_o      = (state_q != VEC_IDLE);
  assign pipe_idle_o      = (state_q == VEC_IDLE);
  assign fault_valid_o    = fault_oob_q;
  assign fault_irq_mask_o = fault_oob_q ? (7'd1 << IRQ_BIT_L1_OOB) : 7'd0;

  // Main Sequential FSM
  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      state_q      <= VEC_IDLE;
      cmd_q        <= '0;
      eff_stride_q <= 16'd0;
      row_q        <= 15'd0;
      elem_q       <= 16'd0;
      op0_line_q   <= 256'd0;
      op1_line_q   <= 256'd0;
      res_line_q   <= 256'd0;
      res_strb_q   <= 32'd0;
      res_scalar_q <= 32'd0;
      sreg_wr_en_q <= 1'b0;
      fault_oob_q  <= 1'b0;
    end else if (soft_rst_i) begin
      state_q      <= VEC_IDLE;
      sreg_wr_en_q <= 1'b0;
      fault_oob_q  <= 1'b0;
    end else begin
      sreg_wr_en_q <= 1'b0;
      fault_oob_q  <= 1'b0;

      case (state_q)
        VEC_IDLE: begin
          if (cmd_valid_i && cmd_ready_o) begin
            cmd_q        <= cmd_i;
            eff_stride_q <= (cmd_i.csr_vec_shape[15:0] != 16'd0)
                            ? cmd_i.csr_vec_shape[15:0]
                            : cmd_def_stride;
            row_q        <= 15'd0;
            elem_q       <= 16'd0;

            if (cmd_i.dst >= NPU_ADDR_SCALAR_BASE && cmd_i.dst <= NPU_ADDR_SCALAR_END) begin
              // 1-Lane Scalar Mode
              if (!(cmd_i.src0 >= NPU_ADDR_SCALAR_BASE && cmd_i.src0 <= NPU_ADDR_SCALAR_END)) begin
                state_q <= VEC_RD0_REQ;
              end else if (!cmd_i.src1_scalar &&
                           !(cmd_i.src1 >= NPU_ADDR_SCALAR_BASE && cmd_i.src1 <= NPU_ADDR_SCALAR_END)) begin
                state_q <= VEC_RD1_REQ;
              end else begin
                state_q <= VEC_EXEC;
              end
            end else begin
              // L1 Vector Mode
              if (cmd_i.csr_vec_shape[46:32] == 15'd0 || cmd_i.csr_vec_shape[31:16] == 16'd0) begin
                state_q <= VEC_IDLE;
              end else if (!(cmd_i.src0 >= NPU_ADDR_SCALAR_BASE && cmd_i.src0 <= NPU_ADDR_SCALAR_END)) begin
                state_q <= VEC_RD0_REQ;
              end else if (!cmd_i.src1_scalar &&
                           !(cmd_i.src1 >= NPU_ADDR_SCALAR_BASE && cmd_i.src1 <= NPU_ADDR_SCALAR_END)) begin
                state_q <= VEC_RD1_REQ;
              end else begin
                state_q <= VEC_EXEC;
              end
            end
          end
        end

        VEC_RD0_REQ: begin
          if ({16'd0, src0_l1_addr} >= L1_MAX_LINES) begin
            fault_oob_q <= 1'b1;
            state_q     <= VEC_IDLE;
          end else if (l1_rd_valid_o && l1_rd_ready_i) begin
            state_q <= VEC_RD0_RSP;
          end
        end

        VEC_RD0_RSP: begin
          if (l1_rd_rvalid_i) begin
            op0_line_q <= l1_rd_rdata_i;
            state_q    <= src1_is_sreg ? VEC_EXEC : VEC_RD1_REQ;
          end
        end

        VEC_RD1_REQ: begin
          if ({16'd0, src1_l1_addr} >= L1_MAX_LINES) begin
            fault_oob_q <= 1'b1;
            state_q     <= VEC_IDLE;
          end else if (l1_rd_valid_o && l1_rd_ready_i) begin
            state_q <= VEC_RD1_RSP;
          end
        end

        VEC_RD1_RSP: begin
          if (l1_rd_rvalid_i) begin
            op1_line_q <= l1_rd_rdata_i;
            state_q    <= VEC_EXEC;
          end
        end

        VEC_EXEC: begin
          if (dst_is_sreg) begin
            res_scalar_q <= exec_scalar_c;
            sreg_wr_en_q <= 1'b1;
            state_q      <= VEC_IDLE;
          end else begin
            res_line_q <= exec_line_c;
            res_strb_q <= exec_strb_c;
            state_q    <= VEC_WR_L1;
          end
        end

        VEC_WR_L1: begin
          if ({16'd0, dst_l1_addr} >= L1_MAX_LINES) begin
            fault_oob_q <= 1'b1;
            state_q     <= VEC_IDLE;
          end else if (l1_wr_valid_o && l1_wr_ready_i) begin
            if ((elem_q + {11'd0, lane_step}) < shape_vlen) begin
              elem_q  <= elem_q + {11'd0, lane_step};
              state_q <= (!src0_is_sreg) ? VEC_RD0_REQ
                         : (!src1_is_sreg ? VEC_RD1_REQ : VEC_EXEC);
            end else if ((row_q + 15'd1) < shape_rows) begin
              row_q   <= row_q + 15'd1;
              elem_q  <= 16'd0;
              state_q <= (!src0_is_sreg) ? VEC_RD0_REQ
                         : (!src1_is_sreg ? VEC_RD1_REQ : VEC_EXEC);
            end else begin
              state_q <= VEC_IDLE;
            end
          end
        end

        default: state_q <= VEC_IDLE;
      endcase
    end
  end

endmodule
