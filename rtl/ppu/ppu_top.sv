// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.3, §1.3.1, §3.5, §4.3, §4.4, §4.5
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 5: PPU (Single-Pass 3-Stage Fused Post-Processing Pipeline)
// Exact Option A Stage Order (PM Ruling #15 & #23 P0-4):
//   Bias (64b) -> Scale Mul (u16) -> Signed RNE/RTZ Right Shift (0..47) + ZP (i16)
//   -> Act/Clamp (NONE | RELU(max(q,zp)) | CLAMP/RELU6) -> Optional L1 Residual Add (i8)
//   -> Final INT8 Saturation [-128, 127] -> L1 Write (16B half-line wstrb)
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
  // Max N_tiles in a 16 KB ACC bank is 16 (256 channels: 16 x 16 = 256)
  localparam int unsigned MAX_CH       = 256;

  logic _unused_ok;
  assign _unused_ok = &{1'b0, cmd_i.hdr, cmd_i.out_dtype,
                        cmd_i.csr_ppu_attr[15:0], cmd_i.csr_quant[47:42], cmd_i.csr_postop[47:38],
                        cmd_q.hdr, cmd_q.out_dtype, cmd_q.csr_ppu_attr[31:0],
                        cmd_q.csr_quant[47:42], cmd_q.csr_postop[47:38], cur_tile_idx[15:4]};

  typedef enum logic [3:0] {
    PPU_IDLE        = 4'd0,
    PPU_CHK_BOUNDS  = 4'd1,
    PPU_LD_BIAS_REQ = 4'd2,
    PPU_LD_BIAS_RSP = 4'd3,
    PPU_LD_SC_REQ   = 4'd4,
    PPU_LD_SC_RSP   = 4'd5,
    PPU_LD_ZP_REQ   = 4'd6,
    PPU_LD_ZP_RSP   = 4'd7,
    PPU_ROW_ACC_REQ = 4'd8,
    PPU_ROW_ACC_RSP = 4'd9,
    PPU_ROW_RES_REQ = 4'd10,
    PPU_ROW_RES_RSP = 4'd11,
    PPU_STAGE2_COMP = 4'd12,
    PPU_WR_L1       = 4'd13
  } ppu_state_e;

  ppu_state_e   state_q;
  npu_ppu_cmd_t cmd_q;

  // Unpacked CSR Fields from Snapshotted Command
  logic [15:0]  res_l1_addr;
  logic [15:0]  eff_stride_q;
  logic [1:0]   quant_gran;
  logic [7:0]   shift_amt;
  logic [15:0]  scale_field;
  logic [15:0]  zp_field;
  logic         res_add_en;
  logic [1:0]   round_mode;
  logic [2:0]   act_type;
  logic signed [15:0] clamp_max_i16;
  logic signed [15:0] clamp_min_i16;

  assign res_l1_addr    = cmd_q.csr_ppu_attr[47:32];
  assign quant_gran     = cmd_q.csr_quant[41:40];
  assign shift_amt      = cmd_q.csr_quant[39:32];
  assign scale_field    = cmd_q.csr_quant[31:16];
  assign zp_field       = cmd_q.csr_quant[15:0];
  assign res_add_en     = cmd_q.csr_postop[37];
  assign round_mode     = cmd_q.csr_postop[36:35];
  assign act_type       = cmd_q.csr_postop[34:32];
  assign clamp_max_i16  = $signed(cmd_q.csr_postop[31:16]);
  assign clamp_min_i16  = $signed(cmd_q.csr_postop[15:0]);

  // Local Parameter Buffers (max 256 channels per 16KB ACC tile)
  logic signed [31:0] bias_buf  [0:MAX_CH-1];
  logic [15:0]        scale_buf [0:MAX_CH-1];
  logic signed [15:0] zp_buf    [0:MAX_CH-1];

  // Loop Counters & Pipeline Stage Registers
  logic [4:0]  ld_cnt_q;     // up to 32 lines for bias, 16 for scale/zp
  logic [13:0] m_idx_q;
  logic [3:0]  m0_idx_q;
  logic [13:0] n_idx_q;
  logic        acc_bank_q;
  logic [7:0]  acc_base_row_q;
  logic        fault_oob_q;

  logic [127:0]       res_row_q;     // 16 x INT8 residual
  logic signed [63:0] s1_prod_q [0:15];
  logic [127:0]       s2_out_q;      // 16 x INT8 final output

  // Bounds Checking (strict OOB protection)
  logic        acc_in_b0, acc_in_b1;
  logic [15:0] acc_off_lines;
  logic [31:0] acc_need_lines;
  logic [31:0] dst_need_lines;
  logic [31:0] res_need_lines;
  logic [31:0] bias_need_lines;
  logic [31:0] ch_need_lines;
  logic        bounds_oob;

  assign acc_in_b0       = (cmd_q.acc_src >= NPU_ADDR_ACC_BANK0_BASE) && (cmd_q.acc_src <= NPU_ADDR_ACC_BANK0_END);
  assign acc_in_b1       = (cmd_q.acc_src >= NPU_ADDR_ACC_BANK1_BASE) && (cmd_q.acc_src <= NPU_ADDR_ACC_BANK1_END);
  assign acc_off_lines   = cmd_q.acc_src[11] ? (cmd_q.acc_src - NPU_ADDR_ACC_BANK1_BASE)
                                             : (cmd_q.acc_src - NPU_ADDR_ACC_BANK0_BASE);
  assign acc_need_lines  = {18'd0, cmd_q.m_tiles} * {18'd0, cmd_q.n_tiles} * 32'd32;
  assign dst_need_lines  = ({18'd0, cmd_q.m_tiles} * 32'd16 - 32'd1) * {16'd0, eff_stride_q}
                           + (({18'd0, cmd_q.n_tiles} * 32'd16 + 32'd31) >> 5);
  assign res_need_lines  = dst_need_lines;
  assign bias_need_lines = {18'd0, cmd_q.n_tiles} * 32'd2;
  assign ch_need_lines   = {18'd0, cmd_q.n_tiles};

  assign bounds_oob = !(acc_in_b0 || acc_in_b1) ||
                      (({16'd0, acc_off_lines} + acc_need_lines) > 32'd512) ||
                      (({16'd0, cmd_q.l1_dst} + dst_need_lines) > L1_MAX_LINES) ||
                      (cmd_q.bias_en && (({16'd0, cmd_q.l1_bias} + bias_need_lines) > L1_MAX_LINES)) ||
                      (res_add_en && (({16'd0, res_l1_addr} + res_need_lines) > L1_MAX_LINES)) ||
                      ((quant_gran == 2'd1) && (({16'd0, scale_field} + ch_need_lines) > L1_MAX_LINES)) ||
                      ((quant_gran == 2'd1) && (({16'd0, zp_field} + ch_need_lines) > L1_MAX_LINES));

  // Address Computations
  logic [15:0] cur_row_idx;
  logic [15:0] cur_tile_idx;
  logic [15:0] cur_dst_line;
  logic [15:0] cur_res_line;

  assign cur_row_idx  = {m_idx_q[11:0], m0_idx_q};
  assign cur_tile_idx = ({2'd0, m_idx_q} * {2'd0, cmd_q.n_tiles}) + {2'd0, n_idx_q};
  assign cur_dst_line = cmd_q.l1_dst + (cur_row_idx * eff_stride_q) + {3'd0, n_idx_q[13:1]};
  assign cur_res_line = res_l1_addr  + (cur_row_idx * eff_stride_q) + {3'd0, n_idx_q[13:1]};

  // ACC Read Output
  assign acc_rd_valid_o = (state_q == PPU_ROW_ACC_REQ);
  assign acc_rd_bank_o  = acc_bank_q;
  assign acc_rd_addr_o  = acc_base_row_q + {cur_tile_idx[3:0], m0_idx_q};

  // L1 Read Output (Bias / Scale / ZP / Residual)
  always_comb begin
    l1_rd_valid_o = 1'b0;
    l1_rd_addr_o  = 16'd0;
    case (state_q)
      PPU_LD_BIAS_REQ: begin
        l1_rd_valid_o = 1'b1;
        l1_rd_addr_o  = cmd_q.l1_bias + {11'd0, ld_cnt_q};
      end
      PPU_LD_SC_REQ: begin
        l1_rd_valid_o = 1'b1;
        l1_rd_addr_o  = scale_field + {11'd0, ld_cnt_q};
      end
      PPU_LD_ZP_REQ: begin
        l1_rd_valid_o = 1'b1;
        l1_rd_addr_o  = zp_field + {11'd0, ld_cnt_q};
      end
      PPU_ROW_RES_REQ: begin
        l1_rd_valid_o = 1'b1;
        l1_rd_addr_o  = cur_res_line;
      end
      default: begin end
    endcase
  end

  // L1 Write Output (16B half-line wstrb)
  assign l1_wr_valid_o = (state_q == PPU_WR_L1);
  assign l1_wr_addr_o  = cur_dst_line;
  assign l1_wr_data_o  = n_idx_q[0] ? {s2_out_q, 128'd0} : {128'd0, s2_out_q};
  assign l1_wr_strb_o  = n_idx_q[0] ? 32'hFFFF_0000      : 32'h0000_FFFF;

  // ===========================================================================
  // Bit-Exact Stage 2 + Stage 3 Combinational Datapath (16 Parallel Lanes)
  // Matches PM Ruling #15 Point 4 & #23 P0-4 Bit-for-Bit
  // ===========================================================================
  logic [127:0] stage2_res_comb;

  function automatic logic signed [7:0] ppu_lane_eval(
      input logic signed [63:0] prod_in,
      input logic [7:0]         s_amt,
      input logic [1:0]         rmode,
      input logic signed [15:0] zp_in,
      input logic [2:0]         atype,
      input logic signed [15:0] cmin,
      input logic signed [15:0] cmax,
      input logic               r_en,
      input logic signed [7:0]  r_val
  );
    logic               neg;
    logic [63:0]        mag;
    logic [63:0]        quot;
    logic [63:0]        rem;
    logic [63:0]        half;
    logic               inc;
    logic [63:0]        rmag;
    logic signed [63:0] v1;
    logic signed [63:0] q;
    logic signed [63:0] a;
    logic signed [63:0] v_out;
    logic signed [63:0] zp64, cmin64, cmax64, r64;

    zp64   = {{48{zp_in[15]}}, zp_in};
    cmin64 = {{48{cmin[15]}}, cmin};
    cmax64 = {{48{cmax[15]}}, cmax};
    r64    = {{56{r_val[7]}}, r_val};

    if (s_amt == 8'd0) begin
      v1 = prod_in;
    end else begin
      neg  = prod_in[63];
      mag  = neg ? (~prod_in + 64'd1) : prod_in;
      quot = mag >> s_amt;
      rem  = mag & ((64'd1 << s_amt) - 64'd1);
      half = 64'd1 << (s_amt - 8'd1);
      inc  = (rmode == 2'd0) && ((rem > half) || ((rem == half) && quot[0]));
      rmag = quot + {63'd0, inc};
      v1   = neg ? $signed(~rmag + 64'd1) : $signed(rmag);
    end

    q = v1 + zp64;

    case (atype)
      3'd0:    a = q;
      3'd1:    a = (q > zp64) ? q : zp64;
      3'd2,
      3'd3: begin
        if (q < cmin64)      a = cmin64;
        else if (q > cmax64) a = cmax64;
        else                 a = q;
      end
      default: a = q;
    endcase

    v_out = r_en ? (a + r64) : a;

    if (v_out < -64'sd128)     ppu_lane_eval = -8'sd128;
    else if (v_out > 64'sd127) ppu_lane_eval = 8'sd127;
    else                       ppu_lane_eval = v_out[7:0];
  endfunction

  logic [7:0]         s2_ch_idx;
  logic signed [15:0] s2_lane_zp;
  logic signed [7:0]  s2_lane_res;

  always_comb begin
    s2_ch_idx   = 8'd0;
    s2_lane_zp  = 16'sd0;
    s2_lane_res = 8'sd0;
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      s2_ch_idx   = {n_idx_q[3:0], 4'(lane)};
      s2_lane_zp  = (quant_gran == 2'd1) ? zp_buf[s2_ch_idx] : $signed(zp_field);
      s2_lane_res = $signed(res_row_q[lane*8 +: 8]);
      stage2_res_comb[lane*8 +: 8] = ppu_lane_eval(
          s1_prod_q[lane], shift_amt, round_mode, s2_lane_zp,
          act_type, clamp_min_i16, clamp_max_i16, res_add_en, s2_lane_res
      );
    end
  end

  // Combinational Stage 1 Multiply (hoisted from always_ff for Yosys compatibility)
  logic signed [63:0] s1_prod_next [0:15];
  logic [7:0]         s1_ch_idx;
  logic signed [31:0] s1_a32;
  logic signed [63:0] s1_v0;
  logic [15:0]        s1_sc16;
  always_comb begin
    s1_ch_idx = 8'd0;
    s1_a32    = 32'sd0;
    s1_v0     = 64'sd0;
    s1_sc16   = 16'd0;
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      s1_ch_idx          = {n_idx_q[3:0], 4'(lane)};
      s1_a32             = $signed(acc_rd_data_i[lane*32 +: 32]);
      s1_v0              = {{32{s1_a32[31]}}, s1_a32}
                           + (cmd_q.bias_en ? {{32{bias_buf[s1_ch_idx][31]}}, bias_buf[s1_ch_idx]} : 64'sd0);
      s1_sc16            = (quant_gran == 2'd1) ? scale_buf[s1_ch_idx] : scale_field;
      s1_prod_next[lane] = s1_v0 * $signed({48'd0, s1_sc16});
    end
  end

  assign cmd_ready_o      = (state_q == PPU_IDLE);
  assign pipe_busy_o      = (state_q != PPU_IDLE);
  assign pipe_idle_o      = (state_q == PPU_IDLE);
  assign fault_valid_o    = fault_oob_q;
  assign fault_irq_mask_o = fault_oob_q ? (7'd1 << IRQ_BIT_L1_OOB) : 7'd0;

  // ===========================================================================
  // Main Sequential FSM
  // ===========================================================================
  logic [15:0] def_stride_c;
  assign def_stride_c = (({2'd0, cmd_i.n_tiles} * 16'd16) + 16'd31) >> 5;

  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      state_q        <= PPU_IDLE;
      cmd_q          <= '0;
      eff_stride_q   <= 16'd0;
      ld_cnt_q       <= 5'd0;
      m_idx_q        <= 14'd0;
      m0_idx_q       <= 4'd0;
      n_idx_q        <= 14'd0;
      acc_bank_q     <= 1'b0;
      acc_base_row_q <= 8'd0;
      res_row_q      <= 128'd0;
      s2_out_q       <= 128'd0;
      fault_oob_q    <= 1'b0;
      for (int l = 0; l < 16; l = l + 1) begin
        s1_prod_q[l] <= 64'sd0;
      end
    end else if (soft_rst_i) begin
      state_q     <= PPU_IDLE;
      fault_oob_q <= 1'b0;
    end else begin
      fault_oob_q <= 1'b0;

      case (state_q)
        PPU_IDLE: begin
          if (cmd_valid_i && cmd_ready_o) begin
            cmd_q          <= cmd_i;
            acc_bank_q     <= cmd_i.acc_src[11];
            acc_base_row_q <= cmd_i.acc_src[8:1];
            eff_stride_q   <= (cmd_i.csr_ppu_attr[31:16] != 16'd0) ? cmd_i.csr_ppu_attr[31:16] : def_stride_c;
            ld_cnt_q       <= 5'd0;
            m_idx_q        <= 14'd0;
            m0_idx_q       <= 4'd0;
            n_idx_q        <= 14'd0;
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
            ld_cnt_q <= 5'd0;
            state_q  <= PPU_LD_BIAS_REQ;
          end else if (quant_gran == 2'd1) begin
            ld_cnt_q <= 5'd0;
            state_q  <= PPU_LD_SC_REQ;
          end else begin
            state_q <= PPU_ROW_ACC_REQ;
          end
        end

        PPU_LD_BIAS_REQ: begin
          if (l1_rd_valid_o && l1_rd_ready_i) state_q <= PPU_LD_BIAS_RSP;
        end

        PPU_LD_BIAS_RSP: begin
          if (l1_rd_rvalid_i) begin
            for (int i = 0; i < 8; i = i + 1) begin
              bias_buf[{ld_cnt_q, 3'(i)}] <= $signed(l1_rd_rdata_i[i*32 +: 32]);
            end
            if (({9'd0, ld_cnt_q} + 14'd1) >= (cmd_q.n_tiles << 1)) begin
              ld_cnt_q <= 5'd0;
              state_q  <= (quant_gran == 2'd1) ? PPU_LD_SC_REQ : PPU_ROW_ACC_REQ;
            end else begin
              ld_cnt_q <= ld_cnt_q + 5'd1;
              state_q  <= PPU_LD_BIAS_REQ;
            end
          end
        end

        PPU_LD_SC_REQ: begin
          if (l1_rd_valid_o && l1_rd_ready_i) state_q <= PPU_LD_SC_RSP;
        end

        PPU_LD_SC_RSP: begin
          if (l1_rd_rvalid_i) begin
            for (int i = 0; i < 16; i = i + 1) begin
              scale_buf[{ld_cnt_q[3:0], 4'(i)}] <= l1_rd_rdata_i[i*16 +: 16];
            end
            if (({9'd0, ld_cnt_q} + 14'd1) >= cmd_q.n_tiles) begin
              ld_cnt_q <= 5'd0;
              state_q  <= PPU_LD_ZP_REQ;
            end else begin
              ld_cnt_q <= ld_cnt_q + 5'd1;
              state_q  <= PPU_LD_SC_REQ;
            end
          end
        end

        PPU_LD_ZP_REQ: begin
          if (l1_rd_valid_o && l1_rd_ready_i) state_q <= PPU_LD_ZP_RSP;
        end

        PPU_LD_ZP_RSP: begin
          if (l1_rd_rvalid_i) begin
            for (int i = 0; i < 16; i = i + 1) begin
              zp_buf[{ld_cnt_q[3:0], 4'(i)}] <= $signed(l1_rd_rdata_i[i*16 +: 16]);
            end
            if (({9'd0, ld_cnt_q} + 14'd1) >= cmd_q.n_tiles) begin
              state_q <= PPU_ROW_ACC_REQ;
            end else begin
              ld_cnt_q <= ld_cnt_q + 5'd1;
              state_q  <= PPU_LD_ZP_REQ;
            end
          end
        end

        PPU_ROW_ACC_REQ: begin
          if (acc_rd_valid_o && acc_rd_ready_i) state_q <= PPU_ROW_ACC_RSP;
        end

        PPU_ROW_ACC_RSP: begin
          if (acc_rd_rvalid_i) begin
            for (int lane = 0; lane < 16; lane = lane + 1) begin
              s1_prod_q[lane] <= s1_prod_next[lane];
            end
            state_q <= res_add_en ? PPU_ROW_RES_REQ : PPU_STAGE2_COMP;
          end
        end

        PPU_ROW_RES_REQ: begin
          if (l1_rd_valid_o && l1_rd_ready_i) state_q <= PPU_ROW_RES_RSP;
        end

        PPU_ROW_RES_RSP: begin
          if (l1_rd_rvalid_i) begin
            res_row_q <= n_idx_q[0] ? l1_rd_rdata_i[255:128] : l1_rd_rdata_i[127:0];
            state_q   <= PPU_STAGE2_COMP;
          end
        end

        PPU_STAGE2_COMP: begin
          s2_out_q <= stage2_res_comb;
          state_q  <= PPU_WR_L1;
        end

        PPU_WR_L1: begin
          if (l1_wr_valid_o && l1_wr_ready_i) begin
            if ((n_idx_q + 14'd1) < cmd_q.n_tiles) begin
              n_idx_q <= n_idx_q + 14'd1;
              state_q <= PPU_ROW_ACC_REQ;
            end else begin
              n_idx_q <= 14'd0;
              if (m0_idx_q < 4'd15) begin
                m0_idx_q <= m0_idx_q + 4'd1;
                state_q  <= PPU_ROW_ACC_REQ;
              end else begin
                m0_idx_q <= 4'd0;
                if ((m_idx_q + 14'd1) < cmd_q.m_tiles) begin
                  m_idx_q <= m_idx_q + 14'd1;
                  state_q <= PPU_ROW_ACC_REQ;
                end else begin
                  state_q <= PPU_IDLE;
                end
              end
            end
          end
        end

        default: state_q <= PPU_IDLE;
      endcase
    end
  end

endmodule
