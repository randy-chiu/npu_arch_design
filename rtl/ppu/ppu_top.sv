// Design-Doc: rtl/docs/2.1c_mxu_ppu_vec_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §3.5, §4.1, §4.2.1, §4.2.2, §4.2.3, §4.2.4, §4.3, §4.4, §7.2.2, 附录 A
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Seat 5: PPU (Phase 2A-2 Fused Post-Processing Pipeline, II = 1)
// Exact Option A Stage Order (Stage 4 Act strictly before Stage 5 ResAdd):
//   Fixed-Point 3-Stage (scale_is_fp16=0, out_dtype in {INT8(0x0), UINT8(0x1)}):
//     S0: ACC || M5 Residual Fetch + 33b Bias/Sign-Magnitude Capture ->
//     S1: 33u x 16u -> 49u Magnitude Scale Multiply ->
//     S2: Symmetric RNE/RTZ Right Shift (0..47) + Single-Adder Signed Restore + 18b Clamp ->
//     S3: + ZP (i16) -> Act (NONE|RELU|CLAMP|RELU6) -> + Res (strictly by res_dtype: sext/zext)
//         -> INT8 [-128,127] / UINT8 [0,255] Sat -> M6 (16B half-line WSTRB)
//   FP16 5-Stage Dequant (scale_is_fp16=1, out_dtype=FP16(0x8), shift_amt=0, II=1):
//     FP-S1: int33_to_fp32_rne (no 64b LZC) + FP16 scale unpack ->
//     FP-S2: Non-fused fp32_mul_rne (24x11 bit-exact) + FP16 ZP unpack ->
//     FP-S3: Non-fused fp32_add_rne (+ZP) + Option A Act/Clamp ->
//     FP-S4: Optional non-fused fp32_add_rne (+Res FP16) ->
//     FP-S5: FP32 -> FP16 (RNE/RTZ, Subnormal, 2^-14-2^-25->0x0400, 65520, NaN->0x7E00)
//            -> M6 (32B full-line WSTRB = 32'hFFFF_FFFF)
// 17-bit L1 OOB pre-check (zero dirty writes -> ppu_l1_oob_o); ltp <= 120; 0 $_DLATCH.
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

    // L1 Crossbar Write Port M6 (INT8/UINT8 16B half-line | FP16 32B full-line WSTRB)
    output logic         l1_wr_valid_o,
    input  logic         l1_wr_ready_i,
    output logic [15:0]  l1_wr_addr_o,
    output logic [255:0] l1_wr_data_o,
    output logic [31:0]  l1_wr_strb_o,

    // Status & Fault Reporting
    output logic         pipe_busy_o,
    output logic         pipe_idle_o,
    output logic         ppu_l1_oob_o,
    output logic         fault_valid_o,
    output logic [6:0]   fault_irq_mask_o
);

  localparam int unsigned L1_MAX_LINES = (L1_KB * 1024) / NPU_L1_LINE_BYTES;
  localparam int unsigned MAX_CH       = 256;

  // ===========================================================================
  // Pure Combinational Arithmetic Helpers (Bounded Depth for ltp <= 120)
  // ===========================================================================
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

  // Balanced CLZ for 32-bit unsigned (exact 0..31 when non-zero)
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

  // Balanced CLZ for 10-bit unsigned (exact 0..9 when non-zero)
  function automatic logic [3:0] clz10(input logic [9:0] x);
    logic [4:0] v5;
    logic [3:0] c;
    if (x[9:5] != 5'd0) begin
      v5 = x[9:5];
      if      (v5[4]) c = 4'd0;
      else if (v5[3]) c = 4'd1;
      else if (v5[2]) c = 4'd2;
      else if (v5[1]) c = 4'd3;
      else            c = v5[0] ? 4'd4 : 4'd4;
    end else begin
      v5 = x[4:0];
      if      (v5[4]) c = 4'd5;
      else if (v5[3]) c = 4'd6;
      else if (v5[2]) c = 4'd7;
      else if (v5[1]) c = 4'd8;
      else            c = v5[0] ? 4'd9 : 4'd9;
    end
    clz10 = c;
  endfunction

  // int33_to_fp32_rne: 0-ULP equivalent to int64_to_fp32_rne over v0 in [-2^32, 2^32-2], zero 64b LZC
  function automatic logic [31:0] int33_to_fp32_rne(input logic sign, input logic [32:0] mag);
    logic [5:0]  lz;
    logic [5:0]  msb;
    logic [31:0] norm_lo;
    logic [7:0]  exp_b;
    logic [22:0] mant23;
    logic        g, st, rnd_inc;
    logic [30:0] em_sum;
    if (mag == 33'd0) begin
      int33_to_fp32_rne = 32'h0000_0000;
    end else begin
      if (mag[32]) begin
        lz = 6'd0;
      end else begin
        lz = {1'b0, clz32(mag[31:0])} + 6'd1;
      end
      msb     = 6'd32 - lz;
      norm_lo = 32'(mag << lz);
      exp_b   = 8'd127 + {2'd0, msb};
      mant23  = norm_lo[31:9];
      g       = norm_lo[8];
      st      = |norm_lo[7:0];
      rnd_inc = g && (st || mant23[0]);
      em_sum  = {exp_b, mant23} + {30'd0, rnd_inc};
      int33_to_fp32_rne = {sign, em_sum};
    end
  endfunction

  // Lossless IEEE-754 FP16 -> FP32 (normalizes FP16 subnormals, canonicalizes NaN -> 0x7FC0_0000)
  function automatic logic [31:0] fp16_to_fp32(input logic [15:0] h);
    logic        s;
    logic [4:0]  e;
    logic [9:0]  m;
    logic [3:0]  lz;
    logic [8:0]  m_norm_lo;
    s = h[15];
    e = h[14:10];
    m = h[9:0];
    if (e == 5'h00) begin
      if (m == 10'd0) begin
        fp16_to_fp32 = {s, 31'd0};
      end else begin
        lz           = clz10(m);
        m_norm_lo    = 9'(m << lz);
        fp16_to_fp32 = {s, (8'd112 - {4'd0, lz}), m_norm_lo, 14'd0};
      end
    end else if (e == 5'h1F) begin
      if (m == 10'd0) fp16_to_fp32 = {s, 8'hFF, 23'd0};
      else            fp16_to_fp32 = 32'h7FC0_0000;
    end else begin
      fp16_to_fp32 = {s, ({3'd0, e} + 8'd112), m, 13'd0};
    end
  endfunction

  // Non-fused FP32 RNE multiply where b originates from fp16_to_fp32 (b[12:0] == 0 guaranteed):
  // Uses exact 24x11 -> 35b significand product (0-ULP identical to 24x24, cuts area & ltp).
  // a comes from int33_to_fp32_rne (0 or normal exp in [127..159]); b has exp in {0, [103..142], 255}.
  // Product exp lies in [103..175], so normal product never overflows or underflows FP32.
  function automatic logic [31:0] fp32_mul_fp16scale_rne(input logic [31:0] a, input logic [18:0] b_hi19);
    logic        sa, sb, s_out;
    logic [7:0]  ea, eb;
    logic [22:0] ma;
    logic [9:0]  mb;
    logic        a_zero, b_zero, b_inf, b_nan;
    logic [23:0] sig_a;
    logic [10:0] sig_b;
    logic [34:0] prod35;
    logic [7:0]  exp_base, exp_norm;
    logic [22:0] mant23;
    logic        g, st, rnd_inc;
    logic [30:0] em_sum;

    sa     = a[31];
    ea     = a[30:23];
    ma     = a[22:0];
    sb     = b_hi19[18];
    eb     = b_hi19[17:10];
    mb     = b_hi19[9:0];
    s_out  = sa ^ sb;
    a_zero = (ea == 8'h00);
    b_zero = (eb == 8'h00);
    b_inf  = (eb == 8'hFF) && (mb == 10'd0);
    b_nan  = (eb == 8'hFF) && (mb != 10'd0);

    if (b_nan || (a_zero && b_inf)) begin
      fp32_mul_fp16scale_rne = 32'h7FC0_0000;
    end else if (b_inf) begin
      fp32_mul_fp16scale_rne = {s_out, 8'hFF, 23'd0};
    end else if (a_zero || b_zero) begin
      fp32_mul_fp16scale_rne = {s_out, 31'd0};
    end else begin
      sig_a    = {1'b1, ma};
      sig_b    = {1'b1, mb};
      prod35   = {11'd0, sig_a} * {24'd0, sig_b};
      exp_base = 8'({1'b0, ea} + {1'b0, eb} - 9'd127);
      if (prod35[34]) begin
        exp_norm = exp_base + 8'd1;
        mant23   = prod35[33:11];
        g        = prod35[10];
        st       = |prod35[9:0];
      end else begin
        exp_norm = exp_base;
        mant23   = prod35[32:10];
        g        = prod35[9];
        st       = |prod35[8:0];
      end
      rnd_inc = g && (st || mant23[0]);
      em_sum  = {exp_norm, mant23} + {30'd0, rnd_inc};
      fp32_mul_fp16scale_rne = {s_out, em_sum};
    end
  endfunction

  // Strict Non-Fused IEEE-754 FP32 RNE Addition split into 2 balanced stages (ltp ~62 + ~58 <= 120):
  //   Stage A (fp32_add_s1): special-case detect + mag compare + align + add/sub -> fp32_add_mid_t
  //   Stage B (fp32_add_s2): normalize (CLZ + shl) + RNE round + overflow -> fp32[31:0]
  typedef struct packed {
    logic        is_bypass;
    logic [31:0] bypass_val;
    logic        s_big;
    logic [7:0]  e_big;
    logic [27:0] sum28;
  } fp32_add_mid_t;

  function automatic fp32_add_mid_t fp32_add_s1(input logic [31:0] a, input logic [31:0] b);
    fp32_add_mid_t r;
    logic        sa, sb, s_big, eff_sub, swap;
    logic [7:0]  ea, eb, e_big, e_sml, ediff;
    logic [22:0] ma, mb;
    logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;
    logic [23:0] m_big, m_sml;
    logic [27:0] big_ext, sml_ext, sum28;
    logic [25:0] sml_26, sml_q26, mask26;
    logic [4:0]  sh5;
    logic        st_align;

    r      = '0;
    sa     = a[31]; ea = a[30:23]; ma = a[22:0];
    sb     = b[31]; eb = b[30:23]; mb = b[22:0];
    a_nan  = (ea == 8'hFF) && (ma != 23'd0);
    b_nan  = (eb == 8'hFF) && (mb != 23'd0);
    a_inf  = (ea == 8'hFF) && (ma == 23'd0);
    b_inf  = (eb == 8'hFF) && (mb == 23'd0);
    a_zero = (ea == 8'h00);
    b_zero = (eb == 8'h00);

    if (a_nan || b_nan) begin
      r.is_bypass  = 1'b1;
      r.bypass_val = 32'h7FC0_0000;
    end else if (a_inf && b_inf) begin
      r.is_bypass  = 1'b1;
      r.bypass_val = (sa != sb) ? 32'h7FC0_0000 : {sa, 8'hFF, 23'd0};
    end else if (a_inf) begin
      r.is_bypass  = 1'b1;
      r.bypass_val = {sa, 8'hFF, 23'd0};
    end else if (b_inf) begin
      r.is_bypass  = 1'b1;
      r.bypass_val = {sb, 8'hFF, 23'd0};
    end else if (a_zero && b_zero) begin
      r.is_bypass  = 1'b1;
      r.bypass_val = {sa & sb, 31'd0};
    end else if (a_zero) begin
      r.is_bypass  = 1'b1;
      r.bypass_val = b;
    end else if (b_zero) begin
      r.is_bypass  = 1'b1;
      r.bypass_val = a;
    end else begin
      swap    = ({ea, ma} < {eb, mb});
      s_big   = swap ? sb : sa;
      e_big   = swap ? eb : ea;
      e_sml   = swap ? ea : eb;
      m_big   = {1'b1, (swap ? mb : ma)};
      m_sml   = {1'b1, (swap ? ma : mb)};
      eff_sub = sa ^ sb;
      ediff   = e_big - e_sml;
      big_ext = {1'b0, m_big, 3'b000};
      sml_26  = {m_sml, 2'b00};

      if (ediff >= 8'd26) begin
        sml_ext = 28'd1;
      end else begin
        sh5      = ediff[4:0];
        sml_q26  = sml_26 >> sh5;
        mask26   = ~(26'h3FF_FFFF << sh5);
        st_align = |(sml_26 & mask26);
        sml_ext  = {1'b0, sml_q26, st_align};
      end

      sum28 = eff_sub ? (big_ext - sml_ext) : (big_ext + sml_ext);

      if (sum28 == 28'd0) begin
        r.is_bypass  = 1'b1;
        r.bypass_val = 32'h0000_0000;
      end else begin
        r.is_bypass = 1'b0;
        r.s_big     = s_big;
        r.e_big     = e_big;
        r.sum28     = sum28;
      end
    end
    fp32_add_s1 = r;
  endfunction

  function automatic logic [31:0] fp32_add_s2(input fp32_add_mid_t mid);
    logic [4:0]  lz;
    logic [25:0] norm26;
    logic [8:0]  exp_norm;
    logic [22:0] mant23;
    logic        g, st, rnd_inc;
    logic [31:0] em_fin;

    if (mid.is_bypass) begin
      fp32_add_s2 = mid.bypass_val;
    end else begin
      if (mid.sum28[27]) begin
        exp_norm = {1'b0, mid.e_big} + 9'd1;
        mant23   = mid.sum28[26:4];
        g        = mid.sum28[3];
        st       = |mid.sum28[2:0];
      end else if (mid.sum28[26]) begin
        exp_norm = {1'b0, mid.e_big};
        mant23   = mid.sum28[25:3];
        g        = mid.sum28[2];
        st       = |mid.sum28[1:0];
      end else begin
        lz     = clz32({mid.sum28[26:0], 5'b1_1111});
        norm26 = 26'(mid.sum28[26:0] << lz);
        if ({1'b0, mid.e_big} <= {4'd0, lz}) begin
          exp_norm = 9'd0;
          mant23   = 23'd0;
          g        = 1'b0;
          st       = 1'b0;
        end else begin
          exp_norm = {1'b0, mid.e_big} - {4'd0, lz};
          mant23   = norm26[25:3];
          g        = norm26[2];
          st       = |norm26[1:0];
        end
      end

      if (exp_norm == 9'd0) begin
        fp32_add_s2 = {mid.s_big, 31'd0};
      end else begin
        rnd_inc = g && (st || mant23[0]);
        em_fin  = {exp_norm, mant23} + {31'd0, rnd_inc};
        if (em_fin[31:23] >= 9'd255) begin
          fp32_add_s2 = {mid.s_big, 8'hFF, 23'd0};
        end else begin
          fp32_add_s2 = {mid.s_big, em_fin[30:23], em_fin[22:0]};
        end
      end
    end
  endfunction

  // IEEE-754 FP32 strict less-than (valid for non-NaN inputs)
  function automatic logic fp32_lt(input logic [31:0] x, input logic [31:0] y);
    logic x_zero, y_zero;
    x_zero = (x[30:0] == 31'd0);
    y_zero = (y[30:0] == 31'd0);
    if (x_zero && y_zero)    fp32_lt = 1'b0;
    else if (x[31] != y[31]) fp32_lt = x[31];
    else if (!x[31])         fp32_lt = (x[30:0] < y[30:0]);
    else                     fp32_lt = (x[30:0] > y[30:0]);
  endfunction

  // IEEE-754 FP32 -> FP16 (RNE/RTZ, Subnormal underflow, 2^-14-2^-25->0x0400, 65520, NaN->0x7E00)
  function automatic logic [15:0] fp32_to_fp16(input logic [31:0] f, input logic [1:0] rmode);
    logic        s, is_nan, is_inf, is_zero, is_rtz;
    logic [7:0]  e;
    logic [4:0]  exp_n;
    logic [22:0] m;
    logic [9:0]  mant10;
    logic        g, st, rnd_inc;
    logic [14:0] em_norm;
    logic [3:0]  dm1;
    logic [23:0] sig24, sig24_s, mask24;
    logic [10:0] sub_sum;

    s       = f[31];
    e       = f[30:23];
    m       = f[22:0];
    is_nan  = (e == 8'hFF) && (m != 23'd0);
    is_inf  = (e == 8'hFF) && (m == 23'd0);
    is_zero = (e == 8'h00) && (m == 23'd0);
    is_rtz  = (rmode == NPU_RMODE_RTZ);

    if (is_nan) begin
      fp32_to_fp16 = 16'h7E00;
    end else if (is_inf) begin
      fp32_to_fp16 = {s, 5'h1F, 10'd0};
    end else if (is_zero) begin
      fp32_to_fp16 = {s, 15'd0};
    end else if (e >= 8'd143) begin
      fp32_to_fp16 = is_rtz ? {s, 5'h1E, 10'h3FF} : {s, 5'h1F, 10'd0};
    end else if (e >= 8'd113) begin
      exp_n   = 5'(e - 8'd112); // 1..30
      mant10  = m[22:13];
      g       = m[12];
      st      = |m[11:0];
      rnd_inc = (!is_rtz) && g && (st || mant10[0]);
      em_norm = {exp_n, mant10} + {14'd0, rnd_inc};
      fp32_to_fp16 = {s, em_norm};
    end else if (e >= 8'd103) begin
      // Unbiased exp in [-24, -15] -> Subnormal (or promotion to 0x0400 on RNE carry)
      dm1     = 4'(8'd112 - e);
      sig24   = {1'b1, m};
      sig24_s = sig24 >> dm1;
      mask24  = ~(24'hFF_FFFF << dm1);
      mant10  = sig24_s[23:14];
      g       = sig24_s[13];
      st      = (|sig24_s[12:0]) || (|(sig24 & mask24));
      rnd_inc = (!is_rtz) && g && (st || mant10[0]);
      sub_sum = {1'b0, mant10} + {10'd0, rnd_inc};
      fp32_to_fp16 = {s, 4'd0, sub_sum[10], sub_sum[9:0]};
    end else if (e == 8'd102) begin
      // Unbiased exp == -25: |f| == 2^-25 ties to even 0; |f| > 2^-25 rounds to 0x0001 under RNE
      if (!is_rtz && (m != 23'd0)) fp32_to_fp16 = {s, 15'h0001};
      else                         fp32_to_fp16 = {s, 15'd0};
    end else begin
      fp32_to_fp16 = {s, 15'd0};
    end
  endfunction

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
  logic [3:0]         res_dtype;
  logic [15:0]        eff_stride_q;
  logic               scale_is_fp16;
  logic [1:0]         quant_gran;
  logic [7:0]         shift_amt;
  logic [15:0]        scale_field;
  logic [15:0]        zp_field;
  logic               res_add_en;
  logic [1:0]         round_mode;
  logic [2:0]         act_type;
  logic signed [15:0] clamp_max_i16;
  logic signed [15:0] clamp_min_i16;
  logic               is_fp16_mode;
  logic               is_u8_mode;

  assign res_l1_addr   = cmd_q.csr_ppu_attr[47:32];
  assign res_dtype     = cmd_q.csr_ppu_attr[15:12];
  assign scale_is_fp16 = cmd_q.csr_quant[42];
  assign quant_gran    = cmd_q.csr_quant[41:40];
  assign shift_amt     = cmd_q.csr_quant[39:32];
  assign scale_field   = cmd_q.csr_quant[31:16];
  assign zp_field      = cmd_q.csr_quant[15:0];
  assign res_add_en    = cmd_q.csr_postop[37];
  assign round_mode    = cmd_q.csr_postop[36:35];
  assign act_type      = cmd_q.csr_postop[34:32];
  assign clamp_max_i16 = $signed(cmd_q.csr_postop[31:16]);
  assign clamp_min_i16 = $signed(cmd_q.csr_postop[15:0]);
  assign is_fp16_mode  = (cmd_q.out_dtype == NPU_DTYPE_FP16);
  assign is_u8_mode    = (cmd_q.out_dtype == NPU_DTYPE_UINT8);

  logic _unused_ok;
  assign _unused_ok = &{1'b0, cmd_i.hdr, cmd_i.csr_ppu_attr[11:0], cmd_i.csr_quant[47:43],
                        cmd_i.csr_postop[47:38], cmd_q.hdr, cmd_q.csr_ppu_attr[31:16],
                        cmd_q.csr_ppu_attr[11:0], cmd_q.csr_quant[47:43], cmd_q.csr_postop[47:38],
                        shift_amt[7:6], cmd_m_rows_m1_c[8], fp1_s32_tmp[12:0], cap_res32_tmp[12:0]};

  // ===========================================================================
  // Local 2 KB Parameter Buffers (NO async reset — gated by FSM preload phase)
  // ===========================================================================
  logic signed [31:0] bias_buf  [0:MAX_CH-1];
  logic [15:0]        scale_buf [0:MAX_CH-1];
  logic [15:0]        zp_buf    [0:MAX_CH-1]; // INT16 (fixed-point) or FP16 (scale_is_fp16=1)

  // ===========================================================================
  // Pre-Registered Bounds-Check & Illegal Check (zero wide $mul in CHK_BOUNDS)
  // ===========================================================================
  logic        chk_dim_oob_q;
  logic [9:0]  chk_mn_q;
  logic [21:0] chk_dst_rows_q;
  logic        acc_bank_q;
  logic [7:0]  acc_base_row_q;
  logic        fault_oob_q;
  logic        fault_illegal_q;
  logic [31:0] fp_cmin32_q;
  logic [31:0] fp_cmax32_q;
  logic        fp_cmin_nan_q;
  logic        fp_cmax_nan_q;
  logic        fp_cmax_lt_cmin_q;

  logic        cmd_i_is_fp16;
  logic [15:0] cmd_def_stride_c;
  logic [15:0] cmd_eff_stride_c;
  logic [8:0]  cmd_m_rows_m1_c;
  logic        cmd_dim_oob_c;

  assign cmd_i_is_fp16    = (cmd_i.out_dtype == NPU_DTYPE_FP16);
  assign cmd_def_stride_c = cmd_i_is_fp16 ? {2'd0, cmd_i.n_tiles}
                                          : (({2'd0, cmd_i.n_tiles} + 16'd1) >> 1);
  assign cmd_eff_stride_c = (cmd_i.csr_ppu_attr[31:16] != 16'd0)
                            ? cmd_i.csr_ppu_attr[31:16] : cmd_def_stride_c;
  assign cmd_m_rows_m1_c  = {cmd_i.m_tiles[4:0], 4'd0} - 9'd1;
  assign cmd_dim_oob_c    = (cmd_i.m_tiles > 14'd16) ||
                            (cmd_i.n_tiles > 14'd16) ||
                            ({16'd0, cmd_eff_stride_c} >= L1_MAX_LINES);

  // Defense-in-depth illegal config check (strictly enforces FP16 0x8 vs Q15 0x4 & scale_is_fp16 binding)
  logic cmd_illegal_q;
  assign cmd_illegal_q =
      !(cmd_q.out_dtype == NPU_DTYPE_INT8 ||
        cmd_q.out_dtype == NPU_DTYPE_UINT8 ||
        cmd_q.out_dtype == NPU_DTYPE_FP16) ||
      (scale_is_fp16 && (!is_fp16_mode || (shift_amt != 8'd0))) ||
      (!scale_is_fp16 && is_fp16_mode) ||
      (res_add_en && !is_fp16_mode &&
       !(res_dtype == NPU_DTYPE_INT8 || res_dtype == NPU_DTYPE_UINT8)) ||
      (res_add_en && is_fp16_mode && (res_dtype != NPU_DTYPE_FP16)) ||
      (quant_gran >= 2'd2) || (shift_amt > 8'd47) ||
      (round_mode >= 2'd2) || (act_type >= 3'd4);

  logic        acc_in_b0, acc_in_b1;
  logic [15:0] acc_off_lines;
  logic [31:0] acc_need_lines;
  logic [31:0] dst_row_tail_lines;
  logic [31:0] dst_need_lines;
  logic [31:0] bias_need_lines;
  logic [31:0] ch_need_lines;
  logic        bounds_oob;

  assign acc_in_b0          = (cmd_q.acc_src >= NPU_ADDR_ACC_BANK0_BASE) && (cmd_q.acc_src <= NPU_ADDR_ACC_BANK0_END);
  assign acc_in_b1          = (cmd_q.acc_src >= NPU_ADDR_ACC_BANK1_BASE) && (cmd_q.acc_src <= NPU_ADDR_ACC_BANK1_END);
  assign acc_off_lines      = cmd_q.acc_src[11] ? (cmd_q.acc_src - NPU_ADDR_ACC_BANK1_BASE)
                                                : (cmd_q.acc_src - NPU_ADDR_ACC_BANK0_BASE);
  assign acc_need_lines     = {17'd0, chk_mn_q, 5'd0};
  assign dst_row_tail_lines = is_fp16_mode ? {18'd0, cmd_q.n_tiles}
                                           : {17'd0, ({1'b0, cmd_q.n_tiles} + 15'd1) >> 1};
  assign dst_need_lines     = {10'd0, chk_dst_rows_q} + dst_row_tail_lines;
  assign bias_need_lines    = {17'd0, cmd_q.n_tiles, 1'b0};
  assign ch_need_lines      = {18'd0, cmd_q.n_tiles};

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
  //   - acc_fifo (depth 4): stores Bias-added {neg[15:0], abs[15:0][32:0], dst[15:0], nidx[3:0]}
  //   - res_fifo (depth 8): stores 256-bit line (FP16 full line | INT8/UINT8 selected half in [127:0])
  //                         depth 8 covers 5-stage FP16 skew (4 acc_fifo + FP-S1..S3 = 7) with 0 bubbles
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
  logic [2:0]              acc_fifo_cnt_q; // resident ready for S1 / FP-S1 (max 4)

  // 8-entry Residual skid FIFO (packed storage, NO async reset)
  //   - Fixed-point (INT8/UINT8): selected 128b half-line in [127:0]
  //   - FP16 (0x8): pre-unpacked top-19b {sign, exp8, mant10} of fp16_to_fp32 per lane in [303:0]
  //     (zero trailing 13b omitted -> eliminates fp16_to_fp32 from FP-S4a critical path!)
  logic [7:0][303:0]       res_fifo_data_q;
  logic [2:0]              res_wr_ptr_q;
  logic [2:0]              res_rd_ptr_q;
  logic [3:0]              res_used_cnt_q; // in-flight + resident (max 8)
  logic [3:0]              res_fifo_cnt_q; // resident ready for S3 / FP-S4a (max 8)

  // Fetch Running Addresses (zero combinational multipliers)
  logic [15:0] f_cur_dst_line;
  logic [15:0] f_cur_res_line;
  logic [3:0]  f_cur_tile_idx;
  logic [7:0]  f_cur_acc_addr;

  assign f_cur_dst_line = f_row_dst_q + (is_fp16_mode ? {2'd0, f_n_idx_q} : {3'd0, f_n_idx_q[13:1]});
  assign f_cur_res_line = f_row_res_q + (is_fp16_mode ? {2'd0, f_n_idx_q} : {3'd0, f_n_idx_q[13:1]});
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
  // Stage 0 Response Capture: Parallel 33b Bias Add & Sign-Magnitude Extract (ltp ~35)
  //   Shared by both Fixed-Point (INT8/UINT8) and FP16 (int33_to_fp32_rne)!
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

  // Pre-unpack incoming FP16 residual on M5 rvalid capture (parallel to ACC capture, ~20 levels)
  logic [303:0] cap_res_fp19_c;
  logic [31:0]  cap_res32_tmp;
  always_comb begin
    cap_res_fp19_c = 304'd0;
    cap_res32_tmp  = 32'd0;
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      cap_res32_tmp                  = fp16_to_fp32(l1_rd_rdata_i[lane*16 +: 16]);
      cap_res_fp19_c[lane*19 +: 19]  = cap_res32_tmp[31:13];
    end
  end

  // ===========================================================================
  // Pipeline Registers & Valid/Ready Flow Control
  //   - Fixed-Point (3-stage): S1 -> S2 -> Out(M6)
  //   - FP16 (5-stage):        FP-S1 -> FP-S2 -> FP-S3 -> FP-S4 -> Out(M6)
  // ===========================================================================
  // Fixed-Point Stage 1 & Stage 2 registers
  logic               s1_vld_q;
  logic [15:0]        s1_neg_q;
  logic [15:0][48:0]  s1_mag_q;
  logic [15:0]        s1_dst_q;
  logic [3:0]         s1_nidx_q;

  logic               s2_vld_q;
  logic [15:0][17:0]  s2_v1_q;
  logic [15:0]        s2_dst_q;
  logic [3:0]         s2_nidx_q;

  // FP16 Balanced Pipeline Registers (FP-S1 -> FP-S2 -> FP-S3a/3b -> FP-S4a/4b -> FP-S5/Out, II=1)
  logic               fp1_vld_q;
  logic [15:0][31:0]  fp1_f0_q;
  logic [15:0][18:0]  fp1_s_hi19_q; // {sign, exp8, mant10} of fp16_to_fp32(scale)
  logic [15:0][15:0]  fp1_zp16_q;
  logic [15:0]        fp1_dst_q;

  logic               fp2_vld_q;
  logic [15:0][31:0]  fp2_fmul_q;
  logic [15:0][31:0]  fp2_z32_q;
  logic [15:0]        fp2_dst_q;

  logic               fp3a_vld_q;
  fp32_add_mid_t      fp3a_mid_q [0:15];
  logic [15:0]        fp3a_dst_q;

  logic               fp3b_vld_q;
  logic [15:0][31:0]  fp3b_f2_q;
  logic [15:0]        fp3b_dst_q;

  logic               fp4a_vld_q;
  fp32_add_mid_t      fp4a_mid_q [0:15];
  logic [15:0]        fp4a_dst_q;

  logic               fp4b_vld_q;
  logic [15:0][31:0]  fp4b_f3_q;
  logic [15:0]        fp4b_dst_q;

  // Shared Output Register -> L1 Write Port M6
  logic               out_vld_q;
  logic [255:0]       out_data_q;
  logic [31:0]        out_strb_q;
  logic [15:0]        out_dst_q;

  logic m6_fire;
  logic out_ready;
  logic res_avail;

  // Fixed-point flow control
  logic s3_fire, s2_ready, s2_fire, s1_ready, s1_fire;

  // FP16 balanced flow control (II = 1)
  logic fp5_fire, fp4b_ready, fp4b_fire, fp4a_ready, fp4a_fire;
  logic fp3b_ready, fp3b_fire, fp3a_ready, fp3a_fire;
  logic fp2_ready, fp2_fire, fp1_ready, fp1_fire;

  // Unified FIFO pop signals
  logic acc_pop_fire;
  logic res_pop_fire;

  assign m6_fire   = l1_wr_valid_o && l1_wr_ready_i;
  assign out_ready = !out_vld_q || m6_fire;
  assign res_avail = !res_add_en || (res_fifo_cnt_q != 4'd0);

  // Fixed-point ready/fire chain
  assign s3_fire   = !is_fp16_mode && s2_vld_q && res_avail && out_ready;
  assign s2_ready  = !s2_vld_q || (res_avail && out_ready);
  assign s2_fire   = !is_fp16_mode && s1_vld_q && s2_ready;
  assign s1_ready  = !s1_vld_q || s2_ready;
  assign s1_fire   = !is_fp16_mode && (acc_fifo_cnt_q != 3'd0) && s1_ready;

  // FP16 balanced ready/fire chain
  assign fp5_fire   = is_fp16_mode && fp4b_vld_q && out_ready;
  assign fp4b_ready = !fp4b_vld_q || out_ready;
  assign fp4b_fire  = is_fp16_mode && fp4a_vld_q && fp4b_ready;
  assign fp4a_ready = !fp4a_vld_q || fp4b_ready;
  assign fp4a_fire  = is_fp16_mode && fp3b_vld_q && res_avail && fp4a_ready;
  assign fp3b_ready = !fp3b_vld_q || (res_avail && fp4a_ready);
  assign fp3b_fire  = is_fp16_mode && fp3a_vld_q && fp3b_ready;
  assign fp3a_ready = !fp3a_vld_q || fp3b_ready;
  assign fp3a_fire  = is_fp16_mode && fp2_vld_q && fp3a_ready;
  assign fp2_ready  = !fp2_vld_q || fp3a_ready;
  assign fp2_fire   = is_fp16_mode && fp1_vld_q && fp2_ready;
  assign fp1_ready  = !fp1_vld_q || fp2_ready;
  assign fp1_fire   = is_fp16_mode && (acc_fifo_cnt_q != 3'd0) && fp1_ready;

  assign acc_pop_fire = s1_fire || fp1_fire;
  assign res_pop_fire = res_add_en && (s3_fire || fp4a_fire);

  // Explicit 4:1 / 8:1 FIFO head muxes (eliminates Yosys non-pow2 *304/*528 $shiftx cones!)
  logic [15:0]       acc_head_neg_c;
  logic [15:0][32:0] acc_head_abs_c;
  logic [15:0]       acc_head_dst_c;
  logic [3:0]        acc_head_nidx_c;
  logic [303:0]      res_head_data_c;

  always_comb begin
    case (acc_rd_ptr_q)
      2'd0: begin
        acc_head_neg_c  = acc_fifo_neg_q[0];
        acc_head_abs_c  = acc_fifo_abs_q[0];
        acc_head_dst_c  = acc_fifo_dst_q[0];
        acc_head_nidx_c = acc_fifo_nidx_q[0];
      end
      2'd1: begin
        acc_head_neg_c  = acc_fifo_neg_q[1];
        acc_head_abs_c  = acc_fifo_abs_q[1];
        acc_head_dst_c  = acc_fifo_dst_q[1];
        acc_head_nidx_c = acc_fifo_nidx_q[1];
      end
      2'd2: begin
        acc_head_neg_c  = acc_fifo_neg_q[2];
        acc_head_abs_c  = acc_fifo_abs_q[2];
        acc_head_dst_c  = acc_fifo_dst_q[2];
        acc_head_nidx_c = acc_fifo_nidx_q[2];
      end
      default: begin
        acc_head_neg_c  = acc_fifo_neg_q[3];
        acc_head_abs_c  = acc_fifo_abs_q[3];
        acc_head_dst_c  = acc_fifo_dst_q[3];
        acc_head_nidx_c = acc_fifo_nidx_q[3];
      end
    endcase

    case (res_rd_ptr_q)
      3'd0:    res_head_data_c = res_fifo_data_q[0];
      3'd1:    res_head_data_c = res_fifo_data_q[1];
      3'd2:    res_head_data_c = res_fifo_data_q[2];
      3'd3:    res_head_data_c = res_fifo_data_q[3];
      3'd4:    res_head_data_c = res_fifo_data_q[4];
      3'd5:    res_head_data_c = res_fifo_data_q[5];
      3'd6:    res_head_data_c = res_fifo_data_q[6];
      default: res_head_data_c = res_fifo_data_q[7];
    endcase
  end

  // ===========================================================================
  // Fixed-Point Stage 1 Combinational: 33u x 16u -> 49u Unsigned Scale Multiply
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
      s1_ch_idx         = {acc_head_nidx_c, 4'(lane)};
      s1_sc16           = (quant_gran == 2'd1) ? scale_buf[s1_ch_idx] : scale_field;
      s1_abs33          = acc_head_abs_c[lane];
      s1_mag_next[lane] = {16'd0, s1_abs33} * {33'd0, s1_sc16};
    end
  end

  // ===========================================================================
  // Fixed-Point Stage 2 Combinational: Symmetric RNE/RTZ Right Shift (0..47) + Sign Restore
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
        s2_inc    = (round_mode == NPU_RMODE_RNE) && s2_rbit && (s2_sticky || s2_quot[0]);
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
  // Fixed-Point Stage 3 Combinational: Option A (+ZP -> Act -> +Res(by res_dtype) -> INT8/UINT8 Sat)
  // ===========================================================================
  logic [127:0]       s3_out_next;
  logic [7:0]         s3_ch_idx;
  logic signed [15:0] s3_zp16;
  logic [7:0]         s3_r8_raw;
  logic signed [18:0] s3_v1_19, s3_zp19, s3_cmin19, s3_cmax19, s3_r19;
  logic signed [18:0] s3_q, s3_a, s3_vout;

  assign s3_cmin19 = {{3{clamp_min_i16[15]}}, clamp_min_i16};
  assign s3_cmax19 = {{3{clamp_max_i16[15]}}, clamp_max_i16};

  always_comb begin
    s3_ch_idx = 8'd0;
    s3_zp16   = 16'sd0;
    s3_r8_raw = 8'd0;
    s3_v1_19  = 19'sd0;
    s3_zp19   = 19'sd0;
    s3_r19    = 19'sd0;
    s3_q      = 19'sd0;
    s3_a      = 19'sd0;
    s3_vout   = 19'sd0;

    for (int lane = 0; lane < 16; lane = lane + 1) begin
      s3_ch_idx = {s2_nidx_q, 4'(lane)};
      s3_zp16   = (quant_gran == 2'd1) ? $signed(zp_buf[s3_ch_idx]) : $signed(zp_field);
      s3_r8_raw = res_head_data_c[lane*8 +: 8];
      s3_v1_19  = {{1{s2_v1_q[lane][17]}}, s2_v1_q[lane]};
      s3_zp19   = {{3{s3_zp16[15]}}, s3_zp16};
      // Unified fixed-point Stage 5 residual extension: strictly & uniquely governed by res_dtype
      s3_r19    = (res_dtype == NPU_DTYPE_UINT8) ? {11'd0, s3_r8_raw}
                                                 : {{11{s3_r8_raw[7]}}, s3_r8_raw};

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

      if (is_u8_mode) begin
        if (s3_vout < 19'sd0)        s3_out_next[lane*8 +: 8] = 8'd0;
        else if (s3_vout > 19'sd255) s3_out_next[lane*8 +: 8] = 8'd255;
        else                         s3_out_next[lane*8 +: 8] = s3_vout[7:0];
      end else begin
        if (s3_vout < -19'sd128)     s3_out_next[lane*8 +: 8] = 8'h80;
        else if (s3_vout > 19'sd127) s3_out_next[lane*8 +: 8] = 8'h7F;
        else                         s3_out_next[lane*8 +: 8] = s3_vout[7:0];
      end
    end
  end

  // ===========================================================================
  // FP16 5-Stage Balanced Dequantization Combinational Datapaths (FP-S1..FP-S5)
  // ===========================================================================
  // FP-S1: int33_to_fp32_rne + FP16 scale unpack (top 19b) + ZP latch
  logic [15:0][31:0] fp1_f0_next;
  logic [15:0][18:0] fp1_s_hi19_next;
  logic [15:0][15:0] fp1_zp16_next;
  logic [7:0]        fp1_ch_idx;
  logic [15:0]       fp1_sc_raw;
  logic [31:0]       fp1_s32_tmp;

  always_comb begin
    fp1_ch_idx  = 8'd0;
    fp1_sc_raw  = 16'd0;
    fp1_s32_tmp = 32'd0;
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      fp1_ch_idx            = {acc_head_nidx_c, 4'(lane)};
      fp1_sc_raw            = (quant_gran == 2'd1) ? scale_buf[fp1_ch_idx] : scale_field;
      fp1_s32_tmp           = fp16_to_fp32(fp1_sc_raw);
      fp1_f0_next[lane]     = int33_to_fp32_rne(acc_head_neg_c[lane], acc_head_abs_c[lane]);
      fp1_s_hi19_next[lane] = fp1_s32_tmp[31:13];
      fp1_zp16_next[lane]   = (quant_gran == 2'd1) ? zp_buf[fp1_ch_idx] : zp_field;
    end
  end

  // FP-S2: Non-fused fp32_mul_rne (24x11 bit-exact) + parallel FP16 ZP unpack
  logic [15:0][31:0] fp2_fmul_next;
  logic [15:0][31:0] fp2_z32_next;

  always_comb begin
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      fp2_fmul_next[lane] = fp32_mul_fp16scale_rne(fp1_f0_q[lane], fp1_s_hi19_q[lane]);
      fp2_z32_next[lane]  = fp16_to_fp32(fp1_zp16_q[lane]);
    end
  end

  // FP-S3a: Non-fused fp32_add_s1 (+ZP align & sum, ltp ~62)
  fp32_add_mid_t fp3a_mid_next [0:15];
  always_comb begin
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      fp3a_mid_next[lane] = fp32_add_s1(fp2_fmul_q[lane], fp2_z32_q[lane]);
    end
  end

  // FP-S3b: Non-fused fp32_add_s2 (+ZP norm & RNE) + Option A Activation / Clamp (ltp ~85)
  logic [15:0][31:0] fp3b_f2_next;
  logic [31:0]       fp3b_f1_tmp;
  logic              fp3b_f1_nan;
  logic              fp3b_lo_hit, fp3b_hi_hit;

  always_comb begin
    fp3b_f1_tmp = 32'd0;
    fp3b_f1_nan = 1'b0;
    fp3b_lo_hit = 1'b0;
    fp3b_hi_hit = 1'b0;
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      fp3b_f1_tmp = fp32_add_s2(fp3a_mid_q[lane]);
      fp3b_f1_nan = (fp3b_f1_tmp[30:23] == 8'hFF) && (fp3b_f1_tmp[22:0] != 23'd0);
      fp3b_lo_hit = !fp_cmin_nan_q && fp32_lt(fp3b_f1_tmp, fp_cmin32_q);
      fp3b_hi_hit = !fp_cmax_nan_q && fp32_lt(fp_cmax32_q, fp3b_f1_tmp);
      case (act_type)
        3'd0: fp3b_f2_next[lane] = fp3b_f1_tmp;
        3'd1: begin
          // RELU: clamp strictly < +0.0 to +0.0 (preserve NaN and +0.0/-0.0)
          if (!fp3b_f1_nan && fp3b_f1_tmp[31] && (fp3b_f1_tmp[30:0] != 31'd0)) begin
            fp3b_f2_next[lane] = 32'h0000_0000;
          end else begin
            fp3b_f2_next[lane] = fp3b_f1_tmp;
          end
        end
        3'd2,
        3'd3: begin
          // CLAMP / RELU6: guard against NaN f1 and NaN clamp_min/clamp_max (bit-exact with ppu_math.py)
          if (fp3b_f1_nan) begin
            fp3b_f2_next[lane] = fp3b_f1_tmp;
          end else if (fp3b_hi_hit || (fp3b_lo_hit && fp_cmax_lt_cmin_q)) begin
            fp3b_f2_next[lane] = fp_cmax32_q;
          end else if (fp3b_lo_hit) begin
            fp3b_f2_next[lane] = fp_cmin32_q;
          end else begin
            fp3b_f2_next[lane] = fp3b_f1_tmp;
          end
        end
        default: fp3b_f2_next[lane] = fp3b_f1_tmp;
      endcase
    end
  end

  // FP-S4a: Optional Residual (pre-unpacked 19b -> 32b zero-gate!) + Non-fused fp32_add_s1
  fp32_add_mid_t fp4a_mid_next [0:15];
  logic [31:0]   fp4a_res32_tmp;
  fp32_add_mid_t fp4a_pass_tmp;

  always_comb begin
    fp4a_res32_tmp = 32'd0;
    fp4a_pass_tmp  = '0;
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      fp4a_res32_tmp = {res_head_data_c[lane*19 +: 19], 13'd0};
      if (res_add_en) begin
        fp4a_mid_next[lane] = fp32_add_s1(fp3b_f2_q[lane], fp4a_res32_tmp);
      end else begin
        fp4a_pass_tmp            = '0;
        fp4a_pass_tmp.is_bypass  = 1'b1;
        fp4a_pass_tmp.bypass_val = fp3b_f2_q[lane];
        fp4a_mid_next[lane]      = fp4a_pass_tmp;
      end
    end
  end

  // FP-S4b: Optional Residual Non-fused fp32_add_s2 (ltp ~58)
  logic [15:0][31:0] fp4b_f3_next;
  always_comb begin
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      fp4b_f3_next[lane] = fp32_add_s2(fp4a_mid_q[lane]);
    end
  end

  // FP-S5: FP32 -> FP16 RNE/RTZ (32B Full Line, ltp ~55)
  logic [255:0] fp5_out_next;
  always_comb begin
    for (int lane = 0; lane < 16; lane = lane + 1) begin
      fp5_out_next[lane*16 +: 16] = fp32_to_fp16(fp4b_f3_q[lane], round_mode);
    end
  end

  // ===========================================================================
  // L1 Write Port M6 & Status Outputs
  // ===========================================================================
  assign l1_wr_valid_o    = out_vld_q;
  assign l1_wr_addr_o     = out_dst_q;
  assign l1_wr_data_o     = out_data_q;
  assign l1_wr_strb_o     = out_strb_q;

  assign cmd_ready_o      = (state_q == PPU_IDLE);
  assign pipe_busy_o      = (state_q != PPU_IDLE);
  assign pipe_idle_o      = (state_q == PPU_IDLE);
  assign ppu_l1_oob_o     = fault_oob_q;
  assign fault_valid_o    = fault_oob_q || fault_illegal_q;
  assign fault_irq_mask_o = (fault_oob_q     ? (7'd1 << IRQ_BIT_L1_OOB)       : 7'd0) |
                            (fault_illegal_q ? (7'd1 << IRQ_BIT_ILLEGAL_INSN) : 7'd0);

  // ===========================================================================
  // Bulk Datapath Sequential Block (NO async reset — clean FF/SRAM inference)
  // ===========================================================================
  always_ff @(posedge clk_core) begin
    // Pre-unpack FP16 clamp limits & NaN guards in PPU_CHK_BOUNDS
    if (state_q == PPU_CHK_BOUNDS) begin
      logic [31:0] cmin32_w, cmax32_w;
      logic        cmin_nan_w, cmax_nan_w;
      cmin32_w          = fp16_to_fp32(cmd_q.csr_postop[15:0]);
      cmax32_w          = fp16_to_fp32(cmd_q.csr_postop[31:16]);
      cmin_nan_w        = (cmd_q.csr_postop[14:10] == 5'h1F) && (cmd_q.csr_postop[9:0] != 10'd0);
      cmax_nan_w        = (cmd_q.csr_postop[30:26] == 5'h1F) && (cmd_q.csr_postop[25:16] != 10'd0);
      fp_cmin32_q       <= cmin32_w;
      fp_cmax32_q       <= cmax32_w;
      fp_cmin_nan_q     <= cmin_nan_w;
      fp_cmax_nan_q     <= cmax_nan_w;
      fp_cmax_lt_cmin_q <= !cmin_nan_w && !cmax_nan_w && fp32_lt(cmax32_w, cmin32_w);
    end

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
            zp_buf[{pre_rsp_idx_q[3:0], 4'(i)}] <= l1_rd_rdata_i[i*16 +: 16];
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

    // Residual response capture into 8-entry skid FIFO (pre-unpacked 19b/lane for FP16; 128b half for 8b)
    if ((state_q == PPU_PIPE_RUN) && l1_rd_rvalid_i) begin
      if (is_fp16_mode) begin
        res_fifo_data_q[res_wr_ptr_q] <= cap_res_fp19_c;
      end else begin
        res_fifo_data_q[res_wr_ptr_q] <= {176'd0, (res_rsp_half_q ? l1_rd_rdata_i[255:128]
                                                                  : l1_rd_rdata_i[127:0])};
      end
    end

    // Fixed-point 3-stage datapath registers
    if (s1_fire) begin
      s1_neg_q  <= acc_head_neg_c;
      s1_mag_q  <= s1_mag_next;
      s1_dst_q  <= acc_head_dst_c;
      s1_nidx_q <= acc_head_nidx_c;
    end
    if (s2_fire) begin
      s2_v1_q   <= s2_v1_next;
      s2_dst_q  <= s1_dst_q;
      s2_nidx_q <= s1_nidx_q;
    end

    // FP16 5-stage datapath registers
    if (fp1_fire) begin
      fp1_f0_q     <= fp1_f0_next;
      fp1_s_hi19_q <= fp1_s_hi19_next;
      fp1_zp16_q   <= fp1_zp16_next;
      fp1_dst_q    <= acc_head_dst_c;
    end
    if (fp2_fire) begin
      fp2_fmul_q <= fp2_fmul_next;
      fp2_z32_q  <= fp2_z32_next;
      fp2_dst_q  <= fp1_dst_q;
    end
    if (fp3a_fire) begin
      for (int lane = 0; lane < 16; lane = lane + 1) begin
        fp3a_mid_q[lane] <= fp3a_mid_next[lane];
      end
      fp3a_dst_q <= fp2_dst_q;
    end
    if (fp3b_fire) begin
      fp3b_f2_q  <= fp3b_f2_next;
      fp3b_dst_q <= fp3a_dst_q;
    end
    if (fp4a_fire) begin
      for (int lane = 0; lane < 16; lane = lane + 1) begin
        fp4a_mid_q[lane] <= fp4a_mid_next[lane];
      end
      fp4a_dst_q <= fp3b_dst_q;
    end
    if (fp4b_fire) begin
      fp4b_f3_q  <= fp4b_f3_next;
      fp4b_dst_q <= fp4a_dst_q;
    end

    // Shared M6 output payload register
    if (s3_fire) begin
      out_dst_q  <= s2_dst_q;
      out_data_q <= s2_nidx_q[0] ? {s3_out_next, 128'd0} : {128'd0, s3_out_next};
      out_strb_q <= s2_nidx_q[0] ? 32'hFFFF_0000         : 32'h0000_FFFF;
    end else if (fp5_fire) begin
      out_dst_q  <= fp4b_dst_q;
      out_data_q <= fp5_out_next;
      out_strb_q <= 32'hFFFF_FFFF;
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
      fault_illegal_q <= 1'b0;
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
      fp1_vld_q       <= 1'b0;
      fp2_vld_q       <= 1'b0;
      fp3a_vld_q      <= 1'b0;
      fp3b_vld_q      <= 1'b0;
      fp4a_vld_q      <= 1'b0;
      fp4b_vld_q      <= 1'b0;
      out_vld_q       <= 1'b0;
    end else if (soft_rst_i) begin
      state_q         <= PPU_IDLE;
      fault_oob_q     <= 1'b0;
      fault_illegal_q <= 1'b0;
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
      fp1_vld_q       <= 1'b0;
      fp2_vld_q       <= 1'b0;
      fp3a_vld_q      <= 1'b0;
      fp3b_vld_q      <= 1'b0;
      fp4a_vld_q      <= 1'b0;
      fp4b_vld_q      <= 1'b0;
      out_vld_q       <= 1'b0;
    end else begin
      fault_oob_q     <= 1'b0;
      fault_illegal_q <= 1'b0;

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
            fp1_vld_q       <= 1'b0;
            fp2_vld_q       <= 1'b0;
            fp3a_vld_q      <= 1'b0;
            fp3b_vld_q      <= 1'b0;
            fp4a_vld_q      <= 1'b0;
            fp4b_vld_q      <= 1'b0;
            out_vld_q       <= 1'b0;
            state_q         <= PPU_CHK_BOUNDS;
          end
        end

        PPU_CHK_BOUNDS: begin
          if (cmd_illegal_q) begin
            fault_illegal_q <= 1'b1;
            state_q         <= PPU_IDLE;
          end else if ((cmd_q.m_tiles == 14'd0) || (cmd_q.n_tiles == 14'd0)) begin
            state_q         <= PPU_IDLE;
          end else if (bounds_oob) begin
            fault_oob_q     <= 1'b1;
            state_q         <= PPU_IDLE;
          end else if (cmd_q.bias_en) begin
            pre_phase_q     <= 2'd0;
            pre_req_cnt_q   <= 6'd0;
            pre_addr_q      <= cmd_q.l1_bias;
            pre_inflight_q  <= 1'b0;
            state_q         <= PPU_PRELOAD_PARAM;
          end else if (quant_gran == 2'd1) begin
            pre_phase_q     <= 2'd1;
            pre_req_cnt_q   <= 6'd0;
            pre_addr_q      <= scale_field;
            pre_inflight_q  <= 1'b0;
            state_q         <= PPU_PRELOAD_PARAM;
          end else begin
            state_q         <= PPU_PIPE_RUN;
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
          if (acc_pop_fire)    acc_rd_ptr_q <= acc_rd_ptr_q + 2'd1;
          acc_used_cnt_q <= acc_used_cnt_q + {2'd0, acc_req_fire}    - {2'd0, acc_pop_fire};
          acc_fifo_cnt_q <= acc_fifo_cnt_q + {2'd0, acc_rd_rvalid_i} - {2'd0, acc_pop_fire};

          if (l1_rd_rvalid_i) res_wr_ptr_q <= res_wr_ptr_q + 3'd1;
          if (res_pop_fire)   res_rd_ptr_q <= res_rd_ptr_q + 3'd1;
          res_used_cnt_q <= res_used_cnt_q + {3'd0, res_req_fire}   - {3'd0, res_pop_fire};
          res_fifo_cnt_q <= res_fifo_cnt_q + {3'd0, l1_rd_rvalid_i} - {3'd0, res_pop_fire};

          // Fixed-point 3-stage valid chain advance
          if (s1_fire)       s1_vld_q <= 1'b1;
          else if (s2_ready) s1_vld_q <= 1'b0;

          if (s2_fire)                    s2_vld_q <= 1'b1;
          else if (res_avail && out_ready) s2_vld_q <= 1'b0;

          // FP16 balanced valid chain advance
          if (fp1_fire)       fp1_vld_q <= 1'b1;
          else if (fp2_ready) fp1_vld_q <= 1'b0;

          if (fp2_fire)        fp2_vld_q <= 1'b1;
          else if (fp3a_ready) fp2_vld_q <= 1'b0;

          if (fp3a_fire)       fp3a_vld_q <= 1'b1;
          else if (fp3b_ready) fp3a_vld_q <= 1'b0;

          if (fp3b_fire)                    fp3b_vld_q <= 1'b1;
          else if (res_avail && fp4a_ready) fp3b_vld_q <= 1'b0;

          if (fp4a_fire)       fp4a_vld_q <= 1'b1;
          else if (fp4b_ready) fp4a_vld_q <= 1'b0;

          if (fp4b_fire)      fp4b_vld_q <= 1'b1;
          else if (out_ready) fp4b_vld_q <= 1'b0;

          // Shared M6 output valid
          if (s3_fire || fp5_fire) out_vld_q <= 1'b1;
          else if (m6_fire)        out_vld_q <= 1'b0;

          // Complete when all beats fetched, drained, and last M6 write accepted
          if (f_done_q && (acc_used_cnt_q == 3'd0) && (!res_add_en || (res_used_cnt_q == 4'd0)) &&
              !s1_vld_q && !s2_vld_q &&
              !fp1_vld_q && !fp2_vld_q && !fp3a_vld_q && !fp3b_vld_q &&
              !fp4a_vld_q && !fp4b_vld_q &&
              (!out_vld_q || m6_fire)) begin
            state_q <= PPU_IDLE;
          end
        end

        default: state_q <= PPU_IDLE;
      endcase
    end
  end

endmodule
