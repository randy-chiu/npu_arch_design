// Seat 2: Core Frontend (4KB InstFIFO, 64-bit Phase 2A-2 Decoder [24 Active Ops], 4-Level HW Loop,
//         8-Slot @AGU, 22x48b Shadow CSRs, 5-Pipe Snapshot FIFOs Depth-8 [401b/202b/118b/244b/130b],
//         16x4-bit Event Scoreboard, S0..S255 RF)
// Design-Doc: rtl/docs/2.1a_frontend_csu_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.3, §2.0, §2.1, §2.1.1, §2.2, §3.2, §3.2.1, §4.3, §4.4, §5.3, §5.4, §6.3, §6.4, §6.5, §7.1, §7.2, §7.3, §8.1
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
`include "npu_p1_pkg.sv"

module core_frontend (
    input  logic              clk_core,
    input  logic              rst_core_n,
    input  logic              soft_rst_i,

    // Global CSU Interface
    input  logic              start_valid_i,
    output logic              start_ready_o,
    input  logic [47:0]       cmd_base_addr_i,
    input  logic [31:0]       cmd_len_bytes_i,
    input  logic              stop_fetch_i,
    input  logic [8*48-1:0]   ext_base_flat_i,
    input  logic [31:0]       perf_cycle_lo_i,

    output logic              halt_valid_o,
    output logic              halt_notify_o,
    output logic [15:0]       comp_code_o,
    output logic              fault_valid_o,
    output logic [6:0]        fault_irq_mask_o,
    output logic [29:0]       cur_pc_o,
    output logic              issue_active_o,

    // Instruction Fetch Interface (to TMA AXI4 AR/R Arbiter)
    output logic              ifetch_req_valid_o,
    input  logic              ifetch_req_ready_i,
    output logic [47:0]       ifetch_req_addr_o,
    output logic [15:0]       ifetch_req_bytes_o,
    input  logic              ifetch_rsp_valid_i,
    output logic              ifetch_rsp_ready_o,
    input  logic [63:0]       ifetch_rsp_data_i,
    input  logic              ifetch_rsp_err_i,

    // 5 Execution Pipe Command Interfaces (WAIT/SET handled locally inside Frontend FIFO heads)
    output logic              cmd_tma_ld_valid_o,
    input  logic              cmd_tma_ld_ready_i,
    output npu_tma_ld_cmd_t   cmd_tma_ld_o,

    output logic              cmd_tma_st_valid_o,
    input  logic              cmd_tma_st_ready_i,
    output npu_tma_st_cmd_t   cmd_tma_st_o,

    output logic              cmd_mxu_valid_o,
    input  logic              cmd_mxu_ready_i,
    output npu_mxu_cmd_t      cmd_mxu_o,

    output logic              cmd_ppu_valid_o,
    input  logic              cmd_ppu_ready_i,
    output npu_ppu_cmd_t      cmd_ppu_o,

    output logic              cmd_vec_valid_o,
    input  logic              cmd_vec_ready_i,
    output npu_vec_cmd_t      cmd_vec_o,

    // 5 Execution Pipe Idle Feedback (1 when pipe completely drained including BRESP/ACC flush)
    input  logic [4:0]        pipe_idle_i,

    // Vector Scalar Register File Port (S0..S255)
    input  logic              sreg_vec_wr_en_i,
    input  logic [7:0]        sreg_vec_wr_idx_i,
    input  logic [31:0]       sreg_vec_wr_data_i,
    input  logic [7:0]        sreg_vec_rd0_idx_i,
    output logic [31:0]       sreg_vec_rd0_data_o,
    input  logic [7:0]        sreg_vec_rd1_idx_i,
    output logic [31:0]       sreg_vec_rd1_data_o
);

  localparam int unsigned INST_BUF_DEPTH = 512; // 4 KB = 512 x 64-bit instructions
  localparam int unsigned FIFO_DEPTH     = 8;

  // Unpack Host-Only G0 EXT_BASE_0..7
  logic [47:0] ext_base [0:7];
  genvar g_eb;
  generate
    for (g_eb = 0; g_eb < 8; g_eb = g_eb + 1) begin : gen_eb_unp
      assign ext_base[g_eb] = ext_base_flat_i[g_eb*48 +: 48];
    end
  endgenerate

  // Frontend Main FSM
  typedef enum logic [2:0] {
    FE_IDLE       = 3'd0,
    FE_FETCH_REQ  = 3'd1,
    FE_FETCH_WAIT = 3'd2,
    FE_RUN        = 3'd3,
    FE_HALT_DRAIN = 3'd4,
    FE_FAULT      = 3'd5
  } fe_state_e;

  fe_state_e fe_state_q;

  logic [47:0] cmd_base_q;
  logic [29:0] total_insns_q;
  logic [29:0] pc_q;
  logic [29:0] win_base_q;
  logic [9:0]  win_cnt_q;      // number of valid instructions in inst_mem (0..512)
  logic [9:0]  fetch_target_q; // number of instructions expected in current refill
  logic        insn_valid_q;   // 1 when inst_mem_rdata_q holds valid instruction at pc_q
  logic        halt_notify_q;
  logic [15:0] comp_code_q;
  logic        fault_valid_q;
  logic [6:0]  fault_mask_q;

  // 4 KB Instruction Window Buffer (512 x 64-bit, Single-Port Synchronous BRAM)
  (* ram_style = "block" *)
  logic [63:0] inst_mem [0:INST_BUF_DEPTH-1];
  logic        inst_mem_we;
  logic        inst_mem_re;
  logic        inst_mem_en;
  logic [8:0]  inst_mem_raddr;
  logic [8:0]  inst_mem_addr;
  logic [63:0] inst_mem_rdata_q;

  // Scalar RF Instance (rd0 time-division shared by LOOP_BEGIN dyn_sreg and TMA_RESIZE scale_sreg)
  logic        sreg_movi_wr_en;
  logic [7:0]  sreg_movi_wr_idx;
  logic [31:0] sreg_movi_wr_data;
  logic [7:0]  sreg_fe_rd_idx;
  logic [31:0] sreg_fe_rd_data;

  scalar_rf_256x32 u_scalar_rf (
      .clk             (clk_core),
      .rst_n           (rst_core_n),
      .perf_cycle_lo_i (perf_cycle_lo_i),
      .wr0_en          (sreg_movi_wr_en),
      .wr0_idx         (sreg_movi_wr_idx),
      .wr0_data        (sreg_movi_wr_data),
      .wr1_en          (sreg_vec_wr_en_i),
      .wr1_idx         (sreg_vec_wr_idx_i),
      .wr1_data        (sreg_vec_wr_data_i),
      .rd0_idx         (sreg_fe_rd_idx),
      .rd0_data        (sreg_fe_rd_data),
      .rd1_idx         (sreg_vec_rd0_idx_i),
      .rd1_data        (sreg_vec_rd0_data_o),
      .rd2_idx         (sreg_vec_rd1_idx_i),
      .rd2_data        (sreg_vec_rd1_data_o)
  );

  // 4-Level Hardware Loop State
  logic        loop_active_q   [0:3];
  logic [29:0] loop_start_pc_q [0:3];
  logic [31:0] loop_cnt_q      [0:3];

  // 8-Slot @AGU State
  logic        agu_mode_q        [0:7]; // 0: EXT_32B, 1: L1_16B
  logic        agu_rst_on_exit_q [0:7];
  logic [1:0]  agu_rst_lvl_q     [0:7];
  logic [3:0]  agu_pp_lvl_mask_q [0:7];
  logic [31:0] agu_base_acc_q    [0:7];
  logic [31:0] agu_saved_base_q  [0:7];
  logic [15:0] agu_pp_xor_q      [0:7];
  logic        agu_pp_phase_q    [0:7];
  logic [31:0] agu_step_q        [0:7][0:3];

  // Shadow CSRs (22 x 48b across G1..G6, reset on DOORBELL/soft-reset; CSR_POSTOP_0..3 = NPU_CSR_POSTOP_RESET)
  // Some CSR fields are architecturally stored for Iter-2B/Gen-2 datapaths (W4A8/L2 attr).
  /* verilator lint_off UNUSEDSIGNAL */
  logic [47:0] csr_quant_q        [0:3];
  logic [47:0] csr_postop_q       [0:3];
  logic [47:0] csr_ext_axi_attr_q;
  logic [47:0] csr_wgt_dequant_q;
  logic [47:0] csr_tma_ld_stride_q;
  logic [47:0] csr_tma_ld_shape_q;
  logic [47:0] csr_tma_ld_attr_q;
  logic [47:0] csr_tma_ld_aux0_q;
  logic [47:0] csr_tma_ld_aux1_q;
  logic [47:0] csr_tma_ld_aux2_q;
  logic [47:0] csr_tma_st_stride_q;
  logic [47:0] csr_tma_st_shape_q;
  logic [47:0] csr_tma_st_attr_q;
  logic [47:0] csr_mxu_shape_q;
  logic [47:0] csr_ppu_attr_q;
  logic [47:0] csr_vec_shape_q;
  logic        _unused_len;
  assign _unused_len = &{1'b0, cmd_len_bytes_i[2:0]};
  /* verilator lint_on UNUSEDSIGNAL */

  // 16 x 4-bit Event Scoreboard
  logic [3:0]  evt_cnt_q [0:15];
  logic [15:0] evt_gt0;
  always_comb begin
    for (int i = 0; i < 16; i = i + 1) begin
      evt_gt0[i] = (evt_cnt_q[i] != 4'd0);
    end
  end

  // 5-Pipe Snapshot Command FIFOs (depth 8 each)
  npu_tma_ld_cmd_t fifo_ld_mem  [0:FIFO_DEPTH-1];
  npu_tma_st_cmd_t fifo_st_mem  [0:FIFO_DEPTH-1];
  npu_mxu_cmd_t    fifo_mxu_mem [0:FIFO_DEPTH-1];
  npu_ppu_cmd_t    fifo_ppu_mem [0:FIFO_DEPTH-1];
  npu_vec_cmd_t    fifo_vec_mem [0:FIFO_DEPTH-1];

  logic [2:0] fifo_wptr_q [0:4];
  logic [2:0] fifo_rptr_q [0:4];
  logic [3:0] fifo_cnt_q  [0:4];
  logic [4:0] fifo_empty;
  logic [4:0] fifo_full;

  // Guard 1-cycle launch window so SET_EVENT right behind a launched op sees pipe busy
  logic [4:0] pipe_just_launched_q;

  always_comb begin
    for (int p = 0; p < 5; p = p + 1) begin
      fifo_empty[p] = (fifo_cnt_q[p] == 4'd0);
      fifo_full[p]  = (fifo_cnt_q[p] == 4'd8);
    end
  end

  // Head entries of each pipe FIFO (flattened arrays of scalars/vectors for Yosys SV compatibility)
  npu_tma_ld_cmd_t head_ld;
  npu_tma_st_cmd_t head_st;
  npu_mxu_cmd_t    head_mxu;
  npu_ppu_cmd_t    head_ppu;
  npu_vec_cmd_t    head_vec;

  logic [4:0]      head_is_set;
  logic [4:0]      head_is_wait;
  logic [4:0]      head_consume;
  logic [15:0]     head_evt_mask [0:4];

  assign head_ld  = fifo_ld_mem[fifo_rptr_q[0]];
  assign head_st  = fifo_st_mem[fifo_rptr_q[1]];
  assign head_mxu = fifo_mxu_mem[fifo_rptr_q[2]];
  assign head_ppu = fifo_ppu_mem[fifo_rptr_q[3]];
  assign head_vec = fifo_vec_mem[fifo_rptr_q[4]];

  assign head_is_set   = {head_vec.hdr.is_set_evt,  head_ppu.hdr.is_set_evt,  head_mxu.hdr.is_set_evt,  head_st.hdr.is_set_evt,  head_ld.hdr.is_set_evt};
  assign head_is_wait  = {head_vec.hdr.is_wait_evt, head_ppu.hdr.is_wait_evt, head_mxu.hdr.is_wait_evt, head_st.hdr.is_wait_evt, head_ld.hdr.is_wait_evt};
  assign head_consume  = {head_vec.hdr.evt_consume, head_ppu.hdr.evt_consume, head_mxu.hdr.evt_consume, head_st.hdr.evt_consume, head_ld.hdr.evt_consume};
  assign head_evt_mask[0] = head_ld.hdr.evt_mask;
  assign head_evt_mask[1] = head_st.hdr.evt_mask;
  assign head_evt_mask[2] = head_mxu.hdr.evt_mask;
  assign head_evt_mask[3] = head_ppu.hdr.evt_mask;
  assign head_evt_mask[4] = head_vec.hdr.evt_mask;

  // Pipe Execution Command Outputs (gated off when head is SET/WAIT control entry)
  assign cmd_tma_ld_valid_o = !fifo_empty[0] && !head_is_set[0] && !head_is_wait[0] && !stop_fetch_i;
  assign cmd_tma_ld_o       = head_ld;
  assign cmd_tma_st_valid_o = !fifo_empty[1] && !head_is_set[1] && !head_is_wait[1] && !stop_fetch_i;
  assign cmd_tma_st_o       = head_st;
  assign cmd_mxu_valid_o    = !fifo_empty[2] && !head_is_set[2] && !head_is_wait[2] && !stop_fetch_i;
  assign cmd_mxu_o          = head_mxu;
  assign cmd_ppu_valid_o    = !fifo_empty[3] && !head_is_set[3] && !head_is_wait[3] && !stop_fetch_i;
  assign cmd_ppu_o          = head_ppu;
  assign cmd_vec_valid_o    = !fifo_empty[4] && !head_is_set[4] && !head_is_wait[4] && !stop_fetch_i;
  assign cmd_vec_o          = head_vec;

  // Current Instruction Lookup & Window Hit Check
  logic        pc_oob;
  logic        pc_in_win;
  logic [8:0]  win_idx;
  logic [63:0] cur_insn;

  assign pc_oob    = (pc_q >= total_insns_q);
  assign pc_in_win = (!pc_oob) && (pc_q >= win_base_q) && (({2'd0, pc_q} - {2'd0, win_base_q}) < {22'd0, win_cnt_q});
  assign win_idx   = pc_q[8:0] - win_base_q[8:0];
  assign cur_insn  = inst_mem_rdata_q;

  // Instruction Bitfield Extraction
  logic [3:0]  dec_class;
  logic [5:0]  dec_op;
  logic [5:0]  dec_flags;
  logic [15:0] dec_dst;
  logic [15:0] dec_src0;
  logic [15:0] dec_src1;
  logic [47:0] dec_imm48;

  assign dec_class = cur_insn[63:60];
  assign dec_op    = cur_insn[59:54];
  assign dec_flags = cur_insn[53:48];
  assign dec_dst   = cur_insn[47:32];
  assign dec_src0  = cur_insn[31:16];
  assign dec_src1  = cur_insn[15:0];
  assign dec_imm48 = cur_insn[47:0];

  // @AGU Effective Address Helpers
  logic [31:0] agu_eff [0:7];
  always_comb begin
    for (int s = 0; s < 8; s = s + 1) begin
      if (agu_mode_q[s]) begin
        agu_eff[s] = {16'd0, agu_base_acc_q[s][15:0] ^ (agu_pp_phase_q[s] ? agu_pp_xor_q[s] : 16'd0)};
      end else begin
        agu_eff[s] = agu_base_acc_q[s];
      end
    end
  end

  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic [15:0] resolve_l1_addr(
      input logic [15:0] raw,
      input logic [31:0] eff0, input logic [31:0] eff1, input logic [31:0] eff2, input logic [31:0] eff3,
      input logic [31:0] eff4, input logic [31:0] eff5, input logic [31:0] eff6, input logic [31:0] eff7
  );
    if (raw[15:3] == 13'h1DE0) begin
      case (raw[2:0])
        3'd0: resolve_l1_addr = eff0[15:0];
        3'd1: resolve_l1_addr = eff1[15:0];
        3'd2: resolve_l1_addr = eff2[15:0];
        3'd3: resolve_l1_addr = eff3[15:0];
        3'd4: resolve_l1_addr = eff4[15:0];
        3'd5: resolve_l1_addr = eff5[15:0];
        3'd6: resolve_l1_addr = eff6[15:0];
        3'd7: resolve_l1_addr = eff7[15:0];
      endcase
    end else begin
      resolve_l1_addr = raw;
    end
  endfunction

  function automatic logic [31:0] resolve_ext_agu(
      input logic [2:0]  slot,
      input logic [31:0] eff0, input logic [31:0] eff1, input logic [31:0] eff2, input logic [31:0] eff3,
      input logic [31:0] eff4, input logic [31:0] eff5, input logic [31:0] eff6, input logic [31:0] eff7
  );
    case (slot)
      3'd0: resolve_ext_agu = eff0;
      3'd1: resolve_ext_agu = eff1;
      3'd2: resolve_ext_agu = eff2;
      3'd3: resolve_ext_agu = eff3;
      3'd4: resolve_ext_agu = eff4;
      3'd5: resolve_ext_agu = eff5;
      3'd6: resolve_ext_agu = eff6;
      3'd7: resolve_ext_agu = eff7;
    endcase
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  // Phase 2A-2 Dtype Classification Helpers (flat combinational checks to preserve FE ltp <= 120)
  function automatic logic is_i8_u8_dtype(input logic [3:0] dt);
    is_i8_u8_dtype = (dt == NPU_DTYPE_INT8) || (dt == NPU_DTYPE_UINT8);
  endfunction

  function automatic logic is_vec_basic_dtype(input logic [3:0] dt);
    is_vec_basic_dtype = (dt == NPU_DTYPE_INT8) || (dt == NPU_DTYPE_UINT8) || (dt == NPU_DTYPE_INT32);
  endfunction

  function automatic logic is_vec_fma_dtype(input logic [3:0] dt);
    is_vec_fma_dtype = (dt == NPU_DTYPE_INT8)  || (dt == NPU_DTYPE_UINT8) ||
                       (dt == NPU_DTYPE_INT16) || (dt == NPU_DTYPE_INT32);
  endfunction

  function automatic logic is_valid_isa_dtype(input logic [3:0] dt);
    is_valid_isa_dtype = (dt != 4'h7) && (dt <= NPU_DTYPE_FP8_E5M2);
  endfunction

  function automatic logic is_vec_cast_dtype(input logic [3:0] dt);
    is_vec_cast_dtype = is_vec_fma_dtype(dt) || (dt == NPU_DTYPE_FP16);
  endfunction

  // Resolved operands for current instruction
  logic [15:0] res_dst_l1, res_src0_l1, res_src1_l1;
  assign res_dst_l1  = resolve_l1_addr(dec_dst,  agu_eff[0], agu_eff[1], agu_eff[2], agu_eff[3],
                                                 agu_eff[4], agu_eff[5], agu_eff[6], agu_eff[7]);
  assign res_src0_l1 = resolve_l1_addr(dec_src0, agu_eff[0], agu_eff[1], agu_eff[2], agu_eff[3],
                                                 agu_eff[4], agu_eff[5], agu_eff[6], agu_eff[7]);
  assign res_src1_l1 = resolve_l1_addr(dec_src1, agu_eff[0], agu_eff[1], agu_eff[2], agu_eff[3],
                                                 agu_eff[4], agu_eff[5], agu_eff[6], agu_eff[7]);

  // Share scalar_rf rd0 between LOOP_BEGIN (dec_dst) and TMA_RESIZE (dec_src1) — zero extra read port
  logic is_tma_resize_op;
  assign is_tma_resize_op = (dec_class == NPU_CLASS_TMA_LD) && (dec_op == NPU_OP_TMA_RESIZE);
  assign sreg_fe_rd_idx   = is_tma_resize_op ? dec_src1[7:0] : dec_dst[7:0];

  // Combinational Decode, Legality Checking (#23 P0-4 & Phase 2A-2), Issue Stall & Push Generation
  logic            dec_illegal;
  logic            dec_loop_err;
  logic            issue_stall;
  logic            issue_fire;
  logic            issue_wait_consume;
  logic [15:0]     issue_wait_mask;

  logic [4:0]      fifo_push;
  npu_tma_ld_cmd_t push_ld_cmd;
  npu_tma_st_cmd_t push_st_cmd;
  npu_mxu_cmd_t    push_mxu_cmd;
  npu_ppu_cmd_t    push_ppu_cmd;
  npu_vec_cmd_t    push_vec_cmd;

  logic [3:0]      mxu_eff_wgt_dtype;
  logic [1:0]      ppu_qid, ppu_pid;
  logic [47:0]     ppu_quant_sel, ppu_postop_sel;
  logic            ppu_scale_is_fp16;
  logic [7:0]      ppu_shift_amt;
  logic            ppu_res_add_en;
  logic [3:0]      ppu_res_dtype;
  logic            ppu_illegal_comb;

  // Single shared 48-bit EXT_BASE + off32 adder with pre-mux (2.1a LLD §8.1 Guardrail #1)
  logic [2:0]      tma_ext_agu_slot;
  logic [31:0]     tma_ext_agu_val;
  logic [31:0]     tma_2d_off32;
  logic [31:0]     tma_ext_off32;
  logic [47:0]     tma_ext_addr_sum;

  // Fast prefix-based scalar address legality checks (avoids 16-bit magnitude comparators)
  logic            vec_dst_bad;
  logic            vec_src0_bad;
  logic            vec_src1_oob;
  logic            vec_src1_not_sreg;
  logic            vec_common_addr_bad;

  always_comb begin
    dec_illegal        = 1'b0;
    dec_loop_err       = 1'b0;
    issue_stall        = 1'b0;
    issue_wait_consume = 1'b0;
    issue_wait_mask    = 16'd0;
    fifo_push          = 5'd0;
    push_ld_cmd        = '0;
    push_st_cmd        = '0;
    push_mxu_cmd       = '0;
    push_ppu_cmd       = '0;
    push_vec_cmd       = '0;

    sreg_movi_wr_en    = 1'b0;
    sreg_movi_wr_idx   = dec_dst[7:0];
    sreg_movi_wr_data  = {dec_flags[0] ? 16'd0 : dec_src0, dec_src1};

    mxu_eff_wgt_dtype  = dec_flags[5] ? dec_flags[3:0] : csr_mxu_shape_q[45:42];
    ppu_qid            = csr_ppu_attr_q[1:0];
    ppu_pid            = csr_ppu_attr_q[3:2];
    ppu_quant_sel      = csr_quant_q[ppu_qid];
    ppu_postop_sel     = csr_postop_q[ppu_pid];
    ppu_scale_is_fp16  = ppu_quant_sel[42];
    ppu_shift_amt      = ppu_quant_sel[39:32];
    ppu_res_add_en     = ppu_postop_sel[37];
    ppu_res_dtype      = csr_ppu_attr_q[15:12];

    // Bidirectional PPU_STORE legality check (Phase 2A-2: INT8/UINT8/FP16; rejects Q15 4'h4)
    if (ppu_scale_is_fp16) begin
      ppu_illegal_comb = (dec_flags[3:0] != NPU_DTYPE_FP16) ||
                         (ppu_shift_amt != 8'd0) ||
                         (ppu_res_add_en && (ppu_res_dtype != NPU_DTYPE_FP16));
    end else begin
      ppu_illegal_comb = !is_i8_u8_dtype(dec_flags[3:0]) ||
                         (ppu_res_add_en && !is_i8_u8_dtype(ppu_res_dtype));
    end

    // Single shared 48-bit EXT_BASE + off32 adder for TMA_LOAD_2D / TMA_LOAD_IM2COL / TMA_STORE_2D
    tma_ext_agu_slot   = (dec_class == NPU_CLASS_TMA_LD) ? dec_src0[2:0] : dec_dst[2:0];
    tma_ext_agu_val    = resolve_ext_agu(tma_ext_agu_slot,
                                         agu_eff[0], agu_eff[1], agu_eff[2], agu_eff[3],
                                         agu_eff[4], agu_eff[5], agu_eff[6], agu_eff[7]);
    tma_2d_off32       = dec_flags[3] ? tma_ext_agu_val
                                      : ((dec_class == NPU_CLASS_TMA_LD) ? {dec_src0, dec_src1}
                                                                         : {dec_dst,  dec_src0});
    tma_ext_off32      = ((dec_class == NPU_CLASS_TMA_LD) && (dec_op == NPU_OP_TMA_LOAD_IM2COL))
                         ? csr_tma_ld_stride_q[47:16] : tma_2d_off32;
    tma_ext_addr_sum   = ext_base[dec_flags[2:0]] + {16'd0, tma_ext_off32};

    // Scalar register range checks: S0..S255 = 0xF000..0xF0FF, RO S0..S3 = 0xF000..0xF003
    vec_dst_bad         = ((res_dst_l1[15:12] == 4'hF) && (res_dst_l1[11:8] != 4'h0)) ||
                          ((res_dst_l1[15:8]  == 8'hF0) && (res_dst_l1[7:2] == 6'd0));
    vec_src0_bad        = (res_src0_l1[15:12] == 4'hF) && (res_src0_l1[11:8] != 4'h0);
    vec_src1_oob        = (res_src1_l1[15:12] == 4'hF) && (res_src1_l1[11:8] != 4'h0);
    vec_src1_not_sreg   = (res_src1_l1[15:8]  != 8'hF0);
    vec_common_addr_bad = vec_dst_bad || vec_src0_bad;

    if ((fe_state_q == FE_RUN) && pc_in_win && insn_valid_q && !stop_fetch_i) begin
      case (dec_class)
        NPU_CLASS_SYS: begin
          case (dec_op)
            NPU_OP_NOP: begin
              if (cur_insn[53:0] != 54'd0) dec_illegal = 1'b1;
            end

            NPU_OP_SET_EVENT: begin
              if (dec_flags[5:3] != 3'd0 || dec_src0 != 16'd0 || dec_src1 != 16'd0 ||
                  dec_flags[2:0] > 3'd4) begin
                dec_illegal = 1'b1;
              end else if (fifo_full[dec_flags[2:0]]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[dec_flags[2:0]] = 1'b1;
                push_ld_cmd.hdr  = {1'b1, 1'b0, 1'b0, dec_dst};
                push_st_cmd.hdr  = {1'b1, 1'b0, 1'b0, dec_dst};
                push_mxu_cmd.hdr = {1'b1, 1'b0, 1'b0, dec_dst};
                push_ppu_cmd.hdr = {1'b1, 1'b0, 1'b0, dec_dst};
                push_vec_cmd.hdr = {1'b1, 1'b0, 1'b0, dec_dst};
              end
            end

            NPU_OP_WAIT_EVENT: begin
              if (dec_flags[5:4] != 2'd0 || dec_src0 != 16'd0 || dec_src1 != 16'd0 ||
                  (dec_flags[2:0] > 3'd4 && dec_flags[2:0] != NPU_PIPE_ISSUE)) begin
                dec_illegal = 1'b1;
              end else if (dec_flags[2:0] == NPU_PIPE_ISSUE) begin
                if ((evt_gt0 & dec_dst) != dec_dst) begin
                  issue_stall = 1'b1;
                end else begin
                  issue_wait_consume = dec_flags[3];
                  issue_wait_mask    = dec_dst;
                end
              end else if (fifo_full[dec_flags[2:0]]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[dec_flags[2:0]] = 1'b1;
                push_ld_cmd.hdr  = {1'b0, 1'b1, dec_flags[3], dec_dst};
                push_st_cmd.hdr  = {1'b0, 1'b1, dec_flags[3], dec_dst};
                push_mxu_cmd.hdr = {1'b0, 1'b1, dec_flags[3], dec_dst};
                push_ppu_cmd.hdr = {1'b0, 1'b1, dec_flags[3], dec_dst};
                push_vec_cmd.hdr = {1'b0, 1'b1, dec_flags[3], dec_dst};
              end
            end

            NPU_OP_HALT: begin
              if (dec_flags[5:1] != 5'd0 || dec_src0 != 16'd0 || dec_src1 != 16'd0) begin
                dec_illegal = 1'b1;
              end
            end

            default: dec_illegal = 1'b1;
          endcase
        end

        NPU_CLASS_LOOP: begin
          case (dec_op)
            NPU_OP_LOOP_BEGIN: begin
              if (dec_flags[5:3] != 3'd0 || dec_src1 != 16'd0) begin
                dec_illegal = 1'b1;
              end else if (dec_flags[2] && (dec_dst[15:8] != 8'hF0)) begin
                dec_illegal = 1'b1; // #23 P0-4
              end else if (loop_active_q[dec_flags[1:0]]) begin
                dec_loop_err = 1'b1;
              end
            end

            NPU_OP_LOOP_END: begin
              if (dec_flags[5:2] != 4'd0 || dec_dst[15:8] != 8'd0 || dec_src0 != 16'd0 || dec_src1 != 16'd0) begin
                dec_illegal = 1'b1;
              end else if (!loop_active_q[dec_flags[1:0]]) begin
                dec_loop_err = 1'b1;
              end
            end

            NPU_OP_AGU_INIT: begin
              if (dec_flags[5] != 1'b0 || dec_src1[15:6] != 10'd0) begin
                dec_illegal = 1'b1;
              end
            end

            NPU_OP_AGU_STEP: begin
              if (dec_flags[5] != 1'b0 || dec_src1 != 16'd0) begin
                dec_illegal = 1'b1;
              end
            end

            default: dec_illegal = 1'b1;
          endcase
        end

        NPU_CLASS_CFG: begin
          case (dec_op)
            NPU_OP_CFG_SETI: begin
              // Phase 2A-2: check unsupported CSR feature bits at CFG_SETI decode time
              // CSR_QUANT allows scale_is_fp16[42]==1 (validated at PPU_STORE issue)
              // CSR_TMA_LD_AUX0..2 (0x1B..0x1D) allow full 48-bit writes (validated per-opcode)
              case (dec_flags)
                CSR_QUANT_0, CSR_QUANT_1, CSR_QUANT_2, CSR_QUANT_3: begin
                  if (dec_imm48[47:43] != 5'd0 ||
                      dec_imm48[41:40] >= 2'd2 || dec_imm48[39:32] > 8'd47) begin
                    dec_illegal = 1'b1;
                  end
                end
                CSR_POSTOP_0, CSR_POSTOP_1, CSR_POSTOP_2, CSR_POSTOP_3: begin
                  if (dec_imm48[47:38] != 10'd0 || dec_imm48[36:35] >= 2'd2 ||
                      dec_imm48[34:32] >= 3'd4) begin
                    dec_illegal = 1'b1;
                  end
                end
                CSR_EXT_AXI_ATTR: begin
                  if (dec_imm48[47:24] != 24'd0) dec_illegal = 1'b1;
                end
                CSR_WGT_DEQUANT: begin
                  if (dec_imm48[47:41] != 7'd0) dec_illegal = 1'b1;
                end
                CSR_TMA_LD_STRIDE, CSR_TMA_LD_SHAPE,
                CSR_TMA_LD_AUX0, CSR_TMA_LD_AUX1, CSR_TMA_LD_AUX2,
                CSR_TMA_ST_STRIDE, CSR_TMA_ST_SHAPE,
                CSR_VEC_SHAPE: begin
                  // All 48 bits valid
                end
                CSR_TMA_LD_ATTR: begin
                  if (dec_imm48[47:5] != 43'd0 || dec_imm48[4] != 1'b0) dec_illegal = 1'b1;
                end
                CSR_TMA_ST_ATTR: begin
                  if (dec_imm48[47:4] != 44'd0) dec_illegal = 1'b1;
                end
                CSR_MXU_SHAPE: begin
                  if (dec_imm48[47] != 1'b0 || dec_imm48[46] != 1'b0) dec_illegal = 1'b1;
                end
                CSR_PPU_ATTR: begin
                  if (dec_imm48[11:4] != 8'd0) dec_illegal = 1'b1;
                end
                default: dec_illegal = 1'b1; // Includes G0(0x00..07) RO & undefined/Iter-2B/Gen-2 CSRs
              endcase
            end

            NPU_OP_MOVI: begin
              if (dec_flags[5:1] != 5'd0 ||
                  dec_dst[15:8] != 8'hF0 || dec_dst[7:2] == 6'd0 ||
                  (dec_flags[0] && dec_src0 != 16'd0)) begin
                dec_illegal = 1'b1;
              end else if (!fifo_empty[NPU_PIPE_VEC] || !pipe_idle_i[NPU_PIPE_VEC] || pipe_just_launched_q[NPU_PIPE_VEC]) begin
                // Drain in-flight Pipe 4 VEC scalar reads before overwriting S4..S255 (prevents MOVI->VEC WAR hazard)
                issue_stall = 1'b1;
              end else begin
                sreg_movi_wr_en = 1'b1;
              end
            end

            default: dec_illegal = 1'b1;
          endcase
        end

        NPU_CLASS_TMA_LD: begin
          case (dec_op)
            NPU_OP_TMA_LOAD_2D: begin
              if (dec_flags[4] != 1'b0 || // bcast_en==1 traps in Gen-1 (#23 P0-4)
                  (dec_flags[3] && (dec_src1 != 16'd0 || dec_src0[15:3] != 13'h1DE0))) begin
                dec_illegal = 1'b1;
              end else if (fifo_full[NPU_PIPE_TMA_LD]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[NPU_PIPE_TMA_LD]  = 1'b1;
                push_ld_cmd.hdr             = '0;
                push_ld_cmd.opcode          = NPU_OP_TMA_LOAD_2D;
                push_ld_cmd.ext_addr        = tma_ext_addr_sum;
                push_ld_cmd.l1_dst          = res_dst_l1;
                push_ld_cmd.ext_stride_b    = csr_tma_ld_stride_q[47:16];
                push_ld_cmd.l1_stride_lines = csr_tma_ld_stride_q[15:0];
                push_ld_cmd.rows            = csr_tma_ld_shape_q[47:32];
                push_ld_cmd.row_bytes       = csr_tma_ld_shape_q[31:16];
                push_ld_cmd.pad_val         = csr_tma_ld_shape_q[15:0];
                push_ld_cmd.zero_pad        = dec_flags[5];
                push_ld_cmd.ld_dtype        = csr_tma_ld_attr_q[3:0];
              end
            end

            NPU_OP_TMA_LOAD_IM2COL: begin
              if (dec_flags[5] != 1'b0 ||
                  csr_tma_ld_aux0_q[47:46] != 2'b00 || // rsvd(0) & layout==0 (NHWC)
                  !is_i8_u8_dtype(csr_tma_ld_aux0_q[45:42]) ||
                  csr_tma_ld_aux1_q[47:40] != 8'd0) begin // rsvd(0)[47:41] & deconv_zero_ins[40]==0
                dec_illegal = 1'b1;
              end else if (fifo_full[NPU_PIPE_TMA_LD]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[NPU_PIPE_TMA_LD]    = 1'b1;
                push_ld_cmd.hdr               = '0;
                push_ld_cmd.opcode            = NPU_OP_TMA_LOAD_IM2COL;
                push_ld_cmd.ext_addr          = tma_ext_addr_sum;
                push_ld_cmd.l1_dst            = res_dst_l1;
                push_ld_cmd.l1_stride_lines   = csr_tma_ld_stride_q[15:0];
                push_ld_cmd.pad_val           = csr_tma_ld_shape_q[15:0];
                push_ld_cmd.zero_pad          = dec_flags[3];
                push_ld_cmd.ld_dtype          = csr_tma_ld_aux0_q[45:42];
                push_ld_cmd.im2col_out_layout = dec_flags[4];
                push_ld_cmd.src0_val          = res_src0_l1;
                push_ld_cmd.src1_val          = res_src1_l1;
                push_ld_cmd.csr_aux0          = csr_tma_ld_aux0_q;
                push_ld_cmd.csr_aux1          = csr_tma_ld_aux1_q;
                push_ld_cmd.csr_aux2          = csr_tma_ld_aux2_q;
              end
            end

            NPU_OP_TMA_RESIZE: begin
              if (dec_src1[15:8] != 8'hF0 ||            // SRC1 must be S0..S255
                  csr_tma_ld_aux1_q[11:2] != 10'd0 ||   // CSR_RESIZE_CTRL rsvd(0)
                  csr_tma_ld_aux1_q[0] != 1'b0 ||       // layout==0 (NHWC)
                  (dec_flags[5] && csr_tma_ld_aux1_q[1]) || // align_corners==1 && coord_mode==1 forbidden
                  !is_valid_isa_dtype(dec_flags[3:0]) ||    // Reject undefined ISA dtype codes (4'h7, 4'hD..4'hF)
                  (dec_flags[4] && !is_i8_u8_dtype(dec_flags[3:0]))) begin // Bilinear: INT8/UINT8 only in Phase 2A-2
                dec_illegal = 1'b1;
              end else if (fifo_full[NPU_PIPE_TMA_LD]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[NPU_PIPE_TMA_LD]       = 1'b1;
                push_ld_cmd.hdr                  = '0;
                push_ld_cmd.opcode               = NPU_OP_TMA_RESIZE;
                push_ld_cmd.l1_dst               = res_dst_l1;
                push_ld_cmd.ld_dtype             = dec_flags[3:0];
                push_ld_cmd.resize_mode          = dec_flags[4];
                push_ld_cmd.resize_align_corners = dec_flags[5];
                push_ld_cmd.src0_val             = res_src0_l1;
                push_ld_cmd.resize_scale_hw      = sreg_fe_rd_data;
                push_ld_cmd.csr_aux0             = csr_tma_ld_aux0_q;
                push_ld_cmd.csr_aux1             = csr_tma_ld_aux1_q;
              end
            end

            default: dec_illegal = 1'b1;
          endcase
        end

        NPU_CLASS_TMA_ST: begin
          case (dec_op)
            NPU_OP_TMA_STORE_2D: begin
              if (dec_flags[5] != 1'b0 ||
                  (dec_flags[3] && (dec_src0 != 16'd0 || dec_dst[15:3] != 13'h1DE0))) begin
                dec_illegal = 1'b1;
              end else if (fifo_full[NPU_PIPE_TMA_ST]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[NPU_PIPE_TMA_ST]    = 1'b1;
                push_st_cmd.hdr               = '0;
                push_st_cmd.opcode            = NPU_OP_TMA_STORE_2D;
                push_st_cmd.mode_2d           = 1'b0;
                push_st_cmd.ext_addr          = tma_ext_addr_sum;
                push_st_cmd.l1_src            = res_src1_l1;
                push_st_cmd.l1_dst            = 16'd0;
                push_st_cmd.ext_stride_b      = csr_tma_st_stride_q[47:16];
                push_st_cmd.l1_stride_lines   = csr_tma_st_stride_q[15:0];
                push_st_cmd.src_stride_or_cnt = 16'd0;
                push_st_cmd.rows              = csr_tma_st_shape_q[47:32];
                push_st_cmd.row_bytes         = csr_tma_st_shape_q[31:16];
              end
            end

            NPU_OP_TMA_COPY_L1: begin
              if (dec_flags[5:1] != 5'd0) begin
                dec_illegal = 1'b1;
              end else if (fifo_full[NPU_PIPE_TMA_ST]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[NPU_PIPE_TMA_ST]    = 1'b1;
                push_st_cmd.hdr               = '0;
                push_st_cmd.opcode            = NPU_OP_TMA_COPY_L1;
                push_st_cmd.mode_2d           = dec_flags[0];
                push_st_cmd.ext_addr          = 48'd0;
                push_st_cmd.l1_dst            = res_dst_l1;
                push_st_cmd.l1_src            = res_src0_l1;
                push_st_cmd.l1_stride_lines   = csr_tma_st_stride_q[15:0];
                push_st_cmd.src_stride_or_cnt = dec_src1;
                push_st_cmd.rows              = csr_tma_st_shape_q[47:32];
                push_st_cmd.row_bytes         = csr_tma_st_shape_q[31:16];
              end
            end

            default: dec_illegal = 1'b1;
          endcase
        end

        NPU_CLASS_MXU: begin
          if (dec_op != NPU_OP_MXU_GEMM ||
              dec_flags[3:0] != NPU_DTYPE_INT8 ||
              mxu_eff_wgt_dtype != NPU_DTYPE_INT8) begin
            dec_illegal = 1'b1;
          end else if (fifo_full[NPU_PIPE_MXU]) begin
            issue_stall = 1'b1;
          end else begin
            fifo_push[NPU_PIPE_MXU] = 1'b1;
            push_mxu_cmd.hdr        = '0;
            push_mxu_cmd.acc_dst    = res_dst_l1;
            push_mxu_cmd.l1_a       = res_src0_l1;
            push_mxu_cmd.l1_b       = res_src1_l1;
            push_mxu_cmd.acc_en     = dec_flags[4];
            push_mxu_cmd.act_dtype  = dec_flags[3:0];
            push_mxu_cmd.wgt_dtype  = mxu_eff_wgt_dtype;
            push_mxu_cmd.m_tiles    = csr_mxu_shape_q[41:28];
            push_mxu_cmd.n_tiles    = csr_mxu_shape_q[27:14];
            push_mxu_cmd.k_tiles    = csr_mxu_shape_q[13:0];
          end
        end

        NPU_CLASS_PPU: begin
          if (dec_op != NPU_OP_PPU_STORE ||
              dec_flags[5] != 1'b0 ||
              ppu_illegal_comb) begin
            dec_illegal = 1'b1;
          end else if (fifo_full[NPU_PIPE_PPU]) begin
            issue_stall = 1'b1;
          end else begin
            fifo_push[NPU_PIPE_PPU]   = 1'b1;
            push_ppu_cmd.hdr          = '0;
            push_ppu_cmd.l1_dst       = res_dst_l1;
            push_ppu_cmd.acc_src      = res_src0_l1;
            push_ppu_cmd.l1_bias      = res_src1_l1;
            push_ppu_cmd.bias_en      = dec_flags[4];
            push_ppu_cmd.out_dtype    = dec_flags[3:0];
            push_ppu_cmd.m_tiles      = csr_mxu_shape_q[41:28];
            push_ppu_cmd.n_tiles      = csr_mxu_shape_q[27:14];
            push_ppu_cmd.csr_ppu_attr = csr_ppu_attr_q;
            push_ppu_cmd.csr_quant    = ppu_quant_sel;
            push_ppu_cmd.csr_postop   = ppu_postop_sel;
          end
        end

        NPU_CLASS_VEC: begin
          case (dec_op)
            NPU_OP_VEC_ADD, NPU_OP_VEC_SUB, NPU_OP_VEC_MUL, NPU_OP_VEC_MAX: begin
              if ((dec_op == NPU_OP_VEC_MAX && dec_flags[5] != 1'b0) ||
                  !is_vec_basic_dtype(dec_flags[3:0]) ||
                  (dec_flags[4] && vec_src1_not_sreg) ||
                  vec_common_addr_bad || vec_src1_oob) begin
                dec_illegal = 1'b1;
              end else if (fifo_full[NPU_PIPE_VEC]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[NPU_PIPE_VEC]    = 1'b1;
                push_vec_cmd.hdr           = '0;
                push_vec_cmd.is_vec_ext    = 1'b0;
                push_vec_cmd.opcode        = dec_op;
                push_vec_cmd.dtype         = dec_flags[3:0];
                push_vec_cmd.round_mode    = 2'd0;
                push_vec_cmd.sat_en        = (dec_op == NPU_OP_VEC_MAX) ? 1'b0 : dec_flags[5];
                push_vec_cmd.src1_scalar   = dec_flags[4];
                push_vec_cmd.dst           = res_dst_l1;
                push_vec_cmd.src0          = res_src0_l1;
                push_vec_cmd.src1          = res_src1_l1;
                push_vec_cmd.csr_vec_shape = csr_vec_shape_q;
              end
            end

            NPU_OP_VEC_FMA: begin
              if (!is_vec_fma_dtype(dec_flags[3:0]) ||
                  (dec_flags[4] && vec_src1_not_sreg) ||
                  vec_common_addr_bad || vec_src1_oob) begin
                dec_illegal = 1'b1;
              end else if (fifo_full[NPU_PIPE_VEC]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[NPU_PIPE_VEC]    = 1'b1;
                push_vec_cmd.hdr           = '0;
                push_vec_cmd.is_vec_ext    = 1'b0;
                push_vec_cmd.opcode        = NPU_OP_VEC_FMA;
                push_vec_cmd.dtype         = dec_flags[3:0];
                push_vec_cmd.round_mode    = 2'd0;
                push_vec_cmd.sat_en        = dec_flags[5];
                push_vec_cmd.src1_scalar   = dec_flags[4];
                push_vec_cmd.dst           = res_dst_l1;
                push_vec_cmd.src0          = res_src0_l1;
                push_vec_cmd.src1          = res_src1_l1;
                push_vec_cmd.csr_vec_shape = csr_vec_shape_q;
              end
            end

            NPU_OP_VEC_CAST: begin
              if (dec_flags[5] != 1'b0 ||              // round_mode in {RNE(00), RTZ(01)}
                  !is_vec_cast_dtype(dec_flags[3:0]) || // dst_dtype in {INT8,UINT8,INT16,INT32,FP16}
                  dec_src1[15:5] != 11'd0 ||            // SRC1 rsvd(0)
                  !is_vec_cast_dtype(dec_src1[3:0]) ||  // src_dtype in {INT8,UINT8,INT16,INT32,FP16}
                  csr_vec_shape_q[47] != 1'b0 ||        // row_bcast_en==0 required
                  vec_common_addr_bad) begin
                dec_illegal = 1'b1;
              end else if (fifo_full[NPU_PIPE_VEC]) begin
                issue_stall = 1'b1;
              end else begin
                fifo_push[NPU_PIPE_VEC]    = 1'b1;
                push_vec_cmd.hdr           = '0;
                push_vec_cmd.is_vec_ext    = 1'b0;
                push_vec_cmd.opcode        = NPU_OP_VEC_CAST;
                push_vec_cmd.dtype         = dec_flags[3:0];
                push_vec_cmd.round_mode    = dec_flags[5:4];
                push_vec_cmd.sat_en        = dec_src1[4];
                push_vec_cmd.src1_scalar   = 1'b0;
                push_vec_cmd.dst           = res_dst_l1;
                push_vec_cmd.src0          = res_src0_l1;
                push_vec_cmd.src1          = {12'd0, dec_src1[3:0]};
                push_vec_cmd.csr_vec_shape = csr_vec_shape_q;
              end
            end

            default: dec_illegal = 1'b1;
          endcase
        end

        NPU_CLASS_VEC_EXT: begin
          if (dec_op != NPU_OP_VEC_SFU ||
              dec_flags[5:4] != 2'd0 ||              // FLAGS rsvd(0)
              !is_i8_u8_dtype(dec_flags[3:0]) ||     // INT8/UINT8 only in Phase 2A-2
              dec_src1[15:4] != 12'd0 ||             // SRC1 rsvd(0)
              dec_src1[3:0] < NPU_SFU_LUT_FUNC_BASE || // sfu_func_id 8..15 (Custom LUT Bank 0..7)
              csr_vec_shape_q[47] != 1'b0 ||         // row_bcast_en==0 required
              vec_common_addr_bad) begin
            dec_illegal = 1'b1;
          end else if (fifo_full[NPU_PIPE_VEC]) begin
            issue_stall = 1'b1;
          end else begin
            fifo_push[NPU_PIPE_VEC]    = 1'b1;
            push_vec_cmd.hdr           = '0;
            push_vec_cmd.is_vec_ext    = 1'b1;       // Isolates VEC_SFU(1,6'h08) from VEC_SEL(0,6'h08)
            push_vec_cmd.opcode        = NPU_OP_VEC_SFU;
            push_vec_cmd.dtype         = dec_flags[3:0];
            push_vec_cmd.round_mode    = 2'd0;
            push_vec_cmd.sat_en        = 1'b0;
            push_vec_cmd.src1_scalar   = 1'b0;
            push_vec_cmd.dst           = res_dst_l1;
            push_vec_cmd.src0          = res_src0_l1;
            push_vec_cmd.src1          = {12'd0, dec_src1[3:0]};
            push_vec_cmd.csr_vec_shape = csr_vec_shape_q;
          end
        end

        default: dec_illegal = 1'b1;
      endcase
    end
  end

  assign issue_fire = (fe_state_q == FE_RUN) && pc_in_win && insn_valid_q && !stop_fetch_i &&
                      !dec_illegal && !dec_loop_err && !issue_stall;

  // Per-Pipe FIFO Pop & Event Scoreboard Combinational Arbitration
  logic [4:0]  fifo_pop;
  logic [4:0]  pipe_exec_pop;
  logic [4:0]  pipe_wait_pop;
  logic [4:0]  pipe_set_pop;
  logic        evt_ovf_comb;
  logic [3:0]  evt_next [0:15];

  assign pipe_exec_pop[0] = cmd_tma_ld_valid_o && cmd_tma_ld_ready_i;
  assign pipe_exec_pop[1] = cmd_tma_st_valid_o && cmd_tma_st_ready_i;
  assign pipe_exec_pop[2] = cmd_mxu_valid_o    && cmd_mxu_ready_i;
  assign pipe_exec_pop[3] = cmd_ppu_valid_o    && cmd_ppu_ready_i;
  assign pipe_exec_pop[4] = cmd_vec_valid_o    && cmd_vec_ready_i;

  logic [4:0]  evt_add_cnt [0:15];
  logic [4:0]  evt_sub_cnt [0:15];
  logic        ok_wait_tmp;
  logic        ovf_p_tmp;
  logic [3:0]  evt_sum_tmp;

  always_comb begin
    pipe_wait_pop = 5'd0;
    pipe_set_pop  = 5'd0;
    evt_ovf_comb  = 1'b0;
    ok_wait_tmp   = 1'b0;
    ovf_p_tmp     = 1'b0;
    evt_sum_tmp   = 4'd0;

    for (int i = 0; i < 16; i = i + 1) begin
      evt_add_cnt[i] = 5'd0;
      evt_sub_cnt[i] = 5'd0;
    end

    // Issue-level WAIT_EVENT(PIPE_ISSUE) consume
    if (issue_fire && issue_wait_consume) begin
      for (int i = 0; i < 16; i = i + 1) begin
        if (issue_wait_mask[i]) evt_sub_cnt[i] = evt_sub_cnt[i] + 5'd1;
      end
    end

    // Per-pipe WAIT_EVENT & SET_EVENT at FIFO heads
    for (int p = 0; p < 5; p = p + 1) begin
      if (!fifo_empty[p] && !stop_fetch_i) begin
        if (head_is_wait[p]) begin
          ok_wait_tmp = 1'b1;
          for (int i = 0; i < 16; i = i + 1) begin
            if (head_evt_mask[p][i] && ({1'b0, evt_cnt_q[i]} <= evt_sub_cnt[i])) begin
              ok_wait_tmp = 1'b0;
            end
          end
          if (ok_wait_tmp) begin
            pipe_wait_pop[p] = 1'b1;
            if (head_consume[p]) begin
              for (int i = 0; i < 16; i = i + 1) begin
                if (head_evt_mask[p][i]) evt_sub_cnt[i] = evt_sub_cnt[i] + 5'd1;
              end
            end
          end
        end else if (head_is_set[p]) begin
          if (pipe_idle_i[p] && !pipe_just_launched_q[p]) begin
            ovf_p_tmp = 1'b0;
            for (int i = 0; i < 16; i = i + 1) begin
              if (head_evt_mask[p][i] &&
                  (({1'b0, evt_cnt_q[i]} + evt_add_cnt[i] + 5'd1 - evt_sub_cnt[i]) > 5'd15)) begin
                ovf_p_tmp = 1'b1;
              end
            end
            if (ovf_p_tmp) begin
              evt_ovf_comb = 1'b1;
            end else begin
              pipe_set_pop[p] = 1'b1;
              for (int i = 0; i < 16; i = i + 1) begin
                if (head_evt_mask[p][i]) evt_add_cnt[i] = evt_add_cnt[i] + 5'd1;
              end
            end
          end
        end
      end
    end

    for (int i = 0; i < 16; i = i + 1) begin
      evt_sum_tmp = evt_cnt_q[i] + evt_add_cnt[i][3:0] - evt_sub_cnt[i][3:0];
      evt_next[i] = evt_sum_tmp;
    end

    fifo_pop = pipe_exec_pop | pipe_wait_pop | pipe_set_pop;
  end

  // Instruction Fetch Request Sizing
  logic [29:0] rem_insns_from_pc;
  logic [9:0]  refill_insns;
  assign rem_insns_from_pc = (total_insns_q > pc_q) ? (total_insns_q - pc_q) : 30'd0;
  assign refill_insns      = (rem_insns_from_pc > 30'd512) ? 10'd512 : rem_insns_from_pc[9:0];

  assign ifetch_req_valid_o = (fe_state_q == FE_FETCH_REQ) && !stop_fetch_i;
  assign ifetch_req_addr_o  = cmd_base_q + {15'd0, pc_q, 3'b000};
  assign ifetch_req_bytes_o = {3'd0, refill_insns, 3'b000};
  assign ifetch_rsp_ready_o = (fe_state_q == FE_FETCH_WAIT);

  assign start_ready_o      = (fe_state_q == FE_IDLE) || (fe_state_q == FE_FAULT);
  assign halt_valid_o       = (fe_state_q == FE_HALT_DRAIN) && (&fifo_empty) && (&pipe_idle_i) && !(|pipe_just_launched_q);
  assign halt_notify_o      = halt_notify_q;
  assign comp_code_o        = comp_code_q;
  assign fault_valid_o      = fault_valid_q;
  assign fault_irq_mask_o   = fault_mask_q;
  assign cur_pc_o           = pc_q;
  assign issue_active_o     = issue_fire || (fe_state_q == FE_FETCH_REQ) || (fe_state_q == FE_FETCH_WAIT) ||
                              ((fe_state_q == FE_RUN) && !insn_valid_q);

  // Main Sequential State Machine Helpers & Single-Port Synchronous BRAM (inst_mem)
  logic        do_reset_core;
  logic [31:0] loop_begin_cnt;
  assign do_reset_core  = soft_rst_i || start_valid_i;
  assign loop_begin_cnt = dec_flags[2] ? sreg_fe_rd_data : {16'd0, dec_dst};

  logic [29:0] pc_next;
  logic        pc_next_in_win;
  logic        is_halt_insn;
  always_comb begin
    pc_next      = pc_q + 30'd1;
    is_halt_insn = (dec_class == NPU_CLASS_SYS) && (dec_op == NPU_OP_HALT);
    if (dec_class == NPU_CLASS_LOOP) begin
      if ((dec_op == NPU_OP_LOOP_BEGIN) && (loop_begin_cnt == 32'd0)) begin
        pc_next = pc_q + 30'd1 + {14'd0, dec_src0};
      end else if ((dec_op == NPU_OP_LOOP_END) && (loop_cnt_q[dec_flags[1:0]] > 32'd1)) begin
        pc_next = loop_start_pc_q[dec_flags[1:0]];
      end
    end
    pc_next_in_win = (pc_next < total_insns_q) && (pc_next >= win_base_q) &&
                     (({2'd0, pc_next} - {2'd0, win_base_q}) < {22'd0, win_cnt_q});
  end

  assign inst_mem_we = !do_reset_core && !evt_ovf_comb &&
                       (fe_state_q == FE_FETCH_WAIT) &&
                       ifetch_rsp_valid_i && ifetch_rsp_ready_o && !ifetch_rsp_err_i;

  always_comb begin
    inst_mem_re    = 1'b0;
    inst_mem_raddr = win_idx;
    if (!do_reset_core && !evt_ovf_comb && (fe_state_q == FE_RUN) && !stop_fetch_i) begin
      if (pc_in_win && !insn_valid_q) begin
        inst_mem_re    = 1'b1;
        inst_mem_raddr = win_idx;
      end else if (issue_fire && !is_halt_insn && pc_next_in_win) begin
        inst_mem_re    = 1'b1;
        inst_mem_raddr = pc_next[8:0] - win_base_q[8:0];
      end
    end
  end

  assign inst_mem_en   = inst_mem_we || inst_mem_re;
  assign inst_mem_addr = inst_mem_we ? win_cnt_q[8:0] : inst_mem_raddr;

  // Reset-free single-port synchronous BRAM (synthesizes cleanly to $mem_v2 / BRAM36)
  always_ff @(posedge clk_core) begin
    if (inst_mem_en) begin
      if (inst_mem_we) begin
        inst_mem[inst_mem_addr] <= ifetch_rsp_data_i;
      end else begin
        inst_mem_rdata_q <= inst_mem[inst_mem_addr];
      end
    end
  end

  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      fe_state_q           <= FE_IDLE;
      cmd_base_q           <= 48'd0;
      total_insns_q        <= 30'd0;
      pc_q                 <= 30'd0;
      win_base_q           <= 30'd0;
      win_cnt_q            <= 10'd0;
      fetch_target_q       <= 10'd0;
      insn_valid_q         <= 1'b0;
      halt_notify_q        <= 1'b0;
      comp_code_q          <= 16'd0;
      fault_valid_q        <= 1'b0;
      fault_mask_q         <= 7'd0;
      pipe_just_launched_q <= 5'd0;

      for (int l = 0; l < 4; l = l + 1) begin
        loop_active_q[l]   <= 1'b0;
        loop_start_pc_q[l] <= 30'd0;
        loop_cnt_q[l]      <= 32'd0;
      end
      for (int s = 0; s < 8; s = s + 1) begin
        agu_mode_q[s]        <= 1'b0;
        agu_rst_on_exit_q[s] <= 1'b0;
        agu_rst_lvl_q[s]     <= 2'd0;
        agu_pp_lvl_mask_q[s] <= 4'd0;
        agu_base_acc_q[s]    <= 32'd0;
        agu_saved_base_q[s]  <= 32'd0;
        agu_pp_xor_q[s]      <= 16'd0;
        agu_pp_phase_q[s]    <= 1'b0;
        for (int l = 0; l < 4; l = l + 1) begin
          agu_step_q[s][l] <= 32'd0;
        end
      end
      for (int i = 0; i < 4; i = i + 1) begin
        csr_quant_q[i]  <= 48'd0;
        csr_postop_q[i] <= NPU_CSR_POSTOP_RESET;
      end
      csr_ext_axi_attr_q  <= 48'd0;
      csr_wgt_dequant_q   <= 48'd0;
      csr_tma_ld_stride_q <= 48'd0;
      csr_tma_ld_shape_q  <= 48'd0;
      csr_tma_ld_attr_q   <= 48'd0;
      csr_tma_ld_aux0_q   <= 48'd0;
      csr_tma_ld_aux1_q   <= 48'd0;
      csr_tma_ld_aux2_q   <= 48'd0;
      csr_tma_st_stride_q <= 48'd0;
      csr_tma_st_shape_q  <= 48'd0;
      csr_tma_st_attr_q   <= 48'd0;
      csr_mxu_shape_q     <= 48'd0;
      csr_ppu_attr_q      <= 48'd0;
      csr_vec_shape_q     <= 48'd0;

      for (int i = 0; i < 16; i = i + 1) begin
        evt_cnt_q[i] <= 4'd0;
      end
      for (int p = 0; p < 5; p = p + 1) begin
        fifo_wptr_q[p] <= 3'd0;
        fifo_rptr_q[p] <= 3'd0;
        fifo_cnt_q[p]  <= 4'd0;
      end
    end else if (do_reset_core) begin
      fe_state_q           <= start_valid_i ? FE_FETCH_REQ : FE_IDLE;
      cmd_base_q           <= start_valid_i ? cmd_base_addr_i : 48'd0;
      total_insns_q        <= start_valid_i ? {1'b0, cmd_len_bytes_i[31:3]} : 30'd0;
      pc_q                 <= 30'd0;
      win_base_q           <= 30'd0;
      win_cnt_q            <= 10'd0;
      fetch_target_q       <= 10'd0;
      insn_valid_q         <= 1'b0;
      halt_notify_q        <= 1'b0;
      comp_code_q          <= 16'd0;
      fault_valid_q        <= 1'b0;
      fault_mask_q         <= 7'd0;
      pipe_just_launched_q <= 5'd0;

      for (int l = 0; l < 4; l = l + 1) begin
        loop_active_q[l]   <= 1'b0;
        loop_start_pc_q[l] <= 30'd0;
        loop_cnt_q[l]      <= 32'd0;
      end
      for (int s = 0; s < 8; s = s + 1) begin
        agu_mode_q[s]        <= 1'b0;
        agu_rst_on_exit_q[s] <= 1'b0;
        agu_rst_lvl_q[s]     <= 2'd0;
        agu_pp_lvl_mask_q[s] <= 4'd0;
        agu_base_acc_q[s]    <= 32'd0;
        agu_saved_base_q[s]  <= 32'd0;
        agu_pp_xor_q[s]      <= 16'd0;
        agu_pp_phase_q[s]    <= 1'b0;
        for (int l = 0; l < 4; l = l + 1) begin
          agu_step_q[s][l] <= 32'd0;
        end
      end
      // P0-5: Reset Shadow CSRs (G1..G6) on DOORBELL & soft-reset
      for (int i = 0; i < 4; i = i + 1) begin
        csr_quant_q[i]  <= 48'd0;
        csr_postop_q[i] <= NPU_CSR_POSTOP_RESET;
      end
      csr_ext_axi_attr_q  <= 48'd0;
      csr_wgt_dequant_q   <= 48'd0;
      csr_tma_ld_stride_q <= 48'd0;
      csr_tma_ld_shape_q  <= 48'd0;
      csr_tma_ld_attr_q   <= 48'd0;
      csr_tma_ld_aux0_q   <= 48'd0;
      csr_tma_ld_aux1_q   <= 48'd0;
      csr_tma_ld_aux2_q   <= 48'd0;
      csr_tma_st_stride_q <= 48'd0;
      csr_tma_st_shape_q  <= 48'd0;
      csr_tma_st_attr_q   <= 48'd0;
      csr_mxu_shape_q     <= 48'd0;
      csr_ppu_attr_q      <= 48'd0;
      csr_vec_shape_q     <= 48'd0;

      for (int i = 0; i < 16; i = i + 1) begin
        evt_cnt_q[i] <= 4'd0;
      end
      for (int p = 0; p < 5; p = p + 1) begin
        fifo_wptr_q[p] <= 3'd0;
        fifo_rptr_q[p] <= 3'd0;
        fifo_cnt_q[p]  <= 4'd0;
      end
    end else begin
      fault_valid_q        <= 1'b0;
      pipe_just_launched_q <= pipe_exec_pop;

      // Update Event Scoreboard
      for (int i = 0; i < 16; i = i + 1) begin
        evt_cnt_q[i] <= evt_next[i];
      end

      // Update 5-Pipe FIFOs (Push / Pop)
      if (fifo_push[0]) fifo_ld_mem[fifo_wptr_q[0]]  <= push_ld_cmd;
      if (fifo_push[1]) fifo_st_mem[fifo_wptr_q[1]]  <= push_st_cmd;
      if (fifo_push[2]) fifo_mxu_mem[fifo_wptr_q[2]] <= push_mxu_cmd;
      if (fifo_push[3]) fifo_ppu_mem[fifo_wptr_q[3]] <= push_ppu_cmd;
      if (fifo_push[4]) fifo_vec_mem[fifo_wptr_q[4]] <= push_vec_cmd;

      for (int p = 0; p < 5; p = p + 1) begin
        if (fifo_push[p]) fifo_wptr_q[p] <= fifo_wptr_q[p] + 3'd1;
        if (fifo_pop[p])  fifo_rptr_q[p] <= fifo_rptr_q[p] + 3'd1;
        fifo_cnt_q[p] <= fifo_cnt_q[p] + {3'd0, fifo_push[p]} - {3'd0, fifo_pop[p]};
      end

      if (evt_ovf_comb) begin
        insn_valid_q  <= 1'b0;
        fault_valid_q <= 1'b1;
        fault_mask_q  <= (7'd1 << IRQ_BIT_EVENT_OVF);
        fe_state_q    <= FE_FAULT;
      end else begin
        case (fe_state_q)
          FE_IDLE: begin end

          FE_FETCH_REQ: begin
            if (stop_fetch_i) begin
              insn_valid_q <= 1'b0;
              fe_state_q   <= FE_FAULT;
            end else if (ifetch_req_valid_o && ifetch_req_ready_i) begin
              win_base_q     <= pc_q;
              win_cnt_q      <= 10'd0;
              fetch_target_q <= refill_insns;
              insn_valid_q   <= 1'b0;
              fe_state_q     <= FE_FETCH_WAIT;
            end
          end

          FE_FETCH_WAIT: begin
            if (ifetch_rsp_valid_i && ifetch_rsp_ready_o) begin
              if (ifetch_rsp_err_i) begin
                insn_valid_q  <= 1'b0;
                fault_valid_q <= 1'b1;
                fault_mask_q  <= (7'd1 << IRQ_BIT_AXI_BUS_ERR);
                fe_state_q    <= FE_FAULT;
              end else begin
                win_cnt_q <= win_cnt_q + 10'd1;
                if ((win_cnt_q + 10'd1) >= fetch_target_q) begin
                  insn_valid_q <= 1'b0;
                  fe_state_q   <= FE_RUN;
                end
              end
            end
          end

          FE_RUN: begin
            if (stop_fetch_i) begin
              insn_valid_q <= 1'b0;
              fe_state_q   <= FE_FAULT;
            end else if (pc_oob) begin
              insn_valid_q  <= 1'b0;
              fault_valid_q <= 1'b1;
              fault_mask_q  <= (7'd1 << IRQ_BIT_ILLEGAL_INSN);
              fe_state_q    <= FE_FAULT;
            end else if (!pc_in_win) begin
              insn_valid_q <= 1'b0;
              fe_state_q   <= FE_FETCH_REQ;
            end else if (!insn_valid_q) begin
              // 1-cycle synchronous BRAM read latency for window-start instruction
              insn_valid_q <= 1'b1;
            end else if (dec_illegal) begin
              insn_valid_q  <= 1'b0;
              fault_valid_q <= 1'b1;
              fault_mask_q  <= (7'd1 << IRQ_BIT_ILLEGAL_INSN);
              fe_state_q    <= FE_FAULT;
            end else if (dec_loop_err) begin
              insn_valid_q  <= 1'b0;
              fault_valid_q <= 1'b1;
              fault_mask_q  <= (7'd1 << IRQ_BIT_LOOP_STACK_ERR);
              fe_state_q    <= FE_FAULT;
            end else if (!issue_stall) begin
              // Advance PC and track whether next instruction was prefetched from BRAM
              pc_q         <= pc_next;
              insn_valid_q <= (!is_halt_insn) && pc_next_in_win;

              // Control / CFG / LOOP / AGU state updates
              if (dec_class == NPU_CLASS_SYS && dec_op == NPU_OP_HALT) begin
                halt_notify_q <= dec_flags[0];
                comp_code_q   <= dec_dst;
                fe_state_q    <= FE_HALT_DRAIN;
              end else if (dec_class == NPU_CLASS_LOOP) begin
                case (dec_op)
                  NPU_OP_LOOP_BEGIN: begin
                    if (loop_begin_cnt != 32'd0) begin
                      loop_active_q[dec_flags[1:0]]   <= 1'b1;
                      loop_start_pc_q[dec_flags[1:0]] <= pc_q + 30'd1;
                      loop_cnt_q[dec_flags[1:0]]      <= loop_begin_cnt;
                      // Snapshot base_acc at LOOP_BEGIN entry for nested reset_on_exit
                      for (int s = 0; s < 8; s = s + 1) begin
                        if (agu_rst_on_exit_q[s] && (agu_rst_lvl_q[s] == dec_flags[1:0])) begin
                          agu_saved_base_q[s] <= agu_base_acc_q[s];
                        end
                      end
                    end
                  end

                  NPU_OP_LOOP_END: begin
                    if (loop_cnt_q[dec_flags[1:0]] > 32'd1) begin
                      loop_cnt_q[dec_flags[1:0]] <= loop_cnt_q[dec_flags[1:0]] - 32'd1;
                      for (int s = 0; s < 8; s = s + 1) begin
                        if (dec_dst[s]) begin
                          if (agu_mode_q[s]) begin
                            agu_base_acc_q[s] <= {16'd0, agu_base_acc_q[s][15:0] + agu_step_q[s][dec_flags[1:0]][15:0]};
                          end else begin
                            agu_base_acc_q[s] <= agu_base_acc_q[s] + agu_step_q[s][dec_flags[1:0]];
                          end
                          if (agu_pp_lvl_mask_q[s][dec_flags[1:0]]) begin
                            agu_pp_phase_q[s] <= ~agu_pp_phase_q[s];
                          end
                        end
                      end
                    end else begin
                      loop_active_q[dec_flags[1:0]] <= 1'b0;
                      for (int s = 0; s < 8; s = s + 1) begin
                        if (agu_rst_on_exit_q[s] && (agu_rst_lvl_q[s] == dec_flags[1:0])) begin
                          agu_base_acc_q[s] <= agu_saved_base_q[s];
                          agu_pp_phase_q[s] <= 1'b0;
                        end
                      end
                    end
                  end

                  NPU_OP_AGU_INIT: begin
                    agu_mode_q[dec_flags[2:0]]        <= dec_flags[3];
                    agu_rst_on_exit_q[dec_flags[2:0]] <= dec_flags[4];
                    agu_pp_lvl_mask_q[dec_flags[2:0]] <= dec_src1[3:0];
                    agu_rst_lvl_q[dec_flags[2:0]]     <= dec_src1[5:4];
                    agu_pp_phase_q[dec_flags[2:0]]    <= 1'b0;
                    if (dec_flags[3]) begin
                      agu_base_acc_q[dec_flags[2:0]] <= {16'd0, dec_src0};
                      agu_pp_xor_q[dec_flags[2:0]]   <= dec_dst;
                    end else begin
                      agu_base_acc_q[dec_flags[2:0]] <= {dec_dst, dec_src0};
                      agu_pp_xor_q[dec_flags[2:0]]   <= 16'd0;
                    end
                  end

                  NPU_OP_AGU_STEP: begin
                    agu_step_q[dec_flags[2:0]][dec_flags[4:3]] <= {dec_dst, dec_src0};
                  end

                  default: begin end
                endcase
              end else if (dec_class == NPU_CLASS_CFG && dec_op == NPU_OP_CFG_SETI) begin
                case (dec_flags)
                  CSR_QUANT_0:       csr_quant_q[0]      <= dec_imm48;
                  CSR_QUANT_1:       csr_quant_q[1]      <= dec_imm48;
                  CSR_QUANT_2:       csr_quant_q[2]      <= dec_imm48;
                  CSR_QUANT_3:       csr_quant_q[3]      <= dec_imm48;
                  CSR_POSTOP_0:      csr_postop_q[0]     <= dec_imm48;
                  CSR_POSTOP_1:      csr_postop_q[1]     <= dec_imm48;
                  CSR_POSTOP_2:      csr_postop_q[2]     <= dec_imm48;
                  CSR_POSTOP_3:      csr_postop_q[3]     <= dec_imm48;
                  CSR_EXT_AXI_ATTR:  csr_ext_axi_attr_q  <= dec_imm48;
                  CSR_WGT_DEQUANT:   csr_wgt_dequant_q   <= dec_imm48;
                  CSR_TMA_LD_STRIDE: csr_tma_ld_stride_q <= dec_imm48;
                  CSR_TMA_LD_SHAPE:  csr_tma_ld_shape_q  <= dec_imm48;
                  CSR_TMA_LD_ATTR:   csr_tma_ld_attr_q   <= dec_imm48;
                  CSR_TMA_LD_AUX0:   csr_tma_ld_aux0_q   <= dec_imm48;
                  CSR_TMA_LD_AUX1:   csr_tma_ld_aux1_q   <= dec_imm48;
                  CSR_TMA_LD_AUX2:   csr_tma_ld_aux2_q   <= dec_imm48;
                  CSR_TMA_ST_STRIDE: csr_tma_st_stride_q <= dec_imm48;
                  CSR_TMA_ST_SHAPE:  csr_tma_st_shape_q  <= dec_imm48;
                  CSR_TMA_ST_ATTR:   csr_tma_st_attr_q   <= dec_imm48;
                  CSR_MXU_SHAPE:     csr_mxu_shape_q     <= dec_imm48;
                  CSR_PPU_ATTR:      csr_ppu_attr_q      <= dec_imm48;
                  CSR_VEC_SHAPE:     csr_vec_shape_q     <= dec_imm48;
                  default: begin end
                endcase
              end
            end
          end

          FE_HALT_DRAIN: begin
            if (stop_fetch_i) begin
              fe_state_q <= FE_FAULT;
            end
          end

          FE_FAULT: begin end

          default: fe_state_q <= FE_IDLE;
        endcase
      end
    end
  end

endmodule
