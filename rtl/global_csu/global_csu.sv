// Seat 1: Global CSU (AXI4-Lite Slave, MMIO, CAP_IM2COL, Doorbell, IRQ, WDT, PMU, AXI-Draining Soft-Reset)
// Design-Doc: rtl/docs/2.1a_frontend_csu_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.3, §2.1.1, §2.2, §2.3, §3.1, §3.3, §3.4, §6.5.2, §6.5.3, §7.3, §8.1
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
`include "npu_p1_pkg.sv"

module global_csu #(
    parameter int unsigned L1_KB           = NPU_GEN1_L1_KB,
    parameter int unsigned WDT_TIMEOUT_CYC = 32'd268_435_456
) (
    input  logic        clk_core,
    input  logic        rst_core_n,

    // 32-bit AXI4-Lite Slave (clk_core domain)
    input  logic [15:0] s_axil_awaddr,
    input  logic [2:0]  s_axil_awprot,
    input  logic        s_axil_awvalid,
    output logic        s_axil_awready,
    input  logic [31:0] s_axil_wdata,
    input  logic [3:0]  s_axil_wstrb,
    input  logic        s_axil_wvalid,
    output logic        s_axil_wready,
    output logic [1:0]  s_axil_bresp,
    output logic        s_axil_bvalid,
    input  logic        s_axil_bready,
    input  logic [15:0] s_axil_araddr,
    input  logic [2:0]  s_axil_arprot,
    input  logic        s_axil_arvalid,
    output logic        s_axil_arready,
    output logic [31:0] s_axil_rdata,
    output logic [1:0]  s_axil_rresp,
    output logic        s_axil_rvalid,
    input  logic        s_axil_rready,

    // Level-High Interrupt Output
    output logic        irq_out,

    // Core 0 Control Interface
    output logic        core_start_valid,
    input  logic        core_start_ready,
    output logic [47:0] core_cmd_base_addr,
    output logic [31:0] core_cmd_len_bytes,
    output logic        core_stop_fetch,
    output logic        core_soft_rst_req,

    input  logic        core_halt_valid,
    input  logic        core_halt_notify,
    input  logic [15:0] core_comp_code,
    input  logic        core_fault_valid,
    input  logic [6:0]  core_fault_irq_mask,
    input  logic [29:0] core_cur_pc,
    input  logic        core_issue_active,

    // TMA AXI Drain Status
    input  logic        axi_inflight_any,

    // 8 x 48-bit Host-Only External Base Addresses (packed for Yosys/Verilator cleanliness)
    output logic [8*48-1:0] ext_base_flat_o,

    // PMU Inputs & Cycle Feedback (to S3)
    input  logic [4:0]  pipe_exec_busy_i,
    output logic [31:0] perf_cycle_lo_o
);

  logic _unused_ok;
  assign _unused_ok = &{1'b0, s_axil_awprot, s_axil_arprot, core_start_ready};

  // Internal 3-bit FSM (P0-5: ST_FAULT_DRAIN & ST_RESET_DRAIN report 2'b01 RUN until !axi_inflight_any)
  typedef enum logic [2:0] {
    ST_IDLE        = 3'd0,
    ST_RUN         = 3'd1,
    ST_HALT        = 3'd2,
    ST_FAULT       = 3'd3,
    ST_FAULT_DRAIN = 3'd4,
    ST_RESET_DRAIN = 3'd5
  } csu_fsm_e;

  csu_fsm_e fsm_q;

  localparam logic [7:0]  L1_64KB_UNITS = 8'(L1_KB / 64);
  localparam logic [31:0] SKU_GEOM_VAL  = {4'd1, L1_64KB_UNITS, 8'd0, NPU_ITER1_MXU_CODE};

  logic [6:0]  irq_status_q;
  logic [6:0]  irq_enable_q;
  logic        core_halt_mask_q;
  logic [47:0] cmd_base_q;
  logic [31:0] cmd_len_q;
  logic [15:0] comp_code_q;
  logic [29:0] fault_pc_q;
  logic [6:0]  latched_fault_mask_q;
  logic        pending_global_rst_q;

  logic [47:0] ext_base_q [0:7];
  logic [63:0] perf_cycle_q;
  logic [31:0] perf_pipe_busy_q [0:4];
  logic [31:0] wdt_cnt_q;

  logic        aw_seen_q;
  logic [15:0] aw_addr_q;
  logic        w_seen_q;
  logic [31:0] w_data_q;
  logic [3:0]  w_strb_q;
  logic        b_valid_q;

  logic        r_valid_q;
  logic [31:0] r_data_q;

  logic        wr_fire;
  logic [15:0] wr_addr;
  logic [31:0] wr_data;
  logic [3:0]  wr_strb;

  assign s_axil_awready = !aw_seen_q && !b_valid_q;
  assign s_axil_wready  = !w_seen_q  && !b_valid_q;
  assign s_axil_bvalid  = b_valid_q;
  assign s_axil_bresp   = 2'b00;

  assign s_axil_arready = !r_valid_q;
  assign s_axil_rvalid  = r_valid_q;
  assign s_axil_rdata   = r_data_q;
  assign s_axil_rresp   = 2'b00;

  always_comb begin
    wr_fire = (aw_seen_q || (s_axil_awvalid && s_axil_awready)) &&
              (w_seen_q  || (s_axil_wvalid  && s_axil_wready))  &&
              !b_valid_q;
    wr_addr = aw_seen_q ? aw_addr_q : s_axil_awaddr;
    wr_data = w_seen_q  ? w_data_q  : s_axil_wdata;
    wr_strb = w_seen_q  ? w_strb_q  : s_axil_wstrb;
  end

  function automatic logic [31:0] apply_wstrb(
      input logic [31:0] old_val,
      input logic [31:0] new_val,
      input logic [3:0]  strb
  );
    logic [31:0] res;
    res[7:0]   = strb[0] ? new_val[7:0]   : old_val[7:0];
    res[15:8]  = strb[1] ? new_val[15:8]  : old_val[15:8];
    res[23:16] = strb[2] ? new_val[23:16] : old_val[23:16];
    res[31:24] = strb[3] ? new_val[31:24] : old_val[31:24];
    apply_wstrb = res;
  endfunction

  // 2-bit Status Mapping (P0-5)
  logic [1:0]  core_state_2b;
  logic [29:0] core_pc_vis;
  always_comb begin
    case (fsm_q)
      ST_IDLE:        core_state_2b = 2'b00;
      ST_RUN:         core_state_2b = 2'b01;
      ST_HALT:        core_state_2b = 2'b10;
      ST_FAULT:       core_state_2b = 2'b11;
      ST_FAULT_DRAIN: core_state_2b = 2'b01;
      ST_RESET_DRAIN: core_state_2b = 2'b01;
      default:        core_state_2b = 2'b00;
    endcase
    core_pc_vis = (fsm_q == ST_FAULT || fsm_q == ST_FAULT_DRAIN) ? fault_pc_q : core_cur_pc;
  end

  // MMIO Read Mux
  logic [31:0] mmio_rd_val;
  logic [2:0]  rd_eb_idx;
  assign rd_eb_idx = s_axil_araddr[5:3];

  always_comb begin
    mmio_rd_val = 32'h0;
    case (s_axil_araddr)
      CSU_ISA_VER:                                       mmio_rd_val = NPU_ITER1_ISA_VER;
      CSU_CAP_MASK_LO:                                   mmio_rd_val = NPU_PHASE2A2_CAP_MASK_LO;
      CSU_CAP_MASK_HI:                                   mmio_rd_val = NPU_CAP_MASK_HI_VAL;
      CSU_SKU_GEOM:                                      mmio_rd_val = SKU_GEOM_VAL;
      CSU_IRQ_STATUS:                                    mmio_rd_val = {25'd0, irq_status_q};
      CSU_IRQ_ENABLE:                                    mmio_rd_val = {25'd0, irq_enable_q};
      CSU_CORE_HALT_MASK:                                mmio_rd_val = {31'd0, core_halt_mask_q};
      (CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF):       mmio_rd_val = cmd_base_q[31:0];
      (CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF):       mmio_rd_val = {16'd0, cmd_base_q[47:32]};
      (CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF):           mmio_rd_val = cmd_len_q;
      (CSU_CORE0_BASE + CSU_CORE_STATUS_OFF):            mmio_rd_val = {core_state_2b, core_pc_vis};
      (CSU_CORE0_BASE + CSU_CORE_COMP_CODE_OFF):         mmio_rd_val = {16'd0, comp_code_q};
      CSU_PERF_CYCLE_LO:                                 mmio_rd_val = perf_cycle_q[31:0];
      CSU_PERF_CYCLE_HI:                                 mmio_rd_val = perf_cycle_q[63:32];
      (CSU_PERF_PIPE_BUSY0 + 16'h0000):                  mmio_rd_val = perf_pipe_busy_q[0];
      (CSU_PERF_PIPE_BUSY0 + 16'h0004):                  mmio_rd_val = perf_pipe_busy_q[1];
      (CSU_PERF_PIPE_BUSY0 + 16'h0008):                  mmio_rd_val = perf_pipe_busy_q[2];
      (CSU_PERF_PIPE_BUSY0 + 16'h000C):                  mmio_rd_val = perf_pipe_busy_q[3];
      (CSU_PERF_PIPE_BUSY0 + 16'h0010):                  mmio_rd_val = perf_pipe_busy_q[4];
      default: begin
        if (s_axil_araddr >= CSU_EXT_BASE0_LO &&
            s_axil_araddr < (CSU_EXT_BASE0_LO + 16'd64)) begin
          if (s_axil_araddr[2] == 1'b0) begin
            mmio_rd_val = ext_base_q[rd_eb_idx][31:0];
          end else begin
            mmio_rd_val = {16'd0, ext_base_q[rd_eb_idx][47:32]};
          end
        end
      end
    endcase
  end

  genvar g_eb;
  generate
    for (g_eb = 0; g_eb < 8; g_eb = g_eb + 1) begin : gen_eb_pack
      assign ext_base_flat_o[g_eb*48 +: 48] = ext_base_q[g_eb];
    end
  endgenerate

  assign irq_out            = |(irq_status_q & irq_enable_q);
  assign core_cmd_base_addr = cmd_base_q;
  assign core_cmd_len_bytes = cmd_len_q;
  assign core_stop_fetch    = (fsm_q == ST_FAULT_DRAIN) || (fsm_q == ST_RESET_DRAIN) ||
                              (fsm_q == ST_FAULT) || core_soft_rst_req;
  assign perf_cycle_lo_o    = perf_cycle_q[31:0];

  // Combinational Event Decoding for Clean Sequential Logic
  logic       any_progress;
  logic       soft_rst_wr;
  logic       doorbell_wr;
  logic       doorbell_bad;
  logic [6:0] hw_irq_set_comb;
  logic [6:0] sw_irq_clr_comb;
  logic [2:0] wr_eb_idx;

  assign any_progress = (|pipe_exec_busy_i) || core_issue_active;
  assign soft_rst_wr  = wr_fire && (wr_addr == CSU_SOFT_RESET) &&
                        ((wr_strb[3] && wr_data[31]) || (wr_strb[0] && wr_data[0]));
  assign doorbell_wr  = wr_fire && (wr_addr == (CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF)) &&
                        wr_strb[0] && wr_data[0];
  assign doorbell_bad = (cmd_base_q[5:0] != 6'd0) || (cmd_len_q == 32'd0) || (cmd_len_q[2:0] != 3'd0);
  assign wr_eb_idx    = wr_addr[5:3];

  always_comb begin
    hw_irq_set_comb = 7'd0;
    sw_irq_clr_comb = (wr_fire && (wr_addr == CSU_IRQ_STATUS) && wr_strb[0]) ? wr_data[6:0] : 7'd0;

    if (!soft_rst_wr) begin
      case (fsm_q)
        ST_IDLE, ST_HALT, ST_FAULT: begin
          if (doorbell_wr && doorbell_bad) begin
            hw_irq_set_comb[IRQ_BIT_ILLEGAL_INSN] = 1'b1;
          end
        end
        ST_RUN: begin
          if (!core_start_valid && !core_fault_valid && (wdt_cnt_q < WDT_TIMEOUT_CYC) &&
              core_halt_valid && !axi_inflight_any && core_halt_notify) begin
            hw_irq_set_comb[IRQ_BIT_ALL_DONE] = 1'b1;
          end
        end
        ST_FAULT_DRAIN: begin
          if (!axi_inflight_any) begin
            hw_irq_set_comb = latched_fault_mask_q;
          end
        end
        default: begin end
      endcase
    end
  end

  always_ff @(posedge clk_core or negedge rst_core_n) begin
    if (!rst_core_n) begin
      fsm_q                <= ST_IDLE;
      irq_status_q         <= 7'd0;
      irq_enable_q         <= 7'd0;
      core_halt_mask_q     <= 1'b0;
      cmd_base_q           <= 48'd0;
      cmd_len_q            <= 32'd0;
      comp_code_q          <= 16'd0;
      fault_pc_q           <= 30'd0;
      latched_fault_mask_q <= 7'd0;
      pending_global_rst_q <= 1'b0;
      for (int i = 0; i < 8; i = i + 1) begin
        ext_base_q[i] <= 48'd0;
      end
      perf_cycle_q         <= 64'd0;
      for (int p = 0; p < 5; p = p + 1) begin
        perf_pipe_busy_q[p] <= 32'd0;
      end
      wdt_cnt_q            <= 32'd0;
      core_start_valid     <= 1'b0;
      core_soft_rst_req    <= 1'b0;

      aw_seen_q            <= 1'b0;
      aw_addr_q            <= 16'd0;
      w_seen_q             <= 1'b0;
      w_data_q             <= 32'd0;
      w_strb_q             <= 4'd0;
      b_valid_q            <= 1'b0;
      r_valid_q            <= 1'b0;
      r_data_q             <= 32'd0;
    end else begin
      core_start_valid  <= 1'b0;
      core_soft_rst_req <= 1'b0;

      // AXI4-Lite Read Channel
      if (s_axil_arvalid && s_axil_arready) begin
        r_valid_q <= 1'b1;
        r_data_q  <= mmio_rd_val;
      end else if (r_valid_q && s_axil_rready) begin
        r_valid_q <= 1'b0;
      end

      // AXI4-Lite Write Channel
      if (b_valid_q && s_axil_bready) begin
        b_valid_q <= 1'b0;
      end
      if (wr_fire) begin
        aw_seen_q <= 1'b0;
        w_seen_q  <= 1'b0;
        b_valid_q <= 1'b1;
      end else begin
        if (s_axil_awvalid && s_axil_awready) begin
          aw_seen_q <= 1'b1;
          aw_addr_q <= s_axil_awaddr;
        end
        if (s_axil_wvalid && s_axil_wready) begin
          w_seen_q <= 1'b1;
          w_data_q <= s_axil_wdata;
          w_strb_q <= s_axil_wstrb;
        end
      end

      // Standard MMIO Register Writes
      if (wr_fire) begin
        case (wr_addr)
          CSU_IRQ_ENABLE: begin
            if (wr_strb[0]) irq_enable_q <= wr_data[6:0];
          end
          (CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF): begin
            cmd_base_q[31:0] <= apply_wstrb(cmd_base_q[31:0], wr_data, wr_strb);
          end
          (CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF): begin
            if (wr_strb[0]) cmd_base_q[39:32] <= wr_data[7:0];
            if (wr_strb[1]) cmd_base_q[47:40] <= wr_data[15:8];
          end
          (CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF): begin
            cmd_len_q <= apply_wstrb(cmd_len_q, wr_data, wr_strb);
          end
          default: begin
            if (wr_addr >= CSU_EXT_BASE0_LO &&
                wr_addr < (CSU_EXT_BASE0_LO + 16'd64)) begin
              if (wr_addr[2] == 1'b0) begin
                ext_base_q[wr_eb_idx][31:0] <= apply_wstrb(ext_base_q[wr_eb_idx][31:0], wr_data, wr_strb);
              end else begin
                if (wr_strb[0]) ext_base_q[wr_eb_idx][39:32] <= wr_data[7:0];
                if (wr_strb[1]) ext_base_q[wr_eb_idx][47:40] <= wr_data[15:8];
              end
            end
          end
        endcase
      end

      // CSU Control FSM
      if (soft_rst_wr) begin
        pending_global_rst_q <= (wr_strb[3] && wr_data[31]);
        fsm_q                <= ST_RESET_DRAIN;
      end else begin
        case (fsm_q)
          ST_IDLE, ST_HALT, ST_FAULT: begin
            if (doorbell_wr) begin
              if (doorbell_bad) begin
                fault_pc_q <= 30'd0;
                fsm_q      <= ST_FAULT;
              end else begin
                perf_cycle_q     <= 64'd0;
                for (int p = 0; p < 5; p = p + 1) begin
                  perf_pipe_busy_q[p] <= 32'd0;
                end
                core_halt_mask_q <= 1'b0;
                comp_code_q      <= 16'd0;
                wdt_cnt_q        <= 32'd0;
                core_start_valid <= 1'b1;
                fsm_q            <= ST_RUN;
              end
            end
          end

          ST_RUN: begin
            perf_cycle_q <= perf_cycle_q + 64'd1;
            for (int p = 0; p < 5; p = p + 1) begin
              if (pipe_exec_busy_i[p] && perf_pipe_busy_q[p] != 32'hFFFF_FFFF) begin
                perf_pipe_busy_q[p] <= perf_pipe_busy_q[p] + 32'd1;
              end
            end
            if (any_progress) begin
              wdt_cnt_q <= 32'd0;
            end else begin
              wdt_cnt_q <= wdt_cnt_q + 32'd1;
            end

            if (!core_start_valid) begin
              if (core_fault_valid || (wdt_cnt_q >= WDT_TIMEOUT_CYC)) begin
                latched_fault_mask_q <= core_fault_valid ? core_fault_irq_mask
                                                         : (7'd1 << IRQ_BIT_WDT_TIMEOUT);
                fault_pc_q           <= core_cur_pc;
                fsm_q                <= ST_FAULT_DRAIN;
              end else if (core_halt_valid && !axi_inflight_any) begin
                comp_code_q      <= core_comp_code;
                core_halt_mask_q <= 1'b1;
                fsm_q            <= ST_HALT;
              end
            end
          end

          ST_FAULT_DRAIN: begin
            if (!axi_inflight_any) begin
              fsm_q <= ST_FAULT;
            end
          end

          ST_RESET_DRAIN: begin
            if (!axi_inflight_any) begin
              core_soft_rst_req <= 1'b1;
              core_halt_mask_q  <= 1'b0;
              if (pending_global_rst_q) begin
                irq_enable_q <= 7'd0;
                comp_code_q  <= 16'd0;
                perf_cycle_q <= 64'd0;
                for (int p = 0; p < 5; p = p + 1) begin
                  perf_pipe_busy_q[p] <= 32'd0;
                end
                for (int i = 0; i < 8; i = i + 1) begin
                  ext_base_q[i] <= 48'd0;
                end
              end
              fsm_q <= ST_IDLE;
            end
          end

          default: fsm_q <= ST_IDLE;
        endcase
      end

      // IRQ_STATUS RW1C Update
      if (!soft_rst_wr && (fsm_q == ST_RESET_DRAIN) && !axi_inflight_any && pending_global_rst_q) begin
        irq_status_q <= 7'd0;
      end else begin
        irq_status_q <= (irq_status_q & ~sw_irq_clr_comb) | hw_irq_set_comb;
      end
    end
  end

endmodule
