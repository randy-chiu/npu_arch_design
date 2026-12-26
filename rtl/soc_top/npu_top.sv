// Design-Doc: rtl/docs/2.2_soc_integration_ppa_lld.md, rtl/docs/p1_mas_pinlist.md
// Sections: §1.1, §1.2, §1.3, §1.4, §2.1.1, §2.3, §2.4, §3.1, §3.2, §3.3.2, §3.4, §3.8
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// 2.2 SoC Top Integration: Single-Core Edge-AI NPU (Gen-1 4T PHYS_K0=8 & KV260 PHYS_K0=2/4)
// Integrates all 7 P1 hardware modules + 2-FF async-assert sync-deassert reset + optional CDC bridge.
// 100% Pure Synthesizable SystemVerilog (Zero RTL DPI-C) — identical source for Verilator, Yosys, Vivado!
`include "npu_p1_pkg.sv"

module npu_top #(
    parameter int unsigned PHYS_K0         = NPU_GEN1_PHYS_K0,
    parameter int unsigned L1_KB           = NPU_GEN1_L1_KB,
    parameter int unsigned AXI_DATA_W      = NPU_GEN1_AXI_DATA_BITS,
    parameter int unsigned AXI_ADDR_W      = NPU_EXT_ADDR_BITS,
    parameter int unsigned AXI_ID_W        = 4,
    parameter int unsigned AXI_OUTSTANDING = NPU_GEN1_AXI_OUTSTANDING,
    parameter int unsigned VEC_LANES       = NPU_GEN1_VEC_LANES,
    parameter bit          ASYNC_AXI_CDC   = 1'b0,
    parameter int unsigned WDT_TIMEOUT_CYC = 32'd268_435_456
) (
    input  logic                         clk_core,
    input  logic                         clk_axi,
    input  logic                         rst_n,
    output logic                         irq_out,

    // 32-bit AXI4-Lite Slave (Global CSU MMIO, clk_axi domain)
    input  logic [15:0]                  s_axil_awaddr,
    input  logic [2:0]                   s_axil_awprot,
    input  logic                         s_axil_awvalid,
    output logic                         s_axil_awready,
    input  logic [31:0]                  s_axil_wdata,
    input  logic [3:0]                   s_axil_wstrb,
    input  logic                         s_axil_wvalid,
    output logic                         s_axil_wready,
    output logic [1:0]                   s_axil_bresp,
    output logic                         s_axil_bvalid,
    input  logic                         s_axil_bready,
    input  logic [15:0]                  s_axil_araddr,
    input  logic [2:0]                   s_axil_arprot,
    input  logic                         s_axil_arvalid,
    output logic                         s_axil_arready,
    output logic [31:0]                  s_axil_rdata,
    output logic [1:0]                   s_axil_rresp,
    output logic                         s_axil_rvalid,
    input  logic                         s_axil_rready,

    // 48-bit Full-Duplex AXI4 Master (clk_axi domain)
    output logic [AXI_ID_W-1:0]          m_axi_awid,
    output logic [AXI_ADDR_W-1:0]        m_axi_awaddr,
    output logic [7:0]                   m_axi_awlen,
    output logic [2:0]                   m_axi_awsize,
    output logic [1:0]                   m_axi_awburst,
    output logic                         m_axi_awlock,
    output logic [3:0]                   m_axi_awcache,
    output logic [2:0]                   m_axi_awprot,
    output logic [3:0]                   m_axi_awqos,
    output logic                         m_axi_awvalid,
    input  logic                         m_axi_awready,
    output logic [AXI_DATA_W-1:0]        m_axi_wdata,
    output logic [AXI_DATA_W/8-1:0]      m_axi_wstrb,
    output logic                         m_axi_wlast,
    output logic                         m_axi_wvalid,
    input  logic                         m_axi_wready,
    input  logic [AXI_ID_W-1:0]          m_axi_bid,
    input  logic [1:0]                   m_axi_bresp,
    input  logic                         m_axi_bvalid,
    output logic                         m_axi_bready,
    output logic [AXI_ID_W-1:0]          m_axi_arid,
    output logic [AXI_ADDR_W-1:0]        m_axi_araddr,
    output logic [7:0]                   m_axi_arlen,
    output logic [2:0]                   m_axi_arsize,
    output logic [1:0]                   m_axi_arburst,
    output logic                         m_axi_arlock,
    output logic [3:0]                   m_axi_arcache,
    output logic [2:0]                   m_axi_arprot,
    output logic [3:0]                   m_axi_arqos,
    output logic                         m_axi_arvalid,
    input  logic                         m_axi_arready,
    input  logic [AXI_ID_W-1:0]          m_axi_rid,
    input  logic [AXI_DATA_W-1:0]        m_axi_rdata,
    input  logic [1:0]                   m_axi_rresp,
    input  logic                         m_axi_rlast,
    input  logic                         m_axi_rvalid,
    output logic                         m_axi_rready
);

  // ===========================================================================
  // 1. Two-Stage Async-Assert, Sync-Deassert Reset Synchronizers
  // ===========================================================================
  (* ASYNC_REG = "TRUE" *) logic rst_core_sync0_q;
  (* ASYNC_REG = "TRUE" *) logic rst_core_sync1_q;
  (* ASYNC_REG = "TRUE" *) logic rst_axi_sync0_q;
  (* ASYNC_REG = "TRUE" *) logic rst_axi_sync1_q;
  logic       rst_core_n;
  logic       rst_axi_n;

  always_ff @(posedge clk_core or negedge rst_n) begin
    if (!rst_n) begin
      rst_core_sync0_q <= 1'b0;
      rst_core_sync1_q <= 1'b0;
    end else begin
      rst_core_sync0_q <= 1'b1;
      rst_core_sync1_q <= rst_core_sync0_q;
    end
  end
  assign rst_core_n = rst_core_sync1_q;

  always_ff @(posedge clk_axi or negedge rst_n) begin
    if (!rst_n) begin
      rst_axi_sync0_q <= 1'b0;
      rst_axi_sync1_q <= 1'b0;
    end else begin
      rst_axi_sync0_q <= 1'b1;
      rst_axi_sync1_q <= rst_axi_sync0_q;
    end
  end
  assign rst_axi_n = rst_axi_sync1_q;

  // ===========================================================================
  // 2. Internal clk_core-Domain AXI4-Lite & AXI4 Wires (CDC Bridge or Bypass)
  // ===========================================================================
  logic        irq_core;

  logic [15:0] c_axil_awaddr;
  logic [2:0]  c_axil_awprot;
  logic        c_axil_awvalid, c_axil_awready;
  logic [31:0] c_axil_wdata;
  logic [3:0]  c_axil_wstrb;
  logic        c_axil_wvalid, c_axil_wready;
  logic [1:0]  c_axil_bresp;
  logic        c_axil_bvalid, c_axil_bready;
  logic [15:0] c_axil_araddr;
  logic [2:0]  c_axil_arprot;
  logic        c_axil_arvalid, c_axil_arready;
  logic [31:0] c_axil_rdata;
  logic [1:0]  c_axil_rresp;
  logic        c_axil_rvalid, c_axil_rready;

  logic [AXI_ID_W-1:0]     c_axi_awid;
  logic [AXI_ADDR_W-1:0]   c_axi_awaddr;
  logic [7:0]              c_axi_awlen;
  logic [2:0]              c_axi_awsize;
  logic [1:0]              c_axi_awburst;
  logic                    c_axi_awlock;
  logic [3:0]              c_axi_awcache;
  logic [2:0]              c_axi_awprot;
  logic [3:0]              c_axi_awqos;
  logic                    c_axi_awvalid, c_axi_awready;
  logic [AXI_DATA_W-1:0]   c_axi_wdata;
  logic [AXI_DATA_W/8-1:0] c_axi_wstrb;
  logic                    c_axi_wlast;
  logic                    c_axi_wvalid, c_axi_wready;
  logic [AXI_ID_W-1:0]     c_axi_bid;
  logic [1:0]              c_axi_bresp;
  logic                    c_axi_bvalid, c_axi_bready;
  logic [AXI_ID_W-1:0]     c_axi_arid;
  logic [AXI_ADDR_W-1:0]   c_axi_araddr;
  logic [7:0]              c_axi_arlen;
  logic [2:0]              c_axi_arsize;
  logic [1:0]              c_axi_arburst;
  logic                    c_axi_arlock;
  logic [3:0]              c_axi_arcache;
  logic [2:0]              c_axi_arprot;
  logic [3:0]              c_axi_arqos;
  logic                    c_axi_arvalid, c_axi_arready;
  logic [AXI_ID_W-1:0]     c_axi_rid;
  logic [AXI_DATA_W-1:0]   c_axi_rdata;
  logic [1:0]              c_axi_rresp;
  logic                    c_axi_rlast;
  logic                    c_axi_rvalid, c_axi_rready;

  generate
    if (!ASYNC_AXI_CDC) begin : gen_sync_bypass
      logic _unused_axi_rst;
      assign _unused_axi_rst = rst_axi_n;

      assign irq_out        = irq_core;

      assign c_axil_awaddr  = s_axil_awaddr;
      assign c_axil_awprot  = s_axil_awprot;
      assign c_axil_awvalid = s_axil_awvalid;
      assign s_axil_awready = c_axil_awready;
      assign c_axil_wdata   = s_axil_wdata;
      assign c_axil_wstrb   = s_axil_wstrb;
      assign c_axil_wvalid  = s_axil_wvalid;
      assign s_axil_wready  = c_axil_wready;
      assign s_axil_bresp   = c_axil_bresp;
      assign s_axil_bvalid  = c_axil_bvalid;
      assign c_axil_bready  = s_axil_bready;
      assign c_axil_araddr  = s_axil_araddr;
      assign c_axil_arprot  = s_axil_arprot;
      assign c_axil_arvalid = s_axil_arvalid;
      assign s_axil_arready = c_axil_arready;
      assign s_axil_rdata   = c_axil_rdata;
      assign s_axil_rresp   = c_axil_rresp;
      assign s_axil_rvalid  = c_axil_rvalid;
      assign c_axil_rready  = s_axil_rready;

      assign m_axi_awid     = c_axi_awid;
      assign m_axi_awaddr   = c_axi_awaddr;
      assign m_axi_awlen    = c_axi_awlen;
      assign m_axi_awsize   = c_axi_awsize;
      assign m_axi_awburst  = c_axi_awburst;
      assign m_axi_awlock   = c_axi_awlock;
      assign m_axi_awcache  = c_axi_awcache;
      assign m_axi_awprot   = c_axi_awprot;
      assign m_axi_awqos    = c_axi_awqos;
      assign m_axi_awvalid  = c_axi_awvalid;
      assign c_axi_awready  = m_axi_awready;
      assign m_axi_wdata    = c_axi_wdata;
      assign m_axi_wstrb    = c_axi_wstrb;
      assign m_axi_wlast    = c_axi_wlast;
      assign m_axi_wvalid   = c_axi_wvalid;
      assign c_axi_wready   = m_axi_wready;
      assign c_axi_bid      = m_axi_bid;
      assign c_axi_bresp    = m_axi_bresp;
      assign c_axi_bvalid   = m_axi_bvalid;
      assign m_axi_bready   = c_axi_bready;
      assign m_axi_arid     = c_axi_arid;
      assign m_axi_araddr   = c_axi_araddr;
      assign m_axi_arlen    = c_axi_arlen;
      assign m_axi_arsize   = c_axi_arsize;
      assign m_axi_arburst  = c_axi_arburst;
      assign m_axi_arlock   = c_axi_arlock;
      assign m_axi_arcache  = c_axi_arcache;
      assign m_axi_arprot   = c_axi_arprot;
      assign m_axi_arqos    = c_axi_arqos;
      assign m_axi_arvalid  = c_axi_arvalid;
      assign c_axi_arready  = m_axi_arready;
      assign c_axi_rid      = m_axi_rid;
      assign c_axi_rdata    = m_axi_rdata;
      assign c_axi_rresp    = m_axi_rresp;
      assign c_axi_rlast    = m_axi_rlast;
      assign c_axi_rvalid   = m_axi_rvalid;
      assign m_axi_rready   = c_axi_rready;
    end else begin : gen_async_cdc
      // 2-FF IRQ Synchronizer (clk_core -> clk_axi)
      (* ASYNC_REG = "TRUE" *) logic [1:0] irq_sync_q;
      always_ff @(posedge clk_axi or negedge rst_axi_n) begin
        if (!rst_axi_n) irq_sync_q <= 2'b00;
        else            irq_sync_q <= {irq_sync_q[0], irq_core};
      end
      assign irq_out = irq_sync_q[1];

      // AXI4-Lite 5-Channel Gray-Code CDC FIFOs
      async_fifo_gray #(.DATA_W(19), .ADDR_W(3)) u_cdc_axil_aw (
          .wr_clk(clk_axi), .wr_rst_n(rst_axi_n), .wr_valid(s_axil_awvalid), .wr_ready(s_axil_awready),
          .wr_data({s_axil_awaddr, s_axil_awprot}),
          .rd_clk(clk_core), .rd_rst_n(rst_core_n), .rd_valid(c_axil_awvalid), .rd_ready(c_axil_awready),
          .rd_data({c_axil_awaddr, c_axil_awprot})
      );
      async_fifo_gray #(.DATA_W(36), .ADDR_W(3)) u_cdc_axil_w (
          .wr_clk(clk_axi), .wr_rst_n(rst_axi_n), .wr_valid(s_axil_wvalid), .wr_ready(s_axil_wready),
          .wr_data({s_axil_wdata, s_axil_wstrb}),
          .rd_clk(clk_core), .rd_rst_n(rst_core_n), .rd_valid(c_axil_wvalid), .rd_ready(c_axil_wready),
          .rd_data({c_axil_wdata, c_axil_wstrb})
      );
      async_fifo_gray #(.DATA_W(2), .ADDR_W(3)) u_cdc_axil_b (
          .wr_clk(clk_core), .wr_rst_n(rst_core_n), .wr_valid(c_axil_bvalid), .wr_ready(c_axil_bready),
          .wr_data(c_axil_bresp),
          .rd_clk(clk_axi), .rd_rst_n(rst_axi_n), .rd_valid(s_axil_bvalid), .rd_ready(s_axil_bready),
          .rd_data(s_axil_bresp)
      );
      async_fifo_gray #(.DATA_W(19), .ADDR_W(3)) u_cdc_axil_ar (
          .wr_clk(clk_axi), .wr_rst_n(rst_axi_n), .wr_valid(s_axil_arvalid), .wr_ready(s_axil_arready),
          .wr_data({s_axil_araddr, s_axil_arprot}),
          .rd_clk(clk_core), .rd_rst_n(rst_core_n), .rd_valid(c_axil_arvalid), .rd_ready(c_axil_arready),
          .rd_data({c_axil_araddr, c_axil_arprot})
      );
      async_fifo_gray #(.DATA_W(34), .ADDR_W(3)) u_cdc_axil_r (
          .wr_clk(clk_core), .wr_rst_n(rst_core_n), .wr_valid(c_axil_rvalid), .wr_ready(c_axil_rready),
          .wr_data({c_axil_rdata, c_axil_rresp}),
          .rd_clk(clk_axi), .rd_rst_n(rst_axi_n), .rd_valid(s_axil_rvalid), .rd_ready(s_axil_rready),
          .rd_data({s_axil_rdata, s_axil_rresp})
      );

      // AXI4 Master 5-Channel Gray-Code CDC FIFOs
      localparam int unsigned AX_CH_W = AXI_ID_W + AXI_ADDR_W + 8 + 3 + 2 + 1 + 4 + 3 + 4;
      localparam int unsigned W_CH_W  = AXI_DATA_W + (AXI_DATA_W / 8) + 1;
      localparam int unsigned B_CH_W  = AXI_ID_W + 2;
      localparam int unsigned R_CH_W  = AXI_ID_W + AXI_DATA_W + 2 + 1;

      async_fifo_gray #(.DATA_W(AX_CH_W), .ADDR_W(3)) u_cdc_axi_aw (
          .wr_clk(clk_core), .wr_rst_n(rst_core_n), .wr_valid(c_axi_awvalid), .wr_ready(c_axi_awready),
          .wr_data({c_axi_awid, c_axi_awaddr, c_axi_awlen, c_axi_awsize, c_axi_awburst,
                    c_axi_awlock, c_axi_awcache, c_axi_awprot, c_axi_awqos}),
          .rd_clk(clk_axi), .rd_rst_n(rst_axi_n), .rd_valid(m_axi_awvalid), .rd_ready(m_axi_awready),
          .rd_data({m_axi_awid, m_axi_awaddr, m_axi_awlen, m_axi_awsize, m_axi_awburst,
                    m_axi_awlock, m_axi_awcache, m_axi_awprot, m_axi_awqos})
      );
      async_fifo_gray #(.DATA_W(W_CH_W), .ADDR_W(4)) u_cdc_axi_w (
          .wr_clk(clk_core), .wr_rst_n(rst_core_n), .wr_valid(c_axi_wvalid), .wr_ready(c_axi_wready),
          .wr_data({c_axi_wdata, c_axi_wstrb, c_axi_wlast}),
          .rd_clk(clk_axi), .rd_rst_n(rst_axi_n), .rd_valid(m_axi_wvalid), .rd_ready(m_axi_wready),
          .rd_data({m_axi_wdata, m_axi_wstrb, m_axi_wlast})
      );
      async_fifo_gray #(.DATA_W(B_CH_W), .ADDR_W(3)) u_cdc_axi_b (
          .wr_clk(clk_axi), .wr_rst_n(rst_axi_n), .wr_valid(m_axi_bvalid), .wr_ready(m_axi_bready),
          .wr_data({m_axi_bid, m_axi_bresp}),
          .rd_clk(clk_core), .rd_rst_n(rst_core_n), .rd_valid(c_axi_bvalid), .rd_ready(c_axi_bready),
          .rd_data({c_axi_bid, c_axi_bresp})
      );
      async_fifo_gray #(.DATA_W(AX_CH_W), .ADDR_W(3)) u_cdc_axi_ar (
          .wr_clk(clk_core), .wr_rst_n(rst_core_n), .wr_valid(c_axi_arvalid), .wr_ready(c_axi_arready),
          .wr_data({c_axi_arid, c_axi_araddr, c_axi_arlen, c_axi_arsize, c_axi_arburst,
                    c_axi_arlock, c_axi_arcache, c_axi_arprot, c_axi_arqos}),
          .rd_clk(clk_axi), .rd_rst_n(rst_axi_n), .rd_valid(m_axi_arvalid), .rd_ready(m_axi_arready),
          .rd_data({m_axi_arid, m_axi_araddr, m_axi_arlen, m_axi_arsize, m_axi_arburst,
                    m_axi_arlock, m_axi_arcache, m_axi_arprot, m_axi_arqos})
      );
      async_fifo_gray #(.DATA_W(R_CH_W), .ADDR_W(4)) u_cdc_axi_r (
          .wr_clk(clk_axi), .wr_rst_n(rst_axi_n), .wr_valid(m_axi_rvalid), .wr_ready(m_axi_rready),
          .wr_data({m_axi_rid, m_axi_rdata, m_axi_rresp, m_axi_rlast}),
          .rd_clk(clk_core), .rd_rst_n(rst_core_n), .rd_valid(c_axi_rvalid), .rd_ready(c_axi_rready),
          .rd_data({c_axi_rid, c_axi_rdata, c_axi_rresp, c_axi_rlast})
      );
    end
  endgenerate

  // ===========================================================================
  // 3. Inter-Module Wires (clk_core single synchronous domain)
  // ===========================================================================
  logic            core_start_valid, core_start_ready;
  logic [47:0]     core_cmd_base_addr;
  logic [31:0]     core_cmd_len_bytes;
  logic            core_stop_fetch;
  logic            core_soft_rst_req;
  logic            core_halt_valid, core_halt_notify;
  logic [15:0]     core_comp_code;
  logic [29:0]     core_cur_pc;
  logic            core_issue_active;
  logic [8*48-1:0] ext_base_flat;
  logic [31:0]     perf_cycle_lo;
  logic            axi_inflight_any;

  logic            fe_fault_v, tma_fault_v, mxu_fault_v, ppu_fault_v, vec_fault_v, l1_oob_v;
  logic [6:0]      fe_fault_m, tma_fault_m, mxu_fault_m, ppu_fault_m, vec_fault_m;
  logic            tma_illegal_insn, tma_l1_oob;
  logic            ppu_l1_oob;
  logic            vec_illegal_insn, vec_l1_oob;
  logic            agg_illegal_insn_v, agg_l1_oob_v;
  logic            agg_fault_valid;
  logic [6:0]      agg_fault_mask;

  assign agg_illegal_insn_v = tma_illegal_insn || vec_illegal_insn;
  assign agg_l1_oob_v       = l1_oob_v || tma_l1_oob || ppu_l1_oob || vec_l1_oob;

  assign agg_fault_valid = fe_fault_v || tma_fault_v || mxu_fault_v || ppu_fault_v || vec_fault_v ||
                           agg_illegal_insn_v || agg_l1_oob_v;
  assign agg_fault_mask  = ({7{fe_fault_v}}         & fe_fault_m)  |
                           ({7{tma_fault_v}}        & tma_fault_m) |
                           ({7{mxu_fault_v}}        & mxu_fault_m) |
                           ({7{ppu_fault_v}}        & ppu_fault_m) |
                           ({7{vec_fault_v}}        & vec_fault_m) |
                           ({7{agg_illegal_insn_v}} & (7'd1 << IRQ_BIT_ILLEGAL_INSN)) |
                           ({7{agg_l1_oob_v}}       & (7'd1 << IRQ_BIT_L1_OOB));

  logic [4:0]      pipe_exec_busy;
  logic [4:0]      pipe_idle;

  // IFETCH
  logic            if_req_v, if_req_r;
  logic [47:0]     if_req_addr;
  logic [15:0]     if_req_bytes;
  logic            if_rsp_v, if_rsp_r, if_rsp_err;
  logic [63:0]     if_rsp_data;

  // 5-Pipe Command Streams
  logic            cmd_ld_v, cmd_ld_r;   npu_tma_ld_cmd_t cmd_ld;
  logic            cmd_st_v, cmd_st_r;   npu_tma_st_cmd_t cmd_st;
  logic            cmd_mxu_v, cmd_mxu_r; npu_mxu_cmd_t    cmd_mxu;
  logic            cmd_ppu_v, cmd_ppu_r; npu_ppu_cmd_t    cmd_ppu;
  logic            cmd_vec_v, cmd_vec_r; npu_vec_cmd_t    cmd_vec;

  // Scalar RF <-> VEC
  logic            vec_sreg_we;
  logic [7:0]      vec_sreg_widx, vec_sreg_ridx0, vec_sreg_ridx1;
  logic [31:0]     vec_sreg_wdata, vec_sreg_rdata0, vec_sreg_rdata1;

  // Dedicated 256-bit LUT_SRAM Direct-Write Port: TMA -> Vector (0xE000..0xE07F, p1_mas_pinlist.md §3.3.2)
  logic                            lut_wr_valid;
  logic [NPU_LUT_WR_ADDR_W-1:0]    lut_wr_addr;
  logic [NPU_LUT_WR_DATA_W-1:0]    lut_wr_data;

  // ACC Read Port: PPU <-> MXU
  logic            ppu_acc_v, ppu_acc_r, ppu_acc_bank, ppu_acc_rv;
  logic [7:0]      ppu_acc_addr;
  logic [511:0]    ppu_acc_data;

  // L1 Crossbar 9 Master Ports
  logic            m0_v, m0_r; logic [15:0] m0_a; logic [255:0] m0_d; logic [31:0] m0_s;
  logic            m1_v, m1_r, m1_rv; logic [15:0] m1_a; logic [255:0] m1_d;
  logic            m2_v, m2_r; logic [15:0] m2_a; logic [255:0] m2_d; logic [31:0] m2_s;
  logic            m3_v, m3_r, m3_rv; logic [15:0] m3_a; logic [2:0] m3_c; logic [1023:0] m3_d;
  logic            m4_v, m4_r, m4_rv; logic [15:0] m4_a; logic [2:0] m4_c; logic [1023:0] m4_d;
  logic            m5_v, m5_r, m5_rv; logic [15:0] m5_a; logic [255:0] m5_d;
  logic            m6_v, m6_r; logic [15:0] m6_a; logic [255:0] m6_d; logic [31:0] m6_s;
  logic            m7_v, m7_r, m7_rv; logic [15:0] m7_a; logic [255:0] m7_d;
  logic            m8_v, m8_r; logic [15:0] m8_a; logic [255:0] m8_d; logic [31:0] m8_s;

  // ===========================================================================
  // 4. Instantiation of All 7 P1 Sub-Modules
  // ===========================================================================
  global_csu #(
      .L1_KB           (L1_KB),
      .WDT_TIMEOUT_CYC (WDT_TIMEOUT_CYC)
  ) u_global_csu (
      .clk_core            (clk_core),
      .rst_core_n          (rst_core_n),
      .s_axil_awaddr       (c_axil_awaddr),
      .s_axil_awprot       (c_axil_awprot),
      .s_axil_awvalid      (c_axil_awvalid),
      .s_axil_awready      (c_axil_awready),
      .s_axil_wdata        (c_axil_wdata),
      .s_axil_wstrb        (c_axil_wstrb),
      .s_axil_wvalid       (c_axil_wvalid),
      .s_axil_wready       (c_axil_wready),
      .s_axil_bresp        (c_axil_bresp),
      .s_axil_bvalid       (c_axil_bvalid),
      .s_axil_bready       (c_axil_bready),
      .s_axil_araddr       (c_axil_araddr),
      .s_axil_arprot       (c_axil_arprot),
      .s_axil_arvalid      (c_axil_arvalid),
      .s_axil_arready      (c_axil_arready),
      .s_axil_rdata        (c_axil_rdata),
      .s_axil_rresp        (c_axil_rresp),
      .s_axil_rvalid       (c_axil_rvalid),
      .s_axil_rready       (c_axil_rready),
      .irq_out             (irq_core),
      .core_start_valid    (core_start_valid),
      .core_start_ready    (core_start_ready),
      .core_cmd_base_addr  (core_cmd_base_addr),
      .core_cmd_len_bytes  (core_cmd_len_bytes),
      .core_stop_fetch     (core_stop_fetch),
      .core_soft_rst_req   (core_soft_rst_req),
      .core_halt_valid     (core_halt_valid),
      .core_halt_notify    (core_halt_notify),
      .core_comp_code      (core_comp_code),
      .core_fault_valid    (agg_fault_valid),
      .core_fault_irq_mask (agg_fault_mask),
      .core_cur_pc         (core_cur_pc),
      .core_issue_active   (core_issue_active),
      .axi_inflight_any    (axi_inflight_any),
      .ext_base_flat_o     (ext_base_flat),
      .pipe_exec_busy_i    (pipe_exec_busy),
      .perf_cycle_lo_o     (perf_cycle_lo)
  );

  core_frontend u_core_frontend (
      .clk_core            (clk_core),
      .rst_core_n          (rst_core_n),
      .soft_rst_i          (core_soft_rst_req),
      .start_valid_i       (core_start_valid),
      .start_ready_o       (core_start_ready),
      .cmd_base_addr_i     (core_cmd_base_addr),
      .cmd_len_bytes_i     (core_cmd_len_bytes),
      .stop_fetch_i        (core_stop_fetch),
      .ext_base_flat_i     (ext_base_flat),
      .perf_cycle_lo_i     (perf_cycle_lo),
      .halt_valid_o        (core_halt_valid),
      .halt_notify_o       (core_halt_notify),
      .comp_code_o         (core_comp_code),
      .fault_valid_o       (fe_fault_v),
      .fault_irq_mask_o    (fe_fault_m),
      .cur_pc_o            (core_cur_pc),
      .issue_active_o      (core_issue_active),
      .ifetch_req_valid_o  (if_req_v),
      .ifetch_req_ready_i  (if_req_r),
      .ifetch_req_addr_o   (if_req_addr),
      .ifetch_req_bytes_o  (if_req_bytes),
      .ifetch_rsp_valid_i  (if_rsp_v),
      .ifetch_rsp_ready_o  (if_rsp_r),
      .ifetch_rsp_data_i   (if_rsp_data),
      .ifetch_rsp_err_i    (if_rsp_err),
      .cmd_tma_ld_valid_o  (cmd_ld_v),
      .cmd_tma_ld_ready_i  (cmd_ld_r),
      .cmd_tma_ld_o        (cmd_ld),
      .cmd_tma_st_valid_o  (cmd_st_v),
      .cmd_tma_st_ready_i  (cmd_st_r),
      .cmd_tma_st_o        (cmd_st),
      .cmd_mxu_valid_o     (cmd_mxu_v),
      .cmd_mxu_ready_i     (cmd_mxu_r),
      .cmd_mxu_o           (cmd_mxu),
      .cmd_ppu_valid_o     (cmd_ppu_v),
      .cmd_ppu_ready_i     (cmd_ppu_r),
      .cmd_ppu_o           (cmd_ppu),
      .cmd_vec_valid_o     (cmd_vec_v),
      .cmd_vec_ready_i     (cmd_vec_r),
      .cmd_vec_o           (cmd_vec),
      .pipe_idle_i         (pipe_idle),
      .sreg_vec_wr_en_i    (vec_sreg_we),
      .sreg_vec_wr_idx_i   (vec_sreg_widx),
      .sreg_vec_wr_data_i  (vec_sreg_wdata),
      .sreg_vec_rd0_idx_i  (vec_sreg_ridx0),
      .sreg_vec_rd0_data_o (vec_sreg_rdata0),
      .sreg_vec_rd1_idx_i  (vec_sreg_ridx1),
      .sreg_vec_rd1_data_o (vec_sreg_rdata1)
  );

  tma_top #(
      .L1_KB           (L1_KB),
      .AXI_DATA_W      (AXI_DATA_W),
      .AXI_ADDR_W      (AXI_ADDR_W),
      .AXI_ID_W        (AXI_ID_W),
      .AXI_OUTSTANDING (AXI_OUTSTANDING)
  ) u_tma (
      .clk_core           (clk_core),
      .rst_core_n         (rst_core_n),
      .soft_rst_i         (core_soft_rst_req),
      .drain_req_i        (core_stop_fetch),
      .cmd_ld_valid_i     (cmd_ld_v),
      .cmd_ld_ready_o     (cmd_ld_r),
      .cmd_ld_i           (cmd_ld),
      .cmd_st_valid_i     (cmd_st_v),
      .cmd_st_ready_o     (cmd_st_r),
      .cmd_st_i           (cmd_st),
      .ifetch_req_valid_i (if_req_v),
      .ifetch_req_ready_o (if_req_r),
      .ifetch_req_addr_i  (if_req_addr),
      .ifetch_req_bytes_i (if_req_bytes),
      .ifetch_rsp_valid_o (if_rsp_v),
      .ifetch_rsp_ready_i (if_rsp_r),
      .ifetch_rsp_data_o  (if_rsp_data),
      .ifetch_rsp_err_o   (if_rsp_err),
      .l1_ld_wr_valid_o   (m0_v),
      .l1_ld_wr_ready_i   (m0_r),
      .l1_ld_wr_addr_o    (m0_a),
      .l1_ld_wr_data_o    (m0_d),
      .l1_ld_wr_strb_o    (m0_s),
      .l1_st_rd_valid_o   (m1_v),
      .l1_st_rd_ready_i   (m1_r),
      .l1_st_rd_addr_o    (m1_a),
      .l1_st_rd_rvalid_i  (m1_rv),
      .l1_st_rd_rdata_i   (m1_d),
      .l1_cp_wr_valid_o   (m2_v),
      .l1_cp_wr_ready_i   (m2_r),
      .l1_cp_wr_addr_o    (m2_a),
      .l1_cp_wr_data_o    (m2_d),
      .l1_cp_wr_strb_o    (m2_s),
      .lut_wr_valid       (lut_wr_valid),
      .lut_wr_addr        (lut_wr_addr),
      .lut_wr_data        (lut_wr_data),
      .m_axi_awid         (c_axi_awid),
      .m_axi_awaddr       (c_axi_awaddr),
      .m_axi_awlen        (c_axi_awlen),
      .m_axi_awsize       (c_axi_awsize),
      .m_axi_awburst      (c_axi_awburst),
      .m_axi_awlock       (c_axi_awlock),
      .m_axi_awcache      (c_axi_awcache),
      .m_axi_awprot       (c_axi_awprot),
      .m_axi_awqos        (c_axi_awqos),
      .m_axi_awvalid      (c_axi_awvalid),
      .m_axi_awready      (c_axi_awready),
      .m_axi_wdata        (c_axi_wdata),
      .m_axi_wstrb        (c_axi_wstrb),
      .m_axi_wlast        (c_axi_wlast),
      .m_axi_wvalid       (c_axi_wvalid),
      .m_axi_wready       (c_axi_wready),
      .m_axi_bid          (c_axi_bid),
      .m_axi_bresp        (c_axi_bresp),
      .m_axi_bvalid       (c_axi_bvalid),
      .m_axi_bready       (c_axi_bready),
      .m_axi_arid         (c_axi_arid),
      .m_axi_araddr       (c_axi_araddr),
      .m_axi_arlen        (c_axi_arlen),
      .m_axi_arsize       (c_axi_arsize),
      .m_axi_arburst      (c_axi_arburst),
      .m_axi_arlock       (c_axi_arlock),
      .m_axi_arcache      (c_axi_arcache),
      .m_axi_arprot       (c_axi_arprot),
      .m_axi_arqos        (c_axi_arqos),
      .m_axi_arvalid      (c_axi_arvalid),
      .m_axi_arready      (c_axi_arready),
      .m_axi_rid          (c_axi_rid),
      .m_axi_rdata        (c_axi_rdata),
      .m_axi_rresp        (c_axi_rresp),
      .m_axi_rlast        (c_axi_rlast),
      .m_axi_rvalid       (c_axi_rvalid),
      .m_axi_rready       (c_axi_rready),
      .pipe_busy_ld_o     (pipe_exec_busy[0]),
      .pipe_idle_ld_o     (pipe_idle[0]),
      .pipe_busy_st_o     (pipe_exec_busy[1]),
      .pipe_idle_st_o     (pipe_idle[1]),
      .axi_inflight_any_o (axi_inflight_any),
      .tma_illegal_insn_o (tma_illegal_insn),
      .tma_l1_oob_o       (tma_l1_oob),
      .fault_valid_o      (tma_fault_v),
      .fault_irq_mask_o   (tma_fault_m)
  );

  mxu_top #(
      .PHYS_K0 (PHYS_K0),
      .L1_KB   (L1_KB)
  ) u_mxu (
      .clk_core            (clk_core),
      .rst_core_n          (rst_core_n),
      .soft_rst_i          (core_soft_rst_req),
      .cmd_valid_i         (cmd_mxu_v),
      .cmd_ready_o         (cmd_mxu_r),
      .cmd_i               (cmd_mxu),
      .l1_a_rd_valid_o     (m3_v),
      .l1_a_rd_ready_i     (m3_r),
      .l1_a_rd_addr_o      (m3_a),
      .l1_a_rd_cnt_o       (m3_c),
      .l1_a_rd_rvalid_i    (m3_rv),
      .l1_a_rd_rdata_i     (m3_d),
      .l1_b_rd_valid_o     (m4_v),
      .l1_b_rd_ready_i     (m4_r),
      .l1_b_rd_addr_o      (m4_a),
      .l1_b_rd_cnt_o       (m4_c),
      .l1_b_rd_rvalid_i    (m4_rv),
      .l1_b_rd_rdata_i     (m4_d),
      .ppu_acc_rd_valid_i  (ppu_acc_v),
      .ppu_acc_rd_ready_o  (ppu_acc_r),
      .ppu_acc_rd_bank_i   (ppu_acc_bank),
      .ppu_acc_rd_addr_i   (ppu_acc_addr),
      .ppu_acc_rd_rvalid_o (ppu_acc_rv),
      .ppu_acc_rd_data_o   (ppu_acc_data),
      .pipe_busy_o         (pipe_exec_busy[2]),
      .pipe_idle_o         (pipe_idle[2]),
      .fault_valid_o       (mxu_fault_v),
      .fault_irq_mask_o    (mxu_fault_m)
  );

  ppu_top #(
      .L1_KB (L1_KB)
  ) u_ppu (
      .clk_core         (clk_core),
      .rst_core_n       (rst_core_n),
      .soft_rst_i       (core_soft_rst_req),
      .cmd_valid_i      (cmd_ppu_v),
      .cmd_ready_o      (cmd_ppu_r),
      .cmd_i            (cmd_ppu),
      .acc_rd_valid_o   (ppu_acc_v),
      .acc_rd_ready_i   (ppu_acc_r),
      .acc_rd_bank_o    (ppu_acc_bank),
      .acc_rd_addr_o    (ppu_acc_addr),
      .acc_rd_rvalid_i  (ppu_acc_rv),
      .acc_rd_data_i    (ppu_acc_data),
      .l1_rd_valid_o    (m5_v),
      .l1_rd_ready_i    (m5_r),
      .l1_rd_addr_o     (m5_a),
      .l1_rd_rvalid_i   (m5_rv),
      .l1_rd_rdata_i    (m5_d),
      .l1_wr_valid_o    (m6_v),
      .l1_wr_ready_i    (m6_r),
      .l1_wr_addr_o     (m6_a),
      .l1_wr_data_o     (m6_d),
      .l1_wr_strb_o     (m6_s),
      .pipe_busy_o      (pipe_exec_busy[3]),
      .pipe_idle_o      (pipe_idle[3]),
      .ppu_l1_oob_o     (ppu_l1_oob),
      .fault_valid_o    (ppu_fault_v),
      .fault_irq_mask_o (ppu_fault_m)
  );

  vector_top #(
      .L1_KB     (L1_KB),
      .VEC_LANES (VEC_LANES)
  ) u_vector (
      .clk_core         (clk_core),
      .rst_core_n       (rst_core_n),
      .soft_rst_i       (core_soft_rst_req),
      .cmd_valid_i      (cmd_vec_v),
      .cmd_ready_o      (cmd_vec_r),
      .cmd_i            (cmd_vec),
      .l1_rd_valid_o    (m7_v),
      .l1_rd_ready_i    (m7_r),
      .l1_rd_addr_o     (m7_a),
      .l1_rd_rvalid_i   (m7_rv),
      .l1_rd_rdata_i    (m7_d),
      .l1_wr_valid_o    (m8_v),
      .l1_wr_ready_i    (m8_r),
      .l1_wr_addr_o     (m8_a),
      .l1_wr_data_o     (m8_d),
      .l1_wr_strb_o     (m8_s),
      .lut_wr_valid     (lut_wr_valid),
      .lut_wr_addr      (lut_wr_addr),
      .lut_wr_data      (lut_wr_data),
      .sreg_rd0_idx_o   (vec_sreg_ridx0),
      .sreg_rd0_data_i  (vec_sreg_rdata0),
      .sreg_rd1_idx_o   (vec_sreg_ridx1),
      .sreg_rd1_data_i  (vec_sreg_rdata1),
      .sreg_wr_en_o     (vec_sreg_we),
      .sreg_wr_idx_o    (vec_sreg_widx),
      .sreg_wr_data_o   (vec_sreg_wdata),
      .pipe_busy_o      (pipe_exec_busy[4]),
      .pipe_idle_o      (pipe_idle[4]),
      .vec_illegal_insn_o (vec_illegal_insn),
      .vec_l1_oob_o     (vec_l1_oob),
      .fault_valid_o    (vec_fault_v),
      .fault_irq_mask_o (vec_fault_m)
  );

  l1_xbar #(
      .L1_KB (L1_KB)
  ) u_l1_xbar (
      .clk_core       (clk_core),
      .rst_core_n     (rst_core_n),
      .m0_wr_valid    (m0_v),
      .m0_wr_ready    (m0_r),
      .m0_wr_addr     (m0_a),
      .m0_wr_data     (m0_d),
      .m0_wr_strb     (m0_s),
      .m1_rd_valid    (m1_v),
      .m1_rd_ready    (m1_r),
      .m1_rd_addr     (m1_a),
      .m1_rd_rvalid   (m1_rv),
      .m1_rd_rdata    (m1_d),
      .m2_wr_valid    (m2_v),
      .m2_wr_ready    (m2_r),
      .m2_wr_addr     (m2_a),
      .m2_wr_data     (m2_d),
      .m2_wr_strb     (m2_s),
      .m3_rd_valid    (m3_v),
      .m3_rd_ready    (m3_r),
      .m3_rd_addr     (m3_a),
      .m3_rd_cnt      (m3_c),
      .m3_rd_rvalid   (m3_rv),
      .m3_rd_rdata    (m3_d),
      .m4_rd_valid    (m4_v),
      .m4_rd_ready    (m4_r),
      .m4_rd_addr     (m4_a),
      .m4_rd_cnt      (m4_c),
      .m4_rd_rvalid   (m4_rv),
      .m4_rd_rdata    (m4_d),
      .m5_rd_valid    (m5_v),
      .m5_rd_ready    (m5_r),
      .m5_rd_addr     (m5_a),
      .m5_rd_rvalid   (m5_rv),
      .m5_rd_rdata    (m5_d),
      .m6_wr_valid    (m6_v),
      .m6_wr_ready    (m6_r),
      .m6_wr_addr     (m6_a),
      .m6_wr_data     (m6_d),
      .m6_wr_strb     (m6_s),
      .m7_rd_valid    (m7_v),
      .m7_rd_ready    (m7_r),
      .m7_rd_addr     (m7_a),
      .m7_rd_rvalid   (m7_rv),
      .m7_rd_rdata    (m7_d),
      .m8_wr_valid    (m8_v),
      .m8_wr_ready    (m8_r),
      .m8_wr_addr     (m8_a),
      .m8_wr_data     (m8_d),
      .m8_wr_strb     (m8_s),
      .l1_oob_fault_o (l1_oob_v)
  );

endmodule
