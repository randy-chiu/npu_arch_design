// Vivado xsim 4-state smoke testbench for npu_top (PHYS_K0=2 KV260 Iter-1 pre-bitstream gate)
// Design-Doc: verif/docs/4.1_hw_dv_lld.md
// Sections: §1.1, §3.4, §6.1
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
`timescale 1ns/1ps
`include "npu_isa_v1.svh"
`include "npu_sku_params.svh"

module tb_xsim_npu_top;
    localparam int unsigned PHYS_K0_TB    = 2;
    localparam int unsigned AXI_DATA_W_TB = 128;
    localparam int unsigned AXI_ADDR_W_TB = 48;
    localparam int unsigned AXI_ID_W_TB   = 4;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    logic irq_out;

    always #5 clk = ~clk; // 100 MHz

    // AXI4-Lite Slave wires
    logic [15:0] s_axil_awaddr = 16'h0;
    logic [2:0]  s_axil_awprot = 3'h0;
    logic        s_axil_awvalid = 1'b0;
    logic        s_axil_awready;
    logic [31:0] s_axil_wdata = 32'h0;
    logic [3:0]  s_axil_wstrb = 4'hF;
    logic        s_axil_wvalid = 1'b0;
    logic        s_axil_wready;
    logic [1:0]  s_axil_bresp;
    logic        s_axil_bvalid;
    logic        s_axil_bready = 1'b1;
    logic [15:0] s_axil_araddr = 16'h0;
    logic [2:0]  s_axil_arprot = 3'h0;
    logic        s_axil_arvalid = 1'b0;
    logic        s_axil_arready;
    logic [31:0] s_axil_rdata;
    logic [1:0]  s_axil_rresp;
    logic        s_axil_rvalid;
    logic        s_axil_rready = 1'b1;

    // AXI4 Master wires
    logic [AXI_ID_W_TB-1:0]     m_axi_awid, m_axi_arid, m_axi_bid = '0, m_axi_rid = '0;
    logic [AXI_ADDR_W_TB-1:0]   m_axi_awaddr, m_axi_araddr;
    logic [7:0]                 m_axi_awlen, m_axi_arlen;
    logic [2:0]                 m_axi_awsize, m_axi_arsize;
    logic [1:0]                 m_axi_awburst, m_axi_arburst;
    logic                       m_axi_awlock, m_axi_arlock;
    logic [3:0]                 m_axi_awcache, m_axi_arcache, m_axi_awqos, m_axi_arqos;
    logic [2:0]                 m_axi_awprot, m_axi_arprot;
    logic                       m_axi_awvalid, m_axi_arvalid;
    logic                       m_axi_awready = 1'b1, m_axi_arready = 1'b1;
    logic [AXI_DATA_W_TB-1:0]   m_axi_wdata, m_axi_rdata = '0;
    logic [AXI_DATA_W_TB/8-1:0] m_axi_wstrb;
    logic                       m_axi_wlast, m_axi_wvalid, m_axi_wready = 1'b1;
    logic [1:0]                 m_axi_bresp = 2'b00, m_axi_rresp = 2'b00;
    logic                       m_axi_bvalid = 1'b0, m_axi_bready;
    logic                       m_axi_rlast = 1'b0, m_axi_rvalid = 1'b0, m_axi_rready;

    npu_top #(
        .PHYS_K0       (PHYS_K0_TB),
        .L1_KB         (256),
        .AXI_DATA_W    (AXI_DATA_W_TB),
        .AXI_ADDR_W    (AXI_ADDR_W_TB),
        .AXI_ID_W      (AXI_ID_W_TB),
        .AXI_OUTSTANDING(8),
        .VEC_LANES     (16),
        .ASYNC_AXI_CDC (1'b0)
    ) dut (
        .clk_core(clk), .clk_axi(clk), .rst_n(rst_n), .irq_out(irq_out),
        .s_axil_awaddr(s_axil_awaddr), .s_axil_awprot(s_axil_awprot),
        .s_axil_awvalid(s_axil_awvalid), .s_axil_awready(s_axil_awready),
        .s_axil_wdata(s_axil_wdata), .s_axil_wstrb(s_axil_wstrb),
        .s_axil_wvalid(s_axil_wvalid), .s_axil_wready(s_axil_wready),
        .s_axil_bresp(s_axil_bresp), .s_axil_bvalid(s_axil_bvalid), .s_axil_bready(s_axil_bready),
        .s_axil_araddr(s_axil_araddr), .s_axil_arprot(s_axil_arprot),
        .s_axil_arvalid(s_axil_arvalid), .s_axil_arready(s_axil_arready),
        .s_axil_rdata(s_axil_rdata), .s_axil_rresp(s_axil_rresp),
        .s_axil_rvalid(s_axil_rvalid), .s_axil_rready(s_axil_rready),
        .m_axi_awid(m_axi_awid), .m_axi_awaddr(m_axi_awaddr), .m_axi_awlen(m_axi_awlen),
        .m_axi_awsize(m_axi_awsize), .m_axi_awburst(m_axi_awburst), .m_axi_awlock(m_axi_awlock),
        .m_axi_awcache(m_axi_awcache), .m_axi_awprot(m_axi_awprot), .m_axi_awqos(m_axi_awqos),
        .m_axi_awvalid(m_axi_awvalid), .m_axi_awready(m_axi_awready),
        .m_axi_wdata(m_axi_wdata), .m_axi_wstrb(m_axi_wstrb),
        .m_axi_wlast(m_axi_wlast), .m_axi_wvalid(m_axi_wvalid), .m_axi_wready(m_axi_wready),
        .m_axi_bid(m_axi_bid), .m_axi_bresp(m_axi_bresp),
        .m_axi_bvalid(m_axi_bvalid), .m_axi_bready(m_axi_bready),
        .m_axi_arid(m_axi_arid), .m_axi_araddr(m_axi_araddr), .m_axi_arlen(m_axi_arlen),
        .m_axi_arsize(m_axi_arsize), .m_axi_arburst(m_axi_arburst), .m_axi_arlock(m_axi_arlock),
        .m_axi_arcache(m_axi_arcache), .m_axi_arprot(m_axi_arprot), .m_axi_arqos(m_axi_arqos),
        .m_axi_arvalid(m_axi_arvalid), .m_axi_arready(m_axi_arready),
        .m_axi_rid(m_axi_rid), .m_axi_rdata(m_axi_rdata), .m_axi_rresp(m_axi_rresp),
        .m_axi_rlast(m_axi_rlast), .m_axi_rvalid(m_axi_rvalid), .m_axi_rready(m_axi_rready)
    );

    // Simple 4-state ROM returning NOP + HALT(notify=1, code=0x5A)
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            m_axi_rvalid <= 1'b0;
            m_axi_rlast  <= 1'b0;
            m_axi_rdata  <= '0;
        end else if (m_axi_arvalid && m_axi_arready) begin
            m_axi_rvalid <= 1'b1;
            m_axi_rlast  <= 1'b1;
            m_axi_rid    <= m_axi_arid;
            // Word 0 = NOP (64'h0), Word 1 = HALT(notify=1, code=0x005A)
            m_axi_rdata  <= {64'h0FC1_005A_0000_0000, 64'h0000_0000_0000_0000};
        end else if (m_axi_rvalid && m_axi_rready) begin
            m_axi_rvalid <= 1'b0;
            m_axi_rlast  <= 1'b0;
        end
    end

    task automatic axil_read(input logic [15:0] addr, output logic [31:0] data);
        @(posedge clk);
        s_axil_araddr  <= addr;
        s_axil_arvalid <= 1'b1;
        wait (s_axil_arready);
        @(posedge clk);
        s_axil_arvalid <= 1'b0;
        wait (s_axil_rvalid);
        data = s_axil_rdata;
        if ($isunknown(data)) $fatal(1, "[XSIM 4-STATE FAIL] X/Z on s_axil_rdata at 0x%04x", addr);
        @(posedge clk);
    endtask

    task automatic axil_write(input logic [15:0] addr, input logic [31:0] data);
        @(posedge clk);
        s_axil_awaddr  <= addr;
        s_axil_awvalid <= 1'b1;
        s_axil_wdata   <= data;
        s_axil_wvalid  <= 1'b1;
        wait (s_axil_awready && s_axil_wready);
        @(posedge clk);
        s_axil_awvalid <= 1'b0;
        s_axil_wvalid  <= 1'b0;
        wait (s_axil_bvalid);
        @(posedge clk);
    endtask

    logic [31:0] rd;
    initial begin
        repeat (6) @(posedge clk);
        rst_n = 1'b1;
        repeat (6) @(posedge clk);

        if ($isunknown(irq_out)) $fatal(1, "[XSIM 4-STATE FAIL] irq_out is X/Z after reset");
        axil_read(CSU_ISA_VER, rd);
        if (rd !== 32'h0101_0000) $fatal(1, "CSU_ISA_VER mismatch: 0x%08x", rd);
        axil_read(CSU_CAP_MASK_LO, rd);
        if (rd !== 32'h0000_0001) $fatal(1, "CSU_CAP_MASK_LO mismatch: 0x%08x", rd);
        axil_read(CSU_SKU_GEOM, rd);
        if (rd !== 32'h1040_0448) $fatal(1, "CSU_SKU_GEOM mismatch: 0x%08x", rd);

        axil_write(CSU_IRQ_ENABLE, 32'h0000_007F);
        axil_write(CSU_CORE0_BASE + CSU_CORE_CMD_BASE_LO_OFF, 32'h0000_1000);
        axil_write(CSU_CORE0_BASE + CSU_CORE_CMD_BASE_HI_OFF, 32'h0000_0000);
        axil_write(CSU_CORE0_BASE + CSU_CORE_CMD_LEN_OFF, 32'd16);
        axil_write(CSU_CORE0_BASE + CSU_CORE_DOORBELL_OFF, 32'h1);

        repeat (200) begin
            @(posedge clk);
            if ($isunknown(irq_out)) $fatal(1, "[XSIM 4-STATE FAIL] irq_out became X/Z");
            if (irq_out === 1'b1) break;
        end
        if (irq_out !== 1'b1) $fatal(1, "[XSIM FAIL] Timeout waiting for ALL_DONE irq_out");

        axil_read(CSU_CORE0_BASE + CSU_CORE_COMP_CODE_OFF, rd);
        if (rd !== 32'h0000_005A) $fatal(1, "COMP_CODE mismatch: 0x%08x", rd);
        $display("[PASS] Vivado xsim 4-state smoke on npu_top (PHYS_K0=2) completed cleanly.");
        $finish;
    end
endmodule
