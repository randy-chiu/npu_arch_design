// Design-Doc: rtl/docs/p1_mas_pinlist.md
// Sections: §2.2, §3.1, §3.2
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Edge-AI NPU Iter-1 P1 Common Definitions & Packed Command Structs (Verilator + Yosys + Vivado compatible)
// Strictly derives all SSOT constants from frozen rtl/include/npu_isa_v1.svh & npu_sku_params.svh
`ifndef NPU_P1_DEFS_SVH
`define NPU_P1_DEFS_SVH

/* verilator lint_off UNUSEDPARAM */
`include "npu_isa_v1.svh"
`include "npu_sku_params.svh"

// Iter-1 P1 Locked Read-Only Identity Constants (PM Ruling #15)
localparam logic [31:0] NPU_ITER1_ISA_VER      = 32'h0101_0000;
localparam logic [31:0] NPU_ITER1_CAP_MASK_LO  = 32'h0000_0001; // INT8 only in Iter-1
localparam logic [31:0] NPU_ITER1_CAP_MASK_HI  = 32'h0000_0000;
localparam logic [11:0] NPU_ITER1_MXU_CODE     = 12'h448;       // {M0/4=4, N0/4=4, K0=8}
localparam logic [47:0] NPU_CSR_POSTOP_RESET   = 48'h0000_007F_FF80; // clamp_max=+127, clamp_min=-128

// CSU IRQ Bit Indices (matching arch/configs/npu_isa_v1.jsonc :: csu_irq_bits)
localparam int unsigned IRQ_BIT_ALL_DONE       = 0;
localparam int unsigned IRQ_BIT_ILLEGAL_INSN   = 1;
localparam int unsigned IRQ_BIT_L1_OOB         = 2;
localparam int unsigned IRQ_BIT_AXI_BUS_ERR    = 3;
localparam int unsigned IRQ_BIT_EVENT_OVF      = 4;
localparam int unsigned IRQ_BIT_LOOP_STACK_ERR = 5;
localparam int unsigned IRQ_BIT_WDT_TIMEOUT    = 6;

// Common Pipe Event Control Header (19 bits)
typedef struct packed {
  logic        is_set_evt;
  logic        is_wait_evt;
  logic        evt_consume;
  logic [15:0] evt_mask;
} npu_evt_hdr_t;

// Pipe 0: TMA_LD Snapshot Command (184 bits)
typedef struct packed {
  npu_evt_hdr_t hdr;
  logic [47:0]  ext_addr;
  logic [15:0]  l1_dst;
  logic [31:0]  ext_stride_b;
  logic [15:0]  l1_stride_lines;
  logic [15:0]  rows;
  logic [15:0]  row_bytes;
  logic [15:0]  pad_val;
  logic         zero_pad;
  logic [3:0]   ld_dtype;
} npu_tma_ld_cmd_t;

// Pipe 1: TMA_ST Snapshot Command (202 bits)
typedef struct packed {
  npu_evt_hdr_t hdr;
  logic [5:0]   opcode;
  logic         mode_2d;
  logic [47:0]  ext_addr;
  logic [15:0]  l1_src;
  logic [15:0]  l1_dst;
  logic [31:0]  ext_stride_b;
  logic [15:0]  l1_stride_lines;
  logic [15:0]  src_stride_or_cnt;
  logic [15:0]  rows;
  logic [15:0]  row_bytes;
} npu_tma_st_cmd_t;

// Pipe 2: MXU Snapshot Command (118 bits)
typedef struct packed {
  npu_evt_hdr_t hdr;
  logic [15:0]  acc_dst;
  logic [15:0]  l1_a;
  logic [15:0]  l1_b;
  logic         acc_en;
  logic [3:0]   act_dtype;
  logic [3:0]   wgt_dtype;
  logic [13:0]  m_tiles;
  logic [13:0]  n_tiles;
  logic [13:0]  k_tiles;
} npu_mxu_cmd_t;

// Pipe 3: PPU Snapshot Command (244 bits)
typedef struct packed {
  npu_evt_hdr_t hdr;
  logic [15:0]  l1_dst;
  logic [15:0]  acc_src;
  logic [15:0]  l1_bias;
  logic         bias_en;
  logic [3:0]   out_dtype;
  logic [13:0]  m_tiles;
  logic [13:0]  n_tiles;
  logic [47:0]  csr_ppu_attr;
  logic [47:0]  csr_quant;
  logic [47:0]  csr_postop;
} npu_ppu_cmd_t;

// Pipe 4: VEC Snapshot Command (127 bits)
typedef struct packed {
  npu_evt_hdr_t hdr;
  logic [5:0]   opcode;
  logic [3:0]   dtype;
  logic         sat_en;
  logic         src1_scalar;
  logic [15:0]  dst;
  logic [15:0]  src0;
  logic [15:0]  src1;
  logic [47:0]  csr_vec_shape;
} npu_vec_cmd_t;
/* verilator lint_on UNUSEDPARAM */

`endif // NPU_P1_DEFS_SVH
