// Design-Doc: rtl/docs/p1_mas_pinlist.md
// Sections: §2.0, §2.1.1, §2.2, §3.1, §3.2, §3.2.1, §3.3.2
// Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc
// Edge-AI NPU Phase 2A-2 Common Definitions & Packed Command Structs (Verilator + Yosys + Vivado compatible)
// Strictly derives all SSOT constants from frozen rtl/include/npu_isa_v1.svh & npu_sku_params.svh
`ifndef NPU_P1_DEFS_SVH
`define NPU_P1_DEFS_SVH

/* verilator lint_off UNUSEDPARAM */
`include "npu_isa_v1.svh"
`include "npu_sku_params.svh"

// CSU Capability Bit Indices (matching arch/configs/npu_isa_v1.jsonc :: csu_cap_bits)
localparam int unsigned NPU_CAP_BIT_INT8         = 0;
localparam int unsigned NPU_CAP_BIT_FP16         = 1;
localparam int unsigned NPU_CAP_BIT_IM2COL       = 5;

// Phase 2A-2 Locked Read-Only Identity Constants (p1_mas_pinlist.md §2.1.1)
// CSU_CAP_MASK_LO = 32'h0000_0021: bit[0] CAP_INT8 | bit[5] CAP_IM2COL (bit[1] CAP_FP16 stays 0 until Iter-2B)
localparam logic [31:0] NPU_ITER1_ISA_VER        = 32'h0101_0000;
localparam logic [31:0] NPU_PHASE2A2_CAP_MASK_LO = (32'h1 << NPU_CAP_BIT_INT8) | (32'h1 << NPU_CAP_BIT_IM2COL);
localparam logic [31:0] NPU_CAP_MASK_LO_VAL      = NPU_PHASE2A2_CAP_MASK_LO;
localparam logic [31:0] NPU_ITER1_CAP_MASK_LO    = NPU_PHASE2A2_CAP_MASK_LO;
localparam logic [31:0] NPU_ITER1_CAP_MASK_HI    = 32'h0000_0000;
localparam logic [31:0] NPU_CAP_MASK_HI_VAL      = 32'h0000_0000;
localparam logic [11:0] NPU_ITER1_MXU_CODE       = 12'h448;       // {M0/4=4, N0/4=4, K0=8}
localparam logic [47:0] NPU_CSR_POSTOP_RESET     = 48'h0000_007F_FF80; // clamp_max=+127, clamp_min=-128

// Rounding Modes (matching arch/configs/npu_isa_v1.jsonc :: enums.round_mode)
localparam logic [1:0]  NPU_RMODE_RNE            = 2'd0;
localparam logic [1:0]  NPU_RMODE_RTZ            = 2'd1;

// Phase 2A-2 4 KB LUT_SRAM Direct-Write & Addressing Constants (p1_mas_pinlist.md §2.0, §3.3.2)
// Physical window: 16'hE000..16'hE07F (128 x 32B = 4 KB = 8 Banks x 16 Lines x 256b)
// Architectural window: 16'hE000..16'hEEFF (access > 16'hE07F triggers IRQ_L1_OOB)
localparam logic [15:0] NPU_ADDR_LUT_WIN_BASE    = NPU_ADDR_LUT_SRAM_BASE; // 16'hE000
localparam logic [15:0] NPU_ADDR_LUT_WIN_END     = 16'hEEFF;
localparam int unsigned NPU_LUT_SRAM_LINES       = (NPU_LUT_SRAM_KB * 1024) / NPU_L1_LINE_BYTES; // 128
localparam int unsigned NPU_LUT_BANK_LINES       = NPU_LUT_SRAM_LINES / NPU_LUT_NUM_BANKS;       // 16
localparam int unsigned NPU_LUT_INT8_BANK_LINES  = 8;                                            // 256B = 8 x 32B
localparam int unsigned NPU_LUT_WR_ADDR_W        = 7;   // lut_wr_addr[6:0]: [6:4] bank(0..7), [3:0] line(0..15)
localparam int unsigned NPU_LUT_WR_DATA_W        = 256; // 32B full line
localparam int unsigned NPU_LUT_BANK_ID_W        = 3;
localparam int unsigned NPU_LUT_LINE_IN_BANK_W   = 4;
localparam logic [8:0]  NPU_LUT_SRAM_PREFIX      = 9'b1110_0000_0; // addr[15:7] match for 16'hE000..16'hE07F
localparam logic [3:0]  NPU_SFU_LUT_FUNC_BASE    = 4'd8;           // sfu_func_id 8..15 -> LUT Bank 0..7
localparam logic [3:0]  NPU_SFU_LUT_FUNC_END     = 4'd15;

// CSU IRQ Bit Indices (matching arch/configs/npu_isa_v1.jsonc :: csu_irq_bits)
localparam int unsigned IRQ_BIT_ALL_DONE         = 0;
localparam int unsigned IRQ_BIT_ILLEGAL_INSN     = 1;
localparam int unsigned IRQ_BIT_L1_OOB           = 2;
localparam int unsigned IRQ_BIT_AXI_BUS_ERR      = 3;
localparam int unsigned IRQ_BIT_EVENT_OVF        = 4;
localparam int unsigned IRQ_BIT_LOOP_STACK_ERR   = 5;
localparam int unsigned IRQ_BIT_WDT_TIMEOUT      = 6;

// Common Pipe Event Control Header (19 bits)
typedef struct packed {
  logic        is_set_evt;
  logic        is_wait_evt;
  logic        evt_consume;
  logic [15:0] evt_mask;
} npu_evt_hdr_t;

// Pipe 0: TMA_LD Snapshot Command (401 bits = 184b base + 217b Phase 2A-2 Im2Col/Resize extension)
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
  logic [5:0]   opcode;
  logic         im2col_out_layout;
  logic         resize_mode;
  logic         resize_align_corners;
  logic [15:0]  src0_val;
  logic [15:0]  src1_val;
  logic [31:0]  resize_scale_hw;
  logic [47:0]  csr_aux0;
  logic [47:0]  csr_aux1;
  logic [47:0]  csr_aux2;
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

// Pipe 3: PPU Snapshot Command (244 bits — unchanged in Phase 2A-2, carries UINT8/FP16 & scale_is_fp16)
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

// Pipe 4: VEC Snapshot Command (130 bits = 127b base + 1b is_vec_ext + 2b round_mode)
typedef struct packed {
  npu_evt_hdr_t hdr;
  logic         is_vec_ext;
  logic [5:0]   opcode;
  logic [3:0]   dtype;
  logic [1:0]   round_mode;
  logic         sat_en;
  logic         src1_scalar;
  logic [15:0]  dst;
  logic [15:0]  src0;
  logic [15:0]  src1;
  logic [47:0]  csr_vec_shape;
} npu_vec_cmd_t;
/* verilator lint_on UNUSEDPARAM */

`endif // NPU_P1_DEFS_SVH
