// AUTO-GENERATED FILE — DO NOT EDIT MANUALLY.
// Source: arch/configs/npu_isa_v1.jsonc (sha256: 8c353a80f6c30c89)
// Design-Doc: arch/specs/npu_isa_v1.md
// Sections: §2.2, §2.3, §3.1, §3.2, §3.3, §3.4, §4
// Contracts: arch/configs/npu_isa_v1.jsonc
`ifndef NPU_ISA_V1_SVH
`define NPU_ISA_V1_SVH

localparam int unsigned NPU_ISA_FAMILY   = 1;
localparam int unsigned NPU_ISA_MAJOR    = 1;
localparam int unsigned NPU_ISA_MINOR    = 0;
localparam int unsigned NPU_ISA_INSN_W   = 64;
localparam int unsigned NPU_ISA_NUM_OPS  = 39;

// Instruction Classes (CLASS[63:60])
localparam logic [3:0] NPU_CLASS_SYS          = 4'h0;
localparam logic [3:0] NPU_CLASS_LOOP         = 4'h1;
localparam logic [3:0] NPU_CLASS_CFG          = 4'h2;
localparam logic [3:0] NPU_CLASS_RESERVED_3   = 4'h3;
localparam logic [3:0] NPU_CLASS_TMA_LD       = 4'h4;
localparam logic [3:0] NPU_CLASS_TMA_ST       = 4'h5;
localparam logic [3:0] NPU_CLASS_MXU          = 4'h6;
localparam logic [3:0] NPU_CLASS_PPU          = 4'h7;
localparam logic [3:0] NPU_CLASS_VEC          = 4'h8;
localparam logic [3:0] NPU_CLASS_VEC_EXT      = 4'h9;

// Pipe IDs (pipe_id[2:0])
localparam logic [2:0] NPU_PIPE_TMA_LD     = 3'd0;
localparam logic [2:0] NPU_PIPE_TMA_ST     = 3'd1;
localparam logic [2:0] NPU_PIPE_MXU        = 3'd2;
localparam logic [2:0] NPU_PIPE_PPU        = 3'd3;
localparam logic [2:0] NPU_PIPE_VEC        = 3'd4;
localparam logic [2:0] NPU_PIPE_ISSUE      = 3'd7;

// Data Types (dtype[3:0])
localparam logic [3:0] NPU_DTYPE_INT8       = 4'h0;
localparam logic [3:0] NPU_DTYPE_UINT8      = 4'h1;
localparam logic [3:0] NPU_DTYPE_INT16      = 4'h2;
localparam logic [3:0] NPU_DTYPE_INT32      = 4'h3;
localparam logic [3:0] NPU_DTYPE_Q15        = 4'h4;
localparam logic [3:0] NPU_DTYPE_INT4       = 4'h5;
localparam logic [3:0] NPU_DTYPE_UINT4      = 4'h6;
localparam logic [3:0] NPU_DTYPE_FP16       = 4'h8;
localparam logic [3:0] NPU_DTYPE_BF16       = 4'h9;
localparam logic [3:0] NPU_DTYPE_FP32       = 4'hA;
localparam logic [3:0] NPU_DTYPE_FP8_E4M3   = 4'hB;
localparam logic [3:0] NPU_DTYPE_FP8_E5M2   = 4'hC;

// On-Chip Unified 16-bit Address Map
localparam logic [15:0] NPU_ADDR_L1_BASE              = 16'h0000;
localparam logic [15:0] NPU_ADDR_L1_GEN1_256KB_END    = 16'h1FFF;
localparam logic [15:0] NPU_ADDR_L1_GEN2_512KB_END    = 16'h3FFF;
localparam logic [15:0] NPU_ADDR_L1_ARCH_MAX_END      = 16'hBFFF;
localparam logic [15:0] NPU_ADDR_ACC_BANK0_BASE       = 16'hC000;
localparam logic [15:0] NPU_ADDR_ACC_BANK0_END        = 16'hC1FF;
localparam logic [15:0] NPU_ADDR_ACC_BANK1_BASE       = 16'hC800;
localparam logic [15:0] NPU_ADDR_ACC_BANK1_END        = 16'hC9FF;
localparam logic [15:0] NPU_ADDR_ACC_PINGPONG_XOR     = 16'h0800;
localparam logic [15:0] NPU_ADDR_L2_WIN_BASE          = 16'hD000;
localparam logic [15:0] NPU_ADDR_L2_WIN_END           = 16'hDFFF;
localparam logic [15:0] NPU_ADDR_LUT_SRAM_BASE        = 16'hE000;
localparam logic [15:0] NPU_ADDR_LUT_SRAM_END         = 16'hE07F;
localparam logic [15:0] NPU_ADDR_AGU_ALIAS_BASE       = 16'hEF00;
localparam logic [15:0] NPU_ADDR_AGU_ALIAS_END        = 16'hEF07;
localparam logic [15:0] NPU_ADDR_SCALAR_BASE          = 16'hF000;
localparam logic [15:0] NPU_ADDR_SCALAR_END           = 16'hF0FF;

// Global CSU MMIO Offsets
localparam logic [15:0] CSU_ISA_VER                  = 16'h0000;
localparam logic [15:0] CSU_CAP_MASK_LO              = 16'h0004;
localparam logic [15:0] CSU_CAP_MASK_HI              = 16'h0008;
localparam logic [15:0] CSU_SKU_GEOM                 = 16'h000C;
localparam logic [15:0] CSU_IRQ_STATUS               = 16'h0010;
localparam logic [15:0] CSU_IRQ_ENABLE               = 16'h0014;
localparam logic [15:0] CSU_SOFT_RESET               = 16'h0018;
localparam logic [15:0] CSU_CORE_HALT_MASK           = 16'h001C;
localparam logic [15:0] CSU_CORE_STRIDE              = 16'h0020;
localparam logic [15:0] CSU_CORE0_BASE               = 16'h0040;
localparam logic [15:0] CSU_CORE_CMD_BASE_LO_OFF     = 16'h0000;
localparam logic [15:0] CSU_CORE_CMD_BASE_HI_OFF     = 16'h0004;
localparam logic [15:0] CSU_CORE_CMD_LEN_OFF         = 16'h0008;
localparam logic [15:0] CSU_CORE_DOORBELL_OFF        = 16'h000C;
localparam logic [15:0] CSU_CORE_STATUS_OFF          = 16'h0010;
localparam logic [15:0] CSU_CORE_COMP_CODE_OFF       = 16'h0014;
localparam logic [15:0] CSU_EXT_BASE0_LO             = 16'h0100;
localparam logic [15:0] CSU_EXT_BASE0_HI             = 16'h0104;
localparam logic [15:0] CSU_EXT_BASE_STRIDE          = 16'h0008;
localparam logic [15:0] CSU_PERF_CYCLE_LO            = 16'h0180;
localparam logic [15:0] CSU_PERF_CYCLE_HI            = 16'h0184;
localparam logic [15:0] CSU_PERF_PIPE_BUSY0          = 16'h0188;
localparam logic [15:0] CSU_PERF_PIPE_BUSY_STRIDE    = 16'h0004;

// 6-bit Grouped CSR IDs
localparam logic [5:0] CSR_EXT_BASE_0           = 6'h00;
localparam logic [5:0] CSR_EXT_BASE_1           = 6'h01;
localparam logic [5:0] CSR_EXT_BASE_2           = 6'h02;
localparam logic [5:0] CSR_EXT_BASE_3           = 6'h03;
localparam logic [5:0] CSR_EXT_BASE_4           = 6'h04;
localparam logic [5:0] CSR_EXT_BASE_5           = 6'h05;
localparam logic [5:0] CSR_EXT_BASE_6           = 6'h06;
localparam logic [5:0] CSR_EXT_BASE_7           = 6'h07;
localparam logic [5:0] CSR_QUANT_0              = 6'h08;
localparam logic [5:0] CSR_QUANT_1              = 6'h09;
localparam logic [5:0] CSR_QUANT_2              = 6'h0A;
localparam logic [5:0] CSR_QUANT_3              = 6'h0B;
localparam logic [5:0] CSR_POSTOP_0             = 6'h0C;
localparam logic [5:0] CSR_POSTOP_1             = 6'h0D;
localparam logic [5:0] CSR_POSTOP_2             = 6'h0E;
localparam logic [5:0] CSR_POSTOP_3             = 6'h0F;
localparam logic [5:0] CSR_EXT_AXI_ATTR         = 6'h10;
localparam logic [5:0] CSR_WGT_DEQUANT          = 6'h11;
localparam logic [5:0] CSR_KV_PARAM             = 6'h12;
localparam logic [5:0] CSR_KV_PAGE              = 6'h13;
localparam logic [5:0] CSR_TMA_LD_STRIDE        = 6'h18;
localparam logic [5:0] CSR_TMA_LD_SHAPE         = 6'h19;
localparam logic [5:0] CSR_TMA_LD_ATTR          = 6'h1A;
localparam logic [5:0] CSR_TMA_LD_AUX0          = 6'h1B;
localparam logic [5:0] CSR_TMA_LD_AUX1          = 6'h1C;
localparam logic [5:0] CSR_TMA_LD_AUX2          = 6'h1D;
localparam logic [5:0] CSR_TMA_ST_STRIDE        = 6'h20;
localparam logic [5:0] CSR_TMA_ST_SHAPE         = 6'h21;
localparam logic [5:0] CSR_TMA_ST_ATTR          = 6'h22;
localparam logic [5:0] CSR_MXU_SHAPE            = 6'h28;
localparam logic [5:0] CSR_PPU_ATTR             = 6'h29;
localparam logic [5:0] CSR_VEC_SHAPE            = 6'h30;
localparam logic [5:0] CSR_IM2COL_FMAP          = 6'h1B;
localparam logic [5:0] CSR_RESIZE_SHAPE         = 6'h1B;
localparam logic [5:0] CSR_IM2COL_KERNEL        = 6'h1C;
localparam logic [5:0] CSR_RESIZE_CTRL          = 6'h1C;
localparam logic [5:0] CSR_IM2COL_TILE          = 6'h1D;

// 39 Instruction Opcodes (OPCODE[59:54])
localparam logic [5:0] NPU_OP_NOP                = 6'h00; // class=4'h0 phase=P1
localparam logic [5:0] NPU_OP_SET_EVENT          = 6'h04; // class=4'h0 phase=P1
localparam logic [5:0] NPU_OP_WAIT_EVENT         = 6'h05; // class=4'h0 phase=P1
localparam logic [5:0] NPU_OP_BARRIER            = 6'h06; // class=4'h0 phase=P3
localparam logic [5:0] NPU_OP_HALT               = 6'h3F; // class=4'h0 phase=P1
localparam logic [5:0] NPU_OP_LOOP_BEGIN         = 6'h00; // class=4'h1 phase=P1
localparam logic [5:0] NPU_OP_LOOP_END           = 6'h01; // class=4'h1 phase=P1
localparam logic [5:0] NPU_OP_AGU_INIT           = 6'h02; // class=4'h1 phase=P1
localparam logic [5:0] NPU_OP_AGU_STEP           = 6'h03; // class=4'h1 phase=P1
localparam logic [5:0] NPU_OP_CFG_SETI           = 6'h00; // class=4'h2 phase=P1
localparam logic [5:0] NPU_OP_CFG_SET            = 6'h01; // class=4'h2 phase=P2
localparam logic [5:0] NPU_OP_MOVI               = 6'h02; // class=4'h2 phase=P1
localparam logic [5:0] NPU_OP_TMA_LOAD_2D        = 6'h00; // class=4'h4 phase=P1
localparam logic [5:0] NPU_OP_TMA_LOAD_IM2COL    = 6'h01; // class=4'h4 phase=P2
localparam logic [5:0] NPU_OP_TMA_RESIZE         = 6'h02; // class=4'h4 phase=P2
localparam logic [5:0] NPU_OP_TMA_GATHER         = 6'h20; // class=4'h4 phase=P3
localparam logic [5:0] NPU_OP_TMA_STORE_2D       = 6'h00; // class=4'h5 phase=P1
localparam logic [5:0] NPU_OP_TMA_KV_APPEND      = 6'h01; // class=4'h5 phase=P2
localparam logic [5:0] NPU_OP_TMA_COPY_L1        = 6'h02; // class=4'h5 phase=P1
localparam logic [5:0] NPU_OP_TMA_TRANSPOSE      = 6'h03; // class=4'h5 phase=P2
localparam logic [5:0] NPU_OP_TMA_SCATTER        = 6'h20; // class=4'h5 phase=P3
localparam logic [5:0] NPU_OP_MXU_GEMM           = 6'h00; // class=4'h6 phase=P1
localparam logic [5:0] NPU_OP_PPU_STORE          = 6'h00; // class=4'h7 phase=P1
localparam logic [5:0] NPU_OP_ACC_RESCALE        = 6'h01; // class=4'h7 phase=P2
localparam logic [5:0] NPU_OP_VEC_ADD            = 6'h00; // class=4'h8 phase=P1
localparam logic [5:0] NPU_OP_VEC_SUB            = 6'h01; // class=4'h8 phase=P1
localparam logic [5:0] NPU_OP_VEC_MUL            = 6'h02; // class=4'h8 phase=P1
localparam logic [5:0] NPU_OP_VEC_FMA            = 6'h03; // class=4'h8 phase=P1
localparam logic [5:0] NPU_OP_VEC_MAX            = 6'h04; // class=4'h8 phase=P1
localparam logic [5:0] NPU_OP_VEC_MIN            = 6'h05; // class=4'h8 phase=P2
localparam logic [5:0] NPU_OP_VEC_ABS            = 6'h06; // class=4'h8 phase=P2
localparam logic [5:0] NPU_OP_VEC_CMP            = 6'h07; // class=4'h8 phase=P2
localparam logic [5:0] NPU_OP_VEC_SEL            = 6'h08; // class=4'h8 phase=P2
localparam logic [5:0] NPU_OP_VEC_CAST           = 6'h09; // class=4'h8 phase=P1
localparam logic [5:0] NPU_OP_VEC_QUANT          = 6'h0A; // class=4'h8 phase=P2
localparam logic [5:0] NPU_OP_VEC_PERM           = 6'h0B; // class=4'h8 phase=P2
localparam logic [5:0] NPU_OP_VEC_REDUCE         = 6'h00; // class=4'h9 phase=P1
localparam logic [5:0] NPU_OP_VEC_TOPK           = 6'h20; // class=4'h9 phase=P3
localparam logic [5:0] NPU_OP_VEC_SFU            = 6'h08; // class=4'h9 phase=P1

`endif // NPU_ISA_V1_SVH
