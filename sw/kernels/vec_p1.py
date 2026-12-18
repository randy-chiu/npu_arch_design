"""Standalone P1 Vector Micro-Kernels: BiasAddInt8Kernel, ReluInt8Kernel, ResidualAddInt8Kernel."""
from __future__ import annotations

from typing import List

from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.schedule_ir import TileSpec

from .base import (
    L1_LINE_BYTES,
    SCALAR_BASE,
    KernelExtraConfig,
    KernelOp,
    KernelValidationError,
    MicroKernelTemplate,
    agu_alias,
    agu_init_l1,
    agu_step,
    ceil_div,
    cfg_seti,
    loop_begin,
    loop_end,
    movi,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    pack_csr_vec_shape,
    set_event,
    tma_load_2d_lit,
    tma_store_2d_lit,
    vec_add,
    vec_max,
    wait_event,
)


def _check_vec_common(spec: TileSpec, cfg: KernelExtraConfig) -> int:
    row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)
    for req in ("a", "out"):
        if req not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", f"Missing required l1_bufs[{req!r}]")
        if spec.l1_bufs[req].line_count < cfg.m_valid * row_stride:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs[{req!r}] has {spec.l1_bufs[req].line_count} < {cfg.m_valid * row_stride} lines",
            )
    if not cfg.a_in_l1 and "a" not in spec.ext_base_ids:
        raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['a']")
    if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
        raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['out']")
    if cfg.out_to_ddr and "vec_to_st" not in cfg.events:
        raise KernelValidationError("E_KRN_EVENT_INVALID", "out_to_ddr=True requires event 'vec_to_st'")
    return row_stride


class BiasAddInt8Kernel(MicroKernelTemplate):
    """Standalone 1D Bias broadcast across M rows: Out[m, n] = sat_i8(X[m, n] + Bias[n])."""

    op_kind = "bias_add_int8"

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        row_stride = _check_vec_common(spec, cfg)
        if "bias" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "bias_add_int8 requires l1_bufs['bias']")
        if spec.l1_bufs["bias"].line_count < row_stride:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['bias'] has {spec.l1_bufs['bias'].line_count} < {row_stride} lines",
            )
        if not cfg.bias_in_l1 and "bias" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['bias']")
        if (not cfg.a_in_l1 or not cfg.bias_in_l1) and "tma_to_vec" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "TMA load requires event 'tma_to_vec'")
        if cfg.m_valid > 1 and len(spec.agu_slots) < 2:
            raise KernelValidationError(
                "E_KRN_AGU_INVALID", f"bias_add_int8 with m_valid={cfg.m_valid} > 1 requires >= 2 AGU slots"
            )
        if not (0 <= cfg.vec_loop_lvl <= 3):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"vec_loop_lvl={cfg.vec_loop_lvl} out of 0..3")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        cfg = self.validate(spec)
        ops: List[KernelOp] = []
        row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)
        loaded = False

        if not cfg.a_in_l1:
            ext_stride_a = cfg.ext_strides_b.get("a", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD X INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "LD X shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_a, row_stride), "LD X stride"))
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["a"], spec.l1_bufs["a"].base_line, cfg.ext_offsets.get("a", 0), zero_pad_en=1, comment="Load X")
            )
            loaded = True

        if not cfg.bias_in_l1:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD Bias INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(1, cfg.n_valid, 0), "LD Bias shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(cfg.n_valid, row_stride), "LD Bias stride"))
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["bias"], spec.l1_bufs["bias"].base_line, cfg.ext_offsets.get("bias", 0), zero_pad_en=1, comment="Load Bias")
            )
            loaded = True

        if loaded:
            e_t2v = cfg.events["tma_to_vec"]
            ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "Bias inputs loaded"))
            ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait load"))

        ops.append(
            cfg_seti(
                CsrId.CSR_VEC_SHAPE,
                pack_csr_vec_shape(rows=1, vec_len=cfg.n_valid, row_stride_lines=row_stride, row_bcast_en=0),
                f"VEC bias 1x{cfg.n_valid}",
            )
        )
        bias_base = spec.l1_bufs["bias"].base_line
        if cfg.m_valid == 1:
            ops.append(
                vec_add(
                    spec.l1_bufs["out"].base_line,
                    spec.l1_bufs["a"].base_line,
                    bias_base,
                    dtype=DType.INT8,
                    src1_scalar=0,
                    sat_en=1,
                    comment="BiasAdd single row",
                )
            )
        else:
            lvl = cfg.vec_loop_lvl
            s_x, s_y = spec.agu_slots[0], spec.agu_slots[1]
            ops.append(agu_init_l1(s_x, spec.l1_bufs["a"].base_line, comment="AGU bias X"))
            ops.append(agu_init_l1(s_y, spec.l1_bufs["out"].base_line, comment="AGU bias Y"))
            ops.append(agu_step(s_x, lvl, row_stride, comment="STEP X"))
            ops.append(agu_step(s_y, lvl, row_stride, comment="STEP Y"))
            ops.append(loop_begin(lvl, cfg.m_valid, end_pc_off=2, comment=f"Bias row loop x{cfg.m_valid}"))
            ops.append(
                vec_add(
                    agu_alias(s_y),
                    agu_alias(s_x),
                    bias_base,
                    dtype=DType.INT8,
                    src1_scalar=0,
                    sat_en=1,
                    comment="BiasAdd row",
                )
            )
            ops.append(loop_end(lvl, agu_update_mask=(1 << s_x) | (1 << s_y), comment="Bias loop end"))

        if cfg.out_to_ddr:
            e_v2s = cfg.events["vec_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid)
            ops.append(set_event(PipeId.VEC, 1 << e_v2s, "VEC bias done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_v2s, consume=1, comment="ST wait VEC"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "ST INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, row_stride), "ST stride"))
            ops.append(
                tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), spec.l1_bufs["out"].base_line, comment="Store Out")
            )
        return ops


class ReluInt8Kernel(MicroKernelTemplate):
    """Standalone quantized ReLU: Out[m, n] = max(X[m, n], relu_zp)."""

    op_kind = "relu_int8"

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        _check_vec_common(spec, cfg)
        if not cfg.a_in_l1 and "tma_to_vec" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "TMA load requires event 'tma_to_vec'")
        if not (-128 <= cfg.relu_zp <= 127):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"relu_zp={cfg.relu_zp} out of [-128, 127]")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        cfg = self.validate(spec)
        ops: List[KernelOp] = []
        row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)

        if not cfg.a_in_l1:
            e_t2v = cfg.events["tma_to_vec"]
            ext_stride_a = cfg.ext_strides_b.get("a", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD X INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "LD X shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_a, row_stride), "LD X stride"))
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["a"], spec.l1_bufs["a"].base_line, cfg.ext_offsets.get("a", 0), zero_pad_en=1, comment="Load X")
            )
            ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "ReLU input loaded"))
            ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait load"))

        if cfg.relu_zp == 0:
            sreg_zp = SCALAR_BASE  # S0 = hardwired ZERO
        else:
            sreg_zp = SCALAR_BASE + 4  # S4
            ops.append(movi(sreg_zp, cfg.relu_zp & 0xFFFF_FFFF, is_fp16_low=0, comment=f"S4 = relu_zp({cfg.relu_zp})"))

        ops.append(
            cfg_seti(
                CsrId.CSR_VEC_SHAPE,
                pack_csr_vec_shape(rows=cfg.m_valid, vec_len=cfg.n_valid, row_stride_lines=row_stride, row_bcast_en=0),
                f"VEC ReLU {cfg.m_valid}x{cfg.n_valid}",
            )
        )
        ops.append(
            vec_max(
                spec.l1_bufs["out"].base_line,
                spec.l1_bufs["a"].base_line,
                sreg_zp,
                dtype=DType.INT8,
                src1_scalar=1,
                comment="ReLU VEC_MAX",
            )
        )

        if cfg.out_to_ddr:
            e_v2s = cfg.events["vec_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid)
            ops.append(set_event(PipeId.VEC, 1 << e_v2s, "VEC ReLU done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_v2s, consume=1, comment="ST wait VEC"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "ST INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, row_stride), "ST stride"))
            ops.append(
                tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), spec.l1_bufs["out"].base_line, comment="Store Out")
            )
        return ops


class ResidualAddInt8Kernel(MicroKernelTemplate):
    """Standalone saturating elementwise INT8 Residual Add: Out = sat_i8(A + Res)."""

    op_kind = "residual_add_int8"

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        row_stride = _check_vec_common(spec, cfg)
        if "res" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "residual_add_int8 requires l1_bufs['res']")
        if spec.l1_bufs["res"].line_count < cfg.m_valid * row_stride:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['res'] has {spec.l1_bufs['res'].line_count} < {cfg.m_valid * row_stride} lines",
            )
        if not cfg.res_in_l1 and "res" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['res']")
        if (not cfg.a_in_l1 or not cfg.res_in_l1) and "tma_to_vec" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "TMA load requires event 'tma_to_vec'")

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        cfg = self.validate(spec)
        ops: List[KernelOp] = []
        row_stride = ceil_div(cfg.n_valid, L1_LINE_BYTES)
        loaded = False

        if not cfg.a_in_l1:
            ext_stride_a = cfg.ext_strides_b.get("a", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD A INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "LD A shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_a, row_stride), "LD A stride"))
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["a"], spec.l1_bufs["a"].base_line, cfg.ext_offsets.get("a", 0), zero_pad_en=1, comment="Load A")
            )
            loaded = True

        if not cfg.res_in_l1:
            ext_stride_res = cfg.ext_strides_b.get("res", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD Res INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "LD Res shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_res, row_stride), "LD Res stride"))
            ops.append(
                tma_load_2d_lit(spec.ext_base_ids["res"], spec.l1_bufs["res"].base_line, cfg.ext_offsets.get("res", 0), zero_pad_en=1, comment="Load Res")
            )
            loaded = True

        if loaded:
            e_t2v = cfg.events["tma_to_vec"]
            ops.append(set_event(PipeId.TMA_LD, 1 << e_t2v, "Res inputs loaded"))
            ops.append(wait_event(PipeId.VEC, 1 << e_t2v, consume=1, comment="VEC wait load"))

        ops.append(
            cfg_seti(
                CsrId.CSR_VEC_SHAPE,
                pack_csr_vec_shape(rows=cfg.m_valid, vec_len=cfg.n_valid, row_stride_lines=row_stride, row_bcast_en=0),
                f"VEC ResAdd {cfg.m_valid}x{cfg.n_valid}",
            )
        )
        ops.append(
            vec_add(
                spec.l1_bufs["out"].base_line,
                spec.l1_bufs["a"].base_line,
                spec.l1_bufs["res"].base_line,
                dtype=DType.INT8,
                src1_scalar=0,
                sat_en=1,
                comment="Residual VEC_ADD",
            )
        )

        if cfg.out_to_ddr:
            e_v2s = cfg.events["vec_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid)
            ops.append(set_event(PipeId.VEC, 1 << e_v2s, "VEC ResAdd done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_v2s, consume=1, comment="ST wait VEC"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "ST INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, row_stride), "ST stride"))
            ops.append(
                tma_store_2d_lit(spec.ext_base_ids["out"], cfg.ext_offsets.get("out", 0), spec.l1_bufs["out"].base_line, comment="Store Out")
            )
        return ops
