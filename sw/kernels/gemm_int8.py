"""GemmInt8Kernel (op_kind='gemm_int8') — P1 INT8 GEMM + fused PPU_STORE Bias/Requant/Act/ResAdd."""
from __future__ import annotations

from typing import List

from sw.compiler.ir.npu_isa_v1 import CsrId, DType, PipeId
from sw.compiler.ir.schedule_ir import TileSpec

from .base import (
    ACC_BANK0_BASE,
    ACC_BANK1_BASE,
    K0,
    L1_LINE_BYTES,
    M0,
    N0,
    KernelExtraConfig,
    KernelOp,
    KernelValidationError,
    MicroKernelTemplate,
    agu_alias,
    agu_init_ext,
    agu_init_l1,
    agu_step,
    ceil_div,
    cfg_seti,
    loop_begin,
    loop_end,
    mxu_gemm,
    pack_csr_mxu_shape,
    pack_csr_postop,
    pack_csr_ppu_attr,
    pack_csr_quant,
    pack_csr_tma_ld_attr,
    pack_csr_tma_shape,
    pack_csr_tma_st_attr,
    pack_csr_tma_stride,
    ppu_store,
    set_event,
    tma_load_2d_agu,
    tma_load_2d_lit,
    tma_store_2d_lit,
    wait_event,
)


class GemmInt8Kernel(MicroKernelTemplate):
    op_kind = "gemm_int8"

    def _validate_specific(self, spec: TileSpec, cfg: KernelExtraConfig) -> None:
        if cfg.a_in_l1 and spec.k_chunks != 1:
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID", f"a_in_l1=True requires k_chunks==1, got {spec.k_chunks}"
            )
        if cfg.b_in_l1 and spec.k_chunks != 1:
            raise KernelValidationError(
                "E_KRN_SHAPE_INVALID", f"b_in_l1=True requires k_chunks==1, got {spec.k_chunks}"
            )
        if spec.gemv_fold_en:
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR", "gemv_fold_en=True is P2 only (traps in Iter-1 P1)"
            )
        if spec.quant_slot not in (0, 1, 2, 3) or spec.postop_slot not in (0, 1, 2, 3):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"quant_slot={spec.quant_slot} or postop_slot={spec.postop_slot} out of 0..3",
            )
        q = cfg.quant_cfg
        p = cfg.postop_cfg
        if q.scale_is_fp16 != 0:
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", "Iter-1 requires scale_is_fp16 == 0")
        if q.gran not in (0, 1):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"Iter-1 quant gran must be 0 or 1, got {q.gran}")
        if not (0 <= q.shift_amt <= 47):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"shift_amt={q.shift_amt} out of 0..47")
        if p.res_add_en != int(spec.res_add_en):
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"postop_cfg.res_add_en={p.res_add_en} mismatches TileSpec.res_add_en={spec.res_add_en}",
            )
        if p.round_mode not in (0, 1):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"Iter-1 round_mode must be 0(RNE) or 1(RTZ), got {p.round_mode}")
        if p.act_type not in (0, 1, 2, 3):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"act_type={p.act_type} out of 0..3")
        if p.clamp_min > p.clamp_max:
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR", f"clamp_min={p.clamp_min} > clamp_max={p.clamp_max}"
            )
        if not (0 <= cfg.k_loop_lvl <= 3):
            raise KernelValidationError("E_KRN_CSR_RANGE_ERR", f"k_loop_lvl={cfg.k_loop_lvl} out of 0..3")

        # Required L1 buffers
        for req in ("a", "b", "out"):
            if req not in spec.l1_bufs:
                raise KernelValidationError("E_KRN_BUF_MISSING", f"Missing required l1_bufs[{req!r}]")
        if spec.bias_en and "bias" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "bias_en=True requires l1_bufs['bias']")
        if spec.res_add_en and "res" not in spec.l1_bufs:
            raise KernelValidationError("E_KRN_BUF_MISSING", "res_add_en=True requires l1_bufs['res']")
        if q.gran == 1:
            if "scale" not in spec.l1_bufs or "zp" not in spec.l1_bufs:
                raise KernelValidationError(
                    "E_KRN_BUF_MISSING", "Per-Channel quant (gran=1) requires l1_bufs['scale'] and l1_bufs['zp']"
                )

        # Canonical L1 size checks
        m_tiles = ceil_div(spec.m_tile, M0)
        n_tiles = ceil_div(spec.n_tile, N0)
        k_tiles = ceil_div(spec.k_tile, K0)
        a_l1_stride = ceil_div(k_tiles * K0, L1_LINE_BYTES)
        out_l1_stride = ceil_div(n_tiles * N0, L1_LINE_BYTES)

        min_a = m_tiles * M0 * a_l1_stride
        min_b = k_tiles * n_tiles * 4
        min_out = m_tiles * M0 * out_l1_stride
        if spec.l1_bufs["a"].line_count < min_a:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT", f"l1_bufs['a'] has {spec.l1_bufs['a'].line_count} < {min_a} lines"
            )
        if spec.l1_bufs["b"].line_count < min_b:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT", f"l1_bufs['b'] has {spec.l1_bufs['b'].line_count} < {min_b} lines"
            )
        if spec.l1_bufs["out"].line_count < min_out:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT", f"l1_bufs['out'] has {spec.l1_bufs['out'].line_count} < {min_out} lines"
            )
        if spec.bias_en and spec.l1_bufs["bias"].line_count < 2 * n_tiles:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['bias'] has {spec.l1_bufs['bias'].line_count} < {2 * n_tiles} lines",
            )
        if spec.res_add_en and spec.l1_bufs["res"].line_count < min_out:
            raise KernelValidationError(
                "E_KRN_L1_SIZE_SHORT",
                f"l1_bufs['res'] has {spec.l1_bufs['res'].line_count} < {min_out} lines",
            )
        if q.gran == 1:
            if spec.l1_bufs["scale"].line_count < n_tiles or spec.l1_bufs["zp"].line_count < n_tiles:
                raise KernelValidationError(
                    "E_KRN_L1_SIZE_SHORT", f"Per-channel scale/zp need >= {n_tiles} lines each"
                )

        # Double-buffering requirement
        if spec.k_chunks >= 2:
            if spec.l1_bufs["b"].pp_xor == 0:
                raise KernelValidationError("E_KRN_PP_REQUIRED", "k_chunks >= 2 requires pp_xor > 0 for b")
            if not cfg.a_in_l1 and spec.l1_bufs["a"].pp_xor == 0:
                raise KernelValidationError("E_KRN_PP_REQUIRED", "k_chunks >= 2 requires pp_xor > 0 for a")

        # Required external bases
        if not cfg.a_in_l1 and "a" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['a']")
        if not cfg.b_in_l1 and "b" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['b']")
        if cfg.out_to_ddr and "out" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['out']")
        if spec.bias_en and not cfg.bias_in_l1 and "bias" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['bias']")
        if spec.res_add_en and not cfg.res_in_l1 and "res" not in spec.ext_base_ids:
            raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['res']")
        if q.gran == 1 and not cfg.quant_l1_loaded:
            if "scale" not in spec.ext_base_ids or "zp" not in spec.ext_base_ids:
                raise KernelValidationError("E_KRN_EXT_BASE_INVALID", "Missing ext_base_ids['scale'/'zp']")

        # Required events
        for req_e in ("tma_to_mxu", "mxu_to_ppu"):
            if req_e not in cfg.events:
                raise KernelValidationError("E_KRN_EVENT_INVALID", f"Missing event {req_e!r}")
        if spec.k_chunks >= 3 and "mxu_to_tma" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "k_chunks >= 3 requires event 'mxu_to_tma'")
        if cfg.out_to_ddr and "ppu_to_st" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "out_to_ddr=True requires event 'ppu_to_st'")
        needs_aux_load = (
            (spec.bias_en and not cfg.bias_in_l1)
            or (spec.res_add_en and not cfg.res_in_l1)
            or (q.gran == 1 and not cfg.quant_l1_loaded)
        )
        if needs_aux_load and "tma_to_ppu" not in cfg.events:
            raise KernelValidationError("E_KRN_EVENT_INVALID", "Aux L1 load requires event 'tma_to_ppu'")

        # Required AGU slots for k_chunks >= 3
        if spec.k_chunks >= 3 and len(spec.agu_slots) < 6:
            raise KernelValidationError(
                "E_KRN_AGU_INVALID", f"k_chunks >= 3 requires >= 6 AGU slots, got {len(spec.agu_slots)}"
            )

    def emit(self, spec: TileSpec) -> List[KernelOp]:
        cfg = self.validate(spec)
        ops: List[KernelOp] = []

        m_tiles = ceil_div(spec.m_tile, M0)
        n_tiles = ceil_div(spec.n_tile, N0)
        k_tiles = ceil_div(spec.k_tile, K0)
        a_l1_stride = ceil_div(k_tiles * K0, L1_LINE_BYTES)
        out_l1_stride = ceil_div(n_tiles * N0, L1_LINE_BYTES)
        acc_addr = ACC_BANK0_BASE if spec.acc_bank_id == 0 else ACC_BANK1_BASE

        # Step 1: Static CSR setup (G1/G3/G5; never G0)
        ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "TMA_LD INT8"))
        ops.append(
            cfg_seti(
                CsrId.CSR_MXU_SHAPE,
                pack_csr_mxu_shape(m_tiles, n_tiles, k_tiles, DType.INT8, gemv_fold=0, sparse=0),
                f"MXU {m_tiles}x{n_tiles}x{k_tiles}",
            )
        )
        ops.append(
            cfg_seti(
                CsrId.CSR_QUANT_0 + spec.quant_slot,
                pack_csr_quant(cfg.quant_cfg),
                f"QUANT[{spec.quant_slot}]",
            )
        )
        ops.append(
            cfg_seti(
                CsrId.CSR_POSTOP_0 + spec.postop_slot,
                pack_csr_postop(cfg.postop_cfg),
                f"POSTOP[{spec.postop_slot}]",
            )
        )
        res_l1 = spec.l1_bufs["res"].base_line if spec.res_add_en else 0
        ops.append(
            cfg_seti(
                CsrId.CSR_PPU_ATTR,
                pack_csr_ppu_attr(
                    res_l1_addr=res_l1,
                    dst_stride=out_l1_stride,
                    res_dtype=DType.INT8,
                    postop_id=spec.postop_slot,
                    quant_id=spec.quant_slot,
                ),
                "PPU_ATTR",
            )
        )

        ext_off_a0 = cfg.ext_offsets.get("a", 0)
        ext_off_b0 = cfg.ext_offsets.get("b", 0)
        ext_stride_a = cfg.ext_strides_b.get("a", spec.k_tile * spec.k_chunks)

        def emit_load_ab_literal(dst_a: int, dst_b: int, off_a: int, off_b: int, k_valid_b: int) -> None:
            if not cfg.a_in_l1:
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_SHAPE,
                        pack_csr_tma_shape(cfg.m_valid, k_valid_b, cfg.act_zp & 0xFF),
                        f"LD_A shape {cfg.m_valid}x{k_valid_b}",
                    )
                )
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_STRIDE,
                        pack_csr_tma_stride(ext_stride_a, a_l1_stride),
                        f"LD_A stride ext={ext_stride_a} l1={a_l1_stride}",
                    )
                )
                ops.append(
                    tma_load_2d_lit(spec.ext_base_ids["a"], dst_a, off_a, zero_pad_en=1, comment="Load A")
                )
            if not cfg.b_in_l1:
                ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_SHAPE,
                        pack_csr_tma_shape(k_tiles * n_tiles, 128, 0),
                        f"LD_B fractal {k_tiles*n_tiles}x128B",
                    )
                )
                ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4), "LD_B stride"))
                ops.append(
                    tma_load_2d_lit(spec.ext_base_ids["b"], dst_b, off_b, zero_pad_en=0, comment="Load B")
                )

        # Step 2: 3-branch K-dimension double-buffered loop
        a_ping = spec.l1_bufs["a"].base_line
        b_ping = spec.l1_bufs["b"].base_line
        e_raw = cfg.events["tma_to_mxu"]
        e_m2p = cfg.events["mxu_to_ppu"]

        if spec.k_chunks == 1:
            emit_load_ab_literal(a_ping, b_ping, ext_off_a0, ext_off_b0, cfg.k_last_valid)
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C0"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait C0"))
            ops.append(mxu_gemm(acc_addr, a_ping, b_ping, DType.INT8, acc_en=0, wgt_same_as_act=1, comment="GEMM C0"))
            ops.append(set_event(PipeId.MXU, 1 << e_m2p, "MXU done"))

        elif spec.k_chunks == 2:
            a_pong = a_ping ^ spec.l1_bufs["a"].pp_xor
            b_pong = b_ping ^ spec.l1_bufs["b"].pp_xor
            emit_load_ab_literal(a_ping, b_ping, ext_off_a0, ext_off_b0, spec.k_tile)
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C0"))
            emit_load_ab_literal(
                a_pong,
                b_pong,
                ext_off_a0 + cfg.k_step_ext_a_b,
                ext_off_b0 + cfg.k_step_ext_b_b,
                cfg.k_last_valid,
            )
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C1"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait C0"))
            ops.append(mxu_gemm(acc_addr, a_ping, b_ping, DType.INT8, acc_en=0, wgt_same_as_act=1, comment="GEMM C0"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait C1"))
            ops.append(mxu_gemm(acc_addr, a_pong, b_pong, DType.INT8, acc_en=1, wgt_same_as_act=1, comment="GEMM C1"))
            ops.append(set_event(PipeId.MXU, 1 << e_m2p, "MXU done"))

        else:  # spec.k_chunks >= 3
            e_war = cfg.events["mxu_to_tma"]
            a_pong = a_ping ^ spec.l1_bufs["a"].pp_xor
            b_pong = b_ping ^ spec.l1_bufs["b"].pp_xor
            lvl = cfg.k_loop_lvl
            s_ald, s_amx, s_bld, s_bmx, s_ea, s_eb = spec.agu_slots[:6]
            has_k_tail = cfg.k_last_valid < spec.k_tile
            steady_cnt = (spec.k_chunks - 3) if has_k_tail else (spec.k_chunks - 2)

            if steady_cnt > 0:
                ops.append(agu_init_l1(s_ald, a_ping, spec.l1_bufs["a"].pp_xor, pp_lvl_mask=1 << lvl, comment="AGU a_ld"))
                ops.append(agu_init_l1(s_amx, a_pong, spec.l1_bufs["a"].pp_xor, pp_lvl_mask=1 << lvl, comment="AGU a_mxu"))
                ops.append(agu_init_l1(s_bld, b_ping, spec.l1_bufs["b"].pp_xor, pp_lvl_mask=1 << lvl, comment="AGU b_ld"))
                ops.append(agu_init_l1(s_bmx, b_pong, spec.l1_bufs["b"].pp_xor, pp_lvl_mask=1 << lvl, comment="AGU b_mxu"))
                ops.append(agu_init_ext(s_ea, ext_off_a0 + 2 * cfg.k_step_ext_a_b, comment="AGU ext_a"))
                ops.append(agu_init_ext(s_eb, ext_off_b0 + 2 * cfg.k_step_ext_b_b, comment="AGU ext_b"))
                # Explicit zero steps for L1 ping/pong slots: never rely on AGU_INIT clearing stale steps
                for s_l1 in (s_ald, s_amx, s_bld, s_bmx):
                    ops.append(agu_step(s_l1, lvl, 0, comment="STEP l1 pp = 0"))
                ops.append(agu_step(s_ea, lvl, cfg.k_step_ext_a_b, comment="STEP ext_a"))
                ops.append(agu_step(s_eb, lvl, cfg.k_step_ext_b_b, comment="STEP ext_b"))
                agu_mask = (1 << s_ald) | (1 << s_amx) | (1 << s_bld) | (1 << s_bmx) | (1 << s_ea) | (1 << s_eb)

            # Prologue: Load C0 -> Ping, Load C1 -> Pong, MXU C0 (acc=0) + WAR
            emit_load_ab_literal(a_ping, b_ping, ext_off_a0, ext_off_b0, spec.k_tile)
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C0"))
            emit_load_ab_literal(
                a_pong,
                b_pong,
                ext_off_a0 + cfg.k_step_ext_a_b,
                ext_off_b0 + cfg.k_step_ext_b_b,
                spec.k_tile,
            )
            ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW C1"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait C0"))
            ops.append(mxu_gemm(acc_addr, a_ping, b_ping, DType.INT8, acc_en=0, wgt_same_as_act=1, comment="GEMM C0"))
            ops.append(set_event(PipeId.MXU, 1 << e_war, "WAR C0"))

            # Steady hardware loop
            if steady_cnt > 0:
                body_ops: List[KernelOp] = []
                body_ops.append(wait_event(PipeId.TMA_LD, 1 << e_war, consume=1, comment="Wait WAR"))
                if not cfg.a_in_l1:
                    body_ops.append(
                        cfg_seti(
                            CsrId.CSR_TMA_LD_SHAPE,
                            pack_csr_tma_shape(cfg.m_valid, spec.k_tile, cfg.act_zp & 0xFF),
                            "Steady LD_A shape",
                        )
                    )
                    body_ops.append(
                        cfg_seti(
                            CsrId.CSR_TMA_LD_STRIDE,
                            pack_csr_tma_stride(ext_stride_a, a_l1_stride),
                            "Steady LD_A stride",
                        )
                    )
                    body_ops.append(
                        tma_load_2d_agu(spec.ext_base_ids["a"], agu_alias(s_ald), agu_alias(s_ea), zero_pad_en=1, comment="Steady Load A")
                    )
                body_ops.append(
                    cfg_seti(
                        CsrId.CSR_TMA_LD_SHAPE,
                        pack_csr_tma_shape(k_tiles * n_tiles, 128, 0),
                        "Steady LD_B shape",
                    )
                )
                body_ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(128, 4), "Steady LD_B stride"))
                body_ops.append(
                    tma_load_2d_agu(spec.ext_base_ids["b"], agu_alias(s_bld), agu_alias(s_eb), zero_pad_en=0, comment="Steady Load B")
                )
                body_ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "Steady RAW"))
                body_ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Steady Wait RAW"))
                body_ops.append(
                    mxu_gemm(acc_addr, agu_alias(s_amx), agu_alias(s_bmx), DType.INT8, acc_en=1, wgt_same_as_act=1, comment="Steady GEMM")
                )
                body_ops.append(set_event(PipeId.MXU, 1 << e_war, "Steady WAR"))
                ops.append(loop_begin(lvl, steady_cnt, end_pc_off=len(body_ops) + 1, comment=f"K-loop x{steady_cnt}"))
                ops.extend(body_ops)
                ops.append(loop_end(lvl, agu_update_mask=agu_mask, comment="K-loop end"))

            # Peeled K-tail chunk (prevents DDR over-read on unaligned K)
            if has_k_tail:
                last_idx = spec.k_chunks - 1
                ld_a_tail = a_ping if (last_idx % 2 == 0) else a_pong
                ld_b_tail = b_ping if (last_idx % 2 == 0) else b_pong
                mx_a_prev = a_ping if ((last_idx - 1) % 2 == 0) else a_pong
                mx_b_prev = b_ping if ((last_idx - 1) % 2 == 0) else b_pong
                ops.append(wait_event(PipeId.TMA_LD, 1 << e_war, consume=1, comment="Wait WAR before K-tail"))
                emit_load_ab_literal(
                    ld_a_tail,
                    ld_b_tail,
                    ext_off_a0 + last_idx * cfg.k_step_ext_a_b,
                    ext_off_b0 + last_idx * cfg.k_step_ext_b_b,
                    cfg.k_last_valid,
                )
                ops.append(set_event(PipeId.TMA_LD, 1 << e_raw, "RAW K-tail"))
                ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait prev before K-tail"))
                ops.append(mxu_gemm(acc_addr, mx_a_prev, mx_b_prev, DType.INT8, acc_en=1, wgt_same_as_act=1, comment="GEMM prev"))
                ops.append(set_event(PipeId.MXU, 1 << e_war, "WAR prev"))

            # Epilogue: Drain residual WAR + final MXU chunk
            last_a = a_ping if ((spec.k_chunks - 1) % 2 == 0) else a_pong
            last_b = b_ping if ((spec.k_chunks - 1) % 2 == 0) else b_pong
            ops.append(wait_event(PipeId.TMA_LD, 1 << e_war, consume=1, comment="Drain residual WAR"))
            ops.append(wait_event(PipeId.MXU, 1 << e_raw, consume=1, comment="Wait final RAW"))
            ops.append(mxu_gemm(acc_addr, last_a, last_b, DType.INT8, acc_en=1, wgt_same_as_act=1, comment="GEMM final"))
            ops.append(set_event(PipeId.MXU, 1 << e_m2p, "MXU done"))

        # Step 3: Load PPU auxiliary tensors (Bias / Per-Ch Scale & ZP / Residual)
        aux_loaded = False
        if spec.bias_en and not cfg.bias_in_l1:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT32), "LD Bias INT32"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(n_tiles, 64, 0), "LD Bias shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(64, 2), "LD Bias stride"))
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["bias"],
                    spec.l1_bufs["bias"].base_line,
                    cfg.ext_offsets.get("bias", 0),
                    zero_pad_en=0,
                    comment="Load Bias",
                )
            )
            aux_loaded = True

        if cfg.quant_cfg.gran == 1 and not cfg.quant_l1_loaded:
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT16), "LD Scale/ZP"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(n_tiles, 32, 0), "LD Scale/ZP shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(32, 1), "LD Scale/ZP stride"))
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["scale"],
                    spec.l1_bufs["scale"].base_line,
                    cfg.ext_offsets.get("scale", 0),
                    zero_pad_en=0,
                    comment="Load PerCh Scale",
                )
            )
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["zp"],
                    spec.l1_bufs["zp"].base_line,
                    cfg.ext_offsets.get("zp", 0),
                    zero_pad_en=0,
                    comment="Load PerCh ZP",
                )
            )
            aux_loaded = True

        if spec.res_add_en and not cfg.res_in_l1:
            ext_stride_res = cfg.ext_strides_b.get("res", cfg.n_valid)
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_ATTR, pack_csr_tma_ld_attr(DType.INT8), "LD Res INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "LD Res shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_LD_STRIDE, pack_csr_tma_stride(ext_stride_res, out_l1_stride), "LD Res stride"))
            ops.append(
                tma_load_2d_lit(
                    spec.ext_base_ids["res"],
                    spec.l1_bufs["res"].base_line,
                    cfg.ext_offsets.get("res", 0),
                    zero_pad_en=1,
                    comment="Load Residual",
                )
            )
            aux_loaded = True

        if aux_loaded:
            e_aux = cfg.events["tma_to_ppu"]
            ops.append(set_event(PipeId.TMA_LD, 1 << e_aux, "Aux loaded"))
            ops.append(wait_event(PipeId.PPU, (1 << e_m2p) | (1 << e_aux), consume=1, comment="PPU wait MXU+Aux"))
        else:
            ops.append(wait_event(PipeId.PPU, 1 << e_m2p, consume=1, comment="PPU wait MXU"))

        # Step 4: PPU_STORE
        bias_l1 = spec.l1_bufs["bias"].base_line if spec.bias_en else 0
        ops.append(
            ppu_store(
                dst=spec.l1_bufs["out"].base_line,
                acc_src=acc_addr,
                bias_l1=bias_l1,
                out_dtype=DType.INT8,
                bias_en=int(spec.bias_en),
                acc_is_fp32=0,
                comment="PPU_STORE",
            )
        )

        # Step 5: Optional TMA_STORE_2D to DDR
        if cfg.out_to_ddr:
            e_p2s = cfg.events["ppu_to_st"]
            ext_stride_out = cfg.ext_strides_b.get("out", cfg.n_valid)
            ops.append(set_event(PipeId.PPU, 1 << e_p2s, "PPU done"))
            ops.append(wait_event(PipeId.TMA_ST, 1 << e_p2s, consume=1, comment="ST wait PPU"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_ATTR, pack_csr_tma_st_attr(DType.INT8), "ST INT8"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_SHAPE, pack_csr_tma_shape(cfg.m_valid, cfg.n_valid, 0), "ST shape"))
            ops.append(cfg_seti(CsrId.CSR_TMA_ST_STRIDE, pack_csr_tma_stride(ext_stride_out, out_l1_stride), "ST stride"))
            ops.append(
                tma_store_2d_lit(
                    spec.ext_base_ids["out"],
                    cfg.ext_offsets.get("out", 0),
                    spec.l1_bufs["out"].base_line,
                    comment="Store Out",
                )
            )

        return ops
