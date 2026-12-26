#!/usr/bin/env python3
"""Single-command automated kernel evaluation & OPT-EVAL-AI-LOOP harness (Seat 4.2).

Design-Doc: verif/docs/4.2_kernel_qa_lld.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §6.1, §6.2, §6.3, §6.4, §6.5, 附录 A, §4.6
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc, sw/common/shape_key.py, sw/kernels/tactic_cost_cache.py

Implements the complete Phase 2A-2 OPT-EVAL-AI-LOOP offline kernel evaluation loop:
  - Mode 1 (Single-Tactic): `--op <op> --shape <shape> --tactic-id <id>`
  - Mode 2 (Tournament): `--all-tactics` (or `--tactic-id all`) + `--tactic-module <py>`
    (alias `--tactic-file <py>`) in an isolated `TACTIC_REGISTRY.isolated_session()` with
    per-candidate fault isolation and deterministic `(ca_cycles, ddr_read_bytes, tactic_id)` ranking
  - Mode 3 (Cache Write): `--write-cache <path>` gated by the zero-compromise conditional
    conjunction admission gate and persisted atomically via `TacticCostCache.upsert_and_save_atomic()`
  - Read-Only `.npub` Mode: `--npub <path>` (strictly mutually exclusive with `--write-cache`, exit 2)
  - White-box `actionable_hints` engine aligned 1:1 with all 7 `bottleneck_class` enums and 6 `HINT_*` rules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sw.common.shape_key import (
    CANONICAL_OP_KINDS,
    canonical_op_kind,
    canonical_shape_key,
    compute_canonical_jsonc_sha256,
)
from sw.compiler.backend.codegen import assemble_ops, disassemble_u64
from sw.compiler.backend.csr_optimizer import optimize_csrs
from sw.compiler.backend.pipe_scheduler import schedule_tiles
from sw.compiler.backend.static_gate import verify_static_gates
from sw.compiler.backend.weight_packer import pack_fractal_weight_int8
from sw.compiler.ir.npu_isa_v1 import DType
from sw.compiler.ir.npu_sku_params import SKUS
from sw.compiler.ir.npub_format import unpack_npub
from sw.compiler.ir.op_contract import (
    KernelValidationError,
    TacticBudget,
    TacticEnv,
    TacticProposal,
    TensorShapeSpec,
)
from sw.compiler.ir.schedule_ir import L1Slice, TensorBinding, TileSpec
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.kernels.base import halt_op
from sw.kernels.registry import (
    TACTIC_REGISTRY,
    TacticPluginError,
    emit_kernel_segment,
    get_op_family,
)
from sw.kernels.tactic_cost_cache import (
    CACHE_SCHEMA_VERSION,
    VALID_BOTTLENECK_CLASSES,
    CalibratedTacticCost,
    TacticCostCache,
    TacticCostCacheError,
    get_default_isa_sha256,
    get_default_sku_sha256,
)
from verif.ca_model.npu_ca_model import (
    CA_PRESETS,
    CaModel,
    WorkloadMeta,
    get_timing_profile,
)
from verif.ca_model.roofline import compute_roofline, parse_shape_key
from verif.kernel_qa.fp64_golden import (
    build_lut256_table_fp64,
    ref_bias_add_int8,
    ref_concat_nhwc_exact,
    ref_conv2d_bn_int8_fp64,
    ref_dwconv_int8_fp64,
    ref_gemm_int8_fp64,
    ref_lut256_silu_fp64,
    ref_maxpool2d_exact,
    ref_relu_int8,
    ref_residual_add_int8,
    ref_resize_q16_exact,
)
from verif.pv_model.npu_pv_model import NPU_OK, PVModel, PvConfig, PvMemoryModel

EVAL_SCHEMA_VERSION = "1.0"
TAIL_SENTINEL_BYTE = 0xDE
TAIL_SENTINEL_LEN = 64

_CONCAT_KEY_RE = re.compile(
    r"^(?P<n>\d+)x(?P<h>\d+)x(?P<w>\d+)_c(?P<chs>\d+(?:\+\d+)+)_ax(?P<ax>\d+)(?:_dt=(?P<dt>[a-z0-9_]+))?$"
)
_VEC_KEY_RE = re.compile(r"^(?P<dims>\d+(?:x\d+){1,3})(?:_dt=(?P<dt>[a-z0-9_]+))?$")

_VALID_BACKENDS = ("pv", "rtl", "both")
_REQUIRED_PIPE_KEYS = ("tma_ld", "tma_st", "mxu", "ppu", "vec")


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _align_up(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _conv_out_dim(in_d: int, k: int, s: int, p0: int, p1: int, d: int = 1) -> int:
    out_d = (in_d + p0 + p1 - d * (k - 1) - 1) // s + 1
    if out_d <= 0:
        raise ValueError(f"Non-positive output dim={out_d} for in={in_d}, k={k}, s={s}, pads=({p0},{p1}), d={d}")
    return out_d


def _det_int(seed: int, idx: int, lo: int = -4, hi: int = 4) -> int:
    span = hi - lo + 1
    x = ((idx * 2654435761) ^ (seed * 2246822519) ^ (idx >> 3)) & 0xFFFFFFFF
    return lo + (x % span)


# =============================================================================
# 1. Canonical Op & Shape Parser (Single Source of Truth: sw/common/shape_key.py)
# =============================================================================


def parse_cli_shape_spec(op_kind: str, shape_arg: str) -> Tuple[str, str, Dict[str, Any]]:
    """Parse CLI `--op` and `--shape` into `(canonical_op, canonical_shape_key, params_dict)`."""
    op = canonical_op_kind(op_kind)
    if op not in CANONICAL_OP_KINDS:
        raise ValueError(f"Unsupported op_kind {op_kind!r} (canonical={op!r}); supported={CANONICAL_OP_KINDS}")

    s = shape_arg.strip()
    params: Dict[str, Any] = {}

    if "," in s:
        dims = [int(x.strip()) for x in s.split(",") if x.strip()]
        if op == "gemm_int8":
            if len(dims) != 3:
                raise ValueError(f"gemm_int8 comma shape requires M,K,N (3 ints), got {shape_arg!r}")
            params = {"M": dims[0], "K": dims[1], "N": dims[2]}
        elif op == "conv2d_int8":
            if len(dims) == 7:
                n, h, w, c, oc, kh, kw = dims
                params = {"N": n, "H": h, "W": w, "C": c, "OC": oc, "KH": kh, "KW": kw, "strides": (1, 1), "pads": (0, 0, 0, 0), "dilations": (1, 1)}
            elif len(dims) == 11:
                n, h, w, c, oc, kh, kw, sh, sw, ph, pw = dims
                params = {"N": n, "H": h, "W": w, "C": c, "OC": oc, "KH": kh, "KW": kw, "strides": (sh, sw), "pads": (ph, ph, pw, pw), "dilations": (1, 1)}
            else:
                raise ValueError(f"conv2d_int8 comma shape requires 7 or 11 ints, got {shape_arg!r}")
        elif op in ("dwconv_int8", "maxpool2d_int8"):
            if len(dims) == 6:
                n, h, w, c, kh, kw = dims
                params = {"N": n, "H": h, "W": w, "C": c, "KH": kh, "KW": kw, "strides": (1, 1), "pads": (0, 0, 0, 0), "dilations": (1, 1)}
            elif len(dims) == 10:
                n, h, w, c, kh, kw, sh, sw, ph, pw = dims
                params = {"N": n, "H": h, "W": w, "C": c, "KH": kh, "KW": kw, "strides": (sh, sw), "pads": (ph, ph, pw, pw), "dilations": (1, 1)}
            else:
                raise ValueError(f"{op} comma shape requires 6 or 10 ints, got {shape_arg!r}")
        elif op == "resize_int8":
            if len(dims) != 6:
                raise ValueError(f"resize_int8 comma shape requires N,IH,IW,C,OH,OW (6 ints), got {shape_arg!r}")
            n, ih, iw, c, oh, ow = dims
            params = {"N": n, "H": ih, "W": iw, "C": c, "OH": oh, "OW": ow, "mode": "nearest", "coord_mode": "asymmetric", "align_corners": 0}
        elif op == "silu_lut_int8":
            if len(dims) not in (2, 4):
                raise ValueError(f"silu_lut_int8 comma shape requires 2 or 4 ints, got {shape_arg!r}")
            params = {"shape": tuple(dims), "func_id": "silu"}
        elif op == "concat_int8":
            if len(dims) < 5:
                raise ValueError(f"concat_int8 comma shape requires N,H,W,C0,C1[,...], got {shape_arg!r}")
            params = {"N": dims[0], "H": dims[1], "W": dims[2], "channels": tuple(dims[3:]), "axis": 3}
        else:
            if len(dims) == 2:
                params = {"M": dims[0], "N": dims[1]}
            elif len(dims) == 4:
                params = {"shape": tuple(dims)}
            else:
                raise ValueError(f"{op} comma shape requires 2 or 4 ints, got {shape_arg!r}")
    else:
        if op in ("gemm_int8", "conv2d_int8", "dwconv_int8", "maxpool2d_int8", "resize_int8", "silu_lut_int8"):
            params = parse_shape_key(op, s)
        elif op == "concat_int8":
            m = _CONCAT_KEY_RE.match(s)
            if not m:
                raise ValueError(f"Invalid concat_int8 shape_key {shape_arg!r}")
            params = {
                "N": int(m.group("n")),
                "H": int(m.group("h")),
                "W": int(m.group("w")),
                "channels": tuple(int(x) for x in m.group("chs").split("+")),
                "axis": int(m.group("ax")),
            }
        else:
            m = _VEC_KEY_RE.match(s)
            if not m:
                raise ValueError(f"Invalid {op} shape_key {shape_arg!r}")
            dims = tuple(int(x) for x in m.group("dims").split("x"))
            if len(dims) == 2:
                params = {"M": dims[0], "N": dims[1]}
            elif len(dims) == 4:
                params = {"shape": dims}
            else:
                raise ValueError(f"{op} expects 2D or 4D shape, got {shape_arg!r}")

    shape_key = canonical_shape_key(op, params)
    return op, shape_key, params


def build_tactic_env(
    op_kind: str,
    params: Mapping[str, Any],
    *,
    sku_name: str = "GEN1_4T",
    ca_preset: str = "asic",
    sku_sha256: str = "",
    isa_sha256: str = "",
) -> TacticEnv:
    """Construct the canonical `TacticEnv` for any of the 10 active OpFamilies."""
    op = canonical_op_kind(op_kind)
    sku_params = SKUS[sku_name]
    eff_sku_sha = sku_sha256 or get_default_sku_sha256()
    eff_isa_sha = isa_sha256 or get_default_isa_sha256()

    if op == "gemm_int8":
        return TacticEnv(
            sku_name=sku_name,
            sku_params=sku_params,
            m_total=int(params["M"]),
            k_total=int(params["K"]),
            n_total=int(params["N"]),
            ca_preset=ca_preset,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
        )

    if op == "conv2d_int8":
        n, h, w, c = int(params["N"]), int(params["H"]), int(params["W"]), int(params["C"])
        oc = int(params["OC"])
        kh, kw = int(params["KH"]), int(params["KW"])
        sh, sw = params.get("strides", (1, 1))
        pt, pb, pl, pr = params.get("pads", (0, 0, 0, 0))
        dh, dw = params.get("dilations", (1, 1))
        oh = _conv_out_dim(h, kh, sh, pt, pb, dh)
        ow = _conv_out_dim(w, kw, sw, pl, pr, dw)
        return TacticEnv(
            sku_name=sku_name,
            sku_params=sku_params,
            tensor_shapes={
                "a": TensorShapeSpec.nhwc("a", n, h, w, c),
                "out": TensorShapeSpec.nhwc("out", n, oh, ow, oc),
            },
            op_attrs={
                "kernel_hw": (kh, kw),
                "OC": oc,
                "strides": (sh, sw),
                "pads": (pt, pb, pl, pr),
                "dilations": (dh, dw),
            },
            ca_preset=ca_preset,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
        )

    if op == "dwconv_int8":
        n, h, w, c = int(params["N"]), int(params["H"]), int(params["W"]), int(params["C"])
        kh, kw = int(params["KH"]), int(params["KW"])
        sh, sw = params.get("strides", (1, 1))
        pt, pb, pl, pr = params.get("pads", (0, 0, 0, 0))
        dh, dw = params.get("dilations", (1, 1))
        oh = _conv_out_dim(h, kh, sh, pt, pb, dh)
        ow = _conv_out_dim(w, kw, sw, pl, pr, dw)
        return TacticEnv(
            sku_name=sku_name,
            sku_params=sku_params,
            out_dtype="INT32",
            tensor_shapes={
                "a": TensorShapeSpec.nhwc("a", n, h, w, c),
                "out": TensorShapeSpec.nhwc("out", n, oh, ow, c, dtype="INT32"),
            },
            op_attrs={
                "kernel_hw": (kh, kw),
                "strides": (sh, sw),
                "pads": (pt, pb, pl, pr),
                "dilations": (dh, dw),
                "groups": c,
            },
            ca_preset=ca_preset,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
        )

    if op == "maxpool2d_int8":
        n, h, w, c = int(params["N"]), int(params["H"]), int(params["W"]), int(params["C"])
        kh, kw = int(params["KH"]), int(params["KW"])
        sh, sw = params.get("strides", (1, 1))
        pt, pb, pl, pr = params.get("pads", (0, 0, 0, 0))
        oh = _conv_out_dim(h, kh, sh, pt, pb, 1)
        ow = _conv_out_dim(w, kw, sw, pl, pr, 1)
        return TacticEnv(
            sku_name=sku_name,
            sku_params=sku_params,
            tensor_shapes={
                "a": TensorShapeSpec.nhwc("a", n, h, w, c),
                "out": TensorShapeSpec.nhwc("out", n, oh, ow, c),
            },
            op_attrs={"kernel_hw": (kh, kw), "strides": (sh, sw), "pads": (pt, pb, pl, pr)},
            ca_preset=ca_preset,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
        )

    if op == "resize_int8":
        n, ih, iw, c = int(params["N"]), int(params["H"]), int(params["W"]), int(params["C"])
        oh, ow = int(params["OH"]), int(params["OW"])
        mode = str(params.get("mode", "nearest"))
        coord_mode = str(params.get("coord_mode", "asymmetric"))
        ac = int(params.get("align_corners", 0))
        return TacticEnv(
            sku_name=sku_name,
            sku_params=sku_params,
            tensor_shapes={
                "a": TensorShapeSpec.nhwc("a", n, ih, iw, c),
                "out": TensorShapeSpec.nhwc("out", n, oh, ow, c),
            },
            op_attrs={
                "mode": mode,
                "coord_mode": coord_mode,
                "align_corners": ac,
                "scales": (oh / max(1, ih), ow / max(1, iw)),
            },
            ca_preset=ca_preset,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
        )

    if op == "silu_lut_int8":
        dims = tuple(params["shape"])
        func_id = str(params.get("func_id", "silu"))
        if len(dims) == 4:
            a_spec = TensorShapeSpec.nhwc("a", *dims)
            out_spec = TensorShapeSpec.nhwc("out", *dims)
        else:
            a_spec = TensorShapeSpec("a", (("M", dims[0]), ("C", dims[1])))
            out_spec = TensorShapeSpec("out", (("M", dims[0]), ("C", dims[1])))
        return TacticEnv(
            sku_name=sku_name,
            sku_params=sku_params,
            tensor_shapes={"a": a_spec, "out": out_spec},
            op_attrs={"func_id": func_id, "lut_const_id": f"lut_{func_id}_i8"},
            ca_preset=ca_preset,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
        )

    if op == "concat_int8":
        n, h, w = int(params["N"]), int(params["H"]), int(params["W"])
        chs = tuple(int(c) for c in params["channels"])
        ax = int(params.get("axis", 3))
        return TacticEnv(
            sku_name=sku_name,
            sku_params=sku_params,
            tensor_shapes={
                "a": TensorShapeSpec.nhwc("a", n, h, w, chs[0]),
                "out": TensorShapeSpec.nhwc("out", n, h, w, sum(chs)),
            },
            op_attrs={"channels": chs, "axis": ax},
            ca_preset=ca_preset,
            sku_sha256=eff_sku_sha,
            isa_sha256=eff_isa_sha,
        )

    # P1 standalone vec ops
    if "shape" in params:
        dims = tuple(params["shape"])
        m_tot = math.prod(dims[:-1])
        n_tot = dims[-1]
    else:
        m_tot = int(params["M"])
        n_tot = int(params["N"])
    return TacticEnv(
        sku_name=sku_name,
        sku_params=sku_params,
        m_total=m_tot,
        k_total=1,
        n_total=n_tot,
        ca_preset=ca_preset,
        sku_sha256=eff_sku_sha,
        isa_sha256=eff_isa_sha,
    )


# =============================================================================
# 2. White-Box `actionable_hints` Diagnostic Engine (6 Frozen Rules, 7 Bottlenecks)
# =============================================================================


def generate_actionable_hints(
    *,
    bottleneck_class: str,
    ca_cycles: int,
    pipe_cycles: Mapping[str, int],
    l1_conflict_pct: float,
    ddr_read_bytes: int,
    m_tile: int = 0,
    k_tile: int = 0,
    n_tile: int = 0,
    k_chunks: int = 1,
    n_chunks: int = 1,
    overall_pass: bool = True,
    sync_bubble_pct: Optional[float] = None,
    small_burst: bool = False,
) -> List[Dict[str, Any]]:
    """Evaluate all 6 deterministic HINT_* rules aligned 1:1 with 4.2 LLD Table 6-1 & 3.2 §4.6.3 Table 4-5.

    Every emitted hint contains the exact 7 required fields:
      `rule_id`, `bottleneck_class`, `priority`, `evidence`, `knob`, `suggested_action`, `expected_impact`.
    """
    bn = str(bottleneck_class)
    hints: List[Dict[str, Any]] = []

    # Rule 1: HINT_L1_XBG_CONFLICT
    if bn == "L1_CONFLICT_BOUND" or l1_conflict_pct > 5.0:
        hints.append(
            {
                "rule_id": "HINT_L1_XBG_CONFLICT",
                "bottleneck_class": "L1_CONFLICT_BOUND",
                "priority": 1,
                "evidence": f"l1_conflict_pct={round(float(l1_conflict_pct), 4)} > 5.0 (bottleneck={bn})",
                "knob": "pong_bank_group / l1_bg",
                "suggested_action": "Enable cross-BG ping-pong (pong_bank_group=3 / OPT-I2-L1-XBG) to isolate TMA/MXU/PPU ports",
                "expected_impact": "Lower l1_conflict_pct below 5.0% and eliminate multi-port bank stalls",
            }
        )

    # Rule 2: HINT_IBUF_A_KT_EVICT
    if (bn == "COMPUTE_BOUND" and k_tile > 256) or (not overall_pass and k_tile > 256):
        hints.append(
            {
                "rule_id": "HINT_IBUF_A_KT_EVICT",
                "bottleneck_class": "COMPUTE_BOUND",
                "priority": 1,
                "evidence": f"k_tile={k_tile} > 256 (exceeds 4 KB IBUF_A 4-slice capacity)",
                "knob": "k_tile",
                "suggested_action": "Shrink k_tile to <= 256 to fit 4 KB IBUF_A and eliminate 16-cyc cross-column eviction",
                "expected_impact": "Eliminate cross-column IBUF_A refill stall and raise MXU active efficiency",
            }
        )

    # Rule 3: HINT_ACC_K_SPLIT_FLOOR
    if k_chunks > 1 and 0 < k_tile < 128:
        hints.append(
            {
                "rule_id": "HINT_ACC_K_SPLIT_FLOOR",
                "bottleneck_class": bn if bn in VALID_BOTTLENECK_CLASSES else "COMPUTE_BOUND",
                "priority": 2,
                "evidence": f"k_chunks={k_chunks} > 1 and k_tile={k_tile} < 128 (hits 35-cyc acc_en=1 RMW floor)",
                "knob": "k_tile / k_chunks",
                "suggested_action": "Increase k_tile toward 256 or avoid splitting K to bypass the 35-cyc ACC read-modify-write floor",
                "expected_impact": "Amortize ACC preload/flush tax and improve compute utilization",
            }
        )

    # Rule 4: HINT_AXI_BW_REUSE
    acc_fill_bytes = m_tile * n_tile * 4 if (m_tile > 0 and n_tile > 0) else 0
    if bn in ("AXI_BW_BOUND", "AXI_LATENCY_BOUND") and (
        (acc_fill_bytes > 0 and acc_fill_bytes < 16384) or n_chunks > 1 or small_burst or bn == "AXI_LATENCY_BOUND"
    ):
        hints.append(
            {
                "rule_id": "HINT_AXI_BW_REUSE",
                "bottleneck_class": bn,
                "priority": 1,
                "evidence": (
                    f"M_t*N_t*4={acc_fill_bytes}; n_chunks={n_chunks}; "
                    f"ddr_read_bytes={ddr_read_bytes}; bottleneck={bn}"
                ),
                "knob": "m_tile / n_tile / loop_order",
                "suggested_action": "Increase m_tile/n_tile to fill 16 KB ACC, switch to NM weight-resident cross-BG reuse, or coalesce bursts",
                "expected_impact": "Cut external DDR read volume / Im2Col passes and raise est_mfu toward Roofline",
            }
        )

    # Rule 5: HINT_PPU_VEC_TAIL
    vec_cyc = int(pipe_cycles.get("vec", 0))
    if bn == "PPU_VEC_BOUND" or (ca_cycles > 0 and vec_cyc > 0.35 * ca_cycles):
        hints.append(
            {
                "rule_id": "HINT_PPU_VEC_TAIL",
                "bottleneck_class": "PPU_VEC_BOUND",
                "priority": 2,
                "evidence": f"bottleneck={bn}; pipe_cycles.vec={vec_cyc} vs ca_cycles={ca_cycles}",
                "knob": "lut_bank_pinning / kernel_algo",
                "suggested_action": "Pin shared 256-entry LUT in LUT_SRAM Bank (skip 8-cyc cold load) or switch MaxPool 5x5 to separable 1x5+5x1 VEC_MAX",
                "expected_impact": "Cut VEC/SFU exposed tail cycles up to 3x on separable pooling and eliminate LUT reload bubbles",
            }
        )

    # Rule 6: HINT_SYNC_BUBBLE_PIPE
    if bn in ("SYNC_BUBBLE_BOUND", "FRONTEND_ISSUE_BOUND") and l1_conflict_pct <= 5.0:
        max_pipe = max((int(pipe_cycles.get(k, 0)) for k in _REQUIRED_PIPE_KEYS), default=0)
        eff_bubble = (
            float(sync_bubble_pct)
            if sync_bubble_pct is not None
            else (100.0 * max(0, ca_cycles - max_pipe) / max(1, ca_cycles))
        )
        hints.append(
            {
                "rule_id": "HINT_SYNC_BUBBLE_PIPE",
                "bottleneck_class": bn,
                "priority": 2,
                "evidence": f"bottleneck={bn}; sync_bubble_pct={round(eff_bubble, 2)}; l1_conflict_pct={round(float(l1_conflict_pct), 4)} <= 5.0",
                "knob": "inter_tile_pp / acc_bank_id / hw_loop",
                "suggested_action": "Enable dual-bank ACC ping-pong (0/1) or k_chunks>=2 double buffering; enable HW_LOOP + @AGU + Shadow CSR LICM for issue-bound kernels",
                "expected_impact": "Overlap TMA/MXU/PPU pipelines and shrink exposed sync or issue bubbles below 20%",
            }
        )

    hints.sort(key=lambda h: (int(h["priority"]), str(h["rule_id"])))
    return hints


# =============================================================================
# 3. Per-Op Lowering, Execution (PV / RTL) & Independent Oracle Verification
# =============================================================================


def _compute_admission_gate(
    *,
    backend: str,
    static_gate_pass: bool,
    tail_sentinel_0xde_ok: bool,
    pv_pass: Optional[bool],
    rtl_pass: Optional[bool],
) -> bool:
    """Zero-compromise conditional conjunction admission gate (4.2 LLD §6.3.1 / 3.2 §4.6.3)."""
    if not static_gate_pass or not tail_sentinel_0xde_ok:
        return False
    if backend in ("pv", "both") and pv_pass is not True:
        return False
    if backend in ("rtl", "both") and rtl_pass is not True:
        return False
    return True


def _run_rtl_dual_fold(
    cmd_bytes: bytes,
    bases: Sequence[int],
    mem_inits: Sequence[Tuple[int, bytes]],
    out_paddr: int,
    out_len: int,
    expected_bytes: bytes,
    case_label: str,
) -> Tuple[bool, bool, Optional[str]]:
    """Run compiled instruction stream on Verilator RTL (K0=8 & K0=2) and check 0-ULP + 0xDE sentinel."""
    from verif.core_isg.npu_isg import IsgTestCase
    from verif.core_isg.test_l2_core_isg import build_l2_runner, run_case_on_verilator

    exe_k8 = build_l2_runner(phys_k0=8, axi_data_w=256)
    exe_k2 = build_l2_runner(phys_k0=2, axi_data_w=128)
    tc = IsgTestCase(
        0,
        case_label,
        0x0001_0000_0000,
        cmd_bytes,
        list(bases),
        list(mem_inits),
        [(out_paddr, out_len + TAIL_SENTINEL_LEN)],
    )
    sentinel_expected = bytes([TAIL_SENTINEL_BYTE] * TAIL_SENTINEL_LEN)
    for lbl, exe, cfg in (
        ("rtl_k8", exe_k8, "phys_k0=8,seed=9,max_stall=4,axi_check=1"),
        ("rtl_k2", exe_k2, "phys_k0=2,seed=9,max_stall=4,axi_check=1"),
    ):
        sim = run_case_on_verilator(exe, tc, cfg)
        if sim["rc"] != 0 or sim["axi_violations"] != 0 or sim["irq_status"] != 1:
            return (
                False,
                True,
                f"{lbl} exec failed: rc={sim['rc']} axi_viol={sim['axi_violations']} irq={sim['irq_status']:#x}",
            )
        blob = sim["out_blobs"][0]
        if blob[out_len:] != sentinel_expected:
            return (False, False, f"{lbl} 64B 0xDE tail sentinel corrupted")
        if blob[:out_len] != expected_bytes:
            return (False, True, f"{lbl} numeric mismatch vs independent FP64/Fraction oracle")
    return (True, True, None)


def _lower_and_build_workload(
    op_kind: str,
    params: Mapping[str, Any],
    proposal: TacticProposal,
    sku_name: str,
    isa: IsaSpec,
    seed: int = 42,
) -> Dict[str, Any]:
    """Lower a single `TacticProposal` into compiled command stream, DDR fixtures, and independent Oracle reference."""
    op = canonical_op_kind(op_kind)
    sku_l1_kb = int(SKUS[sku_name]["l1_kb"])
    bg_lines = (sku_l1_kb * 1024 // 32) // 4
    base_hi = 0x0001_0000_0000
    paddr_cmd = base_hi
    paddr_wgt = base_hi + 0x0010_0000
    paddr_arena = base_hi + 0x0020_0000
    paddr_in = base_hi + 0x0040_0000
    paddr_out = base_hi + 0x0060_0000
    paddr_lut = base_hi + 0x0080_0000
    bases = [paddr_wgt, paddr_arena, 0, 0, paddr_in, paddr_out, paddr_lut, 0]

    tiles: List[TileSpec] = []
    wgt_blob = bytes(64)
    in_blob = bytes(64)
    lut_blob = bytes(64)
    expected_bytes = b""
    out_len = 0
    effective_macs: Optional[int] = None

    if op == "gemm_int8":
        m_tot, k_tot, n_tot = int(params["M"]), int(params["K"]), int(params["N"])
        effective_macs = m_tot * k_tot * n_tot
        a_mat = [[_det_int(seed, r * k_tot + c, -4, 4) for c in range(k_tot)] for r in range(m_tot)]
        b_mat = [[_det_int(seed + 1, r * n_tot + c, -4, 4) for c in range(n_tot)] for r in range(k_tot)]
        ref_mat = ref_gemm_int8_fp64(a_mat, b_mat, None, [1], 0, [0], "RNE", "NONE")
        expected_bytes = bytes(v & 0xFF for row in ref_mat for v in row)
        out_len = m_tot * n_tot
        in_blob = bytes(v & 0xFF for row in a_mat for v in row)

        m_tile = _align_up(max(16, proposal.m_tile), 16)
        n_tile = _align_up(max(16, proposal.n_tile), 16)
        k_tile = _align_up(max(8, proposal.k_tile), 8)
        m_chunks = _ceil_div(m_tot, m_tile)
        n_chunks = _ceil_div(n_tot, n_tile)
        k_chunks = _ceil_div(k_tot, k_tile)

        w_flat = [b_mat[ki][nj] for ki in range(k_tot) for nj in range(n_tot)]
        wgt_blob = pack_fractal_weight_int8(
            w_flat, k_tot, n_tot, k_tile=k_tile, n_tile=n_tile, k_chunks=k_chunks, n_chunks=n_chunks
        )
        b_chunk_bytes = (k_tile // 8) * (n_tile // 16) * 128

        a_lines = m_tile * _ceil_div(k_tile, 32)
        b_lines = (k_tile // 8) * (n_tile // 16) * 4
        out_lines = m_tile * _ceil_div(n_tile, 32)
        a_pp_xor = _next_pow2(a_lines) if k_chunks >= 2 else 0
        b_pong_bg = -1
        if k_chunks >= 2:
            b_res = proposal.resources.l1_buffers.get("b")
            if b_res is not None and b_res.pong_bank_group == 3:
                b_pp_xor = 0x1000
                b_pong_bg = 3
            else:
                b_pp_xor = _next_pow2(b_lines)
        else:
            b_pp_xor = 0

        pairs = (
            [(mi, ni) for ni in range(n_chunks) for mi in range(m_chunks)]
            if proposal.loop_order == "NM"
            else [(mi, ni) for mi in range(m_chunks) for ni in range(n_chunks)]
        )
        for t_idx, (mi, ni) in enumerate(pairs):
            m_valid = min(m_tile, m_tot - mi * m_tile)
            n_valid = min(n_tile, n_tot - ni * n_tile)
            k_last_valid = k_tot - (k_chunks - 1) * k_tile
            reuse_b = (proposal.loop_order == "NM") and (k_chunks == 1) and (mi > 0)
            reuse_a = (proposal.loop_order == "MN") and (k_chunks == 1) and (ni > 0)
            b_off = ni * k_chunks * b_chunk_bytes
            a_off = mi * m_tile * k_tot
            out_off = mi * m_tile * n_tot + ni * n_tile
            l1_bufs = {
                "a": L1Slice(0x0000, a_lines, pp_xor=a_pp_xor, bank_group=0),
                "b": L1Slice(0x0800, b_lines, pp_xor=b_pp_xor, bank_group=1, pong_bank_group=b_pong_bg),
                "out": L1Slice(0x1000, out_lines, pp_xor=0, bank_group=2),
            }
            tiles.append(
                TileSpec(
                    op_kind="gemm_int8",
                    m_tile=m_tile,
                    n_tile=n_tile,
                    k_tile=k_tile,
                    k_chunks=k_chunks,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs=l1_bufs,
                    acc_bank_id=(t_idx & 1) if proposal.inter_tile_pp else 0,
                    ext_base_ids={"a": 4, "b": 0, "out": 5},
                    agu_slots=(0, 1, 2, 3, 4, 5) if k_chunks >= 3 else (),
                    act_zp=0,
                    extra={
                        "sku_l1_kb": sku_l1_kb,
                        "m_valid": m_valid,
                        "n_valid": n_valid,
                        "k_last_valid": k_last_valid,
                        "ext_offsets": {"a": a_off, "b": b_off, "out": out_off},
                        "ext_strides_b": {"a": k_tot, "out": n_tot},
                        "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 0, "scale_or_l1": 1, "zp_or_l1": 0},
                        "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                        "virtual_events": True,
                    },
                    tensor_bindings=(
                        TensorBinding("a", "L1" if reuse_a else "DDR", 0x0000 if reuse_a else a_off, already_loaded=reuse_a, bank_group=0),
                        TensorBinding("b", "L1" if reuse_b else "DDR", 0x0800 if reuse_b else b_off, already_loaded=reuse_b, bank_group=1),
                        TensorBinding("out", "DDR", out_off, keep_in_l1=False, bank_group=2),
                    ),
                )
            )

    elif op == "conv2d_int8":
        n_b, in_h, in_w, in_c = int(params["N"]), int(params["H"]), int(params["W"]), int(params["C"])
        oc = int(params["OC"])
        kh, kw = int(params["KH"]), int(params["KW"])
        sh, sw = params.get("strides", (1, 1))
        pt, pb, pl, pr = params.get("pads", (0, 0, 0, 0))
        dh, dw = params.get("dilations", (1, 1))
        oh = _conv_out_dim(in_h, kh, sh, pt, pb, dh)
        ow = _conv_out_dim(in_w, kw, sw, pl, pr, dw)
        m_tot = n_b * oh * ow
        taps = kh * kw
        effective_macs = m_tot * oc * taps * in_c

        x_nhwc = [
            [[[_det_int(seed, ((y * in_w + x) * in_c + c), -3, 3) for c in range(in_c)] for x in range(in_w)] for y in range(in_h)]
            for _ in range(n_b)
        ]
        w_4d = [
            [[[_det_int(seed + 2, ((o * kh + r) * kw + s) * in_c + c, -3, 3) for c in range(in_c)] for s in range(kw)] for r in range(kh)]
            for o in range(oc)
        ]
        act_zp = -2
        ref_4d = ref_conv2d_bn_int8_fp64(
            x_nhwc,
            w_4d,
            bias_eff_i32=None,
            scale_u16=[1],
            shift_u8=0,
            zp_i16=[0],
            strides=(sh, sw),
            pads=(pt, pb, pl, pr),
            dilations=(dh, dw),
            act_zp=act_zp,
            subtract_act_zp=False,
            round_mode="RNE",
            act_type="NONE",
        )
        expected_bytes = bytes(v & 0xFF for nb in ref_4d for row in nb for pix in row for v in pix)
        out_len = m_tot * oc
        in_blob = bytes(v & 0xFF for nb in x_nhwc for row in nb for pix in row for v in pix)

        # Derive IC slice width respecting proposal.k_tile and hardware Im2Col 256B limit
        raw_ic = max(1, proposal.k_tile // max(1, taps))
        ic_slice = min(in_c, raw_ic)
        if ic_slice * taps > 256:
            raise KernelValidationError(
                "E_KRN_CSR_RANGE_ERR",
                f"k_tile={proposal.k_tile} exceeds 4 KB IBUF_A / Im2Col 256B slice ceiling (kh*kw*ic={taps * ic_slice} > 256)",
            )
        # Ensure uniform slices if k_chunks > 1 (or single slice if ic_slice == in_c)
        if in_c % ic_slice != 0:
            # Find largest divisor <= ic_slice
            for cand_ic in range(ic_slice, 0, -1):
                if in_c % cand_ic == 0:
                    ic_slice = cand_ic
                    break
        k_chunks = in_c // ic_slice
        k_slice_eff = taps * ic_slice
        k_tile_aligned = _align_up(k_slice_eff, 8)
        m_tile = min(128, _align_up(max(16, proposal.m_tile), 16))
        n_tile = _align_up(max(16, proposal.n_tile), 16)
        m_chunks = _ceil_div(m_tot, m_tile)
        n_chunks = _ceil_div(oc, n_tile)

        # Pack slice-major 6D fractal weights matching TMA_LOAD_IM2COL(ic_tile_off = kc * ic_slice)
        wgt_parts: List[bytes] = []
        w_slice_bytes = (k_tile_aligned // 8) * (n_tile // 16) * 128
        for ni in range(n_chunks):
            n_start = ni * n_tile
            n_cur = min(n_tile, oc - n_start)
            for kc in range(k_chunks):
                ic_start = kc * ic_slice
                w_slice_flat: List[int] = []
                for r in range(kh):
                    for s in range(kw):
                        for c_loc in range(ic_slice):
                            for o_loc in range(n_cur):
                                w_slice_flat.append(w_4d[n_start + o_loc][r][s][ic_start + c_loc])
                wgt_parts.append(
                    pack_fractal_weight_int8(
                        w_slice_flat,
                        k_slice_eff,
                        n_cur,
                        k_tile=k_tile_aligned,
                        n_tile=n_tile,
                        k_chunks=1,
                        n_chunks=1,
                    )
                )
        wgt_blob = b"".join(wgt_parts)

        a_lines = m_tile * _ceil_div(k_slice_eff, 32)
        b_lines = (k_tile_aligned // 8) * (n_tile // 16) * 4
        out_lines = m_tile * _ceil_div(n_tile, 32)
        a_pp_xor = _next_pow2(a_lines) if k_chunks >= 2 else 0
        b_pp_xor = _next_pow2(b_lines) if k_chunks >= 2 else 0
        if k_chunks >= 2 and b_lines * 2 > bg_lines and b_lines <= bg_lines:
            b_pp_xor = 0x1000
            b_pong_bg = 3
        else:
            b_pong_bg = -1

        pairs = (
            [(mi, ni) for ni in range(n_chunks) for mi in range(m_chunks)]
            if proposal.loop_order == "NM"
            else [(mi, ni) for mi in range(m_chunks) for ni in range(n_chunks)]
        )
        for t_idx, (mi, ni) in enumerate(pairs):
            pix_off = mi * m_tile
            pix_cnt = min(m_tile, m_tot - pix_off)
            oh_start = pix_off // ow
            ow_start = pix_off % ow
            n_valid = min(n_tile, oc - ni * n_tile)
            reuse_b = (proposal.loop_order == "NM") and (k_chunks == 1) and (mi > 0)
            b_off = ni * k_chunks * w_slice_bytes
            out_off = pix_off * oc + ni * n_tile
            is_1x1_fast = (kh == 1 and kw == 1 and sh == 1 and sw == 1 and pt == pb == pl == pr == 0 and dh == dw == 1)
            fmap_off = (pix_off * in_c) if is_1x1_fast else 0
            l1_bufs = {
                "a": L1Slice(0x0000, a_lines, pp_xor=a_pp_xor, bank_group=0),
                "b": L1Slice(0x0800, b_lines, pp_xor=b_pp_xor, bank_group=1, pong_bank_group=b_pong_bg),
                "out": L1Slice(0x1000, out_lines, pp_xor=0, bank_group=2),
            }
            tiles.append(
                TileSpec(
                    op_kind="conv2d_int8",
                    m_tile=_align_up(pix_cnt, 16),
                    n_tile=n_tile,
                    k_tile=k_tile_aligned,
                    k_chunks=k_chunks,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs=l1_bufs,
                    acc_bank_id=(t_idx & 1) if proposal.inter_tile_pp else 0,
                    ext_base_ids={"a": 4, "b": 0, "out": 5},
                    act_zp=act_zp,
                    extra={
                        "sku_l1_kb": sku_l1_kb,
                        "m_valid": pix_cnt,
                        "n_valid": n_valid,
                        "ext_offsets": {"a": 0, "b": b_off, "out": out_off},
                        "ext_strides_b": {"a": in_c, "out": oc},
                        "im2col_cfg": {
                            "in_h": in_h,
                            "in_w": in_w,
                            "in_c": in_c,
                            "kh": kh,
                            "kw": kw,
                            "stride_h": sh,
                            "stride_w": sw,
                            "pad_top": pt,
                            "pad_bottom": pb,
                            "pad_left": pl,
                            "pad_right": pr,
                            "dil_h": dh,
                            "dil_w": dw,
                            "out_w": ow,
                            "oh_start": oh_start,
                            "ow_start": ow_start,
                            "out_pix_cnt": pix_cnt,
                            "ic_tile_bytes": ic_slice,
                            "ic_tile_off": 0,
                            "fmap_ext_off32": fmap_off,
                        },
                        "quant_cfg": {"scale_is_fp16": 0, "gran": 0, "shift_amt": 0, "scale_or_l1": 1, "zp_or_l1": 0},
                        "postop_cfg": {"res_add_en": 0, "round_mode": 0, "act_type": 0, "clamp_max": 127, "clamp_min": -128},
                        "virtual_events": True,
                    },
                    tensor_bindings=(
                        TensorBinding("a", "DDR", 0, already_loaded=False, bank_group=0),
                        TensorBinding("b", "L1" if reuse_b else "DDR", 0x0800 if reuse_b else b_off, already_loaded=reuse_b, bank_group=1),
                        TensorBinding("out", "DDR", out_off, keep_in_l1=False, bank_group=2),
                    ),
                )
            )

    elif op == "dwconv_int8":
        n_b, in_h, in_w, c_dim = int(params["N"]), int(params["H"]), int(params["W"]), int(params["C"])
        kh, kw = int(params["KH"]), int(params["KW"])
        sh, sw = params.get("strides", (1, 1))
        pt, pb, pl, pr = params.get("pads", (0, 0, 0, 0))
        dh, dw = params.get("dilations", (1, 1))
        oh = _conv_out_dim(in_h, kh, sh, pt, pb, dh)
        ow = _conv_out_dim(in_w, kw, sw, pl, pr, dw)
        m_tot = n_b * oh * ow
        taps = kh * kw
        effective_macs = m_tot * c_dim * taps

        x_nhwc = [
            [[[_det_int(seed, (y * in_w + x) * c_dim + c, -10, 10) for c in range(c_dim)] for x in range(in_w)] for y in range(in_h)]
            for _ in range(n_b)
        ]
        w_3d = [[[_det_int(seed + 3, (r * kw + s) * c_dim + c, -10, 10) for c in range(c_dim)] for s in range(kw)] for r in range(kh)]
        act_zp = -3
        ref_4d = ref_dwconv_int8_fp64(
            x_nhwc, w_3d, strides=(sh, sw), pads=(pt, pb, pl, pr), dilations=(dh, dw), act_zp=act_zp, out_dtype="INT32"
        )
        expected_bytes = b"".join(struct.pack("<i", v) for nb in ref_4d for row in nb for pix in row for v in pix)
        out_len = m_tot * c_dim * 4
        in_blob = bytes(v & 0xFF for nb in x_nhwc for row in nb for pix in row for v in pix)
        wgt_blob = b"".join(struct.pack("<i", w_3d[r][s][c]) for r in range(kh) for s in range(kw) for c in range(c_dim))

        m_tile = min(128, max(1, proposal.m_tile))
        # Ensure per-tile L1 slots fit without cross-tile WAR collision
        flat_stride = _ceil_div(c_dim, 32)
        i32_stride = _ceil_div(c_dim * 4, 32)
        if m_tot <= 128 and (taps * m_tot * flat_stride <= bg_lines) and (m_tot * i32_stride <= bg_lines):
            m_tile = m_tot
        m_chunks = _ceil_div(m_tot, m_tile)
        max_acc_lines = m_tile * i32_stride
        for mi in range(m_chunks):
            pix_off = mi * m_tile
            pix_cnt = min(m_tile, m_tot - pix_off)
            im2_lines = taps * pix_cnt * flat_stride
            w_lines = taps * i32_stride
            acc_lines = pix_cnt * i32_stride
            acc_slot_base = 0x1000 + (mi * max_acc_lines if (mi + 1) * max_acc_lines <= bg_lines else 0)
            tiles.append(
                TileSpec(
                    op_kind="dwconv_int8",
                    m_tile=pix_cnt,
                    n_tile=c_dim,
                    k_tile=taps,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT32",
                    out_dtype="INT32",
                    l1_bufs={
                        "a": L1Slice(0x0000, im2_lines, bank_group=0),
                        "b": L1Slice(0x0800, w_lines, bank_group=1),
                        "acc_i32": L1Slice(acc_slot_base, acc_lines, bank_group=2),
                        "x_i32": L1Slice(0x1800, acc_lines, bank_group=3),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "b": 0, "out": 5},
                    agu_slots=(0, 1, 2, 3),
                    act_zp=act_zp,
                    extra={
                        "sku_l1_kb": sku_l1_kb,
                        "uses_acc": False,
                        "m_valid": pix_cnt,
                        "n_valid": c_dim,
                        "ext_offsets": {"a": 0, "b": 0, "out": pix_off * c_dim * 4},
                        "ext_strides_b": {"out": c_dim * 4},
                        "im2col_cfg": {
                            "in_h": in_h, "in_w": in_w, "in_c": c_dim, "out_c": c_dim, "groups": c_dim,
                            "kh": kh, "kw": kw, "stride_h": sh, "stride_w": sw,
                            "pad_top": pt, "pad_bottom": pb, "pad_left": pl, "pad_right": pr,
                            "dil_h": dh, "dil_w": dw, "out_w": ow,
                            "oh_start": pix_off // ow, "ow_start": pix_off % ow,
                            "out_pix_cnt": pix_cnt, "ic_tile_bytes": c_dim, "ic_tile_off": 0,
                        },
                        "virtual_events": True,
                    },
                )
            )

    elif op == "maxpool2d_int8":
        n_b, in_h, in_w, c_dim = int(params["N"]), int(params["H"]), int(params["W"]), int(params["C"])
        kh, kw = int(params["KH"]), int(params["KW"])
        sh, sw = params.get("strides", (1, 1))
        pt, pb, pl, pr = params.get("pads", (0, 0, 0, 0))
        oh = _conv_out_dim(in_h, kh, sh, pt, pb, 1)
        ow = _conv_out_dim(in_w, kw, sw, pl, pr, 1)
        m_tot = n_b * oh * ow
        taps = kh * kw
        x_nhwc = [
            [[[_det_int(seed, (y * in_w + x) * c_dim + c, -90, -10) for c in range(c_dim)] for x in range(in_w)] for y in range(in_h)]
            for _ in range(n_b)
        ]
        ref_4d = ref_maxpool2d_exact(x_nhwc, kernel_hw=(kh, kw), strides=(sh, sw), pads=(pt, pb, pl, pr), dtype="INT8")
        expected_bytes = bytes(v & 0xFF for nb in ref_4d for row in nb for pix in row for v in pix)
        out_len = m_tot * c_dim
        in_blob = bytes(v & 0xFF for nb in x_nhwc for row in nb for pix in row for v in pix)

        use_sep = (proposal.tactic_id == "maxpool2d_sppf_5x5_sep") and kh == 5 and kw == 5 and sh == 1 and sw == 1 and pt == pb == pl == pr == 2
        row_stride = _ceil_div(c_dim, 32)
        if use_sep:
            m_tile = min(128, oh * ow)
            im2_lines = 5 * m_tile * row_stride
            out_lines = m_tile * row_stride
            tiles.append(
                TileSpec(
                    op_kind="maxpool2d_int8",
                    m_tile=m_tile,
                    n_tile=c_dim,
                    k_tile=8,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, im2_lines, bank_group=0),
                        "out": L1Slice(0x1000, out_lines, bank_group=2),
                        "tmp": L1Slice(0x1800, out_lines, bank_group=3),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "out": 5},
                    extra={
                        "sku_l1_kb": sku_l1_kb,
                        "uses_acc": False,
                        "m_valid": m_tile,
                        "n_valid": c_dim,
                        "pad_val_override": 0x80,
                        "separable_5x5": True,
                        "ext_offsets": {"a": 0, "out": 0},
                        "ext_strides_b": {"out": c_dim},
                        "im2col_cfg": {
                            "in_h": in_h, "in_w": in_w, "in_c": c_dim,
                            "kh": kh, "kw": kw, "stride_h": sh, "stride_w": sw,
                            "pad_top": pt, "pad_bottom": pb, "pad_left": pl, "pad_right": pr,
                            "out_w": ow, "h_tile": oh, "oh_start": 0, "ow_start": 0,
                            "out_pix_cnt": m_tile, "ic_tile_bytes": c_dim,
                        },
                        "virtual_events": True,
                    },
                )
            )
        else:
            m_tile = min(128, max(1, proposal.m_tile))
            m_chunks = _ceil_div(m_tot, m_tile)
            for mi in range(m_chunks):
                pix_off = mi * m_tile
                pix_cnt = min(m_tile, m_tot - pix_off)
                im2_lines = taps * pix_cnt * row_stride
                out_lines = pix_cnt * row_stride
                tiles.append(
                    TileSpec(
                        op_kind="maxpool2d_int8",
                        m_tile=pix_cnt,
                        n_tile=c_dim,
                        k_tile=taps,
                        k_chunks=1,
                        act_dtype="INT8",
                        wgt_dtype="INT8",
                        out_dtype="INT8",
                        l1_bufs={
                            "a": L1Slice(0x0000, im2_lines, bank_group=0),
                            "out": L1Slice(0x1000, out_lines, bank_group=2),
                        },
                        acc_bank_id=0,
                        ext_base_ids={"a": 4, "out": 5},
                        extra={
                            "sku_l1_kb": sku_l1_kb,
                            "uses_acc": False,
                            "m_valid": pix_cnt,
                            "n_valid": c_dim,
                            "pad_val_override": 0x80,
                            "ext_offsets": {"a": 0, "out": pix_off * c_dim},
                            "ext_strides_b": {"out": c_dim},
                            "im2col_cfg": {
                                "in_h": in_h, "in_w": in_w, "in_c": c_dim,
                                "kh": kh, "kw": kw, "stride_h": sh, "stride_w": sw,
                                "pad_top": pt, "pad_bottom": pb, "pad_left": pl, "pad_right": pr,
                                "out_w": ow, "oh_start": pix_off // ow, "ow_start": pix_off % ow,
                                "out_pix_cnt": pix_cnt, "ic_tile_bytes": c_dim,
                            },
                            "virtual_events": True,
                        },
                    )
                )

    elif op == "resize_int8":
        n_b, ih, iw, c_dim = int(params["N"]), int(params["H"]), int(params["W"]), int(params["C"])
        oh, ow = int(params["OH"]), int(params["OW"])
        mode = str(params.get("mode", "nearest"))
        coord_mode = str(params.get("coord_mode", "asymmetric"))
        ac = int(params.get("align_corners", 0))
        scale_h = oh / max(1, ih)
        scale_w = ow / max(1, iw)
        x_nhwc = [
            [[[_det_int(seed, (y * iw + x) * c_dim + c, -60, 60) for c in range(c_dim)] for x in range(iw)] for y in range(ih)]
            for _ in range(n_b)
        ]
        ref_4d = ref_resize_q16_exact(
            x_nhwc, oh, ow, scale_h=scale_h, scale_w=scale_w, mode=mode, coord_mode=coord_mode, align_corners=ac, dtype="INT8"
        )
        expected_bytes = bytes(v & 0xFF for nb in ref_4d for row in nb for pix in row for v in pix)
        out_len = n_b * oh * ow * c_dim
        in_blob = bytes(v & 0xFF for nb in x_nhwc for row in nb for pix in row for v in pix)
        c_lines = _ceil_div(c_dim, 32)
        in_lines = ih * iw * c_lines
        out_lines = oh * ow * c_lines
        tiles.append(
            TileSpec(
                op_kind="resize_int8",
                m_tile=oh * ow,
                n_tile=c_dim,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs={
                    "a": L1Slice(0x0000, in_lines, bank_group=0),
                    "out": L1Slice(0x1000, out_lines, bank_group=2),
                },
                acc_bank_id=0,
                ext_base_ids={"a": 4, "out": 5},
                extra={
                    "sku_l1_kb": sku_l1_kb,
                    "uses_acc": False,
                    "m_valid": oh * ow,
                    "n_valid": c_dim,
                    "ext_offsets": {"a": 0, "out": 0},
                    "ext_strides_b": {"a": c_dim, "out": c_dim},
                    "resize_cfg": {
                        "in_h": ih, "in_w": iw, "out_h": oh, "out_w": ow, "in_c": c_dim, "c_lines": c_lines,
                        "mode": mode, "coord_mode": coord_mode, "align_corners": ac,
                        "scale_h": scale_h, "scale_w": scale_w, "y_off": 0, "x_off": 0,
                        "l1_src": 0x0000, "l1_dst": 0x1000,
                    },
                    "virtual_events": True,
                },
            )
        )

    elif op == "silu_lut_int8":
        dims = tuple(params["shape"])
        func_id = str(params.get("func_id", "silu"))
        m_tot = math.prod(dims[:-1])
        c_dim = dims[-1]
        x_2d = [[_det_int(seed, r * c_dim + c, -128, 127) for c in range(c_dim)] for r in range(m_tot)]
        lut_blob = build_lut256_table_fp64(0.05, 0, 0.026, -117, func=func_id, dtype="INT8")
        ref_2d = ref_lut256_silu_fp64(x_2d, 0.05, 0, 0.026, -117, func=func_id, dtype="INT8", lut_bytes=lut_blob)
        expected_bytes = bytes(v & 0xFF for row in ref_2d for v in row)
        out_len = m_tot * c_dim
        in_blob = bytes(v & 0xFF for row in x_2d for v in row)
        row_stride = _ceil_div(c_dim, 32)
        m_tile = min(m_tot, max(1, proposal.m_tile))
        m_chunks = _ceil_div(m_tot, m_tile)
        for mi in range(m_chunks):
            r_off = mi * m_tile
            r_cnt = min(m_tile, m_tot - r_off)
            lines = r_cnt * row_stride
            tiles.append(
                TileSpec(
                    op_kind="silu_lut_int8",
                    m_tile=r_cnt,
                    n_tile=c_dim,
                    k_tile=1,
                    k_chunks=1,
                    act_dtype="INT8",
                    wgt_dtype="INT8",
                    out_dtype="INT8",
                    l1_bufs={
                        "a": L1Slice(0x0000, lines, bank_group=0),
                        "out": L1Slice(0x1000, lines, bank_group=2),
                    },
                    acc_bank_id=0,
                    ext_base_ids={"a": 4, "out": 5, "lut": 6},
                    lut_const_id=f"lut_{func_id}_i8",
                    lut_bank_id=0,
                    lut_already_loaded=(mi > 0),
                    extra={
                        "sku_l1_kb": sku_l1_kb,
                        "uses_acc": False,
                        "m_valid": r_cnt,
                        "n_valid": c_dim,
                        "ext_offsets": {"a": r_off * c_dim, "out": r_off * c_dim, "lut": 0},
                        "ext_strides_b": {"a": c_dim, "out": c_dim},
                        "virtual_events": True,
                    },
                )
            )

    elif op == "concat_int8":
        n_b, h, w = int(params["N"]), int(params["H"]), int(params["W"])
        chs = tuple(int(c) for c in params["channels"])
        rows = n_b * h * w
        c_tot = sum(chs)
        branches = [
            [[[[_det_int(seed + bi, (y * w + x) * ch + c, -50, 50) for c in range(ch)] for x in range(w)] for y in range(h)] for _ in range(n_b)]
            for bi, ch in enumerate(chs)
        ]
        ref_4d = ref_concat_nhwc_exact(branches)
        expected_bytes = bytes(v & 0xFF for nb in ref_4d for row in nb for pix in row for v in pix)
        out_len = rows * c_tot
        # Lay branches sequentially in paddr_in (64B aligned offsets)
        in_parts = bytearray()
        in_offs: Dict[str, int] = {}
        ext_bids: Dict[str, int] = {"out": 5}
        l1_bufs = {"out": L1Slice(0x1000, rows * _ceil_div(c_tot, 32), bank_group=2)}
        bg0_cursor = 0x0000
        for bi, (br, ch) in enumerate(zip(branches, chs)):
            role = f"in_{bi}"
            off = _align_up(len(in_parts), 64)
            if off > len(in_parts):
                in_parts.extend(bytes(off - len(in_parts)))
            in_offs[role] = off
            in_parts.extend(bytes(v & 0xFF for nb in br for row in nb for pix in row for v in pix))
            ext_bids[role] = 4
            b_lines = rows * _ceil_div(ch, 32)
            l1_bufs[role] = L1Slice(bg0_cursor, b_lines, bank_group=0)
            bg0_cursor += b_lines
        in_blob = bytes(in_parts)
        tiles.append(
            TileSpec(
                op_kind="concat_int8",
                m_tile=rows,
                n_tile=c_tot,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs=l1_bufs,
                acc_bank_id=0,
                ext_base_ids=ext_bids,
                agu_slots=(),
                extra={
                    "sku_l1_kb": sku_l1_kb,
                    "uses_acc": False,
                    "m_valid": rows,
                    "n_valid": c_tot,
                    "ext_offsets": {**in_offs, "out": 0},
                    "concat_cfg": {"axis": 3, "channels": chs, "rows": rows, "mode": "ddr_strided"},
                    "virtual_events": True,
                },
            )
        )

    else:
        # P1 standalone vec ops: bias_add_int8 / relu_int8 / residual_add_int8
        if "shape" in params:
            dims = tuple(params["shape"])
            m_tot, n_tot = math.prod(dims[:-1]), dims[-1]
        else:
            m_tot, n_tot = int(params["M"]), int(params["N"])
        x_2d = [[_det_int(seed, r * n_tot + c, -60, 60) for c in range(n_tot)] for r in range(m_tot)]
        in_x_b = bytes(v & 0xFF for row in x_2d for v in row)
        row_stride = _ceil_div(n_tot, 32)
        lines = m_tot * row_stride
        out_len = m_tot * n_tot
        if op == "bias_add_int8":
            bias_vec = [_det_int(seed + 5, c, -30, 30) for c in range(n_tot)]
            ref_2d = ref_bias_add_int8(x_2d, bias_vec, sat_en=True)
            in_blob = in_x_b
            wgt_blob = bytes(v & 0xFF for v in bias_vec)
            l1_bufs = {
                "a": L1Slice(0x0000, lines, bank_group=0),
                "bias": L1Slice(0x1800, row_stride, bank_group=3),
                "out": L1Slice(0x1000, lines, bank_group=2),
            }
            ext_bids = {"a": 4, "bias": 0, "out": 5}
            ext_offs = {"a": 0, "bias": 0, "out": 0}
            extra_more: Dict[str, Any] = {}
        elif op == "relu_int8":
            ref_2d = ref_relu_int8(x_2d, zp=0)
            in_blob = in_x_b
            l1_bufs = {"a": L1Slice(0x0000, lines, bank_group=0), "out": L1Slice(0x1000, lines, bank_group=2)}
            ext_bids = {"a": 4, "out": 5}
            ext_offs = {"a": 0, "out": 0}
            extra_more = {"relu_zp": 0}
        else:
            res_2d = [[_det_int(seed + 6, r * n_tot + c, -60, 60) for c in range(n_tot)] for r in range(m_tot)]
            ref_2d = ref_residual_add_int8(x_2d, res_2d, sat_en=True)
            off_res = _align_up(len(in_x_b), 64)
            in_blob = in_x_b + bytes(off_res - len(in_x_b)) + bytes(v & 0xFF for row in res_2d for v in row)
            l1_bufs = {
                "a": L1Slice(0x0000, lines, bank_group=0),
                "res": L1Slice(0x1800, lines, bank_group=3),
                "out": L1Slice(0x1000, lines, bank_group=2),
            }
            ext_bids = {"a": 4, "res": 4, "out": 5}
            ext_offs = {"a": 0, "res": off_res, "out": 0}
            extra_more = {}
        expected_bytes = bytes(v & 0xFF for row in ref_2d for v in row)
        tiles.append(
            TileSpec(
                op_kind=op,
                m_tile=m_tot,
                n_tile=n_tot,
                k_tile=1,
                k_chunks=1,
                act_dtype="INT8",
                wgt_dtype="INT8",
                out_dtype="INT8",
                l1_bufs=l1_bufs,
                acc_bank_id=0,
                ext_base_ids=ext_bids,
                agu_slots=(0, 1) if (op == "bias_add_int8" and m_tot > 1) else (),
                extra={
                    "sku_l1_kb": sku_l1_kb,
                    "uses_acc": False,
                    "m_valid": m_tot,
                    "n_valid": n_tot,
                    "ext_offsets": ext_offs,
                    "ext_strides_b": {"a": n_tot, "res": n_tot, "out": n_tot},
                    "virtual_events": True,
                    **extra_more,
                },
            )
        )

    # Emit KernelSegments -> 3.2c Schedule -> Optimize CSRs -> Static Gate -> Assemble
    segments = [emit_kernel_segment(t) for t in tiles]
    spliced_ops = schedule_tiles(segments, tiles, append_halt=True)
    opt_ops = optimize_csrs(spliced_ops, isa)
    gate_report = verify_static_gates(opt_ops, isa, sku_name=sku_name)
    prog = assemble_ops(opt_ops, isa, subgraph_id=f"eval_{op}")
    cmd_bytes = prog.to_bytes()

    mem_inits: List[Tuple[int, bytes]] = [
        (paddr_wgt, wgt_blob),
        (paddr_in, in_blob),
        (paddr_out, bytes([TAIL_SENTINEL_BYTE] * (out_len + TAIL_SENTINEL_LEN))),
    ]
    if len(lut_blob) >= 256:
        mem_inits.append((paddr_lut, lut_blob))

    return {
        "cmd_bytes": cmd_bytes,
        "gate_report": gate_report,
        "paddr_cmd": paddr_cmd,
        "paddr_out": paddr_out,
        "bases": bases,
        "mem_inits": mem_inits,
        "out_len": out_len,
        "expected_bytes": expected_bytes,
        "effective_macs": effective_macs,
    }


def _make_failed_candidate(
    tactic_id: str,
    *,
    backend: str,
    failure_stage: str,
    failure_code: str,
    failure_reason: str,
    static_gate_pass: bool = False,
    pv_pass: Optional[bool] = None,
    rtl_pass: Optional[bool] = None,
    tail_sentinel_0xde_ok: bool = False,
    ca_cycles: int = 0,
    pipe_cycles: Optional[Dict[str, int]] = None,
    l1_conflict_pct: float = 0.0,
    ddr_read_bytes: int = 0,
    ddr_write_bytes: int = 0,
    roofline_cycles: int = 0,
    pct_of_roofline: float = 0.0,
    est_mfu: float = 0.0,
    bottleneck_class: str = "COMPUTE_BOUND",
    hints: Optional[List[Dict[str, Any]]] = None,
    source_plugin: str = "builtin",
) -> Dict[str, Any]:
    eff_pv = None if backend == "rtl" else (False if pv_pass is None else pv_pass)
    eff_rtl = None if backend == "pv" else (False if rtl_pass is None else rtl_pass)
    eff_pipes = dict(pipe_cycles) if pipe_cycles is not None else {k: 0 for k in _REQUIRED_PIPE_KEYS}
    return {
        "tactic_id": tactic_id,
        "source_plugin": source_plugin,
        "static_gate_pass": bool(static_gate_pass),
        "pv_pass": eff_pv,
        "rtl_pass": eff_rtl,
        "tail_sentinel_0xde_ok": bool(tail_sentinel_0xde_ok),
        "overall_pass": False,
        "failure_stage": failure_stage,
        "failure_code": failure_code,
        "failure_reason": failure_reason,
        "ca_cycles": int(ca_cycles),
        "pipe_cycles": eff_pipes,
        "l1_conflict_pct": float(l1_conflict_pct),
        "ddr_read_bytes": int(ddr_read_bytes),
        "ddr_write_bytes": int(ddr_write_bytes),
        "ddr_total_bytes": int(ddr_read_bytes) + int(ddr_write_bytes),
        "roofline_cycles": int(roofline_cycles),
        "pct_of_roofline": float(pct_of_roofline),
        "est_mfu": float(est_mfu),
        "bottleneck_class": bottleneck_class,
        "actionable_hints": list(hints or []),
    }


def _evaluate_single_proposal(
    op_kind: str,
    shape_key: str,
    params: Mapping[str, Any],
    env: TacticEnv,
    proposal: TacticProposal,
    *,
    source_plugin: str,
    sku_name: str,
    ca_preset: str,
    backend: str,
    isa: IsaSpec,
    seed: int = 42,
    post_exec_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run Stage 0..3 (Budget -> StaticGate -> PV/RTL+0xDE -> CA+Roofline+Hints) for one proposal."""
    tid = proposal.tactic_id

    # Stage 0: 6-D TacticBudget verification
    violations = proposal.resources.budget_violations(env.budget) if env.budget is not None else ()
    if violations:
        hints = generate_actionable_hints(
            bottleneck_class="COMPUTE_BOUND",
            ca_cycles=0,
            pipe_cycles={k: 0 for k in _REQUIRED_PIPE_KEYS},
            l1_conflict_pct=0.0,
            ddr_read_bytes=proposal.ddr_read_bytes,
            m_tile=proposal.m_tile,
            k_tile=proposal.k_tile,
            n_tile=proposal.n_tile,
            k_chunks=proposal.k_chunks,
            n_chunks=proposal.n_chunks,
            overall_pass=False,
        )
        return _make_failed_candidate(
            tid,
            backend=backend,
            failure_stage="budget",
            failure_code="E_KRN_BUDGET_EXCEEDED",
            failure_reason="; ".join(violations),
            hints=hints,
            source_plugin=source_plugin,
        )

    # Stage 1: Lower, emit, schedule, CSR optimize & StaticGate
    try:
        wl = _lower_and_build_workload(op_kind, params, proposal, sku_name, isa, seed=seed)
    except (KernelValidationError, CompilerError, ValueError) as exc:
        code = getattr(exc, "code", "E_CG_STATIC_GATE")
        hints = generate_actionable_hints(
            bottleneck_class="COMPUTE_BOUND",
            ca_cycles=0,
            pipe_cycles={k: 0 for k in _REQUIRED_PIPE_KEYS},
            l1_conflict_pct=0.0,
            ddr_read_bytes=proposal.ddr_read_bytes,
            m_tile=proposal.m_tile,
            k_tile=proposal.k_tile,
            n_tile=proposal.n_tile,
            k_chunks=proposal.k_chunks,
            n_chunks=proposal.n_chunks,
            overall_pass=False,
        )
        return _make_failed_candidate(
            tid,
            backend=backend,
            failure_stage="static_gate",
            failure_code=str(code),
            failure_reason=str(exc),
            hints=hints,
            source_plugin=source_plugin,
        )

    gate_report = wl["gate_report"]
    static_ok = bool(gate_report.passed)
    if not static_ok:
        return _make_failed_candidate(
            tid,
            backend=backend,
            failure_stage="static_gate",
            failure_code="E_CG_STATIC_GATE",
            failure_reason="; ".join(getattr(gate_report, "errors", ())) or "Static gate failed",
            static_gate_pass=False,
            source_plugin=source_plugin,
        )

    cmd_bytes = wl["cmd_bytes"]
    paddr_cmd = wl["paddr_cmd"]
    paddr_out = wl["paddr_out"]
    bases = wl["bases"]
    mem_inits = wl["mem_inits"]
    out_len = wl["out_len"]
    expected_bytes = wl["expected_bytes"]
    sentinel_expected = bytes([TAIL_SENTINEL_BYTE] * TAIL_SENTINEL_LEN)

    pv_pass: Optional[bool] = None
    rtl_pass: Optional[bool] = None
    sentinel_ok = True
    failure_stage: Optional[str] = None
    failure_code: Optional[str] = None
    failure_reason: Optional[str] = None

    # Stage 2A: PV Model 0-ULP + 64B 0xDE tail sentinel
    if backend in ("pv", "both"):
        ddr = PvMemoryModel()
        ddr.write_bytes(paddr_cmd, cmd_bytes)
        for addr, blob in mem_inits:
            ddr.write_bytes(addr, blob)
        pv = PVModel(PvConfig(sku_name=sku_name))
        pv_res = pv.run_job(ddr, paddr_cmd, len(cmd_bytes), bases)
        raw_all = ddr.read_bytes(paddr_out, out_len + TAIL_SENTINEL_LEN)
        pv_sentinel = raw_all[out_len:] == sentinel_expected
        pv_exact = (pv_res.status == NPU_OK) and (raw_all[:out_len] == expected_bytes)
        if not pv_sentinel:
            sentinel_ok = False
            pv_pass = False
            failure_stage = "tail_sentinel"
            failure_code = "E_QA_TAIL_SENTINEL_CORRUPTED"
            failure_reason = "PV output corrupted 64B 0xDE tail sentinel"
        elif not pv_exact:
            pv_pass = False
            failure_stage = "pv_numeric"
            failure_code = "E_QA_PV_NUMERIC_MISMATCH"
            failure_reason = f"PV output mismatch vs independent FP64/Fraction oracle (status={pv_res.status}, irq={pv_res.irq_status:#x})"
        else:
            pv_pass = True

    # Stage 2B: Dual-fold Verilator RTL 0-ULP + 64B 0xDE tail sentinel
    if backend in ("rtl", "both"):
        r_ok, r_sent, r_err = _run_rtl_dual_fold(
            cmd_bytes, bases, mem_inits, paddr_out, out_len, expected_bytes, f"eval_{op_kind}_{tid}"
        )
        rtl_pass = r_ok
        if not r_sent:
            sentinel_ok = False
            if failure_stage is None:
                failure_stage = "tail_sentinel"
                failure_code = "E_QA_TAIL_SENTINEL_CORRUPTED"
                failure_reason = r_err
        elif not r_ok and failure_stage is None:
            failure_stage = "rtl_numeric"
            failure_code = "E_QA_RTL_NUMERIC_MISMATCH"
            failure_reason = r_err

    # Stage 3: CA Model + Theoretical Roofline + White-box Telemetry & Actionable Hints
    ca = CaModel.from_sku(sku_name, ca_preset=ca_preset)
    ca_res = ca.simulate_cmd_bytes(
        cmd_bytes,
        meta=WorkloadMeta(name=f"{op_kind}_{tid}", effective_macs=wl["effective_macs"]),
    )
    rf = None
    if op_kind != "concat_int8":
        rf_shape = (
            (int(params["M"]), int(params["N"]))
            if op_kind in ("bias_add_int8", "relu_int8", "residual_add_int8") and "M" in params
            else shape_key
        )
        rf = compute_roofline(sku_name, op_kind, rf_shape, dtype="INT8")
    snap = ca_res.to_eval_telemetry(rf, op_kind=op_kind, shape_key=shape_key, tactic_id=tid)

    # Allow test hooks to inject fault-gate flip scenarios cleanly without mocking production math
    cand_state: Dict[str, Any] = {
        "static_gate_pass": static_ok,
        "pv_pass": pv_pass,
        "rtl_pass": rtl_pass,
        "tail_sentinel_0xde_ok": sentinel_ok,
        "failure_stage": failure_stage,
        "failure_code": failure_code,
        "failure_reason": failure_reason,
    }
    if post_exec_hook is not None:
        post_exec_hook(cand_state)
        static_ok = bool(cand_state["static_gate_pass"])
        pv_pass = cand_state["pv_pass"]
        rtl_pass = cand_state["rtl_pass"]
        sentinel_ok = bool(cand_state["tail_sentinel_0xde_ok"])
        failure_stage = cand_state["failure_stage"]
        failure_code = cand_state["failure_code"]
        failure_reason = cand_state["failure_reason"]

    overall_pass = _compute_admission_gate(
        backend=backend,
        static_gate_pass=static_ok,
        tail_sentinel_0xde_ok=sentinel_ok,
        pv_pass=pv_pass,
        rtl_pass=rtl_pass,
    )
    if not overall_pass and failure_stage is None:
        if not static_ok:
            failure_stage, failure_code, failure_reason = "static_gate", "E_CG_STATIC_GATE", "Static gate rejected"
        elif not sentinel_ok:
            failure_stage, failure_code, failure_reason = "tail_sentinel", "E_QA_TAIL_SENTINEL_CORRUPTED", "64B 0xDE tail sentinel corrupted"
        elif backend in ("pv", "both") and pv_pass is not True:
            failure_stage, failure_code, failure_reason = "pv_numeric", "E_QA_PV_NUMERIC_MISMATCH", "PV verification failed"
        else:
            failure_stage, failure_code, failure_reason = "rtl_numeric", "E_QA_RTL_NUMERIC_MISMATCH", "RTL verification failed"

    hints = generate_actionable_hints(
        bottleneck_class=snap.bottleneck_class,
        ca_cycles=snap.ca_cycles,
        pipe_cycles=snap.pipe_cycles,
        l1_conflict_pct=snap.l1_conflict_pct,
        ddr_read_bytes=snap.ddr_read_bytes,
        m_tile=proposal.m_tile,
        k_tile=proposal.k_tile,
        n_tile=proposal.n_tile,
        k_chunks=proposal.k_chunks,
        n_chunks=proposal.n_chunks,
        overall_pass=overall_pass,
    )

    return {
        "tactic_id": tid,
        "source_plugin": source_plugin,
        "static_gate_pass": bool(static_ok),
        "pv_pass": pv_pass,
        "rtl_pass": rtl_pass,
        "tail_sentinel_0xde_ok": bool(sentinel_ok),
        "overall_pass": bool(overall_pass),
        "failure_stage": failure_stage,
        "failure_code": failure_code,
        "failure_reason": failure_reason,
        "ca_cycles": snap.ca_cycles,
        "pipe_cycles": dict(snap.pipe_cycles),
        "l1_conflict_pct": snap.l1_conflict_pct,
        "ddr_read_bytes": snap.ddr_read_bytes,
        "ddr_write_bytes": snap.ddr_write_bytes,
        "ddr_total_bytes": snap.ddr_total_bytes,
        "roofline_cycles": snap.roofline_cycles,
        "pct_of_roofline": snap.pct_of_roofline,
        "est_mfu": snap.est_mfu,
        "bottleneck_class": snap.bottleneck_class,
        "actionable_hints": hints,
    }


# =============================================================================
# 4. Top-Level Modes: Plugin/Tournament, .npub Read-Only, & Atomic Cache Write
# =============================================================================


def evaluate_plugin_tournament(
    *,
    op_kind: str,
    shape_arg: str,
    sku_name: str = "GEN1_4T",
    ca_preset: str = "asic",
    backend: str = "pv",
    tactic_id: Optional[str] = None,
    all_tactics: bool = False,
    tactic_modules: Sequence[Union[str, Path]] = (),
    top_k: Optional[int] = None,
    write_cache: Optional[Union[str, Path]] = None,
    seed: int = 42,
    post_exec_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[Dict[str, Any], int]:
    """Run Mode 1 (Single-Tactic), Mode 2 (Plugin Tournament), and optional Mode 3 (Atomic Cache Write)."""
    canon_op, shape_key, params = parse_cli_shape_spec(op_kind, shape_arg)
    if sku_name not in SKUS:
        raise ValueError(f"Unknown SKU {sku_name!r}; expected one of {sorted(SKUS.keys())}")
    get_timing_profile(ca_preset)
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; expected one of {_VALID_BACKENDS}")

    sku_sha = get_default_sku_sha256()
    isa_sha = get_default_isa_sha256()
    isa = IsaSpec.load_default()
    env = build_tactic_env(
        canon_op, params, sku_name=sku_name, ca_preset=ca_preset, sku_sha256=sku_sha, isa_sha256=isa_sha
    )

    tournament_mode = bool(all_tactics) or (tactic_id is not None and tactic_id.strip().lower() == "all")
    candidates: List[Dict[str, Any]] = []
    plugin_warnings: List[str] = []

    with TACTIC_REGISTRY.isolated_session() as sess:
        # Dynamically load external @register_tactic plugin module(s) with per-file fault isolation
        for mod_p in tactic_modules:
            p = Path(mod_p)
            try:
                load_res = sess.load_module(p)
                plugin_warnings.extend(load_res.warnings)
            except (TacticPluginError, SyntaxError, ImportError, Exception) as exc:
                candidates.append(
                    _make_failed_candidate(
                        p.stem,
                        backend=backend,
                        failure_stage="import",
                        failure_code=str(getattr(exc, "code", "E_TACTIC_LOAD_FAILED")),
                        failure_reason=str(exc),
                        source_plugin=f"external:{p}",
                    )
                )

        # Gather entries for canon_op inside isolated session
        all_entries = TACTIC_REGISTRY.list_entries(canon_op)
        if tournament_mode:
            target_entries = list(all_entries)
        elif tactic_id is not None:
            matched = [e for e in all_entries if e.tactic_id == tactic_id]
            if not matched:
                candidates.append(
                    _make_failed_candidate(
                        tactic_id,
                        backend=backend,
                        failure_stage="import",
                        failure_code="E_TACTIC_NOT_FOUND",
                        failure_reason=f"Tactic {tactic_id!r} not registered for {canon_op!r}; available={[e.tactic_id for e in all_entries]}",
                    )
                )
            target_entries = matched
        else:
            # Default: Tier-1 fallback (or first registered if no Tier-1)
            tier1 = [e for e in all_entries if e.tier == 1]
            target_entries = tier1[:1] if tier1 else list(all_entries[:1])

        # Evaluate each candidate with strict fault isolation so one bad candidate never aborts tournament
        for entry in target_entries:
            try:
                proposals = entry.fn(env, None)
            except (SyntaxError, ImportError) as exc:
                candidates.append(
                    _make_failed_candidate(
                        entry.tactic_id,
                        backend=backend,
                        failure_stage="import",
                        failure_code="E_TACTIC_IMPORT_ERROR",
                        failure_reason=f"{type(exc).__name__}: {exc}",
                        source_plugin=entry.source,
                    )
                )
                continue
            except Exception as exc:
                code = str(getattr(exc, "code", "E_TACTIC_EXEC_FAILED"))
                stage = "budget" if "BUDGET" in code or "OOM" in code else "static_gate"
                candidates.append(
                    _make_failed_candidate(
                        entry.tactic_id,
                        backend=backend,
                        failure_stage=stage,
                        failure_code=code,
                        failure_reason=f"{type(exc).__name__}: {exc}",
                        source_plugin=entry.source,
                    )
                )
                continue

            if not proposals:
                # Some Tier-2 tactics return [] when shape does not match their applicability (e.g. 1x1 fastpath on 3x3)
                if not tournament_mode:
                    candidates.append(
                        _make_failed_candidate(
                            entry.tactic_id,
                            backend=backend,
                            failure_stage="budget",
                            failure_code="E_TACTIC_INAPPLICABLE",
                            failure_reason=f"Tactic {entry.tactic_id!r} returned 0 proposals for shape {shape_key!r}",
                            source_plugin=entry.source,
                        )
                    )
                continue

            for prop in proposals:
                rec = _evaluate_single_proposal(
                    canon_op,
                    shape_key,
                    params,
                    env,
                    prop,
                    source_plugin=entry.source,
                    sku_name=sku_name,
                    ca_preset=ca_preset,
                    backend=backend,
                    isa=isa,
                    seed=seed,
                    post_exec_hook=post_exec_hook,
                )
                candidates.append(rec)

    # Deterministic ranking: passing first by (ca_cycles, ddr_read_bytes, tactic_id), then failing by tactic_id
    passing = [c for c in candidates if c["overall_pass"]]
    failing = [c for c in candidates if not c["overall_pass"]]
    passing.sort(key=lambda c: (int(c["ca_cycles"]), int(c["ddr_read_bytes"]), str(c["tactic_id"])))
    failing.sort(key=lambda c: str(c["tactic_id"]))
    ordered_candidates = passing + failing

    winner = passing[0] if passing else None
    winner_id = winner["tactic_id"] if winner is not None else None

    ranked_slice = passing[:top_k] if (top_k is not None and top_k > 0) else passing
    top_k_ranking = [
        {
            "rank": idx + 1,
            "tactic_id": c["tactic_id"],
            "ca_cycles": c["ca_cycles"],
            "est_mfu": c["est_mfu"],
        }
        for idx, c in enumerate(ranked_slice)
    ]

    # Mode 3: Atomic TacticCostCache v1.0 persistence (only on passing winner; refuse corrupt/poisoned files)
    cache_write_status: Dict[str, Any] = {
        "requested": write_cache is not None,
        "written": False,
        "target_path": str(write_cache) if write_cache is not None else None,
        "cache_key": None,
        "error": None,
    }
    exit_code = 0 if winner is not None else 1

    if write_cache is not None:
        if winner is None:
            cache_write_status["error"] = "No passing candidate; existing cache preserved byte-for-byte"
            exit_code = 1
        else:
            if backend == "pv":
                v_backends: Tuple[str, ...] = ("pv",)
            elif backend == "rtl":
                v_backends = ("rtl_k8", "rtl_k2")
            else:
                v_backends = ("pv", "rtl_k8", "rtl_k2")
            try:
                cost_entry = CalibratedTacticCost(
                    sku_name=sku_name,
                    op_kind=canon_op,
                    tactic_id=str(winner["tactic_id"]),
                    shape_key=shape_key,
                    ca_cycles=int(winner["ca_cycles"]),
                    est_mfu=float(winner["est_mfu"]),
                    pct_of_roofline=float(winner["pct_of_roofline"]),
                    bottleneck_class=str(winner["bottleneck_class"]),
                    sku_sha256=sku_sha,
                    isa_sha256=isa_sha,
                    ca_preset=ca_preset,
                    verified_backends=v_backends,
                    tail_sentinel_0xde_ok=True,
                    source_plugin=str(winner.get("source_plugin", "builtin")),
                )
                TacticCostCache.upsert_and_save_atomic(Path(write_cache), cost_entry)
                cache_write_status["written"] = True
                cache_write_status["cache_key"] = cost_entry.disk_key
            except TacticCostCacheError as exc:
                cache_write_status["written"] = False
                cache_write_status["error"] = str(exc)
                print(f"[ANTI-POISON] Refused writing cache {write_cache}: {exc}", file=sys.stderr)
                exit_code = 1

    report: Dict[str, Any] = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "run_meta": {
            "mode": "plugin",
            "sku_name": sku_name,
            "sku_sha256": sku_sha,
            "isa_sha256": isa_sha,
            "ca_preset": ca_preset,
            "backend": backend,
            "op_kind": canon_op,
            "shape_key": shape_key,
            "top_k": top_k,
        },
        "winner_tactic_id": winner_id,
        "top_k_ranking": top_k_ranking,
        "cache_write_status": cache_write_status,
        "candidates": ordered_candidates,
    }
    if plugin_warnings:
        report["warnings"] = plugin_warnings
    return report, exit_code


def evaluate_npub_artifact(
    npub_path: Path,
    op_kind: str,
    shape_arg: str,
    *,
    sku_name: str = "GEN1_4T",
    ca_preset: str = "asic",
    backend: str = "pv",
) -> Tuple[Dict[str, Any], int]:
    """Read-only evaluation of an external `.npub` binary (CRC32 + StaticGate + CA + Roofline + Hints; never writes cache).

    Strict honesty invariant (4.2_kernel_qa_lld.md §6.3.1):
      - `static_gate_pass` is computed by disassembling `cmd_bytes` and running real `verify_static_gates()`.
      - Unexecuted numerical/sentinel checks on anonymous `.npub` blobs MUST be reported as `None` (JSON `null`),
        NEVER fabricated as `True`.
    """
    canon_op, shape_key, params = parse_cli_shape_spec(op_kind, shape_arg)
    sku_sha = get_default_sku_sha256()
    isa_sha = get_default_isa_sha256()
    isa = IsaSpec.load_default()

    blob = Path(npub_path).read_bytes()
    hdr, cmd_bytes, _wgt_bytes, const_bytes = unpack_npub(blob)

    # Real disassembly + 3.2c static gate check (never fabricate static_gate_pass=True)
    static_gate_pass = False
    failure_stage: Optional[str] = None
    failure_code: Optional[str] = None
    failure_reason: Optional[str] = None
    if len(cmd_bytes) == 0 or (len(cmd_bytes) % 8 != 0):
        failure_stage = "static_gate"
        failure_code = "E_CG_INVALID_CMD_STREAM"
        failure_reason = f".npub cmd_bytes length={len(cmd_bytes)} must be positive multiple of 8"
    else:
        try:
            words = [
                int.from_bytes(cmd_bytes[i : i + 8], "little")
                for i in range(0, len(cmd_bytes), 8)
            ]
            disasm_ops = [disassemble_u64(w, isa) for w in words]
            gate_report = verify_static_gates(
                disasm_ops,
                isa,
                sku_name=sku_name,
                const_size=len(const_bytes) if const_bytes else None,
                arena_size=hdr.arena_size if hdr.arena_size > 0 else None,
            )
            static_gate_pass = bool(gate_report.passed)
            if not static_gate_pass:
                failure_stage = "static_gate"
                failure_code = "E_CG_STATIC_GATE"
                failure_reason = "; ".join(getattr(gate_report, "errors", ())) or "Static gate failed"
        except (CompilerError, ValueError) as exc:
            static_gate_pass = False
            failure_stage = "static_gate"
            failure_code = str(getattr(exc, "code", "E_CG_STATIC_GATE"))
            failure_reason = str(exc)

    ca_cycles = 0
    pipe_cycles: Dict[str, int] = {k: 0 for k in _REQUIRED_PIPE_KEYS}
    l1_conflict_pct = 0.0
    ddr_read_bytes = 0
    ddr_write_bytes = 0
    ddr_total_bytes = 0
    roofline_cycles = 0
    pct_of_roofline = 0.0
    est_mfu = 0.0
    bottleneck_class = "COMPUTE_BOUND"
    hints: List[Dict[str, Any]] = []

    if static_gate_pass:
        ca = CaModel.from_sku(sku_name, ca_preset=ca_preset)
        eff_macs = None
        if canon_op == "gemm_int8":
            eff_macs = int(params["M"]) * int(params["K"]) * int(params["N"])
        try:
            ca_res = ca.simulate_cmd_bytes(
                cmd_bytes, meta=WorkloadMeta(name=Path(npub_path).name, effective_macs=eff_macs)
            )
            rf = None
            if canon_op != "concat_int8":
                rf_shape = (
                    (int(params["M"]), int(params["N"]))
                    if canon_op in ("bias_add_int8", "relu_int8", "residual_add_int8") and "M" in params
                    else shape_key
                )
                rf = compute_roofline(sku_name, canon_op, rf_shape, dtype="INT8")
            snap = ca_res.to_eval_telemetry(
                rf, op_kind=canon_op, shape_key=shape_key, tactic_id=Path(npub_path).name
            )
            ca_cycles = snap.ca_cycles
            pipe_cycles = dict(snap.pipe_cycles)
            l1_conflict_pct = snap.l1_conflict_pct
            ddr_read_bytes = snap.ddr_read_bytes
            ddr_write_bytes = snap.ddr_write_bytes
            ddr_total_bytes = snap.ddr_total_bytes
            roofline_cycles = snap.roofline_cycles
            pct_of_roofline = snap.pct_of_roofline
            est_mfu = snap.est_mfu
            bottleneck_class = snap.bottleneck_class
            hints = generate_actionable_hints(
                bottleneck_class=snap.bottleneck_class,
                ca_cycles=snap.ca_cycles,
                pipe_cycles=snap.pipe_cycles,
                l1_conflict_pct=snap.l1_conflict_pct,
                ddr_read_bytes=snap.ddr_read_bytes,
                overall_pass=True,
            )
        except Exception as exc:
            static_gate_pass = False
            failure_stage = "static_gate"
            failure_code = str(getattr(exc, "code", type(exc).__name__))
            failure_reason = str(exc)

    overall_pass = bool(static_gate_pass)
    tactic_label = Path(npub_path).name
    cand = {
        "tactic_id": tactic_label,
        "source_plugin": f"npub:{npub_path}",
        "static_gate_pass": static_gate_pass,
        "pv_pass": None,
        "rtl_pass": None,
        "tail_sentinel_0xde_ok": None,
        "overall_pass": overall_pass,
        "failure_stage": failure_stage,
        "failure_code": failure_code,
        "failure_reason": failure_reason,
        "cmd_bytes": len(cmd_bytes),
        "ca_cycles": ca_cycles,
        "pipe_cycles": pipe_cycles,
        "l1_conflict_pct": l1_conflict_pct,
        "ddr_read_bytes": ddr_read_bytes,
        "ddr_write_bytes": ddr_write_bytes,
        "ddr_total_bytes": ddr_total_bytes,
        "roofline_cycles": roofline_cycles,
        "pct_of_roofline": pct_of_roofline,
        "est_mfu": est_mfu,
        "bottleneck_class": bottleneck_class,
        "actionable_hints": hints,
    }
    report = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "run_meta": {
            "mode": "npub",
            "npub": str(npub_path),
            "sku_name": sku_name,
            "sku_sha256": sku_sha,
            "isa_sha256": isa_sha,
            "ca_preset": ca_preset,
            "backend": backend,
            "op_kind": canon_op,
            "shape_key": shape_key,
            "top_k": 1,
        },
        "winner_tactic_id": tactic_label if overall_pass else None,
        "top_k_ranking": (
            [{"rank": 1, "tactic_id": tactic_label, "ca_cycles": ca_cycles, "est_mfu": est_mfu}]
            if overall_pass
            else []
        ),
        "cache_write_status": {"requested": False, "written": False, "target_path": None, "cache_key": None, "error": None},
        "candidates": [cand],
    }
    return report, (0 if overall_pass else 1)


def evaluate_gemm_candidate(
    shape: Tuple[int, int, int],
    sku_name: str = "GEN1_4T",
    preset: str = "asic",
    seed: int = 42,
) -> Dict[str, Any]:
    """Backward-compatible helper evaluating a single GEMM shape via the OPT-EVAL-AI-LOOP harness."""
    m, k, n = shape
    report, _ = evaluate_plugin_tournament(
        op_kind="gemm_int8",
        shape_arg=f"{m},{k},{n}",
        sku_name=sku_name,
        ca_preset=preset,
        backend="pv",
        tactic_id="tier1_fallback",
        seed=seed,
    )
    cand = report["candidates"][0]
    return {
        "mode": "candidate_gemm",
        "sku": sku_name,
        "preset": preset,
        "op_kind": "gemm_int8",
        "shape": list(shape),
        "static_gate_pass": cand["static_gate_pass"],
        "pv_pass": cand["pv_pass"],
        "tail_sentinel_0xde_ok": cand["tail_sentinel_0xde_ok"],
        "ca_cycles": cand["ca_cycles"],
        "ca_mfu": cand["est_mfu"],
        "ca_bottleneck": cand["bottleneck_class"],
        "roofline_cycles": cand["roofline_cycles"],
        "pct_of_roofline": cand["pct_of_roofline"],
        "overall_pass": cand["overall_pass"],
        "actionable_hints": cand["actionable_hints"],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Edge-AI NPU Single-Command Automated Kernel Evaluation & OPT-EVAL-AI-LOOP Harness "
            "(Single-Tactic / Plugin Tournament / Atomic TacticCostCache v1.0 / Read-Only .npub)."
        )
    )
    parser.add_argument(
        "--op",
        default="gemm_int8",
        help=(
            "Operator kind (canonical names: "
            + ", ".join(CANONICAL_OP_KINDS)
            + "; short aliases such as conv2d, dwconv, maxpool2d, resize, silu_lut, concat auto-normalized)."
        ),
    )
    parser.add_argument(
        "--shape",
        required=True,
        help="Canonical ASCII shape_key (e.g. 1x16x16x16_k3x3_oc16_s1_p1) or comma-separated dims (e.g. 16,64,64).",
    )
    parser.add_argument(
        "--tactic-module",
        "--tactic-file",
        dest="tactic_modules",
        action="append",
        default=[],
        help="External Python @register_tactic plugin module path (repeatable; alias: --tactic-file).",
    )
    parser.add_argument(
        "--tactic-id",
        default=None,
        help="Specific registered tactic ID to evaluate, or 'all' to run tournament ranking mode.",
    )
    parser.add_argument(
        "--all-tactics",
        action="store_true",
        help="Run tournament ranking across all built-in and external tactics registered for --op.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Limit top_k_ranking summary to the top K passing candidates (candidates[] retains all).",
    )
    parser.add_argument(
        "--npub",
        type=Path,
        default=None,
        help="Read-only evaluation of a precompiled .npub binary (STRICTLY mutually exclusive with --write-cache).",
    )
    parser.add_argument(
        "--sku",
        default="GEN1_4T",
        choices=sorted(SKUS.keys()),
        help="Target SKU profile from arch/configs/npu_sku_params.jsonc (default: GEN1_4T).",
    )
    parser.add_argument(
        "--ca-preset",
        "--preset",
        dest="ca_preset",
        default="asic",
        choices=sorted(CA_PRESETS.keys()),
        help="CA Model microarchitecture timing preset (default: asic; alias: --preset).",
    )
    parser.add_argument(
        "--backend",
        default="pv",
        choices=list(_VALID_BACKENDS),
        help="Numerical verification backend: pv | rtl | both (default: pv).",
    )
    parser.add_argument(
        "--write-cache",
        type=Path,
        default=None,
        help="Atomically persist passing winner to TacticCostCache v1.0 JSON (forbidden with --npub).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to write the full structured schema_version='1.0' evaluation JSON.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed for synthetic input/weight generation (default: 42).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Hard mutual-exclusion lock: --npub and --write-cache MUST immediately fail with exit code 2
    if args.npub is not None and args.write_cache is not None:
        print(
            "[E_CLI_MUTEX] --npub and --write-cache are strictly mutually exclusive: "
            "anonymous .npub artifacts cannot be written into TacticCostCache v1.0.",
            file=sys.stderr,
        )
        return 2

    if args.top_k is not None and args.top_k <= 0:
        print(f"[E_CLI_INVALID] --top-k must be a positive integer, got {args.top_k}", file=sys.stderr)
        return 2

    try:
        if args.npub is not None:
            report, rc = evaluate_npub_artifact(
                args.npub,
                args.op,
                args.shape,
                sku_name=args.sku,
                ca_preset=args.ca_preset,
                backend=args.backend,
            )
        else:
            report, rc = evaluate_plugin_tournament(
                op_kind=args.op,
                shape_arg=args.shape,
                sku_name=args.sku,
                ca_preset=args.ca_preset,
                backend=args.backend,
                tactic_id=args.tactic_id,
                all_tactics=args.all_tactics,
                tactic_modules=args.tactic_modules,
                top_k=args.top_k,
                write_cache=args.write_cache,
                seed=args.seed,
            )
    except ValueError as exc:
        print(f"[E_CLI_INVALID] {exc}", file=sys.stderr)
        return 2

    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
