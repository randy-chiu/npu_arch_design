"""3.2c Two-Pass Shadow CSR Optimizer (LICM + Kill-Set Redundant Elimination + G0 Write Guard).

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §4.2.1, §4.2.2, §4.3
Contracts: arch/configs/npu_isa_v1.jsonc, arch/specs/npu_isa_v1.md
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.kernels.base import KernelOp


def _find_loop_pairs(ops: List[KernelOp]) -> List[Tuple[int, int, int]]:
    """Return list of (begin_idx, end_idx, lvl) for all matched LOOP_BEGIN..LOOP_END pairs."""
    stack: List[Tuple[int, int]] = []
    pairs: List[Tuple[int, int, int]] = []
    for i, op in enumerate(ops):
        if op.mnemonic == "LOOP_BEGIN":
            lvl = int(op.flags.get("lvl", 0))
            stack.append((i, lvl))
        elif op.mnemonic == "LOOP_END":
            lvl = int(op.flags.get("lvl", 0))
            if not stack or stack[-1][1] != lvl:
                raise CompilerError("E_CG_LOOP_ERR", "codegen", f"Mismatched LOOP_END lvl={lvl} at pc={i}")
            b_idx, _ = stack.pop()
            pairs.append((b_idx, i, lvl))
    if stack:
        raise CompilerError("E_CG_LOOP_ERR", "codegen", f"Unclosed LOOP_BEGIN at pc={stack[-1][0]}")
    return pairs


def _recompute_loop_offsets(ops: List[KernelOp]) -> List[KernelOp]:
    """Update every LOOP_BEGIN.src0 = (end_idx - begin_idx) = body_len + 1."""
    pairs = _find_loop_pairs(ops)
    begin_to_off = {b: (e - b) for b, e, _ in pairs}
    out: List[KernelOp] = []
    for i, op in enumerate(ops):
        if i in begin_to_off:
            out.append(
                KernelOp(
                    mnemonic=op.mnemonic,
                    flags=dict(op.flags),
                    dst=op.dst,
                    src0=begin_to_off[i],
                    src1=op.src1,
                    imm48=op.imm48,
                    csr_id=op.csr_id,
                    comment=op.comment,
                )
            )
        else:
            out.append(op)
    return out


def _csr_may_be_read_by(cid: int, op: KernelOp) -> bool:
    """Return True if `op` may consume (or conservatively alias) Shadow CSR `cid`."""
    m = op.mnemonic
    if m in ("NOP", "SET_EVENT", "WAIT_EVENT", "AGU_INIT", "AGU_STEP", "MOVI", "CFG_SETI", "HALT"):
        return False
    if m in ("LOOP_BEGIN", "LOOP_END", "CFG_SET"):
        return True
    if 0x08 <= cid <= 0x0F:
        return m in ("PPU_STORE", "VEC_QUANT")
    if cid == 0x10:
        return m.startswith("TMA_")
    if cid == 0x11:
        return m == "MXU_GEMM"
    if cid in (0x12, 0x13):
        return m == "TMA_KV_APPEND"
    if 0x18 <= cid <= 0x1D:
        return m in ("TMA_LOAD_2D", "TMA_LOAD_IM2COL", "TMA_RESIZE", "TMA_GATHER")
    if 0x20 <= cid <= 0x22:
        return m in ("TMA_STORE_2D", "TMA_COPY_L1", "TMA_SCATTER")
    if cid == 0x28:
        return m in ("MXU_GEMM", "PPU_STORE", "ACC_RESCALE")
    if cid == 0x29:
        return m == "PPU_STORE"
    if cid == 0x30:
        return m.startswith("VEC_")
    return True


def optimize_csrs(ops: List[KernelOp], isa: IsaSpec, *, phase2a2: bool = True) -> List[KernelOp]:
    """Run G0 host-only & Phase 2A-2 CSR check + Pass A (LICM) + Pass B (Kill-set differential elimination)."""
    # 0. Strict G0 / Phase 2A-2 CSR legality check before any transformation
    #    - CSR_QUANT_0..3 allows scale_is_fp16 == 1 && shift_amt == 0
    #    - CSR_TMA_LD_AUX0..2 (0x1B..0x1D) allows full 48-bit at CFG_SETI beat
    for i, op in enumerate(ops):
        if op.mnemonic == "CFG_SETI":
            cid = op.csr_id if op.csr_id is not None else int(op.flags.get("csr_id", -1))
            isa.validate_csr_payload(cid, op.imm48, phase2a2=phase2a2)

    cur = list(ops)

    # Pass A: Loop-Invariant Code Motion (innermost loops first)
    changed = True
    while changed:
        changed = False
        pairs = sorted(_find_loop_pairs(cur), key=lambda p: (p[1] - p[0]))
        for b_idx, e_idx, _ in pairs:
            if cur[b_idx].dst == 0 or cur[b_idx].flags.get("dyn_sreg_cnt", 0):
                continue
            writes_by_csr: Dict[int, List[int]] = {}
            for j in range(b_idx + 1, e_idx):
                op = cur[j]
                if op.mnemonic == "CFG_SETI":
                    cid = op.csr_id if op.csr_id is not None else int(op.flags["csr_id"])
                    writes_by_csr.setdefault(cid, []).append(j)
            # Hoist any CSR written with a single constant value across the entire loop body,
            # ONLY if no consumer of that CSR executes inside the loop before the first write
            # (otherwise iteration 0 would observe the hoisted value instead of the pre-loop value).
            hoist_indices: List[int] = []
            for cid, idxs in writes_by_csr.items():
                vals = {cur[k].imm48 for k in idxs}
                if len(vals) == 1:
                    first_w = idxs[0]
                    if not any(_csr_may_be_read_by(cid, cur[k]) for k in range(b_idx + 1, first_w)):
                        hoist_indices.extend(idxs)
            if hoist_indices:
                hoist_set = set(hoist_indices)
                # Keep one canonical CFG_SETI per hoisted csr_id right before LOOP_BEGIN
                hoisted_ops: List[KernelOp] = []
                seen_cid: Set[int] = set()
                for k in sorted(hoist_indices):
                    cid = cur[k].csr_id if cur[k].csr_id is not None else int(cur[k].flags["csr_id"])
                    if cid not in seen_cid:
                        seen_cid.add(cid)
                        hoisted_ops.append(cur[k])
                cur = (
                    cur[:b_idx]
                    + hoisted_ops
                    + [cur[k] for k in range(b_idx, e_idx + 1) if k not in hoist_set]
                    + cur[e_idx + 1 :]
                )
                changed = True
                break

    # Pass B: Kill-Set aware differential CSR elimination
    pairs = _find_loop_pairs(cur)
    loop_kills: Dict[int, Set[int]] = {}
    for b_idx, e_idx, _ in pairs:
        ks: Set[int] = set()
        for j in range(b_idx + 1, e_idx):
            if cur[j].mnemonic == "CFG_SETI":
                cid = cur[j].csr_id if cur[j].csr_id is not None else int(cur[j].flags["csr_id"])
                ks.add(cid)
            elif cur[j].mnemonic == "CFG_SET":
                ks.add(cur[j].dst & 0x3F)
        loop_kills[b_idx] = ks

    shadow: Dict[int, Optional[int]] = {}
    loop_stack: List[Tuple[int, bool]] = []
    out: List[KernelOp] = []
    for i, op in enumerate(cur):
        if op.mnemonic == "LOOP_BEGIN":
            may_skip = op.dst == 0 or bool(op.flags.get("dyn_sreg_cnt", 0))
            loop_stack.append((i, may_skip))
            # Invalidate every CSR modified anywhere inside the loop before entering body
            for cid in loop_kills.get(i, ()):
                shadow[cid] = None
            out.append(op)
        elif op.mnemonic == "LOOP_END":
            b_idx, may_skip = loop_stack.pop()
            # If the loop may execute 0 times (cnt==0 or dyn_sreg_cnt==1), post-loop CSR values are unknown
            if may_skip:
                for cid in loop_kills.get(b_idx, ()):
                    shadow[cid] = None
            out.append(op)
        elif op.mnemonic == "CFG_SET":
            shadow[op.dst & 0x3F] = None
            out.append(op)
        elif op.mnemonic == "CFG_SETI":
            cid = op.csr_id if op.csr_id is not None else int(op.flags["csr_id"])
            if shadow.get(cid) == op.imm48:
                continue  # Redundant write eliminated
            shadow[cid] = op.imm48
            out.append(op)
        else:
            out.append(op)

    return _recompute_loop_offsets(out)
