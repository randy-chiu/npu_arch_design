"""3.2c SSOT 64-bit Assembler/Disassembler & End-to-End `.onnx -> .npub` Compilation Driver.

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §2.2, §2.3, §6.2, §6.2.1, §6.2.2, §6.3
Contracts: arch/configs/npu_isa_v1.jsonc, sw/compiler/ir/op_contract.py, sw/compiler/ir/machine_ir.py, sw/compiler/ir/npub_format.py
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from sw.compiler.frontend.onnx_importer import TensorDataStore, import_onnx
from sw.compiler.frontend.partitioner import CapabilityTable, partition_graph_acyclic
from sw.compiler.ir.graph_ir import GraphIR
from sw.compiler.ir.machine_ir import CAP_IM2COL, CAP_INT8, MachineInsn, MachineProgram
from sw.compiler.ir.npub_format import NpubHeader, pack_lut_const_blob, pack_npub, unpack_npub
from sw.compiler.ir.op_contract import KernelSegment
from sw.compiler.ir.schedule_ir import ScheduleIR, TileSpec
from sw.compiler.isa_spec import CompilerError, IsaSpec
from sw.compiler.midend.graph_fusion import fuse_graph
from sw.compiler.midend.quantizer import QuantConfig, quantize_graph
from sw.kernels.base import KernelOp
from sw.kernels.registry import emit_kernel, emit_kernel_segment

from .csr_optimizer import optimize_csrs
from .loop_agu_lower import lower_to_schedule_ir
from .pipe_scheduler import schedule_tiles
from .static_gate import GateReport, verify_static_gates
from .weight_packer import PackedWeightLayout


@dataclass
class CompileArtifacts:
    graph_ir: GraphIR
    quant_data: TensorDataStore
    schedule_ir: ScheduleIR
    weight_layout: PackedWeightLayout
    arena_size: int
    kernel_ops: List[KernelOp]
    gate_report: GateReport
    program: MachineProgram
    npub_header: NpubHeader


def assemble_ops(
    ops: List[KernelOp],
    isa: IsaSpec,
    subgraph_id: str = "sg0",
    *,
    iter1_p1_only: Optional[bool] = None,
    phase2a2_only: bool = True,
) -> MachineProgram:
    """Encode symbolic KernelOp list into frozen MachineProgram using JSONC SSOT (zero magic numbers).

    Whitelist mode:
      - default (`iter1_p1_only=None, phase2a2_only=True`): Phase 2A-2 24 active instructions.
      - explicit `iter1_p1_only=True`: strict legacy Iter-1 19-insn P1 whitelist.
      - explicit `iter1_p1_only=False` (or `phase2a2_only=False`): all 39 frozen ISA v1.0 instructions.
    """
    if iter1_p1_only is True:
        strict_iter1 = True
        phase2a2_mode = False
        enforce_whitelist = True
    elif iter1_p1_only is False:
        strict_iter1 = False
        phase2a2_mode = True
        enforce_whitelist = False
    else:
        strict_iter1 = False
        phase2a2_mode = True
        enforce_whitelist = bool(phase2a2_only)

    insns: List[MachineInsn] = []
    for pc, op in enumerate(ops):
        desc = isa.get_insn(op.mnemonic)
        if enforce_whitelist:
            allowed = isa.is_iter1_p1_allowed(op.mnemonic) if strict_iter1 else isa.is_phase2a2_allowed(op.mnemonic)
            if not allowed:
                stage_lbl = "Iter-1 P1" if strict_iter1 else "Phase 2A-2 24-insn active"
                raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: {op.mnemonic!r} not in {stage_lbl} set")
        if op.mnemonic == "CFG_SETI":
            cid = op.csr_id if op.csr_id is not None else int(op.flags.get("csr_id", -1))
            isa.validate_csr_payload(cid, op.imm48, phase2a2=phase2a2_mode)
            mi = MachineInsn(
                mnemonic="CFG_SETI",
                class_id=desc.class_id,
                opcode=desc.opcode,
                flags=cid & 0x3F,
                imm48=op.imm48 & 0xFFFF_FFFF_FFFF,
            )
        else:
            flags_u6 = isa.pack_flags(op.mnemonic, op.flags)
            mi = MachineInsn(
                mnemonic=op.mnemonic,
                class_id=desc.class_id,
                opcode=desc.opcode,
                flags=flags_u6,
                dst=op.dst & 0xFFFF,
                src0=op.src0 & 0xFFFF,
                src1=op.src1 & 0xFFFF,
            )
            word = mi.encode_u64()
            if word & isa.rsvd_zero_mask(op.mnemonic, flags_u6):
                raise CompilerError(
                    "E_CG_RSVD_NONZERO", "codegen", f"pc={pc}: {op.mnemonic} encoded word {word:#018x} violates rsvd(0)"
                )
        insns.append(mi)
    return MachineProgram(subgraph_id=subgraph_id, insns=insns)


def infer_req_cap_mask(prog: MachineProgram, gate_report: Optional[GateReport] = None) -> int:
    """Derive `.npub` req_cap_mask: `0x01` baseline or `0x21 (CAP_INT8 | CAP_IM2COL)` for Vision/LUT ops.

    Strictly never sets `CAP_FP16 (0x02)` in Phase 2A-2 (3.2c LLD §6.2.2).
    """
    mask = prog.infer_req_cap_mask()
    if gate_report is not None:
        mask |= gate_report.req_cap_mask
    # Ensure only CAP_INT8 and optional CAP_IM2COL are set in Phase 2A-2
    return (mask & (CAP_INT8 | CAP_IM2COL)) | CAP_INT8


def pack_program_to_npub(
    ops: List[KernelOp],
    isa: IsaSpec,
    *,
    wgt_bytes: bytes = b"",
    const_bytes: bytes = b"",
    lut_tables: Sequence[Tuple[str, bytes]] = (),
    arena_size: int = 0,
    kv_size: int = 0,
    sku_name: str = "GEN1_4T",
    subgraph_id: str = "sg0",
    ext_base5_min_bytes: int = 0,
) -> Tuple[bytes, GateReport, MachineProgram, NpubHeader]:
    """Unavoidable StaticGate -> SSOT 64-bit Assemble -> .npub Pack helper (supports EXT_BASE[5/6] fences)."""
    lut_offsets: Tuple[int, ...] = ()
    eff_const = const_bytes
    if lut_tables:
        if eff_const:
            raise ValueError("Specify either raw const_bytes or lut_tables, not both")
        eff_const, off_map = pack_lut_const_blob(lut_tables)
        lut_offsets = tuple(off_map.values())

    gate_report = verify_static_gates(
        ops,
        isa,
        sku_name=sku_name,
        const_size=len(eff_const) if (lut_tables or eff_const) else None,
        arena_size=arena_size if arena_size > 0 else None,
    )
    prog = assemble_ops(ops, isa, subgraph_id=subgraph_id)
    req_cap_mask = infer_req_cap_mask(prog, gate_report)
    e0, e1, e2 = gate_report.ext_io_min_bytes
    if ext_base5_min_bytes > e1:
        e1 = ext_base5_min_bytes

    npub_blob = pack_npub(
        prog.to_bytes(),
        wgt_bytes=wgt_bytes,
        const_bytes=eff_const,
        isa_major=isa.isa_version["major"],
        isa_minor=isa.isa_version["minor"],
        req_cap_mask=req_cap_mask,
        arena_size=arena_size,
        kv_size=kv_size,
        ext_io_min_bytes=(e0, e1, e2),
        lut_offsets=lut_offsets,
    )
    hdr, _, _, _ = unpack_npub(npub_blob)
    return npub_blob, gate_report, prog, hdr


def disassemble_u64(word: int, isa: IsaSpec) -> KernelOp:
    """Lossless 64-bit SSOT disassembler (round-trips 100% with assemble_ops)."""
    class_id = (word >> 60) & 0xF
    opcode = (word >> 54) & 0x3F
    flags_u6 = (word >> 48) & 0x3F
    desc = isa.get_insn_by_encoding(class_id, opcode)
    if desc.mnemonic == "CFG_SETI":
        imm48 = word & 0xFFFF_FFFF_FFFF
        return KernelOp(
            mnemonic="CFG_SETI",
            flags={"csr_id": flags_u6},
            imm48=imm48,
            csr_id=flags_u6,
        )
    if word & isa.rsvd_zero_mask(desc.mnemonic, flags_u6):
        raise CompilerError("E_CG_RSVD_NONZERO", "codegen", f"Disasm {desc.mnemonic} word {word:#018x} has non-zero rsvd(0)")
    dst = (word >> 32) & 0xFFFF
    src0 = (word >> 16) & 0xFFFF
    src1 = word & 0xFFFF
    return KernelOp(
        mnemonic=desc.mnemonic,
        flags=isa.unpack_flags(desc.mnemonic, flags_u6),
        dst=dst,
        src0=src0,
        src1=src1,
    )


def _emit_tile_segment(tile: TileSpec) -> Union[KernelSegment, List[KernelOp]]:
    """Emit explicit-anchor KernelSegment via 3.1; gracefully fall back to legacy emit() if absent."""
    try:
        return emit_kernel_segment(tile)
    except AttributeError:
        return emit_kernel(tile)


def compile_onnx_to_npub(
    onnx_bytes_or_path: Union[bytes, str],
    calib_inputs: List[Dict[str, List[float]]],
    *,
    sku_name: str = "GEN1_4T",
    quant_cfg: QuantConfig = QuantConfig(),
    model_name: Optional[str] = None,
    cost_cache: Optional[Any] = None,
    ca_preset: str = "asic",
) -> Tuple[bytes, CompileArtifacts]:
    """Full compilation pipeline: real `.onnx` -> GraphIR -> Fusion -> Quant ->
    ScheduleIR -> 3.1 Kernels -> Cross-Tile/LUT Sync -> CSR Opt -> Static Gate -> `.npub`."""
    isa = IsaSpec.load_default()

    # Pass 1: Real .onnx binary import & acyclic partitioning
    raw_graph, raw_data = import_onnx(onnx_bytes_or_path, model_name=model_name)
    cap_table = CapabilityTable(isa, sku_name=sku_name)
    part_graph = partition_graph_acyclic(raw_graph, cap_table)
    npu_sgs = [sg for sg in part_graph.subgraphs if sg.target == "NPU"]
    if len(npu_sgs) != 1 or len(part_graph.subgraphs) != 1:
        raise CompilerError(
            "E_FE_UNSUPPORTED_OP",
            "frontend",
            f"Single-subgraph .npub expects 1 pure-NPU subgraph, got {[(s.subgraph_id, s.target) for s in part_graph.subgraphs]}",
        )

    # Pass 2: Operator Fusion (Option A: Act -> ResAdd) & Static Quantization
    fused_graph, fused_data = fuse_graph(part_graph, raw_data)
    quant_graph, quant_data = quantize_graph(fused_graph, fused_data, calib_inputs, cfg=quant_cfg)

    # Pass 3-4: Cost Model (with optional Level-2 TacticCostCache), Tiling, Weight/LUT Packing, L1/DDR Arena, ScheduleIR
    sg = quant_graph.subgraphs[0]
    lower_kw: Dict[str, Any] = {"sku_name": sku_name, "isa": isa, "cost_cache": cost_cache}
    lower_params = inspect.signature(lower_to_schedule_ir).parameters
    if "ca_preset" in lower_params:
        lower_kw["ca_preset"] = ca_preset
    if "sku_sha256" in lower_params:
        lower_kw["sku_sha256"] = isa.sku_canonical_sha256
    if "isa_sha256" in lower_params:
        lower_kw["isa_sha256"] = isa.isa_canonical_sha256
    sched_ir, wgt_layout, arena_size = lower_to_schedule_ir(sg, quant_graph.tensors, quant_data, **lower_kw)

    # 3.1 Micro-Kernel Emission (strictly unidirectional consumption of frozen TileSpec -> KernelSegment)
    tile_segments = [_emit_tile_segment(tile) for tile in sched_ir.tiles]

    # Pass 5: Cross-Tile/Layer & LUT_SRAM Event Sync (SyncAnchor-first) + Two-Pass Shadow CSR Opt + Static Gate
    spliced_ops = schedule_tiles(tile_segments, sched_ir.tiles, append_halt=True)
    opt_ops = optimize_csrs(spliced_ops, isa)
    const_bytes = wgt_layout.const_bytes
    gate_report = verify_static_gates(
        opt_ops,
        isa,
        sku_name=sku_name,
        const_size=len(const_bytes) if const_bytes else None,
        arena_size=arena_size if arena_size > 0 else None,
    )

    # Pass 6: SSOT 64-bit Assembly & Frozen .npub Container Packing (CAP_IM2COL + 8-slot fences)
    prog = assemble_ops(opt_ops, isa, subgraph_id=sg.subgraph_id)
    cmd_bytes = prog.to_bytes()
    req_cap_mask = infer_req_cap_mask(prog, gate_report)

    e0, e1, e2 = gate_report.ext_io_min_bytes
    sched_ir.validate_outputs()
    ext_base5_allocs = [a for a in sched_ir.ddr_allocs if a.ext_base_id == 5]
    if len(ext_base5_allocs) >= 2:
        ext_base5_total = sched_ir.ext_base5_total_bytes()
        if ext_base5_total > e1:
            e1 = ext_base5_total

    raw_lut_offsets = getattr(wgt_layout, "lut_offsets", None)
    lut_offsets: Tuple[int, ...] = (
        tuple(raw_lut_offsets.values())
        if isinstance(raw_lut_offsets, dict)
        else tuple(raw_lut_offsets or ())
    )

    npub_blob = pack_npub(
        cmd_bytes,
        wgt_bytes=wgt_layout.wgt_bytes,
        const_bytes=const_bytes,
        isa_major=isa.isa_version["major"],
        isa_minor=isa.isa_version["minor"],
        req_cap_mask=req_cap_mask,
        arena_size=arena_size,
        kv_size=0,
        ext_io_min_bytes=(e0, e1, e2),
        lut_offsets=lut_offsets,
    )
    # Self-verify CRC32 + 64B alignment via frozen unpack_npub
    hdr, _, _, _ = unpack_npub(npub_blob)

    artifacts = CompileArtifacts(
        graph_ir=quant_graph,
        quant_data=quant_data,
        schedule_ir=sched_ir,
        weight_layout=wgt_layout,
        arena_size=arena_size,
        kernel_ops=opt_ops,
        gate_report=gate_report,
        program=prog,
        npub_header=hdr,
    )
    return npub_blob, artifacts
