"""3.2c SSOT 64-bit Assembler/Disassembler & End-to-End `.onnx -> .npub` Compilation Driver.

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md
Sections: §2.2, §2.3, §6.2, §6.3
Contracts: arch/configs/npu_isa_v1.jsonc, sw/compiler/ir/op_contract.py, sw/compiler/ir/machine_ir.py, sw/compiler/ir/npub_format.py
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from sw.compiler.frontend.onnx_importer import TensorDataStore, import_onnx
from sw.compiler.frontend.partitioner import CapabilityTable, partition_graph_acyclic
from sw.compiler.ir.graph_ir import GraphIR
from sw.compiler.ir.machine_ir import MachineInsn, MachineProgram
from sw.compiler.ir.npu_isa_v1 import CSU_CAP_BITS
from sw.compiler.ir.npub_format import NpubHeader, pack_npub, unpack_npub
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
    iter1_p1_only: bool = True,
) -> MachineProgram:
    """Encode symbolic KernelOp list into frozen MachineProgram using JSONC SSOT (zero magic numbers)."""
    insns: List[MachineInsn] = []
    for pc, op in enumerate(ops):
        desc = isa.get_insn(op.mnemonic)
        if iter1_p1_only and not isa.is_iter1_p1_allowed(op.mnemonic):
            raise CompilerError("E_CG_OPCODE_DISALLOWED", "codegen", f"pc={pc}: {op.mnemonic!r} not in Iter-1 P1 set")
        if op.mnemonic == "CFG_SETI":
            cid = op.csr_id if op.csr_id is not None else int(op.flags.get("csr_id", -1))
            isa.validate_csr_iter1_payload(cid, op.imm48)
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
) -> Tuple[bytes, CompileArtifacts]:
    """Full Iter-1 compilation pipeline: real `.onnx` -> GraphIR -> Fusion -> INT8 Quant ->
    ScheduleIR -> 3.1 Kernels -> Cross-Tile Sync -> CSR Opt -> Static Gate -> `.npub`."""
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
            f"Iter-1 .npub expects 1 pure-NPU subgraph, got {[(s.subgraph_id, s.target) for s in part_graph.subgraphs]}",
        )

    # Pass 2: Operator Fusion (Option A: Act -> ResAdd) & Static INT8 Quantization
    fused_graph, fused_data = fuse_graph(part_graph, raw_data)
    quant_graph, quant_data = quantize_graph(fused_graph, fused_data, calib_inputs, cfg=quant_cfg)

    # Pass 3-4: Cost Model, Tiling, Fractal Weight Packing, L1/DDR Arena, ScheduleIR
    sg = quant_graph.subgraphs[0]
    sched_ir, wgt_layout, arena_size = lower_to_schedule_ir(sg, quant_graph.tensors, quant_data, sku_name=sku_name, isa=isa)

    # 3.1 Micro-Kernel Emission (strictly unidirectional consumption of frozen TileSpec -> KernelSegment)
    tile_segments = [_emit_tile_segment(tile) for tile in sched_ir.tiles]

    # Pass 5: Cross-Tile/Layer Event Sync (SyncAnchor-first) + Two-Pass Shadow CSR Opt + Static Gate
    spliced_ops = schedule_tiles(tile_segments, sched_ir.tiles, append_halt=True)
    opt_ops = optimize_csrs(spliced_ops, isa)
    gate_report = verify_static_gates(opt_ops, isa, sku_name=sku_name, iter1_p1_only=True)

    # Pass 6: SSOT 64-bit Assembly & Frozen .npub Container Packing
    prog = assemble_ops(opt_ops, isa, subgraph_id=sg.subgraph_id, iter1_p1_only=True)
    cmd_bytes = prog.to_bytes()
    req_cap_mask = 1 << CSU_CAP_BITS["INT8"]
    npub_blob = pack_npub(
        cmd_bytes,
        wgt_bytes=wgt_layout.wgt_bytes,
        const_bytes=wgt_layout.const_bytes,
        isa_major=isa.isa_version["major"],
        isa_minor=isa.isa_version["minor"],
        req_cap_mask=req_cap_mask,
        arena_size=arena_size,
        kv_size=0,
        ext_io_min_bytes=gate_report.ext_io_min_bytes,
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
