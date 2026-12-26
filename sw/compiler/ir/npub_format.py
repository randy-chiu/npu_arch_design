""".npub Binary Container Format (128-Byte Header + Sections, Frozen G1/SW-ECO-03/Phase 2A-2 SSOT).

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md, docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §3.1, §4.4, §4.5, §5.1, §6.2.2, §6.3
Contracts: arch/specs/npu_isa_v1.md, sw/compiler/ir/npu_isa_v1.py

Authoritative byte-offset layout: 3.2c Appendix A.3 (Table A-3), `<4sHHQQQQQQQQQII3Q16s`:
  0x08-0x0F (8B):  uint64_t req_cap_mask (CAP_INT8=0x01; Phase 2A-2 Vision/LUT sets CAP_IM2COL=0x20 -> 0x21)
  0x30-0x3F (16B): ConstBlob offset/size (EXT_BASE[6]: 64B-aligned 256B LUT_SRAM tables)
  0x58-0x6F (24B): uint64_t ext_io_min_bytes[3] (Slot 4 input0, Slot 5 output, Slot 7 ext7)
  0x70-0x7F (16B): reserved (all 0x00; 100% bit-identical to legacy 40B zero reserved when (0,0,0))
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from .npu_isa_v1 import CSU_CAP_BITS

NPUB_MAGIC = b"NPUB"
NPUB_HEADER_SIZE = 128

# Capability bit constants derived directly from ISA SSOT (arch/configs/npu_isa_v1.jsonc)
CAP_INT8: int = 1 << CSU_CAP_BITS["INT8"]        # bit 0 = 0x01
CAP_FP16: int = 1 << CSU_CAP_BITS["FP16"]        # bit 1 = 0x02
CAP_IM2COL: int = 1 << CSU_CAP_BITS["IM2COL"]    # bit 5 = 0x20
PHASE2A2_CAP_MASK: int = CAP_INT8 | CAP_IM2COL   # 0x21
VALID_CAP_MASK_BITS: int = sum(1 << bit for bit in CSU_CAP_BITS.values())

# EXT_BASE[6] ConstBlob 256-entry LUT fence invariants (Phase 2A-2)
LUT_ENTRY_BYTES: int = 256
CONST_BLOB_ALIGN_BYTES: int = 64

# Header layout (128 bytes, little-endian, SW-ECO-03):
# 0x00: 4s magic | 0x04: H isa_major | 0x06: H isa_minor | 0x08: Q req_cap_mask
# 0x10: Q cmd_offset | 0x18: Q cmd_size | 0x20: Q wgt_offset | 0x28: Q wgt_size
# 0x30: Q const_offset | 0x38: Q const_size | 0x40: Q arena_size | 0x48: Q kv_size
# 0x50: I header_crc32 | 0x54: I payload_crc32
# 0x58: 3Q ext_io_min_bytes[3] (Slot 4/5/7 DMA fence min bytes) | 0x70: 16s reserved
_HDR_FMT = "<4sHHQQQQQQQQQII3Q16s"
assert struct.calcsize(_HDR_FMT) == NPUB_HEADER_SIZE


def validate_req_cap_mask(req_cap_mask: int, *, hw_cap_mask: Optional[int] = None) -> None:
    """Validate .npub req_cap_mask bitmask and optional hardware compatibility (req & ~hw == 0)."""
    if isinstance(req_cap_mask, bool) or not isinstance(req_cap_mask, int):
        raise ValueError(f"req_cap_mask must be a positive int (not bool), got {req_cap_mask!r}")
    if req_cap_mask <= 0 or req_cap_mask > 0xFFFF_FFFF_FFFF_FFFF:
        raise ValueError(f"req_cap_mask out of uint64 positive range: {req_cap_mask:#x}")
    unknown_bits = req_cap_mask & ~VALID_CAP_MASK_BITS
    if unknown_bits != 0:
        raise ValueError(
            f"req_cap_mask={req_cap_mask:#x} contains undefined capability bits {unknown_bits:#x} "
            f"(valid mask={VALID_CAP_MASK_BITS:#x})"
        )
    if hw_cap_mask is not None:
        if isinstance(hw_cap_mask, bool) or not isinstance(hw_cap_mask, int) or hw_cap_mask < 0:
            raise ValueError(f"hw_cap_mask must be a non-negative int (not bool), got {hw_cap_mask!r}")
        missing = req_cap_mask & ~hw_cap_mask
        if missing != 0:
            raise ValueError(
                f"NPU_ERR_CAP_MISMATCH: req_cap_mask={req_cap_mask:#x} requires unsupported bits "
                f"{missing:#x} (hw_cap_mask={hw_cap_mask:#x})"
            )


def validate_const_blob_lut_fence(
    const_size: int,
    lut_offsets: Sequence[int] = (),
    *,
    lut_entry_bytes: int = LUT_ENTRY_BYTES,
    require_lut_multiple: bool = False,
) -> None:
    """Validate EXT_BASE[6] ConstBlob 256 B LUT table offsets stay 64 B aligned and within const_size."""
    if isinstance(const_size, bool) or not isinstance(const_size, int) or const_size < 0:
        raise ValueError(f"const_size must be a non-negative int (not bool), got {const_size!r}")
    if isinstance(lut_entry_bytes, bool) or not isinstance(lut_entry_bytes, int) or lut_entry_bytes <= 0:
        raise ValueError(f"lut_entry_bytes must be a positive int (not bool), got {lut_entry_bytes!r}")
    if require_lut_multiple and const_size > 0:
        if const_size < lut_entry_bytes or (const_size % CONST_BLOB_ALIGN_BYTES) != 0:
            raise ValueError(
                f"ConstBlob size {const_size}B must be >= {lut_entry_bytes}B and "
                f"{CONST_BLOB_ALIGN_BYTES}B aligned for LUT_SRAM tables"
            )
    for idx, off in enumerate(lut_offsets):
        if isinstance(off, bool) or not isinstance(off, int) or off < 0:
            raise ValueError(f"lut_offsets[{idx}] must be a non-negative int (not bool), got {off!r}")
        if (off % CONST_BLOB_ALIGN_BYTES) != 0:
            raise ValueError(
                f"EXT_BASE[6] LUT offset {off} at index {idx} is not {CONST_BLOB_ALIGN_BYTES}B aligned"
            )
        end = off + lut_entry_bytes
        if end > const_size:
            raise ValueError(
                f"EXT_BASE[6] LUT table [{off}, {end}) exceeds ConstBlob fence const_size={const_size}B"
            )


def pack_lut_const_blob(
    lut_tables: Sequence[Tuple[str, bytes]],
) -> Tuple[bytes, Dict[str, int]]:
    """Deduplicate and pack 256 B LUT tables at 64 B alignment for EXT_BASE[6] ConstBlob."""
    blob = bytearray()
    offsets: Dict[str, int] = {}
    raw_by_id: Dict[str, bytes] = {}
    for lut_id, raw in lut_tables:
        if not isinstance(lut_id, str) or not lut_id.strip():
            raise ValueError(f"lut_const_id must be a non-empty str, got {lut_id!r}")
        if not isinstance(raw, (bytes, bytearray)) or len(raw) != LUT_ENTRY_BYTES:
            raise ValueError(
                f"LUT table {lut_id!r} must be exact {LUT_ENTRY_BYTES} bytes, got {len(raw) if isinstance(raw, (bytes, bytearray)) else type(raw).__name__}"
            )
        raw_bytes = bytes(raw)
        if lut_id in raw_by_id:
            if raw_by_id[lut_id] != raw_bytes:
                raise ValueError(f"Conflicting 256 B payload for duplicate lut_const_id {lut_id!r}")
            continue
        pad = _align64(len(blob)) - len(blob)
        if pad:
            blob.extend(b"\x00" * pad)
        offsets[lut_id] = len(blob)
        raw_by_id[lut_id] = raw_bytes
        blob.extend(raw_bytes)
    out_bytes = bytes(blob)
    validate_const_blob_lut_fence(len(out_bytes), tuple(offsets.values()))
    return out_bytes, offsets


@dataclass(frozen=True)
class NpubHeader:
    isa_major: int
    isa_minor: int
    req_cap_mask: int
    cmd_offset: int
    cmd_size: int
    wgt_offset: int
    wgt_size: int
    const_offset: int
    const_size: int
    arena_size: int
    kv_size: int
    header_crc32: int = 0
    payload_crc32: int = 0
    ext_io_min_bytes: Tuple[int, int, int] = (0, 0, 0)

    def check_hw_cap_compat(self, hw_cap_mask: int) -> bool:
        """Return True iff `(req_cap_mask & ~hw_cap_mask) == 0`."""
        if isinstance(hw_cap_mask, bool) or not isinstance(hw_cap_mask, int) or hw_cap_mask < 0:
            raise ValueError(f"hw_cap_mask must be a non-negative int (not bool), got {hw_cap_mask!r}")
        return (self.req_cap_mask & ~hw_cap_mask) == 0

    def validate_const_lut_fence(self, lut_offsets: Sequence[int]) -> None:
        """Validate all EXT_BASE[6] LUT offsets fit within this header's ConstBlob fence."""
        validate_const_blob_lut_fence(self.const_size, lut_offsets)


def _align64(n: int) -> int:
    return (n + 63) & ~63


def pack_npub(
    cmd_bytes: bytes,
    wgt_bytes: bytes = b"",
    const_bytes: bytes = b"",
    *,
    isa_major: int = 1,
    isa_minor: int = 0,
    req_cap_mask: int = CAP_INT8,
    arena_size: int = 0,
    kv_size: int = 0,
    ext_io_min_bytes: Tuple[int, int, int] = (0, 0, 0),
    lut_offsets: Sequence[int] = (),
) -> bytes:
    if len(cmd_bytes) % 8 != 0:
        raise ValueError("cmd_bytes length must be a multiple of 8 bytes (64-bit instructions)")
    validate_req_cap_mask(req_cap_mask)
    if isinstance(arena_size, bool) or arena_size < 0:
        raise ValueError(f"arena_size must be >= 0 (not bool), got {arena_size!r}")
    if isinstance(kv_size, bool) or kv_size < 0:
        raise ValueError(f"kv_size must be >= 0 (not bool), got {kv_size!r}")
    if lut_offsets:
        validate_const_blob_lut_fence(len(const_bytes), lut_offsets)
    if len(ext_io_min_bytes) != 3:
        raise ValueError(
            f"ext_io_min_bytes must have 3 elements (Slot 4/5/7), got {len(ext_io_min_bytes)}"
        )
    if any(isinstance(v, bool) for v in ext_io_min_bytes):
        raise ValueError(f"ext_io_min_bytes values must be ints (not bool), got {ext_io_min_bytes!r}")
    e0, e1, e2 = (int(ext_io_min_bytes[0]), int(ext_io_min_bytes[1]), int(ext_io_min_bytes[2]))
    if e0 < 0 or e1 < 0 or e2 < 0:
        raise ValueError(f"ext_io_min_bytes values must be >= 0, got {(e0, e1, e2)}")

    cmd_off = NPUB_HEADER_SIZE
    cmd_pad = _align64(len(cmd_bytes)) - len(cmd_bytes)
    wgt_off = cmd_off + len(cmd_bytes) + cmd_pad
    wgt_pad = _align64(len(wgt_bytes)) - len(wgt_bytes)
    const_off = wgt_off + len(wgt_bytes) + wgt_pad

    payload = cmd_bytes + (b"\x00" * cmd_pad) + wgt_bytes + (b"\x00" * wgt_pad) + const_bytes
    payload_crc = zlib.crc32(payload) & 0xFFFF_FFFF

    hdr_no_crc = struct.pack(
        _HDR_FMT,
        NPUB_MAGIC, isa_major, isa_minor, req_cap_mask,
        cmd_off, len(cmd_bytes), wgt_off, len(wgt_bytes),
        const_off, len(const_bytes), arena_size, kv_size,
        0, payload_crc, e0, e1, e2, b"\x00" * 16,
    )
    hdr_crc = zlib.crc32(hdr_no_crc) & 0xFFFF_FFFF
    hdr = struct.pack(
        _HDR_FMT,
        NPUB_MAGIC, isa_major, isa_minor, req_cap_mask,
        cmd_off, len(cmd_bytes), wgt_off, len(wgt_bytes),
        const_off, len(const_bytes), arena_size, kv_size,
        hdr_crc, payload_crc, e0, e1, e2, b"\x00" * 16,
    )
    return hdr + payload


def unpack_npub(blob: bytes) -> Tuple[NpubHeader, bytes, bytes, bytes]:
    if len(blob) < NPUB_HEADER_SIZE:
        raise ValueError("NPUB blob truncated (< 128B header)")
    fields = struct.unpack(_HDR_FMT, blob[:NPUB_HEADER_SIZE])
    magic = fields[0]
    if magic != NPUB_MAGIC:
        raise ValueError(f"Invalid NPUB magic: {magic!r}")
    ext_io_min = (fields[14], fields[15], fields[16])
    hdr = NpubHeader(*fields[1:14], ext_io_min_bytes=ext_io_min)

    hdr_zero_crc = struct.pack(
        _HDR_FMT, magic, *fields[1:12], 0, fields[13], fields[14], fields[15], fields[16], fields[17]
    )
    if (zlib.crc32(hdr_zero_crc) & 0xFFFF_FFFF) != hdr.header_crc32:
        raise ValueError("NPUB header CRC32 mismatch")

    payload = blob[NPUB_HEADER_SIZE:]
    if (zlib.crc32(payload) & 0xFFFF_FFFF) != hdr.payload_crc32:
        raise ValueError("NPUB payload CRC32 mismatch")

    cmd = blob[hdr.cmd_offset : hdr.cmd_offset + hdr.cmd_size]
    wgt = blob[hdr.wgt_offset : hdr.wgt_offset + hdr.wgt_size]
    const = blob[hdr.const_offset : hdr.const_offset + hdr.const_size]
    return hdr, cmd, wgt, const
