""".npub Binary Container Format (128-Byte Header + Sections, Frozen G1/SW-ECO-03 SSOT).

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md, docs/software_design_master.md, sw/compiler/docs/3.2_compiler_overview_lld.md
Sections: §3.1, §4.4, §5.1, §6.2.2, §6.3
Contracts: arch/specs/npu_isa_v1.md

Authoritative byte-offset layout: 3.2c Appendix A.3 (Table A-3), `<4sHHQQQQQQQQQII3Q16s`:
  0x58-0x6F (24B): uint64_t ext_io_min_bytes[3] (Slot 4 input0, Slot 5 output, Slot 7 ext7)
  0x70-0x7F (16B): reserved (all 0x00; 100% bit-identical to legacy 40B zero reserved when (0,0,0))
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Tuple

NPUB_MAGIC = b"NPUB"
NPUB_HEADER_SIZE = 128
# Header layout (128 bytes, little-endian, SW-ECO-03):
# 0x00: 4s magic | 0x04: H isa_major | 0x06: H isa_minor | 0x08: Q req_cap_mask
# 0x10: Q cmd_offset | 0x18: Q cmd_size | 0x20: Q wgt_offset | 0x28: Q wgt_size
# 0x30: Q const_offset | 0x38: Q const_size | 0x40: Q arena_size | 0x48: Q kv_size
# 0x50: I header_crc32 | 0x54: I payload_crc32
# 0x58: 3Q ext_io_min_bytes[3] (Slot 4/5/7 DMA fence min bytes) | 0x70: 16s reserved
_HDR_FMT = "<4sHHQQQQQQQQQII3Q16s"
assert struct.calcsize(_HDR_FMT) == NPUB_HEADER_SIZE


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


def _align64(n: int) -> int:
    return (n + 63) & ~63


def pack_npub(
    cmd_bytes: bytes,
    wgt_bytes: bytes = b"",
    const_bytes: bytes = b"",
    *,
    isa_major: int = 1,
    isa_minor: int = 0,
    req_cap_mask: int = 0x1,
    arena_size: int = 0,
    kv_size: int = 0,
    ext_io_min_bytes: Tuple[int, int, int] = (0, 0, 0),
) -> bytes:
    if len(cmd_bytes) % 8 != 0:
        raise ValueError("cmd_bytes length must be a multiple of 8 bytes (64-bit instructions)")
    if len(ext_io_min_bytes) != 3:
        raise ValueError(
            f"ext_io_min_bytes must have 3 elements (Slot 4/5/7), got {len(ext_io_min_bytes)}"
        )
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
