""".npub Binary Container Format (128-Byte Header + Sections, Frozen G1 SSOT).

Design-Doc: sw/compiler/docs/3.2c_codegen_npub_lld.md, docs/software_design_master.md
Sections: §1.4, §2.3, §5.3, §5.4
Contracts: arch/specs/npu_isa_v1.md
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Tuple

NPUB_MAGIC = b"NPUB"
NPUB_HEADER_SIZE = 128
# Header layout (128 bytes, little-endian):
# 4s magic | H isa_major | H isa_minor | Q req_cap_mask
# Q cmd_offset | Q cmd_size | Q wgt_offset | Q wgt_size
# Q const_offset | Q const_size | Q arena_size | Q kv_size
# I header_crc32 | I payload_crc32 | 40s reserved
_HDR_FMT = "<4sHHQQQQQQQQQII40s"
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
) -> bytes:
    if len(cmd_bytes) % 8 != 0:
        raise ValueError("cmd_bytes length must be a multiple of 8 bytes (64-bit instructions)")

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
        0, payload_crc, b"\x00" * 40,
    )
    hdr_crc = zlib.crc32(hdr_no_crc) & 0xFFFF_FFFF
    hdr = struct.pack(
        _HDR_FMT,
        NPUB_MAGIC, isa_major, isa_minor, req_cap_mask,
        cmd_off, len(cmd_bytes), wgt_off, len(wgt_bytes),
        const_off, len(const_bytes), arena_size, kv_size,
        hdr_crc, payload_crc, b"\x00" * 40,
    )
    return hdr + payload


def unpack_npub(blob: bytes) -> Tuple[NpubHeader, bytes, bytes, bytes]:
    if len(blob) < NPUB_HEADER_SIZE:
        raise ValueError("NPUB blob truncated (< 128B header)")
    fields = struct.unpack(_HDR_FMT, blob[:NPUB_HEADER_SIZE])
    magic = fields[0]
    if magic != NPUB_MAGIC:
        raise ValueError(f"Invalid NPUB magic: {magic!r}")
    hdr = NpubHeader(*fields[1:14])

    hdr_zero_crc = struct.pack(_HDR_FMT, magic, *fields[1:12], 0, fields[13], fields[14])
    if (zlib.crc32(hdr_zero_crc) & 0xFFFF_FFFF) != hdr.header_crc32:
        raise ValueError("NPUB header CRC32 mismatch")

    payload = blob[NPUB_HEADER_SIZE:]
    if (zlib.crc32(payload) & 0xFFFF_FFFF) != hdr.payload_crc32:
        raise ValueError("NPUB payload CRC32 mismatch")

    cmd = blob[hdr.cmd_offset : hdr.cmd_offset + hdr.cmd_size]
    wgt = blob[hdr.wgt_offset : hdr.wgt_offset + hdr.wgt_size]
    const = blob[hdr.const_offset : hdr.const_offset + hdr.const_size]
    return hdr, cmd, wgt, const
