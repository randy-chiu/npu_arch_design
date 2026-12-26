#!/usr/bin/env python3
"""Persistent PVBackend IPC Worker (PM Ruling #23 P0-1 verbatim wire protocol).

Design-Doc: verif/pv_model/p1_pv_model_lld.md
Sections: §6.1, §6.2, §6.3, 附录 A.4
Contracts: arch/configs/npu_isa_v1.jsonc, arch/configs/npu_sku_params.jsonc

CLI:
    python3 verif/pv_model/pv_worker.py --shm <file_path> --shm-size <bytes> --iter1-p1

Wire Framing (stdin/stdout, Little-Endian):
    Header (8B): <II [msg_type, payload_len]
    Response sets response flag: msg_type | 0x8000_0000

Messages:
    0x0001 QUERY_CAPS  req: 0B        rsp: <iIQIIII (32B)
    0x0002 SUBMIT_JOB  req: 88+24*N B rsp: <iQ5IIII (44B)
    0x0003 SOFT_RESET  req: <I (4B)   rsp: <i (4B)
    0x0004 SHUTDOWN    req: 0B        rsp: <i (4B), then clean exit 0
"""
from __future__ import annotations

import argparse
import mmap
import os
import pathlib
import struct
import sys
from typing import List, Tuple

# Ensure repo root is importable regardless of working directory
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from verif.pv_model.npu_pv_model import (
    NPU_ERR_INVALID_ARG,
    NPU_OK,
    PVModel,
    PvConfig,
    ShmMappedMemoryModel,
)

MSG_QUERY_CAPS = 0x0000_0001
MSG_SUBMIT_JOB = 0x0000_0002
MSG_SOFT_RESET = 0x0000_0003
MSG_SHUTDOWN = 0x0000_0004
RSP_FLAG = 0x8000_0000

_HDR_FMT = "<II"
_CAPS_RSP_FMT = "<iIQIIII"
_JOB_HDR_FMT = "<IQII8QI"
_JOB_HDR_SIZE = struct.calcsize(_JOB_HDR_FMT)  # 88 bytes
_REGION_FMT = "<QQQ"
_REGION_SIZE = struct.calcsize(_REGION_FMT)    # 24 bytes
_JOB_RSP_FMT = "<iQ5IIII"                      # 44 bytes
_RST_REQ_FMT = "<I"
_STATUS_RSP_FMT = "<i"


def _read_exact(stream, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def _send_frame(stream, msg_type: int, payload: bytes) -> None:
    hdr = struct.pack(_HDR_FMT, (msg_type | RSP_FLAG) & 0xFFFF_FFFF, len(payload))
    stream.write(hdr)
    if payload:
        stream.write(payload)
    stream.flush()


def serve_loop(
    in_stream,
    out_stream,
    shm_buf: mmap.mmap,
    shm_size: int,
    iter1_p1: bool = False,
    phase2a2: bool = True,
) -> int:
    if iter1_p1 and not phase2a2:
        cfg = PvConfig(iter1_p1_profile=True)
    else:
        cfg = PvConfig(phase2a2_vision_profile=True)
    pv = PVModel(cfg)

    while True:
        hdr_raw = _read_exact(in_stream, 8)
        if not hdr_raw:
            return 0  # Clean EOF
        msg_type, payload_len = struct.unpack(_HDR_FMT, hdr_raw)
        payload = _read_exact(in_stream, payload_len)
        if len(payload) != payload_len:
            return 1

        if msg_type == MSG_QUERY_CAPS:
            caps = pv.query_caps()
            rsp = struct.pack(
                _CAPS_RSP_FMT,
                NPU_OK,
                caps["isa_ver"],
                caps["cap_mask"],
                caps["sku_geom"],
                caps["num_cores"],
                caps["l1_kb"],
                caps["l2_kb"],
            )
            _send_frame(out_stream, MSG_QUERY_CAPS, rsp)

        elif msg_type == MSG_SUBMIT_JOB:
            if len(payload) < _JOB_HDR_SIZE:
                rsp = struct.pack(_JOB_RSP_FMT, NPU_ERR_INVALID_ARG, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                _send_frame(out_stream, MSG_SUBMIT_JOB, rsp)
                continue
            unpacked = struct.unpack_from(_JOB_HDR_FMT, payload, 0)
            core_mask = unpacked[0]
            cmd_paddr = unpacked[1]
            cmd_len = unpacked[2]
            _timeout_ms = unpacked[3]
            ext_bases = unpacked[4:12]
            num_regions = unpacked[12]

            expected_len = _JOB_HDR_SIZE + num_regions * _REGION_SIZE
            if core_mask != 0x1 or len(payload) != expected_len:
                rsp = struct.pack(_JOB_RSP_FMT, NPU_ERR_INVALID_ARG, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                _send_frame(out_stream, MSG_SUBMIT_JOB, rsp)
                continue

            regions: List[Tuple[int, int, int]] = []
            off = _JOB_HDR_SIZE
            for _ in range(num_regions):
                dma_paddr, sz, shm_off = struct.unpack_from(_REGION_FMT, payload, off)
                regions.append((dma_paddr, sz, shm_off))
                off += _REGION_SIZE

            ddr = ShmMappedMemoryModel(shm_buf, shm_size, regions)
            res = pv.run_job(ddr, cmd_paddr, cmd_len, ext_bases)
            rsp = struct.pack(
                _JOB_RSP_FMT,
                res.status,
                res.total_cycles,
                res.pipe_busy[0],
                res.pipe_busy[1],
                res.pipe_busy[2],
                res.pipe_busy[3],
                res.pipe_busy[4],
                res.comp_code,
                res.irq_status,
                res.fault_pc,
            )
            _send_frame(out_stream, MSG_SUBMIT_JOB, rsp)

        elif msg_type == MSG_SOFT_RESET:
            if len(payload) != 4:
                _send_frame(out_stream, MSG_SOFT_RESET, struct.pack(_STATUS_RSP_FMT, NPU_ERR_INVALID_ARG))
                continue
            (reset_word,) = struct.unpack(_RST_REQ_FMT, payload)
            global_rst = bool(reset_word & 0x8000_0000) or (reset_word == 0)
            pv.reset(global_rst=global_rst)
            _send_frame(out_stream, MSG_SOFT_RESET, struct.pack(_STATUS_RSP_FMT, NPU_OK))

        elif msg_type == MSG_SHUTDOWN:
            _send_frame(out_stream, MSG_SHUTDOWN, struct.pack(_STATUS_RSP_FMT, NPU_OK))
            return 0

        else:
            _send_frame(out_stream, msg_type, struct.pack(_STATUS_RSP_FMT, NPU_ERR_INVALID_ARG))


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Edge-AI NPU PVBackend IPC Worker")
    parser.add_argument("--shm", required=True, help="Backing POSIX mmap file path")
    parser.add_argument("--shm-size", required=True, type=int, help="Mapped SHM size in bytes")
    parser.add_argument(
        "--iter1-p1",
        action="store_true",
        default=False,
        help="Legacy compatibility flag (runs Phase 2A-2 vision profile unless --iter1-only is set)",
    )
    parser.add_argument(
        "--iter1-only",
        action="store_true",
        default=False,
        help="Strictly enforce legacy Iter-1 19-insn P1 profile (CAP_MASK_LO=0x01)",
    )
    parser.add_argument(
        "--phase2a2",
        action="store_true",
        default=True,
        help="Enable Phase 2A-2 24-insn vision profile (CAP_MASK_LO=0x21, default: True)",
    )
    args = parser.parse_args(argv)

    fd = os.open(args.shm, os.O_RDWR)
    try:
        shm_buf = mmap.mmap(fd, args.shm_size, access=mmap.ACCESS_WRITE)
        try:
            return serve_loop(
                sys.stdin.buffer,
                sys.stdout.buffer,
                shm_buf,
                args.shm_size,
                iter1_p1=args.iter1_only,
                phase2a2=not args.iter1_only,
            )
        finally:
            shm_buf.close()
    finally:
        os.close(fd)


if __name__ == "__main__":
    sys.exit(main())
