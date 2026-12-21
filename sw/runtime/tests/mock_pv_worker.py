#!/usr/bin/env python3
# Design-Doc: sw/runtime/docs/p1_runtime_hal_lld.md
# Sections: §2.4, §6.3
# Contracts: sw/runtime/hal/npu_pv_ipc.h
"""Mock PVBackend worker implementing canonical P0-1 binary IPC + POSIX mmap protocol.

Used by sw/runtime/tests/test_runtime_unit.cpp in Wave 2A before 4.1 pv_worker.py is merged.
"""
from __future__ import annotations

import argparse
import mmap
import os
import struct
import sys

RSP_FLAG       = 0x80000000
MSG_QUERY_CAPS = 0x00000001
MSG_SUBMIT_JOB = 0x00000002
MSG_SOFT_RESET = 0x00000003
MSG_SHUTDOWN   = 0x00000004

MOCK_CMD_RUN_MAGIC  = 0xDEADBEEF00000001
MOCK_CMD_FAULT_BASE = 0xFA00000000000000


def read_exact(stream, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        data = stream.read(rem)
        if not data:
            return b""
        chunks.append(data)
        rem -= len(data)
    return b"".join(chunks)


def send_frame(stream, msg_type: int, payload: bytes) -> None:
    stream.write(struct.pack("<II", msg_type, len(payload)))
    if payload:
        stream.write(payload)
    stream.flush()


def find_region(regions, paddr: int, length: int):
    for r_paddr, r_size, r_off in regions:
        if paddr >= r_paddr and (paddr - r_paddr) + length <= r_size:
            return r_off + (paddr - r_paddr)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shm", required=True)
    ap.add_argument("--shm-size", type=int, required=True)
    ap.add_argument("--iter1-p1", action="store_true")
    args = ap.parse_args()

    fd = os.open(args.shm, os.O_RDWR)
    mm = mmap.mmap(fd, args.shm_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

    stdin_bin = sys.stdin.buffer
    stdout_bin = sys.stdout.buffer

    try:
        while True:
            hdr = read_exact(stdin_bin, 8)
            if not hdr:
                break
            msg_type, pay_len = struct.unpack("<II", hdr)
            payload = read_exact(stdin_bin, pay_len) if pay_len > 0 else b""

            if msg_type == MSG_QUERY_CAPS:
                rsp = struct.pack("<iIQIIII", 0, 0x01010000, 0x1, 0x10400448, 1, 256, 0)
                send_frame(stdout_bin, MSG_QUERY_CAPS | RSP_FLAG, rsp)

            elif msg_type == MSG_SUBMIT_JOB:
                fixed = struct.unpack("<IQII8QI", payload[:88])
                cmd_paddr = fixed[1]
                ext_base = fixed[4:12]
                num_regions = fixed[12]
                regions = []
                for i in range(num_regions):
                    off = 88 + i * 24
                    regions.append(struct.unpack("<QQQ", payload[off : off + 24]))

                cmd_off = find_region(regions, cmd_paddr, 8)
                if cmd_off is None:
                    rsp = struct.pack("<iQ5IIII", -4, 0, 0, 0, 0, 0, 0, 0, 1 << 3, 0)
                    send_frame(stdout_bin, MSG_SUBMIT_JOB | RSP_FLAG, rsp)
                    continue

                (op,) = struct.unpack("<Q", mm[cmd_off : cmd_off + 8])
                if (op & 0xFFFFFFFFFFFFFF00) == MOCK_CMD_FAULT_BASE:
                    bit = op & 0xFF
                    status = -5 if bit == 6 else -4
                    rsp = struct.pack("<iQ5IIII", status, 17, 0, 0, 0, 0, 0, 0, 1 << bit, 0x100 + bit)
                    send_frame(stdout_bin, MSG_SUBMIT_JOB | RSP_FLAG, rsp)
                    continue

                if op == MOCK_CMD_RUN_MAGIC:
                    wgt_byte = 0
                    if ext_base[0] != 0:
                        w_off = find_region(regions, ext_base[0], 1)
                        wgt_byte = mm[w_off]
                    seq_pos = 0
                    if ext_base[3] != 0:
                        c_off = find_region(regions, ext_base[3], 4)
                        (seq_pos,) = struct.unpack("<I", mm[c_off : c_off + 4])
                    in_off = find_region(regions, ext_base[4], 64)
                    out_off = find_region(regions, ext_base[5], 64)
                    in_bytes = mm[in_off : in_off + 64]
                    out_bytes = bytes((b + wgt_byte + (seq_pos & 0xFF)) & 0xFF for b in in_bytes)
                    mm[out_off : out_off + 64] = out_bytes
                    rsp = struct.pack("<iQ5IIII", 0, 100, 10, 12, 40, 16, 4, 0x1234, 1, 2)
                    send_frame(stdout_bin, MSG_SUBMIT_JOB | RSP_FLAG, rsp)
                else:
                    rsp = struct.pack("<iQ5IIII", -4, 0, 0, 0, 0, 0, 0, 0, 1 << 1, 0)
                    send_frame(stdout_bin, MSG_SUBMIT_JOB | RSP_FLAG, rsp)

            elif msg_type == MSG_SOFT_RESET:
                (rst_word,) = struct.unpack("<I", payload[:4])
                st = 0 if (rst_word == 0x80000000 or (rst_word & 0xF) != 0) else -1
                send_frame(stdout_bin, MSG_SOFT_RESET | RSP_FLAG, struct.pack("<i", st))

            elif msg_type == MSG_SHUTDOWN:
                send_frame(stdout_bin, MSG_SHUTDOWN | RSP_FLAG, struct.pack("<i", 0))
                break
    finally:
        mm.close()
        os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
