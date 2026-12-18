"""Epoch Byte-Level Shadow Memory Scoreboard for L2 Core ISG verification."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple


class EpochScoreboard:
    """Tracks byte-level DDR writes on AXI B-channel completion and compares against PV Model."""

    def __init__(self) -> None:
        self._expected: Dict[int, int] = {}
        self._actual: Dict[int, int] = {}

    def seed_initial_region(self, base_addr: int, data: bytes) -> None:
        for i, b in enumerate(data):
            self._expected[base_addr + i] = b
            self._actual[base_addr + i] = b

    def record_expected_write(self, paddr48: int, data: bytes) -> None:
        for i, b in enumerate(data):
            self._expected[paddr48 + i] = b

    def record_actual_bresp_write(self, paddr48: int, data: bytes) -> None:
        for i, b in enumerate(data):
            self._actual[paddr48 + i] = b

    def compare_regions(
        self, regions: Sequence[Tuple[int, int]]
    ) -> Optional[Tuple[int, int, int]]:
        """Return None on 100% bit-exact match, or (first_mismatch_addr, expected_byte, actual_byte)."""
        for base, length in regions:
            for off in range(length):
                addr = base + off
                exp_b = self._expected.get(addr, 0)
                act_b = self._actual.get(addr, 0)
                if exp_b != act_b:
                    return (addr, exp_b, act_b)
        return None
